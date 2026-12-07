"""Phase 3 re-tuning on the DEVELOPMENT split with leave-one-clip-out (LOCO) scoring (Phase 7 recall work).

Phase 3 is re-run (compute_candidates: signals, vanish probes, rules, object check) from the existing Phase 1-2
outputs for every setting in a grid of incident.* thresholds. Detector calls inside Phase 3 are memoised per clip
(same crop -> same result), so a setting costs seconds, not a GPU pass. Held-out (split = test) clips and labels
are never read.

Selection  F1 of clip-level detection (eval_phase3 definitions), then top-1 retrieval, then candidate precision,
           then the fewest changes from the current configuration.
LOCO       for every development clip c: pick the best setting on the OTHER clips, score c with it. The LOCO
           numbers estimate what tuning on this data is worth on unseen clips (the full-data pick is optimistic).
Fixed-camera clips (data/clip_vetting.csv) are reported apart.

python scripts/tune_phase3.py run [--workers 12] [--clips ...]   # grid -> outputs/_tune_phase3/results.json
python scripts/tune_phase3.py report                              # selection, LOCO, fixed-camera subset
"""
import argparse
import copy
import csv
import hashlib
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from accrecon import phase3  # noqa: E402
from accrecon.config import PipelineConfig, load_config  # noqa: E402
from accrecon.manifest import load_manifest  # noqa: E402
from accrecon.schemas import CandidateStatus, CollisionAnalysis  # noqa: E402

OUT = ROOT / "outputs" / os.environ.get("TUNE_OUT", "_tune_phase3")
SEARCH = [ROOT / "data" / "raw", ROOT / "tests" / "fixtures"]
# incident.<path>: values tried (the first is the current configuration)
GRID = {
    "rules.vehicle_vehicle.min_evidence": [3, 2],
    "rules.vehicle_vehicle.min_iou": [0.05, 0.02],
    "rules.vehicle_vehicle.max_ground_offset_box_heights": [0.35, 0.5],
    "rules.vehicle_vehicle.decel_ratio": [0.5, 0.65],
    "rules.vehicle_vru.min_own_evidence": [2, 1],
    "rules.vehicle_vru.proximity_box_heights": [0.5, 0.75],
    "rules.vehicle_vru.require_post_event_state_change": [True, False],
    "kinematics.min_closing_speed_hps": [0.3, 0.15],
    "kinematics.min_moving_speed_hps": [0.6, 0.4],
    "rules.single_vehicle.min_own_evidence": [3, 2],
}


if os.environ.get("TUNE_GRID"):                    # a JSON file {path: [values]} replaces the grid (first = current)
    GRID = json.loads(Path(os.environ["TUNE_GRID"]).read_text(encoding="utf-8"))


def variants() -> list[dict]:
    keys = list(GRID)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(GRID[k] for k in keys))]


def vid(v: dict) -> str:
    return "v" + hashlib.sha1(json.dumps(v, sort_keys=True).encode()).hexdigest()[:10]


def changes(v: dict) -> int:
    return sum(v[k] != GRID[k][0] for k in GRID)


def apply(cfg: PipelineConfig, v: dict) -> PipelineConfig:
    raw = cfg.model_dump()
    for key, val in v.items():
        node = raw["incident"]
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = val
    return PipelineConfig.model_validate(raw)


# ------------------------------------------------------------------ per-clip memoisation of the costly parts
class MemoModel:
    """Same image (bytes) + same arguments -> the stored result (vanish probes, YOLO-World object check)."""
    def __init__(self, model):
        self.model, self.memo = model, {}

    def predict(self, img, **kw):
        key = (hashlib.sha1(img.tobytes()).hexdigest(), img.shape, json.dumps(kw, sort_keys=True, default=str))
        if key not in self.memo:
            self.memo[key] = self.model.predict(img, **kw)
        return self.memo[key]


_FRAMES: dict = {}
_orig_read_frames_at = phase3.read_frames_at
_orig_kinematics = phase3.kinematics
_KIN: dict = {}


def read_frames_memo(path, frame_ids):
    key = str(path)
    have = _FRAMES.setdefault(key, {})
    miss = [f for f in frame_ids if f not in have]
    if miss:
        have.update(_orig_read_frames_at(path, miss))
    return {f: have[f] for f in frame_ids if f in have}


def kinematics_memo(records, fps, kc, stabilise=None):
    # kinematics() only reads smooth_frames / speed_span_seconds / min_track_frames (not in the grid)
    key = (len(records), fps, kc["smooth_frames"], kc["speed_span_seconds"], kc["min_track_frames"], stabilise is None)
    if key not in _KIN:
        _KIN[key] = _orig_kinematics(records, fps, kc, stabilise)
    return copy.deepcopy(_KIN[key])


def install_memo():
    phase3.read_frames_at = read_frames_memo
    phase3.kinematics = kinematics_memo
    orig_ov = phase3.open_vocab_model
    cache = {}

    def ov(cfg):
        if "m" not in cache:
            cache["m"] = MemoModel(orig_ov(cfg))
        return cache["m"]
    phase3.open_vocab_model = ov


def wrap_detector(cfg):
    key = cfg.detection.model
    if key not in phase3._DET:
        from ultralytics import YOLO
        from accrecon.config import weights_path
        phase3._DET[key] = YOLO(str(weights_path(cfg, key)))
    if not isinstance(phase3._DET[key], MemoModel):
        phase3._DET[key] = MemoModel(phase3._DET[key])


def moving_clips() -> set[str]:
    p = ROOT / "data" / "clip_vetting.csv"
    with open(p, encoding="utf-8") as f:
        return {r["clip_id"] for r in csv.DictReader(f) if r["fixed_camera"] == "False"}


def dev_clips() -> list[tuple[str, Path]]:
    cfg = load_config()
    out = []
    for m in load_manifest(ROOT / cfg.project.manifest_path):
        if m.split != "dev" or not (ROOT / "data" / "labels" / f"{m.clip_id}.yaml").exists():
            continue
        video = next((d / m.filename for d in SEARCH if (d / m.filename).exists()), None)
        if video and (ROOT / cfg.project.output_dir / m.clip_id / "tracks.json").exists():
            out.append((m.clip_id, video))
    return out


def run_clip(arg) -> str:
    clip, video = arg
    install_memo()
    _FRAMES.clear()
    _KIN.clear()
    base = load_config()
    wrap_detector(base)
    mov = clip in moving_clips()
    t0 = time.time()
    for v in variants():
        d = OUT / "ca" / vid(v)
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{clip}.collision_analysis.json"
        if p.exists():
            continue
        cfg = apply(base, v)
        for attempt in range(5):   # the shared server's thread limit can make a video fail to open: wait, retry
            try:
                r = phase3.compute_candidates(video, clip, cfg, ROOT / cfg.project.output_dir, log=lambda m: None,
                                              moving_camera=mov)
                break
            except Exception:   # OSError, or a KeyError from a frame that failed to decode
                if attempt == 4:
                    return f"[{clip}] FAILED after 5 attempts: {vid(v)}"
                time.sleep(30)
        cands = r["cands"]
        ca = CollisionAnalysis(clip_id=clip, candidates=cands,
                               status=cands[0].status if cands else CandidateStatus.no_candidate)
        p.write_text(ca.model_dump_json(by_alias=True), encoding="utf-8")
    return f"[{clip}] {len(variants())} settings in {time.time() - t0:.0f}s"


def run(workers: int, clips: list[str] | None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    vs = variants()
    (OUT / "variants.json").write_text(json.dumps({vid(v): v for v in vs}, indent=1), encoding="utf-8")
    # long UA-DETRAC clips (many tracks: ~5 s per setting) first, so they do not finish last
    todo = sorted([c for c in dev_clips() if not clips or c[0] in clips], key=lambda c: not c[0].startswith("uadetrac"))
    print(f"{len(vs)} settings x {len(todo)} development clips, {workers} workers", flush=True)
    with Pool(workers) as pool:
        for msg in pool.imap_unordered(run_clip, todo):
            print(msg, flush=True)
    collect()


def collect() -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    from eval_phase3 import evaluate
    vs = json.loads((OUT / "variants.json").read_text(encoding="utf-8"))
    res = {}
    for k in vs:
        rows, summ = evaluate(OUT / "ca" / k, None, "dev")
        res[k] = {"per_clip": {r["clip_id"]: {"outcome": r["outcome"], "top1": bool(r.get("top1")),
                                              "cands": r["candidates"], "hit": r.get("hitting_candidates", 0),
                                              "pred": r.get("pred_type"), "label": r["label_type"]}
                               for r in rows if r["outcome"] != "unscored"},
                  "summary": summ}
    (OUT / "results.json").write_text(json.dumps(res), encoding="utf-8")
    print(f"collected {len(res)} settings", flush=True)


# ------------------------------------------------------------------ selection and LOCO
def metrics(per_clip: dict, clips) -> dict:
    o = [per_clip[c] for c in clips if c in per_clip]
    tp = sum(x["outcome"] == "TP" for x in o)
    fn = sum(x["outcome"] == "FN" for x in o)
    fp = sum(x["outcome"] == "FP" for x in o)
    tn = sum(x["outcome"] == "TN" for x in o)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    cands = sum(x["cands"] for x in o)
    return {"TP": tp, "FN": fn, "FP": fp, "TN": tn, "precision": round(prec, 3), "recall": round(rec, 3),
            "f1": round(f1, 3), "top1": sum(x["top1"] for x in o if x["outcome"] in ("TP", "FN")),
            "cand_precision": round(sum(x["hit"] for x in o) / cands, 3) if cands else 0.0,
            "type_ok": sum(x["pred"] == x["label"] for x in o)}


def best(res: dict, vs: dict, clips) -> str:
    def key(k):
        m = metrics(res[k]["per_clip"], clips)
        return (m["f1"], m["top1"], m["cand_precision"], -changes(vs[k]))
    return max(res, key=key)


def report() -> dict:
    res = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    vs = json.loads((OUT / "variants.json").read_text(encoding="utf-8"))
    clips = sorted(set.intersection(*(set(r["per_clip"]) for r in res.values())))   # scored under every setting
    fixed = [c for c in clips if c not in moving_clips()]
    cur = vid({k: GRID[k][0] for k in GRID})
    pick = best(res, vs, clips)
    loco = {}
    picks = {}
    for c in clips:
        k = best(res, vs, [x for x in clips if x != c])
        picks[c] = k
        loco[c] = res[k]["per_clip"][c]
    out = {
        "settings_tried": len(res), "dev_clips": len(clips), "fixed_camera_clips": len(fixed),
        "current": {"all": metrics(res[cur]["per_clip"], clips), "fixed_camera": metrics(res[cur]["per_clip"], fixed)},
        "picked_on_all_dev (optimistic)": {"setting": {k: v for k, v in vs[pick].items() if v != GRID[k][0]},
                                           "all": metrics(res[pick]["per_clip"], clips),
                                           "fixed_camera": metrics(res[pick]["per_clip"], fixed)},
        "leave_one_clip_out": {"all": metrics(loco, clips), "fixed_camera": metrics(loco, fixed),
                               "distinct_picks": len(set(picks.values())),
                               "pick_agrees_with_full_pick": sum(p == pick for p in picks.values())},
        "per_clip_change": {c: [res[cur]["per_clip"][c]["outcome"], res[pick]["per_clip"][c]["outcome"],
                                loco[c]["outcome"]] for c in clips
                            if len({res[cur]["per_clip"][c]["outcome"], res[pick]["per_clip"][c]["outcome"],
                                    loco[c]["outcome"]}) > 1},
        "picked_id": pick,
    }
    (OUT / "report.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "collect", "report"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--clips", nargs="*")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.workers, a.clips)
    elif a.cmd == "collect":
        collect()
    else:
        report()
