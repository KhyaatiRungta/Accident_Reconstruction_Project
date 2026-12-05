"""Detection / tracking comparison (Phase 7 recall work): run Phase 2's detector + tracker with config overrides into
outputs/_exp_detection/<variant>/ (normal outputs are never touched) and score it.

Scores
  UA-DETRAC   detection recall / precision by box height and MOTA / IDF1 against the dataset's own ground truth
              (same protocol as eval_phase7: vehicles, IoU >= 0.5, 'ignored' regions dropped; precision is a lower bound)
  coverage    for every frozen `participant_boxes` entry in data/labels (road users fixed by a box in one frame), is
              there a detection / a final track with IoU >= 0.3 in that frame? This is exactly what the held-out
              misses lacked (the struck road user not detected or tracked).
  speed       seconds per frame (detection + tracking)

usage:
  python scripts/exp_detection.py VARIANT [--set detection.model=yolo11m.pt detection.upscale=2 ...] [--clips ...]
  python scripts/exp_detection.py --summary            # table of every variant run so far
Values are parsed as YAML (2 -> int, true -> bool). Device: ACCRECON_DEVICE (e.g. cuda:0).
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from accrecon.config import PipelineConfig, load_config  # noqa: E402
from accrecon.evaluation import detection_scores, load_detrac_gt, tracking_scores  # noqa: E402
from accrecon.manifest import load_manifest  # noqa: E402
from accrecon.tracking import build_tracks, detect_and_track  # noqa: E402
from accrecon.video_io import probe_video  # noqa: E402

EXP = ROOT / "outputs" / "_exp_detection"
LAB = ROOT / "data" / "labels"
DETRAC_GT = {"uadetrac_MVI_39501": "detrac_69_MVI_39501", "uadetrac_MVI_39511": "detrac_70_MVI_39511"}
VEHICLES = {"car", "bus", "truck"}
SEARCH = [ROOT / "data" / "raw", ROOT / "tests" / "fixtures"]


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def boxed_labels() -> dict[str, list[dict]]:
    out = {}
    for p in sorted(LAB.glob("*.yaml")):
        lab = yaml.safe_load(p.read_text(encoding="utf-8"))
        if isinstance(lab, dict) and lab.get("participant_boxes"):
            out[lab["clip_id"]] = lab["participant_boxes"]
    return out


def apply_overrides(cfg: PipelineConfig, sets: list[str]) -> PipelineConfig:
    raw = cfg.model_dump()
    for s in sets:
        key, val = s.split("=", 1)
        node = raw
        parts = key.split(".")
        for k in parts[:-1]:
            node = node.setdefault(k, {})
        node[parts[-1]] = yaml.safe_load(val)
    return PipelineConfig.model_validate(raw)


def run(variant: str, sets: list[str], clips: list[str]) -> None:
    cfg = apply_overrides(load_config(), sets)
    files = {m.clip_id: m.filename for m in load_manifest(ROOT / cfg.project.manifest_path)}
    from ultralytics import YOLO
    from accrecon.config import weights_path
    model = YOLO(str(weights_path(cfg, cfg.detection.model)))
    d = EXP / variant
    d.mkdir(parents=True, exist_ok=True)
    (d / "settings.json").write_text(json.dumps({"set": sets, "detection": cfg.detection.model_dump()}, indent=1),
                                     encoding="utf-8")
    for clip in clips:
        video = next((p / files[clip] for p in SEARCH if (p / files[clip]).exists()), None)
        if video is None:
            print(f"[{clip}] no video, skipped", flush=True)
            continue
        t0 = time.time()
        name = cfg.tracking["tracker"]
        frames, raw, size, sz = detect_and_track(video, cfg, [name], model=model)
        props = probe_video(video, scan_timestamps=False)
        records, _, _ = build_tracks(raw[name], props.fps, size, len(frames), cfg)
        secs = time.time() - t0
        out = d / clip
        out.mkdir(exist_ok=True)
        (out / "detections.json").write_text(json.dumps([f.model_dump(by_alias=True) for f in frames]), encoding="utf-8")
        (out / "tracks.json").write_text(json.dumps([r.model_dump(by_alias=True) for r in records]), encoding="utf-8")
        (out / "run.json").write_text(json.dumps({"seconds": round(secs, 1), "frames": len(frames),
                                                  "imgsz": sz}), encoding="utf-8")
        print(f"[{clip}] {len(frames)} frames in {secs:.1f}s (imgsz {sz}), {len({r.track_id for r in records})} tracks",
              flush=True)
    score(variant)


def score(variant: str) -> dict:
    d = EXP / variant
    cfg = PipelineConfig.model_validate({**load_config().model_dump(),
                                         "detection": json.loads((d / "settings.json").read_text())["detection"]})
    cc = cfg.detection.class_conf
    res = {"variant": variant, "set": json.loads((d / "settings.json").read_text())["set"], "detrac": {}, "coverage": {}}
    for clip, folder in DETRAC_GT.items():
        z = ROOT / "data" / "raw" / "ua_detrac" / folder / "annotations.zip"
        if not z.exists() or not (d / clip / "tracks.json").exists():
            continue
        gt = load_detrac_gt(z)
        dets = json.loads((d / clip / "detections.json").read_text())
        det = {f["frame_id"]: [tuple(x["bbox_xyxy"]) for x in f["detections"]
                               if x["class"] in VEHICLES and x["confidence"] >= cc[x["class"]]] for f in dets}
        trk = defaultdict(list)
        for r in json.loads((d / clip / "tracks.json").read_text()):
            if r["class"] in VEHICLES:
                trk[r["frame_id"]].append((r["track_id"], tuple(r["bbox_xyxy"])))
        res["detrac"][clip] = {"detection": detection_scores(gt, det), "tracking": tracking_scores(gt, trk)}
    hits_d = hits_t = n = 0
    for clip, boxes in boxed_labels().items():
        if not (d / clip / "tracks.json").exists():
            continue
        dets = {f["frame_id"]: f["detections"] for f in json.loads((d / clip / "detections.json").read_text())}
        trk = defaultdict(list)
        for r in json.loads((d / clip / "tracks.json").read_text()):
            trk[r["frame_id"]].append(r)
        rows = []
        for pb in boxes:
            bd = max((iou(pb["box"], x["bbox_xyxy"]) for x in dets.get(pb["frame"], [])), default=0.0)
            bt = max(((iou(pb["box"], r["bbox_xyxy"]), r["track_id"]) for r in trk.get(pb["frame"], [])),
                     default=(0.0, None))
            rows.append({"role": pb["role"][:40], "det_iou": round(bd, 2), "track": bt[1] if bt[0] >= 0.3 else None,
                         "track_iou": round(bt[0], 2)})
            n += 1
            hits_d += bd >= 0.3
            hits_t += bt[0] >= 0.3
        res["coverage"][clip] = rows
    res["coverage_summary"] = {"boxes": n, "detected": hits_d, "tracked": hits_t}
    secs = [json.loads((d / c / "run.json").read_text()) for c in [p.name for p in d.iterdir() if (p / "run.json").exists()]]
    res["seconds_per_frame"] = round(sum(s["seconds"] for s in secs) / max(sum(s["frames"] for s in secs), 1), 4)
    (d / "scores.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(summary_line(res))
    return res


def summary_line(r: dict) -> str:
    parts = [f"{r['variant']:<22}"]
    for clip, v in r["detrac"].items():
        det, trk = v["detection"], v["tracking"]
        small = next((x for k, x in det["recall_by_height"].items() if k.startswith("small")), "-")
        parts.append(f"{clip[-5:]}: R {det['recall']:.2f} P {det['precision']:.2f} small {small.split('=')[-1].strip()} "
                     f"IDF1 {trk['idf1']:.2f}")
    c = r["coverage_summary"]
    parts.append(f"coverage det {c['detected']}/{c['boxes']} trk {c['tracked']}/{c['boxes']}")
    parts.append(f"{r['seconds_per_frame']} s/frame")
    return " | ".join(parts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("variant", nargs="?")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--clips", nargs="*")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        for p in sorted(EXP.glob("*/scores.json")):
            print(summary_line(json.loads(p.read_text())))
    else:
        clips = a.clips or (list(DETRAC_GT) + list(boxed_labels()))
        run(a.variant, a.set, clips)
