"""Consistency check of all Phase 3 outputs (run after run_phase3.py). Exit code 1 if any check fails.

python scripts/check_phase3.py   -> prints per-clip results, writes outputs/phase3_check.json
"""
import csv
import json
import sys

import cv2
import numpy as np

from accrecon.candidates import settings
from accrecon.config import REPO_ROOT, load_config
from accrecon.manifest import load_manifest
from accrecon.preprocessing import read_frame_index
from accrecon.schemas import CandidateStatus, CollisionAnalysis
from accrecon.tracking import read_tracks
from accrecon.video_io import read_frames_at

REQUIRED = ["collision_analysis.json", "phase3/summary.json", "phase3/signals.csv", "phase3/signal_timeline.jpg",
            "phase3/report.html", "phase3/frame_diffs.json", "phase3/vanish_probes.json", "selected_evidence/index.json"]


def check_clip(out, cfg, moving):
    res = {}

    def ok(name, cond, detail=""):
        res[name] = {"ok": bool(cond), **({"detail": detail} if detail and not cond else {})}

    missing = [f for f in REQUIRED if not (out / f).exists()]
    ok("files_present", not missing, missing)
    if missing:
        return res
    s = settings(cfg.incident)
    ca = CollisionAnalysis.model_validate_json((out / "collision_analysis.json").read_text(encoding="utf-8"))
    ok("clip_id_matches", ca.clip_id == out.name)
    ts = {r.frame_id: r.timestamp_seconds for r in read_frame_index(out / "frame_index.csv")}
    clip_s = max(ts.values())
    ids = {r.track_id for r in read_tracks(out / "tracks.json")}
    c = ca.candidates
    ok("ranks_contiguous", [x.rank for x in c] == list(range(1, len(c) + 1)))
    ok("at_most_max_candidates", len(c) <= int(s["candidate"]["max_candidates"]))
    max_len = float(s["candidate"]["max_window_seconds"]) + 2 * float(s["candidate"]["pad_seconds"]) + 1e-6
    ok("intervals_valid", all(0 <= x.interval[0] <= x.interval[1] <= clip_s + 1e-6
                              and x.interval[1] - x.interval[0] <= max_len for x in c),
       [x.interval for x in c])
    ok("participants_exist", all(p.id in ids for x in c for p in x.participants),
       sorted({p.id for x in c for p in x.participants} - ids))
    ok("signal_ids_exist", all(set(g.track_ids) <= ids for x in c for g in x.signals))
    ok("signals_inside_clip", all(0 <= g.timestamp_seconds <= clip_s + 1e-6 for x in c for g in x.signals))
    ok("every_candidate_has_two_kinds_of_evidence", all(len({g.name for g in x.signals}) >= 2 for x in c))
    ok("overall_status", ca.status == (c[0].status if c else CandidateStatus.no_candidate))
    ok("moving_camera_never_certain", not moving or all(x.status != CandidateStatus.candidate for x in c))
    mf = int(cfg.vlm.get("max_frames", 16))
    ok("selected_frames_valid", all(len(x.selected_frames) <= mf and set(x.selected_frames) <= set(ts) for x in c))
    ev = out / "selected_evidence"
    idx = json.loads((ev / "index.json").read_text(encoding="utf-8"))
    want = {f"frame_{f:06d}.jpg" for x in c for f in x.selected_frames}
    have = {p.name for p in ev.glob("frame_*.jpg")}
    ok("evidence_files_match_index", have == want
       and [e["frames"] for e in idx["candidates"]] == [[f"frame_{f:06d}.jpg" for f in x.selected_frames] for x in c],
       {"missing": sorted(want - have)[:5], "orphans": sorted(have - want)[:5]})
    if want:   # evidence must be the MASKED frame (privacy): compare one file with the anonymized video
        f0 = sorted(want)[0]
        fid = int(f0[6:12])
        ref = read_frames_at(out / "anonymized_video.mp4", [fid])[fid][1].astype(np.float32)
        img = cv2.imread(str(ev / f0)).astype(np.float32)
        ok("evidence_is_masked_frame", img.shape == ref.shape and float(np.mean(np.abs(img - ref))) < 3.0)
    summ = json.loads((out / "phase3" / "summary.json").read_text(encoding="utf-8"))
    with open(out / "phase3" / "signals.csv", encoding="utf-8") as f:
        nsig = sum(1 for _ in csv.DictReader(f))
    ok("summary_consistent", summ["candidates"] == len(c) and summ["status"] == ca.status.value and summ["signals"] == nsig)
    return res


if __name__ == "__main__":
    cfg = load_config()
    out_root = REPO_ROOT / cfg.project.output_dir
    vet = REPO_ROOT / "data" / "clip_vetting.csv"
    with open(vet, encoding="utf-8") as f:
        moving = {v["clip_id"] for v in csv.DictReader(f) if v["fixed_camera"] == "False"}
    report, failed = {}, 0
    for r in load_manifest(REPO_ROOT / cfg.project.manifest_path):
        out = out_root / r.clip_id
        if not (out / "phase3").exists():
            continue
        res = check_clip(out, cfg, r.clip_id in moving)
        bad = [k for k, v in res.items() if not v["ok"]]
        failed += bool(bad)
        report[r.clip_id] = res
        print(f"{r.clip_id:22s} {'OK' if not bad else 'FAIL ' + ', '.join(bad)}"
              + "".join(f"\n    {k}: {res[k].get('detail')}" for k in bad), flush=True)
    (out_root / "phase3_check.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    n_checks = max(len(v) for v in report.values())
    print(f"{len(report) - failed}/{len(report)} clips pass all {n_checks} checks")
    sys.exit(1 if failed else 0)
