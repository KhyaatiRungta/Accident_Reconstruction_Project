"""Add primary-detector passes at extra inference sizes to EXISTING mask logs, then re-render.

Used after the Phase 1 audit (small/far plates missed at imgsz 960). Cheaper than a full
re-run: YuNet and head-from-person entries are kept as they are.

python scripts/augment_mask_log.py --imgsz 1600 [--clip-id ...]
"""
import argparse
import time

from accrecon.config import REPO_ROOT, load_config
from accrecon.manifest import load_manifest
from accrecon.phase1 import run_phase1
from accrecon.privacy import detect_video, primary_detectors, read_mask_log, write_mask_log

SEARCH = [REPO_ROOT / "data" / "raw", REPO_ROOT / "tests" / "fixtures"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--imgsz", type=int, nargs="+", required=True)
    ap.add_argument("--clip-id", nargs="*")
    a = ap.parse_args()
    cfg = load_config()
    out_root = REPO_ROOT / cfg.project.output_dir
    dets = primary_detectors(cfg, a.imgsz)
    names = {d.name for d in dets}
    for r in load_manifest(REPO_ROOT / cfg.project.manifest_path):
        if a.clip_id and r.clip_id not in a.clip_id:
            continue
        video = next((d / r.filename for d in SEARCH if (d / r.filename).exists()), None)
        log_path = out_root / r.clip_id / "mask_log.csv"
        if video is None or not log_path.exists():
            print(f"[{r.clip_id}] skipped (no video or no mask log)", flush=True)
            continue
        t = time.time()
        log = [e for e in read_mask_log(log_path) if e.detector not in names]  # idempotent
        for e in log:  # legacy name from before multi-size support
            if e.detector == "h_held_yolo26m":
                e.detector = "h_held_yolo26m@960"
        def prog(i, n):
            if i % max(1, n // 5) == 0 or i == n:
                print(f"[{r.clip_id}] extra pass {i}/{n}", flush=True)
        extra = detect_video(video, dets, progress=prog)
        write_mask_log(log + extra, log_path)
        print(f"[{r.clip_id}] +{len(extra)} regions from {sorted(names)} in {time.time() - t:.0f}s", flush=True)
        run_phase1(video, r.clip_id, cfg, out_root, reuse_mask_log=True, log=lambda m: print(m, flush=True))
