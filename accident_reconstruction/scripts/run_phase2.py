"""Run Phase 2 (detection + tracking + trajectories + track-based plate masking) on manifest clips.

Needs Phase 1 outputs (frame_index.csv, mask_log.csv, anonymized_video.mp4) for each clip.
python scripts/run_phase2.py --all
python scripts/run_phase2.py --clip-id cadp_000339
"""
import argparse
import csv
import json
import sys
import time

from ultralytics import YOLO

from accrecon.config import REPO_ROOT, load_config, weights_path
from accrecon.manifest import load_manifest
from accrecon.phase2 import run_phase2, write_links

SEARCH = [REPO_ROOT / "data" / "raw", REPO_ROOT / "tests" / "fixtures"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip-id", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--links-only", action="store_true", help="recompute link suggestions from existing tracks")
    a = ap.parse_args()
    cfg = load_config()
    out_root = REPO_ROOT / cfg.project.output_dir
    rows = [r for r in load_manifest(REPO_ROOT / cfg.project.manifest_path)
            if a.all or (a.clip_id and r.clip_id in a.clip_id)]
    if not rows:
        sys.exit("no matching clips")
    vet = REPO_ROOT / "data" / "clip_vetting.csv"
    moving = set()
    if vet.exists():
        with open(vet, encoding="utf-8") as f:
            moving = {v["clip_id"] for v in csv.DictReader(f) if v["fixed_camera"] == "False"}
    if a.links_only:
        for r in rows:
            if (out_root / r.clip_id / "tracks.json").exists():
                write_links(out_root / r.clip_id, cfg, log=lambda m: print(m, flush=True))
        sys.exit(0)
    model = YOLO(str(weights_path(cfg, cfg.detection.model)))  # load once
    results, t_all = {}, time.time()
    for r in rows:
        path = next((d / r.filename for d in SEARCH if (d / r.filename).exists()), None)
        if path is None or not (out_root / r.clip_id / "frame_index.csv").exists():
            print(f"[{r.clip_id}] SKIPPED (missing video or Phase 1 outputs)", flush=True)
            continue
        try:
            s = run_phase2(path, r.clip_id, cfg, out_root, model=model, log=lambda m: print(m, flush=True),
                           moving_camera=r.clip_id in moving)
            results[r.clip_id] = {"tracks": s["quality"]["tracks"], "merges": s["quality"]["tracklet_merges"],
                                  "plates_propagated": s["plate_regions_propagated"], "seconds": s["total_seconds"]}
        except Exception as e:  # keep going; report at the end
            results[r.clip_id] = {"error": repr(e)}
            print(f"[{r.clip_id}] ERROR {e!r}", flush=True)
    print(json.dumps(results, indent=1))
    print(f"total {time.time() - t_all:.0f}s")
