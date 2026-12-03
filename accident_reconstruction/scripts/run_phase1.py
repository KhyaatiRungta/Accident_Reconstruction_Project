"""Run Phase 1 (frame index + privacy masking) on manifest clips.

python scripts/run_phase1.py --all
python scripts/run_phase1.py --clip-id cadp_000339 [--reuse-mask-log]
"""
import argparse
import json
import sys
import time

from accrecon.config import REPO_ROOT, load_config
from accrecon.manifest import load_manifest
from accrecon.phase1 import run_phase1
from accrecon.privacy import build_detectors

SEARCH = [REPO_ROOT / "data" / "raw", REPO_ROOT / "tests" / "fixtures"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip-id", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--reuse-mask-log", action="store_true", help="re-render masks without re-detecting")
    a = ap.parse_args()
    cfg = load_config()
    rows = [r for r in load_manifest(REPO_ROOT / cfg.project.manifest_path)
            if a.all or (a.clip_id and r.clip_id in a.clip_id)]
    if not rows:
        sys.exit("no matching clips")
    dets = None if a.reuse_mask_log else build_detectors(cfg)  # load models once
    results = {}
    for r in rows:
        path = next((d / r.filename for d in SEARCH if (d / r.filename).exists()), None)
        if path is None:
            print(f"[{r.clip_id}] MISSING {r.filename}", flush=True)
            continue
        t = time.time()
        try:
            s = run_phase1(path, r.clip_id, cfg, REPO_ROOT / cfg.project.output_dir, detectors=dets,
                           reuse_mask_log=a.reuse_mask_log, log=lambda m: print(m, flush=True))
            results[r.clip_id] = {k: s[k] for k in ("frames", "mask_regions_total", "regions_by_type", "total_seconds")}
        except Exception as e:  # keep going; report at the end
            results[r.clip_id] = {"error": repr(e)}
            print(f"[{r.clip_id}] ERROR {e!r}", flush=True)
    print(json.dumps(results, indent=1))
