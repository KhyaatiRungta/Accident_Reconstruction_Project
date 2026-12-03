"""Run Phase 3 (incident candidates) on manifest clips. Needs Phase 1 + 2 outputs.

python scripts/run_phase3.py --all
python scripts/run_phase3.py --clip-id cadp_000198
Reference labels (data/labels/<clip_id>.yaml) are only drawn on the timeline plot, never used for candidates.
"""
import argparse
import csv
import json
import sys
import time

import yaml

from accrecon.config import REPO_ROOT, load_config
from accrecon.manifest import load_manifest
from accrecon.phase3 import run_phase3

SEARCH = [REPO_ROOT / "data" / "raw", REPO_ROOT / "tests" / "fixtures"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip-id", nargs="*")
    ap.add_argument("--all", action="store_true")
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
    results, t_all = {}, time.time()
    for r in rows:
        path = next((d / r.filename for d in SEARCH if (d / r.filename).exists()), None)
        if path is None or not (out_root / r.clip_id / "tracks.json").exists():
            print(f"[{r.clip_id}] SKIPPED (missing video or Phase 2 outputs)", flush=True)
            continue
        lp = REPO_ROOT / "data" / "labels" / f"{r.clip_id}.yaml"
        label = yaml.safe_load(lp.read_text(encoding="utf-8")) if lp.exists() else None
        try:
            s = run_phase3(path, r.clip_id, cfg, out_root, log=lambda m: print(m, flush=True),
                           moving_camera=r.clip_id in moving, label=label)
            results[r.clip_id] = {"candidates": s["candidates"], "status": s["status"], "top": s["top"],
                                  "seconds": s["seconds"]}
        except Exception as e:  # keep going; report at the end
            results[r.clip_id] = {"error": repr(e)}
            print(f"[{r.clip_id}] ERROR {e!r}", flush=True)
    print(json.dumps(results, indent=1))
    print(f"total {time.time() - t_all:.0f}s")
