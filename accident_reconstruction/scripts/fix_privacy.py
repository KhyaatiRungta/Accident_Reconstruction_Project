"""Apply the privacy fixes that need Phase 3 output (see accrecon/privacy_fix.py) to existing outputs.

python scripts/fix_privacy.py --all | --clip-id ID ...   (run Phase 3 first so phase3/vanish_probes.json exists)
The background pipeline (accrecon.pipeline) applies the same fixes automatically after Phase 3.
"""
import argparse
import csv
import json
import sys

import yaml

from accrecon.config import REPO_ROOT, load_config
from accrecon.manifest import load_manifest
from accrecon.privacy_fix import apply_privacy_fixes

SEARCH = [REPO_ROOT / "data" / "raw", REPO_ROOT / "tests" / "fixtures"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip-id", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--force-rerender", action="store_true", help="re-render even if the mask log is unchanged")
    a = ap.parse_args()
    cfg = load_config()
    out_root = REPO_ROOT / cfg.project.output_dir
    with open(REPO_ROOT / "data" / "clip_vetting.csv", encoding="utf-8") as f:
        moving = {v["clip_id"] for v in csv.DictReader(f) if v["fixed_camera"] == "False"}
    rows = [r for r in load_manifest(REPO_ROOT / cfg.project.manifest_path) if a.all or (a.clip_id and r.clip_id in a.clip_id)]
    if not rows:
        sys.exit("no matching clips")
    rp = out_root / "privacy_fix.json"
    report = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() and not a.all else {}
    for r in rows:
        out = out_root / r.clip_id
        video = next((d / r.filename for d in SEARCH if (d / r.filename).exists()), None)
        if video is None or not (out / "mask_log.csv").exists():
            continue
        lp = REPO_ROOT / "data" / "labels" / f"{r.clip_id}.yaml"
        label = yaml.safe_load(lp.read_text(encoding="utf-8")) if lp.exists() else None   # timeline plot only
        report[r.clip_id] = apply_privacy_fixes(video, out, cfg, moving_camera=r.clip_id in moving,
                                                log=lambda m: print(m, flush=True), label=label,
                                                force=a.force_rerender)
    rp.write_text(json.dumps(report, indent=1), encoding="utf-8")
