"""Manage data/manifest.csv.

python scripts/manifest_tool.py add VIDEO --clip-id ID --source S --licence L --incident-type T [--scene-type ..] [--split dev]
python scripts/manifest_tool.py count
python scripts/manifest_tool.py show
"""
import argparse

from accrecon.config import REPO_ROOT, load_config
from accrecon.manifest import add_clip, count_by_incident_type, load_manifest, save_manifest

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("video"); a.add_argument("--clip-id", required=True)
    a.add_argument("--source", required=True); a.add_argument("--licence", required=True)
    a.add_argument("--incident-type", required=True); a.add_argument("--scene-type")
    a.add_argument("--known-label"); a.add_argument("--split", default="unassigned"); a.add_argument("--notes")
    a.add_argument("--licence-verified", action="store_true")
    sub.add_parser("count"); sub.add_parser("show")
    args = ap.parse_args()

    path = REPO_ROOT / load_config().project.manifest_path
    rows = load_manifest(path)
    if args.cmd == "add":
        r = add_clip(rows, args.video, args.clip_id, args.source, args.licence, args.incident_type,
                     scene_type=args.scene_type, known_label=args.known_label, split=args.split,
                     notes=args.notes, licence_verified=args.licence_verified)
        save_manifest(rows, path)
        print(r.model_dump_json(indent=2))
    elif args.cmd == "count":
        for k, v in count_by_incident_type(rows).items():
            print(f"{k:18s} {v}")
    else:
        for r in rows:
            print(r.model_dump_json())
