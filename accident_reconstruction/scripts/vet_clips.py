"""Vet every clip in the manifest: properties + camera stability -> data/clip_vetting.csv

python scripts/vet_clips.py [--preview]   (--preview also (re)writes the Phase 0 preview per clip)
"""
import argparse
import csv
from pathlib import Path

from accrecon.camera_motion import motion_profile, summarize
from accrecon.config import REPO_ROOT, load_config
from accrecon.manifest import load_manifest
from accrecon.preview import preview_clip
from accrecon.schemas import InputMetadata
from accrecon.video_io import probe_video

SEARCH = [REPO_ROOT / "data" / "raw", REPO_ROOT / "tests" / "fixtures"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--preview", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    rows = []
    for r in load_manifest(REPO_ROOT / cfg.project.manifest_path):
        path = next((d / r.filename for d in SEARCH if (d / r.filename).exists()), None)
        if path is None:
            rows.append({"clip_id": r.clip_id, "status": "MISSING FILE"}); continue
        p = probe_video(path)
        s = summarize(motion_profile(path))
        rows.append({"clip_id": r.clip_id, "incident_type": r.incident_type.value, "status": "ok",
                     "w": p.width, "h": p.height, "fps": round(p.fps, 2), "frames": p.frame_count,
                     "seconds": p.duration_seconds, "vfr": p.variable_frame_rate_suspected,
                     "fixed_camera": s["fixed_camera"], "p95_shift_px": round(s["p95_step_shift_px"], 2),
                     "jumps": len(s["suspected_cut_or_jump_frames"])})
        if a.preview:
            preview_clip(path, InputMetadata(clip_id=r.clip_id, source_video=r.filename, notes=r.notes),
                         REPO_ROOT / cfg.project.output_dir)
        print(rows[-1])
    out = REPO_ROOT / "data" / "clip_vetting.csv"
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(f"written {out}")
