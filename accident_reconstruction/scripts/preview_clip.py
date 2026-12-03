"""Phase 0 preview of one clip.

python scripts/preview_clip.py VIDEO --clip-id clip_001 [--camera-id CAM1] [--location "..."] [--datetime "..."] [--notes "..."]
"""
import argparse
from pathlib import Path

from accrecon.config import REPO_ROOT, load_config
from accrecon.preview import preview_clip
from accrecon.run_record import save_run, start_run
from accrecon.schemas import InputMetadata

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--clip-id", required=True)
    ap.add_argument("--camera-id")
    ap.add_argument("--location")
    ap.add_argument("--datetime")
    ap.add_argument("--notes")
    a = ap.parse_args()
    cfg = load_config()
    out_root = REPO_ROOT / cfg.project.output_dir
    meta = InputMetadata(clip_id=a.clip_id, source_video=Path(a.video).name, camera_id=a.camera_id,
                         location_description=a.location, incident_datetime=a.datetime, notes=a.notes)
    rec = start_run(out_root / a.clip_id, a.clip_id, REPO_ROOT / "configs" / "config.yaml", "phase0_preview")
    p0 = preview_clip(a.video, meta, out_root)
    rec["outputs"] = [str(p0)]
    save_run(rec, out_root / a.clip_id)
    print(f"preview written to {p0 / 'preview.html'}")
