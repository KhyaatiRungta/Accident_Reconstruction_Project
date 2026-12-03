"""Build evaluation clips (data/raw/<clip_id>.mp4) from downloaded source material.

1. CADP 'automatic/segments' pieces joined into continuous clips (lossless stream copy).
2. CADP 'extracted_frames' JPG sequences (fps ASSUMED, undocumented by CADP).
3. UA-DETRAC JPG sequences (25 fps, documented) for no-incident traffic.

The CADP Drive cuts each YouTube compilation into short pieces at scene changes. For a
single fixed-camera view the consecutive pieces are joined back together here.
Inputs: data/raw/cadp/segments/<youtube_id>/segments-NNN.mp4 (downloaded from the CADP Drive).
Outputs: data/raw/<clip_id>.mp4 (git-ignored, research use only, never redistributed).

python scripts/build_clips.py [--only CLIP_ID ...]
"""
import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[1]
SEG = ROOT / "data" / "raw" / "cadp" / "segments"

# clip_id -> (youtube id, segment numbers forming one continuous fixed-camera view)
CLIPS = {
    "cadp_0IPAgFHyRVI_s001-011": ("0IPAgFHyRVI", range(1, 12)),
    "cadp_08PPPXtzN4A_s001-003": ("08PPPXtzN4A", range(1, 4)),
}


def concat(parts: list[Path], out: Path) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        for p in parts:
            f.write(f"file '{p.as_posix()}'\n")
        lst = f.name
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                    "-i", lst, "-c", "copy", str(out)], check=True)
    Path(lst).unlink()


# CADP 'extracted_frames/<folder>/N.jpg' sequences. The frame rate of these sequences is
# NOT documented by CADP, so ASSUMED_FPS is an assumption; timestamps for these clips
# are approximate and the manifest says so.
FRAMES = ROOT / "data" / "raw" / "cadp" / "frames"
ASSUMED_FPS = 30
# Per-clip frame rate where it can be estimated (e.g. from an on-screen clock); else ASSUMED_FPS.
FPS_OVERRIDE = {"000351": 25.0}  # OSD clock: f68 10:35:03 -> f408 10:35:17 => ~24-25 fps
FRAME_CLIPS = {f"cadp_frames_{k}": k for k in
               ["000264", "000339", "000351", "000198", "000237", "000318", "000309", "000222"]}

UADETRAC = ROOT / "data" / "raw" / "ua_detrac"
UADETRAC_FPS = 25  # documented by UA-DETRAC
UADETRAC_CLIPS = {"uadetrac_MVI_39501": "detrac_69_MVI_39501", "uadetrac_MVI_39511": "detrac_70_MVI_39511",
                  "uadetrac_MVI_39361": "detrac_66_MVI_39361",  # first 500 frames only
                  "uadetrac_MVI_40773": "detrac_82_MVI_40773"}  # first 500 frames, night


def frames_to_video(folder: Path, out: Path, fps: float, pattern: str = "{}.jpg", start: int = 0) -> None:
    """Near-lossless H.264 (crf 10) from a contiguous numbered JPG sequence."""
    n = len(list(folder.glob("*.jpg")))
    missing = [i for i in range(start, start + n) if not (folder / pattern.format(i)).exists()]
    if missing:
        raise FileNotFoundError(f"{folder}: frames not contiguous, missing {missing[:5]}")
    ff_pattern = pattern.replace("{:05d}", "%05d").replace("{}", "%d")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-framerate", str(fps),
                    "-start_number", str(start), "-i", str(folder / ff_pattern), "-c:v", "libx264", "-crf", "10",
                    "-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", str(out)], check=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--only", nargs="*")
    only = ap.parse_args().only
    want = lambda c: not only or c in only  # noqa: E731
    for clip_id, (yt, nums) in CLIPS.items():
        if not want(clip_id):
            continue
        parts = [SEG / yt / f"segments-{n:03d}.mp4" for n in nums]
        out = ROOT / "data" / "raw" / f"{clip_id}.mp4"
        concat(parts, out)
        print(f"wrote {out}")
    for clip_id, folder in FRAME_CLIPS.items():
        if not want(clip_id) or not (FRAMES / folder).exists():
            continue
        out = ROOT / "data" / "raw" / f"{clip_id}.mp4"
        fps = FPS_OVERRIDE.get(folder, ASSUMED_FPS)
        frames_to_video(FRAMES / folder, out, fps)
        how = "estimated from on-screen clock" if folder in FPS_OVERRIDE else "ASSUMED"
        print(f"wrote {out} (fps {fps}, {how})")
    for clip_id, folder in UADETRAC_CLIPS.items():
        if not want(clip_id) or not (UADETRAC / folder).exists():
            continue
        out = ROOT / "data" / "raw" / f"{clip_id}.mp4"
        frames_to_video(UADETRAC / folder, out, UADETRAC_FPS, pattern="img{:05d}.jpg", start=1)
        print(f"wrote {out} ({UADETRAC_FPS} fps, documented)")
