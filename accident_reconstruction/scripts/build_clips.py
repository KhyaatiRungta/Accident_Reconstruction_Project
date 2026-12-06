"""Build evaluation clips (data/raw/<clip_id>.mp4) from downloaded source material.

1. CADP 'automatic/segments' pieces joined into continuous clips (lossless stream copy).
2. CADP 'extracted_frames' JPG sequences (fps ASSUMED, undocumented by CADP).
3. UA-DETRAC JPG sequences (25 fps, documented) for no-incident traffic.
4. Wikimedia Commons fixed-camera traffic videos (CC BY-SA 4.0), cut to a fixed span and re-encoded.
   These are the Phase 7 HELD-OUT clips: added after every threshold was frozen, never used for tuning.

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
               ["000264", "000339", "000351", "000198", "000237", "000318", "000309", "000222", "000246",
                "000106", "000157", "000327", "000344", "000548", "000854",
                # Phase 7 held-out set 3 (2026-12-06): labels frozen before any run
                "000000", "000204", "000267", "000301", "000314", "000323", "000331", "000352", "000391", "000977",
                "001117", "001207", "001266", "001309", "001368",
                # Phase 7 development clips for the re-tuning (2026-12-06)
                "000029", "000042", "000051", "000119", "000136", "000161", "000212", "000221", "000297", "000403",
                "000433", "000561", "000607", "000658", "000697", "000756", "000760", "000824", "000850", "000858",
                "000879", "000913", "001096", "001113", "001249", "001292", "001300", "001304", "001343", "001372",
                "001406"]}

UADETRAC = ROOT / "data" / "raw" / "ua_detrac"
UADETRAC_FPS = 25  # documented by UA-DETRAC
UADETRAC_CLIPS = {"uadetrac_MVI_39501": "detrac_69_MVI_39501", "uadetrac_MVI_39511": "detrac_70_MVI_39511",
                  "uadetrac_MVI_39361": "detrac_66_MVI_39361",  # first 500 frames only
                  "uadetrac_MVI_40773": "detrac_82_MVI_40773",  # first 500 frames, night
                  # 2026-12-06, first 500 frames each: normal traffic for false alarms (4 held-out, 4 development)
                  "uadetrac_MVI_39311": "detrac_65_MVI_39311", "uadetrac_MVI_39401": "detrac_68_MVI_39401",
                  "uadetrac_MVI_40701": "detrac_71_MVI_40701", "uadetrac_MVI_40743": "detrac_76_MVI_40743",
                  "uadetrac_MVI_40855": "detrac_91_MVI_40855", "uadetrac_MVI_40864": "detrac_93_MVI_40864",
                  "uadetrac_MVI_40892": "detrac_95_MVI_40892", "uadetrac_MVI_40903": "detrac_98_MVI_40903"}


COMMONS = ROOT / "data" / "raw" / "commons"
# clip_id -> (Commons file, start s, end s or None). Spans fixed BEFORE any pipeline run (Phase 7, 2026-12-05).
COMMONS_CLIPS = {
    "commons_chiangmai_intersection": ("A_intersection_with_traffic_in_Chiang_Mai,_Thailand.ogv", 0.0, None),
    # 20 s span (same length as the UA-DETRAC clips) containing the closest pass and the truck that fills the view
    "commons_adare_roundabout": ("Adare_Roundabout_2016-09-03_08_795.ogv", 24.0, 44.0),
}


def cut_video(src: Path, out: Path, start: float, end: float | None) -> None:
    """Re-encode a span near-losslessly (H.264 crf 10) at the source's constant frame rate."""
    import cv2
    fps = cv2.VideoCapture(str(src)).get(cv2.CAP_PROP_FPS)
    span = ["-ss", f"{start:.3f}"] + (["-to", f"{end:.3f}"] if end is not None else [])
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(src), *span, "-an",
                    "-fps_mode", "cfr", "-r", f"{fps:.5f}", "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                    str(out)], check=True)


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
    for clip_id, (name, t0, t1) in COMMONS_CLIPS.items():
        if not want(clip_id) or not (COMMONS / name).exists():
            continue
        out = ROOT / "data" / "raw" / f"{clip_id}.mp4"
        cut_video(COMMONS / name, out, t0, t1)
        print(f"wrote {out} ({name}, {t0}-{t1 if t1 is not None else 'end'} s)")
