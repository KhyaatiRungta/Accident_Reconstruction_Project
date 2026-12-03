"""Environment check: python scripts/env_check.py  -> prints a table and writes outputs/env_check.json"""
import json
import tempfile
from pathlib import Path

from accrecon.config import REPO_ROOT, load_config
from accrecon.run_record import hardware_info, package_versions


def check() -> dict:
    res = {"packages": package_versions(), "hardware": hardware_info(), "checks": {}}
    c = res["checks"]
    try:
        load_config(); c["config_valid"] = True
    except Exception as e:  # noqa: BLE001
        c["config_valid"] = f"FAIL: {e}"
    try:
        import cv2
        from accrecon.synthetic import make_sample_clip
        from accrecon.video_io import probe_video
        with tempfile.TemporaryDirectory() as d:
            p = make_sample_clip(Path(d) / "t.mp4", seconds=1.0)
            pr = probe_video(p)
            c["opencv_video_write_read"] = pr.frame_count == 25
        c["opencv_ffmpeg_backend"] = "FFMPEG" in cv2.getBuildInformation()
    except Exception as e:  # noqa: BLE001
        c["opencv_video_write_read"] = f"FAIL: {e}"
    try:
        import imageio_ffmpeg
        c["ffmpeg_binary"] = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as e:  # noqa: BLE001
        c["ffmpeg_binary"] = f"FAIL: {e}"
    try:
        import ultralytics  # noqa: F401
        c["ultralytics_import"] = True
    except Exception as e:  # noqa: BLE001
        c["ultralytics_import"] = f"FAIL: {e}"
    c["qwen3_vl_4b_local"] = "not feasible (no CUDA GPU) -> Colab T4 or hosted endpoint in Phase 4"
    return res


if __name__ == "__main__":
    r = check()
    out = REPO_ROOT / "outputs" / "env_check.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(r, indent=2), encoding="utf-8")
    for k, v in {**r["packages"], **r["checks"]}.items():
        print(f"{k:28s} {v}")
    print(f"\nhardware: {r['hardware']}\nwritten: {out}")
