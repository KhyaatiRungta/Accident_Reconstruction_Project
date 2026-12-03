import cv2
import numpy as np

from accrecon.camera_motion import motion_profile, summarize


def _textured(h=360, w=640, seed=0):
    rng = np.random.default_rng(seed)
    img = (rng.random((h // 8, w // 8, 3)) * 255).astype(np.uint8)
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_NEAREST)


def _write(path, frames, fps=25):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (frames[0].shape[1], frames[0].shape[0]))
    for f in frames:
        vw.write(f)
    vw.release()


def test_fixed_vs_panning(tmp_path):
    base = _textured(720, 1280)
    fixed = [base[100:460, 100:740].copy() for _ in range(60)]
    pan = [base[100:460, 100 + 4 * i:740 + 4 * i].copy() for i in range(60)]  # 4 px/frame pan
    _write(tmp_path / "fixed.mp4", fixed)
    _write(tmp_path / "pan.mp4", pan)
    assert summarize(motion_profile(tmp_path / "fixed.mp4"))["fixed_camera"] is True
    s = summarize(motion_profile(tmp_path / "pan.mp4"))
    assert s["fixed_camera"] is False and s["median_step_shift_px"] > 10


def test_synthetic_sample_is_fixed(sample_clip):
    assert summarize(motion_profile(sample_clip))["fixed_camera"] is True
