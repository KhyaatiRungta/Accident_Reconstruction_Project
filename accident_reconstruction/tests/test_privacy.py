import cv2
import numpy as np
import pytest

from accrecon.config import load_config
from accrecon.phase1 import run_phase1
from accrecon.privacy import (apply_masks, detect_frame, expand_box, head_box, held_boxes, read_mask_log,
                              write_mask_log)
from accrecon.schemas import MaskLogEntry
from accrecon.video_io import iter_frames


class FakeDetector:
    """Reports a fixed 'plate' box over the burned-in caption (textured) on every frame."""
    name = "fake"

    def __call__(self, img):
        return [("plate", (5.0, 335.0, 200.0, 358.0), 0.9)]


class FlakyFace:
    name = "flaky"

    def __init__(self):
        self.i = -1

    def __call__(self, img):
        self.i += 1
        return [("face", (10.0, 10.0, 40.0, 40.0), 0.5)] if self.i % 4 == 0 else []


def _textured(h=200, w=300):
    rng = np.random.default_rng(1)
    return cv2.resize((rng.random((h // 4, w // 4, 3)) * 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)


def test_apply_masks_changes_only_region():
    img = _textured()
    out = apply_masks(img, [(100, 50, 160, 110)], expand=0.0)
    x1, y1, x2, y2 = expand_box((100, 50, 160, 110), 0.0, 300, 200)
    inside = np.abs(out[y1:y2, x1:x2].astype(int) - img[y1:y2, x1:x2]).mean()
    outside = out.copy(); outside[y1:y2, x1:x2] = img[y1:y2, x1:x2]
    assert inside > 20                       # strongly altered
    assert np.array_equal(outside, img)      # nothing else touched


def test_pixelate_and_tiny_and_edge_boxes():
    img = _textured()
    out = apply_masks(img, [(0, 0, 50, 50)], method="pixelate", expand=0.0)
    assert not np.array_equal(out[:50, :50], img[:50, :50])
    out2 = apply_masks(img, [(290, 190, 400, 400), (5, 5, 5.5, 5.5)])  # beyond edge, degenerate
    assert out2.shape == img.shape


def test_expand_box_clamped():
    assert expand_box((0, 0, 10, 10), 0.5, 12, 12) == (0, 0, 12, 12)


def test_head_box_top_of_person():
    hx1, hy1, hx2, hy2 = head_box((100, 50, 140, 150), 0.2, 0.5)
    assert hy1 == 50 and hy2 == pytest.approx(70) and hx1 == pytest.approx(110) and hx2 == pytest.approx(130)


def test_detect_frame_clips_and_skips_degenerate():
    class D:
        name = "d"
        def __call__(self, img):
            return [("face", (-20, -20, 30, 30), 1.2), ("plate", (50, 50, 50.2, 60), 0.5)]
    e = detect_frame(np.zeros((100, 100, 3), np.uint8), 3, 0.12, [D()])
    assert len(e) == 1 and e[0].bbox_xyxy == (0, 0, 30, 30) and e[0].confidence == 1.0


def test_held_boxes_covers_neighbours():
    log = [MaskLogEntry(frame_id=10, timestamp_seconds=0.4, region_type="face", bbox_xyxy=(0, 0, 5, 5),
                        confidence=0.5, detector="x")]
    hb = held_boxes(log, 2)
    assert set(hb) == {8, 9, 10, 11, 12}


def test_mask_log_roundtrip(tmp_path):
    log = [MaskLogEntry(frame_id=1, timestamp_seconds=0.04, region_type="plate", bbox_xyxy=(1.5, 2, 30, 40),
                        confidence=0.77, detector="fake")]
    write_mask_log(log, tmp_path / "m.csv")
    assert read_mask_log(tmp_path / "m.csv") == log


def test_run_phase1_end_to_end(sample_clip, tmp_path):
    cfg = load_config()
    s = run_phase1(sample_clip, "synthetic_001", cfg, tmp_path, detectors=[FakeDetector(), FlakyFace()], log=lambda m: None)
    out = tmp_path / "synthetic_001"
    assert s["frame_index_check"]["ok"]
    assert s["frames"] == 150 and s["vlm_keyframes"] == 13
    assert (out / "anonymized_video.mp4").exists() and (out / "phase1" / "report.html").exists()
    assert len(list((out / "privacy_masked" / "keyframes").glob("*.jpg"))) == 13
    # hold=2 with a detection every 4th frame -> the face region is masked on every frame
    assert s["frames_masked_incl_hold"] == 150
    # masked video: same frame count, plate region blurred, rest unchanged
    orig = {i: f for i, _, f in iter_frames(sample_clip)}
    n = 0
    for i, _, f in iter_frames(out / "anonymized_video.mp4"):
        n += 1
        if i == 20:
            assert np.abs(f[338:356, 10:190].astype(int) - orig[20][338:356, 10:190]).mean() > 5
    assert n == 150
    # reuse path: re-render without detectors
    s2 = run_phase1(sample_clip, "synthetic_001", cfg, tmp_path, reuse_mask_log=True, log=lambda m: None)
    assert s2["mask_regions_total"] == s["mask_regions_total"]


def test_head_box_lying_person_masks_whole_box():
    assert head_box((100, 200, 200, 240)) == (100, 200, 200, 240)   # wide box: person lying down


def test_oversized_lying_box_is_masked_at_both_ends_not_whole():
    from accrecon.privacy import lying_regions
    W, H = 1280, 720
    assert lying_regions((1000, 400, 1150, 480), W, H) == [(1000, 400, 1150, 480)]   # a real lying person: whole box
    assert lying_regions((100, 100, 130, 200), W, H) == [(100, 100, 130, 200)]       # upright head box: unchanged
    regs = lying_regions((946, 210, 1233, 414), W, H)     # 000339 f62: person merged with the minibus front
    assert len(regs) == 2
    (l1, t1, r1, b1), (l2, t2, r2, b2) = regs
    assert l1 == 946 and r2 == 1233                         # one square at each end (the head is at one end)
    assert (r1 - l1) * (b1 - t1) + (r2 - l2) * (b2 - t2) < 0.25 * (1233 - 946) * (414 - 210)
