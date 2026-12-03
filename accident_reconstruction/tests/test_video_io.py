import json

from accrecon.preview import preview_clip
from accrecon.schemas import InputMetadata
from accrecon.synthetic import SAMPLE_GT
from accrecon.video_io import iter_frames, probe_video


def test_probe_matches_ground_truth(sample_clip):
    p = probe_video(sample_clip)
    assert p.width == SAMPLE_GT["width"] and p.height == SAMPLE_GT["height"]
    assert abs(p.fps - SAMPLE_GT["fps"]) < 1e-6
    assert p.frame_count == int(SAMPLE_GT["fps"] * SAMPLE_GT["duration_seconds"])
    assert abs(p.duration_seconds - SAMPLE_GT["duration_seconds"]) < 0.05
    assert not p.variable_frame_rate_suspected


def test_timestamps_monotonic_and_match_index(sample_clip):
    fps = SAMPLE_GT["fps"]
    prev = -1
    for fid, ts, _ in iter_frames(sample_clip):
        assert ts > prev
        assert abs(ts - fid / fps) < 1e-3
        prev = ts


def test_preview_reproducible(sample_clip, tmp_path):
    meta = InputMetadata(clip_id="synthetic_001", source_video=sample_clip.name)
    a = preview_clip(sample_clip, meta, tmp_path / "a")
    b = preview_clip(sample_clip, meta, tmp_path / "b")
    for f in ["video_properties.json", "frame_strip_index.json"]:
        ja = json.loads((a / f).read_text()); jb = json.loads((b / f).read_text())
        if isinstance(ja, dict):  # output path legitimately differs between runs
            ja.pop("path"); jb.pop("path")
        assert ja == jb
    assert (a / "frame_strip.png").read_bytes() == (b / "frame_strip.png").read_bytes()
    assert (a.parent / "input_metadata.json").exists()
