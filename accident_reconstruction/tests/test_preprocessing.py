from accrecon.preprocessing import (build_frame_index, check_index_against_video, read_frame_index,
                                    select_keyframes, write_frame_index)
from accrecon.synthetic import SAMPLE_GT


def test_select_keyframes_spacing():
    ts = [i / 25 for i in range(150)]
    k = select_keyframes(ts, 0.5)
    assert k[0] == 0 and k[-1] == 149
    # each keyframe is the first frame at/after a multiple of 0.5 s (no drift)
    for j, i in enumerate(k[:-1]):
        assert ts[i] >= j * 0.5 - 1e-9 and (i == 0 or ts[i - 1] < j * 0.5)
    assert len(k) == 13
    assert select_keyframes([], 0.5) == []


def test_frame_index_matches_video(sample_clip, tmp_path):
    rows = build_frame_index(sample_clip, 0.5)
    assert len(rows) == 150
    assert [r.frame_id for r in rows] == list(range(150))
    assert sum(r.is_vlm_keyframe for r in rows) == 13          # 0, 0.5, ... 5.5 s + last frame
    chk = check_index_against_video(rows, sample_clip)
    assert chk["ok"] and chk["monotonic"] and chk["max_abs_timestamp_error_s"] < 1e-6
    assert abs(rows[75].timestamp_seconds - 75 / SAMPLE_GT["fps"]) < 1e-3
    p = tmp_path / "frame_index.csv"
    write_frame_index(rows, p)
    assert read_frame_index(p) == rows


def test_index_check_detects_mismatch(sample_clip):
    rows = build_frame_index(sample_clip, 0.5)
    rows[10] = rows[10].model_copy(update={"timestamp_seconds": rows[10].timestamp_seconds + 0.2})
    assert not check_index_against_video(rows, sample_clip)["ok"]
    assert not check_index_against_video(rows[:-1], sample_clip)["ok"]
