"""Stage 2: frame index (native FPS) + sparse VLM keyframe selection.

Two products (decision log):
  (a) CV stages use EVERY frame of the original video. frame_index.csv maps
      frame_id <-> container timestamp; frames are decoded on demand from the original
      (config preprocessing.write_cv_frames=false avoids duplicating them as JPGs).
  (b) a sparse keyframe set (every N seconds) for the VLM. Keyframes are written only
      AFTER privacy masking (see privacy.py), never raw.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .schemas import FrameIndexRow
from .video_io import iter_frames

FRAME_INDEX_FIELDS = list(FrameIndexRow.model_fields.keys())


def select_keyframes(timestamps: list[float], every_n_seconds: float) -> list[int]:
    """Indices of the first frame at or after each multiple of every_n_seconds (always incl. first & last).

    Targets are anchored at t0 + k*every_n_seconds (no drift when the period is not a whole
    number of frames)."""
    if not timestamps:
        return []
    t0, picks, k = timestamps[0], [], 0
    for i, t in enumerate(timestamps):
        if t + 1e-9 >= t0 + k * every_n_seconds:
            picks.append(i)
            k = int((t - t0 + 1e-9) // every_n_seconds) + 1
    if picks[-1] != len(timestamps) - 1:
        picks.append(len(timestamps) - 1)
    return picks


def build_frame_index(video: str | Path, every_n_seconds: float = 0.5,
                      timestamps_source: str = "container") -> list[FrameIndexRow]:
    ts = [t for _, t, _ in iter_frames(video, timestamps_source)]
    keys = set(select_keyframes(ts, every_n_seconds))
    name = Path(video).name
    return [FrameIndexRow(frame_id=i, timestamp_seconds=round(t, 6), source_video=name,
                          is_vlm_keyframe=i in keys) for i, t in enumerate(ts)]


def write_frame_index(rows: list[FrameIndexRow], path: str | Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FRAME_INDEX_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow(r.model_dump())


def read_frame_index(path: str | Path) -> list[FrameIndexRow]:
    with open(path, newline="", encoding="utf-8") as f:
        return [FrameIndexRow.model_validate({**r, "is_vlm_keyframe": r["is_vlm_keyframe"] == "True"})
                for r in csv.DictReader(f)]


def check_index_against_video(rows: list[FrameIndexRow], video: str | Path, tol: float = 1e-3) -> dict:
    """Gate check: re-decode the original and confirm every frame's timestamp matches the index."""
    ts = np.array([t for _, t, _ in iter_frames(video)])
    idx = np.array([r.timestamp_seconds for r in rows])
    same_len = len(ts) == len(idx)
    max_err = float(np.max(np.abs(ts - idx))) if same_len and len(ts) else None
    return {"frames_video": int(len(ts)), "frames_index": int(len(idx)), "same_length": same_len,
            "max_abs_timestamp_error_s": max_err,
            "monotonic": bool(np.all(np.diff(idx) > 0)) if len(idx) > 1 else True,
            "ok": bool(same_len and max_err is not None and max_err <= tol)}
