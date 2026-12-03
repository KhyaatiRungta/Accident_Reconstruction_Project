"""Video probing and timestamped frame reading.

Timestamps come from the container (CAP_PROP_POS_MSEC) so variable-frame-rate
clips keep a correct frame_id <-> timestamp mapping to the ORIGINAL video.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from .schemas import VideoProperties


def _fourcc_to_str(v: float) -> str:
    i = int(v)
    s = "".join(chr((i >> (8 * k)) & 0xFF) for k in range(4))
    return s if s.isprintable() and s.strip() else "unknown"


def iter_frames(path: str | Path, timestamps_source: str = "container") -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield (frame_id, timestamp_seconds, BGR frame) for every frame of the original video."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    idx = 0
    last_ts = -1.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if timestamps_source == "index" or (idx > 0 and ts <= last_ts):
                # container timestamp missing/non-monotonic -> fall back to index/fps
                ts = idx / fps if fps > 0 else float(idx)
            last_ts = ts
            yield idx, float(ts), frame
            idx += 1
    finally:
        cap.release()


def probe_video(path: str | Path, scan_timestamps: bool = True) -> VideoProperties:
    """Read FPS, frame count, size, duration; optionally scan frames to detect VFR."""
    path = Path(path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    codec = _fourcc_to_str(cap.get(cv2.CAP_PROP_FOURCC))
    cap.release()

    vfr = False
    duration = n / fps if fps > 0 else 0.0
    if scan_timestamps:
        ts = [t for _, t, _ in iter_frames(path)]
        n = len(ts)  # header counts can be wrong; trust decoded frames
        if n >= 3:
            d = np.diff(ts)
            vfr = bool(d.std() > 0.25 * d.mean()) if d.mean() > 0 else False
            duration = ts[-1] + (float(np.median(d)) if len(d) else 0.0)
            if fps <= 0:
                fps = 1.0 / float(np.median(d))
    return VideoProperties(
        path=str(path), fps=fps, frame_count=n, width=w, height=h,
        duration_seconds=round(duration, 4), codec=codec,
        variable_frame_rate_suspected=vfr,
    )


def read_frames_at(path: str | Path, frame_ids: list[int]) -> dict[int, tuple[float, np.ndarray]]:
    """Return {frame_id: (timestamp, frame)} for the requested original frame ids (sequential decode)."""
    wanted = set(frame_ids)
    out: dict[int, tuple[float, np.ndarray]] = {}
    for idx, ts, frame in iter_frames(path):
        if idx in wanted:
            out[idx] = (ts, frame)
            if len(out) == len(wanted):
                break
    return out
