"""Synthetic fixed-camera clip for integration tests (no real footage, no privacy risk).

Two box 'vehicles' approach on crossing paths and meet at a known time, so tests have
exact ground truth. This is a plumbing fixture only — NOT evaluation data.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

SAMPLE_GT = {"fps": 25.0, "width": 640, "height": 360, "duration_seconds": 6.0,
             "impact_time_seconds": 3.0, "participants": ["V1", "V2"],
             "incident_type": "vehicle_vehicle"}


def make_sample_clip(path: str | Path, fps: float = 25.0, seconds: float = 6.0,
                     size: tuple[int, int] = (640, 360)) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    n = int(round(fps * seconds))
    t_hit = SAMPLE_GT["impact_time_seconds"]
    for i in range(n):
        t = i / fps
        img = np.full((h, w, 3), (90, 90, 90), np.uint8)              # asphalt
        cv2.rectangle(img, (0, 150), (w, 230), (60, 60, 60), -1)      # horizontal road
        cv2.rectangle(img, (280, 0), (380, h), (60, 60, 60), -1)      # vertical road
        for x in range(0, w, 40):
            cv2.line(img, (x, 190), (x + 20, 190), (220, 220, 220), 2)
        tc = min(t, t_hit)  # vehicles stop at impact (post-event state change)
        x1 = int(20 + (300 - 20) * tc / t_hit)                         # V1 eastbound
        y2 = int(10 + (175 - 10) * tc / t_hit)                         # V2 southbound
        cv2.rectangle(img, (x1, 170), (x1 + 50, 205), (40, 40, 200), -1)
        cv2.rectangle(img, (315, y2), (345, y2 + 50), (200, 120, 30), -1)
        cv2.putText(img, f"SYNTHETIC t={t:5.2f}s", (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)
        vw.write(img)
    vw.release()
    return path
