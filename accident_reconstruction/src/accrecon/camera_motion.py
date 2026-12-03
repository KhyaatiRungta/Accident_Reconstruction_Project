"""Camera-stability check: is a clip a single fixed view?

Estimates the global similarity transform between consecutive sampled frames (ORB + RANSAC)
and reports per-step translation/scale. Fixed CCTV gives ~0 px; handheld, zoom or a cut to
another camera shows up as jumps. Used to vet clips before they enter the manifest.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .video_io import iter_frames


def motion_profile(video: str | Path, step: int = 5, width: int = 640) -> list[dict]:
    orb = cv2.ORB_create(1500)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    prev = None
    out = []
    for fid, ts, fr in iter_frames(video):
        if fid % step:
            continue
        g = cv2.cvtColor(cv2.resize(fr, (width, int(width * fr.shape[0] / fr.shape[1]))), cv2.COLOR_BGR2GRAY)
        k, d = orb.detectAndCompute(g, None)
        if prev is not None and d is not None and prev[1] is not None:
            m = bf.match(prev[1], d)
            rec = {"frame_id": fid, "timestamp_seconds": round(ts, 3), "shift_px": None, "scale": None, "inliers": 0}
            if len(m) >= 15:
                a = np.float32([prev[0][x.queryIdx].pt for x in m])
                b = np.float32([k[x.trainIdx].pt for x in m])
                M, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=2.0)
                if M is not None:
                    rec.update(shift_px=float(np.hypot(M[0, 2], M[1, 2])),
                               scale=float(np.hypot(M[0, 0], M[1, 0])), inliers=int(inl.sum()))
            out.append(rec)
        prev = (k, d)
    return out


def summarize(profile: list[dict], width: int = 640) -> dict:
    s = np.array([p["shift_px"] if p["shift_px"] is not None else np.nan for p in profile])
    low = np.array([p["inliers"] for p in profile]) < 30
    jumps = [p["frame_id"] for p, sh, lo in zip(profile, s, low) if lo or (not np.isnan(sh) and sh > 0.05 * width)]
    return {"median_step_shift_px": float(np.nanmedian(s)) if len(s) else None,
            "p95_step_shift_px": float(np.nanpercentile(s, 95)) if len(s) else None,
            "suspected_cut_or_jump_frames": jumps,
            "fixed_camera": bool(len(s) and np.nanpercentile(s, 95) < 2.0 and not jumps)}
