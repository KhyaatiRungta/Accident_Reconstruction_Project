"""Phase 4, step 1: the evidence package for one Phase 3 candidate window (PROJECT_CONTEXT 6.7).

Exactly what the VLM sees, built ONLY from privacy-masked frames:
  * annotated full frames (track IDs drawn and readable, timestamp + frame id stamped), at most
    vlm.max_frames - vlm.crops images, signal frames first;
  * crops around the candidate's participants at the key signal moments (more detail per object);
  * a text context: clip facts, the window, participants with role/class and an image-space trajectory summary,
    and the Phase 3 signals LABELLED AS COMPUTER-VISION OUTPUTS that may be wrong;
  * per image: the track boxes visible in it (used later to cross-check boxes the VLM cites).

outputs/<clip>/phase4/packages/rank<N>/  img_XX.jpg  package.json   (+ prompts written by the runner)
Needs Phase 1-3 outputs. No VLM, no network.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .candidates import kinematics, settings
from .config import PipelineConfig
from .phase2 import colour
from .preprocessing import read_frame_index
from .schemas import CollisionAnalysis, IncidentCandidate
from .tracking import read_tracks
from .video_io import read_frames_at

CV_NOTE = ("Computer-vision (CV) outputs below come from automatic detection and tracking. They can be wrong "
           "(missed or merged objects, ID switches, wrong classes). Treat them as hints and check them against the "
           "images. Faces and licence plates are blurred for privacy; blurred patches are not evidence.")
SIGNAL_TEXT = {
    "contact": "boxes start to touch while closing in",
    "abrupt_deceleration": "image-space speed drops sharply",
    "direction_change": "image-space heading changes",
    "aspect_change": "box shape changes (e.g. falling, tipping)",
    "shape_change_across_break": "track breaks and continues as another class/size",
    "stays_down": "nearly stationary afterwards",
    "redetected_lying": "person re-found lying after the track ended",
    "remains_down": "re-found person stays in one place",
    "near_static_object": "static object touching the vehicle",
}


def _direction(dx: float, dy: float) -> str:
    if np.hypot(dx, dy) < 1e-6:
        return "no clear movement"
    horiz = "left-to-right" if dx > 0 else "right-to-left"
    vert = "towards the camera (down the image)" if dy > 0 else "away from the camera (up the image)"
    return horiz if abs(dx) > 2 * abs(dy) else vert if abs(dy) > 2 * abs(dx) else f"{horiz}, {vert}"


def trajectory_summary(k: dict, t0: float, t1: float) -> str:
    """Image-space summary of one track inside [t0, t1] (box heights per second; NOT a real-world speed)."""
    sel = (k["t"] >= t0) & (k["t"] <= t1)
    if sel.sum() < 2:
        return "not tracked in this window"
    t, cx, cy, sp = k["t"][sel], k["cx"][sel], k["cy"][sel], k["speed"][sel]
    half = len(t) // 2
    v0, v1 = float(np.median(sp[:max(half, 1)])), float(np.median(sp[half:]))
    move = _direction(cx[-1] - cx[0], cy[-1] - cy[0])
    state = ("moving then nearly stopped" if v0 >= 0.6 and v1 < 0.3 else "nearly stationary" if v0 < 0.3 and v1 < 0.3
             else "starts moving" if v0 < 0.3 <= v1 else "moving")
    return (f"tracked {t[0]:.2f}-{t[-1]:.2f} s; {state}; overall {move}; image-space speed about {v0:.1f} then "
            f"{v1:.1f} box-heights/s (not a real speed)")


def _annotate(img, boxes: dict, parts: set[str], stamp: str):
    h, w = img.shape[:2]
    scale = max(w, h) / 1000
    for tid, b in boxes.items():
        x1, y1, x2, y2 = map(int, b)
        hot = tid in parts
        col = colour(tid) if hot else (170, 170, 170)
        cv2.rectangle(img, (x1, y1), (x2, y2), col, max(1, int((3 if hot else 1) * scale)))
        if hot or (x2 - x1) * (y2 - y1) > 0.0005 * w * h:        # every participant, plus non-tiny others
            fs = (0.9 if hot else 0.55) * scale
            (tw, th), _ = cv2.getTextSize(tid, cv2.FONT_HERSHEY_SIMPLEX, fs, max(1, int(2 * scale)))
            ty = max(th + 4, y1 - 4)
            cv2.rectangle(img, (x1, ty - th - 4), (x1 + tw + 4, ty + 2), (0, 0, 0), -1)
            cv2.putText(img, tid, (x1 + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, col, max(1, int(2 * scale)))
    cv2.rectangle(img, (0, 0), (w, int(34 * scale)), (0, 0, 0), -1)
    cv2.putText(img, stamp, (6, int(25 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale, (255, 255, 255),
                max(1, int(2 * scale)))
    return img


def _resize(img, long_side: int):
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    return (cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA), s) if s < 1 else (img, 1.0)


def _pick(frames: list[int], must: list[int], n: int) -> list[int]:
    must = [f for f in dict.fromkeys(must) if f in frames][:n]
    rest = [f for f in frames if f not in must]
    k = n - len(must)
    if k > 0 and rest:
        rest = [rest[round(i * (len(rest) - 1) / max(k - 1, 1))] for i in range(min(k, len(rest)))]
    else:
        rest = []
    return sorted(set(must) | set(rest))


def build_package(out: Path, cand: IncidentCandidate, cfg: PipelineConfig, records, kin, ts: dict[int, float],
                  context: dict, pkg_dir: Path) -> dict:
    vc = cfg.vlm
    max_frames, n_crops = int(vc.get("max_frames", 16)), int(vc.get("crops", 4))
    long_side, crop_side = int(vc.get("image_long_side", 896)), int(vc.get("crop_side", 448))
    pkg_dir.mkdir(parents=True, exist_ok=True)
    for old in pkg_dir.glob("img_*.jpg"):
        old.unlink()
    parts = {p.id for p in cand.participants}
    nearest = lambda t: min(ts, key=lambda f: abs(ts[f] - t))
    sig_frames = [nearest(s.timestamp_seconds) for s in sorted(cand.signals, key=lambda s: s.timestamp_seconds)]
    full = _pick(sorted(cand.selected_frames), sig_frames, max_frames - n_crops)
    key_sigs = [s for s in cand.signals if s.name in ("contact", "redetected_lying", "aspect_change", "abrupt_deceleration",
                                                      "shape_change_across_break")]
    crop_frames = list(dict.fromkeys(nearest(s.timestamp_seconds) for s in key_sigs))[:n_crops]
    boxes_at: dict[int, dict[str, tuple]] = {}
    for r in records:
        if r.frame_id in set(full) | set(crop_frames):
            boxes_at.setdefault(r.frame_id, {})[r.track_id] = r.bbox_xyxy
    frames = read_frames_at(out / "anonymized_video.mp4", sorted(set(full) | set(crop_frames)))   # MASKED frames only
    images = []
    for f in full:
        i = len(images) + 1
        img = _annotate(frames[f][1].copy(), boxes_at.get(f, {}), parts, f"IMG {i} | frame {f} | t={ts[f]:.2f}s")
        img, s = _resize(img, long_side)
        name = f"img_{i:02d}.jpg"
        cv2.imwrite(str(pkg_dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        images.append({"index": i, "file": name, "kind": "frame", "frame_id": f, "timestamp_seconds": round(ts[f], 3),
                       "image_size": [img.shape[1], img.shape[0]], "scale": round(s, 5),
                       "track_boxes": {k: [round(v, 1) for v in b] for k, b in boxes_at.get(f, {}).items()}})
    for f in crop_frames:
        bs = [b for k, b in boxes_at.get(f, {}).items() if k in parts]
        if not bs:
            continue
        H, W = frames[f][1].shape[:2]
        x1, y1 = min(b[0] for b in bs), min(b[1] for b in bs)
        x2, y2 = max(b[2] for b in bs), max(b[3] for b in bs)
        pad = 0.3 * max(x2 - x1, y2 - y1)
        cx1, cy1, cx2, cy2 = int(max(0, x1 - pad)), int(max(0, y1 - pad)), int(min(W, x2 + pad)), int(min(H, y2 + pad))
        i = len(images) + 1
        sub = {k: (b[0] - cx1, b[1] - cy1, b[2] - cx1, b[3] - cy1) for k, b in boxes_at.get(f, {}).items()
               if b[2] > cx1 and b[0] < cx2 and b[3] > cy1 and b[1] < cy2}
        img = _annotate(frames[f][1][cy1:cy2, cx1:cx2].copy(), {k: v for k, v in sub.items() if k in parts}, parts,
                        f"IMG {i} | CROP frame {f} | t={ts[f]:.2f}s")
        img, s = _resize(img, crop_side)
        name = f"img_{i:02d}.jpg"
        cv2.imwrite(str(pkg_dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        images.append({"index": i, "file": name, "kind": "crop", "frame_id": f, "timestamp_seconds": round(ts[f], 3),
                       "crop_xyxy": [cx1, cy1, cx2, cy2], "image_size": [img.shape[1], img.shape[0]], "scale": round(s, 5),
                       "track_boxes": {k: [round(v, 1) for v in boxes_at[f][k]] for k in sub if k in parts}})
    t0 = min(im["timestamp_seconds"] for im in images)
    t1 = max(im["timestamp_seconds"] for im in images)
    visible = sorted({k for im in images for k in im["track_boxes"]}, key=lambda x: (x[0], int(x[1:])))
    pkg = {
        "clip_id": out.name, "candidate_rank": cand.rank, "rule_incident_type": cand.incident_type.value,
        "rule_status": cand.status.value, "candidate_interval": list(cand.interval), "window": [t0, t1],
        "context": {**context, "cv_note": CV_NOTE},
        "participants": [{"id": p.id, "role": p.role.value, "class": kin[p.id]["cls"] if p.id in kin else None,
                          "trajectory": trajectory_summary(kin[p.id], t0, t1) if p.id in kin else "not tracked"}
                         for p in cand.participants],
        "objects": [o.model_dump() for o in cand.objects],
        "visible_track_ids": visible,
        "signals": [{"name": s.name, "meaning": SIGNAL_TEXT.get(s.name, s.name), "timestamp_seconds": s.timestamp_seconds,
                     "track_ids": s.track_ids, "value": s.value} for s in sorted(cand.signals, key=lambda s: s.timestamp_seconds)],
        "images": images,
    }
    (pkg_dir / "package.json").write_text(json.dumps(pkg, indent=1), encoding="utf-8")
    return pkg


def build_packages(out: Path, cfg: PipelineConfig, max_candidates: int | None = None) -> list[Path]:
    """One package per Phase 3 candidate (all ranks: a true event may not be ranked first)."""
    ca = CollisionAnalysis.model_validate_json((out / "collision_analysis.json").read_text(encoding="utf-8"))
    root = out / "phase4" / "packages"
    root.mkdir(parents=True, exist_ok=True)
    for old in root.glob("rank*"):
        if old.is_dir():
            for f in old.iterdir():
                f.unlink()
            old.rmdir()
    if not ca.candidates:
        return []
    index = read_frame_index(out / "frame_index.csv")
    ts = {r.frame_id: r.timestamp_seconds for r in index}
    records = read_tracks(out / "tracks.json")
    s = settings(cfg.incident)
    p3 = json.loads((out / "phase3" / "summary.json").read_text(encoding="utf-8"))
    from .video_io import probe_video
    props = probe_video(out / "anonymized_video.mp4", scan_timestamps=False)
    kin = kinematics(records, props.fps, s["kinematics"])            # summaries only (no camera compensation)
    context = {"fps": round(props.fps, 3), "frame_size": [props.width, props.height],
               "clip_seconds": round(max(ts.values()), 3), "moving_camera": bool(p3.get("moving_camera")),
               "frozen_spans_s": p3.get("frozen_spans_s", [])}
    dirs = []
    for c in ca.candidates[:max_candidates or len(ca.candidates)]:
        d = root / f"rank{c.rank}"
        build_package(out, c, cfg, records, kin, ts, context, d)
        dirs.append(d)
    return dirs
