"""Stage 3: privacy masking (detector-and-blur; NO face recognition, NO plate OCR).

Two passes so masking can be re-tuned without re-running detection:
  1. detect_video(): run the detectors on every ORIGINAL frame -> mask log
     (frame_id, timestamp, region_type, bbox, confidence, detector). No pixels or
     identifiers are stored, only boxes.
  2. render_masked(): apply the logged regions (expanded, held +/- N frames) to every
     frame -> masked video + masked VLM keyframes.

Detectors (config privacy.*):
  primary        H-Held YOLO26 face + licence-plate detector
  fallback_face  OpenCV Zoo YuNet (larger / closer faces)
  head_fallback  COCO person detector -> blur the head region of every person, so faces
                 too small or turned away for a face detector are still covered
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np

from .config import PipelineConfig, compute_device, weights_path
from .schemas import MaskLogEntry
from .video_io import iter_frames, probe_video

MASK_LOG_FIELDS = list(MaskLogEntry.model_fields.keys())
_PRIMARY_TYPE = {"face": "face", "license-plate": "plate"}


# ------------------------------------------------------------------ detectors
class PrimaryDetector:
    """One instance per inference size; detections are logged as h_held_yolo26m@<imgsz>."""

    def __init__(self, weights: Path, imgsz: int, conf: dict[str, float], model=None):
        from ultralytics import YOLO
        self.model, self.imgsz, self.conf = model or YOLO(str(weights)), imgsz, conf
        self.min_conf = min(conf.values())
        self.name = f"h_held_yolo26m@{imgsz}"

    def __call__(self, img: np.ndarray) -> list[tuple[str, tuple, float]]:
        r = self.model.predict(img, imgsz=self.imgsz, conf=self.min_conf, device=compute_device(), verbose=False)[0]
        out = []
        for c, p, b in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist()):
            label = self.model.names[int(c)]
            if p >= self.conf.get(label, 1.0) and label in _PRIMARY_TYPE:
                out.append((_PRIMARY_TYPE[label], tuple(b), float(p)))
        return out


class YuNetDetector:
    name = "yunet_2023mar"

    def __init__(self, weights: Path, score_threshold: float):
        self.det = cv2.FaceDetectorYN.create(str(weights), "", (320, 320), score_threshold)

    def __call__(self, img: np.ndarray) -> list[tuple[str, tuple, float]]:
        h, w = img.shape[:2]
        self.det.setInputSize((w, h))
        _, faces = self.det.detect(img)
        if faces is None:
            return []
        return [("face", (float(f[0]), float(f[1]), float(f[0] + f[2]), float(f[1] + f[3])), float(f[-1]))
                for f in faces]


class HeadFromPersonDetector:
    name = "head_from_person_yolo11n"

    def __init__(self, weights: Path, imgsz: int, person_conf: float, hfrac: float, wfrac: float):
        from ultralytics import YOLO
        self.model, self.imgsz, self.conf, self.hfrac, self.wfrac = YOLO(str(weights)), imgsz, person_conf, hfrac, wfrac

    def __call__(self, img: np.ndarray) -> list[tuple[str, tuple, float]]:
        r = self.model.predict(img, imgsz=self.imgsz, conf=self.conf, classes=[0], device=compute_device(), verbose=False)[0]
        h, w = img.shape[:2]
        return [("face", hb, float(p)) for p, b in zip(r.boxes.conf.tolist(), r.boxes.xyxy.tolist())
                for hb in lying_regions(head_box(b, self.hfrac, self.wfrac), w, h)]


def head_box(person_xyxy, hfrac: float = 0.22, wfrac: float = 0.7, lying_aspect: float = 0.9) -> tuple:
    """Head region of an upright person box; the WHOLE box when the person is not upright
    (width/height > lying_aspect, e.g. someone lying on the road after a fall), because the
    head's position inside such a box is unknown."""
    x1, y1, x2, y2 = person_xyxy
    cx, w, h = (x1 + x2) / 2, x2 - x1, y2 - y1
    if h <= 0 or w / h > lying_aspect:
        return (x1, y1, x2, y2)
    hw = w * wfrac / 2
    return (cx - hw, y1, cx + hw, y1 + h * hfrac)


def lying_regions(box, frame_w: int, frame_h: int, max_w_frac: float = 0.12, max_area_frac: float = 0.03) -> list[tuple]:
    """A wide ('lying') person box is masked whole. An implausibly LARGE one (wider than 12% of the frame and over
    3% of its area) is almost always a person merged with a vehicle (000339 f62: pedestrian + minibus front,
    287x204 px): blurring it whole hides the incident evidence. Then mask head-sized squares at BOTH ends instead -
    a lying person's head is at one end. Normal boxes are returned unchanged."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if h <= 0 or w / h <= 0.9 or w <= max_w_frac * frame_w or w * h <= max_area_frac * frame_w * frame_h:
        return [tuple(box)]
    s = min(h, 0.06 * frame_w)
    cy = (y1 + y2) / 2
    return [(x1, cy - s / 2, x1 + s, cy + s / 2), (x2 - s, cy - s / 2, x2, cy + s / 2)]


def primary_detectors(cfg: PipelineConfig, sizes: list[int] | None = None) -> list:
    """Primary detector at each configured inference size (shared model weights)."""
    pr = cfg.privacy["primary"]
    sizes = sizes or (pr["imgsz"] if isinstance(pr["imgsz"], list) else [pr["imgsz"]])
    first = PrimaryDetector(weights_path(cfg, pr["weights"]), sizes[0], pr["conf"])
    return [first] + [PrimaryDetector(None, s, pr["conf"], model=first.model) for s in sizes[1:]]


def build_detectors(cfg: PipelineConfig) -> list:
    p = cfg.privacy
    dets = primary_detectors(cfg)
    if p.get("fallback_face", {}).get("enabled"):
        f = p["fallback_face"]
        dets.append(YuNetDetector(weights_path(cfg, f["weights"]), f["score_threshold"]))
    if p.get("head_fallback", {}).get("enabled"):
        h = p["head_fallback"]
        dets.append(HeadFromPersonDetector(weights_path(cfg, h["person_weights"]), h["imgsz"], h["person_conf"],
                                           h["head_height_frac"], h["head_width_frac"]))
    return dets


# --------------------------------------------------------------- pass 1: detect
def _clip_box(b, w, h):
    x1, y1, x2, y2 = b
    x1, x2 = sorted((min(max(x1, 0), w), min(max(x2, 0), w)))
    y1, y2 = sorted((min(max(y1, 0), h), min(max(y2, 0), h)))
    return (round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1))


def detect_frame(img: np.ndarray, frame_id: int, ts: float, detectors: Iterable) -> list[MaskLogEntry]:
    h, w = img.shape[:2]
    out = []
    for det in detectors:
        for rtype, box, conf in det(img):
            b = _clip_box(box, w, h)
            if b[2] - b[0] < 1 or b[3] - b[1] < 1:
                continue
            out.append(MaskLogEntry(frame_id=frame_id, timestamp_seconds=round(ts, 6), region_type=rtype,
                                    bbox_xyxy=b, confidence=round(min(max(conf, 0.0), 1.0), 4), detector=det.name))
    return out


def detect_video(video: str | Path, detectors: list, progress: Callable[[int, int], None] | None = None
                 ) -> list[MaskLogEntry]:
    n = probe_video(video, scan_timestamps=False).frame_count
    log: list[MaskLogEntry] = []
    for fid, ts, img in iter_frames(video):
        log.extend(detect_frame(img, fid, ts, detectors))
        if progress:
            progress(fid + 1, n)
    return log


def write_mask_log(log: list[MaskLogEntry], path: str | Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MASK_LOG_FIELDS)
        w.writeheader()
        for e in log:
            d = e.model_dump()
            d["bbox_xyxy"] = " ".join(str(v) for v in d["bbox_xyxy"])
            w.writerow(d)


def read_mask_log(path: str | Path) -> list[MaskLogEntry]:
    with open(path, newline="", encoding="utf-8") as f:
        return [MaskLogEntry.model_validate({**r, "bbox_xyxy": tuple(float(v) for v in r["bbox_xyxy"].split())})
                for r in csv.DictReader(f)]


# --------------------------------------------------------------- pass 2: render
def expand_box(b, ratio: float, w: int, h: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = b
    dx, dy = (x2 - x1) * ratio / 2 + 1, (y2 - y1) * ratio / 2 + 1
    return (max(int(x1 - dx), 0), max(int(y1 - dy), 0), min(int(np.ceil(x2 + dx)), w), min(int(np.ceil(y2 + dy)), h))


def apply_masks(img: np.ndarray, boxes: Iterable, method: str = "gaussian", expand: float = 0.2,
                kernel: int = 51, blocks: int = 12) -> np.ndarray:
    out = img.copy()
    h, w = img.shape[:2]
    for b in boxes:
        x1, y1, x2, y2 = expand_box(b, expand, w, h)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        roi = out[y1:y2, x1:x2]
        if method == "pixelate":
            grid = (max(1, min(blocks, x2 - x1)), max(1, min(blocks, y2 - y1)))
            small = cv2.resize(roi, grid, interpolation=cv2.INTER_AREA)
            out[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
        else:
            k = max(3, min(kernel, (min(x2 - x1, y2 - y1) // 2) * 2 + 1))  # odd, not larger than the box
            blurred = cv2.GaussianBlur(roi, (k, k), 0)
            out[y1:y2, x1:x2] = cv2.GaussianBlur(blurred, (k, k), 0)    # twice: strong
    return out


NO_HOLD_DETECTORS = ("lying_person_follow",)   # already dense (every frame): holding them only spills masks
                                               # onto neighbouring frames (e.g. the last frame before an impact)


def held_boxes(log: list[MaskLogEntry], hold: int) -> dict[int, list[tuple]]:
    """frame_id -> boxes, where each detection is also applied to the +/-hold neighbouring frames
    (except per-frame tracked masks, NO_HOLD_DETECTORS, which are applied to their own frame only)."""
    by = defaultdict(list)
    for e in log:
        h = 0 if e.detector in NO_HOLD_DETECTORS else hold
        for f in range(e.frame_id - h, e.frame_id + h + 1):
            if f >= 0:
                by[f].append(e.bbox_xyxy)
    return by


def render_masked(video: str | Path, log: list[MaskLogEntry], out_video: str | Path, cfg: PipelineConfig,
                  keyframe_ids: set[int] | None = None, keyframe_dir: str | Path | None = None,
                  progress: Callable[[int, int], None] | None = None) -> dict:
    import imageio_ffmpeg

    p = cfg.privacy
    props = probe_video(video, scan_timestamps=False)
    boxes = held_boxes(log, int(p.get("temporal_hold_frames", 0)))
    if keyframe_dir:
        Path(keyframe_dir).mkdir(parents=True, exist_ok=True)
    w, h = props.width + props.width % 2, props.height + props.height % 2
    writer = imageio_ffmpeg.write_frames(str(out_video), (w, h), fps=props.fps, codec=p.get("mask_video_codec", "libx264"),
                                         pix_fmt_in="rgb24", pix_fmt_out="yuv420p", output_params=["-crf", "18"],
                                         macro_block_size=1)
    writer.send(None)
    masked_frames = 0
    try:
        for fid, ts, img in iter_frames(video):
            bs = boxes.get(fid, [])
            m = apply_masks(img, bs, p.get("method", "gaussian"), p.get("box_expand_ratio", 0.2),
                            p.get("blur_kernel", 51), p.get("pixelate_blocks", 12)) if bs else img
            masked_frames += bool(bs)
            if keyframe_ids and fid in keyframe_ids and keyframe_dir:
                cv2.imwrite(str(Path(keyframe_dir) / f"frame_{fid:06d}.jpg"), m, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if m.shape[1] != w or m.shape[0] != h:
                m = cv2.copyMakeBorder(m, 0, h - m.shape[0], 0, w - m.shape[1], cv2.BORDER_CONSTANT)
            writer.send(np.ascontiguousarray(m[:, :, ::-1]))
            if progress:
                progress(fid + 1, props.frame_count)
    finally:
        writer.close()
    return {"frames_with_masks": masked_frames, "frames_total": props.frame_count}
