"""Stage 4-5: object detection (YOLO, COCO road users) + multi-object tracking + trajectories.

Runs on the ORIGINAL frames (decision log). One detector pass per frame feeds every configured
tracker (ByteTrack primary, BoT-SORT for comparison), so the comparison costs no extra detection.

Track IDs are clip-local and are NOT real-world identities: V# vehicles, P# pedestrians,
B# bicycles / motorcycles. Static objects (O#) are a Phase 3 concern.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable

import numpy as np

from .config import PipelineConfig, weights_path
from .schemas import Detection, DetectionFrame, MaskLogEntry, TrackRecord
from .video_io import iter_frames

COCO_IDS = {"person": 0, "bicycle": 1, "car": 2, "motorcycle": 3, "bus": 5, "truck": 7}
CATEGORY = {"car": "vehicle", "bus": "vehicle", "truck": "vehicle", "person": "pedestrian",
            "bicycle": "two_wheeler", "motorcycle": "two_wheeler"}


# ------------------------------------------------------------------ trackers
def make_tracker(name: str):
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import YAML, IterableSimpleNamespace
    from ultralytics.utils.checks import check_yaml

    local = Path(__file__).resolve().parents[2] / "configs" / name      # project tracker files first (configs/)
    args = IterableSimpleNamespace(**YAML.load(str(local) if local.exists() else check_yaml(name)))
    args.device = "cpu"
    return {"bytetrack": BYTETracker, "botsort": BOTSORT}[args.tracker_type](args=args)


class _Boxes:
    """Minimal numpy detections object accepted by ultralytics trackers (conf, cls, xywh, xyxy, bool indexing)."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray):
        self.xyxy, self.conf, self.cls = xyxy.reshape(-1, 4), conf.reshape(-1), cls.reshape(-1)

    @property
    def xywh(self):
        x1, y1, x2, y2 = self.xyxy.T
        return np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], axis=1)

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, i):
        return _Boxes(self.xyxy[i], self.conf[i], self.cls[i])


def inference_size(frame_size: tuple[int, int], max_imgsz: int, upscale: float = 1.0) -> int:
    """Native long side x upscale (rounded up to 32), at least 640, at most max_imgsz. With upscale = 1 (the default)
    a low-res clip is never enlarged; upscale > 1 enlarges small road users for the detector (no new detail, but
    YOLO finds objects of a few pixels poorly), at a cost in time."""
    native = int(np.ceil(max(frame_size) * float(upscale) / 32) * 32)
    return int(min(max_imgsz, max(640, native)))


def tile_origins(length: int, tile: int, overlap: float) -> list[int]:
    """Start offsets of overlapping tiles covering [0, length); the last tile ends exactly at the border."""
    if length <= tile:
        return [0]
    step = max(int(tile * (1 - overlap)), 1)
    xs = list(range(0, length - tile, step))
    return xs + [length - tile]


def _predict(model, img, imgsz: int, conf: float, classes: list[int], device: str):
    r = model.predict(img, imgsz=imgsz, conf=conf, classes=classes, device=device, verbose=False)[0]
    b = r.boxes
    npy = lambda t: (t.cpu() if hasattr(t, "cpu") else t).numpy()   # GPU tensors must come back to the CPU
    return npy(b.xyxy).reshape(-1, 4), npy(b.conf).reshape(-1), npy(b.cls).reshape(-1)


def sliced_predict(model, img, full_sz: int, conf: float, classes: list[int], device: str, slice_size: int,
                   overlap: float, upscale: float, edge_px: float = 2.0, nms_iou: float = 0.5):
    """SAHI-style detection: the full frame plus overlapping tiles (each run at slice_size x upscale), boxes mapped back
    and merged. A tile box touching an INNER tile border is a cut-off object and is dropped (the full frame or a
    neighbouring tile sees all of it, because objects smaller than the overlap fit inside one tile). Then
    class-aware NMS keeps the highest-confidence box."""
    import torch
    from torchvision.ops import batched_nms
    H, W = img.shape[:2]
    xyxy, cf, cl = _predict(model, img, full_sz, conf, classes, device)
    parts = [(xyxy, cf, cl)]
    tsz = int(np.ceil(slice_size * float(upscale) / 32) * 32)
    for y0 in tile_origins(H, slice_size, overlap):
        for x0 in tile_origins(W, slice_size, overlap):
            if slice_size >= W and slice_size >= H:
                continue
            crop = img[y0:y0 + slice_size, x0:x0 + slice_size]
            b, p, c = _predict(model, crop, tsz, conf, classes, device)
            h, w = crop.shape[:2]
            inner = np.ones(len(b), bool)
            if len(b):
                inner &= ~((b[:, 0] <= edge_px) & (x0 > 0))
                inner &= ~((b[:, 1] <= edge_px) & (y0 > 0))
                inner &= ~((b[:, 2] >= w - edge_px) & (x0 + w < W))
                inner &= ~((b[:, 3] >= h - edge_px) & (y0 + h < H))
            b = b[inner] + np.array([x0, y0, x0, y0], float)
            parts.append((b, p[inner], c[inner]))
    xyxy = np.concatenate([q[0] for q in parts]).astype(np.float32)
    cf = np.concatenate([q[1] for q in parts]).astype(np.float32)
    cl = np.concatenate([q[2] for q in parts]).astype(np.float32)
    if len(cf) == 0:
        return xyxy.reshape(-1, 4), cf, cl
    keep = batched_nms(torch.from_numpy(xyxy), torch.from_numpy(cf), torch.from_numpy(cl).long(), nms_iou).numpy()
    keep = np.sort(keep)
    return xyxy[keep], cf[keep], cl[keep]


# ------------------------------------------------------------------ fusion of split detections (Phase 7 fix)
TWO_WHEELERS = ("bicycle", "motorcycle")
VEHICLE_LIKE = ("car", "bus", "truck", "bicycle", "motorcycle")


def _inter(a, b) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def _area(a) -> float:
    return max(a[2] - a[0], 0.0) * max(a[3] - a[1], 0.0)


def fuse_detections(xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray, names: dict, opts: dict):
    """Combine the pieces of evidence the detector splits over several boxes of ONE road user.

    Measured on the development misses (Phase 7): a small or partly hidden road user is often seen as several weak
    boxes, e.g. one motorcycle as 'car 0.11', 'motorcycle 0.08' and its rider 'person 0.05' in the same frame. None
    passes a threshold, so no track ever starts. Two steps, both class-blind about the scene:
    1. rider: a person box lying mostly on a two-wheeler box (centre above the bike's, inside its width) is its rider;
       the two-wheeler's confidence becomes 1 - (1 - p_bike)(1 - p_person). The person box is kept unchanged.
    2. duplicates: vehicle / two-wheeler boxes of DIFFERENT classes with IoU >= duplicate_iou are one object; they
       become one box (the most confident one's coordinates), confidence = 1 - prod(1 - best p of each class), class =
       the class with the largest summed confidence. Same-class duplicates were already removed by YOLO's NMS.
    Combined confidences can only rise, so this adds boxes; it never moves or removes a road user."""
    if not opts.get("enabled", False) or len(conf) == 0:
        return xyxy, conf, cls
    xyxy, conf, cls = xyxy.astype(np.float32).copy(), conf.astype(np.float32).copy(), cls.copy()
    lab = [names[int(c)] for c in cls]
    min_ov = float(opts.get("rider_min_overlap", 0.4))
    pairs = []
    for i, li in enumerate(lab):
        if li not in TWO_WHEELERS:
            continue
        b = xyxy[i]
        for j, lj in enumerate(lab):
            if lj != "person":
                continue
            p = xyxy[j]
            ov = _inter(p, b) / max(_area(p), 1e-6)
            cx = (p[0] + p[2]) / 2
            if ov >= min_ov and b[0] <= cx <= b[2] and (p[1] + p[3]) / 2 <= (b[1] + b[3]) / 2:
                pairs.append((ov, i, j))
    used_b, used_p = set(), set()
    for ov, i, j in sorted(pairs, reverse=True):
        if i in used_b or j in used_p:
            continue
        used_b.add(i), used_p.add(j)
        conf[i] = 1 - (1 - conf[i]) * (1 - conf[j])
    dup = float(opts.get("duplicate_iou", 0.7))
    idx = [k for k, lk in enumerate(lab) if lk in VEHICLE_LIKE]
    parent = {k: k for k in idx}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    for a_ in range(len(idx)):
        for b_ in range(a_ + 1, len(idx)):
            i, j = idx[a_], idx[b_]
            if lab[i] != lab[j]:
                inter = _inter(xyxy[i], xyxy[j])
                if inter / max(_area(xyxy[i]) + _area(xyxy[j]) - inter, 1e-6) >= dup:
                    parent[find(i)] = find(j)
    groups = defaultdict(list)
    for k in idx:
        groups[find(k)].append(k)
    drop = set()
    for g in groups.values():
        if len(g) < 2:
            continue
        best_by_cls, sum_by_cls = defaultdict(float), defaultdict(float)
        for k in g:
            best_by_cls[lab[k]] = max(best_by_cls[lab[k]], float(conf[k]))
            sum_by_cls[lab[k]] += float(conf[k])
        keep = max(g, key=lambda k: conf[k])
        top = max(sum_by_cls, key=sum_by_cls.get)
        conf[keep] = 1 - float(np.prod([1 - p for p in best_by_cls.values()]))
        cls[keep] = next(int(c) for c in cls[[k for k in g if lab[k] == top]])
        drop.update(k for k in g if k != keep)
    keep_mask = np.array([k not in drop for k in range(len(conf))], bool)
    return xyxy[keep_mask], np.minimum(conf[keep_mask], 1.0), cls[keep_mask]


# ------------------------------------------------------------------ low-confidence tracklet recovery (Phase 7 fix)
def recover_tracklets(cands: dict[int, list[dict]], tracked: dict[int, list[tuple]], opts: dict,
                      start_id: int = 100000) -> list[dict]:
    """Road users the tracker never started: chains of weak detections that persist over time.

    ByteTrack only STARTS a track from a box >= new_track_thresh (0.25). A small two-wheeler or a partly hidden
    vehicle can be seen in frame after frame at 0.05-0.2 and never get a track. Here every detection >= conf_floor
    that is not already covered by a tracker box (IoU >= 0.3, or a same-category box mostly inside one: a fragment)
    within +-covered_window_frames, is chained frame to frame (IoU >= link_iou or centre within
    link_center_box_heights x box height, similar size, gaps of up to max_gap_frames). A chain becomes a track only if it is long (>= min_frames), dense (detected in
    >= min_fill of its frames) and its mean confidence >= min_mean_conf: persistence replaces single-frame
    confidence. Vehicle and two-wheeler boxes may chain together (the detector flips small bikes between 'car' and
    'motorcycle'); the class is then the confidence-weighted majority. Rows are marked recovered=True."""
    if not opts.get("enabled", False):
        return []
    floor = float(opts.get("conf_floor", 0.05))
    min_frames, min_fill = int(opts.get("min_frames", 8)), float(opts.get("min_fill", 0.6))
    min_mean, max_gap = float(opts.get("min_mean_conf", 0.10)), int(opts.get("max_gap_frames", 2))
    link_iou, link_c = float(opts.get("link_iou", 0.2)), float(opts.get("link_center_box_heights", 0.5))
    size_ratio = float(opts.get("max_size_ratio", 1.5))

    def compatible(c1, c2):
        a, b = CATEGORY[c1], CATEGORY[c2]
        return a == b or {a, b} == {"vehicle", "two_wheeler"}

    near = int(opts.get("covered_window_frames", 3))

    def covered(d, fid):
        # a box the tracker covers in this frame OR a nearby one (the tracker drops a track for a few frames before it
        # re-finds it; those detections are the same road user, not a new one)
        for tb, tcls in (x for f in range(fid - near, fid + near + 1) for x in tracked.get(f, [])):
            inter = _inter(d["bbox_xyxy"], tb)
            if inter / max(_area(d["bbox_xyxy"]) + _area(tb) - inter, 1e-6) >= 0.3:
                return True
            if CATEGORY[tcls] == CATEGORY[d["class"]] and inter / max(_area(d["bbox_xyxy"]), 1e-6) >= 0.8:
                return True
        return False
    active, done = [], []
    for fid in sorted(cands):
        dets = [d for d in cands[fid] if d["confidence"] >= floor and not covered(d, fid)]
        still = []
        for t in active:
            (still if fid - t[-1]["frame_id"] <= max_gap + 1 else done).append(t)
        active = still
        pairs = []
        for ti, t in enumerate(active):
            lb = t[-1]["bbox_xyxy"]
            h = max(lb[3] - lb[1], 1.0)
            for di, d in enumerate(dets):
                b = d["bbox_xyxy"]
                if not compatible(t[-1]["class"], d["class"]):
                    continue
                hb = max(b[3] - b[1], 1.0)
                if max(h, hb) / min(h, hb) > size_ratio:
                    continue
                inter = _inter(lb, b)
                io = inter / max(_area(lb) + _area(b) - inter, 1e-6)
                dist = float(np.hypot((lb[0] + lb[2] - b[0] - b[2]) / 2, (lb[1] + lb[3] - b[1] - b[3]) / 2))
                if io >= link_iou or dist <= link_c * h:
                    pairs.append((dist / h - io, ti, di))
        ut, ud = set(), set()
        for _, ti, di in sorted(pairs):
            if ti in ut or di in ud:
                continue
            ut.add(ti), ud.add(di)
            active[ti].append(dets[di])
        active += [[d] for di, d in enumerate(dets) if di not in ud]
    done += active
    out, k = [], 0
    for t in done:
        span = t[-1]["frame_id"] - t[0]["frame_id"] + 1
        if len(t) < min_frames or len(t) / span < min_fill or np.mean([d["confidence"] for d in t]) < min_mean:
            continue
        for d in t:
            out.append({**d, "raw_id": start_id + k, "recovered": True})
        k += 1
    return out


# ------------------------------------------------------------------ pass: detect + track
def detect_and_track(video: str | Path, cfg: PipelineConfig, tracker_names: list[str],
                     progress: Callable[[int, int], None] | None = None, model=None):
    """Returns (detection_frames, {tracker_name: raw rows}, frame_size).

    detection_frames apply the per-class thresholds (the record of what YOLO saw, after fuse_detections when
    detection.fusion is enabled). With detection.recovery enabled, recover_tracklets adds rows for persistent weak
    detections the tracker never started (marked recovered=True).
    Trackers receive every box above tracker_conf_floor, so ByteTrack's low-score second
    association can keep tracks alive through partial occlusion (e.g. at impact)."""
    from ultralytics import YOLO

    d = cfg.detection
    model = model or YOLO(str(weights_path(cfg, d.model)))
    names = model.names
    wanted = [COCO_IDS[c] for c in d.classes]
    class_conf = d.class_conf
    floor = float(d.tracker_conf_floor)
    trackers = {n: make_tracker(n) for n in tracker_names}
    raw = {n: [] for n in tracker_names}
    frames, size = [], None
    from .video_io import probe_video
    total = probe_video(video, scan_timestamps=False).frame_count
    sz = None
    extra = d.model_extra or {}
    upscale = float(extra.get("upscale", 1.0))
    sahi = extra.get("sahi") or {}
    fusion = extra.get("fusion") or {}
    recovery = extra.get("recovery") or {}
    rec_on = bool(recovery.get("enabled", False))
    pred_floor = min(floor, float(recovery.get("conf_floor", floor))) if rec_on else floor
    cands = {}
    for fid, ts, img in iter_frames(video):
        size = img.shape[1], img.shape[0]
        if sz is None:
            sz = inference_size(size, d.imgsz, upscale)
        if sahi.get("enabled", False):
            xyxy, conf, cls = sliced_predict(model, img, sz, pred_floor, wanted, d.device,
                                             int(sahi.get("slice_size", 640)), float(sahi.get("overlap", 0.2)),
                                             float(sahi.get("tile_upscale", 2.0)))
        else:
            xyxy, conf, cls = _predict(model, img, sz, pred_floor, wanted, d.device)
        xyxy, conf, cls = fuse_detections(xyxy, conf, cls, names, fusion)
        if rec_on:
            cands[fid] = [{"frame_id": fid, "timestamp_seconds": round(ts, 6), "class": names[int(c)],
                           "confidence": float(p), "bbox_xyxy": tuple(float(v) for v in b)}
                          for b, p, c in zip(xyxy, conf, cls)]
        hi = conf >= floor
        xyxy, conf, cls = xyxy[hi], conf[hi], cls[hi]
        dets = [Detection(**{"class": names[int(c)], "confidence": round(float(p), 4),
                             "bbox_xyxy": tuple(round(float(v), 1) for v in b)})
                for b, p, c in zip(xyxy, conf, cls) if p >= class_conf.get(names[int(c)], 1.0)]
        frames.append(DetectionFrame(frame_id=fid, timestamp_seconds=round(ts, 6), detections=dets))
        boxes = _Boxes(xyxy, conf, cls)
        for n, trk in trackers.items():
            out = trk.update(boxes, img)
            for row in out:
                x1, y1, x2, y2, tid, score, c = row[:7]
                raw[n].append({"frame_id": fid, "timestamp_seconds": round(ts, 6), "raw_id": int(tid),
                               "class": names[int(c)], "confidence": float(score),
                               "bbox_xyxy": (float(x1), float(y1), float(x2), float(y2))})
        if progress:
            progress(fid + 1, total)
    if rec_on:
        for n in tracker_names:
            tracked = defaultdict(list)
            for r in raw[n]:
                tracked[r["frame_id"]].append((r["bbox_xyxy"], r["class"]))
            raw[n] += recover_tracklets(cands, tracked, recovery)
    return frames, raw, size, sz


# ------------------------------------------------------------------ IDs, merging, quality
def _group(rows: list[dict], key: str) -> dict:
    g = defaultdict(list)
    for r in rows:
        g[r[key]].append(r)
    for v in g.values():
        v.sort(key=lambda r: r["frame_id"])
    return g


def _majority_class(rows: list[dict]) -> str:
    votes = Counter()
    for r in rows:
        votes[r["class"]] += r["confidence"]
    return votes.most_common(1)[0][0]


def merge_tracklets(groups: dict[int, list[dict]], fps: float, cfg: PipelineConfig) -> tuple[dict, list[dict]]:
    """Join a track that is lost with one that starts shortly after, near where the lost one was heading.

    Same category only; gap <= max_gap_seconds; distance between the start of the new tracklet and the
    constant-velocity prediction of the old one <= k * box height. Greedy by cost; each track joins at most
    one successor and one predecessor. Returns ({raw_id: root_raw_id}, merge log).

    Occlusion (Phase 7 fix): a road user that passes behind another one is lost for longer than max_gap_seconds.
    A longer gap, up to occlusion_max_gap_seconds, is accepted only if the lost track's predicted box was hidden:
    at least occlusion_min_cover of it lies inside another track's box in >= occlusion_min_frames_frac of the gap
    frames. The same distance and size tests apply, so an occluder never hands its ID to a different road user."""
    m = cfg.tracking.get("tracklet_merge", {})
    if not m.get("enabled", True):
        return {k: k for k in groups}, []
    max_gap, k_h = float(m.get("max_gap_seconds", 0.6)), float(m.get("max_center_dist_box_heights", 1.5))
    max_speed = float(m.get("max_speed_box_heights_per_s", 4.0))
    size_ratio = float(m.get("max_box_height_ratio", 1.6))
    occ_gap = float(m.get("occlusion_max_gap_seconds", 0.0))
    occ_cover, occ_frac = float(m.get("occlusion_min_cover", 0.5)), float(m.get("occlusion_min_frames_frac", 0.7))
    boxes_at = defaultdict(list)
    if occ_gap > max_gap:
        for tid, rows in groups.items():
            for r in rows:
                boxes_at[r["frame_id"]].append((tid, r["bbox_xyxy"]))
    info = {}
    for tid, rows in groups.items():
        c = np.array([[(r["bbox_xyxy"][0] + r["bbox_xyxy"][2]) / 2, (r["bbox_xyxy"][1] + r["bbox_xyxy"][3]) / 2]
                      for r in rows])
        t = np.array([r["timestamp_seconds"] for r in rows])
        tail = slice(max(len(rows) - 6, 0), len(rows))
        h = np.mean([r["bbox_xyxy"][3] - r["bbox_xyxy"][1] for r in rows[tail]])
        if len(rows) > 2:  # least-squares velocity over the tail, clamped to a plausible speed
            tt = t[tail] - t[tail].mean()
            v = (tt[:, None] * (c[tail] - c[tail].mean(axis=0))).sum(axis=0) / max((tt ** 2).sum(), 1e-6)
        else:
            v = np.zeros(2)
        sp = float(np.linalg.norm(v))
        if sp > max_speed * h:
            v = v * (max_speed * h / sp)
        w = np.mean([r["bbox_xyxy"][2] - r["bbox_xyxy"][0] for r in rows[tail]])
        info[tid] = {"cat": CATEGORY[_majority_class(rows)], "t0": t[0], "t1": t[-1], "c0": c[0], "c1": c[-1],
                     "v": v, "h": h, "w": w, "f0": rows[0]["frame_id"], "f1": rows[-1]["frame_id"]}

    def hidden(a, b) -> bool:
        """Was a's predicted box behind another track during the gap before b starts?"""
        ia, gap_frames = info[a], range(info[a]["f1"] + 1, info[b]["f0"])
        if not len(gap_frames):
            return False
        hits = 0
        for f in gap_frames:
            cx, cy = ia["c1"] + ia["v"] * ((f - ia["f1"]) / max(fps, 1e-6))
            pb = (cx - ia["w"] / 2, cy - ia["h"] / 2, cx + ia["w"] / 2, cy + ia["h"] / 2)
            cov = max((_inter(pb, ob) / max(_area(pb), 1e-6) for o, ob in boxes_at.get(f, []) if o not in (a, b)),
                      default=0.0)
            hits += cov >= occ_cover
        return hits >= occ_frac * len(gap_frames)
    cands = []
    for a, ia in info.items():
        for b, ib in info.items():
            gap = ib["t0"] - ia["t1"]
            if a == b or ia["cat"] != ib["cat"] or ib["f0"] <= ia["f1"] or gap > max(max_gap, occ_gap):
                continue
            occluded = gap > max_gap
            if occluded and not hidden(a, b):
                continue
            hb = np.mean([r["bbox_xyxy"][3] - r["bbox_xyxy"][1] for r in groups[b][:6]])
            if max(hb, ia["h"]) / max(min(hb, ia["h"]), 1.0) > size_ratio:
                continue
            pred = ia["c1"] + ia["v"] * gap
            dist = float(np.linalg.norm(ib["c0"] - pred))
            if dist <= k_h * max(ia["h"], 1.0):
                cands.append((dist / max(ia["h"], 1.0) + gap, a, b, gap, dist, occluded))
    cands.sort()
    succ, pred_of, log = {}, {}, []
    for cost, a, b, gap, dist, occluded in cands:
        if a in succ or b in pred_of:
            continue
        succ[a], pred_of[b] = b, a
        log.append({"from_raw_id": int(b), "into_raw_id": int(a), "gap_s": round(gap, 3),
                    "dist_px": round(dist, 1), "dist_box_heights": round(dist / max(info[a]["h"], 1.0), 2),
                    "through_occlusion": bool(occluded)})
    root = {}
    for tid in groups:
        r = tid
        while r in pred_of:
            r = pred_of[r]
        root[tid] = r
    return root, log


def build_tracks(raw_rows: list[dict], fps: float, frame_size: tuple[int, int], n_frames: int,
                 cfg: PipelineConfig) -> tuple[list[TrackRecord], list[dict], list[dict]]:
    """raw tracker rows -> (TrackRecords with V/P/B ids, per-track summary, merge log)."""
    groups = _group(raw_rows, "raw_id")
    root, merges = merge_tracklets(groups, fps, cfg)
    merged = defaultdict(list)
    for tid, rows in groups.items():
        merged[root[tid]].extend(rows)
    prefixes = cfg.tracking["id_prefixes"]
    order = sorted(merged, key=lambda k: min(r["frame_id"] for r in merged[k]))
    counters, final_id = Counter(), {}
    for k in order:
        p = prefixes[CATEGORY[_majority_class(merged[k])]]
        counters[p] += 1
        final_id[k] = f"{p}{counters[p]}"
    W, H = frame_size
    edge = 0.02 * max(W, H)
    records, summary = [], []
    for k in order:
        rows = sorted(merged[k], key=lambda r: r["frame_id"])
        cls = _majority_class(rows)
        tid = final_id[k]
        for r in rows:
            x1, y1, x2, y2 = r["bbox_xyxy"]
            x1, x2 = sorted((min(max(x1, 0), W), min(max(x2, 0), W)))
            y1, y2 = sorted((min(max(y1, 0), H), min(max(y2, 0), H)))
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            records.append(TrackRecord(**{"track_id": tid, "frame_id": r["frame_id"],
                                          "timestamp_seconds": r["timestamp_seconds"], "class": cls,
                                          "bbox_xyxy": (round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)),
                                          "center_xy": (round((x1 + x2) / 2, 1), round((y1 + y2) / 2, 1)),
                                          "confidence": round(min(max(r["confidence"], 0.0), 1.0), 4)}))

        def at_edge(b):
            return b[0] <= edge or b[1] <= edge or b[2] >= W - edge or b[3] >= H - edge
        f0, f1 = rows[0]["frame_id"], rows[-1]["frame_id"]
        summary.append({
            "track_id": tid, "class": cls, "class_votes": dict(Counter(r["class"] for r in rows)),
            "first_frame": f0, "last_frame": f1, "t_start": rows[0]["timestamp_seconds"],
            "t_end": rows[-1]["timestamp_seconds"], "frames_observed": len(rows),
            "duration_s": round(rows[-1]["timestamp_seconds"] - rows[0]["timestamp_seconds"], 3),
            "coverage": round(len(rows) / (f1 - f0 + 1), 3),
            "mean_conf": round(float(np.mean([r["confidence"] for r in rows])), 3),
            "raw_ids": sorted({r["raw_id"] for r in rows}),
            "recovered_frames": sum(bool(r.get("recovered")) for r in rows),
            "starts_at_edge_or_clip_start": bool(at_edge(rows[0]["bbox_xyxy"]) or f0 == 0),
            "ends_at_edge_or_clip_end": bool(at_edge(rows[-1]["bbox_xyxy"]) or f1 >= n_frames - 1),
        })
    for mg in merges:
        mg["track_id"] = final_id[root[mg["into_raw_id"]]]
    return records, summary, merges


def quality(summary: list[dict], merges: list[dict], fps: float, cfg: PipelineConfig) -> dict:
    short = float(cfg.tracking.get("short_track_seconds", 0.5))
    by_cat = Counter(s["track_id"][0] for s in summary)
    durs = [s["duration_s"] for s in summary]
    return {
        "tracks": len(summary), "tracks_by_prefix": dict(by_cat),
        "short_tracks": sum(d < short for d in durs), "short_track_seconds": short,
        "median_duration_s": round(float(np.median(durs)), 2) if durs else 0,
        "lost_mid_scene": sum(not s["ends_at_edge_or_clip_end"] for s in summary),
        "born_mid_scene": sum(not s["starts_at_edge_or_clip_start"] for s in summary),
        "tracklet_merges": len(merges),
        "mean_coverage": round(float(np.mean([s["coverage"] for s in summary])), 3) if summary else 0,
    }


# ------------------------------------------------------------------ trajectories
def trajectories(records: list[TrackRecord], window: int = 5) -> list[dict]:
    """Per observed frame: box centre, ground point (bottom centre) and a centred moving-average
    smoothing of the ground point (window frames, shrinking at the ends)."""
    by = defaultdict(list)
    for r in records:
        by[r.track_id].append(r)
    out = []
    for tid, rs in by.items():
        rs.sort(key=lambda r: r.frame_id)
        g = np.array([[(r.bbox_xyxy[0] + r.bbox_xyxy[2]) / 2, r.bbox_xyxy[3]] for r in rs])
        half = window // 2
        sm = np.array([g[max(i - half, 0):i + half + 1].mean(axis=0) for i in range(len(g))])
        for r, gp, s in zip(rs, g, sm):
            out.append({"track_id": tid, "frame_id": r.frame_id, "timestamp_seconds": r.timestamp_seconds,
                        "class": r.cls, "cx": r.center_xy[0], "cy": r.center_xy[1],
                        "ground_x": round(float(gp[0]), 1), "ground_y": round(float(gp[1]), 1),
                        "ground_x_smooth": round(float(s[0]), 1), "ground_y_smooth": round(float(s[1]), 1),
                        "box_w": round(r.bbox_xyxy[2] - r.bbox_xyxy[0], 1),
                        "box_h": round(r.bbox_xyxy[3] - r.bbox_xyxy[1], 1)})
    return out


# ------------------------------------------------------------------ track-based plate masking
def propagate_plates(records: list[TrackRecord], mask_log: list[MaskLogEntry], min_vehicle_width: float = 40
                     ) -> list[MaskLogEntry]:
    """For each vehicle / two-wheeler track: wherever a plate was detected inside the track's box, record its
    position relative to the box; on every other frame of the track, add a plate region at the relative
    position from the nearest frame (in time) with a detection. Returns ONLY the new entries
    (detector 'track_propagated'). Closes per-frame detector gaps (Phase 1 residual)."""
    plates = defaultdict(list)
    for e in mask_log:
        if e.region_type == "plate" and e.detector != "track_propagated":
            plates[e.frame_id].append(e)
    by = defaultdict(list)
    for r in records:
        if r.track_id[0] in "VB":
            by[r.track_id].append(r)
    new = []
    for tid, rs in by.items():
        rs.sort(key=lambda r: r.frame_id)
        anchors = []  # (frame_id, relative box, conf)
        has_plate = set()
        for r in rs:
            x1, y1, x2, y2 = r.bbox_xyxy
            w, h = x2 - x1, y2 - y1
            for p in plates.get(r.frame_id, []):
                px1, py1, px2, py2 = p.bbox_xyxy
                cx, cy = (px1 + px2) / 2, (py1 + py2) / 2
                if x1 <= cx <= x2 and y1 <= cy <= y2 and (px2 - px1) < 0.9 * w:
                    anchors.append((r.frame_id, ((px1 - x1) / w, (py1 - y1) / h, (px2 - x1) / w, (py2 - y1) / h),
                                    p.confidence))
                    has_plate.add(r.frame_id)
        if not anchors:
            continue
        af = np.array([a[0] for a in anchors])
        for r in rs:
            x1, y1, x2, y2 = r.bbox_xyxy
            w, h = x2 - x1, y2 - y1
            if r.frame_id in has_plate or w < min_vehicle_width:
                continue
            _, (a, b, c, d), conf = anchors[int(np.argmin(np.abs(af - r.frame_id)))]
            new.append(MaskLogEntry(frame_id=r.frame_id, timestamp_seconds=r.timestamp_seconds, region_type="plate",
                                    bbox_xyxy=(round(x1 + a * w, 1), round(y1 + b * h, 1),
                                               round(x1 + c * w, 1), round(y1 + d * h, 1)),
                                    confidence=conf, detector="track_propagated"))
    return new


# ------------------------------------------------------------------ io
def write_detections(frames: list[DetectionFrame], path: Path) -> None:
    path.write_text(json.dumps([f.model_dump(by_alias=True) for f in frames], separators=(",", ":")),
                    encoding="utf-8")


def write_tracks(records: list[TrackRecord], json_path: Path, csv_path: Path) -> None:
    rows = [r.model_dump(by_alias=True) for r in records]
    json_path.write_text(json.dumps(rows, separators=(",", ":")), encoding="utf-8")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["track_id"])
        w.writeheader()
        for r in rows:
            w.writerow({k: (" ".join(map(str, v)) if isinstance(v, (list, tuple)) else v) for k, v in r.items()})


def read_tracks(json_path: Path) -> list[TrackRecord]:
    return [TrackRecord.model_validate(r) for r in json.loads(Path(json_path).read_text(encoding="utf-8"))]


def write_csv(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["track_id"])
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------ impact links / participant chains
def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def suggest_links(records: list[TrackRecord], cfg: PipelineConfig) -> list[dict]:
    """Candidate continuations that tracklet merging (rightly) refuses: a track that ends and another that
    starts close in time and place, of ANY class or size (a car that rolls over, a person who falls and is
    re-detected as another class). Allows a short time overlap (the old track coasting while the new one is
    born). Output is a SUGGESTION for reviewer confirmation, never an automatic merge."""
    lc = cfg.tracking.get("link_suggestions", {})
    max_gap, max_overlap = float(lc.get("max_gap_seconds", 1.0)), float(lc.get("max_overlap_seconds", 0.7))
    k = float(lc.get("max_center_dist_box_heights", 1.5))
    min_obs = int(lc.get("min_frames", 3))
    by = defaultdict(list)
    for r in records:
        by[r.track_id].append(r)
    tr = {t: sorted(v, key=lambda r: r.frame_id) for t, v in by.items() if len(v) >= min_obs}
    out = []
    for a, ra in tr.items():
        for b, rb in tr.items():
            if a == b:
                continue
            gap = rb[0].timestamp_seconds - ra[-1].timestamp_seconds
            if not (-max_overlap <= gap <= max_gap) or rb[0].frame_id <= ra[0].frame_id \
                    or rb[-1].frame_id <= ra[-1].frame_id:
                continue
            # compare B's first box with A's box at (or just before) that moment
            fa = [r for r in ra if r.frame_id <= rb[0].frame_id] or ra[:1]
            ba, bb = fa[-1].bbox_xyxy, rb[0].bbox_xyxy
            ha, hb = ba[3] - ba[1], bb[3] - bb[1]
            ca = ((ba[0] + ba[2]) / 2, (ba[1] + ba[3]) / 2)
            cb = ((bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2)
            dist = float(np.hypot(ca[0] - cb[0], ca[1] - cb[1]))
            iou = _iou(ba, bb)
            if gap < 0 and iou < 0.1:      # coexisting tracks must be the same box to be one object
                continue
            if dist > k * max(ha, hb, 1.0) and iou <= 0:
                continue
            out.append({"from": a, "to": b, "from_class": ra[0].cls, "to_class": rb[0].cls,
                        "from_end_s": ra[-1].timestamp_seconds, "to_start_s": rb[0].timestamp_seconds,
                        "gap_s": round(gap, 3), "iou": round(iou, 3),
                        "dist_box_heights": round(dist / max(ha, hb, 1.0), 2),
                        "from_frame": fa[-1].frame_id, "to_frame": rb[0].frame_id,
                        "class_change": ra[0].cls != rb[0].cls,
                        "size_ratio": round(max(ha, hb) / max(min(ha, hb), 1.0), 2),
                        "score": round(abs(gap) + dist / max(ha, hb, 1.0) - iou, 3), "status": "uncertain"})
    out.sort(key=lambda d: d["score"])
    return out


def build_chains(links: list[dict]) -> list[list[str]]:
    """Greedy (best score first): each track gets at most one successor and one predecessor."""
    succ, pred = {}, {}
    for l in links:
        if l["from"] in succ or l["to"] in pred:
            continue
        # avoid cycles
        r = l["from"]
        while r in pred:
            r = pred[r]
        if r == l["to"]:
            continue
        succ[l["from"]], pred[l["to"]] = l["to"], l["from"]
    chains = []
    for start in succ:
        if start in pred:
            continue
        c = [start]
        while c[-1] in succ:
            c.append(succ[c[-1]])
        chains.append(c)
    return chains


def chain_continuity(records: list[TrackRecord], ids: list[str], frame_ts: dict[int, float],
                     t0: float | None = None, t1: float | None = None) -> dict:
    """Share of frames in [t0, t1] (default: the chain's span) in which any ID of the chain is tracked."""
    fr = sorted({r.frame_id for r in records if r.track_id in ids})
    if not fr:
        return {"ids": ids, "frames_in_window": 0, "frames_tracked": 0, "coverage": 0.0}
    t0 = frame_ts[fr[0]] if t0 is None else t0
    t1 = frame_ts[fr[-1]] if t1 is None else t1
    window = [f for f, t in frame_ts.items() if t0 - 1e-9 <= t <= t1 + 1e-9]
    hit = len(set(window) & set(fr))
    return {"ids": ids, "t0": round(t0, 3), "t1": round(t1, 3), "frames_in_window": len(window),
            "frames_tracked": hit, "coverage": round(hit / len(window), 3) if window else 0.0,
            "id_changes": len(ids) - 1}
