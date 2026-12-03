"""Privacy fixes found in the Phase 3 audit, applied to existing outputs (general rules, every clip checked):

1. Oversized 'lying person' head masks (a person box merged with a vehicle) -> head squares at both ends
   (privacy.lying_regions). Fixes the 000339 f60-64 blur that hid the impact.
2. People LYING on the road whom the normal detectors miss: for every Phase 3 vanish probe that re-found a lying
   person, follow that person frame by frame (low-threshold person detection in a crop that moves with them) and
   mask the WHOLE body box (head position unknown when lying). Fixes the unmasked head at LAPD 5.41-5.54 s.

Only clips whose mask log changes are re-rendered: anonymized video + keyframes (Phase 1), detection/tracking
videos + sheets (Phase 2), then Phase 3. The previous mask log is kept as mask_log.before_privacy_fix.csv.

python scripts/fix_privacy.py --all           (run Phase 3 first so phase3/vanish_probes.json has trigger boxes)
"""
import argparse
import csv
import json
import shutil
import sys

import numpy as np

from accrecon.candidates import PROBE_DEFAULTS, probe_region
from accrecon.config import REPO_ROOT, load_config, weights_path
from accrecon.manifest import load_manifest
from accrecon.phase1 import contact_sheet
from accrecon.phase2 import render_phase2_visuals
from accrecon.phase3 import run_phase3
from accrecon.preprocessing import read_frame_index
from accrecon.privacy import lying_regions, read_mask_log, render_masked, write_mask_log
from accrecon.schemas import DetectionFrame, MaskLogEntry
from accrecon.tracking import read_tracks
from accrecon.video_io import iter_frames, probe_video, read_frames_at

SEARCH = [REPO_ROOT / "data" / "raw", REPO_ROOT / "tests" / "fixtures"]
FOLLOW_MAX_S, MISS_STOP_S, GAP_FILL, CONF = 60.0, 3.0, 10, 0.05     # follow to the clip end; stop after 3 s unseen


def split_oversized(log, W, H):
    out, n = [], 0
    for e in log:
        if not e.detector.startswith("head_from_person"):
            out.append(e)
            continue
        regs = lying_regions(e.bbox_xyxy, W, H)
        if len(regs) == 1:
            out.append(e)
            continue
        n += 1
        for b in regs:
            out.append(MaskLogEntry(frame_id=e.frame_id, timestamp_seconds=e.timestamp_seconds, region_type="face",
                                    bbox_xyxy=tuple(round(float(v), 1) for v in b), confidence=e.confidence,
                                    detector=e.detector + "_split"))
    return out, n


def _track_person(frames, start_box, W, H, model, max_miss):
    """Follow one person through `frames` ((frame_id, image) pairs, forwards or backwards) from start_box:
    low-threshold person detection in a crop centred on the last position; a hit must be within one box size
    of it. While the person is hidden (e.g. behind a car) the search window and the gate grow (up to 3x), so they
    are re-acquired when they reappear; the follow stops after max_miss frames without them."""
    hits, prev, misses = {}, start_box, 0
    for f, img in frames:
        cx, cy = (prev[0] + prev[2]) / 2, (prev[1] + prev[3]) / 2
        s = max(prev[2] - prev[0], prev[3] - prev[1]) * min(3.0, 1.0 + misses / 10)
        x0, x1 = int(max(0, cx - 2 * s)), int(min(W, cx + 2 * s))
        y0, y1 = int(max(0, cy - 1.5 * s)), int(min(H, cy + 1.5 * s))
        crop = img[y0:y1, x0:x1]
        # lying / falling people are often scored as bicycle or motorcycle: accept those classes here (gated by
        # position and size, and only for masking)
        r = model.predict(crop, conf=CONF, imgsz=960, classes=[0, 1, 3], verbose=False)[0]
        best = None
        for bb, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
            bb = [bb[0] + x0, bb[1] + y0, bb[2] + x0, bb[3] + y0]
            d = np.hypot((bb[0] + bb[2]) / 2 - cx, (bb[1] + bb[3]) / 2 - cy)
            area_r = (bb[2] - bb[0]) * (bb[3] - bb[1]) / max((prev[2] - prev[0]) * (prev[3] - prev[1]), 1.0)
            if d > s or not 0.4 <= area_r <= 2.5:
                continue                        # not the same person
            if best is None or c - d / 1000 > best[0]:
                best = (c - d / 1000, bb, c)
        if best is None:
            misses += 1
            if misses >= max_miss:
                break
            continue
        misses, prev = 0, best[1]
        hits[f] = (best[1], best[2])
    return hits


def follow_lying(video, probe, ts, W, H, model, fps):
    """Start from the probe's VERIFIED lying box of that person, follow them backwards to the frame after they
    vanished and forwards until lost; mask the whole body box. Short gaps are interpolated, and the frames between
    the vanish and the first hit get the nearest box (the person was already down there)."""
    lb = probe.get("lying_boxes") or []
    if not lb:
        return []
    f_start, box0 = lb[0][0], lb[0][1]
    n, f_v = len(ts), probe["frame_id"] + 1
    last = min(n - 1, f_start + int(FOLLOW_MAX_S * fps))
    max_miss = int(MISS_STOP_S * fps)
    hits = {f_start: (box0, 0.05)}
    back = read_frames_at(video, list(range(f_v, f_start)))           # a few frames: random access
    hits.update(_track_person([(f, back[f][1]) for f in range(f_start - 1, f_v - 1, -1)], box0, W, H, model, max_miss))
    forward = ((f, img) for f, _, img in iter_frames(video) if f_start < f <= last)   # stream: 1080p frames are big
    hits.update(_track_person(forward, box0, W, H, model, max_miss))
    fs = sorted(hits)
    # falling, before the first hit: the person is somewhere between the last standing box and the first lying
    # box -> mask their UNION (over-masks a few frames, never leaves the person exposed)
    tb, fb = probe["box"], hits[fs[0]][0]
    union = [min(tb[0], fb[0]), min(tb[1], fb[1]), max(tb[2], fb[2]), max(tb[3], fb[3])]
    for f in range(f_v, fs[0]):
        hits[f] = (union, hits[fs[0]][1])
    if fs[0] == f_start and f_start > f_v:      # nothing tracked backwards: the start frame itself is uncertain too
        hits[f_start] = (union, hits[f_start][1])
    fs = sorted(hits)
    def near(p, q):                             # same place: centres within 1.5 box sizes
        s = max(p[2] - p[0], p[3] - p[1], q[2] - q[0], q[3] - q[1])
        return np.hypot((p[0] + p[2] - q[0] - q[2]) / 2, (p[1] + p[3] - q[1] - q[3]) / 2) <= 1.5 * s
    for a, b in zip(fs, fs[1:]):                # fill gaps: short ones always, up to 3 s if the person stayed put
        if 1 < b - a and (b - a <= GAP_FILL or (b - a <= MISS_STOP_S * fps and near(hits[a][0], hits[b][0]))):
            for f in range(a + 1, b):
                w = (f - a) / (b - a)
                hits[f] = ([(1 - w) * p + w * q for p, q in zip(hits[a][0], hits[b][0])], min(hits[a][1], hits[b][1]))
    # partial detections (legs only) make the box drift small: never mask less than the person's typical size
    mw = float(np.median([b[0][2] - b[0][0] for b in hits.values()]))
    mh = float(np.median([b[0][3] - b[0][1] for b in hits.values()]))
    for f, (b, c) in list(hits.items()):
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        w, h = max(b[2] - b[0], mw if b[2] - b[0] < 0.8 * mw else 0), max(b[3] - b[1], mh if b[3] - b[1] < 0.8 * mh else 0)
        hits[f] = ([max(0, cx - w / 2), max(0, cy - h / 2), min(W, cx + w / 2), min(H, cy + h / 2)], c)
    return [MaskLogEntry(frame_id=f, timestamp_seconds=ts[f], region_type="face",
                         bbox_xyxy=tuple(round(float(v), 1) for v in hits[f][0]),
                         confidence=round(float(min(max(hits[f][1], 0.0), 1.0)), 4),
                         detector="lying_person_follow") for f in sorted(hits)]


def rerender(video, out, cfg, log):
    index = read_frame_index(out / "frame_index.csv")
    keyframes = {r.frame_id for r in index if r.is_vlm_keyframe}
    kf_dir = out / "privacy_masked" / "keyframes"
    render_masked(video, log, out / "anonymized_video.mp4", cfg, keyframes, kf_dir)
    ts = {r.frame_id: r.timestamp_seconds for r in index}
    contact_sheet(kf_dir, ts, out / "phase1" / "contact_sheet.jpg")
    s1p = out / "phase1" / "summary.json"
    if s1p.exists():
        from collections import Counter
        s1 = json.loads(s1p.read_text(encoding="utf-8"))
        s1.update({"mask_regions_total": len(log), "regions_by_type": dict(Counter(e.region_type for e in log)),
                   "regions_by_detector": dict(Counter(e.detector for e in log))})
        s1p.write_text(json.dumps(s1, indent=2), encoding="utf-8")
    det = [DetectionFrame.model_validate(d) for d in json.loads((out / "detections.json").read_text(encoding="utf-8"))]
    with open(out / "trajectories.csv", encoding="utf-8") as f:
        traj = [{**r, "frame_id": int(r["frame_id"]), **{k: float(r[k]) for k in r if k not in ("track_id", "class", "frame_id")}}
                for r in csv.DictReader(f)]
    with open(out / "phase2" / "track_summary.csv", encoding="utf-8") as f:
        summ = [{**r, "duration_s": float(r["duration_s"])} for r in csv.DictReader(f)]
    fps = probe_video(out / "anonymized_video.mp4", scan_timestamps=False).fps
    render_phase2_visuals(out, det, read_tracks(out / "tracks.json"), traj, summ, fps, index, keyframes)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip-id", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--force-rerender", action="store_true", help="re-render even if the mask log is unchanged")
    a = ap.parse_args()
    cfg = load_config()
    out_root = REPO_ROOT / cfg.project.output_dir
    vet = REPO_ROOT / "data" / "clip_vetting.csv"
    with open(vet, encoding="utf-8") as f:
        moving = {v["clip_id"] for v in csv.DictReader(f) if v["fixed_camera"] == "False"}
    rows = [r for r in load_manifest(REPO_ROOT / cfg.project.manifest_path) if a.all or (a.clip_id and r.clip_id in a.clip_id)]
    if not rows:
        sys.exit("no matching clips")
    model, report = None, {}
    for r in rows:
        out = out_root / r.clip_id
        video = next((d / r.filename for d in SEARCH if (d / r.filename).exists()), None)
        if video is None or not (out / "mask_log.csv").exists():
            continue
        props = probe_video(out / "anonymized_video.mp4", scan_timestamps=False)
        W, H, fps = props.width, props.height, props.fps
        log = [e for e in read_mask_log(out / "mask_log.csv") if e.detector != "lying_person_follow"]
        log, n_split = split_oversized(log, W, H)
        added = []
        pl = out / "phase3" / "vanish_probes.json"
        for pr in (json.loads(pl.read_text(encoding="utf-8")) if pl.exists() else []):
            if "redetected_lying" not in pr.get("signals", []):
                continue
            if "lying_boxes" not in pr:
                sys.exit(f"{r.clip_id}: re-run run_phase3.py first (probe log has no lying boxes)")
            if model is None:
                from ultralytics import YOLO
                model = YOLO(str(weights_path(cfg, cfg.detection.model)))
            ts = {x.frame_id: x.timestamp_seconds for x in read_frame_index(out / "frame_index.csv")}
            added += follow_lying(video, pr, ts, W, H, model, fps)
        new_log = sorted(log + added, key=lambda e: e.frame_id)
        old = read_mask_log(out / "mask_log.csv")
        changed = n_split or [(e.frame_id, e.bbox_xyxy) for e in added] != [
            (e.frame_id, e.bbox_xyxy) for e in old if e.detector == "lying_person_follow"]
        report[r.clip_id] = {"oversized_split": n_split, "lying_person_masks": len(added),
                             "frames": [added[0].frame_id, added[-1].frame_id] if added else None, "rerendered": bool(changed)}
        print(r.clip_id, report[r.clip_id], flush=True)
        if not changed and not a.force_rerender:
            continue
        bak = out / "mask_log.before_privacy_fix.csv"
        if not bak.exists():
            shutil.copy(out / "mask_log.csv", bak)
        write_mask_log(new_log, out / "mask_log.csv")
        rerender(video, out, cfg, new_log)
        lp = REPO_ROOT / "data" / "labels" / f"{r.clip_id}.yaml"
        import yaml
        label = yaml.safe_load(lp.read_text(encoding="utf-8")) if lp.exists() else None
        run_phase3(video, r.clip_id, cfg, out_root, log=lambda m: print(m, flush=True),
                   moving_camera=r.clip_id in moving, label=label)
    (out_root / "privacy_fix.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
