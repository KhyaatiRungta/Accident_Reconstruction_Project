"""Phase 2 runner: detection + tracking + trajectories (+ track-based plate masking) for one clip.

Reads the ORIGINAL video (via the Phase 1 frame index); overlays are drawn on the MASKED video.

outputs/<clip_id>/
  detections.json            per frame, per-class thresholds applied (original-frame pixels)
  tracks.json, tracks.csv    primary tracker (config tracking.tracker), V/P/B ids, after tracklet merging
  trajectories.csv           centre, ground point (bottom centre), smoothed ground point
  detection_video.mp4        masked video + detection boxes
  tracking_video.mp4         masked video + track ids and trails
  phase2/track_summary.csv, tracklet_merges.json, tracker_comparison.json, summary.json,
         contact_sheet.jpg (tracking overlay at keyframes), trajectory_plot.jpg, report.html
"""
from __future__ import annotations

import hashlib
import html
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .config import DEFAULT_CONFIG, PipelineConfig
from .phase1 import _img_b64, _label, contact_sheet
from .preprocessing import read_frame_index
from .privacy import read_mask_log, render_masked, write_mask_log
from .run_record import save_run, start_run
from .tracking import (build_chains, build_tracks, chain_continuity, detect_and_track, propagate_plates, quality,
                       read_tracks, suggest_links, trajectories, write_csv, write_detections, write_tracks)
from .video_io import iter_frames, probe_video, read_frames_at


def colour(tid: str) -> tuple[int, int, int]:
    h = int(hashlib.md5(tid.encode()).hexdigest()[:4], 16) % 180
    hsv = np.uint8([[[h, 220, 255]]])
    return tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def _writer(path: Path, w: int, h: int, fps: float):
    import imageio_ffmpeg
    wr = imageio_ffmpeg.write_frames(str(path), (w, h), fps=fps, codec="libx264", pix_fmt_in="rgb24",
                                     pix_fmt_out="yuv420p", output_params=["-crf", "23", "-preset", "veryfast"],
                                     macro_block_size=1)
    wr.send(None)
    return wr


def _even(img):
    h, w = img.shape[:2]
    if h % 2 or w % 2:
        img = cv2.copyMakeBorder(img, 0, h % 2, 0, w % 2, cv2.BORDER_CONSTANT)
    return np.ascontiguousarray(img[:, :, ::-1])


def render_overlays(masked_video: Path, det_frames, records, traj, fps: float, out_dir: Path,
                    keyframe_ids: set[int], trail_s: float = 2.0) -> dict[int, np.ndarray]:
    """One decode of the masked video -> detection_video.mp4 + tracking_video.mp4.
    Returns {keyframe_id: tracking overlay frame} for the contact sheet."""
    dets = {f.frame_id: f.detections for f in det_frames}
    trk = defaultdict(list)
    for r in records:
        trk[r.frame_id].append(r)
    path_pts = defaultdict(list)  # track -> [(frame, x, y)]
    for t in traj:
        path_pts[t["track_id"]].append((t["frame_id"], t["ground_x_smooth"], t["ground_y_smooth"]))
    trail_frames = int(round(trail_s * fps))
    wd = wt = None
    kf = {}
    try:
        for fid, _, img in iter_frames(masked_video):
            h, w = img.shape[:2]
            if wd is None:
                ew, eh = w + w % 2, h + h % 2
                wd, wt = _writer(out_dir / "detection_video.mp4", ew, eh, fps), _writer(out_dir / "tracking_video.mp4", ew, eh, fps)
            fs = max(0.35, min(w, h) / 1100)
            a = img.copy()
            for d in dets.get(fid, []):
                x1, y1, x2, y2 = map(int, d.bbox_xyxy)
                cv2.rectangle(a, (x1, y1), (x2, y2), (0, 255, 255), 1)
                cv2.putText(a, f"{d.cls} {d.confidence:.2f}", (x1, max(y1 - 3, 10)), cv2.FONT_HERSHEY_SIMPLEX, fs,
                            (0, 255, 255), 1, cv2.LINE_AA)
            wd.send(_even(_label(a, f"detections  f{fid}", 0.45)))
            b = img.copy()
            for r in trk.get(fid, []):
                c = colour(r.track_id)
                pts = [(int(x), int(y)) for f, x, y in path_pts[r.track_id] if fid - trail_frames <= f <= fid]
                if len(pts) > 1:
                    cv2.polylines(b, [np.array(pts, np.int32)], False, c, 2, cv2.LINE_AA)
                x1, y1, x2, y2 = map(int, r.bbox_xyxy)
                cv2.rectangle(b, (x1, y1), (x2, y2), c, 2)
                cv2.putText(b, r.track_id, (x1, max(y1 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, fs * 1.3, c, 2, cv2.LINE_AA)
            b = _label(b, f"tracks  f{fid}", 0.45)
            if fid in keyframe_ids:
                kf[fid] = b
            wt.send(_even(b))
    finally:
        for wr in (wd, wt):
            if wr is not None:
                wr.close()
    return kf


def trajectory_plot(bg_path: Path, traj: list[dict], summary: list[dict], out: Path, min_s: float = 0.5) -> None:
    bg = cv2.imread(str(bg_path))
    img = (bg * 0.45).astype(np.uint8)
    dur = {s["track_id"]: s["duration_s"] for s in summary}
    by = defaultdict(list)
    for t in traj:
        by[t["track_id"]].append((t["frame_id"], t["ground_x_smooth"], t["ground_y_smooth"]))
    fs = max(0.4, min(img.shape[:2]) / 1000)
    for tid, pts in by.items():
        if dur.get(tid, 0) < min_s:
            continue
        pts.sort()
        p = np.array([(x, y) for _, x, y in pts], np.int32)
        c = colour(tid)
        cv2.polylines(img, [p], False, c, 2, cv2.LINE_AA)
        cv2.circle(img, tuple(p[0]), 3, c, -1)
        cv2.arrowedLine(img, tuple(p[max(len(p) - 4, 0)]), tuple(p[-1]), c, 2, tipLength=0.5)
        cv2.putText(img, tid, (int(p[-1][0]) + 3, int(p[-1][1])), cv2.FONT_HERSHEY_SIMPLEX, fs, c, 1, cv2.LINE_AA)
    cv2.imwrite(str(out), _label(img, f"ground-point trajectories (tracks >= {min_s}s; dot = start, arrow = end)", 0.5),
                [cv2.IMWRITE_JPEG_QUALITY, 90])


def link_review_sheet(masked_video: Path, links: list[dict], records, out: Path, n: int = 12) -> None:
    """Per suggested link: the old track's last box | the new track's first box (masked frames)."""
    if out.exists():
        out.unlink()
    if not links:
        return
    links = links[:n]
    box = {(r.track_id, r.frame_id): r.bbox_xyxy for r in records}
    frames = read_frames_at(masked_video, sorted({l["from_frame"] for l in links} | {l["to_frame"] for l in links}))
    rows = []
    for l in links:
        pair = []
        for tid, fid in ((l["from"], l["from_frame"]), (l["to"], l["to_frame"])):
            img = frames[fid][1].copy()
            x1, y1, x2, y2 = map(int, box[(tid, fid)])
            cv2.rectangle(img, (x1, y1), (x2, y2), colour(tid), 2)
            pad = max(x2 - x1, y2 - y1)
            H, W = img.shape[:2]
            crop = img[max(y1 - pad, 0):min(y2 + pad, H), max(x1 - pad, 0):min(x2 + pad, W)]
            crop = cv2.resize(crop, (240, 180))
            pair.append(_label(crop, f"{tid} f{fid}", 0.45))
        head = _label(np.zeros((22, 486, 3), np.uint8),
                      f"{l['from']}->{l['to']} gap {l['gap_s']}s iou {l['iou']} d {l['dist_box_heights']}h", 0.42)
        rows.append(np.vstack([head, np.hstack([pair[0], np.full((180, 6, 3), 255, np.uint8), pair[1]])]))
    cols = 3
    blank = np.zeros_like(rows[0])
    grid = [rows[i:i + cols] for i in range(0, len(rows), cols)]
    cv2.imwrite(str(out), np.vstack([np.hstack(g + [blank] * (cols - len(g))) for g in grid]),
                [cv2.IMWRITE_JPEG_QUALITY, 88])


def write_links(out: Path, cfg: PipelineConfig, log=print) -> dict:
    """Impact-link suggestions + participant_ids.yaml (pre-filled, UNCONFIRMED) + chain continuity.
    A participant_ids.yaml whose status is 'confirmed' is never overwritten (reviewer edits win)."""
    import yaml
    p2 = out / "phase2"
    records = read_tracks(out / "tracks.json")
    index = read_frame_index(out / "frame_index.csv")
    ts = {r.frame_id: r.timestamp_seconds for r in index}
    links = suggest_links(records, cfg)
    (p2 / "link_suggestions.json").write_text(json.dumps(links, indent=1), encoding="utf-8")
    chains = build_chains(links)
    in_chain = [l for l in links if any(l["from"] in c and l["to"] in c for c in chains)]
    link_review_sheet(out / "anonymized_video.mp4", in_chain, records, p2 / "link_review.jpg")
    pid = out / "participant_ids.yaml"
    existing = yaml.safe_load(pid.read_text(encoding="utf-8")) if pid.exists() else None
    if existing and existing.get("status") in ("confirmed", "draft"):  # reviewer work is never overwritten
        groups = [g["ids"] for g in existing.get("participants", [])]
        status = existing["status"]
        log(f"[{out.name}] participant_ids.yaml is {status}: kept as is")
    else:
        groups, status = chains, "unconfirmed"
        doc = {"clip_id": out.name, "status": "unconfirmed",
               "note": ("Suggested ID chains: each list is believed to be ONE road user whose track broke "
                        "(e.g. at impact). Reviewer: fix the lists, add a label, then set status: confirmed. "
                        "Evidence: phase2/link_review.jpg, phase2/link_suggestions.json."),
               "participants": [{"label": "", "ids": c} for c in chains]}
        pid.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), encoding="utf-8")
    cont = [chain_continuity(records, g, ts) for g in groups]
    (p2 / "chain_continuity.json").write_text(json.dumps(cont, indent=1), encoding="utf-8")
    log(f"[{out.name}] links: {len(links)} suggestions, {len(chains)} chains")
    return {"link_suggestions": len(links), "chains": len(chains), "participant_ids_status": status}


def write_report(clip_id: str, s: dict, summary: list[dict], p2: Path) -> None:
    top = sorted(summary, key=lambda x: -x["duration_s"])[:40]
    trows = "".join(
        f"<tr><td style='color:rgb{colour(t['track_id'])[::-1]}'><b>{t['track_id']}</b></td><td>{t['class']}</td>"
        f"<td>{t['t_start']:.2f}–{t['t_end']:.2f}</td><td>{t['frames_observed']}</td><td>{t['coverage']}</td>"
        f"<td>{t['mean_conf']}</td><td>{len(t['raw_ids'])}</td><td>{'' if t['ends_at_edge_or_clip_end'] else 'lost mid-scene'}</td></tr>"
        for t in top)
    srows = "".join(f"<tr><th>{html.escape(k)}</th><td>{html.escape(json.dumps(v))}</td></tr>" for k, v in s.items())
    page = f"""<!doctype html><meta charset="utf-8"><title>Phase 2 {html.escape(clip_id)}</title>
<style>body{{font-family:system-ui,sans-serif;margin:24px;max-width:1400px}}table{{border-collapse:collapse;margin-bottom:16px}}
th,td{{border:1px solid #ccc;padding:3px 8px;text-align:left;vertical-align:top}}th{{background:#f3f3f3}}img,video{{max-width:100%}}</style>
<h1>Phase 2: detection and tracking ({html.escape(clip_id)})</h1>
<p>Track IDs are clip-local labels (V vehicle, P pedestrian, B bicycle/motorcycle), not identities. Video and images are
privacy-masked. Please note any wrong IDs (a switch, or one road user split into several IDs) with the time.</p>
<h2>Tracking video</h2><video controls src="../tracking_video.mp4"></video>
<h2>Trajectories</h2><img src="data:image/jpeg;base64,{_img_b64(p2 / 'trajectory_plot.jpg')}">
<h2>Tracks at keyframes</h2><img src="data:image/jpeg;base64,{_img_b64(p2 / 'contact_sheet.jpg')}">
<h2>Suggested ID chains (track breaks, e.g. at impact): please confirm in participant_ids.yaml</h2>
{"<img src='data:image/jpeg;base64," + _img_b64(p2 / 'link_review.jpg') + "'>" if (p2 / 'link_review.jpg').exists() else "<p>none</p>"}
<h2>Longest tracks</h2><table><tr><th>id</th><th>class</th><th>time (s)</th><th>frames</th><th>coverage</th>
<th>mean conf</th><th>raw tracklets</th><th>note</th></tr>{trows}</table>
<h2>Summary</h2><table>{srows}</table>
<p>Detection video: <a href="../detection_video.mp4">detection_video.mp4</a></p>"""
    (p2 / "report.html").write_text(page, encoding="utf-8")


def render_phase2_visuals(out: Path, det_frames, records, traj, summary, fps: float, index, keyframes: set[int]) -> None:
    """Everything Phase 2 draws on the MASKED video: detection/tracking videos, contact sheet, trajectory plot.
    Re-run whenever anonymized_video.mp4 is re-rendered (e.g. after a privacy fix)."""
    p2, kf_dir = out / "phase2", out / "privacy_masked" / "keyframes"
    kf = render_overlays(out / "anonymized_video.mp4", det_frames, records, traj, fps, out, keyframes)
    tmp = p2 / "_kf"
    tmp.mkdir(exist_ok=True)
    for old in tmp.glob("*.jpg"):
        old.unlink()
    for fid, im in kf.items():
        cv2.imwrite(str(tmp / f"frame_{fid:06d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 85])
    contact_sheet(tmp, {r.frame_id: r.timestamp_seconds for r in index}, p2 / "contact_sheet.jpg", max_tiles=24,
                  cols=4, tile_w=420)
    for f in tmp.glob("*.jpg"):
        f.unlink()
    tmp.rmdir()
    bg = sorted(kf_dir.glob("frame_*.jpg"))
    trajectory_plot(bg[len(bg) // 2], traj, summary, p2 / "trajectory_plot.jpg")


def run_phase2(video: str | Path, clip_id: str, cfg: PipelineConfig, out_root: str | Path, model=None,
               log=print, moving_camera: bool = False) -> dict:
    video, out = Path(video), Path(out_root) / clip_id
    p2 = out / "phase2"
    p2.mkdir(parents=True, exist_ok=True)
    rec = start_run(out, clip_id, DEFAULT_CONFIG, "phase2")
    t0 = time.time()
    index = read_frame_index(out / "frame_index.csv")
    props = probe_video(video, scan_timestamps=False)
    fps, n = props.fps, len(index)
    primary = cfg.tracking.get("tracker_moving_camera", "botsort.yaml") if moving_camera else cfg.tracking["tracker"]
    names = [primary] + [t for t in cfg.tracking.get("compare_trackers", []) if t != primary]

    # 1. detect once, feed every tracker
    step = max(n // 5, 1)
    det_frames, raw, size, used_sz = detect_and_track(video, cfg, names, model=model,
                                             progress=lambda i, m: log(f"[{clip_id}] detect+track {i}/{m}")
                                             if i % step == 0 else None)
    if len(det_frames) != n:
        raise RuntimeError(f"decoded {len(det_frames)} frames but the frame index has {n}")
    t_detect = time.time() - t0
    write_detections(det_frames, out / "detections.json")

    # 2. tracks (+ merging) for each tracker; primary is written out
    comparison = {}
    for name in names:
        records_n, summary_n, merges_n = build_tracks(raw[name], fps, size, n, cfg)
        comparison[name] = quality(summary_n, merges_n, fps, cfg)
        if name == primary:
            records, summary, merges = records_n, summary_n, merges_n
    write_tracks(records, out / "tracks.json", out / "tracks.csv")
    traj = trajectories(records, int(cfg.tracking.get("smooth_window_frames", 5)))
    write_csv(traj, out / "trajectories.csv")
    write_csv([{**s, "class_votes": json.dumps(s["class_votes"]), "raw_ids": " ".join(map(str, s["raw_ids"]))}
               for s in summary], p2 / "track_summary.csv")
    (p2 / "tracklet_merges.json").write_text(json.dumps(merges, indent=1), encoding="utf-8")
    (p2 / "tracker_comparison.json").write_text(json.dumps(comparison, indent=1), encoding="utf-8")
    link_info = write_links(out, cfg, log)

    # 3. track-based plate masking -> re-render the masked video only if it adds regions
    pp = cfg.privacy.get("plate_propagation", {})
    added = 0
    keyframes = {r.frame_id for r in index if r.is_vlm_keyframe}
    kf_dir = out / "privacy_masked" / "keyframes"
    if pp.get("enabled", True) and (out / "mask_log.csv").exists():
        mlog = [e for e in read_mask_log(out / "mask_log.csv") if e.detector != "track_propagated"]
        new = propagate_plates(records, mlog, float(pp.get("min_vehicle_width_px", 40)))
        added = len(new)
        had = any(e.detector == "track_propagated" for e in read_mask_log(out / "mask_log.csv"))
        if new or had:
            write_mask_log(mlog + new, out / "mask_log.csv")
            render_masked(video, mlog + new, out / "anonymized_video.mp4", cfg, keyframes, kf_dir)
            contact_sheet(kf_dir, {r.frame_id: r.timestamp_seconds for r in index}, out / "phase1" / "contact_sheet.jpg")
            s1p = out / "phase1" / "summary.json"
            if s1p.exists():
                s1 = json.loads(s1p.read_text(encoding="utf-8"))
                from collections import Counter
                full = mlog + new
                s1.update({"mask_regions_total": len(full), "regions_by_type": dict(Counter(e.region_type for e in full)),
                           "regions_by_detector": dict(Counter(e.detector for e in full))})
                s1p.write_text(json.dumps(s1, indent=2), encoding="utf-8")
        log(f"[{clip_id}] plate propagation: +{added} regions")

    # 4. overlays on the masked video, trajectory plot, contact sheet
    render_phase2_visuals(out, det_frames, records, traj, summary, fps, index, keyframes)

    s = {"clip_id": clip_id, "frames": n, "fps": round(fps, 3), "detector": cfg.detection.model,
         "imgsz": used_sz, "detections_total": sum(len(f.detections) for f in det_frames),
         "primary_tracker": primary, "moving_camera": moving_camera, **link_info, "quality": comparison[primary],
         "tracker_comparison": comparison, "plate_regions_propagated": added,
         "detect_track_seconds": round(t_detect, 1), "total_seconds": round(time.time() - t0, 1)}
    (p2 / "summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    write_report(clip_id, s, summary, p2)
    rec["stages"].append({"stage": "phase2", "ok": True, "elapsed_s": s["total_seconds"]})
    rec["outputs"] = [str(out / f) for f in ("detections.json", "tracks.json", "trajectories.csv",
                                             "tracking_video.mp4", "detection_video.mp4")] + [str(p2)]
    save_run(rec, out)
    q = comparison[primary]
    log(f"[{clip_id}] done in {s['total_seconds']}s: {q['tracks']} tracks {q['tracks_by_prefix']}, "
        f"{q['tracklet_merges']} merges, {q['lost_mid_scene']} lost mid-scene, plates +{added}")
    return s
