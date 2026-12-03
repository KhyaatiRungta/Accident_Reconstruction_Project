"""Phase 1 runner: frame index + privacy masking + review artifacts for one clip.

outputs/<clip_id>/
  frame_index.csv            every original frame: frame_id, container timestamp, keyframe flag
  mask_log.csv               every masked region (boxes only, no identifiers)
  anonymized_video.mp4       masked video (H.264, browser-playable)
  privacy_masked/keyframes/  masked VLM keyframes (frame_<id>.jpg)
  phase1/frame_index_check.json, summary.json, contact_sheet.jpg,
         before_after.jpg (contains UNMASKED pixels: local review only), report.html
"""
from __future__ import annotations

import base64
import html
import json
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .config import DEFAULT_CONFIG, PipelineConfig
from .preprocessing import build_frame_index, check_index_against_video, write_frame_index
from .privacy import (apply_masks, build_detectors, detect_video, held_boxes, read_mask_log, render_masked,
                      write_mask_log)
from .run_record import save_run, start_run
from .video_io import probe_video, read_frames_at


def _label(img, text, scale=0.5):
    cv2.rectangle(img, (0, 0), (img.shape[1], int(26 * scale / 0.5)), (0, 0, 0), -1)
    cv2.putText(img, text, (5, int(18 * scale / 0.5)), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def contact_sheet(kf_dir: Path, index_ts: dict[int, float], out: Path, max_tiles: int = 40, cols: int = 6,
                  tile_w: int = 260) -> int:
    files = sorted(kf_dir.glob("frame_*.jpg"))
    if len(files) > max_tiles:
        files = [files[i] for i in np.linspace(0, len(files) - 1, max_tiles).round().astype(int)]
    tiles = []
    for f in files:
        fid = int(f.stem.split("_")[1])
        im = cv2.imread(str(f))
        im = cv2.resize(im, (tile_w, int(im.shape[0] * tile_w / im.shape[1])))
        tiles.append(_label(im, f"f{fid}  t={index_ts[fid]:.2f}s", 0.42))
    blank = np.zeros_like(tiles[0])
    rows = [tiles[i:i + cols] for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(out), np.vstack([np.hstack(r + [blank] * (cols - len(r))) for r in rows]),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    return len(tiles)


def before_after(video: Path, log, cfg: PipelineConfig, out: Path, n: int = 4, width: int = 560) -> list[int]:
    """Frames with the most regions (spread over time): original with boxes | masked."""
    counts = Counter(e.frame_id for e in log)
    total = probe_video(video, scan_timestamps=False).frame_count
    if counts:
        chosen = []
        for fid, _ in counts.most_common():
            if all(abs(fid - c) > total / (2 * n) for c in chosen):
                chosen.append(fid)
            if len(chosen) == n:
                break
    else:
        chosen = np.linspace(0, total - 1, n).round().astype(int).tolist()
    chosen = sorted(chosen)
    frames = read_frames_at(video, chosen)
    boxes = held_boxes(log, int(cfg.privacy.get("temporal_hold_frames", 0)))
    p = cfg.privacy
    colours = {"face": (0, 200, 255), "plate": (255, 160, 0)}
    rows = []
    for fid in chosen:
        ts, img = frames[fid]
        before = img.copy()
        for e in (e for e in log if e.frame_id == fid):
            x1, y1, x2, y2 = map(int, e.bbox_xyxy)
            cv2.rectangle(before, (x1, y1), (x2, y2), colours[e.region_type], 2)
        after = apply_masks(img, boxes.get(fid, []), p.get("method", "gaussian"), p.get("box_expand_ratio", 0.2),
                            p.get("blur_kernel", 51), p.get("pixelate_blocks", 12))
        s = width / img.shape[1]
        b = _label(cv2.resize(before, None, fx=s, fy=s), f"ORIGINAL f{fid} t={ts:.2f}s  ({counts.get(fid, 0)} regions)")
        a = _label(cv2.resize(after, None, fx=s, fy=s), f"MASKED f{fid}")
        rows.append(np.hstack([b, np.full((b.shape[0], 6, 3), 255, np.uint8), a]))
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return chosen


def _img_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def write_report(clip_id: str, summary: dict, p1: Path) -> Path:
    s = summary
    rows = "".join(f"<tr><th>{html.escape(k)}</th><td>{html.escape(json.dumps(v) if isinstance(v, (dict, list)) else str(v))}</td></tr>"
                   for k, v in s.items())
    page = f"""<!doctype html><meta charset="utf-8"><title>Phase 1 {html.escape(clip_id)}</title>
<style>body{{font-family:system-ui,sans-serif;margin:24px;max-width:1400px}}table{{border-collapse:collapse;margin-bottom:16px}}
th,td{{border:1px solid #ccc;padding:4px 10px;text-align:left;vertical-align:top}}th{{background:#f3f3f3}}img,video{{max-width:100%}}
.warn{{background:#fff3cd;padding:8px;border:1px solid #e0c36a}}</style>
<h1>Phase 1: frames and privacy masking ({html.escape(clip_id)})</h1>
<h2>Summary</h2><table>{rows}</table>
<h2>Masked video</h2><video controls src="../anonymized_video.mp4"></video>
<h2>Contact sheet (masked VLM keyframes)</h2><img src="data:image/jpeg;base64,{_img_b64(p1 / 'contact_sheet.jpg')}">
<h2>Before / after</h2><p class="warn">The left column shows UNMASKED pixels with the detected regions outlined
(orange = face/head, blue = plate). Local review only; do not share.</p>
<img src="data:image/jpeg;base64,{_img_b64(p1 / 'before_after.jpg')}">
"""
    out = p1 / "report.html"
    out.write_text(page, encoding="utf-8")
    return out


def run_phase1(video: str | Path, clip_id: str, cfg: PipelineConfig, out_root: str | Path,
               detectors: list | None = None, reuse_mask_log: bool = False, log=print) -> dict:
    video, out = Path(video), Path(out_root) / clip_id
    p1 = out / "phase1"
    p1.mkdir(parents=True, exist_ok=True)
    rec = start_run(out, clip_id, DEFAULT_CONFIG, "phase1")
    t0 = time.time()

    # 1. frame index (native FPS) + keyframe selection
    every = float(cfg.preprocessing.vlm_keyframes.get("every_n_seconds", 0.5))
    rows = build_frame_index(video, every, cfg.preprocessing.timestamps_source)
    write_frame_index(rows, out / "frame_index.csv")
    check = check_index_against_video(rows, video)
    (p1 / "frame_index_check.json").write_text(json.dumps(check, indent=2), encoding="utf-8")
    keyframes = {r.frame_id for r in rows if r.is_vlm_keyframe}
    log(f"[{clip_id}] frame index: {len(rows)} frames, {len(keyframes)} keyframes, check ok={check['ok']}")

    # 2. detection on the ORIGINAL frames -> mask log
    t1 = time.time()
    if reuse_mask_log and (out / "mask_log.csv").exists():
        mlog = read_mask_log(out / "mask_log.csv")
    else:
        dets = detectors or build_detectors(cfg)
        step = max(len(rows) // 10, 1)
        mlog = detect_video(video, dets, lambda i, n: log(f"[{clip_id}] detect {i}/{n}") if i % step == 0 else None)
        write_mask_log(mlog, out / "mask_log.csv")
    t_detect = time.time() - t1

    # 3. render masked video + masked keyframes
    kf_dir = out / "privacy_masked" / "keyframes"
    for old in kf_dir.glob("frame_*.jpg"):
        old.unlink()
    stats = render_masked(video, mlog, out / "anonymized_video.mp4", cfg, keyframes, kf_dir)

    # 4. review artifacts
    ts = {r.frame_id: r.timestamp_seconds for r in rows}
    n_tiles = contact_sheet(kf_dir, ts, p1 / "contact_sheet.jpg")
    chosen = before_after(video, mlog, cfg, p1 / "before_after.jpg")
    by_det = Counter(e.detector for e in mlog)
    by_type = Counter(e.region_type for e in mlog)
    frames_with = {t: len({e.frame_id for e in mlog if e.region_type == t}) for t in ("face", "plate")}
    summary = {
        "clip_id": clip_id, "source_video": video.name, "frames": len(rows), "fps": round(probe_video(video, False).fps, 3),
        "vlm_keyframes": len(keyframes), "keyframe_every_s": every, "frame_index_check": check,
        "mask_regions_total": len(mlog), "regions_by_type": dict(by_type), "regions_by_detector": dict(by_det),
        "frames_with_face_or_head": frames_with["face"], "frames_with_plate": frames_with["plate"],
        "frames_masked_incl_hold": stats["frames_with_masks"],
        "temporal_hold_frames": cfg.privacy.get("temporal_hold_frames"), "before_after_frames": chosen,
        "contact_sheet_tiles": n_tiles, "detect_seconds": round(t_detect, 1),
        "total_seconds": round(time.time() - t0, 1),
    }
    (p1 / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(clip_id, summary, p1)
    rec["stages"].append({"stage": "phase1", "ok": check["ok"], "elapsed_s": summary["total_seconds"]})
    rec["outputs"] = [str(p) for p in (out / "frame_index.csv", out / "mask_log.csv", out / "anonymized_video.mp4", p1)]
    save_run(rec, out)
    log(f"[{clip_id}] done in {summary['total_seconds']}s: {len(mlog)} regions {dict(by_type)}")
    return summary
