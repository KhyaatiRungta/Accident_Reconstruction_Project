"""Phase 3 runner: incident candidates for one clip (needs Phase 1 + Phase 2 outputs).

outputs/<clip_id>/
  collision_analysis.json      CollisionAnalysis (typed candidates, signals, selected frames, score, rank, status)
  selected_evidence/           masked keyframes of EVERY candidate for the VLM (frame_XXXXXX.jpg) + index.json
  phase3/signals.csv           every signal (also the ones that did not form a candidate)
  phase3/signal_timeline.jpg   signals over time, candidate windows shaded, reference label if one exists
  phase3/keyframe_strip.jpg    selected frames of the top candidate, participants outlined (masked frames)
  phase3/candidate_window.mp4  tracking video cut to the top candidate's window, participants highlighted
  phase3/camera_motion.json    moving cameras only: per-frame global similarity transform
  phase3/summary.json, phase3/report.html

Uses only automatic information (tracks + automatic link suggestions); reviewer-confirmed participant IDs and
reference labels are read for EVALUATION only (scripts/eval_phase3.py), never to make candidates.
"""
from __future__ import annotations

import html
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

from .candidates import (PROBE_DEFAULTS, break_signals, build_candidates, contact_signals, drop_frozen, evaluate_probe,
                         lying_hits,
                         frozen_spans, kinematics, plausible_links, probe_region, select_frames, settings,
                         track_signals, vanish_triggers)
from .config import DEFAULT_CONFIG, PipelineConfig, weights_path
from .phase1 import _img_b64, _label
from .phase2 import _even, _writer, colour
from .preprocessing import read_frame_index
from .run_record import save_run, start_run
from .schemas import (CandidateStatus, CollisionAnalysis, IncidentType, Signal, StaticObject)
from .tracking import read_tracks, write_csv
from .video_io import iter_frames, probe_video, read_frames_at


def read_votes(path: Path) -> dict[str, dict]:
    """Per track: class votes from phase2/track_summary.csv (confidence-weighted counts)."""
    import csv
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return {r["track_id"]: json.loads(r["class_votes"]) for r in csv.DictReader(f)}


# ------------------------------------------------------------------ frozen frames
def frame_diffs(video: Path, width: int = 160) -> list[float]:
    """Mean absolute grey difference between consecutive frames (first entry: 1e9)."""
    out, prev = [], None
    for _, _, fr in iter_frames(video):
        g = cv2.cvtColor(cv2.resize(fr, (width, max(1, int(fr.shape[0] * width / fr.shape[1])))), cv2.COLOR_BGR2GRAY)
        out.append(1e9 if prev is None else float(np.mean(cv2.absdiff(g, prev))))
        prev = g
    return out


def _fingerprint(video: Path) -> dict:
    st = Path(video).stat()
    return {"name": Path(video).name, "bytes": st.st_size, "mtime_ns": st.st_mtime_ns}


def cached(path: Path, video: Path, compute):
    """JSON cache tied to the source video (name, size, mtime): recomputed when the video changes or the file
    is in the old unkeyed format."""
    fp = _fingerprint(video)
    if path.exists():
        d = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(d, dict) and d.get("source") == fp:
            return d["data"]
    data = compute()
    path.write_text(json.dumps({"source": fp, "data": data}), encoding="utf-8")
    return data


def cached_frozen(video: Path, p3: Path, frame_ts: dict[int, float]) -> list[tuple[float, float]]:
    d = cached(p3 / "frame_diffs.json", video, lambda: [round(x, 3) for x in frame_diffs(video)])
    return frozen_spans(d[:len(frame_ts)], frame_ts)


# ------------------------------------------------------------------ camera motion (moving cameras)
def camera_motion(video: Path, width: int = 480) -> list[list[float]]:
    """Per frame f: 3x3 cumulative similarity C_f mapping frame-0 pixel coords to frame-f pixel coords."""
    orb = cv2.ORB_create(1000)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    prev, C, out = None, np.eye(3), []
    for fid, _, fr in iter_frames(video):
        sc = width / fr.shape[1]
        g = cv2.cvtColor(cv2.resize(fr, (width, int(fr.shape[0] * sc))), cv2.COLOR_BGR2GRAY)
        kp, d = orb.detectAndCompute(g, None)
        if prev is not None and d is not None and prev[1] is not None and len(kp) > 10:
            m = bf.match(prev[1], d)
            if len(m) >= 15:
                a = np.float32([prev[0][x.queryIdx].pt for x in m])
                b = np.float32([kp[x.trainIdx].pt for x in m])
                M, _ = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=3)
                if M is not None:
                    S = np.diag([sc, sc, 1.0])
                    step = np.linalg.inv(S) @ np.vstack([M, [0, 0, 1]]) @ S       # full-resolution pixels
                    C = step @ C
        out.append(C.round(6).tolist())
        prev = (kp, d)
    return out


def stabiliser(Cs: list[list[float]]):
    inv = [np.linalg.inv(np.array(c)) for c in Cs]
    scale = [float(np.sqrt(abs(np.linalg.det(np.array(c)[:2, :2])))) for c in Cs]

    def f(fid, x, y, h):
        p = inv[fid] @ np.array([x, y, 1.0])
        return p[0], p[1], h / max(scale[fid], 1e-6)
    return f


# ------------------------------------------------------------------ open-vocabulary objects (candidate window only)
@contextmanager
def _cwd(p: Path):
    old = os.getcwd()
    os.chdir(p)
    try:
        yield
    finally:
        os.chdir(old)


_OV = {}


def open_vocab_model(cfg: PipelineConfig):
    ov = cfg.incident.get("open_vocab", {})
    key = (ov.get("model"), tuple(ov.get("prompts", [])))
    if key not in _OV:
        from ultralytics import YOLOWorld
        wdir = weights_path(cfg, "")
        with _cwd(wdir):          # the CLIP text encoder is cached next to the weights, not in the repo
            m = YOLOWorld(str(weights_path(cfg, ov["model"])))
            m.set_classes(list(ov.get("prompts", [])))
        _OV[key] = m
    return _OV[key]


_DET = {}


def run_vanish_probes(video: Path, kin: dict, votes: dict, frame_ts: dict[int, float], frozen: list, cfg: PipelineConfig,
                      s: dict, frame_size: tuple[int, int], fps: float, log=print) -> tuple[list[Signal], list[dict]]:
    """Targeted low-threshold re-detection (crop around the spot, next ~1.5 s) where a person / rider track
    ended while touching a vehicle. Returns signals and a per-probe log (phase3/vanish_probes.json)."""
    pc = {**PROBE_DEFAULTS, **cfg.incident.get("vanish_probe", {})}
    if not pc.get("enabled", True):
        return [], []
    n = len(frame_ts)
    trig = vanish_triggers(kin, votes, s, frame_size, n, fps)[:int(pc["max_probes"])]
    if not trig:
        return [], []
    key = cfg.detection.model
    if key not in _DET:
        from ultralytics import YOLO
        _DET[key] = YOLO(str(weights_path(cfg, key)))
    model = _DET[key]
    at = {}
    for tid, k in kin.items():
        for f, b in zip(k["f"], k["box"]):
            at.setdefault(int(f), []).append((tid, b))
    in_frozen = lambda t: any(a <= t <= b for a, b in frozen)
    sigs, logs = [], []
    for tr in trig:
        x0, y0, x1, y1 = probe_region(tr, frame_size, pc)
        last = min(n - 1, tr["frame_id"] + int(round(pc["seconds"] * fps)))
        fids = [f for f in range(tr["frame_id"] + 1, last + 1, int(pc["frame_step"])) if not in_frozen(frame_ts[f])]
        frames = read_frames_at(video, fids)
        hits = []
        for f in fids:
            crop = frames[f][1][y0:y1, x0:x1]
            if crop.size == 0:
                continue
            r = model.predict(crop, conf=float(pc["conf"]), imgsz=int(pc["imgsz"]), classes=[0], verbose=False)[0]
            for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
                b = [b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0]
                tracked = False
                for oid, ob in at.get(f, []):
                    if oid == tr["track_id"]:
                        continue
                    ix = min(b[2], ob[2]) - max(b[0], ob[0])
                    iy = min(b[3], ob[3]) - max(b[1], ob[1])
                    if ix > 0 and iy > 0:
                        inter = ix * iy
                        u = (b[2] - b[0]) * (b[3] - b[1]) + (ob[2] - ob[0]) * (ob[3] - ob[1]) - inter
                        tracked |= inter / u > 0.3 and oid[0] == "P"   # someone already tracked
                if not tracked:
                    hits.append((f, frame_ts[f], b, c))
        best = {}
        for f, t, b, c in hits:                       # strongest untracked person per frame
            if f not in best or c > best[f][3]:
                best[f] = (f, t, b, c)
        hit_list = [(f, t, b) for f, t, b, _ in best.values()]
        new = evaluate_probe(tr, hit_list, len(fids), kin, s, frozen)
        sigs += new
        logs.append({**{k: tr[k] for k in ("track_id", "frame_id", "t", "vehicles", "box")}, "probed_frames": len(fids),
                     "hits": len(best), "signals": [x.name for x in new],
                     # verified lying boxes: the privacy fix follows THIS person (scripts/fix_privacy.py)
                     "lying_boxes": [[f, [round(v, 1) for v in b]] for f, _, b, _ in lying_hits(tr, hit_list, s)]})
        if new:
            log(f"[vanish probe] {tr['track_id']} ended f{tr['frame_id']} next to {tr['vehicles']}: {[x.name for x in new]}")
    return sigs, logs


def find_objects(video: Path, cand, records_by: dict, frame_ts: dict[int, float], cfg: PipelineConfig
                 ) -> tuple[list[StaticObject], list[Signal]]:
    """Static objects touching a candidate vehicle (3 frames of its window, original video). Guards, because
    YOLO-World is weak on small CCTV frames: confidence >= min_conf, the object covers <= max_area_frac of the
    frame, and it stands on about the same ground line as the vehicle (box bottoms within 0.5 vehicle heights)
    or overlaps it - a tree in the background is not 'touching'."""
    ov = cfg.incident["open_vocab"]
    conf, max_area = float(ov.get("min_conf", 0.3)), float(ov.get("max_area_frac", 0.25))
    model = open_vocab_model(cfg)
    names = list(cfg.incident["open_vocab"]["prompts"])
    ids = sorted(frame_ts)
    t0, t1 = cand.interval
    fids = sorted({min(ids, key=lambda f: abs(frame_ts[f] - t)) for t in (t0, (t0 + t1) / 2, t1)})
    frames = read_frames_at(video, fids)
    objs, sigs = [], []
    for fid in fids:
        img = frames[fid][1]
        H, W = img.shape[:2]
        res = model.predict(img, conf=conf, verbose=False, imgsz=640)[0]
        for b, c, k in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist()):
            if (b[2] - b[0]) * (b[3] - b[1]) > max_area * W * H:
                continue
            for p in cand.participants:
                if p.id[0] not in "VB":
                    continue
                vb = records_by.get((p.id, fid))
                if vb is None:
                    continue
                ix = min(b[2], vb[2]) - max(b[0], vb[0])
                iy = min(b[3], vb[3]) - max(b[1], vb[1])
                gap = max(-ix, -iy, 0.0)
                vh = vb[3] - vb[1]
                same_ground = abs(b[3] - vb[3]) <= 0.5 * vh or (ix > 0 and iy > 0)
                if gap <= 0.5 * vh and same_ground and not any(o.label == names[int(k)] for o in objs):
                    oid = f"O{len(objs) + 1}"
                    objs.append(StaticObject(id=oid, label=names[int(k)], bbox_xyxy=tuple(round(v, 1) for v in b)))
                    sigs.append(Signal(name="near_static_object", timestamp_seconds=round(frame_ts[fid], 3),
                                       track_ids=[p.id], value=round(float(c), 3), threshold=conf))
    return objs, sigs


# ------------------------------------------------------------------ rendering
def timeline_plot(signals: list[Signal], cands, clip_s: float, out: Path, label: dict | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = ["contact", "abrupt_deceleration", "direction_change", "aspect_change", "shape_change_across_break",
             "stays_down", "near_static_object"]
    fig, ax = plt.subplots(figsize=(11, 3.2), dpi=110)
    in_cand = {(s.name, s.timestamp_seconds, tuple(s.track_ids)) for c in cands for s in c.signals}
    for y, n in enumerate(names):
        xs = [s for s in signals if s.name == n]
        ax.scatter([s.timestamp_seconds for s in xs], [y] * len(xs), s=14, c="#bbb", zorder=2)
        hot = [s for s in xs if (s.name, s.timestamp_seconds, tuple(s.track_ids)) in in_cand]
        ax.scatter([s.timestamp_seconds for s in hot], [y] * len(hot), s=30, c="#d62728", zorder=3)
        for s in hot:
            ax.annotate("+".join(s.track_ids), (s.timestamp_seconds, y), fontsize=6, xytext=(2, 4),
                        textcoords="offset points")
    for c in cands:
        ax.axvspan(*c.interval, color="#1f77b4", alpha=0.15, zorder=1)
        ax.text(c.interval[0], len(names) - 0.4, f"#{c.rank} {c.incident_type.value} {c.score}", fontsize=7, color="#1f77b4")
    if label and label.get("interval"):
        a, b = label["interval"]
        ax.axvspan(a, b, ymin=0, ymax=0.06, color="#2ca02c", alpha=0.9)
        ax.text(a, -0.9, "reference label", fontsize=7, color="#2ca02c")
    ax.set_yticks(range(len(names)), names, fontsize=7)
    ax.set_xlim(0, clip_s)
    ax.set_ylim(-1.2, len(names))
    ax.set_xlabel("time (s)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def _draw_parts(img, boxes: dict, highlight: set[str]):
    for tid, b in boxes.items():
        x1, y1, x2, y2 = map(int, b)
        hot = tid in highlight
        cv2.rectangle(img, (x1, y1), (x2, y2), colour(tid) if hot else (160, 160, 160), 3 if hot else 1)
        if hot:
            cv2.putText(img, tid, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour(tid), 2)
    return img


def keyframe_strip(masked: Path, fids: list[int], boxes_at: dict, parts: set[str], frame_ts: dict, out_dir: Path,
                   strip: Path, tile_w: int = 360, cols: int = 4) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = read_frames_at(masked, fids)
    tiles = []
    for fid in fids:
        img = frames[fid][1]
        cv2.imwrite(str(out_dir / f"frame_{fid:06d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])  # clean masked frame
        im = _draw_parts(img.copy(), boxes_at.get(fid, {}), parts)
        im = cv2.resize(im, (tile_w, int(im.shape[0] * tile_w / im.shape[1])))
        tiles.append(_label(im, f"f{fid}  {frame_ts[fid]:.2f}s"))
    if not tiles:
        return
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(strip), np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]),
                [cv2.IMWRITE_JPEG_QUALITY, 85])


def window_clip(tracking_video: Path, cand, boxes_at: dict, frame_ts: dict, fps: float, out: Path,
                pre: float = 1.0, post: float = 1.0) -> None:
    lo, hi = cand.interval[0] - pre, cand.interval[1] + post
    parts = {p.id for p in cand.participants}
    sig_t = sorted(s.timestamp_seconds for s in cand.signals)
    wr = None
    for fid, _, img in iter_frames(tracking_video):
        t = frame_ts.get(fid)
        if t is None or not lo <= t <= hi:
            if t is not None and t > hi:
                break
            continue
        for tid, b in boxes_at.get(fid, {}).items():
            if tid in parts:
                x1, y1, x2, y2 = map(int, b)
                cv2.rectangle(img, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (0, 0, 255), 3)
        inside = cand.interval[0] <= t <= cand.interval[1]
        near = [s for s in cand.signals if abs(s.timestamp_seconds - t) < 0.5 / max(fps, 1) * 8]
        txt = f"{t:5.2f}s  candidate #{cand.rank} {cand.incident_type.value}" + ("  [WINDOW]" if inside else "")
        if near:
            txt += "  " + ", ".join(f"{s.name}:{'+'.join(s.track_ids)}" for s in near[:2])
        _label(img, txt, 0.5 if img.shape[1] < 900 else 0.8)
        if wr is None:
            h, w = img.shape[:2]
            wr = _writer(out, w + w % 2, h + h % 2, fps)
        wr.send(_even(img).tobytes())
    if wr is not None:
        wr.close()


def write_report(clip_id: str, s: dict, analysis: CollisionAnalysis, p3: Path) -> None:
    rows = "".join(
        f"<tr><td>#{c.rank}</td><td>{c.incident_type.value}</td><td>{c.interval[0]:.2f}-{c.interval[1]:.2f}s</td>"
        f"<td>{', '.join(f'{p.id} ({p.role.value})' for p in c.participants)}</td>"
        f"<td>{', '.join(sorted({sg.name for sg in c.signals}))}</td><td>{c.score}</td><td>{c.status.value}</td>"
        f"<td>{', '.join(f'{o.id} {o.label}' for o in c.objects) or '-'}</td></tr>" for c in analysis.candidates)
    img = lambda n: f"<img src='data:image/jpeg;base64,{_img_b64(p3 / n)}'>" if (p3 / n).exists() else "<p>none</p>"
    page = f"""<!doctype html><meta charset="utf-8"><title>Phase 3 {html.escape(clip_id)}</title>
<style>body{{font-family:system-ui,sans-serif;margin:24px;max-width:1500px}}table{{border-collapse:collapse}}
th,td{{border:1px solid #ccc;padding:4px 8px;font-size:13px}}img,video{{max-width:100%}}</style>
<h1>Phase 3: incident candidates, {html.escape(clip_id)}</h1>
<p>Rule-based, image-space signals (speeds in box-heights/s). A candidate is a window worth reviewing, <b>not</b> a
finding: no fault, speed, intent or injury is inferred. Overall status: <b>{analysis.status.value}</b>.
Run time {s['seconds']} s.</p>
<table><tr><th>rank</th><th>type</th><th>interval</th><th>participants</th><th>signals</th><th>score</th><th>status</th>
<th>objects</th></tr>{rows or '<tr><td colspan=8>no candidate</td></tr>'}</table>
<h2>Signal timeline</h2>{img('signal_timeline.jpg')}
<h2>Top candidate keyframes (masked)</h2>{img('keyframe_strip.jpg')}
<h2>Top candidate window</h2>{"<video controls src='candidate_window.mp4'></video>" if (p3 / 'candidate_window.mp4').exists() else '<p>none</p>'}"""
    (p3 / "report.html").write_text(page, encoding="utf-8")


# ------------------------------------------------------------------ candidate computation (no rendering)
def compute_candidates(video: str | Path, clip_id: str, cfg: PipelineConfig, out_root: str | Path, log=print,
                       moving_camera: bool = False) -> dict:
    """Everything that decides the candidates (signals, freeze guard, vanish probes, rules, object check,
    moving-camera cap) from Phase 1-2 outputs and the original video, without writing videos or images.
    Used by run_phase3 and by the regression tests."""
    video, out = Path(video), Path(out_root) / clip_id
    p3 = out / "phase3"
    p3.mkdir(parents=True, exist_ok=True)
    s = settings(cfg.incident)
    index = read_frame_index(out / "frame_index.csv")
    frame_ts = {r.frame_id: r.timestamp_seconds for r in index}
    clip_s = max(frame_ts.values())
    props = probe_video(out / "anonymized_video.mp4", scan_timestamps=False)
    fps = props.fps
    records = read_tracks(out / "tracks.json")
    links = plausible_links(json.loads((out / "phase2" / "link_suggestions.json").read_text(encoding="utf-8")),
                            float(s["candidate"].get("max_link_size_ratio", 3.0)))

    stab = None
    if moving_camera:
        stab = stabiliser(cached(p3 / "camera_motion.json", video, lambda: camera_motion(video)))

    kin = kinematics(records, fps, s["kinematics"], stab)
    votes = read_votes(out / "phase2" / "track_summary.csv")
    signals = (track_signals(kin, s, (props.width, props.height)) + break_signals(links, kin, s)
               + contact_signals(kin, s, (props.width, props.height), links, votes))
    frozen = cached_frozen(video, p3, frame_ts)
    if frozen:
        log(f"[{clip_id}] frozen footage (repeated frames) at {frozen}: signals there are ignored")
    signals = drop_frozen(signals, frozen, float(s["kinematics"]["window_seconds"]))
    probe_sigs, probe_log = run_vanish_probes(video, kin, votes, frame_ts, frozen, cfg, s, (props.width, props.height),
                                              fps, log=lambda m: log(f"[{clip_id}] {m}"))
    signals += probe_sigs
    signals.sort(key=lambda x: x.timestamp_seconds)
    cands = build_candidates(kin, signals, links, s, clip_s, (props.width, props.height), votes)

    boxes_at: dict[int, dict[str, tuple]] = {}
    for r in records:
        boxes_at.setdefault(r.frame_id, {})[r.track_id] = r.bbox_xyxy
    by_tf = {(r.track_id, r.frame_id): r.bbox_xyxy for r in records}
    ov = cfg.incident.get("open_vocab", {})
    if ov.get("enabled"):
        # every candidate with a vehicle / two-wheeler: static objects touching it are recorded as evidence.
        # Only a single-vehicle candidate changes type (to vehicle_object); with a second road user the type
        # stays and the objects are extra evidence for the Phase 4 type check.
        for c in cands:
            if not any(p.id[0] in "VB" for p in c.participants):
                continue
            objs, sigs = find_objects(video, c, by_tf, frame_ts, cfg)
            if not objs:
                continue
            c.objects, c.signals = objs, sorted(c.signals + sigs, key=lambda x: x.timestamp_seconds)
            if c.incident_type == IncidentType.single_vehicle:
                c.incident_type, c.status = IncidentType.vehicle_object, CandidateStatus.candidate
                c.score = round(c.score + 1.0, 3)
            log(f"[{clip_id}] static objects touching candidate #{c.rank}: {[o.label for o in objs]}")
    if moving_camera:   # camera-motion compensation is approximate: never more than 'uncertain'
        for c in cands:
            if c.status == CandidateStatus.candidate:
                c.status = CandidateStatus.uncertain

    return {"cands": cands, "signals": signals, "frozen": frozen, "probe_log": probe_log, "records": records,
            "frame_ts": frame_ts, "clip_s": clip_s, "fps": fps, "boxes_at": boxes_at, "settings": s}


# ------------------------------------------------------------------ runner
def run_phase3(video: str | Path, clip_id: str, cfg: PipelineConfig, out_root: str | Path, log=print,
               moving_camera: bool = False, label: dict | None = None) -> dict:
    video, out = Path(video), Path(out_root) / clip_id
    p3 = out / "phase3"
    p3.mkdir(parents=True, exist_ok=True)
    rec = start_run(out, clip_id, DEFAULT_CONFIG, "phase3")
    t_start = time.time()
    r = compute_candidates(video, clip_id, cfg, out_root, log, moving_camera)
    cands, signals, frozen, frame_ts, clip_s, fps, boxes_at = (r["cands"], r["signals"], r["frozen"], r["frame_ts"],
                                                               r["clip_s"], r["fps"], r["boxes_at"])
    (p3 / "vanish_probes.json").write_text(json.dumps(r["probe_log"], indent=1), encoding="utf-8")

    vlm = cfg.vlm
    for c in cands:
        c.selected_frames = select_frames(c, frame_ts, int(vlm.get("max_frames", 16)), 1.0, 1.0)
    analysis = CollisionAnalysis(clip_id=clip_id, candidates=cands,
                                 status=cands[0].status if cands else CandidateStatus.no_candidate)
    (out / "collision_analysis.json").write_text(analysis.model_dump_json(indent=1, by_alias=True), encoding="utf-8")
    write_csv([{"timestamp_seconds": x.timestamp_seconds, "name": x.name, "track_ids": " ".join(x.track_ids),
                "value": x.value, "threshold": x.threshold} for x in signals], p3 / "signals.csv")

    timeline_plot(signals, cands, clip_s, p3 / "signal_timeline.jpg", label)
    for f in ("keyframe_strip.jpg", "candidate_window.mp4"):
        (p3 / f).unlink(missing_ok=True)
    ev = out / "selected_evidence"
    ev.mkdir(exist_ok=True)
    for old in list(ev.glob("frame_*.jpg")) + list(p3.glob("keyframe_strip_rank*.jpg")):
        old.unlink()
    # evidence frames for EVERY candidate (a true event may not be ranked first), indexed per rank
    for c in cands:
        keyframe_strip(out / "anonymized_video.mp4", c.selected_frames, boxes_at, {p.id for p in c.participants},
                       frame_ts, ev, p3 / ("keyframe_strip.jpg" if c.rank == 1 else f"keyframe_strip_rank{c.rank}.jpg"))
    (ev / "index.json").write_text(json.dumps({"clip_id": clip_id, "candidates": [
        {"rank": c.rank, "incident_type": c.incident_type.value, "interval": list(c.interval),
         "frames": [f"frame_{f:06d}.jpg" for f in c.selected_frames]} for c in cands]}, indent=1), encoding="utf-8")
    if cands:
        window_clip(out / "tracking_video.mp4", cands[0], boxes_at, frame_ts, fps, p3 / "candidate_window.mp4")

    summ = {"clip_id": clip_id, "moving_camera": moving_camera, "frozen_spans_s": frozen, "signals": len(signals),
            "signals_by_name": {n: sum(1 for x in signals if x.name == n) for n in sorted({x.name for x in signals})},
            "candidates": len(cands), "status": analysis.status.value,
            "top": ({"type": cands[0].incident_type.value, "interval": list(cands[0].interval), "score": cands[0].score,
                     "participants": [p.id for p in cands[0].participants]} if cands else None),
            "seconds": round(time.time() - t_start, 1)}
    (p3 / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    write_report(clip_id, summ, analysis, p3)
    rec["outputs"] = {"collision_analysis": "collision_analysis.json", "phase3": "phase3/"}
    save_run(rec, out)
    log(f"[{clip_id}] phase3: {len(signals)} signals, {len(cands)} candidates, status {analysis.status.value}, "
        f"{summ['seconds']} s")
    return summ
