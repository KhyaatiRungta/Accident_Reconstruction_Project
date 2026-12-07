"""Stage 6: type-aware, rule-based incident candidates from tracks (PROJECT_CONTEXT 6.6, 7.2).

Everything is in IMAGE space, normalised by box height (speeds in box-heights per second), never metres or
km/h. Contact / overlap alone is never enough: a candidate needs several INDEPENDENT kinds of evidence about
the same road user. Thresholds: configs/config.yaml -> incident (tuned on the development clips only).

Signals (all written to phase3/signals.csv)
  abrupt_deceleration   median speed after <= decel_ratio x median speed before (0.5 s windows)
  direction_change      heading before vs after >= direction_change_deg, both moving
  aspect_change         box w/h before vs after; person / rider: only widening (falling, lying) counts
  shape_change_across_break  the track breaks and an automatic link suggestion continues it as another class
                        or size (person -> 'car' lying on the road, truck tipping)
  contact               a vehicle and another road user start to touch while CLOSING in on each other, at a
                        similar depth (box bottoms = ground points), neither just born inside the other
Guards: boxes at the frame border (truncated), tiny people, occlusion by another vehicle, and frozen footage
(repeated frames) do not produce evidence.
Candidates: build_candidates() (pivot per road user). I/O, rendering, open-vocabulary objects: phase3.py.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .schemas import CandidateStatus, IncidentCandidate, IncidentType, Participant, ParticipantRole, Signal, TrackRecord

DEFAULTS = {   # used when configs/config.yaml (incident:) leaves a key out
    "kinematics": {"smooth_frames": 5, "speed_span_seconds": 0.2, "window_seconds": 0.5,
                   "min_moving_speed_hps": 0.6, "stop_speed_hps": 0.3, "post_start_seconds": 0.4,
                   "post_end_seconds": 2.0, "post_min_seconds": 0.6, "min_track_frames": 5, "min_box_height_px": 12,
                   "edge_margin_px": 3, "edge_margin_frac": 0.015, "min_person_height_frac": 0.06,
                   "min_closing_speed_hps": 0.3, "closing_lookback_seconds": 0.3},
    "candidate": {"pad_seconds": 0.3, "max_window_seconds": 2.5, "max_candidates": 3, "max_link_score": 1.5},
}
STATE_SIGNALS = ("abrupt_deceleration", "direction_change", "aspect_change", "shape_change_across_break",
                 "redetected_lying")


def settings(incident_cfg: dict) -> dict:
    """Config incident section merged over DEFAULTS (one level deep) + per-type rules."""
    s = {k: {**v, **incident_cfg.get(k, {})} for k, v in DEFAULTS.items()}
    s["rules"] = incident_cfg.get("rules", {})
    s["vanish_probe"] = {**PROBE_DEFAULTS, **incident_cfg.get("vanish_probe", {})}
    return s


def edge_margin(kc: dict, frame_size: tuple[int, int]) -> float:
    """Boxes this close to the border are truncated (entering / leaving): their shape is not evidence."""
    return max(float(kc["edge_margin_px"]), float(kc.get("edge_margin_frac", 0.015)) * min(frame_size))


VRU_CLASSES = ("person", "bicycle", "motorcycle")


def vru_share(votes: dict[str, float]) -> float:
    """Share of a track's class votes that are person / bicycle / motorcycle."""
    tot = sum(votes.values())
    return sum(v for c, v in votes.items() if c in VRU_CLASSES) / tot if tot else 0.0


def is_vru(tid: str, votes: dict[str, dict] | None = None, min_share: float = 0.3) -> bool:
    """P / B tracks, and 'vehicle' tracks with a large person / two-wheeler vote share: a rider or bike lying on
    the road (or merged with its rider) is often detected as 'car' for most frames (e.g. 000351 V58: 7/21)."""
    return tid[0] in "PB" or (votes is not None and vru_share(votes.get(tid, {})) >= min_share)


def kind(tid: str, votes: dict[str, dict] | None = None) -> str:
    if tid[0] == "V" and is_vru(tid, votes):
        return "two_wheeler"
    return {"V": "vehicle", "P": "person", "B": "two_wheeler"}[tid[0]]


def role(tid: str, cls: str, votes: dict[str, dict] | None = None) -> ParticipantRole:
    if tid[0] == "P":
        return ParticipantRole.pedestrian
    if tid[0] == "B":
        return ParticipantRole.cyclist if cls == "bicycle" else ParticipantRole.motorcyclist
    if votes is not None and is_vru(tid, votes):
        v = votes.get(tid, {})
        top = max(VRU_CLASSES, key=lambda c: v.get(c, 0))
        return {"person": ParticipantRole.pedestrian, "bicycle": ParticipantRole.cyclist}.get(top, ParticipantRole.motorcyclist)
    return ParticipantRole.vehicle


# ------------------------------------------------------------------ kinematics
def kinematics(records: list[TrackRecord], fps: float, kc: dict, stabilise=None) -> dict[str, dict]:
    """Per track arrays: f, t, cx, cy (smoothed centre), h (rolling-median box height), asp (w/h), speed (box
    heights/s), vx, vy, edge (box touches the frame edge). `stabilise(frame_id, x, y, h) -> (x, y, h)` maps
    points into a camera-motion-compensated frame (moving cameras); None for fixed cameras."""
    by = defaultdict(list)
    for r in records:
        by[r.track_id].append(r)
    out = {}
    half = int(kc["smooth_frames"]) // 2
    k = max(1, round(float(kc["speed_span_seconds"]) * fps / 2))
    for tid, rs in by.items():
        if len(rs) < int(kc["min_track_frames"]):
            continue
        rs.sort(key=lambda r: r.frame_id)
        b = np.array([r.bbox_xyxy for r in rs], float)
        f = np.array([r.frame_id for r in rs])
        t = np.array([r.timestamp_seconds for r in rs])
        cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
        h, w = b[:, 3] - b[:, 1], b[:, 2] - b[:, 0]
        if stabilise is not None:
            m = np.array([stabilise(fi, x, y, hh) for fi, x, y, hh in zip(f, cx, cy, h)])
            cx, cy, hs = m[:, 0], m[:, 1], m[:, 2]
        else:
            hs = h
        sm = lambda a: np.array([a[max(i - half, 0):i + half + 1].mean() for i in range(len(a))])
        cxs, cys = sm(cx), sm(cy)
        href = np.array([np.median(hs[max(i - 4, 0):i + 5]) for i in range(len(hs))])
        n = len(rs)
        vx, vy = np.zeros(n), np.zeros(n)
        for i in range(n):
            a, c = max(i - k, 0), min(i + k, n - 1)
            dt = t[c] - t[a]
            if dt > 0:
                vx[i], vy[i] = (cxs[c] - cxs[a]) / dt, (cys[c] - cys[a]) / dt
        speed = np.hypot(vx, vy) / np.maximum(href, 1.0)
        out[tid] = {"f": f, "t": t, "cx": cxs, "cy": cys, "h": href, "h_raw": h, "asp": w / np.maximum(h, 1.0),
                    "vx": vx, "vy": vy, "speed": speed, "box": b, "cls": rs[0].cls}
    return out


def _windows(t, i, W):
    pre = (t >= t[i] - W) & (t < t[i])
    post = (t > t[i]) & (t <= t[i] + W)
    return pre, post


def _nms(hits: list[tuple[float, int, float]], W: float, smaller_is_stronger: bool) -> list[tuple[float, int, float]]:
    """hits: (t, i, value). Keep the strongest hit per W-second neighbourhood."""
    hits = sorted(hits, key=lambda h: h[2] if smaller_is_stronger else -h[2])
    kept = []
    for h in hits:
        if all(abs(h[0] - k[0]) > W for k in kept):
            kept.append(h)
    return sorted(kept)


def frozen_spans(diffs: list[float], frame_ts: dict[int, float], thr: float = 0.1, min_frames: int = 10) -> list[tuple[float, float]]:
    """Long runs (>= min_frames) of identical consecutive frames: a freeze-frame inserted in the footage
    (short runs of 2-3 repeats are normal for low-frame-rate sources padded to 25/30 fps). diffs[i] = mean
    absolute grey difference between frame i-1 and i (diffs[0] = inf)."""
    spans, start = [], None
    for i, d in enumerate(list(diffs) + [float("inf")]):
        if d < thr and start is None:
            start = i - 1
        elif d >= thr and start is not None:
            if i - start >= min_frames:
                spans.append((frame_ts[start], frame_ts[i - 1]))
            start = None
    return spans


def drop_frozen(signals: list[Signal], spans: list[tuple[float, float]], margin: float) -> list[Signal]:
    """Motion/shape signals measured across a freeze are artefacts (everything 'stops')."""
    return [s for s in signals if not any(a - margin <= s.timestamp_seconds <= b + margin for a, b in spans)]


def track_signals(kin: dict[str, dict], s: dict, frame_size: tuple[int, int]) -> list[Signal]:
    kc, rules = s["kinematics"], s["rules"]
    W, vmin = float(kc["window_seconds"]), float(kc["min_moving_speed_hps"])
    decel = float(rules.get("vehicle_vehicle", {}).get("decel_ratio", 0.5))
    turn = float(rules.get("vehicle_vehicle", {}).get("direction_change_deg", 30))
    asp_vru = float(rules.get("vehicle_vru", {}).get("aspect_flip_ratio", 1.3))
    asp_veh = float(rules.get("single_vehicle", {}).get("aspect_change_ratio", 1.4))
    Wd, Hd = frame_size
    m = edge_margin(kc, frame_size)
    out = []
    for tid, k in kin.items():
        t, sp, asp, b = k["t"], k["speed"], k["asp"], k["box"]
        edge = (b[:, 0] <= m) | (b[:, 1] <= m) | (b[:, 2] >= Wd - m) | (b[:, 3] >= Hd - m)
        small = k["h_raw"] < float(kc["min_box_height_px"])
        dec, dirc, aspc = [], [], []
        for i in range(len(t)):
            pre, post = _windows(t, i, W)
            if pre.sum() < 3 or post.sum() < 3 or small[pre | post].mean() > 0.5:
                continue
            p0, p1 = float(np.median(sp[pre])), float(np.median(sp[post]))
            if p0 >= vmin and p1 <= decel * p0:
                dec.append((t[i], i, p1 / p0))
            if p0 >= vmin and p1 >= vmin:
                a0 = np.arctan2(np.mean(k["vy"][pre]), np.mean(k["vx"][pre]))
                a1 = np.arctan2(np.mean(k["vy"][post]), np.mean(k["vx"][post]))
                d = float(np.degrees(abs((a1 - a0 + np.pi) % (2 * np.pi) - np.pi)))
                if d >= turn:
                    dirc.append((t[i], i, d))
            if not edge[pre | post].any():
                r0, r1 = float(np.median(asp[pre])), float(np.median(asp[post]))
                r = r1 / max(r0, 1e-6)                          # > 1: box got wider (falling, lying)
                if tid[0] == "V" and max(r, 1 / max(r, 1e-6)) >= asp_veh:
                    aspc.append((t[i], i, r))                   # vehicle: either way (rollover, tipping)
                elif tid[0] != "V" and r >= asp_vru:
                    aspc.append((t[i], i, r))                   # person / rider: only widening counts
        for name, hits, small_strong, thr in (("abrupt_deceleration", dec, True, decel),
                                               ("direction_change", dirc, False, turn),
                                               ("aspect_change", aspc, False, asp_veh if tid[0] == "V" else asp_vru)):
            if name == "aspect_change":
                hits = [(a, b, max(v, 1 / v)) for a, b, v in hits]
            for ti, i, v in _nms(hits, W, small_strong):
                out.append(Signal(name=name, timestamp_seconds=round(float(ti), 3), track_ids=[tid],
                                  value=round(float(v), 3), threshold=thr))
    return out


def plausible_links(links: list[dict], max_size_ratio: float = 3.0) -> list[dict]:
    """Drop continuations whose box size jumps more than max_size_ratio: a road user can fall or tip over,
    but a truck does not become a car 7x smaller. (Phase 2 scores link distance relative to the LARGER box,
    so a small far-away object next to a big vehicle can otherwise look like its continuation.)"""
    return [l for l in links if l["size_ratio"] <= max_size_ratio]


def mutual_best_links(links: list[dict], max_score: float) -> list[dict]:
    """Links that are the best continuation of their source AND the best predecessor of their target. A
    target claimed by several ending tracks (e.g. a tipping truck re-detected while other cars also vanish
    nearby) is only joined to its best claimant; one-sided 'best' links were a source of false evidence."""
    ok = [l for l in links if l["score"] <= max_score]
    bn, bp = {}, {}
    for l in sorted(ok, key=lambda l: l["score"]):
        bn.setdefault(l["from"], l)
        bp.setdefault(l["to"], l)
    return [l for l in ok if bn[l["from"]] is l and bp[l["to"]] is l]


def break_signals(links: list[dict], kin: dict[str, dict], s: dict) -> list[Signal]:
    """A track that breaks and continues as another class or a much different size (automatic suggestions).
    One ending track may legitimately continue as two (rider and motorcycle separate in a fall)."""
    out = []
    best = {}
    for l in links:
        if l["score"] > float(s["candidate"]["max_link_score"]) or l["from"] not in kin or l["to"] not in kin:
            continue
        if not (l["class_change"] or l["size_ratio"] >= 1.4):
            continue
        if l["from"] not in best or l["score"] < best[l["from"]]["score"]:
            best[l["from"]] = l
    for l in best.values():
        out.append(Signal(name="shape_change_across_break", timestamp_seconds=round(float(l["from_end_s"]), 3),
                          track_ids=[l["from"], l["to"]], value=l["size_ratio"], threshold=1.4))
    return out


def contact_signals(kin: dict[str, dict], s: dict, frame_size: tuple[int, int] = (10 ** 6, 10 ** 6),
                    links: list[dict] | None = None, votes: dict[str, dict] | None = None) -> list[Signal]:
    """Start of an overlap / touching episode between a vehicle and another road user."""
    kc, rules = s["kinematics"], s["rules"]
    vmin = float(kc["min_moving_speed_hps"])
    min_iou = float(rules.get("vehicle_vehicle", {}).get("min_iou", 0.05))
    prox = float(rules.get("vehicle_vru", {}).get("proximity_box_heights", 0.5))
    min_closing = float(kc.get("min_closing_speed_hps", 0.3))
    look = float(kc.get("closing_lookback_seconds", 0.3))
    depth_vv = float(rules.get("vehicle_vehicle", {}).get("max_ground_offset_box_heights", 0.35))
    depth_vru = float(rules.get("vehicle_vru", {}).get("max_behind_box_heights", 0.25))
    front_vru = float(rules.get("vehicle_vru", {}).get("max_in_front_person_heights", 0.5))
    at = defaultdict(dict)                     # frame -> tid -> index
    for tid, k in kin.items():
        for i, f in enumerate(k["f"]):
            at[int(f)][tid] = i
    W_, H_, m = frame_size[0], frame_size[1], float(kc["edge_margin_px"]) + 2
    # a track that continues another (best automatic link, e.g. an ID switch) inherits that track's birth
    prev = {}
    for l in sorted(links or [], key=lambda l: l["score"]):
        if l["score"] <= float(s["candidate"]["max_link_score"]) and not l["class_change"]:
            prev.setdefault(l["to"], l)
    min_share = float(rules.get("vehicle_vru", {}).get("min_vru_vote_share", 0.3))
    veh = {tid: not is_vru(tid, votes, min_share) for tid in kin}   # a real vehicle (not a rider seen as 'car')
    dts = [float(np.median(np.diff(k["t"]))) for k in kin.values() if len(k["t"]) > 1]
    fps = 1.0 / float(np.median(dts)) if dts else 25.0
    min_age_frames = float(rules.get("vehicle_vehicle", {}).get("min_partner_age_seconds", 0.5)) * fps
    yo = rules.get("vehicle_vehicle", {}).get("young_partner_max_overlap")      # None = off (earlier behaviour)
    young_max_overlap = None if yo is None else float(yo)
    young_min_life = float(rules.get("vehicle_vehicle", {}).get("young_partner_min_life_seconds", 1.0))
    born, born_at_edge = {}, {}
    for tid, k in kin.items():
        f0, b0, cur, seen = int(k["f"][0]), k["box"][0], tid, {tid}
        while cur in prev and prev[cur]["from"] not in seen:
            l = prev[cur]
            cur = l["from"]
            seen.add(cur)
            f0 = min(f0, int(l["from_frame"]) - 2)
        born[tid] = f0
        born_at_edge[tid] = bool(b0[0] <= m or b0[1] <= m or b0[2] >= W_ - m or b0[3] >= H_ - m) or cur != tid
    # two-wheelers can collide with each other (two motorcycles): judged with the vehicle-vehicle geometry
    # (recall work, Phase 7: before, a pair without a car/bus/truck was never checked)
    tw = {tid: tid[0] != "P" and is_vru(tid, votes, min_share) for tid in kin}
    tw_pairs = bool(rules.get("vehicle_vru", {}).get("two_wheeler_pairs", False))
    state = {}                                 # (a, b) -> in contact at the previous frame
    out = []
    for f in sorted(at):
        here = at[f]
        ids = sorted(here)
        now = set()
        for x in range(len(ids)):
            for y in range(x + 1, len(ids)):
                a, b = ids[x], ids[y]
                pair_vv = (veh[a] and veh[b]) or (tw_pairs and tw[a] and tw[b])
                if not (veh[a] or veh[b] or pair_vv):
                    continue
                ka, kb = kin[a], kin[b]
                ia, ib = here[a], here[b]
                ba, bb = ka["box"][ia], kb["box"][ib]
                ix = min(ba[2], bb[2]) - max(ba[0], bb[0])
                iy = min(ba[3], bb[3]) - max(ba[1], bb[1])
                inter = max(ix, 0) * max(iy, 0)
                union = (ba[2] - ba[0]) * (ba[3] - ba[1]) + (bb[2] - bb[0]) * (bb[3] - bb[1]) - inter
                iou = inter / union if union > 0 else 0.0
                # depth check on the ground points (box bottoms): boxes that overlap in the image but stand
                # at clearly different distances from the camera are occlusion, not contact
                ha, hb = ba[3] - ba[1], bb[3] - bb[1]
                if pair_vv:
                    if abs(ba[3] - bb[3]) > depth_vv * max(ha, hb):
                        continue
                    small = min((ba[2] - ba[0]) * ha, (bb[2] - bb[0]) * hb)
                    if inter >= 0.7 * max(small, 1.0):
                        continue                 # one box mostly inside the other: duplicate detection of one vehicle
                    touching = iou >= min_iou
                else:
                    v, u = (ba, bb) if veh[a] else (bb, ba)
                    if u[3] < v[3] - depth_vru * (v[3] - v[1]) or u[3] > v[3] + front_vru * (u[3] - u[1]):
                        continue
                    gap = max(-ix, -iy, 0.0)               # 0 when boxes overlap
                    hv = min(ba[3] - ba[1], bb[3] - bb[1])
                    touching = gap <= prox * hv
                if not touching:
                    continue
                now.add((a, b))
                if state.get((a, b)):
                    continue
                # a young track that is a real road user detected late (not a fragment): born mostly OUTSIDE the
                # other box and still tracked >= young_min_life later (fragments of one vehicle die quickly)
                def late_detected(q, other):
                    if young_max_overlap is None:
                        return False
                    kq, ko = kin[q], kin[other]
                    if (kq["t"][-1] - kq["t"][0]) < young_min_life:
                        return False
                    j = int(np.searchsorted(ko["f"], kq["f"][0]))
                    if j >= len(ko["f"]) or abs(int(ko["f"][j]) - int(kq["f"][0])) > 2:
                        return True                       # the other was not there at birth: not its fragment
                    qb, ob = kq["box"][0], ko["box"][j]
                    ov = max(0.0, min(qb[2], ob[2]) - max(qb[0], ob[0])) * max(0.0, min(qb[3], ob[3]) - max(qb[1], ob[1]))
                    return ov <= young_max_overlap * max((qb[2] - qb[0]) * (qb[3] - qb[1]), 1.0)
                # episode starts here: reject fresh detections inside the other box and static pairs
                if any(f - born[q] < 3 and not born_at_edge[q] and not late_detected(q, b if q == a else a)
                       for q in (a, b)):
                    continue
                # vehicle-vehicle: both must be established road users (seen >= min_age before, or entering at
                # the border); a box appearing next to a vehicle just before 'contact' is a fragment of it
                if pair_vv and any(f - born[q] < min_age_frames and not born_at_edge[q]
                                   and not late_detected(q, b if q == a else a) for q in (a, b)):
                    continue
                if max(ka["speed"][ia], kb["speed"][ib]) < vmin:
                    continue
                # the two must be closing in on each other (not two cars following in the same lane)
                t_now = ka["t"][ia]
                ja = int(np.searchsorted(ka["t"], t_now - look))
                jb = int(np.searchsorted(kb["t"], t_now - look))
                hm = (ka["h"][ia] + kb["h"][ib]) / 2
                dx, dy = ka["cx"][ia] - kb["cx"][ib], ka["cy"][ia] - kb["cy"][ib]
                d_now = np.hypot(dx, dy) / hm
                if ja < ia and jb < ib and abs(ka["t"][ja] - kb["t"][jb]) <= 0.1:
                    d_pre = np.hypot(ka["cx"][ja] - kb["cx"][jb], ka["cy"][ja] - kb["cy"][jb]) / hm
                    closing = (d_pre - d_now) / max(t_now - ka["t"][ja], 1e-6)
                else:   # no shared history (a track just continued another): relative velocity along the line
                    rvx, rvy = ka["vx"][ia] - kb["vx"][ib], ka["vy"][ia] - kb["vy"][ib]
                    closing = -(dx * rvx + dy * rvy) / max(np.hypot(dx, dy), 1e-6) / hm
                if closing < min_closing:
                    continue
                out.append(Signal(name="contact", timestamp_seconds=round(float(t_now), 3), track_ids=[a, b],
                                  value=round(float(closing), 3), threshold=min_closing))
        state = {p: True for p in now}
    return out


# ------------------------------------------------------------------ candidates
def _evidence_names(ev: dict) -> list[str]:
    return [k for k in ("contact", "motion_change", "shape_change", "stays_down", "partner_reaction") if ev.get(k)]


def _stays_down(kin: dict[str, dict], group: set[str], t: float, s: dict, frame_size: tuple[int, int]) -> bool:
    """The road user MOVED before t and afterwards (itself or its linked continuation) is nearly stationary,
    inside the view, for a while: stopped / lying on the road, not continuing with traffic or leaving."""
    kc = s["kinematics"]
    a, b = t + float(kc.get("post_start_seconds", 0.4)), t + float(kc.get("post_end_seconds", 2.0))
    stop, vmin = float(kc.get("stop_speed_hps", 0.3)), float(kc["min_moving_speed_hps"])
    m = edge_margin(kc, frame_size)
    W, H = frame_size
    sp, tt, before = [], [], []
    for g in group:
        k = kin.get(g)
        if k is None:
            continue
        before += list(k["speed"][(k["t"] >= t - 1.0) & (k["t"] < t - 0.1)])
        sel = (k["t"] >= a) & (k["t"] <= b)
        box = k["box"][sel]
        if len(box) and ((box[:, 0] <= m) | (box[:, 2] >= W - m) | (box[:, 3] >= H - m)).mean() > 0.5:
            continue
        sp += list(k["speed"][sel])
        tt += list(k["t"][sel])
    if not before or float(np.median(before)) < vmin:
        return False
    if not tt or max(tt) - min(tt) < float(kc.get("post_min_seconds", 0.6)):
        return False
    return float(np.median(sp)) <= stop


def _chain(x: str, links: list[dict], max_score: float, mutual_only: bool = False) -> set[str]:
    """x + its best automatic continuation (2 steps forward) + its best predecessor (1 step back).
    mutual_only: use only links that are best for both ends (unambiguous identity)."""
    best_next, best_prev = {}, {}
    pool = mutual_best_links(links, max_score) if mutual_only else sorted(links, key=lambda l: l["score"])
    for l in pool:
        if l["score"] > max_score:
            continue
        if l["from"][0] != l["to"][0] and l["size_ratio"] < 1.3:
            continue          # person <-> vehicle re-detection at the same size: occlusion, not one road user
        best_next.setdefault(l["from"], l["to"])
        best_prev.setdefault(l["to"], l["from"])
    g, cur = {x}, x
    for _ in range(2):
        cur = best_next.get(cur)
        if cur is None or cur in g:
            break
        g.add(cur)
    if x in best_prev:
        g.add(best_prev[x])
    return g


def build_candidates(kin: dict[str, dict], signals: list[Signal], links: list[dict], s: dict,
                     clip_seconds: float, frame_size: tuple[int, int] = (10 ** 6, 10 ** 6),
                     votes: dict[str, dict] | None = None) -> list[IncidentCandidate]:
    """Pivot on each road user's state changes and count INDEPENDENT kinds of evidence about THAT road user
    (itself + its best automatic continuation), each kind once:
      contact          a moving vehicle closes in on it and touches it      (t-0.7 .. t+0.3 s)
      motion_change    abrupt deceleration or direction change               (t-0.5 .. t+0.5 s)
      shape_change     aspect change (person/rider: widening only), or re-detected as another class / size
                                                                             (t-0.5 .. t+1.0 s)
      stays_down       moved before, nearly stationary inside the view after (t+0.4 .. t+2.0 s)
      partner_reaction the contacting road user itself changes motion / shape
    vehicle_vru  : pivot is the person / rider; contact + >= 2 of its own {motion, shape, stays_down}
    vehicle_vehicle: pivot vehicle; contact + own change + partner_reaction (both vehicles are affected)
    single_vehicle : no contact; >= 3 kinds on one vehicle / two-wheeler; status 'uncertain'."""
    cc, rules = s["candidate"], s["rules"]
    mls = float(cc["max_link_score"])
    at = defaultdict(list)                     # frame -> [(tid, box)] for the occlusion test
    for tid, k in kin.items():
        for f, b in zip(k["f"], k["box"]):
            at[int(f)].append((tid, b))

    def occluded(sg: Signal, group: set[str]) -> bool:
        """Shape signal while another VEHICLE (not this road user) overlaps the box: likely occlusion."""
        tid = sg.track_ids[0]
        k = kin.get(tid)
        if k is None:
            return False
        i = int(np.argmin(abs(k["t"] - sg.timestamp_seconds)))
        f, b = int(k["f"][i]), k["box"][i]
        area = max((b[2] - b[0]) * (b[3] - b[1]), 1.0)
        for f2 in range(f - 3, f + 4):
            for oid, o in at.get(f2, []):
                if oid in group or oid[0] != "V":
                    continue
                ix = min(b[2], o[2]) - max(b[0], o[0])
                iy = min(b[3], o[3]) - max(b[1], o[1])
                if ix > 0 and iy > 0 and ix * iy / area >= 0.15:
                    return True
        return False

    # companions: person / two-wheeler tracks that overlap the same road user (rider and motorcycle detected
    # as separate boxes) for >= 3 frames at IoU >= 0.3, or where one track ENDS inside the other (handover),
    # count as ONE road user
    min_share = float(rules.get("vehicle_vru", {}).get("min_vru_vote_share", 0.3))
    vrus = [tid for tid in kin if is_vru(tid, votes, min_share)]
    comp = defaultdict(set)
    for i, a in enumerate(vrus):
        fa = {int(f): b for f, b in zip(kin[a]["f"], kin[a]["box"])}
        for b in vrus[i + 1:]:
            n, handover = 0, False
            ends = {int(kin[a]["f"][-1]), int(kin[b]["f"][-1])}
            for f, bb in zip(kin[b]["f"], kin[b]["box"]):
                ba = fa.get(int(f))
                if ba is None:
                    continue
                ix = min(ba[2], bb[2]) - max(ba[0], bb[0])
                iy = min(ba[3], bb[3]) - max(ba[1], bb[1])
                if ix > 0 and iy > 0:
                    inter = ix * iy
                    u = (ba[2] - ba[0]) * (ba[3] - ba[1]) + (bb[2] - bb[0]) * (bb[3] - bb[1]) - inter
                    n += inter / u >= 0.3
                    handover |= int(f) in ends and inter / u >= 0.3     # one ends inside the other
            if n >= 3 or handover:
                comp[a].add(b)
                comp[b].add(a)
    mutual = {(l["from"], l["to"]) for l in mutual_best_links(links, mls)}
    state = [sg for sg in signals if sg.name in STATE_SIGNALS]
    contacts = [sg for sg in signals if sg.name == "contact"]
    raw = []
    for piv in state:
        x, t = piv.track_ids[0], piv.timestamp_seconds
        if x not in kin:
            continue
        group = _chain(x, links, mls) | comp.get(x, set())
        near = lambda sg, lo, hi, grp=group: lo <= sg.timestamp_seconds - t <= hi and bool(set(sg.track_ids) & grp)
        vru_pivot = is_vru(x, votes, float(rules.get("vehicle_vru", {}).get("min_vru_vote_share", 0.3)))
        vr = rules.get("vehicle_vru", {})
        # people turn freely and get re-detected behind cars: for a person / rider only an abrupt stop counts
        # as motion evidence, and a break only if the re-detected box is clearly another size (lying down)
        motion_names = tuple(vr.get("motion_signals", ["abrupt_deceleration"])) if vru_pivot else (
            "abrupt_deceleration", "direction_change")
        brk = float(vr.get("min_break_size_ratio", 1.3)) if vru_pivot else 0.0
        ev = {"motion_change": [sg for sg in state if sg.name in motion_names and near(sg, -0.5, 0.5)],
              "shape_change": [sg for sg in state if near(sg, -0.5, 1.0) and (sg.name in ("aspect_change", "redetected_lying") or (
                  sg.name == "shape_change_across_break" and (sg.value or 0) >= brk - 1e-9))],
              "contact": [sg for sg in contacts if near(sg, -0.7, 0.3)]}
        if vru_pivot:   # a person / rider incident needs a real vehicle on the other side (not its own bike box)
            # ... or, for a two-wheeler, another two-wheeler (not its own rider: companions are in `group`)
            other = ("vehicle", "two_wheeler") if (x[0] != "P" and vr.get("two_wheeler_pairs", False)) else ("vehicle",)
            ev["contact"] = [sg for sg in ev["contact"]
                             if any(kind(i, votes) in other for i in set(sg.track_ids) - group)]
        partners = {i for sg in ev["contact"] for i in sg.track_ids} - group
        pgroup = set().union(*[_chain(p, links, mls, mutual_only=True) for p in partners]) - group if partners else set()
        # the other road user's reaction must be unambiguously ITS OWN: a break link counts only if the partner
        # is the best predecessor of the re-detected track (else the new track is more likely someone else, e.g.
        # the pivot itself re-detected after tipping over)
        ev["partner_reaction"] = [sg for sg in state if -0.5 <= sg.timestamp_seconds - t <= 1.0 and set(sg.track_ids) & pgroup
                                  and not set(sg.track_ids) & group
                                  and (sg.name != "shape_change_across_break" or tuple(sg.track_ids) in mutual)]
        ev["stays_down"] = _stays_down(kin, group, t, s, frame_size) or any(
            sg.name == "remains_down" and set(sg.track_ids) & group and -0.2 <= sg.timestamp_seconds - t <= 1.5
            for sg in signals)
        own = sum(bool(ev[k]) for k in ("motion_change", "shape_change", "stays_down"))
        names = _evidence_names(ev)
        score = own + bool(ev["contact"]) + (0.5 if ev["partner_reaction"] else 0.0)
        if vru_pivot and float(np.median(kin[x]["h_raw"])) < float(s["kinematics"].get("min_person_height_frac", 0.06)) * frame_size[1]:
            continue                            # too small for posture evidence (detection jitter dominates)
        if ev["contact"]:
            if vru_pivot:
                typ, rule = IncidentType.vehicle_vru, rules.get("vehicle_vru", {})
                ok = own >= int(rule.get("min_own_evidence", 2))
            elif {kind(p, votes) for p in partners} == {"vehicle"}:
                typ, rule = IncidentType.vehicle_vehicle, rules.get("vehicle_vehicle", {})
                ok = own >= 1 and bool(ev["partner_reaction"]) and score >= float(rule.get("min_evidence", 3))
                if not ev["partner_reaction"]:
                    # the other vehicle shows no reaction at all: an image overlap / pass-by (e.g. a car on the
                    # far side of a median), not a second party. Judge the pivot as a single-vehicle event.
                    ev["contact"], partners = [], set()
            else:
                continue                        # vehicle pivot touching a person: the person's own pivot decides
        if not ev["contact"]:
            if x[0] not in "VB":
                continue
            typ = IncidentType.single_vehicle
            ev["shape_change"] = [sg for sg in ev["shape_change"] if not occluded(sg, group)]
            own = sum(bool(ev[k]) for k in ("motion_change", "shape_change", "stays_down"))
            names, score = _evidence_names(ev), float(own)
            ok = own >= int(rules.get("single_vehicle", {}).get("min_own_evidence", 3))
        if not ok:
            continue
        sigs = [sg for k in ("contact", "motion_change", "shape_change", "partner_reaction") for sg in ev[k]]
        sigs = list({(sg.name, sg.timestamp_seconds, tuple(sg.track_ids)): sg for sg in [piv] + sigs}.values())
        if ev["stays_down"]:
            sigs.append(Signal(name="stays_down", timestamp_seconds=round(t + 0.4, 3), track_ids=sorted(group & set(kin))))
        parts = (group | partners) & set(kin)
        raw.append({"parts": parts, "sigs": sigs, "typ": typ, "score": round(score, 2), "t": t, "pivot": x,
                    "evidence": names})
    # strongest first; drop weaker candidates overlapping a kept one in time
    raw.sort(key=lambda r: (-r["score"], r["t"]))
    kept = []
    pad, max_len = float(cc["pad_seconds"]), float(cc.get("max_window_seconds", 2.5))
    for r in raw:
        ts = [sg.timestamp_seconds for sg in r["sigs"]]
        a, b = max(min(ts), r["t"] - max_len / 2), min(max(ts), r["t"] + max_len / 2)
        r["iv"] = (max(0.0, a - pad), min(clip_seconds, b + pad))
        if any(r["iv"][0] <= k["iv"][1] and r["iv"][1] >= k["iv"][0] for k in kept):
            continue
        kept.append(r)
    cands = []
    for r in kept[:int(cc["max_candidates"])]:
        parts = sorted(r["parts"], key=lambda i: (i[0], int(i[1:])))
        status = (CandidateStatus(rules.get("single_vehicle", {}).get("default_status", "uncertain"))
                  if r["typ"] == IncidentType.single_vehicle else CandidateStatus.candidate)
        cands.append(IncidentCandidate(
            incident_type=r["typ"], interval=(round(r["iv"][0], 3), round(r["iv"][1], 3)),
            participants=[Participant(id=i, role=role(i, kin[i]["cls"], votes)) for i in parts],
            signals=sorted(r["sigs"], key=lambda x: x.timestamp_seconds), score=r["score"], status=status))
    for rank, c in enumerate(cands, 1):
        c.rank = rank
    return cands


def select_frames(c: IncidentCandidate, frame_ts: dict[int, float], max_frames: int, pre: float, post: float) -> list[int]:
    """Signal frames first, then evenly spaced frames over [start - pre, end + post]."""
    ids = sorted(frame_ts)
    nearest = lambda t: min(ids, key=lambda f: abs(frame_ts[f] - t))
    must = sorted({nearest(sg.timestamp_seconds) for sg in c.signals})
    lo, hi = c.interval[0] - pre, c.interval[1] + post
    window = [f for f in ids if lo <= frame_ts[f] <= hi]
    if len(must) >= max_frames:
        return sorted(must[:: max(1, len(must) // max_frames)][:max_frames])
    rest = max_frames - len(must)
    fill = [window[round(i * (len(window) - 1) / max(rest - 1, 1))] for i in range(rest)] if window else []
    return sorted(set(must) | set(fill))[:max_frames]


# ------------------------------------------------------------------ vanish probe (targeted re-detection)
PROBE_DEFAULTS = {"enabled": True, "seconds": 1.5, "frame_step": 3, "conf": 0.05, "imgsz": 640, "max_probes": 15,
                  "region_side_heights": 3.0, "region_up_heights": 1.5, "region_down_heights": 1.0,
                  "min_area_ratio": 0.3, "max_area_ratio": 2.5, "min_lying_aspect": 0.8, "min_lying_hits": 3,
                  "min_lying_frac": 0.25, "max_spread_widths": 0.5}


def vanish_triggers(kin: dict[str, dict], votes: dict | None, s: dict, frame_size: tuple[int, int], n_frames: int,
                    fps: float) -> list[dict]:
    """Person / rider tracks that END mid-scene (not at the border, not near the clip end) while a real vehicle
    touches them at a similar depth. COCO detectors often lose a person who is lying on the road (LAPD:
    the struck pedestrian is detected in only 1 of 40 frames at the normal threshold), so these are the places
    worth a targeted low-threshold re-detection."""
    kc, rules = s["kinematics"], s["rules"]
    W, H = frame_size
    m = edge_margin(kc, frame_size)
    prox = float(rules.get("vehicle_vru", {}).get("proximity_box_heights", 0.5))
    behind = float(rules.get("vehicle_vru", {}).get("max_behind_box_heights", 0.25))
    front = float(rules.get("vehicle_vru", {}).get("max_in_front_person_heights", 0.5))
    share = float(rules.get("vehicle_vru", {}).get("min_vru_vote_share", 0.3))
    min_h = float(kc.get("min_person_height_frac", 0.06)) * H
    at = defaultdict(list)
    for tid, k in kin.items():
        for f, b in zip(k["f"], k["box"]):
            at[int(f)].append((tid, b))
    out = []
    for tid, k in kin.items():
        if not is_vru(tid, votes, share) or float(np.median(k["h_raw"])) < min_h:
            continue
        fe, b = int(k["f"][-1]), k["box"][-1]
        if fe > n_frames - 1 - fps or b[0] <= m or b[1] <= m or b[2] >= W - m or b[3] >= H - m:
            continue
        h = b[3] - b[1]
        near = []
        for vid, vb in at.get(fe, []):
            if vid == tid or is_vru(vid, votes, share):
                continue
            ix = min(b[2], vb[2]) - max(b[0], vb[0])
            iy = min(b[3], vb[3]) - max(b[1], vb[1])
            vh = vb[3] - vb[1]
            if max(-ix, -iy, 0.0) <= prox * h and vb[3] - behind * vh <= b[3] <= vb[3] + front * h:
                near.append(vid)
        if near:
            out.append({"track_id": tid, "frame_id": fe, "t": float(k["t"][-1]), "box": [float(v) for v in b],
                        "vehicles": near, "aspect_before": float(np.median(k["asp"][-10:])),
                        "area_before": float(np.median(((k["box"][:, 2] - k["box"][:, 0]) * (k["box"][:, 3] - k["box"][:, 1]))[-10:]))})
    out.sort(key=lambda d: d["t"])
    return out


def probe_region(trig: dict, frame_size: tuple[int, int], pc: dict) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = trig["box"]
    h, cx = y2 - y1, (x1 + x2) / 2
    W, H = frame_size
    return (int(max(0, cx - pc["region_side_heights"] * h)), int(max(0, y2 - pc["region_up_heights"] * h)),
            int(min(W, cx + pc["region_side_heights"] * h)), int(min(H, y2 + pc["region_down_heights"] * h)))


def lying_hits(trig: dict, hits: list[tuple[int, float, list[float]]], s: dict) -> list[tuple]:
    """Re-detected person boxes that look like the vanished person LYING: similar area, wide box."""
    pc = {**PROBE_DEFAULTS, **s.get("vanish_probe", {})}
    asp_vru = float(s["rules"].get("vehicle_vru", {}).get("aspect_flip_ratio", 1.3))
    out = []
    for f, t, b in hits:
        w, h = b[2] - b[0], b[3] - b[1]
        if h <= 0:
            continue
        ar = w * h / max(trig["area_before"], 1.0)
        asp = w / h
        if pc["min_area_ratio"] <= ar <= pc["max_area_ratio"] and asp >= max(pc["min_lying_aspect"], asp_vru * trig["aspect_before"]):
            out.append((f, t, b, asp))
    return out


def evaluate_probe(trig: dict, hits: list[tuple[int, float, list[float]]], probed: int, kin: dict[str, dict],
                   s: dict, frozen: list[tuple[float, float]] = ()) -> list[Signal]:
    """hits: (frame_id, timestamp, person box) re-detected after the track ended (other tracked people already
    removed). Evidence only if the person is found LYING (wide box) in enough frames and staying in one place;
    a pedestrian re-found upright (walked behind a car) gives nothing. Adds the contact with the touching
    vehicle, measured across the gap (closing from the last unfrozen moment >= 0.3 s before)."""
    pc = {**PROBE_DEFAULTS, **s.get("vanish_probe", {})}
    kc = s["kinematics"]
    asp_vru = float(s["rules"].get("vehicle_vru", {}).get("aspect_flip_ratio", 1.3))
    lying = lying_hits(trig, hits, s)
    if len(lying) < pc["min_lying_hits"] or len(lying) < pc["min_lying_frac"] * max(probed, 1):
        return []
    tid, t0 = trig["track_id"], trig["t"]
    asp_med = float(np.median([a for *_, a in lying]))
    out = [Signal(name="redetected_lying", timestamp_seconds=round(t0, 3), track_ids=[tid],
                  value=round(asp_med / max(trig["aspect_before"], 1e-6), 3), threshold=asp_vru)]
    gx = np.array([(b[0] + b[2]) / 2 for _, _, b, _ in lying])
    gy = np.array([b[3] for _, _, b, _ in lying])
    wmed = float(np.median([b[2] - b[0] for _, _, b, _ in lying]))
    spread = float(np.max(np.hypot(gx - np.median(gx), gy - np.median(gy))))
    if spread <= pc["max_spread_widths"] * wmed:
        out.append(Signal(name="remains_down", timestamp_seconds=round(t0 + 0.4, 3), track_ids=[tid],
                          value=round(spread / max(wmed, 1.0), 3), threshold=pc["max_spread_widths"]))
    # contact with the touching vehicle, closing measured from the last unfrozen moment >= 0.3 s before
    kv = kin[tid]
    in_frozen = lambda t: any(a <= t <= b for a, b in frozen)
    for vid in trig["vehicles"]:
        kw = kin.get(vid)
        if kw is None:
            continue
        min_close, vmin = float(kc.get("min_closing_speed_hps", 0.3)), float(kc["min_moving_speed_hps"])
        frozen_gap = any(a - 0.3 <= t0 <= b + 0.3 for a, b in frozen)
        common = [t for t in kv["t"] if t <= t0 - 0.3 and not in_frozen(t) and np.min(np.abs(kw["t"] - t)) < 1e-6]
        closing = None
        if common and not frozen_gap:
            tp = common[-1]
            i0, j0 = int(np.argmin(abs(kv["t"] - tp))), int(np.argmin(abs(kw["t"] - tp)))
            i1, j1 = len(kv["t"]) - 1, int(np.argmin(abs(kw["t"] - t0)))
            hm = (kv["h"][i1] + kw["h"][j1]) / 2
            d0 = np.hypot(kv["cx"][i0] - kw["cx"][j0], kv["cy"][i0] - kw["cy"][j0]) / hm
            d1 = np.hypot(kv["cx"][i1] - kw["cx"][j1], kv["cy"][i1] - kw["cy"][j1]) / hm
            closing = (d0 - d1) / max(t0 - tp, 1e-6)
        if closing is not None:
            if closing >= min_close:
                out.append(Signal(name="contact", timestamp_seconds=round(t0, 3), track_ids=[tid, vid],
                                  value=round(float(closing), 3), threshold=min_close))
        else:
            # the moment of contact is not observable (the track ends at a freeze / observation gap): accept
            # 'touching when the person vanished' if the vehicle is moving around that moment (frames within
            # 0.2 s of a freeze excluded: their speeds are artefacts of the jump)
            ok_t = [(tt, sp) for tt, sp in zip(kw["t"], kw["speed"]) if t0 - 0.5 <= tt <= t0 + 1.5
                    and not any(a - 0.2 <= tt <= b + 0.2 for a, b in frozen)]
            vmax = max((sp for _, sp in ok_t), default=0.0)
            if vmax >= vmin:
                out.append(Signal(name="contact", timestamp_seconds=round(t0, 3), track_ids=[tid, vid],
                                  value=round(float(vmax), 3), threshold=vmin))
    return out
