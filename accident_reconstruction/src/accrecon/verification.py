"""Phase 5: evidence index + deterministic claim verification (PROJECT_CONTEXT 6.10, Phase 5).

Every claim (a Phase 3 candidate's incident, or a Phase 4 VLM event) is checked ONLY against computer-vision
facts: Phase 3 signals, track measurements computed here from tracks.json, the IDs visible in the evidence images,
and video-quality facts (frozen footage, moving camera). A VLM statement is never evidence for itself.

Claim types and their rules (thresholds: configs/config.yaml -> verification.rules)
  speed, intent, driver_state, responsibility, injury   always unsupported (no calibration / not visible on video)
  collision          contact signal between the claimed road users + a post-contact state change of one of them
  pedestrian_struck  contact-level proximity of the VRU and a vehicle + a post-contact state change of the VRU
  fall_or_rollover   a shape-change / stays-down / re-detected-lying signal, else the box aspect measured here
  stopping           abrupt-deceleration signal or the measured motion state; contradicted if it keeps moving
  direction_change   direction-change signal or measured heading change; contradicted by a straight path
  lane_change        at most partially supported: lanes are not detected
  leaves_view        the track ends at the frame border; contradicted if it ends mid-frame and is found lying
  movement           the measured motion state; contradicted if the road user is measured as stationary
  other              VLM-only description: at most partially supported (Weak), if the IDs are visible
Statuses: supported | partially_supported | unsupported | insufficient_evidence | requires_manual_review.
Confidence (Strong/Moderate/Weak/Insufficient) comes from the evidence, never from the model's own label.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from .candidates import _chain, edge_margin, is_vru, kinematics, plausible_links, settings
from .schemas import (ClaimRecord, ClaimStatus, CollisionAnalysis, Confidence, EvidenceRecord, ReconstructionSet,
                      Signal)
from .vlm_output import FORBIDDEN

RULE_DEFAULTS = {
    "time_tolerance_s": 0.6,        # a signal counts for a claim if it is within the claim range +/- this
    "post_event_s": 2.0,            # state changes counted after a contact
    "min_moving_hps": 0.6,          # moving / stopped thresholds (box heights per second, image space)
    "stop_hps": 0.3,
    "min_displacement_box_heights": 0.5,
    "heading_change_deg": 30.0,
    "straight_heading_deg": 12.0,
    "aspect_change_ratio": 1.3,
    "end_slack_s": 0.5,
}
FORBIDDEN_TYPES = {"speed", "intent", "driver_state", "responsibility", "injury"}
CAVEATS = {
    "speed": "Speed cannot be stated: the camera is not calibrated, and pixel motion is not physical speed.",
    "intent": "Intent cannot be observed on video.",
    "driver_state": "Attention, distraction or impairment cannot be established from CCTV footage.",
    "responsibility": "Fault, blame or right of way are legal judgements; the video analysis does not make them.",
    "injury": "Injury, severity or fatality are never inferred from the video.",
}
EXTRA_FORBIDDEN = [
    ("responsibility", r"\b(fail(s|ed)? to (yield|stop|give way)|right of way|should have|careless(ly)?|violat\w*|"
                       r"ran (a|the) red light|illegal(ly)?|wrong(ly)?)\b"),
    ("speed", r"\b(fast|high speed|at speed|rapidly|quickly|slow speed)\b"),
]
_TYPE_OF_FORBIDDEN = {"speed_in_units": "speed", "distance_in_metres": "speed", "speeding_claim": "speed",
                      "intent": "intent", "attention": "driver_state", "impairment": "driver_state",
                      "fault": "responsibility", "injury": "injury"}
PATTERNS = [   # order matters: the first match decides the claim type
    ("collision", r"\b(collid\w*|collision|crash\w*|hits?|hitting|strikes?|struck|striking|impact\w*|contact\w*|"
                  r"touch\w*|rams?|rammed|knock\w*|run over|runs over|bump\w*|smash\w*)\b"),
    ("fall_or_rollover", r"\b(falls?|fell|fallen|falling|on the ground|lying|lies (on|in)|(is|are|been|goes|went|"
                         r"gets?|lands?) down|down on the (road|ground)|overturn\w*|roll(s|ed|ing)? over|rollover|"
                         r"tip(s|ped|ping)? over|flip\w*|topple\w*|upside down)\b"),
    ("lane_change", r"\b(lane change|chang\w* lanes?|switch\w* lanes?|merg\w*|cuts? in)\b"),
    ("leaves_view", r"\b(out of (the )?(frame|view|scene)|leaves? the (frame|view|scene)|exits? the|exiting the)\b"),
    ("stopping", r"\b(stop\w*|halt\w*|brak\w*|slow\w*|decelerat\w*|comes? to (a )?rest|stationary|parked|"
                 r"remains? (still|in place|motionless)|motionless|standing still)\b"),
    ("direction_change", r"\b(turn\w*|swerv\w*|veer\w*|chang\w* direction|rotat\w*|spin\w*|skid\w*|sideways)\b"),
    ("movement", r"\b(mov\w*|travel\w*|driv\w*|walk\w*|cross\w*|rid(e|es|ing)|approach\w*|proceed\w*|enter\w*|"
                 r"pass\w*|continu\w*|head\w*|advanc\w*|run(s|ning)?|accelerat\w*)\b"),
]
STATE_SIGNALS = {"abrupt_deceleration", "direction_change", "aspect_change", "stays_down", "remains_down",
                 "redetected_lying", "shape_change_across_break", "near_static_object"}
VRU_STATE_SIGNALS = {"aspect_change", "stays_down", "remains_down", "redetected_lying", "shape_change_across_break",
                     "abrupt_deceleration"}
DOWN_SIGNALS = {"aspect_change", "stays_down", "remains_down", "redetected_lying", "shape_change_across_break"}


def forbidden_type(text: str) -> Optional[str]:
    for name, pat in FORBIDDEN:
        if re.search(pat, text or "", re.I):
            return _TYPE_OF_FORBIDDEN[name]
    for typ, pat in EXTRA_FORBIDDEN:
        if re.search(pat, text or "", re.I):
            return typ
    return None


def classify_claim(text: str, track_ids: list[str], vru: callable = lambda t: t[0] in "PB") -> str:
    """Claim type of a free-text statement (deterministic keyword rules; first match wins)."""
    f = forbidden_type(text)
    if f:
        return f
    for typ, pat in PATTERNS:
        if re.search(pat, text or "", re.I):
            if typ == "collision" and any(vru(t) for t in track_ids):
                return "pedestrian_struck"
            if typ == "fall_or_rollover" and re.search(r"\bknock\w* (down|over)\b", text, re.I):
                return "pedestrian_struck" if any(vru(t) for t in track_ids) else "collision"
            return typ
    return "other"


# ------------------------------------------------------------------ context: everything a check may look at
@dataclass
class Context:
    clip_id: str
    clip_s: float
    fps: float
    frame_size: tuple[int, int]
    kin: dict                                   # candidates.kinematics() per track
    signals: list[Signal]                       # all Phase 3 signals (phase3/signals.csv)
    links: list[dict] = field(default_factory=list)
    votes: dict = field(default_factory=dict)
    frozen: list = field(default_factory=list)  # [(t0, t1)] repeated frames
    moving_camera: bool = False
    object_ids: set = field(default_factory=set)
    track_ids: set = field(default_factory=set)  # every ID in tracks.json (short tracks have no kinematics)
    images: dict = field(default_factory=dict)  # (rank, frame_id) -> {"file", "track_boxes", "t"}
    rules: dict = field(default_factory=lambda: dict(RULE_DEFAULTS))
    max_link_score: float = 1.5
    kc: dict = field(default_factory=dict)

    def group(self, tid: str) -> set[str]:
        """The road user's track plus its unambiguous automatic continuations (mutual-best link suggestions)."""
        g = _chain(tid, self.links, self.max_link_score, mutual_only=True)
        for other in list(self.kin):
            if tid in _chain(other, self.links, self.max_link_score, mutual_only=True):
                g.add(other)
        return g

    def vru(self, tid: str) -> bool:
        return tid[0] in "PB" or is_vru(tid, self.votes)

    def known(self, tid: str) -> bool:
        return (tid in self.kin or tid in self.track_ids or tid in self.object_ids
                or any(tid in s.track_ids for s in self.signals))


class Registry:
    """Evidence records, de-duplicated, with stable IDs E001, E002, ..."""

    def __init__(self):
        self.records: list[EvidenceRecord] = []
        self._key: dict = {}

    def add(self, key, **kw) -> str:
        if key in self._key:
            return self._key[key]
        eid = f"E{len(self.records) + 1:03d}"
        kw["timestamp_seconds"] = max(0.0, round(float(kw["timestamp_seconds"]), 3))
        self.records.append(EvidenceRecord(evidence_id=eid, **kw))
        self._key[key] = eid
        return eid

    def get(self, eid: str) -> Optional[EvidenceRecord]:
        return next((r for r in self.records if r.evidence_id == eid), None)


# ------------------------------------------------------------------ evidence builders
def add_quality(reg: Registry, ctx: Context) -> list[str]:
    ids = []
    for a, b in ctx.frozen:
        ids.append(reg.add(("frozen", a, b), type="video_quality", timestamp_seconds=a, time_range=(a, b),
                           measure="frozen_footage", source="phase3",
                           observation=f"Footage is frozen (repeated frames) from {a:.2f} to {b:.2f} s: "
                                       f"nothing that happens in this stretch is visible."))
    if ctx.moving_camera:
        ids.append(reg.add(("moving_camera",), type="video_quality", timestamp_seconds=0.0, measure="moving_camera",
                           source="phase3", observation="The camera pans/zooms: image-space motion is "
                                                        "camera-compensated approximately and is less reliable."))
    return ids


def add_signal(reg: Registry, s: Signal, rank: Optional[int] = None) -> str:
    v = f" (value {s.value:g}, threshold {s.threshold:g})" if s.value is not None and s.threshold is not None else ""
    return reg.add(("sig", s.name, round(s.timestamp_seconds, 3), tuple(sorted(s.track_ids))), type="signal",
                   timestamp_seconds=s.timestamp_seconds, track_ids=list(s.track_ids), measure=s.name, value=s.value,
                   candidate_rank=rank, source="phase3",
                   observation=f"Computer-vision signal '{s.name}' for {', '.join(s.track_ids)} at "
                               f"{s.timestamp_seconds:.2f} s{v}.")


def overlaps_frozen(ctx: Context, a: float, b: float, pad: float = 0.0) -> Optional[tuple]:
    for f0, f1 in ctx.frozen:
        if a - pad <= f1 and b + pad >= f0:
            return (f0, f1)
    return None


@dataclass
class Motion:
    tid: str
    t0: float
    t1: float
    n: int
    v0: float
    v1: float
    vmed: float
    disp: float           # net displacement in box heights
    heading_change: Optional[float]
    asp0: float
    asp1: float

    @property
    def state(self) -> str:
        return ("moving then stopped" if self.v0 >= 0.6 and self.v1 < 0.3 else
                "stationary" if self.vmed < 0.3 and self.disp < 0.5 else
                "starts moving" if self.v0 < 0.3 <= self.v1 else "moving" if self.vmed >= 0.6 or self.disp >= 0.5
                else "slow")


def _lying(ctx: "Context", m: "Motion") -> bool:
    """A person / rider box that is wide (w/h >= 1.2) and does not travel (net displacement < 0.5 box heights; speed per
    box height is unreliable for a short, lying box)."""
    return ctx.vru(m.tid) and min(m.asp0, m.asp1) >= 1.2 and m.disp < 0.5


def measure_motion(ctx: Context, tid: str, a: float, b: float) -> Optional[Motion]:
    """Image-space motion of one track (and its continuations) in [a, b]; None if tracked in < 3 frames there."""
    parts = []
    for g in sorted(ctx.group(tid)):
        k = ctx.kin.get(g)
        if k is None:
            continue
        sel = (k["t"] >= a) & (k["t"] <= b)
        if sel.any():
            parts.append((k, sel))
    if not parts:
        return None
    t = np.concatenate([k["t"][s] for k, s in parts])
    if len(t) < 3:
        return None
    o = np.argsort(t)
    t = t[o]
    sp = np.concatenate([k["speed"][s] for k, s in parts])[o]
    cx = np.concatenate([k["cx"][s] for k, s in parts])[o]
    cy = np.concatenate([k["cy"][s] for k, s in parts])[o]
    h = np.concatenate([k["h"][s] for k, s in parts])[o]
    vx = np.concatenate([k["vx"][s] for k, s in parts])[o]
    vy = np.concatenate([k["vy"][s] for k, s in parts])[o]
    asp = np.concatenate([k["asp"][s] for k, s in parts])[o]
    half = max(len(t) // 2, 1)
    v0, v1 = float(np.median(sp[:half])), float(np.median(sp[half:]))
    disp = float(np.hypot(cx[-1] - cx[0], cy[-1] - cy[0]) / max(float(np.median(h)), 1.0))
    hc = None
    m0, m1 = np.hypot(vx[:half].mean(), vy[:half].mean()), np.hypot(vx[half:].mean(), vy[half:].mean())
    if v0 >= ctx.rules["min_moving_hps"] and v1 >= ctx.rules["min_moving_hps"] and m0 > 0 and m1 > 0:
        a0, a1 = np.arctan2(vy[:half].mean(), vx[:half].mean()), np.arctan2(vy[half:].mean(), vx[half:].mean())
        hc = float(abs((np.degrees(a1 - a0) + 180) % 360 - 180))
    return Motion(tid, float(t[0]), float(t[-1]), len(t), v0, v1, float(np.median(sp)), disp, hc,
                  float(np.median(asp[:half])), float(np.median(asp[half:])))


def add_motion(reg: Registry, ctx: Context, m: Motion) -> str:
    hc = f"; heading change {m.heading_change:.0f} deg" if m.heading_change is not None else ""
    return reg.add(("motion", m.tid, round(m.t0, 2), round(m.t1, 2)), type="track_measurement",
                   timestamp_seconds=m.t0, time_range=(round(m.t0, 3), round(m.t1, 3)), track_ids=[m.tid],
                   measure="motion_state", value=round(m.vmed, 3), source="tracks",
                   observation=f"{m.tid} tracked {m.t0:.2f}-{m.t1:.2f} s ({m.n} samples): {m.state}; image-space "
                               f"speed about {m.v0:.1f} then {m.v1:.1f} box-heights/s (not a real speed); net "
                               f"displacement {m.disp:.1f} box heights; box aspect {m.asp0:.2f} -> {m.asp1:.2f}{hc}.")


def track_end(ctx: Context, tid: str) -> Optional[dict]:
    """Where the road user's last track (of its group) ends: time and whether the box touches the frame border."""
    best = None
    for g in ctx.group(tid):
        k = ctx.kin.get(g)
        if k is not None and (best is None or k["t"][-1] > best[1]["t"][-1]):
            best = (g, k)
    if best is None:
        return None
    g, k = best
    W, H = ctx.frame_size
    m = edge_margin(ctx.kc, ctx.frame_size) if ctx.kc else 3.0
    x1, y1, x2, y2 = k["box"][-1]
    return {"tid": g, "t": float(k["t"][-1]), "at_edge": bool(x1 <= m or y1 <= m or x2 >= W - m or y2 >= H - m),
            "clip_end": float(k["t"][-1]) >= ctx.clip_s - 0.1}


def add_track_end(reg: Registry, ctx: Context, e: dict) -> str:
    where = "at the frame border" if e["at_edge"] else "at the end of the clip" if e["clip_end"] else "inside the frame"
    return reg.add(("end", e["tid"]), type="track_measurement", timestamp_seconds=e["t"], track_ids=[e["tid"]],
                   measure="track_end", value=1.0 if e["at_edge"] else 0.0, source="tracks",
                   observation=f"Track {e['tid']} ends at {e['t']:.2f} s {where}.")


def visible_frames(reg: Registry, ctx: Context, rank: Optional[int], fids: list[int], ids: list[str]) -> tuple[list, list]:
    """Evidence for the cited images: which of the claimed IDs are drawn in them. Returns (evidence ids, unseen ids)."""
    out, seen = [], set()
    for fid in fids:
        im = ctx.images.get((rank, fid))
        if im is None:
            continue
        vis = sorted(set(im["track_boxes"]))
        seen |= set(vis)
        out.append(reg.add(("frame", rank, fid), type="frame_observation", timestamp_seconds=im["t"], frame_id=fid,
                           track_ids=[v for v in vis if re.match(r"^[VPBO]\d+$", v)], candidate_rank=rank,
                           artifact=im["file"], source="phase4_package",
                           observation=f"Masked frame {fid} (t={im['t']:.2f} s) shows tracks {', '.join(vis) or 'none'}."))
    if not out:                         # no image cited (rule claims): nothing to compare against
        return out, []
    unseen = [t for t in ids if t not in seen and t[0] != "O" and not (ctx.group(t) & seen)]
    return out, unseen


# ------------------------------------------------------------------ verdict helpers
def sigs_for(ctx: Context, ids: set[str], names: set[str], a: float, b: float) -> list[Signal]:
    return [s for s in ctx.signals if s.name in names and a <= s.timestamp_seconds <= b and set(s.track_ids) & ids]


def expand(ctx: Context, ids) -> set[str]:
    g = set()
    for t in ids:
        g |= ctx.group(t)
    return g


def confidence_for(status: ClaimStatus, n_kinds: int, ctx: Context, frozen_hit: bool, vlm_only: bool,
                   vlm_source: bool = False) -> Confidence:
    """From the evidence, never from the model: n_kinds = distinct kinds of computer-vision evidence (signal names,
    plus one for an independent track measurement). Strong needs >= 3 kinds, a fixed camera, no frozen footage, and
    a claim not worded by the VLM (its wording may say more than the evidence)."""
    if status in (ClaimStatus.unsupported, ClaimStatus.insufficient_evidence):
        return Confidence.Insufficient
    if status in (ClaimStatus.partially_supported, ClaimStatus.requires_manual_review) or vlm_only:
        return Confidence.Weak
    c = Confidence.Strong if n_kinds >= 3 else Confidence.Moderate
    if c == Confidence.Strong and (ctx.moving_camera or frozen_hit or vlm_source):
        c = Confidence.Moderate
    return c


@dataclass
class Verdict:
    status: ClaimStatus
    support: list[str]
    contra: list[str]
    checks: list[str]
    caveat: str
    kinds: int = 0
    review: bool = False
    frozen_hit: bool = False


def verify_claim(reg: Registry, ctx: Context, text: str, track_ids: list[str], time_range: tuple[float, float],
                 rank: Optional[int] = None, frames: list[int] = (), claim_type: Optional[str] = None,
                 vlm_eid: Optional[str] = None, vlm_type: Optional[str] = None) -> tuple[str, Verdict]:
    """Deterministic verdict for one claim. Returns (claim_type, verdict)."""
    R = ctx.rules
    ctype = claim_type or classify_claim(text, track_ids, ctx.vru)
    a, b = float(time_range[0]), float(time_range[1])
    checks, support, contra = [], [], []
    # 1. content that video can never support
    ft = forbidden_type(text)
    if ctype in FORBIDDEN_TYPES or ft:
        t = ctype if ctype in FORBIDDEN_TYPES else ft
        return t, Verdict(ClaimStatus.unsupported, [], [], [f"forbidden claim type '{t}': never verifiable"], CAVEATS[t])
    # 2. references
    unknown = [t for t in track_ids if not ctx.known(t)]
    if unknown:
        return ctype, Verdict(ClaimStatus.unsupported, [], [], [f"unknown track id(s) {unknown}"],
                              "The claim refers to road users that were never tracked.")
    if b < a or a < -1e-6 or b > ctx.clip_s + 0.05:
        return ctype, Verdict(ClaimStatus.unsupported, [], [], [f"time {a:.2f}-{b:.2f} s outside the video "
                                                                f"(0-{ctx.clip_s:.2f} s)"], "Invalid time reference.")
    checks.append("references valid (track IDs exist, time inside the video)")
    fr_ids, unseen = visible_frames(reg, ctx, rank, list(frames), track_ids)
    if frames:
        checks.append(f"cited images: {len(fr_ids)}; IDs not visible in them: {unseen or 'none'}")
    support += fr_ids if not unseen else []
    tol = R["time_tolerance_s"]
    fz = overlaps_frozen(ctx, a - tol, b + tol)
    ids = expand(ctx, track_ids)
    v = None

    if ctype in ("collision", "pedestrian_struck"):
        vrus = {t for t in ids if ctx.vru(t)}
        contacts = [s for s in sigs_for(ctx, ids, {"contact"}, a - tol, b + tol)
                    if len(set(s.track_ids) & ids) >= (2 if len(track_ids) >= 2 else 1)]
        if ctype == "pedestrian_struck":
            contacts = [s for s in contacts if set(s.track_ids) & vrus]
        t_c = min((s.timestamp_seconds for s in contacts), default=None)
        anchor = t_c if t_c is not None else a
        names = VRU_STATE_SIGNALS if ctype == "pedestrian_struck" else STATE_SIGNALS
        if re.search(r"\b(knock\w*|down|fall\w*|fell|lying|ground)\b", text, re.I):
            names = DOWN_SIGNALS            # a claimed fall needs a fall / lying signal, not just a slowdown
        who = vrus if ctype == "pedestrian_struck" and vrus else ids
        states = sigs_for(ctx, who, names, anchor - (0.2 if t_c is not None else tol), anchor + R["post_event_s"])
        support += [add_signal(reg, s, rank) for s in contacts + states]
        checks.append(f"contact signal between the claimed road users: {'yes' if contacts else 'no'}")
        checks.append(f"post-event state change ({'VRU' if ctype == 'pedestrian_struck' else 'any party'}): "
                      f"{sorted({s.name for s in states}) or 'none'}")
        kinds = len({s.name for s in contacts + states})
        if contacts and states:
            st, cav = ClaimStatus.supported, ("Image-space contact plus a change of state afterwards; the contact "
                                              "itself is inferred from boxes, not measured.")
        elif contacts or states:
            st = ClaimStatus.partially_supported
            cav = ("Contact-level proximity is seen but no change of state afterwards: proximity alone is not proof "
                   "of a collision." if contacts else
                   "A change of state is seen but no contact between the claimed road users: the contact itself is "
                   "not visible.")
        else:
            st, cav = ClaimStatus.insufficient_evidence, "No computer-vision evidence of contact or of its effects."
        if fz is not None:
            add_quality(reg, ctx)
            support.append(reg._key.get(("frozen", fz[0], fz[1])))
            checks.append(f"footage frozen {fz[0]:.2f}-{fz[1]:.2f} s around the claimed moment")
            if st == ClaimStatus.supported:
                st = ClaimStatus.partially_supported
            cav += f" The footage is frozen from {fz[0]:.2f} to {fz[1]:.2f} s, so the moment of contact is not visible."
        v = Verdict(st, support, contra, checks, cav, kinds, review=fz is not None, frozen_hit=fz is not None)

    elif ctype == "fall_or_rollover":
        st_s = sigs_for(ctx, ids, DOWN_SIGNALS, a - tol, b + tol)
        support += [add_signal(reg, s, rank) for s in st_s]
        checks.append(f"down / shape-change signals: {sorted({s.name for s in st_s}) or 'none'}")
        ms = [m for m in (measure_motion(ctx, t, a - 0.3, b + 0.5) for t in track_ids if t[0] != "O") if m]
        ms_change = [m for m in ms if max(m.asp1 / max(m.asp0, 1e-6), m.asp0 / max(m.asp1, 1e-6)) >= R["aspect_change_ratio"]]
        support += [add_motion(reg, ctx, m) for m in ms_change]
        if st_s:
            v = Verdict(ClaimStatus.supported, support, contra, checks,
                        "A fall or overturn is inferred from the box shape and its persistence.", len({s.name for s in st_s}) + bool(ms_change))
        elif any(_lying(ctx, m) for m in ms):
            lying = [m for m in ms if _lying(ctx, m)]
            support += [add_motion(reg, ctx, m) for m in lying]
            checks.append("a person / rider box that is wide and stationary in the range")
            v = Verdict(ClaimStatus.partially_supported, support, contra, checks,
                        "The road user's box is wide and stationary, consistent with lying on the road; the fall "
                        "itself is not seen in this track.", 1)
        elif ms_change:
            checks.append("box aspect changes by >= the threshold in the claimed range")
            v = Verdict(ClaimStatus.partially_supported, support, contra, checks,
                        "Only the box shape changes; a fall is plausible but not confirmed by other signals.", 1)
        else:
            v = Verdict(ClaimStatus.insufficient_evidence, support, contra, checks, "No shape-change evidence.")

    elif ctype in ("stopping", "movement", "direction_change", "lane_change"):
        ms = [m for m in (measure_motion(ctx, t, a - 0.1, b + 0.1) for t in track_ids if t[0] != "O") if m]
        if not ms and b - a < 0.3:      # an instant: look at a short window around it
            ms = [m for m in (measure_motion(ctx, t, a - 0.4, b + 0.4) for t in track_ids if t[0] != "O") if m]
        m_ids = [add_motion(reg, ctx, m) for m in ms]
        checks.append("measured motion: " + ("; ".join(f"{m.tid} {m.state}" for m in ms) or "not tracked in the range"))
        stationary_claim = bool(re.search(r"\b(stationary|parked|remains?|motionless|standing still|still)\b", text, re.I))
        if ctype == "stopping":
            sig = sigs_for(ctx, ids, {"abrupt_deceleration", "stays_down", "remains_down"}, a - tol, b + tol)
            sig_ids = [add_signal(reg, s, rank) for s in sig]
            if stationary_claim:
                ok = [m for m in ms if m.state == "stationary"]
                bad = [m for m in ms if m.state in ("moving", "starts moving")]
            else:
                ok = [m for m in ms if m.state in ("moving then stopped", "stationary") or m.v1 <= 0.5 * max(m.v0, 1e-6)]
                bad = [m for m in ms if m.state in ("moving", "starts moving") and m.v1 > 0.8 * m.v0]
            if bad and not sig and not ok:
                v = Verdict(ClaimStatus.unsupported, [], [m_ids[ms.index(m)] for m in bad], checks,
                            "The track keeps moving in the claimed range: contradicted by the measured motion.")
            elif sig or ok:
                v = Verdict(ClaimStatus.supported, support + sig_ids + [m_ids[ms.index(m)] for m in ok], contra, checks,
                            "Stopping is inferred from image-space motion, not measured speed.",
                            len({s.name for s in sig}) + bool(ok))
            else:
                v = Verdict(ClaimStatus.insufficient_evidence, support, contra, checks, "The road user is not "
                            "tracked (or moves ambiguously) in the claimed range.")
        elif ctype == "movement":
            ok = [m for m in ms if m.state in ("moving", "starts moving", "moving then stopped")]
            bad = [m for m in ms if m.state == "stationary"]
            downs = sigs_for(ctx, ids, DOWN_SIGNALS, a, b)
            if ok and not bad and downs:     # moving, but the same road user also goes down in the claimed range
                v = Verdict(ClaimStatus.partially_supported, support + [m_ids[ms.index(m)] for m in ok],
                            [add_signal(reg, s, rank) for s in downs], checks,
                            "Movement is measured, but the same road user also falls or stays down in this range "
                            "(" + ", ".join(sorted({s.name for s in downs})) + "): the statement leaves this out.", 1,
                            review=True)
                checks.append("down / shape-change signal inside the claimed range")
            elif ok and not bad:
                v = Verdict(ClaimStatus.supported, support + [m_ids[ms.index(m)] for m in ok], contra, checks,
                            "Movement is measured in image space only (direction and speed in m/s are not known).", 1)
            elif bad and not ok:
                v = Verdict(ClaimStatus.unsupported, [], [m_ids[ms.index(m)] for m in bad], checks,
                            "The track is measured as stationary in the claimed range: contradicted.")
            elif ok and bad:
                v = Verdict(ClaimStatus.requires_manual_review, [m_ids[ms.index(m)] for m in ok],
                            [m_ids[ms.index(m)] for m in bad], checks,
                            "The claimed road users disagree: some move, some are stationary.", review=True)
            elif ms:
                v = Verdict(ClaimStatus.partially_supported, support + m_ids, contra, checks,
                            "Only slight motion is measured.", 1)
            else:
                v = Verdict(ClaimStatus.insufficient_evidence, support, contra, checks,
                            "The road user is not tracked in the claimed range.")
        else:   # direction_change, lane_change
            sig = sigs_for(ctx, ids, {"direction_change"}, a - tol, b + tol)
            sig_ids = [add_signal(reg, s, rank) for s in sig]
            turn = [m for m in ms if m.heading_change is not None and m.heading_change >= R["heading_change_deg"]]
            straight = [m for m in ms if m.heading_change is not None and m.heading_change <= R["straight_heading_deg"]]
            if ctype == "lane_change":
                lateral = [m for m in ms if m.disp >= R["min_displacement_box_heights"]]
                if sig or turn or lateral:
                    v = Verdict(ClaimStatus.partially_supported, support + sig_ids + m_ids, contra, checks,
                                "Lane markings are not detected: a lane change cannot be confirmed, only a sideways "
                                "or turning movement.", 1)
                else:
                    v = Verdict(ClaimStatus.insufficient_evidence, support, contra, checks,
                                "Lanes are not detected and no sideways movement is measured.")
            elif sig or turn:
                v = Verdict(ClaimStatus.supported if sig else ClaimStatus.partially_supported,
                            support + sig_ids + [m_ids[ms.index(m)] for m in turn], contra, checks,
                            "Direction is image-space heading; perspective can exaggerate or hide turns.",
                            len({s.name for s in sig}) + bool(turn))
            elif straight:
                v = Verdict(ClaimStatus.unsupported, [], [m_ids[ms.index(m)] for m in straight], checks,
                            "The measured heading stays straight in the claimed range: contradicted.")
            else:
                v = Verdict(ClaimStatus.insufficient_evidence, support, contra, checks,
                            "Heading cannot be measured (too short, too slow or untracked).")

    elif ctype == "leaves_view":
        ends = [e for e in (track_end(ctx, t) for t in track_ids if t[0] != "O") if e]
        e_ids = [add_track_end(reg, ctx, e) for e in ends]
        down = sigs_for(ctx, ids, {"redetected_lying", "remains_down", "stays_down"}, a - tol, ctx.clip_s)
        d_ids = [add_signal(reg, s, rank) for s in down]
        in_range = [e for e in ends if a - R["end_slack_s"] <= e["t"] <= b + R["end_slack_s"]]
        checks.append("track ends: " + ("; ".join(f"{e['tid']} {e['t']:.2f} s {'edge' if e['at_edge'] else 'mid-frame'}"
                                                  for e in ends) or "none"))
        if down and not any(e["at_edge"] for e in in_range):
            v = Verdict(ClaimStatus.unsupported, [], e_ids + d_ids, checks,
                        "The track ends inside the frame and the road user is re-detected down: it did not leave.")
        elif in_range and all(e["at_edge"] for e in in_range):
            v = Verdict(ClaimStatus.supported, support + e_ids, contra, checks, "The track ends at the frame border.", 1)
        elif ends and not in_range and all(e["t"] > b + R["end_slack_s"] for e in ends):
            v = Verdict(ClaimStatus.unsupported, [], e_ids, checks, "The road user is still tracked after the claimed time.")
        else:
            v = Verdict(ClaimStatus.insufficient_evidence, support, contra, checks,
                        "The track ends mid-frame without other evidence (detection loss is likely).")

    else:   # other: a VLM-only description
        if fr_ids and not unseen:
            v = Verdict(ClaimStatus.partially_supported, support, contra, checks,
                        "Descriptive VLM statement; the named road users are visible in the cited images, but the "
                        "statement itself cannot be checked against measurements.")
        else:
            v = Verdict(ClaimStatus.insufficient_evidence, support, contra, checks,
                        "Descriptive VLM statement without checkable evidence.")

    # VLM statements: an unseen ID weakens even a measured verdict
    if unseen and v.status == ClaimStatus.supported:
        v.status, v.review = ClaimStatus.partially_supported, True
        v.caveat += f" {unseen} are not visible in the images the statement cites."
    if vlm_eid and v.status != ClaimStatus.unsupported:
        v.support.append(vlm_eid)
    if fz is not None and ctype not in ("collision", "pedestrian_struck") and v.status == ClaimStatus.supported:
        v.frozen_hit = True
    v.support = [x for x in dict.fromkeys(v.support) if x]
    v.contra = [x for x in dict.fromkeys(v.contra) if x]
    return ctype, v


def make_claim(cid: int, text: str, ctype: str, v: Verdict, ctx: Context, source: str, rank, time_range, track_ids,
               vlm_only: bool, extra_review: bool = False) -> ClaimRecord:
    review = bool(v.review or extra_review or v.status == ClaimStatus.requires_manual_review)
    conf = confidence_for(v.status, v.kinds, ctx, v.frozen_hit, vlm_only, vlm_source=source == "vlm")
    if review and conf == Confidence.Strong:
        conf = Confidence.Moderate                      # a claim awaiting review is never Strong
    return ClaimRecord(claim_id=f"C{cid:02d}", claim=text, claim_type=ctype, evidence_ids=v.support, confidence=conf,
                       status=v.status, caveat=v.caveat, source=source, candidate_rank=rank,
                       time_range=(round(float(time_range[0]), 3), round(float(time_range[1]), 3)),
                       track_ids=list(track_ids), contradicting_evidence_ids=v.contra, checks=v.checks,
                       requires_manual_review=review)


# ------------------------------------------------------------------ context from a clip's outputs
def load_context(out: Path, cfg) -> Context:
    from .phase3 import stabiliser
    from .preprocessing import read_frame_index
    from .tracking import read_tracks
    s = settings(cfg.incident)
    index = read_frame_index(out / "frame_index.csv")
    ts = sorted(r.timestamp_seconds for r in index)
    fps = 1.0 / float(np.median(np.diff(ts))) if len(ts) > 1 else 25.0
    p3 = json.loads((out / "phase3" / "summary.json").read_text(encoding="utf-8")) \
        if (out / "phase3" / "summary.json").exists() else {}
    moving = bool(p3.get("moving_camera"))
    stab = None
    cm = out / "phase3" / "camera_motion.json"
    if moving and cm.exists():
        data = json.loads(cm.read_text(encoding="utf-8"))
        stab = stabiliser(data["data"] if isinstance(data, dict) and "data" in data else data)   # phase3.cached()
    records = read_tracks(out / "tracks.json")
    kin = kinematics(records, fps, s["kinematics"], stab)
    links = []
    lp = out / "phase2" / "link_suggestions.json"
    if lp.exists():
        links = plausible_links(json.loads(lp.read_text(encoding="utf-8")),
                                float(s["candidate"].get("max_link_size_ratio", 3.0)))
    from .phase3 import read_votes
    votes = read_votes(out / "phase2" / "track_summary.csv")
    signals = []
    sp = out / "phase3" / "signals.csv"
    if sp.exists():
        import csv
        with open(sp, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                signals.append(Signal(name=r["name"], timestamp_seconds=float(r["timestamp_seconds"]),
                                      track_ids=r["track_ids"].split(), value=float(r["value"]) if r["value"] else None,
                                      threshold=float(r["threshold"]) if r["threshold"] else None))
    objects = set()
    ca = out / "collision_analysis.json"
    if ca.exists():
        for c in CollisionAnalysis.model_validate_json(ca.read_text(encoding="utf-8")).candidates:
            objects |= {o.id for o in c.objects}
            for sg in c.signals:            # candidate-only signals (objects, probes) are kept too
                if not any(x.name == sg.name and abs(x.timestamp_seconds - sg.timestamp_seconds) < 1e-3
                           and x.track_ids == sg.track_ids for x in signals):
                    signals.append(sg)
    images = {}
    for pj in (out / "phase4" / "packages").glob("rank*/package.json"):
        pkg = json.loads(pj.read_text(encoding="utf-8"))
        for im in pkg["images"]:
            if im["kind"] == "frame":
                images[(pkg["candidate_rank"], im["frame_id"])] = {
                    "file": f"phase4/packages/{pj.parent.name}/{im['file']}", "track_boxes": im["track_boxes"],
                    "t": im["timestamp_seconds"]}
    from .video_io import probe_video
    props = probe_video(out / "anonymized_video.mp4", scan_timestamps=False)
    rules = dict(RULE_DEFAULTS, **(cfg.verification.get("rules") or {}))
    return Context(clip_id=out.name, clip_s=float(ts[-1]) if ts else 0.0, fps=fps, frame_size=(props.width, props.height),
                   kin=kin, signals=sorted(signals, key=lambda x: x.timestamp_seconds), links=links, votes=votes,
                   frozen=[tuple(x) for x in p3.get("frozen_spans_s", [])], moving_camera=moving, object_ids=objects,
                   track_ids={r.track_id for r in records},
                   images=images, rules=rules, max_link_score=float(s["candidate"].get("max_link_score", 1.5)),
                   kc=s["kinematics"])


# ------------------------------------------------------------------ all claims of a clip
INCIDENT_CLAIM = {
    "vehicle_vehicle": ("collision", "{a} and {b} may collide"),
    "vehicle_vru": ("pedestrian_struck", "{vru} may be struck by {veh}"),
    "vehicle_object": ("collision", "{a} may strike a static object ({obj})"),
    "single_vehicle": ("fall_or_rollover", "{a} may lose control (overturn or fall) without a second road user"),
}


def incident_text(c, ctx: Context) -> tuple[str, str]:
    ids = [p.id for p in c.participants]
    vrus = [t for t in ids if ctx.vru(t)] or ids[:1]
    vehs = [t for t in ids if t not in vrus] or ids[1:2]
    ctype, tpl = INCIDENT_CLAIM[c.incident_type.value]
    txt = tpl.format(a=ids[0] if ids else "?", b=ids[1] if len(ids) > 1 else "another road user",
                     vru=" / ".join(vrus), veh=" / ".join(vehs) or "a vehicle",
                     obj=", ".join(o.label for o in c.objects) or "object")
    return ctype, f"{txt} between {c.interval[0]:.2f} and {c.interval[1]:.2f} s."


def verify_clip(out: Path, cfg, ctx: Optional[Context] = None) -> tuple[Registry, list[ClaimRecord], dict]:
    ctx = ctx or load_context(out, cfg)
    reg = Registry()
    add_quality(reg, ctx)
    ca = CollisionAnalysis.model_validate_json((out / "collision_analysis.json").read_text(encoding="utf-8"))
    rs = None
    if (out / "reconstruction.json").exists():
        rs = ReconstructionSet.model_validate_json((out / "reconstruction.json").read_text(encoding="utf-8"))
    recs = {r.candidate_rank: r for r in (rs.reconstructions if rs else [])}
    claims, n, info = [], 0, {"incident_claims": {}}
    for c in ca.candidates:
        for s in c.signals:
            add_signal(reg, s, c.rank)
        rec = recs.get(c.rank)
        ctype, text = incident_text(c, ctx)
        ids = [p.id for p in c.participants] + [o.id for o in c.objects]
        vlm_eid = None
        if rec is not None:
            vlm_eid = reg.add(("vlmtype", c.rank), type="vlm_observation", timestamp_seconds=c.interval[0],
                              time_range=tuple(c.interval), candidate_rank=c.rank, source="phase4_vlm",
                              measure="vlm_incident_type",
                              observation=f"The VLM ({rec.model_repo}) classifies the window as "
                                          f"{rec.vlm_incident_type.value} "
                                          f"({rec.vlm_type_confidence.value if rec.vlm_type_confidence else 'no confidence'})."
                                          f" Weak evidence: model output, not a measurement.")
        ctype, v = verify_claim(reg, ctx, text, [p.id for p in c.participants], c.interval, c.rank,
                                claim_type=ctype)
        # link the masked package frames nearest to the supporting signals (visual evidence for the report)
        sig_t = sorted({reg.get(e).timestamp_seconds for e in v.support if reg.get(e) and reg.get(e).type == "signal"})
        fids = sorted({f for (r, f) in ctx.images if r == c.rank})
        if fids and v.status != ClaimStatus.unsupported:
            ts = {f: ctx.images[(c.rank, f)]["t"] for f in fids}
            pick = list(dict.fromkeys(min(fids, key=lambda f: abs(ts[f] - t)) for t in (sig_t or [c.interval[0]])))[:4]
            fr_ids, _ = visible_frames(reg, ctx, c.rank, sorted(pick), [p.id for p in c.participants])
            v.support += fr_ids
            v.checks.append(f"masked frames nearest to the evidence: {sorted(pick)}")
        if c.objects:
            near = [s for s in c.signals if s.name == "near_static_object"]
            v.support += [add_signal(reg, s, c.rank) for s in near]
            v.checks.append(f"static objects touching the vehicle: {[o.label for o in c.objects]}")
        disagree = rec is not None and rec.vlm_incident_type.value in ("no_incident",)
        other_type = (rec is not None and not disagree and rec.vlm_incident_type.value != "unclear"
                      and rec.vlm_incident_type.value != c.incident_type.value)
        if rec is not None:
            v.checks.append(f"VLM type: {rec.vlm_incident_type.value} (rule type {c.incident_type.value})")
            if disagree and v.status in (ClaimStatus.supported, ClaimStatus.partially_supported):
                v.status, v.review = ClaimStatus.requires_manual_review, True
                v.contra.append(vlm_eid)
                v.caveat += " The VLM sees no incident in this window: the evidence conflicts."
            elif not disagree and vlm_eid and v.status != ClaimStatus.unsupported:
                v.support.append(vlm_eid)
            if other_type:
                v.review = True
                v.caveat += (f" The VLM calls this window {rec.vlm_incident_type.value}, not "
                             f"{c.incident_type.value}: the type needs review.")
        if rec is None:
            # Phase 7 audit: without the VLM nothing has LOOKED at the window; computer-vision signals alone verified
            # false windows (CPU-only LAPD run: window #1 'supported', 8 factors). No visual check -> human review,
            # and therefore no contributing factors from this window.
            v.checks.append("no visual check: the VLM was not run for this window")
            if v.status in (ClaimStatus.supported, ClaimStatus.partially_supported):
                v.status, v.review = ClaimStatus.requires_manual_review, True
                v.caveat += (" No visual check of this window was made (the VLM step was not run): the "
                             "computer-vision signals alone need human review.")
        if ctx.moving_camera:
            v.checks.append("moving camera: image-space motion is approximate")
            v.review = v.review or v.status != ClaimStatus.insufficient_evidence
        n += 1
        cl = make_claim(n, text, ctype, v, ctx, "rule", c.rank, c.interval, ids, vlm_only=False,
                        extra_review=c.status.value == "uncertain")
        claims.append(cl)
        info["incident_claims"][c.rank] = cl.claim_id
        if rec is None:
            continue
        seen_text = {}
        for e in rec.events:
            vid = reg.add(("vlmev", c.rank, e.order), type="vlm_observation", timestamp_seconds=e.time_range[0],
                          time_range=tuple(e.time_range), track_ids=[t for t in e.track_ids], candidate_rank=c.rank,
                          frame_id=e.evidence_frame_ids[0] if e.evidence_frame_ids else None, source="phase4_vlm",
                          measure=f"vlm_event_{e.kind}",
                          observation=f"VLM event {e.order} ({e.kind}, model confidence {e.confidence.value}): {e.action}")
            key = (" ".join(e.action.lower().split()), tuple(sorted(e.track_ids)))
            n += 1
            if key in seen_text:
                v = Verdict(ClaimStatus.unsupported, [], [], [f"duplicate of {seen_text[key]}"],
                            f"Repeats {seen_text[key]}; omitted.")
                claims.append(make_claim(n, e.action, "duplicate", v, ctx, "vlm", c.rank, e.time_range, e.track_ids, True))
                continue
            ctype, v = verify_statement(reg, ctx, e.action, list(e.track_ids), e.time_range, c.rank,
                                        frames=e.evidence_frame_ids, vlm_eid=vid)
            if e.kind == "interpretation" and v.status == ClaimStatus.supported:
                v.status = ClaimStatus.partially_supported
                v.caveat += " Marked by the model as an interpretation: wording must stay qualified."
            span = c.interval[1] - c.interval[0]
            if span > 1.0 and (e.time_range[1] - e.time_range[0]) >= 0.8 * span:
                v.checks.append("time range covers most of the window: ordering information is weak")
            vlm_only = all((reg.get(x) is not None and reg.get(x).type in ("vlm_observation", "frame_observation"))
                           for x in v.support)
            if vlm_only and v.status == ClaimStatus.supported:
                v.status = ClaimStatus.partially_supported
            claims.append(make_claim(n, e.action, ctype, v, ctx, "vlm", c.rank, e.time_range, e.track_ids, vlm_only))
            seen_text[key] = claims[-1].claim_id
    return reg, claims, info


# ------------------------------------------------------------------ compound statements
_SPLIT = re.compile(r"(?:\.\s+(?=[A-Z(])|;\s+|\s+(?:while|whereas)\s+|,?\s+as\s+(?=(?:a|an|the)\s|[VPBO]\d)|"
                    r",\s+and\s+(?=(?:a|an|the)\s(?:\w+\s){0,4}\(?[VPBO]\d|[VPBO]\d))")
_ID = re.compile(r"\b[VPBO]\d+\b")
_RANK = {ClaimStatus.unsupported: 0, ClaimStatus.insufficient_evidence: 1, ClaimStatus.requires_manual_review: 2,
         ClaimStatus.partially_supported: 3, ClaimStatus.supported: 4}
_TYPE_ORDER = ["speed", "intent", "driver_state", "responsibility", "injury", "pedestrian_struck", "collision",
               "fall_or_rollover", "lane_change", "leaves_view", "stopping", "direction_change", "movement", "other"]


def split_clauses(text: str, track_ids: list[str]) -> list[tuple[str, list[str]]]:
    """'B5 moves forward while V13 is stationary' -> [('B5 moves forward', ['B5']), ('V13 is stationary', ['V13'])].
    A clause naming none of the statement's IDs keeps all of them."""
    parts = [p.strip(" ,.") for p in _SPLIT.split(text or "") if p and p.strip(" ,.")]
    if len(parts) <= 1:
        return [(text, list(track_ids))]
    return [(p, [x for x in dict.fromkeys(_ID.findall(p)) if x in track_ids] or list(track_ids)) for p in parts]


def verify_statement(reg: Registry, ctx: Context, text: str, track_ids: list[str], time_range, rank=None,
                     frames=(), vlm_eid=None) -> tuple[str, Verdict]:
    """A statement may join several assertions. Each clause is verified with the IDs it names; the statement takes
    the WEAKEST verdict among its checkable clauses (one false part makes the statement false). Purely descriptive
    clauses ('V12 is a white car') neither help nor hurt unless nothing else is checkable."""
    clauses = split_clauses(text, track_ids)
    if len(clauses) == 1:
        return verify_claim(reg, ctx, text, track_ids, time_range, rank, frames=frames, vlm_eid=vlm_eid)
    res = [(c, verify_claim(reg, ctx, c, ids, time_range, rank, frames=frames, vlm_eid=vlm_eid)) for c, ids in clauses]
    checkable = [(c, ct, v) for c, (ct, v) in res if ct != "other"] or [(c, ct, v) for c, (ct, v) in res]
    worst = min(checkable, key=lambda x: _RANK[x[2].status])
    ctype = min((ct for _, ct, _ in checkable), key=_TYPE_ORDER.index)
    v = Verdict(worst[2].status,
                [e for _, _, x in checkable for e in x.support] if worst[2].status != ClaimStatus.unsupported else [],
                [e for _, _, x in checkable for e in x.contra],
                [f"clause {i + 1} '{c[:60]}' -> {ct}: {x.status.value}" for i, (c, (ct, x)) in enumerate(res)]
                + [chk for _, _, x in checkable for chk in x.checks],
                worst[2].caveat + (f" (clause: '{worst[0][:80]}')" if len(checkable) > 1 else ""),
                kinds=min(x.kinds for _, _, x in checkable), review=any(x.review for _, _, x in checkable),
                frozen_hit=any(x.frozen_hit for _, _, x in checkable))
    v.support = [x for x in dict.fromkeys(v.support) if x]
    v.contra = [x for x in dict.fromkeys(v.contra) if x]
    return ctype, v
