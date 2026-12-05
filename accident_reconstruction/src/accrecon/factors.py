"""Phase 5: potential contributing factors (PROJECT_CONTEXT 6.8). Deterministic, from computer-vision evidence only.

A factor is proposed only for a candidate window whose incident claim survived verification (supported, partially
supported or awaiting review), and only from what happens BEFORE the contact (what happens after is a consequence).
Every factor carries evidence IDs, alternative interpretations and the caveat that the cause is not visible.

Allowed categories: see ALLOWED. Never produced (forbidden): speed / speeding, distraction or attention, intent,
impairment, fault / right of way, injury or severity, mechanical failure, road condition outside the view.
Strength is at most Moderate: one fixed camera and image-space measurements cannot make a factor Strong.
"""
from __future__ import annotations

import numpy as np

from .schemas import ClaimRecord, ClaimStatus, CollisionAnalysis, Confidence, ContributingFactor, ContributingFactors
from .verification import Context, Registry, add_signal, expand, forbidden_type

ALLOWED = {
    "pre_event_direction_change": [
        "evasive steering in reaction to the other road user",
        "the road layout (a bend or a turn at a junction)",
        "a tracking artefact: the box changes shape during occlusion"],
    "pre_event_deceleration": [
        "braking in reaction to the other road user",
        "normal slowing for traffic or a junction",
        "a tracking artefact: the box shrinks or is occluded"],
    "converging_paths": [
        "the paths only appear to converge because of perspective (different depths)",
        "a near miss that the box overlap exaggerates"],
    "vru_crossing_vehicle_path": [
        "the pedestrian or rider may have had priority (signals and markings are not analysed)",
        "the vehicle may have been turning across the pedestrian's path"],
    "loss_of_control_without_second_party": [
        "a collision with something outside the view",
        "a road-surface or mechanical cause, which the video cannot show"],
    "fixed_object_in_path": [
        "the object was struck after an earlier collision",
        "the object only appears close because of perspective"],
}
FORBIDDEN_CATEGORIES = ["speed", "speeding", "distraction", "attention", "intent", "impairment", "fault",
                        "right_of_way", "injury", "severity", "mechanical_failure", "road_condition_outside_view"]
CAVEAT = ("A possible contributing factor observed in image space, not a cause: the reason for this behaviour "
          "cannot be established from the video, and it is not a legal finding.")
ACTIVE = (ClaimStatus.supported, ClaimStatus.partially_supported)   # conflicting evidence: no factors until reviewed
MIN_LEAD_S = 0.2        # a 'pre-event' behaviour must start at least 0.2 s before the contact (else it is the contact)
MAX_TURN_DEG = 120.0    # a 'direction change' above this within 0.5 s is a box flip / reversal artefact, not a turn


def _mean_velocity(ctx: Context, tid: str, a: float, b: float):
    vs = []
    for g in ctx.group(tid):
        k = ctx.kin.get(g)
        if k is None:
            continue
        sel = (k["t"] >= a) & (k["t"] <= b)
        if sel.sum() >= 3:
            vs.append((float(k["vx"][sel].mean()), float(k["vy"][sel].mean()), float(np.median(k["speed"][sel]))))
    if not vs:
        return None
    return max(vs, key=lambda v: v[2])


def contact_time(c) -> float | None:
    ts = [s.timestamp_seconds for s in c.signals if s.name == "contact"]
    return min(ts) if ts else None


def analyse_factors(out_clip: str, reg: Registry, ctx: Context, ca: CollisionAnalysis, claims: list[ClaimRecord],
                    info: dict, limitations: list[str]) -> ContributingFactors:
    by_id = {cl.claim_id: cl for cl in claims}
    factors: list[ContributingFactor] = []
    active = []
    for c in ca.candidates:
        cl = by_id.get(info["incident_claims"].get(c.rank))
        if cl is None or cl.status not in ACTIVE:
            continue
        active.append(c.rank)
        ids = [p.id for p in c.participants]
        grp = expand(ctx, ids)
        t_c = contact_time(c)
        anchor = t_c if t_c is not None else c.interval[0] + 0.3
        pre = (anchor - 1.5, anchor - MIN_LEAD_S)
        weak = cl.status != ClaimStatus.supported or ctx.moving_camera
        review = cl.requires_manual_review or cl.status == ClaimStatus.requires_manual_review or ctx.moving_camera

        def add(cat, desc, eids, strength=None):
            assert cat in ALLOWED, cat
            if forbidden_type(desc):
                return                                       # never emitted (and tested)
            st = strength or (Confidence.Weak if weak else Confidence.Moderate)
            factors.append(ContributingFactor(
                factor_id=f"F{len(factors) + 1:02d}", category=cat, description=desc, strength=st,
                evidence_ids=list(dict.fromkeys(eids)), alternative_interpretations=ALLOWED[cat], caveat=CAVEAT,
                requires_manual_review=review, candidate_rank=c.rank, claim_id=cl.claim_id))

        single = c.incident_type.value == "single_vehicle"    # its own turn / fall IS the event, not a factor
        best: dict = {}
        for s in ctx.signals:
            if single or not (pre[0] <= s.timestamp_seconds <= pre[1]) or not set(s.track_ids) & grp:
                continue
            if s.name == "direction_change" and (s.value is None or s.value > MAX_TURN_DEG):
                continue
            k = (s.name, tuple(s.track_ids))                 # one factor per behaviour and road user: the latest
            if k not in best or s.timestamp_seconds > best[k].timestamp_seconds:
                best[k] = s
        for s in sorted(best.values(), key=lambda x: x.timestamp_seconds):
            dt = anchor - s.timestamp_seconds
            when = f"about {dt:.1f} s before the contact" if t_c is not None else f"about {dt:.1f} s into the window"
            if s.name == "direction_change":
                add("pre_event_direction_change",
                    f"{', '.join(s.track_ids)} appears to change direction {when} (image-space heading change "
                    f"{s.value:.0f} deg).", [add_signal(reg, s, c.rank)])
            elif s.name == "abrupt_deceleration":
                add("pre_event_deceleration",
                    f"{', '.join(s.track_ids)} appears to slow abruptly {when} (image-space speed ratio "
                    f"{s.value:.2f}).", [add_signal(reg, s, c.rank)])
        crossing = len(factors)
        for s in ([] if c.incident_type.value == "vehicle_vru" else c.signals):   # VRU: the crossing factor below
            if s.name == "contact" and s.value is not None:
                add("converging_paths",
                    f"{' and '.join(s.track_ids)} close in on each other before touching in the image (closing "
                    f"speed about {s.value:.1f} box-heights/s, image space only).", [add_signal(reg, s, c.rank)],
                    Confidence.Weak)
                break
        if c.incident_type.value == "vehicle_vru" and t_c is not None:
            vrus = [t for t in ids if ctx.vru(t)]
            vehs = [t for t in ids if t not in vrus]
            for p in vrus:
                for v in vehs:
                    mp, mv = _mean_velocity(ctx, p, anchor - 1.5, anchor), _mean_velocity(ctx, v, anchor - 1.5, anchor)
                    if not mp or not mv or mp[2] < ctx.rules["min_moving_hps"] or mv[2] < ctx.rules["min_moving_hps"]:
                        continue
                    ang = abs((np.degrees(np.arctan2(mp[1], mp[0]) - np.arctan2(mv[1], mv[0])) + 180) % 360 - 180)
                    if 45 <= ang <= 135:
                        from .verification import add_motion, measure_motion
                        eids = [add_motion(reg, ctx, m) for m in (measure_motion(ctx, p, anchor - 1.5, anchor),
                                                                    measure_motion(ctx, v, anchor - 1.5, anchor)) if m]
                        add("vru_crossing_vehicle_path",
                            f"{p} moves across the path of {v} before the contact (paths about {ang:.0f} deg apart "
                            f"in the image). Observation only: priority and signals are not analysed.", eids)
        if c.incident_type.value == "vehicle_vru" and len(factors) == crossing:     # no crossing found: converging
            s = next((x for x in c.signals if x.name == "contact" and x.value is not None), None)
            if s is not None:
                add("converging_paths",
                    f"{' and '.join(s.track_ids)} close in on each other before touching in the image (closing "
                    f"speed about {s.value:.1f} box-heights/s, image space only).", [add_signal(reg, s, c.rank)],
                    Confidence.Weak)
        if single:
            sig = [s for s in c.signals if s.name in ("direction_change", "aspect_change", "stays_down")]
            if sig:
                add("loss_of_control_without_second_party",
                    f"{', '.join(ids)} turns or changes shape and stays down without a tracked second road user: "
                    f"consistent with a loss of control.", [add_signal(reg, s, c.rank) for s in sig])
        near = [s for s in c.signals if s.name == "near_static_object"]
        if near and c.objects:
            add("fixed_object_in_path",
                f"A detected {', '.join(o.label for o in c.objects)} is touching {', '.join(near[0].track_ids)} in the "
                f"window.", [add_signal(reg, s, c.rank) for s in near])

    if not ca.candidates:
        reason = "Phase 3 found no candidate incident window: there is no incident evidence to analyse."
    elif not active:
        reason = ("No candidate incident was verified (every incident claim is unsupported, lacks evidence or awaits manual review): "
                  "the system abstains from naming contributing factors.")
    elif not factors:
        reason = "An incident is evidenced, but no pre-event behaviour is supported by the evidence."
    else:
        reason = None
    return ContributingFactors(clip_id=out_clip, factors=factors, abstained=not factors, abstention_reason=reason,
                               limitations=limitations)
