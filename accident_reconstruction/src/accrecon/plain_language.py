"""Plain-language section of the final report, for a reader with no technical background.

Built ONLY from the verified FinalReport, with fixed templates: it re-words the incident type, the verification
status, the measured signals and the factor categories into everyday words, and quotes verified statements verbatim
(in quotes). It never adds a finding: every sentence carries the claim / factor / evidence IDs it rests on, so the
reader can follow each one to the detailed findings, the evidence index and the masked frames. The optional AI summary
(accrecon.llm_summary) is added on top only when it passes automatic checks; this template text is always present.
"""
from __future__ import annotations

from .schemas import FinalReport, PlainLanguage, PlainSentence, ReportClaim, ReportWindow

ROLE_WORD = {"vehicle": "vehicle", "pedestrian": "pedestrian", "cyclist": "cyclist", "motorcyclist": "motorcyclist",
             "object": "object"}
VRU_ROLES = ("pedestrian", "cyclist", "motorcyclist")

# how sure, in everyday words: (status, confidence) -> (full sentence, short form)
CERTAINTY = {
    ("supported", "Strong"): ("The video evidence clearly supports this: several independent measurements agree.",
                              "clearly shown"),
    ("supported", "Moderate"): ("The video evidence supports this, although fewer measurements agree or they are "
                                "less clear.", "shown"),
    ("supported", "Weak"): ("The video evidence gives only weak support for this, so treat it with caution.",
                            "weakly shown"),
    ("partially_supported", None): ("The video evidence partly supports this: some details can be seen, others "
                                    "cannot be confirmed.", "partly shown"),
    ("requires_manual_review", None): ("The evidence is mixed or the footage is poor here, so a person should check "
                                       "this part of the video before relying on it.", "needs a person to check"),
    ("insufficient_evidence", None): ("The video does not show enough to say either way.", "not confirmed"),
}
# what each measured signal means, for the 'what the system measured' part of a moment
SIGNAL_PLAIN = {
    "contact": "{a} and {b} came into contact: their outlines in the picture touched while they were moving towards "
               "each other",
    "abrupt_deceleration": "{a} slowed down sharply",
    "direction_change": "{a} suddenly changed direction",
    "aspect_change": "the shape of {a} in the picture changed, as happens when a person falls or a vehicle tips over",
    "shape_change_across_break": "{a} was briefly lost by the tracker and reappeared with a different shape or type, "
                                 "as happens when someone falls to the ground",
    "stays_down": "{a} stopped or stayed down afterwards instead of carrying on",
    "remains_down": "{a} stayed down on the road afterwards",
    "redetected_lying": "a person was found lying on the road where {a} had been",
    "near_static_object": "{a} was touching a fixed object",
}
CERTAINTY_LEGEND = [
    "Clearly shown: several independent measurements in the video (for example contact, sharp braking and someone "
    "staying down) agree with the statement.",
    "Shown: the measurements agree with the statement, but there are fewer of them or they are less clear.",
    "Weakly shown: only a little evidence points this way; treat it with caution.",
    "Partly shown: some details of the statement can be seen in the video and others cannot be confirmed.",
    "Needs a person to check: the measurements disagree with each other, or the footage is too poor to rely on.",
    "Not confirmed: the video does not show enough, so the report says nothing either way.",
]
CANNOT_TELL = [
    "How fast anyone was going. A single camera cannot measure real speeds or distances, so the report never gives "
    "them.",
    "Who is at fault or legally responsible. That is a decision for people, not for this system.",
    "Whether anyone was hurt, or how badly.",
    "What anyone was thinking, looking at or intending.",
    "Anything outside the camera's view, hidden behind other vehicles, or too small or blurred to be seen.",
    "Traffic lights, signs and road markings: the system does not read them, so it cannot say who had priority.",
]
GLOSSARY = {
    "Moment (window)": "A short stretch of the video, usually one to three seconds, that the system flagged because "
                       "its measurements looked like a collision or a fall. Each moment is numbered and described "
                       "separately.",
    "Road-user labels (V9, P3, B2, O1)": "Short labels the system gives to each road user it follows in this video: "
                                         "V for a vehicle (car, bus, truck), P for a pedestrian, B for a bicycle or "
                                         "motorcycle and its rider, O for a fixed object such as a pole or barrier. "
                                         "The number only tells them apart. The labels are not identities and mean "
                                         "nothing outside this report.",
    "Tracking": "Following each road user from frame to frame so that its movement can be measured. A road user who "
                "is hidden, very small or blurred can be lost for a while and may come back with a new label.",
    "Outline (bounding box)": "The rectangle the system draws around each road user in the picture. Contact, "
                              "braking and falls are measured from how these rectangles move and change shape.",
    "Measured signals": "Things the system measures directly from the video: two road users touching while moving "
                        "towards each other, sharp slowing, a sudden change of direction, a change of shape (for "
                        "example someone falling), and someone stopping or staying down afterwards.",
    "AI description": "A written description of the video frames produced by a vision-language AI model "
                      "(Qwen3-VL). Its sentences are only reported after they have been checked against the measured "
                      "signals; sentences the evidence contradicts are left out.",
    "Verification": "The step that checks every statement against the measured evidence and decides how well it is "
                    "supported (see 'How sure is sure?'). Only checked statements appear in this report.",
    "Statement IDs (C01, C02)": "Numbers for the checked statements. They point to the detailed findings later in the "
                                "report, where each statement is listed with its time, its support level and any "
                                "caveat.",
    "Factor IDs (F01)": "Numbers for circumstances that may have played a part, such as a road user crossing the "
                        "other's path. A factor is never a cause and never blame, and other explanations are always "
                        "listed with it.",
    "Evidence IDs (E001)": "Numbers for individual measurements and video frames. The evidence index at the end of "
                           "the report lists each one with its time and what it shows, so every sentence can be "
                           "traced back to the footage.",
    "Privacy masking": "Faces and number plates are blurred in every image in this report. The analysis itself does "
                       "not identify anyone.",
    "Seconds": "Times are counted from the start of the clip, not the time of day.",
}
FACTOR_PLAIN = {
    "pre_event_direction_change": "one road user changed direction just before the incident",
    "pre_event_deceleration": "one road user slowed down sharply just before the incident",
    "converging_paths": "the road users were moving towards the same spot",
    "vru_crossing_vehicle_path": "the pedestrian or rider was crossing the vehicle's path",
    "loss_of_control_without_second_party": "the vehicle seems to have lost control with no other road user involved",
    "fixed_object_in_path": "a fixed object was in the vehicle's path",
}
STRENGTH_WORD = {"Strong": "strong", "Moderate": "moderate", "Weak": "weak", "Insufficient": "unclear"}


def when(t: float) -> str:
    return "at the start of the clip" if t < 0.05 else f"at about {t:.1f} seconds"


def q(text: str) -> str:
    """A verified statement quoted verbatim; a full stop is added outside the quotes when it has none."""
    return f'"{text}"' + ("" if text.rstrip()[-1:] in ".!?" else ".")


def certainty(c: ReportClaim) -> tuple[str, str]:
    s = c.status.value
    return CERTAINTY.get((s, c.confidence.value)) or CERTAINTY.get((s, None)) or CERTAINTY[("supported", "Weak")]


def name(p) -> str:
    return f"{ROLE_WORD.get(p.role.value, 'road user')} {p.id}"


def _or(xs: list[str]) -> str:
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " or " + xs[-1]


def _and(xs: list[str]) -> str:
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def incident_sentence(w: ReportWindow) -> str:
    ps = list(w.participants)
    vru = [p for p in ps if p.role.value in VRU_ROLES]
    veh = [p for p in ps if p.role.value == "vehicle"]
    typ = w.incident_type.value
    if typ == "vehicle_vru" and vru:
        who = name(vru[0]) if len(vru) == 1 else "a pedestrian or rider (" + _or([p.id for p in vru]) + ")"
        by = (name(veh[0]) if len(veh) == 1 else "a vehicle (" + _or([p.id for p in veh]) + ")") if veh else "a vehicle"
        return f"It looks as if {who} was hit by {by}."
    if typ == "vehicle_vehicle" and len(ps) >= 2:
        extra = f" Other road users close by: {_and([p.id for p in ps[2:]])}." if len(ps) > 2 else ""
        return f"It looks as if {name(ps[0])} and {name(ps[1])} collided.{extra}"
    if typ == "vehicle_object":
        return f"It looks as if {name(ps[0]) if ps else 'a vehicle'} hit a fixed object."
    if typ == "single_vehicle":
        return (f"It looks as if {name(ps[0]) if ps else 'a vehicle'} fell over or lost control without hitting "
                f"another road user.")
    return "The system flagged a possible incident."


def measured(c: ReportClaim, evidence: dict) -> list[str]:
    """What the system measured, in everyday words, from the signal evidence the incident claim cites."""
    out = []
    sig = sorted((evidence[e] for e in c.evidence_ids if e in evidence and evidence[e].type == "signal"),
                 key=lambda r: r.timestamp_seconds)
    for r in sig:
        tpl = SIGNAL_PLAIN.get(r.measure or "")
        if not tpl or not r.track_ids:
            continue
        ids = list(r.track_ids)
        txt = tpl.format(a=ids[0], b=_and(ids[1:]) if len(ids) > 1 else "another road user")
        txt = f"{when(r.timestamp_seconds)}, {txt}"
        if txt not in out:
            out.append(txt)
    return out[:6]


def build_plain_language(rep: FinalReport) -> PlainLanguage:
    evidence = {e.evidence_id: e for e in rep.evidence}
    what, notc, facs = [], [], []
    if rep.windows:
        n = len(rep.windows)
        headline = (f"The system found {n} moment{'s' if n > 1 else ''} in this clip that may show a collision or "
                    f"a fall. Below, each moment is described in everyday words, with what the system measured and "
                    f"how strongly the video supports it.")
        if rep.review_flags:
            headline += " Some parts are marked for a person to check before anyone relies on them."
    elif rep.windows_not_established:
        headline = ("The system flagged a possible incident in this clip, but on checking, the video does not show "
                    "enough to confirm it. No reconstruction is given.")
    else:
        headline = ("The system did not find anything in this clip that looks like a collision or a fall. This does "
                    "not prove that nothing happened: road users who are very small, hidden or blurred can be "
                    "missed.")
    for w in rep.windows:
        inc = w.incident
        sure, _ = certainty(inc)
        m = measured(inc, evidence)
        frames = sum(1 for e in inc.evidence_ids if e in evidence and evidence[e].type == "frame_observation")
        text = (f"Moment {w.rank}, from {w.interval[0]:.1f} to {w.interval[1]:.1f} seconds into the video. "
                f"{incident_sentence(w)}")
        if m:
            text += " What the system measured: " + "; ".join(m) + "."
        if frames:
            text += f" {frames} privacy-masked video frame{'s' if frames > 1 else ''} from this moment {'are' if frames > 1 else 'is'} included as evidence."
        text += f" {sure}"
        what.append(PlainSentence(text=text, claim_ids=[inc.claim_id], evidence_ids=list(dict.fromkeys(inc.evidence_ids))))
        for c in w.timeline:
            sure_c, _ = certainty(c)
            at = when(c.time_range[0]).capitalize() if c.time_range else "During this moment"
            what.append(PlainSentence(
                text=f"{at}, the AI description of the video frames says: {q(c.text)} {sure_c}",
                claim_ids=[c.claim_id], evidence_ids=list(dict.fromkeys(c.evidence_ids))))
        for c in w.not_established:
            notc.append(PlainSentence(
                text=f"In moment {w.rank}, the AI description also said: {q(c.text)} The video does not show enough "
                     f"to confirm or rule this out, so the report makes no finding about it.",
                claim_ids=[c.claim_id], evidence_ids=list(dict.fromkeys(c.evidence_ids))))
        for f in w.factors:
            base = FACTOR_PLAIN.get(f.category, "a circumstance that may have played a part was observed")
            alts = "; ".join(f.alternative_interpretations)
            facs.append(PlainSentence(
                text=f"In moment {w.rank}, {base}. The evidence for this is "
                     f"{STRENGTH_WORD.get(f.strength.value, 'unclear')}."
                     + (f" Other explanations are possible: {alts}." if alts else "")
                     + " It is listed because it may have played a part; it is not a cause and does not mean anyone "
                       "is to blame.",
                factor_ids=[f.factor_id], evidence_ids=list(dict.fromkeys(f.evidence_ids))))
    for c in rep.windows_not_established:
        notc.append(PlainSentence(
            text=f"The system flagged this possible incident: {q(c.text)} On checking, the video does not show enough "
                 f"to confirm it, so the report makes no finding about it.",
            claim_ids=[c.claim_id], evidence_ids=list(dict.fromkeys(c.evidence_ids))))
    return PlainLanguage(headline=headline, what_happened=what, not_confirmed=notc, factors=facs,
                         certainty_legend=CERTAINTY_LEGEND, cannot_tell=CANNOT_TELL, glossary=GLOSSARY)


def cite(s: PlainSentence) -> str:
    """Citation for a sentence: '[C01; evidence E002, E001, ...]'. Every ID is listed (the evidence index explains
    each one)."""
    ids = s.claim_ids + s.factor_ids
    return "[" + ", ".join(ids) + ("; evidence " + ", ".join(s.evidence_ids) if s.evidence_ids else "") + "]"
