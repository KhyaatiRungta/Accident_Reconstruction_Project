"""Phase 4 prompts (PROMPT_VERSION is recorded in every reconstruction). Two steps (PROJECT_CONTEXT 6.7):
  1. classify the incident type from a fixed list (incl. no_incident and unclear);
  2. a type-specific prompt for the timeline, as strict JSON.
Plus a repair prompt used when the JSON is malformed or fails the grounding checks.
"""
from __future__ import annotations

import json

PROMPT_VERSION = "v1"
TYPES = ["vehicle_vehicle", "vehicle_vru", "vehicle_object", "single_vehicle", "no_incident", "unclear"]
CONFIDENCE = ["Strong", "Moderate", "Weak", "Insufficient"]

RULES = """You are assisting a careful human reviewer of road-traffic video. Describe only what is VISIBLE.
Rules:
- Use only the images provided. Each image is stamped "IMG n | frame F | t=T s"; cite FRAME numbers (F), not image numbers.
- Refer to road users only by the track IDs drawn on the images (V = vehicle, P = person, B = bicycle/motorcycle).
  If something relevant has no ID, say "an untracked road user" and explain in uncertainty notes.
- Do NOT state or estimate speed in units (km/h, mph, m/s), distances in metres, intent, attention, distraction,
  impairment, legal fault or blame, injuries, severity or death. Do not guess what happened outside the images.
- Use hedged language for anything not unmistakable ("appears to", "seems to").
- Mark each statement as "observation" (directly visible) or "interpretation" (inferred from what is visible).
- If the images do not show an incident, say so; "no_incident" and "unclear" are valid answers.
- Answer with ONE JSON object only, no other text."""


def _context_block(pkg: dict) -> str:
    c = pkg["context"]
    lines = [f"Clip: {pkg['clip_id']}, window {pkg['window'][0]:.2f}-{pkg['window'][1]:.2f} s "
             f"(candidate #{pkg['candidate_rank']} proposed by the CV system).",
             f"Camera: {'MOVING (pans/zooms)' if c.get('moving_camera') else 'fixed'}."]
    if c.get("frozen_spans_s"):
        lines.append("WARNING: the footage freezes (repeated frames) at "
                     + ", ".join(f"{a:.2f}-{b:.2f} s" for a, b in c["frozen_spans_s"])
                     + "; nothing is observable during a freeze.")
    lines.append(c["cv_note"])
    lines.append("Images (frame -> time): " + "; ".join(
        f"IMG {im['index']}{' (crop)' if im['kind'] == 'crop' else ''}: frame {im['frame_id']} t={im['timestamp_seconds']:.2f}s"
        for im in pkg["images"]))
    lines.append("CV participants of this candidate:")
    for p in pkg["participants"]:
        lines.append(f"- {p['id']}: CV role {p['role']}, CV class {p['class']}; {p['trajectory']}")
    others = [t for t in pkg["visible_track_ids"] if t not in {p["id"] for p in pkg["participants"]}]
    if others:
        lines.append("Other track IDs visible in the images: " + ", ".join(others))
    if pkg.get("objects"):
        lines.append("CV static objects: " + ", ".join(f"{o['id']} {o['label']}" for o in pkg["objects"]))
    lines.append("CV signals (automatic, may be wrong):")
    for s in pkg["signals"]:
        lines.append(f"- t={s['timestamp_seconds']:.2f}s {s['name']} ({s['meaning']}) on {', '.join(s['track_ids']) or '-'}")
    return "\n".join(lines)


def classify_prompt(pkg: dict) -> str:
    schema = {"incident_type": "|".join(TYPES), "confidence": "|".join(CONFIDENCE),
              "evidence_frame_ids": ["<frame numbers that show it>"], "reason": "<one or two hedged sentences>"}
    return f"""{RULES}

{_context_block(pkg)}

TASK 1 - Incident type. Which ONE type best describes what the images show?
- vehicle_vehicle: two moving vehicles collide.
- vehicle_vru: a vehicle and a pedestrian, cyclist or motorcyclist.
- vehicle_object: a vehicle strikes a static object (barrier, pole, wall, tree, parked vehicle).
- single_vehicle: loss of control, skid, fall or rollover with no clear second party.
- no_incident: normal traffic or a near miss without contact.
- unclear: the images do not allow a decision.
The CV system proposed "{pkg['rule_incident_type']}"; decide from the images, not from this proposal.
Return JSON exactly in this shape:
{json.dumps(schema, indent=1)}"""


TYPE_FOCUS = {
    "vehicle_vehicle": "Which vehicles approach each other, where and when they first touch, and how each one moves "
                       "afterwards (stops, turns, rotates, overturns).",
    "vehicle_vru": "Where the pedestrian/rider is before the contact, which vehicle reaches them, the first visible contact, "
                   "and the person's visible state afterwards (falls, lies on the road, gets up). Do not comment on injuries.",
    "vehicle_object": "Which vehicle strikes which static object, when the first visible contact happens, and how the "
                      "vehicle moves afterwards. Name the object only by what it visibly is.",
    "single_vehicle": "How the vehicle or rider loses control (lean, skid, slide, fall, rollover) and its state afterwards; "
                      "say explicitly whether any second party is visible.",
    "no_incident": "Describe the main movements of the CV participants and state whether any contact is visible.",
    "unclear": "Describe what is visible of the CV participants and explain precisely what prevents a decision.",
}


def timeline_prompt(pkg: dict, incident_type: str) -> str:
    ex_event = {"order": 1, "time_range": [0.0, 0.0], "track_ids": ["V1"], "action": "<hedged description>",
                "evidence_frame_ids": [0], "kind": "observation|interpretation", "confidence": "|".join(CONFIDENCE),
                "uncertainty_note": "<or null>"}
    schema = {"time_range": [0.0, 0.0], "events": [ex_event], "uncertainty_notes": ["<what is not visible or unsure>"],
              "boxes": [{"track_id": "V1", "frame_id": 0, "bbox_2d": [0, 0, 1000, 1000]}]}
    return f"""{RULES}

{_context_block(pkg)}

TASK 2 - Timeline for a {incident_type} incident. Focus: {TYPE_FOCUS.get(incident_type, TYPE_FOCUS['unclear'])}
List the events in time order (3-8 events). For each: the time range in seconds (from the image stamps), the track IDs
involved, what is seen, the frames that show it, observation or interpretation, a confidence label and an uncertainty
note. "boxes": for the 1-3 main road users, give one bounding box each in ONE cited full frame (not a crop), as
[x1, y1, x2, y2] scaled 0-1000 relative to that image. Return JSON exactly in this shape:
{json.dumps(schema, indent=1)}"""


def repair_prompt(previous: str, problems: list[str], task: str) -> str:
    return f"""{RULES}

Your previous answer for {task} could not be accepted:
{chr(10).join('- ' + p for p in problems[:12])}

Previous answer:
{previous[:4000]}

Return the corrected answer as ONE valid JSON object in the same shape, fixing every problem listed. Keep only
statements supported by the images, use only the track IDs and frame numbers given, and keep times inside the window."""
