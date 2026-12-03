"""Phase 4: parse, validate and ground-check VLM answers. Deterministic; no model needed.

Problems are 'errors' (trigger a repair request and, if they remain, block the event or mark the reconstruction
for manual review) or 'warnings' (kept, reported in the error sheet).
  errors   : not JSON / wrong shape; unknown track ID; frame not in the package; time outside the window;
             forbidden content (speed in units, distance in metres, intent, distraction, impairment, fault/blame,
             injury/severity/death)
  warnings : event time does not contain any cited frame time; Strong confidence without evidence frames;
             causal wording in an 'observation'; events out of order; a cited box that does not match the
             track's box in that frame (IoU < 0.3)
"""
from __future__ import annotations

import json
import re
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .vlm_prompts import CONFIDENCE, TYPES


class _Loose(BaseModel):
    model_config = ConfigDict(extra="ignore")


class ClassificationOut(_Loose):
    incident_type: Literal["vehicle_vehicle", "vehicle_vru", "vehicle_object", "single_vehicle", "no_incident", "unclear"]
    confidence: Literal["Strong", "Moderate", "Weak", "Insufficient"]
    evidence_frame_ids: list[int] = []
    reason: str = ""


class EventOut(_Loose):
    order: int = Field(ge=1)
    time_range: tuple[float, float]
    track_ids: list[str] = []
    action: str
    evidence_frame_ids: list[int] = []
    kind: Literal["observation", "interpretation"]
    confidence: Literal["Strong", "Moderate", "Weak", "Insufficient"]
    uncertainty_note: Optional[str] = None


class BoxOut(_Loose):
    track_id: str
    frame_id: int
    bbox_2d: tuple[float, float, float, float]


class TimelineOut(_Loose):
    time_range: tuple[float, float]
    events: list[EventOut] = Field(min_length=1)
    uncertainty_notes: list[str] = []
    boxes: list[BoxOut] = []


FORBIDDEN = [
    ("speed_in_units", r"\b\d+(\.\d+)?\s*(km/?h|kph|mph|m/s|miles per hour|kilometres per hour|kilometers per hour)\b"),
    ("distance_in_metres", r"\b\d+(\.\d+)?\s*(m|metres|meters|feet|ft)\b(?!/)"),
    ("speeding_claim", r"\b(speeding|over the speed limit|excessive speed|too fast)\b"),
    ("intent", r"\b(intentional(ly)?|deliberate(ly)?|on purpose|wanted to|tried to hit|aggressive(ly)?)\b"),
    ("attention", r"\b(distracted|not paying attention|inattentive|on (his|her|their) phone|texting|asleep|drowsy)\b"),
    ("impairment", r"\b(drunk|intoxicated|impaired|under the influence)\b"),
    ("fault", r"\b(at fault|fault of|to blame|blame[sd]?|responsible for the (crash|collision|accident)|liable|guilty|negligen\w*|reckless(ly)?)\b"),
    ("injury", r"\b(injur\w*|hurt|wounded|bleeding|unconscious|killed|dead|death|died|fatal\w*|severe(ly)?)\b"),
]
CAUSAL = re.compile(r"\b(because|caused|due to|in order to|so that|led to|resulting from)\b", re.I)


def extract_json(text: str) -> dict:
    """First JSON object in the text (handles ```json fences and leading/trailing prose)."""
    t = re.sub(r"```(?:json)?", "", text).strip()
    start = t.find("{")
    if start < 0:
        raise ValueError("no JSON object found")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(t)):
        ch = t[i]
        if in_str:
            esc = (ch == "\\") and not esc
            if ch == '"' and not esc:
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(t[start:i + 1])
    raise ValueError("unterminated JSON object")


def forbidden_hits(text: str) -> list[str]:
    return [name for name, pat in FORBIDDEN if re.search(pat, text or "", re.I)]


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def parse_classification(text: str, pkg: dict) -> tuple[Optional[ClassificationOut], list[str], list[str]]:
    try:
        out = ClassificationOut.model_validate(extract_json(text))
    except (ValueError, ValidationError) as e:
        return None, [f"invalid JSON or shape: {str(e)[:300]}. incident_type must be one of {TYPES}, "
                      f"confidence one of {CONFIDENCE}"], []
    frames = {im["frame_id"] for im in pkg["images"]}
    errors = [f"frame {f} is not one of the provided frames" for f in out.evidence_frame_ids if f not in frames]
    errors += [f"forbidden content ({h}) in reason" for h in forbidden_hits(out.reason)]
    return out, errors, []


def parse_timeline(text: str, pkg: dict, margin: float = 0.25) -> tuple[Optional[TimelineOut], list[str], list[str]]:
    try:
        out = TimelineOut.model_validate(extract_json(text))
    except (ValueError, ValidationError) as e:
        return None, [f"invalid JSON or shape: {str(e)[:400]}"], []
    errors, warnings = [], []
    frames = {im["frame_id"]: im for im in pkg["images"]}
    ids = set(pkg["visible_track_ids"]) | {p["id"] for p in pkg["participants"]} | {o["id"] for o in pkg.get("objects", [])}
    w0, w1 = pkg["window"][0] - margin, pkg["window"][1] + margin
    last = 0
    for e in out.events:
        tag = f"event {e.order}"
        bad_ids = [t for t in e.track_ids if t not in ids]
        if bad_ids:
            errors.append(f"{tag}: unknown track id(s) {bad_ids}; allowed: {sorted(ids)}")
        bad_f = [f for f in e.evidence_frame_ids if f not in frames]
        if bad_f:
            errors.append(f"{tag}: frame(s) {bad_f} not provided; allowed: {sorted(frames)}")
        a, b = e.time_range
        if b < a or a < w0 or b > w1:
            errors.append(f"{tag}: time {e.time_range} outside the window {pkg['window']}")
        for h in forbidden_hits(f"{e.action} {e.uncertainty_note or ''}"):
            errors.append(f"{tag}: forbidden content ({h})")
        cited_t = [frames[f]["timestamp_seconds"] for f in e.evidence_frame_ids if f in frames]
        if cited_t and not any(a - 0.2 <= t <= b + 0.2 for t in cited_t):
            warnings.append(f"{tag}: none of the cited frames lies in its time range")
        if e.confidence == "Strong" and not e.evidence_frame_ids:
            warnings.append(f"{tag}: Strong confidence without evidence frames")
        if e.kind == "observation" and CAUSAL.search(e.action):
            warnings.append(f"{tag}: causal wording in an observation (should be interpretation)")
        if e.order < last:
            warnings.append(f"{tag}: events out of order")
        last = e.order
    for h in forbidden_hits(" ".join(out.uncertainty_notes)):
        errors.append(f"uncertainty_notes: forbidden content ({h})")
    for bx in out.boxes:
        im = frames.get(bx.frame_id)
        if im is None or im["kind"] != "frame":
            warnings.append(f"box {bx.track_id}@{bx.frame_id}: not a provided full frame")
            continue
        tb = im["track_boxes"].get(bx.track_id)
        if tb is None:
            warnings.append(f"box {bx.track_id}@{bx.frame_id}: that track is not in that frame")
            continue
        W, H = im["image_size"]
        s = im["scale"]
        vb = [bx.bbox_2d[0] / 1000 * W / s, bx.bbox_2d[1] / 1000 * H / s, bx.bbox_2d[2] / 1000 * W / s,
              bx.bbox_2d[3] / 1000 * H / s]
        if _iou(vb, tb) < 0.3:
            warnings.append(f"box {bx.track_id}@{bx.frame_id}: does not match the track box (IoU {_iou(vb, tb):.2f})")
    return out, errors, warnings
