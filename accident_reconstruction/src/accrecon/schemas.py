"""Data contracts for every pipeline artifact (PROJECT_CONTEXT.md sections 7.3 and 9).

All stages read and write these models. Do not rename fields in individual
notebooks or stages; change them here (and bump SCHEMA_VERSION) instead.
"""
from __future__ import annotations

import re
from enum import Enum
from typing import Annotated, Literal, Optional

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "0.4.0"   # 0.2.0: Reconstruction fields for Phase 4, ReconstructionSet
                           # 0.3.0: Phase 5 fields (evidence measures, claim checks), EvidenceSet, VerificationSet
                           # 0.4.0: FinalReport (Phase 6)

TRACK_ID_RE = re.compile(r"^[VPBO]\d+$")
EVIDENCE_ID_RE = re.compile(r"^E\d{3,}$")
CLAIM_ID_RE = re.compile(r"^C\d{2,}$")



class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


def _check_bbox(b: BBox) -> BBox:
    x1, y1, x2, y2 = b
    if x2 < x1 or y2 < y1:
        raise ValueError(f"bbox_xyxy must satisfy x2>=x1 and y2>=y1, got {b}")
    return b


def _check_track_id(t: str) -> str:
    if not TRACK_ID_RE.match(t):
        raise ValueError(f"track id {t!r} must look like V12, P3, B2 or O1")
    return t


# x1, y1, x2, y2 in ORIGINAL-frame pixels
BBox = Annotated[tuple[float, float, float, float], AfterValidator(_check_bbox)]
TrackId = Annotated[str, AfterValidator(_check_track_id)]


# --------------------------------------------------------------------------- enums
class IncidentType(str, Enum):
    vehicle_vehicle = "vehicle_vehicle"
    vehicle_vru = "vehicle_vru"
    vehicle_object = "vehicle_object"
    single_vehicle = "single_vehicle"
    no_incident = "no_incident"
    unclear = "unclear"  # allowed as a VLM classification output only


class CandidateStatus(str, Enum):
    candidate = "candidate"
    visually_supported = "visually_supported"
    uncertain = "uncertain"
    no_candidate = "no_candidate"


class ClaimStatus(str, Enum):
    supported = "supported"
    partially_supported = "partially_supported"
    unsupported = "unsupported"
    insufficient_evidence = "insufficient_evidence"
    requires_manual_review = "requires_manual_review"


class Confidence(str, Enum):
    Strong = "Strong"
    Moderate = "Moderate"
    Weak = "Weak"
    Insufficient = "Insufficient"


class ParticipantRole(str, Enum):
    vehicle = "vehicle"
    pedestrian = "pedestrian"
    cyclist = "cyclist"
    motorcyclist = "motorcyclist"
    object = "object"


# --------------------------------------------------------------------- stage 1
class InputMetadata(_Strict):
    clip_id: str
    source_video: str
    incident_datetime: Optional[str] = None  # free text / ISO; context only, never proof
    camera_id: Optional[str] = None
    location_description: Optional[str] = None
    notes: Optional[str] = None


class VideoProperties(_Strict):
    path: str
    fps: float = Field(gt=0)
    frame_count: int = Field(ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    duration_seconds: float = Field(ge=0)
    codec: Optional[str] = None
    variable_frame_rate_suspected: bool = False


# --------------------------------------------------------------------- stage 2
class FrameIndexRow(_Strict):
    frame_id: int = Field(ge=0)          # index in the ORIGINAL video
    timestamp_seconds: float = Field(ge=0)
    source_video: str
    is_vlm_keyframe: bool = False
    resize_scale: float = 1.0            # 1.0 = native resolution


# --------------------------------------------------------------------- stage 3
class MaskLogEntry(_Strict):
    frame_id: int = Field(ge=0)
    timestamp_seconds: float = Field(ge=0)
    region_type: Literal["face", "plate"]
    bbox_xyxy: BBox
    confidence: float = Field(ge=0, le=1)
    detector: str



# ---------------------------------------------------------------- stages 4 & 5
class Detection(_Strict):
    cls: str = Field(alias="class")
    confidence: float = Field(ge=0, le=1)
    bbox_xyxy: BBox



class DetectionFrame(_Strict):
    frame_id: int = Field(ge=0)
    timestamp_seconds: float = Field(ge=0)
    detections: list[Detection] = []


class TrackRecord(_Strict):
    track_id: TrackId
    frame_id: int = Field(ge=0)
    timestamp_seconds: float = Field(ge=0)
    cls: str = Field(alias="class")
    bbox_xyxy: BBox
    center_xy: tuple[float, float]
    confidence: Optional[float] = Field(default=None, ge=0, le=1)



# --------------------------------------------------------------------- stage 6
class Participant(_Strict):
    id: TrackId
    role: ParticipantRole



class StaticObject(_Strict):
    id: str
    label: str
    bbox_xyxy: BBox

    @field_validator("id")
    @classmethod
    def _object_prefix(cls, v: str) -> str:
        _check_track_id(v)
        if not v.startswith("O"):
            raise ValueError("static object ids must start with 'O'")
        return v


class Signal(_Strict):
    name: str                      # e.g. "box_overlap", "abrupt_deceleration"
    timestamp_seconds: float = Field(ge=0)
    track_ids: list[TrackId] = []
    value: Optional[float] = None
    threshold: Optional[float] = None


class IncidentCandidate(_Strict):
    incident_type: IncidentType
    interval: tuple[float, float]
    participants: list[Participant] = []
    objects: list[StaticObject] = []
    signals: list[Signal] = []
    selected_frames: list[int] = []
    score: float = 0.0
    rank: int = 1
    status: CandidateStatus = CandidateStatus.candidate

    @model_validator(mode="after")
    def _interval_ok(self):
        a, b = self.interval
        if b < a or a < 0:
            raise ValueError(f"interval must be [start<=end], got {self.interval}")
        return self


class CollisionAnalysis(_Strict):
    clip_id: str
    schema_version: str = SCHEMA_VERSION
    candidates: list[IncidentCandidate] = []
    status: CandidateStatus = CandidateStatus.no_candidate


# --------------------------------------------------------------------- stage 7
class ReconstructionEvent(_Strict):
    order: int = Field(ge=1)
    time_range: tuple[float, float]
    track_ids: list[TrackId] = []
    action: str
    evidence_frame_ids: list[int] = []
    kind: Literal["observation", "interpretation"]
    confidence: Confidence
    uncertainty_note: Optional[str] = None


class Reconstruction(_Strict):
    clip_id: str
    model_repo: str
    model_revision: Optional[str] = None
    prompt_version: str
    vlm_incident_type: IncidentType
    rule_incident_type: Optional[IncidentType] = None
    type_disagreement_flag: bool = False
    events: list[ReconstructionEvent] = []
    uncertainty_notes: list[str] = []
    # added in schema 0.2.0 (Phase 4): one reconstruction per Phase 3 candidate window
    candidate_rank: Optional[int] = Field(default=None, ge=1)
    candidate_interval: Optional[tuple[float, float]] = None
    vlm_type_confidence: Optional[Confidence] = None
    backend: Optional[str] = None                  # qwen | mock
    validation_issues: list[str] = []              # grounding / content problems left after repair
    requires_manual_review: bool = False


class ReconstructionSet(_Strict):
    """reconstruction.json: the VLM reconstructions of a clip's candidate windows (empty when Phase 3 found none)."""
    clip_id: str
    schema_version: str = SCHEMA_VERSION
    reconstructions: list[Reconstruction] = []
    note: Optional[str] = None


# ---------------------------------------------------------------- stages 8 & 9
class EvidenceRecord(_Strict):
    evidence_id: str
    type: Literal["frame_observation", "track_measurement", "detection", "signal", "vlm_observation", "video_quality"]
    timestamp_seconds: float = Field(ge=0)
    frame_id: Optional[int] = Field(default=None, ge=0)
    track_ids: list[TrackId] = []
    observation: str
    artifact: Optional[str] = None
    # added in schema 0.3.0 (Phase 5): machine-readable facts behind the observation text
    time_range: Optional[tuple[float, float]] = None
    measure: Optional[str] = None           # signal name (contact, ...) or measurement (motion_state, track_end, ...)
    value: Optional[float] = None
    candidate_rank: Optional[int] = Field(default=None, ge=1)
    source: Optional[str] = None            # phase3 | tracks | phase4_package | phase4_vlm

    @field_validator("evidence_id")
    @classmethod
    def _eid(cls, v: str) -> str:
        if not EVIDENCE_ID_RE.match(v):
            raise ValueError(f"evidence_id {v!r} must look like E014")
        return v


class ClaimRecord(_Strict):
    claim_id: str
    claim: str
    claim_type: Optional[str] = None   # speed, collision, pedestrian_struck, lane_change, ...
    evidence_ids: list[str] = []
    confidence: Confidence
    status: ClaimStatus
    caveat: Optional[str] = None
    # added in schema 0.3.0 (Phase 5)
    source: Optional[str] = None            # rule (Phase 3 candidate) | vlm (Phase 4 event) | test
    candidate_rank: Optional[int] = Field(default=None, ge=1)
    time_range: Optional[tuple[float, float]] = None
    track_ids: list[str] = []
    contradicting_evidence_ids: list[str] = []
    checks: list[str] = []                  # every deterministic check applied and its outcome
    requires_manual_review: bool = False

    @field_validator("claim_id")
    @classmethod
    def _cid(cls, v: str) -> str:
        if not CLAIM_ID_RE.match(v):
            raise ValueError(f"claim_id {v!r} must look like C03")
        return v


class ContributingFactor(_Strict):
    factor_id: str
    category: str
    description: str
    strength: Confidence
    evidence_ids: list[str] = []
    alternative_interpretations: list[str] = []
    caveat: str
    requires_manual_review: bool = False
    candidate_rank: Optional[int] = Field(default=None, ge=1)   # added in 0.3.0
    claim_id: Optional[str] = None                               # the verified incident claim it depends on


class ContributingFactors(_Strict):
    clip_id: str
    factors: list[ContributingFactor] = []
    abstained: bool = False
    abstention_reason: Optional[str] = None
    schema_version: str = SCHEMA_VERSION
    limitations: list[str] = []


class EvidenceSet(_Strict):
    """evidence.json: every evidence record a Phase 5 claim or factor may cite."""
    clip_id: str
    schema_version: str = SCHEMA_VERSION
    evidence: list[EvidenceRecord] = []


class VerificationSet(_Strict):
    """verification.json: every claim (Phase 3 candidates, Phase 4 events) with its deterministic verdict."""
    clip_id: str
    schema_version: str = SCHEMA_VERSION
    claims: list[ClaimRecord] = []
    limitations: list[str] = []
    note: Optional[str] = None


# ------------------------------------------------------------------ stage 10 (Phase 6 report)
class ReportClaim(_Strict):
    """A claim exactly as verified (copied from verification.json, never rewritten)."""
    claim_id: str
    text: str
    claim_type: Optional[str] = None
    source: Optional[str] = None
    status: ClaimStatus
    confidence: Confidence
    time_range: Optional[tuple[float, float]] = None
    track_ids: list[str] = []
    evidence_ids: list[str] = []
    caveat: Optional[str] = None
    requires_manual_review: bool = False


class ReportFactor(_Strict):
    factor_id: str
    category: str
    description: str
    strength: Confidence
    evidence_ids: list[str] = []
    alternative_interpretations: list[str] = []
    caveat: str
    requires_manual_review: bool = False


class ReportWindow(_Strict):
    rank: int = Field(ge=1)
    incident_type: IncidentType
    interval: tuple[float, float]
    participants: list[Participant] = []
    incident: ReportClaim
    timeline: list[ReportClaim] = []          # verified VLM statements (supported / partial / review), in time order
    not_established: list[ReportClaim] = []   # insufficient evidence: stated as an explicit abstention
    factors: list[ReportFactor] = []


class SummaryLine(_Strict):
    text: str
    claim_ids: list[str] = []
    factor_ids: list[str] = []


class ReportImage(_Strict):
    evidence_id: str
    file: str                                 # relative to the clip's output folder; masked frames only
    caption: str


class PlainSentence(_Strict):
    """One plain-language sentence for a non-technical reader, with the verified items it rests on."""
    text: str
    claim_ids: list[str] = []
    factor_ids: list[str] = []
    evidence_ids: list[str] = []


class PlainLanguage(_Strict):
    """Plain-language section (accrecon.plain_language): fixed templates over the verified report, so it adds no
    finding of its own. ai_summary is an optional LLM draft that passed automatic checks (every sentence cites
    verified items); when it is absent or rejected, the template sentences stand alone."""
    headline: str
    what_happened: list[PlainSentence] = []
    not_confirmed: list[PlainSentence] = []
    factors: list[PlainSentence] = []
    certainty_legend: list[str] = []
    cannot_tell: list[str] = []
    glossary: dict[str, str] = {}
    ai_summary: list[PlainSentence] = []
    ai_summary_source: Optional[str] = None   # model and checks, when ai_summary is used
    ai_note: Optional[str] = None             # why there is no AI summary (no key, rejected, disabled)


class FinalReport(_Strict):
    """final_report.json: the machine-readable source of truth for the PDF. Built ONLY from verification.json,
    contributing_factors.json, evidence.json and the clip's metadata: no new analysis."""
    clip_id: str
    schema_version: str = SCHEMA_VERSION
    generated_at: str
    metadata: InputMetadata
    video: dict = {}
    models: dict = {}
    executive_summary: list[SummaryLine] = []
    windows: list[ReportWindow] = []
    windows_not_established: list[ReportClaim] = []   # incident claims without enough evidence
    abstained: bool = False
    abstention_reason: Optional[str] = None
    limitations: list[str] = []
    review_flags: list[str] = []
    omitted_claim_ids: list[str] = []         # unsupported (incl. duplicates): left out of the report on purpose
    evidence: list[EvidenceRecord] = []       # every evidence record the report cites
    images: list[ReportImage] = []
    sources: dict = {}                        # file -> sha256 of the verified inputs
    disclaimer: str
    plain_language: Optional[PlainLanguage] = None


# -------------------------------------------------------------------- manifest
class ManifestRow(_Strict):
    clip_id: str
    source: str
    licence: str
    licence_verified: bool = False
    filename: str
    duration_seconds: Optional[float] = None
    width: Optional[int] = None
    height: Optional[int] = None
    fps: Optional[float] = None
    scene_type: Optional[str] = None
    incident_type: IncidentType
    known_label: Optional[str] = None
    split: Literal["dev", "val", "test", "unassigned"] = "unassigned"
    notes: Optional[str] = None


ALL_ARTIFACT_MODELS = {
    "input_metadata.json": InputMetadata,
    "frame_index.csv (row)": FrameIndexRow,
    "mask_log (row)": MaskLogEntry,
    "detections.json (frame)": DetectionFrame,
    "tracks.json (row)": TrackRecord,
    "collision_analysis.json": CollisionAnalysis,
    "reconstruction.json": ReconstructionSet,
    "evidence.json": EvidenceSet,
    "verification.json": VerificationSet,
    "contributing_factors.json": ContributingFactors,
    "final_report.json": FinalReport,
    "manifest.csv (row)": ManifestRow,
}
