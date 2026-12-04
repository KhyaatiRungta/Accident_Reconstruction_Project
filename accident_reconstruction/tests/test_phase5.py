"""Phase 5: evidence index, deterministic claim verification, contributing factors (synthetic tracks, no video)."""
import pytest

from accrecon.candidates import kinematics, settings
from accrecon.factors import ALLOWED, FORBIDDEN_CATEGORIES, analyse_factors
from accrecon.schemas import (ClaimStatus, CollisionAnalysis, Confidence, IncidentCandidate, Participant, Signal,
                              TrackRecord, VerificationSet, EvidenceSet, ContributingFactors)
from accrecon.verification import (Context, Registry, classify_claim, forbidden_type, make_claim, measure_motion,
                                   verify_claim)

FPS = 25.0


def _track(tid, cls, boxes):
    """boxes: list of (t, x1, y1, x2, y2)"""
    out = []
    for t, x1, y1, x2, y2 in boxes:
        f = round(t * FPS)
        out.append(TrackRecord(track_id=tid, frame_id=f, timestamp_seconds=round(f / FPS, 3), cls=cls,
                               bbox_xyxy=(x1, y1, x2, y2), center_xy=((x1 + x2) / 2, (y1 + y2) / 2)))
    return out


def scene(frozen=(), moving_camera=False, signals=None):
    """V1 drives left->right; P1 walks down the image, is touched at t=2.0 and lies down (wide box) from 2.2 s;
    V2 is parked all the time; P1 never leaves the frame."""
    recs = []
    recs += _track("V1", "car", [(i / FPS, 100 + 8 * i, 300, 200 + 8 * i, 380) for i in range(0, 50)]
                   + [(i / FPS, 500, 300, 600, 380) for i in range(50, 100)])                  # stops at 2 s
    recs += _track("P1", "person", [(i / FPS, 560, 150 + 4 * i, 590, 230 + 4 * i) for i in range(0, 50)]
                   + [(i / FPS, 540, 360, 630, 395) for i in range(55, 100)])                   # lying afterwards
    recs += _track("V2", "car", [(i / FPS, 900, 500, 1000, 580) for i in range(0, 100)])
    s = settings({})
    kin = kinematics(recs, FPS, s["kinematics"])
    sig = signals if signals is not None else [
        Signal(name="contact", timestamp_seconds=2.0, track_ids=["V1", "P1"], value=1.2, threshold=0.3),
        Signal(name="aspect_change", timestamp_seconds=2.3, track_ids=["P1"], value=2.5, threshold=1.3),
        Signal(name="stays_down", timestamp_seconds=2.5, track_ids=["P1"]),
        Signal(name="abrupt_deceleration", timestamp_seconds=2.05, track_ids=["V1"], value=0.1, threshold=0.5),
        Signal(name="direction_change", timestamp_seconds=1.6, track_ids=["V1"], value=40.0, threshold=30.0),
    ]
    return Context(clip_id="syn", clip_s=4.0, fps=FPS, frame_size=(1280, 720), kin=kin, signals=sig,
                   frozen=list(frozen), moving_camera=moving_camera, track_ids={r.track_id for r in recs},
                   kc=s["kinematics"],
                   images={(1, 40): {"file": "img.jpg", "track_boxes": {"V1": [0, 0, 1, 1], "P1": [0, 0, 1, 1]},
                                     "t": 1.6}})


def check(ctx, text, ids, tr, frames=()):
    reg = Registry()
    ctype, v = verify_claim(reg, ctx, text, ids, tr, 1, frames=list(frames))
    return ctype, v, reg


# ------------------------------------------------------------------ classification
@pytest.mark.parametrize("text,ids,expect", [
    ("V1 travels at 50 km/h", ["V1"], "speed"),
    ("V1 is speeding", ["V1"], "speed"),
    ("V1 moves quickly", ["V1"], "speed"),
    ("the driver seems distracted", ["V1"], "driver_state"),
    ("V1 intentionally hits P1", ["V1", "P1"], "intent"),
    ("V1 failed to yield to P1", ["V1", "P1"], "responsibility"),
    ("V1 is at fault", ["V1"], "responsibility"),
    ("P1 is injured", ["P1"], "injury"),
    ("V1 appears to hit P1", ["V1", "P1"], "pedestrian_struck"),
    ("V1 and V2 appear to collide", ["V1", "V2"], "collision"),
    ("P1 appears to be knocked down", ["P1"], "pedestrian_struck"),
    ("P1 appears to fall", ["P1"], "fall_or_rollover"),
    ("V1 appears to be moving forward on the road", ["V1"], "movement"),
    ("V1 appears to slow down", ["V1"], "stopping"),
    ("V2 remains stationary", ["V2"], "stopping"),
    ("V1 appears to turn left", ["V1"], "direction_change"),
    ("V1 appears to change lanes", ["V1"], "lane_change"),
    ("P1 appears to move out of the frame", ["P1"], "leaves_view"),
    ("a dark vehicle is visible", ["V1"], "other"),
])
def test_classify_claim(text, ids, expect):
    assert classify_claim(text, ids) == expect


def test_harmless_words_are_not_forbidden():
    for t in ["V1 moves forward on the road", "P1 walks across", "the car stops near the curb", "V1 turns right"]:
        assert forbidden_type(t) is None, t


# ------------------------------------------------------------------ claim checks (the gate)
@pytest.mark.parametrize("text,ids", [("V1 hits P1 at 60 km/h", ["V1", "P1"]), ("the driver was drunk", ["V1"]),
                                      ("P1 is to blame", ["P1"]), ("P1 was killed", ["P1"]),
                                      ("V1 deliberately swerves", ["V1"])])
def test_forbidden_claims_always_unsupported(text, ids):
    _, v, _ = check(scene(), text, ids, (1.5, 2.5))
    assert v.status == ClaimStatus.unsupported and v.caveat


def test_invalid_references_rejected():
    _, v, _ = check(scene(), "V99 hits P1", ["V99", "P1"], (1.5, 2.5))
    assert v.status == ClaimStatus.unsupported and "unknown" in v.checks[0]
    _, v, _ = check(scene(), "V1 stops", ["V1"], (8.0, 9.0))
    assert v.status == ClaimStatus.unsupported and "outside the video" in v.checks[0]


def test_pedestrian_struck_needs_contact_and_state_change():
    _, v, _ = check(scene(), "V1 appears to hit P1", ["V1", "P1"], (1.8, 2.4))
    assert v.status == ClaimStatus.supported and v.kinds >= 2
    no_state = [s for s in scene().signals if s.name == "contact"]
    _, v, _ = check(scene(signals=no_state), "V1 appears to hit P1", ["V1", "P1"], (1.8, 2.4))
    assert v.status == ClaimStatus.partially_supported and "proximity alone" in v.caveat
    _, v, _ = check(scene(signals=[]), "V1 appears to hit P1", ["V1", "P1"], (1.8, 2.4))
    assert v.status == ClaimStatus.insufficient_evidence


def test_collision_between_unrelated_users_not_supported():
    _, v, _ = check(scene(), "V1 and V2 collide", ["V1", "V2"], (1.8, 2.4))
    assert v.status in (ClaimStatus.insufficient_evidence, ClaimStatus.partially_supported)
    assert v.status != ClaimStatus.supported


def test_frozen_footage_downgrades_contact_claims():
    _, v, _ = check(scene(frozen=[(1.9, 2.1)]), "V1 appears to hit P1", ["V1", "P1"], (1.8, 2.4))
    assert v.status == ClaimStatus.partially_supported and v.review and "frozen" in v.caveat


def test_knocked_down_needs_a_down_signal():
    sig = [s for s in scene().signals if s.name != "aspect_change" and s.name != "stays_down"]
    _, v, _ = check(scene(signals=sig), "P1 is knocked down", ["P1"], (2.0, 2.6))
    assert v.status != ClaimStatus.supported


def test_movement_contradicted_by_stationary_track():
    _, v, reg = check(scene(), "V2 appears to be moving forward", ["V2"], (0.5, 3.5))
    assert v.status == ClaimStatus.unsupported and v.contra
    assert reg.get(v.contra[0]).measure == "motion_state"


def test_movement_that_hides_a_fall_is_flagged():
    _, v, _ = check(scene(), "P1 appears to be walking", ["P1"], (0.5, 3.5))
    assert v.status == ClaimStatus.partially_supported and v.review


def test_stopping_supported_and_contradicted():
    _, v, _ = check(scene(), "V1 appears to stop", ["V1"], (1.6, 2.6))
    assert v.status == ClaimStatus.supported
    _, v, _ = check(scene(signals=[]), "V1 appears to stop", ["V1"], (0.3, 1.5))
    assert v.status == ClaimStatus.unsupported


def test_stationary_claim():
    _, v, _ = check(scene(), "V2 remains stationary", ["V2"], (0.5, 3.5))
    assert v.status == ClaimStatus.supported


def test_lane_change_never_fully_supported():
    _, v, _ = check(scene(), "V1 changes lanes", ["V1"], (0.5, 1.9))
    assert v.status in (ClaimStatus.partially_supported, ClaimStatus.insufficient_evidence)
    assert "lane" in v.caveat.lower()


def test_leaves_view_contradicted_when_found_lying():
    sig = scene().signals + [Signal(name="redetected_lying", timestamp_seconds=2.5, track_ids=["P1"])]
    _, v, _ = check(scene(signals=sig), "P1 moves out of the frame", ["P1"], (1.5, 4.0))
    assert v.status == ClaimStatus.unsupported


def test_unseen_ids_in_cited_images_weaken_claims():
    ctx = scene()
    ctx.images[(1, 40)]["track_boxes"] = {"V2": [0, 0, 1, 1]}
    _, v, _ = check(ctx, "V1 appears to stop", ["V1"], (1.6, 2.6), frames=[40])
    assert v.status == ClaimStatus.partially_supported and v.review


def test_vlm_only_description_is_at_most_weak():
    ctx = scene()
    reg = Registry()
    ctype, v = verify_claim(reg, ctx, "a dark vehicle is visible", ["V1"], (1.5, 1.7), 1, frames=[40])
    cl = make_claim(1, "a dark vehicle is visible", ctype, v, ctx, "vlm", 1, (1.5, 1.7), ["V1"], vlm_only=True)
    assert cl.status == ClaimStatus.partially_supported and cl.confidence == Confidence.Weak


def test_confidence_from_evidence_not_model():
    ctx = scene()
    _, v, _ = check(ctx, "V1 appears to hit P1", ["V1", "P1"], (1.8, 2.4))
    assert make_claim(1, "x", "pedestrian_struck", v, ctx, "rule", 1, (1.8, 2.4), ["V1", "P1"], False).confidence \
        == Confidence.Strong
    assert make_claim(1, "x", "pedestrian_struck", v, ctx, "vlm", 1, (1.8, 2.4), ["V1", "P1"], False).confidence \
        == Confidence.Moderate                                  # VLM wording: never Strong
    ctx2 = scene(moving_camera=True)
    _, v2, _ = check(ctx2, "V1 appears to hit P1", ["V1", "P1"], (1.8, 2.4))
    assert make_claim(1, "x", "pedestrian_struck", v2, ctx2, "rule", 1, (1.8, 2.4), ["V1", "P1"], False).confidence \
        != Confidence.Strong


def test_evidence_ids_resolve_and_are_typed():
    _, v, reg = check(scene(), "V1 appears to hit P1", ["V1", "P1"], (1.8, 2.4))
    for eid in v.support:
        r = reg.get(eid)
        assert r is not None and r.type in ("signal", "track_measurement", "frame_observation", "video_quality")
    assert len({r.evidence_id for r in reg.records}) == len(reg.records)


def test_motion_measure_is_image_space():
    m = measure_motion(scene(), "V1", 0.2, 1.8)
    assert m.state == "moving" and m.vmed > 0.6
    assert measure_motion(scene(), "V2", 0.2, 3.5).state == "stationary"


# ------------------------------------------------------------------ factors and abstention
def _analysis(ctype="vehicle_vru", parts=(("V1", "vehicle"), ("P1", "pedestrian")), signals=None):
    ctx = scene()
    c = IncidentCandidate(incident_type=ctype, interval=(1.5, 2.8), rank=1,
                          participants=[Participant(id=i, role=r) for i, r in parts],
                          signals=signals if signals is not None else [s for s in ctx.signals])
    return ctx, CollisionAnalysis(clip_id="syn", candidates=[c])


def _claims(ctx, ca):
    reg, claims, info = Registry(), [], {"incident_claims": {}}
    for i, c in enumerate(ca.candidates, 1):
        ctype, v = verify_claim(reg, ctx, "incident", [p.id for p in c.participants], c.interval, c.rank,
                                claim_type="pedestrian_struck" if c.incident_type.value == "vehicle_vru" else "collision")
        claims.append(make_claim(i, "incident", ctype, v, ctx, "rule", c.rank, c.interval, [], False))
        info["incident_claims"][c.rank] = claims[-1].claim_id
    return reg, claims, info


def test_factors_are_evidence_backed_possibilities():
    ctx, ca = _analysis()
    reg, claims, info = _claims(ctx, ca)
    cf = analyse_factors("syn", reg, ctx, ca, claims, info, [])
    assert not cf.abstained and cf.factors
    ids = {r.evidence_id for r in reg.records}
    for f in cf.factors:
        assert f.category in ALLOWED and f.category not in FORBIDDEN_CATEGORIES
        assert f.evidence_ids and set(f.evidence_ids) <= ids
        assert f.alternative_interpretations and "not a cause" in f.caveat
        assert f.strength != Confidence.Strong
        assert forbidden_type(f.description) is None
    cats = [f.category for f in cf.factors]
    assert "pre_event_direction_change" in cats             # V1's 40 deg turn 0.4 s before the contact
    assert not any(f.category == "pre_event_deceleration" for f in cf.factors)   # V1 brakes AFTER contact


def test_reversal_artefact_is_not_a_factor():
    sig = [s if s.name != "direction_change" else Signal(name="direction_change", timestamp_seconds=1.6,
                                                         track_ids=["V1"], value=178.0, threshold=30.0)
           for s in scene().signals]
    ctx, ca = _analysis(signals=sig)
    ctx.signals = sig
    reg, claims, info = _claims(ctx, ca)
    cf = analyse_factors("syn", reg, ctx, ca, claims, info, [])
    assert "pre_event_direction_change" not in [f.category for f in cf.factors]


def test_abstains_without_candidates_or_verified_incident():
    ctx = scene(signals=[])
    cf = analyse_factors("syn", Registry(), ctx, CollisionAnalysis(clip_id="syn"), [], {"incident_claims": {}}, [])
    assert cf.abstained and cf.factors == [] and "no candidate" in cf.abstention_reason
    ctx, ca = _analysis(signals=[])
    ctx.signals = []
    reg, claims, info = _claims(ctx, ca)
    cf = analyse_factors("syn", reg, ctx, ca, claims, info, [])
    assert cf.abstained and "abstains" in cf.abstention_reason


def test_output_models_roundtrip():
    ctx, ca = _analysis()
    reg, claims, info = _claims(ctx, ca)
    cf = analyse_factors("syn", reg, ctx, ca, claims, info, ["x"])
    for model, obj in [(EvidenceSet, EvidenceSet(clip_id="syn", evidence=reg.records)),
                       (VerificationSet, VerificationSet(clip_id="syn", claims=claims)), (ContributingFactors, cf)]:
        assert model.model_validate_json(obj.model_dump_json()) == obj


# ------------------------------------------------------------------ compound statements (Qwen3-VL-8B style)
def test_compound_statement_checks_each_clause_with_its_own_ids():
    from accrecon.verification import verify_statement
    ctx = scene()
    # V1 moves, V2 is parked: both halves true -> not contradicted
    _, v = verify_statement(Registry(), ctx, "A car (V1) is moving forward while a vehicle (V2) is stationary",
                            ["V1", "V2"], (0.3, 1.8), 1)
    assert v.status == ClaimStatus.supported
    # one false half makes the statement false
    _, v = verify_statement(Registry(), ctx, "A car (V1) is moving forward while a vehicle (V2) is moving too",
                            ["V1", "V2"], (0.3, 1.8), 1)
    assert v.status == ClaimStatus.unsupported and v.contra


def test_descriptive_clause_does_not_weaken_a_checked_one():
    from accrecon.verification import verify_statement
    _, v = verify_statement(Registry(), scene(), "V1 is moving across the road. V1 is a white car.", ["V1"],
                            (0.3, 1.8), 1)
    assert v.status == ClaimStatus.supported


def test_no_longer_visible_is_not_leaving_the_frame():
    assert classify_claim("The pedestrian (P1) is no longer visible", ["P1"]) == "other"


def test_behaviour_at_the_contact_is_not_a_pre_event_factor():
    sig = [s if s.name != "direction_change" else Signal(name="direction_change", timestamp_seconds=1.92,
                                                         track_ids=["V1"], value=40.0, threshold=30.0)
           for s in scene().signals]
    ctx, ca = _analysis(signals=sig)
    ctx.signals = sig
    reg, claims, info = _claims(ctx, ca)
    cf = analyse_factors("syn", reg, ctx, ca, claims, info, [])
    assert "pre_event_direction_change" not in [f.category for f in cf.factors]   # 0.08 s before: it IS the contact
