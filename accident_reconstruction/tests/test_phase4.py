"""Phase 4 tests: evidence package, prompts, JSON extraction, grounding/content validation, repair loop, runner.
All with the mock backend or hand-written answers: they test the SOFTWARE, not the VLM's quality."""
import json

import pytest

from accrecon.config import load_config
from accrecon.schemas import ReconstructionSet
from accrecon.vlm_output import extract_json, forbidden_hits, parse_classification, parse_timeline
from accrecon.vlm_prompts import classify_prompt, timeline_prompt


def _pkg(frozen=()):
    return {"clip_id": "c1", "candidate_rank": 1, "rule_incident_type": "vehicle_vru", "rule_status": "candidate",
            "candidate_interval": [1.0, 2.0], "window": [0.8, 2.4],
            "context": {"fps": 25, "frame_size": [1000, 500], "clip_seconds": 4.0, "moving_camera": False,
                        "frozen_spans_s": list(frozen), "cv_note": "CV outputs may be wrong."},
            "participants": [{"id": "P3", "role": "pedestrian", "class": "person", "trajectory": "moving"},
                             {"id": "V9", "role": "vehicle", "class": "car", "trajectory": "moving then stopped"}],
            "objects": [], "visible_track_ids": ["P3", "V9", "V2"],
            "signals": [{"name": "contact", "meaning": "boxes touch", "timestamp_seconds": 1.4, "track_ids": ["P3", "V9"],
                         "value": 1.0}],
            "images": [{"index": i + 1, "file": f"img_{i + 1:02d}.jpg", "kind": "frame", "frame_id": f,
                        "timestamp_seconds": f / 25, "image_size": [500, 250], "scale": 0.5,
                        "track_boxes": {"V9": [100, 100, 300, 200], "P3": [320, 80, 360, 200]}}
                       for i, f in enumerate([20, 30, 35, 40, 50, 60])]}


def _timeline(**kw):
    ev = {"order": 1, "time_range": [1.2, 1.4], "track_ids": ["V9", "P3"], "action": "V9 appears to reach P3",
          "evidence_images": [3], "kind": "observation", "confidence": "Moderate", "uncertainty_note": None}
    ev.update(kw)
    return json.dumps({"time_range": [0.8, 2.4], "events": [ev], "uncertainty_notes": []})


def test_extract_json_handles_fences_prose_and_braces_in_strings():
    assert extract_json('Sure!\n```json\n{"a": {"b": "x}y"}}\n```\nDone.') == {"a": {"b": "x}y"}}
    with pytest.raises(ValueError):
        extract_json("no json here")
    with pytest.raises(ValueError):
        extract_json('{"a": 1')


def test_forbidden_content_is_caught_and_benign_wording_is_not():
    assert "speed_in_units" in forbidden_hits("the car travels at 80 km/h")
    assert "distance_in_metres" in forbidden_hits("stops 5 m later")
    assert "fault" in forbidden_hits("the driver is at fault")
    assert "injury" in forbidden_hits("the pedestrian is injured")
    assert "attention" in forbidden_hits("the driver was distracted")
    assert "intent" in forbidden_hits("he deliberately turned")
    for ok in ("frame 165 at t=5.41s shows P1 lying on the road", "V13 appears to move left-to-right",
               "IMG 3 | frame 35", "the person seems to fall and remains down"):
        assert forbidden_hits(ok) == [], ok


def test_grounded_timeline_passes():
    out, errors, warnings = parse_timeline(_timeline(), _pkg())
    assert out is not None and errors == [] and warnings == []


@pytest.mark.parametrize("kw,needle", [
    ({"track_ids": ["V999"]}, "unknown track id"),
    ({"evidence_images": [9]}, "not provided"),
    ({"time_range": [3.5, 3.9]}, "outside the window"),
    ({"action": "V9 hits P3 at 50 km/h"}, "forbidden content (speed_in_units)"),
    ({"uncertainty_note": "P3 is probably injured"}, "forbidden content (injury)"),
])
def test_grounding_errors(kw, needle):
    _, errors, _ = parse_timeline(_timeline(**kw), _pkg())
    assert any(needle in e for e in errors), errors


def test_grounding_warnings():
    _, e, w = parse_timeline(_timeline(action="V9 stops because P3 is in front"), _pkg())
    assert not e and any("causal wording" in x for x in w)
    _, e, w = parse_timeline(_timeline(evidence_images=[6]), _pkg())           # cited image (frame 60) outside its time range
    assert any("none of the cited frames" in x for x in w)


def test_cited_boxes_are_cross_checked_against_tracks():
    pkg = _pkg()
    good = json.loads(_timeline())
    # V9 track box (100,100,300,200) in an image scaled 0.5 to 500x250 -> 0-1000 coords (100,200,300,400)
    good["boxes"] = [{"track_id": "V9", "image": 3, "bbox_2d": [100, 200, 300, 400]}]
    _, _, w = parse_timeline(json.dumps(good), pkg)
    assert not any("box" in x for x in w)
    good["boxes"] = [{"track_id": "V9", "image": 3, "bbox_2d": [700, 700, 900, 900]}]
    _, _, w = parse_timeline(json.dumps(good), pkg)
    assert any("does not match the track box" in x for x in w)


def test_classification_validation():
    out, e, _ = parse_classification('{"incident_type": "vehicle_vru", "confidence": "Weak", "evidence_images": [3], '
                                     '"reason": "appears to touch"}', _pkg())
    assert out.incident_type == "vehicle_vru" and not e
    out, e, _ = parse_classification('{"incident_type": "crash", "confidence": "Weak"}', _pkg())
    assert out is None and e


def test_prompts_carry_ids_frames_rules_and_freeze_warning():
    p = classify_prompt(_pkg(frozen=[(1.1, 1.5)]))
    for s in ("V9", "P3", "frame 35", "no_incident", "unclear", "legal fault", "freezes"):
        assert s in p, s
    assert "boxes" in timeline_prompt(_pkg(), "vehicle_vru")


class _Scripted:
    """Backend that answers from a list (per task), to test the repair loop."""
    name, model_repo, model_revision = "scripted", "scripted", None

    def __init__(self, answers):
        self.answers, self.prompts = answers, []

    def generate(self, images, prompt, pkg, task):
        self.prompts.append((task, prompt))
        return self.answers[task].pop(0)


def _write_pkg(tmp_path, pkg):
    d = tmp_path / "clip" / "phase4" / "packages" / "rank1"
    d.mkdir(parents=True)
    (d / "package.json").write_text(json.dumps(pkg))
    return d


CLS = '{"incident_type": "vehicle_vru", "confidence": "Moderate", "evidence_images": [3], "reason": "seems to touch"}'


def test_repair_loop_fixes_an_ungrounded_answer(tmp_path):
    from accrecon.phase4 import reconstruct_package
    d = _write_pkg(tmp_path, _pkg())
    b = _Scripted({"classify": [CLS], "timeline": [_timeline(track_ids=["V999"])], "repair1_timeline": [_timeline()]})
    rec, rep = reconstruct_package(d, load_config(), b, log=lambda m: None)
    assert len(rec.events) == 1 and rec.validation_issues == [] and rep["calls"] == 3
    assert any("unknown track id" in p for t, p in b.prompts if t == "repair1_timeline")   # errors fed back
    assert any("Return JSON exactly in this shape" in p for t, p in b.prompts if t == "repair1_timeline")  # shape repeated


def test_unrepaired_bad_event_is_dropped_and_flagged(tmp_path):
    from accrecon.phase4 import reconstruct_package
    pkg = _pkg()
    d = _write_pkg(tmp_path, pkg)
    two = json.loads(_timeline())
    two["events"].append({**two["events"][0], "order": 2, "action": "the driver was distracted"})
    bad = json.dumps(two)
    b = _Scripted({"classify": [CLS], "timeline": [bad], "repair1_timeline": [bad], "repair2_timeline": [bad]})
    rec, rep = reconstruct_package(d, load_config(), b, log=lambda m: None)
    assert [e.order for e in rec.events] == [1] and rep["events_dropped"] == 1
    assert rec.requires_manual_review and any("attention" in i for i in rec.validation_issues)


def test_type_disagreement_is_flagged(tmp_path):
    from accrecon.phase4 import reconstruct_package
    d = _write_pkg(tmp_path, _pkg())
    cls = CLS.replace("vehicle_vru", "no_incident")
    b = _Scripted({"classify": [cls], "timeline": [_timeline()]})
    rec, _ = reconstruct_package(d, load_config(), b, log=lambda m: None)
    assert rec.vlm_incident_type.value == "no_incident" and rec.type_disagreement_flag and rec.requires_manual_review
    assert any("no_incident" in p for t, p in b.prompts if t == "timeline")          # type-specific step 2


def test_qwen_content_puts_images_before_text():
    from accrecon.vlm_backends import build_content
    c = build_content(["a.jpg", "b.jpg"], "prompt")
    assert [x["type"] for x in c] == ["image", "image", "text"] and c[-1]["text"] == "prompt"


def test_build_and_run_phase4_end_to_end_on_synthetic(sample_clip, tmp_path):
    """Phase 1-2 on the synthetic clip, a hand-made Phase 3 candidate, then package + mock run."""
    import cv2
    from accrecon.phase1 import run_phase1
    from accrecon.phase2 import run_phase2
    from accrecon.phase4 import build_phase4, run_phase4
    from accrecon.schemas import (CollisionAnalysis, IncidentCandidate, IncidentType, Participant, ParticipantRole,
                                  Signal)
    from accrecon.tracking import read_tracks
    from accrecon.vlm_backends import MockBackend
    from test_tracking import ColourYOLO, NoDetector
    cfg = load_config()
    run_phase1(sample_clip, "synthetic_001", cfg, tmp_path, detectors=[NoDetector()], log=lambda m: None)
    run_phase2(sample_clip, "synthetic_001", cfg, tmp_path, model=ColourYOLO(), log=lambda m: None)
    out = tmp_path / "synthetic_001"
    ids = sorted({r.track_id for r in read_tracks(out / "tracks.json")})[:2]
    (out / "phase3").mkdir(exist_ok=True)
    (out / "phase3" / "summary.json").write_text(json.dumps({"moving_camera": False, "frozen_spans_s": []}))
    cand = IncidentCandidate(incident_type=IncidentType.vehicle_vehicle, interval=(2.6, 3.4),
                             participants=[Participant(id=i, role=ParticipantRole.vehicle) for i in ids],
                             signals=[Signal(name="contact", timestamp_seconds=3.0, track_ids=ids)],
                             selected_frames=list(range(50, 100, 3)), score=3.5, rank=1)
    (out / "collision_analysis.json").write_text(CollisionAnalysis(clip_id="synthetic_001", candidates=[cand]).model_dump_json())
    dirs = build_phase4(out, cfg)
    pkg = json.loads((dirs[0] / "package.json").read_text())
    assert 0 < len(pkg["images"]) <= cfg.vlm["max_frames"]
    assert all((dirs[0] / im["file"]).exists() for im in pkg["images"])
    assert set(ids) <= set(pkg["visible_track_ids"]) and (out / "phase4" / "preview.html").exists()
    im0 = cv2.imread(str(dirs[0] / pkg["images"][0]["file"]))
    assert max(im0.shape[:2]) <= cfg.vlm["image_long_side"]
    rs = run_phase4(out, cfg, MockBackend(), log=lambda m: None)
    again = ReconstructionSet.model_validate_json((out / "reconstruction.json").read_text())
    assert again.reconstructions[0].backend == "mock" and rs.reconstructions[0].events
    for f in ("validation.json", "error_sheet.csv", "transcripts/rank1.json"):
        assert (out / "phase4" / f).exists()


def test_image_numbers_are_mapped_to_frame_ids():
    out, errors, _ = parse_timeline(_timeline(evidence_images=[3, 4]), _pkg())
    assert not errors and out.events[0].evidence_frame_ids == [35, 40]
    cls, e, _ = parse_classification('{"incident_type": "vehicle_vru", "confidence": "Weak", "evidence_images": [1, 6]}', _pkg())
    assert not e and cls.evidence_frame_ids == [20, 60]
    _, e, _ = parse_classification('{"incident_type": "vehicle_vru", "confidence": "Weak", "evidence_images": [7]}', _pkg())
    assert any("image 7" in x for x in e)


def test_empty_timeline_is_fine_for_no_incident_but_flagged_for_an_incident(tmp_path):
    from accrecon.phase4 import reconstruct_package
    empty = json.dumps({"time_range": [0.8, 2.4], "events": [], "uncertainty_notes": ["no contact visible"]})
    d = _write_pkg(tmp_path, _pkg())
    rec, _ = reconstruct_package(d, load_config(), _Scripted({"classify": [CLS.replace("vehicle_vru", "no_incident")],
                                                               "timeline": [empty]}), log=lambda m: None)
    assert rec.events == [] and not any("no events" in i for i in rec.validation_issues)
    d2 = _write_pkg(tmp_path / "b", _pkg())
    b2 = _Scripted({"classify": [CLS], "timeline": [empty], "repair1_timeline": [empty], "repair2_timeline": [empty]})
    rec2, _ = reconstruct_package(d2, load_config(), b2, log=lambda m: None)
    assert any("events list is empty" in p for t, p in b2.prompts if t == "repair1_timeline")   # repair asked
    assert any("no events" in i for i in rec2.validation_issues) and rec2.requires_manual_review


# ------------------------------------------------------------------ audit fixes (2026-12-05)
def test_new_grounding_warnings():
    # P3 is not in IMG 1 (frame 20 has V9 and P3 boxes -> make an ID that is absent: V2)
    _, e, w = parse_timeline(_timeline(track_ids=["V2"]), _pkg())
    assert not e and any("not visible in any cited image" in x for x in w)
    _, _, w = parse_timeline(_timeline(time_range=[0.8, 2.4]), _pkg())            # whole window
    assert any("covers most of the window" in x for x in w)
    two = json.loads(_timeline())
    two["events"].append({**two["events"][0], "order": 2})
    _, _, w = parse_timeline(json.dumps(two), _pkg())
    assert any("duplicate of event 1" in x for x in w)


def test_grounding_warning_requires_manual_review(tmp_path):
    from accrecon.phase4 import reconstruct_package
    d = _write_pkg(tmp_path, _pkg())
    rec, _ = reconstruct_package(d, load_config(), _Scripted({"classify": [CLS], "timeline": [_timeline(time_range=[0.8, 2.4])]}),
                                 log=lambda m: None)
    assert rec.events and not rec.validation_issues and rec.requires_manual_review


def test_mock_run_cannot_overwrite_real_results_and_replay_reproduces_them(tmp_path):
    from accrecon.phase4 import run_phase4
    from accrecon.vlm_backends import MockBackend, ReplayBackend
    d = _write_pkg(tmp_path, _pkg())
    out = d.parent.parent.parent
    b = _Scripted({"classify": [CLS], "timeline": [_timeline()]})
    b.name, b.model_repo, b.model_revision = "qwen", "Qwen/Qwen3-VL-4B-Instruct", "abc123"
    first = run_phase4(out, load_config(), b, log=lambda m: None)
    with pytest.raises(RuntimeError):
        run_phase4(out, load_config(), MockBackend(), log=lambda m: None)
    again = run_phase4(out, load_config(), ReplayBackend(out), log=lambda m: None, force=True)
    assert again.reconstructions[0].events == first.reconstructions[0].events
    assert again.reconstructions[0].backend == "qwen" and again.reconstructions[0].model_revision == "abc123"


def test_no_candidate_clip_records_that_no_model_was_used(tmp_path):
    from accrecon.phase4 import run_phase4
    from accrecon.vlm_backends import MockBackend
    out = tmp_path / "clip"
    (out / "phase4" / "packages").mkdir(parents=True)
    rs = run_phase4(out, load_config(), MockBackend(), log=lambda m: None)
    v = json.loads((out / "phase4" / "validation.json").read_text())
    assert rs.reconstructions == [] and v["backend"].startswith("none") and v["model_repo"] is None


def test_repair_of_cut_off_answer_asks_for_shorter_compact_json():
    from accrecon.vlm_prompts import RULES, repair_prompt
    p = repair_prompt('{"events": [', ["invalid JSON or shape: unterminated JSON object"], "timeline",
                      'x Return JSON exactly in this shape:\n{"a": 1}')
    assert "CUT OFF" in p and "at most 3 boxes" in p and '{"a": 1}' in p
    assert "CUT OFF" not in repair_prompt("{}", ["event 1: unknown track id(s) ['V9']"], "timeline")
    assert "compact JSON" in RULES
