"""Phase 6: the report is built only from verified JSON; the checker catches tampering; uploads are validated."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from accrecon.report_generation import build_final_report, render_pdf, run_phase6
from accrecon.schemas import (ClaimRecord, CollisionAnalysis, ContributingFactor, ContributingFactors, EvidenceRecord,
                              EvidenceSet, FinalReport, IncidentCandidate, InputMetadata, Participant, VerificationSet)

ROOT = Path(__file__).resolve().parents[1]


def _checker():
    spec = importlib.util.spec_from_file_location("check_phase6", ROOT / "scripts" / "check_phase6.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture
def clip(tmp_path):
    """A small verified clip: 1 window; claims of every status; 1 factor; 1 masked evidence image."""
    import cv2
    out = tmp_path / "clip_x"
    (out / "phase4" / "packages" / "rank1").mkdir(parents=True)
    cv2.imwrite(str(out / "phase4/packages/rank1/img_01.jpg"), np.full((60, 80, 3), 128, np.uint8))
    (out / "input_metadata.json").write_text(InputMetadata(clip_id="clip_x", source_video="x.mp4",
                                                           camera_id="CAM1").model_dump_json(), encoding="utf-8")
    ev = [EvidenceRecord(evidence_id="E001", type="signal", timestamp_seconds=1.0, track_ids=["V1", "P1"],
                         observation="contact", measure="contact"),
          EvidenceRecord(evidence_id="E002", type="frame_observation", timestamp_seconds=1.0, frame_id=25,
                         track_ids=["V1", "P1"], observation="frame 25 shows V1, P1",
                         artifact="phase4/packages/rank1/img_01.jpg"),
          EvidenceRecord(evidence_id="E003", type="signal", timestamp_seconds=0.6, track_ids=["V1"],
                         observation="decel", measure="abrupt_deceleration")]
    (out / "evidence.json").write_text(EvidenceSet(clip_id="clip_x", evidence=ev).model_dump_json(), encoding="utf-8")
    cl = lambda i, txt, st, conf, src, e=("E001",): ClaimRecord(
        claim_id=f"C0{i}", claim=txt, status=st, confidence=conf, source=src, candidate_rank=1, time_range=(0.8, 1.4),
        evidence_ids=list(e), caveat="cav", track_ids=["V1", "P1"])
    claims = [cl(1, "P1 may be struck by V1 between 0.80 and 1.40 s.", "supported", "Strong", "rule", ("E001", "E002")),
              cl(2, "the car touches the pedestrian", "partially_supported", "Weak", "vlm", ("E001", "E002")),
              cl(3, "the pedestrian is lying", "insufficient_evidence", "Insufficient", "vlm", ()),
              cl(4, "the car travels at 80 km/h", "unsupported", "Insufficient", "vlm", ())]
    (out / "verification.json").write_text(VerificationSet(clip_id="clip_x", claims=claims, limitations=["lim"])
                                           .model_dump_json(), encoding="utf-8")
    f = ContributingFactor(factor_id="F01", category="pre_event_deceleration", description="V1 appears to slow",
                           strength="Moderate", evidence_ids=["E003"], alternative_interpretations=["a", "b"],
                           caveat="not a cause", candidate_rank=1, claim_id="C01")
    (out / "contributing_factors.json").write_text(ContributingFactors(clip_id="clip_x", factors=[f]).model_dump_json(),
                                                   encoding="utf-8")
    c = IncidentCandidate(incident_type="vehicle_vru", interval=(0.8, 1.4), rank=1,
                          participants=[Participant(id="V1", role="vehicle"), Participant(id="P1", role="pedestrian")])
    (out / "collision_analysis.json").write_text(CollisionAnalysis(clip_id="clip_x", candidates=[c]).model_dump_json(),
                                                 encoding="utf-8")
    return out


def test_report_contains_only_verified_claims_verbatim(clip):
    rep = build_final_report(clip)
    w = rep.windows[0]
    assert w.incident.claim_id == "C01" and w.incident.text == "P1 may be struck by V1 between 0.80 and 1.40 s."
    assert [c.claim_id for c in w.timeline] == ["C02"]
    assert [c.claim_id for c in w.not_established] == ["C03"]          # explicit abstention
    assert rep.omitted_claim_ids == ["C04"]                            # the speed claim never appears
    assert "80 km/h" not in rep.model_dump_json().replace(rep.disclaimer, "")
    assert [f.factor_id for f in w.factors] == ["F01"]
    assert {e.evidence_id for e in rep.evidence} == {"E001", "E002", "E003"}
    assert [i.evidence_id for i in rep.images] == ["E002"]


def test_summary_quotes_claims_only_by_reference(clip):
    rep = build_final_report(clip)
    s = rep.executive_summary[0]
    assert s.claim_ids == ["C01"] and '"P1 may be struck by V1 between 0.80 and 1.40 s."' in s.text
    assert any(x.factor_ids == ["F01"] for x in rep.executive_summary)


def test_clip_without_candidates_abstains(clip):
    (clip / "collision_analysis.json").write_text(CollisionAnalysis(clip_id="clip_x").model_dump_json(), encoding="utf-8")
    (clip / "verification.json").write_text(VerificationSet(clip_id="clip_x").model_dump_json(), encoding="utf-8")
    (clip / "contributing_factors.json").write_text(ContributingFactors(
        clip_id="clip_x", abstained=True, abstention_reason="no candidate").model_dump_json(), encoding="utf-8")
    rep = build_final_report(clip)
    assert not rep.windows and rep.abstained and "No incident candidate" in rep.executive_summary[0].text


def test_pdf_and_checker_pass_on_a_clean_report(clip):
    run_phase6(clip, log=lambda m: None)
    res = _checker().check_clip(clip)
    assert all(v["ok"] for v in res.values()), {k: v for k, v in res.items() if not v["ok"]}


@pytest.mark.parametrize("tamper,check", [
    (lambda r: setattr(r.windows[0].timeline[0], "text", "the car clearly hits the pedestrian"), "claims_copied_verbatim"),
    (lambda r: setattr(r.windows[0].incident, "confidence", "Strong") or setattr(r.windows[0].timeline[0], "confidence",
                                                                                  "Strong"), "claims_copied_verbatim"),
    (lambda r: setattr(r, "omitted_claim_ids", []), "every_claim_accounted_once"),
    (lambda r: setattr(r.windows[0].factors[0], "description", "V1 was speeding"), "factors_copied_verbatim"),
    (lambda r: r.executive_summary.append(type(r.executive_summary[0])(text='Window #1: "V1 ran a red light"')),
     "summary_quotes_only_verified_claims"),
    (lambda r: setattr(r.images[0], "file", "../../data/raw/x.jpg"), "images_masked_and_cited"),
])
def test_checker_catches_tampering(clip, tamper, check):
    run_phase6(clip, log=lambda m: None)
    rep = FinalReport.model_validate_json((clip / "final_report.json").read_text(encoding="utf-8"))
    tamper(rep)
    (clip / "final_report.json").write_text(rep.model_dump_json(), encoding="utf-8")
    assert not _checker().check_clip(clip)[check]["ok"]


def test_checker_catches_ids_lost_in_the_pdf(clip):
    run_phase6(clip, log=lambda m: None)
    rep = FinalReport.model_validate_json((clip / "final_report.json").read_text(encoding="utf-8"))
    rep2 = rep.model_copy(deep=True)
    rep2.windows[0].timeline = []                       # PDF rendered without C02, JSON still lists it
    render_pdf(rep2, clip)
    assert not _checker().check_clip(clip)["pdf_contains_every_statement_verbatim"]["ok"]


def test_checker_detects_stale_report(clip):
    run_phase6(clip, log=lambda m: None)
    p = clip / "verification.json"
    p.write_text(p.read_text(encoding="utf-8").replace('"cav"', '"changed"'), encoding="utf-8")
    assert not _checker().check_clip(clip)["report_up_to_date"]["ok"]


# ------------------------------------------------------------------ uploads (the UI's background job)
def test_upload_validation():
    from accrecon.pipeline import validate_upload
    assert validate_upload("a.mp4", b"x") == []
    assert any("unsupported" in p for p in validate_upload("a.exe", b"x"))
    assert any("empty" in p for p in validate_upload("a.mp4", b""))


def test_create_job_rejects_a_file_that_is_not_a_video(tmp_path, monkeypatch):
    import accrecon.pipeline as pl
    monkeypatch.setattr(pl, "uploads_root", lambda cfg=None: tmp_path / "up")
    monkeypatch.setattr(pl, "jobs_root", lambda cfg=None: tmp_path / "jobs")
    with pytest.raises(ValueError, match="does not open"):
        pl.create_job("fake.mp4", b"not a video at all", {}, start=False)
    assert not list((tmp_path / "up").glob("*"))        # the bad upload is deleted


def test_create_job_writes_status_without_starting(tmp_path, monkeypatch, sample_clip):
    import accrecon.pipeline as pl
    monkeypatch.setattr(pl, "uploads_root", lambda cfg=None: tmp_path / "up")
    monkeypatch.setattr(pl, "jobs_root", lambda cfg=None: tmp_path / "jobs")
    jid = pl.create_job("clip.mp4", Path(sample_clip).read_bytes(),
                        {"label": "My Test!", "camera_id": "C1", "notes": ""}, start=False)
    st = json.loads((tmp_path / "jobs" / jid / "status.json").read_text(encoding="utf-8"))
    assert jid.startswith("upload_") and jid.endswith("_my_test") and st["state"] == "queued"
    assert [s["key"] for s in st["stages"]] == [k for k, _ in pl.STAGES] and st["metadata"]["notes"] is None
