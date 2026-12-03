import pytest
from pydantic import ValidationError

from accrecon import schemas as s


def test_context_examples_validate():
    s.DetectionFrame.model_validate({"frame_id": 42, "timestamp_seconds": 8.4, "detections": [
        {"class": "car", "confidence": 0.91, "bbox_xyxy": [120, 85, 340, 270]}]})
    s.TrackRecord.model_validate({"track_id": "V12", "frame_id": 42, "timestamp_seconds": 8.4, "class": "car",
                                  "bbox_xyxy": [120, 85, 340, 270], "center_xy": [230, 177.5]})
    s.EvidenceRecord.model_validate({"evidence_id": "E014", "type": "frame_observation", "timestamp_seconds": 8.4,
                                     "frame_id": 42, "track_ids": ["V12", "V07"],
                                     "observation": "V12 and V07 are close near the junction.",
                                     "artifact": "anonymized_frame_0042.jpg"})
    s.ClaimRecord.model_validate({"claim_id": "C03", "claim": "V12 appears to change direction near the incident.",
                                  "evidence_ids": ["E014", "E015"], "confidence": "Moderate",
                                  "status": "partially_supported", "caveat": "The reason for the maneuver is not visible."})
    s.IncidentCandidate.model_validate({"incident_type": "vehicle_vru", "interval": [8.2, 9.6],
                                        "participants": [{"id": "V12", "role": "vehicle"}, {"id": "P3", "role": "pedestrian"}],
                                        "objects": [{"id": "O1", "label": "barrier", "bbox_xyxy": [0, 0, 0, 0]}],
                                        "signals": [], "status": "candidate"})


def test_detection_serializes_with_class_alias():
    d = s.Detection.model_validate({"class": "car", "confidence": 0.5, "bbox_xyxy": [0, 0, 1, 1]})
    assert d.model_dump(by_alias=True)["class"] == "car"


@pytest.mark.parametrize("bad", ["X1", "v12", "12", "V"])
def test_bad_track_id(bad):
    with pytest.raises(ValidationError):
        s.Participant(id=bad, role="vehicle")


def test_bad_bbox_and_interval():
    with pytest.raises(ValidationError):
        s.Detection.model_validate({"class": "car", "confidence": 0.5, "bbox_xyxy": [10, 0, 5, 1]})
    with pytest.raises(ValidationError):
        s.IncidentCandidate(incident_type="vehicle_vehicle", interval=(5, 2))


def test_unknown_status_and_confidence_rejected():
    with pytest.raises(ValidationError):
        s.ClaimRecord(claim_id="C01", claim="x", confidence="VeryHigh", status="supported")
    with pytest.raises(ValidationError):
        s.ClaimRecord(claim_id="C01", claim="x", confidence="Strong", status="proven")


def test_object_ids_must_be_O():
    with pytest.raises(ValidationError):
        s.StaticObject(id="V1", label="pole", bbox_xyxy=(0, 0, 1, 1))


def test_extra_fields_forbidden():
    with pytest.raises(ValidationError):
        s.InputMetadata(clip_id="c", source_video="v.mp4", driver_speed_kmh=80)
