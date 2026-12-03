import pytest

from accrecon.manifest import add_clip, count_by_incident_type, load_manifest, save_manifest


def test_manifest_roundtrip(sample_clip, tmp_path):
    rows = []
    add_clip(rows, sample_clip, "synthetic_001", source="synthetic (generated)", licence="n/a (generated)",
             incident_type="vehicle_vehicle", licence_verified=True, split="dev")
    p = tmp_path / "manifest.csv"
    save_manifest(rows, p)
    back = load_manifest(p)
    assert back == rows
    assert back[0].fps == 25.0
    counts = count_by_incident_type(back)
    assert counts["vehicle_vehicle"] == 1 and counts["vehicle_vru"] == 0 and counts["unclear"] == 0


def test_bad_incident_type(sample_clip):
    with pytest.raises(ValueError):
        add_clip([], sample_clip, "x", source="s", licence="l", incident_type="crash")
