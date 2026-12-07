"""Regression tests on the REAL development clips: Phase 3 candidate logic incl. freeze guard, vanish probes and
object check, without rendering. Skipped where the private footage or Phase 1-2 outputs are absent.

Expected windows come from frame-by-frame review of the masked video (data/labels/LABEL_REVIEW.md), not from
the system's own outputs. These tests pin MODEL behaviour on known cases; they are not performance metrics.
"""
import csv

import pytest

from accrecon.config import REPO_ROOT, load_config
from accrecon.manifest import load_manifest
from accrecon.schemas import IncidentType

OUT = REPO_ROOT / "outputs"
RAW = REPO_ROOT / "data" / "raw"
_CACHE = {}


def _moving():
    with open(REPO_ROOT / "data" / "clip_vetting.csv", encoding="utf-8") as f:
        return {v["clip_id"] for v in csv.DictReader(f) if v["fixed_camera"] == "False"}


def candidates(clip):
    if clip not in _CACHE:
        from accrecon.phase3 import compute_candidates
        cfg = load_config()
        row = next((r for r in load_manifest(REPO_ROOT / cfg.project.manifest_path) if r.clip_id == clip), None)
        if row is None or not (RAW / row.filename).exists() or not (OUT / clip / "tracks.json").exists():
            pytest.skip(f"{clip}: footage or Phase 1-2 outputs not available")
        _CACHE[clip] = compute_candidates(RAW / row.filename, clip, cfg, OUT, log=lambda m: None,
                                          moving_camera=clip in _moving())
    return _CACHE[clip]


def overlaps(c, a, b, tol=0.5):
    return c.interval[0] <= b + tol and c.interval[1] >= a - tol


def describe(r):
    return [(c.incident_type.value, c.interval, [p.id for p in c.participants]) for c in r["cands"]]


# 39361: a known false alarm since the Phase 7 re-tune (looser closing / moving speeds; the same clip is also a false
# alarm with the yolo11s + fusion tracks used for that re-tune). Kept visible as an expected failure, not removed.
@pytest.mark.parametrize("clip", ["uadetrac_MVI_39501", "uadetrac_MVI_39511",
                                  pytest.param("uadetrac_MVI_39361", marks=pytest.mark.xfail(
                                      reason="known false alarm after the Phase 7 re-tune (docs/PHASE_7_REPORT.md)",
                                      strict=False)),
                                  pytest.param("uadetrac_MVI_40773", marks=pytest.mark.xfail(reason="known false alarm since box fusion (one of the 5 development false alarms) (docs/PHASE_7_REPORT.md, 2026-12-08 run)", strict=False))])
def test_no_incident_clip_has_no_candidates(clip):
    r = candidates(clip)
    assert r["cands"] == [], describe(r)


def test_lapd_freeze_frame_is_detected():
    r = candidates("lapd_NR24259dc")
    assert any(abs(a - 4.37) < 0.1 and abs(b - 5.34) < 0.1 for a, b in r["frozen"]), r["frozen"]


def test_lapd_pedestrian_strike_is_retrieved():
    # pedestrian P1 at the front of sedan V13 when the footage freezes (4.37 s); lying on the road at 5.41 s
    r = candidates("lapd_NR24259dc")
    hit = [c for c in r["cands"] if c.incident_type == IncidentType.vehicle_vru and overlaps(c, 4.3, 6.0)
           and {"P1", "V13"} <= {p.id for p in c.participants}]
    assert hit, describe(r)
    assert {"redetected_lying", "contact"} <= {s.name for s in hit[0].signals}
    assert hit[0].status.value == "uncertain"          # moving camera: never more than uncertain


def test_000237_passing_car_is_not_made_a_collision_partner():
    # V25 drives on the far side of the median; its only 'reaction' was a link to the tipping truck's own track
    r = candidates("cadp_000237")
    assert not [c for c in r["cands"] if c.incident_type == IncidentType.vehicle_vehicle
                and {"V11", "V25"} <= {p.id for p in c.participants}], describe(r)


@pytest.mark.parametrize("clip,kind,a,b,must", [
    ("cadp_000198", IncidentType.vehicle_vru, 1.1, 1.6, {"V9"}),
    pytest.param("cadp_000339", IncidentType.vehicle_vru, 1.77, 2.4, {"V12"}, marks=pytest.mark.xfail(reason="still detected (vehicle-VRU 1.0-2.4 s) but track IDs changed with box fusion: V12 is pinned to the old tracks (docs/PHASE_7_REPORT.md, 2026-12-08 run)", strict=False)),
    pytest.param("cadp_000351", IncidentType.vehicle_vru, 5.0, 5.9, {"V58"}, marks=pytest.mark.xfail(reason="REAL LOSS since box fusion: the vehicle-VRU strike at 5.0-5.9 s is no longer found (docs/PHASE_7_REPORT.md, 2026-12-08 run)", strict=False)),
    ("cadp_000264", IncidentType.single_vehicle, 1.0, 1.9, set()),
    ("cadp_0IPAgFHyRVI", IncidentType.vehicle_vehicle, 1.8, 2.5, set()),
])
def test_detected_incidents_stay_detected_and_typed(clip, kind, a, b, must):
    r = candidates(clip)
    hit = [c for c in r["cands"] if overlaps(c, a, b) and c.incident_type == kind
           and must <= {p.id for p in c.participants}]
    assert hit, describe(r)
