"""Phase 3 rule tests on synthetic tracks (no video), plus one end-to-end run on the synthetic clip."""
import json

from accrecon.candidates import (build_candidates, contact_signals, drop_frozen, frozen_spans, kinematics, select_frames,
                                 settings, track_signals)
from accrecon.config import load_config
from accrecon.schemas import CollisionAnalysis, IncidentType, Signal, TrackRecord

FPS, SIZE = 25.0, (1280, 540)


def _track(tid, cls, frames, box):
    out = []
    for f in frames:
        x1, y1, x2, y2 = box(f)
        out.append(TrackRecord(**{"track_id": tid, "frame_id": f, "timestamp_seconds": f / FPS, "class": cls,
                                  "bbox_xyxy": (x1, y1, x2, y2), "center_xy": ((x1 + x2) / 2, (y1 + y2) / 2)}))
    return out


def _person(tid="P1", bottom=300, h=80, falls=True, frames=range(0, 100)):
    def box(f):
        x = 400 + 4.8 * min(f, 50) + (0 if falls else 4.8 * max(f - 50, 0))
        if falls and f >= 52:                       # lying: wide and low, not moving
            return (x - 25, bottom - 35, x + 55, bottom)
        return (x, bottom - h, x + 30, bottom)
    return _track(tid, "person", frames, box)


def _car(tid="V1", bottom=305, stop_at=56, x_contact=670, speed=8, frames=range(0, 100)):
    def box(f):
        x1 = x_contact + speed * (50 - min(f, stop_at))
        return (x1, bottom - 90, x1 + 150, bottom)
    return _track(tid, "car", frames, box)


def _run(records, links=()):
    s = settings(load_config().incident)
    kin = kinematics(records, FPS, s["kinematics"])
    sig = track_signals(kin, s, SIZE) + contact_signals(kin, s, SIZE, list(links))
    return kin, sig, build_candidates(kin, sorted(sig, key=lambda x: x.timestamp_seconds), list(links), s, 4.0, SIZE)


def test_vehicle_strikes_pedestrian_gives_vru_candidate():
    _, sig, cands = _run(_person() + _car())
    assert any(x.name == "contact" and set(x.track_ids) == {"P1", "V1"} for x in sig)
    assert len(cands) == 1
    c = cands[0]
    assert c.incident_type == IncidentType.vehicle_vru
    assert {"P1", "V1"} <= {p.id for p in c.participants}
    assert c.interval[0] <= 2.0 <= c.interval[1]
    assert {"contact", "abrupt_deceleration", "aspect_change"} <= {x.name for x in c.signals}


def test_pedestrian_behind_vehicle_is_occlusion_not_contact():
    # feet clearly behind the car's bottom edge, keeps walking: overlap in the image only
    _, sig, cands = _run(_person(bottom=200, falls=False) + _car())
    assert not [x for x in sig if x.name == "contact"]
    assert cands == []


def test_cars_following_in_lane_do_not_make_contact():
    a = _track("V1", "car", range(60), lambda f: (100 + 6 * f, 200, 250 + 6 * f, 290))
    b = _track("V2", "car", range(60), lambda f: (200 + 6 * f, 230, 350 + 6 * f, 320))   # same speed, nearer
    _, sig, cands = _run(a + b)
    assert not [x for x in sig if x.name == "contact"] and cands == []


def test_tiny_person_is_ignored():
    _, _, cands = _run(_person(h=20) + _car())
    assert all(c.incident_type != IncidentType.vehicle_vru for c in cands)


def _rollover(tid="V1"):
    def box(f):
        x = 200 + 10 * min(f, 50)
        if f >= 50:                                 # stops and the box changes shape (on its side)
            return (x, 300 - 60, x + 220, 300)
        return (x, 300 - 100, x + 150, 300)
    return _track(tid, "car", range(100), box)


def test_single_vehicle_rollover_is_uncertain_candidate_unless_occluded():
    _, _, cands = _run(_rollover())
    assert len(cands) == 1 and cands[0].incident_type == IncidentType.single_vehicle
    assert cands[0].status.value == "uncertain"
    # a parked vehicle covering the box at that moment: the shape change is occlusion, not evidence
    parked = _track("V2", "car", range(100), lambda f: (650, 180, 800, 300))
    _, _, cands = _run(_rollover() + parked)
    assert all(c.incident_type != IncidentType.single_vehicle for c in cands)


def test_frozen_spans_need_a_long_run_of_repeated_frames():
    ts = {i: i / FPS for i in range(60)}
    diffs = [1e9] + [5.0] * 9 + [0.0, 0.0, 5.0] + [5.0] * 8 + [0.01] * 20 + [5.0] * 20  # 2 repeats, then 20
    spans = frozen_spans(diffs, ts)
    assert spans == [(ts[20], ts[40])]          # frame 20 is shown again in frames 21..40
    sig = [Signal(name="abrupt_deceleration", timestamp_seconds=1.2, track_ids=["V1"]),
           Signal(name="abrupt_deceleration", timestamp_seconds=3.0, track_ids=["V1"])]
    assert [x.timestamp_seconds for x in drop_frozen(sig, spans, 0.5)] == [3.0]


def test_select_frames_includes_signal_frames_and_respects_limit():
    _, _, cands = _run(_person() + _car())
    ts = {f: f / FPS for f in range(100)}
    fr = select_frames(cands[0], ts, 16, 1.0, 1.0)
    assert len(fr) <= 16 and fr == sorted(fr)
    assert {round(x.timestamp_seconds * FPS) for x in cands[0].signals if x.name != "stays_down"} <= set(fr)


def test_run_phase3_end_to_end_on_synthetic(sample_clip, tmp_path):
    from accrecon.phase1 import run_phase1
    from accrecon.phase2 import run_phase2
    from accrecon.phase3 import run_phase3
    from test_tracking import ColourYOLO, NoDetector
    cfg = load_config()
    cfg.incident["open_vocab"]["enabled"] = False
    run_phase1(sample_clip, "synthetic_001", cfg, tmp_path, detectors=[NoDetector()], log=lambda m: None)
    run_phase2(sample_clip, "synthetic_001", cfg, tmp_path, model=ColourYOLO(), log=lambda m: None)
    s = run_phase3(sample_clip, "synthetic_001", cfg, tmp_path, log=lambda m: None)
    out = tmp_path / "synthetic_001"
    ca = CollisionAnalysis.model_validate_json((out / "collision_analysis.json").read_text(encoding="utf-8"))
    assert ca.clip_id == "synthetic_001" and s["candidates"] == len(ca.candidates)
    for f in ("signals.csv", "signal_timeline.jpg", "summary.json", "report.html"):
        assert (out / "phase3" / f).exists()
    if ca.candidates:
        assert (out / "phase3" / "keyframe_strip.jpg").exists() and (out / "phase3" / "candidate_window.mp4").exists()
        assert len(list((out / "selected_evidence").glob("frame_*.jpg"))) == len(ca.candidates[0].selected_frames)
    assert json.loads((out / "phase3" / "summary.json").read_text())["status"] == ca.status.value


def _run_v(records, votes, links=()):
    s = settings(load_config().incident)
    kin = kinematics(records, FPS, s["kinematics"])
    sig = track_signals(kin, s, SIZE) + contact_signals(kin, s, SIZE, list(links), votes)
    return build_candidates(kin, sorted(sig, key=lambda x: x.timestamp_seconds), list(links), s, 4.0, SIZE, votes)


def test_rider_detected_as_car_is_typed_as_vulnerable_road_user():
    # the struck person's track is labelled 'car' (V5) but 40% of its class votes are 'person'
    rider = [r.model_copy(update={"track_id": "V5", "cls": "car"}) for r in _person()]
    votes = {"V5": {"car": 60, "person": 40}, "V1": {"car": 100}}
    cands = _run_v(rider + _car(), votes)
    assert cands and cands[0].incident_type == IncidentType.vehicle_vru
    roles = {p.id: p.role.value for p in cands[0].participants}
    assert roles["V5"] == "pedestrian" and roles["V1"] == "vehicle"
    # without the votes it is just two 'cars' and no pedestrian candidate is made
    assert all(c.incident_type != IncidentType.vehicle_vru for c in _run_v(rider + _car(), None))


def test_rider_and_bike_boxes_count_as_one_road_user():
    # the person stops abruptly and widens; a motorcycle box rides along with it (same road user)
    bike = [r.model_copy(update={"track_id": "B1", "cls": "motorcycle"}) for r in _person()]
    cands = _run_v(_person() + bike + _car(), {})
    assert len(cands) == 1 and cands[0].incident_type == IncidentType.vehicle_vru
    assert {"P1", "B1", "V1"} <= {p.id for p in cands[0].participants}
    assert not any(x.name == "contact" and set(x.track_ids) == {"P1", "B1"} for x in cands[0].signals)


def test_fragment_box_next_to_vehicle_is_not_a_collision_partner():
    # V1 drives right and stops at x2 = 850. V2 is first detected mid-scene just beside it, moving towards it,
    # and touches it ~0.45 s later: too young to be an approaching road user. Seen from 0.6 s earlier it counts.
    s = settings(load_config().incident)
    v1 = _track("V1", "car", range(100), lambda f: (200 + 10 * min(f, 50), 200, 350 + 10 * min(f, 50), 300))

    def contacts(first):
        v2 = _track("V2", "car", range(first, 80), lambda f: (880 - 4 * (f - 45), 210, 960 - 4 * (f - 45), 300))
        kin = kinematics(v1 + v2, FPS, s["kinematics"])
        return [x for x in contact_signals(kin, s, (2000, 540), []) if x.name == "contact"]
    assert not contacts(45)                      # born 0.44 s before touching
    assert contacts(30)                          # established (born 1 s before) -> real contact


# ------------------------------------------------------------------ audit fixes (2026-12-02)
def _kin(records):
    s = settings(load_config().incident)
    return s, kinematics(records, FPS, s["kinematics"])


def test_vanish_trigger_needs_a_touching_vehicle_at_similar_depth():
    from accrecon.candidates import vanish_triggers
    walk = _track("P1", "person", range(0, 50), lambda f: (400 + 4 * f, 220, 430 + 4 * f, 300))
    car = _track("V1", "car", range(0, 100), lambda f: (630, 210, 780, 305))          # stands right beside the end
    s, kin = _kin(walk + car)
    trig = vanish_triggers(kin, {}, s, SIZE, 100, FPS)
    assert [t["track_id"] for t in trig] == ["P1"] and trig[0]["vehicles"] == ["V1"]
    behind = _track("V1", "car", range(0, 100), lambda f: (630, 250, 780, 400))       # person's feet far behind it
    s, kin = _kin(walk + behind)
    assert vanish_triggers(kin, {}, s, SIZE, 100, FPS) == []


def test_vanish_probe_counts_only_a_person_found_lying_and_staying():
    from accrecon.candidates import evaluate_probe
    walk = _track("P1", "person", range(0, 50), lambda f: (400 + 4 * f, 220, 430 + 4 * f, 300))
    car = _track("V1", "car", range(0, 100), lambda f: (800 - 3 * f, 210, 950 - 3 * f, 305))
    s, kin = _kin(walk + car)
    trig = {"track_id": "P1", "frame_id": 49, "t": 49 / FPS, "box": list(kin["P1"]["box"][-1]), "vehicles": ["V1"],
            "aspect_before": 30 / 80, "area_before": 30 * 80.0}
    upright = [(f, f / FPS, [600, 220, 630, 300]) for f in range(52, 88, 3)]            # walked on behind the car
    assert evaluate_probe(trig, upright, 12, kin, s) == []
    lying = [(f, f / FPS, [590, 270, 660, 302]) for f in range(52, 88, 3)]              # wide, low, not moving
    names = {x.name for x in evaluate_probe(trig, lying, 12, kin, s)}
    assert {"redetected_lying", "remains_down"} <= names
    moving_lying = [(f, f / FPS, [590 + 25 * i, 270, 660 + 25 * i, 302]) for i, f in enumerate(range(52, 88, 3))]
    assert "remains_down" not in {x.name for x in evaluate_probe(trig, moving_lying, 12, kin, s)}


def test_vanish_probe_contact_across_a_freeze_needs_a_moving_vehicle():
    from accrecon.candidates import evaluate_probe
    walk = _track("P1", "person", range(0, 50), lambda f: (400 + 4 * min(f, 30), 220, 430 + 4 * min(f, 30), 300))
    trig = {"track_id": "P1", "frame_id": 49, "t": 49 / FPS, "box": [520, 220, 550, 300], "vehicles": ["V1"],
            "aspect_before": 30 / 80, "area_before": 2400.0}
    lying = [(f, f / FPS, [520, 270, 590, 302]) for f in range(52, 88, 3)]
    frozen = [(31 / FPS, 49 / FPS)]                    # nothing observable between f31 and f49
    parked = _track("V1", "car", range(0, 100), lambda f: (550, 210, 700, 305))
    s, kin = _kin(walk + parked)
    assert "contact" not in {x.name for x in evaluate_probe(trig, lying, 12, kin, s, frozen)}
    moving = _track("V1", "car", range(0, 100), lambda f: (550 + 8 * max(f - 55, 0), 210, 700 + 8 * max(f - 55, 0), 305))
    s, kin = _kin(walk + moving)
    assert "contact" in {x.name for x in evaluate_probe(trig, lying, 12, kin, s, frozen)}


def test_passing_vehicle_without_any_reaction_is_not_a_collision_partner():
    # V1 brakes hard and changes shape (its own event); V2 drives past through the same image area unchanged
    v1 = _rollover("V1")
    v2 = _track("V2", "car", range(0, 100), lambda f: (900 - 4 * f, 200, 1050 - 4 * f, 300))
    _, _, cands = _run(v1 + v2)
    assert all(c.incident_type != IncidentType.vehicle_vehicle for c in cands)


def test_partner_reaction_must_be_the_partners_own_track():
    from accrecon.candidates import mutual_best_links
    links = [{"from": "V25", "to": "V31", "score": 1.4, "size_ratio": 2.6, "class_change": True},
             {"from": "V29", "to": "V31", "score": 0.5, "size_ratio": 2.9, "class_change": False}]
    # V31 is V25's best continuation, but V29 explains V31 better: only V29 -> V31 is unambiguous
    assert [(l["from"], l["to"]) for l in mutual_best_links(links, 1.5)] == [("V29", "V31")]


def test_implausible_size_jumps_are_not_continuations():
    from accrecon.candidates import plausible_links
    links = [{"from": "V11", "to": "V28", "size_ratio": 7.57}, {"from": "P3", "to": "V11", "size_ratio": 1.3}]
    assert [l["to"] for l in plausible_links(links, 3.0)] == ["V11"]


def test_cached_results_are_recomputed_when_the_video_changes(tmp_path):
    from accrecon.phase3 import cached
    vid, cache = tmp_path / "v.mp4", tmp_path / "c.json"
    vid.write_bytes(b"a" * 10)
    calls = []
    assert cached(cache, vid, lambda: calls.append(1) or [1]) == [1]
    assert cached(cache, vid, lambda: calls.append(1) or [2]) == [1] and len(calls) == 1      # reused
    vid.write_bytes(b"b" * 20)
    assert cached(cache, vid, lambda: calls.append(1) or [3]) == [3] and len(calls) == 2      # recomputed
    cache.write_text("[9, 9]")                                                                 # old unkeyed format
    assert cached(cache, vid, lambda: [4]) == [4]


def test_partner_reaction_borrowed_through_an_ambiguous_link_does_not_make_a_collision():
    # V1 brakes, changes shape and stays (its own event). V2 drives up, touches V1 in the image, shows no change
    # and ends. V3 appears afterwards: it is V2's best continuation, but V4 explains V3 better (V4 -> V3 is a
    # class + size change). Borrowing V4's break as "V2's reaction" was the 000237 error.
    from accrecon.candidates import break_signals
    v1 = _rollover("V1")
    v2 = _track("V2", "car", range(20, 61), lambda f: (1100 - 6 * (f - 20), 210, 1250 - 6 * (f - 20), 300))
    v3 = _track("V3", "truck", range(61, 100), lambda f: (1150, 150, 1270, 300))
    v4 = _track("V4", "car", range(0, 61), lambda f: (100, 420, 180, 480))
    links = [{"from": "V2", "to": "V3", "score": 1.0, "size_ratio": 1.2, "class_change": False, "from_end_s": 60 / FPS,
              "from_frame": 60},
             {"from": "V4", "to": "V3", "score": 0.4, "size_ratio": 2.0, "class_change": True, "from_end_s": 60 / FPS,
              "from_frame": 60}]
    s, kin = _kin(v1 + v2 + v3 + v4)
    sig = sorted(track_signals(kin, s, SIZE) + break_signals(links, kin, s) + contact_signals(kin, s, SIZE, links),
                 key=lambda x: x.timestamp_seconds)
    assert any(x.name == "contact" and set(x.track_ids) == {"V1", "V2"} for x in sig)   # the image contact exists
    cands = build_candidates(kin, sig, links, s, 4.0, SIZE)
    assert all(c.incident_type != IncidentType.vehicle_vehicle for c in cands), [c.incident_type for c in cands]


def _bike(tid, x0, vx, stop_at=None, falls_at=None, fall_dx=-60, frames=range(0, 100)):
    """A motorcycle (box 60 wide x 70 high, bottom at y=300) moving horizontally at vx px/frame; after falls_at it
    lies on the road (box 100 wide x 35 high, starting fall_dx px from where it stopped)."""
    def box(f):
        g = min(f, stop_at) if stop_at is not None else f
        x = x0 + vx * g
        if falls_at is not None and f >= falls_at:  # down on the road: wide and low
            return (x + fall_dx, 300 - 35, x + fall_dx + 100, 300)
        return (x, 230, x + 60, 300)
    return _track(tid, "motorcycle", frames, box)


def test_two_motorcycles_colliding_make_contact_and_a_candidate():
    """Recall work (Phase 7): a pair of two-wheelers used to be skipped by the contact rule (no car / bus / truck)."""
    from accrecon.config import load_config as lc
    # they meet at frame ~45 and stop overlapping by IoU ~0.25 (not merged into one road user as rider + bike)
    recs = _bike("B1", 300, 6, stop_at=48, falls_at=52, fall_dx=-60) + _bike("B2", 720, -2, stop_at=48, falls_at=52, fall_dx=20)
    s = settings(lc().incident)
    kin = kinematics(recs, FPS, s["kinematics"])
    contacts = [x for x in contact_signals(kin, s, SIZE, []) if x.name == "contact"]
    assert contacts and set(contacts[0].track_ids) == {"B1", "B2"}
    sig = track_signals(kin, s, SIZE) + contacts
    c = build_candidates(kin, sig, [], s, 4.0, SIZE)
    assert c and c[0].incident_type == IncidentType.vehicle_vru and {"B1", "B2"} <= {p.id for p in c[0].participants}
    s["rules"]["vehicle_vru"] = {**s["rules"]["vehicle_vru"], "two_wheeler_pairs": False}   # the old behaviour
    assert not [x for x in contact_signals(kin, s, SIZE, []) if x.name == "contact"]


def test_two_motorcycles_riding_side_by_side_make_no_candidate():
    recs = _bike("B1", 300, 6) + _bike("B2", 340, 6)    # overlapping boxes, same speed, nobody falls or stops
    s = settings(load_config().incident)
    kin = kinematics(recs, FPS, s["kinematics"])
    sig = track_signals(kin, s, SIZE) + contact_signals(kin, s, SIZE, [])
    assert not build_candidates(kin, sig, [], s, 4.0, SIZE)
