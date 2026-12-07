import json

import cv2
import numpy as np

from accrecon.config import load_config
from accrecon.phase1 import run_phase1
from accrecon.phase2 import run_phase2
from accrecon.privacy import read_mask_log
from accrecon.schemas import MaskLogEntry, TrackRecord
from accrecon.synthetic import SAMPLE_GT
from accrecon.tracking import (_Boxes, build_tracks, make_tracker, merge_tracklets, propagate_plates,
                               read_tracks, trajectories)


class _T:
    def __init__(self, a):
        self.a = np.asarray(a, dtype=np.float32)

    def numpy(self):
        return self.a


class ColourYOLO:
    """Stand-in detector for the synthetic clip: finds the two coloured vehicle rectangles."""
    names = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

    def predict(self, img, **kw):
        boxes = []
        for lo, hi in (((30, 30, 180), (55, 55, 220)), ((180, 100, 15), (220, 140, 45))):
            m = cv2.inRange(img, np.array(lo), np.array(hi))
            ys, xs = np.nonzero(m)
            if len(xs) > 50:
                boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])

        class R:
            pass
        r, b = R(), R()
        b.xyxy, b.conf, b.cls = _T(np.array(boxes).reshape(-1, 4)), _T([0.9] * len(boxes)), _T([2] * len(boxes))
        r.boxes = b
        return [r]


class NoDetector:
    name = "none"

    def __call__(self, img):
        return []


def _rows(raw_id, frames, x0, vx, y=100, cls="car", h=40, fps=25.0):
    return [{"frame_id": f, "timestamp_seconds": f / fps, "raw_id": raw_id, "class": cls, "confidence": 0.8,
             "bbox_xyxy": (x0 + vx * f, y, x0 + vx * f + 60, y + h)} for f in frames]


def test_tracker_keeps_one_id_for_smooth_motion():
    trk = make_tracker("bytetrack.yaml")
    ids = set()
    for f in range(30):
        x = 10 + 5 * f
        out = trk.update(_Boxes(np.array([[x, 50, x + 60, 90]], float), np.array([0.9]), np.array([2.0])), None)
        ids |= {int(r[4]) for r in out}
    assert len(ids) == 1


def test_merge_joins_tracklet_continuing_the_motion():
    cfg = load_config()
    g = {1: _rows(1, range(0, 20), 0, 4), 2: _rows(2, range(25, 45), 0, 4)}  # 0.2 s gap, same path
    root, log = merge_tracklets(g, 25.0, cfg)
    assert root[2] == 1 and len(log) == 1


def test_merge_rejects_far_jump_and_other_category():
    cfg = load_config()
    g = {1: _rows(1, range(0, 20), 0, 4), 2: _rows(2, range(25, 45), 600, 4),
         3: _rows(3, range(25, 45), 0, 4, cls="person")}
    root, log = merge_tracklets(g, 25.0, cfg)
    assert root == {1: 1, 2: 2, 3: 3} and log == []


def test_merge_rejects_size_mismatch_and_implausible_speed():
    cfg = load_config()
    g = {1: _rows(1, range(0, 20), 0, 4), 2: _rows(2, range(25, 45), 0, 4, h=120)}  # 3x taller box
    assert merge_tracklets(g, 25.0, cfg)[1] == []
    # noisy 1-frame jump at the end of track 1 must not fling the prediction onto a far tracklet
    r1 = _rows(1, range(0, 20), 0, 1)
    r1[-1] = {**r1[-1], "bbox_xyxy": (400, 100, 460, 140)}
    g = {1: r1, 2: _rows(2, range(25, 45), 700, 1)}
    assert merge_tracklets(g, 25.0, cfg)[1] == []


def test_inference_size_never_upscales_past_native():
    from accrecon.tracking import inference_size
    assert inference_size((352, 240), 1280) == 640
    assert inference_size((960, 540), 1280) == 960
    assert inference_size((1920, 1080), 1280) == 1280


def test_build_tracks_prefixes_and_majority_class():
    cfg = load_config()
    raw = _rows(7, range(10), 0, 2, cls="car") + _rows(7, range(10, 12), 0, 2, cls="truck") \
        + _rows(9, range(5), 300, 0, cls="person") + _rows(11, range(5), 500, 0, cls="motorcycle")
    recs, summ, merges = build_tracks(raw, 25.0, (1280, 720), 50, cfg)
    ids = {s["track_id"]: s["class"] for s in summ}
    assert ids == {"V1": "car", "P1": "person", "B1": "motorcycle"}
    assert all(r.cls == "car" for r in recs if r.track_id == "V1")


def test_propagate_plates_fills_frames_without_detection():
    recs = [TrackRecord(**{"track_id": "V1", "frame_id": f, "timestamp_seconds": f / 25, "class": "car",
                           "bbox_xyxy": (100 + 5 * f, 100, 200 + 5 * f, 160), "center_xy": (150 + 5 * f, 130)})
            for f in range(6)]
    log = [MaskLogEntry(frame_id=0, timestamp_seconds=0, region_type="plate", bbox_xyxy=(140, 145, 160, 152),
                        confidence=0.5, detector="h_held_yolo26m@960")]
    new = propagate_plates(recs, log)
    assert [e.frame_id for e in new] == [1, 2, 3, 4, 5]
    assert new[-1].bbox_xyxy == (165.0, 145.0, 185.0, 152.0)  # moved with the vehicle (+25 px)
    assert all(e.detector == "track_propagated" for e in new)


def test_trajectories_ground_point_and_smoothing():
    recs = [TrackRecord(**{"track_id": "V1", "frame_id": f, "timestamp_seconds": f / 25, "class": "car",
                           "bbox_xyxy": (10 * f, 0, 10 * f + 20, 40), "center_xy": (10 * f + 10, 20)})
            for f in range(5)]
    t = trajectories(recs, 3)
    assert t[2]["ground_x"] == 30 and t[2]["ground_y"] == 40 and t[2]["ground_x_smooth"] == 30


def test_run_phase2_end_to_end_on_synthetic(sample_clip, tmp_path):
    cfg = load_config()
    run_phase1(sample_clip, "synthetic_001", cfg, tmp_path, detectors=[NoDetector()], log=lambda m: None)
    s = run_phase2(sample_clip, "synthetic_001", cfg, tmp_path, model=ColourYOLO(), log=lambda m: None)
    out = tmp_path / "synthetic_001"
    tracks = read_tracks(out / "tracks.json")
    ids = {r.track_id for r in tracks}
    assert ids == {"V1", "V2"}                                 # both synthetic vehicles, one ID each
    n = int(SAMPLE_GT["fps"] * SAMPLE_GT["duration_seconds"])
    assert all(sum(r.track_id == i for r in tracks) >= 0.9 * n for i in ids)  # followed through the impact
    for f in ("detections.json", "tracks.csv", "trajectories.csv", "tracking_video.mp4", "detection_video.mp4",
              "phase2/report.html", "phase2/trajectory_plot.jpg", "phase2/contact_sheet.jpg"):
        assert (out / f).exists(), f
    from accrecon.config import load_config as _lc
    tc = _lc().tracking
    assert set(s["tracker_comparison"]) == {tc["tracker"], *tc["compare_trackers"]}
    assert len(json.loads((out / "detections.json").read_text())) == n
    assert read_mask_log(out / "mask_log.csv") == []           # no plates -> nothing propagated


def _rec(tid, frames, x0, vx, cls="car", h=40, w=60, fps=25.0):
    return [TrackRecord(**{"track_id": tid, "frame_id": f, "timestamp_seconds": f / fps, "class": cls,
                           "bbox_xyxy": (x0 + vx * f, 100, x0 + vx * f + w, 100 + h),
                           "center_xy": (x0 + vx * f + w / 2, 100 + h / 2)}) for f in frames]


def test_suggest_links_finds_rollover_break_with_class_and_size_change():
    from accrecon.tracking import suggest_links
    cfg = load_config()
    car = _rec("V1", range(0, 50), 0, 4)                       # ends at x=196..256
    rolled = _rec("V2", range(55, 90), 200, 0, cls="truck", h=80, w=70)  # born where V1 ended, taller box
    far = _rec("V3", range(55, 90), 900, 0)                    # unrelated, far away
    links = suggest_links(car + rolled + far, cfg)
    assert [(l["from"], l["to"]) for l in links] == [("V1", "V2")]
    assert links[0]["class_change"] and links[0]["status"] == "uncertain"


def test_suggest_links_overlap_requires_same_box():
    from accrecon.tracking import suggest_links
    cfg = load_config()
    a = _rec("V1", range(0, 50), 0, 0)
    dup = _rec("V2", range(40, 90), 0, 0)                      # same place, overlapping in time -> link
    other = _rec("V3", range(40, 90), 120, 0)                  # coexisting neighbour -> no link
    pairs = {(l["from"], l["to"]) for l in suggest_links(a + dup + other, cfg)}
    assert ("V1", "V2") in pairs and ("V1", "V3") not in pairs


def test_build_chains_greedy_no_cycles():
    from accrecon.tracking import build_chains
    links = [{"from": "V1", "to": "V2"}, {"from": "V2", "to": "V3"}, {"from": "V1", "to": "V4"},
             {"from": "V3", "to": "V1"}]
    assert build_chains(links) == [["V1", "V2", "V3"]]


def test_chain_continuity_counts_frames_covered_by_any_id():
    from accrecon.tracking import chain_continuity
    recs = _rec("V1", range(0, 10), 0, 1) + _rec("V2", range(15, 20), 10, 1)
    ts = {f: f / 25 for f in range(20)}
    c = chain_continuity(recs, ["V1", "V2"], ts)
    assert c["frames_in_window"] == 20 and c["frames_tracked"] == 15 and c["id_changes"] == 1


def test_write_links_keeps_confirmed_reviewer_file(sample_clip, tmp_path):
    import yaml
    from accrecon.phase2 import write_links
    cfg = load_config()
    run_phase1(sample_clip, "synthetic_001", cfg, tmp_path, detectors=[NoDetector()], log=lambda m: None)
    run_phase2(sample_clip, "synthetic_001", cfg, tmp_path, model=ColourYOLO(), log=lambda m: None)
    out = tmp_path / "synthetic_001"
    doc = yaml.safe_load((out / "participant_ids.yaml").read_text())
    assert doc["status"] == "unconfirmed"
    draft = {"clip_id": "synthetic_001", "status": "draft", "participants": [{"label": "car", "ids": ["V2"]}]}
    (out / "participant_ids.yaml").write_text(yaml.safe_dump(draft))
    assert write_links(out, cfg, log=lambda m: None)["participant_ids_status"] == "draft"
    assert yaml.safe_load((out / "participant_ids.yaml").read_text()) == draft
    confirmed = {"clip_id": "synthetic_001", "status": "confirmed",
                 "participants": [{"label": "eastbound car", "ids": ["V1"]}]}
    (out / "participant_ids.yaml").write_text(yaml.safe_dump(confirmed))
    info = write_links(out, cfg, log=lambda m: None)
    assert yaml.safe_load((out / "participant_ids.yaml").read_text()) == confirmed
    assert info["participant_ids_status"] == "confirmed"
    cont = json.loads((out / "phase2" / "chain_continuity.json").read_text())
    assert cont[0]["ids"] == ["V1"] and cont[0]["coverage"] >= 0.9


# ------------------------------------------------------------------ detection options (recall work, Phase 7)
def test_inference_size_upscale_and_tiles():
    from accrecon.tracking import inference_size, tile_origins
    assert inference_size((1280, 720), 1280) == 1280            # default: never past native
    assert inference_size((320, 240), 1280) == 640               # at least 640
    assert inference_size((1280, 720), 2560, upscale=2) == 2560  # upscale, capped by imgsz
    assert inference_size((1920, 1080), 1280, upscale=2) == 1280
    assert tile_origins(1280, 640, 0.2) == [0, 512, 640]         # overlapping, last tile flush with the border
    assert tile_origins(500, 640, 0.2) == [0]


def test_sliced_predict_maps_tile_boxes_and_drops_cut_ones():
    import numpy as np
    from accrecon.tracking import sliced_predict

    class _T:
        def __init__(self, a):
            self.a = np.asarray(a, float)

        def numpy(self):
            return self.a

    class _Model:
        """Full frame (1280x640): one large car. Each 640x640 tile: one small object in its middle, and one box cut by
        the tile's right border (an object the neighbouring tile or the full frame sees whole)."""
        def predict(self, img, **kw):
            h, w = img.shape[:2]
            if w == 1280:
                b = [[100, 100, 400, 300]]; c = [0.9]; k = [2]
            else:
                b = [[300, 300, 320, 330], [600, 100, 640, 160]]; c = [0.6, 0.7]; k = [3, 2]
            return [type("R", (), {"boxes": type("B", (), {"xyxy": _T(b), "conf": _T(c), "cls": _T(k)})()})()]

    img = np.zeros((640, 1280, 3), np.uint8)
    xyxy, conf, cls = sliced_predict(_Model(), img, 1280, 0.1, [2, 3], "cpu", 640, 0.2, 2.0)
    boxes = {tuple(map(float, b)) for b in xyxy}
    assert (100.0, 100.0, 400.0, 300.0) in boxes                 # full-frame box kept
    assert (300.0, 300.0, 320.0, 330.0) in boxes                 # tile at x0=0
    assert (812.0, 300.0, 832.0, 330.0) in boxes                 # tile at x0=512, mapped back
    assert all(b[2] != 640.0 for b in boxes)                     # the cut box at the inner border of tile 0 dropped


# ------------------------------------------------------------------ Phase 7 fixes: split detections, recovery, occlusion
NAMES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def test_fuse_rider_raises_two_wheeler_confidence_and_keeps_person():
    from accrecon.tracking import fuse_detections
    xyxy = np.array([[100, 120, 140, 180], [105, 95, 135, 150]], float)   # motorcycle, rider on top of it
    conf, cls = np.array([0.14, 0.14]), np.array([3.0, 0.0])
    b, p, c = fuse_detections(xyxy, conf, cls, NAMES, {"enabled": True})
    assert len(p) == 2 and abs(p[0] - (1 - 0.86 * 0.86)) < 1e-4 and abs(p[1] - 0.14) < 1e-6
    # a pedestrian standing NEXT to the bike (centre outside it) is not a rider
    xyxy2 = np.array([[100, 120, 140, 180], [150, 95, 180, 150]], float)
    assert fuse_detections(xyxy2, conf, cls, NAMES, {"enabled": True})[1][0] == np.float32(0.14)


def test_fuse_cross_class_duplicates_into_one_box():
    from accrecon.tracking import fuse_detections
    xyxy = np.array([[445, 444, 798, 657], [445, 445, 798, 657], [442, 445, 798, 656], [900, 100, 960, 140]], float)
    conf, cls = np.array([0.19, 0.20, 0.22, 0.5]), np.array([2.0, 7.0, 5.0, 2.0])   # car / truck / bus, other car
    b, p, c = fuse_detections(xyxy, conf, cls, NAMES, {"enabled": True})
    assert len(p) == 2
    assert abs(p[0] - (1 - 0.81 * 0.80 * 0.78)) < 1e-4 and NAMES[int(c[0])] == "bus"   # largest summed confidence
    assert tuple(b[0]) == (442, 445, 798, 656)
    # disabled: untouched
    assert len(fuse_detections(xyxy, conf, cls, NAMES, {"enabled": False})[1]) == 4


def _cand(f, x, conf=0.12, cls="motorcycle", y=100, w=20, h=40):
    return {"frame_id": f, "timestamp_seconds": f / 30, "class": cls, "confidence": conf,
            "bbox_xyxy": (x, y, x + w, y + h)}


def test_recover_tracklets_keeps_persistent_weak_chain_only():
    from accrecon.tracking import recover_tracklets
    opts = {"enabled": True}
    cands = {f: [_cand(f, 10 + 8 * f, cls="car" if f % 3 == 0 else "motorcycle")] for f in range(12) if f != 5}
    cands[3].append(_cand(3, 400, conf=0.3))                     # a one-frame blip elsewhere
    out = recover_tracklets(cands, {}, opts)
    assert {r["raw_id"] for r in out} == {100000} and len(out) == 11 and all(r["recovered"] for r in out)
    # boxes already tracked are not recovered twice
    tracked = {f: [((10 + 8 * f, 100, 30 + 8 * f, 140), "motorcycle")] for f in range(12)}
    assert recover_tracklets(cands, tracked, opts) == []
    # too weak on average
    weak = {f: [_cand(f, 10 + 8 * f, conf=0.06)] for f in range(12)}
    assert recover_tracklets(weak, {}, opts) == []
    assert recover_tracklets(cands, {}, {"enabled": False}) == []


def test_merge_through_occlusion_needs_a_hiding_box():
    cfg = load_config()
    cfg.tracking["tracklet_merge"]["occlusion_max_gap_seconds"] = 1.5
    a = _rows(1, range(0, 20), 0, 4)                 # moves right, lost at frame 19
    b = _rows(2, range(45, 65), 0, 4)                # re-appears 1.0 s later on the same path
    occluder = [{"frame_id": f, "timestamp_seconds": f / 25.0, "raw_id": 3, "class": "truck", "confidence": 0.9,
                 "bbox_xyxy": (60, 60, 300, 160)} for f in range(0, 65)]   # big truck covering the path
    root, log = merge_tracklets({1: a, 2: b, 3: occluder}, 25.0, cfg)
    assert root[2] == 1 and log[0]["through_occlusion"] is True
    root, log = merge_tracklets({1: a, 2: b}, 25.0, cfg)           # nothing hides it: 1 s gap is too long
    assert root[2] == 2 and log == []
