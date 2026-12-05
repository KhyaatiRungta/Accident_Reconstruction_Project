"""Phase 7: evaluation helpers (software tests on hand-built cases with known answers)."""
import numpy as np
import pytest

from accrecon.evaluation import (assign, detection_scores, inside_fraction, iou_matrix, tracking_scores)


def _gt(frames):
    return {f: {"boxes": boxes, "ignored": ign} for f, (boxes, ign) in frames.items()}


def test_iou_and_assignment():
    a = [(0, 0, 10, 10), (20, 20, 30, 30)]
    b = [(21, 21, 31, 31), (0, 0, 10, 10)]
    m = iou_matrix(a, b)
    assert m[0, 1] == pytest.approx(1.0) and m[0, 0] == 0.0
    assert sorted(assign(m, 0.5)) == [(0, 1), (1, 0)]
    assert assign(np.zeros((2, 2)), 0.5) == []                       # nothing above the threshold
    assert assign(np.zeros((0, 3)), 0.5) == []


def test_inside_fraction():
    assert inside_fraction((0, 0, 10, 10), [(0, 0, 5, 10)]) == pytest.approx(0.5)
    assert inside_fraction((0, 0, 10, 10), []) == 0.0


def test_perfect_prediction_scores_one():
    gt = _gt({f: ([("1", (0, 0, 10, 10)), ("2", (50, 50, 60, 60))], []) for f in range(5)})
    det = {f: [b for _, b in gt[f]["boxes"]] for f in gt}
    trk = {f: [("V" + t, b) for t, b in gt[f]["boxes"]] for f in gt}
    d = detection_scores(gt, det)
    assert (d["precision"], d["recall"], d["fp"], d["fn"]) == (1.0, 1.0, 0, 0)
    t = tracking_scores(gt, trk)
    assert (t["mota"], t["idf1"], t["id_switches"], t["mostly_tracked"]) == (1.0, 1.0, 0, 2)


def test_misses_false_positives_and_ignored_regions():
    gt = _gt({0: ([("1", (0, 0, 10, 10))], [(100, 100, 200, 200)])})
    pred = {0: [(0, 0, 10, 10), (300, 300, 310, 310), (120, 120, 130, 130)]}   # last one is inside an ignored area
    d = detection_scores(gt, pred)
    assert (d["tp"], d["fp"], d["fn"]) == (1, 1, 0)
    assert detection_scores(gt, {0: []})["recall"] == 0.0


def test_identity_switch_is_counted_and_lowers_idf1():
    gt = _gt({f: ([("1", (0, 0, 10, 10))], []) for f in range(10)})
    trk = {f: [("A" if f < 5 else "B", (0, 0, 10, 10))] for f in range(10)}  # same object, new ID halfway
    t = tracking_scores(gt, trk)
    assert t["id_switches"] == 1
    assert t["mota"] == pytest.approx(0.9)
    assert t["idf1"] == pytest.approx(0.5)                              # only one of the two IDs can be matched


def test_track_continuity_is_preferred_over_a_new_id():
    # two predictions overlap the same object; the tracker should keep the identity it already had
    gt = _gt({f: ([("1", (0, 0, 10, 10))], []) for f in range(3)})
    trk = {0: [("A", (0, 0, 10, 10))], 1: [("A", (0, 0, 10, 9)), ("B", (0, 0, 10, 10))],
           2: [("A", (0, 0, 10, 10))]}
    t = tracking_scores(gt, trk)
    assert t["id_switches"] == 0 and t["fp"] == 1


def test_pipeline_applies_privacy_fixes_after_phase3_and_before_the_vlm(tmp_path, monkeypatch, sample_clip):
    """Phase 7 audit: uploads processed by the app never got the lying-person privacy fix (it lived only in
    scripts/fix_privacy.py). The background job must run it after Phase 3 and before Phase 4."""
    import json
    from pathlib import Path

    import accrecon.phase1 as p1, accrecon.phase2 as p2, accrecon.phase3 as p3, accrecon.phase4 as p4  # noqa: E401
    import accrecon.phase5 as p5, accrecon.pipeline as pl, accrecon.preview as pv, accrecon.privacy as pr  # noqa: E401
    import accrecon.privacy_fix as pf, accrecon.report_generation as rg  # noqa: E401
    import ultralytics
    from accrecon.config import load_config

    cfg = load_config()
    cfg.project.output_dir = str(tmp_path / "out")
    monkeypatch.setattr(pl, "uploads_root", lambda c=None: tmp_path / "up")
    calls = []

    def rec(name, ret=None):
        def f(*a, **k):
            calls.append(name)
            return ret
        return f

    def fake_p3(video, clip_id, cfg_, out_root, **k):
        calls.append("phase3")
        (Path(out_root) / clip_id).mkdir(parents=True, exist_ok=True)
        (Path(out_root) / clip_id / "collision_analysis.json").write_text('{"candidates": []}', encoding="utf-8")

    monkeypatch.setattr(pv, "preview_clip", rec("phase0"))
    monkeypatch.setattr(pr, "build_detectors", rec("detectors"))
    monkeypatch.setattr(p1, "run_phase1", rec("phase1"))
    monkeypatch.setattr(ultralytics, "YOLO", lambda *a, **k: None)
    monkeypatch.setattr(p2, "run_phase2", rec("phase2"))
    monkeypatch.setattr(p3, "run_phase3", fake_p3)
    monkeypatch.setattr(pf, "apply_privacy_fixes", rec("privacy_fix", {"lying_person_masks": 3}))
    monkeypatch.setattr(p4, "build_phase4", rec("phase4_build", []))
    monkeypatch.setattr(p4, "run_phase4", rec("phase4_run"))
    monkeypatch.setattr(p5, "run_phase5", rec("phase5", {"claims": 0, "factors": 0, "abstained": True}))
    monkeypatch.setattr(rg, "run_phase6", rec("phase6"))
    jid = pl.create_job("clip.mp4", Path(sample_clip).read_bytes(), {"label": "t"}, cfg=cfg, start=False)
    st = pl.run_job(jid, cfg)
    assert st["state"] == "done", st.get("error")
    assert calls.index("phase3") < calls.index("privacy_fix") < calls.index("phase4_build")
    note = next(s for s in st["stages"] if s["key"] == "phase3")["note"]
    assert "3 lying-person mask(s)" in note and json.loads(
        (tmp_path / "out" / "_jobs" / jid / "status.json").read_text(encoding="utf-8"))["state"] == "done"


def test_without_a_vlm_check_no_window_is_verified_or_given_factors(tmp_path):
    """Phase 7 audit (CPU-only run of the LAPD demo): with no VLM answer, computer-vision signals alone verified a
    FALSE window ('supported', Moderate) and 8 factors were named. Without a visual check every incident claim must
    go to manual review, and no factors may be named. Uses real outputs; skipped without them."""
    import shutil
    from pathlib import Path

    from accrecon.config import REPO_ROOT, load_config
    from accrecon.factors import ACTIVE
    from accrecon.verification import load_context, verify_clip

    cfg = load_config()
    real = REPO_ROOT / cfg.project.output_dir / "lapd_NR24259dc"
    if not (real / "collision_analysis.json").exists():
        pytest.skip("needs the LAPD outputs (real footage is not in the repository)")
    ctx = load_context(real, cfg)
    shutil.copy(real / "collision_analysis.json", tmp_path / "collision_analysis.json")   # no reconstruction.json
    reg, claims, info = verify_clip(Path(tmp_path), cfg, ctx)
    rule = [c for c in claims if c.source == "rule"]
    assert rule and all(c.status.value in ("requires_manual_review", "insufficient_evidence", "unsupported")
                        for c in rule)
    assert all("no visual check" in " ".join(c.checks) for c in rule)
    # factors are only named from supported / partially supported windows (factors.ACTIVE), so none can follow
    assert not set(c.status for c in rule) & set(ACTIVE)


def test_map_participants_is_a_mechanical_lookup_that_keeps_the_frozen_text(tmp_path, monkeypatch):
    """Held-out labels name road users by a box in one frame; the mapping picks the best-IoU track in that frame,
    leaves a road user unmapped below IoU 0.3, and does not touch a byte of the frozen text above `participants`."""
    import importlib.util
    import json

    import yaml

    from accrecon.config import REPO_ROOT
    spec = importlib.util.spec_from_file_location("map_participants", REPO_ROOT / "scripts" / "map_participants.py")
    mp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mp)
    (tmp_path / "data" / "labels").mkdir(parents=True)
    (tmp_path / "outputs" / "c1").mkdir(parents=True)
    frozen = ("clip_id: c1\nincident_type: vehicle_vehicle\ninterval: [1.0, 2.0]\nparticipant_boxes:\n"
              "- {role: a, frame: 5, box: [0, 0, 10, 10]}\n- {role: b, frame: 5, box: [100, 100, 110, 110]}\n")
    (tmp_path / "data" / "labels" / "c1.yaml").write_bytes((frozen + "participants: []\nheldout: true\n").encode())
    recs = [{"track_id": "V1", "frame_id": 5, "bbox_xyxy": [1, 1, 10, 10]},        # IoU 0.81 with a
            {"track_id": "V2", "frame_id": 5, "bbox_xyxy": [0, 0, 20, 20]},        # IoU 0.25 with a
            {"track_id": "V3", "frame_id": 6, "bbox_xyxy": [100, 100, 110, 110]},  # right place, wrong frame
            {"track_id": "V4", "frame_id": 5, "bbox_xyxy": [105, 105, 125, 125]}]  # IoU 0.08 with b
    (tmp_path / "outputs" / "c1" / "tracks.json").write_text(json.dumps(recs), encoding="utf-8")
    monkeypatch.setattr(mp, "REPO_ROOT", tmp_path)
    log = mp.map_clip("c1")
    assert [r["track"] for r in log] == ["V1", None]
    text = (tmp_path / "data" / "labels" / "c1.yaml").read_bytes().decode("utf-8")   # raw bytes: no CRLF rewrite
    assert text.startswith(frozen) and text.endswith("heldout: true\n") and "\r" not in text
    assert yaml.safe_load(text)["participants"] == [["V1"], []]
    with pytest.raises(AssertionError):                                   # never mapped twice
        mp.map_clip("c1")
