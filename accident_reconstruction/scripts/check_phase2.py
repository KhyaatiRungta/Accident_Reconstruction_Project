"""Consistency check of all Phase 2 outputs (run after run_phase2.py). Exit code 1 if any check fails.

python scripts/check_phase2.py   -> prints per-clip results, writes outputs/phase2_check.json
"""
import csv
import json
import sys
from collections import Counter

import yaml

from accrecon.config import REPO_ROOT, load_config
from accrecon.manifest import load_manifest
from accrecon.preprocessing import read_frame_index
from accrecon.privacy import read_mask_log
from accrecon.schemas import DetectionFrame
from accrecon.tracking import read_tracks
from accrecon.video_io import probe_video

REQUIRED = ["detections.json", "tracks.json", "tracks.csv", "trajectories.csv", "tracking_video.mp4",
            "detection_video.mp4", "anonymized_video.mp4", "participant_ids.yaml", "phase2/summary.json",
            "phase2/report.html", "phase2/track_summary.csv", "phase2/tracklet_merges.json",
            "phase2/tracker_comparison.json", "phase2/link_suggestions.json", "phase2/chain_continuity.json",
            "phase2/trajectory_plot.jpg", "phase2/contact_sheet.jpg"]


def check_clip(out):
    res = {}

    def ok(name, cond, detail=""):
        res[name] = {"ok": bool(cond), **({"detail": detail} if detail and not cond else {})}

    missing = [f for f in REQUIRED if not (out / f).exists()]
    ok("files_present", not missing, missing)
    if missing:
        return res
    index = read_frame_index(out / "frame_index.csv")
    n = len(index)
    ids_ok = [r.frame_id for r in index] == list(range(n))
    ok("frame_index_contiguous", ids_ok)
    dets = [DetectionFrame.model_validate(d) for d in json.loads((out / "detections.json").read_text(encoding="utf-8"))]
    ok("detections_one_per_frame", [d.frame_id for d in dets] == list(range(n)), f"{len(dets)} vs {n}")
    ts = {r.frame_id: r.timestamp_seconds for r in index}
    ok("detection_timestamps_match_index", all(abs(d.timestamp_seconds - ts[d.frame_id]) < 1e-5 for d in dets))
    tracks = read_tracks(out / "tracks.json")  # schema-validated (V/P/B ids, bbox order)
    dup = [k for k, c in Counter((r.track_id, r.frame_id) for r in tracks).items() if c > 1]
    ok("one_box_per_track_per_frame", not dup, dup[:5])
    props = probe_video(out / "anonymized_video.mp4", scan_timestamps=False)
    W, H = props.width, props.height
    ok("track_boxes_inside_frame", all(0 <= r.bbox_xyxy[0] < r.bbox_xyxy[2] <= W and 0 <= r.bbox_xyxy[1] < r.bbox_xyxy[3] <= H
                                       for r in tracks))
    ok("track_frames_valid", all(0 <= r.frame_id < n and abs(r.timestamp_seconds - ts[r.frame_id]) < 1e-5 for r in tracks))
    ok("track_class_constant_per_id", all(len(v) == 1 for v in _classes(tracks).values()))
    with open(out / "trajectories.csv", encoding="utf-8") as f:
        traj = list(csv.DictReader(f))
    ok("trajectories_match_tracks", len(traj) == len(tracks), f"{len(traj)} vs {len(tracks)}")
    with open(out / "phase2" / "track_summary.csv", encoding="utf-8") as f:
        summ = list(csv.DictReader(f))
    ok("track_summary_complete", {s["track_id"] for s in summ} == {r.track_id for r in tracks})
    for v in ("anonymized_video.mp4", "tracking_video.mp4", "detection_video.mp4"):
        c = probe_video(out / v, scan_timestamps=False).frame_count
        ok(f"{v}_frame_count", c == n, f"{c} vs {n}")
    log = read_mask_log(out / "mask_log.csv")
    ok("propagated_masks_are_plates", all(e.region_type == "plate" for e in log if e.detector == "track_propagated"))
    ids = {r.track_id for r in tracks}
    links = json.loads((out / "phase2" / "link_suggestions.json").read_text(encoding="utf-8"))
    ok("links_reference_existing_ids", all(l["from"] in ids and l["to"] in ids for l in links))
    pid = yaml.safe_load((out / "participant_ids.yaml").read_text(encoding="utf-8"))
    pid_ids = [i for p in pid.get("participants", []) for i in p["ids"]]
    ok("participant_ids_valid", pid.get("status") in ("unconfirmed", "draft", "confirmed") and set(pid_ids) <= ids
       and len(pid_ids) == len(set(pid_ids)), sorted(set(pid_ids) - ids))
    s = json.loads((out / "phase2" / "summary.json").read_text(encoding="utf-8"))
    ok("summary_consistent", s["frames"] == n and s["quality"]["tracks"] == len(ids))
    return res


def _classes(tracks):
    c = {}
    for r in tracks:
        c.setdefault(r.track_id, set()).add(r.cls)
    return c


if __name__ == "__main__":
    cfg = load_config()
    out_root = REPO_ROOT / cfg.project.output_dir
    report, failed = {}, 0
    for r in load_manifest(REPO_ROOT / cfg.project.manifest_path):
        out = out_root / r.clip_id
        if not (out / "phase2").exists():
            continue
        res = check_clip(out)
        bad = [k for k, v in res.items() if not v["ok"]]
        failed += bool(bad)
        report[r.clip_id] = res
        print(f"{r.clip_id:22s} {'OK' if not bad else 'FAIL ' + ', '.join(bad)}"
              + "".join(f"\n    {k}: {res[k].get('detail')}" for k in bad), flush=True)
    (out_root / "phase2_check.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"{len(report) - failed}/{len(report)} clips pass all {len(next(iter(report.values())))} checks")
    sys.exit(1 if failed else 0)
