"""Write reviewer-DRAFTED participant_ids.yaml files (status: draft) for the incident clips.

Drafted by inspecting tracking_video frames around each provisional incident window (2026-12-02).
A draft is kept by run_phase2/--links-only; the human reviewer approves it by setting status: confirmed.
Each participant is ONE road user (rider + machine counted as one unit where tracks cannot separate them).
"""
import yaml

from accrecon.config import REPO_ROOT, load_config

NOTE = ("DRAFT from tracking_video frames; NOT yet approved. Reviewer: check each list against "
        "tracking_video.mp4 / phase2/link_review.jpg, edit if needed, then set status: confirmed. "
        "Track IDs are clip-local labels, not identities. 'untracked' spans = road user visible but no box.")

DRAFTS = {
    "cadp_000198": {
        "participants": [
            {"label": "motorcyclist (rider + motorcycle, struck)", "ids": ["P3", "V11", "V13"], "confidence": "high",
             "evidence": "P3 f33-49 rider beside sedan at impact; V11 f67-92 rider+bike on road (class 'car' is wrong); "
                         "V13 f87-106 same spot. Untracked f50-66."},
            {"label": "dark sedan (striking vehicle)", "ids": ["V9"], "confidence": "high",
             "evidence": "continuous track f14-106, no break."}],
        "rejected": [{"chain": ["B1", "P7"], "why": "B1 is a different motorcycle riding away up the road; P7 a pedestrian at the bus stop."}],
    },
    "cadp_000264": {
        "participants": [
            {"label": "motorcycle with two riders (single unit; riders and bike split into several tracks after the fall)",
             "ids": ["P2", "P3", "B1", "B2", "P4"], "confidence": "medium",
             "evidence": "P2 f17-72 rider+bike approaching and falling; P3 f27-37 second rider; B1 f51-115 fallen bike; "
                         "B2 f62-115 and P4 f102-115 rider on the ground at the same spot (duplicate boxes)."}],
        "rejected": [],
    },
    "cadp_000237": {
        "participants": [
            {"label": "box truck (strikes median, then light pole)", "ids": ["V11", "V31"], "confidence": "high",
             "evidence": "V11 f0-59 truck approaching to median impact; untracked f60-77 in dust; V31 f78-99 tipping truck."},
            {"label": "car passing close to the truck (possible second party)", "ids": ["V16", "V33"], "confidence": "high",
             "evidence": "V16 f16-98 -> V33 f97-111, same car (IoU 0.91)."}],
        "rejected": [{"chain": ["V29", "V31"], "why": "V29 is a separate dark vehicle in the far lanes, not the truck "
                                                       "(correct link V11 -> V31 was also suggested, lower score)."},
                     {"chain": ["V25/V27 inside truck box f47-60"], "why": "duplicate sub-boxes on the truck cab, left out."}],
    },
    "cadp_0IPAgFHyRVI": {
        "participants": [
            {"label": "SUV that overturns and comes to rest right of centre", "ids": ["V24", "V30"], "confidence": "low",
             "evidence": "V24 f115-143 overturned vehicle -> V30 f147-197 same place. Pre-impact track unresolved (ID switches)."},
            {"label": "white pickup tumbling at left", "ids": ["V13", "V28"], "confidence": "low",
             "evidence": "V13 is valid only from ~f60 (before that it duplicates parked V3: an ID switch, not a break); "
                         "V28 f125-187 at the same place. 352x240 footage: needs your eye."}],
        "rejected": [{"chain": "all other suggested chains", "why": "queued / parked traffic, not involved"}],
    },
    "cadp_000339": {
        "participants": [
            {"label": "yellow minibus (striking vehicle)", "ids": ["V11", "V12", "V14"], "confidence": "high",
             "evidence": "V11 f47-50 -> V12 f50-68 -> V14 f68-156, continuous position."},
            {"label": "pedestrian struck", "ids": ["P3", "P20", "P22", "B1"], "confidence": "medium",
             "evidence": "P3 f0-51 walks into the road and ends as the minibus arrives; P20 f59-61 at the bus front; "
                         "P22 f71-76 thrown; untracked f77-134 lying on road; B1 f135-156 the person lying "
                         "(class 'motorcycle' is wrong). P3->P20 link is the least certain."}],
        "rejected": [{"chain": "pedestrian chains at the bus stop (P11/P16/P21, P9/P27, P13/P28, V8/P17/P19, V1/P18/P24)",
                      "why": "bystanders occluded by passing vehicles, not involved"}],
    },
    "lapd_NR24259dc": {
        "participants": [
            {"label": "pedestrian crossing (struck)", "ids": ["P1", "P2"], "confidence": "medium",
             "evidence": "P1 f3-160 walking across; P2 f169-172 on the ground next to the sedan; untracked after f172."},
            {"label": "dark sedan (striking vehicle, leaves)", "ids": ["V13"], "confidence": "high",
             "evidence": "continuous track f32-514 through the PTZ pan/zoom."}],
        "rejected": [{"chain": "all suggested chains", "why": "other traffic; P6->V28 pairs a far pedestrian with a passing car"}],
    },
    "cadp_000351": {
        "participants": [
            {"label": "motorcyclist (rider + motorcycle, ends lying on the road)", "ids": ["B4", "V58", "V76"],
             "confidence": "low",
             "evidence": "B4 f87-114 motorcycle -> V58 f104-132 same object (votes mostly motorcycle); untracked f133-156 "
                         "while the pickup passes; V76 f157-274 person/bike on road (votes car/motorcycle/person). "
                         "V58->V76 jump is ~280 px: plausible but not shown frame by frame."},
            {"label": "blue pickup (passes at the time of the fall)", "ids": ["V64"], "confidence": "medium",
             "evidence": "V64 f115-424; suggested V48->V64 rejected (V48 is a parked car top-left)."}],
        "rejected": [{"chain": "all other suggested chains", "why": "roundabout traffic, not involved"},
                     {"chain": ["P6", "B6"], "why": "red-shirt rider B5/P6 stays upright, appears to stop nearby"}],
    },
    "cadp_08PPPXtzN4A": {
        "participants": [],
        "rejected": [{"chain": "all", "why": "several cars skid on snow; no incident labelled yet, so no participants drafted. "
                                              "Label the incident first."}],
    },
}
NO_INCIDENT = ["uadetrac_MVI_39501", "uadetrac_MVI_39511", "uadetrac_MVI_39361", "uadetrac_MVI_40773"]

if __name__ == "__main__":
    out = REPO_ROOT / load_config().project.output_dir
    for clip, d in DRAFTS.items():
        doc = {"clip_id": clip, "status": "draft", "drafted_by": "assistant", "note": NOTE, **d}
        (out / clip / "participant_ids.yaml").write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True,
                                                                         width=120), encoding="utf-8")
        print("drafted", clip, [p["ids"] for p in d["participants"]])
    for clip in NO_INCIDENT:
        doc = {"clip_id": clip, "status": "draft", "drafted_by": "assistant", "note": NOTE, "participants": [],
               "rejected": [{"chain": "all", "why": "no-incident clip: no participants"}]}
        (out / clip / "participant_ids.yaml").write_text(yaml.safe_dump(doc, sort_keys=False, width=120), encoding="utf-8")
        print("drafted", clip, "[] (no incident)")
