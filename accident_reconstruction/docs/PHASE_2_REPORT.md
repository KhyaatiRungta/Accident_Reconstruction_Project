# Phase 2 report: detection and tracking (2026-12-02)

## What was built
| Piece | File | What it does |
|---|---|---|
| Detection and tracking | `src/accrecon/tracking.py` | YOLO (COCO road users: person, bicycle, car, motorcycle, bus, truck) runs on every **original** frame. **One detection pass feeds both trackers**: ByteTrack (primary, written out) and BoT-SORT (quality stats only). Per-class thresholds go into `detections.json`. Every box ≥ 0.10 goes to the tracker, so ByteTrack's low-score second association keeps tracks through partial occlusion. |
| Track IDs | 〃 | Clip-local `V#` (car/bus/truck), `P#` (person), `B#` (bicycle/motorcycle). Class is a confidence-weighted majority vote over the track's frames, so a car/truck flicker doesn't change the ID. |
| Tracklet merging | 〃 | Joins a lost track to one starting ≤ 0.6 s later within 1.5 box heights of where the lost one was heading. Requirements: same category, similar box size (≤ 1.6× height ratio), and an extrapolated velocity clamped to ≤ 4 box heights/s. Every merge is logged in `phase2/tracklet_merges.json`. |
| Trajectories | 〃 | `trajectories.csv`: box centre, **ground point** (bottom centre: closer to where the road user is on the road) and a 5-frame smoothed ground point. |
| Track-based plate masking | `propagate_plates()` | Wherever a plate was detected inside a tracked vehicle's box, its position relative to the box is carried to **every** frame of that track. Then the masked video and keyframes are re-rendered. This closes the Phase 1 residual. |
| Runner | `src/accrecon/phase2.py`, `scripts/run_phase2.py` | Per clip: detections, tracks, trajectories, `detection_video.mp4` and `tracking_video.mp4` (overlays on the **masked** video, ID trails of 2 s), trajectory plot, keyframe contact sheet, track summary, tracker comparison, `report.html`, run record. Overview: `outputs/phase2_index.html`. |
| Tests | `tests/test_tracking.py` | 15 tests (the first 10 are listed here; the 5 link and participant tests are described below):<br>• tracker ID stability;<br>• merge accepts a true continuation;<br>• merge rejects a far jump, another category, a size mismatch and a noisy-velocity fling;<br>• ID prefixes and majority class;<br>• plate propagation;<br>• trajectories;<br>• `inference_size`;<br>• end-to-end on the synthetic clip: both vehicles keep one ID each through the impact.<br>Full suite: **41 passed**. |

## Speed and resource decisions (CPU-only laptop)
| Decision | Why |
|---|---|
| **yolo11s** (not n, not m) | On the 0IPAg crash frames, yolo11n produced only messy low-confidence boxes for the **overturning SUV**, the struck vehicle. yolo11s found it in 4/4 frames. yolo11m looked the same as s at 2.4× the time (0.27 vs 0.66 s/frame at 640). |
| **Inference size = native long side**, clamped to [640, 1280] | The CADP clips are as small as 352×240. Running them at 1280 is ~4× the compute with no extra detail. UA-DETRAC runs at 960; larger clips at 1280. |
| One detection pass, two trackers | The BoT-SORT comparison costs no extra detection. |
| One decode of the masked video → both overlay videos | Halves the rendering decode/encode work. |
| Re-render masked video only if plate propagation changed the mask log | Avoids needless encodes. |

The whole run (13 clips, 4,595 frames) took **47 min**, against about 9 h for Phase 1's masking. OneDrive syncing still used about 3 cores during the run. The permission system blocked me from pausing it this time.

## Results
| clip | type | frames | imgsz | tracks (V/P/B) | short (<0.5 s) | merges | lost mid-scene | mean coverage | plates propagated |
|---|---|---|---|---|---|---|---|---|---|
| cadp_0IPAgFHyRVI | vehicle_vehicle | 360 | 640 | 58 (53/4/1) | 21 | 40 | 36 | 0.83 | 1,105 |
| cadp_08PPPXtzN4A | unclear | 640 | 1280 | 71 (67/4/0) | 30 | 40 | 60 | 0.84 | 1,051 |
| cadp_000264 | single_vehicle | 116 | 640 | 13 (7/4/2) | 4 | 3 | 3 | 0.91 | 0 |
| uadetrac_MVI_39501 | no_incident | 540 | 960 | 165 (89/71/5) | 34 | 31 | 91 | 0.94 | 2,058 |
| uadetrac_MVI_39511 | no_incident | 380 | 960 | 119 (47/66/6) | 18 | 26 | 68 | 0.93 | 1,689 |
| uadetrac_MVI_39361 | no_incident | 500 | 960 | 171 (84/65/22) | 34 | 76 | 96 | 0.91 | 2,929 |
| uadetrac_MVI_40773 † | no_incident (night) | 500 | 960 | 69 (27/36/6) | 14 | 14 | 21 | 0.94 | 1,928 |
| cadp_000339 | vehicle_vru | 157 | 1280 | 46 (17/28/1) | 12 | 17 | 20 | 0.89 | 109 |
| lapd_NR24259dc † | vehicle_vru (PTZ camera) | 608 | 1280 | 39 (32/7/0) | 6 | 11 | 17 | 0.87 | 4,065 |
| cadp_000351 | vehicle_vru | 425 | 1280 | 181 (142/25/14) | 55 | 111 | 124 | 0.84 | 3,889 |
| cadp_000237 | vehicle_object | 112 | 640 | 35 (35/0/0) | 13 | 32 | 22 | 0.82 | 69 |
| cadp_000198 | vehicle_vru | 107 | 640 | 22 (13/7/2) | 2 | 2 | 6 | 0.92 | 24 |
| synthetic_001 | fixture | 150 | 640 | 0 | – | – | – | – | 0 |

† Re-run with **BoT-SORT**. These two clips are flagged `fixed_camera=False` in `data/clip_vetting.csv`: LAPD is a PTZ camera, and 40773's flag comes from headlight glare. Plate propagation was re-computed for the new tracks; the 40773 taxi plate is still 100% masked in f225, f413 and f450.

How to read the columns:
* **"Lost mid-scene"** means the track ends away from the frame edge and before the clip ends. It includes parked or queued cars that the detector intermittently loses, so it overstates real fragmentation.
* **Coverage** is the share of frames a track is observed between its first and last frame.
* The synthetic clip has 0 tracks with the real model: plain coloured rectangles aren't COCO cars. Its end-to-end test uses a stand-in detector.

### ByteTrack vs BoT-SORT (same detections)
On the fixed cameras they're practically equal after merging: track counts and short tracks within ±3, lost mid-scene within ±3. On the **moving PTZ camera (LAPD)**, BoT-SORT's camera-motion compensation needs about half the repairs: 11 merges instead of 24, and 6 short tracks instead of 14. **Decision (applied):** ByteTrack for fixed CCTV. **BoT-SORT is chosen automatically** (`tracking.tracker_moving_camera`) for clips whose Phase 0 camera check says "not fixed".

### Privacy: the Phase 1 residual is closed
The night taxi plate on uadetrac_MVI_40773 (keyframes f225, f413, f450) is now **100% inside a mask** in all three. Track propagation carried the plate from frames where it was detected. In total, 18,916 plate regions were added across clips. The LAPD and 000351 counts are high because close, large vehicles stay in view for a long time. This is over-masking by design.

### What I checked by eye (tracking contact sheets and trajectory plots)
* **cadp_0IPAgFHyRVI** (intersection crash and rollover):
  * The parked and queued vehicles V1–V4 keep one ID for the whole 12 s.
  * The overturned SUV is tracked continuously as **V27 from 4.2 s** to the end.
  * **Its identity breaks at the impact**, at about 3.5–4.2 s. The box changes from car to tumbling car to car on its roof, and candidate pre-impact IDs include V24. This is the known weakness from the plan.
  * An earlier yolo11n run had false long-distance merges; the merge fix removed them.
* **cadp_000237** (truck hits median):
  * The crashing truck appears as **V11 → V20 (≤ 2.1 s) → V31 (2.6–3.3 s, on its side)**. Not merged: there is a 0.5 s gap and a big shape change.
  * The green V2 is a *different* truck driving away. I checked that its boxes shrink smoothly, so it is not an ID switch.
* **cadp_000339** (pedestrian struck by minibus):
  * The minibus **V14** is continuous.
  * The pedestrian lying in the road after the impact is tracked as **B1** (bicycle/motorcycle) from about 4.5 s. COCO detectors rarely recognise a person lying down.
* **cadp_000198** (motorcyclist):
  * The car **V9** is continuous (0.5–3.5 s).
  * The fallen rider and motorcycle after impact are tracked as **V11, labelled "car"** (2.2–3.1 s): a class confusion for a VRU on the ground.
* **cadp_08PPPXtzN4A** (snow, multi-vehicle):
  * The lane-following trajectories and the curved paths of the cars that spun out are clear.
  * There are a few false tracks: V54 on the bridge railing, and P3/P4 on the carriageway.
* **cadp_000351** (busy roundabout, motion blur) is the most fragmented clip. Big vehicles still have long tracks (V23 about 14 s).

## Gate: "candidate vehicles can be followed through the incident interval with acceptable continuity"
**Definition (proposed).** For each incident participant, over [impact − 1 s, impact + 1 s]:
1. the participant is tracked in ≥ 80% of the frames; and
2. it is covered by **one ID, or a short chain of IDs** (≤ 3) that are joined either by a logged tracklet merge or by a reviewer-confirmed **ID map** (`participant_ids` per clip, e.g. `SUV: [V24, V27]`).

A class confusion for a fallen VRU (person → B or V) is acceptable when it's recorded in the ID map, because Phase 3's vehicle_vru rule *expects* an upright-to-horizontal change.

**Status:**
* **Met** without help for vehicles that keep their shape (V14 on 000339, V9 on 000198, parked and queued cars).
* **Met only with an ID map** for participants that tumble or fall (0IPAg SUV, 000237 truck, 000339 pedestrian, 000198 rider). Tracks break exactly at impact, as the plan anticipated.

I don't recommend more CV tuning for this; it would be slow on this CPU.

### Implemented after review: impact link suggestions and participant ID files
* **`suggest_links()`** finds the breaks that tracklet merging rightly refuses. A track ends and another starts within 1 s, or overlaps it by ≤ 0.7 s while sharing the same box (IoU ≥ 0.1), within 1.5 box heights, of **any class or size**. Each is written as an **uncertain** suggestion to `phase2/link_suggestions.json`, never merged automatically.
* **`build_chains()`** greedily joins the best suggestions into chains, with no cycles and at most one successor per track. These pre-fill **`participant_ids.yaml`** per clip with `status: unconfirmed`. **Once you set `status: confirmed`, the file is never overwritten**; a test covers this.
* **`phase2/link_review.jpg`** shows, per chained link, the old track's last box next to the new track's first box (masked frames). It's embedded in each clip's report.
* **`phase2/chain_continuity.json`** gives the share of frames covered by each chain and its number of ID changes. With impact times from Phase 3, this produces the gate numbers.

The suggestions recover the known impact breaks:
* the motorcyclist in 000198: **P3 → V11 → V13** (person → rider and bike on the ground);
* the truck in 000237: **V11 → V31** was suggested, but the chain builder preferred **V29 → V31**, which is wrong: V29 is a different vehicle in the far lanes. This was found in the frame-by-frame draft review below; an earlier version of this report listed V29 → V31 as correct;
* the SUV in 0IPAg: **V24 → V30**;
* the minibus in 000339: **V11 → V12 → V14**.

They are **recall-first and include wrong links**. For example, 000198 **B1 → P7** links a motorcycle to a different standing pedestrian. Also, pedestrians at the 000339 bus stop get linked to the minibus when it occludes them, which is the "person behind a vehicle" case the plan warns about. That's why they need review. Counts: 167 chains across all clips, but Phase 3 only needs the chains of incident participants confirmed.

### Participant IDs (drafted automatically, approved by the reviewer on 2026-12-02: status confirmed)
The incident participants were drafted for every clip by checking `tracking_video.mp4` frames around each provisional incident window (`scripts/draft_participants.py`). Each `participant_ids.yaml` now has `status: draft`, a label, a confidence level, written evidence, and the rejected suggestions with reasons. Like a confirmed file, a draft is never overwritten by a re-run; a test covers this. The approval page is `outputs/participants_review.html`, built by `scripts/participants_review.py`. It shows crops of the first, middle and last box of every ID, taken from the masked video.

| clip | participant: IDs (confidence, chain coverage) |
|---|---|
| 000198 | motorcyclist P3→V11→V13 (high, 0.64); sedan V9 (high, 1.0) |
| 000264 | motorcycle + 2 riders P2,P3,B1,B2,P4 as one unit (medium, 0.97) |
| 000237 | box truck V11→V31 (high, 0.79); passing car V16→V33 (high, 0.71) |
| 0IPAg | overturned SUV V24→V30 (low, 0.57); tumbling pickup V13→V28 (low, 0.56; V13 is an ID switch before ~f60) |
| 000339 | minibus V11→V12→V14 (high, 1.0); pedestrian P3→P20→P22→B1 (medium, 0.52) |
| LAPD | pedestrian P1→P2 (medium, 0.94); sedan V13 (high, 1.0) |
| 000351 | motorcyclist B4→V58→V76 (low, 0.80); blue pickup V64 (medium, 0.96) |
| 08PPP | none: no incident labelled yet |
| UA-DETRAC ×4 | none: no-incident clips |

Coverage is measured over each chain's own span. Gaps are spans where the road user is visible but has no box: lying on the road, or hidden in dust. Two other track faults appear here: class errors (a fallen rider or pedestrian labelled `car` or `motorcycle`) and ID switches. These are reasons the VLM stage must use the participant map, not raw IDs or classes.

### Consistency check: `scripts/check_phase2.py`
17 checks per clip:
* all files present; frame index contiguous; one detection record per frame; timestamps matching the index;
* schema-valid tracks; one box per track per frame; boxes inside the frame; a constant class per ID;
* trajectories and track summary matching the tracks;
* masked, tracking and detection videos having exactly as many frames as the index;
* propagated masks being plates only; link and participant IDs referring to existing tracks; summary consistent.

**Result: 13/13 clips pass all 17 checks**, and the test suite has **46 passed**.

## Known limitations
* No ground truth for tracking, so ID switches are judged by eye, not by MOTA/IDF1. Phase 7 needs a few hand-labelled clips.
* COCO has no class for "person lying down" or "overturned vehicle". These are detected under other classes or missed briefly.
* Static objects (poles, barriers, the median in 000237) aren't detected. The plan's open-vocabulary pass belongs to Phase 3 and runs only on the candidate window.
* `detection_video.mp4` and `tracking_video.mp4` are drawn on the masked video and are safe to view. Detection and tracking themselves ran on the original frames.

## Where to look
* `outputs/phase2_index.html` gives every clip with its numbers, linking to each clip's `phase2/report.html` (tracking video, trajectory plot, tracks at keyframes, longest-tracks table).
* Per clip: `tracks.csv`, `trajectories.csv`, `detections.json`, `phase2/track_summary.csv`, `phase2/tracklet_merges.json`, `phase2/tracker_comparison.json`.
* Logs: `outputs/phase2_run.log`.
