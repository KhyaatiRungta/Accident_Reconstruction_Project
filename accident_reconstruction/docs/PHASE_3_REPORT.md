# Phase 3 report: incident candidates (2026-12-02)

A **candidate** is a time window worth reviewing, with a typed shortlist of the road users involved and the signals that triggered it. It is **not a finding**. Nothing about fault, speed, intent or injury is inferred. All measurements are in image space, with speeds in box heights per second.

## What was built
| Piece | File | What it does |
|---|---|---|
| Signals | `src/accrecon/candidates.py` | Computes motion features per track (smoothed centre, rolling box height, speed in box heights/s, heading, aspect ratio) and derives signals from them:<br>• **abrupt_deceleration**: speed after ≤ 0.5× speed before, over 0.5 s windows;<br>• **direction_change**: heading changes ≥ 30°;<br>• **aspect_change**: the box shape changes. For a person or rider only widening counts (falling, lying); for a vehicle either direction counts (rollover, tipping);<br>• **shape_change_across_break**: the track breaks and an automatic link suggestion continues it as another class or size, for example a person re-detected as a "car" lying on the road;<br>• **contact**: a vehicle and another road user start touching while closing in on each other, at a similar depth;<br>• **stays_down**: the road user moved before and is nearly stationary, inside the view, afterwards. |
| Guards against known false alarms | 〃 | Each guard was added after a specific false candidate was seen:<br>• **Depth check on ground points** (box bottoms): a person whose feet are clearly behind or in front of the car's bottom edge is occluding it, not touching it. The same applies to front and back cars in a queue. This is the plan's "person behind a vehicle" case.<br>• **Closing speed**: two cars following in the same lane don't count as contact.<br>• **Duplicates**: a box mostly inside another vehicle's box is a duplicate detection.<br>• **Truncated boxes**: boxes at the frame border (within 1.5% of the frame) are cut off as road users enter or leave, so their shape isn't evidence.<br>• **Tiny people**: a person under 6% of frame height is ignored, because detection jitter dominates their posture.<br>• **Occlusion**: a shape change while another vehicle overlaps the box doesn't count for single-vehicle candidates.<br>• **Frozen footage**: runs of ≥ 10 identical frames are detected. **The LAPD clip has a freeze-frame at 4.37–5.34 s**, just before the impact, and every "sudden stop" inside it was an artefact. |
| Candidates | `build_candidates()` | Pivots on each road user's state changes and counts **independent kinds** of evidence about that road user (and its automatic continuation across a track break), each kind once:<br>• **vehicle_vru**: contact plus ≥ 2 of the person's own {abrupt stop, widening / re-detection, stays down after moving}. Direction changes don't count for people, who turn freely;<br>• **vehicle_vehicle**: contact plus a change in the pivot vehicle plus a reaction of the other vehicle;<br>• **single_vehicle**: no contact, and motion + shape + stays down all present. Its status is `uncertain`.<br>The strongest candidate wins wherever windows overlap; at most 3 per clip. **Contact alone never makes a candidate.** |
| Static objects | `src/accrecon/phase3.py` | **YOLO-World** (`yolov8s-worldv2.pt`, prompts: barrier, pole, wall, tree, fence, guardrail) runs on 3 frames of each single-vehicle candidate window, and only there. An object touching the vehicle becomes `O1…` and changes the type to `vehicle_object`. The CLIP text encoder is cached next to the weights, outside OneDrive. |
| Moving cameras | 〃 | Per-frame global similarity transform (ORB + RANSAC). Track positions and box heights are mapped into the first frame's coordinates before speeds are computed. It's used for LAPD and 40773. |
| Outputs per clip | 〃 | • `collision_analysis.json`: Pydantic `CollisionAnalysis` with typed participants, signals, selected frames, score, rank and status;<br>• `selected_evidence/`: masked keyframes for the VLM, at most 16 (signal frames first, then evenly spaced, ±1 s around the window);<br>• `phase3/signal_timeline.jpg`, `keyframe_strip.jpg`, `candidate_window.mp4` (tracking video cut to the window, participants highlighted);<br>• `phase3/signals.csv`, `summary.json`, `report.html`, plus `frame_diffs.json` and `camera_motion.json` as caches. |
| Reference labels | `data/labels/<clip>.yaml`, `scripts/draft_labels.py` | **Drafts** for your approval (see below): incident time, type, participants (the confirmed participant IDs) and rough event order. They're used **only for scoring**; candidate generation never reads them or the confirmed participant files. |
| Scoring | `scripts/eval_phase3.py` | Measures:<br>• window hit (overlap within ±0.5 s) and its rank;<br>• type;<br>• time error of the first signal;<br>• participant recall and shortlist size;<br>• false candidates on no-incident clips;<br>• all of these per incident type.<br>Writes `outputs/phase3_eval.json` and `outputs/phase3_index.html`. |
| Tests | `tests/test_candidates.py` | 8 tests:<br>• a vehicle strikes a pedestrian → a vehicle_vru candidate;<br>• a person behind a vehicle → no contact;<br>• cars following in a lane → no contact;<br>• a tiny person is ignored;<br>• a rollover → an uncertain single-vehicle candidate, but none when a parked car occludes it;<br>• frozen spans;<br>• keyframe selection;<br>• end to end on the synthetic clip.<br>Full suite: **54 passed**. |

Run time: **67 s for all 13 clips** (tracks only, no re-detection). The first run also took about 70 s to cache frame differences and camera motion.

## Fixes after the first review (same day)
| Error | Cause | Fix (general rule, not a per-clip patch) |
|---|---|---|
| 000351 typed vehicle_vehicle | The fallen rider is detected as "car" in most frames, but 7 of V58's 21 class votes say motorcycle (43% for V76). | **Vote-aware road-user kind:** a "car" track with ≥ 30% person / two-wheeler votes is treated as a rider or pedestrian, both for contact rules and for the type and role. Also, **overlapping or handover rider/bike tracks count as one road user**. B4 (motorcycle) ends exactly inside V58 (IoU 0.42), so it's the same rider. A pedestrian/rider incident now needs a **real vehicle** as the other party, never its own bike box. Result: vehicle_vru, rider + pickup both in the shortlist. |
| 000237 fragment "vehicle" | A box appearing beside the truck in mid-scene became the collision partner. | **Established-partner rule:** in a vehicle–vehicle contact, both must have been tracked ≥ 0.5 s, or have entered from the frame border. In 000237 the fragment inherits an older fragment's history through a link, so this one still gets through. See the open items. |
| Object check limited to single-vehicle candidates | | It now runs on **every** vehicle candidate. Objects found there are added as evidence; only a single-vehicle candidate changes type to vehicle_object. |
| Object check gave noise | On these small CCTV frames YOLO-World returns whole-frame "barrier" boxes at 0.05–0.15 confidence, and "tree" for background trees. | Guards: confidence ≥ 0.3, box ≤ 25% of the frame, and the object must stand on the same ground line as the vehicle or overlap it. The 000198 "tree" is gone. |
| Moving-camera candidates looked as sure as fixed-camera ones | Camera-motion compensation is approximate. | Every candidate from a moving-camera clip is capped at status **uncertain**. |

New tests: a rider detected as "car" is typed correctly; rider and bike boxes form one road user; a fragment box is not a partner, while an established car is. Full suite: **57 passed**. All 13 `collision_analysis.json` files validate against the schema, and Phase 2 still passes 13/13 × 17 checks. Run time: 63 s for all clips.

## Results before the audit (superseded; see the audit section)
| clip | label | top candidate | hit / rank | type | time error | participants found | shortlist |
|---|---|---|---|---|---|---|---|
| cadp_000198 | vehicle_vru 1.3–1.6 s | vehicle_vru 1.13–2.27 s | ✔ #1 | ✔ | +0.13 s | 2/2 | 4 |
| cadp_000339 | vehicle_vru 1.8–2.4 s | vehicle_vru 1.00–2.57 s | ✔ #1 | ✔ | −0.50 s | 2/2 | 3 |
| cadp_000351 | vehicle_vru 5.0–6.3 s | vehicle_vru 4.10–5.26 s | ✔ #1 | ✔ (fixed) | −0.60 s | 2/2 | 5 |
| lapd_NR24259dc | vehicle_vru 5.3–6.0 s | 3 candidates elsewhere, all *uncertain* | **✘ missed** | – | – | – | – |
| cadp_000264 | single_vehicle 1.0–1.9 s | single_vehicle 1.50–2.70 s (uncertain) | ✔ #1 | ✔ | +0.80 s | 1/1 | 2 |
| cadp_000237 | vehicle_object 1.2–1.6 s | vehicle_vehicle 1.47–2.87 s | ✔ #1 | ✘ | +0.57 s | 1/2 | 3 |
| cadp_0IPAgFHyRVI | vehicle_vehicle 1.9–2.5 s | vehicle_vehicle 1.87–3.14 s | ✔ #1 | ✔ | +0.27 s | 1/2 | 3 |
| cadp_08PPPXtzN4A | unclear (not labelled) | none | not scored | | | | |
| 4 × UA-DETRAC | no_incident | **none** | ✔ 0 false candidates | | | | |

**Summary: 6/7 labelled incidents found, all as the #1 candidate. Zero false candidates on the 4 no-incident clips. Type is correct for 5 of the 6 hits.** Windows are 1.0–1.6 s long and shortlists have 2–5 road users.

**Gate check:** "a useful review window is proposed without relying on one signal; non-incident clips are not flagged" is **met on the development clips**.

### Remaining known errors and limits (not fixable inside Phase 3's rules without overfitting)
* **LAPD is missed. This is a detection gap, not a rule error.** The pedestrian's track ends at frame 160, exactly where a ~1 s freeze-frame ends, and the impact happens right after. After she is knocked down, the COCO detector never finds her again, apart from a 4-frame track below the 5-frame minimum. The only signal left is the sedan braking, and one signal is deliberately never enough. Remedy: the plan's optional **VLM scan of windows** in Phase 4, or a detector that recognizes people lying down. Its 3 false candidates come from camera-motion residue and are now marked *uncertain*.
* **000237 is still typed vehicle_vehicle.** The tipping cab is tracked as a separate "vehicle", and YOLO-World can't see the concrete median on 480×360 frames. Type classification and localizing the struck object are Phase 4 VLM steps in the plan, and this clip is their test case.
* 000264's window starts 0.8 s after the labelled start of the fall. The early lean doesn't produce strong signals until the bike is going down. It still overlaps the label.
* **These thresholds were tuned on these same 12 clips.** The first version flagged all 4 no-incident clips (12 false candidates), and each guard was added after studying a specific error. So 6/7 with 0 false candidates is a **development fit, not a validated result**. Real numbers need held-out clips: more CADP clips and pedestrian near-miss clips.
* 08PPP (snow skids) has no candidate: the skids are slow and nothing touches. It needs a label before it can be scored.

## Audit and corrections (round 3, 2026-12-02)

### Root causes found
| Issue | Root cause |
|---|---|
| **LAPD missed** | Four things together:<br>1. **The footage freezes for 1 s (4.37–5.34 s), starting with the pedestrian at the sedan's front.** The impact itself is not in the footage, so no motion can be measured across it.<br>2. After the impact the COCO detector finds the **lying** pedestrian in only 1 of 40 frames at the normal threshold. Below it she is seen at 0.05–0.39 with wide "lying" boxes. That made a 4-frame track, which is dropped by the 5-frame minimum.<br>3. So the pedestrian contributed no evidence at all, and the sedan's braking alone is (rightly) not enough.<br>4. Once found, the pedestrian candidate ranked **4th** behind camera-motion candidates, below the old cut-off of 3. |
| **000237 misclassified as vehicle_vehicle** | The "second vehicle" V25 is a real car on the far side of the median, overlapping the truck only in the image. It became a collision partner through two errors:<br>• **a borrowed "reaction"**: V25's best *one-sided* continuation is V31, which is really the tipping truck (V29 explains V31 better), so V31's break counted as V25 reacting;<br>• **an implausible continuation**: the truck "continued" as V28, a car 7.6× smaller and far away. Phase 2 scores link distance relative to the **larger** box, which is lenient for small objects near big ones. |
| Evaluation weakness | Among overlapping candidates the scorer credited the best-ranked one, even when it held none of the labelled road users. |
| Evidence gap for Phase 4 | Only the **top** candidate's frames were saved to `selected_evidence/`, so LAPD's true event (rank 4) would never reach the VLM. |
| Stale caches | The `frame_diffs.json` / `camera_motion.json` caches were not tied to the source video. |
| No Phase 3 consistency check | Phase 2 had 17 checks; Phase 3 had none. |

### Corrections (general rules; nothing clip-specific)
| Fix | Files |
|---|---|
| **Vanish probe.** When a person or rider track ends mid-scene touching a vehicle at a similar depth, re-detect at a low threshold (0.05) in a crop around that spot for 1.5 s.<br>• Only `person` hits count that are untracked, of similar area, **wide** (w/h ≥ 0.8 and ≥ 1.3× the walking box) and in ≥ 3 frames / ≥ 25% of the probed frames → `redetected_lying`.<br>• If they stay within half a box width → `remains_down`.<br>• Contact is measured as closing speed when observable. Across a freeze or observation gap it needs the vehicle to be moving, ignoring frames within 0.2 s of a freeze.<br>• Probe log: `phase3/vanish_probes.json`. | `candidates.py` (`vanish_triggers`, `probe_region`, `evaluate_probe`), `phase3.py` (`run_vanish_probes`), `config.yaml` (`incident.vanish_probe`) |
| **Unambiguous partner:** the partner's identity uses only mutual-best links, and a break counts as its reaction only if mutual-best. **Pass-by rule:** a "contact" whose partner shows no reaction is judged as a single-vehicle event. | `candidates.py` (`mutual_best_links`, `_chain(mutual_only)`, `build_candidates`) |
| **Plausible continuations:** a box-height jump of more than 3× is not a continuation. | `candidates.py` (`plausible_links`), `phase3.py`, `config.yaml` (`candidate.max_link_size_ratio`) |
| Up to **5** ranked review windows per clip (was 3). The evaluation reports top-1 and any-rank retrieval separately. | `config.yaml` |
| Evidence frames for **every** candidate, plus `selected_evidence/index.json` (rank → frames). | `phase3.py` |
| Caches keyed to the source video (name, size, mtime). | `phase3.py` (`cached`) |
| `compute_candidates()` split from rendering. Same steps in the same order; used by the runner and the regression tests. | `phase3.py` |
| **`scripts/check_phase3.py`: 15 checks per clip:**<br>• schema, ranks, interval bounds;<br>• every ID exists in the tracks;<br>• ≥ 2 kinds of evidence per candidate;<br>• statuses, including moving camera ⇒ never `candidate`;<br>• evidence files match the index, and **evidence = the masked frame**;<br>• summary consistency. | new |
| Scorer: credits the overlapping candidate holding the labelled road users; adds precision / recall / F1, confusion matrix, candidate precision; `--with-proposed` sensitivity view; `--ca-dir` to score saved outputs. | `scripts/eval_phase3.py` |

**Tried and rejected,** each because it added false alarms or gave no measurable benefit:
* **2-evidence single-vehicle events:** would recover 000237 but cost **11 false alarms** on the no-incident clips.
* **A looser link limit (1.7 / 2.0):** no gain.
* **Mutual-best links for grouping:** broke the rider/bike split after a fall and lost 000264.
* **Mutual-best for own break evidence:** no change in outcomes.
* **A "fast camera motion" guard:** the camera moves as fast at the LAPD impact as during the false candidates.
* **The "median barrier" prompt:** fires on half the frame in every clip, including no-incident clips (confidence up to 0.58).

### Performance: model results, not software tests (12 development clips; same scorer for both columns)
| Metric | Before the audit | After |
|---|---|---|
| Clip-level detection TP / FN / FP / TN | 6 / 1 / 0 / 4 | 6 / 1 / 0 / 4 |
| Precision / recall / F1 (clip level) | 1.00 / 0.857 / 0.923 | 1.00 / 0.857 / 0.923 |
| Retrieval, any rank | 6/7 | 6/7 |
| Retrieval, top-1 | 6/7 | **5/7** (LAPD's event is rank 4 of 4) |
| Candidate precision (hitting / all candidates) | 6/11 = 0.55 | 7/12 = 0.58 |
| Type accuracy on detected incidents | 5/6 | **6/6** |
| Type accuracy end-to-end (misses count as wrong; 11 scored clips) | 9/11 | 10/11 |
| Mean absolute time error of first signal | 0.48 s | 0.39 s |
| Mean participant recall | 0.83 | 0.92 |
| False negative | LAPD | **000237** |
| False-positive clips | none | none |

Confusion matrix (after; rows = label, columns = prediction):
* vehicle_vehicle → vehicle_vehicle: 1
* vehicle_vru → vehicle_vru: 4
* vehicle_object → *missed*: 1
* single_vehicle → single_vehicle: 1
* no_incident → no_incident: 4

**Honest reading:**
* Detection counts are unchanged. **The improvement is in correctness:** each hit now rests on real evidence. The old 000237 "hit" rested on a fake partner reaction.
* **The trade-off is top-1 retrieval:** LAPD's event is found but ranked 4th.
* All numbers come from clips the rules were tuned on, so they are optimistic. With the proposed label corrections (not applied) the outcomes are the same; only the time errors shift (mean 0.61 s).

### Software tests (separate from model performance)
* **77 passed:**
  * the 57 earlier tests, unchanged;
  * 8 new unit tests for the fixes;
  * 12 real-clip regression tests: 4 no-incident clips with zero candidates, the LAPD freeze, LAPD retrieved, 000237 not misclassified, and 5 detected incidents that stay detected and correctly typed.
* Each new rule test was **mutation-checked**: it fails when its fix is reverted. The 000237 real-clip test passes as long as either of its two guards is present; each guard also has its own synthetic test.
* Consistency: Phase 3 passes 15 checks on 13/13 clips; Phase 2 still passes 17 checks on 13/13 (no regression).

### Draft labels
See `data/labels/LABEL_REVIEW.md`. In summary:
* correct: 000264, 000339, 000351, the 4 no-incident clips;
* start slightly late: 000198 (~0.2 s), 0IPAg (~0.1 s);
* **LAPD interval should be 4.3–5.5 s:** the impact is hidden by the freeze;
* **000237:** your decision on a possible second party.

Nothing was changed. Proposals are in `data/labels/proposed_changes.yaml`.

### Label corrections applied (user approval, 2026-12-02)
You approved all proposals. The following labels are now corrected:

| clip | old → new interval |
|---|---|
| 000198 | 1.3–1.6 → 1.1–1.6 s |
| 000237 | 1.2–1.6 → 1.2–1.8 s |
| 0IPAg | 1.9–2.5 → 1.8–2.5 s |
| LAPD | 5.3–6.0 → **4.3–5.5 s**, with the note "impact not visible" |
| 000351 | 5.0–6.3 → 5.0–5.9 s, confidence medium |

For every changed label:
* the event order is updated: 000237 gets the pole and tip-over, 0IPAg the secondary impact, LAPD the freeze;
* the file records a `revision` and the `previous` values. Originals are backed up in `outputs/_baseline_phase3/labels_before_corrections/`.

Status stays **draft**: you approved the corrections, not a final sign-off. The 000237 second-party question stays open in that label's `open_question`. `scripts/draft_labels.py` no longer overwrites existing label files.

**Scores with the corrected labels (current system):** clip-level P / R / F1 = 1.00 / 0.857 / 0.923 (TP 6, FN 1 = 000237, FP 0, TN 4).
* Top-1 retrieval: 5/7; any rank: 6/7.
* Type accuracy on detected incidents: 6/6.
* Candidate precision: 8/12.
* Mean |time error|: 0.61 s. It rises because LAPD's label now starts before the hidden impact; LAPD's first signal is at 5.34 s.

**The old system, re-scored on the corrected labels,** shows any-rank 7/7, but read that with care. Its LAPD "hit" is the camera-motion candidate on parked car V6 and the sedan (2.6–4.0 s). It merely overlaps the new 4.3 s start within the ±0.5 s tolerance. It has the wrong type and does not contain the pedestrian, so it is a coincidental overlap, not a detection. Its types are right for only 5 of 7 and participant recall is 0.79, against 6/6 and 0.92 now.

### Remaining limitations
* **000237 is missed.** The truck's own evidence is a shape change at 1.0 s and braking at 1.87 s; it keeps sliding, so it never "stays down". That is not enough under rules that keep the no-incident clips clean. YOLO-World can't localize the median at 480×360. → Phase 4 VLM.
* **LAPD is rank 4 and `uncertain`.** Camera-motion candidates on parked cars outrank it.
* ~~Privacy residual / over-masking~~: **fixed**. See "Privacy fixes after the Phase 3 audit".
* Ambiguous own-evidence path, seen only in a synthetic case: a pivot can use its own one-sided break. No effect on the development clips.
* **No held-out data:** every number is a development fit. 08PPP is still unlabelled.

## Privacy fixes after the Phase 3 audit (2026-12-02, approved by the user)
The Phase 3 label review found two Phase 1 masking errors. Both are fixed with general rules by `scripts/fix_privacy.py`, which checks every clip and re-renders only those whose mask log changes.

| Finding | Root cause | Fix | Result |
|---|---|---|---|
| **LAPD:** the struck pedestrian's head was **unmasked** from 5.37 s to the end of the clip. Lying, then on hands and knees, her head was covered in only 5 of the 23 frames where a person detector finds her. | The face and person detectors miss a person lying down or crouching. Phase 2 lost her for the same reason. | Phase 3's vanish probe records her **verified lying boxes**. Starting from those, she is followed frame by frame:<br>• low-threshold person detection (bicycle/motorcycle classes included, because falling people are often scored as those) in a crop that moves with her;<br>• **backwards** to the frame after she vanished, **forwards** to the clip end;<br>• re-acquired after she is hidden behind the car (the search window grows while she's unseen; stop after 3 s unseen).<br>The **whole body box** is masked:<br>• never smaller than her typical size, because partial detections drift small;<br>• gaps interpolated (up to 3 s if she stayed put);<br>• the 2 frames of the fall itself get the union of her last standing and first lying box. | 447 frames masked (161–607), detector `lying_person_follow`. **All 23 person detections in that period now have ≥ 50% of the head area masked** (it was 5/23). Cost: frames 161–164 over-mask the sedan's front. A first version locked onto a different pedestrian; that was caught in review and replaced by the start-from-verified-box design. |
| **000339 f60–64:** one blur covered the minibus, the thrown pedestrian and the bystanders right at the impact, hiding the key evidence. | The "lying person → blur the whole box" rule fired on a person box that had merged with the minibus front: 287×204 px, 6.4% of the frame. | `privacy.lying_regions`: a "lying" box wider than 12% of the frame and over 3% of its area is masked as **head-sized squares at both ends** (a lying person's head is at one end), not whole. Applied in the detector for future runs, and to existing logs. Only this one box (of all 13 clips) met the condition. | The bus and the impact are visible again; the end square still covers the thrown pedestrian. |

* **Re-rendered:** `anonymized_video.mp4` and keyframes (Phase 1); detection and tracking videos, contact sheet and trajectory plot (Phase 2, through the new `render_phase2_visuals`, the same code as `run_phase2`); and all Phase 3 outputs. Old logs are kept as `mask_log.before_privacy_fix.csv`.
* **Checks:**
  * 78 tests pass (new: `test_oversized_lying_box_is_masked_at_both_ends_not_whole`);
  * Phase 2 passes 17 checks on 13/13 clips, and Phase 3 passes 15 on 13/13;
  * Phase 3 scores are unchanged.
* **The residual audit is unchanged for both clips:**
  * 000339: 4 uncovered hits, all the "crash tube" watermark;
  * LAPD: 4 hits, the same small car-body "plate" false positives reviewed in Phase 1.

## Needs from you
* **Approve or correct the draft reference labels** in `data/labels/*.yaml`: impact time, type, participants and rough event order. The plan asks for your hand labels here. Mine come from frame-by-frame review, but the times are ±0.2–0.3 s, and 0IPAg and 000351 are low-confidence.
* Optional: more no-incident and near-miss clips, so the thresholds can be checked on data they weren't tuned on.
