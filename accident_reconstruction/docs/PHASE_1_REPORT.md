# Phase 1 report: frames and privacy masking (2026-12-01)

## What was built
| Piece | File | What it does |
|---|---|---|
| Frame index | `src/accrecon/preprocessing.py` | Indexes every frame of the original video (native FPS) with its container timestamp, flags VLM keyframes every 0.5 s (anchored to exact multiples, so no drift), and re-decodes the video to check the index. |
| Privacy masking | `src/accrecon/privacy.py` | Pass 1 detects regions on the original frames and writes `mask_log.csv` (boxes only). Pass 2 renders the masked video and masked keyframes from that log, so masking can be re-tuned without re-detecting (`--reuse-mask-log`). |
| Phase runner | `src/accrecon/phase1.py`, `scripts/run_phase1.py` | Per clip: frame index, mask log, `anonymized_video.mp4`, masked keyframes, contact sheet, before/after grid, `summary.json`, `report.html`, run record. |
| Residual audit | `scripts/audit_masks.py` | Re-runs the face/plate detector at a higher resolution (1600) on the masked keyframes. Anything still found is a candidate miss and is cropped for inspection. Also writes `outputs/phase1_index.html`. |

### Masking layers (all configured in `config.yaml` under `privacy`)
1. **Primary: H-Held YOLO26m face + licence-plate detector** (AGPL-3.0). Before loading, I scanned the pickle's referenced globals without executing it: only torch, ultralytics, numpy and collections. Run at **two input sizes, 960 and 1600** (union of boxes), with a low confidence threshold (0.15) to favour over-masking. The 1600 pass was added after the first audit (see Results).
2. **YuNet face fallback** (MIT) for larger, closer faces.
3. **Head-from-person fallback.** Every COCO `person` detection gets its head region blurred (top 22% of the box, 70% of its width). If the box is wider than about 0.9× its height (a person lying down), the **whole box** is blurred. Without this, faces in CCTV are usually too small for a face detector.
4. **Temporal hold:** each region is also applied for 2 frames either side, to cover detector flicker. Boxes are expanded by 20% and given a strong double Gaussian blur.

No face recognition, no plate OCR. The mask log stores boxes and confidences only.

### Design decisions taken
* **CV frames are not written to disk** (`write_cv_frames: false`). Detection and tracking decode the original video through `frame_index.csv`. This avoids duplicating gigabytes of JPGs, and the mapping back to the original stays exact.
* **Masked keyframes only.** Sparse VLM keyframes are written after masking and never raw.
* The **before/after grid shows unmasked pixels** (the plan requires it for review) and is labelled local-only.
* **Plate fallback** (Intel localizer) was not needed: adding the 1600 px primary pass recovered the misses (see Results).
* **Outputs live inside OneDrive.** Syncing used about 2 CPU cores during the run; consider moving `outputs/` out of OneDrive before Phase 2.

## Results (2026-12-01)

### Run
13 clips, 4,595 frames: 12 real clips plus the synthetic fixture. No errors. Runtime was CPU only, about 1.5–3.5 s/frame when plugged in (11 s/frame on battery or while OneDrive was syncing).

| clip | type | frames | fps | keyframes | timestamp check | face/head regions | plate regions | frames masked |
|---|---|---|---|---|---|---|---|---|
| synthetic_001 | vehicle_vehicle | 150 | 25 | 13 | ok | 0 | 0 | 0 |
| cadp_0IPAgFHyRVI | vehicle_vehicle | 360 | 29.63 | 26 | ok | 50 | 841 | 352 |
| cadp_08PPPXtzN4A | unclear | 640 | 29.96 | 44 | ok | 43 | 3,318 | 640 |
| cadp_000264 | single_vehicle | 116 | 30* | 9 | ok | 89 | 317 | 116 |
| uadetrac_MVI_39501 | no_incident | 540 | 25 | 45 | ok | 12,208 | 10,654 | 540 |
| uadetrac_MVI_39511 | no_incident | 380 | 25 | 32 | ok | 15,052 | 3,750 | 380 |
| uadetrac_MVI_39361 | no_incident | 500 | 25 | 41 | ok | 9,282 | 5,902 | 500 |
| uadetrac_MVI_40773 | no_incident (night) | 500 | 25 | 41 | ok | 11,170 | 2,558 | 500 |
| cadp_000339 | vehicle_vru | 157 | 30* | 12 | ok | 1,927 | 67 | 157 |
| lapd_NR24259dc | vehicle_vru | 608 | 29.97 | 42 | ok | 503 | 1,375 | 608 |
| cadp_000351 | vehicle_vru | 425 | 25* | 35 | ok | 978 | 2,718 | 425 |
| cadp_000237 | vehicle_object | 112 | 30* | 9 | ok | 2 | 114 | 84 |
| cadp_000198 | vehicle_vru | 107 | 30* | 9 | ok | 396 | 324 | 107 |

\* CADP frame-folder clips have no container FPS. 30 is assumed; 25 for 000351 was estimated from the on-screen clock. Absolute timings on these clips carry that uncertainty.

**Timestamp gate:** every index matches a fresh decode of the original video. Frame counts are equal, timestamps are monotonic, and the max error is 3.3e-7 s.

**Region counts** are per frame, so one person visible for 500 frames counts 500 times. The UA-DETRAC scenes are busy (bus stops, crossings with dozens of pedestrians). Review of the before/after grids showed these are real heads and plates, not noise.

### Residual audit and what it changed
The audit re-detects on the **masked** keyframes. Each hit is classed as one of:
* *covered*: at least 50% inside an existing mask, meaning the detector is re-finding the blurred plate or face shape;
* *uncovered*: a candidate miss.

Uncovered hits are further split into *legible-size* (plate ≥ 20 px or face ≥ 8 px wide) and smaller, which is below any practical identification size.

**Audit 1** (masking at 960, audit at 1600) found **real misses**, all small or far plates:
* the near taxi's lit plate on the night clip, in about 20 keyframes;
* a VW front plate (46×49 px) on the LAPD clip;
* blue plates of 20–28 px on 39501 and 39511.

On the flagged frames, the primary found 0/14 of these at 960, 5/14 at 1280 and 11/14 at 1600 (1.0, 1.0 and 1.8 s/frame).

**Fix:** primary now runs at 960 **and** 1600. `scripts/augment_mask_log.py` added the 1600 pass to the existing logs and re-rendered everything: about 31,700 extra regions across all clips.

**Audit 2** (masking at 960+1600, audit at 1920; stricter than masking):

| clip | keyframes | hits | covered | uncovered | legible-size uncovered |
|---|---|---|---|---|---|
| synthetic_001 | 13 | 0 | 0 | 0 | 0 |
| cadp_0IPAgFHyRVI | 26 | 4 | 0 | 4 | 2 |
| cadp_08PPPXtzN4A | 44 | 28 | 4 | 24 | 14 |
| cadp_000264 | 9 | 0 | 0 | 0 | 0 |
| uadetrac_MVI_39501 | 45 | 43 | 26 | 17 | 1 |
| uadetrac_MVI_39511 | 32 | 15 | 10 | 5 | 0 |
| uadetrac_MVI_39361 | 41 | 22 | 11 | 11 | 0 |
| uadetrac_MVI_40773 | 41 | 38 | 14 | 24 | 10 |
| cadp_000339 | 12 | 5 | 0 | 5 | 5 |
| lapd_NR24259dc | 42 | 6 | 2 | 4 | 3 |
| cadp_000351 | 35 | 16 | 15 | 1 | 1 |
| cadp_000237 | 9 | 0 | 0 | 0 | 0 |
| cadp_000198 | 9 | 0 | 0 | 0 | 0 |

Uncovered hits fell from 279 to 95, and legible-size ones from 66 to 36. All 36 crops were inspected by hand.

**False positives (33 of the 36):**
* the "crash tube" watermark text on 000339 (all 5);
* car body parts and roof racks on 0IPAg, LAPD and 40773 f100;
* smeared, unreadable rear ends next to existing masks on 08PPP (the snowy highway clip, heavy motion blur);
* one 9×14 px partially turned head on 39501.

**Real residual (1 object, 3 hits):** the night taxi's illuminated plate on **uadetrac_MVI_40773**, in 3 keyframes (f225, f413, f450).
* It is overexposed into white blobs, and no characters are readable at native resolution.
* Its frames are not individually masked because the detector misses this lit plate at 960 and 1600 and finds it only at 1920.

**Gate verdict:** passed with one documented residual. No readable face or plate was found in any masked keyframe. The audit is a keyframe sample (one frame in about 12) using the same detector family as the masker, so it is evidence, not proof.

### Known limitations and next fixes
* **Per-frame plate detection is not temporally consistent** for a vehicle near the detector's limit (the 40773 taxi).
  * Planned fix in Phase 2, once tracking exists: **track-based plate masking**.
  * If a plate is detected on a tracked vehicle in any frame, its plate region is propagated along that track to every frame.
  * This also covers flicker gaps longer than the ±2-frame hold.
* Head-from-person masking blurs heads even when they face away, which is over-masking by design.
* Masked keyframes and video are for display and the VLM only. Detection and tracking in Phase 2 run on the original frames through `frame_index.csv`, as planned.
* `before_after.jpg` contains unmasked pixels and stays local.

### Where to look
* `outputs/phase1_index.html`: all clips with their audit numbers, linking to each clip's `phase1/report.html` (contact sheet, before/after grid, summary).
* `outputs/<clip>/phase1/audit/`: crops of every uncovered audit hit.
* `outputs/phase1_audit.json`, `outputs/phase1_run.log`, `outputs/phase1_augment.log`.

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
