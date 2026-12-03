# Draft label verification (2026-12-02)

Every draft label in `data/labels/*.yaml` was checked against the **masked** video. I used dense, timestamped frame sheets: 16 frames per window, roughly every 2–5 frames, cropped to the event. The provisional label in `data/manifest.csv` was used for comparison.
**Update 2026-12-02: you approved all proposals; they are now APPLIED to the label files** (each file has a `revision` and a `previous` field; originals are in `outputs/_baseline_phase3/labels_before_corrections/`). The 000237 second-party question and 08PPP are still open; the privacy findings are fixed.

| clip | draft label | what the video shows | verdict | proposed change (needs your OK) |
|---|---|---|---|---|
| cadp_000198 | vehicle_vru, 1.3–1.6 s | The motorcycle comes into view beside the sedan at 1.03 s. It's pressed against the sedan's right side from about 1.10–1.17 s, and the rider and bike are on the road from about 2.2 s. | **Start ~0.2 s late** | interval **1.1–1.6 s** (the manifest's f30–42 = 1.0–1.4 s agrees on the start) |
| cadp_000264 | single_vehicle, 1.0–1.9 s | Loses balance about 0.93–1.03 s; goes down 1.13–1.33 s; on the ground by 1.47 s. Two riders. | **Correct** | optional tightening to 1.0–1.5 s |
| cadp_000237 | vehicle_object, 1.2–1.6 s | The truck swerves across lanes from 1.07 s and is sideways by 1.23–1.37 s. It hits the median at about 1.5–1.7 s (dust starts at 1.70 s) and slides along it to about 2.7 s. It bends a light pole at about 2.67–2.83 s and tips over by 3.3 s. | **Mostly correct; AMBIGUOUS second party** | interval **1.2–1.8 s**; event order should add the pole (~2.7–2.8 s). **Your decision:** at 1.87–2.03 s a silver car (V16/V33) is right at the truck's front by the median and drives on slowly. Contact can't be confirmed at 480×360. Keep `vehicle_object`, or record a possible secondary vehicle_vehicle contact? |
| cadp_0IPAgFHyRVI | vehicle_vehicle, 1.9–2.5 s | Two vehicles collide at the top centre at about 1.76–1.89 s. The silver one rolls across 2.0–2.5 s. The white pickup tips over on the left 2.5–3.5 s. The rolling vehicle comes to rest against a dark SUV on the right at about 3.1–3.5 s (a secondary impact). | **Start ~0.1 s late**; the manifest's 2.5–3.5 s is the aftermath | interval **1.8–2.5 s**; event order should add the secondary impact (~3.1–3.5 s). Participant IDs stay low-confidence (ID switches at 352×240). |
| cadp_000339 | vehicle_vru, 1.8–2.4 s | The pedestrian steps into the road 1.3–1.67 s, is struck at the bus front at about 1.77 s, and is thrown 1.87–2.23 s. | **Correct** | none |
| lapd_NR24259dc | vehicle_vru, 5.3–6.0 s | **The footage freezes from 4.37 s to 5.34 s (frames 131–160).** The frozen frame shows the pedestrian directly in front of the slowly moving sedan. When it resumes at 5.41 s she is already on the ground and the camera has moved. **The impact itself is not in the footage.** | **Interval wrong** (it describes only the aftermath) | interval **4.3–5.5 s**, with a note: *impact not visible (freeze / edit 4.37–5.34 s)*. Type and participants are correct. |
| cadp_000351 | vehicle_vru, 5.0–6.3 s, low confidence | Zoomed review: the blue pickup enters at 4.92 s and strikes the pink-shirted motorcyclist (B4) at about **5.00–5.12 s**. The rider is carried on the pickup's front until about 5.5 s and is on the road by 5.6 s. The red-shirt rider in the foreground is not involved. | **Correct**, and now clearly visible | confidence low → **medium**; optional end 5.9 s. The manifest's f102–136 (4.1–5.4 s) is less precise. |
| cadp_08PPPXtzN4A | unclear, no interval | Several cars skid on snow (seen in Phase 2). | **Unlabelled** | Needs a decision: label specific skid events, or exclude this clip from scoring (it is excluded now). |
| uadetrac_MVI_39501 / 39511 / 39361 / 40773 | no_incident | One frame per second over the whole clip, plus dense views where false candidates once appeared: ordinary traffic and pedestrians. UA-DETRAC contains no accidents. | **Correct** | none (sparse review can't exclude a sub-second event) |

## Findings outside the labels (from this review). Both are FIXED (2026-12-02, scripts/fix_privacy.py; see docs/PHASE_1_REPORT.md)
* **Privacy, Phase 1 residual (LAPD):** at 5.41–5.54 s the lying pedestrian's head is **not blurred** in `anonymized_video.mp4`. The face detectors miss people lying down, which is the same weakness that made Phase 2 lose her. The Phase 3 probe boxes (`phase3/vanish_probes.json`) could feed the mask log, as Phase 2's plate propagation does. That is a Phase 1/2 re-render and needs your go-ahead.
* **Over-masking, Phase 1 (000339):** at 2.03–2.13 s, right at the impact, a large blur rectangle covers most of the bus and the pedestrian. It hides key evidence from the Phase 4 VLM.

## Why the IDs in the participant lists still hold
The confirmed participant IDs were re-checked against these frames:
* 000351: B4 (the pink-shirted rider, top of frame) → V58 → V76, plus the pickup V64;
* LAPD: P1 (+ P2) and V13;
* 000198: P3 → V11 → V13, plus V9;
* 000339: the minibus and P3 → P20 → P22 → B1.

All match what is visible.
