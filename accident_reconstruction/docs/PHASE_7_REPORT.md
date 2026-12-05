# Phase 7 report: evaluation and packaging (built and audited 2026-12-05)

## What this phase does
The plan for Phase 7: *metrics across all clips (per incident type), README, clean-setup demo run,
limitations/future work*; gate: *the demo runs from a clean setup on a known sample clip*. This phase delivers:
1. **Metrics for every stage, per incident type**, with development and held-out clips kept apart:
   `scripts/eval_phase7.py` writes `outputs/phase7_metrics.json`, `outputs/phase7_report.html` and the generated
   tables in [`PHASE_7_METRICS.md`](PHASE_7_METRICS.md).
2. **Five held-out clips** that were never used to tune anything, run through the frozen pipeline (Phases 0–6,
   with the VLM on the GPU server): two normal-traffic clips (false-alarm test) and three CADP incident clips
   (added later the same day, labels frozen before any run).
3. **Independent detection and tracking scores** against the UA-DETRAC annotations (not this project's labels).
4. **A reproducible setup:** pinned package versions (`requirements-lock.txt`), every weight file and the demo clip
   pinned by URL and SHA-256 (`scripts/fetch_assets.py`), and a known-clip demo (`scripts/demo.py`).
5. **The demo, run from a clean setup:** a fresh copy of the repository (exactly the files git tracks), a new
   virtual environment, weights copied into an empty folder and hash-checked, then the full pipeline on the LAPD
   clip, compared with the expected result.
6. **App screenshots** (`docs/img/phase7_*.png`) and the limitations and future-work list below.

## How it works
| Step | File | What happens |
|---|---|---|
| Held-out clips | `scripts/build_clips.py` (Commons section), `data/manifest.csv` (`split = test`), `data/labels/commons_*.yaml` | Clips cut from Wikimedia Commons videos at fixed spans; labels drafted from a contact sheet **before** any stage ran, frozen by SHA-256 (below). |
| Detection/tracking scores | `src/accrecon/evaluation.py` | UA-DETRAC protocol: IoU ≥ 0.5, optimal one-to-one matching per frame (`lap`), predictions mostly inside "ignored" regions dropped. MOTA, IDF1 (one global identity assignment), ID switches, mostly tracked/lost. Unit-tested on hand-built cases. |
| Stage metrics | `scripts/eval_phase7.py` | Reuses `eval_phase3.evaluate` and `eval_phase5.evaluate` (no second scorer) and adds preprocessing, privacy audit, VLM (from `data/labels/phase4_review.yaml`), verification, factors, report checks, runtime and the end-to-end outcome per clip. |
| Assets | `scripts/fetch_assets.py` | Downloads (or `--from <folder>` copies) the 5 weight files and the public demo clip; any file whose SHA-256 differs is rejected. |
| Demo | `scripts/demo.py` | Runs the **same background-job pipeline the app uses** in-process, then checks the Phase 3 windows against `tests/fixtures/demo_expected.json` and runs the 17 Phase 6 report checks. |

## Held-out clips: normal traffic
At first no usable held-out **incident** clip was available locally (CADP 000318 has only the aftermath frames, the
other CADP segments are dashcam footage, and the other LAPD releases cut between cameras and add red-circle
overlays). So the held-out set tests **false alarms** on two never-seen, difficult normal-traffic scenes:

| Clip | Source (CC BY-SA 4.0) | Why it is hard | Label SHA-256 (frozen before any run) |
|---|---|---|---|
| commons_chiangmai_intersection (14.5 s, 1080p) | "A intersection with traffic in Chiang Mai, Thailand", Amada44 | dense motorcycles turning; a rider stops in the foreground | `a8204c61…4a30` |
| commons_adare_roundabout (20 s of 52 s, 720p) | "Adare Roundabout 2016-09-03 08 795", Chris Light | close passes; a truck fills the view | `6ea22e44…0c4f` |

**Results (nothing was tuned on them):**
* **Adare:** no candidate window; the clip abstains.
* **Chiang Mai: Phase 3 raised 2 false candidate windows.**
  * Both come from small, distant two-wheelers and cars in the queue. Their boxes overlap in the image (depth
    ambiguity) and their tracks break as they pass behind each other.
  * The VLM (Qwen3-VL-8B, on the GPU server) called both windows `no_incident`. Phase 5 therefore sent both incident
    claims to **manual review** (conflicting evidence, Weak) and named **no contributing factors**.
  * End to end, no false incident is reported, but a reviewer sees 2 flagged windows.
* **Privacy on held-out:** the automated audit flagged 26 legible-size hits. I inspected every crop: all are
  plates that are already blurred (the mask box is slightly offset, so it counts as "uncovered"), the back of a
  helmet, or a few pixels of noise. **0 real residuals.**
* **What it means:** the 0/4 false-alarm result on the development clips was a development fit. On a new, dense
  two-wheeler scene the candidate rules do fire. The later stages caught it (VLM disagreement leads to review, and
  review means no factors), which is the layered design working, but the held-out false-alarm rate of Phase 3 alone
  is **1 of 2 clips**.

## Held-out incident clips (added 2026-12-05, after the owner's go-ahead)
Four CADP clips noted in Phase 0 but never used (000309, 000222, 000087, 000246) were downloaded from the CADP
Drive (`Dataset/manual/extracted_frames`). Procedure, in this order:
1. Contact sheets of the **original frames**, then a label per clip with type, interval, event order, and each road
   user fixed by **a box in one frame** (track IDs don't exist before Phase 2).
2. Labels **committed and frozen by SHA-256 before any stage ran** (commit `8d90382`, 15:50 IST; the first stage
   started at 15:52).
3. Phase 0 vetting and preview, then Phases 1–3 on the laptop, Phase 4 (Qwen3-VL-8B) on the GPU server for the one
   window, Phases 5–6, privacy fixes and the residual audit. **No threshold, rule, prompt or label was changed.**
4. After Phase 2, `scripts/map_participants.py` turned each frozen box into the track ID with the highest IoU in
   that frame (IoU ≥ 0.3; one ID per road user; post-impact fragments not added, which can only lower the scores).
   It appends `participants` and `participants_mapped`. Removing that appended block gives back the frozen text
   byte for byte. Hashes are of the LF bytes as committed.

**Excluded before any run: 000087.** It has only 43 frames at 320×160, the camera pans between frames 5 and 12,
and cars move about 35 px per frame, so the real frame rate is roughly 3–5 fps. The 30 fps the pipeline assumes for
CADP frames would make every time and speed meaningless. Phase 0 rejected clips on the same grounds (handheld Commons
clips, multi-camera LAPD releases). The decision came from the footage alone, not from any pipeline output.

| Clip | Label (frozen) | Label SHA-256 | Why it is hard |
|---|---|---|---|
| cadp_000309 (7.0 s, 1280×720, red-light camera, Knoxville) | vehicle_vehicle, 2.85–3.3 s: a white sedan turning across the junction strikes a dark SUV, which spins | `f30c1d2d…9382` | two white cars overlap just before the impact |
| cadp_000222 (9.1 s, 1280×720) | vehicle_vehicle, 1.3–2.0 s (confidence medium): two dump trucks collide, both overturn | `0cb5ed28…ec1b` | the moment of contact is **hidden** behind the white truck; dust and spilled earth afterwards |
| cadp_000246 (2.9 s, 400×296, roundabout) | vehicle_vru, 1.2–1.9 s: two motorcycles collide and both riders fall | `2532142f…1b9a` | two-wheeler against two-wheeler (the taxonomy has no such type; `type_note` in the label) |

All three vetted as fixed cameras (p95 shift ≤ 0.56 px). The label for 000246 guessed the camera "may pan slightly".
Vetting measured 0.04 px, so the manifest was corrected. The label stays frozen as written.

**Results (nothing tuned):**

| Clip | Phase 3 | Phase 4 (VLM) | Phase 5–6 (report) | End to end |
|---|---|---|---|---|
| cadp_000309 | **no candidate** (13 single-track signals, no contact) | not run (no window) | abstains | **MISSED** |
| cadp_000222 | 1 candidate, **5.2–6.5 s, single_vehicle** (aftermath, wrong road users) | describes the overturned truck and spilled load; calls it single_vehicle | the incident claim is "supported" but flagged for review, and **1 factor** is named: loss of control without a second road user, Moderate, with "a collision with something outside the view" as an alternative | **MISSED, with a factor on an unrelated window** |
| cadp_000246 | **no candidate** (3 signals) | not run (no window) | abstains | **MISSED** |

**Phase 3 recall on held-out incidents: 0/3** (development: 6/7). Why each was missed (diagnosed from the outputs; not fixed, because a fix tuned on these clips would make them development clips):
* **000309:** until frame 88 the tracker sees the two white cars as **one box** (V7). The striking sedan gets its own
  track (V8) only after the impact, and its box never overlaps the SUV's (they meet side to side). A partner born
  mid-scene is also discounted by the rules. Only the SUV's own direction change (2.7 s) is measured, and one
  kind of evidence is never enough. The frozen box for the sedan matched no track (best IoU 0.15), so it stays unmapped.
* **000222:** the orange truck's track (V1) is lost at frame 27 when it passes behind the white truck, so the contact
  has no partner. The only window comes later, from fragments of the overturned trucks (V27, V29, V30), and the rules
  read it as a lone vehicle overturning.
* **000246:** both motorcycles are tracked (B1, B2) and their boxes touch at frame 34–38, but **the contact rule only
  pairs a vehicle with another road user**; two two-wheelers are never paired (`candidates.contact_signals`). This is
  a scope gap, not a tuning issue: the design never covered two-wheeler-against-two-wheeler collisions.

**What it means:**
* The development scores (6/7 found, 0/4 false alarms) **did not transfer**. On five never-seen clips the candidate
  stage missed all 3 incidents and raised false windows on 1 of 2 normal-traffic clips.
* No false incident is reported on the no-incident clips.
* On the missed incident 000222 the report does say something wrong: a single-vehicle loss of control at the wrong
  time. It is marked for review and lists the collision as an alternative.
* The weak points are the tracker and the contact rule, not the later stages: crashes involving merged boxes,
  occlusion or two-wheelers never become a candidate.

## Results (full tables in [`PHASE_7_METRICS.md`](PHASE_7_METRICS.md))
**End to end** (development: 11 scored clips; held-out: 5):

| Metric | Development | Held-out |
|---|---|---|
| Incident found by Phase 3 | 6/7 | **0/3** |
| Phase 3 false-alarm clips | 0/4 | **1/2** |
| Incident claim found and kept (verified, or flagged for review) | 6/7 | **0/3** |
| Missed incident clips whose report names a factor on an unrelated window | 0 | 1 (000222) |
| No-incident clips: no incident reported | 4/4 | 2/2 (1 with 2 windows flagged for review) |
| False incidents in the final reports | 0 | 0 |
| Mean window-start error (Phase 3) | 0.61 s | – |
| Incident-claim start vs labelled interval (mean distance) | 0.28 s | – |
| Participant recall (Phase 3) | 0.92 | – |

**Per incident type (development):**
* vehicle–VRU: 4/4 found (3 at top-1), VLM key event correct 2/4.
* vehicle–vehicle: 1/1, VLM 1/1.
* single vehicle: 1/1, VLM 1/1.
* vehicle–object: **0/1** (000237 missed).

These are one to four clips per type, so they are descriptive only.

**Stages:**
* **Preprocessing:** every clip is fully indexed, contiguous and with increasing timestamps. LAPD's container header
  says 609 frames, but 608 decode; 608 are indexed.
* **Privacy:** 471 masked keyframes audited automatically. The only real residual found by hand inspection remains
  the illuminated taxi plate at night in uadetrac_MVI_40773 (Phase 1). The three held-out incident clips gave 3
  legible-size hits (all in 000309): two plates already under a grey mask (the audit box is offset) and a yellow
  signal box. No real residual. The lying-person fix added no masks: the fallen riders in 000246 stay tracked as people.
* **Detection** (UA-DETRAC ground truth, 2 clips):
  * recall **0.63 / 0.87**; by box height, large 0.95–1.00, medium 0.92–0.99, **small (< 40 px) 0.41–0.65**;
  * precision 0.75–0.76 is a **lower bound**: on inspection, the "false positives" are mostly real vehicles that
    UA-DETRAC does not annotate (far carriageway, vehicles cut by the image edge).
* **Tracking:** MOTA 0.41 / 0.49 (lowered by the same unannotated vehicles), IDF1 0.69 / 0.78, 6 and 1 ID switches.
  9/28 and 12/13 ground-truth vehicles are mostly tracked.
* **VLM** (15 windows: 12 development + 3 held-out):
  * valid JSON 15/15 (13/15 on the first answer);
  * type correct 4/6 and key event correct 4/6 on true windows;
  * false windows rejected 5/6 (the held-out 2/2 included);
  * the held-out 000222 window is an aftermath window: the overturned truck is described correctly, the type
    (single_vehicle) is wrong;
  * where the key event is stated, it starts inside the labelled interval (4/4);
  * 1 event blocked for forbidden content.
* **Verification:**
  * 88/88 invalid test claims rejected (66 development + 22 held-out);
  * 57 claims in the final reports: 95 % cite a computer-vision measurement, 100 % of cited evidence IDs exist,
    and 0 unsupported claims are reported;
  * factors: none forbidden, all with alternatives, abstention on every no-incident clip; **one wrong factor** on
    the held-out incident clip 000222 (see above).
* **Reports:** every report passes all 17 checks.

## Clean-setup demo (the gate)
* **Setup:**
  * a fresh copy of the repository, containing only what git would commit (1.1 MB, no outputs, no footage);
  * a new venv (Python 3.12.10), installed from `requirements-lock.txt` in about 10 minutes, `pip check` clean;
  * `ACCRECON_WEIGHTS_DIR` pointing to an empty folder; `fetch_assets.py --from …` filled it, with all 6 files
    hash-verified.
* **Tests:** 161 passed, 12 skipped (the real-footage regression tests skip without footage, as designed).
* **Demo:** `python scripts/demo.py` on the public-domain LAPD clip finished all 7 stages in **5,583 s**:
  * masking 3,983 s, tracking 862 s, Phase 3 with the privacy fix 701 s, Phases 4–6 under 20 s;
  * same 608 frames;
  * **all 4 expected candidate windows reproduced, with identical track IDs**;
  * the privacy fix (now inside the pipeline) produced the same 447 lying-person masks, and the mask log is
    identical to the development run apart from line order;
  * the report passes 17/17 checks.
  * **DEMO PASSED.**
* **No GPU there,** so the VLM step was recorded as not run. See error 2 below for what that exposed.
* **Gate met:** the demo runs from a clean setup on a known sample clip and reproduces the known result.
* **Not part of the clean run:** Ultralytics keeps its own user settings file. The CLIP encoder came from the pinned
  copy, not from that cache.

## Errors and gaps found and fixed in Phase 7
| # | Error / gap | Root cause | Fix |
|---|---|---|---|
| 1 | **Privacy: uploads processed by the app never got the lying-person / oversized-mask fixes** | The fixes lived only in `scripts/fix_privacy.py`, run by hand after Phase 3; the background pipeline skipped them | Moved to `src/accrecon/privacy_fix.py`; the pipeline applies them after Phase 3, before anything goes to the VLM (test checks the order). The refactor reproduces LAPD's 447 masks byte for byte |
| 2 | **Without a GPU, false windows were verified and factors named** (clean demo: LAPD false window #1 "supported, Moderate", 8 factors) | Nothing but CV signals checked the window when the VLM did not run | No VLM answer for a window → its incident claim goes to manual review with the caveat "no visual check", so no factors are named. Development outputs are byte-identical (the VLM ran on every development window); the demo now reports 4 review windows and 0 factors. Regression test added |
| 3 | `eval_phase5.py` credited the wrong LAPD window (approach #2 instead of the strike #4) | It took the first overlapping claim | Same rule as `eval_phase3`: most labelled road users, then status, then rank. Only LAPD changed; no Phase 5 number changed |
| 4 | `eval_phase3.py` silently mixed held-out clips into the development scores | It scored every manifest clip | `--split` (default `dev`); the published Phase 3 numbers reproduce exactly |
| 5 | Package versions not pinned | `requirements.txt` had names only | `requirements-lock.txt` (the exact environment of every result) |
| 6 | Weight download URLs and hashes recorded nowhere | Downloaded by hand in Phase 0 | `scripts/fetch_assets.py`: URL + SHA-256 for every weight file, the CLIP encoder and the demo clip |
| 7 | Weights folder could only be changed by editing the config | — | `ACCRECON_WEIGHTS_DIR` environment override |
| 8 | `audit_masks.py --clip-id` erased every other clip's audit (a documented gotcha) | It rewrote the file with only those clips | It now merges, and records the audit settings per clip |
| 9 | The clean install failed in a deep folder (`OSError … No such file or directory`) | torch 2.15 ships files with very long paths; Windows' 260-character limit | Documented in both READMEs (short venv path, or enable long paths) |
| 10 | Report summary said "conflicting evidence" for every review claim | One fixed template | "needs manual review (reason in the caveat)"; the abstention reason now also mentions claims awaiting review |
| 11 | The app said a clip takes "5–30 minutes" | Estimate from small clips | Measured figures (a 20 s 1080p clip took about 1.5 hours) plus what happens without a GPU |
| 12 | Held-out run: I skipped Phase 0 (vetting and preview) at first | My step order | Phase 6 failed on the missing metadata, so the error was caught. Vetting then marked the trimmed Adare clip as a moving camera, so Adare was re-run as the frozen rules say (still 0 candidates) |
| 13 | A cut Commons clip came out at 24.65 fps instead of 25 | The ffmpeg cut kept a variable frame rate | Constant frame rate at the source rate |
| 14 | Held-out labels can't name track IDs (they don't exist before Phase 2), but the scorers need them | Labels were always written after tracking | Road users frozen as a box in one frame; `scripts/map_participants.py` does the IoU lookup after Phase 2 and only appends, so the frozen text stays intact. Test added |
| 15 | The first mapping run rewrote the labels with Windows line endings, so the frozen hashes no longer matched | Python text mode on Windows turns `
` into `
` | The script now reads and writes bytes and refuses a CRLF file; line endings restored, all three frozen texts verified byte for byte against commit `8d90382`; the test checks raw bytes |
| 16 | A missed incident clip whose report names a factor on another window was scored as a plain "MISSED" | The end-to-end outcome only looked at the matching claim | New outcome "MISSED, N factor(s) named on an unrelated window" and a summary count `incident_clips_with_factors_on_unrelated_window` |
| 17 | Re-running Phase 0 vetting marked two held-out reports as out of date | `vet_clips.py --preview` rewrites every clip's `input_metadata.json` (the held-out notes text had changed) | Those two reports regenerated; content identical apart from metadata and time stamp (checked). Note: run vetting before reports, or regenerate them after |

The app also gained deep links (`?clip=…`, `?page=…`), and the Jobs page links each finished job to its review page.

## Software tests (not model performance)
* **9 new Phase 7 tests:**
  * IoU and assignment;
  * perfect, missed and ignored-region cases;
  * an ID switch lowering IDF1;
  * identity continuity;
  * privacy fixes in the pipeline order;
  * no VLM leads to no verified window;
  * the participant mapping (best IoU, unmapped below 0.3, frozen bytes kept, never mapped twice).
* **Full suite: 175 passed.** In the clean setup (before the held-out incident clips): 161 passed, 12 skipped.
* **Checks:** Phases 2–5 pass on all 18 clips; Phase 6 passes on all 19 reports (the upload test job included).

## Limitations
* **Data:**
  * 13 development clips, with only 1–4 per incident type; every threshold was tuned on them.
  * The held-out set is small: 3 incident clips and 2 normal-traffic clips. **Phase 3 found 0/3 held-out incidents**,
    so the development recall (6/7) is a development fit, not an expected performance.
  * Labels are assistant-drafted: development labels owner-approved, held-out labels still to be confirmed.
  * CADP frame rates are assumed.
* **Phase 3 fires on dense two-wheeler traffic** (held-out Chiang Mai). Image-space box overlap is not contact; the
  depth and occlusion guards do not cover small distant road users in queues.
* **Phase 3 misses crashes the tracker can't separate** (held-out): two cars merged into one box until after the
  impact (000309), a partner hidden behind the other vehicle (000222), and **two-wheeler-against-two-wheeler
  collisions, which the contact rule never pairs** (000246).
* **Detection:** small, distant vehicles (under 40 px tall) are found only 41–65 % of the time; night footage is
  weaker.
* **Tracking:** ID switches and breaks at impacts. Track links are suggestions for a reviewer, never automatic.
* **VLM:**
  * it needs a ≥ 16 GB GPU (about 30 s per call on a V100);
  * the type step is weak (4/6);
  * box localization is poor;
  * statements are only as good as the evidence package.
* **Without a GPU** (the app on this laptop), nothing visually checks a window: every window goes to review and no
  factors are named. This is safe, but much less useful.
* **Verification** checks consistency with computer-vision evidence, not truth: 000351 windows #2 and #4 (after the
  crash) are verified because every signal agrees.
* **Factors** are image-space observations, at most Moderate. Lanes, signals, markings and priority are not analysed.
* **Privacy:** the audit is detector-based, on keyframes (about 1 in 12 frames), using the masker's own detector
  family. One known residual (a night taxi plate). Masking is slow on a CPU (2–3 minutes per second of 1080p).
* **Not measured:** human-rated clarity, usefulness and traceability of the report (needs a user study); the "time
  saved" metric was dropped by the plan.
* **Out of scope by design:** speed, distance, intent, fault and injury; one camera only; moving cameras are a
  generalization test only.

## Future work (in priority order)
1. **Candidate recall on new footage** (held-out 0/3), developed on **new development clips**, then measured on
   a fresh held-out set (these three clips are now known, so they can't be used as held-out again):
   * pair two-wheelers with each other in the contact rule;
   * contact from a partner born or lost next to the other road user (merged boxes, occlusion), not only from box overlap;
   * more data: further CADP clips, TAD or TU-DAT, labelled blind before running.
2. **Phase 3 in dense two-wheeler traffic:** depth or size consistency for overlapping small boxes, and checks
   across stationary queues. Measure on held-out clips, never on the clip that showed the error.
3. **Small objects:** SAHI tiling (the config flag exists) or a larger detector, compared on the UA-DETRAC ground
   truth.
4. **Moving cameras:** proper camera-motion compensation (LAPD is found only at rank 4).
5. **VLM:**
   * an ablation without the CV-signal hints;
   * native video input for the window;
   * a model or prompt with better type classification.
6. **Privacy:**
   * run masking on a GPU;
   * a human audit sample beyond keyframes;
   * an independent detector for the audit.
7. **Report and UI:**
   * reviewer actions in the app (confirm or reject a flagged window, merge IDs), recorded with the report;
   * authentication before anything is shared;
   * a small user study of clarity and traceability.
8. **Privacy setting:** switch off Ultralytics' anonymous usage sync (`yolo settings sync=False`). This is the
   owner's machine setting, so it was not changed here.

## Open items for the owner
* Confirm the five held-out labels (`data/labels/commons_*.yaml`, `cadp_000309/000222/000246.yaml`), the exclusion of
  000087, and the held-out part of `data/labels/phase4_review.yaml`.
* Decide whether to work on candidate recall (future work 1). It would turn these three clips into development data
  and needs a fresh held-out set.
* The earlier open decisions remain (000351 aftermath windows, 000237 second party, 08PPP, repository visibility).

## How to reproduce
From `accident_reconstruction/`:
```
pip install -r requirements-lock.txt && pip install --no-deps -e .
python scripts/fetch_assets.py            # or: --from <folder with the weights>
python -m pytest -q                       # 175 passed with the footage; skips the real-footage tests without it
python scripts/eval_phase7.py             # outputs/phase7_metrics.json, docs/PHASE_7_METRICS.md
python scripts/demo.py                    # LAPD known-clip demo (~1.5 h on a CPU); --synthetic for a quick check
```
Held-out clips: `python scripts/build_clips.py --only commons_chiangmai_intersection commons_adare_roundabout
cadp_frames_000309 cadp_frames_000222 cadp_frames_000246` (the CADP frames must be in `data/raw/cadp/frames/`), then
Phases 0–6 as for any clip, with `python scripts/map_participants.py cadp_000309 cadp_000222 cadp_000246` once after
Phase 2 (already done; it refuses to run twice). Phase 4 needs the GPU (`run_phase4.py run --clip-id … --backend qwen`).
