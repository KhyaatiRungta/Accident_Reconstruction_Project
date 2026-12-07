# Phase 7 report: evaluation and packaging (built and audited 2026-12-05)

## What this phase does
The plan for Phase 7: *metrics across all clips (per incident type), README, clean-setup demo run,
limitations/future work*; gate: *the demo runs from a clean setup on a known sample clip*. This phase delivers:
1. **Metrics for every stage, per incident type**, with development and held-out clips kept apart:
   `scripts/eval_phase7.py` writes `outputs/phase7_metrics.json`, `outputs/phase7_report.html` and the generated
   tables in [`PHASE_7_METRICS.md`](PHASE_7_METRICS.md).
2. **Held-out clips** that were never used to tune anything, run through the frozen pipeline (Phases 0–6, with the
   VLM on the GPU server). First, two normal-traffic clips and three CADP incident clips: Phase 3 found 0/3. After
   the owner approved recall work, those three became development clips and **six fresh CADP incident clips**
   were frozen and run: Phase 3 found 1/6 (see *Recall work*).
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

## Recall work and a fresh held-out set (owner go-ahead, 2026-12-05 evening)
**Order of work**, so that the new held-out score is honest:
1. The three CADP clips above moved to **development** (manifest `split = dev`; labels unchanged, a
   `split_history` line added). Their held-out result stays recorded above.
2. A **fresh held-out set was chosen and frozen before any rule changed on it**:
   * thumbnails of 84 more CADP clips (every 17th folder) were judged by footage-only rules: fixed CCTV view,
     daylight, at least 100 frames and 320 px width, the incident visibly inside the clip, no circles or arrows,
     one camera;
   * 8 were picked and downloaded; 2 were excluded before any run: 000752 (several vehicles cross at once, so the
     colliding pair can't be identified) and 001228 (red circles drawn on the first frames);
   * 6 labels were written from contact sheets and committed (`79b8ce9`, 18:07) before the clips were even built.
     Phase 0 vetting then measured all 6 as fixed cameras. 000157, which looked as if it panned, was kept because
     the rule is the vetting measurement.
3. **Phase 3 was changed only on development clips**, and every change was checked on all development and
   normal-traffic clips:

| Change | Result on development | Kept? |
|---|---|---|
| **Two-wheeler pairs** in the contact rule (`vehicle_vru.two_wheeler_pairs`): two motorcycles are checked with the vehicle–vehicle geometry, and a two-wheeler may be another two-wheeler's contact partner | 000246 now gets its contact signal at 1.17 s (label 1.2 s). It still has no candidate: the falls happen as the bikes slide out of view, and cut-off boxes are, correctly, not evidence. **No candidate changed on any clip.** 4 extra contact signals in normal traffic (Chiang Mai, UA-DETRAC 39361) form no candidate | **yes** (closes a design gap; 2 new unit tests) |
| A track born mostly inside another box is a split of a merged detection, not a fragment | added a **false window** on Chiang Mai; did not recover 000309 (the striking car was only 29 % inside the merged box) | no (removed) |
| Side-to-side contact with a small gap between boxes | no effect on 000309 | no (removed) |
| A partner hidden behind the other vehicle (000222) | the occluding truck has one piece of own evidence, so even a new rule could not reach the bar without being fitted to this clip | not built |

4. The pipeline version was committed (`1871e13`), then Phases 0–6 ran **once** on the 6 fresh clips, with the VLM
   on the GPU server for the one window.

Frozen label SHA-256 (LF bytes as committed in `79b8ce9`): 000106 `d596f954…4381`, 000157 `a2cfabb3…97a7`,
000327 `2efdf693…b55a`, 000344 `0e367918…5f38`, 000548 `5abc060d…9c6c`, 000854 `1edb4958…37e4`. After Phase 2,
`map_participants.py` appended the track IDs; with that block removed, all six are byte-identical to the commit
(checked).

**Fresh held-out results (nothing tuned):**

| Clip | Label | Phase 3 | End to end |
|---|---|---|---|
| cadp_000854 | vehicle_vehicle, van turns into an old sedan, 8.75–9.4 s | **found**: vehicle_vehicle, V4 + V10 (the labelled pair), 9.03–10.33 s | **incident claim supported (Strong)**; the VLM agrees on the type and states contact at 9.33 s (about 0.45 s late); 1 Weak factor (converging paths) |
| cadp_000106 | vehicle_vru, pickup strikes a motorcyclist, 4.45–5.0 s | no candidate | MISSED (abstains) |
| cadp_000157 | vehicle_vru, car and motorcyclist, 1.65–2.2 s | no candidate | MISSED (abstains) |
| cadp_000327 | vehicle_vehicle, minivan rear-ends a school bus, 2.35–2.9 s | no candidate | MISSED (abstains) |
| cadp_000344 | vehicle_vru, three-wheeler and motorcyclist far away, 1.15–1.7 s | no candidate | MISSED (abstains) |
| cadp_000548 | vehicle_vru, sedan strikes a motorcyclist, 1.25–1.8 s | no candidate | MISSED (abstains) |

**Held-out incident recall: 1/6**. No wrong factor or false incident is reported on any fresh clip: the five misses
abstain. **Why the five were missed** (read from the outputs, not fixed): in none of them is there a contact
signal, because **one of the two road users is not tracked through the impact**.
* **000157:** the motorcycle never gets a track. **000106, 000548:** the rider shows up only as a person track; in
  000106 that track starts after the impact. Fast, small two-wheelers are the weak point of the detector.
* **000327:** the detector misses the school bus in the frames before the impact (2 detections in frame 66, neither
  the bus), and the speeding minivan is motion-blurred.
* **000344:** both road users are small (about 50 px) and far away, partly behind a passing bus.

The participant mapping confirms this: 7 of the 12 frozen boxes match no track at IoU ≥ 0.3.

**What the recall work showed:** rule changes can't recover crashes whose road users are never tracked. The
bottleneck is detection and tracking of small or fast road users, especially two-wheelers. On new footage the
candidate stage finds about 1 incident in 6, the later stages keep what it finds correct, and when nothing is found
the report abstains.

## Detection on the GPU server (owner go-ahead, 2026-12-05 night)
The recall work showed that the struck road user is often not detected or tracked. So the next step was to move
Phases 1–2 to the university GPU server and test stronger detection settings.

**Setup.** A separate conda environment (`accrecon-cv`, Python 3.12) next to the VLM environment:
* packages from `requirements-lock.txt`, except torch, torchvision and OpenCV: **torch 2.14.1+cu126** (no torch 2.15
  build supports the server's V100 GPUs; the 2.15 CUDA 13 build failed with "no kernel image"), torchvision
  0.29.1+cu126, and `opencv-python-headless` 5.1.0.95;
* the repository cloned from GitHub, the weights fetched by `fetch_assets.py` with hash checks;
* `ACCRECON_DEVICE=cuda:0` runs the YOLO models on the GPU (new override, like `ACCRECON_WEIGHTS_DIR`).

**Data handling:** Phase 2 detects on the original frames, so the raw clips (dev, held-out, UA-DETRAC; 296 MB) were
uploaded to the project folder on the server, checksum-verified. They are used only there, for this project, and
never shared (CADP: research use, no redistribution).

**Step 1, the same results on the GPU:**
* Phase 1 masking: all 23 clips in about 18 minutes, against several hours on the laptop CPU (LAPD: **168 s** vs
  3,983 s, about **24× faster**).
* Every clip has exactly the same number of masks per detector. The full LAPD mask log matches box for box (1,878
  of 1,878, 0.0 px difference).
* Phases 2–3 with the unchanged settings: UA-DETRAC detection and tracking scores identical to the laptop's, and the
  **same Phase 3 candidates on every clip** (development 6/10, fresh held-out 1/6).

**Step 2, detector settings.** New, all **off by default**, so the laptop's results are unchanged:
* `detection.upscale` runs the detector above the clip's native resolution;
* `detection.sahi` is tiled detection (`tracking.sliced_predict`): the full frame plus overlapping 640 px tiles run
  at 2×, merged; boxes cut by an inner tile border are dropped;
* larger YOLO11 models (m, l, x), now pinned in `fetch_assets.py`.

`scripts/exp_detection.py` scores each setting on detection alone: UA-DETRAC (2 clips) and coverage of the **18
frozen participant boxes** (is the labelled road user detected or tracked in its frame?).

| Setting | UA-DETRAC recall | small (< 40 px) | precision | IDF1 | labelled road users detected / tracked | s per frame (V100) |
|---|---|---|---|---|---|---|
| **yolo11s (current)** | 0.63 / 0.87 | 0.41 / 0.65 | 0.76 / 0.75 | 0.69 / 0.78 | 12/18 / 10/18 | 0.014 |
| lower thresholds for two-wheelers and people | identical | | | | 12/18 / 10/18 | 0.014 |
| 2× resolution | 0.71 / 0.93 | 0.57 / 0.89 | 0.68 / 0.67 | 0.66 / 0.71 | 8/18 / 10/18 | 0.049 |
| tiled (SAHI) | 0.74 / 0.95 | 0.59 / 0.88 | 0.65 / 0.64 | 0.63 / 0.68 | 12/18 / 11/18 | 0.092 |
| yolo11m | 0.58 / 0.88 | 0.34 / 0.68 | 0.74 / 0.74 | 0.66 / 0.76 | 12/18 / 10/18 | 0.023 |
| yolo11m, 2× | 0.72 / 0.91 | 0.58 / 0.86 | 0.67 / 0.68 | 0.67 / 0.73 | 6/18 / 8/18 | 0.071 |
| yolo11l | 0.62 / 0.89 | 0.41 / 0.75 | 0.75 / 0.75 | 0.70 / 0.81 | 11/18 / 11/18 | 0.026 |
| **yolo11x** | 0.62 / 0.89 | 0.41 / 0.70 | 0.72 / 0.72 | 0.67 / 0.80 | **15/18 / 12/18** | 0.044 |
| yolo11x, 2× | 0.75 / 0.93 | 0.63 / 0.89 | 0.58 / 0.53 | 0.60 / 0.61 | 9/18 / 9/18 | 0.137 |
| yolo11x, tiled | 0.76 / 0.95 | 0.63 / 0.89 | 0.57 / 0.52 | 0.59 / 0.63 | 15/18 / 13/18 | 0.362 |

Higher resolution and tiling find more small, distant vehicles, but with lower precision. Upscaling also *loses*
some of the close, large road users. yolo11x is the best single change for the road users that matter.

**Step 3, the whole pipeline** (Phases 2–3 on all 23 clips, each setting in its own copy of the project):

| | yolo11s (current) | yolo11x | yolo11s, tiled |
|---|---|---|---|
| Development incidents found (10) | **6** | 4 (0IPAg lost; 000351 and LAPD found only as wrong windows) | 4 |
| Development false alarms (4 UA-DETRAC clips) | **0** | 1 (39361) | 2 (39501, 39361) |
| Fresh held-out found (6) | 1 (000854) | 1 (000106, typed single_vehicle; 000854 lost) | 1 (000854) |
| Chiang Mai false windows | 2 | 3 | 4+ |

**Conclusion:** no detector setting improves the pipeline. Each one finds more objects, but the Phase 3 rules were
tuned on yolo11s output (its box jitter, class choices and track breaks). With a different detector they miss some
crashes they found before and fire on normal traffic. A stronger detector only helps together with re-tuning Phase 3,
which needs more development data to avoid fitting 16 clips. **The configuration stays as it was (yolo11s, native
resolution, no tiling).** What is gained: the GPU path (masking about 24× faster, identical results), the detection
options and the comparison script for later work, and `yolo11n.pt` (the Phase 1 person detector) now pinned in
`fetch_assets.py`. Before, Ultralytics downloaded it silently, unpinned.

## More data and re-tuning: held-out set 3 (owner go-ahead, 2026-12-06)
The detector comparison showed that a stronger detector only helps together with re-tuned rules, and that 16
development clips are too few to re-tune without fitting them. The owner chose to collect more data first.
**Order of work** (so that the final held-out score is honest):
1. **Selection, footage only.** Thumbnails (3 frames each) of 250 more CADP folders (every 17th folder at three new
   offsets) were judged by the same rules as before: fixed view, daylight, at least 100 frames and 320 px width, the
   incident visible, no circles, arrows or pointers, one camera. 50 passed; 5 duplicates (the same crash uploaded twice)
   were dropped. Every judgement is in [`data/clip_selection_2026-12-06.tsv`](../data/clip_selection_2026-12-06.tsv).
2. **Seeded random split** (seed 20261206; two clips that may share a camera kept together): 15 held-out, the rest
   development. Full-frame review then excluded 4 held-out clips **before any run**, each replaced by a seeded draw from
   the development clips (seeds 20261207-20261210): 000238 (a mouse pointer drawn on the video follows the truck), 000654
   (the collision happens just outside the picture), 000709 (no clear collision: a car passes close to a cyclist) and
   001258 (no collision found in the full clip).
3. **Normal traffic:** 8 more UA-DETRAC test sequences (first 500 frames, daylight or dusk, different sites), split 4/4
   by the same seed. Held-out: MVI_39311, 40743, 40855, 40903.
4. **Labels for the 19 held-out clips were drafted from full-frame contact sheets and committed before any pipeline
   stage ran on them.** Frozen SHA-256 (LF bytes as committed): 000000 `643f4f78…c5dc`, 000204 `516ee58d…abda`, 000267 `3b71d9a4…d7a1`, 000301 `b2e0925d…1eca`, 000314 `57420eb3…183b`, 000323 `0b931565…34a3`, 000331 `3fa71ab0…b92d`, 000352 `d875f34f…0740`, 000391 `c4074a21…778f`, 000977 `d00498eb…0675`, 001117 `890cf4eb…c812`, 001207 `807c8150…035a`, 001266 `a356bae8…d45a`, 001309 `3ebe2c2d…8b4b`, 001368 `b56c4033…9886`, MVI_39311 `93b690d6…30b5`, MVI_40743 `8d6d3c4a…e6f5`, MVI_40855 `c7886a92…4542`, MVI_40903 `1903a7fb…9f4f`.
5. The 8 clips that had been held out before (the six fresh CADP clips and the two Commons clips) have been run and
   their results seen, so they **moved to development** (manifest `split = dev`, a `split_history` line in each label;
   label text unchanged).

Several held-out labels note a camera that seems to pan or zoom (000323, 000331, 000352, 000391, 000977, 001309). As
before, the fixed-view rule is the Phase 0 vetting measurement: a clip it measures as moving is excluded and reported,
not relabelled.

**Phase 0 vetting of the new clips** (run on every clip; the 24 older rows are unchanged): two held-out clips are
measured as moving and are therefore **excluded from held-out set 3 and reported**, as the rule fixed in advance says:
cadp_000352 (p95 shift 3.78 px; its label already suspected a zoom) and uadetrac_MVI_40903 (3.13 px). Held-out set 3
is now **14 CADP incident clips and 3 normal-traffic clips**. Their labels stay frozen and unchanged.

### Development set for the re-tuning (2026-12-06)
* **31 new CADP development clips** (the rest of the 50 that passed thumbnail screening) were judged on full frames:
  4 were excluded by the same footage rules: 000607 (the colliding road users can't be identified: motion blur and
  dust), 000697 (no collision visible), 000913 (two cameras: the first frames have another date stamp) and 001343
  (green arrows drawn on the first frames). Recorded in `data/clip_selection_2026-12-06.tsv`.
* **27 labels** were drafted from full-frame contact sheets and zoomed crops with a pixel grid, in the same format as
  the held-out labels (type, interval, event order, each road user fixed by a box in one frame), **before any
  pipeline stage ran on them**. The owner chose not to review them individually; `confidence` and `open_question`
  mark the uncertain ones (low: 000561, 000879, 001096, 001249).
* **4 UA-DETRAC development sequences** (MVI_39401, 40701, 40864, 40892), normal traffic, checked on contact sheets.
* Vetting measures 8 of the new development clips as moving (000042, 000051, 000136, 000760, 000858 (a fade to
  black), 001304, 001372, and UA-DETRAC 39401, 40701, 40892; large buses filling the view may inflate the measurement
  on the UA-DETRAC sequences). They stay in development with `fixed_camera = False` (Phase 2 then uses BoT-SORT); the
  re-tuning reports fixed-camera clips separately, because every held-out clip is a fixed camera.

### Boxing and tracking fixes for two-wheelers and occluded road users (owner request, 2026-12-06)
**Diagnosis** (read from the raw detector output at the labelled frames of the development misses, confidence
>= 0.03): the struck road user is usually *seen*, but split over several weak boxes. One motorcycle appears as
"car 0.11", "motorcycle 0.08" and its rider "person 0.05" in the same frame (000157); the speeding minivan in 000327 as
"car 0.19", "truck 0.20" and "bus 0.22" on the same box. Each box is below its threshold and below ByteTrack's
track-start threshold (0.25), so no track ever starts. Occluded road users (000222, 000106) are lost while hidden.

**Three changes, each switchable in `configs/config.yaml`, measured on development data only.**
`scripts/exp_detection.py` now scores only development labels (held-out labels are never read) and replays cached
detector output, so the settings are compared on identical detections. Scoring: the **70 frozen or drafted participant
boxes of 36 development clips**, i.e. is the labelled road user detected (box above its class threshold, IoU >= 0.3)
and tracked in its labelled frame, plus continuity (share of the 31 frames around it in which that same track
exists); and the UA-DETRAC ground truth (2 sequences) for false tracks and identity switches.

| Setting | Detected (of 70) | Tracked (of 70) | Continuity | UA-DETRAC recall / IDF1 | Kept? |
|---|---|---|---|---|---|
| unchanged pipeline | 48 | 47 | 0.54 | 0.63, 0.87 / 0.69, 0.78 | |
| **split-box and rider fusion** (`detection.fusion`) | **52** | **49** | **0.58** | 0.63, 0.88 / 0.69, 0.78 | **yes** |
| + weak-track recovery (`detection.recovery`) | 51 | 49 | 0.58 | 0.64, 0.88 / 0.66, 0.74 | no |
| recovery alone | 48 | 50 | 0.56 | 0.63, 0.87 / 0.67, 0.74 | no |
| occlusion-aware tracklet join (`tracklet_merge.occlusion_max_gap_seconds` 1.5) | 48 | 47 | 0.54 | unchanged | no (no effect) |
| fusion + ByteTrack thresholds 0.15 | 52 | 50 | 0.57 | 0.63, 0.88 / 0.70, 0.79 | no (+1 is noise) |
| fusion + ByteTrack thresholds 0.20, or track buffer 60 frames | 52 | 49 | 0.57-0.58 | unchanged | no |

* **Fusion (kept)** (`tracking.fuse_detections`): a person box lying on a two-wheeler is its rider and raises the
  two-wheeler's confidence (1 - (1 - p_bike)(1 - p_person)); boxes of *different* classes on the same object
  (IoU >= 0.7) become one box with the combined confidence and the majority class. It recovers e.g. the motorcyclist
  in 000051 and both motorcycles in 000561, and costs nothing on normal traffic. One road user is lost by it (the
  pickup in 000106: changing a few boxes elsewhere in the frame changes ByteTrack's associations).
* **Weak-track recovery (off)** (`tracking.recover_tracklets`): persistent chains of weak detections become tracks. It
  tracks a few more labelled road users, but creates hundreds of extra short tracks in normal traffic (IDF1 down
  0.03-0.04) and adds nothing once fusion is on.
* **Occlusion-aware join (off)**: a gap of up to 1.5 s is bridged only if the lost track's predicted box was hidden
  behind another track. It made no joins that changed any score: in this data the hidden road user is usually not
  re-detected when it re-appears either (000222: the orange truck overturns in dust behind the white one).
* **What remains:** of the 18 labelled road users still not detected, most are motion-blurred (000212), low-resolution
  (000042, 320x180), or a two-wheeler the detector calls something else (000297: "car 0.29"). These are detector
  limits. Fusion is a change to Phase 2, so the Phase 3 rules are re-tuned on top of it, together with the yolo11x
  comparison on the GPU server.

### GPU run, Phase 3 re-tuning and held-out set 3 (2026-12-06)

**GPU run.** Phases 1–3 ran on the GPU server on all 74 clips with box fusion on, once with yolo11s and once with yolo11x. Only the development split was scored. Phase 3 with the earlier rules found 18/43 development incident clips with yolo11s and 12/43 with yolo11x, so **yolo11s stays**.

**Re-tuning** (`scripts/tune_phase3.py`). 1,024 combinations of 10 Phase 3 thresholds were scored on the 53 scored development clips (43 incident, 10 no-incident; 40 fixed-camera), reusing the yolo11s Phase 1–2 outputs. Leave-one-clip-out (LOCO) estimates the value on unseen clips: each clip is scored with the setting picked on the other 52.

| Development, 53 clips | Incidents found | No-incident clips flagged | Top-1 | Windows that hit |
|---|---|---|---|---|
| Earlier thresholds | 18/43 | 5/10 | 15/43 | 0.51 |
| **Adopted (A)**, picked on all clips | 24/43 | 5/10 | 21/43 | 0.52 |
| Adopted (A), LOCO estimate | 24/43 | 7/10 | 21/43 | 0.50 |
| High-recall option (B), not adopted | 35/43 | 10/10 | 28/43 | 0.28 |

Fixed-camera clips only (A): 19/35 found, 3/5 flagged.
* **Adopted (owner's choice): option A.** It loosens three thresholds: vehicle–vehicle `max_ground_offset_box_heights` 0.35 → 0.5, `min_closing_speed_hps` 0.3 → 0.15, `min_moving_speed_hps` 0.6 → 0.4.
* **Not adopted: option B**, the setting with the highest F1. It flags every no-incident clip, so it does no better than "flag everything".
* **What thresholds cannot fix:**
  * The same 5 development no-incident clips are flagged under all 1,024 settings: the Chiang Mai intersection clip and UA-DETRAC 39361, 40701, 40773 and 40864.
  * Settings that find more incidents only add false alarms.
  * So whole-clip incident vs no-incident discrimination stays near chance (balanced accuracy ≤ 0.53).
* **Regression test:** UA-DETRAC 39361 is now an expected failure in `tests/test_phase3_regression.py`, with this reason given.

**Held-out set 3, run once with A** (17 clips frozen before any run: 14 CADP incident clips and 3 UA-DETRAC no-incident clips; the 2 clips excluded at vetting are not scored):

| Held-out set 3 | Result |
|---|---|
| Incident clips found | **5/14** (000000, 000323, 000331, 000977, 001117) |
| Correct type on found clips | 5/5 |
| Top-1 window correct | 4/14 |
| No-incident clips flagged | 2/3 (UA-DETRAC 39311, 40855) |
| Windows that hit | 6/16 |

Missed:
* vehicle–vehicle 000314, 001207, 001266;
* vehicle–VRU 000204, 000267, 000391, 001309;
* single vehicle 000301, 001368.

**Reading.**
* **Gains:** held-out recall rose from 1/6 on the previous fresh set to 5/14, and every found incident got the correct type.
* **Below the development estimate:** 5/14 = 36%, against the LOCO estimate of 56%. New CADP footage is harder than the development clips.
* **False alarms on normal traffic remain the main weakness** (2/3 here, 5/10 in development).
* **Next fix:** a rule that a contact must change a road user's motion, or a VLM check of the window. More threshold tuning will not help.
* Phases 4–6 on held-out set 3 are in the next subsection.

### Phases 4–6 on held-out set 3, and a second try at tracking (2026-12-06)

**Run.** The GPU server ran the rest of the pipeline on held-out set 3, with no setting changed after the Phase 3 scoring above:
* privacy fixes on every clip;
* Phase 4 (Qwen3-VL-8B, prompt v5) on every candidate window;
* Phases 5–6.

Phase 0 previews (`input_metadata.json`) were added for the new clips first, because Phase 6 needs them.

**Participant mapping.** `scripts/map_participants.py` filled each label's `participants` from its frozen boxes, as the protocol requires.
* Set 3 labels had no `participants: []` placeholder, so the script now appends the generated block at the end.
* The frozen text stays a byte-identical prefix (checked against the committed files for all 14 CADP labels).
* 5 of the 29 labelled road users have no track at IoU ≥ 0.3, one each in 000000, 000267, 000391, 001117 and 001207. Three of the five are small motorcyclists.

| Held-out set 3, end to end | Result |
|---|---|
| Phase 3 found the incident | 5/14 |
| **Phase 5 verified the incident claim** (supported, Strong) | **4/14**: 000323, 000331, 000977, 001117 |
| Found by Phase 3 but no matching claim | 000000 (one of the two motorcyclists was never tracked) |
| No-incident clips: correct abstention | 1/3 (40743) |
| No-incident clips: false incident survived verification | 2/3 (39311, 40855) |
| Final reports written (Phase 6) | 17/17 |

Phase 4 on the two false alarms:
* 40855: the model called both windows `unclear`;
* 39311: the model agreed with the rule (vehicle–VRU) on 3 of 5 windows.

So the VLM does not reliably reject normal traffic either. The verification gate checks evidence, not whether a crash happened, so it cannot remove these false alarms.

**Tracking, second try (development clips, 70 labelled road users).**

| Variant | Detected | Tracked | UA-DETRAC IDF1 |
|---|---|---|---|
| Fusion (adopted) | 52 | 49 | 0.689 / 0.778 |
| + weak-track recovery limited to two-wheelers / pedestrians | 51 | 48 | unchanged |
| + occlusion join with a 2 s gap, cover ≥ 0.3 in ≥ 50% of the gap | 52 | 49 | unchanged |

* Recovery limited to two-wheelers and pedestrians found no chain that passed its persistence tests.
* The looser occlusion join still never joined a track.
* **Both stay off.** The remaining misses (21/70 road users) are road users the detector never sees well enough (blur, size, wrong class), not lost tracks. Fixing them needs a detector trained on this kind of footage.

**Scorer fix.** `eval_phase3.py` now leaves out held-out clips that Phase 0 vetting measured as moving (000352, UA-DETRAC 40903). Their labels stay frozen and untouched. Earlier it scored them, so the held-out counts above were taken on the 17 frozen clips by hand.

**Status of the Phase 7 findings.**

| Finding | Status |
|---|---|
| Split rider / bike boxes, duplicate car/truck boxes | Fixed (box fusion) |
| Few incidents found on new footage | Improved: held-out 1/6 → 5/14 found, 4/14 verified end to end |
| Struck road user (small or fast two-wheeler) not detected | Open: detector limit; tracking changes do not help (tested) |
| Tracks lost behind other vehicles | Tested, no effect on these clips; off |
| False alarms on normal traffic | Open: no threshold setting, nor Phase 4–5, removes them |
| Held-out scorer counted vetting-excluded clips | Fixed |
| Phases 4–6 not run on the latest held-out set | Done |

### Missed clips and ID changes (owner request, 2026-12-07)
The owner reported two problems:
* four development clips with a clearly visible crash (000309, 000237, 000327, 000548) were shown as "no collision";
* vehicle IDs change during a clip.

**Diagnosis of the four clips**, on the GPU-server outputs with the validated settings:

| Clip | Cause |
|---|---|
| 000327 | **Found** by the current pipeline (vehicle–vehicle, 2.2–3.3 s, matching the label). The laptop app showed a stale report from before the Phase 7 fixes. |
| 000309 | The struck sedan is detected late (its track starts one frame after contact). Then the young-partner guard (a box appearing beside a vehicle < 0.5 s before contact is treated as a fragment) drops the contact. More importantly, the two boxes never overlap at impact: there is a 10–40 px gap throughout. The vehicle–vehicle contact rule needs box overlap, and replacing it with "boxes close together" is exactly the situation of queuing traffic, where the false alarms come from. |
| 000548 | The motorcyclist is never detected (best detection IoU 0.01): a detector limit. The car changes ID at impact (V1 → V3, both alive for 8 frames). |
| 000237 | The truck is tracked (contact, shape change, braking), but it disappears into the dust cloud, so the single-vehicle rule's "stays down afterwards" evidence never appears. |

**Tried, measured, not adopted.**
* **Young-partner exception:** a young track born mostly outside the other box and living ≥ 0.6–1 s is not treated as a fragment.
  * Tested on all 53 development clips: +1 found (000237), +1 false alarm (Adare roundabout).
  * Leave-one-clip-out: no gain.
  * It stays in the code, off (`young_partner_max_overlap: null`).
* **Tracker identity options:** compared on UA-DETRAC ground truth and the 70 labelled road users.

| Tracker | ID switches (39501 / 39511) | IDF1 | Tracked | Same ID within ±1.5 s | Speed |
|---|---|---|---|---|---|
| ByteTrack (adopted) | 4 / 1 | 0.689 / 0.778 | 49/70 | 0.45 | fast |
| BoT-SORT + camera-motion compensation | 3 / 1 | 0.688 / 0.774 | 50 | 0.47 | fast |
| BoT-SORT + appearance ReID | 4 / 2 | 0.696 / 0.776 | 52 | 0.48 | 60× slower |
| ByteTrack, buffer 60, match 0.9 | 4 / 0 | 0.689 / 0.777 | 51 | 0.49 | fast |
| ... + tracklet joining 1.0 s / 2 box heights | **2 / 0** | 0.69 / 0.78 | 51 | 0.49 | fast |

  The last setting halved the ID switches, so Phases 2–6 were run with it on all 73 clips. End to end it was **worse**:
  * development: 17/43 found (was 24/43), 7/10 false alarms (was 5/10);
  * held-out: 3/3 false alarms (was 2/3).

  Looser association keeps IDs longer, but it also attaches wrong boxes to tracks. That creates spurious motion and contacts, and the Phase 3 rules were tuned on the earlier tracks. **Reverted.** Adopting a different tracker needs a joint re-tune of Phase 3 on more data.

**Final run, validated settings** (all 73 clips, GPU server). These reproduce the earlier numbers exactly:

| | Found | False alarms | End to end |
|---|---|---|---|
| Development (53 clips) | 24/43 | 5/10 | — |
| Held-out set 3 (17 clips) | 5/14 | 2/3 | **4/14 verified** (000323, 000331, 000977, 001117) |

* Qwen (Phase 4) ran on all 68 candidate windows; 2 windows had malformed answers, which the validator repaired or dropped (000222, 000352).
* All 73 reports pass all 19 report checks.
* The laptop's earlier outputs were archived to `outputs/_archive_20261207/`, and only the reports of this run are in the app.

**Still open:**
* 000309: boxes never overlap, and a closeness rule would add false alarms;
* 000548: the motorcyclist is never detected;
* 000237: the truck is lost in dust;
* ID changes at impact.

All need a better detector, or a tracker and Phase 3 re-tuned together on more data.

## Results (full tables in [`PHASE_7_METRICS.md`](PHASE_7_METRICS.md))
**End to end** (development: 14 scored clips, including the 3 clips moved from held-out; held-out: the 6 fresh
clips and the 2 normal-traffic clips):

| Metric | Development | Held-out |
|---|---|---|
| Incident found by Phase 3 | 6/10 (6/7 on the original clips; 0/3 on the moved clips) | **1/6** |
| Phase 3 false-alarm clips | 0/4 | **1/2** (Chiang Mai) |
| Incident claim found and kept (verified, or flagged for review) | 6/10 | **1/6** |
| Missed incident clips whose report names a factor on an unrelated window | 1 (000222) | 0 |
| No-incident clips: no incident reported | 4/4 | 2/2 (1 with 2 windows flagged for review) |
| False incidents in the final reports | 0 | 0 |
| Mean window-start error (Phase 3) | 0.61 s | 0.58 s (1 clip) |
| Incident-claim start vs labelled interval (mean distance) | 0.28 s | 0.0 s (1 clip) |
| Participant recall (Phase 3) | 0.92 | 1.0 (1 clip) |

**Per incident type:**
* Development: vehicle–VRU 4/5 found (000246 missed), vehicle–vehicle 1/3 (000309, 000222 missed), single vehicle
  1/1, vehicle–object **0/1** (000237).
* Held-out: vehicle–vehicle **1/2**, vehicle–VRU **0/4**.

These are one to five clips per type, so they are descriptive only.

**Stages:**
* **Preprocessing:** every clip is fully indexed, contiguous and with increasing timestamps. LAPD's container header
  says 609 frames, but 608 decode; 608 are indexed.
* **Privacy:** 585 masked keyframes audited automatically. The only real residual found by hand inspection remains
  the illuminated taxi plate at night in uadetrac_MVI_40773 (Phase 1). Held-out crops, all inspected:
  * the first three CADP clips: 3 legible-size hits (all in 000309), two plates already under a mask and a signal
    box;
  * the six fresh clips: 11 legible-size hits, all plates already masked (offset audit box), car bodies or a dark
    fade-out frame, except **one possible unmasked plate area on the white van in 000854, frame 375**: 27×11 px and
    blurred, no characters readable.
  * The lying-person fix added no masks on any of these clips.
* **Detection** (UA-DETRAC ground truth, 2 clips):
  * recall **0.63 / 0.87**; by box height, large 0.95–1.00, medium 0.92–0.99, **small (< 40 px) 0.41–0.65**;
  * precision 0.75–0.76 is a **lower bound**: on inspection, the "false positives" are mostly real vehicles that
    UA-DETRAC does not annotate (far carriageway, vehicles cut by the image edge).
* **Tracking:** MOTA 0.41 / 0.49 (lowered by the same unannotated vehicles), IDF1 0.69 / 0.78, 6 and 1 ID switches.
  9/28 and 12/13 ground-truth vehicles are mostly tracked.
* **VLM** (16 windows: 13 development + 3 held-out):
  * valid JSON 16/16 (14/16 on the first answer);
  * type correct 5/7 and key event correct 5/7 on true windows (the fresh 000854 window correct on both);
  * false windows rejected 5/6;
  * the 000222 aftermath window describes the overturned truck correctly, but the type (single_vehicle) is wrong;
  * stated contact times: mean 0.14 s from the labelled interval, at most 0.72 s;
  * 1 event blocked for forbidden content.
* **Verification:**
  * 99/99 invalid test claims rejected;
  * 60 claims in the final reports: 95 % cite a computer-vision measurement, 100 % of cited evidence IDs exist,
    and 0 unsupported claims are reported;
  * factors: none forbidden, all with alternatives, abstention on every no-incident clip; **one wrong factor**, on
    000222 (see above).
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
| 18 | **Two two-wheelers were never checked for contact** (found on 000246) | The contact rule required a car, bus or truck in every pair | `vehicle_vru.two_wheeler_pairs`: two-wheeler pairs use the vehicle–vehicle geometry; no candidate changed on any existing clip; 2 tests |
| 19 | Re-running Phase 3 on every clip marked all reports as out of date | Phase 6 records a hash of `collision_analysis.json`, which the re-run rewrote (same candidates) | Phases 5–6 regenerated for every clip; verification, factors and reports identical in content (checked), all 25 reports pass |
| 20 | `yolo11n.pt` (Phase 1 person detector) was not pinned | `fetch_assets.py` listed 5 weight files; Ultralytics fetched the 6th by itself | Pinned (URL + SHA-256; the laptop copy matches), with yolo11m/l/x |
| 21 | The CUDA 13 torch build cannot run on the V100 server | CUDA 13 dropped Volta GPUs; no torch 2.15 build for CUDA 12.6 exists | torch 2.14.1+cu126 in the GPU environment (documented); results identical to the laptop's |
| 22 | GPU tensors in detection | `.numpy()` on CUDA tensors fails | converted on the CPU first (`tracking._predict`) |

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
* **2 new Phase 3 tests** (recall work): two colliding motorcycles give a contact and a vehicle_vru candidate (and
  none with the switch off); two motorcycles riding side by side give no candidate.
* **2 new detection tests:** tile placement and the upscale rule; tiled detection mapping tile boxes back and dropping cut ones.
* **Full suite: 179 passed.** In the clean setup (before the held-out incident clips): 161 passed, 12 skipped.
* **Checks:** Phases 2–5 pass on all 24 clips; Phase 6 passes on all 25 reports (the upload test job included).
  After the recall work, Phases 5–6 were regenerated for every clip; verification, factors and reports are
  identical in content to before.

## Limitations
* **Data:**
  * 16 development clips, with only 1–5 per incident type; every threshold was tuned on them.
  * The held-out set is small: 6 fresh incident clips and 2 normal-traffic clips. **Phase 3 found 1/6 held-out
    incidents** (the first held-out set: 0/3), so the development recall is a development fit, not an expected
    performance.
  * Labels are assistant-drafted: development labels owner-approved, held-out labels still to be confirmed.
  * CADP frame rates are assumed.
* **Phase 3 fires on dense two-wheeler traffic** (held-out Chiang Mai). Image-space box overlap is not contact; the
  depth and occlusion guards do not cover small distant road users in queues.
* **Phase 3 only sees crashes whose two road users are tracked through the impact.** On the 8 held-out misses so
  far: two cars merged into one box (000309); a partner hidden behind the other vehicle (000222); falls that leave
  the view (000246); a fast or small motorcycle never tracked (000106, 000157, 000548); a bus not detected and a
  blurred car (000327); road users too small and far away (000344). Two-wheeler pairs are now checked (recall
  work), but two fallen bikes whose boxes overlap heavily still count as one road user (rider-and-bike rule).
* **Detection:** small, distant vehicles (under 40 px tall) are found only 41–65 % of the time; night footage is
  weaker. Larger models, upscaling and tiling raise those numbers (up to 0.63–0.89), but the Phase 3 rules are tied
  to yolo11s and get worse with them (see *Detection on the GPU server*).
* **Tracking:** ID switches and breaks at impacts. Track links are suggestions for a reviewer, never automatic.
* **VLM:**
  * it needs a ≥ 16 GB GPU (about 30 s per call on a V100);
  * the type step is weak (5/7);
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
1. **A stronger detector together with re-tuned Phase 3 rules.** Done so far (see *Detection on the GPU server*):
   yolo11x detects 15/18 labelled road users (yolo11s: 12/18), but with the current rules the pipeline gets worse
   (development 4/10 vs 6/10, with new false alarms). The rules must be re-tuned for the new detector's output. That
   needs more development clips first, then a **new** frozen held-out set to measure it. Tracking through occlusion
   belongs here too.
2. **A recall fallback that does not depend on tracking:** e.g. the VLM screening the whole clip for an incident
   when Phase 3 finds nothing, with any VLM-only window sent to manual review (never verified without CV evidence).
   This is a design change and needs the owner's decision.
3. **Phase 3 in dense two-wheeler traffic:** depth or size consistency for overlapping small boxes, and checks
   across stationary queues. Measure on held-out clips, never on the clip that showed the error.
4. **More data:** further CADP clips, TAD or TU-DAT, labelled blind before running.
5. **Moving cameras:** proper camera-motion compensation (LAPD is found only at rank 4).
6. **VLM:**
   * an ablation without the CV-signal hints;
   * native video input for the window;
   * a model or prompt with better type classification.
7. **Privacy:**
   * run masking on a GPU;
   * a human audit sample beyond keyframes;
   * an independent detector for the audit.
8. **Report and UI:**
   * reviewer actions in the app (confirm or reject a flagged window, merge IDs), recorded with the report;
   * authentication before anything is shared;
   * a small user study of clarity and traceability.
9. **Privacy setting:** switch off Ultralytics' anonymous usage sync (`yolo settings sync=False`). This is the
   owner's machine setting, so it was not changed here.

## Open items for the owner
* Confirm the labels drafted in Phase 7: the two Commons clips, the three clips moved to development
  (`cadp_000309/000222/000246.yaml`) and the six fresh held-out clips (`cadp_000106/000157/000327/000344/000548/000854.yaml`),
  the exclusions (000087, 000752, 001228), and the Phase 7 rows of `data/labels/phase4_review.yaml`.
* Decide the next recall step: detection and tracking of small and fast road users, and/or a VLM screening
  fallback (future work 1–2).
* The earlier open decisions remain (000351 aftermath windows, 000237 second party, 08PPP, repository visibility).

## How to reproduce
From `accident_reconstruction/`:
```
pip install -r requirements-lock.txt && pip install --no-deps -e .
python scripts/fetch_assets.py            # or: --from <folder with the weights>
python -m pytest -q                       # 179 passed with the footage; skips the real-footage tests without it
python scripts/eval_phase7.py             # outputs/phase7_metrics.json, docs/PHASE_7_METRICS.md
python scripts/demo.py                    # LAPD known-clip demo (~1.5 h on a CPU); --synthetic for a quick check
```
Held-out clips (the fresh CADP set is built the same way: `cadp_frames_000106` … `cadp_frames_000854`): `python scripts/build_clips.py --only commons_chiangmai_intersection commons_adare_roundabout
cadp_frames_000309 cadp_frames_000222 cadp_frames_000246` (the CADP frames must be in `data/raw/cadp/frames/`), then
Phases 0–6 as for any clip, with `python scripts/map_participants.py cadp_000309 cadp_000222 cadp_000246` once after
Phase 2 (already done; it refuses to run twice). Phase 4 needs the GPU (`run_phase4.py run --clip-id … --backend qwen`).
