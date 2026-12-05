# Phase 7 report: evaluation and packaging (built and audited 2026-12-05)

## What this phase does
The plan for Phase 7: *metrics across all clips (per incident type), README, clean-setup demo run,
limitations/future work*; gate: *the demo runs from a clean setup on a known sample clip*. This phase delivers:
1. **Metrics for every stage, per incident type**, with development and held-out clips kept apart:
   `scripts/eval_phase7.py` writes `outputs/phase7_metrics.json`, `outputs/phase7_report.html` and the generated
   tables in [`PHASE_7_METRICS.md`](PHASE_7_METRICS.md).
2. **Two held-out clips** that were never used to tune anything, run through the frozen pipeline (Phases 0–6,
   with the VLM on the GPU server).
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

## Held-out clips
No usable held-out **incident** clip was available locally (CADP 000318 has only the aftermath frames, the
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

## Results (full tables in [`PHASE_7_METRICS.md`](PHASE_7_METRICS.md))
**End to end** (development: 11 scored clips; held-out: 2):

| Metric | Development | Held-out |
|---|---|---|
| Incident found by Phase 3 | 6/7 | – (no incident clips) |
| Phase 3 false-alarm clips | 0/4 | **1/2** |
| Incident claim found and kept (verified, or flagged for review) | 6/7 | – |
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
* **Privacy:** 429 masked keyframes audited automatically. The only real residual found by hand inspection remains
  the illuminated taxi plate at night in uadetrac_MVI_40773 (Phase 1).
* **Detection** (UA-DETRAC ground truth, 2 clips):
  * recall **0.63 / 0.87**; by box height, large 0.95–1.00, medium 0.92–0.99, **small (< 40 px) 0.41–0.65**;
  * precision 0.75–0.76 is a **lower bound**: on inspection, the "false positives" are mostly real vehicles that
    UA-DETRAC does not annotate (far carriageway, vehicles cut by the image edge).
* **Tracking:** MOTA 0.41 / 0.49 (lowered by the same unannotated vehicles), IDF1 0.69 / 0.78, 6 and 1 ID switches.
  9/28 and 12/13 ground-truth vehicles are mostly tracked.
* **VLM** (14 windows: 12 development + 2 held-out):
  * valid JSON 14/14 (12/14 on the first answer);
  * type correct 4/6 and key event correct 4/6 on true windows;
  * false windows rejected 5/6 (the held-out 2/2 included);
  * where the key event is stated, it starts inside the labelled interval (4/4);
  * 1 event blocked for forbidden content.
* **Verification:**
  * 77/77 invalid test claims rejected (66 development + 11 held-out);
  * 53 claims in the final reports: 94 % cite a computer-vision measurement, 100 % of cited evidence IDs exist,
    and 0 unsupported claims are reported;
  * factors: none forbidden, all with alternatives, abstention on every no-incident clip.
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

The app also gained deep links (`?clip=…`, `?page=…`), and the Jobs page links each finished job to its review page.

## Software tests (not model performance)
* **8 new Phase 7 tests:**
  * IoU and assignment;
  * perfect, missed and ignored-region cases;
  * an ID switch lowering IDF1;
  * identity continuity;
  * privacy fixes in the pipeline order;
  * no VLM leads to no verified window.
* **Full suite: 174 passed.** In the clean setup: 161 passed, 12 skipped.
* **Checks:** Phases 2–5 pass on all 15 clips; Phase 6 passes on all 16 reports (the upload test job included).

## Limitations
* **Data:**
  * 13 development clips, with only 1–4 per incident type; every threshold was tuned on them.
  * The held-out set has **no incident clips**, so held-out recall is unknown.
  * Labels are assistant-drafted: development labels owner-approved, held-out labels still to be confirmed.
  * CADP frame rates are assumed.
* **Phase 3 fires on dense two-wheeler traffic** (held-out Chiang Mai). Image-space box overlap is not contact; the
  depth and occlusion guards do not cover small distant road users in queues.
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
1. **Held-out incident clips:** more CADP clips (000309, 000222, 000087, 000246 were noted in Phase 0), plus TAD or
   TU-DAT, labelled blind before running. This is the single most important gap.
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
* Confirm the two held-out labels (`data/labels/commons_*.yaml`) and the held-out part of
  `data/labels/phase4_review.yaml`.
* Decide whether to download more CADP clips for a held-out incident set (future work 1).
* The earlier open decisions remain (000351 aftermath windows, 000237 second party, 08PPP, repository visibility).

## How to reproduce
From `accident_reconstruction/`:
```
pip install -r requirements-lock.txt && pip install --no-deps -e .
python scripts/fetch_assets.py            # or: --from <folder with the weights>
python -m pytest -q                       # 174 passed with the footage; 161 passed + 12 skipped without it
python scripts/eval_phase7.py             # outputs/phase7_metrics.json, docs/PHASE_7_METRICS.md
python scripts/demo.py                    # LAPD known-clip demo (~1.5 h on a CPU); --synthetic for a quick check
```
Held-out clips: `python scripts/build_clips.py --only commons_chiangmai_intersection commons_adare_roundabout`, then
Phases 0–6 as for any clip. Phase 4 needs the GPU (`run_phase4.py run --clip-id … --backend qwen`).
