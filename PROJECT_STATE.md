# Project state: read this first

**Last updated:** 2026-12-06 (Phase 6: plain-language section in every report; optional checked AI summary)
**One-line status:** All phases (0–7) are done.
* Phase 4 now runs **Qwen3-VL-8B** (prompt v5) on the university GPU server: it states the key contact or fall correctly in 4/6 incident windows (4B: 1/6).
* Phase 5 verifies every statement deterministically against the computer-vision evidence and names contributing factors only where the evidence allows. Its gate is met.
* Phase 6 writes `final_report.json` and a PDF that only restate verified claims, verbatim, and adds a local Streamlit app: upload, background job, evidence review. Its gate is met.

* Phase 7 evaluates every stage per incident type, runs 5 held-out clips, pins the setup, and passes its gate: the known-clip demo runs from a clean setup and reproduces the expected result.
* **Held-out incident clips: Phase 3 found 0/3, then 1/6 on a fresh set.** The first 3 CADP clips missed, so the owner approved recall work and they became development clips. The contact rule now pairs two two-wheelers. Then 6 fresh CADP clips were frozen and run: 1/6 found and verified (000854); the 5 misses abstain.
* The bottleneck is **detection and tracking of the struck road user** (mostly a fast or small motorcycle), not the rules.
* **Detection on the GPU server** (owner go-ahead):
  * Phases 1–3 now also run on the V100 server, with identical results; masking is about 24× faster.
  * Larger models, upscaling and tiling detect more objects; yolo11x detects 15/18 labelled road users vs 12/18. But all of them make the **whole pipeline worse** (development 4/10 vs 6/10, with new false alarms), because the Phase 3 rules are tuned to yolo11s.
  * **The configuration is unchanged.** A stronger detector needs re-tuned rules and more development data.

* **More data and re-tuning** (owner chose this, 2026-12-06): 250 more CADP folders judged by footage; **held-out set 3 (15 CADP + 4 UA-DETRAC) labelled and frozen before any run**; the 8 clips held out before moved to development. Phase 0 vetting measured 2 held-out clips as moving (000352, UA-DETRAC 40903): excluded, so held-out set 3 is **14 CADP + 3 UA-DETRAC**. **27 new CADP development clips labelled** (4 more excluded by the footage rules) plus 4 UA-DETRAC.
* **Boxing and tracking fixes** (owner request): a road user split over several weak boxes (rider + bike, or one object as car/truck/bus) is now fused into one box (`detection.fusion`, **on**): on 70 development boxes, detected 48 → 52, tracked 47 → 49, normal traffic unchanged. Weak-track recovery and an occlusion-aware tracklet join were built and tested but stay **off** (no gain, or worse identity scores). The remaining misses are detector limits (blur, low resolution, misclassified two-wheelers).

* **GPU run, all 74 clips, fusion on** (development split only scored; held-out set 3 not looked at): Phase 3 with the current rules finds **yolo11s 18/43** development incident clips (5 false alarms on 10 no-incident clips) vs **yolo11x 12/43** (3 false alarms). The larger detector is again worse end to end, so **yolo11s stays**.

* **Phase 3 re-tuned** (`scripts/tune_phase3.py`, 1,024 settings, leave-one-clip-out): the owner chose the moderate option A (3 thresholds loosened). Development: 24/43 found (was 18/43), 5/10 no-incident clips flagged (unchanged; LOCO estimate 24/43 and 7/10). No setting removes the false alarms on normal traffic.
* **Held-out set 3, run once with A:** **5/14 incident clips found, all with the correct type** (top-1 4/14); 2/3 no-incident clips flagged.
* **Held-out set 3 end to end** (GPU server: Qwen3-VL-8B, Phases 5–6): **4/14 incident claims verified** (supported, Strong); 1/3 no-incident clips correctly abstain, and the false alarms on 2/3 survive verification. 17 final reports.
* **Tracking retried:** weak-track recovery limited to two-wheelers / pedestrians, and a looser occlusion join, give no gain on the development clips, so both stay off. The remaining misses are detector limits.

* **Plain-language reports** (owner request): every report opens with "In plain words". It uses templates over the verified report only, and every sentence cites its statement / factor / evidence IDs. An optional OpenRouter summary is used only if every sentence passes the checks; the key goes in the git-ignored `accident_reconstruction/.env` (see `.env.example`). Run with the owner's key on 4 clips (2026-12-07): 3 summaries accepted, and the no-incident clip is skipped (nothing to summarise). All 42 reports were regenerated and pass all 19 checks (docs/PHASE_6_REPORT.md).

* **Missed clips and ID changes** (owner request, 2026-12-07): of 000309/000237/000327/000548, 000327 is found (the app showed a stale report); the others are detector or rule limits (Phase 7 report). Tracker settings that halve UA-DETRAC ID switches made the pipeline worse (dev 17/43, 7/10 false alarms) and were reverted. Final run with the validated settings on all 73 clips (GPU server, Qwen on 68 windows): dev 24/43, 5/10; held-out 5/14 found, 4/14 verified, 2/3. The laptop's old outputs were archived (`outputs/_archive_20261207/`), so the app shows only this run.

**Next: submission. After it: a fix for false alarms on normal traffic (neither the rules nor Phases 4–5 remove them), and a detector trained on this kind of footage for small two-wheelers.**

> **How to use this file.** Start every new chat or work session by reading it. It is the living status of the project: what exists, what was decided and why, and what to do next. **Update it after every change**: the status line, the affected section, *Next steps*, *Open decisions*, and a dated line in the *Change log*. The fixed design (goals, phases, evaluation plan) is in [`PROJECT_CONTEXT.md`](PROJECT_CONTEXT.md). This file records progress against it.

---

## 1. What the project is
A research prototype that turns road-incident CCTV video into a structured, auditable reconstruction:
1. privacy masking (faces and licence plates);
2. detection and tracking of road users;
3. the likely incident window and the road users involved;
4. a vision-language-model (Qwen3-VL-8B) event timeline grounded in frames and track IDs;
5. contributing factors with verification;
6. a report and UI;
7. evaluation.

Observations, interpretations and uncertainty are kept separate. **Never** claim intent, legal fault, exact speed or injury.

## 2. Where things are
| What | Where | In git? |
|---|---|---|
| Design (fixed plan, phases 0–7) | `PROJECT_CONTEXT.md` | yes |
| This status file | `PROJECT_STATE.md` | yes |
| Code package | `accident_reconstruction/src/accrecon/` | yes |
| Command-line scripts | `accident_reconstruction/scripts/` | yes |
| All parameters and thresholds | `accident_reconstruction/configs/config.yaml` | yes |
| Phase reports (full detail) | `accident_reconstruction/docs/PHASE_0..7_REPORT.md`, generated metrics `docs/PHASE_7_METRICS.md` | yes |
| Pinned environment / assets / demo | `requirements-lock.txt`, `scripts/fetch_assets.py` (URLs + SHA-256), `scripts/demo.py`, `tests/fixtures/demo_expected.json` | yes |
| App screenshots (text pages) | `accident_reconstruction/docs/img/phase7_*.png` | yes |
| Licence register | `accident_reconstruction/docs/LICENSES.md` | yes |
| Clip list / reference labels | `accident_reconstruction/data/manifest.csv`, `data/labels/*.yaml`, `data/labels/LABEL_REVIEW.md` | yes |
| Colab notebook (Phase 4) | `accident_reconstruction/notebooks/phase4_qwen_colab.ipynb` | yes |
| Streamlit app (Phase 6) | `accident_reconstruction/app/streamlit_app.py`, bound to 127.0.0.1 by `.streamlit/config.toml` | yes |
| Uploaded videos (app) and job status | `accident_reconstruction/data/raw/uploads/`, `outputs/_jobs/<job_id>/` | **no** |
| Raw footage (22 clips) | `accident_reconstruction/data/raw/` | **no** (CADP: research only, no redistribution) |
| All generated outputs (masked videos, tracks, candidates, packages, reports) | `accident_reconstruction/outputs/` | **no** (derived from footage) |
| Colab upload bundle | `accident_reconstruction/outputs/phase4_bundle.zip` (10.8 MB) | **no** |
| Archived Phase 4 runs (4B v4, 8B v4, 8B v5) + 4B-based Phase 5 results | `accident_reconstruction/outputs/_phase4_archive/` (server: `~/accrecon/runs/`) | **no** |
| Python environment | `~/venvs/accrecon` (Python 3.12, CPU), kept outside OneDrive on purpose | no |
| GPU environment (Phases 1–3) | server: conda env `accrecon-cv` (Python 3.12, torch 2.14.1+cu126, headless OpenCV), repo clone in `~/accrecon/cv/repo`, weights in `~/accrecon/cv/weights`, the raw clips in that repo's `data/raw` (project use only), experiments in `outputs/_exp_detection/` and `~/accrecon/cv/v_*` | no |
| Model weights | `~/venvs/weights` (yolo11n/s/m, yolo26m_face_lp, YuNet, yolov8s-worldv2, CLIP) | no |
| GitHub | https://github.com/KhyaatiRungta/Accident_Reconstruction_Project (currently **public**; the owner plans to make it private later) | — |

**The 22 clips:**
* CADP: 000198, 000237, 000264, 000339, 000351, 0IPAg, 08PPP, and (development since the recall work) 000309, 000222, 000246;
* UA-DETRAC (no incident): MVI_39501, 39511, 39361, 40773;
* LAPD (Wikimedia Commons, moving camera): NR24259dc;
* synthetic_001 (test fixture);
* **held-out (Phase 7, `split = test`, never tuned):**
  * commons_chiangmai_intersection, commons_adare_roundabout (Wikimedia Commons, CC BY-SA 4.0; no incident);
  * **fresh CADP incident clips** (labels committed in `79b8ce9` before any run): 000106, 000157, 000327, 000344, 000548, 000854;
  * excluded before any run: CADP 000087 (frame rate about 3–5 fps, panning), 000752 (colliding pair not identifiable), 001228 (red circles);
  * cadp_000309, 000222, 000246 were held-out first (0/3) and are development clips since the recall work.

## 3. Phase status, key decisions and why
| Phase | Status | What it produced | Key decisions (and why) |
|---|---|---|---|
| 0 Setup | Done | config, Pydantic schemas, manifest, environment check | The venv sits outside OneDrive, because syncing slowed everything. |
| 1 Privacy masking | Done | `anonymized_video.mp4`, mask log, residual audit | Masking uses an ensemble: YOLO26m face/plate detector at 960+1600, YuNet, and a head-from-person box (whole box when the person is lying). Each mask is held ±2 frames. **Super resolution is off**, because synthetic pixels must never become evidence. |
| 2 Detection + tracking | Done | tracks, trajectories, overlay videos, participant IDs | Detection uses yolo11s: yolo11n missed an overturning car, and yolo11m gave the same results at 2.4× the cost. ByteTrack is used for fixed cameras and BoT-SORT for moving ones. Tracks broken at an impact get *suggested* links, never automatic merges. The reviewer **confirmed** the participant ID lists. |
| 3 Incident candidates | Done and audited | `collision_analysis.json`, evidence frames, evaluation | **Rules, not training.** A candidate needs several independent kinds of evidence; contact alone never counts. Guards cover depth and occlusion, frozen footage, truncated boxes, tiny people and camera motion. A "vanish probe" re-detects people lying on the road. Each guard was added after a specific error, so the scores are a **development fit**. |
| 4 VLM reconstruction | **Done; 8B upgrade adopted** | 12 windows reconstructed with **Qwen3-VL-8B** (commit 0c351dd) on a V100, prompt **v5**: `reconstruction.json`, transcripts, error sheets. 4B results archived. | The model runs on the professor's GPU server: the laptop has no GPU, and the server beat Colab. The prompt classifies the type first, then asks for a timeline; JSON is validated and repaired. v1→v5 fixed **format** problems only (v5: compact JSON, because 8B answers were cut off at the token limit). 8B was adopted because its timelines name the actual contact or fall; its type step is weaker, so Phase 5 never trusts the VLM type alone. |
| 5 Factors + verification | **Done and audited (gate met)** | `evidence.json`, `verification.json`, `contributing_factors.json`, `phase5/report.html`, claim test table | **Deterministic rules, no verifier LLM.** Claims come from Phase 3 candidates and VLM events; each claim type has its own evidence rule. Speed, intent, driver state, fault and injury are always unsupported. Confidence comes from independent CV evidence, never from the model. VLM statements are weak evidence and never support themselves. Compound statements are checked clause by clause, and the weakest clause decides. Factors only come from behaviour ≥ 0.2 s before contact, are at most Moderate, and include alternatives. Otherwise the clip abstains. |
| 6 Report + UI | **Done and audited (gate met)** | `final_report.json`, `final_report.pdf` per clip; `app/streamlit_app.py`; background job runner `pipeline.py` | **JSON first, PDF rendered only from it.** Claims are copied verbatim; the summary only quotes claims by ID; insufficient evidence is shown as "not established"; unsupported claims are omitted (IDs listed). Windows stay in Phase 3 rank order (verdict ordering promoted a false verification). The pipeline runs as a separate process, and the UI polls a status file. Without a GPU the VLM step is recorded as not run, never faked. The app is local-only, with a content warning and opt-in footage. |
| 7 Evaluation + packaging | **Done and audited (gate met)** | `eval_phase7.py` → `outputs/phase7_metrics.json`, `docs/PHASE_7_METRICS.md`; held-out clips; UA-DETRAC detection/tracking scores; lock file, `fetch_assets.py`, `demo.py`; screenshots | **Held-out labels frozen by SHA-256 before any run; nothing tuned on them.** Detection is scored against the dataset's own ground truth. The demo runs the app's own job pipeline on a public-domain clip and compares with the known result. Without a VLM answer a window is never verified (it goes to review). |

**Phase 3 results (12 development clips, labels corrected and approved 2026-12-02):**
* clip-level precision 1.00, recall 0.857, F1 0.923;
* found 6/7 at any rank and 5/7 as the top candidate;
* incident type correct 6/6;
* 0 false alarms on 4 no-incident clips.

**Known limits:**
* **000237 is missed:** the truck-into-median event is too weak for the rules, and YOLO-World can't see the median at 480×360.
* **LAPD is found only at rank 4, as "uncertain":** the camera moves and the impact is hidden by a freeze in the footage.
* On held-out incident clips Phase 3 found **0/3**, then **1/6** on a fresh set (see Phase 7 results): the scores above are a development fit.

**Phase 4 results (Qwen3-VL-8B, prompt v5; assistant-drafted review, owner to confirm):**
* Type correct on 4/6 true incident windows. 000339 came back unclear and 000351 #1 no_incident (4B got 5/6). All 3 false candidates rejected; 1 overcall (LAPD #2).
* The key contact or fall is stated correctly in **4/6** true windows: 000198, 000264, 0IPAg, and LAPD (4B: 1/6).
* 000339 has no timeline. 000351 #4 still names the wrong rider (B5).
* 4 duplicate warnings (4B: 14). One injury statement was blocked by the validator. 20 cited boxes don't match the tracks (weak localization).

**Phase 5 results (on the 8B timelines):**
* 6/7 incident clips get a verified incident claim that overlaps the label:
  * 4 supported: 000198, 000264, 000339, 0IPAg;
  * LAPD partially supported, because the impact is in frozen footage;
  * 000351 sent to review, because the VLM says no_incident while CV shows contact.
  * The 7th incident (000237) was missed by Phase 3, so that clip abstains.
* 4/4 no-incident clips abstain.
* VLM statements: 11 supported, 20 partial, 3 insufficient, 1 review, 4 duplicates rejected. Every wrong 8B statement found in review was rejected, downgraded or flagged.
* Claim test table: **66/66** invalid claims rejected (speed, intent, fault, right of way, injury, unknown IDs, times outside the video, contradicted motion).
* **Known false verification:** two 000351 windows after the crash (#2, #4) are verified, because every CV signal agrees there. Human review remains responsible.

**Phase 7 results** (details: `docs/PHASE_7_REPORT.md`):
* **Held-out** (2 no-incident clips): Adare abstains. **Chiang Mai: Phase 3 raised 2 false windows** (small distant two-wheelers, overlapping boxes); the VLM rejected both, so both went to review and no factors were named. No false incident is reported, but Phase 3's held-out false-alarm rate is 1/2.
* **Held-out incidents (3 CADP clips): Phase 3 found 0/3**, end to end 0/3. Why:
  * 000309: two white cars are tracked as one box until after the impact;
  * 000222: the striking truck is hidden behind the other, so its track is lost;
  * 000246: two motorcycles, and the contact rule never pairs two two-wheelers.
  * On 000222 the report names one wrong factor (single-vehicle loss of control at 5.2–6.5 s, the aftermath), flagged for review, with "a collision with something outside the view" as an alternative.
  * Privacy on these clips: 3 legible-size audit hits, 0 real residuals.
* **Recall work** (development only): two-wheeler pairs added to the contact rule (`vehicle_vru.two_wheeler_pairs`), with no candidate change on any existing clip. A merged-box split rule (added a false window) and side contact (no effect) were tried and dropped.
* **Fresh held-out (6 CADP incident clips, frozen first): Phase 3 found 1/6.**
  * 000854 found, verified (Strong) and reported with the right road users; 1 Weak factor (converging paths).
  * The 5 misses (000106, 000157, 000327, 000344, 000548) abstain, with no wrong statements. In each, one road user is not tracked through the impact: motorcycles not tracked, a bus not detected, road users too far away.
  * Privacy: 11 legible-size audit hits; one possible unmasked plate area (000854 f375, 27×11 px, nothing readable).
* **Detection vs UA-DETRAC ground truth:** recall 0.63/0.87 (small < 40 px: 0.41–0.65; medium/large 0.92–1.00); precision 0.75 is a lower bound (unannotated real vehicles). Tracking: MOTA 0.41/0.49, IDF1 0.69/0.78.
* **VLM** (16 windows): valid JSON 16/16; type and key event 5/7; false windows rejected 5/6; the 000222 aftermath window is described correctly but typed single_vehicle.
* **Reports:** 94 % of reported claims cite a CV measurement; 0 unsupported claims reported.
* **Clean-setup demo:** fresh repo copy + new venv from the lock file + hash-checked weights: 161 passed / 12 skipped; LAPD demo PASSED in 5,583 s (4/4 windows, same track IDs, same 447 privacy masks, report 17/17).

**Software health:**
* 177 tests pass (49 for Phase 5, 15 for Phase 6, 9 for Phase 7, 2 new for the two-wheeler rule);
* `check_phase2.py` passes 24/24 clips × 17 checks, `check_phase3.py` 24/24 × 15, `check_phase4.py` 24/24 × 14, `check_phase5.py` 24/24 × 16, and `check_phase6.py` 25/25 reports × 17 (24 clips plus the test upload);
* `run_phase5.py tests`: 99/99 invalid claims rejected.

## 4. Next steps (in order)
0. **Now: the owner reviews Phase 7.**
   * Read `docs/PHASE_7_REPORT.md` and `docs/PHASE_7_METRICS.md`.
   * Confirm the Phase 7 labels: `data/labels/commons_*.yaml`, `cadp_000309/000222/000246.yaml`, the six fresh `cadp_000106/000157/000327/000344/000548/000854.yaml`; the exclusions (000087, 000752, 001228); the Phase 7 rows of `data/labels/phase4_review.yaml`.
1. **Candidate recall on new footage** (fresh held-out 1/6; most important gap). Tried: GPU detection with larger models, upscaling and tiling. They detect more objects but make the pipeline worse with the current rules (Phase 7 report, *Detection on the GPU server*). Options:
   * (a) more development clips (masking now takes minutes on the GPU), then re-tune Phase 3 for yolo11x;
   * (b) a VLM screening fallback when Phase 3 finds nothing (VLM-only windows always go to review).
   Either way, measure on another freshly frozen held-out set. **Decided 2026-12-06: (a).** Held-out set 3 is frozen (17 clips after vetting, Phase 7 report); development clips labelled (27 new CADP, 4 UA-DETRAC) and box fusion adopted in Phase 2; GPU run done (yolo11s 18/43 development incident clips found, yolo11x 12/43: yolo11s kept); re-tuned (option A) and held-out set 3 run once: 5/14 found, 2/3 false alarms (Phase 7 report). Open: false alarms on normal traffic need a new rule or a VLM check, not thresholds.
2. Phase 3 in dense two-wheeler traffic, small-object detection (SAHI), moving-camera compensation: measure only on held-out clips.
3. Optional VLM experiments: a prompt without CV hints; native video input.
4. Reviewer actions in the app; authentication before anything is shared; a small user study.

*Done earlier (kept for the record): GPU access; Phase 4 and the 8B upgrade; Phases 5, 6 and 7.*

## 5. Open decisions (owner's call)
| Decision | Options | Notes |
|---|---|---|
| 000351 after-crash windows (#2, #4) | treat as part of the incident / as separate false candidates | Phase 5 verifies them because every CV signal agrees; they are not the labelled event. |
| Phase 4 further experiments | no-CV-hint prompt / video input / none | The 8B upgrade is done and adopted (owner approved trying 8B on 2026-12-05). |
| 000237: second party? | keep `vehicle_object` only / also record a possible vehicle_vehicle contact | A silver car (V16/V33) is at the truck front at ~1.87–2.03 s; contact can't be confirmed. Recorded in that label's `open_question`. |
| 08PPP (snow skids) | label specific skid events / keep it out of scoring | It is unlabelled and unscored now. |
| Next recall step | **decided 2026-12-06: more development data, then re-tune Phase 3** (VLM screening fallback kept as an option) | Fresh held-out recall was 1/6; a stronger detector alone makes the pipeline worse (development 6/10 → 4/10). |
| Ultralytics usage sync | leave on / `yolo settings sync=False` | Ultralytics sends anonymous usage events by default; a machine setting, not changed. |
| Repo visibility | public now / private | The owner plans to make it private later. Advice: no licence file while it may go private; AGPL-3.0 if it stays public (YOLO is AGPL). Going private later doesn't undo existing clones or forks. |
| Windows username in docs | leave / make paths generic | 2 files (e.g. `accident_reconstruction/README.md`) contain local `C:\Users\...` paths. |

## 6. Working agreements (always follow)
* **Phase-gated:** finish a phase, report it in full (`docs/PHASE_N_REPORT.md`), keep everything working (tests and checks pass), then **ask before starting the next phase**.
* **Commits and PRs in the owner's name only** (KhyaatiRungta, GitHub no-reply email). No co-author lines and no AI-assistant names anywhere in the repo or its history.
* **Privacy:**
  * nothing unmasked is displayed or sent to a model;
  * no face recognition, no plate OCR;
  * raw footage and outputs never go to git.
* **Honesty:**
  * never claim untested improvements;
  * never hard-code clip-specific results;
  * never change labels or ground truth silently (propose, then apply only after approval);
  * separate model performance from software test results.
* **Speed matters** (CPU-only laptop):
  * benchmark before long runs;
  * don't upscale beyond native resolution;
  * run heavy jobs while plugged in (3–5× slower on battery).
* Keep parameters in `config.yaml`, reusable code in `src/`, and use Pydantic schemas (don't rename fields).

## 7. How to check the project quickly
From `accident_reconstruction/`, with the venv:
```
python -m pytest -q                  # expect 179 passed
python scripts/check_phase2.py       # expect 24/24 clips pass all 17 checks
python scripts/check_phase3.py       # expect 24/24 clips pass all 15 checks
python scripts/check_phase4.py       # expect 24/24 clips pass all 14 checks
python scripts/check_phase5.py       # expect 24/24 clips pass all 16 checks
python scripts/check_phase6.py       # expect 25/25 reports pass all 17 checks
python scripts/eval_phase7.py        # all metrics -> docs/PHASE_7_METRICS.md
python scripts/fetch_assets.py --check   # weights + demo clip present and hash-verified
python scripts/demo.py               # known-clip demo (~1.5 h on CPU); --synthetic for a quick check
python -m streamlit run app/streamlit_app.py   # the app, http://127.0.0.1:8501
python scripts/run_phase5.py tests   # expect 99/99 invalid claims rejected
python scripts/eval_phase3.py        # Phase 3 scores, development clips (--split test|all)
python scripts/eval_phase5.py        # Phase 5 scores against the labels
```

## 8. Gotchas learned the hard way
* **OneDrive** syncing `outputs/` uses 2–3 CPU cores and slows long runs; pause it from the tray during heavy jobs.
* `audit_masks.py --clip-id ...` now **merges** into `outputs/phase1_audit.json` (it overwrote it before Phase 7). Use `--no-tta` like the existing results.
* **New clips: run Phase 0 first** (`vet_clips.py` and `preview_clip.py`): vetting decides fixed vs moving camera for Phases 2–3, and Phase 6 needs `input_metadata.json`. `fix_privacy.py` after Phase 3 (the app's pipeline does this itself).
* **Windows long paths:** a venv in a deep folder fails to install torch 2.15. Keep it short (e.g. `~/venvs/accrecon`) or enable long paths.
* `draft_labels.py` / `draft_participants.py` no longer overwrite existing files. Approved corrections live in the files themselves (`revision` / `previous` fields).
* Phase 1 holds masks ±2 frames, except the per-frame `lying_person_follow` masks (a spill there once hid LAPD's pre-impact frame).
* Some package installs are blocked by the tool-permission system; the owner may need to run them.
* For Windows paths in Python, use `C:/...` rather than Git Bash `/c/...` paths.
* **Held-out labels:** write them before Phase 2 with road users as `participant_boxes` (a box in one frame), commit, then run `map_participants.py` once after Phase 2. Never write a frozen file in Python text mode on Windows: it turns LF into CRLF and breaks the hash (the script now uses bytes).
* `vet_clips.py --preview` rewrites every clip's `input_metadata.json`; regenerate any report it marks out of date (`run_phase6.py --clip-id …`).
* **GPU server, Phases 1–3:** use env `accrecon-cv` with `PYTHONNOUSERSITE=1 ACCRECON_WEIGHTS_DIR=~/accrecon/cv/weights ACCRECON_DEVICE=cuda:0 YOLO_OFFLINE=1`, and pick a free GPU with `CUDA_VISIBLE_DEVICES`. torch must be a CUDA 12.x build: CUDA 13 does not support the V100. Long jobs go through `setsid nohup`; a blocking remote call longer than about 20 minutes times out.
* `run_phase3.py --all` rewrites every `collision_analysis.json`, so all reports become out of date: rerun `run_phase5.py --all` and `run_phase6.py --all` afterwards.
* CADP thumbnails for choosing clips: list a folder with `drive.google.com/embeddedfolderview?id=<folder id>`, download one file with `drive.usercontent.google.com/download?id=<file id>&export=download&confirm=t` (about 1 frame per second; retry empty listings).
* **GPU server** (address and login are kept OUT of git and this file):
  * login is with an SSH key on the laptop (`~/.ssh/gpu_server`); the password is stored nowhere;
  * the login wrapper drops you into a container and needs a terminal (`ssh -tt`); `scp`/`sftp` and reverse tunnels don't work, so files go over the terminal as checksummed base64;
  * the project lives in `~/accrecon` with conda env `accrecon`. Always use `PYTHONNOUSERSITE=1`, otherwise user-level packages leak in;
  * the model copies are `~/accrecon/models/Qwen3-VL-8B-Instruct` (current) and `...-4B-Instruct`; run with `--model-path` and `HF_HUB_OFFLINE=1`;
  * `run` writes outputs on the server; bring them back with a results zip and `run_phase4.py import`, then `revalidate` (keeps the GPU timings);
  * the Hugging Face "xet" download stalled; the chunked parallel download worked;
  * the shared account also has another env (`drowsy`) and 85 GB of other models: leave them alone.
  * the container allows 2048 threads in total and the other project can use over 1000: two parallel Phase 1 runs failed with `Could not open codec h264, error: -11`. Run Phase 1 as one process and cap threads (`OMP_NUM_THREADS=4 OPENCV_FFMPEG_CAPTURE_OPTIONS="threads;2"`); check failed clips in the JSON summary.

## 9. Change log
* **2026-11-30:** Plan finalised. Phase 0 done.
* **2026-12-01:** Phase 1 done (masking, residual audit).
* **2026-12-02:**
  * Phase 2 done; participant IDs drafted and approved.
  * Phase 3 built, audited (round 3), with a vanish probe, an unambiguous-partner rule, a 3× size cap and a scorer fix.
  * Labels verified; 5 corrections approved and applied.
  * Privacy fixes: the LAPD lying pedestrian is now masked; a 000339 oversized blur was split.
  * Phase 4 built: packages, prompts v1, validator and repair, mock and Qwen backends, Colab notebook and bundle.
* **2026-12-03:**
  * Project pushed to GitHub (private), with commits only in the owner's name.
  * Assistant name removed from all files and history.
  * Repo made public; top-level README added.
* **2026-12-04:** GPU recommendation (L4 preferred, T4 minimum) and a draft request mail to the professor.
* **2026-12-05:**
  * This state file created.
  * University GPU server set up (key-based SSH, isolated conda env, model verified by SHA-256).
  * Phase 4 run with prompts v1→v4 (format fixes); results reviewed.
  * Phase 4 audit fixed:
    * stale mock records on 7 no-candidate clips;
    * a mock-overwrite guard;
    * 3 new grounding warnings (duplicates, vague times, unseen IDs), which now force manual review;
    * `check_phase4.py` and `revalidate` (replay, no GPU).
  * Report rewritten; 101 tests pass.
  * Owner approved trying **Qwen3-VL-8B** and then Phase 5.
  * 8B downloaded (SHA-256 verified) and run. Prompt v5 fixes 8B's cut-off JSON; `max_new_tokens` is now 3072.
  * 8B adopted: key events stated correctly in 4/6 vs 1/6 windows. 4B results archived.
  * Phase 4 fixes:
    * `run` now records no-candidate clips;
    * `revalidate` keeps the GPU timings.
  * **Phase 5 built:**
    * evidence index;
    * claim verification with per-type rules and clause splitting;
    * confidence from evidence;
    * contributing factors with abstention;
    * `check_phase5.py`, the claim test table and `eval_phase5.py`.
  * Phase 5 audit fixed 11 errors (see its report). Gate met; 151 tests pass.
  * **Phase 6 built:**
    * `final_report.json` + PDF built only from the verified JSON (claims verbatim);
    * background job runner for Phases 0–6;
    * Streamlit app;
    * `check_phase6.py` (17 checks), 15 tests.
  * End-to-end upload job verified (741 s on the CPU). App tabs verified in the browser.
  * Phase 6 audit fixed 9 errors, including the app listening on every network interface (now 127.0.0.1 only). Gate met; 166 tests pass.
  * **Phase 7 built and audited** (owner go-ahead):
    * 2 held-out Commons clips (labels frozen by SHA-256 first); the VLM was run on the GPU server for the 2 Chiang Mai windows;
    * `eval_phase7.py`, `evaluation.py` (UA-DETRAC detection and tracking scores), `fetch_assets.py`, `requirements-lock.txt`, `demo.py`;
    * the clean-setup demo passed.
  * Phase 7 audit fixed 13 errors/gaps, notably:
    * privacy fixes now run inside the app pipeline;
    * a window without a VLM check is never verified;
    * `eval_phase5` window matching;
    * `eval_phase3` split mixing.
  * Gate met; 174 tests pass.
  * New packages: streamlit, reportlab, pypdf (licences in `docs/LICENSES.md`).
  * **Held-out incident clips** (owner go-ahead):
    * CADP 000309, 000222, 000246 downloaded, labelled from contact sheets and committed (`8d90382`) before any stage ran; 000087 excluded first (frame rate about 3–5 fps, panning);
    * Phases 0–6, with the VLM on the GPU server for the one 000222 window; nothing tuned;
    * **Phase 3 found 0/3**; one wrong factor on 000222 (flagged for review); privacy: 0 real residuals.
  * Fixes:
    * `map_participants.py` (box → track ID after Phase 2, append-only) and its test;
    * a CRLF rewrite caught by the hash check and fixed;
    * the end-to-end score now flags a missed incident with factors on an unrelated window;
    * 2 reports regenerated after re-vetting.
  * 175 tests pass.
  * **Recall work** (owner go-ahead):
    * 000309/000222/000246 moved to development;
    * two-wheeler pairs added to the contact rule (`1871e13`); two other rule ideas tried and dropped;
    * 6 fresh CADP held-out clips chosen by footage-only rules, labels committed first (`79b8ce9`); 000752 and 001228 excluded before any run;
    * **Phase 3 found 1/6** (000854, verified and reported correctly); the 5 misses abstain; the bottleneck is detection and tracking of the struck road user;
    * Phases 5–6 regenerated for all clips (content identical); 177 tests pass.
* **2026-12-06:**
  * **Detection on the GPU server** (owner go-ahead):
    * env `accrecon-cv` set up; Phases 1–3 reproduce the laptop exactly; masking about 24× faster;
    * new options, off by default: `ACCRECON_DEVICE`, `detection.upscale`, tiled detection (`detection.sahi`);
    * `scripts/exp_detection.py`; yolo11n/m/l/x pinned in `fetch_assets.py`.
  * 10 detector settings compared; yolo11x and tiling compared end to end. All are worse end to end with the current rules, so the configuration is unchanged. 179 tests pass.
  * **More data and re-tuning, held-out set 3** (owner go-ahead, 2026-12-06): thumbnails of 250 more CADP folders judged by footage rules (50 pass, 5 duplicates); seeded split; 4 held-out clips excluded on full frames before any run and replaced by seeded draws; 19 held-out labels (15 CADP, 4 UA-DETRAC) committed and hash-frozen before any run; the 8 previously held-out clips moved to development. Selection record: `data/clip_selection_2026-12-06.tsv`.
  * **Development set and tracking fixes** (2026-12-06): 27 new CADP development labels (drafted from full frames before any run; the owner chose not to review them) and 4 UA-DETRAC; 4 more clips excluded by the footage rules (000607, 000697, 000913, 001343); Phase 0 vetting excluded held-out 000352 and UA-DETRAC 40903 (measured as moving). Phase 2: `fuse_detections` (rider + bike, cross-class duplicates) adopted; `recover_tracklets` and the occlusion-aware join built, tested, left off; `exp_detection.py` scores development labels only and caches detections. Results in the Phase 7 report. 183 tests pass.
  * **GPU run of Phases 1–3 on all 74 clips** (2026-12-06): server pulled to `a013eec`; 50 clips uploaded; Phase 1 on 45 new clips; Phases 2–3 with yolo11s and yolo11x (fusion on). Development split only: yolo11s finds 18/43 incident clips (top-1 15/43, 5/10 false alarms), yolo11x 12/43 (3/10). yolo11s kept. First attempt hit the server's thread limit (see Gotchas) and was rerun.
  * **Phase 3 re-tune and held-out set 3** (2026-12-06): `scripts/tune_phase3.py` (1,024 settings, leave-one-clip-out); owner chose option A (`max_ground_offset_box_heights` 0.5, `min_closing_speed_hps` 0.15, `min_moving_speed_hps` 0.4). Development 24/43 found, 5/10 flagged. Held-out set 3 run once: 5/14 found (types 5/5), 2/3 flagged. UA-DETRAC 39361 marked as an expected failure in the regression test. 182 tests pass, 1 expected failure.
  * **Phases 4–6 on held-out set 3, tracking retry, scorer fix** (2026-12-06): Phase 0 previews, privacy fixes, Phase 4 (Qwen3-VL-8B), Phases 5–6 on the 17 frozen clips: 4/14 verified, 2/3 false incidents, 17 reports. `map_participants.py` appends the mapping when a label has no placeholder (frozen text kept as a byte-identical prefix; 14 set-3 labels mapped). `eval_phase3.py` leaves out vetting-excluded held-out clips. Recovery limited to two-wheelers / pedestrians and a looser occlusion join tested: no gain, both off. Context file: execution status and the execution decisions added.
  * **Plain-language section** (2026-12-06, owner request): `plain_language.py` (templates, citations, 12-term glossary), `llm_summary.py` (OpenRouter, checks, retry, cache, `.env` key), Phase 6 PDF opens with "In plain words"; checker +2 checks (ID / verbatim checks read the detailed part only). 42 reports regenerated (25 laptop, 17 server), all pass. 12 new tests; 194 pass, 1 expected failure. AI summary not yet run: the owner adds the key to `.env` later.
  * **AI summary run** (2026-12-07): key in the git-ignored `.env`. The key had also been typed into the tracked `.env.example`; that file was restored before any commit, so the key was never committed. Fixes: `max_tokens` 800 (free-tier HTTP 402), HTTP status in the note, failed requests not cached, at least 3 sentences when there is more to cite, no call when a clip has no verified statements. 4 clips run, about $0.04; all reports pass the checker; 13 plain-language tests.
  * **Missed clips, ID changes, full rerun** (2026-12-07/08): diagnosis of 000309/000237/000327/000548; young-partner exception (off, no LOCO gain); 4 trackers + 2 joining settings compared; the best for identity (ID switches 5 → 2) made the pipeline worse end to end, so it was reverted. `make_tracker` reads tracker files from `configs/` first; `exp_detection.py` reports ID switches and ±1.5 s identity; `tune_phase3.py` takes a custom grid (`TUNE_GRID`, `TUNE_OUT`). Phases 2–6 rerun on all 73 clips with the validated settings; laptop outputs replaced (old ones archived); all reports pass the checker.
