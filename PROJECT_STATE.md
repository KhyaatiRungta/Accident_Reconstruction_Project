# Project state: read this first

**Last updated:** 2026-12-05 (Phase 6 built and audited)
**One-line status:** Phases 0–6 are done.
* Phase 4 now runs **Qwen3-VL-8B** (prompt v5) on the university GPU server: it states the key contact or fall correctly in 4/6 incident windows (4B: 1/6).
* Phase 5 verifies every statement deterministically against the computer-vision evidence and names contributing factors only where the evidence allows. Its gate is met.
* Phase 6 writes `final_report.json` and a PDF that only restate verified claims, verbatim, and adds a local Streamlit app: upload, background job, evidence review. Its gate is met.

**Waiting for the owner's go-ahead before Phase 7** (evaluation + packaging).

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
| Phase reports (full detail) | `accident_reconstruction/docs/PHASE_0..6_REPORT.md` | yes |
| Licence register | `accident_reconstruction/docs/LICENSES.md` | yes |
| Clip list / reference labels | `accident_reconstruction/data/manifest.csv`, `data/labels/*.yaml`, `data/labels/LABEL_REVIEW.md` | yes |
| Colab notebook (Phase 4) | `accident_reconstruction/notebooks/phase4_qwen_colab.ipynb` | yes |
| Streamlit app (Phase 6) | `accident_reconstruction/app/streamlit_app.py`, bound to 127.0.0.1 by `.streamlit/config.toml` | yes |
| Uploaded videos (app) and job status | `accident_reconstruction/data/raw/uploads/`, `outputs/_jobs/<job_id>/` | **no** |
| Raw footage (13 clips) | `accident_reconstruction/data/raw/` | **no** (CADP: research only, no redistribution) |
| All generated outputs (masked videos, tracks, candidates, packages, reports) | `accident_reconstruction/outputs/` | **no** (derived from footage) |
| Colab upload bundle | `accident_reconstruction/outputs/phase4_bundle.zip` (10.8 MB) | **no** |
| Archived Phase 4 runs (4B v4, 8B v4, 8B v5) + 4B-based Phase 5 results | `accident_reconstruction/outputs/_phase4_archive/` (server: `~/accrecon/runs/`) | **no** |
| Python environment | `~/venvs/accrecon` (Python 3.12, CPU), kept outside OneDrive on purpose | no |
| Model weights | `~/venvs/weights` (yolo11n/s/m, yolo26m_face_lp, YuNet, yolov8s-worldv2, CLIP) | no |
| GitHub | https://github.com/KhyaatiRungta/Accident_Reconstruction_Project (currently **public**; the owner plans to make it private later) | — |

**The 13 clips:**
* CADP: 000198, 000237, 000264, 000339, 000351, 0IPAg, 08PPP;
* UA-DETRAC (no incident): MVI_39501, 39511, 39361, 40773;
* LAPD (Wikimedia Commons, moving camera): NR24259dc;
* synthetic_001 (test fixture).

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
| 7 | Not started | — | Phase 7: evaluation per incident type, README, clean-setup demo. |

**Phase 3 results (12 development clips, labels corrected and approved 2026-12-02):**
* clip-level precision 1.00, recall 0.857, F1 0.923;
* found 6/7 at any rank and 5/7 as the top candidate;
* incident type correct 6/6;
* 0 false alarms on 4 no-incident clips.

**Known limits:**
* **000237 is missed:** the truck-into-median event is too weak for the rules, and YOLO-World can't see the median at 480×360.
* **LAPD is found only at rank 4, as "uncertain":** the camera moves and the impact is hidden by a freeze in the footage.
* There are no held-out clips.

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

**Software health:**
* 166 tests pass (49 for Phase 5, 15 for Phase 6);
* `check_phase2.py` passes 13/13 clips × 17 checks, `check_phase3.py` 13/13 × 15, `check_phase4.py` 13/13 × 14, `check_phase5.py` 13/13 × 16, and `check_phase6.py` 14/14 reports × 17 (13 clips plus the test upload);
* `run_phase5.py tests`: 66/66 invalid claims rejected.

## 4. Next steps (in order)
0. **Now: the owner reviews Phases 4–6.**
   * Read `docs/PHASE_6_REPORT.md`.
   * Open a few PDFs (`outputs/<clip>/final_report.pdf`, overview `outputs/phase6_index.html`).
   * Try the app: `python -m streamlit run app/streamlit_app.py`.
   * **Phase 7 starts only after the go-ahead.**
1. **Phase 7 (after go-ahead): evaluation and packaging.**
   * Metrics per incident type across all stages (descriptive; development clips).
   * Ideally a few **new, never-tuned clips** to measure honestly.
   * Final README, a clean-setup demo run on a known sample clip, limitations and future work.
2. Optional Phase 4 experiments (not blocking):
   * a prompt without the CV-signal list;
   * native video input.

*Done earlier (kept for the record): GPU access; Phase 4 run and the 8B upgrade; Phase 5; Phase 6.*

## 5. Open decisions (owner's call)
| Decision | Options | Notes |
|---|---|---|
| 000351 after-crash windows (#2, #4) | treat as part of the incident / as separate false candidates | Phase 5 verifies them because every CV signal agrees; they are not the labelled event. |
| Phase 4 further experiments | no-CV-hint prompt / video input / none | The 8B upgrade is done and adopted (owner approved trying 8B on 2026-12-05). |
| 000237: second party? | keep `vehicle_object` only / also record a possible vehicle_vehicle contact | A silver car (V16/V33) is at the truck front at ~1.87–2.03 s; contact can't be confirmed. Recorded in that label's `open_question`. |
| 08PPP (snow skids) | label specific skid events / keep it out of scoring | It is unlabelled and unscored now. |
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
python -m pytest -q                  # expect 166 passed
python scripts/check_phase2.py       # expect 13/13 clips pass all 17 checks
python scripts/check_phase3.py       # expect 13/13 clips pass all 15 checks
python scripts/check_phase4.py       # expect 13/13 clips pass all 14 checks
python scripts/check_phase5.py       # expect 13/13 clips pass all 16 checks
python scripts/check_phase6.py       # expect 14/14 reports pass all 17 checks
python -m streamlit run app/streamlit_app.py   # the app, http://127.0.0.1:8501
python scripts/run_phase5.py tests   # expect 66/66 invalid claims rejected
python scripts/eval_phase3.py        # Phase 3 scores (see section 3)
python scripts/eval_phase5.py        # Phase 5 scores against the labels
```

## 8. Gotchas learned the hard way
* **OneDrive** syncing `outputs/` uses 2–3 CPU cores and slows long runs; pause it from the tray during heavy jobs.
* `audit_masks.py --clip-id ...` **overwrites** `outputs/phase1_audit.json` with only those clips. Re-run it on all clips afterwards (`--no-tta`).
* `draft_labels.py` / `draft_participants.py` no longer overwrite existing files. Approved corrections live in the files themselves (`revision` / `previous` fields).
* Phase 1 holds masks ±2 frames, except the per-frame `lying_person_follow` masks (a spill there once hid LAPD's pre-impact frame).
* Some package installs are blocked by the tool-permission system; the owner may need to run them.
* For Windows paths in Python, use `C:/...` rather than Git Bash `/c/...` paths.
* **GPU server** (address and login are kept OUT of git and this file):
  * login is with an SSH key on the laptop (`~/.ssh/gpu_server`); the password is stored nowhere;
  * the login wrapper drops you into a container and needs a terminal (`ssh -tt`); `scp`/`sftp` and reverse tunnels don't work, so files go over the terminal as checksummed base64;
  * the project lives in `~/accrecon` with conda env `accrecon`. Always use `PYTHONNOUSERSITE=1`, otherwise user-level packages leak in;
  * the model copies are `~/accrecon/models/Qwen3-VL-8B-Instruct` (current) and `...-4B-Instruct`; run with `--model-path` and `HF_HUB_OFFLINE=1`;
  * `run` writes outputs on the server; bring them back with a results zip and `run_phase4.py import`, then `revalidate` (keeps the GPU timings);
  * the Hugging Face "xet" download stalled; the chunked parallel download worked;
  * the shared account also has another env (`drowsy`) and 85 GB of other models: leave them alone.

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
  * New packages: streamlit, reportlab, pypdf (licences in `docs/LICENSES.md`).
