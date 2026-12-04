# Project state: read this first

**Last updated:** 2026-12-05 (Phase 4 run and audit)
**One-line status:** Phases 0–4 are done. Phase 4 ran Qwen3-VL-4B on the university GPU server: incident types are useful, timelines are thin, and the gate is partly met. The Phase 4 audit fixed 7 errors (see its report). **Waiting for the owner's go-ahead before Phase 5.**

> **How to use this file.** Start every new chat or work session by reading it. It is the living status of the project: what exists, what was decided and why, and what to do next. **Update it after every change**: the status line, the affected section, *Next steps*, *Open decisions*, and a dated line in the *Change log*. The fixed design (goals, phases, evaluation plan) is in [`PROJECT_CONTEXT.md`](PROJECT_CONTEXT.md). This file records progress against it.

---

## 1. What the project is
A research prototype that turns road-incident CCTV video into a structured, auditable reconstruction:
1. privacy masking (faces and licence plates);
2. detection and tracking of road users;
3. the likely incident window and the road users involved;
4. a vision-language-model (Qwen3-VL-4B) event timeline grounded in frames and track IDs;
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
| Phase reports (full detail) | `accident_reconstruction/docs/PHASE_0..4_REPORT.md` | yes |
| Licence register | `accident_reconstruction/docs/LICENSES.md` | yes |
| Clip list / reference labels | `accident_reconstruction/data/manifest.csv`, `data/labels/*.yaml`, `data/labels/LABEL_REVIEW.md` | yes |
| Colab notebook (Phase 4) | `accident_reconstruction/notebooks/phase4_qwen_colab.ipynb` | yes |
| Raw footage (13 clips) | `accident_reconstruction/data/raw/` | **no** (CADP: research only, no redistribution) |
| All generated outputs (masked videos, tracks, candidates, packages, reports) | `accident_reconstruction/outputs/` | **no** (derived from footage) |
| Colab upload bundle | `accident_reconstruction/outputs/phase4_bundle.zip` (10.8 MB) | **no** |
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
| 4 VLM reconstruction | **Done (gate partly met)** | 12 windows reconstructed with Qwen3-VL-4B (commit ebb281e) on a V100, prompt **v4**: `reconstruction.json`, transcripts, error sheets | The model runs on the professor's GPU server: the laptop has no GPU, and the server beat Colab. The prompt classifies the type first, then asks for a timeline; JSON is validated and repaired. v1→v4 fixed **format** problems only (image vs frame numbers, empty timelines, the repair prompt shape). |
| 5–7 | Not started | — | Phase 5: contributing factors and verification. Phase 6: report and Streamlit UI. Phase 7: evaluation. |

**Phase 3 results (12 development clips, labels corrected and approved 2026-12-02):**
* clip-level precision 1.00, recall 0.857, F1 0.923;
* found 6/7 at any rank and 5/7 as the top candidate;
* incident type correct 6/6;
* 0 false alarms on 4 no-incident clips.

**Known limits:**
* **000237 is missed:** the truck-into-median event is too weak for the rules, and YOLO-World can't see the median at 480×360.
* **LAPD is found only at rank 4, as "uncertain":** the camera moves and the impact is hidden by a freeze in the footage.
* There are no held-out clips.

**Phase 4 results (prompt v4, assistant-drafted review, owner to confirm):**
* Type correct on 5/6 true incident windows (000351 → unclear). All 3 pure false candidates rejected as no_incident.
* Timelines exist for 4/6 true windows; none for 000339 and 000351. They miss contact/fall moments, use whole-window times, and include 2 wrong-ID statements and some CV-hint paraphrasing.
* 0 forbidden claims in 33 answers. 12 cited boxes don't match the tracks (weak localization; the conversion was verified).
* **Phase 5 must treat VLM statements as weak, unverified evidence.**

**Software health:**
* 101 tests pass;
* `check_phase2.py` passes 13/13 clips × 17 checks, `check_phase3.py` 13/13 × 15, and `check_phase4.py` 13/13 × 14.

## 4. Next steps (in order)
0. **Now: the owner reviews Phase 4.** Read the results in `docs/PHASE_4_REPORT.md`, optionally confirm `outputs/<clip>/phase4/error_sheet.csv`, and decide on the Phase 4 options (Qwen3-VL-8B, a prompt without CV hints, video input, or accept 4B). **Phase 5 starts only after the go-ahead.**
   *Steps 1–4 below are DONE (kept for the record).*
1. **Get GPU access** (done: the professor provided a university GPU server with 2× V100 32 GB). A mail to the professor asks for Colab Pro or compute units: **NVIDIA L4 (24 GB) preferred, T4 (16 GB) minimum.** Reason: Qwen3-VL-4B in fp16 needs about 9 GB plus memory for 16 images per request; the L4 is 2–3× faster than the T4 and has bf16. The A100 is overkill.
2. **Run Phase 4 on Colab:**
   * open `notebooks/phase4_qwen_colab.ipynb` and set the runtime to L4 or T4;
   * upload `outputs/phase4_bundle.zip` and run all cells (about a 9 GB model download, then 1–3 min per window; 12 windows);
   * download `phase4_results.zip`.
   If the bundle is older than the latest packages, rebuild it first: `python scripts/run_phase4.py bundle`.
3. **Import:** `python scripts/run_phase4.py import phase4_results.zip`. The overview appears in `outputs/phase4_index.html`.
4. **Phase 4 gate (needs the human):** fill `outputs/<clip>/phase4/error_sheet.csv`, recording missed events, wrong IDs, wrong order, fabricated details and unsupported certainty. Gate: a useful, mostly grounded event sequence, with errors understood **before** any polished reporting.
5. **Discuss the Phase 4 outcome, then start Phase 5 only with the owner's go-ahead.**

## 5. Open decisions (owner's call)
| Decision | Options | Notes |
|---|---|---|
| Phase 4 model / prompt | Qwen3-VL-8B / no-CV-hint prompt / video input / accept 4B | 8B fits on the V100 (~17 GB fp16); the plan allows it as an upgrade. |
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
python -m pytest -q                  # expect 101 passed
python scripts/check_phase2.py       # expect 13/13 clips pass all 17 checks
python scripts/check_phase3.py       # expect 13/13 clips pass all 15 checks
python scripts/check_phase4.py       # expect 13/13 clips pass all 14 checks
python scripts/eval_phase3.py        # Phase 3 scores (see section 3)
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
  * the model's local copy is `~/accrecon/models/Qwen3-VL-4B-Instruct`; run with `--model-path` and `HF_HUB_OFFLINE=1`;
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
