# Evidence-Grounded Accident Reconstruction

A research prototype that turns road-incident CCTV video into a **structured, auditable reconstruction**. It masks faces and licence plates, detects and tracks road users, finds the likely incident window and the road users involved, and asks a vision-language model (Qwen3-VL) for an event timeline. Every model statement must point to frames and track IDs that really exist, and is then verified deterministically against the computer-vision evidence before any contributing factor is named.

Observations, interpretations and uncertainty are kept apart throughout. This is **not** a legal-fault, speed-estimation or injury-assessment system: it never infers intent, fault, exact speed or injury, and a human reviewer stays responsible for any conclusion.

## Pipeline

```mermaid
flowchart LR
    A[CCTV clip] --> B[1. Frames +<br/>privacy masking]
    B --> C[2. Detection +<br/>tracking]
    C --> D[3. Incident<br/>candidates]
    D --> E[4. VLM<br/>reconstruction]
    E --> F[5. Factors +<br/>verification]
    F --> G[6. Report +<br/>UI]
    G --> H[7. Evaluation]
```

| Phase | What it does | Status |
|---|---|---|
| 0 | Config, Pydantic schemas, clip manifest, environment checks | Done |
| 1 | Frame index, face and plate masking (detector ensemble, temporal hold, residual audit) | Done |
| 2 | YOLO detection, ByteTrack / BoT-SORT tracking, trajectories, track-break link suggestions, reviewer-confirmed participant IDs | Done |
| 3 | Rule-based incident candidates from image-space motion, shape and contact signals, with guards against occlusion, frozen footage and camera motion | Done and audited |
| 4 | Evidence packages, two-step Qwen3-VL prompting, JSON validation with grounding checks and repair | Done: Qwen3-VL-8B on a V100 (upgraded from 4B). It states the key contact or fall correctly in 4 of 6 incident windows (see the Phase 4 report). |
| 5 | Evidence index, deterministic claim verification (statuses, confidence from evidence), contributing factors with abstention | Done and audited: every invalid test claim rejected; no-incident clips abstain (see the Phase 5 report). |
| 6 | Final report (`final_report.json` + PDF, built only from the verified JSON) and a Streamlit app (upload, background job, evidence review) | Done and audited: claims copied verbatim; every ID and statement survives into the PDF (see the Phase 6 report). |
| 7 | Evaluation per stage and incident type, held-out clips, pinned setup, clean-setup demo | Done and audited: the demo reproduces the known result from a clean setup (see the Phase 7 report). |

## Results so far (development clips)
Phase 3 was evaluated on 12 hand-checked clips: 7 incidents and 4 normal-traffic clips, plus 1 unlabelled clip.

| Metric | Value |
|---|---|
| Incident detection (clip level) | precision 1.00, recall 0.86, F1 0.92 |
| Incidents found (any rank / as the top candidate) | 6/7 and 5/7 |
| Incident type correct (of incidents found) | 6/6 |
| False alarms on normal-traffic clips | 0/4 |

**Caveat:** the rules were tuned on these same clips, so these are *development* numbers, not a validated result. Known misses and limits are listed in [the Phase 3 report](accident_reconstruction/docs/PHASE_3_REPORT.md).

**Phase 4 (Qwen3-VL-8B):**
* The type is correct on 4 of 6 true incident windows, and all 3 false candidates are rejected.
* The key contact or fall is stated correctly in 4 of 6 incident windows (4B: 1 of 6).
* Content the model may not claim (speed, intent, fault, injury) is blocked by the validator.

**Phase 5 (verification):**
* 6 of 7 incidents get a verified incident claim; the 7th was missed by Phase 3.
* All 4 normal-traffic clips abstain.
* 66 of 66 deliberately invalid claims are rejected.
* Every wrong VLM statement found in review is rejected, downgraded or flagged.

**Phase 7 (evaluation):**
* **Held-out clips** (never used for tuning; labels frozen before any run):
  * 2 dense normal-traffic scenes: no false incident was reported, but Phase 3 raised 2 false windows on one of
    them, which were sent to manual review.
  * 3 CADP incident clips: **Phase 3 found 0 of 3.** On one clip the report names a wrong factor on a later window,
    flagged for review. These three then became development clips for recall work. The contact rule now also pairs
    two two-wheelers; rule changes could not recover the others without fitting them to the clips.
  * 6 **fresh** CADP incident clips, frozen before any run: **Phase 3 found 1 of 6**, which was then verified and
    reported correctly. The five misses abstain, with no wrong statements. In each one, a road user (mostly a fast
    or small motorcycle) is never tracked through the impact.
  * So the development results are a development fit and don't transfer. Detecting and tracking small and fast
    road users is the bottleneck.
* **Detection** against UA-DETRAC's own ground truth: large and medium vehicles 92–100 % found, small distant ones
  41–65 %.
* **Clean-setup demo** (fresh copy, new venv from the lock file, hash-checked weights) on a public-domain clip:
  all expected windows reproduced, report checks 17/17.

All tables: [`PHASE_7_METRICS.md`](accident_reconstruction/docs/PHASE_7_METRICS.md).

**Phase 6 (report + app):**
* Every clip gets `final_report.json` and a PDF that only restate verified claims, verbatim, with evidence IDs and masked frames.
* A local Streamlit app runs new videos as background jobs and shows the evidence behind every statement.

Details are in the [Phase 4](accident_reconstruction/docs/PHASE_4_REPORT.md), [Phase 5](accident_reconstruction/docs/PHASE_5_REPORT.md), [Phase 6](accident_reconstruction/docs/PHASE_6_REPORT.md) and [Phase 7](accident_reconstruction/docs/PHASE_7_REPORT.md) reports.

## Repository layout
```
PROJECT_CONTEXT.md                 full design: goals, decisions, phases, evaluation plan
accident_reconstruction/
  configs/config.yaml              every parameter and threshold (copied into each run)
  src/accrecon/                    the package: schemas, privacy, tracking, candidates, evidence packages, VLM I/O,
                                   verification and contributing factors
  scripts/                         command-line entry points (run_phase1..6, checks, evaluation)
  tests/                           pytest suite (synthetic clip; real-clip regression tests skip without footage)
  notebooks/phase4_qwen_colab.ipynb  Qwen3-VL run on a Colab GPU (alternative to a GPU server)
  app/streamlit_app.py             the demo UI (upload -> background job -> review the evidence)
  data/manifest.csv, data/labels/  clip list and reference labels (no footage)
  docs/                            phase reports and licence register
```

## Quick start
Python 3.12 is used here; 3.10+ should work. Everything except Qwen3-VL runs on a CPU.

```bash
cd accident_reconstruction
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements-lock.txt     # exact versions behind every result
pip install --no-deps -e .
python scripts/fetch_assets.py           # model weights + the public demo clip, SHA-256 checked
python -m pytest -q
python scripts/demo.py --synthetic       # quick end-to-end check (~12 min on a CPU)
python scripts/demo.py                   # known-clip demo (public-domain LAPD clip, content warning; ~1.5 h on a CPU)
```
On Windows, keep the virtual environment in a short folder (or enable long paths): torch installs files with very
deep paths and the install fails in a deep folder. `ACCRECON_WEIGHTS_DIR` puts the weights in any folder.

To run the pipeline, put your own clips in `accident_reconstruction/data/raw/` and register them in `data/manifest.csv` with `scripts/manifest_tool.py`. Then run:

```bash
python scripts/run_phase1.py --all     # frame index + privacy masking
python scripts/run_phase2.py --all     # detection + tracking
python scripts/run_phase3.py --all     # incident candidates
python scripts/check_phase2.py         # consistency checks
python scripts/check_phase3.py
python scripts/check_phase4.py
python scripts/run_phase5.py --all     # evidence, claim verification, contributing factors (CPU)
python scripts/run_phase5.py tests     # claim test table
python scripts/check_phase5.py
python scripts/run_phase6.py --all     # final_report.json + final_report.pdf per clip
python scripts/check_phase6.py
python -m streamlit run app/streamlit_app.py   # the app, on http://127.0.0.1:8501 (local only)
python scripts/eval_phase7.py         # every metric, per stage and incident type -> docs/PHASE_7_METRICS.md
python scripts/run_phase4.py build --all      # evidence packages + preview of what the VLM sees
python scripts/run_phase4.py bundle           # zip for the Colab GPU run
```

Weights go in the folder set by `models.weights_dir` in the config (or `ACCRECON_WEIGHTS_DIR`); `scripts/fetch_assets.py` downloads all of them from their pinned release URLs and checks their SHA-256. `scripts/env_check.py` checks the Python and OpenCV setup. For Phase 4 you need a GPU with at least 16 GB: run `scripts/run_phase4.py run --all --backend qwen` there (optionally `--model-path` for a local copy of the model), or use `notebooks/phase4_qwen_colab.ipynb` on Colab, then import the results:
`python scripts/run_phase4.py import phase4_results.zip`

## Privacy and ethics
- Detection and tracking run on the original frames. Anything shown or sent to the VLM uses **masked** frames, and Phase 4 packages contain masked frames only.
- No face recognition and no licence-plate reading, anywhere.
- The VLM's answers are checked automatically:
  - track IDs and frames must exist;
  - times must fall inside the window;
  - claims about speed in units, distances, intent, distraction, impairment, fault, injury or death are rejected.
- Distressing footage stays out of the repository.

## Data and licences
**No video or derived frames are included.** The clips used during development come from:
- CADP, the Car Accident Detection and Prediction dataset (research use only, no redistribution);
- UA-DETRAC (Wen et al., 2015);
- public-domain LAPD releases on Wikimedia Commons;
- two CC BY-SA 4.0 traffic videos on Wikimedia Commons (Amada44; Chris Light), used as held-out clips (with three CADP clips).

Please obtain them from the original sources under their terms. Model and dataset licences are listed in [`docs/LICENSES.md`](accident_reconstruction/docs/LICENSES.md). The Ultralytics YOLO models are AGPL-3.0, and Qwen3-VL is Apache-2.0.

## Documentation
- [Current project state, next steps and open decisions](PROJECT_STATE.md) (kept up to date)
- [Project context and design](PROJECT_CONTEXT.md)
- Phase reports: [0](accident_reconstruction/docs/PHASE_0_REPORT.md) · [1](accident_reconstruction/docs/PHASE_1_REPORT.md) · [2](accident_reconstruction/docs/PHASE_2_REPORT.md) · [3](accident_reconstruction/docs/PHASE_3_REPORT.md) · [4](accident_reconstruction/docs/PHASE_4_REPORT.md) · [5](accident_reconstruction/docs/PHASE_5_REPORT.md) · [6](accident_reconstruction/docs/PHASE_6_REPORT.md) · [7](accident_reconstruction/docs/PHASE_7_REPORT.md) · [metrics](accident_reconstruction/docs/PHASE_7_METRICS.md)
- [Reference-label review](accident_reconstruction/data/labels/LABEL_REVIEW.md)
- [Detailed command reference](accident_reconstruction/README.md)

## Screenshots
The demo clip in the local app (text pages only; the evidence-frame pages show masked incident footage):

| Review: summary | Review: verification |
|---|---|
| ![summary](accident_reconstruction/docs/img/phase7_01_review_summary.png) | ![verification](accident_reconstruction/docs/img/phase7_03_review_verification.png) |
| **New analysis** | **Jobs** |
| ![upload](accident_reconstruction/docs/img/phase7_05_new_analysis.png) | ![jobs](accident_reconstruction/docs/img/phase7_06_jobs.png) |

## Limitations and future work
* **Little data:** 16 development clips (1–5 per incident type, all used for tuning) and 8 held-out clips.
* **Candidate recall on new footage is the main weakness** (fresh held-out 1/6): the struck road user, usually a
  motorcycle, is often not detected or tracked through the impact. Next: better small-object detection and
  tracking, or a VLM screening fallback.
* Phase 3 fires on dense two-wheeler traffic, and small distant road users are often missed.
* The VLM needs a 16 GB GPU. Without one, every window goes to manual review and no factors are named.
* Verification checks consistency with the evidence, not truth.
* Masking is slow on a CPU.

The full lists are in the [Phase 7 report](accident_reconstruction/docs/PHASE_7_REPORT.md).

## Author
[KhyaatiRungta](https://github.com/KhyaatiRungta)
