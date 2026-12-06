# Evidence-Grounded Incident Reconstruction (research prototype)

Takes fixed-camera road-incident video plus metadata and produces a structured, auditable report.
Observations, interpretations and uncertainty are kept separate. This is **not** a legal-fault system.
Full design: `../PROJECT_CONTEXT.md`. Licences: `docs/LICENSES.md`.

## Status
| Phase | Content | State |
|---|---|---|
| 0 | Setup, config, schemas, manifest, environment, clip preview | done |
| 1 | Frames + privacy masking (`docs/PHASE_1_REPORT.md`) | done |
| 2 | Detection + tracking + trajectories (`docs/PHASE_2_REPORT.md`) | done (participant IDs confirmed) |
| 3 | Incident candidates (`docs/PHASE_3_REPORT.md`) | done, audited; label corrections + privacy fixes applied; 2 open decisions (`data/labels/LABEL_REVIEW.md`) |
| 4 | VLM reconstruction (`docs/PHASE_4_REPORT.md`) | done and audited (Qwen3-VL-8B on the university GPU server, prompt v5; 4B results archived) |
| 5 | Contributing factors + verification (`docs/PHASE_5_REPORT.md`) | done and audited |
| 6 | Final report + Streamlit app (`docs/PHASE_6_REPORT.md`) | done and audited |
| 7 | Evaluation + packaging (`docs/PHASE_7_REPORT.md`, `docs/PHASE_7_METRICS.md`) | done: metrics per stage and type, held-out clips (Phase 3: 0/3, then 1/6 on a fresh set after the recall work), clean-setup demo |

## Setup (Windows, CPU)
The virtual environment lives **outside OneDrive** so it is not synced: `C:\Users\khyaa\venvs\accrecon` (Python 3.12).
```powershell
py -3.12 -m venv C:\Users\khyaa\venvs\accrecon
C:\Users\khyaa\venvs\accrecon\Scripts\python.exe -m pip install -r requirements-lock.txt   # exact versions used for every result
C:\Users\khyaa\venvs\accrecon\Scripts\python.exe -m pip install --no-deps -e .
C:\Users\khyaa\venvs\accrecon\Scripts\python.exe scripts\fetch_assets.py              # weights + public demo clip, SHA-256 checked
```
* `requirements.txt` lists the packages without versions (to move to newer ones); `requirements-lock.txt` pins them.
* **Windows path length:** torch 2.15 installs files with very deep paths. Keep the venv in a short folder (as above) or
  enable Windows long paths; a venv in a deep folder fails with `OSError: [Errno 2] No such file or directory`.
* Weights go to `models.weights_dir` (`~/venvs/weights`); set `ACCRECON_WEIGHTS_DIR` to use another folder without
  editing the config. `fetch_assets.py --from <folder>` copies them from a local folder instead of downloading.

### Optional: AI-drafted summary in the reports (OpenRouter)
Every report has a plain-language section built from fixed templates; it needs no key. An additional short summary
can be drafted by an LLM through OpenRouter. It is used only if every sentence passes automatic checks against the
verified statements it cites. To turn it on, copy `.env.example` to `.env` in this folder and put your key after
`OPENROUTER_API_KEY=`. `.env` is git-ignored, so **never** put the key in any other file. Only the verified statements
are sent as text: no video, no frames, no clip name or location. The model is set in `configs/config.yaml`
(`report.plain_language.ai_summary.model`).

### On a Linux GPU server (Phases 1-3, optional)
Masking and detection run about 24x faster on a GPU, with identical results (checked in Phase 7). Use a separate
environment: the packages of `requirements-lock.txt` except torch, torchvision and `opencv-python`, then a torch
build for the GPU (V100: `torch==2.14.1 torchvision` from `https://download.pytorch.org/whl/cu126`; the CUDA 13 builds
don't support Volta GPUs) and `opencv-python-headless==5.1.0.95`. Set `ACCRECON_DEVICE=cuda:0` and
`ACCRECON_WEIGHTS_DIR`. `scripts/exp_detection.py` compares detector settings (see `docs/PHASE_7_REPORT.md`).

## Everyday commands (run from this folder)
```powershell
C:\Users\khyaa\venvs\accrecon\Scripts\python.exe -m pytest -q
C:\Users\khyaa\venvs\accrecon\Scripts\python.exe scripts\env_check.py
C:\Users\khyaa\venvs\accrecon\Scripts\python.exe scripts\run_phase1.py --all      # frame index + privacy masking
C:\Users\khyaa\venvs\accrecon\Scripts\python.exe scripts\audit_masks.py --no-tta  # residual audit -> outputs\phase1_index.html (--clip-id merges)
C:\Users\khyaa\venvs\accrecon\Scripts\python.exe scripts\run_phase2.py --all      # detection + tracking -> outputs\phase2_index.html
C:\Users\khyaa\venvs\accrecon\Scripts\python.exe scripts\check_phase2.py          # 17 consistency checks per clip
C:\Users\khyaa\venvs\accrecon\Scripts\python.exe scripts\run_phase2.py --all --links-only   # recompute ID-chain suggestions (keeps confirmed participant_ids.yaml)
C:\Users\khyaa\venvs\accrecon\Scripts\python.exe scripts\run_phase3.py --all      # incident candidates -> collision_analysis.json
C:\Users\khyaa\venvs\accrecon\Scripts\python.exe scripts\check_phase3.py          # 15 consistency checks per clip
C:\Users\khyaa\venvs\accrecon\Scripts\python.exe scripts\eval_phase3.py           # score vs data\labels -> outputs\phase3_index.html (--with-proposed, --ca-dir)
C:\Users\khyaa\venvs\accrecon\Scripts\python.exe scripts\fix_privacy.py --all     # lying-person + oversized-mask privacy fixes (after Phase 3; the app's pipeline applies them itself)
C:\Users\khyaa\venvs\accrecon\Scripts\python.exe scripts\run_phase4.py build --all              # evidence packages + phase4\preview.html
C:\Users\khyaa\venvs\accrecon\Scripts\python.exe scripts\run_phase4.py run --all --backend mock # smoke test (not a model result)
C:\Users\khyaa\venvs\accrecon\Scripts\python.exe scripts\run_phase4.py bundle                   # outputs\phase4_bundle.zip for Colab
C:\Users\khyaa\venvs\accrecon\Scripts\python.exe scripts\run_phase4.py import phase4_results.zip # bring GPU results back
C:\Users\khyaa\venvs\accrecon\Scripts\python.exe scripts\run_phase4.py revalidate --all       # re-check saved model answers with current rules (no GPU)
C:\Users\khyaa\venvs\accrecon\Scripts\python.exe scripts\check_phase4.py          # 14 consistency checks per clip
C:\Users\khyaa\venvs\accrecon\Scripts\python.exe scripts\run_phase5.py --all    # evidence.json, verification.json, contributing_factors.json, phase5\report.html
C:\Users\khyaa\venvs\accrecon\Scripts\python.exe scripts\run_phase5.py tests    # claim test table (outputs\phase5_claim_tests.html)
C:\Users\khyaa\venvs\accrecon\Scripts\python.exe scripts\check_phase5.py          # 16 gate checks per clip
C:\Users\khyaa\venvs\accrecon\Scripts\python.exe scripts\eval_phase5.py           # scores against the labels
C:\Users\khyaa\venvs\accrecon\Scripts\python.exe scripts\run_phase6.py --all    # final_report.json + final_report.pdf per clip
C:\Users\khyaa\venvs\accrecon\Scripts\python.exe scripts\check_phase6.py          # 17 report checks per clip
C:\Users\khyaa\venvs\accrecon\Scripts\python.exe -m streamlit run app\streamlit_app.py   # the app (http://127.0.0.1:8501)
C:\Users\khyaa\venvs\accrecon\Scripts\python.exe scripts\eval_phase7.py           # all metrics -> outputs\phase7_metrics.json, docs\PHASE_7_METRICS.md
C:\Users\khyaa\venvs\accrecon\Scripts\python.exe scripts\demo.py                   # known-clip demo (LAPD, public domain; ~1.5 h on CPU; content warning)
C:\Users\khyaa\venvs\accrecon\Scripts\python.exe scripts\demo.py --synthetic       # quick plumbing check (~12 min)
C:\Users\khyaa\venvs\accrecon\Scripts\python.exe scripts\build_clips.py            # rebuild evaluation clips from the downloaded sources
C:\Users\khyaa\venvs\accrecon\Scripts\python.exe scripts\make_sample_clip.py
C:\Users\khyaa\venvs\accrecon\Scripts\python.exe scripts\manifest_tool.py add data\raw\clip.mp4 --clip-id clip_001 --source CADP --licence "research only" --incident-type vehicle_vehicle
C:\Users\khyaa\venvs\accrecon\Scripts\python.exe scripts\preview_clip.py data\raw\clip.mp4 --clip-id clip_001
```

## Layout
```
configs/config.yaml        all parameters (copied into each run folder)
src/accrecon/              reusable code: schemas, config, video_io, manifest, preview, run_record, synthetic
scripts/                   command-line entry points
tests/                     pytest suite (uses a generated synthetic clip, no real footage)
data/raw/                  private footage (git-ignored)    data/manifest.csv   data/labels/
outputs/<clip_id>/         per-clip artifacts (git-ignored)
docs/                      licence register, phase reports
```

## Decisions built in
* CV runs at native FPS; sparse keyframes only for the VLM (`cv_fps` below 10 is rejected by the config validator).
* Super resolution is off (`enhancement: none`).
* Detection and tracking run on originals; masking is applied to anything displayed or sent to the VLM.
* Output file is `contributing_factors.json` (not `root_cause.json`).
* The `src/` code is a package (`src/accrecon/`) rather than loose files, so notebooks, scripts and Streamlit import the same functions.
