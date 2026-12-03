# Phase 0 report: setup and data (2026-11-30)

## What was built
| Item | Where |
|---|---|
| Repository layout (src package, scripts, tests, configs, data, outputs, docs) | `accident_reconstruction/` |
| Single config, validated on load (rejects `cv_fps` < 10 and any super-resolution setting) | `configs/config.yaml`, `src/accrecon/config.py` |
| Pydantic schemas for every artifact: metadata, video properties, frame index, mask log, detections, tracks, typed incident candidates, reconstruction, evidence, claims, contributing factors, manifest row | `src/accrecon/schemas.py` |
| Video probing with container timestamps and a check for variable frame rate | `src/accrecon/video_io.py` |
| Data manifest + CLI (add / count per incident type / show) | `src/accrecon/manifest.py`, `scripts/manifest_tool.py`, `data/manifest.csv` |
| Run record (run ID, package versions, hardware, a config copy per run) | `src/accrecon/run_record.py` |
| Clip preview (properties, metadata, timestamped frame strip, HTML page) | `src/accrecon/preview.py`, `scripts/preview_clip.py` |
| Synthetic test clip with known ground truth (impact at 3.0 s, V1+V2) | `src/accrecon/synthetic.py` |
| Licence register | `docs/LICENSES.md` |

## Environment
* Windows 11, Intel i5-1334U (10 threads), 15.7 GB RAM, **no CUDA GPU** (Intel Iris Xe only).
* Python 3.12 venv at `C:\Users\khyaa\venvs\accrecon` (kept outside OneDrive so it is not synced).
* torch 2.15 (CPU), ultralytics 8.4.223, opencv-python 5.1, pydantic 2.14, bundled ffmpeg via imageio-ffmpeg.
* YOLO11n smoke test: about 0.23 s per frame at imgsz 960 on CPU, so a 366-frame CADP clip takes about 1.5 min for detection.
* Qwen3-VL-4B cannot run locally. Phase 4 needs Colab (T4 or better) or a hosted endpoint.

## Verification
* `pytest`: 18 passed. Covers schema examples from the context file, rejection of bad IDs, boxes, intervals, statuses and extra fields, config guards, probing against known ground truth, monotonic timestamps, manifest round trip, and preview reproducibility (identical output on two runs).
* `scripts/env_check.py`: all checks pass (written to `outputs/env_check.json`).
* Gate run on the synthetic clip: it opens, the properties match (25 fps, 150 frames, 640x360, 6.0 s, no VFR), and the frame strip reproduces byte for byte.

## Not done yet (needs input)
* ~~No real clip yet~~ → resolved: 3 CADP clips added (see the update below). Still missing: a pedestrian clip and a no-incident clip.
* UA-DETRAC and TAD licence terms were not found on the pages that were read.
* No git repository was initialised (no commits without approval).

## Update: real data (CADP download)
* Downloaded from the CADP Drive: the annotations JSON, 44 segment videos (34 MB), 116 frames of clip 000264, and a thumbnail sample of 27 of the 1,416 frame folders. Google started throttling after about 30 folder listings.
* Built 3 real fixed-camera clips. They are listed in `data/README.md` and registered in `data/manifest.csv`, and each has a Phase 0 preview under `outputs/<clip_id>/phase0/`.
* Gate on the real clips: all 3 open, their properties are read correctly, and the frame strips render with timestamps.
* Counts per type (real clips only): vehicle_vehicle 1, single_vehicle 1, unclear 1, vehicle_vru 0, no_incident 0.

## Update 2: clips per incident type
* 12 real clips plus the synthetic one. Real clips per type: vehicle_vehicle 1, vehicle_vru 4, vehicle_object 1, single_vehicle 1, no_incident 4, unclear 1. Full table in `data/README.md`; vetting results in `data/clip_vetting.csv`.
* New code: `accrecon/camera_motion.py`, which checks for a fixed camera using ORB features and a RANSAC similarity fit, with tests. Also `scripts/build_clips.py` (renamed from build_cadp_clips.py, with per-clip fps) and `scripts/vet_clips.py`.
* New sources: Wikimedia Commons (LAPD, public domain) and UA-DETRAC. UA-DETRAC was read from a 4 GB Hugging Face zip with HTTP range requests, so only the needed frames were downloaded.
* Frame-rate caveat: CADP frame folders don't state their fps. 30 fps is assumed unless an on-screen clock lets me estimate it (000351 ≈ 25 fps).
* Tests: 20 passed.
