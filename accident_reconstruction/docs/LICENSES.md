# Licence register (checked 2026-11-30 from project pages, updated 2026-12-05; LICENSE files not read line by line)

Download URLs and SHA-256 of every weight file and of the public demo clip are pinned in `scripts/fetch_assets.py`.

| Item | Licence / terms (as stated) | Download | Impact on this project |
|---|---|---|---|
| Ultralytics YOLO | AGPL-3.0 (Enterprise licence for closed use) | pip; weights auto-download | Fine for research. If the app/demo is distributed, AGPL share-alike applies. |
| H-Held YOLO26 face/plate detector | AGPL-3.0 (weights derived from YOLO26/Ultralytics) | GitHub release `yolo26m_face_lp.pt` (v3.0.0) | Usable for research, same AGPL caveat. Small/new repo — vet output quality in Phase 1. |
| YOLO-World v2 `yolov8s-worldv2.pt` (Phase 3 open-vocabulary objects) | AGPL-3.0 (Ultralytics) | Ultralytics GitHub release (2026-12-02) | Same AGPL caveat as the other Ultralytics weights. |
| CLIP text encoder for YOLO-World (`ultralytics/CLIP` fork of OpenAI CLIP) | MIT | pip from GitHub; ViT-B/32 cached in `venvs/weights/weights/clip` | No restriction. |
| Qwen3-VL-4B-Instruct | Apache-2.0 | Hugging Face, not gated | No restriction for research. |
| Qwen3-VL-8B-Instruct (Phase 4 model since 2026-12-05) | Apache-2.0 (model card, commit 0c351dd) | Hugging Face, not gated | No restriction for research. |
| Streamlit (Phase 6 UI) | Apache-2.0 (package metadata) | pip | No restriction. |
| ReportLab (Phase 6 PDF) | BSD (package metadata) | pip | No restriction. |
| pypdf (Phase 6 PDF check) | BSD-3-Clause (package metadata) | pip | No restriction. |
| OpenCV Zoo YuNet (face fallback) | MIT | GitHub ONNX files | No restriction. |
| Intel license-plate-recognition | MIT (bundled YOLOv8 + PaddleOCR parts: licence not stated) | HF export script | Use plate **localization only**, never OCR. Bundled parts need checking before use. |
| CADP dataset | Non-commercial, research only; other use needs authors' permission. Videos are YouTube-sourced. | Google Drive (frames), annotations JSON, docs | Research use only. **Do not redistribute clips.** |
| UA-DETRAC | Not stated on the lab page that was read | No link found on that page | Unverified. Find terms before use. |
| TAD benchmark | Not stated (no LICENSE file) | Hosted in a separate GitHub repo (UnicomBenchmark/TADBench) | Unverified. Treat as research only. |
| LAPD clips on Wikimedia Commons | Public domain (as stated on each Commons file page) | Commons API | Usable for research and demos. Distressing content: show a content warning. |
| UA-DETRAC (HF mirror abhineet123/ua_detrac) | Mirror states CC BY 4.0; original site terms not found | HF zip, read with range requests | Research use; cite Wen et al. 2015. Its box annotations are used as detection/tracking ground truth in Phase 7. |
| Wikimedia Commons traffic videos (Phase 7 held-out clips): "A intersection with traffic in Chiang Mai, Thailand" (Amada44), "Adare Roundabout 2016-09-03 08 795" (Chris Light) | CC BY-SA 4.0 (as stated on each Commons file page) | Commons API | Research use with attribution; derived outputs stay local like all outputs. Any shared derivative must credit the author and keep CC BY-SA. |

Rule: each clip's licence goes in `data/manifest.csv`; set `licence_verified=true` only after the terms have been read.
