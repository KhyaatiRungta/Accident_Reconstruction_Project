# AI-Powered Accident Reconstruction & Contributing-Factor Analysis — Complete Project Context

> **Who this file is for:** an AI assistant (or a new human team member) who knows *nothing* about this project and must be able to continue the work correctly. It explains **what** is being built, **why** each decision was made, **how** the work is split into phases, and **what has and has not been decided**. Read it fully before writing any code.
>
> **Status at time of writing (2026-11-30):** Planning is complete. **No execution phase has been started.** Three inputs are still pending from the user (see Section 17). Execution begins at Phase 0.
>
> **Execution status (2026-12-06):** Phases 0–7 are done. The living status is [`PROJECT_STATE.md`](PROJECT_STATE.md); the results are in `accident_reconstruction/docs/PHASE_7_REPORT.md`.
> * Latest held-out result (set 3, 17 clips frozen before any run): Phase 3 found 5/14 incidents and Phase 5 verified 4/14 as supported claims; 2/3 no-incident clips raised false incidents.
> * Main open weakness: false alarms on normal traffic. This document is the design and was not rewritten; the decisions taken during execution are added to Section 18.

---

## Table of contents

1. Project summary
2. What the system is and is not
3. Intended users and workflow
4. Design principles (the "why" behind everything)
5. Architecture overview
6. Component-by-component specification and rationale
7. Incident types (vehicle–vehicle, pedestrian, object, single-vehicle)
8. Data: footage type, datasets, licensing
9. Data contracts (schemas) and output layout
10. Repository layout, configuration, reproducibility
11. Execution plan: phases 0–7 with intermediate outputs
12. Mapping from the original 11-phase guide to the execution phases
13. Evaluation plan
14. Risks and mitigations
15. Scope tiers: core / next / stretch
16. Environment constraints and working rules for the executing AI
17. Open items and pending inputs
18. Decision log (what was chosen, what was changed after review, and why)
19. Glossary
20. Reference links (verify before use)

---

## 1. Project summary

**Goal:** Build an *evidence-grounded* research prototype that takes road-incident video plus metadata and produces a structured, auditable incident report. The pipeline should:

1. Prepare the footage and protect privacy (mask faces and licence plates).
2. Detect and track road users (vehicles, pedestrians, cyclists, motorcyclists).
3. Identify the likely incident time window and the candidate participants.
4. Reconstruct the event timeline from visual evidence.
5. Assess possible **contributing factors** only where the evidence supports them.
6. Produce a report that clearly separates **observations**, **interpretations** and **uncertainty**.

**Technology choices (fixed):**
- Footage: **fixed-camera CCTV first**; dashcam is a later generalization test.
- Computer vision: **pretrained YOLO** (detection) + **ByteTrack** (tracking). No training from scratch.
- Visual-language model: **Qwen3-VL-Instruct** family (start with **Qwen3-VL-4B-Instruct**). No LLaVA-vs-Qwen comparison is planned.
- Development: Python, Google Colab (GPU experiments), GitHub, Streamlit (demo UI).

**Nature of the project:** a *research prototype*, not a legal decision system. A human reviewer remains responsible for any consequential interpretation.

---

## 2. What the system is and is not

### 2.1 The system IS expected to
- Take one video + metadata and run a pipeline end-to-end.
- Show anonymized footage, detections, tracks, trajectories, the candidate incident interval and involved participants.
- Generate a timeline of what the footage appears to show, each statement tied to evidence (frames, timestamps, track IDs).
- List *potential contributing factors* with confidence labels, caveats and alternative interpretations.
- Verify claims deterministically and **abstain** when evidence is insufficient.
- Render a PDF/JSON report built *only* from verified data.

### 2.2 The system is NOT expected to
- Determine legal fault or liability.
- Claim exact vehicle speed unless a validated calibration/measurement method exists. Pixel motion is not physical speed.
- Infer driver mental state, distraction, intoxication or intent from video.
- Infer **injury, severity or fatality** of anyone hit (added during review; see Section 7).
- Treat a model-generated explanation as proof.
- Guarantee that every accident can be reconstructed from a single camera angle.

---

## 3. Intended users and workflow

**Users:** investigators, safety analysts, insurance/incident-review teams, or a demonstration audience that needs a structured first-pass analysis.

**Typical workflow:**
1. Upload a video and enter metadata (date/time if known, camera ID, location/road description, optional notes).
2. Run analysis and watch stage-by-stage progress.
3. Review privacy-masked footage and annotated detection/tracking videos.
4. Inspect the candidate incident interval, involved IDs, trajectories and supporting frames.
5. Read the reconstruction timeline and contributing factors with confidence/evidence labels.
6. Open the report; check cited timestamps, limitations and flagged contradictions.

Metadata is context for labelling; **it is never visual proof**.

---

## 4. Design principles (the "why" behind everything)

| Principle | Meaning in practice |
|---|---|
| **Evidence first** | Every generated statement must point to actual frames, timestamps, detections or track observations. |
| **Modular** | Each stage has defined inputs/outputs and can be tested independently. |
| **Start pretrained** | Use existing models for detection, tracking, masking and VLM inference. Train only if a *measured* gap justifies it. |
| **Observation ≠ interpretation** | Computer vision yields measurable facts (boxes, tracks, motion); the VLM interprets curated evidence. |
| **Graceful uncertainty** | Weak evidence → cautious wording or explicit abstention. |
| **Privacy by default** | Mask faces and plates before showing or sharing outputs. No face recognition, no plate OCR. |
| **Reproducible** | Record model versions, prompts, settings, sample IDs and results for every run. |

**Why not ask one big model to do everything?** A single prompt over a video yields fluent narrative but may miss small vehicles, confuse identities, invent exact timing, or conclude without traceable evidence. Dedicated CV stages produce measurable intermediate facts; Qwen then interprets a *curated* set of frames and track information rather than replacing the pipeline.

---

## 5. Architecture overview

A **sequential pipeline**; each stage creates an artifact consumed by the next. Build and validate on **one video end-to-end** before adding batch processing or archive search.

| # | Stage | Purpose | Main output |
|---|---|---|---|
| 1 | Input & metadata | Accept footage + context; validate | `video` + `input_metadata.json` |
| 2 | Preprocessing | Extract frames, timestamps; standardize | `frames/` + `frame_index.csv` |
| 3 | Privacy masking | Locate faces/plates and blur | anonymized frames/video + mask log |
| 4 | Detection | Detect vehicles, people, bikes (and objects in candidate windows) | `detections.json` + annotated video |
| 5 | Tracking | Link detections into stable per-clip IDs | `tracks.csv/json` + tracking video |
| 6 | Incident-candidate analysis | Find likely incident window, type and participants | `collision_analysis.json` |
| 7 | VLM reconstruction (Qwen3-VL) | Describe the event sequence from selected evidence | `reconstruction.json` |
| 8 | Contributing-factor analysis | Potential factors with evidence and caveats | `contributing_factors.json` (a.k.a. `root_cause.json` in the original guide — **pick one name: use `contributing_factors.json`**) |
| 9 | Evidence & reliability checks | Check claim references, sufficiency, consistency | `evidence.json`, `verification.json` |
| 10 | Report generation | Render only verified results | `final_report.json` / `final_report.pdf` |
| 11 | Streamlit UI | Upload, progress, review | interactive demo |
| 12 | Evaluation | Measure each stage + end-to-end reliability | evaluation results |

**Pipeline in one line:** video + metadata → frames/timestamps → (privacy mask) → detection → tracking → trajectories + incident candidates → Qwen reconstruction → evidence-grounded factor analysis → verification gate → report → UI.

**Architecture boundaries:**
- CV produces *observations* (boxes, classes, track IDs, movement measurements).
- Candidate logic *proposes* a window and participants; it is not a final truth decision.
- Qwen *describes* what curated evidence suggests, as structured output.
- Verification checks traceability and appropriate qualification.
- Report generation *formats* verified facts; it must **not** invent new analysis.

---

## 6. Component-by-component specification and rationale

### 6.1 Input and metadata
Video + fields (incident date/time if known, camera ID, location/road description, optional notes). Archive retrieval by camera/time is out of MVP scope.

### 6.2 Preprocessing and frame extraction
- Read FPS, frame count, width, height, duration.
- Store frame number, timestamp and source filename in a CSV/JSON index. Keep the **original frame index ↔ timestamp mapping** so every evidence reference traces back to the source video. Never discard the original clip. Beware variable-frame-rate videos — derive timestamps from container timestamps, not only `frame_index / fps`.
- Record any resize transform; resize consistently while preserving aspect ratio.

> **REVISION after review (important):** The original guide sampled at 2–5 FPS for everything. **That is too low for tracking.** ByteTrack assumes small inter-frame motion and collisions happen in well under half a second. **Run detection and tracking at native FPS (or at least ~10–15 FPS).** Use **sparse keyframes** (and a short native-FPS video window) only for the VLM. Preprocessing therefore outputs two products: (a) full-rate frames/video for CV, (b) a sparse keyframe set for Qwen.

### 6.3 Privacy masking
Detector-and-blur step; **not** identity recognition. No facial recognition, no plate OCR.
- Primary candidate: the combined face/licence-plate detector (YOLO26-based) from the H-Held repository — **confirm repository licence and model terms first**; the repo is small/new so vet it carefully.
- Fallback: OpenCV Zoo **YuNet** for faces + a plate *localization-only* detector (e.g., Intel's pipeline; use localization, not OCR).
- Expand detected regions slightly; apply strong blur/pixelation. Conservative masking beats leaving an identifier visible.
- Evaluate missed masks on manually inspected frames (distant plates, night, occlusion, motion blur, small faces).
- Save masked video/frames and a **mask log** (timestamp, region type, bbox, confidence) without retaining raw identifiers. Keep the original input access-controlled; the app displays masked outputs by default.

> **REVISION after review:** Consider running **detection and tracking on the original (access-controlled) footage** and applying masking only to (a) frames/videos *displayed* and (b) frames *sent to the VLM*. Benefits: masking can't degrade detection, and masking can be re-tuned without re-running CV stages. (If the simpler "mask first" order is chosen, document it.)

### 6.4 Object detection (YOLO)
Pretrained YOLO returns class, confidence and bounding box per detection. Target classes (COCO): car, bus, truck, motorcycle, bicycle, person.
- Detection record: frame index, timestamp, class, confidence, `bbox_xyxy`.
- Output machine-readable JSON/CSV plus annotated frames/video.
- Document false positives, missed small vehicles, occlusion, night/blur, crowds.
- Small pedestrians are hard in CCTV: test higher `imgsz` or **tiled inference (SAHI)**; use **per-class confidence thresholds**.
- **Licence note:** Ultralytics YOLO is AGPL-3.0 — fine for research, but matters if the app/demo is distributed.

### 6.5 Tracking (ByteTrack)
Associates detections across frames and assigns stable, clip-local IDs. **Track all visible road users**, not only presumed participants, because participants are chosen *after* observing interactions. Track IDs are local to a clip and are not real-world identities.
- ID prefixes: `V#` vehicles, `P#` pedestrians, `B#` cyclists/motorcyclists (added in review), `O#` static objects.
- Output: `track_id, frame/timestamp, class, bbox, confidence, center`, optional smoothed trajectory; a tracking video with ID labels, boxes and trails (subdued for non-candidates, highlighted for candidates).
- Ultralytics ships ByteTrack built in; **also evaluate BoT-SORT** (camera-motion compensation, optional ReID).

> **Known weakness (from review):** tracks tend to **break exactly at impact** — boxes merge, occlude and change shape. Plan for it: **tracklet merging** (a track lost near where a new one appears), a documented definition of "acceptable continuity" for the Phase 4 gate, and a UI affordance for a reviewer to correct IDs.

### 6.6 Trajectory and incident-candidate analysis
Trajectory = sequence of approximate positions over time (initially the bbox centre). These are **image-space** measurements, not metres or km/h.

- **Normalize image-space features** to cope with perspective: e.g., express speed in *box-heights per second*; use deceleration ratios rather than raw pixel speed.
- Use a **transparent rule-based score** first (explainable, tunable, works with tiny data), not a trained classifier. Document thresholds. Candidates can be rejected or left uncertain after visual verification.
- Never rely on one signal (e.g., box overlap) alone; overlap is not proof of impact.
- `collision_analysis.json` fields: clip ID, incident type, candidate time interval, typed participants, signals that triggered it, selected frames, score/rank, and **status** (`candidate` / `visually_supported` / `uncertain` / `no_candidate`). Never label a participant as definitively responsible.
- Optionally add a VLM scan of windows as a second signal.

(Per-type signal rules are in Section 7.)

### 6.7 Qwen3-VL for event reconstruction
- Model: pretrained **Qwen3-VL-Instruct**, start with **4B**. If it can't load reliably, use a smaller/quantized variant or a hosted endpoint rather than changing the model decision. A larger Qwen checkpoint (e.g., 8B) is an upgrade, **not** a comparison project. Expect a 4B model to be mediocre at fine-grained collision reasoning.
- Hardware note: 4B fits a 16 GB T4 in fp16 or 4-bit with a *limited* frame count. T4 lacks good bf16/flash-attention support — use fp16 or quantization.
- **Inputs to Qwen:** curated original + annotated frames around the candidate window; timestamps and frame mapping; track IDs with concise trajectory summaries; detection facts *labelled as computer-vision outputs*; a task prompt requiring a factual timeline, observed interactions, uncertainty and evidence references. Also consider Qwen's **native video input** on the short window, plus keyframes, and send **crops** around candidate participants for more detail per object.
- **Track IDs must be visible:** draw ID labels on frames sent to Qwen, otherwise it cannot ground to tracks. Qwen can output bounding boxes — **cross-check the boxes it cites against the tracks** as a cheap grounding check.
- **Output:** structured JSON, not prose: event sequence, time range, track IDs, observable actions, evidence frame IDs, confidence category, uncertainty notes; distinguish direct observation from interpretation; do not infer intent, exact speed or legal fault. Validate JSON, with a limited retry/repair step for malformed output.
- **Two-step flow (added in review):** (1) show the window and have Qwen *classify the incident type* from a fixed list including "no incident" and "unclear"; (2) use a **type-specific prompt template** for the detailed timeline. If Qwen's type disagrees with the rule-based type, flag for manual review.
- Fine-tuning is postponed unless a consistent failure appears and enough labelled examples exist.
- Record exact model repo/version, inference settings, prompt version and hardware.

### 6.8 Contributing-factor analysis
"Root cause" is used cautiously: video shows actions and sequence but rarely hidden causes (distraction, mechanical failure, road condition outside view, exact speed). The module outputs **potential contributing factors** with strength labels (Strong / Moderate / Weak / Insufficient), supporting evidence IDs, alternative interpretations, confidence, caveat and a `requires_manual_review` flag. Define allowed factor categories and *unsupported* categories (driver intent, distraction, exact speed, legal blame, injury). Test on incident **and** non-incident clips so it doesn't invent a cause. Consider retitling the project away from "Root Cause Analysis", which over-promises.

### 6.9 Optional RAG for traffic regulations (extension)
Retrieve official, jurisdiction-specific traffic regulations (document name, section/page, official URL) as *separate* context after the footage description. Output must state it is not a legal determination. Not needed for MVP. (The guide references UAE traffic law/guidance as the optional jurisdiction.)

### 6.10 Evidence verification and reliability gate (the strongest design choice — keep it)
- **Evidence record:** evidence ID, type, timestamp/frame, track IDs, observation, source artifact.
- **Claim record:** claim text, evidence IDs, claim type, status, confidence category, caveat.
- **Deterministic validation:** evidence IDs exist; timestamps are within the video; frame/track references are valid; evidence type suits the claim.
- **Suitability rules:** exact speed needs calibrated measurement; intent/distraction generally can't be concluded from CCTV; proximity alone is not proof of collision; "pedestrian struck" needs contact-level proximity **plus** a post-event state change; never claim injury/severity.
- An optional verifier-LLM may help but is **never** the sole authority.
- **Statuses:** `supported`, `partially_supported` (narrow/qualify wording), `unsupported` (omit), `insufficient_evidence` (explicitly abstain), `requires_manual_review` (conflict, low quality, high-impact uncertainty).
- **Confidence labels:** Strong / Moderate / Weak / Insufficient, based on visibility, number/quality of supporting frames, tracking stability, agreement among evidence types and remaining alternatives — **not** the model's self-reported probability.
- Abstention examples: *"The footage suggests V3 changed direction near the incident. The reason cannot be established from the available video."* / *"Exact speed cannot be estimated because camera calibration and reliable distance measurements are unavailable."*
- Implement schemas with **Pydantic** so validation is automatic.

### 6.11 Consistency gate (demoted to optional)
Generate a few independent structured interpretations; compare *fields* (vehicle IDs, event order, interval, factor labels) with timestamp tolerance, not free text. Consistency is **not** truth; the evidence gate takes precedence; disagreement → flag/reduce confidence, never vote an unsupported claim in. **Review verdict:** costly in compute for little extra benefit once the evidence gate exists → implement only if time allows.

### 6.12 Report generation
A separate stage formatting verified JSON into a readable report (PDF + `final_report.json` as machine-readable source of truth). It must not re-analyze the video or add findings. Sections: clip/metadata, executive summary, event timeline, involved participants, visual evidence, potential factors, confidence/limitations, verification flags, disclaimer. Every material finding carries a timestamp and evidence ID.

### 6.13 Streamlit app
Upload + metadata form (validate type/size); pipeline progress and errors; display masked video, detection/tracking, candidate interval, trajectory plots, timeline, factors, citations, verification flags, PDF download; jump to timestamps/evidence frames; sensible cleanup/storage policy; protect raw video.
- **Do not run the pipeline inside the Streamlit request.** Run it as a **background job** and have the UI poll. If the demo is served from Colab, a tunnel (ngrok/cloudflared) is needed — test early.

---

## 7. Incident types (added in review)

The original guide assumed vehicle–vehicle collisions. The dataset includes pedestrians being hit and vehicles hitting objects, so "collision" is generalized to an **incident** with a **type** and **typed participants**. Stages stay the same; signal rules, schemas, prompts and verification checks become type-aware.

| Type | Participants |
|---|---|
| `vehicle_vehicle` | two moving vehicles |
| `vehicle_vru` | vehicle + pedestrian / cyclist / motorcyclist |
| `vehicle_object` | vehicle + static object (barrier, pole, wall, tree, parked car) |
| `single_vehicle` | skid, rollover or loss of control with no clear second party |
| `no_incident` | near miss / normal traffic — must be an *explicit, possible output* |

### 7.1 Detection implications
- COCO YOLO already has `person`, `bicycle`, `motorcycle`. People are small → higher-res or SAHI, per-class thresholds.
- **Static objects are the hard part:** COCO lacks poles, barriers, walls, trees. Options: (a) an open-vocabulary detector (YOLO-World, YOLOE or Grounding DINO) run **only on the candidate window** with prompts like "barrier, pole, wall, tree, fence"; (b) ask Qwen3-VL to localize the struck object and verify the box against frames; (c) treat parked/stationary vehicles as objects (tracker already finds them as ~zero-motion tracks). Static objects need not be tracked: assign fixed IDs (`O1`) with a box.

### 7.2 Type-specific candidate signals (rule-based, one rule set per type, thresholds in `config.yaml`)
- **vehicle_vehicle:** converging paths; box overlap/unusual closeness; abrupt change in motion/direction/apparent speed; unexpected stop; post-event corroboration (orientation change, debris).
- **vehicle_vru:** vehicle–person boxes overlap or come close; person's box changes shape abruptly (upright → horizontal, aspect-ratio flip); abrupt motion change (sudden stop, displacement, fall); person remains on the road afterwards; vehicle brakes or swerves. **Key false positive:** a person walking behind a vehicle causes occlusion/overlap without impact → require a *post-event state change*.
- **vehicle_object:** sharp deceleration to a stop near a known static object; vehicle orientation/box-shape change; no second moving participant.
- **single_vehicle:** abrupt stop or box-shape change (e.g., rollover) with no second participant; mark `uncertain` unless the VLM confirms.

### 7.3 Schema fragment (typed participants)
```json
{
  "incident_type": "vehicle_vru",
  "interval": [8.2, 9.6],
  "participants": [
    {"id": "V12", "role": "vehicle"},
    {"id": "P3",  "role": "pedestrian"}
  ],
  "objects": [{"id": "O1", "label": "barrier", "bbox_xyxy": [0, 0, 0, 0]}],
  "signals": [],
  "status": "candidate"
}
```
Evidence and claim records keep their structure; `track_ids` simply accepts `V`, `P`, `B` and `O` IDs.

### 7.4 Wording and ethics
Use hedged language ("appears to be struck"). **Never claim injury, severity or fatality.** Pedestrian behaviour (e.g., crossing outside a marked crossing) may be reported as an *observation with caveats*, never as blame or legal framing. Consider content warnings in the UI for distressing footage.

### 7.5 Build order for incident types
1. Finish `vehicle_vehicle` first.
2. Add `vehicle_vru` (small extension: extra classes, signals, a prompt template).
3. Add `vehicle_object` and `single_vehicle` last (hardest: open-set objects, no tracks). Treat as "supported, lightly evaluated" if few clips exist.

### 7.6 Evaluation implication
Report metrics **per incident type**, not only pooled (pooled numbers hide weak rare types). Add pedestrian near-miss clips to the non-incident set. Add an `incident_type` column to the data manifest and **count clips per type before building**.

---

## 8. Data: footage type, datasets, licensing

### 8.1 Why fixed CCTV first
The camera is stationary, so motion is interpretable relative to a stable scene; lane markings and layout stay fixed; multiple road users are visible before/after the event; trajectories are comparable across frames. **Dashcam** is a future generalization test (camera moves, turns, vibrates; relative motion ≠ road motion; needs camera-motion compensation and more robust tracking).

### 8.2 Data requirements
Prefer fixed-camera footage showing approach, interaction and aftermath. Include varied incident types **and non-incident traffic** (to test false alarms), varied lighting/weather/camera height/quality/density. Use legally permitted, licensed data and **record source and licence**. Create a small **hand-labelled evaluation subset** (collision time, participant IDs, event order, observable facts).

### 8.3 Dataset recommendation (researched 2026-11-26; licences NOT verified — verify on each dataset page)
- **Primary — CADP (Car Accident Detection and Prediction), CMU/Tokyo.** 1,416 video segments collected from YouTube, 205 with full spatio-temporal annotations; 230 videos each with ≥1 accident from **fixed traffic-camera views**; annotations support detection, tracking and collision detection; includes classes such as person, car, bus. Caveats: clips are **short** (avg ~366 frames; first accident ≈3.69 s in) → little pre-impact context, so process at native FPS; footage is YouTube-sourced, so licence is unclear → research use only, **do not redistribute clips**, record it in the manifest. Vehicle–object clips may be rare — count first.
- **Supporting — UA-DETRAC.** 100 fixed-camera traffic sequences, >140,000 frames, vehicle boxes with tracking annotations; **no accidents**. Use for non-accident/false-alarm clips and to sanity-check detection/tracking. Check its terms of use.
- **Worth a look:** **TAD** (highway surveillance accidents, four accident types, public on GitHub; labels are detection/classification-level, not per-vehicle tracks — good for extra clips, weaker as ground truth); **TU-DAT** (~280 real + simulated videos from CCTV, news and BeamNG.drive, with trajectory/collision-type metadata — verify accessibility); **TUMTraf-Accid3nD** (roadside camera + LiDAR highway accidents with 3D annotations — overkill for MVP, useful later to validate speed estimation).

### 8.4 Phase 0 data plan
1. Pick 5–10 CADP clips from the annotated subset (varied scenes, lighting, counts).
2. Add ~5 non-accident clips (UA-DETRAC).
3. Start with **one** clip for the first milestone.
4. Hand-label each clip's collision time, participants and event order **in the project's own schema**, even if CADP provides annotations.
5. Keep train/val/test splits **by source video/incident, never by extracted frame** (avoids leakage).
6. Keep research datasets separate from inference outputs; the final app doesn't load a training dataset to analyze a new video.

### 8.5 Super resolution — decision: **OFF by default**
Super resolution does not recover real information; modern models (Real-ESRGAN, diffusion) *invent* plausible detail — a threat to an evidence-first system (a cited "limb" or "plate" might not exist). It also adds compute and can interact badly with masking.
**Instead:** don't downscale; raise `imgsz`; use SAHI tiling; send **crops** of candidate participants to Qwen.
**If** Phase 2 testing shows documented misses of small objects (night/low-res): enable it **only on the detector's input**, never on frames displayed, cited or sent to Qwen as evidence; compare recall/tracking with vs without on labelled clips; log it in the run record. Add a config flag now: `enhancement: none`.

---

## 9. Data contracts (schemas) and output layout

Use one consistent schema across stages; do not change field names independently in different notebooks. Implement as Pydantic models in `src/`.

**Detection record**
```json
{ "frame_id": 42, "timestamp_seconds": 8.4,
  "detections": [ { "class": "car", "confidence": 0.91, "bbox_xyxy": [120, 85, 340, 270] } ] }
```
**Track record**
```json
{ "track_id": "V12", "frame_id": 42, "timestamp_seconds": 8.4, "class": "car",
  "bbox_xyxy": [120, 85, 340, 270], "center_xy": [230, 177.5] }
```
**Evidence record**
```json
{ "evidence_id": "E014", "type": "frame_observation", "timestamp_seconds": 8.4, "frame_id": 42,
  "track_ids": ["V12", "V07"], "observation": "V12 and V07 are close near the junction.",
  "artifact": "anonymized_frame_0042.jpg" }
```
**Verified claim record**
```json
{ "claim_id": "C03", "claim": "V12 appears to change direction near the incident.",
  "evidence_ids": ["E014", "E015"], "confidence": "Moderate", "status": "partially_supported",
  "caveat": "The reason for the maneuver is not visible." }
```

**Output directory (per clip)**
```
outputs/clip_001/
  input_metadata.json
  frame_index.csv
  frames/                 privacy_masked/
  anonymized_video.mp4
  detections.json         detection_video.mp4
  tracks.json  tracks.csv tracking_video.mp4
  trajectories.csv
  collision_analysis.json selected_evidence/
  reconstruction.json
  contributing_factors.json
  evidence.json  verification.json  consistency.json (optional)
  final_report.json  final_report.pdf
```

---

## 10. Repository layout, configuration, reproducibility

```
accident_reconstruction/
  notebooks/   01_preprocessing … 09_evaluation (experimentation only)
  src/         preprocessing.py privacy.py detection.py tracking.py collision_analysis.py
               reconstruction.py contributing_factors.py verification.py report_generation.py pipeline.py
  app/         streamlit_app.py
  prompts/     reconstruction_prompt.txt  factor_analysis_prompt.txt  verification_prompt.txt
  configs/     config.yaml
  data/        README.md           outputs/
  requirements.txt  README.md
```
- **Notebook vs module:** notebooks are for experimentation; once a function works and is tested, move it into `src/`. Streamlit and notebooks call the **same** functions. Move code into `src/` early — notebooks diverge fast and are merge-conflict-prone.
- **Config:** one `config.yaml` — sampling rate, resize, detector confidence (per class), model weights, tracker params, blur strength, per-incident-type thresholds/rule sets, `enhancement` flag, model/prompt version, output dir. **Save a copy of the config for every run.**
- **Run record:** run ID, input video ID, date/time, software versions, model identifiers/revisions, hardware, config + prompt version, stage completion/errors/elapsed time, output paths, evaluation notes.
- **Git hygiene:** don't commit large videos, datasets, weights or private footage; use ignore rules; document how to fetch them. Feature branches, small commits, one shared sample clip with expected outputs for integration tests.

---

## 11. Execution plan: phases 0–7

Each phase ends with **one reviewable intermediate output** (usually a single HTML page or video + short summary). The executing AI **stops at each gate** for the user's OK before continuing. Intermediate outputs only need to be good enough to understand and sanity-check the stage.

Built-in decisions: native-FPS detection/tracking; super resolution OFF (flag only); Phase 3 covers all four incident types (vehicle–vehicle first); consistency gate optional (Phase 5 only if time allows).

### Phase 0 — Setup + data
- **Build:** repo layout; `config.yaml`; Pydantic schemas for all artifacts; data manifest (ID, source, licence, duration, resolution, FPS, scene type, `incident_type`, known label); environment install.
- **Intermediate output:** schema/manifest summary, environment check, preview of the first clip (properties + frame strip).
- **Needs from user:** 1–3 clips.
- **Gate:** the clip opens; metadata and frame preview reproduce.

### Phase 1 — Frames + privacy masking
- **Build:** native-FPS frames for CV; sparse keyframes for VLM; `frame_index.csv`; face/plate masking with fallback; mask log.
- **Intermediate output:** before/after masking grid, contact sheet (confirms the incident is captured), masked video, mask log.
- **Gate:** timestamps match the original video; masking adequate for a demo (investigate misses; test fallback if poor).

### Phase 2 — Detection + tracking
- **Build:** YOLO for vehicles, people, bikes; ByteTrack (evaluate BoT-SORT); trajectories; tracklet merging.
- **Intermediate output:** detection video, tracking video with ID trails, trajectory plot, track-quality notes (ID switches, lifetimes, lost tracks).
- **Needs from user:** point out wrong IDs.
- **Gate:** candidate vehicles can be followed through the incident interval with acceptable continuity (define "acceptable").

### Phase 3 — Incident candidates
- **Build:** type-aware rules (Section 7), normalized features, keyframe selection; open-vocabulary object detection on the candidate window only.
- **Intermediate output:** signal timeline plot, keyframe strip of the candidate window, annotated clip, `collision_analysis.json`.
- **Needs from user:** hand label (collision time, participants, rough event order) for the test clip.
- **Gate:** a useful review window is proposed without relying on one signal; non-incident clips are not flagged.

### Phase 4 — Qwen reconstruction
- **Build:** evidence-package builder (with ID overlays and crops), type-classification step + type-specific prompts, JSON schema + validator + retry/repair, Colab notebook for Qwen3-VL-4B, mock-output smoke test.
- **Intermediate output:** evidence-package preview (exactly what Qwen will see), then `reconstruction.json` and an error sheet (missed event, wrong ID, wrong order, fabricated detail, unsupported certainty).
- **Needs from user:** run the Colab notebook (T4+) and return the JSON.
- **Gate:** useful, mostly grounded event sequence; errors understood **before** any polished reporting.

### Phase 5 — Contributing factors + verification
- **Build:** evidence index; factor analysis with allowed/forbidden categories; deterministic validators; claim-type checks (speed, collision, pedestrian-struck, lane change, stopping, intent, responsibility, injury); statuses and confidence rules; tests; optional consistency gate.
- **Intermediate output:** `evidence.json`, `verification.json`, test table showing invalid/unsupported claims being rejected.
- **Gate:** unsupported statements cannot silently appear as verified findings; factors are phrased as evidence-backed possibilities; system abstains correctly on non-incident clips.

### Phase 6 — Report + Streamlit
- **Build:** report from verified JSON only; PDF + `final_report.json`; Streamlit app with background-job processing.
- **Intermediate output:** sample PDF and app screenshots.
- **Gate:** report contains no new unsupported analysis; claims match verified JSON; evidence references survive formatting; a user can submit one video and inspect the evidence.

### Phase 7 — Evaluation + packaging
- **Build:** metrics across all clips (per incident type), README, clean-setup demo run, limitations/future work.
- **Intermediate output:** metrics table, limitations list, final README, demo video/screenshots.
- **Needs from user:** hand labels for the remaining clips.
- **Gate:** the demo runs from a clean setup on a known sample clip.

---

## 12. Mapping: original 11-phase guide → execution phases

| Original guide phase | Execution phase |
|---|---|
| 0 Setup & data | 0 |
| 1 Preprocessing, 2 Privacy masking | 1 |
| 3 Detection, 4 Tracking | 2 |
| 5 Trajectory & collision candidates | 3 |
| 6 Qwen reconstruction | 4 |
| 7 Contributing factors, 8 Verification & consistency | 5 |
| 9 Report, 10 Streamlit | 6 |
| 11 Evaluation & demo | 7 |

**First milestone (from the guide):** one fixed-camera clip → timestamped frames → anonymized frames/video → YOLO detections → annotated detection output + a short README. Rationale: tracking and collision reasoning depend on reliable frames/detections; if sampling misses the event or detection misses vehicles, downstream GenAI will produce an articulate but wrong explanation.

---

## 13. Evaluation plan

Do **not** evaluate only whether the report "sounds convincing". Score each stage and end-to-end reliability.

| Component | Evaluation |
|---|---|
| Preprocessing | timestamp correctness; event coverage; reproducibility |
| Privacy masking | missed face/plate rate on manually inspected sample; over-mask rate |
| Detection | precision/recall or mAP if labelled; missed vehicles/pedestrians; false detections |
| Tracking | continuity, ID switches, participant-track correctness; IDF1/HOTA if labels/tools allow |
| Incident candidates | window overlaps ground truth; participant shortlist recall; false candidates on non-accident clips; **per incident type** |
| Qwen reconstruction | event-order accuracy, timestamp error, correct IDs, factual errors, unsupported details, valid-JSON rate |
| Factors | evidence-supported factor accuracy; unsupported-factor rate; abstention behaviour |
| Verification | invalid evidence-reference rejection; claim-status correctness; citation completeness |
| Consistency (if built) | field-wise agreement; contradiction-flag rate; agreement must not override evidence |
| Report/UI | human-rated clarity, usefulness, traceability |

**Metrics:** collision-time error; participant recall; evidence-grounding rate; unsupported-claim rate; abstention quality; JSON compliance.
**Practical notes:** with only ~10–20 labelled clips, report numbers **descriptively** and don't claim statistical significance. The "time saved" metric needs a user study — **drop it**. Split by source video/incident, never by frame.

---

## 14. Risks and mitigations

| Risk | Why it matters | Mitigation |
|---|---|---|
| Low-res / occluded footage | objects/plates/vehicles missed | multiple frames; document quality; manual review; abstain |
| Tracker ID switches (esp. at impact) | wrong vehicle described | tracklet merging; inspect tracking video; UI ID correction; cite IDs cautiously |
| Proximity ≠ collision | near-miss mistaken for crash | combine signals; require post-event state change; VLM visual verification; keep `candidate` status |
| Pedestrian occlusion behind a vehicle | false "pedestrian hit" | require post-event state change (fall, aspect-ratio flip, stays on road) |
| VLM hallucination | unseen facts in narrative | evidence links; deterministic validation; abstention; box cross-check |
| Missed privacy mask | identifiers remain | conservative mask; inspect samples; fallback detector |
| Exact speed not measurable | pixel motion ≠ physical speed | no speed claim without calibration |
| Single-camera limits | hidden actions/vehicles | state limitations; manual review |
| Legal overreach | video can't establish liability | separate observations from legal; disclaimer; optional official-source RAG |
| Model/dataset licence limits | affects sharing/demo (YOLO is AGPL-3.0; CADP is YouTube-sourced) | check/document licences in Phase 0 |
| Dataset leakage | inflated results | split by video/incident |
| Compute limits | large model won't fit | start with Qwen3-VL-4B; quantize; keep inference modular |
| Super-resolution hallucination | fabricated evidence | keep OFF for evidence; detector-input only if ever enabled |
| Rare incident types (object/single-vehicle) | too few clips to evaluate | count first; label as lightly evaluated |
| Team load imbalance | GenAI role is heaviest | share review; prefer modules over notebooks |

---

## 15. Scope tiers (revised after review)

- **Core:** Phases 0–6 content — preprocessing, masking, detection, tracking, typed incident candidates, Qwen reconstruction, basic evidence check, simple JSON/HTML report.
- **Next:** factor analysis merged with the Qwen stage, full verification statuses, PDF, Streamlit.
- **Stretch / optional:** consistency gate, RAG for traffic law, dashcam generalization/camera-motion compensation, multi-camera fusion, validated physical speed estimation, fine-tuning detector/VLM, larger Qwen checkpoint, 3D simulation, archive search, production deployment/auth.

Rationale: the whole guide is ambitious for three people. Each stage is individually tutorial-level; the real difficulty is **integration, data, and getting a 4B VLM to be grounded**.

---

## 16. Environment constraints and working rules for the executing AI

### 16.1 Constraints discovered (checked 2026-11-26 in the development workspace)
- **No GPU.** 2 CPU cores, ~7 GB RAM, ~30 GB free disk. Python 3.13, OpenCV 5.x and ffmpeg present; **PyTorch/Ultralytics not installed**.
- Outbound network goes through an allowlisting proxy: PyPI and Hugging Face responded; GitHub returned an HTTP 400 on a bare curl (may be a proxy artifact — if a tool fails, read `~/.ccr/README.md` for per-tool fixes; never disable TLS verification). Arbitrary websites may be refused; if a needed file can't be fetched, ask the user to upload it.
- **Implication:** Phases 0–3 and 5–6 can run in the workspace on short clips (use small YOLO weights; CPU is slow but fine for short clips). **Qwen3-VL-4B cannot run there** (≈8 GB in fp16 > RAM, no GPU): build and smoke-test Phase 4 with mock output, then supply a **Colab notebook** the user runs on a T4+ and returns `reconstruction.json`. Alternative: a hosted Qwen endpoint if the user prefers.

### 16.2 Working rules
1. **Work phase by phase; stop at each gate** and deliver the phase's intermediate output with a short summary. Do not run ahead.
2. Keep observations separate from interpretations. Never let the VLM or report stage add unsupported claims.
3. Never implement face recognition, plate OCR, speed claims without calibration, intent/distraction inference, legal-fault claims or injury/severity claims.
4. Never cite or display super-resolved or otherwise synthetic pixels as evidence.
5. Always preserve original frame-index ↔ timestamp mapping; evidence timestamps refer to the **original** video.
6. Put parameters in `config.yaml`, save per-run config copies, record model/prompt versions and hardware.
7. Use Pydantic schemas; do not rename fields ad hoc.
8. Put reusable code in `src/`; notebooks are for exploration.
9. Keep raw/private footage out of git and out of default displays; show masked outputs by default.
10. Verify licences (dataset, YOLO, H-Held repo, Qwen) and record them.
11. When unsure about a user-specific decision (data, hardware, wording), ask rather than guess; when running unattended, state the interpretation taken.

---

## 17. Open items and pending inputs

| Item | Status |
|---|---|
| 1–3 clips (one vehicle–vehicle, ideally one with a pedestrian, one non-accident) | **Pending from user.** CADP download may not be reachable from the workspace; user upload is faster |
| Colab (T4 or better) available for Phase 4, or hosted Qwen endpoint instead? | **Pending user confirmation** |
| Ground truth for the first clip (collision time, participants, rough event order) | **Pending from user** |
| Deadline, GPU tier, team skill levels, academic vs product context | Asked earlier; **unanswered** — affects scheduling and scope |
| Number of pedestrian / object clips in user's data | **Unknown** — count per incident type in Phase 0 |
| Licence verification for CADP, UA-DETRAC, TAD, H-Held repo, models | **Not yet done** (Phase 0 task) |
| Final project title (consider replacing "Root Cause Analysis") | Open |
| Start of Phase 0 | User was asked whether to begin; scaffolding doesn't need a clip |

---

## 18. Decision log

| Decision | Verdict | Reason |
|---|---|---|
| Fixed CCTV first, dashcam later | Keep | Stationary scene simplifies motion interpretation |
| Pretrained YOLO + ByteTrack | Keep (also evaluate BoT-SORT) | Practical baseline; no training burden |
| Track all road users; shortlist later | Keep | Avoid premature participant choice |
| Rule-based incident candidates | Keep | Explainable, tunable, works on tiny data |
| Qwen3-VL-4B-Instruct, no LLaVA comparison | Keep, with caveats | Fits T4 in fp16/4-bit with few frames; plan 8B upgrade; use native video input + crops |
| Prompt/inference first, no fine-tuning | Keep | Avoid data/training burden |
| Face/plate masking, no OCR | Keep | Privacy without identity recognition |
| Mask-first vs mask-for-display | **Changed (recommended):** detect/track on originals; mask for display and VLM input | Masking can't hurt detection; no CV re-runs when tuning masks |
| Evidence IDs + deterministic verification | Keep (strongest design choice) | Auditable, reduces unsupported claims |
| "Contributing factors", not legal fault | Keep (consider retitling project) | Video rarely proves hidden causes/liability |
| Separate report stage from verified JSON | Keep | Prevents the report writer inventing findings |
| Sampling at 2–5 FPS for everything | **Changed:** native FPS for CV, sparse keyframes for VLM | Low FPS breaks tracking and misses impact |
| Consistency gate | **Demoted to optional** | Compute-heavy, small added value |
| Collision = vehicle–vehicle only | **Changed:** typed incidents incl. pedestrian/VRU, object, single-vehicle | Dataset contains pedestrian and object incidents |
| Object detection for static objects | **Added:** open-vocab detector only on candidate window / Qwen grounding / parked-vehicle rule | COCO lacks poles/barriers/walls |
| Super resolution | **Rejected by default** (config flag only) | Hallucinated detail contradicts evidence-first |
| Primary dataset | **CADP**, plus UA-DETRAC for non-accident clips | Fixed-camera, accident-focused, with tracking/collision annotations |
| Streamlit + long jobs | **Added:** background job + polling | Avoid blocking request; test tunnel early |
| `root_cause.json` vs `contributing_factors.json` | **Use `contributing_factors.json`** | Consistent, avoids overpromising |
| Drop "time saved" metric | Dropped | Requires a user study |
| Execution split | **Phases 0–7**, each with a reviewable output | Convenient to execute and check |
| Qwen3-VL size (execution) | **Changed:** 8B on the university GPU server (2× V100) | States the key contact correctly in 4/6 incident windows vs 1/6 for 4B |
| Detector size (execution, Phase 7) | **Keep yolo11s** | yolo11x detects more objects but finds fewer incidents end to end (dev 12/43 vs 18/43 with the rules of the time) |
| Split two-wheeler / duplicate boxes (Phase 7) | **Added:** box fusion before tracking (`detection.fusion`) | Rider + bike and car/truck duplicates became one road user: 48 → 52 of 70 labelled road users detected |
| Weak-track recovery, occlusion-aware join (Phase 7) | **Built, tested, off** | No gain on the development clips (also when limited to two-wheelers / pedestrians, or with a looser occlusion join); recovery lowered UA-DETRAC IDF1 |
| Phase 3 thresholds (Phase 7) | **Re-tuned** on 53 development clips, leave-one-clip-out (owner chose the moderate option) | Dev 18/43 → 24/43 found, false alarms unchanged; the high-recall option flagged every no-incident clip |

---

## 19. Glossary

| Term | Plain-language meaning |
|---|---|
| Frame | One still image from a video |
| FPS | Frames per second |
| Bounding box | Rectangle around a detected object |
| Confidence score | Model's score for a detection; not a guarantee |
| Object detection | Finding objects and their locations in one image |
| Tracking | Linking detections across frames and assigning IDs |
| Track ID | Temporary label for one object within one clip (`V12`, `P3`, `B2`, `O1`) |
| Tracklet merging | Joining a lost track with a nearby new track that likely continues it |
| Trajectory | Path of a tracked object's positions over time |
| Image-space movement | Motion in pixels, not metres or km/h |
| VRU | Vulnerable road user: pedestrian, cyclist, motorcyclist |
| VLM | Vision-language model (here Qwen3-VL) |
| Open-vocabulary detector | Detector that finds objects from text prompts (YOLO-World, YOLOE, Grounding DINO) |
| SAHI | Tiled/sliced inference to detect small objects |
| Super resolution | Upscaling that synthesizes detail; **disabled for evidence** |
| RAG | Retrieve documents and give their text to a model as context |
| Evidence grounding | Linking a claim to the frames/observations that support it |
| Abstention | Explicitly declining to conclude when evidence is inadequate |
| Consistency gate | Comparing several structured interpretations for agreement |
| Fine-tuning | Additional training of a pretrained model |
| Data leakage | Near-identical data in both train and test splits |

---

## 20. Reference links (verify current model cards, releases and licences before use)

- Qwen3-VL: https://github.com/QwenLM/Qwen3-VL · https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct
- Privacy detector candidate: https://github.com/H-Held/yolo26-license-plate-face-detection
- OpenCV Zoo (YuNet face detection): https://github.com/opencv/opencv_zoo
- Plate detection pipeline (localization only): https://huggingface.co/Intel/license-plate-recognition
- Ultralytics YOLO docs: https://docs.ultralytics.com/
- ByteTrack: https://github.com/ifzhang/ByteTrack
- CADP: https://arxiv.org/abs/1809.05782 · project page https://ankitshah009.github.io/accident_forecasting_traffic_camera
- TAD: https://github.com/yajunbaby/TAD-benchmark · https://arxiv.org/abs/2209.12386
- UA-DETRAC: https://arxiv.org/abs/1511.04136
- TU-DAT: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12158254/
- TUMTraf-Accid3nD: https://arxiv.org/abs/2503.12095

---

### Closing principle

The strongest version of this project is not the one with the most models. It is the one that **reliably turns footage into a transparent sequence of observations, identifies what the video can and cannot support, and presents findings with evidence and uncertainty.** The system should make review faster — not replace human judgement.
