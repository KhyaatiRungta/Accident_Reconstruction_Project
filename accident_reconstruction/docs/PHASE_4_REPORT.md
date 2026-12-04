# Phase 4 report: VLM reconstruction (built 2026-12-02, run 2026-12-05 on the university GPU server)

Qwen3-VL-4B needs a GPU, and this laptop has none (15.7 GB RAM, Iris Xe). Phase 4 was **built and smoke-tested locally with a mock model**, then **run for real on the university GPU server** (see "Real run" below). The sections about the "mock" check the software; the real-run section reports Qwen's quality.

## What was built
| Piece | File | What it does |
|---|---|---|
| Evidence package | `src/accrecon/evidence_package.py` | One package per Phase 3 candidate, **all ranks** (LAPD's real event is rank 4), from **masked frames only**:<br>• up to 12 annotated full frames, signal frames first. Every track ID is drawn and readable, participants are highlighted, and each image is stamped `IMG n \| frame F \| t=T s`. Frames are resized to 896 px on the long side;<br>• up to 4 participant crops at the key signal moments;<br>• text context: camera fixed or moving; **freeze warnings**; participants with CV role, class and an image-space trajectory summary (box heights/s, explicitly *not* a real speed); Phase 3 signals **labelled as CV outputs that may be wrong**;<br>• the track boxes in each image, kept for the box cross-check. |
| Preview | `outputs/<clip>/phase4/preview.html` | **Exactly what the VLM sees:** every image plus the verbatim prompts. |
| Prompts `v1` | `src/accrecon/vlm_prompts.py` | **Shared rules:** visible content only; cite frame numbers and drawn track IDs; no speed in units, distances, intent, attention, impairment, fault, injury or death; hedged language; each statement marked observation or interpretation; JSON only.<br>**Step 1:** classify from a fixed list, including `no_incident` and `unclear`, deciding *from the images, not the CV proposal*.<br>**Step 2:** a **type-specific** timeline prompt (3–8 events, plus 1–3 bounding boxes for grounding). |
| Validation | `src/accrecon/vlm_output.py` | Robust JSON extraction (fences, surrounding prose).<br>**Errors** (sent back for repair; dropped if they remain): wrong shape; unknown track ID; frame not provided; time outside the window; forbidden content.<br>**Warnings:** a cited frame outside the event's time; Strong confidence without evidence; causal wording in an "observation"; events out of order; a **cited box not matching the track box** (IoU < 0.3). |
| Runner | `src/accrecon/phase4.py`, `scripts/run_phase4.py` | Two-step prompting with `json_repair_retries` repair rounds; the errors are fed back verbatim.<br>Events that stay ungrounded are **dropped**, and the reconstruction is marked `requires_manual_review`. So are type disagreements with Phase 3, "uncertain" candidates, and failed parses.<br>**Outputs:** `reconstruction.json` (`ReconstructionSet`, schema 0.2.0), `phase4/validation.json`, `phase4/transcripts/rank<N>.json` (every prompt and answer), and `phase4/error_sheet.csv`: auto flags plus empty columns for the human review (missed event, wrong ID, wrong order, fabricated detail, unsupported certainty).<br>Overview: `outputs/phase4_index.html`. The run step needs **only the packages** and imports no detection libraries. |
| Backends | `src/accrecon/vlm_backends.py` | **`QwenBackend`:** transformers ≥ 4.57, fp16 (T4: no bf16), optional 4-bit, greedy decoding; records the model commit hash.<br>**`MockBackend`:** package-grounded answers, plus the `malformed_once` and `ungrounded` modes that exercise the repair and validators. |
| Colab | `notebooks/phase4_qwen_colab.ipynb`, `run_phase4.py bundle` / `import` | Upload `outputs/phase4_bundle.zip` (10.8 MB: code, config, packages; masked frames only; **no raw video, tracks or mask logs**). The notebook runs Qwen, records the environment (GPU, torch, transformers versions) and returns `phase4_results.zip`. `import` restores only `outputs/*/reconstruction.json`, `outputs/*/phase4/**` and the env file. |

**Packages:** 12 candidate windows over 7 clips:
* 000198: 1; 000264: 1; 000339: 1; 0IPAg: 1; 000351: 4; LAPD: 4;
* 000237, 08PPP and the 4 no-incident clips have no candidate, so nothing is sent to the VLM (the plan's optional window scan is not built).

## Fixed on the way
**Mask hold spilling onto evidence.** Phase 1 holds each mask for ±2 frames. Applied to the new per-frame "lying person" masks, the hold spread the 2-frame fall box back onto LAPD frames 159–160: the last frames before the impact, which Qwen needs most.
* Fix: per-frame tracked masks (`lying_person_follow`) are exempt from the hold (`privacy.NO_HOLD_DETECTORS`).
* Result: LAPD was re-rendered. Frames 158–160 show the pedestrian at the car's front with her face blurred. All 23 post-impact detections of her are still head-covered.

## Software tests (not model performance)
* **95 passed:** 78 earlier tests plus 17 Phase 4 tests. They cover:
  * JSON extraction;
  * every error and warning rule, including false-alarm checks on harmless wording;
  * the box cross-check;
  * repairing an ungrounded answer, with the errors fed back;
  * dropping and flagging an unrepaired event;
  * the type-disagreement flag and the type-specific step 2;
  * image-before-text message order;
  * an end-to-end build and mock run on the synthetic clip.
* **Mock smoke test on all 12 real packages,** in all three modes: malformed answers repaired, ungrounded answers (fake ID, "80 km/h") caught and repaired. All 13 `reconstruction.json` files are schema-valid.
* **Colab round trip simulated from the bundle alone:**
  * the bundle's own code ran with no repo access;
  * the results zip imported, and planted path-traversal and code-overwrite entries were ignored.
* Phase 2 and Phase 3 still pass all checks on 13/13 clips; Phase 3 scores are unchanged.

## Real run on the university GPU server (2026-12-05)
The run used the university GPU server the professor provided, instead of Colab.

### Setup
| Item | Value |
|---|---|
| GPU | NVIDIA Tesla V100-PCIE-32GB, one card. The server has two; the run took the idle one. fp16, because a V100 has no bf16. |
| Environment | dedicated conda env `accrecon` (Python 3.11, torch 2.14.1+cu126, transformers 5.26.0), isolated from the account's other environment and from user-level packages (`PYTHONNOUSERSITE=1`), no sudo |
| Model | `Qwen/Qwen3-VL-4B-Instruct` at commit `ebb281e`. Downloaded into a project folder; both weight files verified against the Hub's SHA-256. Runs offline. |
| Cost | Loads in 19 s; 8.9 GB of GPU memory, peaking at about 11 GB; about 16 s per call. All 12 windows took about 10 min (33 model calls). |
| Data sent | Phase 4 packages only: masked frames, text and code. No raw video, tracks or mask logs. |
| Access | Key-based SSH; the password is stored nowhere. The server's login wrapper needs a terminal, so files went over the SSH terminal as checksummed base64. |

### Prompt iterations
These fixed the **output format**, not the content. Each version and run is archived on the server (`~/accrecon/runs/`).

| Version | Problem seen in the run | Fix |
|---|---|---|
| v1 | Qwen cited **image numbers** (`IMG 3`, or `3`) where frame numbers were asked for, so nearly every citation failed validation; every type fell back to "unclear". | v2: cite image numbers; the code maps them to frames. |
| v2 | Classification worked, but **every timeline was empty** (`"events": []`), which v2 allowed. | v3: incident types must list 3–8 events; an empty list triggers a repair. |
| v3 | The repair request did not repeat the JSON shape, so Qwen answered with plain sentences. | v4: repair prompts repeat the exact shape; `json_repair_retries` 1 → 2. |
| **v4** | **Final run (below).** | |

### Results, prompt v4: model performance, not software tests
Reviewed against the frame-by-frame verified labels (`data/labels/LABEL_REVIEW.md`). This is an **assistant-drafted review**; the owner should confirm it in `outputs/<clip>/phase4/error_sheet.csv`.

| Window | Truth | VLM type | Timeline | Errors found |
|---|---|---|---|---|
| 000198 #1 | sedan V9 / motorcyclist P3, contact 1.1–1.6 s, rider down ~2.2 s | **vehicle_vru ✔** | 8 events | **Missed** the contact and the fall. **Wrong:** V11 (the fallen rider and bike) is described as "moving forward". Time ranges cover the whole window (no order information). Duplicate events. |
| 000264 #1 | motorcycle with 2 riders falls ~1.0–1.5 s | **single_vehicle ✔** | 6 events | The order is right (riding, then on the ground). The fall onset is ~0.3 s late. **Missed** the second rider. **Unsupported certainty:** "Strong" on every event. |
| 000339 #1 | minibus strikes pedestrian ~1.77 s | **vehicle_vru ✔** | **none** | **Missed:** no events even after 2 repairs. Flagged for manual review. |
| 000351 #1 | pickup strikes motorcyclist ~5.0–5.1 s | **unclear ✘** | none | **Missed** incident. |
| 0IPAg #1 | two-vehicle collision ~1.8 s, rollovers 2.0–3.5 s | **vehicle_vehicle ✔** (Strong) | 8 events | The sequence (contact, direction change, deceleration, overturned) is plausible. Contact is placed at 2.17 s, about **0.4 s late**, which matches the CV signal time. Several events **paraphrase the CV hints** rather than describe the scene. |
| LAPD #4 | pedestrian P1 struck by sedan V13; impact hidden by a freeze; P1 down from 5.41 s | **vehicle_vru ✔** | 7 events | "P1 walks across" ✔. **Wrong:** "P1 moves out of the frame" (she was knocked down). The P2 events ("near the road" ×5) are vague and **miss** that she is lying on the road. ✔ It does **not** claim the contact it couldn't see. |
| LAPD #1, #3 | camera-motion false candidates | **no_incident ✔** | — | Correct rejections. |
| 000351 #3 | false candidate (1.3–2.3 s) | **no_incident ✔** | — | Correct rejection. |
| LAPD #2 | approach before the impact (no contact in the window) | vehicle_vru ✘ | 5 events | Overcall. The events (V13 moving, P1 crossing) are factual. |
| 000351 #2, #4 | aftermath of the real 000351 event | vehicle_vru (plausible) | #2: none; #4: 6 events | #4: **wrong ID**. It says B5 (the red-shirt rider, who stays upright) was "knocked down"; the fallen rider is B4/V58/V76. |

**Summary (12 windows, 6 of them true incidents):**
* **Type classification, true windows:** 5/6 correct (000351 → "unclear").
* **False candidates:** 3 of 3 pure false candidates rejected as no_incident (LAPD #1, #3; 000351 #3). One overcall (LAPD #2).
* **Timelines:** produced for 4 of the 6 true windows (none for 000339 or 000351). Every kept event cites valid track IDs and images (validator).
* **Recurring timeline errors:** missed key moments (contact, fall), whole-window time ranges, repetition, two wrong-ID statements, CV-hint paraphrasing, and over-use of "Strong".
* **Forbidden content** (speed, distance, intent, attention, impairment, fault, injury): **0** in all 33 raw answers.
* **Box cross-check:** 12 of the boxes Qwen cited don't match their tracks (IoU < 0.3). The conversion was checked: LAPD's P1 box matches its track. So these are the model's weak localization, often placeholder boxes like `[700, 700, 800, 800]`.

**Gate** ("a useful, mostly grounded event sequence; errors understood before polished reporting"): **partly met.**
* Step 1 (type) is useful, and it rejects false candidates.
* Step 2 timelines are grounded (valid IDs and images, no forbidden content) but thin: they miss the decisive moments and contain some wrong statements.
* The errors are understood and listed above.

**Consequence for Phase 5:** VLM statements may only count as weak, unverified evidence, and must be checked against the tracks and signals.

**Options before or with Phase 5 (the owner's decision):**
1. **Qwen3-VL-8B-Instruct.** The plan allows it as an upgrade, not a comparison. It fits easily on the V100 (about 17 GB in fp16).
2. A prompt variant **without the CV signal list**, to test whether the paraphrasing hides weaker visual reading.
3. **Native video input** for the short window.
4. Accept 4B as is and rely on Phase 5 verification.

## Original plan for the real run (Colab), superseded by the GPU server
1. Run `notebooks/phase4_qwen_colab.ipynb` on a Colab **T4 GPU** with `outputs/phase4_bundle.zip`, then download `phase4_results.zip`.
2. Import it locally: `python scripts/run_phase4.py import phase4_results.zip`.
3. **Error review (the gate):** fill `outputs/<clip>/phase4/error_sheet.csv` for each window. The gate is "a useful, mostly grounded event sequence; errors understood before any polished reporting".

**Limits known in advance:**
* A 4B model is expected to be mediocre at fine-grained collision reasoning (the plan says so).
* 000237 never reaches the VLM (no candidate).
* LAPD's impact itself is not in the footage.
* Native video input is not used; the plan says to consider it. Keyframes and crops are used instead.
