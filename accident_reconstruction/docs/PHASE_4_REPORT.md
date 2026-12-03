# Phase 4 report: VLM reconstruction (2026-12-02), BUILT; awaiting the Colab run

Qwen3-VL-4B needs a GPU, and this laptop has none (15.7 GB RAM, Iris Xe). As the plan foresaw, Phase 4 was **built and smoke-tested locally with a mock model**. The real run happens in a Colab notebook. **No model result exists yet.** Everything below about the "mock" checks the software, not Qwen's quality.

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

## Not done yet: needs the real model (from the user)
1. Run `notebooks/phase4_qwen_colab.ipynb` on a Colab **T4 GPU** with `outputs/phase4_bundle.zip`, then download `phase4_results.zip`.
2. Import it locally: `python scripts/run_phase4.py import phase4_results.zip`.
3. **Error review (the gate):** fill `outputs/<clip>/phase4/error_sheet.csv` for each window. The gate is "a useful, mostly grounded event sequence; errors understood before any polished reporting".

**Limits known in advance:**
* A 4B model is expected to be mediocre at fine-grained collision reasoning (the plan says so).
* 000237 never reaches the VLM (no candidate).
* LAPD's impact itself is not in the footage.
* Native video input is not used; the plan says to consider it. Keyframes and crops are used instead.
