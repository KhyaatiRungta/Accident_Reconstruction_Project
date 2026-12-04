# Phase 4 report: VLM reconstruction (built 2026-12-02; run, audited and upgraded to Qwen3-VL-8B on 2026-12-05)

## What this phase does
Phase 3 finds **candidate windows**: short time spans where an incident may have happened, with the road users involved. Phase 4 shows each window to a **vision-language model (VLM)** and asks two questions. The model is now **Qwen3-VL-8B-Instruct**; it was Qwen3-VL-4B-Instruct until the comparison below. The two questions:
1. **What kind of incident is this?** The model chooses from a fixed list, which includes "no incident" and "unclear".
2. **What happens, step by step?** A short timeline: each event has a time range, the track IDs involved, the images that show it, whether it is an observation or an interpretation, a confidence label and an uncertainty note.

Every answer must be strict JSON, and is checked automatically before anything is kept:
* it may use only IDs and images that exist, and times inside the window;
* it may not claim speed, distance, intent, attention, impairment, fault or injury.

What survives goes into `reconstruction.json`. It is **evidence to be verified** in Phase 5, not a finding.

## How it works
| Step | File | What happens |
|---|---|---|
| 1. Evidence package | `src/accrecon/evidence_package.py` | One package per candidate window, **all ranks** (LAPD's real event is rank 4), built **only from privacy-masked frames**:<br>• up to 12 annotated full frames, with track IDs drawn and each image stamped `IMG n \| frame F \| t=T s`;<br>• up to 4 close-up crops of the participants;<br>• a text context: camera fixed or moving, a **freeze warning**, participants with an image-space trajectory summary, and the Phase 3 signals **labelled as computer-vision outputs that may be wrong**.<br>`phase4/preview.html` shows exactly what the model receives. |
| 2. Prompts | `src/accrecon/vlm_prompts.py` (version **v5**) | Shared rules: only what is visible; cite images by number; use the drawn IDs; hedged language; no forbidden claims; JSON only.<br>Step 1 classifies the type. Step 2 uses a **type-specific** timeline prompt. A repair prompt returns the problems found and the exact required shape. |
| 3. Validation | `src/accrecon/vlm_output.py` | **Errors**, sent back for repair (`json_repair_retries: 2`) and dropped if they remain: invalid JSON or shape; unknown track ID; image not provided; time outside the window; forbidden content; an empty timeline for an incident type.<br>**Warnings**, which make the result `requires_manual_review`: a cited frame outside the event's time; Strong confidence without evidence; causal wording in an "observation"; events out of order; a cited box not matching its track (IoU < 0.3); a named ID not visible in the cited images; a time range covering most of the window; duplicate events. |
| 4. Runner | `src/accrecon/phase4.py`, `scripts/run_phase4.py` | `build` makes the packages; `run` reconstructs (`--backend qwen`, or `mock` for software tests); `bundle` / `import` move packages and results; `revalidate` re-checks saved answers with the current rules (no GPU).<br>Outputs: `reconstruction.json`, `phase4/validation.json`, `phase4/transcripts/rank<N>.json` (every prompt and answer), and `phase4/error_sheet.csv` (auto flags plus empty columns for the human review). |
| 5. Checks | `scripts/check_phase4.py` | 14 consistency checks per clip, described under "Software tests". |

## Where it ran
| Item | Value |
|---|---|
| Machine | The university GPU server, provided by the professor (2 × Tesla V100-PCIE-32GB). The run took the idle card. fp16, because a V100 has no bf16. |
| Environment | Dedicated conda env `accrecon` (Python 3.11, torch 2.14.1+cu126, transformers 5.26.0). It is isolated from the account's other environment and from user-level packages; no sudo. |
| Model (current) | `Qwen/Qwen3-VL-8B-Instruct` at commit `0c351dd`, 17.5 GB in 4 weight files. Every file is verified against the Hub's SHA-256 (download 29 min), and it runs offline. |
| Model (first run) | `Qwen/Qwen3-VL-4B-Instruct` at commit `ebb281e`; its results are archived. |
| Cost | 8B: fits one 32 GB V100 in fp16 (17.5 GB of weights); 12 windows in 14 min (28 calls, about 30 s each). 4B: about 11 GB; about 10 min (33 calls). |
| Privacy and security | Only masked packages and code went to the server. Login uses an SSH key; the password and the server details are stored nowhere in the project. |

## Decisions (and why)
| Decision | Why |
|---|---|
| University GPU server instead of Colab | The laptop has no GPU. The professor provided 32 GB V100s, more than the L4 or T4 requested. |
| Packages from masked frames only | Raw footage must never be shown or sent to a model. |
| Track IDs drawn on the images, and a box cross-check | The model can only be checked if it names the same IDs as the tracker. |
| Two steps (type first, then a type-specific timeline) | This is the plan's design. A type that disagrees with Phase 3 is flagged for review. |
| Prompt fixes were limited to the **output format** | Four versions fixed only how to answer, never what the answer should be. That keeps the run honest. |
| `revalidate` replays saved answers | Rules can improve without paying for, or changing, a model run. |

## Prompt iterations during the run (archived on the server, `~/accrecon/runs/`)
| Version | Problem seen | Fix |
|---|---|---|
| v1 | The model cited **image numbers** where frame numbers were asked for, so nearly every citation was rejected and every type fell back to "unclear". | v2: cite image numbers; the code maps them to frames. |
| v2 | Types worked, but **every timeline was empty**. | v3: incident types must list 3–8 events. |
| v3 | The repair request lacked the JSON shape, so the model answered with plain sentences. | v4: repairs repeat the shape; repair rounds 1 → 2. |
| v4 on 8B | 8B wrote one number per line and a box for every track, hit the 1536-token output limit, and its 000351 #1 answer was cut off (unterminated JSON, 3 times). | v5: compact JSON (the example is shown on one line); at most 3 boxes; repairing a cut-off answer asks for a shorter one; `max_new_tokens` raised to 3072. |

## Upgrade to Qwen3-VL-8B (current results)
The 4B timelines were thin and sometimes wrong, and Phase 5 needs good timelines. So the plan's allowed upgrade was run: the same packages and rules, prompt v5, on the V100.

**8B v5 compared with 4B v4**, judged against the verified labels:

| Window | Truth | 4B (v4) | 8B (v5) |
|---|---|---|---|
| 000198 #1 | V9 / rider P3 contact 1.1–1.6 s; rider down ~2.2 s | type ✔; **missed** the contact and fall; "V11 moving forward" ✘ | type ✔; "boxes touching" **1.43–1.63 s ✔**; "pedestrian lying on the road" **✔** |
| 000264 #1 | 2-up motorcycle falls ~1.0–1.9 s | type ✔; 6 events, 2 duplicates | type ✔; turning → falling/sliding 1.8–2.2 s → lying **✔** (onset ~0.5 s late) |
| 000339 #1 | minibus strikes pedestrian ~1.8 s | type ✔; no timeline | **unclear ✘**; no timeline |
| 000351 #1 | pickup strikes rider ~5.0 s | unclear ✘ | **no_incident ✘** (describes traffic only) |
| 0IPAg #1 | collision ~1.8 s | type ✔; 8 events, 3 duplicates, 4 unseen IDs | type ✔; contact 2.17 s (~0.4 s late, as 4B); one event naming injury **blocked** |
| LAPD #4 | P1 struck by V13 (impact hidden by freeze); P1 down from 5.41 s | type ✔; "P1 moves out of the frame" ✘ | type ✔; "car moves forward and makes contact" (5.34–5.74 s) and "pedestrian lying on the road" **✔** |
| LAPD #1, #3; 000351 #3 | false candidates | no_incident ✔ | no_incident ✔ |
| LAPD #2 | approach, no collision | vehicle_vru ✘ | vehicle_vehicle ✘ (paraphrases the box overlap) |
| 000351 #4 | aftermath: rider down (V58/V76) | "B5 knocked down" ✘ | "V76 lying on the road" ✔; still says B5 falls ✘ |

| Measure | 4B v4 | 8B v5 |
|---|---|---|
| Type correct on the 6 true windows | 5/6 | 4/6 |
| False candidates rejected | 3/3 (+1 overcall) | 3/3 (+1 overcall) |
| True windows where the key event (contact or fall) is stated correctly | 1/6 (000264) | **4/6** (000198, 000264, 0IPAg, LAPD) |
| Duplicate-event warnings | 14 | 4 |
| Whole-window time ranges | 8 | 8 |
| Answers containing forbidden content (blocked) | 0 | 3 (one event, the same in its 2 repair answers) |
| Cut-off (invalid) answers | 0 | 0 (after the v5 fix) |

**Decision: 8B is the Phase 4 model.**
* It describes the incidents themselves (contact, fall, lying) where 4B mostly described traffic. That is what Phase 5 verifies.
* Its type step is weaker on two true windows. Phase 5 does not rely on the VLM type: a "no_incident" against computer-vision evidence becomes `requires_manual_review`, so it is flagged, never dropped.
* The 4B results stay archived for comparison (`outputs/_phase4_archive/`, and on the server in `~/accrecon/runs/`).

**Gate:** a useful, mostly grounded event sequence, with the errors understood. **Met for 4 of 6 true windows** (000198, 000264, 0IPAg, LAPD); not met for 000339 and 000351 #1. All errors are listed above and flagged in the error sheets.

## Results with Qwen3-VL-4B (first run, superseded by 8B)
Reviewed against the frame-by-frame verified labels (`data/labels/LABEL_REVIEW.md`). The review is assistant-drafted; the owner can confirm or correct it in `outputs/<clip>/phase4/error_sheet.csv`.

| Window | Truth | VLM type | Timeline | Errors found |
|---|---|---|---|---|
| 000198 #1 | sedan V9 / motorcyclist P3, contact 1.1–1.6 s, rider down ~2.2 s | **vehicle_vru ✔** | 8 events | **Missed** the contact and the fall. **Wrong:** V11 (the fallen rider and bike) is "moving forward". 7 events span the whole window. 1 duplicate. |
| 000264 #1 | motorcycle with 2 riders falls ~1.0–1.5 s | **single_vehicle ✔** | 6 events | The order is right (riding, then on the ground). The fall onset is ~0.3 s late. **Missed** the second rider. "Strong" everywhere. 2 duplicates. |
| 000339 #1 | minibus strikes pedestrian ~1.77 s | **vehicle_vru ✔** | none | **Missed**: no events even after 2 repairs. |
| 000351 #1 | pickup strikes motorcyclist ~5.0–5.1 s | **unclear ✘** | none | **Missed** incident. |
| 0IPAg #1 | collision ~1.8 s, rollovers 2.0–3.5 s | **vehicle_vehicle ✔** | 8 events | Plausible order (contact → turn → deceleration → overturned). The contact is ~0.4 s late (at the CV signal time). It **paraphrases the CV hints**. 4 IDs are not visible in the cited images; 3 duplicates. |
| LAPD #4 | pedestrian P1 struck by sedan V13; impact hidden by a freeze; P1 down from 5.41 s | **vehicle_vru ✔** | 7 events | "P1 walks across" ✔. **Wrong:** "P1 moves out of the frame" (she was knocked down). Vague "near the road" ×5. ✔ It does not claim the unseen contact. |
| LAPD #1, #3; 000351 #3 | false candidates | **no_incident ✔** | — | Correct rejections. |
| LAPD #2 | approach before the impact | vehicle_vru ✘ | 5 events | Overcall; the events themselves are factual. |
| 000351 #2, #4 | aftermath of the real event | vehicle_vru (plausible) | #4: 6 events | **Wrong ID:** B5, the upright rider, is said to be "knocked down". |

### Summary
* **Type, on the 6 true incident windows:** 5/6 correct.
* **The 3 pure false candidates:** all rejected as "no_incident". One overcall (LAPD #2).
* **Timelines:** produced for 4 of the 6 true windows. All kept events cite valid IDs and images.
* **Forbidden claims:** **0** in all 33 raw answers.
* **Automatic warnings on kept events:**
  * 14 duplicates;
  * 8 whole-window time ranges;
  * 8 IDs not visible in the cited images;
  * 12 cited boxes that don't match their tracks. The box conversion was verified: LAPD's P1 box matches its track. These are the model's weak localization, often placeholder boxes such as `[700, 700, 800, 800]`.
* **Manual review:** every window with timeline events is now marked `requires_manual_review`.

**Gate** ("a useful, mostly grounded event sequence; errors understood before polished reporting"): **partly met.**
* The type step is useful, and it rejects false candidates.
* The timelines are grounded (valid IDs and images, no forbidden claims) but thin and sometimes wrong.
* The errors are understood and listed.

**Consequence for Phase 5:** the model's statements count only as weak evidence, to be verified against the tracks and Phase 3 signals.

## Fixed in the Phase 4 audit (2026-12-05)
| Error | Root cause | Fix |
|---|---|---|
| 7 no-candidate clips said "backend: mock, prompt v1" | Leftovers from the mock smoke test were never replaced. | Clips without a window now record "none (no candidate window)". `revalidate` regenerated them. |
| A mock run could silently overwrite real model results | No guard existed. | `run_phase4` refuses unless `--force`. |
| 000198 and 0IPAg passed as "no review needed" despite wrong or duplicate statements | There were no checks for duplicates, vague times or unseen IDs, and warnings didn't trigger review. | 3 new warnings; any timeline warning ⇒ `requires_manual_review`. |
| No consistency checker for Phase 4 | Phases 2 and 3 had one; Phase 4 didn't. | `scripts/check_phase4.py` (14 checks). |
| Rules could only be re-applied with a new GPU run | — | `ReplayBackend` and `revalidate`. The recorded answers reproduce exactly: same events, types and call counts. |
| transformers 5.x renamed `torch_dtype` | API change in transformers 5.x. | The backend uses `dtype`, pins one GPU, and records the real repo and commit for local model copies. |
| A mask hold spilled a 2-frame "fall" blur onto LAPD's pre-impact frames | The ±2-frame hold also applied to per-frame tracked masks. | Those masks are exempt from the hold (`privacy.NO_HOLD_DETECTORS`); the pedestrian is still masked in every frame. |

## Software tests (not model performance)
* The 24 Phase 4 tests (the full suite is reported in PROJECT_STATE.md) cover:
  * JSON extraction;
  * every error and warning rule, with false-alarm checks on harmless wording;
  * mapping image numbers to frames;
  * the box cross-check;
  * repair with errors fed back and the shape repeated (and "shorter" for a cut-off answer);
  * dropping and flagging unrepaired events;
  * empty timelines;
  * the type-disagreement flag;
  * replay fidelity;
  * the overwrite guard;
  * no-candidate clips;
  * an end-to-end build and mock run.
* **Consistency:** Phase 2 passes 17 checks on 13/13 clips, Phase 3 passes 15 on 13/13, and **Phase 4 passes 14 on 13/13**. The Phase 4 checks cover:
  * the schema;
  * one reconstruction and one transcript per package;
  * package images within the limit;
  * the current prompt version;
  * backend and model commit recorded;
  * every event ID and frame existing in its package;
  * times inside the window;
  * no forbidden content;
  * a consistent review flag;
  * a complete error sheet.

### Fixed during the 8B run (2026-12-05)
| Error | Root cause | Fix |
|---|---|---|
| 000351 #1: 8B answer cut off; invalid JSON even after 2 repairs | Verbose JSON plus a box per track exceeded `max_new_tokens` 1536; repairs repeated it | Prompt v5 (compact JSON, ≤ 3 boxes, "shorter" repair), `max_new_tokens` 3072 |
| 7 no-candidate clips still recorded prompt v4 after the v5 run | `run` on the server skipped clips without packages, leaving old records | `run` now writes the "no candidate window" record; `revalidate` regenerated them locally (replay identical to the GPU run) |

### Still open (future options)
* A prompt **without the CV signal list**: the model often paraphrases the hints ("bounding boxes touching").
* **Native video input** for the short window.
* Box localization is weak for both models (20 box mismatches with 8B): the boxes are only a grounding check.

## How to reproduce
On a GPU machine (≥ 16 GB):
```
python scripts/run_phase4.py run --all --backend qwen [--model-path <local copy>]
```
Locally:
```
python scripts/run_phase4.py import phase4_results.zip
python scripts/run_phase4.py revalidate --all     # optional: current rules, no GPU
python scripts/check_phase4.py
```
