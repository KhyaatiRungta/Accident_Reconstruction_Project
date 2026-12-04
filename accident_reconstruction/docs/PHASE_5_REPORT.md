# Phase 5 report: contributing factors and verification (built and audited 2026-12-05)

## What this phase does
Phases 3 and 4 produce **statements**:
* Phase 3: "V12 and V13 may collide between 1.87 and 3.14 s";
* Phase 4, from the VLM: "the car appears to make contact with the pedestrian".

Phase 5 decides which statements the evidence actually supports, then names **possible contributing factors**, only where the evidence allows. Its three outputs:
1. **Evidence index** (`evidence.json`): every fact a statement may cite, each with an ID (E001, …). The kinds are:
   * Phase 3 computer-vision signals;
   * track measurements computed here from `tracks.json`;
   * which IDs are drawn in each cited masked frame;
   * video-quality facts (frozen footage, moving camera);
   * the VLM's own statements, kept as *weak* evidence.
2. **Verification** (`verification.json`): every statement becomes a **claim**. Each claim gets:
   * a status (`supported`, `partially_supported`, `unsupported`, `insufficient_evidence` or `requires_manual_review`);
   * a confidence label (Strong, Moderate, Weak or Insufficient);
   * the evidence for it and against it;
   * a caveat, and the list of checks applied.
3. **Contributing factors** (`contributing_factors.json`): behaviours seen **before** the contact, each phrased as a possibility. Each carries evidence IDs, alternative interpretations and the caveat that the cause is not visible. Otherwise the output is an explicit **abstention** with the reason.

`phase5/report.html` shows all three per clip, with hover-to-read evidence IDs. The overview is `outputs/phase5_index.html`.

**Everything is deterministic.** No model is asked to judge, and a VLM statement is never evidence for itself. It runs on the laptop (CPU) in about 10 s for all 13 clips.

## How it works
| Step | File | What happens |
|---|---|---|
| 1. Context | `src/accrecon/verification.py` (`load_context`) | Loads the clip's tracks, kinematics (image space, camera-compensated for moving cameras), all Phase 3 signals, automatic track continuations (mutual-best links only), frozen spans, and the IDs drawn in each package image. |
| 2. Claims | `verification.py` (`verify_clip`) | One claim per Phase 3 candidate (its incident) and one per Phase 4 VLM event. Duplicate VLM events are rejected as "duplicate of Cxx". |
| 3. Claim type | `classify_claim`, `split_clauses` | Keyword rules give each claim a type: speed, intent, driver state, responsibility, injury, pedestrian struck, collision, fall/rollover, lane change, leaves view, stopping, direction change, movement, or other.<br>A compound statement ("B5 moves forward **while** V13 is stationary") is split into clauses, and each clause is checked with the IDs it names. |
| 4. Checks | `verify_claim` | First, references: the track IDs exist and the time lies inside the video. Then one rule per type (next table). Then the frozen-footage and moving-camera downgrades, the unseen-ID check, and the "interpretation" wording cap. |
| 5. Confidence | `confidence_for`, `make_claim` | From the evidence, **never from the model's own label**:<br>• Strong needs ≥ 3 distinct kinds of computer-vision evidence, a fixed camera, no frozen footage, a claim not worded by the VLM, and no review flag;<br>• otherwise Moderate;<br>• partial or review: Weak;<br>• rejected: Insufficient. |
| 6. Factors | `src/accrecon/factors.py` | Only for windows whose incident claim is supported or partially supported, and only from behaviour ≥ 0.2 s **before** the contact (what follows is a consequence). Allowed categories are in the table further below; strength is never Strong. |
| 7. Runner and checks | `phase5.py`, `scripts/run_phase5.py`, `check_phase5.py`, `eval_phase5.py` | Writes the files and the HTML. `run_phase5.py tests` writes the claim test table, `check_phase5.py` holds the gate checks, and `eval_phase5.py` scores against the labels. |

### Claim-type rules
| Claim type | Supported when | Partially supported | Rejected when |
|---|---|---|---|
| speed, intent, driver state, responsibility (fault, right of way, "failed to yield"), injury | never | never | **always** `unsupported`, with an abstention caveat ("Speed cannot be stated: the camera is not calibrated …") |
| collision | contact signal between the claimed road users **and** a change of state of one of them afterwards | only one of the two; or the contact falls in frozen footage | no contact and no change: `insufficient_evidence` |
| pedestrian struck | contact-level proximity of the pedestrian/rider and a vehicle **and** a post-event change of the pedestrian/rider ("knocked down" needs a fall or lying signal, not just a slowdown) | only one of the two, or frozen footage | neither |
| fall / rollover | fall, stays-down or lying signal | box shape changes; or a person/rider box that is wide and does not travel (already lying) | no shape evidence |
| stopping / stationary | abrupt-deceleration signal or a measured stop | — | the track keeps moving: `unsupported` (contradicted) |
| direction change | direction-change signal | measured heading change ≥ 30° | measured straight path: `unsupported` |
| lane change | never (lanes are not detected) | sideways or turning motion | nothing measured |
| leaves view | the track ends at the frame border | — | the track ends mid-frame **and** the road user is re-found lying: `unsupported` |
| movement | measured moving | slight motion; or moving but the same road user also goes down in that range (flagged) | measured stationary: `unsupported` |
| other (descriptive) | never | the named IDs are visible in the cited images (Weak) | otherwise `insufficient_evidence` |

Rule-type claims also take the VLM's type into account:
* VLM says "no_incident" while computer vision supports an incident: `requires_manual_review` (a conflict).
* VLM says another incident type: flagged for review.

### Contributing-factor categories
| Category | Comes from | Alternative interpretations listed |
|---|---|---|
| `pre_event_direction_change` | direction-change signal 0.2–1.5 s before contact (≤ 120°: larger "turns" are box flips) | evasive steering; road layout; tracking artefact |
| `pre_event_deceleration` | abrupt-deceleration signal 0.2–1.5 s before contact | braking in reaction; normal slowing; tracking artefact |
| `converging_paths` | contact signal with closing speed | perspective; a near miss exaggerated by box overlap |
| `vru_crossing_vehicle_path` | pedestrian/rider and vehicle both moving, paths 45–135° apart before contact | the pedestrian may have had priority; the vehicle may have been turning |
| `loss_of_control_without_second_party` | single-vehicle window with turn, shape or stays-down signals | a collision outside the view; a road or mechanical cause (not visible) |
| `fixed_object_in_path` | static object touching the vehicle (open-vocabulary detection) | struck after an earlier collision; perspective |

**Never produced:**
* speed or speeding;
* distraction or attention;
* intent;
* impairment;
* fault or right of way;
* injury or severity;
* mechanical failure;
* road condition outside the view.

Every factor's description also passes the forbidden-content filter.

## Decisions (and why)
| Decision | Why |
|---|---|
| Deterministic rules, no verifier LLM | The plan: an LLM may help but is never the authority. Rules are auditable and testable, and they run on the CPU. |
| VLM statements are weak evidence and never support themselves | Phase 4 showed both models making confident wrong statements (wrong IDs, missed falls). |
| A compound statement takes its **weakest** clause | One false part makes the statement false ("B5 is lying on the road, and V76 is lying …": B5 is not). |
| Confidence from evidence counts, not the model's label | The model labelled nearly everything "Strong". |
| Factors only before the contact, ≥ 0.2 s lead, ≤ 120° turns, at most Moderate | A behaviour at or after the contact is a consequence. 170–180° "turns" in 0.5 s are box flips. One camera and image-space measurements cannot make a cause strong. |
| No factors for a window in conflict (`requires_manual_review`) | Naming causes for an incident that may not exist would over-claim. |
| Consistency gate (several sampled answers) **not built** | The plan demoted it to optional. Greedy decoding gives one answer, and the evidence gate already decides. `verification.consistency_gate.enabled: false`. |
| Only automatic, unambiguous track links are used, never the reviewer's participant lists | Those lists are labels; using them would leak ground truth into the verification. |

## Results (with the Qwen3-VL-8B timelines)
| Clip | Truth | Incident claim (from Phase 3) | VLM statements (verdicts) | Factors |
|---|---|---|---|---|
| 000198 | rider struck | **supported, Strong** | contact ✔ supported; "pedestrian lying on the road" ✔ supported | P3 crosses V9's path (Moderate) |
| 000264 | motorcycle falls | **supported, Moderate** (review: single-vehicle windows are always "uncertain") | turning ✔; falling/sliding: partial (interpretation); lying ✔ | loss of control without a second party (Moderate, review) |
| 000339 | pedestrian struck | **supported, Strong** | none (VLM: unclear) | converging paths (Weak) |
| 000351 | rider struck (#1) | #1 **requires_manual_review** (the VLM says no_incident; the CV evidence says contact): flagged, not dropped | #4: "B5 makes contact / is lying" **insufficient** (wrong ID caught); "V76 lying" partial | #2 converging paths; #4 loss of control (review) |
| 0IPAg | vehicle–vehicle collision | **supported, Strong** | contact, then stationary: partial (interpretations) | V12 slows 0.3 s before contact (Moderate); converging paths (Weak) |
| LAPD | pedestrian struck, impact hidden by a freeze | #4 **partially supported, Weak, review** ("frozen 4.37–5.34 s: the moment of contact is not visible") | "car makes contact": partial (frozen); "lying after the contact": partial | Weak, review (moving camera) |
| 000237 | truck into median | no candidate (Phase 3 miss): **abstains** | — | — |
| 08PPP | unclear (snow skids) | no candidate: abstains | — | — |
| 4 × UA-DETRAC | no incident | no candidate: **abstains** ✔ | — | — |

### Summary
* **Incident claims:** 6 of 7 incident clips get an incident claim that overlaps the labelled event and survives verification. The 7th (000237) was missed by Phase 3. 4 of the 6 are fully supported; LAPD is partial because the impact is hidden; 000351 awaits review because the evidence conflicts.
* **Abstention:** 4/4 no-incident clips and the unclear clip abstain, with no factors.
* **VLM statements** (35 checked):
  * 11 supported, 20 partially supported, 3 insufficient, 1 review;
  * 4 duplicates rejected.
  * Every wrong statement found in the Phase 4 review was rejected, downgraded or flagged.
* **Claim test table** (`outputs/phase5_claim_tests.html`): **66/66** invalid claims are rejected when run against the real evidence of each of the 6 clips with candidates:
  * speed in units, qualitative speed;
  * driver state, intent, fault, right of way, injury;
  * an unknown ID;
  * a time outside the video;
  * a collision between unrelated vehicles;
  * movement of a stationary car.
* **Known false verification:** 2 other rule claims are verified although they are not the labelled event. Both are 000351 windows after the crash (#2 at 12.9–14.5 s, #4). Every computer-vision signal agrees there, so a rule-based verifier cannot refute them. They are listed for review in the report.

The same run on the 4B timelines (archived) gave the same incident and abstention results, but fewer correct incident statements to verify.

**Gate.** All three parts are met; the first two are checked on every clip by `check_phase5.py`:
* **Unsupported statements cannot silently appear as verified findings:** every supported claim cites computer-vision evidence, no forbidden claim is ever verified, and the VLM never supports itself.
* **Factors are phrased as evidence-backed possibilities:** allowed category, evidence, alternatives, caveat, never Strong.
* **The system abstains correctly on non-incident clips:** 4/4.

## Errors found and fixed in the Phase 5 audit
| Error | Root cause | Fix |
|---|---|---|
| "moving forward **on the road**" was checked as a fall | "on the road" in the fall keywords | Fall needs explicit words (falls, lying, knocked down, overturned, …) |
| Every rule claim was downgraded to "partial" | The unseen-ID check fired when no image was cited at all | The check runs only when images are cited |
| P2 (LAPD) reported as an unknown track | Tracks shorter than 5 frames have no kinematics and were missing from the known-ID list | Every ID in `tracks.json` is known |
| "knocked down" verified by a mere slowdown | Any post-event state counted | Fall wording needs a fall or lying signal |
| Confidence too high (Strong from one signal plus one measurement of the same track) | Counted evidence items, not independent kinds | Strong needs ≥ 3 distinct kinds; VLM wording and review claims are capped at Moderate |
| 14 noisy factors on LAPD | 170–180° box flips counted as turns; the fall itself counted as a factor; factors for conflicting windows; repeats | ≤ 120° turns, no self-factors for single-vehicle windows, no factors for review windows, one per behaviour |
| Behaviour **at** the contact named as a pre-event factor | The window ended 0.1 s after the contact | A factor must lead the contact by ≥ 0.2 s |
| 8B compound statements judged as one ("B5 moves **while** V13 is stationary" → unsupported) | One type and all IDs for the whole sentence | Clause splitting; each clause gets its own IDs; the weakest checkable clause decides |
| "P1 is no longer visible" treated as "left the frame" | Over-broad keywords | Only "out of the frame / leaves the view / exits the …" |
| A lying rider whose track starts already down could not be checked | Speed per box height exaggerates jitter for short (lying) boxes | Lying = wide box with net displacement < 0.5 box heights |
| A moving camera's limitation said "single fixed viewpoint" | Fixed wording | "Single camera viewpoint" |

## Software tests (not model performance)
* **49 Phase 5 tests**, on synthetic tracks with no video:
  * the classifier, plus harmless words that must not be flagged;
  * every forbidden claim type, and invalid references;
  * pedestrian-struck with contact only, a state change only, or neither;
  * the frozen-footage downgrade; "knocked down" without a fall;
  * movement contradicted by a stationary track; movement that hides a fall;
  * stopping and stationary claims; lane change never fully supported;
  * leaves-view contradicted by lying; unseen IDs; VLM-only claims at most Weak;
  * confidence rules; evidence IDs resolving;
  * factors: allowed and evidence-backed, reversal artefacts, the lead time, abstention;
  * compound statements; model round-trips.
* **`check_phase5.py`: 16 checks, 13/13 clips pass.** They cover:
  * files and schemas; unique and resolving evidence IDs; evidence times inside the video;
  * one rule claim per candidate and one claim per VLM event;
  * no verified forbidden claim; "supported" needs computer-vision evidence; the VLM never supports itself;
  * VLM wording never Strong; rejected claims have Insufficient confidence; a consistent review flag;
  * factors evidence-backed and only for verified incidents; consistent abstention.
* The full suite is reported in PROJECT_STATE.md.

## Limitations
* Verification checks **consistency with computer-vision evidence**, not truth. When all signals are fooled together (000351 #2), a false claim can be verified. Human review stays responsible.
* The keyword classifier covers the phrasing seen in Qwen3-VL output. Unusual wording falls back to "other" (at most partially supported, Weak).
* No lanes, signals or road markings are detected: lane changes, right of way and priority cannot be assessed (by design).
* Factors are image-space observations on 6 incident clips. They are **not validated causes**.

## How to reproduce
From `accident_reconstruction/` (needs Phase 1–4 outputs; CPU):
```
python scripts/run_phase5.py --all      # evidence.json, verification.json, contributing_factors.json, phase5/report.html
python scripts/run_phase5.py tests      # claim test table: outputs/phase5_claim_tests.html (expect 66/66)
python scripts/check_phase5.py          # expect 13/13 clips pass all 16 checks
python scripts/eval_phase5.py           # scores against data/labels
```
