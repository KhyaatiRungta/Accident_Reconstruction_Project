# Phase 6 report: final report and Streamlit app (built and audited 2026-12-05)

## What this phase does
Phase 6 turns the verified results of Phase 5 into something a person can read, check and share, and wraps the whole pipeline in a small app:
1. **Final report.**
   * `final_report.json` is the machine-readable source of truth. It is built **only** from:
     * `verification.json`, `contributing_factors.json` and `evidence.json`;
     * the candidate windows (`collision_analysis.json`);
     * the clip's metadata.
   * `final_report.pdf` is then rendered **only** from `final_report.json`. The report never looks at the video and never words a finding itself.
2. **Streamlit app.** You can:
   * upload a video with its metadata;
   * follow the analysis while it runs as a **background job**;
   * review any clip: the masked video with "jump to evidence time", candidate windows, the verified timeline with its evidence frames, contributing factors, the evidence index, verification flags, and the PDF and JSON downloads.

## How it works
| Step | File | What happens |
|---|---|---|
| 1. Report data | `src/accrecon/report_generation.py` (`build_final_report`) | Builds the report data (see "What the report contains" below). |
| 2. PDF | `render_pdf` (ReportLab) | Builds the PDF from `final_report.json` (see "What the report contains" below). |
| 3. Background job | `src/accrecon/pipeline.py` | Runs uploaded videos through the pipeline (see "How an uploaded video is processed" below). |
| 4. App | `app/streamlit_app.py` | Three pages (see "The app" below). |
| 5. Checks | `scripts/check_phase6.py`, `scripts/run_phase6.py` | 17 gate checks per clip (see "Software tests"); `run_phase6.py --all` writes all reports and `outputs/phase6_index.html`. |

### What the report contains
**Claims are copied verbatim:** text, status, confidence, evidence IDs, caveat and review flag.
* **Reported:** supported, partially supported, and needs-review claims.
* **Listed as explicit abstentions** ("not established"): claims with insufficient evidence.
* **Omitted:** unsupported claims and duplicates; only their IDs are listed.

**Factors** are copied from `contributing_factors.json`.

**Images** are the masked evidence frames that verified claims cite: at most 4 per window, spread over time.

**Executive summary:** built from fixed sentence templates. Each line quotes verified claims by ID.

**Traceability:** the SHA-256 of every input file is recorded, so a stale report can be detected.

**PDF sections:**
* clip and metadata (metadata is labelled "not evidence");
* executive summary;
* per window: participants, incident claim, event timeline, "not established", masked evidence frames, and potential contributing factors with alternative interpretations and the caveat;
* limitations;
* verification flags;
* omitted statement IDs;
* evidence index (every cited ID, with its observation);
* disclaimer;
* sources.

Every page carries a footer: "research prototype, not a legal finding".

### How an uploaded video is processed
**Upload:** `create_job` checks the file type and size (≤ 200 MB, Streamlit's limit) and that it opens as a video. The video is stored in `data/raw/uploads/`: access-controlled, never shown, never committed. The job then starts in a separate process, so it outlives the browser session. The UI only reads `outputs/_jobs/<id>/status.json` (written atomically) and `log.txt`.

**Stages:**
* **Phase 0:** metadata and properties.
* **Phase 1:** masking.
* **Phase 2:** tracking.
* **Phase 3:** candidates.
* **Phase 4:** evidence packages are always built.
  * With a CUDA GPU, the VLM runs.
  * Without one, the job records "VLM step not run: no CUDA GPU" and the report uses computer-vision evidence only. The step is recorded, **never faked with the mock**.
* **Phase 5:** verification.
* **Phase 6:** report.

### The app
**New analysis:** an upload form for the video and metadata (date/time, camera, location, notes), plus a moving-camera tick box.

**Jobs:** a progress bar per stage, timings, notes and the last lines of the log. The page refreshes every 3 s while a job runs.

**Review a clip:** seven tabs:
* **Summary.**
* **Video:** a content warning comes first, and footage shows only after you opt in. You can view the privacy-masked video or the tracking overlay, and jump to any evidence time.
* **Timeline:** pick a claim to see its masked frames and evidence.
* **Factors.**
* **Evidence:** filtered by type.
* **Verification:** every claim with its verdict, and whether it is in the report.
* **Report:** PDF and JSON downloads, plus the source hashes.

The app is bound to **127.0.0.1** (`.streamlit/config.toml`).

## Decisions (and why)
| Decision | Why |
|---|---|
| JSON first, PDF rendered only from the JSON | The plan: `final_report.json` is the source of truth, and the formatter must not invent analysis. The checker can compare the two. |
| Claims copied verbatim, and the summary built from templates that quote claims by ID | A report writer that paraphrases can strengthen a claim ("appears to touch" → "hits"). Verbatim copies make that impossible, and the checker proves it. |
| Insufficient evidence is shown as "not established"; unsupported is omitted (IDs listed) | The plan's statuses: abstain explicitly; leave out what the evidence contradicts. Listing the omitted IDs keeps the omission auditable. |
| Windows stay in Phase 3 rank order | Re-ordering by verdict was tried and **rejected**: in 000351 it moved a known false verification (#2) above the real crash, which awaits review. The report adds no ranking of its own. |
| Background job in a separate process, and the UI polls a status file | The plan: never run the pipeline inside the Streamlit request. A 6-second clip takes about 12 minutes on this CPU. |
| Without a GPU the VLM step is recorded as not run | Faking it with the mock would put non-model text into a report. Verification still works on computer-vision evidence. |
| The app is bound to localhost, with a content warning and opt-in footage | It shows incident footage, even if masked. The plan asks for content warnings. |
| ReportLab and pypdf (new packages) | ReportLab is a pure-Python PDF writer with images and tables (BSD). pypdf lets the checker read the PDF back (BSD-3). Licences are recorded in `docs/LICENSES.md`. |

## Results
| Clip | Windows in the report | Timeline statements | Not established | Omitted | Factors | Images | Review flags | PDF pages |
|---|---|---|---|---|---|---|---|---|
| 000198 | 1 | 2 | 0 | 0 | 1 | 4 | 0 | 4 |
| 000264 | 1 | 3 | 0 | 0 | 1 | 4 | 2 | 5 |
| 000339 | 1 | 0 | 0 | 0 | 1 | 3 | 0 | 3 |
| 000351 | 4 | 16 | 3 | 0 | 2 | 16 | 9 | 17 |
| 0IPAg | 1 | 2 | 0 | 0 | 2 | 4 | 0 | 4 |
| LAPD | 4 | 9 | 0 | 4 | 3 | 16 | 13 | 11 |
| 000237, 08PPP, 4 × UA-DETRAC, synthetic, test upload | 0: "No incident candidate was found … no reconstruction or contributing factors are reported." | — | — | — | — | — | — | 2 |

* **Speed:** reports take about 1 s per clip to generate.
* **End-to-end job** (the synthetic clip uploaded through `create_job`, run as a background process): all 7 stages finished in **741 s**.
  * Phase 1 (masking) took 702 s;
  * Phase 2 took 33 s;
  * Phases 3–6 took about 3 s together.
  * Its report passes all checks.
* **The app**, checked in a browser:
  * every page and every tab renders with no exceptions on 000198, LAPD and 000351;
  * both videos play (LAPD, 1920×1080, 20.3 s);
  * the evidence-frame picker, the job list and the upload form work.

**Gate.** All four parts are met:
* **No new unsupported analysis:** claims and factors are verbatim, the summary only quotes verified claims, and unsupported claims are never shown.
* **Claims match the verified JSON:** checked field by field.
* **Evidence references survive formatting:** every claim, factor and evidence ID, and every statement's text, is found in the PDF.
* **A user can submit one video and inspect the evidence:** the background job, the Jobs page and the Review tabs.

All four are checked automatically on every report (14/14 pass).

## Errors found and fixed in the Phase 6 audit
| Error | Root cause | Fix |
|---|---|---|
| **The app was reachable from the whole network** ("Network URL", "External URL") | Streamlit binds to all interfaces by default | `server.address = 127.0.0.1` in `.streamlit/config.toml` (repo root and package) and in the launch command |
| Incident claims had no images in the report | Phase 3 incident claims cited signals only | Phase 5 now links the masked frames nearest to each supporting signal (frame evidence) |
| The PDF check passed although a claim's row was missing | It only looked for the claim ID, which also appears in the summary | New check: each statement's verbatim text must be in the PDF (whitespace-insensitive) |
| An upload stored outside the project folder crashed `create_job` | Path made relative to the repo unconditionally | Relative when possible, absolute otherwise |
| Upload limit 500 MB in the pipeline, 200 MB in the UI | Two separate limits | One limit (200 MB) |
| "Jump to evidence time" rounded down to whole seconds | `int(t)` | Fractional start time |
| Crash while building flags | Wrong field name (`claim` vs `text`) | Fixed |
| Evidence index out of order; disclaimer split onto a nearly empty page | Formatting | Sorted by ID; disclaimer kept together |
| Windows re-ordered by verdict promoted a false verification | Ordering is itself a judgement | Reverted to Phase 3 rank order |

## Software tests (not model performance)
* **15 Phase 6 tests**, on a small synthetic verified clip:
  * only verified claims appear, verbatim;
  * insufficient-evidence claims appear as abstentions;
  * the speed claim never appears;
  * the summary quotes claims by ID; a clip with no candidates abstains;
  * a clean report passes all checks.
  * The checker **catches tampering**: a reworded claim, a raised confidence, dropped omitted IDs, a rewritten factor ("speeding"), an invented summary line, an unmasked image path, a statement missing from the PDF, and a report that is out of date.
  * Uploads: validation, a file that is not a video (rejected and deleted), and the job status written without starting.
* **`check_phase6.py`: 17 checks, 14/14 reports pass.** They cover:
  * files present; report up to date (source hashes);
  * claims copied verbatim; only verified claims reported; abstentions = insufficient evidence; every claim accounted for exactly once; unsupported never reported;
  * factors copied verbatim; abstention consistent;
  * cited evidence exists and is listed; evidence copied verbatim;
  * the summary quotes only verified claims; no forbidden content in findings; images masked and cited;
  * the PDF contains every ID, every statement verbatim, the disclaimer and all images.
* **Full suite: 166 tests pass.** Phases 2–5 checks all pass on all 13 clips.

## Limitations
* **Processing time on this laptop:** privacy masking runs 2 detector sizes plus face and head fallbacks on the CPU, so a 6-second clip takes about 12 minutes. A GPU machine would be much faster.
* **No GPU, no VLM:** an upload processed on this laptop gets no VLM timeline. Its report is based on computer-vision evidence only; this is stated in the job and the report. The VLM step can be run later on the GPU server.
* **Upload form not driven in the browser:** the browser test could not choose a file. The upload path was tested through the same function the form calls (`create_job`) and a real background job.
* **The report can only be as good as the verification.** 000351 #2 is reported as "supported" because Phase 5 verifies it (see the Phase 5 report). The report states the claim, its evidence and its caveat, but cannot correct it.
* **Track IDs are clip-local labels.** Roles come from Phase 3 (e.g. a motorcyclist tracked as "person" is listed as a pedestrian).

## How to reproduce
From `accident_reconstruction/` (CPU; needs Phase 5 outputs):
```
python scripts/run_phase6.py --all       # final_report.json + final_report.pdf per clip, outputs/phase6_index.html
python scripts/check_phase6.py           # expect 14/14 reports pass all 17 checks
python -m streamlit run app/streamlit_app.py   # http://127.0.0.1:8501
```
