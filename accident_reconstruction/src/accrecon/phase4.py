"""Phase 4 runner: VLM reconstruction of each Phase 3 candidate window (PROJECT_CONTEXT 6.7, Phase 4).

build (local, needs Phase 1-3 outputs):   phase4/packages/rank<N>/ + phase4/preview.html (exactly what the VLM sees)
run   (anywhere, needs ONLY the packages): two-step prompting -> validate -> repair (vlm.json_repair_retries) ->
      reconstruction.json (ReconstructionSet), phase4/validation.json, phase4/transcripts/rank<N>.json,
      phase4/error_sheet.csv (auto flags + empty columns for the human error review)

Events with remaining ERRORS (unknown IDs, frames not provided, times outside the window, forbidden content) are
dropped and listed; the reconstruction is then marked requires_manual_review. A VLM type that disagrees with the
rule-based type is flagged (type_disagreement_flag) for manual review.
"""
from __future__ import annotations

import csv
import html
import json
import time
from pathlib import Path

import base64

from .config import PipelineConfig
from .schemas import Confidence, IncidentType, Reconstruction, ReconstructionEvent, ReconstructionSet
from .vlm_output import parse_classification, parse_timeline
from .vlm_prompts import PROMPT_VERSION, TYPE_FOCUS, classify_prompt, repair_prompt, timeline_prompt


def _ask(backend, images, prompt, pkg, task, parse, retries, transcript):
    """One task with validation + up to `retries` repair rounds. Returns (parsed, errors, warnings)."""
    raw = backend.generate(images, prompt, pkg, task)
    parsed, errors, warnings = parse(raw, pkg)
    transcript.append({"task": task, "prompt": prompt, "answer": raw, "errors": errors, "warnings": warnings})
    for k in range(retries):
        if parsed is not None and not errors:
            break
        rp = repair_prompt(raw, errors, task, prompt)
        raw = backend.generate(images, rp, pkg, f"repair{k + 1}_{task}")
        p2, e2, w2 = parse(raw, pkg)
        transcript.append({"task": f"repair{k + 1}_{task}", "prompt": rp, "answer": raw, "errors": e2, "warnings": w2})
        if p2 is not None and (parsed is None or len(e2) <= len(errors)):
            parsed, errors, warnings = p2, e2, w2
    return parsed, errors, warnings


def reconstruct_package(pkg_dir: Path, cfg: PipelineConfig, backend, log=print) -> tuple[Reconstruction, dict]:
    pkg = json.loads((pkg_dir / "package.json").read_text(encoding="utf-8"))
    images = [pkg_dir / im["file"] for im in sorted(pkg["images"], key=lambda im: im["index"])]
    retries = int(cfg.vlm.get("json_repair_retries", 1))
    transcript, t0 = [], time.time()
    cls, c_err, c_warn = _ask(backend, images, classify_prompt(pkg), pkg, "classify", parse_classification, retries, transcript)
    vlm_type = cls.incident_type if cls is not None and not c_err else "unclear"
    ttype = vlm_type if vlm_type in TYPE_FOCUS else "unclear"
    need = ttype not in ("no_incident", "unclear")
    tl, t_err, t_warn = _ask(backend, images, timeline_prompt(pkg, ttype), pkg, "timeline",
                             lambda raw, p: parse_timeline(raw, p, require_events=need), retries, transcript)
    issues = [f"classify: {e}" for e in c_err] + [f"timeline: {e}" for e in t_err]
    if tl is not None and not tl.events and vlm_type not in ("no_incident", "unclear"):
        issues.append(f"timeline: no events although the type is {vlm_type}")
    events = []
    if tl is not None:
        for e in tl.events:
            mine = [x for x in t_err if x.startswith(f"event {e.order}:")]
            if mine:                         # ungrounded / forbidden: never enters the reconstruction
                continue
            events.append(ReconstructionEvent(order=len(events) + 1, time_range=e.time_range, track_ids=e.track_ids,
                                              action=e.action, evidence_frame_ids=e.evidence_frame_ids, kind=e.kind,
                                              confidence=Confidence(e.confidence), uncertainty_note=e.uncertainty_note))
    dropped = (len(tl.events) - len(events)) if tl is not None else 0
    disagree = vlm_type != pkg["rule_incident_type"]
    rec = Reconstruction(
        clip_id=pkg["clip_id"], model_repo=backend.model_repo, model_revision=backend.model_revision,
        prompt_version=PROMPT_VERSION, vlm_incident_type=IncidentType(vlm_type),
        rule_incident_type=IncidentType(pkg["rule_incident_type"]), type_disagreement_flag=disagree, events=events,
        uncertainty_notes=(tl.uncertainty_notes if tl is not None else []) + (
            [f"{dropped} event(s) removed by the grounding/content checks"] if dropped else []),
        candidate_rank=pkg["candidate_rank"], candidate_interval=tuple(pkg["candidate_interval"]),
        vlm_type_confidence=Confidence(cls.confidence) if cls is not None and not c_err else None,
        backend=backend.name, validation_issues=issues,
        requires_manual_review=bool(issues or t_warn or disagree or tl is None or not events
                                    or pkg["rule_status"] == "uncertain"))
    report = {"candidate_rank": pkg["candidate_rank"], "vlm_type": vlm_type, "rule_type": pkg["rule_incident_type"],
              "type_disagreement": disagree, "errors": issues, "warnings": c_warn + t_warn, "events_kept": len(events),
              "events_dropped": dropped, "calls": len(transcript), "seconds": round(time.time() - t0, 1)}
    tdir = pkg_dir.parent.parent / "transcripts"
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / f"rank{pkg['candidate_rank']}.json").write_text(json.dumps(transcript, indent=1), encoding="utf-8")
    log(f"[{pkg['clip_id']}] rank {pkg['candidate_rank']}: VLM type {vlm_type} (rule {pkg['rule_incident_type']}), "
        f"{len(events)} events kept, {dropped} dropped, {len(issues)} errors, {report['calls']} calls")
    return rec, report


def write_error_sheet(out: Path, rs: ReconstructionSet, reports: list[dict]) -> None:
    rows = []
    for rec, rep in zip(rs.reconstructions, reports):
        rows.append({"clip_id": rs.clip_id, "candidate_rank": rec.candidate_rank, "event_order": "TYPE",
                     "time_range": rec.candidate_interval, "track_ids": "", "action": f"VLM type {rec.vlm_incident_type.value}",
                     "kind": "", "confidence": rec.vlm_type_confidence.value if rec.vlm_type_confidence else "",
                     "evidence_frames": "", "auto_flags": "; ".join((["type disagrees with rule"] if rec.type_disagreement_flag else [])
                                                                    + rep["errors"])[:500],
                     "missed_event": "", "wrong_id": "", "wrong_order": "", "fabricated_detail": "",
                     "unsupported_certainty": "", "reviewer_notes": ""})
        for e in rec.events:
            flags = [w for w in rep["warnings"] if w.startswith(f"event {e.order}:")]
            rows.append({"clip_id": rs.clip_id, "candidate_rank": rec.candidate_rank, "event_order": e.order,
                         "time_range": list(e.time_range), "track_ids": " ".join(e.track_ids), "action": e.action,
                         "kind": e.kind, "confidence": e.confidence.value, "evidence_frames": " ".join(map(str, e.evidence_frame_ids)),
                         "auto_flags": "; ".join(flags), "missed_event": "", "wrong_id": "", "wrong_order": "",
                         "fabricated_detail": "", "unsupported_certainty": "", "reviewer_notes": ""})
    p = out / "phase4" / "error_sheet.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["clip_id"])
        w.writeheader()
        w.writerows(rows)


def write_preview(out: Path) -> None:
    """Per clip: the images and the step-1 prompt exactly as the VLM receives them (step 2 depends on step 1)."""
    root = out / "phase4" / "packages"
    parts = []
    for d in sorted(root.glob("rank*"), key=lambda p: int(p.name[4:])):
        pkg = json.loads((d / "package.json").read_text(encoding="utf-8"))
        imgs = "".join(f"<figure><img src='data:image/jpeg;base64,{_img_b64(d / im['file'])}'><figcaption>IMG {im['index']} "
                       f"{im['kind']} f{im['frame_id']} t={im['timestamp_seconds']}s</figcaption></figure>"
                       for im in sorted(pkg["images"], key=lambda im: im["index"]))
        parts.append(f"<h2>Candidate #{pkg['candidate_rank']}: {pkg['rule_incident_type']} "
                     f"{pkg['candidate_interval'][0]:.2f}-{pkg['candidate_interval'][1]:.2f} s ({len(pkg['images'])} images)</h2>"
                     f"<div class=g>{imgs}</div><h3>Step 1 prompt (verbatim)</h3><pre>{html.escape(classify_prompt(pkg))}</pre>"
                     f"<h3>Step 2 prompt (verbatim, shown for the rule type; the real one uses the step-1 type)</h3>"
                     f"<pre>{html.escape(timeline_prompt(pkg, pkg['rule_incident_type']))}</pre>")
    page = f"""<!doctype html><meta charset="utf-8"><title>Phase 4 package {html.escape(out.name)}</title>
<style>body{{font-family:system-ui,sans-serif;margin:20px;max-width:1600px}}.g{{display:flex;flex-wrap:wrap;gap:6px}}
figure{{margin:0;width:380px}}img{{width:100%}}figcaption{{font-size:12px}}pre{{white-space:pre-wrap;background:#f4f4f4;
padding:8px;font-size:12px}}</style><h1>Phase 4 evidence package: {html.escape(out.name)}</h1>
<p>Exactly what the VLM receives: masked frames with track IDs, crops, and the text prompt.</p>
{''.join(parts) or '<p>No Phase 3 candidate: nothing is sent to the VLM.</p>'}"""
    (out / "phase4" / "preview.html").write_text(page, encoding="utf-8")


def _img_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def build_phase4(out: Path, cfg: PipelineConfig) -> list[Path]:
    from .evidence_package import build_packages      # needs OpenCV + Phase 1-3 outputs (local step only)
    dirs = build_packages(out, cfg)
    write_preview(out)
    return dirs


def run_phase4(out: Path, cfg: PipelineConfig, backend, log=print, force: bool = False) -> ReconstructionSet:
    root = out / "phase4" / "packages"
    dirs = sorted([d for d in root.glob("rank*") if (d / "package.json").exists()], key=lambda p: int(p.name[4:]))
    old = out / "reconstruction.json"
    if dirs and old.exists() and not force and backend.name == "mock":
        prev = {r.get("backend") for r in json.loads(old.read_text(encoding="utf-8")).get("reconstructions", [])}
        if prev - {"mock", None}:
            raise RuntimeError(f"{out.name}: reconstruction.json holds real model results ({sorted(prev)}); "
                               f"a mock run would overwrite them (use force=True / --force)")
    recs, reports = [], []
    for d in dirs:
        rec, rep = reconstruct_package(d, cfg, backend, log)
        recs.append(rec)
        reports.append(rep)
    rs = ReconstructionSet(clip_id=out.name, reconstructions=recs,
                           note=None if dirs else "Phase 3 found no candidate window; nothing was sent to the VLM.")
    (out / "reconstruction.json").write_text(rs.model_dump_json(indent=1), encoding="utf-8")
    used = dirs != []                         # no candidate window: no model was called at all
    (out / "phase4" / "validation.json").write_text(json.dumps({
        "backend": backend.name if used else "none (no candidate window)",
        "model_repo": backend.model_repo if used else None, "model_revision": backend.model_revision if used else None,
        "prompt_version": PROMPT_VERSION, "candidates": reports}, indent=1), encoding="utf-8")
    write_error_sheet(out, rs, reports)
    return rs
