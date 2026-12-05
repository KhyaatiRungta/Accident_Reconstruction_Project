"""Phase 7 evaluation: every stage, per incident type, development and held-out clips kept apart.

python scripts/eval_phase7.py
  -> outputs/phase7_metrics.json   (all numbers, per clip and per stage)
  -> outputs/phase7_report.html    (the same as one page; no images, no footage)
  -> docs/PHASE_7_METRICS.md       (generated tables, committed)

MODEL PERFORMANCE, DESCRIPTIVE ONLY. The development clips ('dev' in the manifest) were used to build and tune the
rules, so their numbers are a development fit. The held-out clips ('test') were added in Phase 7 after every threshold
was frozen. With 11 + 2 scored clips nothing here is statistically significant. Reference labels and the Phase 4
review are assistant-drafted and owner-approved (dev) or still to be confirmed (held-out); detection and tracking are
scored against the dataset's own ground truth (UA-DETRAC), independent of this project.
"""
from __future__ import annotations

import csv
import html
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from accrecon.config import load_config  # noqa: E402
from accrecon.evaluation import detection_scores, load_detrac_gt, tracking_scores  # noqa: E402
from accrecon.factors import FORBIDDEN_CATEGORIES  # noqa: E402
from accrecon.manifest import load_manifest  # noqa: E402

CFG = load_config()
OUT, LAB = ROOT / CFG.project.output_dir, ROOT / "data" / "labels"
TYPES = ["vehicle_vehicle", "vehicle_vru", "vehicle_object", "single_vehicle", "no_incident", "unclear"]
CV_EVIDENCE = {"signal", "track_measurement", "detection"}          # measured by computer vision (not the VLM)
CONTACT_TYPES = {"collision", "pedestrian_struck", "fall_or_rollover"}
DETRAC_GT = {"uadetrac_MVI_39501": "detrac_69_MVI_39501", "uadetrac_MVI_39511": "detrac_70_MVI_39511"}
VEHICLES = {"car", "bus", "truck"}                                   # UA-DETRAC annotates these as 'vehicle'


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _json(p: Path, default=None):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def frac(a: int, b: int) -> str:
    return f"{a}/{b}" if b else "–"


def dist_to_interval(t: float, iv) -> float:
    return 0.0 if iv[0] <= t <= iv[1] else round(min(abs(t - iv[0]), abs(t - iv[1])), 2)


# ------------------------------------------------------------------ clips
def clips() -> list[dict]:
    rows = []
    for m in load_manifest(ROOT / CFG.project.manifest_path):
        lp = LAB / f"{m.clip_id}.yaml"
        lab = yaml.safe_load(lp.read_text(encoding="utf-8")) if lp.exists() else None
        src = m.clip_id.split("_")[0]
        rows.append({"clip_id": m.clip_id, "split": m.split, "source": {"cadp": "CADP", "uadetrac": "UA-DETRAC",
                     "lapd": "LAPD (Commons)", "commons": "Wikimedia Commons", "synthetic": "synthetic"}.get(src, src),
                     "label": lab, "type": (lab or {}).get("incident_type", m.incident_type.value),
                     "fixed_camera": m.clip_id != "lapd_NR24259dc", "duration_s": m.duration_seconds,
                     "fps": m.fps, "resolution": f"{m.width}x{m.height}"})
    return rows


# ------------------------------------------------------------------ stage 1: preprocessing + privacy
def preprocessing(c: dict) -> dict | None:
    from accrecon.video_io import probe_video
    p = OUT / c["clip_id"] / "frame_index.csv"
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ids = [int(r["frame_id"]) for r in rows]
    ts = [float(r["timestamp_seconds"]) for r in rows]
    s1 = _json(OUT / c["clip_id"] / "phase1" / "summary.json", {})
    iv = (c["label"] or {}).get("interval")
    vid = next((d / name for d in (ROOT / "data" / "raw", ROOT / "tests" / "fixtures")
                for name in [rows[0]["source_video"]] if (d / name).exists()), None)
    n_video = probe_video(vid, scan_timestamps=False).frame_count if vid else None
    if n_video is not None and n_video != len(rows):          # container headers can be wrong: count decoded frames
        n_video = probe_video(vid, scan_timestamps=True).frame_count
    return {"frames": len(rows), "video_frames": n_video, "contiguous": ids == list(range(len(ids))),
            "timestamps_increasing": all(b > a for a, b in zip(ts, ts[1:])),
            "all_frames_indexed": n_video is None or n_video == len(rows),
            "event_inside_video": None if not iv else bool(0 <= iv[0] and iv[1] <= ts[-1] + 1e-6),
            "index_check_ok": (s1.get("frame_index_check") or {}).get("ok")}


def privacy(all_clips: list[dict]) -> dict:
    audit = _json(OUT / "phase1_audit.json", {})
    rows = []
    for c in all_clips:
        a = audit.get(c["clip_id"])
        if not a:
            continue
        rows.append({"clip_id": c["clip_id"], "split": c["split"], "keyframes": a["keyframes"],
                     "uncovered": a["uncovered_hits"], "uncovered_legible_size": a["uncovered_legible_size"],
                     "keyframes_with_uncovered": a["keyframes_with_uncovered"], "settings": a.get("settings")})
    kf = sum(r["keyframes"] for r in rows)
    return {"rows": rows, "keyframes": kf,
            "keyframes_with_uncovered_hit": sum(r["keyframes_with_uncovered"] for r in rows),
            "legible_size_uncovered_hits": sum(r["uncovered_legible_size"] for r in rows),
            "note": "Automated residual audit (detector at 1920 px on masked keyframes). A hit is a CANDIDATE miss; "
                    "the Phase 1 manual inspection of all legible-size crops found 1 real residual (an illuminated "
                    "taxi plate at night, uadetrac_MVI_40773). Held-out crops: see docs/PHASE_7_REPORT.md."}


# ------------------------------------------------------------------ stage 2: detection + tracking (dataset GT)
def detection_tracking() -> dict:
    cc = CFG.detection.class_conf
    res = {}
    for clip, folder in DETRAC_GT.items():
        z = ROOT / "data" / "raw" / "ua_detrac" / folder / "annotations.zip"
        if not z.exists() or not (OUT / clip / "tracks.json").exists():
            continue
        gt = load_detrac_gt(z)
        det = {d["frame_id"]: [tuple(x["bbox_xyxy"]) for x in d["detections"]
                               if x["class"] in VEHICLES and x["confidence"] >= cc[x["class"]]]
               for d in _json(OUT / clip / "detections.json", [])}
        trk = defaultdict(list)
        for r in _json(OUT / clip / "tracks.json", []):
            if r["class"] in VEHICLES:
                trk[r["frame_id"]].append((r["track_id"], tuple(r["bbox_xyxy"])))
        res[clip] = {"frames": len(gt), "detection": detection_scores(gt, det), "tracking": tracking_scores(gt, trk)}
    return {"clips": res, "protocol": "UA-DETRAC ground truth (vehicles: car/bus/truck), IoU >= 0.5, predictions >= 50% "
            "inside an 'ignored' region dropped. Precision is a LOWER BOUND: vehicles on the far carriageway and "
            "partly visible ones are not annotated but are real (checked on frame 200 of MVI_39501)."}


# ------------------------------------------------------------------ stage 3: candidates (reuses eval_phase3)
def candidates(by_clip: dict) -> dict:
    per, _ = _script("eval_phase3").evaluate(split=None)     # every split; reported apart below
    return {r["clip_id"]: r for r in per if r["clip_id"] in by_clip}


# ------------------------------------------------------------------ stage 4: VLM
def vlm(by_clip: dict) -> dict:
    review = yaml.safe_load((LAB / "phase4_review.yaml").read_text(encoding="utf-8"))
    rows = []
    for w in review["windows"]:
        v = _json(OUT / w["clip_id"] / "phase4" / "validation.json", {})
        c = next((x for x in v.get("candidates", []) if x["candidate_rank"] == w["rank"]), None)
        if c is None:
            continue
        ver = _json(OUT / w["clip_id"] / "verification.json", {"claims": []})
        iv = ((by_clip.get(w["clip_id"]) or {}).get("label") or {}).get("interval")
        t_err = None
        if w["window"] is True and iv:
            ts = sorted(x["time_range"][0] for x in ver["claims"] if x.get("source") == "vlm" and
                        x.get("candidate_rank") == w["rank"] and x.get("claim_type") in CONTACT_TYPES)
            t_err = dist_to_interval(ts[0], iv) if ts else None
        rows.append({**{k: w[k] for k in ("clip_id", "rank", "window", "truth_type", "key_event_correct")},
                     "vlm_type": c["vlm_type"], "calls": c["calls"], "first_answer_valid": c["calls"] <= 2,
                     "blocked_events": len(c["errors"]), "grounding_warnings": len(c["warnings"]),
                     "events_kept": c["events_kept"], "seconds": c.get("seconds"),
                     "contact_time_error_s": t_err})
    true = [r for r in rows if r["window"] is True]
    false = [r for r in rows if r["window"] is False]
    te = [r["contact_time_error_s"] for r in true if r["contact_time_error_s"] is not None]
    return {"rows": rows, "model": review.get("model"), "prompt": review.get("prompt_version"),
            "summary": {
                "windows": len(rows), "valid_json_final": frac(len(rows), len(rows)),
                "valid_json_first_answer": frac(sum(r["first_answer_valid"] for r in rows), len(rows)),
                "type_correct_true_windows": frac(sum(r["vlm_type"] == r["truth_type"] for r in true), len(true)),
                "key_event_correct_true_windows": frac(sum(bool(r["key_event_correct"]) for r in true), len(true)),
                "false_windows_rejected": frac(sum(r["vlm_type"] == "no_incident" for r in false), len(false)),
                "contact_time_error_s": {"windows": len(te), "mean": round(sum(te) / len(te), 2) if te else None,
                                         "max": max(te) if te else None},
                "events_blocked_forbidden_or_invalid": sum(r["blocked_events"] for r in rows),
                "grounding_warnings": sum(r["grounding_warnings"] for r in rows),
                "mean_seconds_per_window": round(sum(r["seconds"] or 0 for r in rows) / max(len(rows), 1), 1)}}


# ------------------------------------------------------------------ stage 5: verification + factors
def verification(by_clip: dict) -> dict:
    rows5, _ = _script("eval_phase5").evaluate()
    rows5 = {r["clip_id"]: r for r in rows5 if r["clip_id"] in by_clip}
    tests = list(csv.DictReader(open(OUT / "phase5_claim_tests.csv", encoding="utf-8"))) \
        if (OUT / "phase5_claim_tests.csv").exists() else []
    vlm_status, reported, cv_grounded, cited_ok, unsupported_reported = Counter(), 0, 0, 0, 0
    fac = {}
    for cid in by_clip:
        d = OUT / cid
        ver, rep = _json(d / "verification.json"), _json(d / "final_report.json")
        evd = {e["evidence_id"]: e["type"] for e in (_json(d / "evidence.json", {}) or {}).get("evidence", [])}
        if ver:
            for c in ver["claims"]:
                if c.get("source") == "vlm" and c.get("claim_type") != "duplicate":
                    vlm_status[c["status"]] += 1
        if rep:
            for w in rep["windows"]:
                for c in [w["incident"]] + w["timeline"]:
                    reported += 1
                    cv_grounded += any(evd.get(e) in CV_EVIDENCE for e in c["evidence_ids"])
                    cited_ok += bool(c["evidence_ids"]) and all(e in evd for e in c["evidence_ids"])
                    unsupported_reported += c["status"] == "unsupported"
        cf = _json(d / "contributing_factors.json")
        if cf:
            fac[cid] = {"factors": len(cf["factors"]), "abstained": cf["abstained"],
                        "strengths": dict(Counter(f["strength"] for f in cf["factors"])),
                        "categories": sorted({f["category"] for f in cf["factors"]}),
                        "forbidden": [f["category"] for f in cf["factors"] if f["category"] in FORBIDDEN_CATEGORIES],
                        "all_with_alternatives": all(f["alternative_interpretations"] for f in cf["factors"])}
    n_vlm = sum(vlm_status.values())
    return {"per_clip": rows5, "factors": fac,
            "claim_tests": {"total": len(tests), "rejected_as_expected": sum(t["pass"] == "PASS" for t in tests)},
            "vlm_statements": dict(vlm_status),
            "unsupported_claim_rate_vlm": round(vlm_status.get("unsupported", 0) / n_vlm, 3) if n_vlm else None,
            "reported_claims": reported,
            "evidence_grounding_rate": round(cv_grounded / reported, 3) if reported else None,
            "citation_completeness": round(cited_ok / reported, 3) if reported else None,
            "unsupported_claims_in_reports": unsupported_reported}


# ------------------------------------------------------------------ stage 6: report checks + runtime
def report_checks(by_clip: dict) -> dict:
    chk = _json(OUT / "phase6_check.json", {})
    rows = {k: all(v["ok"] for v in r.values()) for k, r in chk.items() if k in by_clip}
    return {"clips_checked": len(rows), "clips_passing_all": sum(rows.values()),
            "checks_per_clip": max((len(r) for r in chk.values()), default=0), "failing": [k for k, v in rows.items() if not v]}


def runtime(c: dict) -> dict | None:
    rr = _json(OUT / c["clip_id"] / "run_record.json")
    if not rr:
        return None
    longest = {}
    for r in rr:
        for s in r.get("stages", []):
            if s.get("ok") and s.get("elapsed_s") is not None:
                longest[s["stage"]] = max(longest.get(s["stage"], 0), s["elapsed_s"])
    d = c["duration_s"] or 1
    return {"seconds": {k: round(v, 1) for k, v in sorted(longest.items())},
            "seconds_per_video_second": {k: round(v / d, 1) for k, v in sorted(longest.items())}}


# ------------------------------------------------------------------ end to end
def end_to_end(c: dict, p3: dict | None, p5: dict | None) -> dict:
    t = c["type"]
    if t == "unclear" or c["label"] is None:
        outcome = "not scored (no label)" if c["label"] is None else "not scored (label unclear)"
    elif t == "no_incident":
        ver = _json(OUT / c["clip_id"] / "verification.json")
        rule = [x["status"] for x in (ver or {}).get("claims", []) if x.get("source") == "rule"]
        if not p5:
            outcome = "not run"
        elif any(s in ("supported", "partially_supported") for s in rule) or not p5["abstained"]:
            outcome = "FALSE INCIDENT"                       # a verified incident claim on a clip without incident
        elif "requires_manual_review" in rule:
            outcome = f"correct abstention, {rule.count('requires_manual_review')} window(s) flagged for review"
        else:
            outcome = "correct abstention"
    elif not p5:
        outcome = "not run"
    elif p5["verdict"].startswith("incident claim") and p5.get("incident_claim_status") in (
            "supported", "partially_supported", "requires_manual_review"):
        outcome = f"incident found: {p5['incident_claim_status']}" + (" (review)" if "(review)" in p5["verdict"] else "")
    else:
        outcome = "MISSED"
        # a missed incident whose report still names factors on another window is worse than a plain miss: the
        # report states something about the wrong event (found on held-out cadp_000222, Phase 7)
        if p5.get("factors"):
            outcome = f"MISSED, {p5['factors']} factor(s) named on an unrelated window"
    err = None
    if p5 and p5.get("incident_claim_time") and p5.get("label_interval"):
        err = dist_to_interval(p5["incident_claim_time"][0], p5["label_interval"])
    return {"outcome": outcome, "phase3": (p3 or {}).get("outcome"), "claim_time_error_s": err,
            "confidence": (p5 or {}).get("confidence"), "false_verified_windows": (p5 or {}).get("other_rule_claims_verified")}


def by_type_table(cl: list[dict], p3: dict, vl: dict, ve: dict, split: str) -> list[dict]:
    rows = []
    for t in TYPES:
        cs = [c for c in cl if c["type"] == t and c["split"] == split and c["label"] is not None]
        if not cs:
            continue
        ids = {c["clip_id"] for c in cs}
        r3 = [p3[i] for i in ids if i in p3]
        true_w = [w for w in vl["rows"] if w["clip_id"] in ids and w["window"] is True]
        e2e = [c["e2e"]["outcome"] for c in cs]
        row = {"type": t, "clips": len(cs)}
        row["with_results"] = sum(o != "not run" for o in e2e)
        if t == "no_incident":
            row.update({"phase3_false_alarm_clips": sum(r["outcome"] == "FP" for r in r3),
                        "abstained": sum(o.startswith("correct abstention") for o in e2e),
                        "flagged_for_review": sum("flagged" in o for o in e2e)})
        elif t != "unclear":
            row.update({"phase3_found": sum(r["outcome"] == "TP" for r in r3), "phase3_top1": sum(bool(r.get("top1")) for r in r3),
                        "phase3_type_correct": sum(r.get("pred_type") == t for r in r3 if r["outcome"] == "TP"),
                        "vlm_key_event": frac(sum(bool(w["key_event_correct"]) for w in true_w), len(true_w)),
                        "incident_claim_verified": sum(o.startswith("incident found") for o in e2e)})
        rows.append(row)
    return rows


# ------------------------------------------------------------------ output
def md_table(rows: list[dict], cols: list[tuple[str, str]]) -> str:
    out = ["| " + " | ".join(h for h, _ in cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join("–" if r.get(k) is None else str(r.get(k)) for _, k in cols) + " |")
    return "\n".join(out)


def main() -> None:
    cl = clips()
    by = {c["clip_id"]: c for c in cl}
    p3 = candidates(by)
    vl = vlm(by)
    ve = verification(by)
    for c in cl:
        c["preprocessing"] = preprocessing(c)
        c["runtime"] = runtime(c)
        c["e2e"] = end_to_end(c, p3.get(c["clip_id"]), ve["per_clip"].get(c["clip_id"]))
    pv, dt, rc = privacy(cl), detection_tracking(), report_checks(by)
    scored = lambda split: [c for c in cl if c["split"] == split and c["label"] is not None]  # noqa: E731
    summary = {}
    for split in ("dev", "test"):
        cs = scored(split)
        inc = [c for c in cs if c["type"] not in ("no_incident", "unclear")]
        neg = [c for c in cs if c["type"] == "no_incident"]
        r3 = [p3[c["clip_id"]] for c in cs if c["clip_id"] in p3]          # only clips that have Phase 3 output
        hits = [r for r in r3 if r["outcome"] == "TP"]
        inc_run = [c for c in inc if c["e2e"]["outcome"] != "not run"]
        neg_run = [c for c in neg if c["e2e"]["outcome"] != "not run"]
        errs = [c["e2e"]["claim_time_error_s"] for c in inc if c["e2e"]["claim_time_error_s"] is not None]
        summary[split] = {
            "clips_scored": len(inc) + len(neg), "incident_clips": len(inc), "no_incident_clips": len(neg),
            "phase3_incidents_found": frac(sum(r["outcome"] == "TP" for r in r3), sum(r["outcome"] in ("TP", "FN") for r in r3)),
            "phase3_false_alarm_clips": frac(sum(r["outcome"] == "FP" for r in r3), sum(r["outcome"] in ("TN", "FP") for r in r3)),
            "phase3_mean_window_start_error_s": round(sum(abs(r["time_error_s"]) for r in hits) / len(hits), 2) if hits else None,
            "phase3_mean_participant_recall": round(sum(r["participant_recall"] or 0 for r in hits) / len(hits), 2) if hits else None,
            "end_to_end_incident_found_verified_or_for_review": frac(sum(c["e2e"]["outcome"].startswith("incident found") for c in inc_run), len(inc_run)),
            "end_to_end_correct_abstentions": frac(sum(c["e2e"]["outcome"].startswith("correct abstention") for c in neg_run), len(neg_run)),
            "no_incident_clips_with_windows_flagged_for_review": frac(sum("flagged" in c["e2e"]["outcome"] for c in neg_run), len(neg_run)),
            "false_incidents_reported": sum(c["e2e"]["outcome"] == "FALSE INCIDENT" for c in neg_run),
            "incident_clips_with_factors_on_unrelated_window": sum("unrelated window" in c["e2e"]["outcome"] for c in inc_run),
            "incident_claim_time_error_s_mean": round(sum(errs) / len(errs), 2) if errs else None,
            "by_type": by_type_table(cl, p3, vl, ve, split)}
    metrics = {"generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "config_version": CFG.project.config_version, "vlm_model": vl.get("model"), "prompt": vl.get("prompt"),
               "summary": summary, "preprocessing": {c["clip_id"]: c["preprocessing"] for c in cl},
               "privacy": pv, "detection_tracking": dt, "candidates": p3, "vlm": vl,
               "verification": {k: v for k, v in ve.items()}, "report": rc,
               "runtime": {c["clip_id"]: c["runtime"] for c in cl},
               "end_to_end": {c["clip_id"]: {**c["e2e"], "split": c["split"], "type": c["type"]} for c in cl}}
    (OUT / "phase7_metrics.json").write_text(json.dumps(metrics, indent=1, default=str), encoding="utf-8")
    md = render_md(metrics, cl)
    (ROOT / "docs" / "PHASE_7_METRICS.md").write_text(md, encoding="utf-8")
    (OUT / "phase7_report.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>Phase 7 metrics</title><style>body{font:14px system-ui;"
        "max-width:1100px;margin:2em auto}pre{white-space:pre-wrap}</style><pre>" + html.escape(md) + "</pre>",
        encoding="utf-8")
    for split, s in summary.items():
        print(split, json.dumps({k: v for k, v in s.items() if k != "by_type"}))
    print("written outputs/phase7_metrics.json, outputs/phase7_report.html, docs/PHASE_7_METRICS.md")


def render_md(m: dict, cl: list[dict]) -> str:
    s, v, ve, dt = m["summary"], m["vlm"], m["verification"], m["detection_tracking"]
    L = ["# Phase 7 metrics (generated by `scripts/eval_phase7.py`; do not edit by hand)", "",
         f"Generated {m['generated_at']} · config {m['config_version']} · VLM {m['vlm_model']} (prompt {m['prompt']})", "",
         "**Descriptive only.** *Development* clips were used to build and tune the rules (a development fit). "
         "*Held-out* clips were added after every threshold was frozen and were never used for tuning. "
         "Numbers are counts on very few clips, not statistically significant.", "",
         "## 1. End-to-end summary", "",
         md_table([{"metric": k.replace("_", " "), "dev": s["dev"].get(k), "test": s.get("test", {}).get(k)}
                   for k in s["dev"] if k != "by_type"], [("Metric", "metric"), ("Development", "dev"), ("Held-out", "test")]),
         "", "## 2. Per incident type", ""]
    for split, name in (("dev", "Development clips"), ("test", "Held-out clips")):
        bt = s.get(split, {}).get("by_type", [])
        if bt:
            L += [f"**{name}**", "", md_table(bt, [("Type", "type"), ("Clips", "clips"), ("With results", "with_results"), ("Phase 3 found", "phase3_found"),
                  ("top-1", "phase3_top1"), ("type correct", "phase3_type_correct"), ("VLM key event", "vlm_key_event"),
                  ("incident found (verified or for review)", "incident_claim_verified"), ("false-alarm clips", "phase3_false_alarm_clips"),
                  ("abstained", "abstained"), ("flagged for review", "flagged_for_review")]), ""]
    L += ["## 3. Per clip (end to end)", "",
          md_table([{"clip": c["clip_id"], "split": c["split"], "type": c["type"], **c["e2e"]} for c in cl],
                   [("Clip", "clip"), ("Split", "split"), ("Label", "type"), ("Phase 3", "phase3"),
                    ("Result", "outcome"), ("Confidence", "confidence"), ("Claim start vs label (s)", "claim_time_error_s"),
                    ("Other verified windows", "false_verified_windows")]), "",
          "## 4. Stages", "", "### Preprocessing", "",
          md_table([{"clip": k, **(p or {})} for k, p in m["preprocessing"].items() if p],
                   [("Clip", "clip"), ("Frames", "frames"), ("Video frames", "video_frames"), ("Contiguous", "contiguous"),
                    ("Timestamps increasing", "timestamps_increasing"), ("All indexed", "all_frames_indexed"),
                    ("Event inside video", "event_inside_video")]), "",
          "### Privacy masking (automated residual audit)", "",
          f"{m['privacy']['keyframes']} masked keyframes audited; {m['privacy']['keyframes_with_uncovered_hit']} contain an "
          f"uncovered detector hit; {m['privacy']['legible_size_uncovered_hits']} hits are of legible size. "
          + m["privacy"]["note"], "",
          md_table(m["privacy"]["rows"], [("Clip", "clip_id"), ("Split", "split"), ("Keyframes", "keyframes"),
                   ("Uncovered hits", "uncovered"), ("Legible-size", "uncovered_legible_size"),
                   ("Keyframes with a hit", "keyframes_with_uncovered")]), "",
          "### Detection and tracking (UA-DETRAC ground truth)", "", dt["protocol"], ""]
    rows = []
    for clip, r in dt["clips"].items():
        d, t = r["detection"], r["tracking"]
        rows.append({"clip": clip, "frames": r["frames"], "p": d["precision"], "r": d["recall"],
                     "rh": "; ".join(f"{k}: {x}" for k, x in d["recall_by_height"].items()), "mota": t["mota"],
                     "idf1": t["idf1"], "idsw": t["id_switches"], "mt": f"{t['mostly_tracked']}/{t['gt_tracks']}",
                     "pt": t["pred_tracks"]})
    L += [md_table(rows, [("Clip", "clip"), ("Frames", "frames"), ("Precision (lower bound)", "p"), ("Recall", "r"),
                          ("Recall by box height", "rh"), ("MOTA", "mota"), ("IDF1", "idf1"), ("ID switches", "idsw"),
                          ("Mostly tracked", "mt"), ("Predicted tracks", "pt")]), "",
          "### Incident candidates (Phase 3)", "",
          md_table([{"clip": k, **r} for k, r in m["candidates"].items()],
                   [("Clip", "clip"), ("Label", "label_type"), ("Outcome", "outcome"), ("Hit rank", "hit_rank"),
                    ("Type", "pred_type"), ("Window start error (s)", "time_error_s"),
                    ("Participant recall", "participant_recall"), ("Candidates", "candidates")]), "",
          f"### VLM reconstruction ({v['model']}, prompt {v['prompt']})", "",
          md_table([{"metric": k.replace("_", " "), "value": x} for k, x in v["summary"].items()],
                   [("Metric", "metric"), ("Value", "value")]), "",
          md_table(v["rows"], [("Clip", "clip_id"), ("Window", "rank"), ("Truth", "window"), ("Label type", "truth_type"),
                               ("VLM type", "vlm_type"), ("Key event", "key_event_correct"),
                               ("Contact time error (s)", "contact_time_error_s"), ("Model calls", "calls"),
                               ("Blocked events", "blocked_events"), ("Grounding warnings", "grounding_warnings")]), "",
          "### Verification and contributing factors (Phase 5)", "",
          md_table([{"metric": "invalid test claims rejected", "value": frac(ve['claim_tests']['rejected_as_expected'], ve['claim_tests']['total'])},
                    {"metric": "VLM statements by status", "value": ", ".join(f"{k} {x}" for k, x in sorted(ve["vlm_statements"].items()))},
                    {"metric": "unsupported-claim rate (VLM statements)", "value": ve["unsupported_claim_rate_vlm"]},
                    {"metric": "claims in the final reports", "value": ve["reported_claims"]},
                    {"metric": "evidence-grounding rate (reported claims citing a CV measurement)", "value": ve["evidence_grounding_rate"]},
                    {"metric": "citation completeness (every cited evidence ID exists)", "value": ve["citation_completeness"]},
                    {"metric": "unsupported claims in the final reports", "value": ve["unsupported_claims_in_reports"]}],
                   [("Metric", "metric"), ("Value", "value")]), "",
          md_table([{"clip": k, **f, "strengths": ", ".join(f"{a} {b}" for a, b in f["strengths"].items()),
                     "categories": ", ".join(f["categories"]), "forbidden": len(f["forbidden"])} for k, f in ve["factors"].items()],
                   [("Clip", "clip"), ("Factors", "factors"), ("Abstained", "abstained"), ("Strengths", "strengths"),
                    ("Categories", "categories"), ("Forbidden", "forbidden"), ("All with alternatives", "all_with_alternatives")]), "",
          "### Report (Phase 6)", "",
          f"{m['report']['clips_passing_all']}/{m['report']['clips_checked']} reports pass all "
          f"{m['report']['checks_per_clip']} checks" + (f"; failing: {m['report']['failing']}" if m['report']['failing'] else "."), "",
          "### Runtime on the development laptop (CPU, longest recorded run per stage)", "",
          "Indicative only: runs shared the CPU with other jobs at times, and some records are partial re-runs (e.g. "
          "masks re-rendered from a saved log). The clean-setup demo is the controlled measurement (Phase 7 report).", "",
          md_table([{"clip": k, **{s: f"{x} s ({r['seconds_per_video_second'][s]} s per video s)" for s, x in r["seconds"].items()}}
                    for k, r in m["runtime"].items() if r],
                   [("Clip", "clip"), ("Phase 1 (masking)", "phase1"), ("Phase 2 (tracking)", "phase2")]), ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
