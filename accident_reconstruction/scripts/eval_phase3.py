"""Score Phase 3 candidates against reference labels (data/labels/<clip_id>.yaml). MODEL PERFORMANCE, descriptive
only (12 development clips; the rules were tuned on these same clips, so numbers are optimistic).

Definitions (a candidate 'hits' if its interval overlaps the labelled interval within +/- TOL s):
  clip-level detection  TP = incident clip with >= 1 hitting candidate; FN = incident clip without;
                        FP = no-incident clip with >= 1 candidate; TN = no-incident clip without.
                        precision = TP/(TP+FP), recall = TP/(TP+FN), F1.
  top-1 retrieval       incident clips whose RANK-1 candidate hits.
  candidate precision   hitting candidates / all candidates on labelled clips (extra windows count as false).
  type accuracy         of the hitting candidate vs the label (misses count as wrong end-to-end). The hitting
                        candidate = the overlapping one holding most labelled road users, then the best rank.
Clips labelled 'unclear' without an interval are listed but not scored.

python scripts/eval_phase3.py                       # current outputs, labels as written
python scripts/eval_phase3.py --with-proposed       # sensitivity: proposed label corrections (not applied)
python scripts/eval_phase3.py --ca-dir outputs/_baseline_phase3 --tag baseline   # score saved baseline outputs
"""
import argparse
import html
import json
from collections import Counter, defaultdict

import yaml

from accrecon.config import REPO_ROOT, load_config
from accrecon.manifest import load_manifest

TOL = 0.5
TYPES = ["vehicle_vehicle", "vehicle_vru", "vehicle_object", "single_vehicle", "no_incident"]


def overlap(a, b, tol=TOL):
    return a[0] <= b[1] + tol and a[1] >= b[0] - tol


def load_ca(clip, ca_dir):
    p = (ca_dir / f"{clip}.collision_analysis.json") if ca_dir else (REPO_ROOT / "outputs" / clip / "collision_analysis.json")
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def evaluate(ca_dir=None, proposed=None, split="dev"):
    """split: 'dev' (default: the tuned clips, as reported in Phase 3), 'test' (Phase 7 held-out) or None (all)."""
    cfg = load_config()
    rows = []
    # held-out protocol: a test clip that Phase 0 vetting measured as MOVING was excluded from the held-out set
    # (Phase 7 report); it keeps split=test in the manifest (its frozen label is untouched) but is not scored
    vet = REPO_ROOT / "data" / "clip_vetting.csv"
    moving = set()
    if vet.exists():
        import csv
        with open(vet, encoding="utf-8") as f:
            moving = {v["clip_id"] for v in csv.DictReader(f) if v["fixed_camera"] == "False"}
    for m in load_manifest(REPO_ROOT / cfg.project.manifest_path):
        if split and m.split != split:
            continue
        if m.split == "test" and m.clip_id in moving:
            continue
        lp = REPO_ROOT / "data" / "labels" / f"{m.clip_id}.yaml"
        ca = load_ca(m.clip_id, ca_dir)
        if ca is None or not lp.exists():
            continue
        lab = yaml.safe_load(lp.read_text(encoding="utf-8"))
        if proposed and m.clip_id in proposed:
            lab = {**lab, **{k: v for k, v in proposed[m.clip_id].items() if k != "reason"}}
        cands = ca["candidates"]
        r = {"clip_id": m.clip_id, "label_type": lab["incident_type"], "label_status": lab.get("status"),
             "label_interval": lab.get("interval"), "candidates": len(cands),
             "top": (cands[0]["incident_type"], cands[0]["interval"], cands[0]["status"]) if cands else None}
        if lab["incident_type"] == "no_incident":
            r["outcome"] = "FP" if cands else "TN"
            r["pred_type"] = cands[0]["incident_type"] if cands else "no_incident"
            r["false_candidates"] = len(cands)
        elif lab.get("interval"):
            groups = lab.get("participants", [])

            def found(c):   # labelled road users present in the candidate
                ids = {p["id"] for p in c["participants"]}
                return sum(bool(ids & set(g)) for g in groups)
            # among overlapping candidates, credit the one holding the labelled road users, then the best rank
            # (an unrelated window that merely overlaps in time must not be scored as the hit)
            hits = sorted([c for c in cands if overlap(c["interval"], lab["interval"])], key=lambda c: (-found(c), c["rank"]))
            r["outcome"] = "TP" if hits else "FN"
            r["hit_rank"] = hits[0]["rank"] if hits else None
            r["top1"] = bool(cands) and overlap(cands[0]["interval"], lab["interval"])
            r["pred_type"] = hits[0]["incident_type"] if hits else "missed"
            r["hitting_candidates"], r["extra_candidates"] = len(hits), len(cands) - len(hits)
            if hits:
                h = hits[0]
                ids = {p["id"] for p in h["participants"]}
                r["time_error_s"] = round(min(s["timestamp_seconds"] for s in h["signals"]) - lab["interval"][0], 2)
                r["participant_recall"] = round(sum(bool(ids & set(g)) for g in groups) / len(groups), 2) if groups else None
                r["shortlist_size"] = len(ids)
                r["hit_status"] = h["status"]
        else:
            r["outcome"] = "unscored"
        rows.append(r)
    inc = [r for r in rows if r["outcome"] in ("TP", "FN")]
    neg = [r for r in rows if r["outcome"] in ("TN", "FP")]
    tp, fn = sum(r["outcome"] == "TP" for r in inc), sum(r["outcome"] == "FN" for r in inc)
    fp, tn = sum(r["outcome"] == "FP" for r in neg), sum(r["outcome"] == "TN" for r in neg)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    cand_total = sum(r["candidates"] for r in inc + neg)
    cand_hit = sum(r.get("hitting_candidates", 0) for r in inc)
    hits = [r for r in inc if r["outcome"] == "TP"]
    conf = defaultdict(Counter)
    for r in inc + neg:
        conf[r["label_type"]][r["pred_type"]] += 1
    summary = {
        "clips_scored": len(inc) + len(neg), "incident_clips": len(inc), "no_incident_clips": len(neg),
        "clip_detection": {"TP": tp, "FN": fn, "FP": fp, "TN": tn, "precision": round(prec, 3), "recall": round(rec, 3),
                           "f1": round(f1, 3), "accuracy": round((tp + tn) / max(len(inc) + len(neg), 1), 3)},
        "retrieval_top1": f"{sum(bool(r.get('top1')) for r in inc)}/{len(inc)}",
        "retrieval_any_rank": f"{tp}/{len(inc)}",
        "candidate_precision": f"{cand_hit}/{cand_total}" + (f" = {cand_hit / cand_total:.2f}" if cand_total else ""),
        "type_accuracy_on_detected": f"{sum(r['pred_type'] == r['label_type'] for r in hits)}/{len(hits)}",
        "type_accuracy_end_to_end": f"{sum(r['pred_type'] == r['label_type'] for r in inc + neg)}/{len(inc) + len(neg)}",
        "mean_abs_time_error_s": round(sum(abs(r["time_error_s"]) for r in hits) / len(hits), 2) if hits else None,
        "mean_participant_recall": round(sum(r["participant_recall"] or 0 for r in hits) / len(hits), 2) if hits else None,
        "confusion_matrix": {t: dict(conf[t]) for t in TYPES if t in conf},
        "false_negatives": [r["clip_id"] for r in inc if r["outcome"] == "FN"],
        "false_positive_clips": [r["clip_id"] for r in neg if r["outcome"] == "FP"],
        "labels": dict(Counter(r["label_status"] for r in rows)),
    }
    return rows, summary


def confusion_table(conf):
    cols = TYPES + ["missed"]
    head = "<tr><th>label \\ predicted</th>" + "".join(f"<th>{c}</th>" for c in cols) + "</tr>"
    body = "".join(f"<tr><th>{t}</th>" + "".join(f"<td>{conf.get(t, {}).get(c, '')}</td>" for c in cols) + "</tr>"
                   for t in TYPES if t in conf)
    return f"<table>{head}{body}</table>"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-proposed", action="store_true")
    ap.add_argument("--ca-dir")
    ap.add_argument("--tag", default="current")
    ap.add_argument("--split", default="dev", help="dev (default) | test | all")
    a = ap.parse_args()
    prop = None
    if a.with_proposed:
        prop = yaml.safe_load((REPO_ROOT / "data" / "labels" / "proposed_changes.yaml").read_text(encoding="utf-8"))
        a.tag = a.tag if a.tag != "current" else "proposed_labels"
    rows, summary = evaluate(REPO_ROOT / a.ca_dir if a.ca_dir else None, prop, None if a.split == "all" else a.split)
    out = REPO_ROOT / "outputs"
    name = "phase3_eval.json" if a.tag == "current" else f"phase3_eval_{a.tag}.json"
    (out / name).write_text(json.dumps({"tolerance_s": TOL, "tag": a.tag, "per_clip": rows, "summary": summary},
                                       indent=1), encoding="utf-8")
    for r in rows:
        print(f"{r['clip_id']:22s} {r['label_type']:15s} {r['outcome']:8s} cands={r['candidates']} "
              + (f"rank={r.get('hit_rank')} type={r.get('pred_type')} dt={r.get('time_error_s')} "
                 f"recall={r.get('participant_recall')} status={r.get('hit_status')}" if r["outcome"] == "TP" else
                 f"pred={r.get('pred_type')}"))
    print(json.dumps(summary, indent=1))
    if a.tag == "current":
        trs = "".join(f"<tr><td><a href='{r['clip_id']}/phase3/report.html'>{html.escape(r['clip_id'])}</a></td>"
                      f"<td>{r['label_type']} ({r['label_status']})</td><td>{r['label_interval']}</td><td>{r['outcome']}</td>"
                      f"<td>{r['candidates']}</td><td>{r.get('hit_rank', '-')}</td><td>{r.get('pred_type', '-')}</td>"
                      f"<td>{r.get('time_error_s', '-')}</td><td>{r.get('participant_recall', '-')}</td></tr>" for r in rows)
        page = f"""<!doctype html><meta charset="utf-8"><title>Phase 3 overview</title>
<style>body{{font-family:system-ui,sans-serif;margin:24px}}table{{border-collapse:collapse;margin-bottom:16px}}
th,td{{border:1px solid #ccc;padding:4px 8px}}</style>
<h1>Phase 3: incident candidates vs reference labels</h1><p>MODEL performance on 12 development clips: descriptive,
optimistic (rules tuned on these clips). Labels are drafts unless marked confirmed; proposed corrections are in
data/labels/LABEL_REVIEW.md. Tolerance +/-{TOL} s. Report: docs/PHASE_3_REPORT.md</p>
<table><tr><th>clip</th><th>label</th><th>interval</th><th>outcome</th><th>candidates</th><th>hit rank</th><th>predicted type</th>
<th>time error s</th><th>participant recall</th></tr>{trs}</table><h2>Confusion matrix (clip level)</h2>
{confusion_table(summary['confusion_matrix'])}<pre>{html.escape(json.dumps(summary, indent=1))}</pre>"""
        (out / "phase3_index.html").write_text(page, encoding="utf-8")
