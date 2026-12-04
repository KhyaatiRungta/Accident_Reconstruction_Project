"""Phase 5 runner: evidence index, claim verification and contributing factors for one clip.

Writes (per clip):
  evidence.json               EvidenceSet: Phase 3 signals, track measurements, cited masked frames, video quality,
                              and the VLM's statements (type 'vlm_observation': weak, never self-supporting)
  verification.json           VerificationSet: every claim with status, confidence, evidence, contradictions, checks
  contributing_factors.json   ContributingFactors (or an explicit abstention)
  phase5/report.html          the three files as one readable page
Runs locally (CPU only); needs Phase 1-4 outputs.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

from .factors import analyse_factors
from .schemas import ClaimStatus, CollisionAnalysis, EvidenceSet, VerificationSet
from .verification import load_context, verify_clip

STATUS_COLOUR = {"supported": "#1b7f3b", "partially_supported": "#9a6b00", "unsupported": "#b3261e",
                 "insufficient_evidence": "#666", "requires_manual_review": "#6b3fa0"}


def limitations_for(ctx, ca: CollisionAnalysis) -> list[str]:
    lim = [f"Footage frozen (repeated frames) {a:.2f}-{b:.2f} s: events there are not visible." for a, b in ctx.frozen]
    if ctx.moving_camera:
        lim.append("Moving camera (pan/zoom): motion is camera-compensated approximately; all findings need review.")
    if ctx.frame_size[1] < 400:
        lim.append(f"Low resolution ({ctx.frame_size[0]}x{ctx.frame_size[1]}): small road users and contact details "
                   f"may be missed.")
    for c in ca.candidates:
        t = [s.timestamp_seconds for s in c.signals if s.name == "contact"]
        if t and min(t) < 1.0:
            lim.append(f"Candidate #{c.rank}: less than 1 s of footage before the contact: pre-event behaviour is "
                       f"barely visible.")
    lim.append("Single camera viewpoint, image-space measurements only: no speeds, distances or causes are measured.")
    return lim


def run_phase5(out: Path, cfg, log=print) -> dict:
    ctx = load_context(out, cfg)
    ca = CollisionAnalysis.model_validate_json((out / "collision_analysis.json").read_text(encoding="utf-8"))
    reg, claims, info = verify_clip(out, cfg, ctx)
    lim = limitations_for(ctx, ca)
    cf = analyse_factors(out.name, reg, ctx, ca, claims, info, lim)
    ev = EvidenceSet(clip_id=out.name, evidence=reg.records)
    vs = VerificationSet(clip_id=out.name, claims=claims, limitations=lim,
                         note=None if ca.candidates else "Phase 3 found no candidate window: there is nothing to verify.")
    (out / "evidence.json").write_text(ev.model_dump_json(indent=1), encoding="utf-8")
    (out / "verification.json").write_text(vs.model_dump_json(indent=1), encoding="utf-8")
    (out / "contributing_factors.json").write_text(cf.model_dump_json(indent=1), encoding="utf-8")
    (out / "phase5").mkdir(exist_ok=True)
    write_report(out, ev, vs, cf)
    counts = {}
    for c in claims:
        counts[c.status.value] = counts.get(c.status.value, 0) + 1
    summary = {"clip_id": out.name, "evidence": len(reg.records), "claims": len(claims), "status_counts": counts,
               "factors": len(cf.factors), "abstained": cf.abstained, "abstention_reason": cf.abstention_reason}
    (out / "phase5" / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    log(f"[{out.name}] {len(reg.records)} evidence, {len(claims)} claims {counts}, {len(cf.factors)} factors"
        + (f", abstained: {cf.abstention_reason}" if cf.abstained else ""))
    return summary


def _esc(x) -> str:
    return html.escape(str(x))


def write_report(out: Path, ev: EvidenceSet, vs: VerificationSet, cf) -> None:
    evi = {e.evidence_id: e for e in ev.evidence}

    def cite(ids):
        return " ".join(f"<span title='{_esc(evi[i].observation) if i in evi else 'MISSING'}' class=e>{_esc(i)}</span>"
                        for i in ids)
    rows = []
    for c in vs.claims:
        col = STATUS_COLOUR[c.status.value]
        rows.append(f"<tr><td>{c.claim_id}</td><td>{c.candidate_rank or ''}</td><td>{_esc(c.source)}</td>"
                    f"<td>{_esc(c.claim_type)}</td><td>{_esc(c.claim)}</td>"
                    f"<td>{c.time_range[0]:.2f}-{c.time_range[1]:.2f}</td><td>{_esc(' '.join(c.track_ids))}</td>"
                    f"<td style='color:{col};font-weight:600'>{c.status.value}{' ⚑' if c.requires_manual_review else ''}"
                    f"</td><td>{c.confidence.value}</td><td>{cite(c.evidence_ids)}</td>"
                    f"<td>{cite(c.contradicting_evidence_ids)}</td><td>{_esc(c.caveat)}<details><summary>checks</summary>"
                    f"{'<br>'.join(_esc(x) for x in c.checks)}</details></td></tr>")
    frows = "".join(f"<tr><td>{f.factor_id}</td><td>{f.candidate_rank}</td><td>{_esc(f.category)}</td>"
                    f"<td>{_esc(f.description)}</td><td>{f.strength.value}{' ⚑' if f.requires_manual_review else ''}</td>"
                    f"<td>{cite(f.evidence_ids)}</td><td>{'<br>'.join(_esc(a) for a in f.alternative_interpretations)}</td>"
                    f"</tr>" for f in cf.factors)
    erows = "".join(f"<tr><td>{e.evidence_id}</td><td>{e.type}</td><td>{_esc(e.measure or '')}</td>"
                    f"<td>{e.timestamp_seconds:.2f}</td><td>{_esc(' '.join(e.track_ids))}</td><td>{_esc(e.observation)}</td>"
                    f"</tr>" for e in ev.evidence)
    page = f"""<!doctype html><meta charset="utf-8"><title>Phase 5 {_esc(out.name)}</title>
<style>body{{font-family:system-ui,sans-serif;margin:20px;max-width:1700px}}table{{border-collapse:collapse;font-size:13px}}
td,th{{border:1px solid #ccc;padding:3px 6px;vertical-align:top}}.e{{background:#eef;padding:0 3px;margin:1px;
display:inline-block;cursor:help}}details{{font-size:11px;color:#555}}</style>
<h1>Phase 5: verification and contributing factors — {_esc(out.name)}</h1>
<p>Statuses come from deterministic checks against computer-vision evidence (hover an evidence ID to read it).
VLM statements are weak evidence and never support themselves. ⚑ = requires manual review.
Not a legal or causal finding.</p>
<h2>Limitations</h2><ul>{''.join(f'<li>{_esc(x)}</li>' for x in vs.limitations)}</ul>
<h2>Contributing factors</h2>{('<p><b>Abstained:</b> ' + _esc(cf.abstention_reason) + '</p>') if cf.abstained else ''}
<table><tr><th>id</th><th>window</th><th>category</th><th>description</th><th>strength</th><th>evidence</th>
<th>alternative interpretations</th></tr>{frows}</table><p><i>{_esc(cf.factors[0].caveat) if cf.factors else ''}</i></p>
<h2>Claims ({len(vs.claims)})</h2>{('<p>' + _esc(vs.note) + '</p>') if vs.note else ''}
<table><tr><th>id</th><th>window</th><th>source</th><th>type</th><th>claim</th><th>time (s)</th><th>IDs</th>
<th>status</th><th>confidence</th><th>evidence</th><th>contradicted by</th><th>caveat / checks</th></tr>{''.join(rows)}</table>
<h2>Evidence index ({len(ev.evidence)})</h2><table><tr><th>id</th><th>type</th><th>measure</th><th>t (s)</th><th>IDs</th>
<th>observation</th></tr>{erows}</table>"""
    (out / "phase5" / "report.html").write_text(page, encoding="utf-8")


def index_page(out_root: Path) -> None:
    rows = []
    for d in sorted(p for p in out_root.iterdir() if p.is_dir() and (p / "phase5" / "summary.json").exists()):
        s = json.loads((d / "phase5" / "summary.json").read_text(encoding="utf-8"))
        sc = s["status_counts"]
        rows.append(f"<tr><td><a href='{d.name}/phase5/report.html'>{d.name}</a></td><td>{s['claims']}</td>"
                    + "".join(f"<td>{sc.get(k, 0)}</td>" for k in STATUS_COLOUR)
                    + f"<td>{s['factors']}</td><td>{_esc(s['abstention_reason'] or '')}</td></tr>")
    page = ("<!doctype html><meta charset='utf-8'><title>Phase 5 overview</title><style>body{font-family:system-ui;"
            "margin:24px}td,th{border:1px solid #ccc;padding:4px 8px}table{border-collapse:collapse}</style>"
            "<h1>Phase 5: verification overview</h1><p><a href='phase5_claim_tests.html'>Claim test table</a></p>"
            "<table><tr><th>clip</th><th>claims</th>" + "".join(f"<th>{k}</th>" for k in STATUS_COLOUR)
            + "<th>factors</th><th>abstention</th></tr>" + "".join(rows) + "</table>")
    (out_root / "phase5_index.html").write_text(page, encoding="utf-8")


__all__ = ["run_phase5", "index_page", "ClaimStatus"]
