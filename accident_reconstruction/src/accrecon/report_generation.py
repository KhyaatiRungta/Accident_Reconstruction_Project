"""Phase 6: final report (PROJECT_CONTEXT 6.12). final_report.json first, then the PDF rendered ONLY from it.

The report never re-analyses the video and never words a finding itself:
  * claims are copied verbatim from verification.json (text, status, confidence, evidence IDs, caveat);
  * supported / partially supported / review claims are reported; insufficient-evidence claims are listed as explicit
    abstentions ("not established"); unsupported claims (and duplicates) are omitted and only their IDs are listed;
  * factors are copied from contributing_factors.json; the executive summary is built from fixed templates that
    quote verified claims and factors by ID;
  * images are the masked evidence frames (Phase 4 packages) that verified claims cite.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from .schemas import (ClaimRecord, ClaimStatus, CollisionAnalysis, ContributingFactors, EvidenceSet, FinalReport,
                      InputMetadata, ReconstructionSet, ReportClaim, ReportFactor, ReportImage, ReportWindow,
                      SummaryLine, VerificationSet)

DISCLAIMER = (
    "Research prototype output, not a legal or expert finding. The report describes what the footage appears to "
    "show, based on automatic detection, tracking and a vision-language model, checked against computer-vision "
    "evidence. It does not determine fault, liability, intent, exact speed, or injury, and a statement marked "
    "'supported' is consistent with the evidence, not proven. A human reviewer is responsible for any conclusion.")
REPORTED = (ClaimStatus.supported, ClaimStatus.partially_supported, ClaimStatus.requires_manual_review)
STATUS_TEXT = {"supported": "supported by the evidence", "partially_supported": "partially supported",
               "requires_manual_review": "needs manual review (reason in the caveat)",
               "insufficient_evidence": "not established (insufficient evidence)", "unsupported": "unsupported"}
MAX_IMAGES_PER_WINDOW = 4


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ""


def _rc(c: ClaimRecord) -> ReportClaim:
    return ReportClaim(claim_id=c.claim_id, text=c.claim, claim_type=c.claim_type, source=c.source, status=c.status,
                       confidence=c.confidence, time_range=c.time_range, track_ids=list(c.track_ids),
                       evidence_ids=list(c.evidence_ids), caveat=c.caveat, requires_manual_review=c.requires_manual_review)


def build_final_report(out: Path) -> FinalReport:
    vs = VerificationSet.model_validate_json((out / "verification.json").read_text(encoding="utf-8"))
    ev = EvidenceSet.model_validate_json((out / "evidence.json").read_text(encoding="utf-8"))
    cf = ContributingFactors.model_validate_json((out / "contributing_factors.json").read_text(encoding="utf-8"))
    ca = CollisionAnalysis.model_validate_json((out / "collision_analysis.json").read_text(encoding="utf-8"))
    meta = InputMetadata.model_validate_json((out / "input_metadata.json").read_text(encoding="utf-8"))
    evi = {e.evidence_id: e for e in ev.evidence}

    video = {}
    pp = out / "phase0" / "video_properties.json"
    if pp.exists():
        p = json.loads(pp.read_text(encoding="utf-8"))
        video = {k: p.get(k) for k in ("fps", "frame_count", "width", "height", "duration_seconds")}
    models = {}
    if (out / "reconstruction.json").exists():
        rs = ReconstructionSet.model_validate_json((out / "reconstruction.json").read_text(encoding="utf-8"))
        if rs.reconstructions:
            r0 = rs.reconstructions[0]
            models = {"vlm": r0.model_repo, "vlm_revision": r0.model_revision, "prompt_version": r0.prompt_version}
        elif rs.note:
            models = {"vlm": None, "note": rs.note}

    by_rank: dict[int, list[ClaimRecord]] = {}
    for c in vs.claims:
        by_rank.setdefault(c.candidate_rank or 0, []).append(c)
    windows, not_est, omitted, images = [], [], [], []
    for cand in ca.candidates:
        claims = by_rank.get(cand.rank, [])
        inc = next((c for c in claims if c.source == "rule"), None)
        if inc is None:
            continue
        vlm = [c for c in claims if c.source == "vlm"]
        omitted += [c.claim_id for c in vlm if c.status == ClaimStatus.unsupported]
        if inc.status not in REPORTED:
            (not_est if inc.status == ClaimStatus.insufficient_evidence else omitted).append(
                _rc(inc) if inc.status == ClaimStatus.insufficient_evidence else inc.claim_id)
            # its VLM statements are reported only through the window they belong to: none here
            omitted += [c.claim_id for c in vlm if c.status != ClaimStatus.unsupported]
            continue
        tl = sorted((c for c in vlm if c.status in REPORTED), key=lambda c: (c.time_range or (0, 0))[0])
        ne = [c for c in vlm if c.status == ClaimStatus.insufficient_evidence]
        facs = [ReportFactor(**f.model_dump(include={"factor_id", "category", "description", "strength", "evidence_ids",
                                                     "alternative_interpretations", "caveat", "requires_manual_review"}))
                for f in cf.factors if f.candidate_rank == cand.rank]
        windows.append(ReportWindow(rank=cand.rank, incident_type=cand.incident_type, interval=cand.interval,
                                    participants=cand.participants, incident=_rc(inc), timeline=[_rc(c) for c in tl],
                                    not_established=[_rc(c) for c in ne], factors=facs))
        frames = []
        for c in [inc] + tl:
            for e in c.evidence_ids:
                r = evi.get(e)
                if r is not None and r.type == "frame_observation" and r.artifact and e not in frames:
                    frames.append(e)
        frames.sort(key=lambda e: evi[e].timestamp_seconds)
        if len(frames) > MAX_IMAGES_PER_WINDOW:   # spread over the window
            step = (len(frames) - 1) / (MAX_IMAGES_PER_WINDOW - 1)
            frames = [frames[round(i * step)] for i in range(MAX_IMAGES_PER_WINDOW)]
        for e in frames:
            r = evi[e]
            images.append(ReportImage(evidence_id=e, file=r.artifact,
                                      caption=f"{e}: window #{cand.rank}, masked frame {r.frame_id} at "
                                              f"{r.timestamp_seconds:.2f} s, tracks {', '.join(r.track_ids) or 'none'}"))
    omitted = list(dict.fromkeys(omitted))
    # windows stay in Phase 3 rank order: re-ordering by verdict was tried and rejected, because it promoted a known
    # false verification (000351 #2) above the real event awaiting review; the report adds no ranking of its own

    summary = []
    if not ca.candidates:
        summary.append(SummaryLine(text="No incident candidate was found in this clip. No reconstruction or "
                                        "contributing factors are reported."))
    for w in windows:
        i = w.incident
        summary.append(SummaryLine(
            text=f"Window #{w.rank} ({w.interval[0]:.2f}-{w.interval[1]:.2f} s): \"{i.text}\" ({i.claim_id}): "
                 f"{STATUS_TEXT[i.status.value]}, confidence {i.confidence.value}.", claim_ids=[i.claim_id]))
        if w.timeline:
            summary.append(SummaryLine(text=f"Window #{w.rank}: {len(w.timeline)} reconstructed event statement(s) are "
                                            f"reported ({', '.join(c.claim_id for c in w.timeline)}).",
                                       claim_ids=[c.claim_id for c in w.timeline]))
    for c in not_est:
        summary.append(SummaryLine(text=f"Window #{next((x.rank for x in ca.candidates if any(y.claim_id == c.claim_id for y in by_rank.get(x.rank, []))), '?')}: "
                                        f"\"{c.text}\" ({c.claim_id}) is not established: the evidence is insufficient.",
                                   claim_ids=[c.claim_id]))
    if cf.factors:
        summary.append(SummaryLine(text=f"{len(cf.factors)} possible contributing factor(s) are listed "
                                        f"({', '.join(f.factor_id for f in cf.factors)}); none is a cause or a legal "
                                        f"finding.", factor_ids=[f.factor_id for f in cf.factors]))
    else:
        summary.append(SummaryLine(text=f"No contributing factors are named: {cf.abstention_reason}"))
    flags = [f"{c.claim_id}: {c.text}" for w in windows for c in [w.incident] + w.timeline if c.requires_manual_review]
    flags += [f"{f.factor_id}: {f.description}" for w in windows for f in w.factors if f.requires_manual_review]
    if flags:
        summary.append(SummaryLine(text=f"{len(flags)} item(s) require manual review (see 'Verification flags')."))

    cited = []
    for w in windows:
        for c in [w.incident] + w.timeline + w.not_established:
            cited += c.evidence_ids
        for f in w.factors:
            cited += f.evidence_ids
    for c in not_est:
        cited += c.evidence_ids
    cited = list(dict.fromkeys(cited))
    return FinalReport(
        clip_id=out.name, generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), metadata=meta,
        video=video, models=models, executive_summary=summary, windows=windows, windows_not_established=not_est,
        abstained=cf.abstained, abstention_reason=cf.abstention_reason, limitations=list(vs.limitations or cf.limitations),
        review_flags=flags, omitted_claim_ids=omitted, evidence=[evi[e] for e in cited if e in evi], images=images,
        sources={f: _sha(out / f) for f in ("verification.json", "evidence.json", "contributing_factors.json",
                                             "collision_analysis.json", "input_metadata.json")},
        disclaimer=DISCLAIMER)


# ------------------------------------------------------------------ PDF (rendered from final_report.json only)
def render_pdf(report: FinalReport, out: Path, pdf_path: Path | None = None) -> Path:
    from xml.sax.saxutils import escape

    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                    TableStyle)

    pdf_path = pdf_path or out / "final_report.pdf"
    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9, leading=11.5)
    small = ParagraphStyle("s", parent=body, fontSize=7.5, leading=9.5)
    h1, h2, h3 = ss["Title"], ss["Heading2"], ss["Heading3"]
    e = lambda x: escape(str(x if x is not None else "—"))
    P = lambda x, st=body: Paragraph(e(x), st)
    colour = {"supported": "#1b7f3b", "partially_supported": "#9a6b00", "requires_manual_review": "#6b3fa0",
              "insufficient_evidence": "#555555"}

    def status(c):
        return Paragraph(f"<font color='{colour.get(c.status.value, '#000')}'><b>{e(STATUS_TEXT[c.status.value])}</b>"
                         f"</font>{' &#9873;' if c.requires_manual_review else ''}", small)

    def grid(rows, widths, header=True):
        t = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
        t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eeeeee") if header else colors.white),
                               ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]))
        return t

    def claims_table(cs):
        rows = [[P("ID", small), P("time (s)", small), P("statement (verbatim)", small), P("status / confidence", small),
                 P("evidence", small), P("caveat", small)]]
        for c in cs:
            tr = f"{c.time_range[0]:.2f}-{c.time_range[1]:.2f}" if c.time_range else ""
            rows.append([P(c.claim_id, small), P(tr, small), P(c.text, small),
                         [status(c), P(c.confidence.value, small)], P(" ".join(c.evidence_ids), small), P(c.caveat, small)])
        return grid(rows, [12 * mm, 18 * mm, 48 * mm, 28 * mm, 26 * mm, 50 * mm])

    st = [Paragraph(f"Incident reconstruction report: {e(report.clip_id)}", h1),
          Paragraph(f"<i>{e(report.disclaimer)}</i>", small), Spacer(1, 4 * mm)]
    pl = report.plain_language
    if pl is not None:
        from .plain_language import cite
        big = ParagraphStyle("big", parent=body, fontSize=10.5, leading=14)
        cit = lambda s: f" <font size='7' color='#555555'>{e(cite(s))}</font>"
        st += [Paragraph("In plain words", h2), Paragraph(f"<b>{e(pl.headline)}</b>", big)]
        if pl.ai_summary:
            st += [Paragraph("Short summary", h3)]
            st += [Paragraph(e(s.text) + cit(s), big) for s in pl.ai_summary]
            st += [Paragraph(f"<i>{e(pl.ai_summary_source)}. The detailed findings below are the authoritative "
                             f"version.</i>", small)]
        if pl.what_happened:
            st += [Paragraph("What the video appears to show", h3)]
            st += [Paragraph("&bull; " + e(s.text) + cit(s), body) for s in pl.what_happened]
        if pl.not_confirmed:
            st += [Paragraph("What the video does not confirm", h3)]
            st += [Paragraph("&bull; " + e(s.text) + cit(s), body) for s in pl.not_confirmed]
        if pl.factors:
            st += [Paragraph("Things that may have played a part (not causes, not blame)", h3)]
            st += [Paragraph("&bull; " + e(s.text) + cit(s), body) for s in pl.factors]
        st += [Paragraph("What this report cannot tell you", h3)]
        st += [Paragraph("&bull; " + e(x), body) for x in pl.cannot_tell]
        st += [Paragraph("How sure is \"sure\"?", h3)] + [Paragraph("&bull; " + e(x), small) for x in pl.certainty_legend]
        st += [Paragraph("Words used in this report", h3),
               grid([[P(k, small), P(v, small)] for k, v in pl.glossary.items()], [50 * mm, 132 * mm], header=False),
               Paragraph("<i>The IDs in square brackets point to the detailed findings and the evidence index later "
                         "in this report, where each item is listed with its time and the video frames it rests "
                         "on.</i>", small),
               PageBreak()]
    m = report.metadata
    rows = [[P("clip"), P(report.clip_id)], [P("source video"), P(m.source_video)],
            [P("date / time (metadata, not evidence)"), P(m.incident_datetime)], [P("camera"), P(m.camera_id)],
            [P("location"), P(m.location_description)], [P("notes"), P(m.notes)],
            [P("video"), P(", ".join(f"{k} {v}" for k, v in report.video.items()) if report.video else None)],
            [P("models"), P(", ".join(f"{k} {v}" for k, v in report.models.items()) if report.models else None)],
            [P("generated"), P(report.generated_at)]]
    st += [Paragraph("Clip and metadata", h2), grid(rows, [50 * mm, 132 * mm], header=False)]
    st += [Paragraph("Executive summary", h2)] + [Paragraph("&bull; " + e(s.text), body) for s in report.executive_summary]
    imgs = {i.evidence_id: i for i in report.images}
    for w in report.windows:
        st += [PageBreak(), Paragraph(f"Window #{w.rank}: {e(w.incident_type.value)}, {w.interval[0]:.2f}-"
                                      f"{w.interval[1]:.2f} s", h2),
               P("Participants (track IDs are clip-local labels, not identities): "
                 + ", ".join(f"{p.id} ({p.role.value})" for p in w.participants)),
               Paragraph("Incident claim", h3), claims_table([w.incident])]
        if w.timeline:
            st += [Paragraph("Event timeline (verified statements, in time order)", h3), claims_table(w.timeline)]
        if w.not_established:
            st += [Paragraph("Not established (insufficient evidence: the system abstains)", h3),
                   claims_table(w.not_established)]
        wi = [imgs[x] for x in imgs if any(x in c.evidence_ids for c in [w.incident] + w.timeline)]
        if wi:
            cells = []
            for im in wi:
                p = out / im.file
                if p.exists():
                    cells.append([Image(str(p), width=85 * mm, height=85 * mm, kind="proportional"),
                                  Paragraph(e(im.caption), small)])
            if cells:
                rows = [cells[i:i + 2] for i in range(0, len(cells), 2)]
                rows = [r + [""] * (2 - len(r)) for r in rows]
                st += [Paragraph("Visual evidence (privacy-masked frames)", h3),
                       grid(rows, [91 * mm, 91 * mm], header=False)]
        if w.factors:
            rows = [[P("ID", small), P("category", small), P("possible contributing factor", small), P("strength", small),
                     P("evidence", small), P("alternative interpretations", small)]]
            for f in w.factors:
                rows.append([P(f.factor_id, small), P(f.category, small), P(f.description, small),
                             P(f.strength.value + (" ⚑" if f.requires_manual_review else ""), small),
                             P(" ".join(f.evidence_ids), small), P("; ".join(f.alternative_interpretations), small)])
            st += [Paragraph("Potential contributing factors", h3), grid(rows, [10 * mm, 30 * mm, 50 * mm, 18 * mm,
                                                                                22 * mm, 52 * mm]),
                   Paragraph(f"<i>{e(w.factors[0].caveat)}</i>", small)]
    if report.windows_not_established:
        st += [Paragraph("Candidate windows not established", h2), claims_table(report.windows_not_established)]
    if report.abstained:
        st += [Paragraph("Contributing factors", h2), P(f"No contributing factors are named: {report.abstention_reason}")]
    st += [PageBreak(), Paragraph("Confidence and limitations", h2)] + [Paragraph("&bull; " + e(x), body)
                                                                         for x in report.limitations]
    st += [Paragraph("Verification flags (manual review)", h2)] + (
        [Paragraph("&#9873; " + e(x), body) for x in report.review_flags] or [P("None.")])
    st += [P(f"Statements left out because the evidence contradicts or does not support them, or because they repeat "
             f"another statement: {', '.join(report.omitted_claim_ids) or 'none'} (details in verification.json).")]
    if report.evidence:
        rows = [[P("ID", small), P("type", small), P("t (s)", small), P("tracks", small), P("observation", small)]]
        for r in sorted(report.evidence, key=lambda r: int(r.evidence_id[1:])):
            rows.append([P(r.evidence_id, small), P(r.type, small), P(f"{r.timestamp_seconds:.2f}", small),
                         P(" ".join(r.track_ids), small), P(r.observation, small)])
        st += [Paragraph("Evidence index (every evidence ID cited above)", h2),
               grid(rows, [13 * mm, 27 * mm, 12 * mm, 22 * mm, 108 * mm])]
    st += [Spacer(1, 4 * mm), KeepTogether([Paragraph("Disclaimer", h2), P(report.disclaimer),
           P("Sources (SHA-256): " + "; ".join(f"{k} {v[:12]}" for k, v in report.sources.items()), small)])]

    def footer(canvas, doc):
        canvas.setFont("Helvetica", 7)
        canvas.drawString(15 * mm, 8 * mm, f"{report.clip_id}  |  research prototype, not a legal finding  |  "
                                           f"page {doc.page}")
    SimpleDocTemplate(str(pdf_path), pagesize=A4, leftMargin=14 * mm, rightMargin=14 * mm, topMargin=14 * mm,
                      bottomMargin=14 * mm, title=f"Incident reconstruction report {report.clip_id}",
                      author="accrecon pipeline").build(st, onFirstPage=footer, onLaterPages=footer)
    return pdf_path


def add_plain_language(rep: FinalReport, out: Path, opts: dict | None, log=print) -> FinalReport:
    """Plain-language section (templates) + the optional checked AI summary. Changes nothing else in the report."""
    from .llm_summary import ai_summary
    from .plain_language import build_plain_language
    if opts is None:
        from .config import load_config
        opts = (load_config().report or {}).get("plain_language", {})
    if not opts.get("enabled", True):
        return rep
    pl = build_plain_language(rep)
    sents, source, note = ai_summary(rep, out, opts.get("ai_summary", {}), log=log)
    pl.ai_summary, pl.ai_summary_source, pl.ai_note = sents, source, note
    rep.plain_language = pl
    return rep


def run_phase6(out: Path, log=print, plain_opts: dict | None = None) -> FinalReport:
    rep = add_plain_language(build_final_report(out), out, plain_opts, log)
    (out / "final_report.json").write_text(rep.model_dump_json(indent=1), encoding="utf-8")
    # the PDF is rendered from the file just written (the JSON is the source of truth)
    rep2 = FinalReport.model_validate_json((out / "final_report.json").read_text(encoding="utf-8"))
    render_pdf(rep2, out)
    log(f"[{out.name}] final report: {len(rep2.windows)} window(s), "
        f"{sum(len(w.timeline) for w in rep2.windows)} timeline statement(s), {len(rep2.images)} image(s), "
        f"{len(rep2.omitted_claim_ids)} omitted, {'abstained' if rep2.abstained else f'{sum(len(w.factors) for w in rep2.windows)} factor(s)'}")
    return rep2
