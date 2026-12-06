"""Consistency check of the Phase 6 reports (run after run_phase6.py). Exit 1 on failure.

The gate as checks: the report contains no new analysis, its claims match the verified JSON exactly, evidence
references survive formatting into the PDF, and only masked images are used.
python scripts/check_phase6.py   -> per clip, writes outputs/phase6_check.json
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from accrecon.config import load_config  # noqa: E402
from accrecon.report_generation import REPORTED, _sha  # noqa: E402
from accrecon.schemas import (ClaimStatus, ContributingFactors, EvidenceSet, FinalReport,  # noqa: E402
                              VerificationSet)
from accrecon.verification import forbidden_type  # noqa: E402


def pdf_text(p: Path) -> str:
    from pypdf import PdfReader
    r = PdfReader(str(p))
    return "\n".join(pg.extract_text() or "" for pg in r.pages), sum(len(pg.images) for pg in r.pages)


def check_clip(out: Path) -> dict:
    res = {}

    def ok(name, cond, detail=""):
        res[name] = {"ok": bool(cond), **({"detail": detail} if detail and not cond else {})}

    missing = [f for f in ("final_report.json", "final_report.pdf") if not (out / f).exists()]
    ok("files_present", not missing, missing)
    if missing:
        return res
    rep = FinalReport.model_validate_json((out / "final_report.json").read_text(encoding="utf-8"))
    vs = VerificationSet.model_validate_json((out / "verification.json").read_text(encoding="utf-8"))
    ev = EvidenceSet.model_validate_json((out / "evidence.json").read_text(encoding="utf-8"))
    cf = ContributingFactors.model_validate_json((out / "contributing_factors.json").read_text(encoding="utf-8"))
    claims = {c.claim_id: c for c in vs.claims}
    evi = {e.evidence_id: e for e in ev.evidence}
    ok("report_up_to_date", all(rep.sources.get(f) == _sha(out / f) for f in rep.sources),
       [f for f in rep.sources if rep.sources[f] != _sha(out / f)])

    reported = [c for w in rep.windows for c in [w.incident] + w.timeline]
    abstain = [c for w in rep.windows for c in w.not_established] + list(rep.windows_not_established)
    bad = [c.claim_id for c in reported + abstain if c.claim_id not in claims or (
        c.text, c.status, c.confidence, c.evidence_ids, c.caveat, c.time_range, c.requires_manual_review) != (
        claims[c.claim_id].claim, claims[c.claim_id].status, claims[c.claim_id].confidence,
        claims[c.claim_id].evidence_ids, claims[c.claim_id].caveat, claims[c.claim_id].time_range,
        claims[c.claim_id].requires_manual_review)]
    ok("claims_copied_verbatim", not bad, bad)
    ok("only_verified_claims_reported", all(c.status in REPORTED for c in reported),
       [c.claim_id for c in reported if c.status not in REPORTED])
    ok("abstentions_are_insufficient_evidence", all(c.status == ClaimStatus.insufficient_evidence for c in abstain))
    seen = [c.claim_id for c in reported + abstain] + rep.omitted_claim_ids
    ok("every_claim_accounted_once", sorted(seen) == sorted(claims), {"missing": sorted(set(claims) - set(seen)),
                                                                     "dup": sorted({x for x in seen if seen.count(x) > 1})})
    ok("unsupported_never_reported", not [c for c in reported + abstain if claims[c.claim_id].status == ClaimStatus.unsupported])
    facs = {f.factor_id: f for f in cf.factors}
    rf = [f for w in rep.windows for f in w.factors]
    ok("factors_copied_verbatim", sorted(f.factor_id for f in rf) == sorted(facs) and all(
        (f.description, f.strength, f.evidence_ids, f.category) == (facs[f.factor_id].description,
                                                                    facs[f.factor_id].strength,
                                                                    facs[f.factor_id].evidence_ids,
                                                                    facs[f.factor_id].category) for f in rf))
    ok("abstention_consistent", rep.abstained == cf.abstained and (not rep.abstained or not rf))
    cited = {e for c in reported + abstain for e in c.evidence_ids} | {e for f in rf for e in f.evidence_ids}
    ok("cited_evidence_exists_and_listed", cited <= set(evi) and cited <= {e.evidence_id for e in rep.evidence},
       sorted(cited - set(evi))[:5])
    ok("evidence_copied_verbatim", all(e == evi.get(e.evidence_id) for e in rep.evidence))
    # summary: fixed templates only; any quoted statement must be a verified claim it references
    bad = []
    for s in rep.executive_summary:
        for q in re.findall(r'"([^"]+)"', s.text):
            if not any(claims[c].claim == q for c in s.claim_ids if c in claims):
                bad.append(s.text[:60])
        if any(c not in claims for c in s.claim_ids) or any(f not in facs for f in s.factor_ids):
            bad.append(s.text[:60])
    ok("summary_quotes_only_verified_claims", not bad, bad)
    ok("no_forbidden_content_in_findings",
       not [x for x in [c.text for c in reported] + [f.description for f in rf] if forbidden_type(x)])
    # plain-language section: every sentence cites reported items only, quotes only their verbatim text, carries
    # exactly their evidence; the AI summary must pass the same checks as when it was accepted
    pl = rep.plain_language
    bad = []
    if pl is not None:
        known_c = {c.claim_id: c for c in reported + abstain}
        known_f = {f.factor_id: f for f in rf}
        for s in pl.what_happened + pl.not_confirmed + pl.factors + pl.ai_summary:
            cits = s.claim_ids + s.factor_ids
            if not cits or any(c not in known_c for c in s.claim_ids) or any(f not in known_f for f in s.factor_ids):
                bad.append(s.text[:60])
                continue
            for q in re.findall(r'"([^"]+)"', s.text):
                if not any(known_c[c].text == q for c in s.claim_ids):
                    bad.append(s.text[:60])
            ev = {e for c in s.claim_ids for e in known_c[c].evidence_ids} | {e for f in s.factor_ids
                                                                              for e in known_f[f].evidence_ids}
            if set(s.evidence_ids) != ev:
                bad.append(s.text[:60])
        if pl.ai_summary:
            from accrecon.llm_summary import validate
            _, problems = validate([{"text": s.text, "cites": s.claim_ids + s.factor_ids} for s in pl.ai_summary], rep)
            bad += problems
    ok("plain_language_cites_only_reported_items", not bad, bad[:5])
    ok("images_masked_and_cited", all(i.file.startswith("phase4/packages/") and i.evidence_id in cited
                                      and (out / i.file).exists() for i in rep.images))
    text, n_img = pdf_text(out / "final_report.pdf")
    flat_all = re.sub(r"\s+", " ", text)
    # IDs and verbatim statements are checked in the DETAILED part only (from 'Clip and metadata' on): the
    # plain-language section before it quotes statements too and must not hide one missing from the findings
    flat = flat_all.split("Clip and metadata", 1)[-1]
    ok("pdf_has_plain_language_section", rep.plain_language is None or "In plain words" in flat_all)
    ids = [c.claim_id for c in reported + abstain] + [f.factor_id for f in rf] + sorted(cited)
    miss = [i for i in ids if not re.search(rf"\b{i}\b", flat)]
    ok("pdf_contains_every_claim_factor_and_evidence_id", not miss, miss[:8])
    norm = lambda s: re.sub(r"[^a-z0-9]+", "", s.lower())       # table wrapping changes whitespace only
    flat_n = norm(flat)
    miss = [c.claim_id for c in reported + abstain if norm(c.text) not in flat_n] +            [f.factor_id for f in rf if norm(f.description) not in flat_n]
    ok("pdf_contains_every_statement_verbatim", not miss, miss[:8])
    ok("pdf_has_disclaimer_and_images", "not a legal" in flat and n_img >= len(rep.images), f"{n_img} images")
    return res


if __name__ == "__main__":
    cfg = load_config()
    out_root = ROOT / cfg.project.output_dir
    report, failed = {}, 0
    for d in sorted(p for p in out_root.iterdir() if p.is_dir() and not p.name.startswith("_")
                    and (p / "verification.json").exists()):
        res = check_clip(d)
        bad = [k for k, v in res.items() if not v["ok"]]
        failed += bool(bad)
        report[d.name] = res
        print(f"{d.name:40s} {'OK' if not bad else 'FAIL ' + ', '.join(bad)}"
              + "".join(f"\n    {k}: {res[k].get('detail')}" for k in bad), flush=True)
    (out_root / "phase6_check.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"{len(report) - failed}/{len(report)} clips pass all {max(len(v) for v in report.values())} checks")
    sys.exit(1 if failed else 0)
