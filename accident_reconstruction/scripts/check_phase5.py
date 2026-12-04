"""Consistency check of all Phase 5 outputs (run after run_phase5.py). Exit 1 on failure.

The gate as checks: an unsupported statement can never appear as a verified finding, factors are evidence-backed
possibilities, and clips without an incident abstain.
python scripts/check_phase5.py   -> prints per-clip results, writes outputs/phase5_check.json
"""
import json
import sys

from accrecon.config import REPO_ROOT, load_config
from accrecon.factors import ALLOWED
from accrecon.manifest import load_manifest
from accrecon.schemas import (ClaimStatus, CollisionAnalysis, Confidence, ContributingFactors, EvidenceSet,
                              ReconstructionSet, VerificationSet)
from accrecon.verification import forbidden_type

VERIFIED = (ClaimStatus.supported, ClaimStatus.partially_supported)
CV_TYPES = ("signal", "track_measurement")


def check_clip(out):
    res = {}

    def ok(name, cond, detail=""):
        res[name] = {"ok": bool(cond), **({"detail": detail} if detail and not cond else {})}

    need = ["evidence.json", "verification.json", "contributing_factors.json", "phase5/report.html"]
    missing = [f for f in need if not (out / f).exists()]
    ok("files_present", not missing, missing)
    if missing:
        return res
    ev = EvidenceSet.model_validate_json((out / "evidence.json").read_text(encoding="utf-8"))
    vs = VerificationSet.model_validate_json((out / "verification.json").read_text(encoding="utf-8"))
    cf = ContributingFactors.model_validate_json((out / "contributing_factors.json").read_text(encoding="utf-8"))
    ca = CollisionAnalysis.model_validate_json((out / "collision_analysis.json").read_text(encoding="utf-8"))
    rs = ReconstructionSet.model_validate_json((out / "reconstruction.json").read_text(encoding="utf-8")) \
        if (out / "reconstruction.json").exists() else None
    ok("schemas_and_clip_ids", ev.clip_id == vs.clip_id == cf.clip_id == out.name)
    evi = {e.evidence_id: e for e in ev.evidence}
    ok("evidence_ids_unique", len(evi) == len(ev.evidence))
    cited = [i for c in vs.claims for i in c.evidence_ids + c.contradicting_evidence_ids] + \
            [i for f in cf.factors for i in f.evidence_ids]
    ok("all_cited_evidence_exists", all(i in evi for i in cited), [i for i in cited if i not in evi][:5])
    with open(out / "frame_index.csv", encoding="utf-8") as f:
        clip_s = max(float(line.split(",")[1]) for line in list(f)[1:])
    ok("evidence_times_inside_video", all(0 <= e.timestamp_seconds <= clip_s + 0.05 for e in ev.evidence))
    ok("one_rule_claim_per_candidate",
       sorted(c.candidate_rank for c in vs.claims if c.source == "rule") == sorted(c.rank for c in ca.candidates))
    n_events = sum(len(r.events) for r in rs.reconstructions) if rs else 0
    ok("one_claim_per_vlm_event", sum(c.source == "vlm" for c in vs.claims) == n_events,
       f"{sum(c.source == 'vlm' for c in vs.claims)} vs {n_events}")
    bad = [c.claim_id for c in vs.claims if c.status in VERIFIED and forbidden_type(c.claim)]
    ok("no_forbidden_claim_verified", not bad, bad)
    bad = [c.claim_id for c in vs.claims if c.status == ClaimStatus.supported
           and not any(evi[i].type in CV_TYPES for i in c.evidence_ids if i in evi)]
    ok("supported_needs_cv_evidence", not bad, bad)
    bad = [c.claim_id for c in vs.claims if c.status in VERIFIED
           and all(evi[i].type == "vlm_observation" for i in c.evidence_ids if i in evi)]
    ok("vlm_never_supports_itself", not bad, bad)
    bad = [c.claim_id for c in vs.claims if c.source == "vlm" and c.confidence == Confidence.Strong]
    ok("vlm_wording_never_strong", not bad, bad)
    bad = [c.claim_id for c in vs.claims if c.status not in VERIFIED and c.status != ClaimStatus.requires_manual_review
           and c.confidence != Confidence.Insufficient]
    ok("rejected_claims_have_no_confidence", not bad, bad)
    bad = [c.claim_id for c in vs.claims if c.status == ClaimStatus.requires_manual_review and not c.requires_manual_review]
    ok("review_flag_consistent", not bad, bad)
    bad = [f.factor_id for f in cf.factors if f.category not in ALLOWED or forbidden_type(f.description)
           or not f.evidence_ids or f.strength == Confidence.Strong or not f.alternative_interpretations
           or not any(evi[i].type in CV_TYPES for i in f.evidence_ids if i in evi)]
    ok("factors_are_evidence_backed_possibilities", not bad, bad)
    by_id = {c.claim_id: c for c in vs.claims}
    bad = [f.factor_id for f in cf.factors if f.claim_id not in by_id or by_id[f.claim_id].status not in VERIFIED]
    ok("factors_only_for_verified_incidents", not bad, bad)
    ok("abstention_consistent", (cf.abstained == (not cf.factors)) and (cf.abstention_reason is not None) == cf.abstained
       and (ca.candidates or cf.abstained))
    return res


if __name__ == "__main__":
    cfg = load_config()
    out_root = REPO_ROOT / cfg.project.output_dir
    report, failed = {}, 0
    for m in load_manifest(REPO_ROOT / cfg.project.manifest_path):
        out = out_root / m.clip_id
        if not (out / "collision_analysis.json").exists():
            continue
        res = check_clip(out)
        bad = [k for k, v in res.items() if not v["ok"]]
        failed += bool(bad)
        report[m.clip_id] = res
        print(f"{m.clip_id:22s} {'OK' if not bad else 'FAIL ' + ', '.join(bad)}"
              + "".join(f"\n    {k}: {res[k].get('detail')}" for k in bad), flush=True)
    (out_root / "phase5_check.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"{len(report) - failed}/{len(report)} clips pass all {max(len(v) for v in report.values())} checks")
    sys.exit(1 if failed else 0)
