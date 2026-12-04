"""Phase 5 evaluation against the hand labels (data/labels/<clip>.yaml). Descriptive only (13 clips).

Per clip: does an incident claim that overlaps the labelled interval and participants survive verification
(supported / partially supported / review)? Do non-incident clips abstain? How are the VLM's statements judged?
python scripts/eval_phase5.py   -> prints a table, writes outputs/phase5_eval.json
"""
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from accrecon.schemas import ContributingFactors, VerificationSet  # noqa: E402

OUT, LAB = ROOT / "outputs", ROOT / "data" / "labels"
ACTIVE = {"supported", "partially_supported", "requires_manual_review"}


def main():
    rows = []
    for lp in sorted(LAB.glob("*.yaml")):
        if lp.stem in ("proposed_changes",):
            continue
        lab = yaml.safe_load(lp.read_text(encoding="utf-8"))
        out = OUT / lab["clip_id"]
        if not (out / "verification.json").exists():
            continue
        vs = VerificationSet.model_validate_json((out / "verification.json").read_text(encoding="utf-8"))
        cf = ContributingFactors.model_validate_json((out / "contributing_factors.json").read_text(encoding="utf-8"))
        truth = lab["incident_type"]
        ids = {t for g in (lab.get("participants") or []) for t in g}
        iv = lab.get("interval")
        hit = None
        if iv:
            for c in vs.claims:
                if c.source != "rule":
                    continue
                a, b = c.time_range
                if a <= iv[1] + 0.5 and b >= iv[0] - 0.5 and set(c.track_ids) & ids:
                    if hit is None or (c.status in ACTIVE and hit.status not in ACTIVE):
                        hit = c
        vlm = {}
        for c in vs.claims:
            if c.source == "vlm" and c.claim_type != "duplicate":
                vlm[c.status.value] = vlm.get(c.status.value, 0) + 1
        n_false = sum(1 for c in vs.claims if c.source == "rule" and c is not hit and c.status.value in
                      ("supported", "partially_supported"))
        if truth in ("no_incident",):
            verdict = "correct abstention" if cf.abstained else "FALSE incident"
        elif truth == "unclear":
            verdict = "abstained (label unclear)" if cf.abstained else "factors on an unclear clip"
        elif hit is None:
            verdict = "missed (no matching candidate from Phase 3)" if not vs.claims else "missed (no matching claim)"
        else:
            verdict = f"incident claim {hit.status.value}" + (" (review)" if hit.requires_manual_review else "")
        rows.append({"clip_id": lab["clip_id"], "truth": truth, "verdict": verdict,
                     "incident_claim": hit.claim_id if hit else None, "confidence": hit.confidence.value if hit else None,
                     "other_rule_claims_verified": n_false, "vlm_statements": vlm, "factors": len(cf.factors),
                     "abstained": cf.abstained})
    for r in rows:
        print(f"{r['clip_id']:20s} {r['truth']:16s} {r['verdict']:45s} conf={r['confidence'] or '-':9s} "
              f"other-verified={r['other_rule_claims_verified']} factors={r['factors']} vlm={r['vlm_statements']}")
    tot = {}
    for r in rows:
        for k, v in r["vlm_statements"].items():
            tot[k] = tot.get(k, 0) + v
    summary = {
        "incident_clips": sum(r["truth"] not in ("no_incident", "unclear") for r in rows),
        "incident_claim_verified": sum(r["verdict"].startswith("incident claim") and "insufficient" not in r["verdict"]
                                       and "unsupported" not in r["verdict"] for r in rows),
        "non_incident_clips": sum(r["truth"] == "no_incident" for r in rows),
        "correct_abstentions": sum(r["verdict"] == "correct abstention" for r in rows),
        "vlm_statement_status": tot}
    print(json.dumps(summary))
    (OUT / "phase5_eval.json").write_text(json.dumps({"rows": rows, "summary": summary}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
