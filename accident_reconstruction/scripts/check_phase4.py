"""Consistency check of all Phase 4 outputs (run after run_phase4.py run / import / revalidate). Exit 1 on failure.

python scripts/check_phase4.py   -> prints per-clip results, writes outputs/phase4_check.json
"""
import csv
import json
import sys

from accrecon.config import REPO_ROOT, load_config
from accrecon.manifest import load_manifest
from accrecon.schemas import ReconstructionSet
from accrecon.vlm_output import forbidden_hits
from accrecon.vlm_prompts import PROMPT_VERSION


def check_clip(out, cfg):
    res = {}

    def ok(name, cond, detail=""):
        res[name] = {"ok": bool(cond), **({"detail": detail} if detail and not cond else {})}

    need = ["reconstruction.json", "phase4/validation.json", "phase4/error_sheet.csv"]
    missing = [f for f in need if not (out / f).exists()]
    ok("files_present", not missing, missing)
    if missing:
        return res
    rs = ReconstructionSet.model_validate_json((out / "reconstruction.json").read_text(encoding="utf-8"))
    ok("clip_id_matches", rs.clip_id == out.name)
    val = json.loads((out / "phase4" / "validation.json").read_text(encoding="utf-8"))
    pkgs = {}
    for p in (out / "phase4" / "packages").glob("rank*/package.json"):
        d = json.loads(p.read_text(encoding="utf-8"))
        pkgs[d["candidate_rank"]] = (p.parent, d)
    recs = {r.candidate_rank: r for r in rs.reconstructions}
    ok("one_reconstruction_per_package", set(recs) == set(pkgs), {"recs": sorted(recs), "packages": sorted(pkgs)})
    ok("transcript_per_package", all((out / "phase4" / "transcripts" / f"rank{k}.json").exists() for k in pkgs))
    mf = int(cfg.vlm.get("max_frames", 16))
    ok("package_images_exist_and_within_limit", all(len(d["images"]) <= mf and all((pd / im["file"]).exists()
                                                                                  for im in d["images"])
                                                    for pd, d in pkgs.values()))
    ok("prompt_version_current", val.get("prompt_version") == PROMPT_VERSION
       and all(r.prompt_version == PROMPT_VERSION for r in rs.reconstructions), val.get("prompt_version"))
    if pkgs:
        ok("backend_consistent", all(r.backend == val["backend"] for r in rs.reconstructions), val["backend"])
        ok("model_revision_recorded", val["backend"] == "mock" or all(r.model_revision for r in rs.reconstructions))
    else:
        ok("backend_consistent", str(val.get("backend", "")).startswith("none") and rs.note, val.get("backend"))
        ok("model_revision_recorded", True)
    bad_ids, bad_frames, bad_time, forb = [], [], [], []
    for k, r in recs.items():
        if k not in pkgs:
            continue
        d = pkgs[k][1]
        ids = set(d["visible_track_ids"]) | {p["id"] for p in d["participants"]} | {o["id"] for o in d.get("objects", [])}
        frames = {im["frame_id"] for im in d["images"]}
        w0, w1 = d["window"][0] - 0.25, d["window"][1] + 0.25
        for e in r.events:
            bad_ids += [f"#{k}.{e.order}:{t}" for t in e.track_ids if t not in ids]
            bad_frames += [f"#{k}.{e.order}:{f}" for f in e.evidence_frame_ids if f not in frames]
            if not (w0 <= e.time_range[0] <= e.time_range[1] <= w1):
                bad_time.append(f"#{k}.{e.order}")
            forb += [f"#{k}.{e.order}:{h}" for h in forbidden_hits(f"{e.action} {e.uncertainty_note or ''}")]
        if r.rule_incident_type.value != d["rule_incident_type"]:
            bad_ids.append(f"#{k}: rule type mismatch")
    ok("event_ids_exist_in_package", not bad_ids, bad_ids[:5])
    ok("evidence_frames_in_package", not bad_frames, bad_frames[:5])
    ok("event_times_inside_window", not bad_time, bad_time[:5])
    ok("no_forbidden_content", not forb, forb[:5])
    ok("review_flag_consistent", all(r.requires_manual_review for r in rs.reconstructions
                                     if r.type_disagreement_flag or r.validation_issues or not r.events))
    with open(out / "phase4" / "error_sheet.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ok("error_sheet_complete", len(rows) == len(rs.reconstructions) + sum(len(r.events) for r in rs.reconstructions),
       f"{len(rows)} rows")
    return res


if __name__ == "__main__":
    cfg = load_config()
    out_root = REPO_ROOT / cfg.project.output_dir
    report, failed = {}, 0
    for m in load_manifest(REPO_ROOT / cfg.project.manifest_path):
        out = out_root / m.clip_id
        if not (out / "phase4").exists():
            continue
        res = check_clip(out, cfg)
        bad = [k for k, v in res.items() if not v["ok"]]
        failed += bool(bad)
        report[m.clip_id] = res
        print(f"{m.clip_id:22s} {'OK' if not bad else 'FAIL ' + ', '.join(bad)}"
              + "".join(f"\n    {k}: {res[k].get('detail')}" for k in bad), flush=True)
    (out_root / "phase4_check.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"{len(report) - failed}/{len(report)} clips pass all {max(len(v) for v in report.values())} checks")
    sys.exit(1 if failed else 0)
