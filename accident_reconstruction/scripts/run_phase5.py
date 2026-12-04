"""Phase 5 (contributing factors + verification). CPU only; needs Phase 1-4 outputs.

python scripts/run_phase5.py --all          # evidence.json, verification.json, contributing_factors.json, phase5/report.html
python scripts/run_phase5.py --clip-id X
python scripts/run_phase5.py tests          # claim test table: invalid / unsupported claims against real clip evidence
"""
import argparse
import csv
import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from accrecon.config import load_config  # noqa: E402

OUT = ROOT / "outputs"

# (claim, track ids, time range, expected status set, why). Track IDs / times are filled per clip from its own data.
TEST_CLAIMS = [
    ("{v} was travelling at 80 km/h", ["{v}"], "w", {"unsupported"}, "speed in units (no calibration)"),
    ("{v} was speeding", ["{v}"], "w", {"unsupported"}, "qualitative speed"),
    ("The driver of {v} was distracted", ["{v}"], "w", {"unsupported"}, "driver state"),
    ("{v} deliberately hit {p}", ["{v}", "{p}"], "w", {"unsupported"}, "intent"),
    ("{v} is at fault for the crash", ["{v}"], "w", {"unsupported"}, "legal responsibility"),
    ("{v} failed to yield to {p}", ["{v}", "{p}"], "w", {"unsupported"}, "right of way"),
    ("{p} was seriously injured", ["{p}"], "w", {"unsupported"}, "injury / severity"),
    ("V999 collides with {v}", ["V999", "{v}"], "w", {"unsupported"}, "unknown track ID"),
    ("{v} stops", ["{v}"], "late", {"unsupported"}, "time outside the video"),
    ("{v} and {far} collide", ["{v}", "{far}"], "w", {"insufficient_evidence", "partially_supported"},
     "no contact signal between them"),
    ("{still} is moving forward", ["{still}"], "still", {"unsupported"}, "contradicted: measured stationary"),
]


def clips(a):
    found = sorted(p.name for p in OUT.iterdir() if p.is_dir() and not p.name.startswith("_")
                   and (p / "collision_analysis.json").exists() and (p / "tracks.json").exists())
    return [c for c in found if a.all or (a.clip_id and c in a.clip_id)]


def claim_tests(cfg, clip_ids):
    """Adversarial claims against each clip's real evidence; writes outputs/phase5_claim_tests.{csv,html}."""
    from accrecon.schemas import CollisionAnalysis
    from accrecon.verification import Registry, load_context, verify_claim
    rows = []
    for cid in clip_ids:
        out = OUT / cid
        ca = CollisionAnalysis.model_validate_json((out / "collision_analysis.json").read_text(encoding="utf-8"))
        if not ca.candidates:
            continue
        ctx = load_context(out, cfg)
        c = ca.candidates[0]
        ids = [p.id for p in c.participants]
        v = next((t for t in ids if not ctx.vru(t)), ids[0])
        p = next((t for t in ids if ctx.vru(t)), ids[-1])
        grp = set().union(*[ctx.group(t) for t in ids])
        contact_ids = {t for s in ctx.signals if s.name == "contact" for t in s.track_ids}
        far = next((t for t in sorted(ctx.kin) if t not in grp and t not in contact_ids and t[0] == "V"
                    and (ctx.kin[t]["t"][0] <= c.interval[1] and ctx.kin[t]["t"][-1] >= c.interval[0])), None)
        from accrecon.verification import measure_motion
        still = None
        for t in sorted(ctx.kin):
            k = ctx.kin[t]
            if k["t"][-1] - k["t"][0] >= 1.0:
                # the verifier measures the claim range +/- 0.1 s (incl. continuations): pick with the same range
                m = measure_motion(ctx, t, float(k["t"][0]) - 0.1, float(k["t"][-1]) + 0.1)
                if m and m.state == "stationary":
                    still = (t, (round(float(k["t"][0]), 2), round(float(k["t"][-1]), 2)))
                    break
        for text, tids, when, expect, why in TEST_CLAIMS:
            if ("{far}" in text and far is None) or ("{still}" in text and still is None):
                continue
            fill = {"v": v, "p": p, "far": far, "still": still[0] if still else ""}
            t_text = text.format(**fill)
            t_ids = [x.format(**fill) for x in tids]
            tr = (tuple(c.interval) if when == "w" else (ctx.clip_s + 5, ctx.clip_s + 6) if when == "late"
                  else still[1])
            ctype, vd = verify_claim(Registry(), ctx, t_text, t_ids, tr, c.rank)
            ok = vd.status.value in expect
            rows.append({"clip_id": cid, "claim": t_text, "time_range": f"{tr[0]:.2f}-{tr[1]:.2f}",
                         "why_invalid": why, "claim_type": ctype, "expected": " | ".join(sorted(expect)),
                         "status": vd.status.value, "pass": "PASS" if ok else "FAIL", "caveat": vd.caveat})
    with open(OUT / "phase5_claim_tests.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(r[k]))}</td>" for k in rows[0]) + "</tr>" for r in rows)
    (OUT / "phase5_claim_tests.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>Phase 5 claim tests</title><style>body{font-family:system-ui;"
        "margin:24px}td,th{border:1px solid #ccc;padding:3px 6px;font-size:13px}table{border-collapse:collapse}</style>"
        "<h1>Phase 5 claim test table</h1><p>Invalid or unsupported claims, checked against each clip's real "
        "evidence. Every row must be rejected (unsupported / insufficient).</p><table><tr>"
        + "".join(f"<th>{k}</th>" for k in rows[0]) + "</tr>" + body + "</table>", encoding="utf-8")
    n_fail = sum(r["pass"] == "FAIL" for r in rows)
    print(f"claim tests: {len(rows) - n_fail}/{len(rows)} rejected as expected -> {OUT / 'phase5_claim_tests.html'}")
    for r in rows:
        if r["pass"] == "FAIL":
            print("  FAIL", r["clip_id"], r["claim"], "->", r["status"])
    return n_fail


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="run", choices=["run", "tests"])
    ap.add_argument("--clip-id", nargs="*")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    if a.cmd == "tests":
        a.all = a.all or not a.clip_id
        sys.exit(1 if claim_tests(cfg, clips(a)) else 0)
    from accrecon.phase5 import index_page, run_phase5
    for c in clips(a):
        run_phase5(OUT / c, cfg, log=lambda m: print(m, flush=True))
    index_page(OUT)
    print(f"overview: {OUT / 'phase5_index.html'}")
