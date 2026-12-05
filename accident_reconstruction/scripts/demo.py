"""End-to-end demo on a KNOWN sample clip, checked against the expected result (Phase 7 gate).

python scripts/demo.py                 # the public-domain LAPD clip (CONTENT WARNING: a pedestrian is struck)
python scripts/demo.py --synthetic     # the generated synthetic clip: a quick plumbing check (no road users found)

What it does:
1. Checks that the weights and the clip are present and match their pinned SHA-256 (scripts/fetch_assets.py).
2. Runs the SAME background-job pipeline the app uses (accrecon.pipeline: Phases 0-6) in this process.
3. Compares the Phase 3 candidate windows with tests/fixtures/demo_expected.json (the development run), runs the
   17 Phase 6 report checks on the result, and writes outputs/_jobs/<job>/demo_result.json.
Exit code 0 only if every stage finished, the expected windows were reproduced and the report passes its checks.
Without a CUDA GPU the VLM step is recorded as not run (never faked); the report then rests on computer-vision
evidence only. On a CPU laptop the LAPD demo takes about an hour (privacy masking of 608 frames at 1080p).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from accrecon.config import load_config  # noqa: E402
from accrecon.pipeline import create_job, jobs_root, run_job  # noqa: E402

TOL = 0.2


def _load(script: str):
    spec = importlib.util.spec_from_file_location(script, ROOT / "scripts" / f"{script}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def compare(expected: dict, ca: dict) -> dict:
    got = ca["candidates"]
    rows, used = [], set()
    for e in expected["candidates"]:
        m = next((g for g in got if g["rank"] not in used and g["incident_type"] == e["incident_type"]
                  and g["status"] == e["status"] and abs(g["interval"][0] - e["interval"][0]) <= TOL
                  and abs(g["interval"][1] - e["interval"][1]) <= TOL), None)
        if m:
            used.add(m["rank"])
        rows.append({"expected": e, "found_rank": m["rank"] if m else None,
                     "same_track_ids": (sorted(p["id"] for p in m["participants"]) == e["participants"]) if m else None})
    return {"expected_windows": len(expected["candidates"]), "reproduced": sum(r["found_rank"] is not None for r in rows),
            "extra_windows": len(got) - len(used), "rows": rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true", help="quick plumbing check on the generated clip")
    a = ap.parse_args(argv)
    cfg = load_config()
    expected = json.loads((ROOT / "tests" / "fixtures" / "demo_expected.json").read_text(encoding="utf-8"))
    if a.synthetic:
        from accrecon.synthetic import make_sample_clip
        key, moving, meta = "synthetic", False, {"label": "demo synthetic", "camera_id": "SYNTHETIC",
                                                 "location_description": "generated crossroads"}
        video = make_sample_clip(ROOT / "tests" / "fixtures" / "sample_synthetic.mp4")
    else:
        key, moving, meta = "lapd", True, {"label": "demo lapd", "camera_id": "LAPD (public release)",
                                           "location_description": "urban street, Los Angeles (PTZ camera)",
                                           "notes": "Wikimedia Commons, public domain; known sample clip"}
        video = ROOT / cfg.project.raw_data_dir / "lapd_NR24259dc.webm"
        print("CONTENT WARNING: this public police release shows a pedestrian being struck by a car. "
              "Only privacy-masked output is written for viewing.", flush=True)
    fa = _load("fetch_assets")
    need = list(fa.WEIGHTS) + ([] if a.synthetic else list(fa.CLIPS))   # weights always; the clip for LAPD
    if fa.main(["--check", "--only", *need]) != 0:
        print("Missing or unverified assets: run  python scripts/fetch_assets.py  (or --from <folder>) first.")
        return 2
    t0 = time.time()
    jid = create_job(video.name, video.read_bytes(), meta, moving_camera=moving, cfg=cfg, start=False)
    print(f"job {jid}: running Phases 0-6 in this process (the app runs the same job in the background)", flush=True)
    st = run_job(jid, cfg)
    out = ROOT / cfg.project.output_dir / st["clip_id"]
    res = {"job_id": jid, "clip": key, "state": st["state"], "error": st.get("error"),
           "seconds": round(time.time() - t0, 1),
           "stages": {s["key"]: {"state": s["state"], "seconds": s.get("seconds"), "note": s.get("note")}
                      for s in st["stages"]}}
    ok = st["state"] == "done"
    if ok:
        s1 = json.loads((out / "phase1" / "summary.json").read_text(encoding="utf-8"))
        res["frames"] = {"got": s1["frames"], "expected": expected[key]["frames"]}
        res["phase3"] = compare(expected[key], json.loads((out / "collision_analysis.json").read_text(encoding="utf-8")))
        checks = _load("check_phase6").check_clip(out)
        res["report_checks"] = {"passed": sum(v["ok"] for v in checks.values()), "total": len(checks),
                                "failed": [k for k, v in checks.items() if not v["ok"]]}
        ok = (s1["frames"] == expected[key]["frames"]
              and res["phase3"]["reproduced"] == res["phase3"]["expected_windows"]
              and res["phase3"]["extra_windows"] == 0 and not res["report_checks"]["failed"])
        res["outputs"] = {"report_pdf": str(out / "final_report.pdf"), "report_json": str(out / "final_report.json")}
    res["passed"] = ok
    (jobs_root(cfg) / jid / "demo_result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "stages"}, indent=1))
    print(("DEMO PASSED" if ok else "DEMO FAILED") + f" in {res['seconds']:.0f} s. Review it in the app: "
          "python -m streamlit run app/streamlit_app.py  (page 'Review a clip', clip " + st["clip_id"] + ")")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
