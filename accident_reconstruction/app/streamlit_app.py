"""Streamlit demo UI (PROJECT_CONTEXT 6.13, Phase 6).

streamlit run app/streamlit_app.py

* New analysis: upload a video + metadata -> a BACKGROUND job (accrecon.pipeline) runs Phases 0-6; this page only
  polls its status file. Raw footage is stored in data/raw/uploads (never shown, never committed).
* Review: masked video (jump to any evidence time), candidate windows, verified timeline, contributing factors,
  evidence frames, verification flags, and the final report (PDF + JSON) - all read from the verified JSON files.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from accrecon.config import load_config  # noqa: E402
from accrecon.pipeline import STAGES, create_job, list_jobs  # noqa: E402

CFG = load_config()
OUT = ROOT / CFG.project.output_dir
STATUS = {"supported": "🟢 supported", "partially_supported": "🟡 partially supported",
          "requires_manual_review": "🟣 needs manual review", "insufficient_evidence": "⚪ not established",
          "unsupported": "🔴 unsupported"}

st.set_page_config(page_title="Incident reconstruction", page_icon="🎞️", layout="wide")


def load(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def clips() -> list[str]:
    return sorted(d.name for d in OUT.iterdir() if d.is_dir() and not d.name.startswith("_")
                  and (d / "final_report.json").exists())


# ------------------------------------------------------------------ sidebar
st.sidebar.title("Incident reconstruction")
st.sidebar.caption("Research prototype: evidence-grounded, not a legal finding.")
PAGES = ["Review a clip", "New analysis", "Jobs"]
qp = st.query_params                     # deep links: ?page=Jobs  or  ?clip=<clip_id> (opens it on the Review page)
page = st.sidebar.radio("Page", PAGES, index=PAGES.index(qp["page"]) if qp.get("page") in PAGES else 0)


# ------------------------------------------------------------------ new analysis
if page == "New analysis":
    st.header("New analysis")
    st.write("Upload one video (fixed CCTV works best) and its context. The analysis runs as a background job; "
             "this page can be closed. **Metadata is context only, never visual evidence.**")
    with st.form("upload", clear_on_submit=False):
        f = st.file_uploader("Video", type=["mp4", "avi", "mov", "mkv", "webm"])
        c1, c2 = st.columns(2)
        label = c1.text_input("Short label (optional, used in the clip ID)", max_chars=24)
        camera = c2.text_input("Camera ID")
        when = c1.text_input("Incident date / time (if known)")
        where = c2.text_input("Location / road description")
        notes = st.text_area("Notes")
        moving = st.checkbox("The camera moves (pan / zoom / dashcam)")
        ok = st.form_submit_button("Start analysis")
    if ok:
        if f is None:
            st.error("Choose a video first.")
        else:
            try:
                jid = create_job(f.name, f.getvalue(), {"label": label, "camera_id": camera, "incident_datetime": when,
                                                         "location_description": where, "notes": notes},
                                 moving_camera=moving, cfg=CFG)
                st.success(f"Job **{jid}** started. Follow it on the *Jobs* page.")
            except ValueError as e:
                st.error(f"Upload rejected: {e}")
    st.info("On this laptop (CPU only) expect roughly 1-5 minutes per second of video, mostly privacy masking: "
            "a 3.6 s 640x360 clip takes a few minutes, a 20 s 1080p clip about 1.5 hours. "
            "The VLM step needs a GPU: without one, the evidence packages are built, nothing has looked at the "
            "candidate windows, so every window is sent to manual review and no contributing factors are named.")


# ------------------------------------------------------------------ jobs
elif page == "Jobs":
    st.header("Jobs")
    jobs = list_jobs(CFG)
    if not jobs:
        st.write("No jobs yet.")
    running = False
    for j in jobs:
        state = j.get("state", "unknown")
        running |= state in ("queued", "running")
        icon = {"done": "✅", "failed": "❌", "running": "⏳", "queued": "🕒"}.get(state, "❔")
        with st.expander(f"{icon} {j['job_id']} - {state}", expanded=state in ("running", "queued", "failed")):
            done = sum(s["state"] == "done" for s in j.get("stages", []))
            st.progress(done / len(STAGES), text=f"{done}/{len(STAGES)} stages")
            st.table([{"stage": s["name"], "state": s["state"], "seconds": s.get("seconds", ""),
                       "note": s.get("note", "")} for s in j.get("stages", [])])
            if j.get("error"):
                st.error(j["error"])
            log = OUT / "_jobs" / j["job_id"] / "log.txt"
            if log.exists():
                st.code("\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]) or "(empty)")
            if state == "done":
                st.markdown(f"Open [**{j['clip_id']}**](?clip={j['clip_id']}) on the *Review a clip* page.")
    if running:
        st.caption("Refreshing every 3 s while a job runs…")
        time.sleep(3)
        st.rerun()


# ------------------------------------------------------------------ review
else:
    names = clips()
    if not names:
        st.warning("No finished clips yet. Run an analysis first.")
        st.stop()
    want = qp.get("clip")
    clip = st.sidebar.selectbox("Clip", names, index=names.index(want) if want in names else 0)
    d = OUT / clip
    rep = load(d / "final_report.json")
    ver = load(d / "verification.json") or {"claims": []}
    evd = {e["evidence_id"]: e for e in (load(d / "evidence.json") or {"evidence": []})["evidence"]}
    st.header(f"Clip {clip}")
    st.caption(rep["disclaimer"])

    tabs = st.tabs(["Summary", "Video", "Timeline", "Factors", "Evidence", "Verification", "Report"])
    with tabs[0]:
        for s in rep["executive_summary"]:
            st.markdown(f"- {s['text']}")
        m = rep["metadata"]
        st.subheader("Metadata (context only)")
        st.table({"field": ["source video", "date / time", "camera", "location", "notes"],
                  "value": [m.get("source_video"), m.get("incident_datetime") or "—", m.get("camera_id") or "—",
                            m.get("location_description") or "—", m.get("notes") or "—"]})
        if rep["windows"]:
            st.subheader("Candidate windows")
            st.table([{"window": f"#{w['rank']}", "type": w["incident_type"],
                       "time (s)": f"{w['interval'][0]:.2f}-{w['interval'][1]:.2f}",
                       "participants": ", ".join(f"{p['id']} ({p['role']})" for p in w["participants"]),
                       "incident claim": STATUS[w["incident"]["status"]] + f" ({w['incident']['confidence']})"}
                      for w in rep["windows"]])
        for c in rep["windows_not_established"]:
            st.write(f"⚪ {c['claim_id']} not established: {c['text']}")

    with tabs[1]:
        st.warning("Content warning: footage of road incidents can be distressing. Faces and plates are masked.")
        if st.checkbox("Show the masked footage", value=False):
            times = sorted({round(e["timestamp_seconds"], 2) for e in evd.values()})
            t = st.select_slider("Jump to an evidence time (s)", options=[0.0] + times, value=0.0) if times else 0.0
            kind = st.radio("Video", ["Privacy-masked", "Tracking overlay (IDs)"], horizontal=True)
            vp = d / ("anonymized_video.mp4" if kind == "Privacy-masked" else "tracking_video.mp4")
            if vp.exists():
                st.video(str(vp), start_time=float(t))
            else:
                st.info("Video not available.")
            for w in rep["windows"]:
                st.caption(f"Window #{w['rank']}: {w['interval'][0]:.2f}-{w['interval'][1]:.2f} s")

    with tabs[2]:
        if not rep["windows"]:
            st.write("No verified incident window: nothing to reconstruct.")
        for w in rep["windows"]:
            st.subheader(f"Window #{w['rank']} ({w['incident_type']}, {w['interval'][0]:.2f}-{w['interval'][1]:.2f} s)")
            rows = [w["incident"]] + w["timeline"]
            st.dataframe([{"ID": c["claim_id"], "time (s)": f"{c['time_range'][0]:.2f}-{c['time_range'][1]:.2f}",
                           "statement (verbatim)": c["text"], "status": STATUS[c["status"]],
                           "confidence": c["confidence"], "review": "⚑" if c["requires_manual_review"] else "",
                           "evidence": " ".join(c["evidence_ids"]), "caveat": c["caveat"]} for c in rows],
                         hide_index=True, use_container_width=True)
            if w["not_established"]:
                st.caption("Not established (insufficient evidence): "
                           + "; ".join(f"{c['claim_id']} {c['text']}" for c in w["not_established"]))
            pick = st.selectbox("Show the evidence of", [c["claim_id"] for c in rows], key=f"pick{w['rank']}")
            c = next(x for x in rows if x["claim_id"] == pick)
            cols = st.columns(3)
            k = 0
            for eid in c["evidence_ids"]:
                e = evd.get(eid)
                if e is None:
                    continue
                if e["type"] == "frame_observation" and e.get("artifact") and (d / e["artifact"]).exists():
                    cols[k % 3].image(str(d / e["artifact"]), caption=f"{eid} - {e['observation']}")
                    k += 1
                else:
                    st.markdown(f"`{eid}` ({e['type']}): {e['observation']}")

    with tabs[3]:
        facs = [f for w in rep["windows"] for f in w["factors"]]
        if not facs:
            st.write(f"No contributing factors are named: {rep.get('abstention_reason') or 'see the verification tab'}")
        for f in facs:
            st.markdown(f"**{f['factor_id']} · {f['category']}** ({f['strength']}"
                        f"{', needs review' if f['requires_manual_review'] else ''}): {f['description']}")
            st.caption("Alternative interpretations: " + "; ".join(f["alternative_interpretations"])
                       + f" · Evidence: {' '.join(f['evidence_ids'])}")
        if facs:
            st.info(facs[0]["caveat"])

    with tabs[4]:
        typ = st.multiselect("Evidence type", sorted({e["type"] for e in evd.values()}),
                             default=sorted({e["type"] for e in evd.values()}))
        st.dataframe([{"ID": e["evidence_id"], "type": e["type"], "t (s)": e["timestamp_seconds"],
                       "tracks": " ".join(e["track_ids"]), "observation": e["observation"]}
                      for e in evd.values() if e["type"] in typ], hide_index=True, use_container_width=True)
        imgs = rep.get("images", [])
        if imgs:
            st.subheader("Evidence frames used in the report (masked)")
            cols = st.columns(4)
            for i, im in enumerate(imgs):
                if (d / im["file"]).exists():
                    cols[i % 4].image(str(d / im["file"]), caption=im["caption"])

    with tabs[5]:
        st.subheader("Limitations")
        for x in rep["limitations"]:
            st.markdown(f"- {x}")
        st.subheader("Manual review flags")
        for x in rep["review_flags"] or ["None."]:
            st.markdown(f"- ⚑ {x}" if x != "None." else "- None.")
        st.subheader("Every claim and its verdict (verification.json)")
        st.dataframe([{"ID": c["claim_id"], "window": c.get("candidate_rank"), "source": c.get("source"),
                       "type": c.get("claim_type"), "claim": c["claim"], "status": STATUS[c["status"]],
                       "confidence": c["confidence"], "in report": "omitted" if c["claim_id"] in rep["omitted_claim_ids"]
                       else "yes", "caveat": c.get("caveat")} for c in ver["claims"]],
                     hide_index=True, use_container_width=True)

    with tabs[6]:
        pdf, js = d / "final_report.pdf", d / "final_report.json"
        c1, c2 = st.columns(2)
        if pdf.exists():
            c1.download_button("Download the PDF report", pdf.read_bytes(), file_name=f"{clip}_report.pdf",
                               mime="application/pdf")
        c2.download_button("Download final_report.json", js.read_bytes(), file_name=f"{clip}_final_report.json",
                           mime="application/json")
        st.caption(f"Generated {rep['generated_at']} from: "
                   + ", ".join(f"{k} ({v[:10]})" for k, v in rep["sources"].items()))
        st.json(rep, expanded=False)
