"""Write DRAFT reference labels data/labels/<clip_id>.yaml (status: draft) for Phase 3 evaluation.

Times come from a frame-by-frame review of the tracking videos (2026-12-02) and the manifest's provisional
labels; participants are the reviewer-confirmed participant_ids.yaml groups. An existing label file is never
overwritten (it may hold approved corrections). Labels are used for EVALUATION only, never to make candidates.
"""
import yaml

from accrecon.config import REPO_ROOT

LABELS = {
    "cadp_000198": {"incident_type": "vehicle_vru", "interval": [1.3, 1.6], "confidence": "high",
                    "participants": [["P3", "V11", "V13"], ["V9"]],
                    "event_order": ["dark sedan V9 approaches the motorcyclist P3 from behind/side (~1.0-1.3 s)",
                                    "contact (~1.3-1.6 s)", "rider and motorcycle on the road from ~2.2 s (V11/V13)"]},
    "cadp_000264": {"incident_type": "single_vehicle", "interval": [1.0, 1.9], "confidence": "medium",
                    "participants": [["P2", "P3", "B1", "B2", "P4"]],
                    "event_order": ["motorcycle with two riders leans into the bend", "falls (~1.0-1.9 s)",
                                    "riders and motorcycle on the road"]},
    "cadp_000237": {"incident_type": "vehicle_object", "interval": [1.2, 1.6], "confidence": "high",
                    "participants": [["V11", "V31"], ["V16", "V33"]],
                    "event_order": ["box truck V11 strikes the concrete median (~1.2-1.6 s)",
                                    "travels along it in dust (untracked 2.0-2.6 s)", "tips / hits light pole (~2.8-3.2 s)"]},
    "cadp_0IPAgFHyRVI": {"incident_type": "vehicle_vehicle", "interval": [1.9, 2.5], "confidence": "low",
                         "participants": [["V24", "V30"], ["V13", "V28"]],
                         "event_order": ["two vehicles collide at the top centre of the junction (~1.9-2.5 s)",
                                         "a vehicle overturns and comes to rest right of centre (~3.9-5 s)"]},
    "cadp_000339": {"incident_type": "vehicle_vru", "interval": [1.8, 2.4], "confidence": "medium",
                    "participants": [["V11", "V12", "V14"], ["P3", "P20", "P22", "B1"]],
                    "event_order": ["pedestrian P3 walks into the road", "yellow minibus strikes the pedestrian (~1.8-2.1 s)",
                                    "pedestrian on the road (~2.4 s onward)"]},
    "lapd_NR24259dc": {"incident_type": "vehicle_vru", "interval": [5.3, 6.0], "confidence": "medium",
                       "participants": [["P1", "P2"], ["V13"]],
                       "event_order": ["pedestrian P1 crosses", "dark sedan V13 strikes the pedestrian (~5.3-5.7 s)",
                                       "pedestrian on the road; sedan leaves later"]},
    "cadp_000351": {"incident_type": "vehicle_vru", "interval": [5.0, 6.3], "confidence": "low",
                    "participants": [["B4", "V58", "V76"], ["V64"]],
                    "event_order": ["motorcyclist crosses the roundabout", "blue pickup passes; motorcyclist falls (~5.3-6.2 s, not clearly visible)",
                                    "person and motorcycle on the road afterwards"]},
    "cadp_08PPPXtzN4A": {"incident_type": "unclear", "interval": None, "confidence": "low", "participants": [],
                         "event_order": ["several vehicles skid on snow; no single incident labelled"]},
}
for c in ("uadetrac_MVI_39501", "uadetrac_MVI_39511", "uadetrac_MVI_39361", "uadetrac_MVI_40773"):
    LABELS[c] = {"incident_type": "no_incident", "interval": None, "confidence": "high", "participants": [],
                 "event_order": []}

if __name__ == "__main__":
    d = REPO_ROOT / "data" / "labels"
    d.mkdir(parents=True, exist_ok=True)
    for clip, lab in LABELS.items():
        p = d / f"{clip}.yaml"
        if p.exists():   # never overwrite: existing labels may hold reviewer-approved corrections
            print("kept existing", clip)
            continue
        doc = {"clip_id": clip, "status": "draft", "drafted_by": "assistant", **lab}
        p.write_text(yaml.safe_dump(doc, sort_keys=False, width=120), encoding="utf-8")
        print("drafted", clip)
