# Data

* `raw/` — original clips. **Access-controlled, never committed** (see `.gitignore`). Displays use masked outputs (Phase 1+).
* `labels/` — hand labels in the project's own schema (collision time, participants, event order), one JSON per clip.
* `manifest.csv` — one row per clip. Columns are defined by `accrecon.schemas.ManifestRow`:
  `clip_id, source, licence, licence_verified, filename, duration_seconds, width, height, fps, scene_type, incident_type, known_label, split, notes`.

Rules
1. Record source + licence for every clip. CADP is YouTube-sourced → research use only, **do not redistribute clips**.
2. Splits are by **source video / incident**, never by extracted frame.
3. Count clips per `incident_type` before building type-specific rules (`python scripts/manifest_tool.py count`).
4. Research datasets stay separate from inference outputs (`outputs/`).

Adding a clip
```
python scripts/manifest_tool.py add data/raw/<file>.mp4 --clip-id clip_001 --source "CADP" --licence "research use, unverified" --incident-type vehicle_vehicle
python scripts/preview_clip.py data/raw/<file>.mp4 --clip-id clip_001
```

## Clip set (assembled 2026-11-30)
Each clip was vetted with `python scripts/vet_clips.py` (camera stability, properties), which writes `data/clip_vetting.csv`. Rebuild everything with `python scripts/build_clips.py`; the downloaded source material must be in `data/raw/{cadp,commons,ua_detrac}/`.

| clip_id | type (provisional) | source / licence | what it shows | caveats |
|---|---|---|---|---|
| cadp_0IPAgFHyRVI | vehicle_vehicle | CADP segments 001–011 joined | intersection crash, rollover, ~2.5–3.5 s | 352x240; tiny timing gaps at the joins |
| cadp_000339 | vehicle_vru (pedestrian) | CADP frames | pedestrian struck by minibus ~f56–64, stays on the road | fps assumed 30; watermark |
| cadp_000351 | vehicle_vru | CADP frames | person on the road after a pickup passes ~f102–136; long aftermath | fps ~25 estimated from the on-screen clock; police overlay |
| cadp_000198 | vehicle_vru (motorcyclist) | CADP frames | car strikes motorcyclist ~f30–42 | fps assumed 30; split screen (left ~25% is another camera) |
| lapd_NR24259dc | vehicle_vru (pedestrian) | Wikimedia Commons, LAPD, **public domain** | pedestrian struck ~5.3–6.0 s, 1080p | **PTZ camera that moves**: generalization test only |
| cadp_000237 | vehicle_object | CADP frames | truck hits concrete median ~f36–48, then a light pole | fps assumed 30 |
| cadp_000264 | single_vehicle | CADP frames | motorcycle with two riders falls alone | fps assumed 30 |
| cadp_08PPPXtzN4A | unclear | CADP segments 001–003 | several skids on snow | upscaled, logo overlay |
| uadetrac_MVI_39501 / 39511 | no_incident | UA-DETRAC via HF mirror (CC BY 4.0 stated) | busy arterial and bus stop (same site) | keep both in the same split |
| uadetrac_MVI_39361 | no_incident | UA-DETRAC | pedestrians and cyclists crossing a junction: near-miss false-alarm test | first 500 frames |
| uadetrac_MVI_40773 | no_incident | UA-DETRAC | night traffic | first 500 frames; stability check flags it, most likely headlight glare |

Licences: CADP is research/non-commercial only, must be cited, and must not be redistributed. LAPD clips are public domain as stated on Commons. The UA-DETRAC mirror states CC BY 4.0; the original site's terms were not found.

Candidates noted but not used: CADP 000318 and 000309 (cleaner intersection crashes, partly downloaded), 000222 (dump truck tips over), 000087 and 000246 (motorcycle falls). Rejected: handheld Commons traffic clips (camera drifts 16–32 px), and LAPD releases with multiple cameras or red-circle annotations.
