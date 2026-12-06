# Data

* `raw/` — original clips. **Access-controlled, never committed** (see `.gitignore`). Displays use masked outputs (Phase 1+).
* `labels/` — reference labels in the project's own schema (interval, participants, event order), one YAML file per clip;
  `phase4_review.yaml` holds the human review of the VLM output per window (used by `scripts/eval_phase7.py`).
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

How the 2026-12-06 clips were chosen (thumbnail judgement of 250 CADP folders, duplicates, seeded split, exclusions before any run): `data/clip_selection_2026-12-06.tsv` and `docs/PHASE_7_REPORT.md` (*held-out set 3*).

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

## Held-out clips (Phase 7, added 2026-12-05)
Added **after every threshold was frozen** and never used for tuning (`split = test` in the manifest). Each label was
drafted from a contact sheet of the original video **before** any pipeline stage ran on it, and its SHA-256 is recorded
in `docs/PHASE_7_REPORT.md`. Built by `python scripts/build_clips.py --only commons_chiangmai_intersection commons_adare_roundabout`.

| clip_id | type | source / licence | what it shows | why it is a hard negative |
|---|---|---|---|---|
| commons_chiangmai_intersection | no_incident | Wikimedia Commons, "A intersection with traffic in Chiang Mai, Thailand" by Amada44, **CC BY-SA 4.0** (full 14.5 s) | dense motorcycles and cars turning at a signalised junction | many close two-wheelers; a rider stops in the foreground from ~10.4 s |
| commons_adare_roundabout | no_incident | Wikimedia Commons, "Adare Roundabout 2016-09-03 08 795" by Chris Light, **CC BY-SA 4.0** (24–44 s) | roundabout entry, camera close to the road | close passes; a truck fills the view at ~12–14.5 s |

### CADP incident clips added in Phase 7 (first held-out, now development)
These three were held-out first (Phase 3 found 0/3). After the owner approved the recall work they moved to
development (`split = dev`); their labels are unchanged.

Downloaded from the CADP Drive (`Dataset/manual/extracted_frames/<id>/N.jpg`) into `data/raw/cadp/frames/`. Built
with `python scripts/build_clips.py --only cadp_frames_000309 cadp_frames_000222 cadp_frames_000246` (**fps assumed
30**). Labels were drafted from contact sheets of the original frames and **committed before any stage ran** (commit
`8d90382`). Road users are fixed by a box in one frame, and `scripts/map_participants.py` turned those boxes into
track IDs after Phase 2 (append-only; the frozen text is unchanged).

| clip_id | type | what it shows | why it is hard |
|---|---|---|---|
| cadp_000309 | vehicle_vehicle | red-light camera, Knoxville: a white sedan turning across the junction strikes a dark SUV (~2.9 s), which spins | two white cars overlap just before the impact |
| cadp_000222 | vehicle_vehicle | two dump trucks collide (~1.3–2.0 s) and both overturn, spilling their load | the contact is hidden behind the white truck |
| cadp_000246 | vehicle_vru | two motorcycles collide at a roundabout (~1.2 s); both riders fall | two-wheeler against two-wheeler; 400×296 |

### Fresh held-out incident clips (CADP, frozen in commit `79b8ce9` before any run)
Chosen from thumbnails of 84 CADP clips by footage-only rules: fixed view, daylight, at least 100 frames and 320 px,
the incident visibly inside the clip, no circles or arrows. Built with `python scripts/build_clips.py --only
cadp_frames_000106 cadp_frames_000157 cadp_frames_000327 cadp_frames_000344 cadp_frames_000548 cadp_frames_000854`.

| clip_id | type | what it shows |
|---|---|---|
| cadp_000106 | vehicle_vru | a red pickup strikes a motorcyclist between two minibuses (~4.5 s) |
| cadp_000157 | vehicle_vru | a yellow car and a motorcyclist collide in a roundabout (~1.7 s) |
| cadp_000327 | vehicle_vehicle | a minivan rear-ends a school bus (red-light camera, Linden NJ, ~2.4 s) |
| cadp_000344 | vehicle_vru | a three-wheeler and a motorcyclist collide on the far side of a roundabout (~1.2 s) |
| cadp_000548 | vehicle_vru | a sedan strikes a motorcyclist, who is thrown (~1.3 s) |
| cadp_000854 | vehicle_vehicle | a turning van runs into an old sedan (~8.8 s) |

Excluded before any run: 000752 (the colliding pair can't be identified) and 001228 (red circles drawn on the frames).

**Excluded before any run: CADP 000087.** It has only 43 frames at 320×160, a panning camera, and cars moving about
35 px per frame, so its real frame rate is roughly 3–5 fps and the assumed 30 fps would make every time meaningless.

Candidates noted but not used: CADP 000318 (frames start after the crash). Rejected: handheld Commons traffic clips (camera drifts 16–32 px), and LAPD releases with multiple cameras or red-circle annotations.
