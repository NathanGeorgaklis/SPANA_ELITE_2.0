"""Part A (measurement only, nothing in spana/ or config/ changes): re-read every evidence crop of every team segment
once and keep, per crop, three readings of the torso band and the record-only stats of the kit-foreground record:

  today   the stored evidence (16 hue x 8 saturation bins of the band; must reproduce it)
  hue     today's histogram summed over saturation (16 hue bins): chroma only, saturation (washed out by light) left out
  grass   colour relative to the grass of the same frame: the band's BGR pixels are scaled per channel by
          (the match's median grass colour) / (this frame's grass colour) before the same 16 x 8 histogram. The grass
          colour of a frame is the mean BGR of the ball_grass mask outside every detection box; the match reference is
          the median over the frames read of that match (no labels; demo: of the demo piece)

and the segment's labels: today's answer and reasons, its detector role-hint share, a keeper slot (demo), and on DEV
its scorer units (tools/team_score.py units from records/team_unknown_coverage_v2_2026-12-14/diagnose.py) with the
labelled side. Crops for the contact sheets: the middle evidence frame of every candidate segment (today a colour
outlier or a role) and every 8th evidence frame of decided segments.

    python records/team_kit_looks_2026-12-15/read.py dev  OUT_DIR TRK_DIR DIAG_DIR
    python records/team_kit_looks_2026-12-15/read.py demo OUT_DIR DEMO_HALF_DIR
"""
from __future__ import annotations

import pickle
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

# pickle: only this project's own local caches (segments written by the diagnosis scripts, outputs of this script)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "records/team_kit_foreground_2026-12-14"))

import foreground as FG  # noqa: E402  (read_crop, FrameCtx, labelled, crop_image)
import spana.teams.classifier as C  # noqa: E402
from spana.artifacts import read_json  # noqa: E402
from spana.config import load_config  # noqa: E402
from spana.dataset.prefilter import grass_mask  # noqa: E402
from spana.video import VideoSource  # noqa: E402

V = Path.home() / "Downloads/SPANA_fresh_clips"
DETS = ROOT.parent / "person_view_compare"
CLIPS = FG.CLIPS
MATCHES = FG.MATCHES
ROLES = FG.ROLES
SHEET_EVERY = 8


def labelled(raw, tdocs, tcfg, decimals):
    """foreground.labelled with today's classify call (spana.cli teams): the clips' crowd stretches are passed.
    (model, today's centres, [(segment, row)]) for every raw segment (and uncertain run) the document labels."""
    cap = {}
    orig = C._segment_row

    def spy(s, eligible, d, centres, t, r):
        cap["centres"] = centres
        return orig(s, eligible, d, centres, t, r)
    stretches = [x for clip, tdoc in tdocs.items() for x in C.crowd_stretches(clip, tdoc)]
    C._segment_row = spy
    try:
        model, tracks = C.classify(raw, tcfg, decimals, stretches)
    finally:
        C._segment_row = orig
    centres = cap["centres"]
    segs = [x for s in sorted(raw, key=lambda s: s.key) for x in C._with_partial_where_needed(s, centres, tcfg)]
    rows = {(t["clip"], t["track_id"], sg["frame"], sg["frame_end"]): sg for t in tracks for sg in t["segments"]}
    pairs = [(s, rows[k]) for s in segs if (k := (s.clip, s.track_id, s.frame, s.frame_end)) in rows]
    return model, centres, pairs


def band(img, box, others, partial, acfg):
    """(BGR band pixels, visibility mask) of the torso band as torso_descriptor reads it, or None."""
    x1, y1, x2, y2 = (float(v) for v in box)
    h, w = y2 - y1, x2 - x1
    if h < acfg.min_crop_height_px:
        return None
    H, W = img.shape[:2]
    cx, half = (x1 + x2) / 2, w * acfg.torso_width_frac / 2
    xa, xb = int(max(0, round(cx - half))), int(min(W, round(cx + half)))
    ya, yb = int(max(0, round(y1 + acfg.torso_top_frac * h))), int(min(H, round(y1 + acfg.torso_bottom_frac * h)))
    if xb - xa < 2 or yb - ya < 2:
        return None
    mask = np.ones((yb - ya, xb - xa), bool)
    if partial:
        for o in others:
            oa, ob = int(np.floor(float(o[0]))) - xa, int(np.ceil(float(o[2]))) - xa
            pa, pb = int(np.floor(float(o[1]))) - ya, int(np.ceil(float(o[3]))) - ya
            mask[max(0, pa):max(0, pb), max(0, oa):max(0, ob)] = False
    return img[ya:yb, xa:xb].copy(), mask


def hist_bgr(pix, mask, acfg, gain=None):
    if gain is not None:
        pix = np.clip(pix.astype(np.float64) * gain[None, None, :], 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(pix, cv2.COLOR_BGR2HSV)
    idx = FG.bins_of(hsv, acfg)
    h = np.bincount(idx[mask].ravel(), minlength=acfg.hue_bins * acfg.sat_bins).astype(np.float64)
    t = h.sum()
    return None if t <= 0 else np.sqrt(h / t)


def hue_of(u, acfg):
    h = (u * u).reshape(acfg.hue_bins, acfg.sat_bins).sum(axis=1)
    t = h.sum()
    return None if t <= 0 else np.sqrt(h / t)


def read_clip(clip, video_path, tdoc, ddoc, segs, cfg, sheet_keys):
    """{(seg index, frame): dict} for every evidence frame (clean and partial) of `segs` (this clip's segments)."""
    acfg = cfg.appearance
    want = defaultdict(list)
    for j, s in enumerate(segs):
        for f, _t, _u in s.evidence:
            want[f].append((j, f in s.partial_frames))
        for f, _t, _u in s.partial:
            want[f].append((j, True))
    rows = {fr["frame"]: {r["track_id"]: r for r in fr["tracks"]} for fr in tdoc["frames"] if fr["frame"] in want}
    det = {fr["frame"]: [d[:4] for d in fr["detections"]] for fr in ddoc["frames"] if fr["frame"] in want}
    out, grass, crops = {}, {}, {}
    t0 = time.time()
    for f, img in C.iter_frames(VideoSource(str(video_path)), min(want), max(want)):
        if f not in want:
            continue
        ctx = FG.FrameCtx(img, det.get(f, []), cfg)
        g = grass_mask(img, cfg.ball_grass).astype(bool) & ~ctx.inbox
        grass[f] = img[g].reshape(-1, 3).mean(axis=0) if g.sum() >= acfg.min_crop_height_px ** 2 else None
        for j, partial in want[f]:
            s = segs[j]
            r = rows[f][s.track_id]
            box = det[f][r["detection_index"]]
            others = [d for i, d in enumerate(det.get(f, [])) if i != r["detection_index"]]
            readings, st = FG.read_crop(ctx, box, others, partial, acfg, want_img=(s.key, f) in sheet_keys)
            b = band(img, box, others, partial, acfg)
            rec = {"today": readings["today"], "band": b, "stats": None if st is None else
                   {k: v for k, v in st.items() if not k.startswith("_")}, "partial": partial}
            if (s.key, f) in sheet_keys and st is not None and "_geom" in st:
                crops[(s.key, f)] = FG.crop_image(img, box, st["_bgbins"], acfg, st["_geom"])
            out[(j, f, partial)] = rec
    print(clip, "frames", len(want), round(time.time() - t0), "s", flush=True)
    return out, grass, crops


def grass_ref(grass_values):
    return np.median(np.stack([g for g in grass_values if g is not None]), axis=0)


def finish(segs_pairs, reads, grass, ref, cfg, truth_of=None, units_of=None, slot_of=None):
    """Per segment: readings per evidence frame in the three spaces; `ref` is the match's median grass colour."""
    acfg = cfg.appearance
    out, dev_max = [], 0.0
    for j, (s, row) in enumerate(segs_pairs):
        ev = []
        for f, t, u, partial in sorted([(f, t, u, f in s.partial_frames) for f, t, u in s.evidence] +
                                       [(f, t, u, True) for f, t, u in s.partial], key=lambda x: (x[0], x[3])):
            x = reads.get((j, f, partial))
            if x is None or x["today"] is None:
                continue
            dev_max = max(dev_max, float(np.abs(x["today"] - u).max()))
            g = grass.get(f)
            gu = None
            if x["band"] is not None and g is not None and np.all(g > 0):
                gu = hist_bgr(x["band"][0], x["band"][1], acfg, ref / g)
            ev.append({"frame": f, "t": t, "partial": partial, "today": u, "hue": hue_of(u, acfg), "grass": gu,
                       "stats": x["stats"]})
        role_share = (sum(s.role_rows.get(k, 0) for k in (cfg.team.referee_class, cfg.team.goalkeeper_class))
                      / s.observed_rows) if s.observed_rows else 0.0
        out.append({"clip": s.clip, "track": s.track_id, "frame": s.frame, "frame_end": s.frame_end,
                    "certain": s.certain, "label": row["label"], "reasons": row.get("reasons") or [],
                    "keys": sorted(k for k in ("short_evidence", "start_fill", "crowd") if row.get(k)),
                    "role_slot": bool(row.get("role_slot")) or bool(slot_of and slot_of(s)),
                    "role_share": round(role_share, 4), "observed_rows": s.observed_rows,
                    "n_clean": len(s.evidence), "n_partial": len(s.partial), "evidence": ev,
                    "truth": truth_of(s) if truth_of else None, "units": units_of(s) if units_of else []})
    return out, dev_max


def dev(out: Path, trk: Path, diag: Path) -> None:
    import json
    cfg = load_config(ROOT / "config/default.yaml")
    units = json.load(open(diag / "dev_units.json"))
    res = {}
    for match, cs in MATCHES.items():
        perm = read_json(trk / f"{match}.score.json")["permutation"]
        raw = []
        for c in cs:
            raw += pickle.load(open(diag / "segs" / f"{CLIPS[c]}.pkl", "rb"))
        tdocs = {CLIPS[c]: read_json(trk / f"{c}.trk.json") for c in cs}
        model, centres, pairs = labelled(raw, tdocs, cfg.team, cfg.output.score_decimals)
        by_ct = defaultdict(list)
        for s, _row in pairs:
            by_ct[(s.clip, s.track_id)].append(s)
        seg_units = defaultdict(list)
        for u in units:
            for s in by_ct.get((u["clip"], u["track"]), ()):
                if s.frame <= u["frame"] <= s.frame_end:
                    seg_units[id(s)].append({**u, "team": perm.get(u["side"]) if u["side"] in ("A", "B") else "NP"})

        def truth_of(s):
            us = seg_units.get(id(s))
            return Counter(u["team"] for u in us).most_common(1)[0][0] if us else None

        per_clip, crops = [], {}
        for c in cs:
            clip = CLIPS[c]
            sp = [(s, r) for s, r in pairs if s.clip == clip]
            keys = set()
            for s, r in sp:
                evf = [f for f, _t, _u in s.evidence] or [f for f, _t, _u in s.partial]
                if not evf:
                    continue
                if r["label"] in ROLES or FG.today_outlier(r):
                    keys.add((s.key, evf[len(evf) // 2]))
                elif r["label"] in ("TEAM_A", "TEAM_B"):
                    keys.update((s.key, f) for f in evf[::SHEET_EVERY])
            rd, gr, cr = read_clip(clip, V / f"{clip}.mp4", read_json(trk / f"{c}.trk.json"),
                                   read_json(DETS / f"{c}_local.det.json"), [s for s, _ in sp], cfg, keys)
            per_clip.append((sp, rd, gr))
            crops.update(cr)
        ref = grass_ref([g for _sp, _rd, gr in per_clip for g in gr.values()])   # the match's own frames
        recs, dev_max = [], 0.0
        for sp, rd, gr in per_clip:
            r_, m_ = finish(sp, rd, gr, ref, cfg, truth_of, lambda s: seg_units.get(id(s), []))
            recs += r_
            dev_max = max(dev_max, m_)
        res[match] = {"model": model, "centres": [c.tolist() for c in centres], "segments": recs,
                      "today_reproduces_stored_max_abs": dev_max, "grass_ref": ref.tolist()}
        pickle.dump(crops, open(out / f"{match}_crops.pkl", "wb"))
        print(match, "segments", len(recs), "reproduce", dev_max, flush=True)
    pickle.dump(res, open(out / "dev_read.pkl", "wb"))


def demo(out: Path, half: Path) -> None:
    cfg = load_config(ROOT / "config/default.yaml")
    clip = "DEV_G2_2730_180s"
    raw = []
    for p in sorted((half / "segs").glob("*.pkl")):
        _meta, segs = pickle.load(open(p, "rb"))
        raw += segs
    tdocs = {p.name.replace(".tracks.json", ""): read_json(p) for p in sorted((half / "tracks").glob("*.tracks.json"))}
    model, centres, pairs_all = labelled(raw, tdocs, cfg.team, cfg.output.score_decimals)
    del tdocs
    del raw
    teams = read_json(half / "teams16.json")
    final = {(t["clip"], t["track_id"], sg["frame"], sg["frame_end"]): sg for t in teams["tracks"] if t["clip"] == clip
             for sg in t["segments"]}
    pairs = [(s, final[(s.clip, s.track_id, s.frame, s.frame_end)]) for s, _r in pairs_all if s.clip == clip]
    del pairs_all
    keepers = read_json(half / "keepers.json")
    held = defaultdict(set)
    slots = keepers["slots"].values() if isinstance(keepers["slots"], dict) else keepers["slots"]
    for slot in slots:
        for run in slot["timeline"]:
            if run["piece"] == clip and run["state"] == "HELD":
                held[run["track_id"]].update(range(run["frame"], run["frame_end"] + 1))

    def slot_of(s):
        return bool(held.get(s.track_id, set()) & set(range(s.frame, s.frame_end + 1)))

    keys = set()
    for s, r in pairs:
        evf = [f for f, _t, _u in s.evidence] or [f for f, _t, _u in s.partial]
        if not evf:
            continue
        if r["label"] in ROLES or FG.today_outlier(r) or r.get("role_slot"):
            keys.add((s.key, evf[len(evf) // 2]))
        elif r["label"] in ("TEAM_A", "TEAM_B"):
            keys.update((s.key, f) for f in evf[::SHEET_EVERY * 2])
    tdoc = read_json(half / "tracks" / f"{clip}.tracks.json")
    ddoc = read_json(half / "modal/DEMO" / f"{clip}.det.json")
    rd, gr, cr = read_clip(clip, half / "h264" / f"{clip}.mp4", tdoc, ddoc, [s for s, _ in pairs], cfg, keys)
    ref = grass_ref(gr.values())
    recs, dev_max = finish(pairs, rd, gr, ref, cfg, slot_of=slot_of)
    fps = float(tdoc["video"]["fps"])
    for rec in recs:
        rec["seconds"] = round((rec["frame_end"] - rec["frame"] + 1) / fps, 3)
    res = {"model": model, "centres": [c.tolist() for c in centres], "segments": recs, "fps": fps,
           "today_reproduces_stored_max_abs": dev_max, "grass_ref": ref.tolist()}
    pickle.dump(res, open(out / "demo_read.pkl", "wb"))
    pickle.dump(cr, open(out / "demo_crops.pkl", "wb"))
    print("demo segments", len(recs), "reproduce", dev_max)


if __name__ == "__main__":
    mode, o = sys.argv[1], Path(sys.argv[2]).expanduser()
    o.mkdir(parents=True, exist_ok=True)
    (dev if mode == "dev" else demo)(o, *(Path(x).expanduser() for x in sys.argv[3:]))
