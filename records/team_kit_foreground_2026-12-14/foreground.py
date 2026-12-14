"""Part A (measurement only, nothing in spana/ or config/ changes): kit reading without background.

Re-reads every evidence crop of every team segment with five readings and compares each against TODAY's fitted kit
centres (the model is not refitted unless stated):

  today        the torso band of appearance (width 0.60, rows 0.15-0.50 of the box): must reproduce the stored evidence
  narrow       central band, width 0.30, same rows                         (less of the box edge)
  narrow_short central band, width 0.30, rows 0.20-0.45                    (less edge, less head / shorts)
  bg           today's band without the pixels whose colour bin is background: a bin holding at least TAU of the
               pixels of the RING (RING_W x box width just left and right of the box, torso rows, pixels in no detection
               box) or at least TAU of the frame's GRASS pixels (grass mask of ball_grass, in no detection box)
  bg_narrow    = bg on the narrow band
A bg reading keeps the frame only when at least MIN_PX pixels remain (= team.partial_min_visible_px); a partial frame
also leaves out the pixels other detection boxes cover, as today. Per crop it also records the background share of the
band, the mean brightness (V) of the band, the Laplacian variance (blur) and the box aspect (pose).

All constants here are measurement settings stated before the first score, not config priors.

    python records/team_kit_foreground_2026-12-14/foreground.py dev  OUT_DIR TRK_DIR DIAG_DIR
    python records/team_kit_foreground_2026-12-14/foreground.py demo OUT_DIR DEMO_HALF_DIR DIAG_DEMO_DIR
"""
from __future__ import annotations

import dataclasses
import json
import pickle
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import spana.teams.classifier as C  # noqa: E402
from spana.artifacts import read_json  # noqa: E402
from spana.config import load_config  # noqa: E402
from spana.dataset.prefilter import grass_mask  # noqa: E402
from spana.video import VideoSource  # noqa: E402

V = Path.home() / "Downloads/SPANA_fresh_clips"
DETS = ROOT.parent / "person_view_compare"
CLIPS = {"F02": "FRESH_02_G1_3000_midfield_buildup_passing", "F05": "FRESH_05_G2_5705_midfield_1v1_duel_backpass_keeper",
         "F07": "FRESH_07_G3_1205_midfield_passing_switch", "F08": "FRESH_08_G3_2103_attack_into_box_clearance"}
MATCHES = {"DEV_G1": ["F02"], "DEV_G2": ["F05"], "DEV_G3": ["F07", "F08"]}
READINGS = ("today", "narrow", "narrow_short", "bg", "bg_narrow")
BANDS = {"today": (0.60, None), "narrow": (0.30, None), "narrow_short": (0.30, (0.20, 0.45)),
         "bg": (0.60, None), "bg_narrow": (0.30, None)}
TAU = 0.05          # a colour bin is background when it holds >= 5 % of the ring's or the grass's pixels
RING_W = 0.25       # ring width, fraction of the box width, on each side
MIN_PX = 128        # = team.partial_min_visible_px
OUTLIER = {"COLOUR_OUTLIER", "COLOUR_OUTLIER_NO_ROLE", "ROLE_HINT_CONFLICT", "ROLE_POSITION_UNSURE",
           "KEEPER_NOT_IN_SLOT", "KEEPER_SIDE_UNKNOWN"}
ROLES = {"REFEREE_OTHER", "GK_A", "GK_B"}


def bins_of(hsv, acfg):
    return (hsv[..., 0].astype(np.int32) * acfg.hue_bins // 180) * acfg.sat_bins + \
        hsv[..., 1].astype(np.int32) * acfg.sat_bins // 256


def hist_of(idx, mask, n):
    h = np.bincount(idx[mask].ravel(), minlength=n).astype(np.float64)
    t = h.sum()
    return None if t <= 0 else h / t


class FrameCtx:
    """Per frame: HSV, bin indices, gray, a mask of all detection boxes, the grass histogram."""

    def __init__(self, img, det_boxes, cfg):
        a = cfg.appearance
        self.H, self.W = img.shape[:2]
        self.img = img
        self.hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        self.idx = bins_of(self.hsv, a)
        self.gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        self.inbox = np.zeros((self.H, self.W), bool)
        for b in det_boxes:
            self.inbox[max(0, int(b[1])):max(0, int(np.ceil(b[3]))), max(0, int(b[0])):max(0, int(np.ceil(b[2])))] = True
        g = grass_mask(img, cfg.ball_grass).astype(bool) & ~self.inbox
        self.grass = hist_of(self.idx, g, a.hue_bins * a.sat_bins)


def read_crop(ctx: FrameCtx, box, others, partial, acfg, want_img=False):
    """{reading: sqrt-hist or None}, stats."""
    n = acfg.hue_bins * acfg.sat_bins
    x1, y1, x2, y2 = (float(v) for v in box)
    h, w = y2 - y1, x2 - x1
    out, st = {}, {}
    if h < acfg.min_crop_height_px:
        return {r: None for r in READINGS}, None
    cx = (x1 + x2) / 2
    ya, yb = int(max(0, round(y1 + acfg.torso_top_frac * h))), int(min(ctx.H, round(y1 + acfg.torso_bottom_frac * h)))
    # ring: torso rows, RING_W x w left and right of the box, in no detection box
    m = max(1, int(round(RING_W * w)))
    la, lb = int(max(0, np.floor(x1) - m)), int(max(0, np.floor(x1)))
    ra, rb = int(min(ctx.W, np.ceil(x2))), int(min(ctx.W, np.ceil(x2) + m))
    ring = np.concatenate([ctx.idx[ya:yb, la:lb][~ctx.inbox[ya:yb, la:lb]],
                           ctx.idx[ya:yb, ra:rb][~ctx.inbox[ya:yb, ra:rb]]])
    rh = None
    if ring.size >= MIN_PX:
        rh = np.bincount(ring, minlength=n).astype(np.float64)
        rh /= rh.sum()
    bgbins = np.zeros(n, bool)
    if rh is not None:
        bgbins |= rh >= TAU
    if ctx.grass is not None:
        bgbins |= ctx.grass >= TAU
    st["ring_px"] = int(ring.size)
    for r in READINGS:
        wf, rows = BANDS[r]
        half = w * wf / 2
        xa, xb = int(max(0, round(cx - half))), int(min(ctx.W, round(cx + half)))
        a, b = (ya, yb) if rows is None else (int(max(0, round(y1 + rows[0] * h))), int(min(ctx.H, round(y1 + rows[1] * h))))
        if xb - xa < 2 or b - a < 2:
            out[r] = None
            continue
        # the band's HSV from the crop itself, as torso_descriptor reads it (OpenCV's whole-frame conversion can
        # differ by one hue step on some pixels)
        bhsv = cv2.cvtColor(ctx.img[a:b, xa:xb], cv2.COLOR_BGR2HSV)
        idx = bins_of(bhsv, acfg)
        mask = np.ones(idx.shape, bool)
        if partial:
            for o in others:
                oa, ob = int(np.floor(float(o[0]))) - xa, int(np.ceil(float(o[2]))) - xa
                pa, pb = int(np.floor(float(o[1]))) - a, int(np.ceil(float(o[3]))) - a
                mask[max(0, pa):max(0, pb), max(0, oa):max(0, ob)] = False
        if r == "today":
            vis = mask
            st["band_px"] = int(mask.sum())
            fg = mask & ~bgbins[idx]
            st["bg_share"] = round(1 - float(fg.sum()) / max(1, int(mask.sum())), 4)
            st["v_mean"] = round(float(bhsv[..., 2][mask].mean()), 1) if mask.any() else None
            st["lap_var"] = round(float(cv2.Laplacian(ctx.gray[a:b, xa:xb], cv2.CV_64F).var()), 1)
            st["aspect"] = round(h / max(1.0, w), 3)
            st["height"] = round(h, 1)
            if want_img:
                st["_geom"] = (a, b, xa, xb)
        elif r.startswith("bg"):
            vis = mask & ~bgbins[idx]
            if int(vis.sum()) < MIN_PX:
                out[r] = None
                continue
            if r == "bg":
                st["bg_kept_px"] = int(vis.sum())
        else:
            vis = mask
        hh = hist_of(idx, vis, n)
        out[r] = None if hh is None else np.sqrt(hh)
    if want_img:
        st["_bgbins"] = bgbins
    return out, st


def crop_image(img, box, bgbins, acfg, geom):
    """Picture for the contact sheet: crop with ring margin; band outlined; removed band pixels painted magenta."""
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    w = x2 - x1
    m = max(1, int(round(RING_W * w)))
    H, W = img.shape[:2]
    a, b, xa, xb = geom
    vis = img.copy()
    hsv = cv2.cvtColor(img[a:b, xa:xb], cv2.COLOR_BGR2HSV)
    rm = bgbins[bins_of(hsv, acfg)]
    band = vis[a:b, xa:xb]
    band[rm] = (255, 0, 255)
    cv2.rectangle(vis, (xa, a), (xb - 1, b - 1), (0, 255, 255), 1)
    crop = vis[max(0, y1 - 4):min(H, y2 + 4), max(0, x1 - m):min(W, x2 + m)]
    if crop.size == 0:
        return None
    s = 160 / crop.shape[0]
    return cv2.resize(crop, (max(1, int(crop.shape[1] * s)), 160))


def labelled(raw, tcfg, decimals):
    cap = {}
    orig = C._segment_row

    def spy(s, eligible, d, centres, t, r):
        cap["centres"] = centres
        return orig(s, eligible, d, centres, t, r)
    C._segment_row = spy
    try:
        model, tracks = C.classify(raw, tcfg, decimals)
    finally:
        C._segment_row = orig
    centres = cap["centres"]
    segs = [x for s in sorted(raw, key=lambda s: s.key) for x in C._with_partial_where_needed(s, centres, tcfg)]
    rows = {(t["clip"], t["track_id"], sg["frame"], sg["frame_end"]): sg for t in tracks for sg in t["segments"]}
    return model, centres, [(s, rows[(s.clip, s.track_id, s.frame, s.frame_end)]) for s in segs]


def reread(clip, video_path, tdoc, ddoc, pairs, cfg, img_keys=()):
    """{(seg id, frame): (readings, stats)} for every evidence frame of the segments in `pairs` of this clip."""
    acfg = cfg.appearance
    want = defaultdict(list)
    for s, _row in pairs:
        if s.clip != clip:
            continue
        for f, _t, _u in s.evidence:
            want[f].append((s, f in s.partial_frames))
    if not want:
        return {}, {}
    rows = {fr["frame"]: {r["track_id"]: r for r in fr["tracks"]} for fr in tdoc["frames"] if fr["frame"] in want}
    det = {fr["frame"]: [d[:4] for d in fr["detections"]] for fr in ddoc["frames"] if fr["frame"] in want}
    out, imgs = {}, {}
    video = VideoSource(str(video_path))
    t0 = time.time()
    for f, img in C.iter_frames(video, min(want), max(want)):
        if f not in want:
            continue
        ctx = FrameCtx(img, det.get(f, []), cfg)
        cache = {}
        for s, partial in want[f]:
            r = rows[f][s.track_id]
            key = (s.track_id, partial)
            if key not in cache:
                others = [d for j, d in enumerate(det.get(f, [])) if j != r["detection_index"]]
                wi = (s.clip, s.track_id, s.frame, f) in img_keys
                box = det[f][r["detection_index"]]          # the detection's box, as segments_of_clip reads it
                cache[key] = read_crop(ctx, box, others, partial, acfg, want_img=wi)
                if wi:
                    st = cache[key][1]
                    imgs[(s.clip, s.track_id, s.frame)] = crop_image(img, box, st.pop("_bgbins"), acfg,
                                                                     st.pop("_geom"))
            out[(id(s), f)] = cache[key]
    print(clip, "frames", len(want), round(time.time() - t0), "s", flush=True)
    return out, imgs


def decide(ev, centres, tcfg):
    """Rule 4 on re-read evidence [(frame, t, u)]: (label or reason, median distances (A, B), votes)."""
    if not ev:
        return "NO_EVIDENCE", (None, None), {}
    seg = C.Segment("x", "x", ev[0][0], ev[-1][0], evidence=ev)
    d = seg.descriptor()
    da, db = C.hellinger(d, centres[0]), C.hellinger(d, centres[1])
    votes = Counter(C._vote(u, centres, tcfg) for _, _, u in ev)
    if not seg.eligible(tcfg):
        return "TOO_FEW", (da, db), votes
    if min(da, db) > tcfg.outlier_distance:
        return "OUTLIER", (da, db), votes
    x = "TEAM_A" if da <= db else "TEAM_B"
    if votes[x] >= tcfg.min_votes and votes[x] / len(ev) >= tcfg.min_vote_share:
        return x, (da, db), votes
    return "LOW_VOTE_SHARE", (da, db), votes


def today_outlier(row):
    return row["label"] in ROLES or (row["label"] == "UNKNOWN" and row["reasons"] and row["reasons"][0] in OUTLIER)


def analyse(pairs, rd, centres, tcfg, truth_of, kind_of):
    """Per segment and reading: the re-read answer. truth_of(seg) -> 'TEAM_A' / 'TEAM_B' / 'NP' (non-player) / None;
    kind_of(seg) -> today's class."""
    per = []
    for s, row in pairs:
        ev = {r: [] for r in READINGS}
        stats = []
        for f, t, u in s.evidence:
            x = rd.get((id(s), f))
            if x is None:
                continue
            readings, st = x
            if st is not None:
                stats.append(st)
            for r in READINGS:
                if readings[r] is not None:
                    ev[r].append((f, t, readings[r]))
        rec = {"clip": s.clip, "track": s.track_id, "frame": s.frame, "frame_end": s.frame_end, "certain": s.certain,
               "today_label": row["label"], "today_reason": (row["reasons"] or [None])[0], "kind": kind_of(s, row),
               "truth": truth_of(s), "n_ev": len(s.evidence),
               "stats": {k: (float(np.median([x[k] for x in stats if x.get(k) is not None]))
                             if any(x.get(k) is not None for x in stats) else None)
                         for k in ("bg_share", "v_mean", "lap_var", "aspect", "height", "band_px", "ring_px")}}
        for r in READINGS:
            lab, (da, db), votes = decide(ev[r], centres, tcfg)
            rec[r] = {"answer": lab, "dA": None if da is None else round(da, 4), "dB": None if db is None else round(db, 4),
                      "n": len(ev[r]), "votes": dict(votes)}
        per.append(rec)
    return per


def dev(out: Path, trk: Path, diag: Path) -> None:
    from tools.team_score import load_sides  # noqa: F401
    cfg = load_config(ROOT / "config/default.yaml")
    tcfg = cfg.team
    units = json.load(open(diag / "dev_units.json"))
    res = {}
    for match, cs in MATCHES.items():
        perm = read_json(trk / f"{match}.score.json")["permutation"]
        raw = []
        for c in cs:
            raw += pickle.load(open(diag / "segs" / f"{CLIPS[c]}.pkl", "rb"))
        model, centres, pairs = labelled(raw, tcfg, cfg.output.score_decimals)
        # units per segment -> truth (majority side); 'NP' for referee / keeper / other
        seg_units = defaultdict(list)
        by_ct = defaultdict(list)
        for s, row in pairs:
            by_ct[(s.clip, s.track_id)].append(s)
        for u in units:
            for s in by_ct.get((u["clip"], u["track"]), ()):
                if s.frame <= u["frame"] <= s.frame_end:
                    seg_units[id(s)].append(u)

        def truth_of(s, seg_units=seg_units, perm=perm):
            us = seg_units.get(id(s))
            if not us:
                return None
            side = Counter(u["side"] for u in us).most_common(1)[0][0]
            return perm.get(side) if side in ("A", "B") else "NP"

        def kind_of(s, row):
            if row["label"] in ("TEAM_A", "TEAM_B"):
                return "decided_team"
            if row["label"] in ROLES:
                return "role"
            return "outlier_unknown" if today_outlier(row) else "other_unknown"

        img_keys = set()
        for s, row in pairs:
            t = truth_of(s)
            if s.evidence and (today_outlier(row) or t == "NP"):
                img_keys.add((s.clip, s.track_id, s.frame, s.evidence[len(s.evidence) // 2][0]))
        rd, imgs = {}, {}
        for c in cs:
            clip = CLIPS[c]
            a, b = reread(clip, V / f"{clip}.mp4", read_json(trk / f"{c}.trk.json"),
                          read_json(DETS / f"{c}_local.det.json"), pairs, cfg, img_keys)
            rd.update(a)
            imgs.update(b)
        # sanity: today's reading reproduces the stored evidence
        dev_max = max((float(np.abs(rd[(id(s), f)][0]["today"] - u).max()) for s, _ in pairs for f, _t, u in s.evidence
                       if (id(s), f) in rd and rd[(id(s), f)][0]["today"] is not None), default=0.0)
        per = analyse(pairs, rd, centres, tcfg, truth_of, kind_of)
        for rec, (s, _row) in zip(per, pairs):
            rec["units"] = len(seg_units.get(id(s), ()))
            rec["unit_groups"] = dict(Counter(u["group"] for u in seg_units.get(id(s), ())))
        res[match] = {"today_reproduces_stored_max_abs": dev_max, "model": model, "segments": per}
        pickle.dump({k: v for k, v in imgs.items() if v is not None}, open(out / f"{match}_crops.pkl", "wb"))
        print(match, "reproduce", dev_max, flush=True)
    (out / "dev_segments.json").write_text(json.dumps(res))


def demo(out: Path, half: Path, diag: Path) -> None:
    cfg = load_config(ROOT / "config/default.yaml")
    tcfg = cfg.team
    clip = "DEV_G2_2730_180s"
    raw = []
    for p in sorted((half / "segs").glob("*.pkl")):
        _meta, segs = pickle.load(open(p, "rb"))
        raw += segs
    model, centres, pairs_all = labelled(raw, tcfg, cfg.output.score_decimals)
    del raw
    teams = read_json(half / "teams18.json")
    final = {(t["clip"], t["track_id"], sg["frame"], sg["frame_end"]): sg for t in teams["tracks"] if t["clip"] == clip
             for sg in t["segments"]}
    pairs = [(s, final[(s.clip, s.track_id, s.frame, s.frame_end)]) for s, _r in pairs_all if s.clip == clip]
    del pairs_all
    tdoc = read_json(half / "tracks" / f"{clip}.tracks.json")
    ddoc = read_json(half / "modal/DEMO" / f"{clip}.det.json")
    names = list(ddoc["class_names"])
    det = {fr["frame"]: fr["detections"] for fr in ddoc["frames"]}
    cls, obs = defaultdict(Counter), Counter()
    for fr in tdoc["frames"]:
        for r in fr["tracks"]:
            if r["source"] == "OBSERVED" and r["detection_index"] is not None:
                obs[r["track_id"]] += 1
                cls[r["track_id"]][names[det[fr["frame"]][r["detection_index"]][5]]] += 1
    proxy = {t for t in obs if (cls[t].get(tcfg.referee_class, 0) + cls[t].get(tcfg.goalkeeper_class, 0)) / obs[t]
             >= tcfg.role_min_share}

    def kind_of(s, row):
        if row.get("role_slot"):
            return "keeper_slot"
        if row["label"] in ("TEAM_A", "TEAM_B"):
            return "decided_team"
        if row["label"] in ROLES:
            return "role"
        return "outlier_unknown" if today_outlier(row) else "other_unknown"

    targets = [(s, row) for s, row in pairs if s.evidence and (today_outlier(row) or row.get("role_slot"))]
    img_keys = {(s.clip, s.track_id, s.frame, s.evidence[len(s.evidence) // 2][0]) for s, _ in targets}
    rd, imgs = reread(clip, half / "h264" / f"{clip}.mp4", tdoc, ddoc, targets, cfg, img_keys)
    per = analyse(targets, rd, centres, tcfg, lambda s: "NP?" if s.track_id in proxy else None, kind_of)
    fps = float(tdoc["video"]["fps"])
    for rec, (s, _row) in zip(per, targets):
        rec["observed_rows"] = s.observed_rows
        rec["seconds"] = round((s.frame_end - s.frame + 1) / fps, 2)
    (out / "demo_segments.json").write_text(json.dumps({"model": model, "segments": per}))
    pickle.dump({k: v for k, v in imgs.items() if v is not None}, open(out / "demo_crops.pkl", "wb"))


if __name__ == "__main__":
    mode, o = sys.argv[1], Path(sys.argv[2]).expanduser()
    o.mkdir(parents=True, exist_ok=True)
    (dev if mode == "dev" else demo)(o, Path(sys.argv[3]).expanduser(), Path(sys.argv[4]).expanduser())
