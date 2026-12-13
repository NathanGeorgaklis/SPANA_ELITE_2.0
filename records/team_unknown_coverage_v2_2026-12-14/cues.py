"""Part A.3 (measurement only, nothing in spana/ or config/ changes): how well would each candidate cue answer the
UNKNOWN groups on DEV, right / wrong against the frozen side labels (tools/team_score.py units).

Cues
  1 lower body: kit evidence from the shorts and socks band of the box, read only from pixels no other detection box
    covers (same visible-part priors as team.partial_evidence), voted against two lower-body centres fitted on the
    crops of segments the kit model already decided (CERTAIN, clean evidence frames).
  2 re-ID: the pinned re-ID model's embedding of each crop (reid_resolve.model_record), a per-match nearest-centroid
    classifier fitted only on crops of segments the kit model decided with certainty; answers when the cosine margin
    between the two team centroids is at least M and the nearer one at least F.
  3 fill / join: (3a) backward fill of a track's start from its first decided segment, (3b) the same but only over rows
    with no IDENTITY_UNCERTAIN row before the answer (no crowd crossed), (3c) a successor whose first row names exactly
    one possible predecessor takes the predecessor's last decided answer on its head (rows before its own first
    answer), only when it has none of its own that disagrees; (3d) = 3c with no uncertain row crossed on either side.
  4 short evidence: a TOO_FEW_CLEAN_FRAMES segment with at least K evidence frames that ALL vote one team, its median
    within team.outlier_distance of that team and farther from the other by at least W.

Every cue only fills UNKNOWN units; units of referees / keepers / others (side REF, OTHER, GK_*) that a cue answers are
wrong. Per-frame answers (cues 1, 2) are reported per unit; nothing is carried.

    python records/team_unknown_coverage_v2_2026-12-14/cues.py DIAG_DIR TRK_DIR
"""
from __future__ import annotations

import dataclasses
import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import spana.teams.classifier as C  # noqa: E402
from spana.appearance import torso_descriptor_visible  # noqa: E402
from spana.artifacts import read_json  # noqa: E402
from spana.config import load_config  # noqa: E402
from spana.identity.reid import ReidEmbedder, embed_boxes, load_pinned  # noqa: E402
from spana.video import VideoSource  # noqa: E402

V = Path.home() / "Downloads/SPANA_fresh_clips"
DETS = ROOT.parent / "person_view_compare"
CLIPS = {"F02": "FRESH_02_G1_3000_midfield_buildup_passing", "F05": "FRESH_05_G2_5705_midfield_1v1_duel_backpass_keeper",
         "F07": "FRESH_07_G3_1205_midfield_passing_switch", "F08": "FRESH_08_G3_2103_attack_into_box_clearance"}
MATCHES = {"DEV_G1": ["F02"], "DEV_G2": ["F05"], "DEV_G3": ["F07", "F08"]}
LOWER = dict(torso_top_frac=0.55, torso_bottom_frac=0.95)     # shorts + socks band of the box (look, not a prior)
FIT_STEP = 3                                                     # every 3rd clean evidence frame of decided segments


def labelled_segments(raw, tcfg, decimals):
    """The exact Segment objects classify labels, with their rows, and the centres (captured)."""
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
    centres = cap.get("centres")
    segs = [x for s in sorted(raw, key=lambda s: s.key) for x in C._with_partial_where_needed(s, centres, tcfg)]
    rows = {(t["clip"], t["track_id"], sg["frame"], sg["frame_end"]): sg for t in tracks for sg in t["segments"]}
    return centres, [(s, rows[(s.clip, s.track_id, s.frame, s.frame_end)]) for s in segs], tracks


def main(diag: Path, trk: Path) -> None:
    cfg = load_config(ROOT / "config/default.yaml")
    tcfg, acfg = cfg.team, cfg.appearance
    lcfg = dataclasses.replace(acfg, **LOWER)
    emb = ReidEmbedder(load_pinned(cfg.reid_resolve.model_record, cfg.reid_resolve.model_sha256))
    units_all = json.load(open(diag / "dev_units.json"))
    out = {}
    for match, cs in MATCHES.items():
        perm = read_json(trk / f"{match}.score.json")["permutation"]      # side A/B -> TEAM_A/TEAM_B
        raw = []
        for c in cs:
            raw += pickle.load(open(diag / "segs" / f"{CLIPS[c]}.pkl", "rb"))
        centres, labelled, tracks = labelled_segments(raw, tcfg, cfg.output.score_decimals)
        decided = [(s, row) for s, row in labelled if s.certain and not s.partial_frames
                   and row["label"] in ("TEAM_A", "TEAM_B")]
        units = [u for u in units_all if any(u["clip"] == CLIPS[c] for c in cs)]
        truth = lambda u: perm.get(u["side"])                                                  # noqa: E731
        # ---- per-frame features: fit crops (decided segments) and unit crops
        fit_want = defaultdict(list)      # (clip, frame) -> [(track, label)]
        for s, row in decided:
            for k, (f, _t, _u) in enumerate(s.evidence):
                if k % FIT_STEP == 0:
                    fit_want[(s.clip, f)].append((s.track_id, row["label"]))
        unit_want = defaultdict(list)
        for i, u in enumerate(units):
            unit_want[(u["clip"], u["frame"])].append((u["track"], i))
        fit_e, fit_l, fit_lab = [], [], []
        ue, ul = {}, {}
        for c in cs:
            clip = CLIPS[c]
            tdoc = read_json(trk / f"{c}.trk.json")
            ddoc = read_json(DETS / f"{c}_local.det.json")
            det = {fr["frame"]: [r[:4] for r in fr["detections"]] for fr in ddoc["frames"]}
            rows = {fr["frame"]: {r["track_id"]: r for r in fr["tracks"]} for fr in tdoc["frames"]}
            need = sorted({f for (cl, f) in list(fit_want) + list(unit_want) if cl == clip})
            video = VideoSource(str(V / f"{clip}.mp4"))
            first, last = need[0], need[-1]
            for f, img in C.iter_frames(video, first, last):
                if (clip, f) not in fit_want and (clip, f) not in unit_want:
                    continue
                jobs = [(tid, ("fit", lab)) for tid, lab in fit_want.get((clip, f), [])] + \
                       [(tid, ("unit", i)) for tid, i in unit_want.get((clip, f), [])]
                boxes = [rows[f][tid]["box"] for tid, _ in jobs]
                vecs = embed_boxes(emb, img, boxes)
                for (tid, (kind, x)), b, v in zip(jobs, boxes, vecs):
                    r = rows[f][tid]
                    others = [d for j, d in enumerate(det.get(f, [])) if j != r["detection_index"]]
                    lo = torso_descriptor_visible(img, b, others, lcfg, tcfg.partial_min_visible_share,
                                                  tcfg.partial_min_visible_px)
                    lo = None if lo is None else np.sqrt(lo[0])
                    if kind == "fit":
                        fit_e.append(v)
                        fit_l.append(lo)
                        fit_lab.append(x)
                    else:
                        ue[x], ul[x] = v, lo
        res = {"fit_crops": len(fit_lab), "fit_per_team": dict(Counter(fit_lab))}
        # ---- cue 2: re-ID nearest centroid
        cen = {lab: C._unit(sum(e for e, l in zip(fit_e, fit_lab) if l == lab and e is not None))
               for lab in ("TEAM_A", "TEAM_B")}
        fit_sims = [float(e @ cen[l]) for e, l in zip(fit_e, fit_lab) if e is not None]
        res["reid_fit_sim_to_own"] = {q: round(float(np.quantile(fit_sims, q)), 3) for q in (0.01, 0.05, 0.5)}
        sweep = {}
        for M in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3):
            for F in (0.0, 0.5, 0.6, 0.7):
                cnt = Counter()
                for i, u in enumerate(units):
                    if u["group"] == "answered" or ue.get(i) is None:
                        continue
                    sa, sb = float(ue[i] @ cen["TEAM_A"]), float(ue[i] @ cen["TEAM_B"])
                    lab = "TEAM_A" if sa >= sb else "TEAM_B"
                    if abs(sa - sb) < M or max(sa, sb) < F:
                        continue
                    ok = truth(u) == lab
                    cnt[(u["group"], "right" if ok else "wrong")] += 1
                sweep[f"M{M}_F{F}"] = {f"{g}:{rw}": n for (g, rw), n in sorted(cnt.items())}
        res["cue2_reid"] = sweep
        # agreement of cue 2 with today's decided answers (sanity; these are not changed)
        agree = Counter()
        for i, u in enumerate(units):
            if u["group"] == "answered" and ue.get(i) is not None and u["side"] in ("A", "B"):
                sa, sb = float(ue[i] @ cen["TEAM_A"]), float(ue[i] @ cen["TEAM_B"])
                agree[(truth(u) == ("TEAM_A" if sa >= sb else "TEAM_B"), abs(sa - sb) >= 0.1)] += 1
        res["cue2_on_answered_units"] = {f"right={a}_margin>=0.1={m}": n for (a, m), n in sorted(agree.items())}
        # ---- cue 1: lower body
        lcen = {lab: C._unit(sum(x for x, l in zip(fit_l, fit_lab) if l == lab and x is not None))
                for lab in ("TEAM_A", "TEAM_B")}
        res["lower_fit_frames"] = sum(1 for x in fit_l if x is not None)
        res["lower_separation"] = round(C.hellinger(lcen["TEAM_A"], lcen["TEAM_B"]), 3)
        own = [C.hellinger(x, lcen[l]) for x, l in zip(fit_l, fit_lab) if x is not None]
        res["lower_fit_dist_to_own"] = {q: round(float(np.quantile(own, q)), 3) for q in (0.5, 0.95, 0.99)}
        lsweep = {}
        for M in (0.05, 0.1, 0.2):
            cnt = Counter()
            for i, u in enumerate(units):
                if u["group"] == "answered" or ul.get(i) is None:
                    continue
                da, db = C.hellinger(ul[i], lcen["TEAM_A"]), C.hellinger(ul[i], lcen["TEAM_B"])
                if abs(da - db) < M or min(da, db) > tcfg.outlier_distance:
                    continue
                lab = "TEAM_A" if da < db else "TEAM_B"
                cnt[(u["group"], "right" if truth(u) == lab else "wrong")] += 1
            lsweep[f"M{M}"] = {f"{g}:{rw}": n for (g, rw), n in sorted(cnt.items())}
        res["cue1_lower"] = lsweep
        res["cue1_units_with_lower_crop"] = sum(1 for i, u in enumerate(units) if u["group"] != "answered"
                                                and ul.get(i) is not None)
        # ---- cue 3: backward fill and predecessor join (document level)
        res["cue3"] = cue3(units, tracks, cs, trk, truth)
        # ---- cue 4: short evidence, unanimous, wide margin
        c4 = {}
        unit_seg = {}
        for s, row in labelled:
            for i, u in enumerate(units):
                if u["clip"] == s.clip and u["track"] == s.track_id and s.frame <= u["frame"] <= s.frame_end:
                    unit_seg[i] = (s, row)
        for K in (2, 3, 4, 5, 6):
            for W in (0.05, 0.1, 0.2, 0.3):
                cnt, segs_ans = Counter(), set()
                for i, u in enumerate(units):
                    if u["group"] == "answered" or i not in unit_seg:
                        continue
                    s, row = unit_seg[i]
                    if row["reasons"] != ["TOO_FEW_CLEAN_FRAMES"] or centres is None or len(s.evidence) < K:
                        continue
                    votes = {C._vote(e[2], centres, tcfg) for e in s.evidence}
                    if len(votes) != 1 or "abstain" in votes:
                        continue
                    lab = votes.pop()
                    d = s.descriptor()
                    dn = C.hellinger(d, centres[0 if lab == "TEAM_A" else 1])
                    do = C.hellinger(d, centres[1 if lab == "TEAM_A" else 0])
                    if dn > tcfg.outlier_distance or do - dn < W:
                        continue
                    segs_ans.add(id(s))
                    cnt[(u["group"], "right" if truth(u) == lab else "wrong")] += 1
                c4[f"K{K}_W{W}"] = {f"{g}:{rw}": n for (g, rw), n in sorted(cnt.items())} | {"segments": len(segs_ans)}
        res["cue4_short"] = c4
        out[match] = res
        print(match, json.dumps(res)[:400], flush=True)
    (diag / "cues.json").write_text(json.dumps(out, indent=1))


def cue3(units, tracks, cs, trk, truth) -> dict:
    segs = {(t["clip"], t["track_id"]): sorted(t["segments"], key=lambda s: s["frame"]) for t in tracks}
    first_ans = {k: next((s for s in v if s["label"] in ("TEAM_A", "TEAM_B")), None) for k, v in segs.items()}
    last_ans = {k: next((s for s in reversed(v) if s["label"] in ("TEAM_A", "TEAM_B")), None) for k, v in segs.items()}
    unc_frames, birth_pred, first_frame, last_frame = defaultdict(list), {}, {}, {}
    for c in cs:
        clip = CLIPS[c]
        for fr in read_json(trk / f"{c}.trk.json")["frames"]:
            for r in fr["tracks"]:
                k = (clip, r["track_id"])
                if k not in first_frame:
                    first_frame[k] = fr["frame"]
                    birth_pred[k] = list(r["possible_predecessors"] or [])
                last_frame[k] = fr["frame"]
                if r["identity"] != "CERTAIN":
                    unc_frames[k].append(fr["frame"])
    res = {}
    for variant in ("3a_backfill", "3b_backfill_no_crowd", "3c_join_unique_pred", "3d_join_no_crowd"):
        cnt = Counter()
        for u in units:
            if u["group"] == "answered":
                continue
            k = (u["clip"], u["track"])
            lab = None
            if variant.startswith("3a") or variant.startswith("3b"):
                fa = first_ans.get(k)
                if fa and u["frame"] < fa["frame"]:
                    if variant.startswith("3a") or not any(f <= fa["frame"] for f in unc_frames[k]):
                        lab = fa["label"]
            else:
                preds = birth_pred.get(k, [])
                fa = first_ans.get(k)
                if len(preds) == 1 and (fa is None or u["frame"] < fa["frame"]):
                    pk = (u["clip"], preds[0])
                    la = last_ans.get(pk)
                    if la and (fa is None or fa["label"] == la["label"]):
                        lab = la["label"]
                        if variant.startswith("3d"):
                            crossed = any(f > la["frame_end"] for f in unc_frames[pk]) or \
                                any(f <= u["frame"] for f in unc_frames[k])
                            lab = None if crossed else lab
            if lab:
                cnt[(u["group"], "right" if truth(u) == lab else "wrong")] += 1
        res[variant] = {f"{g}:{rw}": n for (g, rw), n in sorted(cnt.items())}
    res["successors_with_one_predecessor"] = sum(1 for k, p in birth_pred.items() if len(p) == 1)
    res["successors_with_more"] = sum(1 for k, p in birth_pred.items() if len(p) > 1)
    return res


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser())
