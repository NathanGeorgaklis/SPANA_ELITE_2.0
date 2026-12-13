"""Part A, step 1: one row per track of the half with the cues, and the keeper-candidate fragments.

    PYTHONPATH=. python records/keeper_slots_diag_2026-12-11/table.py HALF_DIR OUT.json

A gathering tool for inspection, NOT a rule: a track is listed as a keeper candidate when its torso colour is near
one of the two keeper colour groups of the half (found from the detector's goalkeeper-class tracks) or the detector
calls it goalkeeper in at least half of its frames. The truth is then set by eye from the contact sheets."""
import json, pickle, sys
from pathlib import Path
import numpy as np
from spana.teams.classifier import hellinger

half, outp = Path(sys.argv[1]), Path(sys.argv[2])
tracks = []
for p in sorted((half / "compact").glob("*.npz")):
    n = p.stem
    z = np.load(p, allow_pickle=False)
    r, ids, names = z["rows"], z["ids"], list(z["names"])
    gk = names.index("goalkeeper")
    meta, segs = pickle.load(open(half / "segs" / f"{n}.pkl", "rb"))
    desc = {}
    for s in segs:
        if s.evidence:
            d0 = desc.get(s.track_id)
            if d0 is None or len(s.evidence) > d0[1]:
                desc[s.track_id] = (s.descriptor(), len(s.evidence))
    # per frame: extreme-ness among confirmed observed boxes
    order = np.argsort(r[:, 0], kind="stable")
    r = r[order]
    cx = (r[:, 2] + r[:, 4]) / 2
    fstart = np.r_[0, np.flatnonzero(np.diff(r[:, 0])) + 1, len(r)]
    ext = np.zeros(len(r), bool)
    for a, b in zip(fstart[:-1], fstart[1:]):
        if b - a >= 4:
            xs = cx[a:b]
            ext[a + xs.argmin()] = True
            ext[a + xs.argmax()] = True
    for i, tid in enumerate(ids):
        m = r[:, 1] == i
        k = int(m.sum())
        if k < 30:
            continue
        rr = r[m]
        d = desc.get(str(tid))
        tracks.append({"clip": n, "track": str(tid), "frame": int(rr[0, 0]), "frame_end": int(rr[-1, 0]), "rows": k,
                       "gk_share": round(float((rr[:, 7] == gk).mean()), 3),
                       "certain": round(float(rr[:, 6].mean()), 3), "extreme": round(float(ext[m].mean()), 3),
                       "cx": round(float(cx[m].mean())), "h": round(float((rr[:, 5] - rr[:, 3]).mean())),
                       "desc": None if d is None else [round(float(x), 5) for x in d[0]], "ev": 0 if d is None else d[1]})
print("tracks with >= 30 observed rows:", len(tracks), "with kit evidence:", sum(1 for t in tracks if t["desc"]))
# keeper colour groups: greedy at 0.45 over tracks the detector calls goalkeeper (>= 0.6), longest first
seeds = sorted((t for t in tracks if t["desc"] and t["gk_share"] >= 0.6), key=lambda t: -t["ev"])
groups = []
for t in seeds:
    for g in groups:
        if hellinger(np.array(t["desc"]), g["d"]) <= 0.45:
            g["n"] += 1; g["rows"] += t["rows"]
            break
    else:
        groups.append({"d": np.array(t["desc"]), "n": 1, "rows": t["rows"]})
groups.sort(key=lambda g: -g["rows"])
print("gk-class colour groups (tracks, rows):", [(g["n"], g["rows"]) for g in groups[:8]])
for t in tracks:
    t["kit"] = None
    if t["desc"]:
        ds = [float(hellinger(np.array(t["desc"]), g["d"])) for g in groups[:2]]
        t["kit_dist"] = [round(x, 3) for x in ds]
        if min(ds) <= 0.45:
            t["kit"] = int(np.argmin(ds))
    del t["desc"]
cand = [t for t in tracks if t["kit"] is not None or t["gk_share"] >= 0.5]
print("candidates:", len(cand), "by kit group:", [sum(1 for t in cand if t["kit"] == k) for k in (0, 1)],
      "gk-class only:", sum(1 for t in cand if t["kit"] is None))
json.dump({"tracks": tracks, "candidates": cand}, open(outp, "w"))
