"""Keeper candidates of a half for a labelling sheet, with no team-layer input (a gathering tool, not a rule).

    PYTHONPATH=. python records/keeper_slots_diag_2026-12-11/gather.py HALF_DIR OUT.json

A track (>= 30 boxed frames) is listed when the detector calls it goalkeeper in at least half of its frames, or its
re-ID embedding is within SIM of one of the re-ID groups formed by those goalkeeper-class tracks (so fragments of the
same people that the detector calls player are listed too). Ordered by group, then time."""
import json, sys
from pathlib import Path
import numpy as np

half, outp = Path(sys.argv[1]), sys.argv[2]
SIM = 0.6
T = []
for p in sorted((half / "compact").glob("*.npz")):
    z, e = np.load(p), np.load(half / "emb" / p.name)
    r, ids, gk = z["rows"], list(z["ids"]), list(z["names"]).index("goalkeeper")
    eid = {str(t): i for i, t in enumerate(e["ids"])}
    for i, tid in enumerate(ids):
        if str(tid) not in eid:
            continue
        rr = r[r[:, 1] == i]
        T.append({"clip": p.stem, "track": str(tid), "frame": int(rr[0, 0]), "frame_end": int(rr[-1, 0]),
                  "rows": len(rr), "gk_share": round(float((rr[:, 7] == gk).mean()), 3),
                  "h": round(float((rr[:, 5] - rr[:, 3]).mean())), "emb": e["emb"][eid[str(tid)]]})
G = sorted((t for t in T if t["gk_share"] >= 0.5 and np.linalg.norm(t["emb"]) > 0), key=lambda t: -t["rows"])
cl = []
for t in G:
    best = None
    for c in cl:
        s = float(t["emb"] @ (c["sum"] / np.linalg.norm(c["sum"])))
        if s >= SIM and (best is None or s > best[0]):
            best = (s, c)
    if best:
        best[1]["sum"] += t["emb"] * t["rows"]; best[1]["rows"] += t["rows"]; best[1]["n"] += 1
    else:
        cl.append({"sum": t["emb"] * t["rows"], "rows": t["rows"], "n": 1})
cl.sort(key=lambda c: -c["rows"])
print("tracks", len(T), "gk-class tracks", len(G), "groups (tracks, frames):", [(c["n"], c["rows"]) for c in cl[:8]])
cen = np.array([c["sum"] / np.linalg.norm(c["sum"]) for c in cl]) if cl else np.zeros((0, 1))
out = []
for t in T:
    if np.linalg.norm(t["emb"]) == 0:
        continue
    s = cen @ t["emb"] if len(cen) else np.array([0.0])
    g = int(s.argmax())
    if t["gk_share"] >= 0.5 or s[g] >= SIM:
        t["group"], t["sim"] = g, round(float(s[g]), 3)
        out.append({k: v for k, v in t.items() if k != "emb"})
out.sort(key=lambda t: (t["group"], t["clip"], t["frame"]))
print("candidates", len(out), "gk-class", sum(t["gk_share"] >= 0.5 for t in out), "by group", np.bincount([t["group"] for t in out])[:8])
json.dump(out, open(outp, "w"))
