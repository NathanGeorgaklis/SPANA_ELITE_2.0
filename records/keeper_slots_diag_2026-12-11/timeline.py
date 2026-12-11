"""Part A, steps 1-2: each keeper's timeline in the half from the fragments set by eye, and every break with a cause.

    PYTHONPATH=. python records/keeper_slots_diag_2026-12-11/timeline.py HALF_DIR CAND.json OUT.json

Keepers are named K1 / K2 here (the two people the contact sheets show in the two goalkeeper kits); which is which is
in the by-eye lists below (indices into CAND.json, set from `sheets/cand_*.jpg`; '?' = the crop also shows another
player, kept and counted separately). A crop certifies the fragment's middle frame only.
Break causes between consecutive fragments of one keeper (first that applies):
  PIECE      the two fragments are in different 180 s pieces (tracking restarts there: an artefact of this run)
  NO_GAP     the next fragment starts within `NO_GAP_S` of the last box: the track id changed under him
  PAN_AWAY   his last position, carried by the camera motion, is outside the picture for most of the gap
  UNCERTAIN  the fragment ended IDENTITY_UNCERTAIN, or the next one starts so (crowd / overlap)
  OTHER_BOX  during the gap an observed box of another track sits on his carried position (he is boxed, on a track
             that is not in his list: a short track, one with no kit evidence, or a neighbour's)
  NO_BOX     no observed box at his carried position: the detector / tracker has no box for him"""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np

K1 = "0 5 12 13 14 15 16 17? 18 19 20 21 22 23 24 27 28 30 36? 38 39 40? 41 42 53 57 59 125 127 128 145 149 151 155 156 " \
     "160 164 165 166? 169 173 174 176 177? 179 181 182 183 184 186 187 188 189 198 200 204 205? 206 207 229 232 244 246"
K2 = "2 3 4 6 7 9 10 11 25 29 32 33 34 35? 44 45 46 47 48 49 50 54 56 60 67 70 72 75? 77 81 82 92 94 98 105 107 108 " \
     "109 110 111 112 114 117? 118 119 129 139 140 143 152 153 157 159 167 190 191 192 193 196 209 216 228 233 234 235 " \
     "236 237 238 240 241 242? 247 251"
FPS, NO_GAP_S, NEAR = 60.0, 0.5, 1.0     # NEAR: carried point within this many box heights of a box's foot point

half, cand, outp = Path(sys.argv[1]), json.load(open(sys.argv[2])), sys.argv[3]
data = {}


def piece(n):
    if n not in data:
        z = np.load(half / "compact" / f"{n}.npz")
        data[n] = (z["rows"], list(z["ids"]), z["cams"].reshape(-1, 2, 3))
    return data[n]


def carried(cams, f0, f1, p):
    """p (x, y) at frame f0 -> its picture position at every frame f0+1 .. f1."""
    A = lambda M: np.vstack([M, [0, 0, 1]])
    w = np.linalg.inv(A(cams[f0])) @ np.array([p[0], p[1], 1.0])
    return np.array([(A(cams[f]) @ w)[:2] for f in range(f0 + 1, f1 + 1)])


out = {}
for name, spec in (("K1", K1), ("K2", K2)):
    frs = []
    for tok in spec.split():
        it = dict(cand[int(tok.rstrip("?"))])
        it["mixed"] = tok.endswith("?")
        it["t0"] = int(it["clip"][-5:]) + it["frame"] / FPS
        frs.append(it)
    frs.sort(key=lambda x: x["t0"])
    breaks, causes = [], Counter()
    for a, b in zip(frs[:-1], frs[1:]):
        gap = (int(b["clip"][-5:]) - int(a["clip"][-5:])) + (b["frame"] - a["frame_end"]) / FPS
        br = {"after": [a["clip"], a["track"], a["frame_end"]], "next": [b["clip"], b["track"], b["frame"]],
              "gap_s": round(gap, 2)}
        if a["clip"] != b["clip"]:
            br["cause"] = "PIECE"
        else:
            rows, ids, cams = piece(a["clip"])
            ra = rows[rows[:, 1] == ids.index(a["track"])]
            rb = rows[rows[:, 1] == ids.index(b["track"])]
            last, first = ra[-1], rb[0]
            foot = ((last[2] + last[4]) / 2, last[5])
            h = last[5] - last[3]
            f0, f1 = int(last[0]), int(first[0])
            if f1 <= f0:
                br["cause"], br["overlap_frames"] = "NO_GAP", f0 - f1 + 1
            else:
                path = carried(cams, f0, f1, foot)
                inside = (path[:, 0] >= 0) & (path[:, 0] <= 1920)
                br["in_view_share"] = round(float(inside.mean()), 2)
                br["reach_h"] = round(float(np.hypot(*(path[-1] - ((first[2] + first[4]) / 2, first[5]))) / max(h, 1)), 2)
                if gap <= NO_GAP_S:
                    br["cause"] = "NO_GAP"
                elif inside.mean() < 0.5:
                    br["cause"] = "PAN_AWAY"
                elif ra[-min(30, len(ra)):, 6].mean() < 0.5 or rb[:min(30, len(rb)), 6].mean() < 0.5:
                    br["cause"] = "UNCERTAIN"
                else:
                    hit = tot = 0
                    for k, f in enumerate(range(f0 + 1, f1)):
                        if not inside[k]:
                            continue
                        tot += 1
                        fr = rows[rows[:, 0] == f]
                        if len(fr) and (np.hypot((fr[:, 2] + fr[:, 4]) / 2 - path[k, 0], fr[:, 5] - path[k, 1])
                                        <= NEAR * h).any():
                            hit += 1
                    br["boxed_share_in_gap"] = round(hit / tot, 2) if tot else None
                    br["cause"] = "OTHER_BOX" if tot and hit / tot >= 0.5 else "NO_BOX"
        causes[br["cause"]] += 1
        breaks.append(br)
    rows_total = sum(f["rows"] for f in frs)
    span = frs[-1]["t0"] + (frs[-1]["frame_end"] - frs[-1]["frame"]) / FPS - frs[0]["t0"]
    out[name] = {"fragments": len(frs), "mixed_fragments": sum(f["mixed"] for f in frs), "boxed_frames": rows_total,
                 "boxed_s": round(rows_total / FPS, 1), "first_s": round(frs[0]["t0"], 1), "span_s": round(span, 1),
                 "pieces": sorted({f["clip"][-5:] for f in frs}), "gk_class_share": round(
                     sum(f["gk_share"] * f["rows"] for f in frs) / rows_total, 3),
                 "certain_share": round(sum(f["certain"] * f["rows"] for f in frs) / rows_total, 3),
                 "extreme_share": round(sum(f["extreme"] * f["rows"] for f in frs) / rows_total, 3),
                 "team_labels": dict(Counter(f["team"] for f in frs)), "causes": dict(causes),
                 "gap_s_by_cause": {c: round(sum(b["gap_s"] for b in breaks if b["cause"] == c), 1) for c in causes},
                 "longest_gap_s": max(b["gap_s"] for b in breaks), "breaks": breaks,
                 "list": [{k: f[k] for k in ("clip", "track", "frame", "frame_end", "rows", "gk_share", "certain",
                                             "extreme", "cx", "h", "kit", "team", "mixed")} for f in frs]}
    print(name, {k: v for k, v in out[name].items() if k not in ("breaks", "list")})
json.dump(out, open(outp, "w"), indent=1)
