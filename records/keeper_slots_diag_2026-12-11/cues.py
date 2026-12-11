"""Part A, step 3: how well each cue separates the two keepers from everyone else, and how many breaks it bridges.

    PYTHONPATH=. python records/keeper_slots_diag_2026-12-11/cues.py HALF_DIR OUT.json

Truth = the by-eye fragment lists of timeline.py (mixed '?' fragments left out of the keeper side AND of the others).
Every other track of the half with >= 30 observed rows is "other" (outfield players, referees, staff, crowd)."""
import json, sys
from pathlib import Path
import numpy as np

half, outp = Path(sys.argv[1]), sys.argv[2]
T = json.load(open(half / "table.json"))["tracks"]
TL = json.load(open(half / "timeline.json"))
who = {}
for k in ("K1", "K2"):
    for f in TL[k]["list"]:
        who[(f["clip"], f["track"])] = "MIX" if f["mixed"] else k
E, MV = {}, {}
for p in sorted((half / "emb").glob("*.npz")):
    z = np.load(p)
    for i, t in enumerate(z["ids"]):
        E[(p.stem, str(t))] = z["emb"][i]; MV[(p.stem, str(t))] = z["move"][i]
for t in T:
    key = (t["clip"], t["track"])
    t["who"] = who.get(key, "OTHER"); t["emb"] = E[key]; t["move"] = MV[key]
    t["t0"] = int(t["clip"][-5:]) + t["frame"] / 60.0; t["t1"] = int(t["clip"][-5:]) + t["frame_end"] / 60.0
keep = [t for t in T if t["who"] in ("K1", "K2")]
oth = [t for t in T if t["who"] == "OTHER"]
out = {"tracks": {"K1": sum(t["who"] == "K1" for t in T), "K2": sum(t["who"] == "K2" for t in T), "other": len(oth)}}


def sep(name, fk, fo, thr_list, ge=True):
    """Row-weighted share of keeper rows kept and number of other tracks let in at each threshold."""
    res = []
    kr = sum(t["rows"] for t in keep)
    for th in thr_list:
        ok = (lambda v: v >= th) if ge else (lambda v: v <= th)
        k = sum(t["rows"] for t in keep if fk(t) is not None and ok(fk(t)))
        kt = sum(1 for t in keep if fk(t) is not None and ok(fk(t)))
        o = sum(1 for t in oth if fo(t) is not None and ok(fo(t)))
        orow = sum(t["rows"] for t in oth if fo(t) is not None and ok(fo(t)))
        res.append({"thr": th, "keeper_rows": round(k / kr, 3), "keeper_tracks": kt, "other_tracks": o, "other_rows": orow})
    out[name] = res
    print(name); [print("  ", r) for r in res]


nn = lambda v: None if v is None or np.isnan(v) else float(v)
sep("detector_gk_share>=", lambda t: t["gk_share"], lambda t: t["gk_share"], [0.5, 0.8, 0.95])
sep("extreme_in_picture_share>=", lambda t: t["extreme"], lambda t: t["extreme"], [0.3, 0.5, 0.8])
sep("move_step_median_h<= (1 s, camera-compensated)", lambda t: nn(t["move"][0]), lambda t: nn(t["move"][0]), [0.1, 0.2, 0.4], ge=False)
sep("move_range_10s_h<=", lambda t: nn(t["move"][2]), lambda t: nn(t["move"][2]), [1.0, 2.0, 4.0], ge=False)
kd = lambda t: None if "kit_dist" not in t else min(t["kit_dist"])
sep("kit_distance_to_a_keeper_colour<=", kd, kd, [0.25, 0.35, 0.45], ge=False)
# movement distribution
for nm, i in (("step_median_h", 0), ("step_p90_h", 1), ("range_10s_h", 2)):
    a = np.array([t["move"][i] for t in keep], float); b = np.array([t["move"][i] for t in oth], float)
    out["move_" + nm] = {"keeper_q": [round(float(x), 2) for x in np.nanpercentile(a, [25, 50, 75, 90])],
                         "other_q": [round(float(x), 2) for x in np.nanpercentile(b, [10, 25, 50, 75])],
                         "keeper_measured": int((~np.isnan(a)).sum()), "other_measured": int((~np.isnan(b)).sum())}
    print("move", nm, out["move_" + nm])

# re-ID: similarity distributions
emb = lambda ts: np.array([t["emb"] for t in ts])
K = {k: [t for t in keep if t["who"] == k and np.linalg.norm(t["emb"]) > 0] for k in ("K1", "K2")}
O = [t for t in oth if np.linalg.norm(t["emb"]) > 0 and t["rows"] >= 120]
S = {}
for k in K:
    A = emb(K[k]); same = A @ A.T; iu = np.triu_indices(len(A), 1)
    othk = emb(K["K2" if k == "K1" else "K1"]); S[k] = {
        "same_keeper_q": [round(float(x), 3) for x in np.percentile(same[iu], [5, 25, 50, 75])],
        "to_other_keeper_q": [round(float(x), 3) for x in np.percentile(A @ othk.T, [50, 75, 95, 99])],
        "to_others_q": [round(float(x), 3) for x in np.percentile(A @ emb(O).T, [50, 75, 95, 99, 99.9])]}
    print("reid", k, S[k])
out["reid"] = S

# bridging test: for every keeper fragment, the next fragment of the same keeper within the same piece is the truth.
# Candidates = every track of that piece (>= 30 rows) that starts after the fragment's end - 0.5 s and before the true
# next fragment's start + 30 s. Rules scored: (a) re-ID best match, (b) best match with margin >= M over the runner-up
# and similarity >= S, (c) (b) restricted to candidates with detector gk share >= 0.5, (d) mutual best.
by_clip = {}
for t in T:
    if np.linalg.norm(t["emb"]) > 0:
        by_clip.setdefault(t["clip"], []).append(t)
res = {r: {"right": 0, "wrong": 0, "none": 0} for r in ("best", "best_margin", "best_margin_gk", "mutual_margin",
                                                           "mutual_margin_slow")}
wrongs, n = [], 0
for k in ("K1", "K2"):
    fr = sorted(K[k], key=lambda t: t["t0"])
    for a, b in zip(fr[:-1], fr[1:]):
        if a["clip"] != b["clip"]:
            continue
        n += 1
        cands = [c for c in by_clip[a["clip"]] if c is not a and a["t1"] - 0.5 <= c["t0"] <= b["t0"] + 30
                 and c["who"] != "MIX"]
        sims = np.array([float(a["emb"] @ c["emb"]) for c in cands])
        order = np.argsort(-sims)

        def judge(rule, pick):
            if pick is None:
                res[rule]["none"] += 1
            elif pick["who"] == k:
                res[rule]["right"] += 1
            else:
                res[rule]["wrong"] += 1
                wrongs.append([rule, k, a["clip"], a["track"], pick["track"], pick["who"]])
        best = cands[order[0]]
        margin = sims[order[0]] - (sims[order[1]] if len(order) > 1 else -1)
        judge("best", best)
        strong = sims[order[0]] >= 0.6 and margin >= 0.05
        judge("best_margin", best if strong else None)
        g = [i for i in order if cands[i]["gk_share"] >= 0.5]
        gm = (sims[g[0]] - (sims[g[1]] if len(g) > 1 else -1)) if g else 0
        judge("best_margin_gk", cands[g[0]] if g and sims[g[0]] >= 0.6 and gm >= 0.05 else None)
        # mutual: among earlier tracks ending before best starts (same piece, within 60 s), is `a` best's best?
        prev = [c for c in by_clip[a["clip"]] if c is not best and best["t0"] - 60 <= c["t1"] <= best["t0"] + 0.5]
        mutual = bool(prev) and max(prev, key=lambda c: float(best["emb"] @ c["emb"])) is a
        judge("mutual_margin", best if strong and mutual else None)
        slow = not np.isnan(best["move"][0]) and best["move"][0] <= 0.4 or np.isnan(best["move"][0])
        judge("mutual_margin_slow", best if strong and mutual and slow else None)
out["bridging"] = {"breaks_within_piece": n, "rules": res, "wrong": wrongs}
print("bridging", n, res); [print("  wrong", w) for w in wrongs[:30]]
json.dump(out, open(outp, "w"), indent=1)
