"""Part A (measurement only): each team's look learned from its own decided players, measured on read.py's output.

Per match (nothing learned on one match is used for another; no labels are used to fit anything):
  decided   CERTAIN segments that rule 4 answered TEAM_X (no short-evidence / start-fill / crowd key): one player each,
            so every evidence frame of them (clean and partial) shows team X's kit.
  hard looks the frames of decided segments whose reading is farther than team.outlier_distance from today's centre
            of their own team (today's space).
  not a player  segments that today have a role (REFEREE_OTHER / GK_A / GK_B), a detector role hint on at least
            team.role_min_share of their observed rows, or (demo) a keeper slot holds their track: one look each
            (the segment's median reading). Labelled non-players are NOT used (they are what is scored).
  candidates segments that today are UNKNOWN with a colour-outlier reason (group e), not themselves "not a player".

Variants (space x looks):
  a_today   several looks per team in today's space: K_LOOKS k-means centres of the team's decided frames, seeded with
            the team's single centre and then the farthest frames; a look needs MIN_LOOK_FRAMES frames from at least
            MIN_LOOK_TRACKS tracks (else dropped)
  b_hue / b_grass   one centre per team (the mean of its decided segments' median readings) in the hue-only or the
            grass-relative space
  c_hue / c_grass   several looks per team in that space
Rule (every variant): a candidate is TEAM_X when its median reading is within R of an X look and farther than that
from every look of the other team and every not-a-player look by at least M, and its frames vote X (a frame votes X
under the same test) at least team.min_votes times with share >= team.min_vote_share and no frame votes the other
team. R = team.outlier_distance (0.45), M = team.short_min_margin (0.15): existing values. K_LOOKS = 3 (sun, shade,
blur), MIN_LOOK_FRAMES = team.min_segment_frames (8), MIN_LOOK_TRACKS = 2: stated before the first score.

Leave one DEV match out: for each held-out match, the variant chosen on the other two (0 wrong, 0 on non-players,
most right) is reported on the held-out match.

    python records/team_kit_looks_2026-12-15/evaluate.py dev  READ_DIR OUT.json [ROUND1_UNITS.json]
    python records/team_kit_looks_2026-12-15/evaluate.py demo READ_DIR OUT.json
"""
from __future__ import annotations

import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "records/team_kit_foreground_2026-12-14"))

import summarise as KF  # noqa: E402  (cause heuristics of the kit-foreground record)
from spana.config import load_config  # noqa: E402

CFG = load_config(ROOT / "config/default.yaml").team
R, M = CFG.outlier_distance, CFG.short_min_margin
K_LOOKS, MIN_LOOK_FRAMES, MIN_LOOK_TRACKS = 3, CFG.min_segment_frames, 2
TEAMS = ("TEAM_A", "TEAM_B")
ROLES = {"REFEREE_OTHER", "GK_A", "GK_B"}
OUTLIER = {"COLOUR_OUTLIER", "COLOUR_OUTLIER_NO_ROLE", "ROLE_HINT_CONFLICT", "ROLE_POSITION_UNSURE",
           "KEEPER_NOT_IN_SLOT", "KEEPER_SIDE_UNKNOWN"}
VARIANTS = {"a_today": ("today", True), "b_hue": ("hue", False), "b_grass": ("grass", False),
            "c_hue": ("hue", True), "c_grass": ("grass", True)}


def dist(u, v):
    return float(np.linalg.norm(u - v) / np.sqrt(2.0))


def unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def median_reading(us):
    h = np.median(np.stack([u * u for u in us]), axis=0)
    t = float(h.sum())
    return np.sqrt(h / t) if t > 0 else np.sqrt(np.full_like(h, 1.0 / h.size))


def frames(seg, space):
    return [e[space] for e in seg["evidence"] if e[space] is not None]


def decided(seg):
    return seg["certain"] and seg["label"] in TEAMS and not seg["keys"] and not seg["role_slot"]


def not_player(seg):
    return seg["label"] in ROLES or seg["role_share"] >= CFG.role_min_share or seg["role_slot"]


def candidate(seg):
    return seg["label"] == "UNKNOWN" and seg["reasons"] and seg["reasons"][0] in OUTLIER and not not_player(seg)


def single_centre(segs, space, team, today_centres):
    if space == "today":
        return today_centres[TEAMS.index(team)]
    ds = [median_reading(frames(s, space)) for s in segs if s["label"] == team and frames(s, space)]
    return unit(np.mean(ds, axis=0))


def fit_looks(segs, space, team, centre):
    pts, tr = [], []
    for s in segs:
        if s["label"] == team:
            for u in frames(s, space):
                pts.append(u)
                tr.append(s["track"])
    X = np.stack(pts)
    cs = [centre]
    while len(cs) < K_LOOKS:
        d = np.min(np.stack([np.linalg.norm(X - c, axis=1) for c in cs]), axis=0)
        cs.append(X[int(np.argmax(d))])
    C = np.stack(cs)
    for _ in range(25):
        lab = np.argmin(np.stack([np.linalg.norm(X - c, axis=1) for c in C]), axis=0)
        new = np.stack([unit(X[lab == k].mean(axis=0)) if (lab == k).any() else C[k] for k in range(len(C))])
        if np.allclose(new, C):
            break
        C = new
    lab = np.argmin(np.stack([np.linalg.norm(X - c, axis=1) for c in C]), axis=0)
    looks = []
    for k in range(len(C)):
        idx = np.flatnonzero(lab == k)
        ntr = len({tr[i] for i in idx})
        looks.append({"centre": C[k], "frames": int(len(idx)), "tracks": ntr,
                      "kept": len(idx) >= MIN_LOOK_FRAMES and ntr >= MIN_LOOK_TRACKS})
    return looks


def model(segs, space, multi, today_centres):
    dec = [s for s in segs if decided(s)]
    out = {}
    for t in TEAMS:
        c = single_centre(dec, space, t, today_centres)
        out[t] = [lk for lk in fit_looks(dec, space, t, c) if lk["kept"]] if multi else \
            [{"centre": c, "frames": None, "tracks": None, "kept": True}]
    out["NP"] = [median_reading(frames(s, space)) for s in segs if not_player(s) and frames(s, space)]
    return out


def test(u, mdl):
    """(team or None, distances)."""
    d = {t: min(dist(u, lk["centre"]) for lk in mdl[t]) for t in TEAMS}
    dnp = min((dist(u, c) for c in mdl["NP"]), default=np.inf)
    x = min(TEAMS, key=lambda t: d[t])
    y = TEAMS[1 - TEAMS.index(x)]
    ok = d[x] <= R and d[y] - d[x] >= M and dnp - d[x] >= M
    return (x if ok else None), (d["TEAM_A"], d["TEAM_B"], dnp)


def answer(seg, space, mdl):
    us = frames(seg, space)
    if len(us) < CFG.min_votes:
        return None, None, {}
    x, ds = test(median_reading(us), mdl)
    votes = Counter(test(u, mdl)[0] for u in us)
    if x is None:
        return None, ds, votes
    y = TEAMS[1 - TEAMS.index(x)]
    if votes[x] >= CFG.min_votes and votes[x] / len(us) >= CFG.min_vote_share and votes[y] == 0:
        return x, ds, votes
    return None, ds, votes


def stats_rec(seg, today_centres):
    st = [e["stats"] for e in seg["evidence"] if e["stats"]]
    med = {k: (float(np.median([x[k] for x in st if x.get(k) is not None]))
               if any(x.get(k) is not None for x in st) else None) for k in ("bg_share", "v_mean", "lap_var", "aspect")}
    us = frames(seg, "today")
    da = db = None
    if us:
        d = median_reading(us)
        da, db = dist(d, today_centres[0]), dist(d, today_centres[1])
    return {"stats": med, "truth": seg["truth"], "today": {"dA": da, "dB": db}, "clip": seg["clip"],
            "kind": "decided_team" if decided(seg) else "x", "certain": seg["certain"], "today_label": seg["label"]}


def causes(segs, today_centres):
    recs = [stats_rec(s, today_centres) for s in segs]
    ref = KF.refs(recs)
    return [KF.sort_e(r, ref[r["clip"]]) if candidate(s) else None for s, r in zip(segs, recs)]


def hard_looks(segs, today_centres):
    out = {}
    for t in TEAMS:
        c = today_centres[TEAMS.index(t)]
        fr = [(s["track"], e) for s in segs if decided(s) and s["label"] == t for e in s["evidence"]]
        hard = [(tr, e) for tr, e in fr if dist(e["today"], c) > R]
        out[t] = {"frames": len(fr), "hard": len(hard), "hard_tracks": len({tr for tr, _ in hard}),
                  "hard_partial": sum(e["partial"] for _, e in hard), "_hard": hard}
    return out


def match_eval(segs, today_centres, round1=None):
    cause = causes(segs, today_centres)
    res = {"hard_looks": {t: {k: v for k, v in x.items() if not k.startswith("_")}
                          for t, x in hard_looks(segs, today_centres).items()},
           "candidates": sum(1 for s in segs if candidate(s)),
           "e_units": sum(1 for s in segs if candidate(s) for u in s["units"] if u["team"] in TEAMS),
           "np_units_in_candidates": sum(1 for s in segs if candidate(s) for u in s["units"] if u["team"] == "NP"),
           "e_units_by_cause": dict(Counter(c for s, c in zip(segs, cause) if c for u in s["units"]
                                            if u["team"] in TEAMS)),
           "variants": {}}
    for v, (space, multi) in VARIANTS.items():
        mdl = model(segs, space, multi, today_centres)
        r = Counter()
        by_cause = defaultdict(Counter)
        answers = []
        for s, c in zip(segs, cause):
            if not candidate(s):
                continue
            x, ds, votes = answer(s, space, mdl)
            if x is None:
                continue
            ok = sum(1 for u in s["units"] if u["team"] == x)
            bad = sum(1 for u in s["units"] if u["team"] in TEAMS and u["team"] != x)
            np_ = sum(1 for u in s["units"] if u["team"] == "NP")
            r["right"] += ok
            r["wrong"] += bad
            r["on_non_players"] += np_
            r["segments"] += 1
            by_cause[c]["right"] += ok
            by_cause[c]["wrong"] += bad
            answers.append({"clip": s["clip"], "track": s["track"], "frame": s["frame"], "frame_end": s["frame_end"],
                            "answer": x, "truth": s["truth"], "cause": c, "units": len(s["units"]), "right": ok,
                            "wrong": bad, "np": np_, "d": [round(float(z), 3) for z in ds],
                            "votes": {str(k): n for k, n in votes.items()}, "seconds": s.get("seconds")})
        res["variants"][v] = {**{k: r[k] for k in ("right", "wrong", "on_non_players", "segments")},
                              "by_cause": {k: dict(x) for k, x in by_cause.items()},
                              "looks": {t: [{"frames": lk["frames"], "tracks": lk["tracks"]} for lk in mdl[t]]
                                        for t in TEAMS}, "np_looks": len(mdl["NP"]), "answers": answers}
    if round1:
        res["named"] = named(segs, cause, today_centres, round1)
    return res


def named(segs, cause, today_centres, players):
    """The named failure cases, followed by their labelled player (track ids differ between trackings)."""
    out = {}
    for name, (clip, pids) in players.items():
        rows = []
        for s in segs:
            if s["clip"] != clip or not ({u["player"] for u in s["units"]} & pids):
                continue
            row = {"track": s["track"], "frame": s["frame"], "label_today": s["label"],
                   "reason": (s["reasons"] or [None])[0], "candidate": candidate(s), "not_player_set": not_player(s)}
            for v, (space, multi) in VARIANTS.items():
                mdl = model(segs, space, multi, today_centres)
                row[v] = answer(s, space, mdl)[0] if candidate(s) else "(not a candidate)"
            rows.append(row)
        out[name] = rows
    return out


NAMED = {"FRESH_05 T000014 (keeper)": ("FRESH_05_G2_5705_midfield_1v1_duel_backpass_keeper", "T000014"),
         "FRESH_08 T000041 (keeper)": ("FRESH_08_G3_2103_attack_into_box_clearance", "T000041"),
         "FRESH_08 T000072 (referee)": ("FRESH_08_G3_2103_attack_into_box_clearance", "T000072"),
         "FRESH_02 T000022 (B player voting A)": ("FRESH_02_G1_3000_midfield_buildup_passing", "T000022")}


def dev(read: Path, out: Path, round1_units: Path) -> None:
    res = pickle.load(open(read / "dev_read.pkl", "rb"))      # this record's own output (read.py)
    r1 = json.load(open(round1_units))
    players = {}
    for name, (clip, tid) in NAMED.items():
        players[name] = (clip, {u["player"] for u in r1 if u["clip"] == clip and u["track"] == tid})
    table = {}
    for match, m in res.items():
        cents = [np.asarray(c) for c in m["centres"]]
        table[match] = {"today_reproduces_stored_max_abs": m["today_reproduces_stored_max_abs"],
                        **match_eval(m["segments"], cents, {k: v for k, v in players.items()
                                                            if any(s["clip"] == v[0] for s in m["segments"])})}
    # leave one match out
    lomo = {}
    for held in table:
        others = [m for m in table if m != held]
        ok = [v for v in VARIANTS if all(table[m]["variants"][v]["wrong"] == 0 and
                                         table[m]["variants"][v]["on_non_players"] == 0 for m in others)]
        best = max(ok, key=lambda v: (sum(table[m]["variants"][v]["right"] for m in others), -list(VARIANTS).index(v)),
                   default=None)
        lomo[held] = {"chosen_on_others": best, "held_out": None if best is None else
                      {k: table[held]["variants"][best][k] for k in ("right", "wrong", "on_non_players", "segments")}}
    table["leave_one_match_out"] = lomo
    table["players_followed"] = {k: [v[0], sorted(v[1])] for k, v in players.items()}
    json.dump(table, open(out, "w"), indent=1, default=float)
    for match, t in table.items():
        if match in ("leave_one_match_out", "players_followed"):
            continue
        print(match, "e units", t["e_units"], "np in candidates", t["np_units_in_candidates"], t["e_units_by_cause"])
        print("   hard looks", t["hard_looks"])
        for v, x in t["variants"].items():
            print(f"   {v:8s} right {x['right']:4d} wrong {x['wrong']:3d} np {x['on_non_players']:3d} segs "
                  f"{x['segments']:3d} looks {[len(l) for l in x['looks'].values()]} np_looks {x['np_looks']}")
        for name, rows in t.get("named", {}).items():
            for row in rows:
                print("   ", name, row)
    print("LOMO", json.dumps(lomo))


def demo(read: Path, out: Path) -> None:
    m = pickle.load(open(read / "demo_read.pkl", "rb"))      # this record's own output (read.py)
    cents = [np.asarray(c) for c in m["centres"]]
    t = match_eval(m["segments"], cents)
    fps = m["fps"]
    segs = m["segments"]
    t["candidate_seconds"] = round(sum(s["seconds"] for s in segs if candidate(s)), 1)
    t["candidate_observed_seconds"] = round(sum(s["observed_rows"] for s in segs if candidate(s)) / fps, 1)
    for v, x in t["variants"].items():
        x["answered_seconds"] = round(sum(a["seconds"] for a in x["answers"]), 1)
        x["answered_observed_seconds"] = round(sum(s["observed_rows"] for s in segs for a in x["answers"]
                                                   if (s["clip"], s["track"], s["frame"]) ==
                                                   (a["clip"], a["track"], a["frame"])) / fps, 1)
    json.dump(t, open(out, "w"), indent=1, default=float)
    print("demo candidates", t["candidates"], "seconds", t["candidate_seconds"], t["candidate_observed_seconds"])
    print("   hard looks", t["hard_looks"])
    for v, x in t["variants"].items():
        print(f"   {v:8s} segs {x['segments']:3d} answered {x['answered_seconds']} s "
              f"(observed {x['answered_observed_seconds']} s) looks {[len(l) for l in x['looks'].values()]} "
              f"np_looks {x['np_looks']}")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "dev":
        dev(Path(sys.argv[2]).expanduser(), Path(sys.argv[3]).expanduser(),
            Path(sys.argv[4] if len(sys.argv) > 4 else "~/spana-unknown-v2/diag/dev_units.json").expanduser())
    else:
        demo(Path(sys.argv[2]).expanduser(), Path(sys.argv[3]).expanduser())
