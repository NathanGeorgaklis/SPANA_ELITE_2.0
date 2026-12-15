"""Which test of the rule stops each candidate (evaluate.py's rule, first failing test), per variant, in seconds of
observed rows (demo) or units (DEV). Measurement only.

    python records/team_kit_looks_2026-12-15/blocking.py READ_DIR OUT.json
"""
import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as E  # noqa: E402


def why(seg, space, mdl):
    us = E.frames(seg, space)
    if len(us) < E.CFG.min_votes:
        return "too_few_frames"
    d = E.median_reading(us)
    dt = {t: min(E.dist(d, lk["centre"]) for lk in mdl[t]) for t in E.TEAMS}
    dnp = min((E.dist(d, c) for c in mdl["NP"]), default=np.inf)
    x = min(E.TEAMS, key=lambda t: dt[t])
    y = E.TEAMS[1 - E.TEAMS.index(x)]
    if dt[x] > E.R:
        return "far_from_every_team_look"
    if dt[y] - dt[x] < E.M:
        return "other_team_look_too_close"
    if dnp - dt[x] < E.M:
        return "not_a_player_look_too_close"
    a, _ds, _v = E.answer(seg, space, mdl)
    return "answered" if a else "frame_votes"


def main(read, out):
    res = {}
    sets = []
    if (read / "dev_read.pkl").exists():   # this record's own outputs (read.py)
        for m, x in pickle.load(open(read / "dev_read.pkl", "rb")).items():
            sets.append((m, x, lambda s: sum(1 for u in s["units"] if u["team"] in E.TEAMS), "units"))
    if (read / "demo_read.pkl").exists():
        x = pickle.load(open(read / "demo_read.pkl", "rb"))
        sets.append(("demo", x, lambda s, fps=x["fps"]: s["observed_rows"] / fps, "seconds"))
    for name, x, w, unit in sets:
        cents = [np.asarray(c) for c in x["centres"]]
        segs = x["segments"]
        res[name] = {"unit": unit}
        for v, (space, multi) in E.VARIANTS.items():
            mdl = E.model(segs, space, multi, cents)
            c = defaultdict(float)
            for s in segs:
                if E.candidate(s):
                    c[why(s, space, mdl)] += w(s)
            res[name][v] = {k: round(val, 1) for k, val in sorted(c.items())}
        print(name, unit, json.dumps(res[name]))
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser())
