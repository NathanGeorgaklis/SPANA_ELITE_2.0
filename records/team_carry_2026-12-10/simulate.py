"""Offline simulation (read-only): what would a track-level CARRY of the team answer cost on DEV?

    PYTHONPATH=. python records/team_carry_2026-12-10/simulate.py --teams DIR --tracks DIR --out sim.json

For every unit of tools.team_score (labelled frame x observed track with one unambiguous GT id) that has NO decided
answer today, the simulated answer is taken from another decided TEAM_A / TEAM_B segment of the SAME track id:
  forward   the nearest decided team segment that ended before the frame
  backward  the nearest decided team segment that starts after the frame (only when no earlier one exists)
  between   only when the nearest decided team segments before AND after agree
Reported per variant: new answers, wrong, and each wrong case. Truth and permutation as in tools.team_score.
Nothing is written to a spana.teams document; no rule exists yet."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from tools.benchmark import load_frozen
from tools.target_score import attributions
from tools.team_score import _label, _labels_by_track, _perm, load_sides

MATCH = {"DEV_G1": ["F02"], "DEV_G2": ["F05"], "DEV_G3": ["F07", "F08"]}
CLIPS = {"F02": "FRESH_02_G1_3000_midfield_buildup_passing", "F05": "FRESH_05_G2_5705_midfield_1v1_duel_backpass_keeper",
         "F07": "FRESH_07_G3_1205_midfield_passing_switch", "F08": "FRESH_08_G3_2103_attack_into_box_clearance"}
TEAM = ("TEAM_A", "TEAM_B")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teams", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {v: {"new": Counter(), "wrong": Counter(), "cases": []} for v in ("forward", "forward+backward", "between")}
    base = Counter()
    for match, shorts in MATCH.items():
        teams = json.loads((Path(a.teams) / f"{match}.teams.json").read_text())
        units = []
        for c in shorts:
            name = CLIPS[c]
            tdoc = json.loads((Path(a.tracks) / f"{c}.trk.json").read_text())
            _f, gt = load_frozen(Path("data/labels") / name / "v1")
            _s, sides = load_sides(Path("data/labels") / name / "v1")
            segs = _labels_by_track(teams, name)
            rows = {fr["frame"]: {t["track_id"]: t for t in fr["tracks"]} for fr in tdoc["frames"]}
            for f, m in sorted(attributions(gt, tdoc).items()):
                for tid, (pid, amb) in sorted(m.items()):
                    if pid is None or amb:
                        continue
                    pred, why = _label(segs, tid, f)
                    dec = [s for s in segs.get(tid, ()) if s["label"] in TEAM]
                    before = [s for s in dec if s["frame_end"] < f]
                    after = [s for s in dec if s["frame"] > f]
                    units.append({"clip": c, "frame": f, "track": tid, "player": pid, "side": sides[pid], "pred": pred,
                                  "reason": why, "identity": rows[f][tid]["identity"],
                                  "confirmed": rows[f][tid]["confirmed"],
                                  "prev": before[-1] if before else None, "next": after[0] if after else None})
        perm, _ = _perm(units)
        for u in units:
            truth = perm.get(u["side"])          # None for keepers / referees: any team answer there is wrong
            base[(u["clip"], "units")] += 1
            if u["pred"] != "UNKNOWN":
                base[(u["clip"], "answered")] += 1
                continue
            p, n = u["prev"], u["next"]
            sim = {"forward": p["label"] if p else None,
                   "forward+backward": p["label"] if p else (n["label"] if n else None),
                   "between": p["label"] if p and n and p["label"] == n["label"] else None}
            for v, lab in sim.items():
                if lab is None:
                    continue
                res[v]["new"][u["clip"]] += 1
                if lab != truth:
                    res[v]["wrong"][u["clip"]] += 1
                    src = p if (p and v != "between") or (v == "between") else n
                    res[v]["cases"].append({k: u[k] for k in ("clip", "frame", "track", "player", "side", "reason",
                                                               "identity", "confirmed")}
                                           | {"carried": lab, "truth": truth,
                                              "from_segment": [src["frame"], src["frame_end"], src["identity"]],
                                              "gap_frames": u["frame"] - src["frame_end"] if src is p else src["frame"] - u["frame"]})
    out = {"baseline": {f"{c}:{k}": v for (c, k), v in sorted(base.items())},
           "variants": {v: {"new": dict(r["new"]), "new_total": sum(r["new"].values()), "wrong": dict(r["wrong"]),
                            "wrong_total": sum(r["wrong"].values()), "cases": r["cases"]} for v, r in res.items()}}
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True))
    print(json.dumps({"baseline": out["baseline"],
                      **{v: {k: r[k] for k in ("new", "new_total", "wrong", "wrong_total")}
                         for v, r in out["variants"].items()}}, indent=1))
    for v, r in out["variants"].items():
        for c in r["cases"]:
            print(v, c)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
