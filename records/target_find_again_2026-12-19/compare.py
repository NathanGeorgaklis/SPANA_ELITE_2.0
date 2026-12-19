"""Compare today's DEV target score with the find-again score (tools/target_score reports + per-player documents).

    python records/target_find_again_2026-12-19/compare.py OUT_DIR     # OUT_DIR/base, OUT_DIR/on from run_dev.sh

Prints and writes OUT_DIR/compare.json: correct / wrong / unverified labelled frames (all, outfield, goalkeeper by
data/labels/<clip>/teams_v1/sides.json), frames right today that are no longer right, and each find with its
labelled frames right / wrong / unverified.
"""
import json
import sys
from pathlib import Path

from tools.benchmark import load_frozen
from tools.target_score import attributions
from spana.artifacts import read_json

O = Path(sys.argv[1])
rep = {v: json.loads((O / v / "unaided.json").read_text()) for v in ("base", "on")}
finds = json.loads((O / "on" / "finds.json").read_text())
man = json.loads((O / "manifest.json").read_text())
tot = {v: {g: {"correct": 0, "wrong": 0, "unverified": 0, "labelled": 0} for g in ("all", "outfield", "goalkeeper")}
       for v in rep}
lost_right, rows = 0, []
for c in man["clips"]:
    name = c["clip"]
    _, gt = load_frozen(Path("data/labels") / name / "v1")
    sides = json.loads((Path("data/labels") / name / "teams_v1" / "sides.json").read_text())["sides"]
    tdoc = read_json(c["tracks"])
    attr = attributions(gt, tdoc)
    for pid in sorted(c["targets"]):
        docs = {v: json.loads((O / v / "docs" / f"{name}.player{pid}.target.json").read_text()) for v in rep}
        group = "goalkeeper" if sides.get(pid, "").startswith("GK") else "outfield"
        verdict = {}
        for v, d in docs.items():
            ans = {fr["frame"]: fr for fr in d["frames"]}
            for f in gt.frames:
                fr = ans.get(f)
                if fr is None:
                    continue
                if fr["state"] != "TARGET":
                    verdict[(v, f)] = None
                    continue
                p, amb = attr[f].get(fr["track_id"], (None, False))
                verdict[(v, f)] = "unverified" if p is None or amb else "correct" if p == pid else "wrong"
        for (v, f), r in verdict.items():
            for g in ("all", group):
                tot[v][g]["labelled"] += 1
                if r:
                    tot[v][g][r] += 1
        lost_right += sum(1 for (v, f), r in verdict.items() if v == "base" and r == "correct"
                          and verdict.get(("on", f)) != "correct")
        for fd in finds[name][pid]["finds"]:
            fs = {a[0] for a in fd["answers"]}
            got = [verdict[("on", f)] for f in gt.frames if f in fs and ("on", f) in verdict]
            rows.append({"clip": name, "player": pid, "group": group, "track": fd["track_id"], "from": fd["from_frame"],
                         "to": fd["to_frame"], "ended": fd["ended"], "scores": fd["evidence"]["scores"],
                         "seconds": fd["evidence"]["seconds"], "seconds_answered": round(len(fs) / tdoc["video"]["fps"], 2),
                         "labelled": {k: got.count(k) for k in ("correct", "wrong", "unverified")}})
pooled = {v: {k: sum(c["pooled"][k] for c in r["clips"]) for k in ("correct", "wrong", "unverified")} for v, r in rep.items()}
out = {"scorer": pooled, "by_group": tot, "right_today_no_longer_right": lost_right, "finds": rows}
(O / "compare.json").write_text(json.dumps(out, indent=1))
print("tools.target_score pooled:", pooled)
for v in tot:
    print(v, {g: {k: x[k] for k in ("correct", "wrong", "unverified")} for g, x in tot[v].items()})
print("right today, no longer right:", lost_right)
for r in rows:
    print(" ", r["clip"][:8], "player", r["player"], r["group"], r["track"], r["from"], "-", r["to"], r["ended"],
          r["scores"], "vs", r["seconds"], f'{r["seconds_answered"]} s', r["labelled"])
