"""Part B bar (DECISIONS 2026-12-17) from the one run of run_partb.sh: without vs with the automatic bridges.

    python records/target_through_crowds_2026-12-17/compare_partb.py SCORE_DIR STAGE_DIR OUT.json
"""
import json
import sys
from collections import Counter
from pathlib import Path

S, G, OUT = (Path(x).expanduser() for x in sys.argv[1:4])


def players(doc):
    return {(c["clip"], p["player"]): p for c in doc["clips"] for p in c["per_player"] if p.get("selected")}


res = {}
for mode in ("unaided", "reviewer"):
    off, on = (players(json.loads((S / v / f"{mode}.json").read_text())) for v in ("off", "on"))
    rows, lower = [], []
    tot = Counter()
    for k in sorted(off):
        a, b = off[k], on[k]
        r = {"clip": k[0], "player": k[1], "correct_off": a["correct"], "correct_on": b["correct"],
             "wrong_off": a["wrong"], "wrong_on": b["wrong"],
             "wrong_absent_off": a["answers_while_absent_on_other_player"],
             "wrong_absent_on": b["answers_while_absent_on_other_player"],
             "scored_frames": b["scored_frames"]}
        rows.append(r)
        for x in ("correct_off", "correct_on", "wrong_off", "wrong_on", "wrong_absent_off", "wrong_absent_on",
                  "scored_frames"):
            tot[x] += r[x]
        if r["correct_on"] < r["correct_off"]:
            lower.append(k)
        if mode == "reviewer":
            for v, p in (("off", a), ("on", b)):
                tot[f"actions_{v}"] += sum(p["actions"].values())
    res[mode] = {"totals": dict(tot), "players_lower": lower, "players": len(rows),
                 "players_higher": sum(1 for r in rows if r["correct_on"] > r["correct_off"]), "rows": rows}
bridges = json.loads((G / "bridges.json").read_text())
log = json.loads((G / "stage_log.json").read_text())
res["stage"] = {"bridges": sum(len(v) for c in bridges.values() for v in c.values()),
                "dev_bridges": sum(len(v) for c, d in bridges.items() if c != "DEMO" for v in d.values()),
                "tries": dict(Counter(f"{r['result']}:{r['reason']}" for r in log)),
                "rounds": max((r["round"] for r in log), default=-1) + 1,
                "gpu_s_run": round(sum(r.get("gpu_s", 0) for r in log if not r.get("reused")), 1),
                "gpu_s_reused": round(sum(r.get("gpu_s", 0) for r in log if r.get("reused")), 1)}
OUT.write_text(json.dumps(res, indent=1))
for mode in ("unaided", "reviewer"):
    print(mode, json.dumps(res[mode]["totals"]), "lower:", res[mode]["players_lower"], "higher:", res[mode]["players_higher"])
print(json.dumps(res["stage"], indent=1))
