"""Numbers of the one BROADCAST_LOOK run (no picture, no video): TARGET seconds today and with the finds, every new
TARGET stretch, and each search's outcome.

    python records/target_find_again_2026-12-19/broadcast_numbers.py TODAY_DOCS_DIR OUT_DIR   # writes OUT_DIR/numbers.json
"""
import json
import sys
from pathlib import Path

from spana.artifacts import read_json, validate_target
from spana.identity.find_again import restore

D, O = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
out = {"pieces": {}, "total": {"length_s": 0.0, "target_s_today": 0.0, "target_s_with_finds": 0.0}}
for p in sorted((O / "docs").glob("*.target.json")):
    name = p.name.split(".")[0]
    new, old = read_json(p), read_json(D / p.name)
    tdoc = read_json(D / f"{name}.trk.json")
    validate_target(new, tdoc)
    fps = new["video"]["fps"]
    same = restore(new["frames"], new["finds"]) == old["frames"]
    n_old = sum(f["state"] == "TARGET" for f in old["frames"])
    n_new = sum(f["state"] == "TARGET" for f in new["frames"])
    log = json.loads((O / "finds" / f"{name}.finds.json").read_text())["log"]
    out["pieces"][name] = {
        "length_s": round(len(new["frames"]) / fps, 1), "target_s_today": round(n_old / fps, 1),
        "target_s_with_finds": round(n_new / fps, 1), "todays_answers_unchanged": same,
        "finds": [{"track": f["track_id"], "from": f["from_frame"], "to": f["to_frame"], "ended": f["ended"],
                   "seconds": round(len(f["answers"]) / fps, 1), "last_target_frame": f["last_target_frame"],
                   "scores": f["evidence"]["scores"], "seconds_best": f["evidence"]["seconds"],
                   "candidates": f["evidence"]["candidates"], "ruled_out": f["evidence"]["ruled_out"],
                   "dropped": f["evidence"]["dropped"]} for f in new["finds"]],
        "searches": [{k: e[k] for k in ("last_target_frame", "window", "across_cut", "outcome", "candidates",
                                        "ruled_out", "top")} | ({"track": e["track_id"]} if "track_id" in e else {})
                     for e in log]}
    for k in ("length_s", "target_s_today", "target_s_with_finds"):
        out["total"][k] = round(out["total"][k] + out["pieces"][name][k], 1)
(O / "numbers.json").write_text(json.dumps(out, indent=1))
for name, e in out["pieces"].items():
    print(name, e["target_s_today"], "->", e["target_s_with_finds"], "s of", e["length_s"],
          "| today's answers unchanged:", e["todays_answers_unchanged"])
    for f in e["finds"]:
        print("   FOUND", f)
    for s in e["searches"]:
        print("   search", s["last_target_frame"], s["window"], "cut" if s["across_cut"] else "", s["outcome"],
              s["candidates"], s["ruled_out"], s["top"])
print("TOTAL", out["total"])
