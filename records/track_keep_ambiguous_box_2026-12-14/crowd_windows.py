"""Evidence gap (report only, nothing labelled): the most crowded 10-second windows of the already-processed DEV Game 2
first half (17 pieces re-tracked with rule A on), ranked by crowd-identity events: ambiguous spawns, kept ambiguous boxes,
contested-match and crossing uncertainty triggers, each new (track, rival) pair counted once. Proposes where a few seconds of identity labels would test the
crowd rules (corners, free kicks, goal-mouth scrambles look like this: many boxes overlapping near one point).

    python records/track_keep_ambiguous_box_2026-12-14/crowd_windows.py TRACKS_DIR OUT.json
"""
import json, sys
from collections import Counter
from pathlib import Path

D, out = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
WIN = 10.0
rows = []
for p in sorted(D.glob("*.tracks.decisions.jsonl")):
    piece = p.name.split(".")[0]
    fps = json.load(open(D / f"{piece}.tracks.json"))["video"]["fps"]
    c, seen = Counter(), set()
    for line in open(p):
        e = json.loads(line)
        if e["kind"] == "match_kept_ambiguous" or (e["kind"] == "identity_uncertain" and e["rule"] in
                                                   ("AMBIGUOUS_SPAWN", "CROSSING", "CONTESTED_MATCH")):
            key = (e["track_id"], e.get("rival") or tuple(e.get("hidden_tracks") or ()) or e["rule"])
            if key not in seen:            # one count per new (track, rival) pair: an episode, not every frame of it
                seen.add(key)
                c[int(e["frame"] / fps // WIN)] += 1
    rows += [{"piece": piece, "start_s": w * WIN, "events": n} for w, n in c.items()]
rows.sort(key=lambda r: -r["events"])
json.dump({"window_s": WIN, "top": rows[:20], "windows": len(rows)}, open(out, "w"), indent=1)
for r in rows[:12]:
    print(r)
