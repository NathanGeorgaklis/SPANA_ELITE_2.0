"""Context, added after the scoring run (not in the bar): where is each object's own tracker track on the END frame?
    python records/sam2_crowd_spike_2026-12-15/tracker_at_end.py DEV_TRACKS_DIR EPISODES.json SCORE.json OUT.json"""
import collections
import json
import sys

from tools.sam2_spike import _labels, _match
from tools.sam2_spike_plan import attribute

KEY = {"FRESH_02": "F02", "FRESH_05": "F05", "FRESH_07": "F07", "FRESH_08": "F08"}


def main(tracks_dir, ep_p, score_p, out_p):
    eps = json.load(open(ep_p))["episodes"]
    sc = {r["id"]: r for r in json.load(open(score_p))["episodes"]}
    m, cache, rows, tally = _match(), {}, [], collections.Counter()
    for e in eps:
        k = KEY[e["clip"][:8]]
        if k not in cache:
            t = json.load(open(f"{tracks_dir}/{k}.trk.json"))
            cache[k] = ({fr["frame"]: fr for fr in t["frames"]}, _labels(f"data/labels/{e['clip']}/v1"))
        trk, lab = cache[k]
        f = e["end"]
        obs = [r for r in trk[f]["tracks"] if r["source"] == "OBSERVED"]
        at = {obs[i]["track_id"]: p for i, p in attribute(lab.players.get(f, {}), lab.occluded.get(f, set()),
                                                          [r["box"] for r in obs], lab.ignore.get(f, []), m).items()}
        res = {}
        for o in e["objects"]:
            row = next((r for r in trk[f]["tracks"] if r["track_id"] == o["obj"]), None)
            p = at.get(o["obj"])
            res[o["obj"]] = {"tracker": "ended" if row is None else "no player box" if p is None else
                             "same player" if p == o["player"] else "OTHER player",
                             "identity": None if row is None else row["identity"],
                             "sam2": sc[e["id"]]["objects"][o["obj"]]}
            tally[(res[o["obj"]]["tracker"], res[o["obj"]]["sam2"])] += 1
        rows.append({"id": e["id"], "verdict": sc[e["id"]]["verdict"], "objects": res})
    json.dump({"tally_tracker_vs_sam2": {f"{a} | sam2 {b}": n for (a, b), n in sorted(tally.items())},
               "episodes": rows}, open(out_p, "w"), indent=1)
    print(dict(tally))


if __name__ == "__main__":
    main(*sys.argv[1:5])
