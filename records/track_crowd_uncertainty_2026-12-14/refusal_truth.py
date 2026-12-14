"""Part A (read only): on DEV, was a refused continuation (match_refused AMBIGUOUS_WITH_HIDDEN_TRACK /
HIDDEN_TRACK_EXPLAINS_BETTER) protecting against a real swap, or breaking a correct continuation?

Per refusal at frame f (continuing track k, detection i, hidden track h): the track that holds detection i on frame f
in the stored tracks (the new spawn, or h if it recovered it) is the box's holder. Each track's player = its majority
labelled player (tools/target_score attributions, NESTED_V2, unambiguous labelled frames). Then:
  own      holder's player == k's player          (the refusal broke a correct continuation)
  hidden   holder's player == h's player          (the refusal stopped a swap onto the hidden player)
  other / unknown  otherwise / a player not known for one of the three tracks

    python records/track_crowd_uncertainty_2026-12-14/refusal_truth.py OUT.json TRK_DIR
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.benchmark import load_frozen  # noqa: E402
from tools.target_score import attributions  # noqa: E402

CLIPS = {"F02": "FRESH_02_G1_3000_midfield_buildup_passing", "F05": "FRESH_05_G2_5705_midfield_1v1_duel_backpass_keeper",
         "F07": "FRESH_07_G3_1205_midfield_passing_switch", "F08": "FRESH_08_G3_2103_attack_into_box_clearance"}


def main(out: Path, trk: Path) -> None:
    res = {}
    for c, clip in CLIPS.items():
        tdoc = json.load(open(trk / f"{c}.trk.json"))
        _f, gt = load_frozen(ROOT / "data/labels" / clip / "v1")
        votes = defaultdict(Counter)
        for f, m in attributions(gt, tdoc).items():
            for tid, (pid, amb) in m.items():
                if pid is not None and not amb:
                    votes[tid][pid] += 1
        player = {t: v.most_common(1)[0][0] for t, v in votes.items()}
        holder = {}
        for fr in tdoc["frames"]:
            for r in fr["tracks"]:
                if r["detection_index"] is not None and r["source"] == "OBSERVED":
                    holder[(fr["frame"], r["detection_index"])] = r["track_id"]
        cnt = Counter()
        for line in open(trk / f"{c}.trk.decisions.jsonl"):
            e = json.loads(line)
            if e["kind"] != "match_refused":
                continue
            hd = holder.get((e["frame"], e["detection"]))
            pk, ph, pb = player.get(e["track_id"]), player.get(e["hidden_track"]), player.get(hd)
            if None in (pk, ph, pb):
                v = "unknown"
            elif pk == ph:
                v = "same player on both"
            elif pb == pk:
                v = "own (refusal broke a correct continuation)"
            elif pb == ph:
                v = "hidden (refusal stopped a swap)"
            else:
                v = "other player"
            cnt[(e["reason"], v)] += 1
        res[c] = {f"{a} | {b}": n for (a, b), n in sorted(cnt.items())}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser())
