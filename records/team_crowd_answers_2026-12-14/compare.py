"""Pass-bar check of team.crowd_answers (DECISIONS 2026-12-14): before / after teams, scores and target records.

    python records/team_crowd_answers_2026-12-14/compare.py BEFORE_DIR AFTER_DIR PREVIOUS_DIR
PREVIOUS_DIR = the start-fill DEV run (the documents "before" must reproduce, apart from the new key)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

MATCHES = ("DEV_G1", "DEV_G2", "DEV_G3")
SCORE_KEYS = ("units", "answered", "coverage", "wrong", "team_player_wrong", "role_units", "role_answered",
              "role_wrong", "role_coverage", "role_answers_on_team_players")


def load(p):
    return json.load(open(p))


def label_at(segs, f):
    for sg in segs:
        if sg["frame"] <= f <= sg["frame_end"]:
            return sg["label"]
    return "UNKNOWN"


def nosha(x):
    if isinstance(x, dict):
        return {k: nosha(v) for k, v in x.items() if not k.endswith("sha256")}
    return [nosha(v) for v in x] if isinstance(x, list) else x


def main(b: Path, a: Path, prev: Path) -> dict:
    out = {}
    for m in MATCHES:
        tb, ta, tp = load(b / f"{m}.teams.json"), load(a / f"{m}.teams.json"), load(prev / f"{m}.teams.json")
        sb, sa = load(b / f"{m}.score.json"), load(a / f"{m}.score.json")
        bseg = {(t["clip"], t["track_id"]): t["segments"] for t in tb["tracks"]}
        pseg = {(t["clip"], t["track_id"]): t["segments"] for t in tp["tracks"]}
        res = {"model_identical": tb["model"] == ta["model"], "model_identical_to_previous": tb["model"] == tp["model"],
               "before_equals_previous": len(bseg) == len(pseg) and all(
                   [{k: v for k, v in s.items() if k != "crowd"} for s in segs] == pseg.get(k) for k, segs in bseg.items())}
        decided_changed, crowd_on_answered, crowd = [], [], []
        for t in ta["tracks"]:
            k = (t["clip"], t["track_id"])
            before = bseg.get(k, [])
            for sg in t["segments"]:
                if sg["crowd"]:
                    crowd.append({"track": t["track_id"], "frame": sg["frame"], "frame_end": sg["frame_end"],
                                  "label": sg["label"], "rule": sg["crowd"]["rule"]})
                    if any(label_at(before, f) != "UNKNOWN" for f in range(sg["frame"], sg["frame_end"] + 1)):
                        crowd_on_answered.append(k)
                elif sg["label"] != "UNKNOWN" and sg not in before:
                    decided_changed.append(k)
            for sg in before:          # every decided answer of before is still there, unchanged
                if sg["label"] != "UNKNOWN" and sg not in t["segments"]:
                    decided_changed.append(k)
        res.update(decided_changed=decided_changed, crowd_on_rows_answered_before=crowd_on_answered,
                   crowd_segments=len(crowd), crowd_by_rule={r: sum(1 for c in crowd if c["rule"] == r)
                                                             for r in ("AGREEMENT", "CHOICE")},
                   crowd_frames=sum(c["frame_end"] - c["frame"] + 1 for c in crowd),
                   score_before={c: {k: x.get(k) for k in SCORE_KEYS} for c, x in sb["clips"].items()},
                   score_after={c: {k: x.get(k) for k in SCORE_KEYS} for c, x in sa["clips"].items()})
        out[m] = res
    out["target_identical_apart_from_hashes"] = nosha(load(b / "target_default.json")) == \
        nosha(load(a / "target_default.json"))
    return out


if __name__ == "__main__":
    print(json.dumps(main(*(Path(x).expanduser() for x in sys.argv[1:4])), indent=1))
