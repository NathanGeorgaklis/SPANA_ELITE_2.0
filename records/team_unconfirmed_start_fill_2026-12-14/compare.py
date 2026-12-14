"""Pass-bar check of team.start_fill (DECISIONS 2026-12-14): before / after teams, scores and target records.

    python records/team_unconfirmed_start_fill_2026-12-14/compare.py BEFORE_DIR AFTER_DIR ROUND1_DIR
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

MATCHES = ("DEV_G1", "DEV_G2", "DEV_G3")
SCORE_KEYS = ("units", "answered", "coverage", "wrong", "team_player_wrong", "role_units", "role_answered",
              "role_wrong", "role_coverage")


def load(p):
    return json.load(open(p))


def strip(seg, drop=("start_fill",)):
    return {k: v for k, v in seg.items() if k not in drop}


def main(b: Path, a: Path, r1: Path) -> dict:
    out = {}
    for m in MATCHES:
        tb, ta, t1 = load(b / f"{m}.teams.json"), load(a / f"{m}.teams.json"), load(r1 / f"{m}.teams.json")
        sb, sa = load(b / f"{m}.score.json"), load(a / f"{m}.score.json")
        res = {"model_identical": tb["model"] == ta["model"], "model_identical_to_round1": tb["model"] == t1["model"]}
        bseg = {(t["clip"], t["track_id"]): t["segments"] for t in tb["tracks"]}
        changed, fills = [], []
        for t in ta["tracks"]:
            k = (t["clip"], t["track_id"])
            rest = [s for s in t["segments"] if not s["start_fill"]]
            fills += [{"clip": t["clip"], "track": t["track_id"], "frame": s["frame"], "frame_end": s["frame_end"],
                       "label": s["label"]} for s in t["segments"] if s["start_fill"]]
            if [strip(s) for s in rest] != [strip(s) for s in bseg.get(k, [])]:
                changed.append(k)
        res["non_fill_segments_changed"] = changed
        r1seg = {(t["clip"], t["track_id"]): t["segments"] for t in t1["tracks"]}
        res["before_equals_round1_segments"] = all(
            [strip(s) for s in v] == r1seg.get(k) for k, v in bseg.items()) and len(bseg) == len(r1seg)
        res["fills"] = len(fills)
        res["fill_frames"] = sum(f["frame_end"] - f["frame"] + 1 for f in fills)
        res["score_before"] = {c: {k: x.get(k) for k in SCORE_KEYS} for c, x in sb["clips"].items()} \
            if "clips" in sb else {k: sb.get(k) for k in SCORE_KEYS}
        res["score_after"] = {c: {k: x.get(k) for k in SCORE_KEYS} for c, x in sa["clips"].items()} \
            if "clips" in sa else {k: sa.get(k) for k in SCORE_KEYS}
        out[m] = res
    tgb, tga = load(b / "target_default.json"), load(a / "target_default.json")
    def nosha(x):     # every *sha256 field carries the config hash (the config differs by the one key)
        if isinstance(x, dict):
            return {k: nosha(v) for k, v in x.items() if not k.endswith("sha256")}
        return [nosha(v) for v in x] if isinstance(x, list) else x
    out["target_identical_apart_from_hashes"] = nosha(tgb) == nosha(tga)
    return out


if __name__ == "__main__":
    print(json.dumps(main(*(Path(x).expanduser() for x in sys.argv[1:4])), indent=1))
