"""Part A.2 table: the settle grid on DEV (tracker re-run per cell, outputs of run_grid.sh).

Per cell and clip: uncertain share of confirmed observed track-frames; identity transfers / unflagged (silent) and ID
switches (tools/benchmark.py); tracks whose CERTAIN labelled frames hold two players (attributions, NESTED_V2,
unambiguous); target correct / wrong frames unaided and with the simulated reviewer (tools/target_score.py, pooled);
team wrong / role wrong / coverage (tools/team_score.py).

    python records/track_crowd_uncertainty_2026-12-14/summarise_grid.py GRID_DIR OUT.json
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.benchmark import load_frozen  # noqa: E402
from tools.target_score import attributions  # noqa: E402

CLIPS = {"F02": "FRESH_02_G1_3000_midfield_buildup_passing", "F05": "FRESH_05_G2_5705_midfield_1v1_duel_backpass_keeper",
         "F07": "FRESH_07_G3_1205_midfield_passing_switch", "F08": "FRESH_08_G3_2103_attack_into_box_clearance"}
MATCH = {"F02": "DEV_G1", "F05": "DEV_G2", "F07": "DEV_G3", "F08": "DEV_G3"}
CELLS = ("ov0.0_s1.0", "ov0.1_s1.0", "ov0.2_s1.0", "ov0.0_s0.5", "ov0.1_s0.5", "ov0.2_s0.5")


def cell(d: Path, gts) -> dict:
    out = {"clips": {}}
    tgt = {c["clip"]: c["pooled"] for c in json.load(open(d / "target_default.json"))["clips"]}
    rev = {c["clip"]: c["pooled"] for c in json.load(open(d / "target_reviewer.json"))["clips"]}
    unc_p = obs_p = 0
    for c, clip in CLIPS.items():
        tdoc = json.load(open(d / f"{c}.trk.json"))
        unc = obs = 0
        rows = {}
        for fr in tdoc["frames"]:
            for r in fr["tracks"]:
                if r["confirmed"] and r["source"] == "OBSERVED":
                    obs += 1
                    unc += r["identity"] != "CERTAIN"
                rows[(fr["frame"], r["track_id"])] = r
        players = defaultdict(set)
        for f, m in attributions(gts[c], tdoc).items():
            for tid, (pid, amb) in m.items():
                r = rows[(f, tid)]
                if pid is not None and not amb and r["confirmed"] and r["identity"] == "CERTAIN":
                    players[tid].add(pid)
        b = json.load(open(d / f"{c}.bench.json"))["summary"]
        s = json.load(open(d / f"{MATCH[c]}.score.json"))["clips"][clip]
        out["clips"][c] = {"uncertain_share": round(unc / obs, 4), "transfers": b["identity_transfers"],
                           "silent": b["unflagged_transfers"], "id_switches": b["id_switches"],
                           "fragments": b["fragments_total"],
                           "two_player_certain_tracks": sum(1 for v in players.values() if len(v) > 1),
                           "target_correct": tgt[clip]["correct"], "target_wrong": tgt[clip]["wrong"],
                           "reviewer_correct": rev[clip]["correct"], "reviewer_wrong": rev[clip]["wrong"],
                           "team_wrong": s["wrong"], "role_wrong": s["role_wrong"], "team_coverage": s["coverage"],
                           "team_answered": s["answered"]}
        unc_p += unc
        obs_p += obs
    out["uncertain_share_pooled"] = round(unc_p / obs_p, 4)
    for k in ("transfers", "silent", "two_player_certain_tracks", "target_correct", "target_wrong", "reviewer_correct",
              "reviewer_wrong", "team_wrong", "role_wrong", "team_answered", "id_switches", "fragments"):
        out[k] = sum(x[k] for x in out["clips"].values())
    return out


def main(g: Path, out: Path) -> None:
    gts = {c: load_frozen(ROOT / "data/labels" / clip / "v1")[1] for c, clip in CLIPS.items()}
    res = {x: cell(g / x, gts) for x in CELLS}
    json.dump(res, open(out, "w"), indent=1)
    keys = ("uncertain_share_pooled", "transfers", "silent", "two_player_certain_tracks", "target_correct",
            "target_wrong", "reviewer_correct", "reviewer_wrong", "team_wrong", "role_wrong", "team_answered",
            "id_switches", "fragments")
    print("cell", *keys)
    for x, v in res.items():
        print(x, *(v[k] for k in keys), {c: (y["uncertain_share"], y["team_coverage"]) for c, y in v["clips"].items()})


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser())
