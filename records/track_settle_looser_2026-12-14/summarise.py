"""Looser settle, DEV table (DECISIONS 2026-12-14): the Task 1 measures (records/track_keep_ambiguous_box_2026-12-14/
summarise.py) per setting, the reproduction check of today's setting against the Task 1 A-on run, and every labelled
identity transfer (tools/benchmark.py events) with what each setting did to it.

    python records/track_settle_looser_2026-12-14/summarise.py RUNS_DIR TASK1_A_ON_DIR OUT.json
"""
import importlib.util, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("t1", ROOT / "records/track_keep_ambiguous_box_2026-12-14/summarise.py")
t1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t1)
CELLS = ("ov0.0_s1.0", "ov0.1_s0.5", "ov0.2_s0.5")


def transfers(d: Path) -> list:
    out = []
    for c in t1.CLIPS:
        for e in json.load(open(d / f"{c}.bench.json"))["events"]["transfers"]:
            out.append({"clip": c, "frame": e["frame"], "from": e["from"], "to": e["to"], "track": e["track_id"],
                        "flagged": e["flagged"], "identity_uncertain": e["identity_uncertain"]})
    return out


def main(runs: Path, a_on: Path, out: Path) -> None:
    gts = {c: t1.load_frozen(ROOT / "data/labels" / clip / "v1")[1] for c, clip in t1.CLIPS.items()}
    res = {x: t1.run(runs / x, gts) for x in CELLS}
    res["today_reproduces_task1_a_on"] = t1.identical(runs / CELLS[0], a_on)
    res["transfers"] = {x: transfers(runs / x) for x in CELLS}
    json.dump(res, open(out, "w"), indent=1)
    keys = ("uncertain_share_pooled", "ambiguous_spawns", "kept_boxes", "kept_not_flagged", "transfers", "silent",
            "two_player_certain_tracks", "target_correct", "target_wrong", "reviewer_correct", "reviewer_wrong",
            "team_wrong", "role_wrong", "team_on_non_players", "team_answered", "id_switches", "fragments")
    for x in CELLS:
        print(x, {k: res[x][k] for k in keys})
        print("   ", {c: (y["uncertain_share"], y["team_coverage"], y["fragments"], y["id_switches"])
                      for c, y in res[x]["clips"].items()})
        print("    swap", json.dumps(res[x]["clips"]["F08"]["swap_case"]["rows"][270]),
              res[x]["clips"]["F08"]["swap_case"]["certain_rows_on_hidden_player_by_a_track_with_another_player"])
    print("today reproduces Task 1 A on:", res["today_reproduces_task1_a_on"])
    keyset = sorted({(e["clip"], e["frame"], e["from"], e["to"]) for x in CELLS for e in res["transfers"][x]})
    for k in keyset:
        print(k, {x: [(e["track"], e["flagged"]) for e in res["transfers"][x] if (e["clip"], e["frame"], e["from"], e["to"]) == k]
                  for x in CELLS})


if __name__ == "__main__":
    main(*(Path(a).expanduser() for a in sys.argv[1:4]))
