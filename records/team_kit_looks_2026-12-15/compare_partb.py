"""Part B bar (DECISIONS 2026-12-15) from run_partb.sh's outputs: the rule off against on.

DEV: wrong team / role answers and team answers on labelled non-players (score files), coverage per clip, the fitted
model block (apart from the new looks key), every segment decided with the rule off unchanged with it on, every
changed segment a kit-looks answer on a former colour outlier, target records identical apart from hashes.
Demo half: keeper_slots block and keeper sides identical, no kit-looks answer on a keeper slot's track, the new
answers (segments, seconds).

    python records/team_kit_looks_2026-12-15/compare_partb.py PARTB_DIR OUT.json
"""
import json
import sys
from pathlib import Path

CLIPS = {"DEV_G1": ["FRESH_02_G1_3000_midfield_buildup_passing"],
         "DEV_G2": ["FRESH_05_G2_5705_midfield_1v1_duel_backpass_keeper"],
         "DEV_G3": ["FRESH_07_G3_1205_midfield_passing_switch", "FRESH_08_G3_2103_attack_into_box_clearance"]}
TEAMS = ("TEAM_A", "TEAM_B")


def segs(doc):
    return {(t["clip"], t["track_id"], s["frame"], s["frame_end"]): s for t in doc["tracks"] for s in t["segments"]}


def drop_hashes(x):
    if isinstance(x, dict):
        return {k: drop_hashes(v) for k, v in x.items() if not (k.endswith("sha256") or k == "commit")}
    if isinstance(x, list):
        return [drop_hashes(v) for v in x]
    return x


def doc_diff(off, on):
    a, b = segs(off), segs(on)
    changed, unchanged_decided, lost = [], 0, []
    for k in sorted(set(a) | set(b)):
        x, y = a.get(k), b.get(k)
        if x is None or y is None:
            lost.append(list(map(str, k)))
            continue
        x2 = {kk: v for kk, v in x.items() if kk != "kit_looks"}
        y2 = {kk: v for kk, v in y.items() if kk != "kit_looks"}
        if x2 == y2:
            unchanged_decided += x["label"] != "UNKNOWN"
            continue
        ok = x["label"] == "UNKNOWN" and y["label"] in TEAMS and y.get("kit_looks") is not None and \
            x["reasons"][:1] == [y["kit_looks"]["reason_before"]]
        changed.append({"key": list(map(str, k)), "before": [x["label"], x["reasons"]], "after": y["label"],
                        "kit_looks": y.get("kit_looks"), "is_kit_looks_answer": ok,
                        "frames": k[3] - k[2] + 1})
    return {"segments_only_in_one": lost, "changed": changed, "decided_unchanged": unchanged_decided,
            "every_change_is_a_kit_looks_answer": all(c["is_kit_looks_answer"] for c in changed) and not lost}


def main(d: Path, out: Path) -> None:
    res = {"dev": {}, "demo": {}}
    for m, clips in CLIPS.items():
        so, sn = (json.load(open(d / c / f"{m}.score.json")) for c in ("off", "on"))
        to, tn = (json.load(open(d / c / f"{m}.teams.json")) for c in ("off", "on"))
        per = {}
        for clip in clips:
            a, b = so["clips"][clip], sn["clips"][clip]
            nonp = lambda s: sum(n for k, n in s["confusion"].items() if k.split("->")[0] not in ("A", "B")  # noqa: E731
                                 and k.split("->")[1] in TEAMS)
            per[clip[:8]] = {"wrong": [a["wrong"], b["wrong"]], "role_wrong": [a["role_wrong"], b["role_wrong"]],
                             "team_on_non_players": [nonp(a), nonp(b)], "coverage": [a["coverage"], b["coverage"]],
                             "answered": [a["answered"], b["answered"]]}
        res["dev"][m] = {"clips": per,
                         "model_identical_apart_from_looks": {k: v for k, v in to["model"].items() if k != "kit_looks"}
                         == {k: v for k, v in tn["model"].items() if k != "kit_looks"},
                         "looks": tn["model"]["kit_looks"], **doc_diff(to, tn)}
    for t in ("target_default", "target_reviewer"):
        a, b = (json.load(open(d / c / f"{t}.json")) for c in ("off", "on"))
        res["dev"][t + "_identical_apart_from_hashes"] = drop_hashes(a.get("clips")) == drop_hashes(b.get("clips"))
    ho, hn = (json.load(open(d / c / "demo" / "teams16.json")) for c in ("off", "on"))
    held = {(t["clip"], t["track_id"]) for t in hn["tracks"] for s in t["segments"] if s.get("role_slot")}
    dd = doc_diff(ho, hn)
    sides = [(d / c / "demo" / "sides.log").read_text().strip().splitlines()[-1] for c in ("off", "on")]
    res["demo"] = {"keeper_slots_identical_apart_from_hash": drop_hashes(ho["keeper_slots"]) == drop_hashes(hn["keeper_slots"]),
                   "sides_log_identical": sides[0] == sides[1], "sides_log": sides[1],
                   "kit_looks_on_a_slot_track": [k for k, s in segs(hn).items()
                                                 if s.get("kit_looks") and (k[0], k[1]) in held],
                   "model_identical_apart_from_looks": {k: v for k, v in ho["model"].items() if k != "kit_looks"}
                   == {k: v for k, v in hn["model"].items() if k != "kit_looks"},
                   "looks": hn["model"]["kit_looks"], **dd,
                   "new_answers_by_clip": {}}
    for c in dd["changed"]:
        res["demo"]["new_answers_by_clip"].setdefault(c["key"][0], [0, 0])
        res["demo"]["new_answers_by_clip"][c["key"][0]][0] += 1
        res["demo"]["new_answers_by_clip"][c["key"][0]][1] += c["frames"]
    json.dump(res, open(out, "w"), indent=1, default=str)
    for m, x in res["dev"].items():
        if isinstance(x, dict):
            print(m, x["clips"], "model same", x["model_identical_apart_from_looks"], "changed", len(x["changed"]),
                  "decided unchanged", x["decided_unchanged"], "all kit-looks", x["every_change_is_a_kit_looks_answer"])
        else:
            print(m, x)
    print("demo", {k: v for k, v in res["demo"].items() if k not in ("changed", "looks")})


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser())
