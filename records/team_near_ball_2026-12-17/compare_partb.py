"""Part B bar (DECISIONS 2026-12-17) from the one run of run_partb.sh: rule off vs on.

    python records/team_near_ball_2026-12-17/compare_partb.py PARTB_DIR PARTA_DIR OUT.json
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "records/team_unknown_coverage_v2_2026-12-14"))

from diagnose import CLIPS, MATCH  # noqa: E402
from spana.artifacts import read_json  # noqa: E402
from tools.benchmark import load_frozen  # noqa: E402
from tools.target_score import attributions  # noqa: E402
from tools.team_score import load_sides  # noqa: E402

B, A, OUT = (Path(x).expanduser() for x in sys.argv[1:4])
TRK = Path.home() / "spana-settle-fix/ov0.2_s0.5"
HALF = Path.home() / "spana-settle-fix/demo_ov0.2_s0.5"


def held_tracks(keepers):
    out = set()
    for s in keepers["slots"]:
        for r in s["timeline"]:
            if r["state"] == "HELD":
                out.add((r["piece"], r["track_id"]))
    return out


res = {"dev": {}, "demo": {}}
nb_all = {}
for m in ("DEV_G1", "DEV_G2", "DEV_G3"):
    off, on = read_json(B / "off" / f"{m}.teams.json"), read_json(B / "on" / f"{m}.teams.json")
    so, sn = read_json(B / "off" / f"{m}.score.json"), read_json(B / "on" / f"{m}.score.json")
    res["dev"][m] = {"segments_identical": off["tracks"] == on["tracks"], "model_identical": off["model"] == on["model"],
                     "near_ball_off": off["near_ball"], "near_ball_on": len(on["near_ball"]),
                     "segment_score_identical": so["match"] == sn["match"] and so["clips"] == sn["clips"],
                     "segment_wrong": sn["match"]["wrong"], "role_wrong": sn["match"]["role_wrong"],
                     "permutation": sn["permutation"]}
    for e in on["near_ball"]:
        nb_all[(e["clip"], e["frame"], e["track_id"])] = (e, m, sn["permutation"])

# every near-ball answer on a labelled frame, judged against the side labels
judged = Counter()
per_clip = {}
for c, clip in CLIPS.items():
    _f, gt = load_frozen(ROOT / "data/labels" / clip / "v1")
    _s, sides = load_sides(ROOT / "data/labels" / clip / "v1")
    attr = attributions(gt, read_json(TRK / f"{c}.trk.json"))
    cnt = Counter()
    for (cl, f, tid), (e, m, perm) in nb_all.items():
        if cl != clip:
            continue
        if f not in attr:
            cnt["not_on_a_labelled_frame"] += 1
            continue
        pid, amb = attr[f].get(tid, (None, False))
        if pid is None or amb:
            cnt["no_clear_label"] += 1
        elif sides[pid] not in ("A", "B"):
            cnt["on_non_player"] += 1
        elif perm[sides[pid]] == e["label"]:
            cnt["right"] += 1
        else:
            cnt["wrong"] += 1
    per_clip[c] = dict(cnt)
    judged.update(cnt)
res["dev"]["near_ball_judged"] = {"all": dict(judged), "per_clip": per_clip}

# near-ball coverage (Part A's measure) and whole-picture coverage, before / after
units = json.loads((A / "dev_units.json").read_text())
key = {c: clip for c, clip in CLIPS.items()}
cov = {}
for c in CLIPS:
    row = {}
    for rk in ("nearest", "second", "third"):
        us = [u for u in units if u["clip"] == c and u["rank"] == rk]
        before = sum(1 for u in us if u["group"] == "answered")
        after = before + sum(1 for u in us if u["group"] != "answered" and u.get("track")
                             and (key[c], u["frame"], u["track"]) in nb_all)
        row[rk] = {"people": len(us), "before": before, "after": after}
    cov[c] = row
res["dev"]["near_ball_coverage"] = cov
whole = {}
for m in ("DEV_G1", "DEV_G2", "DEV_G3"):
    sc = read_json(B / "on" / f"{m}.score.json")
    for clip, v in sc["clips"].items():
        c = next(k for k, x in CLIPS.items() if x == clip)
        _f, gt = load_frozen(ROOT / "data/labels" / clip / "v1")
        add = sum(1 for (cl, f, _t) in nb_all if cl == clip and f in set(gt.frames))
        whole[c] = {"units": v["units"], "answered_before": v["answered"], "coverage_before": v["coverage"],
                    "near_ball_answers_on_labelled_frames": add}
res["dev"]["whole_picture"] = whole

# demo half (looking only)
k = read_json(HALF / "keepers.json")
held = held_tracks(k)
for c in ("off", "on"):
    d = read_json(B / c / "demo" / "teams16.json")
    res["demo"][c] = {"keeper_slots": d["keeper_slots"], "near_ball": None if d["near_ball"] is None else len(d["near_ball"]),
                      "near_ball_on_slot_tracks": 0 if not d["near_ball"] else sum(
                          1 for e in d["near_ball"] if (e["clip"], e["track_id"]) in held)}
pre = read_json(B / "on" / "demo" / "half.teams.json")
res["demo"]["near_ball_before_keeper_sides"] = len(pre["near_ball"])
res["demo"]["keeper_slots_identical"] = res["demo"]["off"]["keeper_slots"] == res["demo"]["on"]["keeper_slots"]
off16, on16 = read_json(B / "off" / "demo" / "teams16.json"), read_json(B / "on" / "demo" / "teams16.json")
res["demo"]["segments_identical"] = off16["tracks"] == on16["tracks"]
res["demo"]["model_identical"] = off16["model"] == on16["model"]
du = json.loads((A / "demo_units.json").read_text())
nb_demo = {(e["frame"], e["track_id"]) for e in on16["near_ball"]}
fps = 60.0
dcov = {}
for rk in ("nearest", "second", "third"):
    us = [u for u in du if u["rank"] == rk]
    before = sum(1 for u in us if u["group"].startswith("answered"))
    after = before + sum(1 for u in us if not u["group"].startswith("answered") and (u["frame"], u["track"]) in nb_demo)
    dcov[rk] = {"boxes": len(us), "before": round(before / len(us), 4), "after": round(after / len(us), 4),
                "unknown_seconds_before": round((len(us) - before) / fps, 1),
                "unknown_seconds_after": round((len(us) - after) / fps, 1)}
res["demo"]["near_ball_coverage"] = dcov
for c in ("off", "on"):
    res["demo"][c].pop("keeper_slots")
OUT.write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items()}, indent=1)[:6000])
