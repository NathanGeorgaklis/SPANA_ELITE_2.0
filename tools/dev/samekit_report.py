"""DEV diagnostic (not product code): the same-kit re-ID bar, one model beside another, on identical tests.

    python -m tools.dev.samekit_report MANIFEST.json OUT_DIR NAME=EMB.npz[:AGAIN.json] [NAME=EMB.npz[:AGAIN.json] ...]

Per model: tables (tools.dev.samekit_eval), the existing held-out margin rule (tools.dev.reid_calibrate with
config/reid_calibration.yaml), then
  all        every rival test: best-of-two accuracy; held-out resolved / wrong / bound (leave one clip out)
  clean      the clean subset under the same rule with the all-tests floor
  margin     the most conservative held-out margin (the value a config would pin, as re-ID v2's 0.517)
  same_look  clean tests between players of one look (mean torso-colour similarity of the pair >= the manifest's
             same_look_min_similarity: the proxy of records/reid_episode_resolution_2026-11-20) at `margin`
  breakdowns at `margin`, all tests and clean: same kit by the team labels (both players A, or both B), crowd size
             (other labelled people within crowd_radius_h body heights of the query), outfield / goalkeeper (query)
  seen_again from AGAIN.json (tools.dev.samekit_seen_again.score rows): his later track first; lost by `margin`
Writes OUT_DIR/tables_<name>.json, calibration_<name>.json, report.json; prints the table.
"""
from __future__ import annotations

import collections
import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np

from tools.dev import samekit_eval as S


def test_info(man):
    """Per clip name: one dict per rival test, in table order."""
    rp = man["report"]
    out = {}
    for clip in man["clips"]:
        c = pickle.load(open(Path(man["dev_cache"]).expanduser() / f"{clip['name']}.pkl", "rb"))
        crops = c["crops"]
        sides = json.loads((Path(clip["labels"]).parent / "teams_v1" / "sides.json").read_text())["sides"]
        by_frame = collections.defaultdict(list)
        for k, x in enumerate(crops):
            by_frame[x["frame"]].append(k)
        rows = []
        for q, _a, _b, (p1, p2) in c["tests"][4]:
            x = crops[q]
            cx, cy, h = (x["box"][0] + x["box"][2]) / 2, (x["box"][1] + x["box"][3]) / 2, x["box"][3] - x["box"][1]
            n = sum(1 for k in by_frame[x["frame"]] if k != q and np.hypot(
                (crops[k]["box"][0] + crops[k]["box"][2]) / 2 - cx,
                (crops[k]["box"][1] + crops[k]["box"][3]) / 2 - cy) <= rp["crowd_radius_h"] * h)
            s1, s2, sq = sides.get(str(p1)), sides.get(str(p2)), sides.get(str(x["player"]))
            rows.append({"same_kit": s1 == s2 and s1 in ("A", "B"), "others": n,
                         "group": "goalkeeper" if sq in ("GK_A", "GK_B") else "outfield" if sq in ("A", "B") else "other"})
        out[c["name"]] = rows
    return out


def count(m, margin, mask):
    m = m[mask]
    return {"tests": int(len(m)), "best_of_two": round(float((m > 0).mean()), 3) if len(m) else None,
            "right": int((m >= margin).sum()), "wrong": int((m <= -margin).sum())}


def one(name, emb, again, man, out, info):
    tables, cal = out / f"tables_{name}.json", out / f"calibration_{name}.json"
    S.tables(str(Path(man["dev_cache"]).expanduser()), emb, str(tables), man["order"])
    subprocess.run([sys.executable, "-m", "tools.dev.reid_calibrate", "--tables", str(tables), "--out", str(cal)],
                   check=True, capture_output=True)
    c = json.loads(cal.read_text())
    T = json.loads(tables.read_text())["tables"]
    sp, cl = c["options"]["spana"], c["clean"]["options"]["spana"]
    margins = [v["margin"] for v in sp["held_out"]["per_clip"].values()]
    margin = None if any(v is None for v in margins) else max(margins)
    rp = man["report"]
    m, clean, look, rows = [], [], [], []
    for t in T:
        R, P = t["rival"], t["pairs"]["all"]
        hp = collections.defaultdict(list)
        for h, pl in zip(P["diff"]["scores"]["hist"], P["diff"]["players"]):
            if h is not None:
                hp[tuple(sorted(pl.split("|")))].append(h)
        same_look = {k: float(np.mean(v)) >= rp["same_look_min_similarity"] for k, v in hp.items()}
        for a, b, pr, occ, ov in zip(R["qa"]["spana"], R["qb"]["spana"], R["pair"], R["any_occluded"], R["max_overlap"]):
            m.append(a - b); clean.append((not occ) and ov <= rp["clean_max_iou"])
            look.append(same_look.get(tuple(sorted(pr.split("|"))), True))       # unknown pair -> same look
        rows += info[t["match"]]
    m, clean, look = np.array(m), np.array(clean), np.array(look)
    r = {"all": {"tests": int(len(m)), "best_of_two": round(float((m > 0).mean()), 3), "held_out": sp["held_out"]["pooled"],
                 "held_out_margins": margins, "final_margin": sp["final"]["margin"]},
         "clean": {"held_out": cl["held_out"]["pooled"], "final_margin": cl["final"]["margin"]},
         "margin": margin}
    if margin is not None:
        mk = lambda f: np.array([f(x) for x in rows])                             # noqa: E731
        bins = rp["crowd_bins"]
        subsets = {"all rival tests": np.ones(len(m), bool), "same kit (team labels)": mk(lambda x: x["same_kit"]),
                   **{f"others near: {lo}" + ("+" if i == len(bins) - 1 else f"-{bins[i + 1] - 1}" if bins[i + 1] - 1 > lo else ""):
                      mk(lambda x, lo=lo, hi=(bins[i + 1] if i + 1 < len(bins) else 10 ** 9): lo <= x["others"] < hi)
                      for i, lo in enumerate(bins)},
                   "outfield": mk(lambda x: x["group"] == "outfield"), "goalkeeper": mk(lambda x: x["group"] == "goalkeeper")}
        r["same_look_clean"] = count(m, margin, clean & look)
        r["breakdown"] = {k: {"all": count(m, margin, v), "clean": count(m, margin, v & clean)} for k, v in subsets.items()}
    if again:
        A = json.loads(Path(again).read_text())
        for label, rows_a in (("gap >= min", A), ("gap >= 3 s", [x for x in A if x["gap_s"] >= 3.0])):
            mg = [x["margin"] for x in rows_a if x["margin"] is not None]
            r.setdefault("seen_again", {})[label] = {
                "cases": len(rows_a), "first": sum(x["first"] for x in rows_a),
                "worst_margin": round(min(mg), 3) if mg else None,
                "lost_by_margin": None if margin is None else sum(v <= -margin for v in mg),
                "own_median": round(float(np.median([x["own"] for x in rows_a])), 3),
                "best_other_median": round(float(np.median([x["best_other"] for x in rows_a if x["best_other"] is not None])), 3),
                "own_range": [round(min(x["own"] for x in rows_a), 3), round(max(x["own"] for x in rows_a), 3)],
                "best_other_max": round(max(x["best_other"] for x in rows_a if x["best_other"] is not None), 3)}
    return r


def main(manifest, out_dir, *models):
    man = json.loads(Path(manifest).read_text())
    out = Path(out_dir).expanduser()
    info = test_info(man)
    rep = {}
    for spec in models:
        name, rest = spec.split("=", 1)
        emb, _, again = rest.partition(":")
        rep[name] = one(name, str(Path(emb).expanduser()), again and str(Path(again).expanduser()), man, out, info)
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    for name, r in rep.items():
        h = r["all"]["held_out"]
        print(f"\n== {name}: margin {r['margin'] and round(r['margin'], 3)}  best-of-two {r['all']['best_of_two']}  held out all "
              f"{h['resolved']}/{h['tests']} wrong {h['wrong']} bound {h['upper_bound'] and round(100 * h['upper_bound'], 2)} %  clean "
              f"{r['clean']['held_out']['resolved']}/{r['clean']['held_out']['tests']} wrong {r['clean']['held_out']['wrong']}")
        if r["margin"] is not None:
            print("   same look, clean:", r["same_look_clean"])
            for k, v in r["breakdown"].items():
                print(f"   {k:26s} all {v['all']}  clean {v['clean']}")
        for k, v in r.get("seen_again", {}).items():
            print("   seen again,", k, v)


if __name__ == "__main__":
    main(*sys.argv[1:])
