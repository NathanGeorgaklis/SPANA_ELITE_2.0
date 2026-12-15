"""Tables of Part A from foreground.py's output (measurement only).

Sorting of group (e) (first match wins; record-only heuristics stated before looking, not config):
  other       labelled referee / keeper / other (DEV); demo: detector role-hint proxy (no labels)
  pose        median box aspect (height / width) < POSE_ASPECT  (on the ground, bent over)
  background  median background share of the band >= BG_SHARE (ring + grass colour model, foreground.py)
  blur        median Laplacian variance of the band < BLUR_RATIO x the median of the clip's decided segments
  light       |median band brightness V - median V of the same team's decided segments in the clip| > LIGHT_DV
  unexplained none of the above

    python records/team_kit_foreground_2026-12-14/summarise.py OUT_DIR
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

POSE_ASPECT, BG_SHARE, BLUR_RATIO, LIGHT_DV = 1.6, 0.25, 0.5, 40.0
READINGS = ("today", "narrow", "narrow_short", "bg", "bg_narrow")
OUT_D = 0.45     # team.outlier_distance (today's config)


def own(rec, r, team):
    x = rec[r]
    return x["dA"] if team == "TEAM_A" else x["dB"]


def sort_e(rec, ref):
    st = rec["stats"]
    if rec["truth"] in ("NP", "NP?"):
        return "other"
    if st["aspect"] is not None and st["aspect"] < POSE_ASPECT:
        return "pose"
    if st["bg_share"] is not None and st["bg_share"] >= BG_SHARE:
        return "background"
    if st["lap_var"] is not None and ref["lap"] and st["lap_var"] < BLUR_RATIO * ref["lap"]:
        return "blur"
    team = rec["truth"] if rec["truth"] in ("TEAM_A", "TEAM_B") else nearest(rec)
    vref = ref["v"].get(team)
    if st["v_mean"] is not None and vref is not None and abs(st["v_mean"] - vref) > LIGHT_DV:
        return "light"
    return "unexplained"


def nearest(rec):
    x = rec["today"]
    if x["dA"] is None:
        return None
    return "TEAM_A" if x["dA"] <= x["dB"] else "TEAM_B"


def refs(segs):
    out = {}
    for clip in {s["clip"] for s in segs}:
        dec = [s for s in segs if s["clip"] == clip and s["kind"] == "decided_team" and s["certain"]]
        lap = [s["stats"]["lap_var"] for s in dec if s["stats"]["lap_var"] is not None]
        v = defaultdict(list)
        for s in dec:
            if s["stats"]["v_mean"] is not None:
                v[s["today_label"]].append(s["stats"]["v_mean"])
        out[clip] = {"lap": float(np.median(lap)) if lap else None, "v": {k: float(np.median(x)) for k, x in v.items()}}
    return out


def dev(o: Path) -> dict:
    res = json.load(open(o / "dev_segments.json"))
    table = {}
    for match, m in res.items():
        segs = m["segments"]
        ref = refs(segs)
        e = [s for s in segs if s["kind"] == "outlier_unknown" and s["units"]]
        cat = Counter()
        catd = defaultdict(list)
        for s in e:
            c = sort_e(s, ref[s["clip"]])
            cat[c] += s["units"]
            catd[c].append(s)
        moved = []
        for s in e:
            if s["truth"] in ("TEAM_A", "TEAM_B") and own(s, "today", s["truth"]) is not None and \
                    own(s, "bg", s["truth"]) is not None:
                moved.append(own(s, "bg", s["truth"]) - own(s, "today", s["truth"]))
        rows = {}
        for r in READINGS:
            c = Counter()
            for s in segs:
                x = s[r]
                ans = x["answer"]
                t = s["truth"]
                inside_any = x["dA"] is not None and min(x["dA"], x["dB"]) <= OUT_D
                if s["kind"] == "outlier_unknown":
                    if t in ("TEAM_A", "TEAM_B"):
                        if own(s, r, t) is not None and own(s, r, t) <= OUT_D:
                            c["e_units_inside_own"] += s["units"]
                        if ans in ("TEAM_A", "TEAM_B"):
                            c["e_units_right" if ans == t else "e_units_WRONG"] += s["units"]
                            c["e_segments_answered"] += 1
                    if t == "NP" and ans in ("TEAM_A", "TEAM_B"):
                        c["NP_units_team_answer_rule"] += s["units"]
                if t == "NP":
                    c["NP_segments"] += 1
                    c["NP_units"] += s["units"]
                    if inside_any:
                        c["NP_units_inside_a_kit"] += s["units"]
                        c["NP_segments_inside_a_kit"] += 1
                    if ans in ("TEAM_A", "TEAM_B"):
                        c["NP_units_team_answer_if_everywhere"] += s["units"]
                if s["kind"] == "decided_team":
                    c["decided_segments"] += 1
                    if ans != s["today_label"]:
                        c["decided_changed_if_everywhere"] += 1
                        c["decided_changed_units"] += s["units"]
                        c["decided_changed_to_" + ans] += 1
            rows[r] = dict(sorted(c.items()))
        table[match] = {"reproduce": m["today_reproduces_stored_max_abs"],
                        "e_units": sum(s["units"] for s in e), "e_segments": len(e),
                        "e_sorted_units": dict(cat.most_common()),
                        "e_bg_share_median": round(float(np.median([s["stats"]["bg_share"] for s in e])), 3) if e else None,
                        "e_own_dist_change_bg_median": round(float(np.median(moved)), 3) if moved else None,
                        "readings": rows}
    return table


def demo(o: Path) -> dict:
    res = json.load(open(o / "demo_segments.json"))
    segs = res["segments"]
    ref = refs(segs + [])
    e = [s for s in segs if s["kind"] == "outlier_unknown"]
    cat = Counter()
    for s in e:
        cat[sort_e(s, ref.get(s["clip"], {"lap": None, "v": {}}))] += s["observed_rows"]
    rows = {}
    for r in READINGS:
        c = Counter()
        for s in e:
            ans = s[r]["answer"]
            if ans in ("TEAM_A", "TEAM_B"):
                c["segments_answered"] += 1
                c["observed_rows_answered"] += s["observed_rows"]
                if s["truth"] == "NP?":
                    c["proxy_np_rows_answered"] += s["observed_rows"]
        for s in segs:
            if s["kind"] in ("keeper_slot", "role") and s[r]["answer"] in ("TEAM_A", "TEAM_B"):
                c["keeper_or_role_segments_inside_a_kit"] += 1
        rows[r] = dict(sorted(c.items()))
    return {"e_segments": len(e), "e_observed_rows": sum(s["observed_rows"] for s in e),
            "e_sorted_rows": dict(cat.most_common()),
            "e_bg_share_median": round(float(np.median([s["stats"]["bg_share"] for s in e if s["stats"]["bg_share"] is not None])), 3),
            "readings": rows}


if __name__ == "__main__":
    o = Path(sys.argv[1]).expanduser()
    out = {}
    if (o / "dev_segments.json").exists():
        out["dev"] = dev(o)
    if (o / "demo_segments.json").exists():
        out["demo"] = demo(o)
    (o / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
