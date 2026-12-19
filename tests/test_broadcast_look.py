"""Broadcast ceiling look (records/broadcast_ceiling_look_2026-12-19): the shot-kind rules, the review item builder and
the scorer, on made-up frames and made-up answers."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "records" / "broadcast_ceiling_look_2026-12-19"))

import review_plan as rp  # noqa: E402
import shot_kinds as sk  # noqa: E402

RV = {"a_pictures_min": 4, "a_pictures_max": 6, "a_seconds_per_picture": 5.0, "gap_min_s": 1.0, "crowd_radius_h": 2.0,
      "crowd_bins": [0, 1, 3, 6], "crowd_min_others": 3, "cut_window_frames": 2, "bar1_within_s": [1.0, 3.0]}
FPS = 10.0


def rows_of(spec):
    """spec: [(state, n frames, track)] -> target rows from frame 100."""
    out, f = [], 100
    for state, n, track in spec:
        for _ in range(n):
            out.append({"frame": f, "t": f / FPS, "state": state, "reason": "TRACK_OBSERVED" if state == "TARGET" else "TRACK_ENDED",
                        "track_id": track, "box": [0, 0, 10, 20] if state in ("TARGET", "CANDIDATE") else None})
            f += 1
    return out


SPEC = [("TARGET", 100, "T1"), ("LOST", 5, "T1"), ("TARGET", 20, "T2"), ("LOST", 30, "T2"), ("CANDIDATE", 10, "T3"),
        ("LOST", 10, "T2"), ("TARGET", 30, "T4"), ("LOST", 40, "T4")]


def test_smooth_runs_and_stretches():
    f = sk.smooth_runs([1, 1, 1, 0, 1, 1, 0, 0, 0, 1], 2)
    assert f.tolist() == [True] * 6 + [False] * 3 + [True]
    kind = ["MAIN"] * 5 + ["OTHER"] * 2 + ["MAIN"] * 6
    cut = [False] * 13
    cut[9] = True
    assert sk.main_stretches(kind, cut) == [(0, 4), (7, 8), (9, 12)]


def test_wipes_pair_into_replays_in_order():
    ev = sk.wipe_events([0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1], 2)
    assert ev == [(1, 2), (6, 6), (19, 19)]
    assert sk.replay_blocks(ev, 5) == [(1, 6)]                       # the third wipe has no partner in time
    kind, _ev, blocks = sk.frame_kinds([0.8] * 20, [0.1] * 20, [0.9, 0.1, 0.1, 0.9, 0.9, 0.9, 0.1] + [0.9] * 13, [False] * 20, 10.0,
                                       {"main_min_grass": 0.5, "main_max_tallest_h": 0.35, "kind_min_run_s": 0.4,
                                        "wipe_max_distance": 0.3, "wipe_event_gap_s": 0.2, "replay_max_s": 0.5})
    assert blocks == [(1, 6)] and list(kind[:8]) == ["MAIN"] + ["REPLAY"] * 6 + ["MAIN"]


def test_bhattacharyya_is_zero_for_the_same_picture():
    h = np.array([0.25, 0.25, 0.5])
    assert sk.bhattacharyya(h, h) < 1e-6 and sk.bhattacharyya(np.array([1.0, 0, 0]), np.array([0, 1.0, 0])) == 1.0


def test_items_of_a_piece():
    rows = rows_of(SPEC)
    items = rp.piece_items("P", rows, FPS, RV)
    a = [i for i in items if i["kind"] == "a"]
    assert [(i["first"], i["last"]) for i in a] == [(100, 199), (205, 224), (275, 304)]
    assert len(a[0]["idx"]) == 4 and a[0]["idx"][0] == 0 and a[0]["idx"][-1] == 99       # 10 s: 4 pictures, ends included
    b = [i for i in items if i["kind"] == "b"]
    assert [(i["first"], i["last"]) for i in b] == [(225, 274), (305, 344)]              # the 0.5 s gap gets no gap item
    assert b[0]["mark_idx"] == 124 and len(b[0]["idx"]) == 3
    ret = [i for i in items if i["kind"] == "c" and i["sub"] == "return"]
    assert [(i["gap_first"], i["before_idx"], i["after_idx"]) for i in ret] == [(200, 99, 105), (225, 124, 175)]
    cand = [i for i in items if i["kind"] == "c" and i["sub"] == "candidate"]
    assert len(cand) == 1 and cand[0]["track_id"] == "T3" and cand[0]["before_idx"] == 124 and cand[0]["after_idx"] == 155


def test_long_stretch_gets_six_pictures_and_short_one_its_frames():
    assert rp.n_pictures(100.0, RV) == 6 and rp.n_pictures(0.2, RV) == 4
    assert rp.spread(5, 6, 4) == [5, 6] and rp.spread(0, 10, 6) == [0, 2, 4, 6, 8, 10]


def test_cap_leaves_out_shortest_stretches_first_and_never_gaps():
    items = rp.piece_items("P", rows_of(SPEC), FPS, RV)
    kept, left = rp.cap_items(items, len(items) - 2)
    assert [(i["kind"], i["seconds"]) for i in left] == [("a", 2.0), ("a", 3.0)]
    assert sum(i["kind"] == "b" for i in kept) == 2


def test_crowd_count_and_bins():
    him = [100, 100, 120, 140]                                        # 40 high: radius 80
    others = [[150, 100, 170, 140], [100, 190, 120, 230], [300, 100, 320, 140]]
    assert rp.crowd_others(him, others, 2.0) == 1
    assert [rp.crowd_bin(n, RV["crowd_bins"]) for n in (0, 1, 2, 3, 5, 6, 12)] == [0, 1, 1, 2, 2, 3, 3]


def test_team_sample_is_spread_and_repeatable():
    cands = [{"piece": p, "bin": b, "k": k} for p in ("P1", "P2") for b in (0, 1, 2) for k in range(50)] + \
        [{"piece": "P1", "bin": 3, "k": 0}]
    s = rp.sample_team(cands, 60, 7)
    assert len(s) == 60 and s == rp.sample_team(cands, 60, 7)
    per = {}
    for c in s:
        per[(c["piece"], c["bin"])] = per.get((c["piece"], c["bin"]), 0) + 1
    assert per[("P1", 3)] == 1 and max(per.values()) - min(v for k, v in per.items() if k != ("P1", 3)) <= 1
    ids = rp.number_ids(s, 7)
    assert sorted(i["id"] for i in ids) == [f"item_{k:03d}" for k in range(60)] and [i["k"] for i in ids] != [i["k"] for i in s]


def test_upper_bound():
    assert rp.upper_bound_95(0, 0) is None
    assert abs(rp.upper_bound_95(0, 60) - 0.0487) < 0.001            # the rule of three, exactly
    assert rp.upper_bound_95(3, 3) == 1.0


def scored(answers, cut_frames=()):
    rows = rows_of(SPEC)
    key = rp.number_ids([dict(i, second=i["kind"] in ("a", "c")) for i in rp.piece_items("P", rows, FPS, RV)], 1)
    by = {}
    for it in key:
        tag = (it["kind"], it.get("sub"), it.get("first", it.get("gap_first")))
        by[tag] = it["id"]
    ans = {(by[tag], q): v for (tag, q), v in answers.items()}
    crowd = list(range(180, 200)) + list(range(205, 225))
    return rp.score_piece("P", rows, FPS, key, ans, cut_frames, crowd, {225: {"track_end": "LOST_EXPIRED"}}, RV), key, ans


def test_score_piece_on_made_up_answers():
    answers = {(("a", None, 100), "main"): "yes", (("a", None, 205), "main"): "no", (("a", None, 275), "main"): "yes",
               (("b", None, 225), "main"): "part", (("b", None, 305), "main"): "all",
               (("c", "return", 200), "main"): "no", (("c", "return", 225), "main"): "yes",
               (("a", None, 100), "second"): "yes", (("a", None, 205), "second"): "no"}
    s, key, ans = scored(answers, cut_frames=[226])
    assert s["followed_s"] == 24.5 and s["target_s"] == 15.0 and s["target_marked_no_s"] == 2.0
    # in the picture: 13 s right TARGET + 0.5 s unreviewed short gap + half of the 5 s "part" gap + the 4 s "all" gap
    assert s["in_picture_s"] == 20.0 and s["in_picture_s_bounds"] == [17.0, 22.5]
    assert s["crowd"] == {"followed_s": 2.0, "wrong_s": 2.0, "lost_gaps": 2, "lost_never_found": 0, "lost_s": 5.5}
    g = {x["first"]: x for x in s["gaps"]}
    assert g[225]["at_camera_cut"] and g[225]["track_end"] == "LOST_EXPIRED" and g[225]["candidate_frames"] == 10
    assert not g[200]["at_camera_cut"] and g[200]["return_same_player"] == "no" and not g[305]["found_again"]
    r = {x["gap_first"]: x for x in s["returns"]}
    assert r[200]["found"] == "wrong" and r[200]["kind"] == "after leaving the picture"
    assert r[225]["kind"] == "after a cut" and r[225]["found"] == "later" and r[225]["delay_s_at_most"] == 4.9
    assert r[225]["stopped_by"] == "no rule for a cut"
    assert r[305]["kind"] == "never left the picture" and r[305]["found"] == "never" and r[305]["stopped_by"] == "no offer"
    b1 = rp.bar1([s], RV)
    assert not b1["met"] and b1["returns"] == 2 and b1["found"] == {"wrong": 1, "later": 1}
    assert b1["lost_without_leaving"]["count"] == 1 and b1["line"].startswith("BAR 1: NOT MET. 0 of 2")
    assert rp.readable(key, ans) == {"asked": 6, "readable": 1, "not_readable": 1, "share": 0.5}


def test_bar1_met_only_when_every_return_is_immediate_and_right():
    rows = rows_of([("TARGET", 50, "T1"), ("LOST", 8, "T1"), ("TARGET", 50, "T2")])
    key = rp.number_ids(rp.piece_items("P", rows, FPS, RV), 1)
    ret = next(i for i in key if i["kind"] == "c")
    s = rp.score_piece("P", rows, FPS, key, {(ret["id"], "main"): "yes"}, [150], [], {}, RV)
    assert rp.bar1([s], RV)["met"] and s["returns"][0]["found"] == "within 1 s"
    s = rp.score_piece("P", rows, FPS, key, {(ret["id"], "main"): "no"}, [150], [], {}, RV)
    assert not rp.bar1([s], RV)["met"]


def test_bar2_on_made_up_answers():
    counts = {"all": {"TEAM_A": 600, "TEAM_B": 300, "UNKNOWN": 100, "REFEREE_OTHER": 50, "GK_A": 10},
              "crowd": {"TEAM_A": 30, "TEAM_B": 30, "UNKNOWN": 40}}
    sample = [{"id": f"t{k}", "label": lab, "bin": b} for k, (lab, b) in enumerate(
        [("TEAM_A", 0)] * 4 + [("TEAM_B", 2)] * 3 + [("UNKNOWN", 3)] * 2 + [("REFEREE_OTHER", 0)] * 1)]
    val = ["right", "right", "right", "wrong", "right", "wrong", "notplayer", "wrong", "notplayer", "wrong"]
    ans = {(it["id"], "main"): v for it, v in zip(sample, val)}
    b = rp.bar2(counts, sample, ans, RV)
    assert b["all"]["share_UNKNOWN"] == 0.1 and b["all"]["share_A_or_B"] == 0.9 and b["all"]["called_keeper_or_referee"] == 60
    assert b["crowd"]["share_UNKNOWN"] == 0.4
    assert b["sample"]["A_or_B"]["right"] == 4 and b["sample"]["A_or_B"]["wrong"] == 2 and b["sample"]["A_or_B"]["not_a_player"] == 1
    assert b["sample"]["UNKNOWN"] == {"items": 2, "not_a_player": 1, "on_a_player": 1, "cant_tell": 0}
    assert b["sample"]["keeper_or_referee"]["wrong"] == 1 and b["sample_crowd"]["items"] == 5
    assert not b["met"] and b["line"].startswith("BAR 2: NOT MET. 10.0 %")
    clean = rp.bar2({"all": {"TEAM_A": 5, "TEAM_B": 5}, "crowd": {}}, sample[:2], {("t0", "main"): "right", ("t1", "main"): "right"}, RV)
    assert clean["met"]
