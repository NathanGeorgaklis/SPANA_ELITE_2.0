"""SAM 2 on big crowds (DECISIONS 2026-12-16): items, the per-person start, the blind order, the scorer and the
moving crop's edge test. Synthetic documents and masks only: no footage, no model."""
import numpy as np
import pytest
import yaml

from tools.sam2_big_plan import (CANT, NO, YES, Window, blind_order, crowd_items, judge, load_config, mask_bbox,
                                 score, select, size_of, touches, tracker_answer)

BIG = load_config("config/sam2_big_crowds.yaml")


def test_config_fails_closed_and_reuses_the_spike_priors(tmp_path):
    spike = yaml.safe_load(open("config/sam2_spike.yaml"))
    for k in ("min_box_iou", "min_margin", "crop_pad_h", "max_lookback_s", "max_episode_s", "apart_max_iou",
              "target_fps"):
        assert BIG["spike"][k] == spike[k]
    assert BIG["spike"]["volume_name"] == BIG["volume_name"] != spike["volume_name"]
    good = yaml.safe_load(open("config/sam2_big_crowds.yaml"))
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "sam2_spike.yaml").write_text(open("config/sam2_spike.yaml").read())
    for bad in ({**good, "strip_frames": 9}, {**good, "extra": 1}, {**good, "seed": True},
                {k: v for k, v in good.items() if k != "max_items"}):
        p = tmp_path / "config" / "b.yaml"
        p.write_text(yaml.safe_dump(bad))
        with pytest.raises(SystemExit):
            load_config(p, root=tmp_path)


# ------------------------------------------------------------------ a synthetic window

def _row(tid, box, identity="CERTAIN", det=0, source="OBSERVED"):
    return {"track_id": tid, "box": box, "identity": identity, "identity_rivals": [], "source": source,
            "detection_index": det if source == "OBSERVED" else None, "confirmed": True}


def _window(n_frames=80, third=True, uncertain_b=False, born=False):
    """30 fps. A walks right, B walks left; they overlap on frames 29-41. C (optional) stands near the meeting point
    from frame 34 to 37 too. With `born`, the tracker spawns a new track D for B on frame 40 (B ends)."""
    frames, dets, dec = [], [], []
    for f in range(n_frames):
        xa = 100 + 10 * f if f < 30 else 400 if f < 40 else 400 + 10 * (f - 39)
        xb = 700 - 10 * f if f < 30 else 410 if f < 40 else 410 - 10 * (f - 39)
        ba, bb = [xa, 200, xa + 40, 300], [xb, 200, xb + 40, 300]
        rows = [_row("A", ba, det=0)]
        boxes = [ba + [0.9, 0, 0], bb + [0.9, 0, 0]]
        bid = "D" if born and f >= 40 else "B"
        rows.append(_row(bid, bb, "IDENTITY_UNCERTAIN" if uncertain_b and 30 <= f < 40 else "CERTAIN", det=1))
        if third:
            xc = 1500 if not 34 <= f <= 37 else 420
            bc = [xc, 205, xc + 40, 305]
            boxes.append(bc + [0.9, 0, 0])
            rows.append(_row("C", bc, det=2))
        frames.append({"frame": f, "tracks": rows})
        dets.append({"frame": f, "detections": boxes + [[5, 5, 8, 8, 0.5, 3, 0]]})
    for t in ("A", "B") + (("C",) if third else ()):
        dec.append({"kind": "spawn", "frame": 0, "track_id": t, "possible_predecessors": []})
    if born:
        dec.append({"kind": "spawn", "frame": 40, "track_id": "D", "possible_predecessors": ["B"]})
        dec.append({"kind": "end", "frame": 40, "track_id": "B"})
    tdoc = {"video": {"fps": 30.0, "width": 1920, "height": 1080}, "frames": frames}
    ddoc = {"class_names": ["player", "goalkeeper", "referee", "ball"], "frames": dets}
    return Window("CLIP", tdoc, ddoc, dec, 0, n_frames, BIG)


def test_crowd_item_per_person_start_and_end():
    w = _window()
    items, left = crowd_items(w)
    assert left == [] and len(items) == 1
    it = items[0]
    assert (it["onset"], it["end"], it["cut"], it["kind"]) == (29, 42, None, "CROWD")
    starts = {p["track"]: (p["start"], p["late"]) for p in it["people"]}
    # A and B: their own last frame before the crowd; C joins at 34, its own start is 33 (not the group's 28)
    assert starts == {"A": (28, False), "B": (28, False), "C": (33, False)}
    assert [p["box"] for p in it["people"] if p["track"] == "C"] == [[1500.0, 205.0, 1540.0, 305.0]]


def test_two_certain_tracks_are_a_pass_by_and_uncertainty_makes_a_crowd():
    assert crowd_items(_window(third=False))[0][0]["kind"] == "PASS_BY"
    assert crowd_items(_window(third=False, uncertain_b=True))[0][0]["kind"] == "CROWD"


def test_a_track_born_in_the_crowd_is_followed_only_once_alone():
    it = crowd_items(_window(third=False, born=True))[0][0]
    # D is spawned on frame 40 while still overlapping A, and the event ends before it stands alone
    assert it["dropped"] == {"D": "BORN_IN_CROWD_NEVER_ALONE"} and it["end"] == 42
    it = crowd_items(_window(n_frames=80, third=True, born=True))[0][0]
    assert {p["track"] for p in it["people"]} >= {"A", "B", "C"}


def test_select_is_deterministic_and_keeps_every_big_item():
    items = []
    for k in range(30):
        n = 5 if k % 10 == 0 else 1 + k % 3
        items.append({"window": "W", "onset": k, "kind": "CROWD" if n > 1 else "RESTART", "tracks": [str(k)],
                      "people": [{"track": str(j), "late": False} for j in range(n)], "peak_iou": 0.1})
    cfg = {**BIG, "max_items": 10}
    a, la = select([dict(i, people=[dict(p) for p in i["people"]]) for i in items], cfg)
    b, lb = select([dict(i, people=[dict(p) for p in i["people"]]) for i in items], cfg)
    assert [(i["id"], i["onset"]) for i in a] == [(i["id"], i["onset"]) for i in b]
    assert len(a) == 10 and {i["onset"] for i in a} >= {0, 10, 20}            # the three big ones always kept
    assert len(la) == 20 and all(x["reason"] == "OVER_THE_CAP" for x in la)
    assert [p["letter"] for p in a[0]["people"]][:2] == ["A", "B"]


def test_tracker_answer_places_only_observed_tracks():
    w = _window(third=False, born=True)
    it = crowd_items(w)[0][0]
    for p, L in zip(it["people"], "AB"):
        p["letter"] = L
    ans = tracker_answer(w, it)
    assert ans["A"] == {"det": 0, "identity": "CERTAIN"}
    assert ans["B"] is None                                                   # B ended; D took its place


def test_blind_order_fixed_and_both_ways():
    orders = [blind_order(f"item_{k:03d}", 20261216) for k in range(40)]
    assert orders == [blind_order(f"item_{k:03d}", 20261216) for k in range(40)]
    assert {o for o in orders} == {("SAM2", "TRACKER"), ("TRACKER", "SAM2")}


def test_judge_and_score_with_the_blind_order():
    assert judge(["A", "B"], {"answer": YES, "wrong": []}) == {"A": "right", "B": "right"}
    assert judge(["A", "B"], {"answer": NO, "wrong": ["B"]}) == {"A": "right", "B": "wrong"}
    assert judge(["A"], {"answer": CANT, "wrong": []}) == {"A": "cant"}
    assert judge(["A"], {"answer": NO, "wrong": []}) == {"A": "no_letter"}
    big = {**BIG, "big_people": 4}
    people = [{"letter": L, "late": False} for L in "ABCD"]
    items = [{"id": "i1", "kind": "CROWD", "people": people}, {"id": "i2", "kind": "CROWD", "people": people[:2]}]
    key = {"i1": {"answer1": "TRACKER", "answer2": "SAM2",
                  "answers": {"SAM2": {"A": {"det": 1}, "B": {"det": 2}, "C": {"det": 3}, "D": None},
                              "TRACKER": {"A": {"det": 2, "identity": "CERTAIN"}, "B": {"det": 1, "identity": "IDENTITY_UNCERTAIN"},
                                          "C": None, "D": None}}},
           "i2": {"answer1": "SAM2", "answer2": "TRACKER",
                  "answers": {"SAM2": {"A": None, "B": None}, "TRACKER": {"A": {"det": 0, "identity": "CERTAIN"}, "B": None}}}}
    # Nathan sees answer 1 (the tracker) on i1 and marks A and B wrong; answer 2 (SAM 2) Yes
    answers = {("i1", 1): {"answer": NO, "wrong": ["A", "B"]}, ("i1", 2): {"answer": YES, "wrong": []},
               ("i2", 1): {"answer": None, "wrong": []}, ("i2", 2): {"answer": YES, "wrong": []}}
    s = score(items, key, answers, big)
    sam = [r for r in s["rows"] if r["source"] == "SAM2" and r["item"] == "i1"][0]
    trk = [r for r in s["rows"] if r["source"] == "TRACKER" and r["item"] == "i1"][0]
    assert (sam["right"], sam["wrong"], sam["not_placed"]) == (3, 0, 1)
    assert (trk["right"], trk["wrong"], trk["not_placed"], trk["silent_wrong"]) == (0, 2, 2, 1)
    assert s["bar"]["SAM2"]["people"] == 4 and s["bar"]["verdict"] == "GO"          # 3 of 4, no No
    answers[("i1", 2)] = {"answer": NO, "wrong": ["C"]}
    assert score(items, key, answers, big)["bar"]["verdict"] == "NO-GO"              # a confident letter marked No
    answers[("i1", 2)] = {"answer": CANT, "wrong": []}
    s = score(items, key, answers, big)
    assert s["bar"]["SAM2"]["items"] == 0 and s["tables"]["cant_tell"]["SAM2"]["items"] == 1
    assert size_of(1) == "1" and size_of(3) == "2-3" and size_of(6) == "4-6" and size_of(7) == "7+"


def test_moving_crop_edge_test():
    m = np.zeros((100, 80), bool)
    m[40:60, 30:50] = True
    assert not touches(m, [100, 100, 180, 200], 1920, 1080, 4)
    m[40:60, 76:80] = True                                                    # reaches the right side
    assert touches(m, [100, 100, 180, 200], 1920, 1080, 4)
    assert not touches(m, [1840, 100, 1920, 200], 1920, 1080, 4)              # ... which is the frame border
    assert mask_bbox(m, [100, 100, 180, 200]) == [130.0, 140.0, 180.0, 160.0]
    assert not touches(np.zeros((5, 5), bool), [10, 10, 15, 15], 100, 100, 4)
