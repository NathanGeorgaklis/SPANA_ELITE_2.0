"""Targeted tests for tools/target_outline_plan.py (measurement helpers, DECISIONS 2026-12-18). Made-up cases."""
import numpy as np
import pytest

from tools.target_outline_plan import (NOT_LABELLED, NOTHING, ON_ANOTHER, ON_HIM, SHARED, UNCLEAR, accepted,
                                       box_shares, carry_point, mask_iou, outline_class, reach_count, rival_share,
                                       steady, geometry, upper95)

P = dict(most=0.5, clear=0.10, large=0.30)
HIM, OTHER = [10, 10, 30, 50], [40, 10, 60, 50]          # two labelled boxes side by side, in picture coordinates


def blob(x0, y0, x1, y1, shape=(80, 80)):
    m = np.zeros(shape, bool)
    m[y0:y1, x0:x1] = True
    return m


def test_outline_on_him():
    c, other, me, ov = outline_class(blob(12, 12, 28, 48), (0, 0), {"1": HIM, "2": OTHER}, "1", **P)
    assert (c, other) == (ON_HIM, None) and me == 1.0 and ov == 0.0


def test_outline_on_another_person():
    c, other, _me, ov = outline_class(blob(42, 12, 58, 48), (0, 0), {"1": HIM, "2": OTHER}, "1", **P)
    assert (c, other, ov) == (ON_ANOTHER, "2", 1.0)


def test_outline_shared_by_two_people():
    c, other, me, ov = outline_class(blob(20, 20, 50, 40), (0, 0), {"1": HIM, "2": OTHER}, "1", **P)
    assert c == SHARED and other == "2" and me == pytest.approx(1 / 3) and ov == pytest.approx(1 / 3)


def test_no_outline_is_nothing():
    assert outline_class(np.zeros((80, 80), bool), (0, 0), {"1": HIM}, "1", **P)[0] == NOTHING
    assert outline_class(None, (0, 0), {"1": HIM}, "1", **P)[0] == NOTHING


def test_he_is_not_labelled_and_on_another_when_it_holds_someone():
    assert outline_class(blob(12, 12, 28, 48), (0, 0), {"2": OTHER}, "1", **P)[0] == NOT_LABELLED
    assert outline_class(blob(42, 12, 58, 48), (0, 0), {"2": OTHER}, "1", **P)[:2] == (ON_ANOTHER, "2")


def test_on_him_needs_the_clear_margin_over_an_overlapping_box():
    # both labelled boxes hold almost all of the outline: not clearly his -> SHARED, never ON_HIM
    near = [12, 10, 32, 50]
    assert outline_class(blob(12, 12, 28, 48), (0, 0), {"1": HIM, "2": near}, "1", **P)[0] == SHARED
    assert outline_class(blob(12, 12, 28, 48), (0, 0), {"1": HIM, "2": near}, "1", most=0.5, clear=0.0, large=0.3)[0] == ON_HIM


def test_mostly_outside_every_box_is_unclear():
    assert outline_class(blob(0, 60, 40, 80), (0, 0), {"1": HIM, "2": OTHER}, "1", **P)[0] == UNCLEAR


def test_shares_use_the_crop_origin():
    m = blob(2, 2, 18, 38)                                   # crop starts at (10, 10): the blob is inside HIM
    assert box_shares(m, (10, 10), {"1": HIM, "2": OTHER}) == {"1": 1.0, "2": 0.0}


def test_mask_iou_and_rival_share():
    a, b = blob(0, 0, 10, 10), blob(5, 0, 15, 10)
    assert mask_iou(a, b) == pytest.approx(50 / 150)
    assert mask_iou(a, None) == 0.0
    assert rival_share(a, [b, blob(0, 0, 2, 10)]) == pytest.approx(0.5)
    assert rival_share(a, []) == 0.0


def test_steady_refuses_a_jump_in_size_or_place():
    g = geometry(blob(10, 10, 20, 50))                       # height 40
    assert steady(g, geometry(blob(12, 10, 22, 50)), 1.5, 0.25)
    assert not steady(g, geometry(blob(30, 10, 40, 50)), 1.5, 0.25)          # moved 20 px = 0.5 of his height
    assert not steady(g, geometry(blob(10, 10, 20, 30)), 1.5, 0.25)          # half the area
    assert not steady(None, g, 1.5, 0.25)


def test_accepted_sets_and_the_prefix_rule():
    rows = [{"exists": True, "a": True, "b": True, "c": True},
            {"exists": True, "a": False, "b": True, "c": True},
            {"exists": True, "a": True, "b": True, "c": True},
            {"exists": False, "a": True, "b": True, "c": True}]
    assert accepted(rows, "a") == [True, False, True, False]
    assert accepted(rows, "bc") == [True, True, True, False]
    assert accepted(rows, "abc") == [True, False, True, False]
    assert accepted(rows, "abc_prefix") == [True, False, False, False]


def test_carry_point_through_camera_transforms():
    shift = [[1, 0, 5], [0, 1, -2]]
    zoom = [[2, 0, 0], [0, 2, 0]]
    assert carry_point((10, 10), 40, [shift, zoom]) == pytest.approx((30, 16, 80))
    assert carry_point((10, 10), 40, [shift, None]) is None


def test_reach_count_only_one_in_reach_separates():
    people = {"1": (100, 100), "2": (300, 100)}
    r = reach_count((90, 100), 100, 0.5, people, "1", base_h=0.35, speed_h_per_s=2.0, margin_h=0.35)
    assert r["reach_h"] == pytest.approx(1.35) and r["others_in_reach"] == 0 and r["separated"]
    assert r["slack_h"] == pytest.approx((2.1 - 0.1) / 2)


def test_reach_count_two_in_reach_needs_the_margin():
    people = {"1": (100, 100), "2": (120, 100), "3": (400, 400)}
    r = reach_count((95, 100), 100, 0.5, people, "1", 0.35, 2.0, 0.35)
    assert r["others_in_reach"] == 1 and r["nearest"] and not r["separated"]          # 0.05 against 0.25: too close
    far = reach_count((95, 100), 100, 0.5, {"1": (100, 100), "2": (200, 100)}, "1", 0.35, 2.0, 0.35)
    assert far["others_in_reach"] == 1 and far["separated"]                           # 0.05 against 1.05


def test_reach_count_refuses_when_he_is_out_of_reach_or_not_the_nearest():
    out = reach_count((0, 0), 100, 0.1, {"1": (100, 100)}, "1", 0.35, 2.0, 0.35)
    assert not out["in_reach"] and not out["separated"]
    other = reach_count((119, 100), 100, 0.5, {"1": (100, 100), "2": (120, 100)}, "1", 0.35, 2.0, 0.35)
    assert not other["nearest"] and not other["separated"]


def test_reach_count_same_side_only():
    people = {"1": (100, 100), "2": (120, 100), "3": (130, 100)}
    assert reach_count((95, 100), 100, 0.5, people, "1", 0.35, 2.0, 0.35)["others_in_reach"] == 2
    r = reach_count((95, 100), 100, 0.5, people, "1", 0.35, 2.0, 0.35, only=[])
    assert r["others_in_reach"] == 0 and r["separated"]


def test_upper95():
    assert upper95(0, 100) == pytest.approx(1 - 0.05 ** (1 / 100))
    assert upper95(0, 0) is None
    assert upper95(1, 100) > upper95(0, 100)
