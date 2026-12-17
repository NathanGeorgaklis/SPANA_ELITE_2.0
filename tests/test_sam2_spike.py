"""SAM 2 crowd test (DECISIONS 2026-12-15): scoring, the CONFIDENT / ABSTAIN check, episodes. Synthetic masks and
documents only: no footage, no model."""
import numpy as np
import pytest
import yaml

from spana.evaluation import NESTED_V2, _match
from tools.sam2_spike_plan import (ABSTAIN, RIGHT, WRONG, Labels, bar, best_two, check, crop_of, episodes_labelled,
                                   first_rule, frame_list, load_config, mask_box_iou, rle_decode, rle_encode,
                                   score_episode, uncertain_runs)

CFG = load_config("config/sam2_spike.yaml")
MATCH = lambda g, gt, b, o: _match(g, gt, b, NESTED_V2, o)   # noqa: E731


def test_config_fails_closed(tmp_path):
    good = yaml.safe_load(open("config/sam2_spike.yaml"))
    for bad in ({**good, "min_box_iou": 1.5}, {**good, "min_objects": 1}, {**good, "extra": 1},
                {k: v for k, v in good.items() if k != "min_margin"}, {**good, "min_margin": True}):
        p = tmp_path / "c.yaml"
        p.write_text(yaml.safe_dump(bad))
        with pytest.raises(SystemExit):
            load_config(p)


def test_mask_box_iou_and_rle():
    m = np.zeros((40, 60), dtype=bool)
    m[10:30, 20:30] = True                                # 200 px, inside the box below (origin 100, 50)
    assert mask_box_iou(m, [120, 60, 130, 80], (100, 50)) == pytest.approx(1.0)
    assert mask_box_iou(m, [120, 60, 140, 80], (100, 50)) == pytest.approx(0.5)
    assert mask_box_iou(m, [0, 0, 10, 10], (100, 50)) == 0.0          # outside the crop
    for x in (m, ~m, np.zeros((3, 3), bool), np.ones((2, 5), bool)):
        assert (rle_decode(rle_encode(x)) == x).all()


def test_best_two():
    assert best_two([0.1, 0.6, 0.4]) == (1, 0.6, 0.4)
    assert best_two([0.0, 0.0])[0] is None and best_two([])[0] is None


def _ok(i, n=3):
    v = [0.05] * n
    v[i] = 0.6
    return v


def test_check_confident_and_every_abstain_reason():
    own = {"a": 0, "b": 1}
    good = check({"a": _ok(0), "b": _ok(1)}, {"a": _ok(0), "b": _ok(1)}, own, CFG)
    assert all(c["confident"] for c in good.values())
    cases = {
        "NO_FORWARD_BOX": ({"a": [0, 0, 0], "b": _ok(1)}, {"a": None, "b": _ok(1)}),
        "FORWARD_NOT_CLEAR": ({"a": [0.6, 0.55, 0], "b": _ok(1)}, {"a": _ok(0), "b": _ok(1)}),
        "FORWARD_SHARED_BOX": ({"a": _ok(1), "b": _ok(1)}, {"a": _ok(0), "b": _ok(1)}),
        "BACKWARD_NOT_CLEAR": ({"a": _ok(0), "b": _ok(1)}, {"a": [0.2, 0.1, 0], "b": _ok(1)}),
        "BACKWARD_SHARED_BOX": ({"a": _ok(0), "b": _ok(1)}, {"a": _ok(1), "b": _ok(1)}),
        "BACKWARD_DISAGREES": ({"a": _ok(0), "b": _ok(1)}, {"a": _ok(2), "b": _ok(1)}),
    }
    for why, (f, b) in cases.items():
        c = check(f, b, own, CFG)
        assert not c["a"]["confident"] and c["a"]["abstain_reason"] == why, why
    # the priors are the stated ones: 0.30 and 0.10 (DECISIONS 2026-12-15)
    assert check({"a": [0.30, 0.20], "b": [0, 0.5]}, {"a": [0.5, 0], "b": [0, 0.5]}, own, CFG)["a"]["confident"]
    assert not check({"a": [0.29, 0.0], "b": [0, 0.5]}, {"a": [0.5, 0], "b": [0, 0.5]}, own, CFG)["a"]["confident"]
    assert not check({"a": [0.40, 0.31], "b": [0, 0.5]}, {"a": [0.5, 0], "b": [0, 0.5]}, own, CFG)["a"]["confident"]


def test_score_episode():
    c = {"a": {"forward": 0, "confident": True}, "b": {"forward": 1, "confident": True}}
    start = {"a": "7", "b": "9"}
    assert score_episode(c, start, {0: "7", 1: "9"})["verdict"] == RIGHT
    s = score_episode(c, start, {0: "9", 1: "7"})                     # swapped: confident and wrong
    assert s["verdict"] == WRONG and s["objects"] == {"a": "wrong", "b": "wrong"}
    s = score_episode(c, start, {0: "7"})                              # box 1 belongs to no labelled player
    assert s["verdict"] == WRONG and s["objects"]["b"] == "wrong"
    c2 = {"a": {"forward": 1, "confident": False}, "b": {"forward": 1, "confident": True}}
    s = score_episode(c2, start, {0: "7", 1: "9"})                    # the check caught the wrong forward box
    assert s["verdict"] == ABSTAIN and s["forward_only_verdict"] == WRONG and s["objects"]["a"] == "abstain"
    c3 = {"a": {"forward": None, "confident": False}, "b": {"forward": 1, "confident": True}}
    assert score_episode(c3, start, {1: "9"})["forward_only"]["a"] is None


def test_bar_words():
    assert bar([RIGHT, RIGHT, ABSTAIN, ABSTAIN]) == "GO"              # exactly half
    assert bar([RIGHT, ABSTAIN, ABSTAIN, ABSTAIN]) == "MAYBE"         # exactly a quarter
    assert bar([RIGHT, ABSTAIN, ABSTAIN, ABSTAIN, ABSTAIN]) == "NO-GO"  # under a quarter
    assert bar([RIGHT] * 9 + [WRONG]) == "NO-GO"                      # one confident wrong player
    assert bar([]) == "NO-GO"


def test_frame_list_and_crop():
    assert frame_list(10, 16, 2) == [10, 12, 14, 16] and frame_list(10, 15, 2) == [10, 12, 14, 15]
    assert frame_list(5, 5, 1) == [5]
    assert crop_of([[100, 100, 120, 140], [130, 110, 150, 150]], 1.0, 1920, 1080) == [60, 60, 190, 190]
    x0, y0, x1, y1 = crop_of([[0, 0, 11, 41]], 1.0, 100, 100)
    assert x0 == 0 and y0 == 0 and (x1 - x0) % 2 == 0 and (y1 - y0) % 2 == 0


# ------------------------------------------------------------------ synthetic tracks for the episodes

def _row(tid, box, identity="CERTAIN", rivals=(), source="OBSERVED", det=0, confirmed=True):
    return {"track_id": tid, "box": box, "identity": identity, "identity_rivals": list(rivals), "source": source,
            "detection_index": det if source == "OBSERVED" else None, "confirmed": confirmed}


def _crossing(swap_back=True, uncertain_before=False):
    """Two players walk towards each other, overlap on frames 10-19 (track A uncertain with rival B), part again."""
    frames, dets, players = [], [], {}
    for f in range(40):
        xa, xb = 100 + 10 * f, 600 - 10 * f
        if 10 <= f <= 19:
            xa, xb = 300, 310
        elif f >= 20:
            xa, xb = (300 + 10 * (f - 19), 310 - 10 * (f - 19)) if swap_back else (310 - 10 * (f - 19), 300 + 10 * (f - 19))
        ba, bb = [xa, 200, xa + 40, 300], [xb, 200, xb + 40, 300]
        ida = "IDENTITY_UNCERTAIN" if 10 <= f <= 24 or (uncertain_before and f < 10) else "CERTAIN"
        frames.append({"frame": f, "tracks": [_row("A", ba, ida, ["B"] if ida != "CERTAIN" else [], det=0),
                                              _row("B", bb, det=1)]})
        dets.append({"frame": f, "detections": [ba + [0.9, 0, 0], bb + [0.9, 0, 0], [5, 5, 8, 8, 0.5, 3, 0]]})
        if f % 6 == 0:
            pa, pb = (ba, bb)
            players[f] = {"1": pa, "2": pb}
    tdoc = {"video": {"fps": 30.0, "width": 1920, "height": 1080, "path": "x/CLIP.mp4"}, "frames": frames}
    ddoc = {"class_names": ["player", "goalkeeper", "referee", "ball"], "frames": dets}
    lab = Labels(sorted(players), players, {}, {})
    return tdoc, ddoc, lab


def test_uncertain_runs_and_rule():
    tdoc, _d, _l = _crossing()
    runs = uncertain_runs(tdoc)
    assert [(r.track, r.first, r.last, r.onset_rivals) for r in runs] == [("A", 10, 24, {"B"})]
    dec = [{"kind": "identity_uncertain", "track_id": "B", "rival": "A", "frame": 10, "rule": "CROSSING"},
           {"kind": "identity_uncertain", "track_id": "A", "rival": "B", "frame": 12, "rule": "CONTESTED_MATCH"},
           {"kind": "identity_uncertain", "track_id": "A", "rival": "B", "frame": 30, "rule": "AMBIGUOUS_SPAWN"}]
    assert first_rule(dec, runs) == "CROSSING"            # the event that opened the run, logged on the rival
    assert first_rule(dec[1:], runs) == "CONTESTED_MATCH"  # none before the run: the first one inside it


def test_episode_start_end_objects_and_candidates():
    tdoc, ddoc, lab = _crossing()
    eps, exc = episodes_labelled("CLIP", tdoc, ddoc, [], lab, [], CFG, MATCH)
    assert exc == [] and len(eps) == 1
    ep = eps[0]
    assert (ep["start"], ep["end"]) == (6, 24)            # last labelled CERTAIN frame before 10; first apart after
    assert [(o["obj"], o["player"]) for o in ep["objects"]] == [("A", "1"), ("B", "2")]
    assert len(ep["start_cands"]) == 2 and len(ep["end_cands"]) == 2          # the ball is never a candidate
    assert ep["end_cand_player"] == {0: "1", 1: "2"}
    assert ep["objects"][0]["box"] == [160.0, 200.0, 200.0, 300.0]           # our detection box at START


def test_episode_without_a_certain_start_is_excluded():
    tdoc, ddoc, lab = _crossing(uncertain_before=True)
    eps, exc = episodes_labelled("CLIP", tdoc, ddoc, [], lab, [], CFG, MATCH)
    assert eps == [] and [x["reason"] for x in exc] == ["NO_START"]


def test_transfer_marks_the_episode_a_real_swap():
    tdoc, ddoc, lab = _crossing(swap_back=False)
    tr = {"track_id": "A", "frame": 24, "previous_frame": 6, "from": "1", "to": "2"}
    eps, _x = episodes_labelled("CLIP", tdoc, ddoc, [], lab, [tr], CFG, MATCH)
    assert len(eps) == 1 and eps[0]["type"] == "REAL_SWAP" and eps[0]["transfers"] == [tr]
