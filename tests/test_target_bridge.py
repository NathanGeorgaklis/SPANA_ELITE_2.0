"""Target through crowds, Part A tools (DECISIONS 2026-12-17): gaps, people around him, the SAM 2 landing and the
both-directions check, what a bridge answers and how it is scored. Synthetic data only."""
from pathlib import Path

import pytest
import yaml

from tools.target_bridge_plan import (backward_prompts, bridge_frames, bridge_verdict, crowd_size, eligible_flags,
                                      gap_bin, gaps, landing, load_config, verdict)

ROOT = Path(__file__).resolve().parents[1]


def _fr(f, state, track="T1", box=(0, 0, 10, 20)):
    return {"frame": f, "state": state, "reason": {"TARGET": "TRACK_OBSERVED", "ABSTAIN": "IDENTITY_UNCERTAIN",
                                                    "LOST": "TRACK_ENDED"}[state], "track_id": track,
            "box": list(box) if state == "TARGET" else None}


def test_config_reuses_the_spike_check_and_fails_closed(tmp_path):
    cfg = load_config(ROOT / "config" / "target_bridge.yaml")
    assert cfg["spike"]["min_box_iou"] == 0.30 and cfg["spike"]["min_margin"] == 0.10
    assert cfg["crop"]["max_grows"] == 3 and cfg["spike"]["volume_name"] == "spana-target-crowds"
    raw = yaml.safe_load((ROOT / "config" / "target_bridge.yaml").read_text())
    for bad in ({**raw, "rivals_k": 2.5}, {**raw, "extra": 1}, {**raw, "gap_bins_s": [3.0, 1.0]}):
        p = tmp_path / "c.yaml"
        p.write_text(yaml.safe_dump(bad))
        with pytest.raises(SystemExit):
            load_config(p, root=ROOT)


def test_gaps_start_after_a_target_frame_and_say_if_he_comes_back():
    doc = {"frames": [_fr(0, "ABSTAIN"), _fr(1, "TARGET"), _fr(2, "ABSTAIN"), _fr(3, "LOST"), _fr(4, "TARGET"),
                      _fr(5, "LOST")]}
    g = gaps(doc)
    assert [(x["s"], x["first"], x["last"], x["next_target"], x["cause"]) for x in g] == [
        (1, 2, 3, 4, "ABSTAIN/IDENTITY_UNCERTAIN"), (4, 5, 5, None, "LOST/TRACK_ENDED")]
    assert gap_bin(None, [1.0, 3.0]) == "> 3 s" and gap_bin(0.5, [1.0, 3.0]) == "< 1 s"


def test_crowd_size_counts_him_and_people_within_the_radius():
    me = [100, 100, 110, 140]                                  # height 40
    dets = [(0, me), (1, [150, 100, 160, 140]), (2, [300, 100, 310, 140])]
    assert crowd_size(me, dets, 2.0) == 2                     # 50 px away is inside 80 px; 200 px is not
    assert crowd_size(me, [], 2.0) == 1


def test_only_an_active_confirmed_certain_observed_track_is_a_landing():
    dets = [(0, [0, 0, 10, 20]), (1, [50, 0, 60, 20]), (2, [90, 0, 99, 20])]
    tr = {"tracks": [
        {"track_id": "A", "detection_index": 0, "source": "OBSERVED", "state": "ACTIVE", "confirmed": True,
         "identity": "CERTAIN", "box": [0, 0, 10, 20]},
        {"track_id": "B", "detection_index": 1, "source": "OBSERVED", "state": "ACTIVE", "confirmed": True,
         "identity": "IDENTITY_UNCERTAIN", "box": [50, 0, 60, 20]}]}
    assert eligible_flags(tr, dets) == ["A", None, None]


def _job(frames, elig, land_from=1, land_until=99, out_max=1):
    return {"frames": frames, "own": 0, "land_from": land_from, "land_until": land_until, "out_max_frames": out_max,
            "min_box_iou": 0.30, "min_margin": 0.10, "rivals_k": 1,
            "cands": {str(f): [[0, 0, 10, 20], [50, 0, 60, 20]] for f in frames},
            "eligible": {str(f): e for f, e in zip(frames, elig)}}


def test_landing_skips_an_uncertain_box_and_a_box_a_rival_claims():
    j = _job([0, 1, 2, 3], [["A", "B"], [None, "B"], ["A", "B"], ["A", "B"]])
    fwd = {"0": {"TARGET": [0.9, 0.0], "R0": [0.0, 0.9]},
           "1": {"TARGET": [0.9, 0.0], "R0": [0.0, 0.9]},          # his box is an uncertain track: go on
           "2": {"TARGET": [0.9, 0.0], "R0": [0.85, 0.0]},         # a rival claims the same box: go on
           "3": {"TARGET": [0.8, 0.1], "R0": [0.0, 0.7]}}
    got = landing(j, fwd)
    assert got["landed"] and got["frame"] == 3 and got["cand"] == 0 and got["track"] == "A"


def test_landing_stops_when_he_is_out_of_the_picture_too_long_and_stays_inside_the_gap():
    j = _job([0, 1, 2, 3], [["A", "B"]] * 4, out_max=1)
    fwd = {"0": {"TARGET": [0.9, 0.0]}, "1": {"TARGET": [0.1, 0.0]}, "2": {"TARGET": [0.0, 0.0]},
           "3": {"TARGET": [0.9, 0.0]}}
    assert landing(j, fwd) == {"landed": False, "reason": "OUT_OF_PICTURE", "frame": 2}
    j2 = _job([0, 1, 2], [["A", "B"]] * 3, land_from=5)
    assert landing(j2, {k: {"TARGET": [0.9, 0.0]} for k in ("0", "1", "2")})["reason"] == "NO_LANDING"


def test_verdict_needs_the_backward_outline_back_on_his_own_box_and_no_rival_there():
    j = _job([0, 3], [["A", "B"]] * 2)
    land = {"landed": True, "frame": 3, "cand": 0, "track": "A"}
    assert verdict(j, land, {"TARGET": [0.8, 0.1], "B0": [0.0, 0.7]})["confident"]
    assert verdict(j, land, {"TARGET": [0.1, 0.8], "B0": [0.0, 0.7]})["reason"] == "BACKWARD_DISAGREES"
    assert verdict(j, land, {"TARGET": [0.5, 0.45]})["reason"] == "BACKWARD_NOT_CLEAR"
    assert verdict(j, land, {"TARGET": [0.8, 0.1], "B0": [0.7, 0.0]})["reason"] == "BACKWARD_SHARED_BOX"
    assert not verdict(j, land, None)["confident"]                       # never on forward alone
    assert verdict(j, {"landed": False, "reason": "NO_LANDING"}, None)["reason"] == "NO_LANDING"
    assert backward_prompts(j, land)[0]["box"] == [0, 0, 10, 20]


def test_a_bridge_answers_the_landing_track_until_it_stops_being_certain_and_is_scored_like_an_offer():
    def t(identity):
        return {"track_id": "A", "state": "ACTIVE", "confirmed": True, "identity": identity, "source": "OBSERVED"}
    tracks = {"frames": [{"tracks": []}, {"tracks": [t("CERTAIN")]}, {"tracks": [t("CERTAIN")]},
                         {"tracks": [t("IDENTITY_UNCERTAIN")]}, {"tracks": [t("CERTAIN")]}]}
    fr = bridge_frames(tracks, "A", 1, None)
    assert fr == [1, 2]
    attr = {2: {"A": ("7", False)}}
    assert bridge_verdict(fr, "A", [2], attr, "7") == ("RIGHT", 2)
    assert bridge_verdict(fr, "A", [2], attr, "9") == ("WRONG", 2)
    assert bridge_verdict(fr, "A", [], attr, "7") == ("UNDECIDED", None)
