"""SAM 2 carry through unsure stretches (`target.sam2_carry`) and the automatic re-find after he left the picture
(`target.reacquire_after_exit`), spana.target 2.13.0, decision 2026-12-17, records/target_carry_2026-12-17. Synthetic
data only. Each guard has a test that fails when the guard is removed."""
from __future__ import annotations

import copy
import dataclasses

import pytest

from spana.artifacts import ArtifactError, validate_target
from spana.config import ConfigError
from spana.identity.follower import Selection, follow, target_document
from tests.test_reentry_offer import LOOKALIKE, ME, ME_AGAIN, SOMEONE, emb_doc, returning
from tests.test_target_follow import CFG, A, AU, N, tracks_doc
from tools.target_bridge_plan import carry
from tools.target_bridge_stage import carry_decision

ON = dataclasses.replace(CFG, target=dataclasses.replace(CFG.target, sam2_carry=True))
SEL = Selection.track_at_frame("t1", 1)


# ---------------------------------------------------------------- the carry rule (GPU side, re-run locally)

def _job(holders=("A", "B"), land_until=99):
    frames = [0, 1, 2, 3, 4]
    return {"frames": frames, "s": 0, "own": 0, "land_until": land_until, "min_box_iou": 0.30, "min_margin": 0.10,
            "rivals_k": 1, "cands": {str(f): [[0, 0, 10, 20], [50, 0, 60, 20]] for f in frames},
            "holders": {str(f): list(holders) for f in frames}}


def test_the_carry_runs_while_his_outline_sits_on_exactly_one_box_and_stops_on_two():
    fwd = {"0": {"TARGET": [0.9, 0.0]}, "1": {"TARGET": [0.8, 0.1]}, "2": {"TARGET": [0.7, 0.0]},
           "3": {"TARGET": [0.5, 0.45]}, "4": {"TARGET": [0.9, 0.0]}}
    c = carry(_job(), fwd)
    assert [x[0] for x in c["frames"]] == [1, 2] and c["stop"] == "TWO_BOXES" and c["stop_frame"] == 3


def test_the_carry_stops_on_no_box_on_a_box_a_rival_claims_and_on_a_box_no_track_holds():
    none = {str(f): {"TARGET": [0.9, 0.0]} for f in range(5)}
    none["2"] = {"TARGET": [0.1, 0.0]}
    assert carry(_job(), none)["stop"] == "NONE"
    claimed = {str(f): {"TARGET": [0.9, 0.0], "R0": [0.0, 0.9]} for f in range(5)}
    claimed["2"] = {"TARGET": [0.9, 0.0], "R0": [0.85, 0.0]}
    assert carry(_job(), claimed)["stop"] == "CLAIMED"
    assert carry(_job(holders=(None, "B")), {str(f): {"TARGET": [0.9, 0.0]} for f in range(5)})["stop"] == "NO_TRACK"


def _tracks_rows(n=5):
    return {"frames": [{"frame": f, "tracks": [{"track_id": "U", "state": "ACTIVE", "source": "OBSERVED",
                                                "box": [0.0, 0.0, 10.0, 20.0]}]} for f in range(n)]}


def test_a_carry_whose_backward_pass_does_not_come_back_to_his_box_is_refused():
    job = _job(holders=("U", "U"))
    fwd = {str(f): {"TARGET": [0.9, 0.0]} for f in range(5)}
    res = {"carry": carry(job, fwd), "crop": [0, 0, 1, 1], "gpu_s": 1.0}
    gap = {"track": "U"}
    ok, _ = carry_decision(job, dict(res, carry_backward={"TARGET": [0.9, 0.0]}), _tracks_rows(), gap)
    assert ok is not None and [x[0] for x in ok["frames"]] == [1, 2, 3, 4]
    bad, why = carry_decision(job, dict(res, carry_backward={"TARGET": [0.0, 0.9]}), _tracks_rows(), gap)
    assert bad is None and why["why"] == "BACKWARD:BACKWARD_DISAGREES"
    none, why = carry_decision(job, dict(res, carry_backward=None), _tracks_rows(), gap)
    assert none is None and why["why"].startswith("BACKWARD:")                  # never forward alone


# ---------------------------------------------------------------- the follower and the document

def crowd(n=12):
    """t1 CERTAIN to frame 3, IDENTITY_UNCERTAIN from 4 to 7 (today ABSTAIN), CERTAIN again from 8."""
    frames = [{"t0": N, "t1": N}] + [{"t0": A, "t1": A}] * 3 + [{"t0": A, "t1": AU}] * 4 + [{"t0": A, "t1": A}] * (n - 8)
    return tracks_doc(frames)


def a_carry(tr, first=4, last=7):
    rows = {fr["frame"]: {t["track_id"]: t for t in fr["tracks"]} for fr in tr["frames"]}
    return {"last_target_frame": first - 1, "from_track": "t1", "first": first, "last": last,
            "frames": [[f, "t1", list(rows[f]["t1"]["box"])] for f in range(first, last + 1)], "automatic": True,
            "evidence": {"forward_min_best": 0.6, "forward_min_margin": 0.4, "backward_best": 0.6,
                         "backward_second": 0.0, "stop": "WINDOW_END", "stop_frame": None, "crop": [0, 0, 1, 1],
                         "gpu_s": 1.0}}


def test_a_carry_keeps_him_target_through_the_unsure_stretch_and_he_stays_target_after():
    tr = crowd()
    before, _ = follow(tr, SEL, ON)
    after, _ = follow(tr, SEL, ON, carries=[a_carry(tr)])
    assert {(f["state"], f["reason"]) for f in before[3:]} >= {("ABSTAIN", "IDENTITY_UNCERTAIN")}
    assert {(f["state"], f["reason"]) for f in after[3:7]} == {("TARGET", "SAM2_CARRY")}
    assert {(f["state"], f["track_id"]) for f in after[7:]} == {("TARGET", "t1")}          # CERTAIN again: followed
    doc = target_document(tr, SEL, ON, ["test"], carries=[a_carry(tr)])
    assert doc["schema_version"] == "2.13.0"
    validate_target(doc, tr)
    with pytest.raises(ValueError, match="sam2_carry is false"):
        target_document(tr, SEL, CFG, ["test"], carries=[a_carry(tr)])


def _bad(change, match):
    tr = crowd()
    doc = target_document(tr, SEL, ON, ["test"], carries=[a_carry(tr)])
    d = copy.deepcopy(doc)
    change(d)
    with pytest.raises(ArtifactError, match=match):
        validate_target(d, tr)


def test_the_validator_needs_one_box_forward_and_a_clear_backward_pass():
    _bad(lambda d: d["carries"][0]["evidence"].update(forward_min_margin=0.02), "exactly one box")
    _bad(lambda d: d["carries"][0]["evidence"].update(backward_best=0.1), "backward pass")
    _bad(lambda d: d["carries"][0]["evidence"].update(backward_best=0.5, backward_second=0.45), "backward pass")
    _bad(lambda d: d["target_config"].update(sam2_carry=False), "sam2_carry")


def test_a_carry_across_a_camera_break_is_refused():
    tr = crowd()
    tr["frames"][5]["camera"]["status"] = "UNKNOWN"
    with pytest.raises(ArtifactError, match="camera break"):
        target_document(tr, SEL, ON, ["test"], carries=[a_carry(tr)])


# ---------------------------------------------------------------- re-find after he left the picture

RE = dataclasses.replace(CFG, target=dataclasses.replace(CFG.target, reacquire_after_exit=True, reentry_offer=True,
                                                          reentry_max_gap_s=10.0, reentry_min_similarity=0.6,
                                                          reentry_signature="mean"))


def test_re_find_after_exit_one_clear_candidate_becomes_target_without_a_tap():
    tr = returning(others={"t3": None})
    emb = emb_doc(tr, {"t1": (ME, ME), "t2": (ME_AGAIN, ME_AGAIN), "t3": (SOMEONE, SOMEONE)})
    frames, info = follow(tr, SEL, RE, (), emb)
    assert any(f["state"] == "TARGET" and f["track_id"] == "t2" for f in frames)
    assert info["relinks"][0]["confirmation"]["kind"] == "auto_reacquire"
    validate_target(target_document(tr, SEL, RE, ["test"], (), emb), tr, emb)
    off = dataclasses.replace(RE, target=dataclasses.replace(RE.target, reacquire_after_exit=False))
    assert not any(f["state"] == "TARGET" and f["track_id"] == "t2" for f in follow(tr, SEL, off, (), emb)[0])


def test_re_find_refused_when_two_candidates_fit():
    tr = returning(others={"t3": None})
    emb = emb_doc(tr, {"t1": (ME, ME), "t2": (ME_AGAIN, ME_AGAIN), "t3": (LOOKALIKE, LOOKALIKE)})
    frames, _ = follow(tr, SEL, RE, (), emb)
    assert not any(f["state"] == "TARGET" and f["track_id"] in ("t2", "t3") for f in frames)
    near = dataclasses.replace(RE, target=dataclasses.replace(RE.target, reacquire_min_margin=0.99))
    frames, _ = follow(returning(others={"t3": None}), SEL, near, (), emb_doc(
        returning(others={"t3": None}), {"t1": (ME, ME), "t2": (ME_AGAIN, ME_AGAIN), "t3": (SOMEONE, SOMEONE)}))
    assert not any(f["state"] == "TARGET" and f["track_id"] == "t2" for f in frames)   # margin below the prior


def test_config_fails_closed():
    for bad in ({"sam2_carry": 1}, {"sam2_carry_max_s": 0.0}, {"reacquire_after_exit": "yes"},
                {"reacquire_min_margin": 0.0}):
        with pytest.raises(ConfigError):
            dataclasses.replace(CFG.target, **bad).validate()
    assert (CFG.target.sam2_carry_max_s, CFG.target.reacquire_min_margin) == (10.0, 0.10)
