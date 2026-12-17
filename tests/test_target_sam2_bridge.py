"""Automatic SAM 2 bridges of the target's gaps (`target.sam2_bridge`, spana.target 2.12.0, decision 2026-12-17,
records/target_through_crowds_2026-12-17), on synthetic tracks: the follower, the document and every guard of its
validator. Each guard has a test that fails when the guard is removed."""
from __future__ import annotations

import copy
import dataclasses

import pytest

from spana.artifacts import ArtifactError, validate_target
from spana.config import ConfigError
from spana.identity.follower import Selection, follow, target_document
from tests.test_target_follow import CFG, A, AU, N, tracks_doc
from tools.target_bridge_stage import job_key

ON = dataclasses.replace(CFG, target=dataclasses.replace(CFG.target, sam2_bridge=True))
OFF = dataclasses.replace(CFG, target=dataclasses.replace(CFG.target, sam2_bridge=False))
SEL = Selection.track_at_frame("t1", 1)


def crowd(n=12):
    """t1 followed from frame 1, CERTAIN to 3, IDENTITY_UNCERTAIN on 4-5 (t0 beside it), CERTAIN again from 6: today
    ABSTAIN AFTER_UNCERTAIN for the rest of the clip (the gap the bridge is for)."""
    frames = [{"t0": N, "t1": N}] + [{"t0": A, "t1": A}] * 3 + [{"t0": A, "t1": AU}] * 2 + [{"t0": A, "t1": A}] * (n - 6)
    return tracks_doc(frames)


def bridge(frame=7, track="t1", **ev):
    e = {"forward_best": 0.62, "forward_second": 0.05, "backward_best": 0.6, "backward_second": 0.02,
         "frames": [3, frame], "crop": [0, 0, 400, 300], "rivals_forward": {"R0": 0.01},
         "rivals_backward": {"B0": 0.0}, "out_of_picture_s": 0.0, "gpu_s": 1.0}
    e.update(ev)
    return {"frame": frame, "track_id": track, "from_track": "t1", "last_target_frame": 3, "automatic": True,
            "evidence": e}


def test_a_confident_bridge_answers_target_on_the_far_side_marked_and_nothing_before_it_changes():
    tr = crowd()
    before, _ = follow(tr, SEL, ON)
    after, _ = follow(tr, SEL, ON, bridges=[bridge()])
    assert [(f["state"], f["reason"]) for f in before[6:]] == [("ABSTAIN", "AFTER_UNCERTAIN")] * 5
    assert before[:6] == after[:6]                                            # frames before E unchanged
    assert {(f["state"], f["reason"], f["track_id"]) for f in after[6:]} == {("TARGET", "SAM2_BRIDGE", "t1")}
    doc = target_document(tr, SEL, ON, ["test"], bridges=[bridge()])
    assert doc["schema_version"] == "2.12.0" and doc["bridges"][0]["automatic"] is True
    validate_target(doc, tr)
    off = target_document(tr, SEL, OFF, ["test"])
    assert off["bridges"] == [] and CFG.target.sam2_bridge is True            # ON: Part B bar met (2026-12-17)


def test_no_bridge_with_the_switch_off_and_none_onto_a_box_that_cannot_be_target():
    tr = crowd()
    with pytest.raises(ValueError, match="sam2_bridge is false"):
        target_document(tr, SEL, OFF, ["test"], bridges=[bridge()])
    with pytest.raises(ValueError, match="not observed, confirmed and CERTAIN"):
        follow(tr, SEL, ON, bridges=[bridge(frame=5)])                       # t1 is uncertain on frame 5


def _bad(change, match):
    tr = crowd()
    doc = target_document(tr, SEL, ON, ["test"], bridges=[bridge()])
    d = copy.deepcopy(doc)
    change(d)
    with pytest.raises(ArtifactError, match=match):
        validate_target(d, tr)


def test_the_validator_needs_both_directions_clear():
    _bad(lambda d: d["bridges"][0]["evidence"].update(backward_best=0.0, backward_second=0.0), "backward outline")
    _bad(lambda d: d["bridges"][0]["evidence"].update(forward_second=0.6), "forward outline")


def test_the_validator_refuses_a_bridge_out_of_the_picture_too_long_or_too_late():
    _bad(lambda d: d["bridges"][0]["evidence"].update(out_of_picture_s=1.5), "out of the picture")
    _bad(lambda d: d["target_config"].update(sam2_bridge_max_s=0.1), "sam2_bridge_max_s")


def test_the_validator_refuses_bridges_with_the_switch_off_and_bridge_reasons_without_a_bridge():
    _bad(lambda d: d["target_config"].update(sam2_bridge=False), "sam2_bridge")
    _bad(lambda d: d.update(bridges=[]), "SAM2_BRIDGE|TARGET on")


def test_the_validator_refuses_a_bridge_across_a_camera_cut():
    tr = crowd()
    tr["frames"][5]["camera"]["status"] = "UNKNOWN"          # the camera cannot be followed between S and E
    with pytest.raises(ArtifactError, match="camera break"):
        target_document(tr, SEL, ON, ["test"], bridges=[bridge()])


def test_config_fails_closed_and_the_priors_are_the_stated_ones():
    for bad in ({"sam2_bridge": 1}, {"sam2_bridge_min_box_iou": 0.0}, {"sam2_bridge_min_margin": 0.0},
                {"sam2_bridge_max_s": 0.0}, {"sam2_bridge_out_of_picture_max_s": -1.0}):
        with pytest.raises(ConfigError):
            dataclasses.replace(CFG.target, **bad).validate()
    t = CFG.target
    assert (t.sam2_bridge_min_box_iou, t.sam2_bridge_min_margin, t.sam2_bridge_max_s,
            t.sam2_bridge_out_of_picture_max_s) == (0.30, 0.10, 10.0, 1.0)


def test_the_stage_reuses_a_job_only_when_its_inputs_are_the_same():
    j = {"id": "a", "frames": [1, 2], "s": 1}
    assert job_key(j) == job_key(dict(j, id="b")) != job_key(dict(j, s=2))
