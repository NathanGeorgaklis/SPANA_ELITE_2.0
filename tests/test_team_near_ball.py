"""Team answers near the ball (`team.near_ball_answers`, spana.teams 1.15.0, decision 2026-12-17,
records/team_near_ball_2026-12-17), on synthetic clips: the rule, each guard, the validator, keeper-sides and the
config. Each guard has a test that fails when the guard is removed."""
import copy
import dataclasses

import numpy as np
import pytest

from spana.artifacts import TEAMS_SLOTS_VERSIONS, ArtifactError, validate_teams
from spana.config import ConfigError
from spana.teams.classifier import match_centres, segments_of_clip
from spana.teams.keeper_side import apply_keeper_sides, keeper_sides
from spana.teams.near_ball import chain, decide, near_ball_answers, targets
from tests.test_teams import BLUE, CFG, RED, clip, run, spec, two_kits

ON = dataclasses.replace(CFG.team, near_ball_answers=True)


def _unknown(doc, tid):
    """Today's answer on `tid` made UNKNOWN (the case the rule is for)."""
    for t in doc["tracks"]:
        if t["track_id"] == tid:
            for sg in t["segments"]:
                sg["label"], sg["reasons"] = "UNKNOWN", ["TOO_FEW_CLEAN_FRAMES"]
    return doc


def _path(tracks, frames, centre):
    return {"video": {"sha256": tracks["video"]["sha256"]},
            "frames": [{"frame": f, "state": "SEEN" if f in frames else "UNKNOWN", "center": centre}
                       for f in range(len(tracks["frames"]))]}


def _answers(specs, tid="U", seen=range(40, 46), tcfg=ON):
    doc, tracks = run(specs)
    _unknown(doc, tid)
    tr, det, imgs = clip(specs)
    segs = segments_of_clip("c1", tr, det, imgs, CFG.appearance, tcfg)
    centres = match_centres(segs, tcfg, CFG.output.score_decimals)
    box = next(r for r in tracks["frames"][40]["tracks"] if r["track_id"] == tid)["box"]
    path = _path(tracks, set(seen), [(box[0] + box[2]) / 2, box[3]])
    got = near_ball_answers("c1", tracks, det, path, doc["tracks"], centres, iter(imgs), CFG.appearance, tcfg,
                            CFG.output.score_decimals)
    return doc, tracks, got


def test_a_box_near_the_ball_unknown_today_takes_its_own_kit_and_nothing_else_changes():
    doc, tracks, got = _answers(two_kits([spec("U", 8, RED)]))
    assert {(e["track_id"], e["label"], e["reason"]) for e in got} == {("U", "TEAM_A", "NEAR_BALL_KIT_VOTE")}
    assert sorted(e["frame"] for e in got) == list(range(40, 46))       # per box and frame, SEEN frames only
    on = dict(doc, near_ball=got, team_config=dataclasses.asdict(ON))
    validate_teams(on, {"c1": tracks})
    assert [sg["label"] for t in on["tracks"] if t["track_id"] == "U" for sg in t["segments"]] == ["UNKNOWN"]
    _d, _t, off = _answers(two_kits([spec("U", 8, RED)]), tcfg=CFG.team)
    assert off == [] and CFG.team.near_ball_answers is False            # built OFF


def test_only_unknown_boxes_of_tracks_without_a_role_are_tried():
    doc, tracks = run(two_kits([spec("U", 8, RED)]))
    _unknown(doc, "U")
    box = next(r for r in tracks["frames"][40]["tracks"] if r["track_id"] == "U")["box"]
    path = _path(tracks, {40}, [(box[0] + box[2]) / 2, box[3]])
    assert [t["track_id"] for t in targets(tracks, path, doc["tracks"], "c1", ON)] == ["U"]   # R / B are decided
    roled = copy.deepcopy(doc)                 # a role answer on another stretch of the same track
    u = next(t for t in roled["tracks"] if t["track_id"] == "U")
    u["segments"].append(dict(u["segments"][0], frame=1000, frame_end=1010, label="REFEREE_OTHER", reasons=[]))
    assert targets(tracks, path, roled["tracks"], "c1", ON) == []
    assert targets(tracks, _path(tracks, set(), [0, 0]), doc["tracks"], "c1", ON) == []      # nothing unless SEEN


def test_the_box_is_followed_by_overlap_alone_and_two_overlapping_boxes_end_the_chain():
    det = {f: [[0, 0, 10, 20, 0.9, 0, 0]] for f in range(10)}
    det[6].append([1, 0, 11, 20, 0.9, 0, 0])                 # frame 6: two boxes overlap ours enough
    ch = chain([0, 0, 10, 20], 3, det, ["player"], 25.0, CFG.appearance, ON)
    assert sorted(ch) == list(range(0, 6))
    assert not any(over for _k, _b, over in ch.values())


def test_a_vote_for_the_other_team_cuts_the_window():
    a, b = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    reads = {10: a, 11: b, **{f: a for f in range(12, 20)}}
    x, info = decide(10, reads, (a, b), ON)
    assert x is None and info["why"] == "TOO_FEW_VOTES"      # without the cut, 9 frames would vote TEAM_A
    x, info = decide(15, {f: a for f in range(10, 20)}, (a, b), ON)
    assert x == "TEAM_A" and info["votes"] == 10


def test_a_median_outside_the_kit_is_not_answered():
    a, b = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    far = np.array([0.6, 0.0, 0.8])                            # votes TEAM_A, but 0.63 from its centre (> 0.45)
    x, info = decide(5, {f: far for f in range(10)}, (a, b), ON)
    assert x is None and info["why"] == "MEDIAN_OUTSIDE_KIT"


def test_the_validator_refuses_an_answer_that_replaces_a_segment_a_role_or_a_box_that_is_not_the_tracks():
    doc, tracks, got = _answers(two_kits([spec("U", 8, RED)]))
    good = dict(doc, near_ball=got, team_config=dataclasses.asdict(ON))
    validate_teams(good, {"c1": tracks})
    for change, msg in ((lambda d: d["near_ball"][0].update(track_id="R0"), "replaces a segment answer"),
                        (lambda d: d["near_ball"][0].update(label="GK_A"), "TEAM_A / TEAM_B"),
                        (lambda d: d["team_config"].update(near_ball_answers=False), "rule on"),
                        (lambda d: d["near_ball"].append(dict(d["near_ball"][0])), "answered twice"),
                        (lambda d: d["near_ball"][0].update(box=[0, 0, 1, 1]), "observed box")):
        bad = copy.deepcopy(good)
        change(bad)
        with pytest.raises(ArtifactError, match=msg):
            validate_teams(bad, {"c1": tracks})
    roled = copy.deepcopy(good)
    next(t for t in roled["tracks"] if t["track_id"] == "U")["segments"][0]["label"] = "REFEREE_OTHER"
    next(t for t in roled["tracks"] if t["track_id"] == "U")["segments"][0]["reasons"] = []
    with pytest.raises(ArtifactError, match="role|bad"):
        validate_teams(roled)


def test_keeper_sides_drops_every_near_ball_answer_on_a_slots_track_and_writes_1_16_0():
    doc, tracks, got = _answers(two_kits([spec("U", 8, RED)]))
    doc = dict(doc, near_ball=got, team_config=dataclasses.asdict(ON))
    tracks["video"]["width"] = 1600
    keepers = {"status": "ESTABLISHED", "slots": [
        {"slot": "S1", "timeline": [{"state": "HELD", "piece": "c1", "track_id": "U", "frame": 0, "frame_end": 9}]},
        {"slot": "S2", "timeline": []}]}
    tcfg = dataclasses.replace(ON, keeper_from_slots=True)
    block = keeper_sides(keepers, doc, [("c1", tracks)], tcfg, "k")
    out, changes = apply_keeper_sides(doc, keepers, block, tcfg, TEAMS_SLOTS_VERSIONS["1.15.0"])
    validate_teams(out)
    assert out["schema_version"] == "1.16.0" and out["near_ball"] == []
    assert sum(1 for c in changes if c.get("near_ball")) == len(got) > 0


def test_near_ball_answers_are_not_keeper_side_context():
    doc, tracks, got = _answers(two_kits([spec("U", 8, RED)]))
    tracks["video"]["width"] = 1600
    keepers = {"status": "ESTABLISHED", "slots": [{"slot": "S1", "timeline": []}, {"slot": "S2", "timeline": []}]}
    tcfg = dataclasses.replace(ON, keeper_from_slots=True)
    a = keeper_sides(keepers, doc, [("c1", tracks)], tcfg, "k")
    b = keeper_sides(keepers, dict(doc, near_ball=got), [("c1", tracks)], tcfg, "k")
    assert a == b


def test_config_fails_closed():
    for bad in ({"near_ball_answers": 1}, {"near_ball_nearest_n": 0}, {"near_ball_window_s": 0.0},
                {"near_ball_link_min_iou": 0.4}):
        with pytest.raises(ConfigError):
            dataclasses.replace(ON, **bad).validate()
    assert (CFG.team.near_ball_nearest_n, CFG.team.near_ball_window_s, CFG.team.near_ball_link_min_iou) == (3, 1.0, 0.5)
    assert BLUE != RED
