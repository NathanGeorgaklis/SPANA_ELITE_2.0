"""Unconfirmed-start fill (`team.start_fill`, spana.teams 1.9.0, decision 2026-12-14,
records/team_unconfirmed_start_fill_2026-12-14): synthetic clips, no footage."""
import copy
import dataclasses

import pytest

from spana.artifacts import TEAMS_SCHEMA, TEAMS_SLOTS_VERSIONS, ArtifactError, sha256_doc, validate_teams
from spana.config import ConfigError
from spana.teams.classifier import classify, crowd_stretches, label_at, segments_of_clip
from spana.teams.keeper_side import apply_keeper_sides, keeper_sides
from tests.test_teams import BLUE, CFG, N, RED, YELLOW, clip, spec
from tests import test_keeper_side as KS

ON = dataclasses.replace(CFG.team, start_fill=True)
OFF = dataclasses.replace(CFG.team, start_fill=False)
CONFIRM = 30          # the late track U is unconfirmed on its first rows, frames 20..29


def _kits(extra):
    return [spec(f"R{i}", i, RED) for i in range(4)] + [spec(f"B{i}", 4 + i, BLUE, start=1) for i in range(4)] + extra


def run(specs, tcfg, edit=None):
    """Like tests.test_teams.run, with U's rows before CONFIRM unconfirmed, then `edit(tracks)`."""
    tracks, det, imgs = clip(specs)
    for fr in tracks["frames"]:
        for r in fr["tracks"]:
            if r["track_id"] == "U" and fr["frame"] < CONFIRM:
                r["confirmed"] = False
    if edit:
        edit(tracks)
    segs = segments_of_clip("c1", tracks, det, imgs, CFG.appearance, tcfg)
    model, rows = classify(segs, tcfg, CFG.output.score_decimals, crowd_stretches("c1", tracks), CFG.appearance.hue_bins)
    doc = {"schema": TEAMS_SCHEMA[0], "schema_version": TEAMS_SCHEMA[1], "near_ball": None, "provenance": {}, "match_id": "M",
           "inputs": [{"clip": "c1", "video_sha256": tracks["video"]["sha256"], "tracks_sha256": sha256_doc(tracks),
                       "detections_sha256": tracks["detections_sha256"]}],
           "team_config": dataclasses.asdict(tcfg), "appearance_config": dataclasses.asdict(CFG.appearance),
           "feature": "torso_colour_hs_hist_v1", "model": model, "tracks": rows}
    validate_teams(doc, {"c1": tracks})
    return doc, tracks


def _segs(doc, tid):
    return next(t for t in doc["tracks"] if t["track_id"] == tid)["segments"]


def _row(tracks, f, tid="U"):
    return next(r for r in tracks["frames"][f]["tracks"] if r["track_id"] == tid)


def test_clean_unconfirmed_start_takes_the_first_segments_team_and_nothing_else_changes():
    u = spec("U", 8, BLUE, start=20)
    on, _ = run(_kits([u]), ON)
    off, _ = run(_kits([u]), OFF)
    assert label_at(off, "c1", "U", 25) == ("UNKNOWN", "OUTSIDE_SEGMENT")
    fill, first = _segs(on, "U")[:2]
    assert (fill["frame"], fill["frame_end"], fill["label"], fill["start_fill"]) == (20, CONFIRM - 1, "TEAM_B", True)
    assert fill["evidence_frames"] == 0 and fill["reasons"] == [] and first["frame"] == CONFIRM
    assert label_at(on, "c1", "U", 25) == ("TEAM_B", None)
    assert _segs(on, "U")[1:] == _segs(off, "U")                    # the answer it copies is unchanged
    assert on["model"] == off["model"]                               # never in the model fit
    assert [t for t in on["tracks"] if t["track_id"] != "U"] == [t for t in off["tracks"] if t["track_id"] != "U"]
    assert on["schema_version"] == "1.15.0"


@pytest.mark.parametrize("what", ["uncertain", "rival", "cut", "missing"])
def test_no_fill_across_any_uncertainty_trigger(what):
    def edit(tracks):
        r = _row(tracks, 24)
        if what == "uncertain":
            r["identity"], r["uncertain_episodes"] = "IDENTITY_UNCERTAIN", 1
        elif what == "rival":
            r["identity_rivals"] = ["R0"]
        elif what == "cut":
            tracks["frames"][24]["camera"]["status"] = "CUT"
        else:                                                        # a frame without the track
            tracks["frames"][24]["tracks"].remove(r)
    doc, _ = run(_kits([spec("U", 8, BLUE, start=20)]), ON, edit)
    assert not any(s["start_fill"] for s in _segs(doc, "U"))
    assert label_at(doc, "c1", "U", 25)[0] == "UNKNOWN"


def test_no_fill_from_an_outlier_a_short_answer_or_an_uncertain_first_segment():
    odd = spec("U", 8, YELLOW, start=20)                             # first segment UNKNOWN (colour outlier)
    doc, _ = run(_kits([odd]), ON)
    assert [s["start_fill"] for s in _segs(doc, "U")] == [False]

    def late(tracks):                                                # confirmed only for the last 10 frames
        for fr in tracks["frames"]:
            for r in fr["tracks"]:
                if r["track_id"] == "U":
                    r["confirmed"] = fr["frame"] >= N - 10
    doc, _ = run(_kits([spec("U", 8, BLUE, start=20)]), ON, late)
    first = _segs(doc, "U")[0]
    assert first["short_evidence"] is True and not first["start_fill"]    # never from a short-evidence answer

    def unsure(tracks):                                              # the first confirmed rows are uncertain
        for fr in tracks["frames"]:
            r = next((x for x in fr["tracks"] if x["track_id"] == "U"), None)
            if r is not None and CONFIRM <= fr["frame"] < CONFIRM + 40:
                r.update(identity="IDENTITY_UNCERTAIN", uncertain_episodes=1, identity_rivals=["B0"])
    doc, _ = run(_kits([spec("U", 8, BLUE, start=20)]), ON, unsure)
    assert not any(s["start_fill"] for s in _segs(doc, "U")) and label_at(doc, "c1", "U", 25)[0] == "UNKNOWN"


def test_never_forward_and_only_the_start():
    def gap(tracks):                                                 # an uncertain stretch later in the track
        for fr in tracks["frames"]:
            r = next((x for x in fr["tracks"] if x["track_id"] == "U"), None)
            if r is not None and 60 <= fr["frame"] < 70:
                r.update(identity="IDENTITY_UNCERTAIN", uncertain_episodes=1, identity_rivals=["B0"])
    on, _ = run(_kits([spec("U", 8, BLUE, start=20)]), ON, gap)
    off, _ = run(_kits([spec("U", 8, BLUE, start=20)]), OFF, gap)
    assert [s["start_fill"] for s in _segs(on, "U")].count(True) == 1 and _segs(on, "U")[0]["start_fill"]
    assert _segs(on, "U")[1:] == _segs(off, "U")


def _half19(fill_b):
    """A 1.9.0 half: every track's segment split into a 10-frame start fill (blue tracks only when fill_b, plus K1)
    and the rest."""
    keepers, teams, tdoc = KS._half(KS.XS, KS.LAB, KS.SLOTS)
    teams["schema_version"] = "1.9.0"
    teams["team_config"] = {**teams["team_config"], "start_fill": True}
    for t in teams["tracks"]:
        g = {**t["segments"][0], "short_evidence": False, "start_fill": False}
        lab = g["label"]
        if lab in ("TEAM_A", "TEAM_B") and (lab == "TEAM_B" and fill_b):
            rest = {**g, "frame": 10, "evidence_frames": 20, "votes": {"TEAM_A": 0, "TEAM_B": 0, "abstain": 0}}
            rest["votes"][lab] = 20
            t["segments"] = [{**g, "frame_end": 9, "start_fill": True}, rest]
        else:
            t["segments"] = [g]
    validate_teams(teams)
    return keepers, teams, tdoc


def test_fills_are_not_context_for_the_keeper_side_vote():
    tcfg = dataclasses.replace(KS.T, start_fill=True)
    with_fill = keeper_sides(*_half19(True)[:2], [("c", _half19(True)[2])], tcfg, "k")
    without = keeper_sides(*_half19(False)[:2], [("c", _half19(False)[2])], tcfg, "k")
    # blue's fills cover frames 0..9: not counted, so those frames have no blue players and do not vote
    assert with_fill["order"]["frames"] == without["order"]["frames"] - 10


def test_keeper_sides_drops_the_fill_of_a_slot_track_and_writes_1_10_0():
    tcfg = dataclasses.replace(KS.T, start_fill=True)
    keepers, teams, tdoc = _half19(False)
    k1 = next(t for t in teams["tracks"] if t["track_id"] == "K1")
    g = {**k1["segments"][0], "label": "TEAM_A", "reasons": [], "evidence_frames": 20,
         "votes": {"TEAM_A": 20, "TEAM_B": 0, "abstain": 0}}
    k1["segments"] = [{**g, "frame_end": 9, "start_fill": True, "evidence_frames": 0,
                       "votes": {"TEAM_A": 0, "TEAM_B": 0, "abstain": 0}}, {**g, "frame": 10}]
    validate_teams(teams)
    block = keeper_sides(keepers, teams, [("c", tdoc)], tcfg, "k")
    doc, changes = apply_keeper_sides(teams, keepers, block, tcfg, TEAMS_SLOTS_VERSIONS["1.9.0"])
    validate_teams(doc)
    assert doc["schema_version"] == "1.10.0"
    segs = next(t for t in doc["tracks"] if t["track_id"] == "K1")["segments"]
    assert [s["start_fill"] for s in segs] == [False] and segs[0]["role_slot"] == "S1"
    assert ("K1", 0, "TEAM_A", "UNKNOWN") in {(c["track_id"], c["frame"], c["before"], c["after"]) for c in changes}


def test_validation_and_config_fail_closed():
    doc, tracks = run(_kits([spec("U", 8, BLUE, start=20)]), ON)
    validate_teams(doc, {"c1": tracks})
    for change in (lambda s: s[0].update(evidence_frames=1, votes={"TEAM_A": 0, "TEAM_B": 1, "abstain": 0}),
                   lambda s: s[0].update(label="TEAM_A"),                       # not the next segment's team
                   lambda s: s[0].update(label="REFEREE_OTHER"),                # a role
                   lambda s: s[0].update(start_fill=1),                         # not a bool
                   lambda s: s[1].update(start_fill=True),                      # not the first segment
                   lambda s: s.insert(1, {**s[1], "frame": s[0]["frame_end"] + 1, "frame_end": s[0]["frame_end"] + 1,
                                          "label": "UNKNOWN", "reasons": ["TOO_FEW_CLEAN_FRAMES"]})):
        bad = copy.deepcopy(doc)
        change(_segs(bad, "U"))
        with pytest.raises(ArtifactError):
            validate_teams(bad)
    bad = copy.deepcopy(doc)
    bad["team_config"]["start_fill"] = False                         # the rule must be on for a fill
    with pytest.raises(ArtifactError):
        validate_teams(bad)
    # against the tracks: a fill over a row that is uncertain, or not starting on the track's first row
    t2 = copy.deepcopy(tracks)
    _row(t2, 24).update(identity="IDENTITY_UNCERTAIN", uncertain_episodes=1, identity_rivals=["R0"])
    bad = copy.deepcopy(doc)
    bad["inputs"][0]["tracks_sha256"] = sha256_doc(t2)
    with pytest.raises(ArtifactError):
        validate_teams(bad, {"c1": t2})
    bad = copy.deepcopy(doc)
    _segs(bad, "U")[0]["frame"] = 22
    with pytest.raises(ArtifactError):
        validate_teams(bad, {"c1": tracks})
    with pytest.raises(ConfigError):
        dataclasses.replace(CFG.team, start_fill=1).validate()
