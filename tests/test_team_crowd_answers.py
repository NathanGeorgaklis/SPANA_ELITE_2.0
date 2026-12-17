"""Team answers in crowds (`team.crowd_answers`, spana.teams 1.11.0, decision 2026-12-14,
records/team_crowd_answers_2026-12-14): synthetic clips, no footage.

Scene: reds R0-R3 (TEAM_A), blues B0-B3 (TEAM_B). Track U wears red, is CERTAIN on frames 0..39 (decided TEAM_A) and
IDENTITY_UNCERTAIN from frame 40 on with the rivals `rivals(f)`; on its uncertain rows it is observed (kit evidence)
until `seen_until`, then predicted (no evidence)."""
import copy
import dataclasses

import pytest

from spana.artifacts import TEAMS_SCHEMA, TEAMS_SLOTS_VERSIONS, ArtifactError, sha256_doc, validate_teams
from spana.config import ConfigError
from spana.teams.classifier import classify, crowd_stretches, label_at, segments_of_clip
from spana.teams.keeper_side import apply_keeper_sides, keeper_sides
from tests.test_teams import BLUE, CFG, RED, YELLOW, clip, spec

ON = dataclasses.replace(CFG.team, crowd_answers=True)
OFF = dataclasses.replace(CFG.team, crowd_answers=False)
UNSURE = 40


def kits(extra=()):
    return [spec(f"R{i}", i, RED) for i in range(4)] + [spec(f"B{i}", 4 + i, BLUE, start=1) for i in range(4)] + \
        [spec("U", 8, RED)] + list(extra)


def run(tcfg, rivals, seen_until=UNSURE, specs=None, edit=None):
    tracks, det, imgs = clip(specs or kits())
    tracks["video"]["width"] = 1600
    for fr in tracks["frames"]:
        for r in fr["tracks"]:
            if r["track_id"] == "U" and fr["frame"] >= UNSURE:
                r.update(identity="IDENTITY_UNCERTAIN", uncertain_episodes=1, identity_rivals=list(rivals(fr["frame"])))
                if fr["frame"] >= seen_until:
                    r.update(source="PREDICTED", detection_index=None)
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


def segs_of(doc, tid="U"):
    return next(t for t in doc["tracks"] if t["track_id"] == tid)["segments"]


def crowd(doc, tid="U"):
    return [s for s in segs_of(doc, tid) if s["crowd"]]


def test_agreement_every_candidate_one_team_and_nothing_else_changes():
    on, _ = run(ON, lambda f: ["R0"])
    off, _ = run(OFF, lambda f: ["R0"])
    assert label_at(off, "c1", "U", 70)[0] == "UNKNOWN"
    c = crowd(on)
    assert [(s["frame"], s["frame_end"], s["label"]) for s in c] == [(UNSURE, 99, "TEAM_A")]
    assert c[0]["crowd"] == {"rule": "AGREEMENT", "candidates": ["R0", "U"]} and c[0]["identity"] == "UNCERTAIN"
    assert label_at(on, "c1", "U", 70) == ("TEAM_A", None)
    assert on["model"] == off["model"]                                     # never in the model fit
    for s in segs_of(on):                                                  # decided answers unchanged; a crowd
        if s["crowd"]:                                                     # answer covers only UNKNOWN rows
            assert all(label_at(off, "c1", "U", f)[0] == "UNKNOWN" for f in range(s["frame"], s["frame_end"] + 1))
        else:
            assert s in segs_of(off)
    assert [t for t in on["tracks"] if t["track_id"] != "U"] == [t for t in off["tracks"] if t["track_id"] != "U"]
    assert on["schema_version"] == "1.15.0"


def test_choice_candidates_on_both_teams_the_stretchs_own_votes_choose():
    on, _ = run(ON, lambda f: ["B0"], seen_until=70)
    c = crowd(on)
    assert c and c[0]["crowd"]["rule"] == "CHOICE" and {s["label"] for s in c} == {"TEAM_A"}
    assert c[0]["frame"] > UNSURE and c[-1]["frame_end"] == 99                 # the rows outside the voting run
    # the same stretch with no kit frame at all: mixed candidates cannot be decided
    none, _ = run(ON, lambda f: ["B0"])
    assert not crowd(none) and label_at(none, "c1", "U", 70)[0] == "UNKNOWN"


def test_no_answer_with_an_undecided_or_role_candidate():
    y = spec("Y", 9, YELLOW)                                  # a colour outlier, no role hint: UNKNOWN
    doc, _ = run(ON, lambda f: ["R0", "Y"], specs=kits([y]))
    assert not crowd(doc)
    ref = spec("Z", 9, YELLOW, cls=2)                         # a referee
    doc, _ = run(ON, lambda f: ["R0", "Z"], specs=kits([ref]))
    assert segs_of(doc, "Z")[0]["label"] == "REFEREE_OTHER" and not crowd(doc)


def test_never_confirmed_fragments_are_not_candidates():
    frag = spec("F", 9, BLUE, start=60)

    def unconfirmed(tracks):
        for fr in tracks["frames"]:
            for r in fr["tracks"]:
                if r["track_id"] == "F":
                    r["confirmed"] = False
    doc, _ = run(ON, lambda f: ["R0", "F"] if f >= 60 else ["R0"], specs=kits([frag]), edit=unconfirmed)
    assert not segs_of(doc, "F") if any(t["track_id"] == "F" for t in doc["tracks"]) else True
    assert crowd(doc) and crowd(doc)[-1]["frame_end"] == 99


def test_agreement_blocked_by_a_vote_for_the_other_team_and_ended_by_a_new_rival():
    blue_u = kits()[:-1] + [spec("U", 8, lambda f: BLUE if UNSURE <= f < 46 else RED)]
    doc, _ = run(ON, lambda f: ["R0"], seen_until=46, specs=blue_u)
    assert not crowd(doc)                                     # a kit frame of the stretch votes TEAM_B
    doc, _ = run(ON, lambda f: ["R0"] if f < 70 else ["R0", "B0"])
    assert [(s["frame"], s["frame_end"]) for s in crowd(doc)] == [(UNSURE, 69)]
    assert label_at(doc, "c1", "U", 80)[0] == "UNKNOWN"


def test_no_answer_on_a_stretch_with_a_colour_outlier():
    odd = kits()[:-1] + [spec("U", 8, lambda f: YELLOW if f >= UNSURE else RED)]
    doc, _ = run(ON, lambda f: ["R0"], seen_until=70, specs=odd)
    assert any("COLOUR_OUTLIER" in s["reasons"] for s in segs_of(doc)) and not crowd(doc)
    # half yellow, half red: every frame votes red, but the short run's median is beyond outlier_distance of both kits
    # (its reason is TOO_FEW_CLEAN_FRAMES): still a colour outlier, so nothing in the stretch is answered
    mix = kits()[:-1] + [spec("U", 8, lambda f: [(0.5, YELLOW), (0.5, RED)] if f >= UNSURE else RED)]
    doc, _ = run(ON, lambda f: ["R0"], seen_until=60, specs=mix)
    run_ = next(s for s in segs_of(doc) if s["frame"] == UNSURE)
    assert run_["reasons"] == ["TOO_FEW_CLEAN_FRAMES"] and min(run_["dist"].values()) > CFG.team.outlier_distance
    assert not crowd(doc)


def _slots(doc, tracks, held_tid):
    keepers = {"status": "ESTABLISHED", "slots": [
        {"slot": "S1", "timeline": [{"state": "HELD", "piece": "c1", "track_id": held_tid, "frame": 0, "frame_end": 99}]},
        {"slot": "S2", "timeline": []}]}
    tcfg = dataclasses.replace(ON, keeper_from_slots=True)
    block = keeper_sides(keepers, doc, [("c1", tracks)], tcfg, "k")
    return block, apply_keeper_sides(doc, keepers, block, tcfg, TEAMS_SLOTS_VERSIONS["1.15.0"])


def test_keeper_sides_withdraws_a_crowd_answer_next_to_a_slot_and_writes_1_12_0():
    doc, tracks = run(ON, lambda f: ["R0"])
    _b, (out, changes) = _slots(doc, tracks, "R0")            # a candidate is a keeper slot's track
    validate_teams(out)
    assert out["schema_version"] == "1.16.0" and not crowd(out) and label_at(out, "c1", "U", 70)[0] == "UNKNOWN"
    assert ("U", UNSURE, "TEAM_A", "UNKNOWN") in {(c["track_id"], c["frame"], c["before"], c["after"]) for c in changes}


def test_crowd_answers_are_not_keeper_side_context():
    doc, tracks = run(ON, lambda f: ["R0"])
    bare = copy.deepcopy(doc)
    for t in bare["tracks"]:
        t["segments"] = [s for s in t["segments"] if not s["crowd"]]
    a, _ = _slots(doc, tracks, "B3")
    b, _ = _slots(bare, tracks, "B3")
    assert a == b


def test_validation_and_config_fail_closed():
    doc, tracks = run(ON, lambda f: ["R0"])
    for change in (lambda s: s.update(label="TEAM_B"),                           # candidates are TEAM_A
                   lambda s: s.update(label="REFEREE_OTHER"),                    # a role
                   lambda s: s["crowd"].update(rule="CARRY"),                    # unknown rule
                   lambda s: s["crowd"].update(candidates=[]),
                   lambda s: s.update(identity="CERTAIN"),                       # only on an uncertain stretch
                   lambda s: s.update(short_evidence=True)):
        bad = copy.deepcopy(doc)
        change(crowd(bad)[0])
        with pytest.raises(ArtifactError):
            validate_teams(bad)
    bad = copy.deepcopy(doc)
    crowd(bad)[0]["crowd"]["candidates"] = ["B0", "U"]                          # AGREEMENT with a blue candidate
    with pytest.raises(ArtifactError):
        validate_teams(bad)
    bad = copy.deepcopy(doc)
    bad["team_config"]["crowd_answers"] = False
    with pytest.raises(ArtifactError):
        validate_teams(bad)
    # without uncertain segments the stretch's kit frames are not read: no crowd answer (the vote guard would be blind)
    blind, _ = run(dataclasses.replace(ON, uncertain_segments=False), lambda f: ["R0"])
    assert not crowd(blind)
    bad = copy.deepcopy(doc)
    bad["team_config"]["uncertain_segments"] = False
    with pytest.raises(ArtifactError):
        validate_teams(bad)
    with pytest.raises(ValueError):                                              # the rule needs the stretches
        classify([], ON, 4)
    with pytest.raises(ConfigError):
        dataclasses.replace(CFG.team, crowd_answers=1).validate()
