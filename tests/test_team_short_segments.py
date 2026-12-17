"""Short segments with unanimous kit votes (`team.short_segments`, spana.teams 1.7.0, decision 2026-12-14,
records/team_unknown_coverage_v2_2026-12-14): synthetic clips, no footage."""
import copy
import dataclasses

import pytest

from spana.artifacts import TEAMS_SLOTS_VERSIONS, ArtifactError, validate_teams
from spana.config import ConfigError
from spana.teams.keeper_side import apply_keeper_sides, keeper_sides
from tests.test_teams import BLUE, CFG, N, RED, YELLOW, _at, _sides, labels, run, spec
from tests import test_keeper_side as KS

ON = dataclasses.replace(CFG.team, short_segments=True)
OFF = dataclasses.replace(CFG.team, short_segments=False)


def _seg(doc, tid):
    return next(t for t in doc["tracks"] if t["track_id"] == tid)["segments"]


def _strip(doc, drop=()):
    return {t["track_id"]: [{k: v for k, v in g.items() if k != "short_evidence"} for g in t["segments"]]
            for t in doc["tracks"] if t["track_id"] not in drop}


def _two_kits(extra):
    return [spec(f"R{i}", i, RED) for i in range(4)] + [spec(f"B{i}", 4 + i, BLUE, start=1) for i in range(4)] + extra


def test_short_unanimous_segment_gets_its_team_and_nothing_else_changes():
    short = spec("S", 8, BLUE, start=N - 10)          # 10 frames = 0.36 s: under min_segment_frames / min_segment_s
    on, _ = run(_two_kits([short]), ON)
    off, _ = run(_two_kits([short]), OFF)
    assert labels(off)["S"] == ["UNKNOWN"] and _seg(off, "S")[0]["reasons"] == ["TOO_FEW_CLEAN_FRAMES"]
    s = _seg(on, "S")[0]
    assert s["label"] == "TEAM_B" and s["reasons"] == [] and s["short_evidence"] is True
    assert s["votes"]["TEAM_B"] == s["evidence_frames"] >= CFG.team.min_votes
    assert on["model"] == off["model"]                               # never in the model fit
    assert _strip(on, drop=("S",)) == _strip(off, drop=("S",))       # every other answer is unchanged
    assert on["schema_version"] == "1.15.0"


def test_too_few_votes_mixed_votes_and_outliers_stay_unknown():
    few = spec("F", 8, BLUE, start=N - CFG.team.min_votes + 1)        # one frame short of min_votes
    mixed = spec("M", 9, lambda f: RED if f % 2 else BLUE, start=N - 10)   # votes for both teams
    odd = spec("Y", 10, YELLOW, start=N - 10)                         # a colour outlier of both kits
    doc, _ = run(_two_kits([few, mixed, odd]), ON)
    for tid in ("F", "M", "Y"):
        g = _seg(doc, tid)[0]
        assert g["label"] == "UNKNOWN" and g["reasons"] == ["TOO_FEW_CLEAN_FRAMES"] and g["short_evidence"] is False, tid


def test_margin_prior_is_applied():
    short = spec("S", 8, [(0.7, BLUE), (0.3, RED)], start=N - 10)   # mostly blue, some red: margin ~0.47
    near = run(_two_kits([short]), dataclasses.replace(ON, short_min_margin=0.01))[0]
    far = run(_two_kits([short]), dataclasses.replace(ON, short_min_margin=0.6))[0]
    assert labels(near)["S"] == ["TEAM_B"] and labels(far)["S"] == ["UNKNOWN"]


def test_short_answers_are_not_positional_context_for_the_goalkeeper():
    # reds standing right beside blue's keeper on short segments would make red "nearer" if they were counted
    near = [_at(f"Q{i}", 1200 + 70 * i, RED) for i in range(4)]
    for s in near:
        s["start"] = N - 10
    on, _ = run(_sides(1110) + near, ON)
    off, _ = run(_sides(1110) + near, OFF)
    assert {labels(on)[f"Q{i}"][0] for i in range(4)} == {"TEAM_A"}
    assert _seg(on, "G") == _seg(off, "G") and labels(on)["G"] == ["GK_B"]


def _v17(seg, short=False, label=None, n=5):
    out = {**seg, "short_evidence": short}
    if short:
        out.update(label=label, reasons=[], evidence_frames=n, votes={"TEAM_A": 0, "TEAM_B": 0, "abstain": 0})
        out["votes"][label] = n
    return out


def _half17(short_b):
    keepers, teams, tdoc = KS._half(KS.XS, KS.LAB, KS.SLOTS)
    teams["schema_version"] = "1.7.0"
    teams["team_config"] = {**teams["team_config"], "short_segments": True}
    for t in teams["tracks"]:
        lab = t["segments"][0]["label"]
        t["segments"] = [_v17(t["segments"][0], short_b and lab == "TEAM_B", lab)]
    validate_teams(teams)
    return keepers, teams, tdoc


def test_keeper_side_ignores_short_answers_and_writes_1_8_0():
    tcfg = dataclasses.replace(KS.T, short_segments=True)
    keepers, teams, tdoc = _half17(short_b=False)
    block = keeper_sides(keepers, teams, [("c", tdoc)], tcfg, "k")
    assert block["status"] == "DECIDED"
    doc, _ = apply_keeper_sides(teams, keepers, block, tcfg, TEAMS_SLOTS_VERSIONS["1.7.0"])
    validate_teams(doc)
    assert doc["schema_version"] == "1.8.0"
    # the same half with every blue answer from short evidence: the team order has no blue players to read
    keepers, teams, tdoc = _half17(short_b=True)
    block = keeper_sides(keepers, teams, [("c", tdoc)], tcfg, "k")
    assert block["order"]["frames"] == 0 and block["status"] == "UNKNOWN"


def test_slot_segment_is_not_a_short_answer():
    tcfg = dataclasses.replace(KS.T, short_segments=True)
    keepers, teams, tdoc = _half17(short_b=False)
    k1 = next(t for t in teams["tracks"] if t["track_id"] == "K1")
    k1["segments"] = [_v17({**k1["segments"][0]}, True, "TEAM_A")]
    validate_teams(teams)
    block = keeper_sides(keepers, teams, [("c", tdoc)], tcfg, "k")
    doc, _ = apply_keeper_sides(teams, keepers, block, tcfg, TEAMS_SLOTS_VERSIONS["1.7.0"])
    validate_teams(doc)
    g = next(t for t in doc["tracks"] if t["track_id"] == "K1")["segments"][0]
    assert g["role_slot"] == "S1" and g["short_evidence"] is False


def test_validation_and_config_fail_closed():
    doc, _ = run(_two_kits([spec("S", 8, BLUE, start=N - 10)]), ON)
    validate_teams(doc)
    for change in (lambda g: g["votes"].update(TEAM_A=1, TEAM_B=g["votes"]["TEAM_B"] - 1),   # a vote for the other
                   lambda g: g.update(label="REFEREE_OTHER"),                                 # a role
                   lambda g: g.update(short_evidence=1)):                                     # not a bool
        bad = copy.deepcopy(doc)
        change(_seg(bad, "S")[0])
        with pytest.raises(ArtifactError):
            validate_teams(bad)
    bad = copy.deepcopy(doc)
    bad["team_config"]["short_segments"] = False                     # the rule must be on for such an answer
    with pytest.raises(ArtifactError):
        validate_teams(bad)
    for bad_cfg in ({"short_min_margin": 0.0}, {"short_min_margin": 1.5}, {"short_segments": 1}):
        with pytest.raises(ConfigError):
            dataclasses.replace(CFG.team, **bad_cfg).validate()
