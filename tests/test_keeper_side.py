"""Keeper side from slot (spana.teams 1.6.0, decision 2026-12-13): synthetic halves, no footage."""
import copy
import dataclasses

import pytest

from spana.artifacts import TEAMS_SLOTS_VERSION, ArtifactError, validate_teams
from spana.config import load_config
from spana.teams.keeper_side import apply_keeper_sides, keeper_sides

CFG = load_config("config/default.yaml")
T = dataclasses.replace(CFG.team, keeper_from_slots=True, keeper_side_min_frames=5)
N = 60                       # frames 0..59 at 10 fps, sampled every frame
W = 1000


def _seg(label, reasons=(), rp=None):
    return {"frame": 0, "frame_end": N - 1, "label": label, "reasons": list(reasons), "evidence_frames": 0,
            "votes": {"TEAM_A": 0, "TEAM_B": 0, "abstain": 0}, "dist": {"TEAM_A": None, "TEAM_B": None},
            "role_hint_share": {}, "role_position": rp, "role_kit": None, "identity": "CERTAIN",
            "partial_evidence_frames": 0}


def _half(xs, labels, slot_of, status="ESTABLISHED"):
    """xs: track -> picture x (constant); labels: track -> teams segment; slot_of: track -> slot."""
    frames = [{"frame": f, "tracks": [{"track_id": t, "source": "OBSERVED", "box": [x - 10, 100, x + 10, 200]}
                                      for t, x in xs.items()]} for f in range(N)]
    tdoc = {"video": {"width": W, "fps": 10.0}, "frames": frames}
    teams = {"schema": "spana.teams", "schema_version": "1.5.0", "provenance": {}, "match_id": "M",
             "inputs": [{"clip": "c", "video_sha256": "v", "tracks_sha256": "t", "detections_sha256": "d"}],
             "team_config": dataclasses.asdict(CFG.team), "appearance_config": dataclasses.asdict(CFG.appearance),
             "feature": "torso_colour_hs_hist_v1",
             "model": {"status": "FITTED", "reason": None,
                       "clusters": [{"label": "TEAM_A"}, {"label": "TEAM_B"}], "separation": 0.9,
                       "trimmed_segments": 0, "outlier_segments": 0},
             "tracks": [{"clip": "c", "track_id": t, "segments": [copy.deepcopy(s)], "flags": []}
                        for t, s in labels.items()]}
    validate_teams(teams)
    keepers = {"status": status, "slots": [
        {"slot": s, "timeline": [{"state": "HELD", "piece": "c", "track_id": t, "frame": 0, "frame_end": N - 1}
                                 for t, x in slot_of.items() if x == s]} for s in ("S1", "S2")]}
    return keepers, teams, tdoc


def _run(keepers, teams, tdoc):
    block = keeper_sides(keepers, teams, [("c", tdoc)], T, "k")
    doc, changes = apply_keeper_sides(teams, keepers, block, T, TEAMS_SLOTS_VERSION)
    validate_teams(doc)
    return block, doc, changes


RP = {"frames": 10, "GK_A": 9, "GK_B": 1, "none": 0}
XS = {"K1": 50, "K2": 950, "X": 500, **{f"A{i}": 150 + 60 * i for i in range(4)}, **{f"B{i}": 600 + 60 * i for i in range(4)}}
LAB = {"K1": _seg("UNKNOWN", ["COLOUR_OUTLIER_NO_ROLE"]), "K2": _seg("GK_A", rp=RP), "X": _seg("GK_A", rp=RP),
       **{f"A{i}": _seg("TEAM_A") for i in range(4)}, **{f"B{i}": _seg("TEAM_B") for i in range(4)}}
SLOTS = {"K1": "S1", "K2": "S2"}


def _label(doc, t):
    return next(x for x in doc["tracks"] if x["track_id"] == t)["segments"][0]


def test_each_slot_gets_the_team_that_stands_toward_its_end():
    """Team A stands toward the low end: the slot there is GK_A, the other GK_B, whatever the per-track vote said;
    a keeper answer on a track outside the slots is withdrawn; every change is reported."""
    block, doc, changes = _run(*_half(XS, LAB, SLOTS))
    assert block["status"] == "DECIDED" and block["order"]["low_team"] == "TEAM_A"
    assert {r["slot"]: (r["end"], r["label"]) for r in block["slots"]} == {"S1": ("LOW", "GK_A"), "S2": ("HIGH", "GK_B")}
    assert _label(doc, "K1")["label"] == "GK_A" and _label(doc, "K2")["label"] == "GK_B"
    assert _label(doc, "X")["label"] == "UNKNOWN" and _label(doc, "X")["reasons"] == ["KEEPER_NOT_IN_SLOT"]
    assert sorted((c["track_id"], c["before"], c["after"]) for c in changes) == [
        ("K1", "UNKNOWN", "GK_A"), ("K2", "GK_A", "GK_B"), ("X", "GK_A", "UNKNOWN")]
    assert _label(doc, "A0")["label"] == "TEAM_A"


def test_teams_not_ordered_gives_neither_slot_a_side():
    """The two teams stand mixed: the defending team of an end is not clear, so no slot gets a team."""
    xs = dict(XS, **{f"A{i}": 200 + 150 * i for i in range(4)}, **{f"B{i}": 210 + 150 * i for i in range(4)})
    block, doc, _ = _run(*_half(xs, LAB, SLOTS))
    assert (block["status"], block["reason"]) == ("UNKNOWN", "TEAM_ORDER_UNSURE")
    for k in ("K1", "K2"):
        assert _label(doc, k)["label"] == "UNKNOWN" and _label(doc, k)["reasons"] == ["KEEPER_SIDE_UNKNOWN"]
    assert _label(doc, "X")["label"] == "UNKNOWN"


def test_both_slots_at_one_end_or_no_slots_fail_closed():
    block, _, _ = _run(*_half(dict(XS, K2=60), LAB, SLOTS))
    assert block["reason"] == "SLOTS_SAME_END" and all(r["label"] is None for r in block["slots"])
    block, _, _ = _run(*_half(dict(XS, K2=500), LAB, SLOTS))
    assert block["reason"] == "SLOT_END_UNSURE"
    block, doc, _ = _run(*_half(XS, LAB, SLOTS, status="UNKNOWN"))
    assert block["reason"] == "NO_SLOTS" and _label(doc, "K2")["label"] == "UNKNOWN"


def test_validator_refuses_one_sided_or_slotless_keeper_answers():
    _, doc, _ = _run(*_half(XS, LAB, SLOTS))
    bad = copy.deepcopy(doc)
    bad["keeper_slots"]["slots"][1]["label"] = "GK_A"
    with pytest.raises(ArtifactError):
        validate_teams(bad)
    bad = copy.deepcopy(doc)
    _label(bad, "X").update(label="GK_A", reasons=[], role_position=RP)
    with pytest.raises(ArtifactError):
        validate_teams(bad)
    bad = copy.deepcopy(doc)
    _label(bad, "K1")["label"] = "GK_B"
    with pytest.raises(ArtifactError):
        validate_teams(bad)
