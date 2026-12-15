"""Each team's look learned from its own decided players (`team.kit_looks`, spana.teams 1.13.0, decision 2026-12-15,
records/team_kit_looks_2026-12-15): synthetic segments and clips, no footage. Every guard has a test that fails when
the guard is removed."""
import copy
import dataclasses

import numpy as np
import pytest

from spana.artifacts import TEAMS_SLOTS_VERSIONS, ArtifactError, validate_teams
from spana.config import ConfigError
from spana.teams.classifier import Segment, _kit_looks
from spana.teams.keeper_side import apply_keeper_sides, keeper_sides
from tests.test_teams import BLUE, CFG, N, RED, _at, _sides, labels, run, spec

ON = dataclasses.replace(CFG.team, kit_looks=True)
OFF = dataclasses.replace(CFG.team, kit_looks=False)
HB, SB = CFG.appearance.hue_bins, CFG.appearance.sat_bins
PINK = (150, 150, 255)          # BGR: red's hue, washed-out saturation (a kit in strong light)
LIGHT_BLUE = (255, 150, 150)    # blue's hue, washed out
r = lambda v: None if v is None else round(float(v), 6)   # noqa: E731


# ----------------------------------------------------------------------------- the rule on hand-made readings
def hist(*cells):
    """A unit square-root hue x saturation histogram with weight w at each (hue bin, saturation bin)."""
    h = np.zeros(HB * SB)
    for hb, sb, w in cells:
        h[hb * SB + sb] += w
    return np.sqrt(h / h.sum())


RED_U, BLUE_U = hist((0, 7, 1)), hist((10, 7, 1))
PINK_U, LBLUE_U = hist((0, 3, 1)), hist((10, 3, 1))


def seg(tid, frames, certain=True, role_rows=None, partial=()):
    ev = [(f, f / 25, u) for f, u in enumerate(frames)]
    return Segment("c", tid, 0, len(frames) - 1, evidence=ev, observed_rows=len(frames), role_rows=role_rows or {},
                   certain=certain, partial=[(100 + f, (100 + f) / 25, u) for f, u in enumerate(partial)])


def row(label, reason=None, votes=None, **keys):
    return {"label": label, "reasons": [] if reason is None else [reason], "short_evidence": False, "start_fill": False,
            "crowd": None, "kit_looks": None, "votes": votes or {"TEAM_A": 0, "TEAM_B": 0, "abstain": 0}, **keys}


def scene(extra=(), tcfg=ON, decided=None):
    """Two kits decided on 3 tracks each (red / blue, a few washed-out frames among them); `extra` (segment, row)."""
    pairs = decided if decided is not None else (
        [(seg(f"R{i}", [RED_U] * 8 + [PINK_U] * 2), row("TEAM_A")) for i in range(3)] +
        [(seg(f"B{i}", [BLUE_U] * 8 + [LBLUE_U] * 2), row("TEAM_B")) for i in range(3)])
    pairs = pairs + list(extra)
    segs, rows = [s for s, _ in pairs], [x for _, x in pairs]
    summary = _kit_looks(segs, rows, (RED_U, BLUE_U), tcfg, r, HB)
    return rows, summary


def outlier(frames, **kw):
    return seg("X", frames, **kw), row("UNKNOWN", "COLOUR_OUTLIER_NO_ROLE")


def test_a_washed_out_kit_takes_its_team_from_the_decided_players_looks():
    rows, summary = scene([outlier([PINK_U] * 8)])
    x = rows[-1]
    assert x["label"] == "TEAM_A" and x["reasons"] == []
    assert x["kit_looks"]["reason_before"] == "COLOUR_OUTLIER_NO_ROLE" and x["kit_looks"]["votes"] == 8
    assert x["kit_looks"]["look_distance"] == 0.0 and x["kit_looks"]["other_team_distance"] == 1.0
    assert summary["space"] == "hue" and summary["TEAM_A"] and summary["TEAM_B"]
    assert all(rw["label"] in ("TEAM_A", "TEAM_B") and rw["kit_looks"] is None for rw in rows[:-1])   # decided: as before


def test_only_colour_outliers_are_answered():
    for reason in ("TOO_FEW_CLEAN_FRAMES", "LOW_VOTE_SHARE", "ROLE_HINT_CONFLICT", "ROLE_POSITION_UNSURE"):
        rows, _ = scene([(seg("X", [PINK_U] * 8), row("UNKNOWN", reason))])
        assert rows[-1]["label"] == "UNKNOWN" and rows[-1]["kit_looks"] is None, reason
    rows, _ = scene([(seg("X", [PINK_U] * 8), row("UNKNOWN", "COLOUR_OUTLIER"))])
    assert rows[-1]["label"] == "TEAM_A"


def test_a_not_a_player_look_nearby_blocks_the_answer():
    ref = (seg("Z", [PINK_U] * 8, role_rows={"referee": 8}), row("REFEREE_OTHER"))
    rows, summary = scene([ref, outlier([PINK_U] * 8)])
    assert rows[-1]["label"] == "UNKNOWN" and summary["not_a_player_looks"] == 1
    hinted = (seg("Z", [PINK_U] * 8, role_rows={"goalkeeper": 6}), row("UNKNOWN", "ROLE_POSITION_UNSURE"))
    rows, _ = scene([hinted, outlier([PINK_U] * 8)])          # a role hint on >= role_min_share of the rows is enough
    assert rows[-1]["label"] == "UNKNOWN"


def test_a_role_hinted_outlier_is_never_answered():
    x = (seg("X", [PINK_U] * 8, role_rows={"referee": 8}), row("UNKNOWN", "COLOUR_OUTLIER_NO_ROLE"))
    rows, _ = scene([x])
    assert rows[-1]["label"] == "UNKNOWN"


def test_the_other_teams_looks_must_be_clear_by_the_margin():
    mixed = [hist((0, 3, 0.7), (10, 3, 0.3))] * 8          # mostly red's hue, some blue's: A within 0.45, B ~0.67
    rows, _ = scene([outlier(mixed)])
    assert rows[-1]["label"] == "TEAM_A"
    rows, _ = scene([outlier(mixed)], dataclasses.replace(ON, short_min_margin=0.3))
    assert rows[-1]["label"] == "UNKNOWN"


def test_far_from_every_look_stays_unknown():
    rows, _ = scene([outlier([hist((5, 7, 1))] * 8)])         # a hue no decided player shows
    assert rows[-1]["label"] == "UNKNOWN"


def test_frame_votes_min_votes_share_and_none_for_the_other_team():
    rows, _ = scene([outlier([PINK_U] * (CFG.team.min_votes - 1))])
    assert rows[-1]["label"] == "UNKNOWN"                     # too few frames
    rows, _ = scene([outlier([PINK_U] * 9 + [LBLUE_U])])      # one frame votes the other team
    assert rows[-1]["label"] == "UNKNOWN"
    rows, _ = scene([outlier([PINK_U] * 7 + [hist((5, 7, 1))] * 3)])   # 7 of 10 vote A: share 0.7 < 0.8
    assert rows[-1]["label"] == "UNKNOWN"
    rows, _ = scene([outlier([PINK_U] * 4 + [hist((5, 7, 1))])])   # 4 of 5 vote A: share 0.8 but
    assert rows[-1]["label"] == "UNKNOWN"                                          # fewer than min_votes


def test_an_uncertain_run_with_a_vote_for_the_other_team_today_stays_unknown():
    s = seg("X", [PINK_U] * 8, certain=False)
    ok = row("UNKNOWN", "COLOUR_OUTLIER")
    bad = row("UNKNOWN", "COLOUR_OUTLIER", votes={"TEAM_A": 0, "TEAM_B": 1, "abstain": 7})
    assert scene([(s, ok)])[0][-1]["label"] == "TEAM_A"
    assert scene([(s, bad)])[0][-1]["label"] == "UNKNOWN"


def test_looks_come_only_from_certain_rule4_answers():
    base = [(seg(f"B{i}", [BLUE_U] * 10), row("TEAM_B")) for i in range(3)]
    # red's only decided players are uncertain runs or other rules' answers: no red look, so pink is not answered
    for s, rw in ((seg("R0", [PINK_U] * 10, certain=False), row("TEAM_A")),
                  (seg("R0", [PINK_U] * 10), row("TEAM_A", short_evidence=True)),
                  (seg("R0", [PINK_U] * 10), row("TEAM_A", crowd={"rule": "AGREEMENT", "candidates": ["Q"]})),
                  (seg("R0", [PINK_U] * 10), row("TEAM_A", start_fill=True))):
        both = [(s, rw), (seg("R1", [PINK_U] * 10, certain=s.certain), dict(rw))]
        rows, summary = scene([outlier([PINK_U] * 8)], decided=base + both)
        assert rows[-1]["label"] == "UNKNOWN" and summary["TEAM_A"] == []
    # partial frames of a decided segment count as its frames: a look seen only on half-covered frames
    dark = hist((1, 7, 1))
    reds = [(seg(f"R{i}", [RED_U] * 10, partial=[dark] * 3), row("TEAM_A")) for i in range(3)]
    rows, _ = scene([outlier([dark] * 8)], decided=base + reds)
    assert rows[-1]["label"] == "TEAM_A"


def test_a_look_needs_frames_of_min_tracks_tracks():
    base = [(seg(f"B{i}", [BLUE_U] * 10), row("TEAM_B")) for i in range(3)]
    one = [(seg("R0", [RED_U] * 30), row("TEAM_A"))]
    rows, summary = scene([outlier([PINK_U] * 8)], decided=base + one)
    assert summary["TEAM_A"] == [] and rows[-1]["label"] == "UNKNOWN"
    rows, summary = scene([outlier([PINK_U] * 8)], dataclasses.replace(ON, kit_looks_min_tracks=1), decided=base + one)
    assert summary["TEAM_A"] and rows[-1]["label"] == "TEAM_A"


def test_several_looks_per_team():
    # red's decided frames are mostly red and a separate group of dark-red frames (another hue bin): with one look the
    # dark-red group is not a look of its own; with kit_looks_k 3 it is
    dark = hist((1, 7, 1))
    dec = [(seg(f"R{i}", [RED_U] * 10 + [dark] * 6), row("TEAM_A")) for i in range(3)] + \
          [(seg(f"B{i}", [BLUE_U] * 16), row("TEAM_B")) for i in range(3)]
    one = scene([outlier([dark] * 8)], dataclasses.replace(ON, kit_looks_k=1), decided=dec)
    three = scene([outlier([dark] * 8)], decided=dec)
    assert len(one[1]["TEAM_A"]) == 1 and len(three[1]["TEAM_A"]) >= 2
    assert one[0][-1]["label"] == "UNKNOWN" and three[0][-1]["label"] == "TEAM_A"


# ----------------------------------------------------------------------------- end to end (classify, validator)
def _kits(extra):
    return [spec(f"R{i}", i, RED) for i in range(4)] + [spec(f"B{i}", 4 + i, BLUE, start=1) for i in range(4)] + extra


def _strip(doc, drop=()):
    return {t["track_id"]: [{k: v for k, v in g.items() if k != "kit_looks"} for g in t["segments"]]
            for t in doc["tracks"] if t["track_id"] not in drop}


def test_end_to_end_only_the_outlier_changes_and_the_model_is_unchanged():
    on, _ = run(_kits([spec("P", 8, PINK)]), ON)
    off, _ = run(_kits([spec("P", 8, PINK)]), OFF)
    p_off = next(t for t in off["tracks"] if t["track_id"] == "P")["segments"][0]
    p_on = next(t for t in on["tracks"] if t["track_id"] == "P")["segments"][0]
    assert p_off["label"] == "UNKNOWN" and p_off["reasons"][0] in ("COLOUR_OUTLIER", "COLOUR_OUTLIER_NO_ROLE")
    assert p_on["label"] == "TEAM_A" and p_on["kit_looks"]["reason_before"] == p_off["reasons"][0]
    assert off["model"]["kit_looks"] is None and on["model"]["kit_looks"]["space"] == "hue"
    assert {k: v for k, v in on["model"].items() if k != "kit_looks"} == \
        {k: v for k, v in off["model"].items() if k != "kit_looks"}             # the fitted clusters are unchanged
    assert _strip(on, ("P",)) == _strip(off, ("P",))                             # every other segment as before
    assert on["schema_version"] == "1.13.0"


def test_validator_fails_closed():
    on, _ = run(_kits([spec("P", 8, PINK)]), ON)
    p = lambda d: next(t for t in d["tracks"] if t["track_id"] == "P")["segments"][0]   # noqa: E731
    for mutate in (lambda d: p(d).update(label="REFEREE_OTHER"),                 # never a role
                   lambda d: p(d)["kit_looks"].update(reason_before="TOO_FEW_CLEAN_FRAMES"),
                   lambda d: p(d)["kit_looks"].update(votes=1),
                   lambda d: p(d).update(short_evidence=True),
                   lambda d: d["team_config"].update(kit_looks=False),
                   lambda d: d["model"].update(kit_looks={"space": "rgb"})):
        bad = copy.deepcopy(on)
        mutate(bad)
        with pytest.raises(ArtifactError):
            validate_teams(bad)


def test_kit_looks_answers_are_not_positional_context_for_the_goalkeeper():
    # two washed-out reds right beside blue's keeper: as real red players they change his side (control); answered
    # by their looks they must not
    pinks = [_at(f"Q{i}", 1200 + 70 * i, PINK) for i in range(2)]
    reds = [_at(f"Q{i}", 1200 + 70 * i, RED) for i in range(2)]
    on, _ = run(_sides(1110) + pinks, ON)
    off, _ = run(_sides(1110) + pinks, OFF)
    control, _ = run(_sides(1110) + reds, ON)
    assert [labels(on)[f"Q{i}"] for i in range(2)] == [["TEAM_A"], ["TEAM_A"]]
    assert labels(control)["G"] != ["GK_B"]                                      # real reds there are context
    g = lambda d: next(t for t in d["tracks"] if t["track_id"] == "G")["segments"]   # noqa: E731
    assert g(on) == g(off) and labels(on)["G"] == ["GK_B"]


def test_keeper_sides_does_not_count_kit_looks_answers_as_positions():
    doc, tracks = run(_sides(1110), ON)
    tracks["video"]["width"] = 1600
    keepers = {"status": "ESTABLISHED", "slots": [
        {"slot": "S1", "timeline": [{"state": "HELD", "piece": "c1", "track_id": "G", "frame": 0, "frame_end": N - 1}]},
        {"slot": "S2", "timeline": []}]}
    tcfg = dataclasses.replace(ON, keeper_from_slots=True)
    forged = copy.deepcopy(doc)                    # every red answer as if it came from the kit looks
    for t in forged["tracks"]:
        for sg in t["segments"]:
            if sg["label"] == "TEAM_A":
                sg["kit_looks"] = {"reason_before": "COLOUR_OUTLIER", "look_distance": 0.0, "other_team_distance": 1.0,
                                   "not_a_player_distance": None, "votes": 5, "frames": 5}
    real = keeper_sides(keepers, doc, [("c1", tracks)], tcfg, "k")
    without = keeper_sides(keepers, forged, [("c1", tracks)], tcfg, "k")
    assert real["order"]["frames"] > 0 and without["order"]["frames"] == 0


def test_keeper_sides_withdraws_a_kit_looks_answer_on_a_slots_track_and_writes_1_14_0():
    doc, tracks = run(_kits([spec("P", 8, PINK)]), ON)
    tracks["video"]["width"] = 1600
    keepers = {"status": "ESTABLISHED", "slots": [
        {"slot": "S1", "timeline": [{"state": "HELD", "piece": "c1", "track_id": "P", "frame": 0, "frame_end": 9}]},
        {"slot": "S2", "timeline": []}]}
    tcfg = dataclasses.replace(ON, keeper_from_slots=True)
    block = keeper_sides(keepers, doc, [("c1", tracks)], tcfg, "k")
    out, changes = apply_keeper_sides(doc, keepers, block, tcfg, TEAMS_SLOTS_VERSIONS["1.13.0"])
    validate_teams(out)
    assert out["schema_version"] == "1.14.0"
    p = next(t for t in out["tracks"] if t["track_id"] == "P")["segments"]
    assert all(sg["kit_looks"] is None for sg in p)
    assert ("P", "TEAM_A", "UNKNOWN") in {(c["track_id"], c["before"], c["after"]) for c in changes}


def test_config_fails_closed():
    for bad in ({"kit_looks": 1}, {"kit_looks_k": 0}, {"kit_looks_min_tracks": 0}):
        with pytest.raises(ConfigError):
            dataclasses.replace(ON, **bad).validate()
    assert CFG.team.kit_looks_k == 3 and CFG.team.kit_looks_min_tracks == 2     # stated priors (2026-12-15)
    assert CFG.team.kit_looks is True                                            # ON: Part B bar met (2026-12-15)


def test_classify_needs_hue_bins_when_on():
    from spana.teams.classifier import classify
    with pytest.raises(ValueError, match="hue_bins"):
        classify([], ON, 6, [], None)
