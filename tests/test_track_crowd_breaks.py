"""Crowd breaks (DECISIONS 2026-12-14, records/track_keep_ambiguous_box_2026-12-14): rule A
`tracking.keep_ambiguous_box` and rule B `tracking.unconfirmed_low_score`. Synthetic frames driven one by one.

Scene for rule A: A walks right, B (same look) walks left towards him and is hidden from frame HIDE_B on. On frame
REFUSAL A's own next box is fitted as well by hidden B's prediction: today the box is refused
(AMBIGUOUS_WITH_HIDDEN_TRACK) and re-spawned as a new ambiguous track."""
import dataclasses

import numpy as np

from spana.appearance import similarity
from spana.records import CameraObservation, CameraStatus, Detection
from spana.tracking.tracker import MultiPlayerTracker
from tests.synth import cfg, kit

H, W, FPS = 90.0, 36.0, 25
HIDE_B, REFUSAL, N = 22, 25, 40
SAME = kit(0)


def conf(a=False, b=False):
    c = cfg()
    return dataclasses.replace(c, tracking=dataclasses.replace(c.tracking, keep_ambiguous_box=a,
                                                               unconfirmed_low_score=b))


def box(x, y=500.0, h=H, w=W):
    return (x - w / 2, y - h / 2, x + w / 2, y + h / 2)


def drive(c, frames, before=None):
    """frames: per frame a list of (box, score, descriptor). before(tracker, frame) runs before that frame."""
    trk, out = MultiPlayerTracker(c, 1920, 1080), []
    for i, dets in enumerate(frames):
        if before:
            before(trk, i)
        cam = CameraObservation.identity(CameraStatus.FIRST) if i == 0 else \
            CameraObservation.identity(CameraStatus.OK, inliers=100)
        out.append(trk.update(i, i / FPS, [Detection(b, s, 0) for b, s, _ in dets], cam, [d for *_, d in dets]))
    return out


def meeting(claimant_dx=None, hidden_d=None, look=SAME):
    """A (x 600 -> right) and B (x 800 -> left, hidden from HIDE_B). claimant_dx: a third player C beside A, last seen
    on the frame before REFUSAL. hidden_d: (dy, descriptor) of a fourth player D standing near the meeting point,
    seen on the first frames only (hidden on REFUSAL)."""
    frames = []
    for i in range(N):
        t = i / FPS
        a, b = 600 + 100 * t, 800 - 100 * t
        f = [(box(a), 0.9, look)]
        if i < HIDE_B:
            f.append((box(b), 0.9, look))
        if claimant_dx is not None and i < REFUSAL:
            f.append((box(a + claimant_dx), 0.9, look))
        if hidden_d is not None and i < 10:
            f.append((box(700, 500 + hidden_d[0]), 0.9, hidden_d[1]))
        frames.append(f)
    return frames


def events(res, kinds):
    return [(f, d) for f, ft in enumerate(res) for d in ft.decisions if d["kind"] in kinds]


def rows(res, tid):
    return {f: o for f, ft in enumerate(res) for o in ft.tracks if o.track_id == tid}


def spawns(res):
    return len(events(res, ("spawn",)))


# ------------------------------------------------------------------------------------------------------------ rule A
def test_rule_a_keeps_the_box_on_the_continuing_track_flagged_both_ways():
    off, on = drive(conf(), meeting()), drive(conf(a=True), meeting())
    ref = events(off, ("match_refused",))
    assert [(f, d["reason"], d["track_id"], d["hidden_track"]) for f, d in ref] == \
        [(REFUSAL, "AMBIGUOUS_WITH_HIDDEN_TRACK", "T000001", "T000002")]
    assert not events(on, ("match_refused",)) and spawns(on) == spawns(off) - 1      # no new id on the box
    kept = events(on, ("match_kept_ambiguous",))
    assert [(f, d["track_id"], d["hidden_tracks"]) for f, d in kept] == [(REFUSAL, "T000001", ["T000002"])]
    a, b = rows(on, "T000001"), rows(on, "T000002")
    i = kept[0][1]["detection"]
    assert a[REFUSAL].source.value == "OBSERVED" and a[REFUSAL].contested
    assert on[REFUSAL].decisions and any(d["kind"] == "identity_uncertain" and d["rule"] == "KEPT_AMBIGUOUS_BOX"
                                         and d["detection"] == i for _, d in kept + events(on, ("identity_uncertain",)))
    # uncertain from that row on (nothing clears it here: same look), naming each other; neither is CERTAIN
    for f in range(REFUSAL, N):
        assert a[f].identity.value == "IDENTITY_UNCERTAIN" and "T000002" in a[f].identity_rivals, f
        if f in b:
            assert b[f].identity.value == "IDENTITY_UNCERTAIN" and "T000001" in b[f].identity_rivals, f
    assert all(a[f].identity.value == "CERTAIN" for f in range(REFUSAL))
    # off: unchanged from today
    assert drive(conf(b=True), meeting())[REFUSAL].decisions == off[REFUSAL].decisions


def test_rule_a_two_live_tracks_claiming_the_box_change_nothing():
    """C, beside A and last seen on the frame before, gates the same box: today's refusal stands."""
    off, on = drive(conf(), meeting(claimant_dx=20)), drive(conf(a=True), meeting(claimant_dx=20))
    assert [d["reason"] for f, d in events(on, ("match_refused",)) if f == REFUSAL] == ["AMBIGUOUS_WITH_HIDDEN_TRACK"]
    assert not events(on, ("match_kept_ambiguous",))
    assert [ft.decisions for ft in on] == [ft.decisions for ft in off]


def test_rule_a_an_unconfirmed_continuing_track_is_refused_as_today():
    def unconfirm(trk, i):
        if i == REFUSAL:
            next(t for t in trk._tracks if t.track_id == "T000001").confirmed = False
    on = drive(conf(a=True), meeting(), before=unconfirm)
    assert [(f, d["reason"]) for f, d in events(on, ("match_refused",))] == [(REFUSAL, "AMBIGUOUS_WITH_HIDDEN_TRACK")]
    assert not events(on, ("match_kept_ambiguous",))


def _blend(w):
    v = (1 - w) * SAME + w * kit(1)
    return v / v.sum()


def test_rule_a_names_only_hidden_tracks_within_the_margin_that_look_the_same():
    """D stands near the meeting point and is hidden on REFUSAL as well. It is named only when it fits within
    contest_margin of A's own cost AND appearance does not tell it from A."""
    distinct = _blend(0.3)
    s = similarity(SAME, distinct)
    assert cfg().appearance.min_similarity <= s <= 1 - cfg().appearance.min_margin   # not vetoed, but distinct
    named = {}
    for label, d in (("close same", (6, SAME)), ("close distinct", (6, distinct)), ("far same", (30, SAME))):
        res = drive(conf(a=True), meeting(hidden_d=d))
        kept = [x for f, x in events(res, ("match_kept_ambiguous",)) if f == REFUSAL]
        assert len(kept) == 1, label
        named[label] = kept[0]["hidden_tracks"]
    d_id = "T000003"
    assert named["close same"] == ["T000002", d_id]
    assert named["close distinct"] == ["T000002"]
    assert named["far same"] == ["T000002"]


def test_rule_a_never_keeps_a_box_a_hidden_track_explains_better():
    """A low-score continuation (S2, IoU only) or a box a hidden track fits better by contest_margin: refused."""
    frames = meeting()
    early = HIDE_B + 1                                          # A predicted at x 692, hidden B at x 708
    frames[early] = [(box(708), 0.9, SAME)]                     # right on B's prediction
    off, on = drive(conf(), frames), drive(conf(a=True), frames)
    assert [d["reason"] for f, d in events(off, ("match_refused",)) if f == early] == ["HIDDEN_TRACK_EXPLAINS_BETTER"]
    assert [ft.decisions for ft in on[:early + 1]] == [ft.decisions for ft in off[:early + 1]]
    assert not [f for f, _ in events(on, ("match_kept_ambiguous",)) if f <= early]


# ------------------------------------------------------------------------------------------------------------ rule B
def lone(n=8, low_from=2, partial=False, low_desc=None):
    """One new player at x 600 (unconfirmed for its first frames); from low_from on his box is low-score. partial:
    also a high-score full box (the low one is then his upper body)."""
    c = cfg()
    weak = (c.detection.score_low + c.detection.score_high) / 2
    frames = []
    for i in range(n):
        x = 600 + 4 * i
        if i < low_from:
            frames.append([(box(x), 0.9, SAME)])
        elif partial:
            frames.append([(box(x), 0.9, SAME), (box(x, y=500 - H * 0.2, h=H * 0.6), weak, SAME)])
        else:
            frames.append([(box(x), weak, SAME if low_desc is None else low_desc)])
    return frames


def test_rule_b_an_unconfirmed_track_continues_on_its_low_score_box():
    off, on = drive(conf(), lone()), drive(conf(b=True), lone())
    first = rows(off, "T000001")
    assert not first[1].confirmed and 2 not in first or first[2].source.value != "OBSERVED"
    un = [d for f, d in events(off, ("unmatched",)) if f == 2 and d["track_id"] == "T000001"]
    assert un and un[0]["reason"] == "PASSING_CANDIDATE_UNUSED"
    s3l = [(f, d["track_id"]) for f, d in events(on, ("match",)) if d["stage"] == "S3L"]
    assert (2, "T000001") in s3l
    assert rows(on, "T000001")[2].source.value == "OBSERVED" and spawns(on) == 1      # low scores never spawn


def test_rule_b_a_new_tracks_own_high_score_box_still_wins():
    on = drive(conf(b=True), lone(partial=True))
    m = [d for f, d in events(on, ("match",)) if f == 3 and d["track_id"] == "T000001"]
    assert [d["stage"] for d in m] == ["S3"] and on[3].tracks[0].box[3] - on[3].tracks[0].box[1] > 0.9 * H
    assert not [d for _, d in events(on, ("match",)) if d["stage"] == "S3L"]


def test_rule_b_colour_veto_still_applies():
    vetoed = kit(3)
    assert similarity(SAME, vetoed) < cfg().appearance.min_similarity
    on = drive(conf(b=True), lone(low_desc=vetoed))
    assert not [d for _, d in events(on, ("match",)) if d["stage"] == "S3L"]


def test_rules_reject_non_bool_config():
    import pytest
    from spana.config import ConfigError, load_config
    from tests.synth import CONFIG_PATH
    import yaml
    raw = yaml.safe_load(open(CONFIG_PATH))
    for key in ("keep_ambiguous_box", "unconfirmed_low_score"):
        assert raw["tracking"][key] is False or raw["tracking"][key] is True
    assert np.isfinite(cfg().tracking.contest_margin)
    for key in ("keep_ambiguous_box", "unconfirmed_low_score"):
        bad = dict(raw, tracking=dict(raw["tracking"], **{key: 1}))
        p = __import__("tempfile").NamedTemporaryFile("w", suffix=".yaml", delete=False)
        yaml.safe_dump(bad, p)
        p.close()
        with pytest.raises(ConfigError):
            load_config(p.name)
