"""Find the target again with the per-match appearance head (`target.find_again`, spana.target 2.14.0, decision
2026-12-19, records/target_find_again_2026-12-19). Synthetic tracks and synthetic crop embeddings only: generic ids,
no clip, player or frame knowledge. Each guard has a test that fails when the guard is removed."""
from __future__ import annotations

import copy
import dataclasses

import numpy as np
import pytest

from spana.artifacts import ArtifactError, validate_target
from spana.config import ConfigError
from spana.identity.find_again import HeadCrops, apply_finds, find_again, held_by_keepers, restore, team_labels
from spana.identity.follower import Selection, follow, target_document
from tests.target_versions import older
from tests.test_target_follow import CFG, A, AU, N, tracks_doc

ON = dataclasses.replace(CFG, target=dataclasses.replace(CFG.target, find_again=True))
SEL = Selection.track_at_frame("t1", 1)
MARGIN = 0.284
META = {"head_crops_sha256": "c" * 64, "head_model": {"name": "m", "version": "1", "sha256": "h" * 64},
        "margin": MARGIN, "teams_sha256": None, "held_tracks": 0}
ME, OTHER, THIRD = np.eye(4)[0], np.eye(4)[1], np.eye(4)[2]


def mix(a, b, w):
    """A unit vector whose cosine with a is w (a, b orthonormal)."""
    return w * a + np.sqrt(1 - w * w) * b


def scene(after=30, late=None, cut_at=None, preds=None, old_alive=False):
    """t1 (him) and t2 are seen side by side on frames 0-20; t1 then ends (or, old_alive, stays observed but
    uncertain); from frame 21 the new tracks t5 and t6 run beside t2. `late`: extra per-frame specs after frame 21."""
    first = [{"t1": N, "t2": N}] + [{"t1": A, "t2": A}] * 20
    rest = []
    for k in range(after):
        live = {"t5": N if k == 0 else A, "t6": N if k == 0 else A}
        if cut_at is None:
            live["t2"] = A
        if old_alive:
            live["t1"] = AU
        live.update((late or {}).get(k, {}))
        rest.append(live)
    ended = None if old_alive else {21: [("t1", "LOST_EXPIRED")]}
    if cut_at is not None:                           # a camera cut ends every live track
        ended = {21: [("t1", "CAMERA_CUT"), ("t2", "CAMERA_CUT")]}
    return tracks_doc(first + rest, ended=ended, cut_at=cut_at, preds=preds)


def crops_of(doc, looks):
    """A crop for every observed, confirmed, CERTAIN row; looks[track] is a vector or a function of the frame."""
    emb = {}
    for fr in doc["frames"]:
        for r in fr["tracks"]:
            if r["source"] == "OBSERVED" and r["confirmed"] and r["identity"] == "CERTAIN" and r["track_id"] in looks:
                v = looks[r["track_id"]]
                emb[(fr["frame"], r["track_id"])] = np.asarray(v(fr["frame"]) if callable(v) else v, dtype=np.float32)
    return HeadCrops(emb, {"schema": "spana.head_crops", "schema_version": "1.0.0", "tracks_sha256": "",
                           "model": META["head_model"], "clean_max_iou": 0.05, "min_crop_height_px": 40})


LOOKS = {"t1": ME, "t2": OTHER, "t5": ME, "t6": THIRD}


def search(doc, looks=LOOKS, cfg=ON, **kw):
    base, _ = follow(doc, SEL, cfg)
    finds, log = find_again(doc, base, crops_of(doc, looks), cfg.target, MARGIN, **kw)
    return base, finds, log


def outcome(log, across=False):
    return [e["outcome"] for e in log if e["across_cut"] == across]


# ---------------------------------------------------------------- the search

def test_one_clear_winner_is_answered_from_where_its_track_starts_and_nothing_else_changes():
    doc = scene()
    base, finds, log = search(doc)
    assert [f["track_id"] for f in finds] == ["t5"] and outcome(log) == ["FOUND"]
    fd = finds[0]
    assert (fd["last_target_frame"], fd["from_frame"], fd["to_frame"], fd["ended"]) == (20, 21, 50, "TRACK_END")
    assert fd["from_frame"] == 21                  # the track's first (unconfirmed) row: filled back to its start
    out, done = apply_finds(base, finds)
    assert all(o == b for o, b in zip(out, base) if b["state"] == "TARGET")       # nothing he had is touched
    assert all(o["state"] == "TARGET" and o["reason"] == "FIND_AGAIN" and o["track_id"] == "t5" for o in out[21:])
    assert restore(out, done) == base


def test_a_lookalike_within_the_margin_means_no_answer():
    doc = scene()
    assert search(doc, {**LOOKS, "t6": mix(ME, THIRD, 1 - MARGIN + 0.02)})[1] == []
    assert search(doc, {**LOOKS, "t6": mix(ME, THIRD, 1 - MARGIN - 0.02)})[1] != []


def test_the_margin_must_hold_on_both_crop_sets_never_on_one():
    doc = scene()
    n = {"k": 0}

    def rival(frame):                      # a look-alike on every second sampled crop only: one crop set
        return ME if (frame // 2) % 2 == 0 else THIRD
    base, finds, log = search(doc, {**LOOKS, "t6": rival})
    assert finds == [] and outcome(log)[0] in ("NOT_CLEAR", "SETS_DISAGREE")
    del n


def test_a_lone_candidate_has_nobody_to_be_clear_of():
    doc = scene()
    looks = {k: v for k, v in LOOKS.items() if k != "t6"}          # t6 has no clean crop: not a candidate
    base, finds, log = search(doc, looks)
    assert finds == [] and outcome(log) == ["LONE_CANDIDATE"]


def test_clean_crops_only_on_both_sides():
    doc = scene()
    looks = dict(LOOKS)
    looks["t1"] = lambda f: ME                                       # his side: crops on too few frames
    crops = crops_of(doc, looks)
    for f in range(8, 21):
        crops.emb.pop((f, "t1"))
    base, _ = follow(doc, SEL, ON)
    finds, log = find_again(doc, base, crops, ON.target, MARGIN)
    assert finds == [] and outcome(log) == ["NO_REFERENCE"]
    crops = crops_of(doc, LOOKS)                                     # the candidate's side: too few clean crops
    for f in range(30, 51):
        crops.emb.pop((f, "t5"))
    finds, log = find_again(doc, base, crops, ON.target, MARGIN)
    assert finds == [] and "FOUND" not in outcome(log)


# ---------------------------------------------------------------- ruled out before comparing

def test_a_track_seen_beside_a_target_answer_is_never_him():
    doc = scene()
    base, finds, log = search(doc, {**LOOKS, "t2": ME, "t5": THIRD})       # t2 looks exactly like him
    assert finds == [] and log[0]["ruled_out"] == {"SEEN_WITH_TARGET": 1}


def test_a_box_on_top_of_his_own_is_not_a_second_person():
    doc = scene()
    for fr in doc["frames"][:21]:                                           # t2: a duplicate box on him
        me = next(r for r in fr["tracks"] if r["track_id"] == "t1")
        next(r for r in fr["tracks"] if r["track_id"] == "t2")["box"] = [v + 2.0 for v in me["box"]]
    base, _ = follow(doc, SEL, ON)
    finds, log = find_again(doc, base, crops_of(doc, {**LOOKS, "t2": ME, "t5": OTHER}), ON.target, MARGIN)
    assert [f["track_id"] for f in finds] == ["t2"] and "SEEN_WITH_TARGET" not in log[0]["ruled_out"]


def test_the_other_team_referees_and_held_tracks_are_ruled_out():
    doc = scene()
    looks = {**LOOKS, "t5": THIRD, "t6": ME}                         # the look-alike t6 would win
    assert [f["track_id"] for f in search(doc, looks)[1]] == ["t6"]
    teams = {"tracks": [{"clip": "c", "track_id": "t1", "segments": [{"frame": 0, "frame_end": 20, "label": "TEAM_A"}]},
                        {"clip": "c", "track_id": "t6", "segments": [{"frame": 21, "frame_end": 50, "label": "TEAM_B"}]},
                        {"clip": "c", "track_id": "t5", "segments": [{"frame": 21, "frame_end": 50, "label": "UNKNOWN"}]}]}
    base, finds, log = search(doc, looks, labels=team_labels(teams, "c"))
    assert finds == [] and log[0]["ruled_out"].get("OTHER_TEAM") == 1
    teams["tracks"][1]["segments"][0]["label"] = "REFEREE_OTHER"
    assert search(doc, looks, labels=team_labels(teams, "c"))[2][0]["ruled_out"].get("REFEREE") == 1
    teams["tracks"][1]["segments"][0]["label"] = "TEAM_A"            # his own team: stays a candidate
    assert [f["track_id"] for f in search(doc, looks, labels=team_labels(teams, "c"))[1]] == ["t6"]
    base, finds, log = search(doc, looks, held={"t6": "KEEPER_SLOT_S1"})
    assert finds == [] and log[0]["ruled_out"].get("HELD") == 1


def test_keeper_slots_hold_their_tracks_unless_the_target_is_that_keeper():
    keepers = {"slots": [{"slot": "S1", "tracks": [{"piece": "c", "track_id": "t6"}, {"piece": "x", "track_id": "t9"}]},
                         {"slot": "S2", "tracks": [{"piece": "c", "track_id": "t1"}, {"piece": "c", "track_id": "t5"}]}]}
    assert held_by_keepers(keepers, "c", {"t1"}) == {"t6": "KEEPER_SLOT_S1"}


def test_beside_his_still_observed_old_track_only_tracks_the_tracker_links_to_it():
    looks = {**LOOKS, "t1": ME}
    doc = scene(old_alive=True)                      # t1 goes on, observed but uncertain, beside the new t5 / t6
    base, finds, log = search(doc, looks)
    assert finds == [] and log[0]["ruled_out"].get("OLD_TRACK_SEEN") == 2
    doc = scene(old_alive=True, preds={"t5": ["t1"]})     # the tracker names t1 as t5's possible predecessor
    base, finds, log = search(doc, looks)
    assert log[0]["ruled_out"].get("OLD_TRACK_SEEN") == 1 and outcome(log) == ["LONE_CANDIDATE"]
    doc = scene(old_alive=True, preds={"t5": ["t1"], "t6": ["t1"]})
    base, finds, log = search(doc, looks)
    assert [f["track_id"] for f in finds] == ["t5"] and "OLD_TRACK_SEEN" not in log[0]["ruled_out"]


# ---------------------------------------------------------------- the answer: fill back, keep checking, cuts

def test_the_answer_stops_where_the_found_track_turns_uncertain():
    doc = scene(late={k: {"t5": AU} for k in range(24, 30)})        # frames 45-50
    base, finds, _ = search(doc)
    assert (finds[0]["from_frame"], finds[0]["to_frame"], finds[0]["ended"]) == (21, 44, "IDENTITY_UNCERTAIN")


def test_the_answer_is_dropped_when_later_crops_no_longer_match():
    doc = scene(after=80)                             # t5 runs to frame 100; from frame 73 it looks like someone else
    base, finds, _ = search(doc, {**LOOKS, "t5": lambda f: ME if f < 73 else OTHER})
    fd = finds[0]
    assert fd["ended"] == "DROPPED" and fd["evidence"]["dropped"]["frame"] == 74
    assert fd["to_frame"] == 72                       # the last crop of the last check that still held
    kept = search(doc)[1][0]
    assert kept["ended"] == "TRACK_END" and kept["to_frame"] == 100 and len(kept["evidence"]["checks"]) >= 3


def test_across_a_camera_cut_it_is_tried_but_only_reported():
    doc = scene(cut_at=21)
    base, finds, log = search(doc)
    assert finds == [] and outcome(log, across=True) == ["FOUND"] and log[-1]["track_id"] == "t5"
    cut = dataclasses.replace(ON, target=dataclasses.replace(ON.target, find_again_across_cut=True))
    base, finds, log = search(doc, cfg=cut)
    assert [(f["track_id"], f["across_cut"]) for f in finds] == [("t5", True)]


def test_a_find_never_reaches_past_his_next_target_answer():
    doc = scene()
    base, _ = follow(doc, SEL, ON)
    base = [dict(fr) for fr in base]
    row = next(r for r in doc["frames"][40]["tracks"] if r["track_id"] == "t6")
    base[39] = {**base[39], "state": "TARGET", "reason": "TRACK_OBSERVED", "track_id": "t6", "box": row["box"]}
    finds, log = find_again(doc, base, crops_of(doc, LOOKS), ON.target, MARGIN)
    assert all(f["to_frame"] < 40 or f["from_frame"] > 40 for f in finds)
    assert not any(f["track_id"] == "t5" and f["from_frame"] <= 39 for f in finds)     # t5 is seen beside that answer


# ---------------------------------------------------------------- the switch, the follower and the document

def test_the_switch_is_off_by_default_and_respected():
    assert CFG.target.find_again is False and CFG.target.find_again_across_cut is False
    doc = scene()
    base, finds, _ = search(doc)
    with pytest.raises(ValueError):
        find_again(doc, base, crops_of(doc, LOOKS), CFG.target, MARGIN)
    with pytest.raises(ValueError):
        target_document(doc, SEL, CFG, finds=finds, find_again=META)
    with pytest.raises(ValueError):
        target_document(doc, SEL, ON, finds=finds)                    # what the search read must be recorded
    with pytest.raises(ConfigError):
        dataclasses.replace(CFG.target, find_again_max_crops=4).validate()


def document(doc=None):
    doc = doc or scene()
    _, finds, _ = search(doc)
    return doc, target_document(doc, SEL, ON, finds=finds, find_again=META)


def test_the_document_carries_the_find_and_validates():
    doc, d = document()
    assert d["schema_version"] == "2.14.0" and [f["track_id"] for f in d["finds"]] == ["t5"]
    assert sum(fr["reason"] == "FIND_AGAIN" for fr in d["frames"]) == 30 and d["gaps"] == []
    validate_target(d, doc)
    off = target_document(doc, SEL, CFG)
    assert off["finds"] == [] and off["find_again"] is None
    assert off["frames"] == restore(d["frames"], d["finds"])          # switched off = today's answers, frame for frame
    validate_target(older(off, "2.13.0"), doc)


@pytest.mark.parametrize("damage, message", [
    (lambda d: d["finds"][0]["evidence"]["scores"].__setitem__(1, d["finds"][0]["evidence"]["seconds"][1] + 0.1),
     "margin on both crop sets"),
    (lambda d: d["finds"].clear(), "FIND_AGAIN without a find"),
    (lambda d: d["target_config"].__setitem__("find_again", False), "need target_config.find_again"),
    (lambda d: d["finds"][0]["replaced"][0].__setitem__(1, "TARGET"), "took the place of a TARGET answer"),
    (lambda d: d["finds"][0].__setitem__("across_cut", True), "across a camera cut"),
    (lambda d: d["finds"][0]["evidence"].__setitem__("crops", 2), "too few clean crops"),
    (lambda d: d["frames"][25].__setitem__("track_id", "t6"), "is not its TARGET FIND_AGAIN answer"),
])
def test_the_validator_refuses_a_damaged_find(damage, message):
    doc, d = document()
    bad = copy.deepcopy(d)
    damage(bad)
    with pytest.raises(ArtifactError, match=message):
        validate_target(bad, doc)


def test_the_validator_checks_the_answers_against_the_tracks():
    doc, d = document()
    other = copy.deepcopy(doc)
    for fr in other["frames"][30:35]:
        r = next(r for r in fr["tracks"] if r["track_id"] == "t5")
        r["identity"], r["identity_rivals"] = "IDENTITY_UNCERTAIN", ["t6"]
    with pytest.raises(ArtifactError):
        validate_target(d, other)


def test_a_find_cannot_be_laid_over_a_target_answer():
    doc = scene()
    base, finds, _ = search(doc)
    clash = copy.deepcopy(finds)
    clash[0]["answers"].insert(0, [20, [0.0, 100.0, 40.0, 200.0]])
    with pytest.raises(ValueError, match="already has a TARGET answer"):
        apply_finds(base, clash)


def test_head_crops_round_trip_and_refuse_other_tracks(tmp_path):
    doc = scene()
    crops = crops_of(doc, LOOKS)
    crops.meta["tracks_sha256"] = "a" * 64
    p = tmp_path / "c.npz"
    sha = crops.save(p)
    back = HeadCrops.load(p, "a" * 64)
    assert back.sha256() == sha and set(back.emb) == set(crops.emb)
    with pytest.raises(ValueError, match="another tracks document"):
        HeadCrops.load(p, "b" * 64)
