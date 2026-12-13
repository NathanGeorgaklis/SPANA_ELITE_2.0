"""Keeper slots (spana.identity.keepers, spana.keepers 1.0.0): synthetic candidates, no video."""
import copy

import numpy as np
import pytest

from spana.artifacts import ArtifactError, validate_keepers
from spana.config import load_config
from spana.identity.keepers import Candidate, decide, decide_by_end, keepers_document, piece_candidates, timeline
from spana.identity.views import group_views, groups_of_frames

CFG = load_config("config/default.yaml")
KC = CFG.keepers
FPS = 60.0


def vec(*axes, dim=8):
    v = np.zeros(dim)
    for i, w in axes:
        v[i] = w
    return v / np.linalg.norm(v)


def cand(piece, tid, start, n, emb, x=100.0, gk=1.0):
    frames = np.arange(start, start + n)
    boxes = np.tile(np.array([x, 100.0, x + 40.0, 200.0]), (n, 1))
    return Candidate(piece, tid, frames, boxes, gk, FPS, emb)


def half(extra=()):
    """Two keepers (axes 0 and 1), six tracks of 12 s each in two pieces, one after the other."""
    out = []
    for k in range(6):
        p = "P1" if k < 3 else "P2"
        out.append(cand(p, f"A{k}", 100 + k * 1500, 720, vec((0, 1.0), (2 + k % 2, 0.2))))
        out.append(cand(p, f"B{k}", 800 + k * 1500, 720, vec((1, 1.0), (2 + k % 2, 0.2)), x=900.0))
    return out + list(extra)


def test_two_keepers_become_two_slots():
    r = decide(half(), KC)
    assert r["status"] == "ESTABLISHED"
    ids = [sorted(c.track_id for c, _, _ in r["slots"][s]) for s in ("S1", "S2")]
    assert sorted(ids) == [[f"A{k}" for k in range(6)], [f"B{k}" for k in range(6)]]
    assert not r["excluded"]


def test_no_slot_without_enough_evidence_or_with_a_third_person():
    assert decide(half()[:6], KC)["reason"] == "TOO_LITTLE_EVIDENCE"          # 3 tracks, 36 s each
    assert decide([c for c in half() if c.track_id.startswith("A")], KC)["reason"] == "FEWER_THAN_TWO_GROUPS"
    third = [cand("P1" if k < 3 else "P2", f"C{k}", 300 + k * 1500, 720, vec((4, 1.0)), x=500.0) for k in range(6)]
    r = decide(half(third), KC)                                                # a third "goalkeeper" as large
    assert (r["status"], r["reason"]) == ("UNKNOWN", "THIRD_GROUP_TOO_LARGE")
    assert not r["slots"]["S1"] and not r["slots"]["S2"]
    same = [cand("P1", f"D{k}", 20000 + k * 800, 720, vec((0, 1.0), (1, 0.9))) for k in range(6)]
    r = decide([c for c in half() if c.track_id.startswith("A")] + same, KC)   # two groups that look alike
    assert r["status"] == "UNKNOWN"


def test_a_small_third_person_stays_out():
    by = [cand("P1", f"C{k}", 300 + k * 1500, 300, vec((4, 1.0)), x=500.0) for k in range(3)]   # 15 s bystander
    r = decide(half(by), KC)
    assert r["status"] == "ESTABLISHED"
    assert all(r["excluded"][("P1", f"C{k}")] == "BELOW_LINK_SIMILARITY" for k in range(3))
    assert not any(c.track_id.startswith("C") for s in ("S1", "S2") for c, _, _ in r["slots"][s])


def test_fails_closed_on_margin_overlap_and_reach():
    between = cand("P1", "X1", 30000, 200, vec((0, 1.0), (1, 0.99)))           # looks like both keepers
    twin = cand("P1", "X2", 150, 200, vec((0, 1.0), (5, 0.5)))                 # in the picture with A0
    far = cand("P1", "X3", 100 + 720 + 30, 200, vec((0, 1.0), (5, 0.3)), x=1700.0)   # 0.5 s after A0, 40 heights away
    r = decide(half([between, twin, far]), KC, chains={"P1": {f: (0, np.eye(3)) for f in range(0, 40000)}})
    assert r["status"] == "ESTABLISHED"
    assert r["excluded"][("P1", "X1")] == "MARGIN"
    assert r["excluded"][("P1", "X2")] == "OVERLAPS_SLOT_TRACK"
    assert r["excluded"][("P1", "X3")] == "UNREACHABLE"
    s1 = [c.track_id for c, _, _ in r["slots"]["S1"]] + [c.track_id for c, _, _ in r["slots"]["S2"]]
    assert not {"X1", "X2", "X3"} & set(s1)
    # no camera chain: the reach test does not apply, and nothing is guessed about it
    r2 = decide(half([far]), KC)
    assert ("P1", "X3") not in r2["excluded"]


def test_timeline_states():
    a = cand("P1", "A0", 100, 50, vec((0, 1.0)))
    a.frames = np.array([f for f in a.frames if f not in (120, 121)])
    a.boxes = a.boxes[:len(a.frames)]
    loose = cand("P1", "U", 300, 10, vec((3, 1.0)))
    runs = timeline("P1", list(range(0, 400)), [a], [loose], True, "TWO_GROUPS")
    got = [(r["frame"], r["frame_end"], r["state"], r["track_id"]) for r in runs]
    assert got == [(0, 99, "OFF_SCREEN", None), (100, 119, "HELD", "A0"), (120, 121, "UNCERTAIN", None),
                   (122, 149, "HELD", "A0"), (150, 299, "OFF_SCREEN", None), (300, 309, "UNCERTAIN", None),
                   (310, 399, "OFF_SCREEN", None)]
    assert timeline("P1", [0, 1, 2], [], [], False, "TOO_LITTLE_EVIDENCE") == [
        {"frame": 0, "frame_end": 2, "state": "UNKNOWN", "reason": "TOO_LITTLE_EVIDENCE", "track_id": None}]


def _docs(n_frames=1500):
    """One piece: two goalkeeper-class tracks G1 (frames 0-719) and G2 (700-1419), one player track."""
    det = {"model": {"class_names": ["player", "goalkeeper", "referee", "ball"]}, "frames": []}
    trk = {"video": {"fps": FPS, "sha256": "v"}, "frames": []}
    for f in range(n_frames):
        dets, rows = [], []
        for tid, a, b, cls, x in (("G1", 0, 720, 1, 100.0), ("G2", 700, 1420, 1, 900.0), ("P", 0, 1500, 0, 500.0)):
            if a <= f < b:
                rows.append({"track_id": tid, "source": "OBSERVED", "detection_index": len(dets),
                             "box": [x, 100.0, x + 40.0, 200.0]})
                dets.append([x, 100.0, x + 40.0, 200.0, 0.9, cls, 0])
        det["frames"].append({"frame": f, "t": f / FPS, "detections": dets})
        trk["frames"].append({"frame": f, "t": f / FPS, "camera": {"status": "OK" if f else "FIRST", "affine": [[1, 0, 0], [0, 1, 0]]},
                              "tracks": rows})
    from spana.artifacts import sha256_doc
    trk["detections_sha256"] = sha256_doc(det)
    return trk, det


def test_candidates_are_goalkeeper_class_tracks_only():
    trk, det = _docs()
    got = piece_candidates("P1", trk, det, KC)
    assert [c.track_id for c in got] == ["G1", "G2"] and [c.covered for c in got] == [0.0, 0.0]
    for fr in trk["frames"][:400]:                                           # a player box over G1 for 400 of 720 frames
        fr["tracks"].append({"track_id": "X", "source": "PREDICTED", "detection_index": None,
                             "box": [110.0, 100.0, 150.0, 200.0]})
    assert piece_candidates("P1", trk, det, KC)[0].covered == round(400 / 720, 4)


def test_document_validates_and_validator_refuses_a_shared_track():
    pieces = []
    for n in range(6):
        trk, det = _docs()
        trk = dict(trk, video={"fps": FPS, "sha256": f"v{n}"})
        pieces.append({"name": f"P{n}", "tracks": trk, "detections": det,
                       "embeddings": {"G1": vec((0, 1.0)), "G2": vec((1, 1.0))},
                       "views": {"frames": [300, 600, 900, 1200], "groups": [0, 0, 1, 1]}})
    doc = keepers_document({"match_id": "T", "half": 1}, pieces, CFG, argv=["test"])
    assert doc["status"] == "ESTABLISHED" and [len(s["tracks"]) for s in doc["slots"]] == [6, 6]
    for s in doc["slots"]:      # never two tracks in one frame, every frame of every piece has a state
        for p in range(6):
            runs = [r for r in s["timeline"] if r["piece"] == f"P{p}"]
            assert runs[0]["frame"] == 0 and runs[-1]["frame_end"] == 1499
    bad = copy.deepcopy(doc)
    bad["slots"][1]["tracks"].append(dict(bad["slots"][0]["tracks"][0]))
    with pytest.raises(ArtifactError):
        validate_keepers(bad)
    bad = copy.deepcopy(doc)
    next(r for r in bad["slots"][0]["timeline"] if r["state"] == "OFF_SCREEN")["state"] = "HELD"
    with pytest.raises(ArtifactError):
        validate_keepers(bad)
    few = keepers_document({"match_id": "T", "half": 1}, pieces[:2], CFG, argv=["test"])
    assert few["status"] == "UNKNOWN" and all(r["state"] == "UNKNOWN" for s in few["slots"] for r in s["timeline"])
    assert all(u["reason"] == "NO_SLOTS" for u in few["unplaced"])


# ---- by end of pitch (DECISIONS 2026-12-13) ----

def at(c, group, other=None, other_share=0.0):
    """Put a candidate's frames in a view group (a leading share of them in `other`)."""
    c.view = np.full(c.rows, group)
    if other is not None:
        c.view[:int(round(c.rows * other_share))] = other
    return c


def ends_half(look_b=(0, 1.0), extra=()):
    """Keeper A at the end seen in view group 2, keeper B at the end in group 0; group 1 / 3 are other views."""
    out = []
    for k in range(6):
        p = "P1" if k < 3 else "P2"
        out.append(at(cand(p, f"A{k}", 100 + k * 1500, 720, vec((0, 1.0), (2 + k % 2, 0.2))), 2))
        out.append(at(cand(p, f"B{k}", 800 + k * 1500, 700, vec(look_b, (2 + k % 2, 0.2)), x=900.0), 0))
    return out + list(extra)


def test_look_alike_keepers_at_different_ends_are_two_slots():
    r = decide_by_end(ends_half(), KC)                     # both keepers have the same embedding
    assert (r["status"], r["reason"]) == ("ESTABLISHED", "TWO_ENDS") and r["views"]["ends"] == (2, 0)
    assert [sorted(c.track_id for c, _, _ in r["slots"][s]) for s in ("S1", "S2")] == [
        [f"A{k}" for k in range(6)], [f"B{k}" for k in range(6)]]
    assert decide(ends_half(), KC)["status"] == "UNKNOWN"   # by look alone they cannot be told apart


def test_a_track_not_clearly_at_one_end_stays_out():
    both = at(cand("P1", "X", 30000, 600, vec((0, 1.0))), 2, other=0, other_share=0.3)
    mid = at(cand("P1", "Y", 31000, 600, vec((0, 1.0))), 1)
    edge = at(cand("P1", "Z", 32000, 600, vec((0, 1.0))), 2, other=1, other_share=0.4)   # 60 % at the end: in
    r = decide_by_end(ends_half(extra=[both, mid, edge]), KC)
    assert r["excluded"][("P1", "X")] == "NOT_AT_ONE_END" and r["excluded"][("P1", "Y")] == "NOT_AT_ONE_END"
    assert "Z" in [c.track_id for c, _, _ in r["slots"]["S1"]]


def test_someone_else_at_an_end_is_not_the_keeper():
    by = [at(cand("P2", f"I{k}", 20000 + k * 400, 300, vec((5, 1.0))), 0) for k in range(3)]   # 15 s of another person
    r = decide_by_end(ends_half(extra=by), KC)
    assert r["status"] == "ESTABLISHED" and all(r["excluded"][c.key] == "BELOW_LINK_SIMILARITY" for c in by)
    near = at(cand("P2", "N", 30000, 300, vec((0, 1.0), (5, 1.1))), 0)       # similarity about 0.7: not close enough
    mixed = at(cand("P2", "M", 31000, 300, vec((0, 1.0))), 0)                # looks like the keeper, but half covered
    mixed.covered = 0.6
    r = decide_by_end(ends_half(extra=[near, mixed]), KC)
    assert r["excluded"][("P2", "N")] == "BELOW_LINK_SIMILARITY" and r["excluded"][("P2", "M")] == "CROWDED"
    big = [at(cand("P2", f"J{k}", 40000 + k * 800, 720, vec((5, 1.0))), 0) for k in range(4)]   # 48 s vs 70 s
    assert decide_by_end(ends_half(extra=big), KC)["reason"] == "END_HAS_NO_CLEAR_KEEPER"


def test_without_two_clear_ends_nothing_is_established():
    third = [at(cand("P2", f"T{k}", 40000 + k * 800, 720, vec((0, 1.0))), 1) for k in range(4)]  # 48 s in a third view
    r = decide_by_end(ends_half(extra=third), KC)
    assert (r["status"], r["reason"]) == ("UNKNOWN", "ENDS_NOT_FOUND") and not r["slots"]["S1"]
    one_end = [c for c in ends_half() if c.track_id.startswith("A")]
    assert decide_by_end(one_end, KC)["reason"] == "ENDS_NOT_FOUND"
    few = [c for c in ends_half() if c.track_id[1] in "012345"][:10]                            # B: 4 tracks only
    assert decide_by_end(few, KC)["reason"] in ("ENDS_NOT_FOUND", "TOO_LITTLE_EVIDENCE")


def test_view_groups_tied_by_the_tracks_form_one_side():
    """DECISIONS 2026-12-13 (two sides): each side of the pitch seen as two view groups (A: 2 + 3, B: 0 + 1)."""
    a2 = [at(cand("P2", f"C{k}", 40000 + k * 800, 720, vec((0, 1.0))), 3, other=2, other_share=0.4) for k in range(5)]
    b2 = [at(cand("P2", f"D{k}", 50000 + k * 800, 720, vec((0, 1.0)), x=900.0), 1, other=0, other_share=0.4)
          for k in range(5)]
    r = decide_by_end(ends_half(extra=a2 + b2), KC)                # 4 groups all hold keeper time
    assert (r["status"], r["reason"]) == ("ESTABLISHED", "TWO_ENDS")
    assert sorted(map(tuple, r["views"]["sides"])) == [(0, 1), (2, 3)]
    assert {c.track_id[0] for c, _, _ in r["slots"]["S1"]} | {c.track_id[0] for c, _, _ in r["slots"]["S2"]} == set("ABCD")
    for s in ("S1", "S2"):
        assert {c.track_id[0] for c, _, _ in r["slots"][s]} in ({"A", "C"}, {"B", "D"})
    untied = [at(cand("P2", f"C{k}", 40000 + k * 800, 720, vec((0, 1.0))), 3) for k in range(5)]   # no track ties 3 to 2
    assert decide_by_end(ends_half(extra=untied), KC)["reason"] == "ENDS_NOT_FOUND"


def test_a_view_group_tied_to_both_sides_is_middle():
    mid = [at(cand("P2", f"C{k}", 40000 + k * 800, 300, vec((0, 1.0))), 1, other=2, other_share=0.4) for k in range(3)]
    mid += [at(cand("P2", f"D{k}", 50000 + k * 800, 300, vec((0, 1.0)), x=900.0), 1, other=0, other_share=0.4)
            for k in range(3)]
    r = decide_by_end(ends_half(extra=mid), KC)                    # group 1: 9 s from each side's keeper
    assert r["status"] == "ESTABLISHED" and sorted(map(tuple, r["views"]["sides"])) == [(0,), (2,)]
    assert all(r["excluded"][c.key] == "NOT_AT_ONE_END" for c in mid)


def test_view_groups_are_deterministic_and_use_the_mirror_difference():
    rng = np.random.default_rng(3)
    base, hand = rng.normal(size=(4, 40)), rng.normal(size=40)
    X, F, truth = [], [], []
    for g, (b, sign) in enumerate(((0, +1), (0, -1), (1, 0), (2, 0))):   # two ends share the look, differ in handedness
        for _ in range(30):
            n = rng.normal(size=40) * 0.1
            X.append(base[b] * 3 + sign * hand * 3 + n); F.append(base[b] * 3 - sign * hand * 3 + n); truth.append(g)
    X, F = np.array(X), np.array(F)
    a = group_views(X, F, KC)
    assert (a == group_views(X, F, KC)).all()
    assert len({(t, int(g)) for t, g in zip(truth, a)}) == 4              # each true view is exactly one group
    assert list(groups_of_frames(np.array([0, 140, 160, 500]), [100, 200, 300], [7, 8, 9])) == [7, 7, 8, 9]
