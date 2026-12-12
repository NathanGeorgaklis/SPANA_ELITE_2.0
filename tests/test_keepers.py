"""Keeper slots (spana.identity.keepers, spana.keepers 1.0.0): synthetic candidates, no video."""
import copy

import numpy as np
import pytest

from spana.artifacts import ArtifactError, validate_keepers
from spana.config import load_config
from spana.identity.keepers import Candidate, decide, keepers_document, piece_candidates, timeline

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
    assert [c.track_id for c in piece_candidates("P1", trk, det, KC)] == ["G1", "G2"]


def test_document_validates_and_validator_refuses_a_shared_track():
    pieces = []
    for n in range(6):
        trk, det = _docs()
        trk = dict(trk, video={"fps": FPS, "sha256": f"v{n}"})
        pieces.append({"name": f"P{n}", "tracks": trk, "detections": det,
                       "embeddings": {"G1": vec((0, 1.0)), "G2": vec((1, 1.0))}})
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
