"""Re-entry offer after an uncertain loss (target.reentry_after_uncertain, spana.target 2.11.0; decision 2026-12-10).

A followed track that turns IDENTITY_UNCERTAIN in a crowd and is then hidden was not CERTAIN at its last
observation, so before 2.11.0 nothing was ever offered. Now the re-ID re-entry rule runs from the track's last
TARGET frame. Still an offer only: TARGET after the user confirms."""
from __future__ import annotations

import unittest

from spana.artifacts import sha256_doc, validate_target, validate_track_embeddings
from spana.identity.follower import Selection, confirm_relink, follow, target_document
from tests.test_reentry_offer import ME, ME_AGAIN, SOMEONE, answers, cfg
from tests.test_target_follow import A, N, tracks_doc

U = ("A", True, True)        # observed, confirmed, IDENTITY_UNCERTAIN
SEL = Selection.track_at_frame("t1", 1)


def emb_doc(tracks: dict, sigs: dict) -> dict:
    """sigs: track -> (first, last) unit vectors, sampled on the track's confirmed, CERTAIN observations only."""
    obs = {}
    for fr in tracks["frames"]:
        for t in fr["tracks"]:
            if t["source"] == "OBSERVED" and t["confirmed"] and t["identity"] == "CERTAIN":
                obs.setdefault(t["track_id"], []).append(fr["frame"])
    doc = {"schema": "spana.track_embeddings", "schema_version": "1.0.0", "provenance": {}, "video": tracks["video"],
           "tracks_sha256": sha256_doc(tracks), "model": {"name": "test", "version": "t", "sha256": "0" * 64,
                                                          "embedding_dim": 3},
           "reid_config": {}, "tracks": {}}
    for tid, (first, last) in sigs.items():
        doc["tracks"][tid] = {"first": first, "last": last, "first_frames": obs[tid][:1], "last_frames": obs[tid][-1:]}
    validate_track_embeddings(doc, tracks)
    return doc


def crowd(tail=U, born_at: int = 9, length: int = 15, others=()):
    """t1 followed from frame 1, CERTAIN to frame 3, then `tail` on frames 4-5 beside t0, gone from frame 6 (ended);
    t2 (and `others`) appear at born_at."""
    frames = [{"t0": N, "t1": N}, {"t0": A, "t1": A}, {"t0": A, "t1": A}, {"t0": A, "t1": A},
              {"t0": A, "t1": tail}, {"t0": A, "t1": tail}]
    for n in range(6, length):
        fr = {"t0": A}
        if n >= born_at:
            fr.update({k: (N if n == born_at else A) for k in ("t2", *others)})
        frames.append(fr)
    return tracks_doc(frames, ended={6: [("t1", "LOST_EXPIRED")]})


class AfterUncertain(unittest.TestCase):
    def setUp(self):
        self.tr = crowd(others=("t3",))
        self.emb = emb_doc(self.tr, {"t1": (ME, ME), "t2": (ME_AGAIN, ME_AGAIN), "t3": (SOMEONE, SOMEONE),
                                     "t0": (SOMEONE, SOMEONE)})

    def test_off_nothing_is_offered(self):
        frames, info = follow(self.tr, SEL, cfg(reentry_after_uncertain=False), (), self.emb)
        self.assertFalse(info["relinks"])
        self.assertEqual([a[:2] for a, f in zip(answers(frames), frames) if f["frame"] == 4], [("ABSTAIN", "IDENTITY_UNCERTAIN")])

    def test_on_the_returning_player_is_offered_from_the_last_target_frame(self):
        frames, info = follow(self.tr, SEL, cfg(reentry_after_uncertain=True), (), self.emb)
        r = info["relinks"][0]
        self.assertEqual((r["from_track"], r["to_track"], r["evidence"]["kind"], r["outcome"]),
                         ("t1", "t2", "reid", "PENDING"))
        self.assertEqual(r["lost_frame"], 3)                         # the last TARGET frame, not the last observation
        offers = [f for f in frames if f["state"] == "CANDIDATE"]
        self.assertTrue(offers and all((f["reason"], f["track_id"]) == ("REENTRY_REID", "t2") for f in offers))
        self.assertFalse(any(f["state"] == "TARGET" and f["track_id"] != "t1" for f in frames))   # never on its own
        self.assertFalse(any(f["state"] == "TARGET" for f in frames if f["frame"] >= 4))
        doc = target_document(self.tr, SEL, cfg(reentry_after_uncertain=True), ["test"], (), self.emb)
        self.assertEqual(doc["schema_version"], "2.11.0")
        validate_target(doc, self.tr, self.emb)

    def test_confirmed_offer_becomes_the_target(self):
        c = cfg(reentry_after_uncertain=True)
        r = follow(self.tr, SEL, c, (), self.emb)[1]["relinks"][0]
        act = [confirm_relink(r, r["proposed_frame"] + 1)]
        frames, _ = follow(self.tr, SEL, c, act, self.emb)
        self.assertEqual(answers(frames)[-1], ("TARGET", "TRACK_OBSERVED", "t2"))
        validate_target(target_document(self.tr, SEL, c, ["test"], act, self.emb), self.tr, self.emb)

    def test_no_predecessor_relink_from_an_uncertain_loss(self):
        tr = tracks_doc([{"t0": N, "t1": N}, {"t0": A, "t1": A}, {"t0": A, "t1": A}, {"t0": A, "t1": A},
                         {"t0": A, "t1": U}, {"t0": A, "t1": U}, {"t0": A, "t2": N}, {"t0": A, "t2": A},
                         {"t0": A, "t2": A}, {"t0": A, "t2": A}],
                        ended={6: [("t1", "LOST_EXPIRED")]}, preds={"t2": ["t1"]})
        _frames, info = follow(tr, SEL, cfg(reentry_after_uncertain=True))            # no signatures: nothing at all
        self.assertFalse(info["relinks"])

    def test_a_track_tainted_before_its_last_certain_rows_is_not_a_source(self):
        # t1: uncertain on frame 2, CERTAIN again on 3 (tainted: AFTER_UNCERTAIN), uncertain 4-5, gone. Its CERTAIN
        # crops after the first episode are not vouched for, so no offer is made from them.
        frames = [{"t0": N, "t1": N}, {"t0": A, "t1": A}, {"t0": A, "t1": U}, {"t0": A, "t1": A},
                  {"t0": A, "t1": U}, {"t0": A, "t1": U}]
        frames += [{"t0": A}] * 3 + [{"t0": A, "t2": N}] + [{"t0": A, "t2": A}] * 5
        tr = tracks_doc(frames, ended={6: [("t1", "LOST_EXPIRED")]})
        emb = emb_doc(tr, {"t1": (ME, ME), "t2": (ME_AGAIN, ME_AGAIN), "t0": (SOMEONE, SOMEONE)})
        out, info = follow(tr, SEL, cfg(reentry_after_uncertain=True), (), emb)
        self.assertFalse(info["relinks"])
        self.assertEqual([a[:2] for a, f in zip(answers(out), out) if f["frame"] == 3], [("ABSTAIN", "AFTER_UNCERTAIN")])


if __name__ == "__main__":
    unittest.main()
