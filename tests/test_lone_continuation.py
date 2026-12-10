"""Lone continuation (tracking.lone_continuation, S3a; DECISIONS 2026-12-10, records/track_breaks_2026-12-10).

Real DEV finding: 26 of 95 track breaks were a continuing track refusing its own player's next box on torso colour,
with no other detection near; a new track was then born on that box. One body alone on two consecutive frames is
the same body, so the track keeps it as an ordinary match. Any second detection or second track nearby keeps the
earlier behaviour (fail closed). Generic synthetic scenes only."""
from __future__ import annotations

import copy
import unittest

from spana.config import config_from_dict
from spana.records import IdentityState
from tests.test_appearance_doubt_link import CHANGE, RAW, A, B, hist, ids_of, run, walker


def cfg(**tracking):
    raw = copy.deepcopy(RAW)
    raw["tracking"].update(tracking)
    return config_from_dict(raw)


ON, OFF = cfg(lone_continuation=True), cfg(lone_continuation=False)


def kinds(out):
    return [d["kind"] for ft in out for d in ft.decisions]


class LoneContinuation(unittest.TestCase):
    def test_on_by_default_and_no_threshold_of_its_own(self):
        self.assertTrue(config_from_dict(copy.deepcopy(RAW)).tracking.lone_continuation)

    def test_off_reproduces_the_break(self):
        _, out = run(OFF, [walker(100, 3, lambda f: A if f < CHANGE else B)], 40)
        self.assertNotEqual(ids_of(out)[CHANGE - 1], ids_of(out)[CHANGE])
        self.assertNotIn("lone_continuation", kinds(out))

    def test_alone_player_keeps_its_track_and_its_identity_state(self):
        _, out = run(ON, [walker(100, 3, lambda f: A if f < CHANGE else B)], 70)
        self.assertEqual(len(set.union(*ids_of(out))), 1)                    # one track throughout
        self.assertIn("lone_continuation", [d["kind"] for d in out[CHANGE].decisions])
        self.assertNotIn("lone_continuation", kinds(out[-10:]))              # the appearance has followed the body
        for ft in out[CHANGE:]:
            o = ft.tracks[0]
            self.assertEqual(o.identity, IdentityState.CERTAIN)              # not flagged, nothing to doubt
            self.assertFalse(o.identity_doubt)
            self.assertEqual(o.uncertain_episodes, 0)

    def test_a_second_detection_on_the_box_keeps_the_veto(self):
        # another box overlapping the player's box on the change frame: not alone, so the colour veto stands
        other = lambda f: ((100 + 3 * f + 20.0, 400.0, 100 + 3 * f + 80.0, 550.0), hist(4)) if f >= CHANGE - 2 else None  # noqa: E731
        _, out = run(ON, [walker(100, 3, lambda f: A if f < CHANGE else B), other], 30)
        self.assertNotIn("lone_continuation", kinds(out))

    def test_a_second_detection_on_the_previous_frame_keeps_the_veto(self):
        # alone now, but overlapped on the frame before: the body under the box may have changed
        other = lambda f: ((100 + 3 * f + 20.0, 400.0, 100 + 3 * f + 80.0, 550.0), hist(4)) if f == CHANGE - 1 else None  # noqa: E731
        _, out = run(ON, [walker(100, 3, lambda f: A if f < CHANGE else B), other], 30)
        self.assertNotIn("lone_continuation", [d["kind"] for d in out[CHANGE].decisions])

    def test_a_hidden_track_that_gates_the_box_keeps_the_veto(self):
        # a second player disappears next to the walker; while its hidden track still gates the walker's box,
        # a colour change of the walker is not continued
        near = lambda f: ((100 + 3 * f + 30.0, 400.0, 100 + 3 * f + 90.0, 550.0), hist(4)) if f < CHANGE - 1 else None  # noqa: E731
        trk, out = run(ON, [walker(100, 3, lambda f: A if f < CHANGE else B), near], 30)
        self.assertGreaterEqual(len(set.union(*ids_of(out[:CHANGE - 1]))), 2)   # both were tracked
        self.assertNotIn("lone_continuation", [d["kind"] for d in out[CHANGE].decisions])

    def test_a_jump_away_from_the_prediction_is_not_continued(self):
        # the only detection lies far from the predicted box (IoU below appearance_doubt_min_iou or outside the gate)
        def jumper(f):
            x = 100 + 3 * f + (0 if f < CHANGE else 55)
            return (x, 400.0, x + 60.0, 550.0), (A if f < CHANGE else B)
        _, out = run(ON, [jumper], 30)
        self.assertNotIn("lone_continuation", kinds(out))


if __name__ == "__main__":
    unittest.main()
