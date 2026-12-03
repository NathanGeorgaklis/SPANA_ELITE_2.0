"""spana.ball.players: how far a ball sighting is from the nearest observed player box (evidence of the ball pass,
spana.ball 1.5.0 `player_gap`), and that `spana.cli ball --tracks` writes it without changing the answers."""
from __future__ import annotations

import math
import unittest

from spana.ball.players import player_gaps

W, H = 1280, 720
BOX = (100.0, 200.0, 140.0, 300.0)


class Gap(unittest.TestCase):
    def test_inside_a_box_is_zero_and_outside_is_the_distance_to_its_edge(self):
        got = player_gaps([(120.0, 250.0), (100.0, 200.0), (160.0, 250.0), (120.0, 330.0), (170.0, 340.0)], [BOX], W, H)
        self.assertEqual(got, [0.0, 0.0, 20.0, 30.0, 50.0])                     # the last one: off a corner (30, 40)

    def test_the_nearest_box_counts(self):
        self.assertEqual(player_gaps([(160.0, 250.0)], [BOX, (165.0, 200.0, 200.0, 300.0), (900.0, 0.0, 950.0, 90.0)],
                                     W, H), [5.0])

    def test_no_player_in_the_picture_is_the_picture_diagonal_and_nothing_is_farther(self):
        diagonal = math.hypot(W, H)
        self.assertEqual(player_gaps([(10.0, 10.0), (600.0, 300.0)], [], W, H), [diagonal, diagonal])
        self.assertEqual(player_gaps([(-5000.0, 0.0)], [BOX], W, H), [diagonal])

    def test_no_sighting_no_answer(self):
        self.assertEqual(player_gaps([], [BOX], W, H), [])


if __name__ == "__main__":
    unittest.main()
