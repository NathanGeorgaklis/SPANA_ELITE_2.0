"""How far each ball sighting is from the nearest observed player box. Evidence for the offline ball path only
(ball_path.spare_ball, records/ball_spare_ball_v1_2026-12-03/DESIGN.md); the ball tracker never sees it."""
from __future__ import annotations

import math
from typing import List, Sequence, Tuple


def player_gaps(centers: Sequence[Tuple[float, float]], boxes: Sequence[Sequence[float]], width: int,
                height: int) -> List[float]:
    """Per centre: pixels to the nearest box [x1, y1, x2, y2] (0 inside one), capped at the picture diagonal, which
    is also the answer when there is no box ("no player anywhere in the picture")."""
    cap = math.hypot(width, height)
    return [min([cap] + [math.hypot(max(b[0] - x, 0.0, x - b[2]), max(b[1] - y, 0.0, y - b[3])) for b in boxes])
            for x, y in centers]
