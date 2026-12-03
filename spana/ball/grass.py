"""Is a ball sighting on the grass. Evidence written by the ball pass (spana.ball 1.4.0, `on_grass` per sighting)
for the offline ball path's rule "off the grass AND still" (spana.ball.path, ball_path.off_pitch_static).

Never an online gate and never a detection filter: a real ball in the air is off the mask. The mask is the HSV grass
mask of spana.dataset.prefilter (range, close, component filter, convex hull, dilate) with the `ball_grass` config
section; all sizes are fractions of the frame, nothing is specific to a venue or camera.
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np

from ..config import BallGrassConfig
from ..dataset.prefilter import grass_mask


def point_on_mask(mask: np.ndarray, x: float, y: float) -> bool:
    """The mask at the pixel holding (x, y), clamped to the picture."""
    h, w = mask.shape
    return bool(mask[min(h - 1, max(0, int(y))), min(w - 1, max(0, int(x)))])


def centers_on_grass(frame_bgr: np.ndarray, centers: Sequence[Sequence[float]], g: BallGrassConfig) -> List[bool]:
    """Per centre (x, y) in source pixels: does it lie on the frame's grass mask. No mask is built without centres."""
    if not centers:
        return []
    mask = grass_mask(frame_bgr, g)
    return [point_on_mask(mask, c[0], c[1]) for c in centers]
