"""Draw clip start times at random, BEFORE anything is cut (record helper, no product logic).

    python records/ball_unseen_g2_random_v2_2026-12-07/draw_clips.py

One random.Random(SEED). A whole-second start is drawn uniformly from the pool; a draw is thrown away when the clip
overlaps an excluded span or a clip already kept; N are kept. Prints JSON.
"""
import json
import random

SEED, N, CLIP_S = 2026120702, 12, 13
POOL = (96, 2700)                                   # stream seconds of the source; the clip must end inside
EXCLUDE = [(190, 213), (242, 265), (521, 544), (1110, 1200), (1410, 1515), (2057, 2080), (2243, 2340),   # as on 2026-12-06
           (376, 399), (1201, 1224), (1517, 1540), (1680, 1703), (1951, 1974), (2526, 2549)]   # the six clips of that draw, 5 s either side
rng = random.Random(SEED)
kept, thrown = [], []
while len(kept) < N:
    s = rng.randrange(POOL[0], POOL[1] - CLIP_S + 1)
    if any(s < b and a < s + CLIP_S for a, b in EXCLUDE + [(k, k + CLIP_S) for k in kept]):
        thrown.append(s)
        continue
    kept.append(s)
print(json.dumps({"seed": SEED, "clip_s": CLIP_S, "pool_s": POOL, "exclude_s": EXCLUDE, "drawn_order": kept,
                  "thrown_away": thrown, "clips": sorted(kept)}, indent=1))
