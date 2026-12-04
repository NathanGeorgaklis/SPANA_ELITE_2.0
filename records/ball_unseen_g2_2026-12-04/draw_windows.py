"""Draw the labelled windows of a long run at random, BEFORE the run (record helper, no product logic).

    python records/ball_unseen_g2_2026-12-04/draw_windows.py --seed N --per-segment K --window-frames W --stride S \
        --segment NAME:FRAMES:SOURCE_START_S:FPS [--segment ...] [--exclude SOURCE_A_S:SOURCE_B_S ...]

Per segment, in the order given, with ONE random.Random(seed) for all of them: a start frame is drawn uniformly from
the frames on the stride grid that leave room for the window; a draw is thrown away when the window overlaps one
already kept in that segment or an excluded span of the source video (seconds); K are kept. Prints JSON.
"""
import argparse
import json
import random

p = argparse.ArgumentParser()
p.add_argument("--seed", type=int, required=True)
p.add_argument("--per-segment", type=int, required=True)
p.add_argument("--window-frames", type=int, required=True)
p.add_argument("--stride", type=int, required=True)
p.add_argument("--segment", action="append", required=True)
p.add_argument("--exclude", action="append", default=[])
a = p.parse_args()
rng = random.Random(a.seed)
excl = [tuple(float(x) for x in e.split(":")) for e in a.exclude]
out = {"seed": a.seed, "window_frames": a.window_frames, "stride": a.stride, "exclude_source_s": excl, "segments": []}
for spec in a.segment:
    name, n, t0, fps = spec.split(":")
    n, t0, fps = int(n), float(t0), float(fps)
    kept, thrown = [], 0
    while len(kept) < a.per_segment:
        if thrown > 10000:
            raise SystemExit(f"{name}: cannot place {a.per_segment} windows")
        s = a.stride * rng.randrange(0, (n - a.window_frames) // a.stride + 1)
        e = s + a.window_frames
        src = (t0 + s / fps, t0 + e / fps)
        if any(s < ke and ks < e for ks, ke in kept) or any(src[0] < xb and xa < src[1] for xa, xb in excl):
            thrown += 1
            continue
        kept.append((s, e))
    kept.sort()
    out["segments"].append({"name": name, "frames": n, "source_start_s": t0, "fps": fps, "thrown_away": thrown,
                            "windows": [{"start": s, "stop": e, "source_s": [round(t0 + s / fps, 2), round(t0 + e / fps, 2)]}
                                        for s, e in kept]})
print(json.dumps(out, indent=1))
