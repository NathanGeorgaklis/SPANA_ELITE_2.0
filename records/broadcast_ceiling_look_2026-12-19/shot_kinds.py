"""Step 1b: shots, their kind, and the unbroken main-camera stretches, from cut_pass.py and kind_pass.py.

Pure rules (tests/test_broadcast_look.py), every number from look.yaml `shot_kinds`:
  * a CUT is the existing detector's answer (camera status CUT), nothing else;
  * a frame is MAIN when grass >= main_min_grass and the tallest thing on the grass <= main_max_tallest_h;
    a run of the other kind shorter than kind_min_run_s between two runs of one kind takes their kind;
  * a WIPE frame is nearer than wipe_max_distance to the wipe picture named in the manifest; wipe frames closer than
    wipe_event_gap_s are one wipe; two wipes at most replay_max_s apart are one REPLAY block (wipes included), taken
    in order: a wipe with no partner in time is left alone;
  * frame kind: REPLAY inside a block, else WIPE, else MAIN, else OTHER (close-up, another camera, crowd, graphic);
  * a main-camera stretch is a longest run of MAIN frames with no CUT inside (a CUT frame starts a new stretch).
Limits are stated in RECORD.md: a cut the detector misses between two wide views stays inside a stretch.
"""
import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent


def smooth_runs(flags: Sequence[bool], min_run: int) -> np.ndarray:
    """Runs shorter than min_run frames that lie between two runs take the neighbours' value (ends are kept)."""
    f = np.asarray(flags, dtype=bool).copy()
    if len(f) == 0 or min_run <= 1:
        return f
    edges = np.flatnonzero(np.diff(f.astype(np.int8))) + 1
    starts = np.concatenate([[0], edges])
    ends = np.concatenate([edges, [len(f)]])
    for k in range(1, len(starts) - 1):
        if ends[k] - starts[k] < min_run:
            f[starts[k]:ends[k]] = not f[starts[k]]
    return f


def bhattacharyya(h: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """OpenCV HISTCMP_BHATTACHARYYA for L1-normalised histograms: sqrt(1 - sum(sqrt(h * ref)))."""
    bc = np.sqrt(np.clip(h, 0, None) * np.clip(ref, 0, None)).sum(axis=-1)
    return np.sqrt(np.clip(1.0 - bc, 0.0, 1.0))


def wipe_events(is_wipe: Sequence[bool], gap: int) -> List[Tuple[int, int]]:
    idx = np.flatnonzero(np.asarray(is_wipe, dtype=bool))
    ev: List[List[int]] = []
    for i in idx:
        if ev and i - ev[-1][1] <= gap:
            ev[-1][1] = int(i)
        else:
            ev.append([int(i), int(i)])
    return [(a, b) for a, b in ev]


def replay_blocks(events: Sequence[Tuple[int, int]], max_frames: int) -> List[Tuple[int, int]]:
    out, k = [], 0
    while k + 1 < len(events):
        if events[k + 1][0] - events[k][1] <= max_frames:
            out.append((events[k][0], events[k + 1][1]))
            k += 2
        else:
            k += 1
    return out


def frame_kinds(grass, tallest, wipe_dist, cut, fps: float, sk: Dict) -> Tuple[np.ndarray, List, List]:
    main = smooth_runs((np.asarray(grass) >= sk["main_min_grass"]) & (np.asarray(tallest) <= sk["main_max_tallest_h"]),
                       max(1, int(round(sk["kind_min_run_s"] * fps))))
    is_wipe = np.asarray(wipe_dist) < sk["wipe_max_distance"]
    ev = wipe_events(is_wipe, max(1, int(round(sk["wipe_event_gap_s"] * fps))))
    blocks = replay_blocks(ev, int(round(sk["replay_max_s"] * fps)))
    kind = np.where(main, "MAIN", "OTHER").astype(object)
    kind[is_wipe] = "WIPE"
    for a, b in blocks:
        kind[a:b + 1] = "REPLAY"
    return kind, ev, blocks


def main_stretches(kind: Sequence[str], cut: Sequence[bool]) -> List[Tuple[int, int]]:
    """[first, last] frame of every longest MAIN run with no CUT inside."""
    out, start = [], None
    for i, k in enumerate(kind):
        if k == "MAIN" and start is not None and cut[i]:
            out.append((start, i - 1))
            start = i
        elif k == "MAIN" and start is None:
            start = i
        elif k != "MAIN" and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(kind) - 1))
    return out


def summary(kind, cut, fps: float, first: int, last: int) -> Dict:
    k, c = np.asarray(kind[first:last + 1]), np.asarray(cut[first:last + 1])
    st = [(a + first, b + first) for a, b in main_stretches(list(k), list(c))]
    ln = np.array([(b - a + 1) / fps for a, b in st]) if st else np.zeros(0)
    order = np.argsort(-ln)[:10]
    n = len(k)
    return {"first_frame": int(first), "last_frame": int(last), "seconds": round(n / fps, 1), "cuts": int(c.sum()),
            "share": {x: round(float((k == x).sum()) / n, 4) for x in ("MAIN", "OTHER", "REPLAY", "WIPE")},
            "main_stretches": len(st), "main_stretch_median_s": round(float(np.median(ln)), 2) if len(ln) else None,
            "main_stretch_mean_s": round(float(ln.mean()), 2) if len(ln) else None,
            "main_stretches_10s_or_more": int((ln >= 10).sum()), "main_stretches_30s_or_more": int((ln >= 30).sum()),
            "ten_longest": [{"first_frame": int(st[i][0]), "last_frame": int(st[i][1]), "seconds": round(float(ln[i]), 1)}
                            for i in order]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(HERE / "manifest.json"))
    a = ap.parse_args()
    look = yaml.safe_load((HERE / "look.yaml").read_text())
    sk = look["shot_kinds"]
    man = json.loads(Path(a.manifest).read_text())
    d = Path(look["out_dir"]).expanduser() / "cuts"
    meta = json.loads((d / "meta.json").read_text())
    fps = float(meta["fps"])
    z, q = np.load(d / "frames.npz"), np.load(d / "kinds.npz")
    cut = z["status"] == meta["status_codes"]["CUT"]
    hist = q["hist"].astype(np.float32)
    dist = bhattacharyya(hist, hist[int(man["wipe_frame"])])
    kind, ev, blocks = frame_kinds(q["grass"], q["tallest"], dist, cut, fps, sk)
    n = len(kind)
    shots = np.diff(np.concatenate([[0], np.flatnonzero(cut), [n]])) / fps
    res = {"video_sha256": meta["video_sha256"], "fps": fps, "frames": n,
           "cut_detector": {"cuts": int(cut.sum()), "shots": len(shots), "shot_median_s": round(float(np.median(shots)), 2),
                            "shot_longest_s": round(float(shots.max()), 1),
                            "camera_unknown_frames": int((z["status"] == meta["status_codes"]["UNKNOWN"]).sum()),
                            "pairs_just_below_threshold_0.40_to_0.55": int(((z["hist"] >= 0.40) & (z["hist"] < 0.55)).sum())},
           "wipes": len(ev), "replay_blocks": len(blocks),
           "whole_file": summary(kind, cut, fps, 0, n - 1),
           "first_half": summary(kind, cut, fps, int(man["first_half"]["first_frame"]), int(man["first_half"]["last_frame"]))}
    (HERE / "shots_summary.json").write_text(json.dumps(res, indent=1) + "\n")
    np.savez_compressed(d / "kind_per_frame.npz", kind=np.array(kind, dtype="U6"), wipe_dist=dist.astype(np.float32),
                        blocks=np.array(blocks, dtype=np.int64).reshape(-1, 2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
