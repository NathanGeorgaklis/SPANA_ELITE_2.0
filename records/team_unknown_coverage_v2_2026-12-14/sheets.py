"""Contact sheets of sample crops per UNKNOWN group (for looking by eye; not a measurement).

    python records/team_unknown_coverage_v2_2026-12-14/sheets.py demo ROWS.pkl VIDEO TRACKS OUT_DIR
    python records/team_unknown_coverage_v2_2026-12-14/sheets.py dev  DEV_UNITS.json OUT_DIR

Per group: at most PER_GROUP crops, at most one per track (spread over the tracks of the group), deterministic
(every k-th track in sorted order). Caption: track, frame, and on DEV the labelled side.
"""
from __future__ import annotations

import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from spana.artifacts import read_json  # noqa: E402
from spana.video import VideoSource  # noqa: E402

PER_GROUP, CW, CH, COLS = 30, 96, 192, 10
V = Path.home() / "Downloads/SPANA_fresh_clips"
TRK = Path.home() / "spana-unknown-v2/base"
SHORT = {"FRESH_02_G1_3000_midfield_buildup_passing": "F02", "FRESH_05_G2_5705_midfield_1v1_duel_backpass_keeper": "F05",
         "FRESH_07_G3_1205_midfield_passing_switch": "F07", "FRESH_08_G3_2103_attack_into_box_clearance": "F08"}


def pick(items, key):
    """One item per track (the middle one), then every k-th track, at most PER_GROUP."""
    by = defaultdict(list)
    for it in items:
        by[key(it)].append(it)
    tracks = sorted(by)
    step = max(1, len(tracks) // PER_GROUP)
    return [sorted(by[t])[len(by[t]) // 2] for t in tracks[::step][:PER_GROUP]]


def crop(img, box, caption):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    bw, bh = x2 - x1, y2 - y1
    x1, x2 = max(0, x1 - bw // 4), min(w, x2 + bw // 4)
    y1, y2 = max(0, y1 - bh // 8), min(h, y2 + bh // 8)
    c = img[y1:y2, x1:x2] if x2 > x1 and y2 > y1 else np.zeros((CH, CW, 3), np.uint8)
    s = min(CW / c.shape[1], (CH - 14) / c.shape[0])
    c = cv2.resize(c, (max(1, int(c.shape[1] * s)), max(1, int(c.shape[0] * s))))
    tile = np.full((CH, CW, 3), 40, np.uint8)
    tile[:c.shape[0], :c.shape[1]] = c
    cv2.putText(tile, caption, (2, CH - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def write_sheet(tiles, title, path):
    rows = [tiles[i:i + COLS] for i in range(0, len(tiles), COLS)] or [[]]
    canvas = np.full((24 + CH * len(rows), CW * COLS, 3), 20, np.uint8)
    cv2.putText(canvas, title, (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    for r, row in enumerate(rows):
        for c, t in enumerate(row):
            canvas[24 + r * CH:24 + (r + 1) * CH, c * CW:(c + 1) * CW] = t
    cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 85])


def grab(video_path, tracks_doc, wanted):
    """{(frame, track): (image crop source, box)} for the wanted (frame, track) pairs."""
    rows = {fr["frame"]: {r["track_id"]: r["box"] for r in fr["tracks"]} for fr in tracks_doc["frames"]}
    frames = sorted({f for f, _ in wanted})
    out = {}
    v = VideoSource(str(video_path))
    for i, _t, img in v.frames(frames[0], frames[-1] + 1):
        for f, tid in wanted:
            if f == i:
                out[(f, tid)] = (img, rows[f][tid])
    return out


def demo(rows_pkl, video, tracks, out):
    rows = pickle.load(open(rows_pkl, "rb"))       # our own cache from diagnose.py
    tdoc = read_json(tracks)
    by = defaultdict(list)
    for f, tid, g in rows:
        by[g].append((f, tid))
    chosen = {g: pick(v, key=lambda x: x[1]) for g, v in by.items() if g != "answered"}
    got = grab(video, tdoc, {x for v in chosen.values() for x in v})
    for g, items in sorted(chosen.items()):
        tiles = [crop(*got[x], f"{x[1].lstrip('T0')} f{x[0]}") for x in items]
        write_sheet(tiles, f"demo group {g}: {len(by[g])} track-frames, {len({t for _, t in by[g]})} tracks "
                           f"(one crop per track shown)", out / f"demo_{g}.jpg")


def dev(units_json, out):
    units = json.load(open(units_json))
    by = defaultdict(list)
    for u in units:
        if u["group"] != "answered":
            by[(u["clip"], u["group"])].append((u["frame"], u["track"], u["side"]))
    for clip, c in SHORT.items():
        tdoc = read_json(TRK / f"{c}.trk.json")
        chosen = {g: pick(v, key=lambda x: x[1]) for (cl, g), v in by.items() if cl == clip}
        if not chosen:
            continue
        got = grab(V / f"{clip}.mp4", tdoc, {(f, t) for v in chosen.values() for f, t, _s in v})
        for g, items in sorted(chosen.items()):
            tiles = [crop(*got[(f, t)], f"{t.lstrip('T0')} f{f} {s}") for f, t, s in items]
            write_sheet(tiles, f"{c} group {g}: {len(by[(clip, g)])} units (labelled side shown)",
                        out / f"dev_{c}_{g}.jpg")


if __name__ == "__main__":
    o = Path(sys.argv[-1]).expanduser()
    o.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "demo":
        demo(*[Path(x).expanduser() for x in sys.argv[2:5]], o)
    else:
        dev(Path(sys.argv[2]).expanduser(), o)
