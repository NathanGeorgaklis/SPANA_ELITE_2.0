"""Contact sheets of Part A (for Nathan's eye), from read.py's crops and evaluate.py's output:

  sheets/<match>_hard_looks.jpg   per team, up to 36 crops of decided players' frames farther than outlier_distance
                                  from their own team's centre (the crops read.py kept: every 8th decided frame)
  sheets/<match>_new_answers.jpg  one crop per segment any variant answers (variant, answer, labelled truth)
  sheets/demo_*.jpg               the same on the demo piece (no truth)

    python records/team_kit_looks_2026-12-15/sheets.py READ_DIR OUT_SHEETS_DIR
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as E  # noqa: E402

W, H = 96, 160


def cell(img, text):
    c = np.full((H + 16, W, 3), 255, np.uint8)
    if img is not None:
        s = H / img.shape[0]
        im = cv2.resize(img, (max(1, int(img.shape[1] * s)), H))[:, :W]
        c[:H, :im.shape[1]] = im
    for i, line in enumerate(text.split("\n")[:2]):
        cv2.putText(c, line, (2, H + 7 + 8 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.26, (0, 0, 0), 1, cv2.LINE_AA)
    return c


def grid(cells, per_row=12):
    if not cells:
        return None
    while len(cells) % per_row:
        cells.append(np.full_like(cells[0], 255))
    return np.vstack([np.hstack(cells[i:i + per_row]) for i in range(0, len(cells), per_row)])


def band_title(text, width):
    t = np.full((22, width, 3), 235, np.uint8)
    cv2.putText(t, text, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return t


def sheets(name, segs, centres, crops, ev, out):
    parts = []
    for ti, team in enumerate(E.TEAMS):
        cs = []
        for s in segs:
            if not E.decided(s) or s["label"] != team:
                continue
            for e in s["evidence"]:
                k = ((s["clip"], s["frame"], s["track"]), e["frame"])
                if k in crops and E.dist(e["today"], centres[ti]) > E.R:
                    cs.append(cell(crops[k], f"{s['clip'][:8]} {s['track']}\nf{e['frame']} d{E.dist(e['today'], centres[ti]):.2f}"))
        g = grid(cs[:36])
        if g is not None:
            parts += [band_title(f"{name} {team}: decided players' frames outside outlier_distance ({len(cs)} kept crops)",
                                 g.shape[1]), g]
    if parts:
        cv2.imwrite(str(out / f"{name}_hard_looks.jpg"), np.vstack(parts))
    seen, cs = {}, []
    for v, x in ev["variants"].items():
        for a in x["answers"]:
            key = (a["clip"], a["frame"], a["track"])
            seen.setdefault(key, []).append(f"{v}:{a['answer'][-1]}")
    for key, tags in seen.items():
        s = next(s for s in segs if (s["clip"], s["frame"], s["track"]) == key)
        evf = [e["frame"] for e in s["evidence"]]
        img = next((crops[(key, f)] for f in [evf[len(evf) // 2]] + evf if (key, f) in crops), None)
        truth = s["truth"] or "?"
        cs.append(cell(img, f"{key[0][:8]} {key[2]} t:{truth[-1] if truth != '?' else '?'}\n{' '.join(tags)}"))
    g = grid(cs, 8)
    if g is not None:
        cv2.imwrite(str(out / f"{name}_new_answers.jpg"), np.vstack([band_title(
            f"{name}: every segment a variant answers (variant:team; t = labelled team)", g.shape[1]), g]))


def main(read: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    # pickles: this record's own outputs (read.py)
    if (read / "dev_read.pkl").exists():
        res = pickle.load(open(read / "dev_read.pkl", "rb"))
        ev = json.load(open(read.parent / "dev_eval.json"))
        for match, m in res.items():
            crops = pickle.load(open(read / f"{match}_crops.pkl", "rb"))
            sheets(match, m["segments"], [np.asarray(c) for c in m["centres"]], crops, ev[match], out)
    if (read / "demo_read.pkl").exists():
        m = pickle.load(open(read / "demo_read.pkl", "rb"))
        crops = pickle.load(open(read / "demo_crops.pkl", "rb"))
        ev = json.load(open(read.parent / "demo_eval.json"))
        sheets("demo", m["segments"], [np.asarray(c) for c in m["centres"]], crops, ev, out)


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser())
