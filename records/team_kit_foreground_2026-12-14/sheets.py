"""Contact sheets of Part A: one crop per segment (its middle evidence frame), torso band outlined in yellow, the band
pixels the bg reading removes painted magenta. Caption: track, truth (DEV labels) / proxy, today's and the bg
reading's distance to the nearer kit, background share of the band.

    python records/team_kit_foreground_2026-12-14/sheets.py OUT_DIR SHEET_DIR
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np


def caption(rec):
    t, b = rec["today"], rec["bg"]
    dt = None if t["dA"] is None else min(t["dA"], t["dB"])
    db = None if b["dA"] is None else min(b["dA"], b["dB"])
    f = lambda x: "-" if x is None else f"{x:.2f}"   # noqa: E731
    return [f"{rec['track'][-4:]} {rec['truth'] or '?'}", f"d {f(dt)}>{f(db)} bg{rec['stats']['bg_share'] or 0:.2f}",
            f"{rec['bg']['answer'][:8]}"]


def sheet(items, path, cols=10):
    if not items:
        return
    cells = []
    for img, cap in items:
        cell = np.full((160 + 46, 130, 3), 255, np.uint8)
        im = img[:, :130] if img.shape[1] > 130 else img
        cell[:160, :im.shape[1]] = im
        for k, line in enumerate(cap):
            cv2.putText(cell, line, (2, 174 + 14 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 0), 1, cv2.LINE_AA)
        cells.append(cell)
    while len(cells) % cols:
        cells.append(np.full_like(cells[0], 255))
    rows = [np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)]
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main(o: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    dev = json.load(open(o / "dev_segments.json"))
    for match, m in dev.items():
        crops = pickle.load(open(o / f"{match}_crops.pkl", "rb"))
        e, npl = [], []
        for rec in m["segments"]:
            k = (rec["clip"], rec["track"], rec["frame"])
            if k not in crops or not rec["units"]:
                continue
            if rec["truth"] == "NP":
                npl.append((rec, crops[k]))
            elif rec["kind"] == "outlier_unknown":
                e.append((rec, crops[k]))
        e.sort(key=lambda x: -x[0]["units"])
        sheet([(c, caption(r)) for r, c in e[:40]], out / f"dev_{match}_e.jpg")
        sheet([(c, caption(r)) for r, c in npl], out / f"dev_{match}_nonplayers.jpg")
    if (o / "demo_segments.json").exists():
        d = json.load(open(o / "demo_segments.json"))
        crops = pickle.load(open(o / "demo_crops.pkl", "rb"))
        e = [(r, crops[(r["clip"], r["track"], r["frame"])]) for r in d["segments"]
             if (r["clip"], r["track"], r["frame"]) in crops]
        oe = sorted([x for x in e if x[0]["kind"] == "outlier_unknown"], key=lambda x: -x[0]["observed_rows"])
        sheet([(c, caption(r)) for r, c in oe[:60]], out / "demo_e.jpg")
        ks = [x for x in e if x[0]["kind"] in ("keeper_slot", "role")]
        sheet([(c, caption(r)) for r, c in ks[:60]], out / "demo_keepers_roles.jpg")


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser())
