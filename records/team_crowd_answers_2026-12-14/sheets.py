"""Contact sheets per cue (DEV): the rows a cue would answer, one crop per unit (track box on its frame), caption =
track, cue answer, labelled truth (NP = referee / keeper / other). Up to 40 units per cue, one per (track, stretch).

    python records/team_crowd_answers_2026-12-14/sheets.py OUT_DIR SHEET_DIR
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from spana.artifacts import read_json  # noqa: E402
from spana.teams.classifier import iter_frames  # noqa: E402
from spana.video import VideoSource  # noqa: E402

V = Path.home() / "Downloads/SPANA_fresh_clips"
H = Path.home() / "spana-unknown-v2"
SHORT = {"FRESH_02_G1_3000_midfield_buildup_passing": "F02", "FRESH_05_G2_5705_midfield_1v1_duel_backpass_keeper": "F05",
         "FRESH_07_G3_1205_midfield_passing_switch": "F07", "FRESH_08_G3_2103_attack_into_box_clearance": "F08"}
CUES = ("i", "i_novote", "i_B", "ii_K1", "ii_out_K5", "iii_K1", "iii_out_K1")


def main(o: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    U = json.load(open(o / "dev_units.json"))
    picks = defaultdict(list)
    for c in CUES:
        seen = set()
        for u in U:
            if u["label"] != "UNKNOWN" or not u["answers"].get(c):
                continue
            key = (u["clip"], u["track"], (u["diag"] or {}).get("stretch_start"))
            if key in seen:
                continue
            seen.add(key)
            picks[c].append(u)
        picks[c] = picks[c][:40]
    want = defaultdict(set)
    for c, us in picks.items():
        for u in us:
            want[u["clip"]].add(u["frame"])
    crops = {}
    for clip, frames in want.items():
        tdoc = read_json(H / "base" / f"{SHORT[clip]}.trk.json")
        rows = {fr["frame"]: {r["track_id"]: r for r in fr["tracks"]} for fr in tdoc["frames"] if fr["frame"] in frames}
        for f, img in iter_frames(VideoSource(str(V / f"{clip}.mp4")), min(frames), max(frames)):
            if f not in frames:
                continue
            for tid, r in rows[f].items():
                x1, y1, x2, y2 = (int(round(v)) for v in r["box"])
                pad = int(0.3 * (x2 - x1))
                cr = img[max(0, y1 - 4):y2 + 4, max(0, x1 - pad):x2 + pad]
                if cr.size:
                    crops[(clip, f, tid)] = cv2.resize(cr, (max(1, int(cr.shape[1] * 140 / cr.shape[0])), 140))
    for c, us in picks.items():
        cells = []
        for u in us:
            im = crops.get((u["clip"], u["frame"], u["track"]))
            if im is None:
                continue
            cell = np.full((140 + 34, 110, 3), 255, np.uint8)
            im = im[:, :110]
            cell[:140, :im.shape[1]] = im
            ok = u["truth"] == u["answers"][c]
            col = (0, 140, 0) if ok else (0, 0, 220)
            cv2.putText(cell, f"{SHORT[u['clip']]} {u['track'][-3:]} f{u['frame']}", (2, 152), cv2.FONT_HERSHEY_SIMPLEX,
                        0.33, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(cell, f"{u['answers'][c][-1]} / truth {u['truth'][-2:]}", (2, 166), cv2.FONT_HERSHEY_SIMPLEX,
                        0.33, col, 1, cv2.LINE_AA)
            cells.append(cell)
        if not cells:
            continue
        while len(cells) % 10:
            cells.append(np.full_like(cells[0], 255))
        sheet = np.vstack([np.hstack(cells[i:i + 10]) for i in range(0, len(cells), 10)])
        cv2.imwrite(str(out / f"dev_cue_{c}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser())
