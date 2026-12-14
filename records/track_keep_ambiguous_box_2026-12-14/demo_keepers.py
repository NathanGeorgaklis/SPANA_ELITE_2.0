"""Demo half (looking only, DECISIONS 2026-12-14 bar point 4): keeper slots and keeper sides with both rules off against
one cell. Track ids differ between the two re-trackings, so slots are compared by the frames each slot HOLDS per piece
(and the held box), the side decision per slot and the keeper-sides changes (label per piece and frame).
Writes the differences and, for every differing HELD run, a crop pair (off | cell) on its middle frame for the eye.

    python records/track_keep_ambiguous_box_2026-12-14/demo_keepers.py OFF_DIR CELL_DIR OUT.json SHEET.jpg
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def held(k: dict) -> dict:
    out = defaultdict(set)
    for s in k["slots"]:
        for x in s["timeline"]:
            if x["state"] == "HELD":
                out[(s["slot"], x["piece"])].update((f, x["track_id"]) for f in range(x["frame"], x["frame_end"] + 1))
    return out


def sides(log: Path) -> str:
    return log.read_text().strip().splitlines()[-1] if log.exists() else ""


def label_changes(ch: dict) -> dict:
    out = defaultdict(int)
    for c in ch["changes"]:
        out[(c["clip"], str(c["slot"]), c["before"], c["after"])] += c["frame_end"] - c["frame"] + 1 \
            if "frame_end" in c else 1
    return out


def box_of(tdoc: dict, frame: int, tid: str):
    for fr in tdoc["frames"]:
        if fr["frame"] == frame:
            for r in fr["tracks"]:
                if r["track_id"] == tid:
                    return r["box"]
    return None


def main(a: Path, b: Path, out: Path, sheet: Path) -> None:
    ka, kb = json.load(open(a / "keepers.json")), json.load(open(b / "keepers.json"))
    ha, hb = held(ka), held(kb)
    diff = []
    for key in sorted(set(ha) | set(hb)):
        fa, fb = {f for f, _ in ha.get(key, ())}, {f for f, _ in hb.get(key, ())}
        if fa != fb:
            only_a, only_b = sorted(fa - fb), sorted(fb - fa)
            diff.append({"slot": key[0], "piece": key[1], "held_off": len(fa), "held_cell": len(fb),
                         "only_off": [only_a[0], only_a[-1], len(only_a)] if only_a else None,
                         "only_cell": [only_b[0], only_b[-1], len(only_b)] if only_b else None})
    ca, cb = json.load(open(a / "changes.json")), json.load(open(b / "changes.json"))
    la, lb = label_changes(ca), label_changes(cb)
    res = {"status": (ka["status"], kb["status"]), "reason": (ka["reason"], kb["reason"]),
           "sides_log": (sides(a / "sides.log"), sides(b / "sides.log")),
           "slot_blocks_equal_apart_from_hash": {k: v for k, v in ca["keeper_slots"].items() if k != "keepers_sha256"}
           == {k: v for k, v in cb["keeper_slots"].items() if k != "keepers_sha256"},
           "slot_block_off": ca["keeper_slots"], "slot_block_cell": cb["keeper_slots"],
           "held_frames": {"off": sum(len(v) for v in ha.values()), "cell": sum(len(v) for v in hb.values())},
           "held_differences": diff,
           "keeper_side_changes": {"off": len(ca["changes"]), "cell": len(cb["changes"])},
           "keeper_side_label_frames_differ": sorted(
               [list(k) + [la.get(k, 0), lb.get(k, 0)] for k in set(la) | set(lb) if la.get(k, 0) != lb.get(k, 0)])}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("slot_block_off", "slot_block_cell")}, indent=1)[:4000])
    # crop pairs for the eye: the middle frame of each differing run, the box each run's slot holds (or none)
    cells = []
    for d in diff[:24]:
        for which in ("only_off", "only_cell"):
            if not d[which]:
                continue
            f = (d[which][0] + d[which][1]) // 2
            pair = []
            for root, hmap in ((a, ha), (b, hb)):
                tid = next((t for g, t in hmap.get((d["slot"], d["piece"]), ()) if g == f), None)
                cap = cv2.VideoCapture(str(root / "h264" / f"{d['piece']}.mp4"))
                cap.set(cv2.CAP_PROP_POS_FRAMES, f)
                ok, img = cap.read()
                cell = np.full((160, 120, 3), 255, np.uint8)
                if ok and tid:
                    bx = box_of(json.load(open(root / "tracks" / f"{d['piece']}.tracks.json")), f, tid)
                    if bx:
                        x1, y1, x2, y2 = (int(round(v)) for v in bx)
                        cr = img[max(0, y1 - 10):y2 + 10, max(0, x1 - 20):x2 + 20]
                        if cr.size:
                            cr = cv2.resize(cr, (max(1, int(cr.shape[1] * 140 / cr.shape[0])), 140))[:, :120]
                            cell[:140, :cr.shape[1]] = cr
                cv2.putText(cell, f"{d['slot']} {d['piece'][-5:]} f{f}" if root == a else (tid or "none"),
                            (2, 154), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 0, 0), 1, cv2.LINE_AA)
                pair.append(cell)
            cells.append(np.hstack(pair + [np.full((160, 8, 3), 200, np.uint8)]))
    if cells:
        while len(cells) % 4:
            cells.append(np.full_like(cells[0], 255))
        cv2.imwrite(str(sheet), np.vstack([np.hstack(cells[i:i + 4]) for i in range(0, len(cells), 4)]))




def gains_sheet(a: Path, b: Path, sheet: Path, per: int = 6) -> dict:
    """Keeper-side label frames the cell gives and both-off does not (per piece and slot): `per` sampled crops each of
    the cell's labelled box, for the eye (is it the keeper?). `python ... gains OFF_DIR CELL_DIR SHEET.jpg`"""
    def frames(ch):
        out = defaultdict(dict)
        for c in ch["changes"]:
            for f in range(c["frame"], c["frame_end"] + 1):
                out[(c["clip"], str(c["slot"]), c["after"])][f] = c["track_id"]
        return out
    fa, fb = frames(json.load(open(a / "changes.json"))), frames(json.load(open(b / "changes.json")))
    cells, res = [], {}
    for key in sorted(fb):
        only = sorted(set(fb[key]) - set(fa.get(key, {})))
        res["/".join(key)] = len(only)
        if not only:
            continue
        tdoc = json.load(open(b / "tracks" / f"{key[0]}.tracks.json"))
        cap = cv2.VideoCapture(str(b / "h264" / f"{key[0]}.mp4"))
        for f in only[:: max(1, len(only) // per)][:per]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, img = cap.read()
            cell = np.full((160, 110, 3), 255, np.uint8)
            bx = box_of(tdoc, f, fb[key][f]) if ok else None
            if bx:
                x1, y1, x2, y2 = (int(round(v)) for v in bx)
                cr = img[max(0, y1 - 6):y2 + 6, max(0, x1 - 12):x2 + 12]
                if cr.size:
                    cr = cv2.resize(cr, (max(1, int(cr.shape[1] * 140 / cr.shape[0])), 140))[:, :110]
                    cell[:140, :cr.shape[1]] = cr
            cv2.putText(cell, f"{key[0][-5:]} {key[1]} {key[2]} f{f}", (2, 154), cv2.FONT_HERSHEY_SIMPLEX, 0.3,
                        (0, 0, 0), 1, cv2.LINE_AA)
            cells.append(cell)
    if cells:
        while len(cells) % 12:
            cells.append(np.full_like(cells[0], 255))
        cv2.imwrite(str(sheet), np.vstack([np.hstack(cells[i:i + 12]) for i in range(0, len(cells), 12)]))
    print(res)
    return res


if __name__ == "__main__":
    if sys.argv[1] == "gains":
        gains_sheet(*(Path(x).expanduser() for x in sys.argv[2:5]))
    else:
        main(*(Path(x).expanduser() for x in sys.argv[1:5]))
