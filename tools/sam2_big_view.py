"""Pictures of one review item for "SAM 2 on big crowds" (DECISIONS 2026-12-16): BEFORE (each person's own start,
outline and big letter, everyone else greyed), a strip of in-between frames, and the two AFTER pictures ("Answer 1",
"Answer 2", in the blind order of the key) with a letter only where that answer is sure. Both answers are drawn the
same way (the outline of the END detection the answer chose), so the pictures do not tell SAM 2 from the tracker.
Colours, sizes and the number of strip frames come from config/sam2_big_crowds.yaml.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from tools.sam2_big_plan import LETTERS, rgb
from tools.sam2_spike_plan import crop_of


def read_frames(video: str, first_frame: int, frames: Sequence[int]) -> Dict[int, np.ndarray]:
    """Frames of `video` (whose frame 0 is `first_frame`), read in order from the earliest one."""
    want = sorted(set(frames))
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, want[0] - first_frame)
    out, f, k = {}, want[0], 0
    while k < len(want):
        ok, img = cap.read()
        if not ok:
            raise RuntimeError(f"{video}: frame {f} could not be read")
        if f == want[k]:
            out[f] = img
            k += 1
        f += 1
    cap.release()
    return out


def colour(letter: str, cfg: dict) -> Tuple[int, int, int]:
    r, g, b = rgb(cfg["palette"][LETTERS.index(letter) % len(cfg["palette"])])
    return b, g, r


def strip_frames(job: dict, n: int) -> List[int]:
    """n job frames evenly between the earliest start and END (both left out: they are the BEFORE / AFTER)."""
    fr = job["frames"]
    if len(fr) <= 2:
        return []
    idx = np.linspace(0, len(fr) - 1, n + 2)[1:-1]
    return sorted({fr[int(round(i))] for i in idx} - {fr[0], fr[-1]})


def view_crop(item: dict, job: dict, answers: Sequence[Dict[str, Optional[dict]]], pad_h: float) -> List[int]:
    """The part of the frame shown: every person's start box and every END box either answer chose, padded."""
    end_box = dict(zip(job["end_dets"], job["end_cands"]))
    boxes = [p["box"] for p in item["people"]]
    boxes += [end_box[a["det"]] for ans in answers for a in ans.values() if a is not None]
    return crop_of(boxes, pad_h, int(job["W"]), int(job["H"]))


def _scaled(img: np.ndarray, crop: Sequence[int], width: int) -> Tuple[np.ndarray, float]:
    x0, y0, x1, y1 = crop
    s = width / float(x1 - x0)
    return cv2.resize(img[y0:y1, x0:x1], (width, max(1, int(round((y1 - y0) * s)))), interpolation=cv2.INTER_AREA), s


def marked(img: np.ndarray, crop: Sequence[int], marks: Sequence[Tuple[str, Sequence[float]]], cfg: dict) -> np.ndarray:
    """The view of `img` with everyone outside the marked boxes greyed and each mark's outline and letter drawn."""
    v, s = _scaled(img, crop, int(cfg["view_width"]))
    g = (cv2.cvtColor(cv2.cvtColor(v, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR) * float(cfg["grey_level"])).astype(np.uint8)
    out = g.copy()
    H, W = v.shape[:2]
    rects = []
    for L, b in marks:
        x0 = int(np.clip(round((b[0] - crop[0]) * s), 0, W - 1))
        y0 = int(np.clip(round((b[1] - crop[1]) * s), 0, H - 1))
        x1 = int(np.clip(round((b[2] - crop[0]) * s), x0 + 1, W))
        y1 = int(np.clip(round((b[3] - crop[1]) * s), y0 + 1, H))
        out[y0:y1, x0:x1] = v[y0:y1, x0:x1]
        rects.append((L, x0, y0, x1, y1))
    paper = rgb(cfg["paper"])[::-1]
    for L, x0, y0, x1, y1 in rects:
        c = colour(L, cfg)
        th = max(2, W // 250)
        cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), c, th)
        fs = max(0.9, (y1 - y0) / 70.0)
        (tw, tht), _ = cv2.getTextSize(L, cv2.FONT_HERSHEY_DUPLEX, fs, 3)
        tx = int(np.clip((x0 + x1 - tw) // 2, 0, W - tw))
        ty = y0 - 6 if y0 - 6 - tht >= 0 else min(H - 2, y1 + tht + 6)
        cv2.putText(out, L, (tx, ty), cv2.FONT_HERSHEY_DUPLEX, fs, paper, 8, cv2.LINE_AA)
        cv2.putText(out, L, (tx, ty), cv2.FONT_HERSHEY_DUPLEX, fs, c, 3, cv2.LINE_AA)
    return out


def item_pictures(item: dict, job: dict, answers: Sequence[Dict[str, Optional[dict]]], frames: Dict[int, np.ndarray],
                  fps: float, cfg: dict) -> dict:
    """{"before": [(seconds after the first start, letters, late letters, image)], "strip": [(seconds, image)],
    "after": [(image, letters placed, letters not placed)] in the order of `answers`, "crop": view crop}."""
    crop = view_crop(item, job, answers, float(cfg["spike"]["crop_pad_h"]))
    t0 = min(p["start"] for p in item["people"])
    before = []
    for s in sorted({p["start"] for p in item["people"]}):
        ps = [p for p in item["people"] if p["start"] == s]
        before.append((round((s - t0) / fps, 2), [p["letter"] for p in ps], [p["letter"] for p in ps if p["late"]],
                       marked(frames[s], crop, [(p["letter"], p["box"]) for p in ps], cfg)))
    strip = [(round((f - t0) / fps, 2), _scaled(frames[f], crop, int(cfg["view_width"]))[0])
             for f in strip_frames(job, int(cfg["strip_frames"]))]
    end_box = dict(zip(job["end_dets"], job["end_cands"]))
    after = []
    for ans in answers:
        placed = [L for L in ans if ans[L] is not None]
        after.append((marked(frames[item["end"]], crop, [(L, end_box[ans[L]["det"]]) for L in placed], cfg),
                      placed, [L for L in ans if ans[L] is None]))
    return {"before": before, "strip": strip, "after": after, "crop": crop, "end_s": round((item["end"] - t0) / fps, 2)}


def needed_frames(item: dict, job: dict, cfg: dict) -> List[int]:
    return sorted({p["start"] for p in item["people"]} | set(strip_frames(job, int(cfg["strip_frames"]))) | {item["end"]})


def sheet(item: dict, pics: dict, cfg: dict) -> np.ndarray:
    """One picture of the whole item (STOP 1): BEFORE row(s), the strip, then Answer 1 | Answer 2."""
    ink, paper = rgb(cfg["ink"])[::-1], rgb(cfg["paper"])[::-1]
    W = int(cfg["view_width"])

    def cap(img, text):
        bar = np.full((34, img.shape[1], 3), paper, np.uint8)
        cv2.putText(bar, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, ink, 1, cv2.LINE_AA)
        return np.vstack([bar, img])

    def row(captioned, per):
        tw = (2 * W) // per
        tiles = [cap(cv2.resize(i, (tw, int(i.shape[0] * tw / i.shape[1]))), t) for i, t in captioned]
        h = max(t.shape[0] for t in tiles)
        tiles = [np.vstack([t, np.full((h - t.shape[0], tw, 3), paper, np.uint8)]) for t in tiles]
        tiles += [np.full((h, tw, 3), paper, np.uint8)] * (-len(tiles) % per)
        lines = [np.hstack(tiles[k:k + per]) for k in range(0, len(tiles), per)]
        lines = [np.hstack([x, np.full((h, 2 * W - x.shape[1], 3), paper, np.uint8)]) for x in lines]
        return np.vstack(lines)

    before = [(img, f"BEFORE +{t:.2f}s  {' '.join(Ls)}" + (f"  (late: {' '.join(late)})" if late else ""))
              for t, Ls, late, img in pics["before"]]
    strip = [(img, f"+{t:.2f}s") for t, img in pics["strip"]]
    after = [(img, f"Answer {n}  @ +{pics['end_s']:.2f}s  not placed: {' '.join(np_) or '-'}")
             for n, (img, _p, np_) in enumerate(pics["after"], 1)]
    head = np.full((44, 2 * W, 3), paper, np.uint8)
    cv2.putText(head, f"{item['id']}  {item['kind']}  {len(item['people'])} people", (8, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, ink, 2, cv2.LINE_AA)
    parts = [head, row(before, min(3, len(before))), row(strip, len(strip)) if strip else None, row(after, 2)]
    return np.vstack([p for p in parts if p is not None])
