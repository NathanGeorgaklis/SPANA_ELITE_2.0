"""Contact sheets of a spana.teams document for a person to check (not an input to any layer, not a measurement).

    python -m tools.team_review_sheet --video V.mp4 --tracks T.json --teams TEAMS.json --clip NAME \
        --out-dir DIR [--config config/team_review.yaml] [--groups G1,G2,...]

One sheet (or several pages) per group of track-frames, read with `spana.teams.classifier.label_at`:
- a decided label (GK_A, GK_B, REFEREE_OTHER, TEAM_A, TEAM_B, ...): one row per segment;
- UNKNOWN by reason (COLOUR_OUTLIER, LOW_VOTE_SHARE, TOO_FEW_CLEAN_FRAMES, ...): one row per segment.
  TOO_FEW_CLEAN_FRAMES is split into `_SHORT` (the segment is shorter than `team.min_segment_s`) and `_CLEAN_RULE`
  (long enough, but too few clean samples);
- OUTSIDE_SEGMENT (no segment holds the frame): split into `_UNCONFIRMED` and `_UNCERTAIN` (confirmed track, identity
  not CERTAIN); crops sampled evenly over all such observed track-frames, one grid.
Every crop is an OBSERVED box of the track. A row shows `crops_per_row` crops spread evenly over the segment's
observed frames, with the track id, frames, label / reason, colour distances and detector role hint. Groups with
more than `max_rows_per_group` segments are sampled evenly (the sheet says how many of how many).
Default groups: everything except TEAM_A / TEAM_B; a group with nothing in it gets no sheet. Writes DIR/<clip>_<group>_<page>.jpg and DIR/<clip>_summary.json
(observed track-frames per group). Never overwrites.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import yaml

from spana.artifacts import refuse_existing, write_json_atomic
from spana.config import load_config

_CFG_KEYS = ("schema_version", "crops_per_row", "max_rows_per_group", "frame_samples", "thumb_height_px",
             "cell_width_px", "label_width_px", "rows_per_page", "grid_columns", "crop_pad_frac")
_TEAMS = ("TEAM_A", "TEAM_B")
WHITE, BLACK = (255, 255, 255), (0, 0, 0)


def load_cfg(path: str) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    if not isinstance(cfg, dict) or set(cfg) != set(_CFG_KEYS):
        raise SystemExit(f"{path}: expected exactly the keys {sorted(_CFG_KEYS)}")
    return cfg


def spread(xs: List, k: int) -> List:
    if len(xs) <= k:
        return list(xs)
    return [xs[round(i * (len(xs) - 1) / (k - 1))] for i in range(k)] if k > 1 else [xs[len(xs) // 2]]


def group_of(seg: dict, fps: float, min_segment_s: float) -> str:
    if seg["label"] != "UNKNOWN":
        return seg["label"]
    reason = seg["reasons"][0]
    if reason == "TOO_FEW_CLEAN_FRAMES":
        short = (seg["frame_end"] - seg["frame"]) / fps < min_segment_s
        return reason + ("_SHORT" if short else "_CLEAN_RULE")
    return reason


def collect(tracks: dict, teams: dict, clip: str, min_segment_s: float):
    """(segment rows by group, outside-segment observations by group, observed track-frames per group)."""
    fps = float(tracks["video"]["fps"])
    segs: Dict[str, List[dict]] = defaultdict(list)
    for t in teams["tracks"]:
        if t["clip"] == clip:
            segs[t["track_id"]].extend(t["segments"])
    obs_of: Dict[Tuple[str, int], List[Tuple[int, list]]] = defaultdict(list)
    outside: Dict[str, List[Tuple[int, str, list]]] = defaultdict(list)
    counts: Counter = Counter()
    for fr in tracks["frames"]:
        for r in fr["tracks"]:
            if r["source"] != "OBSERVED":
                continue
            tid, f = r["track_id"], fr["frame"]
            seg = next((s for s in segs.get(tid, ()) if s["frame"] <= f <= s["frame_end"]), None)
            if seg is None:
                g = "OUTSIDE_SEGMENT_" + ("UNCONFIRMED" if not r["confirmed"] else "UNCERTAIN")
                outside[g].append((f, tid, r["box"]))
            else:
                g = group_of(seg, fps, min_segment_s)
                obs_of[(tid, seg["frame"])].append((f, r["box"]))
            counts[g] += 1
    rows: Dict[str, List[dict]] = defaultdict(list)
    for tid, ss in sorted(segs.items()):
        for s in ss:
            rows[group_of(s, fps, min_segment_s)].append({"track_id": tid, "segment": s,
                                                          "observed": obs_of.get((tid, s["frame"]), [])})
    return rows, outside, counts


def _crop(img, box, cfg) -> np.ndarray:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    p = cfg["crop_pad_frac"] * (y2 - y1)
    a, b, c, d = int(max(0, x1 - p)), int(max(0, y1 - p)), int(min(w, x2 + p)), int(min(h, y2 + p))
    cell = np.zeros((cfg["thumb_height_px"], cfg["cell_width_px"], 3), np.uint8)
    if c <= a or d <= b:
        return cell
    crop = img[b:d, a:c]
    s = min(cfg["thumb_height_px"] / crop.shape[0], cfg["cell_width_px"] / crop.shape[1])
    crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))))
    cell[:crop.shape[0], :crop.shape[1]] = crop
    return cell


def _text(img, lines: List[str], x: int = 4, y: int = 14) -> None:
    for i, line in enumerate(lines):
        cv2.putText(img, line, (x, y + 15 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, WHITE, 1, cv2.LINE_AA)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--video", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--teams", required=True)
    ap.add_argument("--clip", required=True, help="the clip name used in the teams document")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--config", default="config/team_review.yaml")
    ap.add_argument("--spana-config", default="config/default.yaml")
    ap.add_argument("--groups", default=None, help="comma-separated groups; default: all but TEAM_A / TEAM_B")
    ap.add_argument("--title", default="", help="text put on every sheet, e.g. 'DEMO, not a measurement'")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    tcfg = load_config(a.spana_config).team
    tracks, teams = json.loads(Path(a.tracks).read_text()), json.loads(Path(a.teams).read_text())
    if not any(i["clip"] == a.clip and i["tracks_sha256"] for i in teams["inputs"]):
        raise SystemExit(f"clip {a.clip!r} is not an input of the teams document")
    rows, outside, counts = collect(tracks, teams, a.clip, tcfg.min_segment_s)
    want = a.groups.split(",") if a.groups else sorted(g for g in set(rows) | set(outside) if g not in _TEAMS)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plan: Dict[str, List[Tuple[List[str], List[Tuple[int, list]]]]] = {}
    for g in want:
        if g in outside:
            picks = spread(sorted(outside[g]), cfg["frame_samples"])
            plan[g] = [([f"{tid[-4:]} f{f}"], [(f, box)]) for f, tid, box in picks]
        else:
            chosen = spread(rows.get(g, []), cfg["max_rows_per_group"])
            plan[g] = []
            for row in chosen:
                s = row["segment"]
                d = s["dist"]
                hint = " ".join(f"{k[:3]} {v:.2f}" for k, v in s["role_hint_share"].items())
                extra = [f"{k} {v}" for k, v in sorted(s.items()) if k in ("role", "role_evidence") and v]
                lines = [f"{row['track_id']}", f"f {s['frame']}-{s['frame_end']}", g[:26],
                         f"dA {d['TEAM_A']} dB {d['TEAM_B']}", f"hint {hint}"] + extra
                plan[g].append((lines, spread(row["observed"], cfg["crops_per_row"])))
    need = sorted({f for cells in plan.values() for _, obs in cells for f, _ in obs})
    cap = cv2.VideoCapture(a.video)
    images: Dict[int, np.ndarray] = {}
    crops: Dict[Tuple[int, tuple], np.ndarray] = {}
    by_frame: Dict[int, List[list]] = defaultdict(list)
    for cells in plan.values():
        for _, obs in cells:
            for f, box in obs:
                by_frame[f].append(box)
    for f in need:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            raise SystemExit(f"cannot read frame {f}")
        for box in by_frame[f]:
            crops[(f, tuple(box))] = _crop(img, box, cfg)
    del images

    written = []
    th, cw, lw = cfg["thumb_height_px"], cfg["cell_width_px"], cfg["label_width_px"]
    for g, cells in plan.items():
        if not cells:
            print(f"{g}: none")
            continue
        total = len(outside[g]) if g in outside else len(rows.get(g, []))
        head_txt = f"{a.title}  |  {a.clip}  |  {g}: {counts[g]} observed track-frames, showing {len(cells)} of " \
                   f"{total} {'frames' if g in outside else 'segments'}"
        if g in outside:
            tiles = []
            for lines, obs in cells:
                cell = crops[(obs[0][0], tuple(obs[0][1]))].copy()
                cv2.rectangle(cell, (0, 0), (cw, 16), BLACK, -1)
                _text(cell, lines, 2, 12)
                tiles.append(cell)
            cols = cfg["grid_columns"]
            while len(tiles) % cols:
                tiles.append(np.zeros((th, cw, 3), np.uint8))
            body = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
        else:
            body = []
            for lines, obs in cells:
                lab = np.zeros((th, lw, 3), np.uint8)
                _text(lab, lines)
                cs = [crops[(f, tuple(b))] for f, b in obs]
                cs += [np.zeros((th, cw, 3), np.uint8)] * (cfg["crops_per_row"] - len(cs))
                body.append(np.hstack([lab] + cs))
        per = cfg["rows_per_page"]
        for p in range(0, max(len(body), 1), per):
            page = body[p:p + per] or [np.zeros((th, lw, 3), np.uint8)]
            width = max(r.shape[1] for r in page)
            page = [np.hstack([r, np.zeros((r.shape[0], width - r.shape[1], 3), np.uint8)]) for r in page]
            head = np.zeros((22, width, 3), np.uint8)
            _text(head, [head_txt], 4, 15)
            path = out_dir / f"{a.clip}_{g}_{p // per + 1}.jpg"
            refuse_existing(path)
            cv2.imwrite(str(path), np.vstack([head] + page))
            written.append(str(path))
    summary = out_dir / f"{a.clip}_summary.json"
    refuse_existing(summary)
    write_json_atomic(summary, {"clip": a.clip, "teams": a.teams, "observed_track_frames": dict(sorted(counts.items())),
                                "segments": {g: len(v) for g, v in sorted(rows.items())}, "sheets": written})
    for g, n in sorted(counts.items()):
        print(f"{g:40s} {n:7d}")
    print("\n".join(written))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
