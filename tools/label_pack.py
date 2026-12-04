"""Make an offline labelling pack for ONE DEV clip: sampled raw frames + manifest + the labelling page.

    python -m tools.label_pack --video CLIP.mp4 --split DEV --step-s 0.2 --out PACK_DIR
    python -m tools.label_pack --kind ball --video CLIP.mp4 --split DEV --step-s 0.1 --out PACK_DIR

--kind players (default) packs tools/labeller.html (MOT 1.1 player boxes); --kind ball packs tools/ball_labeller.html
(spana.ball_labels: one answer per frame for the match ball; freeze with tools.freeze_ball_labels).

--window START:STOP (repeatable; video frame indices, STOP excluded) packs only the frames inside those windows of a
LONGER video (e.g. random windows of a long run), still on the --step-s grid counted from frame 0, so a run analysed
with the same stride has an answer for every packed frame. Frame indices stay those of the video; the windows are
written to the manifest. Windows must be in order and must not overlap, and each must hold at least one frame.

The pack holds raw frames only (never model output: truth comes before inference). It refuses any split other than
DEV, refuses to overwrite, and records the clip's sha256 so the frozen labels can be tied to the exact video.
Open PACK_DIR/index.html in Chrome (double-click); no server or internet needed.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2

from spana.video import VideoSource

PACK_SCHEMA = ("spana.label_pack", "1.0.0")
PAGES = {"players": Path(__file__).resolve().parent / "labeller.html",
         "ball": Path(__file__).resolve().parent / "ball_labeller.html"}
JPEG_QUALITY = 92


def parse_windows(specs: Optional[Sequence[str]]) -> Optional[List[Tuple[int, int]]]:
    if not specs:
        return None
    out: List[Tuple[int, int]] = []
    for spec in specs:
        try:
            a, b = (int(x) for x in spec.split(":"))
        except ValueError:
            raise SystemExit(f"--window {spec!r}: expected START:STOP (frame indices)")
        if not 0 <= a < b:
            raise SystemExit(f"--window {spec!r}: need 0 <= START < STOP")
        if out and a < out[-1][1]:
            raise SystemExit(f"--window {spec!r}: windows must be in order and must not overlap")
        out.append((a, b))
    return out


def make_pack(video: str, split: str, step_s: float, out: str, kind: str = "players",
              windows: Optional[Sequence[Tuple[int, int]]] = None) -> dict:
    if split != "DEV":
        raise SystemExit(f"refusing split {split!r}: only DEV clips may be labelled now")
    if kind not in PAGES:
        raise SystemExit(f"unknown --kind {kind!r}: {sorted(PAGES)}")
    if not step_s > 0:
        raise SystemExit("--step-s must be > 0")
    dest = Path(out)
    if dest.exists():
        raise SystemExit(f"refusing to overwrite {dest}")
    src = VideoSource(video)
    step = max(1, int(round(step_s * src.meta.fps)))
    tmp = dest.with_name(dest.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "frames").mkdir(parents=True)
    frames = []
    wins = [tuple(w) for w in windows] if windows else None
    for idx, t, img in src.frames(0, wins[-1][1] if wins else None):
        if idx % step:
            continue
        if wins and not any(a <= idx < b for a, b in wins):
            continue
        name = f"frames/{idx:06d}.jpg"
        cv2.imwrite(str(tmp / name), img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        frames.append({"index": idx, "time_s": round(t, 6), "file": name})
    if not frames:
        shutil.rmtree(tmp)
        raise SystemExit("no frames decoded")
    for a, b in wins or []:
        if not any(a <= f["index"] < b for f in frames):
            shutil.rmtree(tmp)
            raise SystemExit(f"window {a}:{b} holds no frame of the video on the step grid")
    manifest = {
        "schema": PACK_SCHEMA[0], "schema_version": PACK_SCHEMA[1], "split": split,
        "clip": {"name": Path(video).stem, "sha256": src.meta.sha256, "fps": src.meta.fps,
                 "width": src.meta.width, "height": src.meta.height},
        "kind": kind, "frame_step": step, "frames": frames,
    }
    if wins:
        manifest["windows"] = [list(w) for w in wins]
    (tmp / "manifest.js").write_text("window.SPANA_PACK = " + json.dumps(manifest, indent=1) + ";\n")
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=1))
    shutil.copy(PAGES[kind], tmp / "index.html")
    tmp.rename(dest)
    return manifest


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--step-s", type=float, default=0.2, help="seconds between labelled frames")
    p.add_argument("--out", required=True)
    p.add_argument("--kind", choices=("players", "ball"), default="players")
    p.add_argument("--window", action="append", metavar="START:STOP",
                   help="pack only these video frames (STOP excluded); repeatable, in order, not overlapping")
    a = p.parse_args()
    m = make_pack(a.video, a.split, a.step_s, a.out, a.kind, parse_windows(a.window))
    print(f"pack {a.out}: {len(m['frames'])} frames every {m['frame_step']} video frames ({m['clip']['name']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
