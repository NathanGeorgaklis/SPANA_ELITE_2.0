"""Demo video of several layers' answers over one clip: a showcase for people, never an input to any layer.

    python -m tools.demo_layers_render --video V --tracks TRK.json [--teams TEAMS.json] [--target TARGET.json]
        [--ball-path PATH.json] [--keepers KEEPERS.json] --config config/demo_layers_render.yaml --out DEMO.mp4

Drawn per frame (style in config/demo_layers_render.yaml):
  tracks (spana.tracks)        every OBSERVED box with its track id; OCCLUDED / LOST rows are not drawn
  teams (spana.teams)          box colour = the team / role segment covering that frame (TEAM_A, TEAM_B, GK_A,
                               GK_B, REFEREE_OTHER); UNKNOWN (or no segment) grey
  target (spana.target)        TARGET: thick green box "TARGET"; CANDIDATE: dashed amber "offer"; ABSTAIN / LOST:
                               no box on anyone, the state and reason in the status panel
  ball path (spana.ball_path)  SEEN: ring (+ same-stretch trail if trail_s > 0); UNKNOWN: no position, the
                               reason (hole / conflict / gap) and, inside a recorded gap, its kind
  keepers (spana.keepers)      every frame a keeper slot HOLDS a track: thick box in the slot's GK_A / GK_B colour
                               (from the teams document's keeper_slots block; yellow "GK" when the slot has no
                               team); UNCERTAIN / OFF_SCREEN: no box, the state in the status panel and timeline
  banner, status panel, legend, and a timeline strip per layer (target, ball) with a playhead
A layer whose document is not given is listed as "not shown" in the legend: nothing is drawn for it.
Every document is validated against the tracks it belongs to (same video) before anything is drawn.
"""
from __future__ import annotations

import argparse
import bisect
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

from spana.artifacts import (read_json, refuse_existing, sha256_doc, validate_ball_path, validate_keepers,
                             validate_target, validate_teams, validate_tracks)
from tools.target_render import REASON_TEXT, STATE_COLOUR, _dashed_rect, _text, encode

GREEN, AMBER, GREY, WHITE, PANEL = (60, 200, 60), (0, 170, 255), (160, 160, 160), (255, 255, 255), (25, 25, 25)
DARK = (60, 60, 60)
BALL_REASON_TEXT = {"HOLE": "hidden for a moment: no position claimed", "CONFLICT": "two candidate paths: UNKNOWN",
                    "GAP": "no ball answer", "NO_BALL": "no ball answer",
                    "OUTLIER": "outlier sighting: not used"}
GAP_KIND_TEXT = {"OPEN": "gap between two stretches", "CONFLICT": "gap: rival stretches not decided",
                 "CAMERA_BREAK": "gap across a camera cut", "IMPLAUSIBLE": "gap: jump too far to join"}


def load_style(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        st = yaml.safe_load(fh)
    if not isinstance(st, dict) or st.get("schema_version") != "1.2.0":
        raise SystemExit(f"{path}: not a demo_layers_render 1.2.0 config")
    st["colours_bgr"] = {k: tuple(int(c) for c in v) for k, v in st["colours_bgr"].items()}
    return st


TEAM_TAG = {"TEAM_A": " A", "TEAM_B": " B", "GK_A": " GK-A", "GK_B": " GK-B", "REFEREE_OTHER": " REF"}


class TeamLookup:
    """Team label of (track, frame) from spana.teams segments of one clip; UNKNOWN where no segment covers it."""

    def __init__(self, teams_doc: Optional[dict], clip: str):
        self.seg: Dict[str, List[Tuple[int, int, str]]] = {}
        if teams_doc is None:
            return
        rows = [t for t in teams_doc["tracks"] if t["clip"] == clip]
        if not rows:
            raise SystemExit(f"--teams has no tracks of clip {clip!r}")
        for t in rows:
            self.seg[t["track_id"]] = sorted((s["frame"], s["frame_end"], s["label"]) for s in t["segments"])

    def label(self, track_id: str, frame: int) -> str:
        segs = self.seg.get(track_id, ())
        k = bisect.bisect_right(segs, (frame, float("inf"), "")) - 1
        if k >= 0 and segs[k][0] <= frame <= segs[k][1]:
            return segs[k][2]
        return "UNKNOWN"


KEEPER_TEXT = {"HELD": "boxed", "UNCERTAIN": "not sure which box is him: no box", "OFF_SCREEN": "not in the picture",
               "UNKNOWN": "no keeper slot in this half"}


class KeeperLookup:
    """Keeper slot state per frame of one piece (spana.keepers), and each slot's label from the teams document."""

    def __init__(self, keepers_doc: Optional[dict], teams_doc: Optional[dict], clip: str):
        self.slots: List[Tuple[str, Optional[str], List[Tuple[int, int, str, Optional[str]]]]] = []
        if keepers_doc is None:
            return
        labels: Dict[str, Optional[str]] = {}
        ks = (teams_doc or {}).get("keeper_slots")
        if ks is not None:
            if ks["keepers_sha256"] != sha256_doc(keepers_doc):
                raise SystemExit("--teams keeper_slots were decided on another keepers document than --keepers")
            labels = {r["slot"]: r["label"] for r in ks["slots"]}
        for s in keepers_doc["slots"]:
            rows = sorted((r["frame"], r["frame_end"], r["state"], r["track_id"]) for r in s["timeline"]
                          if r["piece"] == clip)
            self.slots.append((s["slot"], labels.get(s["slot"]), rows))

    def state(self, rows, frame: int) -> Tuple[str, Optional[str]]:
        k = bisect.bisect_right(rows, (frame, float("inf"), "", "")) - 1
        if k >= 0 and rows[k][0] <= frame <= rows[k][1]:
            return rows[k][2], rows[k][3]
        return "UNKNOWN", None

    def held(self, frame: int) -> Dict[str, Optional[str]]:
        """track id -> the slot's label (None: slot without a team) for every slot that HOLDS a track on this frame."""
        out = {}
        for _slot, label, rows in self.slots:
            st, tid = self.state(rows, frame)
            if st == "HELD":
                out[tid] = label
        return out


class BallLookup:
    """Ball path rows by frame, the recorded gap covering a frame, and the trail of SEEN positions."""

    def __init__(self, path_doc: Optional[dict], trail_frames: int, max_step: int):
        self.rows = {r["frame"]: r for r in path_doc["frames"]} if path_doc else {}
        self.gap_of: Dict[int, str] = {}
        for g in (path_doc["gaps"] if path_doc else []):
            for f in range(g["from"]["frame"] + 1, g["to"]["frame"]):
                self.gap_of.setdefault(f, g["kind"])
        self.trail_frames, self.max_step = trail_frames, max_step

    def gap_kind(self, frame: int) -> Optional[str]:
        return self.gap_of.get(frame)

    def trail(self, frame: int) -> List[List[Tuple[float, float]]]:
        """Polylines of SEEN centres of the current frame's stretch over the last trail_frames frames, broken where
        more than max_step frames are missing."""
        r = self.rows.get(frame)
        if r is None or r["state"] != "SEEN":
            return []
        lines, cur, last = [], [], None
        for f in range(max(0, frame - self.trail_frames), frame + 1):
            q = self.rows.get(f)
            if q is None or q["state"] != "SEEN" or q.get("stretch") != r.get("stretch"):
                continue
            if last is not None and f - last > self.max_step:
                if len(cur) > 1:
                    lines.append(cur)
                cur = []
            cur.append(tuple(q["center"]))
            last = f
        if len(cur) > 1:
            lines.append(cur)
        return lines


class DemoRenderer:
    def __init__(self, tracks_doc: dict, style: dict, width: int, height: int, teams_doc: Optional[dict] = None,
                 target_doc: Optional[dict] = None, path_doc: Optional[dict] = None, title: str = "",
                 keepers_doc: Optional[dict] = None):
        self.st, self.col = style, style["colours_bgr"]
        self.fps = float(tracks_doc["video"]["fps"])
        self.src_h = float(tracks_doc["video"]["height"])
        self.w, self.h = width, height
        self.k = height / self.src_h                       # source px -> output px
        self.s = height / 720.0                            # text / line scale
        self.title = title
        self.tracks = {fr["frame"]: fr for fr in tracks_doc["frames"]}
        self.frames = [fr["frame"] for fr in tracks_doc["frames"]]
        clip = Path(tracks_doc["video"]["path"]).stem
        self.teams_doc, self.target_doc, self.path_doc = teams_doc, target_doc, path_doc
        self.teams = TeamLookup(teams_doc, clip)
        self.keepers_doc = keepers_doc
        self.keepers = KeeperLookup(keepers_doc, teams_doc, clip)
        self.answers = {a["frame"]: a for a in target_doc["frames"]} if target_doc else {}
        b = style["ball"]
        self.ball = BallLookup(path_doc, int(round(b["trail_s"] * self.fps)), int(b["trail_max_step_frames"]))
        self.strip_target = self._strip(lambda f: self._target_colour(f)) if target_doc else None
        self.strip_ball = self._strip(lambda f: self._ball_colour(f)) if path_doc else None
        self.strip_keepers = [(f"keeper {i + 1}", self._strip(lambda f, sl=sl: self._keeper_colour(sl, f)))
                              for i, sl in enumerate(self.keepers.slots)]

    # --- helpers
    def _p(self, x: float, y: float) -> Tuple[int, int]:
        return int(round(x * self.k)), int(round(y * self.k))

    def _target_colour(self, f: int):
        a = self.answers.get(f)
        return DARK if a is None else STATE_COLOUR[a["state"]]

    def _ball_colour(self, f: int):
        r = self.ball.rows.get(f)
        if r is None:
            return DARK
        return self.col["ball_seen"] if r["state"] == "SEEN" else (
            self.col["ball_unknown"] if r["reason"] in ("HOLE", "CONFLICT") else GREY)

    def _keeper_colour(self, slot, f: int):
        _name, label, rows = slot
        st, _ = self.keepers.state(rows, f)
        if st == "HELD":
            return self.col[label] if label else self.col["GK_NO_TEAM"]
        return {"UNCERTAIN": self.col["keeper_uncertain"], "OFF_SCREEN": self.col["keeper_off_screen"]}.get(st, DARK)

    def _keeper_lines(self, frame: int) -> List[Tuple[str, str, Tuple[int, int, int], str]]:
        out = []
        for i, slot in enumerate(self.keepers.slots):
            _name, label, rows = slot
            st, _ = self.keepers.state(rows, frame)
            who = {"GK_A": "team A's goalkeeper", "GK_B": "team B's goalkeeper"}.get(label, "goalkeeper, team unknown")
            text = f"{who}: {KEEPER_TEXT[st]}" if st != "UNKNOWN" else KEEPER_TEXT[st]
            out.append((f"keeper {i + 1}", st, self._keeper_colour(slot, frame), text))
        return out

    def _strip(self, colour_of) -> np.ndarray:
        n, strip = len(self.frames), np.zeros((1, self.w, 3), np.uint8)
        for x in range(self.w):
            strip[0, x] = colour_of(self.frames[min(n - 1, int(x * n / self.w))])
        return strip

    # --- layers
    def _draw_tracks(self, out: np.ndarray, frame: int) -> None:
        s, fr = self.s, self.tracks.get(frame)
        if fr is None:
            return
        held = self.keepers.held(frame)
        for t in fr["tracks"]:
            if t["source"] != "OBSERVED":
                continue
            team = self.teams.label(t["track_id"], frame) if self.teams_doc else None
            colour = self.col.get(team, self.col["UNKNOWN_TEAM"]) if team else (210, 210, 210)
            p, q = self._p(*t["box"][:2]), self._p(*t["box"][2:])
            tag = t["track_id"].lstrip("T0") or "0"
            if t["track_id"] in held:                      # a keeper slot holds this track on this frame
                label = held[t["track_id"]]
                colour = self.col[label] if label else self.col["GK_NO_TEAM"]
                cv2.rectangle(out, p, q, colour, max(3, int(4 * s)), cv2.LINE_AA)
                _text(out, tag + TEAM_TAG.get(label, " GK"), (p[0], p[1] - int(4 * s)), 0.5 * s, (20, 20, 20), 1, colour)
                continue
            cv2.rectangle(out, p, q, colour, max(1, int(2 * s)), cv2.LINE_AA)
            if team:
                tag += TEAM_TAG.get(team, " ?")
            _text(out, tag, (p[0], p[1] - int(4 * s)), 0.42 * s, (20, 20, 20), 1, colour)

    def _draw_target(self, out: np.ndarray, frame: int) -> Tuple[str, Tuple[int, int, int], str]:
        s = self.s
        a = self.answers.get(frame)
        if a is None:
            return "no answer", DARK, "before the user's selection"
        b = a.get("box")
        if b is not None and a["state"] in ("TARGET", "CANDIDATE"):
            p, q = self._p(*b[:2]), self._p(*b[2:])
            if a["state"] == "TARGET":
                cv2.rectangle(out, p, q, GREEN, max(3, int(4 * s)), cv2.LINE_AA)
                _text(out, "TARGET", (p[0], q[1] + int(20 * s)), 0.6 * s, WHITE, 2, GREEN)
            else:
                _dashed_rect(out, (p[0], p[1], q[0], q[1]), AMBER, max(2, int(3 * s)))
                _text(out, "offer: is this them?", (p[0], q[1] + int(20 * s)), 0.5 * s, (0, 0, 0), 1, AMBER)
        return a["state"], STATE_COLOUR[a["state"]], REASON_TEXT.get(a["reason"], a["reason"])

    def _draw_ball(self, out: np.ndarray, frame: int) -> Tuple[str, Tuple[int, int, int], str]:
        s, r = self.s, self.ball.rows.get(frame)
        if r is None:
            return "no row", DARK, ""
        seen = self.col["ball_seen"]
        for line in self.ball.trail(frame):
            pts = np.array([self._p(*c) for c in line], np.int32)
            cv2.polylines(out, [pts], False, seen, max(2, int(3 * s)), cv2.LINE_AA)
        if r["state"] == "SEEN":
            c = self._p(*r["center"])
            rad = max(int(self.st["ball"]["min_ring_px"] * s), int(round(r["diameter"] * self.k * 0.9)))
            cv2.circle(out, c, rad, seen, max(2, int(3 * s)), cv2.LINE_AA)
            return "SEEN", seen, "ball on a confident stretch"
        text = BALL_REASON_TEXT.get(r["reason"], r["reason"])
        kind = self.ball.gap_kind(frame)
        if kind is not None:
            text += f"  ({GAP_KIND_TEXT.get(kind, kind)})"
        colour = self.col["ball_unknown"] if r["reason"] in ("HOLE", "CONFLICT") else GREY
        return r["state"], colour, text

    def _legend(self, out: np.ndarray) -> None:
        s, c = self.s, self.col
        x0, y0, w = self.w - int(360 * s), int(44 * s), int(350 * s)
        rows = [("LAYERS", WHITE, None)]
        rows.append(("tracks: box + track id (observed only)", (210, 210, 210), "box"))
        if self.teams_doc:
            st = self.teams_doc["model"]["status"]
            rows += [(f"teams ({st}): team A", c["TEAM_A"], "box"), ("teams: team B", c["TEAM_B"], "box"),
                     ("teams: GK_A (team A's goalkeeper)", c["GK_A"], "box"),
                     ("teams: GK_B (team B's goalkeeper)", c["GK_B"], "box"),
                     ("teams: REFEREE / OTHER", c["REFEREE_OTHER"], "box"),
                     ("teams: UNKNOWN (no answer)", c["UNKNOWN_TEAM"], "box")]
        else:
            rows.append(("teams: not shown", GREY, None))
        if self.target_doc:
            rows += [("target: TARGET (selected player)", GREEN, "box"), ("target: offer (CANDIDATE)", AMBER, "box"),
                     ("target: ABSTAIN / LOST = no box", GREY, None)]
        else:
            rows.append(("target: not shown", GREY, None))
        if self.path_doc:
            trail = " + trail" if self.ball.trail_frames > 0 else ""
            rows += [(f"ball path: SEEN ring{trail}", c["ball_seen"], "dot"),
                     ("ball path: UNKNOWN = no position", c["ball_unknown"], None)]
        else:
            rows.append(("ball path: not shown", GREY, None))
        if self.keepers_doc:
            rows += [("keeper slot HELD: thick GK box, every frame", WHITE, None),
                     ("keeper slot UNCERTAIN: no box", c["keeper_uncertain"], None),
                     ("keeper slot OFF_SCREEN: not in the picture", (150, 150, 150), None)]
            if any(label is None for _n, label, _r in self.keepers.slots):
                rows.append(("keeper without a team", c["GK_NO_TEAM"], "box"))
        else:
            rows.append(("keeper slots: not shown", GREY, None))
        lh = int(19 * s)
        cv2.rectangle(out, (x0, y0), (x0 + w, y0 + lh * len(rows) + int(8 * s)), PANEL, -1)
        for i, (txt, colour, mark) in enumerate(rows):
            y = y0 + int(4 * s) + lh * (i + 1) - int(5 * s)
            if mark == "box":
                cv2.rectangle(out, (x0 + int(8 * s), y - int(11 * s)), (x0 + int(22 * s), y), colour, max(1, int(2 * s)))
            elif mark == "dot":
                cv2.circle(out, (x0 + int(15 * s), y - int(5 * s)), int(6 * s), colour, max(1, int(2 * s)))
            _text(out, txt, (x0 + int(30 * s), y), 0.42 * s, colour if mark is None else WHITE, 1)

    def _status(self, out: np.ndarray, lines: List[Tuple[str, str, Tuple[int, int, int], str]]) -> None:
        s = self.s
        x0, y0, lh = int(10 * s), int(44 * s), int(26 * s)
        cv2.rectangle(out, (x0, y0), (x0 + int(620 * s), y0 + lh * len(lines) + int(8 * s)), PANEL, -1)
        for i, (layer, state, colour, reason) in enumerate(lines):
            y = y0 + lh * (i + 1)
            _text(out, f"{layer}:", (x0 + int(8 * s), y), 0.5 * s, (220, 220, 220), 1)
            _text(out, state, (x0 + int(95 * s), y), 0.55 * s, colour if colour != DARK else (200, 200, 200), 2)
            _text(out, reason, (x0 + int(225 * s), y), 0.45 * s, (235, 235, 235), 1)

    def _timeline(self, out: np.ndarray, frame: int) -> None:
        s = self.s
        strips = [(n, st) for n, st in [("target", self.strip_target), ("ball", self.strip_ball)] + self.strip_keepers
                  if st is not None]
        th = int(10 * s)
        y = self.h - int(6 * s) - th * len(strips) - int(3 * s) * (len(strips) - 1)
        if strips:
            cv2.rectangle(out, (0, y - int(4 * s)), (self.w, self.h), PANEL, -1)
        for name, st in strips:
            out[y:y + th, int(60 * s):] = np.repeat(cv2.resize(st, (self.w - int(60 * s), 1)), th, axis=0)
            _text(out, name, (int(6 * s), y + th - int(1 * s)), 0.35 * s, WHITE, 1)
            y += th + int(3 * s)
        if strips and frame in self.tracks:
            x = int(60 * s) + int(self.frames.index(frame) * (self.w - int(60 * s)) / len(self.frames))
            cv2.line(out, (x, self.h - int(6 * s) - (th + int(3 * s)) * len(strips)), (x, self.h - int(4 * s)),
                     WHITE, max(1, int(2 * s)))

    def draw(self, img: np.ndarray, frame: int) -> np.ndarray:
        s = self.s
        out = cv2.resize(img, (self.w, self.h), interpolation=cv2.INTER_AREA)
        self._draw_tracks(out, frame)
        lines = []
        if self.target_doc:
            lines.append(("target",) + self._draw_target(out, frame))
        if self.path_doc:
            lines.append(("ball",) + self._draw_ball(out, frame))
        lines += self._keeper_lines(frame)
        cv2.rectangle(out, (0, 0), (self.w, int(34 * s)), (0, 0, 0), -1)
        _text(out, self.st["banner"], (int(10 * s), int(24 * s)), 0.7 * s, (0, 200, 255), 2)
        fr = self.tracks.get(frame)
        t = fr["t"] if fr else frame / self.fps
        _text(out, f"{self.title}   t {t:6.1f} s   frame {frame}", (int(360 * s), int(23 * s)), 0.5 * s, WHITE, 1)
        if lines:
            self._status(out, lines)
        self._legend(out)
        self._timeline(out, frame)
        return out


def output_size(width: int, height: int, out_h: int) -> Tuple[int, int]:
    w = int(round(width * out_h / height))
    return w + (w % 2), out_h + (out_h % 2)


def main(argv=None) -> int:
    from spana.video import VideoSource
    p = argparse.ArgumentParser()
    for k in ("video", "tracks", "config", "out"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--teams", default=None, help="spana.teams document that includes this clip")
    p.add_argument("--target", default=None, help="spana.target document of these tracks")
    p.add_argument("--ball-path", default=None, help="spana.ball_path document of the same video")
    p.add_argument("--keepers", default=None, help="spana.keepers document of the half this clip is a piece of")
    p.add_argument("--title", default="", help="text shown in the banner")
    a = p.parse_args(argv)
    refuse_existing(a.out)
    style = load_style(a.config)
    tdoc = read_json(a.tracks)
    validate_tracks(tdoc)
    clip = Path(tdoc["video"]["path"]).stem
    teams = target = path = None
    if a.teams:
        teams = read_json(a.teams)
        if [i["clip"] for i in teams["inputs"]] == [clip]:
            validate_teams(teams, {clip: tdoc})
        else:               # a half's document: its other clips' tracks are not loaded; this clip's must be the same
            validate_teams(teams)
            if {i["clip"]: i["tracks_sha256"] for i in teams["inputs"]}.get(clip) != sha256_doc(tdoc):
                raise SystemExit("--teams was not made from these tracks")
    if a.target:
        target = read_json(a.target)
        validate_target(target, tdoc)
    if a.ball_path:
        path = read_json(a.ball_path)
        validate_ball_path(path)
        if path["video"]["sha256"] != tdoc["video"]["sha256"]:
            raise SystemExit("--ball-path is from a different video than --tracks")
    keepers = None
    if a.keepers:
        keepers = read_json(a.keepers)
        validate_keepers(keepers)
        if {i["piece"]: i["tracks_sha256"] for i in keepers["inputs"]}.get(clip) != sha256_doc(tdoc):
            raise SystemExit("--keepers was not made from these tracks")
    video = VideoSource(a.video, expected_sha256=tdoc["video"]["sha256"])
    w, h = output_size(video.meta.width, video.meta.height, int(style["output_height"]))
    r = DemoRenderer(tdoc, style, w, h, teams, target, path, a.title, keepers)
    first, last = tdoc["frames"][0]["frame"], tdoc["frames"][-1]["frame"]
    wanted = set(r.frames)
    encode((r.draw(img, i) for i, _, img in video.frames(first, last + 1) if i in wanted), a.out, video.meta.fps, w, h)
    print(a.out, "frames", len(r.frames), "layers:", "tracks",
          *[n for n, d in (("teams", teams), ("target", target), ("ball-path", path), ("keepers", keepers)) if d is not None])
    return 0


if __name__ == "__main__":
    sys.exit(main())
