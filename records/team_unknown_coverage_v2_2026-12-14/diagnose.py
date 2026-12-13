"""Part A diagnosis (looking only, nothing in spana/ or config/ is changed): why an observed track-frame of a person
has no team answer, by the FIRST reason, in the groups of the task:

  a  no segment: track unconfirmed (too short to confirm)
  b  no segment: IDENTITY_UNCERTAIN stretch with no clean or partial kit frame at all
  c  IDENTITY_UNCERTAIN stretch that has kit frames, but the frame lies outside every first..last voting run
     (c_start: before the first run, c_between: between two runs, c_end: after the last run)
  d  TOO_FEW_CLEAN_FRAMES
  e  colour outlier of both kits (COLOUR_OUTLIER, COLOUR_OUTLIER_NO_ROLE, ROLE_*, KEEPER_*) on an outfield player
  f  LOW_VOTE_SHARE
  g  not a player (referee, keeper, coach, spectator): right to leave out of A / B

DEV (`dev`): the scorer's units (labelled frames x observed tracks with one GT id, tools/team_score.py), so (g) and
"really an outfield player" come from the frozen side labels (REF / OTHER / GK_* -> g).
Demo (`demo`): every observed track-frame of the demo clip; no labels, so (g) is a PROXY: a keeper slot holds the
track (drawn GK), or the detector calls the track referee / goalkeeper on at least team.role_min_share of its
observed rows, or its foot point is off the grass mask (ball_grass) on at least half of its observed rows.

    python records/team_unknown_coverage_v2_2026-12-14/diagnose.py dev  OUT_DIR TRK_DIR
    python records/team_unknown_coverage_v2_2026-12-14/diagnose.py demo OUT_DIR DEMO_HALF_DIR
"""
from __future__ import annotations

import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from spana.artifacts import read_json  # noqa: E402
from spana.config import load_config  # noqa: E402
from spana.teams.classifier import iter_frames, segments_of_clip  # noqa: E402
from spana.video import VideoSource  # noqa: E402

GROUPS = ("answered", "a", "b", "c_start", "c_between", "c_end", "d_certain", "d_uncertain", "e_certain",
          "e_uncertain", "f", "g", "other")
OUTLIER = {"COLOUR_OUTLIER", "COLOUR_OUTLIER_NO_ROLE", "ROLE_HINT_CONFLICT", "ROLE_POSITION_UNSURE",
           "KEEPER_NOT_IN_SLOT", "KEEPER_SIDE_UNKNOWN"}
V = Path.home() / "Downloads/SPANA_fresh_clips"
DETS = ROOT.parent / "person_view_compare"
CLIPS = {"F02": "FRESH_02_G1_3000_midfield_buildup_passing", "F05": "FRESH_05_G2_5705_midfield_1v1_duel_backpass_keeper",
         "F07": "FRESH_07_G3_1205_midfield_passing_switch", "F08": "FRESH_08_G3_2103_attack_into_box_clearance"}
MATCH = {"F02": "DEV_G1", "F05": "DEV_G2", "F07": "DEV_G3", "F08": "DEV_G3"}


def raw_segments(cache: Path, clip: str, video: str, tdoc: dict, ddoc: dict, cfg):
    p = cache / f"{clip}.pkl"
    if p.exists():
        return pickle.load(open(p, "rb"))
    first, last = tdoc["frames"][0]["frame"], tdoc["frames"][-1]["frame"]
    segs = segments_of_clip(clip, tdoc, ddoc, iter_frames(VideoSource(video), first, last), cfg.appearance, cfg.team)
    pickle.dump(segs, open(p, "wb"))
    return segs


class Grouper:
    """The pipeline reason (a..f) of one observed row of one clip, from the teams document and the raw segments."""

    def __init__(self, teams: dict, clip: str, raw):
        self.seg = defaultdict(list)
        for t in teams["tracks"]:
            if t["clip"] == clip:
                self.seg[t["track_id"]] = t["segments"]
        self.unc = defaultdict(list)      # track -> raw IDENTITY_UNCERTAIN stretches
        for s in raw:
            if not s.certain:
                self.unc[s.track_id].append(s)

    def segment(self, tid, f):
        for sg in self.seg.get(tid, ()):
            if sg["frame"] <= f <= sg["frame_end"]:
                return sg
        return None

    def group(self, row: dict, f: int) -> str:
        tid = row["track_id"]
        sg = self.segment(tid, f)
        if sg is not None:
            if sg["label"] != "UNKNOWN":
                return "answered"
            why, unc = sg["reasons"][0], sg.get("identity") == "UNCERTAIN"
            if why == "TOO_FEW_CLEAN_FRAMES" and unc:
                st = next((s for s in self.unc[tid] if s.frame <= f <= s.frame_end), None)
                if st is not None and not st.evidence and not st.partial:
                    return "b"          # the whole stretch is one UNKNOWN segment: no kit frame at all
            sfx = "_uncertain" if unc else "_certain"
            if why == "TOO_FEW_CLEAN_FRAMES":
                return "d" + sfx
            if why in OUTLIER:
                return "e" + sfx
            return "f" if why == "LOW_VOTE_SHARE" else "other"
        if not row["confirmed"]:
            return "a"
        st = next((s for s in self.unc[tid] if s.frame <= f <= s.frame_end), None)
        if st is None:
            return "other"
        if not st.evidence and not st.partial:
            return "b"
        runs = sorted((sg["frame"], sg["frame_end"]) for sg in self.seg.get(tid, ())
                      if st.frame <= sg["frame"] and sg["frame_end"] <= st.frame_end)
        if not runs or f < runs[0][0]:
            return "c_start"
        return "c_end" if f > runs[-1][1] else "c_between"


def table(counts: Counter, fps: float, per_unit_frames: float) -> dict:
    n = sum(counts.values())
    unk = n - counts["answered"]
    return {g: {"units": counts[g], "seconds": round(counts[g] * per_unit_frames / fps, 1),
                "share_of_all": round(counts[g] / n, 4) if n else None,
                "share_of_unknown": (round(counts[g] / unk, 4) if unk and g != "answered" else None)}
            for g in GROUPS} | {"total": n, "unknown": unk}


def dev(out: Path, trk: Path) -> None:
    sys.path.insert(0, str(ROOT))
    from tools.benchmark import load_frozen
    from tools.target_score import attributions
    from tools.team_score import load_sides
    cfg = load_config(ROOT / "config/default.yaml")
    cache = out / "segs"
    cache.mkdir(parents=True, exist_ok=True)
    result, units_out = {}, []
    for c, clip in CLIPS.items():
        tdoc = read_json(trk / f"{c}.trk.json")
        ddoc = read_json(DETS / f"{c}_local.det.json")
        teams = read_json(trk / f"{MATCH[c]}.teams.json")
        raw = raw_segments(cache, clip, str(V / f"{clip}.mp4"), tdoc, ddoc, cfg)
        g = Grouper(teams, clip, raw)
        frozen, gt = load_frozen(ROOT / "data/labels" / clip / "v1")
        _s, sides = load_sides(ROOT / "data/labels" / clip / "v1")
        attr = attributions(gt, tdoc)
        rows = {fr["frame"]: {r["track_id"]: r for r in fr["tracks"]} for fr in tdoc["frames"]}
        cnt = Counter()
        for f in sorted(attr):
            for tid, (pid, amb) in sorted(attr[f].items()):
                if pid is None or amb:
                    continue
                grp = g.group(rows[f][tid], f)
                side = sides[pid]
                if grp != "answered" and side not in ("A", "B"):
                    grp = "g"
                cnt[grp] += 1
                units_out.append({"clip": clip, "frame": f, "track": tid, "player": pid, "side": side, "group": grp})
        step = sorted(gt.frames)[1] - sorted(gt.frames)[0]
        result[clip] = {"label_step_frames": step, "fps": tdoc["video"]["fps"], **table(cnt, tdoc["video"]["fps"], step)}
    (out / "dev_groups.json").write_text(json.dumps(result, indent=1))
    (out / "dev_units.json").write_text(json.dumps(units_out))
    print_table(result)


def demo(out: Path, half: Path) -> None:
    import numpy as np  # noqa: F401
    from spana.ball.grass import point_on_mask
    from spana.dataset.prefilter import grass_mask
    cfg = load_config(ROOT / "config/default.yaml")
    clip = "DEV_G2_2730_180s"
    tdoc = read_json(half / "tracks" / f"{clip}.tracks.json")
    ddoc = read_json(half / "modal/DEMO" / f"{clip}.det.json")
    teams = read_json(half / "teams16.json")
    keepers = read_json(half / "keepers.json")
    meta, raw = pickle.load(open(half / "segs" / f"{clip}.pkl", "rb"))
    g = Grouper(teams, clip, raw)
    held = {}
    for slot in keepers["slots"].values() if isinstance(keepers["slots"], dict) else keepers["slots"]:
        for run in slot["timeline"]:
            if run["piece"] == clip and run["state"] == "HELD":
                for f in range(run["frame"], run["frame_end"] + 1):
                    held[(f, run["track_id"])] = True
    names = list(ddoc["class_names"])
    det = {fr["frame"]: fr["detections"] for fr in ddoc["frames"]}
    cls = defaultdict(Counter)
    obs = defaultdict(int)
    rows = []
    for fr in tdoc["frames"]:
        for r in fr["tracks"]:
            if r["source"] != "OBSERVED" or r["detection_index"] is None:
                continue
            tid = r["track_id"]
            obs[tid] += 1
            cls[tid][names[det[fr["frame"]][r["detection_index"]][5]]] += 1
            rows.append((fr["frame"], r))
    # foot point on the grass mask, every 10th frame of each track's observed rows (a proxy, looking only)
    want = defaultdict(list)
    for f, r in rows:
        if f % 10 == 0:
            want[f].append((r["track_id"], (r["box"][0] + r["box"][2]) / 2, r["box"][3]))
    on = defaultdict(Counter)
    video = VideoSource(str(half / "h264" / f"{clip}.mp4"))
    first, last = tdoc["frames"][0]["frame"], tdoc["frames"][-1]["frame"]
    for f, img in iter_frames(video, first, last):
        if f in want:
            m = grass_mask(img, cfg.ball_grass)
            for tid, x, y in want[f]:
                on[tid][point_on_mask(m, x, min(y, img.shape[0] - 1))] += 1
    share = cfg.team.role_min_share
    not_player = {}
    for tid in obs:
        n = obs[tid]
        role = (cls[tid].get(cfg.team.referee_class, 0) + cls[tid].get(cfg.team.goalkeeper_class, 0)) / n >= share
        off = sum(on[tid].values()) and on[tid][False] / sum(on[tid].values()) >= 0.5
        not_player[tid] = "role_class" if role else "off_grass" if off else None
    cnt, why_g, per_row = Counter(), Counter(), []
    for f, r in rows:
        tid = r["track_id"]
        if held.get((f, tid)):
            grp = "answered"
            why_g["keeper_slot_drawn"] += 1
        else:
            grp = g.group(r, f)
            if grp != "answered" and not_player[tid]:
                why_g[not_player[tid]] += 1
                grp = "g"
        cnt[grp] += 1
        per_row.append((f, tid, grp))
    fps = tdoc["video"]["fps"]
    res = {clip: {"fps": fps, **table(cnt, fps, 1), "g_proxy": dict(why_g)}}
    (out / "demo_groups.json").write_text(json.dumps(res, indent=1))
    pickle.dump(per_row, open(out / "demo_rows.pkl", "wb"))
    print_table(res)


def print_table(res: dict) -> None:
    for clip, t in res.items():
        print(f"\n{clip}: total {t['total']}  unknown {t['unknown']}")
        for g in GROUPS:
            x = t[g]
            print(f"  {g:10s} {x['units']:7d}  {x['seconds']:8.1f} s  all {x['share_of_all']}  unk {x['share_of_unknown']}")
        if "g_proxy" in t:
            print("  g proxy:", t["g_proxy"])


if __name__ == "__main__":
    mode, out = sys.argv[1], Path(sys.argv[2]).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    (dev if mode == "dev" else demo)(out, Path(sys.argv[3]).expanduser())
