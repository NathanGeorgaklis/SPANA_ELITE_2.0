"""Before / after numbers of the BROADCAST_LOOK run (counts only; reads documents outside the repository).

    python records/keep_ids_camera_unknown_2026-12-19/measure.py LOOK_DIR OLD_DOCS_DIR NEW_DOCS_DIR [OLD_UNAIDED_DIR]

Per piece and for both runs: tracks, tracks ended by CAMERA_MOTION_UNKNOWN / CAMERA_CUT / LOST_EXPIRED, median track
length (all tracks, and confirmed tracks), camera statuses, carry decisions, share of observed player boxes on
main-camera frames with no team (the rule of records/broadcast_ceiling_look_2026-12-19: REFEREE_OTHER left out),
TARGET seconds.
"""
from __future__ import annotations

import collections
import json
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from spana.teams.classifier import label_at  # noqa: E402


def piece(docs: Path, name: str, main: np.ndarray, teams: dict, target: Path) -> dict:
    trk = json.loads((docs / f"{name}.trk.json").read_text())
    fps = float(trk["video"]["fps"])
    rows = trk["tracklets"]
    ends = collections.Counter(str(r["end_reason"]) for r in rows)
    length = [(r["last_frame"] - r["first_frame"] + 1) / fps for r in rows]
    conf = [(r["last_frame"] - r["first_frame"] + 1) / fps for r in rows if r["confirmed"]]
    clip = Path(trk["video"]["path"]).stem
    lab = collections.Counter()
    for fr in trk["frames"]:
        if fr["frame"] >= len(main) or not main[fr["frame"]]:
            continue
        for t in fr["tracks"]:
            if t["state"] == "ACTIVE" and t["source"] == "OBSERVED":
                lab[label_at(teams, clip, t["track_id"], fr["frame"])[0]] += 1
    players = sum(v for k, v in lab.items() if k != "REFEREE_OTHER")
    out = {"frames": len(trk["frames"]), "tracks": len(rows), "confirmed_tracks": len(conf),
           "ended_by": {k: ends.get(k, 0) for k in ("CAMERA_MOTION_UNKNOWN", "CAMERA_CUT", "LOST_EXPIRED", "LEFT_FRAME",
                                                    "UNCONFIRMED_MISSED", "IDENTITY_SETTLED")},
           "median_track_s": round(statistics.median(length), 2), "median_confirmed_track_s": round(statistics.median(conf), 2),
           "mean_track_s": round(sum(length) / len(length), 2),
           "camera": dict(collections.Counter(fr["camera"]["status"] for fr in trk["frames"])),
           "player_boxes": players, "no_team_boxes": lab.get("UNKNOWN", 0),
           "uncertain_box_share": round(sum(1 for fr in trk["frames"] for t in fr["tracks"] if t["identity"] != "CERTAIN")
                                        / max(1, sum(len(fr["tracks"]) for fr in trk["frames"])), 4)}
    log = docs / f"{name}.trk.decisions.jsonl"
    if log.exists():
        c = collections.Counter()
        for line in log.read_text().splitlines():
            if '"carry' in line:
                d = json.loads(line)
                if d["kind"] in ("carry", "carry_refused"):
                    c[d.get("reason", "CARRIED")] += 1
        out["carry"] = dict(c)
    if target.exists():
        tg = json.loads(target.read_text())
        st = collections.Counter(r["state"] for r in tg["frames"])
        out["target"] = {"selection": [tg["selection"]["frame"], tg["selection"]["track_id"]],
                         "TARGET_s": round(st.get("TARGET", 0) / fps, 2), "states": dict(st), "bridges": len(tg.get("bridges", [])),
                         "target_stretches": sum(1 for a, b in zip([None] + tg["frames"][:-1], tg["frames"])
                                                 if b["state"] == "TARGET" and (a is None or a["state"] != "TARGET"))}
    return out


def run(look: Path, docs: Path, man: dict, kind: np.ndarray, target_dir: Path) -> dict:
    teams = json.loads((docs / "teams.json").read_text())
    out = {p["name"]: piece(docs, p["name"], kind[p["first_frame"]:p["last_frame"] + 1] == "MAIN", teams,
                            target_dir / f"{p['name']}.target.json") for p in man["pieces"]}
    tot = {"tracks": sum(v["tracks"] for v in out.values()),
           "ended_by_CAMERA_MOTION_UNKNOWN": sum(v["ended_by"]["CAMERA_MOTION_UNKNOWN"] for v in out.values()),
           "player_boxes": sum(v["player_boxes"] for v in out.values()),
           "no_team_boxes": sum(v["no_team_boxes"] for v in out.values()),
           "TARGET_s": round(sum(v.get("target", {}).get("TARGET_s", 0) for v in out.values()), 2)}
    tot["no_team_share"] = round(tot["no_team_boxes"] / max(1, tot["player_boxes"]), 4)
    out["all"] = tot
    return out


def main() -> None:
    look, old, new = (Path(p).expanduser() for p in sys.argv[1:4])
    man = json.loads((ROOT / "records/broadcast_ceiling_look_2026-12-19/manifest.json").read_text())
    kind = np.load(look / "cuts" / "kind_per_frame.npz")["kind"]
    res = {"before_bridged": run(look, old, man, kind, old), "after_carry_on_unaided": run(look, new, man, kind, new)}
    if len(sys.argv) > 4:
        un = Path(sys.argv[4]).expanduser()
        res["before_unaided_target"] = {p["name"]: round(sum(1 for r in json.loads((un / f"{p['name']}.target.json").read_text())["frames"]
                                                             if r["state"] == "TARGET") / man["video"]["fps"], 2) for p in man["pieces"]}
    (Path(__file__).resolve().parent / "broadcast_numbers.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
