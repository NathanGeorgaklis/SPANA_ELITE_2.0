"""Step 2: the one selection per piece. The manifest names the target by a box on the piece's crowd picture; the track
under that box is followed back and the selection is the first frame of that track on which he is clearly alone
(ACTIVE, observed, identity CERTAIN, no overlap, no other person box within selection.alone_radius_h). Where the
tracker gave him a new track id before the crowd picture, the manifest lists his earlier tracks (found by eye) and the
selection is taken on the earliest of them.

    python records/broadcast_ceiling_look_2026-12-19/find_selection.py [--write]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import review_plan as rp  # noqa: E402


def iou(a, b) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def alone(t: dict, fr: dict, radius: float, need_alone: bool = True) -> bool:
    if not (t["state"] == "ACTIVE" and t["source"] == "OBSERVED" and t["confirmed"] and t["identity"] == "CERTAIN"):
        return False
    if not need_alone:
        return True
    if t["max_overlap_iou"] != 0.0:
        return False
    return rp.crowd_others(t["box"], [o["box"] for o in fr["tracks"] if o is not t], radius) == 0


def find(trk: dict, piece: dict, sel: dict) -> dict:
    f0 = piece["crowd_frame"] - piece["first_frame"]
    fr = trk["frames"][f0]
    best = max(fr["tracks"], key=lambda t: iou(t["box"], piece["target"]["box"]))
    got = iou(best["box"], piece["target"]["box"])
    if got < sel["min_iou_at_crowd_frame"]:
        return {"status": "NO_TRACK_UNDER_THE_BOX", "best_iou": round(got, 3)}
    tid = best["track_id"]
    # the same player under earlier track ids, traced back by eye from the crowd picture (manifest, newest first)
    chain = [tid] + list(piece["target"].get("earlier_tracks", []))
    for tid in reversed(chain):
        r = first_alone(trk, tid, sel)
        if r["status"] == "OK":
            break
    if r["status"] != "OK" or r["frame"] > f0:
        # he is never clearly alone before the crowd picture (the piece opens on the set piece): the selection is the
        # first frame on which his track is confirmed, ACTIVE, observed and CERTAIN, standing among the others
        r = first_alone(trk, chain[0], sel, need_alone=False)
        r["rule"] = "NOT_ALONE_BEFORE_THE_CROWD: first confirmed, certain frame of his track"
    else:
        r["rule"] = "first frame clearly alone"
    r.update({"iou_at_crowd_frame": round(got, 3), "crowd_frame_in_piece": f0, "track_at_crowd_frame": chain[0]})
    return r


def first_alone(trk: dict, tid: str, sel: dict, need_alone: bool = True) -> dict:
    frames = [(f["frame"], t, f) for f in trk["frames"] for t in f["tracks"] if t["track_id"] == tid]
    first = next(((n, t) for n, t, f in frames if alone(t, f, sel["alone_radius_h"], need_alone)), None)
    out = {"status": "OK" if first else "NEVER_ALONE", "track_id": tid, "track_first_frame": frames[0][0],
           "track_last_frame": frames[-1][0]}
    if first:
        out.update({"frame": first[0], "box": first[1]["box"]})
    return out


def main() -> None:
    look = yaml.safe_load((HERE / "look.yaml").read_text())
    man = json.loads((HERE / "manifest.json").read_text())
    d = Path(look["out_dir"]).expanduser() / "docs"
    for p in man["pieces"]:
        f = d / f"{p['name']}.trk.json"
        if not f.exists():
            continue
        r = find(json.loads(f.read_text()), p, look["selection"])
        print(p["name"], json.dumps(r))
        if "--write" in sys.argv and r["status"] == "OK":
            p["selection"] = {"kind": "track_at_frame", "frame": r["frame"], "track_id": r["track_id"],
                              "crowd_frame_in_piece": r["crowd_frame_in_piece"], "rule": r["rule"]}
    if "--write" in sys.argv:
        (HERE / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")


if __name__ == "__main__":
    main()
