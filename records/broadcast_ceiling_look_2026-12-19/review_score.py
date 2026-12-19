"""Step 4: the score from Nathan's answers. One scoring run: the export is frozen (copied with its sha256) first.

    python records/broadcast_ceiling_look_2026-12-19/review_score.py --answers ~/Downloads/broadcast_review_XXXXXXXX.json
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import review_build as rb  # noqa: E402
import review_plan as rp  # noqa: E402


def median_height(paths) -> dict:
    hs = []
    for p in paths:
        d = json.loads(Path(p).read_text())
        hs += [t["box"][3] - t["box"][1] for fr in d["frames"] for t in rb.observed(fr)]
    return {"median_px": round(float(np.median(hs)), 1), "p10_px": round(float(np.percentile(hs, 10)), 1),
            "p90_px": round(float(np.percentile(hs, 90)), 1), "picture_height_px": int(d["video"]["height"]), "boxes": len(hs)}


def gap_facts(p: dict, stage: list, clip: str) -> dict:
    """Per gap (keyed by its first frame): the followed track's end reason, the bridge stage's answer, the last re-ID
    decision logged inside the gap."""
    tgt, rows, out = p["target"], p["rows"], {}
    for g in rp.gaps_of(rows, p["fps"]):
        ends = [e for e in tgt.get("track_ends", []) if g["before"] <= e["frame"] <= g["last"]]
        st = [s for s in stage if s["clip"] == clip and s["s"] == g["before"]]
        re = [r for r in tgt.get("reentry_log", []) if g["first"] <= r["frame"] <= g["last"]]
        out[g["first"]] = {"track_end": ends[0]["reason"] if ends else None,
                           "bridge": (st[-1]["result"] + "/" + str(st[-1]["reason"])) if st else None,
                           "reid_decisions": len(re), "reid_offers": sum(bool(r.get("offer")) for r in re),
                           "reid_last_reason": re[-1]["reason"] if re else None}
    return out


def camera_changes(p: dict) -> dict:
    sys_cut = [f for f, fr in p["tracks"].items() if fr["camera"]["status"] in ("CUT", "UNKNOWN")]
    m = p["main"].astype(np.int8)
    kind_cut = [int(i) + 1 for i in np.flatnonzero(np.diff(m))]
    return {"system": sorted(sys_cut), "kind": kind_cut}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--out", default=str(HERE / "score"), help="another folder only for the scripted browser-check answers")
    a = ap.parse_args()
    look = yaml.safe_load((HERE / "look.yaml").read_text())
    rv = look["review"]
    man = json.loads((HERE / "manifest.json").read_text())
    d = Path(look["out_dir"]).expanduser()
    key_doc = json.loads((d / "review_key.json").read_text())
    raw = Path(a.answers).expanduser().read_bytes()
    export = json.loads(raw)
    if export["review_id"] != key_doc["review_id"]:
        raise SystemExit("these answers belong to another review page")
    score_dir = Path(a.out).expanduser()
    if (score_dir / "score.json").exists():
        raise SystemExit("already scored: one scoring run only")
    score_dir.mkdir(parents=True, exist_ok=True)
    (score_dir / "answers_frozen.json").write_bytes(raw)
    (score_dir / "answers_frozen.sha256").write_text(hashlib.sha256(raw).hexdigest() + "\n")
    ans = rp.answers_of(export)
    docs = rb.load(look, man)
    stage = json.loads((d / "stage" / "stage_log.json").read_text())
    key = key_doc["items"]
    pieces = []
    for pm in man["pieces"]:
        n = pm["name"]
        p = docs["pieces"][n]
        cc = camera_changes(p)
        s = rp.score_piece(n, p["rows"], p["fps"], [it for it in key if it["piece"] == n], ans,
                           sorted(set(cc["system"]) | set(cc["kind"])), rb.target_crowd_frames(p, rv), gap_facts(p, stage, n), rv)
        s["role"] = pm["target"]["role"]
        s["selection"] = p["target"]["selection"]
        s["camera_changes_in_piece"] = {"flagged_by_the_system": len(cc["system"]), "changes_of_picture_kind": len(cc["kind"])}
        for g in s["gaps"]:
            w = rv["cut_window_frames"]
            g["cut_flagged_by_the_system"] = any(g["first"] - w <= c <= g["first"] + w for c in cc["system"])
        pieces.append(s)
    counts = {"all": {}, "crowd": {}}
    per_piece = {}
    for b in rb.team_boxes(docs, rv):
        counts["all"][b["label"]] = counts["all"].get(b["label"], 0) + 1
        per_piece.setdefault(b["piece"], {}).setdefault(b["label"], 0)
        per_piece[b["piece"]][b["label"]] += 1
        if b["others"] >= rv["crowd_min_others"]:
            counts["crowd"][b["label"]] = counts["crowd"].get(b["label"], 0) + 1
    team_items = [it for it in key if it["kind"] == "e"]

    def total(rows):
        keys = ("followed_s", "target_s", "target_marked_no_s", "in_picture_s")
        t = {k: round(sum(r[k] for r in rows), 2) for k in keys}
        t["target_share_of_in_picture"] = round((t["target_s"] - t["target_marked_no_s"]) / t["in_picture_s"], 4) if t["in_picture_s"] else None
        t["crowd"] = {k: round(sum(r["crowd"][k] for r in rows), 2) for k in rows[0]["crowd"]} if rows else {}
        t["bar1"] = rp.bar1(rows, rv)
        return t
    cmp_ = look["compare"]
    res = {"review_id": export["review_id"], "answered": export["answered"], "slots": export["slots"],
           "pieces": pieces,
           "goalkeeper": total([p for p in pieces if p["role"] == "goalkeeper"]),
           "outfield": total([p for p in pieces if p["role"] == "outfield"]),
           "all": total(pieces),
           "bar1": rp.bar1(pieces, rv),
           "bar2": rp.bar2(counts, team_items, ans, rv),
           "team_boxes_per_piece": per_piece,
           "keeper_slots": docs["teams"].get("keeper_slots"),
           "team_model": docs["teams"].get("model"),
           "number_readable": {"all": rp.readable(key, ans),
                               "per_piece": {pm["name"]: rp.readable([it for it in key if it["piece"] == pm["name"]], ans)
                                             for pm in man["pieces"]},
                               "club_footage": cmp_["club_number_review"]},
           "picture_size": {"BROADCAST_LOOK": median_height([d / "docs" / f"{pm['name']}.trk.json" for pm in man["pieces"]]),
                            "DEV": median_height(sorted(glob.glob(str(Path(cmp_["dev_tracks"]).expanduser())))),
                            "demo": median_height([Path(cmp_["demo_tracks"]).expanduser()])},
           "club_headlines": {"DEV": cmp_["dev_headline"], "demo": cmp_["demo_headline"]}}
    (score_dir / "score.json").write_text(json.dumps(res, indent=1) + "\n")
    print(res["bar1"]["line"])
    print(res["bar2"]["line"])
    for p in pieces:
        print(p["piece"], p["role"], "TARGET", p["target_s"], "of in picture", p["in_picture_s"], "marked No", p["target_marked_no_s"],
              "crowd", p["crowd"])


if __name__ == "__main__":
    main()
