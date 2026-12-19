"""Step 3: the review page. Items by review_plan.py (pure rules), pictures cut here from the piece files.

    python records/broadcast_ceiling_look_2026-12-19/review_build.py

Reads manifest.json, look.yaml and the documents in <out_dir>/docs; writes <out_dir>/review/{index.html,data.js,img/}
and <out_dir>/review_key.json (what each item is: never on the page, never in the repository until the score), and
review_summary.json here (counts only).
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import review_plan as rp  # noqa: E402
from spana.teams.classifier import label_at  # noqa: E402

QUESTIONS = {
    "a": {"text": "The same player as the first picture of the piece, in every picture?",
          "keys": [{"key": "y", "value": "yes", "label": "Yes"}, {"key": "n", "value": "no", "label": "No"},
                   {"key": "u", "value": "cant", "label": "Can't tell"}]},
    "b": {"text": "Is he in the picture during this gap? (the box marks his last place)",
          "keys": [{"key": "a", "value": "all", "label": "Yes, all of it"}, {"key": "p", "value": "part", "label": "Yes, part of it"},
                   {"key": "n", "value": "no", "label": "No"}, {"key": "u", "value": "cant", "label": "Can't tell"}]},
    "c": {"text": "Same player, before and after?",
          "keys": [{"key": "y", "value": "yes", "label": "Yes"}, {"key": "n", "value": "no", "label": "No"},
                   {"key": "u", "value": "cant", "label": "Can't tell"}]},
    "e": {"text": "Is this label right for the outlined person?",
          "keys": [{"key": "r", "value": "right", "label": "Right"}, {"key": "w", "value": "wrong", "label": "Wrong"},
                   {"key": "x", "value": "notplayer", "label": "Not a player"}, {"key": "u", "value": "cant", "label": "Can't tell"}]},
    "second": {"text": "Can you read his shirt number here?",
               "keys": [{"key": "1", "value": "yes", "label": "Yes"}, {"key": "0", "value": "no", "label": "No"}]},
}
SHOWN = {"TEAM_A": "A", "TEAM_B": "B", "GK_A": "GOALKEEPER A", "GK_B": "GOALKEEPER B", "REFEREE_OTHER": "REFEREE / OTHER",
         "UNKNOWN": "UNKNOWN"}


def load(look: dict, man: dict) -> Dict[str, dict]:
    """Per piece: target rows, tracks by frame, fps, the piece's main-camera flags; plus the teams document."""
    d = Path(look["out_dir"]).expanduser()
    kind = np.load(d / "cuts" / "kind_per_frame.npz")["kind"]
    teams = json.loads((d / "docs" / "teams.json").read_text())
    out = {}
    for p in man["pieces"]:
        n = p["name"]
        trk = json.loads((d / "docs" / f"{n}.trk.json").read_text())
        tgt = json.loads((d / "docs" / f"{n}.target.json").read_text())
        out[n] = {"rows": tgt["frames"], "target": tgt, "fps": float(trk["video"]["fps"]),
                  "tracks": {fr["frame"]: fr for fr in trk["frames"]}, "video": d / "pieces" / f"{n}.mp4",
                  "main": kind[p["first_frame"]:p["last_frame"] + 1] == "MAIN", "clip": Path(trk["video"]["path"]).stem}
    return {"pieces": out, "teams": teams}


def observed(fr: dict) -> List[dict]:
    return [t for t in fr["tracks"] if t["state"] == "ACTIVE" and t["source"] == "OBSERVED"]


def team_boxes(docs: dict, rv: dict):
    """Every observed person box on a main-camera frame: (piece, frame, track, box, label, crowd bin)."""
    for n, p in docs["pieces"].items():
        for f, fr in p["tracks"].items():
            if f >= len(p["main"]) or not p["main"][f]:
                continue
            obs = observed(fr)
            boxes = [t["box"] for t in obs]
            for k, t in enumerate(obs):
                others = rp.crowd_others(t["box"], boxes[:k] + boxes[k + 1:], rv["crowd_radius_h"])
                yield {"piece": n, "frame": f, "track_id": t["track_id"], "box": t["box"], "others": others,
                       "bin": rp.crowd_bin(others, rv["crowd_bins"]), "label": label_at(docs["teams"], p["clip"], t["track_id"], f)[0]}


def target_crowd_frames(p: dict, rv: dict) -> List[int]:
    """TARGET frames on which at least crowd_min_others other observed boxes stand within the radius of his box."""
    out = []
    for r in p["rows"]:
        if r["state"] != "TARGET" or r["box"] is None:
            continue
        others = [t["box"] for t in observed(p["tracks"][r["frame"]]) if t["track_id"] != r["track_id"]]
        if rp.crowd_others(r["box"], others, rv["crowd_radius_h"]) >= rv["crowd_min_others"]:
            out.append(r["frame"])
    return out


def example_of(docs: dict, label: str, rv: dict) -> dict:
    """One clear example of a team: from the certain segment of that label with the most evidence, its frame nearest
    the middle on which he is observed alone (no other box within the radius) on a main-camera frame."""
    segs = sorted(((sg["evidence_frames"], t["clip"], t["track_id"], sg["frame"], sg["frame_end"])
                   for t in docs["teams"]["tracks"] for sg in t["segments"]
                   if sg["label"] == label and sg["identity"] == "CERTAIN" and not sg["reasons"]), reverse=True)
    by_clip = {p["clip"]: (n, p) for n, p in docs["pieces"].items()}
    for _ev, clip, tid, a, b in segs:
        n, p = by_clip[clip]
        mid = (a + b) // 2
        for f in sorted(range(a, b + 1), key=lambda x: abs(x - mid)):
            fr = p["tracks"].get(f)
            if fr is None or f >= len(p["main"]) or not p["main"][f]:
                continue
            obs = observed(fr)
            me = next((t for t in obs if t["track_id"] == tid), None)
            if me and rp.crowd_others(me["box"], [t["box"] for t in obs if t is not me], rv["crowd_radius_h"]) == 0:
                return {"piece": n, "frame": f, "box": me["box"], "track_id": tid}
    raise SystemExit(f"no clear example of {label}")


def crop(img: np.ndarray, box, colour, out_w: int = 760) -> np.ndarray:
    x1, y1, x2, y2 = box
    h, cx, cy = y2 - y1, (x1 + x2) / 2, (y1 + y2) / 2
    w2, h2 = max(240.0, 2.6 * h), max(170.0, 1.8 * h)
    ax, ay = int(max(0, min(img.shape[1] - 2 * w2, cx - w2))), int(max(0, min(img.shape[0] - 2 * h2, cy - h2)))
    bx, by = int(min(img.shape[1], ax + 2 * w2)), int(min(img.shape[0], ay + 2 * h2))
    c = img[ay:by, ax:bx].copy()
    k = out_w / c.shape[1]
    c = cv2.resize(c, (out_w, int(round(c.shape[0] * k))), interpolation=cv2.INTER_CUBIC)
    cv2.rectangle(c, (int((x1 - ax) * k) - 3, int((y1 - ay) * k) - 3), (int((x2 - ax) * k) + 3, int((y2 - ay) * k) + 3), colour, 2)
    return c


def whole(img: np.ndarray, box, colour, out_w: int = 1100) -> np.ndarray:
    c = img.copy()
    if box is not None:
        x1, y1, x2, y2 = (int(v) for v in box)
        cv2.rectangle(c, (x1 - 5, y1 - 5), (x2 + 5, y2 + 5), colour, 3)
    return cv2.resize(c, (out_w, int(round(out_w * c.shape[0] / c.shape[1]))), interpolation=cv2.INTER_AREA)


def main() -> None:
    look = yaml.safe_load((HERE / "look.yaml").read_text())
    rv = look["review"]
    man = json.loads((HERE / "manifest.json").read_text())
    docs = load(look, man)
    out = Path(look["out_dir"]).expanduser() / "review"
    if out.exists():
        shutil.rmtree(out)
    (out / "img").mkdir(parents=True)
    colour = tuple(int(v) for v in rv["outline_bgr"])

    items: List[dict] = []
    for n, p in docs["pieces"].items():
        for it in rp.piece_items(n, p["rows"], p["fps"], rv):
            it["second"] = it["kind"] in ("a", "c")
            items.append(it)
    cands = list(team_boxes(docs, rv))
    team = [dict(c, kind="e", second=False) for c in rp.sample_team(cands, int(rv["team_sample"]), int(rv["seed"]))]
    kept, left = rp.cap_items(items + team, int(rv["max_items"]))
    key = rp.number_ids(kept, int(rv["seed"]))
    examples = {lab: example_of(docs, lab, rv) for lab in ("TEAM_A", "TEAM_B")}

    # what to draw from which frame of which piece: jobs[piece][frame] = [(file, how, box)]
    jobs: Dict[str, Dict[int, List[Tuple[str, str, list]]]] = {n: {} for n in docs["pieces"]}
    page: List[dict] = []

    def want(piece: str, frame: int, name: str, how: str, box) -> str:
        jobs[piece].setdefault(frame, []).append((name, how, box))
        return "img/" + name

    for lab, e in examples.items():
        want(e["piece"], e["frame"], f"example_{lab}.jpg", "crop", e["box"])
    for it in key:
        p = docs["pieces"][it["piece"]]
        rows, i, imgs = p["rows"], it["id"], []
        t0 = rows[0]["t"]
        if it["kind"] == "a":
            imgs.append({"img": want(it["piece"], rows[0]["frame"], f"{i}_first.jpg", "crop", rows[0]["box"]),
                         "caption": "the first picture of the piece"})
            for k, ix in enumerate(it["idx"]):
                imgs.append({"img": want(it["piece"], rows[ix]["frame"], f"{i}_{k}.jpg", "crop", rows[ix]["box"]),
                             "caption": f"picture {k + 1}, {rows[ix]['t'] - t0:.1f} s after the first picture of the piece"})
            cols = 4
        elif it["kind"] == "b":
            mark = rows[it["mark_idx"]]["box"]
            for k, ix in enumerate(it["idx"]):
                imgs.append({"img": want(it["piece"], rows[ix]["frame"], f"{i}_{k}.jpg", "whole", mark),
                             "caption": f"{('start', 'middle', 'end')[min(k, 2)] if len(it['idx']) == 3 else 'gap'} of the gap, "
                                        f"{rows[ix]['t'] - rows[it['mark_idx']]['t']:.1f} s after he was last followed"})
            cols = 3
        elif it["kind"] == "c":
            b, a = rows[it["before_idx"]], rows[it["after_idx"]]
            imgs = [{"img": want(it["piece"], b["frame"], f"{i}_b.jpg", "crop", b["box"]), "caption": "before"},
                    {"img": want(it["piece"], a["frame"], f"{i}_a.jpg", "crop", a["box"]),
                     "caption": f"after ({a['t'] - b['t']:.1f} s later)"},
                    {"img": want(it["piece"], b["frame"], f"{i}_bw.jpg", "whole", b["box"]), "caption": "before, whole picture"},
                    {"img": want(it["piece"], a["frame"], f"{i}_aw.jpg", "whole", a["box"]), "caption": "after, whole picture"}]
            cols = 2
        else:
            imgs = [{"img": want(it["piece"], it["frame"], f"{i}.jpg", "crop", it["box"]), "caption": "the person in question"},
                    {"img": "img/example_TEAM_A.jpg", "caption": "an example of team A"},
                    {"img": "img/example_TEAM_B.jpg", "caption": "an example of team B"}]
            cols = 3
        row = {"id": i, "kind": it["kind"], "images": imgs, "columns": cols, "second": bool(it["second"])}
        if it["kind"] == "e":
            row["label"] = SHOWN[it["label"]]
        page.append(row)

    for n, p in docs["pieces"].items():
        need = jobs[n]
        if not need:
            continue
        cap = cv2.VideoCapture(str(p["video"]))
        f, last = 0, max(need)
        while f <= last:
            ok, img = cap.read()
            if not ok:
                raise SystemExit(f"{n}: cannot read frame {f}")
            for name, how, box in need.get(f, []):
                pic = crop(img, box, colour) if how == "crop" else whole(img, box, colour)
                cv2.imwrite(str(out / "img" / name), pic, [cv2.IMWRITE_JPEG_QUALITY, 88])
            f += 1
        cap.release()

    key_doc = {"schema": "spana.broadcast_review_key", "items": key, "left_out": left, "examples": examples}
    key_txt = json.dumps(key_doc, sort_keys=True)
    review_id = hashlib.sha256(key_txt.encode()).hexdigest()
    (Path(look["out_dir"]).expanduser() / "review_key.json").write_text(json.dumps(dict(key_doc, review_id=review_id), indent=1))
    data = {"review_id": review_id, "ink": rv["ink"], "paper": rv["paper"], "questions": QUESTIONS, "items": page}
    (out / "data.js").write_text("window.REVIEW = " + json.dumps(data) + ";\n")
    shutil.copy(HERE / "review_page.html", out / "index.html")

    def count(rows, **kw):
        return sum(all(r.get(k) == v for k, v in kw.items()) for r in rows)
    strata: Dict[str, int] = {}
    for c in team:
        strata[f"{c['piece']} bin {c['bin']}"] = strata.get(f"{c['piece']} bin {c['bin']}", 0) + 1
    summary = {"review_id": review_id, "items": len(key), "questions": len(key) + count(key, second=True),
               "a_target_stretches": count(key, kind="a"), "b_gaps": count(key, kind="b"),
               "c_returns": count(key, kind="c", sub="return"), "c_candidate_offers": count(key, kind="c", sub="candidate"),
               "e_team_boxes": count(key, kind="e"), "team_boxes_to_draw_from": len(cands), "team_sample_strata": dict(sorted(strata.items())),
               "left_out": {"a_target_stretches": count(left, kind="a"), "c_returns": count(left, kind="c", sub="return"),
                            "longest_left_out_stretch_s": max([x["seconds"] for x in left if x["kind"] == "a"], default=None),
                            "longest_left_out_return_gap_s": max([x["seconds"] for x in left if x["kind"] == "c"], default=None)},
               "pictures": sum(len(v) for j in jobs.values() for v in j.values())}
    (HERE / "review_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    print(out / "index.html")


if __name__ == "__main__":
    main()
