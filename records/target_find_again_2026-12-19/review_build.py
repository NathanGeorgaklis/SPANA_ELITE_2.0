"""The yes / no review page of the one BROADCAST_LOOK run of target.find_again (CODE TASK 2026-12-19).

    python records/target_find_again_2026-12-19/review_build.py PIECES_DIR TODAY_DOCS_DIR RUN_DIR OUT_DIR

Two kinds of item, every one a pure rule on the run's documents (no item is chosen by eye):
  a  NEW TARGET STRETCH. Every unbroken run of frames that are TARGET with the finds and were not TARGET today.
     Pictures: his last clean TARGET picture before the loss, then 4 to 6 spread over the stretch.
     "The same player as the first picture, in every picture?"
  b  THE HEAD'S TOP THREE LATER TRACKS, for the pieces named in PIECES_B: of each piece's searches, the one with the
     longest window (inside the shot; when the shot holds no candidate, the one after the camera cut), its three
     best candidates after ruling out, in the head's order. Pictures: his last clean TARGET picture before the loss, then
     the track's first, middle and last clean crop used. "Is this him?"
Writes OUT_DIR/{index.html,data.js,img/} and OUT_DIR/../review_key.json (outside the repository: the pictures are
private footage), and review_summary.json here (counts and scores only).
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

from spana.config import load_config

HERE = Path(__file__).resolve().parent
PIECES_B = ("P1_goalmouth", "P2_free_kick", "P3_corner")
INK, PAPER, OUTLINE = "#f2f2f2", "#16181c", (0, 255, 255)
KEYS = [{"key": "y", "value": "yes", "label": "Yes"}, {"key": "n", "value": "no", "label": "No"},
        {"key": "u", "value": "cant", "label": "Can't tell"}]
QUESTIONS = {"a": {"text": "The same player as the first picture, in every picture?", "keys": KEYS},
             "b": {"text": "Is this him? (the outlined player in the later pictures = the player in the first picture)",
                   "keys": KEYS}}


def runs(frames):
    out = []
    for f in frames:
        if out and f == out[-1][1] + 1:
            out[-1][1] = f
        else:
            out.append([f, f])
    return [tuple(r) for r in out]


def crop(img, box, out_w=760):
    x1, y1, x2, y2 = box
    h, cx, cy = y2 - y1, (x1 + x2) / 2, (y1 + y2) / 2
    w2, h2 = max(240.0, 2.6 * h), max(170.0, 1.8 * h)
    ax, ay = int(max(0, min(img.shape[1] - 2 * w2, cx - w2))), int(max(0, min(img.shape[0] - 2 * h2, cy - h2)))
    bx, by = int(min(img.shape[1], ax + 2 * w2)), int(min(img.shape[0], ay + 2 * h2))
    c = img[ay:by, ax:bx].copy()
    k = out_w / c.shape[1]
    c = cv2.resize(c, (out_w, int(round(c.shape[0] * k))), interpolation=cv2.INTER_CUBIC)
    cv2.rectangle(c, (int((x1 - ax) * k) - 3, int((y1 - ay) * k) - 3), (int((x2 - ax) * k) + 3, int((y2 - ay) * k) + 3),
                  OUTLINE, 2)
    return c


def main() -> None:
    pieces_dir, today, run, out = (Path(p).expanduser() for p in sys.argv[1:5])
    cfg = load_config(HERE / "find_again_on.config.yaml")
    gap = cfg.target.find_again_sample_gap_s
    names = sorted(p.stem for p in pieces_dir.glob("*.mp4"))
    stretches, tops, per_piece = [], [], {}
    for n in names:
        trk = json.loads((today / f"{n}.trk.json").read_text())
        new_t = json.loads((run / "docs" / f"{n}.target.json").read_text())
        old_t = json.loads((today / f"{n}.target.json").read_text())
        log = json.loads((run / "finds" / f"{n}.finds.json").read_text())["log"]
        fps = float(trk["video"]["fps"])
        t_of = {fr["frame"]: fr["t"] for fr in trk["frames"]}
        was = {r["frame"]: r for r in old_t["frames"] if r["state"] == "TARGET"}
        now = {r["frame"]: r for r in new_t["frames"] if r["state"] == "TARGET"}
        zc = np.load(run / "crops" / f"{n}.headcrops.npz", allow_pickle=False)
        clean = {(int(f), str(t)) for f, t in zip(zc["frames"], zc["tracks"])}

        def before(f):           # his last TARGET picture with a clean crop (what the head compared); else the last
            own = [g for g in was if g <= f]
            good = [g for g in own if (g, was[g]["track_id"]) in clean]
            return max(good or own)
        for a, b in runs(sorted(f for f in now if f not in was)):
            k = max(4, min(6, int((b - a + 1) / fps / 5.0) + 1))
            pick = sorted({a + round(i * (b - a) / (k - 1)) for i in range(k)} & set(now)) or [a]
            ref = before(a)
            stretches.append({"piece": n, "first": a, "last": b, "seconds": round((b - a + 1) / fps, 2),
                              "track": now[a]["track_id"], "reference": [ref, was[ref]["box"]],
                              "frames": [[f, now[f]["box"]] for f in pick]})
        per_piece[n] = {"new_target_stretches": sum(1 for s in stretches if s["piece"] == n),
                        "new_target_seconds": round(len([f for f in now if f not in was]) / fps, 2),
                        "searches": [[e["last_target_frame"], e["window"], e["across_cut"], e["outcome"],
                                      e["candidates"]] for e in log]}
        if n not in PIECES_B:
            continue
        with_top = [e for e in log if e["top"]]
        inside = [e for e in with_top if not e["across_cut"]]
        pool = inside or with_top
        if not pool:
            per_piece[n]["top_three"] = None
            continue
        e = max(pool, key=lambda e: e["window"][1] - e["window"][0])
        crops = np.load(run / "crops" / f"{n}.headcrops.npz", allow_pickle=False)
        rows = {(fr["frame"], t["track_id"]): t["box"] for fr in trk["frames"] for t in fr["tracks"]}
        per_piece[n]["top_three"] = {"last_target_frame": e["last_target_frame"], "window": e["window"],
                                     "across_cut": e["across_cut"], "outcome": e["outcome"], "tracks": e["top"]}
        ref = before(e["last_target_frame"])
        for rank, (tid, s1, s2) in enumerate(e["top"], 1):
            fs, last = [], None
            for f in sorted(int(f) for f, t in zip(crops["frames"], crops["tracks"]) if str(t) == tid):
                if e["window"][0] <= f <= e["window"][1] and (last is None or t_of[f] - last >= gap - 1e-9):
                    fs.append(f)
                    last = t_of[f]
            fs = fs[:cfg.target.find_again_max_crops]
            pick = sorted({fs[0], fs[len(fs) // 2], fs[-1]})
            tops.append({"piece": n, "rank": rank, "track": tid, "scores": [s1, s2], "across_cut": e["across_cut"],
                         "last_target_frame": e["last_target_frame"], "reference": [ref, was[ref]["box"]],
                         "frames": [[f, rows[(f, tid)]] for f in pick]})
    if out.exists():
        shutil.rmtree(out)
    (out / "img").mkdir(parents=True)
    caps = {n: cv2.VideoCapture(str(pieces_dir / f"{n}.mp4")) for n in names}

    def picture(n, f):
        caps[n].set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = caps[n].read()
        if not ok:
            raise SystemExit(f"cannot read {n} frame {f}")
        return img

    def save(img, name):
        cv2.imwrite(str(out / "img" / name), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        return "img/" + name

    items, key = [], []
    for kind, rows_ in (("a", stretches), ("b", tops)):
        for s in rows_:
            iid = f"item_{len(items):03d}"
            n = s["piece"]
            images = [{"img": save(crop(picture(n, s["reference"][0]), s["reference"][1]), f"{iid}_ref.jpg"),
                       "caption": "him, before he was lost"}]
            for k, (f, box) in enumerate(s["frames"]):
                images.append({"img": save(crop(picture(n, f), box), f"{iid}_{k}.jpg"),
                               "caption": f"later, picture {k + 1}"})
            items.append({"id": iid, "kind": kind, "images": images, "columns": 2})
            key.append(dict(s, id=iid, kind=kind))
    review_id = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    (out / "data.js").write_text("window.REVIEW = " + json.dumps(
        {"review_id": review_id, "ink": INK, "paper": PAPER, "questions": QUESTIONS, "items": items}) + ";\n")
    shutil.copy(HERE / "review_page.html", out / "index.html")
    (out.parent / "review_key.json").write_text(json.dumps({"review_id": review_id, "items": key}, indent=1))
    summary = {"review_id": review_id, "items": len(items), "new_target_stretch_items": len(stretches),
               "top_three_items": len(tops), "per_piece": per_piece,
               "top_three": [{k: t[k] for k in ("piece", "rank", "track", "scores", "across_cut")} for t in tops]}
    (HERE / "review_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
