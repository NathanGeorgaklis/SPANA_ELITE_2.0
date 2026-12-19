"""The yes / no review page of the one BROADCAST_LOOK run with the carry ON (CODE TASK 2026-12-19).

    python records/keep_ids_camera_unknown_2026-12-19/review_build.py PIECES_DIR OLD_DOCS_DIR NEW_DOCS_DIR OUT_DIR

Two kinds of item, every one a pure rule on the documents (no item is chosen by eye):
  a  NEW TARGET STRETCH. Every unbroken run of frames that are TARGET now and were not TARGET in the earlier run
     (OLD_DOCS_DIR, bridged) of at least `MIN_STRETCH_S`. Pictures: the selection, then 4 to 6 spread over the stretch.
     "The same player as the first picture, in every picture?"
  c  KEPT-NUMBER JOIN. A join = one track and one unbroken run of CARRIED frames it lived through (observed on the
     frame before the run and on the frame after it). `JOINS` of them, drawn with a fixed seed, in turn from each piece.
     Pictures: the frame before the run and the frame after it, his box outlined. "Same player, before and after?"
Writes OUT_DIR/{index.html,data.js,img/} and OUT_DIR/../review_key.json (outside the repository: the pictures are
private footage), and review_summary.json here (counts only).
"""
from __future__ import annotations

import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
SEED, JOINS, MIN_STRETCH_S = 20261219, 30, 0.2
INK, PAPER, OUTLINE = "#f2f2f2", "#16181c", (0, 255, 255)
QUESTIONS = {
    "a": {"text": "The same player as the first picture, in every picture?",
          "keys": [{"key": "y", "value": "yes", "label": "Yes"}, {"key": "n", "value": "no", "label": "No"},
                   {"key": "u", "value": "cant", "label": "Can't tell"}]},
    "c": {"text": "Same player, before and after?",
          "keys": [{"key": "y", "value": "yes", "label": "Yes"}, {"key": "n", "value": "no", "label": "No"},
                   {"key": "u", "value": "cant", "label": "Can't tell"}]},
}


def runs(frames):
    """Unbroken runs of a sorted frame list: [(first, last)]."""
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


def whole(img, box, out_w=900):
    c = img.copy()
    x1, y1, x2, y2 = (int(v) for v in box)
    cv2.rectangle(c, (x1 - 5, y1 - 5), (x2 + 5, y2 + 5), OUTLINE, 3)
    return cv2.resize(c, (out_w, int(round(out_w * c.shape[0] / c.shape[1]))), interpolation=cv2.INTER_AREA)


def main() -> None:
    pieces_dir, old_dir, new_dir, out = (Path(p).expanduser() for p in sys.argv[1:5])
    names = sorted(p.stem for p in pieces_dir.glob("*.mp4"))
    rng = random.Random(SEED)
    stretches, joins, per_piece = [], {}, {}
    for n in names:
        trk = json.loads((new_dir / f"{n}.trk.json").read_text())
        new_t = json.loads((new_dir / f"{n}.target.json").read_text())
        old_t = json.loads((old_dir / f"{n}.target.json").read_text())
        fps = float(trk["video"]["fps"])
        was = {r["frame"] for r in old_t["frames"] if r["state"] == "TARGET"}
        now = {r["frame"]: r for r in new_t["frames"] if r["state"] == "TARGET" and r["box"] is not None}
        sel = new_t["selection"]
        sel_box = next(t["box"] for fr in trk["frames"] if fr["frame"] == sel["frame"] for t in fr["tracks"]
                       if t["track_id"] == sel["track_id"])
        for a, b in runs(sorted(f for f in now if f not in was)):
            if (b - a + 1) / fps >= MIN_STRETCH_S:
                k = max(4, min(6, int((b - a + 1) / fps / 5.0) + 1))
                pick = sorted({a + round(i * (b - a) / (k - 1)) for i in range(k)})
                stretches.append({"piece": n, "first": a, "last": b, "seconds": round((b - a + 1) / fps, 2),
                                  "selection": [sel["frame"], sel_box], "frames": [[f, now[f]["box"]] for f in pick]})
        by_f = {fr["frame"]: fr for fr in trk["frames"]}
        obs = lambda f: {t["track_id"]: t["box"] for t in by_f[f]["tracks"]                       # noqa: E731
                         if t["state"] == "ACTIVE" and t["source"] == "OBSERVED"} if f in by_f else {}
        cand = []
        for a, b in runs(sorted(f for f, fr in by_f.items() if fr["camera"]["status"] == "CARRIED")):
            before, after = obs(a - 1), obs(b + 1) if by_f.get(b + 1, {}).get("camera", {}).get("status") == "OK" else obs(b)
            last = b + 1 if by_f.get(b + 1, {}).get("camera", {}).get("status") == "OK" else b
            for tid in sorted(set(before) & set(after)):
                cand.append({"piece": n, "track_id": tid, "before": [a - 1, before[tid]], "after": [last, after[tid]],
                             "carried_frames": b - a + 1})
        rng.shuffle(cand)
        joins[n] = cand
        per_piece[n] = {"carried_runs": len(runs(sorted(f for f, fr in by_f.items() if fr["camera"]["status"] == "CARRIED"))),
                        "joins": len(cand), "new_target_stretches": sum(1 for s in stretches if s["piece"] == n),
                        "new_target_seconds": round(len([f for f in now if f not in was]) / fps, 2)}
    drawn = []
    while len(drawn) < JOINS and any(joins.values()):
        for n in names:
            if joins[n] and len(drawn) < JOINS:
                drawn.append(joins[n].pop())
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
    for s in stretches:
        iid = f"item_{len(items):03d}"
        n = s["piece"]
        images = [{"img": save(crop(picture(n, s["selection"][0]), s["selection"][1]), f"{iid}_sel.jpg"),
                   "caption": "the selection"}]
        for k, (f, box) in enumerate(s["frames"]):
            images.append({"img": save(crop(picture(n, f), box), f"{iid}_{k}.jpg"), "caption": f"picture {k + 1}"})
        items.append({"id": iid, "kind": "a", "images": images, "columns": 3})
        key.append(dict(s, id=iid, kind="a"))
    order = list(range(len(drawn)))
    rng.shuffle(order)
    for j in order:
        d = drawn[j]
        iid = f"item_{len(items):03d}"
        n = d["piece"]
        pa, pb = picture(n, d["before"][0]), picture(n, d["after"][0])
        images = [{"img": save(crop(pa, d["before"][1]), f"{iid}_b.jpg"), "caption": "before"},
                  {"img": save(crop(pb, d["after"][1]), f"{iid}_a.jpg"), "caption": "after"},
                  {"img": save(whole(pa, d["before"][1]), f"{iid}_bw.jpg"), "caption": "before, whole picture"},
                  {"img": save(whole(pb, d["after"][1]), f"{iid}_aw.jpg"), "caption": "after, whole picture"}]
        items.append({"id": iid, "kind": "c", "images": images, "columns": 2})
        key.append(dict(d, id=iid, kind="c"))
    key_txt = json.dumps(key, sort_keys=True)
    review_id = hashlib.sha256(key_txt.encode()).hexdigest()
    (out / "data.js").write_text("window.REVIEW = " + json.dumps(
        {"review_id": review_id, "ink": INK, "paper": PAPER, "questions": QUESTIONS, "items": items}) + ";\n")
    shutil.copy(HERE / "review_page.html", out / "index.html")
    (out.parent / "review_key.json").write_text(json.dumps({"review_id": review_id, "items": key}, indent=1))
    summary = {"review_id": review_id, "seed": SEED, "items": len(items),
               "new_target_stretch_items": len(stretches), "join_items": len(drawn), "per_piece": per_piece,
               "join_items_per_piece": {n: sum(1 for d in drawn if d["piece"] == n) for n in names}}
    (HERE / "review_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
