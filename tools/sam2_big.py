"""SAM 2 on big crowds, judged by Nathan's yes / no review (DECISIONS 2026-12-16). Measurement only: nothing here is
used by the product, and nothing in spana/tracking, spana/teams or config/default.yaml is touched.

    python3 -m tools.sam2_big items --packs ~/spana-crowd-label-pack --tracks DIR --dets DIR --out ITEMS.json
    python3 -m tools.sam2_big cut --items ITEMS.json --pieces DIR --out DIR          # the window clips for Modal
    python3 -m tools.sam2_big jobs --items ITEMS.json --out JOBS.json
    python3 -m tools.sam2_big dev-jobs --episodes dev_episodes.json ... --out JOBS.json   # the 21 DEV episodes
    python3 -m tools.sam2_big dev-score ...
    python3 -m tools.sam2_big review --items ITEMS.json --results RESULTS.json --pieces DIR --out ~/spana-crossing-review
    python3 -m tools.sam2_big score --items ITEMS.json --key KEY.json --answers EXPORT.json --out SCORE.json
    python3 -m tools.sam2_big cost ...
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from tools.sam2_big_plan import (Window, addon_items, blind_order, crowd_items, load_config, own_start_index, sam2_answer,
                                 select, size_of, stop1_pick, tracker_answer, tracker_causes, video_job)

CONFIG = Path(__file__).resolve().parents[1] / "config" / "sam2_big_crowds.yaml"


def _load(p):
    return json.loads(Path(p).expanduser().read_text())


def _decisions(p):
    with open(Path(p).expanduser()) as f:
        return [json.loads(line) for line in f if line.strip()]


def packs(root):
    """(name, manifest) of every label-pack folder under root (the windows come from the manifests)."""
    out = []
    for m in sorted(Path(root).expanduser().glob("*/manifest.json")):
        doc = json.loads(m.read_text())
        if doc.get("schema") != "spana.label_pack" or doc.get("split") != "DEV":
            raise SystemExit(f"{m}: not a DEV label pack")
        if len(doc["windows"]) != 1:
            raise SystemExit(f"{m}: expected one window")
        out.append((m.parent.name, doc))
    return out


def windows(a, cfg):
    """Window objects of the label packs, after checking the tracks belong to the pack's video."""
    out = []
    for folder, man in packs(a.packs):
        clip = man["clip"]["name"]
        tdoc = _load(Path(a.tracks) / f"{clip}.tracks.json")
        ddoc = _load(Path(a.dets) / f"{clip}.det.json")
        if tdoc["video"]["sha256"] != man["clip"]["sha256"] or ddoc["video"]["sha256"] != man["clip"]["sha256"]:
            raise SystemExit(f"{clip}: tracks / detections are not of the pack's video")
        dec = _decisions(Path(a.tracks) / f"{clip}.tracks.decisions.jsonl")
        first, end = man["windows"][0]
        out.append((folder, clip, Window(clip, tdoc, ddoc, dec, int(first), int(end), cfg),
                    tdoc["provenance"]["config_sha256"]))
    return out


def cmd_items(a, cfg):
    allitems, left = [], []
    meta = []
    wins = {}
    for folder, clip, w, csha in windows(a, cfg):
        c, cl = crowd_items(w)
        ad, al = addon_items(w, c)
        allitems += c + ad
        left += cl + al
        wins[clip] = w
        meta.append({"folder": folder, "clip": clip, "window": [w.first, w.end], "fps": w.fps, "step": w.step,
                     "tracks_config_sha256": csha})
    keep, over = select(allitems, cfg)
    left += over
    for it in keep:
        w = wins[it["window"]]
        it["tracker"] = tracker_answer(w, it)
        it["tracker_causes"] = tracker_causes(w, it)
        for p in it["people"]:
            p["own_start_index"] = own_start_index(w, p)
            p["followed_s"] = round((it["end"] - p["start"]) / w.fps, 3)
    n = Counter(size_of(len(i["people"])) for i in keep)
    doc = {"schema": "spana.sam2_big_items", "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
           "windows": meta, "items": keep, "left_out": left,
           "summary": {"items": len(keep), "by_size": dict(sorted(n.items())),
                       "by_kind": dict(sorted(Counter(i["kind"] for i in keep).items())),
                       "late_people": sum(p["late"] for i in keep for p in i["people"]),
                       "left_out": dict(sorted(Counter((x.get("kind", "CROWD"), x["reason"]) for x in left).items()))}}
    doc["summary"]["left_out"] = {f"{k} {r}": v for (k, r), v in doc["summary"]["left_out"].items()}
    Path(a.out).write_text(json.dumps(doc, indent=1))
    print(json.dumps(doc["summary"], indent=1))


def cmd_dev_jobs(a, cfg):
    """The 21 recorded DEV episodes with the per-person start (the DEV check of DECISIONS 2026-12-16)."""
    from tools.sam2_big_plan import dev_job, dev_per_person
    from tools.sam2_spike import _labels, _match
    eps = _load(a.episodes)["episodes"]
    out, jobs = [], []
    for ep in eps:
        code = ep["clip"][len("FRESH_"):][:2]
        tdoc = _load(Path(a.tracks_dir) / f"F{code}.trk.json")
        ddoc = _load(Path(a.dets_dir) / f"F{code}_local.det.json")
        e = dev_per_person(ep, tdoc, ddoc, _labels(Path(a.labels) / ep["clip"] / "v1"), cfg["spike"], _match(), cfg)
        out.append(e)
        jobs.append(dev_job(e, f"footage/{ep['clip']}.mp4", cfg))
    Path(a.out_episodes).write_text(json.dumps({"episodes": out}, indent=1))
    Path(a.out_jobs).write_text(json.dumps(jobs))
    moved = sum(o["start"] != e["recorded_start"] for e in out for o in e["objects"])
    common = sum(o["common_start"] for e in out for o in e["objects"])
    print(f"{len(out)} episodes, {sum(len(e['objects']) for e in out)} objects: {moved} with their own start, "
          f"{common} kept the common START, {sum(len(j['frames']) for j in jobs)} frames")


def cmd_dev_score(a, cfg):
    from tools.sam2_spike_plan import ABSTAIN, RIGHT, WRONG, bar, check, score_episode
    eps = _load(a.episodes)["episodes"]
    res = {r["id"]: r for r in _load(a.results)["results"]}
    rows = []
    for e in eps:
        r = res.get(e["id"])
        if r is None or "error" in r:
            rows.append({"id": e["id"], "verdict": ABSTAIN, "error": None if r is None else r["error"], "objects": {}})
            continue
        own = {o["obj"]: o["own_start_index"] for o in e["objects"]}
        checked = check(r["forward"], r["backward"], own, cfg["spike"])
        v = score_episode(checked, {o["obj"]: o["player"] for o in e["objects"]},
                          {int(k): p for k, p in e["end_cand_player"].items()})
        rows.append({"id": e["id"], "type": e["type"], **v, "check": checked, "crop": r["crop"],
                     "attempts": r["attempts"], "gpu_s": r["gpu_s"]})
    verdicts = [x["verdict"] for x in rows]
    summary = {"episodes": len(rows), "RIGHT": verdicts.count(RIGHT), "WRONG": verdicts.count(WRONG),
               "ABSTAIN": verdicts.count(ABSTAIN), "bar_words": bar(verdicts),
               "objects": dict(Counter(v for x in rows for v in x["objects"].values())),
               "forward_only": dict(Counter(x.get("forward_only_verdict") for x in rows)),
               "abstain_reasons": dict(Counter(c["abstain_reason"] for x in rows for c in x.get("check", {}).values()
                                               if not c["confident"])),
               "crop_grown": sum(len(x.get("attempts", [])) > 1 for x in rows),
               "not_worse_than_17_0_4": verdicts.count(RIGHT) >= 17 and verdicts.count(WRONG) == 0}
    Path(a.out).write_text(json.dumps({"summary": summary, "episodes": rows}, indent=1, default=str))
    print(json.dumps(summary, indent=1))


def cmd_cut(a, cfg):
    """The window clips for Modal: frames [first, end) of each pack's piece, H.264, every frame kept; the first,
    middle and last frame are compared with the piece (mean absolute difference)."""
    import subprocess

    import cv2
    import numpy as np
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    for folder, man in packs(a.packs):
        clip = man["clip"]["name"]
        src = Path(a.pieces).expanduser() / f"{clip}.mp4"
        if hashlib.sha256(src.read_bytes()).hexdigest() != man["clip"]["sha256"]:
            raise SystemExit(f"{src}: not the pack's video")
        first, end = man["windows"][0]
        fps = man["clip"]["fps"]
        dst = out / f"{clip}_{first}_{end}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{(first - 0.5) / fps:.6f}", "-i", str(src),
                        "-frames:v", str(end - first), "-map", "0:v:0", "-c:v", "libx264", "-crf", "12",
                        "-preset", "fast", "-pix_fmt", "yuv420p", "-fps_mode", "passthrough", str(dst)], check=True)
        cs, cd = cv2.VideoCapture(str(src)), cv2.VideoCapture(str(dst))
        n = int(cd.get(cv2.CAP_PROP_FRAME_COUNT))
        diffs = []
        for k in (0, (end - first) // 2, end - first - 1):
            cs.set(cv2.CAP_PROP_POS_FRAMES, first + k)
            cd.set(cv2.CAP_PROP_POS_FRAMES, k)
            ok1, x = cs.read()
            ok2, y = cd.read()
            # the neighbours too: a one-frame shift would match a neighbour better
            cs.set(cv2.CAP_PROP_POS_FRAMES, first + k + 1)
            ok3, z = cs.read()
            d0 = float(np.abs(x.astype(int) - y.astype(int)).mean())
            d1 = float(np.abs(z.astype(int) - y.astype(int)).mean()) if ok3 else None
            diffs.append((k, round(d0, 2), None if d1 is None else round(d1, 2)))
            if not (ok1 and ok2) or (d1 is not None and d1 <= d0):
                raise SystemExit(f"{dst}: frame {k} does not line up with {clip} frame {first + k}: {diffs}")
        if n != end - first:
            raise SystemExit(f"{dst}: {n} frames, expected {end - first}")
        print(f"{dst.name}: {n} frames, mean abs diff vs piece (same frame, next frame) {diffs}")


def cmd_jobs(a, cfg):
    doc = _load(a.items)
    wins = {m["clip"]: m for m in doc["windows"]}
    w_objs = {clip: w for _f, clip, w, _s in windows(a, cfg)}
    jobs = []
    for it in doc["items"]:
        m = wins[it["window"]]
        jobs.append(video_job(w_objs[it["window"]], it, f"footage/{it['window']}_{m['window'][0]}_{m['window'][1]}.mp4",
                              cfg))
    if a.only:
        jobs = [j for j in jobs if j["id"] in set(a.only.split(","))]
    Path(a.out).write_text(json.dumps(jobs))
    print(f"{len(jobs)} jobs, {sum(len(j['frames']) for j in jobs)} frames, "
          f"{sum(len(j['frames']) * len(j['objects']) for j in jobs)} object-frames")


def cmd_stop1(a, cfg):
    print(",".join(stop1_pick(_load(a.items)["items"], cfg["seed"])))


def cmd_key(a, cfg):
    """The answer key: per item with a SAM 2 result, the blind order and both answers with their causes. Kept off the
    review page."""
    items = _load(a.items)["items"]
    jobs = {j["id"]: j for j in _load(a.jobs)}
    res = {}
    for r in a.results:
        res.update({x["id"]: x for x in _load(r)["results"]})
    key = {}
    for it in items:
        if it["id"] not in res:
            continue
        sam, causes = sam2_answer(it, jobs[it["id"]], res[it["id"]], cfg)
        one, two = blind_order(it["id"], cfg["seed"])
        key[it["id"]] = {"answer1": one, "answer2": two, "answers": {"SAM2": sam, "TRACKER": it["tracker"]},
                         "causes": {"SAM2": causes, "TRACKER": it["tracker_causes"]}}
    Path(a.out).write_text(json.dumps({"schema": "spana.sam2_big_key", "seed": cfg["seed"], "key": key}, indent=1))
    print(f"{len(key)} items in the key -> {a.out}")


def cmd_pictures(a, cfg):
    """One sheet per item (STOP 1): BEFORE, the strip, Answer 1 | Answer 2 in the key's blind order."""
    import cv2

    from tools.sam2_big_view import item_pictures, needed_frames, read_frames, sheet
    doc = _load(a.items)
    wins = {m["clip"]: m for m in doc["windows"]}
    jobs = {j["id"]: j for j in _load(a.jobs)}
    key = _load(a.key)["key"]
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    for it in doc["items"]:
        if it["id"] not in set(a.only.split(",")):
            continue
        k, job, m = key[it["id"]], jobs[it["id"]], wins[it["window"]]
        frames = read_frames(str(Path(a.pieces).expanduser() / f"{it['window']}.mp4"), 0, needed_frames(it, job, cfg))
        pics = item_pictures(it, job, [k["answers"][k["answer1"]], k["answers"][k["answer2"]]], frames, m["fps"], cfg)
        dst = out / f"{it['id']}.png"
        cv2.imwrite(str(dst), sheet(it, pics, cfg))
        print(dst)


def review_items(doc: dict, key: dict, cfg: dict) -> tuple:
    """(page items in item order, left out): an item is on the page when at least one of its answers placed someone;
    the page items carry no source (SAM 2 / tracker), only Answer 1 / Answer 2 in the key's blind order."""
    from tools.sam2_big_plan import LETTERS
    page, left = [], []
    for it in doc["items"]:
        k = key.get(it["id"])
        if k is None:
            left.append({"id": it["id"], "kind": it["kind"], "reason": "NO_SAM2_RESULT"})
            continue
        ans = [k["answers"][k["answer1"]], k["answers"][k["answer2"]]]
        if not any(a is not None for x in ans for a in x.values()):
            left.append({"id": it["id"], "kind": it["kind"], "people": len(it["people"]),
                         "reason": "NEITHER_ANSWER_PLACED_ANYONE"})
            continue
        pal = cfg["palette"]
        page.append({"id": it["id"], "kind": it["kind"],
                     "people": [{"letter": p["letter"], "late": bool(p["late"]), "followed_s": p["followed_s"],
                                 "colour": pal[LETTERS.index(p["letter"]) % len(pal)]} for p in it["people"]],
                     "answers": [{"placed": [L for L in a if a[L] is not None],
                                  "not_placed": [L for L in a if a[L] is None]} for a in ans]})
    return page, left


def cmd_review(a, cfg):
    """The review folder: index.html + data.js + JPEGs. Opens by double-click; answers saved in the browser as they
    are given; one Export button. The key stays where it is (not copied into the folder)."""
    import cv2

    from tools.sam2_big_view import _scaled, item_pictures, needed_frames, read_frames
    doc = _load(a.items)
    wins = {m["clip"]: m for m in doc["windows"]}
    jobs = {j["id"]: j for j in _load(a.jobs)}
    key = _load(a.key)["key"]
    page, left = review_items(doc, key, cfg)
    out = Path(a.out).expanduser()
    (out / "img").mkdir(parents=True, exist_ok=True)
    q = [cv2.IMWRITE_JPEG_QUALITY, int(cfg["page_jpeg_quality"])]
    byid = {i["id"]: i for i in doc["items"]}
    for pg in page:
        it, k, job, m = byid[pg["id"]], key[pg["id"]], jobs[pg["id"]], wins[byid[pg["id"]]["window"]]
        frames = read_frames(str(Path(a.pieces).expanduser() / f"{it['window']}.mp4"), 0, needed_frames(it, job, cfg))
        pics = item_pictures(it, job, [k["answers"][k["answer1"]], k["answers"][k["answer2"]]], frames, m["fps"], cfg)
        base = f"img/{it['id']}"
        pg["before"] = []
        for n, (t, Ls, late, img) in enumerate(pics["before"]):
            cv2.imwrite(str(out / f"{base}_b{n}.jpg"), img, q)
            pg["before"].append({"t": t, "letters": Ls, "late": late, "img": f"{base}_b{n}.jpg"})
        pg["strip"] = []
        for n, (t, img) in enumerate(pics["strip"]):
            cv2.imwrite(str(out / f"{base}_s{n}.jpg"), img, q)
            pg["strip"].append({"t": t, "img": f"{base}_s{n}.jpg"})
        cv2.imwrite(str(out / f"{base}_e.jpg"), _scaled(frames[it["end"]], pics["crop"], int(cfg["view_width"]))[0], q)
        pg["end_img"], pg["end_s"] = f"{base}_e.jpg", pics["end_s"]
        for n, (img, _p, _np) in enumerate(pics["after"], 1):
            cv2.imwrite(str(out / f"{base}_a{n}.jpg"), img, q)
            pg["answers"][n - 1]["img"] = f"{base}_a{n}.jpg"
    data = {"items": page, "ink": cfg["ink"], "paper": cfg["paper"], "replay_ms": int(cfg["replay_ms"])}
    data["review_id"] = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    (out / "data.js").write_text("window.REVIEW = " + json.dumps(data) + ";\n")
    (out / "index.html").write_text((Path(__file__).parent / "sam2_review_page.html").read_text())
    slots = sum(1 for p in page for x in p["answers"] if x["placed"])
    summary = {"review_id": data["review_id"], "items_on_page": len(page), "answers_to_judge": slots,
               "left_out": dict(Counter(f"{x['kind']} {x['reason']}" for x in left)),
               "left_out_people": dict(Counter(size_of(x.get("people", 0)) for x in left))}
    (out.parent / (out.name + "_summary.json")).write_text(json.dumps({**summary, "left": left}, indent=1))
    print(json.dumps(summary, indent=1))


def cmd_score(a, cfg):
    """ONE scoring run on Nathan's export: the export is frozen first (copied with its sha256 next to the score)."""
    from tools.sam2_big_plan import answers_of, score
    raw = Path(a.answers).expanduser().read_bytes()
    export = json.loads(raw)
    items = _load(a.items)["items"]
    key = _load(a.key)["key"]
    review = _load(a.review_summary)
    if export.get("review_id") != review["review_id"]:
        raise SystemExit("the export is not of this review page")
    on_page = [i for i in items if i["id"] in key]
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    frozen = out / "answers_frozen.json"
    if frozen.exists():
        raise SystemExit(f"{frozen} exists: one scoring run only")
    frozen.write_bytes(raw)
    s = score(on_page, key, answers_of(export, [i["id"] for i in on_page]), cfg)
    s["answers_sha256"] = hashlib.sha256(raw).hexdigest()
    s["answered"] = len(export.get("answers", []))
    s["slots"] = export.get("slots")
    (out / "score.json").write_text(json.dumps(s, indent=1))
    print(json.dumps({k: s[k] for k in ("bar", "bar_without_short_late", "answered", "slots")}, indent=1))


def cmd_cost(a, cfg):
    """GPU-seconds of the item runs, US$ per GPU-second (config/sam2_spike.yaml), and 90 minutes on 1 and 10 GPUs,
    scaled by GPU-seconds per second of window footage (the five crowd windows: a crowd-heavy sample)."""
    rows = []
    for r in a.results:
        rows += [x for x in _load(r)["results"] if "error" not in x]
    gpu = sum(x["gpu_s"] for x in rows)
    wall = sum(x["wall_s"] for x in rows)
    footage_s = sum((m["window"][1] - m["window"][0]) / m["fps"] for m in _load(a.items)["windows"])
    rate = cfg["spike"]["usd_per_gpu_hour"] / 3600.0
    per_s = wall / footage_s
    match = 90 * 60 * per_s
    out = {"jobs": len(rows), "gpu_s_sam2": round(gpu, 1), "container_s": round(wall, 1), "footage_s": footage_s,
           "usd_per_gpu_s": rate, "rate_source": cfg["spike"]["usd_rate_source"],
           "container_s_per_footage_s": round(per_s, 2),
           "match_90min": {"gpu_s": round(match), "usd": round(match * rate, 2),
                           "hours_on_1_gpu": round(match / 3600, 2), "hours_on_10_gpus": round(match / 36000, 2)}}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(CONFIG))
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("items")
    p.add_argument("--packs", required=True)
    p.add_argument("--tracks", required=True)
    p.add_argument("--dets", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("dev-jobs")
    p.add_argument("--episodes", required=True)
    p.add_argument("--tracks-dir", required=True)
    p.add_argument("--dets-dir", required=True)
    p.add_argument("--labels", default="data/labels")
    p.add_argument("--out-episodes", required=True)
    p.add_argument("--out-jobs", required=True)
    p = sub.add_parser("dev-score")
    p.add_argument("--episodes", required=True)
    p.add_argument("--results", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("cut")
    p.add_argument("--packs", required=True)
    p.add_argument("--pieces", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("jobs")
    p.add_argument("--items", required=True)
    p.add_argument("--packs", required=True)
    p.add_argument("--tracks", required=True)
    p.add_argument("--dets", required=True)
    p.add_argument("--only", default="")
    p.add_argument("--out", required=True)
    p = sub.add_parser("stop1")
    p.add_argument("--items", required=True)
    p = sub.add_parser("key")
    p.add_argument("--items", required=True)
    p.add_argument("--jobs", required=True)
    p.add_argument("--results", required=True, nargs="+")
    p.add_argument("--out", required=True)
    p = sub.add_parser("pictures")
    p.add_argument("--items", required=True)
    p.add_argument("--jobs", required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--pieces", required=True)
    p.add_argument("--only", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("score")
    p.add_argument("--items", required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--review-summary", required=True)
    p.add_argument("--answers", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("cost")
    p.add_argument("--items", required=True)
    p.add_argument("--results", required=True, nargs="+")
    p.add_argument("--out", required=True)
    p = sub.add_parser("review")
    p.add_argument("--items", required=True)
    p.add_argument("--jobs", required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--pieces", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    {"items": cmd_items, "dev-jobs": cmd_dev_jobs, "dev-score": cmd_dev_score, "cut": cmd_cut,
     "jobs": cmd_jobs, "stop1": cmd_stop1, "key": cmd_key, "pictures": cmd_pictures,
     "review": cmd_review, "score": cmd_score, "cost": cmd_cost}[a.cmd](a, cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
