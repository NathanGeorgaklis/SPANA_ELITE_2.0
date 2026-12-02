"""Export the selected mined frames as full pictures, pre-label them, and upload them to the project UNREVIEWED.

    python -m tools.detector_frames export --selection SELECTION.json --model-record M --runtime torch --device mps --out DIR
    python -m tools.detector_frames upload --export DIR [--limit N] [--dry-run]

`export` reads each source video named in the selection (checked by sha256), writes every selected frame as a JPEG
(named as in the selection), runs detector v1 on it and writes `export.json`: per frame its sha256, the proposed boxes
and its tags. Nothing leaves the machine.

`upload` sends each exported frame to the Roboflow project with its match / split tags and its proposed boxes as an
annotation that is NOT added to the dataset and NOT tagged reviewed: a person reviews every frame in the project.
`check` (after the review) compares the project's reviewed labels with the reviewer's marks.
It refuses a match that is not a licensed TRAIN match with third-party processing confirmed. It can be stopped and run
again: a frame already uploaded (upload_log.json) is skipped.

The proposed boxes are a starting point, never a label (rules in config/detector_select.yaml). Only the match ball is
ever proposed as `ball`; a spare ball or look-alike the reviewer marked is never pre-boxed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from spana.dataset.config import DatasetConfig, authorize, load_dataset_config
from tools import detector_select as ds

REPO = Path(__file__).resolve().parents[1]
SCHEMA = ("spana.detector_frames_export", "1.0.0")
MATCH_BALL = "match ball"


def slug(bucket: str) -> str:
    return bucket.replace("/", "-").replace(" ", "-")


def _on(center: Sequence[float], mark: dict, cfg: ds.SelectConfig) -> bool:
    r = max(cfg.mark_radius_factor * mark["diameter"], cfg.mark_radius_min_px)
    return math.dist(center, mark["center"]) <= r


def propose(dets: List[dict], marks: List[dict], ball_classes: Sequence[str], confidence: float,
            cfg: ds.SelectConfig, width: int, height: int) -> dict:
    """Proposed boxes and tags of one frame. `dets`: [{class, box [x1, y1, x2, y2], score}] of the full frame.
    Persons at `confidence`; at most one ball box, and never on a spare-ball / look-alike mark."""
    boxes = [{**d, "source": "detector"} for d in dets if d["class"] not in ball_classes and d["score"] >= confidence]
    balls = [d for d in dets if d["class"] in ball_classes]
    centre = lambda d: ((d["box"][0] + d["box"][2]) / 2, (d["box"][1] + d["box"][3]) / 2)        # noqa: E731
    negative = [m for m in marks if m["bucket"] != MATCH_BALL]
    positive = [m for m in marks if m["bucket"] == MATCH_BALL]
    free = [d for d in balls if not any(_on(centre(d), m, cfg) for m in negative)]
    tags = [cfg.tag_version, cfg.tag_prelabel] + sorted({cfg.tag_mark_prefix + slug(m["bucket"]) for m in marks})
    ball = None
    if positive:
        m = positive[0]
        near = sorted((d for d in free if _on(centre(d), m, cfg)), key=lambda d: -d["score"])
        if near:
            ball = {**near[0], "source": "detector at the match-ball mark"}
        elif not any(_on(m["center"], n, cfg) for n in negative):
            h = m["diameter"] / 2
            x, y = m["center"]
            box = [max(0.0, x - h), max(0.0, y - h), min(float(width), x + h), min(float(height), y + h)]
            ball = {"class": ball_classes[0], "box": [round(v, 2) for v in box], "score": None,
                    "source": "interpolated mark" if m["hint"] else "tiled detection at the mark"}
            if m["hint"]:
                tags.append(cfg.tag_hint_ball)
    else:
        best = sorted((d for d in free if d["score"] >= confidence), key=lambda d: -d["score"])
        if best:
            ball = {**best[0], "source": "detector, on no mark"}
    if ball is None:
        tags.append(cfg.tag_no_ball_box)
    else:
        boxes.append(ball)
    return {"boxes": boxes, "tags": tags}


def yolo(boxes: List[dict], classes: Sequence[str], width: int, height: int):
    lines = [f"{classes.index(b['class'])} {(b['box'][0] + b['box'][2]) / 2 / width:.6f} "
             f"{(b['box'][1] + b['box'][3]) / 2 / height:.6f} {(b['box'][2] - b['box'][0]) / width:.6f} "
             f"{(b['box'][3] - b['box'][1]) / height:.6f}" for b in boxes]
    return "\n".join(lines) + "\n", {str(i): c for i, c in enumerate(classes)}


def _train_only(dcfg: DatasetConfig, match_ids, third_party: bool) -> None:
    for m in sorted(set(match_ids)):
        authorize(dcfg, m, "train", third_party=third_party)                 # refuses DEV / EVAL / unlisted
        if m not in dcfg.preflight.expected():
            raise SystemExit(f"refusing: {m} has no split in preflight.split_matches")


# ---------------------------------------------------------------------------------------------------- export
def cmd_export(a: argparse.Namespace) -> int:
    import cv2
    from spana.config import load_config as load_spana_config
    from spana.video import VideoSource
    from tools.diagnostics import ball_tiling_fp as fp
    cfg, dcfg = ds.load_config(a.select_config), load_dataset_config(a.dataset_config)
    sel = json.loads(Path(a.selection).expanduser().read_text())
    if (sel.get("schema"), sel.get("schema_version")) != ds.SCHEMA:
        raise SystemExit(f"{a.selection} is not a {ds.SCHEMA[0]} {ds.SCHEMA[1]} file")
    _train_only(dcfg, (f["match_id"] for f in sel["frames"]), third_party=False)
    out = Path(a.out).expanduser()
    if (out / "export.json").exists():
        raise SystemExit(f"refusing to overwrite {out / 'export.json'}")
    (out / "images").mkdir(parents=True, exist_ok=True)
    videos = {r["video"]["sha256"]: r["video"]["path"] for r in sel["provenance"]["runs"]}
    spana_cfg = load_spana_config(a.config)
    detector, ball_classes = fp._detector(a, spana_cfg.ball, spana_cfg)
    names = list(detector.class_names)
    frames = []
    for sha in sorted({f["source_sha256"] for f in sel["frames"]}):
        wanted = {f["frame"]: f for f in sel["frames"] if f["source_sha256"] == sha}
        src = VideoSource(videos[sha])
        if src.meta.sha256 != sha:
            raise SystemExit(f"refusing: {videos[sha]} is not the video the frames were mined from (sha256 differs)")
        print(f"{Path(videos[sha]).name}: {len(wanted)} frames", flush=True)
        for i, t, img in src.frames(0, max(wanted) + 1):
            f = wanted.pop(i, None)
            if f is None:
                continue
            ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), dcfg.sampling.jpeg_quality])
            if not ok:
                raise SystemExit(f"JPEG encoding failed for {f['name']}")
            data = buf.tobytes()
            (out / "images" / f["name"]).write_bytes(data)
            h, w = img.shape[:2]
            dets = [{"class": names[d.class_id], "box": [round(float(v), 2) for v in d.box], "score": round(float(d.score), 4)}
                    for d in detector.detect(img)]
            frames.append({**f, "timestamp_s": round(float(t), 6), "width": w, "height": h,
                           "sha256": hashlib.sha256(data).hexdigest(),
                           **propose(dets, f["marks"], ball_classes, dcfg.detector.confidence, cfg, w, h)})
        if wanted:
            raise SystemExit(f"{videos[sha]} ended before frames {sorted(wanted)[:5]} (decode stopped early)")
    frames.sort(key=lambda f: f["name"])
    doc = {"schema": SCHEMA[0], "schema_version": SCHEMA[1], "classes": list(dcfg.classes), "frames": frames,
           "selection_sha256": hashlib.sha256(Path(a.selection).expanduser().read_bytes()).hexdigest(),
           "model": detector.model_id, "confidence": dcfg.detector.confidence}
    (out / "export.json").write_text(json.dumps(doc, indent=1, sort_keys=True))
    print(summary(doc, cfg))
    print(f"export: {out / 'export.json'}")
    return 0


def summary(doc: dict, cfg: ds.SelectConfig) -> str:
    fr = doc["frames"]
    n = lambda tag: sum(tag in f["tags"] for f in fr)                                            # noqa: E731
    per = {s: sum(f["split"] == s for f in fr) for s in sorted({f["split"] for f in fr})}
    return (f"{len(fr)} frames exported ({', '.join(f'{k} {v}' for k, v in per.items())}); a ball box is proposed on "
            f"{len(fr) - n(cfg.tag_no_ball_box)} ({n(cfg.tag_hint_ball)} of them an interpolated position), none on "
            f"{n(cfg.tag_no_ball_box)}; {sum(len(f['boxes']) for f in fr)} boxes in all")


# ---------------------------------------------------------------------------------------------------- upload
def upload(doc: dict, images: Path, dcfg: DatasetConfig, cfg: ds.SelectConfig, uploader, project, log: Dict[str, dict],
           *, limit: int = 0, dry_run: bool = False, save=lambda: None) -> Dict[str, int]:
    """Uploads the frames not yet in `log` (name -> {id, status, annotation}). Returns counts of this call."""
    _train_only(dcfg, (f["match_id"] for f in doc["frames"]), third_party=not dry_run)
    splits = dcfg.preflight.expected()
    counts = {"uploaded": 0, "duplicate": 0, "skipped": 0, "failed": 0}
    todo = [f for f in doc["frames"] if log.get(f["name"], {}).get("annotation") not in ("saved", "already_annotated", "none")]
    counts["skipped"] = len(doc["frames"]) - len(todo)
    for f in todo[:limit or None]:
        path = images / f["name"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != f["sha256"]:
            raise SystemExit(f"refusing: {path} is not the exported frame (sha256 differs)")
        if splits[f["match_id"]] != f["split"]:
            raise SystemExit(f"refusing: {f['name']} is marked {f['split']}, its match is {splits[f['match_id']]}")
        if dcfg.review.reviewed_tag in f["tags"]:
            raise SystemExit("refusing: an exported frame carries the reviewed tag")
        tags = [f"match:{f['match_id']}", f"split:{f['split']}"] + list(f["tags"])
        meta = {"match_id": f["match_id"], "split": "train", "frame_index": f["frame"], "timestamp_s": f["timestamp_s"],
                "video_sha256": f["source_sha256"], "image_sha256": f["sha256"], "mined": True}
        if dry_run:
            log[f["name"]] = {"id": None, "status": "dry_run", "annotation": None}
            continue
        entry = log.setdefault(f["name"], {"id": None, "status": None, "annotation": None})
        try:
            if not entry["id"]:
                res = uploader.single_upload(image_path=str(path), split=f["split"],
                                             batch_name=f"{cfg.batch_prefix}_{f['match_id']}", tag_names=tags,
                                             metadata=meta, num_retry_uploads=dcfg.roboflow.upload_retries)
                entry["id"], entry["status"] = str(res["image"]["id"]), ("duplicate" if res["image"]["duplicate"] else "uploaded")
            if f["boxes"]:
                content, labelmap = yolo(f["boxes"], doc["classes"], f["width"], f["height"])
                entry["annotation"] = project.save_annotation(entry["id"], name=Path(f["name"]).stem + ".txt",
                                                              content=content, labelmap=labelmap, add_to_dataset=False)
            else:
                entry["annotation"] = "none"
            counts[entry["status"]] += 1
        except Exception as e:                                                # the clients redact the key themselves
            entry["error"] = f"{type(e).__name__}: {e}"[:300]
            counts["failed"] += 1
        save()
    return counts


def cmd_upload(a: argparse.Namespace) -> int:
    from spana.dataset.prep import open_project, open_uploader
    from spana.secrets import load_secret
    cfg, dcfg = ds.load_config(a.select_config), load_dataset_config(a.dataset_config)
    d = Path(a.export).expanduser()
    doc = json.loads((d / "export.json").read_text())
    if (doc.get("schema"), doc.get("schema_version")) != SCHEMA:
        raise SystemExit(f"{d / 'export.json'} is not a {SCHEMA[0]} {SCHEMA[1]} file")
    log_path = d / "upload_log.json"
    log = json.loads(log_path.read_text()) if log_path.is_file() else {}
    uploader = project = None
    if not a.dry_run:
        key = load_secret(dcfg.roboflow.api_key_env)
        uploader, project = open_uploader(dcfg, key), open_project(dcfg, key)
        uploader.check_project(dcfg.roboflow.project_type)
    counts = upload(doc, d / "images", dcfg, cfg, uploader, project, log, limit=a.limit, dry_run=a.dry_run,
                    save=lambda: None if a.dry_run else log_path.write_text(json.dumps(log, indent=1, sort_keys=True)))
    done = sum(e.get("annotation") in ("saved", "already_annotated", "none") for e in log.values())
    print(f"this run: {counts}; in the project so far: {done} of {len(doc['frames'])} frames"
          + (" (dry run: nothing sent)" if a.dry_run else f"; log: {log_path}"))
    bad = [(n, e["error"]) for n, e in sorted(log.items()) if e.get("error") and e.get("annotation") is None]
    for n, e in bad[:5]:
        print(f"  failed: {n}: {e}")
    return 1 if counts["failed"] else 0


# ------------------------------------------------------------------------------------------------ sign-off
def sign_off(doc: dict, log: Dict[str, dict], dcfg: DatasetConfig, cfg: ds.SelectConfig, project, *, reviewer: str,
             confirm: str, done: Dict[str, list]) -> Dict[str, int]:
    """Sets the review tag on the uploaded mined frames ON THE REVIEWER'S STATEMENT that they checked every frame,
    and the spare-ball tag on the frames whose reviewed marks include a spare ball. The dataset tools themselves
    never set the review tag (spana/dataset/guard.py); this is the person's sign-off, recorded with their name.
    `done` (name -> tags set) makes a second run skip what is finished."""
    if confirm != cfg.signoff_phrase or not reviewer.strip():
        raise SystemExit(f'refusing: sign-off needs --reviewer NAME and --confirm "{cfg.signoff_phrase}"')
    _train_only(dcfg, (f["match_id"] for f in doc["frames"]), third_party=True)
    counts = {"tagged": 0, "spare_ball": 0, "skipped": 0, "already_in_project": 0, "failed": 0}
    for f in doc["frames"]:
        entry = log.get(f["name"]) or {}
        if entry.get("status") == "duplicate":
            counts["already_in_project"] += 1
            continue
        if not entry.get("id"):
            raise SystemExit(f"refusing: {f['name']} was never uploaded")
        if f["name"] in done:
            counts["skipped"] += 1
            continue
        tags = [dcfg.review.reviewed_tag] + ([cfg.tag_spare_ball] if any(m["bucket"] == "spare ball" for m in f["marks"]) else [])
        try:
            project.update_tags(entry["id"], add=tags)
        except Exception as e:
            counts["failed"] += 1
            print(f"  failed: {f['name']}: {type(e).__name__}: {str(e)[:200]}")
            continue
        done[f["name"]] = tags
        counts["tagged"] += 1
        counts["spare_ball"] += len(tags) > 1
    return counts


def cmd_sign_off(a: argparse.Namespace) -> int:
    import datetime as dt
    from spana.dataset.prep import open_project
    from spana.secrets import load_secret
    cfg, dcfg = ds.load_config(a.select_config), load_dataset_config(a.dataset_config)
    d = Path(a.export).expanduser()
    doc, log = json.loads((d / "export.json").read_text()), json.loads((d / "upload_log.json").read_text())
    path = d / "signoff.json"
    rec = json.loads(path.read_text()) if path.is_file() else {"frames": {}}
    project = open_project(dcfg, load_secret(dcfg.roboflow.api_key_env))
    try:
        counts = sign_off(doc, log, dcfg, cfg, project, reviewer=a.reviewer, confirm=a.confirm, done=rec["frames"])
    finally:
        rec.update({"reviewer": a.reviewer, "statement": a.confirm, "tool": "tools.detector_frames sign-off",
                    "utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")})
        path.write_text(json.dumps(rec, indent=1, sort_keys=True))
    print(f"this run: {counts}; signed off so far: {len(rec['frames'])} frames "
          f"({sum(len(t) > 1 for t in rec['frames'].values())} tagged {cfg.tag_spare_ball}); record: {path}")
    return 1 if counts["failed"] else 0


# -------------------------------------------------------------------------------------------------- repair
def _c(box: Sequence[float]):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def repair_frame(f: dict, label_balls: List[list], cfg: ds.SelectConfig) -> dict:
    """The ball boxes one mined frame should have, from the reviewer's marks. -> {"balls": [box], "tags": [...],
    "actions": [...]}; `balls` equal to `label_balls` and no tags means the frame is left alone.
    The marks are the reviewer's own answers about what is at each place; a model's label never overrides them."""
    pos = [m for m in f["marks"] if m["bucket"] == MATCH_BALL]
    neg = [m for m in f["marks"] if m["bucket"] != MATCH_BALL]
    proposed = next((b for b in f["boxes"] if b["class"] not in ("player", "goalkeeper", "referee")), None)
    out = {"balls": [list(b) for b in label_balls], "tags": [], "actions": []}
    if pos:
        m = pos[0]
        if any(not _on(x["center"], m, cfg) for x in pos[1:]) or any(_on(m["center"], n, cfg) for n in neg):
            out["tags"].append(cfg.tag_fix_ambiguous)
            return out
        near = sorted((b for b in label_balls if _on(_c(b), m, cfg)), key=lambda b: math.dist(_c(b), m["center"]))
        if near:
            out["balls"] = [list(near[0])]
            if len(label_balls) > 1:
                out["actions"].append(f"removed {len(label_balls) - 1} ball box(es) away from the match-ball mark")
            if m["hint"] and proposed and max(abs(u - v) for u, v in zip(proposed["box"], near[0])) <= 1.5:
                out["tags"].append(cfg.tag_fix_position)             # still the interpolated box, never adjusted
        elif proposed is None:
            out["tags"].append(cfg.tag_fix_ambiguous)
        else:
            out["balls"] = [list(proposed["box"])]
            out["actions"].append("restored the ball box at the match-ball mark"
                                  + (f"; removed {len(label_balls)} ball box(es) elsewhere" if label_balls else ""))
            if proposed["source"].startswith("interpolated"):
                out["tags"].append(cfg.tag_fix_position)
        return out
    keep = [list(b) for b in label_balls if not any(_on(_c(b), n, cfg) for n in neg)]
    if len(keep) != len(label_balls):
        out["actions"].append(f"removed {len(label_balls) - len(keep)} ball box(es) on a marked spare ball / look-alike")
    out["balls"] = keep
    agrees = proposed is not None and any(
        math.dist(_c(b), _c(proposed["box"])) <= max(cfg.mark_radius_min_px, proposed["box"][2] - proposed["box"][0])
        for b in keep)
    if len(keep) > 1 or (proposed is not None and not agrees):
        out["tags"].append(cfg.tag_fix_check)
    return out


def repair_plan(doc: dict, labels: dict, log: Dict[str, dict], ball_classes: Sequence[str], cfg: ds.SelectConfig) -> List[dict]:
    by_name = {Path(f["name"]).stem: f for f in labels["frames"]}
    plan = []
    for f in doc["frames"]:
        entry = log.get(f["name"]) or {}
        lab = by_name.get(Path(f["name"]).stem)
        if entry.get("status") == "duplicate" or lab is None:
            continue
        balls = [b["box"] for b in lab["boxes"] if b["class"] in ball_classes]
        r = repair_frame(f, balls, cfg)
        if r["balls"] != [list(b) for b in balls] or r["tags"]:
            others = [b for b in lab["boxes"] if b["class"] not in ball_classes]
            plan.append({"name": f["name"], "id": entry["id"], "width": lab["width"], "height": lab["height"],
                         "rewrite": r["balls"] != [list(b) for b in balls], "tags": r["tags"], "actions": r["actions"],
                         "boxes": others + [{"class": ball_classes[0], "box": b} for b in r["balls"]]})
    return plan


def cmd_repair(a: argparse.Namespace) -> int:
    import collections
    cfg, dcfg = ds.load_config(a.select_config), load_dataset_config(a.dataset_config)
    d = Path(a.export).expanduser()
    doc, log = json.loads((d / "export.json").read_text()), json.loads((d / "upload_log.json").read_text())
    labels_path = Path(a.labels).expanduser()
    plan = repair_plan(doc, json.loads(labels_path.read_text()), log, dcfg.detector.ball_classes, cfg)
    (d / "repair_plan.json").write_text(json.dumps({"labels_file": labels_path.name, "frames": plan}, indent=1, sort_keys=True))
    n = collections.Counter(t for p_ in plan for t in p_["tags"])
    acts = collections.Counter(x.split(";")[0].replace(" 1 ", " N ").replace(" 2 ", " N ") for p_ in plan for x in p_["actions"])
    print(f"{len(plan)} of the mined frames change: {sum(p_['rewrite'] for p_ in plan)} get their ball label rewritten, "
          f"{sum(bool(p_['tags']) for p_ in plan)} are tagged for a person")
    for k, v in sorted(acts.items()):
        print(f"  {v:4d}  {k}")
    for k, v in sorted(n.items()):
        print(f"  {v:4d}  tagged {k}")
    if not a.apply:
        print(f"plan only (nothing sent): {d / 'repair_plan.json'}; add --apply to write it to the project")
        return 0
    from spana.dataset.prep import open_project
    from spana.secrets import load_secret
    _train_only(dcfg, (f["match_id"] for f in doc["frames"]), third_party=True)
    project = open_project(dcfg, load_secret(dcfg.roboflow.api_key_env))
    done_path = d / "repair_log.json"
    done = json.loads(done_path.read_text()) if done_path.is_file() else {}
    failed = 0
    for p_ in [x for x in plan if x["name"] not in done][:a.limit or None]:
        try:
            if p_["rewrite"]:
                if p_["boxes"]:
                    content, labelmap = yolo(p_["boxes"], doc["classes"], p_["width"], p_["height"])
                    name = Path(p_["name"]).stem + ".txt"
                else:
                    name, labelmap = Path(p_["name"]).stem + ".xml", None
                    content = (f"<annotation><filename>{p_['name']}</filename><size><width>{p_['width']}</width>"
                               f"<height>{p_['height']}</height><depth>3</depth></size></annotation>\n")
                res = project.save_annotation(p_["id"], name=name, content=content, labelmap=labelmap,
                                              add_to_dataset=False, overwrite=True)
                if res != "saved":
                    raise RuntimeError(f"annotation not replaced ({res})")
            if p_["tags"]:
                project.update_tags(p_["id"], add=p_["tags"])
            done[p_["name"]] = {"rewrite": p_["rewrite"], "tags": p_["tags"]}
        except Exception as e:
            failed += 1
            print(f"  failed: {p_['name']}: {type(e).__name__}: {str(e)[:200]}")
        done_path.write_text(json.dumps(done, indent=1, sort_keys=True))
    print(f"applied so far: {len(done)} of {len(plan)} frames; failed this run: {failed}; log: {done_path}")
    return 1 if failed else 0


# ------------------------------------------------------------------------- settle the tagged frames on sheets
def sibling_names(doc: dict, labels: dict, sheeted: Sequence[str], ball_classes: Sequence[str], cfg: ds.SelectConfig) -> List[str]:
    """Frames not yet on a sheet whose match-ball mark is the same mined object as a match-ball mark that has no ball
    box on a sheeted frame (the reviewer rejected it), or lies within `sibling_window_s` of one in the same video."""
    by_name = {Path(f["name"]).stem: f for f in labels["frames"]}

    def unboxed(f):
        lab = by_name.get(Path(f["name"]).stem)
        balls = [b["box"] for b in lab["boxes"] if b["class"] in ball_classes] if lab else []
        return [m for m in f["marks"] if m["bucket"] == MATCH_BALL and not any(_on(_c(b), m, cfg) for b in balls)]
    rejected = [(f["source_sha256"], f["timestamp_s"], m["run"], m["object"])
                for f in doc["frames"] if f["name"] in sheeted for m in unboxed(f)]
    out = []
    for f in doc["frames"]:
        if f["name"] in sheeted or Path(f["name"]).stem not in by_name:
            continue
        for m in f["marks"]:
            if m["bucket"] == MATCH_BALL and any(
                    (run, obj) == (m["run"], m["object"]) or (sha == f["source_sha256"] and abs(t - f["timestamp_s"]) <= cfg.sibling_window_s)
                    for sha, t, run, obj in rejected):
                out.append(f["name"])
                break
    return out


def fix_candidates(doc: dict, labels: dict, log: Dict[str, dict], ball_classes: Sequence[str], cfg: ds.SelectConfig,
                   names: Optional[Sequence[str]] = None) -> List[dict]:
    """One numbered candidate per ball position a person must judge: every ball box of the labels, the export's
    detector ball when the labels have nothing there, and a match-ball mark without a ball box. On the frames
    `repair` would tag, or on the frames in `names`."""
    frames = {f["name"]: f for f in doc["frames"]}
    by_name = {Path(f["name"]).stem: f for f in labels["frames"]}
    out = []
    todo = ([{"name": n, "id": log[n]["id"], "tags": ["sibling of a rejected mark"]} for n in names] if names is not None
            else repair_plan(doc, labels, log, ball_classes, cfg))
    for p_ in todo:
        if not p_["tags"]:
            continue
        f = frames[p_["name"]]
        lab = by_name[Path(p_["name"]).stem]
        cands = [("label", b["box"]) for b in lab["boxes"] if b["class"] in ball_classes]
        far = lambda box: all(math.dist(_c(box), _c(b)) > max(cfg.mark_radius_min_px, box[2] - box[0]) for _, b in cands)  # noqa: E731
        proposed = next((b for b in f["boxes"] if b["class"] in ball_classes), None)
        if proposed is not None and far(proposed["box"]):
            cands.append(("export: " + proposed["source"], proposed["box"]))
        for m in f["marks"]:
            h = m["diameter"] / 2
            box = [m["center"][0] - h, m["center"][1] - h, m["center"][0] + h, m["center"][1] + h]
            if m["bucket"] == MATCH_BALL and far(box):
                cands.append(("match-ball mark", box))
        for source, box in cands:
            out.append({"n": len(out) + 1, "name": p_["name"], "id": p_["id"], "frame": f["frame"], "tags": p_["tags"],
                        "source": source, "box": [round(float(v), 2) for v in box]})
    return out


def duplicate_pairs(audit: dict, labels: dict, ball_classes: Sequence[str], cfg: ds.SelectConfig) -> List[dict]:
    """Every (kept, excluded) pair of the audit's near-duplicate groups whose two frames are in the labels, with how
    their ball labels relate: "none" (neither has a ball box), "same" (both, within duplicate_same_ball_px), "moved",
    "one" (only one frame has a ball box)."""
    by_name = {Path(f["name"]).stem: f for f in labels["frames"]}
    balls = lambda f: [b["box"] for b in f["boxes"] if b["class"] in ball_classes]              # noqa: E731
    out = []
    for g in audit["near_duplicates"]["groups"]:
        keep = by_name.get(Path(g["keep_name"]).stem)
        for xid, xname in zip(g["exclude"], g["exclude_names"]):
            x = by_name.get(Path(xname).stem)
            if keep is None or x is None:
                continue
            kb, xb = balls(keep), balls(x)
            rel = ("none" if not kb and not xb else "one" if bool(kb) != bool(xb)
                   else "same" if math.dist(_c(kb[0]), _c(xb[0])) <= cfg.duplicate_same_ball_px else "moved")
            out.append({"keep": g["keep_name"], "keep_id": g["keep"], "exclude": xname, "exclude_id": xid,
                        "relation": rel, "keep_balls": kb, "exclude_balls": xb})
    return out


def pair_candidates(pairs: List[dict], confirmed: Dict[str, list]) -> List[dict]:
    """For each near-duplicate pair where only one frame has a ball box: a crop of that box (unless a person already
    confirmed it on a sheet) and a crop at the same place on the frame without one."""
    out, seen = [], set()

    def add(name, iid, box, source):
        if (name, tuple(box)) not in seen:
            seen.add((name, tuple(box)))
            out.append({"n": len(out) + 1, "name": name, "id": iid, "frame": int(Path(name).stem.rsplit("_f", 1)[-1]),
                        "tags": ["near-duplicate pair"], "source": source, "box": [round(float(v), 2) for v in box]})
    for p_ in pairs:
        if p_["relation"] != "one":
            continue
        has, lacks = (("keep", "exclude") if p_["keep_balls"] else ("exclude", "keep"))
        box = p_[has + "_balls"][0]
        ok = confirmed.get(p_[has])
        if ok is None or max(abs(u - v) for u, v in zip(box, ok)) > 1.5:
            add(p_[has], p_[has + "_id"], box, "label")
        add(p_[lacks], p_[lacks + "_id"], box, "ball box of its near-duplicate " + p_[has])
    return out


def _confirmed(d: Path, ball_classes: Sequence[str]) -> Dict[str, list]:
    """Frame name -> the one ball box a person confirmed as the match ball on a fix sheet (all rounds)."""
    out = {}
    for plan_file in sorted(d.glob("fix*/fix_plan.json")):
        for p_ in json.loads(plan_file.read_text())["frames"]:
            balls = [b["box"] for b in p_["boxes"] if b["class"] in ball_classes]
            if not p_["manual"] and len(balls) == 1 and MATCH_BALL in p_["answers"].values():
                out[p_["name"]] = balls[0]
    return out


def cmd_exclude_duplicates(a: argparse.Namespace) -> int:
    """Tags the near-duplicates that are redundant for the ball (relation none / same) with the project's
    near-duplicate exclusion tag. Refuses while a one-sided pair is left: those are settled on a sheet first."""
    import collections
    cfg, dcfg = ds.load_config(a.select_config), load_dataset_config(a.dataset_config)
    d = Path(a.export).expanduser()
    pairs = duplicate_pairs(json.loads(Path(a.audit).expanduser().read_text()),
                            json.loads(Path(a.labels).expanduser().read_text()), dcfg.detector.ball_classes, cfg)
    n = collections.Counter(p_["relation"] for p_ in pairs)
    todo = sorted({(p_["exclude"], p_["exclude_id"]) for p_ in pairs if p_["relation"] in ("none", "same")})
    print(f"near-duplicate pairs in the labels: {dict(n)}; to set aside: {len(todo)}; kept (ball moved): {n['moved']}")
    if n["one"] and not a.allow_one_sided:
        print(f"{n['one']} pairs still have a ball box on one frame only; settle them (fix-sheet --pairs) or pass "
              "--allow-one-sided after a person has judged them")
        return 3
    if not a.apply:
        print("plan only (nothing sent); add --apply to tag them")
        return 0
    from spana.dataset.prep import open_project
    from spana.secrets import load_secret
    project = open_project(dcfg, load_secret(dcfg.roboflow.api_key_env))
    log_path = d / "excluded_duplicates.json"
    done = json.loads(log_path.read_text()) if log_path.is_file() else {}
    failed = 0
    for name, iid in todo:
        if name in done:
            continue
        try:
            project.update_tags(iid, add=[dcfg.splits.excluded_tag])
            done[name] = iid
        except Exception as e:
            failed += 1
            print(f"  failed: {name}: {type(e).__name__}: {str(e)[:200]}")
        log_path.write_text(json.dumps(done, indent=1, sort_keys=True))
    print(f"tagged {dcfg.splits.excluded_tag} so far: {len(done)} of {len(todo)}; failed this run: {failed}; log: {log_path}")
    return 1 if failed else 0


def parse_fix_answers(text: str, numbers: Sequence[int], cfg: ds.SelectConfig) -> Dict[int, str]:
    """`#3 match ball, #4 off, rest match ball` -> {number: choice}. Every candidate must be answered exactly once."""
    out: Dict[int, str] = {}
    rest = None
    for item in filter(None, (x.strip().rstrip(".").strip() for x in text.replace("\n", ",").split(","))):
        m = re.fullmatch(r"(#\d+|rest)\s+(.+)", item)
        if not m or m[2].lower() not in cfg.fix_choices:
            raise SystemExit(f"cannot read {item!r}; write '#<number> <one of {list(cfg.fix_choices)}>' or 'rest <choice>'")
        if m[1] == "rest":
            rest = m[2].lower()
        elif int(m[1][1:]) in out or int(m[1][1:]) not in numbers:
            raise SystemExit(f"{m[1]} is answered twice or is not a candidate number")
        else:
            out[int(m[1][1:])] = m[2].lower()
    missing = [n for n in numbers if n not in out]
    if missing and rest is None:
        raise SystemExit(f"no answer for {['#%d' % n for n in missing[:20]]}")
    out.update({n: rest for n in missing})
    return out


def fix_plan(cands: List[dict], answers: Dict[int, str], labels: dict, ball_classes: Sequence[str], cfg: ds.SelectConfig) -> List[dict]:
    """Per frame: its ball boxes from the answers. Several `match ball` answers on one frame are the same ball when
    their rings are within two ring-widths of the first (the first, a label box when there is one, is kept);
    otherwise the frame goes to a person (manual), as does a frame with no `match ball` answer and an `off` /
    `unsure` one. Next to a `match ball` answer, `off` / `unsure` on another crop of the frame just means "not this
    one". A manual frame keeps its labels."""
    by_name = {Path(f["name"]).stem: f for f in labels["frames"]}
    frames: Dict[str, List[dict]] = {}
    for c in cands:
        frames.setdefault(c["name"], []).append(c)
    out = []
    for name, cs in frames.items():
        lab = by_name[Path(name).stem]
        ans = [answers[c["n"]] for c in cs]
        balls = [c["box"] for c, a_ in zip(cs, ans) if a_ == MATCH_BALL]
        if balls and all(math.dist(_c(b), _c(balls[0])) <= 2 * max(cfg.mark_radius_min_px, b[2] - b[0], balls[0][2] - balls[0][0])
                         for b in balls[1:]):
            balls = balls[:1]
        now = [b["box"] for b in lab["boxes"] if b["class"] in ball_classes]
        manual = len(balls) > 1 or (not balls and any(a_ in ("off", "unsure") for a_ in ans))
        same = len(balls) == len(now) and all(any(max(abs(u - v) for u, v in zip(x, y)) <= 1.5 for y in now) for x in balls)
        others = [b for b in lab["boxes"] if b["class"] not in ball_classes]
        out.append({"name": name, "id": cs[0]["id"], "width": lab["width"], "height": lab["height"], "manual": manual,
                    "rewrite": not manual and not same, "answers": {f"#{c['n']}": a_ for c, a_ in zip(cs, ans)},
                    "tags": ([cfg.tag_fix_position] if manual else [])
                    + ([cfg.tag_spare_ball] if "spare ball" in ans else []),
                    "boxes": others + [{"class": ball_classes[0], "box": b} for b in (now if manual else balls)]})
    return out


def _write_plan(plan: List[dict], doc: dict, dcfg: DatasetConfig, done_path: Path, limit: int) -> int:
    """Writes the rewrites and tags of a repair / fix plan to the project (resumable). -> frames that failed."""
    from spana.dataset.prep import open_project
    from spana.secrets import load_secret
    _train_only(dcfg, (f["match_id"] for f in doc["frames"]), third_party=True)
    project = open_project(dcfg, load_secret(dcfg.roboflow.api_key_env))
    done = json.loads(done_path.read_text()) if done_path.is_file() else {}
    failed = 0
    for p_ in [x for x in plan if x["name"] not in done and (x["rewrite"] or x["tags"])][:limit or None]:
        try:
            if p_["rewrite"]:
                if p_["boxes"]:
                    content, labelmap = yolo(p_["boxes"], doc["classes"], p_["width"], p_["height"])
                    name = Path(p_["name"]).stem + ".txt"
                else:
                    name, labelmap = Path(p_["name"]).stem + ".xml", None
                    content = (f"<annotation><filename>{p_['name']}</filename><size><width>{p_['width']}</width>"
                               f"<height>{p_['height']}</height><depth>3</depth></size></annotation>\n")
                res = project.save_annotation(p_["id"], name=name, content=content, labelmap=labelmap,
                                              add_to_dataset=False, overwrite=True)
                if res != "saved":
                    raise RuntimeError(f"annotation not replaced ({res})")
            if p_["tags"]:
                project.update_tags(p_["id"], add=p_["tags"])
            done[p_["name"]] = {"rewrite": p_["rewrite"], "tags": p_["tags"]}
        except Exception as e:
            failed += 1
            print(f"  failed: {p_['name']}: {type(e).__name__}: {str(e)[:200]}")
        done_path.write_text(json.dumps(done, indent=1, sort_keys=True))
    todo = sum(1 for x in plan if x["rewrite"] or x["tags"])
    print(f"applied so far: {len(done)} of {todo} frames; failed this run: {failed}; log: {done_path}")
    return failed


def cmd_fix_sheet(a: argparse.Namespace) -> int:
    import cv2
    from tools.diagnostics import ball_tiling_fp as fp
    cfg, dcfg = ds.load_config(a.select_config), load_dataset_config(a.dataset_config)
    d, diag = Path(a.export).expanduser(), fp.load_config()
    doc, log = json.loads((d / "export.json").read_text()), json.loads((d / "upload_log.json").read_text())
    labels_path = Path(a.labels).expanduser()
    labels = json.loads(labels_path.read_text())
    names = None
    if a.pairs:
        cands = pair_candidates(duplicate_pairs(json.loads(Path(a.pairs).expanduser().read_text()), labels,
                                                dcfg.detector.ball_classes, cfg), _confirmed(d, dcfg.detector.ball_classes))
    if a.siblings_of:
        prev = json.loads((d / a.siblings_of / "fix_candidates.json").read_text())["candidates"]
        names = sibling_names(doc, labels, sorted({c["name"] for c in prev}), dcfg.detector.ball_classes, cfg)
    if not a.pairs:
        cands = fix_candidates(doc, labels, log, dcfg.detector.ball_classes, cfg, names)
    out = d / a.round
    if (out / "fix_candidates.json").exists():
        raise SystemExit(f"refusing to overwrite {out / 'fix_candidates.json'}")
    out.mkdir(parents=True, exist_ok=True)
    cells = []
    for c in cands:
        path = d / "images" / c["name"]
        if not path.is_file():                                   # a frame of the base version: the image cache
            path = REPO / dcfg.paths.image_cache_dir / f"{c['id']}.jpg"
        img = cv2.imread(str(path))
        if img is None:
            raise SystemExit(f"cannot read the frame {c['name']} ({path})")
        b = c["box"]
        cells.append(fp.make_cell(f"#{c['n']}", {"frame": c["frame"], "center": list(_c(b)), "w_px": b[2] - b[0],
                                                  "h_px": b[3] - b[1], "score": None}, img, diag))
    sheets = fp.pack_sheets(cells, diag, out, a.round) if cells else []
    (out / "fix_candidates.json").write_text(json.dumps({"labels_file": labels_path.name, "candidates": cands}, indent=1))
    print(f"{len(cands)} crops to judge on {len({c['name'] for c in cands})} frames; answers: {list(cfg.fix_choices)}")
    print(*sheets, sep="\n")
    return 0


def cmd_fix_apply(a: argparse.Namespace) -> int:
    import collections
    cfg, dcfg = ds.load_config(a.select_config), load_dataset_config(a.dataset_config)
    d = Path(a.export).expanduser()
    doc = json.loads((d / "export.json").read_text())
    saved = json.loads((d / a.round / "fix_candidates.json").read_text())
    labels_path = Path(a.labels).expanduser()
    if labels_path.name != saved["labels_file"]:
        raise SystemExit(f"refusing: the sheets were made from {saved['labels_file']}, not {labels_path.name}")
    cands = saved["candidates"]
    answers = parse_fix_answers(Path(a.answers).expanduser().read_text(), [c["n"] for c in cands], cfg)
    plan = fix_plan(cands, answers, json.loads(labels_path.read_text()), dcfg.detector.ball_classes, cfg)
    (d / a.round / "fix_plan.json").write_text(json.dumps({"answers": answers, "frames": plan}, indent=1, sort_keys=True))
    print(f"answers: {dict(collections.Counter(answers.values()))}")
    print(f"{len(plan)} frames: {sum(p_['rewrite'] for p_ in plan)} get their ball label rewritten, "
          f"{sum(not p_['rewrite'] and not p_['manual'] for p_ in plan)} are confirmed as they are, "
          f"{sum(p_['manual'] for p_ in plan)} need a fix by hand")
    r = dcfg.roboflow
    for p_ in plan:
        if p_["manual"]:
            print(f"  by hand: https://app.roboflow.com/{r.workspace}/{r.project}/images/{p_['id']}  {p_['answers']}")
    if not a.apply:
        print("plan only (nothing sent); add --apply to write it to the project")
        return 0
    return 1 if _write_plan(plan, doc, dcfg, d / a.round / f"fix_log_{Path(a.answers).stem}.json", a.limit) else 0


# ---------------------------------------------------------------------------------- check after labelling
def check_labels(doc: dict, labels: dict, log: Dict[str, dict], ball_classes: Sequence[str], cfg: ds.SelectConfig,
                 confirmed: Optional[Dict[str, list]] = None) -> dict:
    """The reviewed labels of the project (tools.roboflow_preflight labels file) against the reviewer's marks.
    Problems (each must be fixed in the project, or the frame left out, before a version is generated):
    a ball box on a marked spare ball / look-alike; two ball boxes on one frame (any frame of the labels).
    Reported, not problems: mined frames that are not in the labels (left out), match-ball frames without a ball box.
    `confirmed` (frame name -> the ball box a person confirmed on a fix sheet): that box is the match ball even when
    it lies on another mark (a ball at a player's boot); any other ball box on the frame is still checked."""
    by_name = {Path(f["name"]).stem: f for f in labels["frames"]}
    balls = lambda f: [b["box"] for b in f.get("boxes") or [] if b["class"] in ball_classes]      # noqa: E731
    out = {"two_ball_boxes": sorted(f["name"] for f in labels["frames"] if len(balls(f)) > 1),
           "ball_on_marked_object": [], "not_in_labels": [], "match_ball_without_box": [], "already_in_project": [],
           "checked": 0, "with_ball_box": 0}
    for f in doc["frames"]:
        if log.get(f["name"], {}).get("status") == "duplicate":
            out["already_in_project"].append(f["name"])
            continue
        lab = by_name.get(Path(f["name"]).stem)
        if lab is None or not lab.get("annotated", True):
            out["not_in_labels"].append(f["name"])
            continue
        out["checked"] += 1
        bb = balls(lab)
        out["with_ball_box"] += bool(bb)
        ok = (confirmed or {}).get(f["name"])
        rest = [b for b in bb if ok is None or max(abs(u - v) for u, v in zip(b, ok)) > 1.5]
        out["confirmed_on_sheet"] = out.get("confirmed_on_sheet", 0) + (len(rest) != len(bb))
        for m in f["marks"]:
            hit = any(_on(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), m, cfg) for b in rest)
            if m["bucket"] != MATCH_BALL and hit:
                out["ball_on_marked_object"].append(f"{f['name']} ({m['bucket']})")
        if any(m["bucket"] == MATCH_BALL for m in f["marks"]) and not bb:
            out["match_ball_without_box"].append(f["name"])
    out["ok"] = not (out["two_ball_boxes"] or out["ball_on_marked_object"])
    return out


def cmd_check(a: argparse.Namespace) -> int:
    cfg, dcfg = ds.load_config(a.select_config), load_dataset_config(a.dataset_config)
    d = Path(a.export).expanduser()
    doc = json.loads((d / "export.json").read_text())
    log = json.loads((d / "upload_log.json").read_text())
    confirmed = _confirmed(d, dcfg.detector.ball_classes)      # the plan of the last `fix-apply` of each round
    res = check_labels(doc, json.loads(Path(a.labels).expanduser().read_text()), log, dcfg.detector.ball_classes, cfg,
                       confirmed)
    print(f"{res.get('confirmed_on_sheet', 0)} ball boxes were confirmed as the match ball on a fix sheet")
    print(f"{res['checked']} mined frames checked against the labels ({res['with_ball_box']} with a ball box); "
          f"{len(res['already_in_project'])} were already in the project; {len(res['not_in_labels'])} are not in the labels")
    for k, title in (("ball_on_marked_object", "PROBLEM: a ball box on a marked spare ball / look-alike"),
                     ("two_ball_boxes", "PROBLEM: two ball boxes on one frame"),
                     ("match_ball_without_box", "note: marked match ball, no ball box in the labels"),
                     ("not_in_labels", "note: mined frames not in the labels (left out of the version)")):
        if res[k]:
            print(f"{title}: {len(res[k])}")
            for n in res[k][:a.show]:
                print("   ", n)
    print("RESULT:", "OK" if res["ok"] else "NOT OK - fix the frames listed as PROBLEM in the project, then run again")
    if a.out:
        Path(a.out).expanduser().write_text(json.dumps(res, indent=1, sort_keys=True))
    return 0 if res["ok"] else 3


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export")
    for k in ("selection", "model-record", "out"):
        ex.add_argument(f"--{k}", required=True)
    ex.add_argument("--runtime", choices=("torch", "onnx"), required=True)
    ex.add_argument("--device", choices=("mps", "cpu"), required=True)
    ex.add_argument("--config", default=str(REPO / "config" / "default.yaml"))
    up = sub.add_parser("upload")
    up.add_argument("--export", required=True)
    up.add_argument("--limit", type=int, default=0, help="upload at most N frames this run (a trial)")
    up.add_argument("--dry-run", action="store_true")
    ck = sub.add_parser("check")
    ck.add_argument("--export", required=True)
    ck.add_argument("--labels", required=True, help="labels_<stamp>.json written by tools.roboflow_preflight")
    ck.add_argument("--show", type=int, default=40)
    ck.add_argument("--out")
    so = sub.add_parser("sign-off")
    so.add_argument("--export", required=True)
    so.add_argument("--reviewer", required=True)
    so.add_argument("--confirm", required=True)
    rp = sub.add_parser("repair")
    rp.add_argument("--export", required=True)
    rp.add_argument("--labels", required=True)
    rp.add_argument("--apply", action="store_true")
    rp.add_argument("--limit", type=int, default=0)
    fs = sub.add_parser("fix-sheet")
    fa = sub.add_parser("fix-apply")
    for q in (fs, fa):
        q.add_argument("--export", required=True)
        q.add_argument("--labels", required=True)
        q.add_argument("--round", default="fix", help="folder of this round of sheets inside the export folder")
    fs.add_argument("--siblings-of", help="an earlier round: sheet the frames next to the marks rejected in it")
    fs.add_argument("--pairs", help="an audit file: sheet the near-duplicate pairs where only one frame has a ball box")
    fa.add_argument("--answers", required=True)
    fa.add_argument("--apply", action="store_true")
    fa.add_argument("--limit", type=int, default=0)
    xd = sub.add_parser("exclude-duplicates")
    for k in ("export", "labels", "audit"):
        xd.add_argument(f"--{k}", required=True)
    xd.add_argument("--apply", action="store_true")
    xd.add_argument("--allow-one-sided", action="store_true",
                    help="the pairs with a ball box on one frame only have been judged by a person and stay as they are")
    for q in (ex, up, ck, so, rp, fs, fa, xd):
        q.add_argument("--select-config", default=str(ds.DEFAULT_CONFIG))
        q.add_argument("--dataset-config", default=str(REPO / "config" / "roboflow.yaml"))
    a = p.parse_args(argv)
    return {"export": cmd_export, "upload": cmd_upload, "check": cmd_check,
            "sign-off": cmd_sign_off, "repair": cmd_repair,
            "fix-sheet": cmd_fix_sheet, "fix-apply": cmd_fix_apply,
            "exclude-duplicates": cmd_exclude_duplicates}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
