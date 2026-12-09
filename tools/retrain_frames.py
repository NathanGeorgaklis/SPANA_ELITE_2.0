"""Frames of the Game 2 TRAIN clips for the detector retraining: select, export with pre-drawn boxes, upload for review.

    python -m tools.retrain_frames select --runs DIR [DIR ...] --out OUT_DIR
    python -m tools.retrain_frames export --selection OUT_DIR/selection.json --out DIR
    python -m tools.retrain_frames upload --export DIR [--limit N] [--dry-run]

DECISIONS 2026-12-09: only the clips in config/detector_retrain.yaml `train_clips` may give a frame; every other clip
is refused before anything is read. No detector is run and nothing is trained here.

`select` reads, per clip, the frozen ball labels (data/ball_labels) and the SAVED documents of the clip's scored run
found in --runs: `<clip>.ball.json` names its ball-detection document by sha256, and `<clip>.det.json` is accepted
only for the same video. It writes `selection.json` (frames, buckets, proposed boxes) and prints a table. No video
is read.
`export` reads each clip video (checked by sha256) and writes the selected frames as JPEGs + `export.json`.
`upload` sends them to the review project (never the main project) with the proposed boxes as an annotation that is
not added to the dataset and not tagged reviewed. It can be stopped and run again.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import yaml

from spana.ball_labels import BallLabel, load_frozen
from spana.config import ConfigError, typed_from_dict
from spana.dataset.config import DatasetConfig, authorize, load_dataset_config

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO / "config" / "detector_retrain.yaml"
CONFIG_VERSION = "1.0.0"
SELECTION = ("spana.retrain_selection", "1.0.0")
EXPORT = ("spana.retrain_export", "1.0.0")
BUCKETS = ("flight", "negative", "ordinary")          # priority order
LICENCE_SPLIT = "dev"                                  # Game 2's split on the licence allow-list


@dataclass(frozen=True)
class RetrainConfig:
    schema_version: str
    match_id: str
    train_clips: Tuple[str, ...]
    flight_min_d_per_frame: float
    ordinary_max_d_per_frame: float
    player_pad_w: float
    below_feet_h: float
    min_gap: Tuple[str, ...]
    min_gap_any: int
    caps: Tuple[str, ...]
    tag_version: str
    tag_bucket_prefix: str
    tag_prelabel: str
    tag_spare_ball: str
    tag_no_ball: str
    batch_prefix: str
    project: str
    roboflow_split: str

    def table(self, entries: Sequence[str], what: str) -> Dict[str, int]:
        out = {}
        for e in entries:
            k, sep, v = e.partition("=")
            if not sep or not v.strip().isdigit() or k.strip() in out:
                raise ConfigError(f"detector_retrain.{what}: {e!r} is not a unique 'name = whole number'")
            out[k.strip()] = int(v)
        if sorted(out) != sorted(BUCKETS):
            raise ConfigError(f"detector_retrain.{what} must name exactly {BUCKETS}")
        return out

    def clips(self) -> Dict[str, str]:
        out = {}
        for e in self.train_clips:
            name, sep, version = e.partition(":")
            if not sep or not name.strip() or not version.strip() or name in out:
                raise ConfigError(f"detector_retrain.train_clips: {e!r} is not a unique 'clip:label version'")
            out[name] = version
        return out


def load_config(path=DEFAULT_CONFIG) -> RetrainConfig:
    cfg = typed_from_dict(RetrainConfig, yaml.safe_load(Path(path).read_text()), "detector_retrain")
    if cfg.schema_version != CONFIG_VERSION:
        raise ConfigError(f"detector_retrain schema_version {cfg.schema_version!r} != {CONFIG_VERSION!r}")
    cfg.table(cfg.min_gap, "min_gap"), cfg.table(cfg.caps, "caps")
    if not cfg.clips():
        raise ConfigError("detector_retrain.train_clips is empty")
    tags = (cfg.tag_version, cfg.tag_bucket_prefix, cfg.tag_prelabel, cfg.tag_spare_ball, cfg.tag_no_ball)
    if any(not t.strip() or t.startswith(("match:", "split:")) for t in tags) or not cfg.batch_prefix.strip():
        raise ConfigError("detector_retrain: tags must be non-empty and not match: / split: tags")
    if not (0 < cfg.ordinary_max_d_per_frame < cfg.flight_min_d_per_frame) or cfg.min_gap_any < 1 \
            or cfg.player_pad_w < 0 or cfg.below_feet_h < 0:
        raise ConfigError("detector_retrain: speeds, gaps or paddings out of range")
    if not cfg.project.strip() or "/" in cfg.project or cfg.roboflow_split != "train":
        raise ConfigError("detector_retrain.project must be a project slug and roboflow_split 'train'")
    return cfg


def check_project(cfg: RetrainConfig, dcfg: DatasetConfig) -> None:
    if cfg.project in (dcfg.roboflow.project, dcfg.dev_bench.project):
        raise ConfigError("detector_retrain.project must not be the main project or the DEV benchmark project")


# ------------------------------------------------------------------------------------------------- selection
def centre(b: Sequence[float]) -> Tuple[float, float]:
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def hit_radius(box: Optional[Sequence[float]], height: int, score_cfg: dict) -> float:
    """The scorer's radius (config/ball_score.yaml): the one meaning of "the same ball" in this repository."""
    floor = score_cfg["hit_radius_frac_height"] * height
    if box is None:
        return floor
    return max(floor, score_cfg["hit_radius_box_scale"] * max(box[2] - box[0], box[3] - box[1]) / 2)


def on_person(c: Tuple[float, float], persons: Sequence[Sequence[float]], cfg: RetrainConfig) -> bool:
    for x1, y1, x2, y2 in persons:
        mx = cfg.player_pad_w * (x2 - x1)
        if x1 - mx <= c[0] <= x2 + mx and y1 <= c[1] <= y2 + cfg.below_feet_h * (y2 - y1):
            return True
    return False


def speed(labels: Dict[int, BallLabel], f: int, step: int) -> Optional[float]:
    """Ball diameters per VIDEO frame since the previous labelled frame; None when either is not VISIBLE."""
    lab, prev = labels[f], labels.get(f - step)
    if lab.state != "VISIBLE" or prev is None or prev.state != "VISIBLE":
        return None
    dia = max(1.0, min(lab.box[2] - lab.box[0], lab.box[3] - lab.box[1]))
    return math.dist(centre(prev.box), centre(lab.box)) / step / dia


def frame_buckets(lab: BallLabel, spd: Optional[float], balls: Sequence[Sequence[float]],
                  persons: Sequence[Sequence[float]], height: int, cfg: RetrainConfig, score_cfg: dict) -> List[str]:
    """Buckets one labelled frame belongs to. `balls`: saved ball boxes [x1, y1, x2, y2, ...]; `persons`: boxes."""
    if lab.state not in ("VISIBLE", "OUT"):
        return []                                           # HIDDEN / UNSURE: what is visible there is not certain
    false_on_person = False
    for b in balls:
        c = centre(b)
        if lab.state == "VISIBLE" and math.dist(c, centre(lab.box)) <= hit_radius(lab.box, height, score_cfg):
            continue                                        # the labelled ball
        if any(math.dist(c, centre(o)) <= hit_radius(o, height, score_cfg) for o in lab.other_balls):
            continue                                        # a spare ball: a real ball, not a look-alike
        false_on_person = false_on_person or on_person(c, persons, cfg)
    out = []
    if spd is not None and spd >= cfg.flight_min_d_per_frame:
        out.append("flight")
    if false_on_person:
        out.append("negative")
    if lab.state == "VISIBLE" and spd is not None and spd < cfg.ordinary_max_d_per_frame and not false_on_person:
        out.append("ordinary")
    return out


def thin(cands: Dict[str, Dict[str, List[int]]], cfg: RetrainConfig) -> Dict[str, Dict[int, List[str]]]:
    """cands: clip -> bucket -> candidate frames. Returns clip -> frame -> buckets taken for (priority order, the
    spacing rules, then the caps: a bucket above its cap keeps evenly spread picks in (clip, frame) order)."""
    gap, caps = cfg.table(cfg.min_gap, "min_gap"), cfg.table(cfg.caps, "caps")
    taken: Dict[str, Dict[int, List[str]]] = {c: {} for c in cands}
    for bucket in BUCKETS:
        picks: List[Tuple[str, int]] = []
        for clip in sorted(cands):
            last = None
            for f in sorted(cands[clip].get(bucket, [])):
                if f in taken[clip]:
                    taken[clip][f].append(bucket)            # already a frame of the set: it also shows this
                    last = f
                    continue
                if last is not None and f - last < gap[bucket]:
                    continue
                if any(abs(f - g) < cfg.min_gap_any for g in taken[clip]) or any(
                        c == clip and abs(f - g) < cfg.min_gap_any for c, g in picks):
                    continue
                picks.append((clip, f))
                last = f
        already = sum(bucket in b for fr in taken.values() for b in fr.values())
        room = max(0, caps[bucket] - already)
        if len(picks) > room:
            picks = [picks[int(i * len(picks) / room)] for i in range(room)]
        for clip, f in picks:
            taken[clip][f] = [bucket]
    return taken


def proposed_boxes(lab: BallLabel, person_dets: Sequence[Sequence[float]], class_names: Sequence[str],
                   person_classes: Sequence[str], ball_class: str, confidence: float) -> List[dict]:
    boxes = [{"class": class_names[int(d[5])], "box": [round(float(v), 2) for v in d[:4]], "score": round(float(d[4]), 4),
              "source": "detector v1, saved run"}
             for d in person_dets if d[4] >= confidence and class_names[int(d[5])] in person_classes]
    if lab.state == "VISIBLE":
        boxes.append({"class": ball_class, "box": [round(float(v), 2) for v in lab.box], "score": None,
                      "source": "frozen ball label"})
    return boxes


def find_doc(runs: Sequence[Path], name: str, kind: str, *, sha256: Optional[str] = None,
             video_sha256: Optional[str] = None) -> Tuple[dict, str]:
    """The saved `<name>.<kind>.json` in --runs with this sha256 (or, for person detections, of this video)."""
    for d in runs:
        p = d / f"{name}.{kind}.json"
        if not p.is_file():
            continue
        raw = p.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if sha256 is not None and sha != sha256:
            continue
        doc = json.loads(raw)
        if video_sha256 is not None and doc["video"]["sha256"] != video_sha256:
            continue
        return doc, sha
    raise SystemExit(f"refusing: no {name}.{kind}.json of the scored run in {[str(r) for r in runs]}")


def select_clip(name: str, version: str, runs: Sequence[Path], labels_root: Path, cfg: RetrainConfig,
                dcfg: DatasetConfig, score_cfg: dict) -> dict:
    rec, labels = load_frozen(labels_root / name / version)
    frozen = json.loads((labels_root / name / version / "FROZEN.json").read_text())
    ball_doc, ball_sha = find_doc(runs, name, "ball")
    balldet, balldet_sha = find_doc(runs, name, "balldet", sha256=ball_doc["detections_sha256"])
    video = balldet["video"]
    if video["sha256"] != frozen["clip"]["sha256"]:
        raise SystemExit(f"refusing: {name}: the scored run's video is not the labelled clip (sha256 differs)")
    det, det_sha = find_doc(runs, name, "det", video_sha256=video["sha256"])
    names = det["model"]["class_names"]
    if det["model"]["weights_sha256"] != balldet["model"]["weights_sha256"]:
        raise SystemExit(f"refusing: {name}: person and ball documents come from different weights")
    persons = {f["frame"]: f["detections"] for f in det["frames"]}
    balls = {f["frame"]: f["detections"] for f in balldet["frames"]}
    step, conf = int(rec["frame_step"]), dcfg.detector.confidence
    pclasses = dcfg.detector.person_classes
    frames = {}
    for f in sorted(labels):
        pd = [d for d in persons.get(f, []) if d[4] >= conf and names[int(d[5])] in pclasses]
        b = frame_buckets(labels[f], speed(labels, f, step), balls.get(f, []), [d[:4] for d in pd],
                          video["height"], cfg, score_cfg)
        if b:
            frames[f] = {"buckets": b, "speed": speed(labels, f, step), "state": labels[f].state,
                         "spare_ball": bool(labels[f].other_balls),
                         "boxes": proposed_boxes(labels[f], persons.get(f, []), names, pclasses,
                                                 dcfg.detector.ball_classes[0], conf)}
    return {"clip": name, "label_version": version, "labels_sha256": frozen["record_sha256"], "video": video,
            "documents": {"ball": ball_sha, "balldet": balldet_sha, "det": det_sha},
            "weights_sha256": det["model"]["weights_sha256"], "candidates": frames}


def build_selection(clips: Sequence[dict], cfg: RetrainConfig) -> List[dict]:
    cands = {c["clip"]: {b: [f for f, v in c["candidates"].items() if b in v["buckets"]] for b in BUCKETS} for c in clips}
    taken = thin(cands, cfg)
    out = []
    for c in clips:
        short = "_".join(c["clip"].split("_")[:2])
        for f in sorted(taken[c["clip"]]):
            v = c["candidates"][f]
            tags = [cfg.tag_version, cfg.tag_prelabel] + [cfg.tag_bucket_prefix + b for b in v["buckets"]]
            if v["spare_ball"]:
                tags.append(cfg.tag_spare_ball)
            if v["state"] != "VISIBLE":
                tags.append(cfg.tag_no_ball)
            out.append({"name": f"{short}_f{f:06d}.jpg", "clip": c["clip"], "frame": f, "match_id": cfg.match_id,
                        "source_sha256": c["video"]["sha256"], "state": v["state"], "buckets": v["buckets"],
                        "taken_for": taken[c["clip"]][f],
                        "speed_d_per_frame": None if v["speed"] is None else round(v["speed"], 3),
                        "boxes": v["boxes"], "tags": tags})
    return out


def table(frames: Sequence[dict], clips: Sequence[dict]) -> str:
    rows = ["clip          frames  flight  negative  ordinary  no-ball  person boxes"]
    def row(label, fr):                                                                        # noqa: E306
        n = lambda b: sum(b in f["buckets"] for f in fr)                                         # noqa: E731
        return (f"{label:<13} {len(fr):>6}  {n('flight'):>6}  {n('negative'):>8}  {n('ordinary'):>8}  "
                f"{sum(f['state'] != 'VISIBLE' for f in fr):>7}  {sum(len(f['boxes']) - (f['state'] == 'VISIBLE') for f in fr):>12}")
    for c in clips:
        rows.append(row("_".join(c["clip"].split("_")[:2]), [f for f in frames if f["clip"] == c["clip"]]))
    rows.append(row("ALL", frames))
    return "\n".join(rows)


def cmd_select(a: argparse.Namespace) -> int:
    cfg, dcfg = load_config(a.retrain_config), load_dataset_config(a.dataset_config)
    authorize(dcfg, cfg.match_id, LICENCE_SPLIT, third_party=False)
    score_cfg = yaml.safe_load(Path(a.score_config).read_text())
    out = Path(a.out).expanduser()
    if (out / "selection.json").exists():
        raise SystemExit(f"refusing to overwrite {out / 'selection.json'}")
    runs = [Path(r).expanduser() for r in a.runs]
    clips = [select_clip(n, v, runs, Path(a.labels).expanduser(), cfg, dcfg, score_cfg) for n, v in cfg.clips().items()]
    frames = build_selection(clips, cfg)
    doc = {"schema": SELECTION[0], "schema_version": SELECTION[1], "match_id": cfg.match_id, "frames": frames,
           "clips": [{k: v for k, v in c.items() if k != "candidates"} | {
               "candidates": {b: sum(b in v["buckets"] for v in c["candidates"].values()) for b in BUCKETS}} for c in clips],
           "config_sha256": hashlib.sha256(Path(a.retrain_config).read_bytes()).hexdigest(),
           "person_confidence": dcfg.detector.confidence}
    out.mkdir(parents=True, exist_ok=True)
    (out / "selection.json").write_text(json.dumps(doc, indent=1, sort_keys=True))
    print(table(frames, clips))
    print("candidates before thinning: " + ", ".join(
        f"{b} {sum(c['candidates'][b] for c in doc['clips'])}" for b in BUCKETS))
    print(f"selection: {out / 'selection.json'}")
    return 0


# ---------------------------------------------------------------------------------------------------- export
def checked_frames(doc: dict, cfg: RetrainConfig) -> List[dict]:
    """The frames of a selection / export, refused unless every one comes from a TRAIN clip of the config."""
    allowed = cfg.clips()
    for f in doc["frames"]:
        if f["clip"] not in allowed or f["match_id"] != cfg.match_id:
            raise SystemExit(f"refusing: {f['name']} is not a frame of a TRAIN clip in detector_retrain.train_clips")
    return doc["frames"]


def cmd_export(a: argparse.Namespace) -> int:
    import cv2
    from spana.video import VideoSource
    cfg, dcfg = load_config(a.retrain_config), load_dataset_config(a.dataset_config)
    authorize(dcfg, cfg.match_id, LICENCE_SPLIT, third_party=False)
    sel = json.loads(Path(a.selection).expanduser().read_text())
    if (sel.get("schema"), sel.get("schema_version")) != SELECTION:
        raise SystemExit(f"{a.selection} is not a {SELECTION[0]} {SELECTION[1]} file")
    frames_in = checked_frames(sel, cfg)
    out = Path(a.out).expanduser()
    if (out / "export.json").exists():
        raise SystemExit(f"refusing to overwrite {out / 'export.json'}")
    (out / "images").mkdir(parents=True, exist_ok=True)
    frames = []
    for c in sel["clips"]:
        wanted = {f["frame"]: f for f in frames_in if f["clip"] == c["clip"]}
        if not wanted:
            continue
        src = VideoSource(c["video"]["path"])
        if src.meta.sha256 != c["video"]["sha256"]:
            raise SystemExit(f"refusing: {c['video']['path']} is not the labelled clip (sha256 differs)")
        print(f"{c['clip']}: {len(wanted)} frames", flush=True)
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
            frames.append({**f, "timestamp_s": round(float(t), 6), "width": w, "height": h,
                           "sha256": hashlib.sha256(data).hexdigest()})
        if wanted:
            raise SystemExit(f"{c['video']['path']} ended before frames {sorted(wanted)[:5]}")
    frames.sort(key=lambda f: f["name"])
    doc = {"schema": EXPORT[0], "schema_version": EXPORT[1], "classes": list(dcfg.classes), "frames": frames,
           "match_id": cfg.match_id,
           "selection_sha256": hashlib.sha256(Path(a.selection).expanduser().read_bytes()).hexdigest()}
    (out / "export.json").write_text(json.dumps(doc, indent=1, sort_keys=True))
    print(f"{len(frames)} frames exported, {sum(len(f['boxes']) for f in frames)} boxes; export: {out / 'export.json'}")
    return 0


# ---------------------------------------------------------------------------------------------------- upload
def yolo(boxes: List[dict], classes: Sequence[str], width: int, height: int):
    lines = [f"{classes.index(b['class'])} {(b['box'][0] + b['box'][2]) / 2 / width:.6f} "
             f"{(b['box'][1] + b['box'][3]) / 2 / height:.6f} {(b['box'][2] - b['box'][0]) / width:.6f} "
             f"{(b['box'][3] - b['box'][1]) / height:.6f}" for b in boxes]
    return "\n".join(lines) + "\n", {str(i): c for i, c in enumerate(classes)}


def upload(doc: dict, images: Path, dcfg: DatasetConfig, cfg: RetrainConfig, uploader, project, log: Dict[str, dict],
           *, limit: int = 0, dry_run: bool = False, save=lambda: None) -> Dict[str, int]:
    """Uploads the frames not yet in `log` (name -> {id, status, annotation}). Returns counts of this call."""
    check_project(cfg, dcfg)
    authorize(dcfg, cfg.match_id, LICENCE_SPLIT, third_party=not dry_run)
    frames = checked_frames(doc, cfg)
    counts = {"uploaded": 0, "duplicate": 0, "skipped": 0, "failed": 0}
    todo = [f for f in frames if log.get(f["name"], {}).get("annotation") not in ("saved", "already_annotated", "none")]
    counts["skipped"] = len(frames) - len(todo)
    for f in todo[:limit or None]:
        path = images / f["name"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != f["sha256"]:
            raise SystemExit(f"refusing: {path} is not the exported frame (sha256 differs)")
        if dcfg.review.reviewed_tag in f["tags"]:
            raise SystemExit("refusing: an exported frame carries the reviewed tag")
        tags = [f"match:{f['match_id']}", f"split:{LICENCE_SPLIT}", f"clip:{f['clip']}"] + list(f["tags"])
        meta = {"match_id": f["match_id"], "split": LICENCE_SPLIT, "clip": f["clip"], "frame_index": f["frame"],
                "timestamp_s": f["timestamp_s"], "video_sha256": f["source_sha256"], "image_sha256": f["sha256"]}
        if dry_run:
            log[f["name"]] = {"id": None, "status": "dry_run", "annotation": None}
            continue
        entry = log.setdefault(f["name"], {"id": None, "status": None, "annotation": None})
        try:
            if not entry["id"]:
                res = uploader.single_upload(image_path=str(path), split=cfg.roboflow_split,
                                             batch_name=f"{cfg.batch_prefix}_{f['clip']}", tag_names=tags,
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
    from spana.dataset.rf_project import RoboflowProject
    from spana.dataset.upload import RoboflowUploader
    from spana.secrets import load_secret
    cfg, dcfg = load_config(a.retrain_config), load_dataset_config(a.dataset_config)
    check_project(cfg, dcfg)
    d = Path(a.export).expanduser()
    doc = json.loads((d / "export.json").read_text())
    if (doc.get("schema"), doc.get("schema_version")) != EXPORT:
        raise SystemExit(f"{d / 'export.json'} is not a {EXPORT[0]} {EXPORT[1]} file")
    log_path = d / "upload_log.json"
    log = json.loads(log_path.read_text()) if log_path.is_file() else {}
    uploader = project = None
    if not a.dry_run:
        key, r = load_secret(dcfg.roboflow.api_key_env), dcfg.roboflow
        uploader = RoboflowUploader(api_url=r.api_url, workspace=r.workspace, project=cfg.project, api_key=key,
                                    timeout_s=r.upload_timeout_s, rate_limit_retries=r.rate_limit_retries,
                                    rate_limit_wait_s=r.rate_limit_wait_s, rate_limit_max_wait_s=r.rate_limit_max_wait_s)
        uploader.check_project(r.project_type)
        project = RoboflowProject(api_url=r.api_url, workspace=r.workspace, project=cfg.project, api_key=key,
                                  timeout_s=dcfg.audit.fetch_timeout_s, rate_limit_retries=r.rate_limit_retries,
                                  rate_limit_wait_s=r.rate_limit_wait_s, rate_limit_max_wait_s=r.rate_limit_max_wait_s,
                                  batch_timeout_s=dcfg.splits.batch_timeout_s)
    counts = upload(doc, d / "images", dcfg, cfg, uploader, project, log, limit=a.limit, dry_run=a.dry_run,
                    save=lambda: None if a.dry_run else log_path.write_text(json.dumps(log, indent=1, sort_keys=True)))
    done = sum(e.get("annotation") in ("saved", "already_annotated", "none") for e in log.values())
    print(f"this run: {counts}; in the project so far: {done} of {len(doc['frames'])} frames"
          + (" (dry run: nothing sent)" if a.dry_run else f"; log: {log_path}"))
    for n, e in [(n, e["error"]) for n, e in sorted(log.items()) if e.get("error") and e.get("annotation") is None][:5]:
        print(f"  failed: {n}: {e}")
    return 1 if counts["failed"] else 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("select", "export", "upload"):
        p = sub.add_parser(name)
        p.add_argument("--retrain-config", default=str(DEFAULT_CONFIG))
        p.add_argument("--dataset-config", default=str(REPO / "config" / "roboflow.yaml"))
        if name == "select":
            p.add_argument("--runs", nargs="+", required=True)
            p.add_argument("--labels", default=str(REPO / "data" / "ball_labels"))
            p.add_argument("--score-config", default=str(REPO / "config" / "ball_score.yaml"))
            p.add_argument("--out", required=True)
        elif name == "export":
            p.add_argument("--selection", required=True)
            p.add_argument("--out", required=True)
        else:
            p.add_argument("--export", required=True)
            p.add_argument("--limit", type=int, default=0)
            p.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    return {"select": cmd_select, "export": cmd_export, "upload": cmd_upload}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
