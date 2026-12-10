"""Build the detector retraining dataset: dataset version 3 + the reviewed Game 2 TRAIN-clip frames (DECISIONS 2026-12-09).

    python -m tools.retrain_dataset pull  --export EXPORT_DIR --reviewer NAME --out RECORD_DIR
    python -m tools.retrain_dataset build --g2-labels RECORD_DIR/g2_labels_<stamp>.json --g2-images EXPORT_DIR/images \
        --export-json EXPORT_DIR/export.json \
        --version-record records/roboflow_version/version_3.json --out DATASET_DIR

`pull`  reads the reviewed annotation of every exported frame from the review project (config/detector_retrain.yaml
        `project`; never the main project) and freezes it as `g2_labels_<stamp>.json` (no pixels). Refused unless
        every frame of the export is in the project's Dataset (the reviewer's approval), has a readable annotation
        with only the configured classes inside the picture, and comes from a TRAIN clip. Prints what the review
        changed against the pre-drawn boxes. Frozen labels are never edited: a later review is a new file.
`build` writes the COCO folder `tools.detector_train check` accepts:
          train = version 3's train frames + the Game 2 frames;  valid = version 3's valid frames (unchanged: the
          run's checkpoint is chosen on them);  test = version 3's platform test frames (never scored).
        Version 3 comes from its frozen label snapshot (sha256 checked against the version record) and the verified
        original pictures (sha256 recorded at upload). Game 2 pictures are checked by sha256 against the labels.
        A Game 2 frame whose reviewed ball boxes do not agree with the frozen ball label it was pre-drawn from is
        LEFT OUT (Nathan, DECISIONS 2026-12-09): ball box removed or added, more than one, or beyond the scorer's
        radius (config/ball_score.yaml) of the label. Same ball, tighter box: kept with the reviewed box.
        Nothing is resized: the trainer resizes. Writes `dataset.json` (sources, counts, left-out frames, sha256s).
Nothing is trained or uploaded here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import yaml

from spana.dataset.config import DatasetConfig, authorize, load_dataset_config
from spana.dataset.review_flags import boxes_from_annotation
from tools import retrain_frames as rf
from tools.detector_train import ANNOTATIONS, SPLITS, check_dataset
from tools.detector_train import load_config as load_train_config

REPO = Path(__file__).resolve().parents[1]
LABELS = ("spana.retrain_g2_labels", "1.0.0")
EDGE_TOL_PX = 1.0          # as tools/roboflow_preflight.py: a saved box on the border can round just outside it


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------------------------------------------------ pull
def reviewed_frame(f: dict, listed, raw: dict, classes: Sequence[str]) -> dict:
    """The frozen entry of one exported frame from its project record, or ValueError saying why it is refused."""
    if listed is None:
        raise ValueError("not in the review project")
    if not listed.in_dataset:
        raise ValueError("not approved into the project's Dataset")
    if listed.metadata.get("image_sha256") != f["sha256"] or (listed.width, listed.height) != (f["width"], f["height"]):
        raise ValueError("the project's picture is not the exported frame")
    boxes = boxes_from_annotation(raw.get("annotation"))
    for b in boxes:
        x1, y1, x2, y2 = b["box"]
        if b["class"] not in classes:
            raise ValueError(f"class {b['class']!r} is not a configured class")
        if not (x1 < x2 and y1 < y2 and x1 >= -EDGE_TOL_PX and y1 >= -EDGE_TOL_PX
                and x2 <= f["width"] + EDGE_TOL_PX and y2 <= f["height"] + EDGE_TOL_PX):
            raise ValueError("a box is empty or outside the picture")
    if not boxes:
        raise ValueError("no boxes at all (every frame has persons)")
    clip = lambda v, hi: round(min(max(v, 0.0), float(hi)), 2)                                  # noqa: E731
    return {"name": f["name"], "id": listed.id, "clip": f["clip"], "frame": f["frame"], "sha256": f["sha256"],
            "width": f["width"], "height": f["height"], "buckets": f["buckets"], "state": f["state"],
            "boxes": [{"class": b["class"], "box": [clip(b["box"][0], f["width"]), clip(b["box"][1], f["height"]),
                                                    clip(b["box"][2], f["width"]), clip(b["box"][3], f["height"])]}
                      for b in boxes]}


def review_changes(export_frames: Sequence[dict], frozen: Sequence[dict], ball: str, move_px: float = 3.0) -> dict:
    """What the review changed against the pre-drawn boxes (counts only; a report, not a gate)."""
    centre = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)                                    # noqa: E731
    out = {"frames": len(frozen), "frames_changed": 0, "boxes_before": {}, "boxes_after": {},
           "ball_removed": 0, "ball_added": 0, "ball_moved": 0, "frames_with_two_balls": 0}
    by = {f["name"]: f for f in export_frames}
    for g in frozen:
        e = by[g["name"]]
        for key, boxes in (("boxes_before", e["boxes"]), ("boxes_after", g["boxes"])):
            for b in boxes:
                out[key][b["class"]] = out[key].get(b["class"], 0) + 1
        sig = lambda bs: sorted((b["class"], *[round(v) for v in b["box"]]) for b in bs)        # noqa: E731
        out["frames_changed"] += sig(e["boxes"]) != sig(g["boxes"])
        eb = [b["box"] for b in e["boxes"] if b["class"] == ball]
        gb = [b["box"] for b in g["boxes"] if b["class"] == ball]
        out["frames_with_two_balls"] += len(gb) > 1
        out["ball_removed"] += bool(eb) and not gb
        out["ball_added"] += bool(gb) and not eb
        if eb and gb:
            (ax, ay), (bx, by_) = centre(eb[0]), centre(gb[0])
            out["ball_moved"] += ((ax - bx) ** 2 + (ay - by_) ** 2) ** 0.5 > move_px
    return out


def open_review_project(cfg: rf.RetrainConfig, dcfg: DatasetConfig):
    from spana.dataset.rf_project import RoboflowProject
    from spana.secrets import load_secret
    r = dcfg.roboflow
    return RoboflowProject(api_url=r.api_url, workspace=r.workspace, project=cfg.project,
                           api_key=load_secret(r.api_key_env), timeout_s=dcfg.audit.fetch_timeout_s,
                           rate_limit_retries=r.rate_limit_retries, rate_limit_wait_s=r.rate_limit_wait_s,
                           rate_limit_max_wait_s=r.rate_limit_max_wait_s, batch_timeout_s=dcfg.splits.batch_timeout_s)


def cmd_pull(a: argparse.Namespace) -> int:
    cfg, dcfg = rf.load_config(a.retrain_config), load_dataset_config(a.dataset_config)
    rf.check_project(cfg, dcfg)
    authorize(dcfg, cfg.match_id, rf.LICENCE_SPLIT, third_party=True)
    if not a.reviewer.strip():
        raise SystemExit("refusing: --reviewer NAME is needed (who reviewed the frames)")
    d = Path(a.export).expanduser()
    doc = json.loads((d / "export.json").read_text())
    frames = rf.checked_frames(doc, cfg)
    log = json.loads((d / "upload_log.json").read_text())
    project = open_review_project(cfg, dcfg)
    listing = {i.id: i for i in project.list_images(dcfg.audit.page_size, attempts=dcfg.audit.search_attempts,
                                                    wait_s=dcfg.audit.search_wait_s)}
    frozen, problems = [], []
    for f in frames:
        image_id = (log.get(f["name"]) or {}).get("id")
        try:
            frozen.append(reviewed_frame(f, listing.get(image_id), project.get_image(image_id) if image_id in listing else {},
                                         dcfg.classes))
        except ValueError as e:
            problems.append(f"{f['name']}: {e}")
    if problems:
        print(f"refusing: {len(problems)} of {len(frames)} frames are not ready:")
        for p in problems[:15]:
            print("  " + p)
        return 3
    changes = review_changes(frames, frozen, dcfg.detector.ball_classes[0])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    rec = {"schema": LABELS[0], "schema_version": LABELS[1], "created_utc": stamp, "project": cfg.project,
           "match_id": cfg.match_id, "reviewer": a.reviewer.strip(), "classes": list(dcfg.classes),
           "export_sha256": sha256_bytes((d / "export.json").read_bytes()), "review_changes": changes,
           "rule": "Frozen as read from the review project. Never edit; a later review is a new file.",
           "frames": frozen}
    path = out / f"g2_labels_{stamp}.json"
    path.write_text(json.dumps(rec, indent=1, sort_keys=True))
    print(json.dumps(changes, indent=1, sort_keys=True))
    print(f"frozen: {path} sha256 {sha256_bytes(path.read_bytes())}")
    return 0


# ----------------------------------------------------------------------------------------------------- build
def ball_disagreement(exported: dict, reviewed: dict, ball: str, score_cfg: dict) -> Optional[str]:
    """Why the reviewed ball boxes of a frame do not agree with the frozen ball label it was pre-drawn from
    (`exported`: the frame in export.json), or None when they agree."""
    label = [b["box"] for b in exported["boxes"] if b["class"] == ball]
    got = [b["box"] for b in reviewed["boxes"] if b["class"] == ball]
    if len(label) > 1:
        raise SystemExit(f"refusing: {exported['name']} was exported with more than one ball box")
    if len(got) > 1:
        return "more than one ball box"
    if not label:
        return "ball box added where the label has no visible ball" if got else None
    if not got:
        return "ball box removed"
    (ax, ay), (bx, by) = rf.centre(label[0]), rf.centre(got[0])
    if ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5 > rf.hit_radius(label[0], exported["height"], score_cfg):
        return "ball box at a different place"
    return None


def coco(frames: Sequence[dict], categories: Sequence[str]) -> dict:
    """COCO document in the layout of a Roboflow export: id 0 unused, the classes follow in the given order."""
    ids = {c: i + 1 for i, c in enumerate(categories)}
    images, anns = [], []
    for n, f in enumerate(sorted(frames, key=lambda f: f["file_name"])):
        images.append({"id": n, "file_name": f["file_name"], "width": f["width"], "height": f["height"]})
        for b in f["boxes"]:
            x1, y1, x2, y2 = (min(max(v, 0.0), hi) for v, hi in zip(b["box"], (f["width"], f["height"]) * 2))
            anns.append({"id": len(anns), "image_id": n, "category_id": ids[b["class"]], "iscrowd": 0,
                         "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                         "area": round((x2 - x1) * (y2 - y1), 2)})
    return {"categories": [{"id": 0, "name": "spana", "supercategory": "none"}]
            + [{"id": i, "name": c, "supercategory": "spana"} for c, i in ids.items()],
            "images": images, "annotations": anns}


def plan(v3_frames: Sequence[dict], g2_frames: Sequence[dict], train_clips, expected_splits: Dict[str, int]) -> Dict[str, List[dict]]:
    """split -> frames ({file_name, width, height, boxes, source...}). Refuses anything off the recorded split."""
    out: Dict[str, List[dict]] = {s: [] for s in SPLITS}
    for f in v3_frames:
        if f["split"] not in out or not f["annotated"] or f["error"]:
            raise SystemExit(f"refusing: version frame {f['name']} has split {f['split']!r} or no usable annotation")
        out[f["split"]].append({"file_name": f["name"], "width": f["width"], "height": f["height"], "boxes": f["boxes"],
                                "source": "version", "id": f["id"]})
    got = {s: len(v) for s, v in out.items()}
    if got != expected_splits:
        raise SystemExit(f"refusing: the label snapshot has {got}, the version record says {expected_splits}")
    for f in g2_frames:
        if f["clip"] not in train_clips:
            raise SystemExit(f"refusing: {f['name']} is not a frame of a TRAIN clip in detector_retrain.train_clips")
        out["train"].append({"file_name": f["name"], "width": f["width"], "height": f["height"], "boxes": f["boxes"],
                             "source": "g2", "sha256": f["sha256"]})
    names = [f["file_name"] for v in out.values() for f in v]
    if len(names) != len(set(names)):
        raise SystemExit("refusing: a file name appears twice in the dataset")
    return out


def cmd_build(a: argparse.Namespace) -> int:
    from spana.dataset.prep import list_all, open_project, verified_image_file
    from spana.secrets import load_secret
    cfg, dcfg, tcfg = rf.load_config(a.retrain_config), load_dataset_config(a.dataset_config), load_train_config(a.train_config)
    out = Path(a.out).expanduser()
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    version = json.loads(Path(a.version_record).read_text())
    labels_path = Path(a.version_record).parent / version["labels_file"]
    if sha256_bytes(labels_path.read_bytes()) != version["labels_sha256"]:
        raise SystemExit(f"refusing: {labels_path} is not the label snapshot of the version record (sha256 differs)")
    g2_raw = Path(a.g2_labels).read_bytes()
    g2 = json.loads(g2_raw)
    if (g2.get("schema"), g2.get("schema_version")) != LABELS or g2["match_id"] != cfg.match_id:
        raise SystemExit(f"{a.g2_labels} is not a {LABELS[0]} {LABELS[1]} file of {cfg.match_id}")
    export_raw = Path(a.export_json).read_bytes()
    if sha256_bytes(export_raw) != g2["export_sha256"]:
        raise SystemExit(f"refusing: {a.export_json} is not the export the labels were reviewed from (sha256 differs)")
    exported = {f["name"]: f for f in json.loads(export_raw)["frames"]}
    score_cfg = yaml.safe_load(Path(a.score_config).read_text())
    left_out = {f["name"]: why for f in g2["frames"]
                if (why := ball_disagreement(exported[f["name"]], f, dcfg.detector.ball_classes[0], score_cfg))}
    kept = [f for f in g2["frames"] if f["name"] not in left_out]
    print(f"Game 2 frames: {len(kept)} kept, {len(left_out)} left out (ball box disagrees with the frozen label)")
    if a.version_only:                 # control dataset: the dataset version alone, same checks, no reviewed frame
        kept, left_out = [], {}
        print("--version-only: no Game 2 frame goes into this dataset (control)")
    split_plan = plan(json.loads(labels_path.read_text())["frames"], kept, cfg.clips(), version["splits"])
    project = open_project(dcfg, load_secret(dcfg.roboflow.api_key_env))
    listing = {i.id: i for i in list_all(dcfg, project)}
    cache, g2_images = REPO / dcfg.paths.image_cache_dir, Path(a.g2_images).expanduser()
    for split, frames in split_plan.items():
        (out / split).mkdir(parents=True)
        for f in frames:
            if f["source"] == "g2":
                data = (g2_images / f["file_name"]).read_bytes()
                if sha256_bytes(data) != f["sha256"]:
                    raise SystemExit(f"refusing: {f['file_name']} is not the reviewed frame (sha256 differs)")
                (out / split / f["file_name"]).write_bytes(data)
            else:
                img = listing.get(f["id"])
                if img is None or img.name != f["file_name"]:
                    raise SystemExit(f"refusing: version frame {f['file_name']} is no longer in the project")
                shutil.copyfile(verified_image_file(project, img, cache), out / split / f["file_name"])
        (out / split / ANNOTATIONS).write_text(json.dumps(coco(frames, tcfg["categories"])))
        print(f"{split}: {len(frames)} frames", flush=True)
    counts = check_dataset(out, tcfg["categories"])
    doc = {"schema": "spana.retrain_dataset", "schema_version": "1.0.0", "counts": counts,
           "version_only": bool(a.version_only),
           "sources": {"version": version["version_id"], "version_labels_sha256": version["labels_sha256"],
                       "g2_labels_sha256": sha256_bytes(g2_raw), "g2_frames": len(kept), "g2_left_out": left_out,
                       "g2_kinds": {b: sum(b in f["buckets"] for f in kept) for b in rf.BUCKETS},
                       "g2_reviewer": g2["reviewer"], "g2_clips": sorted({f["clip"] for f in kept})}}
    (out / "dataset.json").write_text(json.dumps(doc, indent=1, sort_keys=True))
    for s in SPLITS:
        print(f"{s:<6} {counts[s]['images']:>5} images  {counts[s]['boxes']}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("pull", "build"):
        p = sub.add_parser(name)
        p.add_argument("--retrain-config", default=str(rf.DEFAULT_CONFIG))
        p.add_argument("--dataset-config", default=str(REPO / "config" / "roboflow.yaml"))
        p.add_argument("--out", required=True)
        if name == "pull":
            p.add_argument("--export", required=True)
            p.add_argument("--reviewer", required=True)
        else:
            p.add_argument("--train-config", default=str(REPO / "config" / "detector_train.yaml"))
            p.add_argument("--g2-labels", required=True)
            p.add_argument("--g2-images", required=True)
            p.add_argument("--export-json", required=True)
            p.add_argument("--score-config", default=str(REPO / "config" / "ball_score.yaml"))
            p.add_argument("--version-record", required=True)
            p.add_argument("--version-only", action="store_true",
                           help="control dataset: the dataset version alone, no reviewed Game 2 frame")
    a = ap.parse_args(argv)
    return {"pull": cmd_pull, "build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
