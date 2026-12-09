"""Train the football detector with the rfdetr library and pick the run's checkpoint (recipe: config/detector_train.yaml).

    python -m tools.detector_train check --dataset DIR
    python -m tools.detector_train train --dataset DIR --out RUN_DIR [--device cuda]
    python -m tools.detector_train pick  --run RUN_DIR --out WEIGHTS.pth [--prune]

`check`  the dataset is a COCO folder (train / valid / test, each with `_annotations.coco.json`) with exactly the
         configured categories, every image file present, every box inside its image. Nothing is trained.
`train`  runs the library's training with the recipe. Every epoch is kept (`checkpoint_<epoch>.ckpt`), so a stopped
         run continues from its newest epoch when the same command is repeated. Writes `run.json`: recipe sha256,
         the sha256 of the three annotation files, library versions.
`pick`   the epoch with the highest `pick_metric` in the run's metrics.csv (tie: the earlier epoch); its averaged
         (EMA) weights are written as a plain weights file, with `<WEIGHTS>.pick.json` (epoch, value, sha256, the
         table it was picked from). `--prune` then deletes the other epochs' files.
Pass rules, split, seed and run limit: DECISIONS 2026-12-09. This tool never scores anything on MEASURE.
The torch / rfdetr imports happen only inside `train` and `pick`, so the checks and tests run anywhere.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import yaml

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO / "config" / "detector_train.yaml"
SCHEMA = "spana.detector_train_config"
KEYS = {"schema", "schema_version", "variant", "resolution", "rfdetr_version", "categories", "seed", "epochs",
        "early_stopping", "early_stopping_patience", "batch_size", "grad_accum_steps", "lr", "num_workers",
        "augmentations", "pick_metric"}
SPLITS = ("train", "valid", "test")
ANNOTATIONS = "_annotations.coco.json"
# Geometric or blur only. Anything that changes pixel colours is refused: kit colour matters for team classification
# (the same rule as GEOMETRIC_AUGMENTATIONS in spana/dataset/config.py for Roboflow versions).
ALLOWED_AUGMENTATIONS = ("HorizontalFlip", "MotionBlur")
EMA_CALLBACK, EMA_STATE, EMA_PREFIX = "RFDETREMACallback", "average_model_state_dict", "module.model."
CKPT = re.compile(r"^checkpoint_(\d+)\.ckpt$")


def load_config(path=DEFAULT_CONFIG) -> dict:
    """Fail closed: exact key set, sane values, only allowed augmentations."""
    cfg = yaml.safe_load(Path(path).read_text())
    if not isinstance(cfg, dict) or cfg.get("schema") != SCHEMA:
        raise SystemExit(f"{path}: not a {SCHEMA}")
    if set(cfg) != KEYS:
        raise SystemExit(f"{path}: keys {sorted(set(cfg) ^ KEYS)} missing or unknown")
    ints = ("resolution", "seed", "epochs", "early_stopping_patience", "batch_size", "grad_accum_steps", "num_workers")
    if any(not isinstance(cfg[k], int) or isinstance(cfg[k], bool) or cfg[k] < (0 if k == "num_workers" else 1) for k in ints):
        raise SystemExit(f"{path}: {ints} must be whole numbers >= 1 (batch_size is never 'auto')")
    if not isinstance(cfg["early_stopping"], bool) or not isinstance(cfg["lr"], float) or not 0 < cfg["lr"] < 1:
        raise SystemExit(f"{path}: early_stopping must be true / false and lr a number in (0, 1)")
    cats = cfg["categories"]
    if not isinstance(cats, list) or not cats or cats != sorted(set(cats)):
        raise SystemExit(f"{path}: categories must be a sorted list without repeats")
    aug = cfg["augmentations"]
    if not isinstance(aug, dict) or any(k not in ALLOWED_AUGMENTATIONS or not isinstance(v, dict) for k, v in aug.items()):
        raise SystemExit(f"{path}: augmentations may only be {ALLOWED_AUGMENTATIONS} (nothing that changes colour)")
    if not str(cfg["pick_metric"]).startswith("val/"):
        raise SystemExit(f"{path}: pick_metric must be a validation column (val/...)")
    return cfg


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------------------------------- dataset
def check_dataset(root: Path, categories: Sequence[str]) -> dict:
    """Counts per split, or SystemExit naming the first thing wrong. `categories`: the configured class names."""
    out = {}
    names = set()
    for split in SPLITS:
        ann = root / split / ANNOTATIONS
        if not ann.is_file():
            raise SystemExit(f"refusing: {ann} is missing (the dataset needs {SPLITS})")
        doc = json.loads(ann.read_text())
        cats = {c["id"]: c["name"] for c in doc["categories"]}
        if sorted(cats) != list(range(len(categories) + 1)) or [cats[i] for i in range(1, len(cats))] != list(categories):
            raise SystemExit(f"refusing: {ann}: categories must be ids 1.. = {list(categories)} plus the unused id 0, "
                             f"found {cats}")
        images = {i["id"]: i for i in doc["images"]}
        if not images:
            raise SystemExit(f"refusing: {ann}: no images")
        for i in images.values():
            if i["file_name"] in names:
                raise SystemExit(f"refusing: {i['file_name']} is in the dataset twice (a frame is in one split only)")
            names.add(i["file_name"])
            if not (root / split / i["file_name"]).is_file():
                raise SystemExit(f"refusing: {root / split / i['file_name']} is missing")
        boxes = {c: 0 for c in categories}
        for a in doc["annotations"]:
            img = images.get(a["image_id"])
            x, y, w, h = a["bbox"]
            if img is None or a["category_id"] not in cats or a["category_id"] == 0:
                raise SystemExit(f"refusing: {ann}: annotation {a.get('id')} names an unknown image or category")
            if not (w > 0 and h > 0 and x >= -1 and y >= -1 and x + w <= img["width"] + 1 and y + h <= img["height"] + 1):
                raise SystemExit(f"refusing: {ann}: annotation {a.get('id')} has a box outside its image")
            boxes[cats[a["category_id"]]] += 1
        out[split] = {"images": len(images), "boxes": boxes, "annotations_sha256": sha256_file(ann)}
    return out


# ----------------------------------------------------------------------------------------------------- train
def train_kwargs(cfg: dict, dataset: str, out: str, resume: Optional[str]) -> dict:
    """The exact keyword arguments of the library's train() for this recipe."""
    kw = dict(dataset_dir=dataset, output_dir=out, resolution=cfg["resolution"], epochs=cfg["epochs"],
              batch_size=cfg["batch_size"], grad_accum_steps=cfg["grad_accum_steps"], lr=cfg["lr"], seed=cfg["seed"],
              num_workers=cfg["num_workers"], early_stopping=cfg["early_stopping"],
              early_stopping_patience=cfg["early_stopping_patience"], aug_config=dict(cfg["augmentations"]),
              checkpoint_interval=1, tensorboard=False, progress_bar=None)
    if resume:
        kw["resume"] = resume
    return kw


def newest_checkpoint(run: Path) -> Optional[Path]:
    found = sorted((int(m.group(1)), p) for p in run.glob("checkpoint_*.ckpt") if (m := CKPT.match(p.name)))
    return found[-1][1] if found else None


def cmd_train(a: argparse.Namespace) -> int:
    cfg = load_config(a.config)
    dataset, run = Path(a.dataset), Path(a.out)
    counts = check_dataset(dataset, cfg["categories"])
    from importlib.metadata import version
    if version("rfdetr") != cfg["rfdetr_version"]:
        raise SystemExit(f"refusing: rfdetr {version('rfdetr')} is installed, the recipe is for {cfg['rfdetr_version']}")
    record = {"schema": "spana.detector_train_run", "schema_version": "1.0.0", "recipe": cfg,
              "recipe_sha256": sha256_file(Path(a.config)), "dataset": counts,
              "versions": {p: version(p) for p in ("rfdetr", "torch", "torchvision", "albumentations")}}
    run.mkdir(parents=True, exist_ok=True)
    rec_path = run / "run.json"
    if rec_path.is_file():
        old = json.loads(rec_path.read_text())
        if any(old[k] != record[k] for k in ("recipe_sha256", "dataset", "versions")):
            raise SystemExit(f"refusing: {run} was started with another recipe, dataset or library version; "
                             "a changed run is a new run directory")
    rec_path.write_text(json.dumps(record, indent=1, sort_keys=True))
    import rfdetr
    resume = newest_checkpoint(run)
    print(f"dataset: {json.dumps({s: c['images'] for s, c in counts.items()})}; "
          f"{'continuing from ' + resume.name if resume else 'new run'}", flush=True)
    model = getattr(rfdetr, f"RFDETR{cfg['variant'].capitalize()}")()       # the library's COCO start checkpoint
    model.train(device=a.device, **train_kwargs(cfg, str(dataset), str(run), str(resume) if resume else None))
    return 0


# ------------------------------------------------------------------------------------------------------ pick
def epoch_table(metrics_csv: Path, metric: str) -> List[Tuple[int, float]]:
    """(epoch, value) of every epoch that has a value in the metric's column, the last row per epoch winning
    (a continued run writes an epoch it repeats again)."""
    with open(metrics_csv, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or metric not in rows[0]:
        raise SystemExit(f"refusing: {metrics_csv} has no column {metric!r}")
    table: Dict[int, float] = {}
    for r in rows:
        if r[metric] not in ("", None):
            table[int(r["epoch"])] = float(r[metric])
    if not table:
        raise SystemExit(f"refusing: {metrics_csv}: no epoch has a {metric!r} value")
    return sorted(table.items())


def pick_epoch(table: Sequence[Tuple[int, float]]) -> Tuple[int, float]:
    """Highest value; a tie goes to the earlier epoch."""
    return max(table, key=lambda e: (e[1], -e[0]))


def ema_weights(checkpoint: dict) -> dict:
    """The averaged (EMA) model weights of a full epoch checkpoint, keyed like a plain weights file."""
    try:
        state = checkpoint["callbacks"][EMA_CALLBACK][EMA_STATE]
    except (KeyError, TypeError):
        raise SystemExit("refusing: the checkpoint holds no averaged (EMA) weights") from None
    out = {k[len(EMA_PREFIX):]: v for k, v in state.items() if k.startswith(EMA_PREFIX)}
    if not out:
        raise SystemExit("refusing: the checkpoint's averaged weights are not laid out as expected")
    return out


def cmd_pick(a: argparse.Namespace) -> int:
    cfg = load_config(a.config)
    run, out = Path(a.run), Path(a.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    record = json.loads((run / "run.json").read_text())
    if record["recipe_sha256"] != sha256_file(Path(a.config)):
        raise SystemExit("refusing: the run was trained with another recipe than this config file")
    table = epoch_table(run / "metrics.csv", cfg["pick_metric"])
    epoch, value = pick_epoch(table)
    ckpt_path = run / f"checkpoint_{epoch}.ckpt"
    if not ckpt_path.is_file():
        raise SystemExit(f"refusing: {ckpt_path} is missing (was the run pruned already?)")
    import torch
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if int(ckpt["epoch"]) != epoch:
        raise SystemExit(f"refusing: {ckpt_path.name} says it is epoch {ckpt['epoch']}")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": ema_weights(ckpt), "args": ckpt["args"], "model_name": ckpt["model_name"],
                "model_config": ckpt["model_config"], "rfdetr_version": ckpt["rfdetr_version"], "epoch": epoch}, out)
    doc = {"schema": "spana.detector_train_pick", "schema_version": "1.0.0", "metric": cfg["pick_metric"],
           "epoch": epoch, "value": value, "epochs_trained": len(table), "table": [list(e) for e in table],
           "weights_sha256": sha256_file(out), "recipe_sha256": record["recipe_sha256"], "dataset": record["dataset"]}
    Path(str(out) + ".pick.json").write_text(json.dumps(doc, indent=1, sort_keys=True))
    print(f"picked epoch {epoch} of {len(table)} ({cfg['pick_metric']} {value:.4f}); weights {out} "
          f"sha256 {doc['weights_sha256']}")
    if a.prune:
        for p in run.glob("checkpoint_*.ckpt"):
            if p != ckpt_path:
                p.unlink()
        print("other epochs' checkpoints deleted")
    return 0


def cmd_check(a: argparse.Namespace) -> int:
    counts = check_dataset(Path(a.dataset), load_config(a.config)["categories"])
    for s in SPLITS:
        print(f"{s:<6} {counts[s]['images']:>5} images  {counts[s]['boxes']}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "train", "pick"):
        p = sub.add_parser(name)
        p.add_argument("--config", default=str(DEFAULT_CONFIG))
        if name in ("check", "train"):
            p.add_argument("--dataset", required=True)
        if name == "train":
            p.add_argument("--out", required=True)
            p.add_argument("--device", default="cuda")
        if name == "pick":
            p.add_argument("--run", required=True)
            p.add_argument("--out", required=True)
            p.add_argument("--prune", action="store_true")
    a = ap.parse_args(argv)
    return {"check": cmd_check, "train": cmd_train, "pick": cmd_pick}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
