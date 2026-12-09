"""Run tools/detector_train.py on a Modal cloud GPU (where: config/modal_detector.yaml; recipe: config/detector_train.yaml).

The dataset lives on the Modal volume `volume_name`; upload it once from the Mac:
    python3 -m modal volume put spana-detector DATASET_DIR datasets/<name>
Check it (no GPU time to speak of), train (repeat the same command to continue a stopped run), pick the checkpoint:
    python3 -m modal run -m tools.modal_detector --dataset datasets/<name> --check-only
    python3 -m modal run --detach -m tools.modal_detector --dataset datasets/<name> --run runs/<name>
    python3 -m modal run -m tools.modal_detector --run runs/<name> --pick-to weights/<name>.pth [--prune]
    python3 -m modal volume get spana-detector weights/<name>.pth .
    python3 -m modal volume get spana-detector weights/<name>.pth.pick.json .
All paths are relative to the volume. A training run costs GPU time: start one only with Nathan's go-ahead, and at
most three (DECISIONS 2026-12-09). tools/detector_train.py keeps its own checks (dataset layout, recipe, versions).
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import modal

from tools.modal_detector_plan import check_argv, load_modal_config, pick_argv, train_argv

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/root"  # tools/, spana/ and config/ sit here
MOUNT = "/vol"
CFG = load_modal_config(ROOT / "config" / "modal_detector.yaml")  # ROOT is REMOTE inside the container
RECIPE = f"{REMOTE}/config/detector_train.yaml"

image = (modal.Image.debian_slim(python_version=CFG["python_version"])
         .apt_install("libgl1", "libglib2.0-0")
         .pip_install(*CFG["packages"])
         .add_local_python_source("tools", "spana")
         .add_local_dir(ROOT / "config", remote_path=f"{REMOTE}/config"))
volume = modal.Volume.from_name(CFG["volume_name"], create_if_missing=True)
app = modal.App(CFG["app_name"], image=image)


def _run(argv) -> None:
    print(" ".join(argv), flush=True)
    try:
        subprocess.run(argv, cwd=REMOTE, check=True)
    finally:
        volume.commit()  # keep the epochs written so far even when training stops with an error


@app.function(gpu=CFG["gpu"], timeout=int(CFG["timeout_minutes"]) * 60, volumes={MOUNT: volume})
def train(dataset: str, run: str) -> None:
    volume.reload()
    _run(train_argv(MOUNT, dataset, run, RECIPE))


@app.function(timeout=3600, volumes={MOUNT: volume})
def pick(run: str, out: str, prune: bool) -> None:
    volume.reload()
    _run(pick_argv(MOUNT, run, out, RECIPE, prune))


@app.function(timeout=3600, volumes={MOUNT: volume})
def check(dataset: str) -> None:
    volume.reload()
    _run(check_argv(MOUNT, dataset, RECIPE))


@app.local_entrypoint()
def main(dataset: str = "", run: str = "", pick_to: str = "", prune: bool = False, check_only: bool = False) -> None:
    if check_only:
        check.remote(dataset)
    elif pick_to:
        pick.remote(run, pick_to, prune)
    else:
        train.remote(dataset, run)
