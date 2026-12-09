"""Pure helpers for tools/modal_detector.py (no Modal import, so they are testable anywhere).

The Modal app only moves tools/detector_train.py onto a cloud GPU: every path the caller passes is relative to the
Modal volume and may not leave it, and the commands are the same CLI as anywhere else, on cuda.
"""
from __future__ import annotations

from typing import List

import yaml

from tools.modal_reid_plan import volume_path

SCHEMA = "spana.modal_detector_config"
KEYS = {"schema", "schema_version", "app_name", "volume_name", "gpu", "python_version", "timeout_minutes", "packages"}
MODAL_MAX_TIMEOUT_MINUTES = 1440


def load_modal_config(path) -> dict:
    """Fail closed: exact key set, a timeout Modal accepts, pinned packages only."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict) or cfg.get("schema") != SCHEMA:
        raise SystemExit(f"{path}: not a {SCHEMA}")
    if set(cfg) != KEYS:
        raise SystemExit(f"{path}: keys {sorted(set(cfg) ^ KEYS)} missing or unknown")
    if not 0 < float(cfg["timeout_minutes"]) <= MODAL_MAX_TIMEOUT_MINUTES:
        raise SystemExit(f"{path}: timeout_minutes must be in (0, {MODAL_MAX_TIMEOUT_MINUTES}]")
    if not cfg["packages"] or any("==" not in p for p in cfg["packages"]):
        raise SystemExit(f"{path}: every package must be pinned with ==")
    return cfg


def train_argv(mount: str, dataset: str, run: str, train_config: str) -> List[str]:
    return ["python", "-m", "tools.detector_train", "train", "--dataset", volume_path(mount, dataset),
            "--out", volume_path(mount, run), "--config", train_config, "--device", "cuda"]


def pick_argv(mount: str, run: str, out: str, train_config: str, prune: bool) -> List[str]:
    return (["python", "-m", "tools.detector_train", "pick", "--run", volume_path(mount, run),
             "--out", volume_path(mount, out), "--config", train_config] + (["--prune"] if prune else []))


def check_argv(mount: str, dataset: str, train_config: str) -> List[str]:
    return ["python", "-m", "tools.detector_train", "check", "--dataset", volume_path(mount, dataset),
            "--config", train_config]
