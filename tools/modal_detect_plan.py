"""Pure helpers for tools/modal_detect.py (no Modal import, so they are testable anywhere).

The Modal app only moves `spana.cli detect --backend local` onto a cloud GPU: every path the caller passes is
relative to the Modal volume and may not leave it, and the command is the same CLI as on the Mac with --device cuda.
"""
from __future__ import annotations

from pathlib import PurePosixPath
from typing import List

import yaml

SCHEMA = "spana.modal_detect_config"
KEYS = {"schema", "schema_version", "app_name", "volume_name", "gpu", "python_version", "timeout_minutes",
        "max_parallel", "packages"}


def load_modal_config(path) -> dict:
    """Fail closed: exact key set, positive limits."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict) or cfg.get("schema") != SCHEMA:
        raise SystemExit(f"{path}: not a {SCHEMA}")
    if set(cfg) != KEYS:
        raise SystemExit(f"{path}: keys {sorted(set(cfg) ^ KEYS)} missing or unknown")
    for k in ("timeout_minutes", "max_parallel"):
        if not (isinstance(cfg[k], int) and cfg[k] > 0):
            raise SystemExit(f"{path}: {k} must be a positive integer")
    return cfg


def volume_path(mount: str, rel: str) -> str:
    """mount/rel, refusing absolute paths and anything that climbs out of the volume."""
    p = PurePosixPath(rel)
    if not rel or p.is_absolute() or ".." in p.parts:
        raise ValueError(f"path must be relative to the volume and stay inside it: {rel!r}")
    return str(PurePosixPath(mount) / p)


def out_rel(video: str, out_dir: str) -> str:
    """detections/<video stem>.det.json for videos/<stem>.mp4."""
    return str(PurePosixPath(out_dir) / (PurePosixPath(video).stem + ".det.json"))


def detect_argv(mount: str, video: str, out: str, remote: str) -> List[str]:
    return ["python", "-m", "spana.cli", "detect", "--backend", "local",
            "--dataset-config", f"{remote}/config/roboflow.yaml", "--model-record", f"{remote}/models/rfdetr_v1.json",
            "--runtime", "torch", "--device", "cuda", "--video", volume_path(mount, video),
            "--config", f"{remote}/config/default.yaml", "--out", volume_path(mount, out)]
