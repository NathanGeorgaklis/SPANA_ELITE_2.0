"""Run `spana.cli detect --backend local` on a Modal cloud GPU (settings: config/modal_detect.yaml).

Data lives on the Modal volume `volume_name`; upload from the Mac (weights once, videos per run):
    python3 -m modal volume put spana-dev-footage models/rfdetr_v1/weights.pt models/rfdetr_v1/weights.pt
    python3 -m modal volume put spana-dev-footage LOCAL_VIDEO_DIR footage/<name>
Detect every .mp4 of a volume folder (finished videos are skipped, so a rerun continues), then fetch:
    python3 -m modal run -m tools.modal_detect --videos footage/<name> --out detections/<name>
    python3 -m modal volume get spana-dev-footage detections/<name> LOCAL_DIR
All paths are relative to the volume. The detector, its weights hash check and config/default.yaml are the Mac's;
only the device differs (cuda), and the detections document records it. Footage rights: uploading a match to the
volume needs Nathan's say-so for that match (DECISIONS 2026-12-10).
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import modal

from tools.modal_detect_plan import detect_argv, load_modal_config, out_rel, volume_path

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/root"
MOUNT = "/vol"
CFG = load_modal_config(ROOT / "config" / "modal_detect.yaml")  # ROOT is REMOTE inside the container
WEIGHTS = "models/rfdetr_v1/weights.pt"

image = (modal.Image.debian_slim(python_version=CFG["python_version"])
         .apt_install("libgl1", "libglib2.0-0")
         .pip_install(*CFG["packages"])
         .add_local_python_source("tools", "spana")
         .add_local_dir(ROOT / "config", remote_path=f"{REMOTE}/config")
         .add_local_file(ROOT / "models" / "rfdetr_v1.json", remote_path=f"{REMOTE}/models/rfdetr_v1.json"))
volume = modal.Volume.from_name(CFG["volume_name"], create_if_missing=True)
app = modal.App(CFG["app_name"], image=image)


@app.function(gpu=CFG["gpu"], timeout=int(CFG["timeout_minutes"]) * 60, volumes={MOUNT: volume},
              max_containers=int(CFG["max_parallel"]))
def detect(video: str, out: str) -> str:
    volume.reload()
    dst = volume_path(MOUNT, out)
    if os.path.exists(dst):
        return f"skip {out}"
    link = Path(REMOTE) / WEIGHTS                 # the model record resolves its weights next to itself
    link.parent.mkdir(parents=True, exist_ok=True)
    if not link.exists():
        link.symlink_to(volume_path(MOUNT, WEIGHTS))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    argv = detect_argv(MOUNT, video, out, REMOTE)
    tmp = f"/tmp/{os.path.basename(dst)}"          # the volume has no hard links (the CLI publishes with os.link)
    argv[argv.index("--out") + 1] = tmp
    print(" ".join(argv), flush=True)
    subprocess.run(argv, cwd=REMOTE, check=True)
    shutil.copyfile(tmp, dst + ".part")
    os.replace(dst + ".part", dst)
    volume.commit()
    return f"done {out}"


@app.function(volumes={MOUNT: volume})
def listing(videos: str) -> list[str]:
    volume.reload()
    d = volume_path(MOUNT, videos)
    return sorted(f"{videos.rstrip('/')}/{n}" for n in os.listdir(d) if n.endswith(".mp4"))


@app.local_entrypoint()
def main(videos: str, out: str, only: str = "") -> None:
    names = [v for v in listing.remote(videos) if not only or Path(v).stem in only.split(",")]
    for res in detect.starmap([(v, out_rel(v, out)) for v in names], return_exceptions=True):
        print(res)
