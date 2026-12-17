"""Step 1 d (diagnosis only): for the 31 DEV carries of the 2026-12-17 run, the BACKWARD outline on every carried grid
frame. The 12-17 job read the backward pass only at S; here the same backward pass (from the carry's last frame C,
prompted with his box at C and the rivals_k nearest detections there, same crop, same JPEG quality, same SAM 2.1
checkpoint and commit) is run again and every frame's mask-vs-detection IoUs are kept. Nothing in tools/ or spana/
changes. Footage: the four DEV clips, on this task's volume `spana-target-rivals`.

    python -m modal run records/target_rivals_refind_2026-12-18/carry_diag_modal.py --jobs JOBS.json --out OUT.json
"""
import json
import time
from pathlib import Path, PurePosixPath

import modal

from tools.sam2_spike_plan import mask_box_iou
from tools.target_bridge_plan import load_config

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 and (_HERE.parents[2] / "config").is_dir() else Path("/root")
MOUNT = "/vol"
CFG = load_config(ROOT / "config" / "target_bridge.yaml")["spike"]
CKPT = "/ckpt/sam2.pt"

image = (modal.Image.debian_slim(python_version=CFG["python_version"])
         .apt_install("libgl1", "libglib2.0-0", "git", "curl")
         .pip_install(*CFG["packages"])
         .env({"SAM2_BUILD_CUDA": "0"})
         .run_commands(f"pip install --no-build-isolation 'git+{CFG['sam2_git']}@{CFG['sam2_commit']}'",
                       f"mkdir -p /ckpt && curl -fsSL -o {CKPT} {CFG['checkpoint_url']} && "
                       f"sha256sum {CKPT} | cut -d' ' -f1 > /ckpt/sha256.txt")
         .add_local_python_source("tools", "spana")
         .add_local_file(ROOT / "config" / "sam2_spike.yaml", remote_path="/root/config/sam2_spike.yaml")
         .add_local_file(ROOT / "config" / "sam2_big_crowds.yaml", remote_path="/root/config/sam2_big_crowds.yaml")
         .add_local_file(ROOT / "config" / "target_bridge.yaml", remote_path="/root/config/target_bridge.yaml"))
volume = modal.Volume.from_name("spana-target-rivals", create_if_missing=True)
app = modal.App("spana-target-rivals-diag", image=image)


@app.cls(gpu=CFG["gpu"], timeout=int(CFG["timeout_minutes"]) * 60, volumes={MOUNT: volume},
         max_containers=int(CFG["max_containers"]), memory=32768)
class CarryDiag:
    @modal.enter()
    def load(self):
        from sam2.build_sam import build_sam2_video_predictor
        self.video = build_sam2_video_predictor(CFG["model_cfg"], CKPT, device="cuda")
        self.sha = Path("/ckpt/sha256.txt").read_text().strip()

    @modal.method()
    def back(self, job: dict) -> dict:
        import os
        import tempfile

        import cv2
        import numpy as np
        import torch
        t0 = time.time()
        frames = job["frames"]                     # grid frames S..C
        x0, y0, x1, y1 = job["crop"]
        p = PurePosixPath(job["video"])
        if p.is_absolute() or ".." in p.parts:
            raise ValueError("path must stay inside the volume")
        with tempfile.TemporaryDirectory() as tmp:
            cap = cv2.VideoCapture(str(PurePosixPath(MOUNT) / p))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frames[0])
            f, want, pos = frames[0], set(frames), {fr: i for i, fr in enumerate(frames)}
            while f <= frames[-1]:
                ok, img = cap.read()
                if not ok:
                    raise RuntimeError(f"{job['video']}: frame {f} could not be read")
                if f in want:
                    cv2.imwrite(f"{tmp}/{pos[f]:05d}.jpg", img[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, int(job["jpeg_quality"])])
                f += 1
            cap.release()
            t1 = time.time()
            off = np.array([x0, y0, x0, y0], dtype=np.float32)
            out = {}
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                st = self.video.init_state(video_path=tmp, offload_video_to_cpu=True, offload_state_to_cpu=False)
                for k, pr in enumerate(job["prompts"]):
                    self.video.add_new_points_or_box(st, frame_idx=len(frames) - 1, obj_id=k,
                                                     box=np.asarray(pr["box"], dtype=np.float32) - off)
                for fi, ids, logits in self.video.propagate_in_video(st, start_frame_idx=len(frames) - 1, reverse=True):
                    m = (logits[:, 0] > 0).cpu().numpy()
                    fr = frames[fi]
                    out[str(fr)] = {job["prompts"][int(i)]["obj"]: [round(mask_box_iou(m[j], c, (x0, y0)), 4)
                                                                    for c in job["cands"][str(fr)]]
                                    for j, i in enumerate(ids)}
                self.video.reset_state(st)
            torch.cuda.synchronize()
        return {"id": job["id"], "backward": out, "gpu_s": round(time.time() - t1, 3),
                "wall_s": round(time.time() - t0, 3), "checkpoint_sha256": self.sha}


@app.local_entrypoint()
def main(jobs: str, out: str) -> None:
    todo = json.loads(Path(jobs).read_text())
    t0 = time.time()
    results = list(CarryDiag().back.map(todo, return_exceptions=True))
    rows = [r if isinstance(r, dict) else {"id": j["id"], "error": repr(r)} for j, r in zip(todo, results)]
    Path(out).write_text(json.dumps({"jobs": len(todo), "run_wall_s": round(time.time() - t0, 1), "results": rows}))
    print(f"{len(rows)} results, {sum('error' in r for r in rows)} errors, {time.time() - t0:.0f} s -> {out}")
