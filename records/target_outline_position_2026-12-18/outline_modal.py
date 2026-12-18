"""Part A GPU job (measurement only): his SAM 2 outline, forward and backward, with the masks kept.

One job = one stored bridge job's forward inputs. FORWARD from S over the grid in the stored crop, prompted with the
stored boxes (him and the rivals); the mask of every object on every frame is kept. BACKWARD from the last grid frame
on which his forward outline is not empty, prompted with the forward outlines on that frame (his, and every rival's
that is not empty), back to S; every mask kept. Same image, checkpoint and commit as tools/modal_target_bridge.py.
Footage: this task's volume `spana-target-outline` (the four DEV clips and the 3-minute demo piece).

    python -m modal run records/target_outline_position_2026-12-18/outline_modal.py --jobs JOBS.json --out DIR
"""
import json
import time
import zlib
from pathlib import Path, PurePosixPath

import modal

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
volume = modal.Volume.from_name("spana-target-outline", create_if_missing=True)
app = modal.App("spana-target-outline", image=image)


@app.cls(gpu=CFG["gpu"], timeout=int(CFG["timeout_minutes"]) * 60, volumes={MOUNT: volume},
         max_containers=int(CFG["max_containers"]), memory=32768)
class Outline:
    @modal.enter()
    def load(self):
        from sam2.build_sam import build_sam2_video_predictor
        self.video = build_sam2_video_predictor(CFG["model_cfg"], CKPT, device="cuda")
        self.sha = Path("/ckpt/sha256.txt").read_text().strip()

    @modal.method()
    def run(self, job: dict) -> dict:
        import os
        import tempfile

        import cv2
        import numpy as np
        import torch
        t0 = time.time()
        frames = job["frames"]
        x0, y0, x1, y1 = job["crop"]
        n, K = len(frames), len(job["objects"])
        h, w = y1 - y0, x1 - x0
        p = PurePosixPath(job["video"])
        if p.is_absolute() or ".." in p.parts:
            raise ValueError("path must stay inside the volume")
        with tempfile.TemporaryDirectory() as tmp:
            fdir = f"{tmp}/f"
            os.makedirs(fdir)
            cap = cv2.VideoCapture(str(PurePosixPath(MOUNT) / p))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frames[0] - int(job["video_first"]))
            f, want, pos = frames[0], set(frames), {fr: i for i, fr in enumerate(frames)}
            while f <= frames[-1]:
                ok, img = cap.read()
                if not ok:
                    raise RuntimeError(f"{job['video']}: frame {f} could not be read")
                if f in want:
                    cv2.imwrite(f"{fdir}/{pos[f]:05d}.jpg", img[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, int(job["jpeg_quality"])])
                f += 1
            cap.release()
            off = np.array([x0, y0, x0, y0], dtype=np.float32)
            fwd = np.zeros((n, K, h, w), dtype=bool)
            t1 = time.time()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                st = self.video.init_state(video_path=fdir, offload_video_to_cpu=True, offload_state_to_cpu=False)
                for k, o in enumerate(job["objects"]):
                    self.video.add_new_points_or_box(st, frame_idx=0, obj_id=k, box=np.asarray(o["box"], dtype=np.float32) - off)
                for fi, ids, logits in self.video.propagate_in_video(st, start_frame_idx=0, reverse=False):
                    m = (logits[:, 0] > 0).cpu().numpy()
                    for j, i in enumerate(ids):
                        fwd[fi, int(i)] = m[j]
                self.video.reset_state(st)
                del st
            torch.cuda.synchronize()
            t2 = time.time()
            alive = [i for i in range(n) if fwd[i, 0].any()]
            last = alive[-1] if alive else None
            bwd = np.zeros((0, K, h, w), dtype=bool)
            prompted = []
            if last is not None and last > 0:
                bdir = f"{tmp}/b"
                os.makedirs(bdir)
                for i in range(last + 1):
                    os.symlink(f"{fdir}/{i:05d}.jpg", f"{bdir}/{i:05d}.jpg")
                bwd = np.zeros((last + 1, K, h, w), dtype=bool)
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    st = self.video.init_state(video_path=bdir, offload_video_to_cpu=True, offload_state_to_cpu=False)
                    for k in range(K):
                        if fwd[last, k].any():
                            self.video.add_new_mask(st, frame_idx=last, obj_id=k, mask=fwd[last, k])
                            prompted.append(k)
                    for fi, ids, logits in self.video.propagate_in_video(st, start_frame_idx=last, reverse=True):
                        m = (logits[:, 0] > 0).cpu().numpy()
                        for j, i in enumerate(ids):
                            bwd[fi, int(i)] = m[j]
                    self.video.reset_state(st)
                    del st
                torch.cuda.synchronize()
            t3 = time.time()
            torch.cuda.empty_cache()
        return {"key": job["key"], "shape": [n, K, h, w], "last": last, "backward_prompted": prompted,
                "forward": zlib.compress(np.packbits(fwd).tobytes(), 6),
                "backward": zlib.compress(np.packbits(bwd).tobytes(), 6),
                "decode_s": round(t1 - t0, 3), "forward_gpu_s": round(t2 - t1, 3), "backward_gpu_s": round(t3 - t2, 3),
                "wall_s": round(time.time() - t0, 3), "checkpoint_sha256": self.sha}


    @modal.method()
    def look(self, job: dict) -> dict:
        """Demo, looking only: forward from S over job["frames"] in job["crop"], his outline only is kept."""
        import os
        import tempfile

        import cv2
        import numpy as np
        import torch
        frames = job["frames"]
        x0, y0, x1, y1 = job["crop"]
        n, h, w = len(frames), y1 - y0, x1 - x0
        with tempfile.TemporaryDirectory() as tmp:
            cap = cv2.VideoCapture(str(PurePosixPath(MOUNT) / PurePosixPath(job["video"])))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frames[0] - int(job["video_first"]))
            f, want, pos = frames[0], set(frames), {fr: i for i, fr in enumerate(frames)}
            while f <= frames[-1]:
                ok, img = cap.read()
                if not ok:
                    raise RuntimeError(f"frame {f} could not be read")
                if f in want:
                    cv2.imwrite(f"{tmp}/{pos[f]:05d}.jpg", img[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, int(job["jpeg_quality"])])
                f += 1
            cap.release()
            off = np.array([x0, y0, x0, y0], dtype=np.float32)
            out = np.zeros((n, h, w), dtype=bool)
            t1 = time.time()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                st = self.video.init_state(video_path=tmp, offload_video_to_cpu=True, offload_state_to_cpu=True)
                for k, o in enumerate(job["objects"]):
                    self.video.add_new_points_or_box(st, frame_idx=0, obj_id=k, box=np.asarray(o["box"], dtype=np.float32) - off)
                for fi, ids, logits in self.video.propagate_in_video(st, start_frame_idx=0, reverse=False):
                    out[fi] = (logits[list(ids).index(0), 0] > 0).cpu().numpy()
            torch.cuda.synchronize()
        return {"shape": [n, h, w], "gpu_s": round(time.time() - t1, 3), "forward": zlib.compress(np.packbits(out).tobytes(), 6)}


@app.local_entrypoint()
def look(job: str, out: str) -> None:
    j = json.loads(Path(job).expanduser().read_text())
    r = Outline().look.remote(j)
    Path(out).expanduser().with_suffix(".fwd").write_bytes(r.pop("forward"))
    Path(out).expanduser().write_text(json.dumps({**r, "job": j}))
    print(r)


@app.local_entrypoint()
def main(jobs: str, out: str, limit: int = 0) -> None:
    cases = json.loads(Path(jobs).expanduser().read_text())
    outd = Path(out).expanduser()
    (outd / "masks").mkdir(parents=True, exist_ok=True)
    todo = [{"key": c["key"], **c["job"]} for c in cases if not (outd / "masks" / f"{c['key']}.json").exists()]
    if limit:
        todo = todo[:limit]
    t0 = time.time()
    errors = 0
    for j, r in zip(todo, Outline().run.map(todo, return_exceptions=True)):
        if not isinstance(r, dict):
            errors += 1
            print("ERROR", j["key"], repr(r)[:300])
            continue
        (outd / "masks" / f"{r['key']}.fwd").write_bytes(r.pop("forward"))
        (outd / "masks" / f"{r['key']}.bwd").write_bytes(r.pop("backward"))
        (outd / "masks" / f"{r['key']}.json").write_text(json.dumps(r))
    print(f"{len(todo)} jobs, {errors} errors, {time.time() - t0:.0f} s -> {outd}")
