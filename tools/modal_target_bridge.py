"""SAM 2.1 on a Modal GPU for "target through crowds" (DECISIONS 2026-12-17; priors config/target_bridge.yaml and,
unchanged, config/sam2_spike.yaml / config/sam2_big_crowds.yaml). Same image, checkpoint and commit as
tools/modal_sam2.py.

Footage lives on this task's own volume (the four DEV clips and the 3-minute demo piece; deleted at the end):
    python -m modal volume put spana-target-crowds LOCAL.mp4 footage/<name>.mp4
    python -m modal run -m tools.modal_target_bridge --jobs JOBS.json --out RESULTS.json

One job = one gap of the followed player. FORWARD from S (his own TARGET box and the nearest rivals) over the grid, the
crop following the masks as in tools/modal_sam2_big.py; every frame's mask-vs-detection IoUs are kept; the landing
frame E is chosen with tools.target_bridge_plan.landing; then BACKWARD from E (the landing box and the nearest rivals
at E), read at S. The verdict is re-computed locally from the returned numbers.
"""
from __future__ import annotations

import json
import time
from pathlib import Path, PurePosixPath

import modal

from tools.sam2_big_plan import mask_bbox, touches
from tools.sam2_spike_plan import crop_of, mask_box_iou
from tools.target_bridge_plan import backward_prompts, carry, landing, load_config

ROOT = Path(__file__).resolve().parents[1]
MOUNT = "/vol"
TB = load_config(ROOT / "config" / "target_bridge.yaml")
CFG = TB["spike"]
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
volume = modal.Volume.from_name(TB["volume_name"], create_if_missing=True)
app = modal.App(TB["app_name"], image=image)


def _vol(rel: str) -> str:
    p = PurePosixPath(rel)
    if not rel or p.is_absolute() or ".." in p.parts:
        raise ValueError(f"path must stay inside the volume: {rel!r}")
    return str(PurePosixPath(MOUNT) / p)


@app.cls(gpu=CFG["gpu"], timeout=int(CFG["timeout_minutes"]) * 60, volumes={MOUNT: volume},
         max_containers=int(CFG["max_containers"]), memory=32768)
class TargetBridge:
    @modal.enter()
    def load(self):
        import torch
        from sam2.build_sam import build_sam2_video_predictor
        self.video = build_sam2_video_predictor(CFG["model_cfg"], CKPT, device="cuda")
        self.sha = Path("/ckpt/sha256.txt").read_text().strip()
        self.gpu_name = torch.cuda.get_device_name(0)

    def _propagate(self, d, prompts, start_idx, reverse, on_frame):
        """One session over the JPEG dir `d`; prompts {obj_id: box in crop coordinates} at start_idx; on_frame(fi,
        {obj_id: mask}) for every frame reached."""
        import numpy as np
        import torch
        st = self.video.init_state(video_path=d, offload_video_to_cpu=True, offload_state_to_cpu=False)
        for k, b in prompts.items():
            self.video.add_new_points_or_box(st, frame_idx=start_idx, obj_id=k, box=np.asarray(b, dtype=np.float32))
        for fi, ids, logits in self.video.propagate_in_video(st, start_frame_idx=start_idx, reverse=reverse):
            m = (logits[:, 0] > 0).cpu().numpy()
            on_frame(fi, {int(i): m[j] for j, i in enumerate(ids)})
        self.video.reset_state(st)
        del st
        torch.cuda.empty_cache()

    @modal.method()
    def gap_job(self, job: dict) -> dict:
        import os
        import tempfile

        import cv2
        import numpy as np
        import torch
        t0 = time.time()
        frames = job["frames"]
        W, H = int(job["W"]), int(job["H"])
        n = len(frames)
        objs = job["objects"]
        res = {"id": job["id"], "n_frames": n, "checkpoint_sha256": self.sha, "gpu": self.gpu_name}
        with tempfile.TemporaryDirectory() as tmp:
            cap = cv2.VideoCapture(_vol(job["video"]))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frames[0] - int(job["video_first"]))
            f, want, pos = frames[0], set(frames), {fr: i for i, fr in enumerate(frames)}
            while f <= frames[-1]:
                ok, img = cap.read()
                if not ok:
                    raise RuntimeError(f"{job['video']}: frame {f} could not be read")
                if f in want:
                    np.save(f"{tmp}/{pos[f]:05d}.npy", img)
                f += 1
            cap.release()
            res["decode_s"] = round(time.time() - t0, 3)
            t1 = time.time()
            heights = [o["box"][3] - o["box"][1] for o in objs]
            crop = crop_of([o["box"] for o in objs], job["pad_h"], W, H)
            attempts = []
            for attempt in range(int(job["max_grows"]) + 1):
                cdir = f"{tmp}/crop{attempt}"
                os.makedirs(cdir)
                x0, y0, x1, y1 = crop
                for i in range(n):
                    img = np.load(f"{tmp}/{i:05d}.npy")
                    cv2.imwrite(f"{cdir}/{i:05d}.jpg", img[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, int(job["jpeg_quality"])])
                off = np.array([x0, y0, x0, y0], dtype=np.float32)
                forward, state = {}, {"touched": False, "ext": []}

                def fwd(fi, mm, crop=crop):
                    fr = frames[fi]
                    forward[str(fr)] = {objs[k]["obj"]: [round(mask_box_iou(m, c, (crop[0], crop[1])), 4)
                                                         for c in job["cands"][str(fr)]] for k, m in mm.items()}
                    for m in mm.values():
                        if m.any():
                            state["ext"].append(mask_bbox(m, crop))
                            state["touched"] = state["touched"] or touches(m, crop, W, H, job["edge_px"])
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    self._propagate(cdir, {k: np.asarray(o["box"]) - off for k, o in enumerate(objs)}, 0, False, fwd)
                attempts.append({"crop": crop, "touched": state["touched"]})
                if not state["touched"] or attempt == int(job["max_grows"]):
                    break
                grown = crop_of(state["ext"] + [[x0, y0, x1, y1]], 0, W, H)
                pad = job["pad_h"] * float(np.median(heights))
                grown = crop_of([[grown[0] - pad, grown[1] - pad, grown[2] + pad, grown[3] + pad]], 0, W, H)
                if grown == crop:
                    break
                crop = grown
            land = landing(job, forward)
            last = len(attempts) - 1

            def back_from(frame, cand, tag):
                """Backward from `frame` prompted with box `cand` and the nearest rivals there, read at S."""
                ei = pos[frame]
                bdir = f"{tmp}/back_{tag}"
                os.makedirs(bdir)
                for i in range(ei + 1):
                    os.symlink(f"{tmp}/crop{last}/{i:05d}.jpg", f"{bdir}/{i:05d}.jpg")
                prompts = backward_prompts(job, {"frame": frame, "cand": cand})
                got = {}

                def bwd(fi, mm):
                    if fi == 0:
                        got.update(mm)
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    self._propagate(bdir, {k: np.asarray(p["box"]) - off for k, p in enumerate(prompts)}, ei, True, bwd)
                return prompts, {prompts[k]["obj"]: [round(mask_box_iou(m, c, (crop[0], crop[1])), 4)
                                                     for c in job["cands"][str(frames[0])]] for k, m in got.items()}
            backward = None
            if land["landed"]:
                res["backward_prompts"], backward = back_from(land["frame"], land["cand"], "land")
            car = carry(job, forward) if job.get("carry") else None
            car_back = None
            if car is not None and car["last"] is not None:
                if land["landed"] and car["last"] == land["frame"] and car["frames"][-1][1] == land["cand"]:
                    car_back = backward
                else:
                    _p, car_back = back_from(car["last"], car["frames"][-1][1], "carry")
            res["carry"], res["carry_backward"] = car, car_back
            torch.cuda.synchronize()
            res["gpu_s"] = round(time.time() - t1, 3)
        res.update(crop=crop, attempts=attempts, forward=forward, landing=land, backward=backward,
                   wall_s=round(time.time() - t0, 3))
        return res


@app.local_entrypoint()
def main(jobs: str, out: str) -> None:
    todo = json.loads(Path(jobs).read_text())
    t0 = time.time()
    results = list(TargetBridge().gap_job.map(todo, return_exceptions=True))
    rows = [r if isinstance(r, dict) else {"id": j["id"], "error": repr(r)} for j, r in zip(todo, results)]
    Path(out).write_text(json.dumps({"jobs": len(todo), "run_wall_s": round(time.time() - t0, 1), "results": rows}))
    print(f"{len(rows)} results, {sum('error' in r for r in rows)} errors, {time.time() - t0:.0f} s -> {out}")
