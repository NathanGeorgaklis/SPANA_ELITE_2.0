"""SAM 2.1 on a Modal GPU for "SAM 2 on big crowds" (DECISIONS 2026-12-16; settings config/sam2_big_crowds.yaml and,
unchanged, config/sam2_spike.yaml). Same image, checkpoint and commit as tools/modal_sam2.py.

Footage lives on this task's own volume (the five label-pack windows and the four DEV clips; deleted at the end):
    python3 -m modal volume put spana-sam2-big-crowds LOCAL.mp4 footage/<name>.mp4
    python3 -m modal run -m tools.modal_sam2_big --jobs JOBS.json --out RESULTS.json

A job: the grid frames from the earliest start to END. Per distinct start frame one FORWARD session (the people
starting there, prompted with their detection box) to END; one BACKWARD session from END prompted with the boxes the
forward masks chose, read at each person's own start. The crop follows the masks: it starts as the prompt boxes
padded by `pad_h` box heights and, when any mask touches an inner crop edge, grows to the masks' extent padded again
and the job reruns (at most `max_grows` times). Mask-vs-box IoUs with every person detection are returned and judged
locally (tools/sam2_spike_plan.check).
"""
from __future__ import annotations

import json
import time
from pathlib import Path, PurePosixPath

import modal

from tools.sam2_big_plan import load_config, mask_bbox, touches
from tools.sam2_spike_plan import best_two, crop_of, mask_box_iou, rle_encode

ROOT = Path(__file__).resolve().parents[1]
MOUNT = "/vol"
BIG = load_config(ROOT / "config" / "sam2_big_crowds.yaml")
CFG = BIG["spike"]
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
         .add_local_file(ROOT / "config" / "sam2_big_crowds.yaml", remote_path="/root/config/sam2_big_crowds.yaml"))
volume = modal.Volume.from_name(BIG["volume_name"], create_if_missing=True)
app = modal.App(BIG["app_name"], image=image)


def _vol(rel: str) -> str:
    p = PurePosixPath(rel)
    if not rel or p.is_absolute() or ".." in p.parts:
        raise ValueError(f"path must stay inside the volume: {rel!r}")
    return str(PurePosixPath(MOUNT) / p)


@app.cls(gpu=CFG["gpu"], timeout=int(CFG["timeout_minutes"]) * 60, volumes={MOUNT: volume},
         max_containers=int(CFG["max_containers"]), memory=32768)
class Sam2Big:
    @modal.enter()
    def load(self):
        import torch
        from sam2.build_sam import build_sam2_video_predictor
        self.video = build_sam2_video_predictor(CFG["model_cfg"], CKPT, device="cuda")
        self.sha = Path("/ckpt/sha256.txt").read_text().strip()
        self.gpu_name = torch.cuda.get_device_name(0)

    def _session(self, d, n_frames, prompts, start_idx, reverse, want):
        """Run one session over the JPEG dir `d`; prompts {obj_id: box crop coords} at `start_idx`. Returns
        {frame_idx: {obj_id: bool mask}} for frames in `want` (None = all) and whether any mask touched an edge."""
        import numpy as np
        import torch
        out = {}
        st = self.video.init_state(video_path=d, offload_video_to_cpu=True, offload_state_to_cpu=False)
        for k, b in prompts.items():
            self.video.add_new_points_or_box(st, frame_idx=start_idx, obj_id=k, box=np.asarray(b, dtype=np.float32))
        for fi, ids, logits in self.video.propagate_in_video(st, start_frame_idx=start_idx, reverse=reverse):
            m = (logits[:, 0] > 0).cpu().numpy()
            if want is None or fi in want:
                out[fi] = {int(i): m[j] for j, i in enumerate(ids)}
        self.video.reset_state(st)
        del st
        torch.cuda.empty_cache()
        return out

    @modal.method()
    def video_job(self, job: dict) -> dict:
        import os
        import tempfile

        import cv2
        import numpy as np
        import torch
        t0 = time.time()
        frames = job["frames"]
        W, H = int(job["W"]), int(job["H"])
        n = len(frames)
        pos = {f: i for i, f in enumerate(frames)}
        res = {"id": job["id"], "n_frames": n, "n_objects": len(job["objects"]), "checkpoint_sha256": self.sha,
               "gpu": self.gpu_name}
        with tempfile.TemporaryDirectory() as tmp:
            # decode once: full frames as .npy (the crop changes between attempts)
            cap = cv2.VideoCapture(_vol(job["video"]))
            first_local = frames[0] - int(job["video_first"])
            cap.set(cv2.CAP_PROP_POS_FRAMES, first_local)
            f = frames[0]
            want = set(frames)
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
            objs = job["objects"]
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
                fwd_end, first_masks, touched, ext = {}, {}, False, []
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    for s in sorted({o["start"] for o in objs}):
                        si = pos[s]
                        sdir = f"{tmp}/s{attempt}_{si}"
                        os.makedirs(sdir)
                        for i in range(si, n):
                            os.symlink(f"{cdir}/{i:05d}.jpg", f"{sdir}/{i - si:05d}.jpg")
                        ks = [k for k, o in enumerate(objs) if o["start"] == s]
                        masks = self._session(sdir, n - si, {k: np.asarray(objs[k]["box"]) - off for k in ks}, 0, False,
                                              None)
                        for fi, mm in masks.items():
                            for k, m in mm.items():
                                if m.any():
                                    ext.append(mask_bbox(m, crop))
                                    touched = touched or touches(m, crop, W, H, job["edge_px"])
                        for k in ks:
                            fwd_end[k] = masks[n - 1 - si][k]
                            first_masks[k] = masks[0][k]
                attempts.append({"crop": crop, "touched": touched})
                if not touched or attempt == int(job["max_grows"]):
                    break
                grown = crop_of(ext + [[x0, y0, x1, y1]], 0, W, H)
                pad = job["pad_h"] * float(np.median(heights))
                grown = crop_of([[grown[0] - pad, grown[1] - pad, grown[2] + pad, grown[3] + pad]], 0, W, H)
                if grown == crop:
                    break
                crop = grown
            x0, y0, x1, y1 = crop
            forward = {objs[k]["obj"]: [mask_box_iou(fwd_end[k], c, (x0, y0)) for c in job["end_cands"]]
                       for k in range(len(objs))}
            res["prompt_iou"] = {objs[k]["obj"]: round(mask_box_iou(first_masks[k], objs[k]["box"], (x0, y0)), 3)
                                 for k in range(len(objs))}
            res["end_mask_px"] = {objs[k]["obj"]: int(fwd_end[k].sum()) for k in range(len(objs))}
            choice = {objs[k]["obj"]: best_two(forward[objs[k]["obj"]])[0] for k in range(len(objs))}
            backward = {o["obj"]: None for o in objs}
            prompted = {k: np.asarray(job["end_cands"][choice[o["obj"]]], dtype=np.float32) - off
                        for k, o in enumerate(objs) if choice[o["obj"]] is not None}
            if prompted:
                want_idx = {pos[o["start"]] for o in objs}
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    masks = self._session(cdir, n, prompted, n - 1, True, want_idx)
                for k in prompted:
                    o = objs[k]
                    m = masks[pos[o["start"]]][k]
                    backward[o["obj"]] = [mask_box_iou(m, c, (x0, y0)) for c in job["start_cands"][str(o["start"])]]
            if job.get("keep_masks"):
                res["end_masks"] = {objs[k]["obj"]: rle_encode(fwd_end[k]) for k in range(len(objs))}
            torch.cuda.synchronize()
            res["gpu_s"] = round(time.time() - t1, 3)
        res.update(crop=crop, attempts=attempts, forward=forward, backward=backward, wall_s=round(time.time() - t0, 3))
        return res


@app.local_entrypoint()
def main(jobs: str, out: str) -> None:
    todo = json.loads(Path(jobs).read_text())
    t0 = time.time()
    results = list(Sam2Big().video_job.map(todo, return_exceptions=True))
    rows = [r if isinstance(r, dict) else {"id": j["id"], "error": repr(r)} for j, r in zip(todo, results)]
    Path(out).write_text(json.dumps({"jobs": len(todo), "run_wall_s": round(time.time() - t0, 1), "results": rows}))
    print(f"{len(rows)} results, {sum('error' in r for r in rows)} errors, {time.time() - t0:.0f} s -> {out}")
