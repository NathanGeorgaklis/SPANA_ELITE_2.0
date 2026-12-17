"""SAM 2.1 image masks on a Modal GPU for "team near the ball", candidate (c) (DECISIONS 2026-12-17): the kit read from
the SAM 2 outline of near-ball boxes only. The image job is the one of tools/modal_sam2.py (the 2026-12-15 colour side
test, unchanged: same checkpoint, commit, crop padding, torso band and bins); only the app and the volume are this
task's (config/near_ball.yaml; the four DEV clips and the 3-minute demo piece, deleted at the end).

    python -m modal volume put spana-near-ball LOCAL.mp4 footage/<name>.mp4
    python -m modal run -m tools.modal_near_ball --jobs JOBS.json --out RESULTS.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path, PurePosixPath

import modal
import yaml

from tools.sam2_spike_plan import load_config, mask_box_iou, torso_band

ROOT = Path(__file__).resolve().parents[1]
MOUNT = "/vol"
CFG = load_config(ROOT / "config" / "sam2_spike.yaml")
NB = yaml.safe_load((ROOT / "config" / "near_ball.yaml").read_text())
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
         .add_local_file(ROOT / "config" / "near_ball.yaml", remote_path="/root/config/near_ball.yaml"))
volume = modal.Volume.from_name(NB["volume_name"], create_if_missing=True)
app = modal.App(NB["app_name"], image=image)


def _vol(rel: str) -> str:
    p = PurePosixPath(rel)
    if not rel or p.is_absolute() or ".." in p.parts:
        raise ValueError(f"path must stay inside the volume: {rel!r}")
    return str(PurePosixPath(MOUNT) / p)


def _read(video: str, frames):
    import cv2
    want = sorted(set(frames))
    cap = cv2.VideoCapture(_vol(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, want[0])
    out, f = {}, want[0]
    while f <= want[-1]:
        ok, img = cap.read()
        if not ok:
            raise RuntimeError(f"{video}: frame {f} could not be read")
        if f in want:
            out[f] = img
        f += 1
    return out


@app.cls(gpu=CFG["gpu"], timeout=int(CFG["timeout_minutes"]) * 60, volumes={MOUNT: volume},
         max_containers=int(CFG["max_containers"]))
class NearBall:
    @modal.enter()
    def load(self):
        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        self.image = SAM2ImagePredictor(build_sam2(CFG["model_cfg"], CKPT, device="cuda"))
        self.sha = Path("/ckpt/sha256.txt").read_text().strip()
        self.gpu_name = torch.cuda.get_device_name(0)

    @modal.method()
    def image_job(self, job: dict) -> dict:
        import cv2
        import numpy as np
        import torch
        t0 = time.time()
        imgs = _read(job["video"], [it["frame"] for it in job["items"]])
        a = job["appearance"]
        out = []
        t1 = time.time()
        for it in job["items"]:
            img = imgs[it["frame"]]
            H, W = img.shape[:2]
            b = [float(v) for v in it["box"]]
            pad = job["crop_pad_h"] * (b[3] - b[1])
            x0, y0 = max(0, int(b[0] - pad)), max(0, int(b[1] - pad))
            x1, y1 = min(W, int(np.ceil(b[2] + pad))), min(H, int(np.ceil(b[3] + pad)))
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                self.image.set_image(cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2RGB))
                masks, _s, _l = self.image.predict(box=np.array([b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0]),
                                                   multimask_output=False)
            m = np.zeros((H, W), dtype=np.uint8)
            m[y0:y1, x0:x1] = (masks[0] > 0).astype(np.uint8) * 255
            band = torso_band(b, a, W, H)
            row = {"key": it["key"], "frame": it["frame"], "mask_hist": None, "mask_px": 0, "band_px": 0,
                   "mask_box_iou": mask_box_iou(m[y0:y1, x0:x1] > 0, b, (x0, y0))}
            if band is not None:
                xa, ya, xb, yb = band
                hsv = cv2.cvtColor(img[ya:yb, xa:xb], cv2.COLOR_BGR2HSV)
                bins, rng = [a["hue_bins"], a["sat_bins"]], [0, 180, 0, 256]
                hm = cv2.calcHist([hsv], [0, 1], m[ya:yb, xa:xb], bins, rng).reshape(-1)
                row["band_px"], row["mask_px"] = int((yb - ya) * (xb - xa)), int(np.count_nonzero(m[ya:yb, xa:xb]))
                if row["mask_px"] >= a["min_px"] and hm.sum() > 0:
                    row["mask_hist"] = (hm / hm.sum()).tolist()
            out.append(row)
        return {"id": job["id"], "items": out, "decode_s": round(t1 - t0, 3), "gpu_s": round(time.time() - t1, 3),
                "checkpoint_sha256": self.sha, "gpu": self.gpu_name}


@app.local_entrypoint()
def main(jobs: str, out: str) -> None:
    todo = json.loads(Path(jobs).read_text())
    t0 = time.time()
    results = list(NearBall().image_job.map(todo, return_exceptions=True))
    rows = [r if isinstance(r, dict) else {"id": j["id"], "error": repr(r)} for j, r in zip(todo, results)]
    Path(out).write_text(json.dumps({"jobs": len(todo), "run_wall_s": round(time.time() - t0, 1), "results": rows}))
    print(f"{len(rows)} results, {sum('error' in r for r in rows)} errors, {time.time() - t0:.0f} s -> {out}")
