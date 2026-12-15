"""SAM 2.1 on a Modal GPU for the SAM 2 crowd test (settings: config/sam2_spike.yaml; DECISIONS 2026-12-15).

Footage lives on the task's own volume `volume_name` (only the 4 labelled DEV clips and the 3-minute demo piece,
deleted when the task ends):
    python3 -m modal volume put spana-sam2-spike LOCAL.mp4 footage/<name>.mp4
Jobs are written by tools/sam2_spike.py; run them and fetch the results:
    python3 -m modal run -m tools.modal_sam2 --kind video --jobs JOBS.json --out RESULTS.json
    python3 -m modal run -m tools.modal_sam2 --kind image --jobs JOBS.json --out RESULTS.json
A video job: the frames START..END cropped, one object per prompt box (our detections), FORWARD from START,
BACKWARD from END prompted with the boxes FORWARD chose; mask-vs-box IoUs with every candidate box are returned and
judged locally (tools/sam2_spike_plan.check). An image job: SAM 2 image masks from track boxes and the torso-band
histogram of the mask pixels (same band and bins as spana.appearance). The checkpoint is fetched from Meta's URL
when the image is built (Apache 2.0) and its sha256 is returned with every result.
"""
from __future__ import annotations

import json
import time
from pathlib import Path, PurePosixPath

import modal

from tools.sam2_spike_plan import best_two, load_config, mask_box_iou, rle_encode, torso_band

ROOT = Path(__file__).resolve().parents[1]
MOUNT = "/vol"
CFG = load_config(ROOT / "config" / "sam2_spike.yaml")
CKPT = "/ckpt/sam2.pt"

image = (modal.Image.debian_slim(python_version=CFG["python_version"])
         .apt_install("libgl1", "libglib2.0-0", "git", "curl")
         .pip_install(*CFG["packages"])
         .env({"SAM2_BUILD_CUDA": "0"})
         .run_commands(f"pip install --no-build-isolation 'git+{CFG['sam2_git']}@{CFG['sam2_commit']}'",
                       f"mkdir -p /ckpt && curl -fsSL -o {CKPT} {CFG['checkpoint_url']} && "
                       f"sha256sum {CKPT} | cut -d' ' -f1 > /ckpt/sha256.txt")
         .add_local_python_source("tools", "spana")
         .add_local_file(ROOT / "config" / "sam2_spike.yaml", remote_path="/root/config/sam2_spike.yaml"))
volume = modal.Volume.from_name(CFG["volume_name"], create_if_missing=True)
app = modal.App(CFG["app_name"], image=image)


def _vol(rel: str) -> str:
    p = PurePosixPath(rel)
    if not rel or p.is_absolute() or ".." in p.parts:
        raise ValueError(f"path must stay inside the volume: {rel!r}")
    return str(PurePosixPath(MOUNT) / p)


def _read(video: str, frames):
    """{frame: BGR image} of the wanted frames (one seek, then sequential reads)."""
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
class Sam2:
    @modal.enter()
    def load(self):
        import torch
        from sam2.build_sam import build_sam2, build_sam2_video_predictor
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        self.video = build_sam2_video_predictor(CFG["model_cfg"], CKPT, device="cuda")
        self.image = SAM2ImagePredictor(build_sam2(CFG["model_cfg"], CKPT, device="cuda"))
        self.sha = Path("/ckpt/sha256.txt").read_text().strip()
        self.gpu_name = torch.cuda.get_device_name(0)

    @modal.method()
    def video_job(self, job: dict) -> dict:
        import tempfile

        import cv2
        import numpy as np
        import torch
        t0 = time.time()
        frames = job["frames"]
        imgs = _read(job["video"], frames)
        x0, y0, x1, y1 = job["crop"]
        off = np.array([x0, y0, x0, y0], dtype=np.float32)
        n = len(frames)
        res = {"id": job["id"], "n_frames": n, "n_objects": len(job["objects"]), "checkpoint_sha256": self.sha,
               "gpu": self.gpu_name, "crop_wh": [x1 - x0, y1 - y0]}
        with tempfile.TemporaryDirectory() as tmp:
            for i, f in enumerate(frames):
                cv2.imwrite(f"{tmp}/{i:05d}.jpg", imgs[f][y0:y1, x0:x1],
                            [cv2.IMWRITE_JPEG_QUALITY, int(job["jpeg_quality"])])
            res["decode_s"] = round(time.time() - t0, 3)
            t1 = time.time()
            keep = {} if job["keep_masks"] else None
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                st = self.video.init_state(video_path=tmp, offload_video_to_cpu=True)
                for k, o in enumerate(job["objects"]):
                    self.video.add_new_points_or_box(st, frame_idx=0, obj_id=k,
                                                     box=np.asarray(o["box"], dtype=np.float32) - off)
                end, first = {}, {}
                for fi, ids, logits in self.video.propagate_in_video(st):
                    m = (logits[:, 0] > 0).cpu().numpy()
                    if fi == 0:
                        first = {int(i): m[j] for j, i in enumerate(ids)}
                    if fi == n - 1:
                        end = {int(i): m[j] for j, i in enumerate(ids)}
                    if keep is not None:
                        keep[frames[fi]] = {job["objects"][int(i)]["obj"]: rle_encode(m[j]) for j, i in enumerate(ids)}
                forward = {o["obj"]: [mask_box_iou(end[k], c, (x0, y0)) for c in job["end_cands"]]
                           for k, o in enumerate(job["objects"])}
                # diagnostics: each mask on the prompt frame against its own prompt box, and mask sizes at END
                res["prompt_iou"] = {o["obj"]: round(mask_box_iou(first[k], o["box"], (x0, y0)), 3)
                                     for k, o in enumerate(job["objects"])}
                res["end_mask_px"] = {o["obj"]: int(end[k].sum()) for k, o in enumerate(job["objects"])}
                choice = {o["obj"]: best_two(forward[o["obj"]])[0] for o in job["objects"]}
                backward = {o["obj"]: None for o in job["objects"]}
                prompted = [(k, o["obj"]) for k, o in enumerate(job["objects"]) if choice[o["obj"]] is not None]
                if prompted:
                    self.video.reset_state(st)
                    for k, obj in prompted:
                        self.video.add_new_points_or_box(
                            st, frame_idx=n - 1, obj_id=k,
                            box=np.asarray(job["end_cands"][choice[obj]], dtype=np.float32) - off)
                    start = {}
                    for fi, ids, logits in self.video.propagate_in_video(st, start_frame_idx=n - 1, reverse=True):
                        if fi == 0:
                            m = (logits[:, 0] > 0).cpu().numpy()
                            start = {int(i): m[j] for j, i in enumerate(ids)}
                    for k, obj in prompted:
                        backward[obj] = [mask_box_iou(start[k], c, (x0, y0)) for c in job["start_cands"]]
            torch.cuda.synchronize()
            res["gpu_s"] = round(time.time() - t1, 3)
        res.update(forward=forward, backward=backward, masks=keep, wall_s=round(time.time() - t0, 3))
        return res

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
            row = {"key": it["key"], "frame": it["frame"], "mask_hist": None, "box_hist": None, "mask_px": 0,
                   "band_px": 0, "mask_box_iou": mask_box_iou(m[y0:y1, x0:x1] > 0, b, (x0, y0))}
            if band is not None:
                xa, ya, xb, yb = band
                hsv = cv2.cvtColor(img[ya:yb, xa:xb], cv2.COLOR_BGR2HSV)
                bins, rng = [a["hue_bins"], a["sat_bins"]], [0, 180, 0, 256]
                hb = cv2.calcHist([hsv], [0, 1], None, bins, rng).reshape(-1)
                hm = cv2.calcHist([hsv], [0, 1], m[ya:yb, xa:xb], bins, rng).reshape(-1)
                row["band_px"], row["mask_px"] = int((yb - ya) * (xb - xa)), int(np.count_nonzero(m[ya:yb, xa:xb]))
                row["box_hist"] = (hb / hb.sum()).tolist() if hb.sum() > 0 else None
                if row["mask_px"] >= a["min_px"] and hm.sum() > 0:
                    row["mask_hist"] = (hm / hm.sum()).tolist()
            out.append(row)
        return {"id": job["id"], "items": out, "decode_s": round(t1 - t0, 3), "gpu_s": round(time.time() - t1, 3),
                "checkpoint_sha256": self.sha, "gpu": self.gpu_name}


@app.local_entrypoint()
def main(kind: str, jobs: str, out: str) -> None:
    todo = json.loads(Path(jobs).read_text())
    fn = Sam2().video_job if kind == "video" else Sam2().image_job if kind == "image" else None
    if fn is None:
        raise SystemExit("--kind must be video or image")
    t0 = time.time()
    results = list(fn.map(todo, return_exceptions=True))
    rows = [r if isinstance(r, dict) else {"id": j["id"], "error": repr(r)} for j, r in zip(todo, results)]
    Path(out).write_text(json.dumps({"kind": kind, "jobs": len(todo), "run_wall_s": round(time.time() - t0, 1),
                                     "results": rows}))
    print(f"{len(rows)} results, {sum('error' in r for r in rows)} errors, {time.time() - t0:.0f} s -> {out}")
