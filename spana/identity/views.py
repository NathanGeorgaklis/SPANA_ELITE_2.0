"""View groups of a half: which way the camera looks, without labels, training or anything venue specific.

One frame every `keepers.view_step_s` seconds is described by whole-frame features of a pinned image backbone, once
as it is and once mirrored. The frames of ONE half are then grouped (k-means) on the main directions of the
frame/mirror mean (what the picture shows) and of the frame-minus-mirror difference (which way round it is). The two
ends of the pitch come out as two of the groups; which groups they are is decided by the keeper layer from where
goalkeeper-class tracks concentrate (spana.identity.keepers). Groups carry no meaning of their own and nothing is
remembered across halves. All thresholds: config `keepers` (priors, DECISIONS 2026-12-13)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import numpy as np

from ..config import KeepersConfig

REPO = Path(__file__).resolve().parent.parent.parent
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)
_BANDS = 4


class ViewBackboneError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


class ViewBackbone:
    """The pinned image backbone (record: models/*.json with `weights_file`, `weights_sha256`); refused unless the
    weights in `directory` have exactly that hash. Never downloads anything."""

    def __init__(self, record_path: str | Path, directory: str | Path, root: Path = REPO):
        rp = Path(record_path)
        rp = rp if rp.is_absolute() else root / rp
        d = Path(directory)
        d = d if d.is_absolute() else root / d
        self.record = json.loads(rp.read_text())
        w = d / self.record["weights_file"]
        if not w.is_file():
            raise ViewBackboneError(f"view backbone weights not found: {w} (see {rp})")
        if _sha256(w) != self.record["weights_sha256"]:
            raise ViewBackboneError(f"view backbone weights {w} do not have the pinned sha256 of {rp}")
        import torch
        from transformers import AutoModel
        self._torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = AutoModel.from_pretrained(str(d), local_files_only=True).eval().to(self.device)

    def model_id(self) -> dict:
        return {"name": self.record["name"], "weights_sha256": self.record["weights_sha256"]}

    def _one(self, x):
        with self._torch.no_grad():
            h = self.model(pixel_values=x).last_hidden_state[0]
        n_w = x.shape[3] // 14
        g = h[1:].reshape(-1, n_w, h.shape[-1])
        w = n_w // _BANDS
        parts = [h[0], g.mean((0, 1))] + [g[:, i * w:(i + 1) * w].mean((0, 1)) for i in range(_BANDS)]
        return self._torch.cat(parts).cpu().numpy()

    def __call__(self, img_bgr: np.ndarray, size_wh: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
        """Features of a frame and of its mirror image."""
        x = cv2.cvtColor(cv2.resize(img_bgr, size_wh), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        x = self._torch.from_numpy(((x - _MEAN) / _STD).transpose(2, 0, 1))[None].to(self.device)
        return self._one(x), self._one(self._torch.flip(x, dims=[3]))


def sample_frames(frames: Sequence[int], fps: float, kc: KeepersConfig) -> List[int]:
    """The sampled frames of one piece: every view_step_s, starting half a step in."""
    step = max(int(round(fps * kc.view_step_s)), 1)
    first, last = int(frames[0]), int(frames[-1])
    return list(range(first + step // 2, last + 1, step)) or [first]


def piece_view_features(video, frames: Sequence[int], backbone: ViewBackbone, kc: KeepersConfig):
    """(sampled frames, features, mirror features) of one piece."""
    want, got, X, F = set(int(f) for f in frames), [], [], []
    if want:
        for fi, _, img in video.frames(min(want), max(want) + 1):     # one sequential pass (the reader never seeks)
            if fi in want:
                a, b = backbone(img, (kc.view_width_px, kc.view_height_px))
                got.append(int(fi)); X.append(a); F.append(b)
    return got, np.array(X), np.array(F)


def _block(M: np.ndarray, n: int, center: bool) -> np.ndarray:
    M = M - M.mean(0) if center else M
    _, _, vt = np.linalg.svd(M, full_matrices=False)
    Z = M @ vt[:n].T
    s = float(np.sqrt((Z ** 2).sum(1).mean()))
    return Z / s if s > 0 else Z


def group_views(X: np.ndarray, F: np.ndarray, kc: KeepersConfig) -> np.ndarray:
    """Group label per sampled frame of a half (0 .. view_groups - 1). Deterministic. Fewer frames than groups: all 0."""
    n, k = len(X), kc.view_groups
    if n < k:
        return np.zeros(n, int)
    Z = np.hstack([_block((X + F) / 2, kc.view_components, True), _block(X - F, kc.view_mirror_components, False)])
    rng = np.random.default_rng(kc.view_seed)
    best = None
    for _ in range(kc.view_restarts):
        C = Z[rng.choice(n, k, replace=False)]
        for _ in range(100):
            a = ((Z[:, None] - C[None]) ** 2).sum(2).argmin(1)
            C2 = np.array([Z[a == j].mean(0) if (a == j).any() else C[j] for j in range(k)])
            if np.allclose(C2, C):
                break
            C = C2
        a = ((Z[:, None] - C[None]) ** 2).sum(2).argmin(1)
        cost = float(((Z - C[a]) ** 2).sum())
        if best is None or cost < best[0]:
            best = (cost, a)
    return best[1]


def groups_of_frames(frames: np.ndarray, sampled: Sequence[int], groups: Sequence[int]) -> np.ndarray:
    """The group of the nearest sampled frame, for each frame of a track (same piece)."""
    s = np.asarray(sampled)
    idx = np.clip(np.searchsorted(s, frames), 1, len(s) - 1) if len(s) > 1 else np.zeros(len(frames), int)
    if len(s) > 1:
        idx = np.where(np.abs(frames - s[idx - 1]) <= np.abs(s[idx] - frames), idx - 1, idx)
    return np.asarray(groups)[idx]
