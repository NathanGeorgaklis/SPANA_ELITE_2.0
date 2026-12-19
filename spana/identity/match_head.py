"""Per-match appearance head: tells same-kit team-mates apart by learning the match itself (no labels).

General image features (the pinned DINOv2 backbone, no football training) of every clean track crop of a match, and
a small head fitted on that match only, supervised by the tracker alone:
  - the crops of one clean track are one player;
  - two tracks OBSERVED in the same frame are two players;
  - any other pair of tracks is unknown and is never used as "different".
Steps: (1) features = the mean patch token of `stripes` horizontal bands (head to feet) of one backbone layer, each
L2-normalised; (2) centre on the match, keep its `pca_dim` principal directions, whiten what changes inside a track
(closed form); (3) a few linear maps (different seeds, used side by side) trained with a contrastive loss whose negatives are
co-visible tracks only.
Fail closed: a match with too few tracks or co-visible pairs gets no head (MatchHeadError), never a guessed one.

A re-ID OPTION, default off (config reid_match_head.enabled); nothing in the tracker or the target follower reads
it. Evaluation: records/reid_match_head_2026-12-19.
"""
from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import cv2
import numpy as np

import yaml

from ..config import ConfigError, ReidConfig
from .reid import cut_crop

CONFIG_SCHEMA = ("spana.reid_match_head_config", "1.0.0")


@dataclass(frozen=True)
class MatchHeadConfig:
    """config/reid_match_head.yaml. Priors unless a record says otherwise; `margin` is calibrated on DEV."""
    enabled: bool                  # off: `spana.cli match-head` and `embed --match-head` refuse to run
    backbone_record: str           # models/*.json pinning the general backbone (weights sha256)
    backbone_dir: str              # directory with its weights (not in git)
    layer: int                     # backbone hidden layer whose patch tokens are used
    stripes: int                   # horizontal bands, head to feet
    input_h: int
    input_w: int
    sample_every_s: float          # training crops: one frame every so often
    min_track_crops: int           # a track needs this many clean crops to count as "one player"
    min_tracks: int                # fewer usable tracks (or tracks with a co-visible track): no head (fail closed)
    pca_dim: int
    pca_max_rows: int
    within_shrink: float           # ridge on the within-track scatter, as a share of its mean eigenvalue
    out_dim: int                   # per head
    heads: int                     # contrastive maps trained from different seeds, used side by side
    steps: int                     # per head
    tracks_per_batch: int
    crops_per_track: int
    temperature: float
    learning_rate: float
    seed: int
    margin: float                  # score(query, own) - score(query, rival) needed to tell two players apart
    margin_backbone_sha256: str    # the backbone weights the margin was calibrated with

    def validate(self) -> None:
        for n in ("layer", "stripes", "input_h", "input_w", "min_track_crops", "min_tracks", "pca_dim",
                  "pca_max_rows", "out_dim", "heads", "steps", "tracks_per_batch", "crops_per_track"):
            v = getattr(self, n)
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ConfigError(f"reid_match_head.{n} must be a positive integer")
        for n in ("sample_every_s", "within_shrink", "temperature", "learning_rate", "margin"):
            v = getattr(self, n)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not v > 0:
                raise ConfigError(f"reid_match_head.{n} must be > 0")
        if self.min_track_crops < 2 or self.tracks_per_batch < 2 or self.crops_per_track < 2:
            raise ConfigError("reid_match_head: min_track_crops, tracks_per_batch and crops_per_track must be >= 2")
        if not isinstance(self.enabled, bool) or not isinstance(self.seed, int) or len(self.margin_backbone_sha256) != 64:
            raise ConfigError("reid_match_head: enabled must be true/false, seed an integer, the sha256 64 characters")


def load_head_config(path) -> MatchHeadConfig:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or (data.get("schema"), data.get("schema_version")) != CONFIG_SCHEMA:
        raise ConfigError(f"{path}: not a {CONFIG_SCHEMA[0]} {CONFIG_SCHEMA[1]}")
    body = {k: v for k, v in data.items() if k not in ("schema", "schema_version")}
    names = list(MatchHeadConfig.__dataclass_fields__)
    if sorted(body) != sorted(names):
        raise ConfigError(f"{path}: keys differ: missing {sorted(set(names) - set(body))}, "
                          f"unknown {sorted(set(body) - set(names))}")
    mc = MatchHeadConfig(**body)
    mc.validate()
    return mc

NAME, VERSION = "spana_match_head", "1.0.0"
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)
_PATCH = 14


class MatchHeadError(RuntimeError):
    pass


def clean_row(t: dict, rc: ReidConfig) -> bool:
    """A tracker row that is evidence of one player's look: observed, confirmed, certain, uncontested, not mixed."""
    return (t["state"] == "ACTIVE" and t["source"] == "OBSERVED" and t["confirmed"] and t["identity"] == "CERTAIN"
            and not t["contested"] and t["max_overlap_iou"] <= rc.clean_max_iou
            and t["box"][3] - t["box"][1] >= rc.min_crop_height_px)


class StripeFeatures:
    """Model-size BGR crops -> (n, stripes * dim) stripe features of one backbone layer (float32)."""

    def __init__(self, backbone, mc: MatchHeadConfig, batch: int = 128):
        self.backbone, self.mc, self.batch = backbone, mc, batch
        if mc.input_h % _PATCH or mc.input_w % _PATCH or (mc.input_h // _PATCH) < mc.stripes:
            raise MatchHeadError("reid_match_head input size must be a multiple of the patch and hold the stripes")

    def __call__(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
        torch, model, mc = self.backbone._torch, self.backbone.model, self.mc
        gh, gw = mc.input_h // _PATCH, mc.input_w // _PATCH
        out: List[np.ndarray] = []
        for k in range(0, len(crops_bgr), self.batch):
            x = np.stack([((c[:, :, ::-1].astype(np.float32) / 255.0 - _MEAN) / _STD).transpose(2, 0, 1)
                          for c in crops_bgr[k:k + self.batch]])
            with torch.no_grad():
                hs = model(pixel_values=torch.from_numpy(x).to(self.backbone.device),
                           output_hidden_states=True).hidden_states
                p = model.layernorm(hs[mc.layer])[:, 1:].reshape(len(x), gh, gw, -1)
                bands = torch.stack([b.mean(dim=(1, 2)) for b in torch.tensor_split(p, mc.stripes, dim=1)], dim=1)
                bands = bands / bands.norm(dim=-1, keepdim=True).clamp_min(1e-9)
            out.append(bands.reshape(len(x), -1).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 0), np.float32)


@dataclass
class Material:
    """Unlabelled training material of one match (any number of pieces)."""
    X: np.ndarray                  # (n, d) stripe features
    track: np.ndarray              # (n,) track number, unique over the pieces
    covis: np.ndarray              # (m, 2) track numbers observed in one and the same frame

    @staticmethod
    def join(parts: Sequence["Material"]) -> "Material":
        base, X, tr, cv = 0, [], [], []
        for p in parts:
            X.append(p.X); tr.append(p.track + base); cv.append(p.covis + base)
            base += int(max(p.track.max(initial=-1), p.covis.max(initial=-1))) + 1
        return Material(np.concatenate(X), np.concatenate(tr), np.concatenate(cv))


def collect(frames: Iterable[Tuple[int, float, np.ndarray]], tracks_doc: dict, feats: StripeFeatures,
            mc: MatchHeadConfig, rc: ReidConfig) -> Material:
    """Material of one piece. `frames` yields (frame, t, BGR image) for the frames asked by `wanted`."""
    ids = {t["track_id"]: k for k, t in enumerate(tracks_doc["tracklets"])}
    want, covis = wanted(tracks_doc, mc, rc, ids)
    crops, track = [], []
    X: List[np.ndarray] = []
    size = (mc.input_h, mc.input_w)
    for i, _t, img in frames:
        for t in want.get(i, ()):
            try:
                crops.append(cut_crop(img, t["box"], 0.0, size))
            except ValueError:
                continue
            track.append(ids[t["track_id"]])
        if len(crops) >= 512:
            X.append(feats(crops)); crops = []
    if crops:
        X.append(feats(crops))
    if not X:
        raise MatchHeadError("no clean track crop in this piece")
    return Material(np.concatenate(X), np.array(track), np.array(sorted(covis), np.int64).reshape(-1, 2))


def wanted(tracks_doc: dict, mc: MatchHeadConfig, rc: ReidConfig, ids: Dict[str, int] = None):
    """{frame: clean rows} every sample_every_s, and the co-visible track pairs of ALL frames."""
    ids = ids or {t["track_id"]: k for k, t in enumerate(tracks_doc["tracklets"])}
    step = max(1, int(round(mc.sample_every_s * tracks_doc["video"]["fps"])))
    want, covis = {}, set()
    for f in tracks_doc["frames"]:
        seen = sorted(ids[t["track_id"]] for t in f["tracks"] if t["state"] == "ACTIVE" and t["source"] == "OBSERVED")
        covis.update((a, b) for k, a in enumerate(seen) for b in seen[k + 1:])
        if f["frame"] % step == 0:
            rows = [t for t in f["tracks"] if clean_row(t, rc)]
            if rows:
                want[f["frame"]] = rows
    return want, covis


@dataclass
class MatchHead:
    mean: np.ndarray               # (d,)
    proj: np.ndarray               # (d, heads * out_dim): PCA, within-track whitening and each trained map, in one
    heads: int                     # ... matrix; the embedding is the `heads` unit blocks side by side
    stats: dict

    def __call__(self, X: np.ndarray) -> np.ndarray:
        """Unit embeddings; their dot product is the mean of the heads' cosines."""
        y = ((np.asarray(X, np.float32) - self.mean) @ self.proj).astype(np.float64)
        y = y.reshape(len(y), self.heads, -1)
        y = y / np.maximum(np.linalg.norm(y, axis=2, keepdims=True), 1e-12)
        return y.reshape(len(y), -1) / np.sqrt(self.heads)

    def _arrays(self):
        return self.mean.astype(np.float32), self.proj.astype(np.float32), np.array(self.heads, np.int64)

    def sha256(self) -> str:
        return hashlib.sha256(b"".join(a.tobytes() for a in self._arrays())).hexdigest()

    def save(self, path) -> str:
        mean, proj, heads = self._arrays()
        b = io.BytesIO()
        np.savez(b, mean=mean, proj=proj, heads=heads)
        Path(path).write_bytes(b.getvalue())
        return self.sha256()

    @staticmethod
    def load(path) -> "MatchHead":
        z = np.load(path)
        return MatchHead(z["mean"], z["proj"], int(z["heads"]), {})


def fit(m: Material, mc: MatchHeadConfig) -> MatchHead:
    """The match's head. Deterministic for the same material and config (seed in config)."""
    import torch
    X, track = np.asarray(m.X, np.float32), np.asarray(m.track)
    order = np.argsort(track, kind="stable")
    tr, start, count = np.unique(track[order], return_index=True, return_counts=True)
    rows = {int(k): order[s:s + n] for k, s, n in zip(tr, start, count) if n >= mc.min_track_crops}
    nb: Dict[int, List[int]] = {k: [] for k in rows}
    for a, b in m.covis:
        a, b = int(a), int(b)
        if a in rows and b in rows and a != b:
            nb[a].append(b); nb[b].append(a)
    anchors = sorted(k for k in rows if nb[k])
    if len(rows) < mc.min_tracks or len(anchors) < mc.min_tracks:
        raise MatchHeadError(f"too little material for a match head: {len(rows)} usable tracks, {len(anchors)} with a "
                             f"co-visible track (reid_match_head.min_tracks {mc.min_tracks})")
    rng = np.random.default_rng(mc.seed)
    mean = X.mean(0)
    Xc = X - mean
    # (2) the match's principal directions, then whiten the within-track scatter
    sub = Xc[rng.choice(len(Xc), min(len(Xc), mc.pca_max_rows), replace=False)]
    dim = min(mc.pca_dim, X.shape[1], len(sub) - 1)
    P = np.linalg.svd(sub, full_matrices=False)[2][:dim].T
    R = np.concatenate([Xc[r] - Xc[r].mean(0) for r in rows.values()]) @ P
    w, v = np.linalg.eigh((R.T @ R / max(len(R) - 1, 1)).astype(np.float64))
    w = np.maximum(w, 0) + mc.within_shrink * float(w.mean())
    W = (P @ (v / np.sqrt(w)) @ v.T).astype(np.float32)
    # (3) `heads` contrastive maps (seeds seed, seed + 1, ...); negatives = co-visible tracks only. Several heads
    # because one head's few confident mistakes on mixed crops differ from seed to seed (the record).
    Y = torch.from_numpy(Xc @ W)
    Y = Y / Y.norm(dim=1, keepdim=True).clamp_min(1e-9)
    out_dim = min(mc.out_dim, dim)
    nbs = {k: set(v) for k, v in nb.items()}
    maps, losses = [], []
    for h in range(mc.heads):
        rng = np.random.default_rng(mc.seed + h)
        A = torch.nn.Parameter(torch.eye(dim, out_dim))
        opt = torch.optim.AdamW([A], lr=mc.learning_rate, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, mc.steps)
        last = float("nan")
        for _ in range(mc.steps):
            a = anchors[rng.integers(len(anchors))]
            others = sorted(nbs[a])
            rng.shuffle(others)
            ks = [a] + others[:mc.tracks_per_batch - 1]
            idx, lab = [], []
            for k in ks:
                r = rows[k]
                idx += list(rng.choice(r, mc.crops_per_track, replace=len(r) < mc.crops_per_track))
                lab += [k] * mc.crops_per_track
            lab_t = torch.tensor(lab)
            z = Y[torch.tensor(np.array(idx))] @ A
            z = z / z.norm(dim=1, keepdim=True).clamp_min(1e-9)
            sim = z @ z.T / mc.temperature
            pos = (lab_t[:, None] == lab_t[None, :]) & ~torch.eye(len(lab), dtype=torch.bool)
            neg = torch.tensor([[lab[j] in nbs[lab[i]] for j in range(len(lab))] for i in range(len(lab))])
            neg_term = torch.logsumexp(sim.masked_fill(~neg, -1e9), dim=1, keepdim=True)
            loss = ((torch.logaddexp(sim, neg_term) - sim) * pos).sum() / pos.sum().clamp_min(1)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            last = float(loss.detach())
        maps.append(W @ A.detach().numpy())
        losses.append(round(last, 4))
    return MatchHead(mean.astype(np.float32), np.concatenate(maps, axis=1).astype(np.float32), mc.heads,
                     {"crops": int(len(X)), "tracks": len(rows), "tracks_with_covisible": len(anchors),
                      "covisible_pairs": int(sum(len(v) for v in nb.values()) // 2), "final_losses": losses})


@dataclass(frozen=True)
class _Rec:
    """What spana.identity.reid's document builder reads of a model record."""
    name: str
    version: str
    onnx_sha256: str               # here: sha256 of backbone weights sha + head sha (the exact embedder)
    input_size_hw: Tuple[int, int]
    crop_pad: float
    embedding_dim: int


class MatchHeadEmbedder:
    """Drop-in for spana.identity.reid.ReidEmbedder: model-size BGR crops -> L2-normalised embeddings."""

    def __init__(self, feats: StripeFeatures, head: MatchHead):
        mc = feats.mc
        sha = hashlib.sha256((feats.backbone.record["weights_sha256"] + head.sha256() +
                              f"{mc.layer}|{mc.stripes}|{mc.input_h}|{mc.input_w}").encode()).hexdigest()
        self.feats, self.head = feats, head
        self.rec = _Rec(NAME, VERSION, sha, (mc.input_h, mc.input_w), 0.0, int(head.proj.shape[1]))

    def model_id(self) -> dict:
        return {"name": self.rec.name, "version": self.rec.version, "sha256": self.rec.onnx_sha256}

    def __call__(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
        if not len(crops_bgr):
            return np.zeros((0, self.rec.embedding_dim))
        return self.head(self.feats(list(crops_bgr)))
