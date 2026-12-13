"""Keeper slots (spana.keepers): the two goalkeepers of a half, found once and followed.

A goalkeeper is one person for a whole half, so a short track never has to prove on its own that it is a keeper.
Per half (one or more pieces of video with their tracks and detections):

1. candidates: tracks the detector calls goalkeeper in at least `gate_gk_share` of their boxed frames;
2. the candidates are grouped by re-ID similarity; the two groups with the most boxed frames become the two slots
   only with a stated minimum of evidence and a clear gap to any third group, otherwise NO slot exists (UNKNOWN);
3. a candidate enters a slot only with similarity and margin, never while another track of the slot is in the
   picture, never in both slots, and over a short gap only if it is reachable from where he was last seen;
4. per frame a slot is HELD (on one track), OFF_SCREEN, UNCERTAIN or UNKNOWN. A slot is never handed to someone
   else on uncertainty: a missing keeper box is acceptable, a keeper box on the wrong person is not.

With `keepers.by_end` (DECISIONS 2026-12-13; since 1.2.0 an end may be several view groups, see find_ends) the two keepers are told apart by the END OF THE PITCH they stand at,
not by how alike they look: the sampled frames of the half are grouped by view (spana.identity.views), the two
groups where goalkeeper-class tracks concentrate are the ends, a candidate belongs to an end only when its frames
are in that end's group, and within an end the keeper is the person who is there for most of the time (the largest
re-ID group of that end, with a clear gap to the next). Without clear ends or a clear keeper: UNKNOWN.

Kit colour is not used. Track ids are not rewritten; tracks and detections are read only. Slots are named S1 / S2
(most evidence first): two people, no team meaning (the side is the team layer's job).
All thresholds: config `keepers` (priors, DECISIONS 2026-12-11)."""
from __future__ import annotations

import dataclasses
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..artifacts import KEEPERS_SCHEMA, sha256_doc, validate_keepers
from ..config import KeepersConfig, SpanaConfig
from ..provenance import build_provenance

GK_CLASS = "goalkeeper"
SLOTS = ("S1", "S2")


@dataclasses.dataclass
class Candidate:
    piece: str
    track_id: str
    frames: np.ndarray            # observed frames, ascending
    boxes: np.ndarray             # (n, 4) observed boxes
    gk_share: float
    fps: float
    emb: Optional[np.ndarray] = None   # L2-normalised mean re-ID embedding, None when no crop could be cut
    view: Optional[np.ndarray] = None  # view group of each observed frame (by_end), None when views are unknown
    covered: float = 0.0               # share of its frames with another track's box over >= crowd_cover of its box
    end: Optional[int] = None          # 0 / 1: the end of the pitch this track is at (by_end), None: not at one end

    @property
    def key(self) -> Tuple[str, str]:
        return (self.piece, self.track_id)

    @property
    def rows(self) -> int:
        return len(self.frames)

    @property
    def seconds(self) -> float:
        return self.rows / self.fps


def _unit(v: np.ndarray) -> Optional[np.ndarray]:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else None


def piece_candidates(name: str, tracks_doc: dict, det_doc: dict, kc: KeepersConfig) -> List[Candidate]:
    """Goalkeeper-class tracks of one piece (observed rows only)."""
    names = det_doc["model"]["class_names"]
    if GK_CLASS not in names:
        return []
    gk = names.index(GK_CLASS)
    fps = float(tracks_doc["video"]["fps"])
    dets = {f["frame"]: f["detections"] for f in det_doc["frames"]}
    rows: Dict[str, list] = {}
    for fr in tracks_doc["frames"]:
        boxed = [(r["track_id"], r["box"]) for r in fr["tracks"] if r.get("box")]
        for r in fr["tracks"]:
            if r["source"] == "OBSERVED" and r["detection_index"] is not None:
                cls = dets[fr["frame"]][r["detection_index"]][5]
                rows.setdefault(r["track_id"], []).append((fr["frame"], r["box"], cls == gk,
                                                           _cover(r["track_id"], r["box"], boxed)))
    out = []
    for tid in sorted(rows):
        rr = rows[tid]
        if len(rr) / fps < kc.min_track_s:
            continue
        share = sum(1 for r in rr if r[2]) / len(rr)
        if share >= kc.gate_gk_share:
            out.append(Candidate(name, tid, np.array([r[0] for r in rr]), np.array([r[1] for r in rr], float),
                                 round(share, 4), fps,
                                 covered=round(sum(1 for r in rr if r[3] >= kc.crowd_cover) / len(rr), 4)))
    return out


def _cover(tid: str, box, boxed) -> float:
    """Largest share of `box` lying inside another track's box in the same frame."""
    area = max((box[2] - box[0]) * (box[3] - box[1]), 1e-9)
    best = 0.0
    for o, b in boxed:
        if o != tid:
            w, h = min(box[2], b[2]) - max(box[0], b[0]), min(box[3], b[3]) - max(box[1], b[1])
            if w > 0 and h > 0:
                best = max(best, w * h / area)
    return best


def sample_rows(c: Candidate, kc: KeepersConfig) -> List[int]:
    """Row indices of the crops that make the track's embedding: evenly spaced, tall enough where it has them."""
    h = c.boxes[:, 3] - c.boxes[:, 1]
    tall = np.flatnonzero(h >= kc.min_crop_height_px)
    src = tall if len(tall) >= kc.samples else np.arange(c.rows)
    return sorted({int(src[int(round((k + 1) / (kc.samples + 1) * (len(src) - 1)))]) for k in range(kc.samples)})


def embed_candidates(video, cands: Sequence[Candidate], embedder, kc: KeepersConfig) -> None:
    """Fill `emb` for the candidates of one piece from its video (pinned re-ID model)."""
    from .reid import cut_crop
    need: Dict[int, List[Tuple[int, np.ndarray]]] = {}
    for i, c in enumerate(cands):
        for k in sample_rows(c, kc):
            need.setdefault(int(c.frames[k]), []).append((i, c.boxes[k]))
    if not need:
        return
    crops, owner = [], []
    for f, _, img in video.frames(min(need), max(need) + 1):
        for i, box in need.get(f, ()):
            try:
                crops.append(cut_crop(img, box, embedder.rec.crop_pad, embedder.rec.input_size_hw))
                owner.append(i)
            except ValueError:
                pass
    if not crops:
        return
    E, owner = embedder(crops), np.array(owner)
    for i, c in enumerate(cands):
        m = E[owner == i]
        c.emb = _unit(m.mean(0)) if len(m) else None


def camera_chain(tracks_doc: dict) -> Dict[int, np.ndarray]:
    """Cumulative 3x3 camera transform per frame of a piece (None after a CUT / UNKNOWN until the piece ends is NOT
    assumed: a broken link restarts the chain, recorded as a new segment id)."""
    M, seg, out = np.eye(3), 0, {}
    for fr in tracks_doc["frames"]:
        cam = fr["camera"]
        if cam["status"] == "OK" and cam["affine"] is not None:
            M = np.vstack([np.array(cam["affine"], float), [0, 0, 1]]) @ M
        elif cam["status"] != "FIRST":
            M, seg = np.eye(3), seg + 1
        out[fr["frame"]] = (seg, M.copy())
    return out


def _reachable(a: Candidate, b: Candidate, chain: Optional[dict], kc: KeepersConfig) -> Optional[bool]:
    """Is b's first box reachable from a's last box at keeper speed? None when the test does not apply (long gap,
    camera chain broken or unknown)."""
    gap_s = (int(b.frames[0]) - int(a.frames[-1])) / a.fps
    if gap_s > kc.reach_max_gap_s or chain is None:
        return None
    ca, cb = chain.get(int(a.frames[-1])), chain.get(int(b.frames[0]))
    if ca is None or cb is None or ca[0] != cb[0]:
        return None
    la, fb = a.boxes[-1], b.boxes[0]
    foot = np.array([(la[0] + la[2]) / 2, la[3], 1.0])
    carried = (cb[1] @ np.linalg.inv(ca[1]) @ foot)[:2]
    h = max(float(la[3] - la[1]), 1.0)
    d = float(np.hypot(carried[0] - (fb[0] + fb[2]) / 2, carried[1] - fb[3])) / h
    return d <= kc.reach_h_per_s * max(gap_s, 0.0) + kc.reach_slack_h


def _groups(cands: Sequence[Candidate], kc: KeepersConfig) -> List[dict]:
    """Greedy re-ID groups, most boxed frames first. Deterministic: candidates enter longest first."""
    groups: List[dict] = []
    for c in sorted((c for c in cands if c.emb is not None), key=lambda c: (-c.rows, c.piece, c.track_id)):
        best = None
        for g in groups:
            s = float(c.emb @ _unit(g["sum"]))
            if s >= kc.link_similarity and (best is None or s > best[0]):
                best = (s, g)
        if best:
            g = best[1]
            g["sum"] = g["sum"] + c.emb * c.rows
            g["rows"] += c.rows; g["seconds"] += c.seconds; g["n"] += 1
        else:
            groups.append({"sum": c.emb * c.rows, "rows": c.rows, "seconds": c.seconds, "n": 1})
    groups.sort(key=lambda g: -g["seconds"])
    for g in groups:
        g["centre"] = _unit(g["sum"])
    return groups


def _settle(picks: List[Tuple[Candidate, float, float]], excluded: dict, chains: Optional[Dict[str, dict]],
            kc: KeepersConfig) -> List[Tuple[Candidate, float, float]]:
    """The members of one slot: most similar first, never two at once, never unreachable over a short gap."""
    kept: List[Tuple[Candidate, float, float]] = []
    for c, s, m in sorted(picks, key=lambda x: (-x[1], x[0].piece, x[0].track_id)):
        if any(o.piece == c.piece and int(o.frames[0]) <= int(c.frames[-1]) and int(c.frames[0]) <= int(o.frames[-1])
               for o, _, _ in kept):
            excluded[c.key] = "OVERLAPS_SLOT_TRACK"
        else:
            kept.append((c, s, m))
    changed = True
    while changed:       # reach over short gaps: the less similar of an unreachable pair leaves
        changed = False
        kept.sort(key=lambda x: (x[0].piece, int(x[0].frames[0])))
        for (c1, s1, _), (c2, s2, _) in zip(kept[:-1], kept[1:]):
            if c1.piece != c2.piece:
                continue
            if _reachable(c1, c2, (chains or {}).get(c1.piece), kc) is False:
                drop = c1 if s1 < s2 else c2
                excluded[drop.key] = "UNREACHABLE"
                kept = [x for x in kept if x[0] is not drop]
                changed = True
                break
    return kept


def find_ends(cands: Sequence[Candidate], kc: KeepersConfig) -> dict:
    """Which view groups are the two sides of the pitch: where goalkeeper-class tracks spend their time. A side is
    one or more view groups TIED together by the tracks themselves (a track with at least side_track_min_s in two
    groups ties them by the shorter of its two times); a keeper does not play at both ends within a half, so the
    two sides are not tied to each other. Seeds: the group with the most candidate time and the largest group not
    tied to it. Another group joins a seed's side when it is tied to that seed (side_min_tie_s) and hardly to the
    other (side_max_other_tie of its own tie); otherwise it is MIDDLE and nobody in it is placed. Sets `end` on
    every candidate. Returns {"ends": (seed0, seed1) | None, "sides": ([groups], [groups]) | None, "seconds"}."""
    k = kc.view_groups
    cnt = np.zeros((len(cands), k))
    for i, c in enumerate(cands):
        c.end = None
        if c.view is not None:
            cnt[i] = np.bincount(c.view, minlength=k)[:k] / c.fps
    sec = cnt.sum(0)
    out = {"ends": None, "sides": None, "seconds": [round(float(x), 2) for x in sec]}
    tie = np.zeros((k, k))
    for g in range(k):
        for h in range(g + 1, k):
            m = (cnt[:, g] >= kc.side_track_min_s) & (cnt[:, h] >= kc.side_track_min_s)
            tie[g, h] = tie[h, g] = float(np.minimum(cnt[m, g], cnt[m, h]).sum())
    order = [int(g) for g in np.argsort(-sec, kind="stable")]
    a = order[0]
    free = [g for g in order[1:] if tie[a, g] < kc.side_min_tie_s]
    if not free:
        return out
    b = free[0]
    sides, middle = ([a], [b]), []
    for g in order:
        if g in (a, b):
            continue
        t = (tie[g, a], tie[g, b])
        e = 0 if t[0] >= t[1] else 1
        if t[e] >= kc.side_min_tie_s and t[1 - e] <= kc.side_max_other_tie * t[e]:
            sides[e].append(g)
        else:
            middle.append(g)
    total = [float(sec[sd].sum()) for sd in sides]
    if min(total) < kc.min_evidence_s:
        return out
    if middle and max(float(sec[g]) for g in middle) > kc.max_third_ratio * min(total):
        return out
    if total[1] > total[0]:
        sides, (a, b) = (sides[1], sides[0]), (b, a)
    out["ends"], out["sides"] = (a, b), (sorted(sides[0]), sorted(sides[1]))
    for c in cands:
        if c.view is None:
            continue
        share = [float(np.isin(c.view, sd).mean()) for sd in out["sides"]]
        for e in (0, 1):
            if share[e] >= kc.end_min_share and share[1 - e] <= kc.end_max_other_share:
                c.end = e
    return out


def decide_by_end(cands: Sequence[Candidate], kc: KeepersConfig, chains: Optional[Dict[str, dict]] = None) -> dict:
    """The slot decision with the two keepers told apart by the end of the pitch (pure; `view` must be set on the
    candidates). Same result shape as decide(), plus "views"."""
    ends = find_ends(cands, kc)
    excluded: Dict[Tuple[str, str], str] = {}
    for c in cands:
        if c.end is None:
            excluded[c.key] = "NOT_AT_ONE_END"
        elif c.covered >= kc.crowd_max_share:
            excluded[c.key] = "CROWDED"
        elif c.emb is None:
            excluded[c.key] = "NO_EMBEDDING"
    res = {"status": "UNKNOWN", "reason": None, "groups": [], "slots": {s: [] for s in SLOTS}, "excluded": excluded,
           "views": ends}
    if ends["ends"] is None:
        res["reason"] = "ENDS_NOT_FOUND"
        return res
    per_end, picks = [], {}
    for e in (0, 1):
        groups = _groups([c for c in cands if c.end == e and c.key not in excluded], kc)
        res["groups"] += [{"end": e, "tracks": g["n"], "frames": g["rows"], "seconds": round(g["seconds"], 2)}
                          for g in groups]
        per_end.append(groups)
    for e in (0, 1):
        groups = per_end[e]
        if not groups or groups[0]["seconds"] < kc.min_evidence_s or groups[0]["n"] < kc.min_tracks:
            res["reason"] = "TOO_LITTLE_EVIDENCE"
            return res
        if len(groups) > 1 and groups[1]["seconds"] > kc.max_third_ratio * groups[0]["seconds"]:
            res["reason"] = "END_HAS_NO_CLEAR_KEEPER"
            return res
    for e in (0, 1):
        centres = np.array([g["centre"] for g in per_end[e]])
        picks[e] = []
        for c in cands:
            if c.end != e or c.key in excluded:
                continue
            sims = centres @ c.emb
            s = float(sims[0])
            margin = s - float(np.max(sims[1:])) if len(sims) > 1 else s
            if s < kc.member_similarity:
                excluded[c.key] = "BELOW_LINK_SIMILARITY"
            elif margin < kc.margin:
                excluded[c.key] = "MARGIN"
            else:
                picks[e].append((c, s, margin))
    for e, slot in enumerate(SLOTS):
        res["slots"][slot] = _settle(picks[e], excluded, chains, kc)
    res["status"], res["reason"] = "ESTABLISHED", "TWO_ENDS"
    return res


def decide(cands: Sequence[Candidate], kc: KeepersConfig, chains: Optional[Dict[str, dict]] = None) -> dict:
    """The slot decision over the candidates of a half (pure: no video, no documents).
    Returns {"status", "reason", "groups", "slots": {S: [(Candidate, similarity, margin)]}, "excluded": {key: reason}}."""
    excluded: Dict[Tuple[str, str], str] = {c.key: "NO_EMBEDDING" for c in cands if c.emb is None}
    groups = _groups(cands, kc)
    summary = [{"tracks": g["n"], "frames": g["rows"], "seconds": round(g["seconds"], 2)} for g in groups]
    res = {"status": "UNKNOWN", "reason": None, "groups": summary, "slots": {s: [] for s in SLOTS}, "excluded": excluded}
    if len(groups) < 2:
        res["reason"] = "FEWER_THAN_TWO_GROUPS"
        return res
    a, b = groups[0], groups[1]
    if min(a["seconds"], b["seconds"]) < kc.min_evidence_s or min(a["n"], b["n"]) < kc.min_tracks:
        res["reason"] = "TOO_LITTLE_EVIDENCE"
        return res
    if float(a["centre"] @ b["centre"]) >= kc.link_similarity:
        res["reason"] = "SLOTS_NOT_DISTINCT"
        return res
    if len(groups) > 2 and groups[2]["seconds"] > kc.max_third_ratio * b["seconds"]:
        res["reason"] = "THIRD_GROUP_TOO_LARGE"
        return res
    centres = np.array([g["centre"] for g in groups])
    picks: Dict[str, List[Tuple[Candidate, float, float]]] = {s: [] for s in SLOTS}
    for c in cands:
        if c.emb is None:
            continue
        sims = centres @ c.emb
        k = int(np.argmax(sims[:2]))
        s = float(sims[k])
        margin = s - float(np.max(np.delete(sims, k)))
        if s < kc.link_similarity:
            excluded[c.key] = "BELOW_LINK_SIMILARITY"
        elif margin < kc.margin:
            excluded[c.key] = "MARGIN"
        else:
            picks[SLOTS[k]].append((c, s, margin))
    for slot in SLOTS:
        res["slots"][slot] = _settle(picks[slot], excluded, chains, kc)
    res["status"], res["reason"] = "ESTABLISHED", "TWO_GROUPS"
    return res


def _runs(states: List[Tuple[str, str, Optional[str]]], frames: List[int]) -> List[dict]:
    out: List[dict] = []
    for f, st in zip(frames, states):
        if out and (out[-1]["state"], out[-1]["reason"], out[-1]["track_id"]) == st and out[-1]["frame_end"] == f - 1:
            out[-1]["frame_end"] = f
        else:
            out.append({"frame": f, "frame_end": f, "state": st[0], "reason": st[1], "track_id": st[2]})
    return out


def timeline(piece: str, frames: List[int], members: Sequence[Candidate], unplaced: Sequence[Candidate],
             established: bool, why: str) -> List[dict]:
    """Per-frame state of one slot over one piece, run-length encoded."""
    if not established:
        return [{"frame": frames[0], "frame_end": frames[-1], "state": "UNKNOWN", "reason": why, "track_id": None}]
    held, inside, loose = {}, set(), set()
    for c in members:
        if c.piece == piece:
            for f in c.frames:
                held[int(f)] = c.track_id
            inside.update(range(int(c.frames[0]), int(c.frames[-1]) + 1))
    for c in unplaced:
        if c.piece == piece:
            loose.update(int(f) for f in c.frames)
    states = []
    for f in frames:
        if f in held:
            states.append(("HELD", "SLOT_TRACK_OBSERVED", held[f]))
        elif f in inside:
            states.append(("UNCERTAIN", "SLOT_TRACK_NOT_OBSERVED", None))
        elif f in loose:
            states.append(("UNCERTAIN", "UNPLACED_GOALKEEPER_CLASS_TRACK", None))
        else:
            states.append(("OFF_SCREEN", "NO_SLOT_TRACK_IN_VIEW", None))
    return _runs(states, frames)


def keepers_document(half: dict, pieces: Sequence[dict], cfg: SpanaConfig, embedder=None,
                     argv: Sequence[str] = (), backbone=None) -> dict:
    """Validated spana.keepers document for one half.
    half: {"match_id", "half"}; pieces: [{"name", "tracks": doc, "detections": doc, "video": VideoSource | None,
    "embeddings": {track_id: vector} | None, "views": {"frames": [...], "groups": [...]} | None}] in time order.
    A piece needs a video (and `embedder`) or embeddings; with keepers.by_end also a video (and `backbone`) or views."""
    kc = cfg.keepers
    cands: List[Candidate] = []
    chains, inputs, frames_of = {}, [], {}
    for p in pieces:
        t, d = p["tracks"], p["detections"]
        if t["detections_sha256"] != sha256_doc(d):
            raise ValueError(f"piece {p['name']}: the detections are not the ones the tracks were made from")
        pc = piece_candidates(p["name"], t, d, kc)
        if p.get("embeddings") is not None:
            for c in pc:
                v = p["embeddings"].get(c.track_id)
                c.emb = None if v is None else _unit(np.array(v, float))
        elif pc:
            if p.get("video") is None or embedder is None:
                raise ValueError(f"piece {p['name']}: no video / embedder and no embeddings")
            if p["video"].meta.sha256 != t["video"]["sha256"]:
                raise ValueError(f"piece {p['name']}: the video differs from the tracks document's video")
            embed_candidates(p["video"], pc, embedder, kc)
        cands += pc
        chains[p["name"]] = camera_chain(t)
        frames_of[p["name"]] = [fr["frame"] for fr in t["frames"]]
        inputs.append({"piece": p["name"], "video_sha256": t["video"]["sha256"], "tracks_sha256": sha256_doc(t),
                       "detections_sha256": t["detections_sha256"], "fps": float(t["video"]["fps"]),
                       "frame": frames_of[p["name"]][0], "frame_end": frames_of[p["name"]][-1]})
    views_doc = None
    if kc.by_end:
        from .views import group_views, groups_of_frames, piece_view_features, sample_frames
        given = [p.get("views") for p in pieces]
        if any(v is None for v in given):
            if backbone is None or any(p.get("video") is None for p in pieces):
                raise ValueError("keepers.by_end needs views for every piece, or a video for every piece and a backbone")
            feats = [piece_view_features(p["video"], sample_frames(frames_of[p["name"]], float(p["tracks"]["video"]["fps"]), kc),
                                         backbone, kc) for p in pieces]
            labels = group_views(np.vstack([x for _, x, _ in feats]), np.vstack([f for _, _, f in feats]), kc)
            given, at = [], 0
            for fr, _, _ in feats:
                given.append({"frames": fr, "groups": [int(g) for g in labels[at:at + len(fr)]]})
                at += len(fr)
        by_piece = {p["name"]: v for p, v in zip(pieces, given)}
        for c in cands:
            v = by_piece[c.piece]
            c.view = groups_of_frames(c.frames, v["frames"], v["groups"]) if len(v["frames"]) else None
        res = decide_by_end(cands, kc, chains)
        allg = [g for v in given for g in v["groups"]]
        views_doc = {"sampled_frames": len(allg),
                     "frames_per_group": [int(n) for n in np.bincount(allg, minlength=kc.view_groups)] if allg else [],
                     "candidate_seconds_per_group": res["views"]["seconds"],
                     "ends": None if res["views"]["ends"] is None else list(res["views"]["ends"]),
                     "sides": None if res["views"]["sides"] is None else [list(x) for x in res["views"]["sides"]],
                     "backbone": None if backbone is None else backbone.model_id()}
    else:
        res = decide(cands, kc, chains)
    ok = res["status"] == "ESTABLISHED"
    placed = {c.key for s in SLOTS for c, _, _ in res["slots"][s]}
    unplaced = [c for c in cands if c.key not in placed]
    slots = []
    for s in SLOTS:
        mem = res["slots"][s]
        slots.append({
            "slot": s,
            "evidence_frames": int(sum(c.rows for c, _, _ in mem)),
            "tracks": [{"piece": c.piece, "track_id": c.track_id, "frame": int(c.frames[0]),
                        "frame_end": int(c.frames[-1]), "observed_frames": c.rows, "gk_share": c.gk_share,
                        "similarity": round(sim, 4), "margin": round(m, 4)}
                       for c, sim, m in sorted(mem, key=lambda x: (x[0].piece, int(x[0].frames[0])))],
            "timeline": [{"piece": p["name"], **run} for p in pieces
                         for run in timeline(p["name"], frames_of[p["name"]], [c for c, _, _ in mem], unplaced, ok,
                                             res["reason"])]})
    doc = {"schema": KEEPERS_SCHEMA[0], "schema_version": KEEPERS_SCHEMA[1],
           "provenance": build_provenance(config_sha256=cfg.sha256(), argv=list(argv) or sys.argv,
                                          inputs={i["piece"]: i["tracks_sha256"] for i in inputs}),
           "half": dict(half), "inputs": inputs, "keepers_config": dataclasses.asdict(kc),
           "model": None if embedder is None else embedder.model_id(),
           "status": res["status"], "reason": res["reason"], "groups": res["groups"], "views": views_doc,
           "candidates": len(cands), "slots": slots,
           "unplaced": [{"piece": c.piece, "track_id": c.track_id, "frame": int(c.frames[0]),
                         "frame_end": int(c.frames[-1]), "observed_frames": c.rows, "gk_share": c.gk_share,
                         "reason": res["excluded"][c.key] if ok else "NO_SLOTS"}
                        for c in sorted(unplaced, key=lambda c: (c.piece, int(c.frames[0]), c.track_id))]}
    validate_keepers(doc)
    return doc
