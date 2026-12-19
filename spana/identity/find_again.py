"""Find the target again with the per-match appearance head (`target.find_again`, spana.target 2.14.0; DECISIONS
2026-12-19, records/target_find_again_2026-12-19). Target layer only: reads the tracks, the follower's answers, the
head's clean-crop embeddings and (optionally) the teams document and tracks other identities hold. Never changes them.

After a loss (a TARGET frame followed by a frame that is not), the rest of the unbroken shot is searched, up to his
next TARGET answer:

  crops       clean crops only, on both sides (spana.identity.match_head.clean_row), at least
              find_again_sample_gap_s apart. His side: the last find_again_max_crops clean crops of his own TARGET
              answers before the loss (answers this stage made are never a reference). A track's side: its first
              find_again_max_crops clean crops in the search window. Each side is split alternately into two
              separate crop sets; both need find_again_min_crops crops, or there is no reference / no candidate.
  ruled out   before comparing, a track is not a candidate when
                SEEN_WITH_TARGET  it is seen in a frame beside a TARGET answer of his, as a separate box (overlap at
                                  most find_again_separate_max_iou; a box on top of his own is not a second person);
                OTHER_TEAM        the teams document gives it a decided label other than his (the other team, the
                                  other role);
                REFEREE           ... and that label is a referee role;
                HELD              another identity holds it (a keeper slot, another followed player);
                OLD_TRACK_SEEN    it is seen beside the track he was followed on while that track is still observed
                                  in the loss, and the tracker links the two in no way (not a possible predecessor or
                                  identity rival of each other, no shared one): he is still on, or next to, his old
                                  track.
  accept      one winner: the best candidate on BOTH crop sets, on each ahead of every other candidate by the pinned
              margin (config/reid_match_head.yaml; a candidate scoring below 0 counts as 0). A lone candidate has
              nobody to be clear of and is not accepted. Anything else: no answer (fail closed).
  answer      TARGET (reason FIND_AGAIN) on the winner's observed boxes from where that track starts (never before
              the loss) while its identity is CERTAIN, back and forward from the crops that decided.
  keep        every further find_again_check_crops clean crops of the winner are compared with his reference again;
  checking    when they no longer lead the best other candidate by the margin, the answer ends at the last crop that
              still did (DROPPED). The answer also ends where the track turns IDENTITY_UNCERTAIN, at his next TARGET
              answer and at the end of the shot.
  camera cut  the frames after a CUT / UNKNOWN camera frame are searched the same way but kept apart
              (`across_cut` true): applied only with find_again_across_cut, otherwise reported and not answered.

Nothing the follower answered is changed: a find only answers frames that had no TARGET answer.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..records import CameraStatus, TargetReason, TargetState, TrackState

HEAD_CROPS_SCHEMA = ("spana.head_crops", "1.0.0")
_BREAKS = (CameraStatus.CUT.value, CameraStatus.UNKNOWN.value)
_REFEREE = ("REFEREE_OTHER", "REFEREE")
FIND_KEYS = ("track_id", "last_target_frame", "from_frame", "to_frame", "across_cut", "automatic", "ended",
             "evidence", "answers", "replaced")
EVIDENCE_KEYS = ("margin", "scores", "seconds", "second_tracks", "candidates", "ruled_out", "reference_crops",
                 "crops", "decided_frame", "checks", "dropped")
ENDED = ("TRACK_END", "IDENTITY_UNCERTAIN", "NEXT_TARGET", "SHOT_END", "DROPPED")


class HeadCrops:
    """The per-match head's embedding of every clean crop of a tracks document, keyed (frame, track id)."""

    def __init__(self, emb: Dict[Tuple[int, str], np.ndarray], meta: dict):
        self.emb, self.meta = emb, meta

    @classmethod
    def build(cls, frames: Iterable[Tuple[int, float, np.ndarray]], tracks_doc: dict, embedder, rc,
              tracks_sha256: str = "") -> "HeadCrops":
        """frames: (frame index, time, BGR image) covering the document; embedder: a
        spana.identity.match_head.MatchHeadEmbedder."""
        from .match_head import clean_row
        from .reid import cut_crop
        want = {}
        for fr in tracks_doc["frames"]:
            rows = [t for t in fr["tracks"] if clean_row(t, rc)]
            if rows:
                want[fr["frame"]] = rows
        emb: Dict[Tuple[int, str], np.ndarray] = {}
        size = tuple(embedder.rec.input_size_hw)
        last = max(want) if want else -1
        for i, _, img in frames:
            if i > last:
                break
            rows = want.get(i)
            if not rows:
                continue
            E = embedder([cut_crop(img, t["box"], 0.0, size) for t in rows])
            for t, e in zip(rows, E):
                emb[(i, t["track_id"])] = np.asarray(e, dtype=np.float32)
        meta = {"schema": HEAD_CROPS_SCHEMA[0], "schema_version": HEAD_CROPS_SCHEMA[1], "tracks_sha256": tracks_sha256,
                "model": embedder.model_id(), "clean_max_iou": rc.clean_max_iou,
                "min_crop_height_px": rc.min_crop_height_px}
        return cls(emb, meta)

    def save(self, path) -> str:
        keys = sorted(self.emb)
        dim = next(iter(self.emb.values())).shape[0] if keys else 0
        np.savez_compressed(path, meta=np.array(json.dumps(self.meta, sort_keys=True)),
                            frames=np.array([k[0] for k in keys], dtype=np.int64),
                            tracks=np.array([k[1] for k in keys], dtype=str),
                            emb=np.stack([self.emb[k] for k in keys]) if keys else np.zeros((0, dim), np.float32))
        return self.sha256()

    @staticmethod
    def load(path, tracks_sha256: Optional[str] = None) -> "HeadCrops":
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        if (meta.get("schema"), meta.get("schema_version")) != HEAD_CROPS_SCHEMA:
            raise ValueError(f"{path}: not a {HEAD_CROPS_SCHEMA[0]} {HEAD_CROPS_SCHEMA[1]} file")
        if tracks_sha256 is not None and meta["tracks_sha256"] != tracks_sha256:
            raise ValueError(f"{path}: made from another tracks document")
        return HeadCrops({(int(f), str(t)): e for f, t, e in zip(z["frames"], z["tracks"], z["emb"])}, meta)

    def sha256(self) -> str:
        h = hashlib.sha256(json.dumps(self.meta, sort_keys=True).encode())
        for k in sorted(self.emb):
            h.update(f"{k[0]}|{k[1]}".encode())
            h.update(np.ascontiguousarray(self.emb[k], dtype=np.float32).tobytes())
        return h.hexdigest()


def team_labels(teams_doc: dict, clip: str) -> Dict[str, List[Tuple[int, int, str]]]:
    """{track: [(first frame, last frame, decided label)]} of one clip of a spana.teams document (UNKNOWN left out)."""
    out: Dict[str, List[Tuple[int, int, str]]] = {}
    for r in teams_doc["tracks"]:
        if r["clip"] != clip:
            continue
        segs = [(s["frame"], s["frame_end"], s["label"]) for s in r["segments"] if s["label"] != "UNKNOWN"]
        if segs:
            out[r["track_id"]] = segs
    return out


def held_by_keepers(keepers_doc: dict, clip: str, own_tracks: Iterable[str]) -> Dict[str, str]:
    """{track: holder} for the tracks of every keeper slot that holds none of the target's own tracks."""
    own = set(own_tracks)
    out: Dict[str, str] = {}
    for s in keepers_doc.get("slots", []):
        tids = {t["track_id"] for t in s["tracks"] if t.get("piece", t.get("clip")) == clip}
        if tids & own:
            continue
        for t in tids:
            out[t] = f"KEEPER_SLOT_{s['slot']}"
    return out


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-12)


def _mean(embs: Sequence[np.ndarray]) -> np.ndarray:
    return _unit(np.mean(np.stack(embs).astype(np.float64), axis=0))


class _Index:
    """What the search needs from a tracks document and the crops (built once)."""

    def __init__(self, tracks_doc: dict, crops: HeadCrops):
        self.frames = tracks_doc["frames"]
        self.t = {fr["frame"]: fr["t"] for fr in self.frames}
        self.order = [fr["frame"] for fr in self.frames]
        self.pos = {f: n for n, f in enumerate(self.order)}
        self.cam = {fr["frame"]: fr["camera"]["status"] for fr in self.frames}
        self.row: Dict[Tuple[int, str], dict] = {}
        self.seen: Dict[str, List[int]] = {}        # frames with an observed box
        self.rows_of: Dict[str, List[int]] = {}
        self.link: Dict[str, set] = {}
        for fr in self.frames:
            for r in fr["tracks"]:
                tid = r["track_id"]
                self.row[(fr["frame"], tid)] = r
                self.rows_of.setdefault(tid, []).append(fr["frame"])
                ln = self.link.setdefault(tid, set())
                ln.update(r["possible_predecessors"])
                ln.update(r.get("identity_rivals") or ())
                if r["source"] == "OBSERVED":
                    self.seen.setdefault(tid, []).append(fr["frame"])
        self.crops: Dict[str, List[int]] = {}
        for (f, tid) in sorted(crops.emb):
            if (f, tid) in self.row:
                self.crops.setdefault(tid, []).append(f)
        self.emb = crops.emb

    def sampled(self, tid: str, lo: int, hi: int, gap_s: float) -> List[int]:
        """Frames of tid's clean crops in [lo, hi], each at least gap_s after the one before."""
        out, last = [], None
        for f in self.crops.get(tid, ()):
            if f < lo or f > hi:
                continue
            if last is None or self.t[f] - last >= gap_s - 1e-9:
                out.append(f)
                last = self.t[f]
        return out

    def linked(self, a: str, b: str) -> bool:
        la, lb = self.link.get(a, set()), self.link.get(b, set())
        return a in lb or b in la or bool(la & (lb | {b})) or bool(lb & (la | {a}))


def _losses(frames: Sequence[dict]) -> List[int]:
    """Indices n of TARGET answers whose next answer is not TARGET."""
    T = TargetState.TARGET.value
    return [n for n in range(len(frames) - 1) if frames[n]["state"] == T and frames[n + 1]["state"] != T]


def _decide(ix: _Index, frames: Sequence[dict], n_loss: int, lo: int, hi: int, across: bool, tc, margin: float,
            labels: Optional[Dict[str, List[Tuple[int, int, str]]]], held: Dict[str, str]) -> dict:
    """One search of the frames lo..hi (frame numbers) for the loss after answers[n_loss]. Returns the log entry; with
    a winner it carries "find"."""
    T = TargetState.TARGET.value
    FA = TargetReason.FIND_AGAIN.value
    s = frames[n_loss]["frame"]
    log = {"last_target_frame": s, "window": [lo, hi], "across_cut": across, "outcome": None, "candidates": 0,
           "ruled_out": {}, "top": []}
    k, gap = tc.find_again_min_crops, tc.find_again_sample_gap_s
    answered = [(fr["frame"], fr["track_id"], fr["box"], fr["reason"]) for fr in frames if fr["state"] == T]
    # ---- his reference: clean crops of his own answers before the loss (never an answer of this stage)
    ref: List[Tuple[int, str]] = []
    last_t = None
    for f, tid, _box, why in answered:
        if f > s:
            break
        if why == FA or (f, tid) not in ix.emb:
            continue
        if last_t is None or ix.t[f] - last_t >= gap - 1e-9:
            ref.append((f, tid))
            last_t = ix.t[f]
    ref = ref[-tc.find_again_max_crops:]
    if len(ref) < 2 * k:
        log["outcome"] = "NO_REFERENCE"
        return log
    ref_sets = [_mean([ix.emb[c] for c in ref[i::2]]) for i in (0, 1)]
    # ---- ruled out before comparing
    beside: set = set()                 # seen beside a TARGET answer of his, as a separate box
    for f, tid, box, _why in answered:
        for r in ix.frames[ix.pos[f]]["tracks"]:
            if r["track_id"] != tid and r["source"] == "OBSERVED" and r["track_id"] not in beside and \
                    _iou(r["box"], box) <= tc.find_again_separate_max_iou:
                beside.add(r["track_id"])
    mine = None
    if labels is not None:
        own = {lab for f, tid, _b, _w in answered for (a, b, lab) in labels.get(tid, ()) if a <= f <= b}
        mine = next(iter(own)) if len(own) == 1 else None
    old: Dict[str, set] = {}            # the track(s) he was followed on, still observed in the window
    for fr in frames[n_loss + 1:]:
        if fr["frame"] > hi:
            break
        if fr["frame"] >= lo and fr["state"] != T and fr["track_id"] is not None:
            r = ix.row.get((fr["frame"], fr["track_id"]))
            if r is not None and r["state"] == TrackState.ACTIVE.value:
                old.setdefault(fr["track_id"], set()).add(fr["frame"])
    cands: Dict[str, List[int]] = {}
    for tid in sorted(ix.crops):
        cs = ix.sampled(tid, lo, hi, gap)[:tc.find_again_max_crops]
        if len(cs) < 2 * k:
            continue
        why = None
        if tid in beside:
            why = "SEEN_WITH_TARGET"
        elif tid in held:
            why = "HELD"
        elif mine is not None and any(lab != mine for (a, b, lab) in labels.get(tid, ()) if b >= lo and a <= hi):
            other = [lab for (a, b, lab) in labels[tid] if b >= lo and a <= hi and lab != mine]
            why = "REFEREE" if any(o in _REFEREE for o in other) else "OTHER_TEAM"
        else:
            seen = set(ix.seen.get(tid, ()))
            for o, fs in old.items():
                if o != tid and seen & fs and not ix.linked(tid, o):
                    why = "OLD_TRACK_SEEN"
                    break
        if why is not None:
            log["ruled_out"][why] = log["ruled_out"].get(why, 0) + 1
            continue
        cands[tid] = cs
    log["candidates"] = len(cands)
    if not cands:
        log["outcome"] = "NO_CANDIDATE"
        return log
    # ---- compare: two separate crop sets
    score = {tid: [float(ref_sets[i] @ _mean([ix.emb[(f, tid)] for f in cs[i::2]])) for i in (0, 1)]
             for tid, cs in cands.items()}
    rank = [sorted(score, key=lambda t: (-score[t][i], t)) for i in (0, 1)]
    log["top"] = [[t, round(score[t][0], 4), round(score[t][1], 4)] for t in rank[0][:3]]
    w = rank[0][0]
    if rank[1][0] != w:
        log["outcome"] = "SETS_DISAGREE"
        return log
    if len(cands) < 2:
        log["outcome"] = "LONE_CANDIDATE"       # nobody to be clear of: the margin is not an absolute level
        return log
    second_t = [rank[i][1] for i in (0, 1)]
    second = [max(score[second_t[i]][i], 0.0) for i in (0, 1)]
    if not all(score[w][i] - second[i] >= margin for i in (0, 1)):
        log["outcome"] = "NOT_CLEAR"
        return log
    # ---- the answer: from where the track starts, while CERTAIN; keep checking
    used = cands[w]
    rows = [f for f in ix.rows_of[w] if lo <= f <= hi]
    certain = lambda f: ix.row[(f, w)]["identity"] == "CERTAIN"      # noqa: E731
    a = b = rows.index(used[0])
    while a > 0 and certain(rows[a - 1]):
        a -= 1
    ended = "TRACK_END"
    while b + 1 < len(rows) and certain(rows[b + 1]):
        b += 1
    if b + 1 < len(rows):
        ended = "IDENTITY_UNCERTAIN"
    elif rows[b] == hi and ix.rows_of[w][-1] > hi:
        ended = "NEXT_TARGET" if any(f > hi for f, *_ in answered) and \
            ix.pos[hi] + 1 < len(ix.order) and ix.cam[ix.order[ix.pos[hi] + 1]] not in _BREAKS else "SHOT_END"
    first, last = rows[a], rows[b]
    best_other = max([0.0] + [max(v) for t, v in score.items() if t != w])
    ref_all = _mean([ix.emb[c] for c in ref])
    later = [f for f in ix.sampled(w, used[0], last, gap) if f > used[-1]]
    checks, dropped = [], None
    n_c = tc.find_again_check_crops
    for i in range(0, len(later) - n_c + 1, n_c):
        chunk = later[i:i + n_c]
        v = float(ref_all @ _mean([ix.emb[(f, w)] for f in chunk]))
        if v - best_other < margin:
            dropped = {"frame": chunk[0], "score": round(v, 4)}
            last = later[i - 1] if i > 0 else used[-1]
            ended = "DROPPED"
            break
        checks.append([chunk[-1], round(v, 4)])
    answers = []
    base_target = {fr["frame"] for fr in frames if fr["state"] == T}
    for f in rows[a:b + 1]:
        if f > last:
            break
        r = ix.row[(f, w)]
        if r["state"] == TrackState.ACTIVE.value and r["source"] == "OBSERVED" and f not in base_target:
            answers.append([f, [float(x) for x in r["box"]]])
    if not answers:
        log["outcome"] = "NOTHING_TO_ANSWER"
        return log
    log["outcome"] = "FOUND"
    log["find"] = {
        "track_id": w, "last_target_frame": s, "from_frame": answers[0][0], "to_frame": answers[-1][0],
        "across_cut": across, "automatic": True, "ended": ended,
        "evidence": {"margin": margin, "scores": [round(v, 4) for v in score[w]],
                     "seconds": [round(v, 4) for v in second], "second_tracks": second_t,
                     "candidates": len(cands), "ruled_out": dict(log["ruled_out"]), "reference_crops": len(ref),
                     "crops": len(used), "decided_frame": used[-1], "checks": checks, "dropped": dropped},
        "answers": answers, "replaced": []}
    return log


def apply_finds(frames: Sequence[dict], finds: Sequence[dict]) -> Tuple[List[dict], List[dict]]:
    """(answers with the finds laid over them, the finds with `replaced` filled: the answers they took the place of).
    A find only answers frames without a TARGET answer; anything else raises (fail closed)."""
    out = [dict(fr) for fr in frames]
    pos = {fr["frame"]: n for n, fr in enumerate(out)}
    done = []
    for fd in finds:
        fd = dict(fd)
        fd["replaced"] = []
        for f, box in fd["answers"]:
            n = pos.get(f)
            if n is None:
                raise ValueError(f"find on {fd['track_id']}: frame {f} is not in the document")
            fr = out[n]
            if fr["state"] == TargetState.TARGET.value:
                raise ValueError(f"find on {fd['track_id']}: frame {f} already has a TARGET answer")
            fd["replaced"].append([f, fr["state"], fr["reason"], fr["track_id"], fr["box"]])
            out[n] = {"frame": f, "t": fr["t"], "state": TargetState.TARGET.value,
                      "reason": TargetReason.FIND_AGAIN.value, "track_id": fd["track_id"], "box": list(box)}
        done.append(fd)
    return out, done


def restore(frames: Sequence[dict], finds: Sequence[dict]) -> List[dict]:
    """The answers as they were before the finds (from each find's `replaced`)."""
    out = [dict(fr) for fr in frames]
    pos = {fr["frame"]: n for n, fr in enumerate(out)}
    for fd in finds:
        for f, state, reason, tid, box in fd["replaced"]:
            out[pos[f]] = {"frame": f, "t": out[pos[f]]["t"], "state": state, "reason": reason, "track_id": tid,
                           "box": box}
    return out


def find_again(tracks_doc: dict, frames: Sequence[dict], crops: HeadCrops, tc, margin: float,
               labels: Optional[Dict[str, List[Tuple[int, int, str]]]] = None,
               held: Optional[Dict[str, str]] = None) -> Tuple[List[dict], List[dict]]:
    """(finds to apply, log of every search). frames: the follower's answers without finds. Losses are searched in
    time order; after each find the answers are laid over and the search starts again, until nothing new is found.
    Finds across a camera cut are in the log (`across_cut`), and among the finds only with find_again_across_cut."""
    if not tc.find_again:
        raise ValueError("find_again called while target.find_again is false")
    ix = _Index(tracks_doc, crops)
    held = held or {}
    base = [dict(fr) for fr in frames]
    finds: List[dict] = []
    log: List[dict] = []
    reported: set = set()
    T = TargetState.TARGET.value
    while True:
        cur, _ = apply_finds(base, finds)
        new = None
        for n in _losses(cur):
            s = cur[n]["frame"]
            nxt = next((m for m in range(n + 1, len(cur)) if cur[m]["state"] == T), len(cur))
            brk = next((m for m in range(n + 1, nxt) if ix.cam[cur[m]["frame"]] in _BREAKS), None)
            windows = [(n + 1, (brk if brk is not None else nxt) - 1, False)]
            if brk is not None:
                windows.append((brk, nxt - 1, True))
            for a, b, across in windows:
                if b < a:
                    continue
                entry = _decide(ix, cur, n, cur[a]["frame"], cur[b]["frame"], across, tc, margin, labels, held)
                key = (s, across, entry["outcome"], entry.get("find", {}).get("track_id"))
                if key not in reported:
                    reported.add(key)
                    log.append({k: v for k, v in entry.items() if k != "find"} |
                               ({"track_id": entry["find"]["track_id"], "from_frame": entry["find"]["from_frame"],
                                 "to_frame": entry["find"]["to_frame"], "evidence": entry["find"]["evidence"]}
                                if "find" in entry else {}))
                if "find" in entry and (not across or tc.find_again_across_cut) and new is None:
                    new = entry["find"]
            if new is not None:
                break
        if new is None:
            break
        finds.append(new)
    return finds, log
