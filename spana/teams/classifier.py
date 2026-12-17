"""Team classification: TEAM_A / TEAM_B / GK_A / GK_B / REFEREE_OTHER / UNKNOWN per track segment, per match.

Design: records/design/TEAM_CLASSIFICATION_V1_DESIGN.md (Nathan's go-ahead 2026-11-22). No kit colour or team is
known in advance:

1. Evidence: a track-frame gives evidence only when the track is confirmed, the row is OBSERVED and identity CERTAIN,
   the camera is OK / FIRST, the box is not flagged multi-body, is at least `appearance.min_crop_height_px` tall and
   overlaps no other detection above `appearance.clean_max_iou`. Sampled every `team.sample_every_s` per track.
2. Segments: a track is split wherever it is not (confirmed and CERTAIN): a rival swap inside an uncertainty episode
   changes the team and the tracker cannot tell it from a teammate swap. Each segment is labelled on its own; a
   segment never inherits another's label.
3. Match model: a weighted, trimmed 2-means of the segments' median torso histograms (Hellinger distance, computed as
   the Euclidean distance of square-root histograms / sqrt 2). Deterministic: density seeds (outliers cannot seed a team), ties by
   (clip, frame, track). It abstains when the centres are too close, when the clusters overlap (separation not
   above `team.min_separation_radius_ratio` x the larger cluster radius), or when a cluster is too small.
4. Team label: every evidence frame votes; a segment is TEAM_X only with enough votes and vote share for its nearest
   cluster X, and only when it is not a colour outlier.
5. Roles (`team.roles_enabled`, ON since the decision of 2026-12-10, spana.teams 1.2.0). Only a colour outlier (far
   from both centres) can get a role; the detector hint alone never decides (it confuses kits with roles on DEV).
   - REFEREE_OTHER: a detector referee-hint majority.
   - GK_A / GK_B: a detector goalkeeper-hint majority AND position (`goalkeeper_side`): on the segment's evidence
     frames, among the players in the picture that have a team answer, he is end-most and one team's players are
     on average nearer to him (a keeper's defenders are goal-side of the attackers). Nothing is remembered about
     ends: each segment is judged from its own frames, so a change of ends at half time needs no rule. Assumes the
     usual side-on camera, where the length of the pitch runs across the picture.
   With roles off a colour outlier is UNKNOWN (COLOUR_OUTLIER), never the nearest team.
6. IDENTITY_UNCERTAIN stretches (`team.uncertain_segments`, decision 2026-12-10, spana.teams 1.3.0). The tracker
   doubts which player the track holds, not which shirt: a teammate swap keeps the team and an opponent swap shows
   in the kit. A confirmed uncertain stretch is cut at every change of its uncertainty (episode count, rival set)
   and gives evidence under the same clean-frame rules, sampled apart from the CERTAIN rows. Guards:
   - its evidence never enters the match model (point 3 is fitted on CERTAIN segments only);
   - it is cut again at every evidence frame that votes for the other team than the run before it, and each such
     run covers only the frames from its first to its last voting evidence frame: no answer is carried into the
     crowd before, between or after, where the kit was not seen clean;
   - a run gets TEAM_A / TEAM_B or UNKNOWN by rule 4, never a role (a colour outlier is UNKNOWN, COLOUR_OUTLIER).
   Frames of an uncertain stretch outside its runs are in no segment (label_at: OUTSIDE_SEGMENT).
7. Partial evidence in crowds (`team.partial_evidence`, decision 2026-12-10, spana.teams 1.4.0). A row whose box
   overlaps another detection above `appearance.clean_max_iou` gives PARTIAL evidence from the pixels of its torso
   band that no other detection box of the frame covers, when that part is at least
   `team.partial_min_visible_share` of the band and `team.partial_min_visible_px` pixels. Guards:
   - sampled apart and never in the match model (point 3 reads clean evidence only);
   - consulted only where clean evidence alone gives no eligible segment: a CERTAIN segment with too few clean
     frames, or an uncertain stretch none of whose clean runs is eligible. Answers from clean evidence are never
     recomputed;
   - a segment that used it is TEAM_A / TEAM_B by rule 4 on clean + partial evidence, or UNKNOWN; never a role.

Fail closed: anything else is UNKNOWN with a reason.
8. Keeper side by kit (`team.keeper_by_kit`, spana.teams 1.5.0): see `_keepers_by_kit`.
9. Short segments with unanimous kit votes (`team.short_segments`, decision 2026-12-14, spana.teams 1.7.0;
   records/team_unknown_coverage_v2_2026-12-14). A segment that rule 4 leaves UNKNOWN TOO_FEW_CLEAN_FRAMES is TEAM_X
   when it has at least `team.min_votes` evidence frames, EVERY one votes X (no abstain, none for the other team),
   its median is within `team.outlier_distance` of X and farther from the other centre by `team.short_min_margin`
   (`_short_answer`). Guards: eligibility is unchanged (the model fit, the partial-evidence and uncertain-run rules
   see the same segments); never a role; the answer covers the segment's own frames only; it carries the segment
   key `short_evidence` and is not positional context for the goalkeeper vote (nor for the keeper-side vote,
   spana.teams.keeper_side), so every keeper answer stays as it was.
10. Unconfirmed-start fill (`team.start_fill`, decision 2026-12-14, spana.teams 1.9.0;
   records/team_unconfirmed_start_fill_2026-12-14). The rows of a track before its FIRST segment (its unconfirmed
   start) take that segment's label when the segment is CERTAIN and TEAM_A / TEAM_B by rule 4 (not a short-evidence
   answer) and every one of those rows, from the track's first row with no missing frame, is identity CERTAIN with
   no uncertainty episode, no rival and a camera status that allows kit evidence (`segments_of_clip` records this as
   the segment's `head`). Never across an uncertain row, never across tracks, never forward. The filled rows are a
   segment of their own with no evidence and key `start_fill`: never in the model fit, never a role, not positional
   context for the goalkeeper vote or the keeper-side vote; keeper-sides drops the fill of a track a slot holds.
11. Team answers in crowds (`team.crowd_answers`, decision 2026-12-14, spana.teams 1.11.0;
   records/team_crowd_answers_2026-12-14). In an uncertain STRETCH (`crowd_stretches`: a maximal run of a track's
   confirmed rows that are not CERTAIN) the tracker doubts which player the box is, not which team. The CANDIDATES
   are the track itself when it was CERTAIN before the stretch (its team there), and the possible predecessors and
   rivals named on the stretch's rows, leaving out tracks with no segment. Every candidate must have one decided
   team (no role); no segment of the stretch may be a colour outlier. AGREEMENT: the first row's candidates all have
   team X and no kit frame of the stretch votes the other team: X from the first row until a new candidate is named.
   CHOICE: the candidates over the stretch are on both teams and the stretch's kit votes (clean and partial) all
   choose X, at least `min_votes`, their median within `outlier_distance` of X: X over the stretch. This is not a
   carry of the track's own past: the answer is the team of every player the box can be, or the box's own shirt
   choosing between them. It fills rows in no segment (new UNCERTAIN segments cut at every episode / rival change)
   and relabels UNKNOWN TOO_FEW_CLEAN_FRAMES segments wholly inside; segment key `crowd` {rule, candidates}. Never a
   role, never in the fit, not positional context; keeper-sides withdraws it on or next to a keeper slot's track.
12. Each team's look from its own decided players (`team.kit_looks`, decision 2026-12-15, spana.teams 1.13.0;
   records/team_kit_looks_2026-12-15). A CERTAIN segment with a rule-4 team is one player, so every evidence frame of
   it (clean and partial: blurred, sunlit, shaded, half covered) shows that team's kit. Per match, each team's looks are
   `kit_looks_k` k-means centres of those frames' chroma-only readings (saturation summed out), a look kept with frames
   of at least `kit_looks_min_tracks` tracks; role answers and role-hinted segments are not-a-player looks. Applied
   LAST, after every other rule: a segment that is UNKNOWN COLOUR_OUTLIER(_NO_ROLE) gets TEAM_X when its median
   reading is within `outlier_distance` of an X look and clear by `short_min_margin` of every other-team and
   not-a-player look, and its frames vote X (>= min_votes, share >= min_vote_share, none for the other team; an
   uncertain run also none against today's centres). Segment key `kit_looks`; model key `kit_looks` (the looks
   summary beside the clusters, which do not change). Never a role, never context for any rule or the keeper votes;
   keeper-sides withdraws it on a track a keeper slot holds.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from ..appearance import torso_descriptor, torso_descriptor_visible
from ..config import AppearanceConfig, TeamConfig, frames_for
from ..geometry import iou_matrix
from ..records import CameraStatus, IdentityState, PositionSource, TeamLabel, TeamReason

_EVIDENCE_CAMERA = (CameraStatus.OK.value, CameraStatus.FIRST.value)
_SQRT2 = math.sqrt(2.0)


@dataclass(eq=False)   # identity semantics: segments hold arrays
class Segment:
    clip: str
    track_id: str
    frame: int
    frame_end: int
    evidence: List[Tuple[int, float, np.ndarray]] = field(default_factory=list)  # (frame, t, sqrt-histogram)
    role_rows: Dict[str, int] = field(default_factory=dict)   # detector class name -> observed rows
    observed_rows: int = 0
    boxes: Dict[int, Tuple[float, float]] = field(default_factory=dict)   # frame -> (centre x, height), observed rows
    certain: bool = True      # False: a stretch (or run) of IDENTITY_UNCERTAIN rows (team.uncertain_segments)
    partial: List[Tuple[int, float, np.ndarray]] = field(default_factory=list)   # partial evidence, kept apart
    partial_frames: frozenset = frozenset()   # frames of `evidence` that are partial (set by with_partial only)
    head: Optional[Tuple[int, int]] = None    # (first, last) frame of the track's rows before this segment, set only
    #   on a track's first segment when every one of them is clean (point 10); None otherwise

    def with_partial(self) -> "Segment":
        """A copy whose evidence is the clean and the partial evidence together, in frame order."""
        ev = sorted(self.evidence + self.partial, key=lambda e: e[0])
        return Segment(self.clip, self.track_id, self.frame, self.frame_end, evidence=ev, role_rows=self.role_rows,
                       observed_rows=self.observed_rows, boxes=self.boxes, certain=self.certain,
                       partial_frames=frozenset(e[0] for e in self.partial), head=self.head)

    @property
    def key(self) -> Tuple[str, int, str]:
        return (self.clip, self.frame, self.track_id)

    def eligible(self, cfg: TeamConfig) -> bool:
        if len(self.evidence) < cfg.min_segment_frames:
            return False
        return self.evidence[-1][1] - self.evidence[0][1] >= cfg.min_segment_s

    def descriptor(self) -> np.ndarray:
        """Per-bin median of the evidence histograms, renormalised, as a unit square-root histogram."""
        hist = np.median(np.stack([u * u for _, _, u in self.evidence]), axis=0)
        total = float(hist.sum())
        return np.sqrt(hist / total) if total > 0 else np.sqrt(np.full_like(hist, 1.0 / hist.size))


def hellinger(u: np.ndarray, v: np.ndarray) -> float:
    """Hellinger distance of two square-root histograms (unit L2 vectors), in [0, 1]."""
    return float(min(1.0, np.linalg.norm(u - v) / _SQRT2))


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def segments_of_clip(clip: str, tracks: dict, detections: dict, frames: Iterable[Tuple[int, np.ndarray]],
                     acfg: AppearanceConfig, tcfg: TeamConfig) -> List[Segment]:
    """Segments of one clip with their evidence. `frames` yields (frame index, BGR image) for at least every tracks
    frame (others are skipped)."""
    fps = float(tracks["video"]["fps"])
    step = frames_for(tcfg.sample_every_s, fps)
    names = list(detections["class_names"])
    det = {f["frame"]: f["detections"] for f in detections["frames"]}
    open_: Dict[str, Segment] = {}
    done: List[Segment] = []
    last_sample: Dict[tuple, int] = {}     # CERTAIN and uncertain rows, and clean and partial crops, sampled apart
    state: Dict[str, tuple] = {}
    tframes = {fr["frame"]: fr for fr in tracks["frames"]}
    for fi, img in frames:
        fr = tframes.get(fi)
        if fr is None:
            continue
        rows = det.get(fi, [])
        boxes = np.asarray([r[:4] for r in rows], dtype=float).reshape(-1, 4)
        ious = iou_matrix(boxes, boxes) if len(rows) else np.zeros((0, 0))
        if len(rows):
            np.fill_diagonal(ious, 0.0)
        live = set()
        for r in fr["tracks"]:
            tid = r["track_id"]
            certain = r["identity"] == IdentityState.CERTAIN.value
            ok = r["confirmed"] and (certain or tcfg.uncertain_segments)
            key = (True,) if certain else (False, r["uncertain_episodes"], tuple(r["identity_rivals"]))
            if tid in open_ and (not ok or state.get(tid) != key):
                done.append(open_.pop(tid))
            if not ok:
                continue
            state[tid] = key
            live.add(tid)
            seg = open_.get(tid)
            if seg is None:
                seg = open_[tid] = Segment(clip, tid, fi, fi, certain=certain)
            seg.frame_end = fi
            if r["source"] != PositionSource.OBSERVED.value or r["detection_index"] is None:
                continue
            k = r["detection_index"]
            seg.observed_rows += 1
            cname = names[rows[k][5]]
            seg.role_rows[cname] = seg.role_rows.get(cname, 0) + 1
            seg.boxes[fi] = ((float(r["box"][0]) + float(r["box"][2])) / 2.0, float(r["box"][3]) - float(r["box"][1]))
            if fr["camera"]["status"] not in _EVIDENCE_CAMERA or bool(rows[k][6]):
                continue
            if len(rows) > 1 and ious[k].max() > acfg.clean_max_iou:
                if tcfg.partial_evidence and not (
                        (tid, certain, "partial") in last_sample and fi - last_sample[(tid, certain, "partial")] < step):
                    v = torso_descriptor_visible(img, rows[k][:4], [x[:4] for j, x in enumerate(rows) if j != k], acfg,
                                                 tcfg.partial_min_visible_share, tcfg.partial_min_visible_px)
                    if v is not None:
                        last_sample[(tid, certain, "partial")] = fi
                        seg.partial.append((fi, float(fr["t"]), np.sqrt(v[0])))
                continue
            if (tid, certain) in last_sample and fi - last_sample[(tid, certain)] < step:
                continue
            h = torso_descriptor(img, rows[k][:4], acfg)
            if h is None:
                continue
            last_sample[(tid, certain)] = fi
            seg.evidence.append((fi, float(fr["t"]), np.sqrt(h)))
        for tid in [t for t in open_ if t not in live]:   # track ended or left the document
            done.append(open_.pop(tid))
    done.extend(open_.values())
    attach_heads(done, tracks, tcfg)
    return sorted(done, key=lambda s: s.key)


def track_heads(tracks: dict, tcfg: TeamConfig) -> Dict[str, Tuple[int, int, int]]:
    """Point 10, from the tracks rows only: track -> (first, last, first segment frame) when the track's rows before
    the row that opens its first segment (confirmed, and CERTAIN unless uncertain segments are on) are all
    unconfirmed, identity CERTAIN, with no uncertainty episode, no rival, a camera status that allows kit evidence and
    no missing frame, and that opening row is CERTAIN."""
    heads: Dict[str, list] = {}
    out: Dict[str, Tuple[int, int, int]] = {}
    started: set = set()
    for fr in tracks["frames"]:
        fi = fr["frame"]
        for r in fr["tracks"]:
            tid = r["track_id"]
            if tid in started:
                continue
            certain = r["identity"] == IdentityState.CERTAIN.value
            h = heads.get(tid)
            if r["confirmed"] and (certain or tcfg.uncertain_segments):
                started.add(tid)
                if h is not None and h[2] and h[1] + 1 == fi and certain:
                    out[tid] = (h[0], h[1], fi)
                continue
            clean = (not r["confirmed"] and certain and r["uncertain_episodes"] == 0 and not r["identity_rivals"]
                     and fr["camera"]["status"] in _EVIDENCE_CAMERA)
            if h is None:
                heads[tid] = [fi, fi, clean]
            else:
                h[2] = h[2] and clean and fi == h[1] + 1          # no missing frame
                h[1] = fi
    return out


def attach_heads(segments: Iterable[Segment], tracks: dict, tcfg: TeamConfig) -> None:
    """Set `head` on the first segment of every track of one clip whose start is clean (track_heads)."""
    hs = track_heads(tracks, tcfg)
    for s in segments:
        h = hs.get(s.track_id)
        s.head = (h[0], h[1]) if h is not None and s.certain and s.frame == h[2] else None


def _fit(us: List[np.ndarray], ws: List[float], radius: float, max_iter: int
         ) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Weighted 2-means on unit vectors (Hellinger geometry), deterministic.

    Seeds by density, not by the farthest pair (which picks two colour outliers, e.g. a referee and a keeper): the
    first seed is the segment with the most evidence within `radius`, the second the densest segment farther than
    `radius` from the first (the farthest one when none is). Ties by input order (sorted segment keys)."""
    n = len(us)
    dist = [[hellinger(us[i], us[j]) for j in range(n)] for i in range(n)]
    dens = [sum(ws[j] for j in range(n) if dist[i][j] <= radius) for i in range(n)]
    first = max(range(n), key=lambda i: (dens[i], -i))
    far = [i for i in range(n) if dist[first][i] > radius]
    second = max(far, key=lambda i: (dens[i], -i)) if far else max(range(n), key=lambda i: (dist[first][i], -i))
    ca, cb = us[first].copy(), us[second].copy()
    assign: List[int] = []
    for _ in range(max_iter):
        new = [0 if hellinger(u, ca) <= hellinger(u, cb) else 1 for u in us]
        if new == assign:
            break
        assign = new
        for c in (0, 1):
            idx = [i for i in range(n) if assign[i] == c]
            if idx:
                m = _unit(sum(ws[i] * us[i] for i in idx))
                if c == 0:
                    ca = m
                else:
                    cb = m
    return ca, cb, assign


def model_verdict(separation: float, radii: Sequence[float], sizes: Sequence[int], tcfg: TeamConfig
                  ) -> Optional[str]:
    """None when the two-team model may answer, else why the whole match abstains."""
    if separation < tcfg.min_cluster_separation:
        return "CLUSTERS_NOT_SEPARATED"
    if separation <= tcfg.min_separation_radius_ratio * max(radii):
        return "CLUSTERS_OVERLAP"          # a member is as far from its own centre as the two centres are apart
    if min(sizes) < tcfg.min_cluster_segments:
        return "CLUSTER_TOO_SMALL"
    return None


def _fit_model(segs: Sequence[Segment], tcfg: TeamConfig, r):
    """(model block, (TEAM_A, TEAM_B) centres or None, descriptors by id) of one match's sorted segments: the
    match model is fitted on CERTAIN eligible segments only (classify's fit, unchanged)."""
    elig = [s for s in segs if s.certain and s.eligible(tcfg)]     # the match model is fitted on CERTAIN segments only
    desc = {id(s): s.descriptor() for s in elig}
    model = {"status": "ABSTAIN", "reason": None, "clusters": [], "separation": None, "trimmed_segments": 0,
             "outlier_segments": 0, "kit_looks": None}
    centres: Optional[Tuple[np.ndarray, np.ndarray]] = None
    if len(elig) < 2 * tcfg.min_cluster_segments:
        model["reason"] = "TOO_FEW_SEGMENTS"
    else:
        kept = list(elig)
        for _ in range(tcfg.trim_rounds):
            ca, cb, _a = _fit([desc[id(s)] for s in kept], [len(s.evidence) for s in kept],
                              tcfg.outlier_distance, tcfg.max_kmeans_iter)
            nxt = [s for s in kept if min(hellinger(desc[id(s)], ca), hellinger(desc[id(s)], cb))
                   <= tcfg.outlier_distance]
            if len(nxt) == len(kept) or len(nxt) < 2:
                break
            kept = nxt
        model["trimmed_segments"] = len(elig) - len(kept)
        ca, cb, assign = _fit([desc[id(s)] for s in kept], [len(s.evidence) for s in kept],
                              tcfg.outlier_distance, tcfg.max_kmeans_iter)
        members = {0: [s for s, a in zip(kept, assign) if a == 0 and
                       hellinger(desc[id(s)], ca) <= tcfg.outlier_distance],
                   1: [s for s, a in zip(kept, assign) if a == 1 and
                       hellinger(desc[id(s)], cb) <= tcfg.outlier_distance]}
        first = min((s for c in (0, 1) for s in members[c]), key=lambda s: s.key, default=None)
        if first is not None and first in members[1]:      # TEAM_A holds the earliest-starting segment
            ca, cb, members = cb, ca, {0: members[1], 1: members[0]}
        sep = hellinger(ca, cb)
        radii = [max((hellinger(desc[id(s)], cen) for s in members[c]), default=0.0)
                 for c, cen in ((0, ca), (1, cb))]
        model["separation"] = r(sep)
        model["clusters"] = [{"label": lab, "segments": len(members[c]),
                              "evidence_frames": sum(len(s.evidence) for s in members[c]), "radius": r(radii[c])}
                             for c, lab in ((0, TeamLabel.TEAM_A.value), (1, TeamLabel.TEAM_B.value))]
        model["reason"] = model_verdict(sep, radii, (len(members[0]), len(members[1])), tcfg)
        if model["reason"] is None:
            model["status"] = "FITTED"
            centres = (ca, cb)
    return model, centres, desc


def match_centres(segments: Sequence[Segment], tcfg: TeamConfig, decimals: int):
    """Today's fitted (TEAM_A, TEAM_B) centres of one match, as classify fits them, or None when the model
    abstains (used by the near-ball answers, spana.teams 1.15.0)."""
    r = lambda v: None if v is None else round(float(v), decimals)   # noqa: E731
    return _fit_model(sorted(segments, key=lambda s: s.key), tcfg, r)[1]


def classify(segments: Sequence[Segment], tcfg: TeamConfig, decimals: int,
             stretches: Optional[Sequence["Stretch"]] = None, hue_bins: Optional[int] = None) -> Tuple[dict, List[dict]]:
    """(model, tracks) parts of a spana.teams document for all segments of one match. `stretches`
    (`crowd_stretches` of every clip) are needed when `team.crowd_answers` is on; `hue_bins` (appearance.hue_bins)
    when `team.kit_looks` is on."""
    if tcfg.crowd_answers and stretches is None:
        raise ValueError("team.crowd_answers needs the clips' uncertain stretches (crowd_stretches)")
    if tcfg.kit_looks and hue_bins is None:
        raise ValueError("team.kit_looks needs appearance.hue_bins")
    raw = list(segments)
    r = lambda v: None if v is None else round(float(v), decimals)   # noqa: E731
    segs = sorted(segments, key=lambda s: s.key)
    model, centres, desc = _fit_model(segs, tcfg, r)
    tracks: Dict[Tuple[str, str], List[dict]] = {}
    outliers = 0
    segs = [x for s in segs for x in _with_partial_where_needed(s, centres, tcfg)]
    rows = [_segment_row(s, s.eligible(tcfg), desc.get(id(s)), centres, tcfg, r) for s in segs]
    if tcfg.roles_enabled:
        # second pass: a goalkeeper's side needs the team answers of the first pass (other segments' labels);
        # short-evidence answers (point 9) are not positional context
        teams_at: Dict[Tuple[str, int], List[Tuple[float, str]]] = {}
        for s, row in zip(segs, rows):
            if row["label"] in (TeamLabel.TEAM_A.value, TeamLabel.TEAM_B.value) and not row["short_evidence"]:
                for f, (x, _h) in s.boxes.items():
                    teams_at.setdefault((s.clip, f), []).append((x, row["label"]))
        gk: List[Tuple[Segment, dict]] = []
        for s, row in zip(segs, rows):
            if row.pop("_gk_candidate"):
                votes = goalkeeper_side(s, teams_at, tcfg)
                row["role_position"] = votes
                side = _gk_verdict(votes, tcfg)
                if side is None:
                    row["reasons"] = [TeamReason.ROLE_POSITION_UNSURE.value]
                else:
                    row["label"] = side
                gk.append((s, row))
        if tcfg.keeper_by_kit:
            _keepers_by_kit(gk, tcfg, r)
    for s, row in zip(segs, rows):
        row.pop("_gk_candidate", None)
        # the model block describes the CERTAIN segments judged on clean evidence
        outliers += row.pop("_outlier") and s.certain and not s.partial_frames
        tracks.setdefault((s.clip, s.track_id), []).append(row)
    model["outlier_segments"] = outliers
    if tcfg.start_fill:
        _fill_starts(segs, rows, tracks)
    if tcfg.crowd_answers and tcfg.uncertain_segments and centres is not None:
        # needs the uncertain stretches' kit evidence (team.uncertain_segments): without it the guard against a vote
        # for the other team would be blind
        _crowd_answers(stretches, raw, tracks, centres, tcfg)
    if tcfg.kit_looks and centres is not None:
        # last: after every other rule, so a kit-looks answer is context for none of them (point 12)
        model["kit_looks"] = _kit_looks(segs, rows, centres, tcfg, r, hue_bins)
    out = []
    for (clip, tid), rows in sorted(tracks.items()):
        decided = {x["label"] for x in rows if x["label"] != TeamLabel.UNKNOWN.value}
        out.append({"clip": clip, "track_id": tid, "segments": rows,
                    "flags": ["TEAM_CHANGE"] if len(decided) > 1 else []})
    return model, out


def _fill_starts(segs: Sequence[Segment], rows: Sequence[dict], tracks: Dict[Tuple[str, str], List[dict]]) -> None:
    """Point 10: a segment of its own in front of a track's first segment, over the track's clean unconfirmed start,
    with the first segment's rule-4 team."""
    first: Dict[Tuple[str, str], Tuple[Segment, dict]] = {}
    for s, row in zip(segs, rows):
        k = (s.clip, s.track_id)
        if k not in first or s.frame < first[k][0].frame:
            first[k] = (s, row)
    for k, (s, row) in first.items():
        if s.head is None or not s.certain or row["short_evidence"] or \
                row["label"] not in (TeamLabel.TEAM_A.value, TeamLabel.TEAM_B.value):
            continue
        fill = {"frame": s.head[0], "frame_end": s.head[1], "label": row["label"], "reasons": [], "evidence_frames": 0,
                "votes": {"TEAM_A": 0, "TEAM_B": 0, "abstain": 0}, "dist": {"TEAM_A": None, "TEAM_B": None},
                "role_hint_share": {}, "role_position": None, "role_kit": None, "identity": "CERTAIN",
                "partial_evidence_frames": 0, "short_evidence": False, "start_fill": True, "crowd": None,
                "kit_looks": None}
        tracks[k].insert(0, fill)


@dataclass(eq=False)
class Stretch:
    """A maximal run of one track's confirmed rows that are not identity CERTAIN (point 11)."""
    clip: str
    track_id: str
    rows: List[Tuple[int, tuple, Tuple[str, ...]]]   # (frame, (identity, episodes, rivals), possible_predecessors)
    has_past: bool                                    # the track had confirmed CERTAIN rows before the stretch


def crowd_stretches(clip: str, tracks: dict) -> List[Stretch]:
    """Point 11, from the tracks rows only."""
    out: List[Stretch] = []
    cur: Dict[str, Stretch] = {}
    past: Dict[str, bool] = {}
    last: Dict[str, int] = {}
    for fr in tracks["frames"]:
        fi = fr["frame"]
        for r in fr["tracks"]:
            tid = r["track_id"]
            unc = r["confirmed"] and r["identity"] != IdentityState.CERTAIN.value
            st = cur.get(tid)
            if st is not None and (not unc or last.get(tid) != fi - 1):
                out.append(cur.pop(tid))
                st = None
            if unc:
                if st is None:
                    st = cur[tid] = Stretch(clip, tid, [], past.get(tid, False))
                st.rows.append((fi, (r["identity"], r["uncertain_episodes"], tuple(r["identity_rivals"])),
                                tuple(r["possible_predecessors"] or ())))
            elif r["confirmed"]:
                past[tid] = True
            last[tid] = fi
    out.extend(cur.values())
    return sorted(out, key=lambda s: (s.clip, s.track_id, s.rows[0][0]))


_TEAM_LABELS = (TeamLabel.TEAM_A.value, TeamLabel.TEAM_B.value)
_ROLE_LABELS = (TeamLabel.GK_A.value, TeamLabel.GK_B.value, TeamLabel.REFEREE_OTHER.value)
_OUTLIER_REASONS = (TeamReason.COLOUR_OUTLIER.value, TeamReason.COLOUR_OUTLIER_NO_ROLE.value,
                    TeamReason.ROLE_HINT_CONFLICT.value, TeamReason.ROLE_POSITION_UNSURE.value)


def team_of_rows(rows: Sequence[dict], before: Optional[int] = None) -> Optional[str]:
    """The one TEAM label of a track's segments (ending before `before`), crowd answers left out; None when it has
    none, two, or a role."""
    labs = set()
    for sg in rows:
        if sg.get("crowd") or (before is not None and sg["frame_end"] >= before):
            continue
        if sg["label"] in _ROLE_LABELS or sg.get("role_slot"):
            return None
        if sg["label"] in _TEAM_LABELS:
            labs.add(sg["label"])
    return labs.pop() if len(labs) == 1 else None


def _crowd_answers(stretches: Sequence[Stretch], raw: Sequence[Segment], tracks: Dict[Tuple[str, str], List[dict]],
                   centres, tcfg: TeamConfig) -> None:
    """Point 11 on the labelled document rows (in place)."""
    team = {k: team_of_rows(v) for k, v in tracks.items()}
    ev: Dict[Tuple[str, str], List[Tuple[int, np.ndarray]]] = {}
    for s in raw:
        if not s.certain:
            ev.setdefault((s.clip, s.track_id), []).extend((f, u) for f, _t, u in s.evidence + s.partial)
    for st in stretches:
        key = (st.clip, st.track_id)
        segs = tracks.get(key, [])
        a, b = st.rows[0][0], st.rows[-1][0]
        # no segment of the stretch may be a colour outlier: by its reason, or by rule 4's definition (median farther
        # than outlier_distance from both centres) on a segment too short for rule 4
        if any(sg["frame"] <= b and a <= sg["frame_end"] and (
                any(x in _OUTLIER_REASONS for x in sg["reasons"])
                or (None not in sg["dist"].values() and min(sg["dist"].values()) > tcfg.outlier_distance))
               for sg in segs):
            continue
        own = team_of_rows(segs, before=a) if st.has_past else None
        us = [(f, u) for f, u in ev.get(key, ()) if a <= f <= b]
        votes = [_vote(u, centres, tcfg) for _f, u in us]

        def cands(upto: int) -> List[str]:
            names = set()
            for f, ek, preds in st.rows:
                if f > upto:
                    break
                names |= set(ek[2]) | set(preds)
            return sorted(n for n in names - {st.track_id} if tracks.get((st.clip, n)))

        def teams_of(names: List[str]) -> Optional[List[str]]:
            ts = [team.get((st.clip, n)) for n in names] + ([own] if st.has_past else [])
            return None if not ts or any(t is None for t in ts) else ts

        first = cands(a)
        ts = teams_of(first)
        rule, x, end = None, None, b
        if ts is not None and len(set(ts)) == 1:
            x = ts[0]
            if not any(v == ("TEAM_B" if x == "TEAM_A" else "TEAM_A") for v in votes):
                rule = "AGREEMENT"
                seen = set(first)
                for f, ek, preds in st.rows:        # until the first row that names a new candidate
                    if any(m not in seen and m != st.track_id and tracks.get((st.clip, m))
                           for m in set(ek[2]) | set(preds)):
                        end = f - 1
                        break
                names = first
        if rule is None:
            names = cands(b)
            ts = teams_of(names)
            if ts is not None and set(ts) == set(_TEAM_LABELS):
                n = {t: sum(1 for v in votes if v == t) for t in _TEAM_LABELS}
                for t in _TEAM_LABELS:
                    o = "TEAM_B" if t == "TEAM_A" else "TEAM_A"
                    if n[t] >= tcfg.min_votes and n[o] == 0:
                        d = Segment(st.clip, st.track_id, a, b, evidence=[(f, 0.0, u) for f, u in us]).descriptor()
                        if hellinger(d, centres[0 if t == "TEAM_A" else 1]) <= tcfg.outlier_distance:
                            rule, x, end = "CHOICE", t, b
        if rule is None or end < a:
            continue
        tag = {"rule": rule, "candidates": names + ([st.track_id] if st.has_past else [])}
        covered = set()
        for sg in segs:
            if sg["frame"] <= end and a <= sg["frame_end"]:
                covered.update(range(sg["frame"], sg["frame_end"] + 1))
                if a <= sg["frame"] and sg["frame_end"] <= end and sg["label"] == TeamLabel.UNKNOWN.value and \
                        sg["reasons"] == [TeamReason.TOO_FEW_CLEAN_FRAMES.value] and sg["identity"] == "UNCERTAIN":
                    sg["label"], sg["reasons"], sg["crowd"] = x, [], dict(tag)
        new: List[dict] = []
        for f, ek, _p in st.rows:
            if f > end or f in covered:
                continue
            if new and new[-1]["frame_end"] == f - 1 and new[-1]["_key"] == ek:
                new[-1]["frame_end"] = f
                continue
            new.append({"frame": f, "frame_end": f, "label": x, "reasons": [], "evidence_frames": 0,
                        "votes": {"TEAM_A": 0, "TEAM_B": 0, "abstain": 0}, "dist": {"TEAM_A": None, "TEAM_B": None},
                        "role_hint_share": {}, "role_position": None, "role_kit": None, "identity": "UNCERTAIN",
                        "partial_evidence_frames": 0, "short_evidence": False, "start_fill": False,
                        "crowd": dict(tag), "kit_looks": None, "_key": ek})
        for sg in new:
            del sg["_key"]
        if new:
            tracks[key] = sorted(segs + new, key=lambda sg: sg["frame"])


_KIT_LOOKS_REASONS = (TeamReason.COLOUR_OUTLIER.value, TeamReason.COLOUR_OUTLIER_NO_ROLE.value)
_ROLE_LABELS = (TeamLabel.REFEREE_OTHER.value, TeamLabel.GK_A.value, TeamLabel.GK_B.value)


def _chroma(u: np.ndarray, hue_bins: int) -> np.ndarray:
    """Chroma only: the unit square-root hue histogram of a hue x saturation evidence histogram (saturation summed
    out: it is what light washes out)."""
    h = (u * u).reshape(hue_bins, -1).sum(axis=1)
    t = float(h.sum())
    return np.sqrt(h / t) if t > 0 else np.sqrt(np.full_like(h, 1.0 / h.size))


def _median_reading(us: Sequence[np.ndarray]) -> np.ndarray:
    h = np.median(np.stack([u * u for u in us]), axis=0)
    t = float(h.sum())
    return np.sqrt(h / t) if t > 0 else np.sqrt(np.full_like(h, 1.0 / h.size))


def _unit_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def _all_frames(s: Segment, hue_bins: int) -> List[np.ndarray]:
    """Chroma readings of every evidence frame of the segment, clean and partial, in frame order."""
    ev = sorted([(f, f in s.partial_frames, u) for f, _t, u in s.evidence] + [(f, True, u) for f, _t, u in s.partial],
                key=lambda x: (x[0], x[1]))
    return [_chroma(u, hue_bins) for _f, _p, u in ev]


def _fit_looks(pts: List[np.ndarray], tracks: List[str], seed: np.ndarray, tcfg: TeamConfig) -> List[dict]:
    """team.kit_looks_k k-means centres (Hellinger, unit square-root vectors), seeded with the team's mean reading and
    then the farthest frames; a look is kept with >= min_segment_frames frames of >= kit_looks_min_tracks tracks."""
    X = np.stack(pts)
    cs = [seed]
    while len(cs) < tcfg.kit_looks_k:
        d = np.min(np.stack([np.linalg.norm(X - c, axis=1) for c in cs]), axis=0)
        cs.append(X[int(np.argmax(d))])
    C = np.stack(cs)
    for _ in range(tcfg.max_kmeans_iter):
        lab = np.argmin(np.stack([np.linalg.norm(X - c, axis=1) for c in C]), axis=0)
        new = np.stack([_unit_vec(X[lab == k].mean(axis=0)) if (lab == k).any() else C[k] for k in range(len(C))])
        if np.allclose(new, C):
            break
        C = new
    lab = np.argmin(np.stack([np.linalg.norm(X - c, axis=1) for c in C]), axis=0)
    out = []
    for k in range(len(C)):
        idx = np.flatnonzero(lab == k)
        ntr = len({tracks[i] for i in idx})
        if len(idx) >= tcfg.min_segment_frames and ntr >= tcfg.kit_looks_min_tracks:
            out.append({"centre": C[k], "frames": int(len(idx)), "tracks": ntr})
    return out


def _not_a_player(s: Segment, row: dict, tcfg: TeamConfig) -> bool:
    if row["label"] in _ROLE_LABELS:
        return True
    if not s.observed_rows:
        return False
    hint = s.role_rows.get(tcfg.referee_class, 0) + s.role_rows.get(tcfg.goalkeeper_class, 0)
    return hint / s.observed_rows >= tcfg.role_min_share


def _kit_looks(segs: Sequence[Segment], rows: Sequence[dict], centres, tcfg: TeamConfig, r, hue_bins: int) -> dict:
    """Point 12 (team.kit_looks): each team's looks from its own decided players; a colour outlier inside one team's
    looks and clear of the other team's and of every not-a-player look gets that team. Returns the model summary."""
    teams = (TeamLabel.TEAM_A.value, TeamLabel.TEAM_B.value)
    looks: Dict[str, List[dict]] = {}
    for t in teams:
        dec = [(s, _all_frames(s, hue_bins)) for s, row in zip(segs, rows)
               if s.certain and row["label"] == t and not row["short_evidence"] and not row["start_fill"]
               and not row["crowd"]]
        dec = [(s, fr) for s, fr in dec if fr]
        if not dec:
            looks[t] = []
            continue
        seed = _unit_vec(np.mean([_median_reading(fr) for _s, fr in dec], axis=0))
        looks[t] = _fit_looks([u for _s, fr in dec for u in fr], [s.track_id for s, fr in dec for _u in fr], seed, tcfg)
    nap = [_median_reading(fr) for s, row in zip(segs, rows) if _not_a_player(s, row, tcfg)
           for fr in [_all_frames(s, hue_bins)] if fr]

    def test(u: np.ndarray) -> Tuple[Optional[str], Tuple[float, float, Optional[float]]]:
        d = {t: min((hellinger(u, lk["centre"]) for lk in looks[t]), default=math.inf) for t in teams}
        dn = min((hellinger(u, c) for c in nap), default=math.inf)
        x = min(teams, key=lambda t: d[t])
        y = teams[1 - teams.index(x)]
        ok = d[x] <= tcfg.outlier_distance and d[y] - d[x] >= tcfg.short_min_margin and dn - d[x] >= tcfg.short_min_margin
        return (x if ok else None), (d[x], d[y], dn)

    for s, row in zip(segs, rows):
        # a role-hinted outlier is never answered: its own reading is a not-a-player look (distance 0), so the
        # not-a-player margin below refuses it; no separate check
        if row["label"] != TeamLabel.UNKNOWN.value or not row["reasons"] or row["reasons"][0] not in _KIT_LOOKS_REASONS:
            continue
        us = _all_frames(s, hue_bins)
        if len(us) < tcfg.min_votes:
            continue
        x, (dx, dy, dn) = test(_median_reading(us))
        if x is None:
            continue
        y = teams[1 - teams.index(x)]
        votes = [test(u)[0] for u in us]
        nx = votes.count(x)
        if nx < tcfg.min_votes or nx / len(us) < tcfg.min_vote_share or votes.count(y) \
                or (not s.certain and row["votes"][y]):      # an uncertain run stays one kit against today's centres too
            continue
        row["kit_looks"] = {"reason_before": row["reasons"][0], "look_distance": r(dx), "other_team_distance": r(dy),
                            "not_a_player_distance": None if math.isinf(dn) else r(dn), "votes": nx, "frames": len(us)}
        row["label"], row["reasons"] = x, []
    return {"space": "hue", "not_a_player_looks": len(nap),
            **{t: [{"frames": lk["frames"], "tracks": lk["tracks"]} for lk in looks[t]] for t in teams}}


def _with_partial_where_needed(s: Segment, centres, tcfg: TeamConfig) -> List[Segment]:
    """The segments to label for one input segment. Partial evidence is consulted only where the clean evidence
    alone gives no eligible segment (module docstring, point 7)."""
    use = tcfg.partial_evidence and bool(s.partial)
    if s.certain:
        return [s.with_partial()] if use and not s.eligible(tcfg) else [s]
    runs = uncertain_runs(s, centres, tcfg)
    if use and not any(x.eligible(tcfg) for x in runs):
        return uncertain_runs(s.with_partial(), centres, tcfg)
    return runs


def _short_answer(s: Segment, d: Optional[np.ndarray], centres, tcfg: TeamConfig) -> Optional[str]:
    """TEAM_A / TEAM_B for a segment with too few clean frames whose few frames all vote one team by a wide margin
    (module docstring, point 9), else None."""
    if centres is None or d is None or len(s.evidence) < tcfg.min_votes:
        return None
    votes = {_vote(u, centres, tcfg) for _f, _t, u in s.evidence}
    if len(votes) != 1 or "abstain" in votes:
        return None
    x = votes.pop()
    near, far = (centres[0], centres[1]) if x == TeamLabel.TEAM_A.value else (centres[1], centres[0])
    dn, do = hellinger(d, near), hellinger(d, far)
    if dn > tcfg.outlier_distance or do - dn < tcfg.short_min_margin:
        return None
    return x


def _vote(u: np.ndarray, centres, tcfg: TeamConfig) -> str:
    da, db = hellinger(u, centres[0]), hellinger(u, centres[1])
    return "TEAM_A" if da + tcfg.vote_margin < db else "TEAM_B" if db + tcfg.vote_margin < da else "abstain"


def uncertain_runs(s: Segment, centres, tcfg: TeamConfig) -> List[Segment]:
    """An IDENTITY_UNCERTAIN stretch as runs of one kit: cut at every evidence frame that votes for the other team
    than the run before it; each run spans its first to its last voting evidence frame only (abstaining frames
    inside count as evidence, those before the first or after the last vote are dropped). Without a fitted model or
    without a vote the stretch stays one UNKNOWN segment."""
    if centres is None or not s.evidence:
        return [s]
    runs: List[Tuple[str, List[Tuple[int, float, np.ndarray]]]] = []
    pending: List[Tuple[int, float, np.ndarray]] = []
    for ev in s.evidence:
        k = _vote(ev[2], centres, tcfg)
        if k == "abstain":
            pending.append(ev)
            continue
        if runs and runs[-1][0] == k:
            runs[-1][1].extend(pending + [ev])
        else:
            runs.append((k, [ev]))
        pending = []
    if not runs:
        return [s]
    out = []
    for _k, evs in runs:
        f0, f1 = evs[0][0], evs[-1][0]
        boxes = {f: b for f, b in s.boxes.items() if f0 <= f <= f1}
        out.append(Segment(s.clip, s.track_id, f0, f1, evidence=evs, observed_rows=len(boxes), boxes=boxes,
                           certain=False, partial_frames=s.partial_frames))
    return out


def _segment_row(s: Segment, eligible: bool, d: Optional[np.ndarray], centres, tcfg: TeamConfig, r) -> dict:
    share = {k: r(v / s.observed_rows) for k, v in sorted(s.role_rows.items())} if s.observed_rows else {}
    row = {"frame": s.frame, "frame_end": s.frame_end, "label": TeamLabel.UNKNOWN.value, "reasons": [],
           "evidence_frames": len(s.evidence), "votes": {"TEAM_A": 0, "TEAM_B": 0, "abstain": 0},
           "dist": {"TEAM_A": None, "TEAM_B": None}, "role_hint_share": share, "role_position": None, "role_kit": None,
           "identity": "CERTAIN" if s.certain else "UNCERTAIN",
           "partial_evidence_frames": sum(1 for f, _t, _u in s.evidence if f in s.partial_frames),
           "short_evidence": False, "start_fill": False, "crowd": None, "kit_looks": None, "_outlier": False,
           "_gk_candidate": False}
    if centres is not None and s.evidence:
        ca, cb = centres
        for _, _, u in s.evidence:
            row["votes"][_vote(u, centres, tcfg)] += 1
        if d is None:
            d = s.descriptor()
        row["dist"] = {"TEAM_A": r(hellinger(d, ca)), "TEAM_B": r(hellinger(d, cb))}
    if not eligible:
        x = _short_answer(s, d, centres, tcfg) if tcfg.short_segments else None
        if x is None:
            row["reasons"] = [TeamReason.TOO_FEW_CLEAN_FRAMES.value]
        else:
            row["label"], row["short_evidence"] = x, True
        return row
    if centres is None:
        row["reasons"] = [TeamReason.MATCH_MODEL_ABSTAIN.value]
        return row
    da, db = hellinger(d, centres[0]), hellinger(d, centres[1])
    if min(da, db) <= tcfg.outlier_distance:
        x = "TEAM_A" if da <= db else "TEAM_B"
        n = len(s.evidence)
        if row["votes"][x] >= tcfg.min_votes and row["votes"][x] / n >= tcfg.min_vote_share:
            row["label"] = x
        else:
            row["reasons"] = [TeamReason.LOW_VOTE_SHARE.value]
        return row
    row["_outlier"] = True
    if not tcfg.roles_enabled or not s.certain or s.partial_frames:   # never the nearest team; no role for an
        # uncertain run or from partial evidence
        row["reasons"] = [TeamReason.COLOUR_OUTLIER.value]
        return row
    obs = s.observed_rows
    ref, gk = s.role_rows.get(tcfg.referee_class, 0), s.role_rows.get(tcfg.goalkeeper_class, 0)
    def strong(c: int) -> bool:
        return c >= tcfg.role_min_frames and c / obs >= tcfg.role_min_share
    if strong(ref) and gk / obs < tcfg.role_conflict_share:
        row["label"] = TeamLabel.REFEREE_OTHER.value
    elif strong(gk) and ref / obs < tcfg.role_conflict_share:
        row["_gk_candidate"] = True     # decided in classify's second pass: the side needs the other segments' teams
    elif (strong(ref) or strong(gk)) or (ref / obs >= tcfg.role_conflict_share and gk / obs >= tcfg.role_conflict_share):
        row["reasons"] = [TeamReason.ROLE_HINT_CONFLICT.value]
    else:
        row["reasons"] = [TeamReason.COLOUR_OUTLIER_NO_ROLE.value]
    return row


def goalkeeper_side(s: Segment, teams_at: Dict[Tuple[str, int], List[Tuple[float, str]]], tcfg: TeamConfig) -> dict:
    """Votes for whose goalkeeper the segment's person is: {"frames", "GK_A", "GK_B", "none"}.

    One vote per evidence frame that holds at least `role_gk_min_players` observed players with a team answer, at
    least `role_gk_min_team_players` of each team (`frames` counts these judged frames). The frame votes GK_X when
    he is end-most (at least `role_gk_side_share` of those players on one side of his box centre, picture x) and
    TEAM_X's players are on average nearer to him than the other team's by `role_gk_team_margin_h` of his own box
    heights. Any other judged frame votes "none"."""
    out = {"frames": 0, "GK_A": 0, "GK_B": 0, "none": 0}
    for f, _t, _u in s.evidence:
        own = s.boxes.get(f)
        if own is None:
            continue
        x0, h = own
        others = teams_at.get((s.clip, f), [])
        a = [abs(x - x0) for x, lab in others if lab == TeamLabel.TEAM_A.value]
        b = [abs(x - x0) for x, lab in others if lab == TeamLabel.TEAM_B.value]
        if len(others) < tcfg.role_gk_min_players or min(len(a), len(b)) < tcfg.role_gk_min_team_players or h <= 0:
            continue
        out["frames"] += 1
        right = sum(1 for x, _ in others if x > x0)
        left = sum(1 for x, _ in others if x < x0)
        da, db = sum(a) / len(a), sum(b) / len(b)
        margin = tcfg.role_gk_team_margin_h * h
        if max(left, right) / len(others) < tcfg.role_gk_side_share:
            out["none"] += 1
        elif da + margin < db:
            out["GK_A"] += 1
        elif db + margin < da:
            out["GK_B"] += 1
        else:
            out["none"] += 1
    return out


def _keepers_by_kit(gk: List[Tuple[Segment, dict]], tcfg: TeamConfig, r) -> None:
    """Keeper side by kit (`team.keeper_by_kit`, decision 2026-12-10, spana.teams 1.5.0). A keeper's kit is worn by
    one person of the match, so a goalkeeper candidate whose own position votes did not decide takes the side of the
    candidates of the same kit (Hellinger distance at most `outlier_distance`) whose votes did, when
    1. every such decided candidate has the same side,
    2. its own votes for the other side stay under `role_conflict_share` of its judged frames,
    3. it is never observed in the same frame as one of them on another track (two keepers in one kit in view).
    Otherwise it stays UNKNOWN ROLE_POSITION_UNSURE. The row gets `role_kit` {"side", "segments", "distance"}."""
    sides = (TeamLabel.GK_A.value, TeamLabel.GK_B.value)
    decided = [(s, row, s.descriptor()) for s, row in gk if row["label"] in sides]
    for s, row in gk:
        if row["label"] in sides or not decided:
            continue
        d = s.descriptor()
        near = [(hellinger(d, dd), ds, drow) for ds, drow, dd in decided if hellinger(d, dd) <= tcfg.outlier_distance]
        if not near or len({drow["label"] for _x, _s, drow in near}) != 1:
            continue
        side = near[0][2]["label"]
        other = sides[1] if side == sides[0] else sides[0]
        votes = row["role_position"]
        if votes["frames"] and votes[other] / votes["frames"] >= tcfg.role_conflict_share:
            continue
        if any(ds.clip == s.clip and ds.track_id != s.track_id and set(ds.boxes) & set(s.boxes) for _x, ds, _r in near):
            continue
        row["label"], row["reasons"] = side, []
        row["role_kit"] = {"side": side, "segments": len(near), "distance": r(min(x for x, _s, _r in near))}


def _gk_verdict(votes: dict, tcfg: TeamConfig) -> Optional[str]:
    """GK_A / GK_B when one side has enough votes and share of the judged frames and the other stays low."""
    n = votes["frames"]
    if n == 0:
        return None
    for mine, other in ((TeamLabel.GK_A.value, TeamLabel.GK_B.value), (TeamLabel.GK_B.value, TeamLabel.GK_A.value)):
        if votes[mine] >= tcfg.role_min_frames and votes[mine] / n >= tcfg.role_min_share and \
                votes[other] / n < tcfg.role_conflict_share:
            return mine
    return None


def label_at(doc: dict, clip: str, track_id: str, frame: int) -> Tuple[str, Optional[str]]:
    """(label, reason) of one track-frame in a spana.teams document; OUTSIDE_SEGMENT when no segment holds it."""
    for t in doc["tracks"]:
        if t["clip"] == clip and t["track_id"] == track_id:
            for sg in t["segments"]:
                if sg["frame"] <= frame <= sg["frame_end"]:
                    return sg["label"], (sg["reasons"][0] if sg["reasons"] else None)
    return TeamLabel.UNKNOWN.value, TeamReason.OUTSIDE_SEGMENT.value


def iter_frames(video, first: int, last: int) -> Iterator[Tuple[int, np.ndarray]]:
    for i, _t, img in video.frames(first, last + 1):
        yield i, img
