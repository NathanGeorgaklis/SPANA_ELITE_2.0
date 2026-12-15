"""Part A (measurement only, nothing in spana/ or config/ changes): team answers for players in crowds.

Per clip it builds, from today's tracks, detections, decisions log, team document and raw team segments:
  - uncertain STRETCHES: maximal runs of a track's confirmed rows that are not identity CERTAIN;
  - per stretch row the CANDIDATES the box can be: the track itself when it has a CERTAIN past before the stretch
    (its decided team there), every possible_predecessor named on the stretch's rows, every rival named on the
    stretch's rows so far; each candidate's decided team = the one TEAM label of its segments in today's document
    (several labels -> MIXED, a role / keeper slot -> ROLE, none -> undecided);
  - per row the largest IoU of its box with another detection of the frame (0 = alone), and its kit-evidence kind
    (clean / partial / none, as segments_of_clip would read it);
  - per stretch the kit votes of its frames (clean and partial evidence of the raw uncertain segment, voted against
    today's centres);
  - settle splits (decisions `identity_settled_split`), track ends (decisions `end`), episode rules
    (decisions `identity_uncertain`).
Cues measured (each only fills rows that are UNKNOWN today):
  (i)   candidate agreement: every candidate decided and all the same team -> that team on the row;
        (i_novote) + no kit frame of the stretch votes the other team;
        (i_end) as Part B would build it: from the stretch's first row until the first row that names a new rival
        (not named on the first row) or the first kit frame voting the other team, then nothing for the stretch.
  (ii)  candidate choice: candidates decided on both teams, the stretch's kit votes all one team, >= K votes.
  (iii) unambiguous-body rows: runs of observed rows of a stretch with no other detection overlapping the box; a run
        takes team X when its own kit votes all go to X, >= K votes; never across an overlapped or unobserved row.
  (iv)  incomplete candidates: the labelled player of the row is none of the candidates' labelled players.
  (v)   one player, one team: a CERTAIN row without a break since the track's last decided segment takes that team
        when no kit frame of its own segment votes the other team by margin M (M = vote_margin, or 0.15).
  (vi)  settle successor: the successor's UNKNOWN rows take the old track's team when the old track and every rival
        named at the split have that one decided team, and no kit frame of the successor's segment votes the other.
Drops on a player who is alone: an observed row with a TEAM answer followed on the next row of the same track by an
UNKNOWN observed row with no overlapping detection; or a track that ends answered whose box is taken within 0.5 s
by a new track (IoU >= 0.3 with the last box) whose first observed row is UNKNOWN and alone.

    python records/team_crowd_answers_2026-12-14/crowd.py dev  OUT_DIR
    python records/team_crowd_answers_2026-12-14/crowd.py demo OUT_DIR
"""
from __future__ import annotations

import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import spana.teams.classifier as C  # noqa: E402
from spana.artifacts import read_json  # noqa: E402
from spana.config import load_config  # noqa: E402
from spana.geometry import iou_matrix  # noqa: E402

H = Path.home() / "spana-unknown-v2"
DETS = ROOT.parent / "person_view_compare"
CLIPS = {"F02": "FRESH_02_G1_3000_midfield_buildup_passing", "F05": "FRESH_05_G2_5705_midfield_1v1_duel_backpass_keeper",
         "F07": "FRESH_07_G3_1205_midfield_passing_switch", "F08": "FRESH_08_G3_2103_attack_into_box_clearance"}
MATCHES = {"DEV_G1": ["F02"], "DEV_G2": ["F05"], "DEV_G3": ["F07", "F08"]}
TEAMS = ("TEAM_A", "TEAM_B")
ROLES = ("GK_A", "GK_B", "REFEREE_OTHER")
KS = (1, 2, 3, 5)
NEAR_S = 1.0          # "within 1 s of a stretch" (task)
SUCC_S, SUCC_IOU = 0.5, 0.3    # drop onto a new track: born within 0.5 s (task) on the same box (IoU, look setting)
MARGIN_V = 0.15       # (v) "clear margin" variant


def other(t):
    return "TEAM_B" if t == "TEAM_A" else "TEAM_A"


def labelled_centres(raw, tcfg, decimals):
    cap = {}
    orig = C._segment_row

    def spy(s, eligible, d, centres, t, r):
        cap["centres"] = centres
        return orig(s, eligible, d, centres, t, r)
    C._segment_row = spy
    try:
        C.classify(raw, tcfg, decimals)
    finally:
        C._segment_row = orig
    return cap["centres"]


class Clip:
    def __init__(self, name, tdoc, ddoc, decisions, teams, raw, centres, tcfg, acfg, held=None):
        self.name, self.fps = name, float(tdoc["video"]["fps"])
        self.rows = defaultdict(dict)
        self.cam = {}
        self.order = []
        for fr in tdoc["frames"]:
            self.cam[fr["frame"]] = fr["camera"]["status"]
            self.order.append(fr["frame"])
            for r in fr["tracks"]:
                self.rows[r["track_id"]][fr["frame"]] = r
        det = {fr["frame"]: [d[:4] for d in fr["detections"]] for fr in ddoc["frames"]}
        # largest IoU of each observed row's detection box with another detection of the frame
        self.ov = {}
        for f, boxes in det.items():
            if len(boxes) < 2:
                continue
            m = iou_matrix(np.asarray(boxes, float), np.asarray(boxes, float))
            np.fill_diagonal(m, 0.0)
            self.ov[f] = m.max(axis=1)
        self.det = det
        self.segs = {t["track_id"]: t["segments"] for t in teams["tracks"] if t["clip"] == name}
        self.held = held or {}          # tid -> [(a, e)] keeper slot spans (demo)
        self.events = defaultdict(list)
        self.ends, self.splits = {}, {}
        for e in decisions:
            k = e.get("kind")
            if k == "identity_uncertain":
                self.events[e["track_id"]].append((e["frame"], e["rule"]))
            elif k == "end":
                self.ends[e["track_id"]] = (e["frame"], e["reason"])
            elif k == "identity_settled_split":
                self.splits[e["track_id"]] = (e["frame"], list(e.get("rivals") or []))
        self.tcfg, self.acfg = tcfg, acfg
        # kit votes of the raw segments: tid -> {frame: (vote, partial, certain)}
        self.votes = defaultdict(dict)
        for s in raw:
            if s.clip != name or centres is None:
                continue
            for f, _t, u in s.evidence:
                self.votes[s.track_id][f] = (C._vote(u, centres, tcfg), False, s.certain, u)
            for f, _t, u in s.partial:
                self.votes[s.track_id].setdefault(f, (C._vote(u, centres, tcfg), True, s.certain, u))
        self.centres = centres
        self.team_of = {tid: self._team(tid) for tid in self.rows}
        self.ext = {}                   # one round of propagation (set by cue_answers' second pass)
        self.stretches = {tid: self._stretches(tid) for tid in self.rows}

    # ------------------------------------------------------------------ helpers
    def _team(self, tid, before=None):
        labs = set()
        for sg in self.segs.get(tid, ()):
            if before is not None and sg["frame_end"] >= before:
                continue
            if sg["label"] in ROLES or sg.get("role_slot"):
                return "ROLE"
            if sg["label"] in TEAMS:
                labs.add(sg["label"])
        if tid in self.held:
            return "ROLE"
        return None if not labs else labs.pop() if len(labs) == 1 else "MIXED"

    def label(self, tid, f):
        for sg in self.segs.get(tid, ()):
            if sg["frame"] <= f <= sg["frame_end"]:
                return sg["label"], (sg["reasons"][0] if sg["reasons"] else None)
        return "UNKNOWN", "OUTSIDE_SEGMENT"

    def overlap(self, tid, f):
        r = self.rows[tid][f]
        if r["source"] != "OBSERVED" or r["detection_index"] is None:
            return None
        v = self.ov.get(f)
        return 0.0 if v is None else float(v[r["detection_index"]])

    def kit_kind(self, tid, f):
        r = self.rows[tid][f]
        if r["source"] != "OBSERVED" or self.cam[f] not in ("OK", "FIRST"):
            return "none"
        return "clean" if (self.overlap(tid, f) or 0.0) <= self.acfg.clean_max_iou else "partial"

    def _stretches(self, tid):
        out, cur = [], []
        for f in sorted(self.rows[tid]):
            r = self.rows[tid][f]
            if r["confirmed"] and r["identity"] != "CERTAIN":
                if cur and f != cur[-1] + 1:
                    out.append(cur)
                    cur = []
                cur.append(f)
            elif cur:
                out.append(cur)
                cur = []
        if cur:
            out.append(cur)
        return out

    def rule_at(self, tid, f):
        ev = [x for x in self.events[tid] if x[0] <= f]
        return ev[-1][1] if ev else "RIVAL_SIDE_OR_UNLOGGED"

    def cand_rows(self, tid, frames):
        """Per row of a stretch: (candidate tracks, status, team). Candidates accumulate along the stretch."""
        own = self._team(tid, before=frames[0]) if any(f < frames[0] and self.rows[tid][f]["identity"] == "CERTAIN"
                                                       and self.rows[tid][f]["confirmed"] for f in self.rows[tid]) else None
        has_past = own is not None or any(sg["frame_end"] < frames[0] for sg in self.segs.get(tid, ()))
        preds, rivals, out = set(), set(), []
        first_rivals = set(self.rows[tid][frames[0]]["identity_rivals"])
        for f in frames:
            r = self.rows[tid][f]
            preds |= set(r["possible_predecessors"] or [])
            rivals |= set(r["identity_rivals"] or [])
            cands = (preds | rivals) - {tid}
            teams = [self.team_of.get(c) for c in sorted(cands)] + ([own] if has_past else [])
            if not teams:
                st, team = "none", None
            elif "ROLE" in teams:
                st, team = "role", None
            elif any(t in (None, "MIXED") for t in teams):
                st, team = "undecided", None
            elif len(set(teams)) == 1:
                st, team = "agree", teams[0]
            else:
                st, team = "mixed", None
            out.append((f, sorted(cands), st, team, bool(rivals - first_rivals),
                        self._status([self.team_of.get(c) for c in sorted(cands) if self.segs.get(c)]
                                     + ([own] if has_past else [])),
                        self._status([self.team_of.get(c) or self.ext.get(c) for c in sorted(cands)]
                                     + ([own] if has_past else []))))
        return out, has_past, own

    @staticmethod
    def _status(teams):
        if not teams:
            return "none", None
        if "ROLE" in teams:
            return "role", None
        if any(t in (None, "MIXED") for t in teams):
            return "undecided", None
        return ("agree", teams[0]) if len(set(teams)) == 1 else ("mixed", None)


def inside(cl: Clip, us, team):
    """Rule 4's colour condition on these evidence frames: their median within outlier_distance of `team`'s centre."""
    if not us or cl.centres is None:
        return False
    seg = C.Segment("x", "x", 0, 0, evidence=[(i, 0.0, u) for i, u in enumerate(us)])
    return C.hellinger(seg.descriptor(), cl.centres[0 if team == "TEAM_A" else 1]) <= cl.tcfg.outlier_distance


def cue_answers(cl: Clip):
    """Two passes: the second sees, for each undecided track, the one team the first pass's safe cues gave its rows
    (`i_iter_novote` only)."""
    ans, diag = _cue_answers(cl)
    got = defaultdict(set)
    for (tid, f), a in ans.items():
        for c in ("i_novote", "ii_out_K5"):
            if a.get(c):
                got[tid].add(a[c])
    cl.ext = {t: v.pop() for t, v in got.items() if len(v) == 1 and cl.team_of.get(t) is None}
    ans2, _ = _cue_answers(cl)
    for k, a in ans2.items():
        if a.get("i_iter_novote"):
            ans[k]["i_iter_novote"] = a["i_iter_novote"]
        else:
            ans[k].pop("i_iter_novote", None)
    return ans, diag


def _cue_answers(cl: Clip):
    """{(tid, frame): {cue: team}} for rows UNKNOWN today, plus per-row diagnosis records."""
    ans = defaultdict(dict)
    diag = {}
    tcfg = cl.tcfg
    for tid, sts in cl.stretches.items():
        for frames in sts:
            rows, has_past, own = cl.cand_rows(tid, frames)
            v = [cl.votes[tid][f][0] for f in frames if f in cl.votes[tid] and not cl.votes[tid][f][2]]
            nv = Counter(x for x in v if x in TEAMS)
            vote_team = (TEAMS[0] if nv[TEAMS[0]] and not nv[TEAMS[1]] else
                         TEAMS[1] if nv[TEAMS[1]] and not nv[TEAMS[0]] else None)
            ended = ended_b = False
            seen_other = set()
            # unambiguous-body runs
            runs, cur = [], []
            for f in frames:
                o = cl.overlap(tid, f)
                if o is not None and o == 0.0:
                    cur.append(f)
                else:
                    if cur:
                        runs.append(cur)
                    cur = []
            if cur:
                runs.append(cur)
            run_of = {}
            for run in runs:
                rv = Counter(cl.votes[tid][f][0] for f in run if f in cl.votes[tid] and not cl.votes[tid][f][2])
                t = (TEAMS[0] if rv[TEAMS[0]] and not rv[TEAMS[1]] else
                     TEAMS[1] if rv[TEAMS[1]] and not rv[TEAMS[0]] else None)
                ok = t is not None and inside(cl, [cl.votes[tid][f][3] for f in run
                                                   if f in cl.votes[tid] and not cl.votes[tid][f][2]], t)
                for f in run:
                    run_of[f] = (t, rv[t] if t else 0, ok)
            stretch_ok = vote_team is not None and inside(
                cl, [cl.votes[tid][f][3] for f in frames if f in cl.votes[tid] and not cl.votes[tid][f][2]], vote_team)
            for f, cands, st, team, new_rival, nofrag, iterd in rows:
                x = cl.votes[tid].get(f)
                if x is not None and not x[2] and x[0] in TEAMS:
                    seen_other.add(x[0])
                lab, why = cl.label(tid, f)
                if nofrag[0] != "agree" or new_rival or (nofrag[1] and other(nofrag[1]) in seen_other):
                    ended_b = True                   # (i_B) stops for the rest of the stretch
                if not ended_b and nofrag[0] == "agree" and not nv[other(nofrag[1])] and \
                        cl.label(tid, f)[0] == "UNKNOWN":
                    ans[(tid, f)]["i_B"] = nofrag[1]
                for key, (s2, t2) in (("i_nofrag_novote", nofrag), ("i_iter_novote", iterd)):
                    if s2 == "agree" and not nv[other(t2)] and cl.label(tid, f)[0] == "UNKNOWN":
                        ans[(tid, f)][key] = t2
                diag[(tid, f)] = {"stretch_start": frames[0], "rule": cl.rule_at(tid, frames[0]), "cands": cands,
                                  "has_past": has_past, "own": own, "status": st, "team": team,
                                  "cand_teams": [cl.team_of.get(c) for c in cands], "overlap": cl.overlap(tid, f),
                                  "kit": cl.kit_kind(tid, f), "votes": dict(nv), "label": lab, "reason": why}
                if st != "agree" or new_rival or (team and other(team) in seen_other):
                    ended = True                     # (i_end) stops for the rest of the stretch
                if lab != "UNKNOWN":
                    continue
                a = ans[(tid, f)]
                if st == "agree":
                    a["i"] = team
                    if not nv[other(team)]:
                        a["i_novote"] = team
                    if not ended:
                        a["i_end"] = team
                elif st == "mixed" and vote_team:
                    for k in KS:
                        if nv[vote_team] >= k:
                            a[f"ii_K{k}"] = vote_team
                            if stretch_ok:
                                a[f"ii_out_K{k}"] = vote_team
                if f in run_of and run_of[f][0]:
                    for k in KS:
                        if run_of[f][1] >= k:
                            a[f"iii_K{k}"] = run_of[f][0]
                            if st != "role" and run_of[f][2]:
                                a[f"iii_out_K{k}"] = run_of[f][0]
    # (v) one player, one team; (vi) settle successor
    for tid, rws in cl.rows.items():
        frames = sorted(rws)
        last_team, broken = None, True
        for f in frames:
            r = rws[f]
            if not (r["confirmed"] and r["identity"] == "CERTAIN"):
                last_team, broken = None, True
                continue
            lab, why = cl.label(tid, f)
            if lab in TEAMS:
                last_team, broken = lab, False
                continue
            if lab == "UNKNOWN" and last_team and not broken:
                seg = next((sg for sg in cl.segs.get(tid, ()) if sg["frame"] <= f <= sg["frame_end"]), None)
                lo, hi = (seg["frame"], seg["frame_end"]) if seg else (f, f)
                vv = [cl.votes[tid][g] for g in range(lo, hi + 1) if g in cl.votes[tid] and cl.votes[tid][g][2]]
                if not any(x[0] == other(last_team) for x in vv):
                    ans[(tid, f)]["v_vm"] = last_team
                # clear margin variant: a vote for the other team only counts with margin MARGIN_V
                ans[(tid, f)].setdefault("_v_seg", (lo, hi, last_team))
    for old, (fs, rivals) in cl.splits.items():
        succ = [t for t, rws in cl.rows.items() if fs in rws and old in (rws[fs]["possible_predecessors"] or [])
                and min(rws) == fs]
        teams = [cl.team_of.get(old)] + [cl.team_of.get(r) for r in rivals if r != old]
        if any(t not in TEAMS for t in teams) or len(set(teams)) != 1:
            continue
        for tid in succ:
            vv = [x for x in cl.votes[tid].values() if x[0] == other(teams[0])]
            if vv:
                continue
            for f in cl.rows[tid]:
                if cl.label(tid, f)[0] == "UNKNOWN":
                    ans[(tid, f)]["vi"] = teams[0]
    return ans, diag


def margin_votes(cl: Clip, raw, centres, ans):
    """(v) with a clear margin: a kit frame counts as voting the other team only when it is nearer to it by MARGIN_V."""
    ev = defaultdict(dict)
    for s in raw:
        if s.clip == cl.name and s.certain and centres is not None:
            for f, _t, u in s.evidence + s.partial:
                ev[s.track_id][f] = (C.hellinger(u, centres[0]), C.hellinger(u, centres[1]))
    for (tid, f), a in ans.items():
        x = a.pop("_v_seg", None)
        if x is None:
            continue
        lo, hi, team = x
        k = 0 if team == "TEAM_A" else 1
        bad = any(d[1 - k] + MARGIN_V < d[k] for g, d in ev[tid].items() if lo <= g <= hi)
        if not bad:
            a["v_m15"] = team


def drops(cl: Clip, answered=None):
    """Drops from a TEAM answer to UNKNOWN on a player who is alone. answered(tid, f) -> label (default: today's)."""
    lab = answered or (lambda t, f: cl.label(t, f)[0])
    out = []
    births = defaultdict(list)
    for tid, rws in cl.rows.items():
        births[min(rws)].append(tid)
    for tid, rws in cl.rows.items():
        frames = sorted(rws)
        for a, b in zip(frames, frames[1:]):
            if b != a + 1:
                continue
            ra, rb = rws[a], rws[b]
            if ra["source"] != "OBSERVED" or rb["source"] != "OBSERVED":
                continue
            if lab(tid, a) in TEAMS and lab(tid, b) == "UNKNOWN" and cl.overlap(tid, b) == 0.0:
                out.append({"tid": tid, "frame": b, "kind": "same_track", **dur(cl, tid, b, lab)})
        # track ends answered -> new track on the same box within SUCC_S
        obs = [f for f in frames if rws[f]["source"] == "OBSERVED"]
        if not obs or lab(tid, obs[-1]) not in TEAMS:
            continue
        last = obs[-1]
        box = cl.det[last][rws[last]["detection_index"]]
        for g in range(last + 1, last + 1 + int(round(SUCC_S * cl.fps)) + 1):
            for t2 in births.get(g, ()):
                r2 = cl.rows[t2][g]
                if r2["source"] != "OBSERVED" or r2["detection_index"] is None:
                    continue
                b2 = cl.det[g][r2["detection_index"]]
                if iou_matrix(np.asarray([box], float), np.asarray([b2], float))[0, 0] >= SUCC_IOU and \
                        lab(t2, g) == "UNKNOWN" and cl.overlap(t2, g) == 0.0:
                    out.append({"tid": t2, "frame": g, "kind": "new_track", "old": tid,
                                "old_end": cl.ends.get(tid, (None, "UNLOGGED"))[1],
                                "settle_split": tid in cl.splits, **dur(cl, t2, g, lab)})
    for d in out:
        d["cause"] = cause(cl, d)
    return out


def dur(cl, tid, f, lab):
    n = 0
    for g in sorted(x for x in cl.rows[tid] if x >= f):
        if lab(tid, g) in TEAMS + ROLES:
            break
        n += 1
    return {"frames": n, "seconds": round(n / cl.fps, 3)}


def cause(cl, d):
    tid, f = d["tid"], d["frame"]
    if d["kind"] == "new_track":
        if d["settle_split"]:
            return "settle split: successor has no answer yet"
        return f"track ended ({d['old_end']}), new id"
    r = cl.rows[tid][f]
    if cl.cam[f] not in ("OK", "FIRST"):
        return "camera status blocks kit evidence"
    if r["confirmed"] and r["identity"] != "CERTAIN":
        return f"uncertainty episode ({cl.rule_at(tid, f)})"
    lab, why = cl.label(tid, f)
    return f"next segment {why}"


# ------------------------------------------------------------------------------------------------ DEV
def dev(out: Path) -> None:
    from tools.benchmark import load_frozen
    from tools.target_score import attributions
    from tools.team_score import load_sides
    cfg = load_config(ROOT / "config/default.yaml")
    tcfg, acfg = cfg.team, cfg.appearance
    res, per_unit, all_drops = {}, [], []
    for match, cs in MATCHES.items():
        raw = []
        for c in cs:
            raw += pickle.load(open(H / "diag/segs" / f"{CLIPS[c]}.pkl", "rb"))   # our own cache (round 1)
        centres = labelled_centres(raw, tcfg, cfg.output.score_decimals)
        teams = read_json(H / "fill_after" / f"{match}.teams.json")
        perm = read_json(H / "fill_after" / f"{match}.score.json")["permutation"]
        for c in cs:
            clip = CLIPS[c]
            tdoc = read_json(H / "base" / f"{c}.trk.json")
            ddoc = read_json(DETS / f"{c}_local.det.json")
            dec = [json.loads(x) for x in open(H / "base" / f"{c}.trk.decisions.jsonl")]
            cl = Clip(clip, tdoc, ddoc, dec, teams, raw, centres, tcfg, acfg)
            ans, diag = cue_answers(cl)
            margin_votes(cl, raw, centres, ans)
            frozen, gt = load_frozen(ROOT / "data/labels" / clip / "v1")
            _s, sides = load_sides(ROOT / "data/labels" / clip / "v1")
            attr = attributions(gt, tdoc)
            # labelled player per track (majority) for (iv)
            maj = defaultdict(Counter)
            for f, m in attr.items():
                for tid, (pid, amb) in m.items():
                    if pid is not None and not amb:
                        maj[tid][pid] += 1
            major = {t: c_.most_common(1)[0][0] for t, c_ in maj.items()}
            for f in sorted(attr):
                for tid, (pid, amb) in sorted(attr[f].items()):
                    if pid is None or amb:
                        continue
                    side = sides[pid]
                    truth = perm.get(side) if side in ("A", "B") else "NP"
                    lab, why = cl.label(tid, f)
                    d = diag.get((tid, f))
                    incomplete = None
                    if d is not None:
                        cp = {major.get(x) for x in d["cands"]} - {None}
                        if d["has_past"]:
                            cp |= {major.get(tid)}       # the track's own past player (majority, a look)
                        incomplete = pid not in cp
                    near = d is not None or any(abs(f - s[0]) <= NEAR_S * cl.fps or abs(f - s[-1]) <= NEAR_S * cl.fps
                                                for s in cl.stretches[tid])
                    per_unit.append({"clip": clip, "frame": f, "track": tid, "player": pid, "truth": truth,
                                     "label": lab, "reason": why, "in_stretch": d is not None, "near": near,
                                     "diag": d and {k: v for k, v in d.items() if k != "cands"},
                                     "n_cands": d and len(d["cands"]), "incomplete": incomplete,
                                     "answers": ans.get((tid, f), {})})
            dr = drops(cl)
            for x in dr:
                x["clip"] = clip
            all_drops += dr
            res[clip] = {"fps": cl.fps, "stretches": sum(len(v) for v in cl.stretches.values()),
                         "splits": len(cl.splits)}
    (out / "dev_units.json").write_text(json.dumps(per_unit))
    (out / "dev_drops.json").write_text(json.dumps(all_drops))
    (out / "dev_meta.json").write_text(json.dumps(res))
    print(json.dumps(res))


# ------------------------------------------------------------------------------------------------ demo
def demo(out: Path) -> None:
    cfg = load_config(ROOT / "config/default.yaml")
    tcfg, acfg = cfg.team, cfg.appearance
    clip = "DEV_G2_2730_180s"
    D = H / "demo_fill"
    raw_all = []
    for p in sorted((D / "segs").glob("*.pkl")):
        _m, segs = pickle.load(open(p, "rb"))
        raw_all += segs
    centres = labelled_centres(raw_all, tcfg, cfg.output.score_decimals)
    raw = [s for s in raw_all if s.clip == clip]
    del raw_all
    teams = read_json(D / "teams_fill.json")
    keepers = read_json(D / "keepers.json")
    held = defaultdict(list)
    for s in keepers["slots"]:
        for r in s["timeline"]:
            if r["piece"] == clip and r["state"] == "HELD":
                held[r["track_id"]].append((r["frame"], r["frame_end"]))
    tdoc = read_json(D / "tracks" / f"{clip}.tracks.json")
    ddoc = read_json(D / "modal/DEMO" / f"{clip}.det.json")
    dec = [json.loads(x) for x in open(H / "demo" / f"{clip}.tracks.decisions.jsonl")]
    cl = Clip(clip, tdoc, ddoc, dec, teams, raw, centres, tcfg, acfg, held)
    ans, diag = cue_answers(cl)
    margin_votes(cl, raw, centres, ans)
    names = list(ddoc["class_names"])
    cls, obs = defaultdict(Counter), Counter()
    dcls = {fr["frame"]: [d[5] for d in fr["detections"]] for fr in ddoc["frames"]}
    for tid, rws in cl.rows.items():
        for f, r in rws.items():
            if r["source"] == "OBSERVED" and r["detection_index"] is not None:
                obs[tid] += 1
                cls[tid][names[dcls[f][r["detection_index"]]]] += 1
    proxy = {t for t in obs if (cls[t].get(tcfg.referee_class, 0) + cls[t].get(tcfg.goalkeeper_class, 0)) / obs[t]
             >= tcfg.role_min_share}
    rows = []
    for tid, rws in cl.rows.items():
        for f, r in rws.items():
            if r["source"] != "OBSERVED":
                continue
            in_slot = any(a <= f <= e for a, e in held.get(tid, ()))
            lab, why = cl.label(tid, f)
            d = diag.get((tid, f))
            rows.append({"tid": tid, "frame": f, "label": "GK(slot)" if in_slot else lab, "reason": why,
                         "overlap": cl.overlap(tid, f), "proxy_np": tid in proxy, "slot": in_slot,
                         "in_stretch": d is not None, "diag": d and {k: v for k, v in d.items() if k != "cands"},
                         "answers": ans.get((tid, f), {})})
    dr = drops(cl)
    for x in dr:
        x["proxy_np"] = x["tid"] in proxy
    (out / "demo_rows.json").write_text(json.dumps(rows))
    (out / "demo_drops.json").write_text(json.dumps(dr))
    print("demo rows", len(rows), "drops", len(dr))


if __name__ == "__main__":
    mode, o = sys.argv[1], Path(sys.argv[2]).expanduser()
    o.mkdir(parents=True, exist_ok=True)
    (dev if mode == "dev" else demo)(o)
