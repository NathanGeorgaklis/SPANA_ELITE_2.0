"""Keeper side from slot (`team.keeper_from_slots`, decision 2026-12-13, spana.teams 1.6.0).

A goalkeeper's team is decided once per half for his keeper SLOT (spana.keepers), never per track:

1. Which end a slot holds, from the picture only: on a sampled frame where the slot is HELD and at least
   `role_gk_min_players` players with a team answer are in the picture, he is at the LOW end when at least
   `role_gk_side_share` of them stand at a larger picture x than he does, at the HIGH end when that share stands at a
   smaller x; otherwise the frame does not vote. A slot's end needs `keeper_side_min_frames` voting frames and
   `keeper_side_min_share` of them for one end. The two slots must hold opposite ends.
2. Which outfield team defends the LOW end, from where the two teams stand over the whole half: on a sampled frame
   with at least `keeper_side_min_team_players` answered players of each team, the team whose mean picture x is
   smaller by `keeper_side_order_margin_w` of the frame width votes LOW. Same two decision thresholds.
3. The slot at the LOW end is the keeper of the team that defends it: GK_A / GK_B. Every segment on a track while a
   slot holds it takes the slot's label. Any other GK_A / GK_B answer (the per-track `goalkeeper_side` vote) is
   withdrawn: UNKNOWN, KEEPER_NOT_IN_SLOT.

Not from the nearer-team vote and not from kit. Fail closed: keepers not ESTABLISHED, no fitted team model, a slot's
end or the team order not clear, or both slots at one end -> no slot gets a side (KEEPER_SIDE_UNKNOWN on its
segments). Nothing is remembered across half time: one keepers document and one teams document per half.
"""
from __future__ import annotations

import copy
from typing import Dict, Iterable, List, Optional, Tuple

from ..config import TeamConfig
from ..records import TeamLabel, TeamReason

TEAMS = (TeamLabel.TEAM_A.value, TeamLabel.TEAM_B.value)
GK_OF = {TeamLabel.TEAM_A.value: TeamLabel.GK_A.value, TeamLabel.TEAM_B.value: TeamLabel.GK_B.value}
GK = tuple(GK_OF.values())


def _held(keepers_doc: dict) -> Dict[Tuple[str, str], List[Tuple[int, int, str]]]:
    out: Dict[Tuple[str, str], List[Tuple[int, int, str]]] = {}
    for s in keepers_doc["slots"]:
        for r in s["timeline"]:
            if r["state"] == "HELD":
                out.setdefault((r["piece"], r["track_id"]), []).append((r["frame"], r["frame_end"], s["slot"]))
    return out


def _decide(votes: Dict[str, int], a: str, b: str, tcfg: TeamConfig) -> Optional[str]:
    n = votes[a] + votes[b]
    if n < tcfg.keeper_side_min_frames:
        return None
    for x in (a, b):
        if votes[x] / n >= tcfg.keeper_side_min_share:
            return x
    return None


def keeper_sides(keepers_doc: dict, teams_doc: dict, tracks: Iterable[Tuple[str, dict]], tcfg: TeamConfig,
                 keepers_sha256: str) -> dict:
    """The `keeper_slots` block of a teams document: each slot's end and label, or UNKNOWN with a reason.
    `tracks` yields (clip, tracks document) for every clip of the half, one at a time."""
    slots = [s["slot"] for s in keepers_doc["slots"]]
    block = {"status": "UNKNOWN", "reason": None, "keepers_sha256": keepers_sha256,
             "order": {"frames": 0, "TEAM_A": 0, "TEAM_B": 0, "low_team": None},
             "slots": [{"slot": s, "end": None, "label": None, "frames": 0, "LOW": 0, "HIGH": 0} for s in slots]}
    if keepers_doc["status"] != "ESTABLISHED":
        block["reason"] = "NO_SLOTS"
        return block
    if teams_doc["model"]["status"] != "FITTED":
        block["reason"] = "MATCH_MODEL_ABSTAIN"
        return block
    seg: Dict[Tuple[str, str], List[Tuple[int, int, str]]] = {}
    for t in teams_doc["tracks"]:
        # short-evidence answers (team.short_segments, 1.7.0) and start fills (team.start_fill, 1.9.0) are not
        # positional context
        rows = [(s["frame"], s["frame_end"], s["label"]) for s in t["segments"]
                if s["label"] in TEAMS and not s.get("short_evidence", False) and not s.get("start_fill", False)
                and not s.get("crowd")           # nor crowd answers (team.crowd_answers, 1.11.0)
                and not s.get("kit_looks")]      # nor kit-looks answers (team.kit_looks, 1.13.0)
        if rows:
            seg[(t["clip"], t["track_id"])] = rows
    held = _held(keepers_doc)
    by_slot = {s["slot"]: s for s in block["slots"]}
    order = block["order"]
    for clip, tdoc in tracks:
        width = float(tdoc["video"]["width"])
        step = max(1, int(round(tcfg.keeper_side_sample_every_s * float(tdoc["video"]["fps"]))))
        for fr in tdoc["frames"]:
            f = fr["frame"]
            if f % step:
                continue
            xs: Dict[str, List[float]] = {TEAMS[0]: [], TEAMS[1]: []}
            keepers: List[Tuple[str, float]] = []
            for r in fr["tracks"]:
                if r["source"] != "OBSERVED":
                    continue
                key = (clip, r["track_id"])
                x = (r["box"][0] + r["box"][2]) / 2.0
                for a, e, lab in seg.get(key, ()):
                    if a <= f <= e:
                        xs[lab].append(x)
                for a, e, slot in held.get(key, ()):
                    if a <= f <= e:
                        keepers.append((slot, x))
            na, nb = len(xs[TEAMS[0]]), len(xs[TEAMS[1]])
            if min(na, nb) >= tcfg.keeper_side_min_team_players:
                order["frames"] += 1
                d = (sum(xs[TEAMS[0]]) / na - sum(xs[TEAMS[1]]) / nb) / width
                if d <= -tcfg.keeper_side_order_margin_w:
                    order[TEAMS[0]] += 1
                elif d >= tcfg.keeper_side_order_margin_w:
                    order[TEAMS[1]] += 1
            players = xs[TEAMS[0]] + xs[TEAMS[1]]
            if len(players) >= tcfg.role_gk_min_players:
                for slot, x in keepers:
                    row = by_slot[slot]
                    row["frames"] += 1
                    right = sum(1 for p in players if p > x) / len(players)
                    left = sum(1 for p in players if p < x) / len(players)
                    if right >= tcfg.role_gk_side_share:
                        row["LOW"] += 1
                    elif left >= tcfg.role_gk_side_share:
                        row["HIGH"] += 1
    for row in block["slots"]:
        row["end"] = _decide(row, "LOW", "HIGH", tcfg)
    order["low_team"] = _decide(order, TEAMS[0], TEAMS[1], tcfg)
    ends = [row["end"] for row in block["slots"]]
    if len(ends) != 2 or None in ends:
        block["reason"] = "SLOT_END_UNSURE"
    elif ends[0] == ends[1]:
        block["reason"] = "SLOTS_SAME_END"
    elif order["low_team"] is None:
        block["reason"] = "TEAM_ORDER_UNSURE"
    else:
        high_team = TEAMS[1] if order["low_team"] == TEAMS[0] else TEAMS[0]
        for row in block["slots"]:
            row["label"] = GK_OF[order["low_team"] if row["end"] == "LOW" else high_team]
        block["status"] = "DECIDED"
    return block


def apply_keeper_sides(teams_doc: dict, keepers_doc: dict, block: dict, tcfg: TeamConfig, schema_version: str
                       ) -> Tuple[dict, List[dict]]:
    """A copy of `teams_doc` (1.6.0 / 1.8.0 / 1.10.0) with the slots' answers, and every segment whose label changed
    (a start fill dropped on a slot's track reads UNKNOWN after)."""
    doc = copy.deepcopy(teams_doc)
    doc["schema_version"] = schema_version
    doc["keeper_slots"] = block
    for k in ("keeper_from_slots", "keeper_side_sample_every_s", "keeper_side_min_team_players",
              "keeper_side_order_margin_w", "keeper_side_min_frames", "keeper_side_min_share"):
        doc["team_config"][k] = getattr(tcfg, k)
    doc["team_config"]["keeper_from_slots"] = True
    held = _held(keepers_doc) if keepers_doc["status"] == "ESTABLISHED" else {}
    label_of = {row["slot"]: row["label"] for row in block["slots"]}
    changes: List[dict] = []
    for t in doc["tracks"]:
        spans = held.get((t["clip"], t["track_id"]), ())
        # 1.11.0: no crowd answer on a track a keeper slot holds, or whose candidates include such a track
        for sg in [x for x in t["segments"] if x.get("crowd")]:
            near = [held[(t["clip"], c)][0][2] for c in sg["crowd"]["candidates"] if (t["clip"], c) in held]
            if not spans and not near:
                continue
            changes.append({"clip": t["clip"], "track_id": t["track_id"], "frame": sg["frame"],
                            "frame_end": sg["frame_end"], "before": sg["label"], "after": TeamLabel.UNKNOWN.value,
                            "slot": (spans[0][2] if spans else near[0])})
            # back to UNKNOWN: what it relabelled was UNKNOWN TOO_FEW_CLEAN_FRAMES, what it made had no evidence
            sg["label"], sg["reasons"], sg["crowd"] = (TeamLabel.UNKNOWN.value,
                                                       [TeamReason.TOO_FEW_CLEAN_FRAMES.value], None)
        if spans:       # 1.13.0: no kit-looks answer on a track a keeper slot holds anywhere in the half
            for sg in [x for x in t["segments"] if x.get("kit_looks")]:
                changes.append({"clip": t["clip"], "track_id": t["track_id"], "frame": sg["frame"],
                                "frame_end": sg["frame_end"], "before": sg["label"], "after": TeamLabel.UNKNOWN.value,
                                "slot": spans[0][2]})
                sg["label"], sg["reasons"], sg["kit_looks"] = (TeamLabel.UNKNOWN.value,
                                                               [sg["kit_looks"]["reason_before"]], None)
        if spans:       # 1.9.0: no start fill on a track a keeper slot holds anywhere in the half
            for sg in [x for x in t["segments"] if x.get("start_fill", False)]:
                t["segments"].remove(sg)
                changes.append({"clip": t["clip"], "track_id": t["track_id"], "frame": sg["frame"],
                                "frame_end": sg["frame_end"], "before": sg["label"], "after": TeamLabel.UNKNOWN.value,
                                "slot": spans[0][2]})
        for sg in t["segments"]:
            sg.setdefault("role_slot", None)
            slot = next((s for a, e, s in spans if a <= sg["frame_end"] and sg["frame"] <= e), None)
            before = sg["label"]
            if slot is not None:
                sg["role_slot"] = slot
                sg["role_position"] = None
                sg["role_kit"] = None
                if "short_evidence" in sg:      # 1.7.0: the slot decides this segment, not the short-evidence rule
                    sg["short_evidence"] = False
                if label_of[slot] is None:
                    sg["label"], sg["reasons"] = TeamLabel.UNKNOWN.value, [TeamReason.KEEPER_SIDE_UNKNOWN.value]
                else:
                    sg["label"], sg["reasons"] = label_of[slot], []
            elif before in GK:
                sg["role_position"] = None
                sg["role_kit"] = None
                sg["label"], sg["reasons"] = TeamLabel.UNKNOWN.value, [TeamReason.KEEPER_NOT_IN_SLOT.value]
            if sg["label"] != before:
                changes.append({"clip": t["clip"], "track_id": t["track_id"], "frame": sg["frame"],
                                "frame_end": sg["frame_end"], "before": before, "after": sg["label"], "slot": slot})
        decided = {x["label"] for x in t["segments"] if x["label"] != TeamLabel.UNKNOWN.value}
        t["flags"] = ["TEAM_CHANGE"] if len(decided) > 1 else []
    if doc.get("near_ball"):    # 1.15.0: no near-ball answer on a track a keeper slot holds anywhere in the half
        keep = []
        for e in doc["near_ball"]:
            spans = held.get((e["clip"], e["track_id"]), ())
            if spans:
                changes.append({"clip": e["clip"], "track_id": e["track_id"], "frame": e["frame"],
                                "frame_end": e["frame"], "before": e["label"], "after": TeamLabel.UNKNOWN.value,
                                "slot": spans[0][2], "near_ball": True})
            else:
                keep.append(e)
        doc["near_ball"] = keep
    return doc, changes
