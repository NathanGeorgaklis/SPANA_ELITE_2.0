"""Team classification v1 (spana.teams.classifier, spana.teams 1.0.0) on synthetic clips: two painted kits, role
outliers, uncertainty-episode segments, abstention, determinism and artifact validation."""
import copy
import dataclasses
from pathlib import Path

import numpy as np
import pytest

from spana.artifacts import ArtifactError, TEAMS_SCHEMA, sha256_doc, validate_teams
from spana.config import ConfigError, TeamConfig, load_config
from spana.teams.classifier import classify, crowd_stretches, label_at, model_verdict, segments_of_clip

ROOT = Path(__file__).resolve().parent.parent
CFG = load_config(ROOT / "config" / "default.yaml")
NAMES = ["player", "goalkeeper", "referee"]
RED, BLUE, YELLOW, GREEN, PURPLE = (0, 0, 220), (220, 0, 0), (0, 220, 220), (0, 200, 0), (200, 0, 200)
N = 100   # frames at 25 fps = 4 s
ROLES_ON = dataclasses.replace(CFG.team, roles_enabled=True)   # the default since the decision of 2026-12-10
ROLES_OFF = dataclasses.replace(CFG.team, roles_enabled=False)
CERTAIN_ONLY = dataclasses.replace(CFG.team, uncertain_segments=False)   # the rule before the decision of 2026-12-10


def spec(tid, slot, colour, cls=0, identity=lambda f: "CERTAIN", start=0, box=None):
    x = 20 + slot * 90
    return {"tid": tid, "box": box or [x, 100.0, x + 60.0, 260.0], "colour": colour, "cls": cls,
            "identity": identity, "start": start}


def clip(specs, n=N):
    """(tracks, detections, frames) of a synthetic clip: every track observed on every frame from its start."""
    tframes, dframes, imgs = [], [], []
    for f in range(n):
        img = np.full((360, 1600, 3), 60, np.uint8)
        rows, dets = [], []
        for s in specs:
            if f < s["start"]:
                continue
            b = s["box"]
            col = s["colour"](f) if callable(s["colour"]) else s["colour"]
            x0 = int(b[0])
            for frac, c in (col if isinstance(col, list) else [(1.0, col)]):   # vertical stripes, left to right
                xe = x0 + int(round(frac * (int(b[2]) - int(b[0]))))
                img[int(b[1]):int(b[3]), x0:max(x0, xe)] = c
                x0 = xe
            unsure = s["identity"](f) != "CERTAIN"
            rows.append({"track_id": s["tid"], "confirmed": True, "identity": s["identity"](f), "source": "OBSERVED",
                         "detection_index": len(dets), "box": b, "uncertain_episodes": int(unsure),
                         "identity_rivals": ["X"] if unsure else [], "possible_predecessors": []})
            dets.append([*b, 0.9, s["cls"], 0])
        tframes.append({"frame": f, "t": f / 25.0, "camera": {"status": "FIRST" if f == 0 else "OK"},
                        "tracks": rows, "ended": []})
        dframes.append({"frame": f, "t": f / 25.0, "detections": dets})
        imgs.append((f, img))
    det = {"class_names": NAMES, "frames": dframes}
    tracks = {"video": {"fps": 25.0, "sha256": "v" * 64}, "detections_sha256": sha256_doc(det), "frames": tframes}
    return tracks, det, imgs


def two_kits(extra=()):
    specs = [spec(f"R{i}", i, RED) for i in range(4)] + [spec(f"B{i}", 4 + i, BLUE, start=1) for i in range(4)]
    return specs + list(extra)


def run(specs, tcfg=CFG.team, name="c1"):
    tracks, det, imgs = clip(specs)
    segs = segments_of_clip(name, tracks, det, imgs, CFG.appearance, tcfg)
    model, rows = classify(segs, tcfg, CFG.output.score_decimals, crowd_stretches(name, tracks), CFG.appearance.hue_bins)
    doc = {"schema": TEAMS_SCHEMA[0], "schema_version": TEAMS_SCHEMA[1], "near_ball": None, "provenance": {}, "match_id": "M",
           "inputs": [{"clip": name, "video_sha256": tracks["video"]["sha256"], "tracks_sha256": sha256_doc(tracks),
                       "detections_sha256": tracks["detections_sha256"]}],
           "team_config": dataclasses.asdict(tcfg), "appearance_config": dataclasses.asdict(CFG.appearance),
           "feature": "torso_colour_hs_hist_v1", "model": model, "tracks": rows}
    validate_teams(doc, {name: tracks})
    return doc, tracks


def labels(doc):
    return {t["track_id"]: [s["label"] for s in t["segments"]] for t in doc["tracks"]}


def test_two_kits_and_roles():
    doc, _ = run(two_kits([spec("Y", 8, YELLOW, cls=2), spec("G", 9, GREEN, cls=1), spec("P", 10, PURPLE, cls=0)]),
                 ROLES_ON)
    lab = labels(doc)
    assert doc["model"]["status"] == "FITTED" and doc["model"]["separation"] > 0.9
    assert all(lab[f"R{i}"] == ["TEAM_A"] for i in range(4))   # TEAM_A holds the earliest-starting segment
    assert all(lab[f"B{i}"] == ["TEAM_B"] for i in range(4))
    # G stands beyond every player, on the blue side: blue's players are nearer, so he keeps TEAM_B's goal
    assert lab["Y"] == ["REFEREE_OTHER"] and lab["G"] == ["GK_B"] and lab["P"] == ["UNKNOWN"]
    g = next(t for t in doc["tracks"] if t["track_id"] == "G")["segments"][0]
    assert g["role_position"]["GK_B"] == g["role_position"]["frames"] > 0 and g["role_position"]["GK_A"] == 0
    p = next(t for t in doc["tracks"] if t["track_id"] == "P")["segments"][0]
    assert p["reasons"] == ["COLOUR_OUTLIER_NO_ROLE"]
    assert label_at(doc, "c1", "R0", 50) == ("TEAM_A", None)
    assert label_at(doc, "c1", "nope", 50) == ("UNKNOWN", "OUTSIDE_SEGMENT")


def test_detector_role_never_overrides_a_team_kit():
    doc, _ = run(two_kits([spec("Rref", 8, RED, cls=2)]), ROLES_ON)
    assert labels(doc)["Rref"] == ["TEAM_A"]


def test_role_hint_conflict():
    doc, _ = run(two_kits([spec("Y", 8, YELLOW, cls=2), spec("Y2", 9, YELLOW, cls=1, box=[830.0, 100, 890, 260])]),
                 ROLES_ON)
    assert labels(doc)["Y"] == ["REFEREE_OTHER"] and labels(doc)["Y2"] == ["GK_B"]
    mixed = spec("M", 10, YELLOW, cls=0)
    tracks, det, imgs = clip(two_kits([mixed]))
    for k, fr in enumerate(det["frames"]):          # half referee, half goalkeeper hints
        fr["detections"][-1][5] = 2 if k % 2 else 1
    tracks["detections_sha256"] = sha256_doc(det)
    segs = segments_of_clip("c1", tracks, det, imgs, CFG.appearance, ROLES_ON)
    _, rows = classify(segs, ROLES_ON, 4, crowd_stretches("c1", tracks), CFG.appearance.hue_bins)
    m = next(t for t in rows if t["track_id"] == "M")["segments"][0]
    assert m["label"] == "UNKNOWN" and m["reasons"] == ["ROLE_HINT_CONFLICT"]


def test_low_vote_share():
    doc, _ = run(two_kits([spec("X", 8, lambda f: BLUE if f % 10 < 3 else RED)]))
    x = next(t for t in doc["tracks"] if t["track_id"] == "X")["segments"][0]
    assert x["label"] == "UNKNOWN" and x["reasons"] == ["LOW_VOTE_SHARE"]
    assert x["votes"]["TEAM_A"] == 70 and x["votes"]["TEAM_B"] == 30


def test_segments_split_at_uncertainty_and_team_change_flag():
    unsure = lambda f: "IDENTITY_UNCERTAIN" if 40 <= f < 50 else "CERTAIN"   # noqa: E731
    swap = spec("S", 8, lambda f: RED if f < 45 else BLUE, identity=unsure)
    doc, _ = run(two_kits([swap]), CERTAIN_ONLY)
    s = next(t for t in doc["tracks"] if t["track_id"] == "S")
    assert [(g["frame"], g["frame_end"], g["label"]) for g in s["segments"]] == [(0, 39, "TEAM_A"),
                                                                                 (50, 99, "TEAM_B")]
    assert s["flags"] == ["TEAM_CHANGE"]
    assert label_at(doc, "c1", "S", 45) == ("UNKNOWN", "OUTSIDE_SEGMENT")
    on, _ = run(two_kits([swap]))            # uncertain stretches on: the CERTAIN segments are the same ...
    s = next(t for t in on["tracks"] if t["track_id"] == "S")
    assert [(g["frame"], g["frame_end"], g["label"]) for g in s["segments"] if g["identity"] == "CERTAIN"] == \
        [(0, 39, "TEAM_A"), (50, 99, "TEAM_B")]
    for g in s["segments"]:                  # ... and the short stretch in between is cut at the kit change; each
        if g["identity"] == "UNCERTAIN":     # run of 5 unanimous frames reads its own kit (team.short_segments)
            assert g["frame_end"] < 45 or g["frame"] >= 45
            assert g["label"] == ("TEAM_A" if g["frame_end"] < 45 else "TEAM_B") and g["short_evidence"]
    off, _ = run(two_kits([swap]), dataclasses.replace(CFG.team, short_segments=False))
    for g in next(t for t in off["tracks"] if t["track_id"] == "S")["segments"]:
        if g["identity"] == "UNCERTAIN":     # without the rule the two short runs stay UNKNOWN
            assert g["label"] == "UNKNOWN" and (g["frame_end"] < 45 or g["frame"] >= 45)


def _colour_at(f, change):
    return "TEAM_A" if f < change else "TEAM_B"


def test_uncertain_stretch_is_answered_from_the_kit():
    unsure = lambda f: "IDENTITY_UNCERTAIN" if f >= 40 else "CERTAIN"   # noqa: E731
    doc, _ = run(two_kits([spec("U", 8, RED, identity=unsure)]))
    off, _ = run(two_kits([spec("U", 8, RED, identity=unsure)]), CERTAIN_ONLY)
    assert doc["schema_version"] == "1.15.0" and doc["model"] == off["model"]     # never in the model fit
    u = next(t for t in doc["tracks"] if t["track_id"] == "U")["segments"]
    assert [(g["identity"], g["label"]) for g in u] == [("CERTAIN", "TEAM_A"), ("UNCERTAIN", "TEAM_A")]
    assert u[1]["frame"] >= 40 and u[1]["votes"]["TEAM_B"] == 0
    assert label_at(off, "c1", "U", 60) == ("UNKNOWN", "OUTSIDE_SEGMENT")
    assert label_at(doc, "c1", "U", 60) == ("TEAM_A", None)
    strip = lambda d: {t["track_id"]: [{k: v for k, v in g.items() if k != "identity"} for g in t["segments"]   # noqa: E731
                                       if g["identity"] == "CERTAIN"] for t in d["tracks"]}
    assert strip(doc) == strip(off)                          # every answer on a CERTAIN stretch is unchanged


def test_opponent_swap_inside_an_uncertain_stretch_is_never_carried_over():
    # Uncertain from frame 10 on; the track sits on a red player and moves to a blue one at frame 55.
    unsure = lambda f: "IDENTITY_UNCERTAIN" if f >= 10 else "CERTAIN"   # noqa: E731
    doc, _ = run(two_kits([spec("W", 8, lambda f: RED if f < 55 else BLUE, identity=unsure)]))
    w = [g for g in next(t for t in doc["tracks"] if t["track_id"] == "W")["segments"] if g["identity"] == "UNCERTAIN"]
    assert [g["label"] for g in w] == ["TEAM_A", "TEAM_B"]
    assert w[0]["frame_end"] < 55 <= w[1]["frame"]
    for f in range(10, N):
        lab, _why = label_at(doc, "c1", "W", f)
        assert lab in ("UNKNOWN", _colour_at(f, 55))         # no frame carries the other kit's team


def test_uncertain_stretch_never_gets_a_role_and_validation_holds_it_to_that():
    unsure = lambda f: "IDENTITY_UNCERTAIN" if f >= 10 else "CERTAIN"   # noqa: E731
    doc, tracks = run(two_kits([spec("Y", 8, YELLOW, cls=2, identity=unsure), spec("U", 9, RED, identity=unsure)]))
    y = [g for g in next(t for t in doc["tracks"] if t["track_id"] == "Y")["segments"] if g["identity"] == "UNCERTAIN"]
    assert y and all(g["label"] == "UNKNOWN" for g in y)
    assert {r for g in y for r in g["reasons"]} <= {"COLOUR_OUTLIER", "TOO_FEW_CLEAN_FRAMES"}
    bad = copy.deepcopy(doc)
    g = [g for g in next(t for t in bad["tracks"] if t["track_id"] == "Y")["segments"] if g["identity"] == "UNCERTAIN"][0]
    g["label"], g["reasons"] = "REFEREE_OTHER", []
    with pytest.raises(ArtifactError, match="UNCERTAIN segment"):
        validate_teams(bad)
    bad = copy.deepcopy(doc)                 # an uncertain run may not be passed off as a CERTAIN segment
    g = [g for g in next(t for t in bad["tracks"] if t["track_id"] == "U")["segments"] if g["identity"] == "UNCERTAIN"][0]
    g["identity"] = "CERTAIN"
    with pytest.raises(ArtifactError, match="not confirmed and CERTAIN"):
        validate_teams(bad, {"c1": tracks})
    bad = copy.deepcopy(doc)                 # ... nor may an uncertain segment reach over CERTAIN rows
    g = [g for g in next(t for t in bad["tracks"] if t["track_id"] == "U")["segments"] if g["identity"] == "UNCERTAIN"][0]
    next(t for t in bad["tracks"] if t["track_id"] == "U")["segments"] = [dict(g, frame=5)]
    with pytest.raises(ArtifactError, match="one confirmed uncertainty episode"):
        validate_teams(bad, {"c1": tracks})


def test_unclean_crops_give_no_evidence():
    over = spec("O", 0, RED, box=[30.0, 100, 90, 260])   # overlaps R0 on every frame
    doc, _ = run(two_kits([over]))
    lab = labels(doc)
    assert lab["O"] == ["UNKNOWN"] and lab["R0"] == ["UNKNOWN"]
    o = next(t for t in doc["tracks"] if t["track_id"] == "O")["segments"][0]
    assert o["reasons"] == ["TOO_FEW_CLEAN_FRAMES"] and o["evidence_frames"] == 0


PARTIAL_OFF = dataclasses.replace(CFG.team, partial_evidence=False)   # the rule before the decision of 2026-12-10


def _seg(doc, tid, k=0):
    return next(t for t in doc["tracks"] if t["track_id"] == tid)["segments"][k]


def test_overlapped_box_is_read_from_its_uncovered_part():
    # P (blue) stands half over R0 (red) on every frame: no clean crop for either, but most of each torso band
    # lies outside the other's box
    p = spec("P", 0, BLUE, box=[0.0, 100, 36, 260])
    doc, _ = run(two_kits([p]))
    off, _ = run(two_kits([p]), PARTIAL_OFF)
    assert labels(off)["P"] == ["UNKNOWN"] and labels(off)["R0"] == ["UNKNOWN"]
    assert labels(doc)["P"] == ["TEAM_B"] and labels(doc)["R0"] == ["TEAM_A"]
    sg = _seg(doc, "P")
    assert sg["partial_evidence_frames"] == sg["evidence_frames"] > 0
    fit = lambda d: {k: v for k, v in d["model"].items() if k != "kit_looks"}   # noqa: E731
    assert fit(doc) == fit(off)                                # partial evidence never enters the model fit (the
    #   kit-looks summary beside it counts decided players' partial frames by design, decision 2026-12-15)
    for t in off["tracks"]:                                    # every answer of the old rule is still there
        for a, b in zip(t["segments"], _seg_list(doc, t["track_id"])):
            assert a["label"] in ("UNKNOWN", b["label"])


def _seg_list(doc, tid):
    return next(t for t in doc["tracks"] if t["track_id"] == tid)["segments"]


def test_clean_evidence_is_never_recomputed_with_partial_crops():
    # R0 is clean for 60 frames, then a blue player stands half over it: R0 keeps its clean answer untouched
    late = spec("L", 0, BLUE, box=[0.0, 100, 36, 260], start=60)
    doc, _ = run(two_kits([late]))
    off, _ = run(two_kits([late]), PARTIAL_OFF)
    assert _seg(doc, "R0") == {**_seg(off, "R0"), "partial_evidence_frames": 0} and _seg(doc, "R0")["label"] == "TEAM_A"
    assert labels(doc)["L"] == ["TEAM_B"] and labels(off)["L"] == ["UNKNOWN"]


def test_partial_evidence_never_gives_a_role():
    # a yellow goalkeeper-class outlier seen only half covered: with clean crops it could be a role candidate,
    # from partial crops it stays UNKNOWN
    g = spec("G", 0, YELLOW, cls=1, box=[0.0, 100, 36, 260])
    doc, _ = run(two_kits([g]))
    sg = _seg(doc, "G")
    assert sg["label"] == "UNKNOWN" and sg["reasons"] == ["COLOUR_OUTLIER"] and sg["partial_evidence_frames"] > 0
    bad = copy.deepcopy(doc)
    b = _seg(bad, "G")
    b["label"], b["reasons"] = "REFEREE_OTHER", []
    with pytest.raises(ArtifactError, match="never a role"):
        validate_teams(bad)
    bad = copy.deepcopy(doc)
    _seg(bad, "G")["partial_evidence_frames"] = 10 ** 6
    with pytest.raises(ArtifactError, match="partial_evidence_frames"):
        validate_teams(bad)


def test_visible_part_thresholds():
    from spana.appearance import torso_descriptor_visible
    img = np.full((360, 400, 3), 60, np.uint8)
    box = [100.0, 100, 160, 260]                               # torso band x 112..148, y 124..180
    full = torso_descriptor_visible(img, box, [], CFG.appearance, 0.5, 128)
    assert full is not None and full[1] == 1.0 and full[2] == 36 * 56
    half = torso_descriptor_visible(img, box, [[130.0, 0, 400, 360]], CFG.appearance, 0.5, 128)
    assert half is not None and half[1] == 0.5
    assert torso_descriptor_visible(img, box, [[129.0, 0, 400, 360]], CFG.appearance, 0.5, 128) is None   # under half
    assert torso_descriptor_visible(img, box, [[130.0, 0, 400, 360]], CFG.appearance, 0.5, 2000) is None  # too few px
    assert torso_descriptor_visible(img, [100.0, 100, 106, 116], [], CFG.appearance, 0.5, 1) is None       # too small
    with pytest.raises(ConfigError):
        dataclasses.replace(CFG.team, partial_min_visible_share=0.0).validate()
    with pytest.raises(ConfigError):
        dataclasses.replace(CFG.team, partial_min_visible_px=0).validate()


def test_one_kit_abstains():
    doc, _ = run([spec(f"R{i}", i, RED) for i in range(8)])
    assert doc["model"]["status"] == "ABSTAIN"
    assert {g["label"] for t in doc["tracks"] for g in t["segments"]} == {"UNKNOWN"}
    assert {r for t in doc["tracks"] for g in t["segments"] for r in g["reasons"]} == {"MATCH_MODEL_ABSTAIN"}


def test_too_few_segments_abstains():
    doc, _ = run([spec("R0", 0, RED), spec("B0", 1, BLUE)])
    assert doc["model"] == {**doc["model"], "status": "ABSTAIN", "reason": "TOO_FEW_SEGMENTS"}


def test_deterministic_and_order_independent():
    specs = two_kits([spec("Y", 8, YELLOW, cls=2)])
    a, _ = run(specs)
    b, _ = run(list(reversed(specs)))
    assert sha256_doc([a["model"], a["tracks"]]) == sha256_doc([b["model"], b["tracks"]])


def test_validation_refuses_bad_documents():
    doc, tracks = run(two_kits())
    bad = copy.deepcopy(doc)
    bad["tracks"][0]["segments"][0]["reasons"] = ["LOW_VOTE_SHARE"]
    with pytest.raises(ArtifactError):
        validate_teams(bad)
    bad = copy.deepcopy(doc)
    bad["tracks"][0]["flags"] = ["TEAM_CHANGE"]
    with pytest.raises(ArtifactError):
        validate_teams(bad)
    t2 = copy.deepcopy(tracks)
    t2["frames"][10]["tracks"][0]["identity"] = "IDENTITY_UNCERTAIN"
    bad = copy.deepcopy(doc)
    bad["inputs"][0]["tracks_sha256"] = sha256_doc(t2)
    with pytest.raises(ArtifactError, match="not confirmed and CERTAIN"):
        validate_teams(bad, {"c1": t2})
    with pytest.raises(ArtifactError):
        validate_teams(doc, {"c1": t2})                   # hash mismatch


def test_config_fails_closed():
    for k, v in (("min_vote_share", 0.5), ("feature", "reid"), ("role_conflict_share", 0.7),
                 ("goalkeeper_class", "referee")):
        with pytest.raises(ConfigError):
            dataclasses.replace(CFG.team, **{k: v}).validate()
    assert isinstance(CFG.team, TeamConfig)


ORANGE = [(0.3, RED), (1.0, YELLOW)]   # torso 30 % red: nearer red than blue, beyond outlier_distance from both


def test_roles_off_outliers_stay_unknown_never_nearest_team():
    """Roles off (the v1.1 setting, decision 2026-11-22): referees / keepers / any colour outlier answer UNKNOWN, even
    with a strong detector role hint and even when one team is clearly nearer."""
    assert CFG.team.roles_enabled is True            # decision 2026-12-10
    doc, _ = run(two_kits([spec("Y", 8, YELLOW, cls=2), spec("G", 9, GREEN, cls=1), spec("O", 10, ORANGE, cls=0)]),
                 ROLES_OFF)
    assert doc["model"]["status"] == "FITTED"
    for tid in ("Y", "G", "O"):
        seg = next(t for t in doc["tracks"] if t["track_id"] == tid)["segments"][0]
        assert seg["label"] == "UNKNOWN" and seg["reasons"] == ["COLOUR_OUTLIER"], tid
        assert min(seg["dist"].values()) > CFG.team.outlier_distance
    o = next(t for t in doc["tracks"] if t["track_id"] == "O")["segments"][0]
    assert o["dist"]["TEAM_A"] < o["dist"]["TEAM_B"]          # a nearest team exists; it is still not answered
    assert labels(doc)["R0"] == ["TEAM_A"] and labels(doc)["B0"] == ["TEAM_B"]
    bad = copy.deepcopy(doc)
    seg = next(t for t in bad["tracks"] if t["track_id"] == "Y")["segments"][0]
    seg.update(label="REFEREE_OTHER", reasons=[])
    with pytest.raises(ArtifactError, match="roles_enabled false"):
        validate_teams(bad)


def _at(tid, x, colour, cls=0):
    return spec(tid, 0, colour, cls=cls, box=[float(x), 100.0, float(x) + 60.0, 260.0])


def _sides(keeper_x, keeper_cls=1):
    """Reds on the left (x 110-380), blues on the right (x 740-1010), a green keeper at keeper_x."""
    specs = [_at(f"R{i}", 110 + 90 * i, RED) for i in range(4)] + [_at(f"B{i}", 740 + 90 * i, BLUE) for i in range(4)]
    for s in specs[4:]:
        s["start"] = 1                      # TEAM_A = red (the earliest-starting segment)
    return specs + [_at("G", keeper_x, GREEN, cls=keeper_cls)]


def test_goalkeeper_goes_to_the_team_whose_players_are_nearer():
    """Decision 2026-12-10: GK_A / GK_B from a colour outlier with a goalkeeper hint plus position. Nothing is
    remembered about ends: the same rule gives the other team when the teams stand the other way round."""
    for x, want in ((10, "GK_A"), (1110, "GK_B")):
        doc, _ = run(_sides(x))
        assert labels(doc)["G"] == [want], x
    swapped = _sides(10)
    for s in swapped[:8]:                   # the teams change ends; the keeper at the left end is now blue's
        s["box"] = [1120.0 - s["box"][0], 100.0, 1180.0 - s["box"][0], 260.0]
    doc, _ = run(swapped)
    assert labels(doc)["R0"] == ["TEAM_A"] and labels(doc)["G"] == ["GK_B"]


def test_goalkeeper_without_position_evidence_stays_unknown():
    # between the two teams: not end-most
    doc, _ = run(_sides(560))
    g = next(t for t in doc["tracks"] if t["track_id"] == "G")["segments"][0]
    assert g["label"] == "UNKNOWN" and g["reasons"] == ["ROLE_POSITION_UNSURE"]
    assert g["role_position"]["none"] == g["role_position"]["frames"] > 0
    # end-most, but both teams equally near (mixed in front of him, as at a corner): no side
    specs = [_at(f"R{i}", 110 + 180 * i, RED) for i in range(4)] + [_at(f"B{i}", 200 + 180 * i, BLUE) for i in range(4)]
    for s in specs[4:]:
        s["start"] = 1
    doc, _ = run(specs + [_at("G", 10, GREEN, cls=1)])
    g = next(t for t in doc["tracks"] if t["track_id"] == "G")["segments"][0]
    assert g["label"] == "UNKNOWN" and g["reasons"] == ["ROLE_POSITION_UNSURE"]
    # too few team players in the picture: no frame is judged
    few = dataclasses.replace(CFG.team, role_gk_min_players=20)
    doc, _ = run(_sides(10), few)
    g = next(t for t in doc["tracks"] if t["track_id"] == "G")["segments"][0]
    assert g["label"] == "UNKNOWN" and g["role_position"] == {"frames": 0, "GK_A": 0, "GK_B": 0, "none": 0}
    # a team kit at the end of the play is a team player, whatever the detector calls it
    doc, _ = run(_sides(10)[:8] + [_at("Rk", 10, RED, cls=1)])
    assert labels(doc)["Rk"] == ["TEAM_A"]


KIT_ON = dataclasses.replace(CFG.team, keeper_by_kit=True)


def _two_clips(second, tcfg=KIT_ON):
    """Clip c1: the keeper G decided by position (GK_A). Clip c2: `second`. One match."""
    segs, tr = [], {}
    for name, specs in (("c1", _sides(10)), ("c2", second)):
        tracks, det, imgs = clip(specs)
        tr[name] = tracks
        segs += segments_of_clip(name, tracks, det, imgs, CFG.appearance, tcfg)
    model, rows = classify(segs, tcfg, CFG.output.score_decimals, [x for n, t in tr.items() for x in crowd_stretches(n, t)],
                           CFG.appearance.hue_bins)
    doc = {"schema": TEAMS_SCHEMA[0], "schema_version": TEAMS_SCHEMA[1], "near_ball": None, "provenance": {}, "match_id": "M",
           "inputs": [{"clip": n, "video_sha256": t["video"]["sha256"], "tracks_sha256": sha256_doc(t),
                       "detections_sha256": t["detections_sha256"]} for n, t in tr.items()],
           "team_config": dataclasses.asdict(tcfg), "appearance_config": dataclasses.asdict(CFG.appearance),
           "feature": "torso_colour_hs_hist_v1", "model": model, "tracks": rows}
    validate_teams(doc)
    return doc


def _mixed(keeper):
    """Reds and blues interleaved: an end-most keeper candidate gets no side from position."""
    specs = [_at(f"R{i}", 110 + 180 * i, RED) for i in range(4)] + [_at(f"B{i}", 200 + 180 * i, BLUE) for i in range(4)]
    for s in specs[4:]:
        s["start"] = 1
    return specs + keeper


def _g2(doc):
    return next(t for t in doc["tracks"] if t["clip"] == "c2" and t["track_id"] == "G2")["segments"][0]


def test_keeper_side_is_decided_once_per_kit():
    """Decision 2026-12-10 (`team.keeper_by_kit`): an undecided keeper candidate takes the side of the decided
    candidates of the same kit; without the rule, or in another kit, it stays UNKNOWN."""
    doc = _two_clips(_mixed([_at("G2", 10, GREEN, cls=1)]))
    g = _g2(doc)
    assert g["label"] == "GK_A" and g["reasons"] == [] and g["role_kit"]["side"] == "GK_A"
    assert g["role_kit"]["segments"] == 1 and g["role_position"]["GK_A"] == 0
    off = _two_clips(_mixed([_at("G2", 10, GREEN, cls=1)]), CFG.team)      # the default: off
    assert _g2(off)["label"] == "UNKNOWN" and _g2(off)["reasons"] == ["ROLE_POSITION_UNSURE"]
    assert _g2(off)["role_kit"] is None and off["model"] == doc["model"]
    other = _two_clips(_mixed([_at("G2", 10, PURPLE, cls=1)]))       # another kit: nothing to take
    assert _g2(other)["label"] == "UNKNOWN" and _g2(other)["role_kit"] is None
    # the validator: role_kit only on a keeper answer of that side, and only with the rule on
    bad = copy.deepcopy(doc)
    _g2(bad)["role_kit"]["side"] = "GK_B"
    with pytest.raises(ArtifactError, match="role_kit"):
        validate_teams(bad)
    bad = copy.deepcopy(doc)
    bad["team_config"]["keeper_by_kit"] = False
    with pytest.raises(ArtifactError, match="role_kit"):
        validate_teams(bad)
    bad = copy.deepcopy(doc)
    r0 = next(t for t in bad["tracks"] if t["track_id"] == "R0")["segments"][0]
    r0["role_kit"] = {"side": "GK_A", "segments": 1, "distance": 0.0}
    with pytest.raises(ArtifactError, match="role_kit"):
        validate_teams(bad)


def test_keeper_by_kit_fails_closed():
    # own position votes for the other side: no side is taken (blues nearer on the right-hand end = GK_B votes
    # would decide alone, so use a keeper the votes decide for B and check it is never overruled by the kit)
    doc = _two_clips(_sides(1110)[:8] + [_at("G2", 1110, GREEN, cls=1)])
    assert _g2(doc)["label"] == "GK_B" and _g2(doc)["role_kit"] is None
    # two candidates in the same kit in view at once, one decided: the other takes nothing
    both = _sides(10) + [_at("G2", 560, GREEN, cls=1)]
    tracks, det, imgs = clip(both)
    model, rows = classify(segments_of_clip("c1", tracks, det, imgs, CFG.appearance, KIT_ON), KIT_ON,
                           CFG.output.score_decimals, crowd_stretches("c1", tracks), CFG.appearance.hue_bins)
    lab = {t["track_id"]: t["segments"][0] for t in rows}
    assert lab["G"]["label"] == "GK_A" and lab["G2"]["label"] == "UNKNOWN" and lab["G2"]["role_kit"] is None


def test_role_labels_by_schema_version():
    doc, _ = run(_sides(10))
    g = next(t for t in doc["tracks"] if t["track_id"] == "G")["segments"][0]
    assert doc["schema_version"] == "1.15.0" and g["label"] == "GK_A"
    bad = copy.deepcopy(doc)
    next(t for t in bad["tracks"] if t["track_id"] == "G")["segments"][0]["label"] = "GOALKEEPER"
    with pytest.raises(ArtifactError, match="bad label"):
        validate_teams(bad)                 # 1.2.0 no longer writes a keeper without a side
    bad = copy.deepcopy(doc)
    next(t for t in bad["tracks"] if t["track_id"] == "G")["segments"][0]["label"] = "GK_B"
    with pytest.raises(ArtifactError, match="without the position votes"):
        validate_teams(bad)
    old = copy.deepcopy(doc)                # a 1.1.0 document keeps its own labels and keys
    old["schema_version"] = "1.1.0"
    for t in old["tracks"]:
        for sg in t["segments"]:
            del sg["role_position"], sg["identity"], sg["partial_evidence_frames"], sg["role_kit"], sg["short_evidence"], sg["start_fill"], sg["crowd"], sg["kit_looks"]
    del old["model"]["kit_looks"], old["near_ball"]
    next(t for t in old["tracks"] if t["track_id"] == "G")["segments"][0]["label"] = "GOALKEEPER"
    validate_teams(old)
    next(t for t in old["tracks"] if t["track_id"] == "G")["segments"][0]["label"] = "GK_A"
    with pytest.raises(ArtifactError, match="bad label"):
        validate_teams(old)


def test_overlapping_clusters_abstain():
    """Match-level rule (decision 2026-11-22): separation must exceed team.min_separation_radius_ratio x the larger
    cluster radius. Numbers: TRAIN_M001 (0.4385 vs radius 0.4497) abstains; the DEV matches (0.80-0.98 vs <= 0.45)
    do not."""
    t = CFG.team
    assert t.min_separation_radius_ratio == 1.0
    assert model_verdict(0.4385, (0.4446, 0.4497), (207, 370), t) == "CLUSTERS_OVERLAP"
    assert model_verdict(0.8015, (0.4384, 0.3431), (8, 11), t) is None
    assert model_verdict(0.4497, (0.4497, 0.1), (5, 5), t) == "CLUSTERS_OVERLAP"     # equal is not enough
    assert model_verdict(0.25, (0.1, 0.1), (5, 5), t) == "CLUSTERS_NOT_SEPARATED"
    assert model_verdict(0.9, (0.3, 0.3), (5, 2), t) == "CLUSTER_TOO_SMALL"
    assert model_verdict(0.4385, (0.4446, 0.4497), (207, 370),
                         dataclasses.replace(t, min_separation_radius_ratio=0.9)) is None
