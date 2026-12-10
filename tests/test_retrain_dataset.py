"""tools/retrain_dataset.py: freezing the reviewed Game 2 labels and laying out the training dataset."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from tools import detector_train as dt
from tools import retrain_dataset as rd
from tools import retrain_frames as rf

CFG = rf.load_config()
CLIP = next(iter(CFG.clips()))
CLASSES = ["player", "goalkeeper", "referee", "ball"]
CATS = dt.load_config()["categories"]


def exported(name="a.jpg", clip=CLIP):
    return {"name": name, "clip": clip, "frame": 5, "sha256": "s" * 64, "width": 1920, "height": 1080,
            "buckets": ["flight"], "state": "VISIBLE",
            "boxes": [{"class": "referee", "box": [100, 100, 150, 250]}, {"class": "ball", "box": [500, 500, 512, 512]}]}


def listed(**kw):
    base = dict(id="i1", in_dataset=True, metadata={"image_sha256": "s" * 64}, width=1920, height=1080)
    return SimpleNamespace(**{**base, **kw})


def raw(*boxes):
    return {"annotation": {"boxes": [{"label": c, "x": x, "y": y, "width": w, "height": h} for c, x, y, w, h in boxes]}}


def test_reviewed_frame_takes_the_projects_boxes():
    out = rd.reviewed_frame(exported(), listed(), raw(("player", 125, 175, 50, 150), ("ball", 506, 506, 12, 12)), CLASSES)
    assert [b["class"] for b in out["boxes"]] == ["player", "ball"]            # the referee was corrected to player
    assert out["boxes"][0]["box"] == [100.0, 100.0, 150.0, 250.0] and out["clip"] == CLIP


@pytest.mark.parametrize("lst,rw", [
    (None, raw(("player", 125, 175, 50, 150))),                                 # not in the project
    (listed(in_dataset=False), raw(("player", 125, 175, 50, 150))),            # not approved
    (listed(metadata={"image_sha256": "x" * 64}), raw(("player", 125, 175, 50, 150))),   # another picture
    (listed(), raw()),                                                          # no boxes
    (listed(), raw(("spectator", 125, 175, 50, 150))),                          # unknown class
    (listed(), raw(("player", 1915, 175, 50, 150))),                            # outside the picture
])
def test_reviewed_frame_refuses(lst, rw):
    with pytest.raises(ValueError):
        rd.reviewed_frame(exported(), lst, rw, CLASSES)


def test_review_changes_counts():
    e = exported()
    g = rd.reviewed_frame(e, listed(), raw(("player", 125, 175, 50, 150), ("ball", 520, 506, 12, 12)), CLASSES)
    ch = rd.review_changes([e], [g], "ball")
    assert ch["frames_changed"] == 1 and ch["ball_moved"] == 1 and ch["ball_removed"] == 0
    assert ch["boxes_before"] == {"referee": 1, "ball": 1} and ch["boxes_after"] == {"player": 1, "ball": 1}
    g2 = rd.reviewed_frame(e, listed(), raw(("referee", 125, 175, 50, 150), ("ball", 506, 506, 12, 12)), CLASSES)
    assert rd.review_changes([e], [g2], "ball")["frames_changed"] == 0


def v3(name, split, **kw):
    return {"name": name, "split": split, "annotated": True, "error": None, "width": 1280, "height": 720, "id": name,
            "boxes": [{"class": "player", "box": [10, 10, 30, 60]}], **kw}


def test_plan_puts_game2_in_train_only_and_leaves_valid_alone():
    g = rd.reviewed_frame(exported(), listed(), raw(("player", 125, 175, 50, 150)), CLASSES)
    p = rd.plan([v3("t.jpg", "train"), v3("v.jpg", "valid"), v3("x.jpg", "test")], [g], CFG.clips(),
                {"train": 1, "valid": 1, "test": 1})
    assert [f["file_name"] for f in p["train"]] == ["t.jpg", "a.jpg"]
    assert [f["file_name"] for f in p["valid"]] == ["v.jpg"] and [f["file_name"] for f in p["test"]] == ["x.jpg"]


def test_plan_refuses_other_clips_wrong_counts_and_duplicates():
    frames = [v3("t.jpg", "train"), v3("v.jpg", "valid"), v3("x.jpg", "test")]
    ok = {"train": 1, "valid": 1, "test": 1}
    for clip in ("FRESH_21_G2_1956_random", "FRESH_30_G2_1364_random"):        # VALIDATION and MEASURE clips
        with pytest.raises(SystemExit):
            rd.plan(frames, [{**exported(clip=clip)}], CFG.clips(), ok)
    with pytest.raises(SystemExit):
        rd.plan(frames, [], CFG.clips(), {"train": 2, "valid": 1, "test": 1})
    with pytest.raises(SystemExit):
        rd.plan(frames, [exported(name="t.jpg")], CFG.clips(), ok)
    with pytest.raises(SystemExit):
        rd.plan([v3("t.jpg", "train", annotated=False)] + frames[1:], [], CFG.clips(), ok)


def test_coco_layout_passes_the_trainers_check(tmp_path):
    g = rd.reviewed_frame(exported(), listed(), raw(("player", 125, 175, 50, 150), ("ball", 506, 506, 12, 12)), CLASSES)
    p = rd.plan([v3("t.jpg", "train"), v3("v.jpg", "valid"), v3("x.jpg", "test")], [g], CFG.clips(),
                {"train": 1, "valid": 1, "test": 1})
    for split, frames in p.items():
        (tmp_path / split).mkdir()
        for f in frames:
            (tmp_path / split / f["file_name"]).write_bytes(b"x")
        (tmp_path / split / dt.ANNOTATIONS).write_text(json.dumps(rd.coco(frames, CATS)))
    counts = dt.check_dataset(tmp_path, CATS)
    assert counts["train"]["images"] == 2 and counts["train"]["boxes"] == {"ball": 1, "goalkeeper": 0, "player": 2, "referee": 0}
    doc = json.loads((tmp_path / "train" / dt.ANNOTATIONS).read_text())
    ball = next(a for a in doc["annotations"] if a["category_id"] == 1)
    assert ball["bbox"] == [500.0, 500.0, 12.0, 12.0]


def test_ball_disagreement_is_left_out_but_a_tighter_box_on_the_same_ball_is_kept():
    import yaml
    sc = yaml.safe_load((rd.REPO / "config" / "ball_score.yaml").read_text())
    e = exported()                                                       # label ball at 500..512
    rev = lambda *boxes: rd.reviewed_frame(e, listed(), raw(("player", 125, 175, 50, 150), *boxes), CLASSES)   # noqa: E731
    why = lambda g, ex=e: rd.ball_disagreement(ex, g, "ball", sc)        # noqa: E731
    assert why(rev(("ball", 506, 506, 12, 12))) is None
    assert why(rev(("ball", 507, 505, 8, 8))) is None                    # tightened, same ball
    assert why(rev()) == "ball box removed"
    assert why(rev(("ball", 900, 300, 12, 12))) == "ball box at a different place"
    assert why(rev(("ball", 506, 506, 12, 12), ("ball", 900, 300, 12, 12))) == "more than one ball box"
    out = {**e, "boxes": e["boxes"][:1], "state": "OUT"}                 # the label has no visible ball
    assert why(rev(), out) is None
    assert why(rev(("ball", 900, 300, 12, 12)), out) == "ball box added where the label has no visible ball"


def test_version_only_plan_holds_the_version_frames_alone():
    """The control dataset (build --version-only): no reviewed frame is handed to plan()."""
    p = rd.plan([v3("t.jpg", "train"), v3("v.jpg", "valid"), v3("x.jpg", "test")], [], CFG.clips(),
                {"train": 1, "valid": 1, "test": 1})
    assert {s: [f["source"] for f in v] for s, v in p.items()} == {"train": ["version"], "valid": ["version"],
                                                                    "test": ["version"]}
    args = rd.main.__code__.co_consts
    assert "--version-only" in args
