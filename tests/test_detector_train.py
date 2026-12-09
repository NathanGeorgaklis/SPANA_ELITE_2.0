"""tools/detector_train.py and tools/modal_detector_plan.py: recipe, dataset check, checkpoint pick, Modal commands."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from spana.dataset.config import load_dataset_config
from tools import detector_train as dt
from tools import modal_detector_plan as mp

REPO = Path(__file__).resolve().parents[1]
CFG = dt.load_config()
CATS = CFG["categories"]


def write_cfg(tmp_path, **change):
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump({**yaml.safe_load(dt.DEFAULT_CONFIG.read_text()), **change}))
    return p


def test_recipe_matches_the_recorded_decisions_and_detector_v1():
    d = load_dataset_config(REPO / "config" / "roboflow.yaml")
    assert CFG["seed"] == 20261209                                      # DECISIONS 2026-12-09
    assert CFG["pick_metric"] == "val/ema_mAP_50"                       # best mAP50 on the valid split
    assert CATS == sorted(d.classes)
    v1 = json.loads((REPO / "models" / "rfdetr_v1.json").read_text())
    assert [""] + CATS == v1["output_classes"] and CFG["resolution"] == v1["resolution"] == d.detector.input_resolution
    assert CFG["variant"] == v1["variant"] and CFG["epochs"] == d.detector.epochs
    assert "MotionBlur" in CFG["augmentations"] and "HorizontalFlip" in CFG["augmentations"]


@pytest.mark.parametrize("change", [{"extra": 1}, {"schema": "other"}, {"batch_size": "auto"}, {"seed": 1.5},
                                    {"augmentations": {"HueSaturationValue": {"p": 0.5}}},
                                    {"augmentations": {"MotionBlur": 0.3}}, {"categories": ["player", "ball"]},
                                    {"pick_metric": "train/loss"}, {"lr": 2}])
def test_recipe_fails_closed(tmp_path, change):
    with pytest.raises(SystemExit):
        dt.load_config(write_cfg(tmp_path, **change))


def test_train_kwargs_are_the_recipe_with_every_epoch_kept():
    kw = dt.train_kwargs(CFG, "/d", "/r", None)
    assert (kw["seed"], kw["resolution"], kw["batch_size"] * kw["grad_accum_steps"]) == (20261209, 1280, 16)
    assert kw["checkpoint_interval"] == 1 and kw["aug_config"] == CFG["augmentations"] and "resume" not in kw
    assert dt.train_kwargs(CFG, "/d", "/r", "/r/checkpoint_7.ckpt")["resume"] == "/r/checkpoint_7.ckpt"


def test_newest_checkpoint_is_by_epoch_number(tmp_path):
    assert dt.newest_checkpoint(tmp_path) is None
    for n in ("checkpoint_2.ckpt", "checkpoint_10.ckpt", "checkpoint_9.ckpt", "checkpoint_best_total.pth"):
        (tmp_path / n).write_bytes(b"")
    assert dt.newest_checkpoint(tmp_path).name == "checkpoint_10.ckpt"


def dataset(root: Path, *, cats=None, drop_file=False, box=(10, 10, 20, 40), same_name=False):
    names = cats if cats is not None else CATS
    for split in dt.SPLITS:
        (root / split).mkdir(parents=True)
        fn = "a.jpg" if same_name else f"{split}.jpg"
        if not (drop_file and split == "valid"):
            (root / split / fn).write_bytes(b"x")
        doc = {"categories": [{"id": 0, "name": "spana"}] + [{"id": i + 1, "name": n} for i, n in enumerate(names)],
               "images": [{"id": 1, "file_name": fn, "width": 1280, "height": 720}],
               "annotations": [{"id": 1, "image_id": 1, "category_id": 3, "bbox": list(box)}]}
        (root / split / dt.ANNOTATIONS).write_text(json.dumps(doc))
    return root


def test_dataset_check_counts(tmp_path):
    out = dt.check_dataset(dataset(tmp_path / "d"), CATS)
    assert out["train"]["images"] == 1 and out["valid"]["boxes"]["player"] == 1
    assert len(out["test"]["annotations_sha256"]) == 64


@pytest.mark.parametrize("kw", [{"cats": ["ball", "player"]}, {"cats": ["player", "goalkeeper", "referee", "ball"]},
                                {"drop_file": True}, {"box": (1270, 10, 40, 40)}, {"box": (10, 10, 0, 40)},
                                {"same_name": True}])
def test_dataset_check_refuses(tmp_path, kw):
    with pytest.raises(SystemExit):
        dt.check_dataset(dataset(tmp_path / "d", **kw), CATS)


def test_dataset_check_needs_all_three_splits(tmp_path):
    root = dataset(tmp_path / "d")
    (root / "test" / dt.ANNOTATIONS).unlink()
    with pytest.raises(SystemExit):
        dt.check_dataset(root, CATS)


def test_pick_is_the_highest_map50_earlier_epoch_on_a_tie(tmp_path):
    m = tmp_path / "metrics.csv"
    m.write_text("epoch,step,train/loss,val/ema_mAP_50,val/ema_mAP_50_95\n"
                 "0,10,,0.50,0.30\n0,10,3.1,,\n1,20,,0.71,0.40\n1,20,2.0,,\n2,30,,0.71,0.45\n3,40,,0.60,0.50\n")
    table = dt.epoch_table(m, CFG["pick_metric"])
    assert table == [(0, 0.5), (1, 0.71), (2, 0.71), (3, 0.6)]
    assert dt.pick_epoch(table) == (1, 0.71)                           # not epoch 3, the best by mAP50:95
    with pytest.raises(SystemExit):
        dt.epoch_table(m, "val/other")


def test_a_repeated_epoch_of_a_continued_run_counts_once(tmp_path):
    m = tmp_path / "metrics.csv"
    m.write_text("epoch,val/ema_mAP_50\n0,0.5\n1,0.9\n1,0.6\n2,0.7\n")
    assert dt.pick_epoch(dt.epoch_table(m, "val/ema_mAP_50")) == (2, 0.7)


def test_ema_weights_are_taken_from_the_epoch_checkpoint():
    ckpt = {"callbacks": {dt.EMA_CALLBACK: {dt.EMA_STATE: {"n_averaged": 5, "module.model.a.weight": 1, "module.model.b": 2}}}}
    assert dt.ema_weights(ckpt) == {"a.weight": 1, "b": 2}
    for bad in ({"callbacks": {}}, {"callbacks": {dt.EMA_CALLBACK: {dt.EMA_STATE: {"n_averaged": 5}}}}):
        with pytest.raises(SystemExit):
            dt.ema_weights(bad)


MODAL_CFG = REPO / "config" / "modal_detector.yaml"


def test_modal_config_loads_with_the_recipes_library_version():
    cfg = mp.load_modal_config(MODAL_CFG)
    assert f"rfdetr[train,augment]=={CFG['rfdetr_version']}" in cfg["packages"]
    lock = (REPO / "requirements-local-detector.lock.txt").read_text().lower().split()
    assert all(p.lower() in lock for p in cfg["packages"] if not p.startswith("rfdetr["))     # same pins as local inference


@pytest.mark.parametrize("change", [{"extra": 1}, {"schema": "other"}, {"timeout_minutes": 2000},
                                    {"packages": ["torch"]}])
def test_modal_config_fails_closed(tmp_path, change):
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump({**yaml.safe_load(MODAL_CFG.read_text()), **change}))
    with pytest.raises(SystemExit):
        mp.load_modal_config(p)


def test_modal_commands_stay_in_the_volume_and_run_on_cuda():
    argv = mp.train_argv("/vol", "datasets/g2", "runs/r1", "/root/config/detector_train.yaml")
    assert argv[:4] == ["python", "-m", "tools.detector_train", "train"]
    assert argv[argv.index("--dataset") + 1] == "/vol/datasets/g2" and argv[argv.index("--device") + 1] == "cuda"
    assert "--prune" in mp.pick_argv("/vol", "runs/r1", "weights/r1.pth", "c.yaml", True)
    assert "--prune" not in mp.pick_argv("/vol", "runs/r1", "weights/r1.pth", "c.yaml", False)
    for bad in ("/etc", "../x", ""):
        with pytest.raises(ValueError):
            mp.train_argv("/vol", bad, "runs/r", "c.yaml")
        with pytest.raises(ValueError):
            mp.pick_argv("/vol", "runs/r", bad, "c.yaml", False)
