"""Local model record for another training of the football detector, and its agreement with the hosted model.

A retrained detector (same architecture, same class list) runs on this machine through `detect --backend local` once
it has a model record like `models/rfdetr_v1.json`. This tool writes that record from the files, and then checks
that the local model gives the hosted model's boxes before any result is read from it. No tuning, nothing sent
anywhere: `agree` reads cached hosted predictions and the cached project images only.

    # 1. after downloading the checkpoint and exporting it (tools/export_rfdetr_onnx.py)
    python -m tools.local_model_record write --like models/rfdetr_v1.json --out models/rfdetr_v2a.json \
        --weights models/rfdetr_v2a/weights.pt --onnx models/rfdetr_v2a/rfdetr-medium-1280.onnx \
        --name "..." --source "roboflow:<workspace>/<model> (training <id>, dataset version N)" \
        --version <model> --validation "<where the agreement check is recorded>"
    # 2. local against hosted, on the frames tools.detector_eval already scored the hosted model on
    python -m tools.local_model_record agree --model-record models/rfdetr_v2a.json \
        --pred runs/detector_v1/<workspace>_<model>/predictions.json --runtime torch --device mps --out AGREE.json

`write` takes the architecture (variant, classes, resolution, output order) and the licence from `--like` and the
sha256 of the two files from the files themselves; it never overwrites a record.
`agree` is a report, not a gate. At detector.confidence, each hosted box is looked for among the local boxes of the
same class at detector_eval.match_iou (both from the dataset config: no threshold of its own). It refuses hosted
predictions of another model than the record's `version`, and a frame whose cached image is missing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import cv2

from spana.artifacts import write_json_atomic
from spana.dataset import det_metrics as dm
from spana.dataset.config import PolicyError, load_dataset_config
from spana.dataset.prep import evenly_spaced
from spana.detection.rfdetr_local import LocalModelError, LocalModelRecord, LocalRFDETRDetector, make_runner

REPO = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO / "config" / "roboflow.yaml"
_FROM_LIKE = ("licence", "variant", "num_classes", "resolution", "output_classes")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_record(like: Path, out: Path, weights: Path, onnx: Path, name: str, source: str, version: str,
                 validation: str, output_classes: Optional[Sequence[str]] = None) -> dict:
    """The record written to `out`. Fails closed: existing record, missing file, file outside the record's folder,
    the same files as `like`, empty text. `output_classes` (model output index -> class name, "" = unused) replaces
    the order of `like` for a training whose head is ordered differently; it must name the same classes."""
    if out.exists():
        raise LocalModelError(f"{out} exists; a model record is never overwritten")
    base = LocalModelRecord.load(like)
    for label, text in (("name", name), ("source", source), ("version", version), ("validation", validation)):
        if not text.strip():
            raise LocalModelError(f"--{label} must not be empty")
    if version == base.version:
        raise LocalModelError(f"--version {version!r} is the version of {like}; a new record names another model")
    rel, sha = {}, {}
    for label, f in (("weights", weights), ("onnx", onnx)):
        if not f.is_file():
            raise LocalModelError(f"{label} file not found: {f}")
        try:
            rel[label] = f.resolve().relative_to(out.parent.resolve()).as_posix()
        except ValueError:
            raise LocalModelError(f"{label} file {f} must lie under {out.parent} (paths are relative to the record)") \
                from None
        sha[label] = _sha256(f)
    same = [label for label, old in (("weights", base.weights_sha256), ("onnx", base.onnx_sha256)) if sha[label] == old]
    if same:
        raise LocalModelError(f"{' and '.join(same)}: same sha256 as in {like}; these are that model's files")
    if output_classes is not None and sorted(output_classes) != sorted(base.output_classes):
        raise LocalModelError(f"--output-classes {list(output_classes)} must name the classes of {like} "
                              f"{list(base.output_classes)} once each, with one unused slot")
    data = {"name": name, "source": source, "version": version,
            **{k: (list(getattr(base, k)) if k == "output_classes" else getattr(base, k)) for k in _FROM_LIKE},
            **({} if output_classes is None else {"output_classes": list(output_classes)}),
            "weights_path": rel["weights"], "weights_sha256": sha["weights"],
            "onnx_path": rel["onnx"], "onnx_sha256": sha["onnx"], "validation": validation}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    try:
        LocalModelRecord.load(tmp)                      # the backend's own checks, before the record exists
    except LocalModelError:
        tmp.unlink()
        raise
    tmp.replace(out)
    return data


def _median(values: List[float]) -> Optional[float]:
    return round(statistics.median(values), 4) if values else None


def agreement(hosted_frames: List[dict], local_frames: List[dict], classes: Sequence[str], confidence: float,
              match_iou: float) -> dict:
    """Hosted boxes >= confidence looked for among ALL local boxes of the same class (and the reverse).
    Frames pair by position; each entry {"name", "pred": [{"class", "box", "score"}]}."""
    def one_way(a_frames, b_frames):
        per = {c: {"boxes": 0, "matched": 0} for c in classes}
        ious, diffs = [], []
        for fa, fb in zip(a_frames, b_frames):
            want = [p for p in fa["pred"] if p["score"] >= confidence]
            for c in classes:
                matched, _ = dm.match_class(want, fb["pred"], c, match_iou)
                mine = [p for p in want if p["class"] == c]
                per[c]["boxes"] += len(mine)
                for p, m in zip(mine, matched):
                    if m is not None:
                        per[c]["matched"] += 1
                        ious.append(dm.iou(p["box"], fb["pred"][m]["box"]))
                        diffs.append(abs(p["score"] - fb["pred"][m]["score"]))
        n, k = sum(v["boxes"] for v in per.values()), sum(v["matched"] for v in per.values())
        return {"boxes": n, "matched": k, "share": round(k / n, 4) if n else None, "median_iou": _median(ious),
                "median_score_difference": _median(diffs), "by_class": per}
    return {"frames": len(hosted_frames), "confidence": confidence, "match_iou": match_iou,
            "hosted_found_by_local": one_way(hosted_frames, local_frames),
            "local_found_by_hosted": one_way(local_frames, hosted_frames)}


def run_local(frames: List[dict], image_of: Callable[[dict], Path], detector) -> List[dict]:
    out = []
    for f in frames:
        path = image_of(f)
        img = cv2.imread(str(path), cv2.IMREAD_COLOR) if path.is_file() else None
        if img is None:
            raise LocalModelError(f"cached image missing or unreadable for {f['name']}: {path} "
                                  f"(run tools.detector_eval for the hosted model first)")
        out.append({"name": f["name"], "id": f["id"],
                    "pred": [{"class": detector.class_names[d.class_id], "box": [round(v, 2) for v in d.box],
                              "score": round(d.score, 4)} for d in detector.detect(img)]})
    return out


def cmd_write(a: argparse.Namespace) -> int:
    data = write_record(Path(a.like), Path(a.out), Path(a.weights), Path(a.onnx), a.name, a.source, a.version,
                        a.validation, None if a.output_classes is None else a.output_classes.split(","))
    print(json.dumps(data, indent=2))
    print(f"record: {a.out}")
    return 0


def cmd_agree(a: argparse.Namespace, runner_factory=make_runner) -> int:
    out = Path(a.out)
    if out.exists():
        raise LocalModelError(f"{out} exists; reports are never overwritten")
    cfg = load_dataset_config(a.dataset_config)
    rec = LocalModelRecord.load(a.model_record)
    cached = json.loads(Path(a.pred).read_text(encoding="utf-8"))
    request, frames = cached["request"], cached["frames"]
    hosted_model = str(request["model_id"]).rsplit("/", 1)[-1]
    if hosted_model != rec.version:
        raise LocalModelError(f"hosted predictions are of {request['model_id']!r}, the record is {rec.version!r}: "
                              f"not the same model")
    if request["request_confidence"] > cfg.detector.confidence:
        raise LocalModelError("hosted predictions were requested above detector.confidence; nothing to compare")
    if a.limit is not None:
        if a.limit <= 0:
            raise LocalModelError("--limit must be positive")
        frames = evenly_spaced(frames, a.limit)
    cache_dir = Path(a.image_cache) if a.image_cache else REPO / cfg.paths.image_cache_dir
    detector = LocalRFDETRDetector(rec, runner_factory(rec, a.runtime, a.device), cfg.classes,
                                   request["request_confidence"])
    local = run_local(frames, lambda f: cache_dir / f"{f['id']}.jpg", detector)
    result = agreement(frames, local, cfg.classes, cfg.detector.confidence, cfg.detector_eval.match_iou)
    doc = {"kind": "spana.local_model_agreement", "model_record": {"path": str(a.model_record), "version": rec.version,
                                                                   "weights_sha256": rec.weights_sha256,
                                                                   "onnx_sha256": rec.onnx_sha256},
           "local": detector.model_id, "hosted_request": request, "frames_of": len(cached["frames"]),
           "result": result}
    write_json_atomic(out, doc)
    h, l = result["hosted_found_by_local"], result["local_found_by_hosted"]
    print(f"{rec.version}: {result['frames']} frames, confidence {result['confidence']}, IoU {result['match_iou']}")
    print(f"  hosted boxes found by the local model: {h['matched']} / {h['boxes']} = {h['share']}  "
          f"median IoU {h['median_iou']}  median score difference {h['median_score_difference']}")
    print(f"  local boxes found by the hosted model: {l['matched']} / {l['boxes']} = {l['share']}")
    for c, v in h["by_class"].items():
        print(f"    {c:12s} {v['matched']:5d} / {v['boxes']:5d}")
    print(f"report: {out}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write", help="write a model record for another training of the same architecture")
    w.add_argument("--like", required=True, help="existing record of the same architecture and class list")
    w.add_argument("--out", required=True)
    w.add_argument("--weights", required=True)
    w.add_argument("--onnx", required=True)
    for k in ("name", "source", "version", "validation"):
        w.add_argument(f"--{k}", required=True)
    w.add_argument("--output-classes", help="comma-separated class names in the model's OUTPUT order, the unused "
                                            "slot left empty (e.g. 'a,b,'); default: the order of --like")
    g = sub.add_parser("agree", help="local model against cached hosted predictions of the same model")
    g.add_argument("--model-record", required=True)
    g.add_argument("--pred", required=True, help="predictions.json cached by tools.detector_eval")
    g.add_argument("--runtime", required=True, choices=("torch", "onnx"))
    g.add_argument("--device", required=True, choices=("mps", "cpu"))
    g.add_argument("--dataset-config", default=str(DEFAULT_CONFIG))
    g.add_argument("--image-cache", help="default: paths.image_cache_dir of the dataset config")
    g.add_argument("--limit", type=int, help="only this many frames, evenly spaced (default: all)")
    g.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        return cmd_write(a) if a.cmd == "write" else cmd_agree(a)
    except (LocalModelError, PolicyError, KeyError, OSError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
