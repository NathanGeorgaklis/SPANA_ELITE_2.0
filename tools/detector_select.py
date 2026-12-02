"""Select the reviewed mined pictures that become frames of the next detector dataset version (TRAIN footage only).

Input: mining runs of `tools.detector_mine` that have been reviewed and checked (`review-apply`): each run directory
holds `<match>.mine.json` (objects, pictures, video) and `<match>.pictures.csv` (the reviewer's answer per picture).
Output: `selection.json`, one entry per frame to export, and a table of what was selected per split and bucket.

Rules, all from config/detector_select.yaml:
- pictures whose answer is in `excluded_choices` are never selected;
- at most `per_object_max` pictures per object and bucket, spread evenly over the object's pictures;
- at most `caps` frames per split and bucket; objects alternate between matches (smallest first for the buckets in
  `smallest_first`), every object gives its first picture before any gives a second.
A frame marked by several objects is one frame carrying all their marks. A frame that also holds an excluded or
unselected-but-unsure mark (`unclear`) is left out: its ball label could not be trusted.

Nothing is read from a video, uploaded or labelled here. The split comes from preflight.split_matches; a match that
is not a licensed TRAIN match is refused.

    python -m tools.detector_select --run DIR [--run DIR ...] --out OUT_DIR
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import yaml

from spana.config import ConfigError, typed_from_dict
from spana.dataset.config import authorize, load_dataset_config

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO / "config" / "detector_select.yaml"
CONFIG_VERSION = "1.6.0"
SCHEMA = ("spana.detector_selection", "1.0.0")
UNSURE = "unclear"


@dataclass(frozen=True)
class SelectConfig:
    schema_version: str
    excluded_choices: Tuple[str, ...]
    per_object_max: Tuple[str, ...]
    caps: Tuple[str, ...]
    smallest_first: Tuple[str, ...]
    mark_radius_factor: float
    mark_radius_min_px: float
    tag_version: str
    tag_mark_prefix: str
    tag_hint_ball: str
    tag_no_ball_box: str
    tag_prelabel: str
    tag_spare_ball: str
    signoff_phrase: str
    tag_fix_position: str
    tag_fix_ambiguous: str
    tag_fix_check: str
    fix_choices: Tuple[str, ...]
    sibling_window_s: float
    duplicate_same_ball_px: float
    batch_prefix: str

    def _table(self, entries: Sequence[str], what: str) -> Dict[str, int]:
        out = {}
        for e in entries:
            k, sep, v = e.partition("=")
            if not sep or not v.strip().isdigit() or k.strip() in out:
                raise ConfigError(f"detector_select.{what}: {e!r} is not a unique 'name = whole number'")
            out[k.strip()] = int(v)
        return out

    def object_max(self, bucket: str) -> int:
        t = self._table(self.per_object_max, "per_object_max")
        return t.get(bucket, t["default"])

    def cap(self, split: str, bucket: str) -> int:
        t = self._table(self.caps, "caps")
        return t.get(f"{split}:{bucket}", t.get(f"{split}:default", 0))


def load_config(path=DEFAULT_CONFIG) -> SelectConfig:
    cfg = typed_from_dict(SelectConfig, yaml.safe_load(Path(path).read_text()), "detector_select")
    if cfg.schema_version != CONFIG_VERSION:
        raise ConfigError(f"detector_select schema_version {cfg.schema_version!r} != {CONFIG_VERSION!r}")
    if "default" not in cfg._table(cfg.per_object_max, "per_object_max"):
        raise ConfigError("detector_select.per_object_max needs a `default`")
    cfg._table(cfg.caps, "caps")
    tags = (cfg.tag_version, cfg.tag_mark_prefix, cfg.tag_hint_ball, cfg.tag_no_ball_box, cfg.tag_prelabel,
            cfg.tag_spare_ball, cfg.signoff_phrase, cfg.tag_fix_position, cfg.tag_fix_ambiguous, cfg.tag_fix_check)
    if cfg.mark_radius_factor <= 0 or cfg.mark_radius_min_px <= 0 or not cfg.batch_prefix.strip() or any(
            not t.strip() or t.startswith(("match:", "split:")) for t in tags):
        raise ConfigError("detector_select: mark radius must be positive; tags non-empty and not match: / split: tags")
    return cfg


def load_run(run: Path) -> Tuple[dict, List[dict]]:
    """A reviewed mining run: its report and one row per reviewed picture, joined to the picture's mark."""
    reports = sorted(run.glob("*.mine.json"))
    if len(reports) != 1:
        raise SystemExit(f"{run}: expected exactly one *.mine.json, found {len(reports)}")
    report = json.loads(reports[0].read_text())
    pictures = run / f"{report['match_id']}.pictures.csv"
    if not pictures.is_file():
        raise SystemExit(f"{run}: no {pictures.name}; run `tools.detector_mine review-apply` on this run first")
    marks = {(o["object"], f["frame"]): (o, f) for o in report["objects"] for f in o["frames"]}
    rows = []
    with pictures.open(newline="") as fh:
        for r in csv.DictReader(fh):
            key = (int(r["object"]), int(r["frame"]))
            if r["match_id"] != report["match_id"] or key not in marks:
                raise SystemExit(f"{pictures}: object {r['object']} frame {r['frame']} is not a picture of this run")
            o, f = marks[key]
            rows.append({"object": key[0], "frame": key[1], "kind": o["kind"], "choice": r["choice"],
                         "center": f["center"], "diameter": f["w_px"], "hint": bool(f.get("hint"))})
    return report, rows


def spread(items: list, n: int) -> list:
    """`n` of `items`, evenly spread, first and last included when n >= 2."""
    if len(items) <= n:
        return list(items)
    if n == 1:
        return [items[len(items) // 2]]
    return [items[round(i * (len(items) - 1) / (n - 1))] for i in range(n)]


def select(runs: List[Tuple[str, dict, List[dict]]], split_of: Dict[str, str], cfg: SelectConfig) -> dict:
    """`runs`: (run name, report, picture rows). Returns the selection document (without provenance)."""
    by_bucket: Dict[Tuple[str, str], List[dict]] = {}
    unsure = set()
    for name, report, rows in runs:
        match, source = report["match_id"], report["video"]["sha256"]
        groups: Dict[Tuple[int, str], List[dict]] = {}
        for r in rows:
            if r["choice"] == UNSURE:
                unsure.add((match, source, r["frame"]))
            if r["choice"] not in cfg.excluded_choices:
                groups.setdefault((r["object"], r["choice"]), []).append(r)
        for (obj, bucket), pics in sorted(groups.items()):
            pics = spread(sorted(pics, key=lambda r: r["frame"]), cfg.object_max(bucket))
            by_bucket.setdefault((split_of[match], bucket), []).append(
                {"match_id": match, "source": source, "run": name, "object": obj, "bucket": bucket, "pictures": pics,
                 "size": min(p["diameter"] for p in pics)})
    frames: Dict[Tuple[str, str, int], dict] = {}
    counts: Dict[str, dict] = {}
    for (split, bucket), objects in sorted(by_bucket.items()):
        cap = cfg.cap(split, bucket)
        per_match: Dict[str, List[dict]] = {}
        for o in sorted(objects, key=lambda o: ((o["size"] if bucket in cfg.smallest_first else 0), o["run"], o["object"])):
            per_match.setdefault(o["match_id"], []).append(o)
        order = [o for rank in range(max(map(len, per_match.values()))) for m in sorted(per_match)
                 for o in per_match[m][rank:rank + 1]]                       # alternate between matches
        taken = set()
        for depth in range(max(len(o["pictures"]) for o in order)):          # every object's 1st picture, then 2nd ...
            for o in order:
                if depth >= len(o["pictures"]) or len(taken) >= cap:
                    continue
                p = o["pictures"][depth]
                key = (o["match_id"], o["source"], p["frame"])
                if key in unsure:
                    continue
                f = frames.setdefault(key, {"match_id": o["match_id"], "split": split, "source_sha256": o["source"],
                                            "frame": p["frame"], "marks": []})
                f["marks"].append({"bucket": bucket, "run": o["run"], "object": o["object"], "kind": p["kind"],
                                   "center": p["center"], "diameter": p["diameter"], "hint": p["hint"]})
                taken.add(key)
        counts.setdefault(split, {})[bucket] = {
            "selected_frames": len(taken), "cap": cap, "objects": len(objects),
            "objects_used": len({(o["run"], o["object"]) for o in order
                                 for p in o["pictures"] if (o["match_id"], o["source"], p["frame"]) in taken}),
            "pictures_reviewed": sum(r["choice"] == bucket for _, rep, rows in runs
                                     if split_of[rep["match_id"]] == split for r in rows)}
    out = sorted(frames.values(), key=lambda f: (f["match_id"], f["source_sha256"], f["frame"]))
    for f in out:
        f["name"] = f"{f['match_id']}_m{f['source_sha256'][:8]}_f{f['frame']:07d}.jpg"
        f["marks"].sort(key=lambda m: (m["run"], m["object"]))
    return {"schema": SCHEMA[0], "schema_version": SCHEMA[1], "frames": out, "counts": counts,
            "frames_per_split": {s: sum(f["split"] == s for f in out) for s in sorted({f["split"] for f in out})}}


def table(doc: dict) -> str:
    lines = ["| split | bucket | reviewed pictures | objects | objects used | frames selected | cap |", "|---|---|---|---|---|---|---|"]
    for split, buckets in sorted(doc["counts"].items()):
        for bucket, c in sorted(buckets.items()):
            lines.append(f"| {split} | {bucket} | {c['pictures_reviewed']} | {c['objects']} | {c['objects_used']} | "
                         f"{c['selected_frames']} | {c['cap']} |")
    per = ", ".join(f"{s} {n}" for s, n in doc["frames_per_split"].items())
    return "\n".join(lines + [f"\n{len(doc['frames'])} frames to export ({per}). A frame marked by two objects counts once."])


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", action="append", required=True, help="a reviewed mining run directory (repeatable)")
    p.add_argument("--out", required=True)
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--dataset-config", default=str(REPO / "config" / "roboflow.yaml"))
    a = p.parse_args(argv)
    cfg, dcfg = load_config(a.config), load_dataset_config(a.dataset_config)
    split_of = dcfg.preflight.expected()
    runs = []
    for d in a.run:
        report, rows = load_run(Path(d).expanduser())
        match = report["match_id"]
        authorize(dcfg, match, "train", third_party=False)                   # refuses DEV / EVAL / unlisted matches
        if match not in split_of:
            raise SystemExit(f"refusing: {match} has no split in preflight.split_matches")
        runs.append((f"{Path(d).expanduser().resolve().parent.name}/{Path(d).name}", report, rows))
    doc = select(runs, split_of, cfg)
    doc["provenance"] = {"tool": "tools.detector_select", "config": yaml.safe_load(Path(a.config).read_text()),
                         "runs": [{"run": n, "match_id": r["match_id"], "video": r["video"], "pictures": len(rows)}
                                  for n, r, rows in runs]}
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "selection.json"
    if dest.exists():
        raise SystemExit(f"refusing to overwrite {dest}")
    dest.write_text(json.dumps(doc, indent=1, sort_keys=True))
    print(table(doc))
    print(f"selection: {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
