"""Pre-fill a players label pack (tools.label_pack) from a tracks document, so the labeller only corrects.

    python -m tools.label_prefill --pack PACK_DIR --tracks PIECE.tracks.json --out PREFILL.json --check CHECK.md

The pack itself stays raw frames only (truth before inference). The model output goes into a SEPARATE progress file
for tools/labeller.html ("Load progress"): one box per OBSERVED track row on every packed frame, with one label ID per
track id (numbered in order of first appearance in the pack). Nothing is marked done, nothing is frozen and the
annotator is empty: every frame must be checked and marked done by the labeller before export. The file records where
it came from (`prefill`: tracks sha256, schema, config sha256, the label ID -> track id map); the labeller keeps it
inside the progress state, so the frozen record says the labels were corrected from a pre-fill.

The check list names the moments to look at: where the tracker started a new track next to hidden players (it could
be one of them), where a track became IDENTITY_UNCERTAIN (it may have swapped), where a settled split continued a body
under a new id, and where a track ended inside the window. At each, the question is the same: does each box come out
as the same player who went in? Fix by changing the box's ID (same player = same ID on every frame).

Refuses: a pack that is not DEV or not a players pack, a tracks document of a different video (sha256), an existing
output file.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

from spana.artifacts import read_json, sha256_doc

PROGRESS = ("spana.labels_progress", "1.0.0")
PREFILL = ("spana.labels_prefill", "1.0.0")


def _check_inputs(manifest: dict, tracks: dict) -> None:
    if manifest.get("split") != "DEV":
        raise SystemExit(f"refusing split {manifest.get('split')!r}: only DEV packs may be pre-filled")
    if manifest.get("kind", "players") != "players":
        raise SystemExit(f"refusing a {manifest.get('kind')!r} pack: only players packs hold identity boxes")
    if tracks["video"]["sha256"] != manifest["clip"]["sha256"]:
        raise SystemExit("the tracks document is of a different video than the pack (sha256 differs)")


def _rows(tracks: dict) -> Dict[int, List[dict]]:
    return {fr["frame"]: fr["tracks"] for fr in tracks["frames"]}


def build_prefill(manifest: dict, tracks: dict) -> dict:
    """The labeller progress state: OBSERVED rows on the packed frames, one label ID per track id."""
    _check_inputs(manifest, tracks)
    rows = _rows(tracks)
    ids: Dict[str, int] = {}
    boxes: Dict[str, List[dict]] = {}
    for fr in manifest["frames"]:
        f = fr["index"]
        out = []
        for r in sorted(rows.get(f, ()), key=lambda r: r["track_id"]):
            if r["source"] != "OBSERVED":
                continue                      # a predicted / held box is the tracker's guess, not a seen person
            lid = ids.setdefault(r["track_id"], len(ids) + 1)
            x1, y1, x2, y2 = (round(float(v), 1) for v in r["box"])
            out.append({"id": lid, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "occluded": False, "ignore": False})
        boxes[str(f)] = out
    prov = tracks.get("provenance", {})
    return {"schema": PROGRESS[0], "schema_version": PROGRESS[1], "clip": manifest["clip"],
            "frame_step": manifest["frame_step"], "label_version": 1, "version_notes": [], "frozen": False,
            "annotator": "", "next_id": len(ids) + 1, "ids": sorted(ids.values()), "boxes": boxes, "done": {},
            "prefill": {"schema": PREFILL[0], "schema_version": PREFILL[1], "source": "tracks",
                        "tracks_sha256": sha256_doc(tracks), "tracks_schema_version": tracks.get("schema_version"),
                        "config_sha256": prov.get("config_sha256"), "windows": manifest.get("windows"),
                        "label_ids": {str(v): k for k, v in ids.items()},
                        "note": "corrected from the tracker's boxes; every frame checked and marked done by hand"}}


def check_list(manifest: dict, tracks: dict, state: dict) -> List[Tuple[int, str]]:
    """(frame, text) of every moment to check inside the pack's windows, in frame order."""
    lid = {v: int(k) for k, v in state["prefill"]["label_ids"].items()}
    packed = sorted(fr["index"] for fr in manifest["frames"])
    wins = [tuple(w) for w in manifest.get("windows") or [(packed[0], packed[-1] + 1)]]
    inside = lambda f: any(a <= f < b for a, b in wins)                  # noqa: E731
    def names(ts):
        """'ID 3 or ID 5' for tracks on packed frames; tracks never on a packed frame are counted, not named."""
        known = [f"ID {lid[t]}" for t in ts if t in lid]
        n = sum(1 for t in ts if t not in lid)
        if n:
            known.append(f"{n} track(s) not on any packed frame")
        return " or ".join(known)
    name = lambda t: f"ID {lid[t]}"                                       # noqa: E731
    rows = _rows(tracks)
    out: List[Tuple[int, str]] = []
    prev: Dict[str, dict] = {}
    for f in sorted(rows):
        if not inside(f):
            prev = {r["track_id"]: r for r in rows[f]}
            continue
        now = {r["track_id"]: r for r in rows[f]}
        for t, r in now.items():
            if t not in prev and t in lid and f > min(a for a, b in wins if a <= f < b):
                cand = r["possible_predecessors"]
                out.append((f, f"{name(t)} starts" + (f" (could be {names(cand)})" if cand else "")))
            elif t in prev and t in lid and prev[t]["identity"] == "CERTAIN" and r["identity"] != "CERTAIN" \
                    and r["identity_rivals"]:
                out.append((f, f"{name(t)} may have swapped with {names(r['identity_rivals'])}"))
        for t in prev:
            if t not in now and t in lid:
                out.append((f, f"{name(t)} ends"))
        prev = now
    return out


def check_markdown(manifest: dict, items: List[Tuple[int, str]]) -> str:
    """The moments grouped by the packed frame to open (the first packed frame at or after each event)."""
    packed = sorted(fr["index"] for fr in manifest["frames"])
    by: Dict[int, List[str]] = {}
    for f, text in items:
        k = next((i for i, x in enumerate(packed) if x >= f), len(packed) - 1)
        by.setdefault(k, []).append(text)
    lines = [f"# Check list: {manifest['clip']['name']}", "",
             "Pre-filled from the tracker: one ID per tracker track. On every packed frame: one box per visible "
             "person, and the same person keeps the same ID on every frame. Where the tracker started a new track "
             "for someone already labelled, change the box to that person's ID. Look hardest at the frames below: "
             "where two boxes merge and split, does each come out as the same person who went in?", "",
             "'starts' = the tracker started a new track (could be = it could not tell which earlier player it is); "
             "'ends' = a track stopped (the person may go on under another ID); 'may have swapped' = two tracks "
             "crossed and the tracker is unsure which is which.", ""]
    for k in sorted(by):
        lines.append(f"- packed frame {k + 1} of {len(packed)} (video frame {packed[k]}): " + "; ".join(by[k]))
    return "\n".join(lines) + "\n"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--pack", required=True)
    p.add_argument("--tracks", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--check", required=True)
    a = p.parse_args()
    for o in (a.out, a.check):
        if Path(o).exists():
            raise SystemExit(f"refusing to overwrite {o}")
    manifest = json.loads((Path(a.pack) / "manifest.json").read_text())
    tracks = read_json(a.tracks)
    state = build_prefill(manifest, tracks)
    items = check_list(manifest, tracks, state)
    Path(a.out).write_text(json.dumps(state, indent=1))
    Path(a.check).write_text(check_markdown(manifest, items))
    n = sum(len(v) for v in state["boxes"].values())
    print(f"prefill {a.out}: {len(state['boxes'])} frames, {n} boxes, {len(state['ids'])} IDs; {len(items)} moments "
          f"to check in {a.check}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
