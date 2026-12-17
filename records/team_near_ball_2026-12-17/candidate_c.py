"""Team near the ball, Part A, candidate (c) (DECISIONS 2026-12-17): the kit read from the SAM 2 outline of near-ball
boxes only, for the near-ball people UNKNOWN today. Same chain as candidate (b) (the box followed by overlap alone
over +/- event_window_s, an overlapped frame does not cut: the outline separates the people), the same sampling
(team.sample_every_s), camera OK / FIRST, not truncated; each sampled frame's reading = the torso-band histogram of
the outline's pixels (tools/modal_near_ball.py, the 2026-12-15 colour test's reading, unchanged). The same answer
rule as (a) / (b) (candidates.answer). Centres: today's, refitted and checked (candidates.centres_of).

    python records/team_near_ball_2026-12-17/candidate_c.py jobs  OUT_DIR TRK_DIR TEAMS_DIR
    python -m modal run -m tools.modal_near_ball --jobs OUT_DIR/c_jobs.json --out OUT_DIR/c_results.json
    python records/team_near_ball_2026-12-17/candidate_c.py score OUT_DIR TRK_DIR TEAMS_DIR
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from candidates import CLIPS, DETS, MATCH, OK_CAMERA, ROOT, V, answer, centres_of, chain, raw_segments  # noqa: E402
from spana.artifacts import read_json  # noqa: E402
from spana.config import frames_for, load_config  # noqa: E402
from tools.sam2_spike_plan import load_config as spike_config  # noqa: E402
from tools.team_score import score_dev  # noqa: E402


def _todo(out: Path):
    units = json.loads((out / "dev_units.json").read_text())
    return [u for u in units if u["group"] not in ("answered", "h_no_box", "h_shared_box")]


def jobs(out: Path, trk: Path, teams_dir: Path) -> None:
    cfg = load_config(ROOT / "config/default.yaml")
    tcfg, acfg = cfg.team, cfg.appearance
    spike = spike_config(ROOT / "config/sam2_spike.yaml")
    todo = _todo(out)
    app = {"hue_bins": acfg.hue_bins, "sat_bins": acfg.sat_bins, "min_crop_height_px": acfg.min_crop_height_px,
           "torso_top_frac": acfg.torso_top_frac, "torso_bottom_frac": acfg.torso_bottom_frac,
           "torso_width_frac": acfg.torso_width_frac, "min_px": tcfg.partial_min_visible_px}
    js = []
    for c, clip in CLIPS.items():
        tdoc = read_json(trk / f"{c}.trk.json")
        ddoc = read_json(DETS / f"{c}_local.det.json")
        names = list(ddoc["class_names"])
        det = {d["frame"]: d["detections"] for d in ddoc["frames"]}
        cams = {fr["frame"]: fr["camera"]["status"] for fr in tdoc["frames"]}
        rows = {fr["frame"]: {r["track_id"]: r for r in fr["tracks"]} for fr in tdoc["frames"]}
        step = frames_for(tcfg.sample_every_s, float(tdoc["video"]["fps"]))
        items = []
        for u in [u for u in todo if u["clip"] == c]:
            key = f"{c}|{u['frame']}|{u['rank']}"
            ch = chain(rows[u["frame"]][u["track"]]["box"], u["frame"], det, names, float(tdoc["video"]["fps"]), cfg,
                       False)
            for f, (k, b, _over) in sorted(ch.items()):
                if (f - u["frame"]) % step or cams.get(f) not in OK_CAMERA or bool(det[f][k][6]):
                    continue
                items.append({"key": key, "frame": f, "box": b})
        if items:
            js.append({"id": f"near_{c}", "video": f"footage/{c}.mp4", "items": items, "appearance": app,
                       "crop_pad_h": spike["crop_pad_h"]})
    (out / "c_jobs.json").write_text(json.dumps(js))
    print(f"{len(todo)} people, {sum(len(j['items']) for j in js)} masks in {len(js)} jobs")


def score(out: Path, trk: Path, teams_dir: Path) -> None:
    cfg = load_config(ROOT / "config/default.yaml")
    tcfg = cfg.team
    todo = _todo(out)
    res = json.loads((out / "c_results.json").read_text())["results"]
    if any("error" in r for r in res):
        raise SystemExit("a job failed")
    by = defaultdict(dict)
    gpu = sum(r["gpu_s"] for r in res)
    n_items = 0
    for r in res:
        for it in r["items"]:
            n_items += 1
            if it["mask_hist"] is not None:
                by[it["key"]][it["frame"]] = np.sqrt(np.asarray(it["mask_hist"], dtype=float))
    cache = out / "segs"
    raws = {c: raw_segments(cache, clip, str(V / f"{clip}.mp4"), read_json(trk / f"{c}.trk.json"),
                            read_json(DETS / f"{c}_local.det.json"), cfg) for c, clip in CLIPS.items()}
    centres, perms = {}, {}
    for m in sorted(set(MATCH.values())):
        teams = read_json(teams_dir / f"{m}.teams.json")
        cs = [c for c in CLIPS if MATCH[c] == m]
        centres[m], summ = centres_of([s for c in cs for s in raws[c]], tcfg, cfg.output.score_decimals)
        if summ["clusters"] != teams["model"]["clusters"] or summ["separation"] != teams["model"]["separation"]:
            raise SystemExit(f"{m}: refitted centres do not reproduce the document")
        perms[m] = score_dev(teams, [(ROOT / "data/labels" / CLIPS[c] / "v1", read_json(trk / f"{c}.trk.json"))
                                     for c in cs])["permutation"]
    results = []
    for u in todo:
        key = f"{u['clip']}|{u['frame']}|{u['rank']}"
        m = MATCH[u["clip"]]
        x, why, info = answer(u["frame"], by.get(key, {}), centres[m], tcfg)
        r = {**{k: u[k] for k in ("clip", "frame", "rank", "player", "side", "track", "group", "crowd")},
             "variant": "c", "answer": x, "why": why, **info, "readings": len(by.get(key, {}))}
        if x is not None:
            r["right"] = u["side"] in ("A", "B") and perms[m][u["side"]] == x
            r["on_non_player"] = u["side"] not in ("A", "B")
        results.append(r)
    ans = [r for r in results if r["answer"] is not None]
    lab = lambda r: "right" if r["right"] else "non_player" if r["on_non_player"] else "wrong"   # noqa: E731
    summary = {"unknown_near_ball_people_tried": len(results), "answered": len(ans),
               "right": sum(1 for r in ans if r["right"]),
               "wrong": sum(1 for r in ans if not r["right"] and not r["on_non_player"]),
               "on_non_player": sum(1 for r in ans if r["on_non_player"]),
               "by_rank": {k: dict(Counter(lab(r) for r in ans if r["rank"] == k)) for k in ("nearest", "second", "third")},
               "by_clip": {c: dict(Counter(lab(r) for r in ans if r["clip"] == c)) for c in CLIPS},
               "by_group": dict(Counter(r["group"] for r in ans)),
               "not_answered_why": dict(Counter(r["why"] for r in results if r["answer"] is None)),
               "masks": n_items, "gpu_s": round(gpu, 1), "gpu_s_per_mask": round(gpu / max(1, n_items), 3)}
    (out / "c_score.json").write_text(json.dumps({"summary": summary, "results": results}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    {"jobs": jobs, "score": score}[sys.argv[1]](*(Path(x).expanduser() for x in sys.argv[2:5]))
