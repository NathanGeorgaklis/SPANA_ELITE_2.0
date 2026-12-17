"""SAM 2 crowd test driver (DECISIONS 2026-12-15; priors in config/sam2_spike.yaml). A measurement tool: nothing in
the product reads it or its outputs. SAM 2 itself runs on Modal (tools/modal_sam2.py).

    # DEV episodes from today's tracks and the frozen labels, and their Modal jobs
    python -m tools.sam2_spike episodes --clip LABEL_DIR TRACKS DETS DECISIONS BENCH VIDEO_REL [--clip ...] --out DIR
    # demo episodes (no labels; looking only)
    python -m tools.sam2_spike demo-episodes --tracks T --dets D --video-rel V --out DIR
    # score the one DEV run against the labels (right / wrong / abstain, tables, GO / MAYBE / NO-GO)
    python -m tools.sam2_spike score --episodes DIR/episodes.json --results R.json --out S.json
    # colour side test (DEV): jobs, then score
    python -m tools.sam2_spike colour-jobs --teams TEAMS --clip LABEL_DIR TRACKS DETS VIDEO VIDEO_REL [...] --out DIR
    python -m tools.sam2_spike colour-score --dir DIR --results R.json --out S.json
    # demo video, cost
    python -m tools.sam2_spike render --dir DIR --results R.json --video V --tracks T --out OUT.mp4
    python -m tools.sam2_spike cost --results R.json [R2.json ...] --demo-dir DIR --out C.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

from tools.sam2_spike_plan import (ABSTAIN, RIGHT, WRONG, Labels, bar, check, episodes_labelled,
                                   episodes_unlabelled, job_of, kit_answer, load_config, median_descriptor,
                                   rle_decode, score_episode)

CONFIG = Path(__file__).resolve().parents[1] / "config" / "sam2_spike.yaml"


def _load(p):
    return json.loads(Path(p).read_text())


def _decisions(p):
    return [json.loads(line) for line in Path(p).read_text().splitlines() if line.strip()]


def _labels(label_dir) -> Labels:
    from tools.benchmark import load_frozen
    _frozen, gt = load_frozen(Path(label_dir))
    frames = gt.frames() if callable(gt.frames) else gt.frames
    return Labels(list(frames), gt.players, {f: set(v) for f, v in gt.occluded.items()}, gt.ignore)


def _match():
    from spana.evaluation import NESTED_V2, _match
    return lambda gids, gt, boxes, occ: _match(gids, gt, boxes, NESTED_V2, occ)


def cmd_episodes(a, cfg):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    eps, exc, jobs = [], [], []
    for label_dir, tracks, dets, decisions, bench, video_rel in a.clip:
        tdoc, ddoc = _load(tracks), _load(dets)
        clip = tdoc["video"]["path"].rsplit("/", 1)[-1].rsplit(".", 1)[0]
        transfers = _load(bench)["events"]["transfers"]
        e, x = episodes_labelled(clip, tdoc, ddoc, _decisions(decisions), _labels(label_dir), transfers, cfg, _match())
        eps += e
        exc += x
        jobs += [job_of(ep, video_rel, cfg) for ep in e]
    (out / "episodes.json").write_text(json.dumps({"episodes": eps, "excluded": exc}, indent=1, default=str))
    (out / "jobs.json").write_text(json.dumps(jobs))
    print(f"{len(eps)} episodes ({dict(Counter(e['type'] for e in eps))}), {len(exc)} excluded "
          f"({dict(Counter(x['reason'] for x in exc))}), {sum(len(j['frames']) for j in jobs)} frames")


def cmd_demo_episodes(a, cfg):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tdoc, ddoc = _load(a.tracks), _load(a.dets)
    eps = episodes_unlabelled("DEMO", tdoc, ddoc, cfg)
    # the most crowded moments: most followed players, then the longest; chosen before any SAM 2 output
    top = sorted(eps, key=lambda e: (-len(e["objects"]), -(e["end"] - e["start"]), e["start"]))
    picked = []
    for e in top:
        if all(e["end"] < p["start"] or e["start"] > p["end"] for p in picked):
            picked.append(e)
        if len(picked) == int(cfg["demo_moments"]):
            break
    keep = {e["id"] for e in picked}
    jobs = [job_of(e, a.video_rel, cfg, keep_masks=e["id"] in keep) for e in eps]
    (out / "episodes.json").write_text(json.dumps({"episodes": eps, "moments": sorted(keep)}, indent=1))
    (out / "jobs.json").write_text(json.dumps(jobs))
    print(f"{len(eps)} demo episodes, {sum(len(j['frames']) for j in jobs)} frames, moments "
          f"{[(e['id'], len(e['objects']), e['start'], e['end']) for e in picked]}")


def _by(rows, key):
    t: Dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        t[key(r)][r["verdict"]] += 1
        t[key(r)]["n"] += 1
    return {k: dict(v) for k, v in sorted(t.items())}


def _size(n):
    return "2" if n == 2 else "3" if n == 3 else "4-5" if n <= 5 else "6+"


def _length(s):
    return "<1 s" if s < 1 else "1-2 s" if s < 2 else "2-4 s" if s < 4 else ">=4 s"


def cmd_score(a, cfg):
    eps = {e["id"]: e for e in _load(a.episodes)["episodes"]}
    res = {r["id"]: r for r in _load(a.results)["results"]}
    rows, errors = [], []
    for i, ep in sorted(eps.items()):
        r = res.get(i)
        if r is None or "error" in r:
            errors.append({"id": i, "error": None if r is None else r["error"]})
            verdict = {"objects": {}, "verdict": ABSTAIN, "forward_only": {}, "forward_only_verdict": ABSTAIN}
            checked = {}
        else:
            own = {o["obj"]: o["start_cand"] for o in ep["objects"]}
            checked = check(r["forward"], r["backward"], own, cfg)
            endp = {int(k): v for k, v in ep["end_cand_player"].items()}
            verdict = score_episode(checked, {o["obj"]: o["player"] for o in ep["objects"]}, endp)
        rows.append({"id": i, "clip": ep["clip"], "type": ep["type"], "n_objects": len(ep["objects"]),
                     "seconds": round((ep["end"] - ep["start"]) / ep["fps"], 2), "start": ep["start"],
                     "end": ep["end"], "players": ep["players"], **verdict, "check": checked,
                     "transfers": ep.get("transfers", [])})
    verdicts = [r["verdict"] for r in rows]
    obj = Counter(v for r in rows for v in r["objects"].values())
    abst = Counter(c["abstain_reason"] for r in rows for c in r["check"].values() if not c["confident"])
    summary = {"episodes": len(rows), "RIGHT": verdicts.count(RIGHT), "WRONG": verdicts.count(WRONG),
               "ABSTAIN": verdicts.count(ABSTAIN), "errors": errors, "bar": bar(verdicts),
               "objects": dict(obj), "abstain_reasons": dict(abst),
               "forward_only": dict(Counter(r["forward_only_verdict"] for r in rows)),
               "forward_only_objects": dict(Counter(v for r in rows for v in r["forward_only"].values())),
               "by_clip": _by(rows, lambda r: r["clip"][:8]), "by_type": _by(rows, lambda r: r["type"]),
               "by_players": _by(rows, lambda r: _size(r["n_objects"])),
               "by_length": _by(rows, lambda r: _length(r["seconds"])),
               "real_swaps": [{k: r[k] for k in ("id", "clip", "start", "end", "players", "verdict", "objects",
                                                 "forward_only")} | {"transfers": r["transfers"]}
                              for r in rows if r["type"] == "REAL_SWAP"],
               "checkpoint_sha256": sorted({r.get("checkpoint_sha256") for r in res.values() if "error" not in r}),
               "gpu": sorted({r.get("gpu") for r in res.values() if "error" not in r})}
    Path(a.out).write_text(json.dumps({"summary": summary, "episodes": rows}, indent=1, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k != "real_swaps"}, indent=1, default=str))
    print("REAL SWAPS", json.dumps(summary["real_swaps"], default=str))


# ---------------------------------------------------------------- colour side test

def _centres(segments, tcfg):
    """(TEAM_A centre, TEAM_B centre, clusters block) as spana.teams.classifier.classify fits them (CERTAIN
    eligible segments, trim rounds, earliest segment -> TEAM_A). Checked against the teams document's model block."""
    from spana.teams.classifier import _fit, hellinger
    elig = sorted([s for s in segments if s.certain and s.eligible(tcfg)], key=lambda s: s.key)
    desc = {id(s): s.descriptor() for s in elig}
    kept = list(elig)
    for _ in range(tcfg.trim_rounds):
        ca, cb, _x = _fit([desc[id(s)] for s in kept], [len(s.evidence) for s in kept], tcfg.outlier_distance,
                          tcfg.max_kmeans_iter)
        nxt = [s for s in kept if min(hellinger(desc[id(s)], ca), hellinger(desc[id(s)], cb)) <= tcfg.outlier_distance]
        if len(nxt) == len(kept) or len(nxt) < 2:
            break
        kept = nxt
    ca, cb, assign = _fit([desc[id(s)] for s in kept], [len(s.evidence) for s in kept], tcfg.outlier_distance,
                          tcfg.max_kmeans_iter)
    mem = {0: [s for s, x in zip(kept, assign) if x == 0 and hellinger(desc[id(s)], ca) <= tcfg.outlier_distance],
           1: [s for s, x in zip(kept, assign) if x == 1 and hellinger(desc[id(s)], cb) <= tcfg.outlier_distance]}
    first = min((s for c in (0, 1) for s in mem[c]), key=lambda s: s.key, default=None)
    if first is not None and first in mem[1]:
        ca, cb, mem = cb, ca, {0: mem[1], 1: mem[0]}
    radii = [max((hellinger(desc[id(s)], c) for s in mem[k]), default=0.0) for k, c in ((0, ca), (1, cb))]
    return ca, cb, [{"segments": len(mem[k]), "radius": round(float(radii[k]), 4)} for k in (0, 1)]


def cmd_colour_jobs(a, cfg):
    from spana.config import load_config as spana_config
    from spana.teams.classifier import iter_frames, segments_of_clip
    from spana.video import VideoSource
    from tools.team_score import load_sides
    scfg = spana_config(Path(__file__).resolve().parents[1] / "config" / "default.yaml")
    tcfg, acfg = scfg.team, scfg.appearance
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    teams = _load(a.teams)
    rows = {(t["clip"], t["track_id"], s["frame"], s["frame_end"]): s for t in teams["tracks"] for s in t["segments"]}
    segs, clips = [], {}
    for label_dir, tracks, dets, video, video_rel in a.clip:
        tdoc, ddoc = _load(tracks), _load(dets)
        clip = tdoc["video"]["path"].rsplit("/", 1)[-1].rsplit(".", 1)[0]
        fs = [fr["frame"] for fr in tdoc["frames"]]
        segs += segments_of_clip(clip, tdoc, ddoc, iter_frames(VideoSource(video), min(fs), max(fs)), acfg, tcfg)
        clips[clip] = (Path(label_dir), tdoc, video_rel)
    ca, cb, block = _centres(segs, tcfg)
    model_ok = [{"segments": c["segments"], "radius": c["radius"]} for c in teams["model"]["clusters"]] == block
    match = _match()
    items, meta = defaultdict(list), []
    for s in segs:
        row = rows.get((s.clip, s.track_id, s.frame, s.frame_end))
        if row is None or not s.evidence:
            continue
        label_dir, tdoc, video_rel = clips[s.clip]
        lab = _labels(label_dir)
        _f, sides = load_sides(label_dir)
        trk = {fr["frame"]: fr for fr in tdoc["frames"]}
        votes = Counter()
        for f in lab.frames:
            if s.frame <= f <= s.frame_end and f in trk:
                obs = [r for r in trk[f]["tracks"] if r["source"] == "OBSERVED"]
                from tools.sam2_spike_plan import attribute
                at = attribute(lab.players.get(f, {}), lab.occluded.get(f, set()), [r["box"] for r in obs],
                               lab.ignore.get(f, []), match)
                for i, p in at.items():
                    if obs[i]["track_id"] == s.track_id:
                        votes[p] += 1
        if not votes:
            continue
        player = votes.most_common(1)[0][0]
        side = sides.get(player)
        reason = (row["reasons"] or [""])[0]
        outfield = side in ("A", "B")
        if not ((outfield and reason.startswith("COLOUR_OUTLIER")) or (side and not outfield and s.eligible(tcfg))):
            continue
        key = f"{s.clip[:8]}|{s.track_id}|{s.frame}"
        meta.append({"key": key, "clip": s.clip, "track_id": s.track_id, "frame": s.frame, "frame_end": s.frame_end,
                     "player": player, "side": side, "reason": reason, "label": row["label"],
                     "box_desc": [float(x) for x in s.descriptor()], "evidence_frames": [e[0] for e in s.evidence]})
        for f, _t, _u in s.evidence:
            r = next(r for r in trk[f]["tracks"] if r["track_id"] == s.track_id)
            items[s.clip].append({"key": key, "frame": f, "box": r["box"]})
    app = {"hue_bins": acfg.hue_bins, "sat_bins": acfg.sat_bins, "min_crop_height_px": acfg.min_crop_height_px,
           "torso_top_frac": acfg.torso_top_frac, "torso_bottom_frac": acfg.torso_bottom_frac,
           "torso_width_frac": acfg.torso_width_frac, "min_px": tcfg.partial_min_visible_px}
    jobs = [{"id": f"colour_{c[:8]}", "video": clips[c][2], "items": v, "appearance": app,
             "crop_pad_h": cfg["crop_pad_h"]} for c, v in sorted(items.items())]
    (out / "colour_jobs.json").write_text(json.dumps(jobs))
    (out / "colour_meta.json").write_text(json.dumps({"segments": meta, "centres": {"TEAM_A": ca.tolist(),
                                                      "TEAM_B": cb.tolist()}, "model_block_reproduced": model_ok,
                                                      "outlier_distance": tcfg.outlier_distance}, indent=1))
    print(f"model block reproduced: {model_ok}; {len(meta)} segments "
          f"({dict(Counter((m['side'], m['reason']) for m in meta))}), {sum(len(v) for v in items.values())} masks")


def cmd_colour_score(a, cfg):
    meta = _load(Path(a.dir) / "colour_meta.json")
    perm = json.loads(a.permutation)
    cen = {k: np.asarray(v) for k, v in meta["centres"].items()}
    by = defaultdict(list)
    for r in _load(a.results)["results"]:
        for it in r["items"]:
            by[it["key"]].append(it)
    rows = []
    for m in meta["segments"]:
        its = by.get(m["key"], [])
        hs = [np.asarray(i["mask_hist"]) for i in its if i["mask_hist"] is not None]
        box_kit, box_d = kit_answer(np.asarray(m["box_desc"]), cen, meta["outlier_distance"])
        mask_kit, mask_d = (kit_answer(median_descriptor(hs), cen, meta["outlier_distance"]) if hs else (None, {}))
        own = perm.get(m["side"])
        rows.append({**{k: m[k] for k in ("key", "player", "side", "reason", "label")}, "frames": len(its),
                     "mask_frames": len(hs), "box_kit": box_kit, "box_dist": box_d, "mask_kit": mask_kit,
                     "mask_dist": mask_d, "own_kit": own,
                     "mask_inside_own": own is not None and mask_kit == own,
                     "mask_inside_other": own is not None and mask_kit is not None and mask_kit != own,
                     "mean_mask_box_iou": round(float(np.mean([i["mask_box_iou"] for i in its])), 3) if its else None})
    out_rows = [r for r in rows if r["side"] in ("A", "B")]
    role_rows = [r for r in rows if r["side"] not in ("A", "B")]
    summary = {"outfield_colour_outliers": len(out_rows),
               "outfield_with_mask_reading": sum(r["mask_frames"] > 0 for r in out_rows),
               "outfield_inside_own_kit": sum(r["mask_inside_own"] for r in out_rows),
               "outfield_inside_other_kit": sum(r["mask_inside_other"] for r in out_rows),
               "keeper_referee_segments": len(role_rows),
               "keeper_referee_inside_any_kit_mask": sum(r["mask_kit"] is not None for r in role_rows),
               "keeper_referee_inside_any_kit_box": sum(r["box_kit"] is not None for r in role_rows),
               "model_block_reproduced": meta["model_block_reproduced"]}
    Path(a.out).write_text(json.dumps({"summary": summary, "segments": rows}, indent=1, default=str))
    print(json.dumps(summary, indent=1))


# ---------------------------------------------------------------- demo video and cost

def cmd_render(a, cfg):
    import cv2
    d = _load(Path(a.dir) / "episodes.json")
    eps = {e["id"]: e for e in d["episodes"]}
    res = {r["id"]: r for r in _load(a.results)["results"]}
    tdoc = _load(a.tracks)
    trk = {fr["frame"]: fr["tracks"] for fr in tdoc["frames"]}
    W, H = 960, 540
    fps = float(cfg["target_fps"])
    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (2 * W, H + 60))
    pal = [(66, 135, 245), (245, 66, 66), (66, 245, 120), (245, 200, 66), (200, 66, 245), (66, 230, 245),
           (245, 130, 200), (160, 245, 66), (255, 255, 255), (120, 120, 255), (255, 160, 90), (90, 200, 160)]
    cap = cv2.VideoCapture(a.video)
    for mid in d["moments"]:
        ep, r = eps[mid], res[mid]
        x0, y0, x1, y1 = ep["crop"]
        objs = [o["obj"] for o in ep["objects"]]
        col = {o: pal[i % len(pal)] for i, o in enumerate(objs)}
        for f in sorted(int(k) for k in r["masks"]):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, img = cap.read()
            if not ok:
                break
            left, right = img.copy(), img.copy()
            for t in trk.get(f, []):
                if not t["confirmed"]:
                    continue
                b = [int(v) for v in t["box"]]
                c = (0, 200, 0) if t["identity"] == "CERTAIN" else (0, 165, 255)
                cv2.rectangle(left, (b[0], b[1]), (b[2], b[3]), c, 2)
                cv2.putText(left, t["track_id"][-4:], (b[0], b[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
            for o, rle in r["masks"][str(f)].items():
                m = rle_decode(rle)
                full = np.zeros(img.shape[:2], dtype=np.uint8)
                full[y0:y1, x0:x1] = m.astype(np.uint8)
                over = right.copy()
                over[full > 0] = col[o]
                right = cv2.addWeighted(over, 0.45, right, 0.55, 0)
                cs, _h = cv2.findContours(full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(right, cs, -1, col[o], 2)
            # zoom both halves on the crowd (the same crop, padded to 16:9)
            cw, ch = x1 - x0, y1 - y0
            if cw / ch < 16 / 9:
                cw = int(ch * 16 / 9)
            else:
                ch = int(cw * 9 / 16)
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            zx0 = int(np.clip(cx - cw // 2, 0, img.shape[1] - min(cw, img.shape[1])))
            zy0 = int(np.clip(cy - ch // 2, 0, img.shape[0] - min(ch, img.shape[0])))
            zx1, zy1 = min(img.shape[1], zx0 + cw), min(img.shape[0], zy0 + ch)
            canvas = np.zeros((H + 60, 2 * W, 3), dtype=np.uint8)
            canvas[60:, :W] = cv2.resize(left[zy0:zy1, zx0:zx1], (W, H))
            canvas[60:, W:] = cv2.resize(right[zy0:zy1, zx0:zx1], (W, H))
            cv2.putText(canvas, "TEST, not a measurement", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            cv2.putText(canvas, f"today's boxes   |   SAM 2 outlines   ({len(objs)} players, t {f / ep['fps']:.1f} s)",
                        (520, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
            vw.write(canvas)
    vw.release()
    print("wrote", a.out)


def cmd_cost(a, cfg):
    rows = []
    for p in a.results:
        for r in _load(p)["results"]:
            if "error" not in r and "n_frames" in r:
                rows.append(r)
    fps = float(cfg["target_fps"])
    by = defaultdict(lambda: [0.0, 0.0, 0])
    for r in rows:
        k = _size(r["n_objects"])
        by[k][0] += r["gpu_s"]
        by[k][1] += r["n_frames"] / fps
        by[k][2] += 1
    tot_gpu, tot_video = sum(v[0] for v in by.values()), sum(v[1] for v in by.values())
    rate = float(cfg["usd_per_gpu_hour"]) / 3600.0
    demo = _load(Path(a.demo_dir) / "episodes.json")["episodes"]
    tdoc = _load(a.tracks)
    dfps = float(tdoc["video"]["fps"])
    covered = set()
    for e in demo:
        covered |= set(range(e["start"], e["end"] + 1))
    piece_s = len(tdoc["frames"]) / dfps
    share = len(covered) / len(tdoc["frames"])
    demo_rows = [r for r in rows if r["id"].startswith("demo_")]
    per_s = (sum(r["gpu_s"] for r in demo_rows) / sum(r["n_frames"] / fps for r in demo_rows)) if demo_rows else None
    # SAM 2 over the whole picture: the per-object cost times the people usually on screen
    per_obj_frame = tot_gpu / sum(r["n_frames"] * r["n_objects"] for r in rows)
    people = np.mean([sum(1 for t in fr["tracks"] if t["confirmed"] and t["source"] == "OBSERVED")
                      for fr in tdoc["frames"]])
    match_s = 90 * 60
    out = {"gpu": sorted({r["gpu"] for r in rows}), "usd_per_gpu_hour": cfg["usd_per_gpu_hour"],
           "rate_source": cfg["usd_rate_source"],
           "by_players": {k: {"jobs": v[2], "gpu_s": round(v[0], 1), "video_s": round(v[1], 1),
                              "gpu_s_per_video_s": round(v[0] / v[1], 2)} for k, v in sorted(by.items())},
           "all": {"gpu_s": round(tot_gpu, 1), "video_s": round(tot_video, 1),
                   "gpu_s_per_video_s": round(tot_gpu / tot_video, 2)},
           "note": "gpu_s = init + forward + backward propagation on the GPU (frame decoding and model loading left out)",
           "demo_uncertain_share_of_time": round(share, 3), "demo_piece_s": round(piece_s, 1),
           "demo_gpu_s_per_video_s": None if per_s is None else round(per_s, 2),
           "gpu_s_per_object_frame": round(per_obj_frame, 4), "people_tracked_per_frame_demo": round(float(people), 1)}
    # (a) the uncertain stretches only: on each frame, every distinct track that is uncertain or a rival of one;
    # (b) every confirmed observed person on every frame. gpu_s_per_object_frame already holds forward + backward.
    from tools.sam2_spike_plan import uncertain_runs
    runs = uncertain_runs(tdoc)
    per_frame = []
    for fr in tdoc["frames"]:
        live = {t["track_id"] for t in fr["tracks"]}
        u = {t["track_id"] for t in fr["tracks"] if t["confirmed"] and t["identity"] != "CERTAIN"}
        u |= {x for t in fr["tracks"] if t["track_id"] in u for x in t["identity_rivals"] if x in live}
        per_frame.append(len(u))
    obj_frames = sum(per_frame) / dfps * fps
    out["demo_followed_per_frame_uncertain_only"] = round(float(np.mean(per_frame)), 2)
    a_s = match_s / piece_s * obj_frames * per_obj_frame
    b_s = match_s * fps * people * per_obj_frame
    out["demo_uncertain_runs"] = len(runs)
    out["demo_mean_tracks_per_uncertain_run"] = round(float(np.mean([1 + len(r.onset_rivals) for r in runs])), 2)
    out["estimate_90_min"] = {"a_uncertain_only": {"gpu_h": round(a_s / 3600, 1), "usd": round(a_s * rate, 2)},
                              "b_everything": {"gpu_h": round(b_s / 3600, 1), "usd": round(b_s * rate, 2)},
                              "assumes": "the demo piece's crowd density for the whole match, the measured A10 speed, "
                                         "one GPU; model loading, frame decoding and CPU / memory charges left out"}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(CONFIG))
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("episodes")
    e.add_argument("--clip", nargs=6, action="append", required=True)
    e.add_argument("--out", required=True)
    d = sub.add_parser("demo-episodes")
    for k in ("--tracks", "--dets", "--video-rel", "--out"):
        d.add_argument(k, required=True)
    s = sub.add_parser("score")
    for k in ("--episodes", "--results", "--out"):
        s.add_argument(k, required=True)
    c = sub.add_parser("colour-jobs")
    c.add_argument("--teams", required=True)
    c.add_argument("--clip", nargs=5, action="append", required=True)
    c.add_argument("--out", required=True)
    cs = sub.add_parser("colour-score")
    for k in ("--dir", "--results", "--out", "--permutation"):
        cs.add_argument(k, required=True)
    r = sub.add_parser("render")
    for k in ("--dir", "--results", "--video", "--tracks", "--out"):
        r.add_argument(k, required=True)
    co = sub.add_parser("cost")
    co.add_argument("--results", nargs="+", required=True)
    for k in ("--demo-dir", "--tracks", "--out"):
        co.add_argument(k, required=True)
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    {"episodes": cmd_episodes, "demo-episodes": cmd_demo_episodes, "score": cmd_score, "colour-jobs": cmd_colour_jobs,
     "colour-score": cmd_colour_score, "render": cmd_render, "cost": cmd_cost}[a.cmd](a, cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
