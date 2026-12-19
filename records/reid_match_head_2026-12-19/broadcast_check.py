"""BROADCAST_LOOK, one run, nothing changed after it: for each long loss of the target, does his later track rank
first with the per-match head? Local only; reads the pieces, the stored tracks / target documents and the STORED
review (review key + frozen answers); writes numbers only (no picture, no crop, no embedding leaves the machine or
enters the repository).

    python records/reid_match_head_2026-12-19/broadcast_check.py HEAD_CONFIG DOCS_DIR PIECES_DIR REVIEW_KEY ANSWERS \
        MANIFEST OUT.json HEAD_OUT.npz

The head is fitted from the four pieces themselves, without labels (that is the method: it learns the match it is
run on). A long loss = a review item of kind b (a gap Nathan was asked about). Lost track = the target's track on
the last TARGET frame before the gap. Candidates = tracks first observed inside the gap with at least min_crops
clean crops; score as tools/dev/samekit_seen_again (mean of the lost track's last n clean crops against the mean
of the candidate's first n). "Him" = only what the stored review says: a candidate item answered "yes".
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from spana.artifacts import read_json  # noqa: E402
from spana.config import load_config  # noqa: E402
from spana.identity import match_head as MH  # noqa: E402
from spana.identity.reid import cut_crop  # noqa: E402
from spana.identity.views import ViewBackbone  # noqa: E402
from spana.video import VideoSource  # noqa: E402

head_cfg, docs, pieces_dir, key_p, ans_p, man_p, out_p, head_p = sys.argv[1:9]
cfg = load_config(ROOT / "config/default.yaml")
mc = MH.load_head_config(head_cfg)
sa = json.loads(Path(man_p).read_text())["seen_again"]
key = json.loads(Path(key_p).expanduser().read_text())
ans = {(a["item"], a["question"]): a["value"] for a in json.loads(Path(ans_p).read_text())["answers"]}
feats = MH.StripeFeatures(ViewBackbone(mc.backbone_record, mc.backbone_dir), mc)
size = (mc.input_h, mc.input_w)
names = sorted({it["piece"] for it in key["items"]})
tdocs = {n: read_json(Path(docs).expanduser() / f"{n}.trk.json") for n in names}
videos = {n: VideoSource(str(Path(pieces_dir).expanduser() / f"{n}.mp4"), expected_sha256=tdocs[n]["video"]["sha256"])
          for n in names}
parts = []
for n in names:
    want, _ = MH.wanted(tdocs[n], mc, cfg.reid)
    parts.append(MH.collect(videos[n].frames(min(want), max(want) + 1), tdocs[n], feats, mc, cfg.reid))
head = MH.fit(MH.Material.join(parts), mc)
sha = head.save(Path(head_p).expanduser())
out = {"head": {"sha256": sha, **head.stats}, "margin": mc.margin, "settings": sa, "losses": []}
him = {(it["piece"], it["track_id"]) for it in key["items"]
       if it["kind"] == "c" and it.get("sub") == "candidate" and ans.get((it["id"], "main")) == "yes"}
for it in [x for x in key["items"] if x["kind"] == "b"]:
    n, g0, g1 = it["piece"], it["first"], it["last"]
    tdoc, fps = tdocs[n], tdocs[n]["video"]["fps"]
    target = read_json(Path(docs).expanduser() / f"{n}.target.json")
    before = [f for f in target["frames"] if f["frame"] < g0 and f["state"] == "TARGET"]
    lost = before[-1]["track_id"]
    clean, first_obs = collections.defaultdict(list), {}
    for f in tdoc["frames"]:
        for t in f["tracks"]:
            if t["source"] == "OBSERVED":
                first_obs.setdefault(t["track_id"], f["frame"])
            if MH.clean_row(t, cfg.reid):
                clean[t["track_id"]].append((f["frame"], t["box"]))
    row = {"piece": n, "gap": [g0, g1], "seconds": it["seconds"], "lost_track": lost,
           "lost_clean_crops": len([c for c in clean[lost] if c[0] < g0])}
    mine = [c for c in clean[lost] if c[0] < g0][-sa["n_crops"]:]
    cands = {t: clean[t][:sa["n_crops"]] for t, f0 in first_obs.items()
             if g0 <= f0 <= g1 and t != lost and len(clean[t]) >= sa["min_crops"]}
    row["candidates"] = len(cands)
    row["tracks_born_in_gap"] = sum(1 for t, f0 in first_obs.items() if g0 <= f0 <= g1 and t != lost)
    if len(mine) < sa["min_crops"] or not cands:
        row["result"] = "NOT SCORABLE: " + ("the lost track has too few clean crops" if len(mine) < sa["min_crops"]
                                            else "no later track with clean crops")
        out["losses"].append(row)
        continue
    need = collections.defaultdict(list)
    for f, b in mine:
        need[f].append((lost, b))
    for t, cs in cands.items():
        for f, b in cs:
            need[f].append((t, b))
    crops = collections.defaultdict(list)
    for i, _t, img in videos[n].frames(min(need), max(need) + 1):
        for t, b in need.get(i, ()):
            crops[t].append(cut_crop(img, b, 0.0, size))

    def sig(t):
        v = head(feats(crops[t])).mean(0)
        return v / max(np.linalg.norm(v), 1e-12)
    s0 = sig(lost)
    sims = sorted(((float(s0 @ sig(t)), t) for t in cands), reverse=True)
    known = [t for t in cands if (n, t) in him]
    in_window = {t for t in cands if (first_obs[t] - g0) / fps <= sa["window_s"]}
    row.update({"candidates_within_window_s": len(in_window),
                "top": [{"track": t, "score": round(s, 3), "born_s_after_loss": round((first_obs[t] - g0) / fps, 2),
                         "him_by_stored_review": (n, t) in him} for s, t in sims[:3]],
                "top_margin": round(sims[0][0] - sims[1][0], 3) if len(sims) > 1 else None,
                "top_clears_margin": len(sims) > 1 and sims[0][0] - sims[1][0] >= mc.margin,
                "his_tracks_by_stored_review": [
                    {"track": t, "score": round(next(s for s, x in sims if x == t), 3),
                     "rank": 1 + [x for _s, x in sims].index(t),
                     "rank_within_window": (1 + [x for _s, x in sims if x in in_window].index(t)) if t in in_window else None,
                     "margin_over_best_other": round(next(s for s, x in sims if x == t)
                                                     - max(s for s, x in sims if (n, x) not in him), 3)}
                    for t in known]})
    row["result"] = ("NOT ANSWERABLE from the stored review: it says he is in the picture, not which track is his"
                     if not known else "FIRST" if row["his_tracks_by_stored_review"][0]["rank"] == 1 else "NOT FIRST")
    out["losses"].append(row)
Path(out_p).expanduser().write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
