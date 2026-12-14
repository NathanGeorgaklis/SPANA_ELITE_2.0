"""Tables of Part A from crowd.py's output. python records/team_crowd_answers_2026-12-14/summarise.py OUT_DIR"""
import json, statistics, sys
from collections import Counter, defaultdict
from pathlib import Path

o = Path(sys.argv[1]).expanduser()
U = json.load(open(o / "dev_units.json"))
R = json.load(open(o / "demo_rows.json"))
CUES = ("i", "i_novote", "i_end", "i_nofrag_novote", "i_iter_novote", "i_B", "ii_K1", "ii_K2", "ii_K3", "ii_K5",
        "ii_out_K1", "ii_out_K3", "ii_out_K5", "iii_K1", "iii_K2", "iii_K3", "iii_K5", "iii_out_K1", "iii_out_K3",
        "iii_out_K5", "v_vm", "v_m15", "vi")
out = {"dev": {}, "demo": {}}
unk = [u for u in U if u["label"] == "UNKNOWN"]
ctx = [u for u in unk if u["near"]]
per = defaultdict(Counter)
for u in ctx:
    c = u["clip"][:8]
    per[c]["units"] += 1
    per[c]["NP" if u["truth"] == "NP" else "outfield"] += 1
    if u["in_stretch"]:
        d = u["diag"]
        per[c]["in_stretch"] += 1
        per[c]["rule:" + d["rule"]] += 1
        per[c]["kit:" + d["kit"]] += 1
        per[c]["overlapped" if (d["overlap"] or 0) > 0 else "alone_or_unobserved"] += 1
        per[c]["status:" + d["status"]] += 1
out["dev"]["context_units"] = {k: dict(v) for k, v in per.items()}
cues = {}
for c in CUES:
    r = Counter()
    for u in unk:
        a = u["answers"].get(c)
        if a:
            r["NP" if u["truth"] == "NP" else "right" if a == u["truth"] else "WRONG"] += 1
            r["incomplete_candidates"] += bool(u["incomplete"])
    cues[c] = dict(r)
out["dev"]["cues"] = cues
ins = [u for u in U if u["in_stretch"]]
out["dev"]["incomplete"] = {"in_stretch_units": len(ins), "incomplete": sum(1 for u in ins if u["incomplete"]),
                            "of_which_NP": sum(1 for u in ins if u["incomplete"] and u["truth"] == "NP")}
fps = 60.0
unkd = [r for r in R if r["label"] == "UNKNOWN"]
out["demo"]["unknown_s"] = round(len(unkd) / fps, 1)
out["demo"]["unknown_overlapped_s"] = round(sum(1 for r in unkd if (r["overlap"] or 0) > 0) / fps, 1)
out["demo"]["unknown_in_stretch_s"] = round(sum(r["in_stretch"] for r in unkd) / fps, 1)
dd = Counter()
for r in unkd:
    if r["in_stretch"]:
        d = r["diag"]
        dd["rule:" + d["rule"]] += 1
        dd["kit:" + d["kit"]] += 1
        dd["status:" + d["status"]] += 1
out["demo"]["in_stretch_rows_s"] = {k: round(v / fps, 1) for k, v in dd.most_common()}
out["demo"]["cues_s"] = {c: {"s": round(sum(1 for r in unkd if r["answers"].get(c)) / fps, 1),
                             "proxy_np_rows": sum(1 for r in unkd if r["answers"].get(c) and r["proxy_np"]),
                             "slot_rows": sum(1 for r in unkd if r["answers"].get(c) and r["slot"])} for c in CUES}
for name, D in (("dev", json.load(open(o / "dev_drops.json"))), ("demo", json.load(open(o / "demo_drops.json")))):
    D = [d for d in D if not d.get("proxy_np")]
    c, s = Counter(), Counter()
    for d in D:
        c[d["cause"]] += 1
        s[d["cause"]] += d["seconds"]
    out[name]["drops"] = {"n": len(D), "seconds": round(sum(s.values()), 1),
                          "median_s": statistics.median([d["seconds"] for d in D]) if D else None,
                          "longest_s": max([d["seconds"] for d in D], default=None),
                          "by_cause": {k: {"n": v, "s": round(s[k], 1)} for k, v in c.most_common()}}
(o / "summary.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
