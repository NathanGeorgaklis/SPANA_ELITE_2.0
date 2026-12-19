"""DEV: what happens to the player of each LOST_EXPIRED track? (labels every 6 frames)

    PYTHONPATH=. python records/keep_ids_camera_unknown_2026-12-19/lost_expired_study.py DIR_WITH_F0x.trk.json

Per confirmed LOST_EXPIRED track: its labelled player, the next track that player has, how many frames later, how
far away (body heights), and what the tracker logged about the old track and the new box on that frame.
"""
import json,os,sys,collections,numpy as np
from pathlib import Path
sys.path.insert(0,"."); sys.path.insert(0,"tools")
from tools.benchmark import load_frozen
CL={"F02":"FRESH_02_G1_3000_midfield_buildup_passing","F05":"FRESH_05_G2_5705_midfield_1v1_duel_backpass_keeper","F07":"FRESH_07_G3_1205_midfield_passing_switch","F08":"FRESH_08_G3_2103_attack_into_box_clearance"}
def iou(a,b):
    x0,y0,x1,y1=max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3]); i=max(0,x1-x0)*max(0,y1-y0)
    return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i+1e-9)
rows=[]
for c,name in CL.items():
    fz,gt=load_frozen(Path("data/labels")/name/"v1")
    d=json.load(open(f"{sys.argv[1]}/{c}.trk.json")); fps=d["video"].get("fps",25) if isinstance(d["video"],dict) else 25
    fr={f["frame"]:f for f in d["frames"]}
    # per labelled frame: track -> player (best IoU >= .5, mutual)
    own={}  # (frame, tid) -> player ; and player -> tid
    who=collections.defaultdict(dict)
    for f in gt.frames:
        P=gt.players.get(f,{})
        for t in fr[f]["tracks"]:
            if t["source"]!="OBSERVED": continue
            best=max(P.items(), key=lambda kv: iou(kv[1],t["box"]), default=None)
            if best and iou(best[1],t["box"])>=0.5:
                own[(f,t["track_id"])]=best[0]
                if best[0] not in who[f] or iou(P[best[0]],t["box"])>who[f][best[0]][1]: who[f][best[0]]=(t["track_id"],iou(P[best[0]],t["box"]))
    for tk in d["tracklets"]:
        if tk["end_reason"]!="LOST_EXPIRED" or not tk["confirmed"]: 
            if tk["end_reason"]=="LOST_EXPIRED": rows.append(dict(clip=c,tid=tk["track_id"],kind="unconfirmed"))
            continue
        tid=tk["track_id"]; L=tk["last_observed_frame"]
        lab=[f for f in gt.frames if f<=L and (f,tid) in own]
        if not lab: rows.append(dict(clip=c,tid=tid,kind="no_label")); continue
        p=own[(lab[-1],tid)]
        nxt=[(f,who[f][p][0]) for f in gt.frames if f>L and p in who[f]]
        vis=[f for f in gt.frames if f>L and p in gt.players.get(f,{})]
        occ=[f for f in vis if p in gt.occluded.get(f,())]
        last=next(t for t in fr[L]["tracks"] if t["track_id"]==tid)
        if not nxt: rows.append(dict(clip=c,tid=tid,kind="never_back",player=p,L=L,labelled_after=len(vis),occluded_after=len(occ),age=tk["observed_frames"],uncertain=last["identity"]!="CERTAIN")); continue
        f2,t2=nxt[0]; new=next(t for t in d["tracklets"] if t["track_id"]==t2)
        box2=next(t for t in fr[new["first_frame"]]["tracks"] if t["track_id"]==t2)["box"]
        h=last["box"][3]-last["box"][1]
        dist=np.hypot((box2[0]+box2[2]-last["box"][0]-last["box"][2])/2,(box2[3]-last["box"][3]))/h
        rows.append(dict(clip=c,tid=tid,kind="back",player=p,L=L,new=t2,new_first=new["first_frame"],gap_s=round((new["first_frame"]-L)/fz["clip"].get("fps",25),2),dist_h=round(float(dist),2),
            preds=tid in new["possible_predecessors"],npred=len(new["possible_predecessors"]),uncertain=last["identity"]!="CERTAIN",age=tk["observed_frames"],
            hr=round((box2[3]-box2[1])/h,2), near_at_L=sum(1 for o in fr[L]["tracks"] if o["track_id"]!=tid and iou(o["box"],last["box"])>0.05)))
print(collections.Counter(r["kind"] for r in rows))
for r in rows:
    if r["kind"] in("back","never_back"): print(r)
print("----")
why=collections.Counter(); ex={}
for c in CL:
    log=[json.loads(l) for l in open(f"{sys.argv[1]}/{c}.trk.decisions.jsonl")]
    for r in rows:
        if r["clip"]!=c or r["kind"]!="back" or r["gap_s"]<0: continue
        ds=[l for l in log if l["frame"]==r["new_first"] and (l.get("track_id") in (r["tid"],r["new"]) or r["tid"] in json.dumps(l))]
        key=tuple(sorted({(l["kind"],l.get("reason") or l.get("rule") or l.get("why") or "") for l in ds}))
        b="1 frame" if r["new_first"]-r["L"]<=1 else ("<=0.5s" if r["gap_s"]<=0.5 else ">0.5s")
        why[(b,key)]+=1; ex.setdefault((b,key),ds[:3])
for k,v in sorted(why.items(), key=lambda kv:-kv[1]): print(v,k)
for k,v in list(ex.items())[:6]: print(k[0], json.dumps(v)[:700])
