"""Demo half (looking only): the team layer's per-clip segments for every piece of HALF_DIR (same calls as
~/spana-keeper-slots/side/run_teams.py, segments only; cached in HALF_DIR/segs).

    python records/track_keep_ambiguous_box_2026-12-14/demo_segs.py HALF_DIR CONFIG PIECE
"""
import gc, pickle, sys, time
from pathlib import Path
from spana.artifacts import read_json, sha256_doc
from spana.config import load_config
from spana.teams.classifier import iter_frames, segments_of_clip
from spana.video import VideoSource

H, cfg, n = Path(sys.argv[1]).expanduser(), load_config(sys.argv[2]), sys.argv[3]
(H / "segs").mkdir(exist_ok=True)
t0 = time.time()
video = VideoSource(str(H / "h264" / f"{n}.mp4"))
det = H / "modal" / "DEMO" / f"{n}.det.json"
tdoc, ddoc = read_json(H / "tracks" / f"{n}.tracks.json"), read_json(det)
first, last = tdoc["frames"][0]["frame"], tdoc["frames"][-1]["frame"]
segs = segments_of_clip(n, tdoc, ddoc, iter_frames(video, first, last), cfg.appearance, cfg.team)
meta = {"clip": n, "video_sha256": video.meta.sha256, "tracks_sha256": sha256_doc(tdoc), "detections_sha256": sha256_doc(ddoc)}
pickle.dump((meta, segs), open(H / "segs" / f"{n}.pkl", "wb"))
print(n, len(segs), round(time.time() - t0), "s", flush=True)
