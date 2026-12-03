# Ball path rule "off the grass AND still" v1 — measurement record

Design, settings and pass bar: `DESIGN.md` in this folder (written before building). Code: commit 061bfab.

## Protocol (written 2026-12-03 BEFORE any run)
Mac, checkout at 061bfab. Output `~/spana-ball-run/ops/<run>/`. Script `runs/off_pitch_static/run.sh` (Mac, not in git).
Per run and clip:
1. `spana.cli ball --tracks <existing player tracks>` on the run's saved ball detections -> `spana.ball` 1.4.0
   (config: `rule_on.config.yaml` untiled, `rule_on_tiled.config.yaml` tiled; the `ball` and `ball_grass` sections
   are those of the default / tiling config);
2. `spana.cli ball-path` twice on that one ball document: `config/default.yaml` (rule OFF) and
   `rule_on.config.yaml` (rule ON; `ball-path` reads the `ball_path` section only);
3. `tools.ball_score` on both, frozen labels (FRESH_02 / 05 / 07 v1, FRESH_08 v2, FRESH_03 v2).
Runs: v1 tiled (`~/spana-ball-run/tile`), v2a untiled (`~/spana-ball-run/v2a`), v2a tiled (`~/spana-ball-run/v2a/tile`),
v1 untiled (below). Saved paths compared for bar item 3: `tile/`, `v2a/`, `v2a/tile/`, and for v1 untiled `v5/`
(FRESH_02 / 05 / 07 / 08) and `unseen/` (FRESH_03).

DEVIATION from "ball detections reused", for v1 untiled only, stated before running: the saved v1 untiled ball
detections were written before config 2.22.0 and lack the three tile keys, so `spana.cli ball` refuses them (as
INTERFACES says). They are NOT edited. The five clips are detected again with the same model record
(`models/rfdetr_v1.json`), backend local, torch / mps, `config/default.yaml`. If the rule-off path of this run
differs from the saved path, that is reported as a difference of the re-detection, and bar item 3 is then read on
the other three runs; bar items 1 and 2 compare rule on with rule off inside the same run in every case.

How the bar is read:
1. FRESH_08, v1 tiled and v2a tiled: the background object's stretch is `off_pitch_static` and its wrong SEEN are gone.
2. Per run and clip: every frame scored HIT with the rule off is scored HIT with the rule on (zero lost).
3. Rule off: `frames` and `gaps` equal those of the saved 1.0.0 path.
Also reported, not part of the bar: every `off_pitch_static` stretch of every run with its class by the labels
(REAL / FALSE / MIXED / UNLABELLED), and coverage / wrong SEEN with the rule on.
