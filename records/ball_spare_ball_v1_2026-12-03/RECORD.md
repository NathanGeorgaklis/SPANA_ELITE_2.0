# Ball path rule "spare ball" v1 — measurement record

Design, settings and pass bar: `DESIGN.md` in this folder (written before building). Code: commit 730b344.

## Protocol (written 2026-12-03 BEFORE any run)
Mac, checkout at 730b344 (fast-forwarded on Nathan's approval). Output `~/spana-ball-run/spare/<run>/`. Script
`runs/spare_ball/run.sh` (Mac, not in git). Nothing saved is overwritten or edited.
Per run and clip:
1. `spana.cli ball --tracks <existing player tracks>` on the run's saved ball detections -> `spana.ball` 1.5.0
   (config: this folder's `rule_on.config.yaml` untiled, `rule_on_tiled.config.yaml` tiled; their `ball` and
   `ball_grass` sections are those of the default / tiling config);
2. `spana.cli ball-path` twice on that one ball document: `config/default.yaml` (rule OFF) and
   `rule_on.config.yaml` (rule ON; `ball-path` reads the `ball_path` section only);
3. `tools.ball_score` on both, frozen labels (FRESH_02 / 05 / 07 / 09 v1, FRESH_08 v2, FRESH_03 v2).
Runs and their saved ball detections: v1 untiled (`~/spana-ball-run/ops/v1_untiled`, the re-detection of the
off-grass record), v1 tiled (`tile`), v2a untiled (`v2a`), v2a tiled (`v2a/tile`); FRESH_09 for all four runs from
`ops_f09/<run>`. Player tracks: the existing ones (`<clip>.tracks.json`, FRESH_03 under `unseen/`, FRESH_09 under
`ops_f09/v1_untiled/`); the same tracks for all four runs of a clip. No detector is run.
Saved 1.1.0 paths compared for bar item c: `ops/<run>/<clip>.path_off.json` and `ops_f09/<run>/<clip>.path_off.json`.

How the bar is read:
a. FRESH_09, every run: each still stretch on the spare ball (class FALSE by the labels, on the spare ball's place)
   is `spare_ball`, and no wrong SEEN answer of FRESH_09 with the rule on lies on such a stretch.
b. Per run and clip: every frame scored HIT with the rule off is scored HIT with the rule on (zero lost).
c. Rule off: `frames` and `gaps` equal those of the saved 1.1.0 path.
Also reported, not part of the bar: every `spare_ball` stretch of every run with its class by the labels (REAL /
FALSE / MIXED / UNLABELLED), frames gained (a real ball no longer in CONFLICT with the spare ball), and coverage /
wrong SEEN with the rule on. All six clips are DESIGN clips: whatever the result, it is a regression result.
