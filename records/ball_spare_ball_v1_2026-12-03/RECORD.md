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

## Result (measured 2026-12-03 on the Mac, checkout 730b344; frozen labels; 1566 scored frames per run)
Outputs `~/spana-ball-run/spare/<run>/` (`<clip>.ball.json` 1.5.0, `path_off.json`, `path_on.json`, `score_off.json`,
`score_on.json`); log `runs/spare_ball/run.log`; comparison `runs/spare_ball/analyse.py` (Mac, not in git). The
protocol was followed without deviation.

| run | wrong SEEN, rule off -> on (clips 02 / 05 / 07 / 08 / 03 / 09) | correct SEEN lost | correct SEEN gained | pooled coverage off -> on | rule off = saved path |
|---|---|---|---|---|---|
| v1 untiled (adopted) | 0 / 0 / 0 / 0 / 1 / 107 -> 0 / 0 / 0 / 0 / 1 / **0** | 0 | 1 | 0.616 -> 0.617 | yes, all 6 |
| v1 tiled | 42 / 0 / 0 / 17 / 1 / 185 -> **31** / 0 / 0 / 17 / 1 / **0** | 0 | 108 | 0.582 -> 0.674 | yes, all 6 |
| v2a untiled | 0 / 0 / 0 / 10 / 3 / 18 -> 0 / 0 / 0 / 10 / 3 / **0** | 0 | 3 | 0.679 -> 0.681 | yes, all 6 |
| v2a tiled | 0 / 0 / 0 / 18 / 2 / 122 -> 0 / 0 / 0 / 18 / 2 / **45** | 0 | 16 | 0.688 -> 0.702 | yes, all 6 |

b. MET: correct SEEN lost 0 in all 24 run x clip pairs.
c. MET: rule off, frames and gaps equal the saved 1.1.0 paths in all 24 pairs.
a. MET in v1 untiled, v1 tiled and v2a untiled: every still stretch on the spare ball is `spare_ball` and FRESH_09
   has no wrong SEEN left (107 -> 0, 185 -> 0, 18 -> 0).
   v2a tiled: MET AS WRITTEN, BUT THE SPARE BALL IS NOT GONE. The still stretch (frames 71-208, 83 sightings) is
   removed and no wrong SEEN is left on it; 45 wrong SEEN remain (frames 235, 272-321) on ANOTHER stretch, frames
   193-321: one hypothesis that is the match ball (42 labelled hits) and then sits on the spare ball (72 labelled
   wrong sightings) without a break. The stretch as a whole moved (move_d 8.6), so the rule keeps it. This is the
   ball tracker handing one hypothesis from the match ball to the spare ball inside the re-acquisition distance;
   the stretch rule cannot split a stretch. v2a and tiling are not adopted.
Read plainly: in the adopted configuration (v1 untiled) the six labelled clips now have 1 wrong SEEN of 731 answers
(FRESH_03), from 108 of 837. This is a REGRESSION result on the clips the rule was designed on, not a test.

Removed stretches, all runs (all class FALSE by the labels, none REAL or MIXED):
- FRESH_09 spare ball: v1 untiled 63-195 (move_d 1.09, player 33.9 d) and 256-308 (0.24, 29.6); v1 tiled 63-322
  (1.15, 28.8) and 364-390 (0.15, 46.2); v2a untiled 268-294 (0.22, 30.0); v2a tiled 71-208 (1.01, 34.4).
- FRESH_02 v1 tiled, the still object at x 1494-1635: 1-85 (0.25, 14.7), 104-128 (0.22, 11.4), 149-178 (0.19, 11.7).
  Removing them took the real ball out of CONFLICT: 24 correct SEEN gained, wrong 42 -> 31.
Kept because a player is near (still, never linked to movement): the real ball at a player's feet on FRESH_02
(move_d 0.16-1.12, player 0.0-2.4 d) and FRESH_05 (0.40, 0.81; player 0.0); and, as designed, the false objects next
to a player: FRESH_02 v1 tiled 203-385 (player 0.5-6.0 d; 31 wrong), FRESH_08 v1 tiled 313-331 (6.3 d; 17), v2a
tiled 287-320 (3.0 d; 18), FRESH_07 v2a tiled 55-84 (3.6 d; no SEEN wrong). FRESH_08 v2a untiled 277-296 moves
(5.1): 10 wrong, untouched.
Margins on these clips (not fitted after the fact, settings unchanged): still 1.15 at most among removed vs 1.5;
player distance of removed 11.4 at least vs 10.0, of kept real ball 2.4 at most. The 11.4 / 11.7 of FRESH_02's
tiled object are close to the setting.

NOT DECIDED: `ball_path.spare_ball` stays false. Next by the bar: FRESH_10 (unseen; Nathan labels it), no correct
SEEN lost there.

## Unseen clip FRESH_10 — protocol (written 2026-12-04 BEFORE any run on the clip)
FRESH_10_G3_5103_crowded_setpiece_cluster: never run through the detector, the ball pass or the path before.
Ball labels v1 by Nathan, every frame (391 frames: VISIBLE 376, HIDDEN 15, OUT 0, UNSURE 0, no other ball boxed),
frozen on the Mac 2026-12-04 before any inference; sha256 bff5efa7...03b3d9; in git (Mac commit 230655e, picked
onto this branch). Nathan's description of the clip: a dead-ball situation, a player with the ball at his feet
waiting to take a free kick.
What this clip can and cannot test, stated before running: it has no spare ball (none boxed), so it cannot show the
rule REMOVING a spare ball; it tests the other side, the one the bar asks for: a real ball lying still next to a
player must be KEPT. If the rule removes nothing here the bar is met, and that is evidence of "does no harm on a
still match ball", not of benefit.
Mac, checkout 730b344. Output `~/spana-ball-run/spare_f10/<run>/`, script `runs/spare_ball/run_f10.sh` (not in git).
Per run (v1 untiled, v1 tiled, v2a untiled, v2a tiled; settings and configs as in the protocol above):
1. `spana.cli detect --backend local` (model record `models/rfdetr_v1.json` / `models/rfdetr_v2a.json`, torch / mps,
   config `rule_on.config.yaml` / `rule_on_tiled.config.yaml`), person view + ball view;
2. player tracks once, from the v1 untiled person view, `config/default.yaml`; used by all four runs;
3. `ball --tracks`, `ball-path` rule off and rule on, `tools.ball_score` on both, labels v1.
ONE setting, no sweep; no setting is changed after seeing the result.
How it is read: BAR = no frame scored HIT with the rule off is not HIT with the rule on, in the adopted
configuration (v1 untiled) and reported for all four runs. Also reported: every `spare_ball` stretch with its class
by the labels, wrong SEEN and coverage off / on, and the 95 % upper bound on wrong SEEN of this one clip next to
the ball bar of 2026-11-23 (<= 2 %; one clip does not decide that bar).

## Unseen clip FRESH_10 — result (measured 2026-12-04 on the Mac, checkout 730b344; labels v1; 391 scored frames)
Outputs `~/spana-ball-run/spare_f10/<run>/`; log `runs/spare_ball/run_f10.log`; comparison
`runs/spare_ball/analyse_f10.py` (Mac, not in git). Protocol followed without deviation; no setting changed.

| run | correct SEEN off -> on | lost | wrong SEEN off -> on | coverage off = on | 95 % upper bound on wrong SEEN (this clip) | `spare_ball` stretches |
|---|---|---|---|---|---|---|
| v1 untiled (adopted) | 55 -> 55 | 0 | 1 -> 1 | 0.146 | 8.2 % (1 of 56) | 0 |
| v1 tiled | 119 -> 119 | 0 | 0 -> 0 | 0.316 | 2.5 % (0 of 119) | 0 |
| v2a untiled | 50 -> 50 | 0 | 1 -> 1 | 0.133 | 9.0 % (1 of 51) | 0 |
| v2a tiled | 76 -> 76 | 0 | 21 -> 21 | 0.202 | 29.7 % (21 of 97) | 0 |

BAR MET: no correct SEEN lost in any run. The rule removed nothing; the paths with the rule on and off are the same.
What that is evidence of, as stated before the run: no harm on a still match ball next to a player, NOT benefit
(the clip has no spare ball). It is not a trivial pass, though: in v1 untiled and v1 tiled EVERY confident stretch
on the real ball is still and never linked to movement (`move_d` 0.15-0.46, `moved` false; v1 untiled frames
90-117, 163-189, 196-212; v1 tiled 90-117, 157-243, 281-304). They are kept only because a player box is at the
ball (`player_gap_d` 0.0). Nathan's rule as stated (still + never seen moving, no player guard) would have removed
all of them: 55 of 55 correct SEEN in v1 untiled, 119 of 119 in v1 tiled. The guard chosen on 2026-12-03 is what
kept the match ball on the one unseen clip.
Evidence of BENEFIT remains FRESH_09 and FRESH_02 (tiled) only, both design clips.

Other things this clip shows (not about the rule):
- coverage is low on a dead ball at a player's feet in a crowd: the adopted configuration answers 56 of 391 frames
  (ball labelled VISIBLE on 376); tiling doubles it (119) with no wrong answer here;
- v2a tiled: 20 wrong SEEN on two false stretches that move (frames 265-281, 298-317; `move_d` 5.6 and 1.8, at a
  player); not a spare ball, not this rule's ground;
- the ball bar (<= 2 % at the 95 % bound, unseen clips) is not shown by this clip in any run: 1 wrong of 56 gives a
  bound of 8.2 %; the clip is too short to decide it.

NOT DECIDED: `ball_path.spare_ball` is still false. The recorded pass bar is met in full (a-c on the design clips;
FRESH_10 unseen); switching it on is Nathan's decision. No unused labelled clip is left.
