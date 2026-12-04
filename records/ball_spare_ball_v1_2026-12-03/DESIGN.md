# Ball path rule "spare ball" (v1) — design, settings and pass bar

Written 2026-12-03 BEFORE the rule was built or measured. Owner layer: ball (ball pass + offline ball path).
Decision: DECISIONS 2026-12-03 (Nathan: "then the spare ball rule"; rule form "Add player guard"; pass bar "Accept").
Nathan's rule of 2026-11-29: "a ball first seen standing still and never seen moving (camera-compensated) is a spare
ball and ignored; a ball seen moving that comes to rest is still the match ball; of two balls the one that has
moved wins."

## Why
FRESH_09 (records/ball_off_pitch_static_v1_2026-12-03/RECORD.md): a spare ball lies still ON the grass beside the
goal. The ball path answers it while the match ball is out of the picture and again later: detector v1 untiled (the
adopted configuration) 107 wrong SEEN of 205 answers, v1 tiled 185, v2a untiled 18, v2a tiled 122. It is on the
grass mask, dense and long: neither duration / density nor the off-grass rule can reject it.

## What was looked at first (EXPLORATION on the six labelled clips, saved runs, on the Mac)
Scripts `runs/spare_ball_explore/{explore,links,players,sim,sim_guard}.py` (not in git; read saved runs only).
These six clips are the clips the rule was DESIGNED on; nothing below is a test of it.
1. Whole-stretch extent (the 2b measure) does not work for a long still stretch: during FRESH_09's pan the camera
   estimate reports a small steady zoom, so a carried point drifts (about 69 px over 133 frames); the spare ball's
   stretches show an extent of 6.4-10.5 ball diameters.
2. Movement inside a short window is stable: largest movement within 0.25 s, camera motion removed, in ball
   diameters: spare ball 0.15-1.15; other false still objects 0.06-0.70; real moving stretches mostly >= 2.4.
   But real ball at a player's feet / at rest is just as still: FRESH_02 0.16-1.12, FRESH_05 0.40 and 0.81.
   Stillness alone would delete real ball (49 correct SEEN, v1 untiled).
3. "Never seen moving" as a link test (end of one stretch carried to the start of the next): real still stretches
   lie 0.65-4.93 diameters from a real neighbour at waits of 0.12-0.7 s; the spare ball lies 5.3-6.55 diameters from
   the match ball where the match ball passes it. Zero real ball is lost only with link distance 5.0 and wait 1.0 s
   (17-49 correct SEEN lost at 4.0 / 0.5 s): a setting fitted to the design clips with a 0.4-diameter margin.
4. Nearest observed player box (from the player tracks; 0 = inside a box), in ball diameters, smallest over the
   stretch: every real still stretch 0.0-2.4; the spare ball 28.8-46.2; FRESH_02's false objects under tiling
   0.5-14.7; FRESH_07 / FRESH_08 false objects 3.0-6.3.
5. Simulated: still + not linked to a moving stretch + no player near (10 diameters) removes every spare-ball
   stretch of FRESH_09 in all four runs and loses no correct answer at any link setting tried (2.0 / 0.3 s to
   5.0 / 1.0 s) and any player distance from 6 to 25. With "still" below 1.0 instead of 1.5 it misses three
   spare-ball stretches (1.01, 1.09, 1.15: residual camera drift).
Shown this, Nathan chose the form with the player guard over his rule as stated.

## Rule
A CONFIDENT stretch of the ball path is a spare ball, NOT the ball (`spare_ball`), when all three hold:
1. STILL: its `move_d` is below `ball_path.still_max_move_d`. `move_d` = the largest distance between two of its
   sightings at most `ball_path.still_window_s` apart, the earlier one carried through the ball pass's
   `camera_affine` into the later one's picture, divided by max(`ball.min_diameter_px`, the stretch's median sighting
   diameter).
2. NEVER SEEN MOVING: it is not linked, directly or through a chain of still confident stretches, to a confident
   stretch that is not still. Two confident stretches are linked when one ends before the other starts, no CUT /
   UNKNOWN camera frame lies between, the wait (last sighting of the earlier to first sighting of the later) is at
   most `ball_path.link_max_wait_s`, and the earlier one's last position, carried into the later one's first picture,
   is at most `ball_path.link_max_d` diameters away (the larger of the two stretches' diameters as in 1).
   This is "a ball seen moving that comes to rest is still the match ball", and also keeps a ball at rest that is
   then played (free kick, goal kick).
3. NO PLAYER NEAR: the nearest observed player box was measured on every one of its sightings and on none of them is
   it within `ball_path.spare_min_player_gap_d` diameters (per sighting: distance from the sighting centre to the
   nearest box edge, 0 inside a box, over max(`ball.min_diameter_px`, that sighting's diameter)).
A `spare_ball` stretch covers no frame: NO_BALL / GAP like any stretch that is not the ball, never a position, and
it cannot put the match ball seen at the same time into CONFLICT ("of two balls the one that has moved wins").
Fail closed: the rule only ever removes SEEN answers; a ball document made without player tracks (nothing measured)
blocks it; any single piece of evidence for "in play" (moved, linked to movement, a player near once) keeps the
stretch.

Not covered, on purpose: a false still object next to a player (FRESH_02's jersey object under tiling, the FRESH_08
foot object); a spare ball that a ball boy rolls or carries (it moved, or a person is near; staff are in the player
tracks only if the tracker holds them); a spare ball lying where play passes within the link distance right as a
match-ball stretch ends. Known cost: a match ball lying still with no player within the guard distance for a whole
stretch, never linked to movement (placed for a set piece and left, first seen at rest after a cut) is removed until
it is played; the next moving stretch links back only within `link_max_wait_s`.

## Where
- Ball pass (`spana.cli ball --tracks`; it already reads the observed player boxes): `spana.ball` 1.4.0 -> 1.5.0,
  sighting key `player_gap` = pixels from the sighting centre to the nearest OBSERVED player box of the frame (0
  inside one), capped at the picture diagonal, which is also the value on a frame with no player box; null when the
  pass ran without `--tracks`. Evidence for the offline path only: the tracker is unchanged and never sees it.
- Ball path: `spana.ball_path` 1.1.0 -> 1.2.0, needs a 1.5.0 ball document. Stretch keys `move_d`, `player_gap_d`
  (smallest over the sightings; null when any was not measured), `moved` (not still, or linked as in 2 to a stretch
  that is not still; links exist between confident stretches only) and `spare_ball`. All written rule on or off.

## Settings (config schema 2.23.0 -> 2.24.0), section `ball_path`. STATED PRIORS chosen after the exploration above
(they are informed by the six design clips and are not independent of them; FRESH_10 is the only test)
- `still_window_s: 0.25`, `still_max_move_d: 1.5`: slower than about walking pace (6 diameters / s). Not 1.0: the
  camera estimate's residual drift alone reaches 1.15 on the design clips.
- `link_max_wait_s: 0.5`, `link_max_d: 3.0`: deliberately tight (a loose link keeps a spare ball the match ball
  passes); with the player guard no design-clip result depends on them.
- `spare_min_player_gap_d: 10.0`: about 2 m, a player's reach.
- `spare_ball: false` in config/default.yaml until the pass bar is met.
Measured with ONE setting, no sweep: `rule_on.config.yaml` (default + `spare_ball: true`) and
`rule_on_tiled.config.yaml` (the same + `ball.tile_size_frac` 1.0) in this folder.

## Pass bar (Nathan accepted it; recorded before building)
On the six labelled clips, frozen labels (FRESH_02/05/07/09 v1, FRESH_08 v2, FRESH_03 v2), in all four runs
(detector v1 untiled, v1 tiled, v2a untiled, v2a tiled; saved ball detections and player tracks reused, `ball` and
`ball-path` re-run):
a. the FRESH_09 spare ball is gone: no wrong SEEN answer of FRESH_09 remains on a still stretch lying on the spare
   ball (rule off: v1 untiled frames 63-195 and 256-308, v1 tiled 63-322 and 364-390, v2a untiled 268-294, v2a
   tiled 71-208);
b. ZERO correct SEEN answers lost on any clip in any run, compared with the same run with the rule off;
c. with the rule off, `ball-path` gives the same frames and gaps as the saved 1.1.0 paths.
Meeting a-c is a REGRESSION result on design clips. The rule is switched on in config/default.yaml only after it is
also checked on FRESH_10 (unseen; Nathan labels it): no correct SEEN answer lost there.
It does not change the adoption decision for detector v2a, for tiling or for `off_pitch_static`.
