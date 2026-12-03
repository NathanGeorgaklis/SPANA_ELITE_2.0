# Ball path rule "off the grass AND still" (v1) — design, settings and pass bar

Written 2026-12-03 BEFORE the rule was built or measured. Owner layer: ball (ball pass + offline ball path).
Decision: DECISIONS 2026-12-03 (Nathan: "let's go with the grass check", then "Off grass AND still").

## Why
Checks G / H (records/detector_retrain_task5_2026-12-02/RECORD.md): on FRESH_08 the ball path accepts a false
object in the background behind the advertising boards, with detector v1 tiled (17 wrong SEEN) and with v2a tiled
(18 wrong SEEN, another spot). Both are dense and long, so duration / density cannot reject them.

## What was looked at first (EXPLORATION, design clips only, nothing tuned)
Grass mask = `spana.dataset.prefilter.grass_mask` with the `prelabel.grass` values as they are. On the Mac, on the
five labelled DEV clips and the saved runs (v1 tiled, v2a untiled, v2a tiled):
- labelled VISIBLE ball centre on the mask: FRESH_02 112/129, FRESH_05 130/130, FRESH_07 124/124, FRESH_08 92/162
  (ball in the air), FRESH_03 373/373;
- FRESH_08 real stretches are partly or fully OFF the mask (frames 19-54: 0.32-0.38 of sightings on the mask;
  128-156: 0.00), so "off the grass = not the ball" alone would delete real ball;
- both background objects: 0.00 on the mask, and after camera motion is removed they move 0.9-3.2 px = 0.1-0.2
  ball diameters; real stretches move 20.5-79 diameters;
- the object at a player's foot (v2a untiled, frames 277-296) and every FRESH_02 false stretch are 1.00 on the mask.
These five clips are the clips the rule was designed on: the numbers above are NOT a test of it.

## Rule
A stretch of the ball path is NOT the ball (`off_pitch_static`) when
1. every one of its sightings was measured and NONE is on the grass mask (sighting centre, clamped to the picture), and
2. its extent is below `ball_path.static_max_extent_d` ball diameters.
Extent: every sighting centre of the stretch carried through the ball pass's `camera_affine` into the picture of the
stretch's last sighting; the largest distance between any two of them; divided by max(`ball.min_diameter_px`, median
sighting diameter of the stretch). A stretch never spans a CUT / UNKNOWN camera frame, so the chain is defined.
An `off_pitch_static` stretch covers no frame: its frames are NO_BALL / GAP like those of any other stretch that is
not the ball, never a position, and it cannot put a real ball seen at the same time into CONFLICT.
Fail closed in both directions that exist here: a sighting whose grass was not measured blocks the rule (no answer is
removed on missing evidence); the rule only ever removes SEEN answers, it never adds one.

Not covered, on purpose: a false object ON the grass (the foot object, FRESH_02's jersey) and a false object that
moves. A ball at rest on the grass (free kick, corner) is on the mask and is kept. A real ball lying still OFF the
mask (behind the goal line outside the grass hull, on a running track) would be removed: it is not in play there.

## Where
- Ball pass (`spana.cli ball`, it has the pictures): grass mask per frame with sightings, `on_grass` per sighting.
  `spana.ball` 1.3.0 -> 1.4.0: sighting key `on_grass` (true / false / null = not measured), top-level
  `grass_config` (the settings used, or null). The tracker itself is unchanged: grass is evidence for the offline
  path, never an online gate (a real ball in the air is off the mask).
- Ball path: `spana.ball_path` 1.0.0 -> 1.1.0, needs a 1.4.0 ball document. Stretch keys `on_grass` (sightings on the
  mask, null when any was not measured), `extent_d`, `off_pitch_static`. Both numbers are written for every stretch,
  rule on or off.

## Settings (config schema 2.22.0 -> 2.23.0), all STATED PRIORS, none fitted
- New section `ball_grass`: `hsv_lower [30, 40, 30]`, `hsv_upper [90, 255, 255]`, `close_frac 0.03`,
  `min_component_frac 0.02`, `convex_hull true`, `dilate_frac 0.01` = the `prelabel.grass` values of
  config/roboflow.yaml, copied: `prelabel.grass` stays pre-labels only and may change without moving the ball path.
- `ball_path.static_max_extent_d: 1.0`: "did not move by its own size". A prior, NOT fitted to the 0.2 vs 20.5 gap
  seen on FRESH_08.
- `ball_path.off_pitch_static: false` in config/default.yaml until the pass bar is met (like `ball.tile_size_frac`).
  Measured with ONE setting, no sweep: `rule_on.config.yaml` (default + rule on) and `rule_on_tiled.config.yaml`
  (default + rule on + `ball.tile_size_frac` 1.0) in this folder.

## Order of the parked rules (DECISIONS 2026-11-29 put the spare-ball movement rule first)
This rule takes the grass part of parked item 2 and the "does not move" part of parked item 1, for OFF-grass
objects only. A movement rule for objects ON the grass (spare ball, cone, penalty spot) and the pitch-lines layer
stay parked.

## Pass bar (recorded before building)
On the five labelled DEV clips, frozen labels (FRESH_02/05/07 v1, FRESH_08 v2, FRESH_03 v2), in all four saved runs
(detector v1 untiled, v1 tiled, v2a untiled, v2a tiled; ball detections reused, `ball` and `ball-path` re-run):
1. both background objects are gone: FRESH_08 v1 tiled (17 wrong SEEN) and v2a tiled (18 wrong SEEN) each lose that
   object's wrong SEEN answers;
2. ZERO correct SEEN answers lost on any clip in any run, compared with the same run with the rule off;
3. with the rule off, `ball-path` gives the same frames and gaps as the saved 1.0.0 paths (the new ball document
   changes nothing else).
Meeting 1-3 is a REGRESSION result on design clips. The rule is switched on in config/default.yaml only after it is
also checked on an unseen clip Nathan labels (FRESH_09 or FRESH_10): no correct SEEN answer lost there.
It does not change the adoption decision for detector v2a or for tiling.
