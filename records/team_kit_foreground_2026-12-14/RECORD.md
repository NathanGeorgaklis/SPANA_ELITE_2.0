# Kit reading without background (Task 1, Part A only), 2026-12-14

Branch `team/kit-foreground-reading` (worktree `runs/wt_unknown_v2`), based on `team/unknown-coverage-v2` 2bb45e7
(not merged into main). Continues `records/team_unknown_coverage_v2_2026-12-14`. **Part A changes nothing in
`spana/` or `config/`.** Scripts here: `foreground.py` (re-reads every evidence crop), `summarise.py` (tables),
`sheets.py` (contact sheets in `sheets/`). Outputs: `dev_segments.json`, `demo_segments.json`, `summary.json` (copies
of `~/spana-unknown-v2/fg/`).

Inputs: DEV tracks of today (`~/spana-unknown-v2/base`), the round-1 raw segments (`~/spana-unknown-v2/diag/segs`),
the frozen DEV side labels through the round-1 units (`dev_units.json`, `tools/team_score.py` units). Demo (looking
only, nothing fitted on it): today's demo half after round 1 (`~/spana-unknown-v2/demo_on`, `teams18.json`).

**Outcome: no reading answers group (e) in a useful amount. Part B is NOT built. Stopped as the task says.**

## 1. Method

Every evidence crop of every team segment was read again five ways and judged against TODAY's fitted kit centres
(the model is not refitted, so the measurement is "what the rule would answer with today's model"):

| reading | pixels used |
|---|---|
| today | the torso band of `appearance` (central 60 % of the width, rows 0.15-0.50) |
| narrow | central 30 % of the width, same rows (less of the box edge) |
| narrow_short | central 30 %, rows 0.20-0.45 |
| bg | today's band minus pixels whose colour bin is background: a bin holding >= 5 % of the RING pixels (a strip 0.25 x box width left and right of the box at torso height, pixels in no detection box) or >= 5 % of the frame's GRASS pixels (`ball_grass` mask, in no box); a frame needs >= 128 kept pixels (= `partial_min_visible_px`) |
| bg_narrow | bg on the narrow band |

The constants (30 %, 0.20-0.45, 5 %, 0.25, 128) are measurement settings fixed before the first score; none is a
config prior. **The re-read reproduces the stored evidence exactly** (max difference 2e-8 on all three DEV matches;
the band's HSV must come from the crop itself, as `torso_descriptor` reads it: OpenCV's whole-frame conversion
differs by one hue step on some pixels).

Person mask from a segmentation model: **not measured. No segmentation model is pinned in the repo or present on
this machine** (models/: RF-DETR detectors, YOLOX, re-ID, DINOv2; no seg weights in the torch / Hugging Face caches
or under the home folder). Using one needs a download, which needs Nathan's OK (section 5).

## 2. Group (e) on DEV: what it is

Outfield (e) units (the scorer's units, round 1): FRESH_02 34, FRESH_05 29, FRESH_07 52, FRESH_08 40 = **155**.

Per segment (own kit = the labelled side; distance = Hellinger of the segment median to that kit centre;
`outlier_distance` 0.45):

| clip | track | units | votes (today) | bg share of band | today | narrow | narrow_short | bg | bg_narrow |
|---|---|---|---|---|---|---|---|---|---|
| FRESH_02 | T000022 | 28 | A 58 / B 5 / abst. 20 | 0.28 | 0.56 | 0.54 | 0.53 | 0.78 | 0.76 |
| FRESH_02 | T000057 | 6 | B 7 / A 1 / abst. 10 | 0.12 | 0.62 | 0.71 | 0.68 | 0.66 | 0.72 |
| FRESH_05 | T000007 | 29 | A 97 | 0.80 | 0.50 | 0.52 | 0.54 | 0.83 | 0.84 |
| FRESH_07 | T000015 | 9 | A 22 | 0.34 | 0.56 | 0.53 | 0.50 | 0.55 | 0.48 |
| FRESH_07 | T000018 | 10 | A 23 | 0.05 | 0.50 | 0.59 | 0.62 | 0.55 | 0.61 |
| FRESH_07 | T000022 | 28 | A 78 | 0.17 | 0.48 | 0.47 | 0.46 | 0.46 | 0.50 |
| FRESH_07 | T000033 | 5 | B 23 | 0.02 | 0.53 | 0.55 | 0.55 | 0.52 | 0.55 |
| FRESH_08 | T000006 | 8 | A 23 | 0.17 | 0.46 | **0.38** | **0.36** | **0.41** | **0.38** |
| FRESH_08 | T000014 | 6 | B 18 | 0.30 | 0.66 | 0.74 | 0.71 | 0.59 | 0.72 |
| FRESH_08 | T000017 | 6 | B 18 | 0.21 | 0.80 | 0.79 | 0.80 | 0.78 | 0.79 |
| FRESH_08 | T000029 | 16 | B 39 | 0.12 | 0.56 | 0.53 | 0.56 | 0.52 | 0.53 |
| FRESH_08 | T000081 | 4 | A 13 | 0.03 | 0.52 | **0.44** | **0.44** | 0.51 | **0.44** |

For comparison, decided players: median background share 0.02 (FRESH_02), **0.48 (FRESH_05)**, 0.02 (FRESH_07/08).

What the sheets show (`sheets/dev_DEV_G*_e.jpg`: band in yellow, pixels the bg reading removes in magenta):
- **FRESH_02 T000022**: a light-blue shirt in front of blue boards. The boards are in the ring, so the bg reading
  removes the shirt itself (distance 0.56 -> 0.78). Background IS in the band here, but it has the kit's colour.
- **FRESH_05 T000007**: a pale kit; washed-out grass falls in the same low-saturation bins, so the bg reading removes
  almost the whole band (0.80) and the distance gets worse (0.50 -> 0.83). The same happens to the DECIDED players of
  FRESH_05 (median own distance 0.20 -> 0.57): the colour model cannot tell this kit from the pitch.
- **FRESH_07 / FRESH_08**: the band is mostly shirt already (background share 0.02-0.34). The crops are motion-smeared
  (FRESH_07 has strong streaking) or washed out by light; a few are side-on or bent (aspect 1.6-1.9).

Sorted (first match, record-only heuristics in `summarise.py`: other = labelled non-player; pose = box aspect < 1.6;
background = background share >= 0.25; blur = Laplacian variance < 0.5 x the clip's decided median; light = band
brightness more than 40 from the team's decided median), outfield units: **background 66** (FRESH_02 28, FRESH_05 29,
FRESH_07/08 9), **unexplained 83** (FRESH_02 6, FRESH_07/08 77), pose 6. By eye, the 66 "background" units are the
two cases above where the "background" has the kit's colour, and the 83 "unexplained" are motion blur and strong
light: the Laplacian and brightness heuristics do not separate them because the whole of FRESH_07 is blurred and
bright. True other colours (labelled referees / keepers in (e)): 198 units, kept apart.

## 3. Readings compared on DEV (right / wrong against the labels; pooled over the three matches)

"(e) answered" = the rule of Part B as the task prefers it (the reading used only on segments that today are
UNKNOWN colour outliers; rule 4 unchanged: inside `outlier_distance`, `min_votes`, `min_vote_share`).

| reading | (e) units inside own kit | (e) answered right / wrong | non-player units inside any kit (of 271 in 18 segments) | team answers on non-players | decided segments that would change if the reading replaced today's everywhere (of 142, not counting the 32 short-evidence answers) |
|---|---|---|---|---|---|
| today | 0 | 0 / 0 | 0 | 0 | 0 |
| narrow | **12** | 12 / 0 (2 segments) | **0** | **0** | 7 (to outlier), no team flips |
| narrow_short | 12 | 12 / 0 | 0 | 0 | 22 (to outlier), no team flips |
| bg | 8 | 8 / 0 (1 segment) | 0 | 0 | 17 (to outlier; 14 of them FRESH_05), no team flips |
| bg_narrow | 12 | 12 / 0 | 0 | 0 | 24 (to outlier), no team flips |

- Best case: **12 of 155 (e) units (8 %), two segments, both on FRESH_08** (T000006, T000081). Nothing on the other
  three clips.
- Non-players stay far from every kit under every reading (nearest 0.64 on DEV), so no reading answers a referee or a
  keeper. But no reading brings the outfield (e) players in either.
- Point 3 of the task (decided answers unchanged): with the reading used only on today's outliers, decided answers
  cannot move by construction. Used everywhere, every reading would turn 7 to 24 decided segments into outliers (none
  into the other team). The fitted model would also have to be refitted for bg / bg_narrow: on FRESH_05 they take the
  kit away from decided players too.
- Cost: the bg reading needs a grass mask per frame (one HSV conversion, a close and a hull) and a ring per box;
  about 0.1 s per frame on DEV at 1080p, decoding included (`foreground.py` log). The narrow band costs nothing.

## 4. Demo (looking only, 3-minute piece, today's tracks after round 1)

59 (e) segments on the demo piece, 10,651 observed rows (8,899 without the detector-hint proxy, as in round 1).
Median distance to the nearer kit: today 0.55, narrow 0.56, narrow_short 0.61, **bg 0.70, bg_narrow 0.72**. Inside a
kit: narrow 2 of 59 segments (answered 1, 76 rows = 1.3 s), bg 2 (227 rows), bg_narrow 3 (711 rows = 11.9 s of
148 s). Keeper slots and role segments: the nearest stays outside every kit (today 0.48, narrow 0.50, bg 0.74).

By eye (`sheets/demo_e.jpg`, one crop per segment): the demo (e) group is the **dark-green kit on green grass** (the
grass bins remove the shirt: magenta on nearly every green shirt), **heavy motion blur** (about 18 of the crops),
**players bent over or on the ground** (about 6), **broadcast head close-ups and slivers at the picture edge**
(about 5), and referees / yellow-kit people the proxy flags (about 16). Background mixed into the band is not the
main cause anywhere. `sheets/demo_keepers_roles.jpg`: every keeper slot and role crop, none inside a kit.

## 5. Recommendation

1. **Build nothing from this Part A.** The colour-based background model fails exactly where background matters:
   when the background has the kit's colour (blue boards behind a light-blue shirt, washed-out grass and a pale kit,
   green grass and a green kit) it removes the shirt, not the background. The narrow band answers 12 DEV units (2
   segments, one clip) and about 1 s of the demo. That is too little for a new reading, a schema bump and a
   one-run decision on two segments. The stop rule applies in substance; Nathan can overrule and ask for the
   narrow-band rule as Part B (12 right / 0 wrong / 0 non-players on DEV, stated above).
2. **What would answer (e) is a mask by SHAPE, not by colour**: a person segmentation model, so that board and grass
   pixels are left out even when they share the kit's colour. None is local. Candidate, to be approved before any
   download: an instance-segmentation model run on the detector's boxes (for example an RF-DETR segmentation
   checkpoint, which the pinned `rfdetr` 1.12.1 package can load, or a YOLO segmentation checkpoint). Why: the same
   five-reading measurement with a mask would show whether masked pixels bring (e) inside its kit; cost to be
   measured per frame (only the evidence frames of outlier segments need it).
3. Blur, light and pose (most of FRESH_07/08 and much of the demo) are not a background problem at all: no pixel
   selection fixes a smeared or washed-out shirt. Those stay UNKNOWN, which is the right answer under the
   wrong-is-worse rule.

## 6. Finding for tracking: group (c), crowd frames outside a voting run (not built, not in this task)

Group (c): 127 s on the demo (start 75.9 s, between 7.3 s, end 43.6 s; round-1 record), 83 DEV units (start 46,
between 6, end 31). These are rows of an IDENTITY_UNCERTAIN stretch before the stretch's first clean kit frame, after
its last, or between two runs. The decision of 2026-12-10 forbids carrying a kit answer across them, rightly: the
tracker doubts which person the box is. What a tracking task would need to give the team layer, per uncertain row:
- whether the BODY is unambiguous on that row (no rival detection overlapping the box, no swap candidate), as
  opposed to the identity being in doubt since an earlier crowd. Most `c_start` rows are the first rows after a crowd,
  where the box is already a single body again but the episode has not been resolved;
- or an earlier resolution of the episode (the settle rule ends it only when the rivals are told apart), so that the
  rows become CERTAIN and the existing CERTAIN rules answer them.
With either, the team layer could answer such rows from the stretch's own kit votes, still never across a row where
the body is ambiguous. Measure on the DEV labels before any rule.
