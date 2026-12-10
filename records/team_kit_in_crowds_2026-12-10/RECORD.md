# Team kit reading in crowds (partial evidence), 2026-12-10

Branch `team/kit-in-crowds` (based on `identity/reentry-after-uncertain`, 642a734). Pass bar and both thresholds:
`docs/DECISIONS.md` 2026-12-10, committed (3de9c03) before any code or config change. Config 2.37.0 (2.36.0 is
used by the unmerged `tracking/crowd-continuity`), `spana.teams` 1.4.0.

## Finding

`segments_of_clip` dropped every row whose box overlaps another detection by IoU > `appearance.clean_max_iou`
(0.05), whole. In a crowd almost every box does, so tracks there collect no kit evidence (TOO_FEW_CLEAN_FRAMES)
and uncertain stretches get no run.

## Rule (`team.partial_evidence: true`)

Such a row gives PARTIAL evidence: the same torso band and hue-saturation histogram, over the pixels that no
other detection box of the frame covers (`spana.appearance.torso_descriptor_visible`), when that part is at
least `partial_min_visible_share` 0.50 of the band and `partial_min_visible_px` 128 pixels. Guards:
1. sampled apart from clean evidence and never in the match model;
2. consulted only where clean evidence alone gives no eligible segment (a CERTAIN segment with too few clean
   frames; an uncertain stretch none of whose clean runs is eligible); answers from clean evidence are never
   recomputed;
3. a segment that used it is TEAM_A / TEAM_B by the unchanged vote rule on clean + partial evidence, or UNKNOWN;
   never a role. The validator refuses a role on a segment with `partial_evidence_frames` > 0.
Both thresholds are stated priors, not tuned.

## DEV result (`run_dev.sh`, tracks `~/spana-track-settle-run/on_final`; `before/`, `after/` score files)

Before = the stored run of `records/team_uncertain_2026-12-10` (same tracks, team code unchanged since).

| | before | after |
|---|---|---|
| wrong team / wrong role answers | 0 / 0 | **0 / 0** |
| fitted model block, 3 matches | | **identical** |
| frames with a decided label before that changed label | | **0** |
| FRESH_02 answered / coverage | 753 / 0.800 | 809 / 0.860 |
| FRESH_05 answered / coverage | 376 / 0.841 | 376 / 0.841 |
| FRESH_07 answered / coverage | 875 / 0.760 | 890 / 0.773 |
| FRESH_08 answered / coverage | 375 / 0.538 | 441 / 0.633 |
| answered, all clips | 2,379 | 2,516 (+137) |
| uncertain segments answered / all | 12 / 148 | 23 / 154 |
| bound DEV_G1 / G2 / G3 | 0.0040 / 0.0079 / 0.0024 | 0.0037 / 0.0079 / 0.0023 |

UNKNOWN reasons (labelled units), before to after:

| clip | TOO_FEW_CLEAN_FRAMES | OUTSIDE_SEGMENT | COLOUR_OUTLIER | others |
|---|---|---|---|---|
| FRESH_02 | 63 to 24 | 87 to 70 | 4 to 4 | unchanged |
| FRESH_05 | 5 to 5 | 13 to 13 | 0 | unchanged |
| FRESH_07 | 55 to 60 | 64 to 39 | 0 to 5 | unchanged |
| FRESH_08 | 154 to 77 | 102 to 79 | 12 to 46 | unchanged |

**Pass bar MET** (a) 0 / 0, (b) model identical, (c) no decided label changed. The key ships ON.

Segments that used partial evidence: DEV_G1 12 (7 answered), DEV_G2 0, DEV_G3 66 (12 answered; 49 still too few
frames, 5 colour outliers).

## Read with caution

- The gain is real but partial: FRESH_08 is still at 0.63. Of 78 segments that tried partial evidence, 19 got an
  answer; most of the rest still have too few usable frames (the visible part is under half the band, or the
  stretch is short).
- FRESH_08: COLOUR_OUTLIER 12 to 46 units. Partial crops there often match neither kit (mixed pixels of an
  undetected or loosely boxed neighbour, or background). The rule fails closed on them: UNKNOWN, not the nearest
  team.
- DEV_G2's bound stays above 0.005 (0.0079, identical answers; too few answers for the bound, as before).
- 0 wrong on 137 new labelled answers gives a one-sided 95 % bound of about 2.2 % on the NEW answers alone.
- DISCLOSED: one run decided. After it, the model block's `outlier_segments` counter was found to count one
  partial-evidence segment (DEV_G3 10 to 11; clusters, separation and trimmed segments identical); the counter
  was restricted to clean-evidence CERTAIN segments and the run repeated: all segments identical to the first run.

## Demo look (not a measurement, nothing fitted on it)

See `docs/STATUS.md` for the counts of the re-render.

## Tests

`tests/test_teams.py` (23, 4 new): an overlapped box is read from its uncovered part and the model and all old
answers are unchanged; clean evidence is never recomputed; partial evidence never gives a role and the validator
holds it to that; the visible-part thresholds and config checks. Full suite: 1,036 passed, 14 skipped.
