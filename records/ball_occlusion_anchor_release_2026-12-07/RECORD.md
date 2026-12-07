# Ball occlusion inference: release the anchor when the ball leaves, stop inferring off-picture

CODE TASK of 2026-12-07 (Nathan). Owner: ball tracking, the `ball-state` stage only. Branch
`ball/occlusion-anchor-release` from `ball/occlusion-inference` at 5bc0b49.

## Acceptance bar (Nathan; written here BEFORE any diagnosis or measurement; not to be changed afterwards)

On the 23 DEV files (all design material), `ball_occlusion.enabled` on:

1. Checkable inferred frames with the label inside the uncertainty region: >= 90 %, for anchored and for free
   separately; each must pass on its own.
2. Wrong anchor: <= 2 % of anchored occlusions.
3. Inferred positions on frames labelled OUT: 0.
4. SEEN frames, positions and path score identical off vs on.

Coverage is not a bar: fewer inferred frames with more UNKNOWN / LOST is acceptable, confidently wrong is not.

Definitions, fixed with the bar, exactly those of `records/ball_occlusion_inference_2026-12-07/RECORD.md`:
- Checkable frame: the label is VISIBLE, the path does not answer SEEN, the stage gives an inferred position.
  Inside = the distance from the inferred centre to the label box centre is at most the frame's `radius`.
  Baseline: anchored 198 / 389 = 51 %, free 195 / 255 = 76 %.
- Wrong anchor: `wrong_anchor` true over the ANCHORED occlusions where the ball was SEEN again (the only ones
  where it can be told). Baseline 50 / 954 = 5.2 %.
- OUT: an inferred position on a frame labelled OUT. Baseline 34.

If the bar is not met: reported item by item, and the task stops there.
