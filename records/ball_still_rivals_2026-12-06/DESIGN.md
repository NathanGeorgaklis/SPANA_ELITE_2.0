# Ball path: two still balls, neither seen played - silence for both, also when one is alone in the picture

Owner layer: ball tracking (offline ball path, `spana/ball/path.py`). Written 2026-12-06 BEFORE any code; rule
chosen by Nathan ("Option D") after the hypothesis link failed its pass bar
(`records/ball_hypothesis_link_2026-12-06/RECORD.md`). Built OFF; he switches it on.

## Why

FRESH_14: the match ball at the corner and a second ball by the fence are both still, both kept, both confident,
for 170 frames. The path is silent there (CONFLICT), correctly: it cannot tell which is the match ball. Then the
taker covers the match ball for 10 frames and the path answers with the fence ball, only because it is the one
stretch left. Nothing was learned in those frames: one of two indistinguishable still balls going out of sight
does not make the other the match ball.

## Rule ("still rivals", switch `ball_path.still_rivals_silent`, default false)

- A ball-answer stretch (confident, not off_pitch_static, not spare_ball) that is not `moved` is a STILL RIVAL
  (`still_rival`, written for every stretch, rule on or off) when another ball-answer stretch that is not `moved`
  shares at least one frame with it (first-to-last frame ranges intersect).
- With the switch on, a still rival answers on NONE of its frames: every frame it alone covers is UNKNOWN /
  CONFLICT (no position), like the frames it shares. It still counts as covering its frames, so a frame it
  shares with any other ball-answer stretch stays CONFLICT, and a gap across its frames is of kind CONFLICT, never
  OPEN.
- A stretch that is `moved` (it moved, or is linked to movement by rule 2c) is never a still rival: a ball at rest
  that is then played inside the same stretch, or linked to its flight, answers as before.
- No threshold, no hard-coded clip, frame or position. Fail closed: the rule can only turn SEEN into UNKNOWN.

## Pass bar (set before measuring; saved ball documents of the 13 labelled clips + 4 window files; scorer of
2026-12-06; rule off = `ball/hypothesis-link` c2fbb20 with its switch off, i.e. the results of main 44c9b03)

- a. FRESH_14: no wrong SEEN left on frames 170-179.
- b. No correct SEEN lost on any of the 17 (frame by frame).
- c. Wrong SEEN not higher on any of the 17 (cannot rise by construction; checked).
- d. Rule off: frames, gaps and every stretch value equal those before the change (the new key aside).
- Reported, not a bar: how many stretches are still rivals; in the four unlabelled half files, the frames that
  turn from SEEN to UNKNOWN and the SEEN share.
- A regression result on design material, not a test of the 2 % bar.
