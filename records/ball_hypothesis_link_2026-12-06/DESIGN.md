# Ball path: a still stretch is "played" when the tracker followed the same ball into movement

Owner layer: ball tracking (offline ball path, `spana/ball/path.py`). Written 2026-12-06 BEFORE any code; rule
chosen by Nathan ("step 3: Option A") after the diagnosis below. Built OFF; he switches it on.

## Diagnosis (FRESH_14, saved documents of `~/spana-ball-run/spare_v2`, rule state of main 44c9b03)

- Frames 0-169: two still confident stretches at once, the match ball at the corner (hypothesis B000001, stretch
  0-169, `move_d` 0.14) and a second ball by the fence (B000002, 0-179, `move_d` 0.19, a person 1.1 diameters
  away, on the grass mask on all 178 sightings). The path is silent (CONFLICT): correct.
- Frames 170-180: the taker covers the match ball. Only the fence ball's stretch covers 170-179, so the path
  answers SEEN with it: the 10 wrong answers. (The online tracker abstains on these frames: AMBIGUOUS.)
- Frames 181 on: the tracker finds the kicked ball again as the SAME hypothesis B000001 (single sightings at 181
  and 183, then a confident moving stretch 185-323). Each rejoin is "far" (20, 5.3 and 4.5 diameters from the
  prediction, limit 3.0), so the path starts new stretches.
- The link of rule 2c does not connect the corner stretch (ends 169) to the flight (starts 185): the wait is
  0.533 s against `link_max_wait_s` 0.5, and the ball is about 11 diameters from where it lay against
  `link_max_d` 3.0. So the corner ball is `moved` false, the fence ball has no moving rival, and neither the
  player guard nor the moving-rival rule removes the fence ball.
- Not a pitch-boundary problem: the grass mask puts the fence ball on the grass.

## Rule ("hypothesis link", switch `ball_path.link_same_hypothesis`, default false)

Two confident stretches of the SAME tracker hypothesis are linked (in the sense of rule 2c (ii)) when one's last
sighting is before the other's first, no CUT / UNKNOWN camera frame lies between, and the wait is at most
`ball_path.link_hypothesis_max_wait_s`. No distance condition: the tracker kept the identity through its own gates
(speed bound, `ball.lost_max_s`), and a kicked ball is far from where it lay. Either order: at rest then played,
or played then at rest. Everything else of 2c is unchanged: a stretch linked to movement is `moved`, so it is
never a spare ball, and it can be the moving rival of another still stretch.

- `link_hypothesis_max_wait_s` = 1.0, set before measuring: it is `ball.lost_max_s`, the time after which the
  tracker itself gives an identity up. Not fitted to FRESH_14 (0.533 s).
- The far-rejoin split of rule 1 stays: what follows a far rejoin must still earn its CONFIDENCE alone. The link
  only says "this still thing was seen being played".
- Evidence written rule on or off: stretch key `hypothesis_link` (true: confident, and such a partner exists).
- Known risk, to be measured: if the tracker hands a spare ball's identity to the match ball passing it, that
  spare ball becomes `moved` and is kept (the behaviour before the spare-ball rules for that stretch).
- No hard-coded clip, frame or position. One switch and one duration in config/. Fail closed: a kept stretch
  that competes with another gives CONFLICT (silence), as before.

## Pass bar (set before measuring; saved ball documents of the 13 labelled clips + 4 window files; scorer of
2026-12-06; rule off = main 44c9b03 with `spare_moving_rival` on)

- a. FRESH_14: no wrong SEEN left on frames 170-179.
- b. No correct SEEN lost on any of the 17 (frame by frame).
- c. Wrong SEEN not higher on any of the 17.
- d. Rule off: frames, gaps and every stretch value equal those of the code before the change (the new key aside).
- Reported, not a bar: correct SEEN gained; in the four unlabelled half files, how many stretches change `moved`
  / `spare_ball` and the SEEN share.
- This is a regression result on design material, not a test of the 2 % bar.
