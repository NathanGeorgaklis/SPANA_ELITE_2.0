# Ball path rule "spare ball", addition "moving rival" — design and pass bar (written BEFORE any code)

Asked by Nathan 2026-12-06: shown that the tighter guard is contradicted by the evidence, he chose "Movement rule
only". Evidence: `records/ball_unseen_g2_2026-12-04/RECORD.md` (result, diagnosis, evidence on the guard).

## Rule
One match ball. A confident stretch is a spare ball (`spare_ball`), and covers no frame, also when
(i) it is still and not `moved` (exactly as in rule 2c: `move_d` below `still_max_move_d`, and not linked
    directly or through still stretches to a stretch that moved), AND
(ii) it has a MOVING RIVAL: another confident stretch that is `moved` (not `off_pitch_static`) shares at least
    one frame with it (their first-to-last frame ranges intersect).
The player guard (`spare_min_player_gap_d`) does not apply to this case, and no player distance is needed.
Everything else of rule 2c is unchanged: a still stretch with no moving rival is still judged by the guard.
Why it should hold: of two things confidently tracked at the same moment, one lying still that has never been
seen moving and one that moves, the match ball is the moving one. A ball that moved and came to rest is `moved`
and is never removed by this; it can itself be the rival of a spare ball.

## Settings
One switch, no new threshold: `ball_path.spare_moving_rival` (bool). Built OFF; `config/default.yaml` keeps it
off until Nathan switches it on after the measurement. Formats: config 2.25.0; `spana.ball_path` 1.3.0 with the
stretch key `moving_rival` (true / false for every stretch, rule on or off). Rule on needs `spare_ball` on.

## Known risk, accepted with the choice
Where a real dead ball and another confidently MOVING object overlap, today's answer is CONFLICT (silence). With
the rule the dead ball is removed and the moving object is answered. Not seen on any labelled clip.

## Pass bar (recorded before building or measuring)
Material: all 13 labelled clips (FRESH_02 / 05 / 07 / 09 / 10 / 11-16 v1, FRESH_08 v2, FRESH_03 v2) and the four
second-half files with their window labels, adopted configuration (detector v1, untiled), the SAVED ball
documents (`ball --tracks` output; nothing is re-detected or re-tracked); `ball-path` rule off and rule on;
`tools.ball_score`.
a. The four FALSE stretches named in the evidence that have a moving rival are `spare_ball` with the rule on
   (FRESH_13 5-314, G2H2_S0 740-858, G2H2_S2 6678-6802, G2H2_S3 11496-11558), and no wrong SEEN answer remains
   on their frames.
b. Per clip / file: every frame scored HIT with the rule off is HIT with the rule on (zero correct SEEN lost).
c. Per clip / file: wrong SEEN with the rule on is not higher than with the rule off.
d. Rule off: frames and gaps of every path equal those of today's saved path.
Reported, not part of the bar: wrong SEEN and coverage before / after per clip and pooled; correct SEEN gained
(frames freed from CONFLICT); over the whole unlabelled half, the stretches removed (count, seconds) and the
change in the share of frames SEEN.
What a pass means: a REGRESSION result on the material the rule was designed from. It does not show the 2 % ball
bar; that needs new unseen footage. Known to remain: FRESH_14's ball behind the fence (no moving rival).
