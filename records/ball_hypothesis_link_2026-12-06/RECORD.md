# Ball path "hypothesis link" - measurement record

Design and pass bar: `DESIGN.md` in this folder (written before code). Measured 2026-12-06 on the Mac with the code
of commit 09573dd exported next to the data (the checkout itself untouched), script
`runs/unseen_g2/measure_hyplink.py` (Mac, not in git), output `~/spana-ball-run/hyplink/`. Saved ball documents;
`ball-path` with `config/default.yaml` (rule off) and `rule_on.config.yaml`; scorer of 2026-12-06. Nothing
re-detected or re-tracked. Protocol followed without deviation.

RESULT: PASS BAR NOT MET (item c). The rule stays OFF.

| clip / file | wrong / SEEN answers, off -> on | correct SEEN off -> on | lost | gained |
|---|---|---|---|---|
| FRESH_09 | 0 / 99 -> 32 / 131 | 99 -> 99 | 0 | 0 |
| FRESH_14 | 11 / 192 -> 1 / 351 | 181 -> 350 | 0 | 169 |
| the other 15 | unchanged | unchanged | 0 | 0 |
| pooled | 16 / 3507 -> 38 / 3698 | 3491 -> 3660 | 0 | 169 |
| hand pool (FRESH_10 + six) | 13 / 1396 -> 3 / 1555 | | | |
| twelve windows | 2 / 1380 -> 2 / 1380 | | | |

- a MET: FRESH_14 has no wrong SEEN left on frames 170-179; the corner stretch 0-169 is `moved`, the fence ball
  0-179 is a spare ball (moving rival), and frames 0-169 become 169 correct answers.
- b MET: no correct SEEN lost on any of the 17.
- c NOT MET: FRESH_09, wrong SEEN 0 -> 32.
- d MET: rule off, frames, gaps, stretches (the new key aside) and scores equal those before the change, all 17.

Why FRESH_09 fails (the risk named in the design): a still object at one spot (hypothesis B000001, stretch
256-308, `move_d` 0.24, removed as a spare ball until now) is lost for 0.5 s; the tracker then gives the SAME
identity B000001 to the match ball, 430 px away (frame 323, rejoin 48.6 diameters from the prediction). The
hypothesis link makes the still object `moved`, so it is kept and answers on 32 labelled frames. So a tracker
identity across a far rejoin is NOT evidence that it is the same object: FRESH_14's true case (rejoin 20.2
diameters after 0.4 s) and FRESH_09's false case (48.6 after 0.5 s) differ only by a number, and a limit between
them would be fitted to two clips. No such limit is proposed.

Unlabelled half (four files): 445 confident stretches have a same-hypothesis partner; 26 stretches become `moved`,
8 spare balls are kept again, 6 new spare balls; frames SEEN 60,618 -> 60,966 of 94,563. Not judged.

Left as it is: the code with the switch OFF (evidence key `hypothesis_link`, spana.ball_path 1.4.0, config 2.26.0).
FRESH_14's 10 wrong answers remain. What Nathan decides next is in DECISIONS / STATUS.
