# Crowd identity label pack, 2026-12-15: PREPARED, NOT LABELLED

Branch `evaluation/crowd-identity-label-pack` (on main 7776f4a). Scope and bar: DECISIONS 2026-12-15, committed fe9e92b
before the tool commit. **Nothing is labelled, frozen or scored here.**

## What is in the pack

Five windows of the DEV Game 2 first half (DEV split; no EVAL footage), 60 s in all, one packed frame every 0.2 s
(every 12th frame at 60 fps, the step of the DEV identity labels). The windows are the most crowded of
`records/track_keep_ambiguous_box_2026-12-14/crowd_windows.json`.

| folder (`~/spana-crowd-label-pack/`) | piece, video frames | moment | packed frames | pre-filled boxes | IDs | packed frames with something to check |
|---|---|---|---|---|---|---|
| `a_stoppage_G2_H1_02370` | 02370, 3000-4199 (+50-70 s) | stoppage around an injured player, 38:14-39:14 | 100 | 2,303 | 208 | 93 |
| `b_free_kick_G2_H1_00210` | 00210, 2400-2999 (+40-50 s) | free kick setup, 02:44 | 50 | 839 | 96 | 45 |
| `c_attack_2054_G2_H1_01290` | 01290, 3000-3599 (+50-60 s) | attack into the box, 20:54 | 50 | 646 | 97 | 45 |
| `d_attack_2444_G2_H1_01470` | 01470, 6000-6599 (+100-110 s) | attack into the box, 24:44 | 50 | 776 | 92 | 45 |
| `e_confrontation_start_G2_H1_02190` | 02190, 10200-10799 (+170-180 s) | the start of the confrontation (the "one more crowded moment") | 50 | 859 | 105 | 47 |
| **all** | | | **300** | **5,423** | 598 | 275 |

Each folder:
- **`index.html`:** the existing labeller (`tools/labeller.html`).
- **`frames/` and `manifest.*`:** raw frames only (`tools.label_pack --window`).
- **`PREFILL_from_tracks.json`:** the tracker's boxes, as a labeller progress file (`tools.label_prefill`).
- **`CHECK.md`:** the moments to look at, by packed frame. Copies are in `check/`.

Rebuild with `make_packs.sh`.

- **Pre-fill source:** the adopted tracks (rule A on, settle 0.2 / 0.5) of the demo half
  (`records/track_settle_split_fix_2026-12-15`, `~/spana-settle-fix/demo_ov0.2_s0.5/tracks`), config sha256
  cf339180... The pack's video sha256 must equal the tracks' (the tool refuses otherwise).
- **Boxes:** one box per OBSERVED track row on each packed frame, one ID per tracker track in order of first
  appearance. Nothing is marked done, nothing is frozen, and the annotator is empty.
- **The many IDs are the point:** wherever the tracker started a new track, the pack has a new ID.

## How to open and correct (Nathan)

1. Open a folder in Finder and double-click `index.html`. Use Chrome; no server or internet is needed.
2. Click **Load progress** and choose `PREFILL_from_tracks.json` from the same folder. The boxes appear, and the
   page saves them in the browser from then on.
3. Type your name under **Annotator**.
4. Go frame by frame (`A` / `D`) with `CHECK.md` beside you. On every packed frame:
   - **one box per visible person** (players, keepers, referees, coaches on the pitch);
   - **the same person keeps the same ID on every frame**. Shirt numbers are readable on most frames.
   Box edits:
   - **Merge:** click a box and type the person's ID in **ID**. To fix a pre-filled track that is a person you
     already labelled, tick **+ later frames** first: the ID then changes on this frame and every later frame where
     that track's ID appears, in one step. It is refused as a whole if the new ID is already on one of those
     frames.
   - **Delete:** `Del` removes a box on no person (a sliver, a blob).
   - **Draw:** drag a box for a person the tracker missed.
   - **Mark:** `O` for partly hidden, `I` for crowd / bench regions not to score.
5. **What to check, above all:** where two boxes merge and split, does each come out as the same person who went
   in? `CHECK.md` lists, per packed frame:
   - **starts:** a new tracker track, "could be" = the hidden players it may be;
   - **ends:** a track stopped;
   - **may have swapped:** two tracks crossed, and the tracker is unsure which is which.
6. Press `Enter` to mark a frame done. Use **Save progress** now and then: it downloads a backup file.
7. When all frames are done, click **Export frozen labels**. It downloads `<piece>_v1_gt.txt` and
   `<piece>_v1_labels_frozen.json`. The frozen record keeps the progress state, so it says the labels were corrected
   from a pre-fill.
8. Send me the two files per folder. Freezing into `data/labels/` (`tools/freeze_labels.py`) and any scoring happen
   only after that, on your go.

**Effort:**
- The stoppage has about 23 people per frame and 208 pre-filled IDs for perhaps 30 real people, so most of the work
  is merging IDs with "+ later frames".
- The other four windows have about 13-17 boxes per frame and about 100 IDs each.
- A suggested order: the free kick first (smallest), the stoppage last.

**Anchoring:** a pre-fill can lead the eye to accept the tracker's answer, which is the very thing being measured.
The check list points at every place the tracker itself was unsure. A wrong continuation the tracker was SURE of is
only caught by following each player, which step 4 asks for on every frame.

## Tool changes (tested)

- **`tools/label_prefill.py` (new):**
  - refuses non-DEV packs, non-players packs, tracks of another video and an existing output;
  - OBSERVED rows only; one ID per track; nothing done or frozen.
  - The check list is grouped by packed frame. Tracks never on a packed frame are counted, not named.
- **`tools/labeller.html`:** the "+ later frames" option next to the ID field (`renameForward`, a pure function between
  markers): only when ticked; this and later frames only; never ignore regions; refused as a whole on a conflict.
- **`tests/test_label_prefill.py`:** 15 tests, the rename ones run in node.
  - Mutation check: removing each guard fails a test (DEV, kind, video sha, OBSERVED, overwrite, windows, nothing
    done; conflict, ignore regions, later frames only).
  - The page's script passes `node --check`. The labeller's browser test (Playwright + Chrome) is skipped on this
    machine as before, so the new checkbox wiring was not driven in a browser here: please tell me if the option
    misbehaves.
