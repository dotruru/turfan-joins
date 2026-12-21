# Tests

Run on Sunday 13 December 2026, 23:40 to 23:55 GMT, on the author's machine: Apple M5, 24 GB, macOS, Python 3.12.16 from `~/Documents/turfan/.venv` (torch 2.15.0 with MPS).

## Set-up

- `release/code/data` is a **symlink** to `~/Documents/turfan/data` (57 GB: photos, pickles, logs, weights). The scripts read `../data/`. The symlink was made for these tests and is still there. Nothing was removed.
- Every Python call ran with `PYTHONPYCACHEPREFIX` set to a scratch folder, so no `__pycache__` folder was written into `release/code` or into the originals.
- Before T2 and after each of T2, T3, T4 the listing of `data/` and `data/lit/` (name, size, time) was saved and compared: no file in `data/` was added, changed or removed by the tests.
- Before each heavy run `ps` was checked: no other Python process above 1 GB was running. One job ran at a time.
- No network was used.
- The originals were checked again at the end: all 74 files of `~/Documents/turfan/scripts` have the same SHA-256 as when they were copied.
- `~/Documents/turfan/paper` was being edited by another session during the tests. `tab_circle.py` changed at 23:41:02 and `figs.py` at 23:47:02. `figs.py` was copied again at 23:53:34 and T3 was run again from the start at 23:53:53. The results below are from that last run. The six copies are byte for byte the same as the originals as of 23:54. SHA-256 of the copies:

```
8d3fb77ffd764b0f1b65a808511bd6f0edbabddb13bcfc2c9df69961267277e4  paper/figs.py
7265f99c632f8859147a5b253922db5fcdead54d0c29b27b4df818ca388f30e0  paper/slim.py
e21c04b9eff925dcb6c125cf4708fa51ec04141b9ac164e7dfe0b3acc82828cf  paper/tab_circle.py
6e31da3bc91cb174707fe2a710402c5d9f5aec9edcb81a745a89a4bfc31215ce  paper/tab_colour.py
20b4f08d56b2b6b853a0d9fb0e7c268f38d79f28debd89f499fdfcd4f7894596  paper/tab_strict.py
a567a621e158ba1ba9e3693bc50a8b249bd86deb0124eb5629177f92b3bbb144  paper/tab_stroke.py
```

## T1: `python -m py_compile` on every copied file

```
cd release/code
for f in scripts/*.py history/*.py paper/*.py; do ../../.venv/bin/python -W error -m py_compile $f; done
```

Result: 82 of 82 files compile (69 in `scripts/`, 7 in `history/`, 6 in `paper/`). No error, no warning. The 4 drivers in `tests/` compile too.

## T2: import every module of `scripts/`

```
cd release/code/tests
../../../.venv/bin/python test_imports.py
```

Each module is imported in its own process (`python -c "import NAME"`), with `scripts/` as the working folder and a limit of 120 s.

Result: 69 modules. 55 import without error, 2 raise an error, 0 time out, 12 were not imported.

**Not imported (12), decided by reading them.** An import would download, would write into `data/`, or would load 4 GB or more:

- `control`: no guard: loads join_decoy1.pkl and ranked1.pkl (2.5 GB each) and writes data/ranked_decoy.pkl
- `crawl`: downloads the archive at import (no __main__ guard)
- `key`: no guard: reads data/bemerkungen.htm and writes data/key_remarks.json
- `kohd`: downloads catalogue records from web.archive.org at import (no guard)
- `leak`: no guard: loads pages.pkl (5.5 GB) at import (reads only, prints)
- `linecal`: no guard: loads ranked1.pkl and ranked_decoy.pkl (2.5 GB each) and writes data/linecal.pkl
- `partners`: no guard: loads strong.pkl (4 GB) and ranked1.pkl (2.5 GB) and writes data/partners.pkl
- `slim`: no guard: loads pages.pkl (5.5 GB) and writes data/side1.pkl, data/side2.pkl
- `small`: no guard: loads strong.pkl (4 GB) and writes data/top.pkl
- `strong`: no guard: loads checked.pkl (4 GB), writes data/strong.pkl and contact sheets
- `two`: no guard: loads strong.pkl (4 GB) at import, then needs command-line arguments
- `two2`: no guard: loads strong2.pkl (3.9 GB) at import, then needs command-line arguments

**Errors (2).** Both are scripts without a guard that need something at import. Neither wrote anything.

- `top`: `IndexError: list index out of range`
- `vohd`: `FileNotFoundError: [Errno 2] No such file or directory: 'data/vohd_u.txt'`

`top.py` reads `sys.argv[1]` at import (it needs `SIDE FROM TO OUT.jpg`). `vohd.py` reads `data/vohd_u.txt` relative to the working folder; it must be run from the folder above `scripts/`.

**No `if __name__=='__main__'` guard (24):** `circlefit` `control` `crawl` `crossrep` `fillmask` `fine` `joinlayers` `key` `kohd` `leak` `linecal` `partners` `pieces` `recs` `ring` `slim` `small` `strong` `three` `tint` `top` `two` `two2` `vohd`.

- Of these, 8 only define functions and do nothing at import: `circlefit`, `fillmask`, `fine`, `joinlayers`, `pieces`, `ring`, `three`, `tint`.
- The other 16 do their whole job at import: `control`, `crawl`, `crossrep`, `key`, `kohd`, `leak`, `linecal`, `partners`, `recs`, `slim`, `small`, `strong`, `top`, `two`, `two2`, `vohd`. `crossrep` was imported: it loaded `cross.pkl` and `top.pkl` and printed its whole report in 2.3 s. `recs` was imported: with no arguments it prints nothing.

**Modules with a guard that still do something at import** (read in the code, seen in the run):

- `truth`: reads `../data/vohd.json` and builds the answer key. Every module that imports `truth` does this too.
- `kread`: reads every catalogue record in `../data/lit/kohd/` and `../data/lit/kohd_retry/`. `rec2`, `recs`, `report2` import it.
- `samebook`: reads `../data/lit/vohd13/text.pkl` and prints "159 entries with a manuscript; 18 manuscripts with 2+ entries".
- `lit`: loads every `../data/lit/**/*.pkl`.
- `place`: loads `../data/real_model.pkl`.
- `fig`: loads `../data/top.pkl`, reads four photos and closes holes in the masks of U 2116 and U 1547.
- `big`, `fig`, `laid`, `ring2`, `rule`: create `../out/` (the changed lines). `report2`: creates `../out/slim/`.
- `show`: replaces `view.cut` by its own version. `mirror`: sets `match.dev` and `join2.dev` to `'cpu'`.

Nothing was "fixed".

Full table (also in `tests/imports_result.json`):

| Module | Result | Seconds | Guard | What happened |
|---|---|---|---|---|
| `back` | ok | 0.9 | yes |  |
| `back_decoy` | ok | 0.9 | yes |  |
| `big` | ok | 0.6 | yes |  |
| `circlefit` | ok | 0.2 | NO |  |
| `clean` | ok | 0.1 | yes |  |
| `control` | SKIPPED |  | NO | no guard: loads join_decoy1.pkl and ranked1.pkl (2.5 GB each) and writes data/ranked_decoy.pkl |
| `crawl` | SKIPPED |  | NO | downloads the archive at import (no __main__ guard) |
| `cross` | ok | 0.9 | yes |  |
| `crossrep` | ok | 2.3 | NO | 360 cross-side pairs hold on both faces; 12 with total over 15.0 ; first search had 26 over 15.0 |
| `crossview` | ok | 0.6 | yes |  |
| `faces` | ok | 0.9 | yes |  |
| `feat` | ok | 0.2 | yes |  |
| `fig` | ok | 0.7 | yes |  |
| `fig3` | ok | 0.6 | yes |  |
| `fillmask` | ok | 0.2 | NO |  |
| `fine` | ok | 0.6 | NO |  |
| `front2` | ok | 0.9 | yes |  |
| `geom` | ok | 0.6 | yes |  |
| `hand` | ok | 0.5 | yes |  |
| `join2` | ok | 0.6 | yes |  |
| `joinlayers` | ok | 0.6 | NO |  |
| `key` | SKIPPED |  | NO | no guard: reads data/bemerkungen.htm and writes data/key_remarks.json |
| `kohd` | SKIPPED |  | NO | downloads catalogue records from web.archive.org at import (no guard) |
| `kread` | ok | 0.2 | yes |  |
| `laid` | ok | 0.1 | yes |  |
| `leak` | SKIPPED |  | NO | no guard: loads pages.pkl (5.5 GB) at import (reads only, prints) |
| `linecal` | SKIPPED |  | NO | no guard: loads ranked1.pkl and ranked_decoy.pkl (2.5 GB each) and writes data/linecal.pkl |
| `linedir` | ok | 0.2 | yes |  |
| `lines` | ok | 0.6 | yes |  |
| `lit` | ok | 0.0 | yes |  |
| `look` | ok | 0.6 | yes |  |
| `lost2` | ok | 0.6 | yes |  |
| `match` | ok | 0.6 | yes |  |
| `mirror` | ok | 0.6 | yes |  |
| `openpairs` | ok | 0.6 | yes |  |
| `openpairs2` | ok | 0.6 | yes |  |
| `partners` | SKIPPED |  | NO | no guard: loads strong.pkl (4 GB) and ranked1.pkl (2.5 GB) and writes data/partners.pkl |
| `parts` | ok | 0.5 | yes |  |
| `pieces` | ok | 0.0 | NO |  |
| `place` | ok | 1.0 | yes |  |
| `rec2` | ok | 0.2 | yes |  |
| `recs` | ok | 0.2 | NO |  |
| `recut` | ok | 0.6 | yes |  |
| `report2` | ok | 0.7 | yes |  |
| `rescore` | ok | 0.5 | yes |  |
| `rescore2` | ok | 0.5 | yes |  |
| `ribpairs` | ok | 0.2 | yes |  |
| `ribs` | ok | 0.2 | yes |  |
| `ring` | ok | 0.2 | NO |  |
| `ring2` | ok | 0.6 | yes |  |
| `rule` | ok | 0.6 | yes |  |
| `samebook` | ok | 0.0 | yes | 159 entries with a manuscript; 18 manuscripts with 2+ entries |
| `seg` | ok | 0.2 | yes |  |
| `show` | ok | 0.6 | yes |  |
| `slim` | SKIPPED |  | NO | no guard: loads pages.pkl (5.5 GB) and writes data/side1.pkl, data/side2.pkl |
| `small` | SKIPPED |  | NO | no guard: loads strong.pkl (4 GB) and writes data/top.pkl |
| `spine` | ok | 0.6 | yes |  |
| `stack4` | ok | 1.0 | yes |  |
| `strong` | SKIPPED |  | NO | no guard: loads checked.pkl (4 GB), writes data/strong.pkl and contact sheets |
| `strong2` | ok | 0.0 | yes |  |
| `three` | ok | 0.6 | NO |  |
| `tint` | ok | 0.2 | NO |  |
| `top` | ERROR | 0.6 | NO | IndexError: list index out of range |
| `train` | ok | 0.6 | yes |  |
| `truth` | ok | 0.0 | yes |  |
| `two` | SKIPPED |  | NO | no guard: loads strong.pkl (4 GB) at import, then needs command-line arguments |
| `two2` | SKIPPED |  | NO | no guard: loads strong2.pkl (3.9 GB) at import, then needs command-line arguments |
| `view` | ok | 0.6 | yes |  |
| `vohd` | ERROR | 0.0 | NO | FileNotFoundError: [Errno 2] No such file or directory: 'data/vohd_u.txt' |

Two modules failed in earlier runs of T2 and were then moved, not edited:

- `grid`: `ImportError: cannot import name 'tilt' from 'spine'`. The same error comes in the original folder (`cd ~/Documents/turfan/scripts; ../.venv/bin/python -B -c "import grid"`). Moved to `history/`.
- `kin` imported without error. It was moved to `history/` for another reason (no script reads its output).

A static check of all 69 modules found no other name that one script takes from another and that does not exist.

## T3: the paper scripts, from the clean folder

```
cd release/code/tests
../../../.venv/bin/python run_paper.py            # runs slim.py, tab_strict.py, tab_circle.py, tab_stroke.py, tab_colour.py, figs.py inside ../paper, 20 min limit each
../../../.venv/bin/python compare_tables.py ../paper/tables ../../../paper/tables
```

```
===== slim.py: exit 0, 3 s
===== tab_strict.py: exit 0, 0 s
===== tab_circle.py: exit 0, 21 s
===== tab_stroke.py: exit 0, 1 s
===== tab_colour.py: exit 0, 1 s
===== figs.py: exit 0, 8 s
```

All six ended with exit code 0. `slim.py` took 3 s, not 20 minutes: the three pickles (8.7 GB) were already in the file cache. What every script printed is in `tests/paper_run.log`. Lines of `tab_strict.py`:

```
first: 3000 pairs checked on the second face; 2858 got a second-face fit; 357 hold on both faces; 26 with total > 15; highest total among holding pairs: 39.7
   total > 15: 26
   total > 12: 29
   total > 10: 32
   total > 8: 46
   total > 5: 64
control: 3000 pairs checked on the second face; 2815 got a second-face fit; 212 hold on both faces; 0 with total > 15; highest total among holding pairs: 12.1
   total > 15: 0
   total > 12: 1
   total > 10: 3
   total > 8: 6
   total > 5: 8
cross: 295793 pairs measured closely; 429 entries / 360 distinct pairs hold on both faces; 12 with total > 15
below the cut, 10 to 15: [('u1009', 'u1200', 14.8), ('u5581', 'u5801', 14.7), ('u3803', 'u3807', 14.3), ('u1324', 'u1209', 12.4), ('u1019', 'u1016', 12.0), ('u6561', 'u1735', 11.6), ('u1324', 'u1085', 11.0)]
```

Comparison with `~/Documents/turfan/paper/tables` (json: every value, numbers equal to 1e-6; csv: byte for byte):

```
circle.json: 119 values compared, 0 differ beyond 1e-06
colour.json: 54 values compared, 0 differ beyond 1e-06
control.json: ONLY IN ORIGINAL (no copied script writes it)
hand.json: ONLY IN ORIGINAL (no copied script writes it)
known.csv: ONLY IN ORIGINAL (no copied script writes it)
known_labels.csv: ONLY IN ORIGINAL (no copied script writes it)
loo.json: ONLY IN ORIGINAL (no copied script writes it)
pose.json: ONLY IN ORIGINAL (no copied script writes it)
slim.json: 467225 values compared, 0 differ beyond 1e-06
strict_cross.csv: identical (770 / 770 bytes)
strict_first.csv: identical (1660 / 1660 bytes)
stroke.json: 54 values compared, 0 differ beyond 1e-06
files that differ: 0
```

- The 6 tables that the six scripts write are equal to the author's: 4 json files (467,452 values in all, 0 differ) and 2 csv files (identical).
- 6 files exist only in the author's folder: `control.json`, `hand.json`, `known.csv`, `known_labels.csv`, `loo.json`, `pose.json`. They are written by scripts that were added to `paper/` during the tests (`tab_control.py`, `tab_hand.py`, `tab_known.py`, `tab_loo.py`, `tab_pose.py`; there is also `make_sheet.py`). These six scripts are not among the six that were to be copied, so they are not in `release/code/paper/` and were not run.
- Not asked for, checked anyway: the 22 pictures in `release/code/paper/fig/` are byte for byte the same as those in `~/Documents/turfan/paper/fig/`.

## T4: smoke test on ten photos

```
cd release/code/tests
../../../.venv/bin/python test_smoke.py
```

The driver calls the scripts' own functions (`recut.prep`, `parts.load`, `parts.look`, `recut.finish`, `recut.mirror`, `fine.prep`, `fine.measure`, `fine.settle`, `join2.stage1`, `join2.close`, `rescore.feat`, `back.rel`). Three things in it are not the scripts' own code:

1. The loop that connects `prep`, `look`, `finish` and `mirror`. In `recut.py` these lines sit inside the `__main__` block and cannot be called; the driver repeats them for one batch and without the worker pool.
2. A plain stand-in for the worker pool that `join2.stage1` and `join2.close` expect (same idea as the `Pool` class in `mirror.py`).
3. `parts.D` is set to `'../models/'` while `parts.load()` runs, so that the copied `parts.pt` is loaded. The score uses the copied `models/real_model.pkl`. Both copies have the same SHA-256 as the files in `data/`.

Output, complete:

```
(a) 10 photos -> 11 pieces, skipped {'photos without a page': 0}; device mps; 1.0 s
(b) pages.pkl loaded: 16742 pieces, 1 s
   u2116seite1.jpg    piece 1 box [21, 40, 525, 538] area  5143.4 mm2 | IoU with stored 1.0 | same box True, mask pixels that differ 0, largest ink difference 0, sure [0.9861, 0.9861], both [0.6736, 0.6736], same mate True
   u2116seite2.jpg    piece 1 box [17, 158, 539, 539] area  5516.1 mm2 | IoU with stored 1.0 | same box True, mask pixels that differ 0, largest ink difference 0, sure [0.9853, 0.9853], both [0.6736, 0.6736], same mate True
   u1547seite1.jpg    piece 1 box [126, 17, 456, 547] area  6532.6 mm2 | IoU with stored 1.0 | same box True, mask pixels that differ 0, largest ink difference 0, sure [0.9861, 0.9861], both [0.5536, 0.5536], same mate True
   u1547seite2.jpg    piece 1 box [126, 14, 456, 545] area  6575.3 mm2 | IoU with stored 1.0 | same box True, mask pixels that differ 0, largest ink difference 0, sure [0.9897, 0.9897], both [0.5536, 0.5536], same mate True
   u2478seite1.jpg    piece 1 box [74, 65, 317, 721] area  7893.9 mm2 | IoU with stored 1.0 | same box True, mask pixels that differ 0, largest ink difference 0, sure [0.9887, 0.9887], both [0.9647, 0.9647], same mate True
   u2478seite2.jpg    piece 1 box [53, 62, 317, 723] area  7875.0 mm2 | IoU with stored 1.0 | same box True, mask pixels that differ 0, largest ink difference 0, sure [0.991, 0.991], both [0.9647, 0.9647], same mate True
   u2670seite1.jpg    piece 1 box [83, 52, 396, 525] area  4342.5 mm2 | IoU with stored 1.0 | same box True, mask pixels that differ 0, largest ink difference 0, sure [0.9904, 0.9904], both [0.9584, 0.9584], same mate True
   u2670seite2.jpg    piece 1 box [59, 41, 396, 527] area  4384.5 mm2 | IoU with stored 1.0 | same box True, mask pixels that differ 0, largest ink difference 0, sure [0.9865, 0.9865], both [0.9584, 0.9584], same mate True
   u3579seite1.jpg    piece 1 box [452, 7, 121, 156] area   180.4 mm2 | IoU with stored 1.0 | same box True, mask pixels that differ 0, largest ink difference 0, sure [0.7269, 0.7269], both [0.0, 0.0], same mate True
   u3579seite1.jpg    piece 4 box [44, 97, 486, 530] area  3019.8 mm2 | IoU with stored 1.0 | same box True, mask pixels that differ 0, largest ink difference 0, sure [0.991, 0.991], both [0.9565, 0.9565], same mate True
   u3579seite2.jpg    piece 1 box [39, 89, 482, 532] area  3050.3 mm2 | IoU with stored 1.0 | same box True, mask pixels that differ 0, largest ink difference 0, sure [0.99, 0.99], both [0.9565, 0.9565], same mate True
   stored pieces of these photos: 11 (of 16742 in pages.pkl); re-cut: 11; stored but not re-cut: []
(c) stage-2 fits

   U 2116 + U 1547, side 1 (first search, front)  [pieces cut in (a)]
                                          stage1   turn        x        y  contact    gap overlap strokes   merit   score
      stored in the search output          56.44   +5.0    240.0    -31.5    39.75  +0.18    0.44       2    23.2   +7.05
      1. measured at the stored placement           +5.0    240.0    -31.5    39.75  +0.18    0.44       2    23.2   +7.05
      2. settled again from stored                 +5.0    240.0    -31.5    39.75  +0.18    0.44       2    23.2   +7.05
      3. stage 1 + stage 2 from nothing    56.44   +5.0    240.0    -31.5    39.75  +0.18    0.44       2    23.2   +7.05
      units: turn deg; x, y in px at 4 px/mm (place of the moved piece in the frame of the fixed one); contact mm; gap mm; overlap mm2

   U 2116 + U 1547, side 2 (second-face check of back.py)  [pieces cut in (a)]
                                          stage1   turn        x        y  contact    gap overlap strokes   merit   score
      stored in the search output          53.37   -5.0    243.0   -110.5    41.00  +0.13    0.19       1    24.8  +12.03
      1. measured at the stored placement           -5.0    243.0   -110.5    41.00  +0.13    0.19       1    24.8  +12.03
      2. settled again from stored                 -5.0    243.0   -110.5    41.00  +0.13    0.19       1    24.8  +12.03
      3. stage 1 + stage 2 from nothing    53.37   -5.0    243.0   -110.5    41.00  +0.13    0.19       1    24.8  +12.03
      units: turn deg; x, y in px at 4 px/mm (place of the moved piece in the frame of the fixed one); contact mm; gap mm; overlap mm2

   mirror-place test from the two new fits: second face 0.60 mm off (stored 0.60), turn difference 0.0 (stored 0.0), flip over top (stored top); total 19.08 (stored 19.08)

   U 2670 side 1 + U 2478 side 2 (cross-side search)  [pieces cut in (a)]
                                          stage1   turn        x        y  contact    gap overlap strokes   merit   score
      stored in the search output          57.48   +1.0    208.5    -39.0    50.75  +0.24    0.31       4    32.0  +19.19
      1. measured at the stored placement           +1.0    208.5    -39.0    50.75  +0.24    0.31       4    32.0  +19.19
      2. settled again from stored                 +1.0    208.5    -39.0    50.75  +0.24    0.31       4    32.0  +19.19
      3. stage 1 + stage 2 from nothing    57.48   +1.0    208.5    -39.0    50.75  +0.24    0.31       4    32.0  +19.19
      units: turn deg; x, y in px at 4 px/mm (place of the moved piece in the frame of the fixed one); contact mm; gap mm; overlap mm2
   largest difference from the stored numbers, U 2116 + U 1547, side 1 (first search, front): {'at_stored_placement': 0.0, 'settled_from_stored': 0.0, 'from_nothing': 0.0}
   largest difference from the stored numbers, U 2116 + U 1547, side 2 (second-face check of back.py): {'at_stored_placement': 0.0, 'settled_from_stored': 0.0, 'from_nothing': 0.0}
   largest difference from the stored numbers, U 2670 side 1 + U 2478 side 2 (cross-side search): {'at_stored_placement': 0.0, 'settled_from_stored': 0.0, 'from_nothing': 0.0}
   control, not a pair (U 2116 side 1 + U 2670 side 1): stage-1 score 31.91; turn +2.0, contact 12.75 mm, gap +0.33, overlap 0.00 mm2, strokes 2, merit 12.6, score -10.83

(c) 1 s; all 3 s
        4.29 real         2.95 user         1.00 sys
          6669205504  maximum resident set size
                   0  average shared memory size
                   0  average unshared data size
                   0  average unshared stack size
              480338  page reclaims
                  87  page faults
                   0  swaps
                   0  block input operations
                   0  block output operations
                   0  messages sent
                   0  messages received
                   0  signals received
                2038  voluntary context switches
               13566  involuntary context switches
         58013124203  instructions retired
         16819629504  cycles elapsed
          7424710128  peak memory footprint
```

What it shows:

- (a) The ten photos give 11 pieces. No photo was skipped.
- (b) `data/pages.pkl` (16,742 pieces) has 11 pieces for these ten photos. Each re-cut piece has the same box as the stored one, intersection over union 1.0000, 0 mask pixels different, ink images identical, and the same partner on the other side. `u3579seite1.jpg` gives two pieces: the fragment (piece 4, 3,020 mm2) and a small one (piece 1, 180 mm2, U-Net confidence 0.73, no counterpart on side 2).
- (c) The stage-1 placement is not stored in `top.pkl` or `cross.pkl`. They hold the stage-1 score (`f['s1']`) and the placement after stage 2 (`turn`, `x`, `y`). So the fit was checked three ways: measured at the stored placement; settled again from the stored placement; and from nothing (stage 1 for the one pair, then stage 2). All three give the stored numbers exactly (largest difference 0.0) for all three fits:
  - U 2116 + U 1547, side 1: contact 39.75 mm, turn +5, x 240.0, y -31.5, stage-1 score 56.44, score 7.05.
  - U 2116 + U 1547, side 2: contact 41.00 mm, turn -5, x 243.0, y -110.5, stage-1 score 53.37, score 12.03. Mirror-place test from the two new fits: 0.60 mm off, turn difference 0, total 19.08, as stored.
  - U 2670 side 1 + U 2478 side 2: contact 50.75 mm, turn +1, x 208.5, y -39.0, stage-1 score 57.48, score 19.19.
  - The stage-1 placements found now (not stored before): turn +4, (471, 236); turn -4, (471, 151); turn 0, (364, 299).
- Control added by the tester: the same code on two pieces that are not a pair (U 2116 side 1 + U 2670 side 1) gives contact 12.75 mm and score -10.83. The code does not return a good fit for any two pieces.
- The run took 4 s and used 6.7 GB at its peak (loading `pages.pkl`).

Every part of (c) could be done without the big search outputs. `top.pkl` (112 MB) and `cross.pkl` (660 MB) were read only for the stored numbers and to know which pieces to take.

## Not tested

- No full run of `crawl.py`, `feat.py`, `parts.py train`, `recut.py`, `hand.py train`, `slim.py`, `join2.py`, `rescore.py`, `back.py`, `strong.py`, `control.py`, `back_decoy.py`, `cross.py`, `rescore2.py`, `front2.py`, `strong2.py`. The pipeline as a whole was not re-run.
- The handwriting model (`hand.pt`) was copied but not loaded.
- The check scripts of step 8 were imported (T2) but not run, except those that the paper scripts call (`big`, `fig`, `fig3`, `three`, `crossview`, `pieces`, `fillmask`, `circlefit`, `ring`, `joinlayers`, `view`, `geom`, `fine`, `match`).
- The ten changed lines (`../out/`): the folder is created at import for `big`, `fig`, `laid`, `ring2`, `rule`, `report2` (seen: `release/code/out/` and `out/slim/` exist). The other four changed lines (`clean.py` 38, `lines.py` 33, `stack4.py` 27, `strong.py` 19) were compiled but not executed: the first three sit in `__main__` blocks, and `strong.py` was not imported.
- The scripts in `history/` were compiled only.
- `requirements.txt` was not installed into a fresh environment. The tests used the existing `.venv`.

## T5: all twelve table and figure scripts, after the paper was corrected (14 December 2026, about 02:40)

After two reviews the paper gained six table scripts (`tab_known.py`, `tab_pose.py`, `tab_hand.py`, `tab_loo.py`, `tab_control.py`, `tab_extra.py`) and `figs.py` changed (one marker moved). The final versions were copied into `paper/` and all twelve were run from this folder, then compared with the tables the paper was written from.

```
cd release/code/tests
../../../.venv/bin/python -B run_paper.py
../../../.venv/bin/python -B compare_tables.py ../paper/tables ../../../paper/tables
```

```
===== slim.py: exit 0, 4 s
===== tab_strict.py: exit 0, 0 s
===== tab_known.py: exit 0, 0 s
===== tab_circle.py: exit 0, 22 s
===== tab_stroke.py: exit 0, 1 s
===== tab_colour.py: exit 0, 1 s
===== tab_pose.py: exit 0, 1 s
===== tab_hand.py: exit 0, 2 s
===== tab_loo.py: exit 0, 3 s
===== tab_control.py: exit 0, 4 s
===== tab_extra.py: exit 0, 5 s
===== figs.py: exit 0, 9 s
circle.json: 119 values compared, 0 differ beyond 1e-06
colour.json: 54 values compared, 0 differ beyond 1e-06
control.json: 200 values compared, 0 differ beyond 1e-06
extra.json: 129 values compared, 0 differ beyond 1e-06
hand.json: 42 values compared, 0 differ beyond 1e-06
known.csv: identical (4471 / 4471 bytes)
known_labels.csv: identical (4117 / 4117 bytes)
loo.json: 46 values compared, 0 differ beyond 1e-06
pose.json: 40 values compared, 0 differ beyond 1e-06
slim.json: 467225 values compared, 0 differ beyond 1e-06
strict_cross.csv: identical (770 / 770 bytes)
strict_first.csv: identical (1660 / 1660 bytes)
stroke.json: 54 values compared, 0 differ beyond 1e-06
files that differ: 0
```

**Result: pass.** All 22 pictures were byte-identical to the ones in the paper.

Afterwards the 22 pictures and the `data` link were deleted from this folder, so it now holds no reproduction of an archive photograph and no link to the author's data. To run anything here, put the data folder (or a link to it) back as `data`.

Not covered by any test: `make_sheet.py` (it writes the spreadsheet outside this folder; it was run from the working folder only). `tab_pose.py` reads `data/u2116_par_pose.pkl`, a stored result of 13 December that no script here can remake. `tab_known.py` only counts `tables/known_labels.csv`, which was written by hand from the catalogues.
