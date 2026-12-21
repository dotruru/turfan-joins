# Torn-edge matching of Old Uyghur fragments: code

Licence: MIT for the code (see `LICENSE`). The photographs are not included and are not covered.

The code and the analysis were produced with Claude, an AI assistant, under the direction of the author, Aruzhan Nussipzhan.

## What the code does

It looks for candidate joins between torn manuscript fragments. The photos come from the Digital Turfan Archive, Berlin, "U" section (Old Uyghur).

The method is two small machine learning models plus geometric matching of torn edges on both faces:

1. A small U-Net marks, in each photo, what is background, manuscript, paper label and ruler. Each fragment is cut out and scaled to 4 pixels per mm with the ruler in the photo.
2. A small network turns the handwriting of each fragment into a vector. Fragments are only compared with fragments whose handwriting is close.
3. Stage 1 slides the outline of one fragment along the outline of the other (FFT, three turns). Stage 2 settles the best placement at 4 px/mm and measures it: contact length, gap, overlap, ink that runs on across the tear.
4. A logistic score ranks the measured pairs. The same two fragments are then fitted again on the photos of the other face. A pair is kept if the second fit lands in the mirror-image place.

A result of this code is a candidate join. It may be a join. Of the 38 pairs that pass the strict rule, the catalogues and one specialist show 19 to be right and 4 wrong, the catalogues speak against 3, and 12 are open (21 December 2026). Pieces of neighbouring leaves torn in one stack fit just as well; only reading can exclude that.

## Folders

| Folder | Content |
|---|---|
| `scripts/` | 69 scripts: the pipeline and the checks. Run them from inside `scripts/`. They read and write `../data/`. |
| `history/` | 7 superseded scripts, unchanged, with their own README. |
| `paper/` | 12 scripts that make the tables and figures of the paper (`slim.py` first, then `tab_*.py` and `figs.py`), `make_sheet.py` for the spreadsheet, and `tables/known_labels.csv`, the hand-made list of what the catalogues say about each strict pair. Run them from inside `paper/`. They write `paper/tables/` and `paper/fig/`. |
| `models/` | 7 small files: trained weights, fitted scores, answer key, photo list (18 MB). Sizes below. |
| `logs/` | 18 logs of the original runs, copied from `data/*.log`. |
| `tests/` | The test drivers and their outputs. See `TESTS.md`. |
| `CHANGES.md` | Every line that differs from the original scripts (10 lines). |
| `requirements.txt` | Package versions. Python 3.12.16. |
| `data` | Not here. During the tests it was a link to the author's data folder; it has been removed. Put your own data folder here as `data`. |
| `out/` | Created by the scripts for pictures and scratch files. |

### What was removed before passing this folder on

- The link `data` (14 December 2026).
- The 22 pictures the test runs wrote to `paper/fig/`. They are reproductions of archive photographs; `figs.py` makes them again.
- `paper/tables/slim.json` holds numbers only, no images.

## What you must download yourself

The photos are not in this folder and must not be put in it.

- `crawl.py` lists 14,253 photos of the U section (`models/images.json`). 2 could not be fetched (`u7365_seite1.jpg`, `u73695seite2.jpg`), so 14,251 are on disk, about 1 GB. They go to `data/img/`.
- `crawl.py` reads `data/index.htm`, the archive's index page of the U section (`https://turfan.bbaw.de/dta/u/`). How that page was saved is not recorded. `crawl.py` fetches 3 files at a time with pauses and can be restarted.
- Rules of the archive ("RULES for the use of manuscripts from the Berlin Turfan-Collection"):
  - The Oriental Department of the Staatsbibliothek zu Berlin must be told in writing, in advance, of any planned publication, edition or reproduction.
  - Reproductions must not be passed on to other persons without prior permission of the Berlin-Brandenburgische Akademie der Wissenschaften.
- For this reason no photo and no pickle with image data is in this folder. All `data/*.pkl` files that hold pieces (`feat.pkl`, `pages.pkl`, `side1.pkl`, `join_*.pkl`, `ranked*.pkl`, `checked*.pkl`, `strong*.pkl`, `top.pkl`, `cross.pkl`, ...) contain cut-out masks and ink images. Do not pass them on.

Some checks need more files that no script here makes: `data/bemerkungen.htm` (for `key.py`), `data/lit/cdx.txt` (for `kohd.py`), text files of printed catalogue volumes under `data/lit/` (for `lit.py`, `samebook.py`), two photos of Mainz 1011 in `data/img_mainz/` (for `ribs.py named`, `fig.py`). How they were made is not recorded.

## Where the trained files go

The scripts read everything from `../data/`. Make a folder `data/` next to `scripts/` and copy the files of `models/` into it.

| File | Bytes | Made by | Read by |
|---|---|---|---|
| `parts.pt` | 10,021,925 | `parts.py train` | `parts.load` (`recut.py`) |
| `hand.pt` | 7,784,541 | `hand.py train` | `hand.py` |
| `real_model.pkl` | 1,235 | `rescore.py 1` | `back.py`, `control.py`, `back_decoy.py`, `cross.py`, `rescore2.py`, `front2.py`, `place.py`, `stack4.py` |
| `model.pkl` | 310,571 | `train.py` (history) | `join2.py` (field `p` only) |
| `vohd.json` | 75,767 | `vohd.py` | `truth.py` (the answer key) |
| `vohd_u.txt` | not included | text of the 2008 concordance (`vohd_u.pdf`), which the archive publishes; download it from there and extract the text | `vohd.py` |
| `key_remarks.json` | 1,284 | `key.py` | no script |
| `images.json` | 530,358 | `crawl.py` | `parts.py show` |

All of them are under 50 MB. None contains image data. `hand.pkl` (9.8 MB, handwriting vectors, made by `hand.py`) was not on the list to copy; `join2.py` needs it and `hand.py test` writes it again.

## The pipeline

Run every command inside `scripts/` unless the table says otherwise. Run times are from `logs/`, on an Apple M5 MacBook Air with 24 GB. "not recorded" means no log gives a time.

| Step | Script | Command | Input | Output | Run time |
|---|---|---|---|---|---|
| 1 | `crawl.py` | `python crawl.py` (no usage line in the docstring) | `data/index.htm`, network | `data/pages/`, `data/img/`, `data/images.json`, `data/missing.json` | not recorded (`crawl.log`: 14,253 listed, 2 missing) |
| 1 | `vohd.py` | `python scripts/vohd.py`, from the folder ABOVE `scripts/` (it reads `data/`, not `../data/`; no docstring) | `data/vohd_u.txt` | `data/vohd.json` | not recorded |
| 1 | `truth.py` | not run; imported for the answer key | `data/vohd.json` | (in memory) | - |
| 2 | `seg.py` | not run; imported. `seg.py SEED OUT.jpg` draws 24 random photos | a photo | pieces, ruler scale | - |
| 2 | `feat.py` | `python feat.py` | `data/img/*.jpg` | `data/feat.pkl` | not recorded |
| 3 | `parts.py` | `python parts.py data` | `data/feat.pkl`, photos, `clean.judge` | `data/parts_data.pkl` | not recorded |
| 3 | `parts.py` | `python parts.py train` | `data/parts_data.pkl` | `data/parts.pt` | 1,680 s for 3,000 steps (`parts.log`) |
| 3 | `recut.py` | `python recut.py` | photos, `data/parts.pt`, `data/vohd.json` | `data/pages.pkl` | 924 s (`recut.log`) |
| 4 | `hand.py` | `python hand.py train` | `data/pages.pkl`, `data/vohd.json` | `data/hand.pt`, `data/hand.pkl` | 4,333 s for 6,000 steps; the last embedding is not timed (`hand.log`) |
| 4 | `slim.py` | `python slim.py` | `data/pages.pkl` | `data/side1.pkl`, `data/side2.pkl` | not recorded |
| 5 | `join2.py` (calls `match.py`, `fine.py`) | `python join2.py 1 all 100` | `data/side1.pkl`, `data/hand.pkl`, `data/model.pkl`, `data/vohd.json` | `data/join_all1.pkl` | 2,947 s (`join_all1.log`) |
| 5 | `join2.py` | `python join2.py 2 all 100` | `data/side2.pkl`, same | `data/join_all2.pkl` | 2,304 s (`join_all2.log`) |
| 6 | `rescore.py` | `python rescore.py 1` | `data/join_all1.pkl`, `data/hand.pkl` | `data/real_model.pkl`, `data/ranked1.pkl` | not recorded |
| 6 | `back.py` | `python back.py 3000` | `data/ranked1.pkl`, `data/side2.pkl`, `data/real_model.pkl` | `data/checked.pkl` | not recorded |
| 6 | `strong.py` | `python strong.py` | `data/checked.pkl`, photos | `data/strong.pkl`, four contact sheets `../out/t/s0.jpg`, `s8.jpg`, `s16.jpg`, `s24.jpg` | not recorded |
| 6 | `small.py` | `python small.py` (default 60) | `data/strong.pkl` | `data/top.pkl` | not recorded |
| 6 | `join2.py` | `python join2.py 1 decoy 580000` | `data/side1.pkl`, `data/hand.pkl`, `data/model.pkl` | `data/join_decoy1.pkl` | 2,765 s (`join_decoy1.log`) |
| 6 | `control.py` | `python control.py` | `data/join_decoy1.pkl`, `data/ranked1.pkl`, `data/real_model.pkl`, `data/hand.pkl` | `data/ranked_decoy.pkl` | not recorded |
| 6 | `back_decoy.py` | `python back_decoy.py 3000` | `data/ranked_decoy.pkl`, `data/side2.pkl`, `data/real_model.pkl` | `data/checked_decoy.pkl` | not recorded |
| 7 | `cross.py` | `python cross.py 100 4000` | `data/side1.pkl`, `data/side2.pkl`, `data/hand.pkl`, `data/real_model.pkl` | `data/cross.pkl` | 5,377 s (`cross.log`) |
| 7 | `crossrep.py` | `python crossrep.py 15` | `data/cross.pkl`, `data/top.pkl` | prints | not recorded |
| 7 | `crossview.py` | `python crossview.py OUT.jpg n0 n1 [CUT] [file]` | `data/cross.pkl`, photos | a picture | not recorded |
| 9 | `rescore2.py` | `python rescore2.py` | `data/join_all2.pkl`, `data/real_model.pkl`, `data/hand.pkl` | `data/ranked2.pkl` | 4 s (`rescore2.log`) |
| 9 | `front2.py` | `python front2.py 3000` | `data/ranked2.pkl`, `data/side1.pkl`, `data/real_model.pkl` | `data/checked2.pkl` | not recorded |
| 9 | `strong2.py` | `python strong2.py` | `data/checked2.pkl` | `data/strong2.pkl` | not recorded |
| paper | `paper/slim.py`, then `tab_strict.py`, `tab_known.py`, `tab_circle.py`, `tab_stroke.py`, `tab_colour.py`, `tab_pose.py`, `tab_hand.py`, `tab_loo.py`, `tab_control.py`, `tab_extra.py`, `figs.py` | `python slim.py` and so on, inside `paper/` | `data/checked.pkl`, `data/checked_decoy.pkl`, `data/cross.pkl`, `data/top.pkl`, `data/side1.pkl`, `data/side2.pkl`, photos | `paper/tables/*`, `paper/fig/*` | 3, under 1, 21, 1, 1 and 8 s in the test run of 13 Dec 2026 (files already in memory) |

Notes on the command lines:

- The logs do not show the command lines of `join2.py`, `back.py`, `back_decoy.py` and `front2.py`. `100` is what `lost2.py` line 7 and `cross.py 100 4000` (the author's notes) use for the same handwriting list. `3000` is the number of rows in `checked.pkl` and `checked_decoy.pkl` and the last bin in `front2.log`. `580000` is the pair count in `join_decoy1.log`.
- `rescore2.py`, `front2.py` and `strong2.py` refuse to overwrite an existing output file.
- `match.dev` is `'mps'` (Apple GPU) if there is one, else `'cpu'`.
- `fig.py`, `fig3.py`, `openpairs.py`, `openpairs2.py` write into `../notes/` and do not create it. They use the macOS font `/System/Library/Fonts/Supplemental/Arial Unicode.ttf`.

### Checks that the search does not use (step 8)

All in `scripts/`. Most read `data/top.pkl` (from `small.py`) or `data/cross.pkl`.

- Text-line direction: `linedir.py`, `linecal.py`, `spine.py`, `lines.py`, `geom.py`, `faces.py`.
- Paper: `ribs.py`, `laid.py`, `ribpairs.py`. Drawn circle and string hole: `circlefit.py`, `ring.py`, `ring2.py`, `three.py`, `rule.py`.
- Rival placements and stack breaks: `partners.py`, `mirror.py`, `place.py`, `stack4.py`, `samebook.py`, `lost2.py`, `leak.py`.
- Catalogue look-ups: `key.py`, `kohd.py` (download), `kread.py`, `rec2.py`, `recs.py`, `lit.py`.
- Pictures and helpers: `view.py`, `show.py`, `top.py`, `look.py`, `big.py`, `tint.py`, `fillmask.py`, `joinlayers.py`, `pieces.py`, `two.py`, `two2.py`, `fig.py`, `fig3.py`, `openpairs.py`, `openpairs2.py`, `report2.py`.

## Where the code differs from the short description of the pipeline

1. **Two "history" scripts are still imported.** `join2.py` line 3: `import match as M, fine as F; from train import half,KEYS; from truth import G,sigs,same`. Line 83 loads `model.pkl`, the made-up-tear classifier of `train.py`, to fill the field `p`. `parts.py` line 54: `from clean import judge`. So `train.py`, `clean.py` and `model.pkl` are needed to run the pipeline. Their own outputs as steps (`clean.pkl`, the ranking by `p`) are not used.
2. **`slim.py` is a pipeline step.** It splits `pages.pkl` into `side1.pkl` and `side2.pkl`, which `join2.py`, `back.py`, `cross.py` and `front2.py` read. It keeps only pieces that `hand.good` accepts.
3. **`key.py` is not part of the answer key.** It reads the archive's remarks page and writes `key_remarks.json` (56 groups). No script reads that file. The answer key is `truth.py` reading `vohd.json`: two shelf numbers count as a known pair if the 2008 concordance files them under one catalogue number. That is "same catalogue entry", not "proven to touch".
4. **`feat.pkl` is not read by the search.** `feat.py` feeds `parts.py data` (training labels of the U-Net) and the history scripts. `recut.py` uses three things from `feat.py`: `name`, `lines`, `R`.
5. **What the logistic score is fitted on** (`rescore.py`). It is fitted on the output of the side-1 search only. Line 5 lists ten pairs by hand: `TOUCH={(2290,2347),(740,745),(819,2627),(1443,1496),(885,2944),(2806-2000,2843),(1227,6488),(3044,3133),(825,2927),(1252,2766)}`. The docstring: "which of the experts' pairs touch was judged by eye; everything else in the search counts as wrong". Line 13: `y=np.array([k in TOUCH and o['f']['L']>20 for k,o in zip(K,O)])`, so a positive is a measured placement of one of these ten pairs with more than 20 mm contact. Line 14: `neg=np.flatnonzero(~y&~kn)`, so the negatives are all other measured pairs that are not in the 2008 key. Known pairs outside the ten are left out of the fit. The model has 19 inputs: 18 measures of the fit and the handwriting similarity (`X=np.c_[X,[h(o) for o in O]]`). Line 18 saves the model only for side 1: `pickle.dump((m,mu,sd),open('../data/real_model.pkl','wb')) if side=='1' else None`.
6. **The strict rule** (`strong.py` line 9): `if c and c['off']<6 and c['tw']<=5 and min(o['f']['L'],c['f']['L'])>=28: o['tot']=o['s']+c['s']; O.append(o)`. In words: the second face lands within 6 mm of the mirror-image place, the turns differ by 5 degrees or less, and the contact is 28 mm or more on both faces. `strong.py` does not apply the cut "total over 15". That cut is applied later: `crossrep.py` (`CUT=float(sys.argv[1]) if len(sys.argv)>1 else 15.`), `report2.py` (`CUT=15`), `linedir.py`, `ribpairs.py`, `strong2.py` (printed count) and `paper/tab_strict.py`. Only the best 3,000 pairs of `ranked1.pkl` get a second-face fit at all (`back.py 3000`).
7. **What `control.py` does.** It runs no search and no second-face check. The control pairs come from `join2.py 1 decoy 580000`: `join2.decoys` draws random pairs of pieces whose handwriting is far apart, line 67: `min(R[s,t],R[t,s])>1500`. `control.py` scores them with the same model, but with the handwriting input replaced by the median handwriting similarity of the real list (taken over every 20th pair of `ranked1.pkl`), line 5: `X0[:,-1]=med; s0=m.decision_function((X0-mu)/sd)     # s0: pretend the handwriting agreed, so only edges and ink are judged`. It sorts by that score and writes `ranked_decoy.pkl`. The second-face check of the control is `back_decoy.py`, which writes `checked_decoy.pkl`. The docstring of `control.py` names both files; it writes only the first. The count of control pairs that pass the strict rule is made in `paper/tab_strict.py`, not in `scripts/`.
8. **Known pairs are always tried.** `join2.py` line 74: `L=sorted(set(hs)|set(K))`, and line 81: `kn=set(K); k|={n for n,x in enumerate(L) if x in kn}`. Pairs of the 2008 key are fitted and measured even when the handwriting list or the stage-1 cut would have dropped them. Keep this in mind when counting how many known pairs the search "finds".
9. **Docstrings that do not match the code.** `feat.py` says "at 2 px/mm"; the code has `R=4.0`. `join2.listed` says "in each other's closest TOP"; the code takes `np.minimum(R,R.T)<top`, so one direction is enough. `join2.decoys` says "same sizes of pieces"; the pairs are drawn at random from the same piece list, with no size matching. `back_decoy.py` carries the docstring of `back.py`.
10. **`grid.py` cannot run** (`ImportError: cannot import name 'tilt' from 'spine'`). It is in `history/`.
11. **`cross.py` holds its own second-face check and the strict rule** (line 53, same three conditions). `crossrep.py` also reads `top.pkl`, so `small.py` must have run.

## Known limits

From the docstrings, the code and the logs.

Photos and cut-outs (`recut.log`: 14,251 photos, 16,742 pieces):

- 613 photos are excluded by file name: the name does not start with `u` and four digits, or contains `detail`, `deckblatt` or `farb` (`feat.name`).
- 464 photos are skipped because the ruler could not be read (`r['conf']<.3`). Without the ruler there is no scale.
- 1,122 photos gave no page.
- Pieces under 150 mm2 or longer than 420 mm are dropped (`recut.finish`).
- The 2008 key has 330 pairs. Both pieces have a cut-out on side 1 for 265 of them, on side 2 for 257, on either side for 277.
- Where a piece is seen on both sides, the two outlines overlap by more than 0.8 for 49.5% and by less than 0.5 for 15.7%.
- The cut-out masks have false holes inside thick black ink (`fillmask.py`, `big.fillink`). These are closed for pictures only; the search uses the masks as they are.
- U-Net, held-out photos (`parts.log`): share of pixels right is 0.983 background, 0.993 page, 0.941 label, 0.23 ruler; with pasted labels and rulers 0.976, 0.984, 0.968, 0.873.

Handwriting (`hand.log`):

- Only pieces with `sure>.85` or `both>.8` are kept: 13,401 pieces, 5,587 shelf numbers.
- Test on 365 held-out shelf numbers among 5,559: the right partner is first for 23.8%, in the top 10 for 48.2%, top 50 for 69.6%, top 200 for 85.5%. The search looks at the closest 100. A true partner outside the closest 100 is never tried.

Search:

- `join2.py` searches only pieces with more than 1% ink and a cut-out at least 37 px (about 9 mm) in its shorter dimension: `p['inkf']>.01 and min(p['mask'].shape)>36`. That leaves 6,609 pieces on side 1 and 6,308 on side 2.
- `join2.py` compares side 1 with side 1 and side 2 with side 2. The archive's "seite1" is not the same face on every fragment. `cross.py` was added for that (its docstring).
- Stage 1 tries three turns, `TURNS=(0,-4,4)`; stage 2 adds up to 2 degrees. Fragments that lie more than about 6 degrees apart in the photos, or upside down, are not found.
- Pairs too large for the largest FFT size get no stage-1 placement (`join2.SIZES` covers `need<=1024` only, about 50 cm for the two longest sides together).
- For each fragment only the 30 best candidates by stage-1 score and the 15 best for their size get the close look.
- Only the best 3,000 of the first search (`back.py`), the best 4,000 of the cross-side search (`cross.py 100 4000`) and the best 3,000 of the back-started search (`front2.py`) get a second-face fit.
- The score and the cut-off were fitted on known joins. The ten positive pairs were chosen by eye.
- A fit cannot tell a true join from the neighbouring leaf of a stack that tore along the same line.

History:

- `train.py` and `search.py` read the faulty `clean.pkl`. They are history only. `search2.log` has no "done" line.
- `kread.py` reads `data/lit/kohd` and `data/lit/kohd_retry` (146 records fetched later; its comment: "left out until 13 Dec night").

Running the scripts:

- 16 scripts have no `if __name__=='__main__'` guard and do their whole job when imported: `control`, `crawl`, `crossrep`, `key`, `kohd`, `leak`, `linecal`, `partners`, `recs`, `slim`, `small`, `strong`, `top`, `two`, `two2`, `vohd`. Do not import them.
- `laid.py` run as a script needs `laid_*.npy` files in `../out/` that no script writes.
- `fig.py` (`linecount`) needs `../out/ring2.pkl`; run `ring2.py u2116 u1547` first.
- `mirror.py` switches `match.dev` and `join2.dev` to `'cpu'` when imported. `show.py` replaces `view.cut` when imported.
