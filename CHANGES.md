# Changes made in this copy

The originals in `~/Documents/turfan/scripts` and `~/Documents/turfan/paper` were not touched.
Ten lines were changed, in ten files of `scripts/`. Every change replaces the hard-coded scratchpad folder
`<scratch>/` with the relative folder `../out/` (sub-folders `t/` and `slim/` kept) and makes the script create that folder if it is missing.
Nothing else was changed: no algorithm, no constant, no function name, no formatting.

Check it yourself: `for f in scripts/*.py; do diff ~/Documents/turfan/scripts/$(basename $f) $f; done` prints exactly these ten line pairs.

The indentation at the start of a line is not shown in the table; it is unchanged (`clean.py` 8 spaces, `lines.py` and `stack4.py` 4 spaces).

| File | Line | Old | New |
|---|---|---|---|
| `scripts/big.py` | 4 | `S='<scratch>/'` | `import os; S='../out/'; os.makedirs(S,exist_ok=True)` |
| `scripts/clean.py` | 38 | `cv2.imwrite(f'<scratch>/t/{nm}.jpg',Z)` | `import os; os.makedirs('../out/t/',exist_ok=True); cv2.imwrite(f'../out/t/{nm}.jpg',Z)` |
| `scripts/fig.py` | 4 | `S='<scratch>/'; N='../notes/'` | `import os; S='../out/'; os.makedirs(S,exist_ok=True); N='../notes/'` |
| `scripts/laid.py` | 5 | `S='<scratch>/'` | `import os; S='../out/'; os.makedirs(S,exist_ok=True)` |
| `scripts/lines.py` | 33 | `pickle.dump(out,open('<scratch>/lines.pkl','wb'))` | `import os; os.makedirs('../out/',exist_ok=True); pickle.dump(out,open('../out/lines.pkl','wb'))` |
| `scripts/report2.py` | 7 | `T='<scratch>/slim/'; os.makedirs(T,exist_ok=True); CUT=15` | `T='../out/slim/'; os.makedirs(T,exist_ok=True); CUT=15` |
| `scripts/ring2.py` | 10 | `PX=8.; S='<scratch>/'` | `import os; PX=8.; S='../out/'; os.makedirs(S,exist_ok=True)` |
| `scripts/rule.py` | 6 | `S='<scratch>/'` | `import os; S='../out/'; os.makedirs(S,exist_ok=True)` |
| `scripts/stack4.py` | 27 | `pickle.dump(dict(P=P,name=name,out=out,I=I,J=J),open('<scratch>/stack4_%s.pkl'%Ls[0],'wb'))` | `import os; os.makedirs('../out/',exist_ok=True); pickle.dump(dict(P=P,name=name,out=out,I=I,J=J),open('../out/stack4_%s.pkl'%Ls[0],'wb'))` |
| `scripts/strong.py` | 19 | `T='<scratch>/t/'` | `import os; T='../out/t/'; os.makedirs(T,exist_ok=True)` |

## Side effects of these ten lines

- `import os` was added on the changed line where the file did not import `os` already (all except `report2.py`). No file used the name `os` for anything else.
- `big.py`, `fig.py`, `laid.py`, `ring2.py`, `rule.py` and `strong.py` now create `../out/` when they are imported or run, because the path is set at the top of the file. `strong.py` creates `../out/t/`, `report2.py` creates `../out/slim/` (it already created its folder before the change).
- `spine.py` takes its output folder from `big.S`, so it now writes to `../out/` too. It was not edited.
- `fig.py` reads `ring2.pkl` from the folder `ring2.py` writes it to. Both now use `../out/`.
- Docstrings were left as they are. Where a docstring says "scratchpad" (`big.py`, `spine.py`, `report2.py`), read `../out/`.

## Not changed, although they are fixed paths

- `'/System/Library/Fonts/Supplemental/Arial Unicode.ttf'` in `scripts/fig.py`, `scripts/fig3.py`, `scripts/openpairs.py`, `paper/figs.py`: a macOS system font, not a scratchpad path.
- `'../notes/'` in `scripts/fig.py`, `scripts/fig3.py`, `scripts/openpairs.py`, `scripts/openpairs2.py`: the scripts do not create it. Make the folder `notes/` next to `scripts/` before running them.
- `'../data/...'` everywhere, and `pathlib.Path('data')` in `scripts/vohd.py` (this one script must be run from the folder above `scripts/`).

## Files moved, not edited

- To `history/`, byte for byte the same as the originals: `search.py`, `lost.py`, `bins.py`, `grid.py`, `kin.py`.
- In both `history/` (unchanged original) and `scripts/` (working copy): `train.py` (unchanged in both) and `clean.py` (line 38 changed in `scripts/` only). `scripts/join2.py` imports `half` and `KEYS` from `train.py`; `scripts/parts.py data` imports `judge` from `clean.py`.
- `paper/`: the six scripts are byte for byte the same as the originals.
