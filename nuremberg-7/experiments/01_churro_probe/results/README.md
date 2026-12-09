# results/

Raw outputs of the CHURRO probe, one folder per run. The readable version (tables, figures) is built from
these by `python nuremberg-7/scripts/build_report.py` into `nuremberg-7/report/nuremberg_scribes/` (a few files there are plain copies of
the ones here: `*_metrics.json`, `*_curves.png`, `explain/*.png`, so the report is self-contained).

| Folder | Run |
|---|---|
| `plain/` | first experiment: plain cross-entropy, no augmentation |
| `weighted/` | same, with inverse-frequency class weights |

Files inside a run folder, for each depth `<d>` in blk8, blk16, blk24, blk32, out:

| File | What it is |
|---|---|
| `<d>_metrics.json` | all scores (val and test), confusion matrices, per-epoch history of the training |
| `<d>_curves.png` | training and validation curves of that depth |
| `<d>_predictions.npz` | per-line class probabilities for val and test, with page and line ids |
| `<d>_head.npz` | the trained linear layer (weights, bias) and the feature mean/std it was trained with |
| `summary.json` | one table row per depth, band-shortcut baseline, run provenance (git commit, settings) |
| `explain/` | evidence maps of the `plain` run (`evidence_S*.png`, `check.json`); only in `plain/` |
