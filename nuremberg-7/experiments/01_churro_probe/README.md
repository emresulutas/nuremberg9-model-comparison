# 01_churro_probe

Frozen CHURRO vision encoder + one linear layer, scribe identification on the Nuremberg
Letterbooks (7 scribes: 1, 2, 6, 7, 8, 9, 10; split `nuremberg-7/docs/split_v1.json`).

| File | What it does |
|---|---|
| `extract_features.py` | every line crop once through the frozen encoder; saves features of 5 depths to `features/churro_v1/` (not in git) |
| `train_probe.py` | linear classifier per depth; ReduceLROnPlateau, early stopping, curves, macro-F1 / balanced accuracy / recall per scribe |
| `results/` | metrics JSON and curve PNG per depth, `summary.json` |

Plain on purpose (advice of the supervisor): no augmentation, no special loss.

```bash
# smoke test (20 lines per split), then the full run
CUDA_VISIBLE_DEVICES=1 python nuremberg-7/experiments/01_churro_probe/extract_features.py --split-json nuremberg-7/docs/split_v1.json --out features/smoke --limit 20
CUDA_VISIBLE_DEVICES=1 python nuremberg-7/experiments/01_churro_probe/extract_features.py --split-json nuremberg-7/docs/split_v1.json --out features/churro_v1
python nuremberg-7/experiments/01_churro_probe/train_probe.py --features features/churro_v1 --split-json nuremberg-7/docs/split_v1.json --out nuremberg-7/experiments/01_churro_probe/results/plain
```
