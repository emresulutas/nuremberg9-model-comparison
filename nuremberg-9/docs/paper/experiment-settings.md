# Experiment settings

All configurations used the same [nine-scribe split](../split_v2_9scribes.json) and whole text lines. Training drew lines with replacement so that each scribe's expected sample count was proportional to the square root of its training count. We computed effective-number cross-entropy weights from the expected counts after sampling (β = 0.999). We used unaugmented crops and selected each checkpoint by validation macro-F1. [Split counts](../data_summary/split_table.csv) · [Class balancing](../../experiments/01_balanced_probe/methods.md)

| Configuration | Parameters updated | Optimizer | Learning rate | Weight decay | Lines per update | Epoch limit | Early-stopping patience |
|---|---|---|---:|---:|---:|---:|---:|
| ResNet18 | Entire ImageNet-initialized model | AdamW | 3 × 10⁻⁴ | 10⁻⁴ | 32 | 200 | 10 |
| ResNet50 | Entire ImageNet-initialized model | AdamW | 3 × 10⁻⁴ | 10⁻⁴ | 32 | 200 | 10 |
| Swin-Tiny | Entire ImageNet-initialized model | AdamW | 10⁻⁴ | 0.05 | 32 | 200 | 10 |
| Frozen CHURRO-3B, block 16 | Linear classifier | AdamW | 10⁻³ | 10⁻⁴ | 512 | 200 | 10 |
| CHURRO-3B, blocks 8–16 | Visual blocks 8–16 and linear classifier | Adafactor | 10⁻⁵ vision / 10⁻⁴ classifier | 10⁻⁴ | 16 | 20 | 4 |

For AdamW runs, we halved the learning rate after a validation macro-F1 plateau with scheduler patience 3. Both CHURRO configurations classified the mean-pooled block-16 tokens using standardization statistics computed from the training features. Fine-tuning started from the saved frozen-probe classifier, kept the patch embedding and blocks 1–7 frozen, and used FP32 with a global batch of 16 across three GPUs. [Model comparison protocol](../../experiments/05_model_comparison/README.md) · [Archived vision fine-tuning protocol](https://gitlab.iit.it/ccht/mlcv/handwriteridentification/-/blob/franklin-vision-finetuning/nuremberg-9/vision_finetuning/README.md)

## Run commands

Run from the repository root in a Bash environment with the [Python dependencies](../../../requirements.txt), pretrained ImageNet weights, and `stanford-oval/churro-3B`. With the [Nuremberg data](https://zenodo.org/records/13881575) under `datasets/nuremberg` and the saved block-16 predictions in place, build the grayscale crop cache once using the [preparation script](../../experiments/05_model_comparison/data.py). The frozen probe also requires the block-16 feature caches `features/churro_v1` and `features/churro_v2_new`.

```bash
python nuremberg-9/experiments/05_model_comparison/data.py \
  --data-root datasets/nuremberg --cache-dir cache/nuremberg-9-lines

python nuremberg-9/experiments/01_balanced_probe/train_probe.py \
  --features features/churro_v1 --extra-features features/churro_v2_new \
  --device cpu --layers blk16 --seed 42 --out reproduced/frozen-churro-s42

for model in resnet18 resnet50 swin_tiny; do
  python nuremberg-9/experiments/05_model_comparison/train_baseline.py \
    --model "$model" --cache-dir cache/nuremberg-9-lines --device cuda \
    --seed 42 --out "reproduced/$model-s42"
done
```

The five-seed comparison and the 8-16 vision fine-tuning configuration are archived historical experiments. The current rerun scope is seed 42 and original whole lines. Vision fine-tuning source remains in the IIT handoff linked above; it is not part of this publication workflow. On BoXX select physical GPUs 1, 2 or 3 for a baseline rerun; GPU 0 is excluded.

The [comparison script](../../experiments/05_model_comparison/compare.py) includes the saved frozen CHURRO reference. It aligns predictions by page and line ID and scores both the full test set and the subset of pages that contributed no lines to training or validation. Supply each run's `predictions.npz` (or `blk16_predictions.npz` for a frozen-probe repeat) with `--model NAME=PATH`.
