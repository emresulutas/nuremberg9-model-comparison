# MarVen writer identification

This completed comparison identifies Writer A and Writer B from original whole lines using seed 42 and one page-disjoint split. It compares frozen CHURRO-3B features from every visual block 1â€“32 with ImageNet-initialized ResNet18, ResNet50 and Swin-Tiny backbones fine-tuned end to end. No augmentation or word-based training is used.

## Read the results

- [Complete report and figures](report/README.md)
- [Methods and hyperparameters](METHODS.md)
- [Epochs, selected checkpoints and training times](report/training-summary.md)
- [Four-model comparison](report/02-model-comparison/README.md)
- [All 32 CHURRO blocks](report/00-blocks/README.md)
- [Independent Swin-Tiny audit](report/swin-audit.md)
- [Recorded training environment](results/environment.json)

The test set contains 561 lines from 13 held-out pages. Validation selects CHURRO block 24. Test macro-F1 is 97.94% for that head, 99.37% for ResNet18, 98.96% for ResNet50 and 100.00% for Swin-Tiny. These results cover one seed and one fixed split; manuscript-section correlations remain a limitation.

![MarVen epochs, selected checkpoint and run time](report/training-summary.png)

## Reproduce the comparison

Run commands from the repository root in Linux, using a Python environment with the root `requirements-marven.txt` dependencies and compatible CUDA PyTorch packages. The orchestrator uses `fcntl` and `nvidia-smi`, so it is not a native Windows entry point. Its supported physical GPU IDs are 1, 2 and 3; `--gpus` accepts a nonempty subset of those IDs. Model initialization needs downloaded pretrained weights or network access to their providers.

The original dataset is not included. Supply a local MarVen release containing `LineLevelDataset/Style0/lines`, `LineLevelDataset/Style1/lines`, their same-stem TXT transcriptions, page images in `Dataset/` and PAGE XML annotations in `DatiPAGEXML/`. See `marven/data.py` for filename validation. The default data location is `datasets/marven`.

Inspect the planned stages without starting any work:

```bash
python -B marven/run.py --list
```

Run the complete comparison with separate output directories:

```bash
python -B marven/run.py \
  --data-root /path/to/marven \
  --cache-dir cache/marven-reproduction-lines \
  --run-dir cache/marven-reproduction \
  --out cache/marven-reproduction-report \
  --gpus 1 2 3
```

This command prepares crops and the split, extracts all CHURRO blocks, trains 32 linear heads and three baselines, generates explanations and reports, and verifies artifacts. It starts training. Repeating the same command resumes stages with completed timing records and required outputs, provided the recorded environment and reference hashes match.

To run a subset, pass stage names with `--target`, such as `--target resnet18`. Targets always include their prerequisites. In particular, `--target report` or `--target verify` can start training when required results are absent; they are not inspection-only commands.

## Artifact locations

| Location | Contents |
| --- | --- |
| `marven/report/` | Published figures, report pages, metrics, training summary and Swin audit |
| `marven/results/` | Published run records, split manifests, head/baseline metrics and provenance |
| `<cache-dir>/` | Generated crops, metadata, split JSON, and train/val/test CSV manifests |
| `<run-dir>/features/` | CHURRO feature arrays and extraction metadata |
| `<run-dir>/probe/` | Results and heads for all 32 blocks |
| `<run-dir>/seed-42/` | Selected CHURRO head and baseline training outputs |
| `<run-dir>/selection.json` | Validation-based block choice and all block scores |
| `<run-dir>/logs/`, `<run-dir>/timing/` | Stage logs and wall-time records |
| `<run-dir>/status.json`, `<run-dir>/environment.json` | Progress, package versions and reference hashes |
| `<run-dir>/verification.json` | Completed pipeline verification record |

The published archive is for inspection; it does not contain the source dataset or all heavyweight checkpoints and feature caches. A complete rerun needs the original data and regenerated training artifacts. `marven/verify.py` requires local artifacts, including baseline checkpoints; it cannot verify a publication-only checkout on its own.

The complete pipeline builds its main report and timing figure. To regenerate the additional epoch/checkpoint summary after it completes:

```bash
python -B marven/training_summary.py \
  --run-dir cache/marven-reproduction \
  --out cache/marven-reproduction-report
```

The summary writer also writes `MARVEN_TRAINING_SUMMARY.md` two directory levels above its output directory. With the example path this is the repository root. Consult the saved [Swin audit](report/swin-audit.md) for independent replay findings; replay itself needs original crops and the checkpoint.
