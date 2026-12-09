# Results and artifact guide

## Which experiment should I read?

| Study | Task and evaluation | Entry point |
|---|---|---|
| MarVen | Two writers; 561 test lines on 13 held-out pages; seed 42 | [Report](../marven/report/README.md) |
| Nuremberg-9 | Nine labels; 7,636 full-test lines; separately report the 7,583-line unseen-page subset | [Report](../nuremberg-9/report/README.md) |
| Nuremberg-7 | Earlier seven-scribe frozen-probe and explainability study | [Archive](../nuremberg-7/report/nuremberg_scribes/README.md) |

## MarVen files

| Question | Figure or reading page | Exact numerical evidence |
|---|---|---|
| How much data did each writer contribute? | [Data report](../marven/report/00-data/README.md) | [Split metadata](../marven/results/split/metadata.json), [page assignments](../marven/results/split/split.json) |
| Why CHURRO block 24? | [All 32 blocks](../marven/report/00-blocks/block-comparison.png) | [32 scores](../marven/report/00-blocks/block-scores.csv), [selection](../marven/results/selection.json) |
| Which model won? | [Four-model comparison](../marven/report/02-model-comparison/README.md) | [Scores](../marven/report/02-model-comparison/scores.json) |
| How many epochs and how long? | [Training summary](../MARVEN_TRAINING_SUMMARY.md) | [Summary JSON](../marven/report/training-summary.json), [stage timings](../marven/results/timing/) |
| Which examples did each model miss? | [Error intersections](../marven/report/02-model-comparison/shared-error-intersections.png) | [Line-level error cases](../marven/report/02-model-comparison/line-error-cases.csv) |
| What did the models attend to? | [Explanation guide](../marven/report/05-explanations/README.md) | [Selected-example catalog](../marven/report/05-explanations/catalog.json) |
| Is Swin's perfect score reproducible? | [Independent audit](../marven/report/swin-audit.md) | [Audit JSON](../marven/report/swin-audit.json) |
| What did every training run save? | [Per-model pages](../marven/report/01-models/README.md) | [Metrics and probabilities](../marven/results/seed-42/) |

Each `predictions.npz` records validation/test identifiers, labels and class probabilities. Match rows by `(page_id, line_id)`, not by incidental row ordering. The CHURRO filename includes the selected block: `blk24_predictions.npz`. All 32 head records are in [results/probe](../marven/results/probe/).

## Nuremberg files

Use [the four-model report](../nuremberg-9/report/02-model-comparison/README.md) for both test protocols and the warning about S11/S12. [Per-model pages](../nuremberg-9/report/01-models/README.md) contain curves and diagnostics. [Five-seed results](../nuremberg-9/report/03-resnet18-vs-churro/README.md) are historical Nuremberg follow-up experiments, not additional MarVen seeds.

The original public export remains under [reports](../reports/). Large Nuremberg checkpoint and explanation-map archives remain in the existing [v1.0.0 release](https://github.com/emresulutas/nuremberg9-model-comparison/releases/tag/v1.0.0). Their original filenames and links are retained.

## Interpretation

Validation selects checkpoints and CHURRO depth. Test scores are evaluation outputs and must not be used to select a block. Scores from different datasets are not directly interchangeable. Attention and Grad-CAM are diagnostics, not proof of causal writer features. MarVen's two writers share a volume and scanning conditions; Nuremberg's tiny rare classes require the separately reported unseen-page analysis.

[Additional historical Nuremberg diagnostics](../nuremberg-9/report/01-models/resnet18/HISTORICAL_DIAGNOSTICS.md) | [Incomplete model-detail snapshot](../nuremberg-9/experiments/07_model_details/results/README.md)

[Nuremberg manuscript text and figures](../nuremberg-9/docs/paper/) | [Nuremberg training durations](../nuremberg-9/docs/paper/training-time.png)
