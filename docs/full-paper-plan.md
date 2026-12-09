# Full-paper plan

Updated 9 December 2026.

## Completed experiments

1. Retain the Nuremberg-9 four-model comparison and report full-test and unseen-page results separately. The tiny S11/S12 classes share pages across the original partitions; the full test must not be described as fully page-disjoint.
2. Add the completed MarVen comparison using only original whole lines, one shared page-disjoint split and seed 42. Compare frozen CHURRO features plus a linear head against fine-tuned ResNet18, ResNet50 and Swin-Tiny.
3. Explain CHURRO depth selection. MarVen compares all blocks 1-32 with a separate linear-head fit per block and selects block 24 on validation macro-F1. Nuremberg's earlier seven-writer depth study supports block 16; do not claim a new Nuremberg 32-block sweep.
4. Include per-model metrics, training curves, errors, per-writer results, confidence/page diagnostics and explanation galleries.
5. Report epoch limits, actual epochs, selected checkpoint epochs and measured run times. Separate CHURRO feature extraction, all-head sweep and the selected head's fit. The Nuremberg timing figure includes historical estimates; preserve its source and uncertainty.
6. Discuss Swin's MarVen audit and residual manuscript-position/scanning confounds. A reproduced 100% score on 561 lines does not establish unconstrained generalization.

## Third dataset: decision pending

Choose a further historical dataset only after verifying page/line-to-writer labels, per-writer page/line counts, licensing and a leakage-aware split. Candidate discussions include BullingerDB, Inzigkofen, ScribbleLens and CCl-DB. No third-dataset results exist in this repository. The Staten-Generaal package was inspected, but writer identities were absent, so it is not currently usable for supervised writer identification.

For the chosen dataset, keep seed 42, original whole lines, the same four model families and an independent 1-32 frozen-CHURRO head sweep. Choose its block on its own validation macro-F1. Document every change needed for its annotation format; do not silently change the Nuremberg/MarVen comparison protocol.

## Scope boundaries

Existing CHURRO vision fine-tuning is historical work and remains separate. This plan does not authorize further encoder training. Historical Nuremberg word/augmentation/multiple-seed experiments are retained as context, not applied to MarVen or a new dataset without a new decision.

## Manuscript checks

Use 7,636 full-test Nuremberg lines and 7,583 unseen-page lines. Explain that the latter represents seven writers while every model still has nine output labels. Present macro-F1 as the primary class-balanced metric, retain sample supports, state one-seed limitations for MarVen, and avoid interpreting explanation maps as causal evidence.

[Results guide](RESULTS_GUIDE.md) | [MarVen methods](../marven/METHODS.md) | [Nuremberg comparison](../nuremberg-9/report/02-model-comparison/README.md)
