# Current project state

Updated 9 December 2026. This is the current reading entry; individual experiment logs retain their original dates.

## Completed

- Nuremberg-7 frozen CHURRO depth comparison and explainability: [archived report](../nuremberg-7/report/nuremberg_scribes/README.md).
- Nuremberg-9 CHURRO/ResNet18/ResNet50/Swin-Tiny comparison, both full-test and unseen-page evaluation, per-writer diagnostics and historical five-seed follow-up: [report](../nuremberg-9/report/README.md).
- MarVen original whole-line comparison, seed 42, shared page-disjoint split, frozen CHURRO blocks 1-32, block 24 selected on validation: [guide](../marven/README.md).
- MarVen training durations/epochs, saved predictions, explanation figures and fresh Swin checkpoint replay audit: [training summary](../MARVEN_TRAINING_SUMMARY.md).

## Publication layout

The public reader-facing repository is [emresulutas/nuremberg9-model-comparison](https://github.com/emresulutas/nuremberg9-model-comparison). The private `churro-nuremberg` development repository and original `handwriter-id` project remain separate provenance sources. The IIT GitLab handoff uses `franklin-vision-finetuning`; it is not the GitHub default branch.

BoXX development roots are `/home/esulutas/churro-nuremberg`, `/home/esulutas/churro-nuremberg-comparison` and `/home/esulutas/handwriter-id`. Raw datasets, feature caches, baseline checkpoints and run logs are kept on BoXX. The publication includes compact numeric records and reports, rather than a copy of the raw datasets.

## Current scope

MarVen uses original whole lines and seed 42 only. No augmentation, word-level training or extra seeds are required. GPUs 1, 2 and 3 are allowed; GPU 0 is excluded. Existing vision-encoder fine-tuning work is outside this publication update's training scope. No training was launched for the documentation/publication audit.

## Pending research

A third dataset is not selected or trained. BullingerDB, Inzigkofen, ScribbleLens and CCl-DB were considered; writer labels, sample distribution and reuse conditions must be checked before commitment. Staten-Generaal's locally inspected package has no verified writer labels and is not an implemented writer-identification experiment.

[Results guide](RESULTS_GUIDE.md) | [Reproduction](REPRODUCIBILITY.md) | [Paper plan](full-paper-plan.md)
