# MarVen scope and verification

The published comparison uses original whole lines, seed 42 and one shared page-disjoint split. Completed outputs include all 32 frozen CHURRO linear heads, validation-selected block 24, ResNet18, ResNet50 and Swin-Tiny, their metrics, errors, curves, writer diagnostics, explanation panels and timing summaries.

Word-based training and augmentation are excluded from this MarVen comparison. Earlier exploratory outputs were archived on BoXX under `cache/marven-paper/excluded-experiments/report-before-original-lines`; they are not evidence for the reported original-line scores.

The original full-run verifier checked split identifiers, probabilities, metrics and required training artifacts. The later saved [verification record](results/verification.json) reports 54 PNGs. A separate [Swin audit](report/swin-audit.md) reloaded epoch 3 and reproduced validation/test probabilities. Its conclusions remain limited to the recorded split; manuscript position and appearance are possible cues.

A one-point XML polygon required the released line crop, and two TXT/XML text differences use the released TXT. These exceptions are recorded in [methods](METHODS.md) and [metadata](results/split/metadata.json).

For this publication-only checkout, use [scripts/verify_publication.py](../scripts/verify_publication.py). It does not require the external raw images, feature caches or baseline checkpoints. The original `verify.py` requires those complete run artifacts and must not be used as if they were included here.

[Training summary](../MARVEN_TRAINING_SUMMARY.md) | [Publication audit](../docs/PUBLICATION_AUDIT.md)
