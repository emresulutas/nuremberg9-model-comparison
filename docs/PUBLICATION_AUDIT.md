# Publication audit

Audit date: **9 December 2026**. The intended reader-facing destination is [emresulutas/nuremberg9-model-comparison](https://github.com/emresulutas/nuremberg9-model-comparison), default branch `main`.

## Sources checked

| Source | Observed state before this update | Publication decision |
|---|---|---|
| Public GitHub comparison repo | `main` at `c7cc0fb48e1c1302d4ce4d7f698e86b3b0f15aa4`; Nuremberg export present | Preserve existing `reports/`, release links and published scores |
| Private GitHub development repo | `churro-nuremberg`, `main` at `b533458`; comparison branch at `b98b754` | Treat as development provenance, not the public entry point |
| IIT GitLab handoff | `franklin-vision-finetuning`, `ef21eaf15ffdf61678a8c6eef931168cd8a6ce7b` | Copy the completed original-line MarVen report and compact numerical records |
| BoXX comparison working tree | `/home/esulutas/churro-nuremberg-comparison`, branch at `b98b754`, many uncommitted changes | Inspect read-only; export only identified missing completed artifacts into documented snapshots |
| Earlier BoXX projects | `/home/esulutas/churro-nuremberg` and `/home/esulutas/handwriter-id` | Preserve provenance; no raw dataset or live job changes |

## Included and improved

- Completed MarVen four-model report: 54 PNGs, all 32 frozen-CHURRO head records, validation-selected block 24, baseline metrics/probabilities, split metadata, timing summaries and independent Swin audit.
- Root training summary, English MarVen methods, reading/reproduction guides, explicit optimizer/LR/stopping rules and package-version provenance.
- The earlier Nuremberg-7 study, its split, frozen-probe training source and report archive; this also resolves a dependency used by the shared probe code.
- Existing Nuremberg paper material and training-duration figure. Historical estimates remain labelled as such; they are not new timings.
- A [BoXX snapshot manifest](boxx-snapshot-2026-12-09.json) for **25 completed** Nuremberg model-detail metric files plus six additional diagnostic/data artifacts. [Snapshot limits](../nuremberg-9/experiments/07_model_details/results/README.md).
- A numerical/image/link verifier that runs without models or CUDA: [verify_publication.py](../scripts/verify_publication.py).

## Boundaries

No training was started, resumed or cancelled for this publication. No vision encoder implementation or weights were edited. GPU 0 was not used. At the BoXX inventory snapshot, pre-existing Nuremberg model-detail jobs were still running; the additional metric grid is therefore incomplete. Its historical seeds, word inputs and augmentation must not be presented as MarVen experiments.

Raw datasets, baseline `.pt` checkpoints and feature caches are not committed. Existing Nuremberg heavyweight release archives remain available. Full MarVen checkpoint replay requires the original BoXX artifacts; the repository's offline verifier recomputes scores from saved probabilities, not from model weights.

The BoXX working tree and the GitLab handoff differ in several report/source files. This update preserves the canonical published comparison scores and adds separate provenance snapshots rather than silently replacing them with live, partly unfinished outputs. Cancelled MarVen word/augmentation scripts and exploratory reports remain outside the active publication.

## Verification

The verification command is `python scripts/verify_publication.py`. Its [saved machine-readable report](publication-verification.json) records the current checked artifact counts and score calculations. Relative Markdown/image links and source syntax are also checked before commit. Core CHURRO source files are checked against the archived SHA256 record; one historical trainer's original CRLF bytes are preserved to retain its recorded hash.

The fresh Swin checkpoint replay was performed for the original experiment and is documented in [swin-audit.md](../marven/report/swin-audit.md). This publication audit does not repeat GPU inference and does not remove the recorded manuscript-position confound.

[Home](../README.md) | [Results guide](RESULTS_GUIDE.md) | [Reproduction](REPRODUCIBILITY.md)
