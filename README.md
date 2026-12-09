# Historical writer identification: Nuremberg and MarVen

Whole-line scribe identification with **frozen CHURRO-3B features**, **ResNet18**, **ResNet50** and **Swin-Tiny**. This repository brings together the Nuremberg studies and the completed MarVen comparison, including methods, split manifests, predictions, training histories and figures.

## Start here

| What you want to do | Open |
|---|---|
| See MarVen results, epochs and run times | [MarVen training summary](MARVEN_TRAINING_SUMMARY.md) |
| Browse the complete MarVen experiment | [MarVen guide](marven/README.md) and [report index](marven/report/README.md) |
| See the main Nuremberg-9 comparison | [Nuremberg report](nuremberg-9/report/README.md) |
| Find a figure, exact score or prediction file | [Results and artifact guide](docs/RESULTS_GUIDE.md) |
| Understand preprocessing, training and stopping rules | [MarVen methods](marven/METHODS.md) and [Nuremberg methods](nuremberg-9/experiments/05_model_comparison/README.md) |
| Reproduce an experiment or check this publication | [Reproduction guide](docs/REPRODUCIBILITY.md) |
| Understand data access and attribution | [Dataset setup](datasets/README.md) |
| Read the earlier seven-scribe experiment | [Nuremberg-7 archive](nuremberg-7/report/nuremberg_scribes/README.md) |
| See completed work and the next dataset decision | [Current project state](docs/project_state.md) and [paper plan](docs/full-paper-plan.md) |

## MarVen: two writers, one shared page-disjoint split

The released labelled subset contains **3,450 lines from 80 pages**. All four models use seed **42**, the same original whole lines, and the same split: 2,353 training lines, 536 validation lines and **561 test lines from 13 unseen pages**. No augmentation or word training is part of this MarVen comparison. CHURRO block **24** was selected using validation macro-F1 from all **32** separately trained linear heads.

![MarVen test macro-F1 for the four models](marven/report/02-model-comparison/final-result.png)

| Model | MarVen test macro-F1 | Nuremberg-9 full-test macro-F1 |
|---|---:|---:|
| CHURRO-3B frozen probe | 97.94% (block 24) | 88.66% (block 16) |
| ResNet18 | 99.37% | 91.23% |
| ResNet50 | 98.96% | 86.36% |
| Swin-Tiny | 100.00% | 90.56% |

These are **separate classification tasks**, not a pooled benchmark. Each score describes its own dataset, labels and split. The ImageNet baselines fine-tune their backbones; CHURRO trains a linear classifier on frozen features. The comparison does not isolate pretraining or architecture effects.

**Read the [Swin audit](marven/report/swin-audit.md) before interpreting 100%.** A fresh checkpoint replay reproduced the saved predictions and found no shared page IDs, line IDs or exact decoded-image duplicates across splits. However, the two writers occur in different parts of one volume. Page appearance and manuscript position remain possible cues; this small fixed test is not evidence of universal writer recognition.

[Exact MarVen scores](marven/report/02-model-comparison/scores.json) · [Block selection](marven/report/00-blocks/README.md) · [Epochs and timing](MARVEN_TRAINING_SUMMARY.md) · [Explanation gallery](marven/report/05-explanations/README.md)

## Nuremberg: nine-writer comparison and earlier seven-writer study

The four-model comparison uses **7,636 test lines and nine labels**. Its original split includes page sharing for the very small S11/S12 classes. A separate **7,583-line, seven-writer unseen-page subset** excludes every test page seen during training or validation. ResNet18 leads the four initial classifiers on both evaluations (91.23% and 93.95% macro-F1).

![Nuremberg-9 full-test macro-F1](nuremberg-9/report/02-model-comparison/final-result.png)

[Both test sets and limitations](nuremberg-9/report/02-model-comparison/README.md) · [Five-seed historical ResNet18/CHURRO comparison](nuremberg-9/report/03-resnet18-vs-churro/README.md) · [Training durations](nuremberg-9/docs/paper/training-time.png)

The five-seed Nuremberg study and older word/augmentation experiments are historical records. They do not describe the seed-42-only, original-line MarVen protocol. Existing CHURRO vision fine-tuning work is archived separately; the MarVen experiment does not fine-tune that encoder.

## Use the repository

**Reading results requires no installation or GPU.** Start with the links above. PNGs are accompanied by CSV/JSON evidence. For an offline numerical check:

```bash
python -m pip install numpy pillow
python scripts/verify_publication.py
```

For data preparation, training, report regeneration and environment details, follow [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md). Training uses Linux and a CUDA environment; the MarVen runner only allows physical GPUs 1, 2 and 3.

```text
marven/          completed two-writer experiment, report and compact numerical records
nuremberg-9/     main nine-writer experiment, reports and scripts
nuremberg-7/     earlier seven-writer study and block-selection evidence
reports/        original public Nuremberg export (existing links retained)
src/            shared preprocessing and frozen CHURRO utilities
datasets/       data acquisition/setup instructions; raw datasets stay external
splits/         original public Nuremberg split manifests
docs/           reading guide, reproduction, project status and publication audit
```

## Data, models and citation

Nuremberg images originate from [Nuremberg Letterbooks](https://zenodo.org/records/13881575), CC BY 4.0. MarVen provenance and the difference between the full collection and this labelled subset are documented in [dataset setup](datasets/README.md). Backbone sources are [CHURRO-3B](https://huggingface.co/stanford-oval/churro-3B), torchvision ResNet weights and timm Swin-Tiny weights. Please cite the original dataset and model publications when reusing their resources; this repository does not replace their terms.

[Publication audit and archive boundaries](docs/PUBLICATION_AUDIT.md)
