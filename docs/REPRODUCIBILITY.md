# Reproduction guide

## Read and validate without training

Clone the public repository and open its README:

```bash
git clone https://github.com/emresulutas/nuremberg9-model-comparison.git
cd nuremberg9-model-comparison
python -m pip install numpy pillow
python scripts/verify_publication.py
```

The publication verifier checks saved probabilities, numeric metrics, block selection, page separation, figures and navigation. It does not load a model, download weights, use a GPU or start training. It is different from `marven/verify.py`, which checks a full BoXX run and requires source crops and checkpoints.

## Training prerequisites

Use Linux with a compatible NVIDIA driver, CUDA-enabled PyTorch and Python. MarVen was recorded under Python 3.11.17. Install a compatible torch/torchvision pair for your hardware, then the shared requirements:

```bash
python -m pip install -r requirements-marven.txt
```

The dependency list is not a lockfile. [environment.json](../marven/results/environment.json) is the authoritative recorded package/source-hash snapshot. Read it alongside [METHODS.md](../marven/METHODS.md) before attempting numerical reproduction. This publication audit did not reinstall or retrain that environment.

Obtain the original [datasets](../datasets/README.md) and pretrained weights. Dataset samples, large features and baseline checkpoints are external. Keep original identifiers and directory layout; do not combine duplicate `General` and labelled MarVen crops.

## MarVen pipeline

From the repository root, inspect stages on Linux:

```bash
python -B marven/run.py --list
```

Use the [MarVen guide](../marven/README.md) for the full rerun command with separate cache/run/report directories. It trains 32 frozen-feature heads and three end-to-end baselines. All runs use seed 42. The runner permits only physical GPUs 1, 2 and 3, assigns one GPU per child, and waits for available memory. Do not select GPU 0.

On BoXX, attach to the existing long-run session before issuing the command:

```bash
tmux attach -t churro
```

`--target` includes dependencies and may train missing prerequisites, even for `report` or `verify`. It must not be used as an inspection-only command. Rerunning the same full command resumes completed stages only when outputs and the recorded environment meet the runner's checks.

Additional summary generation and the original checkpoint audit require a complete local run; see [MarVen artifact locations](../marven/README.md#artifact-locations). Published run summaries refer to the original measurements, not timings from this documentation update.

## Nuremberg pipeline

[The comparison experiment](../nuremberg-9/experiments/05_model_comparison/README.md) documents preparation, the saved frozen block-16 reference, baseline training and scoring. Run it from the repository root with its original caches and trained reference available. The [public reports](../reports/) and [split manifests](../splits/) support inspection without training.

Nuremberg's historical scripts include server-specific paths and reuse cached CHURRO features; cloning alone does not recreate those external artifacts. Existing heavyweight Nuremberg checkpoint and explanation archives are in [release v1.0.0](https://github.com/emresulutas/nuremberg9-model-comparison/releases/tag/v1.0.0).

Historical word/augmentation/five-seed experiments are retained for provenance. They are not required for MarVen reproduction. Vision fine-tuning is outside the present workflow; no encoder training or GPU jobs were started during publication.

## Interpreting a reproduced result

Keep validation-based checkpoint/depth selection. Do not select a block from test scores. Reuse the page manifest to preserve the published evaluation; changing the split defines another experiment. On Nuremberg report both the original full test and the subset of unseen pages. On MarVen report the small two-writer, one-volume nature of the task, even when the saved test score is perfect.
