# MarVen methods and training settings

This completed study compares Writer A and Writer B from original whole lines using seed 42, one shared page-disjoint split, frozen CHURRO-3B features and three fully trained image backbones. There is no data augmentation or word-based training in this comparison. Historical Nuremberg experiments and optional MarVen extensions have separate scopes.

## Data and split

`marven/data.py` prepares the released data. `LineLevelDataset/Style0` supplies Writer A (class 0) and `Style1` supplies Writer B (class 1). There are 80 pages and 3,450 lines: 1,056 by A and 2,394 by B. The `General` directory repeats these lines and is not an additional sample source.

The shared `src.data.nuremberg_split.make_split` algorithm uses seed 42 and target train/validation/test proportions of 70/15/15. Assignment is at page level and reduces deviations from target line counts.

| Partition | Pages | Lines | Writer A | Writer B |
| --- | ---: | ---: | ---: | ---: |
| Train | 55 | 2,353 | 701 | 1,652 |
| Validation | 12 | 536 | 183 | 353 |
| Test | 13 | 561 | 172 | 389 |

PAGE XML line polygons are matched to released line names. The shared `crop_line` routine adds a four-pixel margin, fills pixels outside the polygon with the local median paper color and converts to grayscale. It prepares 3,449 lines this way. The polygon for `Ms_Cl_IV_035_059_4` contains only one point, so that line uses the released crop. Transcriptions come from the same-stem released TXT files; lines `001_29` and `007_20` have small TXT/XML differences.

Page identities, line identities and image duplicates are checked. Writer labels correlate with manuscript sections, so holding out pages does not remove every possible content or section shortcut. Mixed-writer page 025 is in training. A majority baseline based on the single manuscript gives test balanced accuracy 0.5. Results describe one seed and one fixed split, rather than repeated-split uncertainty.

## Inputs and models

Shared whole-line preprocessing preserves the complete line. Resizing preserves aspect ratio subject to rounding dimensions to multiples of 28 and a 50,176–1,003,520 pixel budget. Grayscale images are repeated across three channels.

ResNet18 uses torchvision ImageNet1K V1 weights; ResNet50 uses ImageNet1K V2 weights. Swin-Tiny is timm's `swin_tiny_patch4_window7_224`. Each receives a two-class output head and trains all backbone parameters. Inputs use ImageNet mean `[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]`. `marven/baseline.py` adapts the Nuremberg baseline trainer to two classes.

CHURRO uses the frozen visual tower of `stanford-oval/churro-3B`, loaded through `src.models.churro_encoder` in evaluation mode. Tokens at each block output are mean-pooled in FP32. Outputs for all blocks 1–32 are collected in the same forward pass and stored in FP16 when representable. Nonfinite results are re-extracted in FP32. A separate two-class linear head is trained for each block. Feature means and standard deviations are estimated from training data only, with standard deviations clipped to at least `1e-6`.

The highest validation macro-F1 selects the block; an exact tie favors the lower block number. The selected block is 24. Test results are reported for all blocks, but do not determine the selected block.

## Sampling and loss

Training uses square-root sampling with replacement. Each line's sampling weight is the inverse square root of its class count. Each epoch draws as many samples as there are training lines, so expected total class sampling share is proportional to the square root of its count.

Cross-entropy uses effective-number weights calculated from expected sampled class counts, with `beta=0.999`. The raw weight is `(1-beta)/(1-beta**n)` and is normalized to weighted mean one over expected draws. Sampling and weights use training data only; validation and test samples remain unchanged.

## Optimization and stopping

| Model | Optimizer | Initial learning rate | Weight decay | Logical batch |
| --- | --- | ---: | ---: | ---: |
| CHURRO linear head | AdamW | 0.001 | 0.0001 | 512 |
| ResNet18 / ResNet50 | AdamW | 0.0003 | 0.0001 | 32 |
| Swin-Tiny | AdamW | 0.0001 | 0.05 | 32 |

AdamW uses PyTorch defaults `betas=(0.9, 0.999)`, `eps=1e-8`, and `amsgrad=False`. The ceiling is 200 epochs. Same-size images are grouped under a 1,003,520-pixel forward-pass budget. Gradients from subgroups within a logical batch accumulate into one optimizer step. Baselines use GPU autocast and GradScaler; CHURRO heads train on CPU in FP32.

`ReduceLROnPlateau` monitors validation macro-F1 with `mode=max`, `factor=0.5` and `patience=3`. Remaining defaults are `threshold=0.0001`, `threshold_mode=rel`, `cooldown=0`, `min_lr=0`, and `eps=1e-8`. A scheduler improvement must exceed the scheduler's best score multiplied by 1.0001; four consecutive non-improving epochs trigger a learning-rate reduction.

Checkpoint selection and early stopping use a separate absolute threshold. A checkpoint improves only when validation macro-F1 exceeds the previous best by more than `0.0001` (0.01 percentage points). Training stops after ten epochs without such improvement. The number of learning-rate reductions is not a stopping condition. Test evaluation uses the selected validation checkpoint.

## Reports and timing

Reports include macro-F1, balanced accuracy, accuracy, per-writer precision/recall/F1 and support, confusion matrices, training curves, errors, confidence and page analyses. Grad-CAM and applicable attention visualizations use the same selected lines across models. Figures and machine-readable results are linked from the [report index](report/README.md).

`marven/run.py` measures stage wall time with `perf_counter`, including evaluation and artifact writing. CHURRO feature extraction, the full 32-head sweep and the selected head are reported separately. The [training summary](report/training-summary.md) gives actual epochs, selected checkpoint epochs, scores and timing. The [Swin audit](report/swin-audit.md) records independent checkpoint replay and split/image-duplicate checks.

The Linux orchestrator allows physical GPUs 1, 2 and 3. Each child process receives one GPU through `CUDA_VISIBLE_DEVICES`; a GPU is eligible when reported used memory is below 256 MiB. Two CPU stages can run concurrently, and each subprocess uses two OpenMP/MKL threads. Default live status is `cache/marven-paper/status.json`, with stage logs in `logs/` and durations in `timing/` beneath that run directory.

## Recorded environment

The archived [environment record](results/environment.json) reports Python 3.11.17 and the package versions below, together with SHA256 hashes of shared reference source files. This is the recorded training environment, not a fully locked installation specification.

| Package | Recorded version |
| --- | --- |
| torch | 2.14.1 |
| torchvision | 0.29.1 |
| timm | 1.0.31 |
| transformers | 5.20.2 |
| safetensors | 0.8.0 |
| huggingface_hub | 2.3.0 |
| Pillow | 13.0.0 |
| NumPy | 2.4.6 |
| SciPy | 1.17.1 |
| scikit-learn | 1.9.1 |
| matplotlib | 3.11.2 |
| seaborn | 0.13.2 |
| albumentations | 2.0.8 |
| opencv-python-headless | 5.0.0.93 |
| defusedxml | 0.7.1 |

The environment and source-hash inventory include augmentation and word-processing packages/files because code is shared with historical Nuremberg work. Their presence does not indicate augmentation or word-based training in this MarVen comparison. Root `requirements.txt` lists shared dependencies without locking this environment. A rerun records its own `environment.json`; resuming is rejected when recorded package versions or reference hashes differ.
