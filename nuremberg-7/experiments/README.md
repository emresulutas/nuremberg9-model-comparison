# experiments

One folder per method, each with its own config, code, `results/` and `slurm_logs/`.

| Folder | Method |
|--------|--------|
| `01_churro_probe/` | frozen CHURRO vision encoder + small head |
| `02_qwen_base_probe/` | same with the base Qwen2.5-VL encoder (comparison) |
| `03_swin_baseline/` | Swin baseline (comparison) |
| `comparison/` | tables and figures across the methods |

Folders are created together with their first file.
