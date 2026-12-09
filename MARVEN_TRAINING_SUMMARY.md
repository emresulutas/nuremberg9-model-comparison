# MarVen training summary

All runs used seed 42, original whole lines and a 200-epoch ceiling. Training stopped after ten epochs without an improvement of more than 0.0001 in validation macro-F1. The checkpoint with the best qualifying validation score was evaluated.

| Model | Epoch limit | Epochs run | Best epoch | Run time | Val macro-F1 | Test macro-F1 |
| --- | --- | --- | --- | --- | --- | --- |
| CHURRO block 24 | 200 | 35 | 25 | 1 s (head) | 99.38% | 97.94% |
| ResNet18 | 200 | 21 | 11 | 13 min 54 s | 99.59% | 99.37% |
| ResNet50 | 200 | 16 | 6 | 22 min 06 s | 98.97% | 98.96% |
| Swin-Tiny | 200 | 13 | 3 | 25 min 10 s | 98.75% | 100.00% |

CHURRO feature extraction took 363.580 seconds. Training and evaluating all 32 heads took 34.884 seconds. The CHURRO table entry is the selected head's runtime.

Swin-Tiny achieved the highest test macro-F1 on the shared 561-line held-out-page test. These results describe one seed and this fixed split.

[Summary PNG](marven/report/training-summary.png) · [Exact values](marven/report/training-summary.json) · [CSV](marven/report/training-summary.csv) · [Detailed methods](marven/METHODS.md)
