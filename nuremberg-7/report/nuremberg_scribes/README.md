# Scribe identification on the Nuremberg Letterbooks: results for review

Scribes [1, 2, 6, 7, 8, 9, 10] (7 best represented), page-disjoint split `nuremberg-7/docs/split_v1.json` (seed 42). Task: which scribe wrote a text line? Frozen CHURRO vision encoder, one linear layer on top, grayscale input. Run `plain` = no augmentation, plain cross-entropy (first experiment, as advised); run `weighted` (if present) = same with class weights.

## All results (bAcc = balanced accuracy, mAP = mean average precision, same-page = balanced accuracy on test pages with at least two scribes)

| run | depth | best epoch | val bAcc | val F1 | test bAcc | test F1 | test acc | test AUC | test mAP | bAcc same-page |
|---|---|---|---|---|---|---|---|---|---|---|
| plain | blk8 | 41 | 0.832 | 0.865 | 0.835 | 0.856 | 0.935 | 0.985 | 0.901 | 0.834 |
| plain | blk16 | 32 | 0.880 | 0.907 | 0.898 | 0.911 | 0.961 | 0.989 | 0.927 | 0.899 |
| plain | blk24 | 14 | 0.872 | 0.895 | 0.881 | 0.904 | 0.956 | 0.989 | 0.928 | 0.882 |
| plain | blk32 | 29 | 0.833 | 0.865 | 0.833 | 0.860 | 0.938 | 0.984 | 0.900 | 0.828 |
| plain | out | 21 | 0.827 | 0.854 | 0.822 | 0.853 | 0.930 | 0.977 | 0.883 | 0.816 |
| weighted | blk8 | 38 | 0.861 | 0.822 | 0.892 | 0.816 | 0.913 | 0.984 | 0.890 | 0.890 |
| weighted | blk16 | 32 | 0.887 | 0.883 | 0.905 | 0.882 | 0.951 | 0.989 | 0.924 | 0.904 |
| weighted | blk24 | 46 | 0.884 | 0.879 | 0.917 | 0.892 | 0.950 | 0.989 | 0.930 | 0.918 |
| weighted | blk32 | 48 | 0.851 | 0.815 | 0.883 | 0.815 | 0.916 | 0.981 | 0.888 | 0.877 |
| weighted | out | 44 | 0.839 | 0.780 | 0.876 | 0.799 | 0.905 | 0.978 | 0.867 | 0.862 |
| band shortcut | - | - | 0.303 | - | 0.275 | - | 0.546 | - | - | - |

### Run `plain`: best depth by validation macro-F1 is **blk16**
(chosen on validation only; the test set decides nothing)

| scribe | test lines | recall | ROC-AUC | AP |
|---|---|---|---|---|
| S1 | 2711 | 0.966 | 0.994 | 0.990 |
| S2 | 306 | 0.892 | 0.995 | 0.890 |
| S6 | 235 | 0.847 | 0.981 | 0.893 |
| S7 | 1440 | 0.963 | 0.997 | 0.983 |
| S8 | 289 | 0.813 | 0.982 | 0.858 |
| S9 | 2602 | 0.992 | 0.999 | 0.999 |
| S10 | 32 | 0.812 | 0.974 | 0.876 |

Same-page test (80 pages, 2519 lines, scribes ['S1', 'S2', 'S6', 'S7', 'S8', 'S9', 'S10']): accuracy 0.950, balanced accuracy 0.899.

Most frequent confusions (test): S8 predicted as S1: 40, S7 predicted as S1: 32, S1 predicted as S8: 27, S6 predicted as S2: 20, S1 predicted as S9: 19

### Run `weighted`: best depth by validation macro-F1 is **blk16**
(chosen on validation only; the test set decides nothing)

| scribe | test lines | recall | ROC-AUC | AP |
|---|---|---|---|---|
| S1 | 2711 | 0.935 | 0.993 | 0.989 |
| S2 | 306 | 0.886 | 0.994 | 0.871 |
| S6 | 235 | 0.877 | 0.982 | 0.876 |
| S7 | 1440 | 0.957 | 0.996 | 0.983 |
| S8 | 289 | 0.848 | 0.984 | 0.854 |
| S9 | 2602 | 0.992 | 0.999 | 0.999 |
| S10 | 32 | 0.844 | 0.972 | 0.894 |

Same-page test (80 pages, 2519 lines, scribes ['S1', 'S2', 'S6', 'S7', 'S8', 'S9', 'S10']): accuracy 0.939, balanced accuracy 0.904.

Most frequent confusions (test): S1 predicted as S8: 68, S1 predicted as S7: 30, S1 predicted as S2: 29, S8 predicted as S1: 27, S2 predicted as S6: 24

## How this folder is organised
- **0_data/**: lines and pages per scribe and split (pies, bars, table), and scribe-vs-book heatmap.
- **1_methods/**: what was done and why, including why each metric.
- **2_results_per_model/<run>/<depth>/**: training curves, confusion matrices (counts and recall), per-scribe precision/recall/F1, correct-vs-wrong pies, ROC and precision-recall curves, accuracy per book, per page and on same-page test lines.
- **3_comparison/**: all runs and depths side by side (table, CSV, bars, recall per scribe).
- **4_explainability/**: evidence maps of the encoder (where each token pushes the decision).

## Read this first
- Scribes are strongly tied to books (`0_data/scribe_vs_book_heatmap.png`). A model can score well by recognising the book (paper, scan) instead of the hand. The **band shortcut baseline** shows what that cheat achieves; a real result must be clearly above it. Two checks go further: accuracy per book, and the **same-page test**, where the paper is identical for every scribe.
- Rare scribes (e.g. S10) have few lines and few pages, so their recall is noisy. Judge macro-F1 and balanced accuracy, not plain accuracy.
- Depth is chosen on validation only; the test set is reported once per depth.
