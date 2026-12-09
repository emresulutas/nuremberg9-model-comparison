# Results

ResNet18 achieved the highest macro-F1 among the four initial models on both test sets (Fig. 2). CHURRO-3B was trained to transcribe historical text. With its visual encoder frozen, CHURRO trailed ResNet18 by 3.61 percentage points on unseen pages. This gap motivated us to fine-tune CHURRO's visual blocks 8–16 for scribe identification.

<img src="results-macro-f1.png" width="650" alt="Test macro-F1 for four initial models and the CHURRO 8–16 fine-tuning run. Fine-tuning shifted CHURRO from 88.66% to 91.65% on the full test and from 90.34% to 93.94% on unseen pages.">

*Figure 2. Test macro-F1 at seed 42 for the four initial models and the single CHURRO 8–16 run (last row). Lines connect the frozen and fine-tuned CHURRO scores within each test set. The full test included 7,636 lines from nine scribes. The unseen-page subset included 7,583 lines from seven scribes.*

Training loss decreased across all ten epochs of CHURRO fine-tuning. Validation macro-F1 peaked at 91.71% in epoch 6, and we used that checkpoint for test evaluation.

ResNet18 outscored frozen CHURRO on both test sets at each of five seeds. On unseen pages their mean macro-F1 was 93.22% and 90.10%, respectively, with sample standard deviations of 0.72 and 0.36 percentage points. At seed 42, fine-tuned CHURRO scored 0.42 percentage points above ResNet18 on the full test and reached 93.94% on unseen pages, compared with 93.95% for ResNet18.

Using unrounded scores, we measured macro-F1 gains of 2.99 percentage points on the full test and 3.59 on unseen pages relative to the frozen probe. On unseen pages, the number of misclassified lines fell from 319 to 164, a 48.6% reduction. For scribe S8 (289 unseen-page lines), F1 rose from 82.43% to 92.61%.
