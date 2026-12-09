# Swin-Tiny result audit

The saved epoch-3 checkpoint was loaded afresh and evaluated again on the original train, validation and test images. The replay produced exactly the saved validation and test probabilities, with zero prediction disagreements.

| Partition | Pages | Lines | Accuracy | Macro-F1 |
|---|---:|---:|---:|---:|
| Train | 55 | 2,353 | 100% | 100% |
| Validation | 12 | 536 | 98.88% | 98.75% |
| Test | 13 | 561 | 100% | 100% |

Both writers are represented in the test set. Writer A has 172 lines and Writer B has 389. The test confusion matrix is diagonal, with 172 and 389 correct predictions.

## Split and image checks

All three pairs of partitions were compared. Shared page IDs, shared line IDs and identical decoded grayscale pixels were zero in every comparison.

A 64-bit image difference hash identified four test-to-training pairs at Hamming distance at most three. Visual inspection showed different handwritten text in all four pairs, with similar overall shading and line layout. The pairs are retained for review. [Candidate comparison](swin-near-image-candidates.png)

## Training behavior and interpretation

The upper limit was 200 epochs. Training stopped after 13 epochs, ten epochs after the selected checkpoint. Checkpoint selection required a validation macro-F1 gain greater than 0.0001. Epoch 3 qualified at 98.7453%. The slightly higher score at epoch 4, 98.7487%, was below that improvement threshold.

Training loss continued to fall after epoch 3 while validation scores remained around 98–99%. This pattern warrants caution about later-epoch fitting. The reported test result comes from the earlier validation-selected checkpoint.

This audit reproduced the perfect test score and found no overlap under the checks above. The dataset has two writing styles from a single manuscript, with writer identity correlated with position in the volume. Shared scanning conditions and page appearance may contribute to discrimination. The audit cannot isolate handwriting cues from those factors. The 100% score describes this fixed 13-page test and seed 42.

[Exact audit values and training history](swin-audit.json) · [Audit script](../audit_swin.py) · [Training summary](training-summary.md)
