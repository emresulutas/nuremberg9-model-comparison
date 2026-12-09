# Methods and Materials

We used 50,515 annotated lines from nine scribes in the Nuremberg Letterbooks (Mayr et al., 2025). We split by page for seven scribes and by line for S11 and S12, who had only five and three annotated pages, respectively (Fig. 1). The unseen-page test contained 7,583 lines from pages absent from training and validation.

<img src="dataset-split.png" width="650" alt="Log-scale bars and exact line counts by scribe and split. Totals are 35,257 training, 7,622 validation, and 7,636 test lines.">

*Figure 1. Annotated lines per scribe and split. Bar heights use a logarithmic scale. Exact counts appear below the bars.*

We masked PAGE XML line crops, converted them to grayscale and resized them while preserving their proportions. All models predicted one scribe per line using the same splits. We fine-tuned ImageNet-initialized ResNet18, ResNet50 and Swin-Tiny end to end. For CHURRO-3B, we trained a linear classifier on mean-pooled features from frozen block 16, selected in our earlier seven-scribe study. We then fine-tuned that classifier jointly with visual blocks 8–16.

We used square-root class sampling and effective-number loss weights. The main comparison and CHURRO fine-tuning used seed 42. We also compared ResNet18 and frozen CHURRO across five seeds (42–46). We selected checkpoints by validation macro-F1 and scored each test set over the scribes it contained. [Experiment settings and commands](experiment-settings.md)
