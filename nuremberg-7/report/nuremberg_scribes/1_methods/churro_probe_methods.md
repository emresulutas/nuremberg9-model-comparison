# Method: frozen CHURRO vision encoder + linear head

> **In short.** Every text line is cut out of its page and shown to the *vision encoder* of CHURRO
> (frozen: it is never trained). The encoder's output is averaged into one vector per line. One linear
> layer on top of that vector is trained to say which of 7 scribes wrote the line. How well this works
> tells us how much scribe information the encoder already carries.

## At a glance

| | |
|---|---|
| **Task** | Which scribe wrote a given text line of the Nuremberg Letterbooks? |
| **Scribes** | 7: numbers 1, 2, 6, 7, 8, 9, 10 (every scribe with at least 150 lines) |
| **Lines** | 50,378 = 35,162 train + 7,601 validation + 7,615 test |
| **Split** | by page, 70 / 15 / 15 %, seed 42 (`nuremberg-7/docs/split_v1.json`) |
| **Encoder** | CHURRO-3B vision tower, frozen (CHURRO = Qwen2.5-VL-3B fine-tuned for historical documents) |
| **Classifier** | one linear layer, one per encoder depth |
| **Runs** | `plain` (plain cross-entropy) and `weighted` (inverse-frequency class weights) |
| **Headline metrics** | balanced accuracy and macro-F1, recall per scribe |

## Pipeline

```
page image -> cut out line -> grayscale -> CHURRO vision encoder -> mean over tokens -> linear layer -> scribe
(XML polygon)                              (32 blocks, frozen)       5 vectors per line  (trained)
                                                                    blk8 blk16 blk24 blk32 out
```

## 1. Data

- Labels come from the **basic** PAGE XML files: one scribe number per text line.
- Lines with several scribe numbers (250) or none (202) are skipped.
- The split is **by page**: all lines of a page go to the same set, so the model cannot memorise a page
  (same paper, ink and scan) instead of a hand.
- Scribes are balanced across the three sets (greedy, rarest scribes first), so every scribe appears in
  train, validation and test.

## 2. Input to the encoder

1. **Cut out the line:** bounding box of the line polygon plus 4 px. Pixels outside the polygon are painted
   with the paper colour, so neighbouring lines do not leak into the crop.
2. **Grayscale** (kept as 3 channels), as in the MarVen runs. The colour of the paper differs between
   books, so colour could give away the book.
3. **Resize** to a multiple of 28 px, between 50,176 and 1,003,520 pixels in total. A typical line
   (1876 x 140 px) is kept near its original size. The line goes through the encoder in one piece
   (no sub-patches of lines).

## 3. Encoder and features

- Only the **vision tower** of CHURRO-3B is loaded (32 transformer blocks, 1280-d). The language model is
  dropped. The weights are **frozen**. fp16 with sdpa attention (the RTX 2080 Ti has no bf16).
- The encoder turns a line into several hundred *tokens*. All tokens are **averaged** (mean pooling) into
  one vector, taken at five places:

| Name | Where | Size |
|---|---|---|
| `blk8`, `blk16`, `blk24`, `blk32` | output of transformer block 8, 16, 24, 32 | 1280 |
| `out` | after the patch merger, the last output (what the language model would receive) | 2048 |

One classifier is trained per depth, to see **which depth carries the most scribe information**.

- **fp16 overflow.** In one test line (Band2, page 0058, scribe 1) the fp16 computation overflowed (NaN).
  That single line was recomputed in fp32 (`repair_features.py`). A line that stays non-finite would be
  dropped with a warning and counted in `summary.json`.

## 4. Classifier and training

| Setting | Value |
|---|---|
| Model | one linear layer on standardised features (mean and std from train only) |
| Loss | cross-entropy (`plain`); with class weights = n_lines / (7 x lines of scribe) (`weighted`) |
| Optimiser | AdamW, learning rate 1e-3, weight decay 1e-4 |
| Batch size / epochs | 512 / at most 200 |
| Learning-rate schedule | ReduceLROnPlateau on validation macro-F1: halve after 3 epochs without gain |
| Early stopping | stop after 10 epochs without gain in validation macro-F1; keep the best epoch |
| Augmentation | none |

`plain` is the first experiment as advised by the supervisor (use the models as they are: the project
question is RAG, not squeezing the vision model). `weighted` was the best setting in MarVen and shows how
much class weights matter here.

## 5. Choosing the winner

The **depth is chosen on validation macro-F1.** The test set is only reported, never used for a choice.
The section "Outcome" at the end of this file lists which depth won (generated from the results).

## 6. Metrics: what each one tells you

| Metric | In one sentence | Why we use it |
|---|---|---|
| **Accuracy** | share of lines that are correct | S1 + S9 are 70 % of the lines, so it flatters; not trusted alone |
| **Balanced accuracy** | mean of the recall of every scribe | rare scribes count as much as big ones; the honest headline |
| **Macro-F1** | mean of the F1 of every scribe | same idea, also punishes false alarms; picks epoch and depth |
| **Recall** | of the lines of scribe X, share found | shows which scribe is the problem |
| **Precision** | of the lines called X, share really X | shows which scribe is over-called |
| **F1** | balance of precision and recall | one number per scribe |
| **Confusion matrix** | rows = true scribe, columns = predicted | shows who is mistaken for whom |
| **ROC-AUC** | how well scribe X is separated from the rest at any threshold (1 = perfect, 0.5 = coin) | independent of the decision threshold |
| **Average precision (PR-AUC)** | same, as precision vs recall | more honest for rare scribes than ROC |
| **Band shortcut baseline** | "predict the main scribe of the line's book" | shows how far the book alone gets you; the model must be far above |
| **Accuracy per book / per page** | the same score inside each book / page | is the model good everywhere, are the errors spread out |
| **Same-page test** | balanced accuracy on test pages that hold at least two scribes | paper, ink and scan are identical there, so success means the model reads the hand (MarVen analogue: page 025, where Writer A switches to B on one sheet) |

## 7. Explainability: where does the encoder look?

Two scripts, both on the same test lines (most confident correct and wrong lines per scribe):

- `explain.py`: evidence maps for the `out` head (weakest depth).
- `explain_blk16.py`: three maps for the **winning depth blk16**, for the plain and the weighted head:

| Map | What it shows | Exact? |
|---|---|---|
| **Evidence** | the logit difference "predicted scribe minus runner-up (or true scribe)" split into one contribution per patch. Red pushes towards the predicted scribe, blue towards the other one | yes: linear head + mean pooling, sums to the logit difference (error ~1e-6) |
| **Grad-CAM** | gradient of the same score with respect to the output of block 8 (through blocks 9-16 and the head), channel-weighted, positive part only | standard Grad-CAM at block 8 |
| **Attention** | how much attention block 16 (a full-attention block) pays to each patch, averaged over all queries and heads | property of the encoder, same for plain and weighted |

- Grad-CAM taken at block 16 itself would be the positive part of the evidence map (mean pooling and a linear
  head give every token the same gradient); this is checked numerically (`check.json`).
- Attention shows where the encoder looks, not what drove the decision.
- Pictures show the **top 15 % patches in yellow** over the line plus the plain map as a strip below.
- `ink_overlap.png/.json`: of the top 20 % patches of each map, the share that lies on ink, against the share of
  ink patches in the whole line (chance). `check.json` also holds the older `ink_correlation` (Pearson).
- `maps.npz` keeps the raw maps and line images; `redraw_blk16.py` redraws everything without GPU.
- For the evidence maps of `out` the colour is spread over ink and paper and does not sit on single strokes.

## 8. Limitations

- S10 has only 7 train, 2 validation and 3 test pages (32 test lines): its numbers are noisy.
- Hyper-parameters were not tuned (on purpose, see above).
- Mean pooling can wash out fine details of the pen strokes.
- Only one split (seed 42) and one training run per setting: no error bars.
- No comparison with the base Qwen2.5-VL encoder or with a Swin baseline yet, so we cannot say yet how much
  CHURRO's fine-tuning helps.

## Outcome: which depth won

_Generated by `nuremberg-7/scripts/build_report.py` from the results. The depth is chosen on validation macro-F1; the test columns are only reported._

### Run `plain`

| depth | best epoch | val F1 | val bAcc | test F1 | test bAcc | same-page bAcc |
|---|---|---|---|---|---|---|
| blk8 | 41 | 0.865 | 0.832 | 0.856 | 0.835 | 0.834 |
| **blk16** | 32 | 0.907 | 0.880 | 0.911 | 0.898 | 0.899 |
| blk24 | 14 | 0.895 | 0.872 | 0.904 | 0.881 | 0.882 |
| blk32 | 29 | 0.865 | 0.833 | 0.860 | 0.833 | 0.828 |
| out | 21 | 0.854 | 0.827 | 0.853 | 0.822 | 0.816 |

**Winner (chosen on validation F1): `blk16`**: test balanced accuracy 0.898, test macro-F1 0.911.
The band shortcut baseline reaches 0.275 balanced accuracy on test.

### Run `weighted`

| depth | best epoch | val F1 | val bAcc | test F1 | test bAcc | same-page bAcc |
|---|---|---|---|---|---|---|
| blk8 | 38 | 0.822 | 0.861 | 0.816 | 0.892 | 0.890 |
| **blk16** | 32 | 0.883 | 0.887 | 0.882 | 0.905 | 0.904 |
| blk24 | 46 | 0.879 | 0.884 | 0.892 | 0.917 | 0.918 |
| blk32 | 48 | 0.815 | 0.851 | 0.815 | 0.883 | 0.877 |
| out | 44 | 0.780 | 0.839 | 0.799 | 0.876 | 0.862 |

**Winner (chosen on validation F1): `blk16`**: test balanced accuracy 0.905, test macro-F1 0.882.
The band shortcut baseline reaches 0.275 balanced accuracy on test.
On test balanced accuracy alone `blk24` would be slightly ahead, but the choice is made on validation.
