# Word-level blk16 maps

Made by `nuremberg-7/experiments/01_churro_probe/explain_words.py`. Single-word crops (boxes from `words_find.py`, rule in
`nuremberg-7/docs/words_v1.json`) go through the frozen CHURRO encoder like a line; the blk16 head (trained on whole lines)
predicts the scribe. `word_<word>.png`: per scribe 3 crops, each with bars = probability of every scribe.
`maps_<word>.png`: per scribe one crop with evidence, Grad-CAM, attention (yellow = top 15 % patches).
`word_accuracy.png/json`, `word_confusion.png`, `word_per_scribe.png`: share of crops assigned to the right scribe. `ink_by_word.json`: share of the top 20 %
patches lying on ink. `items_meta.json`, `maps.npz`: every crop and its maps.
The boxes are estimated, not labelled: a wrong box (neighbour word, cut word) counts as a wrong example.
