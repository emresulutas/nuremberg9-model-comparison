# Word candidates (step 1a)

Made by `nuremberg-7/experiments/01_churro_probe/words_find.py` from the transcriptions of the test split(s).
The XML has no word boxes: a line with n words is cut at n-1 valleys of its ink columns, guided by the letter
counts of the transcription; every line gets a quality (low = clean valleys) and only lines up to a threshold
are used (`segmentation.json` shows how many lines pass at each threshold).

- `candidates.csv`: every word that occurs for every scribe, with its count per scribe (sorted by the minimum).
- `sheet_<word>.png`: random crops of one candidate word, one row per scribe: look at them to judge whether
  the boxes really contain the word.
- `check_lines.png`: lines from best to worst quality with boxes (red) and matched words (blue).
- `word_index.csv`: all accepted words with their column range in the line crop (input of the next step).
Candidates need at least 6 occurrences for every scribe.
