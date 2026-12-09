#!/usr/bin/env bash
# Step 1a of the word-level explainability: candidate words that every scribe writes (CPU only, no GPU).
# Run on BoXX after `git pull`:   bash nuremberg-7/scripts/run_words_find.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=nuremberg-7/experiments/01_churro_probe/results/words
REP=nuremberg-7/report/nuremberg_scribes/4_explainability/words
mkdir -p logs "$REP"
python nuremberg-7/experiments/01_churro_probe/words_find.py --out "$OUT" 2>&1 | tee logs/words_find.log
cp -r "$OUT"/. "$REP"/
git add "$OUT" "$REP"
git commit -m "Add word candidates and word boxes from line transcriptions"
git pull --rebase
git push
echo "DONE: word candidates pushed"
