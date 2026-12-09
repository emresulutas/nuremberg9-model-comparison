#!/usr/bin/env bash
# Step 1b: word-level blk16 maps for the plain and weighted heads, then rebuild the report and push.
# Needs nuremberg-7/scripts/run_words_find.sh to have run. Run inside tmux on BoXX after `git pull`:
#   bash nuremberg-7/scripts/run_explain_words.sh            # GPU 2 by default
#   GPU=1 bash nuremberg-7/scripts/run_explain_words.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
GPU="${GPU:-2}"
RES=nuremberg-7/experiments/01_churro_probe/results
mkdir -p logs
python -c "import seaborn" 2>/dev/null || pip install -q seaborn
CUDA_VISIBLE_DEVICES="$GPU" python nuremberg-7/experiments/01_churro_probe/explain_words.py \
    --results "$RES" 2>&1 | tee logs/explain_words.log
python nuremberg-7/scripts/build_report.py --run plain="$RES/plain" --run weighted="$RES/weighted"
git add "$RES" report
git commit -m "Add word-level blk16 evidence, Grad-CAM and attention maps"
git pull --rebase
git push
echo "DONE: word maps pushed"
