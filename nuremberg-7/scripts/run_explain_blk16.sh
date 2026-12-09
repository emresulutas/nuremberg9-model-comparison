#!/usr/bin/env bash
# blk16 maps (evidence, Grad-CAM, attention) for the plain and weighted heads, then rebuild the report
# and push. Run inside tmux on BoXX after `git pull` (needs the results of run_churro_probe.sh):
#   bash nuremberg-7/scripts/run_explain_blk16.sh            # GPU 2 by default
#   GPU=1 bash nuremberg-7/scripts/run_explain_blk16.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
GPU="${GPU:-2}"
RES=nuremberg-7/experiments/01_churro_probe/results
mkdir -p logs
CUDA_VISIBLE_DEVICES="$GPU" python nuremberg-7/experiments/01_churro_probe/explain_blk16.py \
    --results "$RES" --split-json nuremberg-7/docs/split_v1.json 2>&1 | tee logs/explain_blk16.log
python nuremberg-7/scripts/build_report.py --run plain="$RES/plain" --run weighted="$RES/weighted"
git add "$RES" report
git commit -m "Add blk16 evidence, Grad-CAM and attention maps"
git pull --rebase
git push
echo "DONE: blk16 maps pushed"
