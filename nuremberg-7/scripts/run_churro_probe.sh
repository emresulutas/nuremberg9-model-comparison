#!/usr/bin/env bash
# Whole CHURRO probe in one go (run inside tmux on BoXX, from anywhere):
#   bash nuremberg-7/scripts/run_churro_probe.sh            # GPU 2 by default
#   GPU=1 bash nuremberg-7/scripts/run_churro_probe.sh
#
# 1 extract features (about 90 min; skipped when features/churro_v1/test.npz exists)
# 1b repair fp16-overflow lines in fp32  2 train plain head  3 train class-weighted head
# 4 evidence maps (failure here does not stop the rest)  5 build report  6 commit + push results
set -euo pipefail
cd "$(dirname "$0")/../.."
GPU="${GPU:-2}"
SPLIT=nuremberg-7/docs/split_v1.json
FEATS=features/churro_v1
RES=nuremberg-7/experiments/01_churro_probe/results
mkdir -p logs

if [ -f "$FEATS/test.npz" ]; then
    echo "features already in $FEATS, skipping extraction"
else
    CUDA_VISIBLE_DEVICES="$GPU" python nuremberg-7/experiments/01_churro_probe/extract_features.py \
        --split-json "$SPLIT" --out "$FEATS" 2>&1 | tee logs/extract.log
fi
# recompute in fp32 any line whose fp16 features overflowed (no-op when everything is finite)
CUDA_VISIBLE_DEVICES="$GPU" python nuremberg-7/experiments/01_churro_probe/repair_features.py \
    --features "$FEATS" --split-json "$SPLIT" 2>&1 | tee logs/repair.log
python nuremberg-7/experiments/01_churro_probe/train_probe.py --features "$FEATS" --split-json "$SPLIT" \
    --out "$RES/plain" --device cpu 2>&1 | tee logs/probe.log
python nuremberg-7/experiments/01_churro_probe/train_probe.py --features "$FEATS" --split-json "$SPLIT" \
    --out "$RES/weighted" --class-weights --device cpu 2>&1 | tee logs/probe_weighted.log
CUDA_VISIBLE_DEVICES="$GPU" python nuremberg-7/experiments/01_churro_probe/explain.py \
    --results "$RES/plain" --split-json "$SPLIT" 2>&1 | tee logs/explain.log \
    || echo "explain.py failed (see logs/explain.log); continuing without evidence maps"
python nuremberg-7/scripts/build_report.py --run plain="$RES/plain" --run weighted="$RES/weighted"

git add "$RES" report
git commit -m "Add CHURRO probe results (plain and class-weighted) and report"
git pull --rebase
git push
echo "DONE: results and report pushed"
