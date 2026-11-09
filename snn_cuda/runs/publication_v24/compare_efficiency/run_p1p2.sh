#!/usr/bin/env bash
# P1 then P2. Single GPU. Do not overwrite novelty_v2 / publication_v22 / runs/compare.
set -euo pipefail
cd /home/fail/tc_crp/snn_cuda
export PYTHONPATH=/home/fail/tc_crp/third_party/spikingjelly:${PYTHONPATH:-}
export PYTHONUNBUFFERED=1
LOGDIR=/home/fail/tc_crp/snn_cuda/runs/publication_v24/compare_efficiency
mkdir -p "$LOGDIR"

echo "[$(date -Is)] P1 start" | tee -a "$LOGDIR/p1p2.log"
python -m snn_cuda.experiments.run_accuracy_efficiency \
  --mode P1 --i_accept_gpu_budget --skip_existing \
  --methods A,H2,CUM,float_linear_free,perceptron_multiclass \
  --datasets mnist,fmnist --seeds 2026,1,2 --epochs 20 \
  --max_train 60000 --max_test 10000 \
  2>&1 | tee -a "$LOGDIR/p1.log"
echo "[$(date -Is)] P1 done" | tee -a "$LOGDIR/p1p2.log"

echo "[$(date -Is)] P2 start" | tee -a "$LOGDIR/p1p2.log"
python -m snn_cuda.experiments.run_accuracy_efficiency \
  --mode P2 --i_accept_gpu_budget \
  --methods A,H2,CUM,float_linear_free,perceptron_multiclass,tet,ettfs \
  --datasets mnist,fmnist --seeds 2026 --epochs 10000 --budget_minutes 60 \
  --max_train 60000 --max_test 10000 \
  2>&1 | tee -a "$LOGDIR/p2.log"
echo "[$(date -Is)] P2 done" | tee -a "$LOGDIR/p1p2.log"

python -m snn_cuda.experiments.plot_pareto --ce_root "$LOGDIR" \
  --title "Accuracy vs end-to-end wall-clock (same device; mixed metrics marked not_matched)" \
  2>&1 | tee -a "$LOGDIR/p1p2.log"
echo "[$(date -Is)] plot done" | tee -a "$LOGDIR/p1p2.log"
