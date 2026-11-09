#!/usr/bin/env bash
# After the in-flight TET MNIST seed 2026 JSON appears, stop the original
# P1 process (which would start five more TET runs) and continue without them.
set -euo pipefail
LOGDIR=/home/fail/tc_crp/snn_cuda/runs/publication_v24/compare_efficiency
TETJSON="$LOGDIR/P1/tet/mnist/seed_2026.json"
cd /home/fail/tc_crp/snn_cuda
export PYTHONPATH=/home/fail/tc_crp/third_party/spikingjelly:${PYTHONPATH:-}
export PYTHONUNBUFFERED=1

echo "[$(date -Is)] watchdog: wait for $TETJSON" | tee -a "$LOGDIR/p1p2.log"
while [[ ! -f "$TETJSON" ]]; do
  if ! pgrep -f 'run_accuracy_efficiency --mode P1' >/dev/null; then
    echo "[$(date -Is)] watchdog: P1 process exited before TET JSON" | tee -a "$LOGDIR/p1p2.log"
    exit 1
  fi
  sleep 30
done
echo "[$(date -Is)] watchdog: TET MNIST seed 2026 done; stopping extra TET P1" | tee -a "$LOGDIR/p1p2.log"
pkill -f 'run_accuracy_efficiency --mode P1' || true
pkill -f 'run_p1p2.sh' || true
sleep 3

echo "[$(date -Is)] P1 remainder (no extra TET) start" | tee -a "$LOGDIR/p1p2.log"
python -m snn_cuda.experiments.run_accuracy_efficiency \
  --mode P1 --i_accept_gpu_budget --skip_existing \
  --methods A,H2,CUM,float_linear_free,perceptron_multiclass \
  --datasets mnist,fmnist --seeds 2026,1,2 --epochs 20 \
  --max_train 60000 --max_test 10000 \
  2>&1 | tee -a "$LOGDIR/p1.log"
echo "[$(date -Is)] P1 done" | tee -a "$LOGDIR/p1p2.log"

echo "[$(date -Is)] P2 start" | tee -a "$LOGDIR/p1p2.log"
python -m snn_cuda.experiments.run_accuracy_efficiency \
  --mode P2 --i_accept_gpu_budget --skip_existing \
  --methods A,H2,CUM,float_linear_free,perceptron_multiclass,tet,ettfs \
  --datasets mnist,fmnist --seeds 2026 --epochs 10000 --budget_minutes 60 \
  --max_train 60000 --max_test 10000 \
  2>&1 | tee -a "$LOGDIR/p2.log"
echo "[$(date -Is)] P2 done" | tee -a "$LOGDIR/p1p2.log"

python -m snn_cuda.experiments.plot_pareto --ce_root "$LOGDIR" \
  --title "Accuracy vs end-to-end wall-clock (same device; mixed metrics marked not_matched)" \
  2>&1 | tee -a "$LOGDIR/p1p2.log"
echo "[$(date -Is)] plot done" | tee -a "$LOGDIR/p1p2.log"
