#!/bin/bash
# 抑制配线预算的端到端对比：--neg_per_row 控制每行负权重的条数。
#   0  = 旧的成对法（负权重占一半，幅度与正权重相同）
#   56 = 每行 56 条负权重（占 1/14），每条幅度是正权重的 13 倍
#   28 = 每行 28 条负权重（占 1/28），每条幅度是正权重的 27 倍
# 动机见 experiments/probe_inhibition.py 与 probe_neg_budget.py：
# 抑制配线降到 1/14 时隐藏层判别力不变（0.8049 对 0.8049），而静默率从 0.329 降到 0.173。
set -u
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
export CUDA_HOME=/usr/local/cuda-11.7
export PATH="$CUDA_HOME/bin:$HOME/.local/bin:$PATH"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$HOME/.cache/torch_extensions_snn}"
export PYTHONPATH="$PROJECT_DIR:$PROJECT_DIR/..:${PYTHONPATH:-}"

COMMON=(--max_train 8192 --epochs 10 --v_th 16 --v_th_hidden 8 --tau_ticks 200
        --tmbr_ticks 20 --mu_max 4 --theta_spread 4 --freeze_hidden --n_levels 256)
for NEG in 0 56 28; do
  echo "#################### neg_per_row=$NEG ####################"
  python -m snn_cuda.experiments.run_tccrp --tag "negrow${NEG}" --neg_per_row "$NEG" "${COMMON[@]}" 2>&1 | tail -n 6
done
