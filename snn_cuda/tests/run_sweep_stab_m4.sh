#!/bin/bash
# 在守恒版的最佳参数（mu_max=4，守恒基线 0.5441）下做公平对比。
# mu_max=4 时每行 |w| 之和约等于 2*392*2.5 ≈ 1960，所以归一化目标/预算取 1960。
set -u
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
export CUDA_HOME=/usr/local/cuda-11.7
export PATH="$CUDA_HOME/bin:$HOME/.local/bin:$PATH"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$HOME/.cache/torch_extensions_snn}"
export PYTHONPATH="$PROJECT_DIR:$PROJECT_DIR/..:${PYTHONPATH:-}"

COMMON=(--max_train 8192 --epochs 10 --v_th 16 --v_th_hidden 8 --tau_ticks 200
        --tmbr_ticks 20 --theta_spread 4 --freeze_hidden --n_levels 256
        --mu_max 4 --scb_n_max 16 --stab_target 1960 --stab_lambda 3e-4)

run() {
  local tag="$1"; shift
  echo "############ $tag ############"
  python -m snn_cuda.experiments.run_tccrp --tag "m4_$tag" "$@" "${COMMON[@]}" 2>&1 \
    | grep -E "严格 TTFS 测试精度" | sed 's/^/  /'
}

run conserved    --transfer_mode conserved
run mult         --transfer_mode multiplicative
run divnorm      --transfer_mode divnorm
run budget       --transfer_mode budget --stab_budget 1960
run mult_budget  --transfer_mode multiplicative,budget --stab_budget 1960
