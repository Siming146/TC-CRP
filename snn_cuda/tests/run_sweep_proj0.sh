#!/bin/bash
# 候选六（零和投影）单独以及和其它候选的组合。
# 关键对照：非守恒但不投影（0.11–0.14，gap −394…−604） vs 非守恒且投影（本脚本）。
set -u
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
export CUDA_HOME=/usr/local/cuda-11.7
export PATH="$CUDA_HOME/bin:$HOME/.local/bin:$PATH"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$HOME/.cache/torch_extensions_snn}"
export PYTHONPATH="$PROJECT_DIR:$PROJECT_DIR/..:${PYTHONPATH:-}"

COMMON=(--max_train 8192 --epochs 10 --v_th 16 --v_th_hidden 8 --tau_ticks 200
        --tmbr_ticks 20 --theta_spread 4 --freeze_hidden --n_levels 256
        --mu_max 16 --scb_n_max 16 --stab_target 1568 --stab_lambda 3e-4 --stab_capture 1)

for M in proj0 multiplicative,proj0 divnorm,proj0 tagging,proj0; do
  tag="stab_$(echo "$M" | tr ',' '_')"
  echo "############ $M ############"
  python -m snn_cuda.experiments.run_tccrp --tag "$tag" --transfer_mode "$M" "${COMMON[@]}" 2>&1 \
    | grep -E "严格 TTFS 测试精度" | sed 's/^/  /'
done
