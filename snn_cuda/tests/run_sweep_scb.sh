#!/bin/bash
# SCB 的两条曲线各自独立（不互为镜像）之后的参数作用验证。
#   众数预测 n* = (tau_minus*gamma_plus + tau_plus*gamma_minus - tau_plus) / (tau_plus + tau_minus)
#   gamma 相同、tau 不同时 n* 不变而分布宽度改变；gamma 移动时 n* 跟着移动。
set -u
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
export CUDA_HOME=/usr/local/cuda-11.7
export PATH="$CUDA_HOME/bin:$HOME/.local/bin:$PATH"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$HOME/.cache/torch_extensions_snn}"
export PYTHONPATH="$PROJECT_DIR:$PROJECT_DIR/..:${PYTHONPATH:-}"

COMMON=(--epochs 10 --max_train 8192 --eval_batches 40 --sparse 64 --k_win 16)

run() {
  echo "############ 建立 γ+=$1  清除 γ-=$2  τ+=$3  τ-=$4 ############"
  python -m snn_cuda.experiments.probe_scb \
    --tag "scb_g$1_$2_t$3_$4" \
    --gamma_plus "$1" --gamma_minus "$2" --tau_plus "$3" --tau_minus "$4" \
    "${COMMON[@]}" 2>&1 | tail -n 7
}

run 4 4 1 1      # 基准
run 4 4 4 4      # 同众数，分布应被拉长
run 8 8 1 1      # 众数右移
