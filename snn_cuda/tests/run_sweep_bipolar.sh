#!/bin/bash
# 双极性到时编码 + top-k 稀疏化：扫每样本保留多少条线参与竞争。
# k=0 表示全部 2N 条线都编码（已知失败：密集输入被输出层的零和权重抵消，静默 0.988）。
set -u
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
export CUDA_HOME=/usr/local/cuda-11.7
export PATH="$CUDA_HOME/bin:$HOME/.local/bin:$PATH"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$HOME/.cache/torch_extensions_snn}"
export PYTHONPATH="$PROJECT_DIR:$PROJECT_DIR/..:${PYTHONPATH:-}"

COMMON=(--readout_mode bipolar_latency --max_train 8192 --epochs 10 --v_th 16
        --v_th_hidden 8 --tau_ticks 200 --tmbr_ticks 20 --theta_spread 4
        --freeze_hidden --n_levels 256 --mu_max 4 --scb_n_max 16)

for K in 64 128 192; do
  echo "############ bipolar_topk=$K ############"
  python -m snn_cuda.experiments.run_tccrp --tag "bipolar_k$K" --bipolar_topk "$K" "${COMMON[@]}" 2>&1 \
    | grep -E "严格 TTFS 测试精度" | sed 's/^/  /'
done
