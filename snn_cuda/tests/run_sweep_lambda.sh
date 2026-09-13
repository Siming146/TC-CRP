#!/bin/bash
# 扫乘性泄漏率 lambda。稳态满足 增强频率 = lambda*|w|，所以 lambda 直接决定权重的典型尺度：
# lambda 太小 -> 权重一路涨到硬上界（退化成"只增强"）；太大 -> 权重被压小、静默增加。
# 其余超参固定为守恒版的最佳配置（mu_max=4, scb_n_max=16）。
set -u
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
export CUDA_HOME=/usr/local/cuda-11.7
export PATH="$CUDA_HOME/bin:$HOME/.local/bin:$PATH"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$HOME/.cache/torch_extensions_snn}"
export PYTHONPATH="$PROJECT_DIR:$PROJECT_DIR/..:${PYTHONPATH:-}"

COMMON=(--max_train 8192 --epochs 10 --v_th 16 --v_th_hidden 8 --tau_ticks 200
        --tmbr_ticks 20 --theta_spread 4 --freeze_hidden --n_levels 256
        --mu_max 4 --scb_n_max 16 --transfer_mode multiplicative)

for L in 1e-4 3e-4 1e-3 3e-3 1e-2 3e-2; do
  echo "############ lambda=$L ############"
  python -m snn_cuda.experiments.run_tccrp --tag "lam_$L" --stab_lambda "$L" "${COMMON[@]}" 2>&1 \
    | grep -E "严格 TTFS 测试精度" | sed 's/^/  /'
done
