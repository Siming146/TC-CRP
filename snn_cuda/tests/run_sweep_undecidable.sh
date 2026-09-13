#!/bin/bash
# 方向修正：不再提高判别力，而是压不可判率。
#
# 8192x10 基线：严格精度 0.5441，静默 0.207，并列 0.216。
# 可判内准确率 = 0.5441 / (1 - 0.207 - 0.216) = 0.943 —— 判别力本身已经够高，
# 失分几乎全在「没有类发放」与「多个类同时发放」上。
# 要够到 0.85，只需要把 静默+并列 从 0.423 压到 1 - 0.85/0.943 = 0.099。
#
# 两个直接旋钮：输出层阈值 v_th（低 -> 少静默）与逐神经元阈值抖动 theta_spread（大 -> 少并列）。
set -u
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
export CUDA_HOME=/usr/local/cuda-11.7
export PATH="$CUDA_HOME/bin:$HOME/.local/bin:$PATH"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$HOME/.cache/torch_extensions_snn}"
export PYTHONPATH="$PROJECT_DIR:$PROJECT_DIR/..:${PYTHONPATH:-}"

COMMON=(--max_train 8192 --epochs 10 --v_th_hidden 8 --tau_ticks 200 --tmbr_ticks 20
        --freeze_hidden --n_levels 256 --mu_max 4 --scb_n_max 16)

for V in 8 12; do
  for S in 8 16; do
    echo "############ v_th=$V  theta_spread=$S ############"
    python -m snn_cuda.experiments.run_tccrp --tag "vt${V}_ts${S}" \
      --v_th "$V" --theta_spread "$S" "${COMMON[@]}" 2>&1 \
      | grep -E "严格 TTFS 测试精度" | sed 's/^/  /'
  done
done
