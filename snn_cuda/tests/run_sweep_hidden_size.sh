#!/bin/bash
# 隐藏层规模扫描：在当前「零和权重 + 首事件竞争 + 冻结隐藏层」架构下，判别力上限在哪里。
# 动机：读出侧的两条路（双极性编码、亚阈值补充）都被零和权重对密集输入的免疫挡住了，
# 那就先看单纯增加稀疏特征维度能走多远。
set -u
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
export CUDA_HOME=/usr/local/cuda-11.7
export PATH="$CUDA_HOME/bin:$HOME/.local/bin:$PATH"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$HOME/.cache/torch_extensions_snn}"
export PYTHONPATH="$PROJECT_DIR:$PROJECT_DIR/..:${PYTHONPATH:-}"

COMMON=(--max_train 8192 --epochs 10 --v_th 16 --v_th_hidden 8 --tau_ticks 200
        --tmbr_ticks 20 --theta_spread 4 --freeze_hidden --n_levels 256
        --mu_max 4 --scb_n_max 16)

for H in 256 512 1024; do
  echo "############ n_hidden=$H ############"
  python -m snn_cuda.experiments.run_tccrp --tag "hid$H" --n_hidden "$H" "${COMMON[@]}" 2>&1 \
    | grep -E "严格 TTFS 测试精度" | sed 's/^/  /'
done
