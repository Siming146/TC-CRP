#!/bin/bash
# 亚阈值补充脉冲的强度扫描。sub_threshold=0 表示关闭（等于原始机制）。
# 其余超参与守恒版最佳配置一致：mu_max=4、T=1024、8192 样本 × 10 轮。
set -u
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
export CUDA_HOME=/usr/local/cuda-11.7
export PATH="$CUDA_HOME/bin:$HOME/.local/bin:$PATH"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$HOME/.cache/torch_extensions_snn}"
export PYTHONPATH="$PROJECT_DIR:$PROJECT_DIR/..:${PYTHONPATH:-}"

COMMON=(--max_train 8192 --epochs 10 --v_th 16 --v_th_hidden 8 --tau_ticks 200
        --tmbr_ticks 20 --theta_spread 4 --freeze_hidden --n_levels 256
        --mu_max 4 --scb_n_max 16 --readout_mode first_spike)

for S in 0 0.25 0.5; do
  echo "############ sub_threshold=$S ############"
  python -m snn_cuda.experiments.run_tccrp --tag "sub_$S" --sub_threshold "$S" "${COMMON[@]}" 2>&1 \
    | grep -E "严格 TTFS 测试精度|隐藏静默=[0-9.]+ " | tail -n 2 | sed 's/^/  /'
done
