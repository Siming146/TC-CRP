#!/bin/bash
# 死区扫描：固定其余超参，只改膜时间常数 tmbr_ticks（死区半宽 = tmbr/2）。
# 动机见 snn_cuda/experiments/diagnose_silence.py 的探针 B：
# tmbr 从 20 降到 1 时，每样本发放的隐藏神经元从 132.7 升到 178.2（+34%）。
# 本脚本回答的是「这部分活性是否转化为精度」。
set -u
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
export CUDA_HOME=/usr/local/cuda-11.7
export PATH="$CUDA_HOME/bin:$HOME/.local/bin:$PATH"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$HOME/.cache/torch_extensions_snn}"
export PYTHONPATH="$PROJECT_DIR:$PROJECT_DIR/..:${PYTHONPATH:-}"

COMMON=(--max_train 8192 --epochs 10 --v_th 16 --v_th_hidden 8 --tau_ticks 200
        --mu_max 4 --theta_spread 4 --freeze_hidden --n_levels 256)
for TMBR in 20 10 4 2; do
  echo "#################### tmbr_ticks=$TMBR ####################"
  python -m snn_cuda.experiments.run_tccrp --tag "tmbr${TMBR}" --tmbr_ticks "$TMBR" "${COMMON[@]}" 2>&1 | tail -n 18
done
