#!/bin/bash
# 先把本轮改动自检一遍，再跑 SCB 接替守恒转移的端到端对比。
#   1. 语法检查（tccrp.py 刚被修复过，必须确认无误）
#   2. 15 项机制测试（确认守恒路径没有被这次改动破坏）
#   3. transfer_mode=scb 的端到端训练（对照是 conserved 的 0.5441）
set -u
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
export CUDA_HOME=/usr/local/cuda-11.7
export PATH="$CUDA_HOME/bin:$HOME/.local/bin:$PATH"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$HOME/.cache/torch_extensions_snn}"
export PYTHONPATH="$PROJECT_DIR:$PROJECT_DIR/..:${PYTHONPATH:-}"

echo "=== 1. 语法检查 ==="
python -c '
import ast, io
for f in ["snn_cuda/tccrp.py", "snn_cuda/experiments/run_tccrp.py",
          "snn_cuda/experiments/probe_scb.py"]:
    ast.parse(io.open(f, encoding="utf-8").read())
    print("OK", f)
'

echo "=== 2. 机制测试（守恒路径回归）==="
python tests/test_tccrp.py 2>&1 | tail -n 3

echo "=== 3. SCB 接替守恒转移（8192 x 10，其余超参与守恒基线一致）==="
python -m snn_cuda.experiments.run_tccrp --tag scb_tccrp --transfer_mode scb \
  --mu_max 16 --scb_n_max 16 --scb_gamma_plus 4 --scb_gamma_minus 4 \
  --scb_tau_plus 1.5 --scb_tau_minus 1.5 --scb_k 1 \
  --max_train 8192 --epochs 10 --v_th 16 --v_th_hidden 8 --tau_ticks 200 \
  --tmbr_ticks 20 --theta_spread 4 --freeze_hidden --n_levels 256 2>&1 | tail -n 26
