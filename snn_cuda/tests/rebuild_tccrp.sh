#!/bin/bash
# 从零重建 CUDA 扩展并跑 TC-CRP 机制测试（首次编译约 1–3 分钟）。
# 用法：wsl.exe bash /mnt/e/Works/hebbevent/snn_cuda/tests/rebuild_tccrp.sh
set -e
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

export CUDA_HOME=/usr/local/cuda-11.7
export PATH="$CUDA_HOME/bin:$HOME/.local/bin:$PATH"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$HOME/.cache/torch_extensions_snn}"
export PYTHONPATH="$PROJECT_DIR:$PROJECT_DIR/..:$PYTHONPATH"

# 强制重建：改了 .cu 或改了源文件清单之后必须用它，否则 torch 会复用旧缓存。
export SNN_CUDA_FORCE_BUILD=1

python - <<'PY'
from snn_cuda.ext import build
build(verbose=True)
print("扩展编译完成")
PY

python tests/test_tccrp.py
