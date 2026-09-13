#!/bin/bash
# 强制重建扩展，然后跑一个实验（不跑单元测试，避免测试失败阻塞实验）。
# 用法：bash snn_cuda/tools/run_after_rebuild.sh <run_tccrp.py 的参数...>
set -e
PROJECT_DIR="/mnt/e/Works/hebbevent/snn_cuda"
export CUDA_HOME=/usr/local/cuda-11.7
export PATH="$CUDA_HOME/bin:$HOME/.local/bin:$PATH"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$HOME/.cache/torch_extensions_snn}"
export PYTHONPATH="$PROJECT_DIR:$PROJECT_DIR/..:$PYTHONPATH"
export SNN_CUDA_FORCE_BUILD=1

cd "$PROJECT_DIR"
python -c "from snn_cuda.ext import build; build(verbose=False); print('扩展重建完成')"
bash "$PROJECT_DIR/tests/run_tests.sh" snn_cuda/experiments/run_tccrp.py "$@"
