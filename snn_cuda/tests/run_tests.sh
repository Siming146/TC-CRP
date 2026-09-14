#!/bin/bash
# 运行 snn_cuda 的等价性测试（WSL/Linux 侧）。
# 用法：bash tests/run_tests.sh [额外的 python 参数]
set -e
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

# 本机 torch 2.4.1+cu118，使用 11.x 的 nvcc 以保持 CUDA 主版本一致。
# 原先硬编码 /usr/local/cuda-11.7，但该路径在部分机器上不存在（会导致 nvcc 找不到）；
# 改为按优先级自动探测，并允许外部用 CUDA_HOME 覆盖。
if [ -z "${CUDA_HOME:-}" ]; then
  for _c in /usr/local/cuda-11.8 /usr/local/cuda-11.7 /usr/local/cuda-11.6 /usr/local/cuda; do
    [ -x "$_c/bin/nvcc" ] && { export CUDA_HOME="$_c"; break; }
  done
fi
export PATH="${CUDA_HOME:-/usr/local/cuda}/bin:$HOME/.local/bin:$PATH"
echo "[run_tests] CUDA_HOME=${CUDA_HOME:-<未设置>}" >&2
# pip 安装的 ninja 可执行文件落在 ~/.local/bin，torch 的 JIT 构建需要它在 PATH 中
[ -x "$HOME/.local/bin/ninja" ] || python -m ninja --version >/dev/null 2>&1 || true
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$HOME/.cache/torch_extensions_snn}"
export PYTHONPATH="$PROJECT_DIR:$PROJECT_DIR/..:$PYTHONPATH"

python "$@"
