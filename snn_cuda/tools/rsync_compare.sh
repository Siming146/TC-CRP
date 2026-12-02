#!/usr/bin/env bash
# 把对比实验代码同步到远程独立目录。不碰 hebbevent，不对 runs 使用 --delete。
set -euo pipefail
REMOTE_ROOT="${REMOTE_ROOT:-snn-dell:/home/snn_stu/siming_wu/tc_crp}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
rsync -az --exclude '.git/' --exclude '__pycache__/' --exclude '.pytest_cache/' \
  --exclude 'snn_cuda/runs/' --exclude 'data/' --exclude '*.pyc' \
  --exclude '.cursor/' --exclude 'iclr_paper/pdf_build/' \
  "$ROOT/" "$REMOTE_ROOT/"
echo "rsync done -> $REMOTE_ROOT"
