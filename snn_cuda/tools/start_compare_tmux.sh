#!/usr/bin/env bash
# 在远程启动对比队列的 tmux 会话。不进入 hebbevent，不抢 iterate_agg。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SNN="$ROOT/snn_cuda"
# conda 前缀由环境提供；默认用当前用户的 anaconda3
source "${CONDA_SH:-$HOME/anaconda3/etc/profile.d/conda.sh}"
conda activate "${COMPARE_CONDA_ENV:-sta-htsl}"
export PYTHONPATH="$SNN:${PYTHONPATH:-}"
export DATA_ROOT="${DATA_ROOT:-$ROOT/data}"
if [[ -d "${HOME}/.local/opt/lapacke/lib" ]]; then
  export LD_LIBRARY_PATH="${HOME}/.local/opt/lapacke/lib:${LD_LIBRARY_PATH:-}"
fi
tmux has-session -t tccrp-cpu 2>/dev/null && tmux kill-session -t tccrp-cpu || true
tmux has-session -t tccrp-gpu 2>/dev/null && tmux kill-session -t tccrp-gpu || true
tmux new-session -d -s tccrp-cpu "cd '$ROOT' && bash '$SNN/tools/queue_compare.sh' cpu"
tmux new-session -d -s tccrp-gpu "cd '$ROOT' && bash '$SNN/tools/queue_compare.sh' gpu"
sleep 2
tmux ls
pgrep -af queue_compare || true
echo "started tccrp-cpu / tccrp-gpu"
