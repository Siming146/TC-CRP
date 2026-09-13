#!/usr/bin/env bash
# 用户允许使用 GPU 1 时的补跑队列：TC-CRP 缺的两个数据集，以及尚未开始的 TET-FMNIST / STiDi。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SNN="$ROOT/snn_cuda"
export PYTHONPATH="$SNN:${PYTHONPATH:-}"
export DATA_ROOT="${DATA_ROOT:-$ROOT/data}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-11.8}"
export PATH="${CUDA_HOME}/bin:${PATH}"
LOG="$SNN/runs/compare/_gpu1.log"
mkdir -p "$SNN/runs/compare"
exec >>"$LOG" 2>&1
echo "===== gpu1 queue start $(date -Is) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES ====="

have_acc() {
  local f="$1"
  [[ -f "$f" ]] || return 1
  python -c "import json,sys; d=json.load(open(sys.argv[1],encoding='utf-8')); sys.exit(0 if d.get('acc') is not None else 1)" "$f"
}

py() { python -m snn_cuda.experiments.run_compare_baselines "$@"; }

for ds in fmnist cifar10; do
  out="$SNN/runs/compare/tccrp/${ds}/seed_2026.json"
  if have_acc "$out"; then echo "skip tccrp $ds"; continue; fi
  echo "$(date -Is) start tccrp $ds"
  py --method tccrp --dataset "$ds" --seed 2026 --epochs 40 || echo "FAIL tccrp $ds"
done

for ds in fmnist; do
  out="$SNN/runs/compare/tet/${ds}/seed_1000.json"
  if have_acc "$out"; then echo "skip tet $ds"; continue; fi
  echo "$(date -Is) start tet $ds"
  py --method tet --dataset "$ds" --seed 1000 --epochs 150 || echo "FAIL tet $ds"
done

for ds in mnist fmnist cifar10; do
  out="$SNN/runs/compare/stidi_bp/${ds}/seed_2026.json"
  if have_acc "$out"; then echo "skip stidi $ds"; continue; fi
  echo "$(date -Is) start stidi $ds"
  py --method stidi_bp --dataset "$ds" --seed 2026 --epochs 100 || echo "FAIL stidi $ds"
done

echo "===== gpu1 queue done $(date -Is) ====="
