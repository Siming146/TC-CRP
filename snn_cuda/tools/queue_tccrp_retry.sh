#!/usr/bin/env bash
# TC-CRP Fashion-MNIST / CIFAR-10 补跑：等本账号能用的空闲卡，不抢其他用户。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SNN="$ROOT/snn_cuda"
export PYTHONPATH="$SNN:${PYTHONPATH:-}"
export DATA_ROOT="${DATA_ROOT:-$ROOT/data}"
LOG="$SNN/runs/compare/_tccrp_retry.log"
mkdir -p "$SNN/runs/compare"
exec >>"$LOG" 2>&1
echo "===== tccrp retry start $(date -Is) ====="

have_acc() {
  local f="$1"
  [[ -f "$f" ]] || return 1
  python -c "import json,sys; d=json.load(open(sys.argv[1],encoding='utf-8')); sys.exit(0 if d.get('acc') is not None else 1)" "$f"
}

gpu_has_other_user() {
  local idx="$1"
  local uuid pid user me
  me="$(id -un)"
  uuid="$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader \
    | awk -F',' -v i="$idx" '{gsub(/ /,"",$1); gsub(/ /,"",$2); if($1==i) print $2}')"
  while IFS=',' read -r guuid pid; do
    guuid="${guuid// /}"; pid="${pid// /}"
    [[ "$guuid" == "$uuid" ]] || continue
    user="$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ')"
    if [[ -n "$user" && "$user" != "$me" ]]; then
      return 0
    fi
  done < <(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader)
  return 1
}

# 只选：显存占用低、利用率低、且该卡上没有其他用户的进程
wait_own_gpu() {
  local slice=1800
  local slept=0
  while true; do
    local pick="" idx used util
    while IFS=',' read -r idx used util; do
      idx="${idx// /}"; used="${used// /}"; util="${util// /}"
      if (( used+0 >= 8000 || util+0 >= 20 )); then
        continue
      fi
      if gpu_has_other_user "$idx"; then
        continue
      fi
      pick="$idx"
      break
    done < <(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits)
    if [[ -n "$pick" ]] && ! pgrep -af iterate_agg | grep -q .; then
      echo "$(date -Is) using GPU $pick"
      export CUDA_VISIBLE_DEVICES="$pick"
      return 0
    fi
    echo "$(date -Is) no free own GPU, sleep ${slice}s (already ${slept}s)"
    sleep "$slice"
    slept=$((slept + slice))
  done
}

wait_own_gpu
for ds in fmnist cifar10; do
  out="$SNN/runs/compare/tccrp/${ds}/seed_2026.json"
  if have_acc "$out"; then echo "skip tccrp $ds"; continue; fi
  python -m snn_cuda.experiments.run_compare_baselines --method tccrp --dataset "$ds" --seed 2026 --epochs 40 \
    || echo "FAIL tccrp $ds"
done
echo "===== tccrp retry done $(date -Is) ====="
