#!/usr/bin/env bash
# 远程对比队列：S2-STDP 族走 CPU（官方 CSNN）；GPU 任务等到空闲卡再跑。
# 不占用 iterate_agg，不进入 hebbevent 目录。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SNN="$ROOT/snn_cuda"
export PYTHONPATH="$SNN:${PYTHONPATH:-}"
export DATA_ROOT="${DATA_ROOT:-$ROOT/data}"
# 官方 CSNN 运行时要能找到用户目录里的 liblapacke
if [[ -d "${HOME}/.local/opt/lapacke/lib" ]]; then
  export LD_LIBRARY_PATH="${HOME}/.local/opt/lapacke/lib:${LD_LIBRARY_PATH:-}"
  export CPATH="${HOME}/.local/opt/lapacke/include:${CPATH:-}"
fi
LOG="$SNN/runs/compare/_queue.log"
mkdir -p "$SNN/runs/compare"
exec >>"$LOG" 2>&1
echo "===== queue start $(date -Is) ====="

py() { python -m snn_cuda.experiments.run_compare_baselines "$@"; }

have_acc() {
  local f="$1"
  [[ -f "$f" ]] || return 1
  python -c "import json,sys; d=json.load(open(sys.argv[1],encoding='utf-8')); sys.exit(0 if d.get('acc') is not None else 1)" "$f"
}

wait_free_gpu() {
  local need_mib="${1:-8000}"
  local slept=0
  local slice=1800
  while true; do
    # 选一块已用显存低于阈值、且没有 iterate_agg 的卡
    local pick
    pick="$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits \
      | awk -F',' -v need="$need_mib" '{
          idx=$1; used=$2; util=$3;
          gsub(/ /,"",idx); gsub(/ /,"",used); gsub(/ /,"",util);
          if (used+0 < need && util+0 < 20) { print idx; exit }
        }')"
    if [[ -n "${pick:-}" ]]; then
      if pgrep -af iterate_agg | grep -q .; then
        echo "$(date -Is) iterate_agg still running, skip this slice"
      else
        echo "$(date -Is) using GPU $pick"
        export CUDA_VISIBLE_DEVICES="$pick"
        return 0
      fi
    fi
    echo "$(date -Is) GPU busy, sleep ${slice}s (already ${slept}s)"
    sleep "$slice"
    slept=$((slept + slice))
  done
}

fetch_lapacke_headers() {
  local inc="$1"
  mkdir -p "$inc"
  if [[ -f "$inc/lapacke.h" && -f "$inc/lapacke_mangling.h" ]]; then
    return 0
  fi
  # 无 sudo：只解 deb，把头文件拷到用户目录
  local tmp="${LAPACKE_PREFIX:-$HOME/.local/opt/lapacke}-deb"
  mkdir -p "$tmp"
  (cd "$tmp" && apt-get download liblapacke-dev >/dev/null)
  local deb
  deb="$(ls "$tmp"/liblapacke-dev*.deb | head -1)"
  dpkg-deb -x "$deb" "$tmp/extract"
  find "$tmp/extract/usr/include" -name "*.h" -exec cp -n {} "$inc/" \;
  # 官方 CSNN 按旧 Fortran 接口调用 sgesvd_；新头文件多了隐藏字符串长度参数。
  cat >"$inc/lapacke.h" <<'EOF'
#ifndef _LAPACKE_H_CSNN_COMPAT
#define _LAPACKE_H_CSNN_COMPAT
#ifdef __cplusplus
extern "C" {
#endif
void sgesvd_(const char *, const char *, int *, int *, float *, int *, float *,
             float *, int *, float *, int *, float *, int *, int *);
#ifdef __cplusplus
}
#endif
#endif
EOF
}

compile_csnn() {
  local build="$ROOT/third_party/snn-pcn/csnn/build"
  if [[ -x "$build/csnn_sim" || -x "$build/csnn_train" || -x "$build/train" ]]; then
    echo "CSNN already compiled"
    ls "$build"/* | head
    return 0
  fi
  local prefix="${LAPACKE_PREFIX:-$HOME/.local/opt/lapacke}"
  local inc="$prefix/include"
  local lib="$prefix/lib"
  fetch_lapacke_headers "$inc"
  mkdir -p "$build"
  export CPATH="$inc:${CPATH:-}"
  export LIBRARY_PATH="$lib:${LIBRARY_PATH:-}"
  export LD_LIBRARY_PATH="$lib:${LD_LIBRARY_PATH:-}"
  (cd "$build" && cmake ../ -DCMAKE_BUILD_TYPE=Release -DUSE_GUI=OFF \
      -DCMAKE_CXX_FLAGS="-I$inc" \
      -DCMAKE_SHARED_LINKER_FLAGS="-L$lib -llapacke" \
      -DCMAKE_EXE_LINKER_FLAGS="-L$lib -llapacke" \
      && make -j4)
}

MODE="${1:-all}"

if [[ "$MODE" == "cpu" || "$MODE" == "all" ]]; then
  echo "=== compile CSNN ==="
  compile_csnn || echo "CSNN compile failed; GPU methods still run"

  echo "=== CPU: official readout on latency pixels ==="
  for ds in mnist fmnist cifar10; do
    for rule in s2stdp s2stdp_pcn sstdp rstdp; do
      out="$SNN/runs/compare/${rule}_pixels/${ds}/seed_0.json"
      if have_acc "$out"; then echo "skip pixels $rule $ds"; continue; fi
      python -m snn_cuda.baselines.pcn_readout_pixels --dataset "$ds" --rule "$rule" --seed 0 --csnn csnn-128 \
        --data_root "$DATA_ROOT" --out "$out" \
        || echo "FAIL pixels $rule $ds"
    done
  done

  echo "=== CPU: synaptic balancing (MLP, no GPU) ==="
  for ds in mnist fmnist cifar10; do
    out="$SNN/runs/compare/synaptic_balancing/${ds}/seed_2026.json"
    if have_acc "$out"; then echo "skip bal $ds"; continue; fi
    py --method synaptic_balancing --dataset "$ds" --seed 2026 --epochs 20 --device cpu || echo "FAIL bal $ds"
  done

  echo "=== CPU: official S2-STDP family, CSNN-16 then CSNN-128 ==="
  for ds in mnist fmnist cifar10; do
    for rule in s2stdp s2stdp_pcn sstdp rstdp; do
      out="$SNN/runs/compare/${rule}/${ds}/seed_0_csnn-16.json"
      if have_acc "$out"; then echo "skip $rule $ds csnn-16"; continue; fi
      py --method "$rule" --dataset "$ds" --csnn csnn-16 --seed 0 || echo "FAIL $rule $ds csnn-16"
    done
  done
  for ds in mnist fmnist cifar10; do
    for rule in s2stdp s2stdp_pcn sstdp rstdp; do
      out="$SNN/runs/compare/${rule}/${ds}/seed_0.json"
      if have_acc "$out"; then echo "skip $rule $ds csnn-128"; continue; fi
      py --method "$rule" --dataset "$ds" --csnn csnn-128 --seed 0 || echo "FAIL $rule $ds csnn-128"
    done
  done
fi

if [[ "$MODE" == "gpu" || "$MODE" == "all" ]]; then
  echo "=== wait GPU for TET / STiDi / TC-CRP ==="
  wait_free_gpu 8000

  for ds in fmnist cifar10; do
    out="$SNN/runs/compare/tccrp/${ds}/seed_2026.json"
    if have_acc "$out"; then echo "skip tccrp $ds"; continue; fi
    py --method tccrp --dataset "$ds" --seed 2026 --epochs 40 || echo "FAIL tccrp $ds"
  done
  for ds in cifar10 mnist fmnist; do
    out="$SNN/runs/compare/tet/${ds}/seed_1000.json"
    if have_acc "$out"; then echo "skip tet $ds"; continue; fi
    py --method tet --dataset "$ds" --seed 1000 --epochs 150 || echo "FAIL tet $ds"
  done
  for ds in mnist fmnist cifar10; do
    out="$SNN/runs/compare/stidi_bp/${ds}/seed_2026.json"
    if have_acc "$out"; then echo "skip stidi $ds"; continue; fi
    py --method stidi_bp --dataset "$ds" --seed 2026 --epochs 100 || echo "FAIL stidi $ds"
  done
fi

echo "===== queue done mode=$MODE $(date -Is) ====="
