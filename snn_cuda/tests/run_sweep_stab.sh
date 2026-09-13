#!/bin/bash
# 五个稳定化候选 + 两个组合 + 两个对照，全部接在 TC-CRP 的转移位置上。
# 学习方向对所有配置一致（票数最高 k 条增强、最低 k 条清除，不配对），差别只在稳定化机制。
set -u
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
export CUDA_HOME=/usr/local/cuda-11.7
export PATH="$CUDA_HOME/bin:$HOME/.local/bin:$PATH"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$HOME/.cache/torch_extensions_snn}"
export PYTHONPATH="$PROJECT_DIR:$PROJECT_DIR/..:${PYTHONPATH:-}"

COMMON=(--max_train 8192 --epochs 10 --v_th 16 --v_th_hidden 8 --tau_ticks 200
        --tmbr_ticks 20 --theta_spread 4 --freeze_hidden --n_levels 256
        --mu_max 16 --scb_n_max 16 --stab_target 1568)

run() {
  local tag="$1"; shift
  echo "############ $tag ############"
  python -m snn_cuda.experiments.run_tccrp --tag "$tag" "$@" "${COMMON[@]}" 2>&1 \
    | grep -E "严格 TTFS 测试精度|最终审计" | sed 's/^/  /'
}

run stab_conserved   --transfer_mode conserved
run stab_scb         --transfer_mode scb --scb_gamma_plus 4 --scb_tau_plus 1.5
run stab_mult        --transfer_mode multiplicative --stab_lambda 3e-4
run stab_divnorm     --transfer_mode divnorm
run stab_budget      --transfer_mode budget --stab_budget 1568
run stab_tagging     --transfer_mode tagging --stab_capture 1
run stab_branch      --transfer_mode branch --stab_branches 8
run stab_mult_div    --transfer_mode multiplicative,divnorm --stab_lambda 3e-4
run stab_mult_budget --transfer_mode multiplicative,budget --stab_lambda 3e-4 --stab_budget 1568
