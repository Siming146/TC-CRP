#!/bin/bash
# 阶段 1 扫描：输出层学习容量与增益（8192 × 10，冻结随机隐藏层，其余同基线）。
# 动机：守恒版下 mu_max / max_pairs / gain_delta 这三个维度从未被单独扫描过
# （文档里 mu_max 只在与非守恒版对比时出现过两个点，gain_delta 一次都没扫）。
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/.."
COMMON="--max_train 8192 --epochs 10 --v_th 16 --v_th_hidden 8 --tau_ticks 200 --tmbr_ticks 20 --theta_spread 4 --freeze_hidden --n_levels 256"

run () {
  local tag="$1"; shift
  echo "########## $tag ##########"
  bash tests/run_tests.sh -m snn_cuda.experiments.run_tccrp --tag "$tag" $COMMON "$@" 2>&1 \
    | grep -E "^\[G4\]|^\[诊断\]|^\[epoch" || echo "FAILED $tag"
}

run s1_mu8    --mu_max 8
run s1_mu16   --mu_max 16
run s1_pairs4 --mu_max 4 --max_pairs 4
run s1_gd4    --mu_max 4 --gain_delta 4
run s1_gd64   --mu_max 4 --gain_delta 64
run s1_h128   --mu_max 4 --n_hidden 128
run s1_b32    --mu_max 4 --batch 32
run s1_hts0   --mu_max 4 --hidden_theta_spread 0
run s1_mu8hts0 --mu_max 8 --hidden_theta_spread 0
echo "########## 阶段 1 全部完成 ##########"
