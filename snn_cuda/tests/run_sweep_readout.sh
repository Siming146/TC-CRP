#!/bin/bash
# 闭式统计读出的稳健性扫描：隐藏层宽度、隐藏层阈值、逐神经元阈值抖动。
# 读出方式从「最早越阈者获胜」换成闭式统计解之后，最优的隐藏层配置不一定还是原来那一个，
# 所以这一步是必须的：确认 0.9092 不是某个特定配置的偶合，并顺带找更好的点。
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/.."
export SNN_DEADZONE_FIX=0

run () {
  local tag="$1"; shift
  echo "########## $tag ##########"
  bash tests/run_tests.sh -m snn_cuda.experiments.probe_closed_form_readout \
    --max_train 60000 --features fvg "$@" 2>&1 \
    | grep -E "^  fvg|^  → 最优" || echo "FAILED $tag"
}

run r_h256_vth8
run r_h256_vth12  --v_th_hidden 12
run r_h256_vth6   --v_th_hidden 6
run r_h512_vth8   --n_hidden 512
run r_h1024_vth8  --n_hidden 1024
run r_h256_hsp0   --hidden_theta_spread 0
run r_h256_hsp16  --hidden_theta_spread 16
run r_h256_tau100 --tau_ticks 100
echo "########## 稳健性扫描完成 ##########"
