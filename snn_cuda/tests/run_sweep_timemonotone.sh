#!/bin/bash
# 第二批扫描：让「越阈时刻」更单调地反映电流强度。
# 动机：§6.19.1 的逐样本追踪记录到 g 峰值 92 / 85 / 63 的三个隐藏神经元，首发放却是 12 / 89 / 12——
# 低阈值把幅值二值化成时刻的同时，也把强弱差异抹平了（文档原话是"活跃神经元的时间被压扁"）。
# 如果时刻能更单调地反映幅值，首事件读出的判别力就有提升空间；这三条旋钮在 8192 档从未单独扫过。
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/.."
export SNN_DEADZONE_FIX=0
COMMON="--max_train 8192 --epochs 10 --v_th 16 --v_th_hidden 8 --tau_ticks 200 --tmbr_ticks 20 --theta_spread 4 --freeze_hidden --n_levels 256 --mu_max 4"

run () {
  local tag="$1"; shift
  echo "########## $tag ##########"
  bash tests/run_tests.sh -m snn_cuda.experiments.run_tccrp --tag "$tag" $COMMON "$@" 2>&1 \
    | grep -E "^\[G4\]|^\[诊断\]" || echo "FAILED $tag"
}

run s2_vth16  --v_th_hidden 16
run s2_vth24  --v_th_hidden 24
run s2_vth32  --v_th_hidden 32
run s2_tau100 --tau_ticks 100
run s2_tau400 --tau_ticks 400
run s2_tau800 --tau_ticks 800
run s2_refr0  --refract_ticks 0
run s2_refr5  --refract_ticks 5
run s2_vth20  --v_th 20
run s2_vth24o --v_th 24
run s2_vth32o --v_th 32
run s2_mult   --transfer_mode multiplicative
echo "########## 第二批全部完成 ##########"
