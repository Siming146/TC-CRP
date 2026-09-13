#!/bin/bash
# 第五批：从物理意义出发调「分辨率」——值域动态范围与时间动态范围。
#
# 依据：
#   * v_th（输出层阈值）决定值域的动态范围。提高它实测有效：
#     8192 × 10 从 0.5731 涨到 0.6271（v_th=24），全量 40 轮从 0.6265 涨到 0.6368。
#   * T（时间步数）决定时间的动态范围。但**必须按比例一起缩放**下面四样，否则只是把同一段
#     物理时间拉长：输入时刻的粒度是 T/n_levels、突触衰减是 tau、膜低通是 tmbr、两层阈值。
#     §6.13 当年只改 T 而没动其余四项（0.5648），那个负面结论说明不了分辨率问题。
#   * tau 在当前实现里几乎没起作用：g -= round_div(g, tau) 在 g < tau/2 时返回 0，
#     而 §6.19.1 实测 g 峰值只有 24–92，所以 tau=200 时电流根本不衰减，系统是纯积分器。
#     要让「衰减」这个时间维度真正参与，tau 必须降到与 g 同量级（25 / 50）。
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/.."
export SNN_DEADZONE_FIX=0
COMMON="--max_train 8192 --epochs 10 --v_th 24 --v_th_hidden 8 --tau_ticks 200 --tmbr_ticks 20 --theta_spread 4 --freeze_hidden --n_levels 256 --mu_max 4"

run () {
  local tag="$1"; shift
  echo "########## $tag ##########"
  bash tests/run_tests.sh -m snn_cuda.experiments.run_tccrp --tag "$tag" $COMMON "$@" 2>&1 \
    | grep -E "^\[G4\]|^\[诊断\]" || echo "FAILED $tag"
}

# --- 让突触衰减真正工作（g 的量级是 24–92）---
run s5_tau50   --tau_ticks 50
run s5_tau25   --tau_ticks 25
run s5_tau100  --tau_ticks 100
# --- 膜低通往上调（§6.18 只测过往下调）---
run s5_tmbr30  --tmbr_ticks 30
run s5_tmbr40  --tmbr_ticks 40
run s5_tmbr80  --tmbr_ticks 80
# --- 输出层阈值抖动（v_th 提高之后，相对抖动量变小了）---
run s5_ts8     --theta_spread 8
run s5_ts16    --theta_spread 16
# --- 只提高输入编码的粒度（对照：不动时间常数）---
run s5_lvl512  --n_levels 512
# --- 时间分辨率：T 与全部时间参数按比例放大 ---
run s5_T2048_v32  --t_max 2048 --n_levels 512 --tau_ticks 400 --tmbr_ticks 40 --v_th 32 --v_th_hidden 16
run s5_T2048_v24  --t_max 2048 --n_levels 512 --tau_ticks 400 --tmbr_ticks 40 --v_th 24 --v_th_hidden 8
run s5_T2048_nosc --t_max 2048 --n_levels 512 --v_th 32 --v_th_hidden 16
run s5_T4096_v64  --t_max 4096 --n_levels 1024 --tau_ticks 800 --tmbr_ticks 80 --v_th 64 --v_th_hidden 32
echo "########## 第五批全部完成 ##########"
