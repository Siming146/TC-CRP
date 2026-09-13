#!/bin/bash
# 验证把死区修复关掉之后基线是否回到文档记载的数值：
#   8192 × 10  期望 0.5731（§6.10 / tmbr20 / vth_h8）
#   全量 40 轮 期望 0.6265（§6.10 / full_v16_h8_e40）
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/.."
export SNN_DEADZONE_FIX=0
COMMON="--v_th 16 --v_th_hidden 8 --tau_ticks 200 --tmbr_ticks 20 --theta_spread 4 --freeze_hidden --n_levels 256 --mu_max 4"

echo "===== 1) 15 项机制测试（同时触发一次重新编译）====="
bash tests/run_tests.sh tests/test_tccrp.py 2>&1 | tail -n 3

echo "===== 2) 8192 x 10（期望 0.5731）====="
bash tests/run_tests.sh -m snn_cuda.experiments.run_tccrp --tag dz0_small --max_train 8192 --epochs 10 $COMMON 2>&1 \
  | grep -E "^\[G4\]|^\[诊断\]"

echo "===== 3) 全量 60000 x 40（期望 0.6265）====="
bash tests/run_tests.sh -m snn_cuda.experiments.run_tccrp --tag dz0_full --max_train 60000 --epochs 40 $COMMON 2>&1 \
  | grep -E "^\[G4\]|^\[诊断\]"

echo "===== 验证完成 ====="
