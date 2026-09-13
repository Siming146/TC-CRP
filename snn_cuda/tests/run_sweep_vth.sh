#!/bin/bash
# 第三批：输出层阈值 v_th 的细扫与组合。
# 第二批的发现：把输出层阈值从 16 提到 24，8192 档从 0.5731 涨到 0.6271（+0.054），
# 而且静默（0.157→0.138）、并列（0.163→0.141）同时下降，gap 从 +156 涨到 +199——四个指标同向改善。
# 此前只有 §6.28 把阈值往**下**调（8 / 12，都变差），没有人试过往上提。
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

run s3_vth20   --v_th 20
run s3_vth22   --v_th 22
run s3_vth26   --v_th 26
run s3_vth28   --v_th 28
run s3_vth36   --v_th 36
run s3_vth40   --v_th 40
run s3_vth48   --v_th 48
run s3_mu8v24  --v_th 24 --mu_max 8
run s3_p4v24   --v_th 24 --max_pairs 4
run s3_refr0v24 --v_th 24 --refract_ticks 0
run s3_multv24 --v_th 24 --transfer_mode multiplicative
echo "########## 第三批全部完成 ##########"
