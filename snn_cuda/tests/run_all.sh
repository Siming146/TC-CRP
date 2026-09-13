#!/bin/bash
# 一次性跑完 snn_cuda 的全部测试。
# test_encoding：四种编码的语义（中点式速率码、事件重标定、连续模态、CSR 往返）
# test_tccrp   ：TC-CRP 的守恒不变式 G1、守恒转移算子、位级确定性、严格 TTFS 判决
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FAIL=0
for name in test_encoding test_tccrp; do
  echo "################ $name ################"
  bash "$HERE/run_tests.sh" "$HERE/$name.py" || FAIL=1
done
echo "================ 汇总 ================"
if [ "$FAIL" -eq 0 ]; then echo "全部测试通过"; else echo "存在失败项"; fi
exit "$FAIL"
