#!/bin/bash
# 第一批诊断：定位严格 TTFS 的瓶颈在「特征侧」还是「读出侧」，并量出首事件读出的天花板。
# 两个探针都以基线规模（8192 × 10、mu_max=4、冻结隐藏层）运行，口径统一为
#   不可判率 = 并列率（含静默），可判内准确率 = acc / (1 - 并列率)。
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/.."
export SNN_DEADZONE_FIX=0

echo "########## 1) 诊断探针：特征线性上界 + 静默子集的信息量 ##########"
bash tests/run_tests.sh -m snn_cuda.experiments.probe_diagnosis --max_train 8192 --epochs 10 2>&1 | grep -v -i "warn"

echo "########## 2) 类中心构造权重探针：首事件读出的天花板 ##########"
bash tests/run_tests.sh -m snn_cuda.experiments.probe_centroid_readout --max_train 8192 2>&1 | grep -v -i "warn"

echo "########## 探针全部完成 ##########"
