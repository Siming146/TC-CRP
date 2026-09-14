#!/usr/bin/env bash
# 配对策略探针（探索性）：`signal_only` / `signal_first` 能否把
# CUDA 并列裁决带来的 0.8819 以**可辩护**的方式拿回来。
#
# 决定性格：frozen_lif / MNIST / seed 2026 / none / value
#   旧代码 (CUDA 并列顺序)          = 0.8819   ← 任意裁决，不可写进论文
#   当前代码 (显式 stable 并列)      = 0.8655   ← 可辩护但更低
#   目标：一个**无并列**的原理化规则，若能回到 0.88+ 则数字既高又站得住。
set +u
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# shellcheck disable=SC1091
source "$HOME/anaconda3/etc/profile.d/conda.sh"
conda activate eventmamba
PY="$(command -v python)"
case "$PY" in
  */envs/eventmamba/bin/python) ;;
  *) echo "错误：python 不是 eventmamba 环境（得到 $PY）。中止。" >&2; exit 2 ;;
esac

export CUDA_HOME=/usr/local/cuda-11.8
export TORCH_EXTENSIONS_DIR="$HOME/.cache/torch_extensions_snn"
export MAX_JOBS=1
export PYTHONPATH=/home/fail/tc_crp/snn_cuda:/home/fail/tc_crp

OUT=runs/gpt_plan/t8_probe
mkdir -p "$OUT"

for POLICY in signal_only signal_first; do
  for ARM in "raw_ttfs 784" "frozen_lif 1024"; do
    set -- $ARM
    FS=$1; NH=$2
    echo "=== policy=$POLICY  feature=$FS  n_hidden=$NH ==="
    "$PY" -W ignore -u tools/run_pairing2_probe.py \
      --policy "$POLICY" --feature_source "$FS" --n_hidden "$NH" \
      --seed 2026 --dataset mnist \
      --out "$OUT/${FS}_${POLICY}.json" 2>&1 | tail -3
  done
done

echo
echo "=== 全部对照 ==="
"$PY" - <<'PY'
import json, glob, os
order = ["raw_ttfs_topk", "raw_ttfs_signal_first", "raw_ttfs_signal_only",
         "raw_ttfs_capacity_aware",
         "frozen_lif_topk", "frozen_lif_signal_first", "frozen_lif_signal_only",
         "frozen_lif_capacity_aware", "repro_f537f43_frozen_lif"]
print(f"{'运行':<32}{'test':<10}{'选轮':<7}{'搬运':<13}{'阻塞':<13}{'阻塞率'}")
for name in order:
    p = f"runs/gpt_plan/t8_probe/{name}.json"
    if not os.path.exists(p):
        continue
    d = json.load(open(p)); s = d["update_stats"]
    mark = "  ← 旧代码(CUDA 并列)" if name.startswith("repro_") else ""
    print(f"{name:<32}{d['selected_test_acc']:<10.4f}{d['selected_epoch']:<7}"
          f"{s['applied']:<13,}{s['blocked']:<13,}"
          f"{d.get('blocking_rate', 0.0):.3f}{mark}")
PY
