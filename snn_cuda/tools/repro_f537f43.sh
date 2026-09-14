#!/usr/bin/env bash
# 复现实验：用 f537f43 的**原始文件**重跑 p0 的 frozen_lif/none/value 单元格。
#
# 目的：p0 的 0.8819 与当前代码的 0.8655 相差 0.0164。合成实验显示
#       CUDA 排序的并列行为**恰好等于** stable，因此"stable 标志"可能不是原因。
#       直接跑旧文件可判定：差异到底来自代码，还是来自别处（数据/环境）。
#
# 判定：
#   - 若复现 ~0.8819 → 代码差异确为原因，下一步在同一文件内二分（设备 vs 稳定性）；
#   - 若复现 ~0.8655 → 原因不在配对代码，p0 的 0.8819 另有来源，必须重查。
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

echo "=== 复现 f537f43 旧代码：frozen_lif / none / value / seed 2026 ==="
"$PY" -W ignore -u /tmp/old_ct_f537f43.py \
  --feature_source frozen_lif --n_hidden 1024 --hidden_train_epochs 0 \
  --dataset mnist --center_mode none --vote_mode value \
  --bound 48 --pairs 128 --pairs_min 128 --epochs 100 \
  --max_train 60000 --max_test 10000 --val_frac 0.1 --seed 2026 \
  --out "$PWD/$OUT/repro_f537f43_frozen_lif.json" 2>&1 | tail -5

echo
echo "=== 对照 ==="
"$PY" - <<'PY'
import json
rows = [("p0 原记录 (f537f43)", "runs/gpt_plan/p0_centering/mnist/none_value.json"),
        ("本次复现 (f537f43 文件)", "runs/gpt_plan/t8_probe/repro_f537f43_frozen_lif.json"),
        ("当前代码 topk (8da4c93+)", "runs/gpt_plan/t8_probe/frozen_lif_topk.json")]
print(f"{'运行':<28}{'test':<10}{'选轮':<7}{'搬运':<13}{'阻塞'}")
for label, p in rows:
    try:
        d = json.load(open(p)); s = d["update_stats"]
        print(f"{label:<28}{d['selected_test_acc']:<10.4f}{d['selected_epoch']:<7}"
              f"{s['applied']:<13,}{s['blocked']:,}")
    except FileNotFoundError:
        print(f"{label:<28}(缺失)")
PY
