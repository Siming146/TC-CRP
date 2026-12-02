#!/usr/bin/env bash
# T9 实验 B：语义级亮度鲁棒性（`gpt_plan.md` §9 P4.1 实验 B）
#
# 与实验 A（§6.60，已通过）严格分开：A 是**编码之后**注入共模事件的代数性质，
# B 是**像素域**扰动（改变哪些线在哪个时刻放电，即改变编码本身）。
# §9 明令：A 通过而 B 不占优时，只能主张"编码后同步共模事件不变"，
# 不得扩写成"对亮度变化免疫"。
#
# 三组权重体制（`snn_cuda/regimes.py`）：
#   zero_sum       每行零和、对称有界 (-B, B)        —— 主线
#   positive       非负、行和固定为 B*d/2            —— "正权和归一化"
#   unconstrained  无零和、无界
#
# 口径：`--train_conditions clean` = 只在干净数据上训练，再在全部条件上测试（鲁棒性迁移）。
#       若要 §9 字面上的"分别从头训练并匹配比较"，用 `--train_conditions all`。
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

SEEDS="${SEEDS:-2026 1 2}"
OUT=runs/gpt_plan/t9_brightness
mkdir -p "$OUT"

for DS in mnist fmnist; do
  echo "=== $DS ==="
  "$PY" -W ignore -u -m snn_cuda.experiments.brightness_robustness \
    --dataset "$DS" --seeds $SEEDS --train_conditions clean \
    --regimes zero_sum positive unconstrained --policies signal_only \
    --epochs 100 --max_train 60000 --max_test 10000 \
    --out "$OUT/${DS}_train-clean.json" 2>&1 | tail -12
done

echo
echo "=== 汇总（每个条件一行，三体制并列）==="
"$PY" - <<'PY'
import json, glob, statistics as st
for p in sorted(glob.glob("runs/gpt_plan/t9_brightness/*_train-clean.json")):
    d = json.load(open(p))
    print(f"\n--- {p}  (train_conditions={d['args']['train_conditions']}, "
          f"init={d['args']['init']}) ---")
    conds = None
    by = {}
    for k, r in d["results"].items():
        conds = list(r["conditions"])
        by.setdefault(r["regime"], []).append(r)
    print(f"{'体制':<15}" + "".join(f"{c:>14}" for c in conds))
    for regime, rows in by.items():
        cells = []
        for c in conds:
            accs = [r["conditions"][c]["acc"] for r in rows]
            cells.append(f"{st.mean(accs):.4f}±{(st.stdev(accs) if len(accs)>1 else 0):.4f}")
        print(f"{regime:<15}" + "".join(f"{x:>14}" for x in cells))
    print(f"{'':15}" + "".join(f"{'':>14}" for _ in conds))
    print("名次一致率（clean vs 扰动，同一模型）:")
    for regime, rows in by.items():
        vals = {}
        for c in conds:
            if c == "clean":
                continue
            vs = [r["conditions"][c].get("ranking_identical") for r in rows]
            vs = [v for v in vs if v is not None]
            if vs:
                vals[c] = st.mean(vs)
        print(f"  {regime:<15}" + "  ".join(f"{c}={v:.3f}" for c, v in vals.items()))
PY
