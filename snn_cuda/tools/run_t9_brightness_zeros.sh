#!/usr/bin/env bash
# T9 实验 B 的**单变量对照**：三组都从全零初始化出发。
#
# 为什么要单独跑这一遍：`--init native` 下三个体制的自然初始化必然不同
# （正权体制从全零出发根本无法搬动，−1 端恒被下界 0 拒绝），
# 所以 native 那一遍比较的是"作为整套方案的三种体制"，约束与初始化**没有分离**。
# 全零初始化下 zero_sum 与 unconstrained **都非退化**，差别只剩"有没有零和约束"，
# 这才是干净的单变量对照。
#
# 分工：
#   run_t9_brightness.sh（native） 回答"哪种方案好"
#   本脚本（zeros）                回答"零和约束本身值多少"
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
  echo "=== $DS  init=zeros（单变量对照）==="
  "$PY" -W ignore -u -m snn_cuda.experiments.brightness_robustness \
    --dataset "$DS" --seeds $SEEDS --train_conditions clean --init zeros \
    --regimes zero_sum positive unconstrained --policies signal_only \
    --epochs 100 --max_train 60000 --max_test 10000 \
    --out "$OUT/${DS}_train-clean_init-zeros.json" 2>&1 | tail -12
done

echo
echo "=== 零和约束的净效果（zeros 初始化，单变量）==="
"$PY" - <<'PY'
import json, glob, statistics as st
for p in sorted(glob.glob("runs/gpt_plan/t9_brightness/*_init-zeros.json")):
    d = json.load(open(p))
    by = {}
    for r in d["results"].values():
        by.setdefault(r["regime"], []).append(r)
    conds = list(next(iter(d["results"].values()))["conditions"])
    print(f"\n--- {p} ---")
    print(f"{'体制':<15}" + "".join(f"{c:>13}" for c in conds))
    for regime, rows in by.items():
        cells = [f"{st.mean([r['conditions'][c]['acc'] for r in rows]):.4f}" for c in conds]
        print(f"{regime:<15}" + "".join(f"{x:>13}" for x in cells))
    zs, un = by.get("zero_sum"), by.get("unconstrained")
    if zs and un:
        print("零和 − 无约束（逐条件）:")
        for c in conds:
            dz = [a["conditions"][c]["acc"] - b["conditions"][c]["acc"] for a, b in zip(zs, un)]
            print(f"  {c:<12} {st.mean(dz):+.4f}")
PY
