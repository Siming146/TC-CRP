#!/usr/bin/env bash
# T10 补格：把 2×2×2 网格补全。
#
# 已有（`run_p3_signal_only.sh`）：
#   {mnist, fmnist} × {raw_ttfs, frozen_lif} × signal_only × {bound48, bound1e9}
#
# 本脚本补上缺的另外两半：
#   {mnist, fmnist} × {raw_ttfs, frozen_lif} × topk × {bound48, bound1e9}
#   —— 其中 topk×bound48 已经有 P1 的数据（runs/gpt_plan/p1_architecture/），
#      这里重跑一遍是为了**协议完全同源**（同一 commit、同一 `process_started_at` 机制），
#      避免跨 commit 比较。
#
# 目的：§6.63 的"去上界更好"目前只在 signal_only 下验证过；要判断它是
# **策略无关的机制**还是 **signal_only 特有的**，必须在 topk 下也做一遍。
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

SEEDS="${SEEDS:-2026 1 2 3 4}"
OUT=runs/gpt_plan/p3_signal_only
mkdir -p "$OUT"

run () {  # run <feature> <n_hidden> <dataset> <bound> <seed> <outfile>
  echo "--- $1/$3 bound=$4 seed=$5"
  "$PY" -W ignore -u -m snn_cuda.experiments.conserved_ttfs \
    --feature_source "$1" --n_hidden "$2" --hidden_train_epochs 0 \
    --dataset "$3" --center_mode none --vote_mode value --vote_levels 16 \
    --bound "$4" --pairs 128 --pairs_min 128 --epochs 100 \
    --max_train 60000 --max_test 10000 --val_frac 0.1 \
    --seed "$5" --pairing topk --out "$OUT/$6" 2>&1 | tail -2
}

for DS in mnist fmnist; do
  for S in $SEEDS; do
    run raw_ttfs   784  "$DS" 48         "$S" "${DS}_A_topk_b48_seed${S}.json"
    run raw_ttfs   784  "$DS" 1000000000 "$S" "${DS}_A_topk_nobound_seed${S}.json"
    run frozen_lif 1024 "$DS" 48         "$S" "${DS}_B2_topk_b48_seed${S}.json"
    run frozen_lif 1024 "$DS" 1000000000 "$S" "${DS}_B2_topk_nobound_seed${S}.json"
  done
done

echo
echo "=== 2×2×2 网格 ==="
"$PY" - <<'PY'
import glob
import json
import statistics as st
from collections import defaultdict

g = defaultdict(list)
for p in sorted(glob.glob("runs/gpt_plan/p3_signal_only/*.json")):
    if "repair" in p:
        continue
    d = json.load(open(p))
    a = d["args"]
    if a["vote_mode"] != "value":
        continue
    g[(a["dataset"], a["feature_source"], a["pairing"], a["bound"])].append(d)

print(f"{'数据集':<8}{'特征':<12}{'pairing':<12}{'bound':<7}{'n':<3}{'均值':<9}{'标准差':<9}各seed")
for k in sorted(g):
    rs = g[k]
    accs = [r["selected_test_acc"] for r in rs]
    sd = st.stdev(accs) if len(accs) > 1 else 0.0
    b = "1e9" if k[3] > 1000 else "48"
    print(f"{k[0]:<8}{k[1]:<12}{k[2]:<12}{b:<7}{len(accs):<3}{st.mean(accs):<9.4f}{sd:<9.4f}"
          f"{[round(a, 4) for a in accs]}")

print("\n=== 去上界的净效果（同数据集/特征/策略）===")
for ds in ("mnist", "fmnist"):
    for fs in ("raw_ttfs", "frozen_lif"):
        for pol in ("signal_only", "topk"):
            b48, b9 = g.get((ds, fs, pol, 48)), g.get((ds, fs, pol, 1000000000))
            if not b48 or not b9:
                continue
            m48 = {r["args"]["seed"]: r["selected_test_acc"] for r in b48}
            m9 = {r["args"]["seed"]: r["selected_test_acc"] for r in b9}
            ks = sorted(set(m48) & set(m9))
            d = [m9[k] - m48[k] for k in ks]
            sign = sum(1 for x in d if (x > 0) == (st.mean(d) > 0))
            print(f"  {ds:<8}{fs:<12}{pol:<12} 去上界 − 有界 = {st.mean(d):+.4f}  "
                  f"同号 {sign}/{len(d)}  逐seed {[round(x, 4) for x in d]}")
PY
