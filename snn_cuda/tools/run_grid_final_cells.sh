#!/usr/bin/env bash
# 补上 2×2×2 网格唯一缺的 8 格：frozen_lif × signal_only × 无上界。
#
# 已完成的网格（`run_p3_signal_only.sh` + `run_grid_topk_nobound.sh`）：
#   {mnist, fmnist} × {raw_ttfs, frozen_lif} × {topk, signal_only} × {48, 1e9}
#   缺：frozen_lif × signal_only × 1e9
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

for DS in mnist fmnist; do
  for S in $SEEDS; do
    echo "--- frozen_lif/$DS signal_only 无上界 seed=$S"
    "$PY" -W ignore -u -m snn_cuda.experiments.conserved_ttfs \
      --feature_source frozen_lif --n_hidden 1024 --hidden_train_epochs 0 \
      --dataset "$DS" --center_mode none --vote_mode value --vote_levels 16 \
      --bound 1000000000 --pairs 128 --pairs_min 128 --epochs 100 \
      --max_train 60000 --max_test 10000 --val_frac 0.1 \
      --seed "$S" --pairing signal_only \
      --out "$OUT/${DS}_B2_signal_nobound_seed${S}.json" 2>&1 | tail -2
  done
done

echo
echo "=== 完整 2×2×2 网格 ==="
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

for ds in ("mnist", "fmnist"):
    print(f"\n--- {ds} ---")
    print(f"{'特征':<12}{'pairing':<13}{'bound':<7}{'n':<3}{'均值':<9}{'标准差'}")
    for fs in ("raw_ttfs", "frozen_lif"):
        for pol in ("topk", "signal_only"):
            for bnd in (48, 1000000000):
                rs = g.get((ds, fs, pol, bnd))
                if not rs:
                    print(f"{fs:<12}{pol:<13}{'1e9' if bnd > 1000 else '48':<7}(缺)")
                    continue
                accs = [r["selected_test_acc"] for r in rs]
                sd = st.stdev(accs) if len(accs) > 1 else 0.0
                print(f"{fs:<12}{pol:<13}{'1e9' if bnd > 1000 else '48':<7}{len(accs):<3}"
                      f"{st.mean(accs):<9.4f}{sd:.4f}")
PY
