#!/usr/bin/env bash
# T5 结束后的重跑矩阵：把主策略换成 `signal_only`（§6.59），并修补跨 commit 的格子。
#
# 前置：必须先把 `signal_only` 并入 `PAIRING_MODES`（见本文件末尾的说明），
#       否则 `--pairing signal_only` 会被 argparse 拒绝。
#
# 跑什么：
#   1) 修补：MNIST `A_seed2026` / `A_seed1` 在旧代码下跑过（跨 commit），用同一
#      策略 `topk` 重跑，使 P1 的 topk 矩阵自洽；
#   2) 主力：`signal_only` × {A(raw_ttfs 784), B2(frozen_lif 1024)} × {mnist, fmnist}
#      × 5 个预注册 seed —— 这是新主结果的多 seed 与跨数据集确认。
#
# 产物目录：runs/gpt_plan/p3_signal_only/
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

run () {  # run <feature_source> <n_hidden> <dataset> <pairing> <seed> <outfile>
  echo "--- $1/$3 seed=$5 pairing=$4"
  "$PY" -W ignore -u -m snn_cuda.experiments.conserved_ttfs \
    --feature_source "$1" --n_hidden "$2" --hidden_train_epochs 0 \
    --dataset "$3" --center_mode none --vote_mode value \
    --bound 48 --pairs 128 --pairs_min 128 --epochs 100 \
    --max_train 60000 --max_test 10000 --val_frac 0.1 \
    --seed "$5" --pairing "$4" --out "$OUT/$6" 2>&1 | tail -2
}

# ---- 1) 修补跨 commit 的两格（保持 topk，使 P1 矩阵自洽）----
for S in 2026 1; do
  run raw_ttfs 784 mnist topk "$S" "repair_A_seed${S}.json"
done

# ---- 2) signal_only 多 seed × 跨数据集 ----
for DS in mnist fmnist; do
  for S in $SEEDS; do
    run raw_ttfs  784  "$DS" signal_only "$S" "${DS}_A_seed${S}.json"
    run frozen_lif 1024 "$DS" signal_only "$S" "${DS}_B2_seed${S}.json"
  done
done

echo
echo "=== 汇总 ==="
"$PY" - <<'PY'
import json, glob, statistics as st, os
for ds in ("mnist", "fmnist"):
    for arm, label in (("A", "raw_ttfs 784  (无隐藏层)"), ("B2", "frozen_lif 1024 (冻结)")):
        ps = sorted(glob.glob(f"runs/gpt_plan/p3_signal_only/{ds}_{arm}_seed*.json"))
        if not ps:
            continue
        accs = [json.load(open(p))["selected_test_acc"] for p in ps]
        sd = st.stdev(accs) if len(accs) > 1 else 0.0
        print(f"{ds:<7}{label:<28}n={len(accs)}  均值 {st.mean(accs):.4f} ± {sd:.4f}  "
              f"各 seed {[round(a, 4) for a in accs]}")
PY

# 说明：把 signal_only 并入主代码（T5 结束后做，避免 T5 正在 import 时改文件）
#   1) snn_cuda/pairing2.py 已就绪；
#   2) snn_cuda/pairing.py 里 `PAIRING_MODES` 增加 "signal_only"；
#   3) snn_cuda/experiments/conserved_ttfs.py 里把
#        pair_fn = topk_pairs if args.pairing == "topk" else capacity_aware_pairs
#      改成按名分派的三分支 dict（保持 topk 行为逐位不变）。
