#!/usr/bin/env bash
# T5 结束后的重跑矩阵：把主策略换成 `signal_only`（§6.59），并修补跨 commit 的格子。
#
# 前置：必须先把 `signal_only` 并入 `PAIRING_MODES`（见文件末尾说明），
#       否则 `--pairing signal_only` 会被 argparse 拒绝。
#
# 跑四组：
#   1) 修补：MNIST `A_seed2026` / `A_seed1` 在旧代码下跑过（跨 commit），用同一策略
#      `topk` 重跑，使 P1 的 topk 矩阵自洽；
#   2) 主方法（§10.1）：raw_ttfs + value vote + signal_only + 整数 argmax，5 seed × 2 数据集；
#   3) 冻结隐藏层消融：同策略、同 seed 的 frozen_lif 1024 臂（T6 决策在新策略下复核）；
#   4) 边界方法（§10.1）：同特征源 + **16-level STA vote**，确认 STA 可实现性口径的代价。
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

# run <feature> <n_hidden> <dataset> <pairing> <vote> <seed> <outfile>
run () {
  echo "--- $1/$3 seed=$6 pairing=$4 vote=$5"
  "$PY" -W ignore -u -m snn_cuda.experiments.conserved_ttfs \
    --feature_source "$1" --n_hidden "$2" --hidden_train_epochs 0 \
    --dataset "$3" --center_mode none --vote_mode "$5" --vote_levels 16 \
    --bound 48 --pairs 128 --pairs_min 128 --epochs 100 \
    --max_train 60000 --max_test 10000 --val_frac 0.1 \
    --seed "$6" --pairing "$4" --out "$OUT/$7" 2>&1 | tail -2
}

echo "===== 1) 修补跨 commit 的两格（保持 topk）====="
for S in 2026 1; do
  run raw_ttfs 784 mnist topk value "$S" "repair_A_seed${S}.json"
done

for DS in mnist fmnist; do
  echo "===== 2)+3) $DS：主方法 与 冻结隐藏层消融 ====="
  for S in $SEEDS; do
    run raw_ttfs   784  "$DS" signal_only value "$S" "${DS}_A_seed${S}.json"
    run frozen_lif 1024 "$DS" signal_only value "$S" "${DS}_B2_seed${S}.json"
  done

  echo "===== 4) $DS：边界方法 16-level STA vote ====="
  for S in $SEEDS; do
    run raw_ttfs 784 "$DS" signal_only sta_levels "$S" "${DS}_A_sta_seed${S}.json"
  done

  # 5) 上界消融（T9-B 受控对照发现 B=48 贴死上界，见 §6.63）：
  #    `--bound` 取一个极大值即等价于"零和但无上界"——行和仍恒为 0（成对 ±1 保证），
  #    只是不再有 |W| ≤ B 的比较器。不需要改任何代码。
  echo "===== 5) $DS：无上界（零和但 |W| 不设界） ====="
  for S in $SEEDS; do
    "$PY" -W ignore -u -m snn_cuda.experiments.conserved_ttfs \
      --feature_source raw_ttfs --n_hidden 784 --hidden_train_epochs 0 \
      --dataset "$DS" --center_mode none --vote_mode value --vote_levels 16 \
      --bound 1000000000 --pairs 128 --pairs_min 128 --epochs 100 \
      --max_train 60000 --max_test 10000 --val_frac 0.1 \
      --seed "$S" --pairing signal_only --out "$OUT/${DS}_A_nobound_seed${S}.json" 2>&1 | tail -2
  done
done

echo
echo "=== 汇总 ==="
"$PY" - <<'PY'
import json, glob, statistics as st
rows = []
for p in sorted(glob.glob("runs/gpt_plan/p3_signal_only/*.json")):
    d = json.load(open(p)); a = d.get("args", {})
    if not a.get("pairing") in ("signal_only",):
        continue
    rows.append((a.get("dataset"), a.get("feature_source"), a.get("vote_mode"),
                 a.get("pairing"), d["selected_test_acc"], d.get("selected_epoch"),
                 d.get("update_stats", {}).get("applied")))
for key in sorted({(r[0], r[1], r[2]) for r in rows}):
    sel = [r for r in rows if (r[0], r[1], r[2]) == key]
    accs = [r[4] for r in sel]
    sd = st.stdev(accs) if len(accs) > 1 else 0.0
    print(f"{key[0]:<7}{key[1]:<12}{key[2]:<11} n={len(accs)}  "
          f"均值 {st.mean(accs):.4f} ± {sd:.4f}  各seed {[round(a,4) for a in accs]}")
PY

# 说明：把 signal_only 并入主代码（T5 结束后做，避免 T5 正在 import 时改文件）
#   1) snn_cuda/pairing2.py 已就绪；
#   2) snn_cuda/pairing.py 里 `PAIRING_MODES` 增加 "signal_only"（并从 pairing2 重导出）；
#   3) snn_cuda/experiments/conserved_ttfs.py 里把
#        pair_fn = topk_pairs if args.pairing == "topk" else capacity_aware_pairs
#      改成按名分派的 dict（保持 topk 行为逐位不变）。
