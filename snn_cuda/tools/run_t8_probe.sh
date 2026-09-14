#!/usr/bin/env bash
# T8 运行时探针（探索性）：验证"阻塞浪费"假说。
#
# 假说：`topk` 配对在 stable 并列裁决下把 -1 负载集中到同几个低下标线上，
#       使其迅速饱和到 -B；而 topk 不向后补候选，整对（含 plus 侧）被丢弃，
#       于是 26%~38% 的搬运配额被浪费，MNIST 精度因此损失约 0.016。
# 预测：`capacity_aware` 跳过饱和线并向后补齐，应把精度拉回 0.88 附近。
#
# 只跑单 seed/单数据集，且只写 t8_probe 目录，不干扰 T5 的 p1_architecture。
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

COMMON="--dataset mnist --center_mode none --vote_mode value --bound 48 \
        --pairs 128 --pairs_min 128 --epochs 100 --max_train 60000 \
        --max_test 10000 --val_frac 0.1 --seed 2026"

for PAIRING in topk capacity_aware; do
  for ARM in "raw_ttfs 784" "frozen_lif 1024"; do
    set -- $ARM
    FS=$1; NH=$2
    echo "=== $FS n_hidden=$NH pairing=$PAIRING ==="
    python -W ignore -u -m snn_cuda.experiments.conserved_ttfs \
      --feature_source "$FS" --n_hidden "$NH" --hidden_train_epochs 0 \
      $COMMON --pairing "$PAIRING" \
      --out "$OUT/${FS}_${PAIRING}.json" 2>&1 | tail -4
  done
done

echo "=== 探针完成 ==="
python - <<'PY'
import json, glob, os
print(f"{'配置':<28}{'测试':<10}{'选轮':<6}{'搬运':<12}{'阻塞':<12}{'阻塞率'}")
for p in sorted(glob.glob("runs/gpt_plan/t8_probe/*.json")):
    d = json.load(open(p))
    s = d["update_stats"]
    print(f"{os.path.basename(p)[:-5]:<28}{d['selected_test_acc']:.4f}    "
          f"{d['selected_epoch']:<6}{s['applied']:<12,}{s['blocked']:<12,}{d['blocking_rate']:.3f}")
PY
