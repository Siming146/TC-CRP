#!/bin/bash
# T5 / P1 四臂实验：无隐藏层 / 冻结隐藏层(784) / 冻结隐藏层(1024) / 训练隐藏层(1024)
# 判据见 runs/gpt_plan/p1_architecture/preregistered_decision.md（跑之前已锁定）。
#
# 环境：**必须**用 eventmamba（torch 2.4.1+cu118）。base 环境是 cu121，与按 cu118
# 编译的 CUDA 扩展不兼容。两个坑都踩过：
#   1) 条件式激活（`if ! python -c "import torch"`）会被 base 环境骗过去；
#   2) `set -u` 会让 conda 的 profile 脚本因引用未定义的 PS1 而中断，激活静默失败。
# 因此这里：不用 set -u，无条件激活，并断言拿到的是 envs/eventmamba 的 python。
set +u
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# shellcheck disable=SC1091
source "$HOME/anaconda3/etc/profile.d/conda.sh"
conda activate eventmamba
PY="$(command -v python)"
case "$PY" in
  */envs/eventmamba/bin/python) ;;
  *) echo "[P1] 致命：python 不是 eventmamba 的（得到 $PY）。中止，避免污染结果。" >&2; exit 2 ;;
esac

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-11.8}"
export PATH="$CUDA_HOME/bin:$HOME/.local/bin:$PATH"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$HOME/.cache/torch_extensions_snn}"
export MAX_JOBS="${MAX_JOBS:-1}"
export PYTHONPATH="$PWD:$PWD/..:$PYTHONPATH"

echo "[P1] python=$PY" >&2
"$PY" -c "import torch; print('[P1] torch', torch.__version__, 'cuda', torch.cuda.is_available())" >&2

SEEDS="${SEEDS:-2026 1 2 3 4}"
for DS in mnist fmnist; do
  for ARM in "A raw_ttfs 784 0" "B1 frozen_lif 784 0" "B2 frozen_lif 1024 0" "C trained_lif 1024 20"; do
    set -- $ARM
    NAME=$1; SRC=$2; NH=$3; HTE=$4
    for S in $SEEDS; do
      echo "########## $DS / $NAME ($SRC n_hidden=$NH) / seed=$S ##########"
      EXTRA=""
      if [ "$SRC" = "trained_lif" ]; then EXTRA="--hidden_train_epochs $HTE"; fi
      # 保留 Error/Traceback 关键字：失败信息必须可见（此前 grep 把错误吞掉了）
      "$PY" -W ignore -u -m snn_cuda.experiments.conserved_ttfs \
        --feature_source "$SRC" --n_hidden "$NH" $EXTRA \
        --dataset "$DS" --center_mode none --vote_mode value \
        --bound 48 --pairs 128 --pairs_min 128 --epochs 100 \
        --max_train 60000 --max_test 10000 --val_frac 0.1 --seed "$S" \
        --out "runs/gpt_plan/p1_architecture/$DS/${NAME}_seed${S}.json" \
        2>&1 | grep -E "测试 argmax（唯一一次）|测试评估调用次数|训练特征|Error|Traceback" \
        || echo "  [!] 该次运行未产出预期输出，请检查"
    done
  done
done
