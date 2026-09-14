#!/usr/bin/env bash
# T9 实验 B 的**受控对照**：全零初始化。
#
# 为什么必须补这一遍
# ------------------
# `--init native` 那一遍里，zero_sum 的幅度是从 [1, B] 抽的（B=48），
# 于是**很多权重一开始就贴在边界上**、没有余量可搬 ⇒ 验证精度在第 1–2 轮就到顶
# （FMNIST 实测选轮 1–2、clean 0.6097；而 P1 的 A 臂在同特征上用全零初始化能到 0.78）。
# 因此 native 那一遍的**组间比较被初始化污染**，不能用来回答"零和约束值多少"。
#
# 正确的两组公平配对
# ------------------
#   (A) 精确同初始化：zero_sum(zeros) vs unconstrained(zeros)
#       —— 两者起点完全相同（全零），差别只剩"有没有零和约束"。
#   (B) 同为"各类并列"起点：zero_sum(zeros) vs positive(native)
#       —— 前者各类得分为 0、后者各类得分相等（全行 B/2），**两者都是全类并列**。
#
# (B) 里的 positive 用 native 即可，已由 run_t9_brightness.sh 产出，本脚本不重跑它。
# positive 在 --init zeros 下是退化的（-1 端恒被下界 0 拒绝），程序会显式跳过。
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
  echo "=== $DS  init=zeros（zero_sum 与 unconstrained 精确同初始化）==="
  "$PY" -W ignore -u -m snn_cuda.experiments.brightness_robustness \
    --dataset "$DS" --seeds $SEEDS --train_conditions clean --init zeros \
    --regimes zero_sum unconstrained --policies signal_only \
    --epochs 100 --max_train 60000 --max_test 10000 \
    --out "$OUT/${DS}_train-clean_init-zeros.json" 2>&1 | tail -8
done

echo
echo "=== 受控对照汇总 ==="
"$PY" - <<'PY'
import glob
import json
import statistics as st


def regimes(path):
    d = json.load(open(path))
    g = {}
    for r in d["results"].values():
        g.setdefault(r["regime"], []).append(r)
    return d, g


def paired_diff(a, b, cond):
    za = {r["seed"]: r["conditions"][cond]["acc"] for r in a}
    zb = {r["seed"]: r["conditions"][cond]["acc"] for r in b}
    keys = sorted(set(za) & set(zb))
    return [za[k] - zb[k] for k in keys]


for zpath in sorted(glob.glob("runs/gpt_plan/t9_brightness/*_init-zeros.json")):
    ds = zpath.split("/")[-1].split("_")[0]
    _dz, gz = regimes(zpath)
    npath = f"runs/gpt_plan/t9_brightness/{ds}_train-clean.json"
    gn = regimes(npath)[1] if glob.glob(npath) else {}
    conds = list(next(iter(gz.values()))[0]["conditions"])

    rows = [("(A) zero_sum(zeros)", gz.get("zero_sum")),
            ("(A) unconstrained(zeros)", gz.get("unconstrained")),
            ("(B) positive(native)", gn.get("positive"))]
    print(f"\n--- {ds} ---")
    print(f"{'配对':<28}" + "".join(f"{c:>12}" for c in conds))
    for label, rs in rows:
        if not rs:
            continue
        print(f"{label:<28}" + "".join(
            f"{st.mean([r['conditions'][c]['acc'] for r in rs]):>12.4f}" for c in conds))

    for label, other in (("zero_sum - unconstrained", gz.get("unconstrained")),
                         ("zero_sum - positive", gn.get("positive"))):
        if not gz.get("zero_sum") or not other:
            continue
        print(f"  {label}（逐 seed 配对差）:")
        for c in conds:
            d = paired_diff(gz["zero_sum"], other, c)
            print(f"    {c:<12} {st.mean(d):+.4f}  {[round(x, 4) for x in d]}")
PY
