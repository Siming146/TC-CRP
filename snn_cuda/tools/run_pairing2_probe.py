"""配对策略探针驱动：用 monkeypatch 把 `conserved_ttfs` 的 else 分支路由到新策略。

为什么用 monkeypatch 而不是加 `--pairing` 选项
---------------------------------------------
T5 的训练作业正在运行，它会**在每个 run 启动时 import**
`snn_cuda/experiments/conserved_ttfs.py` 与 `snn_cuda/pairing.py`。
此刻修改这两个文件，一旦有语法错误就会连带毁掉 T5 尚未跑完的格子。

而 `train_reader` 里是::

    pair_fn = topk_pairs if args.pairing == "topk" else capacity_aware_pairs

`capacity_aware_pairs` 是**模块级全局名**，因此在驱动里对
`conserved_ttfs.capacity_aware_pairs` 赋值即可让 else 分支调用任意策略，
**无需改动任何 T5 会 import 的文件**。代价是 JSON 里的 `pairing` 字段会记录
CLI 值 `"capacity_aware"` 而非真实策略名，所以本驱动在写完 JSON 后**回填**该字段
并加上 `pairing_note`，保证产物自洽可审计。

真正把策略并入主代码（加进 `PAIRING_MODES`）留到 T5 结束后再做。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from snn_cuda import pairing2
from snn_cuda.experiments import conserved_ttfs as ct

POLICIES = {
    "signal_only": pairing2.signal_only_pairs,
    "signal_first": pairing2.signal_first_pairs,
}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="配对策略探针（monkeypatch 路由）")
    p.add_argument("--policy", required=True, choices=sorted(POLICIES))
    p.add_argument("--feature_source", default="frozen_lif")
    p.add_argument("--n_hidden", type=int, default=1024)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--dataset", default="mnist")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    # 路由：else 分支 → 本策略
    ct.capacity_aware_pairs = POLICIES[a.policy]

    rc = ct.main([
        "--feature_source", a.feature_source,
        "--n_hidden", str(a.n_hidden),
        "--hidden_train_epochs", "0",
        "--dataset", a.dataset,
        "--center_mode", "none",
        "--vote_mode", "value",
        "--bound", "48",
        "--pairs", "128", "--pairs_min", "128",
        "--epochs", "100",
        "--max_train", "60000", "--max_test", "10000",
        "--val_frac", "0.1",
        "--seed", str(a.seed),
        "--pairing", "capacity_aware",      # 仅作为路由开关，真实策略见下
        "--out", a.out,
    ])
    if rc:
        return rc

    # 回填真实策略名，避免产物自相矛盾
    path = Path(a.out)
    if not path.is_absolute():
        path = Path(ct.__file__).resolve().parents[2] / path
    d = json.loads(path.read_text(encoding="utf-8"))
    d["pairing"] = a.policy
    d["pairing_note"] = ("probe driver: conserved_ttfs.capacity_aware_pairs was monkeypatched to "
                         f"pairing2.{a.policy}_pairs; the CLI value 'capacity_aware' was only a routing switch")
    d["probe_source"] = "tools/run_pairing2_probe.py"
    path.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  已回填 pairing={a.policy} → {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
