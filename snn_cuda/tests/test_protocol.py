"""T2 回归测试：协议隔离与种子解耦（**纯 CPU，不需要 GPU**）。

对应 ``gpt_plan.md`` §3.3.2/§3.3.3 与 P0.3：
``conserved_learn.py`` 原先每轮都计算、打印并保存测试精度，并据此记录 ``best_acc``；
``--seed`` 同时控制隐藏层初始化与训练乱序。本测试把修好之后的**结构**钉死：

* ``train()`` 体内**不得出现**任何测试集标识符（看不见就读不到）；
* ``train()`` 必须要求验证集（没有验证集就不许训练）；
* 批次顺序必须走**独立生成器** ``order_gen``，且只由 ``order_seed`` 播种；
* 训练/验证划分只由 ``split_seed`` 决定；
* 测试评估只允许通过 ``eval_test_once`` 发生，且调用被计数；
* ``eval_test_once`` 每调用一次计数加一，且结果与设备无关。

运行：
    python -m pytest tests/test_protocol.py -q
    python tests/test_protocol.py
"""

from __future__ import annotations

import ast
import pathlib

import torch

import snn_cuda.experiments.conserved_learn as CL

SRC_PATH = pathlib.Path(CL.__file__)
SRC = SRC_PATH.read_text(encoding="utf-8")
TREE = ast.parse(SRC)

_TEST_NAMES = {"xte", "yte", "xtest", "ytest"}


def _func(name: str) -> ast.FunctionDef:
    for node in TREE.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"找不到函数 {name}")


# ---------------------------------------------------------------------------
# 1. train() 结构上看不见测试集
# ---------------------------------------------------------------------------
def test_train_cannot_see_test_set():
    fn = _func("train")
    params = [a.arg for a in fn.args.args]
    assert "Xte" not in params and "yte" not in params, f"train 形参里仍有测试集：{params}"

    idents = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Name):
            idents.add(node.id)
        elif isinstance(node, ast.Attribute):
            idents.add(node.attr)
        elif isinstance(node, ast.arg):
            idents.add(node.arg)
    bad = sorted(i for i in idents if i.lower() in _TEST_NAMES)
    assert not bad, f"train() 体内出现测试集标识符：{bad}"


def test_train_requires_validation_set():
    """没有验证集必须直接报错（选轮只允许依据验证指标）。"""
    class _A:
        pass
    try:
        CL.train(_A(), None, None, None, None, None)
    except ValueError:
        return
    raise AssertionError("train() 在缺少验证集时没有报错")


# ---------------------------------------------------------------------------
# 2. 批次顺序与学生成器解耦
# ---------------------------------------------------------------------------
def test_order_generator_is_decoupled():
    fn = _func("train")
    src = ast.get_source_segment(SRC, fn) or ""
    assert "order_gen" in src, "train() 未使用独立顺序生成器"
    assert "order_gen.manual_seed(int(args.order_seed))" in src, \
        "order_gen 未由 order_seed 播种"
    assert "torch.randperm(n, generator=order_gen" in src, \
        "批次顺序未走 order_gen（可能仍在用全局 RNG）"
    assert "torch.randperm(n, device=dev)" not in src


def test_split_uses_split_seed():
    main_src = ast.get_source_segment(SRC, _func("main")) or ""
    assert "manual_seed(int(args.split_seed))" in main_src, \
        "训练/验证划分未由 split_seed 决定"


def test_four_seeds_registered():
    main_src = ast.get_source_segment(SRC, _func("main")) or ""
    for name in ("hidden_seed", "order_seed", "train_seed", "split_seed"):
        assert name in main_src, f"main 未处理 {name}"
    # hidden_seed 必须映射到 build_cfg 读取的 args.seed
    assert "args.seed = int(args.hidden_seed)" in main_src, \
        "hidden_seed 未映射到 args.seed（隐藏层初始化仍会被 train_seed 影响）"


# ---------------------------------------------------------------------------
# 3. 测试评估唯一入口 + 调用计数
# ---------------------------------------------------------------------------
def test_single_test_eval_entry_point():
    main_src = ast.get_source_segment(SRC, _func("main")) or ""
    assert "eval_test_once(" in main_src, "main 未通过 eval_test_once 评估测试集"
    # train() 内不得**调用** eval_test_once（只看真实 Call 节点，避免被 docstring 文本误伤）
    called = set()
    for node in ast.walk(_func("train")):
        if isinstance(node, ast.Call):
            f = node.func
            called.add(f.id if isinstance(f, ast.Name) else getattr(f, "attr", ""))
    assert "eval_test_once" not in called, "train() 内调用了测试评估入口"


def test_eval_test_once_counts_and_is_device_agnostic():
    CL.reset_test_eval_calls()
    assert CL.TEST_EVAL_CALLS == 0
    g = torch.Generator().manual_seed(0)
    Xte = torch.randint(0, 50, (8, 4), generator=g, dtype=torch.int32)
    yte = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    W = torch.zeros(4, 4, dtype=torch.int32)
    W[0, 0] = -1
    W[1, 1] = -1
    W[2, 2] = -1
    W[3, 3] = -1
    acc1 = CL.eval_test_once(W, Xte, yte)
    assert CL.TEST_EVAL_CALLS == 1, "调用计数没有递增"
    acc2 = CL.eval_test_once(W, Xte, yte)
    assert CL.TEST_EVAL_CALLS == 2
    assert acc1 == acc2, "同一输入两次评估结果不一致"
    assert 0.0 <= acc1 <= 1.0
    CL.reset_test_eval_calls()
    assert CL.TEST_EVAL_CALLS == 0


def test_json_schema_fields_present():
    main_src = ast.get_source_segment(SRC, _func("main")) or ""
    for field in ('"schema_version"', '"git_commit"', '"seeds"', '"protocol"',
                  '"center_mode"', '"m_stats"', '"selected_test_acc"'):
        assert field in main_src, f"JSON schema 缺少字段 {field}"
    # 旧口径字段不得再写入
    for legacy in ('"best_acc"', '"final_acc"'):
        assert legacy not in main_src, f"JSON 仍在写旧协议字段 {legacy}"


# ---------------------------------------------------------------------------
def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  FAIL  {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
