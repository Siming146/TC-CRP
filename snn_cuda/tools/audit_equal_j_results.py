"""Read saved equal-J artifacts only; never run a model or allocate CUDA."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "snn_cuda/runs/budget_tracking_v1/equal_j_v1_20260922"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tsha(tensor):
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def audit():
    protocol = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))
    ph = sha(OUT / "protocol.json")
    ledger = json.loads((OUT / "ledger.json").read_text(encoding="utf-8"))
    assert ledger["status"] == "complete", "Stage is not complete"
    assert len(ledger["cells"]) == 30 and len(ledger["test_receipts"]) == 30
    assert all(v["status"] == "complete" for v in ledger["cells"].values())
    assert all(v == "complete" for v in ledger["test_receipts"].values())
    assert ledger["elapsed_window_seconds"] <= protocol["max_wall_seconds"], "Wall-window overrun"
    assert all(sha(ROOT / p) == h for p, h in protocol["source_sha256"].items())
    rows, validation, checked, identities, orders = [], [], [], {}, {}
    for method, dataset, seed in protocol["run_order"]:
        dest = OUT / method / dataset / ("seed_" + str(seed))
        result = json.loads((dest / "result.json").read_text(encoding="utf-8"))
        split = load(dest / "split_ids.pt")
        ti, vi = split["train"], split["validation"]
        assert len(ti) == 53100 and len(vi) == 5900
        assert torch.equal(torch.cat((ti, vi)).sort().values, torch.arange(59000))
        assert tsha(ti) == result["identity"]["train_ids_sha256"]
        assert tsha(vi) == result["identity"]["val_ids_sha256"]
        pair = (dataset, seed)
        identity = (tsha(ti), tsha(vi))
        assert pair not in identities or identities[pair] == identity
        identities[pair] = identity
        current_order = result["order_hashes"]
        if pair in orders:
            common = min(len(orders[pair]), len(current_order))
            assert orders[pair][:common] == current_order[:common]
        if pair not in orders or len(current_order) > len(orders[pair]):
            orders[pair] = current_order
        previous_samples = 0
        for index, j in enumerate(protocol["points"]):
            path = dest / ("budget_" + str(j) + ".pt")
            state = load(path)
            core = state["core"]
            w, memory = core["W"], core["memory"]
            assert state["protocol_sha256"] == ph and core["J"] == j
            assert state["identity"]["method"] == method and state["identity"]["seed"] == seed
            assert w.dtype == torch.int32 and tuple(w.shape) == (10, 784)
            assert not bool(w.long().sum(1).any()) and int(w.abs().max()) <= 10**9
            assert state["samples_seen"] == (state["epoch"] - 1) * 53100 + state["cursor"]
            assert previous_samples <= state["samples_seen"] <= 20 * 53100
            previous_samples = state["samples_seen"]
            assert state["vote_calls"] == (state["epoch"] - 1) * 415 + math.ceil(state["cursor"] / 128)
            assert core["batches_started"] == state["vote_calls"]
            assert 0 <= state["cursor"] <= 53100 and len(state["order_hashes"]) == state["epoch"]
            assert torch.equal(state["perm"].sort().values, torch.arange(53100))
            if method == "A":
                assert memory is None and state["audit_demand"] is None
            else:
                assert memory.dtype == torch.int64 and not bool(memory.sum(1).any())
                expected = state["audit_demand"] - w if method == "H2" else state["audit_demand"]
                assert torch.equal(memory, expected)
            metrics = state["metrics"][index]
            assert len(state["metrics"]) == index + 1
            assert metrics["J"] == j and metrics["weight_sha256"] == tsha(w)
            assert metrics["validation"]["prediction_sha256"] == tsha(state["predictions"])
            assert result["metrics"][index] == metrics
            validation.append(dict(method=method, dataset=dataset, seed=seed, J=j,
                                   accuracy=metrics["validation"]["accuracy"],
                                   samples_seen=state["samples_seen"], epoch=state["epoch"]))
            checked.append({"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)})
        raw = load(dest / "test_predictions.pt")
        predictions, labels = raw["predictions"], raw["labels"]
        test = json.loads((dest / "test.json").read_text(encoding="utf-8"))
        assert len(predictions) == len(labels) == 10000
        assert torch.equal(raw["test_row_ids"], torch.arange(10000))
        assert test["protocol_sha256"] == ph
        assert test["checkpoint_sha256"] == checked[-1]["sha256"]
        meta = next(c["metadata"] for c in protocol["cache_records"] if c["dataset"] == dataset)
        assert tsha(labels) == test["test_label_sha256"] == meta["test_label_sha"]
        assert tsha(predictions) == test["metrics"]["prediction_sha256"]
        accuracy = float((predictions == labels).double().mean())
        assert abs(accuracy - test["metrics"]["accuracy"]) < 1e-12
        assert result["J"] == protocol["points"][-1] and result["test_calls_in_training"] == 0
        rows.append(dict(method=method, dataset=dataset, seed=seed, J=result["J"],
                         test_accuracy=accuracy, samples_seen=result["samples_seen"],
                         epoch=result["metrics"][-1]["epoch"],
                         elapsed_seconds=result["elapsed_seconds"],
                         test_ties=int((predictions == -1).sum())))
    result = dict(passed=True, scope="saved artifacts only; zero new model predictions",
                  audit_script_sha256=sha(Path(__file__)),
                  protocol_sha256=ph, checkpoint_count=len(checked), test_prediction_sets=len(rows),
                  paired_splits=len(identities), elapsed_window_seconds=ledger["elapsed_window_seconds"],
                  all_checkpoints=checked, final_rows=rows, validation_rows=validation)
    (OUT / "artifact_audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def write_report(report):
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    assert summary["complete"]
    rows = report["final_rows"]
    contrasts = summary["primary_contrasts"]
    lines = [
        "# 原始 A/CUM/H2 等 J 确认结果",
        "",
        "日期：2026-09-22。固定协议执行完成；无配置扫描、无最佳轮选择、无额外种子。",
        "",
        f"**30/30 个训练单元完成，90/90 个固定验证点、30/30 次最终测试齐备。"
        f"主终点均为 J=12,748,800；全阶段墙钟 {report['elapsed_window_seconds']:.2f} 秒"
        f"（{report['elapsed_window_seconds']/60:.2f} 分钟），未超过批准的 7200 秒。**",
        "",
        "## 主结果",
        "",
        "以下为官方测试集准确率，五个预先固定的配对种子 101/211/307/401/503。"
        "方法均值后为种子间样本标准差，不是标准误。差值区间采用六项预定比较的 Bonferroni "
        "同时区间；各单项覆盖率 99.1667%，在配对 t 模型下族覆盖率至少 95%。",
        "",
    ]
    memory_successes = 0
    equivalent = []
    for dataset, title in (("mnist", "MNIST"), ("fmnist", "Fashion-MNIST")):
        lines += ["### " + title, ""]
        for method in ("A", "CUM", "H2"):
            values = [r["test_accuracy"] * 100 for r in rows if r["dataset"] == dataset and r["method"] == method]
            lines.append(f"- {method}：{statistics.mean(values):.3f}% ± {statistics.stdev(values):.3f} 个百分点。")
        lines.append("")
        for name in ("CUM-A", "H2-A", "H2-CUM"):
            c = contrasts[dataset + "/" + name]
            lo, hi = c["simultaneous_ci"]
            lines.append(f"- {name}：{100*c['mean']:+.3f} pp，同时区间 [{100*lo:+.3f}, {100*hi:+.3f}] pp。")
            if name != "H2-CUM":
                memory_successes += int(lo > 0)
            else:
                equivalent.append(lo > -.005 and hi < .005)
                if lo > -.005 and hi < .005:
                    lines.append("  该任务满足预设 ±0.5 pp 范围的等效判据；不能外推为所有预算下数学等价。")
                elif hi < .005:
                    lines.append("  可排除平均额外收益达到 0.5 pp；整个区间未落入 ±0.5 pp，不能称等效。")
                elif lo > 0:
                    lines.append("  本协议下存在反馈额外收益的统计证据，摘要的无额外收益表述应修正。")
                else:
                    lines.append("  未检出稳定额外收益，但仍不能排除达到 0.5 pp 的收益；结论为证据不足。")
        lines.append("")
    lines += ["## 对摘要的约束", ""]
    if memory_successes == 4:
        lines.append("两套图像任务上，CUM 与 H2 相对 A 的四个同时区间下界均大于零，"
                     "支持这些固定预算与实验条件下的记忆收益。")
    else:
        lines.append(f"四个记忆相对 A 的对比中，{memory_successes}/4 的同时区间下界大于零。"
                     "不能将未通过的对比一起写成显著提升；应按任务和变体限定。")
    cum_positive = sum(d > 0 for dataset in ("mnist", "fmnist")
                       for d in contrasts[dataset + "/CUM-A"]["paired_differences"])
    lines.append(f"描述性观察：CUM 相对 A 在两任务共 {cum_positive}/10 个种子比较中为正。"
                 "这与“预定同时区间未排除零”可以同时成立；不能事后换检验规则来宣布确认成功。")
    if all(equivalent):
        lines.append("两套图像任务都满足预设 ±0.5 pp 等效范围，支持在该主预算下未见有意义的反馈额外收益；"
                     "这仍不是反馈无效或两种算法等价的证明。")
    lines += [
        "共享外生投票下轨迹改变的机制证据仍沿用既有重放，本轮不把精度比较解释为独立因果识别。"
        "真实 events 实验尚未在本额度内执行，图像确认不能替代事件证据。",
        "",
        "## 完整性与资源核对",
        "",
        "独立 CPU 审计读取 90 个保存的检查点，检查整数权重、行和、权重界、预算终点、"
        "CUM/H2 记忆恒等式、批游标/样本计数和排列。10 组任务—种子的三臂划分相同，"
        "共同遍历轮的批序哈希相同。30 组保存的测试预测重新计数均与原结果一致；没有再次运行模型预测。",
        "",
        "该审计确认保存状态及结果的一致性，不是完整训练轨迹的逐动作重放。"
        "同 J 时样本消耗可以不同，不能将修改次数配平写成全部计算成本配平。",
        "",
    ]
    for dataset, title in (("mnist", "MNIST"), ("fmnist", "Fashion-MNIST")):
        for method in ("A", "CUM", "H2"):
            cells = [r for r in rows if r["dataset"] == dataset and r["method"] == method]
            samples = [r["samples_seen"] for r in cells]
            elapsed = [r["elapsed_seconds"] for r in cells]
            lines.append(f"- {title} / {method}：到达 B 的样本消耗 {min(samples):,}–{max(samples):,}，"
                         f"单元内部耗时 {min(elapsed):.2f}–{max(elapsed):.2f} 秒。")
    lines += [
        "",
        "实际运行环境为既有 WSL Python 3.8.5 / PyTorch 2.4.1+cu121，"
        "RTX 4050 执行 float64 得分，CPU 执行冻结整数更新；未修改核心或旧 runner。"
        "Windows 预检问题发生在正式队列前，详见执行记录；本轮通过 WSL 正常执行。",
        "",
        "五种子区间仅反映本协议中划分/批序的随机变化，依赖配对 t 假设；"
        "官方测试集此前已在历史研究中使用，不能称为从未接触过的外部确认数据。"
        "不因本结果追加种子、变更算法、延长预算或自动启动事件任务。",
        "",
        "## 产物",
        "",
        "- 固定方案：[equal_j_protocol_v1_20260922.md](equal_j_protocol_v1_20260922.md)。",
        "- 授权与实际启动：[equal_j_execution_20260922.md](equal_j_execution_20260922.md)。",
        "- 全部种子、同时区间：snn_cuda/runs/budget_tracking_v1/equal_j_v1_20260922/summary.json。",
        "- 90 个检查点哈希、逐单元精度/样本量/用时：同目录 artifact_audit.json。",
        "- 统计图：同目录 primary_contrasts.png。",
        "",
    ]
    path = ROOT / "docs/budget_tracking_v1/equal_j_results_20260922.md"
    path.write_text("\n".join(lines), encoding="utf-8")


def plot(report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    assert summary["complete"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    fig.subplots_adjust(left=.10, right=.98, bottom=.30, top=.82, wspace=.40)
    for ax, dataset, title in zip(axes, ("mnist", "fmnist"), ("MNIST", "Fashion-MNIST")):
        for ypos, contrast in enumerate(("CUM-A", "H2-A", "H2-CUM")):
            entry = summary["primary_contrasts"][dataset + "/" + contrast]
            mean = entry["mean"] * 100
            lo, hi = [x * 100 for x in entry["simultaneous_ci"]]
            ax.errorbar(mean, ypos, xerr=[[mean - lo], [hi - mean]], fmt="o",
                        color="#154c79", capsize=4, markersize=5)
            ax.scatter([x * 100 for x in entry["paired_differences"]], [ypos + .15] * 5,
                       s=14, color="#777777", alpha=.65)
        ax.axvline(0, color="#666666", lw=.8)
        ax.axvline(.5, color="#999999", ls="--", lw=.8)
        ax.set_yticks([0, 1, 2], ["CUM − A", "H2 − A", "H2 − CUM"])
        ax.set_xlabel("Paired test accuracy difference\n(percentage points)", fontsize=10)
        ax.set_ylabel("Prespecified contrast")
        ax.set_title(title)
        ax.set_ylim(2.45, -.45)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#dddddd", lw=.5)
    fig.suptitle("Equal-J confirmation at J = 12,748,800 (5 paired seeds)", fontsize=12)
    fig.text(.5, .015, "Blue: mean and Bonferroni simultaneous intervals (6 contrasts, family 95%).\n"
             "Gray: individual seed differences. Dashed line: +0.5 pp threshold.\n"
             "Source: equal_j_v1_20260922 fixed-final-J official-test artifacts.",
             ha="center", va="bottom", fontsize=8)
    fig.savefig(OUT / "primary_contrasts.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    report = audit()
    if args.plot:
        plot(report)
    write_report(report)
    print(json.dumps({k: report[k] for k in ("passed", "checkpoint_count", "test_prediction_sets",
                                           "paired_splits", "elapsed_window_seconds")}))
