"""Inventory of the baseline comparison runs (read-only).

Collects every recorded result under runs/compare and reports, per method and
dataset: the decision rule (what counts as a correct prediction), the recorded
accuracy, and where the number came from. This is meant to answer "which
baselines actually ran, and are their numbers comparable".
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(r"D:\works\tc_crp\snn_cuda\runs\compare")


def summarize(path: Path) -> str:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        return f"  !! unreadable: {e}"
    if not isinstance(d, dict):
        return "  (not a dict)"
    bits = []
    for k in ("method", "dataset", "seed", "protocol", "metric_kind", "status"):
        if k in d:
            bits.append(f"{k}={d[k]}")
    acc = None
    for k in ("acc", "test_acc", "accuracy", "selected_test_acc", "val_acc"):
        if k in d and isinstance(d[k], (int, float)):
            acc = (k, d[k])
            break
    if acc:
        bits.append(f"{acc[0]}={acc[1]*100:.2f}%" if acc[1] <= 1 else f"{acc[0]}={acc[1]}")
    if "error" in d:
        bits.append("error=" + str(d["error"])[:60])
    return "  " + "  ".join(bits)


def main() -> None:
    files = sorted(p for p in ROOT.rglob("*.json") if "_pcn_logs" not in str(p))
    print(f"{len(files)} result files under runs/compare\n")
    current = None
    for p in files:
        rel = p.relative_to(ROOT)
        head = rel.parts[0]
        if head != current:
            current = head
            print(f"=== {head} ===")
        print(f" {rel.as_posix()}")
        print(summarize(p))


if __name__ == "__main__":
    main()
