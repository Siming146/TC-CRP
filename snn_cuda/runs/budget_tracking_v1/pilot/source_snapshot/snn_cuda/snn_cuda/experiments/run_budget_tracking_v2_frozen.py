"""V2.5 BT2：在已有冻结投票序列上重放 H2 / S-H2 / S-CUM（+ S-A / A 诊断）。

只读使用 ``snn_cuda/runs/publication_v23/frozen_sequence/{mnist,fmnist}_seed2026_V.pt``，
不重新采样、不训练、不用测试集、不写 GPU。产物写入
``snn_cuda/runs/budget_tracking_v1/frozen_sequence/``。

用法::

    python -m snn_cuda.experiments.run_budget_tracking_v2_frozen --mode replay
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import torch

from snn_cuda.budget_tracking import (
    Q_FIXED,
    apply_S,
    calibrate_q,
    calibrate_q_batch,
    z_from_q,
)
from snn_cuda.experiments.run_publication_v22 import (
    apply_A,
    apply_H2,
    empty_budget,
    h1_update_from_V,
)
from snn_cuda.pairing import apply_pairs, topk_pairs

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "snn_cuda" / "runs" / "publication_v23" / "frozen_sequence"
OUT_ROOT = REPO_ROOT / "snn_cuda" / "runs" / "budget_tracking_v1"
K, BOUND = 128, 10 ** 9
EXPECTED = {
    "mnist": "b9730339c565ebd8a5ad406f83922d38e1241c57d4ee19c8050e7426343e2540",
    "fmnist": "6557217cdc88d0cbb25cd9dd5126b5b6fb794d9bad60936c1fbe98395c2f74b4",
}


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
                    encoding="utf-8")


def sha256_of_tensor(t: torch.Tensor) -> str:
    return hashlib.sha256(t.contiguous().cpu().numpy().tobytes()).hexdigest()


def _row_gap(v: torch.Tensor, k: int):
    """行内第 k 大与第 k+1 大的间隙（排序边界处的最小间隙的近似）。"""
    srt, _ = torch.sort(v.to(torch.float64), descending=True)
    if srt.numel() <= k:
        return None
    return float((srt[k - 1] - srt[k]).item())


def replay_one(dataset: str, Vs: torch.Tensor) -> dict:
    n_batch, n_out, d = Vs.shape
    # 各方法的状态
    W = {m: torch.zeros((n_out, d), dtype=torch.int32) for m in
         ("A", "H2", "S-A", "S-CUM", "S-H2")}
    mem = {m: torch.zeros((n_out, d), dtype=torch.int64) for m in
           ("A", "H2", "S-A", "S-CUM", "S-H2")}
    seen = {m: torch.zeros((n_out, d), dtype=torch.int64) for m in
            ("H2", "S-A", "S-CUM", "S-H2")}

    steps = []
    aggr = {m: dict(pairs=0, dropped=0, rank_diff_vs_V=0, q_l1=0, q_max=0,
                    u_l1=0, u_max=0, active_rows=0, updates=0) for m in W}
    for t in range(n_batch):
        V = Vs[t]
        U = h1_update_from_V(V)
        active = (V != 0).any(dim=1).nonzero(as_tuple=False).view(-1)
        q = calibrate_q_batch(U, K)
        for m in seen:
            seen[m] = seen[m] + (U if m == "H2" else q)
        rec = {"t": t, "n_active_rows": int(active.numel()),
               "U_l1": int(U.abs().sum().item()),
               "U_max": int(U.abs().max().item()),
               "q_l1": int(q.abs().sum().item()),
               "q_max": int(q.abs().max().item()),
               "min_row_gap_q": None, "min_row_gap_U": None}
        gaps_q, gaps_u = [], []
        for c in active.tolist():
            gq = _row_gap(q[c], K)
            gu = _row_gap(U[c], K)
            if gq is not None:
                gaps_q.append(gq)
            if gu is not None:
                gaps_u.append(gu)
        if gaps_q:
            rec["min_row_gap_q"] = min(gaps_q)
        if gaps_u:
            rec["min_row_gap_U"] = min(gaps_u)
        # A / H2 使用原实现；S-* 使用候选实现
        bA = apply_A(W["A"], V, K, BOUND)
        bH = apply_H2(W["H2"], mem["H2"], V, K, BOUND)
        bSA = apply_S("S-A", W["S-A"], mem["S-A"], V, K, BOUND)
        bSC = apply_S("S-CUM", W["S-CUM"], mem["S-CUM"], V, K, BOUND)
        bSH = apply_S("S-H2", W["S-H2"], mem["S-H2"], V, K, BOUND)
        for m, b in (("A", bA), ("H2", bH), ("S-A", bSA), ("S-CUM", bSC), ("S-H2", bSH)):
            aggr[m]["pairs"] += int(b.get("n_pairs_ok", 0))
            aggr[m]["dropped"] += int(b.get("n_pairs_dropped_by_bound", 0))
            aggr[m]["rank_diff_vs_V"] += int(b.get("n_rows_rank_diff_V", 0))
            aggr[m]["updates"] += int(b.get("final_update_l1", 0))
            aggr[m]["active_rows"] += int(b.get("n_active_rows", 0))
        for m, b in (("S-A", bSA), ("S-CUM", bSC), ("S-H2", bSH)):
            aggr[m]["q_l1"] += int(b.get("q_l1", 0))
            aggr[m]["q_max"] = max(aggr[m]["q_max"], int(b.get("q_max_abs", 0)))
        aggr["H2"]["u_l1"] += int(U.abs().sum().item())
        aggr["H2"]["u_max"] = max(aggr["H2"]["u_max"], int(U.abs().max().item()))

        # 跟踪偏差（按各行自身活跃步数计）
        dev = {}
        for m in ("H2", "S-CUM", "S-H2"):
            if m == "H2":
                r = seen[m].to(torch.float64) - W[m].to(torch.float64)
            else:
                r = seen[m].to(torch.float64) / Q_FIXED - W[m].to(torch.float64)
            dev[m] = float(r.norm().item())
        rec.update({
            "pairs_A": int(bA["n_pairs_ok"]),
            "pairs_H2": int(bH["n_pairs_ok"]),
            "pairs_SA": int(bSA["n_pairs_ok"]),
            "pairs_SCUM": int(bSC["n_pairs_ok"]),
            "pairs_SH2": int(bSH["n_pairs_ok"]),
            "dev_H2": dev["H2"], "dev_SCUM": dev["S-CUM"], "dev_SH2": dev["S-H2"],
            "mem_l1_H2": int(mem["H2"].abs().sum().item()),
            "mem_l1_SCUM": int(mem["S-CUM"].abs().sum().item()),
            "mem_l1_SH2": int(mem["S-H2"].abs().sum().item()),
            "W_l1_diff_SH2_H2": int((W["S-H2"].to(torch.int64) - W["H2"].to(torch.int64))
                                    .abs().sum().item()),
            "W_l1_diff_SH2_SCUM": int((W["S-H2"].to(torch.int64) - W["S-CUM"].to(torch.int64))
                                      .abs().sum().item()),
            "W_l1_diff_SA_A": int((W["S-A"].to(torch.int64) - W["A"].to(torch.int64))
                                  .abs().sum().item()),
        })
        steps.append(rec)

    n_active_steps = sum(s["n_active_rows"] for s in steps)
    summary = {
        "dataset": dataset,
        "n_batches": n_batch,
        "n_active_row_steps": n_active_steps,
        "aggr": aggr,
        "demand_capacity_ratio_q": (sum(s["q_l1"] for s in steps)
                                    / (2 * K * Q_FIXED * max(n_active_steps, 1))),
        "demand_capacity_ratio_U": (sum(s["U_l1"] for s in steps)
                                    / (2 * K * max(n_active_steps, 1))),
        "final_dev_l2_H2": steps[-1]["dev_H2"],
        "final_dev_l2_SCUM": steps[-1]["dev_SCUM"],
        "final_dev_l2_SH2": steps[-1]["dev_SH2"],
        "sqrt_2kn_bound": float((2 * K * n_active_steps) ** 0.5),
        "W_rowsum_max_abs_SH2": int(W["S-H2"].to(torch.int64).sum(1).abs().max().item()),
        "W_max_abs_SH2": int(W["S-H2"].to(torch.int64).abs().max().item()),
        "W_max_abs_H2": int(W["H2"].to(torch.int64).abs().max().item()),
        "steps": steps,
    }
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="V2.5 BT2 冻结投票重放")
    ap.add_argument("--mode", default="replay", choices=["replay"])
    ap.add_argument("--out", default=str(OUT_ROOT / "frozen_sequence"))
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    results = {}
    t0 = time.time()
    for dataset in ("mnist", "fmnist"):
        path = SRC_ROOT / f"{dataset}_seed2026_V.pt"
        pack = torch.load(path, map_location="cpu", weights_only=False)
        V = pack["V"].to(torch.int64)
        vhash = sha256_of_tensor(V)
        expected = EXPECTED[dataset]
        assert vhash == expected, f"{dataset} V hash mismatch: {vhash} != {expected}"
        assert vhash == pack.get("sha256"), "file-internal hash mismatch"
        summary = replay_one(dataset, V)
        summary["V_sha256"] = vhash
        summary["source_file"] = str(path.relative_to(REPO_ROOT))
        results[dataset] = summary
        write_json(out / f"{dataset}_replay.json", summary)
        print(f"[BT2] {dataset}: dev_H2={summary['final_dev_l2_H2']:.1f} "
              f"dev_SH2={summary['final_dev_l2_SH2']:.1f} "
              f"dev_SCUM={summary['final_dev_l2_SCUM']:.1f} "
              f"ratio_q={summary['demand_capacity_ratio_q']:.3f}", flush=True)

    payload = {
        "stage": "BT2",
        "plan_version": "gpt_plan.md-2026-09-18-V2.5",
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": "cpu",
        "gpu_used": False,
        "python": sys.version,
        "torch": torch.__version__,
        "platform": platform.platform(),
        "source_files": {d: results[d]["source_file"] for d in results},
        "V_sha256": {d: results[d]["V_sha256"] for d in results},
        "elapsed_seconds": round(time.time() - t0, 3),
        "datasets": results,
    }
    write_json(out / "summary.json", payload)
    print(json.dumps({"datasets": list(results)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
