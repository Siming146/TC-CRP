"""Analysis B: exogenous-vote policy replay (each policy rolls its own W and residual).

Frozen policy arms (decided from the corrected analysis A, before this run):

    arm  count      ordering              rationale
    R    c = k      accumulated residual  incumbent reference (C0 at c=k)
    A    c = j*     accumulated residual  adaptive quota rule (C0 at c=j*)
    Q    c = k      current-batch demand  the only substantively different coordinate
                                          rule found by A (dW differs in 132/240 states)
    QA   c = j*     current-batch demand  fourth cell of the 2x2

C2 / C3 are excluded: with action-vector equivalence they differ from C0 in only
26/240 states and by <= 4.2 coordinates on average, so they are not distinct policies.

Every arm keeps its own W and residual m; V is exogenous and fixed, so m, ordering
and j* diverge across arms (that is the point of analysis B). Only the 24 fixed-shared
suffix batches are replayed, after the 8-batch prefix that sets the scale. Accuracy is
reported as EXOGENOUS-VOTE OPEN-LOOP REPLAY, not as a training result.

Pure CPU; no GPU, no new votes, no test set, no training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

REPO = Path(__file__).resolve().parents[2]
TOOLS = Path(__file__).resolve().parent
BASE = REPO / "snn_cuda/runs/budget_tracking_v1"
sys.path.insert(0, str(REPO / "snn_cuda"))
sys.path.insert(0, str(TOOLS))

from analyze_demand_execution import sha  # noqa: E402
import control_replay_core as core  # noqa: E402

EVIDENCE = BASE / "posthoc_fixed_shared_scale_20260920/demand_evidence.pt"
CACHE = REPO / "snn_cuda/runs/publication_v22/features/fmnist_n60000_a4e295e95a7bb8af.pt"
BOUND = 10 ** 9
SPLIT_SEED = 2026
VAL_ROWS = 5900
BATCH = 128
ARMS = {"R": ("c_k", "m"), "A": ("c_jstar", "m"), "Q": ("c_k", "q"), "QA": ("c_jstar", "q")}
J_TARGETS_SOURCE = "R"


def digest(tensor) -> str:
    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()[:16]


def accuracy(torch, W, X, y):
    with torch.no_grad():
        scores = X.double() @ W.double().t()
        best = scores.max(1).values
        unique = scores.eq(best[:, None]).sum(1).eq(1)
        pred = scores.argmax(1)
        pred[~unique] = -1
        return float(pred.eq(y).double().mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BASE / "posthoc_control_replay_b_20260920")
    args = parser.parse_args()
    dest = args.out.resolve()
    if dest.parent != BASE.resolve() or not dest.name.startswith("posthoc_") or dest.exists():
        raise RuntimeError("Use a new posthoc_* output directory")
    torch.set_num_threads(2)
    start = time.time()

    q_stream = torch.load(EVIDENCE, map_location="cpu", weights_only=False)["q_suffix"]["fixed_shared"]
    batches, rows, dim = q_stream.shape
    cache = torch.load(CACHE, map_location="cpu", weights_only=False)
    features, labels = cache["f_all"], cache["y_all"].long()
    generator = torch.Generator().manual_seed(SPLIT_SEED)
    permutation = torch.randperm(len(labels), generator=generator)
    val_ids = permutation[:VAL_ROWS]
    X_val, y_val = features[val_ids], labels[val_ids]
    assert (batches, rows, dim) == (24, 10, core.D_DIM)

    state = {arm: {"W": torch.zeros(rows, dim, dtype=torch.int64),
                   "m": torch.zeros(rows, dim, dtype=torch.int64), "J": 0}
             for arm in ARMS}
    checkpoints = {arm: [] for arm in ARMS}
    raw_j = {arm: [] for arm in ARMS}
    checks = {"bound_never_binding": True, "zero_sum_ok": True, "j_star_prefix_ok": True}
    validations = 0

    # Equal-J targets are fixed in advance from the reference arm's J at selected
    # batch indices; each arm stops at its own first complete-pair boundary reaching them.
    targets = [None] * 4
    crossings = {arm: [] for arm in ARMS}

    for t in range(batches):
        samples_seen = (t + 1) * BATCH
        if t in (5, 11, 17, 23):
            targets[(5, 11, 17, 23).index(t)] = state[J_TARGETS_SOURCE]["J"]
        for c in range(rows):
            q_row = q_stream[t, c]
            z = q_row.double() / core.Q_FIXED
            for arm, (level, order_by) in ARMS.items():
                st = state[arm]
                m = st["m"][c] + q_row
                j, order = core.j_star(m)
                if not 0 <= j <= core.K_PAIRS:
                    checks["j_star_prefix_ok"] = False
                c_level = core.K_PAIRS if level == "c_k" else j
                pairs = (core.pairs_c1(q_row, c_level) if order_by == "q"
                         else core.pairs_c0(order, c_level))
                core.validate_pairs(pairs, c_level)
                validations += 1
                gaps = core.pair_gaps(m, pairs)
                delta = core.row_delta(pairs)
                if int(delta.sum()) != 0:
                    checks["zero_sum_ok"] = False
                if int((st["W"][c] + delta).abs().max()) > BOUND:
                    checks["bound_never_binding"] = False
                    raise AssertionError("weight bound would bind")
                st["W"][c] += delta
                st["m"][c] = m - core.Q_FIXED * delta
                st["J"] += 2 * c_level
                for index, target in enumerate(targets):
                    if target is None or any(x["target_index"] == index for x in crossings[arm]):
                        continue
                    if st["J"] >= target:
                        crossings[arm].append({
                            "target_index": index, "target_J": target, "batch": t,
                            "class_row": c, "samples_seen": samples_seen,
                            "actual_J": st["J"], "delta_J": st["J"] - target,
                            "open_loop_replay_accuracy": accuracy(torch, st["W"], X_val, y_val)})
                raw_j[arm].append({"batch": t, "class_row": c, "level": level,
                                   "order_by": order_by, "c": c_level, "J": st["J"],
                                   "samples_seen": samples_seen,
                                   "gain": core.tracking_gain(gaps),
                                   "projection": core.demand_projection(z, pairs),
                                   "delta_digest": digest(delta)})
        for arm in ARMS:
            checkpoints[arm].append({"batch": t, "samples_seen": samples_seen,
                                     "J": state[arm]["J"],
                                     "W_digest": digest(state[arm]["W"]),
                                     "open_loop_replay_accuracy": accuracy(
                                         torch, state[arm]["W"], X_val, y_val)})
    full_j = {arm: state[arm]["J"] for arm in ARMS}

    equal_j_points = []
    for index, target in enumerate(targets):
        row = {"target_index": index, "target_J": target, "arms": {}}
        for arm in ARMS:
            found = next((x for x in crossings[arm] if x["target_index"] == index), None)
            row["arms"][arm] = ({"batch": found["batch"], "class_row": found["class_row"],
                                 "samples_seen": found["samples_seen"],
                                 "actual_J": found["actual_J"], "delta_J": found["delta_J"],
                                 "open_loop_replay_accuracy": found["open_loop_replay_accuracy"]}
                                if found else None)
        present = [v["actual_J"] for v in row["arms"].values() if v]
        row["exact_match"] = len(set(present)) == 1 and len(present) == len(ARMS)
        equal_j_points.append(row)

    result = {
        "kind": "analysis B: exogenous-vote policy replay (open-loop)",
        "device": "cpu", "gpu_used": False, "new_training_runs": 0, "new_vote_batches": 0,
        "test_evaluations": 0,
        "accuracy_label": "exogenous-vote open-loop replay accuracy; NOT a training result",
        "frozen_arms": {arm: {"count": level, "ordering": order_by} for arm, (level, order_by) in ARMS.items()},
        "arms_excluded": {"C2": "action-identical to C0 in 214/240 states, mean 2.1 coord difference",
                          "C3": "action-identical to C0 in 214/240 states, mean 4.2 coord difference"},
        "window": {"prefix_batches_used_for_scale_only": 8, "replayed_batches": batches,
                   "dataset": "fmnist", "split_seed": SPLIT_SEED, "val_rows": VAL_ROWS,
                   "dim": dim, "k": core.K_PAIRS, "Q": core.Q_FIXED},
        "final_J": full_j,
        "batches": checkpoints,
        "equal_samples_comparison": "by construction: all arms see the same batches in the same order",
        "equal_J_points": equal_j_points,
        "checks": checks,
        "source_manifest": {str(p.relative_to(REPO)): sha(p) for p in [
            Path(__file__).resolve(), TOOLS / "control_replay_core.py", EVIDENCE, CACHE,
            REPO / "snn_cuda/snn_cuda/pairing.py",
            REPO / "docs/budget_tracking_v1/control_replay_a2_results_20260920.md"]},
        "elapsed_seconds": time.time() - start,
        "limits": [
            "Open-loop with exogenous votes: m, ordering and j* diverge, so a difference is a whole-policy difference.",
            "V is frozen, so this is NOT training and NOT learning evidence.",
            "Equal-sample points are exact by construction; equal-J points are exact only when actual_J coincide.",
            "Single dataset (fmnist) and a single 32-batch stream; not independent confirmation data.",
        ],
    }
    failed = [k for k, v in checks.items() if not v]
    assert not failed, f"analysis B checks failed: {failed}"
    dest.mkdir()
    (dest / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print("final J:", json.dumps(full_j))
    for arm in ARMS:
        accs = [b["open_loop_replay_accuracy"] for b in checkpoints[arm]]
        print(f"{arm:3s} J={full_j[arm]:8d} acc first/last = {accs[0]:.4f} / {accs[-1]:.4f} "
              f"min={min(accs):.4f} max={max(accs):.4f}")
    print("\nequal-J points (target from arm R):")
    for row in equal_j_points:
        parts = [f"{a}: J={v['actual_J']} dJ={v['delta_J']:+d} n={v['samples_seen']} "
                 f"acc={v['open_loop_replay_accuracy']:.4f}" for a, v in row["arms"].items() if v]
        print(f"  target {row['target_J']:8d} exact={row['exact_match']} | " + " | ".join(parts))
    print("Saved", dest)


if __name__ == "__main__":
    main()
