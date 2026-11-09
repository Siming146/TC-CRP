"""Analysis A, corrected: policy equivalence by the actual DeltaW vector.

Supersedes ``analyze_control_replay_a.py``. Differences from the first version:

* **Equivalence is the action vector.** Two rules producing the same ``DeltaW`` on a
  row are the same policy, regardless of how the pairs are listed. So ``C2`` at
  ``c = k`` is *identical* to ``C0`` (same coordinate sets), and the difference
  statistics count action differences, not pair-list differences.
* **Seeds are hash-derived**, not an ad-hoc linear formula, and every seed actually
  used is recorded.
* **Counters have explicit denominators**: states, evaluations, and states compared
  are counted separately per regime.
* **Full per-state, per-repeat readouts** are stored, not just aggregates.

Imports the unchanged ``control_replay_core`` so the first run's source manifest
still verifies. Pure CPU; no GPU, no new votes, no test set, no training.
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
VOTES = REPO / "snn_cuda/runs/publication_v23/frozen_sequence/fmnist_seed2026_V.pt"
BOUND = 10 ** 9
LEVELS = ("c_k", "c_jstar")
REGIMES = ("j_zero", "j_mid", "j_full")
SEED_TAG = "tc_crp|controlA2"


def seed_v2(t: int, c: int, rep: int) -> int:
    """Hash-derived seed: collision-resistant, order-independent, auditable."""
    key = f"{SEED_TAG}|{t}|{c}|{rep}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % (2 ** 63)


def digest_tensor(tensor) -> str:
    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()[:16]


def regime_of(j: int) -> str:
    if j == 0:
        return "j_zero"
    return "j_full" if j >= core.K_PAIRS else "j_mid"


def pairs_of(rule, m, q_row, order, c):
    if rule == "C0":
        return core.pairs_c0(order, c)
    if rule == "C1":
        return core.pairs_c1(q_row, c)
    if rule == "C2":
        return core.pairs_c2(order, c)
    if rule == "C3":
        return core.pairs_c3(order, c)
    raise ValueError(rule)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=BASE / "posthoc_control_replay_a2_20260920")
    args = parser.parse_args()
    dest = args.out.resolve()
    if dest.parent != BASE.resolve() or not dest.name.startswith("posthoc_") or dest.exists():
        raise RuntimeError("Use a new posthoc_* output directory")
    torch.set_num_threads(2)
    start = time.time()

    pack = torch.load(EVIDENCE, map_location="cpu", weights_only=False)
    q_stream = pack["q_suffix"]["fixed_shared"]
    votes = torch.load(VOTES, map_location="cpu", weights_only=False)["V"]
    batches, rows, dim = q_stream.shape
    assert (batches, rows, dim) == (24, 10, core.D_DIM) and votes.shape == (32, 10, core.D_DIM)
    assert pack["prefix_batches"] == 8
    v_suffix = votes[8:32]

    W = torch.zeros(rows, dim, dtype=torch.int64)
    memory = torch.zeros(rows, dim, dtype=torch.int64)

    def blank():
        return {"states": 0, "evaluations": 0, "pairs": 0, "gain": 0, "projection": 0.0,
                "vote": 0, "direction_correct": 0, "states_compared": 0,
                "evals_delta_differing": 0, "symdiff_moves": 0, "symdiff_median": []}

    totals = {f"{r}|{l}": blank() for r in core.RULES for l in LEVELS}
    regimes = {f"{r}|{l}|{g}": blank() for r in core.RULES for l in LEVELS for g in REGIMES}
    checks = {"identical_state_for_all_rules": True, "no_action_feedback": True,
              "counts_zero_sum_indices_ok": True, "gain_identity_ok": True,
              "c2_action_equals_incumbent_at_c_k": True, "c3_action_equals_c0_at_c_k": True,
              "bound_never_binding": True, "seeds_distinct": True}
    validations = 0
    j_values, per_state = [], []
    seeds_seen, seed_triples = set(), set()
    c1_negative_states = 0
    c1_states_compared = 0

    from snn_cuda.pairing import topk_pairs

    for t in range(batches):
        for c in range(rows):
            m = memory[c] + q_stream[t, c]
            q_row = q_stream[t, c]
            z = q_row.double() / core.Q_FIXED
            v_row = v_suffix[t, c]
            j, order = core.j_star(m)
            j_values.append(j)
            regime = regime_of(j)
            controls = list(topk_pairs(m, W[c].to(torch.int32), BOUND, core.K_PAIRS))
            incumbent = [(int(p), int(n)) for p, n in zip(controls[0].tolist(),
                                                          controls[1].tolist())]
            incumbent_delta = core.row_delta(incumbent)
            c0_delta_at_k = core.row_delta(core.pairs_c0(order, core.K_PAIRS))
            checks["c2_action_equals_incumbent_at_c_k"] &= torch.equal(
                core.row_delta(core.pairs_c2(order, core.K_PAIRS)), incumbent_delta)
            checks["c3_action_equals_c0_at_c_k"] &= torch.equal(
                core.row_delta(core.pairs_c3(order, core.K_PAIRS)), c0_delta_at_k)
            state_digest = digest_tensor(m) + ":" + digest_tensor(W[c])

            state_records = []
            for level in LEVELS:
                c_level = core.K_PAIRS if level == "c_k" else j
                c0_pairs = core.pairs_c0(order, c_level)
                c0_delta = core.row_delta(c0_pairs)
                for rule in core.RULES:
                    repetitions = range(core.N_REPEATS) if rule == "N" else (0,)
                    for rep in repetitions:
                        used_seed = seed_v2(t, c_level, rep) if rule == "N" else None
                        if rule == "N":
                            seeds_seen.add(used_seed)
                            seed_triples.add((t, c_level, rep))
                            pairs = core.pairs_random(c_level, used_seed)
                        else:
                            pairs = pairs_of(rule, m, q_row, order, c_level)
                        core.validate_pairs(pairs, c_level)
                        validations += 1
                        delta = core.row_delta(pairs)
                        gaps = core.pair_gaps(m, pairs)
                        gain = core.tracking_gain(gaps)
                        if len(pairs):
                            checks["gain_identity_ok"] &= (
                                gain == core.tracking_gain_direct(m, pairs))
                        projection = core.demand_projection(z, pairs)
                        vote = core.vote_alignment(v_row, pairs)
                        correct = core.direction_correct(z, pairs)
                        delta_differs = not torch.equal(delta, c0_delta)
                        # symmetric difference of the two action vectors: the number of
                        # coordinates where DeltaW differs (a +1/-1 flip counts once)
                        symdiff = int(torch.ne(delta, c0_delta).sum())

                        for bucket in (totals[f"{rule}|{level}"],
                                       regimes[f"{rule}|{level}|{regime}"]):
                            bucket["states"] += 1 if rep == 0 else 0
                            bucket["evaluations"] += 1
                            bucket["pairs"] += len(pairs)
                            bucket["gain"] += gain
                            bucket["projection"] += projection
                            bucket["vote"] += vote
                            bucket["direction_correct"] += correct
                            if rule != "C0":
                                bucket["states_compared"] += 1
                                bucket["evals_delta_differing"] += int(delta_differs)
                                bucket["symdiff_moves"] += symdiff
                                bucket["symdiff_median"].append(symdiff)
                        if rule == "C1":
                            c1_states_compared += 1
                            c1_negative_states += int(gain < 0)
                        state_records.append({
                            "level": level, "rule": rule, "rep": rep, "c": c_level,
                            "seed": used_seed, "pairs": len(pairs), "gain": gain,
                            "projection": round(projection, 6), "vote": vote,
                            "direction_correct": correct,
                            "delta_digest": digest_tensor(delta),
                            "delta_differs_from_c0": bool(delta_differs),
                            "symdiff_moves": symdiff,
                            "state_digest": digest_tensor(m) + ":" + digest_tensor(W[c]),
                        })
            checks["no_action_feedback"] &= digest_tensor(m) == state_digest.split(":")[0]
            checks["no_action_feedback"] &= digest_tensor(W[c]) == state_digest.split(":")[1]
            checks["identical_state_for_all_rules"] &= (
                len({r["state_digest"] for r in state_records}) == 1)
            per_state.append({"batch": t, "class_row": c, "j_star": j, "regime": regime,
                              "state_digest": state_digest, "readings": state_records})

            canonical = core.pairs_c0(order, core.K_PAIRS)
            delta = core.row_delta(canonical)
            if int((W[c] + delta).abs().max()) > BOUND:
                checks["bound_never_binding"] = False
                raise AssertionError("weight bound would bind in the canonical controller")
            W[c] += delta
            memory[c] = m - core.Q_FIXED * delta

    checks["counts_zero_sum_indices_ok"] = validations > 0
    checks["seeds_distinct"] = (len(seeds_seen) == len(seed_triples)
                                and len(seed_triples) > 0)

    def summarise(key, bucket):
        parts = key.split("|")
        n = max(1, bucket["pairs"])
        compared = max(1, bucket["states_compared"])
        med = sorted(bucket["symdiff_median"])
        return {
            "rule": parts[0], "level": parts[1],
            "regime": parts[2] if len(parts) > 2 else "all",
            "states": bucket["states"], "evaluations": bucket["evaluations"],
            "pairs": bucket["pairs"],
            "gain_per_pair": bucket["gain"] / n,
            "projection_per_pair": bucket["projection"] / n,
            "vote_per_pair": bucket["vote"] / n,
            "direction_correct_fraction": bucket["direction_correct"] / n,
            "states_compared": bucket["states_compared"],
            "evals_with_delta_differing": bucket["evals_delta_differing"],
            "delta_differing_fraction": (bucket["evals_delta_differing"] / compared
                                         if parts[0] != "C0" else 0.0),
            "mean_symdiff_moves_per_comparison": (bucket["symdiff_moves"] / compared
                                                  if parts[0] != "C0" else 0.0),
            "median_symdiff_moves": (med[len(med) // 2] if med else None),
        }

    result = {
        "kind": "analysis A (corrected): same-state single-step factorial, action-vector equivalence",
        "supersedes": "posthoc_control_replay_a_v2_20260920",
        "device": "cpu", "gpu_used": False, "new_training_runs": 0, "new_vote_batches": 0,
        "test_evaluations": 0, "endpoint_accuracy_reported": False,
        "environment": {"python": sys.executable, "torch": torch.__version__,
                        "cuda_available": torch.cuda.is_available()},
        "canonical_controller": "C0 at c=k on the fixed-shared suffix stream",
        "equivalence": "action vector DeltaW on the row (not the pair list)",
        "symdiff_definition": "number of coordinates where the two DeltaW vectors differ", 
        "seed_derivation": f"sha256('{SEED_TAG}|t|c|rep')[:8] mod 2^63",
        "window": {"prefix_batches_used_for_scale_only": 8, "replayed_batches": batches,
                   "states": batches * rows, "dim": dim, "k": core.K_PAIRS,
                   "Q": core.Q_FIXED, "random_repeats": core.N_REPEATS},
        "j_star": {"min": int(min(j_values)), "max": int(max(j_values)),
                   "mean": sum(j_values) / len(j_values),
                   "regimes": {r: sum(1 for j in j_values if regime_of(j) == r) for r in REGIMES}},
        "c1_gain_sign": {"states_compared": c1_states_compared,
                         "states_with_negative_gain": c1_negative_states,
                         "negative_fraction": c1_negative_states / max(1, c1_states_compared)},
        "totals": {k: summarise(k, v) for k, v in totals.items()},
        "by_regime": {k: summarise(k, v) for k, v in regimes.items()},
        "checks": checks, "states": per_state,
        "source_manifest": {str(p.relative_to(REPO)): sha(p) for p in [
            Path(__file__).resolve(), TOOLS / "control_replay_core.py", EVIDENCE, VOTES,
            REPO / "snn_cuda/snn_cuda/pairing.py",
            REPO / "docs/budget_tracking_v1/control_protocol_v2_1_20260920.md"]},
        "elapsed_seconds": time.time() - start,
        "limits": [
            "Single-step mechanical quantities at shared states; no trajectory or endpoint accuracy.",
            "The 32-batch vote stream has been analysed repeatedly and is not independent data.",
            "Open-loop, exogenous votes: no closed-loop feedback and no learning evidence.",
            "Random control N is a demand-free negative control, not a measure of coordinate-information value.",
        ],
    }
    failed = [k for k, v in checks.items() if not v]
    assert not failed, f"corrected analysis A checks failed: {failed}"
    dest.mkdir()
    (dest / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"window": result["window"], "j_star": result["j_star"],
                      "c1_gain_sign": result["c1_gain_sign"], "checks": checks}, indent=2))
    for key in ("C0|c_jstar", "C1|c_jstar", "C2|c_jstar", "C3|c_jstar", "N|c_jstar"):
        p = result["totals"][key]
        print(f"{key:11s} pairs={p['pairs']:7d} gain/p={p['gain_per_pair']:15.4g} "
              f"proj/p={p['projection_per_pair']:8.4f} vote/p={p['vote_per_pair']:9.1f} "
              f"dir={p['direction_correct_fraction']:.4f} "
              f"dDelta={p['evals_with_delta_differing']:5d}/{p['states_compared']:5d} "
              f"symdiff/pair={p['mean_symdiff_moves_per_comparison']:7.1f}")
    print("Saved", dest)


if __name__ == "__main__":
    main()
