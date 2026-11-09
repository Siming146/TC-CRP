"""Analysis A: same-state single-step factorial on the fixed-shared demand stream.

A canonical controller (C0 at c=k) walks the 24 frozen suffix batches and defines
every shared state; each candidate rule is only *sampled* at those states and never
feeds back. Pure CPU, no GPU, no new votes, no test evaluation, no training.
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
from control_replay_core import (D_DIM, K_PAIRS, N_REPEATS, Q_FIXED, RULES,  # noqa: E402
                                 j_star, pair_gaps, pair_list_digest, pairs_c0, pairs_c1,
                                 pairs_c2, pairs_c3, pairs_random, random_seed, row_delta,
                                 stable_order, tracking_gain, tracking_gain_direct,
                                 validate_pairs, demand_projection, direction_correct,
                                 vote_alignment)

EVIDENCE = BASE / "posthoc_fixed_shared_scale_20260920/demand_evidence.pt"
VOTES = REPO / "snn_cuda/runs/publication_v23/frozen_sequence/fmnist_seed2026_V.pt"
BOUND = 10 ** 9
LEVELS = ("c_k", "c_jstar")
REGIMES = ("j_zero", "j_mid", "j_full")


def regime_of(j: int) -> str:
    if j == 0:
        return "j_zero"
    return "j_full" if j >= K_PAIRS else "j_mid"


def digest(tensor) -> str:
    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()[:16]


def rule_pairs(rule, m, q_row, order, c, orderq):
    if rule == "C0":
        return pairs_c0(order, c)
    if rule == "C1":
        return pairs_c1(q_row, c)
    if rule == "C2":
        return pairs_c2(order, c)
    if rule == "C3":
        return pairs_c3(order, c)
    raise ValueError(rule)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=BASE / "posthoc_control_replay_a_20260920")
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
    assert (batches, rows, dim) == (24, 10, D_DIM) and votes.shape == (32, 10, D_DIM)
    assert pack["prefix_batches"] == 8
    v_suffix = votes[8:32]
    assert v_suffix.shape == q_stream.shape

    W = torch.zeros(rows, dim, dtype=torch.int64)
    memory = torch.zeros(rows, dim, dtype=torch.int64)
    def blank():
        return {"pairs": 0, "gain": 0, "projection": 0.0, "vote": 0,
                "direction_correct": 0, "evaluations": 0, "states": 0,
                "differs_from_c0_states": 0, "symdiff_pairs": 0}

    accum = {f"{rule}|{level}": blank() for rule in RULES for level in LEVELS}
    by_regime = {f"{rule}|{level}|{regime}": blank()
                 for rule in RULES for level in LEVELS for regime in REGIMES}
    checks = {"identical_state_for_all_rules": True, "no_action_feedback": True,
              "counts_zero_sum_indices_ok": True, "gain_identity_ok": True,
              "c2_at_full_quota_matches_incumbent": True, "c3_at_full_quota_equals_c0": True,
              "bound_never_binding": True}
    j_values, per_state, validations = [], [], 0

    from snn_cuda.pairing import topk_pairs

    for t in range(batches):
        for c in range(rows):
            m = memory[c] + q_stream[t, c]
            q_row = q_stream[t, c]
            z = q_row.double() / Q_FIXED
            v_row = v_suffix[t, c]
            j, order = j_star(m)
            orderq = stable_order(q_row)
            j_values.append(j)
            state_digest = digest(m) + ":" + digest(W[c])
            controls = list(topk_pairs(m, W[c].to(torch.int32), BOUND, K_PAIRS))
            reference_pairs = [(int(p), int(n)) for p, n in zip(controls[0].tolist(),
                                                                controls[1].tolist())]
            c2_matches = (pair_list_digest(pairs_c2(order, K_PAIRS))
                          == pair_list_digest(reference_pairs))
            checks["c2_at_full_quota_matches_incumbent"] &= c2_matches
            checks["c3_at_full_quota_equals_c0"] &= (
                pair_list_digest(pairs_c3(order, K_PAIRS))
                == pair_list_digest(pairs_c0(order, K_PAIRS)))

            state_rows = []
            for level in LEVELS:
                c_level = K_PAIRS if level == "c_k" else j
                c0_pairs = pairs_c0(order, c_level)
                for rule in RULES:
                    repetitions = range(N_REPEATS) if rule == "N" else (0,)
                    for rep in repetitions:
                        if rule == "N":
                            pairs = pairs_random(c_level, random_seed(t, c_level, rep))
                        else:
                            pairs = rule_pairs(rule, m, q_row, order, c_level, orderq)
                        validate_pairs(pairs, c_level)
                        validations += 1
                        gaps = pair_gaps(m, pairs)
                        gain = tracking_gain(gaps)
                        for bucket in (accum[f"{rule}|{level}"],
                                       by_regime[f"{rule}|{level}|{regime_of(j)}"]):
                            bucket["pairs"] += len(pairs)
                            bucket["gain"] += gain
                            bucket["projection"] += demand_projection(z, pairs)
                            bucket["vote"] += vote_alignment(v_row, pairs)
                            bucket["direction_correct"] += direction_correct(z, pairs)
                            bucket["evaluations"] += 1
                        bucket = accum[f"{rule}|{level}"]
                        if rep == 0:
                            bucket["states"] += 1
                            if rule != "C0":
                                if pair_list_digest(pairs) != pair_list_digest(c0_pairs):
                                    bucket["differs_from_c0_states"] += 1
                                bucket["symdiff_pairs"] += len(
                                    set(pairs) ^ set(c0_pairs))
                            if len(pairs):
                                checks["gain_identity_ok"] &= (
                                    gain == tracking_gain_direct(m, pairs))
                        state_rows.append({"level": level, "rule": rule, "rep": rep,
                                           "pairs": len(pairs), "gain": gain,
                                           "digest": digest(m) + ":" + digest(W[c])})
            # no feedback: the canonical state must be untouched by the rule sweep
            checks["no_action_feedback"] &= digest(m) == state_digest.split(":")[0]
            checks["no_action_feedback"] &= digest(W[c]) == state_digest.split(":")[1]
            checks["identical_state_for_all_rules"] &= len({r["digest"] for r in state_rows}) == 1
            per_state.append({"batch": t, "class_row": c, "j_star": j,
                              "state_digest": state_digest,
                              "c2_matches_incumbent": bool(c2_matches)})

            canonical = pairs_c0(order, K_PAIRS)
            delta = row_delta(canonical)
            if int((W[c] + delta).abs().max()) > BOUND:
                checks["bound_never_binding"] = False
                raise AssertionError("weight bound would bind in the canonical controller")
            W[c] += delta
            memory[c] = m - Q_FIXED * delta

    checks["counts_zero_sum_indices_ok"] = validations > 0
    def summarise(key, bucket):
        parts = key.split("|")
        n = max(1, bucket["pairs"])
        return {
            "rule": parts[0], "level": parts[1],
            "regime": parts[2] if len(parts) > 2 else "all",
            "states": bucket["states"], "evaluations": bucket["evaluations"],
            "pairs": bucket["pairs"],
            "gain_per_pair": bucket["gain"] / n,
            "gain_total": bucket["gain"],
            "projection_per_pair": bucket["projection"] / n,
            "vote_per_pair": bucket["vote"] / n,
            "direction_correct_fraction": bucket["direction_correct"] / n,
            "states_differing_from_c0": bucket["differs_from_c0_states"],
            "mean_symdiff_pairs": (bucket["symdiff_pairs"] / max(1, bucket["states"] - 1)
                                   if parts[0] != "C0" else 0.0),
        }

    pooled = {key: summarise(key, bucket) for key, bucket in accum.items()}
    regime_pooled = {key: summarise(key, bucket) for key, bucket in by_regime.items()}
    result = {
        "kind": "analysis A: same-state single-step factorial on fixed-shared demand",
        "device": "cpu", "gpu_used": False, "new_training_runs": 0, "new_vote_batches": 0,
        "test_evaluations": 0, "endpoint_accuracy_reported": False,
        "environment": {"python": sys.executable, "torch": torch.__version__,
                        "cuda_available": torch.cuda.is_available()},
        "canonical_controller": "C0 at c=k on the fixed-shared suffix stream",
        "window": {"prefix_batches_used_for_scale_only": 8, "replayed_batches": batches,
                   "states": batches * rows, "dim": dim, "k": K_PAIRS, "Q": Q_FIXED,
                   "random_repeats": N_REPEATS},
        "j_star": {"min": int(min(j_values)), "max": int(max(j_values)),
                   "mean": sum(j_values) / len(j_values),
                   "states_with_j_zero": int(sum(1 for j in j_values if j == 0)),
                   "states_with_j_full": int(sum(1 for j in j_values if j >= K_PAIRS)),
                   "regimes": {r: int(sum(1 for j in j_values if regime_of(j) == r))
                               for r in REGIMES}},
        "pooled": pooled, "by_regime": regime_pooled, "checks": checks, "states": per_state,
        "source_manifest": {str(p.relative_to(REPO)): sha(p) for p in [
            Path(__file__).resolve(), TOOLS / "control_replay_core.py",
            EVIDENCE, VOTES, REPO / "snn_cuda/snn_cuda/pairing.py",
            REPO / "docs/budget_tracking_v1/control_protocol_v2_1_20260920.md"]},
        "elapsed_seconds": time.time() - start,
        "limits": [
            "Single-step mechanical quantities at shared states; no trajectory, no endpoint accuracy.",
            "The 32-batch vote stream has been analysed repeatedly and is not independent confirmation data.",
            "Open-loop only; no closed-loop feedback and no learning evidence.",
            "Random control N is a demand-free negative control, not a measure of coordinate-information value.",
        ],
    }
    failed = [k for k, v in checks.items() if not v]
    assert not failed, f"analysis A checks failed: {failed}"
    dest.mkdir()
    (dest / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"window": result["window"], "j_star": result["j_star"],
                      "checks": checks}, indent=2))
    for key in ("C0|c_k", "C0|c_jstar", "C1|c_jstar", "C2|c_jstar", "C3|c_jstar", "N|c_jstar"):
        p = pooled[key]
        print(f"{key:12s} pairs={p['pairs']:7d} gain/pair={p['gain_per_pair']:16.1f} "
              f"proj/pair={p['projection_per_pair']:8.4f} vote/pair={p['vote_per_pair']:10.1f} "
              f"dircorrect={p['direction_correct_fraction']:.4f} diff_states={p['states_differing_from_c0']}")
    print("\nby regime (level c_jstar):")
    for regime in REGIMES:
        row = [f"{regime:7s}"]
        for rule in RULES:
            p = regime_pooled[f"{rule}|c_jstar|{regime}"]
            row.append(f"{rule}:{p['pairs']:6d}p g/p={p['gain_per_pair']:15.1f} "
                       f"proj/p={p['projection_per_pair']:7.4f}")
        print("  " + "  ".join(row))
    print("Saved", dest)


if __name__ == "__main__":
    main()
