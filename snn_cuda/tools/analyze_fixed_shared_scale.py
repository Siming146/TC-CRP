"""Locked, CPU-only demand arithmetic on an existing external vote sequence."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch

from analyze_calibration_geometry import cosine, tensor_sha
from analyze_demand_execution import BASE, REPO, sha
from shared_scale_core import calibrate_fixed_shared, reference_from_prefix, Q_FIXED
from snn_cuda.budget_tracking import calibrate_q_batch

PREFIX = 8
K = 128


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BASE / "posthoc_fixed_shared_scale_20260920")
    args = parser.parse_args()
    dest = args.out.resolve()
    if dest.parent != BASE.resolve() or not dest.name.startswith("posthoc_") or dest.exists():
        raise RuntimeError("Use a new posthoc_* output directory")
    torch.set_num_threads(2)
    start = time.time()
    paths = [REPO / "snn_cuda/runs/publication_v23/frozen_sequence/fmnist_seed2026_V.pt",
             REPO / "snn_cuda/runs/publication_v23/frozen_sequence/fmnist_seed2026.json",
             REPO / "docs/budget_tracking_v1/fixed_shared_scale_protocol_20260920.md",
             Path(__file__).resolve(), Path(__file__).resolve().with_name("shared_scale_core.py"),
             Path(__file__).resolve().with_name("analyze_calibration_geometry.py"),
             Path(__file__).resolve().with_name("analyze_demand_execution.py"),
             REPO / "snn_cuda/snn_cuda/budget_tracking.py"]
    inputs = {str(p.relative_to(REPO)): sha(p) for p in paths}
    pack = torch.load(paths[0], map_location="cpu", weights_only=False)
    meta = json.loads(paths[1].read_text())
    votes = pack["V"]
    assert tensor_sha(votes) == pack["sha256"] == meta["V_sequence_sha256"]
    assert votes.shape == (32, 10, 784)
    u = 784 * votes - votes.sum(2, keepdim=True)
    reference = reference_from_prefix(u[:PREFIX], K)
    streams = {"row_normalized": [], "batch_shared": [], "fixed_shared": []}
    continuous_fixed, denominators, rows = [], [], []
    for t in range(PREFIX, len(u)):
        fixed, denominator = calibrate_fixed_shared(u[t], reference, K)
        batch, batch_d = calibrate_fixed_shared(u[t], 1, K)
        old = calibrate_q_batch(u[t], K)
        z = K*u[t].double()/denominator
        assert float((fixed.double()/Q_FIXED-z).abs().max()) < 1/Q_FIXED + 1e-12
        for name, q in (("row_normalized", old), ("batch_shared", batch), ("fixed_shared", fixed)):
            assert not q.sum(1).any() and int(q.abs().max()) <= Q_FIXED
            assert not (q.abs().sum(1) > 2*K*Q_FIXED).any()
            assert ((votes[t].double() * q.double()).sum(1) >= 0).all()
            streams[name].append(q)
        continuous_fixed.append(z)
        denominators.append(denominator)
        rows.append({"batch_index_zero_based": t, "D_batch": batch_d,
                     "D_reference": reference, "D_used": denominator,
                     "clipped": denominator > reference,
                     "capacity_fraction_per_class": (fixed.abs().sum(1).double()/(2*K*Q_FIXED)).tolist()})
    raw_net = u[PREFIX:].sum(0).double()
    raw_centered = raw_net-raw_net.mean(0)
    comparisons = {}
    for name, stream in streams.items():
        q = torch.stack(stream)
        net = q.double().sum(0)/Q_FIXED
        centered = net-net.mean(0)
        comparisons[name] = {
            "class_centered_net_cosine_vs_raw": cosine(raw_centered, centered),
            "mean_demand_capacity_fraction": float(q.abs().sum(2).double().mean()/(2*K*Q_FIXED)),
            "zero_demand_rows": int(q.eq(0).all(2).sum()),
            "classes": [{"class_id": c,
                "class_centered_net_cosine_vs_raw": cosine(raw_centered[c], centered[c]),
                "all_pairs_net_cosine_vs_raw": cosine(raw_net[c]-raw_net, net[c]-net),
                "net_over_path_l2": float(net[c].norm()/((q[:,c].double()/Q_FIXED).norm(dim=1).sum()))
                    if q[:,c].any() else None}
                for c in range(10)]}
    ideal = K*raw_net/reference
    continuous_net = torch.stack(continuous_fixed).sum(0)
    fixed_net = torch.stack(streams["fixed_shared"]).double().sum(0)/Q_FIXED
    n = len(rows)
    clipped_distortion = continuous_net-ideal
    quantization_error = fixed_net-continuous_net
    assert float(quantization_error.abs().max()) < n/Q_FIXED + 1e-10
    # Per-coordinate decomposition, valid even when clipping occurs.
    assert torch.allclose(fixed_net-ideal, clipped_distortion+quantization_error, atol=1e-12)
    assert all(sha(REPO/p)==digest for p,digest in inputs.items())
    dest.mkdir()
    torch.save({"reference": reference, "prefix_batches": PREFIX,
                "q_suffix": {name:torch.stack(q) for name,q in streams.items()},
                "D_used": denominators}, dest / "demand_evidence.pt")
    result = {
        "kind": "fixed shared scale demand prototype; not training",
        "device": "cpu", "gpu_used": False, "new_training_runs": 0,
        "new_vote_batches": 0, "validation_evaluations": 0, "test_evaluations": 0,
        "environment": {"python": sys.executable, "conda": os.environ.get("CONDA_DEFAULT_ENV"),
                        "torch": torch.__version__, "cuda_available": torch.cuda.is_available()},
        "source_generator": meta["generator"], "prefix_batches": PREFIX,
        "suffix_batches": n, "D_reference": reference,
        "clipped_suffix_batches": sum(r["clipped"] for r in rows),
        "comparisons": comparisons, "steps": rows,
        "decomposition": {"clipping_distortion_frobenius": float(clipped_distortion.norm()),
                          "quantization_error_frobenius": float(quantization_error.norm()),
                          "quantization_max_abs": float(quantization_error.abs().max()),
                          "coordinate_error_bound": n/Q_FIXED},
        "checks": {"source_hash_match": True, "inputs_unchanged": True,
                   "all_demand_domains_and_vote_alignment_pass": True,
                   "quantization_and_decomposition_pass": True},
        "source_manifest": inputs, "evidence_sha256": sha(dest/"demand_evidence.pt"),
        "elapsed_seconds": time.time()-start,
        "limits": ["Prefix 8 is an engineering choice, not a validated optimal setting.",
                   "No prefix warmup policy or matched training cost is defined.",
                   "Raw net similarity is a fidelity diagnostic, not accuracy or superiority.",
                   "All inputs are historical A votes, not candidate feedback trajectories.",
                   "Fixed-k execution may still act on very small demand; no executor was run.",
                   "Clipped batches lose cross-time constant scaling; quantization can perturb pair directions."]}
    (dest/"analysis.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({key:result[key] for key in ("D_reference","clipped_suffix_batches","comparisons","decomposition")},indent=2))
    print("Saved",dest)


if __name__ == "__main__":
    main()
