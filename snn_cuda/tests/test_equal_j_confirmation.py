"""Synthetic stream/resume/orchestration checks. Never load real cached tensors."""
import json
from pathlib import Path
import time
from unittest.mock import patch

import pytest
import torch

from snn_cuda.experiments import run_equal_j_confirmation as runner


@pytest.fixture(autouse=True)
def forbid_cuda_and_cache_loading():
    with patch.object(torch.Tensor, "cuda", side_effect=AssertionError("CUDA forbidden")), \
            patch.object(torch.cuda, "is_available", side_effect=AssertionError("CUDA query forbidden")), \
            patch.object(runner, "load_split", side_effect=AssertionError("Real data load forbidden")):
        yield


def synthetic():
    x = torch.arange(1, 9, dtype=torch.int32).repeat(17, 1)
    y = torch.arange(17) % 3
    identity = {"dataset": "synthetic", "seed": 101, "split_sha256": "synthetic-disjoint"}
    config = dict(classes=3, dim=8, k=3, bound=100, batch=5, epochs_max=20,
                  points=[2, 20, 54], reserve_seconds=0)
    return x, y, x[:6], y[:6], identity, config


@pytest.mark.parametrize("method", runner.METHODS)
def test_full_stream_resume_from_inside_batch_is_identical(method, tmp_path):
    data = synthetic()
    random_state = torch.get_rng_state().clone()
    status, full = runner.one_run(method, *data, tmp_path / "full", "synthetic-protocol", time.time() + 60)
    assert status == "complete"
    first = runner.load_tensor(tmp_path / "full/budget_2.pt")
    assert first["core"]["pending"] is not None
    runner.save_tensor(tmp_path / "resumed/resume.pt", first)
    status, resumed = runner.one_run(method, *data, tmp_path / "resumed", "synthetic-protocol", time.time() + 60)
    assert status == "complete"
    for field in ("samples_seen", "vote_calls", "epoch", "cursor", "order_hashes", "metrics"):
        assert full[field] == resumed[field]
    for field in ("rng", "perm"):
        assert torch.equal(full[field], resumed[field])
    assert torch.equal(full["core"]["W"], resumed["core"]["W"])
    if method != "A":
        assert torch.equal(full["core"]["memory"], resumed["core"]["memory"])
    assert resumed["core"]["J"] == 54
    assert [m["J"] for m in resumed["metrics"]] == [2, 20, 54]
    assert torch.equal(random_state, torch.get_rng_state())


def test_expired_deadline_and_epoch_cap_do_not_fake_endpoints(tmp_path):
    data = synthetic()
    status, stopped = runner.one_run("A", *data, tmp_path / "stop", "p", time.time() - 1)
    assert status == "wallclock_stop" and stopped["vote_calls"] == 0 and stopped["core"]["J"] == 0
    status, completed = runner.one_run("A", *data, tmp_path / "stop", "p", time.time() + 60)
    assert status == "complete" and completed["core"]["J"] == 54
    x, y, xv, yv, identity, config = data
    config = dict(config, epochs_max=1, points=[100000])
    status, incomplete = runner.one_run("CUM", x, y, xv, yv, identity, config,
                                        tmp_path / "cap", "p2", time.time() + 60)
    assert status == "not_reached" and incomplete["metrics"] == []
    assert incomplete["samples_seen"] == len(y) and incomplete["core"]["J"] < 100000


def test_resume_rejects_changed_identity_and_protocol(tmp_path):
    data = synthetic()
    runner.one_run("H2", *data, tmp_path, "p", time.time() + 60)
    with pytest.raises(RuntimeError, match="identity"):
        runner.one_run("H2", *data, tmp_path, "different", time.time() + 60)
    with pytest.raises(RuntimeError, match="identity"):
        runner.one_run("CUM", *data, tmp_path, "p", time.time() + 60)


def test_demand_audit_detects_corruption_after_partial_resume(tmp_path):
    runner.one_run("H2", *synthetic(), tmp_path / "full", "p", time.time() + 60)
    state = runner.load_tensor(tmp_path / "full/budget_2.pt")
    state["audit_demand"][0, 0] += 1
    runner.save_tensor(tmp_path / "corrupt/resume.pt", state)
    with pytest.raises(ArithmeticError, match="memory identity"):
        runner.one_run("H2", *synthetic(), tmp_path / "corrupt", "p", time.time() + 60)


def test_same_seed_arms_share_order_but_record_consumption(tmp_path):
    orders = []
    for method in runner.METHODS:
        status, state = runner.one_run(method, *synthetic(), tmp_path / method, "p", time.time() + 60)
        assert status == "complete"
        assert state["samples_seen"] >= 5
        orders.append(state["order_hashes"][0])
    assert len(set(orders)) == 1


def test_recover_committed_point_if_resume_write_was_interrupted(tmp_path):
    runner.one_run("A", *synthetic(), tmp_path, "p", time.time() + 60)
    first = runner.load_tensor(tmp_path / "budget_2.pt")
    runner.save_tensor(tmp_path / "resume.pt", first)
    with patch.object(runner, "evaluate", side_effect=AssertionError("Repeated evaluation")):
        status, final = runner.one_run("A", *synthetic(), tmp_path, "p", time.time() + 60)
    assert status == "complete" and len(final["metrics"]) == 3


def test_fixed_grid_and_budget_arithmetic():
    cells = runner.grid()
    assert len(cells) == len(set(cells)) == 30
    assert runner.SEEDS == (101, 211, 307, 401, 503)
    assert runner.POINTS == tuple(2 * 128 * 10 * 415 * n for n in (3, 6, 12))
    assert cells[:3] == [(m, "mnist", 101) for m in ("A", "CUM", "H2")]
    assert cells[6:9] == [(m, "mnist", 211) for m in ("CUM", "H2", "A")]


def test_approval_is_required_before_host_queries_or_loading(tmp_path):
    runner.write_json(tmp_path / "protocol.json", {"synthetic": True})
    with patch.object(runner, "OUT", tmp_path), \
            patch.object(runner, "host_gpu_gate", side_effect=AssertionError("Host query before approval")):
        with pytest.raises(RuntimeError, match="No user-approved"):
            runner.main(["--run"])
        runner.write_json(tmp_path / "approval.json", {
            "approved": True, "protocol_sha256": "wrong",
            "max_training_cells": 30, "max_wall_seconds": 7200, "max_test_evaluations": 30,
            "user_instruction": "synthetic fixture only"})
        with pytest.raises(RuntimeError, match="Approval does not match"):
            runner.main(["--run"])


def test_paired_interval_separates_no_detection_from_excluding_gain():
    uncertain = runner.paired_statistics([-.01, .01, -.005, .005, 0])
    lo, hi = uncertain["simultaneous_ci"]
    assert lo < 0 < hi and hi > .005  # A nonsignificant result does not exclude a 0.5 pp gain.
    small = runner.paired_statistics([-.0001, .0001, 0, -.0002, .0002])
    assert -.005 < small["simultaneous_ci"][0] < small["simultaneous_ci"][1] < .005
    assert small["simultaneous_ci"][1] > small["ci95"][1]
    with pytest.raises(ValueError):
        runner.paired_statistics([0, .001, -.001])


def test_summary_requires_complete_paired_family_and_checkpoint_identity(tmp_path):
    with patch.object(runner, "OUT", tmp_path):
        runner.write_json(tmp_path / "protocol.json", {"synthetic": True})
        ph = runner.sha(tmp_path / "protocol.json")
        missing = runner.summarize({})
        assert not missing["complete"] and not missing["primary_contrasts"]
        for method, dataset, seed in runner.grid():
            dest = tmp_path / method / dataset / ("seed_" + str(seed))
            checkpoint = dest / ("budget_" + str(runner.POINTS[-1]) + ".pt")
            runner.save_tensor(checkpoint, {"synthetic": True})
            runner.write_json(dest / "result.json", {
                "status": "complete", "J": runner.POINTS[-1], "protocol_sha256": ph,
                "identity": {"split_sha256": str(seed)}})
            labels = torch.zeros(100, dtype=torch.int64)
            predictions = torch.zeros_like(labels)
            predictions[80 if method == "A" else 81:] = 1
            metrics = {"accuracy": float((predictions == labels).double().mean()),
                       "n": 100, "correct": int((predictions == labels).sum()), "ties": 0,
                       "prediction_sha256": runner.tensor_sha(predictions)}
            runner.save_tensor(dest / "test_predictions.pt", {"predictions": predictions, "labels": labels})
            runner.write_json(dest / "test.json", {
                "J": runner.POINTS[-1], "protocol_sha256": ph, "checkpoint_sha256": runner.sha(checkpoint),
                "test_label_sha256": runner.tensor_sha(labels), "metrics": metrics})
        complete = runner.summarize({})
        assert complete["complete"] and len(complete["primary_contrasts"]) == 6
        path = tmp_path / "H2/mnist/seed_101/test.json"
        value = runner.read_json(path)
        value["checkpoint_sha256"] = "changed"
        runner.write_json(path, value)
        with pytest.raises(RuntimeError, match="identity"):
            runner.summarize({})
