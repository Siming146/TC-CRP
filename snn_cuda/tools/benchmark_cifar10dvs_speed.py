"""Read-only CPU inference benchmark from cached CIFAR10-DVS first-event inputs.

Measures compute after the one-second event window and first-event encoding.
No model is trained or selected using this benchmark.
"""
from pathlib import Path
import json
import platform
import statistics
import sys
import time

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "snn_cuda"))

from snn_cuda.experiments.run_cifar10dvs_conv_frontend import FULL, LocalConv, OUT as CONV
from snn_cuda.experiments.run_cifar10dvs_loss_cause import OUT as CONTROL
from snn_cuda.experiments.run_equal_j_confirmation import load_tensor, read_json, write_json
from snn_cuda.tc_crp_core import TCCRPCore

OUT = CONTROL / "speed_cpu_cached_input.json"
BATCH = 128
WARMUPS = 5
REPEATS = 40
THREADS = 4


def main():
    torch.set_num_threads(THREADS)
    x = load_tensor(FULL / "test.pt")["x"]
    assert x.shape == (1000, 2048) and x.dtype == torch.int32
    front = LocalConv().eval()
    front.load_state_dict(load_tensor(CONV / "frontend.pt")["state_dict"])
    scale = read_json(CONV / "ledger.json")["quantization"]["scale"]
    raw_state = load_tensor(ROOT / "snn_cuda/runs/budget_tracking_v1/cifar10dvs_count_probe_20260926/first/seed_101/budget_1966080.pt")
    conv_state = load_tensor(CONV / "A/seed_101/budget_1966080.pt")
    raw_w = TCCRPCore.from_state_dict(raw_state["core"]).W.double()
    conv_w = TCCRPCore.from_state_dict(conv_state["core"]).W.double()
    raw_float = nn.Linear(2048, 10).eval()
    raw_float.load_state_dict(load_tensor(CONTROL / "raw/float_head.pt")["state_dict"])
    conv_float = nn.Linear(2048, 10).eval()
    conv_float.load_state_dict(load_tensor(CONTROL / "learned_conv/float_head.pt")["state_dict"])

    def run_one(name, input_x=None):
        input_x = x if input_x is None else input_x
        results = []
        with torch.inference_mode():
            for lo in range(0, len(input_x), BATCH):
                batch = input_x[lo:lo + BATCH]
                if name == "raw_A":
                    scores = batch.double() @ raw_w.T
                elif name == "raw_float":
                    activity = (1024.0 - batch.float()) / 1024.0
                    scores = raw_float(activity)
                else:
                    image = ((1024.0 - batch.float()) / 1024.0).reshape(-1, 2, 32, 32)
                    embedding = front.embedding(image)
                    q = ((embedding / scale).clamp(0, 1) * 1024).round().to(torch.int32)
                    if name == "conv_A":
                        scores = q.double() @ conv_w.T
                    else:
                        scores = conv_float(q.float() / 1024.0)
                maximum, pred = scores.max(1)
                pred[(scores == maximum[:, None]).sum(1) != 1] = -1
                results.append(pred)
        return torch.cat(results)

    methods = ("raw_A", "raw_float", "conv_A", "conv_float")
    expected = {
        "raw_A": CONTROL / "raw/test_A_101_predictions.pt",
        "raw_float": CONTROL / "raw/test_float_predictions.pt",
        "conv_A": CONTROL / "learned_conv/test_A_101_predictions.pt",
        "conv_float": CONTROL / "learned_conv/test_float_predictions.pt",
    }
    for name in methods:
        actual = run_one(name)
        assert torch.equal(actual, load_tensor(expected[name])["predictions"]), name
    for _ in range(WARMUPS):
        for name in methods:
            run_one(name)

    rng = np.random.default_rng(20260926)
    times = {name: [] for name in methods}
    for _ in range(REPEATS):
        for name in rng.permutation(methods):
            start = time.perf_counter()
            run_one(name)
            times[name].append((time.perf_counter() - start) * 1000)
    single = x[:1]
    for _ in range(WARMUPS):
        for name in methods:
            run_one(name, single)
    single_times = {name: [] for name in methods}
    for _ in range(200):
        for name in rng.permutation(methods):
            start = time.perf_counter()
            run_one(name, single)
            single_times[name].append((time.perf_counter() - start) * 1000)
    results = {}
    for name, values in times.items():
        median = statistics.median(values)
        results[name] = dict(median_ms_per_1000=median,
                             p10_ms_per_1000=float(np.quantile(values, 0.1)),
                             p90_ms_per_1000=float(np.quantile(values, 0.9)),
                             median_samples_per_second=1000 / (median / 1000),
                             median_ms_batch1=statistics.median(single_times[name]),
                             p90_ms_batch1=float(np.quantile(single_times[name], 0.9)))
    report = dict(schema="cifar10dvs-cpu-cached-inference-speed-v1",
                  device="Windows CPU", python=platform.python_version(),
                  pytorch=torch.__version__, threads=THREADS,
                  batch=BATCH, input_rows=1000, warmups=WARMUPS, repeats=REPEATS,
                  single_sample_repeats=200,
                  excludes="one-second acquisition window, AEDAT parsing and first-event encoding, disk/model loading",
                  includes="activity transform when needed, conv, quantization, linear score and argmax",
                  results=results)
    write_json(OUT, report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
