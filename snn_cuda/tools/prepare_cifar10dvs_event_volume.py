"""Prepare full-clip event volumes for the historical CIFAR10-DVS train pool.

Only the 9000 training clip names from the frozen manifest are opened. The
historical 1000 test clips are never read. Output is separate from old runs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for candidate in (ROOT, ROOT / "snn_cuda"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from snn_cuda.cifar10dvs_event_volume import encode_file, TIME_BINS, CHANNELS, GRID

FULL = ROOT / "snn_cuda/runs/budget_tracking_v1/cifar10dvs_full_20260925"
PRIOR = ROOT / "snn_cuda/runs/budget_tracking_v1/cifar10dvs_count_probe_20260926"
DEFAULT_OUT = ROOT / "snn_cuda/runs/budget_tracking_v1/cifar10dvs_target70_20260926/frames"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-seconds", type=float, default=1800.0)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise RuntimeError(f"Refusing to overwrite existing output: {out}")
    pack = torch.load(FULL / "train.pt", map_location="cpu", weights_only=False)
    split = torch.load(PRIOR / "indices.pt", map_location="cpu", weights_only=False)
    names, y = pack["clip_names"], pack["y"]
    if len(names) != 9000 or len(y) != 9000 or len(split["train"]) != 8100 or len(split["validation"]) != 900:
        raise RuntimeError("Unexpected historical train pool or internal split")
    if len(set(names)) != len(names) or any(not str(name).endswith(".aedat") for name in names):
        raise RuntimeError("Duplicate or invalid source clip name")
    if set(split["train"].tolist()) & set(split["validation"].tolist()):
        raise RuntimeError("Training and validation indices overlap")
    out.mkdir(parents=True)
    partial = out / "train_volume.partial.npy"
    volume = np.lib.format.open_memmap(partial, mode="w+", dtype=np.uint16,
                                       shape=(9000, TIME_BINS, CHANNELS, GRID, GRID))
    started = time.time()
    count_total, clipped_total, maximum, last = 0, 0, 0, 0
    status = dict(schema="cifar10dvs-event-volume-v1", status="running",
                  rows_done=0, rows_total=9000, started_at_unix=started)
    (out / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    try:
        for i, name in enumerate(names):
            if time.time() - started >= args.max_seconds:
                raise TimeoutError("Event-volume preparation time cap reached")
            label_name = str(name).split("/", 1)[0]
            if label_name != pack["classes"][int(y[i])]:
                raise RuntimeError(f"Source name and label disagree at row {i}")
            source = ROOT / "data/CIFAR10DVS/raw" / str(name)
            frame, audit = encode_file(source)
            volume[i] = frame
            count_total += audit["events"]
            clipped_total += audit["clipped_voxels"]
            maximum = max(maximum, int(frame.max()))
            last = i + 1
            if last % 100 == 0 or last == len(names):
                volume.flush()
                status.update(rows_done=last, events_encoded=count_total,
                              clipped_voxels=clipped_total, elapsed_seconds=time.time() - started)
                (out / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
                print(json.dumps(dict(rows_done=last, seconds=round(status["elapsed_seconds"], 1))), flush=True)
        volume.flush()
        del volume
        volume = None
        final = out / "train_volume.npy"
        partial.replace(final)
        manifest = dict(schema="cifar10dvs-event-volume-v1", rows=9000,
                        shape=[9000, TIME_BINS, CHANNELS, GRID, GRID], dtype="uint16",
                        encoding="10 equal-event slices; separate ON/OFF polarity; 2x2 spatial pooling; full clip",
                        source="historical 9000-row train pool only; no test data read",
                        train_pool_sha256=sha256(FULL / "train.pt"),
                        internal_split_sha256=sha256(PRIOR / "indices.pt"),
                        source_code_sha256=sha256(ROOT / "snn_cuda/snn_cuda/cifar10dvs_event_volume.py"),
                        frame_sha256=sha256(final), events_encoded=count_total,
                        clipped_voxels=clipped_total, maximum_voxel_count=maximum,
                        elapsed_seconds=time.time() - started)
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        status.update(status="complete", rows_done=last,
                      elapsed_seconds=manifest["elapsed_seconds"])
        (out / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(manifest), flush=True)
    except Exception as exc:
        if volume is not None:
            volume.flush()
        status.update(status="failed", rows_done=last,
                      failure=f"{type(exc).__name__}: {exc}",
                      elapsed_seconds=time.time() - started)
        (out / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
