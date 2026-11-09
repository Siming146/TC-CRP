"""Build and freeze the CIFAR-10 first-spike cache for the route-B experiments.

Reads a complete local CIFAR-10 python archive, applies the same grey-scale
conversion and quantised first-spike encoding as the image protocol
(``to_grayscale_counts`` then ``quantized_latency_first`` with t_max=1024 and
256 levels), and writes an isolated cache plus its identity record. No model is
trained or evaluated here.

The archive is expected at ``data/cifar-10-python-full.tar.gz`` (the truncated
``cifar-10-python.tar.gz`` that was already in the tree is not used and is left
untouched). The standard CIFAR-10 python archive has md5
``c58f30108f718f92721af3b95e74349a``; the script records both md5 and sha256.

Usage (repository root, training environment):

    PYTHONPATH=snn_cuda python snn_cuda/tools/prepare_route_b_caches.py
    PYTHONPATH=snn_cuda python snn_cuda/tools/prepare_route_b_caches.py --check
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import tarfile
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data"
OUT = REPO / "snn_cuda/runs/budget_tracking_v1/route_b_experiments_20260923/inventory"
ARCHIVES = (DATA / "cifar-10-python-full.tar.gz", DATA / "cifar-10-python.tar.gz")
MIN_ARCHIVE_BYTES = 100 * 1024 * 1024
T_MAX = 1024
N_LEVELS = 256
V_MAX = 255


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_sha(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def pick_archive() -> Path:
    for path in ARCHIVES:
        if path.is_file() and path.stat().st_size >= MIN_ARCHIVE_BYTES:
            return path
    sizes = {str(p): (p.stat().st_size if p.exists() else None) for p in ARCHIVES}
    raise SystemExit("no complete CIFAR-10 archive found; sizes=%s" % sizes)


def _load_from_pickle(train: bool):
    names = (["data_batch_%d" % i for i in range(1, 6)] if train else ["test_batch"])
    images, labels = [], []
    with tarfile.open(str(pick_archive()), "r:gz") as tar:
        members = {Path(m.name).name: m for m in tar.getmembers() if m.isfile()}
        for name in names:
            handle = tar.extractfile(members[name])
            entry = pickle.load(handle, encoding="bytes")
            flat = entry[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).copy()
            images.append(torch.from_numpy(flat))
            labels.extend(entry[b"labels"])
    if train:
        return torch.cat(images), torch.tensor(labels, dtype=torch.int64)
    return images[0], torch.tensor(labels, dtype=torch.int64)


def encode(images_uint8: torch.Tensor) -> torch.Tensor:
    """(N, 32, 32, 3) uint8 -> (N, 1024) int32 first-spike latencies in [1, 1024]."""
    from snn_cuda.encoding import quantized_latency_first, to_grayscale_counts

    channels_first = images_uint8.permute(0, 3, 1, 2).contiguous()
    counts = to_grayscale_counts(channels_first, v_max=V_MAX)       # (N, 1024) int32
    first = quantized_latency_first(counts, T_MAX, n_levels=N_LEVELS, bright_first=True)
    return first.to(torch.int32)


def build():
    archive = pick_archive()
    train_x, train_y = _load_from_pickle(True)
    test_x, test_y = _load_from_pickle(False)
    if tuple(train_x.shape) != (50000, 32, 32, 3) or tuple(test_x.shape) != (10000, 32, 32, 3):
        raise SystemExit("unexpected CIFAR-10 shapes: %s / %s" % (tuple(train_x.shape), tuple(test_x.shape)))
    f_all = encode(train_x)
    f_te = encode(test_x)
    if (int(f_all.min()) < 1 or int(f_all.max()) > T_MAX
            or int(f_te.min()) < 1 or int(f_te.max()) > T_MAX):
        raise SystemExit("encoded latencies outside [1, %d]" % T_MAX)
    payload = dict(f_all=f_all, y_all=train_y, f_te=f_te, y_te=test_y)
    metadata = {
        "dataset": "cifar10", "encoding": "quantized_latency_first",
        "t_max": T_MAX, "n_levels": N_LEVELS, "v_max": V_MAX, "channels": "rec601_grey",
        "source_archive": str(archive.relative_to(REPO)).replace("\\", "/"),
        "archive_bytes": archive.stat().st_size,
        "archive_md5": md5(archive), "archive_sha256": sha256(archive),
        "feat_sha": tensor_sha(f_all), "label_sha": tensor_sha(train_y),
        "test_feat_sha": tensor_sha(f_te), "test_label_sha": tensor_sha(test_y),
        "n_train_pool": int(f_all.shape[0]), "n_test": int(f_te.shape[0]), "dim": int(f_all.shape[1]),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / ("cifar10_ttfs_n%d_%s.pt" % (int(f_all.shape[0]), metadata["feat_sha"][:16]))
    if path.exists():
        raise SystemExit("refusing to overwrite an existing cache: " + str(path))
    torch.save(payload, path)
    record = dict(path=str(path.relative_to(REPO)).replace("\\", "/"),
                  sha256=sha256(path), bytes=path.stat().st_size, metadata=metadata)
    (path.with_suffix(".identity.json")).write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False, indent=1))
    return record


def check():
    candidates = sorted(OUT.glob("cifar10_ttfs_n*.pt"))
    if not candidates:
        raise SystemExit("no CIFAR-10 cache found")
    for path in candidates:
        record = json.loads(path.with_suffix(".identity.json").read_text(encoding="utf-8"))
        actual = sha256(path)
        payload = torch.load(str(path), map_location="cpu", weights_only=True)
        ok = (actual == record["sha256"]
              and tensor_sha(payload["f_all"]) == record["metadata"]["feat_sha"]
              and tensor_sha(payload["f_te"]) == record["metadata"]["test_feat_sha"]
              and tensor_sha(payload["y_all"]) == record["metadata"]["label_sha"]
              and tensor_sha(payload["y_te"]) == record["metadata"]["test_label_sha"])
        print(json.dumps({"path": str(path), "sha256_matches": actual == record["sha256"],
                          "tensors_match": bool(ok), "dim": record["metadata"]["dim"],
                          "n_train_pool": record["metadata"]["n_train_pool"]}, ensure_ascii=False))
        if not ok:
            raise SystemExit("cache verification failed for " + str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    check() if args.check else build()


if __name__ == "__main__":
    main()
