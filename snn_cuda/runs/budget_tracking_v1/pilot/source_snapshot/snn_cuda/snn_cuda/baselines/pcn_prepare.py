"""把 torchvision 图像写成 snn-pcn 需要的 ``X_*.bin`` / ``y_*.bin``。

不走他们脚本里的外网直链（经常失效），只用 torchvision 已缓存或可下载的官方划分。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from torchvision import datasets


def _images_labels(name: str, train: bool, root: Path):
    if name == "mnist":
        raw = datasets.MNIST(str(root), train=train, download=True)
        x = raw.data.numpy().reshape(len(raw), -1).astype(np.uint8)
        y = np.asarray(raw.targets, dtype=np.uint8)
    elif name == "fmnist":
        raw = datasets.FashionMNIST(str(root), train=train, download=True)
        x = raw.data.numpy().reshape(len(raw), -1).astype(np.uint8)
        y = np.asarray(raw.targets, dtype=np.uint8)
    elif name == "cifar10":
        # 官方 CSNN 按 32×32×3 RGB 读 bin（datasets/get_cifar10.py：HWC 拉平）
        raw = datasets.CIFAR10(str(root), train=train, download=True)
        x = np.asarray(raw.data, dtype=np.uint8).reshape(len(raw), -1)
        y = np.asarray(raw.targets, dtype=np.uint8)
    else:
        raise ValueError(name)
    return x, y


def write_bins(name: str, out_dir: Path, data_root: Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    x_tr, y_tr = _images_labels(name, True, data_root)
    x_te, y_te = _images_labels(name, False, data_root)
    for split, x, y in (("train", x_tr, y_tr), ("test", x_te, y_te)):
        (out_dir / f"X_{split}.bin").write_bytes(x.tobytes())
        (out_dir / f"y_{split}.bin").write_bytes(y.tobytes())
    return out_dir
