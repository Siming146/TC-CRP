"""数据加载：图像数据集（速率编码输入）与原生事件数据集。

图像数据集的样本以**原始灰度整数** ``(F,)`` 返回，编码成脉冲事件在 GPU 上按 batch
完成（见 :mod:`snn_cuda.encoding`），因此主机侧不产生 ``(T, B, F)`` 级的大张量。

事件数据集的样本以 ``(times, units)`` 变长数组返回，由
:func:`snn_cuda.encoding.encode_events_batch` 做时间重标定并保留全部事件。
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

# 仓库自带的数据目录；其次退回环境变量与用户数据盘（不写死某台机器的家目录）
_EXTRA_ROOTS = []
if os.environ.get("DATA_ROOT"):
    _EXTRA_ROOTS.append(Path(os.environ["DATA_ROOT"]))
CANDIDATE_ROOTS = (
    Path(__file__).resolve().parents[2] / "data",
    *_EXTRA_ROOTS,
    Path("/mnt/f/Datasets"),
    Path("/mnt/e/Datasets"),
)

_IMAGE_CLASSES = {
    "mnist": ("MNIST", "MNIST"),
    "fmnist": ("FashionMNIST", "FashionMNIST"),
    "kmnist": ("KMNIST", "KMNIST"),
    "cifar10": ("CIFAR10", "CIFAR10"),
}

DATASET_FLAT_SIZE = {
    "mnist": 784,
    "fmnist": 784,
    "kmnist": 784,
    "cifar10": 1024,
}


def resolve_root(name: str) -> Path:
    """返回包含 ``<name>/raw`` 的数据根目录。"""
    folder = _IMAGE_CLASSES.get(name, (name.upper(), name.upper()))[0]
    for root in CANDIDATE_ROOTS:
        if (root / folder).exists() or (root / folder / "raw").exists():
            return root
    return CANDIDATE_ROOTS[0]


class ImageCountDataset(Dataset):
    """图像 -> ``(counts (F,) int32, label int64)``；灰度值即脉冲计数。"""

    def __init__(self, name: str, train: bool, root: Path, v_max: int = 255,
                 max_samples: int | None = None, indices: torch.Tensor | None = None,
                 download: bool = False):
        from torchvision import datasets

        if name not in _IMAGE_CLASSES:
            raise ValueError(f"未知图像数据集：{name}")
        cls = getattr(datasets, _IMAGE_CLASSES[name][1])
        raw = cls(str(root), train=train, download=download)
        images = raw.data
        if not torch.is_tensor(images):
            images = torch.as_tensor(images)
        if images.ndim == 4:                      # RGB（CIFAR 之类）-> Rec.601 灰度
            from .encoding import rgb_to_gray
            if images.shape[-1] == 3:
                images = images.permute(0, 3, 1, 2)
            gray = rgb_to_gray(images.to(torch.float32) / 255.0)
            images = (gray * 255.0).round().to(torch.uint8)
        self.images = images.reshape(len(raw), -1)
        self.labels = torch.as_tensor(raw.targets, dtype=torch.int64)
        if indices is not None:
            self.images = self.images[indices]
            self.labels = self.labels[indices]
        if max_samples is not None:
            self.images = self.images[:max_samples]
            self.labels = self.labels[:max_samples]
        self.v_max = int(v_max)

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int):
        counts = self.images[index].to(torch.int32)
        if self.v_max != 255:
            counts = (counts.to(torch.float32) / 255.0 * self.v_max).round().to(torch.int32)
        return counts, int(self.labels[index].item())


def _collate_image(batch):
    counts = torch.stack([item[0] for item in batch])
    labels = torch.tensor([item[1] for item in batch], dtype=torch.int64)
    return counts, labels


def split_indices(n: int, val_size: int, seed: int = 1701):
    generator = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(n, generator=generator)
    return permutation[val_size:], permutation[:val_size]


def make_image_loaders(
    name: str,
    *,
    batch_size: int,
    v_max: int = 255,
    val_size: int = 1000,
    max_train: int | None = None,
    seed: int = 1701,
    num_workers: int = 0,
):
    """训练 / 验证 / 测试三个 loader（验证集从官方训练集里固定切分）。

    **随机性说明（2026-09-14 修复）**：训练集 `shuffle=True` 用的是**全局 RNG**，
    而此前各实验脚本都没有调用 `torch.manual_seed`，因此**每轮的样本顺序在两次运行间不同**，
    导致同配置跑出不同精度（实测差异 0.014，大于种子间差异 0.002）。
    这里在创建 loader 前固定全局种子，使「数据顺序」只由本函数的 `seed` 决定，
    与调用方在此之前消耗了多少全局随机数无关。

    注意：模型初始化的随机性**不走全局 RNG**（`TCCRPTrainer` 用自己的
    `torch.Generator` 并以 `cfg.seed` 播种），因此本改动不影响任何已记录结果的语义，
    只是把此前未受控的那一处固定下来。
    """
    # 固定全局 RNG → DataLoader(shuffle=True) 的样本顺序可复现
    torch.manual_seed(int(seed))
    root = resolve_root(name)
    need_download = not (root / _IMAGE_CLASSES[name][0]).exists()
    probe = ImageCountDataset(name, True, root, v_max=v_max, download=need_download)
    train_idx, val_idx = split_indices(len(probe), min(val_size, len(probe) - 1), seed)
    if max_train is not None:
        train_idx = train_idx[:max_train]
    return {
        "train": DataLoader(ImageCountDataset(name, True, root, v_max=v_max,
                                              indices=train_idx, download=need_download),
                            batch_size=batch_size, shuffle=True, collate_fn=_collate_image,
                            num_workers=num_workers, drop_last=False),
        "val": DataLoader(ImageCountDataset(name, True, root, v_max=v_max,
                                            indices=val_idx, download=need_download),
                          batch_size=batch_size, shuffle=False, collate_fn=_collate_image,
                          num_workers=num_workers),
        "test": DataLoader(ImageCountDataset(name, False, root, v_max=v_max,
                                             download=need_download),
                           batch_size=batch_size, shuffle=False, collate_fn=_collate_image,
                           num_workers=num_workers),
    }


# ---------------------------------------------------------------------------
# 原生事件数据集（以 DVS128 Gesture 的 ``events_np`` 为例）
# ---------------------------------------------------------------------------
class EventNumpyDataset(Dataset):
    """``events_np/{train,test}/*.npy``：每行 ``[x, y, t, p]``（t 为微秒）。"""

    def __init__(self, root: str | Path, split: str = "train",
                 max_samples: int | None = None, sensor_size: tuple[int, int] = (128, 128),
                 t_ref: float | None = None):
        root = Path(root)
        split_dir = root / "events_np" / split
        if not split_dir.exists():
            raise FileNotFoundError(f"缺少事件目录：{split_dir}")
        self.files = sorted(split_dir.glob("*.npy"))
        if max_samples is not None:
            self.files = self.files[:max_samples]
        self.width, self.height = sensor_size
        self.n_channels = sensor_size[0] * sensor_size[1] * 2      # 极性 x 像素
        self.t_ref = float(t_ref) if t_ref is not None else self._probe_t_ref(split_dir)

    def _probe_t_ref(self, split_dir: Path) -> float:
        """用前若干样本估计全局最大时间戳（重标定的基准）。"""
        import numpy as np

        largest = 1.0
        for path in sorted(split_dir.glob("*.npy"))[:32]:
            events = np.load(path)[:, :4]
            if events.size:
                largest = max(largest, float(events[:, 2].max()))
        return largest

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int):
        import numpy as np

        events = np.load(self.files[index])[:, :4]
        times = torch.from_numpy(events[:, 2].astype("int64"))
        x = events[:, 0].astype("int64")
        y = events[:, 1].astype("int64")
        p = events[:, 3].astype("int64")
        units = (p * self.width * self.height + y * self.width + x).astype("int64")
        label = int(self.files[index].name.split("_")[-1].split(".")[0]) \
            if self.files[index].name.split("_")[-1].split(".")[0].isdigit() else 0
        return times, torch.from_numpy(units), label


def make_event_loaders(root, *, batch_size: int, max_samples: int | None = None,
                       num_workers: int = 0):
    """事件数据集的训练/测试 loader（本仓库只做规模受限的演示与验证）。"""
    def collate(batch):
        times = [item[0] for item in batch]
        units = [item[1] for item in batch]
        labels = torch.tensor([item[2] for item in batch], dtype=torch.int64)
        return (times, units), labels

    train = EventNumpyDataset(root, "train", max_samples=max_samples)
    test = EventNumpyDataset(root, "test", max_samples=max_samples, t_ref=train.t_ref)
    return {
        "train": DataLoader(train, batch_size=batch_size, shuffle=True, collate_fn=collate,
                            num_workers=num_workers),
        "test": DataLoader(test, batch_size=batch_size, shuffle=False, collate_fn=collate,
                           num_workers=num_workers),
    }
