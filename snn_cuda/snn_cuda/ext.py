"""libtorch/CUDA 扩展的编译与加载入口。

本模块负责把 ``csrc/`` 下的 CUDA/C++ 源文件编译成 Python 扩展（底层是 libtorch
的 C++ 前端 + pybind11）。编译结果由 PyTorch 缓存在 ``TORCH_EXTENSIONS_DIR``，
源文件未改动时不会重复编译。

环境要求（本仓库 WSL 环境实测通过）：
    * python 3.8 + torch 2.4.1+cu118
    * nvcc 11.x（``CUDA_HOME=/usr/local/cuda-11.7``），gcc 9
首次编译约 1–3 分钟；之后导入为秒级。
"""

from __future__ import annotations

import os
from pathlib import Path


def _bootstrap_cuda_env() -> str | None:
    """在导入 torch 的 JIT 扩展之前把够新的 nvcc 放到 PATH 最前。

    系统 ``/usr/bin/nvcc`` 经常是 11.5，编不了 Ada（sm_89）。优先用
    ``/usr/local/cuda-11.8`` 及更新的 toolkit。
    """
    for candidate in (
        os.environ.get("CUDA_HOME"),
        os.environ.get("CUDA_PATH"),
        "/usr/local/cuda-12.4",
        "/usr/local/cuda-12.2",
        "/usr/local/cuda-12.1",
        "/usr/local/cuda-11.8",
        "/usr/local/cuda-11.7",
        "/usr/local/cuda",
    ):
        if not candidate:
            continue
        nvcc = Path(candidate) / "bin" / "nvcc"
        if nvcc.is_file():
            os.environ["CUDA_HOME"] = candidate
            os.environ["PATH"] = str(nvcc.parent) + os.pathsep + os.environ.get("PATH", "")
            return candidate
    return None


_bootstrap_cuda_env()

import torch
from torch.utils.cpp_extension import load

# snn_cuda/ 包的父目录（即仓库里的 snn_cuda/），csrc 与其并列
_PKG_ROOT = Path(__file__).resolve().parent
_PROJECT_ROOT = _PKG_ROOT.parent
_CSRC = _PROJECT_ROOT / "csrc"

_EXT_NAME = "snn_cuda_ext"

# 源文件清单：新增 .cu 内核时必须在这里登记
_SOURCES = [
    str(_CSRC / "lif_fc.cu"),
    str(_CSRC / "lif_conv.cu"),
    str(_CSRC / "lif_bio.cu"),       # 生物物理 LIF 前向（参考 Shiu 等 2024 的三方程整数适配）
    str(_CSRC / "tccrp.cu"),        # TC-CRP 学习：投票聚合 + 守恒整数转移
    str(_CSRC / "conserved_readout.cu"),  # T7：整数得分/argmax + k<=128 守恒配对转移
    str(_CSRC / "binding.cpp"),
]

_CACHED = None


def cuda_home() -> str | None:
    """返回编译用的 CUDA toolkit 路径（优先环境变量，其次 /usr/local/cuda-11.x）。"""
    return _bootstrap_cuda_env()


def _deadzone_flag() -> str:
    """整数死区修复的编译期开关（见 csrc/lif_bio.cu 的 bio_neuron_step）。

    ``SNN_DEADZONE_FIX=1`` 打开修复（死区内至少挪一格，6.19.2 的版本）；
    默认关闭，即原实现——膜电位在整数死区内停住，这才是全量 0.6265 基线所用的内核。
    切换会改变 nvcc 参数，torch 的 JIT 因此会重新编译一次。
    """
    return "-DSNN_BIO_DEADZONE_FIX=" + ("1" if os.environ.get("SNN_DEADZONE_FIX") == "1" else "0")


def build(verbose: bool = True, force: bool = False):
    """编译并返回扩展模块（进程内缓存）。

    ``force=True`` 或环境变量 ``SNN_CUDA_FORCE_BUILD=1`` 会先删掉构建目录再编译；
    改了 .cu 之后如果发现内核没被重新编进去，就用这个开关。
    """
    global _CACHED
    if os.environ.get("SNN_CUDA_FORCE_BUILD") == "1":
        force = True
    if force:
        import shutil
        root = Path(os.environ.get("TORCH_EXTENSIONS_DIR",
                                   str(Path.home() / ".cache" / "torch_extensions")))
        shutil.rmtree(root / _EXT_NAME, ignore_errors=True)
        _CACHED = None
    if _CACHED is not None and not force:
        return _CACHED

    home = cuda_home() or _bootstrap_cuda_env()
    if home:
        os.environ["CUDA_HOME"] = home
        os.environ["PATH"] = str(Path(home) / "bin") + os.pathsep + os.environ.get("PATH", "")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，无法加载 SNN CUDA 扩展")

    _CACHED = load(
        name=_EXT_NAME,
        sources=_SOURCES,
        extra_include_paths=[str(_CSRC)],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr", _deadzone_flag()],
        verbose=verbose,
    )
    return _CACHED


def get_ext():
    """返回已加载的扩展模块（必要时编译）。"""
    return build(verbose=False)
