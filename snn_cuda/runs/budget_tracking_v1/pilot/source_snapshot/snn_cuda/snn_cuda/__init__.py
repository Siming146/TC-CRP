"""snn_cuda —— 基于 libtorch/CUDA 的脉冲神经网络运行时与训练器。

模块划分（与仓库其它部分的关系）：
    * 前向与学习规则**语义**沿用主线 ``hts/``（整数 LLIF + 三因子 Hebb），
      位精确性由 ``tests/test_equivalence.py`` 对着 ``spike_rt`` 的参考实现验证；
    * 时间维与学习统计的循环全部下沉到 CUDA 内核，Python 只负责数据与调度。
"""

from __future__ import annotations

__all__ = ["build", "get_ext", "cuda_home"]

from .ext import build, cuda_home, get_ext
