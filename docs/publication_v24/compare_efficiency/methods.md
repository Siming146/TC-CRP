# 各方法声明（publication_v24）

沿用 `docs/publication_v23/compare_efficiency/methods.md`。本阶段增补：

| 代码名 | 判决 | 架构 | T | 状态 |
|---|---|---|---|---|
| ettfs | `strict_ttfs`（官方时间解码，标 not_matched） | 官方 `784_256_10` TTFS-IF | 10 | P1 未跑；P2 两数据集已落盘 |
| ottt | `rate` | 官方脚本面向 CIFAR/ImageNet | 6 | 已克隆；MNIST 适配未进 P1 |
| sltt | `rate` | 官方脚本面向 CIFAR/DVS/ImageNet | 6 | 已克隆；MNIST 适配未进 P1 |

STiDi-BP 仍不进主表。DVS128 Gesture 官方 Box 返回 404，事件实验未开。
