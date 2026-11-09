# 独立引文核验

2026-09-23。按 paper-writer 的三条以上引文核验要求，向独立上下文核验者只提供五条拟引用陈述与参考链接。核验者不检查仓库数据、不修改文件。五条均核实，以下两处已按反馈收窄：

1. Mem-SGD：通用的累计与扣除机制已有先例，是本报告依据来源作出的新颖性判断，不是原论文对 TC-CRP 的评价。Stich、Cordonnier、Jaggi，2018，Algorithm 1。[官方全文](https://proceedings.neurips.cc/paper/2018/file/b440509a0106086a67bc2ea9df0a1dab-Paper.pdf)。状态 VERIFIED。
2. Bernstein、Bouman、Le Boudec，2016：使用“离散时间控制中的请求与执行不匹配”，不将不匹配原因仅归于离散动作。摘要支持误差扩散及累计误差有界条件。[一手摘要](https://arxiv.org/abs/1612.07287)。状态 VERIFIED。
3. Wu、Xiao、Gokmen、Fagbohungbe、Chen：初稿 2025-02-10，所引 v5 为 2026-01-13。支持器件脉冲更新、Residual Learning、有限响应粒度；不声称算法与 TC-CRP 等价。[版本化来源](https://arxiv.org/abs/2502.06309v5)。状态 VERIFIED。
4. Czaja、Na：2024-04-11 预印本，训练后量化、有限单位范数紧框架的一阶 Sigma-Delta。仅作结构来源，不搬用其界。[一手摘要](https://arxiv.org/abs/2404.08131)。状态 VERIFIED。
5. Islamov、As、Fatkhullin：Safe-EF，ICML 2025，PMLR 267:26542–26585，非光滑凸约束与收缩通信压缩。[官方 proceedings](https://proceedings.mlr.press/v267/islamov25a.html)。状态 VERIFIED。

核验不等于穷尽查新，也不核实本仓库的贡献原创性。报告中的排序间隙充分条件属于本轮初等推导，未据这五篇文献宣称其原创。
