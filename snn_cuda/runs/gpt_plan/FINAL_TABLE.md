# TC-CRP 最终结果表（自动生成）

来源：`runs/gpt_plan/p3_signal_only/*.json`, `runs/gpt_plan/p1_architecture/*/*.json`（共 87 个 run）

> 本表由 `snn_cuda/experiments/analyze_final.py` 自动生成。
> `静默/并列` 与 `每样本操作数` 对 argmax 判决**未测**，按 §10.2 标 `—`；
> 判决延迟是**外部测量**的常量（§6.49），不是本表算出来的。

| 数据集 | 特征源 | d | pairing | vote | center | bound | n | 测试 acc | 标准差 | 选轮 | val acc |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fmnist | frozen_lif | 784 | topk | value | none | 48 | 5 | **0.7468** | 0.0047 | 4.8 | 0.7551 |
| fmnist | frozen_lif | 1024 | signal_only | value | none | 48 | 5 | **0.7574** | 0.0056 | 37.6 | 0.7662 |
| fmnist | frozen_lif | 1024 | topk | value | none | 48 | 5 | **0.7536** | 0.0035 | 34.0 | 0.7611 |
| fmnist | raw_ttfs | 784 | signal_only | sta_levels | none | 48 | 5 | **0.5251** | 0.0426 | 11.8 | 0.5323 |
| fmnist | raw_ttfs | 784 | signal_only | value | none | 48 | 5 | **0.5510** | 0.0780 | 8.4 | 0.5575 |
| fmnist | raw_ttfs | 784 | signal_only | value | none | 1e9 | 5 | **0.6630** | 0.0050 | 59.4 | 0.6723 |
| fmnist | raw_ttfs | 784 | topk | value | none | 48 | 5 | **0.7800** | 0.0021 | 19.8 | 0.7871 |
| fmnist | trained_lif | 1024 | topk | value | none | 48 | 5 | **0.6075** | 0.0092 | 31.8 | 0.6178 |
| mnist | frozen_lif | 784 | topk | value | none | 48 | 5 | **0.8647** | 0.0110 | 16.6 | 0.8628 |
| mnist | frozen_lif | 1024 | signal_only | value | none | 48 | 5 | **0.8868** | 0.0015 | 34.0 | 0.8843 |
| mnist | frozen_lif | 1024 | topk | value | none | 48 | 6 | **0.8643** | 0.0030 | 4.2 | 0.8597 |
| mnist | frozen_lif | 1024 | topk | value | none | 1e9 | 1 | **0.8608** | 0.0000 | 3.0 | 0.8566 |
| mnist | raw_ttfs | 784 | signal_only | sta_levels | none | 48 | 5 | **0.8742** | 0.0030 | 13.2 | 0.8654 |
| mnist | raw_ttfs | 784 | signal_only | value | none | 48 | 5 | **0.8775** | 0.0080 | 7.8 | 0.8706 |
| mnist | raw_ttfs | 784 | signal_only | value | none | 1e9 | 5 | **0.8886** | 0.0029 | 67.8 | 0.8828 |
| mnist | raw_ttfs | 784 | topk | value | none | 48 | 7 | **0.8689** | 0.0041 | 8.4 | 0.8621 |
| mnist | raw_ttfs | 784 | topk | value | none | 1e9 | 1 | **0.8830** | 0.0000 | 50.0 | 0.8827 |
| mnist | raw_ttfs | 784 | — | value | none | 48 | 2 | **0.8681** | 0.0028 | 5.0 | 0.8590 |
| mnist | trained_lif | 1024 | topk | value | none | 48 | 5 | **0.8343** | 0.0047 | 11.2 | 0.8333 |

## 机制量与审计

| 数据集 | 特征源 | pairing | 成功转移 | 阻塞 | 阻塞率 | 无信号批 |
|---|---|---|---|---|---|---|
| fmnist | frozen_lif | topk | 243,837,722 | 15,680,998 | 0.060 | 0 |
| fmnist | frozen_lif | signal_only | 118,705,783 | 135,939,337 | 0.534 | 0 |
| fmnist | frozen_lif | topk | 237,212,453 | 21,261,659 | 0.082 | 0 |
| fmnist | raw_ttfs | signal_only | 7,318,283 | 256,201,333 | 0.972 | 0 |
| fmnist | raw_ttfs | signal_only | 9,862,202 | 253,593,414 | 0.963 | 0 |
| fmnist | raw_ttfs | signal_only | 31,665,183 | 227,750,113 | 0.878 | 0 |
| fmnist | raw_ttfs | topk | 162,213,775 | 93,926,257 | 0.367 | 0 |
| fmnist | trained_lif | topk | 233,887,156 | 31,303,628 | 0.118 | 0 |
| mnist | frozen_lif | topk | 222,632,846 | 28,240,370 | 0.113 | 0 |
| mnist | frozen_lif | signal_only | 94,527,467 | 127,080,469 | 0.573 | 4 |
| mnist | frozen_lif | topk | 224,244,251 | 78,692,325 | 0.260 | 0 |
| mnist | frozen_lif | topk | 49,479,424 | 0 | 0.000 | 0 |
| mnist | raw_ttfs | signal_only | 29,618,028 | 225,521,428 | 0.884 | 0 |
| mnist | raw_ttfs | signal_only | 39,101,641 | 213,231,927 | 0.845 | 0 |
| mnist | raw_ttfs | signal_only | 41,568,731 | 199,739,301 | 0.828 | 0 |
| mnist | raw_ttfs | topk | 171,182,005 | 185,120,715 | 0.520 | 0 |
| mnist | raw_ttfs | topk | 48,645,248 | 0 | 0.000 | 0 |
| mnist | raw_ttfs | — | 63,103,967 | 39,065,889 | — | 0 |
| mnist | trained_lif | topk | 231,801,978 | 25,804,678 | 0.100 | 0 |

## 兑现率与实现代价

| 数据集 | 特征源 | pairing | 测试 acc | 特征上界 | 兑现率 | 闭式上界 | 参数量 | 位宽 | 用训练集统计 | Python/浮点承载 | 墙钟(s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fmnist | frozen_lif | topk | 0.7468 | — | — | — | 7,840 | 7 bit | 否 | 否（纯整数） | 149 |
| fmnist | frozen_lif | signal_only | 0.7574 | 0.7987 | 94.8% | 0.79 | 10,240 | 7 bit | 否 | 否（纯整数） | 135 |
| fmnist | frozen_lif | topk | 0.7536 | 0.7987 | 94.3% | 0.79 | 10,240 | 7 bit | 否 | 否（纯整数） | 166 |
| fmnist | raw_ttfs | signal_only | 0.5251 | — | — | — | 7,840 | 7 bit | 否 | 否（纯整数） | 104 |
| fmnist | raw_ttfs | signal_only | 0.5510 | — | — | — | 7,840 | 7 bit | 否 | 否（纯整数） | 98 |
| fmnist | raw_ttfs | signal_only | 0.6630 | — | — | — | 7,840 | 12 bit | 否 | 否（纯整数） | 99 |
| fmnist | raw_ttfs | topk | 0.7800 | — | — | — | 7,840 | 7 bit | 否 | 否（纯整数） | 126 |
| fmnist | trained_lif | topk | 0.6075 | — | — | — | 10,240 | 7 bit | 否 | 否（纯整数） | 1643 |
| mnist | frozen_lif | topk | 0.8647 | — | — | — | 7,840 | 7 bit | 否 | 否（纯整数） | 134 |
| mnist | frozen_lif | signal_only | 0.8868 | 0.8898 | 99.7% | 0.8957 | 10,240 | 7 bit | 否 | 否（纯整数） | 111 |
| mnist | frozen_lif | topk | 0.8643 | 0.8898 | 97.1% | 0.8957 | 10,240 | 7 bit | 否 | 否（纯整数） | 130 |
| mnist | frozen_lif | topk | 0.8608 | 0.8898 | 96.7% | 0.8957 | 10,240 | 10 bit | 否 | 否（纯整数） | 120 |
| mnist | raw_ttfs | signal_only | 0.8742 | — | — | — | 7,840 | 7 bit | 否 | 否（纯整数） | 100 |
| mnist | raw_ttfs | signal_only | 0.8775 | — | — | — | 7,840 | 7 bit | 否 | 否（纯整数） | 99 |
| mnist | raw_ttfs | signal_only | 0.8886 | — | — | — | 7,840 | 12 bit | 否 | 否（纯整数） | 84 |
| mnist | raw_ttfs | topk | 0.8689 | — | — | — | 7,840 | 7 bit | 否 | 否（纯整数） | 104 |
| mnist | raw_ttfs | topk | 0.8830 | — | — | — | 7,840 | 15 bit | 否 | 否（纯整数） | 98 |
| mnist | raw_ttfs | — | 0.8681 | — | — | — | 7,840 | 7 bit | 否 | 否（纯整数） | 72 |
| mnist | trained_lif | topk | 0.8343 | — | — | — | 10,240 | 7 bit | 否 | 否（纯整数） | 898 |

## 确定性审计

| 数据集 | 特征源 | pairing | 行和 max\|·\| | max\|W\| | 权重 sha256 前 12 位（每 run） |
|---|---|---|---|---|---|
| fmnist | frozen_lif | topk | 0 | 48 | 866023c6cc99 40ee49d5c595 6b030005237e 6151ef0704fb 6d9284417b09 |
| fmnist | frozen_lif | signal_only | 0 | 48 | cc9d9ff16f26 b2aebc90ca56 b5134d3ad037 812e2eccb4fe 310567fd6ff8 |
| fmnist | frozen_lif | topk | 0 | 48 | 8ee0c8add5c0 ab1a51c38853 83830ddc0d23 01769a25806b 5647f81cf0e2 |
| fmnist | raw_ttfs | signal_only | 0 | 48 | f42ec3f31a94 67e935bf7772 669b7459bfac 0053e1022d92 8cfe6b04156e |
| fmnist | raw_ttfs | signal_only | 0 | 48 | 5de8492bf217 464ee4974be6 16da00cda9af 935683ae735c 09d6a6d23712 |
| fmnist | raw_ttfs | signal_only | 0 | 1967 | 778220c99e1c bb8c32618193 e79d469cb10d 61fc0b47f4a0 a90506a041e9 |
| fmnist | raw_ttfs | topk | 0 | 48 | 042fe8a1a99c b751fc1856d7 79af0b93d1ed 19bbe6f8eee9 032b5e521de8 |
| fmnist | trained_lif | topk | 0 | 48 | 655a26e81f12 a9b883eaba13 f0c695e0317d eb6401a7a1cf caf884907216 |
| mnist | frozen_lif | topk | 0 | 48 | 8b15f9a15a00 0196ddef8c93 b46f519a2343 5a0a32326cbe 86c427b1c78f |
| mnist | frozen_lif | signal_only | 0 | 48 | 218d2f13df6b a1f2cf6a965f 96668d859907 d415d21406de 1cf39a2fa713 |
| mnist | frozen_lif | topk | 0 | 48 | 6ef42e9c8e5c b14c75e01c5d 747406958fbd 6ef42e9c8e5c debcf2a330af 0ebc0f86da6a |
| mnist | frozen_lif | topk | 0 | 317 | 7d803f69f421 |
| mnist | raw_ttfs | signal_only | 0 | 48 | b8205f649b57 b7f8ce6d2345 ab22b6216018 71b12238f861 4c87880580c9 |
| mnist | raw_ttfs | signal_only | 0 | 48 | 16d424aa3941 ba4aa43768a1 0d1e2eedf64e acd6108f5a5b f9fabd23acf7 |
| mnist | raw_ttfs | signal_only | 0 | 1026 | 8ce988acdca6 19979eaafedd dcea1bcaa9b1 63b87fc9e2e8 2903ed4bd23d |
| mnist | raw_ttfs | topk | 0 | 48 | 5a45003fcbec 6b5e6c267c83 5a45003fcbec 6b5e6c267c83 b7495e233936 30a62a2054f5 b90d81df0b34 |
| mnist | raw_ttfs | topk | 0 | 12685 | 715e2e2cb1fe |
| mnist | raw_ttfs | — | 0 | 48 | 989915082413 c42b2123a3a2 |
| mnist | trained_lif | topk | 0 | 48 | f30a8c6ec2fa df86a00ed03e c28c1c95df00 fdef108a0490 290e7d47f8b3 |

## 判决延迟（外部常量，§6.49）

* 严格 TTFS 判决中位延迟：**169 步**（有早退）；
* argmax 判决延迟：**1024 步**（必须等到窗口结束）；
* 比值 **6.1×**。

> 这两个数字**不在 run JSON 里**，是 §6.49 单独测量的；引用时必须标注来源。
