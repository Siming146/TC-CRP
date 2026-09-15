# TC-CRP 最终结果表（同源矩阵：单一 commit，§6.64）

来源：`runs/gpt_plan/p3_signal_only/*.json`（共 92 个 run）

> 本表由 `snn_cuda/experiments/analyze_final.py` 自动生成。
> `静默/并列` 与 `每样本操作数` 对 argmax 判决**未测**，按 §10.2 标 `—`；
> 判决延迟是**外部测量**的常量（§6.49），不是本表算出来的。

| 数据集 | 特征源 | d | pairing | vote | center | bound | n | 测试 acc | 标准差 | 选轮 | val acc |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fmnist | frozen_lif | 1024 | signal_only | value | none | 48 | 5 | **0.7574** | 0.0056 | 37.6 | 0.7662 |
| fmnist | frozen_lif | 1024 | signal_only | value | none | 1e9 | 5 | **0.7598** | 0.0055 | 36.6 | 0.7674 |
| fmnist | frozen_lif | 1024 | topk | value | none | 48 | 5 | **0.7536** | 0.0035 | 34.0 | 0.7611 |
| fmnist | frozen_lif | 1024 | topk | value | none | 1e9 | 5 | **0.7516** | 0.0063 | 11.8 | 0.7608 |
| fmnist | raw_ttfs | 784 | signal_only | sta_levels | none | 48 | 5 | **0.5251** | 0.0426 | 11.8 | 0.5323 |
| fmnist | raw_ttfs | 784 | signal_only | value | none | 48 | 5 | **0.5510** | 0.0780 | 8.4 | 0.5575 |
| fmnist | raw_ttfs | 784 | signal_only | value | none | 1e9 | 5 | **0.6630** | 0.0050 | 59.4 | 0.6723 |
| fmnist | raw_ttfs | 784 | topk | value | none | 48 | 5 | **0.7800** | 0.0021 | 19.8 | 0.7871 |
| fmnist | raw_ttfs | 784 | topk | value | none | 1e9 | 5 | **0.7831** | 0.0057 | 72.4 | 0.7967 |
| mnist | frozen_lif | 1024 | signal_only | value | none | 48 | 5 | **0.8868** | 0.0015 | 34.0 | 0.8843 |
| mnist | frozen_lif | 1024 | signal_only | value | none | 1e9 | 5 | **0.8856** | 0.0028 | 48.8 | 0.8851 |
| mnist | frozen_lif | 1024 | topk | value | none | 48 | 5 | **0.8640** | 0.0032 | 4.4 | 0.8593 |
| mnist | frozen_lif | 1024 | topk | value | none | 1e9 | 5 | **0.8631** | 0.0029 | 7.0 | 0.8591 |
| mnist | raw_ttfs | 784 | signal_only | sta_levels | none | 48 | 5 | **0.8742** | 0.0030 | 13.2 | 0.8654 |
| mnist | raw_ttfs | 784 | signal_only | value | none | 48 | 5 | **0.8775** | 0.0080 | 7.8 | 0.8706 |
| mnist | raw_ttfs | 784 | signal_only | value | none | 1e9 | 5 | **0.8886** | 0.0029 | 67.8 | 0.8828 |
| mnist | raw_ttfs | 784 | topk | value | none | 48 | 7 | **0.8688** | 0.0032 | 13.9 | 0.8637 |
| mnist | raw_ttfs | 784 | topk | value | none | 1e9 | 5 | **0.8878** | 0.0033 | 45.0 | 0.8837 |

## 机制量与审计

| 数据集 | 特征源 | pairing | 成功转移 | 阻塞 | 阻塞率 | 无信号批 |
|---|---|---|---|---|---|---|
| fmnist | frozen_lif | signal_only | 118,705,783 | 135,939,337 | 0.534 | 0 |
| fmnist | frozen_lif | signal_only | 118,943,482 | 132,285,702 | 0.527 | 0 |
| fmnist | frozen_lif | topk | 237,212,453 | 21,261,659 | 0.082 | 0 |
| fmnist | frozen_lif | topk | 258,266,624 | 0 | 0.000 | 0 |
| fmnist | raw_ttfs | signal_only | 7,318,283 | 256,201,333 | 0.972 | 0 |
| fmnist | raw_ttfs | signal_only | 9,862,202 | 253,593,414 | 0.963 | 0 |
| fmnist | raw_ttfs | signal_only | 31,665,183 | 227,750,113 | 0.878 | 0 |
| fmnist | raw_ttfs | topk | 162,213,775 | 93,926,257 | 0.367 | 0 |
| fmnist | raw_ttfs | topk | 254,399,104 | 0 | 0.000 | 0 |
| mnist | frozen_lif | signal_only | 94,527,467 | 127,080,469 | 0.573 | 4 |
| mnist | frozen_lif | signal_only | 90,685,101 | 127,437,011 | 0.584 | 6 |
| mnist | frozen_lif | topk | 186,910,978 | 65,579,646 | 0.260 | 0 |
| mnist | frozen_lif | topk | 247,479,552 | 0 | 0.000 | 0 |
| mnist | raw_ttfs | signal_only | 29,618,028 | 225,521,428 | 0.884 | 0 |
| mnist | raw_ttfs | signal_only | 39,101,641 | 213,231,927 | 0.845 | 0 |
| mnist | raw_ttfs | signal_only | 41,568,731 | 199,739,301 | 0.828 | 0 |
| mnist | raw_ttfs | topk | 134,026,384 | 221,255,280 | 0.623 | 0 |
| mnist | raw_ttfs | topk | 243,749,248 | 0 | 0.000 | 0 |

## 兑现率与实现代价

| 数据集 | 特征源 | pairing | 测试 acc | 特征上界 | 兑现率 | 闭式上界 | 参数量 | 位宽 | 用训练集统计 | Python/浮点承载 | 墙钟(s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fmnist | frozen_lif | signal_only | 0.7574 | 0.7987 | 94.8% | 0.79 | 10,240 | 7 bit | 否 | 否（纯整数） | 135 |
| fmnist | frozen_lif | signal_only | 0.7598 | 0.7987 | 95.1% | 0.79 | 10,240 | 10 bit | 否 | 否（纯整数） | 90 |
| fmnist | frozen_lif | topk | 0.7536 | 0.7987 | 94.3% | 0.79 | 10,240 | 7 bit | 否 | 否（纯整数） | 88 |
| fmnist | frozen_lif | topk | 0.7516 | 0.7987 | 94.1% | 0.79 | 10,240 | 12 bit | 否 | 否（纯整数） | 85 |
| fmnist | raw_ttfs | signal_only | 0.5251 | — | — | — | 7,840 | 7 bit | 否 | 否（纯整数） | 104 |
| fmnist | raw_ttfs | signal_only | 0.5510 | — | — | — | 7,840 | 7 bit | 否 | 否（纯整数） | 98 |
| fmnist | raw_ttfs | signal_only | 0.6630 | — | — | — | 7,840 | 12 bit | 否 | 否（纯整数） | 99 |
| fmnist | raw_ttfs | topk | 0.7800 | — | — | — | 7,840 | 7 bit | 否 | 否（纯整数） | 76 |
| fmnist | raw_ttfs | topk | 0.7831 | — | — | — | 7,840 | 15 bit | 否 | 否（纯整数） | 77 |
| mnist | frozen_lif | signal_only | 0.8868 | 0.8898 | 99.7% | 0.8957 | 10,240 | 7 bit | 否 | 否（纯整数） | 111 |
| mnist | frozen_lif | signal_only | 0.8856 | 0.8898 | 99.5% | 0.8957 | 10,240 | 9 bit | 否 | 否（纯整数） | 72 |
| mnist | frozen_lif | topk | 0.8640 | 0.8898 | 97.1% | 0.8957 | 10,240 | 7 bit | 否 | 否（纯整数） | 123 |
| mnist | frozen_lif | topk | 0.8631 | 0.8898 | 97.0% | 0.8957 | 10,240 | 12 bit | 否 | 否（纯整数） | 118 |
| mnist | raw_ttfs | signal_only | 0.8742 | — | — | — | 7,840 | 7 bit | 否 | 否（纯整数） | 100 |
| mnist | raw_ttfs | signal_only | 0.8775 | — | — | — | 7,840 | 7 bit | 否 | 否（纯整数） | 99 |
| mnist | raw_ttfs | signal_only | 0.8886 | — | — | — | 7,840 | 12 bit | 否 | 否（纯整数） | 84 |
| mnist | raw_ttfs | topk | 0.8688 | — | — | — | 7,840 | 7 bit | 否 | 否（纯整数） | 98 |
| mnist | raw_ttfs | topk | 0.8878 | — | — | — | 7,840 | 16 bit | 否 | 否（纯整数） | 88 |

## 确定性审计

| 数据集 | 特征源 | pairing | 行和 max\|·\| | max\|W\| | 权重 sha256 前 12 位（每 run） |
|---|---|---|---|---|---|
| fmnist | frozen_lif | signal_only | 0 | 48 | cc9d9ff16f26 b2aebc90ca56 b5134d3ad037 812e2eccb4fe 310567fd6ff8 |
| fmnist | frozen_lif | signal_only | 0 | 383 | c7e6ba336e19 bb8788ebda0a 0040a0fbc273 4587a543a17c 6b30184621c1 |
| fmnist | frozen_lif | topk | 0 | 48 | 8ee0c8add5c0 ab1a51c38853 83830ddc0d23 01769a25806b 5647f81cf0e2 |
| fmnist | frozen_lif | topk | 0 | 1309 | 43cb98d76240 a6aedd91b958 7b513e4fa63c afc1571eb85a 0921b4c90e77 |
| fmnist | raw_ttfs | signal_only | 0 | 48 | f42ec3f31a94 67e935bf7772 669b7459bfac 0053e1022d92 8cfe6b04156e |
| fmnist | raw_ttfs | signal_only | 0 | 48 | 5de8492bf217 464ee4974be6 16da00cda9af 935683ae735c 09d6a6d23712 |
| fmnist | raw_ttfs | signal_only | 0 | 1967 | 778220c99e1c bb8c32618193 e79d469cb10d 61fc0b47f4a0 a90506a041e9 |
| fmnist | raw_ttfs | topk | 0 | 48 | 042fe8a1a99c b751fc1856d7 79af0b93d1ed 19bbe6f8eee9 032b5e521de8 |
| fmnist | raw_ttfs | topk | 0 | 13900 | 9b06004dd9b5 78ef2ba36ff9 ac020841e511 0d4eb99f8b4c c106f95f3335 |
| mnist | frozen_lif | signal_only | 0 | 48 | 218d2f13df6b a1f2cf6a965f 96668d859907 d415d21406de 1cf39a2fa713 |
| mnist | frozen_lif | signal_only | 0 | 218 | e9e52fb8be23 6c0c8eab94e0 acd60e68a0df 74eb52447cf6 88fd179795a3 |
| mnist | frozen_lif | topk | 0 | 48 | b14c75e01c5d 747406958fbd 6ef42e9c8e5c debcf2a330af 0ebc0f86da6a |
| mnist | frozen_lif | topk | 0 | 1604 | 9db4373cd3c0 6813e703f7a4 7d803f69f421 0fdd3f3af4e4 3d04a7d7ffad |
| mnist | raw_ttfs | signal_only | 0 | 48 | b8205f649b57 b7f8ce6d2345 ab22b6216018 71b12238f861 4c87880580c9 |
| mnist | raw_ttfs | signal_only | 0 | 48 | 16d424aa3941 ba4aa43768a1 0d1e2eedf64e acd6108f5a5b f9fabd23acf7 |
| mnist | raw_ttfs | signal_only | 0 | 1026 | 8ce988acdca6 19979eaafedd dcea1bcaa9b1 63b87fc9e2e8 2903ed4bd23d |
| mnist | raw_ttfs | topk | 0 | 48 | 5a45003fcbec 0f57592cf675 6b5e6c267c83 0fddc8cb0e56 c2ccf9422f54 5a45003fcbec 6b5e6c267c83 |
| mnist | raw_ttfs | topk | 0 | 19168 | 94ac405ca451 ffa0d98e65f8 715e2e2cb1fe d36c3e680688 f89e058459eb |

## 判决延迟（外部常量，§6.49）

* 严格 TTFS 判决中位延迟：**169 步**（有早退）；
* argmax 判决延迟：**1024 步**（必须等到窗口结束）；
* 比值 **6.1×**。

> 这两个数字**不在 run JSON 里**，是 §6.49 单独测量的；引用时必须标注来源。
