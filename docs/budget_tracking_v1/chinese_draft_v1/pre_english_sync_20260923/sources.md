# 中文草稿来源索引

> 2026-09-23：按用户授权更新摘要并生成 ICLR 2027 中文 PDF。摘要的四处证据限定、官方模板来源及逐页验收见 [PDF 说明](pdf_build/README.md)。下文 C1–C6/E1–E4 的实验来源不变，没有新增结果或检验。

日期：2026-09-22。对应 [draft_zh.md](draft_zh.md)。本文件记录科学主张、原始数字和实际采用文献的来源；文献核查为定向核查，不是穷尽查新。所有统计整理只读取已有 JSON，不加载模型、不产生预测、不更改原检验。

## 1. 方法及主张 C1–C6

规范入口为 [对齐契约](../alignment_contract_20260922.md)、[核心冻结](../core_freeze_v1_20260922.md) 与 [紧凑公式](../core_method_v1_20260922.tex)。若未来改方法，必须另作版本，不能追改本稿所引用的实验身份。

- **C1，合法单位动作与条件性逐行最优：** 正文第 3–4 节及附录 A。直接实现为 [tc_crp_core.py](../../../snn_cuda/snn_cuda/tc_crp_core.py) 中 `vote_batch`、`centered_demand`、`begin_batch`、`advance`，及 [pairing.py](../../../snn_cuda/snn_cuda/pairing.py) 中 `topk_pairs`。活跃门是 V 非零，末 k 项不反转，边界删整对、不补选，预算取完整配对前缀。整数/行和/界/历史预算保证不等于分类收敛；最大内积保证不含边界阻塞和预算前缀截断。此前 [verification.json](../../../snn_cuda/runs/budget_tracking_v1/core_freeze_v1_20260922/verification.json) 记录 44 项合成 CPU 检查；本次不重跑。
- **C2，记忆方法均值更高：** 正文 5.2 与 5.4；E1/E2 的各方法固定测试终点均值支持。图像六项预定同时区间没有确认显著改善，不能只援引均值或未校正区间。
- **C3，扣除改变轨迹：** 正文 5.3；E3 的共同外生 V 排除投票输入不同。`W 或配对不同` 不擅自缩写为每一步 W 都不同，更不推导精度变化原因。
- **C4，额外精度优势未建立：** 正文 5.2、5.4、6；E1/E2 的 H2−CUM 均值符号及区间。图像同时区间未排除至少 0.5 pp 的收益，也没有证明 ±0.5 pp 等效；“未建立”不是“否定”。
- **C5，近邻参照没有支持精度优势：** 正文 5.5；E4 五方法的最佳验证值。`float_linear_free` 实际作行中心化；旧元数据 `same_feature_ceiling` 不是上界证明。浮点实现的感知机不能仅凭 dtype 就被称为非整数数值更新。
- **C6，真实事件最小补证：** 正文 5.4、附录 B；E2 原始数据、受试者划分和首事件表示。结果只覆盖该表示、三个顺序种子及修订后预算，不能声称完整时序建模或独立大规模确认。

## 2. E1：图像固定 J 测试

入口：[协议](../equal_j_protocol_v1_20260922.md)、[结果说明](../equal_j_results_20260922.md)、[原始运行目录](../../../snn_cuda/runs/budget_tracking_v1/equal_j_v1_20260922/)。

- 方法 A/CUM/H2；任务 `mnist`/`fmnist`；种子 101/211/307/401/503。逐格路径模板为该目录下 `{method}/{dataset}/seed_{seed}/test.json` 与 `result.json`。
- 表 1 与附录 C 原值：`test.json.metrics.accuracy`，分母 `metrics.n=10000`，`metrics.correct`；均值与样本 SD 从五个准确率计算（乘 100）。交叉核对 `artifact_audit.json.final_rows` 和 [证据核对](../../../snn_cuda/runs/budget_tracking_v1/alignment_20260922/evidence_audit.json) 的 `image_cells`。
- 表 2：`summary.json.primary_contrasts` 及上述证据核对的 `image_contrasts`，用 `mean` 与 `simultaneous_ci` 乘 100 得 pp。直接沿用原区间，不重估临界值、不改主判定。`ci95` 不作为主文确认区间。
- 附录 C 成本：逐格 `result.json.samples_seen`、`vote_calls`、`elapsed_seconds`。计时边界参见 [run_equal_j_confirmation.py](../../../snn_cuda/snn_cuda/experiments/run_equal_j_confirmation.py) 的 `one_run`/`persist`：计时起于训练状态建立或恢复后，累计到保存前；含训练、已发生的验证和先前存盘开销，不含特征准备和后续集中测试，也不是纯内核时间。
- 图 1：[primary_contrasts.png](../../../snn_cuda/runs/budget_tracking_v1/equal_j_v1_20260922/primary_contrasts.png)。已查看图像：灰点是逐种子差，蓝点/误差棒是均值/Bonferroni 同时区间，实线 0，虚线 +0.5 pp。未重新生成或修改图像。
- 协议 SHA256：`5d79f95f42936cd68f89767221dccca399a136d7e8df05fdfa9042920585ec37`。主终点 J=12,748,800，另外两个验证点不用于重新选主终点。
- 限制：历史测试使用；种子同时影响训练/验证划分和训练顺序；同 J 不配平样本暴露、投票次数、时间。

## 3. E2：真实事件描述性测试

入口：[v2 协议](../events_minimal_v2_protocol_20260922.md)、[v2 结果](../events_minimal_v2_results_20260922.md)、[v1 停止记录](../events_minimal_results_20260922.md)、[v2 目录](../../../snn_cuda/runs/budget_tracking_v1/events_minimal_v2_20260922/)。

- 表 4/5 与附录 C：`summary.json.methods.{method}` 的 `accuracies`/`mean`/`sample_sd`；`contrasts.{contrast}.mean`/`descriptive_ci95`；`cells` 和各格 `test.json` 的 `correct`、`n`；ridge 用 `ridge.accuracy`/`correct`/`n`，不人为添加 SD。
- [data_manifest.json](../../../snn_cuda/runs/budget_tracking_v1/events_minimal_v1_20260922/data_manifest.json) 与固定编码记录支持 1176/288 片段、23/6 受试者、首秒、32×32×2。全部标注行保留，包括类别 8 的重复手臂滚动段和类别 11 other；测试类别 8 有 48 段，其余各 24，不能写成均衡 11 类各 24。
- [run_events_minimal.py](../../../snn_cuda/snn_cuda/experiments/run_events_minimal.py) 的 `ridge_fit`：特征除以 1024 并逐样本中心化，one-hot 目标，λ=1，权重拟合后逐行中心化。它是实值行零和参照，不满足整数单位动作和等 J 限制。
- v1 账本保留 `not_reached`；CUM seed101 到 20 轮 J=302080，小于原目标 337920；修订前验证和测试均为 0。v2 的两格复用、七格新训与 ridge 一次拟合见 v2 账本/协议；不能将复用格标成新拟合。
- 图 2：[fixed_endpoint.png](../../../snn_cuda/runs/budget_tracking_v1/events_minimal_v2_20260922/fixed_endpoint.png)。已查看：每方法三个种子点和均值横线；虚线为单次 ridge，没有置信区间误差棒。
- 协议 SHA256：`305189c62d1dc711c6262aad032689644ae908dfe58daa6feea934a3f1570c02`。J=168960。描述性配对 t 区间不作多重校正，也不反映受试者总体抽样不确定性。

## 4. E3 / E4：机械作用与近邻

**E3：** [mechanism_checks.md](../../publication_v23/mechanism_checks.md)、[frozen_sequence/summary.json](../../../snn_cuda/runs/publication_v23/frozen_sequence/summary.json)。正文表 3 直接引用两个任务各 32 批的汇总：首步一致，31/32 步 W 或配对不同，终态 L1 差 4008/604；各 40832 对，故 J=81664。输入由 A 的 seed2026 早期训练产生。这里不是 `budget_tracking_v1/frozen_sequence` 中的 S-* 标定实验。

**E4：** [V2.4 完整结果](../../publication_v24/compare_efficiency/results.md)、[P1 原始目录](../../../snn_cuda/runs/publication_v24/compare_efficiency/P1/)。路径 `{method}/{dataset}/seed_{seed}.json`；种子 2026/1/2。表 6 由 `selected_val_acc` 乘 100 后三种子平均；附录给原值。核对 `selected_test_acc=null`、`call_counts.test_eval_calls=0`、`metric_kind=unique_max_argmax`、同种子特征及划分哈希一致。20 轮内最佳验证，非固定测试、非等 J；不与 E1 混表。这里只报告该面板已实现的比较，不把不同架构 P2 外部方法结果拼入排名。训练规则来自 [run_accuracy_efficiency.py](../../../snn_cuda/snn_cuda/experiments/run_accuracy_efficiency.py)：浮点线性用行中心化参数化、批均值多类 hinge、SGD 学习率 0.001；感知机按活跃行直接 W+=V，没有单位配对限制。

**输入编码：** [encoding.py](../../../snn_cuda/snn_cuda/encoding.py) 的 `quantized_latency_times`/`quantized_latency_first` 与 [run_publication_v22.py](../../../snn_cuda/snn_cuda/experiments/run_publication_v22.py) 的 `encoding_identity`/`_encode_loader`：T=1024、256 级、亮像素先发，正灰度 v 映射为 4(255−v)+1，零灰度用静默哨兵 1024。正文附录 B.1 依据实际代码展开，未使用其他 `latency` 编码函数的 round 公式。

## 5. 文献核查记录

正文参考文献使用下列稳定键，题名、作者、年份和支持范围已核对。一手出版页/作者提交页的摘要只支持相应方法概述，不在未读证明的情况下搬用收敛定理。

- **BIO98**：Turrigiano、Leslie、Desai、Rutherford、Nelson，1998，*Activity-dependent scaling of quantal amplitude in neocortical neurons*，Nature 391:892–896。[出版页](https://www.nature.com/articles/36103)；[作者论文摘要的 PubMed 记录](https://pubmed.ncbi.nlm.nih.gov/9495341/)。核对出版元数据和摘要；支持活动依赖的突触强度调节。出版页直接打开受限，未声称核读全文；不支持等距整数、带符号代数行和或本模型的必然性。
- **CS03**：Koby Crammer、Yoram Singer，2003，*Ultraconservative Online Algorithms for Multiclass Problems*，JMLR 3:951–991。[原文 PDF](https://jmlr.org/papers/volume3/crammer03a/crammer03a.pdf)。核对原文印刷页 956–957 的多类更新，尤其正确类加 x、最高分错误类减 x 的 max-score 规则。只支持信号来源关联，不把在线逐例规则等同于本文冻结 W 的整批执行，也不迁移其错误界。
- **SIGN18**：Jeremy Bernstein、Yu-Xiang Wang、Kamyar Azizzadenesheli、Animashree Anandkumar，2018，*signSGD: Compressed Optimisation for Non-Convex Problems*，ICML / PMLR 80:560–569。[正式出版页](https://proceedings.mlr.press/v80/bernstein18a.html)。核对摘要与书目信息；支持按坐标传递梯度符号的通信压缩，不支持“仅修改少量坐标”。
- **EF19**：Sai Praneeth Karimireddy、Quentin Rebjock、Sebastian Stich、Martin Jaggi，2019，*Error Feedback Fixes SignSGD and other Gradient Compression Schemes*，ICML / PMLR 97:3252–3261。[正式出版页](https://proceedings.mlr.press/v97/karimireddy19a.html)。核对摘要与出版信息；支持保存并反馈压缩误差的一般思想，不给本文排序执行器提供现成分类收敛保证。
- **SAFE25**：Rustem Islamov、Yarden As、Ilyas Fatkhullin，2025，*Safe-EF: Error Feedback for Non-smooth Constrained Optimization*，ICML / PMLR 267:26542–26585。[正式出版页](https://proceedings.mlr.press/v267/islamov25a.html)。核对摘要和书目信息；支持非光滑约束优化已有 EF 工作，其摘要明确涉及收缩压缩器；不声称本文满足其假设。
- **DA26**：Yuan Gao、Anton Rodomanov、Jeremy Rack、Sebastian Stich，2026，*Composite Optimization with Error Feedback: the Dual Averaging Approach*，ICLR 2026。[正式论文页](https://proceedings.iclr.cc/paper_files/paper/2026/hash/9c36622e6715fae7452af3914f55bef7-Abstract-Conference.html)。核对正式摘要、作者和会议身份；支持对偶平均与 EControl 结合处理复合目标，不能宣称“带约束残差记忆”本身全新。
- **NITRO25**：Alberto Pirillo、Luca Colombo、Manuel Roveri，*NITRO-D: Native Integer-only Training of Deep Convolutional Neural Networks*，ECAI 2025；预印本始于 2024，本稿采用 2025-12-03 v3。[作者提交 v3](https://arxiv.org/abs/2407.11698v3)。核对摘要、版本及会议/DOI 元数据；支持使用局部误差信号和 IntegerSGD 的整数 CNN 训练，排除“既有训练均不能处理整数”的泛化表述。
- **EP21**：Timo C. Wunderlich、Christian Pehle，2021，*Event-Based Backpropagation can compute Exact Gradients for Spiking Neural Networks*。[作者提交 v3](https://arxiv.org/abs/2009.08378v3)，[期刊 DOI](https://doi.org/10.1038/s41598-021-91786-z)。核对作者摘要与 DOI；EventProp 用伴随法和跳跃条件计算精确梯度，不能归入替代梯度。PMC 入口本次遇到验证页，以作者提交版本为核查来源。
- **MN98**：Yann LeCun、Léon Bottou、Yoshua Bengio、Patrick Haffner，1998，*Gradient-Based Learning Applied to Document Recognition*，Proceedings of the IEEE 86(11):2278–2324。[作者书目页](https://bottou.org/papers/lecun-98h)。核对作者页面书目；用作 MNIST 来源，本文实际样本数与划分仍以本地缓存和协议为准。
- **FM17**：Han Xiao、Kashif Rasul、Roland Vollgraf，2017，*Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*。[作者提交页](https://arxiv.org/abs/1708.07747)。核对作者、摘要和版本；支持数据集来源、28×28 图像和 10 类，不把原始 60000 训练集当成本文实际训练量。
- **DVS17**：Arnon Amir 等，2017，*A Low Power, Fully Event-Based Gesture Recognition System*，CVPR:7243–7252。[正式论文页](https://openaccess.thecvf.com/content_cvpr_2017/html/Amir_A_Low_Power_CVPR_2017_paper.html)。核对正式作者列表、题名、页码、摘要；支持 DVS Gesture 来源。本文首秒池化规则及片段计数来自本地原始数据审计，不援引该论文的硬件能耗作为 TC-CRP 结果。

## 6. 文档核对与构建说明

原始文件身份入口为 [evidence_audit.json](../../../snn_cuda/runs/budget_tracking_v1/alignment_20260922/evidence_audit.json)，其中 `input_sha256` 覆盖本次写作所沿用的 198 个输入。写作结束再次核对这些身份，结果记录在 [self_check.md](self_check.md)。记录保持相对仓库路径，工作区绝对根为 `D:\works\tc_crp`，避免混入另一份 WSL 历史检出。

正文图片直接引用原 PNG；没有图像编辑、重新计算曲线或运行模型。附录表格从保存的 JSON 原值整理；均值和样本 SD 是描述性重算，所有置信区间沿用已经冻结的结果。Markdown 交付不含 LaTeX/PDF，因此半页排版、字号、分页与匿名投稿模板尚未验收。
