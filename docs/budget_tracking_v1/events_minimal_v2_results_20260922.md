# 真实事件补证 v2：已完成，模型保持冻结

**DVS128 Gesture 的原始 A/CUM/H2 三臂、三个顺序种子和固定 J=168,960 终点已齐备。** 新训 7 个单元，精确复用 2 个旧检查点；固定 ridge 拟合 1 次；全部模型冻结后完成 10 次测试预测。独立审计通过。A 仍为默认方法，不据此次结果替换方法或继续调参。

## 主结果及其边界

以下为官方受试者互斥测试集 288 个片段的准确率，均值 ± 样本标准差，3 个顺序种子 101/211/307：

- **A：36.458 ± 2.842%**；逐种子为 39.583／34.028／35.764%，正确数 114／98／103。
- **CUM：40.394 ± 1.446%**；逐种子为 39.236／39.931／42.014%，正确数 113／115／121。
- **H2：41.435 ± 1.912%**；逐种子为 39.583／41.319／43.403%，正确数 114／119／125。
- 固定同特征实值 ridge：31.944%（92/288）；只作表示诊断，没有同整数或同修改预算保证，未调 lambda，不能当充分调优的最强线性基线。

全部测试预测均无最高分并列。每受试者的样本数和正确数已保存在各单元 test.json / summary.json 中；六位测试受试者分别有 36、24、60、48、60、60 个片段。种子只改变训练顺序，不改变训练/测试划分。

配对差值，以百分点计：

- CUM−A：均值 **+3.935**；逐种子 −0.347／+5.903／+6.250；描述性 95% t 区间 **[−5.288,+13.158]**。
- H2−A：均值 **+4.977**；逐种子 0.000／+7.292／+7.639；描述性区间 **[−5.739,+15.692]**。
- H2−CUM：均值 **+1.042**；逐种子 +0.347／+1.389／+1.389；描述性区间 **[−0.452,+2.536]**。

这些区间仅描述固定数据划分下的顺序随机性，未作多重比较校正，也不是受试者总体置信区间。记忆方法在本设置下平均更高，但样本量小、区间跨零，不能写成已确认的显著优势。H2−CUM 三个方向均正，却仍不足以确认独立增益；更不能反过来写成“扣除无额外收益”或两者等效。

![固定终点结果](../../snn_cuda/runs/budget_tracking_v1/events_minimal_v2_20260922/fixed_endpoint.png)

图中点为各顺序种子，短横线为均值；虚线为一次固定 ridge 诊断。另有同名 PDF 供论文制图使用。

## 数据、协议修订与复用披露

任务采用真实 DVS128 Gesture 原始事件、官方 23/6 名训练/测试受试者，1176/288 个标注片段。每片段取标注起点后第一秒，4×4 空间合并到 32×32，保留双极性每通道首事件，得到 2048 维整数延迟。保留每一标注区间、重复类别与第11类；不使用静态图像模拟事件，不把首事件表示称为完整手势动力学建模。原始数据来源、校验及 924 微秒时间回跳的处理见 [v1执行记录](events_minimal_execution_20260922.md)。

**必须在论文中披露修订：** 初始 v1 设 J337920、最多20轮；A seed101 达标，而 CUM seed101 只到 J302080，因此按事前规则关闭，未进行任何事件准确率评估。用户随后明确回复「那就执行下一步吧」，批准继续。v2 在这次训练预算可达性观察后、任何事件准确率评估前，将主终点设为 J168960，见 [修订协议](events_minimal_v2_protocol_20260922.md)。这是开发后的描述性事件补证，不能冒称 v1 的预定主终点通过或完全独立确认。

A/CUM seed101 复用旧轨迹在 J168960 的精确状态，其余7格用相同冻结驱动从零训练。两个旧检查点的原始字节副本与 SHA256 已保存；核心权重、记忆、累计需求、待提交配对、顺序和随机数状态保持一致，只有新阶段外层记录附加 v2 身份和原始来源。所有9格均在第7轮达到终点，消耗62–66批、7312–7824个样本；相同 J 不代表相同样本次数或总计算成本。

## 验证、资源和可复核产物

- Windows 事件相关合成测试 16 项通过；新增复用/终点检查在实际 WSL 环境 3 项通过。验证了直接训练到新终点与旧轨迹取点的一致性，并拒绝错误种子、协议、配置或顺序。
- 训练使用既有 WSL Python3.8.5 / torch2.4.1+cu121；现场检查 V2.4 已释放、RTX4050 无竞争计算作业，运行环境与复用产物一致。
- v2 正式训练/评估窗口 **5.989 秒 / 1800 秒**。v1 正式窗口另计 2.892 秒，两阶段合计约8.881秒；不含下载、CPU数据准备、合成测试、报告和产物审计。不是独立速度基准，不能据此宣称效率或能耗优势。
- 复用不使既有研究成本消失：v1 两次执行已经发生337920+302080=640000次修改；v2新训发生7×168960=1182720次修改。比较的是选定模型终点的等J，而非整个研究过程每个方法成本相等。
- 独立CPU检查9个预算检查点及9个末状态；复核10组保存预测、标签、受试者和正确数；整数、精确行和、边界、预算、CUM/H2记忆恒等式均通过。未重新调用模型预测。旧v1账本/协议、旧核心、源文件及数据缓存哈希未变。
- H2与CUM在三个同种子终点分别有7066／9620／3255个权重坐标不同，L1差23304／43784／6598；它们不是相同终态，但这不独立证明轨迹差异造成精度收益。

运行根目录：snn_cuda/runs/budget_tracking_v1/events_minimal_v2_20260922/。
核心证据为 protocol.json、source_snapshot/、ledger.json、summary.json、artifact_audit.json，以及每格 final.pt、test.json、test_predictions.pt；复用格另有 reused_original.pt。协议 SHA256 为 **305189c62d1dc711c6262aad032689644ae908dfe58daa6feea934a3f1570c02**。

## 对论文的具体影响

真实 events 的最小实验缺口已补齐。当前结果支持在明确约束和固定首次事件表示下报告三臂比较，并展示记忆机制可能改善平均精度；绝对精度仍有限，不能主张高性能手势识别或对已有深度SNN的优势。

结合图像等J确认，摘要中的“memory-based rules significantly outperform”应降为有限协议下的平均改善；“residual subtraction yields no additional accuracy gain”应改为**未建立跨任务一致的独立精度收益**。事件结果中的H2−CUM为正，图像中的差值随任务改变，不能把未显著解释为无效。本文不直接改写原摘要，也不改变主方法A。

当前建议是停止模型扩展，把时间转向论文结果、统计边界与方法段的一致性。整数/守恒/预算保证不受本次协议修订影响；未知的是收益的稳定性与幅度，不应靠截止前临时加种子、改编码或换终点消除不确定性。

可用于实验章节的英文段落（需同时附上上述修订说明）：

> On DVS128 Gesture, using a fixed first-event representation and the official subject-disjoint split, A, cumulative memory, and residual memory achieved 36.46%, 40.39%, and 41.44% mean test accuracy, respectively, across three training-order seeds at J=168,960 coordinate modifications. Residual memory exceeded cumulative memory by 1.04 percentage points on average, but the descriptive paired 95% interval ranged from -0.45 to 2.54 points. These limited results show higher mean accuracy with memory under this protocol, without establishing an independent benefit of residual subtraction. The budget was selected after a training-only reachability check, before any event-test accuracy was evaluated.
