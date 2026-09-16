# STA-HTSL 证据状态矩阵

> 更新：2026-09-09。`implemented` 仅表示代码存在；不等于实验支持。主线数字见 `experiment_result.md`。自动测试条数不要按历史「50 / 64」引用，以当次 `pytest` 为准。全时步线不在本表，见 `spike_rt/docs/results.md`。

| 主张 | 所需证据 | 当前证据 | 状态 | 下一关 |
|---|---|---|---|---|
| P1–P8 可由最小门库构造 | 穷举真值表 | 含 INF 的单元测试 | verified-in-tests | 保持 F1 |
| 整数 LLIF 顺序匹配 chapter 2 | 手工轨迹与范围检查 | 累积/泄漏/阈值/硬重置测试 | verified-in-tests | 保持 F3 |
| 联合时钟平移等变 | 有限/INF 输出测试 | F2 随机平移 property test；O1：三任务×5 seeds，start_time∈{0,1,4,8} 准确率逐 seed 不变 | verified-in-tests | 保持 F2；O1 扩 10-seed |
| 主路径无浮点训练状态 | 参数/dtype 审计 | µ/E/A/C/δ int64；无 Parameter；运行写审计字段 | verified-in-tests | 每次运行核对 `integer_state` |
| 原子 µ 更新仅 ±1/保持 | 边界和随机测试 | F5 property test | verified-in-tests | 保持 F5 |
| 受体预算逐神经元守恒 | 资源冲突和随机动作测试 | F8；E2/消融守恒误差=0；E9 逐步守恒 | verified-in-tests | 保持运行时断言 |
| 有限受体池产生资源竞争 | 池耗尽、内吞释放、再插入干预 | E9：10 seeds × 4 预算；A15–A17 训练见下 | verified-minimal | 保持 |
| 随机舍入优于确定阈值 | 多任务 paired comparison | E3 校准；A6-t1：delayed/multi-hop 上 stochastic 更好且 CI 不含 0，xor 跨 0；S1：默认 1/64 在 xor 的 N=1 行 validation 最高 | supported-partial-5seed | 10-seed；S1 扩 seed |
| 适中预算改善稳态/鲁棒性 | 与近似无约束预算 paired comparison | delayed 上 tight−unconstrained +0.047 [0.009,0.090]；xor 跨 0；S7：xor 最高 val 在 µmax=2,budget=2；delayed 紧预算顶满、最松 (16,16) 为 0.931；S2：init=0 全静默，init=1 可用 | supported-partial-5seed | 10-seed；更多任务 |
| eligibility 因果 | 改未来不改过去 | 单元测试 | verified-in-tests | 多突触测试 |
| 首脉冲后重合冻结 | 定向轨迹 | 单元测试；A5 10-seed：xor/delayed/multi-hop 上 include-post 相对 full 的 CI 不含 0 | supported-partial-10seed | 预注册样本数 |
| 随机舍入概率校准 | 大样本 Monte Carlo | E3：128 格 × 100k，内点 max abs err=0.00474 | verified | 保持 |
| 更新改善首脉冲方向 | 单突触干预 | E1：10 seeds，late-not-later=1.0，early-not-earlier=1.0 | verified-minimal | 饱和边界与多层再测 |
| E×A 是必要机制 | no-E/no-A/window/instant 消融 | A2/A4 10-seed：xor 与 delayed 上 full 相对 window/no-A 的 CI 不含 0；include-post 在三个任务上 CI 不含 0；multi-hop 的 window/no-A 顶满；xor 上 timing_only 高于 full | supported-partial-10seed | 预注册样本数 |
| 二值反馈支持深层信用 | depth × RF/BT/OL | E4：xor 上 L=2/3/4 的 RF−OL CI 不含 0；delayed 上 L=2/3 不含 0、L=4 跨 0；L=2 是 xor 最高点；S6：delayed 在 p=0.05–0.75 顶满，p=1 掉到 0.559 | supported-partial-5seed | 配平总 µ；BT 深度扫描 |
| 性能优于离散局部基线 | 相同整数 LLIF 主表 | E2 10-seed：xor/delayed/multi-hop 上 RF−frozen 与 RF−ReSuMe CI 不含 0；coincidence 上 ReSuMe 高于 RF 但并列率 0.821。两层网上 ReSuMe 与 OL 接近。小网络 [64,2] 上 xor：ReSuMe 0.579、进化搜索 0.554，二者高于 RF 0.488 与 FD oracle 0.412；delayed 上进化搜索停在 0.500 | supported-partial-10seed | 预注册样本数；SHD/DVS |
| 相对连续方法更高效 | 状态/操作/内存/能耗代理 | E8：默认结构单样本 dense 加法 135696。matched SG-BPTT（`rq5_sgbptt/`，10 seeds）：xor 上 SG acc=1.000、RF 0.528；能耗代理 1.89 μJ / 13.8 nJ ≈136×（45 nm Horowitz，JSON `energy_proxy`）。无芯片实测 | supported-partial | 禁止把代理写成实测；xor 精度 SG 更高 |
| 适用于真实事件数据 | 合规单事件化 + 强基线 | E6 SHD first-event 10 seeds：七方法 acc=0，RF/OL 静默；时刻 MLP 0.475。E7 DVS expanded k=4、10 seeds：RF 0.107、BT 0.123，低于多数类 0.167；RF−frozen CI 不含 0。SSC 四档规模 acc=0，时刻 MLP 0.132。K 线救不活 SHD/SSC | falsified-on-shd-ssc；supported-partial-on-dvs-k4 | 稀疏/投影表示或改学习动力学；禁止写成「真实事件已达标」 |
| 合成任务时间扰动鲁棒 | O1–O4 同 checkpoint 评估 | O1 精确不变；O2 xor 在 s=8 近随机；O3/O4 xor 准确率因并列下降而上升；multi-hop 在 p=0.4 掉到 0.928；O5 xor before acc=0；O6 评估 leak=1 时 xor 0.609，leak=64（窗口内不泄漏）时 xor 0.486、delayed 0.842（与 A14 训练期关泄漏不是同一批）；O7 p=0.01 破坏守恒且 xor/delayed 掉点 | supported-partial-5seed | 10-seed；共享 ood_seed manifest |
| 方法具有明确生物启发 | 时间编码、eligibility、三因子、AMPAR trafficking 文献链 | `chapter_5.md` 逐机制审计 | supported-as-inspiration | 禁止升级为生物真实 |
| 端到端 biologically plausible | 所有学习信号有可信神经回路来源且在线执行 | 监督 target time、逆层反馈、trajectory replay 与 batch 协议不满足 | not-a-valid-claim-currently | reward-modulated streaming 版本 |
| 当前 hardware-mappable | 有界整数状态、简单局部操作与平台能力对照 | 算法级实现与硬件先例 | supported-in-principle | bit-accurate streaming/lowering |
| 当前 hardware-deployable | 目标平台、有限位宽、lowering、RTL/微码、等价与实测 | 均未完成 | falsified-currently | 至少完成 chapter 5 的 H2/H3 |
| 新方法优于旧浮点 HTSL/BPTT | 不存在严格 matched 前向 | 旧结果协议/模型不同 | not-a-valid-claim | 只保留历史 |
| 完全局部或生物可实现 | 无全局信号 | δ/feedback 仍广播 | falsified | 禁止该表述 |
| 常数时间内存 | streaming 实现与测量 | 隐层 T 长磁带可释放，活体不随 T 增长；C 仍为 batch×n_out×n_in，短 T 上可大于整窗磁带 | falsified-as-O1-in-width | 只报告对 T 不增长；禁止写绝对 O(1) |
| µ 等于真实 AMPAR 分子数 | 逐分子标定与生物物理验证 | µ 合并了受体数、通道效能和其他因素 | not-a-valid-claim | 只称有效受体占用单位 |
| 高扇入下隐层时间码保持分辨 | latency-MNIST frozen 前向 tie_rate<0.5 | leak=1、init∈{0..7}、子采样 196/64 线、θ=(3,2) 全部试过：tie 0.83–1.0；跨神经元方差仅掩码采样噪声（<1 整数步） | falsified-on-latency-mnist | 结构性结论：计数型时间码在真实图像扇入下同步齐射；见 fast_mech/docs/preregistration.md ENV 记录 |
| RF 在 latency-MNIST 上可训练 | ENV 修正后 test_acc > frozen+0.05 | 默认包线 epoch1"全员过早"δ=−1 全局抑制→静默→活性门死（updates 306→0，pool 0.75→0.957）抑制型吸收态；全部 ENV 后 frozen 仍 tie≥0.83 | falsified-on-latency-mnist | 与 SHD 池枯竭死锁对偶的失效模式，进 §7.5 三路（四路）诊断表 |
| float 梯度 TTFS 在 latency-MNIST 上有效 | ds 同表示同预算 test_acc 明显超 chance | ds（ttfs-grad）5 seeds clean≈0.1035≈chance，权重未离开初始化；3-level 量化逐位一致（无行为可破坏） | falsified-on-latency-mnist | 两族时间网络同样失效；linear/MLP 读出 85.5/88.3% 说明信息在表示里 |
| SHD 死锁可由包线超参修复 | budget/θ/目标时刻杠杆下 RF 出现非零更新循环 | budget=8：µ 侵蚀型吸收态（ep1 全内吞 196 次→µ=0→活性门死）；θ=(256,8)+target=6 同模式；frozen 输出 20/20 神经元 t=0 齐射，θ_h∈{16..256} 扫描中位 0→5、tie≥0.96 | falsified-on-shd | 死锁根源=计数型时间码在密集表示下无神经元间分辨（δ 同向→单向洪泛）；修复需稀疏化表示或局部投影，见 fast_mech/docs/preregistration_shd.md |
| 计数型时间码的分辨条件 | 神经元间首脉冲方差 > 1 整数步 | 合成任务（每步活跃线≪θ）成立；latency-MNIST（784 线密集）与 SHD（700 线、起始数百线同刻）均失效，子采样 64–196 线方向正确但不足 | supported-as-hypothesis | 结构定理候选：稀疏事件表示是整数 LLIF 时间码可分的充分条件；修复实验需另行预注册 |
| 稀疏化表示足以恢复 SHD 学习 | band-earliest 稀疏化（14.7 线/样本）后 RF 出现健康学习循环 | frozen tie 1.00→0.70（分辨部分恢复，第一条条件真实起效）；但训练 ep1 全内吞（净抑制）→ µ 侵蚀 → 门死；target 8/10 轨迹逐位一致（发放早于两目标，杠杆不触及决策） | falsified-on-shd-sparse | 分辨必要非充分：另需发放鲁棒（质量≫θ，与分辨对冲）与归责平衡（首脉冲信用把"过早"归责集中于最早隐层线=时序结构携带者，系统性侵蚀信息 µ）；三条件刻画见 fast_mech/docs/preregistration_sparse.md |

## 写作规则

- `verified-in-tests`：只可声称形式/实现性质通过测试。
- `verified` / `verified-minimal`：对应协议已跑完并通过预注册门槛；仍须写清网络规模与种子数。
- `supported-partial-5seed`：有数字，但种子数、任务难度或对照完备性不足，不得升级为完整主表结论。
- `supported-partial-10seed`：10 个 reporting seed 已齐，但预算、任务或对照仍小于预注册主表。
- `smoke-tested`：只可声称管线可运行。
- `pending`：不得写结果性结论。
- `falsified` / `not-a-valid-claim`：从摘要、贡献和主表中删除。
- `supported`：必须同时附协议、样本/seed 数、估计量和不确定性。
- `supported-as-inspiration`：只证明设计有可追溯生物来源，不证明机制生物真实。
- `supported-in-principle`：只证明算子形式与已有平台能力相容，不证明当前系统已编译或部署。
