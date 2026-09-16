# RQ6 SHD 训练输出全 0：结构化代码梳理与根因分析

> 分析日期：2026-08-31（本会话）。对象：E6 锁定表示 `first_event`、T=32、θ=(8,4)、leak=4、µ_max=8、init µ≤1、预算每输入 2、舍入 1/64。
> 结论先行：**这不是数据表示或前向的 bug，而是"静默扩容活动门 + 守恒受体池 + 三值符号"三者在稀疏输入下形成的死锁不动点**——训练输出恒 0 是机制性必然，与实验登记册"失效在学习循环的资源仲裁"的判断一致。

---

## 0. TL;DR（根因一句话版）

SHD first-event 每样本只有几十个有限事件（700 线中绝大多数通道静默），默认参数下隐层/输出层本就只能微弱发放；训练第一个 epoch 里增强候选大量落地，**把一个 epoch 写入量（约 28 倍于总受体预算）的池一次写空**；此后：

- 静默神经元的活动门被**动态扩容到半径 θ**（`A≡1`），静默不再截断重合，反而成为持续产生增强候选的"恒活动区"；
- 增强候选 91% 被**空池阻塞**，剩下 9% 是减弱候选但对应突触 µ=0 无法执行（饱和）；
- µ 结构因此冻结（epoch 2–20 的 attempted/pool/saturation 数字完全恒定），网络保持全静默 → 训练输出恒 0，val/test silent_rate=1，strict acc=0。

---

## 1. 代码全景与数据流（结构化）

```
SHD HDF5 (700 ch, 20 类)
   │  hts/shd.py: _read_split → times/units/labels/speakers
   │  hts/events.py: first_event_times (每通道最早时刻, 无事件=+inf)
   │                 quantize_first_events (t/t_ref*T 向下取整 → {0..T-1}, 无事件=T)
   ▼
cache first_event_t{T}.pt  ── hts/data.py: SHDDataset.__getitem__（时刻向量 + targets）
   │
   ▼                              targets: 正确类 = T//5 (=6), 错误类 = 3T//4 (=24)
torch loader (T, B, 700) 二值事件轨, 每线至多一个事件（无事件 = 静默线）
   │
   ▼
hts/neurons.py: STALIFNetwork / IntegerLLIFLayer
   │  forward_step: V += Σ(µ·x); 每 leak_period 拍 V−=1(clamp 0); V≥θ → spike; 硬重置
   │  层间同拍传播; 输出首脉冲 t̂ (静默 → 32=t_max, 见 hts/encoding.py:60-78)
   ▼
hts/learning.py: STAHTSLTrainer
   │  E_j(t): 前突触泄漏资格计数（trace_leak_period=4）
   │  A_c(t): 后突触近阈活动门（r=1; 静默神经元半径扩容→θ ⇒ A≡1）
   │  C_{c,j} = Σ_{t≤t̂} E·A（首脉冲截断; 静默神经元累计到 T−1）
   │  δ_c = sign(α_t·clamp_diff + α_c·q_c)（正确类恒 +1, 错误类恒 −1, 见 §2.4）
   │  actions = 随机舍入(1/64) 选中 & C>0 → ±1 候选
   ▼
apply_receptor_update（两阶段）:
   │  阶段一 内吞: δ<0 ∧ µ>0 → µ−=1, 池+=1
   │  阶段二 插入: δ>0 ∧ µ<M, 按池可用量无放回随机仲裁
   ▼
metrics（hts/metrics.py）: 严格首脉冲 acc（静默/并列计错）+ 诊断统计
```

## 2. 关键代码逐段注释（从数据到不动点）

### 2.1 输入表示：稀疏性从这来（hts/events.py `quantize_first_events`）

```python
def quantize_first_events(first_times, t_max, t_ref):
    finite = torch.isfinite(first_times) & (first_times >= 0)
    scaled = torch.floor(first_times.clamp(min=0) / t_ref * t_max).to(torch.int64)
    scaled = scaled.clamp(0, t_max - 1)              # 事件时刻 → {0..31}
    return torch.where(finite, scaled, torch.full_like(scaled, t_max))
    # 每通道至多一个事件; 无事件 = t_max(32) 静默哨兵。
    # ⇒ 每个样本的"信息"只有几十条线上各一个 0..31 的整数时刻, 其余 600+ 线全静默。
```

**注释**：700 输入线 × 每线单事件。隐层 64 个神经元、θ=8、init µ∈{0,1}：要让任一隐层神经元在窗口内累积 ≥8，需要 ≥8 条输入线在相近时刻击中它。几十个事件摊到 64 个神经元上是泊松稀疏的——**默认阈值下隐层放电是稀有事件**。这是全静默的第一层原因。

### 2.2 前向：整数 LLIF（hts/neurons.py `forward_step`）

```python
voltage = state + (x.unsqueeze(1) * mu.unsqueeze(0)).sum(dim=-1)  # 累积
leak_now = (step + 1) % self.leak_period == 0                    # 每 4 拍泄漏
if leak_now: voltage = torch.clamp_min(voltage - 1, 0)
spikes = (voltage >= self.theta).to(torch.int64)                 # 硬阈值
next_state = torch.where(spikes.bool(), torch.zeros_like(voltage), voltage)  # 硬重置
```

**注释**：整数电位、硬阈值、硬重置。静默不是"电位不可见"，而是"电位 < θ"。活动门 A 的取值决定了隐层静默时网络是否还能产生重合统计。

### 2.3 学习统计量：静默时的"恒活动区"（hts/learning.py `_activity`）

```python
def _activity(self, voltages, theta, silent_mask=None):
    ...
    dynamic_radius = torch.where(
        silent_mask,                                        # 该神经元本窗口静默？
        torch.full_like(silent_mask, theta),                # 是 → 半径放大到 θ
        torch.full_like(silent_mask, self.activity_radius)) # 否 → 常态 r=1
    return near_threshold_activity(voltages, theta, dynamic_radius)
    # near_threshold_activity(V, θ, r=θ) = 1[V ≥ θ−θ=0] ≡ 1
```

**注释**：**静默神经元 A≡1 恒成立**——本意是"沉默样本同样产生学习信号"（论文 4.3 末句）。副作用：一旦网络整体静默，全部神经元的活动门恒开，重合 C 退化为纯资格计数 `Σ E_j`，不携带任何"即将发放"的时序信息；且由于静默状态不产生新的发放，这一退化状态可以自我维持。

### 2.4 第三因子：非对称钳位的符号（hts/learning.py `output_third_factor`）

```python
class_sign: 正确类 +1, 错误类 −1
timing_diff = predicted − target            # 静默输出 predicted=32
timing_diff = where(correct & (diff<0), 0, diff)   # 正确类早发 → 0（永不惩罚早发）
timing_diff = where(wrong   & (diff>0), 0, diff)   # 错误类晚发 → 0（永不奖励晚发）
score = timing_gain·diff + class_gain·class_sign
δ = sign(score)
```

在 SHD 静默场景：正确类 t̂=32 vs t*=6 → diff=26>0 不钳位 → δ=+1（**正确类恒增强**）；错误类 t̂=32 vs t*=24 → diff=8>0 → 钳位为 0 → δ=−1（**错误类恒减弱**）。于是输出层对每个样本都给出 1 个增强方向 + 19 个减弱方向。用二值反馈传播到隐层后，隐层神经元同样以 ±1 方向产生候选。

### 2.5 两阶段更新：池守恒下的死锁（hts/neurons.py `apply_receptor_update`）

```python
internalized = (delta < 0) & (self.mu > 0)        # 减弱: 必须 µ>0
self.mu.sub_(internalized); self.receptor_pool.add_(internalized.sum(dim=1))

insertion_candidates = (delta > 0) & (self.mu < self.mu_max)   # 增强: 必须 µ<M 且池>0
available = self.receptor_pool.clone()
selected = insertion_candidates & (ranks < available.unsqueeze(1))  # 池空 → 全不选
resource_blocked = int((insertion_candidates & ~selected).sum().item())
```

**注释**：减弱只在 µ>0 时释放池；增强只在 µ<M 且池>0 时落地。**池是守恒的**（`Σµ + pool = B`）。当池空时，增强全部阻塞；当减弱候选对应 µ=0（从未增强成功）时，减弱无效——两条通路同时关闭，µ 结构进入不动点。

### 2.6 诊断统计口径（hts/learning.py `_train_batch` 尾部）

```python
attempted           = actions≠0 的突触数（候选，不管能否落地）
applied             = realized≠0 的突触数（真正写进 µ 的）
saturation_rate     = (attempted − applied − resource_blocked)/attempted
                      （µ 边界挡住：增强 µ=8 顶满 / 减弱 µ=0 无效）
resource_block_rate = resource_blocked/attempted（增强候选被空池阻塞）
receptor_pool_fraction = Σpool/Σbudget（全局池空闲比例）
```

## 3. 逐 epoch 诊断数据解读（seed 1000，真实产物 `e6_shd/*_history.json`）

| epoch | train acc | spikes/sample | attempted | applied | resource_block | saturation | pool_fraction |
|---|---|---|---|---|---|---|---|
| 1 | 0.00087 | 7.95 | 2253 | **383** | 0.738 | 0.105 | 0.115 |
| 2 | 0.0 | **0.0** | 2178 | **0** | 0.909 | 0.091 | 0.0278 |
| 3–20 | 0.0 | 0.0 | 2178±3 | 0 | 0.909 | 0.091 | **0.0278（恒定）** |

配套（同 summary）：val/test silent_rate=1.0、correct_timing_mae=26（|32−6|）、wrong_timing_mae=8（|32−24|）、acc=0、selected_epoch=1。

**解读**：
- epoch 1 是唯一有真实学习的 epoch：383/样本写入，输出每样本约 8 次发放（几乎全错），池从初始 ≈0.75 骤降到 0.115。按 6920 样本 × 383 ≈ 265 万次 +1 vs 总预算 92160 单位——**单 epoch 请求量约是池容量的 28 倍**，池写空是必然，只是减弱通路（epoch1 错误类 µ>0 可内吞）暂时回收了一部分。
- epoch 2 起三者互为因果地冻结：输出全静默 → 减弱通路断（错误类突触 µ=0，饱和 9%）→ 池恒空（0.0278≈2562 单位闲置在 µ 全满的神经元上）→ 增强 91% 阻塞 → µ 不变 → 前向不变 → 候选不变 → 下一 epoch 重演同样数字（2178/0.909/0.091/0.0278 逐 epoch 恒定，是不动点的直接证据）。
- 选模规则在 epoch 1 就锁定（val acc 恒 0，按 acc→mae→coverage 序取最早），因此 test 评估的就是 epoch 1 的 µ——同样全静默。

## 4. 根因因果链（为什么训练输出恒 0）

```
SHD first-event 输入稀疏（每样本几十事件 / 700 线）
   ⇒ 默认 θ=(8,4)、init µ≤1 下隐层放电稀有（少数样本偶发, 且几乎全错）
   ⇒ 第 1 epoch 中增强候选大量落地 → 池 0.75 → 0.115（写入量 ≈ 28× 预算）
   ⇒ 池耗尽 → 增强 91% 被资源阻塞; 减弱候选 µ=0 无效（饱和 9%）; applied → 0
   ⇒ µ 冻结, 前向不变, 输出保持全静默
   ⇒ 静默神经元活动门扩容至 A≡1 → 重合 C 退化为资格计数, 持续制造增强候选
   ⇒ 但增强永远被空池阻断 → 候选 → 阻塞 → 候选……（不动点, 逐 epoch 数字恒定）
   ⇒ 训练输出恒 0; val/test silent_rate=1; strict acc=0（并列/静默均计错）
```

**排除的假设**：
- ❌ 不是表示问题：shortcuts 审计显示 first-event 保留了类别信息（时刻 MLP 0.475 ≫ majority 0.049）。
- ❌ 不是前向 bug：epoch 1 存在真实发放与写入（383 applied），管线完整。
- ❌ 不是"数据量不足"：SSC p10→p100 十倍样本同模式（实验登记册）。
- ✔ 是学习循环的资源仲裁死锁：池守恒、符号三值、静默扩容三者在稀疏输入下的组合不动点。**注意静默时 A≡1 是把双刃剑**：它让静默样本产生学习信号（论文声称的行为），同时把静默变成"恒增强候选发生器"，在池空时表现为永久无效请求。

## 5. 如何验证与打破死锁（与 stage6/实验登记对应）

按破坏力排序，每个都可做成判别实验：

1. **θ 下调**（θ_hidden ∈ {2,4}）：低阈值让隐层放电从"稀有"变"常见"，减弱通路（错误类 µ>0 内吞）重新开通，池可回收——最可能直接破局，成本零。
2. **预算 b_R 放大**（4/8/∞）：直接从源头避免"单 epoch 写空"，与 E9 合成任务的 tight/unconstrained 扫描同构——第 6 节"死锁是超参还是机制固有"的判据。
3. **T 放宽**（64/128）：first-event 时间分布加长，事件相对集中度下降，隐层累积窗口扩大。
4. **K 线展开**（K∈{2,4,8}）：每通道多条事件，输入密度成倍提升——stage6 C 段表示筛选正在做。
5. **减弱通路强化观察**：单独记录"错误类输出突触 µ>0 比例"与"内吞释放量/epoch"，区分"无减弱候选"（µ 全 0）与"减弱被舍入选中率过低"两种次因。

**机制层面的后续问题**（可写进论文第 6 节候选论据）：
- 静默扩容 A≡1 与池守恒的耦合：静默→恒候选→池空→静默，构成可证伪的自锁环；若把静默时的 A 改为 0（不产生候选），死锁是否消失？这会直接改变论文 4.3"沉默样本同样产生学习信号"的成立条件，值得一条对照实验。
- 正确类输出恒 δ=+1（非对称钳位）在静默态下无差别增强全部输入突触，是池快速耗尽的主要推手；引入饱和感知（µ 顶满时停止增强请求）可缓解但需保持命题 5 的期望线性边界。

## 6. 附：本地可复现的核验脚本（数据在服务器的部分需 rsync）

```bash
# 已有产物可直接复读（本地已存在）
python3 - <<'EOF'
import json, glob
for f in sorted(glob.glob('runs/sta_htsl/e6_shd/*sta-htsl-rf*_history.json'))[:1]:
    rows = json.load(open(f))
    for r in rows[:4]:
        print(r['epoch'], round(r['train_attempted_updates'],1), round(r['train_applied_updates'],1),
              round(r['train_resource_block_rate'],3), round(r['train_receptor_pool_fraction'],4))
EOF
# 首个 epoch 的池消耗核算见 §3；T/K/θ/b_R 判别见 §5 与 `runs/sta_htsl/e6_breaklock/`
```