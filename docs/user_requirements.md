# User Requirements — Temporal Reuse of Hebbian Learning
> Created: 2026-08-05 | Project: HebbEvent / HTSL
> Auto-filled from the user's explicit request. No manual editing is required.

## Phase A: Direction & RQ Constraints

### Research Direction Constraints

**Preferred direction**

Develop an innovative and empirically rigorous top-venue submission on reusing spatiotemporal network learning rules in the time domain for Hebbian first-spike learning.

**Directions to avoid**

Avoid unsupported claims of strict biological locality, superiority to official methods when only style/proxy implementations are tested, and conclusions based on a single task or seed.

**Confirmed research direction**

Study first-spike learning in chapter-defined STA networks through integer eligibility reuse: non-negative micro-weights, integer linear leak, hard reset, discrete coincidence and binary spatial credit, without real-valued gradient state.

### Research Question Constraints

The work must establish novelty and rigor through controls sharing the same integer LLIF forward where possible, separately labeled continuous external references, causal ablations, validation-selected checkpoints, multiple seeds, task diversity, OOD tests, and transparent limitations.

**Confirmed RQs**

The user has confirmed the broad direction but has not separately confirmed a final paper-level RQ hierarchy. The revision plan therefore treats its RQs as working hypotheses, not locked claims.

### Explicit reference papers

The two PDFs already placed at the repository root and the literature cited by the existing manuscript/analysis.

### Per-paper detailed introduction

Not requested.

### Document preferences

Chinese planning documents; code, identifiers, and machine-readable outputs in English.

## Phase D: Implementation Constraints

### Based on existing project

Existing repository at `/Users/amperiawang/Works/hebbevent`.

### Framework

PyTorch.

### Run environment

Reuse the current environment; do not create or replace an environment.

### Device-specific requirements

Support CPU and CUDA. Fast checks run locally; large multi-seed experiments remain explicit commands.

### Dataset handling

Reuse available synthetic/MNIST data. Public event datasets are planned but not silently downloaded as part of this revision.

### Code run strategy

Mixed: run unit/smoke tests automatically, provide reproducible commands for expensive experiments.

### README location

Project root.

### Other hard requirements

Preserve user worktree changes; separate validation from test; test is evaluated once at the validation-selected checkpoint; silence and first-spike ties count as incorrect.

## 2026-08-05 章节一致性重构补充

- `chapter_1.md`、`chapter_2.md`、`chapter_3.md` 升格为代码方法语义的唯一规范。
- 主实现必须采用最小 STA 原语、非负整数 µ、整数周期泄漏、硬重置、因果资格计数、温度计活性、首脉冲截断、三值第三因子与整数随机舍入。
- 保留与章节兼容的创新点：严格 TTFS 评测、固定二值反馈、机制审计、OOD 时间扰动与多种子统计。
- 不做旧 API、旧 checkpoint 或旧配置的向下兼容。
- 修改代码后同步更新 `insight3.md`、`experiment_plan.md` 和相关状态文档；不修改 `iclr2027/`。

## 2026-08-07 有效受体机制补充

- 将 µ 限定解释为“已表达的有效受体占用单位”，不得等同于真实 AMPAR 分子总数。
- 新增逐后突触神经元的非负整数局部受体池和固定短时预算；减弱释放单位，增强消耗单位，逐次更新严格守恒。
- 资源竞争必须记录阻塞率、池占比与守恒误差，并与近似无约束预算进行消融。
- 新机制写入 `chapter_4.md`，继续遵守无浮点学习状态、原子 `-1/0/+1` 与不修改 `iclr2027/` 的约束。

## 2026-08-07 生物学与硬件主张审计

- 用 `chapter_5.md` 分别审计 bio-inspired、biological plausibility 和 hardware deployability，不允许三者互相替代。
- `hardware-deployable` 的项目定义是：能够用空间—时间原语设计一套基于竞争/竞速逻辑的硬件，并至少把离线训练后冻结的网络在推理层面部署到该硬件；该定义不要求学习过程片上化。
- 在存在有限、构造性的推理 lowering 时允许声称 `hardware-deployable`，但必须与 `hardware-deployed`、`on-chip trainable` 和 `hardware/energy-efficient` 分开；在没有 RTL/微码、实机运行与测量前，后三类主张仍不得使用。
- 所有分析必须连接生物机制、本文机制、当前伪代码执行语义和证据缺口。
