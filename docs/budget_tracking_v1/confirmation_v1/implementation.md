> **收口补充（2026-09-19）：18/18 完成，账本 2846.3453 秒；54 点 CPU 复核匹配，主/反馈关卡失败。见 [完整结果](results.md)。下方“正在运行”为启动历史，不是当前状态。**

# 固定配置复验实现与开跑记录

2026-09-19。唯一执行协议为根 `gpt_plan.md` §10，已由用户回复“执行”批准；本文件只记实现和运行事实。

- 新入口：`snn_cuda/snn_cuda/experiments/run_budget_tracking_confirmation.py`。旧 runner、算法核心、原 pilot 产物均未修改。
- 复用原数据加载、验证、精确配对训练/断点恢复计算路径；CPU 测试通过 AST 比较确认 `load_data`、`evaluate` 完全相同，`one_run` 只改变输出目录。修改范围限种子/顺序、独立资源管理、协议与新的判定规则。
- 新 seed 顺序 17/29/43 → mnist/fmnist → H2/S-CUM/S-H2，共 18 格。原 BT3 所有冻结源码与缓存哈希启动前匹配；GPU 无其他计算进程，原 V2.4 队列结束记录及产物核实通过。
- 12 项 CPU 测试通过：原 5 项、分析 3 项、新复验 4 项。新增检查覆盖新种子网格、原始源码一致、精确落点恢复与过期截止时间、主判定与反馈判定分离及不完整结果处理。
- 环境：Conda base，Python 3.8.5，PyTorch 2.4.1+cu121 / CUDA runtime 12.1，RTX 4050 Laptop GPU。使用现有 PyTorch 运行时，不编译扩展、不安装或更换本机 toolkit。CPU 测试禁用 CUDA 时出现的 CUDA_HOME 11.8 提示不是运行时版本选择。
- 三方法各 1 个真实训练批次 sanity 通过；非梯度学习，不存在 backward 检查，使用精确整数状态/参考动作一致性代替。
- 正式计时起点 unix `1789795758.696336`，截止 `1789802958.696336`；总计 7200 秒，预留 15 秒在安全配对边界保存退出。正式尝试含失败最多 18 次，恢复不能重置起点。
- 新阶段 ledger/protocol/preflight/unit_checks/sanity/source_snapshot/plan_snapshot 均位于 `snn_cuda/runs/budget_tracking_v1/confirmation_v1/`。算法和计划快照已冻结；训练期间只更新交接，不改冻结配置。

状态：启动时 `H2/mnist/17` 正在运行。本文不是后台存活证明，接手先读实时 ledger/summary 并核实进程，禁止重复启动。最终结果另写 results.md；不把开始运行写成实验完成。

成本口径沿用原 runner：分项计时仅供实现诊断，部分检查点 I/O 未完整归入 io 字段，异步 CUDA 操作也不构成精确内核计时；实际总墙钟与峰值显存/RSS单列，不用于宣称硬件成本优势。
