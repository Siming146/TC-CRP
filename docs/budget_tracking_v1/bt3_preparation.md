# BT3 已获批：准备进度与接续入口

更新：2026-09-18。用户授权见 [approval_20260918.md](approval_20260918.md)，机器可读记录位于 `snn_cuda/runs/budget_tracking_v1/approval.json`。

**当前：预算已使用。正式训练 12/12 完成，账本墙钟 2281 s；主方法仍为 A。详见 NEXT.md 与 results.md。** 本文件保留开跑前的操作说明。

## 1. 已补齐的代码与验证

- `snn_cuda/snn_cuda/budget_tracking_pilot.py`：CPU 整数状态、冻结批投票、按行/单个完整配对提交、精确 J、已执行量扣除、预算中途暂停、逐步恒等式检查。
- `snn_cuda/snn_cuda/experiments/run_budget_tracking_pilot.py`：启动门、授权/窗口核对、独立账本/6 小时截止时间、复用现有缓存、冻结协议/源码快照、GPU 打分与验证、正式十二格和资源门槛汇总。
- `snn_cuda/tests/test_budget_tracking_pilot.py`：5 项合成 CPU 检查通过（1.334 s 测试主体，另有解释器导入开销）。未用真实训练数据、未用 CUDA；小型合成运行打印的 accuracy 不是 MNIST/Fashion-MNIST 成绩，不进结果表。

检查覆盖：三臂与 apply_H2/apply_S 的完整批末逐位一致；真实临时文件 torch.save/load 后行内续接；零/常量投票、边界丢对、精确检查点、无重复投票；正式 runner 在到达 B/4 但尚未评估的状态恢复后，与不中断运行权重/记忆相同。正式 GPU 单批 sanity **尚未执行**。

验证命令（在 `snn_cuda/`）：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -m unittest discover -s tests -p test_budget_tracking_pilot.py
python snn_cuda/experiments/run_budget_tracking_pilot.py --preflight
```

第二条当前以状态码 2 返回 `WAITING: V2.4 executor release record is absent`，是预期拦截，不是训练失败。第一次用脚本路径直接运行 tests 时曾出现包导入路径错误，改用上述 unittest discover 后通过；没有产生训练尝试。预检用直接脚本入口，避免 `python -m snn_cuda...` 先导入包级 CUDA 扩展辅助模块。

## 2. 等待 V2.4 的交接

18:13 的恢复日志仍在推进 Fashion-MNIST/H2；不能因为 GPU 瞬时利用率低而启动 BT3。

V2.4 执行者在**实际全部结束**、不再安排 GPU 任务后，提供完成证据，并将交接写入：

`snn_cuda/runs/budget_tracking_v1/v24_release.json`

格式示意（**目前不存在，不得由等待方替填为 true**）：

```json
{
  "completed": true,
  "no_more_gpu_jobs": true,
  "confirmed_by": "实际 V2.4 执行者标识",
  "evidence": "完成日志、完成清单和交接路径",
  "confirmed_at": "实际确认时间"
}
```

预检还要求两任务×七方法的 P2 完成 JSON 齐全、无外部 runner/队列进程、能看到真实宿主进程空间、单卡为 RTX 4050 且空闲。如果 V2.4 被裁剪/中止而没有全部 P2，先报告实际情况并取得明确接续决定，不伪造完成文件、不靠删进程解锁。

## 3. 空档确认后的操作

1. 重读根计划、授权、本文件和 V2.4 最新交接；核查用户/其他 AI 是否改变了状态或源码。
2. 在能看到宿主进程的既有 Conda base 环境运行预检；沙箱隔离导致无法核实时按权限流程请求只读核查/执行授权，不绕过检查。
3. 完成最终静态核对后启动（在 `snn_cuda/`）：

   ```bash
   python snn_cuda/experiments/run_budget_tracking_pilot.py --run --first-only
   ```

4. runner 取得独占锁、开始同一个 21600 秒截止窗口，检查 CUDA/PyTorch 与设备，重做小型合成检查，冻结 `pilot/protocol.json` 与源码快照，再做每臂至多一个真实训练批的 sanity。未通过立即停，不自动安装环境、扫描参数或补跑。
5. 首格固定 H2/mnist/seed2026，命令在首格后退出。核对日志中 J 与 B 的精确到达、数据/约束与资源账本后，再用同一命令去掉 `--first-only` 填其余格；已有完成格跳过、6 小时截止不重置。每格最多 10 轮，失败/从零重跑也在总尝试上限内。
6. 输出位于 `runs/budget_tracking_v1/pilot/`：ledger.json、protocol.json、preflight.json、unit_checks.json、sanity/、每格预算 checkpoint、验证预测/样本缓存行 ID、resume.pt、result.json 和 summary.json。不能恢复缺失 checkpoint 的失败尝试来规避计数。
7. 运行结束后更新 NEXT/results/readiness，区别完整、not_reached、wallclock_stop 与失败；不自动换 A、不自动扩量。

## 4. 必须知道的实现边界

- W/int64 记忆、排序和配对使用 CPU 参考语义；CUDA 只做 float64 投票打分/验证。不是 GPU 算子优化，更不是全整数硬件或效率优势证明。
- 使用 publication_v22 的只读缓存，不写 V2.4。缓存池元数据为 59000，10% 再划验证后训练 53100，n_b=415，B=3187200，检查点 796800/1593600/3187200；开跑仍核对实际张量与哈希，不使用草案的 60000 训练样本示例。
- 缓存容器含旧测试张量，加载后立即丢弃，不传入训练、GPU 或验证；没有测试指标调用。样本身份为固定缓存行号，不冒称已恢复原始 IDX 下标。
- 权重界/溢出检查与精确记账逐步执行；部分行/批次只报告状态，不套用完整固定 k 的跟踪界。
- 净需求比与累计绝对需求比分别报告；q/V 索引序列差异不是反馈独立效应。
- 启动后截止时间持久化；等待 V2.4 不耗训练窗口，但正式启动后的中断/恢复不能重置 6 小时。停止前预留 15 秒用于安全保存；已提交完整配对的状态不会因达到预算而重算本批投票。
- 合成 CPU 检查通过不是正式 CUDA 通路通过；尚未冻结最终运行协议、核验实际 CUDA 可用性或启动正式训练。
- 本规则无梯度反传，backward 检查不适用；以参考算子逐位一致、投票输入/输出形状、精确预算和恢复检查替代。

## 5. 理论文字的执行口径

执行以根计划/原方案的固定单位动作语义为准。旧 theory_review.md 中“q=0 则不动”、丢对后仍自动获得最近动作/跟踪界、平均量化误差额外含 1/n 的文字不能作为训练依据：常量活跃 V 下原算子仍固定配对；边界丢对使无边界证明不再适用；逐步舍入误差累积后一般只能给平均 sqrt(d)/Q 项。本实现不据这些过强文字修改动作或宣称新定理。理论段正式写作前还需逐条修正，检查通过不替代证明。
