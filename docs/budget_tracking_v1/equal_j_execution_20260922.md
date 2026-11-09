# 等 J 确认执行记录

**执行已完成。** 30/30 个训练单元、90/90 个固定验证点、30/30 次最终测试全部齐备；进程退出码为 0，账本为 complete，总墙钟 729.15 秒（12 分 9 秒），未追加额度或尝试。独立 CPU 审计读取全部检查点及已保存预测通过，没有新增模型评价。结果见 [完整报告](equal_j_results_20260922.md)。预定六项同时区间未给出显著记忆收益或反馈等效结论；不事后换检验或扩种子。

用户在具体“30 个训练单元、RTX 4050 单卡、总墙钟 7200 秒、固定验证及最多 30 次最终测试”方案后回复“开始”，本轮按此记录授权。有效记录：snn_cuda/runs/budget_tracking_v1/equal_j_v1_20260922/approval.json。

冻结协议 SHA-256：5d79f95f42936cd68f89767221dccca399a136d7e8df05fdfa9042920585ec37。算法、配置、种子、终点、统计计划和额度均未改变；事件任务不在本轮额度内。

启动前，Windows 沙箱进程查询被拒绝；沙箱外查询返回的完整进程命令行 JSON 解析失败。两次均发生在正式 runner 之前，没有创建训练账本、数据集投票或预测，没有消耗训练单元。未改写冻结代码来跳过现场检查。

随后使用既有 Ubuntu-20.04 WSL 环境：/home/fail/anaconda3/bin/python，Python 3.8.5、PyTorch 2.4.1+cu121。导入路径确认是 /mnt/d/works/tc_crp/snn_cuda，仍为当前 D 盘工作区，不是 /home/fail 下的另一份历史检出。现场检查通过：单张 NVIDIA GeForce RTX 4050 Laptop GPU，约 579 MiB 常驻，无其他计算进程，V2.4 已释放。

正式命令：

~~~powershell
wsl -d Ubuntu-20.04 -- env PYTHONPATH=/mnt/d/works/tc_crp/snn_cuda /home/fail/anaconda3/bin/python -u -m snn_cuda.experiments.run_equal_j_confirmation --run
~~~

执行中的权威状态以同输出目录的 ledger.json、preflight.json、各单元 result.json 和最终 summary.json 为准；本记录中的启动说明不是完成证明。2 小时从 ledger.started_at_unix 起算，不包含前置只读环境核对。后续若失败、未达 J 或耗尽窗口，按原协议停止，不自动追加。
