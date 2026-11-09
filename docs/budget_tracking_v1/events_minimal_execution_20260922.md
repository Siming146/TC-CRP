# 最小真实事件补证执行记录

本轮授权为用户明确委托「下一步做什么，你执行就好」，结合此前选择「保留 events，补最小事件实验」。按 [事前协议](events_minimal_protocol_20260922.md) 执行，独立上限为 9 次 A/CUM/H2 训练、1 次固定 ridge 拟合、10 次固定终点测试，新增训练/评估窗口 1800 秒。无验证、调参、扩种子；旧实验额度不复用。

## 数据准备与更正

原始 DvsGesture.tar.gz 大小 2,938,955,106 字节，下载 312.53 秒。MD5 8a5c71fb11e24e5ca5b11866ca6c00a1；SHA256 8741f7774bece9e80351257becb7a5ee58975700d8724740ae736c231ca1747a。匹配参考库公布的原始归档。随包 LICENSE 明确 CC BY 4.0、归属 IBM Research，原文件副本在独立运行目录 source_metadata 中。

官方 98/24 个训练/测试录制、受试者 1–23/24–29。逐 CSV 行切片得到 1176/288 样本，无空片段；类别 8（arm roll）的片段数量为其他多数类别的两倍，保留原始频率不重采样。编码缺失通道比例分别 24.2627%/21.1848%。元数据 128 个文件的 UTF-8 文本哈希全部核对通过（Windows 文本副本仅换行符可不同）。

第一轮准备在第 122 个录制 user08_led 上因时间不单调停止，未训练或评估。已保存 preparation_attempt1.json 与首版解析器。原始勘误记载该录制曾剪辑并调整时间戳；实际只有一次 82,156,530 → 82,155,606 微秒回跳（924 微秒）。修正为直接对每个窗口按时间取最小值、包范围取真实 min/max，不假设存储顺序；不修改原始时间戳、不排序、不丢片段、不改窗口。第二轮完整准备 126.69 秒，全部 122 段结构检查通过。该更正先于任何事件训练/预测。

合成 CPU 检查：Windows 下新增解析/训练适配器与既有核心/图像入口共 61 项通过；无序时间戳修正后的 13 项事件测试又在 Windows 与实际 WSL 环境分别通过。事件训练流与既有冻结驱动在三臂合成数据上逐位相同，包括跨预算点的部分提交状态。核心及旧 runner 源哈希未变。

## 冻结与启动

运行根目录：snn_cuda/runs/budget_tracking_v1/events_minimal_v1_20260922/。

- protocol.json SHA256：cf49d68f6f988ae70d0c1bc1aa4af5467fed0dce5191be344e633e4c8af61aa2。
- 11 个源文件已有哈希及 source_snapshot 副本；训练和测试缓存分文件冻结。
- N=1176、R=10，因此 J 保存点为 84,480／168,960／337,920；中间点只存状态不评估。
- 运行环境：既有 WSL Ubuntu-20.04，/home/fail/anaconda3/bin/python，从当前 /mnt/d/works/tc_crp 代码运行。训练前必须通过 V2.4 释放与 RTX 4050 空闲检查。
- 命令：PYTHONPATH=/mnt/d/works/tc_crp/snn_cuda /home/fail/anaconda3/bin/python -u -m snn_cuda.experiments.run_events_minimal run。

实时状态以 ledger.json 为准。本记录写入时将启动队列，尚无事件精度结果。执行关闭后结果另存 events_minimal_results_20260922.md；不追改事前协议。

## 关闭回执

队列已关闭为 not_reached，正式窗口 2.892 秒。A/seed101 达到最高 J，CUM/seed101 满 20 轮只到 J302080，依协议停止，测试和验证均为 0。H2、其余种子、ridge 未启动。结果详见 [收口报告](events_minimal_results_20260922.md)，原协议和源文件快照未改。
