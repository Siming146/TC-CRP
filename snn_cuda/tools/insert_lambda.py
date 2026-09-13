"""把 lambda 扫描结果插入 §6.26 的诚实标注之前。

用唯一长串定位而不是 `#### 结论`（后者在文档里出现多次，会撞锚点、也会误插）。

用法：python3 tools/insert_lambda.py
"""

import io

P = "/mnt/e/Works/hebbevent/snn_cuda/docs/results.md"
s = io.open(P, encoding="utf-8").read()
MARKER = "**需要诚实标注**：0.5611 对 0.5441 只差 0.017"

BLOCK = """#### 结果三：扫乘性泄漏率 $\\lambda$（$\\mu_{\\max}=4$

其他超参固定在守恒版的最佳配置。稳态关系是 增强频率 $= \\lambda\\lvert w\\rvert$，所以 $\\lambda$ 直接决定权重的典型尺度：

| $\\lambda$ | 严格 TTFS | gap | 静默 |
|---|---|---|---|
| $10^{-4}$ | **0.5615** | +183.9 | 0.193 |
| $3 \\times 10^{-4}$ | 0.5611 | +185.6 | 0.197 |
| $10^{-3}$ | 0.5441 | +165.7 | 0.210 |
| $3 \\times 10^{-3}$ | 0.5106 | +165.0 | 0.250 |
| $10^{-2}$ | 0.4159 | +93.7 | 0.321 |
| $3 \\times 10^{-2}$ | 0.3414 | −13.5 | 0.284 |

最优点在 $10^{-4}$ 到 $3 \\times 10^{-4}$ 之间，而且这一段是平坦的（两端只差 0.0004），说明这个超参不敏感。超过 $10^{-3}$ 之后单调恶化：泄漏太强会把权重整体压小，静默上升、gap 收缩，到 $3 \\times 10^{-2}$ 时 gap 已经掉成负值。

"""

assert s.count(MARKER) == 1, "定位串不唯一"
io.open(P, "w", encoding="utf-8").write(s.replace(MARKER, BLOCK + MARKER, 1))
print("已插入 lambda 扫描结果")
