"""加候选六：零和投影（proj0）。

第一次全套 sweep 里，非守恒配置的 gap 全落在 −394…−604，而守恒版只有 −14.2。差别不在
"是否发散"，而在"行和是否还等于零"：非守恒的独立 ±1 会让 Σw 漂移（审计里 output 的
max_abs_rowsum 达到 33），而共模免疫恰恰依赖 Σw = 0。

proj0 把这件事拆开：每条突触仍然独立增减（突触条数与总强度都不受约束），只在每步之后
把整行平移回零和。这样既不"拆东墙补西墙"，又保住了共模免疫所需的那条性质。

用法：python3 tools/add_proj0.py
"""

import ast
import io

P = "/mnt/e/Works/hebbevent/snn_cuda/snn_cuda/tccrp.py"
s = io.open(P, encoding="utf-8").read()

ANCHOR = '            elif m == "branch":'
assert ANCHOR in s, "找不到插入点"

NEW = '''            elif m == "proj0":
                # 零和投影：把每行的权重和投影回 0。每条突触仍然各自独立增减，
                # 投影只对整行做一次轻微平移，突触条数与总强度都不受约束。
                rs = mu.sum(dim=1, keepdim=True).float()
                shift = torch.round(rs / mu.shape[1])
                mu.sub_(shift.to(mu.dtype))
''' + ANCHOR

s = s.replace(ANCHOR, NEW, 1)
io.open(P, "w", encoding="utf-8").write(s)
ast.parse(s)
print("已加入 proj0 候选")
