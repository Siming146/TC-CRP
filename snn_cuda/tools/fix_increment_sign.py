"""修第二个真 bug：增量写成 ±sign(w)，语义与 vote 相反。

vote[o, h] 的含义是「隐藏神经元 h 对输出神经元 o 的权重应该被增强多少」，
所以「增强」应当让权重朝**正方向**移动（w += 1），而不是「增加幅度、保持极性」（w += sign(w)）。

对正权重两者相同；对负权重（抑制性连接）恰好相反：本该被增强的连接反而抑制得更深。
这正好解释了第一次全套 sweep 里所有非守恒配置的 gap 都是大幅负值（−394…−604），
而守恒版只有 −14.2——守恒转移做的正是 w += 1。

用法：python3 tools/fix_increment_sign.py
"""

import ast
import io

P = "/mnt/e/Works/hebbevent/snn_cuda/snn_cuda/tccrp.py"
s = io.open(P, encoding="utf-8").read()

PAIRS = [
    ("            delta = do_plus.to(mu.dtype) * sign - do_minus.to(mu.dtype) * sign",
     "            delta = do_plus.to(mu.dtype) - do_minus.to(mu.dtype)"),
    ("            delta = grant.to(mu.dtype) * sign - lo.to(mu.dtype) * sign",
     "            delta = grant.to(mu.dtype) - lo.to(mu.dtype)"),
    ("            delta = hi.to(mu.dtype) * sign - lo.to(mu.dtype) * sign",
     "            delta = hi.to(mu.dtype) - lo.to(mu.dtype)"),
]
for a, b in PAIRS:
    assert a in s, a
    s = s.replace(a, b)

io.open(P, "w", encoding="utf-8").write(s)
ast.parse(s)
print("增量已改为直接 ±1（与 vote 的语义一致，不再乘 sign）")
