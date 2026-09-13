"""修 audit() 的 ok 语义：非守恒模式下行和本来就不为零，那是设计意图，不应算审计失败。

不修的话每轮都会打印 ok=False，看起来像不变式被破坏，实际只是判据没跟上模式。

用法：python3 tools/fix_ok_semantics.py
"""

import ast
import io

P = "/mnt/e/Works/hebbevent/snn_cuda/snn_cuda/tccrp.py"
s = io.open(P, encoding="utf-8").read()

OLD = '''            "ok": (h["violating_rows"] == 0 and h["out_of_range"] == 0
                   and o["violating_rows"] == 0 and o["out_of_range"] == 0),'''
NEW = '''            # 行和为零只在守恒模式下是要求；非守恒模式（乘性泄漏等）下它本来就不成立，
            # 那是设计意图而非失败，因此 ok 只在那里检查上界。
            "ok": (h["out_of_range"] == 0 and o["out_of_range"] == 0
                   and (self.cfg.transfer_mode != "conserved"
                        or (h["violating_rows"] == 0 and o["violating_rows"] == 0))),'''
assert OLD in s, "找不到 ok 判据"
s = s.replace(OLD, NEW, 1)

io.open(P, "w", encoding="utf-8").write(s)
ast.parse(s)
print("audit 的 ok 语义已按转移模式区分")
