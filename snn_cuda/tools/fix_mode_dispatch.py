"""修一个真 bug：转移分派写成了 == "scb"，导致除 scb 外的所有新机制都退回守恒分支。

第一次 sweep 里 8 个配置给出完全相同的 0.2379 与逐位一致的审计，就是这个原因。

用法：python3 tools/fix_mode_dispatch.py
"""

import ast
import io

P = "/mnt/e/Works/hebbevent/snn_cuda/snn_cuda/tccrp.py"
s = io.open(P, encoding="utf-8").read()

PAIRS = [
    # 只需一条："elif ..." 以 "if ..." 结尾，两者是同一个子串，replace 会一并覆盖。
    # 上一版写了两条，第二条 assert 必然失败并阻止写回，于是文件根本没改。
    ('c.transfer_mode == "scb":', 'c.transfer_mode != "conserved":'),
]
for a, b in PAIRS:
    assert a in s, a
    s = s.replace(a, b)

io.open(P, "w", encoding="utf-8").write(s)
ast.parse(s)
print("分派条件已改为 != \"conserved\"（非守恒模式都会走 stab_transfer）")
