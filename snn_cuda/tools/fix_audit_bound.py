"""修审计界：非守恒模式下权重会超过初始化的幅度上界，audit() 仍按旧上界检查，于是每轮报
out_of_range（乘性泄漏下实测输出层 424 条越界、ok=False）。

只放宽审计与转移用的上界，不动初始化分布，因此此前所有实验结果保持可复现。

用法：python3 tools/fix_audit_bound.py
"""

import ast
import io

P = "/mnt/e/Works/hebbevent/snn_cuda/snn_cuda/tccrp.py"
s = io.open(P, encoding="utf-8").read()

ANCHOR = "        self.ext = get_ext()"
assert ANCHOR in s
BLOCK = '''        if cfg.transfer_mode != "conserved":
            # 非守恒模式（乘性泄漏等）会让权重长到 scb_n_max，超过初始化时的幅度上界。
            # 审计与守恒转移都用 layer.mu_max 做边界检查，这里把它放宽到实际的硬上界，
            # 否则每轮审计都会报 out_of_range。初始化分布不受影响，历史结果保持可复现。
            bound = max(int(cfg.mu_max), int(cfg.scb_n_max))
            self.hidden.mu_max = bound
            self.output.mu_max = bound
            if self.hidden2 is not None:
                self.hidden2.mu_max = bound
''' + ANCHOR
s = s.replace(ANCHOR, BLOCK, 1)

io.open(P, "w", encoding="utf-8").write(s)
ast.parse(s)
print("审计界已按转移模式放宽")
