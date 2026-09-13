"""给双极性到时编码补上 CLI 开关。用法：python3 tools/add_bipolar_cli.py"""

import ast
import io

R = "/mnt/e/Works/hebbevent/snn_cuda/snn_cuda/experiments/run_tccrp.py"
s = io.open(R, encoding="utf-8").read()

A1 = '    p.add_argument("--stab_branches", type=int, default=8, help="分支归一化的分支数")'
assert A1 in s
s = s.replace(A1, A1 + '''
    p.add_argument("--readout_mode", default="first_spike",
                   choices=["first_spike", "bipolar_latency"],
                   help="first_spike：越阈首事件读出；bipolar_latency：兴奋/抑制双极性到时编码")
    p.add_argument("--bipolar_cap", type=float, default=128.0,
                   help="幅度 -> 时刻线性映射的上限（1/16 mV）")''', 1)

A2 = "        stab_branches=args.stab_branches,"
assert A2 in s
s = s.replace(A2, A2 + """
        readout_mode=args.readout_mode, bipolar_cap=args.bipolar_cap,""", 1)

io.open(R, "w", encoding="utf-8").write(s)
ast.parse(s)
print("run_tccrp.py 已加入 --readout_mode / --bipolar_cap")
