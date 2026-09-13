"""给双极性编码加 top-k 稀疏化。

第二版（逐样本归一化）仍然只有 0.0009，原因是**密集化**：2N = 512 条线在每个样本上都发脉冲，
输出层的零和权重把这份密集输入整体抵消，净注入接近零，输出层几乎全体静默（0.988）。
原始机制能工作，恰恰是因为只有约 120 / 256 个隐藏神经元发放，输入是稀疏且有选择性的。

所以这里加一个 `bipolar_topk`：每个样本只把幅度最大的 k 条线编码成到时，
其余线统一放到窗口末端（等效于不参与竞争）。这样既把「被压制的神经元也带进竞争」这件事
保留下来，又不破坏稀疏性。

用法：python3 tools/add_bipolar_topk.py
"""

import ast
import io

TCP = "/mnt/e/Works/hebbevent/snn_cuda/snn_cuda/tccrp.py"
RUN = "/mnt/e/Works/hebbevent/snn_cuda/snn_cuda/experiments/run_tccrp.py"

s = io.open(TCP, encoding="utf-8").read()

A = '    bipolar_cap: float = 128.0         # 幅度 -> 时刻的线性映射上限（1/16 mV 单位）'
assert A in s
s = s.replace(A, A + """
    bipolar_topk: int = 0              # 每样本只编码幅度最大的 k 条线；0 表示全部编码""", 1)

OLD = '''            lat_all = _amp_to_latency(amp_all, c.bipolar_cap, c.t_max)'''
NEW = '''            lat_all = _amp_to_latency(amp_all, c.bipolar_cap, c.t_max)
            if c.bipolar_topk > 0:
                # 只保留幅度最大的 k 条线参与竞争，其余统一推到窗口末端（等效于不发声）。
                # 不做这一步的话 2N 条线全部密集发放，输出层的零和权重会把它们整体抵消。
                kk = min(int(c.bipolar_topk), amp_all.shape[1])
                thr = amp_all.topk(kk, dim=1).values[:, -1:]
                keep = amp_all >= thr
                lat_all = torch.where(keep, lat_all,
                                      torch.full_like(lat_all, c.t_max - 1))'''
assert OLD in s
s = s.replace(OLD, NEW, 1)
io.open(TCP, "w", encoding="utf-8").write(s)
ast.parse(s)
print("tccrp.py 已加入 bipolar_topk")

r = io.open(RUN, encoding="utf-8").read()
A2 = '''    p.add_argument("--bipolar_cap", type=float, default=128.0,
                   help="幅度 -> 时刻线性映射的上限（1/16 mV）")'''
assert A2 in r
r = r.replace(A2, A2 + '''
    p.add_argument("--bipolar_topk", type=int, default=0,
                   help="双极性编码每样本只保留幅度最大的 k 条线；0 表示全部编码")''', 1)

A3 = "        readout_mode=args.readout_mode, bipolar_cap=args.bipolar_cap,"
assert A3 in r
r = r.replace(A3, A3 + "\n        bipolar_topk=args.bipolar_topk,", 1)
io.open(RUN, "w", encoding="utf-8").write(r)
ast.parse(r)
print("run_tccrp.py 已加入 --bipolar_topk")
