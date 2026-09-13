"""加入亚阈值补充脉冲（sub_threshold）。

6.27 的诊断是：零和权重在「输入密集」时失去灵敏度，所以稀疏性是必需的；但代价是
没越阈的神经元一声不吭，它的亚阈值强度被完全浪费（隐藏层静默率一直在 0.2–0.48）。

这里做一个最小改动：没越阈、但膜电位峰值超过 sub_threshold * v_th_hidden 的神经元，
在窗口后半段补一个脉冲，时刻与峰值成正比（越接近阈值越早）。越阈神经元保持原来的
首发放时刻不变——补充脉冲出现在后半段，抢不到首事件，只给输出层多送一份电流。

这样既不动稀疏模式，又把「我接近了」这一层信息交给下游。

用法：python3 tools/add_subthreshold.py
"""

import ast
import io

TCP = "/mnt/e/Works/hebbevent/snn_cuda/snn_cuda/tccrp.py"
RUN = "/mnt/e/Works/hebbevent/snn_cuda/snn_cuda/experiments/run_tccrp.py"

s = io.open(TCP, encoding="utf-8").read()

A = '    bipolar_topk: int = 0              # 每样本只编码幅度最大的 k 条线；0 表示全部编码'
assert A in s
s = s.replace(A, A + """
    sub_threshold: float = 0.0         # 亚阈值补充脉冲的阈值（占 v_th_hidden 的比例）；0 表示关闭
    sub_late_start: float = 0.5        # 补充脉冲允许出现的最早位置（占窗口比例）""", 1)

ANCHOR = "        if self.hidden2 is not None:"
assert ANCHOR in s
BLOCK = '''        if c.sub_threshold > 0:
            # 亚阈值补充：没越阈、但峰值超过 sub_threshold * v_th_hidden 的神经元，在窗口
            # 后半段补一个脉冲，时刻与峰值成正比。越阈神经元的首发放时刻保持不变，
            # 所以补充脉冲抢不到首事件，只是把「我接近了」这份信息交给下游。
            v_peak = _v1.amax(dim=0).float()                     # (B, N)
            sub_th = float(c.sub_threshold) * float(c.v_th_hidden)
            late0 = int(float(c.sub_late_start) * c.t_max)
            span = max(1, c.t_max - late0 - 1)
            ratio = (v_peak / max(1.0, sub_th)).clamp(0.0, 1.0)
            lat = late0 + torch.round((1.0 - ratio) * span).to(torch.int32)
            need = (f1 >= c.t_max) & (v_peak > sub_th)
            lat = torch.where(need, lat, torch.full_like(lat, c.t_max))
            b_idx = torch.arange(t1.shape[1], device=t1.device).view(-1, 1).expand_as(lat)
            n_idx = torch.arange(t1.shape[2], device=t1.device).view(1, -1).expand_as(lat)
            t1[lat.clamp(max=c.t_max - 1).long()[need], b_idx[need], n_idx[need]] = 1
            del v_peak, lat, need, b_idx, n_idx
''' + ANCHOR
s = s.replace(ANCHOR, BLOCK, 1)
io.open(TCP, "w", encoding="utf-8").write(s)
ast.parse(s)
print("tccrp.py 已加入亚阈值补充脉冲")

r = io.open(RUN, encoding="utf-8").read()
A2 = '''    p.add_argument("--bipolar_topk", type=int, default=0,
                   help="双极性编码每样本只保留幅度最大的 k 条线；0 表示全部编码")'''
assert A2 in r
r = r.replace(A2, A2 + '''
    p.add_argument("--sub_threshold", type=float, default=0.0,
                   help="亚阈值补充脉冲的阈值比例；0 表示关闭")
    p.add_argument("--sub_late_start", type=float, default=0.5,
                   help="补充脉冲允许出现的最早位置（占窗口比例）")''', 1)
A3 = "        bipolar_topk=args.bipolar_topk,"
assert A3 in r
r = r.replace(A3, A3 + "\n        sub_threshold=args.sub_threshold, sub_late_start=args.sub_late_start,", 1)
io.open(RUN, "w", encoding="utf-8").write(r)
ast.parse(r)
print("run_tccrp.py 已加入 --sub_threshold / --sub_late_start")
