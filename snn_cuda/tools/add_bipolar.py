"""加入双极性到时编码读出（readout_mode="bipolar_latency"）。

依据 docs/results.md 6.19.3：同一组冻结的随机隐藏权重下，
* 当前读出（最早越阈时刻）的判别力是 0.5250；
* 连续电导幅值（兴奋幅度 + 抑制深度，512 维）的判别力是 0.8149。
差的这 0.29 全在读出方式上。

本脚本把这件事接进流水线：每个隐藏神经元不再靠「是否越阈」决定发不发声，而是输出两路脉冲——
兴奋轴突的到时与 max_t g 线性反相关，抑制轴突的到时与 -min_t g 线性反相关。
于是每个神经元在每个样本上都发声，静默作为状态被取消，被压制的神经元也带着它的深度进入竞争。
输出层输入宽度随之从 n_hidden 变成 2*n_hidden，权重仍是整数、仍由现有转移规则学习。

用法：python3 tools/add_bipolar.py
"""

import ast
import io

P = "/mnt/e/Works/hebbevent/snn_cuda/snn_cuda/tccrp.py"
s = io.open(P, encoding="utf-8").read()

# 1) config 字段
CFG_ANCHOR = "    stab_branches: int = 8             # 分支归一化把输入线分成几组"
assert CFG_ANCHOR in s
s = s.replace(CFG_ANCHOR, CFG_ANCHOR + """
    # ---- 读出方式（见 docs/results.md 6.19）----
    readout_mode: str = "first_spike"  # "first_spike"：越阈首事件；"bipolar_latency"：双极性到时
    bipolar_cap: float = 128.0         # 幅度 -> 时刻的线性映射上限（1/16 mV 单位）""", 1)

# 2) 输出层输入宽度
OLD_W = "        out_width = cfg.n_hidden"
NEW_W = ("        # 双极性到时编码把每个隐藏神经元的两路（兴奋 / 抑制）脉冲都送给输出层，\n"
         "        # 输入宽度因此翻倍。\n"
         "        out_width = (2 * cfg.n_hidden if cfg.readout_mode == \"bipolar_latency\"\n"
         "                     else cfg.n_hidden)")
assert OLD_W in s
s = s.replace(OLD_W, NEW_W, 1)

# 3) forward 里插入编码分支
FWD_ANCHOR = "        if self.hidden2 is not None:"
assert FWD_ANCHOR in s
BIPOLAR = '''        if c.readout_mode == "bipolar_latency":
            # 再跑一次阈值关闭的隐藏前向：神经元永不发放，膜电位于是收敛到突触电导 g 本身。
            _t0, cur, _f0, _n0 = self.ext.lif_bio_forward_csr(
                offsets, units, self.hidden.weight_t(), self.theta_hidden_vec,
                10 ** 6, c.tau_ticks, c.tmbr_ticks, c.refract_ticks)
            lat_p = _amp_to_latency(cur.amax(dim=0).float(), c.bipolar_cap, c.t_max)
            lat_n = _amp_to_latency((-cur.amin(dim=0)).float(), c.bipolar_cap, c.t_max)
            t1 = _latency_to_tape(lat_p, lat_n, c.t_max)
            f1 = torch.cat([lat_p, lat_n], dim=1)
            n1 = torch.ones_like(f1)
            del cur
''' + FWD_ANCHOR
s = s.replace(FWD_ANCHOR, BIPOLAR, 1)

# 4) 双极性模式下跳过通道错位
OLD_ST = "        t2, v2, f2, n2 = self._output_forward(self._stagger_hidden(t1))"
NEW_ST = ("        # 双极性到时编码已经把强度写进时刻，再叠一层通道错位只会打乱这个映射。\n"
          "        t_fed = t1 if c.readout_mode == \"bipolar_latency\" else self._stagger_hidden(t1)\n"
          "        t2, v2, f2, n2 = self._output_forward(t_fed)")
assert OLD_ST in s
s = s.replace(OLD_ST, NEW_ST, 1)

# 5) 追加两个模块级工具函数
s = s + '''

def _amp_to_latency(amp: torch.Tensor, cap: float, t_max: int) -> torch.Tensor:
    """把非负幅度线性映射成发放时刻：幅度越大、到时越早。

    映射被截断在 [1, t_max-1]，保证每条线在整个窗口内都恰好发一个脉冲。
    """
    a = amp.clamp(min=0.0, max=float(cap))
    lat = (t_max - 1) - torch.round(a * (t_max - 1) / max(1.0, float(cap)))
    return lat.clamp(min=1, max=t_max - 1).to(torch.int32)


def _latency_to_tape(lat_pos: torch.Tensor, lat_neg: torch.Tensor,
                     t_max: int) -> torch.Tensor:
    """把两路时刻各自展开成单脉冲磁带并按通道维拼接，得到 (T, B, 2N)。"""
    b, n = lat_pos.shape
    tape = torch.zeros((t_max, b, 2 * n), dtype=torch.int32, device=lat_pos.device)
    bidx = torch.arange(b, device=lat_pos.device).view(b, 1).expand(b, n)
    cidx = torch.arange(n, device=lat_pos.device).view(1, n).expand(b, n)
    tape[lat_pos.long(), bidx, cidx] = 1
    tape[lat_neg.long(), bidx, n + cidx] = 1
    return tape
'''
io.open(P, "w", encoding="utf-8").write(s)
ast.parse(s)
print("tccrp.py 已加入双极性到时编码")
