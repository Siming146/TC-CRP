"""把双极性到时编码从「绝对幅度映射」改成「逐样本 min-max 归一化」。

第一版用固定上限 cap=128 做绝对映射，结果精度 0.0005、静默 0.996：隐藏层首脉冲均值落在
877（窗口长 1024），大多数线挤在窗口末端，输出层根本来不及累积到阈值。

改成逐样本归一化后，一个样本内部 2N 条线的时刻必然从 1 铺到 t_max-1，样本之间的整体
幅度差异被消掉。兴奋与抑制两路合在一起做归一化，两者的相对大小因此也保留下来。

用法：python3 tools/fix_bipolar_rank.py
"""

import ast
import io

P = "/mnt/e/Works/hebbevent/snn_cuda/snn_cuda/tccrp.py"
s = io.open(P, encoding="utf-8").read()

OLD_BODY = '''    a = amp.clamp(min=0.0, max=float(cap))
    lat = (t_max - 1) - torch.round(a * (t_max - 1) / max(1.0, float(cap)))
    return lat.clamp(min=1, max=t_max - 1).to(torch.int32)'''
NEW_BODY = '''    lo = amp.amin(dim=1, keepdim=True)
    hi = amp.amax(dim=1, keepdim=True)
    norm = (amp - lo) / (hi - lo + 1e-6)
    lat = (t_max - 1) - torch.round(norm * (t_max - 1))
    return lat.clamp(min=1, max=t_max - 1).to(torch.int32)'''
assert OLD_BODY in s, "找不到旧函数体"
s = s.replace(OLD_BODY, NEW_BODY, 1)

OLD_DOC = '''    映射被截断在 [1, t_max-1]，保证每条线在整个窗口内都恰好发一个脉冲。
    """'''
NEW_DOC = '''    这里用**逐样本 min-max 归一化**：一个样本内部所有线的幅度被拉到 [0, 1] 再映射，
    因此 2N 条线必然铺满整个窗口，样本之间的整体幅度差异不会让时刻一起偏移。
    第一版用固定上限做绝对映射，首脉冲均值落在 877、精度只有 0.0005，就是栽在这里。
    """'''
assert OLD_DOC in s
s = s.replace(OLD_DOC, NEW_DOC, 1)

OLD_CALL = '''            lat_p = _amp_to_latency(cur.amax(dim=0).float(), c.bipolar_cap, c.t_max)
            lat_n = _amp_to_latency((-cur.amin(dim=0)).float(), c.bipolar_cap, c.t_max)'''
NEW_CALL = '''            # 兴奋幅度与抑制深度合在一起做归一化，两者的相对大小因此保留。
            amp_all = torch.cat([cur.amax(dim=0).float(),
                                 (-cur.amin(dim=0)).float()], dim=1)
            lat_all = _amp_to_latency(amp_all, c.bipolar_cap, c.t_max)
            n_hid = cur.shape[2]
            lat_p, lat_n = lat_all[:, :n_hid], lat_all[:, n_hid:]'''
assert OLD_CALL in s, "找不到 forward 里的调用"
s = s.replace(OLD_CALL, NEW_CALL, 1)

io.open(P, "w", encoding="utf-8").write(s)
ast.parse(s)
print("双极性编码已改为逐样本归一化")
