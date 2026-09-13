"""让 top-k 筛掉的线真正不发放。

上一版把它们放在 t_max-1，也就是最晚时刻——它们**仍然发脉冲**。而零和权重对「所有输入线都
激活」的响应恰好是零（这正是共模免疫的另一面），于是输出层每个神经元收到的净注入都约为 0，
整层静默 0.97–0.999，精度 0.0001–0.0024。

改成：被筛掉的线时刻记作 t_max，表示窗口内不发放；展开磁带时按这个标记跳过。
这样稀疏性才是真的，零和权重也才重新对「哪些线激活」敏感。

用法：python3 tools/fix_bipolar_sparse.py
"""

import ast
import io

P = "/mnt/e/Works/hebbevent/snn_cuda/snn_cuda/tccrp.py"
s = io.open(P, encoding="utf-8").read()

OLD = '''                lat_all = torch.where(keep, lat_all,
                                      torch.full_like(lat_all, c.t_max - 1))'''
NEW = '''                # t_max 表示「窗口内不发放」。放在 t_max-1 是不够的——那也是一个脉冲，
                # 512 条线全激活时零和权重的净注入恰好为零，输出层会整层瘫掉。
                lat_all = torch.where(keep, lat_all, torch.full_like(lat_all, c.t_max))'''
assert OLD in s
s = s.replace(OLD, NEW, 1)

OLD_TAPE = '''    bidx = torch.arange(b, device=lat_pos.device).view(b, 1).expand(b, n)
    cidx = torch.arange(n, device=lat_pos.device).view(1, n).expand(b, n)
    tape[lat_pos.long(), bidx, cidx] = 1
    tape[lat_neg.long(), bidx, n + cidx] = 1
    return tape'''
NEW_TAPE = '''    bidx = torch.arange(b, device=lat_pos.device).view(b, 1).expand(b, n)
    cidx = torch.arange(n, device=lat_pos.device).view(1, n).expand(b, n)
    # 时刻等于 t_max 的线表示窗口内不发放（被 top-k 筛掉），直接跳过。
    vp = lat_pos < t_max
    vn = lat_neg < t_max
    tape[lat_pos.clamp(max=t_max - 1).long()[vp], bidx[vp], cidx[vp]] = 1
    tape[lat_neg.clamp(max=t_max - 1).long()[vn], bidx[vn], (n + cidx)[vn]] = 1
    return tape'''
assert OLD_TAPE in s, "找不到磁带展开"
s = s.replace(OLD_TAPE, NEW_TAPE, 1)

io.open(P, "w", encoding="utf-8").write(s)
ast.parse(s)
print("被筛掉的线现在真正不发放")
