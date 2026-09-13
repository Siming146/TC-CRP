"""把 tccrp.py 里单一用途的 scb_transfer 扩展成统一的 stab_transfer，并补上 CLI。

为什么用脚本而不是行锚点：`"ok"`、`#### 结论` 这类重复短行会让 3 字符锚点碰撞，
本轮已经因此损坏过一次 tccrp.py（见 tools/fix_tccrp.py）。这里全部走精确字符串替换，
每步都 assert，改完立刻做语法检查。

用法：python3 tools/add_stab.py
"""

import ast
import io

TCP = "/mnt/e/Works/hebbevent/snn_cuda/snn_cuda/tccrp.py"
RUN = "/mnt/e/Works/hebbevent/snn_cuda/snn_cuda/experiments/run_tccrp.py"

# --------------------------------------------------------------------------
# 1) tccrp.py：调用点改名
# --------------------------------------------------------------------------
s = io.open(TCP, encoding="utf-8").read()

for a, b in [
    ("scb_transfer(vote_out, self.output.mu, c, self._gen, self.device)",
     "stab_transfer(vote_out, self.output.mu, c, self._gen, self.device)"),
    ("scb_transfer(vote_hid, self.hidden.mu, c, self._gen, self.device)",
     "stab_transfer(vote_hid, self.hidden.mu, c, self._gen, self.device)"),
]:
    assert a in s, a
    s = s.replace(a, b)

# --------------------------------------------------------------------------
# 2) tccrp.py：config 新增字段
# --------------------------------------------------------------------------
CFG_ANCHOR = "    scb_n_max: int = 24                # 单连接突触数量的硬上界（仅防溢出）"
assert CFG_ANCHOR in s
CFG_EXTRA = CFG_ANCHOR + """
    # ---- 其它稳定化候选（见 docs/results.md 6.26）----
    stab_lambda: float = 3e-4          # 乘性泄漏率：每个突触按 lambda*|w| 的概率减 1
    stab_target: float = 1568.0        # 归一化目标：把每行（或每个分支）的 |w| 之和缩放到它
    stab_budget: float = 0.0           # 预算投影阈值；0 表示不限
    stab_capture: int = 1              # 标记捕获：每行每 batch 允许的增强总量
    stab_branches: int = 8             # 分支归一化把输入线分成几组"""
s = s.replace(CFG_ANCHOR, CFG_EXTRA, 1)

# --------------------------------------------------------------------------
# 3) tccrp.py：追加 stab_transfer
# --------------------------------------------------------------------------
FUNC = '''

def stab_transfer(vote: torch.Tensor, mu: torch.Tensor, cfg: "TCCRPConfig",
                  generator: torch.Generator, device) -> torch.Tensor:
    """统一的稳定化转移：学习方向 + 可插拔的稳定机制（可逗号组合）。

    方向部分对所有模式一致：票数最高的 k 条请求增强、票数最低的 k 条请求清除，
    两者互不配对、不构成零和。稳定化由 cfg.transfer_mode 决定（可用逗号叠加）：

    * ``scb``            两条 Sigmoid 概率的随机生灭（偏置 gamma、陡度 tau）
    * ``multiplicative`` 乘性泄漏：每个突触按 lambda*|w| 的概率减 1。
                         稳态满足 增强率 = lambda*|w|，于是 |w| = 增强率/lambda，
                         不同连接因请求频率不同而有不同的稳态值，差异得以保留。
    * ``divnorm``        除法归一化：把每一行的 |w| 之和缩放到 stab_target（保序）
    * ``budget``         预算投影：只在行和超过 stab_budget 时整行等比缩回（不等式边界）
    * ``tagging``        标记捕获：每行每 batch 的增强总量上限为 stab_capture，按请求比例分配
    * ``branch``         分支归一化：输入线分成 stab_branches 组，组内缩放到目标的 1/g

    所有模式的共同点：稳定性来自每个突触自身的负反馈（乘性）或一条不等式边界（投影），
    学习信号只负责方向，因此不再需要「增强一个必须削弱另一个」。
    """
    n = mu.shape[0]
    k = max(1, int(cfg.scb_k))
    modes = [m.strip() for m in str(cfg.transfer_mode).split(",") if m.strip()]
    with torch.no_grad():
        idx_hi = vote.topk(k, dim=1).indices
        idx_lo = (-vote).topk(k, dim=1).indices
        rows = torch.arange(n, device=device).unsqueeze(1)
        active = vote.gather(1, idx_hi) > vote.gather(1, idx_lo)
        hi = torch.zeros_like(vote, dtype=torch.bool)
        lo = torch.zeros_like(vote, dtype=torch.bool)
        hi[rows, idx_hi] = active
        lo[rows, idx_lo] = active
        sign = torch.sign(mu)
        # 幅度为 0 的连接被增强时要先给它一个极性，否则 sign 恒为 0、永远长不出来
        zero_hi = hi & (sign == 0)
        if int(zero_hi.sum()) > 0:
            sign = torch.where(
                zero_hi,
                torch.randint(0, 2, mu.shape, generator=generator,
                              device=device, dtype=torch.int32) * 2 - 1,
                sign)

        # ---- 方向：请求 -> 实际增量 ----
        if "scb" in modes:
            nabs = mu.abs().float()
            p_plus = torch.sigmoid((cfg.scb_gamma_plus - nabs) / cfg.scb_tau_plus)
            p_minus = torch.sigmoid((nabs - cfg.scb_gamma_minus) / cfg.scb_tau_minus)
            do_plus = hi & (torch.rand(mu.shape, generator=generator, device=device) < p_plus)
            big = torch.zeros_like(vote, dtype=torch.bool)
            big[rows, mu.abs().topk(k, dim=1).indices] = True
            do_minus = big & (mu != 0) & (torch.rand(mu.shape, generator=generator,
                                                     device=device) < p_minus)
            delta = do_plus.to(mu.dtype) * sign - do_minus.to(mu.dtype) * sign
        elif "tagging" in modes:
            cap = max(1, int(cfg.stab_capture))
            req = hi.to(torch.int32)
            per_row = req.sum(dim=1, keepdim=True).clamp(min=1)
            grant = (req * cap) // per_row                 # 有限蛋白池按请求比例分配
            delta = grant.to(mu.dtype) * sign - lo.to(mu.dtype) * sign
        else:
            delta = hi.to(mu.dtype) * sign - lo.to(mu.dtype) * sign
        mu.add_(delta)

        # ---- 稳定化（按顺序叠加）----
        for m in modes:
            if m == "multiplicative":
                p_leak = (cfg.stab_lambda * mu.abs().float()).clamp(max=0.5)
                hit = (mu != 0) & (torch.rand(mu.shape, generator=generator,
                                              device=device) < p_leak)
                mu.sub_(hit.to(mu.dtype) * torch.sign(mu))
            elif m == "divnorm":
                tot = mu.abs().float().sum(dim=1, keepdim=True).clamp(min=1e-6)
                scale = (cfg.stab_target / tot)
                scaled = torch.round(mu.float() * scale).clamp(-1000, 1000)
                mu.copy_(scaled.to(mu.dtype))
            elif m == "budget" and cfg.stab_budget > 0:
                tot = mu.abs().float().sum(dim=1, keepdim=True).clamp(min=1e-6)
                over = (tot > cfg.stab_budget).float()
                scale = over * (cfg.stab_budget / tot) + (1.0 - over)
                scaled = torch.round(mu.float() * scale).clamp(-1000, 1000)
                mu.copy_(scaled.to(mu.dtype))
            elif m == "branch":
                g = max(2, int(cfg.stab_branches))
                width = mu.shape[1] // g
                if width > 0:
                    head = mu[:, :g * width].view(n, g, width).float()
                    tot = head.abs().sum(dim=2, keepdim=True).clamp(min=1e-6)
                    tgt = float(cfg.stab_target) / g
                    head = torch.round(head * (tgt / tot)).clamp(-1000, 1000)
                    mu[:, :g * width] = head.view(n, g * width).to(mu.dtype)

        mu.clamp_(-int(cfg.scb_n_max), int(cfg.scb_n_max))
        changed = int((delta != 0).sum())
        return torch.tensor([changed, 0, 0, 0], dtype=torch.int32, device=device)
'''
s = s + FUNC
io.open(TCP, "w", encoding="utf-8").write(s)
ast.parse(s)
print("tccrp.py 已更新并通过语法检查")

# --------------------------------------------------------------------------
# 4) run_tccrp.py：CLI 与 make_config
# --------------------------------------------------------------------------
r = io.open(RUN, encoding="utf-8").read()

OLD_MODE = '''    p.add_argument("--transfer_mode", default="conserved", choices=["conserved", "scb"],
                   help="conserved：成对守恒转移（行和恒为 0）；scb：按 Sigmoid 概率独立生灭")'''
NEW_MODE = '''    p.add_argument("--transfer_mode", default="conserved",
                   help="conserved：成对守恒转移；否则填一个或多个稳定化机制，用逗号分隔："
                        "scb / multiplicative / divnorm / budget / tagging / branch")'''
assert OLD_MODE in r
r = r.replace(OLD_MODE, NEW_MODE, 1)

OLD_NMAX = '''    p.add_argument("--scb_n_max", type=int, default=24, help="单连接突触数量的硬上界")'''
NEW_NMAX = OLD_NMAX + '''
    p.add_argument("--stab_lambda", type=float, default=3e-4, help="乘性泄漏率 lambda")
    p.add_argument("--stab_target", type=float, default=1568.0, help="归一化目标（每行 |w| 之和）")
    p.add_argument("--stab_budget", type=float, default=0.0, help="预算投影阈值，0 表示不限")
    p.add_argument("--stab_capture", type=int, default=1, help="标记捕获：每行每 batch 的增强总量")
    p.add_argument("--stab_branches", type=int, default=8, help="分支归一化的分支数")'''
assert OLD_NMAX in r
r = r.replace(OLD_NMAX, NEW_NMAX, 1)

OLD_CFG = "        scb_k=args.scb_k, scb_n_max=args.scb_n_max,"
NEW_CFG = OLD_CFG + """
        stab_lambda=args.stab_lambda, stab_target=args.stab_target,
        stab_budget=args.stab_budget, stab_capture=args.stab_capture,
        stab_branches=args.stab_branches,"""
assert OLD_CFG in r
r = r.replace(OLD_CFG, NEW_CFG, 1)

io.open(RUN, "w", encoding="utf-8").write(r)
ast.parse(r)
print("run_tccrp.py 已更新并通过语法检查")
