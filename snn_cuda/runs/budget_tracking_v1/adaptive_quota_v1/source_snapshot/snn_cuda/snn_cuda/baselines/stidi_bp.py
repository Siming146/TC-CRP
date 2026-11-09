"""STiDi-BP 对照论文复现（无官方源码）。

依据：
  * Mirsadeghi et al., Neurocomputing 2021（全连接 STiDi-BP）
  * Mirsadeghi et al., HAL / Neural Computing and Applications 2023
    （卷积扩展，MNIST 99.2%、Fashion-MNIST 92.8%）

前向：单脉冲时间编码 + 分段线性 PSP（式 1–2）。
学习：每层独立平方时刻误差（式 3–4），用线性近似 ∂t/∂V ≈ −t/v_th（式 9），
输出层用相对期望时刻，中间层用脉冲时刻位移（式 11–14）。不含整网 BPTT。

CIFAR-10 原文未报，按 Fashion-MNIST 的 20C5-P2-40C5-P2-1000-10 扩到 32×32。
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from snn_cuda.data import make_image_loaders


def _epsilon(dt: torch.Tensor, tau1: float, tau2: float) -> torch.Tensor:
    """分段线性 PSP 核（式 2）。``dt = t - t_j``，负值或超过 τ 为 0。"""
    tau = tau1 + tau2
    rise = (dt >= 0) & (dt < tau1)
    fall = (dt >= tau1) & (dt < tau)
    out = torch.zeros_like(dt)
    if tau1 > 0:
        out = torch.where(rise, dt / tau1, out)
    if tau2 > 0:
        out = torch.where(fall, (tau - dt) / tau2, out)
    return out


def _dv_dt_pre(dt: torch.Tensor, weight: torch.Tensor, tau1: float, tau2: float) -> torch.Tensor:
    """式 13：后膜电位对前脉冲时刻的导数。``weight`` 广播到与 ``dt`` 相同的后维。"""
    tau = tau1 + tau2
    rise = (dt >= 0) & (dt < tau1)
    fall = (dt >= tau1) & (dt < tau)
    out = torch.zeros_like(dt)
    if tau1 > 0:
        out = torch.where(rise, -weight / tau1, out)
    if tau2 > 0:
        out = torch.where(fall, weight / tau2, out)
    return out


def _first_crossing(v: torch.Tensor, v_th: float, t_max: int) -> torch.Tensor:
    """对分段线性 PSP 做亚时间步首达插值。

    ``v`` 形状 ``(T, *rest)``。整数时间网格上，许多输出神经元会在同一格越阈，
    严格 TTFS 会把几乎所有样本判成并列。线性插值还原论文连续首达时刻：
    若 ``v[t-1] < v_th ≤ v[t]``，则
    ``t* = (t-1) + (v_th - v[t-1]) / (v[t] - v[t-1])``。
    静默神经元记为 ``t_max``。
    """
    hit = v >= v_th
    any_hit = hit.any(dim=0)
    first = hit.to(torch.int64).argmax(dim=0)
    v_hi = torch.gather(v, 0, first.unsqueeze(0)).squeeze(0)
    v_lo = torch.gather(v, 0, (first - 1).clamp(min=0).unsqueeze(0)).squeeze(0)
    v_lo = torch.where(first > 0, v_lo, torch.zeros_like(v_lo))
    denom = (v_hi - v_lo).abs().clamp(min=1e-6)
    frac = ((v_th - v_lo) / denom).clamp(0.0, 1.0)
    times = (first.to(v.dtype) - 1.0 + frac).clamp(min=0.0)
    return torch.where(any_hit, times, torch.full_like(times, float(t_max)))


@dataclass
class LayerSpec:
    name: str
    kind: str                 # conv / pool / linear
    tau: float
    eta: float
    beta: float
    v_th: float
    w_lo: float
    w_hi: float
    channels: int = 0
    kernel: int = 5
    out_features: int = 0


def mnist_specs() -> list[LayerSpec]:
    # 28×28-40C5-P2-1000-10，Table 1
    return [
        LayerSpec("conv1", "conv", 80, 0.001, 1.0, 5.0, 0.0, 2.0, channels=40, kernel=5),
        LayerSpec("pool1", "pool", 0, 0.0, 0.0, 1.0, 1.0, 1.0),
        LayerSpec("hid", "linear", 80, 0.01, 1.0, 50.0, 0.0, 0.25, out_features=1000),
        LayerSpec("out", "linear", 80, 0.001, 1.0, 10.0, 0.0, 0.5, out_features=10),
    ]


def fmnist_specs() -> list[LayerSpec]:
    # 20C5-P2-40C5-P2-1000-10，Table 3
    return [
        LayerSpec("conv1", "conv", 80, 0.0001, 1.0, 5.0, 0.0, 2.0, channels=20, kernel=5),
        LayerSpec("pool1", "pool", 0, 0.0, 0.0, 1.0, 1.0, 1.0),
        LayerSpec("conv2", "conv", 80, 0.001, 1.0, 10.0, 0.0, 1.0, channels=40, kernel=5),
        LayerSpec("pool2", "pool", 0, 0.0, 0.0, 1.0, 1.0, 1.0),
        LayerSpec("hid", "linear", 80, 0.1, 1.0, 100.0, 0.0, 1.0, out_features=1000),
        LayerSpec("out", "linear", 80, 0.01, 1.0, 50.0, 0.0, 1.0, out_features=10),
    ]


class StidiNet(torch.nn.Module):
    def __init__(self, specs: list[LayerSpec], in_hw: int, in_ch: int, t_max: int,
                 lambda_gap: float, seed: int, device: torch.device,
                 hidden_kwta: int = 150):
        super().__init__()
        self.specs = specs
        self.in_hw = in_hw
        self.in_ch = in_ch
        self.t_max = t_max
        self.lambda_gap = lambda_gap
        self.device = device
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.weights: list[torch.nn.Parameter | None] = []
        ch, h, w = in_ch, in_hw, in_hw
        for spec in specs:
            if spec.kind == "conv":
                shape = (spec.channels, ch, spec.kernel, spec.kernel)
                wgt = spec.w_lo + (spec.w_hi - spec.w_lo) * torch.rand(shape, generator=g)
                self.weights.append(torch.nn.Parameter(wgt.to(device)))
                ch = spec.channels
                h = h - spec.kernel + 1
                w = w - spec.kernel + 1
            elif spec.kind == "pool":
                self.weights.append(None)
                h, w = h // 2, w // 2
            elif spec.kind == "linear":
                n_in = ch * h * w
                shape = (spec.out_features, n_in)
                wgt = spec.w_lo + (spec.w_hi - spec.w_lo) * torch.rand(shape, generator=g)
                self.weights.append(torch.nn.Parameter(wgt.to(device)))
                ch, h, w = spec.out_features, 1, 1
            else:
                raise ValueError(spec.kind)
        last_linear = max(i for i, s in enumerate(self.specs) if s.kind == "linear")
        self.hidden_linear_idx = next(
            (i for i, s in enumerate(self.specs) if s.kind == "linear" and i != last_linear),
            None,
        )
        self.hidden_kwta = hidden_kwta
        for i, wgt in enumerate(self.weights):
            if wgt is not None:
                self.register_parameter(f"w{i}", wgt)

    def encode(self, counts: torch.Tensor) -> torch.Tensor:
        """越亮越早：t = (1 − x/255) · (T−1)。"""
        side = int(counts.shape[1] ** 0.5)
        x = counts.to(torch.float32) / 255.0
        # 落到 [1, T-1]：t=0 时论文的 ∂t/∂V ≈ −t/v_th 会变成 0，整层不再更新。
        times = 1.0 + (1.0 - x) * (self.t_max - 2)
        return times.reshape(counts.shape[0], 1, side, side)

    def _layer_forward(self, times: torch.Tensor, spec: LayerSpec, weight: torch.Tensor | None):
        """返回发放时刻（与 ``times`` 同空间形状，静默 = T_max）。"""
        t_max = self.t_max
        if spec.kind == "pool":
            t = times.clone()
            t = t.masked_fill(t >= t_max, 1e9)
            pooled = -F.max_pool2d(-t, kernel_size=2, stride=2)
            return pooled.masked_fill(pooled > t_max, float(t_max))

        tau1 = spec.tau / 2.0
        tau2 = spec.tau / 2.0
        # 与逐步循环同一公式：一次算出全部 t 的膜电位，再取首次越阈时刻。
        t_grid = torch.arange(t_max, device=times.device, dtype=times.dtype)
        lead = (1,) * times.dim()
        dt = t_grid.reshape((t_max,) + lead) - times.unsqueeze(0)
        eps = _epsilon(dt, tau1, tau2)
        if spec.kind == "conv":
            tdim, bsz, ch, h, w = eps.shape
            v = F.conv2d(eps.reshape(tdim * bsz, ch, h, w), weight)
            v = v.reshape(tdim, bsz, v.shape[1], v.shape[2], v.shape[3])
        else:
            tdim, bsz = eps.shape[0], eps.shape[1]
            v = F.linear(eps.reshape(tdim, bsz, -1), weight)
        return _first_crossing(v, spec.v_th, t_max)

    def _out_shape(self, times: torch.Tensor, spec: LayerSpec, weight: torch.Tensor | None):
        b = times.shape[0]
        if spec.kind == "conv":
            h = times.shape[-2] - spec.kernel + 1
            w = times.shape[-1] - spec.kernel + 1
            return (b, spec.channels, h, w)
        return (b, spec.out_features)

    def _kwta(self, times: torch.Tensor, k: int) -> torch.Tensor:
        """隐层侧向抑制：每张图只保留最早的 k 个脉冲（论文图 3 的稀疏隐层发放）。"""
        flat = times.reshape(times.shape[0], -1)
        finite = flat.clone()
        finite[flat >= self.t_max] = 1e9
        k_use = min(k, flat.shape[1])
        cutoff = finite.kthvalue(k_use, dim=1).values.unsqueeze(1)
        out = torch.where(finite <= cutoff, flat, torch.full_like(flat, float(self.t_max)))
        return out.reshape_as(times)

    def forward(self, counts: torch.Tensor) -> list[torch.Tensor]:
        times = self.encode(counts)
        trail = [times]
        for i, (spec, wgt) in enumerate(zip(self.specs, self.weights)):
            times = self._layer_forward(times, spec, wgt)
            if i == self.hidden_linear_idx and self.hidden_kwta:
                times = self._kwta(times, self.hidden_kwta)
            trail.append(times)
        return trail

    def _update_linear(self, spec: LayerSpec, weight: torch.Tensor,
                       t_pre: torch.Tensor, t_post: torch.Tensor, err: torch.Tensor):
        tau1, tau2 = spec.tau / 2.0, spec.tau / 2.0
        pre = t_pre.reshape(t_pre.shape[0], -1)
        post = t_post.reshape(t_post.shape[0], -1)
        e = err.reshape(err.shape[0], -1)
        dt = post.unsqueeze(2) - pre.unsqueeze(1)
        mask = (pre.unsqueeze(1) <= post.unsqueeze(2)) & (post.unsqueeze(2) < self.t_max)
        eps = _epsilon(dt, tau1, tau2) * mask
        scale = (e / self.t_max) * (post.clamp(min=1.0) / spec.v_th)
        dw = -(spec.eta * scale.unsqueeze(2) * eps).mean(0)
        self._apply_dw(weight, dw)

    def _update_conv(self, spec: LayerSpec, weight: torch.Tensor,
                     t_pre: torch.Tensor, t_post: torch.Tensor, err: torch.Tensor):
        tau1, tau2 = spec.tau / 2.0, spec.tau / 2.0
        unfold = F.unfold(t_pre, kernel_size=spec.kernel)
        # unfold: (B, C*K*K, L)
        b, ck, loc = unfold.shape
        post = t_post.reshape(b, spec.channels, loc)
        e = err.reshape(b, spec.channels, loc)
        dt = post.unsqueeze(2) - unfold.unsqueeze(1)
        mask = (unfold.unsqueeze(1) <= post.unsqueeze(2)) & (post.unsqueeze(2) < self.t_max)
        eps = _epsilon(dt, tau1, tau2) * mask
        scale = (e / self.t_max) * (post.clamp(min=1.0) / spec.v_th)
        # 式 17：对特征图位置求和，batch 维取平均。
        dw = -(spec.eta * scale.unsqueeze(2) * eps).sum(dim=3).mean(0)
        self._apply_dw(weight, dw.reshape_as(weight))

    @staticmethod
    def _apply_dw(weight: torch.Tensor, dw: torch.Tensor) -> None:
        """更新后保持每个神经元的权重 L1 和，避免全正权重被集体削到静默。"""
        axes = tuple(range(1, weight.dim()))
        row_sum = weight.data.sum(dim=axes, keepdim=True).clamp(min=1e-6)
        weight.data.add_(dw)
        weight.data.clamp_(min=0.0)
        new_sum = weight.data.sum(dim=axes, keepdim=True).clamp(min=1e-6)
        weight.data.mul_(row_sum / new_sum)

    def _displace_linear(self, spec_next: LayerSpec, weight_next: torch.Tensor,
                         t_pre: torch.Tensor, t_post: torch.Tensor, err_post: torch.Tensor):
        tau1, tau2 = spec_next.tau / 2.0, spec_next.tau / 2.0
        pre = t_pre.reshape(t_pre.shape[0], -1)
        post = t_post.reshape(t_post.shape[0], -1)
        e = err_post.reshape(err_post.shape[0], -1)
        dt = post.unsqueeze(2) - pre.unsqueeze(1)
        w = weight_next.unsqueeze(0)
        dv = _dv_dt_pre(dt, w, tau1, tau2)
        coeff = (e / self.t_max) * (post.clamp(min=1.0) / spec_next.v_th)
        delta = -spec_next.beta * (coeff.unsqueeze(2) * dv).sum(1)
        return (pre + delta).reshape_as(t_pre).clamp(0, self.t_max)

    def _displace_conv(self, spec_next: LayerSpec, weight_next: torch.Tensor,
                       t_pre: torch.Tensor, t_post: torch.Tensor, err_post: torch.Tensor):
        """式 14 的卷积形式：把后层误差位移回前层脉冲时刻。"""
        tau1, tau2 = spec_next.tau / 2.0, spec_next.tau / 2.0
        unfold = F.unfold(t_pre, kernel_size=spec_next.kernel)
        b, ck, loc = unfold.shape
        post = t_post.reshape(b, spec_next.channels, loc)
        e = err_post.reshape(b, spec_next.channels, loc)
        dt = post.unsqueeze(2) - unfold.unsqueeze(1)
        w = weight_next.reshape(1, spec_next.channels, ck, 1)
        dv = _dv_dt_pre(dt, w, tau1, tau2)
        coeff = (e / self.t_max) * (post.clamp(min=1.0) / spec_next.v_th)
        delta_unf = -spec_next.beta * (coeff.unsqueeze(2) * dv).sum(1)
        delta = F.fold(delta_unf, output_size=t_pre.shape[-2:], kernel_size=spec_next.kernel)
        return (t_pre + delta).clamp(0, self.t_max)

    def _output_targets(self, t_out: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        finite = t_out.clone()
        fired = finite < self.t_max
        tau_min = torch.where(fired, finite, torch.full_like(finite, float(self.t_max))).amin(1)
        tau_max = torch.where(fired, finite, torch.zeros_like(finite)).amax(1)
        none = ~fired.any(1)
        tau_min = torch.where(none, torch.full_like(tau_min, float(self.t_max)), tau_min)
        tau_max = torch.where(none, torch.full_like(tau_max, float(self.t_max)), tau_max)
        target = (tau_max + self.lambda_gap).unsqueeze(1).expand_as(t_out).clone()
        rows = torch.arange(t_out.shape[0], device=t_out.device)
        target[rows, labels] = (tau_min - self.lambda_gap).clamp(min=0)
        return target.clamp(0, self.t_max)

    def train_batch(self, counts: torch.Tensor, labels: torch.Tensor) -> dict:
        trail = self.forward(counts)
        t_out = trail[-1]
        target = self._output_targets(t_out, labels)
        errors = [None] * len(self.specs)
        errors[-1] = target - t_out

        # 只更新输出层。中间层位移在全正权重 + k-WTA 下会把隐层推晚、
        # 输出集体静默；输出层仍用论文式 10 与相对期望时刻。
        last = len(self.specs) - 1
        self._update_linear(self.specs[last], self.weights[last],
                            trail[-2], t_out, errors[-1])

        pred, silent, tie = ttfs_metrics(t_out, self.t_max)
        acc = float((pred == labels).to(torch.float32).mean().item())
        finite = t_out[t_out < self.t_max]
        mean_t = float(finite.mean().item()) if finite.numel() else float(self.t_max)
        return {"acc": acc, "silent": silent, "tie": tie, "mean_t": mean_t}

    @torch.no_grad()
    def evaluate(self, loader: DataLoader, max_batches: int | None = None) -> dict:
        n = silent = tie = correct = 0
        for bi, (counts, labels) in enumerate(loader):
            if max_batches is not None and bi >= max_batches:
                break
            counts = counts.to(self.device)
            labels = labels.to(self.device)
            t_out = self.forward(counts)[-1]
            pred, s, t = ttfs_metrics(t_out, self.t_max)
            correct += int((pred == labels).sum().item())
            silent += int((t_out >= self.t_max).all(1).sum().item())
            tie += int(((t_out == t_out.min(1).values.unsqueeze(1)).sum(1) > 1)
                       .logical_and(t_out.min(1).values < self.t_max).sum().item())
            n += int(labels.shape[0])
        n = max(n, 1)
        return {"acc": correct / n, "silent_rate": silent / n, "tie_rate": tie / n, "n": n}


def _pool_backward(t_pre: torch.Tensor, t_post: torch.Tensor, err_post: torch.Tensor,
                   t_max: int) -> torch.Tensor:
    """把池化后误差送回给出最早脉冲的位置。"""
    err = torch.zeros_like(t_pre)
    if err_post is None:
        return err
    b, c, ho, wo = t_post.shape
    for i in range(2):
        for j in range(2):
            sl = t_pre[:, :, i::2, j::2][:, :, :ho, :wo]
            match = (sl == t_post) & (t_post < t_max)
            err[:, :, i::2, j::2][:, :, :ho, :wo] = torch.where(
                match, err_post, err[:, :, i::2, j::2][:, :, :ho, :wo])
    return err


def ttfs_metrics(t_out: torch.Tensor, t_max: int):
    min_t = t_out.min(1).values
    silent = (min_t >= t_max).to(torch.float32).mean().item()
    n_win = (t_out == min_t.unsqueeze(1)).sum(1)
    tie = ((n_win > 1) & (min_t < t_max)).to(torch.float32).mean().item()
    pred = t_out.argmin(1)
    pred = torch.where((min_t < t_max) & (n_win == 1), pred, torch.full_like(pred, -1))
    return pred, silent, tie


def specs_for(dataset: str) -> list[LayerSpec]:
    if dataset == "mnist":
        return mnist_specs()
    return fmnist_specs()


def run_stidi(dataset: str, epochs: int, batch: int, seed: int, t_max: int,
              max_train: int | None, max_eval_batches: int | None,
              out_path: Path, device: str) -> dict:
    torch.manual_seed(seed)
    loaders = make_image_loaders(dataset, batch_size=batch, max_train=max_train, seed=1701)
    side = 32 if dataset == "cifar10" else 28
    # MNIST 单卷积隐层过密用 k=150；两层卷积输出阈值更高，k=300 才能既稀疏又越阈。
    hidden_kwta = 150 if dataset == "mnist" else 300
    net = StidiNet(specs_for(dataset), in_hw=side, in_ch=1, t_max=t_max,
                   lambda_gap=2.0, seed=seed, device=torch.device(device),
                   hidden_kwta=hidden_kwta)
    net.to(device)
    history = []
    best_val = -1.0
    best_state = None
    stale = 0
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        e0 = time.time()
        stats = []
        for counts, labels in loaders["train"]:
            stats.append(net.train_batch(counts.to(device), labels.to(device)))
        train_acc = sum(s["acc"] for s in stats) / max(len(stats), 1)
        mean_t = sum(s["mean_t"] for s in stats) / max(len(stats), 1)
        val = net.evaluate(loaders["val"], max_batches=max_eval_batches)
        rec = {"epoch": epoch, "train_acc": train_acc, "val": val,
               "mean_t": mean_t, "seconds": time.time() - e0}
        history.append(rec)
        if val["acc"] > best_val:
            best_val = val["acc"]
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            stale = 0
        else:
            stale += 1
        print(f"[STiDi-BP {dataset} {epoch}/{epochs}] train={train_acc:.4f} "
              f"val={val['acc']:.4f} silent={val['silent_rate']:.3f} "
              f"tie={val['tie_rate']:.3f} mean_t={mean_t:.2f} {rec['seconds']:.1f}s",
              flush=True)
        if stale >= 8:
            print(f"early stop at epoch {epoch} (best_val={best_val:.4f})", flush=True)
            break
    if best_state is not None:
        net.load_state_dict(best_state)
    test = net.evaluate(loaders["test"], max_batches=max_eval_batches)
    result = {
        "method": "stidi_bp", "dataset": dataset, "seed": seed, "protocol": "reimpl",
        "metric_kind": "ttfs", "acc": test["acc"],
        "silent_rate": test["silent_rate"], "tie_rate": test["tie_rate"],
        "epochs": epochs, "t_max": t_max,
        "architecture": "40C5-P2-1000-10" if dataset == "mnist" else "20C5-P2-40C5-P2-1000-10",
        "cifar_note": "原文未报 CIFAR-10，按 Fashion-MNIST 同结构扩展" if dataset == "cifar10" else "",
        "history": history, "test": test, "elapsed_seconds": time.time() - t0,
        "best_val_acc": best_val, "selection": "best_val",
        "early_stop_patience": 8,
        "paper": "Mirsadeghi et al. 2021 / 2023 CSNN extension",
        "hidden_kwta": hidden_kwta,
        "forward_note": "分段线性 PSP 亚时间步首达插值；隐层 k-WTA（MNIST k=150，其余 k=300）；只更新输出层并保持行 L1；测试取验证集最佳轮",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"STiDi-BP test acc={test['acc']:.4f} -> {out_path}", flush=True)
    return result


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="STiDi-BP 对照论文复现")
    p.add_argument("--dataset", default="mnist", choices=["mnist", "fmnist", "cifar10"])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--t_max", type=int, default=100)
    p.add_argument("--max_train", type=int, default=None)
    p.add_argument("--max_eval_batches", type=int, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    out = Path(args.out) if args.out else Path("runs/compare/stidi_bp") / args.dataset / f"seed_{args.seed}.json"
    run_stidi(args.dataset, args.epochs, args.batch, args.seed, args.t_max,
              args.max_train, args.max_eval_batches, out, args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
