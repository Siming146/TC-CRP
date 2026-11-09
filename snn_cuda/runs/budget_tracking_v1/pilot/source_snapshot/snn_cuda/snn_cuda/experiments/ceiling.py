"""测「表示层的信息上界」：同一隐藏层（随机冻结）下，各读出特征的线性可解码性。

回答的问题：**只靠输出层聚合，严格精度能不能迭代到 90？**

判定逻辑：
  * 输出层只有 n_class×K 个标量，且每个标量取自该神经元自己的整数状态。
    因此"任何只用输出层状态的聚合"其精度上界，不超过在**同一隐藏层**上直接做
    线性读出所能达到的精度（输出层只是隐藏层的一个映射，不会凭空产生信息）。
  * 先量出隐藏层各类特征的线性读出精度，就得到聚合这条路的天花板。
  * 若"首脉冲时刻"这一路本身够不到 90，则瓶颈既不在聚合也不在输出层宽度，
    而在**信息载体**（时刻 vs 幅度）。

三类特征（与仓库 §6.32 一致，便于对照）：
  f  首脉冲时刻（严格 TTFS 的信息载体）
  v  膜电位峰值（被阈值截断）
  g  未截断电导峰值（阈值设成 1e6 时膜电位收敛到电导本身）

用法：python -m snn_cuda.experiments.ceiling --n_hidden 256 1024
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

from snn_cuda.data import make_image_loaders
from snn_cuda.tccrp import TCCRPConfig, TCCRPTrainer


def _fit(X, Y, lam):
    Xn = torch.cat([X, torch.ones(X.shape[0], 1, device=X.device)], 1)
    return torch.linalg.solve(Xn.t() @ Xn + lam * torch.eye(Xn.shape[1], device=X.device),
                              Xn.t() @ Y)


def _apply(X, W):
    return torch.cat([X, torch.ones(X.shape[0], 1, device=X.device)], 1) @ W


def closed_form(Xtr, ytr, Xte, yte, lam=1e-3, n_out=10):
    """无梯度最小二乘线性读出（X 末尾拼截距列），返回测试精度。

    注意：多特征拼接时必须**整体**做一次中心化+标准化，否则不同量纲的特征
    （时刻 0–1024 vs 电位 0–100）会让病态程度差的特征主导解，出现「拼起来反而更差」。
    """
    mu = Xtr.mean(0, keepdim=True)
    sd = Xtr.std(0, keepdim=True).clamp(min=1e-6)
    Y = torch.nn.functional.one_hot(ytr.long(), n_out).float()
    W = _fit((Xtr - mu) / sd, Y, lam)
    pred = _apply((Xte - mu) / sd, W).argmax(1)
    return float((pred == yte).float().mean())


def cv_closed_form(X, y, n_out=10, folds=5, lam=1e-3, seed=0):
    """5 折交叉验证的线性读出精度（诚实泛化估计，不依赖单次划分）。"""
    n = X.shape[0]
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    accs = []
    for i in range(folds):
        te = perm[i * n // folds:(i + 1) * n // folds]
        trn = torch.cat([perm[:i * n // folds], perm[(i + 1) * n // folds:]])
        mu = X[trn].mean(0, keepdim=True)
        sd = X[trn].std(0, keepdim=True).clamp(min=1e-6)
        Y = torch.nn.functional.one_hot(y[trn].long(), n_out).float()
        W = _fit((X[trn] - mu) / sd, Y, lam)
        accs.append(float((_apply((X[te] - mu) / sd, W).argmax(1) == y[te]).float().mean()))
    return sum(accs) / len(accs)


def build_cfg(args, n_hidden) -> TCCRPConfig:
    from snn_cuda.data import DATASET_FLAT_SIZE
    n_in = DATASET_FLAT_SIZE[getattr(args, "dataset", "mnist")]
    return TCCRPConfig(
        n_in=n_in, n_hidden=n_hidden, n_out=10, k_per_class=1,
        t_max=1024, encode_mode="quantized_latency", n_levels=256, bright_first=True,
        v_th=args.v_th, v_th_hidden=args.v_th_hidden,
        tau_ticks=200, tmbr_ticks=20, refract_ticks=2,
        theta_spread=4, hidden_theta_spread=8, mu_max=4, max_pairs=1,
        freeze_hidden=True, neuron_model="bio", seed=args.seed, device="cuda",
    )


@torch.no_grad()
def collect_features(trainer, loader, limit):
    """取隐藏层三类特征：f（首脉冲时刻）、v（膜电位峰值）、g（未截断电导峰值）。

    注意：``TCCRPTrainer.forward`` 只返回隐藏层的 tape/first/count，不返回隐藏层膜电位
    （``_v1`` 是局部变量），因此这里直接调用内核取 v 与 g：
      * v：正常前向（逐神经元阈值），对时间轴取 max；
      * g：阈值设成 1e6（theta=None 才会真正生效），神经元全程不发放，膜电位收敛到电导本身。
    """
    cfg = trainer.cfg
    w_t = trainer.hidden.weight_t()
    fs, vs, gs, ys = [], [], [], []
    seen = 0
    for counts, labels in loader:
        counts = counts.to(trainer.device, non_blocking=True)
        offsets, units, _ = trainer.encode(counts)
        t_fed, v_fed, f_fed, _n = trainer.ext.lif_bio_forward_csr(
            offsets, units, w_t, trainer.theta_hidden_vec,
            cfg.v_th_hidden, cfg.tau_ticks, cfg.tmbr_ticks, cfg.refract_ticks)
        fs.append(f_fed.float().cpu())
        vs.append(v_fed.amax(dim=0).float().cpu())
        _t0, g_volt, _f0, _n0 = trainer.ext.lif_bio_forward_csr(
            offsets, units, w_t, None, 10 ** 6, cfg.tau_ticks, cfg.tmbr_ticks,
            cfg.refract_ticks)
        gs.append(g_volt.amax(dim=0).float().cpu())
        del t_fed, v_fed, f_fed, g_volt
        ys.append(labels.cpu())
        seen += counts.shape[0]
        if seen >= limit:
            break
    def cut(x):
        return torch.cat(x)[:limit]
    return cut(fs), cut(vs), cut(gs), cut(ys)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="表示层信息上界")
    p.add_argument("--n_hidden", type=int, nargs="+", default=[256, 1024])
    p.add_argument("--max_train", type=int, default=60000)
    p.add_argument("--max_test", type=int, default=10000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--v_th", type=int, default=24)
    p.add_argument("--v_th_hidden", type=int, default=8)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--dataset", default="mnist")
    args = p.parse_args(argv)

    loaders = make_image_loaders(args.dataset, batch_size=args.batch, v_max=255,
                                 max_train=args.max_train, seed=1701)
    rows = []
    for n_hid in args.n_hidden:
        cfg = build_cfg(args, n_hid)
        trainer = TCCRPTrainer(cfg)
        t0 = time.time()
        f_tr, v_tr, g_tr, y_tr = collect_features(trainer, loaders["train"], args.max_train - 1000)
        # 全部用 5 折 CV（在同一批训练样本上），避免单次划分与「同集拟合」的高估
        res = {
            "f": cv_closed_form(f_tr, y_tr),
            "v": cv_closed_form(v_tr, y_tr),
            "g": cv_closed_form(g_tr, y_tr),
            "f+v": cv_closed_form(torch.cat([f_tr, v_tr], 1), y_tr),
            "f+g": cv_closed_form(torch.cat([f_tr, g_tr], 1), y_tr),
            "f+v+g": cv_closed_form(torch.cat([f_tr, v_tr, g_tr], 1), y_tr),
        }
        row = {"n_hidden": n_hid, **res, "seconds": round(time.time() - t0, 1)}
        rows.append(row)
        print(f"n_hidden={n_hid:<5} | f={res['f']:.4f}  v={res['v']:.4f}  g={res['g']:.4f}  "
              f"| f+v={res['f+v']:.4f}  f+g={res['f+g']:.4f}  f+v+g={res['f+v+g']:.4f}"
              f"  ({row['seconds']}s)", flush=True)
        del trainer
        torch.cuda.empty_cache()

    out = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                       "..", "..", "runs", "agg_iter",
                                       f"ceiling_{args.dataset}.json"))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, ensure_ascii=False, indent=2)
    print(f"写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
