"""读 runs/tccrp/*/seed_2026.json，打印逐轮与测试的严格 TTFS 指标，并修正「不可判率」的口径。

口径说明（这是本项目此前被算错的一个数字）：
严格 TTFS 判决要求「恰有一个输出神经元在 t < T 内越阈」。判定代码里
    silent = (最早达标时刻 >= T)，tie = (并列达标的神经元数 > 1)。
一个样本若静默，则 10 个神经元全部停在 t_max，并列数必然是 10 > 1，所以**静默样本一定也被计入并列**。
于是正确的读法是：
    不可判率 = tie_rate（并列率，已经包含静默）
    静默率只是 tie_rate 的一个子集，不是独立的失分项
    可判内准确率 = acc / (1 - tie_rate)
此前把 silent 与 tie 相加当成「不可判率」（例如 0.207 + 0.216 = 0.423），高估了不可判率，
从而把可判内准确率高估成 0.943（实际 0.694），也把主攻方向错误地导向「压不可判率」。
"""
import glob
import json
import sys
from pathlib import Path


def show(tag: str, ep, v: dict, note: str = "") -> None:
    dec = 1.0 - v["tie_rate"]
    inner = v["acc"] / dec if dec > 1e-9 else 0.0
    print(f"{tag:<24} ep{str(ep):>4} acc={v['acc']:.4f} tie={v['tie_rate']:.3f} "
          f"silent={v['silent_rate']:.3f} 可判率={dec:.3f} 可判内={inner:.4f} "
          f"gap={v['gap_mean']:+.1f} {note}")


def main() -> int:
    pats = sys.argv[1:] or ["runs/tccrp/*/seed_2026.json"]
    paths: list[str] = []
    for pat in pats:
        paths.extend(glob.glob(pat))
    if not paths:
        print("没有匹配的结果文件：" + " ".join(pats))
        return 1
    for p in sorted(paths):
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        c = d.get("config", {})
        print("=" * 124)
        print(f"{d['tag']}  mu_max={c.get('mu_max')} max_pairs={c.get('max_pairs')} "
              f"gain_delta={c.get('gain_delta')} gain_max={c.get('gain_max')} "
              f"n_hidden={c.get('n_hidden')} theta_spread={c.get('theta_spread')} "
              f"stagger_levels={c.get('stagger_levels')} epochs={len(d.get('history', []))}")
        for h in d.get("history", []):
            show(d["tag"], h["epoch"], h["val"])
        la = d["test"].get("acc_lookahead")
        note = f"lookahead={la:.4f}" if isinstance(la, float) else ""
        show(d["tag"], "TEST", d["test"], note=note)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
