"""给输出层加「每类 K 个神经元」的支持（k_per_class）。

动机：人类认可的方向是保持完整 SNN 与 TTFS 训练不变，只换最后聚合。但实测表明只靠 10 个输出
神经元的单标量聚合最多到 0.6193（8192 档），短板是输出层的信息宽度。本脚本把输出层从「每类 1 个
神经元」放宽到「每类 K 个」，训练规则一字不改——仍然是守恒整数转移 + 名次竞争，只是把
「正确类神经元」的判据从 `i == c` 改成 `i / K == c`（神经元按「类外层」排列，第 i 个属于类 i // K）。

改动清单：
  csrc/tccrp.cu     vote kernel 加 k_per_class 参数，正确类判据改成整除
  csrc/binding.cpp  tccrp_votes 加 k_per_class，pybind 默认 1（向后兼容）
  snn_cuda/tccrp.py TCCRPConfig 加 k_per_class；输出层宽度、逐神经元阈值、票数与聚合都跟着改

每一步都 assert 命中唯一锚点；Python 文件收尾做 ast 语法检查。
"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CU = ROOT / "csrc" / "tccrp.cu"
BIND = ROOT / "csrc" / "binding.cpp"
PY = ROOT / "snn_cuda" / "tccrp.py"


def sub_once(text: str, old: str, new: str, what: str) -> str:
    n = text.count(old)
    assert n == 1, f"{what}：锚点出现 {n} 次，期望 1 次"
    return text.replace(old, new, 1)


# ---------------------------------------------------------------- 1) tccrp.cu
cu = CU.read_text(encoding="utf-8")

cu = sub_once(
    cu,
    """    const int gain_delta,                   // 分级转移的时间常数（越大越保守）
    const int gain_max,                     // 单次转移的分级上限（>= 1）
    const int is_output)                    // 1 = 输出层（用时间竞争立场），0 = 隐藏层（用权重投票）""",
    """    const int gain_delta,                   // 分级转移的时间常数（越大越保守）
    const int gain_max,                     // 单次转移的分级上限（>= 1）
    const int is_output,                    // 1 = 输出层（用时间竞争立场），0 = 隐藏层（用权重投票）
    const int k_per_class)                  // 输出层每类几个神经元；神经元按「类外层」排列，第 i 个属于类 i/k""",
    "cu kernel 签名")

cu = sub_once(
    cu,
    """            if (i == c) {""",
    """            if (i / k_per_class == c) {   // 该神经元是否属于正确类（k_per_class=1 时即原来的 i == c）""",
    "cu 正确类判据")

cu = sub_once(
    cu,
    """    int64_t gain_delta,
    int64_t gain_max,
    bool is_output)
{""",
    """    int64_t gain_delta,
    int64_t gain_max,
    bool is_output,
    int64_t k_per_class)
{""",
    "cu host 签名")

cu = sub_once(
    cu,
    """        (int)gain_delta, (int)gain_max, is_output ? 1 : 0);""",
    """        (int)gain_delta, (int)gain_max, is_output ? 1 : 0, (int)k_per_class);""",
    "cu kernel launch")

CU.write_text(cu, encoding="utf-8")
print("tccrp.cu 已改")

# ------------------------------------------------------------ 2) binding.cpp
bd = BIND.read_text(encoding="utf-8")

bd = sub_once(
    bd,
    """    int64_t gain_delta,
    int64_t gain_max,
    bool is_output);""",
    """    int64_t gain_delta,
    int64_t gain_max,
    bool is_output,
    int64_t k_per_class);""",
    "binding 声明")

bd = sub_once(
    bd,
    """          pybind11::arg("is_output"));         // 是否输出层""",
    """          pybind11::arg("is_output"),           // 是否输出层
          pybind11::arg("k_per_class") = 1);    // 输出层每类几个神经元（默认 1，向后兼容）""",
    "binding 注册")

BIND.write_text(bd, encoding="utf-8")
print("binding.cpp 已改")

# --------------------------------------------------------------- 3) tccrp.py
py = PY.read_text(encoding="utf-8")

py = sub_once(
    py,
    """    n_out: int = 10
""",
    """    n_out: int = 10
    k_per_class: int = 1              # 输出层每类几个神经元；神经元按「类外层」排列（第 i 个属于类 i//k）；
                                      # 训练规则不变，只是「正确类神经元」的判据从 i == c 变成 i/k == c。
                                      # 每类多个代表补的是输出层的信息宽度——单标量聚合下 10 个神经元最多到 0.62。
""",
    "py 配置项")

py = sub_once(
    py,
    """        self.output = ConservedIntegerLayer(cfg.n_out, out_width, cfg.mu_max, generator, self.device)""",
    """        self.n_units = cfg.n_out * cfg.k_per_class      # 输出层神经元总数（每类 k_per_class 个）
        self.output = ConservedIntegerLayer(self.n_units, out_width, cfg.mu_max, generator, self.device)""",
    "py 输出层宽度")

py = sub_once(
    py,
    """            off = torch.randint(-cfg.theta_spread, cfg.theta_spread + 1, (cfg.n_out,),
                                generator=generator, device=self.device)""",
    """            off = torch.randint(-cfg.theta_spread, cfg.theta_spread + 1, (self.n_units,),
                                generator=generator, device=self.device)""",
    "py 逐神经元阈值")

py = sub_once(
    py,
    """        t_correct = first_out[rows, labels]
        masked = first_out.clone()
        masked[rows, labels] = c.t_max + 1
        first_wrong = masked.min(dim=1).values""",
    """        if c.k_per_class > 1:
            # 每类 K 个神经元：正确类的得分取该类里最早的首事件，最早错误类取「其它类里最早的那个」
            fo = first_out.view(-1, c.n_out, c.k_per_class)
            t_correct = fo[rows, labels].min(dim=1).values
            masked = fo.clone()
            masked[rows, labels] = c.t_max + 1
            first_wrong = masked.min(dim=2).values.min(dim=1).values
        else:
            t_correct = first_out[rows, labels]
            masked = first_out.clone()
            masked[rows, labels] = c.t_max + 1
            first_wrong = masked.min(dim=1).values""",
    "py 正确/错误类聚合")

py = sub_once(
    py,
    """            t_correct, first_wrong, None, None, 0, c.t_max,
            c.gain_delta, c.gain_max, True)""",
    """            t_correct, first_wrong, None, None, 0, c.t_max,
            c.gain_delta, c.gain_max, True, c.k_per_class)""",
    "py 输出层投票调用")

py = sub_once(
    py,
    """                None, None, hid_threshold, support, c.n_out, c.t_max,
                c.gain_delta, c.gain_max, False)""",
    """                None, None, hid_threshold, support, self.n_units, c.t_max,
                c.gain_delta, c.gain_max, False, 1)""",
    "py 隐藏层投票调用")

# 新增：多神经元输出的聚合读出（只读输出层那 10K 个神经元自己的量，不动结构也不动训练）
py = sub_once(
    py,
    """    @staticmethod
    def lookahead_ttfs_predict(""",
    '''    @staticmethod
    def multi_unit_predict(first_output: torch.Tensor, count_output: torch.Tensor,
                           n_class: int, k_per_class: int, n_steps: int,
                           mode: str = "count_first"):
        """把输出层 n_class*k_per_class 个神经元的读数聚合成类别判决。

        神经元按「类外层」排列，所以第 i 个属于类 i // k_per_class。全部只用到输出层这些神经元
        自己的两个量（首事件时刻、窗口内发放次数），不引入任何新的可学习参数。

        mode:
            "first"       类得分 = 该类最早的首事件时刻（越小越好；并列/静默算错）
            "count"       类得分 = 该类发放次数之和（越大越好）
            "count_first" 先比发放次数之和，打平再比最早首事件
            "first_count" 先比最早首事件，打平再比发放次数之和
        """
        b = first_output.shape[0]
        fo = first_output.view(b, n_class, k_per_class)
        co = count_output.view(b, n_class, k_per_class)
        best_first = fo.min(dim=2).values                       # (B, n_class)
        sum_count = co.sum(dim=2)                               # (B, n_class)
        if mode == "first":
            pred = best_first.argmin(dim=1)
            decidable = (best_first.min(dim=1).values < n_steps) & \\
                        ((best_first == best_first.min(dim=1).values.unsqueeze(1)).sum(dim=1) == 1)
            return pred, decidable
        if mode == "count":
            return sum_count.argmax(dim=1), torch.ones(b, dtype=torch.bool, device=first_output.device)
        if mode == "count_first":
            key = sum_count.to(torch.int64) * (n_steps + 1) + (n_steps - best_first.clamp(max=n_steps))
        else:
            key = (n_steps - best_first.clamp(max=n_steps)).to(torch.int64) * 100000 + sum_count
        pred = key.argmax(dim=1)
        return pred, torch.ones(b, dtype=torch.bool, device=first_output.device)

    @staticmethod
    def lookahead_ttfs_predict(''',
    "py 聚合读出方法")

ast.parse(py)
PY.write_text(py, encoding="utf-8")
print("tccrp.py 已改（ast 语法检查通过）")
print("完成。k_per_class 默认 1，行为与之前完全一致。")
