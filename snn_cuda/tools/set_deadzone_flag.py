"""把 lif_bio.cu 里的「死区修复」改成编译期开关，并把开关接到 ext.py 的 CUDA 编译参数上。

背景（这是本轮最重要的发现）：任务给出的基线 0.6265 复现不出来，全量 60000 × 40 只有 0.5443。
把历史结果逐条翻出来对比后定位到根因——两者配置完全相同（mu_max=4、theta_spread=4、40 轮），
差别只在**代码版本**：`full_v16_h8_e40` 跑在「原实现」内核上（隐藏层静默 0.475 → 0.6265），
而当前内核带着 §6.19.2 的「死区修复」（隐藏层静默 0.309 → 0.5443）。
那一节自己就记录了这个副作用：8192 档从 0.5731 掉到 0.5441。也就是说**当前代码库的基线被一个
已知有害的实现改动压低了 0.08**，而任务的目标是从 0.6265 出发。

本脚本做成开关而不是直接删掉修复代码，理由是两个版本都还有复现价值：
    SNN_DEADZONE_FIX=0（默认）原实现，膜电位在整数死区内停住 —— 0.6265 基线
    SNN_DEADZONE_FIX=1        死区内至少挪一格 —— 6.19.2 的修复版
切换会改变 CUDA 编译参数，torch 的 JIT 会因此自动重新编译一次（约 1–3 分钟）。
"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CU = ROOT / "csrc" / "lif_bio.cu"
EXT = ROOT / "snn_cuda" / "ext.py"

# ---- 1) lif_bio.cu：把修复行包进条件编译 ----
cu = CU.read_text(encoding="utf-8")
OLD = """    const int32_t dv = round_div(g - v, tmbr_ticks);
    v += (dv != 0) ? dv : ((g > v) ? 1 : ((g < v) ? -1 : 0));
"""
NEW = """    const int32_t dv = round_div(g - v, tmbr_ticks);
#if SNN_BIO_DEADZONE_FIX
    // 修复版（SNN_DEADZONE_FIX=1）：死区内强行挪一格，让电位总能逼近 g。
    v += (dv != 0) ? dv : ((g > v) ? 1 : ((g < v) ? -1 : 0));
#else
    // 原实现（SNN_DEADZONE_FIX=0，默认）：dv = 0 时膜电位停住，保留整数死区。
    v += dv;
#endif
"""
if "SNN_BIO_DEADZONE_FIX" in cu:
    print("lif_bio.cu 已经是开关版本，跳过。")
else:
    assert cu.count(OLD) == 1, f"lif_bio.cu 锚点出现 {cu.count(OLD)} 次，期望 1 次"
    cu = cu.replace(OLD, NEW)
    CU.write_text(cu, encoding="utf-8")
    print("已把 lif_bio.cu 的死区修复改成条件编译。")

# ---- 2) ext.py：按环境变量把开关传进 nvcc ----
ext = EXT.read_text(encoding="utf-8")
OLD_EXT = """        extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr"],
"""
NEW_EXT = """        extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr", _deadzone_flag()],
"""
OLD_LOAD = """    _CACHED = load(
"""
NEW_LOAD = '''    _CACHED = load(
'''
if "_deadzone_flag()" in ext:
    print("ext.py 已经接上开关，跳过。")
else:
    assert ext.count(OLD_EXT) == 1, f"ext.py 锚点（extra_cuda_cflags）出现 {ext.count(OLD_EXT)} 次"
    assert ext.count(OLD_LOAD) == 1, f"ext.py 锚点（load 调用）出现 {ext.count(OLD_LOAD)} 次"
    helper = '''

def _deadzone_flag() -> str:
    """整数死区修复的编译期开关（见 csrc/lif_bio.cu 的 bio_neuron_step）。

    ``SNN_DEADZONE_FIX=1`` 打开修复（死区内至少挪一格，6.19.2 的版本）；
    默认关闭，即原实现——膜电位在整数死区内停住，这才是全量 0.6265 基线所用的内核。
    切换会改变 nvcc 参数，torch 的 JIT 因此会重新编译一次。
    """
    return "-DSNN_BIO_DEADZONE_FIX=" + ("1" if os.environ.get("SNN_DEADZONE_FIX") == "1" else "0")


'''
    marker = "def build(verbose: bool = True, force: bool = False):"
    assert ext.count(marker) == 1, "找不到 build 函数"
    ext = ext.replace(marker, helper.lstrip("\n") + marker)
    ext = ext.replace(OLD_EXT, NEW_EXT)
    ast.parse(ext)
    EXT.write_text(ext, encoding="utf-8")
    print("已把开关接进 ext.py 的 CUDA 编译参数。")

print("完成。默认 SNN_DEADZONE_FIX=0（原实现），需要修复版时设 SNN_DEADZONE_FIX=1。")
