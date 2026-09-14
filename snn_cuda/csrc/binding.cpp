// ============================================================================
// binding.cpp —— pybind11 绑定层（把 libtorch C++ 接口暴露给 Python）
// ----------------------------------------------------------------------------
// 这里只做“参数转发”，不含任何计算逻辑。所有计算都在 .cu 内核里完成，
// 因此 Python 侧不会出现逐时间步、逐样本的循环。
//
// 当前内核分工：
//   lif_fc.cu    —— 全连接 LIF 前向（事件驱动 CSR 版 + 稠密版）
//   lif_conv.cu  —— 卷积 LIF 前向（稠密磁带版）
//   tccrp.cu     —— TC-CRP 学习：投票聚合 + 守恒整数转移
//   conserved_readout.cu —— T7：整数得分/argmax（取代 float64 matmul）
//                            + k<=128 的守恒配对转移（语义 == Python topk_pairs）
//
// 新增内核时：
//   1) 在对应的 .cu 文件里写 host 包装函数（返回 torch::Tensor 或其数组）；
//   2) 在本文件顶部声明该函数；
//   3) 在 PYBIND11_MODULE 中注册，并写明每个参数的含义。
// ============================================================================

#include <torch/extension.h>
#include <vector>
#include <cstdint>

// ---------------------------------------------------------------------------
// 全连接 LIF 前向（事件驱动 CSR 输入）
//   返回 [tape, volt, first, count, eligibility]，其中最后一个在
//   want_eligibility=false 时是未初始化的空张量。
// ---------------------------------------------------------------------------
namespace snn {
std::vector<torch::Tensor> lif_fc_forward_csr(
    torch::Tensor offsets,
    torch::Tensor units,
    torch::Tensor weight_t,
    int64_t theta,
    int64_t leak_period,
    int64_t leak_mode,
    double beta,
    int64_t reset_mode,
    int64_t trace_leak_period,
    bool want_eligibility);

// 全连接 LIF 前向（稠密 (T,B,F) 磁带输入，隐藏层用）
std::vector<torch::Tensor> lif_fc_forward_dense(
    torch::Tensor x_tape,
    torch::Tensor weight_t,
    int64_t theta,
    int64_t leak_period,
    int64_t leak_mode,
    double beta,
    int64_t reset_mode,
    int64_t trace_leak_period,
    bool want_eligibility);

// 卷积 LIF 前向（(T,B,C,H,W) 磁带输入）
std::vector<torch::Tensor> lif_conv_forward_dense(
    torch::Tensor x_tape,
    torch::Tensor weight,
    int64_t theta,
    int64_t leak_period,
    int64_t leak_mode,
    double beta,
    int64_t reset_mode,
    int64_t stride,
    int64_t padding,
    bool want_tape,
    bool want_volt);

// ---------------------------------------------------------------------------
// TC-CRP 学习：投票聚合
//   把整个 batch 内所有样本、所有神经元的“预算该搬向哪条线”的意见，
//   累加成 (n_out, n_in) 的整数票数矩阵。只读权重，不修改任何东西。
// ---------------------------------------------------------------------------
std::vector<torch::Tensor> tccrp_votes(
    torch::Tensor in_first,
    torch::Tensor first,
    torch::Tensor labels,
    c10::optional<torch::Tensor> next_w,
    c10::optional<torch::Tensor> t_correct,
    c10::optional<torch::Tensor> first_wrong,
    c10::optional<torch::Tensor> hid_threshold,
    c10::optional<torch::Tensor> support,
    int64_t n_next,
    int64_t n_steps,
    int64_t gain_delta,
    int64_t gain_max,
    bool is_output,
    int64_t k_per_class);
// 返回 {vote, gain}：gain (N,) 是每个神经元在本 batch 内的最大分级转移量 k。

// TC-CRP 学习：守恒整数转移（原地修改 mu，返回统计量）
torch::Tensor tccrp_transfer(
    torch::Tensor vote,
    torch::Tensor mu,
    int64_t mu_max,
    int64_t max_pairs,
    c10::optional<torch::Tensor> gain);
// ---------------------------------------------------------------------------
// 生物物理 LIF 前向（参考 Shiu 等 2024 的三方程：膜电位朝 V_rest+g 衰减、
// 突触电导以 tau 指数衰减、发放时 g += w）。整数定点适配见 csrc/lif_bio.cu 顶部注释。
// ---------------------------------------------------------------------------
std::vector<torch::Tensor> lif_bio_forward_csr(
    torch::Tensor offsets,
    torch::Tensor units,
    torch::Tensor weight_t,
    c10::optional<torch::Tensor> theta,
    int64_t v_th,
    int64_t tau_ticks,
    int64_t tmbr_ticks,
    int64_t refract_ticks);

std::vector<torch::Tensor> lif_bio_forward_dense(
    torch::Tensor x_tape,
    torch::Tensor weight_t,
    c10::optional<torch::Tensor> theta,
    int64_t v_th,
    int64_t tau_ticks,
    int64_t tmbr_ticks,
    int64_t refract_ticks);

// ---------------------------------------------------------------------------
// T7：守恒整数读出的整数 CUDA 路径
// ---------------------------------------------------------------------------
std::vector<torch::Tensor> tccrp_score_argmax(torch::Tensor x, torch::Tensor w);
torch::Tensor tccrp_transfer_k(torch::Tensor order, torch::Tensor mu,
                               int64_t bound, int64_t k);
}  // namespace snn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "SNN CUDA 内核（LIF 前向 / TC-CRP 守恒时间竞争学习），libtorch C++ 前端";

    m.def("lif_fc_forward_csr", &snn::lif_fc_forward_csr,
          "全连接 LIF 层全时间步前向（CSR 事件驱动）",
          pybind11::arg("offsets"),            // (B, T+1) int32 事件起点
          pybind11::arg("units"),              // (B, S)   int32 事件线号
          pybind11::arg("weight_t"),           // (F, N)   int32/float32 转置权重
          pybind11::arg("theta"),              // 发放阈值
          pybind11::arg("leak_period"),        // 整数周期泄漏周期
          pybind11::arg("leak_mode"),          // 0=integer_periodic, 1=float_exp
          pybind11::arg("beta"),               // float_exp 泄漏系数
          pybind11::arg("reset_mode"),         // 0=hard, 1=subtract_theta
          pybind11::arg("trace_leak_period"),  // 资格迹泄漏周期
          pybind11::arg("want_eligibility"));  // 是否输出资格迹磁带

    m.def("lif_fc_forward_dense", &snn::lif_fc_forward_dense,
          "全连接 LIF 层全时间步前向（稠密磁带输入）",
          pybind11::arg("x_tape"),             // (T, B, F) int32
          pybind11::arg("weight_t"),           // (F, N)   int32/float32
          pybind11::arg("theta"),
          pybind11::arg("leak_period"),
          pybind11::arg("leak_mode"),
          pybind11::arg("beta"),
          pybind11::arg("reset_mode"),
          pybind11::arg("trace_leak_period"),
          pybind11::arg("want_eligibility"));

    m.def("lif_conv_forward_dense", &snn::lif_conv_forward_dense,
          "卷积 LIF 层全时间步前向（稠密 (T,B,C,H,W) 磁带输入）",
          pybind11::arg("x_tape"),             // (T, B, C, H, W) int32
          pybind11::arg("weight"),             // (K, C, KH, KW) int32/float32
          pybind11::arg("theta"),
          pybind11::arg("leak_period"),
          pybind11::arg("leak_mode"),
          pybind11::arg("beta"),
          pybind11::arg("reset_mode"),
          pybind11::arg("stride"),
          pybind11::arg("padding"),
          pybind11::arg("want_tape"),          // 是否输出脉冲磁带（体积大）
          pybind11::arg("want_volt"));         // 是否输出膜电位磁带

    m.def("tccrp_votes", &snn::tccrp_votes,
          "TC-CRP 投票聚合：返回 {vote (N,F) 整数票数, gain (N,) 本 batch 最大分级 k}（只读权重）",
          pybind11::arg("in_first"),           // (B, F) int32 输入线首脉冲时刻（无脉冲 = n_steps）
          pybind11::arg("first"),              // (B, N) int32 本层神经元首脉冲时刻（静默 = n_steps）
          pybind11::arg("labels"),             // (B,)   int32 标签
          pybind11::arg("next_w"),             // (N_next, N) int32 下一层权重；隐藏层必须给
          pybind11::arg("t_correct"),          // (B,) int32 正确类首脉冲；输出层必须给
          pybind11::arg("first_wrong"),        // (B,) int32 最早错误类首脉冲；输出层必须给
          pybind11::arg("hid_threshold"),      // (B,) int32 隐藏层立场中心化阈值；隐藏层必须给
          pybind11::arg("support"),            // (N,) int32 隐藏层每个神经元负责的类别；可选
          pybind11::arg("n_next"),             // 下一层神经元数
          pybind11::arg("n_steps"),            // 仿真时间步数
          pybind11::arg("gain_delta"),         // 分级转移的时间常数
          pybind11::arg("gain_max"),           // 分级上限
          pybind11::arg("is_output"),           // 是否输出层
          pybind11::arg("k_per_class") = 1);    // 输出层每类几个神经元（默认 1，向后兼容）

    m.def("lif_bio_forward_csr", &snn::lif_bio_forward_csr,
          "生物物理 LIF 前向（CSR 事件驱动）：膜电位朝 V_rest+g 衰减、突触电导以 tau 衰减",
          pybind11::arg("offsets"),
          pybind11::arg("units"),
          pybind11::arg("weight_t"),           // (F, N) int32/float32
          pybind11::arg("theta"),              // (N,) int32 逐神经元阈值，或 none
          pybind11::arg("v_th"),               // 阈值（1/16 mV 单位；论文 7 mV -> 112）
          pybind11::arg("tau_ticks"),          // 突触衰减时间常数（步；论文 5 ms -> 5）
          pybind11::arg("tmbr_ticks"),         // 膜时间常数（步；论文 T_mbr=20 ms -> 20）
          pybind11::arg("refract_ticks"));     // 不应期（步；论文 2.2 ms -> 2）

    m.def("lif_bio_forward_dense", &snn::lif_bio_forward_dense,
          "生物物理 LIF 前向（稠密磁带输入）",
          pybind11::arg("x_tape"),             // (T, B, F) int32
          pybind11::arg("weight_t"),           // (F, N)
          pybind11::arg("theta"),
          pybind11::arg("v_th"),
          pybind11::arg("tau_ticks"),
          pybind11::arg("tmbr_ticks"),
          pybind11::arg("refract_ticks"));

    m.def("tccrp_transfer", &snn::tccrp_transfer,
          "TC-CRP 守恒整数转移（原地修改 mu），返回统计量 [applied, blocked_max, blocked_min, no_signal]",
          pybind11::arg("vote"),               // (N, F) int32 票数（来自 tccrp_votes）
          pybind11::arg("mu"),                 // (N, F) int32 权重（原地、必须每行零和）
          pybind11::arg("mu_max"),             // 单突触权重绝对值上限
          pybind11::arg("max_pairs"),          // 每个神经元最多搬动多少对（上限）
          pybind11::arg("gain") = pybind11::none());  // (N,) 分级转移量；None 时退化为常量 max_pairs

    // ---- T7：守恒整数读出的整数 CUDA 路径 ----
    m.def("tccrp_score_argmax", &snn::tccrp_score_argmax,
          "整数得分累加 + argmax 判决（取代 float64 matmul），返回 [scores, pred, unique]",
          pybind11::arg("x"),                  // (N, d) int32 特征
          pybind11::arg("w"));                 // (n_out, d) int32 权重（每行零和）

    m.def("tccrp_transfer_k", &snn::tccrp_transfer_k,
          "守恒配对转移，k <= 128（语义与 Python topk_pairs 逐位一致），返回 [applied, blocked, rows_with_pairs]",
          pybind11::arg("order"),               // (n_out, d) int32 降序稳定名次
          pybind11::arg("mu"),                  // (n_out, d) int32 权重（原地修改）
          pybind11::arg("bound"),               // 单突触权重绝对值上限
          pybind11::arg("k"));                  // 本次每行最多搬动多少对（1..128）
}
