// ============================================================================
// lif_bio.cu —— 生物物理 LIF 前向内核（参考 Shiu 等 2024 的果蝇全脑模型）
// ----------------------------------------------------------------------------
// 参考模型（Shiu, Nern, et al., "A Drosophila computational brain model reveals
// sensorimotor processing", 2024）用的是带 α-synapse 动力学的 LIF，三方程：
//
//     T_mbr · dV_i/dt = -( V_i - (V_resting + g_i) )        // 膜电位朝 V_rest+g 衰减
//     tau   · dg_i/dt = -g_i                                // 突触电导指数衰减
//     发放时： g_i <- g_i + w_{j,i},  w_{j,i} = W_syn · connectivity · (±1)
//
// 参数（论文 Methods 原值）：
//     V_resting = V_reset = -52 mV, V_threshold = -45 mV      -> 阈值差 7 mV
//     R_mbr = 10 KOhm·cm^2, C_mbr = 2 uF/cm^2  -> T_mbr = R·C = 20 ms
//     tau = 5 ms（突触衰减）, T_refractory = 2.2 ms, T_dly = 1.8 ms
//     W_syn = 0.275 mV（唯一自由参数：单个突触对下游膜电位的影响）
//
// 为什么我们要换成这套动力学
// ----------------------------------------------------------------------------
// 此前的"整数周期泄漏"版本里，泄漏是每 leak_period 步硬减 1，而权重可以取到
// mu_max=8，于是**单条输入线一步就能把膜电位推到阈值**：隐藏层永远在最早的几条线
// 到达时就发放，首脉冲时刻与输入模式几乎无关（实测首脉冲全部挤在 t≈54，极差极小），
// 输出层因此只收到"同一次爆发"，判决退化成大面积并列。
// 论文这套参数组合（阈值差 7 mV、单突触仅 0.275 mV、突触还要按 tau=5 ms 指数衰减）
// 天然要求**几十个突触事件在时间上累积**才可能触发，时间结构于是自然出现。
//
// 整数适配（保持我们"整数状态机"的性质）
// ----------------------------------------------------------------------------
// 1) 定点：1 个时间步 = 1 ms（论文仿真 1000 ms，我们用 T=1024 步，几乎一一对应），
//    电位以 V_resting 为 0 基准、以 1/16 mV 为 1 个单位（定点 Q4）：
//        V_th' = (V_threshold - V_resting) · 16 = 7 · 16 = 112
//        V_reset' = 0,  单个突触的贡献 = mu_ij（例如 W_syn ≈ 0.275 mV ≈ 4 个单位）
// 2) 衰减用"四舍五入整除"而不是截断整除，否则 |g| < tau 时会残留不衰减：
//        g -= round_div(g, tau_ticks)      (tau_ticks = tau / dt = 5)
//        V += round_div(g - V, tmbr_ticks) (tmbr_ticks = T_mbr / dt = 20)
// 3) 不应期：发放后 refract_ticks 步内不再判定阈值（论文 2.2 ms ≈ 2 步）。
// 4) T_dly（1.8 ms）在本实现里折算进突触衰减常数，不单独建模；这一点在文档里写明。
//
// 与 TC-CRP 的关系
// ----------------------------------------------------------------------------
// 这个内核只替换**前向**的神经元动力学；权重仍然是带符号整数、每行零和，学习仍然
// 只做守恒的成对单位转移（csrc/tccrp.cu）。内核额外支持**逐神经元阈值**（th 数组），
// 因为我们此前发现"所有神经元阈值相同"会让它们在同一时刻一起达标，判决退化成并列。
// ============================================================================

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "snn_common.cuh"

namespace snn {
// 每个 block 暂存“当前时间桶事件线号”的共享内存槽位数（与 lif_fc.cu 的取值一致）。
constexpr int kUnitBufferBio = 256;

// 四舍五入的整除（对负数也对称）：用于把"指数衰减"离散成整数运算。
__device__ __forceinline__ int32_t round_div(int32_t num, int32_t den) {
    if (den <= 0) return num;
    const int32_t half = den >> 1;
    return (num >= 0) ? ((num + half) / den) : -(((-num) + half) / den);
}

// ---------------------------------------------------------------------------
// 生物物理 LIF 的公共推进逻辑（设备端）
//   v            : [in,out] 膜电位（以 V_resting 为 0 基准，1/16 mV 为单位）
//   g            : [in,out] 突触电导（同单位）
//   refract      : [in,out] 剩余不应期步数
//   injected     : 本步注入的电导增量（Σ_j mu_ij · x_j(t)）
//   返回是否发放
// ---------------------------------------------------------------------------
__device__ __forceinline__ int32_t bio_neuron_step(
    int32_t& v,
    int32_t& g,
    int32_t& refract,
    const int32_t injected,
    const int32_t v_th,
    const int32_t tau_ticks,
    const int32_t tmbr_ticks,
    const int32_t refract_ticks)
{
    // 1) 突触注入 + 指数衰减（先注入后衰减，等价于论文里"发放时 g += w"后立刻开始衰减）
    g += injected;
    g -= round_div(g, tau_ticks);

    // 2) 不应期内膜电位保持不动（论文：refractory 期间不能变化、不能发放）
    if (refract > 0) {
        refract -= 1;
        return 0;
    }

    // 3) 膜电位朝 g 衰减（g 就是"它现在要衰减到的目标电位"）
    //    整数修正：round_div(g - v, tmbr) 在 |g - v| < tmbr/2 时返回 0，于是目标 g 离当前 v 不到
    //    半个时间常数时，膜电位就彻底停住（整数死区）。若某神经元的 g 稳态只有 5～7 而阈值是 8，
    //    它会被永久困在阈值下方，整段窗口一声不吭——逐样本追踪里能看到一批静默神经元的 g 峰值
    //    恰好卡在 7.0。这里补一个 ±1 的最小步长：|g - v| >= tmbr/2 时保持原样（低通斜率不变），
    //    只在死区内强行挪一格，使电位总能逼近 g。
    const int32_t dv = round_div(g - v, tmbr_ticks);
#if SNN_BIO_DEADZONE_FIX
    // 修复版（SNN_DEADZONE_FIX=1）：死区内强行挪一格，让电位总能逼近 g。
    v += (dv != 0) ? dv : ((g > v) ? 1 : ((g < v) ? -1 : 0));
#else
    // 原实现（SNN_DEADZONE_FIX=0，默认）：dv = 0 时膜电位停住，保留整数死区。
    v += dv;
#endif

    // 4) 阈值与重置
    if (v >= v_th) {
        v = 0;                       // V_reset = V_resting（基准 0）
        g = 0;                       // 论文：发放后 g 重新从 0 开始
        refract = refract_ticks;
        return 1;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// 事件驱动 CSR 版：一个 block 处理一个样本，线程映射到输出神经元
//   offsets/units : CSR 事件表（同 lif_fc.cu 的语义）
//   w_tp          : (F, N) 转置权重（int32，可正可负）
//   th            : (N,) 逐神经元阈值；为 nullptr 时全部用 v_th
// ---------------------------------------------------------------------------
template <typename w_t>
__global__ void __launch_bounds__(1024)
lif_bio_forward_csr_kernel(
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ units,
    const w_t* __restrict__ w_tp,
    const int32_t* __restrict__ th,
    int32_t* __restrict__ tape,
    int32_t* __restrict__ volt,
    int32_t* __restrict__ first,
    int32_t* __restrict__ spike_count,
    const int n_steps,
    const int batch,
    const int n_in,
    const int n_out,
    const int s_max,
    const int v_th,
    const int tau_ticks,
    const int tmbr_ticks,
    const int refract_ticks)
{
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;

    extern __shared__ int32_t smem[];
    int32_t* smem_units = smem;                 // 当前批次的事件线号缓冲

    const int o = tid;
    const bool active = (o < n_out);
    const int32_t my_th = (th != nullptr && active) ? th[o] : v_th;

    int32_t v = 0;                              // 膜电位（基准 0 = V_resting）
    int32_t g = 0;                              // 突触电导
    int32_t refract = 0;
    int32_t first_t = n_steps;
    int32_t cnt = 0;

    const int32_t* off = offsets + (size_t)b * (n_steps + 1);
    const int32_t* un = units + (size_t)b * s_max;

    for (int t = 0; t < n_steps; ++t) {
        const int start = off[t];
        const int k_events = off[t + 1] - start;

        // ---- 本步注入：把该时间桶内所有事件累加到突触电导 ----
        // 所有线程都参与事件缓冲的载入（不能只在 active 分支里做，否则 __syncthreads 会错配）。
        int32_t injected = 0;
        for (int base = 0; base < k_events; base += kUnitBufferBio) {
            const int chunk = min(kUnitBufferBio, k_events - base);
            for (int j = tid; j < chunk; j += nt) smem_units[j] = un[start + base + j];
            __syncthreads();
            if (active) {
                const w_t* row = w_tp + o;
                for (int j = 0; j < chunk; ++j) {
                    injected += (int32_t)row[(size_t)smem_units[j] * n_out];
                }
            }
            __syncthreads();
        }

        int32_t volt_now = v;
        int32_t fire = 0;
        if (active) {
            fire = bio_neuron_step(v, g, refract, injected, my_th, tau_ticks, tmbr_ticks,
                                   refract_ticks);
            volt_now = v;
            const size_t idx = ((size_t)t * batch + b) * n_out + o;
            tape[idx] = fire;
            volt[idx] = volt_now;
            if (fire) {
                cnt += 1;
                if (first_t == n_steps) first_t = t;
            }
        }
    }

    if (active) {
        const size_t idx = (size_t)b * n_out + o;
        first[idx] = first_t;
        spike_count[idx] = cnt;
    }
}

// ---------------------------------------------------------------------------
// 稠密版：输入是上一层已经物化的 (T, B, F) 脉冲磁带（隐藏层与前向对照用）
// ---------------------------------------------------------------------------
template <typename w_t>
__global__ void __launch_bounds__(1024)
lif_bio_forward_dense_kernel(
    const int32_t* __restrict__ x_tape,        // (T, B, F) 0/1 或计数
    const w_t* __restrict__ w_tp,              // (F, N)
    const int32_t* __restrict__ th,            // (N,) 或 nullptr
    int32_t* __restrict__ tape,
    int32_t* __restrict__ volt,
    int32_t* __restrict__ first,
    int32_t* __restrict__ spike_count,
    const int n_steps,
    const int batch,
    const int n_in,
    const int n_out,
    const int v_th,
    const int tau_ticks,
    const int tmbr_ticks,
    const int refract_ticks)
{
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;

    const int o = tid;
    const bool active = (o < n_out);
    const int32_t my_th = (th != nullptr && active) ? th[o] : v_th;

    int32_t v = 0;
    int32_t g = 0;
    int32_t refract = 0;
    int32_t first_t = n_steps;
    int32_t cnt = 0;

    for (int t = 0; t < n_steps; ++t) {
        int32_t injected = 0;
        if (active) {
            const int32_t* x_row = x_tape + ((size_t)t * batch + b) * n_in;
            const w_t* row = w_tp + o;
            for (int i = 0; i < n_in; ++i) {
                const int32_t xi = x_row[i];
                if (xi) injected += xi * (int32_t)row[(size_t)i * n_out];
            }
        }

        if (active) {
            const int32_t fire = bio_neuron_step(v, g, refract, injected, my_th, tau_ticks,
                                                 tmbr_ticks, refract_ticks);
            const size_t idx = ((size_t)t * batch + b) * n_out + o;
            tape[idx] = fire;
            volt[idx] = v;
            if (fire) {
                cnt += 1;
                if (first_t == n_steps) first_t = t;
            }
        }
    }

    if (active) {
        const size_t idx = (size_t)b * n_out + o;
        first[idx] = first_t;
        spike_count[idx] = cnt;
    }
}

// ---------------------------------------------------------------------------
// Host 包装
// ---------------------------------------------------------------------------
static std::vector<torch::Tensor> bio_outputs(int n_steps, int batch, int n_out,
                                              const torch::TensorOptions& opts_i) {
    return {torch::empty({n_steps, batch, n_out}, opts_i),
            torch::empty({n_steps, batch, n_out}, opts_i),
            torch::empty({batch, n_out}, opts_i),
            torch::empty({batch, n_out}, opts_i)};
}

std::vector<torch::Tensor> lif_bio_forward_csr(
    torch::Tensor offsets,
    torch::Tensor units,
    torch::Tensor weight_t,
    c10::optional<torch::Tensor> theta,
    int64_t v_th,
    int64_t tau_ticks,
    int64_t tmbr_ticks,
    int64_t refract_ticks)
{
    TORCH_CHECK(offsets.is_cuda() && units.is_cuda() && weight_t.is_cuda(),
                "lif_bio_forward_csr 需要 CUDA 张量");
    auto off = offsets.contiguous().to(torch::kInt32);
    auto unt = units.contiguous().to(torch::kInt32);
    auto w = weight_t.contiguous();
    TORCH_CHECK(w.scalar_type() == at::kInt || w.scalar_type() == at::kFloat,
                "权重必须是 int32 或 float32");

    const int batch = (int)off.size(0);
    const int n_steps = (int)off.size(1) - 1;
    const int n_in = (int)w.size(0);
    const int n_out = (int)w.size(1);
    const int s_max = (int)unt.size(1);
    TORCH_CHECK(n_out > 0 && n_out <= 1024, "每层输出神经元数需不超过 1024");

    torch::Tensor th_contig;
    const int32_t* th_ptr = nullptr;
    if (theta.has_value()) {
        th_contig = theta->contiguous().to(torch::kInt32);
        TORCH_CHECK((int)th_contig.numel() == n_out, "theta 必须正好有 n_out 个元素");
        th_ptr = th_contig.data_ptr<int32_t>();
    }

    auto opts_i = torch::TensorOptions().dtype(torch::kInt32).device(w.device());
    auto outs = bio_outputs(n_steps, batch, n_out, opts_i);
    auto tape = outs[0], volt = outs[1], first = outs[2], count = outs[3];

    int threads = 256;
    while (threads < n_out) threads += 32;
    if (threads > 1024) threads = 1024;
    const size_t smem_bytes = (size_t)kUnitBufferBio * sizeof(int32_t);
    auto stream = at::cuda::getCurrentCUDAStream();

    if (w.scalar_type() == at::kInt) {
        lif_bio_forward_csr_kernel<int32_t><<<batch, threads, smem_bytes, stream>>>(
            off.data_ptr<int32_t>(), unt.data_ptr<int32_t>(), w.data_ptr<int32_t>(), th_ptr,
            tape.data_ptr<int32_t>(), volt.data_ptr<int32_t>(), first.data_ptr<int32_t>(),
            count.data_ptr<int32_t>(),
            n_steps, batch, n_in, n_out, s_max,
            (int)v_th, (int)tau_ticks, (int)tmbr_ticks, (int)refract_ticks);
    } else {
        lif_bio_forward_csr_kernel<float><<<batch, threads, smem_bytes, stream>>>(
            off.data_ptr<int32_t>(), unt.data_ptr<int32_t>(), w.data_ptr<float>(), th_ptr,
            tape.data_ptr<int32_t>(), volt.data_ptr<int32_t>(), first.data_ptr<int32_t>(),
            count.data_ptr<int32_t>(),
            n_steps, batch, n_in, n_out, s_max,
            (int)v_th, (int)tau_ticks, (int)tmbr_ticks, (int)refract_ticks);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {tape, volt, first, count};
}

std::vector<torch::Tensor> lif_bio_forward_dense(
    torch::Tensor x_tape,
    torch::Tensor weight_t,
    c10::optional<torch::Tensor> theta,
    int64_t v_th,
    int64_t tau_ticks,
    int64_t tmbr_ticks,
    int64_t refract_ticks)
{
    TORCH_CHECK(x_tape.is_cuda() && weight_t.is_cuda(), "lif_bio_forward_dense 需要 CUDA 张量");
    auto x = x_tape.contiguous().to(torch::kInt32);
    auto w = weight_t.contiguous();

    const int n_steps = (int)x.size(0);
    const int batch = (int)x.size(1);
    const int n_in = (int)x.size(2);
    const int n_out = (int)w.size(1);
    TORCH_CHECK((int)w.size(0) == n_in, "权重输入宽度与磁带不一致");
    TORCH_CHECK(n_out > 0 && n_out <= 1024, "每层输出神经元数需不超过 1024");

    torch::Tensor th_contig;
    const int32_t* th_ptr = nullptr;
    if (theta.has_value()) {
        th_contig = theta->contiguous().to(torch::kInt32);
        TORCH_CHECK((int)th_contig.numel() == n_out, "theta 必须正好有 n_out 个元素");
        th_ptr = th_contig.data_ptr<int32_t>();
    }

    auto opts_i = torch::TensorOptions().dtype(torch::kInt32).device(w.device());
    auto outs = bio_outputs(n_steps, batch, n_out, opts_i);
    auto tape = outs[0], volt = outs[1], first = outs[2], count = outs[3];

    int threads = 256;
    while (threads < n_out) threads += 32;
    if (threads > 1024) threads = 1024;
    auto stream = at::cuda::getCurrentCUDAStream();

    if (w.scalar_type() == at::kInt) {
        lif_bio_forward_dense_kernel<int32_t><<<batch, threads, 0, stream>>>(
            x.data_ptr<int32_t>(), w.data_ptr<int32_t>(), th_ptr,
            tape.data_ptr<int32_t>(), volt.data_ptr<int32_t>(), first.data_ptr<int32_t>(),
            count.data_ptr<int32_t>(),
            n_steps, batch, n_in, n_out,
            (int)v_th, (int)tau_ticks, (int)tmbr_ticks, (int)refract_ticks);
    } else {
        lif_bio_forward_dense_kernel<float><<<batch, threads, 0, stream>>>(
            x.data_ptr<int32_t>(), w.data_ptr<float>(), th_ptr,
            tape.data_ptr<int32_t>(), volt.data_ptr<int32_t>(), first.data_ptr<int32_t>(),
            count.data_ptr<int32_t>(),
            n_steps, batch, n_in, n_out,
            (int)v_th, (int)tau_ticks, (int)tmbr_ticks, (int)refract_ticks);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {tape, volt, first, count};
}

}  // namespace snn
