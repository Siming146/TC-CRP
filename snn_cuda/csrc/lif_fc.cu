// ============================================================================
// lif_fc.cu —— 全连接 LIF 层的前向 CUDA 内核（事件驱动 / 全时间步）
// ----------------------------------------------------------------------------
// 设计要点
// ----------------------------------------------------------------------------
//  1) 时间维不可并行：膜电位递推 V_t = f(V_{t-1}) 是串行依赖。因此把“批次样本”
//     放到 grid 维、“输出神经元”放到 block 维，每个线程负责一个神经元的整条 T 步
//     轨迹。这样 Python 侧那条 T 步循环被完全消掉，且在 GPU 上只发一次 kernel。
//
//  2) 输入以 CSR（压缩稀疏行）事件表给出：
//         offsets : (B, T+1) 第 b 个样本每个时间桶的“事件起点”
//         units   : (B, S)   事件对应的输入线号
//     同一时间桶允许多个事件（含同一线号重复），与 spike_rt 的 CSR 语义一致。
//     稠密 (T,B,F) 输入在 Python 侧转成 CSR 后进入同一内核，语义完全一致。
//
//  3) 权重按“转置”布局存放：w_tp[i * n_out + o]。这样同一 warp 内相邻线程（相邻 o）
//     读取的是连续地址，全局访存被合并（coalesced）。
//
//  4) 事件驱动：每步只遍历该步真实发生的事件（K_t 条），而不是全部 n_in 条线。
//     频率编码下 K_t ~ n_in * 平均亮度，MNIST 上约 n_in 的 3%，因此比稠密 GEMM 快。
//
//  5) 资格迹 E（三因子学习的第一个因子）与时间步同序，故一并在此内核算出，
//     避免第二次遍历时间轴：
//         E_t = max(E_{t-1} - 1, 0)  若 (t+1) % trace_leak_period == 0
//         E_t = E_t + x_t
//     E 只与输入（b, i）有关，与输出神经元无关，因此由整块线程协作维护一份
//     共享内存副本。
// ============================================================================

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

#include "snn_common.cuh"

namespace snn {

// 每个 block 用于暂存“当前时间桶事件线号”的共享内存槽位数。
// 若某一步的事件数超过它，内核会自动分批（见下面的 chunk 循环），因此只是一个
// 性能参数，不影响正确性。
constexpr int kUnitBuffer = 256;

// ---------------------------------------------------------------------------
// 前向内核：一个 block 处理一个样本，线程映射到输出神经元。
//   offsets        (B, T+1) int32   事件起点（CSR）
//   units          (B, S)   int32   事件线号（CSR）
//   w_tp           (F, N)   int32/float  转置权重（i * n_out + o）
//   tape           (T, B, N) int32  脉冲磁带
//   volt           (T, B, N) int32  膜电位磁带（泄漏后、阈值前）
//   first          (B, N)   int32   首脉冲时刻（未发放记 n_steps）
//   spike_count    (B, N)   int32   窗口内脉冲总数
//   eligibility    (T, B, F) int32  资格迹磁带（可为 nullptr，即不计算）
// ---------------------------------------------------------------------------
template <typename w_t>
__global__ void __launch_bounds__(1024)
lif_fc_forward_csr_kernel(
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ units,
    const w_t* __restrict__ w_tp,
    int32_t* __restrict__ tape,
    int32_t* __restrict__ volt,
    int32_t* __restrict__ first,
    int32_t* __restrict__ spike_count,
    int32_t* __restrict__ eligibility,
    const int n_steps,
    const int batch,
    const int n_in,
    const int n_out,
    const int s_max,
    const int theta,
    const int leak_period,
    const int leak_mode,
    const float beta,
    const int reset_mode,
    const int trace_leak_period)
{
    const int b = blockIdx.x;                       // 本 block 负责的样本
    const int tid = threadIdx.x;
    const int nt = blockDim.x;

    // 动态共享内存布局： [0, kUnitBuffer) 事件线号缓冲 | [kUnitBuffer, +n_in) 资格迹
    extern __shared__ int32_t smem[];
    int32_t* smem_units = smem;
    int32_t* smem_e = smem + kUnitBuffer;

    const bool want_e = (eligibility != nullptr);

    // 该线程负责的输出神经元（n_out <= blockDim.x 时每个线程恰好一个）
    const int o = tid;
    const bool neuron_active = (o < n_out);

    int32_t v = 0;                                   // 膜电位
    int32_t first_t = n_steps;                       // 首脉冲时刻（n_steps = 从未发放）
    int32_t cnt = 0;                                 // 脉冲计数

    // ---- 资格迹初始化（整块协作，因为 E 是 per-input 的）----
    if (want_e) {
        for (int i = tid; i < n_in; i += nt) smem_e[i] = 0;
    }
    __syncthreads();

    const int32_t* off = offsets + (size_t)b * (n_steps + 1);
    const int32_t* un = units + (size_t)b * s_max;

    for (int t = 0; t < n_steps; ++t) {
        const int start = off[t];
        const int k_events = off[t + 1] - start;     // 本时间桶的事件数

        // ---- 资格迹先泄漏后累积（与 hts.learning.eligibility_counter 同序）----
        if (want_e) {
            if ((t + 1) % trace_leak_period == 0) {
                for (int i = tid; i < n_in; i += nt) {
                    const int32_t e = smem_e[i];
                    smem_e[i] = e > 1 ? e - 1 : 0;   // max(E-1, 0)
                }
            }
            __syncthreads();                         // 泄漏写完后才能被累加读
        }

        // ---- 输入电流累积：按 kUnitBuffer 分批，支持任意大的事件数 ----
        int32_t acc = 0;
        for (int base = 0; base < k_events; base += kUnitBuffer) {
            const int chunk = min(kUnitBuffer, k_events - base);
            for (int j = tid; j < chunk; j += nt) {
                smem_units[j] = un[start + base + j];
            }
            __syncthreads();

            if (neuron_active) {
                const w_t* row = w_tp + o;           // 列主序访问，warp 内连续
                int32_t local = 0;
                for (int j = 0; j < chunk; ++j) {
                    local += (int32_t)row[(size_t)smem_units[j] * n_out];
                }
                acc += local;
            }
            // 资格迹累加事件（同一线号在同一时间桶重复时需累加多次）
            if (want_e) {
                for (int j = tid; j < chunk; j += nt) {
                    atomicAdd(&smem_e[smem_units[j]], 1);
                }
            }
            __syncthreads();                         // 缓冲即将被下一批覆盖
        }

        // ---- 神经元演化：累积 -> 泄漏 -> 阈值 -> 重置 ----
        if (neuron_active) {
            v += acc;
            int32_t volt_now = 0;
            const int32_t fire = neuron_step(v, volt_now, t, theta, leak_period,
                                             leak_mode, beta, reset_mode);
            const size_t idx = ((size_t)t * batch + b) * n_out + o;
            volt[idx] = volt_now;
            tape[idx] = fire;
            if (fire) {
                cnt += 1;
                if (first_t == n_steps) first_t = t;  // 只记第一次
            }
        }

        // ---- 资格迹写回磁带（必须在事件累加之后）----
        if (want_e) {
            __syncthreads();
            for (int i = tid; i < n_in; i += nt) {
                eligibility[(((size_t)t * batch + b) * n_in) + i] = smem_e[i];
            }
        }
    }

    if (neuron_active) {
        const size_t idx = (size_t)b * n_out + o;
        first[idx] = first_t;
        spike_count[idx] = cnt;
    }
}

// ---------------------------------------------------------------------------
// 前向内核（稠密输入版）：输入是上一层已经物化的 (T, B, F) 计数型脉冲磁带。
// 隐藏层宽度通常不大（数十到数百），此时稠密扫描比 CSR 更划算：省掉把磁带转成
// CSR 的排序开销，且输入整行可缓存在共享内存里被整块线程复用。
// ---------------------------------------------------------------------------
template <typename w_t>
__global__ void __launch_bounds__(1024)
lif_fc_forward_dense_kernel(
    const int32_t* __restrict__ x_tape,   // (T, B, F) int32 计数型输入
    const w_t* __restrict__ w_tp,         // (F, N) 转置权重
    int32_t* __restrict__ tape,
    int32_t* __restrict__ volt,
    int32_t* __restrict__ first,
    int32_t* __restrict__ spike_count,
    int32_t* __restrict__ eligibility,    // (T, B, F) 可为 nullptr
    const int n_steps,
    const int batch,
    const int n_in,
    const int n_out,
    const int theta,
    const int leak_period,
    const int leak_mode,
    const float beta,
    const int reset_mode,
    const int trace_leak_period)
{
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;

    extern __shared__ int32_t smem[];
    int32_t* smem_x = smem;                 // 当前时间步的输入行
    int32_t* smem_e = smem + n_in;          // 资格迹
    const bool want_e = (eligibility != nullptr);

    const int o = tid;
    const bool neuron_active = (o < n_out);

    int32_t v = 0, first_t = n_steps, cnt = 0;
    if (want_e) {
        for (int i = tid; i < n_in; i += nt) smem_e[i] = 0;
    }
    __syncthreads();

    for (int t = 0; t < n_steps; ++t) {
        // 协作载入本步输入行到共享内存（被整块线程复用，减少全局访存）
        const int32_t* x_row = x_tape + ((size_t)t * batch + b) * n_in;
        for (int i = tid; i < n_in; i += nt) smem_x[i] = x_row[i];
        __syncthreads();

        // 资格迹泄漏（先泄漏后累加）
        if (want_e && (t + 1) % trace_leak_period == 0) {
            for (int i = tid; i < n_in; i += nt) {
                const int32_t e = smem_e[i];
                smem_e[i] = e > 1 ? e - 1 : 0;
            }
        }

        // 电流累积：每个线程负责一个输出神经元，内层扫描整条输入行
        int32_t acc = 0;
        if (neuron_active) {
            const w_t* row = w_tp + o;
            for (int i = 0; i < n_in; ++i) {
                const int32_t xi = smem_x[i];
                if (xi) acc += xi * (int32_t)row[(size_t)i * n_out];
            }
        }

        // 资格迹累加本步输入
        if (want_e) {
            for (int i = tid; i < n_in; i += nt) smem_e[i] += smem_x[i];
        }

        // 神经元演化
        if (neuron_active) {
            v += acc;
            int32_t volt_now = 0;
            const int32_t fire = neuron_step(v, volt_now, t, theta, leak_period,
                                             leak_mode, beta, reset_mode);
            const size_t idx = ((size_t)t * batch + b) * n_out + o;
            volt[idx] = volt_now;
            tape[idx] = fire;
            if (fire) {
                cnt += 1;
                if (first_t == n_steps) first_t = t;
            }
        }

        if (want_e) {
            __syncthreads();
            for (int i = tid; i < n_in; i += nt) {
                eligibility[(((size_t)t * batch + b) * n_in) + i] = smem_e[i];
            }
        }
    }

    if (neuron_active) {
        const size_t idx = (size_t)b * n_out + o;
        first[idx] = first_t;
        spike_count[idx] = cnt;
    }
}

// ---------------------------------------------------------------------------
// Host 包装（稠密输入版）
// ---------------------------------------------------------------------------
std::vector<torch::Tensor> lif_fc_forward_dense(
    torch::Tensor x_tape,           // (T, B, F) int32
    torch::Tensor weight_t,         // (F, N)   int32/float32
    int64_t theta,
    int64_t leak_period,
    int64_t leak_mode,
    double beta,
    int64_t reset_mode,
    int64_t trace_leak_period,
    bool want_eligibility)
{
    TORCH_CHECK(x_tape.is_cuda() && weight_t.is_cuda(), "lif_fc_forward_dense 需要 CUDA 张量");
    TORCH_CHECK(x_tape.dim() == 3, "x_tape 必须是 (T, B, F)");
    auto x = x_tape.contiguous().to(torch::kInt32);
    auto w = weight_t.contiguous();

    const int n_steps = (int)x.size(0);
    const int batch = (int)x.size(1);
    const int n_in = (int)x.size(2);
    const int n_out = (int)w.size(1);
    TORCH_CHECK((int)w.size(0) == n_in, "权重输入宽度与磁带不一致");
    TORCH_CHECK(n_out > 0 && n_out <= 1024, "每层输出神经元数需不超过 1024");

    auto opts_i = torch::TensorOptions().dtype(torch::kInt32).device(w.device());
    auto tape = torch::empty({n_steps, batch, n_out}, opts_i);
    auto volt = torch::empty({n_steps, batch, n_out}, opts_i);
    auto first = torch::empty({batch, n_out}, opts_i);
    auto count = torch::empty({batch, n_out}, opts_i);
    torch::Tensor elig;
    if (want_eligibility) elig = torch::empty({n_steps, batch, n_in}, opts_i);

    int threads = 256;
    while (threads < n_out) threads += 32;
    if (threads > 1024) threads = 1024;
    const size_t smem_bytes = (size_t)(2 * n_in) * sizeof(int32_t);
    TORCH_CHECK(smem_bytes <= 48 * 1024, "共享内存需求超过 48KB");

    auto stream = at::cuda::getCurrentCUDAStream();
    int32_t* elig_ptr = want_eligibility ? elig.data_ptr<int32_t>() : nullptr;
    if (w.scalar_type() == at::kInt) {
        lif_fc_forward_dense_kernel<int32_t><<<batch, threads, smem_bytes, stream>>>(
            x.data_ptr<int32_t>(), w.data_ptr<int32_t>(),
            tape.data_ptr<int32_t>(), volt.data_ptr<int32_t>(), first.data_ptr<int32_t>(),
            count.data_ptr<int32_t>(), elig_ptr,
            n_steps, batch, n_in, n_out, (int)theta, (int)leak_period, (int)leak_mode,
            (float)beta, (int)reset_mode, (int)trace_leak_period);
    } else {
        lif_fc_forward_dense_kernel<float><<<batch, threads, smem_bytes, stream>>>(
            x.data_ptr<int32_t>(), w.data_ptr<float>(),
            tape.data_ptr<int32_t>(), volt.data_ptr<int32_t>(), first.data_ptr<int32_t>(),
            count.data_ptr<int32_t>(), elig_ptr,
            n_steps, batch, n_in, n_out, (int)theta, (int)leak_period, (int)leak_mode,
            (float)beta, (int)reset_mode, (int)trace_leak_period);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {tape, volt, first, count, elig};
}

// ---------------------------------------------------------------------------
// Host 包装：把 CSR 事件表与权重交给内核，返回 (tape, volt, first, count[, E])
// ---------------------------------------------------------------------------
std::vector<torch::Tensor> lif_fc_forward_csr(
    torch::Tensor offsets,          // (B, T+1) int32
    torch::Tensor units,            // (B, S)   int32
    torch::Tensor weight_t,         // (F, N)   int32 或 float32（转置权重）
    int64_t theta,
    int64_t leak_period,
    int64_t leak_mode,
    double beta,
    int64_t reset_mode,
    int64_t trace_leak_period,
    bool want_eligibility)
{
    TORCH_CHECK(offsets.is_cuda() && units.is_cuda() && weight_t.is_cuda(),
                "lif_fc_forward_csr 需要 CUDA 张量");
    TORCH_CHECK(offsets.dim() == 2 && units.dim() == 2 && weight_t.dim() == 2,
                "offsets/units/weight_t 必须是二维张量");
    TORCH_CHECK(weight_t.scalar_type() == at::kInt || weight_t.scalar_type() == at::kFloat,
                "权重必须是 int32 或 float32");

    auto off = offsets.contiguous().to(torch::kInt32);
    auto unt = units.contiguous().to(torch::kInt32);
    auto w = weight_t.contiguous();

    const int batch = (int)off.size(0);
    const int n_steps = (int)off.size(1) - 1;
    const int n_in = (int)w.size(0);
    const int n_out = (int)w.size(1);
    const int s_max = (int)unt.size(1);

    TORCH_CHECK(n_out > 0 && n_out <= 1024,
                "当前内核要求每层输出神经元数不超过 1024（可在外层按神经元分块）");

    auto opts_i = torch::TensorOptions().dtype(torch::kInt32).device(w.device());
    auto tape = torch::empty({n_steps, batch, n_out}, opts_i);
    auto volt = torch::empty({n_steps, batch, n_out}, opts_i);
    auto first = torch::empty({batch, n_out}, opts_i);
    auto count = torch::empty({batch, n_out}, opts_i);
    torch::Tensor elig;
    if (want_eligibility) {
        elig = torch::empty({n_steps, batch, n_in}, opts_i);
    }

    // 线程数：至少 256（保证辅助工作有并行度），并向上对齐到 32 的倍数
    int threads = 256;
    while (threads < n_out) threads += 32;
    if (threads > 1024) threads = 1024;

    const size_t smem_bytes = (size_t)(kUnitBuffer + (want_eligibility ? n_in : 0)) * sizeof(int32_t);
    TORCH_CHECK(smem_bytes <= 48 * 1024,
                "共享内存需求超过 48KB，请减小输入宽度或分块处理");

    auto stream = at::cuda::getCurrentCUDAStream();

    int32_t* elig_ptr = want_eligibility ? elig.data_ptr<int32_t>() : nullptr;
    if (w.scalar_type() == at::kInt) {
        lif_fc_forward_csr_kernel<int32_t><<<batch, threads, smem_bytes, stream>>>(
            off.data_ptr<int32_t>(), unt.data_ptr<int32_t>(), w.data_ptr<int32_t>(),
            tape.data_ptr<int32_t>(), volt.data_ptr<int32_t>(), first.data_ptr<int32_t>(),
            count.data_ptr<int32_t>(), elig_ptr,
            n_steps, batch, n_in, n_out, s_max,
            (int)theta, (int)leak_period, (int)leak_mode, (float)beta, (int)reset_mode,
            (int)trace_leak_period);
    } else {
        lif_fc_forward_csr_kernel<float><<<batch, threads, smem_bytes, stream>>>(
            off.data_ptr<int32_t>(), unt.data_ptr<int32_t>(), w.data_ptr<float>(),
            tape.data_ptr<int32_t>(), volt.data_ptr<int32_t>(), first.data_ptr<int32_t>(),
            count.data_ptr<int32_t>(), elig_ptr,
            n_steps, batch, n_in, n_out, s_max,
            (int)theta, (int)leak_period, (int)leak_mode, (float)beta, (int)reset_mode,
            (int)trace_leak_period);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {tape, volt, first, count, elig};
}

}  // namespace snn
