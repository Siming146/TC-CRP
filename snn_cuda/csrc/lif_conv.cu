// ============================================================================
// lif_conv.cu —— 卷积 LIF 层的前向 CUDA 内核（全时间步 / 稠密输入）
// ----------------------------------------------------------------------------
// 与 lif_fc.cu 的稠密版本共享同一条神经元语义（累积 -> 泄漏 -> 阈值 -> 重置），
// 区别只在“电流累积”这一步：这里是一个二维卷积而不是矩阵向量乘。
//
// 并行划分：
//     grid  = (batch × 输出通道)         一个 block 负责一个样本的一个特征图
//     block = (输出高 × 输出宽) 个线程   每个线程负责一个输出像素的整条 T 步轨迹
// 权重（C×KH×KW 个整数）在 block 启动时一次性搬进共享内存，之后每个时间步复用，
// 因此内层的全局访存只发生在输入磁带上，且相邻线程（相邻 x 坐标）访问的输入像素
// 也是相邻的，合并访存良好。
//
// 输出磁带 (T, B, K, OH, OW) 体积较大（T·B·K·OH·OW），可以通过 ``want_tape``
// 关掉，只保留首脉冲时刻与脉冲计数（评测与 TTFS 解码只需要这两个）。
// ============================================================================

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

#include "snn_common.cuh"

namespace snn {

// 共享内存上限内允许的最大卷积核体积（C·KH·KW）
constexpr int kMaxKernelVolume = 4096;

template <typename w_t>
__global__ void __launch_bounds__(1024)
lif_conv_forward_dense_kernel(
    const int32_t* __restrict__ x_tape,     // (T, B, C, H, W)
    const w_t* __restrict__ weight,         // (K, C, KH, KW)
    int32_t* __restrict__ tape,             // (T, B, K, OH, OW) 可为 nullptr
    int32_t* __restrict__ volt,             // (T, B, K, OH, OW) 可为 nullptr
    int32_t* __restrict__ first,            // (B, K, OH, OW)
    int32_t* __restrict__ spike_count,      // (B, K, OH, OW)
    const int n_steps,
    const int batch,
    const int channels,
    const int height,
    const int width,
    const int out_channels,
    const int kernel_h,
    const int kernel_w,
    const int out_h,
    const int out_w,
    const int stride,
    const int padding,
    const int theta,
    const int leak_period,
    const int leak_mode,
    const float beta,
    const int reset_mode)
{
    const int b = blockIdx.x / out_channels;          // 样本编号
    const int k = blockIdx.x % out_channels;          // 输出通道（特征图）
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const int spatial = out_h * out_w;

    // ---- 把该输出通道的卷积核搬进共享内存（每个时间步都要用）----
    extern __shared__ int32_t smem[];
    int32_t* smem_w = smem;
    const int kernel_volume = channels * kernel_h * kernel_w;
    const w_t* w_base = weight + (size_t)k * kernel_volume;
    for (int i = tid; i < kernel_volume; i += nt) {
        smem_w[i] = (int32_t)w_base[i];
    }
    __syncthreads();

    const int32_t* x_base = x_tape;                   // 每次循环内重新定位
    const size_t plane = (size_t)height * width;

    // 每个线程负责一个输出像素（spatial 可能大于 blockDim，故用步长循环）
    for (int sp = tid; sp < spatial; sp += nt) {
        const int oy = sp / out_w;
        const int ox = sp % out_w;

        int32_t v = 0;
        int32_t first_t = n_steps;
        int32_t cnt = 0;

        for (int t = 0; t < n_steps; ++t) {
            // ---- 1) 卷积累积（只在输入范围内取值）----
            int32_t acc = 0;
            const int32_t* frame = x_base + (((size_t)t * batch + b) * channels) * plane;
            for (int c = 0; c < channels; ++c) {
                const int32_t* chan = frame + (size_t)c * plane;
                const int32_t* wc = smem_w + (size_t)c * kernel_h * kernel_w;
                for (int ky = 0; ky < kernel_h; ++ky) {
                    const int iy = oy * stride - padding + ky;
                    if (iy < 0 || iy >= height) continue;
                    for (int kx = 0; kx < kernel_w; ++kx) {
                        const int ix = ox * stride - padding + kx;
                        if (ix < 0 || ix >= width) continue;
                        const int32_t xi = chan[iy * width + ix];
                        if (xi) acc += xi * wc[ky * kernel_w + kx];
                    }
                }
            }

            // ---- 2..4) 泄漏 -> 阈值 -> 重置 ----
            v += acc;
            int32_t volt_now = 0;
            const int32_t fire = neuron_step(v, volt_now, t, theta, leak_period,
                                             leak_mode, beta, reset_mode);
            const size_t out_index = (((size_t)t * batch + b) * out_channels + k) * spatial + sp;
            if (volt != nullptr) volt[out_index] = volt_now;
            if (tape != nullptr) tape[out_index] = fire;
            if (fire) {
                cnt += 1;
                if (first_t == n_steps) first_t = t;
            }
        }
        const size_t index = ((size_t)b * out_channels + k) * spatial + sp;
        first[index] = first_t;
        spike_count[index] = cnt;
    }
}

// ---------------------------------------------------------------------------
// Host 包装
//   x_tape   : (T, B, C, H, W) int32 输入脉冲磁带
//   weight_t : (K, C, KH, KW)  int32/float32 卷积核（非负整数 µ）
//   返回 [tape, volt, first, count]，其中 tape/volt 在不需要时为 0 号空张量
// ---------------------------------------------------------------------------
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
    bool want_volt)
{
    TORCH_CHECK(x_tape.is_cuda() && weight.is_cuda(), "lif_conv_forward_dense 需要 CUDA 张量");
    TORCH_CHECK(x_tape.dim() == 5, "x_tape 必须是 (T, B, C, H, W)");
    TORCH_CHECK(weight.dim() == 4, "weight 必须是 (K, C, KH, KW)");
    auto x = x_tape.contiguous().to(torch::kInt32);
    auto w = weight.contiguous();

    const int n_steps = (int)x.size(0);
    const int batch = (int)x.size(1);
    const int channels = (int)x.size(2);
    const int height = (int)x.size(3);
    const int width = (int)x.size(4);
    const int out_channels = (int)w.size(0);
    TORCH_CHECK((int)w.size(1) == channels, "卷积核输入通道数与输入磁带不一致");
    const int kernel_h = (int)w.size(2);
    const int kernel_w = (int)w.size(3);
    const int out_h = (height + 2 * (int)padding - kernel_h) / (int)stride + 1;
    const int out_w = (width + 2 * (int)padding - kernel_w) / (int)stride + 1;
    TORCH_CHECK(out_h > 0 && out_w > 0, "卷积输出尺寸非正，请检查 stride/padding");
    const int kernel_volume = channels * kernel_h * kernel_w;
    TORCH_CHECK(kernel_volume <= kMaxKernelVolume, "卷积核体积超过共享内存上限");

    auto opts_i = torch::TensorOptions().dtype(torch::kInt32).device(x.device());
    torch::Tensor tape, volt;
    if (want_tape) tape = torch::empty({n_steps, batch, out_channels, out_h, out_w}, opts_i);
    if (want_volt) volt = torch::empty({n_steps, batch, out_channels, out_h, out_w}, opts_i);
    auto first = torch::empty({batch, out_channels, out_h, out_w}, opts_i);
    auto count = torch::empty({batch, out_channels, out_h, out_w}, opts_i);

    int threads = 128;
    const int spatial = out_h * out_w;
    while (threads < spatial && threads < 1024) threads *= 2;
    if (threads > 1024) threads = 1024;

    const size_t smem_bytes = (size_t)kernel_volume * sizeof(int32_t);
    TORCH_CHECK(smem_bytes <= 48 * 1024, "卷积核共享内存超过 48KB");

    auto stream = at::cuda::getCurrentCUDAStream();
    int32_t* tape_ptr = want_tape ? tape.data_ptr<int32_t>() : nullptr;
    int32_t* volt_ptr = want_volt ? volt.data_ptr<int32_t>() : nullptr;

    const int blocks = batch * out_channels;
    if (w.scalar_type() == at::kInt) {
        lif_conv_forward_dense_kernel<int32_t><<<blocks, threads, smem_bytes, stream>>>(
            x.data_ptr<int32_t>(), w.data_ptr<int32_t>(), tape_ptr, volt_ptr,
            first.data_ptr<int32_t>(), count.data_ptr<int32_t>(),
            n_steps, batch, channels, height, width, out_channels, kernel_h, kernel_w,
            out_h, out_w, (int)stride, (int)padding, (int)theta, (int)leak_period,
            (int)leak_mode, (float)beta, (int)reset_mode);
    } else {
        lif_conv_forward_dense_kernel<float><<<blocks, threads, smem_bytes, stream>>>(
            x.data_ptr<int32_t>(), w.data_ptr<float>(), tape_ptr, volt_ptr,
            first.data_ptr<int32_t>(), count.data_ptr<int32_t>(),
            n_steps, batch, channels, height, width, out_channels, kernel_h, kernel_w,
            out_h, out_w, (int)stride, (int)padding, (int)theta, (int)leak_period,
            (int)leak_mode, (float)beta, (int)reset_mode);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {tape, volt, first, count};
}

}  // namespace snn
