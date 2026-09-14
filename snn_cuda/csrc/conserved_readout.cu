// ============================================================================
// conserved_readout.cu —— 守恒整数读出的**整数 CUDA 路径**（T7 / 计划 §7 P2.2）
// ----------------------------------------------------------------------------
// 为什么需要这个文件
// ----------------
// 高准确率路线（值累加投票 + 整数 argmax + 守恒配对转移）此前是这样跑的：
//   * 得分累加用 **float64 matmul**（因为 CUDA 没有 int32 matmul）；
//   * 转移用 **Python 循环**（因为既有内核 `tccrp_transfer` 限制 k <= 8，
//     而最好配置要 k = 128）。
// 于是"算法语义是整数"成立，但"最高精度路径已经是全整数 CUDA"**不成立**。
// 本文件补上两件事：
//
//   1. `tccrp_score_argmax`：整数得分累加 + argmax 判决，取代 float64 matmul。
//      |S| <= t_max * mu_max * d <= 1024*48*1024 ≈ 5.0e7 < 2^31，int32 足够。
//   2. `tccrp_transfer_k`：守恒配对转移，**支持 k 直到 128**，语义与 Python 参考
//      实现 `snn_cuda.pairing.topk_pairs` **逐位一致**：
//        a) 名次由宿主传入（`order`，降序稳定，票数并列时**下标小者优先**）；
//        b) 第 i 对是 (order[i], order[d-1-i])；
//        c) **先用更新前的权重算全部可行性**，再统一施加——不是边查边改；
//        d) 两端都可行且下标不同才施加 +1/−1，其余计入 blocked。
//      (c) 这一条最容易写错：边查边改会让后面的轮次看到已更新的权重，
//      与参考实现分岔。本内核显式分两阶段。
//
// 守恒不变式（G1）：每次转移成对 ±1，行和恒为零；两端都做界检查。
// ============================================================================

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

namespace snn {

constexpr int kMaxPairsK = 128;          // 单次调用允许的最大配对数（T7 的目标）
constexpr int kThreadsReadout = 256;

// ---------------------------------------------------------------------------
// 内核 A：整数得分 + argmax
//   grid = (batch)，block = 256；每个 block 处理一个样本。
//   n_out 个整数点积并行算，再在 block 内取 argmax 与"唯一最高"标记。
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(kThreadsReadout)
score_argmax_kernel(const int32_t* __restrict__ x,      // (N, d)
                    const int32_t* __restrict__ w,      // (n_out, d)
                    int32_t* __restrict__ scores,       // (N, n_out)
                    int32_t* __restrict__ pred,         // (N,)
                    int32_t* __restrict__ unique,       // (N,) 1 = 唯一最高
                    const int n_out, const int d)
{
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int32_t s_val[1024];

    const int32_t* xr = x + (size_t)b * d;
    for (int o = tid; o < n_out; o += blockDim.x) {
        const int32_t* wr = w + (size_t)o * d;
        int32_t acc = 0;
        for (int j = 0; j < d; ++j) acc += xr[j] * wr[j];   // 整数点积
        scores[(size_t)b * n_out + o] = acc;
        s_val[o] = acc;
    }
    __syncthreads();

    if (tid == 0) {
        int32_t best = s_val[0];
        for (int o = 1; o < n_out; ++o) best = max(best, s_val[o]);
        int32_t cnt = 0, arg = 0;
        for (int o = 0; o < n_out; ++o) {
            if (s_val[o] == best) { if (cnt == 0) arg = o; ++cnt; }
        }
        pred[b] = arg;
        unique[b] = (cnt == 1) ? 1 : 0;
    }
}

// ---------------------------------------------------------------------------
// 内核 B：守恒配对转移，k <= 128，语义 == Python `topk_pairs`
//   grid = n_out，block = 32；**一个线程负责一个神经元的整行**。
//
//   为什么每行单线程：一次调用只做 k <= 128 对，总工作量 O(k) 远小于得分内核的
//   O(n_out*d)，并行化没有收益；而串行实现能**逐条对应** Python 参考实现，
//   包括"先算全部可行性、再统一施加"这个容易写错的顺序。
// ---------------------------------------------------------------------------
__global__ void transfer_k_kernel(const int32_t* __restrict__ order,   // (n_out, d) 降序稳定名次
                                  int32_t* __restrict__ mu,            // (n_out, d) 原地修改
                                  int32_t* __restrict__ stats,         // (4,) applied/blocked/rows/rows_with_pairs
                                  const int d, const int n_out,
                                  const int bound, const int k)
{
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= n_out) return;
    const int32_t* ord = order + (size_t)o * d;
    int32_t* mrow = mu + (size_t)o * d;

    int applied = 0, blocked = 0;

    // 阶段 1：用**更新前**的权重判定每一对是否可行，并记录要施加的下标。
    // 由于每轮至多取 k <= 128 对，直接放在寄存器/局部数组里。
    int32_t p_idx[kMaxPairsK];
    int32_t m_idx[kMaxPairsK];
    int n_ok = 0;

    for (int i = 0; i < k; ++i) {
        const int p = ord[i];
        // 必须与 Python 的 `order[-k:]` **同序**（即 ord[d-k+i]，票数最小者排在最后）。
        // 写成 ord[d-1-i] 会取到同一集合但顺序相反；由于参考实现是按位置过滤可行性，
        // 顺序不同会让存活的对不同，最终权重分岔（实测 k=8 即不一致）。
        const int m = ord[d - k + i];
        if (p == m) { ++blocked; continue; }              // 自己给自己搬，无效
        if (mrow[p] < bound && mrow[m] > -bound) {
            p_idx[n_ok] = p;
            m_idx[n_ok] = m;
            ++n_ok;
        } else {
            ++blocked;
        }
    }

    // 阶段 2：统一施加。
    // 注意：若同一个下标在 plus 侧出现两次是不可能的（名次是排列），
    // 但同一行既可能在某对里当 plus、又在另一对里当 minus（当 k > d/2）。
    // 参考实现在这种情形下仍是"两边各 scatter_add 一次"，这里保持一致。
    for (int i = 0; i < n_ok; ++i) {
        mrow[p_idx[i]] += 1;
        mrow[m_idx[i]] -= 1;
    }
    applied = n_ok;

    atomicAdd(&stats[0], applied);
    atomicAdd(&stats[1], blocked);
    if (applied > 0) atomicAdd(&stats[2], 1);
}

// ---------------------------------------------------------------------------
// Host 包装
// ---------------------------------------------------------------------------
std::vector<torch::Tensor> tccrp_score_argmax(torch::Tensor x, torch::Tensor w) {
    TORCH_CHECK(x.is_cuda() && w.is_cuda(), "tccrp_score_argmax 需要 CUDA 张量");
    TORCH_CHECK(x.scalar_type() == at::kInt && w.scalar_type() == at::kInt,
                "tccrp_score_argmax 需要 int32 张量");
    auto xc = x.contiguous();
    auto wc = w.contiguous();
    TORCH_CHECK(xc.dim() == 2 && wc.dim() == 2, "x 与 w 必须是二维");
    const int N = (int)xc.size(0);
    const int d = (int)xc.size(1);
    const int n_out = (int)wc.size(0);
    TORCH_CHECK((int)wc.size(1) == d, "权重列数必须等于特征维数");
    TORCH_CHECK(n_out <= 1024, "n_out 必须 <= 1024");

    auto opts_i = torch::TensorOptions().dtype(torch::kInt32).device(x.device());
    auto scores = torch::empty({N, n_out}, opts_i);
    auto pred = torch::empty({N}, opts_i);
    auto unique = torch::empty({N}, opts_i);
    if (N > 0) {
        auto stream = at::cuda::getCurrentCUDAStream();
        score_argmax_kernel<<<N, kThreadsReadout, 0, stream>>>(
            xc.data_ptr<int32_t>(), wc.data_ptr<int32_t>(),
            scores.data_ptr<int32_t>(), pred.data_ptr<int32_t>(), unique.data_ptr<int32_t>(),
            n_out, d);
    }
    return {scores, pred, unique};
}

torch::Tensor tccrp_transfer_k(torch::Tensor order, torch::Tensor mu,
                               int64_t bound, int64_t k) {
    TORCH_CHECK(order.is_cuda() && mu.is_cuda(), "tccrp_transfer_k 需要 CUDA 张量");
    TORCH_CHECK(order.scalar_type() == at::kInt && mu.scalar_type() == at::kInt,
                "tccrp_transfer_k 需要 int32 张量");
    TORCH_CHECK(k >= 1 && k <= kMaxPairsK, "tccrp_transfer_k 的 k 必须在 [1, 128] 内");
    auto oc = order.contiguous();
    auto mc = mu.contiguous();
    const int n_out = (int)mc.size(0);
    const int d = (int)mc.size(1);
    TORCH_CHECK((int)oc.size(0) == n_out && (int)oc.size(1) == d,
                "order 形状必须与 mu 一致");
    TORCH_CHECK(k <= d / 2, "k 必须 <= d/2，否则 plus 与 minus 候选会重叠");

    auto opts_i = torch::TensorOptions().dtype(torch::kInt32).device(mu.device());
    auto stats = torch::zeros({3}, opts_i);      // applied / blocked / rows_with_pairs
    const int threads = 32;
    const int blocks = (n_out + threads - 1) / threads;
    auto stream = at::cuda::getCurrentCUDAStream();
    transfer_k_kernel<<<blocks, threads, 0, stream>>>(
        oc.data_ptr<int32_t>(), mc.data_ptr<int32_t>(), stats.data_ptr<int32_t>(),
        d, n_out, (int)bound, (int)k);
    return stats;
}

}  // namespace snn
