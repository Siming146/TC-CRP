// ============================================================================
// tccrp.cu —— TC-CRP（守恒受体池下的时间竞争学习）的 CUDA 内核
// ----------------------------------------------------------------------------
// 机制一句话
// ----------------------------------------------------------------------------
// 权重是带符号整数 mu[i][j]（行 = 本层神经元 i，列 = 输入线 j），并且每一行满足
//     sum_j mu[i][j] = 0     （零和守恒：突触预算总量固定，学习只决定预算给谁）
// 学习时不使用任何梯度、链式法则或损失导数，只做“成对的单位转移”：
//     某一条突触 -1、另一条突触 +1（行和因此恒为 0）。
// 转移的方向由“时间竞争立场”决定：
//   * 输出层：**纯名次竞争**——只做“谁比谁早”的比较，不使用任何绝对目标时刻、
//     也不需要误差幅度。正确类神经元只要被某个错误类抢了先就 +1（要提前）；
//     错误类神经元只要比正确类更早出现就 -1（要推迟）；其余为 0。
//     另有静默保护：正确类一旦静默，无条件 +1，否则全体静默会构成吸收态。
//   * 隐藏层：默认**冻结**（实测有害）。若启用 support 模式，则每个隐藏神经元只在一个
//     它“负责”的类别（support[h] = argmax_o mu[o,h]）的样本上取 +1；
//     退路是贡献差 d = sum_{o=c} mu[o,h] - sum_{o!=c} mu[o,h] 配合层内中位数中心化取符号。
//
// 为什么零和能防塌陷（结构性理由，不是调参技巧）
// ----------------------------------------------------------------------------
// 设神经元电流 I_i(t) = sum_j mu[i][j] * x_j(t)，x_j 是输入线 j 在 t 时刻的脉冲。
// 因为 sum_j mu[i][j] = 0，可以写成
//     I_i(t) = sum_j mu[i][j] * ( x_j(t) - mean_j x(t) )
// 也就是说：这个神经元只看输入的“相对模式”，对输入整体一起变亮或一起变暗
// （共模）完全不敏感。此前的诊断里，隐藏层活动与输入均值的余弦高达 0.994，
// 说明网络被共模淹没；零和约束正是它的结构性解药。
//
// 两个内核
// ----------------------------------------------------------------------------
//  1) tccrp_vote_kernel   —— 投票聚合：把整个 batch 内所有样本、所有神经元的
//     “想往哪边搬预算”的意见，累加成一个 (N, F) 的整数票数矩阵 vote。
//     一次投票 = 一条线 +1 票或 -1 票，不会改变任何权重。
//  2) tccrp_transfer_kernel —— 守恒转移：对每个神经元，把票数最高的 k 条线各
//     +1、票数最低的 k 条线各 -1。两条两侧都检查 mu 的上下界，越界就跳过并记账。
//
// 为什么先投票、再转移（而不是逐样本立刻改权重）
// ----------------------------------------------------------------------------
// 逐样本立即修改会让不同样本的意见互相抵消（一个样本把某条线推强、下一个样本
// 又把它推弱），等价于在噪声里做随机游走。先在整个 batch 上聚合出整数票数，
// 再挑“多数意见”执行，等于一次多数表决，既降噪又能保证每次转移的方向是
// 这个 batch 上真正占优的方向。
//
// 数值约定
// ----------------------------------------------------------------------------
//  * 所有张量都是 int32（bool 除外），没有任何浮点运算进入权重更新路径。
//  * in_first[b][j]  = 输入线 j 在样本 b 上的首脉冲时刻；没有脉冲时记为 n_steps。
//  * first[b][i]     = 神经元 i 在样本 b 上的首脉冲时刻；静默时记为 n_steps。
//  * 下标布局与权重一致：row-major，(i * n_in + j)。
// ============================================================================

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "snn_common.cuh"

namespace snn {
// 单次调用每个神经元最多搬动的对数上限。这是编译期的数组长度上限（不是超参）：
// 内核里用它给“已选中的下标”开共享内存数组。
constexpr int kMaxPairsPerCall = 8;

// ---------------------------------------------------------------------------
// 设备端工具：在 block 内并行求出“未被排除的下标里最大（或最小）的元素”
// ----------------------------------------------------------------------------
// 用途：守恒转移要取票数最高的 k 条线与票数最低的 k 条线。k 很小（<= k_max，
// 默认 <= 4），所以直接做 k 次“取极值”，每次把上一次选中的下标排除掉即可，
// 既简单又不需要排序网络。
//
//   row        : 该神经元的票数行，长度 n
//   exclude    : 已经选中的下标（最多 k_max 个）
//   TakeMax    : true 取最大票（要增强的线），false 取最小票（要削弱的线）
//   out_val/out_idx : 只在 tid == 0 上写出结果
// ---------------------------------------------------------------------------
template <bool TakeMax>
__device__ __forceinline__ void block_extreme_index(
    const int32_t* __restrict__ row,
    const int32_t* __restrict__ mu_row,
    int n,
    int tid,
    int nt,
    const int* __restrict__ exclude,
    int n_exclude,
    int32_t* smem_val,
    int32_t* smem_idx,
    int32_t* out_val,
    int* out_idx)
{
    // 复合排序键：key = vote * 16 - mu。
    //   取最大（要增强的线）时优先“票数高、当前权重低”，也就是既有需求、又还有余量；
    //   取最小（要削弱的线）时优先“票数低、当前权重高”，同样是有余量的一侧。
    // 为什么不能只按票数排序：票数分布往往很平（大量线票数相同），此时所有神经元都会
    // 挑中同一批下标最小的线，于是不同神经元的权重被推向同一个模式。实测后果是各神经元
    // 的首脉冲时刻趋同、并列率升到 0.98、严格精度掉到 0.004。引入“权重现状”作为裁决键
    // 之后，选择开始依赖每个神经元自己的状态，多样性得以保持。
    // mu_row 传 nullptr 时退化为只按票数排序（用于“本 batch 是否有正向意见”的判断）。
    const int32_t* __restrict__ mrow = mu_row;
    int32_t best = TakeMax ? INT32_MIN : INT32_MAX;
    int best_idx = -1;

    for (int j = tid; j < n; j += nt) {
        bool skip = false;
        for (int e = 0; e < n_exclude; ++e) {
            if (exclude[e] == j) { skip = true; break; }
        }
        if (skip) continue;
        const int32_t v = row[j];
        const int32_t k = (mrow == nullptr) ? v : (v * 16 - mrow[j]);
        if (TakeMax ? (k > best || (k == best && best_idx >= 0 && j < best_idx))
                    : (k < best || (k == best && best_idx >= 0 && j < best_idx))) {
            best = k;
            best_idx = j;
        }
    }

    smem_val[tid] = best;
    smem_idx[tid] = best_idx;
    __syncthreads();

    for (int s = nt / 2; s > 0; s >>= 1) {
        if (tid < s) {
            const int32_t v2 = smem_val[tid + s];
            const int32_t i2 = smem_idx[tid + s];
            bool take = false;
            if (TakeMax) {
                take = (v2 > smem_val[tid]) ||
                       (v2 == smem_val[tid] && i2 >= 0 && (smem_idx[tid] < 0 || i2 < smem_idx[tid]));
            } else {
                take = (v2 < smem_val[tid]) ||
                       (v2 == smem_val[tid] && i2 >= 0 && (smem_idx[tid] < 0 || i2 < smem_idx[tid]));
            }
            if (take) { smem_val[tid] = v2; smem_idx[tid] = i2; }
        }
        __syncthreads();
    }

    if (tid == 0) { *out_val = smem_val[0]; *out_idx = smem_idx[0]; }
    __syncthreads();
}

// ---------------------------------------------------------------------------
// 内核 1：投票聚合
// ----------------------------------------------------------------------------
// 线程映射：grid = (n_out, batch)，每个 block 负责一个 (样本 b, 神经元 i)。
//           block 内所有线程并行遍历该神经元的 n_in 条输入线。
// 共享内存：两个 int32，用来把“立场 s”和“分级 k”从单线程广播给全 block。
//
// 对每条输入线 j：
//     t_j <  t_hat  -> j 在本神经元放电之前就活跃了（因果侧 C）
//     t_j >  t_hat  -> j 在本神经元放电之后才活跃（反因果侧 C̄）
//     t_j == t_hat  -> 同一时刻，不计票（避免自己给自己投票）
//     t_j >= n_steps -> 这条线没有脉冲，不计票
// 立场 s = +1（要提前）时，把预算从 C̄ 搬向 C：C 记 +k、C̄ 记 -k。
// 立场 s = -1（要推迟）时方向相反。
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
tccrp_vote_kernel(
    const int32_t* __restrict__ in_first,   // (B, F) 输入线首脉冲时刻（无脉冲 = n_steps）
    const int32_t* __restrict__ first,      // (B, N) 本层神经元首脉冲时刻（静默 = n_steps）
    const int32_t* __restrict__ labels,     // (B,)   样本标签
    const int32_t* __restrict__ next_w,     // (N_next, N) 下一层权重（仅隐藏层用；输出层传 nullptr）
    int32_t* __restrict__ vote,             // (N, F) 票数累加器（调用方需先清零）
    const int32_t* __restrict__ t_correct_all,  // (B,) 正确类神经元本样本的首脉冲时刻
    const int32_t* __restrict__ first_wrong,    // (B,) 最早的错误类首脉冲（无错误类则 = n_steps）
    const int32_t* __restrict__ hid_threshold,  // (B,) 隐藏层立场中心化阈值（输出层传 nullptr）
    const int32_t* __restrict__ support,        // (N,) 隐藏层：每个神经元负责的类别（可为 nullptr）
    const int n_steps,
    const int batch,
    const int n_in,
    const int n_out,
    const int n_next,
    const int gain_delta,                   // 分级转移的时间常数（越大越保守）
    const int gain_max,                     // 单次转移的分级上限（>= 1）
    const int is_output,                    // 1 = 输出层（用时间竞争立场），0 = 隐藏层（用权重投票）
    const int k_per_class,                  // 输出层每类几个神经元；神经元按「类外层」排列，第 i 个属于类 i/k
    int32_t* __restrict__ gain_out)         // (N,) 本 batch 内该神经元的最大分级 k（可为 nullptr）
{
    const int i = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;

    __shared__ int32_t s_stance;
    __shared__ int32_t s_gain;

    const int t_hat = first[(size_t)b * n_out + i];

    if (tid == 0) {
        int s = 0;
        int k = 1;
        if (is_output) {
            // ---- 输出层：纯名次竞争（与严格 TTFS 判决完全一致）----
            // 只做“谁比谁早”的比较，不需要任何绝对目标时刻：
            //   * 正确类神经元：只有被某个错误类抢了先，才需要提前；
            //   * 错误类神经元：只有比正确类更早，才需要推迟。
            // 这样就不会出现“所有神经元一起朝同一方向走”的退化（那会让相对名次更平），
            // 也不需要 t_lo / t_hi 这类必须与电流量级匹配的超参。
            const int c = labels[b];
            const int t_correct = t_correct_all[b];      // 正确类本样本的首脉冲
            const int t_wrong_min = first_wrong[b];      // 最早的错误类首脉冲（无则 = n_steps）
            int gap = 0;
            if (i / k_per_class == c) {   // 该神经元是否属于正确类（k_per_class=1 时即原来的 i == c）
                if (t_correct >= n_steps) {
                    // 静默保护：正确类一旦静默，无论对手如何都必须让它发得出来。
                    // 否则当输出层全体静默时 t_correct = t_wrong_min = n_steps，两个分支都不成立，
                    // 票数恒为 0、训练彻底停死（实测：全量 60000 样本训练到后期就是这样）。
                    s = +1;
                    gap = (gain_delta > 0) ? gain_delta : 1;
                } else if (t_wrong_min < t_correct) {
                    s = +1;
                    gap = t_correct - t_wrong_min;
                }
            } else if (t_hat < t_correct) {
                s = -1;
                gap = t_correct - t_hat;
            }
            // 分级：被抢得越多，这一次搬动的预算越多
            if (gap > 0 && gain_delta > 0) k = (gap + gain_delta - 1) / gain_delta;
            if (k < 1) k = 1;
            if (k > gain_max) k = gain_max;
        } else {
            // ---- 隐藏层：只用权重值与标签投票 ----
            // 对正确类的输出权重之和 vs 对错误类的输出权重之和
            const int c = labels[b];
            const int32_t* col = next_w + i;           // next_w[o][i] = mu_{o,i}
            int32_t pos = 0;
            int32_t neg = 0;
            for (int o = 0; o < n_next; ++o) {
                const int32_t w_oi = col[(size_t)o * n_out];
                if (o == c) pos += w_oi; else neg += w_oi;
            }
            const int32_t d = pos - neg;
            // 立场中心化：只保留“比同层其它神经元更该提前”的那一半。
            // 没有这一步时，符号占优的一侧会把整层的时间位置一起拖走（实测隐藏层首脉冲均值
            // 62 → 161、输出层被连带拖到 842），而守恒约束拦不住这种漂移——它约束的是权重和，
            // 不是时间名次。阈值由 Python 侧按层内中位数给出；传 nullptr 时退化为 sign(d)。
            if (support != nullptr) {
                // 每个隐藏神经元只对"它负责的类别"的样本提前，这个类别 = 它在输出层权重最大的那个类。
                // 这样立场就携带了"该对哪些输入模式敏感"的信息，而且天然平衡——每个神经元只在
                // 自己类的样本上更新，不会出现整层同向漂移（旧规则正是死在这里）。
                // support 由 Python 侧从更新前的输出层权重取 argmax 得到，因此两层是自举耦合的。
                const int32_t my_class = support[i];
                if (my_class >= 0 && c == my_class) s = +1;
                (void)d;
            } else {
                // 退路：贡献差 + 层内中心化（实测有害，保留只为复现历史结果）
                const int32_t thr = (hid_threshold != nullptr) ? hid_threshold[b] : 0;
                if (d > thr) s = +1;                       // 比同层中位数更该提前
                else if (d < thr) s = -1;                  // 比同层中位数更该推迟
            }
            // 隐藏层的搬动量固定为 1：没有“期望时刻”可依据，避免一步推爆。
            // （若要放开，可改成“与本层平均首脉冲之差 / delta”，见 tc_crp.md §5.3）
            k = 1;
        }
        s_stance = s;
        s_gain = k;
    }
    __syncthreads();

    const int s = s_stance;
    const int k = s_gain;
    if (s == 0) return;                                // 立场为零：这个神经元本样本不发表意见

    const int32_t* in_row = in_first + (size_t)b * n_in;
    int32_t* v_row = vote + (size_t)i * n_in;

    for (int j = tid; j < n_in; j += nt) {
        const int t_j = in_row[j];
        if (t_j >= n_steps) continue;                  // 该线没有脉冲，不参与因果划分
        int dir = 0;
        if (t_j < t_hat) dir = +1;                     // C 侧：放电前活跃
        else if (t_j > t_hat) dir = -1;                // C̄ 侧：放电后才活跃
        else continue;                                 // 恰好同刻：不计票
        atomicAdd(&v_row[j], dir * s * k);
    }

    // 把本样本的分级转移量 k 报到 gain_out[i]，取整个 batch 的最大值。
    // 为什么要这个量：k 目前只在投票里缩放票数幅度（影响的是排序），而「输得越惨一次搬得越多」
    // 这条设计需要它真正控制**搬动的对数**——那就必须让转移内核看到它。
    // 投票与转移是两个内核，这里跨 block，因此用原子取最大。
    if (gain_out != nullptr && s != 0) {
        atomicMax(&gain_out[i], k);
    }
}

// ---------------------------------------------------------------------------
// 内核 2：守恒转移
// ----------------------------------------------------------------------------
// 线程映射：grid = n_out（每个 block 独占一个神经元，因此对 mu 的一行有独占写权，
//           不存在多个 block 同时改同一行造成的竞态），block = 256 线程。
//
// 算法（对每个神经元 i）：
//   1. 反复取“票数最高”的 k 条线作为 dst（要 +1 的线），取“票数最低”的 k 条线
//      作为 src（要 -1 的线）。两侧下标天然不同（一个是极大、一个是极小），
//      所以 dst 与 src 不会重叠。
//   2. 对每条 (dst, src) 配对：只有 mu[dst] < mu_max 且 mu[src] > -mu_max 时才执行
//      mu[dst] += 1; mu[src] -= 1。任何一侧越界就跳过这一对并记账（阻塞计数）。
//   3. 每次转移都是成对的，所以该行元素之和恒为 0（守恒不变式 G1）。
//
// 注意一个重要的统一性：当“反因果侧”为空时（例如神经元在第一个输入脉冲之前就
// 放电、或它整个静默），票数最低的会是那些**没有脉冲的输入线**。于是转移自动变成
// “削弱从不出现的线、增强已经出现的线”，这仍然是有意义的竞争，且守恒不变式不受
// 影响。因此本内核不需要为“某一侧为空”写特例。
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
tccrp_transfer_kernel(
    const int32_t* __restrict__ vote,       // (N, F) 票数
    int32_t* __restrict__ mu,               // (N, F) 权重（原地修改）
    int32_t* __restrict__ stats,            // (4,) applied_pairs / blocked_by_max / blocked_by_min / rows_with_no_signal
    const int n_in,
    const int n_out,
    const int mu_max,
    const int max_pairs,                     // 每个神经元每个 batch 最多搬动多少对（上限）
    const int32_t* __restrict__ gain_row)    // (N,) 分级转移量；为 nullptr 时退化为常量 max_pairs
{
    const int i = blockIdx.x;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;

    extern __shared__ int32_t smem[];
    int32_t* smem_val = smem;                 // [nt]
    int32_t* smem_idx = smem + nt;            // [nt]
    // 已经选中的下标：每轮把选出的 dst 与 src 都追加进来，保证 dst 与 src 之间、
    // 以及不同轮之间都不会重复挑中同一条线（否则那一次转移是白做的）。
    __shared__ int picked[2 * kMaxPairsPerCall];
    __shared__ int n_picked;
    __shared__ int32_t out_val;
    __shared__ int out_idx;
    __shared__ int32_t gain_scale;

    const int32_t* v_row = vote + (size_t)i * n_in;
    int32_t* w_row = mu + (size_t)i * n_in;

    // ---- 第一步：先算出本行的票数极值差，据此决定“这次搬几对” ----
    // 只要极值差为 0（整个 batch 对该神经元没有任何一致意见），就直接不动。
    int32_t unused_val = 0;
    int unused_idx = -1;
    block_extreme_index<true>(v_row, nullptr, n_in, tid, nt, nullptr, 0,
                              smem_val, smem_idx, &unused_val, &unused_idx);
    const int32_t vmax = unused_val;
    block_extreme_index<false>(v_row, nullptr, n_in, tid, nt, nullptr, 0,
                               smem_val, smem_idx, &unused_val, &unused_idx);
    const int32_t vmin = unused_val;

    if (tid == 0) {
        // 只有当整个 batch 上存在**明确的正向意见**（最高票 > 0）时才搬动预算。
        // 只有负票、或票数全为零时保持不动——这是最保守的选择，避免被噪声驱动。
        if (vmax > 0) {
            // 分级：本 batch 内该神经元的最大 k 决定搬动多少对，上限 max_pairs。
            // gain_row 为 nullptr 时退化为常量 max_pairs（保持旧行为可复现）。
            if (gain_row != nullptr) {
                gain_scale = min(gain_row[i], max_pairs);
                if (gain_scale < 1) gain_scale = 1;
            } else {
                gain_scale = max_pairs;
            }
        } else {
            gain_scale = 0;
            atomicAdd(&stats[3], 1);           // 记一次“本 batch 无正向意见”
        }
        (void)vmin;                             // vmin 留作诊断：负票越多说明反向意见越强
    }
    __syncthreads();
    if (gain_scale <= 0) return;

    // ---- 第二步：取 top-k 作为 dst、bottom-k 作为 src，配对执行 ----
    if (tid == 0) { n_picked = 0; }
    __syncthreads();

    for (int t = 0; t < gain_scale; ++t) {
        int32_t dst_val = 0, src_val = 0;
        int dst_idx = -1, src_idx = -1;

        // 两个候选集都要排除“已经选中过的线”，否则同一轮里 dst 与 src 会撞车。
        block_extreme_index<true>(v_row, w_row, n_in, tid, nt, picked, n_picked,
                                  smem_val, smem_idx, &dst_val, &dst_idx);
        block_extreme_index<false>(v_row, w_row, n_in, tid, nt, picked, n_picked,
                                   smem_val, smem_idx, &src_val, &src_idx);

        if (tid == 0) {
            if (dst_idx >= 0 && src_idx >= 0 && dst_idx != src_idx) {
                if (w_row[dst_idx] >= mu_max) {
                    atomicAdd(&stats[1], 1);        // 目标线已经到达上界，无法再增强
                } else if (w_row[src_idx] <= -mu_max) {
                    atomicAdd(&stats[2], 1);        // 源线已经到达下界，无法再削弱
                } else {
                    w_row[dst_idx] += 1;
                    w_row[src_idx] -= 1;
                    atomicAdd(&stats[0], 1);        // 成功搬动一对（守恒）
                }
                picked[n_picked] = dst_idx;
                picked[n_picked + 1] = src_idx;
                n_picked += 2;
            } else {
                n_picked = -1;                     // 候选不足：本神经元结束，不再搬动
            }
        }
        __syncthreads();
        if (n_picked < 0) break;
    }
}

// ---------------------------------------------------------------------------
// Host 包装 1：投票
// ----------------------------------------------------------------------------
// 返回 (n_out, n_in) 的 int32 票数矩阵。调用方拿到票数后可以直接观察“机制是否
// 产生了有意义的方向”，也可以在转移前做统计（这是 G2 关卡要看的量）。
// ---------------------------------------------------------------------------
// 返回 {vote, gain}：vote (n_out, n_in) 是整数票数矩阵；gain (n_out,) 是本 batch 内
// 每个神经元的最大分级转移量 k（供 tccrp_transfer 决定实际搬动多少对）。
std::vector<torch::Tensor> tccrp_votes(
    torch::Tensor in_first,                    // (B, F) int32
    torch::Tensor first,                       // (B, N) int32
    torch::Tensor labels,                      // (B,)   int32
    c10::optional<torch::Tensor> next_w,       // (N_next, N) int32；隐藏层必须给
    c10::optional<torch::Tensor> t_correct,    // (B,) int32；输出层必须给：正确类的首脉冲
    c10::optional<torch::Tensor> first_wrong,  // (B,) int32；输出层必须给：最早的错误类首脉冲
    c10::optional<torch::Tensor> hid_threshold,// (B,) int32；隐藏层必须给：立场中心化阈值
    c10::optional<torch::Tensor> support,      // (N,) int32；隐藏层可选：每个神经元负责的类别
    int64_t n_next,
    int64_t n_steps,
    int64_t gain_delta,
    int64_t gain_max,
    bool is_output,
    int64_t k_per_class)
{
    TORCH_CHECK(in_first.is_cuda() && first.is_cuda() && labels.is_cuda(),
                "tccrp_votes 需要 CUDA 张量");
    TORCH_CHECK(in_first.dim() == 2 && first.dim() == 2, "in_first / first 必须是二维");

    auto in_f = in_first.contiguous().to(torch::kInt32);
    auto t_hat = first.contiguous().to(torch::kInt32);
    auto lab = labels.contiguous().to(torch::kInt32);

    const int batch = (int)in_f.size(0);
    const int n_in = (int)in_f.size(1);
    const int n_out = (int)t_hat.size(1);
    TORCH_CHECK((int)t_hat.size(0) == batch, "in_first 与 first 的 batch 不一致");

    // ---- 隐藏层投票需要的下一层权重 ----
    const int32_t* next_ptr = nullptr;
    torch::Tensor next_contig;
    if (!is_output) {
        TORCH_CHECK(next_w.has_value(), "隐藏层投票必须提供下一层权重");
        next_contig = next_w->contiguous().to(torch::kInt32);
        TORCH_CHECK((int)next_contig.size(1) == n_out, "下一层权重的列数必须等于本层神经元数");
        TORCH_CHECK((int)next_contig.size(0) == (int)n_next, "n_next 与下一层权重的行数不一致");
        next_ptr = next_contig.data_ptr<int32_t>();
    }

    // ---- 输出层名次竞争需要的两个 per-sample 标量 ----
    const int32_t* tc_ptr = nullptr;
    const int32_t* fw_ptr = nullptr;
    torch::Tensor tc_contig;
    torch::Tensor fw_contig;
    if (is_output) {
        TORCH_CHECK(t_correct.has_value() && first_wrong.has_value(),
                    "输出层投票必须提供 t_correct 与 first_wrong");
        tc_contig = t_correct->contiguous().to(torch::kInt32);
        fw_contig = first_wrong->contiguous().to(torch::kInt32);
        TORCH_CHECK((int)tc_contig.numel() == batch && (int)fw_contig.numel() == batch,
                    "t_correct / first_wrong 必须各有 batch 个元素");
        tc_ptr = tc_contig.data_ptr<int32_t>();
        fw_ptr = fw_contig.data_ptr<int32_t>();
    }

    // ---- 隐藏层立场中心化需要的 per-sample 阈值 ----
    const int32_t* hthr_ptr = nullptr;
    torch::Tensor hthr_contig;
    if (!is_output) {
        TORCH_CHECK(hid_threshold.has_value(),
                    "隐藏层投票必须提供 hid_threshold（立场中心化阈值）");
        hthr_contig = hid_threshold->contiguous().to(torch::kInt32);
        TORCH_CHECK((int)hthr_contig.numel() == batch, "hid_threshold 必须有 batch 个元素");
        hthr_ptr = hthr_contig.data_ptr<int32_t>();
    }

    // ---- 隐藏层新立场需要的 per-neuron 类别（每个隐藏神经元“负责”哪个类）----
    const int32_t* sup_ptr = nullptr;
    torch::Tensor sup_contig;
    if (!is_output && support.has_value()) {
        sup_contig = support->contiguous().to(torch::kInt32);
        TORCH_CHECK((int)sup_contig.numel() == n_out, "support 必须有 n_out 个元素");
        sup_ptr = sup_contig.data_ptr<int32_t>();
    }

    auto opts_i = torch::TensorOptions().dtype(torch::kInt32).device(in_f.device());
    auto vote = torch::zeros({n_out, n_in}, opts_i);
    // 分级转移量的累加器：本 batch 内每个神经元的最大 k（投票内核用 atomicMax 写入）。
    // 起始为 0；三元运算符保证即使某个神经元整个 batch 都无立场也不会污染统计。
    auto gain = torch::zeros({n_out}, opts_i);

    dim3 grid((unsigned)n_out, (unsigned)batch);
    const int threads = 256;
    auto stream = at::cuda::getCurrentCUDAStream();

    tccrp_vote_kernel<<<grid, threads, 0, stream>>>(
        in_f.data_ptr<int32_t>(), t_hat.data_ptr<int32_t>(), lab.data_ptr<int32_t>(),
        next_ptr, vote.data_ptr<int32_t>(),
        tc_ptr, fw_ptr, hthr_ptr, sup_ptr,
        (int)n_steps, batch, n_in, n_out, (int)n_next,
        (int)gain_delta, (int)gain_max, is_output ? 1 : 0, (int)k_per_class,
        gain.data_ptr<int32_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {vote, gain};
}

// ---------------------------------------------------------------------------
// Host 包装 2：守恒转移
// ----------------------------------------------------------------------------
// 原地修改 mu，返回 (4,) 的统计张量：
//     [0] applied_pairs     成功搬动的对数（每对 = 一条 -1 与一条 +1）
//     [1] blocked_by_max    因为目标线已达 mu_max 而跳过
//     [2] blocked_by_min    因为源线已达 -mu_max 而跳过
//     [3] rows_with_no_signal  整个 batch 上没有任何一致意见的神经元数
// ---------------------------------------------------------------------------
torch::Tensor tccrp_transfer(
    torch::Tensor vote,
    torch::Tensor mu,
    int64_t mu_max,
    int64_t max_pairs,
    c10::optional<torch::Tensor> gain)     // (N,) int32；为 nullopt 时退化为常量 max_pairs
{
    TORCH_CHECK(vote.is_cuda() && mu.is_cuda(), "tccrp_transfer 需要 CUDA 张量");
    TORCH_CHECK(vote.dim() == 2 && mu.dim() == 2, "vote / mu 必须是二维");
    TORCH_CHECK(vote.sizes() == mu.sizes(), "vote 与 mu 形状必须一致");
    TORCH_CHECK(max_pairs >= 1 && max_pairs <= kMaxPairsPerCall,
                "max_pairs 必须在 [1, kMaxPairsPerCall] 内");

    auto v = vote.contiguous();
    auto w = mu.contiguous();
    TORCH_CHECK(w.scalar_type() == at::kInt, "权重必须是 int32（整数守恒转移的前提）");

    const int n_out = (int)w.size(0);
    const int n_in = (int)w.size(1);

    auto opts_i = torch::TensorOptions().dtype(torch::kInt32).device(w.device());
    auto stats = torch::zeros({4}, opts_i);

    const int threads = 256;
    const size_t smem_bytes = (size_t)(2 * threads) * sizeof(int32_t);
    auto stream = at::cuda::getCurrentCUDAStream();

    const int32_t* gain_ptr = nullptr;
    torch::Tensor gain_contig;
    if (gain.has_value()) {
        gain_contig = gain->contiguous().to(torch::kInt32);
        TORCH_CHECK((int)gain_contig.numel() == n_out, "gain 必须有 n_out 个元素");
        gain_ptr = gain_contig.data_ptr<int32_t>();
    }

    tccrp_transfer_kernel<<<n_out, threads, smem_bytes, stream>>>(
        v.data_ptr<int32_t>(), w.data_ptr<int32_t>(), stats.data_ptr<int32_t>(),
        n_in, n_out, (int)mu_max, (int)max_pairs, gain_ptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return stats;
}

}  // namespace snn
