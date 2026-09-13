// ============================================================================
// snn_common.cuh —— SNN CUDA 内核的公共设备端定义
// ----------------------------------------------------------------------------
// 本文件集中定义“神经元语义”与“随机数工具”，供所有 .cu 内核共用。
// 前向语义只在本文件里定义一次：全连接（事件驱动 CSR 版与稠密版）与卷积前向内核
// 都调用同一个 neuron_step，因此不会出现两份互相漂移的实现。
//
// 单步动力学（与主线完全一致，顺序不可调换）：
//     1) 累积：V <- V + sum_i x_i * mu[o, i]      （x 为输入脉冲计数）
//     2) 泄漏：V <- max(V - 1, 0)   每 leak_period 步一次（integer_periodic）
//              或 V <- floor(V * beta)              （float_exp）
//     3) 阈值：spike = (V >= theta)
//     4) 重置：V <- 0（hard）或 V <- V - theta（subtract_theta）
//     注意 volt 磁带记录的是“泄漏之后、阈值判定之前”的膜电位，与参考实现一致。
// ============================================================================
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace snn {

// ---------------------------------------------------------------------------
// 语义枚举：与 Python 侧字符串一一对应（映射见 snn_cuda/tccrp.py）
// ---------------------------------------------------------------------------
enum LeakMode : int {
    LEAK_INTEGER_PERIODIC = 0,  // 整数周期泄漏（主线默认）
    LEAK_FLOAT_EXP = 1,         // 浮点指数衰减
};

enum ResetMode : int {
    RESET_HARD = 0,             // 硬重置：发放后膜电位归零
    RESET_SUBTRACT_THETA = 1,   // 减法重置：发放后减去阈值
};

// ---------------------------------------------------------------------------
// 计数器式随机数发生器（counter-based RNG）
// ----------------------------------------------------------------------------
// 设计动机：训练更新需要“每个 (样本, 突触) 一个可复现的随机数”。若使用带状态
// 的 RNG（如 curand 的 Philox 状态数组），就必须为整个权重张量维护状态，既费显存
// 又难复现。这里改用哈希式 RNG：把 (seed, 位置键) 直接哈希成随机数，任意时刻、
// 任意线程都能就地重算，天然可复现且无状态。
//
// 哈希函数选用 splitmix64（Steele et al. 2014），统计质量足以支撑伯努利抽样与
// 均匀排名，且只需几条整数指令。
// ---------------------------------------------------------------------------
__device__ __forceinline__ unsigned long long splitmix64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ULL;              // 黄金比例增量，打破输入的规律性
    unsigned long long z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// 返回 [0, 1) 的均匀随机浮点数（24 位尾数精度，足够伯努利抽样与随机排名）
__device__ __forceinline__ float uniform01(unsigned long long seed, unsigned long long key) {
    unsigned long long h = splitmix64(seed ^ splitmix64(key));
    return (float)((h >> 40) * (1.0 / 16777216.0));   // 2^-24
}

// 返回 [0, n) 的均匀整数（n > 0）
__device__ __forceinline__ int uniform_int(unsigned long long seed, unsigned long long key, int n) {
    unsigned long long h = splitmix64(seed ^ splitmix64(key));
    return (int)(h % (unsigned long long)n);
}

// ---------------------------------------------------------------------------
// 神经元一步演化（设备端）：累积由调用方完成，这里只做 泄漏 -> 阈值 -> 重置
//   v        : [in,out] 膜电位；进入时为“累积后”的电位，返回后为“重置后”的电位
//   volt_out : [out]   泄漏之后、阈值判定之前的膜电位（与参考实现的 volt 磁带一致）
// 返回是否发放。
// ---------------------------------------------------------------------------
__device__ __forceinline__ int32_t neuron_step(
    int32_t& v,               // [in,out] 膜电位
    int32_t& volt_out,        // [out]   写入电压磁带的电位值
    int step,                 // 当前时间步（0 起）
    int theta,                // 发放阈值
    int leak_period,          // 整数周期泄漏的周期
    int leak_mode,            // snn::LeakMode
    float beta,               // 浮点泄漏系数
    int reset_mode)           // snn::ResetMode
{
    // ---- 2) 泄漏 ----
    if (leak_mode == LEAK_INTEGER_PERIODIC) {
        if ((step + 1) % leak_period == 0) {      // 与 Python 的 (step+1) % period == 0 对齐
            v = v > 1 ? v - 1 : 0;                // 等价于 max(v - 1, 0)
        }
    } else {
        v = (int32_t)floorf((float)v * beta);     // 与 torch.floor(v.float() * beta) 对齐
    }
    volt_out = v;                                 // 记录“泄漏后、判定前”的电位
    // ---- 3) 阈值 ----
    const int32_t fire = (v >= theta) ? 1 : 0;
    // ---- 4) 重置 ----
    if (fire) {
        if (reset_mode == RESET_HARD) {
            v = 0;
        } else {
            v = v - theta;
        }
    }
    return fire;
}

// 上取整除法（用于 grid 计算）
__host__ __device__ __forceinline__ int ceil_div(int a, int b) { return (a + b - 1) / b; }

}  // namespace snn
