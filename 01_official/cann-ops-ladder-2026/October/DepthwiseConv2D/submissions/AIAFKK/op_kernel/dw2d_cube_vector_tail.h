/*!
 * \file dw2d_cube_vector_tail.h
 * \brief 矩阵核和向量核按同一规则划分末尾行带，避免两个执行单元重复写回。
 */

#ifndef DW2D_CUBE_VECTOR_TAIL_H
#define DW2D_CUBE_VECTOR_TAIL_H
#include "depthwise_conv2_d_tiling_data.h"
#include "dw2d_vec_common.h"

namespace NsDepthwiseConv2D
{
namespace CubeVectorTail
{
using namespace AscendC;
constexpr int32_t kRows = 16; // 一个 Cube M 分形。

struct Band {
    int64_t group, begin;
    uint32_t rows;
    bool whole;

    __aicore__ inline bool Owns(int64_t channel, int64_t channelCount, int64_t rowGroup) const
    {
        return channel + 1 == channelCount && rowGroup == group;
    }
};

// 两侧独立从同一任务区间恢复所有权。仅切最后通道的最后一块，整组移交时本核必须另有 Cube 工作，部分移交则保留至少一个分形。
__aicore__ inline Band Select(const DepthwiseConv2DTilingData& d, int64_t firstSubStart, int64_t lastSubEnd,
                              int64_t numChCore, int64_t rowGroups, int64_t rgChunk)
{
    if (d.n != 1 || d.stride != 1 || d.dilation != 1 || d.oh != d.h || d.ow != d.w || d.w % 16 || d.kh != d.kw ||
        (d.kh != 3 && d.kh != 5 && d.kh != 7) || d.pad != d.kh / 2 || rowGroups <= 1 || d.tileRows % kRows ||
        lastSubEnd <= 0)
        return {-1, 0, 0, false};
    int64_t endGroup = lastSubEnd * rgChunk;
    if (endGroup > rowGroups)
        endGroup = rowGroups;
    const int64_t start = (endGroup - 1) * d.tileRows;
    const int64_t end = endGroup * d.tileRows < d.oh ? endGroup * d.tileRows : d.oh;
    const int64_t tile = end - start;
    const int64_t firstGroup = (numChCore == 1 ? firstSubStart : 0) * rgChunk;
    // 跨通道时前一通道已有 Cube 工作；单通道必须另有一波，首波始终由 Cube 启动。
    const bool whole = tile > 0 && tile <= 2 * kRows && (numChCore > 1 || endGroup - 1 > firstGroup);
    if (tile % kRows || (!whole && tile < 2 * kRows))
        return {-1, 0, 0, false};
    const uint32_t rows = whole ? static_cast<uint32_t>(tile) : static_cast<uint32_t>(kRows);
    const uint64_t scratch = (2 * rows + d.kh - 1 + d.pad) * d.w * sizeof(float);
    if (scratch > DecodeUbBytes(d.tileWidth))
        return {-1, 0, 0, false};
    return {endGroup - 1, end - rows, rows, whole};
}

__aicore__ inline void LoadColumn(const DepthwiseConv2DTilingData& d, const GlobalTensor<float>& input,
                                  LocalTensor<float> panel, const LocalTensor<float>& zeros, int64_t plane,
                                  int64_t firstRow, uint32_t bandRows, uint32_t kw, event_t slot)
{
    const int32_t col = static_cast<int32_t>(kw) - d.pad;
    const uint32_t left = col < 0 ? -col : 0, right = col > 0 ? col : 0;
    const int64_t first = firstRow - d.pad, end = first + bandRows + d.kh - 1;
    const int64_t top = first < 0 ? -first : 0, bottom = end > d.h ? end - d.h : 0;
    const uint32_t rows = static_cast<uint32_t>(bandRows + d.kh - 1 - top - bottom);
    // V→MTE2 WAR：上一列在该槽的向量读已结束。上下填充与 DMA 写区按整行分隔。
    WaitFlag<HardEvent::V_MTE2>(slot);
    if (top)
        DataCopy(panel, zeros, static_cast<uint32_t>(top * d.w));
    if (bottom)
        DataCopy(panel[(top + rows) * d.w], zeros, static_cast<uint32_t>(bottom * d.w));
    DataCopyPad(panel[top * d.w], input[plane + (first + top) * d.w + right],
                DataCopyExtParams{static_cast<uint16_t>(rows), static_cast<uint32_t>(d.w - left - right) * 4U,
                                  (left + right) * 4U, 0U, 0U},
                DataCopyPadExtParams<float>{true, static_cast<uint8_t>(left), static_cast<uint8_t>(right), 0.0f});
    SetFlag<HardEvent::MTE2_V>(slot); // RAW：向量消费这一列前必须取得整带输入。
}

__aicore__ static __attribute__((noinline)) void Compute(const DepthwiseConv2DTilingData& d, int64_t c, int64_t first,
                                                         uint32_t rows, GlobalTensor<float>& x, GlobalTensor<float>& w,
                                                         GlobalTensor<float>& bias, GlobalTensor<float>& y)
{
    // 复用已交给 Cube 的权重暂存区。MTE3、S 对旧 UB 的读结束后才允许 MTE2/V 覆写。
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> local;
    const uint32_t count = rows * d.w, panelSize = (rows + d.kh - 1) * d.w;
    // Duplicate 的目的地址保持在 UB 起始处；高地址边界行从该只读模板复制。
    auto zeros = local.Alloc<float>(static_cast<uint32_t>(d.pad * d.w));
    Duplicate(zeros, 0.0f, static_cast<uint32_t>(d.pad * d.w));
    PipeBarrier<PIPE_V>(); // RAW：边界 Copy 读取零行。
    auto sum = local.Alloc<float>(count);
    auto panel = local.Alloc<float>(panelSize);
    const int64_t plane = c * d.h * d.w;
    // 单槽在 W=512 时仍能为 AIV 容纳两个完整 M 分形。
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    for (uint32_t col = 0; col < d.kw; ++col) {
        LoadColumn(d, x, panel, zeros, plane, first, rows, col, EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for (uint32_t row = 0; row < d.kh; ++row) {
            const float weight = w.GetValue((c * d.kh + row) * d.kw + col);
            if (!row && !col)
                Muls(sum, panel, weight, count);
            else
                Axpy(sum, panel[row * d.w], weight, count);
            PipeBarrier<PIPE_V>(); // RAW：下一 tap 累加到同一输出带。
        }
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    if (d.hasBias)
        Adds(sum, sum, bias.GetValue(c), count);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(y[plane + first * d.w], sum, count);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0); // WAR：归还 UB 前排空写回。
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0); // WAR：Scalar 回退也可能复用 sum。
}
}
} // namespace NsDepthwiseConv2D::CubeVectorTail
#endif
