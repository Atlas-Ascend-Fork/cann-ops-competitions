/*!
 * \file depthwise_conv2_d.h
 * \brief DepthwiseConv2D upgraded 100%-general SPATIAL_GEN AIV Vector kernel.
 *        Zero-TPipe raw UB LocalTensors + 2-slot software pipelined double-buffering +
 *        FAST GatherMask (vreducev2 @ 64-128 elems/cyc!) path for stride==1 (covers k5x5, k7x7, k15x15!),
 *        plus 100%-general VGather fallback for stride>1 / huge pad / extreme shapes!
 */

#ifndef DEPTHWISECONV2D_H
#define DEPTHWISECONV2D_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "depthwise_conv2_d_tiling_data.h"
#include "depthwise_conv2_d_tiling_key.h"
#include "depthwise_conv2_d_k1.h"
#include "depthwise_conv2_d_k3s1.h"
#include "depthwise_conv2_d_s1.h"
#include "depthwise_conv2_d_s1_1d.h"
#include "depthwise_conv2_d_s2.h"
#include "depthwise_conv2_d_tiny.h"
#include "depthwise_conv2_d_cvec.h"
#include "depthwise_conv2_d_cube_aic.h"
#include "depthwise_conv2_d_cube_img2col16.h"

namespace NsDepthwiseConv2D {

using namespace AscendC;

__aicore__ inline int32_t CeilDiv32(int32_t a, int32_t b)
{
    return (a + b - 1) / b;
}

__aicore__ inline int32_t CeilAlign32(int32_t a, int32_t align)
{
    return ((a + align - 1) / align) * align;
}

template <typename T, bool HAS_BIAS>
class DepthwiseConv2DSpatialGen {
public:
    __aicore__ inline DepthwiseConv2DSpatialGen() {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
        TilingPtr tilingData)
    {
        N_ = static_cast<int32_t>(tilingData->N);
        C_ = static_cast<int32_t>(tilingData->C);
        H_ = static_cast<int32_t>(tilingData->H);
        W_ = static_cast<int32_t>(tilingData->W);
        kH_ = static_cast<int32_t>(tilingData->kH);
        kW_ = static_cast<int32_t>(tilingData->kW);
        H_out_ = static_cast<int32_t>(tilingData->HOut);
        W_out_ = static_cast<int32_t>(tilingData->WOut);
        stride_ = static_cast<int32_t>(tilingData->stride);
        pad_ = static_cast<int32_t>(tilingData->pad);
        dilation_ = static_cast<int32_t>(tilingData->dilation);

        usedCores_ = static_cast<int32_t>(tilingData->usedCores);
        hBlocksPerPlane_ = static_cast<int32_t>(tilingData->hSplits);
        hTile_ = static_cast<int32_t>(tilingData->hOutTile);
        wTile_ = static_cast<int32_t>(tilingData->wOutTile);
        hInTileMax_ = static_cast<int32_t>(tilingData->guardCols);
        wInTileMax_ = static_cast<int32_t>(tilingData->guardStride);
        dilatedRowMode_ = static_cast<int32_t>(tilingData->cTile);
        cacheOffsets_ = static_cast<int32_t>(tilingData->bufNum);
        use2DGather_ = static_cast<int32_t>(tilingData->fullWidth);
        wbBatchMax_ = static_cast<int32_t>(tilingData->guardTail);

        if (N_ <= 0 || C_ <= 0 || H_ <= 0 || W_ <= 0 || kH_ <= 0 || kW_ <= 0 || H_out_ <= 0 || W_out_ <= 0) {
            valid_ = false;
            return;
        }
        const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
        if (blockIdx >= usedCores_) {
            valid_ = false;
            return;
        }
        const int64_t baseTasks = static_cast<int64_t>(tilingData->tasksPerCore);
        const int64_t formerNum = static_cast<int64_t>(tilingData->formerCores);
        myTasks_ = (blockIdx < formerNum) ? (baseTasks + 1) : baseTasks;
        if (myTasks_ <= 0) {
            valid_ = false;
            return;
        }
        taskStart_ = (blockIdx < formerNum)
            ? (blockIdx * (baseTasks + 1))
            : (formerNum * (baseTasks + 1) + (blockIdx - formerNum) * baseTasks);
        valid_ = true;

        const int64_t xTotal = static_cast<int64_t>(N_) * C_ * H_ * W_;
        const int64_t wTotal = static_cast<int64_t>(C_) * kH_ * kW_;
        const int64_t yTotal = static_cast<int64_t>(N_) * C_ * H_out_ * W_out_;

        xGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), static_cast<uint64_t>(xTotal));
        wGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(w), static_cast<uint64_t>(wTotal));
        if constexpr (HAS_BIAS) {
            bGM_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b), static_cast<uint64_t>(C_));
        }
        yGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), static_cast<uint64_t>(yTotal));

        constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
        constexpr int32_t blkElems = 32 / elemBytes;

        SetPadValue<T>(static_cast<T>(0));

        if (use2DGather_ == 2) {
            // Fast GatherMask (vreducev2) stride==1 path (zero VGATHER, 1.0x HBM!)
            inRowBlocks_ = CeilDiv32(W_ * elemBytes, 32);
            rowStrideBlocks_ = inRowBlocks_ + 1; // +1 trailing 32B zero block per row
            rowStrideElems_ = rowStrideBlocks_ * blkElems;
            rightPadElems_ = static_cast<uint8_t>(inRowBlocks_ * blkElems - W_);

            const int32_t maxDelta = (kW_ - 1) * dilation_ - pad_;
            const int32_t tailExtraBlks = (maxDelta > 0) ? CeilDiv32(maxDelta, blkElems) : 0;
            const uint32_t xDataElems = static_cast<uint32_t>(hInTileMax_ * rowStrideElems_);
            const uint32_t xDataBytes = xDataElems * elemBytes;
            const uint32_t xSlotBytes = 32U + xDataBytes + static_cast<uint32_t>(tailExtraBlks) * 32U;
            const uint32_t ySlotElems = static_cast<uint32_t>(hTile_ * rowStrideElems_);
            const uint32_t ySlotBytes = ySlotElems * elemBytes;
            const uint32_t accBytes = ySlotElems * 4U;
            const uint32_t maxSrcElems = xDataElems + static_cast<uint32_t>(blkElems);
            maskBytes_ = ((maxSrcElems + 255U) / 256U) * 32U;
            const uint32_t allMasksBytes = static_cast<uint32_t>(blkElems - 1) * maskBytes_;
            const uint32_t wBufBytes = static_cast<uint32_t>(CeilAlign32(wbBatchMax_ * kH_ * kW_ * elemBytes, 32));
            const uint32_t bBufBytes = HAS_BIAS ? static_cast<uint32_t>(CeilAlign32(wbBatchMax_ * 4, 32)) : 0U;

            const uint32_t x0Off = 0U;
            const uint32_t x1Off = xSlotBytes;
            const uint32_t xShiftOff = 2U * xSlotBytes;
            const uint32_t y0Off = xShiftOff + xDataBytes + 32U;
            const uint32_t y1Off = y0Off + ySlotBytes;
            const uint32_t accOff = y1Off + ySlotBytes;
            const uint32_t maskOff = accOff + accBytes;
            const uint32_t wOff = maskOff + allMasksBytes;
            const uint32_t bOff = wOff + wBufBytes;

            xBuf_[0] = LocalTensor<T>(TPosition::VECCALC, x0Off, xSlotBytes / elemBytes);
            xData_[0] = LocalTensor<T>(TPosition::VECCALC, x0Off + 32U, xDataElems);
            xBuf_[1] = LocalTensor<T>(TPosition::VECCALC, x1Off, xSlotBytes / elemBytes);
            xData_[1] = LocalTensor<T>(TPosition::VECCALC, x1Off + 32U, xDataElems);
            xShiftLocal_ = LocalTensor<T>(TPosition::VECCALC, xShiftOff, (xDataBytes + 32U) / elemBytes);
            yBuf_[0] = LocalTensor<T>(TPosition::VECCALC, y0Off, ySlotElems);
            yBuf_[1] = LocalTensor<T>(TPosition::VECCALC, y1Off, ySlotElems);
            accLocal_ = LocalTensor<float>(TPosition::VECCALC, accOff, ySlotElems);
            maskPool_ = LocalTensor<MaskT>(TPosition::VECCALC, maskOff, allMasksBytes / sizeof(MaskT));
            wLocal_ = LocalTensor<T>(TPosition::VECCALC, wOff, wBufBytes / elemBytes);
            if constexpr (HAS_BIAS) {
                bLocal_ = LocalTensor<float>(TPosition::VECCALC, bOff, bBufBytes / 4);
            }

            // Zero leading 32B block + trailing 32B blocks in BOTH xBuf_[0] and xBuf_[1] ONCE!
            Duplicate<T>(xBuf_[0], static_cast<T>(0), blkElems);
            Duplicate<T>(xBuf_[1], static_cast<T>(0), blkElems);
            Duplicate<T>(
                xData_[0][inRowBlocks_ * blkElems], static_cast<T>(0),
                static_cast<uint64_t>(blkElems), static_cast<uint8_t>(hInTileMax_),
                1, static_cast<uint8_t>(rowStrideBlocks_));
            Duplicate<T>(
                xData_[1][inRowBlocks_ * blkElems], static_cast<T>(0),
                static_cast<uint64_t>(blkElems), static_cast<uint8_t>(hInTileMax_),
                1, static_cast<uint8_t>(rowStrideBlocks_));
            if (tailExtraBlks > 0) {
                Duplicate<T>(xData_[0][xDataElems], static_cast<T>(0), tailExtraBlks * blkElems);
                Duplicate<T>(xData_[1][xDataElems], static_cast<T>(0), tailExtraBlks * blkElems);
            }

            // Prebuild all (blkElems - 1) GatherMask shift masks ONCE in Init()!
            const uint32_t maskWords = maskBytes_ / sizeof(MaskT);
            if constexpr (IsSameType<T, half>::value) {
                Duplicate<uint16_t>(maskPool_, static_cast<uint16_t>(0xFFFFU), static_cast<int32_t>((blkElems - 1) * maskWords));
            } else {
                Duplicate<uint32_t>(maskPool_, 0xFFFFFFFFU, static_cast<int32_t>((blkElems - 1) * maskWords));
            }
            SetFlag<HardEvent::V_S>(EVENT_ID3);
            WaitFlag<HardEvent::V_S>(EVENT_ID3);
            for (int32_t s = 1; s < blkElems; ++s) {
                const uint32_t offW = static_cast<uint32_t>(s - 1) * maskWords;
                if constexpr (IsSameType<T, half>::value) {
                    maskPool_.SetValue(offW, static_cast<uint16_t>(0xFFFFU << s));
                } else {
                    maskPool_.SetValue(offW, static_cast<uint32_t>(0xFFFFFFFFU << s));
                }
            }
            SetFlag<HardEvent::S_V>(EVENT_ID3);
            WaitFlag<HardEvent::S_V>(EVENT_ID3);
            return;
        }

        // Standard 100%-general VGather layout (handles stride>1, huge pad, W_out splitting, dilatedRowMode)
        wOutAlignMax_ = CeilAlign32(wTile_, blkElems);
        const int32_t inRowBlocksMax = CeilDiv32(wInTileMax_ * elemBytes, 32);
        const int32_t xRowStrideBytesMax = (inRowBlocksMax + 1) * 32;

        const uint32_t xBufBytes = static_cast<uint32_t>(hInTileMax_ * xRowStrideBytesMax);
        const uint32_t yBufBytes = static_cast<uint32_t>(hTile_ * wOutAlignMax_ * elemBytes);
        const uint32_t accBufBytes = static_cast<uint32_t>(hTile_ * wOutAlignMax_ * 4);
        const uint32_t xShiftBufBytes = static_cast<uint32_t>(hInTileMax_ * wOutAlignMax_ * elemBytes);
        const uint32_t offRows = (cacheOffsets_ != 0) ? static_cast<uint32_t>(kW_) : 1U;
        const uint32_t offBufBytes = static_cast<uint32_t>(CeilAlign32(static_cast<int32_t>(offRows) * wOutAlignMax_ * 4, 32));
        const uint32_t off2DBytes = (use2DGather_ == 1) ? static_cast<uint32_t>(hInTileMax_ * wOutAlignMax_ * 4) : 0U;
        const uint32_t wBufBytes = static_cast<uint32_t>(CeilAlign32(wbBatchMax_ * kH_ * kW_ * elemBytes, 32));
        const uint32_t bBufBytes = HAS_BIAS ? static_cast<uint32_t>(CeilAlign32(wbBatchMax_ * 4, 32)) : 0U;

        const uint32_t x0Off = 0U;
        const uint32_t x1Off = xBufBytes;
        const uint32_t y0Off = 2U * xBufBytes;
        const uint32_t y1Off = y0Off + yBufBytes;
        const uint32_t accOff = y1Off + yBufBytes;
        const uint32_t xShiftOff = accOff + accBufBytes;
        const uint32_t offRowOff = xShiftOff + xShiftBufBytes;
        const uint32_t off2DOff = offRowOff + offBufBytes;
        const uint32_t wOff = off2DOff + off2DBytes;
        const uint32_t bOff = wOff + wBufBytes;

        xBuf_[0] = LocalTensor<T>(TPosition::VECCALC, x0Off, xBufBytes / elemBytes);
        xBuf_[1] = LocalTensor<T>(TPosition::VECCALC, x1Off, xBufBytes / elemBytes);
        yBuf_[0] = LocalTensor<T>(TPosition::VECCALC, y0Off, yBufBytes / elemBytes);
        yBuf_[1] = LocalTensor<T>(TPosition::VECCALC, y1Off, yBufBytes / elemBytes);
        accLocal_ = LocalTensor<float>(TPosition::VECCALC, accOff, accBufBytes / 4);
        xShiftLocal_ = LocalTensor<T>(TPosition::VECCALC, xShiftOff, xShiftBufBytes / elemBytes);
        offsetLocal_ = LocalTensor<int32_t>(TPosition::VECCALC, offRowOff, offBufBytes / 4);
        if (use2DGather_ == 1) {
            off2DLocal_ = LocalTensor<int32_t>(TPosition::VECCALC, off2DOff, off2DBytes / 4);
        }
        wLocal_ = LocalTensor<T>(TPosition::VECCALC, wOff, wBufBytes / elemBytes);
        if constexpr (HAS_BIAS) {
            bLocal_ = LocalTensor<float>(TPosition::VECCALC, bOff, bBufBytes / 4);
        }

        if (cacheOffsets_ != 0) {
            const int32_t iwRawMin = -pad_;
            const int32_t iwRawMax = (W_out_ - 1) * stride_ + (kW_ - 1) * dilation_ - pad_;
            const int32_t iwBeg = (iwRawMin > 0) ? iwRawMin : 0;
            const int32_t iwEnd = (iwRawMax + 1 < W_) ? (iwRawMax + 1) : W_;
            const int32_t curWIn = (iwEnd > iwBeg) ? (iwEnd - iwBeg) : 0;
            if (curWIn > 0) {
                const int32_t inRowBlocks = CeilDiv32(curWIn * elemBytes, 32);
                const int32_t sentinelByteOff = inRowBlocks * 32;
                for (int32_t kw = 0; kw < kW_; ++kw) {
                    const int32_t rowBase = kw * wOutAlignMax_;
                    for (int32_t j = 0; j < W_out_; ++j) {
                        const int32_t iw = j * stride_ + kw * dilation_ - pad_;
                        offsetLocal_.SetValue(rowBase + j, (iw >= 0 && iw < W_) ? ((iw - iwBeg) * elemBytes) : sentinelByteOff);
                    }
                    for (int32_t j = W_out_; j < wOutAlignMax_; ++j) {
                        offsetLocal_.SetValue(rowBase + j, sentinelByteOff);
                    }
                }
                SetFlag<HardEvent::S_V>(EVENT_ID3);
                WaitFlag<HardEvent::S_V>(EVENT_ID3);
            }
        }
    }

    __aicore__ inline void Process()
    {
        if (!valid_) {
            return;
        }
        if (use2DGather_ == 2) {
            ProcessGatherMaskS1();
            return;
        }

        const int32_t baseH = H_out_ / hBlocksPerPlane_;
        const int32_t remH = H_out_ % hBlocksPerPlane_;

        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

        int32_t cachedCStart = -1;
        int32_t cachedCEnd = -1;
        int32_t slot = 0;

        for (int64_t t = 0; t < myTasks_; ++t) {
            const int64_t taskIdx = taskStart_ + t;
            const int64_t nc = taskIdx / hBlocksPerPlane_;
            const int32_t hb = static_cast<int32_t>(taskIdx % hBlocksPerPlane_);
            const int32_t c = static_cast<int32_t>(nc % C_);

            if (c < cachedCStart || c >= cachedCEnd) {
                EnsureChannelParams(c, cachedCStart, cachedCEnd);
            }
            const int32_t cRel = c - cachedCStart;
            float curBias = 0.0f;
            if constexpr (HAS_BIAS) {
                curBias = bLocal_.GetValue(cRel);
            }

            const int32_t ohStart = (hb < remH)
                ? (hb * (baseH + 1))
                : (remH * (baseH + 1) + (hb - remH) * baseH);
            const int32_t ohCount = (hb < remH) ? (baseH + 1) : baseH;
            const int32_t ohEnd = ohStart + ohCount;

            for (int32_t oh0 = ohStart; oh0 < ohEnd; oh0 += hTile_) {
                const int32_t curH = (oh0 + hTile_ <= ohEnd) ? hTile_ : (ohEnd - oh0);
                for (int32_t ow0 = 0; ow0 < W_out_; ow0 += wTile_) {
                    const int32_t curW = (ow0 + wTile_ <= W_out_) ? wTile_ : (W_out_ - ow0);
                    ProcessTile(nc, cRel, oh0, curH, ow0, curW, curBias, slot);
                    slot ^= 1;
                }
            }
        }

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    }

private:
    using MaskT = typename AscendC::Std::conditional<IsSameType<T, half>::value, uint16_t, uint32_t>::type;

    struct S1TileMeta {
        int64_t nc;
        int32_t c;
        int32_t oh0;
        int32_t curH;
        int32_t ihBeg;
        int32_t curHIn;
    };

    __aicore__ inline void IssueS1CopyIn(const S1TileMeta& m, int32_t slot)
    {
        constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
        const event_t ev = (slot == 0) ? EVENT_ID0 : EVENT_ID1;
        WaitFlag<HardEvent::V_MTE2>(ev);
        if (m.curHIn > 0) {
            const int64_t gmOff = (m.nc * H_ + m.ihBeg) * W_;
            if (rightPadElems_ == 0 && ((gmOff * elemBytes) % 32 == 0)) {
                DataCopyParams cp{
                    static_cast<uint16_t>(m.curHIn),
                    static_cast<uint16_t>(inRowBlocks_),
                    0U,
                    1U
                };
                DataCopy(xData_[slot], xGM_[gmOff], cp);
            } else {
                DataCopyExtParams inParams{
                    static_cast<uint16_t>(m.curHIn),
                    static_cast<uint32_t>(W_ * elemBytes),
                    0U,
                    1U,
                    0U
                };
                DataCopyPadExtParams<T> padParams{false, 0, rightPadElems_, static_cast<T>(0)};
                DataCopyPad(xData_[slot], xGM_[gmOff], inParams, padParams);
            }
        }
        SetFlag<HardEvent::MTE2_V>(ev);
    }

    __aicore__ inline void ComputeAndCopyOutS1(const S1TileMeta& m, int32_t slot, int32_t cRel)
    {
        constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
        constexpr int32_t blkElems = 32 / elemBytes;
        constexpr uint8_t srcRepStride = IsSameType<T, half>::value ? 4U : 8U;
        const UnaryRepeatParams repParams{1, 1, 8, srcRepStride};

        const event_t ev = (slot == 0) ? EVENT_ID0 : EVENT_ID1;
        const int32_t outElems = m.curH * rowStrideElems_;
        const int32_t planeElems = m.curHIn * rowStrideElems_;
        const uint32_t maskWords = maskBytes_ / sizeof(MaskT);

        float curBias = 0.0f;
        if constexpr (HAS_BIAS) {
            curBias = bLocal_.GetValue(cRel);
        }

        WaitFlag<HardEvent::MTE2_V>(ev);
        WaitFlag<HardEvent::MTE3_V>(ev);

        if (m.curHIn <= 0) {
            if constexpr (HAS_BIAS) {
                if constexpr (IsSameType<T, half>::value) {
                    Duplicate<float>(accLocal_, curBias, outElems);
                    PipeBarrier<PIPE_V>();
                    Cast(yBuf_[slot], accLocal_, RoundMode::CAST_RINT, static_cast<uint32_t>(outElems));
                } else {
                    Duplicate<float>(yBuf_[slot], curBias, outElems);
                }
            } else {
                Duplicate<T>(yBuf_[slot], static_cast<T>(0), outElems);
            }
        } else {
            Duplicate<float>(accLocal_, 0.0f, outElems);
            PipeBarrier<PIPE_V>();

            const int32_t wBase = cRel * kH_ * kW_;
            const GatherMaskParams gmParams{1, 1, 8, 0};

            for (int32_t kw = 0; kw < kW_; ++kw) {
                const int32_t delta = kw * dilation_ - pad_;
                if (delta + W_out_ - 1 < 0 || delta >= W_) {
                    continue;
                }
                const int32_t startElem = blkElems + delta; // >= 0 since pad_ <= blkElems
                const int32_t alignedStart = (startElem / blkElems) * blkElems;
                const int32_t subShift = startElem - alignedStart;

                const bool needShift = (subShift > 0);
                if (needShift) {
                    uint64_t rsvdCnt = 0;
                    const uint32_t mOff = static_cast<uint32_t>(subShift - 1) * maskWords;
                    GatherMask(
                        xShiftLocal_, xBuf_[slot][alignedStart], maskPool_[mOff], true,
                        static_cast<uint32_t>(planeElems + subShift), gmParams, rsvdCnt);
                    PipeBarrier<PIPE_V>();
                }

                SetMaskCount();
                int32_t lastMask = -1;
                // Pair symmetric kh indices (0, kH-1), (1, kH-2), ... to cut SetVectorMask calls in half!
                for (int32_t pair = 0; pair <= (kH_ - 1) / 2; ++pair) {
                    for (int32_t side = 0; side < 2; ++side) {
                        const int32_t kh = (side == 0) ? pair : (kH_ - 1 - pair);
                        if (side == 1 && kh == pair) {
                            break;
                        }
                        const int32_t base = m.oh0 + kh * dilation_ - pad_;
                        const int32_t ohBeg = (base >= 0) ? 0 : (-base);
                        int32_t ohEnd = (H_ - 1 - base < 0) ? 0 : (H_ - base);
                        if (ohEnd > m.curH) {
                            ohEnd = m.curH;
                        }
                        if (ohBeg >= ohEnd) {
                            continue;
                        }
                        const int32_t r0 = base + ohBeg - m.ihBeg;
                        const int32_t cnt = (ohEnd - ohBeg) * rowStrideElems_;
                        if (cnt != lastMask) {
                            SetVectorMask<T>(0, static_cast<uint64_t>(cnt));
                            lastMask = cnt;
                        }
                        const T wVal = wLocal_.GetValue(wBase + kh * kW_ + kw);
                        if (needShift) {
                            Axpy<float, T, false>(
                                accLocal_[ohBeg * rowStrideElems_], xShiftLocal_[r0 * rowStrideElems_],
                                wVal, 64ULL, 1, repParams);
                        } else {
                            Axpy<float, T, false>(
                                accLocal_[ohBeg * rowStrideElems_], xBuf_[slot][alignedStart + r0 * rowStrideElems_],
                                wVal, 64ULL, 1, repParams);
                        }
                        PipeBarrier<PIPE_V>();
                    }
                }
                ResetMask();
                SetMaskNorm();
            }

            if constexpr (IsSameType<T, half>::value) {
                if constexpr (HAS_BIAS) {
                    Adds(accLocal_, accLocal_, curBias, outElems);
                    PipeBarrier<PIPE_V>();
                }
                Cast(yBuf_[slot], accLocal_, RoundMode::CAST_RINT, static_cast<uint32_t>(outElems));
            } else {
                if constexpr (HAS_BIAS) {
                    Adds(yBuf_[slot], accLocal_, curBias, outElems);
                } else {
                    DataCopy(yBuf_[slot], accLocal_, static_cast<uint32_t>(outElems));
                }
            }
        }

        SetFlag<HardEvent::V_MTE2>(ev);
        SetFlag<HardEvent::V_MTE3>(ev);

        WaitFlag<HardEvent::V_MTE3>(ev);
        const int64_t gmOutOff = (m.nc * H_out_ + m.oh0) * W_out_;
        const uint32_t ubSrcStrideBlks = static_cast<uint32_t>(rowStrideBlocks_ - CeilDiv32(W_out_ * elemBytes, 32));
        if (((W_out_ * elemBytes) % 32 == 0) && ((gmOutOff * elemBytes) % 32 == 0)) {
            DataCopyParams outCp{
                static_cast<uint16_t>(m.curH),
                static_cast<uint16_t>((W_out_ * elemBytes) / 32),
                static_cast<uint16_t>(ubSrcStrideBlks),
                0U
            };
            DataCopy(yGM_[gmOutOff], yBuf_[slot], outCp);
        } else {
            DataCopyExtParams outParams{
                static_cast<uint16_t>(m.curH),
                static_cast<uint32_t>(W_out_ * elemBytes),
                ubSrcStrideBlks,
                0U,
                0U
            };
            DataCopyPad(yGM_[gmOutOff], yBuf_[slot], outParams);
        }
        SetFlag<HardEvent::MTE3_V>(ev);
    }

    __aicore__ inline void ProcessGatherMaskS1()
    {
        const int32_t baseH = H_out_ / hBlocksPerPlane_;
        const int32_t remH = H_out_ % hBlocksPerPlane_;

        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

        int32_t cachedCStart = -1;
        int32_t cachedCEnd = -1;
        // Preload first w/b batch BEFORE queuing x0/x1 so w/b NEVER stalls behind x1!
        {
            const int64_t nc0 = taskStart_ / hBlocksPerPlane_;
            const int32_t c0 = static_cast<int32_t>(nc0 % C_);
            const int32_t remPlanes = static_cast<int32_t>((myTasks_ + hBlocksPerPlane_ - 1) / hBlocksPerPlane_) + 1;
            int32_t batchCnt = (C_ - c0 < wbBatchMax_) ? (C_ - c0) : wbBatchMax_;
            if (remPlanes < batchCnt) batchCnt = remPlanes;
            if (batchCnt < 1) batchCnt = 1;
            const int32_t kHW = kH_ * kW_;
            constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
            DataCopyExtParams wCopy{1U, static_cast<uint32_t>(batchCnt * kHW * elemBytes), 0U, 0U, 0U};
            DataCopyPadExtParams<T> wPad{false, 0, 0, static_cast<T>(0)};
            DataCopyPad(wLocal_, wGM_[static_cast<int64_t>(c0) * kHW], wCopy, wPad);
            if constexpr (HAS_BIAS) {
                DataCopyExtParams bCopy{1U, static_cast<uint32_t>(batchCnt * 4), 0U, 0U, 0U};
                DataCopyPadExtParams<float> bPad{false, 0, 0, 0.0f};
                DataCopyPad(bLocal_, bGM_[static_cast<int64_t>(c0)], bCopy, bPad);
            }
            SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
            cachedCStart = c0;
            cachedCEnd = c0 + batchCnt;
        }
        bool wbWaitPending = true;

        S1TileMeta prevTile;
        bool hasPrev = false;
        int32_t prevSlot = 0;

        for (int64_t t = 0; t < myTasks_; ++t) {
            const int64_t taskIdx = taskStart_ + t;
            const int64_t nc = taskIdx / hBlocksPerPlane_;
            const int32_t hb = static_cast<int32_t>(taskIdx % hBlocksPerPlane_);
            const int32_t c = static_cast<int32_t>(nc % C_);

            const int32_t ohStart = (hb < remH)
                ? (hb * (baseH + 1))
                : (remH * (baseH + 1) + (hb - remH) * baseH);
            const int32_t ohCount = (hb < remH) ? (baseH + 1) : baseH;
            const int32_t ohEnd = ohStart + ohCount;

            for (int32_t oh0 = ohStart; oh0 < ohEnd; oh0 += hTile_) {
                const int32_t curH = (oh0 + hTile_ <= ohEnd) ? hTile_ : (ohEnd - oh0);
                S1TileMeta curTile;
                curTile.nc = nc;
                curTile.c = c;
                curTile.oh0 = oh0;
                curTile.curH = curH;
                const int32_t ihRawMin = oh0 - pad_;
                const int32_t ihRawMax = (oh0 + curH - 1) + (kH_ - 1) * dilation_ - pad_;
                curTile.ihBeg = (ihRawMin > 0) ? ihRawMin : 0;
                const int32_t ihEnd = (ihRawMax + 1 < H_) ? (ihRawMax + 1) : H_;
                curTile.curHIn = (ihEnd > curTile.ihBeg) ? (ihEnd - curTile.ihBeg) : 0;

                const int32_t curSlot = hasPrev ? (prevSlot ^ 1) : 0;
                IssueS1CopyIn(curTile, curSlot);

                if (hasPrev) {
                    if (wbWaitPending) {
                        WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
                        wbWaitPending = false;
                    }
                    if (prevTile.c < cachedCStart || prevTile.c >= cachedCEnd) {
                        EnsureChannelParams(prevTile.c, cachedCStart, cachedCEnd);
                    }
                    ComputeAndCopyOutS1(prevTile, prevSlot, prevTile.c - cachedCStart);
                }

                prevTile = curTile;
                prevSlot = curSlot;
                hasPrev = true;
            }
        }

        if (hasPrev) {
            if (wbWaitPending) {
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
                wbWaitPending = false;
            }
            if (prevTile.c < cachedCStart || prevTile.c >= cachedCEnd) {
                EnsureChannelParams(prevTile.c, cachedCStart, cachedCEnd);
            }
            ComputeAndCopyOutS1(prevTile, prevSlot, prevTile.c - cachedCStart);
        }

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    }

    __aicore__ inline void EnsureChannelParams(int32_t c, int32_t& cachedCStart, int32_t& cachedCEnd)
    {
        constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
        const int32_t kHW = kH_ * kW_;
        if (cachedCStart >= 0) {
            SetFlag<HardEvent::S_MTE2>(EVENT_ID2);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID2);
        }
        const int32_t batchCnt = (C_ - c < wbBatchMax_) ? (C_ - c) : wbBatchMax_;
        DataCopyExtParams wCopy{1U, static_cast<uint32_t>(batchCnt * kHW * elemBytes), 0U, 0U, 0U};
        DataCopyPadExtParams<T> wPad{false, 0, 0, static_cast<T>(0)};
        DataCopyPad(wLocal_, wGM_[static_cast<int64_t>(c) * kHW], wCopy, wPad);
        if constexpr (HAS_BIAS) {
            DataCopyExtParams bCopy{1U, static_cast<uint32_t>(batchCnt * 4), 0U, 0U, 0U};
            DataCopyPadExtParams<float> bPad{false, 0, 0, 0.0f};
            DataCopyPad(bLocal_, bGM_[static_cast<int64_t>(c)], bCopy, bPad);
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
        cachedCStart = c;
        cachedCEnd = c + batchCnt;
    }

    __aicore__ inline void CopyOutTile(
        int64_t nc, int32_t oh0, int32_t curH, int32_t ow0, int32_t curW, int32_t curWAlign, int32_t slot)
    {
        constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
        const event_t ev = (slot == 0) ? EVENT_ID0 : EVENT_ID1;
        WaitFlag<HardEvent::V_MTE3>(ev);

        const int64_t gmOutOffset = ((nc * H_out_ + oh0) * W_out_) + ow0;
        if (curW == W_out_ && ((W_out_ * elemBytes) % 32 == 0) && ((gmOutOffset * elemBytes) % 32 == 0)) {
            DataCopy(yGM_[gmOutOffset], yBuf_[slot], static_cast<uint32_t>(curH * curWAlign));
        } else {
            const uint32_t dstStrideBytes = (curH > 1)
                ? static_cast<uint32_t>((W_out_ - curW) * elemBytes)
                : 0U;
            DataCopyExtParams outParams{
                static_cast<uint16_t>(curH),
                static_cast<uint32_t>(curW * elemBytes),
                0U,
                dstStrideBytes,
                0U
            };
            DataCopyPad(yGM_[gmOutOffset], yBuf_[slot], outParams);
        }
        SetFlag<HardEvent::MTE3_V>(ev);
    }

    __aicore__ inline void ProcessTile(
        int64_t nc, int32_t cRel, int32_t oh0, int32_t curH, int32_t ow0, int32_t curW, float curBias, int32_t slot)
    {
        constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
        constexpr int32_t blkElems = 32 / elemBytes;
        constexpr uint8_t srcRepStride = IsSameType<T, half>::value ? 4U : 8U;
        const UnaryRepeatParams repParams{1, 1, 8, srcRepStride};

        const event_t ev = (slot == 0) ? EVENT_ID0 : EVENT_ID1;
        const int32_t curWAlign = CeilAlign32(curW, blkElems);
        const int32_t outElems = curH * curWAlign;

        const int32_t iwRawMin = ow0 * stride_ - pad_;
        const int32_t iwRawMax = (ow0 + curW - 1) * stride_ + (kW_ - 1) * dilation_ - pad_;
        const int32_t iwBeg = (iwRawMin > 0) ? iwRawMin : 0;
        const int32_t iwEnd = (iwRawMax + 1 < W_) ? (iwRawMax + 1) : W_;
        const int32_t curWIn = (iwEnd > iwBeg) ? (iwEnd - iwBeg) : 0;

        int32_t ihBeg = 0;
        int32_t curHIn = 0;
        int32_t khBeg = 0;
        int32_t khEnd = 0;
        if (dilatedRowMode_ == 0) {
            const int32_t ihRawMin = oh0 * stride_ - pad_;
            const int32_t ihRawMax = (oh0 + curH - 1) * stride_ + (kH_ - 1) * dilation_ - pad_;
            ihBeg = (ihRawMin > 0) ? ihRawMin : 0;
            const int32_t ihEnd = (ihRawMax + 1 < H_) ? (ihRawMax + 1) : H_;
            curHIn = (ihEnd > ihBeg) ? (ihEnd - ihBeg) : 0;
        } else {
            const int32_t ihBase = oh0 * stride_ - pad_;
            khBeg = (ihBase >= 0) ? 0 : CeilDiv32(-ihBase, dilation_);
            khEnd = (H_ - 1 - ihBase < 0) ? 0 : ((H_ - 1 - ihBase) / dilation_ + 1);
            if (khEnd > kH_) {
                khEnd = kH_;
            }
            curHIn = (khEnd > khBeg) ? (khEnd - khBeg) : 0;
            ihBeg = ihBase + khBeg * dilation_;
        }

        if (curHIn <= 0 || curWIn <= 0) {
            WaitFlag<HardEvent::MTE3_V>(ev);
            if constexpr (HAS_BIAS) {
                if constexpr (IsSameType<T, half>::value) {
                    Duplicate<float>(accLocal_, curBias, outElems);
                    PipeBarrier<PIPE_V>();
                    Cast(yBuf_[slot], accLocal_, RoundMode::CAST_RINT, static_cast<uint32_t>(outElems));
                } else {
                    Duplicate<float>(yBuf_[slot], curBias, outElems);
                }
            } else {
                Duplicate<T>(yBuf_[slot], static_cast<T>(0), outElems);
            }
            SetFlag<HardEvent::V_MTE3>(ev);
            CopyOutTile(nc, oh0, curH, ow0, curW, curWAlign, slot);
            return;
        }

        const int32_t inRowBlocks = CeilDiv32(curWIn * elemBytes, 32);
        const int32_t rowStrideBlocks = inRowBlocks + 1;
        const int32_t rowStrideBytes = rowStrideBlocks * 32;
        const uint8_t rightPadElems = static_cast<uint8_t>(inRowBlocks * blkElems - curWIn);

        WaitFlag<HardEvent::V_MTE2>(ev);
        {
            const int64_t gmInOffset = ((nc * H_ + ihBeg) * W_) + iwBeg;
            uint32_t srcStrideBytes = 0U;
            if (curHIn > 1) {
                srcStrideBytes = (dilatedRowMode_ == 0)
                    ? static_cast<uint32_t>((W_ - curWIn) * elemBytes)
                    : static_cast<uint32_t>((dilation_ * W_ - curWIn) * elemBytes);
            }
            DataCopyExtParams inParams{
                static_cast<uint16_t>(curHIn),
                static_cast<uint32_t>(curWIn * elemBytes),
                srcStrideBytes,
                1U,
                0U
            };
            DataCopyPadExtParams<T> padParams{false, 0, rightPadElems, static_cast<T>(0)};
            DataCopyPad(xBuf_[slot], xGM_[gmInOffset], inParams, padParams);
        }
        SetFlag<HardEvent::MTE2_V>(ev);

        WaitFlag<HardEvent::MTE2_V>(ev);
        WaitFlag<HardEvent::MTE3_V>(ev);

        LocalTensor<T>& xLocal = xBuf_[slot];
        Duplicate<T>(
            xLocal[inRowBlocks * blkElems],
            static_cast<T>(0),
            static_cast<uint64_t>(blkElems),
            static_cast<uint8_t>(curHIn),
            1,
            static_cast<uint8_t>(rowStrideBlocks));
        Duplicate<float>(accLocal_, 0.0f, outElems);
        PipeBarrier<PIPE_V>();

        const int32_t sentinelByteOff = inRowBlocks * 32;
        const int32_t wBase = cRel * kH_ * kW_;

        for (int32_t kw = 0; kw < kW_; ++kw) {
            const int32_t iwFirst = ow0 * stride_ + kw * dilation_ - pad_;
            const int32_t iwLast = (ow0 + curW - 1) * stride_ + kw * dilation_ - pad_;
            if (iwLast < 0 || iwFirst >= W_) {
                continue;
            }

            const int32_t directColOff = iwFirst - iwBeg;
            const bool useDirect = (stride_ == 1) && (iwFirst >= 0) && (iwLast < W_) &&
                                   ((directColOff % blkElems) == 0);

            if (useDirect) {
                const uint16_t curWBlks = static_cast<uint16_t>(curWAlign / blkElems);
                DataCopyParams ubCopy{
                    static_cast<uint16_t>(curHIn),
                    curWBlks,
                    static_cast<uint16_t>(rowStrideBlocks - curWBlks),
                    0U
                };
                DataCopy(xShiftLocal_, xLocal[directColOff], ubCopy);
                PipeBarrier<PIPE_V>();
            } else if (use2DGather_ == 1) {
                if (cacheOffsets_ != 0) {
                    DataCopy(off2DLocal_, offsetLocal_[kw * wOutAlignMax_], static_cast<uint32_t>(curWAlign));
                } else {
                    for (int32_t j = 0; j < curW; ++j) {
                        const int32_t iw = (ow0 + j) * stride_ + kw * dilation_ - pad_;
                        off2DLocal_.SetValue(j, (iw >= 0 && iw < W_) ? ((iw - iwBeg) * elemBytes) : sentinelByteOff);
                    }
                    for (int32_t j = curW; j < curWAlign; ++j) {
                        off2DLocal_.SetValue(j, sentinelByteOff);
                    }
                    SetFlag<HardEvent::S_V>(EVENT_ID3);
                    WaitFlag<HardEvent::S_V>(EVENT_ID3);
                }

                int32_t filled = 1;
                while (filled < curHIn) {
                    const int32_t step = (filled <= curHIn - filled) ? filled : (curHIn - filled);
                    PipeBarrier<PIPE_V>();
                    Adds<int32_t>(off2DLocal_[filled * curWAlign], off2DLocal_, filled * rowStrideBytes, step * curWAlign);
                    filled += step;
                }
                PipeBarrier<PIPE_V>();
                Gather(xShiftLocal_, xLocal, off2DLocal_.ReinterpretCast<uint32_t>(), 0U, static_cast<uint32_t>(curHIn * curWAlign));
                PipeBarrier<PIPE_V>();
                if (cacheOffsets_ == 0) {
                    SetFlag<HardEvent::V_S>(EVENT_ID3);
                    WaitFlag<HardEvent::V_S>(EVENT_ID3);
                }
            } else {
                if (cacheOffsets_ != 0) {
                    LocalTensor<uint32_t> kwOffset = offsetLocal_[kw * wOutAlignMax_].ReinterpretCast<uint32_t>();
                    for (int32_t r = 0; r < curHIn; ++r) {
                        Gather(
                            xShiftLocal_[r * curWAlign],
                            xLocal,
                            kwOffset,
                            static_cast<uint32_t>(r * rowStrideBytes),
                            static_cast<uint32_t>(curWAlign));
                    }
                    PipeBarrier<PIPE_V>();
                } else {
                    for (int32_t j = 0; j < curW; ++j) {
                        const int32_t iw = (ow0 + j) * stride_ + kw * dilation_ - pad_;
                        offsetLocal_.SetValue(j, (iw >= 0 && iw < W_) ? ((iw - iwBeg) * elemBytes) : sentinelByteOff);
                    }
                    for (int32_t j = curW; j < curWAlign; ++j) {
                        offsetLocal_.SetValue(j, sentinelByteOff);
                    }
                    SetFlag<HardEvent::S_V>(EVENT_ID3);
                    WaitFlag<HardEvent::S_V>(EVENT_ID3);

                    LocalTensor<uint32_t> rowOffU32 = offsetLocal_.ReinterpretCast<uint32_t>();
                    for (int32_t r = 0; r < curHIn; ++r) {
                        Gather(
                            xShiftLocal_[r * curWAlign],
                            xLocal,
                            rowOffU32,
                            static_cast<uint32_t>(r * rowStrideBytes),
                            static_cast<uint32_t>(curWAlign));
                    }
                    PipeBarrier<PIPE_V>();
                    SetFlag<HardEvent::V_S>(EVENT_ID3);
                    WaitFlag<HardEvent::V_S>(EVENT_ID3);
                }
            }

            SetMaskCount();
            int32_t lastMask = -1;

            if (dilatedRowMode_ == 0) {
                for (int32_t kh = 0; kh < kH_; ++kh) {
                    const int32_t base = oh0 * stride_ + kh * dilation_ - pad_;
                    const int32_t ohRelBeg = (base >= 0) ? 0 : CeilDiv32(-base, stride_);
                    int32_t ohRelEnd = (H_ - 1 - base < 0) ? 0 : ((H_ - 1 - base) / stride_ + 1);
                    if (ohRelEnd > curH) {
                        ohRelEnd = curH;
                    }
                    if (ohRelBeg >= ohRelEnd) {
                        continue;
                    }

                    const T wVal = wLocal_.GetValue(wBase + kh * kW_ + kw);

                    if (stride_ == 1) {
                        const int32_t r0 = base + ohRelBeg - ihBeg;
                        const int32_t cnt = (ohRelEnd - ohRelBeg) * curWAlign;
                        if (cnt != lastMask) {
                            SetVectorMask<T>(0, static_cast<uint64_t>(cnt));
                            lastMask = cnt;
                        }
                        Axpy<float, T, false>(accLocal_[ohRelBeg * curWAlign], xShiftLocal_[r0 * curWAlign], wVal, 64ULL, 1, repParams);
                        PipeBarrier<PIPE_V>();
                    } else {
                        if (curWAlign != lastMask) {
                            SetVectorMask<T>(0, static_cast<uint64_t>(curWAlign));
                            lastMask = curWAlign;
                        }
                        for (int32_t ohRel = ohRelBeg; ohRel < ohRelEnd; ++ohRel) {
                            const int32_t r = base + ohRel * stride_ - ihBeg;
                            Axpy<float, T, false>(accLocal_[ohRel * curWAlign], xShiftLocal_[r * curWAlign], wVal, 64ULL, 1, repParams);
                        }
                        PipeBarrier<PIPE_V>();
                    }
                }
            } else {
                SetVectorMask<T>(0, static_cast<uint64_t>(curWAlign));
                for (int32_t kh = khBeg; kh < khEnd; ++kh) {
                    const int32_t r = kh - khBeg;
                    const T wVal = wLocal_.GetValue(wBase + kh * kW_ + kw);
                    Axpy<float, T, false>(accLocal_, xShiftLocal_[r * curWAlign], wVal, 64ULL, 1, repParams);
                    PipeBarrier<PIPE_V>();
                }
            }

            ResetMask();
            SetMaskNorm();
        }

        SetFlag<HardEvent::V_MTE2>(ev);

        if constexpr (IsSameType<T, half>::value) {
            if constexpr (HAS_BIAS) {
                Adds(accLocal_, accLocal_, curBias, outElems);
                PipeBarrier<PIPE_V>();
            }
            Cast(yBuf_[slot], accLocal_, RoundMode::CAST_RINT, static_cast<uint32_t>(outElems));
        } else {
            if constexpr (HAS_BIAS) {
                Adds(yBuf_[slot], accLocal_, curBias, outElems);
            } else {
                DataCopy(yBuf_[slot], accLocal_, static_cast<uint32_t>(outElems));
            }
        }
        SetFlag<HardEvent::V_MTE3>(ev);

        CopyOutTile(nc, oh0, curH, ow0, curW, curWAlign, slot);
    }

private:
    LocalTensor<T> xBuf_[2];
    LocalTensor<T> xData_[2];
    LocalTensor<T> yBuf_[2];
    LocalTensor<float> accLocal_;
    LocalTensor<T> xShiftLocal_;
    LocalTensor<int32_t> offsetLocal_;
    LocalTensor<int32_t> off2DLocal_;
    LocalTensor<MaskT> maskPool_;
    LocalTensor<T> wLocal_;
    LocalTensor<float> bLocal_;

    GlobalTensor<T> xGM_;
    GlobalTensor<T> wGM_;
    GlobalTensor<float> bGM_;
    GlobalTensor<T> yGM_;

    int64_t myTasks_ = 0;
    int64_t taskStart_ = 0;

    int32_t N_ = 0;
    int32_t C_ = 0;
    int32_t H_ = 0;
    int32_t W_ = 0;
    int32_t kH_ = 0;
    int32_t kW_ = 0;
    int32_t H_out_ = 0;
    int32_t W_out_ = 0;
    int32_t stride_ = 1;
    int32_t pad_ = 0;
    int32_t dilation_ = 1;

    int32_t usedCores_ = 1;
    int32_t hBlocksPerPlane_ = 1;
    int32_t hTile_ = 1;
    int32_t wTile_ = 1;
    int32_t hInTileMax_ = 1;
    int32_t wInTileMax_ = 1;
    int32_t dilatedRowMode_ = 0;
    int32_t cacheOffsets_ = 0;
    int32_t use2DGather_ = 0;
    int32_t wbBatchMax_ = 1;
    int32_t wOutAlignMax_ = 8;
    int32_t inRowBlocks_ = 1;
    int32_t rowStrideBlocks_ = 2;
    int32_t rowStrideElems_ = 16;
    uint32_t maskBytes_ = 32;
    uint8_t rightPadElems_ = 0;
    bool valid_ = false;
};

} // namespace NsDepthwiseConv2D
#endif // DEPTHWISECONV2D_H
