#ifndef QUANTMATMULSIGMOIDMULQUANT_H
#define QUANTMATMULSIGMOIDMULQUANT_H

#include "kernel_operator.h"
#include "quant_matmul_sigmoid_mul_quant_tiling_data.h"
#include "quant_matmul_sigmoid_mul_quant_tiling_key.h"

namespace NsQuantMatmulSigmoidMulQuant {

using namespace AscendC;

struct QmsCoreTile {
    uint16_t row;
    uint16_t rows;
    uint16_t col;
    uint16_t cols;
    uint16_t nextRow;
    uint16_t phase;
};

struct QmsArgs {
    uint32_t m;
    uint32_t k;
    uint32_t n;
    uint32_t mPad;
    uint32_t kPad;
    uint32_t nPad;
    QmsPanel panel;
    uint32_t tx1;
    uint32_t tx2;
    uint32_t padCube;
    uint32_t usedAic;
    uint32_t mTotalCnt;
    uint32_t nTotalCnt;
    uint32_t totalBlock;
    uint32_t kParts;
    uint32_t spillWaves;
    uint32_t singleCoreK;
    uint32_t tileRows;
    uint32_t tileCols;
    uint32_t uBlk512;
    uint32_t amaxBlk512;
};

__aicore__ inline QmsArgs LoadQmsArgs(GM_ADDR tiling)
{
    const __gm__ uint64_t* p64 = reinterpret_cast<const __gm__ uint64_t*>(tiling);
    const uint64_t w0 = p64[0];
    const uint64_t w1 = p64[1];
    const uint64_t w2 = p64[2];
    const uint32_t m = static_cast<uint32_t>(w0);
    const uint32_t k = static_cast<uint32_t>(w0 >> 32U);
    const uint32_t n = static_cast<uint32_t>(w1);
    const uint32_t aux0 = static_cast<uint32_t>(w1 >> 32U);
    const uint32_t aux1 = static_cast<uint32_t>(w2);
    const uint32_t aux2 = static_cast<uint32_t>(w2 >> 32U);

    QmsArgs a;
    a.m = m;
    a.k = k;
    a.n = n;
    a.panel = static_cast<QmsPanel>(aux0 & 0x7U);
    a.tx1 = (aux0 >> 3U) & 1U;
    a.tx2 = (aux0 >> 4U) & 1U;
    a.padCube = (aux0 >> 5U) & 1U;
    a.usedAic = (aux0 >> 6U) & 0x3FU;
    a.mTotalCnt = (aux0 >> 12U) & 0x3FU;
    a.nTotalCnt = (aux0 >> 18U) & 0x3FU;
    a.kParts = (aux0 >> 24U) & 0xFU;
    a.spillWaves = ((aux0 >> 28U) & 0xFU) << 1U;
    a.singleCoreK = aux1 & 0xFFFFU;
    a.tileRows = (aux1 >> 16U) & 0xFFU;
    a.tileCols = (aux1 >> 24U) & 0xFFU;
    a.uBlk512 = aux2 & 0xFFFFU;
    a.amaxBlk512 = (aux2 >> 16U) & 0xFFFFU;
    a.kPad = (k + 31U) & ~31U;
    if (a.panel == QmsPanel::Direct) {
        a.mPad = a.mTotalCnt * a.tileRows;
        a.nPad = a.nTotalCnt * a.tileCols;
        a.totalBlock = a.mTotalCnt * a.nTotalCnt;
    } else if (a.panel == QmsPanel::General) {
        a.mPad = (m + 63U) & ~63U;
        a.nPad = (n + 63U) & ~63U;
        a.mTotalCnt = a.mPad >> 6U;
        a.nTotalCnt = a.nPad >> 6U;
        a.totalBlock = a.mTotalCnt * a.nTotalCnt;
    } else {
        a.mPad = (m + 15U) & ~15U;
        a.nPad = (n + 31U) & ~31U;
        a.totalBlock = a.mTotalCnt * a.nTotalCnt;
    }
    return a;
}

__aicore__ inline uint32_t GetRecip20(uint32_t g)
{
    if (g <= 8U) {
        if (g <= 4U) {
            return (g <= 2U) ? ((g <= 1U) ? 1048576U : 524288U) : ((g == 3U) ? 349526U : 262144U);
        }
        return (g <= 6U) ? ((g == 5U) ? 209716U : 174763U) : ((g == 7U) ? 149797U : 131072U);
    }
    if (g <= 16U) {
        if (g <= 12U) {
            return (g <= 10U) ? ((g == 9U) ? 116509U : 104858U) : ((g == 11U) ? 95326U : 87382U);
        }
        return (g <= 14U) ? ((g == 13U) ? 80660U : 74899U) : ((g == 15U) ? 69906U : 65536U);
    }
    if (g <= 20U) {
        return (g <= 18U) ? ((g == 17U) ? 61681U : 58255U) : ((g == 19U) ? 55189U : 52429U);
    }
    return (g <= 22U) ? ((g == 21U) ? 49933U : 47663U) : ((g == 23U) ? 45591U : 43691U);
}

__aicore__ inline void DivModSmall(uint32_t x, uint32_t g, uint32_t& q, uint32_t& r)
{
    if (g <= 24U && x <= 8192U) {
        q = (x * GetRecip20(g)) >> 20U;
        r = x - q * g;
    } else {
        q = x / g;
        r = x - q * g;
    }
}

__aicore__ inline void SplitFast(uint32_t count, uint32_t groups, uint32_t index, uint32_t& start, uint32_t& size)
{
    uint32_t base = 0U, extra = 0U;
    DivModSmall(count, groups, base, extra);
    start = index * base + ((index < extra) ? index : extra);
    size = base + ((index < extra) ? 1U : 0U);
}

__aicore__ inline QmsCoreTile UnpackCoreTile(const QmsArgs& td, uint32_t i)
{
    QmsCoreTile t{0U, 0U, 0U, 0U, 0U, 0U};
    const uint32_t rg = td.mTotalCnt;
    const uint32_t cg = td.nTotalCnt;
    if (td.panel == QmsPanel::RowMajorSlabs) {
        uint32_t colGrp = 0U, rowGrp = 0U;
        DivModSmall(i, rg, colGrp, rowGrp);
        uint32_t rStart = 0U, rSize = 0U, cRevStart = 0U, cRevSize = 0U;
        SplitFast((td.m + 15U) >> 4U, rg, rowGrp, rStart, rSize);
        const uint32_t nBlocks = (td.n + 31U) >> 5U;
        SplitFast(nBlocks, cg, cg - 1U - colGrp, cRevStart, cRevSize);
        const uint32_t r0 = rStart << 4U;
        const uint32_t rCnt = (rSize << 4U) < (td.m - r0) ? (rSize << 4U) : (td.m - r0);
        const uint32_t c0 = (nBlocks - cRevStart - cRevSize) << 5U;
        const uint32_t cCnt = (cRevSize << 5U) < (td.n - c0) ? (cRevSize << 5U) : (td.n - c0);
        uint32_t panels = 3U;
        if (!(td.k > 512U && td.kPad <= 800U)) {
            panels = 1U;
            uint32_t cov = td.singleCoreK;
            while (cov < td.k) {
                cov += td.singleCoreK;
                ++panels;
            }
        }
        uint32_t ph = rowGrp + colGrp;
        while (ph >= panels) {
            ph -= panels;
        }
        t.row = static_cast<uint16_t>(r0);
        t.rows = static_cast<uint16_t>(rCnt);
        t.col = static_cast<uint16_t>(c0);
        t.cols = static_cast<uint16_t>(cCnt);
        t.phase = static_cast<uint16_t>(ph);
    } else if (td.panel == QmsPanel::TransposedSlabs) {
        uint32_t colGrp = 0U, rowGrp = 0U;
        DivModSmall(i, rg, colGrp, rowGrp);
        uint32_t rStart = 0U, rSize = 0U, cStart = 0U, cSize = 0U;
        SplitFast(td.m >> 5U, rg, rowGrp, rStart, rSize);
        SplitFast(td.n >> 5U, cg, colGrp, cStart, cSize);
        const uint32_t kSlabs = td.k >> 8U;
        uint32_t ph = rowGrp + colGrp;
        while (ph >= kSlabs) {
            ph -= kSlabs;
        }
        t.row = static_cast<uint16_t>(rStart << 5U);
        t.rows = static_cast<uint16_t>(rSize << 5U);
        t.col = static_cast<uint16_t>(cStart << 5U);
        t.cols = static_cast<uint16_t>(cSize << 5U);
        t.phase = static_cast<uint16_t>(ph);
    } else if (td.panel == QmsPanel::SplitK) {
        uint32_t kp = 0U, tileIdx = 0U, tRow = 0U, tCol = 0U;
        DivModSmall(i, td.totalBlock, kp, tileIdx);
        DivModSmall(tileIdx, cg, tRow, tCol);
        uint32_t rStart = 0U, rSize = 0U;
        SplitFast(td.m >> 4U, rg, tRow, rStart, rSize);
        t.row = static_cast<uint16_t>(rStart << 4U);
        t.rows = static_cast<uint16_t>(rSize << 4U);
        t.col = static_cast<uint16_t>(tCol << 7U);
        t.cols = 128U;
        t.phase = static_cast<uint16_t>(kp);
    } else if (td.panel == QmsPanel::PairedRows) {
        uint32_t rGrp = 0U, cGrp = 0U;
        DivModSmall(i, cg, rGrp, cGrp);
        const uint32_t r0 = rGrp << 7U;
        const uint32_t nextR = r0 + (rg << 7U);
        const uint32_t rCnt = (td.m - nextR > 128U) ? 128U : (td.m - nextR);
        const uint32_t c0 = cGrp * 160U;
        const uint32_t cCnt = (td.n - c0 > 160U) ? 160U : (td.n - c0);
        t.row = static_cast<uint16_t>(r0);
        t.rows = static_cast<uint16_t>(rCnt);
        t.col = static_cast<uint16_t>(c0);
        t.cols = static_cast<uint16_t>(cCnt);
        t.nextRow = static_cast<uint16_t>(nextR);
        t.phase = static_cast<uint16_t>((rGrp + cGrp) & 1U);
    } else if (td.panel == QmsPanel::Stationary && td.tx2 != 0U) {
        uint32_t cGrp = 0U, rGrp = 0U;
        DivModSmall(i, rg, cGrp, rGrp);
        uint32_t wStart = 0U, wSize = 0U;
        SplitFast(td.n >> 7U, cg, cGrp, wStart, wSize);
        uint32_t ph = rGrp * 3U;
        while (ph >= wSize) {
            ph -= wSize;
        }
        t.row = static_cast<uint16_t>(rGrp << 6U);
        t.rows = 64U;
        t.col = static_cast<uint16_t>(wStart << 7U);
        t.cols = static_cast<uint16_t>(wSize << 7U);
        t.phase = static_cast<uint16_t>(ph);
    } else {
        uint32_t rGrp = 0U, cGrp = 0U;
        DivModSmall(i, cg, rGrp, cGrp);
        uint32_t rStart = 0U, rSize = 0U;
        SplitFast((td.m + 15U) >> 4U, rg, rGrp, rStart, rSize);
        const uint32_t r0 = rStart << 4U;
        const uint32_t rCnt = (rSize << 4U) < (td.m - r0) ? (rSize << 4U) : (td.m - r0);
        t.row = static_cast<uint16_t>(r0);
        t.rows = static_cast<uint16_t>(rCnt);
        if (td.panel == QmsPanel::Stream) {
            const uint32_t nWaves = td.n >> 7U;
            uint32_t ph = i;
            while (ph >= nWaves) {
                ph -= nWaves;
            }
            t.phase = static_cast<uint16_t>(ph);
        } else if (td.tx1 != 0U) {
            t.col = static_cast<uint16_t>(cGrp << 9U);
            t.phase = static_cast<uint16_t>(rGrp & 3U);
        } else {
            t.col = static_cast<uint16_t>(cGrp << 8U);
        }
    }
    return t;
}

__aicore__ inline void SplitUnits(uint32_t index, uint32_t groups, uint32_t blocks,
    uint32_t& start, uint32_t& count)
{
    SplitFast(blocks, groups, index, start, count);
}

__aicore__ inline uint64_t GetX2PadOffsetBytes(const QmsArgs& td)
{
    if (td.padCube == 0U) {
        return 0ULL;
    }
    return (static_cast<uint64_t>(td.mPad) * td.kPad + 511ULL) & ~511ULL;
}

__aicore__ inline uint64_t GetPOffsetBytes(const QmsArgs& td)
{
    if (td.padCube == 0U) {
        return 0ULL;
    }
    return GetX2PadOffsetBytes(td) + ((static_cast<uint64_t>(td.nPad) * td.kPad + 511ULL) & ~511ULL);
}

__aicore__ inline uint64_t GetUOffsetBytes(const QmsArgs& td)
{
    if (td.panel == QmsPanel::General) {
        const uint64_t mnGen = static_cast<uint64_t>(td.mPad) * td.nPad;
        return GetPOffsetBytes(td) + ((mnGen * sizeof(int32_t) + 511ULL) & ~511ULL);
    }
    return static_cast<uint64_t>(td.uBlk512) << 9U;
}

__aicore__ inline uint64_t GetAmaxOffsetBytes(const QmsArgs& td)
{
    if (td.panel == QmsPanel::General) {
        const uint64_t mnGen = static_cast<uint64_t>(td.mPad) * td.nPad;
        return GetUOffsetBytes(td) + ((mnGen * sizeof(uint16_t) + 511ULL) & ~511ULL);
    }
    return static_cast<uint64_t>(td.amaxBlk512) << 9U;
}

__aicore__ inline uint64_t GetInvScaleDeltaWord(uint32_t idx)
{
    if (idx < 16U) {
        if (idx < 8U) {
            if (idx < 4U) {
                return (idx < 2U) ? ((idx == 0U) ? 0x0808808080800080ULL : 0x0400000800000088ULL)
                                  : ((idx == 2U) ? 0x4000400000000444ULL : 0x0220000000000040ULL);
            } else {
                return (idx < 6U) ? ((idx == 4U) ? 0x0200220000202202ULL : 0x0001010110220022ULL)
                                  : ((idx == 6U) ? 0x0000000001000111ULL : 0x9080000000111101ULL);
            }
        } else {
            if (idx < 12U) {
                return (idx < 10U) ? ((idx == 8U) ? 0x0800080888801000ULL : 0x0440040044004440ULL)
                                   : ((idx == 10U) ? 0x4400404000404040ULL : 0x0002000000000040ULL);
            } else {
                return (idx < 14U) ? ((idx == 12U) ? 0x1102202000402204ULL : 0x0001010011111100ULL)
                                   : ((idx == 14U) ? 0x0010011000000000ULL : 0x8108000111000100ULL);
            }
        }
    } else {
        if (idx < 24U) {
            if (idx < 20U) {
                return (idx < 18U) ? ((idx == 16U) ? 0x4000404088080898ULL : 0x0000000040400404ULL)
                                   : ((idx == 18U) ? 0x0400000400000400ULL : 0x202022c000004004ULL);
            } else {
                return (idx < 22U) ? ((idx == 20U) ? 0x0001101011502002ULL : 0x0001110001111000ULL)
                                   : ((idx == 22U) ? 0x1010000001100001ULL : 0x1881803000000000ULL);
            }
        } else {
            if (idx < 28U) {
                return (idx < 26U) ? ((idx == 24U) ? 0x0440450000414440ULL : 0x4400444040504440ULL)
                                   : ((idx == 26U) ? 0x0000040400044440ULL : 0x0045206c40000000ULL);
            } else {
                return (idx < 30U) ? ((idx == 28U) ? 0x4110110000051041ULL : 0x0010010011004051ULL)
                                   : ((idx == 30U) ? 0x0000001041000100ULL : 0x0000400000000110ULL);
            }
        }
    }
}

__aicore__ inline void ComputeFastQuantParams(
    float globalMax, float& yScaleVal, float& invScaleAdj, bool& useMulQuant)
{
    yScaleVal = (globalMax > 0.0f) ? (globalMax / 127.0f) : 1.0f;
    const uint32_t f32Bits = __builtin_bit_cast(uint32_t, globalMax);
    const uint32_t mant10 = (f32Bits >> 13U) & 0x3FFU;
    const uint32_t code = static_cast<uint32_t>((GetInvScaleDeltaWord(mant10 >> 5U) >> ((mant10 & 31U) * 2U)) & 3ULL);
    if (globalMax > 0.0f && (f32Bits & 0x1FFFU) == 0U && code != 3U) {
        uint32_t invBits = __builtin_bit_cast(uint32_t, 1.0f / yScaleVal);
        if (code == 1U) {
            invBits += 1U;
        } else if (code == 2U) {
            invBits -= 1U;
        }
        invScaleAdj = __builtin_bit_cast(float, invBits);
        useMulQuant = true;
    } else {
        invScaleAdj = 1.0f;
        useMulQuant = false;
    }
}

__aicore__ inline void ComputeExactQuotient(
    const LocalTensor<float>& dstQ, const LocalTensor<float>& srcU,
    const LocalTensor<float>& tmpBuf, float yScaleVal, uint32_t cnt)
{
    const float inv0 = 1.0f / yScaleVal;
    const float negScale = -yScaleVal;
    Muls(dstQ, srcU, inv0, cnt);
    PipeBarrier<PIPE_V>();
    Muls(tmpBuf, dstQ, negScale, cnt);
    PipeBarrier<PIPE_V>();
    Add(tmpBuf, srcU, tmpBuf, cnt);
    PipeBarrier<PIPE_V>();
    Muls(tmpBuf, tmpBuf, inv0, cnt);
    PipeBarrier<PIPE_V>();
    Add(dstQ, dstQ, tmpBuf, cnt);
}

__aicore__ inline bool ReadScaleBitsCheckZero(GM_ADDR x1Scale, GM_ADDR x2Scale, uint32_t& s1Bits, uint32_t& s2Bits)
{
    s1Bits = *reinterpret_cast<__gm__ const uint32_t*>(x1Scale);
    s2Bits = *reinterpret_cast<__gm__ const uint32_t*>(x2Scale);
    return ((s1Bits & 0x7FFFFFFFU) == 0U) || ((s2Bits & 0x7FFFFFFFU) == 0U);
}

__aicore__ inline float MergedScaleFromBits(uint32_t s1Bits, uint32_t s2Bits)
{
    return __builtin_bit_cast(float, s1Bits) * __builtin_bit_cast(float, s2Bits);
}

__aicore__ inline float ReadMergedScale(GM_ADDR x1Scale, GM_ADDR x2Scale)
{
    return *reinterpret_cast<__gm__ const float*>(x1Scale) * *reinterpret_cast<__gm__ const float*>(x2Scale);
}

__aicore__ inline GM_ADDR GetRawWorkspace(GM_ADDR workspace)
{
    return GetUserWorkspace(workspace);
}

__aicore__ inline void WriteYScaleNoWait(GM_ADDR yScale, float yScaleVal, const LocalTensor<float>& ubScalar)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    (void)ubScalar;
    WriteGmByPassDCache(reinterpret_cast<__gm__ uint32_t*>(yScale), __builtin_bit_cast(uint32_t, yScaleVal));
#else
    GlobalTensor<float> yScaleGm;
    yScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(yScale));
    ubScalar.SetValue(0, yScaleVal);
    SetFlag<HardEvent::S_MTE3>(1);
    WaitFlag<HardEvent::S_MTE3>(1);
    DataCopyPad(yScaleGm, ubScalar, {1U, static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U});
#endif
}

__aicore__ inline void FinishYScaleWait()
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    DataSyncBarrier<MemDsbT::DDR>();
#endif
}

__aicore__ inline void WriteYScaleFast(GM_ADDR yScale, float yScaleVal, const LocalTensor<float>& ubScalar)
{
    WriteYScaleNoWait(yScale, yScaleVal, ubScalar);
    FinishYScaleWait();
}

__aicore__ inline float MergeHalfMax(GM_ADDR amaxAddr, const LocalTensor<half>& local,
    uint32_t aivIdx, uint32_t aivNum, const LocalTensor<int32_t>& scratch)
{
    GlobalTensor<half> partials;
    partials.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(amaxAddr));
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopyPad(partials[aivIdx], local, {1U, sizeof(half), 0U, 0U, 0U});
    CrossCoreSetFlag<0x0, PIPE_MTE3>(14);
    CrossCoreWaitFlag(14);

    LocalTensor<half> values = scratch.ReinterpretCast<half>();
    DataCopy(values, partials, (aivNum + 15U) & ~15U);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    WholeReduceMax<half>(local, values, aivNum, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    return static_cast<float>(local.GetValue(0));
}

__aicore__ inline void ReduceHalfTile(const LocalTensor<half>& result,
    const LocalTensor<half>& values, uint32_t count)
{
    const uint32_t repeats = count / 128U;
    WholeReduceMax<half>(result, values, 128, repeats, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    if (repeats > 1U) {
        PipeBarrier<PIPE_V>();
        WholeReduceMax<half>(result, result, repeats, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    }
}

__aicore__ inline void ComputeTileSigmoidMulPre(
    LocalTensor<float>& ubT1, LocalTensor<float>& ubZ, LocalTensor<half>& ubH,
    float mergedScale, uint32_t cnt)
{
    LocalTensor<half> ubNegH = ubZ.ReinterpretCast<half>();
    Muls(ubT1, ubT1, -mergedScale, cnt);
    PipeBarrier<PIPE_V>();
    Cast(ubNegH, ubT1, RoundMode::CAST_RINT, cnt);
    PipeBarrier<PIPE_V>();
    Mins(ubH, ubNegH, static_cast<half>(24.0f), cnt);
    PipeBarrier<PIPE_V>();
    Cast(ubT1, ubH, RoundMode::CAST_NONE, cnt);
    PipeBarrier<PIPE_V>();
    Exp(ubT1, ubT1, cnt);
    PipeBarrier<PIPE_V>();
    Adds(ubT1, ubT1, 1.0f, cnt);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void ComputeTileSigmoidMulPost(
    LocalTensor<float>& ubT1, LocalTensor<float>& ubT2, LocalTensor<float>& ubZ,
    LocalTensor<float>& ubOne, LocalTensor<half>& ubH, const LocalTensor<half>& dstU,
    uint32_t cnt)
{
    LocalTensor<half> ubNegH = ubZ.ReinterpretCast<half>();
    uint32_t done = 0U;
    for (; done + 16320U <= cnt; done += 16320U) {
        Div(ubT2[done], ubOne, ubT1[done], 64ULL, 255U, {1U, 0U, 1U, 8U, 0U, 8U});
    }
    const uint32_t fullReps = (cnt - done) >> 6U;
    if (fullReps > 0U) {
        Div(ubT2[done], ubOne, ubT1[done], 64ULL, static_cast<uint8_t>(fullReps), {1U, 0U, 1U, 8U, 0U, 8U});
        done += fullReps << 6U;
    }
    const uint32_t tail = cnt - done;
    if (tail > 0U) {
        Div(ubT2[done], ubOne, ubT1[done], static_cast<uint64_t>(tail), 1U, {1U, 0U, 1U, 8U, 0U, 8U});
    }
    PipeBarrier<PIPE_V>();
    Cast(ubH, ubT2, RoundMode::CAST_RINT, cnt);
    PipeBarrier<PIPE_V>();
    Mul(dstU, ubH, ubNegH, cnt);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void ComputeTileSigmoidMul(
    LocalTensor<float>& ubT1, LocalTensor<float>& ubT2, LocalTensor<float>& ubZ,
    LocalTensor<float>& ubOne, LocalTensor<half>& ubH, const LocalTensor<half>& dstU,
    float mergedScale, uint32_t cnt)
{
    ComputeTileSigmoidMulPre(ubT1, ubZ, ubH, mergedScale, cnt);
    ComputeTileSigmoidMulPost(ubT1, ubT2, ubZ, ubOne, ubH, dstU, cnt);
}

__aicore__ inline void QuantizeMulFromF32Fast(
    const LocalTensor<int8_t>& dstI8, const LocalTensor<float>& srcU,
    const LocalTensor<float>& ubAlt, const LocalTensor<half>& ubH,
    float invScaleAdj, uint32_t cnt)
{
    Muls(ubAlt, srcU, -invScaleAdj, cnt);
    PipeBarrier<PIPE_V>();
    Cast(ubH, ubAlt, RoundMode::CAST_ODD, cnt);
    PipeBarrier<PIPE_V>();
    Cast(dstI8, ubH, RoundMode::CAST_RINT, cnt);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void QuantizeMulFromF16Fast(
    const LocalTensor<int8_t>& dstI8, const LocalTensor<half>& srcUH,
    const LocalTensor<float>& ubA, const LocalTensor<float>& ubB,
    const LocalTensor<half>& ubH, float invScaleAdj, uint32_t cnt)
{
    Cast(ubA, srcUH, RoundMode::CAST_NONE, cnt);
    PipeBarrier<PIPE_V>();
    Muls(ubB, ubA, -invScaleAdj, cnt);
    PipeBarrier<PIPE_V>();
    Cast(ubH, ubB, RoundMode::CAST_ODD, cnt);
    PipeBarrier<PIPE_V>();
    Cast(dstI8, ubH, RoundMode::CAST_RINT, cnt);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void QuantizeExactFromF32(
    const LocalTensor<int8_t>& dstI8, const LocalTensor<float>& srcU,
    const LocalTensor<float>& ubZ, const LocalTensor<float>& ubTmp,
    const LocalTensor<half>& ubH, float yScaleVal, uint32_t cnt)
{
    ComputeExactQuotient(ubZ, srcU, ubTmp, -yScaleVal, cnt);
    PipeBarrier<PIPE_V>();
    Cast(ubH, ubZ, RoundMode::CAST_ODD, cnt);
    PipeBarrier<PIPE_V>();
    Cast(dstI8, ubH, RoundMode::CAST_RINT, cnt);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void QuantizeExactFromF16(
    const LocalTensor<int8_t>& dstI8, const LocalTensor<half>& srcUH,
    const LocalTensor<float>& ubA, const LocalTensor<float>& ubZ,
    const LocalTensor<float>& ubTmp, const LocalTensor<half>& ubH,
    float yScaleVal, uint32_t cnt)
{
    Cast(ubA, srcUH, RoundMode::CAST_NONE, cnt);
    PipeBarrier<PIPE_V>();
    QuantizeExactFromF32(dstI8, ubA, ubZ, ubTmp, ubH, yScaleVal, cnt);
}

__aicore__ inline void SetFullVecMask()
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    if ASCEND_IS_AIV {
        set_vector_mask(~0ULL, ~0ULL);
    }
#endif
}

__aicore__ inline void RawFastBar32(uint32_t cnt)
{
    if (cnt < 2560U) {
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void RawFastBar16(uint32_t cnt)
{
    if (cnt < 2560U) {
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void RawCastI32ToF32NoMask(const LocalTensor<float>& dst, const LocalTensor<int32_t>& src, uint32_t cnt)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    if (((cnt & 127U) == 0U) && (cnt <= 8192U)) {
        if ASCEND_IS_AIV {
            vconv_s322f32(reinterpret_cast<__ubuf__ float*>(dst.GetPhyAddr()),
                          reinterpret_cast<__ubuf__ int32_t*>(src.GetPhyAddr()),
                          static_cast<uint8_t>(cnt >> 6U), 1U, 1U, 8U, 8U);
        }
        return;
    }
#endif
    Cast(dst, src, RoundMode::CAST_NONE, cnt);
    SetFullVecMask();
}

__aicore__ inline void RawCastF16ToF32NoMask(const LocalTensor<float>& dst, const LocalTensor<half>& src, uint32_t cnt)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    if (((cnt & 127U) == 0U) && (cnt <= 8192U)) {
        if ASCEND_IS_AIV {
            vconv_f162f32(reinterpret_cast<__ubuf__ float*>(dst.GetPhyAddr()),
                          reinterpret_cast<__ubuf__ half*>(src.GetPhyAddr()),
                          static_cast<uint8_t>(cnt >> 6U), 1U, 1U, 8U, 4U);
        }
        return;
    }
#endif
    Cast(dst, src, RoundMode::CAST_NONE, cnt);
    SetFullVecMask();
}

__aicore__ inline void RawAbsF16NoMask(const LocalTensor<half>& dst, const LocalTensor<half>& src, uint32_t cnt)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    if (((cnt & 127U) == 0U) && (cnt <= 8192U)) {
        if ASCEND_IS_AIV {
            vabs(reinterpret_cast<__ubuf__ half*>(dst.GetPhyAddr()),
                 reinterpret_cast<__ubuf__ half*>(src.GetPhyAddr()),
                 static_cast<uint8_t>(cnt >> 7U), 1U, 1U, 8U, 8U);
        }
        return;
    }
#endif
    Abs(dst, src, cnt);
    SetFullVecMask();
}

__aicore__ inline float MergeHalfMax64BOverlapCast(GM_ADDR amaxAddr, const LocalTensor<half>& local,
    uint32_t aivIdx, uint32_t aivNum, const LocalTensor<int32_t>& scratch,
    const LocalTensor<float>& dstF32, const LocalTensor<half>& srcF16, uint32_t cnt)
{
    GlobalTensor<half> partials;
    partials.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(amaxAddr));
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(partials[static_cast<uint64_t>(aivIdx) * 32ULL], local, 32U);
    CrossCoreSetFlag<0x0, PIPE_MTE3>(14);
    SetFullVecMask();
    RawCastF16ToF32NoMask(dstF32, srcF16, cnt);
    CrossCoreWaitFlag(14);

    LocalTensor<half> values = scratch.ReinterpretCast<half>();
    const uint32_t readElems = aivNum * 32U;
    const uint32_t cnt128 = (readElems + 127U) & ~127U;
    DataCopy(values, partials, readElems);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    if (readElems < cnt128) {
        Duplicate(values[readElems], static_cast<half>(0.0f), cnt128 - readElems);
        PipeBarrier<PIPE_V>();
    }
    ReduceHalfTile(local, values, cnt128);
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    return static_cast<float>(local.GetValue(0));
}

__aicore__ inline float MergeHalfMaxOverlapCast(GM_ADDR amaxAddr, const LocalTensor<half>& local,
    uint32_t aivIdx, uint32_t aivNum, const LocalTensor<int32_t>& scratch,
    const LocalTensor<float>& dstF32, const LocalTensor<half>& srcF16, uint32_t cnt)
{
    GlobalTensor<half> partials;
    partials.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(amaxAddr));
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopyPad(partials[aivIdx], local, {1U, sizeof(half), 0U, 0U, 0U});
    CrossCoreSetFlag<0x0, PIPE_MTE3>(14);
    if (cnt > 0U) {
        SetFullVecMask();
        RawCastF16ToF32NoMask(dstF32, srcF16, cnt);
    }
    CrossCoreWaitFlag(14);

    LocalTensor<half> values = scratch.ReinterpretCast<half>();
    DataCopy(values, partials, (aivNum + 15U) & ~15U);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    WholeReduceMax<half>(local, values, aivNum, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    return static_cast<float>(local.GetValue(0));
}

__aicore__ inline void RawAbsMaxF16Fold2048(
    const LocalTensor<half>& accMaxH, const LocalTensor<half>& tmpH,
    const LocalTensor<half>& srcU)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    if ASCEND_IS_AIV {
        __ubuf__ half* h = reinterpret_cast<__ubuf__ half*>(tmpH.GetPhyAddr());
        __ubuf__ half* u = reinterpret_cast<__ubuf__ half*>(srcU.GetPhyAddr());
        __ubuf__ half* acc = reinterpret_cast<__ubuf__ half*>(accMaxH.GetPhyAddr());
        vabs(h, u, 32U, 1U, 1U, 8U, 8U);
        vmax(acc, acc, h, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();
        vmax(acc, acc, h + 2048U, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
    }
    return;
#else
    Abs(tmpH, srcU, 4096U);
    PipeBarrier<PIPE_V>();
    Max(accMaxH, accMaxH, tmpH[0U], 2048U);
    PipeBarrier<PIPE_V>();
    Max(accMaxH, accMaxH, tmpH[2048U], 2048U);
    SetFullVecMask();
#endif
}

__aicore__ inline void ComputeTileSigmoidMulPreRaw(
    LocalTensor<float>& ubT1, LocalTensor<float>& ubZ, LocalTensor<half>& ubH,
    float mergedScale, uint32_t cnt)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    if (((cnt & 127U) == 0U) && (cnt <= 8192U)) {
        if ASCEND_IS_AIV {
            const uint8_t rep64 = static_cast<uint8_t>(cnt >> 6U);
            const uint8_t rep128 = static_cast<uint8_t>(cnt >> 7U);
            __ubuf__ float* t1 = reinterpret_cast<__ubuf__ float*>(ubT1.GetPhyAddr());
            __ubuf__ half* negH = reinterpret_cast<__ubuf__ half*>(ubZ.GetPhyAddr());
            __ubuf__ half* h = reinterpret_cast<__ubuf__ half*>(ubH.GetPhyAddr());
            vmuls(t1, t1, -mergedScale, rep64, 1U, 1U, 8U, 8U);
            RawFastBar32(cnt);
            vconv_f322f16r(negH, t1, rep64, 1U, 1U, 4U, 8U);
            RawFastBar32(cnt);
            vmins(h, negH, static_cast<half>(24.0f), rep128, 1U, 1U, 8U, 8U);
            RawFastBar16(cnt);
            vconv_f162f32(t1, h, rep64, 1U, 1U, 8U, 4U);
            PipeBarrier<PIPE_V>();
            vexp(t1, t1, rep64, 1U, 1U, 8U, 8U);
            PipeBarrier<PIPE_V>();
            vadds(t1, t1, 1.0f, rep64, 1U, 1U, 8U, 8U);
            PipeBarrier<PIPE_V>();
        }
        return;
    }
#endif
    ComputeTileSigmoidMulPre(ubT1, ubZ, ubH, mergedScale, cnt);
    SetFullVecMask();
}

__aicore__ inline void ComputeTileSigmoidMulPostRaw(
    LocalTensor<float>& ubT1, LocalTensor<float>& ubT2, LocalTensor<float>& ubZ,
    LocalTensor<float>& ubOne, LocalTensor<half>& ubH, const LocalTensor<half>& dstU,
    uint32_t cnt)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    if (((cnt & 127U) == 0U) && (cnt <= 8192U)) {
        if ASCEND_IS_AIV {
            const uint8_t rep64 = static_cast<uint8_t>(cnt >> 6U);
            const uint8_t rep128 = static_cast<uint8_t>(cnt >> 7U);
            __ubuf__ float* t1 = reinterpret_cast<__ubuf__ float*>(ubT1.GetPhyAddr());
            __ubuf__ float* t2 = reinterpret_cast<__ubuf__ float*>(ubT2.GetPhyAddr());
            __ubuf__ float* one = reinterpret_cast<__ubuf__ float*>(ubOne.GetPhyAddr());
            __ubuf__ half* negH = reinterpret_cast<__ubuf__ half*>(ubZ.GetPhyAddr());
            __ubuf__ half* h = reinterpret_cast<__ubuf__ half*>(ubH.GetPhyAddr());
            __ubuf__ half* u = reinterpret_cast<__ubuf__ half*>(dstU.GetPhyAddr());
            vdiv(t2, one, t1, rep64, 1U, 0U, 1U, 8U, 0U, 8U);
            PipeBarrier<PIPE_V>();
            vconv_f322f16r(h, t2, rep64, 1U, 1U, 4U, 8U);
            RawFastBar32(cnt);
            vmul(u, h, negH, rep128, 1U, 1U, 1U, 8U, 8U, 8U);
            RawFastBar16(cnt);
        }
        return;
    }
#endif
    ComputeTileSigmoidMulPost(ubT1, ubT2, ubZ, ubOne, ubH, dstU, cnt);
    SetFullVecMask();
}

__aicore__ inline void ComputeTileSigmoidMulPreRawPP4096(
    LocalTensor<float>& ubT1, LocalTensor<float>& ubT2, LocalTensor<float>& ubZ, LocalTensor<half>& ubH,
    float mergedScale)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    if ASCEND_IS_AIV {
        __ubuf__ float* t1 = reinterpret_cast<__ubuf__ float*>(ubT1.GetPhyAddr());
        __ubuf__ float* t2 = reinterpret_cast<__ubuf__ float*>(ubT2.GetPhyAddr());
        __ubuf__ half* negH = reinterpret_cast<__ubuf__ half*>(ubZ.GetPhyAddr());
        __ubuf__ half* h = reinterpret_cast<__ubuf__ half*>(ubH.GetPhyAddr());
        vmuls(t1, t1, -mergedScale, 64U, 1U, 1U, 8U, 8U);
        vconv_f322f16r(negH, t1, 64U, 1U, 1U, 4U, 8U);
        vmins(h, negH, static_cast<half>(24.0f), 32U, 1U, 1U, 8U, 8U);
        vconv_f162f32(t1, h, 64U, 1U, 1U, 8U, 4U);
        vexp(t2, t1, 32U, 1U, 1U, 8U, 8U);
        vexp(t2 + 2048U, t1 + 2048U, 32U, 1U, 1U, 8U, 8U);
        vadds(t1, t2, 1.0f, 32U, 1U, 1U, 8U, 8U);
        vadds(t1 + 2048U, t2 + 2048U, 1.0f, 32U, 1U, 1U, 8U, 8U);
    }
    return;
#endif
    ComputeTileSigmoidMulPre(ubT1, ubZ, ubH, mergedScale, 4096U);
    SetFullVecMask();
}

__aicore__ inline void ComputeTileSigmoidMulPostRawPP4096(
    LocalTensor<float>& ubT1, LocalTensor<float>& ubT2, LocalTensor<float>& ubZ,
    LocalTensor<float>& ubOne, LocalTensor<half>& ubH, const LocalTensor<half>& dstU)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    if ASCEND_IS_AIV {
        __ubuf__ float* t1 = reinterpret_cast<__ubuf__ float*>(ubT1.GetPhyAddr());
        __ubuf__ float* t2 = reinterpret_cast<__ubuf__ float*>(ubT2.GetPhyAddr());
        __ubuf__ float* one = reinterpret_cast<__ubuf__ float*>(ubOne.GetPhyAddr());
        __ubuf__ half* negH = reinterpret_cast<__ubuf__ half*>(ubZ.GetPhyAddr());
        __ubuf__ half* h = reinterpret_cast<__ubuf__ half*>(ubH.GetPhyAddr());
        __ubuf__ half* u = reinterpret_cast<__ubuf__ half*>(dstU.GetPhyAddr());
        vdiv(t2, one, t1, 32U, 1U, 0U, 1U, 8U, 0U, 8U);
        vdiv(t2 + 2048U, one, t1 + 2048U, 32U, 1U, 0U, 1U, 8U, 0U, 8U);
        vconv_f322f16r(h, t2, 32U, 1U, 1U, 4U, 8U);
        vconv_f322f16r(h + 2048U, t2 + 2048U, 32U, 1U, 1U, 4U, 8U);
        vmul(u, h, negH, 32U, 1U, 1U, 1U, 8U, 8U, 8U);
    }
    return;
#endif
    ComputeTileSigmoidMulPost(ubT1, ubT2, ubZ, ubOne, ubH, dstU, 4096U);
    SetFullVecMask();
}

__aicore__ inline void ComputeTileSigmoidMulPreRawPP(
    LocalTensor<float>& ubT1, LocalTensor<float>& ubT2, LocalTensor<float>& ubZ, LocalTensor<half>& ubH,
    float mergedScale, uint32_t cnt)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    if (((cnt & 127U) == 0U) && (cnt >= 2048U) && (cnt <= 8192U)) {
        if ASCEND_IS_AIV {
            const uint8_t rep64 = static_cast<uint8_t>(cnt >> 6U);
            const uint8_t rep128 = static_cast<uint8_t>(cnt >> 7U);
            const uint8_t repA = rep128;
            const uint8_t repB = static_cast<uint8_t>(rep64 - repA);
            const uint32_t offB = static_cast<uint32_t>(repA) << 6U;
            __ubuf__ float* t1 = reinterpret_cast<__ubuf__ float*>(ubT1.GetPhyAddr());
            __ubuf__ float* t2 = reinterpret_cast<__ubuf__ float*>(ubT2.GetPhyAddr());
            __ubuf__ half* negH = reinterpret_cast<__ubuf__ half*>(ubZ.GetPhyAddr());
            __ubuf__ half* h = reinterpret_cast<__ubuf__ half*>(ubH.GetPhyAddr());
            vmuls(t1, t1, -mergedScale, rep64, 1U, 1U, 8U, 8U);
            vconv_f322f16r(negH, t1, rep64, 1U, 1U, 4U, 8U);
            vmins(h, negH, static_cast<half>(24.0f), rep128, 1U, 1U, 8U, 8U);
            if (cnt < 3072U) {
                PipeBarrier<PIPE_V>();
            }
            vconv_f162f32(t1, h, rep64, 1U, 1U, 8U, 4U);
            vexp(t2, t1, repA, 1U, 1U, 8U, 8U);
            vexp(t2 + offB, t1 + offB, repB, 1U, 1U, 8U, 8U);
            vadds(t1, t2, 1.0f, repA, 1U, 1U, 8U, 8U);
            vadds(t1 + offB, t2 + offB, 1.0f, repB, 1U, 1U, 8U, 8U);
        }
        return;
    }
#endif
    ComputeTileSigmoidMulPreRaw(ubT1, ubZ, ubH, mergedScale, cnt);
}

__aicore__ inline void ComputeTileSigmoidMulPostRawPP(
    LocalTensor<float>& ubT1, LocalTensor<float>& ubT2, LocalTensor<float>& ubZ,
    LocalTensor<float>& ubOne, LocalTensor<half>& ubH, const LocalTensor<half>& dstU,
    uint32_t cnt)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    if (((cnt & 127U) == 0U) && (cnt >= 2048U) && (cnt <= 8192U)) {
        if ASCEND_IS_AIV {
            const uint8_t rep64 = static_cast<uint8_t>(cnt >> 6U);
            const uint8_t rep128 = static_cast<uint8_t>(cnt >> 7U);
            const uint8_t repA = rep128;
            const uint8_t repB = static_cast<uint8_t>(rep64 - repA);
            const uint32_t offB = static_cast<uint32_t>(repA) << 6U;
            __ubuf__ float* t1 = reinterpret_cast<__ubuf__ float*>(ubT1.GetPhyAddr());
            __ubuf__ float* t2 = reinterpret_cast<__ubuf__ float*>(ubT2.GetPhyAddr());
            __ubuf__ float* one = reinterpret_cast<__ubuf__ float*>(ubOne.GetPhyAddr());
            __ubuf__ half* negH = reinterpret_cast<__ubuf__ half*>(ubZ.GetPhyAddr());
            __ubuf__ half* h = reinterpret_cast<__ubuf__ half*>(ubH.GetPhyAddr());
            __ubuf__ half* u = reinterpret_cast<__ubuf__ half*>(dstU.GetPhyAddr());
            vdiv(t2, one, t1, repA, 1U, 0U, 1U, 8U, 0U, 8U);
            vdiv(t2 + offB, one, t1 + offB, repB, 1U, 0U, 1U, 8U, 0U, 8U);
            vconv_f322f16r(h, t2, repA, 1U, 1U, 4U, 8U);
            vconv_f322f16r(h + offB, t2 + offB, repB, 1U, 1U, 4U, 8U);
            vmul(u, h, negH, rep128, 1U, 1U, 1U, 8U, 8U, 8U);
            if (cnt < 3072U) {
                PipeBarrier<PIPE_V>();
            }
        }
        return;
    }
#endif
    ComputeTileSigmoidMulPostRaw(ubT1, ubT2, ubZ, ubOne, ubH, dstU, cnt);
}

__aicore__ inline void ComputeTileSigmoidMulPreRawOop(
    LocalTensor<float>& ubT1, LocalTensor<float>& ubT2, LocalTensor<float>& ubZ, LocalTensor<half>& ubH,
    float mergedScale, uint32_t cnt)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    if (((cnt & 127U) == 0U) && (cnt <= 8192U)) {
        if ASCEND_IS_AIV {
            const uint8_t rep64 = static_cast<uint8_t>(cnt >> 6U);
            const uint8_t rep128 = static_cast<uint8_t>(cnt >> 7U);
            __ubuf__ float* t1 = reinterpret_cast<__ubuf__ float*>(ubT1.GetPhyAddr());
            __ubuf__ float* t2 = reinterpret_cast<__ubuf__ float*>(ubT2.GetPhyAddr());
            __ubuf__ half* negH = reinterpret_cast<__ubuf__ half*>(ubZ.GetPhyAddr());
            __ubuf__ half* h = reinterpret_cast<__ubuf__ half*>(ubH.GetPhyAddr());
            vmuls(t2, t1, -mergedScale, rep64, 1U, 1U, 8U, 8U);
            RawFastBar32(cnt);
            vconv_f322f16r(negH, t2, rep64, 1U, 1U, 4U, 8U);
            RawFastBar32(cnt);
            vmins(h, negH, static_cast<half>(24.0f), rep128, 1U, 1U, 8U, 8U);
            RawFastBar16(cnt);
            vconv_f162f32(t1, h, rep64, 1U, 1U, 8U, 4U);
            RawFastBar32(cnt);
            vexp(t2, t1, rep64, 1U, 1U, 8U, 8U);
            PipeBarrier<PIPE_V>();
            vadds(t1, t2, 1.0f, rep64, 1U, 1U, 8U, 8U);
            RawFastBar32(cnt);
        }
        return;
    }
#endif
    ComputeTileSigmoidMulPre(ubT1, ubZ, ubH, mergedScale, cnt);
    SetFullVecMask();
}

__aicore__ inline void RawAbsMaxF16NoMask(
    const LocalTensor<half>& accMaxH, const LocalTensor<half>& tmpH,
    const LocalTensor<half>& srcU, uint32_t cnt)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    if (((cnt & 127U) == 0U) && (cnt <= 8192U)) {
        if ASCEND_IS_AIV {
            const uint8_t rep128 = static_cast<uint8_t>(cnt >> 7U);
            __ubuf__ half* h = reinterpret_cast<__ubuf__ half*>(tmpH.GetPhyAddr());
            __ubuf__ half* u = reinterpret_cast<__ubuf__ half*>(srcU.GetPhyAddr());
            __ubuf__ half* acc = reinterpret_cast<__ubuf__ half*>(accMaxH.GetPhyAddr());
            vabs(h, u, rep128, 1U, 1U, 8U, 8U);
            RawFastBar16(cnt);
            vmax(acc, acc, h, rep128, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        return;
    }
#endif
    Abs(tmpH, srcU, cnt);
    PipeBarrier<PIPE_V>();
    Max(accMaxH, accMaxH, tmpH, cnt);
    SetFullVecMask();
}

__aicore__ inline void QuantizeMulFromF16Raw(
    const LocalTensor<int8_t>& dstI8, const LocalTensor<half>& srcUH,
    const LocalTensor<float>& ubA, const LocalTensor<float>& ubB,
    const LocalTensor<half>& ubH, float invScaleAdj, uint32_t cnt)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    if (((cnt & 127U) == 0U) && (cnt <= 8192U)) {
        if ASCEND_IS_AIV {
            const float effInv = -invScaleAdj;
            const uint8_t rep64 = static_cast<uint8_t>(cnt >> 6U);
            const uint8_t rep128 = static_cast<uint8_t>(cnt >> 7U);
            __ubuf__ half* u = reinterpret_cast<__ubuf__ half*>(srcUH.GetPhyAddr());
            __ubuf__ float* a = reinterpret_cast<__ubuf__ float*>(ubA.GetPhyAddr());
            __ubuf__ float* b = reinterpret_cast<__ubuf__ float*>(ubB.GetPhyAddr());
            __ubuf__ half* h = reinterpret_cast<__ubuf__ half*>(ubH.GetPhyAddr());
            __ubuf__ int8_t* d = reinterpret_cast<__ubuf__ int8_t*>(dstI8.GetPhyAddr());
            vconv_f162f32(a, u, rep64, 1U, 1U, 8U, 4U);
            RawFastBar32(cnt);
            vmuls(b, a, static_cast<float>(effInv), rep64, 1U, 1U, 8U, 8U);
            RawFastBar32(cnt);
            vconv_f322f16o(h, b, rep64, 1U, 1U, 4U, 8U);
            RawFastBar32(cnt);
            vconv_f162s8r(d, h, rep128, 1U, 1U, 4U, 8U);
            if (cnt < 3072U) {
                PipeBarrier<PIPE_V>();
            }
        }
        return;
    }
#endif
    QuantizeMulFromF16Fast(dstI8, srcUH, ubA, ubB, ubH, invScaleAdj, cnt);
    SetFullVecMask();
}

__aicore__ inline void QuantizeMulFromF32Raw(
    const LocalTensor<int8_t>& dstI8, const LocalTensor<float>& srcU,
    const LocalTensor<float>& ubAlt, const LocalTensor<half>& ubH,
    float invScaleAdj, uint32_t cnt)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    if (((cnt & 127U) == 0U) && (cnt <= 8192U)) {
        if ASCEND_IS_AIV {
            const float effInv = -invScaleAdj;
            const uint8_t rep64 = static_cast<uint8_t>(cnt >> 6U);
            const uint8_t rep128 = static_cast<uint8_t>(cnt >> 7U);
            __ubuf__ float* s = reinterpret_cast<__ubuf__ float*>(srcU.GetPhyAddr());
            __ubuf__ float* b = reinterpret_cast<__ubuf__ float*>(ubAlt.GetPhyAddr());
            __ubuf__ half* h = reinterpret_cast<__ubuf__ half*>(ubH.GetPhyAddr());
            __ubuf__ int8_t* d = reinterpret_cast<__ubuf__ int8_t*>(dstI8.GetPhyAddr());
            vmuls(b, s, static_cast<float>(effInv), rep64, 1U, 1U, 8U, 8U);
            RawFastBar32(cnt);
            vconv_f322f16o(h, b, rep64, 1U, 1U, 4U, 8U);
            RawFastBar32(cnt);
            vconv_f162s8r(d, h, rep128, 1U, 1U, 4U, 8U);
            if (cnt < 3072U) {
                PipeBarrier<PIPE_V>();
            }
        }
        return;
    }
#endif
    QuantizeMulFromF32Fast(dstI8, srcU, ubAlt, ubH, invScaleAdj, cnt);
    SetFullVecMask();
}

__aicore__ inline void SyncAllAivToAllAic_Aiv()
{
    PipeBarrier<PIPE_ALL>();
    SyncAll<true>();
    CrossCoreSetFlag<0x2, PIPE_MTE3>(10);
}

__aicore__ inline void SyncAllAivToAllAic_Aic()
{
    CrossCoreWaitFlag(10);
    CrossCoreSetFlag<0x0, PIPE_MTE3>(15);
    CrossCoreWaitFlag(15);
}

__aicore__ inline void SyncAllAicToAllAiv_Aic()
{
    CrossCoreSetFlag<0x0, PIPE_FIX>(6);
    CrossCoreWaitFlag(6);
    CrossCoreSetFlag<0x2, PIPE_MTE3>(7);
}

__aicore__ inline void SyncAllAicToAllAiv_Aiv()
{
    CrossCoreWaitFlag(7);
}

__aicore__ inline void PadMatrixToL2Aiv(
    GM_ADDR src, GM_ADDR dst, uint32_t R, uint32_t C, uint32_t RPad, uint32_t CPad,
    uint32_t aivIdx, uint32_t aivNum)
{
    GlobalTensor<int8_t> srcGm, dstGm;
    srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(src));
    dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(dst));

    LocalTensor<int32_t> ubZeroI32(TPosition::VECCALC, 0U, 1024U);
    LocalTensor<int8_t> ubZeroI8(TPosition::VECCALC, 0U, 4096U);
    LocalTensor<int8_t> ubBuf[2] = {
        LocalTensor<int8_t>(TPosition::VECCALC, 4096U, 32768U),
        LocalTensor<int8_t>(TPosition::VECCALC, 37376U, 32768U)
    };

    if (RPad > R && (R + aivIdx) < RPad) {
        Duplicate(ubZeroI32, 0, CPad >> 2U);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        for (uint32_t r = R + aivIdx; r < RPad; r += aivNum) {
            DataCopy(dstGm[static_cast<uint64_t>(r) * CPad], ubZeroI8, CPad);
        }
        SetFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(0);
    }

    const uint32_t perAiv = R / aivNum;
    const uint32_t rem = R % aivNum;
    const uint32_t myR0 = aivIdx * perAiv + (aivIdx < rem ? aivIdx : rem);
    const uint32_t myRows = perAiv + (aivIdx < rem ? 1U : 0U);
    if (myRows == 0U) {
        return;
    }
    const uint32_t maxBatch = 32768U / CPad;
    const uint32_t C32 = (C + 31U) & ~31U;
    const uint8_t rPadBytes = static_cast<uint8_t>(C32 - C);
    const uint32_t extraGapBlk = (CPad - C32) >> 5U;
    const DataCopyPadExtParams<int8_t> padP{rPadBytes > 0U, 0U, rPadBytes, 0};

    if (extraGapBlk > 0U) {
        LocalTensor<int32_t> ubBuf0I32(TPosition::VECCALC, 4096U, 8192U);
        LocalTensor<int32_t> ubBuf1I32(TPosition::VECCALC, 37376U, 8192U);
        Duplicate(ubBuf0I32, 0, 8192U);
        Duplicate(ubBuf1I32, 0, 8192U);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::V_MTE2>(0);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
    }

    uint32_t b = 0U;
    SetFlag<HardEvent::MTE3_MTE2>(0);
    SetFlag<HardEvent::MTE3_MTE2>(1);
    for (uint32_t rOff = 0U; rOff < myRows; rOff += maxBatch) {
        const uint32_t bRows = (myRows - rOff > maxBatch) ? maxBatch : (myRows - rOff);
        const uint32_t rCur = myR0 + rOff;
        WaitFlag<HardEvent::MTE3_MTE2>(b);
        if (C == CPad) {
            DataCopy(ubBuf[b], srcGm[static_cast<uint64_t>(rCur) * C], bRows * CPad);
        } else if (C == C32) {
            DataCopy(ubBuf[b], srcGm[static_cast<uint64_t>(rCur) * C],
                {static_cast<uint16_t>(bRows), static_cast<uint16_t>(C32 >> 5U), 0U, static_cast<uint16_t>(extraGapBlk)});
        } else {
            DataCopyPad(ubBuf[b], srcGm[static_cast<uint64_t>(rCur) * C],
                {static_cast<uint16_t>(bRows), C, 0U, extraGapBlk, 0U}, padP);
        }
        SetFlag<HardEvent::MTE2_MTE3>(b);
        WaitFlag<HardEvent::MTE2_MTE3>(b);
        DataCopy(dstGm[static_cast<uint64_t>(rCur) * CPad], ubBuf[b], bRows * CPad);
        SetFlag<HardEvent::MTE3_MTE2>(b);
        b ^= 1U;
    }
    WaitFlag<HardEvent::MTE3_MTE2>(0);
    WaitFlag<HardEvent::MTE3_MTE2>(1);
}

__aicore__ inline void PadTwoMatricesToL2Aiv(
    GM_ADDR src1, GM_ADDR dst1, uint32_t R1, uint32_t C1, uint32_t CPad1,
    GM_ADDR src2, GM_ADDR dst2, uint32_t R2, uint32_t C2, uint32_t CPad2,
    uint32_t aivIdx, uint32_t aivNum)
{
    GlobalTensor<int8_t> s1Gm, d1Gm, s2Gm, d2Gm;
    s1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(src1));
    d1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(dst1));
    s2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(src2));
    d2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(dst2));

    LocalTensor<int8_t> ubBuf[2] = {
        LocalTensor<int8_t>(TPosition::VECCALC, 0U, 32768U),
        LocalTensor<int8_t>(TPosition::VECCALC, 33280U, 32768U)
    };

    const uint32_t per1 = R1 / aivNum;
    const uint32_t rem1 = R1 % aivNum;
    const uint32_t r0_1 = aivIdx * per1 + (aivIdx < rem1 ? aivIdx : rem1);
    const uint32_t rows1 = per1 + (aivIdx < rem1 ? 1U : 0U);

    const uint32_t per2 = R2 / aivNum;
    const uint32_t rem2 = R2 % aivNum;
    const uint32_t r0_2 = aivIdx * per2 + (aivIdx < rem2 ? aivIdx : rem2);
    const uint32_t rows2 = per2 + (aivIdx < rem2 ? 1U : 0U);

    const uint32_t C32_1 = (C1 + 31U) & ~31U;
    const uint32_t C32_2 = (C2 + 31U) & ~31U;
    const uint8_t rPad1 = static_cast<uint8_t>(C32_1 - C1);
    const uint8_t rPad2 = static_cast<uint8_t>(C32_2 - C2);
    const DataCopyPadExtParams<int8_t> padP1{rPad1 > 0U, 0U, rPad1, 0};
    const DataCopyPadExtParams<int8_t> padP2{rPad2 > 0U, 0U, rPad2, 0};

    if (C32_1 == CPad1 && C32_2 == CPad2 && rows1 * CPad1 <= 32768U && rows2 * CPad2 <= 32768U) {
        if (rows1 > 0U) {
            if (C1 == CPad1) {
                DataCopy(ubBuf[0], s1Gm[static_cast<uint64_t>(r0_1) * C1], rows1 * CPad1);
            } else {
                DataCopyPad(ubBuf[0], s1Gm[static_cast<uint64_t>(r0_1) * C1],
                    {static_cast<uint16_t>(rows1), C1, 0U, 0U, 0U}, padP1);
            }
            SetFlag<HardEvent::MTE2_MTE3>(0);
        }
        if (rows2 > 0U) {
            if (C2 == CPad2) {
                DataCopy(ubBuf[1], s2Gm[static_cast<uint64_t>(r0_2) * C2], rows2 * CPad2);
            } else {
                DataCopyPad(ubBuf[1], s2Gm[static_cast<uint64_t>(r0_2) * C2],
                    {static_cast<uint16_t>(rows2), C2, 0U, 0U, 0U}, padP2);
            }
            SetFlag<HardEvent::MTE2_MTE3>(1);
        }
        if (rows1 > 0U) {
            WaitFlag<HardEvent::MTE2_MTE3>(0);
            DataCopy(d1Gm[static_cast<uint64_t>(r0_1) * CPad1], ubBuf[0], rows1 * CPad1);
        }
        if (rows2 > 0U) {
            WaitFlag<HardEvent::MTE2_MTE3>(1);
            DataCopy(d2Gm[static_cast<uint64_t>(r0_2) * CPad2], ubBuf[1], rows2 * CPad2);
        }
        SetFlag<HardEvent::MTE3_S>(0);
        WaitFlag<HardEvent::MTE3_S>(0);
        return;
    }
    PadMatrixToL2Aiv(src1, dst1, R1, C1, R1, CPad1, aivIdx, aivNum);
    PadMatrixToL2Aiv(src2, dst2, R2, C2, R2, CPad2, aivIdx, aivNum);
}

__aicore__ __attribute__((noinline)) static void RunTinyZeroLarge(GM_ADDR y, GM_ADDR yScale, uint32_t mn)
{
    GlobalTensor<int8_t> yGm;
    GlobalTensor<float> yScaleGm;
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y));
    yScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(yScale));
    LocalTensor<int32_t> ubZeroI32(TPosition::VECCALC, 0U, 512U);
    LocalTensor<int8_t> ubI8(TPosition::VECCALC, 0U, 2048U);
    LocalTensor<uint32_t> ubScaleBits(TPosition::VECCALC, 4096U, 8U);
    LocalTensor<float> ubScalar(TPosition::VECCALC, 4096U, 8U);
    const uint32_t zWords = ((mn + 31U) & ~31U) >> 2U;
    Duplicate(ubZeroI32, 0, zWords);
    Duplicate<uint32_t>(ubScaleBits, 0x3F800000U, 8);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopyPad(yScaleGm, ubScalar, {1U, 4U, 0U, 0U, 0U});
    if ((mn & 31U) == 0U) {
        DataCopy(yGm, ubI8, mn);
    } else {
        DataCopyPad(yGm, ubI8, {1U, mn, 0U, 0U, 0U});
    }
    SetFlag<HardEvent::MTE3_S>(0);
    WaitFlag<HardEvent::MTE3_S>(0);
}

__aicore__ __attribute__((noinline)) static void RunTinySingleElemNonZero(
    int32_t acc, float mergedScale, GM_ADDR y, GM_ADDR yScale)
{
    GlobalTensor<int8_t> yGm;
    GlobalTensor<float> yScaleGm;
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y));
    yScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(yScale));
    LocalTensor<int8_t> ubI8(TPosition::VECCALC, 0U, 64U);
    LocalTensor<float> ubScalar(TPosition::VECCALC, 4096U, 64U);
    LocalTensor<float> ubT1(TPosition::VECCALC, 53248U, 64U);
    LocalTensor<float> ubT2(TPosition::VECCALC, 55296U, 64U);
    LocalTensor<half> ubH2(TPosition::VECCALC, 57344U, 64U);
    LocalTensor<half> ubH(TPosition::VECCALC, 59392U, 64U);
    ubT1.SetValue(0, -static_cast<float>(acc) * mergedScale);
    ubT2.SetValue(0, 1.0f);
    SetFlag<HardEvent::S_V>(0);
    WaitFlag<HardEvent::S_V>(0);
    Cast(ubH, ubT1, RoundMode::CAST_RINT, 1U);
    PipeBarrier<PIPE_V>();
    Mins(ubH2, ubH, static_cast<half>(24.0f), 1U);
    PipeBarrier<PIPE_V>();
    Cast(ubT1, ubH2, RoundMode::CAST_NONE, 1U);
    PipeBarrier<PIPE_V>();
    Exp(ubT1, ubT1, 1U);
    PipeBarrier<PIPE_V>();
    Adds(ubT1, ubT1, 1.0f, 1U);
    PipeBarrier<PIPE_V>();
    Div(ubT1, ubT2, ubT1, 1U);
    PipeBarrier<PIPE_V>();
    Cast(ubH2, ubT1, RoundMode::CAST_RINT, 1U);
    PipeBarrier<PIPE_V>();
    Mul(ubH, ubH2, ubH, 1U);
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    const float negU = static_cast<float>(ubH.GetValue(0));
    float yScaleVal = 1.0f;
    int8_t outVal = 0;
    if (negU < 0.0f) {
        yScaleVal = (-negU) / 127.0f;
        outVal = static_cast<int8_t>(127);
    } else if (negU > 0.0f) {
        yScaleVal = negU / 127.0f;
        outVal = static_cast<int8_t>(-127);
    }
    ubScalar.SetValue(0, yScaleVal);
    ubI8.SetValue(0, outVal);
    SetFlag<HardEvent::S_MTE3>(0);
    WaitFlag<HardEvent::S_MTE3>(0);
    DataCopyPad(yScaleGm, ubScalar, {1U, 4U, 0U, 0U, 0U});
    DataCopyPad(yGm, ubI8, {1U, 1U, 0U, 0U, 0U});
    SetFlag<HardEvent::MTE3_S>(0);
    WaitFlag<HardEvent::MTE3_S>(0);
}

__aicore__ inline void RunTinyFastK32NT(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR x1Scale, GM_ADDR x2Scale,
    GM_ADDR y, GM_ADDR yScale, uint32_t M, uint32_t N, uint32_t mn)
{
    GlobalTensor<int8_t> x1Gm, x2Gm, yGm;
    GlobalTensor<float> yScaleGm;
    x1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1));
    x2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y));
    yScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(yScale));

    LocalTensor<int8_t> ubX1(TPosition::VECCALC, 0U, 2048U);
    const uint32_t x1Bytes = M * 32U;
    const uint32_t x2Bytes = N * 32U;
    const uint32_t totInBytes = x1Bytes + x2Bytes;
    DataCopy(ubX1, x1Gm, x1Bytes);
    DataCopy(ubX1[x1Bytes], x2Gm, x2Bytes);
    SetFlag<HardEvent::MTE2_V>(0);

    const float mergedScale = ReadMergedScale(x1Scale, x2Scale);
    LocalTensor<float> ubScalar(TPosition::VECCALC, 180224U, 64U);
    if (mergedScale == 0.0f) {
        WaitFlag<HardEvent::MTE2_V>(0);
        LocalTensor<int32_t> ubZeroI32(TPosition::VECCALC, 0U, 512U);
        LocalTensor<int8_t> ubI8(TPosition::VECCALC, 0U, 2048U);
        LocalTensor<uint32_t> ubScaleBits(TPosition::VECCALC, 180224U, 8U);
        Duplicate(ubZeroI32, 0, 512U);
        Duplicate<uint32_t>(ubScaleBits, 0x3F800000U, 8);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopyPad(yScaleGm, ubScalar, {1U, 4U, 0U, 0U, 0U});
        if ((mn & 31U) == 0U) {
            DataCopy(yGm, ubI8, mn);
        } else {
            DataCopyPad(yGm, ubI8, {1U, mn, 0U, 0U, 0U});
        }
        SetFlag<HardEvent::MTE3_S>(0);
        WaitFlag<HardEvent::MTE3_S>(0);
        return;
    }

    const uint32_t cnt = (mn + 63U) & ~63U;
    LocalTensor<half> ubXH(TPosition::VECCALC, 4352U, 2048U);
    LocalTensor<float> ubXF(TPosition::VECCALC, 8704U, 2048U);
    LocalTensor<float> ubX1Dup(TPosition::VECCALC, 17152U, 2048U);
    LocalTensor<float> ubPF(TPosition::VECCALC, 25600U, 1024U);
    LocalTensor<float> ubT2(TPosition::VECCALC, 29952U, 1024U);
    LocalTensor<float> ubZ(TPosition::VECCALC, 34048U, 1024U);
    LocalTensor<float> ubOne(TPosition::VECCALC, 38144U, 64U);
    LocalTensor<half> ubH(TPosition::VECCALC, 38400U, 1024U);
    LocalTensor<half> ubU(TPosition::VECCALC, 40704U, 1024U);
    LocalTensor<int8_t> ubI8(TPosition::VECCALC, 43008U, 1024U);
    LocalTensor<float> ubRed4(TPosition::VECCALC, 44288U, 4096U);
    LocalTensor<float> ubRed2(TPosition::VECCALC, 60928U, 2048U);
    LocalTensor<float> ubTmp(TPosition::VECCALC, 69120U, 32768U);
    LocalTensor<float> ubTmpMax(TPosition::VECCALC, 180480U, 64U);

    Duplicate(ubOne, 1.0f, 8U);

    WaitFlag<HardEvent::MTE2_V>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    {
        const uint32_t in128 = (totInBytes + 127U) & ~127U;
        if ASCEND_IS_AIV {
            __ubuf__ int8_t* x1Ptr = reinterpret_cast<__ubuf__ int8_t*>(ubX1.GetPhyAddr());
            __ubuf__ half* xhPtr = reinterpret_cast<__ubuf__ half*>(ubXH.GetPhyAddr());
            __ubuf__ float* xfPtr = reinterpret_cast<__ubuf__ float*>(ubXF.GetPhyAddr());
            __ubuf__ float* dupPtr = reinterpret_cast<__ubuf__ float*>(ubX1Dup.GetPhyAddr());
            __ubuf__ float* x2fPtr = xfPtr + x1Bytes;
            __ubuf__ float* tmpPtr = reinterpret_cast<__ubuf__ float*>(ubTmp.GetPhyAddr());
            SetFullVecMask();
            vconv_s82f16(xhPtr, x1Ptr, static_cast<uint8_t>(in128 >> 7U), 1U, 1U, 8U, 4U);
            PipeBarrier<PIPE_V>();
            vconv_f162f32(xfPtr, xhPtr, static_cast<uint8_t>(in128 >> 6U), 1U, 1U, 8U, 4U);
            PipeBarrier<PIPE_V>();
            set_vector_mask(0ULL, 0xFFFFFFFFULL);
            vadds(dupPtr, xfPtr, 0.0f, static_cast<uint8_t>(M), 1U, 1U, 8U, 4U);
            vadds(dupPtr + 32U, xfPtr, 0.0f, static_cast<uint8_t>(M), 1U, 1U, 8U, 4U);
            PipeBarrier<PIPE_V>();
            SetFullVecMask();
            const uint8_t nPairs = static_cast<uint8_t>(N >> 1U);
            const uint32_t rowTmpStride = N * 32U;
            uint32_t row = 0U;
            for (; row + 16U <= M; row += 16U) {
                #pragma unroll
                for (uint32_t lane = 0U; lane < 16U; ++lane) {
                    const uint32_t m = row + lane;
                    vmul(tmpPtr + m * rowTmpStride, x2fPtr, dupPtr + m * 64U, nPairs, 1U, 1U, 1U, 8U, 8U, 0U);
                }
            }
            for (; row < M; ++row) {
                vmul(tmpPtr + row * rowTmpStride, x2fPtr, dupPtr + row * 64U, nPairs, 1U, 1U, 1U, 8U, 8U, 0U);
            }
            PipeBarrier<PIPE_V>();
        }
    }
#else
    Cast(ubXH, ubX1, RoundMode::CAST_NONE, totInBytes);
    PipeBarrier<PIPE_V>();
    Cast(ubXF, ubXH, RoundMode::CAST_NONE, totInBytes);
    PipeBarrier<PIPE_V>();

    Adds<float>(ubX1Dup[0U], ubXF, 0.0f, 32ULL, static_cast<uint8_t>(M), {1U, 1U, 8U, 4U});
    Adds<float>(ubX1Dup[32U], ubXF, 0.0f, 32ULL, static_cast<uint8_t>(M), {1U, 1U, 8U, 4U});
    PipeBarrier<PIPE_V>();

    LocalTensor<float> ubX2F = ubXF[x1Bytes];
    const uint8_t nPairs = static_cast<uint8_t>(N >> 1U);
    const uint32_t rowTmpStride = N * 32U;
    uint32_t row = 0U;
    for (; row + 16U <= M; row += 16U) {
        #pragma unroll
        for (uint32_t lane = 0U; lane < 16U; ++lane) {
            const uint32_t m = row + lane;
            Mul(ubTmp[m * rowTmpStride], ubX2F, ubX1Dup[m * 64U], 64ULL, nPairs, {1U, 1U, 1U, 8U, 8U, 0U});
        }
    }
    for (; row < M; ++row) {
        Mul(ubTmp[row * rowTmpStride], ubX2F, ubX1Dup[row * 64U], 64ULL, nPairs, {1U, 1U, 1U, 8U, 8U, 0U});
    }
    PipeBarrier<PIPE_V>();
#endif

    const uint32_t totalHalfPairs = (mn >> 1U);
    uint32_t doneR = 0U;
    for (; doneR + 255U < totalHalfPairs; doneR += 248U) {
        BlockReduceSum<float>(ubRed4[doneR * 8U], ubTmp[doneR * 64U], 248, 64, 1, 1, 8);
    }
    BlockReduceSum<float>(ubRed4[doneR * 8U], ubTmp[doneR * 64U], static_cast<int32_t>(totalHalfPairs - doneR), 64, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    const int32_t p1Reps = static_cast<int32_t>((mn * 4U + 63U) >> 6U);
    const int32_t p2Reps = static_cast<int32_t>((mn * 2U + 63U) >> 6U);
    PairReduceSum<float>(ubRed2, ubRed4, p1Reps, 64, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    PairReduceSum<float>(ubPF, ubRed2, p2Reps, 64, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    if (mn < cnt) {
        Duplicate(ubPF[mn], 0.0f, cnt - mn);
        PipeBarrier<PIPE_V>();
    }

    const uint32_t hReps = cnt >> 7U;
    if ((cnt & 127U) == 0U && hReps <= 64U) {
        SetFullVecMask();
        ComputeTileSigmoidMulPreRaw(ubPF, ubZ, ubH, mergedScale, cnt);
        ComputeTileSigmoidMulPostRaw(ubPF, ubT2, ubZ, ubOne, ubH, ubU, cnt);
        RawCastF16ToF32NoMask(ubPF, ubU, cnt);
        RawAbsF16NoMask(ubH, ubU, cnt);
        PipeBarrier<PIPE_V>();
        LocalTensor<half> ubTmpMaxH = ubTmpMax.ReinterpretCast<half>();
        WholeReduceMax<half>(ubTmpMaxH, ubH, 128, static_cast<int32_t>(hReps), 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        if (hReps > 1U) {
            PipeBarrier<PIPE_V>();
            uint64_t hm[2] = {(hReps >= 64U) ? ~0ULL : ((1ULL << hReps) - 1ULL), 0ULL};
            WholeReduceMax<half>(ubTmpMaxH, ubTmpMaxH, hm, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        }
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        SetFullVecMask();
        const float globalMax = static_cast<float>(ubTmpMaxH.GetValue(0));
        float yScaleVal = 1.0f, invScaleAdj = 1.0f;
        bool useMulQuant = false;
        ComputeFastQuantParams(globalMax, yScaleVal, invScaleAdj, useMulQuant);
        ubScalar.SetValue(0, yScaleVal);
        SetFlag<HardEvent::S_MTE3>(1);
        if (globalMax == 0.0f) {
            LocalTensor<int32_t> ubZ32(TPosition::VECCALC, 43008U, 256U);
            Duplicate(ubZ32, 0, cnt >> 2U);
            PipeBarrier<PIPE_V>();
        } else if (useMulQuant) {
            QuantizeMulFromF32Raw(ubI8, ubPF, ubZ, ubH, invScaleAdj, cnt);
        } else {
            QuantizeExactFromF32(ubI8, ubPF, ubZ, ubT2, ubH, yScaleVal, cnt);
        }
    } else {
        ComputeTileSigmoidMul(ubPF, ubT2, ubZ, ubOne, ubH, ubU, mergedScale, cnt);
        Cast(ubPF, ubU, RoundMode::CAST_NONE, cnt);
        PipeBarrier<PIPE_V>();
        Abs(ubT2, ubPF, cnt);
        PipeBarrier<PIPE_V>();
        const uint32_t full = cnt >> 6U;
        WholeReduceMax<float>(ubTmpMax, ubT2, 64, static_cast<int32_t>(full), 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        if (full > 1U) {
            PipeBarrier<PIPE_V>();
            uint64_t fMask[2] = {(full >= 64U) ? ~0ULL : ((1ULL << full) - 1ULL), 0ULL};
            WholeReduceMax<float>(ubTmpMax, ubTmpMax, fMask, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        }
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        const float globalMax = ubTmpMax.GetValue(0);
        float yScaleVal = 1.0f, invScaleAdj = 1.0f;
        bool useMulQuant = false;
        ComputeFastQuantParams(globalMax, yScaleVal, invScaleAdj, useMulQuant);
        ubScalar.SetValue(0, yScaleVal);
        SetFlag<HardEvent::S_MTE3>(1);
        if (globalMax == 0.0f) {
            LocalTensor<int32_t> ubZ32(TPosition::VECCALC, 43008U, 256U);
            Duplicate(ubZ32, 0, cnt >> 2U);
            PipeBarrier<PIPE_V>();
        } else if (useMulQuant) {
            QuantizeMulFromF32Fast(ubI8, ubPF, ubZ, ubH, invScaleAdj, cnt);
        } else {
            QuantizeExactFromF32(ubI8, ubPF, ubZ, ubT2, ubH, yScaleVal, cnt);
        }
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::S_MTE3>(1);
    DataCopyPad(yScaleGm, ubScalar, {1U, 4U, 0U, 0U, 0U});
    WaitFlag<HardEvent::V_MTE3>(0);
    if ((mn & 31U) == 0U) {
        DataCopy(yGm, ubI8, mn);
    } else {
        DataCopyPad(yGm, ubI8, {1U, mn, 0U, 0U, 0U});
    }
    SetFlag<HardEvent::MTE3_S>(0);
    WaitFlag<HardEvent::MTE3_S>(0);
}

template <bool TX1, bool TX2>
__aicore__ __attribute__((noinline)) static void RunTinyGeneralBody(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR x1Scale, GM_ADDR x2Scale,
    GM_ADDR y, GM_ADDR yScale, uint32_t M, uint32_t K, uint32_t N, uint32_t mn)
{
    const float mergedScale = ReadMergedScale(x1Scale, x2Scale);
    GlobalTensor<float> yScaleGm;
    GlobalTensor<int8_t> x1Gm, x2Gm, yGm;
    yScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(yScale));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y));
    x1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1));
    x2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2));

    LocalTensor<float> ubScalar(TPosition::VECCALC, 88064U, 128U);
    LocalTensor<float> ubRedTmp(TPosition::VECCALC, 88576U, 128U);
    LocalTensor<int8_t> ubI8(TPosition::VECCALC, 0U, 2048U);

    LocalTensor<int8_t> ubX1(TPosition::VECCALC, 0U, 2048U);
    LocalTensor<int8_t> ubX2(TPosition::VECCALC, 2048U, 4096U);
    LocalTensor<half> ubX1H(TPosition::VECCALC, 6144U, 2048U);
    LocalTensor<half> ubX2H(TPosition::VECCALC, 10240U, 4096U);
    LocalTensor<float> ubX1F(TPosition::VECCALC, 18432U, 2048U);
    LocalTensor<float> ubX2F(TPosition::VECCALC, 26624U, 4096U);
    LocalTensor<int32_t> ubP(TPosition::VECCALC, 43008U, 2048U);
    LocalTensor<float> ubPF(TPosition::VECCALC, 43008U, 2048U);
    LocalTensor<float> ubT1(TPosition::VECCALC, 51200U, 2048U);
    LocalTensor<float> ubT2(TPosition::VECCALC, 59392U, 2048U);
    LocalTensor<float> ubZ(TPosition::VECCALC, 67584U, 2048U);
    LocalTensor<half> ubH(TPosition::VECCALC, 75776U, 2048U);
    LocalTensor<half> ubG(TPosition::VECCALC, 79872U, 2048U);
    LocalTensor<half> ubU(TPosition::VECCALC, 83968U, 2048U);
    LocalTensor<float> ubTmp(TPosition::VECCALC, 65536U, 32768U);

    const DataCopyPadExtParams<int8_t> padI8{false, 0U, 0U, 0};
    const uint32_t cnt = (mn + 63U) & ~63U;

    const bool canVecDotNT = (!TX1) && (TX2 || (N == 1U)) && ((K & 7U) == 0U) && (K <= 64U);
    const bool canVecDotTT = TX1 && TX2 && (M <= 32U) && (N <= 64U) && ((K & 15U) == 0U) && (K <= 64U);
    if (canVecDotNT || canVecDotTT) {
        if constexpr (TX1 && TX2) {
            if (M == 32U) {
                DataCopy(ubX1, x1Gm, K * 32U);
            } else {
                DataCopyPad(ubX1, x1Gm, {static_cast<uint16_t>(K), M, 0U, 0U, 0U},
                    DataCopyPadExtParams<int8_t>{true, 0U, static_cast<uint8_t>(32U - M), 0});
            }
            if (((K * N) & 31U) == 0U) {
                DataCopy(ubX2, x2Gm, K * N);
            } else {
                DataCopyPad(ubX2, x2Gm, {1U, K * N, 0U, 0U, 0U}, padI8);
            }
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);

            LocalTensor<half> ubX1HSrc(TPosition::VECCALC, 43008U, 2048U);
            Cast(ubX1HSrc, ubX1, RoundMode::CAST_NONE, K * 32U);
            Cast(ubX2H, ubX2, RoundMode::CAST_NONE, K * N);
            PipeBarrier<PIPE_V>();

            const uint32_t kTiles = K >> 4U;
            const uint16_t dstRS = static_cast<uint16_t>(K);
            TransDataTo5HDParams trP(false, false, 2U, dstRS, 1U);
            for (uint32_t kt = 0U; kt < kTiles; ++kt) {
                const uint32_t k0 = kt << 4U;
                LocalTensor<half> srcList[16] = {
                    ubX1HSrc[(k0 + 0U) * 32U],  ubX1HSrc[(k0 + 1U) * 32U],
                    ubX1HSrc[(k0 + 2U) * 32U],  ubX1HSrc[(k0 + 3U) * 32U],
                    ubX1HSrc[(k0 + 4U) * 32U],  ubX1HSrc[(k0 + 5U) * 32U],
                    ubX1HSrc[(k0 + 6U) * 32U],  ubX1HSrc[(k0 + 7U) * 32U],
                    ubX1HSrc[(k0 + 8U) * 32U],  ubX1HSrc[(k0 + 9U) * 32U],
                    ubX1HSrc[(k0 + 10U) * 32U], ubX1HSrc[(k0 + 11U) * 32U],
                    ubX1HSrc[(k0 + 12U) * 32U], ubX1HSrc[(k0 + 13U) * 32U],
                    ubX1HSrc[(k0 + 14U) * 32U], ubX1HSrc[(k0 + 15U) * 32U]
                };
                LocalTensor<half> dstList[16] = {
                    ubX1H[0U * K + k0],  ubX1H[1U * K + k0],
                    ubX1H[2U * K + k0],  ubX1H[3U * K + k0],
                    ubX1H[4U * K + k0],  ubX1H[5U * K + k0],
                    ubX1H[6U * K + k0],  ubX1H[7U * K + k0],
                    ubX1H[8U * K + k0],  ubX1H[9U * K + k0],
                    ubX1H[10U * K + k0], ubX1H[11U * K + k0],
                    ubX1H[12U * K + k0], ubX1H[13U * K + k0],
                    ubX1H[14U * K + k0], ubX1H[15U * K + k0]
                };
                TransDataTo5HD<half>(dstList, srcList, trP);
            }
            PipeBarrier<PIPE_V>();
            Cast(ubX1F, ubX1H, RoundMode::CAST_NONE, M * K);
            Cast(ubX2F, ubX2H, RoundMode::CAST_NONE, K * N);
            PipeBarrier<PIPE_V>();
        } else {
            if (((M * K) & 31U) == 0U) {
                DataCopy(ubX1, x1Gm, M * K);
            } else {
                DataCopyPad(ubX1, x1Gm, {1U, M * K, 0U, 0U, 0U}, padI8);
            }
            if (((K * N) & 31U) == 0U) {
                DataCopy(ubX2, x2Gm, K * N);
            } else {
                DataCopyPad(ubX2, x2Gm, {1U, K * N, 0U, 0U, 0U}, padI8);
            }
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
            Cast(ubX1H, ubX1, RoundMode::CAST_NONE, M * K);
            Cast(ubX2H, ubX2, RoundMode::CAST_NONE, K * N);
            PipeBarrier<PIPE_V>();
            Cast(ubX1F, ubX1H, RoundMode::CAST_NONE, M * K);
            Cast(ubX2F, ubX2H, RoundMode::CAST_NONE, K * N);
            PipeBarrier<PIPE_V>();
        }
        const uint32_t kBlocks = K / 8U;
        const uint8_t kBlkU8 = static_cast<uint8_t>(kBlocks);
        uint64_t kMask[2] = {(K == 64U) ? ~0ULL : ((1ULL << K) - 1ULL), 0ULL};
        const uint32_t strideTmp = K * N;
        const uint8_t nRep = static_cast<uint8_t>(N);
        for (uint32_t m0 = 0U; m0 < M; m0 += 8U) {
            const uint32_t bM = (M - m0 >= 8U) ? 8U : (M - m0);
            if (bM == 8U) {
                Mul(ubTmp[0U * strideTmp], ubX2F, ubX1F[(m0 + 0U) * K], kMask, nRep, {1U, 1U, 1U, kBlkU8, kBlkU8, 0U});
                Mul(ubTmp[1U * strideTmp], ubX2F, ubX1F[(m0 + 1U) * K], kMask, nRep, {1U, 1U, 1U, kBlkU8, kBlkU8, 0U});
                Mul(ubTmp[2U * strideTmp], ubX2F, ubX1F[(m0 + 2U) * K], kMask, nRep, {1U, 1U, 1U, kBlkU8, kBlkU8, 0U});
                Mul(ubTmp[3U * strideTmp], ubX2F, ubX1F[(m0 + 3U) * K], kMask, nRep, {1U, 1U, 1U, kBlkU8, kBlkU8, 0U});
                Mul(ubTmp[4U * strideTmp], ubX2F, ubX1F[(m0 + 4U) * K], kMask, nRep, {1U, 1U, 1U, kBlkU8, kBlkU8, 0U});
                Mul(ubTmp[5U * strideTmp], ubX2F, ubX1F[(m0 + 5U) * K], kMask, nRep, {1U, 1U, 1U, kBlkU8, kBlkU8, 0U});
                Mul(ubTmp[6U * strideTmp], ubX2F, ubX1F[(m0 + 6U) * K], kMask, nRep, {1U, 1U, 1U, kBlkU8, kBlkU8, 0U});
                Mul(ubTmp[7U * strideTmp], ubX2F, ubX1F[(m0 + 7U) * K], kMask, nRep, {1U, 1U, 1U, kBlkU8, kBlkU8, 0U});
            } else {
                for (uint32_t r = 0U; r < bM; ++r) {
                    Mul(ubTmp[r * strideTmp], ubX2F, ubX1F[(m0 + r) * K], kMask, nRep, {1U, 1U, 1U, kBlkU8, kBlkU8, 0U});
                }
            }
            PipeBarrier<PIPE_V>();
            const uint32_t totalPairs = bM * N;
            uint32_t pDone = 0U;
            for (; pDone + 255U < totalPairs; pDone += 248U) {
                WholeReduceSum<float>(ubPF[m0 * N + pDone], ubTmp[pDone * K], kMask, 248, 1, 1, static_cast<int32_t>(kBlocks));
            }
            WholeReduceSum<float>(ubPF[m0 * N + pDone], ubTmp[pDone * K], kMask, static_cast<int32_t>(totalPairs - pDone), 1, 1, static_cast<int32_t>(kBlocks));
            PipeBarrier<PIPE_V>();
        }
        Duplicate(ubT2, 1.0f, cnt);
        Muls(ubT1, ubPF, mergedScale, mn);
    } else {
        if (((M * K) & 31U) == 0U) {
            DataCopy(ubX1, x1Gm, M * K);
        } else {
            DataCopyPad(ubX1, x1Gm, {1U, M * K, 0U, 0U, 0U}, padI8);
        }
        if (((K * N) & 31U) == 0U) {
            DataCopy(ubX2, x2Gm, K * N);
        } else {
            DataCopyPad(ubX2, x2Gm, {1U, K * N, 0U, 0U, 0U}, padI8);
        }
        Duplicate(ubT2, 1.0f, cnt);
        SetFlag<HardEvent::MTE2_S>(0);
        WaitFlag<HardEvent::MTE2_S>(0);
        for (uint32_t m = 0U; m < M; ++m) {
            for (uint32_t n = 0U; n < N; ++n) {
                int32_t acc = 0;
                if constexpr (!TX1 && !TX2) {
                    const uint32_t r1 = m * K;
                    for (uint32_t k = 0U; k < K; ++k) {
                        acc += static_cast<int32_t>(ubX1.GetValue(r1 + k)) *
                               static_cast<int32_t>(ubX2.GetValue(k * N + n));
                    }
                } else if constexpr (TX1 && !TX2) {
                    for (uint32_t k = 0U; k < K; ++k) {
                        acc += static_cast<int32_t>(ubX1.GetValue(k * M + m)) *
                               static_cast<int32_t>(ubX2.GetValue(k * N + n));
                    }
                } else if constexpr (!TX1 && TX2) {
                    const uint32_t r1 = m * K;
                    const uint32_t r2 = n * K;
                    for (uint32_t k = 0U; k < K; ++k) {
                        acc += static_cast<int32_t>(ubX1.GetValue(r1 + k)) *
                               static_cast<int32_t>(ubX2.GetValue(r2 + k));
                    }
                } else {
                    const uint32_t r2 = n * K;
                    for (uint32_t k = 0U; k < K; ++k) {
                        acc += static_cast<int32_t>(ubX1.GetValue(k * M + m)) *
                               static_cast<int32_t>(ubX2.GetValue(r2 + k));
                    }
                }
                ubP.SetValue(m * N + n, acc);
            }
        }
        SetFlag<HardEvent::S_V>(0);
        WaitFlag<HardEvent::S_V>(0);
        Cast(ubT1, ubP, RoundMode::CAST_NONE, mn);
        PipeBarrier<PIPE_V>();
        Muls(ubT1, ubT1, mergedScale, mn);
    }

    PipeBarrier<PIPE_V>();
    Cast(ubH, ubT1, RoundMode::CAST_RINT, mn);
    PipeBarrier<PIPE_V>();
    Cast(ubZ, ubH, RoundMode::CAST_NONE, mn);
    PipeBarrier<PIPE_V>();

    Muls(ubT1, ubZ, -1.0f, mn);
    PipeBarrier<PIPE_V>();
    Mins(ubT1, ubT1, 88.0f, mn);
    PipeBarrier<PIPE_V>();
    Exp(ubT1, ubT1, mn);
    PipeBarrier<PIPE_V>();
    Adds(ubT1, ubT1, 1.0f, mn);
    PipeBarrier<PIPE_V>();
    Div(ubT1, ubT2, ubT1, mn);
    PipeBarrier<PIPE_V>();
    Cast(ubG, ubT1, RoundMode::CAST_RINT, mn);
    PipeBarrier<PIPE_V>();

    Cast(ubT1, ubG, RoundMode::CAST_NONE, mn);
    PipeBarrier<PIPE_V>();
    Mul(ubT2, ubT1, ubZ, mn);
    PipeBarrier<PIPE_V>();
    Cast(ubU, ubT2, RoundMode::CAST_RINT, mn);
    PipeBarrier<PIPE_V>();

    Cast(ubT1, ubU, RoundMode::CAST_NONE, mn);
    PipeBarrier<PIPE_V>();
    Abs(ubT2, ubT1, mn);
    PipeBarrier<PIPE_V>();
    if (mn <= 64U) {
        uint64_t maskArr[2] = {(mn >= 64U) ? ~0ULL : ((1ULL << mn) - 1ULL), 0ULL};
        WholeReduceMax<float>(ubScalar, ubT2, maskArr, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    } else {
        const uint32_t full = mn >> 6U;
        const uint32_t rem = mn & 63U;
        WholeReduceMax<float>(ubScalar, ubT2, 64, static_cast<int32_t>(full), 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        if (rem > 0U) {
            uint64_t remMask[2] = {(1ULL << rem) - 1ULL, 0ULL};
            WholeReduceMax<float>(ubRedTmp, ubT2[full * 64U], remMask, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        }
        PipeBarrier<PIPE_V>();
        uint64_t fMask[2] = {(full >= 64U) ? ~0ULL : ((1ULL << full) - 1ULL), 0ULL};
        WholeReduceMax<float>(ubScalar, ubScalar, fMask, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    }
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    float globalMax = ubScalar.GetValue(0);
    if (mn > 64U && (mn & 63U) != 0U) {
        const float m1 = ubRedTmp.GetValue(0);
        if (m1 > globalMax) {
            globalMax = m1;
        }
    }
    float yScaleVal = 1.0f, invScaleAdj = 1.0f;
    bool useMulQuant = false;
    ComputeFastQuantParams(globalMax, yScaleVal, invScaleAdj, useMulQuant);

    ubScalar.SetValue(0, yScaleVal);
    SetFlag<HardEvent::S_MTE3>(0);
    WaitFlag<HardEvent::S_MTE3>(0);
    DataCopyPad(yScaleGm, ubScalar, {1U, static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U});

    if (globalMax == 0.0f) {
        LocalTensor<int32_t> ubZeroI32(TPosition::VECCALC, 0U, 512U);
        Duplicate(ubZeroI32, 0, 512U);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        if ((mn & 31U) == 0U) {
            DataCopy(yGm, ubI8, mn);
        } else {
            DataCopyPad(yGm, ubI8, {1U, mn, 0U, 0U, 0U});
        }
        SetFlag<HardEvent::MTE3_S>(0);
        WaitFlag<HardEvent::MTE3_S>(0);
    } else {
        if (useMulQuant) {
            Muls(ubZ, ubT1, invScaleAdj, mn);
        } else {
            ComputeExactQuotient(ubZ, ubT1, ubT2, yScaleVal, mn);
        }
        PipeBarrier<PIPE_V>();
        Cast(ubT1, ubZ, RoundMode::CAST_RINT, mn);
        PipeBarrier<PIPE_V>();
        Cast(ubH, ubT1, RoundMode::CAST_RINT, mn);
        PipeBarrier<PIPE_V>();
        Cast(ubI8, ubH, RoundMode::CAST_RINT, mn);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        if ((mn & 31U) == 0U) {
            DataCopy(yGm, ubI8, mn);
        } else {
            DataCopyPad(yGm, ubI8, {1U, mn, 0U, 0U, 0U});
        }
        SetFlag<HardEvent::MTE3_S>(0);
        WaitFlag<HardEvent::MTE3_S>(0);
    }
}

template <bool TX1, bool TX2>
__aicore__ inline void RunTinyAivOnly(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR x1Scale, GM_ADDR x2Scale,
    GM_ADDR y, GM_ADDR yScale, GM_ADDR tiling)
{
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
    if (GetBlockIdx() != 0) {
        return;
    }
#else
    if (get_block_idx() != 0) {
        return;
    }
#endif
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(tiling), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(x1Scale), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(x2Scale), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(x1), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(x2), 0);
#endif
    const __gm__ uint64_t* t64 = reinterpret_cast<const __gm__ uint64_t*>(tiling);
    const uint64_t w0 = t64[0];
    const uint32_t M = static_cast<uint32_t>(w0);
    const uint32_t K = static_cast<uint32_t>(w0 >> 32U);
    const uint32_t N = *reinterpret_cast<const __gm__ uint32_t*>(tiling + 8);
    const uint32_t mn = M * N;

    if constexpr (!TX1 && TX2) {
        if ((K == 32U) && (M <= 32U) && (N <= 32U) && ((N & 1U) == 0U) && ((mn & 7U) == 0U)) {
            RunTinyFastK32NT(x1, x2, x1Scale, x2Scale, y, yScale, M, N, mn);
            return;
        }
    }

    uint32_t s1Bits = 0U, s2Bits = 0U;
    if (ReadScaleBitsCheckZero(x1Scale, x2Scale, s1Bits, s2Bits)) {
        if (mn <= 64U) {
            GlobalTensor<int8_t> yGm;
            yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y));
            LocalTensor<int32_t> ubZeroI32(TPosition::VECCALC, 0U, 16U);
            LocalTensor<int8_t> ubI8(TPosition::VECCALC, 0U, 64U);
            LocalTensor<float> ubScalar(TPosition::VECCALC, 256U, 8U);
            WriteYScaleNoWait(yScale, 1.0f, ubScalar);
            Duplicate<int32_t>(ubZeroI32, 0, static_cast<int32_t>((mn + 3U) >> 2U));
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            if ((mn & 31U) == 0U) {
                DataCopy(yGm, ubI8, mn);
            } else {
                DataCopyPad(yGm, ubI8, {1U, mn, 0U, 0U, 0U});
            }
            SetFlag<HardEvent::MTE3_S>(0);
            WaitFlag<HardEvent::MTE3_S>(0);
            FinishYScaleWait();
            return;
        }
        RunTinyZeroLarge(y, yScale, mn);
        return;
    }

    if (mn == 1U) {
        int32_t acc = 0;
        if (((K & 7U) == 0U) && (((reinterpret_cast<uintptr_t>(x1) | reinterpret_cast<uintptr_t>(x2)) & 7U) == 0U)) {
            __gm__ const uint64_t* d1p = reinterpret_cast<__gm__ const uint64_t*>(x1);
            __gm__ const uint64_t* d2p = reinterpret_cast<__gm__ const uint64_t*>(x2);
            const uint32_t kDwords = K >> 3U;
            if (kDwords == 2U) {
                #pragma unroll
                for (uint32_t kd = 0U; kd < 2U; ++kd) {
                    const uint64_t d1 = d1p[kd];
                    const uint64_t d2 = d2p[kd];
                    #pragma unroll
                    for (uint32_t b = 0U; b < 64U; b += 8U) {
                        acc += static_cast<int32_t>(static_cast<int8_t>(d1 >> b)) *
                               static_cast<int32_t>(static_cast<int8_t>(d2 >> b));
                    }
                }
            } else {
                for (uint32_t kd = 0U; kd < kDwords; ++kd) {
                    const uint64_t d1 = d1p[kd];
                    const uint64_t d2 = d2p[kd];
                    #pragma unroll
                    for (uint32_t b = 0U; b < 64U; b += 8U) {
                        acc += static_cast<int32_t>(static_cast<int8_t>(d1 >> b)) *
                               static_cast<int32_t>(static_cast<int8_t>(d2 >> b));
                    }
                }
            }
        } else {
            __gm__ const int8_t* p1 = reinterpret_cast<__gm__ const int8_t*>(x1);
            __gm__ const int8_t* p2 = reinterpret_cast<__gm__ const int8_t*>(x2);
            for (uint32_t k = 0U; k < K; ++k) {
                acc += static_cast<int32_t>(p1[k]) * static_cast<int32_t>(p2[k]);
            }
        }
        if (acc == 0) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
            WriteGmByPassDCache(reinterpret_cast<__gm__ uint32_t*>(yScale), 0x3F800000U);
            WriteGmByPassDCache(reinterpret_cast<__gm__ int8_t*>(y), static_cast<int8_t>(0));
            DataSyncBarrier<MemDsbT::DDR>();
            return;
#endif
            GlobalTensor<int8_t> yGm;
            GlobalTensor<float> yScaleGm;
            yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y));
            yScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(yScale));
            LocalTensor<int32_t> ubZeroI32(TPosition::VECCALC, 0U, 8U);
            LocalTensor<int8_t> ubI8(TPosition::VECCALC, 0U, 32U);
            LocalTensor<uint32_t> ubScaleBits(TPosition::VECCALC, 256U, 8U);
            LocalTensor<float> ubScalar(TPosition::VECCALC, 256U, 8U);
            Duplicate<int32_t>(ubZeroI32, 0, 8);
            Duplicate<uint32_t>(ubScaleBits, 0x3F800000U, 8);
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            DataCopyPad(yScaleGm, ubScalar, {1U, 4U, 0U, 0U, 0U});
            DataCopyPad(yGm, ubI8, {1U, 1U, 0U, 0U, 0U});
            SetFlag<HardEvent::MTE3_S>(0);
            WaitFlag<HardEvent::MTE3_S>(0);
            return;
        }
        RunTinySingleElemNonZero(acc, MergedScaleFromBits(s1Bits, s2Bits), y, yScale);
        return;
    }

    RunTinyGeneralBody<TX1, TX2>(x1, x2, x1Scale, x2Scale, y, yScale, M, K, N, mn);
}

__aicore__ inline void ComputeAligned1DRange(
    uint64_t totalElems, uint32_t aivIdx, uint32_t aivNum,
    uint64_t& myStart, uint64_t& myCount)
{
    if (totalElems >= static_cast<uint64_t>(aivNum) * 32ULL) {
        const uint64_t totalBlocks = totalElems >> 5ULL;
        const uint64_t blkPerCore = totalBlocks / aivNum;
        const uint64_t blkRem = totalBlocks % aivNum;
        myStart = (static_cast<uint64_t>(aivIdx) * blkPerCore +
            (aivIdx < blkRem ? static_cast<uint64_t>(aivIdx) : blkRem)) << 5ULL;
        const uint64_t myBlocks = blkPerCore + (aivIdx < blkRem ? 1ULL : 0ULL);
        myCount = (aivIdx + 1U == aivNum) ? (totalElems - myStart) : (myBlocks << 5ULL);
    } else {
        const uint64_t perCore = totalElems / aivNum;
        const uint64_t rem = totalElems % aivNum;
        myStart = static_cast<uint64_t>(aivIdx) * perCore + (aivIdx < rem ? aivIdx : rem);
        myCount = perCore + (aivIdx < rem ? 1ULL : 0ULL);
    }
}

__aicore__ inline void LoadDirectSmallL0A(
    const LocalTensor<int8_t>& l0A, const LocalTensor<int8_t>& l1A,
    bool TX1, uint32_t m32, uint32_t k32, uint32_t blockUseM, uint32_t blockUseK)
{
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    if (!TX1) {
        LoadData2DParams pLoadA;
        pLoadA.startIndex = 0U;
        pLoadA.repeatTimes = static_cast<uint8_t>(blockUseK);
        pLoadA.srcStride = static_cast<uint16_t>(blockUseM);
        pLoadA.sid = 0U;
        pLoadA.dstGap = 0U;
        pLoadA.ifTranspose = false;
        pLoadA.addrMode = 0U;
        for (uint32_t mIdx = 0U; mIdx < blockUseM; ++mIdx) {
            LoadData(l0A[mIdx * blockUseK * 512U], l1A[mIdx * 512U], pLoadA);
        }
    } else {
        const uint32_t l0aLoop = m32 >> 5U;
        const uint32_t l0aRepeat = blockUseK;
        const uint32_t srcStep = k32 * 32U;
        const uint32_t dstStep = l0aRepeat * 1024U;
        LoadData2dTransposeParams pLoadA;
        pLoadA.startIndex = 0U;
        pLoadA.repeatTimes = static_cast<uint8_t>(l0aRepeat);
        pLoadA.srcStride = 1U;
        pLoadA.dstGap = 0U;
        pLoadA.dstFracGap = static_cast<uint16_t>(l0aRepeat - 1U);
        pLoadA.addrMode = 0U;
        for (uint32_t i = 0U; i < l0aLoop; ++i) {
            LoadDataWithTranspose(l0A[i * dstStep], l1A[i * srcStep], pLoadA);
        }
    }
}

__aicore__ inline void LoadDirectSmallL0B(
    const LocalTensor<int8_t>& l0B, const LocalTensor<int8_t>& l1B,
    bool TX2, uint32_t n16, uint32_t n32, uint32_t k32)
{
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
    if (!TX2) {
        const uint32_t nRepeat = n32 >> 5U;
        const uint32_t kC0 = k32 >> 5U;
        const uint32_t dstKStep = (n32 >> 4U) * 512U;
        LoadData2dTransposeParams pLoadB;
        pLoadB.startIndex = 0U;
        pLoadB.repeatTimes = static_cast<uint8_t>(nRepeat);
        pLoadB.srcStride = static_cast<uint16_t>(kC0);
        pLoadB.dstGap = 1U;
        pLoadB.dstFracGap = 0U;
        pLoadB.addrMode = 0U;
        for (uint32_t kIdx = 0U; kIdx < kC0; ++kIdx) {
            LoadDataWithTranspose(l0B[kIdx * dstKStep], l1B[kIdx * 1024U], pLoadB);
        }
    } else {
        const uint32_t kC0 = k32 >> 5U;
        const uint32_t nFra = n16 >> 4U;
        LoadData2DParams pLoadB;
        pLoadB.startIndex = 0U;
        pLoadB.repeatTimes = static_cast<uint8_t>(kC0 * nFra);
        pLoadB.srcStride = 1U;
        pLoadB.dstGap = 0U;
        pLoadB.ifTranspose = false;
        pLoadB.addrMode = 0U;
        LoadData(l0B, l1B, pLoadB);
    }
}

__aicore__ inline void PreloadEntryScalars(GM_ADDR tiling, GM_ADDR x1Scale, GM_ADDR x2Scale)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(tiling), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(x1Scale), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(x2Scale), 0);
#else
    (void)tiling;
    (void)x1Scale;
    (void)x2Scale;
#endif
}

__aicore__ inline void RunDirectSmallCubeFast(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR x1Scale, GM_ADDR x2Scale,
    GM_ADDR y, GM_ADDR yScale, GM_ADDR workspace, GM_ADDR tiling)
{
    if ASCEND_IS_AIC {
#if defined(__DAV_C220__) || defined(__DAV_C220_CUBE__)
        if (get_block_idx() != 0) {
            return;
        }
#else
        if (GetBlockIdx() != 0) {
            return;
        }
#endif
        PreloadEntryScalars(tiling, x1Scale, x2Scale);
        const __gm__ uint64_t* t64 = reinterpret_cast<const __gm__ uint64_t*>(tiling);
        const uint64_t w0 = t64[0];
        const uint64_t w1 = t64[1];
        const uint32_t M = static_cast<uint32_t>(w0);
        const uint32_t K = static_cast<uint32_t>(w0 >> 32U);
        const uint32_t N = static_cast<uint32_t>(w1);
        const uint32_t aux0 = static_cast<uint32_t>(w1 >> 32U);
        const bool TX1 = ((aux0 >> 3U) & 1U) != 0U;
        const bool TX2 = ((aux0 >> 4U) & 1U) != 0U;
        const uint32_t m16 = (M + 15U) & ~15U;
        const uint32_t m32 = (M + 31U) & ~31U;
        const uint32_t n16 = (N + 15U) & ~15U;
        const uint32_t n32 = (N + 31U) & ~31U;
        const uint32_t k32 = (K + 31U) & ~31U;
        const uint32_t mmN = TX2 ? N : n32;
        const uint32_t mmN16 = (mmN + 15U) & ~15U;

#if (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0)) && \
    !defined(ASCENDC_DUMP) && !defined(ASCENDC_TIME_STAMP_ON) && (!defined(ASCENDC_OOM) || ASCENDC_OOM == 0)
        GM_ADDR pAddr = workspace;
#else
        GM_ADDR pAddr = GetRawWorkspace(workspace);
#endif

        GlobalTensor<int8_t> x1Gm, x2Gm;
        GlobalTensor<int32_t> pGm;
        x1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1));
        x2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2));
        pGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pAddr));

        const uint32_t al1Elems = TX1 ? (k32 * m32) : (m16 * k32);
        const uint32_t bl1Elems = TX2 ? (n16 * k32) : (k32 * n32);
        const uint32_t l0aElems = m16 * k32;
        const uint32_t l0bElems = k32 * (TX2 ? n16 : n32);
        const uint32_t l0cElems = m16 * mmN16;

        LocalTensor<int8_t> l1A(TPosition::A1, 0U, al1Elems);
        LocalTensor<int8_t> l1B(TPosition::B1, al1Elems, bl1Elems);
        LocalTensor<int8_t> l0A(TPosition::A2, 0U, l0aElems);
        LocalTensor<int8_t> l0B(TPosition::B2, 0U, l0bElems);
        LocalTensor<int32_t> l0C(TPosition::CO1, 0U, l0cElems);

        const uint32_t dAUse = TX1 ? M : K;
        Nd2NzParams pA{1U, static_cast<uint16_t>(TX1 ? K : M), static_cast<uint16_t>(dAUse),
            0U, static_cast<uint16_t>(dAUse), static_cast<uint16_t>(TX1 ? k32 : m16), 1U, 0U};

        const uint32_t dBUse = TX2 ? K : N;
        Nd2NzParams pB{1U, static_cast<uint16_t>(TX2 ? N : K), static_cast<uint16_t>(dBUse),
            0U, static_cast<uint16_t>(dBUse), static_cast<uint16_t>(TX2 ? n16 : k32), 1U, 0U};

        const uint32_t blockUseM = m16 >> 4U;
        DataCopy(l1A, x1Gm, pA);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        DataCopy(l1B, x2Gm, pB);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
        uint32_t s1Bits = 0U, s2Bits = 0U;
        if (ReadScaleBitsCheckZero(x1Scale, x2Scale, s1Bits, s2Bits)) {
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
            return;
        }
        LoadDirectSmallL0A(l0A, l1A, TX1, m32, k32, blockUseM, k32 >> 5U);
        LoadDirectSmallL0B(l0B, l1B, TX2, n16, n32, k32);

        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);

        MmadParams mmadParams;
        mmadParams.m = static_cast<uint16_t>(M);
        mmadParams.n = static_cast<uint16_t>(mmN);
        mmadParams.k = static_cast<uint16_t>(K);
        mmadParams.unitFlag = 3U;
        mmadParams.cmatrixSource = false;
        mmadParams.cmatrixInitVal = true;
        Mmad(l0C, l0A, l0B, mmadParams);
        FixpipeParamsV220 fixParams;
        fixParams.nSize = static_cast<uint16_t>(N);
        fixParams.mSize = static_cast<uint16_t>(M);
        fixParams.srcStride = static_cast<uint16_t>(m16);
        fixParams.dstStride = N;
        fixParams.quantPre = QuantMode_t::NoQuant;
        fixParams.reluEn = false;
        fixParams.ndNum = 1U;
        fixParams.unitFlag = 3U;
        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(pGm, l0C, fixParams);
        CrossCoreSetFlag<0x2, PIPE_FIX>(8);
        return;
    }

    if ASCEND_IS_AIV {
#if defined(__DAV_C220__) || defined(__DAV_C220_VEC__)
        if (get_block_idx() != 0) {
            return;
        }
        const uint32_t subId = static_cast<uint32_t>(get_subblockid());
#else
        const uint32_t aivBlk = static_cast<uint32_t>(GetBlockIdx());
        if (aivBlk >= 2U) {
            return;
        }
        const uint32_t subId = aivBlk;
#endif
        if (subId != 0U) {
            return;
        }
        const __gm__ uint64_t* t64 = reinterpret_cast<const __gm__ uint64_t*>(tiling);
        const uint32_t M = static_cast<uint32_t>(t64[0]);
        const uint32_t N = static_cast<uint32_t>(t64[1]);
        const uint32_t mn = M * N;

        uint32_t s1Bits = 0U, s2Bits = 0U;
        const bool isZeroScale = ReadScaleBitsCheckZero(x1Scale, x2Scale, s1Bits, s2Bits);
        if (isZeroScale) {
            GlobalTensor<int8_t> yGm;
            yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y));
            LocalTensor<int8_t> ubI8(TPosition::VECCALC, 0U, 4096U);
            LocalTensor<int32_t> ubZeroI32(TPosition::VECCALC, 0U, 1024U);
            LocalTensor<float> ubScalar(TPosition::VECCALC, 4096U, 128U);
            WriteYScaleNoWait(yScale, 1.0f, ubScalar);
            Duplicate(ubZeroI32, 0, 1024U);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            if ((mn & 31U) == 0U) {
                DataCopy(yGm, ubI8, mn);
            } else {
                DataCopyPad(yGm, ubI8, {1U, mn, 0U, 0U, 0U});
            }
            SetFlag<HardEvent::MTE3_S>(0);
            WaitFlag<HardEvent::MTE3_S>(0);
            FinishYScaleWait();
            return;
        }

#if (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0)) && \
    !defined(ASCENDC_DUMP) && !defined(ASCENDC_TIME_STAMP_ON) && (!defined(ASCENDC_OOM) || ASCENDC_OOM == 0)
        GM_ADDR pAddr = workspace;
#else
        GM_ADDR pAddr = GetRawWorkspace(workspace);
#endif

        constexpr uint32_t CHUNK = 4096U;
        GlobalTensor<int32_t> pGm;
        GlobalTensor<int8_t> yGm;
        pGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pAddr));
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y));

        LocalTensor<int32_t> ubP(TPosition::VECCALC, 256U, CHUNK);
        LocalTensor<float> ubT1(TPosition::VECCALC, 16896U, CHUNK);
        LocalTensor<float> ubT2(TPosition::VECCALC, 33536U, CHUNK);
        LocalTensor<float> ubZ(TPosition::VECCALC, 49920U, CHUNK);
        LocalTensor<half> ubH(TPosition::VECCALC, 66560U, CHUNK);
        LocalTensor<half> ubU(TPosition::VECCALC, 75008U, CHUNK);
        LocalTensor<int8_t> ubI8(TPosition::VECCALC, 83968U, CHUNK);
        LocalTensor<int32_t> ubZeroI32(TPosition::VECCALC, 83968U, 1024U);
        LocalTensor<float> ubOne(TPosition::VECCALC, 88320U, 64U);
        LocalTensor<float> ubScalar(TPosition::VECCALC, 88576U, 64U);
        LocalTensor<float> ubTmp(TPosition::VECCALC, 89088U, 128U);

        const uint32_t myElems = mn;
        const uint32_t cnt = (myElems + 127U) & ~127U;

        Duplicate(ubOne, 1.0f, 8U);
        if (myElems < cnt) {
            Duplicate(ubT1[cnt - 128U], 0.0f, 128U);
        }
        const float mergedScale = MergedScaleFromBits(s1Bits, s2Bits);
        PipeBarrier<PIPE_V>();
        SetFullVecMask();

        CrossCoreWaitFlag(8);
        DataCopy(ubP, pGm, (myElems + 7U) & ~7U);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);

        if (myElems == cnt) {
            RawCastI32ToF32NoMask(ubT1, ubP, cnt);
            RawFastBar32(cnt);
        } else {
            Cast(ubT1, ubP, RoundMode::CAST_NONE, myElems);
            PipeBarrier<PIPE_V>();
            SetFullVecMask();
        }
        ComputeTileSigmoidMulPreRaw(ubT1, ubZ, ubH, mergedScale, cnt);
        ComputeTileSigmoidMulPostRaw(ubT1, ubT2, ubZ, ubOne, ubH, ubU, cnt);
        RawCastF16ToF32NoMask(ubT1, ubU, cnt);
        RawAbsF16NoMask(ubH, ubU, cnt);
        PipeBarrier<PIPE_V>();

        LocalTensor<half> ubTmpH = ubTmp.ReinterpretCast<half>();
        const uint32_t hReps = cnt >> 7U;
        WholeReduceMax<half>(ubTmpH, ubH, 128, static_cast<int32_t>(hReps), 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        if (hReps > 1U) {
            PipeBarrier<PIPE_V>();
            uint64_t hm[2] = {(hReps >= 64U) ? ~0ULL : ((1ULL << hReps) - 1ULL), 0ULL};
            WholeReduceMax<half>(ubTmpH, ubTmpH, hm, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        }

        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        const float globalMax = static_cast<float>(ubTmpH.GetValue(0));
        SetFullVecMask();

        float yScaleVal = 1.0f, invScaleAdj = 1.0f;
        bool useMulQuant = false;
        ComputeFastQuantParams(globalMax, yScaleVal, invScaleAdj, useMulQuant);
        WriteYScaleNoWait(yScale, yScaleVal, ubScalar);

        if (globalMax == 0.0f) {
            Duplicate(ubZeroI32, 0, cnt >> 2U);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(0);
        } else {
            if (useMulQuant) {
                QuantizeMulFromF32Raw(ubI8, ubT1, ubZ, ubH, invScaleAdj, cnt);
            } else {
                QuantizeExactFromF32(ubI8, ubT1, ubZ, ubT2, ubH, yScaleVal, cnt);
            }
            SetFlag<HardEvent::V_MTE3>(0);
        }

        WaitFlag<HardEvent::V_MTE3>(0);
        if ((myElems & 31U) == 0U) {
            DataCopy(yGm, ubI8, myElems);
        } else {
            DataCopyPad(yGm, ubI8, {1U, myElems, 0U, 0U, 0U});
        }
        SetFlag<HardEvent::MTE3_S>(0);
        WaitFlag<HardEvent::MTE3_S>(0);
        FinishYScaleWait();
    }
}

__aicore__ inline void PadMatrixGeneral2DAiv(
    GM_ADDR src, GM_ADDR dst, uint32_t R, uint32_t C, uint32_t RPad, uint32_t CPad,
    uint32_t aivIdx, uint32_t aivNum)
{
    if (CPad <= 4096U) {
        PadMatrixToL2Aiv(src, dst, R, C, RPad, CPad, aivIdx, aivNum);
        return;
    }
    GlobalTensor<int8_t> srcGm, dstGm;
    srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(src));
    dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(dst));

    LocalTensor<int32_t> ubZeroI32(TPosition::VECCALC, 0U, 4096U);
    LocalTensor<int8_t> ubZeroI8(TPosition::VECCALC, 0U, 16384U);
    LocalTensor<int32_t> ubBufI32(TPosition::VECCALC, 16384U, 4096U);
    LocalTensor<int8_t> ubBufI8(TPosition::VECCALC, 16384U, 16384U);
    Duplicate(ubZeroI32, 0, 4096U);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);

    for (uint32_t r = R + aivIdx; r < RPad; r += aivNum) {
        for (uint32_t cOff = 0U; cOff < CPad; cOff += 16384U) {
            const uint32_t blkBytes = (CPad - cOff > 16384U) ? 16384U : (CPad - cOff);
            DataCopy(dstGm[static_cast<uint64_t>(r) * CPad + cOff], ubZeroI8, blkBytes);
        }
    }
    SetFlag<HardEvent::MTE3_S>(0);
    WaitFlag<HardEvent::MTE3_S>(0);

    uint32_t myR0 = 0U, myRows = 0U;
    SplitUnits(aivIdx, aivNum, R, myR0, myRows);
    for (uint32_t r = myR0; r < myR0 + myRows; ++r) {
        for (uint32_t cOff = 0U; cOff < CPad; cOff += 16384U) {
            const uint32_t dstBytes = (CPad - cOff > 16384U) ? 16384U : (CPad - cOff);
            if (cOff >= C) {
                DataCopy(dstGm[static_cast<uint64_t>(r) * CPad + cOff], ubZeroI8, dstBytes);
            } else {
                const uint32_t validC = (C - cOff > 16384U) ? 16384U : (C - cOff);
                if (validC == dstBytes) {
                    DataCopy(ubBufI8, srcGm[static_cast<uint64_t>(r) * C + cOff], dstBytes);
                } else {
                    Duplicate(ubBufI32, 0, dstBytes >> 2U);
                    PipeBarrier<PIPE_V>();
                    SetFlag<HardEvent::V_MTE2>(0);
                    WaitFlag<HardEvent::V_MTE2>(0);
                    const uint8_t rPad = static_cast<uint8_t>(((validC + 31U) & ~31U) - validC);
                    DataCopyPad(ubBufI8, srcGm[static_cast<uint64_t>(r) * C + cOff],
                        {1U, validC, 0U, 0U, 0U}, DataCopyPadExtParams<int8_t>{rPad > 0U, 0U, rPad, 0});
                }
                SetFlag<HardEvent::MTE2_MTE3>(0);
                WaitFlag<HardEvent::MTE2_MTE3>(0);
                DataCopy(dstGm[static_cast<uint64_t>(r) * CPad + cOff], ubBufI8, dstBytes);
                SetFlag<HardEvent::MTE3_MTE2>(0);
                WaitFlag<HardEvent::MTE3_MTE2>(0);
            }
        }
    }
}

__aicore__ inline void LoadGeneralNd2Nz(
    const LocalTensor<int8_t>& dstL1, const GlobalTensor<int8_t>& srcGm,
    uint64_t baseOff, uint32_t rows, uint32_t cols, uint32_t srcStride, uint32_t dstC0Stride)
{
    if (srcStride < 65536U) {
        Nd2NzParams p{1U, static_cast<uint16_t>(rows), static_cast<uint16_t>(cols),
            0U, static_cast<uint16_t>(srcStride), static_cast<uint16_t>(dstC0Stride), 1U, 0U};
        DataCopy(dstL1, srcGm[baseOff], p);
    } else {
        Nd2NzParams pRow{1U, 1U, static_cast<uint16_t>(cols),
            0U, static_cast<uint16_t>(cols), static_cast<uint16_t>(dstC0Stride), 1U, 0U};
        for (uint32_t r = 0U; r < rows; ++r) {
            DataCopy(dstL1[r * 32U], srcGm[baseOff + static_cast<uint64_t>(r) * srcStride], pRow);
        }
    }
}

template <bool TX1, bool TX2>
__aicore__ __attribute__((noinline)) static void RunGeneralTiledFallback(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR x1Scale, GM_ADDR x2Scale,
    GM_ADDR y, GM_ADDR yScale, GM_ADDR workspace,
    const QmsArgs& tdIn)
{
    const uint32_t M = tdIn.m;
    const uint32_t K = tdIn.k;
    const uint32_t N = tdIn.n;
    const uint32_t mPad = tdIn.mPad;
    const uint32_t kPad = tdIn.kPad;
    const uint32_t nPad = tdIn.nPad;
    const uint32_t usedAic = tdIn.usedAic;
    const uint32_t aivNum = usedAic * 2U;
    const bool usePad = (tdIn.padCube != 0U);

    uint32_t s1Bits = 0U, s2Bits = 0U;
    if (ReadScaleBitsCheckZero(x1Scale, x2Scale, s1Bits, s2Bits)) {
        if ASCEND_IS_AIV {
            const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
            if (aivIdx < aivNum) {
                LocalTensor<float> ubScalar(TPosition::VECCALC, 16384U, 128U);
                if (aivIdx == 0U) {
                    WriteYScaleNoWait(yScale, 1.0f, ubScalar);
                }
                uint64_t myStart = 0ULL, myCount = 0ULL;
                ComputeAligned1DRange(static_cast<uint64_t>(M) * N, aivIdx, aivNum, myStart, myCount);
                GlobalTensor<int8_t> yGm;
                yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y));
                LocalTensor<int32_t> ubZ(TPosition::VECCALC, 0U, 2048U);
                LocalTensor<int8_t> ubI8(TPosition::VECCALC, 0U, 8192U);
                Duplicate(ubZ, 0, 2048U);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                for (uint64_t done = 0ULL; done < myCount; done += 8192ULL) {
                    const uint32_t cnt = (myCount - done > 8192ULL) ? 8192U : static_cast<uint32_t>(myCount - done);
                    DataCopyPad(yGm[myStart + done], ubI8, {1U, cnt, 0U, 0U, 0U});
                }
                if (aivIdx == 0U) {
                    FinishYScaleWait();
                }
                SetFlag<HardEvent::MTE3_S>(0);
                WaitFlag<HardEvent::MTE3_S>(0);
            }
        }
        return;
    }

    GM_ADDR baseWs = GetRawWorkspace(workspace);
    GM_ADDR x1Use = usePad ? baseWs : x1;
    GM_ADDR x2Use = usePad ? (baseWs + GetX2PadOffsetBytes(tdIn)) : x2;
    GM_ADDR pAddr = baseWs + GetPOffsetBytes(tdIn);
    GM_ADDR uAddr = baseWs + GetUOffsetBytes(tdIn);
    GM_ADDR amaxAddr = baseWs + GetAmaxOffsetBytes(tdIn);

    if (usePad) {
        if ASCEND_IS_AIV {
            const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
            if (aivIdx < aivNum) {
                if constexpr (!TX1) {
                    PadMatrixGeneral2DAiv(x1, x1Use, M, K, mPad, kPad, aivIdx, aivNum);
                } else {
                    PadMatrixGeneral2DAiv(x1, x1Use, K, M, kPad, mPad, aivIdx, aivNum);
                }
                PipeBarrier<PIPE_ALL>();
                if constexpr (!TX2) {
                    PadMatrixGeneral2DAiv(x2, x2Use, K, N, kPad, nPad, aivIdx, aivNum);
                } else {
                    PadMatrixGeneral2DAiv(x2, x2Use, N, K, nPad, kPad, aivIdx, aivNum);
                }
                SyncAllAivToAllAic_Aiv();
            }
        }
        if ASCEND_IS_AIC {
            const uint32_t blkIdx = static_cast<uint32_t>(GetBlockIdx());
            if (blkIdx < usedAic) {
                SyncAllAivToAllAic_Aic();
            }
        }
    }

    if ASCEND_IS_AIC {
        const uint32_t blkIdx = static_cast<uint32_t>(GetBlockIdx());
        if (blkIdx < usedAic) {
            GlobalTensor<int8_t> x1Gm, x2Gm;
            GlobalTensor<int32_t> pGm;
            x1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1Use));
            x2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2Use));
            pGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pAddr));

            const uint32_t mCnt = tdIn.mTotalCnt;
            const uint32_t nCnt = tdIn.nTotalCnt;
            const uint32_t totalTiles = tdIn.totalBlock;

            LocalTensor<int8_t> l1A(TPosition::A1, 0U, 16384U);
            LocalTensor<int8_t> l1B(TPosition::B1, 16384U, 16384U);
            LocalTensor<int8_t> l0A(TPosition::A2, 0U, 16384U);
            LocalTensor<int8_t> l0B(TPosition::B2, 0U, 16384U);
            LocalTensor<int32_t> l0C(TPosition::CO1, 0U, 4096U);

            for (uint32_t task = blkIdx; task < totalTiles; task += usedAic) {
                const uint32_t mIdx = task % mCnt;
                const uint32_t nIdx = ((task / mCnt) + mIdx) % nCnt;
                const uint32_t mOff = mIdx * 64U;
                const uint32_t nOff = nIdx * 64U;

                for (uint32_t kOff = 0U; kOff < kPad; kOff += 256U) {
                    const uint32_t curK = (kPad - kOff > 256U) ? 256U : (kPad - kOff);
                    const uint32_t kC0 = curK >> 5U;
                    const bool notFirstStep = (kOff > 0U) || (task != blkIdx);
                    const bool hasNextStep = (kOff + 256U < kPad) || (task + usedAic < totalTiles);

                    if (notFirstStep) {
                        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                    }
                    if constexpr (!TX1) {
                        LoadGeneralNd2Nz(l1A, x1Gm, static_cast<uint64_t>(mOff) * kPad + kOff, 64U, curK, kPad, 64U);
                    } else {
                        LoadGeneralNd2Nz(l1A, x1Gm, static_cast<uint64_t>(kOff) * mPad + mOff, curK, 64U, mPad, curK);
                    }
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

                    if constexpr (!TX2) {
                        LoadGeneralNd2Nz(l1B, x2Gm, static_cast<uint64_t>(kOff) * nPad + nOff, curK, 64U, nPad, curK);
                    } else {
                        LoadGeneralNd2Nz(l1B, x2Gm, static_cast<uint64_t>(nOff) * kPad + kOff, 64U, curK, kPad, 64U);
                    }
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);

                    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                    if constexpr (!TX1) {
                        LoadData2DParams pLA{0U, static_cast<uint8_t>(kC0), 4U, 0U, 0U, false, 0U};
                        for (uint32_t mi = 0U; mi < 4U; ++mi) {
                            LoadData(l0A[mi * kC0 * 512U], l1A[mi * 512U], pLA);
                        }
                    } else {
                        LoadData2dTransposeParams pLA{0U, static_cast<uint8_t>(kC0), 1U, 0U, static_cast<uint16_t>(kC0 - 1U), 0U};
                        LoadDataWithTranspose(l0A[0U], l1A[0U], pLA);
                        LoadDataWithTranspose(l0A[kC0 * 1024U], l1A[curK * 32U], pLA);
                    }

                    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                    if constexpr (!TX2) {
                        LoadData2dTransposeParams pLB{0U, 2U, static_cast<uint16_t>(kC0), 1U, 0U, 0U};
                        for (uint32_t ki = 0U; ki < kC0; ++ki) {
                            LoadDataWithTranspose(l0B[ki * 2048U], l1B[ki * 1024U], pLB);
                        }
                    } else {
                        LoadData2DParams pLB{0U, static_cast<uint8_t>(kC0 * 4U), 1U, 0U, 0U, false, 0U};
                        LoadData(l0B, l1B, pLB);
                    }
                    if (hasNextStep) {
                        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                    }
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);

                    if (kOff == 0U && task != blkIdx) {
                        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
                    }
                    MmadParams mm{64U, 64U, static_cast<uint16_t>(curK), 0U, false, (kOff == 0U)};
                    Mmad(l0C, l0A, l0B, mm);
                    if (hasNextStep) {
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                    }
                }
                SetFlag<HardEvent::M_FIX>(EVENT_ID0);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID0);

                FixpipeParamsV220 fx;
                fx.nSize = 64U;
                fx.mSize = 64U;
                fx.srcStride = 64U;
                fx.dstStride = nPad;
                fx.quantPre = QuantMode_t::NoQuant;
                fx.reluEn = false;
                fx.ndNum = 1U;
                fx.unitFlag = 0U;
                Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                    pGm[static_cast<uint64_t>(mOff) * nPad + nOff], l0C, fx);
                if (task + usedAic < totalTiles) {
                    SetFlag<HardEvent::FIX_M>(EVENT_ID0);
                }
            }
            SyncAllAicToAllAiv_Aic();
        }
        return;
    }

    if ASCEND_IS_AIV {
        const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
        if (aivIdx < aivNum) {
            const float mergedScale = MergedScaleFromBits(s1Bits, s2Bits);
            SyncAllAicToAllAiv_Aiv();

            uint32_t myR0 = 0U, myRows = 0U;
            SplitUnits(aivIdx, aivNum, M, myR0, myRows);

            GlobalTensor<int32_t> pGm;
            GlobalTensor<half> uGm;
            GlobalTensor<int8_t> yGm;
            pGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pAddr));
            uGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(uAddr));
            yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y));

            constexpr uint32_t CHUNK = 4096U;
            LocalTensor<int32_t> ubP(TPosition::VECCALC, 0U, CHUNK);
            LocalTensor<float> ubT1(TPosition::VECCALC, 16640U, CHUNK);
            LocalTensor<float> ubT2(TPosition::VECCALC, 33280U, CHUNK);
            LocalTensor<float> ubZ(TPosition::VECCALC, 49920U, CHUNK);
            LocalTensor<float> ubOne(TPosition::VECCALC, 66560U, CHUNK);
            LocalTensor<half> ubH(TPosition::VECCALC, 83200U, CHUNK);
            LocalTensor<half> ubU(TPosition::VECCALC, 91648U, CHUNK);
            LocalTensor<half> ubAccMaxH(TPosition::VECCALC, 100096U, CHUNK);
            LocalTensor<int8_t> ubI8(TPosition::VECCALC, 108544U, CHUNK);
            LocalTensor<int32_t> ubZeroI32(TPosition::VECCALC, 108544U, 1024U);
            LocalTensor<float> ubScalar(TPosition::VECCALC, 113152U, 128U);
            LocalTensor<float> ubTmp(TPosition::VECCALC, 113664U, 128U);
            const DataCopyPadExtParams<int32_t> padI32{false, 0U, 0U, 0};

            Duplicate(ubOne, 1.0f, 8U);
            Duplicate(ubAccMaxH, static_cast<half>(0.0f), CHUNK);
            PipeBarrier<PIPE_V>();

            SetFlag<HardEvent::V_MTE2>(0);
            for (uint32_t r = myR0; r < myR0 + myRows; ++r) {
                for (uint32_t cOff = 0U; cOff < N; cOff += CHUNK) {
                    const uint32_t validC = (N - cOff > CHUNK) ? CHUNK : (N - cOff);
                    const uint32_t cnt = (validC + 127U) & ~127U;
                    const uint32_t storeU = (validC + 63U) & ~63U;
                    WaitFlag<HardEvent::V_MTE2>(0);
                    if (validC < cnt) {
                        Duplicate(ubP, 0, cnt);
                        PipeBarrier<PIPE_V>();
                        SetFlag<HardEvent::V_MTE2>(0);
                        WaitFlag<HardEvent::V_MTE2>(0);
                    }
                    if ((validC & 7U) == 0U) {
                        DataCopy(ubP, pGm[static_cast<uint64_t>(r) * nPad + cOff], validC);
                    } else {
                        DataCopyPad(ubP, pGm[static_cast<uint64_t>(r) * nPad + cOff],
                            {1U, validC * 4U, 0U, 0U, 0U}, padI32);
                    }
                    SetFlag<HardEvent::MTE2_V>(0);
                    WaitFlag<HardEvent::MTE2_V>(0);

                    Cast(ubT1, ubP, RoundMode::CAST_NONE, cnt);
                    SetFlag<HardEvent::V_MTE2>(0);
                    PipeBarrier<PIPE_V>();
                    ComputeTileSigmoidMul(ubT1, ubT2, ubZ, ubOne, ubH, ubU, mergedScale, cnt);
                    Abs(ubH, ubU, cnt);
                    PipeBarrier<PIPE_V>();
                    Max(ubAccMaxH, ubAccMaxH, ubH, cnt);
                    SetFlag<HardEvent::V_MTE3>(0);
                    WaitFlag<HardEvent::V_MTE3>(0);
                    DataCopy(uGm[static_cast<uint64_t>(r) * nPad + cOff], ubU, storeU);
                    SetFlag<HardEvent::MTE3_V>(0);
                    WaitFlag<HardEvent::MTE3_V>(0);
                }
            }
            WaitFlag<HardEvent::V_MTE2>(0);
            PipeBarrier<PIPE_V>();

            LocalTensor<half> ubTmpH = ubTmp.ReinterpretCast<half>();
            ReduceHalfTile(ubTmpH, ubAccMaxH, CHUNK);
            const float globalMax = MergeHalfMax(amaxAddr, ubTmpH, aivIdx, aivNum, ubP);

            float yScaleVal = 1.0f, invScaleAdj = 1.0f;
            bool useMulQuant = false;
            ComputeFastQuantParams(globalMax, yScaleVal, invScaleAdj, useMulQuant);
            if (aivIdx == 0U) {
                WriteYScaleNoWait(yScale, yScaleVal, ubScalar);
            }

            if (globalMax == 0.0f) {
                Duplicate(ubZeroI32, 0, 1024U);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                const uint64_t myStart = static_cast<uint64_t>(myR0) * N;
                const uint64_t myCount = static_cast<uint64_t>(myRows) * N;
                for (uint64_t done = 0ULL; done < myCount; done += CHUNK) {
                    const uint32_t outC = (myCount - done > CHUNK) ? CHUNK : static_cast<uint32_t>(myCount - done);
                    DataCopyPad(yGm[myStart + done], ubI8, {1U, outC, 0U, 0U, 0U});
                }
            } else {
                SetFlag<HardEvent::V_MTE2>(0);
                for (uint32_t r = myR0; r < myR0 + myRows; ++r) {
                    for (uint32_t cOff = 0U; cOff < N; cOff += CHUNK) {
                        const uint32_t validC = (N - cOff > CHUNK) ? CHUNK : (N - cOff);
                        const uint32_t cnt = (validC + 127U) & ~127U;
                        const uint32_t loadU = (validC + 63U) & ~63U;
                        WaitFlag<HardEvent::V_MTE2>(0);
                        DataCopy(ubU, uGm[static_cast<uint64_t>(r) * nPad + cOff], loadU);
                        SetFlag<HardEvent::MTE2_V>(0);
                        WaitFlag<HardEvent::MTE2_V>(0);
                        if (useMulQuant) {
                            QuantizeMulFromF16Fast(ubI8, ubU, ubT1, ubZ, ubH, invScaleAdj, cnt);
                        } else {
                            QuantizeExactFromF16(ubI8, ubU, ubT1, ubZ, ubT2, ubH, yScaleVal, cnt);
                        }
                        SetFlag<HardEvent::V_MTE2>(0);
                        SetFlag<HardEvent::V_MTE3>(0);
                        WaitFlag<HardEvent::V_MTE3>(0);
                        DataCopyPad(yGm[static_cast<uint64_t>(r) * N + cOff], ubI8, {1U, validC, 0U, 0U, 0U});
                        SetFlag<HardEvent::MTE3_V>(0);
                        WaitFlag<HardEvent::MTE3_V>(0);
                    }
                }
                WaitFlag<HardEvent::V_MTE2>(0);
            }
            if (aivIdx == 0U) {
                FinishYScaleWait();
            }
            SetFlag<HardEvent::MTE3_S>(0);
            WaitFlag<HardEvent::MTE3_S>(0);
        }
    }
}

__aicore__ __attribute__((noinline)) static void RunGeneralTiledFallbackRuntime(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR x1Scale, GM_ADDR x2Scale,
    GM_ADDR y, GM_ADDR yScale, GM_ADDR workspace,
    const QmsArgs& tdIn)
{
    if (tdIn.tx1 == 0U) {
        if (tdIn.tx2 == 0U) {
            RunGeneralTiledFallback<false, false>(x1, x2, x1Scale, x2Scale, y, yScale, workspace, tdIn);
        } else {
            RunGeneralTiledFallback<false, true>(x1, x2, x1Scale, x2Scale, y, yScale, workspace, tdIn);
        }
    } else {
        if (tdIn.tx2 == 0U) {
            RunGeneralTiledFallback<true, false>(x1, x2, x1Scale, x2Scale, y, yScale, workspace, tdIn);
        } else {
            RunGeneralTiledFallback<true, true>(x1, x2, x1Scale, x2Scale, y, yScale, workspace, tdIn);
        }
    }
}

}
#endif
