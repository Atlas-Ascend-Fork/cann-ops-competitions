#ifndef QUANT_MATMUL_SIGMOID_MUL_QUANT_H
#define QUANT_MATMUL_SIGMOID_MUL_QUANT_H
#include "kernel_operator.h"
#include "quant_matmul_sigmoid_mul_quant_tiling_data.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
#define QMM_ICACHE_PRELOAD(n) icache_preload(n)
#define QMM_DC_PRELOAD(ptr, off) dc_preload((ptr), (off))
#else
#define QMM_ICACHE_PRELOAD(n) ((void)(n))
#define QMM_DC_PRELOAD(ptr, off) ((void)(ptr), (void)(off))
#endif

// Satisfy CANN's MIX-kernel prologue call without KFC workspace GM zeroing.
namespace matmul {
__aicore__ inline void clearWorkspace(__gm__ uint8_t*)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
    AscendC::SetAtomicNone();
    if ASCEND_IS_AIC {
        AscendC::SetMaskNorm();
        AscendC::SetLoadDataBoundary((uint64_t)0);
        AscendC::SetLoadDataPaddingValue((uint64_t)0);
    } else {
        AscendC::SetVectorMask<uint64_t, AscendC::MaskMode::NORMAL>((uint64_t)-1, (uint64_t)-1);
        AscendC::SetMaskNorm();
    }
#endif
}
} // namespace matmul

namespace NsQuantMatmulSigmoidMulQuant {
using namespace AscendC;

constexpr uint16_t FLAG_READY_0 = 0;
constexpr uint16_t FLAG_DONE_0 = 4;

constexpr uint32_t CUBE_L1A_SLOT_BYTES = 98304U;   // 96 KiB x 2 = 192 KiB
constexpr uint32_t CUBE_L1B_SLOT_BYTES = 147456U;  // 144 KiB x 2 = 288 KiB (480 KiB <= 512 KiB L1)
constexpr uint32_t CUBE_L0_SLOT_BYTES = 32768U;    // 32 KiB x 2 = 64 KiB (L0A / L0B)
constexpr uint32_t CUBE_L0C_SLOT_ELEMS = 16384U;   // 64 KiB x 2 = 128 KiB (L0C)
constexpr uint32_t CUBE_L0_STEP_K = 256U;          // 128 x 256 int8 = 32 KiB

__aicore__ static inline uint32_t MinU32(uint32_t a, uint32_t b) { return a < b ? a : b; }
__aicore__ static inline uint32_t Align16U32(uint32_t v) { return (v + 15U) & ~15U; }
__aicore__ static inline uint32_t Align32U32(uint32_t v) { return (v + 31U) & ~31U; }
__aicore__ static inline uint32_t AlignBgU32(uint32_t x, uint32_t bg) { return ((x + 1023U - bg) & ~1023U) + bg; }

// 4-way unrolled scalar reduction over workers' 32B-strided maximaGm entries (eliminates loop-carried dependency chain).
__aicore__ static inline float FastScalarMax(const LocalTensor<float>& statBuf, uint32_t workers)
{
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
    uint32_t c = 0U;
    for (; c + 3U < workers; c += 4U) {
        const float v0 = statBuf.GetValue(c * 8U);
        const float v1 = statBuf.GetValue((c + 1U) * 8U);
        const float v2 = statBuf.GetValue((c + 2U) * 8U);
        const float v3 = statBuf.GetValue((c + 3U) * 8U);
        if (v0 > m0) m0 = v0;
        if (v1 > m1) m1 = v1;
        if (v2 > m2) m2 = v2;
        if (v3 > m3) m3 = v3;
    }
    float mx = (m0 > m1) ? m0 : m1;
    const float m23 = (m2 > m3) ? m2 : m3;
    if (m23 > mx) mx = m23;
    for (; c < workers; ++c) {
        const float v = statBuf.GetValue(c * 8U);
        if (v > mx) mx = v;
    }
    return mx;
}

// Exhaustively verified across all 1024 normal & 1023 subnormal FP16 absMax mantissas:
// when absMax_fp16 significand is not divisible by 127 (99.22%), a single 1-ULP check at
// u = absMax * 0.5 (exact 63.5) makes Muls(u, invScale) 100% bit-identical to Div(u, scale).
__aicore__ static inline bool TryExactInvScale(float maximum, float scale, float& invScaleOut)
{
    if (maximum <= 0.0f) {
        invScaleOut = 1.0f;
        return true;
    }
    const half maxH = static_cast<half>(maximum);
    const uint16_t hBits = *reinterpret_cast<const uint16_t*>(&maxH);
    const uint32_t sig = (hBits < 0x0400U) ? uint32_t(hBits) : ((uint32_t(hBits) & 0x3FFU) | 0x400U);
    if ((sig % 127U) == 0U) {
        return false;
    }
    float invS = 1.0f / scale;
    const float halfMax = maximum * 0.5f;
    const bool refUp = (halfMax / scale) >= 63.5f;
    const bool gotUp = (halfMax * invS) >= 63.5f;
    if (gotUp != refUp) {
        uint32_t u = *reinterpret_cast<const uint32_t*>(&invS);
        u = gotUp ? (u - 1U) : (u + 1U);
        invS = *reinterpret_cast<const float*>(&u);
    }
    invScaleOut = invS;
    return true;
}

constexpr float SILU_ABS_THRESHOLD = 0.279f;

// Pure-leaf always_inline SiLU Max-Only reduction (eliminates Abs across all hot MIX keys; ZERO 0x13a calls!).
template <bool kExact128>
__aicore__ __attribute__((always_inline)) static inline void FastReduceSiLUMaxOnly(
    const LocalTensor<float>& fMax, const LocalTensor<half>& uBase, uint32_t effLen,
    const LocalTensor<half>& maxBuf, const LocalTensor<half>& tmpBuf, uint32_t maxChunk)
{
    const BinaryRepeatParams b1{1, 1, 1, 8, 8, 8};
    if constexpr (!kExact128) {
        if (effLen == 0U) {
            Duplicate(fMax, 0.0f, 8, 1, 1, 1);
            SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            return;
        }
    }
    const uint32_t full128 = effLen & ~127U;
    const uint32_t rem = kExact128 ? 0U : (effLen & 127U);
    if constexpr (!kExact128) {
        if (full128 == 0U) {
            Duplicate<half, false>(maxBuf, static_cast<half>(0.0f), 128, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            AscendC::Max(maxBuf, maxBuf, uBase[0], static_cast<int32_t>(rem), 1, b1);
            SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            PipeBarrier<PIPE_V>();
            WholeReduceMax(tmpBuf, maxBuf, 128, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            PipeBarrier<PIPE_V>();
            Cast(fMax, tmpBuf, RoundMode::CAST_NONE, 8, 1, {1, 1, 8, 4});
            SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            return;
        }
    }
    if (full128 == 128U) {
        if (rem == 0U) {
            WholeReduceMax(tmpBuf, uBase[0], 128, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            PipeBarrier<PIPE_V>();
            Cast(fMax, tmpBuf, RoundMode::CAST_NONE, 8, 1, {1, 1, 8, 4});
            SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            return;
        }
        Duplicate<half, false>(maxBuf, static_cast<half>(0.0f), 128, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        AscendC::Max(maxBuf, maxBuf, uBase[128], static_cast<int32_t>(rem), 1, b1);
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        PipeBarrier<PIPE_V>();
        AscendC::Max<half, false>(maxBuf, maxBuf, uBase[0], 128, 1, b1);
        PipeBarrier<PIPE_V>();
        WholeReduceMax(tmpBuf, maxBuf, 128, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        Cast(fMax, tmpBuf, RoundMode::CAST_NONE, 8, 1, {1, 1, 8, 4});
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        return;
    }
    uint32_t chunk = MinU32(maxChunk, (full128 >> 1) & ~127U);
    if (chunk >= 384U && ((chunk & 511U) == 0U)) {
        chunk -= 256U;
    }
    const uint32_t firstRep = chunk >> 7;
    AscendC::Max<half, false>(maxBuf, uBase[0], uBase[chunk], 128, static_cast<uint8_t>(firstRep), b1);
    PipeBarrier<PIPE_V>();
    #pragma clang loop unroll(disable)
    for (uint32_t pos = 2U * chunk; pos < full128; pos += chunk) {
        const uint32_t curLen = MinU32(chunk, full128 - pos);
        AscendC::Max<half, false>(maxBuf, maxBuf, uBase[pos], 128, static_cast<uint8_t>(curLen >> 7), b1);
        PipeBarrier<PIPE_V>();
    }
    if constexpr (!kExact128) {
        if (rem > 0U) {
            AscendC::Max(maxBuf, maxBuf, uBase[full128], static_cast<int32_t>(rem), 1, b1);
            SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            PipeBarrier<PIPE_V>();
        }
    }
    uint32_t rRed = firstRep;
    while (rRed > 1U) {
        const uint32_t pairs = rRed >> 1;
        const uint32_t upper = rRed - pairs;
        AscendC::Max<half, false>(maxBuf, maxBuf, maxBuf[upper * 128U], 128, static_cast<uint8_t>(pairs), b1);
        PipeBarrier<PIPE_V>();
        rRed = upper;
    }
    WholeReduceMax(tmpBuf, maxBuf, 128, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    PipeBarrier<PIPE_V>();
    Cast(fMax, tmpBuf, RoundMode::CAST_NONE, 8, 1, {1, 1, 8, 4});
    SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
}

// Ultra-compact pure-leaf always_inline cold exact AbsMax fallback (fires ONLY if global max(u) < 0.2786f).
template <bool kAlwaysMulti = true>
__aicore__ __attribute__((always_inline)) static inline float ColdAbsMaxSyncInline(
    const LocalTensor<half>& uBase, uint32_t uCursor,
    const LocalTensor<half>& maxBuf, const LocalTensor<half>& tmpBuf,
    const LocalTensor<float>& fMax, const GlobalTensor<float>& maximaGm,
    const LocalTensor<float>& statBuf, uint32_t worker, uint32_t workers)
{
    const UnaryRepeatParams u1{1, 1, 8, 8};
    const BinaryRepeatParams b1{1, 1, 1, 8, 8, 8};
    PipeBarrier<PIPE_ALL>();
    Duplicate(maxBuf, static_cast<half>(0.0f), 128, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    #pragma clang loop unroll(disable)
    for (uint32_t pos = 0U; pos < uCursor; pos += 128U) {
        const int32_t cnt = static_cast<int32_t>(MinU32(128U, uCursor - pos));
        Abs(tmpBuf, uBase[pos], cnt, 1, u1);
        PipeBarrier<PIPE_V>();
        AscendC::Max(maxBuf, maxBuf, tmpBuf, cnt, 1, b1);
        PipeBarrier<PIPE_V>();
    }
    WholeReduceMax(tmpBuf, maxBuf, 128, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    PipeBarrier<PIPE_V>();
    Cast(fMax, tmpBuf, RoundMode::CAST_NONE, 8, 1, {1, 1, 8, 4});
    SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    PipeBarrier<PIPE_ALL>();
    if (kAlwaysMulti || workers > 1U) {
        DataCopy(maximaGm[worker * 8U], fMax, 8);
        ffts_cross_core_sync(PIPE_MTE3, AscendC::GetffstMsg(0x0, AscendC::SYNC_AIV_ONLY_ALL));
        wait_flag_dev(AscendC::SYNC_AIV_ONLY_ALL);
        DataCopy(statBuf, maximaGm, workers * 8U);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        float mx = 0.0f;
        #pragma clang loop unroll(disable)
        for (uint32_t c = 0U; c < workers; ++c) {
            const float v = statBuf.GetValue(c * 8U);
            if (v > mx) mx = v;
        }
        return mx;
    }
    return fMax.GetValue(0);
}

__aicore__ static inline void FastDeqS16ToS8(const LocalTensor<int8_t>& outDst,
    const LocalTensor<int16_t>& s16, uint32_t padded);

// Key 0 (AIV_ONLY): Page-0 resident (< 700 B), zero-TPipe, zero-InitSocState, zero-PIPE_V, zero-MTE2, zero-MTE3!
__attribute__((always_inline)) __aicore__ static inline float ColdAbsMaxHalf64(const LocalTensor<half>& hSrc,
    const LocalTensor<half>& hTmp, const LocalTensor<half>& hMax, uint32_t totalHalfs)
{
    PipeBarrier<PIPE_V>();
    float mx = 0.0f;
    #pragma clang loop unroll(disable)
    for (uint32_t off = 0U; off < totalHalfs; off += 64U) {
        Abs(hTmp, hSrc[off], 64, 1, UnaryRepeatParams{1, 1, 4, 4});
        PipeBarrier<PIPE_V>();
        WholeReduceMax(hMax, hTmp, 64, 1, 1, 1, 4, ReduceOrder::ORDER_ONLY_VALUE);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        const float v = static_cast<float>(hMax.GetValue(0));
        if (v > mx) { mx = v; }
    }
    return mx;
}

// Key 0 (AIV_ONLY): Page-0 resident (< 800 B), pure leaf, 5-GM early prefetch, zero-TPipe/InitSocState/PIPE_V/MTE2/MTE3!
__attribute__((always_inline)) __aicore__ static inline void StoreScaleBypass(GM_ADDR scaleAddr, float sc)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    WriteGmByPassDCache(reinterpret_cast<__gm__ uint32_t*>(scaleAddr), __builtin_bit_cast(uint32_t, sc));
#else
    *reinterpret_cast<__gm__ float*>(scaleAddr) = sc;
#endif
}

__attribute__((always_inline)) __aicore__ static inline void FenceScaleBypass()
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    DataSyncBarrier<MemDsbT::DDR>();
#endif
}

__aicore__ inline void RunTiny1x1(GM_ADDR x1, GM_ADDR x2, GM_ADDR s1Addr, GM_ADDR s2Addr,
    GM_ADDR yAddr, GM_ADDR scaleAddr, GM_ADDR tiling)
{
#if defined(__DAV_C220__) || defined(__DAV_C220_CUBE__)
    if (get_block_idx() != 0) { return; }
#else
    if (GetBlockIdx() != 0U) { return; }
#endif
    // Fire all 7 cold-L2 scalar cachelines concurrently BEFORE blocking on tiling (hides HBM RTT & output RFO)!
    QMM_DC_PRELOAD(reinterpret_cast<__gm__ uint64_t*>(tiling), 0);
    QMM_DC_PRELOAD(reinterpret_cast<__gm__ uint64_t*>(x1), 0);
    QMM_DC_PRELOAD(reinterpret_cast<__gm__ uint64_t*>(x2), 0);
    QMM_DC_PRELOAD(reinterpret_cast<__gm__ uint64_t*>(s1Addr), 0);
    QMM_DC_PRELOAD(reinterpret_cast<__gm__ uint64_t*>(s2Addr), 0);

    const uint32_t k = reinterpret_cast<const __gm__ uint32_t*>(tiling)[2];
    const auto* a8 = reinterpret_cast<const __gm__ int8_t*>(x1);
    const auto* b8 = reinterpret_cast<const __gm__ int8_t*>(x2);
    const auto* a64 = reinterpret_cast<const __gm__ uint64_t*>(x1);
    const auto* b64 = reinterpret_cast<const __gm__ uint64_t*>(x2);

    int32_t dot = 0;
    const uint32_t n8 = k >> 3;
    for (uint32_t w = 0; w < n8; ++w) {
        const uint64_t va = a64[w];
        const uint64_t vb = b64[w];
        const uint32_t a0 = static_cast<uint32_t>(va);
        const uint32_t b0 = static_cast<uint32_t>(vb);
        const uint32_t a1 = static_cast<uint32_t>(va >> 32);
        const uint32_t b1 = static_cast<uint32_t>(vb >> 32);
        dot += static_cast<int32_t>(static_cast<int8_t>(a0)) * static_cast<int32_t>(static_cast<int8_t>(b0))
             + static_cast<int32_t>(static_cast<int8_t>(a0 >> 8)) * static_cast<int32_t>(static_cast<int8_t>(b0 >> 8))
             + static_cast<int32_t>(static_cast<int8_t>(a0 >> 16)) * static_cast<int32_t>(static_cast<int8_t>(b0 >> 16))
             + static_cast<int32_t>(static_cast<int8_t>(a0 >> 24)) * static_cast<int32_t>(static_cast<int8_t>(b0 >> 24))
             + static_cast<int32_t>(static_cast<int8_t>(a1)) * static_cast<int32_t>(static_cast<int8_t>(b1))
             + static_cast<int32_t>(static_cast<int8_t>(a1 >> 8)) * static_cast<int32_t>(static_cast<int8_t>(b1 >> 8))
             + static_cast<int32_t>(static_cast<int8_t>(a1 >> 16)) * static_cast<int32_t>(static_cast<int8_t>(b1 >> 16))
             + static_cast<int32_t>(static_cast<int8_t>(a1 >> 24)) * static_cast<int32_t>(static_cast<int8_t>(b1 >> 24));
    }
    #pragma clang loop unroll(disable)
    for (uint32_t i = n8 << 3; i < k; ++i) {
        dot += static_cast<int32_t>(a8[i]) * static_cast<int32_t>(b8[i]);
    }
    const float s1 = *reinterpret_cast<const __gm__ float*>(s1Addr);
    const float s2 = *reinterpret_cast<const __gm__ float*>(s2Addr);
    const float xF = static_cast<float>(dot) * (s1 * s2);

    const half xh = static_cast<half>(xF);
    const float x = static_cast<float>(xh);
    const float xc = x < -19.0f ? -19.0f : (x > 12.0f ? 12.0f : x);
    const float t = xc * 1.4426950408889634f;
    const float rm = t + 12582912.0f;
    const float nf = rm - 12582912.0f;
    union { float f; uint32_t u; } rmu;
    rmu.f = rm;
    float r = xc - nf * 0.693145751953125f;
    r -= nf * 1.428606765330187e-6f;
    float p = 0.0013888889f * r + 0.0083333338f;
    p = p * r + 0.041666668f;
    p = p * r + 0.16666667f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    union { uint32_t u; float f; } pow2;
    pow2.u = (rmu.u - 0x4B3FFF81U) << 23;
    const float e = p * pow2.f;
    const half sigH = static_cast<half>(e / (e + 1.0f));
    const half uH = static_cast<half>(static_cast<float>(sigH) * x);
    const float uVal = static_cast<float>(uH);
    const float absU = uVal >= 0.0f ? uVal : -uVal;
    const float sc = absU > 0.0f ? (absU / 127.0f) : 1.0f;
    const int8_t yVal = absU > 0.0f ? (uVal > 0.0f ? int8_t(127) : int8_t(-127)) : int8_t(0);

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    WriteGmByPassDCache(reinterpret_cast<__gm__ uint32_t*>(scaleAddr), __builtin_bit_cast(uint32_t, sc));
    WriteGmByPassDCache(reinterpret_cast<__gm__ int8_t*>(yAddr), yVal);
    DataSyncBarrier<MemDsbT::DDR>();
#else
    *reinterpret_cast<__gm__ float*>(scaleAddr) = sc;
    *reinterpret_cast<__gm__ int8_t*>(yAddr) = yVal;
#endif
}

// Key 3-Lite (AIV_ONLY): zero-TPipe, zero-InitSocState, Page-0 resident!
// Early s1/s2 MTE2 + 1D MTE2 + 4-color BG-disjoint Gather/Brcb outer-product + Tree-Add + GatherMask
// + Zero-Mins bit-exact negated sigmoid + FastDeqS16ToS8 (zero bank conflicts, zero extra SetVectorMask)!
__aicore__ inline void RunTinySmall64(GM_ADDR x1, GM_ADDR x2, GM_ADDR s1Addr, GM_ADDR s2Addr,
    GM_ADDR yAddr, GM_ADDR scaleAddr, GM_ADDR tiling)
{
#if defined(__DAV_C220__) || defined(__DAV_C220_VEC__)
    if (get_block_idx() != 0) { return; }
#else
    if (GetBlockIdx() != 0U) { return; }
#endif

    // 4-color BG-disjoint static UB layout (~14 KiB total, zero TPipe/InitSocState):
    // 16-bit half-Gather + 1-shot masked vmla + BlockReduceSum + PairReduceSum (5 post-MTE2 stages vs 10!).
    LocalTensor<float> negOne(TPosition::VECCALC, 0, 64);          // BG0 (%1024==0)
    LocalTensor<float> denom(TPosition::VECCALC, 0, 64);           // BG0 (reuses negOne in Pass 2)
    LocalTensor<float> f(TPosition::VECCALC, 256, 64);             // BG1 (%1024==256)
    LocalTensor<int8_t> out(TPosition::VECCALC, 256, 256);         // BG1 (reuses f after Cast(s16[BG2], f[BG1]))
    LocalTensor<float> g(TPosition::VECCALC, 512, 64);             // BG2 (%1024==512)
    LocalTensor<half> h(TPosition::VECCALC, 768, 64);              // BG3 (%1024==768)
    LocalTensor<half> hMax(TPosition::VECCALC, 1088, 16);
    LocalTensor<uint32_t> mOff(TPosition::VECCALC, 1120, 8);
    LocalTensor<int32_t> kA(TPosition::VECCALC, 1152, 16);         // BG0
    LocalTensor<int32_t> kB(TPosition::VECCALC, 1280, 16);         // BG1
    LocalTensor<int32_t> mBrc(TPosition::VECCALC, 2048, 64);       // BG0
    LocalTensor<uint32_t> aOff16(TPosition::VECCALC, 2560, 128);   // BG2
    LocalTensor<uint32_t> bOff16(TPosition::VECCALC, 3328, 128);   // BG1
    LocalTensor<int8_t> aRaw(TPosition::VECCALC, 4096, 256);       // BG0
    LocalTensor<int8_t> bRaw(TPosition::VECCALC, 4352, 256);       // BG1
    LocalTensor<half> aH(TPosition::VECCALC, 5376, 384);           // BG1 ([256..383] = zero sentinel at byte 512)
    LocalTensor<half> bH(TPosition::VECCALC, 6656, 384);           // BG2 ([256..383] = zero sentinel at byte 512)
    LocalTensor<half> aT(TPosition::VECCALC, 7936, 128);           // BG3 (%1024==768)
    LocalTensor<half> bT(TPosition::VECCALC, 8192, 128);           // BG0 (%1024==0)
    LocalTensor<float> prod(TPosition::VECCALC, 8704, 1024);       // BG2 (%1024==512)
    LocalTensor<float> tmp1(TPosition::VECCALC, 13312, 128);       // BG0 (%1024==0)

    QMM_DC_PRELOAD(reinterpret_cast<__gm__ uint64_t*>(tiling), 0);
    QMM_DC_PRELOAD(reinterpret_cast<__gm__ uint64_t*>(s1Addr), 0);
    QMM_DC_PRELOAD(reinterpret_cast<__gm__ uint64_t*>(s2Addr), 0);

    const uint64_t mn = reinterpret_cast<const __gm__ uint64_t*>(tiling)[0];
    const uint32_t K = reinterpret_cast<const __gm__ uint32_t*>(tiling)[2];
    const uint32_t M = static_cast<uint32_t>(mn);
    const uint32_t N = static_cast<uint32_t>(mn >> 32);
    const uint32_t count = M * N;
    const uint32_t brsReps = (count * 16U + 63U) >> 6;
    const uint32_t aBytes = K * M;
    const uint32_t bBytes = K * N;

    // Load exact M*K and K*N byte counts (zero GM over-read under tikicpulib / mssanitizer).
    copy_gm_to_ubuf_align_b8((__ubuf__ int8_t*)aRaw.GetPhyAddr(), (__gm__ int8_t*)x1, 0, 1, aBytes, 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b8((__ubuf__ int8_t*)bRaw.GetPhyAddr(), (__gm__ int8_t*)x2, 0, 1, bBytes, 0, 0, 0, 0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    // Overlap vector & scalar setup while x1 + x2 + s1 + s2 return from HBM!
    SetAtomicNone();
    SetMaskNorm();
    SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    Duplicate<float, false>(negOne, -1.0f, 64, 1, 1, 8);
    Duplicate<float, false>(prod, 0.0f, 64, 16, 1, 8);
    Duplicate<float, false>(tmp1, 0.0f, 64, 2, 1, 8);
    Duplicate<half, false>(aH, static_cast<half>(0.0f), 128, 3, 1, 8);
    Duplicate<half, false>(bH, static_cast<half>(0.0f), 128, 3, 1, 8);
    auto mOff64 = mOff.ReinterpretCast<uint64_t>();
    mOff64.SetValue(0, 0x0000000200000000ULL);
    mOff64.SetValue(1, 0x0000000600000004ULL);
    mOff64.SetValue(2, 0x0000000a00000008ULL);
    mOff64.SetValue(3, 0x0000000e0000000cULL);
    SetFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::S_V>(EVENT_ID1);
    Brcb(mBrc.ReinterpretCast<uint32_t>(), mOff, 1, BrcbRepeatParams{1, 8});

    auto kA64 = kA.ReinterpretCast<uint64_t>();
    auto kB64 = kB.ReinterpretCast<uint64_t>();
    const uint32_t sA = M << 1;
    const uint32_t sB = N << 1;
    uint32_t ra = 0U, rb = 0U;
    #pragma clang loop unroll(disable)
    for (uint32_t p = 0U; p < 8U; ++p) {
        const uint32_t k0 = p << 1;
        const uint64_t ra0 = (k0 < K) ? uint64_t(ra) : 512ULL;
        const uint64_t rb0 = (k0 < K) ? uint64_t(rb) : 512ULL;
        ra += sA; rb += sB;
        const uint64_t ra1 = (k0 + 1U < K) ? uint64_t(ra) : 512ULL;
        const uint64_t rb1 = (k0 + 1U < K) ? uint64_t(rb) : 512ULL;
        ra += sA; rb += sB;
        kA64.SetValue(p, ra0 | (ra1 << 32));
        kB64.SetValue(p, rb0 | (rb1 << 32));
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);

    const UnaryRepeatParams u1{1, 1, 8, 8};
    const UnaryRepeatParams f2h{1, 1, 4, 8};
    const UnaryRepeatParams h2f{1, 1, 8, 4};
    const UnaryRepeatParams i82h{1, 1, 8, 4};
    const UnaryRepeatParams h64{1, 1, 4, 4};
    const BinaryRepeatParams b64{1, 1, 1, 4, 4, 4};
    const uint8_t dstRowStride = static_cast<uint8_t>(N << 1);

    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    PipeBarrier<PIPE_V>();
    SetVectorMask<uint64_t, MaskMode::NORMAL>(0ULL, 0xFFFFULL);
    Add<int32_t, false>(aOff16.ReinterpretCast<int32_t>(), mBrc, kA, 64, 8, BinaryRepeatParams{1, 0, 1, 2, 1, 0});
    Add<int32_t, false>(bOff16.ReinterpretCast<int32_t>(), mBrc, kB, 64, 8, BinaryRepeatParams{1, 0, 1, 2, 1, 0});
    SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast<half, int8_t>(aH, aRaw, RoundMode::CAST_NONE, Align32U32(aBytes), 1, i82h);
    Cast<half, int8_t>(bH, bRaw, RoundMode::CAST_NONE, Align32U32(bBytes), 1, i82h);
    SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    PipeBarrier<PIPE_V>();
    Gather(aT.ReinterpretCast<uint16_t>(), aH.ReinterpretCast<uint16_t>(), aOff16, 0, 128, 1, 8);
    Gather(bT.ReinterpretCast<uint16_t>(), bH.ReinterpretCast<uint16_t>(), bOff16, 0, 128, 1, 8);
    PipeBarrier<PIPE_V>();
    if (N < 4U) SetVectorMask<uint64_t, MaskMode::NORMAL>(0ULL, (1ULL << (N * 16U)) - 1ULL);
    vmla((__ubuf__ float*)prod[0].GetPhyAddr(), (__ubuf__ half*)bT[0].GetPhyAddr(),
         (__ubuf__ half*)aT[0].GetPhyAddr(), static_cast<uint8_t>(M), 1, 1, 0, dstRowStride, 0, 1);
    if (N > 4U) {
        if (N < 8U) SetVectorMask<uint64_t, MaskMode::NORMAL>(0ULL, (1ULL << ((N - 4U) * 16U)) - 1ULL);
        vmla((__ubuf__ float*)prod[64].GetPhyAddr(), (__ubuf__ half*)bT[64].GetPhyAddr(),
             (__ubuf__ half*)aT[0].GetPhyAddr(), static_cast<uint8_t>(M), 1, 1, 0, dstRowStride, 0, 1);
    }

    // 64-lane mask (0, ~0ULL) enables all 64 float lanes AND exactly 64 half lanes with ZERO further mask flushes!
    SetVectorMask<uint64_t, MaskMode::NORMAL>(0ULL, static_cast<uint64_t>(-1));
    PipeBarrier<PIPE_V>();
    BlockReduceSum<float, false>(tmp1, prod, static_cast<int32_t>(brsReps), 64, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    PairReduceSum<float, false>(f, tmp1, 2, 64, 1, 1, 8);

    const float s1Val = *reinterpret_cast<const __gm__ float*>(s1Addr);
    const float s2Val = *reinterpret_cast<const __gm__ float*>(s2Addr);
    const float negMerged = -(s1Val * s2Val);
    auto hG = g.ReinterpretCast<half>();
    PipeBarrier<PIPE_V>(); Muls<float, false>(g, f, negMerged, 64, 1, u1);
    PipeBarrier<PIPE_V>(); Cast<half, float, false>(h, g, RoundMode::CAST_RINT, 64, 1, f2h);
    PipeBarrier<PIPE_V>(); Cast<float, half, false>(g, h, RoundMode::CAST_NONE, 64, 1, h2f);
    PipeBarrier<PIPE_V>(); Exp<float, false>(f, g, 64, 1, u1);
    PipeBarrier<PIPE_V>(); Adds<float, false>(g, f, 1.0f, 64, 1, u1);
    PipeBarrier<PIPE_V>(); Div<float, false>(f, negOne, g, 64, 1, BinaryRepeatParams{1, 0, 1, 8, 0, 8});
    PipeBarrier<PIPE_V>(); Cast<half, float, false>(hG, f, RoundMode::CAST_RINT, 64, 1, f2h);
    PipeBarrier<PIPE_V>(); Mul<half, false>(h, hG, h, 64, 1, b64);
    // 1-pass exact AbsMax (rep=1 -> 1 Abs + 1 WholeReduceMax + 1 V_S overlapped with Cast(g,h); eliminates 2nd WholeReduceMax+V_S when max(u)<0.2786!)
    auto hTmp = f.ReinterpretCast<half>();
    PipeBarrier<PIPE_V>(); Abs<half, false>(hTmp, h, 64, 1, h64);
    PipeBarrier<PIPE_V>(); WholeReduceMax(hMax, hTmp, 64, 1, 1, 1, 4, ReduceOrder::ORDER_ONLY_VALUE);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    Cast<float, half, false>(g, h, RoundMode::CAST_NONE, 64, 1, h2f);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    const float maximum = static_cast<float>(hMax.GetValue(0));
    const float scale = (maximum > 0.0f) ? (maximum / 127.0f) : 1.0f;
    StoreScaleBypass(scaleAddr, scale);

    Duplicate<float, false>(denom, scale, 64, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    Div<float, false>(f, g, denom, 64, 1, {1, 1, 0, 8, 8, 0});
    PipeBarrier<PIPE_V>();
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    __ubuf__ half* pH = reinterpret_cast<__ubuf__ half*>(h.GetPhyAddr());
    __ubuf__ float* pF = reinterpret_cast<__ubuf__ float*>(f.GetPhyAddr());
    __ubuf__ int8_t* pOut = reinterpret_cast<__ubuf__ int8_t*>(out.GetPhyAddr());
    vconv_f322f16o(pH, pF, 1U, 1U, 1U, 4U, 8U);
    PipeBarrier<PIPE_V>();
    vconv_f162s8r(pOut, pH, 1U, 1U, 1U, 4U, 8U);
#else
    Cast<half, float, false>(h, f, RoundMode::CAST_ODD, 64, 1, f2h);
    PipeBarrier<PIPE_V>();
    Cast<int8_t, half, false>(out, h, RoundMode::CAST_RINT, 64, 1, {1, 1, 2, 4});
#endif
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm_align_b8((__gm__ int8_t*)yAddr, (__ubuf__ int8_t*)out.GetPhyAddr(), 0, 1, count, 0, 0, 0, 0);
    FenceScaleBypass();
}

// Key 4 (AIV_ONLY): Page-0 pure-leaf (#03 16x16x32 NT, 2.08 PB upgraded to pure leaf)!
// Early scalar s1/s2 + 4-color BG-disjoint vmla + inline SiLU Max-Only + TryExactInvScale Muls + zero-mask CastDequant!
__aicore__ inline void RunVectorDotNT(GM_ADDR x1, GM_ADDR x2, GM_ADDR s1Addr, GM_ADDR s2Addr,
    GM_ADDR yAddr, GM_ADDR scaleAddr, GM_ADDR tiling)
{
#if defined(__DAV_C220__) || defined(__DAV_C220_VEC__)
    if (get_block_idx() != 0) { return; }
#else
    if (GetBlockIdx() != 0) { return; }
#endif

    LocalTensor<half> h(TPosition::VECCALC, 0, 256);               // BG0 (%1024==0)
    LocalTensor<float> f(TPosition::VECCALC, 1280, 256);           // BG1 (%1024==256)
    LocalTensor<float> g(TPosition::VECCALC, 2560, 256);           // BG2 (%1024==512)
    LocalTensor<int8_t> out(TPosition::VECCALC, 2560, 256);        // BG2
    LocalTensor<half> hAbs(TPosition::VECCALC, 3840, 256);         // BG3 (%1024==768)
    LocalTensor<float> negOne(TPosition::VECCALC, 4864, 64);       // BG3 (%1024==768)
    LocalTensor<float> denom(TPosition::VECCALC, 4864, 64);        // BG3
    LocalTensor<half> hMax(TPosition::VECCALC, 5184, 32);
    LocalTensor<int8_t> aRaw(TPosition::VECCALC, 6144, 2048);      // BG0 (%1024==0)
    LocalTensor<int8_t> bRaw(TPosition::VECCALC, 8192, 2048);      // BG0 (%1024==0)
    LocalTensor<half> tmpHB(TPosition::VECCALC, 10496, 2048);      // BG1 (%1024==256)
    LocalTensor<half> tmpHA(TPosition::VECCALC, 14848, 2048);      // BG2 (%1024==512)
    LocalTensor<float> prod(TPosition::VECCALC, 20224, 4096);      // BG3 (%1024==768)
    LocalTensor<float> tmp1(TPosition::VECCALC, 36864, 512);       // BG0 (%1024==0)

    QMM_DC_PRELOAD(reinterpret_cast<__gm__ uint64_t*>(tiling), 0);
    QMM_DC_PRELOAD(reinterpret_cast<__gm__ uint64_t*>(s1Addr), 0);
    QMM_DC_PRELOAD(reinterpret_cast<__gm__ uint64_t*>(s2Addr), 0);
    const uint64_t mn = reinterpret_cast<const __gm__ uint64_t*>(tiling)[0];
    const uint32_t M = static_cast<uint32_t>(mn);
    const uint32_t N = static_cast<uint32_t>(mn >> 32);
    const uint32_t totalElems = M * N;
    const uint8_t rep = static_cast<uint8_t>(totalElems >> 6);
    const uint8_t repH = rep >> 1;

    copy_gm_to_ubuf((__ubuf__ int8_t*)aRaw.GetPhyAddr(), (__gm__ int8_t*)x1, 0, 1, static_cast<uint16_t>(M), 0, 0);
    copy_gm_to_ubuf((__ubuf__ int8_t*)bRaw.GetPhyAddr(), (__gm__ int8_t*)x2, 0, 1, static_cast<uint16_t>(N), 0, 0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    SetAtomicNone();
    SetMaskNorm();
    SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    Duplicate<float, false>(negOne, -1.0f, 64, 1, 1, 8);
    Duplicate<float, false>(prod, 0.0f, 64, static_cast<uint8_t>(totalElems >> 2), 1, 8);

    const UnaryRepeatParams u1{1, 1, 8, 8};
    const UnaryRepeatParams f2h{1, 1, 4, 8};
    const UnaryRepeatParams h2f{1, 1, 8, 4};
    const UnaryRepeatParams i82h{1, 1, 8, 4};
    const BinaryRepeatParams b1{1, 1, 1, 8, 8, 8};

    const uint32_t bBlks = N >> 2;
    const uint8_t aRep128 = static_cast<uint8_t>((M + 3U) >> 2);
    const uint8_t bRep128 = static_cast<uint8_t>(bBlks);
    const uint8_t mRep = static_cast<uint8_t>(M);
    const uint8_t dstRowStride = static_cast<uint8_t>(N << 1);

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast<half, int8_t, false>(tmpHA, aRaw, RoundMode::CAST_NONE, 128, aRep128, i82h);
    Cast<half, int8_t, false>(tmpHB, bRaw, RoundMode::CAST_NONE, 128, bRep128, i82h);
    PipeBarrier<PIPE_V>();

    for (uint32_t kh = 0U; kh < 2U; ++kh) {
        const uint32_t kOff = kh << 4;
        for (uint32_t nb = 0U; nb < bBlks; ++nb) {
            vmla((__ubuf__ float*)prod[nb * 64U].GetPhyAddr(),
                 (__ubuf__ half*)tmpHB[nb * 128U + kOff].GetPhyAddr(),
                 (__ubuf__ half*)tmpHA[kOff].GetPhyAddr(),
                 mRep, 1, 2, 0, dstRowStride, 0, 2);
        }
    }
    PipeBarrier<PIPE_V>();
    BlockReduceSum<float, false>(tmp1, prod, static_cast<int32_t>(totalElems >> 2), 64, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    PairReduceSum<float, false>(g, tmp1, static_cast<int32_t>(totalElems >> 5), 64, 1, 1, 8);
    PipeBarrier<PIPE_V>();

    const float s1Val = *reinterpret_cast<const __gm__ float*>(s1Addr);
    const float s2Val = *reinterpret_cast<const __gm__ float*>(s2Addr);
    const float negMerged = -(s1Val * s2Val);

    auto hOut = f.ReinterpretCast<half>();
    Muls<float, false>(f, g, negMerged, 64, rep, u1);
    PipeBarrier<PIPE_V>(); Cast<half, float, false>(h, f, RoundMode::CAST_RINT, 64, rep, f2h);
    PipeBarrier<PIPE_V>(); Cast<float, half, false>(f, h, RoundMode::CAST_NONE, 64, rep, h2f);
    PipeBarrier<PIPE_V>(); Exp<float, false>(g, f, 64, rep, u1);
    PipeBarrier<PIPE_V>(); Adds<float, false>(f, g, 1.0f, 64, rep, u1);
    PipeBarrier<PIPE_V>(); Div<float, false>(g, negOne, f, 64, rep, BinaryRepeatParams{1, 0, 1, 8, 0, 8});
    PipeBarrier<PIPE_V>(); Cast<half, float, false>(hOut, g, RoundMode::CAST_RINT, 64, rep, f2h);
    PipeBarrier<PIPE_V>(); Mul<half, false>(h, hOut, h, 128, repH, b1);
    PipeBarrier<PIPE_V>();
    if (repH > 1U) {
        AscendC::Max<half, false>(hAbs, h, h[128], 128, 1, b1);
        PipeBarrier<PIPE_V>();
        WholeReduceMax(hMax, hAbs, 128, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    } else {
        WholeReduceMax(hMax, h, 128, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    }
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    Cast<float, half, false>(f, h, RoundMode::CAST_NONE, 64, rep, h2f);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);

    float maximum = static_cast<float>(hMax.GetValue(0));
    if (__builtin_expect(maximum < SILU_ABS_THRESHOLD, 0)) {
        PipeBarrier<PIPE_V>();
        Abs<half, false>(hAbs, h, 128, repH, u1);
        PipeBarrier<PIPE_V>();
        if (repH > 1U) {
            AscendC::Max<half, false>(hAbs, hAbs, hAbs[128], 128, 1, b1);
            PipeBarrier<PIPE_V>();
        }
        WholeReduceMax(hMax, hAbs, 128, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        SetFlag<HardEvent::V_S>(EVENT_ID1);
        WaitFlag<HardEvent::V_S>(EVENT_ID1);
        maximum = static_cast<float>(hMax.GetValue(0));
    }
    const float scale = (maximum > 0.0f) ? (maximum / 127.0f) : 1.0f;
    StoreScaleBypass(scaleAddr, scale);

    float invScale = 1.0f;
    if (TryExactInvScale(maximum, scale, invScale)) {
        PipeBarrier<PIPE_V>();
        Muls<float, false>(g, f, invScale, 64, rep, u1);
    } else {
        Duplicate<float, false>(denom, scale, 64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        Div<float, false>(g, f, denom, 64, rep, {1, 1, 0, 8, 8, 0});
    }
    PipeBarrier<PIPE_V>();
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    __ubuf__ half* pH = reinterpret_cast<__ubuf__ half*>(h.GetPhyAddr());
    __ubuf__ float* pG = reinterpret_cast<__ubuf__ float*>(g.GetPhyAddr());
    __ubuf__ int8_t* pOut = reinterpret_cast<__ubuf__ int8_t*>(out.GetPhyAddr());
    vconv_f322f16o(pH, pG, rep, 1U, 1U, 4U, 8U);
    PipeBarrier<PIPE_V>();
    vconv_f162s8r(pOut, pH, repH, 1U, 1U, 4U, 8U);
#else
    Cast<half, float, false>(h, g, RoundMode::CAST_ODD, 64, rep, f2h);
    PipeBarrier<PIPE_V>();
    Cast<int8_t, half, false>(out, h, RoundMode::CAST_RINT, 128, repH, {1, 1, 4, 8});
#endif
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm((__gm__ int8_t*)yAddr, (__ubuf__ int8_t*)out.GetPhyAddr(), 0, 1, static_cast<uint16_t>(totalElems >> 5), 0, 0);
    FenceScaleBypass();
}

// Key 6 (AIV_ONLY, 1 active AIV + BD=8 cluster-warming, ZERO InitSocState, ZERO SyncAll, ZERO workspace):
// 4-chunk exact-FP32 vmla(float, half, half) + 4x smaller BlockReduceSum + PairReduceSum (1 single pass on #04 31x47x64 TT!),
// early scalar s1/s2, pure-leaf inline SiLU Max-Only + TryExactInvScale Muls!
__aicore__ inline void RunSmallDotTB(GM_ADDR x1, GM_ADDR x2, GM_ADDR s1Addr, GM_ADDR s2Addr,
    GM_ADDR yAddr, GM_ADDR scaleAddr, GM_ADDR tiling)
{
    if (GetBlockIdx() != 0U) { return; }
    const auto* t64 = reinterpret_cast<const __gm__ uint64_t*>(tiling);
    QMM_DC_PRELOAD(reinterpret_cast<__gm__ uint64_t*>(s1Addr), 0);
    QMM_DC_PRELOAD(reinterpret_cast<__gm__ uint64_t*>(s2Addr), 0);
    const uint64_t mn = t64[0];
    const uint64_t kTa = t64[1];
    const uint32_t M = static_cast<uint32_t>(mn);
    const uint32_t N = static_cast<uint32_t>(mn >> 32);
    const uint32_t K = static_cast<uint32_t>(kTa);
    const uint32_t ta = static_cast<uint32_t>(kTa >> 32);

    const uint32_t nRow = (N + 7U) & ~7U;
    const uint32_t totalElems = M * nRow;
    const uint32_t totalPadded = (totalElems + 63U) & ~63U;
    const uint8_t rep = static_cast<uint8_t>(totalPadded >> 6);
    const uint8_t repH = rep >> 1;

    // 4-color BG-disjoint static UB layout (175.1 KiB <= 180,224 B, zero TPipe/InitSocState):
    // Matmul live: acc[BG0], aTH[BG1] (aliases f), bH[BG2] (aliases g[0..8192]), aRaw/bRaw (aliases g[8192..16384]),
    //              h[BG3], prod[BG3] (1536 dots x 16 = 96 KiB), tmp1[BG0] (1536 dots x 2 = 12 KiB).
    LocalTensor<float> acc(TPosition::VECCALC, 0, 4160);           // BG0: 0..16640
    LocalTensor<float> f(TPosition::VECCALC, 16640, 4096);         // BG1: 16640..33024
    LocalTensor<half> aTH(TPosition::VECCALC, 16640, 4096);        // BG1: 16640..24832
    LocalTensor<float> g(TPosition::VECCALC, 33280, 4096);         // BG2: 33280..49664
    LocalTensor<half> bH(TPosition::VECCALC, 33280, 4096);         // BG2: 33280..41472
    LocalTensor<int8_t> aRaw(TPosition::VECCALC, 41472, 4096);     // BG2: 41472..45568
    LocalTensor<int8_t> bRaw(TPosition::VECCALC, 45568, 4096);     // BG2: 45568..49664
    LocalTensor<half> h(TPosition::VECCALC, 49920, 4096);          // BG3: 49920..58112
    LocalTensor<int8_t> out(TPosition::VECCALC, 58368, 4096);      // BG0: 58368..62464
    LocalTensor<float> negOne(TPosition::VECCALC, 63232, 8);       // BG3 (%1024==768)
    LocalTensor<half> hMax(TPosition::VECCALC, 63264, 16);
    LocalTensor<float> denom(TPosition::VECCALC, 63296, 8);
    LocalTensor<uint32_t> patUb(TPosition::VECCALC, 63328, 8);
    LocalTensor<float> prod(TPosition::VECCALC, 64256, 24576);     // BG3 (%1024==768): 64256..162560
    LocalTensor<float> tmp1(TPosition::VECCALC, 162816, 3072);     // BG0 (%1024==0):   162816..175104

    const uint16_t kGap = (K <= 32U) ? 1U : 0U;
    copy_gm_to_ubuf_align_b8((__ubuf__ int8_t*)bRaw.GetPhyAddr(), (__gm__ int8_t*)x2,
                             0, (K == 64U) ? 1U : static_cast<uint16_t>(N),
                             (K == 64U) ? (N * 64U) : K, 0, 0, 0, kGap);
    if (!ta) {
        copy_gm_to_ubuf_align_b8((__ubuf__ int8_t*)aRaw.GetPhyAddr(), (__gm__ int8_t*)x1,
                                 0, (K == 64U) ? 1U : static_cast<uint16_t>(M),
                                 (K == 64U) ? (M * 64U) : K, 0, 0, 0, kGap);
    } else {
        copy_gm_to_ubuf_align_b8((__ubuf__ int8_t*)aRaw.GetPhyAddr(), (__gm__ int8_t*)x1,
                                 0, static_cast<uint16_t>(K), M, 0, 0, 0, 0);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    SetAtomicNone();
    SetMaskNorm();
    SetDeqScale(1.0f, 0, true);
    Duplicate(negOne, -1.0f, 8, 1, 1, 1);

    if (N < nRow) {
        const uint64_t rowMask = (1ULL << N) - 1ULL;
        patUb.SetValue(0, static_cast<uint32_t>(rowMask));
        patUb.SetValue(1, static_cast<uint32_t>(rowMask >> 32));
        patUb.SetValue(2, 0U);
        patUb.SetValue(3, 0U);
        SetFlag<HardEvent::S_V>(EVENT_ID1);
    }

    // Hide bH/aTH zero-pad & batch-0 prod zero-init behind MTE2 DMA!
    if (K < 64U) {
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        Duplicate<half, false>(bH, static_cast<half>(0.0f), 128, static_cast<uint8_t>((nRow * 64U) >> 7), 1, 8);
        if (!ta) {
            Duplicate(aTH, static_cast<half>(0.0f), 64, static_cast<uint8_t>(M), 1, 4);
        }
    }
    SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

    const uint32_t maxBatch = 1536U / nRow;
    const uint32_t batch0 = MinU32(maxBatch, M);
    const uint32_t rep0 = (batch0 * nRow) >> 2;
    #pragma clang loop unroll(disable)
    for (uint32_t d = 0U; d < rep0; d += 252U) {
        Duplicate<float, false>(prod[d * 64U], 0.0f, 64, static_cast<uint8_t>(MinU32(252U, rep0 - d)), 1, 8);
    }

    const UnaryRepeatParams u1{1, 1, 8, 8};
    const UnaryRepeatParams f2h{1, 1, 4, 8};
    const UnaryRepeatParams h2f{1, 1, 8, 4};
    const UnaryRepeatParams i82h{1, 1, 8, 4};
    const BinaryRepeatParams b1{1, 1, 1, 8, 8, 8};
    const BinaryRepeatParams b64{1, 1, 1, 4, 4, 4};
    const uint32_t kChunks = (K + 15U) >> 4;
    const uint32_t bBlks = nRow >> 2;
    const uint8_t dstRowStride = static_cast<uint8_t>(nRow << 1);

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    PipeBarrier<PIPE_V>();
    if (K == 64U) {
        Cast<half, int8_t, false>(bH, bRaw, RoundMode::CAST_NONE, 128, static_cast<uint8_t>((N * 64U + 127U) >> 7), i82h);
        if (!ta) {
            Cast<half, int8_t, false>(aTH, aRaw, RoundMode::CAST_NONE, 128, static_cast<uint8_t>((M * 64U + 127U) >> 7), i82h);
        }
        if (nRow > N) {
            PipeBarrier<PIPE_V>();
            Duplicate(bH[N * 64U], static_cast<half>(0.0f), 64, static_cast<uint8_t>(nRow - N), 1, 4);
            SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        }
    } else {
        Cast(bH, bRaw, RoundMode::CAST_NONE, static_cast<uint64_t>(K), static_cast<uint8_t>(N), UnaryRepeatParams{1, 1, 4, 2});
        if (!ta) {
            Cast(aTH, aRaw, RoundMode::CAST_NONE, static_cast<uint64_t>(K), static_cast<uint8_t>(M), UnaryRepeatParams{1, 1, 4, 2});
        }
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    }
    if (ta) {
        const uint32_t aStride = Align32U32(M);
        const uint32_t kPad16 = Align16U32(K);
        const uint32_t aCnt = K * aStride;
        Cast<half, int8_t, false>(h, aRaw, RoundMode::CAST_NONE, 128, static_cast<uint8_t>((aCnt + 127U) >> 7), i82h);
        PipeBarrier<PIPE_V>();
        if (kPad16 > K) {
            Duplicate(h[K * aStride], static_cast<half>(0.0f), aStride, static_cast<uint8_t>(kPad16 - K), 1,
                      static_cast<uint8_t>(aStride >> 4));
            SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            PipeBarrier<PIPE_V>();
        }
        const uint32_t mBlocks16 = Align16U32(M) >> 4;
        for (uint32_t kb = 0U; kb < kChunks; ++kb) {
            uint64_t srcList[16], dstList[16];
            for (uint32_t r = 0U; r < 16U; ++r) {
                srcList[r] = reinterpret_cast<uint64_t>(h[(kb * 16U + r) * aStride].GetPhyAddr());
                dstList[r] = reinterpret_cast<uint64_t>(aTH[r * 64U + kb * 16U].GetPhyAddr());
            }
            TransDataTo5HDParams tp{false, false, static_cast<uint8_t>(mBlocks16),
                                    static_cast<uint16_t>(mBlocks16 == 1U ? 0U : 64U),
                                    static_cast<uint16_t>(mBlocks16 == 1U ? 0U : 1U)};
            TransDataTo5HD<half>(dstList, srcList, tp);
        }
    }
    PipeBarrier<PIPE_V>();

    for (uint32_t row = 0U; row < M; row += maxBatch) {
        const uint32_t batch = MinU32(maxBatch, M - row);
        const uint32_t dots = batch * nRow;
        const uint32_t brsRep = dots >> 2;
        if (row > 0U) {
            PipeBarrier<PIPE_V>();
            #pragma clang loop unroll(disable)
            for (uint32_t d = 0U; d < brsRep; d += 252U) {
                Duplicate<float, false>(prod[d * 64U], 0.0f, 64, static_cast<uint8_t>(MinU32(252U, brsRep - d)), 1, 8);
            }
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t kh = 0U; kh < kChunks; ++kh) {
            if (kh > 0U && bBlks == 1U) PipeBarrier<PIPE_V>();
            const uint32_t kOff = kh << 4;
            for (uint32_t nb = 0U; nb < bBlks; ++nb) {
                vmla((__ubuf__ float*)prod[nb * 64U].GetPhyAddr(),
                     (__ubuf__ half*)bH[nb * 256U + kOff].GetPhyAddr(),
                     (__ubuf__ half*)aTH[row * 64U + kOff].GetPhyAddr(),
                     static_cast<uint8_t>(batch), 1, 4, 0, dstRowStride, 0, 4);
            }
        }
        PipeBarrier<PIPE_V>();
        if (brsRep <= 255U) {
            BlockReduceSum<float, false>(tmp1, prod, static_cast<int32_t>(brsRep), 64, 1, 1, 8);
        } else {
            BlockReduceSum<float, false>(tmp1, prod, 252, 64, 1, 1, 8);
            BlockReduceSum<float, false>(tmp1[252U * 8U], prod[252U * 64U], static_cast<int32_t>(brsRep - 252U), 64, 1, 1, 8);
        }
        PipeBarrier<PIPE_V>();
        const int32_t prsRep = static_cast<int32_t>((dots * 2U + 63U) >> 6);
        PairReduceSum<float, false>(acc[row * nRow], tmp1, prsRep, 64, 1, 1, 8);
    }
    PipeBarrier<PIPE_V>();
    if (totalPadded > totalElems) {
        Duplicate(acc[totalElems], 0.0f, totalPadded - totalElems, 1, 1, 8);
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        PipeBarrier<PIPE_V>();
    }

    const float s1Val = *reinterpret_cast<const __gm__ float*>(s1Addr);
    const float s2Val = *reinterpret_cast<const __gm__ float*>(s2Addr);
    const float negMerged = -(s1Val * s2Val);
    auto hG = f.ReinterpretCast<half>();
    Muls<float, false>(f, acc, negMerged, 64, rep, u1);
    PipeBarrier<PIPE_V>(); Cast<half, float, false>(h, f, RoundMode::CAST_RINT, 64, rep, f2h);
    PipeBarrier<PIPE_V>(); Cast<float, half, false>(g, h, RoundMode::CAST_NONE, 64, rep, h2f);
    PipeBarrier<PIPE_V>(); Exp<float, false>(g, g, 64, rep, u1);
    PipeBarrier<PIPE_V>(); Adds<float, false>(f, g, 1.0f, 64, rep, u1);
    PipeBarrier<PIPE_V>(); Div<float, false>(g, negOne, f, 64, rep, BinaryRepeatParams{1, 0, 1, 8, 0, 8});
    PipeBarrier<PIPE_V>(); Cast<half, float, false>(hG, g, RoundMode::CAST_RINT, 64, rep, f2h);
    PipeBarrier<PIPE_V>();
    if (repH > 0U) {
        Mul<half, false>(h, hG, h, 128, repH, b1);
    }
    if (rep & 1U) {
        const uint32_t tOff = uint32_t(repH) * 128U;
        if (repH > 0U) PipeBarrier<PIPE_V>();
        Mul(h[tOff], hG[tOff], h[tOff], 64, 1, b64);
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    }
    PipeBarrier<PIPE_V>();
    if (repH >= 2U) {
        const uint32_t pairs0 = repH >> 1;
        const uint32_t upper0 = repH - pairs0;
        AscendC::Max<half, false>(hG, h, h[upper0 * 128U], 128, static_cast<uint8_t>(pairs0), b1);
        PipeBarrier<PIPE_V>();
        if (repH & 1U) {
            AscendC::Max<half, false>(hG, hG, h[pairs0 * 128U], 128, 1, b1);
            PipeBarrier<PIPE_V>();
        }
        uint32_t r = pairs0;
        while (r > 1U) {
            const uint32_t pairs = r >> 1;
            const uint32_t upper = r - pairs;
            AscendC::Max<half, false>(hG, hG, hG[upper * 128U], 128, static_cast<uint8_t>(pairs), b1);
            PipeBarrier<PIPE_V>();
            r = upper;
        }
        if ((rep & 1U) == 0U) {
            WholeReduceMax(hMax, hG, 128, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        } else {
            AscendC::Max(hG, hG, hG[64], 64, 1, b64);
            PipeBarrier<PIPE_V>();
            AscendC::Max(hG, hG, h[uint32_t(repH) * 128U], 64, 1, b64);
            PipeBarrier<PIPE_V>();
            WholeReduceMax(hMax, hG, 64, 1, 1, 1, 4, ReduceOrder::ORDER_ONLY_VALUE);
            SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        }
    } else if (repH == 1U) {
        if ((rep & 1U) == 0U) {
            WholeReduceMax(hMax, h, 128, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        } else {
            AscendC::Max(hG, h, h[64], 64, 1, b64);
            PipeBarrier<PIPE_V>();
            AscendC::Max(hG, hG, h[128], 64, 1, b64);
            PipeBarrier<PIPE_V>();
            WholeReduceMax(hMax, hG, 64, 1, 1, 1, 4, ReduceOrder::ORDER_ONLY_VALUE);
            SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        }
    } else {
        WholeReduceMax(hMax, h, 64, 1, 1, 1, 4, ReduceOrder::ORDER_ONLY_VALUE);
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    }
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    const uint32_t outCount = M * N;
    const bool useGather16 = (N < nRow) && ((nRow & 15U) == 0U);
    uint32_t qPad = useGather16 ? ((outCount + 63U) & ~63U) : totalPadded;
    uint8_t qRep = static_cast<uint8_t>(qPad >> 6);
    if (useGather16) {
        WaitFlag<HardEvent::S_V>(EVENT_ID1);
        PipeBarrier<PIPE_V>();
        GatherMask(g.ReinterpretCast<uint16_t>(), h.ReinterpretCast<uint16_t>(), patUb.ReinterpretCast<uint16_t>(), 0,
                   GatherMaskParams{1, static_cast<uint16_t>(M), static_cast<uint16_t>(nRow >> 4), 0});
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    }
    PipeBarrier<PIPE_V>();
    Cast<float, half, false>(f, useGather16 ? g.ReinterpretCast<half>() : h, RoundMode::CAST_NONE, 64, qRep, h2f);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);

    float maximum = static_cast<float>(hMax.GetValue(0));
    if (__builtin_expect(maximum < SILU_ABS_THRESHOLD, 0)) {
        PipeBarrier<PIPE_MTE3>();
        PipeBarrier<PIPE_MTE2>();
        PipeBarrier<PIPE_S>();
        maximum = ColdAbsMaxHalf64(h, g.ReinterpretCast<half>(), hMax, totalPadded);
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    }
    const float scale = maximum > 0.0f ? maximum / 127.0f : 1.0f;
    StoreScaleBypass(scaleAddr, scale);

    float invScale = 1.0f;
    if (TryExactInvScale(maximum, scale, invScale)) {
        PipeBarrier<PIPE_V>();
        Muls<float, false>(f, f, invScale, 64, qRep, u1);
    } else {
        Duplicate(denom, scale, 8, 1, 1, 1);
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        PipeBarrier<PIPE_V>(); Div<float, false>(f, f, denom, 64, qRep, {1, 1, 0, 8, 8, 0});
    }
    auto s16 = acc.ReinterpretCast<int16_t>();
    const bool useGather32 = (N < nRow) && !useGather16;
    if (useGather32) {
        WaitFlag<HardEvent::S_V>(EVENT_ID1);
        PipeBarrier<PIPE_V>();
        GatherMask(g.ReinterpretCast<uint32_t>(), f.ReinterpretCast<uint32_t>(), patUb, 0,
                   GatherMaskParams{1, static_cast<uint16_t>(M), static_cast<uint16_t>(nRow >> 3), 0});
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        qPad = (outCount + 63U) & ~63U;
    }
    PipeBarrier<PIPE_V>();
    Cast<int16_t, float, false>(s16, useGather32 ? g : f, RoundMode::CAST_RINT, 64, static_cast<uint8_t>(qPad >> 6), f2h);
    PipeBarrier<PIPE_V>();
    FastDeqS16ToS8(out, s16, qPad);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm_align_b8((__gm__ int8_t*)yAddr, (__ubuf__ int8_t*)out.GetPhyAddr(),
                             0, 1, outCount, 0, 0, 0, 0);
    FenceScaleBypass();
}

// Key 1 fast path (MIX_AIC_1_1, 1 active AIC+AIV + BD=8 warming 40/40 AIVs & 20/20 AICs, zero SyncAll, pure leaf):
// Bank-1 L0C splitMHalf overlap, early scalar s1/s2, inline SiLU Max-Only (-Abs), TryExactInvScale Muls (#05!).
__aicore__ inline void RunSmallCube1x1(GM_ADDR x1, GM_ADDR x2, GM_ADDR s1Addr, GM_ADDR s2Addr,
    GM_ADDR yAddr, GM_ADDR scaleAddr, GM_ADDR workspace, GM_ADDR tiling)
{
    if ASCEND_IS_AIC {
#if defined(__DAV_C220__) || defined(__DAV_C220_CUBE__)
        if (get_block_idx() != 0) { return; }
#else
        if (GetBlockIdx() != 0U) { return; }
#endif
    }
    if ASCEND_IS_AIV {
#if defined(__DAV_C220__) || defined(__DAV_C220_VEC__)
        if (get_block_idx() != 0 || get_subblockid() != 0) { return; }
#else
        if (GetBlockIdx() != 0U) { return; }
#endif
    }
    QMM_DC_PRELOAD(reinterpret_cast<__gm__ uint64_t*>(tiling), 0);
    QMM_DC_PRELOAD(reinterpret_cast<__gm__ uint64_t*>(s1Addr), 0);
    QMM_DC_PRELOAD(reinterpret_cast<__gm__ uint64_t*>(s2Addr), 0);

    const auto* t64 = reinterpret_cast<const __gm__ uint64_t*>(tiling);
    const uint64_t mn = t64[0];
    const uint64_t kTa = t64[1];
    const uint64_t tbUp = t64[2];
    const uint64_t sePm = t64[3];
    const uint32_t M = static_cast<uint32_t>(mn);
    const uint32_t N = static_cast<uint32_t>(mn >> 32);
    const uint32_t K = static_cast<uint32_t>(kTa);
    const uint32_t ta = static_cast<uint32_t>(kTa >> 32);
    const uint32_t tb = static_cast<uint32_t>(tbUp);
    const uint32_t nPad = static_cast<uint32_t>(tbUp >> 32);
    const uint32_t totalElems = static_cast<uint32_t>(sePm);

    GlobalTensor<int32_t> ringGm;
    ringGm.SetGlobalBuffer((__gm__ int32_t*)workspace);

    const uint32_t padM16 = Align16U32(M);
    const uint32_t padN16 = Align16U32(N);
    const uint32_t padK32 = Align32U32(K);
    // Asymmetric 16 + 48 M-split on 64x64 NN (#05): wakes AIV ~0.25us earlier on Q0 (16x64=1024),
    // while Q1 (48x64=3072 >= 2560) STILL runs 100% ZERO-BARRIER PP3072 + Pass-2 PP4096!
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    const bool split16x48 = (!ta) && (!tb) && (M == 64U) && (N == 64U) && (totalElems == 4096U) &&
        (padK32 * 64U <= 16384U) && (48U * padK32 <= 16384U);
#else
    const bool split16x48 = false;
#endif

    if ASCEND_IS_AIC {
        SetAtomicNone();
        SetMaskNorm();
        SetLoadDataBoundary(0ULL);
        SetLoadDataPaddingValue(0ULL);
        set_nd_para(1ULL);
        GlobalTensor<int8_t> aGm, bGm;
        aGm.SetGlobalBuffer((__gm__ int8_t*)x1);
        bGm.SetGlobalBuffer((__gm__ int8_t*)x2);

        LocalTensor<int8_t> l1A(TPosition::A1, 0, 32768);
        LocalTensor<int8_t> l1B(TPosition::B1, 32768, 16384);
        LocalTensor<int8_t> l0A(TPosition::A2, 0, 32768);
        LocalTensor<int8_t> l0B(TPosition::B2, 0, 16384);
        LocalTensor<int32_t> l0C(TPosition::CO1, 0, 2U * CUBE_L0C_SLOT_ELEMS);

        const uint32_t blockK = padK32 >> 5;
        if (split16x48) {
            DataCopy(l1A[0], aGm, Nd2NzParams{1, 16, static_cast<uint16_t>(K), 0, static_cast<uint16_t>(K), 16, 1, 0});
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            DataCopy(l1B, bGm, Nd2NzParams{1, static_cast<uint16_t>(K), 64, 0, 64, static_cast<uint16_t>(padK32), 1, 0});
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
            DataCopy(l1A[16384], aGm[16ULL * K], Nd2NzParams{1, 48, static_cast<uint16_t>(K), 0, static_cast<uint16_t>(K), 48, 1, 0});
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);

            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            LoadData(l0A[0], l1A[0], LoadData2dParams{0, static_cast<uint8_t>(blockK), 1, 0, 0, false, 0});
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
            const LoadData2dTransposeParams pB{0, 2, static_cast<uint16_t>(blockK), 1, 0};
            for (uint32_t i = 0U; i < blockK; ++i) {
                LoadDataWithTranspose(l0B[i * 2048U], l1B[i * 1024U], pB);
            }
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            MmadParams mp{};
            mp.m = 16; mp.n = 64; mp.k = static_cast<uint16_t>(K);
            mp.unitFlag = 3U; mp.cmatrixSource = false; mp.cmatrixInitVal = true;
            Mmad(l0C[0], l0A[0], l0B, mp);
            PipeBarrier<PIPE_M>();
            copy_matrix_cc_to_gm((__gm__ int32_t*)ringGm.GetPhyAddr(), (__cc__ int32_t*)l0C[0].GetPhyAddr(),
                                 0, 64, 16, 64, 16, 3, QuantMode_t::NoQuant, 0, false, true);
            CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_READY_0);

            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            const LoadData2dParams pA1{0, static_cast<uint8_t>(blockK), 3, 0, 0, false, 0};
            for (uint32_t i = 0U; i < 3U; ++i) {
                LoadData(l0A[16384U + i * blockK * 512U], l1A[16384U + i * 512U], pA1);
            }
            SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
            mp.m = 48; // 3x4=12 >= 10 -> zero PipeBarrier<PIPE_M>()!
            Mmad(l0C[CUBE_L0C_SLOT_ELEMS], l0A[16384], l0B, mp);
            copy_matrix_cc_to_gm((__gm__ int32_t*)ringGm[1024].GetPhyAddr(),
                                 (__cc__ int32_t*)l0C[CUBE_L0C_SLOT_ELEMS].GetPhyAddr(),
                                 0, 64, 48, 64, 48, 3, QuantMode_t::NoQuant, 0, false, true);
            CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_READY_0 + 1U);
            return;
        }

        if (!ta) {
            DataCopy(l1A, aGm, Nd2NzParams{1, static_cast<uint16_t>(M), static_cast<uint16_t>(K),
                                           0, static_cast<uint16_t>(K), static_cast<uint16_t>(padM16), 1, 0});
        } else {
            DataCopy(l1A, aGm, Nd2NzParams{1, static_cast<uint16_t>(K), static_cast<uint16_t>(M),
                                           0, static_cast<uint16_t>(M), static_cast<uint16_t>(padK32), 1, 0});
        }
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        if (tb) {
            DataCopy(l1B, bGm, Nd2NzParams{1, static_cast<uint16_t>(N), static_cast<uint16_t>(K),
                                           0, static_cast<uint16_t>(K), static_cast<uint16_t>(padN16), 1, 0});
        } else {
            DataCopy(l1B, bGm, Nd2NzParams{1, static_cast<uint16_t>(K), static_cast<uint16_t>(N),
                                           0, static_cast<uint16_t>(N), static_cast<uint16_t>(padK32), 1, 0});
        }
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);

        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        if (!ta) {
            const uint32_t blockM = padM16 >> 4;
            const LoadData2dParams p{0, static_cast<uint8_t>(blockK), static_cast<uint16_t>(blockM), 0, 0, false, 0};
            #pragma clang loop unroll(disable)
            for (uint32_t i = 0; i < blockM; ++i) {
                LoadData(l0A[i * blockK * 512U], l1A[i * 512U], p);
            }
        } else {
            const uint32_t l0aLoop = (M + 31U) >> 5;
            const LoadData2dTransposeParams p{0, static_cast<uint8_t>(blockK), 1, 0, static_cast<uint16_t>(blockK - 1U)};
            #pragma clang loop unroll(disable)
            for (uint32_t i = 0; i < l0aLoop; ++i) {
                LoadDataWithTranspose(l0A[i * blockK * 1024U], l1A[i * padK32 * 32U], p);
            }
        }

        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
        if (tb) {
            const uint32_t nFra = padN16 >> 4;
            LoadData(l0B, l1B, LoadData2dParams{0, static_cast<uint8_t>(blockK * nFra), 1, 0, 0, false, 0});
        } else {
            const uint32_t l0bRepeat = (N + 31U) >> 5;
            const uint32_t dstStride = l0bRepeat * 1024U;
            const LoadData2dTransposeParams p{0, static_cast<uint8_t>(l0bRepeat), static_cast<uint16_t>(blockK), 1, 0};
            #pragma clang loop unroll(disable)
            for (uint32_t i = 0; i < blockK; ++i) {
                LoadDataWithTranspose(l0B[i * dstStride], l1B[i * 1024U], p);
            }
        }
        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);

        MmadParams mp{};
        mp.m = static_cast<uint16_t>(padM16);
        mp.n = static_cast<uint16_t>(tb ? padN16 : Align32U32(N));
        mp.k = static_cast<uint16_t>(K);
        mp.unitFlag = 3U;
        mp.cmatrixSource = false;
        mp.cmatrixInitVal = true;
        Mmad(l0C, l0A, l0B, mp);
        if ((mp.m >> 4) * (mp.n >> 4) < 10U) {
            PipeBarrier<PIPE_M>();
        }
        copy_matrix_cc_to_gm(
            (__gm__ int32_t*)ringGm.GetPhyAddr(),
            (__cc__ int32_t*)l0C.GetPhyAddr(),
            0, static_cast<uint16_t>(padN16), static_cast<uint16_t>(M),
            padN16, static_cast<uint16_t>(padM16), 3,
            QuantMode_t::NoQuant, 0, false, true);
        CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_READY_0);
        return;
    }

    if ASCEND_IS_AIV {
        LocalTensor<int32_t> iBuf(TPosition::VECCALC, 0, 4096);          // BG0: 0..16384
        LocalTensor<int8_t> out(TPosition::VECCALC, 0, 4096);            // BG0 (Pass 2)
        LocalTensor<float> f(TPosition::VECCALC, 16640, 4096);           // BG1: 16640..33024
        LocalTensor<float> g(TPosition::VECCALC, 33280, 4096);           // BG2: 33280..49664
        LocalTensor<half> negH(TPosition::VECCALC, 49920, 4096);         // BG3: 49920..58112
        LocalTensor<half> h(TPosition::VECCALC, 58368, 4096);            // BG0: 58368..66560
        LocalTensor<half> hOut(TPosition::VECCALC, 66816, 4096);         // BG1: 66816..75008
        LocalTensor<half> hAbs(TPosition::VECCALC, 75264, 4096);         // BG2: 75264..83456
        LocalTensor<float> negOneUb(TPosition::VECCALC, 83968, 8);       // BG0 (-1.0f -> +SiLU, zero vabs!)
        LocalTensor<half> hMax(TPosition::VECCALC, 84000, 64);
        LocalTensor<float> denom(TPosition::VECCALC, 84128, 8);
        LocalTensor<uint32_t> patUb(TPosition::VECCALC, 84160, 8);
        LocalTensor<float> tmpF(TPosition::VECCALC, 84992, 4096);        // BG0: 84992..101376

        const float s1Val = *reinterpret_cast<const __gm__ float*>(s1Addr);
        const float s2Val = *reinterpret_cast<const __gm__ float*>(s2Addr);
        const float negMerged = -(s1Val * s2Val);
        const uint8_t rep = static_cast<uint8_t>(totalElems >> 6);
        const bool tightExact = (N == nPad) && (totalElems == M * nPad);

        SetAtomicNone();
        SetMaskNorm();
        Duplicate(negOneUb, -1.0f, 8, 1, 1, 1);
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        if (!tightExact) {
            Duplicate<float, false>(f, 0.0f, 64, rep, 1, 8);
        }
        if (N < nPad) {
            const uint64_t rowMask = (1ULL << N) - 1ULL;
            patUb.SetValue(0, static_cast<uint32_t>(rowMask));
            patUb.SetValue(1, static_cast<uint32_t>(rowMask >> 32));
            SetFlag<HardEvent::S_V>(EVENT_ID1);
        }

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
        if (split16x48) {
            // Early-wake Q0 (16x64) + ZERO-BARRIER +SiLU PP3072 Q1 (48x64, ZERO vabs!) + V_S-overlapped Cast(64) + PP4096 Pass 2!
            __ubuf__ int32_t* pI = reinterpret_cast<__ubuf__ int32_t*>(iBuf.GetPhyAddr());
            __ubuf__ float* pF = reinterpret_cast<__ubuf__ float*>(f.GetPhyAddr());
            __ubuf__ float* pG = reinterpret_cast<__ubuf__ float*>(g.GetPhyAddr());
            __ubuf__ float* pNegOne = reinterpret_cast<__ubuf__ float*>(negOneUb.GetPhyAddr());
            __ubuf__ half* pNH = reinterpret_cast<__ubuf__ half*>(negH.GetPhyAddr());
            __ubuf__ half* pH = reinterpret_cast<__ubuf__ half*>(h.GetPhyAddr());
            __ubuf__ half* pU = reinterpret_cast<__ubuf__ half*>(hOut.GetPhyAddr());
            __ubuf__ half* pAbs = reinterpret_cast<__ubuf__ half*>(hAbs.GetPhyAddr());
            __ubuf__ int8_t* pOut = reinterpret_cast<__ubuf__ int8_t*>(out.GetPhyAddr());

            CrossCoreWaitFlag(FLAG_READY_0);
            DataCopy(iBuf[0], ringGm[0], 1024U);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            // Q0 (1024 elems = 16 reps of 64 -> produces +SiLU in pU[0..1023])
            vconv_s322f32(pF, pI, 16U, 1U, 1U, 8U, 8U); PipeBarrier<PIPE_V>();
            vmuls(pF, pF, static_cast<float>(negMerged), 16U, 1U, 1U, 8U, 8U); PipeBarrier<PIPE_V>();
            vconv_f322f16r(pNH, pF, 16U, 1U, 1U, 4U, 8U); PipeBarrier<PIPE_V>();
            vmins(pH, pNH, static_cast<half>(24.0f), 8U, 1U, 1U, 8U, 8U); PipeBarrier<PIPE_V>();
            vconv_f162f32(pF, pH, 16U, 1U, 1U, 8U, 4U); PipeBarrier<PIPE_V>();
            vexp(pG, pF, 16U, 1U, 1U, 8U, 8U); PipeBarrier<PIPE_V>();
            vadds(pF, pG, 1.0f, 16U, 1U, 1U, 8U, 8U); PipeBarrier<PIPE_V>();
            CrossCoreWaitFlag(FLAG_READY_0 + 1U);
            DataCopy(iBuf[1024], ringGm[1024], 3072U);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            vdiv(pG, pNegOne, pF, 16U, 1U, 0U, 1U, 8U, 0U, 8U); PipeBarrier<PIPE_V>();
            vconv_f322f16r(pH, pG, 16U, 1U, 1U, 4U, 8U); PipeBarrier<PIPE_V>();
            vmul(pU, pH, pNH, 8U, 1U, 1U, 1U, 8U, 8U, 8U);

            // Q1 (3072 elems = 48 reps of 64 -> 100% ZERO-BARRIER +SiLU PP3072, ZERO vabs!)
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            vconv_s322f32(pF + 1024U, pI + 1024U, 48U, 1U, 1U, 8U, 8U);
            vmuls(pF + 1024U, pF + 1024U, static_cast<float>(negMerged), 48U, 1U, 1U, 8U, 8U);
            vconv_f322f16r(pNH + 1024U, pF + 1024U, 48U, 1U, 1U, 4U, 8U);
            vmins(pH + 1024U, pNH + 1024U, static_cast<half>(24.0f), 24U, 1U, 1U, 8U, 8U);
            vconv_f162f32(pF + 1024U, pH + 1024U, 48U, 1U, 1U, 8U, 4U);
            vexp(pG + 1024U, pF + 1024U, 24U, 1U, 1U, 8U, 8U);
            vexp(pG + 2560U, pF + 2560U, 24U, 1U, 1U, 8U, 8U);
            vadds(pF + 1024U, pG + 1024U, 1.0f, 24U, 1U, 1U, 8U, 8U);
            vadds(pF + 2560U, pG + 2560U, 1.0f, 24U, 1U, 1U, 8U, 8U);
            vdiv(pG + 1024U, pNegOne, pF + 1024U, 24U, 1U, 0U, 1U, 8U, 0U, 8U);
            vdiv(pG + 2560U, pNegOne, pF + 2560U, 24U, 1U, 0U, 1U, 8U, 0U, 8U);
            vconv_f322f16r(pH + 1024U, pG + 1024U, 24U, 1U, 1U, 4U, 8U);
            vconv_f322f16r(pH + 2560U, pG + 2560U, 24U, 1U, 1U, 4U, 8U);
            vmul(pU + 1024U, pH + 1024U, pNH + 1024U, 24U, 1U, 1U, 1U, 8U, 8U, 8U);
            PipeBarrier<PIPE_V>();

            // Max-Only +SiLU reduction -> overlap full 64-rep vconv_f162f32(pF, pU) behind V_S + scalar quant!
            WholeReduceMax<half>(hMax, hOut, 128, 32, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            PipeBarrier<PIPE_V>();
            uint64_t hm[2] = {0xFFFFFFFFULL, 0ULL};
            WholeReduceMax<half>(hMax, hMax, hm, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            vconv_f162f32(pF, pU, 64U, 1U, 1U, 8U, 4U);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            float globalMax = static_cast<float>(hMax.GetValue(0));
            if (__builtin_expect(globalMax < SILU_ABS_THRESHOLD, 0)) {
                PipeBarrier<PIPE_V>();
                vabs(pAbs, pU, 32U, 1U, 1U, 8U, 8U);
                PipeBarrier<PIPE_V>();
                WholeReduceMax<half>(hMax, hAbs, 128, 32, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                PipeBarrier<PIPE_V>();
                WholeReduceMax<half>(hMax, hMax, hm, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                SetFlag<HardEvent::V_S>(EVENT_ID1);
                WaitFlag<HardEvent::V_S>(EVENT_ID1);
                globalMax = static_cast<float>(hMax.GetValue(0));
                SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            }

            const float scale = (globalMax > 0.0f) ? (globalMax / 127.0f) : 1.0f;
            float invScaleAdj = 1.0f;
            const bool useMul = (globalMax > 0.0f) && TryExactInvScale(globalMax, scale, invScaleAdj);
            StoreScaleBypass(scaleAddr, scale);

            if (globalMax == 0.0f) {
                PipeBarrier<PIPE_V>();
                Duplicate<int32_t>(out.ReinterpretCast<int32_t>(), 0, 1024);
                PipeBarrier<PIPE_V>();
            } else if (useMul) {
                vmuls(pG, pF, static_cast<float>(invScaleAdj), 64U, 1U, 1U, 8U, 8U);
                vconv_f322f16o(pH, pG, 64U, 1U, 1U, 4U, 8U);
                vconv_f162s8r(pOut, pH, 32U, 1U, 1U, 4U, 8U);
            } else {
                Duplicate(denom, scale, 8, 1, 1, 1);
                SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                PipeBarrier<PIPE_V>();
                Div<float, false>(g, f, denom, 64, 64, {1, 1, 0, 8, 8, 0});
                PipeBarrier<PIPE_V>();
                vconv_f322f16o(pH, pG, 64U, 1U, 1U, 4U, 8U);
                PipeBarrier<PIPE_V>();
                vconv_f162s8r(pOut, pH, 32U, 1U, 1U, 4U, 8U);
                PipeBarrier<PIPE_V>();
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            copy_ubuf_to_gm((__gm__ int8_t*)yAddr, pOut, 0, 1, 128, 0, 0);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
            FenceScaleBypass();
            return;
        }
#endif

        // General Key 1 fallback for all other small Cube shapes (m<=64, n<=64, k<=256, NN/NT/TN/TT)
        CrossCoreWaitFlag(FLAG_READY_0);
        DataCopy(iBuf, ringGm, (M * padN16 + 7U) & ~7U);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        const UnaryRepeatParams u1{1, 1, 8, 8};
        const UnaryRepeatParams f2h{1, 1, 4, 8};
        const UnaryRepeatParams h2f{1, 1, 8, 4};
        const BinaryRepeatParams b64{1, 1, 1, 4, 4, 4};
        if (tightExact) {
            Cast<float, int32_t, false>(f, iBuf, RoundMode::CAST_RINT, 64, rep, u1);
            PipeBarrier<PIPE_V>();
            Muls<float, false>(g, f, negMerged, 64, rep, u1);
            PipeBarrier<PIPE_V>();
            Cast<half, float, false>(negH, g, RoundMode::CAST_RINT, 64, rep, f2h);
        } else {
            const uint8_t rawRep = static_cast<uint8_t>((M * padN16 + 63U) >> 6);
            Cast<float, int32_t, false>(g, iBuf, RoundMode::CAST_RINT, 64, rawRep, u1);
            PipeBarrier<PIPE_V>();
            Muls(f, g, negMerged, N, static_cast<uint8_t>(M),
                 UnaryRepeatParams{1, 1, static_cast<uint8_t>(nPad >> 3), static_cast<uint8_t>(padN16 >> 3)});
            SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            PipeBarrier<PIPE_V>();
            Cast<half, float, false>(negH, f, RoundMode::CAST_RINT, 64, rep, f2h);
        }
        PipeBarrier<PIPE_V>(); Mins(h, negH, static_cast<half>(24.0f), totalElems);
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        PipeBarrier<PIPE_V>(); Cast<float, half, false>(f, h, RoundMode::CAST_NONE, 64, rep, h2f);
        PipeBarrier<PIPE_V>(); Exp<float, false>(g, f, 64, rep, u1);
        PipeBarrier<PIPE_V>(); Adds<float, false>(f, g, 1.0f, 64, rep, u1);
        PipeBarrier<PIPE_V>(); Div<float, false>(g, negOneUb, f, 64, rep, BinaryRepeatParams{1, 0, 1, 8, 0, 8});
        PipeBarrier<PIPE_V>(); Cast<half, float, false>(h, g, RoundMode::CAST_RINT, 64, rep, f2h);
        PipeBarrier<PIPE_V>(); Mul(hOut, h, negH, 64, rep, b64);
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        PipeBarrier<PIPE_V>(); Abs(hAbs, hOut, totalElems);
        PipeBarrier<PIPE_V>();
        WholeReduceMax<half>(hMax, hAbs, 64, rep, 1, 1, 4, ReduceOrder::ORDER_ONLY_VALUE);
        if (rep > 1U) {
            PipeBarrier<PIPE_V>();
            uint64_t rm[2] = {(rep >= 64U) ? ~0ULL : ((1ULL << rep) - 1ULL), 0ULL};
            WholeReduceMax<half>(hMax, hMax, rm, 1, 1, 1, 4, ReduceOrder::ORDER_ONLY_VALUE);
        }
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        Cast<float, half, false>(f, hOut, RoundMode::CAST_NONE, 64, rep, h2f);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        const float globalMax = static_cast<float>(hMax.GetValue(0));
        const float scale = (globalMax > 0.0f) ? (globalMax / 127.0f) : 1.0f;
        float invScaleAdj = 1.0f;
        const bool useMul = (globalMax > 0.0f) && TryExactInvScale(globalMax, scale, invScaleAdj);
        StoreScaleBypass(scaleAddr, scale);

        const uint32_t outCount = M * N;
        uint32_t qPad = totalElems;
        if (globalMax == 0.0f) {
            Duplicate<int32_t>(out.ReinterpretCast<int32_t>(), 0, (outCount + 3U) >> 2);
        } else {
            if (useMul) {
                PipeBarrier<PIPE_V>();
                Muls<float, false>(g, f, invScaleAdj, 64, rep, u1);
            } else {
                Duplicate(denom, scale, 8, 1, 1, 1);
                SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                PipeBarrier<PIPE_V>();
                Div<float, false>(g, f, denom, 64, rep, {1, 1, 0, 8, 8, 0});
            }
            if (N < nPad) {
                WaitFlag<HardEvent::S_V>(EVENT_ID1);
                PipeBarrier<PIPE_V>();
                GatherMask(tmpF.ReinterpretCast<uint32_t>(), g.ReinterpretCast<uint32_t>(), patUb, 0,
                           GatherMaskParams{1, static_cast<uint16_t>(M), static_cast<uint16_t>(nPad >> 3), 0});
                SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                qPad = (outCount + 63U) & ~63U;
                PipeBarrier<PIPE_V>();
                Cast<half, float, false>(h, tmpF, RoundMode::CAST_ODD, 64, static_cast<uint8_t>(qPad >> 6), f2h);
            } else {
                PipeBarrier<PIPE_V>();
                Cast<half, float, false>(h, g, RoundMode::CAST_ODD, 64, rep, f2h);
            }
            PipeBarrier<PIPE_V>();
            Cast<int8_t, half>(out, h, RoundMode::CAST_RINT, qPad);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if ((outCount & 31U) == 0U) {
            copy_ubuf_to_gm((__gm__ int8_t*)yAddr, (__ubuf__ int8_t*)out.GetPhyAddr(),
                            0, 1, static_cast<uint16_t>(outCount >> 5), 0, 0);
        } else {
            copy_ubuf_to_gm_align_b8((__gm__ int8_t*)yAddr, (__ubuf__ int8_t*)out.GetPhyAddr(),
                                     0, 1, outCount, 0, 0, 0, 0);
        }
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        FenceScaleBypass();
    }
}

__aicore__ static inline void FastLoadA_GM2L1(const LocalTensor<int8_t>& l1A, const GlobalTensor<int8_t>& aGm,
    uint32_t row, uint32_t k0, uint32_t curM, uint32_t curK, uint32_t M, uint32_t K, bool ta)
{
    if (!ta) {
        const Nd2NzParams p{1, static_cast<uint16_t>(curM), static_cast<uint16_t>(curK),
                            0, static_cast<uint16_t>(K), static_cast<uint16_t>(Align16U32(curM)), 1, 0};
        DataCopy(l1A, aGm[uint64_t(row) * K + k0], p);
    } else {
        const Nd2NzParams p{1, static_cast<uint16_t>(curK), static_cast<uint16_t>(curM),
                            0, static_cast<uint16_t>(M), static_cast<uint16_t>(Align32U32(curK)), 1, 0};
        DataCopy(l1A, aGm[uint64_t(k0) * M + row], p);
    }
}

__aicore__ static inline void FastLoadB_GM2L1(const LocalTensor<int8_t>& l1B, const GlobalTensor<int8_t>& bGm,
    uint32_t col, uint32_t k0, uint32_t curN, uint32_t curK, uint32_t N, uint32_t K, bool tb)
{
    if (tb) {
        const Nd2NzParams p{1, static_cast<uint16_t>(curN), static_cast<uint16_t>(curK),
                            0, static_cast<uint16_t>(K), static_cast<uint16_t>(Align16U32(curN)), 1, 0};
        DataCopy(l1B, bGm[uint64_t(col) * K + k0], p);
    } else {
        const Nd2NzParams p{1, static_cast<uint16_t>(curK), static_cast<uint16_t>(curN),
                            0, static_cast<uint16_t>(N), static_cast<uint16_t>(Align32U32(curK)), 1, 0};
        DataCopy(l1B, bGm[uint64_t(k0) * N + col], p);
    }
}

__aicore__ static inline void FastLoadA_L1ToL0A(const LocalTensor<int8_t>& l0A, const LocalTensor<int8_t>& l1A,
    uint32_t l1M, uint32_t l1K, uint32_t madM, uint32_t madK, uint32_t kL1Off, bool ta)
{
    if (!ta) {
        const uint32_t padM = Align16U32(l1M);
        const uint32_t l1MBlocks = padM >> 4;
        const uint32_t blockM = (madM + 15U) >> 4;
        const uint32_t blockK = (madK + 31U) >> 5;
        const uint32_t srcOff = kL1Off * padM;
        if (blockK == 1U) {
            LoadData(l0A, l1A[srcOff], LoadData2dParams{0, static_cast<uint8_t>(blockM), 1, 0, 0, false, 0});
        } else {
            const LoadData2dParams p{0, static_cast<uint8_t>(blockK), static_cast<uint16_t>(l1MBlocks), 0, 0, false, 0};
            for (uint32_t i = 0; i < blockM; ++i) {
                LoadData(l0A[i * blockK * 512U], l1A[srcOff + i * 512U], p);
            }
        }
    } else {
        const uint32_t padK = Align32U32(l1K);
        const uint32_t l0aLoop = (madM + 31U) >> 5;
        const uint32_t l0aRepeat = (madK + 31U) >> 5;
        const uint32_t srcOff = kL1Off * 32U;
        const LoadData2dTransposeParams p{0, static_cast<uint8_t>(l0aRepeat), 1, 0, static_cast<uint16_t>(l0aRepeat - 1U)};
        for (uint32_t i = 0; i < l0aLoop; ++i) {
            LoadDataWithTranspose(l0A[i * l0aRepeat * 1024U], l1A[srcOff + i * padK * 32U], p);
        }
    }
}

__aicore__ static inline void FastLoadB_L1ToL0B(const LocalTensor<int8_t>& l0B, const LocalTensor<int8_t>& l1B,
    uint32_t l1N, uint32_t l1K, uint32_t madN, uint32_t madK, uint32_t subColOff, uint32_t kL1Off, bool tb)
{
    if (tb) {
        const uint32_t padN = Align16U32(l1N);
        const uint32_t l1NBlocks = padN >> 4;
        const uint32_t kC0 = (madK + 31U) >> 5;
        const uint32_t nFra = (madN + 15U) >> 4;
        const uint32_t srcOff = subColOff * 32U + kL1Off * padN;
        if (nFra * 16U == padN) {
            LoadData(l0B, l1B[srcOff], LoadData2dParams{0, static_cast<uint8_t>(kC0 * nFra), 1, 0, 0, false, 0});
        } else if (nFra >= kC0) {
            const LoadData2dParams p{0, static_cast<uint8_t>(nFra), 1, 0, 0, false, 0};
            for (uint32_t i = 0; i < kC0; ++i) {
                LoadData(l0B[i * nFra * 512U], l1B[srcOff + i * padN * 32U], p);
            }
        } else {
            const LoadData2dParams p{0, static_cast<uint8_t>(kC0), static_cast<uint16_t>(l1NBlocks),
                                     0, static_cast<uint16_t>(nFra - 1U), false, 0};
            for (uint32_t i = 0; i < nFra; ++i) {
                LoadData(l0B[i * 512U], l1B[srcOff + i * 512U], p);
            }
        }
    } else {
        const uint32_t padK = Align32U32(l1K);
        const uint32_t l0bLoop = (madK + 31U) >> 5;
        const uint32_t l0bSrcStride = padK >> 5;
        const uint32_t l0bRepeat = (madN + 31U) >> 5;
        const uint32_t srcOff = subColOff * padK + kL1Off * 32U;
        const uint32_t dstStride = l0bRepeat * 1024U;
        const LoadData2dTransposeParams p{0, static_cast<uint8_t>(l0bRepeat), static_cast<uint16_t>(l0bSrcStride), 1, 0};
        for (uint32_t i = 0; i < l0bLoop; ++i) {
            LoadDataWithTranspose(l0B[i * dstStride], l1B[srcOff + i * 1024U], p);
        }
    }
}

__aicore__ static inline void FastLoadRingBatch(const LocalTensor<int32_t>& iBuf,
    const GlobalTensor<int32_t>& ringRowPtr, uint32_t batchRows, uint32_t cols,
    uint32_t rowStrideUb, uint32_t slotStride)
{
    if (cols == slotStride) {
        DataCopy(iBuf, ringRowPtr, batchRows * cols);
        return;
    }
    if ((cols & 7U) == 0U && rowStrideUb == cols) {
        DataCopy(iBuf, ringRowPtr, DataCopyParams{
            static_cast<uint16_t>(batchRows),
            static_cast<uint16_t>(cols >> 3),
            static_cast<uint16_t>((slotStride - cols) >> 3),
            0
        });
        return;
    }
    const uint32_t alignedInts = (cols + 7U) & ~7U;
    const uint32_t batchElems = batchRows * rowStrideUb;
    const uint32_t padded = (batchElems + 63U) & ~63U;
    if (rowStrideUb > alignedInts || padded > batchElems) {
        Duplicate(iBuf, int32_t(0), 64, static_cast<uint8_t>(padded >> 6), 1, 8);
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    }
    const DataCopyExtParams readParams{
        static_cast<uint16_t>(batchRows), cols * 4U, (slotStride - cols) * 4U,
        (rowStrideUb - alignedInts) >> 3, 0
    };
    DataCopyPad(iBuf, ringRowPtr, readParams, {true, 0, static_cast<uint8_t>(alignedInts - cols), 0});
}

__aicore__ static inline void FastActivateBatch(const LocalTensor<int32_t>& iBuf,
    const LocalTensor<half>& hDst, uint32_t batchElems, float merged,
    const LocalTensor<float>& f, const LocalTensor<float>& g,
    const LocalTensor<half>& maxVecH, bool zeroTail)
{
    const uint32_t padded = (batchElems + 63U) & ~63U;
    const uint8_t rep = static_cast<uint8_t>(padded >> 6);
    if (zeroTail && padded > batchElems) {
        Duplicate(iBuf[batchElems], int32_t(0), padded - batchElems, 1, 1, 8);
        PipeBarrier<PIPE_V>();
    }
    const UnaryRepeatParams u1{1, 1, 8, 8};
    const UnaryRepeatParams f2h{1, 1, 4, 8};
    const UnaryRepeatParams h2f{1, 1, 8, 4};
    const BinaryRepeatParams b1{1, 1, 1, 8, 8, 8};
    const uint8_t repH = rep >> 1;
    auto hG = f.ReinterpretCast<half>();

    Cast(f, iBuf, RoundMode::CAST_RINT, 64, rep, u1);
    PipeBarrier<PIPE_V>(); Muls(f, f, merged, 64, rep, u1);
    PipeBarrier<PIPE_V>(); Cast(hDst, f, RoundMode::CAST_RINT, 64, rep, f2h);
    PipeBarrier<PIPE_V>();
    if (repH > 0U) {
        Mins(hG, hDst, static_cast<half>(12.0f), 128, repH, u1);
    }
    if (rep & 1U) {
        const uint32_t tailOff = uint32_t(repH) * 128U;
        if (repH > 0U) PipeBarrier<PIPE_V>();
        Mins(hG[tailOff], hDst[tailOff], static_cast<half>(12.0f), 64, 1, {1, 1, 4, 4});
    }
    PipeBarrier<PIPE_V>(); Cast(g, hG, RoundMode::CAST_NONE, 64, rep, h2f);
    PipeBarrier<PIPE_V>(); Exp(g, g, 64, rep, u1);
    PipeBarrier<PIPE_V>(); Adds(f, g, 1.0f, 64, rep, u1);
    PipeBarrier<PIPE_V>(); Div(g, g, f, 64, rep, b1);
    PipeBarrier<PIPE_V>(); Cast(hG, g, RoundMode::CAST_RINT, 64, rep, f2h);
    PipeBarrier<PIPE_V>();
    if (repH > 0U) {
        Mul(hDst, hG, hDst, 128, repH, b1);
        PipeBarrier<PIPE_V>();
        Abs(hG, hDst, 128, repH, u1);
    }
    if (rep & 1U) {
        const uint32_t tailOff = uint32_t(repH) * 128U;
        if (repH > 0U) PipeBarrier<PIPE_V>();
        Mul(hDst[tailOff], hG[tailOff], hDst[tailOff], 64, 1, {1, 1, 1, 4, 4, 4});
        PipeBarrier<PIPE_V>();
        Abs(hG[tailOff], hDst[tailOff], 64, 1, {1, 1, 4, 4});
        PipeBarrier<PIPE_V>();
        AscendC::Max(maxVecH, maxVecH, hG[tailOff], 64, 1, {1, 1, 1, 4, 4, 4});
    }
    if (repH > 0U) {
        uint32_t r = repH;
        constexpr uint32_t kMaxRepeats = QUANT_MATMUL_MAX_HALFS / 128U;
        while (r > kMaxRepeats) {
            const uint32_t pairs = r >> 1;
            const uint32_t upper = r - pairs;
            PipeBarrier<PIPE_V>();
            AscendC::Max(hG, hG, hG[upper * 128U], 128, static_cast<uint8_t>(pairs), b1);
            r = upper;
        }
        PipeBarrier<PIPE_V>();
        AscendC::Max(maxVecH, maxVecH, hG, 128, static_cast<uint8_t>(r), b1);
    }
}

__aicore__ static inline void FastDeqS16ToS8(const LocalTensor<int8_t>& outDst,
    const LocalTensor<int16_t>& s16, uint32_t padded)
{
    const uint8_t rep256 = static_cast<uint8_t>(padded >> 8);
    const uint32_t rem = padded & 255U;
    const UnaryRepeatParams pDeq{1, 2, 8, 16};
    if (rep256 > 0U) {
        CastDequant<int8_t, int16_t, false, false, false>(outDst, s16, 128, rep256, pDeq);
        CastDequant<int8_t, int16_t, false, false, true>(outDst, s16[16], 128, rep256, pDeq);
    }
    if (rem > 0U) {
        const uint32_t tailOff = uint32_t(rep256) * 256U;
        const int32_t evenCnt = static_cast<int32_t>(rem >> 1);
        CastDequant<int8_t, int16_t, true, false, false>(outDst[tailOff], s16[tailOff], evenCnt, 1, pDeq);
        CastDequant<int8_t, int16_t, true, false, true>(outDst[tailOff], s16[tailOff + 16U], evenCnt, 1, pDeq);
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    }
}

__aicore__ static inline void FastStoreY(const GlobalTensor<int8_t>& yDst,
    const LocalTensor<int8_t>& outBuf, uint32_t batchRows, uint32_t cols, uint32_t N, uint32_t tileN);

template <bool kWaitMte3 = false>
__aicore__ static inline void FastQuantizeBatch(const LocalTensor<half>& hSrc,
    const LocalTensor<int8_t>& outDst, uint32_t batchElems,
    const LocalTensor<float>& f, const LocalTensor<float>& g,
    const LocalTensor<float>& denom, bool useMuls, float invScale,
    bool skipCast = false, bool padDeq256 = false, event_t waitMte3Ev = EVENT_ID0)
{
    const uint32_t padded = (batchElems + 63U) & ~63U;
    const uint32_t deqPad = padDeq256 ? ((padded + 255U) & ~255U) : padded;
    const uint8_t rep = static_cast<uint8_t>(padded >> 6);
    const UnaryRepeatParams u1{1, 1, 8, 8};
    const UnaryRepeatParams f2h{1, 1, 4, 8};
    const UnaryRepeatParams h2f{1, 1, 8, 4};

    // Bank-group-disjoint ping-pong with isSetMask=false (caller guarantees full mask (-1,-1)):
    if (!skipCast) {
        Cast<float, half, false>(f, hSrc, RoundMode::CAST_NONE, 64, rep, h2f);
        PipeBarrier<PIPE_V>();
    }
    if (useMuls) {
        Muls<float, false>(g, f, invScale, 64, rep, u1);
    } else {
        Div<float, false>(g, f, denom, 64, rep, {1, 1, 0, 8, 8, 0});
    }
    auto s16 = f.ReinterpretCast<int16_t>();
    PipeBarrier<PIPE_V>(); Cast<int16_t, float, false>(s16, g, RoundMode::CAST_RINT, 64, rep, f2h);
    PipeBarrier<PIPE_V>();
    if constexpr (kWaitMte3) {
        WaitFlag<HardEvent::MTE3_V>(waitMte3Ev);
    }
    FastDeqS16ToS8(outDst, s16, deqPad);
    PipeBarrier<PIPE_V>();
}

// Forward declarations for Key 7, Key 8, Key 11, Key 13, Key 2 Pass 1.
__aicore__ static inline void FastActivateNoMax(const LocalTensor<int32_t>& iBuf,
    const LocalTensor<half>& hDst, uint32_t batchElems, float merged,
    const LocalTensor<float>& f, const LocalTensor<float>& g,
    const LocalTensor<float>& negOne, bool zeroTail, event_t evV2M);
__aicore__ static inline void FastActivateTail(const LocalTensor<half>& hDst, uint32_t batchElems,
    float merged, const LocalTensor<float>& f, const LocalTensor<float>& g,
    const LocalTensor<float>& negOne);
template <bool kUseIBufDiv = false>
__aicore__ static inline void FastActivateTail(const LocalTensor<half>& hDst, uint32_t batchElems,
    float merged, const LocalTensor<float>& f, const LocalTensor<float>& g,
    const LocalTensor<int32_t>& iBuf);

// Key 7 (MIX_AIC_1_2, zero-TPipe, zero-GET_TILING_DATA, static L1/L0/UB, 1-SyncAll):
// Ultra-lean single-tile-per-AIC kernel for #06/#07/#08 (maxTiles==1, !isSpill, 1 < workers < 40).
// =========================================================================
// Clean-room CCE Vector & Quant Helpers for K7 / K8 (zero impact on K0..K6/K10/K2!)
// =========================================================================
__aicore__ inline void QmmSetAllLanesMask()
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    if ASCEND_IS_AIV {
        set_vector_mask(~0ULL, ~0ULL);
    }
#endif
}

// Out-of-place CCE vector pipeline needs a barrier only when repeat count is short enough
// that the tail of op N could still be in flight when op N+1 reads index 0 (< 40 FP32 repeats).
__aicore__ inline void QmmVecFenceIfShort(uint32_t elems, uint32_t minNoBar = 2560U)
{
    if (elems < minNoBar) {
        PipeBarrier<PIPE_V>();
    }
}

// Fast 0-LSB Pass-2 quantizer for +SiLU kernels (K7/K8): our own TryExactInvScale + vconv_f322f16o + vconv_f162s8r,
// with bit-exact FP32 vdiv fallback. Uses disjoint half scratch ubH so consecutive 4096-elem chunks overlap cleanly!
__aicore__ inline void QmmQuantizePosBatch(const LocalTensor<half>& hSrc,
    const LocalTensor<int8_t>& outI8, uint32_t elems,
    const LocalTensor<float>& gF32, const LocalTensor<float>& fF32,
    const LocalTensor<half>& hTmp, const LocalTensor<float>& denomF32,
    bool useMuls, float invScale, bool skipCast,
    bool waitMte3 = false, event_t waitEv = EVENT_ID0, bool endFence = true)
{
    const uint32_t cnt128 = (elems + 127U) & ~127U;
    if (cnt128 == 0U) {
        if (waitMte3) { WaitFlag<HardEvent::MTE3_V>(waitEv); }
        return;
    }
    const uint8_t rep64 = static_cast<uint8_t>(cnt128 >> 6U);
    const uint8_t rep128 = static_cast<uint8_t>(cnt128 >> 7U);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    if ASCEND_IS_AIV {
        __ubuf__ half* uPtr = reinterpret_cast<__ubuf__ half*>(hSrc.GetPhyAddr());
        __ubuf__ float* gPtr = reinterpret_cast<__ubuf__ float*>(gF32.GetPhyAddr());
        __ubuf__ float* fPtr = reinterpret_cast<__ubuf__ float*>(fF32.GetPhyAddr());
        __ubuf__ half* hPtr = reinterpret_cast<__ubuf__ half*>(hTmp.GetPhyAddr());
        __ubuf__ int8_t* dPtr = reinterpret_cast<__ubuf__ int8_t*>(outI8.GetPhyAddr());
        if (!skipCast) {
            vconv_f162f32(gPtr, uPtr, rep64, 1U, 1U, 8U, 4U);
            QmmVecFenceIfShort(cnt128);
        }
        if (useMuls) {
            vmuls(fPtr, gPtr, static_cast<float>(invScale), rep64, 1U, 1U, 8U, 8U);
            QmmVecFenceIfShort(cnt128);
        } else {
            __ubuf__ float* dnPtr = reinterpret_cast<__ubuf__ float*>(denomF32.GetPhyAddr());
            vdiv(fPtr, gPtr, dnPtr, rep64, 1U, 1U, 0U, 8U, 8U, 0U);
            PipeBarrier<PIPE_V>();
        }
        vconv_f322f16o(hPtr, fPtr, rep64, 1U, 1U, 4U, 8U);
        QmmVecFenceIfShort(cnt128);
        if (waitMte3) {
            WaitFlag<HardEvent::MTE3_V>(waitEv);
        }
        vconv_f162s8r(dPtr, hPtr, rep128, 1U, 1U, 4U, 8U);
        if (endFence || cnt128 < 3072U) {
            PipeBarrier<PIPE_V>();
        }
    }
#else
    if (!skipCast) {
        Cast(gF32, hSrc, RoundMode::CAST_NONE, cnt128);
        PipeBarrier<PIPE_V>();
    }
    if (useMuls) {
        Muls(fF32, gF32, invScale, cnt128);
    } else {
        Div<float, false>(fF32, gF32, denomF32, 64, rep64, BinaryRepeatParams{1, 1, 0, 8, 8, 0});
    }
    PipeBarrier<PIPE_V>();
    Cast(hTmp, fF32, RoundMode::CAST_ODD, cnt128);
    PipeBarrier<PIPE_V>();
    if (waitMte3) { WaitFlag<HardEvent::MTE3_V>(waitEv); }
    Cast(outI8, hTmp, RoundMode::CAST_RINT, cnt128);
    PipeBarrier<PIPE_V>();
    QmmSetAllLanesMask();
#endif
}

// Clean-room out-of-place CCE +SiLU(h) = (-h) * (-1 / (1 + exp(min(-h, 24.0)))) for any multiple-of-128 batch (<= 8192).
// Produces +SiLU(h) >= -0.2785 so Pass-1 max reduction skips vabs completely!
__aicore__ inline void QmmActivatePosSiLUOop(
    const LocalTensor<float>& fIn, const LocalTensor<float>& gWork,
    const LocalTensor<half>& negHBuf, const LocalTensor<half>& hPreBuf, const LocalTensor<half>& hPostBuf,
    const LocalTensor<float>& negOneVec, const LocalTensor<half>& dstPosU,
    float mergedScale, uint32_t cnt128)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    if ASCEND_IS_AIV {
        const uint8_t rep64 = static_cast<uint8_t>(cnt128 >> 6U);
        const uint8_t rep128 = static_cast<uint8_t>(cnt128 >> 7U);
        const uint32_t halfElems = cnt128 >> 1U;
        __ubuf__ float* fPtr = reinterpret_cast<__ubuf__ float*>(fIn.GetPhyAddr());
        __ubuf__ float* gPtr = reinterpret_cast<__ubuf__ float*>(gWork.GetPhyAddr());
        __ubuf__ float* nOne = reinterpret_cast<__ubuf__ float*>(negOneVec.GetPhyAddr());
        __ubuf__ half* nH = reinterpret_cast<__ubuf__ half*>(negHBuf.GetPhyAddr());
        __ubuf__ half* h1 = reinterpret_cast<__ubuf__ half*>(hPreBuf.GetPhyAddr());
        __ubuf__ half* h2 = reinterpret_cast<__ubuf__ half*>(hPostBuf.GetPhyAddr());
        __ubuf__ half* uPtr = reinterpret_cast<__ubuf__ half*>(dstPosU.GetPhyAddr());

        vmuls(gPtr, fPtr, static_cast<float>(-mergedScale), rep64, 1U, 1U, 8U, 8U);
        QmmVecFenceIfShort(cnt128);
        vconv_f322f16r(nH, gPtr, rep64, 1U, 1U, 4U, 8U);
        QmmVecFenceIfShort(cnt128);
        vmins(h1, nH, static_cast<half>(24.0f), rep128, 1U, 1U, 8U, 8U);
        QmmVecFenceIfShort(cnt128, 3072U);
        vconv_f162f32(fPtr, h1, rep64, 1U, 1U, 8U, 4U);
        QmmVecFenceIfShort(cnt128);
        vexp(gPtr, fPtr, rep128, 1U, 1U, 8U, 8U);
        vexp(gPtr + halfElems, fPtr + halfElems, rep128, 1U, 1U, 8U, 8U);
        QmmVecFenceIfShort(cnt128, 3072U);
        vadds(fPtr, gPtr, 1.0f, rep128, 1U, 1U, 8U, 8U);
        vadds(fPtr + halfElems, gPtr + halfElems, 1.0f, rep128, 1U, 1U, 8U, 8U);
        QmmVecFenceIfShort(cnt128, 3072U);
        vdiv(gPtr, nOne, fPtr, rep128, 1U, 0U, 1U, 8U, 0U, 8U);
        vdiv(gPtr + halfElems, nOne, fPtr + halfElems, rep128, 1U, 0U, 1U, 8U, 0U, 8U);
        QmmVecFenceIfShort(cnt128, 3072U);
        vconv_f322f16r(h2, gPtr, rep128, 1U, 1U, 4U, 8U);
        vconv_f322f16r(h2 + halfElems, gPtr + halfElems, rep128, 1U, 1U, 4U, 8U);
        QmmVecFenceIfShort(cnt128, 3072U);
        vmul(uPtr, h2, nH, rep128, 1U, 1U, 1U, 8U, 8U, 8U);
        QmmVecFenceIfShort(cnt128, 3072U);
    }
#else
    FastActivateTail(dstPosU, cnt128, mergedScale, fIn, gWork, negOneVec);
#endif
}

__aicore__ inline void RunFastSingleTile(GM_ADDR x1, GM_ADDR x2, GM_ADDR s1Addr, GM_ADDR s2Addr,
    GM_ADDR yAddr, GM_ADDR scaleAddr, GM_ADDR workspace, GM_ADDR tiling)
{
    static_assert(__builtin_offsetof(QuantMatmulSigmoidMulQuantTilingData, m) == 32, "tiling m offset");
    static_assert(__builtin_offsetof(QuantMatmulSigmoidMulQuantTilingData, maximaOffset) == 80, "tiling maximaOffset");
    static_assert(__builtin_offsetof(QuantMatmulSigmoidMulQuantTilingData, vectorWorkers) == 112, "tiling workers offset");

    const auto* t64 = reinterpret_cast<const __gm__ uint64_t*>(tiling);
    const uint64_t w0 = t64[0];
    const uint64_t w1 = t64[1];

    const uint32_t M = static_cast<uint32_t>(w0 & 0x3FFFU);
    const uint32_t N = static_cast<uint32_t>((w0 >> 14) & 0x3FFFU);
    const uint32_t K = static_cast<uint32_t>((w0 >> 28) & 0x3FFFU);
    const bool ta = (((w0 >> 42) & 1ULL) != 0ULL);
    const bool tb = (((w0 >> 43) & 1ULL) != 0ULL);
    const uint32_t cores = static_cast<uint32_t>((w0 >> 44) & 0x1FU);
    const uint32_t tileM = static_cast<uint32_t>((w0 >> 56) & 0xFFU);
    const uint32_t tileN = static_cast<uint32_t>(w1 & 0x1FFU);
    const uint32_t slotStride = static_cast<uint32_t>((w1 >> 17) & 0x1FFU);
    const uint32_t slotElements = static_cast<uint32_t>((w1 >> 26) & 0xFFFFU);
    const uint64_t maximaOff = ((w1 >> 42) & 0xFFFFFULL) << 8;

    const uint32_t rTiles = (M + tileM - 1U) / tileM;
    const uint32_t colTiles = (N + tileN - 1U) / tileN;
    const bool splitTail = (colTiles > 1U) && ((N % tileN) != 0U);

    if ASCEND_IS_AIC {
        const uint32_t cubeId = GetBlockIdx();
        if (cubeId >= cores) { return; }
        SetAtomicNone();
        SetMaskNorm();
        SetLoadDataBoundary(0ULL);
        SetLoadDataPaddingValue(0ULL);
        set_nd_para(1ULL);
        PipeBarrier<PIPE_FIX>();

        uint32_t rowBlock, colBlock;
        if (splitTail) {
            const uint32_t fullCols = colTiles - 1U;
            const uint32_t fullTasks = rTiles * fullCols;
            if (cubeId < fullTasks) {
                rowBlock = cubeId / fullCols;
                colBlock = cubeId % fullCols;
            } else {
                rowBlock = cores - 1U - cubeId;
                colBlock = colTiles - 1U;
            }
        } else {
            rowBlock = cubeId / colTiles;
            colBlock = cubeId % colTiles;
        }
        const uint32_t row = rowBlock * tileM;
        const uint32_t col = colBlock * tileN;
        const uint32_t rows = MinU32(tileM, M - row);
        const uint32_t cols = MinU32(tileN, N - col);

        GlobalTensor<int8_t> aGm, bGm;
        GlobalTensor<int32_t> slotPtr;
        aGm.SetGlobalBuffer((__gm__ int8_t*)x1);
        bGm.SetGlobalBuffer((__gm__ int8_t*)x2);
        slotPtr.SetGlobalBuffer((__gm__ int32_t*)workspace + uint64_t(cubeId) * slotElements);

        LocalTensor<int8_t> l1ABase(TPosition::A1, 0, 2 * CUBE_L1A_SLOT_BYTES);
        LocalTensor<int8_t> l1BBase(TPosition::B1, 2 * CUBE_L1A_SLOT_BYTES, 2 * CUBE_L1B_SLOT_BYTES);
        LocalTensor<int8_t> l0ABase(TPosition::A2, 0, 2 * CUBE_L0_SLOT_BYTES);
        LocalTensor<int8_t> l0BBase(TPosition::B2, 0, 2 * CUBE_L0_SLOT_BYTES);
        LocalTensor<int32_t> l0CBase(TPosition::CO1, 0, 2 * CUBE_L0C_SLOT_ELEMS);

        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID1);

        const uint32_t maxPadM = ta ? Align32U32(tileM) : Align16U32(tileM);
        const uint32_t maxPadN = tb ? Align16U32(tileN) : Align32U32(tileN);
        const uint32_t kCap = MinU32(CUBE_L1A_SLOT_BYTES / maxPadM, CUBE_L1B_SLOT_BYTES / maxPadN);
        const uint32_t kAligned = Align32U32(K);
        // Wave 10A 4-slab K=128 kPhase-rotated async Nd2Nz + dbl L0A/L0B fast path (#07 256x128x512 TN)!
        const bool fastK512TN = ta && !tb && (K == 512U) && ((M & 31U) == 0U) && ((N & 31U) == 0U) &&
            ((rows == 64U && (cols == 128U || cols == 64U)) || (rows == 32U && cols == 64U));
        if (fastK512TN) {
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
            LocalTensor<int8_t> l0A[2] = {
                LocalTensor<int8_t>(TPosition::A2, 0U, 8192U),
                LocalTensor<int8_t>(TPosition::A2, 8192U, 8192U)
            };
            LocalTensor<int8_t> l0B[2] = {
                LocalTensor<int8_t>(TPosition::B2, 0U, 16384U),
                LocalTensor<int8_t>(TPosition::B2, 16384U, 16384U)
            };
            const uint32_t kPhase = (cubeId + colBlock) & 3U;
            Nd2NzParams pA{1U, 128U, static_cast<uint16_t>(rows), 0U, static_cast<uint16_t>(M), 128U, 1U, 0U};
            Nd2NzParams pB{1U, 128U, static_cast<uint16_t>(cols), 0U, static_cast<uint16_t>(N), 128U, 1U, 0U};
            #pragma nounroll
            for (uint32_t s = 0U; s < 4U; ++s) {
                const uint64_t kOff = static_cast<uint64_t>((kPhase + s) & 3U) * 128ULL;
                LocalTensor<int8_t> l1As(TPosition::A1, s * 24576U, 8192U);
                LocalTensor<int8_t> l1Bs(TPosition::B1, s * 24576U + 8192U, 16384U);
                DataCopy(l1As, aGm[kOff * M + row], pA);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(s));
                DataCopy(l1Bs, bGm[kOff * N + col], pB);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + s));
            }
            const uint8_t nRepB = static_cast<uint8_t>(cols >> 5U);
            const uint32_t dstStepB = (cols >> 4U) * 512U;
            LoadData2dTransposeParams pLA{0U, 4U, 1U, 0U, 3U, 0U};
            LoadData2dTransposeParams pLB{0U, nRepB, 4U, 1U, 0U, 0U};
            #pragma nounroll
            for (uint32_t s = 0U; s < 4U; ++s) {
                const uint32_t l0Slot = s & 1U;
                const event_t evL0 = static_cast<event_t>(l0Slot);
                LocalTensor<int8_t> l1As(TPosition::A1, s * 24576U, 8192U);
                LocalTensor<int8_t> l1Bs(TPosition::B1, s * 24576U + 8192U, 16384U);
                if (s >= 2U) { WaitFlag<HardEvent::M_MTE1>(evL0); }
                WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(s));
                LoadDataWithTranspose(l0A[l0Slot][0U], l1As[0U], pLA);
                if (rows == 64U) {
                    LoadDataWithTranspose(l0A[l0Slot][4096U], l1As[4096U], pLA);
                }
                WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + s));
                #pragma nounroll
                for (uint32_t kIdx = 0U; kIdx < 4U; ++kIdx) {
                    LoadDataWithTranspose(l0B[l0Slot][kIdx * dstStepB], l1Bs[kIdx * 1024U], pLB);
                }
                SetFlag<HardEvent::MTE1_M>(evL0);
                WaitFlag<HardEvent::MTE1_M>(evL0);
                MmadParams mp{};
                mp.m = static_cast<uint16_t>(rows);
                mp.n = static_cast<uint16_t>(cols);
                mp.k = 128U;
                mp.unitFlag = 0U;
                mp.cmatrixSource = false;
                mp.cmatrixInitVal = (s == 0U);
                Mmad(l0CBase, l0A[l0Slot], l0B[l0Slot], mp);
                if (rows == 32U) { PipeBarrier<PIPE_M>(); }
                if (s < 2U) { SetFlag<HardEvent::M_MTE1>(evL0); }
            }
            SetFlag<HardEvent::M_FIX>(EVENT_ID0);
            WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
            copy_matrix_cc_to_gm(
                (__gm__ int32_t*)slotPtr.GetPhyAddr(),
                (__cc__ int32_t*)l0CBase.GetPhyAddr(),
                0, static_cast<uint16_t>(cols), static_cast<uint16_t>(rows),
                slotStride, static_cast<uint16_t>(rows), 0,
                QuantMode_t::NoQuant, 0, false, true);
            CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_READY_0);
            PipeBarrier<PIPE_ALL>();
            return;
        }
        const bool streamMHalf = (tileM == 64U) && (tileN <= 64U) && (rows >= 32U) && (kAligned <= 384U);
        if (streamMHalf) {
            const uint32_t h0Rows = (rows + 1U) >> 1;
            const uint32_t h1Rows = rows - h0Rows;
            const uint32_t numK = (K + 255U) >> 8;
            const uint16_t mpN = static_cast<uint16_t>(tb ? Align16U32(cols) : Align32U32(cols));

            FastLoadA_GM2L1(l1ABase[0], aGm, row, 0, h0Rows, K, M, K, ta);
            FastLoadB_GM2L1(l1BBase[0], bGm, col, 0, cols, K, N, K, tb);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            FastLoadA_GM2L1(l1ABase[CUBE_L1A_SLOT_BYTES], aGm, row + h0Rows, 0, h1Rows, K, M, K, ta);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);

            for (uint32_t h = 0U; h < 2U; ++h) {
                const uint32_t hRows = h ? h1Rows : h0Rows;
                const uint32_t hRowOff = h ? h0Rows : 0U;
                if (h == 1U) {
                    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                }
                LocalTensor<int8_t> l1A = l1ABase[h * CUBE_L1A_SLOT_BYTES];
                for (uint32_t step = 0U; step < numK; ++step) {
                    if (h == 0U && step == 0U) {
                        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                    }
                    const uint32_t kOff = step << 8;
                    const uint32_t curK = MinU32(256U, K - kOff);
                    const event_t abEv = static_cast<event_t>(step);
                    WaitFlag<HardEvent::M_MTE1>(abEv);
                    FastLoadA_L1ToL0A(l0ABase[step * CUBE_L0_SLOT_BYTES], l1A, hRows, K, hRows, curK, kOff, ta);
                    if (h == 0U) {
                        FastLoadB_L1ToL0B(l0BBase[step * CUBE_L0_SLOT_BYTES], l1BBase[0],
                                          cols, K, cols, curK, 0U, kOff, tb);
                    }
                    SetFlag<HardEvent::MTE1_M>(abEv);
                    WaitFlag<HardEvent::MTE1_M>(abEv);
                    MmadParams mp{};
                    mp.m = static_cast<uint16_t>(Align16U32(hRows));
                    mp.n = mpN;
                    mp.k = static_cast<uint16_t>(curK);
                    mp.unitFlag = 0U;
                    mp.cmatrixSource = false;
                    mp.cmatrixInitVal = (step == 0U);
                    Mmad(l0CBase[h * CUBE_L0C_SLOT_ELEMS],
                         l0ABase[step * CUBE_L0_SLOT_BYTES],
                         l0BBase[step * CUBE_L0_SLOT_BYTES], mp);
                    if ((mp.m >> 4) * (mp.n >> 4) < 10U) PipeBarrier<PIPE_M>();
                    SetFlag<HardEvent::M_MTE1>(abEv);
                }
                const event_t fEv = static_cast<event_t>(h);
                SetFlag<HardEvent::M_FIX>(fEv);
                WaitFlag<HardEvent::M_FIX>(fEv);
                copy_matrix_cc_to_gm(
                    (__gm__ int32_t*)slotPtr[hRowOff * slotStride].GetPhyAddr(),
                    (__cc__ int32_t*)l0CBase[h * CUBE_L0C_SLOT_ELEMS].GetPhyAddr(),
                    0, mpN, static_cast<uint16_t>(hRows),
                    slotStride, static_cast<uint16_t>(Align16U32(hRows)), 0,
                    QuantMode_t::NoQuant, 0, false, true);
                CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_READY_0 + h);
            }
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
            PipeBarrier<PIPE_ALL>();
            return;
        }
        const uint32_t mpNFull = tb ? Align16U32(cols) : Align32U32(cols);
        const bool singleL0C = (Align16U32(rows) * mpNFull <= CUBE_L0C_SLOT_ELEMS);
        const uint32_t numSubN = singleL0C ? 1U : ((cols + 127U) / 128U);
        const uint32_t l0StepK = (singleL0C && cols > 128U) ? 128U : CUBE_L0_STEP_K;
        uint32_t l0Ping = 0U;

        const uint32_t maxKStep = (K >= 4096U) ? 1024U : 512U;
        uint32_t kStepL1 = (MinU32(kCap, maxKStep) / CUBE_L0_STEP_K) * CUBE_L0_STEP_K;
        if (kStepL1 < CUBE_L0_STEP_K) { kStepL1 = CUBE_L0_STEP_K; }
        if (K <= 2048U) {
            const uint32_t wantChunks = (K >= 1024U) ? 4U : ((K >= 700U) ? 3U : 2U);
            const uint32_t balanced = (((K + wantChunks - 1U) / wantChunks + CUBE_L0_STEP_K - 1U) /
                                       CUBE_L0_STEP_K) * CUBE_L0_STEP_K;
            kStepL1 = MinU32(kStepL1, balanced);
        }
        const uint32_t numKChunks = (K + kStepL1 - 1U) / kStepL1;
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        uint32_t l1Ping = 0U;

        const uint32_t kRotBase = cubeId;
        for (uint32_t kChunk = 0U; kChunk < numKChunks; ++kChunk) {
            const uint32_t cur = l1Ping;
            const uint32_t nxt = cur ^ 1U;
            const uint32_t rc = (kChunk + kRotBase) % numKChunks;
            const uint32_t k0 = rc * kStepL1;
            const uint32_t curL1K = MinU32(kStepL1, K - k0);
            const event_t curEv0 = static_cast<event_t>(cur);
            WaitFlag<HardEvent::MTE1_MTE2>(curEv0);
            FastLoadA_GM2L1(l1ABase[cur * CUBE_L1A_SLOT_BYTES], aGm, row, k0, rows, curL1K, M, K, ta);
            FastLoadB_GM2L1(l1BBase[cur * CUBE_L1B_SLOT_BYTES], bGm, col, k0, cols, curL1K, N, K, tb);
            SetFlag<HardEvent::MTE2_MTE1>(curEv0);

            const event_t curEv = static_cast<event_t>(cur);
            WaitFlag<HardEvent::MTE2_MTE1>(curEv);
            LocalTensor<int8_t> l1A = l1ABase[cur * CUBE_L1A_SLOT_BYTES];
            LocalTensor<int8_t> l1B = l1BBase[cur * CUBE_L1B_SLOT_BYTES];

            for (uint32_t subIdx = 0U; subIdx < numSubN; ++subIdx) {
                const uint32_t subColOff = singleL0C ? 0U : (subIdx * 128U);
                const uint32_t subN = singleL0C ? cols : MinU32(128U, cols - subColOff);
                for (uint32_t kIn = 0U; kIn < curL1K; kIn += l0StepK) {
                    const uint32_t curL0K = MinU32(l0StepK, curL1K - kIn);
                    const uint32_t abSlot = l0Ping;
                    l0Ping ^= 1U;
                    const event_t abEv = static_cast<event_t>(abSlot);
                    WaitFlag<HardEvent::M_MTE1>(abEv);
                    FastLoadA_L1ToL0A(l0ABase[abSlot * CUBE_L0_SLOT_BYTES], l1A, rows, curL1K, rows, curL0K, kIn, ta);
                    FastLoadB_L1ToL0B(l0BBase[abSlot * CUBE_L0_SLOT_BYTES], l1B, cols, curL1K, subN, curL0K, subColOff, kIn, tb);
                    SetFlag<HardEvent::MTE1_M>(abEv);
                    WaitFlag<HardEvent::MTE1_M>(abEv);
                    MmadParams mp{};
                    mp.m = static_cast<uint16_t>(Align16U32(rows));
                    mp.n = static_cast<uint16_t>(tb ? Align16U32(subN) : Align32U32(subN));
                    mp.k = static_cast<uint16_t>(curL0K);
                    mp.unitFlag = 0U;
                    mp.cmatrixSource = false;
                    mp.cmatrixInitVal = (kChunk == 0U && kIn == 0U);
                    Mmad(l0CBase[subIdx * CUBE_L0C_SLOT_ELEMS],
                         l0ABase[abSlot * CUBE_L0_SLOT_BYTES],
                         l0BBase[abSlot * CUBE_L0_SLOT_BYTES], mp);
                    if ((mp.m >> 4) * (mp.n >> 4) < 10U) PipeBarrier<PIPE_M>();
                    SetFlag<HardEvent::M_MTE1>(abEv);
                }
                if (kChunk + 1U == numKChunks) {
                    const event_t fEv = static_cast<event_t>(subIdx);
                    SetFlag<HardEvent::M_FIX>(fEv);
                    WaitFlag<HardEvent::M_FIX>(fEv);
                    copy_matrix_cc_to_gm(
                        (__gm__ int32_t*)slotPtr[subColOff].GetPhyAddr(),
                        (__cc__ int32_t*)l0CBase[subIdx * CUBE_L0C_SLOT_ELEMS].GetPhyAddr(),
                        0, static_cast<uint16_t>(Align16U32(subN)), static_cast<uint16_t>(rows),
                        slotStride, static_cast<uint16_t>(Align16U32(rows)), 0,
                        QuantMode_t::NoQuant, 0, false, true);
                }
            }
            SetFlag<HardEvent::MTE1_MTE2>(curEv);
            l1Ping = nxt;
        }
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);

        CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_READY_0);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
        PipeBarrier<PIPE_ALL>();
        return;
    }

    if ASCEND_IS_AIV {
        const uint64_t w2 = t64[2];
        const uint32_t workers = static_cast<uint32_t>((w2 >> 42) & 0x3FU);
        const uint32_t worker = GetBlockIdx();
        if (worker >= workers) { return; }
        const uint32_t cubeId = worker >> 1;
        const uint32_t subId = GetSubBlockIdx();

        // 4-color 512B/1024B-BG-disjoint vt=8192 single-batch UB layout (148.2 KiB <= 152 KiB, zero TPipe!):
        // iBuf(BG0: 0), f(BG1: 33024), g(BG2: 66048), uBase(BG3: 99072), outPool(BG1: 132352),
        // statBuf(148736, disjoint!), negOne/denom(BG0: 151552).
        constexpr uint32_t k7Vt = 8192U;
        LocalTensor<int32_t> iBuf(TPosition::VECCALC, 0, k7Vt);              // BG0 (%1024==0)
        LocalTensor<float> f(TPosition::VECCALC, 33024, k7Vt);               // BG1 (%1024==256)
        LocalTensor<float> g(TPosition::VECCALC, 66048, k7Vt);               // BG2 (%1024==512)
        LocalTensor<half> uBase(TPosition::VECCALC, 99072, 16512);           // BG3 (%1024==768)
        LocalTensor<int8_t> outPool(TPosition::VECCALC, 132352, 2 * k7Vt);   // BG1 (%1024==256)
        LocalTensor<float> statBuf(TPosition::VECCALC, 148736, 512);         // disjoint from f/g/outPool
        LocalTensor<float> negOne(TPosition::VECCALC, 151552, 64);           // BG0 (%1024==0)
        LocalTensor<float> denom(TPosition::VECCALC, 151552, 64);            // BG0 (reuses dead negOne in Pass 2)
        LocalTensor<float> s1Ub(TPosition::VECCALC, 151808, 8);
        LocalTensor<float> s2Ub(TPosition::VECCALC, 151840, 8);
        LocalTensor<float> fMax(TPosition::VECCALC, 151872, 8);

        // Issue parallel s1/s2 MTE2 DMAs + init negOne/mask/deqScale early, 100% hidden behind AIC!
        copy_gm_to_ubuf_align_b32((__ubuf__ float*)s1Ub.GetPhyAddr(), (__gm__ float*)s1Addr, 0, 1, 4, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b32((__ubuf__ float*)s2Ub.GetPhyAddr(), (__gm__ float*)s2Addr, 0, 1, 4, 0, 0, 0, 0);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
        SetMaskNorm();
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        Duplicate<float, false>(negOne, -1.0f, 64, 1, 1, 8);

        uint32_t rowBlock, colBlock;
        if (splitTail) {
            const uint32_t fullCols = colTiles - 1U;
            const uint32_t fullTasks = rTiles * fullCols;
            if (cubeId < fullTasks) {
                rowBlock = cubeId / fullCols;
                colBlock = cubeId % fullCols;
            } else {
                rowBlock = cores - 1U - cubeId;
                colBlock = colTiles - 1U;
            }
        } else {
            rowBlock = cubeId / colTiles;
            colBlock = cubeId % colTiles;
        }
        const uint32_t row = rowBlock * tileM;
        const uint32_t col = colBlock * tileN;
        const uint32_t rows = MinU32(tileM, M - row);
        const uint32_t cols = MinU32(tileN, N - col);
        const uint32_t split = (rows + 1U) >> 1;
        const uint32_t myRowOff = subId ? split : 0U;
        const uint32_t myRows = subId ? (rows - split) : split;

        GlobalTensor<int32_t> slotPtr;
        GlobalTensor<int8_t> yGm;
        GlobalTensor<float> maximaGm;
        slotPtr.SetGlobalBuffer((__gm__ int32_t*)workspace + uint64_t(cubeId) * slotElements);
        yGm.SetGlobalBuffer((__gm__ int8_t*)yAddr);
        maximaGm.SetGlobalBuffer((__gm__ float*)(workspace + maximaOff));

        WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
        const float merged = s1Ub.GetValue(0) * s2Ub.GetValue(0);

        const UnaryRepeatParams u1{1, 1, 8, 8};
        const BinaryRepeatParams b1{1, 1, 1, 8, 8, 8};
        const uint32_t rowStrideUb = Align32U32(cols);
        const bool streamMHalf = (tileM == 64U) && (tileN <= 64U) && (rows >= 32U) && (Align32U32(K) <= 384U);
        const uint32_t h0Rows = (rows + 1U) >> 1;
        const uint32_t h1Rows = rows - h0Rows;
        const uint32_t sp0 = (h0Rows + 1U) >> 1;
        const uint32_t myRowOff0 = subId ? sp0 : 0U;
        const uint32_t myRows0 = subId ? (h0Rows - sp0) : sp0;
        const uint32_t sp1 = (h1Rows + 1U) >> 1;
        const uint32_t myRowOff1 = subId ? sp1 : 0U;
        const uint32_t myRows1 = subId ? (h1Rows - sp1) : sp1;
        const uint32_t h0Elems = myRows0 * rowStrideUb;
        const uint32_t h1Elems = myRows1 * rowStrideUb;
        const bool zeroTail = (cols == slotStride) || ((cols & 7U) == 0U && rowStrideUb == cols);

        uint32_t batchRowsMax = k7Vt / rowStrideUb;
        if (batchRowsMax > 1U && ((batchRowsMax * rowStrideUb) & 63U) != 0U) {
            batchRowsMax &= ~1U;
        }
        LocalTensor<half> maxBuf(TPosition::VECCALC, 0, 16384);      // BG0 (%512==0) vs uBase BG3 (%512==256)!
        LocalTensor<half> tmpBuf(TPosition::VECCALC, 33024, 16384);  // BG1 (%512==256) vs maxBuf BG0!
        bool h0MaxReady = false;
        uint32_t uCursor = 0U;

        if (streamMHalf) {
            const uint32_t h0Pad = (h0Elems + 63U) & ~63U;
            const uint32_t h1Pad = (h1Elems + 63U) & ~63U;
            // Pre-zero iBuf[4096] hidden behind AIC when !zeroTail so H1 prefetch runs pure async MTE2 without PIPE_V stall!
            if (!zeroTail) {
                Duplicate<int32_t, false>(iBuf[4096], int32_t(0), 64, static_cast<uint8_t>(h1Pad >> 6), 1, 8);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            }
            CrossCoreWaitFlag(FLAG_READY_0);
            FastLoadRingBatch(iBuf[0], slotPtr[myRowOff0 * slotStride], myRows0, cols, rowStrideUb, slotStride);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            const uint8_t rep0 = static_cast<uint8_t>(h0Pad >> 6);
            const uint8_t repH0 = rep0 >> 1;
            const UnaryRepeatParams f2h0{1, 1, 4, 8};
            const UnaryRepeatParams h2f0{1, 1, 8, 4};
            auto hG0 = g.ReinterpretCast<half>();
            if (zeroTail && h0Pad > h0Elems) {
                Duplicate(iBuf[h0Elems], int32_t(0), h0Pad - h0Elems, 1, 1, 8);
                SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                PipeBarrier<PIPE_V>();
            }
            Cast<float, int32_t, false>(f, iBuf[0], RoundMode::CAST_RINT, 64, rep0, u1);
            PipeBarrier<PIPE_V>();
            Muls<float, false>(g, f, -merged, 64, rep0, u1);
            PipeBarrier<PIPE_V>(); Cast<half, float, false>(uBase[0], g, RoundMode::CAST_RINT, 64, rep0, f2h0);
            PipeBarrier<PIPE_V>(); Cast<float, half, false>(g, uBase[0], RoundMode::CAST_NONE, 64, rep0, h2f0);
            PipeBarrier<PIPE_V>(); Exp<float, false>(f, g, 64, rep0, u1);
            PipeBarrier<PIPE_V>(); Adds<float, false>(g, f, 1.0f, 64, rep0, u1);
            PipeBarrier<PIPE_V>();

            // Prefetch H1 into iBuf[4096] BEFORE H0's Div+Cast+Mul+AbsMax so H1 MTE2 overlaps H0 tail!
            CrossCoreWaitFlag(FLAG_READY_0 + 1U);
            if (cols == slotStride) {
                DataCopy(iBuf[4096], slotPtr[(h0Rows + myRowOff1) * slotStride], myRows1 * cols);
            } else if ((cols & 7U) == 0U && rowStrideUb == cols) {
                DataCopy(iBuf[4096], slotPtr[(h0Rows + myRowOff1) * slotStride], DataCopyParams{
                    static_cast<uint16_t>(myRows1), static_cast<uint16_t>(cols >> 3),
                    static_cast<uint16_t>((slotStride - cols) >> 3), 0
                });
            } else {
                const uint32_t alignedInts = (cols + 7U) & ~7U;
                DataCopyPad(iBuf[4096], slotPtr[(h0Rows + myRowOff1) * slotStride],
                            DataCopyExtParams{static_cast<uint16_t>(myRows1), cols * 4U,
                                              (slotStride - cols) * 4U, (rowStrideUb - alignedInts) >> 3, 0},
                            {true, 0, static_cast<uint8_t>(alignedInts - cols), 0});
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

            Div<float, false>(f, negOne, g, 64, rep0, BinaryRepeatParams{1, 0, 1, 8, 0, 8});
            PipeBarrier<PIPE_V>(); Cast<half, float, false>(hG0, f, RoundMode::CAST_RINT, 64, rep0, f2h0);
            PipeBarrier<PIPE_V>();
            if (repH0 > 0U) {
                Mul<half, false>(uBase[0], hG0, uBase[0], 128, repH0, b1);
            }
            if (rep0 & 1U) {
                const uint32_t tailOff = uint32_t(repH0) * 128U;
                if (repH0 > 0U) PipeBarrier<PIPE_V>();
                Mul(uBase[tailOff], hG0[tailOff], uBase[tailOff], 64, 1, {1, 1, 1, 4, 4, 4});
                SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            }
            PipeBarrier<PIPE_V>();
            uCursor = h0Elems;
            (void)h0MaxReady;
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            FastActivateNoMax(iBuf[4096], uBase[h0Elems], h1Elems, merged, f, g, negOne, zeroTail, EVENT_ID1);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            uCursor += h1Elems;
            PipeBarrier<PIPE_V>();
        } else if (myRows > 0U && (myRows * rowStrideUb) == 4096U && cols == slotStride && cols == rowStrideUb) {
            CrossCoreWaitFlag(FLAG_READY_0);
            DataCopy(iBuf, slotPtr[myRowOff * slotStride], 4096U);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            QmmSetAllLanesMask();
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
            vconv_s322f32(reinterpret_cast<__ubuf__ float*>(f.GetPhyAddr()),
                          reinterpret_cast<__ubuf__ int32_t*>(iBuf.GetPhyAddr()), 64U, 1U, 1U, 8U, 8U);
#else
            Cast(f, iBuf, RoundMode::CAST_NONE, 4096U);
            PipeBarrier<PIPE_V>();
#endif
            LocalTensor<half> negH4k(TPosition::VECCALC, 0U, 4096U);
            LocalTensor<half> hPre4k(TPosition::VECCALC, 16896U, 4096U);
            LocalTensor<half> hPost4k(TPosition::VECCALC, 16640U, 4096U);
            QmmActivatePosSiLUOop(f, g, negH4k, hPre4k, hPost4k, negOne, uBase, merged, 4096U);
            PipeBarrier<PIPE_V>();
            uCursor = 4096U;
        } else {
            CrossCoreWaitFlag(FLAG_READY_0);
            if (myRows > 0U) {
                const uint32_t numBatches = (myRows + batchRowsMax - 1U) / batchRowsMax;
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);

                for (uint32_t b = 0U; b < numBatches; ++b) {
                    const uint32_t rCur = b * batchRowsMax;
                    const uint32_t bRowsCur = MinU32(batchRowsMax, myRows - rCur);
                    const uint32_t batchElems = bRowsCur * rowStrideUb;
                    const uint32_t padded = (batchElems + 63U) & ~63U;
                    const uint8_t rep = static_cast<uint8_t>(padded >> 6);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    FastLoadRingBatch(iBuf, slotPtr[(myRowOff + rCur) * slotStride],
                                      bRowsCur, cols, rowStrideUb, slotStride);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    if (zeroTail && padded > batchElems) {
                        Duplicate(iBuf[batchElems], int32_t(0), padded - batchElems, 1, 1, 8);
                        QmmSetAllLanesMask();
                        PipeBarrier<PIPE_V>();
                    }
                    Cast<float, int32_t, false>(f, iBuf, RoundMode::CAST_RINT, 64, rep, u1);
                    PipeBarrier<PIPE_V>();
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    FastActivateTail(uBase[uCursor], batchElems, merged, f, g, negOne);
                    uCursor += batchElems;
                }
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                PipeBarrier<PIPE_V>();
            }
        }

        const uint32_t k7Eff = (uCursor + 63U) & ~63U;
        FastReduceSiLUMaxOnly<false>(fMax, uBase, k7Eff, maxBuf, tmpBuf, 16384U);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(maximaGm[worker * 8U], fMax, 8);
        ffts_cross_core_sync(PIPE_MTE3, AscendC::GetffstMsg(0x0, AscendC::SYNC_AIV_ONLY_ALL));
        const bool fusedP2 = streamMHalf && (uCursor > 0U) && (((uCursor + 255U) & ~255U) <= k7Vt);
        bool canOverlap = fusedP2 || streamMHalf || (myRows > 0U);
        if (canOverlap) {
            const uint32_t pad0 = fusedP2
                ? ((uCursor + 127U) & ~127U)
                : (streamMHalf ? ((h0Elems + 127U) & ~127U)
                               : ((MinU32(batchRowsMax, myRows) * rowStrideUb + 127U) & ~127U));
            PipeBarrier<PIPE_V>();
            QmmSetAllLanesMask();
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
            vconv_f162f32(reinterpret_cast<__ubuf__ float*>(g.GetPhyAddr()),
                          reinterpret_cast<__ubuf__ half*>(uBase.GetPhyAddr()),
                          static_cast<uint8_t>(pad0 >> 6U), 1U, 1U, 8U, 4U);
#else
            Cast(g, uBase[0], RoundMode::CAST_NONE, pad0);
#endif
        }
        wait_flag_dev(AscendC::SYNC_AIV_ONLY_ALL);
        DataCopy(statBuf, maximaGm, workers * 8U);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        float maximum = FastScalarMax(statBuf, workers);
        if (__builtin_expect(maximum < SILU_ABS_THRESHOLD, 0)) {
            LocalTensor<half> cMax(TPosition::VECCALC, 0U, 128);
            LocalTensor<half> cTmp(TPosition::VECCALC, 512U, 128);
            maximum = ColdAbsMaxSyncInline(uBase, k7Eff, cMax, cTmp, fMax, maximaGm, statBuf, worker, workers);
            canOverlap = false;
        }
        const float scale = (maximum > 0.0f) ? (maximum / 127.0f) : 1.0f;
        float invScale = 1.0f;
        const bool useMuls = TryExactInvScale(maximum, scale, invScale);
        if (worker == 0U) {
            StoreScaleBypass(scaleAddr, scale);
        }

        if (uCursor > 0U) {
            QmmSetAllLanesMask();
            if (!useMuls) {
                Duplicate<float, false>(denom, scale, 64, 1, 1, 8);
            }
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
            const uint32_t numP2 = fusedP2 ? 1U : (streamMHalf ? 2U : ((myRows + batchRowsMax - 1U) / batchRowsMax));
            uint32_t qCursor = 0U;
            uint32_t qPing = 0U;
            for (uint32_t p2 = 0U; p2 < numP2; ++p2) {
                const uint32_t batchElems = fusedP2
                    ? uCursor
                    : ((streamMHalf ? (p2 ? myRows1 : myRows0)
                                    : MinU32(batchRowsMax, myRows - p2 * batchRowsMax)) * rowStrideUb);
                const uint32_t outOff = qPing * k7Vt;
                const event_t qEv = static_cast<event_t>(qPing);
                QmmQuantizePosBatch(uBase[qCursor], outPool[outOff], batchElems, g, f,
                                    g.ReinterpretCast<half>(), denom,
                                    useMuls, invScale, canOverlap && (p2 == 0U), true, qEv, true);
                SetFlag<HardEvent::V_MTE3>(qEv);
                WaitFlag<HardEvent::V_MTE3>(qEv);
                const uint32_t nSt = fusedP2 ? 2U : 1U;
                for (uint32_t st = 0U; st < nSt; ++st) {
                    const uint32_t stRows = fusedP2
                        ? (st ? myRows1 : myRows0)
                        : (streamMHalf ? (p2 ? myRows1 : myRows0)
                                       : MinU32(batchRowsMax, myRows - p2 * batchRowsMax));
                    const uint32_t stRow = row + (fusedP2
                        ? (st ? (h0Rows + myRowOff1) : myRowOff0)
                        : (streamMHalf ? (p2 ? (h0Rows + myRowOff1) : myRowOff0)
                                       : (myRowOff + p2 * batchRowsMax)));
                    const uint32_t stOff = outOff + (st ? h0Elems : 0U);
                    FastStoreY(yGm[uint64_t(stRow) * N + col], outPool[stOff], stRows, cols, N, tileN);
                }
                SetFlag<HardEvent::MTE3_V>(qEv);
                qCursor += batchElems;
                qPing ^= 1U;
            }
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }
        if (worker == 0U) {
            FenceScaleBypass();
        }
        PipeBarrier<PIPE_ALL>();
    }
}

// Key 11 (MIX_AIC_1_2, dedicated Streaming N-Quarter L0C overlap, e.g. #09 512x512x1024 TT):
// Loads A ONCE into L1 during Q0 (Latin-square rotated), wakes AIV at ~3.8us after Q0,
// streams B1..B3 overlapped with AIV activating Q0..Q2 + deferred mega-chunk AbsMax!
__aicore__ inline void RunFastSingleTileNQ(GM_ADDR x1, GM_ADDR x2, GM_ADDR s1Addr, GM_ADDR s2Addr,
    GM_ADDR yAddr, GM_ADDR scaleAddr, GM_ADDR workspace, GM_ADDR tiling)
{
    const auto* t64 = reinterpret_cast<const __gm__ uint64_t*>(tiling);
    const uint64_t w0 = t64[0];
    const uint64_t w1 = t64[1];

    const uint32_t M = static_cast<uint32_t>(w0 & 0x3FFFU);
    const uint32_t N = static_cast<uint32_t>((w0 >> 14) & 0x3FFFU);
    const uint32_t K = static_cast<uint32_t>((w0 >> 28) & 0x3FFFU);
    const uint32_t cores = static_cast<uint32_t>((w0 >> 44) & 0x1FU);
    const uint32_t slotElements = static_cast<uint32_t>((w1 >> 26) & 0xFFFFU);
    const uint64_t maximaOff = ((w1 >> 42) & 0xFFFFFULL) << 8;
    const uint32_t colTiles = N >> 7U;
    const uint32_t nhNumK = K >> 8U;

    if ASCEND_IS_AIC {
        SetAtomicNone();
        SetMaskNorm();
        SetLoadDataBoundary(0ULL);
        SetLoadDataPaddingValue(0ULL);
        set_nd_para(1ULL);

        const uint32_t cubeId = GetBlockIdx();
        if (cubeId >= cores) { return; }
        const uint32_t rowBlock = cubeId / colTiles;
        const uint32_t colBlock = cubeId % colTiles;
        const uint32_t row = rowBlock << 7U;
        const uint32_t col = colBlock << 7U;
        const uint32_t kRotBase = (rowBlock + colBlock) % nhNumK;

        GlobalTensor<int8_t> aGm, bGm;
        GlobalTensor<int32_t> slotPtr;
        aGm.SetGlobalBuffer((__gm__ int8_t*)x1);
        bGm.SetGlobalBuffer((__gm__ int8_t*)x2);
        slotPtr.SetGlobalBuffer((__gm__ int32_t*)workspace + uint64_t(cubeId) * slotElements);

        if (nhNumK >= 2U && nhNumK <= 4U) {
            // 2-wave N-half (128x64 x 2) with all A slabs L1-resident, 2-deep separate A/B prefetch,
            // and Snake-K L0A reuse across Wave 0 -> Wave 1!
            const uint32_t l1B0Base = nhNumK * 32768U;
            const uint32_t l1B1Base = l1B0Base + nhNumK * 16384U;
            LocalTensor<int8_t> l0ABase(TPosition::A2, 0U, 2U * CUBE_L0_SLOT_BYTES);
            LocalTensor<int8_t> l0BBase(TPosition::B2, 0U, 2U * 16384U);
            LocalTensor<int32_t> l0CBase(TPosition::CO1, 0U, 2U * CUBE_L0C_SLOT_ELEMS);

            // Preload first 2 K-slabs of A and B(N-half 0) with disjoint A/B MTE2_MTE1 events.
            for (uint32_t kc = 0U; kc < 2U; ++kc) {
                uint32_t rc = kc + kRotBase;
                if (rc >= nhNumK) { rc -= nhNumK; }
                const uint32_t kOff = rc << 8U;
                LocalTensor<int8_t> l1A(TPosition::A1, kc * 32768U, 32768U);
                LocalTensor<int8_t> l1B0(TPosition::B1, l1B0Base + kc * 16384U, 16384U);
                FastLoadA_GM2L1(l1A, aGm, row, kOff, 128U, 256U, M, K, true);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(kc));
                FastLoadB_GM2L1(l1B0, bGm, col, kOff, 64U, 256U, N, K, true);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + kc));
            }

            // Wave 0: cols [col .. col+63]
            for (uint32_t kc = 0U; kc < nhNumK; ++kc) {
                const uint32_t abSlot = kc & 1U;
                const event_t abEv = static_cast<event_t>(abSlot);
                if (kc >= 2U) {
                    WaitFlag<HardEvent::M_MTE1>(abEv);
                }
                LocalTensor<int8_t> l1A(TPosition::A1, kc * 32768U, 32768U);
                LocalTensor<int8_t> l1B0(TPosition::B1, l1B0Base + kc * 16384U, 16384U);
                WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(kc));
                FastLoadA_L1ToL0A(l0ABase[abSlot * CUBE_L0_SLOT_BYTES], l1A, 128U, 256U, 128U, 256U, 0U, true);
                WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + kc));
                FastLoadB_L1ToL0B(l0BBase[abSlot * 16384U], l1B0, 64U, 256U, 64U, 256U, 0U, 0U, true);
                SetFlag<HardEvent::MTE1_M>(abEv);

                const uint32_t pf = kc + 2U;
                if (pf < nhNumK) {
                    uint32_t rcPf = pf + kRotBase;
                    if (rcPf >= nhNumK) { rcPf -= nhNumK; }
                    const uint32_t kOff = rcPf << 8U;
                    LocalTensor<int8_t> pfA(TPosition::A1, pf * 32768U, 32768U);
                    LocalTensor<int8_t> pfB0(TPosition::B1, l1B0Base + pf * 16384U, 16384U);
                    FastLoadA_GM2L1(pfA, aGm, row, kOff, 128U, 256U, M, K, true);
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(pf));
                    FastLoadB_GM2L1(pfB0, bGm, col, kOff, 64U, 256U, N, K, true);
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + pf));
                } else {
                    // Prefetch B(N-half 1) matching the 2 L0A-resident tail slabs for Snake-K reuse!
                    const uint32_t w1 = pf - nhNumK;
                    const uint32_t aIdx = nhNumK - 2U + w1;
                    uint32_t rcPf = aIdx + kRotBase;
                    if (rcPf >= nhNumK) { rcPf -= nhNumK; }
                    LocalTensor<int8_t> pfB1(TPosition::B1, l1B1Base + w1 * 16384U, 16384U);
                    FastLoadB_GM2L1(pfB1, bGm, col + 64U, rcPf << 8U, 64U, 256U, N, K, true);
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + w1));
                }

                WaitFlag<HardEvent::MTE1_M>(abEv);
                MmadParams mp{128U, 64U, 256U, 0U, false, (kc == 0U)};
                Mmad(l0CBase[0], l0ABase[abSlot * CUBE_L0_SLOT_BYTES], l0BBase[abSlot * 16384U], mp);
                SetFlag<HardEvent::M_MTE1>(abEv);
            }

            SetFlag<HardEvent::M_FIX>(EVENT_ID0);
            WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
            copy_matrix_cc_to_gm(
                (__gm__ int32_t*)slotPtr[0].GetPhyAddr(),
                (__cc__ int32_t*)l0CBase[0].GetPhyAddr(),
                0, 64U, 128U, 64U, 128U, 0,
                QuantMode_t::NoQuant, 0, false, true);
            CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_READY_0);

            // Wave 1: cols [col+64 .. col+127] — first 2 steps reuse L0A directly (0 LoadDataWithTranspose!)
            for (uint32_t w1 = 0U; w1 < nhNumK; ++w1) {
                const uint32_t abSlot = (nhNumK + w1) & 1U;
                const event_t abEv = static_cast<event_t>(abSlot);
                WaitFlag<HardEvent::M_MTE1>(abEv);
                if (w1 >= 2U) {
                    const uint32_t aIdx = w1 - 2U;
                    LocalTensor<int8_t> l1A(TPosition::A1, aIdx * 32768U, 32768U);
                    FastLoadA_L1ToL0A(l0ABase[abSlot * CUBE_L0_SLOT_BYTES], l1A, 128U, 256U, 128U, 256U, 0U, true);
                }
                LocalTensor<int8_t> l1B1(TPosition::B1, l1B1Base + w1 * 16384U, 16384U);
                WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + w1));
                FastLoadB_L1ToL0B(l0BBase[abSlot * 16384U], l1B1, 64U, 256U, 64U, 256U, 0U, 0U, true);
                SetFlag<HardEvent::MTE1_M>(abEv);

                const uint32_t pfW1 = w1 + 2U;
                if (pfW1 < nhNumK) {
                    const uint32_t aIdxPf = pfW1 - 2U;
                    uint32_t rcPf = aIdxPf + kRotBase;
                    if (rcPf >= nhNumK) { rcPf -= nhNumK; }
                    LocalTensor<int8_t> pfB1(TPosition::B1, l1B1Base + pfW1 * 16384U, 16384U);
                    FastLoadB_GM2L1(pfB1, bGm, col + 64U, rcPf << 8U, 64U, 256U, N, K, true);
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + pfW1));
                }

                WaitFlag<HardEvent::MTE1_M>(abEv);
                MmadParams mp{128U, 64U, 256U, 0U, false, (w1 == 0U)};
                Mmad(l0CBase[CUBE_L0C_SLOT_ELEMS], l0ABase[abSlot * CUBE_L0_SLOT_BYTES], l0BBase[abSlot * 16384U], mp);
                if (w1 + 2U < nhNumK) {
                    SetFlag<HardEvent::M_MTE1>(abEv);
                }
            }

            SetFlag<HardEvent::M_FIX>(EVENT_ID1);
            WaitFlag<HardEvent::M_FIX>(EVENT_ID1);
            copy_matrix_cc_to_gm(
                (__gm__ int32_t*)slotPtr[8192U].GetPhyAddr(),
                (__cc__ int32_t*)l0CBase[CUBE_L0C_SLOT_ELEMS].GetPhyAddr(),
                0, 64U, 128U, 64U, 128U, 0,
                QuantMode_t::NoQuant, 0, false, true);
            CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_READY_0 + 1U);
            PipeBarrier<PIPE_ALL>();
            return;
        }

        // General nhNumK > 4 streaming fallback (4-slot L1 ring, full 128x128 L0C)
        LocalTensor<int8_t> l0ABase(TPosition::A2, 0U, 2U * CUBE_L0_SLOT_BYTES);
        LocalTensor<int8_t> l0BBase(TPosition::B2, 0U, 2U * CUBE_L0_SLOT_BYTES);
        LocalTensor<int32_t> l0C(TPosition::CO1, 0U, CUBE_L0C_SLOT_ELEMS);
        const uint32_t preN = MinU32(nhNumK, 3U);
        for (uint32_t kc = 0U; kc < preN; ++kc) {
            uint32_t rc = kc + kRotBase;
            if (rc >= nhNumK) { rc -= nhNumK; }
            const uint32_t kOff = rc << 8U;
            LocalTensor<int8_t> l1A(TPosition::A1, kc * 65536U, 32768U);
            LocalTensor<int8_t> l1B(TPosition::B1, kc * 65536U + 32768U, 32768U);
            FastLoadA_GM2L1(l1A, aGm, row, kOff, 128U, 256U, M, K, true);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(kc));
            FastLoadB_GM2L1(l1B, bGm, col, kOff, 128U, 256U, N, K, true);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + kc));
        }
        for (uint32_t kc = 0U; kc < nhNumK; ++kc) {
            const uint32_t sSlot = kc & 3U;
            const uint32_t abSlot = kc & 1U;
            const event_t abEv = static_cast<event_t>(abSlot);
            if (kc >= 2U) { WaitFlag<HardEvent::M_MTE1>(abEv); }
            LocalTensor<int8_t> l1A(TPosition::A1, sSlot * 65536U, 32768U);
            LocalTensor<int8_t> l1B(TPosition::B1, sSlot * 65536U + 32768U, 32768U);
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(sSlot));
            FastLoadA_L1ToL0A(l0ABase[abSlot * CUBE_L0_SLOT_BYTES], l1A, 128U, 256U, 128U, 256U, 0U, true);
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + sSlot));
            FastLoadB_L1ToL0B(l0BBase[abSlot * CUBE_L0_SLOT_BYTES], l1B, 128U, 256U, 128U, 256U, 0U, 0U, true);
            SetFlag<HardEvent::MTE1_M>(abEv);
            if (kc + 4U < nhNumK) { SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(sSlot)); }
            const uint32_t pf = kc + 3U;
            if (pf < nhNumK) {
                const uint32_t pfSlot = pf & 3U;
                if (pf >= 4U) { WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(pfSlot)); }
                uint32_t rcPf = pf + kRotBase;
                if (rcPf >= nhNumK) { rcPf -= nhNumK; }
                const uint32_t kOff = rcPf << 8U;
                LocalTensor<int8_t> pfA(TPosition::A1, pfSlot * 65536U, 32768U);
                LocalTensor<int8_t> pfB(TPosition::B1, pfSlot * 65536U + 32768U, 32768U);
                FastLoadA_GM2L1(pfA, aGm, row, kOff, 128U, 256U, M, K, true);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(pfSlot));
                FastLoadB_GM2L1(pfB, bGm, col, kOff, 128U, 256U, N, K, true);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + pfSlot));
            }
            WaitFlag<HardEvent::MTE1_M>(abEv);
            MmadParams mp{128U, 128U, 256U, 0U, false, (kc == 0U)};
            Mmad(l0C, l0ABase[abSlot * CUBE_L0_SLOT_BYTES], l0BBase[abSlot * CUBE_L0_SLOT_BYTES], mp);
            if (kc + 2U < nhNumK) { SetFlag<HardEvent::M_MTE1>(abEv); }
        }
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
        copy_matrix_cc_to_gm(
            (__gm__ int32_t*)slotPtr[0].GetPhyAddr(),
            (__cc__ int32_t*)l0C.GetPhyAddr(),
            0, 128U, 128U, 128U, 128U, 0,
            QuantMode_t::NoQuant, 0, false, true);
        CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_READY_0);
        PipeBarrier<PIPE_ALL>();
        return;
    }

    if ASCEND_IS_AIV {
        SetAtomicNone();
        SetMaskNorm();
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

        const uint32_t workers = cores * 2U;
        const uint32_t worker = GetBlockIdx();
        if (worker >= workers) { return; }
        const uint32_t cubeId = worker >> 1U;
        const uint32_t subId = GetSubBlockIdx();
        const uint32_t rowBlock = cubeId / colTiles;
        const uint32_t colBlock = cubeId % colTiles;
        const uint32_t row = rowBlock << 7U;
        const uint32_t col = colBlock << 7U;
        const uint32_t myRowOff = subId ? 64U : 0U;
        const bool twoWaveN = (nhNumK >= 2U && nhNumK <= 4U);

        // 4-color BG-disjoint static UB layout:
        // iBase(BG0), outPool(BG1), f(BG1), g(BG2), uBase(BG3), hTmp0(BG0), hTmp1(BG2), statBuf/denom/negOne(BG0)
        LocalTensor<int32_t> iBase(TPosition::VECCALC, 0U, 8192U);
        LocalTensor<int8_t> outPool(TPosition::VECCALC, 33024U, 8192U);   // BG1 (%1024==256)
        LocalTensor<float> f(TPosition::VECCALC, 49408U, 4096U);          // BG1 (%1024==256)
        LocalTensor<float> g(TPosition::VECCALC, 66048U, 4096U);          // BG2 (%1024==512)
        LocalTensor<half> uBase(TPosition::VECCALC, 82688U, 8192U);       // BG3 (%1024==768)
        LocalTensor<half> hTmp0(TPosition::VECCALC, 99328U, 4096U);       // BG0 (%1024==0)
        LocalTensor<half> hTmp1(TPosition::VECCALC, 108032U, 4096U);      // BG2 (%1024==512)
        LocalTensor<float> statBuf(TPosition::VECCALC, 116736U, 512U);    // BG0
        LocalTensor<float> s1Ub(TPosition::VECCALC, 118784U, 8U);
        LocalTensor<float> s2Ub(TPosition::VECCALC, 118816U, 8U);
        LocalTensor<float> denom(TPosition::VECCALC, 119808U, 8U);        // BG0 (%1024==0)
        LocalTensor<float> negOne(TPosition::VECCALC, 119840U, 8U);       // BG0 (%1024==32)

        // Fire s1/s2 MTE2 & negOne init BEFORE AIC sync (100% hidden behind AIC Wave 0!)
        copy_gm_to_ubuf_align_b32((__ubuf__ float*)s1Ub.GetPhyAddr(), (__gm__ float*)s1Addr, 0, 1, 4, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b32((__ubuf__ float*)s2Ub.GetPhyAddr(), (__gm__ float*)s2Addr, 0, 1, 4, 0, 0, 0, 0);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
        Duplicate(negOne, -1.0f, 8, 1, 1, 1);
        PipeBarrier<PIPE_V>();
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

        GlobalTensor<int32_t> slotPtr;
        GlobalTensor<int8_t> yGm;
        GlobalTensor<float> maximaGm;
        slotPtr.SetGlobalBuffer((__gm__ int32_t*)workspace + uint64_t(cubeId) * slotElements);
        yGm.SetGlobalBuffer((__gm__ int8_t*)yAddr);
        maximaGm.SetGlobalBuffer((__gm__ float*)(workspace + maximaOff));

        WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
        const float merged = s1Ub.GetValue(0) * s2Ub.GetValue(0);

        // Pass 1: 2 x 4096-elem zero-barrier 4-color BG-disjoint +SiLU (0 vmins, 0 vabs!)
        for (uint32_t w = 0U; w < 2U; ++w) {
            const uint32_t iOff = w * 4096U;
            const uint32_t uOff = w * 4096U;
            const event_t ev = static_cast<event_t>(w);
            if (twoWaveN) {
                CrossCoreWaitFlag(FLAG_READY_0 + w);
                DataCopy(iBase[iOff], slotPtr[w * 8192U + (subId ? 4096U : 0U)], 4096U);
                SetFlag<HardEvent::MTE2_V>(ev);
            } else if (w == 0U) {
                CrossCoreWaitFlag(FLAG_READY_0);
                DataCopy(iBase[0], slotPtr[(subId ? 8192U : 0U)], 4096U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                DataCopy(iBase[4096U], slotPtr[(subId ? 8192U : 0U) + 4096U], 4096U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }
            WaitFlag<HardEvent::MTE2_V>(ev);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
            {
                __ubuf__ int32_t* pI = reinterpret_cast<__ubuf__ int32_t*>(iBase[iOff].GetPhyAddr());
                __ubuf__ float* pF = reinterpret_cast<__ubuf__ float*>(f.GetPhyAddr());
                __ubuf__ float* pG = reinterpret_cast<__ubuf__ float*>(g.GetPhyAddr());
                __ubuf__ float* pNegOne = reinterpret_cast<__ubuf__ float*>(negOne.GetPhyAddr());
                __ubuf__ half* pU = reinterpret_cast<__ubuf__ half*>(uBase[uOff].GetPhyAddr());
                __ubuf__ half* pHF = reinterpret_cast<__ubuf__ half*>(f.GetPhyAddr());
                vconv_s322f32(pF, pI, 64U, 1U, 1U, 8U, 8U);
                vmuls(pG, pF, static_cast<float>(-merged), 64U, 1U, 1U, 8U, 8U);
                vconv_f322f16r(pU, pG, 64U, 1U, 1U, 4U, 8U);
                vconv_f162f32(pF, pU, 64U, 1U, 1U, 8U, 4U);
                vexp(pG, pF, 32U, 1U, 1U, 8U, 8U);
                vexp(pG + 2048U, pF + 2048U, 32U, 1U, 1U, 8U, 8U);
                vadds(pF, pG, 1.0f, 32U, 1U, 1U, 8U, 8U);
                vadds(pF + 2048U, pG + 2048U, 1.0f, 32U, 1U, 1U, 8U, 8U);
                vdiv(pG, pNegOne, pF, 32U, 1U, 0U, 1U, 8U, 0U, 8U);
                vdiv(pG + 2048U, pNegOne, pF + 2048U, 32U, 1U, 0U, 1U, 8U, 0U, 8U);
                vconv_f322f16r(pHF, pG, 32U, 1U, 1U, 4U, 8U);
                vconv_f322f16r(pHF + 2048U, pG + 2048U, 32U, 1U, 1U, 4U, 8U);
                vmul(pU, pHF, pU, 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            }
#else
            Cast<float, int32_t, false>(f, iBase[iOff], RoundMode::CAST_RINT, 64, 64, {1, 1, 8, 8});
            PipeBarrier<PIPE_V>();
            FastActivateTail(uBase[uOff], 4096U, merged, f, g, negOne);
#endif
        }
        PipeBarrier<PIPE_V>();

        // Local +SiLU Max-Only reduction (skips vabs!) + 4B compact cross-core GlobalMax overlapped with Wave-0 Cast!
        LocalTensor<half> maxBuf(TPosition::VECCALC, 0U, 8192U);       // BG0 inside dead iBase
        LocalTensor<half> tmpBuf(TPosition::VECCALC, 16896U, 8192U);   // BG2 inside dead iBase
        FastReduceSiLUMaxOnly<true>(s1Ub, uBase, 8192U, maxBuf, tmpBuf, 8192U);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyPad(maximaGm[worker], s1Ub, {1U, static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U});
        ffts_cross_core_sync(PIPE_MTE3, AscendC::GetffstMsg(0x0, AscendC::SYNC_AIV_ONLY_ALL));
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        PipeBarrier<PIPE_V>();
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
        vconv_f162f32(reinterpret_cast<__ubuf__ float*>(g.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ half*>(uBase[0].GetPhyAddr()), 64U, 1U, 1U, 8U, 4U);
#else
        Cast<float, half, false>(g, uBase[0], RoundMode::CAST_NONE, 64, 64, {1, 1, 8, 4});
#endif
        bool p2CastDone = true;
        wait_flag_dev(AscendC::SYNC_AIV_ONLY_ALL);
        const uint32_t readW = (workers + 7U) & ~7U;
        DataCopy(statBuf, maximaGm, readW);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WholeReduceMax<float>(s1Ub, statBuf, workers, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        float maximum = s1Ub.GetValue(0);
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        if (__builtin_expect(maximum < SILU_ABS_THRESHOLD, 0)) {
            LocalTensor<half> cMax(TPosition::VECCALC, 0U, 128U);
            LocalTensor<half> cTmp(TPosition::VECCALC, 512U, 128U);
            maximum = ColdAbsMaxSyncInline(uBase, 8192U, cMax, cTmp, s1Ub, maximaGm, statBuf, worker, workers);
            p2CastDone = false;
            SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        }

        const float scale = (maximum > 0.0f) ? (maximum / 127.0f) : 1.0f;
        if (worker == 0U) {
            StoreScaleBypass(scaleAddr, scale);
        }

        float invScale = 1.0f;
        const bool useMuls = TryExactInvScale(maximum, scale, invScale);
        if (twoWaveN) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
            if (useMuls) {
                __ubuf__ float* pG = reinterpret_cast<__ubuf__ float*>(g.GetPhyAddr());
                __ubuf__ float* pF = reinterpret_cast<__ubuf__ float*>(f.GetPhyAddr());
                __ubuf__ half* pH0 = reinterpret_cast<__ubuf__ half*>(hTmp0.GetPhyAddr());
                __ubuf__ half* pH1 = reinterpret_cast<__ubuf__ half*>(hTmp1.GetPhyAddr());
                if (!p2CastDone) {
                    vconv_f162f32(pG, reinterpret_cast<__ubuf__ half*>(uBase[0].GetPhyAddr()), 64U, 1U, 1U, 8U, 4U);
                }
                vmuls(pF, pG, static_cast<float>(invScale), 64U, 1U, 1U, 8U, 8U);
                vconv_f322f16o(pH0, pF, 64U, 1U, 1U, 4U, 8U);
                vconv_f162f32(pG, reinterpret_cast<__ubuf__ half*>(uBase[4096U].GetPhyAddr()), 64U, 1U, 1U, 8U, 4U);
                vmuls(pF, pG, static_cast<float>(invScale), 64U, 1U, 1U, 8U, 8U);
                vconv_f322f16o(pH1, pF, 64U, 1U, 1U, 4U, 8U);
                PipeBarrier<PIPE_V>();
                set_vector_mask(0ULL, ~0ULL);
                vconv_f162s8r(reinterpret_cast<__ubuf__ int8_t*>(outPool[0].GetPhyAddr()), pH0, 64U, 1U, 1U, 4U, 4U);
                vconv_f162s8r(reinterpret_cast<__ubuf__ int8_t*>(outPool[64U].GetPhyAddr()), pH1, 64U, 1U, 1U, 4U, 4U);
                SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            } else
#endif
            {
                if (!useMuls) {
                    Duplicate(denom, scale, 8, 1, 1, 1);
                    SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                    PipeBarrier<PIPE_V>();
                }
                for (uint32_t w = 0U; w < 2U; ++w) {
                    if (w > 0U || !p2CastDone) {
                        Cast<float, half, false>(g, uBase[w * 4096U], RoundMode::CAST_NONE, 64, 64, {1, 1, 8, 4});
                        PipeBarrier<PIPE_V>();
                    }
                    if (useMuls) {
                        Muls<float, false>(f, g, invScale, 64, 64, {1, 1, 8, 8});
                    } else {
                        Div<float, false>(f, g, denom, 64, 64, {1, 1, 0, 8, 8, 0});
                    }
                    PipeBarrier<PIPE_V>();
                    Cast(hTmp0, f, RoundMode::CAST_ODD, 4096U);
                    PipeBarrier<PIPE_V>();
                    Cast<int8_t, half>(outPool[w * 64U], hTmp0, RoundMode::CAST_RINT, 64ULL, 64U, {1U, 1U, 4U, 4U});
                    PipeBarrier<PIPE_V>();
                    SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                }
            }
        } else {
            SetDeqScale(1.0f, 0, true);
            if (!useMuls) {
                Duplicate(denom, scale, 8, 1, 1, 1);
                SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                PipeBarrier<PIPE_V>();
            }
            for (uint32_t w = 0U; w < 2U; ++w) {
                const uint32_t off = w * 4096U;
                FastQuantizeBatch<false>(uBase[off], outPool[off], 4096U, g, f, denom, useMuls, invScale, (w == 0U && p2CastDone), false);
            }
        }

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(yGm[uint64_t(row + myRowOff) * N + col], outPool, DataCopyParams{
            64U, 4U, 0U, static_cast<uint16_t>((N - 128U) >> 5U)
        });
        if (worker == 0U) {
            FenceScaleBypass();
        }
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }
}

// Fast ActivateBatch for Key 2 & Key 8: early V_MTE2 release right after Cast(i32->f32) +
// negated-u (-x = i32 * (-merged)) + 1/(1+exp(-x)) via Reciprocal (0-NR) -> stores -u (or +u with Div).
// Zero-Mins bit-exact negated sigmoid (-merged -> hNeg = -h -> exp(-h) -> +1 -> (-1)/(1+exp(-h)) -> * (-h))
// with early V_MTE2 release right after Cast(f, iBuf) and 3-way BG-disjoint broadcast Div(f, negOne, g)!
__aicore__ static inline void FastActivateNoMax(const LocalTensor<int32_t>& iBuf,
    const LocalTensor<half>& hDst, uint32_t batchElems, float merged,
    const LocalTensor<float>& f, const LocalTensor<float>& g,
    const LocalTensor<float>& negOne, bool zeroTail, event_t evV2M)
{
    const uint32_t padded = (batchElems + 63U) & ~63U;
    const uint8_t rep = static_cast<uint8_t>(padded >> 6);
    if (zeroTail && padded > batchElems) {
        Duplicate(iBuf[batchElems], int32_t(0), padded - batchElems, 1, 1, 8);
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        PipeBarrier<PIPE_V>();
    }
    const UnaryRepeatParams u1{1, 1, 8, 8};
    const UnaryRepeatParams f2h{1, 1, 4, 8};
    const UnaryRepeatParams h2f{1, 1, 8, 4};
    const BinaryRepeatParams b1{1, 1, 1, 8, 8, 8};
    const uint8_t repH = rep >> 1;
    auto hG = g.ReinterpretCast<half>();

    Cast<float, int32_t, false>(f, iBuf, RoundMode::CAST_RINT, 64, rep, u1);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(evV2M);
    Muls<float, false>(g, f, -merged, 64, rep, u1);
    PipeBarrier<PIPE_V>(); Cast<half, float, false>(hDst, g, RoundMode::CAST_RINT, 64, rep, f2h);
    PipeBarrier<PIPE_V>(); Cast<float, half, false>(g, hDst, RoundMode::CAST_NONE, 64, rep, h2f);
    PipeBarrier<PIPE_V>(); Exp<float, false>(f, g, 64, rep, u1);
    PipeBarrier<PIPE_V>(); Adds<float, false>(g, f, 1.0f, 64, rep, u1);
    PipeBarrier<PIPE_V>(); Div<float, false>(f, negOne, g, 64, rep, BinaryRepeatParams{1, 0, 1, 8, 0, 8});
    PipeBarrier<PIPE_V>(); Cast<half, float, false>(hG, f, RoundMode::CAST_RINT, 64, rep, f2h);
    PipeBarrier<PIPE_V>();
    if (repH > 0U) {
        Mul<half, false>(hDst, hG, hDst, 128, repH, b1);
    }
    if (rep & 1U) {
        const uint32_t tailOff = uint32_t(repH) * 128U;
        if (repH > 0U) PipeBarrier<PIPE_V>();
        Mul(hDst[tailOff], hG[tailOff], hDst[tailOff], 64, 1, {1, 1, 1, 4, 4, 4});
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    }
    PipeBarrier<PIPE_V>();
}

// Tail of FastActivateNoMax (zero-Mins bit-exact negated sigmoid + broadcast Div(f, negOne, g)).
__aicore__ static inline void FastActivateTail(const LocalTensor<half>& hDst, uint32_t batchElems,
    float merged, const LocalTensor<float>& f, const LocalTensor<float>& g,
    const LocalTensor<float>& negOne)
{
    const uint32_t padded = (batchElems + 63U) & ~63U;
    const uint8_t rep = static_cast<uint8_t>(padded >> 6);
    const uint8_t repH = rep >> 1;
    const UnaryRepeatParams u1{1, 1, 8, 8};
    const UnaryRepeatParams f2h{1, 1, 4, 8};
    const UnaryRepeatParams h2f{1, 1, 8, 4};
    const BinaryRepeatParams b1{1, 1, 1, 8, 8, 8};
    auto hG = g.ReinterpretCast<half>();

    Muls<float, false>(g, f, -merged, 64, rep, u1);
    PipeBarrier<PIPE_V>(); Cast<half, float, false>(hDst, g, RoundMode::CAST_RINT, 64, rep, f2h);
    PipeBarrier<PIPE_V>(); Cast<float, half, false>(g, hDst, RoundMode::CAST_NONE, 64, rep, h2f);
    PipeBarrier<PIPE_V>(); Exp<float, false>(f, g, 64, rep, u1);
    PipeBarrier<PIPE_V>(); Adds<float, false>(g, f, 1.0f, 64, rep, u1);
    PipeBarrier<PIPE_V>(); Div<float, false>(f, negOne, g, 64, rep, BinaryRepeatParams{1, 0, 1, 8, 0, 8});
    PipeBarrier<PIPE_V>(); Cast<half, float, false>(hG, f, RoundMode::CAST_RINT, 64, rep, f2h);
    PipeBarrier<PIPE_V>();
    if (repH > 0U) {
        Mul<half, false>(hDst, hG, hDst, 128, repH, b1);
    }
    if (rep & 1U) {
        const uint32_t tailOff = uint32_t(repH) * 128U;
        if (repH > 0U) PipeBarrier<PIPE_V>();
        Mul(hDst[tailOff], hG[tailOff], hDst[tailOff], 64, 1, {1, 1, 1, 4, 4, 4});
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    }
    PipeBarrier<PIPE_V>();
}

// Tail of FastActivateNoMax (v27 exact path for Key 7; uses dead iBuf (BG0) for zero-in-place Div when kUseIBufDiv).
template <bool kUseIBufDiv>
__aicore__ static inline void FastActivateTail(const LocalTensor<half>& hDst, uint32_t batchElems,
    float merged, const LocalTensor<float>& f, const LocalTensor<float>& g,
    const LocalTensor<int32_t>& iBuf)
{
    const uint32_t padded = (batchElems + 63U) & ~63U;
    const uint8_t rep = static_cast<uint8_t>(padded >> 6);
    const uint8_t repH = rep >> 1;
    const UnaryRepeatParams u1{1, 1, 8, 8};
    const UnaryRepeatParams f2h{1, 1, 4, 8};
    const UnaryRepeatParams h2f{1, 1, 8, 4};
    const BinaryRepeatParams b1{1, 1, 1, 8, 8, 8};
    auto hG = f.ReinterpretCast<half>();

    Muls<float, false>(g, f, merged, 64, rep, u1);
    PipeBarrier<PIPE_V>(); Cast<half, float, false>(hDst, g, RoundMode::CAST_RINT, 64, rep, f2h);
    PipeBarrier<PIPE_V>();
    if (repH > 0U) {
        Mins<half, false>(hG, hDst, static_cast<half>(12.0f), 128, repH, u1);
    }
    if (rep & 1U) {
        const uint32_t tailOff = uint32_t(repH) * 128U;
        if (repH > 0U) PipeBarrier<PIPE_V>();
        Mins(hG[tailOff], hDst[tailOff], static_cast<half>(12.0f), 64, 1, {1, 1, 4, 4});
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    }
    PipeBarrier<PIPE_V>(); Cast<float, half, false>(g, hG, RoundMode::CAST_NONE, 64, rep, h2f);
    PipeBarrier<PIPE_V>(); Exp<float, false>(f, g, 64, rep, u1);
    PipeBarrier<PIPE_V>(); Adds<float, false>(g, f, 1.0f, 64, rep, u1);
    if constexpr (kUseIBufDiv) {
        auto tmpF = iBuf.ReinterpretCast<float>();
        PipeBarrier<PIPE_V>(); Div<float, false>(tmpF, f, g, 64, rep, b1);
        PipeBarrier<PIPE_V>(); Cast<half, float, false>(hG, tmpF, RoundMode::CAST_RINT, 64, rep, f2h);
    } else {
        PipeBarrier<PIPE_V>(); Div<float, false>(g, f, g, 64, rep, b1);
        PipeBarrier<PIPE_V>(); Cast<half, float, false>(hG, g, RoundMode::CAST_RINT, 64, rep, f2h);
    }
    PipeBarrier<PIPE_V>();
    if (repH > 0U) {
        Mul<half, false>(hDst, hG, hDst, 128, repH, b1);
    }
    if (rep & 1U) {
        const uint32_t tailOff = uint32_t(repH) * 128U;
        if (repH > 0U) PipeBarrier<PIPE_V>();
        Mul(hDst[tailOff], hG[tailOff], hDst[tailOff], 64, 1, {1, 1, 1, 4, 4, 4});
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    }
    PipeBarrier<PIPE_V>();
}

struct Key2Tile {
    uint32_t row, col, rows, cols;
};

struct Key2Range {
    uint32_t rTiles;
    uint32_t colTiles;
    uint32_t fullCols;
    uint32_t fullBegin;
    uint32_t fullCount;
    uint32_t tailBegin;
    uint32_t tailCount;
    uint32_t sliceBase;
    uint32_t sliceLen;
    uint32_t subTiles;
    uint32_t iterCount;
};

__aicore__ static inline Key2Range ComputeKey2Range(uint32_t cubeId, uint32_t M, uint32_t N,
    uint32_t cores, uint32_t tileM, uint32_t tileN, uint32_t partitionMode, uint32_t stripM)
{
    Key2Range wr{};
    wr.colTiles = (N + tileN - 1U) / tileN;
    if (partitionMode == 3U) {
        const uint32_t mAlign = stripM;
        const uint32_t blocks = M / mAlign;
        const uint32_t q = blocks / cores;
        const uint32_t r = blocks % cores;
        wr.sliceLen = (q + (cubeId < r ? 1U : 0U)) * mAlign;
        wr.sliceBase = (cubeId * q + MinU32(cubeId, r)) * mAlign;
        wr.subTiles = (wr.sliceLen + tileM - 1U) / tileM;
        wr.iterCount = wr.subTiles * wr.colTiles;
    } else if (partitionMode == 4U) {
        const uint32_t rBands = M / tileM;
        const uint32_t cBands = cores / rBands;
        const uint32_t rIdx = cubeId / cBands;
        const uint32_t cIdx = cubeId % cBands;
        const uint32_t nAlign = stripM;
        const uint32_t blocks = N / nAlign;
        const uint32_t q = blocks / cBands;
        const uint32_t r = blocks % cBands;
        wr.rTiles = rIdx;
        wr.sliceLen = (q + (cIdx < r ? 1U : 0U)) * nAlign;
        wr.sliceBase = (cIdx * q + MinU32(cIdx, r)) * nAlign;
        wr.subTiles = (wr.sliceLen + tileN - 1U) / tileN;
        wr.iterCount = wr.subTiles;
    } else if (partitionMode == 0U || partitionMode == 2U) {
        const uint32_t rTiles = (M + tileM - 1U) / tileM;
        wr.rTiles = rTiles;
        const bool splitTail = (wr.colTiles > 1U) && ((N % tileN) != 0U);
        if (splitTail) {
            wr.fullCols = wr.colTiles - 1U;
            const uint32_t fullTasks = rTiles * wr.fullCols;
            const uint32_t qF = fullTasks / cores;
            const uint32_t rF = fullTasks % cores;
            wr.fullCount = qF + (cubeId < rF ? 1U : 0U);
            wr.fullBegin = cubeId * qF + (cubeId < rF ? cubeId : rF);
            const uint32_t qT = rTiles / cores;
            const uint32_t rT = rTiles % cores;
            const uint32_t revId = cores - 1U - cubeId;
            const uint32_t nLight = (rF > 0U) ? (cores - rF) : 0U;
            const uint32_t remCols = N % tileN;
            const uint32_t cap = (remCols <= tileN / 4U) ? 3U : 1U;
            const uint32_t lightAbsorb = (nLight > 0U) ? MinU32(rT, nLight * cap) : 0U;
            const uint32_t leftover = rT - lightAbsorb;
            const uint32_t qL = nLight ? (lightAbsorb / nLight) : 0U;
            const uint32_t rL = nLight ? (lightAbsorb % nLight) : 0U;
            if (revId < nLight) {
                wr.tailCount = qT + qL + (revId < rL ? 1U : 0U);
                wr.tailBegin = revId * (qT + qL) + (revId < rL ? revId : rL);
            } else {
                const uint32_t hIdx = revId - nLight;
                wr.tailCount = qT + (hIdx < leftover ? 1U : 0U);
                wr.tailBegin = nLight * (qT + qL) + rL + hIdx * qT + (hIdx < leftover ? hIdx : leftover);
            }
            wr.iterCount = wr.fullCount + wr.tailCount;
        } else {
            wr.fullCols = wr.colTiles;
            const uint32_t totalTasks = rTiles * wr.colTiles;
            const uint32_t q = totalTasks / cores;
            const uint32_t rem = totalTasks % cores;
            wr.fullCount = q + (cubeId < rem ? 1U : 0U);
            wr.fullBegin = cubeId * q + (cubeId < rem ? cubeId : rem);
            wr.iterCount = wr.fullCount;
        }
    } else {
        const uint32_t numStrips = (M + stripM - 1U) / stripM;
        wr.rTiles = numStrips;
        const uint32_t stripBegin = numStrips * cubeId / cores;
        const uint32_t stripEnd = numStrips * (cubeId + 1U) / cores;
        wr.fullCols = wr.colTiles;
        wr.fullBegin = stripBegin * wr.colTiles;
        wr.fullCount = (stripEnd - stripBegin) * wr.colTiles;
        wr.iterCount = wr.fullCount;
    }
    return wr;
}

__aicore__ static inline Key2Tile GetKey2Tile(const Key2Range& wr, uint32_t iter, uint32_t cubeId,
    uint32_t M, uint32_t N, uint32_t tileM, uint32_t tileN, uint32_t partitionMode, uint32_t stripM)
{
    if (partitionMode == 3U) {
        // Execute the tail M-subtile FIRST so small residual tiles (e.g. 32x256 on 416=32+3*128)
        // hit singleL0C=TRUE and release AIV ~2us earlier while keeping full L1A reuse across colTiles!
        const uint32_t mr = (wr.subTiles - 1U) - (iter / wr.colTiles);
        // Rotate starting B column tile by cubeId so 20 AICs spread evenly across B in L2!
        const uint32_t cb = ((iter % wr.colTiles) + cubeId) % wr.colTiles;
        const uint32_t row = wr.sliceBase + mr * tileM;
        const uint32_t col = cb * tileN;
        return {row, col, MinU32(tileM, wr.sliceBase + wr.sliceLen - row), MinU32(tileN, N - col)};
    }
    if (partitionMode == 4U) {
        // Balanced 2D grid: run tail 128-col tile FIRST for instant AIV wakeup, then rotate full B tiles across row bands!
        const uint32_t rIdx = wr.rTiles;
        const uint32_t row = rIdx * tileM;
        const bool hasTail = (wr.sliceLen % tileN) != 0U;
        uint32_t mc;
        if (hasTail && wr.subTiles > 1U) {
            const uint32_t fullN = wr.subTiles - 1U;
            mc = (iter == 0U) ? fullN : (((iter - 1U) + rIdx) % fullN);
        } else {
            mc = (iter + rIdx) % wr.subTiles;
        }
        const uint32_t col = wr.sliceBase + mc * tileN;
        return {row, col, tileM, MinU32(tileN, wr.sliceBase + wr.sliceLen - col)};
    }
    uint32_t rowBlock, colBlock;
    if (iter < wr.fullCount) {
        const uint32_t idx = wr.fullBegin + iter;
        if (partitionMode == 2U) {
            colBlock = idx / wr.rTiles;
            rowBlock = idx % wr.rTiles;
        } else {
            rowBlock = idx / wr.fullCols;
            colBlock = idx % wr.fullCols;
        }
    } else {
        rowBlock = wr.tailBegin + (iter - wr.fullCount);
        colBlock = wr.colTiles - 1U;
    }
    const uint32_t stepM = (partitionMode == 1U) ? stripM : tileM;
    const uint32_t row = rowBlock * stepM;
    const uint32_t col = colBlock * tileN;
    return {row, col, MinU32(stepM, M - row), MinU32(tileN, N - col)};
}

__aicore__ static inline void Key2SplitRows(uint32_t rows, uint32_t subId,
    uint32_t partitionMode, uint32_t stripM, uint32_t& myRowOff, uint32_t& myRows)
{
    const uint32_t sp = (partitionMode == 1U) ? MinU32(rows, stripM >> 1) : ((rows + 1U) >> 1);
    myRowOff = subId ? sp : 0U;
    myRows = subId ? (rows - sp) : sp;
}


// Key 2 (MIX_AIC_1_2, zero-TPipe, 2-word packed header, 12B/lane full-overlap single-iBuf, 1-SyncAll GlobalMax):
// Ultra-fast full-K-in-L1 UB-resident multi-tile kernel for #10, #11, #13, #14 and all balanced M/N shapes.
__aicore__ inline void RunMultiTileResident(GM_ADDR x1, GM_ADDR x2, GM_ADDR s1Addr, GM_ADDR s2Addr,
    GM_ADDR yAddr, GM_ADDR scaleAddr, GM_ADDR workspace, GM_ADDR tiling)
{
    const auto* t64 = reinterpret_cast<const __gm__ uint64_t*>(tiling);
    const uint64_t w0 = t64[0];
    const uint64_t w1 = t64[1];

    const uint32_t M = static_cast<uint32_t>(w0 & 0x3FFFU);
    const uint32_t N = static_cast<uint32_t>((w0 >> 14) & 0x3FFFU);
    const uint32_t K = static_cast<uint32_t>((w0 >> 28) & 0x3FFFU);
    const bool ta = (((w0 >> 42) & 1ULL) != 0ULL);
    const bool tb = (((w0 >> 43) & 1ULL) != 0ULL);
    const uint32_t cores = static_cast<uint32_t>((w0 >> 44) & 0x1FU);
    const uint32_t partitionMode = static_cast<uint32_t>((w0 >> 49) & 0x7U);
    const uint32_t ringSlotsRaw = static_cast<uint32_t>((w0 >> 52) & 0xFU);
    const uint32_t ringSlots = ringSlotsRaw ? ringSlotsRaw : QUANT_MATMUL_RING_SLOTS;
    const uint32_t ringMask = ringSlots - 1U;
    const uint32_t tileM = static_cast<uint32_t>((w0 >> 56) & 0xFFU);
    const uint32_t tileN = static_cast<uint32_t>(w1 & 0x1FFU);
    const uint32_t stripM = static_cast<uint32_t>((w1 >> 9) & 0xFFU);
    const uint32_t slotStride = static_cast<uint32_t>((w1 >> 17) & 0x1FFU);
    const uint32_t slotElements = static_cast<uint32_t>((w1 >> 26) & 0xFFFFU);
    const uint64_t maximaOff = ((w1 >> 42) & 0xFFFFFULL) << 8;

    if ASCEND_IS_AIC {
        const uint32_t cubeId = GetBlockIdx();
        if (cubeId >= cores) { return; }

        const Key2Range wr = ComputeKey2Range(cubeId, M, N, cores, tileM, tileN, partitionMode, stripM);
        if (wr.iterCount == 0U) { return; }
        const bool noWrap = (ringSlots >= wr.iterCount) && (ringSlots <= 8U);
        const bool batchFlags = noWrap && (K <= 128U) && (wr.iterCount >= 6U);

        GlobalTensor<int8_t> aGm, bGm;
        GlobalTensor<int32_t> myRing;
        aGm.SetGlobalBuffer((__gm__ int8_t*)x1);
        bGm.SetGlobalBuffer((__gm__ int8_t*)x2);
        myRing.SetGlobalBuffer((__gm__ int32_t*)workspace + uint64_t(cubeId) * ringSlots * slotElements);

        LocalTensor<int8_t> l1ABase(TPosition::A1, 0, 2 * CUBE_L1A_SLOT_BYTES);
        LocalTensor<int8_t> l1BBase(TPosition::B1, 2 * CUBE_L1A_SLOT_BYTES, 2 * CUBE_L1B_SLOT_BYTES);
        LocalTensor<int8_t> l0ABase(TPosition::A2, 0, 2 * CUBE_L0_SLOT_BYTES);
        LocalTensor<int8_t> l0BBase(TPosition::B2, 0, 2 * CUBE_L0_SLOT_BYTES);
        LocalTensor<int32_t> l0CBase(TPosition::CO1, 0, 2 * CUBE_L0C_SLOT_ELEMS);

        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID1);

        constexpr uint32_t INVALID_KEY = 0xFFFFFFFFU;
        uint32_t aSlotRow[2] = {INVALID_KEY, INVALID_KEY};
        uint32_t bSlotCol[2] = {INVALID_KEY, INVALID_KEY};
        bool aInFlight[2] = {false, false};
        bool bInFlight[2] = {false, false};
        bool aPendingM1M2[2] = {false, false};
        bool bPendingM1M2[2] = {false, false};
        uint32_t l0ARow = INVALID_KEY;
        uint32_t l0Ping = 0U;
        uint32_t l0cPing = 0U;

        for (uint32_t iter = 0U; iter < wr.iterCount; ++iter) {
            const Key2Tile td = GetKey2Tile(wr, iter, cubeId, M, N, tileM, tileN, partitionMode, stripM);
            const uint32_t slot = noWrap ? iter : (iter & ringMask);
            GlobalTensor<int32_t> slotPtr = myRing[uint64_t(slot) * slotElements];

            uint32_t curA = 0U;
            if (aSlotRow[0] == td.row) {
                curA = 0U;
            } else if (aSlotRow[1] == td.row) {
                curA = 1U;
            } else {
                if (aPendingM1M2[0]) {
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                    aPendingM1M2[0] = false;
                }
                FastLoadA_GM2L1(l1ABase[0], aGm, td.row, 0, td.rows, K, M, K, ta);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                aInFlight[0] = true;
                aSlotRow[0] = td.row;
                curA = 0U;
            }

            uint32_t curB = 0U;
            if (bSlotCol[0] == td.col) {
                curB = 0U;
            } else if (bSlotCol[1] == td.col) {
                curB = 1U;
            } else {
                if (bPendingM1M2[0]) {
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                    bPendingM1M2[0] = false;
                }
                FastLoadB_GM2L1(l1BBase[0], bGm, td.col, 0, td.cols, K, N, K, tb);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                bInFlight[0] = true;
                bSlotCol[0] = td.col;
                curB = 0U;
            }

            const event_t evCurA = static_cast<event_t>(curA);
            const event_t evCurB = static_cast<event_t>(2U + curB);
            if (aPendingM1M2[curA]) {
                WaitFlag<HardEvent::MTE1_MTE2>(evCurA);
                aPendingM1M2[curA] = false;
            }
            if (bPendingM1M2[curB]) {
                WaitFlag<HardEvent::MTE1_MTE2>(evCurB);
                bPendingM1M2[curB] = false;
            }

            if (iter + 1U < wr.iterCount) {
                const Key2Tile nextTd = GetKey2Tile(wr, iter + 1U, cubeId, M, N, tileM, tileN, partitionMode, stripM);
                if (nextTd.row != aSlotRow[0] && nextTd.row != aSlotRow[1]) {
                    const uint32_t nxtA = curA ^ 1U;
                    const event_t evNxtA = static_cast<event_t>(nxtA);
                    if (aPendingM1M2[nxtA]) {
                        WaitFlag<HardEvent::MTE1_MTE2>(evNxtA);
                        aPendingM1M2[nxtA] = false;
                    }
                    FastLoadA_GM2L1(l1ABase[nxtA * CUBE_L1A_SLOT_BYTES], aGm, nextTd.row, 0, nextTd.rows, K, M, K, ta);
                    SetFlag<HardEvent::MTE2_MTE1>(evNxtA);
                    aInFlight[nxtA] = true;
                    aSlotRow[nxtA] = nextTd.row;
                }
                if (nextTd.col != bSlotCol[0] && nextTd.col != bSlotCol[1]) {
                    const uint32_t nxtB = curB ^ 1U;
                    const event_t evNxtB = static_cast<event_t>(2U + nxtB);
                    if (bPendingM1M2[nxtB]) {
                        WaitFlag<HardEvent::MTE1_MTE2>(evNxtB);
                        bPendingM1M2[nxtB] = false;
                    }
                    FastLoadB_GM2L1(l1BBase[nxtB * CUBE_L1B_SLOT_BYTES], bGm, nextTd.col, 0, nextTd.cols, K, N, K, tb);
                    SetFlag<HardEvent::MTE2_MTE1>(evNxtB);
                    bInFlight[nxtB] = true;
                    bSlotCol[nxtB] = nextTd.col;
                }
            }

            if (aInFlight[curA]) {
                WaitFlag<HardEvent::MTE2_MTE1>(evCurA);
                aInFlight[curA] = false;
            }
            if (bInFlight[curB]) {
                WaitFlag<HardEvent::MTE2_MTE1>(evCurB);
                bInFlight[curB] = false;
            }

            LocalTensor<int8_t> l1A = l1ABase[curA * CUBE_L1A_SLOT_BYTES];
            LocalTensor<int8_t> l1B = l1BBase[curB * CUBE_L1B_SLOT_BYTES];
            const uint32_t mpNFull = tb ? Align16U32(td.cols) : Align32U32(td.cols);
            const bool singleL0C = (Align16U32(td.rows) * mpNFull <= CUBE_L0C_SLOT_ELEMS);
            const uint32_t numSubN = singleL0C ? 1U : ((td.cols + 127U) / 128U);
            const uint32_t l0StepK = (singleL0C && td.cols > 128U) ? 128U : CUBE_L0_STEP_K;
            const bool aFitsL0 = (K <= l0StepK) &&
                ((ta ? Align32U32(td.rows) : Align16U32(td.rows)) * Align32U32(K) <= CUBE_L0_SLOT_BYTES);
            for (uint32_t subIdx = 0U; subIdx < numSubN; ++subIdx) {
                const uint32_t subColOff = singleL0C ? 0U : (subIdx * 128U);
                const uint32_t subN = singleL0C ? td.cols : MinU32(128U, td.cols - subColOff);
                const uint32_t cSlot = l0cPing;
                l0cPing ^= 1U;
                const uint16_t mpN = static_cast<uint16_t>(tb ? Align16U32(subN) : Align32U32(subN));

                for (uint32_t kL0 = 0U; kL0 < K; kL0 += l0StepK) {
                    const uint32_t curL0K = MinU32(l0StepK, K - kL0);
                    const uint32_t abSlot = l0Ping;
                    l0Ping ^= 1U;
                    const event_t abEv = static_cast<event_t>(abSlot);
                    WaitFlag<HardEvent::M_MTE1>(abEv);
                    const uint32_t aL0Off = aFitsL0 ? 0U : (abSlot * CUBE_L0_SLOT_BYTES);
                    if (!(aFitsL0 && l0ARow == td.row)) {
                        if (l0ARow != INVALID_KEY) {
                            const event_t othEv = static_cast<event_t>(abSlot ^ 1U);
                            WaitFlag<HardEvent::M_MTE1>(othEv);
                            SetFlag<HardEvent::M_MTE1>(othEv);
                        }
                        FastLoadA_L1ToL0A(l0ABase[aL0Off], l1A, td.rows, K, td.rows, curL0K, kL0, ta);
                        l0ARow = aFitsL0 ? td.row : INVALID_KEY;
                    }
                    FastLoadB_L1ToL0B(l0BBase[abSlot * CUBE_L0_SLOT_BYTES], l1B, td.cols, K, subN, curL0K, subColOff, kL0, tb);
                    SetFlag<HardEvent::MTE1_M>(abEv);
                    WaitFlag<HardEvent::MTE1_M>(abEv);
                    MmadParams mp{};
                    mp.m = static_cast<uint16_t>(Align16U32(td.rows));
                    mp.n = mpN;
                    mp.k = static_cast<uint16_t>(curL0K);
                    mp.unitFlag = (kL0 + l0StepK >= K) ? 3U : 2U;
                    mp.cmatrixSource = false;
                    mp.cmatrixInitVal = (kL0 == 0U);
                    Mmad(l0CBase[cSlot * CUBE_L0C_SLOT_ELEMS],
                         l0ABase[aL0Off],
                         l0BBase[abSlot * CUBE_L0_SLOT_BYTES], mp);
                    if ((mp.m >> 4) * (mp.n >> 4) < 10U) PipeBarrier<PIPE_M>();
                    SetFlag<HardEvent::M_MTE1>(abEv);
                }
                if (!noWrap && subIdx == 0U && iter >= ringSlots) {
                    CrossCoreWaitFlag(FLAG_DONE_0 + slot);
                }
                copy_matrix_cc_to_gm(
                    (__gm__ int32_t*)slotPtr[subColOff].GetPhyAddr(),
                    (__cc__ int32_t*)l0CBase[cSlot * CUBE_L0C_SLOT_ELEMS].GetPhyAddr(),
                    0, mpN, static_cast<uint16_t>(td.rows),
                    slotStride, static_cast<uint16_t>(Align16U32(td.rows)), 3,
                    QuantMode_t::NoQuant, 0, false, true);
            }

            SetFlag<HardEvent::MTE1_MTE2>(evCurA);
            aPendingM1M2[curA] = true;
            SetFlag<HardEvent::MTE1_MTE2>(evCurB);
            bPendingM1M2[curB] = true;
            if (!batchFlags) {
                CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_READY_0 + slot);
            } else if (iter <= 2U) {
                CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_READY_0 + iter);
            } else if (iter + 1U == wr.iterCount) {
                CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_READY_0 + 3U);
            }
        }

        if (aPendingM1M2[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        if (aPendingM1M2[1]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        if (bPendingM1M2[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        if (bPendingM1M2[1]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
        PipeBarrier<PIPE_ALL>();
        return;
    }

    if ASCEND_IS_AIV {
        const uint64_t w2 = t64[2];
        const uint32_t vt = static_cast<uint32_t>(w2 & 0x7FFFU);
        const uint32_t localHalf = static_cast<uint32_t>((w2 >> 15) & 0x1FFFFU);
        const uint32_t usableUb = static_cast<uint32_t>((w2 >> 32) & 0x3FFU) << 8;
        const uint32_t workers = static_cast<uint32_t>((w2 >> 42) & 0x3FU);

        const uint32_t worker = GetBlockIdx();
        if (worker >= workers) { return; }
        const uint32_t cubeId = worker >> 1;
        const uint32_t subId = GetSubBlockIdx();

        // Zero-TPipe static UB layout: 4-color 512B/1024B-disjoint iBuf(BG0) + f(BG1) + g(BG2) + uBase(BG3, %512==256)!
        // ZERO 512B conflicts on ALL 9 Pass-1 ops (Cast/Muls/Cast/Cast/Exp/Adds/Div/Cast/Mul), AbsMax, and Pass 2!
        const uint32_t fOff = AlignBgU32(vt * 4U, 256U);
        const uint32_t gOff = AlignBgU32(fOff + vt * 4U, 512U);
        const uint32_t scOff = gOff + vt * 4U;
        const uint32_t uBytes = ((localHalf * 2U) + 255U) & ~255U;
        uint32_t uOff = (usableUb - uBytes) & ~255U;
        const uint32_t bg3Off = (uOff >= 768U) ? (((uOff - 768U) & ~1023U) + 768U) : uOff;
        if (bg3Off >= scOff + 256U && bg3Off <= uOff) {
            uOff = bg3Off;
        }

        LocalTensor<int32_t> iBuf(TPosition::VECCALC, 0, vt);
        LocalTensor<float> f(TPosition::VECCALC, fOff, vt);
        LocalTensor<float> g(TPosition::VECCALC, gOff, vt);
        LocalTensor<float> s1Ub(TPosition::VECCALC, scOff, 8);
        LocalTensor<float> s2Ub(TPosition::VECCALC, scOff + 32U, 8);
        const uint32_t fMaxOff = uOff - 256U;
        const uint32_t bg0Cand = AlignBgU32(scOff + 64U, 0U);
        const uint32_t negOneOff = (bg0Cand + 32U <= fMaxOff) ? bg0Cand : (scOff + 64U);
        LocalTensor<float> negOne(TPosition::VECCALC, negOneOff, 8);
        LocalTensor<float> fMax(TPosition::VECCALC, fMaxOff, 8);
        LocalTensor<half> uBase(TPosition::VECCALC, uOff, localHalf);

        // Fire s1/s2 MTE2 immediately before ComputeKey2Range, and defer WaitFlag<MTE2_S> until AFTER Tile 0 MTE2!
        copy_gm_to_ubuf_align_b32((__ubuf__ float*)s1Ub.GetPhyAddr(), (__gm__ float*)s1Addr, 0, 1, 4, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b32((__ubuf__ float*)s2Ub.GetPhyAddr(), (__gm__ float*)s2Addr, 0, 1, 4, 0, 0, 0, 0);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
        Duplicate(negOne, -1.0f, 8, 1, 1, 1);

        const Key2Range wr = ComputeKey2Range(cubeId, M, N, cores, tileM, tileN, partitionMode, stripM);

        GlobalTensor<int32_t> myRing;
        GlobalTensor<int8_t> yGm;
        GlobalTensor<float> maximaGm;
        myRing.SetGlobalBuffer((__gm__ int32_t*)workspace + uint64_t(cubeId) * ringSlots * slotElements);
        yGm.SetGlobalBuffer((__gm__ int8_t*)yAddr);
        maximaGm.SetGlobalBuffer((__gm__ float*)(workspace + maximaOff));

        // Pass 1: 12 B/lane full-overlap single-iBuf (Cast frees iBuf immediately; MTE2 loads next batch while Muls..Mul run!).
        const bool noWrap = (ringSlots >= wr.iterCount) && (ringSlots <= 8U);
        const bool batchFlags = noWrap && (K <= 128U) && (wr.iterCount >= 6U);
        const UnaryRepeatParams u1Cast{1, 1, 8, 8};
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        uint32_t uCursor = 0U;
        bool bufHasData = false;
        float merged = 0.0f;
        bool mergedReady = false;

        for (uint32_t iter = 0U; iter < wr.iterCount; ++iter) {
            const uint32_t slot = noWrap ? iter : (iter & ringMask);
            const bool needSignalDone = (!noWrap) && (iter + ringSlots < wr.iterCount);
            const Key2Tile td = GetKey2Tile(wr, iter, cubeId, M, N, tileM, tileN, partitionMode, stripM);
            uint32_t myRowOff = 0U, myRows = 0U;
            Key2SplitRows(td.rows, subId, partitionMode, stripM, myRowOff, myRows);

            GlobalTensor<int32_t> slotPtr = myRing[uint64_t(slot) * slotElements];
            const uint32_t rowStrideUb = Align32U32(td.cols);
            const uint32_t batchRowsMax = vt / rowStrideUb;
            const uint32_t numBatches = (myRows + batchRowsMax - 1U) / batchRowsMax;
            const bool zeroTail = (td.cols == slotStride) || ((td.cols & 7U) == 0U && rowStrideUb == td.cols);

            if (!bufHasData) {
                if (!batchFlags) {
                    CrossCoreWaitFlag(FLAG_READY_0 + slot);
                } else if (iter <= 3U) {
                    CrossCoreWaitFlag(FLAG_READY_0 + iter);
                }
                if (myRows == 0U) {
                    if (needSignalDone) CrossCoreSetFlag<0x2, PIPE_MTE2>(FLAG_DONE_0 + slot);
                    continue;
                }
                const uint32_t bRows0 = MinU32(batchRowsMax, myRows);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                FastLoadRingBatch(iBuf, slotPtr[myRowOff * slotStride], bRows0, td.cols, rowStrideUb, slotStride);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                if (numBatches == 1U && needSignalDone) {
                    CrossCoreSetFlag<0x2, PIPE_MTE2>(FLAG_DONE_0 + slot);
                }
                bufHasData = true;
            }
            if (!mergedReady) {
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
                merged = s1Ub.GetValue(0) * s2Ub.GetValue(0);
                mergedReady = true;
            }

            for (uint32_t b = 0U; b < numBatches; ++b) {
                const uint32_t rCur = b * batchRowsMax;
                const uint32_t bRowsCur = MinU32(batchRowsMax, myRows - rCur);
                const uint32_t batchElems = bRowsCur * rowStrideUb;
                const uint32_t padded = (batchElems + 63U) & ~63U;
                const uint8_t rep = static_cast<uint8_t>(padded >> 6);

                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                bufHasData = false;
                if (zeroTail && padded > batchElems) {
                    Duplicate(iBuf[batchElems], int32_t(0), padded - batchElems, 1, 1, 8);
                    SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                    PipeBarrier<PIPE_V>();
                }
                Cast<float, int32_t, false>(f, iBuf, RoundMode::CAST_RINT, 64, rep, u1Cast);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);

                // Intra-tile aligned prefetch overlaps 100% with Muls..Mul on f/g/hDst!
                if (b + 1U < numBatches && zeroTail) {
                    const uint32_t rNxt = (b + 1U) * batchRowsMax;
                    const uint32_t bRowsNxt = MinU32(batchRowsMax, myRows - rNxt);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    FastLoadRingBatch(iBuf, slotPtr[(myRowOff + rNxt) * slotStride],
                                      bRowsNxt, td.cols, rowStrideUb, slotStride);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    if (b + 1U == numBatches - 1U && needSignalDone) {
                        CrossCoreSetFlag<0x2, PIPE_MTE2>(FLAG_DONE_0 + slot);
                    }
                    bufHasData = true;
                }

                {
                    const uint8_t repH = rep >> 1;
                    const UnaryRepeatParams f2hT{1, 1, 4, 8};
                    const UnaryRepeatParams h2fT{1, 1, 8, 4};
                    const BinaryRepeatParams b1T{1, 1, 1, 8, 8, 8};
                    auto hG = g.ReinterpretCast<half>();
                    LocalTensor<half> hDst = uBase[uCursor];

                    Muls<float, false>(g, f, -merged, 64, rep, u1Cast);
                    PipeBarrier<PIPE_V>(); Cast<half, float, false>(hDst, g, RoundMode::CAST_RINT, 64, rep, f2hT);
                    PipeBarrier<PIPE_V>(); Cast<float, half, false>(g, hDst, RoundMode::CAST_NONE, 64, rep, h2fT);
                    PipeBarrier<PIPE_V>(); Exp<float, false>(f, g, 64, rep, u1Cast);
                    PipeBarrier<PIPE_V>();

                    if (b + 1U == numBatches && iter + 1U < wr.iterCount) {
                        const Key2Tile ntd = GetKey2Tile(wr, iter + 1U, cubeId, M, N, tileM, tileN, partitionMode, stripM);
                        const uint32_t nStrideUb = Align32U32(ntd.cols);
                        const bool nZeroTail = (ntd.cols == slotStride) || ((ntd.cols & 7U) == 0U && nStrideUb == ntd.cols);
                        if (nZeroTail) {
                            uint32_t nRowOff = 0U, nRows = 0U;
                            Key2SplitRows(ntd.rows, subId, partitionMode, stripM, nRowOff, nRows);
                            if (nRows > 0U) {
                                const uint32_t nIter = iter + 1U;
                                const uint32_t nSlot = noWrap ? nIter : (nIter & ringMask);
                                const bool nNeedDone = (!noWrap) && (nIter + ringSlots < wr.iterCount);
                                const uint32_t nBatchMax = vt / nStrideUb;
                                const uint32_t nBRows0 = MinU32(nBatchMax, nRows);
                                if (!batchFlags) {
                                    CrossCoreWaitFlag(FLAG_READY_0 + nSlot);
                                } else if (nIter <= 3U) {
                                    CrossCoreWaitFlag(FLAG_READY_0 + nIter);
                                }
                                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                                GlobalTensor<int32_t> nRingPtr = myRing[uint64_t(nSlot) * slotElements + uint64_t(nRowOff) * slotStride];
                                if (ntd.cols == slotStride) {
                                    DataCopy(iBuf, nRingPtr, nBRows0 * ntd.cols);
                                } else {
                                    DataCopy(iBuf, nRingPtr, DataCopyParams{
                                        static_cast<uint16_t>(nBRows0), static_cast<uint16_t>(ntd.cols >> 3),
                                        static_cast<uint16_t>((slotStride - ntd.cols) >> 3), 0
                                    });
                                }
                                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                                if (nRows <= nBatchMax && nNeedDone) {
                                    CrossCoreSetFlag<0x2, PIPE_MTE2>(FLAG_DONE_0 + nSlot);
                                }
                                bufHasData = true;
                            }
                        }
                    }

                    Adds<float, false>(g, f, 1.0f, 64, rep, u1Cast);
                    PipeBarrier<PIPE_V>(); Div<float, false>(f, negOne, g, 64, rep, BinaryRepeatParams{1, 0, 1, 8, 0, 8});
                    PipeBarrier<PIPE_V>(); Cast<half, float, false>(hG, f, RoundMode::CAST_RINT, 64, rep, f2hT);
                    PipeBarrier<PIPE_V>();
                    if (repH > 0U) {
                        Mul<half, false>(hDst, hG, hDst, 128, repH, b1T);
                    }
                    if (rep & 1U) {
                        const uint32_t tailOff = uint32_t(repH) * 128U;
                        if (repH > 0U) PipeBarrier<PIPE_V>();
                        Mul(hDst[tailOff], hG[tailOff], hDst[tailOff], 64, 1, {1, 1, 1, 4, 4, 4});
                        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                    }
                    PipeBarrier<PIPE_V>();
                }
                uCursor += batchElems;

                if (b + 1U < numBatches && !zeroTail) {
                    const uint32_t rNxt = (b + 1U) * batchRowsMax;
                    const uint32_t bRowsNxt = MinU32(batchRowsMax, myRows - rNxt);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    FastLoadRingBatch(iBuf, slotPtr[(myRowOff + rNxt) * slotStride],
                                      bRowsNxt, td.cols, rowStrideUb, slotStride);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    if (b + 1U == numBatches - 1U && needSignalDone) {
                        CrossCoreSetFlag<0x2, PIPE_MTE2>(FLAG_DONE_0 + slot);
                    }
                    bufHasData = true;
                } else if (!bufHasData && b + 1U == numBatches && iter + 1U < wr.iterCount) {
                    const Key2Tile ntd = GetKey2Tile(wr, iter + 1U, cubeId, M, N, tileM, tileN, partitionMode, stripM);
                    uint32_t nRowOff = 0U, nRows = 0U;
                    Key2SplitRows(ntd.rows, subId, partitionMode, stripM, nRowOff, nRows);
                    if (nRows > 0U) {
                        const uint32_t nIter = iter + 1U;
                        const uint32_t nSlot = noWrap ? nIter : (nIter & ringMask);
                        const bool nNeedDone = (!noWrap) && (nIter + ringSlots < wr.iterCount);
                        const uint32_t nStrideUb = Align32U32(ntd.cols);
                        const uint32_t nBatchMax = vt / nStrideUb;
                        const uint32_t nBRows0 = MinU32(nBatchMax, nRows);
                        if (!batchFlags) {
                            CrossCoreWaitFlag(FLAG_READY_0 + nSlot);
                        } else if (nIter <= 3U) {
                            CrossCoreWaitFlag(FLAG_READY_0 + nIter);
                        }
                        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                        FastLoadRingBatch(iBuf,
                                          myRing[uint64_t(nSlot) * slotElements + uint64_t(nRowOff) * slotStride],
                                          nBRows0, ntd.cols, nStrideUb, slotStride);
                        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                        if (nRows <= nBatchMax && nNeedDone) {
                            CrossCoreSetFlag<0x2, PIPE_MTE2>(FLAG_DONE_0 + nSlot);
                        }
                        bufHasData = true;
                    }
                }
            }
        }
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        PipeBarrier<PIPE_V>();

        if (!mergedReady) {
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
        }
        const uint32_t k2Eff = (uCursor + 63U) & ~63U;
        {
            const uint32_t maxChunk = MinU32(16384U, ((uOff - 1280U) / 4U) & ~127U);
            const uint32_t tmpOff = AlignBgU32(maxChunk * 2U, 512U);
            LocalTensor<half> maxBuf(TPosition::VECCALC, 0, maxChunk);
            LocalTensor<half> tmpBuf(TPosition::VECCALC, tmpOff, maxChunk);
            FastReduceSiLUMaxOnly<false>(fMax, uBase, k2Eff, maxBuf, tmpBuf, maxChunk);
        }
        // Precompute Pass 2 4-color BG-disjoint layout: p2Denom(BG0), p2Out(BG1), p2F(BG1), p2G(BG2), uBase(BG3)!
        const uint32_t rawP2Vt = (uOff - 2816U) / 10U;
        const uint32_t p2Vt = MinU32(15360U, (rawP2Vt >= 1024U) ? (rawP2Vt & ~1023U) : (rawP2Vt & ~127U));
        const uint32_t p2FOff = AlignBgU32(256U + 2U * p2Vt, 256U);
        const uint32_t p2GOff = AlignBgU32(p2FOff + 4U * p2Vt, 512U);
        LocalTensor<float> p2Denom(TPosition::VECCALC, 0, 8);
        LocalTensor<int8_t> p2Out(TPosition::VECCALC, 256U, 2U * p2Vt);
        LocalTensor<float> p2F(TPosition::VECCALC, p2FOff, p2Vt);
        LocalTensor<float> p2G(TPosition::VECCALC, p2GOff, p2Vt);
        const UnaryRepeatParams qU1{1, 1, 8, 8};
        const UnaryRepeatParams qF2h{1, 1, 4, 8};
        const UnaryRepeatParams qH2f{1, 1, 8, 4};

        float maximum = 0.0f;
        bool p2CastDone = false;
        if (workers > 1U) {
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(maximaGm[worker * 8U], fMax, 8);
            ffts_cross_core_sync(PIPE_MTE3, AscendC::GetffstMsg(0x0, AscendC::SYNC_AIV_ONLY_ALL));
            SetDeqScale(1.0f, 0, true);
            SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            const bool canOverlap = (uCursor > 0U) && (wr.iterCount > 0U) && (workers * 8U <= p2Vt);
            if (canOverlap) {
                const Key2Tile td0 = GetKey2Tile(wr, 0U, cubeId, M, N, tileM, tileN, partitionMode, stripM);
                uint32_t rOff0 = 0U, rCnt0 = 0U;
                Key2SplitRows(td0.rows, subId, partitionMode, stripM, rOff0, rCnt0);
                const uint32_t rStride0 = Align32U32(td0.cols);
                const uint32_t bRows0 = MinU32(p2Vt / rStride0, rCnt0);
                if (bRows0 > 0U) {
                    const uint32_t qPad0 = (bRows0 * rStride0 + 63U) & ~63U;
                    PipeBarrier<PIPE_V>();
                    Cast<float, half, false>(p2G, uBase[0], RoundMode::CAST_NONE, 64, static_cast<uint8_t>(qPad0 >> 6), qH2f);
                    p2CastDone = true;
                }
            }
            wait_flag_dev(AscendC::SYNC_AIV_ONLY_ALL);
            LocalTensor<float> statBuf(TPosition::VECCALC, p2CastDone ? p2FOff : 0U, workers * 8U);
            DataCopy(statBuf, maximaGm, workers * 8U);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            maximum = FastScalarMax(statBuf, workers);
        } else {
            SetDeqScale(1.0f, 0, true);
            SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            maximum = fMax.GetValue(0);
        }
        if (__builtin_expect(maximum < SILU_ABS_THRESHOLD, 0)) {
            LocalTensor<half> cMax(TPosition::VECCALC, 256U, 128);
            LocalTensor<half> cTmp(TPosition::VECCALC, 768U, 128);
            LocalTensor<float> cStat(TPosition::VECCALC, p2FOff, workers * 8U);
            maximum = ColdAbsMaxSyncInline<false>(uBase, k2Eff, cMax, cTmp, fMax, maximaGm, cStat, worker, workers);
            p2CastDone = false;
        }
        const float scale = maximum > 0.0f ? maximum / 127.0f : 1.0f;
        if (worker == 0U) {
            StoreScaleBypass(scaleAddr, scale);
        }

        float invScale = 1.0f;
        const bool useMuls = TryExactInvScale(maximum, scale, invScale);
        if (workers > 1U) {
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
        }
        if (!useMuls) {
            Duplicate(p2Denom, scale, 8, 1, 1, 1);
            SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        }
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
        uint32_t qCursor = 0U;
        uint32_t qPing = 0U;
        for (uint32_t iter = 0U; iter < wr.iterCount; ++iter) {
            const Key2Tile td = GetKey2Tile(wr, iter, cubeId, M, N, tileM, tileN, partitionMode, stripM);
            uint32_t myRowOff = 0U, myRows = 0U;
            Key2SplitRows(td.rows, subId, partitionMode, stripM, myRowOff, myRows);
            if (myRows == 0U) continue;
            const uint32_t rowStrideUb = Align32U32(td.cols);
            const uint32_t p2BatchRowsMax = p2Vt / rowStrideUb;
            for (uint32_t r = 0U; r < myRows; r += p2BatchRowsMax) {
                const uint32_t bRows = MinU32(p2BatchRowsMax, myRows - r);
                const uint32_t batchElems = bRows * rowStrideUb;
                const uint32_t outOff = qPing * p2Vt;
                {
                    const uint32_t qPad = (batchElems + 63U) & ~63U;
                    const uint8_t qRep = static_cast<uint8_t>(qPad >> 6);
                    if (p2CastDone) {
                        p2CastDone = false;
                    } else {
                        Cast<float, half, false>(p2G, uBase[qCursor], RoundMode::CAST_NONE, 64, qRep, qH2f);
                        PipeBarrier<PIPE_V>();
                    }
                    if (useMuls) {
                        Muls<float, false>(p2F, p2G, invScale, 64, qRep, qU1);
                    } else {
                        Div<float, false>(p2F, p2G, p2Denom, 64, qRep, {1, 1, 0, 8, 8, 0});
                    }
                    auto p2S16 = p2G.ReinterpretCast<int16_t>();
                    PipeBarrier<PIPE_V>(); Cast<int16_t, float, false>(p2S16, p2F, RoundMode::CAST_RINT, 64, qRep, qF2h);
                    PipeBarrier<PIPE_V>();
                    if (qPing == 0U) {
                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                    } else {
                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
                    }
                    FastDeqS16ToS8(p2Out[outOff], p2S16, qPad);
                    PipeBarrier<PIPE_V>();
                }
                if (qPing == 0U) {
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
                } else {
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
                }
                GlobalTensor<int8_t> yDst = yGm[uint64_t(td.row + myRowOff + r) * N + td.col];
                if (td.cols == N && ((N & 31U) == 0U)) {
                    DataCopy(yDst, p2Out[outOff], bRows * td.cols);
                } else if ((td.cols & 31U) == 0U && (N & 31U) == 0U && (tileN & 31U) == 0U &&
                           ((N - td.cols) >> 5) <= 65535U) {
                    DataCopy(yDst, p2Out[outOff], DataCopyParams{
                        static_cast<uint16_t>(bRows), static_cast<uint16_t>(td.cols >> 5), 0,
                        static_cast<uint16_t>((N - td.cols) >> 5)
                    });
                } else {
                    DataCopyPad(yDst, p2Out[outOff], DataCopyExtParams{
                        static_cast<uint16_t>(bRows), td.cols, 0, N - td.cols, 0
                    });
                }
                if (qPing == 0U) {
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
                } else {
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
                }
                qCursor += batchElems;
                qPing ^= 1U;
            }
        }
        if (worker == 0U) {
            FenceScaleBypass();
        }
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        PipeBarrier<PIPE_ALL>();
    }
}

__aicore__ static inline Key2Tile GetKey12Tile(uint32_t iter, uint32_t cubeId, uint32_t sliceBase,
    uint32_t sliceLen, uint32_t subTiles, uint32_t colTiles, uint32_t rIdx, uint32_t N,
    uint32_t tileM, uint32_t tileN, bool isMode4)
{
    if (!isMode4) {
        const uint32_t mr = (subTiles - 1U) - (iter / colTiles);
        const uint32_t cb = ((iter % colTiles) + cubeId) % colTiles;
        const uint32_t row = sliceBase + mr * tileM;
        const uint32_t col = cb * tileN;
        return {row, col, MinU32(tileM, sliceBase + sliceLen - row), MinU32(tileN, N - col)};
    }
    const uint32_t row = rIdx * tileM;
    const bool hasTail = (sliceLen % tileN) != 0U;
    uint32_t mc;
    if (hasTail && subTiles > 1U) {
        const uint32_t fullN = subTiles - 1U;
        mc = (iter == 0U) ? fullN : (((iter - 1U) + rIdx) % fullN);
    } else {
        mc = (iter + rIdx) % subTiles;
    }
    const uint32_t col = sliceBase + mc * tileN;
    return {row, col, tileM, MinU32(tileN, sliceBase + sliceLen - col)};
}

__aicore__ static inline void LoadAlignedRing(const LocalTensor<int32_t>& iBuf,
    const GlobalTensor<int32_t>& ringRowPtr, uint32_t bRows, uint32_t cols, uint32_t slotStride)
{
    if (cols == slotStride) {
        DataCopy(iBuf, ringRowPtr, bRows * cols);
    } else {
        DataCopy(iBuf, ringRowPtr, DataCopyParams{
            static_cast<uint16_t>(bRows), static_cast<uint16_t>(cols >> 3),
            static_cast<uint16_t>((slotStride - cols) >> 3), 0
        });
    }
}

// =========================================================================
// Clean-Room Balanced UB-Resident Vector Primitives (for Key 12 & Key 14)
// Uses our own +SiLU convention (no vabs in hot Pass 1), TryExactInvScale,
// and StoreScaleBypass/FenceScaleBypass.
// =========================================================================
__aicore__ __attribute__((always_inline)) static inline void ActivatePosSiluPre(
    const LocalTensor<int32_t>& iBuf, const LocalTensor<float>& f, const LocalTensor<float>& g,
    const LocalTensor<half>& hDst, float negMerged, uint32_t elems, event_t evFreeI)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    if ASCEND_IS_AIV {
        const uint8_t rep64 = static_cast<uint8_t>(elems >> 6U);
        const uint8_t rep128 = static_cast<uint8_t>(elems >> 7U);
        const uint8_t repA = rep64 >> 1U;
        const uint8_t repB = static_cast<uint8_t>(rep64 - repA);
        const uint32_t offB = static_cast<uint32_t>(repA) << 6U;
        __ubuf__ int32_t* iPtr = reinterpret_cast<__ubuf__ int32_t*>(iBuf.GetPhyAddr());
        __ubuf__ float* fPtr = reinterpret_cast<__ubuf__ float*>(f.GetPhyAddr());
        __ubuf__ float* gPtr = reinterpret_cast<__ubuf__ float*>(g.GetPhyAddr());
        __ubuf__ half* dPtr = reinterpret_cast<__ubuf__ half*>(hDst.GetPhyAddr());
        __ubuf__ half* cPtr = reinterpret_cast<__ubuf__ half*>(f.GetPhyAddr()) + elems;
        vconv_s322f32(fPtr, iPtr, rep64, 1U, 1U, 8U, 8U);
        SetFlag<HardEvent::V_MTE2>(evFreeI);
        if (elems < 3072U) { PipeBarrier<PIPE_V>(); }
        vmuls(gPtr, fPtr, negMerged, rep64, 1U, 1U, 8U, 8U);
        if (elems < 3072U) { PipeBarrier<PIPE_V>(); }
        vconv_f322f16r(dPtr, gPtr, rep64, 1U, 1U, 4U, 8U);
        if (elems < 3072U) { PipeBarrier<PIPE_V>(); }
        vmins(cPtr, dPtr, static_cast<half>(24.0f), rep128, 1U, 1U, 8U, 8U);
        if (elems < 3072U) { PipeBarrier<PIPE_V>(); }
        vconv_f162f32(gPtr, cPtr, rep64, 1U, 1U, 8U, 4U);
        if (elems < 3072U) { PipeBarrier<PIPE_V>(); }
        vexp(fPtr, gPtr, repA, 1U, 1U, 8U, 8U);
        vexp(fPtr + offB, gPtr + offB, repB, 1U, 1U, 8U, 8U);
        if (elems < 3072U) { PipeBarrier<PIPE_V>(); }
        vadds(gPtr, fPtr, 1.0f, repA, 1U, 1U, 8U, 8U);
        vadds(gPtr + offB, fPtr + offB, 1.0f, repB, 1U, 1U, 8U, 8U);
        if (elems < 3072U) { PipeBarrier<PIPE_V>(); }
    }
#else
    const UnaryRepeatParams u1{1, 1, 8, 8};
    const UnaryRepeatParams f2h{1, 1, 4, 8};
    const UnaryRepeatParams h2f{1, 1, 8, 4};
    const uint8_t rep64 = static_cast<uint8_t>(elems >> 6U);
    Cast<float, int32_t, false>(f, iBuf, RoundMode::CAST_RINT, 64, rep64, u1);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(evFreeI);
    Muls<float, false>(g, f, negMerged, 64, rep64, u1);
    PipeBarrier<PIPE_V>();
    Cast<half, float, false>(hDst, g, RoundMode::CAST_RINT, 64, rep64, f2h);
    PipeBarrier<PIPE_V>();
    auto cH = f.ReinterpretCast<half>()[elems];
    Mins(cH, hDst, static_cast<half>(24.0f), elems);
    PipeBarrier<PIPE_V>();
    Cast<float, half, false>(g, cH, RoundMode::CAST_NONE, 64, rep64, h2f);
    PipeBarrier<PIPE_V>();
    Exp<float, false>(f, g, 64, rep64, u1);
    PipeBarrier<PIPE_V>();
    Adds<float, false>(g, f, 1.0f, 64, rep64, u1);
    PipeBarrier<PIPE_V>();
    SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
#endif
}

__aicore__ __attribute__((always_inline)) static inline void ActivatePosSiluPost(
    const LocalTensor<float>& f, const LocalTensor<float>& g,
    const LocalTensor<float>& negOne, const LocalTensor<half>& hDst, uint32_t elems)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    if ASCEND_IS_AIV {
        const uint8_t rep64 = static_cast<uint8_t>(elems >> 6U);
        const uint8_t rep128 = static_cast<uint8_t>(elems >> 7U);
        const uint8_t repA = rep64 >> 1U;
        const uint8_t repB = static_cast<uint8_t>(rep64 - repA);
        const uint32_t offB = static_cast<uint32_t>(repA) << 6U;
        __ubuf__ float* fPtr = reinterpret_cast<__ubuf__ float*>(f.GetPhyAddr());
        __ubuf__ float* gPtr = reinterpret_cast<__ubuf__ float*>(g.GetPhyAddr());
        __ubuf__ float* nPtr = reinterpret_cast<__ubuf__ float*>(negOne.GetPhyAddr());
        __ubuf__ half* sPtr = reinterpret_cast<__ubuf__ half*>(g.GetPhyAddr());
        __ubuf__ half* dPtr = reinterpret_cast<__ubuf__ half*>(hDst.GetPhyAddr());
        vdiv(fPtr, nPtr, gPtr, repA, 1U, 0U, 1U, 8U, 0U, 8U);
        vdiv(fPtr + offB, nPtr, gPtr + offB, repB, 1U, 0U, 1U, 8U, 0U, 8U);
        if (elems < 3072U) { PipeBarrier<PIPE_V>(); }
        vconv_f322f16r(sPtr, fPtr, repA, 1U, 1U, 4U, 8U);
        vconv_f322f16r(sPtr + offB, fPtr + offB, repB, 1U, 1U, 4U, 8U);
        if (elems < 3072U) { PipeBarrier<PIPE_V>(); }
        vmul(dPtr, sPtr, dPtr, rep128, 1U, 1U, 1U, 8U, 8U, 8U);
        if (elems < 3072U) { PipeBarrier<PIPE_V>(); }
    }
#else
    const UnaryRepeatParams f2h{1, 1, 4, 8};
    const BinaryRepeatParams b1{1, 1, 1, 8, 8, 8};
    const uint8_t rep64 = static_cast<uint8_t>(elems >> 6U);
    const uint8_t rep128 = static_cast<uint8_t>(elems >> 7U);
    auto hG = g.ReinterpretCast<half>();
    Div<float, false>(f, negOne, g, 64, rep64, BinaryRepeatParams{1, 0, 1, 8, 0, 8});
    PipeBarrier<PIPE_V>();
    Cast<half, float, false>(hG, f, RoundMode::CAST_RINT, 64, rep64, f2h);
    PipeBarrier<PIPE_V>();
    Mul<half, false>(hDst, hG, hDst, 128, rep128, b1);
    PipeBarrier<PIPE_V>();
#endif
}

__aicore__ __attribute__((always_inline)) static inline void FoldPosMax2048(
    const LocalTensor<half>& accMax, const LocalTensor<half>& hDst,
    const LocalTensor<float>& scratchF, uint32_t elems)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    if ASCEND_IS_AIV {
        __ubuf__ half* aPtr = reinterpret_cast<__ubuf__ half*>(accMax.GetPhyAddr());
        __ubuf__ half* dPtr = reinterpret_cast<__ubuf__ half*>(hDst.GetPhyAddr());
        __ubuf__ half* tPtr = reinterpret_cast<__ubuf__ half*>(scratchF.GetPhyAddr());
        if (elems >= 8192U) {
            vmax(tPtr, dPtr, dPtr + 4096U, 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            vmax(aPtr, aPtr, tPtr, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
            PipeBarrier<PIPE_V>();
            vmax(aPtr, aPtr, tPtr + 2048U, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
        } else if (elems >= 4096U) {
            vmax(aPtr, aPtr, dPtr, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
            PipeBarrier<PIPE_V>();
            vmax(aPtr, aPtr, dPtr + 2048U, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
        } else {
            const uint32_t c0 = MinU32(elems, 2048U);
            vmax(aPtr, aPtr, dPtr, static_cast<uint8_t>(c0 >> 7U), 1U, 1U, 1U, 8U, 8U, 8U);
            if (elems > 2048U) {
                PipeBarrier<PIPE_V>();
                vmax(aPtr, aPtr, dPtr + 2048U, static_cast<uint8_t>((elems - 2048U) >> 7U), 1U, 1U, 1U, 8U, 8U, 8U);
            }
        }
    }
#else
    const BinaryRepeatParams b1{1, 1, 1, 8, 8, 8};
    for (uint32_t off = 0U; off < elems; off += 2048U) {
        const uint32_t cur = MinU32(2048U, elems - off);
        AscendC::Max<half, false>(accMax, accMax, hDst[off], 128, static_cast<uint8_t>(cur >> 7U), b1);
        PipeBarrier<PIPE_V>();
    }
#endif
}

__aicore__ __attribute__((always_inline)) static inline float SyncHalfMaxWithPreCast(
    GM_ADDR maximaAddr, const LocalTensor<half>& myMaxH, uint32_t worker, uint32_t workers,
    const LocalTensor<half>& gatherH, const LocalTensor<float>& preDstF,
    const LocalTensor<half>& preSrcH, uint32_t preElems)
{
    GlobalTensor<half> maxGm;
    maxGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(maximaAddr));
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(maxGm[worker], myMaxH, DataCopyExtParams{1U, static_cast<uint32_t>(sizeof(half)), 0U, 0U, 0U});
    ffts_cross_core_sync(PIPE_MTE3, AscendC::GetffstMsg(0x0, AscendC::SYNC_AIV_ONLY_ALL));
    if (preElems > 0U) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
        if ASCEND_IS_AIV {
            set_vector_mask(~0ULL, ~0ULL);
            vconv_f162f32(reinterpret_cast<__ubuf__ float*>(preDstF.GetPhyAddr()),
                          reinterpret_cast<__ubuf__ half*>(preSrcH.GetPhyAddr()),
                          static_cast<uint8_t>(preElems >> 6U), 1U, 1U, 8U, 4U);
        }
#else
        Cast(preDstF, preSrcH, RoundMode::CAST_NONE, preElems);
#endif
    }
    wait_flag_dev(AscendC::SYNC_AIV_ONLY_ALL);
    DataCopy(gatherH, maxGm, (workers + 15U) & ~15U);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WholeReduceMax<half>(myMaxH, gatherH, static_cast<int32_t>(workers), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    return static_cast<float>(myMaxH.GetValue(0));
}

__aicore__ __attribute__((always_inline)) static inline void QuantizeTileZeroBar(
    const LocalTensor<half>& srcH, const LocalTensor<int8_t>& outI8, uint32_t elems,
    const LocalTensor<float>& gBuf, const LocalTensor<float>& fBuf, const LocalTensor<float>& denomBuf,
    bool useMuls, float invScale, bool skipCast, event_t waitMte3Ev)
{
    const uint8_t rep64 = static_cast<uint8_t>(elems >> 6U);
    const uint8_t rep128 = static_cast<uint8_t>(elems >> 7U);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    if ASCEND_IS_AIV {
        __ubuf__ half* sPtr = reinterpret_cast<__ubuf__ half*>(srcH.GetPhyAddr());
        __ubuf__ float* gPtr = reinterpret_cast<__ubuf__ float*>(gBuf.GetPhyAddr());
        __ubuf__ float* fPtr = reinterpret_cast<__ubuf__ float*>(fBuf.GetPhyAddr());
        __ubuf__ half* hPtr = reinterpret_cast<__ubuf__ half*>(gBuf.GetPhyAddr());
        __ubuf__ int8_t* oPtr = reinterpret_cast<__ubuf__ int8_t*>(outI8.GetPhyAddr());
        if (!skipCast) {
            vconv_f162f32(gPtr, sPtr, rep64, 1U, 1U, 8U, 4U);
            if (elems < 3072U) { PipeBarrier<PIPE_V>(); }
        }
        if (useMuls) {
            vmuls(fPtr, gPtr, invScale, rep64, 1U, 1U, 8U, 8U);
            if (elems < 3072U) { PipeBarrier<PIPE_V>(); }
        } else {
            __ubuf__ float* dPtr = reinterpret_cast<__ubuf__ float*>(denomBuf.GetPhyAddr());
            vdiv(fPtr, gPtr, dPtr, rep64, 1U, 1U, 0U, 8U, 8U, 0U);
            PipeBarrier<PIPE_V>();
        }
        vconv_f322f16o(hPtr, fPtr, rep64, 1U, 1U, 4U, 8U);
        if (elems < 3072U) { PipeBarrier<PIPE_V>(); }
        WaitFlag<HardEvent::MTE3_V>(waitMte3Ev);
        vconv_f162s8r(oPtr, hPtr, rep128, 1U, 1U, 4U, 8U);
    }
#else
    auto hTmp = gBuf.ReinterpretCast<half>();
    if (!skipCast) { Cast(gBuf, srcH, RoundMode::CAST_NONE, elems); PipeBarrier<PIPE_V>(); }
    if (useMuls) { Muls(fBuf, gBuf, invScale, elems); }
    else { Div<float, false>(fBuf, gBuf, denomBuf, 64, rep64, BinaryRepeatParams{1, 1, 0, 8, 8, 0}); }
    PipeBarrier<PIPE_V>();
    Cast(hTmp, fBuf, RoundMode::CAST_ODD, elems);
    PipeBarrier<PIPE_V>();
    WaitFlag<HardEvent::MTE3_V>(waitMte3Ev);
    Cast(outI8, hTmp, RoundMode::CAST_RINT, elems);
    PipeBarrier<PIPE_V>();
#endif
}

// Key 12 mode-5 helper: 100% UB-resident 2D L0A-stationary + Bulk-512B L1B kernel for aligned TN (#11).
__aicore__ static inline void RunBalancedTN512(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR s1Addr, GM_ADDR s2Addr,
    GM_ADDR yAddr, GM_ADDR scaleAddr, GM_ADDR workspace,
    uint32_t M, uint32_t N, uint32_t K, uint32_t cores,
    uint32_t rBands, uint32_t nHalves, uint64_t maximaOff)
{
    constexpr uint64_t kSlotElems = 28800ULL;
    constexpr uint64_t kAicStride = 115328ULL;
    const uint32_t rowUnits = M >> 4U;
    const uint32_t qRows = rowUnits / rBands;
    const uint32_t remRows = rowUnits % rBands;

    if ASCEND_IS_AIC {
        const uint32_t cubeId = GetBlockIdx();
        if (cubeId >= cores) { return; }
        SetAtomicNone();
        SetMaskNorm();
        SetLoadDataBoundary(0ULL);
        SetLoadDataPaddingValue(0ULL);
        set_nd_para(1ULL);
        PipeBarrier<PIPE_FIX>();

        const uint32_t rBand = cubeId / nHalves;
        const uint32_t colHalf = cubeId % nHalves;
        const uint32_t row0 = (rBand * qRows + MinU32(rBand, remRows)) << 4U;
        const uint32_t myRows = (qRows + (rBand < remRows ? 1U : 0U)) << 4U;
        const uint32_t mTop = (myRows >= 192U) ? 96U : ((myRows >> 6U) << 5U);
        const uint32_t mBot = myRows - mTop;
        const uint32_t wavePhase = rBand & 3U;
        const uint32_t col0 = (colHalf << 2U) + wavePhase;

        GlobalTensor<int8_t> aGm, bGm;
        GlobalTensor<int32_t> ringGm;
        aGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1));
        bGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2));
        ringGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace));

        LocalTensor<int8_t> l1A(TPosition::A1, 0U, 57344U);
        LocalTensor<int8_t> l1BFirst(TPosition::B1, 65536U, 32768U);
        LocalTensor<int8_t> l1BPanel(TPosition::B1, 98304U, 131072U);
        LocalTensor<int8_t> l0ATop(TPosition::A2, 0U, 24576U);
        LocalTensor<int8_t> l0ABot(TPosition::A2, (mTop >> 5U) * K * 32U, 32768U);
        LocalTensor<int8_t> l0B[2] = {
            LocalTensor<int8_t>(TPosition::B2, 0U, 32768U),
            LocalTensor<int8_t>(TPosition::B2, 32768U, 32768U)
        };
        LocalTensor<int32_t> l0C[2] = {
            LocalTensor<int32_t>(TPosition::CO1, 0U, 16384U),
            LocalTensor<int32_t>(TPosition::CO1, 65536U, 16384U)
        };

        if ((colHalf & 1U) == 0U) {
            FastLoadA_GM2L1(l1A, aGm, row0, 0U, myRows, K, M, K, true);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
            FastLoadB_GM2L1(l1BFirst, bGm, col0 * 128U, 0U, 128U, K, N, K, false);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        } else {
            FastLoadB_GM2L1(l1BFirst, bGm, col0 * 128U, 0U, 128U, K, N, K, false);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            FastLoadA_GM2L1(l1A, aGm, row0, 0U, myRows, K, M, K, true);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
        }

        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
        FastLoadA_L1ToL0A(l0ATop, l1A, mTop, K, mTop, K, 0U, true);
        FastLoadB_GM2L1(l1BPanel, bGm, colHalf * 512U, 0U, 512U, K, N, K, false);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);

        const uint64_t aicBase = static_cast<uint64_t>(cubeId) * kAicStride;
        const uint64_t topElems = static_cast<uint64_t>(mTop) * 128ULL;
        const uint32_t botAOff = (mTop >> 5U) * K * 32U;

        for (uint32_t w = 0U; w < 4U; ++w) {
            const uint32_t bSlot = w & 1U;
            const event_t evB = static_cast<event_t>(bSlot);
            const uint64_t wBase = aicBase + static_cast<uint64_t>(w) * kSlotElems;
            if (w == 0U) {
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                FastLoadB_L1ToL0B(l0B[0], l1BFirst, 128U, K, 128U, K, 0U, 0U, false);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);

                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                MmadParams mm0{static_cast<uint16_t>(mTop), 128U, static_cast<uint16_t>(K), 0U, false, true};
                Mmad(l0C[0], l0ATop, l0B[0], mm0);
                SetFlag<HardEvent::M_FIX>(EVENT_ID0);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
                copy_matrix_cc_to_gm(
                    (__gm__ int32_t*)ringGm[wBase].GetPhyAddr(), (__cc__ int32_t*)l0C[0].GetPhyAddr(),
                    0, 128U, static_cast<uint16_t>(mTop), 128U, static_cast<uint16_t>(mTop), 0,
                    QuantMode_t::NoQuant, 0, false, true);
                SetFlag<HardEvent::FIX_M>(EVENT_ID0);
                CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_READY_0);

                FastLoadA_L1ToL0A(l0ABot, l1A[botAOff], mBot, K, mBot, K, 0U, true);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID2);

                WaitFlag<HardEvent::MTE1_M>(EVENT_ID2);
                MmadParams mm1{static_cast<uint16_t>(mBot), 128U, static_cast<uint16_t>(K), 0U, false, true};
                Mmad(l0C[1], l0ABot, l0B[0], mm1);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                SetFlag<HardEvent::M_FIX>(EVENT_ID1);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID1);
                copy_matrix_cc_to_gm(
                    (__gm__ int32_t*)ringGm[wBase + topElems].GetPhyAddr(), (__cc__ int32_t*)l0C[1].GetPhyAddr(),
                    0, 128U, static_cast<uint16_t>(mBot), 128U, static_cast<uint16_t>(mBot), 0,
                    QuantMode_t::NoQuant, 0, false, true);
                SetFlag<HardEvent::FIX_M>(EVENT_ID1);
                CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_READY_0);
            } else {
                if (w == 1U) { WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1); }
                if (w >= 2U) { WaitFlag<HardEvent::M_MTE1>(evB); }
                const uint32_t colW = (w + wavePhase) & 3U;
                FastLoadB_L1ToL0B(l0B[bSlot], l1BPanel, 512U, K, 128U, K, colW * 128U, 0U, false);
                SetFlag<HardEvent::MTE1_M>(evB);

                WaitFlag<HardEvent::MTE1_M>(evB);
                WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
                MmadParams mm0{static_cast<uint16_t>(mTop), 128U, static_cast<uint16_t>(K), 0U, false, true};
                Mmad(l0C[0], l0ATop, l0B[bSlot], mm0);
                SetFlag<HardEvent::M_FIX>(EVENT_ID0);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
                copy_matrix_cc_to_gm(
                    (__gm__ int32_t*)ringGm[wBase].GetPhyAddr(), (__cc__ int32_t*)l0C[0].GetPhyAddr(),
                    0, 128U, static_cast<uint16_t>(mTop), 128U, static_cast<uint16_t>(mTop), 0,
                    QuantMode_t::NoQuant, 0, false, true);
                if (w + 1U < 4U) { SetFlag<HardEvent::FIX_M>(EVENT_ID0); }
                CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_READY_0);

                WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
                MmadParams mm1{static_cast<uint16_t>(mBot), 128U, static_cast<uint16_t>(K), 0U, false, true};
                Mmad(l0C[1], l0ABot, l0B[bSlot], mm1);
                if (w < 2U) { SetFlag<HardEvent::M_MTE1>(evB); }
                SetFlag<HardEvent::M_FIX>(EVENT_ID1);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID1);
                copy_matrix_cc_to_gm(
                    (__gm__ int32_t*)ringGm[wBase + topElems].GetPhyAddr(), (__cc__ int32_t*)l0C[1].GetPhyAddr(),
                    0, 128U, static_cast<uint16_t>(mBot), 128U, static_cast<uint16_t>(mBot), 0,
                    QuantMode_t::NoQuant, 0, false, true);
                if (w + 1U < 4U) { SetFlag<HardEvent::FIX_M>(EVENT_ID1); }
                CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_READY_0);
            }
        }
        PipeBarrier<PIPE_ALL>();
        return;
    }

    if ASCEND_IS_AIV {
        const uint32_t workers = cores * 2U;
        const uint32_t worker = GetBlockIdx();
        if (worker >= workers) { return; }
        SetAtomicNone();
        SetMaskNorm();

        const uint32_t cubeId = worker >> 1U;
        const uint32_t subId = worker & 1U;
        const uint32_t rBand = cubeId / nHalves;
        const uint32_t colHalf = cubeId % nHalves;
        const uint32_t row0 = (rBand * qRows + MinU32(rBand, remRows)) << 4U;
        const uint32_t myRows = (qRows + (rBand < remRows ? 1U : 0U)) << 4U;
        const uint32_t mTop = (myRows >= 192U) ? 96U : ((myRows >> 6U) << 5U);
        const uint32_t mBot = myRows - mTop;
        const uint32_t topHalf = mTop >> 1U;
        const uint32_t botHalf = mBot >> 1U;
        const uint32_t wavePhase = rBand & 3U;

        const float negMerged = -(*reinterpret_cast<const __gm__ float*>(s1Addr) *
                                  *reinterpret_cast<const __gm__ float*>(s2Addr));

        constexpr uint32_t kMaxCh = 3584U;
        LocalTensor<float> negOne(TPosition::VECCALC, 0U, 8U);
        LocalTensor<int32_t> iBuf[2] = {
            LocalTensor<int32_t>(TPosition::VECCALC, 256U, kMaxCh),
            LocalTensor<int32_t>(TPosition::VECCALC, 14592U, kMaxCh)
        };
        LocalTensor<float> fBuf(TPosition::VECCALC, 29184U, kMaxCh);
        LocalTensor<float> gBuf(TPosition::VECCALC, 43776U, kMaxCh);
        LocalTensor<half> accMax(TPosition::VECCALC, 58368U, kMaxCh);
        LocalTensor<half> qH[2] = {
            LocalTensor<half>(TPosition::VECCALC, 58368U, kMaxCh),
            LocalTensor<half>(TPosition::VECCALC, 65792U, kMaxCh)
        };
        LocalTensor<float> p2Denom(TPosition::VECCALC, 73728U, 8U);
        LocalTensor<float> fMax(TPosition::VECCALC, 73760U, 8U);
        LocalTensor<half> myMaxH(TPosition::VECCALC, 73792U, 32U);
        LocalTensor<half> gatherH(TPosition::VECCALC, 73856U, 64U);
        LocalTensor<float> statBuf(TPosition::VECCALC, 74240U, workers * 8U);
        LocalTensor<half> uBase(TPosition::VECCALC, 81920U, 57344U);

        Duplicate(negOne, -1.0f, 8U);
        Duplicate(accMax, static_cast<half>(0.0f), kMaxCh);
        PipeBarrier<PIPE_V>();
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

        GlobalTensor<int32_t> ringGm;
        GlobalTensor<int8_t> yGm;
        ringGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace));
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(yAddr));

        const uint32_t subElems0 = topHalf * 128U;
        const uint32_t subElems1 = botHalf * 128U;
        const uint32_t nCh0 = (subElems0 <= 7168U) ? 2U : 4U;
        const uint32_t nCh1 = (subElems1 <= 7168U) ? 2U : 4U;
        const uint32_t cnt0 = subElems0 / nCh0;
        const uint32_t cnt1 = subElems1 / nCh1;
        const uint32_t botUBase = 4U * subElems0;
        const uint32_t totalUElems = botUBase + 4U * subElems1;
        const uint64_t aicBase = static_cast<uint64_t>(cubeId) * kAicStride;
        const uint64_t topElems = static_cast<uint64_t>(mTop) * 128ULL;

        uint32_t swUOff[8], swCh[8], swCnt[8];
        uint64_t swPBase[8];
        for (uint32_t w = 0U; w < 4U; ++w) {
            const uint64_t wBase = aicBase + static_cast<uint64_t>(w) * kSlotElems;
            swUOff[2U * w] = w * subElems0;
            swCh[2U * w] = nCh0;
            swCnt[2U * w] = cnt0;
            swPBase[2U * w] = wBase + (subId ? static_cast<uint64_t>(subElems0) : 0ULL);

            swUOff[2U * w + 1U] = botUBase + w * subElems1;
            swCh[2U * w + 1U] = nCh1;
            swCnt[2U * w + 1U] = cnt1;
            swPBase[2U * w + 1U] = wBase + topElems + (subId ? static_cast<uint64_t>(subElems1) : 0ULL);
        }

        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);

        uint32_t curSlot = 0U;
        CrossCoreWaitFlag(FLAG_READY_0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        DataCopy(iBuf[0], ringGm[swPBase[0]], swCnt[0]);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        for (uint32_t sw = 0U; sw < 8U; ++sw) {
            const uint64_t pSw = swPBase[sw];
            const uint32_t nCh = swCh[sw];
            const uint32_t cnt = swCnt[sw];
            for (uint32_t cid = 0U; cid < nCh; ++cid) {
                const uint32_t done = cid * cnt;
                const uint32_t nxtSlot = curSlot ^ 1U;
                const event_t evCur = static_cast<event_t>(curSlot);
                const event_t evNxt = static_cast<event_t>(nxtSlot);

                if (cid + 1U < nCh) {
                    WaitFlag<HardEvent::V_MTE2>(evNxt);
                    DataCopy(iBuf[nxtSlot], ringGm[pSw + done + cnt], cnt);
                    SetFlag<HardEvent::MTE2_V>(evNxt);
                } else if (sw >= 1U && sw + 1U < 8U) {
                    CrossCoreWaitFlag(FLAG_READY_0);
                    WaitFlag<HardEvent::V_MTE2>(evNxt);
                    DataCopy(iBuf[nxtSlot], ringGm[swPBase[sw + 1U]], swCnt[sw + 1U]);
                    SetFlag<HardEvent::MTE2_V>(evNxt);
                }

                LocalTensor<half> hDst = uBase[swUOff[sw] + done];
                WaitFlag<HardEvent::MTE2_V>(evCur);
                ActivatePosSiluPre(iBuf[curSlot], fBuf, gBuf, hDst, negMerged, cnt, evCur);

                if (sw == 0U && cid + 1U == nCh) {
                    CrossCoreWaitFlag(FLAG_READY_0);
                    WaitFlag<HardEvent::V_MTE2>(evNxt);
                    DataCopy(iBuf[nxtSlot], ringGm[swPBase[1U]], swCnt[1U]);
                    SetFlag<HardEvent::MTE2_V>(evNxt);
                }

                ActivatePosSiluPost(fBuf, gBuf, negOne, hDst, cnt);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
                if ASCEND_IS_AIV {
                    vmax(reinterpret_cast<__ubuf__ half*>(accMax.GetPhyAddr()),
                         reinterpret_cast<__ubuf__ half*>(accMax.GetPhyAddr()),
                         reinterpret_cast<__ubuf__ half*>(hDst.GetPhyAddr()),
                         static_cast<uint8_t>(cnt >> 7U), 1U, 1U, 1U, 8U, 8U, 8U);
                }
#else
                AscendC::Max<half, false>(accMax, accMax, hDst, 128, static_cast<uint8_t>(cnt >> 7U), BinaryRepeatParams{1, 1, 1, 8, 8, 8});
                PipeBarrier<PIPE_V>();
#endif
                curSlot = nxtSlot;
            }
        }
        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);

        const uint32_t nRb0 = (topHalf <= 28U) ? 1U : ((topHalf <= 56U) ? 2U : 4U);
        const uint32_t qCnt0 = (topHalf / nRb0) * 128U;

        WholeReduceMax<half>(myMaxH, accMax, 128, 28, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        uint64_t hm28[2] = {(1ULL << 28U) - 1ULL, 0ULL};
        WholeReduceMax<half>(myMaxH, myMaxH, hm28, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        float maximum = SyncHalfMaxWithPreCast(
            workspace + maximaOff, myMaxH, worker, workers, gatherH, fBuf, uBase[0U], qCnt0);
        bool preCastValid = true;
        if (__builtin_expect(maximum < SILU_ABS_THRESHOLD, 0)) {
            GlobalTensor<float> maximaGmF;
            maximaGmF.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + maximaOff));
            LocalTensor<half> cMax(TPosition::VECCALC, 0U, 128U);
            LocalTensor<half> cTmp(TPosition::VECCALC, 256U, 128U);
            maximum = ColdAbsMaxSyncInline(uBase, totalUElems, cMax, cTmp, fMax, maximaGmF, statBuf, worker, workers);
            preCastValid = false;
        }

        const float scale = (maximum > 0.0f) ? (maximum / 127.0f) : 1.0f;
        if (worker == 0U) {
            StoreScaleBypass(scaleAddr, scale);
        }
        float invScale = 1.0f;
        const bool useMuls = TryExactInvScale(maximum, scale, invScale);
        if (!useMuls) {
            Duplicate(p2Denom, scale, 8U);
            PipeBarrier<PIPE_V>();
        }
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

        LocalTensor<int8_t> rowOut[2] = {
            LocalTensor<int8_t>(TPosition::VECCALC, 0U, 14336U),
            LocalTensor<int8_t>(TPosition::VECCALC, 14592U, 14336U)
        };
        const uint32_t blkR0[2] = {row0 + subId * topHalf, row0 + mTop + subId * botHalf};
        const uint32_t blkRows[2] = {topHalf, botHalf};
        const uint32_t blkUBase[2] = {0U, botUBase};
        const uint32_t blkWStride[2] = {subElems0, subElems1};

        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        uint32_t rbIdx = 0U;
        for (uint32_t b = 0U; b < 2U; ++b) {
            const uint32_t bRows = blkRows[b];
            const uint32_t nRb = (bRows <= 28U) ? 1U : ((bRows <= 56U) ? 2U : 4U);
            const uint32_t stepR = bRows / nRb;
            const uint32_t qCnt = stepR * 128U;
            const uint8_t rep64 = static_cast<uint8_t>(qCnt >> 6U);
            for (uint32_t rb = 0U; rb < nRb; ++rb, ++rbIdx) {
                const uint32_t yb = rbIdx & 1U;
                const event_t evY = static_cast<event_t>(yb);
                const uint32_t rOff = rb * stepR;
                WaitFlag<HardEvent::MTE3_V>(evY);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
                if ASCEND_IS_AIV {
                    __ubuf__ float* fPtr = reinterpret_cast<__ubuf__ float*>(fBuf.GetPhyAddr());
                    __ubuf__ float* gPtr = reinterpret_cast<__ubuf__ float*>(gBuf.GetPhyAddr());
                    __ubuf__ float* dPtr = reinterpret_cast<__ubuf__ float*>(p2Denom.GetPhyAddr());
                    __ubuf__ half* hPtr[2] = {
                        reinterpret_cast<__ubuf__ half*>(qH[0].GetPhyAddr()),
                        reinterpret_cast<__ubuf__ half*>(qH[1].GetPhyAddr())
                    };
                    if (useMuls) {
                        uint32_t prevCol = 0U;
                        for (uint32_t w = 0U; w < 4U; ++w) {
                            const uint32_t colLocal = (w + wavePhase) & 3U;
                            if (!preCastValid || rbIdx > 0U || w > 0U) {
                                __ubuf__ half* uPtr = reinterpret_cast<__ubuf__ half*>(
                                    uBase[blkUBase[b] + w * blkWStride[b] + rOff * 128U].GetPhyAddr());
                                vconv_f162f32(fPtr, uPtr, rep64, 1U, 1U, 8U, 4U);
                            }
                            if (w > 0U) {
                                if (qCnt < 2560U) { PipeBarrier<PIPE_V>(); }
                                vconv_f162s8r(reinterpret_cast<__ubuf__ int8_t*>(rowOut[yb][prevCol * 128U].GetPhyAddr()),
                                              hPtr[(w - 1U) & 1U], static_cast<uint8_t>(stepR), 1U, 1U, 16U, 8U);
                            }
                            if (qCnt < 2560U) { PipeBarrier<PIPE_V>(); }
                            vmuls(gPtr, fPtr, invScale, rep64, 1U, 1U, 8U, 8U);
                            if (qCnt < 2560U) { PipeBarrier<PIPE_V>(); }
                            vconv_f322f16o(hPtr[w & 1U], gPtr, rep64, 1U, 1U, 4U, 8U);
                            prevCol = colLocal;
                        }
                        if (qCnt < 2560U) { PipeBarrier<PIPE_V>(); }
                        vconv_f162s8r(reinterpret_cast<__ubuf__ int8_t*>(rowOut[yb][prevCol * 128U].GetPhyAddr()),
                                      hPtr[1], static_cast<uint8_t>(stepR), 1U, 1U, 16U, 8U);
                    } else {
                        for (uint32_t w = 0U; w < 4U; ++w) {
                            const uint32_t colLocal = (w + wavePhase) & 3U;
                            if (!preCastValid || rbIdx > 0U || w > 0U) {
                                __ubuf__ half* uPtr = reinterpret_cast<__ubuf__ half*>(
                                    uBase[blkUBase[b] + w * blkWStride[b] + rOff * 128U].GetPhyAddr());
                                vconv_f162f32(fPtr, uPtr, rep64, 1U, 1U, 8U, 4U);
                                PipeBarrier<PIPE_V>();
                            }
                            vdiv(gPtr, fPtr, dPtr, rep64, 1U, 1U, 0U, 8U, 8U, 0U);
                            PipeBarrier<PIPE_V>();
                            vconv_f322f16o(hPtr[0], gPtr, rep64, 1U, 1U, 4U, 8U);
                            PipeBarrier<PIPE_V>();
                            vconv_f162s8r(reinterpret_cast<__ubuf__ int8_t*>(rowOut[yb][colLocal * 128U].GetPhyAddr()),
                                          hPtr[0], static_cast<uint8_t>(stepR), 1U, 1U, 16U, 8U);
                            PipeBarrier<PIPE_V>();
                        }
                    }
                }
#else
                for (uint32_t w = 0U; w < 4U; ++w) {
                    const uint32_t colLocal = (w + wavePhase) & 3U;
                    Cast(fBuf, uBase[blkUBase[b] + w * blkWStride[b] + rOff * 128U], RoundMode::CAST_NONE, qCnt);
                    PipeBarrier<PIPE_V>();
                    if (useMuls) { Muls(gBuf, fBuf, invScale, qCnt); }
                    else { Div<float, false>(gBuf, fBuf, p2Denom, 64, rep64, BinaryRepeatParams{1, 1, 0, 8, 8, 0}); }
                    PipeBarrier<PIPE_V>();
                    Cast(qH[0], gBuf, RoundMode::CAST_ODD, qCnt);
                    PipeBarrier<PIPE_V>();
                    Cast<int8_t, half>(rowOut[yb][colLocal * 128U], qH[0], RoundMode::CAST_RINT,
                        128ULL, static_cast<uint8_t>(stepR), {1U, 1U, 16U, 8U});
                    PipeBarrier<PIPE_V>();
                }
#endif
                SetFlag<HardEvent::V_MTE3>(evY);
                WaitFlag<HardEvent::V_MTE3>(evY);
                DataCopy(yGm[static_cast<uint64_t>(blkR0[b] + rOff) * N + colHalf * 512U], rowOut[yb],
                    DataCopyParams{static_cast<uint16_t>(stepR), 16U, 0U, static_cast<uint16_t>((N - 512U) >> 5U)});
                SetFlag<HardEvent::MTE3_V>(evY);
            }
        }
        if (worker == 0U) {
            FenceScaleBypass();
        }
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        PipeBarrier<PIPE_ALL>();
    }
}

// Key 12 (MIX_AIC_1_2, ultra-lean single-batch-per-tile, zero-barrier +SiLU, 100% UB-resident):
// Dedicated fast path for #14 (256x8192x128 TT, mode 4) and #11 (2048x1024x256 TN, mode 5).
__aicore__ inline void RunAlignedBalancedResident(GM_ADDR x1, GM_ADDR x2, GM_ADDR s1Addr, GM_ADDR s2Addr,
    GM_ADDR yAddr, GM_ADDR scaleAddr, GM_ADDR workspace, GM_ADDR tiling)
{
    const auto* t64 = reinterpret_cast<const __gm__ uint64_t*>(tiling);
    const uint64_t w0 = t64[0];
    const uint64_t w1 = t64[1];

    const uint32_t M = static_cast<uint32_t>(w0 & 0x3FFFU);
    const uint32_t N = static_cast<uint32_t>((w0 >> 14) & 0x3FFFU);
    const uint32_t K = static_cast<uint32_t>((w0 >> 28) & 0x3FFFU);
    const bool ta = (((w0 >> 42) & 1ULL) != 0ULL);
    const bool tb = (((w0 >> 43) & 1ULL) != 0ULL);
    const uint32_t cores = static_cast<uint32_t>((w0 >> 44) & 0x1FU);
    const uint32_t pMode = static_cast<uint32_t>((w0 >> 49) & 0x7U);
    const uint32_t ringSlots = static_cast<uint32_t>((w0 >> 52) & 0xFU);
    const uint32_t tileM = static_cast<uint32_t>((w0 >> 56) & 0xFFU);
    const uint32_t tileN = static_cast<uint32_t>(w1 & 0x1FFU);
    const uint32_t stripM = static_cast<uint32_t>((w1 >> 9) & 0xFFU);
    const uint32_t slotElements = static_cast<uint32_t>((w1 >> 26) & 0xFFFFU);
    const uint64_t maximaOff = ((w1 >> 42) & 0xFFFFFULL) << 8;

    if (pMode == 5U) {
        RunBalancedTN512(x1, x2, s1Addr, s2Addr, yAddr, scaleAddr, workspace, M, N, K, cores, tileM, tileN, maximaOff);
        return;
    }

    const bool isMode4 = (pMode == 4U);
    const uint32_t colTiles = (N + tileN - 1U) / tileN;

    if ASCEND_IS_AIC {
        const uint32_t cubeId = GetBlockIdx();
        if (cubeId >= cores) { return; }
        SetAtomicNone();
        SetMaskNorm();
        SetLoadDataBoundary(0ULL);
        SetLoadDataPaddingValue(0ULL);
        set_nd_para(1ULL);
        PipeBarrier<PIPE_FIX>();

        uint32_t sliceBase, sliceLen, subTiles, rIdx = 0U, iterCount;
        if (!isMode4) {
            const uint32_t blocks = M / stripM;
            const uint32_t q = blocks / cores;
            const uint32_t r = blocks % cores;
            sliceLen = (q + (cubeId < r ? 1U : 0U)) * stripM;
            sliceBase = (cubeId * q + MinU32(cubeId, r)) * stripM;
            subTiles = (sliceLen + tileM - 1U) / tileM;
            iterCount = subTiles * colTiles;
        } else {
            const uint32_t rBands = M / tileM;
            const uint32_t cBands = cores / rBands;
            rIdx = cubeId / cBands;
            const uint32_t cIdx = cubeId % cBands;
            const uint32_t blocks = N / stripM;
            const uint32_t q = blocks / cBands;
            const uint32_t r = blocks % cBands;
            sliceLen = (q + (cIdx < r ? 1U : 0U)) * stripM;
            sliceBase = (cIdx * q + MinU32(cIdx, r)) * stripM;
            subTiles = (sliceLen + tileN - 1U) / tileN;
            iterCount = subTiles;
        }
        const bool aConstL0 = isMode4 && (K <= 128U);
        const bool bConstL0 = (!isMode4) && (colTiles == 1U) && (K <= 128U);

        GlobalTensor<int8_t> aGm, bGm;
        GlobalTensor<int32_t> myRing;
        aGm.SetGlobalBuffer((__gm__ int8_t*)x1);
        bGm.SetGlobalBuffer((__gm__ int8_t*)x2);
        myRing.SetGlobalBuffer((__gm__ int32_t*)workspace + uint64_t(cubeId) * ringSlots * slotElements);

        const uint32_t padK32 = Align32U32(K);
        const uint32_t aOneBytes = (((ta ? Align32U32(tileM) : Align16U32(tileM)) * padK32) + 255U) & ~255U;
        const uint32_t bOneBytes = (((tb ? Align16U32(tileN) : Align32U32(tileN)) * padK32) + 255U) & ~255U;
        const bool useStreamL1B = aConstL0 && (iterCount >= 2U) && (iterCount <= 8U) &&
            (aOneBytes + iterCount * bOneBytes <= 524288U);

        LocalTensor<int8_t> l1ABase(TPosition::A1, 0, useStreamL1B ? aOneBytes : (2 * CUBE_L1A_SLOT_BYTES));
        LocalTensor<int8_t> l1BBase(TPosition::B1, useStreamL1B ? aOneBytes : (2 * CUBE_L1A_SLOT_BYTES),
                                    useStreamL1B ? (iterCount * bOneBytes) : (2 * CUBE_L1B_SLOT_BYTES));
        LocalTensor<int8_t> l0ABase(TPosition::A2, 0, 2 * CUBE_L0_SLOT_BYTES);
        LocalTensor<int8_t> l0BBase(TPosition::B2, 0, 2 * CUBE_L0_SLOT_BYTES);
        LocalTensor<int32_t> l0CBase(TPosition::CO1, 0, 2 * CUBE_L0C_SLOT_ELEMS);

        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID1);

        constexpr uint32_t INVALID_KEY = 0xFFFFFFFFU;
        uint32_t aSlotRow[2] = {INVALID_KEY, INVALID_KEY};
        uint32_t bSlotCol[2] = {INVALID_KEY, INVALID_KEY};
        bool aInFlight[2] = {false, false};
        bool bInFlight[2] = {false, false};
        bool aPendingM1M2[2] = {false, false};
        bool bPendingM1M2[2] = {false, false};
        uint32_t l0Ping = 0U;
        uint32_t l0cPing = 0U;

        if (useStreamL1B) {
            const Key2Tile td0 = GetKey12Tile(0U, cubeId, sliceBase, sliceLen, subTiles, colTiles, rIdx, N, tileM, tileN, true);
            FastLoadA_GM2L1(l1ABase, aGm, td0.row, 0, td0.rows, K, M, K, ta);
            FastLoadB_GM2L1(l1BBase, bGm, td0.col, 0, td0.cols, K, N, K, tb);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        }

        for (uint32_t iter = 0U; iter < iterCount; ++iter) {
            const Key2Tile td = GetKey12Tile(iter, cubeId, sliceBase, sliceLen, subTiles, colTiles, rIdx, N, tileM, tileN, isMode4);
            GlobalTensor<int32_t> slotPtr = myRing[uint64_t(iter) * slotElements];

            uint32_t curA = 0U;
            uint32_t curB = 0U;
            uint32_t l1AOff = 0U;
            uint32_t l1BOff = 0U;

            if (useStreamL1B) {
                WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(iter));
                if (iter >= 1U && iter + 2U < iterCount) {
                    const uint32_t p = iter + 2U;
                    const Key2Tile ptd = GetKey12Tile(p, cubeId, sliceBase, sliceLen, subTiles, colTiles, rIdx, N, tileM, tileN, true);
                    FastLoadB_GM2L1(l1BBase[p * bOneBytes], bGm, ptd.col, 0, ptd.cols, K, N, K, tb);
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(p));
                }
                l1BOff = iter * bOneBytes;
            } else {
                if (aSlotRow[0] == td.row) {
                    curA = 0U;
                } else if (aSlotRow[1] == td.row) {
                    curA = 1U;
                } else {
                    if (aPendingM1M2[0]) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0); aPendingM1M2[0] = false; }
                    FastLoadA_GM2L1(l1ABase[0], aGm, td.row, 0, td.rows, K, M, K, ta);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                    aInFlight[0] = true; aSlotRow[0] = td.row; curA = 0U;
                }

                if (bSlotCol[0] == td.col) {
                    curB = 0U;
                } else if (bSlotCol[1] == td.col) {
                    curB = 1U;
                } else {
                    if (bPendingM1M2[0]) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2); bPendingM1M2[0] = false; }
                    FastLoadB_GM2L1(l1BBase[0], bGm, td.col, 0, td.cols, K, N, K, tb);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                    bInFlight[0] = true; bSlotCol[0] = td.col; curB = 0U;
                }

                const event_t evCurA = static_cast<event_t>(curA);
                const event_t evCurB = static_cast<event_t>(2U + curB);
                if (aPendingM1M2[curA]) { WaitFlag<HardEvent::MTE1_MTE2>(evCurA); aPendingM1M2[curA] = false; }
                if (bPendingM1M2[curB]) { WaitFlag<HardEvent::MTE1_MTE2>(evCurB); bPendingM1M2[curB] = false; }

                if (iter > 0U && iter + 1U < iterCount) {
                    const Key2Tile nextTd = GetKey12Tile(iter + 1U, cubeId, sliceBase, sliceLen, subTiles, colTiles, rIdx, N, tileM, tileN, isMode4);
                    if (nextTd.row != aSlotRow[0] && nextTd.row != aSlotRow[1]) {
                        const uint32_t nxtA = curA ^ 1U;
                        const event_t evNxtA = static_cast<event_t>(nxtA);
                        if (aPendingM1M2[nxtA]) { WaitFlag<HardEvent::MTE1_MTE2>(evNxtA); aPendingM1M2[nxtA] = false; }
                        FastLoadA_GM2L1(l1ABase[nxtA * CUBE_L1A_SLOT_BYTES], aGm, nextTd.row, 0, nextTd.rows, K, M, K, ta);
                        SetFlag<HardEvent::MTE2_MTE1>(evNxtA);
                        aInFlight[nxtA] = true; aSlotRow[nxtA] = nextTd.row;
                    }
                    if (nextTd.col != bSlotCol[0] && nextTd.col != bSlotCol[1]) {
                        const uint32_t nxtB = curB ^ 1U;
                        const event_t evNxtB = static_cast<event_t>(2U + nxtB);
                        if (bPendingM1M2[nxtB]) { WaitFlag<HardEvent::MTE1_MTE2>(evNxtB); bPendingM1M2[nxtB] = false; }
                        FastLoadB_GM2L1(l1BBase[nxtB * CUBE_L1B_SLOT_BYTES], bGm, nextTd.col, 0, nextTd.cols, K, N, K, tb);
                        SetFlag<HardEvent::MTE2_MTE1>(evNxtB);
                        bInFlight[nxtB] = true; bSlotCol[nxtB] = nextTd.col;
                    }
                }

                if (aInFlight[curA]) { WaitFlag<HardEvent::MTE2_MTE1>(evCurA); aInFlight[curA] = false; }
                if (bInFlight[curB]) { WaitFlag<HardEvent::MTE2_MTE1>(evCurB); bInFlight[curB] = false; }
                l1AOff = curA * CUBE_L1A_SLOT_BYTES;
                l1BOff = curB * CUBE_L1B_SLOT_BYTES;
            }

            LocalTensor<int8_t> l1A = l1ABase[l1AOff];
            LocalTensor<int8_t> l1B = l1BBase[l1BOff];
            const uint32_t l0StepK = (td.cols > 128U) ? 128U : CUBE_L0_STEP_K;
            const uint32_t cSlot = l0cPing;
            l0cPing ^= 1U;
            const event_t cEv = static_cast<event_t>(cSlot);
            if (iter >= 2U) { WaitFlag<HardEvent::FIX_M>(cEv); }
            for (uint32_t kL0 = 0U; kL0 < K; kL0 += l0StepK) {
                const uint32_t curL0K = MinU32(l0StepK, K - kL0);
                const uint32_t abSlot = l0Ping;
                l0Ping ^= 1U;
                const event_t abEv = static_cast<event_t>(abSlot);
                WaitFlag<HardEvent::M_MTE1>(abEv);
                const uint32_t aL0Off = aConstL0 ? 0U : (abSlot * CUBE_L0_SLOT_BYTES);
                const uint32_t bL0Off = bConstL0 ? 0U : (abSlot * CUBE_L0_SLOT_BYTES);
                if (!aConstL0 || iter == 0U) {
                    FastLoadA_L1ToL0A(l0ABase[aL0Off], l1A, td.rows, K, td.rows, curL0K, kL0, ta);
                }
                if (!bConstL0 || iter == 0U) {
                    FastLoadB_L1ToL0B(l0BBase[bL0Off], l1B, td.cols, K, td.cols, curL0K, 0U, kL0, tb);
                }
                SetFlag<HardEvent::MTE1_M>(abEv);
                WaitFlag<HardEvent::MTE1_M>(abEv);
                MmadParams mp{};
                mp.m = static_cast<uint16_t>(Align16U32(td.rows));
                mp.n = static_cast<uint16_t>(td.cols);
                mp.k = static_cast<uint16_t>(curL0K);
                mp.unitFlag = 0U;
                mp.cmatrixSource = false;
                mp.cmatrixInitVal = (kL0 == 0U);
                Mmad(l0CBase[cSlot * CUBE_L0C_SLOT_ELEMS], l0ABase[aL0Off], l0BBase[bL0Off], mp);
                if ((mp.m >> 4) * (mp.n >> 4) < 10U) PipeBarrier<PIPE_M>();
                SetFlag<HardEvent::M_MTE1>(abEv);
            }
            SetFlag<HardEvent::M_FIX>(cEv);
            WaitFlag<HardEvent::M_FIX>(cEv);
            copy_matrix_cc_to_gm(
                (__gm__ int32_t*)slotPtr.GetPhyAddr(),
                (__cc__ int32_t*)l0CBase[cSlot * CUBE_L0C_SLOT_ELEMS].GetPhyAddr(),
                0, static_cast<uint16_t>(td.cols), static_cast<uint16_t>(td.rows),
                static_cast<uint32_t>(td.cols), static_cast<uint16_t>(Align16U32(td.rows)), 0,
                QuantMode_t::NoQuant, 0, false, true);
            if (iter + 2U < iterCount) { SetFlag<HardEvent::FIX_M>(cEv); }

            if (!useStreamL1B) {
                const event_t evCurA = static_cast<event_t>(curA);
                const event_t evCurB = static_cast<event_t>(2U + curB);
                if (!aConstL0 || iter == 0U) { SetFlag<HardEvent::MTE1_MTE2>(evCurA); aPendingM1M2[curA] = true; }
                if (!bConstL0 || iter == 0U) { SetFlag<HardEvent::MTE1_MTE2>(evCurB); bPendingM1M2[curB] = true; }
            }
            CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_READY_0 + iter);
            if (iter == 0U && 1U < iterCount) {
                if (useStreamL1B) {
                    for (uint32_t p = 1U; p < MinU32(3U, iterCount); ++p) {
                        const Key2Tile ptd = GetKey12Tile(p, cubeId, sliceBase, sliceLen, subTiles, colTiles, rIdx, N, tileM, tileN, true);
                        FastLoadB_GM2L1(l1BBase[p * bOneBytes], bGm, ptd.col, 0, ptd.cols, K, N, K, tb);
                        SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(p));
                    }
                } else {
                    const Key2Tile nextTd = GetKey12Tile(1U, cubeId, sliceBase, sliceLen, subTiles, colTiles, rIdx, N, tileM, tileN, isMode4);
                    if (nextTd.row != aSlotRow[0] && nextTd.row != aSlotRow[1]) {
                        const uint32_t nxtA = curA ^ 1U;
                        const event_t evNxtA = static_cast<event_t>(nxtA);
                        FastLoadA_GM2L1(l1ABase[nxtA * CUBE_L1A_SLOT_BYTES], aGm, nextTd.row, 0, nextTd.rows, K, M, K, ta);
                        SetFlag<HardEvent::MTE2_MTE1>(evNxtA);
                        aInFlight[nxtA] = true; aSlotRow[nxtA] = nextTd.row;
                    }
                    if (nextTd.col != bSlotCol[0] && nextTd.col != bSlotCol[1]) {
                        const uint32_t nxtB = curB ^ 1U;
                        const event_t evNxtB = static_cast<event_t>(2U + nxtB);
                        FastLoadB_GM2L1(l1BBase[nxtB * CUBE_L1B_SLOT_BYTES], bGm, nextTd.col, 0, nextTd.cols, K, N, K, tb);
                        SetFlag<HardEvent::MTE2_MTE1>(evNxtB);
                        bInFlight[nxtB] = true; bSlotCol[nxtB] = nextTd.col;
                    }
                }
            }
        }
        if (aPendingM1M2[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        if (aPendingM1M2[1]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        if (bPendingM1M2[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        if (bPendingM1M2[1]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0); WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
        PipeBarrier<PIPE_ALL>();
        return;
    }

    if ASCEND_IS_AIV {
        const uint64_t w2 = t64[2];
        const uint32_t vt = static_cast<uint32_t>(w2 & 0x7FFFU);
        const uint32_t localHalf = static_cast<uint32_t>((w2 >> 15) & 0x1FFFFU);
        const uint32_t usableUb = static_cast<uint32_t>((w2 >> 32) & 0x3FFU) << 8;
        const uint32_t workers = static_cast<uint32_t>((w2 >> 42) & 0x3FU);

        const uint32_t worker = GetBlockIdx();
        if (worker >= workers) { return; }
        SetAtomicNone();
        SetMaskNorm();
        const uint32_t cubeId = worker >> 1;
        const uint32_t subId = GetSubBlockIdx();

        const uint32_t fOff = 256U;
        const uint32_t gOff = AlignBgU32(fOff + vt * 4U, 512U);
        const uint32_t scOff = gOff + vt * 4U;
        const uint32_t accOff = AlignBgU32(scOff + 256U, 0U);
        const uint32_t uOff = AlignBgU32(accOff + 4096U, 768U);
        const uint32_t uEnd = uOff + localHalf * 2U;
        const uint32_t iBufOff = (usableUb - vt * 4U) & ~1023U;

        LocalTensor<float> negOne(TPosition::VECCALC, 0U, 8);
        LocalTensor<float> p2Denom(TPosition::VECCALC, 32U, 8);
        LocalTensor<float> f(TPosition::VECCALC, fOff, vt);
        LocalTensor<float> g(TPosition::VECCALC, gOff, vt);
        LocalTensor<float> fMax(TPosition::VECCALC, scOff + 64U, 8);
        LocalTensor<half> myMaxH(TPosition::VECCALC, scOff + 128U, 32);
        LocalTensor<half> accMax(TPosition::VECCALC, accOff, 2048);
        LocalTensor<half> uBase(TPosition::VECCALC, uOff, localHalf);
        LocalTensor<int32_t> iBuf(TPosition::VECCALC, iBufOff, vt);

        const float negMerged = -(*reinterpret_cast<const __gm__ float*>(s1Addr) *
                                  *reinterpret_cast<const __gm__ float*>(s2Addr));
        Duplicate(negOne, -1.0f, 8, 1, 1, 1);
        Duplicate(accMax, static_cast<half>(0.0f), 2048U);
        PipeBarrier<PIPE_V>();

        uint32_t sliceBase, sliceLen, subTiles, rIdx = 0U, iterCount;
        if (!isMode4) {
            const uint32_t blocks = M / stripM;
            const uint32_t q = blocks / cores;
            const uint32_t r = blocks % cores;
            sliceLen = (q + (cubeId < r ? 1U : 0U)) * stripM;
            sliceBase = (cubeId * q + MinU32(cubeId, r)) * stripM;
            subTiles = (sliceLen + tileM - 1U) / tileM;
            iterCount = subTiles * colTiles;
        } else {
            const uint32_t rBands = M / tileM;
            const uint32_t cBands = cores / rBands;
            rIdx = cubeId / cBands;
            const uint32_t cIdx = cubeId % cBands;
            const uint32_t blocks = N / stripM;
            const uint32_t q = blocks / cBands;
            const uint32_t r = blocks % cBands;
            sliceLen = (q + (cIdx < r ? 1U : 0U)) * stripM;
            sliceBase = (cIdx * q + MinU32(cIdx, r)) * stripM;
            subTiles = (sliceLen + tileN - 1U) / tileN;
            iterCount = subTiles;
        }

        GlobalTensor<int32_t> myRing;
        GlobalTensor<int8_t> yGm;
        myRing.SetGlobalBuffer((__gm__ int32_t*)workspace + uint64_t(cubeId) * ringSlots * slotElements);
        yGm.SetGlobalBuffer((__gm__ int8_t*)yAddr);

        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

        const Key2Tile td0 = GetKey12Tile(0U, cubeId, sliceBase, sliceLen, subTiles, colTiles, rIdx, N, tileM, tileN, isMode4);
        const uint32_t myRows0 = td0.rows >> 1;
        const uint32_t myRowOff0 = subId ? myRows0 : 0U;
        CrossCoreWaitFlag(FLAG_READY_0);
        DataCopy(iBuf, myRing[uint64_t(myRowOff0) * td0.cols], myRows0 * td0.cols);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        uint32_t uCursor = 0U;
        for (uint32_t iter = 0U; iter < iterCount; ++iter) {
            const Key2Tile td = GetKey12Tile(iter, cubeId, sliceBase, sliceLen, subTiles, colTiles, rIdx, N, tileM, tileN, isMode4);
            const uint32_t myRows = td.rows >> 1;
            const uint32_t tileElems = myRows * td.cols;
            LocalTensor<half> hDst = uBase[uCursor];

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            ActivatePosSiluPre(iBuf, f, g, hDst, negMerged, tileElems, EVENT_ID0);

            if (iter + 1U < iterCount) {
                const uint32_t nextIter = iter + 1U;
                const Key2Tile ntd = GetKey12Tile(nextIter, cubeId, sliceBase, sliceLen, subTiles, colTiles, rIdx, N, tileM, tileN, isMode4);
                const uint32_t nRows = ntd.rows >> 1;
                const uint32_t nRowOff = subId ? nRows : 0U;
                CrossCoreWaitFlag(FLAG_READY_0 + nextIter);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                DataCopy(iBuf, myRing[uint64_t(nextIter) * slotElements + uint64_t(nRowOff) * ntd.cols],
                         nRows * ntd.cols);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }

            ActivatePosSiluPost(f, g, negOne, hDst, tileElems);
            FoldPosMax2048(accMax, hDst, f, tileElems);
            uCursor += tileElems;
        }
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        PipeBarrier<PIPE_V>();

        WholeReduceMax<half>(myMaxH, accMax, 128, 16, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        WholeReduceMax<half>(myMaxH, myMaxH, 16, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);

        const uint32_t elems0 = myRows0 * td0.cols;
        const bool tailLast = (iterCount >= 2U) && (isMode4 || colTiles == 1U);
        const bool rotSub = isMode4 && tailLast && (iterCount >= 3U);
        const uint32_t fullN = iterCount - 1U;
        const uint32_t fullElems = (tileM >> 1) * tileN;
        const uint32_t iter0P2 = tailLast ? (rotSub ? (1U + subId) : 1U) : 0U;
        const uint32_t firstOff = tailLast ? (elems0 + (iter0P2 - 1U) * fullElems) : 0U;
        const uint32_t firstElems = tailLast ? fullElems : elems0;
        LocalTensor<half> gatherH(TPosition::VECCALC, fOff, 64U);
        float maximum = SyncHalfMaxWithPreCast(
            workspace + maximaOff, myMaxH, worker, workers, gatherH, g, uBase[firstOff], firstElems);
        bool canOverlap = true;
        const uint32_t p2OutOff = AlignBgU32(uEnd, 256U);
        LocalTensor<int8_t> p2Out(TPosition::VECCALC, p2OutOff, 2U * vt);
        if (__builtin_expect(maximum < SILU_ABS_THRESHOLD, 0)) {
            GlobalTensor<float> maximaGmF;
            maximaGmF.SetGlobalBuffer((__gm__ float*)(workspace + maximaOff));
            LocalTensor<half> cMax(TPosition::VECCALC, 0U, 128);
            LocalTensor<half> cTmp(TPosition::VECCALC, fOff, 128);
            LocalTensor<float> statBuf(TPosition::VECCALC, (workers * 32U <= vt) ? (p2OutOff + vt) : (fOff + 256U), workers * 8U);
            maximum = ColdAbsMaxSyncInline(uBase, uCursor, cMax, cTmp, fMax, maximaGmF, statBuf, worker, workers);
            canOverlap = false;
        }

        const float scale = maximum > 0.0f ? maximum / 127.0f : 1.0f;
        if (worker == 0U) {
            StoreScaleBypass(scaleAddr, scale);
        }
        float invScale = 1.0f;
        const bool useMuls = TryExactInvScale(maximum, scale, invScale);
        if (!useMuls) {
            Duplicate(p2Denom, scale, 8, 1, 1, 1);
            PipeBarrier<PIPE_V>();
        }
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
        uint32_t qCursorSeq = 0U;
        uint32_t qPing = 0U;
        for (uint32_t p = 0U; p < iterCount; ++p) {
            const uint32_t iter = tailLast ? ((p < fullN) ? (1U + (rotSub ? ((p + subId) % fullN) : p)) : 0U) : p;
            const Key2Tile td = GetKey12Tile(iter, cubeId, sliceBase, sliceLen, subTiles, colTiles, rIdx, N, tileM, tileN, isMode4);
            const uint32_t myRows = td.rows >> 1;
            const uint32_t myRowOff = subId ? myRows : 0U;
            const uint32_t tileElems = myRows * td.cols;
            const uint32_t qCursor = tailLast ? ((iter == 0U) ? 0U : (elems0 + (iter - 1U) * fullElems)) : qCursorSeq;
            const uint32_t outOff = qPing * vt;
            const event_t qEv = static_cast<event_t>(2U + qPing);
            QuantizeTileZeroBar(uBase[qCursor], p2Out[outOff], tileElems, g, f, p2Denom,
                                useMuls, invScale, (canOverlap && p == 0U), qEv);
            SetFlag<HardEvent::V_MTE3>(qEv);
            WaitFlag<HardEvent::V_MTE3>(qEv);
            GlobalTensor<int8_t> yDst = yGm[uint64_t(td.row + myRowOff) * N + td.col];
            if (td.cols == N) {
                DataCopy(yDst, p2Out[outOff], tileElems);
            } else {
                DataCopy(yDst, p2Out[outOff], DataCopyParams{
                    static_cast<uint16_t>(myRows), static_cast<uint16_t>(td.cols >> 5), 0,
                    static_cast<uint16_t>((N - td.cols) >> 5)
                });
            }
            SetFlag<HardEvent::MTE3_V>(qEv);
            if (!tailLast) qCursorSeq += tileElems;
            qPing ^= 1U;
        }
        if (worker == 0U) {
            FenceScaleBypass();
        }
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        PipeBarrier<PIPE_ALL>();
    }
}

__aicore__ static inline void FastStoreY(const GlobalTensor<int8_t>& yDst,
    const LocalTensor<int8_t>& outBuf, uint32_t batchRows, uint32_t cols, uint32_t N, uint32_t tileN)
{
    if (cols == N && ((N & 31U) == 0U)) {
        DataCopy(yDst, outBuf, batchRows * cols);
    } else if ((cols & 31U) == 0U && (N & 31U) == 0U && (tileN & 31U) == 0U &&
               ((N - cols) >> 5) <= 65535U) {
        DataCopy(yDst, outBuf, DataCopyParams{
            static_cast<uint16_t>(batchRows), static_cast<uint16_t>(cols >> 5), 0,
            static_cast<uint16_t>((N - cols) >> 5)
        });
    } else {
        DataCopyPad(yDst, outBuf, DataCopyExtParams{
            static_cast<uint16_t>(batchRows), cols, 0, N - cols, 0
        });
    }
}

__aicore__ static inline void IssueTileUGather(const LocalTensor<half>& dstU,
    const GlobalTensor<half>& uGm, uint32_t row0, uint32_t bRows,
    uint32_t ctBegin, uint32_t ctEnd, uint32_t N, uint32_t tileM, uint32_t tileN, uint32_t uPitch)
{
    const uint32_t cTiles = (N + tileN - 1U) / tileN;
    const uint32_t rb = row0 / tileM;
    const uint32_t lr = row0 % tileM;
    const uint64_t rbBase = uint64_t(rb) * (uint64_t(tileM) * uPitch + uint64_t(cTiles) * 256ULL);
    for (uint32_t ct = ctBegin; ct < ctEnd; ++ct) {
        const uint32_t col = ct * tileN;
        const uint32_t cCols = MinU32(tileN, N - col);
        const uint32_t cStride = Align32U32(cCols);
        const uint64_t srcOff = rbBase + uint64_t(col) * tileM + uint64_t(ct) * 256ULL + uint64_t(lr) * cStride;
        if (cStride == uPitch) {
            DataCopy(dstU, uGm[srcOff], bRows * uPitch);
        } else {
            DataCopy(dstU[col], uGm[srcOff], DataCopyParams{
                static_cast<uint16_t>(bRows),
                static_cast<uint16_t>(cStride >> 4),
                0,
                static_cast<uint16_t>((uPitch - cStride) >> 4)
            });
        }
    }
}

__aicore__ static inline Key2Tile GetKey8Tile(const Key2Range& wr, uint32_t iter, uint32_t cubeId,
    uint32_t M, uint32_t N, uint32_t tileM, uint32_t tileN, uint32_t partitionMode, uint32_t stripM)
{
    Key2Tile td = GetKey2Tile(wr, iter, cubeId, M, N, tileM, tileN, partitionMode, stripM);
    // Snake/zig-zag row-major column order gives 2 free L1B cache hits on every row-block transition!
    if (partitionMode == 0U && iter < wr.fullCount && ((td.row / tileM) & 1U) != 0U) {
        const uint32_t cb = (wr.fullCols - 1U) - (td.col / tileN);
        td.col = cb * tileN;
        td.cols = MinU32(tileN, N - td.col);
    }
    return td;
}

// Key 8 (MIX_AIC_1_2, zero-TPipe, 2-word packed header, Full-192KiB UB + Tile-Contiguous 1D U + 8-Row dstGap=0 StoreY):
// Key 8 (MIX_AIC_1_2, Clean-Room Hybrid M-Slice UB+Spill for #12 4093x2053x129 NN):
// - AIC: pins M-slice A in L0A, streams B in 4-wave (512-col) bulk L1 panels with panel/lane rotation,
//        writes 128-col waves into a 4-slot L2-hot ring via set_nd_para(1ULL) + M_FIX (unitFlag=0).
// - AIV: computes +SiLU(h) out-of-place (ZERO vabs across all 216K elems/AIV via vmax + SILU_ABS_THRESHOLD
//        cold-neg exact fallback!), spills first spillCols128 waves in 16-row strips, keeps tail waves 100%
//        UB-resident, overlaps SyncAll with 1st tail F16->F32 cast, quantizes with our own TryExactInvScale
//        + disjoint-UB vconv_f322f16o/vconv_f162s8r, and writes full contiguous N-byte rows via DataCopyPad!
__aicore__ inline void RunFullKSpillHybrid(GM_ADDR x1, GM_ADDR x2, GM_ADDR s1Addr, GM_ADDR s2Addr,
    GM_ADDR yAddr, GM_ADDR scaleAddr, GM_ADDR workspace, GM_ADDR tiling)
{
    const auto* t64 = reinterpret_cast<const __gm__ uint64_t*>(tiling);
    const uint64_t w0 = t64[0];
    const uint64_t w1 = t64[1];
    const uint64_t w3 = t64[3];

    const uint32_t M = static_cast<uint32_t>(w0 & 0x3FFFU);
    const uint32_t N = static_cast<uint32_t>((w0 >> 14) & 0x3FFFU);
    const uint32_t K = static_cast<uint32_t>((w0 >> 28) & 0x3FFFU);
    const uint32_t numCores = static_cast<uint32_t>((w0 >> 44) & 0x1FU);
    const uint32_t numWorkers = numCores << 1U;
    const uint32_t spillWaves = static_cast<uint32_t>((w1 >> 9) & 0xFFU);
    const uint64_t maximaOff = ((w1 >> 42) & 0xFFFFFULL) << 8;
    const uint64_t spillOff = (w3 & 0xFFFFFFULL) << 8;

    const uint32_t kPad = Align32U32(K);
    const uint32_t nPad = Align32U32(N);
    const uint32_t full128 = N >> 7U;
    const uint32_t remN = N & 127U;
    const uint32_t remN32 = Align32U32(remN);
    const uint32_t totalColWaves = full128 + (remN32 ? 1U : 0U);
    const uint32_t nPanels = full128 >> 2U;

    constexpr uint64_t RING_SLOT_ELEMS = 28800ULL;
    constexpr uint64_t RING_CORE_STRIDE = 115328ULL;
    constexpr uint64_t SPILL_WAVE_CAP = 14336ULL;

    const uint32_t s1Raw = *reinterpret_cast<const __gm__ uint32_t*>(s1Addr);
    const uint32_t s2Raw = *reinterpret_cast<const __gm__ uint32_t*>(s2Addr);
    const bool zeroInputScale = ((s1Raw & 0x7FFFFFFFU) == 0U) || ((s2Raw & 0x7FFFFFFFU) == 0U);

    const uint32_t totalMBlks = (M + 15U) >> 4U;
    const uint32_t qBlk = totalMBlks / numCores;
    const uint32_t rBlk = totalMBlks - qBlk * numCores;

    if ASCEND_IS_AIC {
        const uint32_t cubeId = static_cast<uint32_t>(GetBlockIdx());
        if (zeroInputScale || cubeId >= numCores) { return; }
        SetAtomicNone();
        SetMaskNorm();
        SetLoadDataBoundary(0ULL);
        SetLoadDataPaddingValue(0ULL);
        set_nd_para(1ULL);
        PipeBarrier<PIPE_FIX>();

        const uint32_t blkStart = cubeId * qBlk + ((cubeId < rBlk) ? cubeId : rBlk);
        const uint32_t blkCnt = qBlk + ((cubeId < rBlk) ? 1U : 0U);
        const uint32_t rowBase = blkStart << 4U;
        const uint32_t sliceM = MinU32(blkCnt << 4U, M - rowBase);
        const uint32_t sliceM16 = Align16U32(sliceM);
        const uint32_t mFracs = sliceM16 >> 4U;
        const uint32_t kFracs = kPad >> 5U;

        const uint32_t panelPhase = cubeId % nPanels;
        const uint32_t lanePhase = (cubeId / nPanels) & 3U;
        const uint32_t waveBBytes = 128U * kPad;

        GlobalTensor<int8_t> aGm, bGm;
        GlobalTensor<int32_t> ringGm;
        aGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1));
        bGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2));
        ringGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace));

        LocalTensor<int8_t> l1A(TPosition::A1, 0U, 57344U);
        LocalTensor<int8_t> l0A(TPosition::A2, 0U, 57344U);
        LocalTensor<int8_t> l1BPanel[2] = {
            LocalTensor<int8_t>(TPosition::B1, 65536U, 131072U),
            LocalTensor<int8_t>(TPosition::B1, 196608U, 131072U)
        };
        LocalTensor<int8_t> l1BSingle(TPosition::B1, 327680U, 32768U);
        LocalTensor<int8_t> l0B[2] = {
            LocalTensor<int8_t>(TPosition::B2, 0U, 32768U),
            LocalTensor<int8_t>(TPosition::B2, 32768U, 32768U)
        };
        LocalTensor<int32_t> l0C(TPosition::CO1, 0U, 28672U);

        // Fire full M-slice A load and wave-0 single-128 B load immediately for fast AIV wake!
        DataCopy(l1A, aGm[static_cast<uint64_t>(rowBase) * K],
                 Nd2NzParams{1U, static_cast<uint16_t>(sliceM), static_cast<uint16_t>(K), 0U,
                             static_cast<uint16_t>(K), static_cast<uint16_t>(sliceM16), 1U, 0U});
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);

        const uint32_t firstCol128 = (panelPhase << 2U) | lanePhase;
        DataCopy(l1BSingle, bGm[firstCol128 * 128U],
                 Nd2NzParams{1U, static_cast<uint16_t>(K), 128U, 0U,
                             static_cast<uint16_t>(N), static_cast<uint16_t>(kPad), 1U, 0U});
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);

        // Pin entire M-slice A into L0A once while prefetching first two 512-col B panels
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
        const LoadData2dParams pLoadA{0U, static_cast<uint8_t>(kFracs), static_cast<uint16_t>(mFracs), 0U, 0U, false, 0U};
        for (uint32_t mi = 0U; mi < mFracs; ++mi) {
            LoadData(l0A[mi * (kFracs * 512U)], l1A[mi * 512U], pLoadA);
        }

        const Nd2NzParams pPanelB{1U, static_cast<uint16_t>(K), 512U, 0U,
                                  static_cast<uint16_t>(N), static_cast<uint16_t>(kPad), 1U, 0U};
        DataCopy(l1BPanel[0], bGm[(panelPhase << 2U) * 128U], pPanelB);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        if (nPanels > 1U) {
            const uint32_t p1 = (panelPhase + 1U < nPanels) ? (panelPhase + 1U) : 0U;
            DataCopy(l1BPanel[1], bGm[(p1 << 2U) * 128U], pPanelB);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
        }

        const uint64_t coreRingBase = static_cast<uint64_t>(cubeId) * RING_CORE_STRIDE;
        for (uint32_t w = 0U; w < totalColWaves; ++w) {
            const uint32_t l0Idx = w & 1U;
            const event_t evL0 = static_cast<event_t>(l0Idx);
            const uint32_t slotIdx = w & 3U;
            const uint32_t curN32 = (w < full128) ? 128U : remN32;
            const uint32_t dstStepK = (curN32 >> 4U) * 512U;
            const LoadData2dTransposeParams pTransB{0U, static_cast<uint8_t>(curN32 >> 5U),
                                                    static_cast<uint16_t>(kFracs), 1U, 0U, 0U};

            if (w == 0U) {
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                for (uint32_t ki = 0U; ki < kFracs; ++ki) {
                    LoadDataWithTranspose(l0B[0][ki * dstStepK], l1BSingle[ki * 1024U], pTransB);
                }
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                if (remN32 > 0U) {
                    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                    if (nPanels == 1U) {
                        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                        DataCopy(l1BSingle, bGm[full128 * 128U],
                                 Nd2NzParams{1U, static_cast<uint16_t>(K), static_cast<uint16_t>(remN), 0U,
                                             static_cast<uint16_t>(N), static_cast<uint16_t>(kPad), 1U, 0U});
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                    }
                }
            } else if (w < full128) {
                const uint32_t pIdx = w >> 2U;
                const uint32_t subIdx = w & 3U;
                const uint32_t pBuf = pIdx & 1U;
                const event_t evP = static_cast<event_t>(pBuf);
                if ((w == 1U) || (subIdx == 0U)) { WaitFlag<HardEvent::MTE2_MTE1>(evP); }
                if (w >= 2U) { WaitFlag<HardEvent::M_MTE1>(evL0); }
                const uint32_t laneOff = ((lanePhase + subIdx) & 3U) * waveBBytes;
                for (uint32_t ki = 0U; ki < kFracs; ++ki) {
                    LoadDataWithTranspose(l0B[l0Idx][ki * dstStepK], l1BPanel[pBuf][laneOff + ki * 1024U], pTransB);
                }
                SetFlag<HardEvent::MTE1_M>(evL0);
                if (subIdx == 3U) {
                    if (pIdx + 2U < nPanels) {
                        SetFlag<HardEvent::MTE1_MTE2>(evP);
                        WaitFlag<HardEvent::MTE1_MTE2>(evP);
                        uint32_t nextP = pIdx + 2U + panelPhase;
                        if (nextP >= nPanels) { nextP -= nPanels; }
                        DataCopy(l1BPanel[pBuf], bGm[(nextP << 2U) * 128U], pPanelB);
                        SetFlag<HardEvent::MTE2_MTE1>(evP);
                    } else if ((pIdx + 2U == nPanels) && (remN32 > 0U)) {
                        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                        DataCopy(l1BSingle, bGm[full128 * 128U],
                                 Nd2NzParams{1U, static_cast<uint16_t>(K), static_cast<uint16_t>(remN), 0U,
                                             static_cast<uint16_t>(N), static_cast<uint16_t>(kPad), 1U, 0U});
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                    }
                }
            } else {
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                if (w >= 2U) { WaitFlag<HardEvent::M_MTE1>(evL0); }
                for (uint32_t ki = 0U; ki < kFracs; ++ki) {
                    LoadDataWithTranspose(l0B[l0Idx][ki * dstStepK], l1BSingle[ki * 1024U], pTransB);
                }
                SetFlag<HardEvent::MTE1_M>(evL0);
            }

            WaitFlag<HardEvent::MTE1_M>(evL0);
            if (w > 0U) { WaitFlag<HardEvent::FIX_M>(EVENT_ID0); }
            MmadParams mp{static_cast<uint16_t>(sliceM16), static_cast<uint16_t>(curN32),
                          static_cast<uint16_t>(K), 0U, false, true};
            Mmad(l0C, l0A, l0B[l0Idx], mp);
            if ((sliceM16 >> 4U) * (curN32 >> 4U) < 10U) { PipeBarrier<PIPE_M>(); }
            if (w + 2U < totalColWaves) { SetFlag<HardEvent::M_MTE1>(evL0); }
            SetFlag<HardEvent::M_FIX>(EVENT_ID0);

            if (w >= 4U) { CrossCoreWaitFlag(FLAG_DONE_0); }
            WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
            copy_matrix_cc_to_gm(
                (__gm__ int32_t*)ringGm[coreRingBase + static_cast<uint64_t>(slotIdx) * RING_SLOT_ELEMS].GetPhyAddr(),
                (__cc__ int32_t*)l0C.GetPhyAddr(),
                0, static_cast<uint16_t>(curN32), static_cast<uint16_t>(sliceM),
                curN32, static_cast<uint16_t>(sliceM16), 0,
                QuantMode_t::NoQuant, 0, false, true);
            if (w + 1U < totalColWaves) { SetFlag<HardEvent::FIX_M>(EVENT_ID0); }
            CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_READY_0);
        }

        const uint32_t drainCnt = (totalColWaves < 4U) ? totalColWaves : 4U;
        for (uint32_t d = 0U; d < drainCnt; ++d) {
            CrossCoreWaitFlag(FLAG_DONE_0);
        }
        PipeBarrier<PIPE_ALL>();
        return;
    }

    if ASCEND_IS_AIV {
        const uint32_t worker = static_cast<uint32_t>(GetBlockIdx());
        if (worker >= numWorkers) { return; }
        SetMaskNorm();
        QmmSetAllLanesMask();

        const uint32_t cubeId = worker >> 1U;
        const uint32_t subId = worker & 1U;
        const uint32_t blkStart = cubeId * qBlk + ((cubeId < rBlk) ? cubeId : rBlk);
        const uint32_t blkCnt = qBlk + ((cubeId < rBlk) ? 1U : 0U);
        const uint32_t rowBase = blkStart << 4U;
        const uint32_t sliceM = MinU32(blkCnt << 4U, M - rowBase);
        const uint32_t halfM = Align16U32(sliceM) >> 1U;
        const uint32_t myLocalRow = subId ? halfM : 0U;
        const uint32_t myGlobalRow = rowBase + myLocalRow;
        const uint32_t myRows = subId ? (sliceM - halfM) : halfM;
        const uint32_t waveElems = myRows * 128U;

        const uint32_t panelPhase = cubeId % nPanels;
        const uint32_t lanePhase = (cubeId / nPanels) & 3U;
        uint32_t colOrder[16];
        for (uint32_t s = 0U; s < full128; ++s) {
            uint32_t p = (s >> 2U) + panelPhase;
            if (p >= nPanels) { p -= nPanels; }
            colOrder[s] = (p << 2U) | ((lanePhase + (s & 3U)) & 3U);
        }

        GlobalTensor<int32_t> ringGm;
        GlobalTensor<half> spillGm;
        GlobalTensor<half> maximaGm;
        GlobalTensor<int8_t> yGm;
        ringGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace));
        spillGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(workspace + spillOff));
        maximaGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(workspace + maximaOff));
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(yAddr));

        const uint64_t coreRingBase = static_cast<uint64_t>(cubeId) * RING_CORE_STRIDE;
        const uint64_t mySpillBase = static_cast<uint64_t>(worker) *
            (static_cast<uint64_t>(spillWaves) * SPILL_WAVE_CAP + 256ULL);

        constexpr uint32_t TAIL_CHUNK = 3328U;
        constexpr uint32_t UB_REDUCE_TMP = 68608U;
        constexpr uint32_t UB_TAIL_BASE = 74752U;
        LocalTensor<half> uUbTail(TPosition::VECCALC, UB_TAIL_BASE, 60928U);
        const uint32_t tailColsPad = nPad - spillWaves * 128U;
        const uint32_t totalTailElems = myRows * tailColsPad;
        const uint32_t firstCastQ = MinU32(4096U, (totalTailElems + 127U) & ~127U);

        float globalMax = 0.0f;
        bool p2PreCastValid = false;

        if (!zeroInputScale) {
            const float merged = __builtin_bit_cast(float, s1Raw) * __builtin_bit_cast(float, s2Raw);
            constexpr uint32_t SP_ROWS = 52U;
            constexpr uint32_t SP_ELEMS = 6656U;
            const uint32_t nSpChunks = (myRows <= SP_ROWS) ? 1U : ((myRows <= 2U * SP_ROWS) ? 2U : 3U);
            const uint32_t firstSpRows = MinU32(SP_ROWS, myRows);

            LocalTensor<int32_t> iSpill[2] = {
                LocalTensor<int32_t>(TPosition::VECCALC, 256U, SP_ELEMS),
                LocalTensor<int32_t>(TPosition::VECCALC, 27136U, SP_ELEMS)
            };
            LocalTensor<float> fSp(TPosition::VECCALC, 54016U, SP_ELEMS);
            LocalTensor<float> gSp(TPosition::VECCALC, 80896U, SP_ELEMS);
            LocalTensor<half> negHSp(TPosition::VECCALC, 107776U, SP_ELEMS);
            LocalTensor<half> accSp(TPosition::VECCALC, 121344U, SP_ELEMS);
            LocalTensor<float> negOneSp(TPosition::VECCALC, 134656U, 64U);
            LocalTensor<half> uWaveBuf[2] = {
                LocalTensor<half>(TPosition::VECCALC, 136704U, SPILL_WAVE_CAP),
                LocalTensor<half>(TPosition::VECCALC, 166400U, SPILL_WAVE_CAP)
            };
            LocalTensor<half> hPreSp = gSp.ReinterpretCast<half>();
            LocalTensor<half> hPostSp = fSp.ReinterpretCast<half>();

            // -1.0f in negOneSp -> +SiLU(h) >= -0.2785 -> ZERO vabs in Pass 1!!
            Duplicate<float, false>(negOneSp, -1.0f, 64, 1, 1, 8);
            Duplicate<half, false>(accSp, static_cast<half>(0.0f), 128, static_cast<uint8_t>(SP_ELEMS >> 7U), 1, 8);
            PipeBarrier<PIPE_V>();

            SetFlag<HardEvent::V_MTE2>(0);
            SetFlag<HardEvent::V_MTE2>(1);
            SetFlag<HardEvent::MTE3_V>(0);
            SetFlag<HardEvent::MTE3_V>(1);
            uint32_t rdSlot = 0U;

            {
                CrossCoreWaitFlag(FLAG_READY_0);
                WaitFlag<HardEvent::V_MTE2>(0);
                DataCopy(iSpill[0], ringGm[coreRingBase + static_cast<uint64_t>(myLocalRow) * 128ULL], firstSpRows * 128U);
                SetFlag<HardEvent::MTE2_V>(0);
                if (nSpChunks == 1U) { CrossCoreSetFlag<0x2, PIPE_MTE2>(FLAG_DONE_0); }
            }

            // Phase 1A: spilled waves (stored in 16-row strips to per-AIV GM buffer)
            for (uint32_t w = 0U; w < spillWaves; ++w) {
                const uint32_t wPing = w & 1U;
                const uint64_t waveRingBase = coreRingBase +
                    static_cast<uint64_t>(w & 3U) * RING_SLOT_ELEMS +
                    static_cast<uint64_t>(myLocalRow) * 128ULL;

                for (uint32_t cid = 0U; cid < nSpChunks; ++cid) {
                    const uint32_t rOff = cid * SP_ROWS;
                    const uint32_t bRows = MinU32(SP_ROWS, myRows - rOff);
                    const uint32_t cnt = bRows * 128U;
                    const uint32_t nxtSlot = rdSlot ^ 1U;

                    if (cid + 1U < nSpChunks) {
                        const uint32_t nxtOff = (cid + 1U) * SP_ROWS;
                        const uint32_t nxtRows = MinU32(SP_ROWS, myRows - nxtOff);
                        WaitFlag<HardEvent::V_MTE2>(nxtSlot);
                        DataCopy(iSpill[nxtSlot], ringGm[waveRingBase + static_cast<uint64_t>(nxtOff) * 128ULL], nxtRows * 128U);
                        SetFlag<HardEvent::MTE2_V>(nxtSlot);
                        if (cid + 2U == nSpChunks) { CrossCoreSetFlag<0x2, PIPE_MTE2>(FLAG_DONE_0); }
                    } else if ((w >= 1U || cid > 0U) && (w + 1U < spillWaves)) {
                        const uint64_t nxtBase = coreRingBase +
                            static_cast<uint64_t>((w + 1U) & 3U) * RING_SLOT_ELEMS +
                            static_cast<uint64_t>(myLocalRow) * 128ULL;
                        CrossCoreWaitFlag(FLAG_READY_0);
                        WaitFlag<HardEvent::V_MTE2>(nxtSlot);
                        DataCopy(iSpill[nxtSlot], ringGm[nxtBase], firstSpRows * 128U);
                        SetFlag<HardEvent::MTE2_V>(nxtSlot);
                        if (nSpChunks == 1U) { CrossCoreSetFlag<0x2, PIPE_MTE2>(FLAG_DONE_0); }
                    }

                    WaitFlag<HardEvent::MTE2_V>(rdSlot);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
                    vconv_s322f32(reinterpret_cast<__ubuf__ float*>(fSp.GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ int32_t*>(iSpill[rdSlot].GetPhyAddr()),
                                  static_cast<uint8_t>(cnt >> 6U), 1U, 1U, 8U, 8U);
#else
                    Cast(fSp, iSpill[rdSlot], RoundMode::CAST_NONE, cnt);
#endif
                    SetFlag<HardEvent::V_MTE2>(rdSlot);
                    QmmVecFenceIfShort(cnt);

                    if (cid == 0U) { WaitFlag<HardEvent::MTE3_V>(wPing); }
                    LocalTensor<half> dstU = uWaveBuf[wPing][rOff * 128U];
                    QmmActivatePosSiLUOop(fSp, gSp, negHSp, hPreSp, hPostSp, negOneSp, dstU, merged, cnt);
                    if (cid + 1U == nSpChunks) { SetFlag<HardEvent::V_MTE3>(wPing); }

                    if (w == 0U && cid == 0U && (nSpChunks == 1U) && (w + 1U < spillWaves)) {
                        const uint64_t nxtBase = coreRingBase + RING_SLOT_ELEMS +
                            static_cast<uint64_t>(myLocalRow) * 128ULL;
                        CrossCoreWaitFlag(FLAG_READY_0);
                        WaitFlag<HardEvent::V_MTE2>(nxtSlot);
                        DataCopy(iSpill[nxtSlot], ringGm[nxtBase], firstSpRows * 128U);
                        SetFlag<HardEvent::MTE2_V>(nxtSlot);
                        CrossCoreSetFlag<0x2, PIPE_MTE2>(FLAG_DONE_0);
                    }

                    // ZERO vabs! Direct vmax on +SiLU(h)!
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
                    vmax(reinterpret_cast<__ubuf__ half*>(accSp.GetPhyAddr()),
                         reinterpret_cast<__ubuf__ half*>(accSp.GetPhyAddr()),
                         reinterpret_cast<__ubuf__ half*>(dstU.GetPhyAddr()),
                         static_cast<uint8_t>(cnt >> 7U), 1U, 1U, 1U, 8U, 8U, 8U);
#else
                    Max(accSp, accSp, dstU, cnt);
#endif
                    rdSlot = nxtSlot;
                }

                WaitFlag<HardEvent::V_MTE3>(wPing);
                const uint16_t fullStrips = static_cast<uint16_t>(myRows >> 4U);
                const uint32_t tailRows = myRows & 15U;
                if (fullStrips > 0U) {
                    DataCopy(spillGm[mySpillBase + static_cast<uint64_t>(w) * 2048ULL], uWaveBuf[wPing],
                             {fullStrips, 128U, 0U, static_cast<uint16_t>((spillWaves - 1U) * 128U)});
                }
                if (tailRows > 0U) {
                    DataCopy(spillGm[mySpillBase + static_cast<uint64_t>(fullStrips) * (2048ULL * spillWaves) +
                                     static_cast<uint64_t>(w) * tailRows * 128ULL],
                             uWaveBuf[wPing][static_cast<uint32_t>(fullStrips) * 2048U], tailRows * 128U);
                }
                SetFlag<HardEvent::MTE3_V>(wPing);
            }

            WaitFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(1);
            PipeBarrier<PIPE_V>();

            // Phase 1B: UB-resident tail waves (no GM spill!)
            LocalTensor<int32_t> iTail[2] = {
                LocalTensor<int32_t>(TPosition::VECCALC, 256U, TAIL_CHUNK),
                LocalTensor<int32_t>(TPosition::VECCALC, 13568U, TAIL_CHUNK)
            };
            LocalTensor<float> fTl(TPosition::VECCALC, 27136U, TAIL_CHUNK);
            LocalTensor<float> gTl(TPosition::VECCALC, 40704U, TAIL_CHUNK);
            LocalTensor<half> negHTl(TPosition::VECCALC, 54016U, TAIL_CHUNK);
            LocalTensor<half> hPreTl = gTl.ReinterpretCast<half>();
            LocalTensor<half> hPostTl = fTl.ReinterpretCast<half>();
            LocalTensor<half> accTl(TPosition::VECCALC, 60928U, TAIL_CHUNK);
            LocalTensor<float> negOneTl(TPosition::VECCALC, 67840U, 64U);
            LocalTensor<half> redTmpH(TPosition::VECCALC, UB_REDUCE_TMP, 256U);

            Max<half, false>(accTl, accSp[0], accSp[3328], 128, 26, {1, 1, 1, 8, 8, 8});
            Duplicate<float, false>(negOneTl, -1.0f, 64, 1, 1, 8);
            PipeBarrier<PIPE_V>();

            SetFlag<HardEvent::V_MTE2>(0);
            SetFlag<HardEvent::V_MTE2>(1);
            rdSlot = 0U;

            const uint32_t fullRpc = TAIL_CHUNK / 128U;
            const uint32_t remRpc = remN32 ? ((TAIL_CHUNK / remN32) & ~3U) : fullRpc;
            {
                const uint32_t cN0 = (spillWaves < full128) ? 128U : remN32;
                const uint32_t rpc0 = (spillWaves < full128) ? fullRpc : remRpc;
                const uint32_t fr0 = MinU32(rpc0, myRows);
                const uint64_t sb0 = coreRingBase +
                    static_cast<uint64_t>(spillWaves & 3U) * RING_SLOT_ELEMS +
                    static_cast<uint64_t>(myLocalRow) * cN0;
                CrossCoreWaitFlag(FLAG_READY_0);
                WaitFlag<HardEvent::V_MTE2>(0);
                DataCopy(iTail[0], ringGm[sb0], fr0 * cN0);
                SetFlag<HardEvent::MTE2_V>(0);
                if (myRows <= rpc0) { CrossCoreSetFlag<0x2, PIPE_MTE2>(FLAG_DONE_0); }
            }
            WaitFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(1);

            const uint32_t fullNCh = (myRows + fullRpc - 1U) / fullRpc;
            const uint32_t remNCh = (myRows + remRpc - 1U) / remRpc;
            uint32_t uWriteCursor = 0U;
            for (uint32_t w = spillWaves; w < totalColWaves; ++w) {
                const uint32_t curN32 = (w < full128) ? 128U : remN32;
                const uint32_t rpc = (w < full128) ? fullRpc : remRpc;
                const uint32_t nCh = (w < full128) ? fullNCh : remNCh;
                const uint32_t waveUBase = uWriteCursor;
                uWriteCursor += myRows * curN32;
                const uint64_t waveRingBase = coreRingBase +
                    static_cast<uint64_t>(w & 3U) * RING_SLOT_ELEMS +
                    static_cast<uint64_t>(myLocalRow) * curN32;

                for (uint32_t cid = 0U; cid < nCh; ++cid) {
                    const uint32_t rOff = cid * rpc;
                    const uint32_t bRows = MinU32(rpc, myRows - rOff);
                    const uint32_t cnt = bRows * curN32;
                    const uint32_t cnt128 = (cnt + 127U) & ~127U;
                    const uint32_t nxtSlot = rdSlot ^ 1U;

                    if (cid + 1U < nCh) {
                        const uint32_t nxtOff = (cid + 1U) * rpc;
                        const uint32_t nxtRows = MinU32(rpc, myRows - nxtOff);
                        WaitFlag<HardEvent::V_MTE2>(nxtSlot);
                        DataCopy(iTail[nxtSlot], ringGm[waveRingBase + static_cast<uint64_t>(nxtOff) * curN32], nxtRows * curN32);
                        SetFlag<HardEvent::MTE2_V>(nxtSlot);
                        if (cid + 2U == nCh) { CrossCoreSetFlag<0x2, PIPE_MTE2>(FLAG_DONE_0); }
                    } else if (w + 1U < totalColWaves) {
                        const uint32_t nxtN32 = ((w + 1U) < full128) ? 128U : remN32;
                        const uint32_t nxtRpc = ((w + 1U) < full128) ? fullRpc : remRpc;
                        const uint32_t nxtRows = MinU32(nxtRpc, myRows);
                        const uint64_t nxtBase = coreRingBase +
                            static_cast<uint64_t>((w + 1U) & 3U) * RING_SLOT_ELEMS +
                            static_cast<uint64_t>(myLocalRow) * nxtN32;
                        CrossCoreWaitFlag(FLAG_READY_0);
                        WaitFlag<HardEvent::V_MTE2>(nxtSlot);
                        DataCopy(iTail[nxtSlot], ringGm[nxtBase], nxtRows * nxtN32);
                        SetFlag<HardEvent::MTE2_V>(nxtSlot);
                        if (myRows <= nxtRpc) { CrossCoreSetFlag<0x2, PIPE_MTE2>(FLAG_DONE_0); }
                    }

                    WaitFlag<HardEvent::MTE2_V>(rdSlot);
                    if (cnt128 > cnt) {
                        Duplicate(iTail[rdSlot][cnt], 0, cnt128 - cnt);
                        PipeBarrier<PIPE_V>();
                        QmmSetAllLanesMask();
                    }
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
                    vconv_s322f32(reinterpret_cast<__ubuf__ float*>(fTl.GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ int32_t*>(iTail[rdSlot].GetPhyAddr()),
                                  static_cast<uint8_t>(cnt128 >> 6U), 1U, 1U, 8U, 8U);
#else
                    Cast(fTl, iTail[rdSlot], RoundMode::CAST_NONE, cnt128);
#endif
                    SetFlag<HardEvent::V_MTE2>(rdSlot);
                    QmmVecFenceIfShort(cnt128);

                    LocalTensor<half> dstU = uUbTail[waveUBase + rOff * curN32];
                    QmmActivatePosSiLUOop(fTl, gTl, negHTl, hPreTl, hPostTl, negOneTl, dstU, merged, cnt128);

                    // ZERO vabs! Direct vmax on +SiLU(h)!
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
                    vmax(reinterpret_cast<__ubuf__ half*>(accTl.GetPhyAddr()),
                         reinterpret_cast<__ubuf__ half*>(accTl.GetPhyAddr()),
                         reinterpret_cast<__ubuf__ half*>(dstU.GetPhyAddr()),
                         static_cast<uint8_t>(cnt128 >> 7U), 1U, 1U, 1U, 8U, 8U, 8U);
#else
                    Max(accTl, accTl, dstU, cnt128);
#endif
                    rdSlot = nxtSlot;
                }
            }
            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(1);

            // Reduce local max across 26x128=3328 halves, sync across all AIVs overlapped with 1st tail F16->F32 cast!
            WholeReduceMax<half>(redTmpH, accTl, 128, 26, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            PipeBarrier<PIPE_V>();
            uint64_t m26[2] = {(1ULL << 26U) - 1ULL, 0ULL};
            WholeReduceMax<half>(redTmpH, redTmpH, m26, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            DataCopyPad(maximaGm[worker], redTmpH, {1U, sizeof(half), 0U, 0U, 0U});
            CrossCoreSetFlag<0x0, PIPE_MTE3>(14);

            // Overlap first 4096-elem Pass-2 F16->F32 cast while SyncAll completes!
            LocalTensor<float> qPreF32(TPosition::VECCALC, 16640U, 4096U);
            if (firstCastQ > 0U) {
                QmmSetAllLanesMask();
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
                vconv_f162f32(reinterpret_cast<__ubuf__ float*>(qPreF32.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ half*>(uUbTail.GetPhyAddr()),
                              static_cast<uint8_t>(firstCastQ >> 6U), 1U, 1U, 8U, 4U);
#else
                Cast(qPreF32, uUbTail, RoundMode::CAST_NONE, firstCastQ);
#endif
                p2PreCastValid = true;
            }
            CrossCoreWaitFlag(14);

            LocalTensor<half> allMaxH = iTail[0].ReinterpretCast<half>();
            DataCopy(allMaxH, maximaGm, Align16U32(numWorkers));
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
            WholeReduceMax<half>(redTmpH, allMaxH, numWorkers, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            SetFlag<HardEvent::V_S>(0);
            WaitFlag<HardEvent::V_S>(0);
            globalMax = static_cast<float>(redTmpH.GetValue(0));

            // Rare exact cold-neg fallback (<0.001% inputs where max(SiLU) < 0.2786): scan abs(u) across tail + spill!
            if (__builtin_expect(globalMax < SILU_ABS_THRESHOLD, 0)) {
                p2PreCastValid = false;
                QmmSetAllLanesMask();
                LocalTensor<half> coldAcc(TPosition::VECCALC, 16640U, 4096U);
                LocalTensor<half> coldAbs(TPosition::VECCALC, 24832U, 4096U);
                LocalTensor<half> coldRd(TPosition::VECCALC, 33024U, 2048U);
                Duplicate<half, false>(coldAcc, static_cast<half>(0.0f), 128, 32, 1, 8);
                PipeBarrier<PIPE_V>();
                for (uint32_t off = 0U; off < totalTailElems; off += 4096U) {
                    const uint32_t c128 = (MinU32(4096U, totalTailElems - off) + 127U) & ~127U;
                    const uint8_t r128 = static_cast<uint8_t>(c128 >> 7U);
                    Abs<half, false>(coldAbs, uUbTail[off], 128, r128, {1, 1, 8, 8});
                    PipeBarrier<PIPE_V>();
                    Max<half, false>(coldAcc, coldAcc, coldAbs, 128, r128, {1, 1, 1, 8, 8, 8});
                    PipeBarrier<PIPE_V>();
                }
                const uint32_t nStripsC = (myRows + 15U) >> 4U;
                for (uint32_t st = 0U; st < nStripsC; ++st) {
                    const uint32_t bRows = MinU32(16U, myRows - st * 16U);
                    const uint32_t cElems = bRows * 128U;
                    const uint8_t r128 = static_cast<uint8_t>(cElems >> 7U);
                    const uint64_t stBase = mySpillBase + static_cast<uint64_t>(st) * (2048ULL * spillWaves);
                    for (uint32_t w = 0U; w < spillWaves; ++w) {
                        DataCopy(coldRd, spillGm[stBase + static_cast<uint64_t>(w) * cElems], cElems);
                        SetFlag<HardEvent::MTE2_V>(0);
                        WaitFlag<HardEvent::MTE2_V>(0);
                        Abs<half, false>(coldAbs, coldRd, 128, r128, {1, 1, 8, 8});
                        SetFlag<HardEvent::V_MTE2>(0);
                        PipeBarrier<PIPE_V>();
                        Max<half, false>(coldAcc, coldAcc, coldAbs, 128, r128, {1, 1, 1, 8, 8, 8});
                        PipeBarrier<PIPE_V>();
                        WaitFlag<HardEvent::V_MTE2>(0);
                    }
                }
                WholeReduceMax<half>(redTmpH, coldAcc, 128, 32, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                PipeBarrier<PIPE_V>();
                uint64_t m32[2] = {0xFFFFFFFFULL, 0ULL};
                WholeReduceMax<half>(redTmpH, redTmpH, m32, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                DataCopyPad(maximaGm[worker], redTmpH, {1U, sizeof(half), 0U, 0U, 0U});
                CrossCoreSetFlag<0x0, PIPE_MTE3>(14);
                CrossCoreWaitFlag(14);
                DataCopy(allMaxH, maximaGm, Align16U32(numWorkers));
                SetFlag<HardEvent::MTE2_V>(0);
                WaitFlag<HardEvent::MTE2_V>(0);
                WholeReduceMax<half>(redTmpH, allMaxH, numWorkers, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                SetFlag<HardEvent::V_S>(0);
                WaitFlag<HardEvent::V_S>(0);
                globalMax = static_cast<float>(redTmpH.GetValue(0));
            }
        }

        const float scale = (globalMax > 0.0f) ? (globalMax / 127.0f) : 1.0f;
        float invScale = 1.0f;
        const bool useMuls = (globalMax > 0.0f) && TryExactInvScale(globalMax, scale, invScale);
        if (worker == 0U) { StoreScaleBypass(scaleAddr, scale); }

        if (zeroInputScale || globalMax == 0.0f) {
            const uint64_t total = static_cast<uint64_t>(M) * N;
            const uint64_t chunk = (total + numWorkers - 1ULL) / numWorkers;
            const uint64_t myStart = static_cast<uint64_t>(worker) * chunk;
            const uint64_t myEnd = (myStart + chunk < total) ? (myStart + chunk) : total;
            if (myStart < myEnd) {
                LocalTensor<int32_t> z32(TPosition::VECCALC, 0U, 1024U);
                LocalTensor<int8_t> z8(TPosition::VECCALC, 0U, 4096U);
                QmmSetAllLanesMask();
                Duplicate<int32_t, false>(z32, 0, 64, 16, 1, 8);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                for (uint64_t pos = myStart; pos < myEnd; pos += 4096ULL) {
                    const uint32_t cnt = (myEnd - pos > 4096ULL) ? 4096U : static_cast<uint32_t>(myEnd - pos);
                    DataCopyPad(yGm[pos], z8, {1U, cnt, 0U, 0U, 0U});
                }
                SetFlag<HardEvent::MTE3_S>(0);
                WaitFlag<HardEvent::MTE3_S>(0);
            }
            if (worker == 0U) { FenceScaleBypass(); }
            PipeBarrier<PIPE_ALL>();
            return;
        }

        // Pass 2A: Quantize UB-resident tail in-place using disjoint qH (49920) + zero barrier on 4096 chunks!
        constexpr uint32_t STRIP_ROWS = 16U;
        constexpr uint32_t PAIR_ELEMS = 4096U;
        bool preloadedStrip0 = false;
        {
            QmmSetAllLanesMask();
            LocalTensor<float> qDenom(TPosition::VECCALC, 0U, 64U);
            LocalTensor<float> qF32(TPosition::VECCALC, 16640U, 4096U);
            LocalTensor<float> qOutF32(TPosition::VECCALC, 33280U, 4096U);
            LocalTensor<half> qH(TPosition::VECCALC, 49920U, 4096U);
            LocalTensor<int8_t> uTailI8(TPosition::VECCALC, UB_TAIL_BASE, 60928U);
            LocalTensor<half> uRd0(TPosition::VECCALC, 135936U, PAIR_ELEMS);
            const uint32_t bRows0 = MinU32(STRIP_ROWS, myRows);
            if (!useMuls) {
                Duplicate<float, false>(qDenom, scale, 64, 1, 1, 8);
                PipeBarrier<PIPE_V>();
            }
            for (uint32_t done = 0U; done < totalTailElems; done += 4096U) {
                if (!preloadedStrip0 && done >= 36864U) {
                    SetFlag<HardEvent::V_MTE2>(0);
                    WaitFlag<HardEvent::V_MTE2>(0);
                    DataCopy(uRd0, spillGm[mySpillBase], bRows0 * 256U);
                    SetFlag<HardEvent::MTE2_V>(0);
                    preloadedStrip0 = true;
                }
                const uint32_t cnt128 = (MinU32(4096U, totalTailElems - done) + 127U) & ~127U;
                QmmQuantizePosBatch(uUbTail[done], uTailI8[done], cnt128, qF32, qOutF32, qH, qDenom,
                                    useMuls, invScale, p2PreCastValid && (done == 0U), false, EVENT_ID0, false);
            }
            PipeBarrier<PIPE_V>();
        }

        // Pass 2B: Assemble 16-row full-width strips in double-buffered yStrip[2] and emit contiguous DataCopyPad!
        {
            constexpr uint32_t STRIP_BYTES = STRIP_ROWS * 2080U;
            const uint8_t dstBlkStride = static_cast<uint8_t>(nPad >> 5U);
            const uint32_t nFullTail = full128 - spillWaves;
            const uint32_t nStrips = (myRows + STRIP_ROWS - 1U) / STRIP_ROWS;

            LocalTensor<int8_t> yStrip[2] = {
                LocalTensor<int8_t>(TPosition::VECCALC, 0U, STRIP_BYTES),
                LocalTensor<int8_t>(TPosition::VECCALC, 33280U, STRIP_BYTES)
            };
            LocalTensor<int16_t> uTail16(TPosition::VECCALC, UB_TAIL_BASE, 30464U);
            LocalTensor<half> uRd[2] = {
                LocalTensor<half>(TPosition::VECCALC, 135936U, PAIR_ELEMS),
                LocalTensor<half>(TPosition::VECCALC, 144128U, PAIR_ELEMS)
            };
            LocalTensor<float> fP2(TPosition::VECCALC, 152576U, PAIR_ELEMS);
            LocalTensor<float> gP2(TPosition::VECCALC, 169216U, PAIR_ELEMS);
            LocalTensor<half> hP2(TPosition::VECCALC, 186368U, PAIR_ELEMS);
            LocalTensor<float> scP2(TPosition::VECCALC, 194560U, 64U);

            if (!useMuls) {
                QmmSetAllLanesMask();
                Duplicate<float, false>(scP2, scale, 64, 1, 1, 8);
                PipeBarrier<PIPE_V>();
            }
            if (!preloadedStrip0) { SetFlag<HardEvent::V_MTE2>(0); }
            SetFlag<HardEvent::V_MTE2>(1);
            SetFlag<HardEvent::MTE3_V>(0);
            SetFlag<HardEvent::MTE3_V>(1);
            uint32_t rdPing = 0U;

            if (!preloadedStrip0) {
                const uint32_t bRows0 = MinU32(STRIP_ROWS, myRows);
                WaitFlag<HardEvent::V_MTE2>(0);
                DataCopy(uRd[0], spillGm[mySpillBase], bRows0 * 256U);
                SetFlag<HardEvent::MTE2_V>(0);
            }

            for (uint32_t st = 0U; st < nStrips; ++st) {
                const uint32_t yPing = st & 1U;
                const uint32_t r0 = st * STRIP_ROWS;
                const uint32_t bRows = MinU32(STRIP_ROWS, myRows - r0);
                const uint32_t wCnt = bRows * 128U;
                const uint32_t pairCnt = wCnt << 1U;
                const uint64_t stripSpillBase = mySpillBase + static_cast<uint64_t>(st) * (2048ULL * spillWaves);

                WaitFlag<HardEvent::MTE3_V>(yPing);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
                {
                    __ubuf__ int16_t* dst16 = reinterpret_cast<__ubuf__ int16_t*>(yStrip[yPing].GetPhyAddr());
                    __ubuf__ int16_t* src16 = reinterpret_cast<__ubuf__ int16_t*>(uTail16.GetPhyAddr());
                    set_vector_mask(0ULL, ~0ULL);
                    for (uint32_t tw = 0U; tw < nFullTail; ++tw) {
                        const uint32_t sOff = (tw * waveElems + r0 * 128U) >> 1U;
                        const uint32_t dOff = colOrder[spillWaves + tw] << 6U;
                        vor(dst16 + dOff, src16 + sOff, src16 + sOff,
                            static_cast<uint8_t>(bRows), 1U, 1U, 1U, dstBlkStride, 4U, 4U);
                    }
                    if (remN32 > 0U) {
                        const uint32_t sOff = (nFullTail * waveElems + r0 * remN32) >> 1U;
                        const uint32_t dOff = full128 << 6U;
                        const uint64_t mLo = (remN32 == 128U) ? ~0ULL : ((1ULL << (remN32 >> 1U)) - 1ULL);
                        const uint8_t srcBlkStride = static_cast<uint8_t>(remN32 >> 5U);
                        set_vector_mask(0ULL, mLo);
                        vor(dst16 + dOff, src16 + sOff, src16 + sOff,
                            static_cast<uint8_t>(bRows), 1U, 1U, 1U, dstBlkStride, srcBlkStride, srcBlkStride);
                    }
                    QmmSetAllLanesMask();
                }
#else
                {
                    auto dst16 = yStrip[yPing].ReinterpretCast<int16_t>();
                    for (uint32_t tw = 0U; tw < nFullTail; ++tw) {
                        const uint32_t sOff = (tw * waveElems + r0 * 128U) >> 1U;
                        const uint32_t dOff = colOrder[spillWaves + tw] << 6U;
                        Or<int16_t, false>(dst16[dOff], uTail16[sOff], uTail16[sOff], 64,
                                           static_cast<uint8_t>(bRows), BinaryRepeatParams{1, 1, 1, dstBlkStride, 4, 4});
                    }
                    if (remN32 > 0U) {
                        const uint32_t sOff = (nFullTail * waveElems + r0 * remN32) >> 1U;
                        const uint32_t dOff = full128 << 6U;
                        const uint8_t srcBlkStride = static_cast<uint8_t>(remN32 >> 5U);
                        Or(dst16[dOff], uTail16[sOff], uTail16[sOff], static_cast<int32_t>(remN32 >> 1U),
                           static_cast<uint8_t>(bRows), BinaryRepeatParams{1, 1, 1, dstBlkStride, srcBlkStride, srcBlkStride});
                        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                    }
                    PipeBarrier<PIPE_V>();
                }
#endif

                for (uint32_t pr = 0U; pr < (spillWaves >> 1U); ++pr) {
                    const uint32_t nxtPing = rdPing ^ 1U;
                    if (pr + 1U < (spillWaves >> 1U)) {
                        WaitFlag<HardEvent::V_MTE2>(nxtPing);
                        DataCopy(uRd[nxtPing], spillGm[stripSpillBase + static_cast<uint64_t>(pr + 1U) * pairCnt], pairCnt);
                        SetFlag<HardEvent::MTE2_V>(nxtPing);
                    } else if (st + 1U < nStrips) {
                        const uint32_t nxtRows = MinU32(STRIP_ROWS, myRows - (st + 1U) * STRIP_ROWS);
                        const uint64_t nxtBase = mySpillBase + static_cast<uint64_t>(st + 1U) * (2048ULL * spillWaves);
                        WaitFlag<HardEvent::V_MTE2>(nxtPing);
                        DataCopy(uRd[nxtPing], spillGm[nxtBase], nxtRows * 256U);
                        SetFlag<HardEvent::MTE2_V>(nxtPing);
                    }

                    WaitFlag<HardEvent::MTE2_V>(rdPing);
                    const uint32_t colA = colOrder[pr << 1U];
                    const uint32_t colB = colOrder[(pr << 1U) + 1U];
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
                    {
                        const uint8_t rep64 = static_cast<uint8_t>(pairCnt >> 6U);
                        __ubuf__ half* uPtr = reinterpret_cast<__ubuf__ half*>(uRd[rdPing].GetPhyAddr());
                        __ubuf__ float* fPtr = reinterpret_cast<__ubuf__ float*>(fP2.GetPhyAddr());
                        __ubuf__ float* gPtr = reinterpret_cast<__ubuf__ float*>(gP2.GetPhyAddr());
                        __ubuf__ half* hPtr = reinterpret_cast<__ubuf__ half*>(hP2.GetPhyAddr());
                        vconv_f162f32(fPtr, uPtr, rep64, 1U, 1U, 8U, 4U);
                        SetFlag<HardEvent::V_MTE2>(rdPing);
                        QmmVecFenceIfShort(pairCnt);
                        if (useMuls) {
                            vmuls(gPtr, fPtr, static_cast<float>(invScale), rep64, 1U, 1U, 8U, 8U);
                            QmmVecFenceIfShort(pairCnt);
                        } else {
                            vdiv(gPtr, fPtr, reinterpret_cast<__ubuf__ float*>(scP2.GetPhyAddr()),
                                 rep64, 1U, 1U, 0U, 8U, 8U, 0U);
                            PipeBarrier<PIPE_V>();
                        }
                        vconv_f322f16o(hPtr, gPtr, rep64, 1U, 1U, 4U, 8U);
                        QmmVecFenceIfShort(pairCnt);
                        vconv_f162s8r(reinterpret_cast<__ubuf__ int8_t*>(yStrip[yPing][colA * 128U].GetPhyAddr()),
                                      hPtr, static_cast<uint8_t>(bRows), 1U, 1U, dstBlkStride, 8U);
                        vconv_f162s8r(reinterpret_cast<__ubuf__ int8_t*>(yStrip[yPing][colB * 128U].GetPhyAddr()),
                                      hPtr + wCnt, static_cast<uint8_t>(bRows), 1U, 1U, dstBlkStride, 8U);
                    }
#else
                    {
                        Cast(fP2, uRd[rdPing], RoundMode::CAST_NONE, pairCnt);
                        PipeBarrier<PIPE_V>();
                        SetFlag<HardEvent::V_MTE2>(rdPing);
                        if (useMuls) {
                            Muls(gP2, fP2, invScale, pairCnt);
                        } else {
                            Div<float, false>(gP2, fP2, scP2, 64, static_cast<uint8_t>(pairCnt >> 6U),
                                              BinaryRepeatParams{1, 1, 0, 8, 8, 0});
                        }
                        PipeBarrier<PIPE_V>();
                        Cast(hP2, gP2, RoundMode::CAST_ODD, pairCnt);
                        PipeBarrier<PIPE_V>();
                        Cast<int8_t, half, false>(yStrip[yPing][colA * 128U], hP2, RoundMode::CAST_RINT, 128,
                                                  static_cast<uint8_t>(bRows), UnaryRepeatParams{1, 1, dstBlkStride, 8});
                        Cast<int8_t, half, false>(yStrip[yPing][colB * 128U], hP2[wCnt], RoundMode::CAST_RINT, 128,
                                                  static_cast<uint8_t>(bRows), UnaryRepeatParams{1, 1, dstBlkStride, 8});
                        PipeBarrier<PIPE_V>();
                    }
#endif
                    rdPing ^= 1U;
                }

                SetFlag<HardEvent::V_MTE3>(yPing);
                WaitFlag<HardEvent::V_MTE3>(yPing);
                DataCopyPad(yGm[static_cast<uint64_t>(myGlobalRow + r0) * N], yStrip[yPing],
                            {static_cast<uint16_t>(bRows), N, 0U, 0U, 0U});
                SetFlag<HardEvent::MTE3_V>(yPing);
            }
            if (worker == 0U) { FenceScaleBypass(); }
            WaitFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(1);
            WaitFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(1);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

// Key 10 (MIX_AIC_1_2, zero-TPipe, 3-word packed header, Split-K, Mode-0 AIC -> Mode-2 AIV):
// Ultra-lean Split-K kernel for deep-K low-spatial-task shapes (e.g. #15 512x128x8192 NT).
__aicore__ inline void RunFastSplitK(GM_ADDR x1, GM_ADDR x2, GM_ADDR s1Addr, GM_ADDR s2Addr,
    GM_ADDR yAddr, GM_ADDR scaleAddr, GM_ADDR workspace, GM_ADDR tiling)
{
    const auto* t64 = reinterpret_cast<const __gm__ uint64_t*>(tiling);
    const uint64_t w0 = t64[0];
    const uint64_t w1 = t64[1];
    const uint64_t w3 = t64[3];

    const uint32_t M = static_cast<uint32_t>(w0 & 0x3FFFU);
    const uint32_t N = static_cast<uint32_t>((w0 >> 14) & 0x3FFFU);
    const uint32_t K = static_cast<uint32_t>((w0 >> 28) & 0x3FFFU);
    const bool ta = (((w0 >> 42) & 1ULL) != 0ULL);
    const bool tb = (((w0 >> 43) & 1ULL) != 0ULL);
    const uint32_t cores = static_cast<uint32_t>((w0 >> 44) & 0x1FU);
    const uint32_t tileM = static_cast<uint32_t>((w0 >> 56) & 0xFFU);
    const uint32_t tileN = static_cast<uint32_t>(w1 & 0x1FFU);
    const uint32_t slotStride = static_cast<uint32_t>((w1 >> 17) & 0x1FFU);
    const uint32_t slotElements = static_cast<uint32_t>((w1 >> 26) & 0xFFFFU);
    const uint64_t maximaOff = ((w1 >> 42) & 0xFFFFFULL) << 8;
    const uint32_t kChunk = static_cast<uint32_t>((w3 >> 24) & 0x3FFFU);
    const uint32_t splitK = static_cast<uint32_t>((w3 >> 38) & 0xFU);
    const uint32_t colTiles = (N + tileN - 1U) / tileN;

    if ASCEND_IS_AIC {
        const uint32_t cubeId = GetBlockIdx();
        if (cubeId >= cores) { return; }
        const uint32_t spatialId = cubeId / splitK;
        const uint32_t kIdx = cubeId % splitK;
        const uint32_t rowBlock = spatialId / colTiles;
        const uint32_t colBlock = spatialId % colTiles;
        const uint32_t row = rowBlock * tileM;
        const uint32_t rows = MinU32(tileM, M - row);
        const uint32_t col = colBlock * tileN;
        const uint32_t cols = MinU32(tileN, N - col);
        const uint32_t kStart = kIdx * kChunk;
        const uint32_t myK = (kStart < K) ? MinU32(kChunk, K - kStart) : 0U;

        GlobalTensor<int8_t> aGm, bGm;
        GlobalTensor<int32_t> slotPtr;
        aGm.SetGlobalBuffer((__gm__ int8_t*)x1);
        bGm.SetGlobalBuffer((__gm__ int8_t*)x2);
        slotPtr.SetGlobalBuffer((__gm__ int32_t*)workspace + uint64_t(cubeId) * slotElements);

        const uint32_t maxPadM = ta ? Align32U32(tileM) : Align16U32(tileM);
        const uint32_t maxPadN = tb ? Align16U32(tileN) : Align32U32(tileN);
        const bool sqL1 = (maxPadM <= 128U && maxPadN <= 128U);
        const uint32_t l1ASlotBytes = sqL1 ? 131072U : CUBE_L1A_SLOT_BYTES;
        const uint32_t l1BSlotBytes = sqL1 ? 131072U : CUBE_L1B_SLOT_BYTES;
        LocalTensor<int8_t> l1ABase(TPosition::A1, 0, 2U * l1ASlotBytes);
        LocalTensor<int8_t> l1BBase(TPosition::B1, 2U * l1ASlotBytes, 2U * l1BSlotBytes);
        LocalTensor<int8_t> l0ABase(TPosition::A2, 0, 2 * CUBE_L0_SLOT_BYTES);
        LocalTensor<int8_t> l0BBase(TPosition::B2, 0, 2 * CUBE_L0_SLOT_BYTES);
        LocalTensor<int32_t> l0CBase(TPosition::CO1, 0, 2 * CUBE_L0C_SLOT_ELEMS);

        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);

        const uint32_t kCap = MinU32(l1ASlotBytes / maxPadM, l1BSlotBytes / maxPadN);
        const uint32_t mpNFull = tb ? Align16U32(cols) : Align32U32(cols);
        const bool singleL0C = (Align16U32(rows) * mpNFull <= CUBE_L0C_SLOT_ELEMS);
        const uint32_t numSubN = singleL0C ? 1U : ((cols + 127U) / 128U);
        const uint32_t l0StepK = (singleL0C && cols > 128U) ? 128U : CUBE_L0_STEP_K;
        // Choose kStepL1=512 for deep Split-K (>=1536) so 4-row tiles get 4-way zero-collision Latin-square B rotation!
        const uint32_t stepCap = (myK >= 1536U && kCap >= 512U) ? 512U : MinU32(kCap, 1024U);
        uint32_t kStepL1 = (stepCap >= l0StepK) ? ((stepCap / l0StepK) * l0StepK) : (stepCap & ~31U);
        if (kStepL1 == 0U) kStepL1 = 32U;
        if (Align32U32(myK) <= kCap && myK < 512U) {
            kStepL1 = myK;
        }
        const uint32_t numKChunks = (myK + kStepL1 - 1U) / kStepL1;
        uint32_t l0Ping = 0U;
        uint32_t l1Ping = 0U;

        if (myK > 0U) {
            // Unconditional Latin-Square K-chunk rotation (INT32 addition is exact & commutative!) eliminates B L2-bank collision!
            const uint32_t kRotBase = rowBlock + colBlock;
            const uint32_t rc0 = kRotBase % numKChunks;
            const uint32_t kOff0 = rc0 * kStepL1;
            const uint32_t curK0 = MinU32(kStepL1, myK - kOff0);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            FastLoadA_GM2L1(l1ABase[0], aGm, row, kStart + kOff0, rows, curK0, M, K, ta);
            FastLoadB_GM2L1(l1BBase[0], bGm, col, kStart + kOff0, cols, curK0, N, K, tb);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

            for (uint32_t kc = 0U; kc < numKChunks; ++kc) {
                const uint32_t cur = l1Ping;
                const uint32_t nxt = cur ^ 1U;
                const uint32_t rc = (kc + kRotBase) % numKChunks;
                const uint32_t kOff = rc * kStepL1;
                const uint32_t curL1K = MinU32(kStepL1, myK - kOff);

                if (kc + 1U < numKChunks) {
                    const uint32_t rcNxt = (kc + 1U + kRotBase) % numKChunks;
                    const uint32_t kNextOff = rcNxt * kStepL1;
                    const uint32_t nxtL1K = MinU32(kStepL1, myK - kNextOff);
                    const event_t nEv = static_cast<event_t>(nxt);
                    WaitFlag<HardEvent::MTE1_MTE2>(nEv);
                    FastLoadA_GM2L1(l1ABase[nxt * l1ASlotBytes], aGm, row, kStart + kNextOff, rows, nxtL1K, M, K, ta);
                    FastLoadB_GM2L1(l1BBase[nxt * l1BSlotBytes], bGm, col, kStart + kNextOff, cols, nxtL1K, N, K, tb);
                    SetFlag<HardEvent::MTE2_MTE1>(nEv);
                }

                const event_t curEv = static_cast<event_t>(cur);
                WaitFlag<HardEvent::MTE2_MTE1>(curEv);
                LocalTensor<int8_t> l1A = l1ABase[cur * l1ASlotBytes];
                LocalTensor<int8_t> l1B = l1BBase[cur * l1BSlotBytes];

                for (uint32_t subIdx = 0U; subIdx < numSubN; ++subIdx) {
                    const uint32_t subColOff = singleL0C ? 0U : (subIdx * 128U);
                    const uint32_t subN = singleL0C ? cols : MinU32(128U, cols - subColOff);
                    const uint16_t mpN = static_cast<uint16_t>(tb ? Align16U32(subN) : Align32U32(subN));
                    for (uint32_t kIn = 0U; kIn < curL1K; kIn += l0StepK) {
                        const uint32_t curL0K = MinU32(l0StepK, curL1K - kIn);
                        const uint32_t abSlot = l0Ping;
                        l0Ping ^= 1U;
                        const event_t abEv = static_cast<event_t>(abSlot);
                        WaitFlag<HardEvent::M_MTE1>(abEv);
                        FastLoadA_L1ToL0A(l0ABase[abSlot * CUBE_L0_SLOT_BYTES], l1A, rows, curL1K, rows, curL0K, kIn, ta);
                        FastLoadB_L1ToL0B(l0BBase[abSlot * CUBE_L0_SLOT_BYTES], l1B, cols, curL1K, subN, curL0K, subColOff, kIn, tb);
                        SetFlag<HardEvent::MTE1_M>(abEv);
                        WaitFlag<HardEvent::MTE1_M>(abEv);
                        MmadParams mp{};
                        mp.m = static_cast<uint16_t>(Align16U32(rows));
                        mp.n = mpN;
                        mp.k = static_cast<uint16_t>(curL0K);
                        mp.unitFlag = (kc + 1U == numKChunks && kIn + l0StepK >= curL1K) ? 3U : 2U;
                        mp.cmatrixSource = false;
                        mp.cmatrixInitVal = (kc == 0U && kIn == 0U);
                        Mmad(l0CBase[subIdx * CUBE_L0C_SLOT_ELEMS],
                             l0ABase[abSlot * CUBE_L0_SLOT_BYTES],
                             l0BBase[abSlot * CUBE_L0_SLOT_BYTES], mp);
                        if ((mp.m >> 4) * (mp.n >> 4) < 10U) PipeBarrier<PIPE_M>();
                        SetFlag<HardEvent::M_MTE1>(abEv);
                    }
                    if (kc + 1U == numKChunks) {
                        copy_matrix_cc_to_gm(
                            (__gm__ int32_t*)slotPtr[subColOff].GetPhyAddr(),
                            (__cc__ int32_t*)l0CBase[subIdx * CUBE_L0C_SLOT_ELEMS].GetPhyAddr(),
                            0, mpN, static_cast<uint16_t>(rows),
                            slotStride, static_cast<uint16_t>(Align16U32(rows)), 3,
                            QuantMode_t::NoQuant, 0, false, true);
                    }
                }
                SetFlag<HardEvent::MTE1_MTE2>(curEv);
                l1Ping = nxt;
            }
        }

        // All-AIC Fixpipe barrier (mode 0x0), then each AIC wakes its 2 paired AIVs (mode 0x2) — ZERO AIV SyncAll!
        CrossCoreSetFlag<0x0, PIPE_FIX>(FLAG_READY_0);
        CrossCoreWaitFlag(FLAG_READY_0);
        CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_READY_0 + 1U);

        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
        PipeBarrier<PIPE_ALL>();
        return;
    }

    if ASCEND_IS_AIV {
        const uint64_t w2 = t64[2];
        const uint32_t vt = static_cast<uint32_t>(w2 & 0x7FFFU);
        const uint32_t localHalf = static_cast<uint32_t>((w2 >> 15) & 0x1FFFFU);
        const uint32_t workers = static_cast<uint32_t>((w2 >> 42) & 0x3FU);

        const uint32_t worker = GetBlockIdx();
        if (worker >= workers) { return; }
        const uint32_t tileWorkers = splitK * 2U;
        const uint32_t spatialId = worker / tileWorkers;
        const uint32_t localWorker = worker % tileWorkers;
        const uint32_t rowBlock = spatialId / colTiles;
        const uint32_t colBlock = spatialId % colTiles;
        const uint32_t row = rowBlock * tileM;
        const uint32_t rows = MinU32(tileM, M - row);
        const uint32_t col = colBlock * tileN;
        const uint32_t cols = MinU32(tileN, N - col);
        const uint32_t qRows = rows / tileWorkers;
        const uint32_t rRows = rows % tileWorkers;
        const uint32_t myRowOff = localWorker * qRows + MinU32(localWorker, rRows);
        const uint32_t myRows = qRows + (localWorker < rRows ? 1U : 0U);

        // 4-color 512B/1024B-BG-disjoint UB layout:
        // negOne/denom(BG0), accBuf(BG0), partBuf/p2Out(BG1), f(BG1), g(BG2), uBase(BG3)!
        const uint32_t partOff = AlignBgU32(1024U + vt * 4U, 256U);
        const uint32_t fOff = AlignBgU32(partOff + vt * 8U, 256U);
        const uint32_t gOff = AlignBgU32(fOff + vt * 4U, 512U);
        const uint32_t uOff = AlignBgU32(gOff + vt * 4U, 768U);

        LocalTensor<float> negOne(TPosition::VECCALC, 0U, 64);
        LocalTensor<float> denom(TPosition::VECCALC, 0U, 64);
        LocalTensor<float> s1Ub(TPosition::VECCALC, 256U, 8);
        LocalTensor<float> s2Ub(TPosition::VECCALC, 288U, 8);
        LocalTensor<float> fMax(TPosition::VECCALC, 320U, 8);
        LocalTensor<int32_t> accBuf(TPosition::VECCALC, 1024U, vt);
        LocalTensor<int32_t> partBuf(TPosition::VECCALC, partOff, vt * 2U);
        LocalTensor<int8_t> outPool(TPosition::VECCALC, partOff, vt * 2U); // BG1 (reuses partBuf in Pass 2)
        LocalTensor<float> f(TPosition::VECCALC, fOff, vt);                // BG1
        LocalTensor<float> g(TPosition::VECCALC, gOff, vt);                // BG2
        LocalTensor<half> uBase(TPosition::VECCALC, uOff, localHalf);      // BG3

        copy_gm_to_ubuf_align_b32((__ubuf__ float*)s1Ub.GetPhyAddr(), (__gm__ float*)s1Addr, 0, 1, 4, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b32((__ubuf__ float*)s2Ub.GetPhyAddr(), (__gm__ float*)s2Addr, 0, 1, 4, 0, 0, 0, 0);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        Duplicate<float, false>(negOne, -1.0f, 64, 1, 1, 8);
        PipeBarrier<PIPE_V>();

        GlobalTensor<int32_t> baseTileSlots;
        GlobalTensor<int8_t> yGm;
        GlobalTensor<float> maximaGm;
        baseTileSlots.SetGlobalBuffer((__gm__ int32_t*)workspace + uint64_t(spatialId) * splitK * slotElements);
        yGm.SetGlobalBuffer((__gm__ int8_t*)yAddr);
        maximaGm.SetGlobalBuffer((__gm__ float*)(workspace + maximaOff));

        WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
        const float merged = s1Ub.GetValue(0) * s2Ub.GetValue(0);

        // Wait for all AICs' Fixpipe partials to land in L2.
        CrossCoreWaitFlag(FLAG_READY_0 + 1U);

        const UnaryRepeatParams u1{1, 1, 8, 8};
        const BinaryRepeatParams b1{1, 1, 1, 8, 8, 8};
        const uint32_t rowStrideUb = Align32U32(cols);
        const uint32_t batchRowsMax = vt / rowStrideUb;
        uint32_t uCursor = 0U;
        if (myRows > 0U) {
            const bool zeroTail = (cols == slotStride) || ((cols & 7U) == 0U && rowStrideUb == cols);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID3);

            for (uint32_t r = 0U; r < myRows; r += batchRowsMax) {
                const uint32_t bRows = MinU32(batchRowsMax, myRows - r);
                const uint32_t batchElems = bRows * rowStrideUb;
                const uint32_t padded = (batchElems + 63U) & ~63U;
                const uint8_t rep = static_cast<uint8_t>(padded >> 6);
                const uint64_t rowOffElem = uint64_t(myRowOff + r) * slotStride;

                const uint32_t p0 = localWorker % splitK;
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
                FastLoadRingBatch(accBuf, baseTileSlots[uint64_t(p0) * slotElements + rowOffElem],
                                  bRows, cols, rowStrideUb, slotStride);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID3);

                const uint32_t p1 = (localWorker + 1U) % splitK;
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                FastLoadRingBatch(partBuf[0], baseTileSlots[uint64_t(p1) * slotElements + rowOffElem],
                                  bRows, cols, rowStrideUb, slotStride);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

                WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
                for (uint32_t s = 1U; s < splitK; ++s) {
                    const uint32_t cur = (s - 1U) & 1U;
                    const uint32_t nxt = cur ^ 1U;
                    if (s + 1U < splitK) {
                        const uint32_t pNxt = (localWorker + s + 1U) % splitK;
                        const event_t nEv = static_cast<event_t>(nxt);
                        WaitFlag<HardEvent::V_MTE2>(nEv);
                        FastLoadRingBatch(partBuf[nxt * vt], baseTileSlots[uint64_t(pNxt) * slotElements + rowOffElem],
                                          bRows, cols, rowStrideUb, slotStride);
                        SetFlag<HardEvent::MTE2_V>(nEv);
                    }
                    const event_t cEv = static_cast<event_t>(cur);
                    WaitFlag<HardEvent::MTE2_V>(cEv);
                    Add<int32_t, false>(accBuf, accBuf, partBuf[cur * vt], 64, rep, b1);
                    PipeBarrier<PIPE_V>();
                    SetFlag<HardEvent::V_MTE2>(cEv);
                }

                // Zero-Mins bit-exact negated sigmoid (4-color BG-disjoint; releases V_MTE2(EVENT_ID3) early!).
                FastActivateNoMax(accBuf, uBase[uCursor], batchElems, merged, f, g, negOne, zeroTail, EVENT_ID3);
                uCursor += batchElems;
            }
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
        }
        PipeBarrier<PIPE_V>();

        {
            const uint32_t maxChunk = MinU32(16384U, ((uOff - 2048U) / 4U) & ~127U);
            const uint32_t tmpOff = AlignBgU32(1024U + maxChunk * 2U, 512U);
            LocalTensor<half> maxBuf(TPosition::VECCALC, 1024U, maxChunk);
            LocalTensor<half> tmpBuf(TPosition::VECCALC, tmpOff, maxChunk);
            FastReduceSiLUMaxOnly<false>(fMax, uBase, uCursor, maxBuf, tmpBuf, maxChunk);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(maximaGm[worker * 8U], fMax, 8);
        ffts_cross_core_sync(PIPE_MTE3, AscendC::GetffstMsg(0x0, AscendC::SYNC_AIV_ONLY_ALL));
        SetDeqScale(1.0f, 0, true);
        bool canOverlap = (myRows > 0U) && (workers * 8U <= vt);
        if (canOverlap) {
            const uint32_t bRows0 = MinU32(batchRowsMax, myRows);
            const uint32_t pad0 = (bRows0 * rowStrideUb + 63U) & ~63U;
            PipeBarrier<PIPE_V>();
            Cast<float, half, false>(g, uBase[0], RoundMode::CAST_NONE, 64, static_cast<uint8_t>(pad0 >> 6), {1, 1, 8, 4});
        }
        wait_flag_dev(AscendC::SYNC_AIV_ONLY_ALL);
        LocalTensor<float> statBuf(TPosition::VECCALC, 1024U, workers * 8U);
        DataCopy(statBuf, maximaGm, workers * 8U);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        float maximum = FastScalarMax(statBuf, workers);
        if (__builtin_expect(maximum < SILU_ABS_THRESHOLD, 0)) {
            LocalTensor<half> cMax(TPosition::VECCALC, 1024U, 128);
            LocalTensor<half> cTmp(TPosition::VECCALC, 1536U, 128);
            maximum = ColdAbsMaxSyncInline(uBase, uCursor, cMax, cTmp, fMax, maximaGm, statBuf, worker, workers);
            canOverlap = false;
        }
        const float scale = maximum > 0.0f ? maximum / 127.0f : 1.0f;
        if (worker == 0U) {
            StoreScaleBypass(scaleAddr, scale);
        }

        if (myRows > 0U) {
            float invScale = 1.0f;
            const bool useMuls = TryExactInvScale(maximum, scale, invScale);
            if (!useMuls) {
                Duplicate<float, false>(denom, scale, 64, 1, 1, 8);
            }
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
            uint32_t qCursor = 0U;
            uint32_t qPing = 0U;
            for (uint32_t r = 0U; r < myRows; r += batchRowsMax) {
                const uint32_t bRows = MinU32(batchRowsMax, myRows - r);
                const uint32_t batchElems = bRows * rowStrideUb;
                const uint32_t outOff = qPing * vt;
                const event_t qEv = static_cast<event_t>(qPing);
                // 4-color BG-disjoint Pass 2 with deferred MTE3_V right before FastDeqS16ToS8!
                FastQuantizeBatch<true>(uBase[qCursor], outPool[outOff], batchElems, g, f, denom, useMuls, invScale, canOverlap && (r == 0U), true, qEv);
                SetFlag<HardEvent::V_MTE3>(qEv);
                WaitFlag<HardEvent::V_MTE3>(qEv);
                FastStoreY(yGm[uint64_t(row + myRowOff + r) * N + col], outPool[outOff], bRows, cols, N, tileN);
                SetFlag<HardEvent::MTE3_V>(qEv);
                qCursor += batchElems;
                qPing ^= 1U;
            }
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }
        if (worker == 0U) {
            FenceScaleBypass();
        }
        PipeBarrier<PIPE_ALL>();
    }
}

// Key 5 (AIV_ONLY): isolated fallback for 64 < M*N <= 512 (non-NT) and K > 32 bounded scalar shapes.
__aicore__ inline void RunVectorFallback(GM_ADDR x1, GM_ADDR x2, GM_ADDR s1Addr, GM_ADDR s2Addr,
    GM_ADDR yAddr, GM_ADDR scaleAddr, const QuantMatmulSigmoidMulQuantTilingData* t)
{
    TPipe pipe;
    GlobalTensor<int8_t> aGm, bGm, yGm;
    GlobalTensor<float> s1Gm, s2Gm, scaleGm;
    aGm.SetGlobalBuffer((__gm__ int8_t*)x1);
    bGm.SetGlobalBuffer((__gm__ int8_t*)x2);
    s1Gm.SetGlobalBuffer((__gm__ float*)s1Addr);
    s2Gm.SetGlobalBuffer((__gm__ float*)s2Addr);
    yGm.SetGlobalBuffer((__gm__ int8_t*)yAddr);
    scaleGm.SetGlobalBuffer((__gm__ float*)scaleAddr);

    const uint32_t M = t->m;
    const uint32_t N = t->n;
    const uint32_t K = t->k;
    const uint32_t count = static_cast<uint32_t>(t->elements);
    const uint32_t padded = (t->tileM == 0) ? t->slotElements : ((count + 63U) / 64U * 64U);
    const uint32_t bufBytes = (t->tileM == 0) ? t->vectorTile : 32768U;

    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, bufBytes);

    const uint32_t offH = padded * 4;
    const uint32_t offOut = offH + padded * 2;
    const uint32_t offScalars = offOut + padded;
    const uint32_t offOne = offScalars + 128;
    const uint32_t offPhase = offOne + padded * 4;

    auto f = buf.Get<float>();
    auto h = buf.Get<half>()[offH / 2];
    auto out = buf.Get<int8_t>()[offOut];
    auto s1Ub = buf.Get<float>()[offScalars / 4];
    auto s2Ub = buf.Get<float>()[(offScalars + 32) / 4];
    auto scaleUb = buf.Get<float>()[(offScalars + 64) / 4];
    auto one = buf.Get<float>()[offOne / 4];

    const event_t evM2V = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
    const event_t evM2S = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_S));
    const event_t evS2V = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_V));
    const event_t evV2S = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));
    const event_t evV2M3 = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE3));
    const event_t evS2M3 = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_MTE3));

    DataCopyPad(s1Ub, s1Gm, {1, 4, 0, 0, 0}, {false, 0, 0, 0});
    DataCopyPad(s2Ub, s2Gm, {1, 4, 0, 0, 0}, {false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_S>(evM2S);
    Duplicate(f, 0.0f, padded);
    Duplicate(one, 1.0f, padded);

    if (t->tileM == 0) {
        const uint32_t chunkK = t->slotStride;
        const uint32_t aPad = (M * K + 63) / 64 * 64;
        const uint32_t bPad = (K * N + 63) / 64 * 64;
        const uint32_t offAi = offPhase;
        const uint32_t offBi = offAi + padded * 4;
        const uint32_t offAF = offBi + padded * 4;
        const uint32_t offBF = offAF + aPad * 4;
        const uint32_t offScratch = offBF + bPad * 4;
        const uint32_t offARaw = offScratch;
        const uint32_t offBRaw = offARaw + aPad;
        const uint32_t offAH = offBRaw + bPad;
        const uint32_t offBH = offAH + aPad * 2;
        const uint32_t offAv = offScratch;
        const uint32_t offBv = offAv + chunkK * padded * 4;

        auto ai = buf.Get<uint32_t>()[offAi / 4];
        auto bi = buf.Get<uint32_t>()[offBi / 4];
        auto aF = buf.Get<float>()[offAF / 4];
        auto bF = buf.Get<float>()[offBF / 4];
        auto aRaw = buf.Get<int8_t>()[offARaw];
        auto bRaw = buf.Get<int8_t>()[offBRaw];
        auto aH = buf.Get<half>()[offAH / 2];
        auto bH = buf.Get<half>()[offBH / 2];
        auto av = buf.Get<float>()[offAv / 4];
        auto bv = buf.Get<float>()[offBv / 4];

        DataCopyPad(aRaw, aGm, {1, M * K, 0, 0, 0}, {false, 0, 0, 0});
        DataCopyPad(bRaw, bGm, {1, K * N, 0, 0, 0}, {false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(evM2V);

        const uint32_t aRowMul = t->transposeX1 ? 4U : K * 4U;
        const uint32_t bColMul = t->transposeX2 ? K * 4U : 4U;
        uint32_t lane = 0;
        for (uint32_t row = 0; row < M; ++row) {
            const uint32_t aOff = row * aRowMul;
            for (uint32_t col = 0; col < N; ++col, ++lane) {
                ai.SetValue(lane, aOff);
                bi.SetValue(lane, col * bColMul);
            }
        }
        for (; lane < padded; ++lane) {
            ai.SetValue(lane, 0U);
            bi.SetValue(lane, 0U);
        }
        SetFlag<HardEvent::S_V>(evS2V);

        WaitFlag<HardEvent::MTE2_V>(evM2V);
        Cast(aH, aRaw, RoundMode::CAST_NONE, aPad);
        Cast(bH, bRaw, RoundMode::CAST_NONE, bPad);
        PipeBarrier<PIPE_V>();
        Cast(aF, aH, RoundMode::CAST_NONE, aPad);
        Cast(bF, bH, RoundMode::CAST_NONE, bPad);
        WaitFlag<HardEvent::S_V>(evS2V);
        PipeBarrier<PIPE_V>();

        const uint32_t aStepBytes = (t->transposeX1 ? M : 1U) * 4U;
        const uint32_t bStepBytes = (t->transposeX2 ? 1U : N) * 4U;
        for (uint32_t k0 = 0; k0 < K; k0 += chunkK) {
            const uint32_t curK = MinU32(chunkK, K - k0);
            for (uint32_t u = 0; u < curK; ++u) {
                Gather(av[u * padded], aF, ai, (k0 + u) * aStepBytes, padded);
                Gather(bv[u * padded], bF, bi, (k0 + u) * bStepBytes, padded);
            }
            PipeBarrier<PIPE_V>();
            Mul(av, av, bv, curK * padded);
            PipeBarrier<PIPE_V>();
            uint32_t rem = curK;
            while (rem > 2) {
                const uint32_t pairs = rem / 2;
                const uint32_t upper = rem - pairs;
                Add(av, av, av[upper * padded], pairs * padded);
                PipeBarrier<PIPE_V>();
                rem = upper;
            }
            if (rem == 2) {
                Add(av, av, av[padded], padded);
                PipeBarrier<PIPE_V>();
            }
            Add(f, f, av, count);
            PipeBarrier<PIPE_V>();
        }
    } else {
        auto i = buf.Get<int32_t>()[offPhase / 4];
        auto a = buf.Get<int8_t>()[offPhase + padded * 4];
        auto b = buf.Get<int8_t>()[offPhase + padded * 4 + QUANT_MATMUL_TINY_MACS];
        Duplicate(i, int32_t(0), padded);
        DataCopyPad(a, aGm, {1, M * K, 0, 0, 0}, {false, 0, 0, 0});
        DataCopyPad(b, bGm, {1, K * N, 0, 0, 0}, {false, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
        for (uint32_t row = 0; row < M; ++row) {
            const uint32_t aStart = t->transposeX1 ? row : row * K;
            const uint32_t aStep = t->transposeX1 ? M : 1;
            for (uint32_t col = 0; col < N; ++col) {
                const uint32_t bStart = t->transposeX2 ? col * K : col;
                const uint32_t bStep = t->transposeX2 ? 1 : N;
                int32_t sum = 0;
                for (uint32_t k = 0, ai = aStart, bi = bStart; k < K; ++k, ai += aStep, bi += bStep)
                    sum += int32_t(a.GetValue(ai)) * int32_t(b.GetValue(bi));
                i.SetValue(row * N + col, sum);
            }
        }
        SetFlag<HardEvent::S_V>(evS2V);
        WaitFlag<HardEvent::S_V>(evS2V);
        Cast(f, i, RoundMode::CAST_RINT, padded);
        PipeBarrier<PIPE_V>();
    }

    auto g = buf.Get<float>()[offPhase / 4];
    auto tmp = buf.Get<float>()[(offPhase + padded * 4) / 4];
    auto iTmp = buf.Get<int32_t>()[(offPhase + padded * 8) / 4];
    auto hScratch = buf.Get<half>()[(offPhase + padded * 12) / 2];
    auto mask = buf.Get<uint8_t>()[offPhase + padded * 14];

    WaitFlag<HardEvent::MTE2_S>(evM2S);
    const float merged = s1Ub.GetValue(0) * s2Ub.GetValue(0);
    Muls(f, f, merged, padded);
    PipeBarrier<PIPE_V>(); Cast(h, f, RoundMode::CAST_RINT, padded);
    PipeBarrier<PIPE_V>(); Cast(f, h, RoundMode::CAST_NONE, padded);
    PipeBarrier<PIPE_V>(); Abs(g, f, padded);
    PipeBarrier<PIPE_V>(); Muls(g, g, -1.0f, padded);
    PipeBarrier<PIPE_V>(); Exp(g, g, padded);
    PipeBarrier<PIPE_V>(); Adds(tmp, g, 1.0f, padded);
    CompareScalar(mask, f, 0.0f, CMPMODE::GE, padded);
    PipeBarrier<PIPE_V>();
    Select(g, mask, one, g, SELMODE::VSEL_TENSOR_TENSOR_MODE, padded);
    PipeBarrier<PIPE_V>(); Div(g, g, tmp, padded);
    PipeBarrier<PIPE_V>(); Cast(h, g, RoundMode::CAST_RINT, padded);
    PipeBarrier<PIPE_V>(); Cast(g, h, RoundMode::CAST_NONE, padded);
    PipeBarrier<PIPE_V>(); Mul(g, g, f, padded);
    PipeBarrier<PIPE_V>(); Cast(h, g, RoundMode::CAST_RINT, padded);
    PipeBarrier<PIPE_V>(); Cast(f, h, RoundMode::CAST_NONE, padded);
    PipeBarrier<PIPE_V>(); Abs(g, f, padded);
    PipeBarrier<PIPE_V>(); ReduceMax(tmp, g, one, padded, false);
    SetFlag<HardEvent::V_S>(evV2S);
    WaitFlag<HardEvent::V_S>(evV2S);

    const float maximum = tmp.GetValue(0);
    const float scale = maximum > 0.0f ? maximum / 127.0f : 1.0f;
    scaleUb.SetValue(0, scale);
    SetFlag<HardEvent::S_MTE3>(evS2M3);
    WaitFlag<HardEvent::S_MTE3>(evS2M3);
    DataCopyPad(scaleGm, scaleUb, {1, 4, 0, 0, 0});

    Duplicate(one, scale, padded);
    PipeBarrier<PIPE_V>(); Div(f, f, one, padded);
    PipeBarrier<PIPE_V>(); Cast(iTmp, f, RoundMode::CAST_RINT, padded);
    PipeBarrier<PIPE_V>(); Cast(f, iTmp, RoundMode::CAST_RINT, padded);
    PipeBarrier<PIPE_V>(); Cast(hScratch, f, RoundMode::CAST_RINT, padded);
    PipeBarrier<PIPE_V>(); Cast(out, hScratch, RoundMode::CAST_RINT, padded);
    SetFlag<HardEvent::V_MTE3>(evV2M3);
    WaitFlag<HardEvent::V_MTE3>(evV2M3);
    if (count % 32 == 0) {
        DataCopy(yGm, out, count);
    } else {
        DataCopyPad(yGm, out, {1, count, 0, 0, 0});
    }
    PipeBarrier<PIPE_ALL>();
}

class QuantMatmulSigmoidMulQuant {
public:
    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR s1, GM_ADDR s2,
        GM_ADDR y, GM_ADDR scale, GM_ADDR workspace, const QuantMatmulSigmoidMulQuantTilingData* t)
    {
        t_ = t;
        a_.SetGlobalBuffer((__gm__ int8_t*)x1);
        b_.SetGlobalBuffer((__gm__ int8_t*)x2);
        s1_.SetGlobalBuffer((__gm__ float*)s1);
        s2_.SetGlobalBuffer((__gm__ float*)s2);
        y_.SetGlobalBuffer((__gm__ int8_t*)y);
        scale_.SetGlobalBuffer((__gm__ float*)scale);
        scaleAddr_ = scale;
        ring_.SetGlobalBuffer((__gm__ int32_t*)workspace);
        if (!t->localHalfElements) {
            u_.SetGlobalBuffer((__gm__ half*)(workspace + t->activationOffset));
        }
        if (t->vectorWorkers > 1) {
            maxima_.SetGlobalBuffer((__gm__ float*)(workspace + t->maximaOffset));
        }
        if ASCEND_IS_AIC {
            pipe.InitBuffer(bufL1A_, 2 * CUBE_L1A_SLOT_BYTES);
            pipe.InitBuffer(bufL1B_, 2 * CUBE_L1B_SLOT_BYTES);
            pipe.InitBuffer(bufL0A_, 2 * CUBE_L0_SLOT_BYTES);
            pipe.InitBuffer(bufL0B_, 2 * CUBE_L0_SLOT_BYTES);
            pipe.InitBuffer(bufL0C_, 2 * CUBE_L0C_SLOT_ELEMS * sizeof(int32_t));
        }
        if ASCEND_IS_AIV {
            vectorTile_ = t->vectorTile;
            // Stagger buffers by +256B so bufI_ (BG0), bufF_ (BG1), bufG_ (BG2), bufU_ (BG3)
            // occupy 4 distinct UB bank groups (0% bank-group conflict).
            pipe.InitBuffer(bufI_, 2 * vectorTile_ * sizeof(int32_t) + 256);
            pipe.InitBuffer(bufF_, vectorTile_ * sizeof(float) + 256);
            pipe.InitBuffer(bufG_, vectorTile_ * sizeof(float) + 256);
            const uint32_t uBufElems = t->localHalfElements ? t->localHalfElements : (2U * vectorTile_);
            pipe.InitBuffer(bufU_, uBufElems * sizeof(half));
            pipe.InitBuffer(bufReduce_, QUANT_MATMUL_REDUCE_BYTES);
        }
    }

    template <bool dualAiv, int splitMode = 2, int streamMode = 2, int spillMode = 2>
    __aicore__ inline void Process()
    {
        if ASCEND_IS_AIC {
            ProcessCube<splitMode, streamMode>();
            return;
        }
        if ASCEND_IS_AIV {
            ProcessVector<dualAiv, splitMode, spillMode>();
            return;
        }
    }

    TPipe pipe;

private:
    __aicore__ static inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
    __aicore__ static inline float Max(float a, float b) { return a > b ? a : b; }

    struct TileDesc {
        uint32_t row, col, rows, cols;
    };

    struct WorkRange {
        uint32_t cubeId;
        uint32_t rTiles;
        uint32_t colTiles;
        uint32_t fullCols;
        uint32_t fullBegin;
        uint32_t fullCount;
        uint32_t tailBegin;
        uint32_t tailCount;
        uint32_t sliceBase;
        uint32_t sliceLen;
        uint32_t subTiles;
        uint32_t iterCount;
    };

    __aicore__ inline WorkRange ComputeRange(uint32_t cubeId) const
    {
        WorkRange wr{};
        wr.cubeId = cubeId;
        wr.colTiles = (t_->n + t_->tileN - 1) / t_->tileN;
        if (t_->partitionMode == 3) {
            const uint32_t mAlign = t_->stripM;
            const uint32_t blocks = t_->m / mAlign;
            const uint32_t q = blocks / t_->cores;
            const uint32_t r = blocks % t_->cores;
            wr.sliceLen = (q + (cubeId < r ? 1U : 0U)) * mAlign;
            wr.sliceBase = (cubeId * q + Min(cubeId, r)) * mAlign;
            wr.subTiles = (wr.sliceLen + t_->tileM - 1U) / t_->tileM;
            wr.iterCount = wr.subTiles * wr.colTiles;
            return wr;
        }
        if (t_->partitionMode == 4) {
            const uint32_t rBands = t_->m / t_->tileM;
            const uint32_t cBands = t_->cores / rBands;
            const uint32_t rIdx = cubeId / cBands;
            const uint32_t cIdx = cubeId % cBands;
            const uint32_t nAlign = t_->stripM;
            const uint32_t blocks = t_->n / nAlign;
            const uint32_t q = blocks / cBands;
            const uint32_t r = blocks % cBands;
            wr.rTiles = rIdx;
            wr.sliceLen = (q + (cIdx < r ? 1U : 0U)) * nAlign;
            wr.sliceBase = (cIdx * q + Min(cIdx, r)) * nAlign;
            wr.subTiles = (wr.sliceLen + t_->tileN - 1U) / t_->tileN;
            wr.iterCount = wr.subTiles;
            return wr;
        }
        if (t_->partitionMode == 0 || t_->partitionMode == 2) {
            const uint32_t rTiles = (t_->m + t_->tileM - 1) / t_->tileM;
            wr.rTiles = rTiles;
            const bool splitTail = (wr.colTiles > 1) && (t_->n % t_->tileN != 0);
            if (splitTail) {
                wr.fullCols = wr.colTiles - 1;
                const uint32_t fullTasks = rTiles * wr.fullCols;
                const uint32_t qF = fullTasks / t_->cores;
                const uint32_t rF = fullTasks % t_->cores;
                wr.fullCount = qF + (cubeId < rF ? 1U : 0U);
                wr.fullBegin = cubeId * qF + (cubeId < rF ? cubeId : rF);
                const uint32_t qT = rTiles / t_->cores;
                const uint32_t rT = rTiles % t_->cores;
                const uint32_t revId = t_->cores - 1U - cubeId;
                const uint32_t nLight = (rF > 0U) ? (t_->cores - rF) : 0U;
                const uint32_t remCols = t_->n % t_->tileN;
                const uint32_t cap = (remCols <= t_->tileN / 4U) ? 3U : 1U;
                const uint32_t lightAbsorb = (nLight > 0U) ? Min(rT, nLight * cap) : 0U;
                const uint32_t leftover = rT - lightAbsorb;
                const uint32_t qL = nLight ? (lightAbsorb / nLight) : 0U;
                const uint32_t rL = nLight ? (lightAbsorb % nLight) : 0U;
                if (revId < nLight) {
                    wr.tailCount = qT + qL + (revId < rL ? 1U : 0U);
                    wr.tailBegin = revId * (qT + qL) + (revId < rL ? revId : rL);
                } else {
                    const uint32_t hIdx = revId - nLight;
                    wr.tailCount = qT + (hIdx < leftover ? 1U : 0U);
                    wr.tailBegin = nLight * (qT + qL) + rL + hIdx * qT + (hIdx < leftover ? hIdx : leftover);
                }
                wr.iterCount = wr.fullCount + wr.tailCount;
            } else {
                wr.fullCols = wr.colTiles;
                const uint32_t totalTasks = rTiles * wr.colTiles;
                const uint32_t q = totalTasks / t_->cores;
                const uint32_t rem = totalTasks % t_->cores;
                wr.fullCount = q + (cubeId < rem ? 1U : 0U);
                wr.fullBegin = cubeId * q + (cubeId < rem ? cubeId : rem);
                wr.iterCount = wr.fullCount;
            }
        } else {
            const uint32_t numStrips = (t_->m + t_->stripM - 1) / t_->stripM;
            wr.rTiles = numStrips;
            const uint32_t stripBegin = numStrips * cubeId / t_->cores;
            const uint32_t stripEnd = numStrips * (cubeId + 1) / t_->cores;
            wr.fullCols = wr.colTiles;
            wr.fullBegin = stripBegin * wr.colTiles;
            wr.fullCount = (stripEnd - stripBegin) * wr.colTiles;
            wr.iterCount = wr.fullCount;
        }
        return wr;
    }

    __aicore__ inline TileDesc GetWorkTile(const WorkRange& wr, uint32_t iter) const
    {
        if (t_->partitionMode == 3) {
            const uint32_t mr = (wr.subTiles - 1U) - (iter / wr.colTiles);
            const uint32_t cb = ((iter % wr.colTiles) + wr.cubeId) % wr.colTiles;
            const uint32_t row = wr.sliceBase + mr * t_->tileM;
            const uint32_t col = cb * t_->tileN;
            return {row, col, Min(t_->tileM, wr.sliceBase + wr.sliceLen - row), Min(t_->tileN, t_->n - col)};
        }
        if (t_->partitionMode == 4) {
            const uint32_t rIdx = wr.rTiles;
            const uint32_t row = rIdx * t_->tileM;
            const bool hasTail = (wr.sliceLen % t_->tileN) != 0U;
            uint32_t mc;
            if (hasTail && wr.subTiles > 1U) {
                const uint32_t fullN = wr.subTiles - 1U;
                mc = (iter == 0U) ? fullN : (((iter - 1U) + rIdx) % fullN);
            } else {
                mc = (iter + rIdx) % wr.subTiles;
            }
            const uint32_t col = wr.sliceBase + mc * t_->tileN;
            return {row, col, t_->tileM, Min(t_->tileN, wr.sliceBase + wr.sliceLen - col)};
        }
        uint32_t rowBlock, colBlock;
        if (iter < wr.fullCount) {
            const uint32_t idx = wr.fullBegin + iter;
            if (t_->partitionMode == 2) {
                colBlock = idx / wr.rTiles;
                rowBlock = idx % wr.rTiles;
            } else {
                rowBlock = idx / wr.fullCols;
                colBlock = idx % wr.fullCols;
            }
        } else {
            rowBlock = wr.tailBegin + (iter - wr.fullCount);
            colBlock = wr.colTiles - 1;
        }
        const uint32_t stepM = (t_->partitionMode == 1) ? t_->stripM : t_->tileM;
        const uint32_t row = rowBlock * stepM;
        const uint32_t col = colBlock * t_->tileN;
        return {row, col, Min(stepM, t_->m - row), Min(t_->tileN, t_->n - col)};
    }

    __aicore__ inline void LoadA_GM2L1(const LocalTensor<int8_t>& l1A,
        uint32_t row, uint32_t k0, uint32_t curM, uint32_t curK) const
    {
        if (!t_->transposeX1) {
            const uint16_t padM = static_cast<uint16_t>(Align16U32(curM));
            const Nd2NzParams p{
                1, static_cast<uint16_t>(curM), static_cast<uint16_t>(curK),
                0, static_cast<uint16_t>(t_->k), padM, 1, 0
            };
            DataCopy(l1A, a_[uint64_t(row) * t_->k + k0], p);
        } else {
            const uint16_t padK = static_cast<uint16_t>(Align32U32(curK));
            const Nd2NzParams p{
                1, static_cast<uint16_t>(curK), static_cast<uint16_t>(curM),
                0, static_cast<uint16_t>(t_->m), padK, 1, 0
            };
            DataCopy(l1A, a_[uint64_t(k0) * t_->m + row], p);
        }
    }

    __aicore__ inline void LoadB_GM2L1(const LocalTensor<int8_t>& l1B,
        uint32_t col, uint32_t k0, uint32_t curN, uint32_t curK) const
    {
        if (t_->transposeX2) {
            const uint16_t padN = static_cast<uint16_t>(Align16U32(curN));
            const Nd2NzParams p{
                1, static_cast<uint16_t>(curN), static_cast<uint16_t>(curK),
                0, static_cast<uint16_t>(t_->k), padN, 1, 0
            };
            DataCopy(l1B, b_[uint64_t(col) * t_->k + k0], p);
        } else {
            const uint16_t padK = static_cast<uint16_t>(Align32U32(curK));
            const Nd2NzParams p{
                1, static_cast<uint16_t>(curK), static_cast<uint16_t>(curN),
                0, static_cast<uint16_t>(t_->n), padK, 1, 0
            };
            DataCopy(l1B, b_[uint64_t(k0) * t_->n + col], p);
        }
    }

    __aicore__ inline void LoadA_L1ToL0A(const LocalTensor<int8_t>& l0A,
        const LocalTensor<int8_t>& l1A, uint32_t l1M, uint32_t l1K,
        uint32_t madM, uint32_t madK, uint32_t kL1Off) const
    {
        if (!t_->transposeX1) {
            const uint32_t padM = Align16U32(l1M);
            const uint32_t l1MBlocks = padM / 16U;
            const uint32_t blockM = (madM + 15U) / 16U;
            const uint32_t blockK = (madK + 31U) / 32U;
            const uint32_t srcOff = kL1Off * padM;
            if (blockK == 1U) {
                LoadData(l0A, l1A[srcOff], LoadData2dParams{0, static_cast<uint8_t>(blockM), 1, 0, 0, false, 0});
            } else {
                const LoadData2dParams p{0, static_cast<uint8_t>(blockK), static_cast<uint16_t>(l1MBlocks), 0, 0, false, 0};
                for (uint32_t i = 0; i < blockM; ++i) {
                    LoadData(l0A[i * blockK * 512U], l1A[srcOff + i * 512U], p);
                }
            }
        } else {
            const uint32_t padK = Align32U32(l1K);
            const uint32_t l0aLoop = (madM + 31U) / 32U;
            const uint32_t l0aRepeat = (madK + 31U) / 32U;
            const uint32_t srcOff = kL1Off * 32U;
            const LoadData2dTransposeParams p{
                0, static_cast<uint8_t>(l0aRepeat), 1, 0, static_cast<uint16_t>(l0aRepeat - 1U)
            };
            for (uint32_t i = 0; i < l0aLoop; ++i) {
                LoadDataWithTranspose(l0A[i * l0aRepeat * 1024U], l1A[srcOff + i * padK * 32U], p);
            }
        }
    }

    __aicore__ inline void LoadB_L1ToL0B(const LocalTensor<int8_t>& l0B,
        const LocalTensor<int8_t>& l1B, uint32_t l1N, uint32_t l1K,
        uint32_t madN, uint32_t madK, uint32_t subColOff, uint32_t kL1Off) const
    {
        if (t_->transposeX2) {
            const uint32_t padN = Align16U32(l1N);
            const uint32_t l1NBlocks = padN / 16U;
            const uint32_t kC0 = (madK + 31U) / 32U;
            const uint32_t nFra = (madN + 15U) / 16U;
            const uint32_t srcOff = subColOff * 32U + kL1Off * padN;
            if (nFra * 16U == padN) {
                LoadData(l0B, l1B[srcOff], LoadData2dParams{0, static_cast<uint8_t>(kC0 * nFra), 1, 0, 0, false, 0});
            } else if (nFra >= kC0) {
                const LoadData2dParams p{0, static_cast<uint8_t>(nFra), 1, 0, 0, false, 0};
                for (uint32_t i = 0; i < kC0; ++i) {
                    LoadData(l0B[i * nFra * 512U], l1B[srcOff + i * padN * 32U], p);
                }
            } else {
                const LoadData2dParams p{
                    0, static_cast<uint8_t>(kC0), static_cast<uint16_t>(l1NBlocks),
                    0, static_cast<uint16_t>(nFra - 1U), false, 0
                };
                for (uint32_t i = 0; i < nFra; ++i) {
                    LoadData(l0B[i * 512U], l1B[srcOff + i * 512U], p);
                }
            }
        } else {
            const uint32_t padK = Align32U32(l1K);
            const uint32_t l0bLoop = (madK + 31U) / 32U;
            const uint32_t l0bSrcStride = padK / 32U;
            const uint32_t l0bRepeat = (madN + 31U) / 32U;
            const uint32_t srcOff = subColOff * padK + kL1Off * 32U;
            const uint32_t dstStride = l0bRepeat * 1024U;
            const LoadData2dTransposeParams p{
                0, static_cast<uint8_t>(l0bRepeat), static_cast<uint16_t>(l0bSrcStride), 1, 0
            };
            for (uint32_t i = 0; i < l0bLoop; ++i) {
                LoadDataWithTranspose(l0B[i * dstStride], l1B[srcOff + i * 1024U], p);
            }
        }
    }

    __aicore__ inline void RunMmadStep(const LocalTensor<int32_t>& l0C,
        const LocalTensor<int8_t>& l0A, const LocalTensor<int8_t>& l0B,
        uint32_t curM, uint32_t subN, uint32_t curL0K, bool isFirstK) const
    {
        MmadParams mp{};
        mp.m = static_cast<uint16_t>(Align16U32(curM));
        mp.n = static_cast<uint16_t>(t_->transposeX2 ? Align16U32(subN) : Align32U32(subN));
        mp.k = static_cast<uint16_t>(curL0K);
        mp.cmatrixSource = false;
        mp.cmatrixInitVal = isFirstK;
        Mmad(l0C, l0A, l0B, mp);
        if ((mp.m / 16U) * (mp.n / 16U) < 10U) {
            PipeBarrier<PIPE_M>();
        }
    }

    __aicore__ inline void RunFixpipeOut(const GlobalTensor<int32_t>& dst,
        const LocalTensor<int32_t>& l0C, uint32_t curM, uint32_t subN) const
    {
        FixpipeParamsV220 fp{};
        // 64B-aligned nSize (Align16 int32) avoids slow scalar Fixpipe fallback on odd-N tail tiles;
        // safe because slotStride = Align32(min(n,tileN)) >= subColOff + Align16(subN).
        fp.nSize = static_cast<uint16_t>(Align16U32(subN));
        fp.mSize = static_cast<uint16_t>(curM);
        fp.srcStride = static_cast<uint16_t>(Align16U32(curM));
        fp.dstStride = t_->slotStride;
        fp.ndNum = 1;
        fp.reluEn = false;
        fp.quantPre = QuantMode_t::NoQuant;
        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(dst, l0C, fp);
    }

    template <int splitMode = 2, int streamMode = 2>
    __aicore__ inline void ProcessCube()
    {
        const uint32_t cubeId = GetBlockIdx();
        if (cubeId >= t_->cores) return;

        auto l1ABase = bufL1A_.Get<int8_t>();
        auto l1BBase = bufL1B_.Get<int8_t>();
        auto l0ABase = bufL0A_.Get<int8_t>();
        auto l0BBase = bufL0B_.Get<int8_t>();
        auto l0CBase = bufL0C_.Get<int32_t>();

        const event_t evA_M2_M1[2] = {
            static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_MTE1)),
            static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_MTE1))
        };
        const event_t evB_M2_M1[2] = {
            static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_MTE1)),
            static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_MTE1))
        };
        const event_t evA_M1_M2[2] = {
            static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE1_MTE2)),
            static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE1_MTE2))
        };
        const event_t evB_M1_M2[2] = {
            static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE1_MTE2)),
            static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE1_MTE2))
        };
        const event_t evL0_M1_M[2] = {
            static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE1_M)),
            static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE1_M))
        };
        const event_t evL0_M_M1[2] = {
            static_cast<event_t>(pipe.FetchEventID(HardEvent::M_MTE1)),
            static_cast<event_t>(pipe.FetchEventID(HardEvent::M_MTE1))
        };
        const event_t evC_M_F[2] = {
            static_cast<event_t>(pipe.FetchEventID(HardEvent::M_FIX)),
            static_cast<event_t>(pipe.FetchEventID(HardEvent::M_FIX))
        };
        const event_t evC_F_M[2] = {
            static_cast<event_t>(pipe.FetchEventID(HardEvent::FIX_M)),
            static_cast<event_t>(pipe.FetchEventID(HardEvent::FIX_M))
        };

        SetFlag<HardEvent::M_MTE1>(evL0_M_M1[0]);
        SetFlag<HardEvent::M_MTE1>(evL0_M_M1[1]);
        SetFlag<HardEvent::FIX_M>(evC_F_M[0]);
        SetFlag<HardEvent::FIX_M>(evC_F_M[1]);

        const uint32_t maxPadM = t_->transposeX1 ? Align32U32(t_->tileM) : Align16U32(t_->tileM);
        const uint32_t maxPadN = t_->transposeX2 ? Align16U32(t_->tileN) : Align32U32(t_->tileN);
        const uint32_t kCap = Min(CUBE_L1A_SLOT_BYTES / maxPadM, CUBE_L1B_SLOT_BYTES / maxPadN);
        uint32_t l0Ping = 0;

        // Native Split-K Cube path: each AIC computes one (tileIdx, kIdx) partial INT32 slice
        // into L2 workspace, then synchronizes across AICs and wakes paired AIVs.
        const bool isSplitK = (splitMode == 0) ? false : ((splitMode == 1) ? true : (t_->splitK > 1U));
        if (isSplitK) {
            const uint32_t splitK = t_->splitK;
            const uint32_t tileIdx = cubeId / splitK;
            const uint32_t kIdx = cubeId % splitK;
            const uint32_t kStart = kIdx * t_->kChunk;
            const uint32_t myK = (kStart < t_->k) ? Min(t_->kChunk, t_->k - kStart) : 0U;
            const uint32_t colTiles = (t_->n + t_->tileN - 1U) / t_->tileN;
            const uint32_t row = (tileIdx / colTiles) * t_->tileM;
            const uint32_t col = (tileIdx % colTiles) * t_->tileN;
            const TileDesc td{row, col, Min(t_->tileM, t_->m - row), Min(t_->tileN, t_->n - col)};
            GlobalTensor<int32_t> dstSlot = ring_[uint64_t(cubeId) * t_->slotElements];
            const uint32_t mpNFull = t_->transposeX2 ? Align16U32(td.cols) : Align32U32(td.cols);
            const bool singleL0C = (Align16U32(td.rows) * mpNFull <= CUBE_L0C_SLOT_ELEMS);
            const uint32_t numSubN = singleL0C ? 1U : ((td.cols + 127U) / 128U);
            const uint32_t l0StepK = (singleL0C && td.cols > 128U) ? 128U : CUBE_L0_STEP_K;

            if (myK > 0U) {
                if (false) {
                    LoadA_GM2L1(l1ABase[0], td.row, kStart, td.rows, myK);
                    LoadB_GM2L1(l1BBase[0], td.col, kStart, td.cols, myK);
                    SetFlag<HardEvent::MTE2_MTE1>(evA_M2_M1[0]);
                    WaitFlag<HardEvent::MTE2_MTE1>(evA_M2_M1[0]);
                    for (uint32_t subIdx = 0; subIdx < numSubN; ++subIdx) {
                        const uint32_t subColOff = singleL0C ? 0U : (subIdx * 128U);
                        const uint32_t subN = singleL0C ? td.cols : Min(128U, td.cols - subColOff);
                        WaitFlag<HardEvent::FIX_M>(evC_F_M[subIdx]);
                        for (uint32_t kL0 = 0; kL0 < myK; kL0 += l0StepK) {
                            const uint32_t curL0K = Min(l0StepK, myK - kL0);
                            const uint32_t abSlot = l0Ping;
                            l0Ping ^= 1U;
                            WaitFlag<HardEvent::M_MTE1>(evL0_M_M1[abSlot]);
                            LoadA_L1ToL0A(l0ABase[abSlot * CUBE_L0_SLOT_BYTES], l1ABase[0], td.rows, myK, td.rows, curL0K, kL0);
                            LoadB_L1ToL0B(l0BBase[abSlot * CUBE_L0_SLOT_BYTES], l1BBase[0], td.cols, myK, subN, curL0K, subColOff, kL0);
                            SetFlag<HardEvent::MTE1_M>(evL0_M1_M[abSlot]);
                            WaitFlag<HardEvent::MTE1_M>(evL0_M1_M[abSlot]);
                            RunMmadStep(l0CBase[subIdx * CUBE_L0C_SLOT_ELEMS],
                                        l0ABase[abSlot * CUBE_L0_SLOT_BYTES],
                                        l0BBase[abSlot * CUBE_L0_SLOT_BYTES],
                                        td.rows, subN, curL0K, kL0 == 0U);
                            SetFlag<HardEvent::M_MTE1>(evL0_M_M1[abSlot]);
                        }
                        SetFlag<HardEvent::M_FIX>(evC_M_F[subIdx]);
                        WaitFlag<HardEvent::M_FIX>(evC_M_F[subIdx]);
                        RunFixpipeOut(dstSlot[subColOff], l0CBase[subIdx * CUBE_L0C_SLOT_ELEMS], td.rows, subN);
                        SetFlag<HardEvent::FIX_M>(evC_F_M[subIdx]);
                    }
                } else {
                    const uint32_t kStepL1 = (Min(kCap, 1024U) / CUBE_L0_STEP_K) * CUBE_L0_STEP_K;
                    const uint32_t numKChunks = (myK + kStepL1 - 1U) / kStepL1;
                    for (uint32_t kChunk = 0; kChunk < numKChunks; ++kChunk) {
                        const uint32_t off = kChunk * kStepL1;
                        const uint32_t curL1K = Min(kStepL1, myK - off);
                        LoadA_GM2L1(l1ABase[0], td.row, kStart + off, td.rows, curL1K);
                        LoadB_GM2L1(l1BBase[0], td.col, kStart + off, td.cols, curL1K);
                        SetFlag<HardEvent::MTE2_MTE1>(evA_M2_M1[0]);
                        WaitFlag<HardEvent::MTE2_MTE1>(evA_M2_M1[0]);
                        for (uint32_t subIdx = 0; subIdx < numSubN; ++subIdx) {
                            const uint32_t subColOff = singleL0C ? 0U : (subIdx * 128U);
                            const uint32_t subN = singleL0C ? td.cols : Min(128U, td.cols - subColOff);
                            if (kChunk == 0U) WaitFlag<HardEvent::FIX_M>(evC_F_M[subIdx]);
                            for (uint32_t kIn = 0; kIn < curL1K; kIn += l0StepK) {
                                const uint32_t curL0K = Min(l0StepK, curL1K - kIn);
                                WaitFlag<HardEvent::M_MTE1>(evL0_M_M1[0]);
                                LoadA_L1ToL0A(l0ABase[0], l1ABase[0], td.rows, curL1K, td.rows, curL0K, kIn);
                                LoadB_L1ToL0B(l0BBase[0], l1BBase[0], td.cols, curL1K, subN, curL0K, subColOff, kIn);
                                SetFlag<HardEvent::MTE1_M>(evL0_M1_M[0]);
                                WaitFlag<HardEvent::MTE1_M>(evL0_M1_M[0]);
                                RunMmadStep(l0CBase[subIdx * CUBE_L0C_SLOT_ELEMS], l0ABase[0], l0BBase[0],
                                            td.rows, subN, curL0K, (kChunk == 0U && kIn == 0U));
                                SetFlag<HardEvent::M_MTE1>(evL0_M_M1[0]);
                            }
                            if (kChunk + 1U == numKChunks) {
                                SetFlag<HardEvent::M_FIX>(evC_M_F[subIdx]);
                                WaitFlag<HardEvent::M_FIX>(evC_M_F[subIdx]);
                                RunFixpipeOut(dstSlot[subColOff], l0CBase[subIdx * CUBE_L0C_SLOT_ELEMS], td.rows, subN);
                                SetFlag<HardEvent::FIX_M>(evC_F_M[subIdx]);
                            }
                        }
                        SetFlag<HardEvent::MTE1_MTE2>(evA_M1_M2[0]);
                        WaitFlag<HardEvent::MTE1_MTE2>(evA_M1_M2[0]);
                    }
                }
            }
            CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_READY_0);
            WaitFlag<HardEvent::FIX_M>(evC_F_M[0]);
            WaitFlag<HardEvent::FIX_M>(evC_F_M[1]);
            WaitFlag<HardEvent::M_MTE1>(evL0_M_M1[0]);
            WaitFlag<HardEvent::M_MTE1>(evL0_M_M1[1]);
            PipeBarrier<PIPE_ALL>();
            return;
        }

        const WorkRange wr = ComputeRange(cubeId);
        if (wr.iterCount == 0) {
            WaitFlag<HardEvent::FIX_M>(evC_F_M[0]);
            WaitFlag<HardEvent::FIX_M>(evC_F_M[1]);
            WaitFlag<HardEvent::M_MTE1>(evL0_M_M1[0]);
            WaitFlag<HardEvent::M_MTE1>(evL0_M_M1[1]);
            return;
        }
        const uint32_t ringSlots = t_->small.slotElements ? t_->small.slotElements : QUANT_MATMUL_RING_SLOTS;
        const uint32_t ringMask = ringSlots - 1U;
        GlobalTensor<int32_t> myRing = ring_[uint64_t(cubeId) * ringSlots * t_->slotElements];
        const uint32_t kAligned = Align32U32(t_->k);
        // Single-tile AICs with K >= 512 benefit from rotated L1-pipelined Streamed-K (overlaps MTE2/Cube & staggers L2).
        const bool singleTileStream = (wr.iterCount == 1U) && (t_->k >= 512U) && (kCap >= 256U);
        const bool fullKInL1 = (streamMode == 0) ? true :
            ((streamMode == 1) ? false : ((!singleTileStream) && (kAligned <= kCap) && (kAligned <= 2048U)));

        if (fullKInL1) {
            constexpr uint32_t INVALID_KEY = 0xFFFFFFFFU;
            uint32_t aSlotRow[2] = {INVALID_KEY, INVALID_KEY};
            uint32_t bSlotCol[2] = {INVALID_KEY, INVALID_KEY};
            bool aInFlight[2] = {false, false};
            bool bInFlight[2] = {false, false};
            bool aPendingM1M2[2] = {false, false};
            bool bPendingM1M2[2] = {false, false};
            uint32_t l0cPing = 0;

            for (uint32_t iter = 0; iter < wr.iterCount; ++iter) {
                const TileDesc td = GetWorkTile(wr, iter);
                const uint32_t slot = iter & ringMask;
                GlobalTensor<int32_t> slotPtr = myRing[uint64_t(slot) * t_->slotElements];

                uint32_t curA = 0;
                if (aSlotRow[0] == td.row) {
                    curA = 0;
                } else if (aSlotRow[1] == td.row) {
                    curA = 1;
                } else {
                    if (aPendingM1M2[0]) {
                        WaitFlag<HardEvent::MTE1_MTE2>(evA_M1_M2[0]);
                        aPendingM1M2[0] = false;
                    }
                    LoadA_GM2L1(l1ABase[0], td.row, 0, td.rows, t_->k);
                    SetFlag<HardEvent::MTE2_MTE1>(evA_M2_M1[0]);
                    aInFlight[0] = true;
                    aSlotRow[0] = td.row;
                    curA = 0;
                }

                uint32_t curB = 0;
                if (bSlotCol[0] == td.col) {
                    curB = 0;
                } else if (bSlotCol[1] == td.col) {
                    curB = 1;
                } else {
                    if (bPendingM1M2[0]) {
                        WaitFlag<HardEvent::MTE1_MTE2>(evB_M1_M2[0]);
                        bPendingM1M2[0] = false;
                    }
                    LoadB_GM2L1(l1BBase[0], td.col, 0, td.cols, t_->k);
                    SetFlag<HardEvent::MTE2_MTE1>(evB_M2_M1[0]);
                    bInFlight[0] = true;
                    bSlotCol[0] = td.col;
                    curB = 0;
                }

                // Consume any stale MTE1->MTE2 free flag on reused cached slots before next prefetch.
                if (aPendingM1M2[curA]) {
                    WaitFlag<HardEvent::MTE1_MTE2>(evA_M1_M2[curA]);
                    aPendingM1M2[curA] = false;
                }
                if (bPendingM1M2[curB]) {
                    WaitFlag<HardEvent::MTE1_MTE2>(evB_M1_M2[curB]);
                    bPendingM1M2[curB] = false;
                }

                // Prefetch next tile's A and/or B into alternate L1 slot while current tile runs Cube.
                if (iter + 1U < wr.iterCount) {
                    const TileDesc nextTd = GetWorkTile(wr, iter + 1U);
                    if (nextTd.row != aSlotRow[0] && nextTd.row != aSlotRow[1]) {
                        const uint32_t nxtA = curA ^ 1U;
                        if (aPendingM1M2[nxtA]) {
                            WaitFlag<HardEvent::MTE1_MTE2>(evA_M1_M2[nxtA]);
                            aPendingM1M2[nxtA] = false;
                        }
                        LoadA_GM2L1(l1ABase[nxtA * CUBE_L1A_SLOT_BYTES], nextTd.row, 0, nextTd.rows, t_->k);
                        SetFlag<HardEvent::MTE2_MTE1>(evA_M2_M1[nxtA]);
                        aInFlight[nxtA] = true;
                        aSlotRow[nxtA] = nextTd.row;
                    }
                    if (nextTd.col != bSlotCol[0] && nextTd.col != bSlotCol[1]) {
                        const uint32_t nxtB = curB ^ 1U;
                        if (bPendingM1M2[nxtB]) {
                            WaitFlag<HardEvent::MTE1_MTE2>(evB_M1_M2[nxtB]);
                            bPendingM1M2[nxtB] = false;
                        }
                        LoadB_GM2L1(l1BBase[nxtB * CUBE_L1B_SLOT_BYTES], nextTd.col, 0, nextTd.cols, t_->k);
                        SetFlag<HardEvent::MTE2_MTE1>(evB_M2_M1[nxtB]);
                        bInFlight[nxtB] = true;
                        bSlotCol[nxtB] = nextTd.col;
                    }
                }

                if (aInFlight[curA]) {
                    WaitFlag<HardEvent::MTE2_MTE1>(evA_M2_M1[curA]);
                    aInFlight[curA] = false;
                }
                if (bInFlight[curB]) {
                    WaitFlag<HardEvent::MTE2_MTE1>(evB_M2_M1[curB]);
                    bInFlight[curB] = false;
                }

                LocalTensor<int8_t> l1A = l1ABase[curA * CUBE_L1A_SLOT_BYTES];
                LocalTensor<int8_t> l1B = l1BBase[curB * CUBE_L1B_SLOT_BYTES];
                const uint32_t mpNFull = t_->transposeX2 ? Align16U32(td.cols) : Align32U32(td.cols);
                const bool singleL0C = (Align16U32(td.rows) * mpNFull <= CUBE_L0C_SLOT_ELEMS);
                const uint32_t numSubN = singleL0C ? 1U : ((td.cols + 127U) / 128U);
                const uint32_t l0StepK = (singleL0C && td.cols > 128U) ? 128U : CUBE_L0_STEP_K;
                for (uint32_t subIdx = 0; subIdx < numSubN; ++subIdx) {
                    const uint32_t subColOff = singleL0C ? 0U : (subIdx * 128U);
                    const uint32_t subN = singleL0C ? td.cols : Min(128U, td.cols - subColOff);
                    const uint32_t cSlot = l0cPing;
                    l0cPing ^= 1U;

                    WaitFlag<HardEvent::FIX_M>(evC_F_M[cSlot]);
                    for (uint32_t kL0 = 0; kL0 < t_->k; kL0 += l0StepK) {
                        const uint32_t curL0K = Min(l0StepK, t_->k - kL0);
                        const uint32_t abSlot = l0Ping;
                        l0Ping ^= 1U;
                        WaitFlag<HardEvent::M_MTE1>(evL0_M_M1[abSlot]);
                        LoadA_L1ToL0A(l0ABase[abSlot * CUBE_L0_SLOT_BYTES], l1A, td.rows, t_->k, td.rows, curL0K, kL0);
                        LoadB_L1ToL0B(l0BBase[abSlot * CUBE_L0_SLOT_BYTES], l1B, td.cols, t_->k, subN, curL0K, subColOff, kL0);
                        SetFlag<HardEvent::MTE1_M>(evL0_M1_M[abSlot]);
                        WaitFlag<HardEvent::MTE1_M>(evL0_M1_M[abSlot]);
                        RunMmadStep(l0CBase[cSlot * CUBE_L0C_SLOT_ELEMS],
                                    l0ABase[abSlot * CUBE_L0_SLOT_BYTES],
                                    l0BBase[abSlot * CUBE_L0_SLOT_BYTES],
                                    td.rows, subN, curL0K, kL0 == 0U);
                        SetFlag<HardEvent::M_MTE1>(evL0_M_M1[abSlot]);
                    }
                    SetFlag<HardEvent::M_FIX>(evC_M_F[cSlot]);
                    if (subIdx == 0U && iter >= ringSlots) {
                        CrossCoreWaitFlag(FLAG_DONE_0 + slot);
                    }
                    WaitFlag<HardEvent::M_FIX>(evC_M_F[cSlot]);
                    RunFixpipeOut(slotPtr[subColOff], l0CBase[cSlot * CUBE_L0C_SLOT_ELEMS], td.rows, subN);
                    SetFlag<HardEvent::FIX_M>(evC_F_M[cSlot]);
                }

                SetFlag<HardEvent::MTE1_MTE2>(evA_M1_M2[curA]);
                aPendingM1M2[curA] = true;
                SetFlag<HardEvent::MTE1_MTE2>(evB_M1_M2[curB]);
                bPendingM1M2[curB] = true;
                CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_READY_0 + slot);
            }

            if (aPendingM1M2[0]) WaitFlag<HardEvent::MTE1_MTE2>(evA_M1_M2[0]);
            if (aPendingM1M2[1]) WaitFlag<HardEvent::MTE1_MTE2>(evA_M1_M2[1]);
            if (bPendingM1M2[0]) WaitFlag<HardEvent::MTE1_MTE2>(evB_M1_M2[0]);
            if (bPendingM1M2[1]) WaitFlag<HardEvent::MTE1_MTE2>(evB_M1_M2[1]);
        } else {
            const uint32_t kStepL1 = (Min(kCap, 1024U) / CUBE_L0_STEP_K) * CUBE_L0_STEP_K;
            const uint32_t numKChunks = (t_->k + kStepL1 - 1U) / kStepL1;
            for (uint32_t iter = 0; iter < wr.iterCount; ++iter) {
                const TileDesc td = GetWorkTile(wr, iter);
                const uint32_t slot = iter & ringMask;
                GlobalTensor<int32_t> slotPtr = myRing[uint64_t(slot) * t_->slotElements];
                const uint32_t mpNFull = t_->transposeX2 ? Align16U32(td.cols) : Align32U32(td.cols);
                const bool singleL0C = (Align16U32(td.rows) * mpNFull <= CUBE_L0C_SLOT_ELEMS);
                const uint32_t numSubN = singleL0C ? 1U : ((td.cols + 127U) / 128U);
                const uint32_t l0StepK = (singleL0C && td.cols > 128U) ? 128U : CUBE_L0_STEP_K;

                for (uint32_t kChunk = 0; kChunk < numKChunks; ++kChunk) {
                    const uint32_t k0 = kChunk * kStepL1;
                    const uint32_t curL1K = Min(kStepL1, t_->k - k0);
                    LoadA_GM2L1(l1ABase[0], td.row, k0, td.rows, curL1K);
                    LoadB_GM2L1(l1BBase[0], td.col, k0, td.cols, curL1K);
                    SetFlag<HardEvent::MTE2_MTE1>(evA_M2_M1[0]);
                    WaitFlag<HardEvent::MTE2_MTE1>(evA_M2_M1[0]);

                    for (uint32_t subIdx = 0; subIdx < numSubN; ++subIdx) {
                        const uint32_t subColOff = singleL0C ? 0U : (subIdx * 128U);
                        const uint32_t subN = singleL0C ? td.cols : Min(128U, td.cols - subColOff);
                        const uint32_t cSlot = (numSubN == 2U) ? subIdx : (iter & 1U);
                        if (kChunk == 0U) WaitFlag<HardEvent::FIX_M>(evC_F_M[cSlot]);
                        for (uint32_t kIn = 0; kIn < curL1K; kIn += l0StepK) {
                            const uint32_t curL0K = Min(l0StepK, curL1K - kIn);
                            WaitFlag<HardEvent::M_MTE1>(evL0_M_M1[0]);
                            LoadA_L1ToL0A(l0ABase[0], l1ABase[0], td.rows, curL1K, td.rows, curL0K, kIn);
                            LoadB_L1ToL0B(l0BBase[0], l1BBase[0], td.cols, curL1K, subN, curL0K, subColOff, kIn);
                            SetFlag<HardEvent::MTE1_M>(evL0_M1_M[0]);
                            WaitFlag<HardEvent::MTE1_M>(evL0_M1_M[0]);
                            RunMmadStep(l0CBase[cSlot * CUBE_L0C_SLOT_ELEMS], l0ABase[0], l0BBase[0],
                                        td.rows, subN, curL0K, (kChunk == 0U && kIn == 0U));
                            SetFlag<HardEvent::M_MTE1>(evL0_M_M1[0]);
                        }
                        if (kChunk + 1U == numKChunks) {
                            SetFlag<HardEvent::M_FIX>(evC_M_F[cSlot]);
                            if (subIdx == 0U && iter >= ringSlots) {
                                CrossCoreWaitFlag(FLAG_DONE_0 + slot);
                            }
                            WaitFlag<HardEvent::M_FIX>(evC_M_F[cSlot]);
                            RunFixpipeOut(slotPtr[subColOff], l0CBase[cSlot * CUBE_L0C_SLOT_ELEMS], td.rows, subN);
                            SetFlag<HardEvent::FIX_M>(evC_F_M[cSlot]);
                        }
                    }
                    SetFlag<HardEvent::MTE1_MTE2>(evA_M1_M2[0]);
                    WaitFlag<HardEvent::MTE1_MTE2>(evA_M1_M2[0]);
                }
                CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_READY_0 + slot);
            }
        }

        WaitFlag<HardEvent::FIX_M>(evC_F_M[0]);
        WaitFlag<HardEvent::FIX_M>(evC_F_M[1]);
        WaitFlag<HardEvent::M_MTE1>(evL0_M_M1[0]);
        WaitFlag<HardEvent::M_MTE1>(evL0_M_M1[1]);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void LoadRingBatch(const LocalTensor<int32_t>& iBuf,
        const GlobalTensor<int32_t>& ringRowPtr, uint32_t batchRows, uint32_t cols,
        uint32_t rowStrideUb, event_t evV2M)
    {
        if (cols == t_->slotStride) {
            DataCopy(iBuf, ringRowPtr, batchRows * cols);
            return;
        }
        const uint32_t alignedInts = (cols + 7) / 8 * 8;
        const uint32_t batchElems = batchRows * rowStrideUb;
        const uint32_t padded = (batchElems + 63) / 64 * 64;
        if (rowStrideUb > alignedInts || padded > batchElems) {
            Duplicate(iBuf, int32_t(0), 64, static_cast<uint8_t>(padded / 64), 1, 8);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(evV2M);
            WaitFlag<HardEvent::V_MTE2>(evV2M);
        }
        const DataCopyExtParams readParams{
            static_cast<uint16_t>(batchRows),
            cols * 4,
            (t_->slotStride - cols) * 4,
            (rowStrideUb - alignedInts) / 8,
            0
        };
        DataCopyPad(iBuf, ringRowPtr, readParams,
                    {true, 0, static_cast<uint8_t>(alignedInts - cols), 0});
    }

    __aicore__ inline void ActivateBatch(const LocalTensor<int32_t>& iBuf,
        const LocalTensor<half>& hDst, uint32_t batchElems, float merged,
        const LocalTensor<float>& f, const LocalTensor<float>& g,
        const LocalTensor<half>& maxVecH, bool zeroTail)
    {
        const uint32_t padded = (batchElems + 63U) & ~63U;
        const uint8_t rep = static_cast<uint8_t>(padded / 64U);
        if (zeroTail && padded > batchElems) {
            Duplicate(iBuf[batchElems], int32_t(0), padded - batchElems, 1, 1, 8);
            PipeBarrier<PIPE_V>();
        }
        const UnaryRepeatParams u1{1, 1, 8, 8};
        const UnaryRepeatParams f2h{1, 1, 4, 8};
        const UnaryRepeatParams h2f{1, 1, 8, 4};
        const BinaryRepeatParams b1{1, 1, 1, 8, 8, 8};

        const uint8_t repH = rep >> 1;
        auto hG = f.ReinterpretCast<half>();

        Cast(f, iBuf, RoundMode::CAST_RINT, 64, rep, u1);
        PipeBarrier<PIPE_V>(); Muls(f, f, merged, 64, rep, u1);
        PipeBarrier<PIPE_V>(); Cast(hDst, f, RoundMode::CAST_RINT, 64, rep, f2h);  // FP16 rounding point 1 (H)
        PipeBarrier<PIPE_V>();
        if (repH > 0U) {
            Mins(hG, hDst, static_cast<half>(12.0f), 128, repH, u1);
        }
        if (rep & 1U) {
            const uint32_t tailOff = uint32_t(repH) * 128U;
            if (repH > 0U) PipeBarrier<PIPE_V>();
            Mins(hG[tailOff], hDst[tailOff], static_cast<half>(12.0f), 64, 1, {1, 1, 4, 4});
        }
        PipeBarrier<PIPE_V>(); Cast(g, hG, RoundMode::CAST_NONE, 64, rep, h2f);
        PipeBarrier<PIPE_V>(); Exp(g, g, 64, rep, u1);
        PipeBarrier<PIPE_V>(); Adds(f, g, 1.0f, 64, rep, u1);                      // Reuse f as denom (exp + 1)
        PipeBarrier<PIPE_V>(); Div(g, g, f, 64, rep, b1);
        PipeBarrier<PIPE_V>(); Cast(hG, g, RoundMode::CAST_RINT, 64, rep, f2h);    // FP16 rounding point 2 (G)
        PipeBarrier<PIPE_V>();
        if (repH > 0) {
            // Exact FP16 Mul(G, H): bit-identical to FP16(FP32(G) * FP32(H)) across all 63488 finite FP16s.
            Mul(hDst, hG, hDst, 128, repH, b1);                                    // FP16 rounding point 3 (U)
            PipeBarrier<PIPE_V>();
            Abs(hG, hDst, 128, repH, u1);
        }
        if (rep & 1U) {
            const uint32_t tailOff = uint32_t(repH) * 128U;
            const UnaryRepeatParams h64{1, 1, 4, 4};
            const BinaryRepeatParams b64{1, 1, 1, 4, 4, 4};
            if (repH > 0) PipeBarrier<PIPE_V>();
            Mul(hDst[tailOff], hG[tailOff], hDst[tailOff], 64, 1, b64);
            PipeBarrier<PIPE_V>();
            Abs(hG[tailOff], hDst[tailOff], 64, 1, h64);
            PipeBarrier<PIPE_V>();
            AscendC::Max(maxVecH, maxVecH, hG[tailOff], 64, 1, b64);
        }
        if (repH > 0) {
            uint32_t r = repH;
            constexpr uint32_t kMaxRepeats = QUANT_MATMUL_MAX_HALFS / 128U;
            while (r > kMaxRepeats) {
                const uint32_t pairs = r >> 1;
                const uint32_t upper = r - pairs;
                PipeBarrier<PIPE_V>();
                AscendC::Max(hG, hG, hG[upper * 128U], 128, static_cast<uint8_t>(pairs), b1);
                r = upper;
            }
            PipeBarrier<PIPE_V>();
            AscendC::Max(maxVecH, maxVecH, hG, 128, static_cast<uint8_t>(r), b1);
        }
    }

    __aicore__ inline void QuantizeBatch(const LocalTensor<half>& hSrc,
        const LocalTensor<int8_t>& outDst, uint32_t batchElems,
        const LocalTensor<float>& f, const LocalTensor<float>& g,
        const LocalTensor<float>& denom, bool useMuls, float invScale)
    {
        const uint32_t padded = (batchElems + 63) / 64 * 64;
        const uint8_t rep = static_cast<uint8_t>(padded / 64);
        const UnaryRepeatParams u1{1, 1, 8, 8};
        const UnaryRepeatParams f2h{1, 1, 4, 8};
        const UnaryRepeatParams h2f{1, 1, 8, 4};

        Cast(f, hSrc, RoundMode::CAST_NONE, 64, rep, h2f);
        if (useMuls) {
            PipeBarrier<PIPE_V>(); Muls(f, f, invScale, 64, rep, u1);
        } else {
            PipeBarrier<PIPE_V>(); Div(f, f, denom, 64, rep, {1, 1, 0, 8, 8, 0});
        }
        auto s16 = g.ReinterpretCast<int16_t>();
        auto hScratch = f.ReinterpretCast<half>();
        PipeBarrier<PIPE_V>(); Cast(s16, f, RoundMode::CAST_RINT, 64, rep, f2h);
        PipeBarrier<PIPE_V>(); Cast(hScratch, s16, RoundMode::CAST_RINT, 64, rep, {1, 1, 4, 4});
        PipeBarrier<PIPE_V>(); Cast(outDst, hScratch, RoundMode::CAST_RINT, 64, rep, {1, 1, 2, 4});
    }

    __aicore__ inline void StoreYBatch(const GlobalTensor<int8_t>& yDst,
        const LocalTensor<int8_t>& outBuf, uint32_t batchRows, uint32_t cols)
    {
        if (cols == t_->n && (t_->n % 32 == 0)) {
            DataCopy(yDst, outBuf, batchRows * cols);
        } else if ((cols & 31U) == 0U && (t_->n & 31U) == 0U && (t_->tileN & 31U) == 0U &&
                   ((t_->n - cols) >> 5) <= 65535U) {
            DataCopy(yDst, outBuf, DataCopyParams{
                static_cast<uint16_t>(batchRows),
                static_cast<uint16_t>(cols >> 5),
                0,
                static_cast<uint16_t>((t_->n - cols) >> 5)
            });
        } else {
            const DataCopyExtParams writeParams{
                static_cast<uint16_t>(batchRows),
                cols,
                0,
                t_->n - cols,
                0
            };
            DataCopyPad(yDst, outBuf, writeParams);
        }
    }

    template <bool dualAiv>
    __aicore__ inline void SplitMyRows(uint32_t rows, uint32_t subId,
        uint32_t& myRowOff, uint32_t& myRows) const
    {
        if constexpr (!dualAiv) {
            myRowOff = 0;
            myRows = rows;
        } else if (t_->partitionMode == 1) {
            const uint32_t split = Min(rows, t_->stripM / 2);
            myRowOff = subId ? split : 0;
            myRows = subId ? (rows - split) : split;
        } else {
            const uint32_t split = (rows + 1) / 2;
            myRowOff = subId ? split : 0;
            myRows = subId ? (rows - split) : split;
        }
    }

    template <bool dualAiv, int splitMode = 2, int spillMode = 2>
    __aicore__ inline void ProcessVector()
    {
        const uint32_t worker = GetBlockIdx();
        const uint32_t workers = t_->vectorWorkers;
        const uint32_t cubeId = dualAiv ? worker / 2 : worker;
        const uint32_t subId = dualAiv ? GetSubBlockIdx() : 0;

        const bool isSplitK = (splitMode == 0) ? false : ((splitMode == 1) ? true : (t_->splitK > 1U));
        WorkRange wr{};
        TileDesc spTd{};
        uint32_t spTileIdx = 0, spRowOff = 0, spRows = 0;
        if (isSplitK) {
            if (cubeId < t_->cores) {
                const uint32_t splitK = t_->splitK;
                spTileIdx = cubeId / splitK;
                const uint32_t colTiles = (t_->n + t_->tileN - 1U) / t_->tileN;
                const uint32_t row = (spTileIdx / colTiles) * t_->tileM;
                const uint32_t col = (spTileIdx % colTiles) * t_->tileN;
                spTd = {row, col, Min(t_->tileM, t_->m - row), Min(t_->tileN, t_->n - col)};
                const uint32_t tileWorkers = (dualAiv ? 2U : 1U) * splitK;
                const uint32_t subWorker = (cubeId % splitK) * (dualAiv ? 2U : 1U) + subId;
                const uint32_t qR = spTd.rows / tileWorkers;
                const uint32_t rR = spTd.rows % tileWorkers;
                spRows = qR + (subWorker < rR ? 1U : 0U);
                spRowOff = subWorker * qR + Min(subWorker, rR);
            }
        } else if (cubeId < t_->cores) {
            wr = ComputeRange(cubeId);
        }

        auto iBase = bufI_.Get<int32_t>();
        auto f = bufF_.Get<float>();
        auto g = bufG_.Get<float>();
        auto maxVecH = bufReduce_.Get<half>();
        auto uBase = bufU_.Get<half>();

        const float merged = s1_.GetValue(0) * s2_.GetValue(0);
        Duplicate(maxVecH, static_cast<half>(0.0f), 128,
                  static_cast<uint8_t>(QUANT_MATMUL_MAX_HALFS / 128U), 1, 8);
        PipeBarrier<PIPE_V>();

        const bool isSpill = (spillMode == 0) ? false : ((spillMode == 1) ? true : (t_->localHalfElements == 0));
        const uint32_t ringSlots = t_->small.slotElements ? t_->small.slotElements : QUANT_MATMUL_RING_SLOTS;
        const uint32_t ringMask = ringSlots - 1U;
        GlobalTensor<int32_t> myRing = ring_[uint64_t(cubeId) * ringSlots * t_->slotElements];

        const event_t evM2V[2] = {
            static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V)),
            static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V))
        };
        const event_t evV2M[2] = {
            static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE2)),
            static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE2))
        };
        const event_t evV2MZero = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE2));
        const event_t evV2M3[2] = {
            static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE3)),
            static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE3))
        };
        const event_t evM32V[2] = {
            static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_V)),
            static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_V))
        };
        const event_t evV2S = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));
        const event_t evM2S = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_S));

        if (isSplitK && workers > 1) {
            if (cubeId < t_->cores) {
                CrossCoreWaitFlag(FLAG_READY_0);
            }
            SyncAll<true>();
        }

        SetFlag<HardEvent::V_MTE2>(evV2M[0]);
        SetFlag<HardEvent::V_MTE2>(evV2M[1]);
        SetFlag<HardEvent::MTE3_V>(evM32V[0]);
        SetFlag<HardEvent::MTE3_V>(evM32V[1]);

        // Pass 1: Overlapped Cube -> L2 RingSlot -> Activate -> UB U (or 2D GM u_).
        uint32_t uCursor = 0;
        if (isSplitK) {
            if (cubeId < t_->cores && spRows > 0U) {
                const uint32_t splitK = t_->splitK;
                const uint32_t baseSlot = spTileIdx * splitK;
                const uint32_t rowStrideUb = (spTd.cols + 31U) / 32U * 32U;
                const uint32_t batchRowsMax = vectorTile_ / rowStrideUb;
                const bool zeroTail = (spTd.cols == t_->slotStride);
                auto accI = g.ReinterpretCast<int32_t>();
                const BinaryRepeatParams bAdd{1, 1, 1, 8, 8, 8};

                for (uint32_t r = 0; r < spRows; r += batchRowsMax) {
                    const uint32_t bRows = Min(batchRowsMax, spRows - r);
                    const uint32_t batchElems = bRows * rowStrideUb;
                    const uint32_t padded = (batchElems + 63U) & ~63U;
                    const uint8_t rep = static_cast<uint8_t>(padded / 64U);
                    const uint64_t rowOff = uint64_t(spRowOff + r) * t_->slotStride;

                    for (uint32_t s = 0U; s < splitK; ++s) {
                        LocalTensor<int32_t> dstI = (s == 0U) ? accI : iBase;
                        LoadRingBatch(dstI, ring_[uint64_t(baseSlot + s) * t_->slotElements + rowOff],
                                      bRows, spTd.cols, rowStrideUb, evV2MZero);
                        SetFlag<HardEvent::MTE2_V>(evM2V[0]);
                        WaitFlag<HardEvent::MTE2_V>(evM2V[0]);
                        if (s > 0U) {
                            Add(accI, accI, iBase, 64, rep, bAdd);
                            PipeBarrier<PIPE_V>();
                        }
                        SetFlag<HardEvent::V_MTE2>(evV2MZero);
                        WaitFlag<HardEvent::V_MTE2>(evV2MZero);
                    }
                    ActivateBatch(accI, uBase[uCursor], batchElems, merged, f, g, maxVecH, zeroTail);
                    uCursor += batchElems;
                    if (r + batchRowsMax < spRows) {
                        SetFlag<HardEvent::V_MTE2>(evV2MZero);
                        WaitFlag<HardEvent::V_MTE2>(evV2MZero);
                    }
                }
            }
        } else {
            for (uint32_t iter = 0; iter < wr.iterCount; ++iter) {
                const uint32_t slot = iter & ringMask;
                const bool needSignalDone = (iter + ringSlots < wr.iterCount);
                const TileDesc td = GetWorkTile(wr, iter);
                uint32_t myRowOff = 0, myRows = 0;
                SplitMyRows<dualAiv>(td.rows, subId, myRowOff, myRows);

                GlobalTensor<int32_t> slotPtr = myRing[uint64_t(slot) * t_->slotElements];
                const uint32_t rowStrideUb = (td.cols + 31) / 32 * 32;
                const uint32_t batchRowsMax = vectorTile_ / rowStrideUb;
                const uint32_t numBatches = (myRows + batchRowsMax - 1) / batchRowsMax;
                const bool zeroTail = (td.cols == t_->slotStride);

                CrossCoreWaitFlag(FLAG_READY_0 + slot);
                if (myRows == 0) {
                    if (needSignalDone) CrossCoreSetFlag<0x2, PIPE_MTE2>(FLAG_DONE_0 + slot);
                    continue;
                }
                for (uint32_t b = 0; b < numBatches; ++b) {
                    const uint32_t rCur = b * batchRowsMax;
                    const uint32_t bRowsCur = Min(batchRowsMax, myRows - rCur);
                    const uint32_t batchElems = bRowsCur * rowStrideUb;

                    WaitFlag<HardEvent::V_MTE2>(evV2M[0]);
                    LoadRingBatch(iBase, slotPtr[(myRowOff + rCur) * t_->slotStride],
                                  bRowsCur, td.cols, rowStrideUb, evV2MZero);
                    SetFlag<HardEvent::MTE2_V>(evM2V[0]);
                    if (b + 1 == numBatches && needSignalDone) {
                        CrossCoreSetFlag<0x2, PIPE_MTE2>(FLAG_DONE_0 + slot);
                    }
                    WaitFlag<HardEvent::MTE2_V>(evM2V[0]);
                    if (isSpill) WaitFlag<HardEvent::MTE3_V>(evM32V[0]);

                    LocalTensor<half> hDst = isSpill ? uBase : uBase[uCursor];
                    ActivateBatch(iBase, hDst, batchElems, merged, f, g, maxVecH, zeroTail);
                    SetFlag<HardEvent::V_MTE2>(evV2M[0]);

                    if (isSpill) {
                        SetFlag<HardEvent::V_MTE3>(evV2M3[0]);
                        WaitFlag<HardEvent::V_MTE3>(evV2M3[0]);
                        GlobalTensor<half> uDst = u_[uint64_t(td.row + myRowOff + rCur) * t_->uPitch + td.col];
                        if (rowStrideUb == t_->uPitch) {
                            DataCopy(uDst, hDst, batchElems);
                        } else {
                            DataCopy(uDst, hDst, DataCopyParams{
                                static_cast<uint16_t>(bRowsCur),
                                static_cast<uint16_t>(rowStrideUb >> 4),
                                0,
                                static_cast<uint16_t>((t_->uPitch - rowStrideUb) >> 4)
                            });
                        }
                        SetFlag<HardEvent::MTE3_V>(evM32V[0]);
                    }
                    uCursor += batchElems;
                }
            }
        }

        WaitFlag<HardEvent::V_MTE2>(evV2M[0]);
        WaitFlag<HardEvent::V_MTE2>(evV2M[1]);
        WaitFlag<HardEvent::MTE3_V>(evM32V[0]);
        WaitFlag<HardEvent::MTE3_V>(evM32V[1]);

        // Zero-scratch FP16 binary-tree max reduction -> single-repeat FP32 WholeReduceMax.
        const BinaryRepeatParams b1{1, 1, 1, 8, 8, 8};
        uint32_t rRed = QUANT_MATMUL_MAX_HALFS / 128U;
        PipeBarrier<PIPE_V>();
        while (rRed > 1) {
            const uint32_t pairs = rRed / 2;
            const uint32_t upper = rRed - pairs;
            AscendC::Max(maxVecH, maxVecH, maxVecH[upper * 128U], 128, static_cast<uint8_t>(pairs), b1);
            PipeBarrier<PIPE_V>();
            rRed = upper;
        }
        AscendC::Max(maxVecH, maxVecH, maxVecH[64], 64, 1, {1, 1, 1, 4, 4, 4});
        PipeBarrier<PIPE_V>();
        Cast(f, maxVecH, RoundMode::CAST_NONE, 64, 1, {1, 1, 8, 4});
        PipeBarrier<PIPE_V>();
        WholeReduceMax(g, f, 64, 1, 1, 1, 8);
        float maximum = 0.0f;
        if (workers > 1) {
            SetFlag<HardEvent::V_MTE3>(evV2M3[0]);
            WaitFlag<HardEvent::V_MTE3>(evV2M3[0]);
            DataCopy(maxima_[worker * 32], g, 8);
            if (isSpill) PipeBarrier<PIPE_MTE3>();
            SyncAll<true>();
            auto stat = bufReduce_.Get<float>();
            DataCopy(stat, maxima_, workers * 32);
            SetFlag<HardEvent::MTE2_S>(evM2S);
            WaitFlag<HardEvent::MTE2_S>(evM2S);
            for (uint32_t c = 0; c < workers; ++c) maximum = Max(maximum, stat.GetValue(c * 32));
        } else {
            if (isSpill) {
                PipeBarrier<PIPE_ALL>();
            }
            SetFlag<HardEvent::V_S>(evV2S);
            WaitFlag<HardEvent::V_S>(evV2S);
            maximum = g.GetValue(0);
        }
        const float scale = maximum > 0.0f ? maximum / 127.0f : 1.0f;
        if (worker == 0) {
            StoreScaleBypass(scaleAddr_, scale);
        }

        // Pass 2: Ping-Pong Quantize -> INT8 y using exact Muls (99.22%) with Div fallback (0.78%).
        // Alias 32B broadcast denom inside dead bufReduce_ and outBuf[0/1] inside dead bufI_.
        auto denom = bufReduce_.Get<float>();
        auto outPool = bufI_.Get<int8_t>();
        float invScale = 1.0f;
        const bool useMuls = TryExactInvScale(maximum, scale, invScale);
        if (!useMuls) {
            Duplicate(denom, scale, 8, 1, 1, 1);
            PipeBarrier<PIPE_V>();
        }

        SetFlag<HardEvent::MTE3_V>(evM32V[0]);
        SetFlag<HardEvent::MTE3_V>(evM32V[1]);

        if (isSplitK) {
            if (spRows > 0U) {
                uint32_t qCursor = 0;
                uint32_t qPing = 0;
                const uint32_t rowStrideUb = (spTd.cols + 31U) / 32U * 32U;
                const uint32_t batchRowsMax = vectorTile_ / rowStrideUb;
                for (uint32_t r = 0; r < spRows; r += batchRowsMax) {
                    const uint32_t bRows = Min(batchRowsMax, spRows - r);
                    const uint32_t batchElems = bRows * rowStrideUb;
                    const uint32_t outOff = (4U + 2U * qPing) * vectorTile_;
                    WaitFlag<HardEvent::MTE3_V>(evM32V[qPing]);
                    QuantizeBatch(uBase[qCursor], outPool[outOff], batchElems, f, g, denom, useMuls, invScale);
                    SetFlag<HardEvent::V_MTE3>(evV2M3[qPing]);
                    WaitFlag<HardEvent::V_MTE3>(evV2M3[qPing]);
                    StoreYBatch(y_[uint64_t(spTd.row + spRowOff + r) * t_->n + spTd.col],
                                outPool[outOff], bRows, spTd.cols);
                    SetFlag<HardEvent::MTE3_V>(evM32V[qPing]);
                    qCursor += batchElems;
                    qPing ^= 1U;
                }
            }
            WaitFlag<HardEvent::MTE3_V>(evM32V[0]);
            WaitFlag<HardEvent::MTE3_V>(evM32V[1]);
        } else if (!isSpill) {
            uint32_t qCursor = 0;
            uint32_t qPing = 0;
            for (uint32_t iter = 0; iter < wr.iterCount; ++iter) {
                const TileDesc td = GetWorkTile(wr, iter);
                uint32_t myRowOff = 0, myRows = 0;
                SplitMyRows<dualAiv>(td.rows, subId, myRowOff, myRows);
                if (myRows == 0) continue;
                const uint32_t rowStrideUb = (td.cols + 31) / 32 * 32;
                const uint32_t batchRowsMax = vectorTile_ / rowStrideUb;
                for (uint32_t r = 0; r < myRows; r += batchRowsMax) {
                    const uint32_t bRows = Min(batchRowsMax, myRows - r);
                    const uint32_t batchElems = bRows * rowStrideUb;
                    const uint32_t outOff = (4U + 2U * qPing) * vectorTile_;
                    WaitFlag<HardEvent::MTE3_V>(evM32V[qPing]);
                    QuantizeBatch(uBase[qCursor], outPool[outOff], batchElems, f, g, denom, useMuls, invScale);
                    SetFlag<HardEvent::V_MTE3>(evV2M3[qPing]);
                    WaitFlag<HardEvent::V_MTE3>(evV2M3[qPing]);
                    StoreYBatch(y_[uint64_t(td.row + myRowOff + r) * t_->n + td.col],
                                outPool[outOff], bRows, td.cols);
                    PipeBarrier<PIPE_MTE3>();
                    SetFlag<HardEvent::MTE3_V>(evM32V[qPing]);
                    qCursor += batchElems;
                    qPing ^= 1U;
                }
            }
            WaitFlag<HardEvent::MTE3_V>(evM32V[0]);
            WaitFlag<HardEvent::MTE3_V>(evM32V[1]);
        } else if constexpr (spillMode == 1) {
            // 2x-Row Big-Burst Pass 2 from Tile-Contiguous U: uses full bufU_ (slot 0) + dead lower
            // bufI_ (slot 1) for 2x larger MTE2 reads & 2x larger contiguous StoreY bursts!
            const uint32_t qRows = t_->m / workers;
            const uint32_t rRows = t_->m % workers;
            const uint32_t p2RowStart = worker * qRows + Min(worker, rRows);
            const uint32_t p2Rows = qRows + (worker < rRows ? 1U : 0U);
            auto p2U1 = bufI_.Get<half>();
            uint32_t p2ChunkRows = vectorTile_ / t_->uPitch;
            if (p2ChunkRows > 1U && ((p2ChunkRows * t_->uPitch) & 63U) != 0U) {
                p2ChunkRows &= ~1U;
            }
            const uint32_t p2BatchRowsMax = (2U * vectorTile_) / t_->uPitch;
            SetFlag<HardEvent::V_MTE2>(evV2M[0]);
            SetFlag<HardEvent::V_MTE2>(evV2M[1]);
            uint32_t qPing = 0;
            bool hasPending = false;
            uint32_t pRow = 0, pBRows = 0, pPing = 0;
            for (uint32_t r = 0; r < p2Rows; ) {
                const uint32_t curRow = p2RowStart + r;
                const uint32_t rb = curRow / t_->tileM;
                const uint32_t lr = curRow % t_->tileM;
                const uint32_t bRows = Min(Min(p2BatchRowsMax, p2Rows - r), t_->tileM - lr);
                const uint32_t batchElems = bRows * t_->uPitch;
                const uint64_t rbBase = uint64_t(rb) * t_->tileM * t_->uPitch;
                LocalTensor<half> curU = qPing ? p2U1 : uBase;
                WaitFlag<HardEvent::V_MTE2>(evV2M[qPing]);
                for (uint32_t col = 0; col < t_->n; col += t_->tileN) {
                    const uint32_t cCols = Min(t_->tileN, t_->n - col);
                    const uint32_t cStride = Align32U32(cCols);
                    const uint64_t srcOff = rbBase + uint64_t(col) * t_->tileM + uint64_t(lr) * cStride;
                    if (cStride == t_->uPitch) {
                        DataCopy(curU, u_[srcOff], batchElems);
                    } else {
                        DataCopy(curU[col], u_[srcOff], DataCopyParams{
                            static_cast<uint16_t>(bRows),
                            static_cast<uint16_t>(cStride >> 4),
                            0,
                            static_cast<uint16_t>((t_->uPitch - cStride) >> 4)
                        });
                    }
                }
                SetFlag<HardEvent::MTE2_V>(evM2V[qPing]);

                if (hasPending) {
                    const uint32_t pOutOff = (4U + 2U * pPing) * vectorTile_;
                    LocalTensor<half> pU = pPing ? p2U1 : uBase;
                    WaitFlag<HardEvent::MTE2_V>(evM2V[pPing]);
                    WaitFlag<HardEvent::MTE3_V>(evM32V[pPing]);
                    for (uint32_t sr = 0; sr < pBRows; sr += p2ChunkRows) {
                        const uint32_t sRows = Min(p2ChunkRows, pBRows - sr);
                        const uint32_t sOff = sr * t_->uPitch;
                        QuantizeBatch(pU[sOff], outPool[pOutOff + sOff],
                                      sRows * t_->uPitch, f, g, denom, useMuls, invScale);
                    }
                    SetFlag<HardEvent::V_MTE2>(evV2M[pPing]);
                    SetFlag<HardEvent::V_MTE3>(evV2M3[pPing]);
                    WaitFlag<HardEvent::V_MTE3>(evV2M3[pPing]);
                    StoreYBatch(y_[uint64_t(pRow) * t_->n], outPool[pOutOff], pBRows, t_->n);
                    SetFlag<HardEvent::MTE3_V>(evM32V[pPing]);
                }
                hasPending = true;
                pRow = curRow;
                pBRows = bRows;
                pPing = qPing;
                qPing ^= 1U;
                r += bRows;
            }
            if (hasPending) {
                const uint32_t pOutOff = (4U + 2U * pPing) * vectorTile_;
                LocalTensor<half> pU = pPing ? p2U1 : uBase;
                WaitFlag<HardEvent::MTE2_V>(evM2V[pPing]);
                WaitFlag<HardEvent::MTE3_V>(evM32V[pPing]);
                for (uint32_t sr = 0; sr < pBRows; sr += p2ChunkRows) {
                    const uint32_t sRows = Min(p2ChunkRows, pBRows - sr);
                    const uint32_t sOff = sr * t_->uPitch;
                    QuantizeBatch(pU[sOff], outPool[pOutOff + sOff],
                                  sRows * t_->uPitch, f, g, denom, useMuls, invScale);
                }
                SetFlag<HardEvent::V_MTE2>(evV2M[pPing]);
                SetFlag<HardEvent::V_MTE3>(evV2M3[pPing]);
                WaitFlag<HardEvent::V_MTE3>(evV2M3[pPing]);
                StoreYBatch(y_[uint64_t(pRow) * t_->n], outPool[pOutOff], pBRows, t_->n);
                SetFlag<HardEvent::MTE3_V>(evM32V[pPing]);
            }
            WaitFlag<HardEvent::V_MTE2>(evV2M[0]);
            WaitFlag<HardEvent::V_MTE2>(evV2M[1]);
            WaitFlag<HardEvent::MTE3_V>(evM32V[0]);
            WaitFlag<HardEvent::MTE3_V>(evM32V[1]);
        } else {
            const uint32_t qRows = t_->m / workers;
            const uint32_t rRows = t_->m % workers;
            const uint32_t p2RowStart = worker * qRows + Min(worker, rRows);
            const uint32_t p2Rows = qRows + (worker < rRows ? 1U : 0U);
            const bool fullRowFits = (t_->uPitch <= vectorTile_);
            const uint32_t p2BatchRowsMax = fullRowFits ? (vectorTile_ / t_->uPitch) : 1U;
            const uint32_t colStep = fullRowFits ? t_->uPitch : vectorTile_;
            const uint32_t outOff = 4U * vectorTile_;
            for (uint32_t r = 0; r < p2Rows; r += p2BatchRowsMax) {
                const uint32_t bRows = Min(p2BatchRowsMax, p2Rows - r);
                for (uint32_t c = 0; c < t_->n; c += colStep) {
                    const uint32_t curCols = Min(colStep, t_->n - c);
                    const uint32_t curPitch = fullRowFits ? t_->uPitch : Align32U32(curCols);
                    const uint32_t batchElems = bRows * curPitch;
                    DataCopy(uBase, u_[uint64_t(p2RowStart + r) * t_->uPitch + c], batchElems);
                    SetFlag<HardEvent::MTE2_V>(evM2V[0]);
                    WaitFlag<HardEvent::MTE2_V>(evM2V[0]);
                    WaitFlag<HardEvent::MTE3_V>(evM32V[0]);
                    QuantizeBatch(uBase, outPool[outOff], batchElems, f, g, denom, useMuls, invScale);
                    SetFlag<HardEvent::V_MTE3>(evV2M3[0]);
                    WaitFlag<HardEvent::V_MTE3>(evV2M3[0]);
                    StoreYBatch(y_[uint64_t(p2RowStart + r) * t_->n + c], outPool[outOff], bRows, curCols);
                    SetFlag<HardEvent::MTE3_V>(evM32V[0]);
                    SetFlag<HardEvent::V_MTE2>(evV2M[0]);
                    WaitFlag<HardEvent::V_MTE2>(evV2M[0]);
                }
            }
            WaitFlag<HardEvent::MTE3_V>(evM32V[0]);
            WaitFlag<HardEvent::MTE3_V>(evM32V[1]);
        }
        if (worker == 0) {
            FenceScaleBypass();
        }
        PipeBarrier<PIPE_ALL>();
    }

    const QuantMatmulSigmoidMulQuantTilingData* t_;
    GM_ADDR scaleAddr_;
    uint32_t vectorTile_;
    TBuf<TPosition::A1> bufL1A_;
    TBuf<TPosition::B1> bufL1B_;
    TBuf<TPosition::A2> bufL0A_;
    TBuf<TPosition::B2> bufL0B_;
    TBuf<TPosition::CO1> bufL0C_;
    TBuf<TPosition::VECCALC> bufI_, bufU_, bufF_, bufG_, bufReduce_;
    GlobalTensor<int8_t> a_, b_, y_;
    GlobalTensor<int32_t> ring_;
    GlobalTensor<half> u_;
    GlobalTensor<float> s1_, s2_, scale_, maxima_;
};

// Key 13 (MIX_AIC_1_2, dedicated M-Quarter 32x128 x 4 with 1-shot Full-K L1B-resident B, e.g. #08 383x257x769 NN):
// Loads full B ONCE into L1B (nValue=128 intact, zero L2 amp!), ping-pongs 32xK A halves/quarters,
// wakes BOTH AIVs after Q0 (32 rows) and hides 75% of AIV Pass 1 behind AIC Q1..Q3!
__aicore__ inline void RunFastSingleTileMQ(GM_ADDR x1, GM_ADDR x2, GM_ADDR s1Addr, GM_ADDR s2Addr,
    GM_ADDR yAddr, GM_ADDR scaleAddr, GM_ADDR workspace, GM_ADDR tiling)
{
    const auto* t64 = reinterpret_cast<const __gm__ uint64_t*>(tiling);
    const uint64_t w0 = t64[0];
    const uint64_t w1 = t64[1];
    const uint64_t w3 = t64[3];

    const uint32_t M = static_cast<uint32_t>(w0 & 0x3FFFU);
    const uint32_t N = static_cast<uint32_t>((w0 >> 14) & 0x3FFFU);
    const uint32_t K = static_cast<uint32_t>((w0 >> 28) & 0x3FFFU);
    const uint32_t cores = static_cast<uint32_t>((w0 >> 44) & 0x1FU);
    const uint32_t tileM = static_cast<uint32_t>((w0 >> 56) & 0xFFU);
    const uint32_t tileN = static_cast<uint32_t>(w1 & 0x1FFU);
    const uint32_t slotStride = static_cast<uint32_t>((w1 >> 17) & 0x1FFU);
    const uint32_t slotElements = static_cast<uint32_t>((w1 >> 26) & 0xFFFFU);
    const uint64_t maximaOff = ((w1 >> 42) & 0xFFFFFULL) << 8;
    const uint64_t aPadOff = (w3 & 0xFFFFFFULL) << 8;

    const uint32_t colTiles = (N + tileN - 1U) / tileN;
    const uint32_t kPad = Align32U32(K);
    const uint64_t aPadBytes = (uint64_t(M) * uint64_t(kPad) + 255ULL) & ~255ULL;
    const uint64_t bPadOff = aPadOff + aPadBytes;
    const uint64_t bPanelBytes = uint64_t(kPad) * 96ULL;

    if ASCEND_IS_AIC {
        const uint32_t cubeId = GetBlockIdx();
        if (cubeId >= cores) { return; }

        const uint32_t rowBlock = cubeId / colTiles;
        const uint32_t colBlock = cubeId % colTiles;
        const uint32_t row = rowBlock * tileM;
        const uint32_t rows = MinU32(tileM, M - row);
        const uint32_t h0Rows = MinU32(48U, rows);
        const uint32_t numH = (rows > 48U) ? 2U : 1U;
        const uint32_t numK = (kPad + 319U) / 320U;
        const uint32_t kStep = Align32U32((kPad + numK - 1U) / numK);
        const uint32_t bChunkBytes = ((96U * kStep) + 255U) & ~255U;

        GlobalTensor<int8_t> aPadGm, bPanelGm;
        GlobalTensor<int32_t> slotPtr;
        aPadGm.SetGlobalBuffer((__gm__ int8_t*)(workspace + aPadOff));
        bPanelGm.SetGlobalBuffer((__gm__ int8_t*)(workspace + bPadOff + uint64_t(colBlock) * bPanelBytes));
        slotPtr.SetGlobalBuffer((__gm__ int32_t*)workspace + uint64_t(cubeId) * slotElements);

        LocalTensor<int8_t> l1ABase(TPosition::A1, 0, 2 * CUBE_L1A_SLOT_BYTES);
        LocalTensor<int8_t> l1BBase(TPosition::B1, 2 * CUBE_L1A_SLOT_BYTES, 2 * CUBE_L1B_SLOT_BYTES);
        LocalTensor<int8_t> l0ABase(TPosition::A2, 0, 2 * CUBE_L0_SLOT_BYTES);
        LocalTensor<int8_t> l0BBase(TPosition::B2, 0, 2 * CUBE_L0_SLOT_BYTES);
        LocalTensor<int32_t> l0CBase(TPosition::CO1, 0, 2 * CUBE_L0C_SLOT_ELEMS);

        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
        set_nd_para(1ULL);

        // Verbatim CANN 9.0.0 dav_c220 SyncAll<false>() barrier: all 24 AIV Pre-Pad MTE3 writes visible in hot L2.
        PipeBarrier<PIPE_ALL>();
        wait_flag_dev(AscendC::SYNC_AIV_FLAG);
        ffts_cross_core_sync(PIPE_FIX, AscendC::GetffstMsg(0x0, AscendC::SYNC_AIC_FLAG));
        wait_flag_dev(AscendC::SYNC_AIC_FLAG);
        ffts_cross_core_sync(PIPE_MTE3, AscendC::GetffstMsg(0x02, AscendC::SYNC_AIC_AIV_FLAG));

        // 100% 32B-aligned contiguous hot-L2 Nd2Nz (A: srcDValue=dValue=kPad; B: srcDValue=dValue=96)!
        const uint32_t kRotBase = rowBlock % numK;
        {
            const uint32_t k0 = kRotBase * kStep;
            const uint32_t curK0 = MinU32(kStep, kPad - k0);
            FastLoadA_GM2L1(l1ABase[0], aPadGm, row, 0, h0Rows, kPad, M, kPad, false);
            FastLoadB_GM2L1(l1BBase[kRotBase * bChunkBytes], bPanelGm, 0, k0, 96U, curK0, 96U, kPad, false);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        }

        uint32_t l0Ping = 0U;
        uint32_t lastRc = kRotBase;
        uint32_t lastAbSlot = 0U;
        uint32_t l0BRc[2] = {~0U, ~0U};
        for (uint32_t kc = 0U; kc < numK; ++kc) {
            const uint32_t cur = kc & 1U;
            const uint32_t nxt = cur ^ 1U;
            const event_t curEv = static_cast<event_t>(cur);
            const event_t nxtEv = static_cast<event_t>(nxt);
            const uint32_t rc = (kc + kRotBase) % numK;
            const uint32_t k0 = rc * kStep;
            const uint32_t curK = MinU32(kStep, kPad - k0);

            if (kc + 1U < numK) {
                const uint32_t rcNxt = (kc + 1U + kRotBase) % numK;
                const uint32_t kNxt = rcNxt * kStep;
                const uint32_t curKNxt = MinU32(kStep, kPad - kNxt);
                FastLoadB_GM2L1(l1BBase[rcNxt * bChunkBytes], bPanelGm, 0, kNxt, 96U, curKNxt, 96U, kPad, false);
                SetFlag<HardEvent::MTE2_MTE1>(nxtEv);
                if (kc + 2U == numK && numH > 1U) {
                    const uint32_t h1Rows = rows - 48U;
                    FastLoadA_GM2L1(l1ABase[CUBE_L1A_SLOT_BYTES], aPadGm, row + 48U, 0, h1Rows, kPad, M, kPad, false);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                }
            }

            WaitFlag<HardEvent::MTE2_MTE1>(curEv);
            const uint32_t abSlot = l0Ping;
            l0Ping ^= 1U;
            lastRc = rc;
            lastAbSlot = abSlot;
            const event_t abEv = static_cast<event_t>(abSlot);
            WaitFlag<HardEvent::M_MTE1>(abEv);
            FastLoadA_L1ToL0A(l0ABase[abSlot * CUBE_L0_SLOT_BYTES],
                              l1ABase[0], h0Rows, kPad, h0Rows, curK, k0, false);
            FastLoadB_L1ToL0B(l0BBase[abSlot * CUBE_L0_SLOT_BYTES],
                              l1BBase[rc * bChunkBytes], 96U, curK, 96U, curK, 0U, 0U, false);
            l0BRc[abSlot] = rc;
            SetFlag<HardEvent::MTE1_M>(abEv);
            WaitFlag<HardEvent::MTE1_M>(abEv);
            MmadParams mp{};
            mp.m = static_cast<uint16_t>(Align16U32(h0Rows));
            mp.n = 96U;
            mp.k = static_cast<uint16_t>(curK);
            mp.unitFlag = 0U;
            mp.cmatrixSource = false;
            mp.cmatrixInitVal = (kc == 0U);
            Mmad(l0CBase[0], l0ABase[abSlot * CUBE_L0_SLOT_BYTES], l0BBase[abSlot * CUBE_L0_SLOT_BYTES], mp);
            if ((mp.m >> 4) * 6U < 10U) PipeBarrier<PIPE_M>();
            SetFlag<HardEvent::M_MTE1>(abEv);
        }
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
        copy_matrix_cc_to_gm(
            (__gm__ int32_t*)slotPtr.GetPhyAddr(),
            (__cc__ int32_t*)l0CBase[0].GetPhyAddr(),
            0, 96U, static_cast<uint16_t>(h0Rows),
            slotStride, static_cast<uint16_t>(Align16U32(h0Rows)), 0,
            QuantMode_t::NoQuant, 0, false, true);
        CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_READY_0);

        if (numH > 1U) {
            const uint32_t h1Rows = rows - 48U;
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            // Reverse-K Double-L0B reuse: hits BOTH L0B slots on kc==0,1 (skips 2/3 of H1 B-transposes!).
            l0Ping = lastAbSlot;
            for (uint32_t kc = 0U; kc < numK; ++kc) {
                const uint32_t rc = (lastRc + numK - kc) % numK;
                const uint32_t k0 = rc * kStep;
                const uint32_t curK = MinU32(kStep, kPad - k0);
                const uint32_t abSlot = l0Ping;
                l0Ping ^= 1U;
                const event_t abEv = static_cast<event_t>(abSlot);
                WaitFlag<HardEvent::M_MTE1>(abEv);
                FastLoadA_L1ToL0A(l0ABase[abSlot * CUBE_L0_SLOT_BYTES],
                                  l1ABase[CUBE_L1A_SLOT_BYTES], h1Rows, kPad, h1Rows, curK, k0, false);
                if (l0BRc[abSlot] != rc) {
                    FastLoadB_L1ToL0B(l0BBase[abSlot * CUBE_L0_SLOT_BYTES],
                                      l1BBase[rc * bChunkBytes], 96U, curK, 96U, curK, 0U, 0U, false);
                    l0BRc[abSlot] = rc;
                }
                SetFlag<HardEvent::MTE1_M>(abEv);
                WaitFlag<HardEvent::MTE1_M>(abEv);
                MmadParams mp{};
                mp.m = static_cast<uint16_t>(Align16U32(h1Rows));
                mp.n = 96U;
                mp.k = static_cast<uint16_t>(curK);
                mp.unitFlag = 0U;
                mp.cmatrixSource = false;
                mp.cmatrixInitVal = (kc == 0U);
                Mmad(l0CBase[CUBE_L0C_SLOT_ELEMS],
                     l0ABase[abSlot * CUBE_L0_SLOT_BYTES],
                     l0BBase[abSlot * CUBE_L0_SLOT_BYTES], mp);
                if ((mp.m >> 4) * 6U < 10U) PipeBarrier<PIPE_M>();
                SetFlag<HardEvent::M_MTE1>(abEv);
            }
            SetFlag<HardEvent::M_FIX>(EVENT_ID1);
            WaitFlag<HardEvent::M_FIX>(EVENT_ID1);
            copy_matrix_cc_to_gm(
                (__gm__ int32_t*)slotPtr[48U * slotStride].GetPhyAddr(),
                (__cc__ int32_t*)l0CBase[CUBE_L0C_SLOT_ELEMS].GetPhyAddr(),
                0, 96U, static_cast<uint16_t>(h1Rows),
                slotStride, static_cast<uint16_t>(Align16U32(h1Rows)), 0,
                QuantMode_t::NoQuant, 0, false, true);
            CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_READY_0 + 1U);
        }
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
        PipeBarrier<PIPE_ALL>();
        return;
    }

    if ASCEND_IS_AIV {
        SetMaskNorm();
        const uint64_t w2 = t64[2];
        const uint32_t workers = static_cast<uint32_t>((w2 >> 42) & 0x3FU);
        const uint32_t worker = GetBlockIdx();
        if (worker >= workers) { return; }
        const uint32_t cubeId = worker >> 1;
        const uint32_t subId = GetSubBlockIdx();

        constexpr uint32_t kMqVt = 4096U;
        LocalTensor<int32_t> iBase(TPosition::VECCALC, 0, 2U * kMqVt);        // BG0: 0..32768
        LocalTensor<float> f(TPosition::VECCALC, 33024, kMqVt);               // BG1: 33024..49408
        LocalTensor<float> g(TPosition::VECCALC, 49664, kMqVt);               // BG2: 49664..66048
        LocalTensor<half> uBase(TPosition::VECCALC, 66304, 16512);            // BG3: 66304..99328 (%512==256)
        LocalTensor<int8_t> outPool(TPosition::VECCALC, 99584, 2U * kMqVt);   // BG1: 99584..107776 (%512==256)
        LocalTensor<float> statBuf(TPosition::VECCALC, 107776, 512);
        LocalTensor<float> denom(TPosition::VECCALC, 110592, 8);              // BG0 (%1024==0)
        LocalTensor<float> s1Ub(TPosition::VECCALC, 110624, 8);
        LocalTensor<float> s2Ub(TPosition::VECCALC, 110656, 8);
        LocalTensor<float> fMax(TPosition::VECCALC, 110688, 8);
        LocalTensor<float> negOne(TPosition::VECCALC, 111616, 8);             // BG0 (%1024==0)

        copy_gm_to_ubuf_align_b32((__ubuf__ float*)s1Ub.GetPhyAddr(), (__gm__ float*)s1Addr, 0, 1, 4, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b32((__ubuf__ float*)s2Ub.GetPhyAddr(), (__gm__ float*)s2Addr, 0, 1, 4, 0, 0, 0, 0);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
        Duplicate(negOne, -1.0f, 8, 1, 1, 1);
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

        // === PHASE 0: All-AIV 1-Shot Pre-Pad into Hot L2 (A[M,K]->A_pad[M,kPad], B[K,N]->colTiles*[kPad,96]) ===
        {
            GlobalTensor<int8_t> aGm, bGm, aPadGm, bPadGm;
            aGm.SetGlobalBuffer((__gm__ int8_t*)x1);
            bGm.SetGlobalBuffer((__gm__ int8_t*)x2);
            aPadGm.SetGlobalBuffer((__gm__ int8_t*)(workspace + aPadOff));
            bPadGm.SetGlobalBuffer((__gm__ int8_t*)(workspace + bPadOff));

            const uint32_t aBase = M / workers;
            const uint32_t aRem = M % workers;
            const uint32_t aRow0 = worker * aBase + (worker < aRem ? worker : aRem);
            const uint32_t aRows = aBase + (worker < aRem ? 1U : 0U);
            const uint32_t ubABytes = ((aRows * kPad) + 255U) & ~255U;

            const uint32_t bBase = K / workers;
            const uint32_t bRem = K % workers;
            const uint32_t bRow0 = worker * bBase + (worker < bRem ? worker : bRem);
            const uint32_t bRows = bBase + (worker < bRem ? 1U : 0U);
            const uint32_t alignedN = Align32U32(N);
            const uint32_t nPad = colTiles * 96U;
            const uint32_t ubBBytes = ((bRows * nPad) + 255U) & ~255U;
            const uint32_t kTail = kPad - K;

            LocalTensor<int8_t> ubA(TPosition::VECCALC, 0U, ubABytes);
            LocalTensor<int8_t> ubB(TPosition::VECCALC, ubABytes, ubBBytes);
            LocalTensor<int8_t> ubZ(TPosition::VECCALC, 66304U, 4096U); // reuses dead uBase during Pre-Pad!

            if (aRows > 0U) {
                const uint8_t kRightPad = static_cast<uint8_t>(kPad - K);
                DataCopyPad(ubA, aGm[uint64_t(aRow0) * K],
                            DataCopyExtParams{static_cast<uint16_t>(aRows), K, 0U, 0U, 0U},
                            DataCopyPadExtParams<int8_t>{kRightPad > 0U, 0U, kRightPad, 0});
                SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            }
            if (kTail > 0U && worker < colTiles) {
                const uint32_t zBytes = ((kTail * 96U) + 255U) & ~255U;
                Duplicate<int16_t, false>(ubZ.ReinterpretCast<int16_t>(), int16_t(0), 128,
                                          static_cast<uint8_t>(zBytes >> 8), 1, 8);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            }
            if (bRows > 0U) {
                if (nPad > alignedN) {
                    Duplicate<int16_t, false>(ubB.ReinterpretCast<int16_t>(), int16_t(0), 128,
                                              static_cast<uint8_t>(ubBBytes >> 8), 1, 8);
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                }
                const uint8_t nRightPad = static_cast<uint8_t>(alignedN - N);
                const uint32_t bDstStride = (nPad - alignedN) >> 5;
                DataCopyPad(ubB, bGm[uint64_t(bRow0) * N],
                            DataCopyExtParams{static_cast<uint16_t>(bRows), N, 0U, bDstStride, 0U},
                            DataCopyPadExtParams<int8_t>{nRightPad > 0U, 0U, nRightPad, 0});
                SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID1);
            }
            if (aRows > 0U) {
                WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                DataCopy(aPadGm[uint64_t(aRow0) * kPad], ubA, aRows * kPad);
            }
            if (bRows > 0U) {
                WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID1);
                const uint16_t bSrcStride = static_cast<uint16_t>((nPad - 96U) >> 5);
                for (uint32_t c = 0U; c < colTiles; ++c) {
                    DataCopy(bPadGm[uint64_t(c) * bPanelBytes + uint64_t(bRow0) * 96U], ubB[c * 96U],
                             DataCopyParams{static_cast<uint16_t>(bRows), 3U, bSrcStride, 0U});
                }
            }
            if (kTail > 0U && worker < colTiles) {
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
                DataCopy(bPadGm[uint64_t(worker) * bPanelBytes + uint64_t(K) * 96U], ubZ, kTail * 96U);
            }
            PipeBarrier<PIPE_ALL>();
            ffts_cross_core_sync(PIPE_MTE3, AscendC::GetffstMsg(0x02, AscendC::SYNC_AIV_FLAG));
            wait_flag_dev(AscendC::SYNC_AIC_AIV_FLAG);
        }

        const uint32_t rowBlock = cubeId / colTiles;
        const uint32_t colBlock = cubeId % colTiles;
        const uint32_t row = rowBlock * tileM;
        const uint32_t col = colBlock * tileN;
        const uint32_t rows = MinU32(tileM, M - row);
        const uint32_t cols = MinU32(tileN, N - col);
        const uint32_t h0Rows = MinU32(48U, rows);
        const uint32_t numH = (rows > 48U) ? 2U : 1U;
        const uint32_t rowStrideUb = Align32U32(cols);

        GlobalTensor<int32_t> slotPtr;
        GlobalTensor<int8_t> yGm;
        GlobalTensor<float> maximaGm;
        slotPtr.SetGlobalBuffer((__gm__ int32_t*)workspace + uint64_t(cubeId) * slotElements);
        yGm.SetGlobalBuffer((__gm__ int8_t*)yAddr);
        maximaGm.SetGlobalBuffer((__gm__ float*)(workspace + maximaOff));

        WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
        const float merged = s1Ub.GetValue(0) * s2Ub.GetValue(0);

        const UnaryRepeatParams u1{1, 1, 8, 8};
        const BinaryRepeatParams b1{1, 1, 1, 8, 8, 8};
        const uint32_t sp0 = (h0Rows + 1U) >> 1;
        const uint32_t myRowOff0 = subId ? sp0 : 0U;
        const uint32_t myRows0 = subId ? (h0Rows - sp0) : sp0;
        const uint32_t h0Elems = myRows0 * rowStrideUb;
        const uint32_t h1RowsAll = (numH > 1U) ? (rows - 48U) : 0U;
        const uint32_t sp1 = (h1RowsAll + 1U) >> 1;
        const uint32_t myRowOff1 = subId ? sp1 : 0U;
        const uint32_t myRows1 = subId ? (h1RowsAll - sp1) : sp1;
        const uint32_t h1Elems = myRows1 * rowStrideUb;

        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);

        // B_pad already zero-padded cols..95 => ring slots have exact 0 in cols..rowStrideUb-1 (pure 1D/2D DataCopy!).
        CrossCoreWaitFlag(FLAG_READY_0);
        if (myRows0 > 0U) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            if (rowStrideUb == slotStride) {
                DataCopy(iBase[0], slotPtr[myRowOff0 * slotStride], h0Elems);
            } else {
                DataCopy(iBase[0], slotPtr[myRowOff0 * slotStride], DataCopyParams{
                    static_cast<uint16_t>(myRows0), static_cast<uint16_t>(rowStrideUb >> 3),
                    static_cast<uint16_t>((slotStride - rowStrideUb) >> 3), 0U
                });
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }

        LocalTensor<half> maxBuf(TPosition::VECCALC, 0, 8192);          // BG0 vs uBase BG3 (dead iBase[0]!)
        LocalTensor<half> tmpBuf(TPosition::VECCALC, 33024, 8192);      // BG1 vs maxBuf BG0 (f!)
        uint32_t uCursor = 0U;
        if (myRows0 > 0U) {
            const uint32_t h0Pad = (h0Elems + 63U) & ~63U;
            const uint8_t rep0 = static_cast<uint8_t>(h0Pad >> 6);
            const uint8_t repH0 = rep0 >> 1;
            const UnaryRepeatParams f2h0{1, 1, 4, 8};
            const UnaryRepeatParams h2f0{1, 1, 8, 4};
            auto hG0 = g.ReinterpretCast<half>();
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (h0Pad > h0Elems) {
                Duplicate(iBase[h0Elems], int32_t(0), h0Pad - h0Elems, 1, 1, 8);
                SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                PipeBarrier<PIPE_V>();
            }
            Cast<float, int32_t, false>(f, iBase[0], RoundMode::CAST_RINT, 64, rep0, u1);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            Muls<float, false>(g, f, -merged, 64, rep0, u1);
            PipeBarrier<PIPE_V>(); Cast<half, float, false>(uBase[0], g, RoundMode::CAST_RINT, 64, rep0, f2h0);
            PipeBarrier<PIPE_V>(); Cast<float, half, false>(g, uBase[0], RoundMode::CAST_NONE, 64, rep0, h2f0);
            PipeBarrier<PIPE_V>(); Exp<float, false>(f, g, 64, rep0, u1);
            PipeBarrier<PIPE_V>(); Adds<float, false>(g, f, 1.0f, 64, rep0, u1);
            PipeBarrier<PIPE_V>();
            if (numH > 1U) {
                // Early async H1 ring prefetch overlapped with H0 Div+Cast+Mul!
                CrossCoreWaitFlag(FLAG_READY_0 + 1U);
                if (myRows1 > 0U) {
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                    if (rowStrideUb == slotStride) {
                        DataCopy(iBase[kMqVt], slotPtr[(48U + myRowOff1) * slotStride], h1Elems);
                    } else {
                        DataCopy(iBase[kMqVt], slotPtr[(48U + myRowOff1) * slotStride], DataCopyParams{
                            static_cast<uint16_t>(myRows1), static_cast<uint16_t>(rowStrideUb >> 3),
                            static_cast<uint16_t>((slotStride - rowStrideUb) >> 3), 0U
                        });
                    }
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                }
            }
            Div<float, false>(f, negOne, g, 64, rep0, BinaryRepeatParams{1, 0, 1, 8, 0, 8});
            PipeBarrier<PIPE_V>(); Cast<half, float, false>(hG0, f, RoundMode::CAST_RINT, 64, rep0, f2h0);
            PipeBarrier<PIPE_V>();
            if (repH0 > 0U) {
                Mul<half, false>(uBase[0], hG0, uBase[0], 128, repH0, b1);
            }
            if (rep0 & 1U) {
                const uint32_t tailOff = uint32_t(repH0) * 128U;
                if (repH0 > 0U) PipeBarrier<PIPE_V>();
                Mul(uBase[tailOff], hG0[tailOff], uBase[tailOff], 64, 1, {1, 1, 1, 4, 4, 4});
                SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            }
            PipeBarrier<PIPE_V>();
            uCursor = h0Elems;
        }
        if (numH > 1U && myRows1 > 0U) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            FastActivateNoMax(iBase[kMqVt], uBase[uCursor], h1Elems, merged, f, g, negOne, true, EVENT_ID1);
            uCursor += h1Elems;
        }
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        PipeBarrier<PIPE_V>();

        const uint32_t k13Eff = (uCursor + 63U) & ~63U;
        FastReduceSiLUMaxOnly<false>(fMax, uBase, k13Eff, maxBuf, tmpBuf, 8192U);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(maximaGm[worker * 8U], fMax, 8);
        ffts_cross_core_sync(PIPE_MTE3, AscendC::GetffstMsg(0x0, AscendC::SYNC_AIV_ONLY_ALL));
        SetDeqScale(1.0f, 0, true);
        // Fused 1-pass SyncAll-overlapped Pass 2 reusing dead 0..66048B for fP2(BG1:256) & gP2(BG2:33280) vs uBase(BG3:66304) & outPool(BG1:99584)!
        const bool fusedP2 = (numH == 2U) && (myRows0 > 0U) && (myRows1 > 0U) && (((uCursor + 255U) & ~255U) <= 8192U);
        LocalTensor<float> fP2(TPosition::VECCALC, 256U, 8192);
        LocalTensor<float> gP2(TPosition::VECCALC, 33280U, 8192);
        bool p2CastDone = false;
        if (fusedP2) {
            PipeBarrier<PIPE_V>();
            Cast<float, half, false>(gP2, uBase[0], RoundMode::CAST_NONE, 64, static_cast<uint8_t>(k13Eff >> 6), {1, 1, 8, 4});
            p2CastDone = true;
        } else if (uCursor > 0U) {
            const uint32_t pad0 = ((myRows0 > 0U ? h0Elems : h1Elems) + 63U) & ~63U;
            PipeBarrier<PIPE_V>();
            Cast<float, half, false>(g, uBase[0], RoundMode::CAST_NONE, 64, static_cast<uint8_t>(pad0 >> 6), {1, 1, 8, 4});
            p2CastDone = true;
        }
        wait_flag_dev(AscendC::SYNC_AIV_ONLY_ALL);
        DataCopy(statBuf, maximaGm, workers * 8U);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        float maximum = FastScalarMax(statBuf, workers);
        if (__builtin_expect(maximum < SILU_ABS_THRESHOLD, 0)) {
            LocalTensor<half> cMax(TPosition::VECCALC, 0U, 128);
            LocalTensor<half> cTmp(TPosition::VECCALC, 512U, 128);
            maximum = ColdAbsMaxSyncInline(uBase, k13Eff, cMax, cTmp, fMax, maximaGm, statBuf, worker, workers);
            p2CastDone = false;
        }
        const float scale = maximum > 0.0f ? maximum / 127.0f : 1.0f;
        if (worker == 0U) {
            StoreScaleBypass(scaleAddr, scale);
        }

        if (uCursor > 0U) {
            float invScale = 1.0f;
            const bool useMuls = TryExactInvScale(maximum, scale, invScale);
            if (!useMuls) {
                Duplicate(denom, scale, 8, 1, 1, 1);
                SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
            }
            PipeBarrier<PIPE_V>();
            if (fusedP2) {
                FastQuantizeBatch(uBase[0], outPool[0], uCursor, gP2, fP2, denom, useMuls, invScale, p2CastDone, true);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                FastStoreY(yGm[uint64_t(row + myRowOff0) * N + col], outPool[0], myRows0, cols, N, tileN);
                FastStoreY(yGm[uint64_t(row + 48U + myRowOff1) * N + col], outPool[h0Elems], myRows1, cols, N, tileN);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            } else {
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
                uint32_t qCursor = 0U;
                for (uint32_t hIdx = 0U; hIdx < numH; ++hIdx) {
                    const uint32_t hRowOff = hIdx * 48U;
                    const uint32_t myRowOffH = hIdx ? myRowOff1 : myRowOff0;
                    const uint32_t myRowsH = hIdx ? myRows1 : myRows0;
                    if (myRowsH == 0U) continue;
                    const uint32_t hElems = myRowsH * rowStrideUb;
                    const uint32_t outOff = hIdx * kMqVt;
                    const event_t qEv = static_cast<event_t>(hIdx);
                    const bool skipC = p2CastDone;
                    p2CastDone = false;
                    FastQuantizeBatch<true>(uBase[qCursor], outPool[outOff], hElems, g, f, denom, useMuls, invScale, skipC, false, qEv);
                    SetFlag<HardEvent::V_MTE3>(qEv);
                    WaitFlag<HardEvent::V_MTE3>(qEv);
                    FastStoreY(yGm[uint64_t(row + hRowOff + myRowOffH) * N + col], outPool[outOff], myRowsH, cols, N, tileN);
                    SetFlag<HardEvent::MTE3_V>(qEv);
                    qCursor += hElems;
                }
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            }
        }
        if (worker == 0U) {
            FenceScaleBypass();
        }
        PipeBarrier<PIPE_ALL>();
    }
}

// Key 14 (MIX_AIC_1_2, dedicated Bulk-A M-slice 100% UB-resident zero-barrier +SiLU kernel, e.g. #13 8192x256x64 NN):
__aicore__ inline void RunAlignedBalancedBulkA(GM_ADDR x1, GM_ADDR x2, GM_ADDR s1Addr, GM_ADDR s2Addr,
    GM_ADDR yAddr, GM_ADDR scaleAddr, GM_ADDR workspace, GM_ADDR tiling)
{
    const auto* t64 = reinterpret_cast<const __gm__ uint64_t*>(tiling);
    const uint64_t w0 = t64[0];
    const uint64_t w1 = t64[1];

    const uint32_t M = static_cast<uint32_t>(w0 & 0x3FFFU);
    const uint32_t N = static_cast<uint32_t>((w0 >> 14) & 0x3FFFU);
    const uint32_t K = static_cast<uint32_t>((w0 >> 28) & 0x3FFFU);
    const bool tb = (((w0 >> 43) & 1ULL) != 0ULL);
    const uint32_t cores = static_cast<uint32_t>((w0 >> 44) & 0x1FU);
    const uint32_t ringSlots = static_cast<uint32_t>((w0 >> 52) & 0xFU);
    const uint32_t tileM = static_cast<uint32_t>((w0 >> 56) & 0xFFU);
    const uint32_t stripM = static_cast<uint32_t>((w1 >> 9) & 0xFFU);
    const uint32_t slotStride = static_cast<uint32_t>((w1 >> 17) & 0x1FFU);
    const uint32_t slotElements = static_cast<uint32_t>((w1 >> 26) & 0xFFFFU);
    const uint64_t maximaOff = ((w1 >> 42) & 0xFFFFFULL) << 8;

    const uint32_t blocks = M / stripM;
    const uint32_t q = blocks / cores;
    const uint32_t r = blocks % cores;

    if ASCEND_IS_AIC {
        const uint32_t cubeId = GetBlockIdx();
        if (cubeId >= cores) { return; }
        SetAtomicNone();
        SetMaskNorm();
        SetLoadDataBoundary(0ULL);
        SetLoadDataPaddingValue(0ULL);
        set_nd_para(1ULL);
        PipeBarrier<PIPE_FIX>();

        const uint32_t sliceLen = (q + (cubeId < r ? 1U : 0U)) * stripM;
        const uint32_t sliceBase = (cubeId * q + MinU32(cubeId, r)) * stripM;
        const uint32_t subTiles = (sliceLen + tileM - 1U) / tileM;
        const uint32_t fullRows = (subTiles - 1U) * tileM;
        const uint32_t tailRows = sliceLen - fullRows;
        const uint32_t padFullM = Align16U32(fullRows);
        const bool bConstL0 = (K <= 128U);
        const uint32_t l0StepK = (N > 128U) ? 128U : CUBE_L0_STEP_K;

        GlobalTensor<int8_t> aGm, bGm;
        GlobalTensor<int32_t> myRing;
        aGm.SetGlobalBuffer((__gm__ int8_t*)x1);
        bGm.SetGlobalBuffer((__gm__ int8_t*)x2);
        myRing.SetGlobalBuffer((__gm__ int32_t*)workspace + uint64_t(cubeId) * ringSlots * slotElements);

        LocalTensor<int8_t> l1ABase(TPosition::A1, 0, 2 * CUBE_L1A_SLOT_BYTES);
        LocalTensor<int8_t> l1BBase(TPosition::B1, 2 * CUBE_L1A_SLOT_BYTES, CUBE_L1B_SLOT_BYTES);
        LocalTensor<int8_t> l0ABase(TPosition::A2, 0, 2 * CUBE_L0_SLOT_BYTES);
        LocalTensor<int8_t> l0BBase(TPosition::B2, 0, 2 * CUBE_L0_SLOT_BYTES);
        LocalTensor<int32_t> l0CBase(TPosition::CO1, 0, 2 * CUBE_L0C_SLOT_ELEMS);

        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID1);

        FastLoadA_GM2L1(l1ABase[0], aGm, sliceBase + fullRows, 0, tailRows, K, M, K, false);
        FastLoadB_GM2L1(l1BBase, bGm, 0, 0, N, K, N, K, tb);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

        uint32_t l0Ping = 0U;
        uint32_t l0cPing = 0U;
        LocalTensor<int8_t> l1ABulk = l1ABase[CUBE_L1A_SLOT_BYTES];
        const uint32_t t1Bytes = ((Align16U32(tileM) * Align32U32(K)) + 255U) & ~255U;
        const uint32_t restRows = (subTiles >= 3U) ? (fullRows - tileM) : 0U;
        const bool splitBulk = (subTiles >= 3U) && (t1Bytes + Align16U32(restRows) * Align32U32(K) <= CUBE_L1A_SLOT_BYTES);
        const uint32_t padRestM = splitBulk ? Align16U32(restRows) : padFullM;
        const uint32_t l1RestMBlocks = padRestM >> 4;
        LocalTensor<int8_t> l1ARest = splitBulk ? l1ABulk[t1Bytes] : l1ABulk;

        for (uint32_t iter = 0U; iter < subTiles; ++iter) {
            const uint32_t mr = (subTiles - 1U) - iter;
            const uint32_t curRows = (iter == 0U) ? tailRows : tileM;
            if (iter == 0U) {
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                if (splitBulk) {
                    FastLoadA_GM2L1(l1ABulk, aGm, sliceBase + restRows, 0, tileM, K, M, K, false);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                    FastLoadA_GM2L1(l1ARest, aGm, sliceBase, 0, restRows, K, M, K, false);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                } else {
                    FastLoadA_GM2L1(l1ABulk, aGm, sliceBase, 0, fullRows, K, M, K, false);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                }
            } else if (iter == 1U) {
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
            } else if (splitBulk && iter == 2U) {
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            }
            const uint32_t cSlot = l0cPing;
            l0cPing ^= 1U;
            const event_t cEv = static_cast<event_t>(cSlot);
            if (iter >= 2U) { WaitFlag<HardEvent::FIX_M>(cEv); }
            for (uint32_t kL0 = 0U; kL0 < K; kL0 += l0StepK) {
                const uint32_t curL0K = MinU32(l0StepK, K - kL0);
                const uint32_t abSlot = l0Ping;
                l0Ping ^= 1U;
                const event_t abEv = static_cast<event_t>(abSlot);
                WaitFlag<HardEvent::M_MTE1>(abEv);
                const uint32_t bL0Off = bConstL0 ? 0U : (abSlot * CUBE_L0_SLOT_BYTES);
                LocalTensor<int8_t> l0A = l0ABase[abSlot * CUBE_L0_SLOT_BYTES];
                if (iter == 0U) {
                    FastLoadA_L1ToL0A(l0A, l1ABase[0], tailRows, K, tailRows, curL0K, kL0, false);
                } else if (splitBulk && iter == 1U) {
                    FastLoadA_L1ToL0A(l0A, l1ABulk, tileM, K, tileM, curL0K, kL0, false);
                } else {
                    const uint32_t rowOff = mr * tileM;
                    const uint32_t blockM = tileM >> 4;
                    const uint32_t blockK = (curL0K + 31U) >> 5;
                    const uint32_t srcOff = kL0 * padRestM + rowOff * 32U;
                    if (blockK == 1U) {
                        LoadData(l0A, l1ARest[srcOff], LoadData2dParams{0, static_cast<uint8_t>(blockM), 1, 0, 0, false, 0});
                    } else {
                        const LoadData2dParams p{0, static_cast<uint8_t>(blockK), static_cast<uint16_t>(l1RestMBlocks), 0, 0, false, 0};
                        for (uint32_t i = 0; i < blockM; ++i) {
                            LoadData(l0A[i * blockK * 512U], l1ARest[srcOff + i * 512U], p);
                        }
                    }
                }
                if (!bConstL0 || iter == 0U) {
                    FastLoadB_L1ToL0B(l0BBase[bL0Off], l1BBase, N, K, N, curL0K, 0U, kL0, tb);
                }
                SetFlag<HardEvent::MTE1_M>(abEv);
                WaitFlag<HardEvent::MTE1_M>(abEv);
                MmadParams mp{};
                mp.m = static_cast<uint16_t>(Align16U32(curRows));
                mp.n = static_cast<uint16_t>(N);
                mp.k = static_cast<uint16_t>(curL0K);
                mp.unitFlag = 0U;
                mp.cmatrixSource = false;
                mp.cmatrixInitVal = (kL0 == 0U);
                Mmad(l0CBase[cSlot * CUBE_L0C_SLOT_ELEMS], l0A, l0BBase[bL0Off], mp);
                if ((mp.m >> 4) * (mp.n >> 4) < 10U) PipeBarrier<PIPE_M>();
                SetFlag<HardEvent::M_MTE1>(abEv);
            }
            SetFlag<HardEvent::M_FIX>(cEv);
            WaitFlag<HardEvent::M_FIX>(cEv);
            copy_matrix_cc_to_gm(
                (__gm__ int32_t*)myRing[uint64_t(iter) * slotElements].GetPhyAddr(),
                (__cc__ int32_t*)l0CBase[cSlot * CUBE_L0C_SLOT_ELEMS].GetPhyAddr(),
                0, static_cast<uint16_t>(N), static_cast<uint16_t>(curRows),
                slotStride, static_cast<uint16_t>(Align16U32(curRows)), 0,
                QuantMode_t::NoQuant, 0, false, true);
            if (iter + 2U < subTiles) { SetFlag<HardEvent::FIX_M>(cEv); }
            CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_READY_0 + iter);
        }
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0); WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
        PipeBarrier<PIPE_ALL>();
        return;
    }

    if ASCEND_IS_AIV {
        const uint64_t w2 = t64[2];
        const uint32_t vt = static_cast<uint32_t>(w2 & 0x7FFFU);
        const uint32_t localHalf = static_cast<uint32_t>((w2 >> 15) & 0x1FFFFU);
        const uint32_t usableUb = static_cast<uint32_t>((w2 >> 32) & 0x3FFU) << 8;
        const uint32_t workers = static_cast<uint32_t>((w2 >> 42) & 0x3FU);

        const uint32_t worker = GetBlockIdx();
        if (worker >= workers) { return; }
        SetAtomicNone();
        SetMaskNorm();
        const uint32_t cubeId = worker >> 1;
        const uint32_t subId = GetSubBlockIdx();

        const uint32_t fOff = 256U;
        const uint32_t gOff = AlignBgU32(fOff + vt * 4U, 512U);
        const uint32_t scOff = gOff + vt * 4U;
        const uint32_t accOff = AlignBgU32(scOff + 256U, 0U);
        const uint32_t uOff = AlignBgU32(accOff + 4096U, 768U);
        const uint32_t uEnd = uOff + localHalf * 2U;
        const uint32_t iBufOff = (usableUb - vt * 4U) & ~1023U;

        LocalTensor<float> negOne(TPosition::VECCALC, 0U, 8);
        LocalTensor<float> p2Denom(TPosition::VECCALC, 32U, 8);
        LocalTensor<float> f(TPosition::VECCALC, fOff, vt);
        LocalTensor<float> g(TPosition::VECCALC, gOff, vt);
        LocalTensor<float> fMax(TPosition::VECCALC, scOff + 64U, 8);
        LocalTensor<half> myMaxH(TPosition::VECCALC, scOff + 128U, 32);
        LocalTensor<half> accMax(TPosition::VECCALC, accOff, 2048);
        LocalTensor<half> uBase(TPosition::VECCALC, uOff, localHalf);
        LocalTensor<int32_t> iBuf(TPosition::VECCALC, iBufOff, vt);

        const float negMerged = -(*reinterpret_cast<const __gm__ float*>(s1Addr) *
                                  *reinterpret_cast<const __gm__ float*>(s2Addr));
        Duplicate(negOne, -1.0f, 8, 1, 1, 1);
        Duplicate(accMax, static_cast<half>(0.0f), 2048U);
        PipeBarrier<PIPE_V>();

        const uint32_t sliceLen = (q + (cubeId < r ? 1U : 0U)) * stripM;
        const uint32_t sliceBase = (cubeId * q + MinU32(cubeId, r)) * stripM;
        const uint32_t subTiles = (sliceLen + tileM - 1U) / tileM;
        const uint32_t fullRows = (subTiles - 1U) * tileM;
        const uint32_t tailRows = sliceLen - fullRows;

        GlobalTensor<int32_t> myRing;
        GlobalTensor<int8_t> yGm;
        myRing.SetGlobalBuffer((__gm__ int32_t*)workspace + uint64_t(cubeId) * ringSlots * slotElements);
        yGm.SetGlobalBuffer((__gm__ int8_t*)yAddr);

        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

        const uint32_t myRows0 = tailRows >> 1;
        const uint32_t myRowOff0 = subId ? myRows0 : 0U;
        CrossCoreWaitFlag(FLAG_READY_0);
        DataCopy(iBuf, myRing[uint64_t(myRowOff0) * slotStride], myRows0 * N);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        uint32_t uCursor = 0U;
        const uint32_t fullMyRows = tileM >> 1;
        const uint32_t fullMyRowOff = subId ? fullMyRows : 0U;
        for (uint32_t iter = 0U; iter < subTiles; ++iter) {
            const uint32_t myRows = (iter == 0U) ? myRows0 : fullMyRows;
            const uint32_t tileElems = myRows * N;
            LocalTensor<half> hDst = uBase[uCursor];

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            ActivatePosSiluPre(iBuf, f, g, hDst, negMerged, tileElems, EVENT_ID0);

            if (iter + 1U < subTiles) {
                const uint32_t nextIter = iter + 1U;
                CrossCoreWaitFlag(FLAG_READY_0 + nextIter);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                DataCopy(iBuf, myRing[uint64_t(nextIter) * slotElements + uint64_t(fullMyRowOff) * slotStride],
                         fullMyRows * N);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }

            ActivatePosSiluPost(f, g, negOne, hDst, tileElems);
            FoldPosMax2048(accMax, hDst, f, tileElems);
            uCursor += tileElems;
        }
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        PipeBarrier<PIPE_V>();

        WholeReduceMax<half>(myMaxH, accMax, 128, 16, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        WholeReduceMax<half>(myMaxH, myMaxH, 16, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);

        const uint32_t tailElems = myRows0 * N;
        const uint32_t fullElems = fullMyRows * N;
        const bool tailLast = (subTiles >= 2U);
        const uint32_t firstOff = tailLast ? tailElems : 0U;
        const uint32_t firstElems = tailLast ? fullElems : tailElems;
        LocalTensor<half> gatherH(TPosition::VECCALC, fOff, 64U);
        float maximum = SyncHalfMaxWithPreCast(
            workspace + maximaOff, myMaxH, worker, workers, gatherH, g, uBase[firstOff], firstElems);
        bool canOverlap = true;
        const uint32_t p2OutOff = AlignBgU32(uEnd, 256U);
        LocalTensor<int8_t> p2Out(TPosition::VECCALC, p2OutOff, 2U * vt);
        if (__builtin_expect(maximum < SILU_ABS_THRESHOLD, 0)) {
            GlobalTensor<float> maximaGmF;
            maximaGmF.SetGlobalBuffer((__gm__ float*)(workspace + maximaOff));
            LocalTensor<half> cMax(TPosition::VECCALC, 0U, 128);
            LocalTensor<half> cTmp(TPosition::VECCALC, fOff, 128);
            LocalTensor<float> statBuf(TPosition::VECCALC, (workers * 32U <= vt) ? (p2OutOff + vt) : (fOff + 256U), workers * 8U);
            maximum = ColdAbsMaxSyncInline(uBase, uCursor, cMax, cTmp, fMax, maximaGmF, statBuf, worker, workers);
            canOverlap = false;
        }

        const float scale = maximum > 0.0f ? maximum / 127.0f : 1.0f;
        if (worker == 0U) {
            StoreScaleBypass(scaleAddr, scale);
        }
        float invScale = 1.0f;
        const bool useMuls = TryExactInvScale(maximum, scale, invScale);
        if (!useMuls) {
            Duplicate(p2Denom, scale, 8, 1, 1, 1);
            PipeBarrier<PIPE_V>();
        }
        SetVectorMask<uint64_t, MaskMode::NORMAL>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
        uint32_t qPing = 0U;
        for (uint32_t p = 0U; p < subTiles; ++p) {
            const uint32_t iter = tailLast ? ((p + 1U < subTiles) ? (p + 1U) : 0U) : p;
            const uint32_t mr = (subTiles - 1U) - iter;
            const uint32_t myRowOff = (iter == 0U) ? myRowOff0 : fullMyRowOff;
            const uint32_t tileElems = (iter == 0U) ? tailElems : fullElems;
            const uint32_t qCursor = (iter == 0U) ? 0U : (tailElems + (iter - 1U) * fullElems);
            const uint32_t outOff = qPing * vt;
            const event_t qEv = static_cast<event_t>(2U + qPing);
            QuantizeTileZeroBar(uBase[qCursor], p2Out[outOff], tileElems, g, f, p2Denom,
                                useMuls, invScale, (canOverlap && p == 0U), qEv);
            SetFlag<HardEvent::V_MTE3>(qEv);
            WaitFlag<HardEvent::V_MTE3>(qEv);
            DataCopy(yGm[uint64_t(sliceBase + mr * tileM + myRowOff) * N], p2Out[outOff], tileElems);
            SetFlag<HardEvent::MTE3_V>(qEv);
            qPing ^= 1U;
        }
        if (worker == 0U) {
            FenceScaleBypass();
        }
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        PipeBarrier<PIPE_ALL>();
    }
}
} // namespace NsQuantMatmulSigmoidMulQuant
#endif
