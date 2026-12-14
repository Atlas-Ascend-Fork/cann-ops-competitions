#include "trace.h"
#include "trace_tiling_key.h"

template<uint32_t schMode>
__global__ __aicore__ void trace(GM_ADDR self, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling) {
    static_assert(schMode <= 10, "Unsupported Trace schedule key");
    if constexpr (schMode == 6) {
        NsTrace::TraceIdentity<DTYPE_SELF>(self, out);
        return;
    }
    if constexpr (schMode == 7) {
        if constexpr (AscendC::IsSameType<DTYPE_SELF, half>::value) {
            if (AscendC::GetBlockIdx() != 0) return;
            AscendC::LocalTensor<half> b1(AscendC::TPosition::B1, 0, 256);
            AscendC::InitConstValueParams<half> zeroB;
            zeroB.repeatTimes = 1;
            zeroB.blockNum = 16;
            zeroB.dstGap = 0;
            zeroB.initValue = static_cast<half>(0.0f);
            AscendC::InitConstValue(b1, zeroB);
            const uint64_t word = *reinterpret_cast<const __gm__ uint64_t*>(tiling);
            NsTrace::TraceTwoCubeHalfWeak(self, out, uint32_t((word >> 32) & 65535ULL));
        }
        return;
    }
    if constexpr (schMode == 8) {
        // Generic bounded-prefix short scalar path (2..8 terms, prefix <= 256B) for both FP16 and FP32.
        if (AscendC::GetBlockIdx() != 0) return;
        if constexpr (AscendC::IsSameType<DTYPE_SELF, float>::value) {
            AscendC::GlobalTensor<float> x;
            x.SetGlobalBuffer((__gm__ float*)self);
            const float v0 = x.GetValue(0);
            const uint64_t word = *reinterpret_cast<const __gm__ uint64_t*>(tiling);
            NsTrace::TraceShortScalarFloatInterleaved(self, out, v0, uint32_t(word & 65535ULL), uint32_t((word >> 32) & 65535ULL));
            return;
        }
        if ((reinterpret_cast<uint64_t>(self) & 7ULL) == 0) {
            AscendC::GlobalTensor<uint64_t> lines;
            lines.SetGlobalBuffer((__gm__ uint64_t*)self);
            AscendC::DataCachePreload(lines, int64_t(0));
        }
        const uint64_t word = *reinterpret_cast<const __gm__ uint64_t*>(tiling);
        NsTrace::TraceShortScalar<DTYPE_SELF>(self, out, uint32_t(word & 65535ULL), uint32_t((word >> 32) & 65535ULL));
        return;
    }
    if constexpr (schMode == 9) {
        if constexpr (AscendC::IsSameType<DTYPE_SELF, half>::value) {
            AscendC::LocalTensor<half> a2(AscendC::TPosition::A2, 0, 256);
            AscendC::InitConstValueParams<half> ones0;
            ones0.repeatTimes = 1;
            ones0.blockNum = 1;
            ones0.dstGap = 0;
            ones0.initValue = static_cast<half>(1.0f);
            AscendC::InitConstValue(a2, ones0);
            const uint64_t word = *reinterpret_cast<const __gm__ uint64_t*>(tiling);
            NsTrace::TraceAicCubeHalf16Weak(self, out, uint32_t((word >> 32) & 65535ULL));
        }
        return;
    }
    if constexpr (schMode == 10) {
        if constexpr (AscendC::IsSameType<DTYPE_SELF, half>::value) {
            const uint64_t word = *reinterpret_cast<const __gm__ uint64_t*>(tiling);
            NsTrace::TraceAicCubeHalfDynamic(self, out, uint32_t(word & 65535ULL),
                uint32_t((word >> 16) & 65535ULL), uint32_t((word >> 32) & 65535ULL));
        }
        return;
    }
    REGISTER_TILING_DEFAULT(TracePackedTilingData);
    const uint64_t packed = *reinterpret_cast<const __gm__ uint64_t*>(tiling);
    if constexpr (schMode == 0 && AscendC::IsSameType<DTYPE_SELF, float>::value) {
        NsTrace::TraceD12FloatPacked(self, out, packed);
        return;
    }
    TraceTilingData cfg;
    cfg.totalNum = int64_t(packed & 0xffffULL);
    cfg.blockFactor = int64_t((packed >> 16) & 0xffffULL);
    cfg.diagonalStride = int64_t((packed >> 32) & 0xffffULL);
    if constexpr (schMode == 5 && AscendC::IsSameType<DTYPE_SELF, half>::value) {
        NsTrace::TraceD18DenseHalf(self, out, &cfg);
        return;
    }
    if constexpr (schMode == 0) {
        if constexpr (AscendC::IsSameType<DTYPE_SELF, float>::value) {
            NsTrace::TracePairedFloat(self, out, &cfg);
        } else if (cfg.totalNum <= 4) {
            NsTrace::TraceTinyHalfMasked<true>(self, out, &cfg);
        } else if (cfg.totalNum <= 32) {
            NsTrace::TraceTinyHalfMasked<false>(self, out, &cfg);
        } else {
            NsTrace::TraceCompactHalf(self, out, &cfg);
        }
    } else if constexpr (schMode == 1) {
        if constexpr (AscendC::IsSameType<DTYPE_SELF, float>::value)
            NsTrace::TracePairedFloat(self, out, &cfg);
        else
            NsTrace::TraceShortHalfPipeline(self, out, &cfg);
    } else if constexpr (schMode == 2) {
        NsTrace::TraceParallel<half, false> op;
        op.Process(self, out, &cfg);
    } else if constexpr (schMode == 3) {
        NsTrace::TraceParallel<float, false> op;
        op.Process(self, out, &cfg);
    } else if constexpr (schMode == 4) {
        NsTrace::TraceParallel<half, true> op;
        op.Process(self, out, &cfg);
    } else if constexpr (schMode == 5) {
        NsTrace::TraceParallel<float, true> op;
        op.Process(self, out, &cfg);
    }
}

// Skip SetSysWorkspaceForce and enforce 128-byte code alignment on all keys (ws[0] == 0).
#if defined(TILING_KEY_VAR)
namespace AscendC {
__aicore__ inline void TraceSkipSysWorkspace(GM_ADDR) {}
}
#define SetSysWorkspaceForce TraceSkipSysWorkspace
#define cce_kernel cce_kernel, aligned(128)
#endif
