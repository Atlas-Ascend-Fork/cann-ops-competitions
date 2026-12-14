/*!
 * \file mhc_sinkhorn_grad.cpp
 * \brief MhcSinkhornGrad 算子 kernel 入口
 */

#include "mhc_sinkhorn_grad.h"

namespace NsBareVec {

using namespace AscendC;

__aicore__ inline void ProcessBareTiny(
    GM_ADDR gradOutput, GM_ADDR normOut, GM_ADDR sumOut, GM_ADDR gradInput,
    const MhcSinkhornGradTilingData* td)
{
#if !defined(__DAV_C220_CUBE__)
    int64_t bid = GetBlockIdx();
    int64_t totalT = td->totalT;
    int32_t n = static_cast<int32_t>(td->n);
    int32_t numIters = static_cast<int32_t>(td->numIters);
    int32_t totalSteps = 2 * numIters;

    __gm__ float* go = reinterpret_cast<__gm__ float*>(gradOutput);
    __gm__ float* no = reinterpret_cast<__gm__ float*>(normOut);
    __gm__ float* so = reinterpret_cast<__gm__ float*>(sumOut);
    __gm__ float* gi = reinterpret_cast<__gm__ float*>(gradInput);

    __ubuf__ float* ub = reinterpret_cast<__ubuf__ float*>(0);

    // 1) C01: T = 1, n = 4 (Zero-stall unrolled setup + pre-expanded sCol/sRow + pair-unrolled Vector!)
    if (n == 4 && totalT == 1) {
        if (bid != 0) {
            return;
        }
        __ubuf__ float* out     = ub + 0;     // BG0 (+0,   64)
        __ubuf__ float* nBuf0   = ub + 64;    // BG1 (+64,  64)
        __ubuf__ float* nBuf1   = ub + 320;   // BG1 (+64,  64)
        __ubuf__ float* g       = ub + 128;   // BG2 (+128, 64)
        __ubuf__ float* p       = ub + 192;   // BG3 (+192, 64)
        __ubuf__ float* dot     = ub + 256;   // BG0 (+0,   64)
        __ubuf__ float* tmp     = ub + 576;   // BG1 (+64,  64)
        __ubuf__ float* mask4   = ub + 512;   // BG0 (+0,   64)
        __ubuf__ uint64_t* m64  = reinterpret_cast<__ubuf__ uint64_t*>(mask4);
        __ubuf__ float* ones    = ub + 640;   // BG2 (+128, 64)
        __ubuf__ float* sColBuf = ub + 704;   // BG3 (+192, 192)
        __ubuf__ float* nBase   = ub + 1024;  // BG0 (+0,   640)
        __ubuf__ float* sBase   = ub + 1856;  // BG1 (+64,  192)
        __ubuf__ float* invS    = ub + 2240;  // BG3 (+192, 192)
        __ubuf__ float* sRowBuf = ub + 2496;  // BG3 (+192, 1280)
        __ubuf__ uint64_t* idx64 = reinterpret_cast<__ubuf__ uint64_t*>(ub + 3840);

        copy_gm_to_ubuf(out, go, 0, 1, 2, 0, 0);
        copy_gm_to_ubuf(nBase, no, 0, 1, static_cast<uint16_t>(totalSteps * 2), 0, 0);
        copy_gm_to_ubuf(sBase, so, 0, 1, static_cast<uint16_t>(numIters), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        vector_dup(ones, 1.0f, 1, 1, 1, 8, 0);

        __ubuf__ uint64_t* exp64  = idx64 + 0;
        __ubuf__ uint64_t* pack64 = idx64 + 16;
        __ubuf__ uint64_t* sOdd64 = idx64 + 24;
        #pragma clang loop unroll(full)
        for (int32_t r = 0; r < 4; ++r) {
            uint64_t b = static_cast<uint64_t>(r * 16);
            exp64[r * 4 + 0] = (b + 0) | ((b + 4) << 32);
            exp64[r * 4 + 1] = (b + 8) | ((b + 12) << 32);
            exp64[r * 4 + 2] = 0ULL;
            exp64[r * 4 + 3] = 0ULL;
            m64[r * 4 + 0] = 0x3f8000003f800000ULL;
            m64[r * 4 + 1] = 0x3f8000003f800000ULL;
            m64[r * 4 + 2] = 0ULL;
            m64[r * 4 + 3] = 0ULL;
            uint64_t pb = static_cast<uint64_t>(r * 32);
            pack64[r * 2 + 0] = (pb + 0) | ((pb + 4) << 32);
            pack64[r * 2 + 1] = (pb + 8) | ((pb + 12) << 32);
        }
        for (int32_t i = 0; i < numIters; ++i) {
            uint64_t sb = static_cast<uint64_t>((2 * i + 1) * 16);
            sOdd64[i * 4 + 0] = (sb + 0) | ((sb + 4) << 32);
            sOdd64[i * 4 + 1] = (sb + 8) | ((sb + 12) << 32);
            sOdd64[i * 4 + 2] = sb | (sb << 32);
            sOdd64[i * 4 + 3] = sb | (sb << 32);
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        pipe_barrier(PIPE_V);

        __ubuf__ uint32_t* expIdx  = reinterpret_cast<__ubuf__ uint32_t*>(exp64);
        __ubuf__ uint32_t* packIdx = reinterpret_cast<__ubuf__ uint32_t*>(pack64);
        __ubuf__ uint32_t* sOddIdx = reinterpret_cast<__ubuf__ uint32_t*>(sOdd64);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        int32_t sCount = numIters * 8;
        int32_t fullS = sCount & ~63;
        int32_t tailS = sCount & 63;
        if (fullS > 0) {
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vdiv(invS, ones, sBase, static_cast<uint8_t>(fullS >> 6), 1, 1, 1, 8, 0, 8);
        }
        if (tailS > 0) {
            set_vector_mask(0ULL, (1ULL << tailS) - 1ULL);
            vdiv(invS + fullS, ones, sBase + fullS, 1, 1, 1, 1, 8, 0, 8);
        }
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(g), expIdx, static_cast<uint32_t>(reinterpret_cast<uint64_t>(out)), 8, 1);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(nBuf1), expIdx, static_cast<uint32_t>(reinterpret_cast<uint64_t>(nBase + (totalSteps - 1) * 16)), 8, 1);
        pipe_barrier(PIPE_V);

        vmul(g, g, mask4, 1, 1, 1, 1, 8, 8, 8);
        vmul(nBuf1, nBuf1, mask4, 1, 1, 1, 1, 8, 8, 8);
        if (numIters > 1) {
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(sRowBuf),
                reinterpret_cast<__ubuf__ uint32_t*>(invS + 8), 1, 8, static_cast<uint8_t>(numIters - 1));
        }
        int32_t oddElems = numIters * 8;
        int32_t fullOdd = oddElems & ~63;
        int32_t tailOdd = oddElems & 63;
        if (fullOdd > 0) {
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vgather(reinterpret_cast<__ubuf__ uint32_t*>(sColBuf), sOddIdx,
                static_cast<uint32_t>(reinterpret_cast<uint64_t>(invS)), 8, static_cast<uint8_t>(fullOdd >> 6));
        }
        if (tailOdd > 0) {
            set_vector_mask(0ULL, (1ULL << tailOdd) - 1ULL);
            vgather(reinterpret_cast<__ubuf__ uint32_t*>(sColBuf + fullOdd), sOddIdx + fullOdd,
                static_cast<uint32_t>(reinterpret_cast<uint64_t>(invS)), 8, 1);
        }
        pipe_barrier(PIPE_V);

        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        for (int32_t i = numIters - 1; i >= 1; --i) {
            // Odd step k = 2*i + 1 (uses nBuf1, prefetches nBuf0 for k = 2*i)
            vmul(p, g, nBuf1, 1, 1, 1, 1, 8, 8, 8);
            vgather(reinterpret_cast<__ubuf__ uint32_t*>(nBuf0), expIdx,
                static_cast<uint32_t>(reinterpret_cast<uint64_t>(nBase + (2 * i) * 16)), 8, 1);
            pipe_barrier(PIPE_V);

            vadd(tmp, p, p + 16, 1, 1, 1, 1, 8, 8, 8);
            vmul(nBuf0, nBuf0, mask4, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(dot, tmp, tmp + 8, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vsub(p, g, dot, 1, 1, 1, 0, 8, 8, 0);
            pipe_barrier(PIPE_V);
            vmul(g, p, sColBuf + i * 8, 1, 1, 1, 0, 8, 8, 0);
            pipe_barrier(PIPE_V);

            // Even step k = 2*i (uses nBuf0, prefetches nBuf1 for k = 2*i - 1)
            vmul(p, g, nBuf0, 1, 1, 1, 1, 8, 8, 8);
            vgather(reinterpret_cast<__ubuf__ uint32_t*>(nBuf1), expIdx,
                static_cast<uint32_t>(reinterpret_cast<uint64_t>(nBase + (2 * i - 1) * 16)), 8, 1);
            pipe_barrier(PIPE_V);

            vcgadd(dot, p, 1, 1, 1, 8);
            vmul(nBuf1, nBuf1, mask4, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(p), reinterpret_cast<__ubuf__ uint32_t*>(dot), 1, 8, 1);
            pipe_barrier(PIPE_V);
            vsub(p, g, p, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmul(g, p, sRowBuf + (i - 1) * 64, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }

        // k = 1 (odd step, uses nBuf1, prefetches nBuf0 for k = 0)
        vmul(p, g, nBuf1, 1, 1, 1, 1, 8, 8, 8);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(nBuf0), expIdx,
            static_cast<uint32_t>(reinterpret_cast<uint64_t>(nBase)), 8, 1);
        pipe_barrier(PIPE_V);

        vadd(tmp, p, p + 16, 1, 1, 1, 1, 8, 8, 8);
        vmul(nBuf0, nBuf0, mask4, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(dot, tmp, tmp + 8, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vsub(p, g, dot, 1, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);
        vmul(g, p, sColBuf, 1, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);

        // k = 0 (Softmax step, uses nBuf0)
        vmul(p, g, nBuf0, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vcgadd(dot, p, 1, 1, 1, 8);
        pipe_barrier(PIPE_V);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(p), reinterpret_cast<__ubuf__ uint32_t*>(dot), 1, 8, 1);
        pipe_barrier(PIPE_V);
        vsub(tmp, g, p, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmul(p, tmp, nBuf0, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFULL);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(out), packIdx, static_cast<uint32_t>(reinterpret_cast<uint64_t>(p)), 8, 1);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

        copy_ubuf_to_gm(gi, out, 0, 1, 2, 0, 0);
        return;
    }

    // 2) Universal n = 6, 1 <= totalT <= 4 * coreNum (m = 1..4: C02, C03, C05 with batched invS + Q0..Q3!)
    if (n == 6) {
        int32_t m = 1;
        int64_t t0 = 0;
        if (totalT <= 2) {
            if (bid != 0) {
                return;
            }
            m = static_cast<int32_t>(totalT);
            t0 = 0;
        } else {
            if (bid >= td->usedCoreNum) {
                return;
            }
            int64_t stepT = ((totalT & 1) == 0) ? 2 : 1;
            if (bid < td->extraCores) {
                m = static_cast<int32_t>(td->baseT + stepT);
                t0 = bid * m;
            } else {
                m = static_cast<int32_t>(td->baseT);
                t0 = td->extraCores * (td->baseT + stepT) + (bid - td->extraCores) * td->baseT;
            }
            if (t0 >= totalT || m <= 0) {
                return;
            }
        }

        int32_t m6 = m * 6;
        int32_t m6Pad8 = (m6 + 7) & ~7;
        uint8_t repM = static_cast<uint8_t>(m);
        uint8_t rep48 = static_cast<uint8_t>(m6Pad8 >> 3);
        int32_t stepNormPad = (m * 36 + 7) & ~7;
        int32_t stepSumPad = (m * 6 + 7) & ~7;
        bool isT2 = (totalT == 2);
        bool alignedNorm = (((totalT | t0 | m) & 1) == 0);

        __ubuf__ float* out   = ub + 0;      // BG0 (+0,   256)
        __ubuf__ float* nBuf0 = ub + 320;    // BG1 (+64,  256)
        __ubuf__ float* nBuf1 = ub + 576;    // BG1 (+64,  256)
        __ubuf__ float* g     = ub + 896;    // BG2 (+128, 256)
        __ubuf__ float* p     = ub + 1216;   // BG3 (+192, 256)
        __ubuf__ float* dot   = ub + 1536;   // BG0 (+0,   256)
        __ubuf__ float* tmp   = ub + 1856;   // BG1 (+64,  256)
        __ubuf__ float* sRow  = ub + 2240;   // BG3 (+192, 256)
        __ubuf__ float* sCol  = ub + 2496;   // BG3 (+192, 384)
        __ubuf__ float* mask6 = ub + 2944;   // BG2 (+128, 64)
        __ubuf__ uint64_t* m64 = reinterpret_cast<__ubuf__ uint64_t*>(mask6);
        __ubuf__ float* ones  = ub + 3008;   // BG3 (+192, 64)
        __ubuf__ float* nBase = ub + 3072;   // BG0 (+0,   40 * 144 = 5760)
        __ubuf__ float* sBase = ub + 8896;   // BG3 (+192, 40 * 24 = 960)
        __ubuf__ float* invS  = ub + 9920;   // BG3 (+192, 40 * 24 = 960)
        __ubuf__ uint64_t* idx64 = reinterpret_cast<__ubuf__ uint64_t*>(ub + 11008);

        int64_t lastOff = static_cast<int64_t>(totalSteps - 1) * totalT + t0;
        if (isT2) {
            copy_gm_to_ubuf(out, go, 0, 1, 9, 0, 0);
            copy_gm_to_ubuf(nBase, no, 0, 1, static_cast<uint16_t>(totalSteps * 9), 0, 0);
            copy_gm_to_ubuf(sBase, so, 0, 1, static_cast<uint16_t>(numIters * 3), 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        } else if (alignedNorm) {
            uint16_t nBlk = static_cast<uint16_t>((m * 36) >> 3);
            uint16_t nGap = static_cast<uint16_t>(((totalT - m) * 36) >> 3);
            copy_gm_to_ubuf(out, go + t0 * 36, 0, 1, nBlk, 0, 0);
            copy_gm_to_ubuf(nBase + (totalSteps - 1) * stepNormPad, no + lastOff * 36, 0, 1, nBlk, 0, 0);
            copy_gm_to_ubuf_align_b32(sBase + (totalSteps - 2) * stepSumPad, so + lastOff * 6, 0, 1, static_cast<uint32_t>(m * 24), 0, 0, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

            copy_gm_to_ubuf(nBase, no + t0 * 36, 0, static_cast<uint16_t>(totalSteps - 1), nBlk, nGap, 0);
            if (totalSteps > 2) {
                copy_gm_to_ubuf_align_b32(sBase, so + (totalT + t0) * 6, 0, static_cast<uint16_t>(totalSteps - 2),
                    static_cast<uint32_t>(m * 24), 0, 0, static_cast<uint32_t>((totalT - m) * 24), 0);
            }
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        } else {
            copy_gm_to_ubuf_align_b32(out, go + t0 * 36, 0, 1, static_cast<uint32_t>(m * 144), 0, 0, 0, 0);
            copy_gm_to_ubuf_align_b32(nBase + (totalSteps - 1) * stepNormPad, no + lastOff * 36, 0, 1, static_cast<uint32_t>(m * 144), 0, 0, 0, 0);
            copy_gm_to_ubuf_align_b32(sBase + (totalSteps - 2) * stepSumPad, so + lastOff * 6, 0, 1, static_cast<uint32_t>(m * 24), 0, 0, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

            copy_gm_to_ubuf_align_b32(nBase, no + t0 * 36, 0, static_cast<uint16_t>(totalSteps - 1),
                static_cast<uint32_t>(m * 144), 0, 0, static_cast<uint32_t>((totalT - m) * 144), 0);
            if (totalSteps > 2) {
                copy_gm_to_ubuf_align_b32(sBase, so + (totalT + t0) * 6, 0, static_cast<uint16_t>(totalSteps - 2),
                    static_cast<uint32_t>(m * 24), 0, 0, static_cast<uint32_t>((totalT - m) * 24), 0);
            }
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        }

        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        vector_dup(ones, 1.0f, 1, 1, 1, 8, 0);

        __ubuf__ uint64_t* exp64  = idx64 + 0;    // 96 uint64
        __ubuf__ uint64_t* sOdd64 = idx64 + 96;   // 160 uint64
        __ubuf__ uint64_t* pack64 = idx64 + 256;  // 96 uint64

        #pragma clang loop unroll(full)
        for (int32_t r = 0; r < 8; ++r) {
            m64[r * 4 + 0] = 0x3f8000003f800000ULL;
            m64[r * 4 + 1] = 0x3f8000003f800000ULL;
            m64[r * 4 + 2] = 0x3f8000003f800000ULL;
            m64[r * 4 + 3] = 0ULL;
        }

        int32_t expRows = static_cast<int32_t>(rep48) * 8;
        for (int32_t r = 0; r < m6; ++r) {
            uint64_t b = static_cast<uint64_t>(r * 24);
            exp64[r * 4 + 0] = (b + 0) | ((b + 4) << 32);
            exp64[r * 4 + 1] = (b + 8) | ((b + 12) << 32);
            exp64[r * 4 + 2] = (b + 16) | ((b + 20) << 32);
            exp64[r * 4 + 3] = 0ULL;
            uint64_t pb = static_cast<uint64_t>(r * 32);
            pack64[r * 3 + 0] = (pb + 0) | ((pb + 4) << 32);
            pack64[r * 3 + 1] = (pb + 8) | ((pb + 12) << 32);
            pack64[r * 3 + 2] = (pb + 16) | ((pb + 20) << 32);
        }
        for (int32_t r = m6; r < expRows; ++r) {
            exp64[r * 4 + 0] = 0ULL;
            exp64[r * 4 + 1] = 0ULL;
            exp64[r * 4 + 2] = 0ULL;
            exp64[r * 4 + 3] = 0ULL;
        }
        int32_t packWords = ((m * 36 + 63) & ~63) >> 1;
        for (int32_t w = m6 * 3; w < packWords; ++w) {
            pack64[w] = 0ULL;
        }

        if (isT2) {
            int32_t padOddT2 = (numIters + 3) & ~3;
            for (int32_t i = 0; i < numIters; ++i) {
                uint64_t sb0 = static_cast<uint64_t>(i * 96 + 48);
                sOdd64[i * 8 + 0] = (sb0 + 0) | ((sb0 + 4) << 32);
                sOdd64[i * 8 + 1] = (sb0 + 8) | ((sb0 + 12) << 32);
                sOdd64[i * 8 + 2] = (sb0 + 16) | ((sb0 + 20) << 32);
                sOdd64[i * 8 + 3] = sb0 | (sb0 << 32);
                uint64_t sb1 = sb0 + 24ULL;
                sOdd64[i * 8 + 4] = (sb1 + 0) | ((sb1 + 4) << 32);
                sOdd64[i * 8 + 5] = (sb1 + 8) | ((sb1 + 12) << 32);
                sOdd64[i * 8 + 6] = (sb1 + 16) | ((sb1 + 20) << 32);
                sOdd64[i * 8 + 7] = sb1 | (sb1 << 32);
            }
            for (int32_t i = numIters; i < padOddT2; ++i) {
                #pragma clang loop unroll(full)
                for (int32_t u = 0; u < 8; ++u) {
                    sOdd64[i * 8 + u] = 0ULL;
                }
            }
        } else {
            for (int32_t j = 0; j < m; ++j) {
                uint64_t sb = static_cast<uint64_t>(j * 24);
                sOdd64[j * 4 + 0] = (sb + 0) | ((sb + 4) << 32);
                sOdd64[j * 4 + 1] = (sb + 8) | ((sb + 12) << 32);
                sOdd64[j * 4 + 2] = (sb + 16) | ((sb + 20) << 32);
                sOdd64[j * 4 + 3] = sb | (sb << 32);
            }
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        pipe_barrier(PIPE_V);

        __ubuf__ uint32_t* expIdx  = reinterpret_cast<__ubuf__ uint32_t*>(exp64);
        __ubuf__ uint32_t* sOddIdx = reinterpret_cast<__ubuf__ uint32_t*>(sOdd64);
        __ubuf__ uint32_t* packIdx = reinterpret_cast<__ubuf__ uint32_t*>(pack64);
        __ubuf__ float* nBuf[2] = {nBuf0, nBuf1};

        uint64_t maskM8 = (1ULL << (m * 8)) - 1ULL;
        uint64_t maskM6 = (1ULL << m6) - 1ULL;

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        if (isT2) {
            int32_t sCount = numIters * 24;
            int32_t fullS = sCount & ~63;
            int32_t tailS = sCount & 63;
            if (fullS > 0) {
                set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                vdiv(invS, ones, sBase, static_cast<uint8_t>(fullS >> 6), 1, 1, 1, 8, 0, 8);
            }
            if (tailS > 0) {
                set_vector_mask(0ULL, (1ULL << tailS) - 1ULL);
                vdiv(invS + fullS, ones, sBase + fullS, 1, 1, 1, 1, 8, 0, 8);
            }
        } else {
            int32_t lastS = (totalSteps - 2) * stepSumPad;
            set_vector_mask(0ULL, maskM6);
            vdiv(invS + lastS, ones, sBase + lastS, 1, 1, 1, 1, 8, 0, 8);
        }
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(g), expIdx, static_cast<uint32_t>(reinterpret_cast<uint64_t>(out)), 8, rep48);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(nBuf[1]), expIdx,
            static_cast<uint32_t>(reinterpret_cast<uint64_t>(nBase + (totalSteps - 1) * stepNormPad)), 8, rep48);
        pipe_barrier(PIPE_V);

        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        vmul(nBuf[1], nBuf[1], mask6, rep48, 1, 1, 1, 8, 8, 0);
        vmul(g, g, mask6, rep48, 1, 1, 1, 8, 8, 0);
        if (isT2) {
            vgather(reinterpret_cast<__ubuf__ uint32_t*>(sCol), sOddIdx,
                static_cast<uint32_t>(reinterpret_cast<uint64_t>(invS)), 8, static_cast<uint8_t>((numIters + 3) >> 2));
        } else {
            set_vector_mask(0ULL, maskM8);
            vgather(reinterpret_cast<__ubuf__ uint32_t*>(sCol), sOddIdx,
                static_cast<uint32_t>(reinterpret_cast<uint64_t>(invS + (totalSteps - 2) * stepSumPad)), 8, 1);
        }
        pipe_barrier(PIPE_V);

        int32_t cur = 1;
        for (int32_t k = totalSteps - 1; k >= 1; --k) {
            int32_t nxt = cur ^ 1;
            if (!isT2 && k == totalSteps - 1) {
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                if (totalSteps > 2) {
                    int32_t remS = (totalSteps - 2) * stepSumPad;
                    int32_t fullS = remS & ~63;
                    int32_t tailS = remS & 63;
                    if (fullS > 0) {
                        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        vdiv(invS, ones, sBase, static_cast<uint8_t>(fullS >> 6), 1, 1, 1, 8, 0, 8);
                    }
                    if (tailS > 0) {
                        set_vector_mask(0ULL, (1ULL << tailS) - 1ULL);
                        vdiv(invS + fullS, ones, sBase + fullS, 1, 1, 1, 1, 8, 0, 8);
                    }
                }
            }
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vmul(p, g, nBuf[cur], rep48, 1, 1, 1, 8, 8, 8);
            vgather(reinterpret_cast<__ubuf__ uint32_t*>(nBuf[nxt]), expIdx,
                static_cast<uint32_t>(reinterpret_cast<uint64_t>(nBase + (k - 1) * stepNormPad)), 8, rep48);
            if ((k & 1) == 0) {
                if (isT2) {
                    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(sRow),
                        reinterpret_cast<__ubuf__ uint32_t*>(invS + (k >> 1) * 24), 1, 8, 2);
                } else {
                    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(sRow),
                        reinterpret_cast<__ubuf__ uint32_t*>(invS + (k - 1) * stepSumPad), 1, 8, rep48);
                    set_vector_mask(0ULL, maskM8);
                    vgather(reinterpret_cast<__ubuf__ uint32_t*>(sCol), sOddIdx,
                        static_cast<uint32_t>(reinterpret_cast<uint64_t>(invS + (k - 2) * stepSumPad)), 8, 1);
                }
            }
            pipe_barrier(PIPE_V);

            if ((k & 1) == 1) {
                set_vector_mask(0ULL, 0xFFULL);
                vadd(dot, p + 0, p + 8, repM, 1, 1, 1, 1, 6, 6);
                vadd(out, p + 16, p + 24, repM, 1, 1, 1, 1, 6, 6);
                vadd(tmp, p + 32, p + 40, repM, 1, 1, 1, 1, 6, 6);
                set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                vmul(nBuf[nxt], nBuf[nxt], mask6, rep48, 1, 1, 1, 8, 8, 0);
                pipe_barrier(PIPE_V);

                set_vector_mask(0ULL, maskM8);
                vadd(dot, dot, out, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vadd(dot, dot, tmp, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);

                set_vector_mask(0ULL, 0x0000FFFFFFFFFFFFULL);
                vsub(p, g, dot, repM, 1, 1, 0, 6, 6, 1);
                pipe_barrier(PIPE_V);
                __ubuf__ float* scPtr = isT2 ? (sCol + (k >> 1) * 16) : sCol;
                vmul(g, p, scPtr, repM, 1, 1, 0, 6, 6, 1);
                pipe_barrier(PIPE_V);
            } else {
                set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                vcgadd(dot, p, rep48, 1, 1, 8);
                vmul(nBuf[nxt], nBuf[nxt], mask6, rep48, 1, 1, 1, 8, 8, 0);
                pipe_barrier(PIPE_V);

                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(p), reinterpret_cast<__ubuf__ uint32_t*>(dot), 1, 8, rep48);
                pipe_barrier(PIPE_V);

                set_vector_mask(0ULL, 0x0000FFFFFFFFFFFFULL);
                vsub(tmp, g, p, repM, 1, 1, 1, 6, 6, 6);
                pipe_barrier(PIPE_V);
                vmul(g, tmp, sRow, repM, 1, 1, 1, 6, 6, 6);
                pipe_barrier(PIPE_V);
            }
            cur = nxt;
        }

        // Softmax step (k = 0)
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        vmul(p, g, nBuf[cur], rep48, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vcgadd(dot, p, rep48, 1, 1, 8);
        pipe_barrier(PIPE_V);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(p), reinterpret_cast<__ubuf__ uint32_t*>(dot), 1, 8, rep48);
        pipe_barrier(PIPE_V);
        vsub(tmp, g, p, rep48, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmul(p, tmp, nBuf[cur], rep48, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        uint8_t repPack = static_cast<uint8_t>((m * 36 + 63) >> 6);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(out), packIdx, static_cast<uint32_t>(reinterpret_cast<uint64_t>(p)), 8, repPack);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

        if (isT2 || alignedNorm) {
            copy_ubuf_to_gm(gi + t0 * 36, out, 0, 1, static_cast<uint16_t>((m * 36) >> 3), 0, 0);
        } else {
            copy_ubuf_to_gm_align_b32(gi + t0 * 36, out, 0, 1, static_cast<uint32_t>(m * 144), 0, 0, 0, 0);
        }
        return;
    }

    // 3) Universal n = 8, 1 <= totalT <= 8 * coreNum (m = 1..8: C04, Q0..Q3 zero-conflict + batched invS!)
    if (n == 8) {
        int32_t m = 1;
        int64_t t0 = 0;
        if (totalT > 1) {
            if (bid >= td->usedCoreNum) {
                return;
            }
            if (bid < td->extraCores) {
                m = static_cast<int32_t>(td->baseT + 1);
                t0 = bid * m;
            } else {
                m = static_cast<int32_t>(td->baseT);
                t0 = td->extraCores * (td->baseT + 1) + (bid - td->extraCores) * td->baseT;
            }
            if (t0 >= totalT || m <= 0) {
                return;
            }
        } else if (bid != 0) {
            return;
        }
        int32_t m64 = m * 64;
        int32_t m8 = m * 8;
        uint8_t repM = static_cast<uint8_t>(m);

        __ubuf__ float* dot   = ub + 0;      // BG0 (+0,   512)
        __ubuf__ float* p     = ub + 576;    // BG1 (+64,  512)
        __ubuf__ float* g     = ub + 1152;   // BG2 (+128, 512)
        __ubuf__ float* tmp   = ub + 1728;   // BG3 (+192, 512)
        __ubuf__ float* ones  = ub + 2368;   // BG1 (+64,  64)
        __ubuf__ float* nBase = ub + 2560;   // BG0 (+0,   40 * 512 = 20480)
        __ubuf__ float* sBase = ub + 23040;  // BG0 (+0,   40 * 64 = 2560)
        __ubuf__ float* invS  = ub + 25792;  // BG3 (+192, 40 * 64 = 2560)

        int64_t lastOff = static_cast<int64_t>(totalSteps - 1) * totalT + t0;
        copy_gm_to_ubuf(g, go + t0 * 64, 0, 1, static_cast<uint16_t>(m * 8), 0, 0);
        copy_gm_to_ubuf(nBase + (totalSteps - 1) * m64, no + lastOff * 64, 0, 1, static_cast<uint16_t>(m * 8), 0, 0);
        copy_gm_to_ubuf(sBase + (totalSteps - 2) * m8, so + lastOff * 8, 0, 1, static_cast<uint16_t>(m), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        copy_gm_to_ubuf(nBase, no + t0 * 64, 0, static_cast<uint16_t>(totalSteps - 1), static_cast<uint16_t>(m * 8), static_cast<uint16_t>((totalT - m) * 8), 0);
        if (totalSteps > 2) {
            copy_gm_to_ubuf(sBase, so + (totalT + t0) * 8, 0, static_cast<uint16_t>(totalSteps - 2), static_cast<uint16_t>(m), static_cast<uint16_t>(totalT - m), 0);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        vector_dup(ones, 1.0f, 1, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        uint64_t m8Mask = (m == 8) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << m8) - 1ULL);
        set_vector_mask(0ULL, m8Mask);
        vdiv(invS + (totalSteps - 2) * m8, ones, sBase + (totalSteps - 2) * m8, 1, 1, 1, 1, 8, 0, 8);
        pipe_barrier(PIPE_V);

        for (int32_t k = totalSteps - 1; k >= 1; --k) {
            if (k == totalSteps - 1) {
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                if (totalSteps > 2) {
                    int32_t remS = (totalSteps - 2) * m8;
                    int32_t fullS = remS & ~63;
                    int32_t tailS = remS & 63;
                    if (fullS > 0) {
                        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        vdiv(invS, ones, sBase, static_cast<uint8_t>(fullS >> 6), 1, 1, 1, 8, 0, 8);
                    }
                    if (tailS > 0) {
                        set_vector_mask(0ULL, (1ULL << tailS) - 1ULL);
                        vdiv(invS + fullS, ones, sBase + fullS, 1, 1, 1, 1, 8, 0, 8);
                    }
                }
            }
            __ubuf__ float* nk = nBase + k * m64;
            __ubuf__ float* ik = invS + (k - 1) * m8;
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vmul(p, g, nk, repM, 1, 1, 1, 8, 8, 8);
            if ((k & 1) == 0) {
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(tmp), reinterpret_cast<__ubuf__ uint32_t*>(ik), 1, 8, repM);
            }
            pipe_barrier(PIPE_V);

            if ((k & 1) == 1) {
                set_vector_mask(0ULL, 0xFFFFFFFFULL);
                vadd(tmp, p, p + 32, repM, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, 0xFFFFULL);
                vadd(p, tmp, tmp + 16, repM, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, 0xFFULL);
                vadd(dot, p, p + 8, repM, 1, 1, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                vsub(p, g, dot, repM, 1, 1, 0, 8, 8, 1);
                pipe_barrier(PIPE_V);
                vmul(g, p, ik, repM, 1, 1, 0, 8, 8, 1);
                pipe_barrier(PIPE_V);
            } else {
                vcgadd(dot, p, repM, 1, 1, 8);
                pipe_barrier(PIPE_V);
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(p), reinterpret_cast<__ubuf__ uint32_t*>(dot), 1, 8, repM);
                pipe_barrier(PIPE_V);
                set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                vsub(p, g, p, repM, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vmul(g, p, tmp, repM, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
            }
        }

        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        vmul(p, g, nBase, repM, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vcgadd(dot, p, repM, 1, 1, 8);
        pipe_barrier(PIPE_V);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(p), reinterpret_cast<__ubuf__ uint32_t*>(dot), 1, 8, repM);
        pipe_barrier(PIPE_V);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        vsub(tmp, g, p, repM, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmul(g, tmp, nBase, repM, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

        copy_ubuf_to_gm(gi + t0 * 64, g, 0, 1, static_cast<uint16_t>(m * 8), 0, 0);
        return;
    }

    // 4) Universal n = 4, 2 <= totalT <= 16 * coreNum (m = 1..16: Q0..Q3 zero-conflict + batched invS!)
    if (bid >= td->usedCoreNum) {
        return;
    }
    int64_t stepT = ((totalT & 1) == 0) ? 2 : 1;
    int32_t m = 0;
    int64_t t0 = 0;
    if (totalT == 2) {
        if (bid != 0) {
            return;
        }
        m = 2;
        t0 = 0;
    } else if (bid < td->extraCores) {
        m = static_cast<int32_t>(td->baseT + stepT);
        t0 = bid * m;
    } else {
        m = static_cast<int32_t>(td->baseT);
        t0 = td->extraCores * (td->baseT + stepT) + (bid - td->extraCores) * td->baseT;
    }
    if (t0 >= totalT || m <= 0) {
        return;
    }

    int32_t mEven = (m + 1) & ~1;
    uint8_t repN = static_cast<uint8_t>(mEven >> 1);
    uint8_t repM = static_cast<uint8_t>(m);
    int32_t stepNorm = m * 16;
    int32_t m8Pad = mEven * 4;
    bool alignedSum = (((totalT | t0 | m) & 1) == 0);

    __ubuf__ float* out   = ub + 0;      // BG0 (+0,   512)
    __ubuf__ float* nBuf0 = ub + 576;    // BG1 (+64,  512)
    __ubuf__ float* nBuf1 = ub + 1088;   // BG1 (+64,  512)
    __ubuf__ float* g     = ub + 1664;   // BG2 (+128, 512)
    __ubuf__ float* p     = ub + 2240;   // BG3 (+192, 512)
    __ubuf__ float* dot   = ub + 2816;   // BG0 (+0,   512)
    __ubuf__ float* tmp   = ub + 3392;   // BG1 (+64,  512)
    __ubuf__ float* sBuf0 = ub + 4032;   // BG3 (+192, 512)
    __ubuf__ float* sBuf1 = ub + 4544;   // BG3 (+192, 512)
    __ubuf__ float* mask4 = ub + 5120;   // BG0 (+0,   512)
    __ubuf__ uint64_t* m64 = reinterpret_cast<__ubuf__ uint64_t*>(mask4);
    __ubuf__ float* ones  = ub + 5696;   // BG1 (+64,  64)
    __ubuf__ float* nBase = ub + 5888;   // BG0 (+0,   10240)
    __ubuf__ float* sBase = ub + 16128;  // BG0 (+0,   2560)
    __ubuf__ float* invS  = ub + 18880;  // BG3 (+192, 2560)
    __ubuf__ uint64_t* exp64  = reinterpret_cast<__ubuf__ uint64_t*>(ub + 21504);
    __ubuf__ uint64_t* sum64  = reinterpret_cast<__ubuf__ uint64_t*>(ub + 22016);
    __ubuf__ uint64_t* pack64 = reinterpret_cast<__ubuf__ uint64_t*>(ub + 22528);

    int64_t lastOff = static_cast<int64_t>(totalSteps - 1) * totalT + t0;
    copy_gm_to_ubuf(out, go + t0 * 16, 0, 1, static_cast<uint16_t>(m * 2), 0, 0);
    copy_gm_to_ubuf(nBase + (totalSteps - 1) * stepNorm, no + lastOff * 16, 0, 1, static_cast<uint16_t>(m * 2), 0, 0);
    if (alignedSum) {
        copy_gm_to_ubuf(sBase + (totalSteps - 2) * m8Pad, so + lastOff * 4, 0, 1, static_cast<uint16_t>(m >> 1), 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32(sBase + (totalSteps - 2) * m8Pad, so + lastOff * 4, 0, 1, static_cast<uint32_t>(m * 16), 0, 0, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    copy_gm_to_ubuf(nBase, no + t0 * 16, 0, static_cast<uint16_t>(totalSteps - 1), static_cast<uint16_t>(m * 2), static_cast<uint16_t>((totalT - m) * 2), 0);
    if (totalSteps > 2) {
        if (alignedSum) {
            copy_gm_to_ubuf(sBase, so + (totalT + t0) * 4, 0, static_cast<uint16_t>(totalSteps - 2), static_cast<uint16_t>(m >> 1), static_cast<uint16_t>((totalT - m) >> 1), 0);
        } else {
            copy_gm_to_ubuf_align_b32(sBase, so + (totalT + t0) * 4, 0, static_cast<uint16_t>(totalSteps - 2),
                static_cast<uint32_t>(m * 16), 0, 0, static_cast<uint32_t>((totalT - m) * 16), 0);
        }
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    vector_dup(ones, 1.0f, 1, 1, 1, 8, 0);
    #pragma clang loop unroll(disable)
    for (int32_t t = 0; t < mEven; ++t) {
        if (t < m) {
            uint64_t sb = static_cast<uint64_t>(t * 16);
            uint64_t sw0 = (sb + 0) | ((sb + 4) << 32);
            uint64_t sw1 = (sb + 8) | ((sb + 12) << 32);
            #pragma clang loop unroll(full)
            for (int32_t r = 0; r < 4; ++r) {
                int32_t w = (t * 4 + r) * 4;
                uint64_t nb = static_cast<uint64_t>((t * 16 + r * 4) * 4);
                exp64[w + 0] = (nb + 0) | ((nb + 4) << 32);
                exp64[w + 1] = (nb + 8) | ((nb + 12) << 32);
                exp64[w + 2] = 0ULL;
                exp64[w + 3] = 0ULL;
                sum64[w + 0] = sw0;
                sum64[w + 1] = sw1;
                sum64[w + 2] = 0ULL;
                sum64[w + 3] = 0ULL;
                m64[w + 0] = 0x3f8000003f800000ULL;
                m64[w + 1] = 0x3f8000003f800000ULL;
                m64[w + 2] = 0ULL;
                m64[w + 3] = 0ULL;
                int32_t pw = (t * 4 + r) * 2;
                uint64_t pb = static_cast<uint64_t>((t * 4 + r) * 32);
                pack64[pw + 0] = (pb + 0) | ((pb + 4) << 32);
                pack64[pw + 1] = (pb + 8) | ((pb + 12) << 32);
            }
        } else {
            #pragma clang loop unroll(full)
            for (int32_t r = 0; r < 4; ++r) {
                int32_t w = (t * 4 + r) * 4;
                exp64[w + 0] = 0ULL; exp64[w + 1] = 0ULL; exp64[w + 2] = 0ULL; exp64[w + 3] = 0ULL;
                sum64[w + 0] = 0ULL; sum64[w + 1] = 0ULL; sum64[w + 2] = 0ULL; sum64[w + 3] = 0ULL;
                m64[w + 0] = 0ULL;   m64[w + 1] = 0ULL;   m64[w + 2] = 0ULL;   m64[w + 3] = 0ULL;
            }
        }
    }
    int32_t packWords4 = ((m * 16 + 63) & ~63) >> 1;
    #pragma clang loop unroll(disable)
    for (int32_t w = m * 8; w < packWords4; ++w) {
        pack64[w] = 0ULL;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    pipe_barrier(PIPE_V);

    __ubuf__ uint32_t* expIdx  = reinterpret_cast<__ubuf__ uint32_t*>(exp64);
    __ubuf__ uint32_t* sumIdx  = reinterpret_cast<__ubuf__ uint32_t*>(sum64);
    __ubuf__ uint32_t* packIdx = reinterpret_cast<__ubuf__ uint32_t*>(pack64);
    __ubuf__ float* nBuf[2] = {nBuf0, nBuf1};
    __ubuf__ float* sBuf[2] = {sBuf0, sBuf1};

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(g), expIdx, static_cast<uint32_t>(reinterpret_cast<uint64_t>(out)), 8, repN);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(nBuf[1]), expIdx, static_cast<uint32_t>(reinterpret_cast<uint64_t>(nBase + (totalSteps - 1) * stepNorm)), 8, repN);
    uint64_t m4Mask = (m == 16) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << (m * 4)) - 1ULL);
    set_vector_mask(0ULL, m4Mask);
    vdiv(invS + (totalSteps - 2) * m8Pad, ones, sBase + (totalSteps - 2) * m8Pad, 1, 1, 1, 1, 8, 0, 8);
    pipe_barrier(PIPE_V);

    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    vmul(nBuf[1], nBuf[1], mask4, repN, 1, 1, 1, 8, 8, 8);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(sBuf[1]), sumIdx, static_cast<uint32_t>(reinterpret_cast<uint64_t>(invS + (totalSteps - 2) * m8Pad)), 8, repN);
    pipe_barrier(PIPE_V);

    int32_t cur = 1;
    for (int32_t k = totalSteps - 1; k >= 1; --k) {
        int32_t nxt = cur ^ 1;
        if (k == totalSteps - 1) {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            if (totalSteps > 2) {
                int32_t remS = (totalSteps - 2) * m8Pad;
                int32_t fullS = remS & ~63;
                int32_t tailS = remS & 63;
                if (fullS > 0) {
                    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                    vdiv(invS, ones, sBase, static_cast<uint8_t>(fullS >> 6), 1, 1, 1, 8, 0, 8);
                }
                if (tailS > 0) {
                    set_vector_mask(0ULL, (1ULL << tailS) - 1ULL);
                    vdiv(invS + fullS, ones, sBase + fullS, 1, 1, 1, 1, 8, 0, 8);
                }
            }
        }
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        vmul(p, g, nBuf[cur], repN, 1, 1, 1, 8, 8, 8);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(nBuf[nxt]), expIdx, static_cast<uint32_t>(reinterpret_cast<uint64_t>(nBase + (k - 1) * stepNorm)), 8, repN);
        pipe_barrier(PIPE_V);

        if ((k & 1) == 1) {
            set_vector_mask(0ULL, 0xFFFFULL);
            vadd(tmp, p, p + 16, repM, 1, 1, 1, 4, 4, 4);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vmul(nBuf[nxt], nBuf[nxt], mask4, repN, 1, 1, 1, 8, 8, 8);
            if (k > 1) {
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(sBuf[nxt]), reinterpret_cast<__ubuf__ uint32_t*>(invS + (k - 2) * m8Pad), 1, 8, repN);
            }
            pipe_barrier(PIPE_V);

            set_vector_mask(0ULL, 0xFFULL);
            vadd(dot, tmp, tmp + 8, repM, 1, 1, 1, 1, 4, 4);
            pipe_barrier(PIPE_V);

            set_vector_mask(0ULL, 0xFFFFFFFFULL);
            vsub(p, g, dot, repM, 1, 1, 0, 4, 4, 1);
            pipe_barrier(PIPE_V);
            vmul(g, p, sBuf[cur], repM, 1, 1, 1, 4, 4, 4);
            pipe_barrier(PIPE_V);
        } else {
            vcgadd(dot, p, repN, 1, 1, 8);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vmul(nBuf[nxt], nBuf[nxt], mask4, repN, 1, 1, 1, 8, 8, 8);
            vgather(reinterpret_cast<__ubuf__ uint32_t*>(sBuf[nxt]), sumIdx, static_cast<uint32_t>(reinterpret_cast<uint64_t>(invS + (k - 2) * m8Pad)), 8, repN);
            pipe_barrier(PIPE_V);

            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(p), reinterpret_cast<__ubuf__ uint32_t*>(dot), 1, 8, repN);
            pipe_barrier(PIPE_V);

            set_vector_mask(0ULL, 0xFFFFFFFFULL);
            vsub(tmp, g, p, repM, 1, 1, 1, 4, 4, 4);
            pipe_barrier(PIPE_V);
            vmul(g, tmp, sBuf[cur], repM, 1, 1, 1, 4, 4, 4);
            pipe_barrier(PIPE_V);
        }
        cur = nxt;
    }

    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    vmul(p, g, nBuf[cur], repN, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vcgadd(dot, p, repN, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(p), reinterpret_cast<__ubuf__ uint32_t*>(dot), 1, 8, repN);
    pipe_barrier(PIPE_V);
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    vsub(tmp, g, p, repN, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(p, tmp, nBuf[cur], repN, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    uint8_t repPack4 = static_cast<uint8_t>((m * 16 + 63) >> 6);
    if (m <= 4) {
        set_vector_mask(0ULL, (m == 4) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << (m * 16)) - 1ULL));
    }
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(out), packIdx, static_cast<uint32_t>(reinterpret_cast<uint64_t>(p)), 8, repPack4);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    copy_ubuf_to_gm(gi + t0 * 16, out, 0, 1, static_cast<uint16_t>(m * 2), 0, 0);
#endif
}

// Dedicated Zero-TPipe 2D-Preload Exact N=8 qLo=0 Dekker kernel (C07: T=256, n=8, K=20 + up to K<=34, Q0..Q3 zero-conflict)
__aicore__ inline void ProcessExactN8Preload(
    GM_ADDR gradOutput, GM_ADDR normOut, GM_ADDR sumOut, GM_ADDR gradInput,
    const MhcSinkhornGradTilingData* td)
{
#if !defined(__DAV_C220_CUBE__)
    int64_t bid = GetBlockIdx();
    int64_t totalT = td->totalT;
    int32_t numIters = static_cast<int32_t>(td->numIters);
    int32_t totalSteps = 2 * numIters;

    int32_t m = 1;
    int64_t t0 = 0;
    if (totalT > 1) {
        if (bid >= td->usedCoreNum) {
            return;
        }
        if (bid < td->extraCores) {
            m = static_cast<int32_t>(td->baseT + 1);
            t0 = bid * m;
        } else {
            m = static_cast<int32_t>(td->baseT);
            t0 = td->extraCores * (td->baseT + 1) + (bid - td->extraCores) * td->baseT;
        }
        if (t0 >= totalT || m <= 0) {
            return;
        }
    } else if (bid != 0) {
        return;
    }

    int32_t m64 = m * 64;
    int32_t m8 = m * 8;
    int32_t m8Pad16 = (m8 + 15) & ~15;
    uint8_t repM = static_cast<uint8_t>(m);
    uint8_t repM4 = static_cast<uint8_t>((m + 3) >> 2);
    uint8_t repHalf = static_cast<uint8_t>(m8Pad16 >> 4);
    uint16_t trDstStride = (repHalf == 1) ? 0 : 2;
    uint16_t trSrcStride = (repHalf == 1) ? 0 : 16;
    uint64_t m8Mask = (m == 8) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << m8) - 1ULL);

    __gm__ float* go = reinterpret_cast<__gm__ float*>(gradOutput);
    __gm__ float* no = reinterpret_cast<__gm__ float*>(normOut);
    __gm__ float* so = reinterpret_cast<__gm__ float*>(sumOut);
    __gm__ float* gi = reinterpret_cast<__gm__ float*>(gradInput);

    __ubuf__ float* ub = reinterpret_cast<__ubuf__ float*>(0);
    __ubuf__ float* nTmp     = ub + 0;      // BG0 (+0,   512)
    __ubuf__ float* p        = ub + 576;    // BG1 (+64,  512)
    __ubuf__ float* g        = ub + 1152;   // BG2 (+128, 512)
    __ubuf__ float* tmp      = ub + 1728;   // BG3 (+192, 512: 8 cols * 64 rows)
    __ubuf__ float* dot      = ub + 2240;   // BG3 (+192, 64)
    __ubuf__ float* invSBrcb = ub + 2496;   // BG3 (+192, 512)
    __ubuf__ float* sHiBrcb  = ub + 3072;   // BG0 (+0,   512)
    __ubuf__ float* sLoBrcb  = ub + 3840;   // BG0 (+0,   512)
    __ubuf__ float* sHiOne   = ub + 4352;   // BG0 (+0,   64)
    __ubuf__ float* sLoOne   = ub + 4608;   // BG0 (+0,   64)
    __ubuf__ float* ones     = ub + 4736;   // BG2 (+128, 64)
    __ubuf__ uint16_t* maskU16 = reinterpret_cast<__ubuf__ uint16_t*>(ub + 4800); // BG3 (+192, 64 floats)
    __ubuf__ uint64_t* va64  = reinterpret_cast<__ubuf__ uint64_t*>(ub + 4864);   // BG0 (+0,   64 floats)

    bool bulkSHiLo = (numIters <= 20);
    int32_t stepN = (m64 + 127) & ~127;
    int32_t stepS = bulkSHiLo ? 128 : m8;
    uint16_t nDstGap = static_cast<uint16_t>((stepN - m64) >> 3);
    uint16_t sDstGap = bulkSHiLo ? static_cast<uint16_t>(16 - m) : 0;

    __ubuf__ float* nBase = ub + 5120;      // BG0 (+0)
    __ubuf__ float* sBase = bulkSHiLo ? (ub + 25664) : (ub + 40000); // BG1 (+64)
    __ubuf__ float* invS  = bulkSHiLo ? (ub + 30784) : (ub + 44480); // BG1/BG3
    __ubuf__ float* sHi   = ub + 35840;     // BG0 (+0,   used when bulkSHiLo)
    __ubuf__ float* sLo   = ub + 40960;     // BG0 (+0,   used when bulkSHiLo)

    int64_t lastOff = static_cast<int64_t>(totalSteps - 1) * totalT + t0;
    copy_gm_to_ubuf(g, go + t0 * 64, 0, 1, static_cast<uint16_t>(m * 8), 0, 0);
    copy_gm_to_ubuf(nBase + (totalSteps - 1) * stepN, no + lastOff * 64, 0, 1, static_cast<uint16_t>(m * 8), 0, 0);
    copy_gm_to_ubuf(sBase + (totalSteps - 2) * stepS, so + lastOff * 8, 0, 1, static_cast<uint16_t>(m), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    copy_gm_to_ubuf(nBase, no + t0 * 64, 0, static_cast<uint16_t>(totalSteps - 1), static_cast<uint16_t>(m * 8), static_cast<uint16_t>((totalT - m) * 8), nDstGap);
    if (totalSteps > 2) {
        copy_gm_to_ubuf(sBase, so + (totalT + t0) * 8, 0, static_cast<uint16_t>(totalSteps - 2), static_cast<uint16_t>(m), static_cast<uint16_t>(totalT - m), sDstGap);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    uint64_t pB = static_cast<uint64_t>(reinterpret_cast<uint64_t>(p)) >> 5;
    uint64_t dB = static_cast<uint64_t>(reinterpret_cast<uint64_t>(tmp)) >> 5;
    va64[0] = NsMhcSinkhornGrad::PackVa4(pB + 0, pB + 1, pB + 2, pB + 3);
    va64[1] = NsMhcSinkhornGrad::PackVa4(pB + 4, pB + 5, pB + 6, pB + 7);
    va64[2] = NsMhcSinkhornGrad::PackVa4(pB + 8, pB + 9, pB + 10, pB + 11);
    va64[3] = NsMhcSinkhornGrad::PackVa4(pB + 12, pB + 13, pB + 14, pB + 15);
    va64[4] = NsMhcSinkhornGrad::PackVa4(dB + 0, dB + 1, dB + 8, dB + 9);
    va64[5] = NsMhcSinkhornGrad::PackVa4(dB + 16, dB + 17, dB + 24, dB + 25);
    va64[6] = NsMhcSinkhornGrad::PackVa4(dB + 32, dB + 33, dB + 40, dB + 41);
    va64[7] = NsMhcSinkhornGrad::PackVa4(dB + 48, dB + 49, dB + 56, dB + 57);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

    vld_va_reg(VA0, va64 + 4, L128);
    vld_va_reg(VA1, va64 + 4, H128);
    vld_va_reg(VA2, va64 + 0, L128);
    vld_va_reg(VA3, va64 + 0, H128);

    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    vector_dup(ones, 1.0f, 1, 1, 1, 8, 0);
    vector_dup(reinterpret_cast<__ubuf__ int32_t*>(maskU16), static_cast<int32_t>(0xFFFFF000U), 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    int32_t lastS = (totalSteps - 2) * stepS;
    set_vector_mask(0ULL, m8Mask);
    vdiv(invS + lastS, ones, sBase + lastS, 1, 1, 1, 1, 8, 0, 8);
    if (bulkSHiLo) {
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        vand(reinterpret_cast<__ubuf__ uint16_t*>(sHi + lastS), reinterpret_cast<__ubuf__ uint16_t*>(sBase + lastS), maskU16, 1, 1, 1, 1, 8, 8, 0);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, m8Mask);
        vsub(sLo + lastS, sBase + lastS, sHi + lastS, 1, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);

    for (int32_t k = totalSteps - 1; k >= 1; --k) {
        if (k == totalSteps - 2) {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            if (bulkSHiLo) {
                uint8_t sReps = static_cast<uint8_t>(totalSteps - 2);
                set_vector_mask(0ULL, m8Mask);
                vdiv(invS, ones, sBase, sReps, 1, 1, 1, 16, 0, 16);
                set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                vand(reinterpret_cast<__ubuf__ uint16_t*>(sHi), reinterpret_cast<__ubuf__ uint16_t*>(sBase), maskU16, sReps, 1, 1, 1, 16, 16, 0);
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, m8Mask);
                vsub(sLo, sBase, sHi, sReps, 1, 1, 1, 16, 16, 16);
                pipe_barrier(PIPE_V);
            } else {
                int32_t remS = (totalSteps - 2) * m8;
                int32_t fullS = remS & ~63;
                int32_t tailS = remS & 63;
                if (fullS > 0) {
                    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                    vdiv(invS, ones, sBase, static_cast<uint8_t>(fullS >> 6), 1, 1, 1, 8, 0, 8);
                }
                if (tailS > 0) {
                    set_vector_mask(0ULL, (1ULL << tailS) - 1ULL);
                    vdiv(invS + fullS, ones, sBase + fullS, 1, 1, 1, 1, 8, 0, 8);
                }
                pipe_barrier(PIPE_V);
            }
        }

        __ubuf__ float* nk  = nBase + k * stepN;
        __ubuf__ float* sk  = sBase + (k - 1) * stepS;
        __ubuf__ float* ik  = invS + (k - 1) * stepS;
        __ubuf__ float* shk = bulkSHiLo ? (sHi + (k - 1) * stepS) : sHiOne;
        __ubuf__ float* slk = bulkSHiLo ? (sLo + (k - 1) * stepS) : sLoOne;

        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        vmul(p, g, nk, repM, 1, 1, 1, 8, 8, 8);
        if (!bulkSHiLo) {
            vand(reinterpret_cast<__ubuf__ uint16_t*>(sHiOne), reinterpret_cast<__ubuf__ uint16_t*>(sk), maskU16, 1, 1, 1, 1, 8, 8, 0);
        }
        if ((k & 1) == 0) {
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(invSBrcb), reinterpret_cast<__ubuf__ uint32_t*>(ik), 1, 8, repM);
            if (bulkSHiLo) {
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(sHiBrcb), reinterpret_cast<__ubuf__ uint32_t*>(shk), 1, 8, repM);
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(sLoBrcb), reinterpret_cast<__ubuf__ uint32_t*>(slk), 1, 8, repM);
            }
        }
        pipe_barrier(PIPE_V);

        if ((k & 1) == 1) {
            if (!bulkSHiLo) {
                set_vector_mask(0ULL, m8Mask);
                vsub(sLoOne, sk, sHiOne, 1, 1, 1, 1, 8, 8, 8);
            }
            set_vector_mask(0ULL, 0xFFFFFFFFULL);
            vadd(p, p, p + 32, repM, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(dot, p, p + 8, repM4, 1, 8, 8, 4, 32, 32);
            pipe_barrier(PIPE_V);
            vadd(dot, dot, p + 16, repM4, 1, 1, 8, 4, 4, 32);
            pipe_barrier(PIPE_V);
            vadd(dot, dot, p + 24, repM4, 1, 1, 8, 4, 4, 32);
            pipe_barrier(PIPE_V);

            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vsub(nTmp, g, dot, repM, 1, 1, 0, 8, 8, 1);
            pipe_barrier(PIPE_V);
            vmul(g, nTmp, ik, repM, 1, 1, 0, 8, 8, 1);
            pipe_barrier(PIPE_V);

            vand(reinterpret_cast<__ubuf__ uint16_t*>(p), reinterpret_cast<__ubuf__ uint16_t*>(g), maskU16, repM, 1, 1, 1, 8, 8, 0);
            pipe_barrier(PIPE_V);

            vmul(tmp, p, shk, repM, 1, 1, 0, 8, 8, 1);
            vmul(g, p, slk, repM, 1, 1, 0, 8, 8, 1);
            pipe_barrier(PIPE_V);

            vsub(nTmp, nTmp, tmp, repM, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vsub(nTmp, nTmp, g, repM, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmul(tmp, nTmp, ik, repM, 1, 1, 0, 8, 8, 1);
            pipe_barrier(PIPE_V);
            vadd(g, p, tmp, repM, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        } else {
            scatter_vnchwconv_b32(VA0, VA2, repHalf, trDstStride, trSrcStride);
            if (!bulkSHiLo) {
                set_vector_mask(0ULL, m8Mask);
                vsub(sLoOne, sk, sHiOne, 1, 1, 1, 1, 8, 8, 8);
            }
            pipe_barrier(PIPE_V);

            set_vector_mask(0ULL, m8Mask);
            vadd(tmp, tmp, tmp + 256, 4, 1, 1, 1, 8, 8, 8);
            if (!bulkSHiLo) {
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(sHiBrcb), reinterpret_cast<__ubuf__ uint32_t*>(sHiOne), 1, 8, repM);
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(sLoBrcb), reinterpret_cast<__ubuf__ uint32_t*>(sLoOne), 1, 8, repM);
            }
            pipe_barrier(PIPE_V);
            vadd(dot, tmp, tmp + 64, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(dot, dot, tmp + 128, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(dot, dot, tmp + 192, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(tmp), reinterpret_cast<__ubuf__ uint32_t*>(dot), 1, 8, repM);
            pipe_barrier(PIPE_V);

            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vsub(nTmp, g, tmp, repM, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmul(g, nTmp, invSBrcb, repM, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            vand(reinterpret_cast<__ubuf__ uint16_t*>(p), reinterpret_cast<__ubuf__ uint16_t*>(g), maskU16, repM, 1, 1, 1, 8, 8, 0);
            pipe_barrier(PIPE_V);

            vmul(tmp, p, sHiBrcb, repM, 1, 1, 1, 8, 8, 8);
            vmul(g, p, sLoBrcb, repM, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            vsub(nTmp, nTmp, tmp, repM, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vsub(nTmp, nTmp, g, repM, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmul(tmp, nTmp, invSBrcb, repM, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(g, p, tmp, repM, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
    }

    // Exact Softmax step (k = 0)
    if (totalSteps == 2) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    vmul(p, g, nBase, repM, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    scatter_vnchwconv_b32(VA0, VA2, repHalf, trDstStride, trSrcStride);
    pipe_barrier(PIPE_V);

    set_vector_mask(0ULL, m8Mask);
    vadd(tmp, tmp, tmp + 256, 4, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(dot, tmp, tmp + 64, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(dot, dot, tmp + 128, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(dot, dot, tmp + 192, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(p), reinterpret_cast<__ubuf__ uint32_t*>(dot), 1, 8, repM);
    pipe_barrier(PIPE_V);

    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    vsub(nTmp, g, p, repM, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(g, nTmp, nBase, repM, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    copy_ubuf_to_gm(gi + t0 * 64, g, 0, 1, static_cast<uint16_t>(m * 8), 0, 0);
#endif
}

// Dedicated Zero-TPipe 2D-Preload Fast N=6 Mid kernel (C06 T=500 K=10, C08 T=512 K=15: 4*coreNum < T <= 16*coreNum, Q0..Q3)
__aicore__ inline void ProcessBareN6Mid(
    GM_ADDR gradOutput, GM_ADDR normOut, GM_ADDR sumOut, GM_ADDR gradInput,
    const MhcSinkhornGradTilingData* td)
{
#if !defined(__DAV_C220_CUBE__)
    int64_t bid = GetBlockIdx();
    if (bid >= td->usedCoreNum) {
        return;
    }
    int64_t totalT = td->totalT;
    int32_t numIters = static_cast<int32_t>(td->numIters);
    int32_t totalSteps = 2 * numIters;

    int64_t stepT = ((totalT & 1) == 0) ? 2 : 1;
    int32_t m = 0;
    int64_t t0 = 0;
    if (bid < td->extraCores) {
        m = static_cast<int32_t>(td->baseT + stepT);
        t0 = bid * m;
    } else {
        m = static_cast<int32_t>(td->baseT);
        t0 = td->extraCores * (td->baseT + stepT) + (bid - td->extraCores) * td->baseT;
    }
    if (t0 >= totalT || m <= 0) {
        return;
    }

    int32_t m6 = m * 6;
    int32_t m6Pad16 = (m6 + 15) & ~15;
    uint8_t repM = static_cast<uint8_t>(m);
    uint8_t repM8 = static_cast<uint8_t>((m + 7) >> 3);
    uint8_t rep48 = static_cast<uint8_t>(m6Pad16 >> 3);
    uint8_t repHalf = static_cast<uint8_t>(m6Pad16 >> 4);
    uint16_t trDstStride = (repHalf == 1) ? 0 : 2;
    uint16_t trSrcStride = (repHalf == 1) ? 0 : 16;
    uint8_t colAddReps = (m6 > 64) ? 2 : 1;
    int32_t stepNormPad = (m * 36 + 7) & ~7;
    int32_t stepSumPad = (m6 + 7) & ~7;
    bool alignedNorm = (((totalT | t0 | m) & 1) == 0);
    bool useInvS = (totalT > 500) || (numIters >= 12);

    __gm__ float* go = reinterpret_cast<__gm__ float*>(gradOutput);
    __gm__ float* no = reinterpret_cast<__gm__ float*>(normOut);
    __gm__ float* so = reinterpret_cast<__gm__ float*>(sumOut);
    __gm__ float* gi = reinterpret_cast<__gm__ float*>(gradInput);

    __ubuf__ float* ub    = reinterpret_cast<__ubuf__ float*>(0);
    __ubuf__ float* out   = ub + 0;      // BG0 (+0,   768)
    __ubuf__ float* nBuf0 = ub + 832;    // BG1 (+64,  768)
    __ubuf__ float* nBuf1 = ub + 1600;   // BG1 (+64,  768)
    __ubuf__ float* g     = ub + 2432;   // BG2 (+128, 768)
    __ubuf__ float* p     = ub + 3264;   // BG3 (+192, 768)
    __ubuf__ float* dot   = ub + 4096;   // BG0 (+0,   256)
    __ubuf__ float* tmp   = ub + 4352;   // BG0 (+0,   1024: 8 cols * 128 rows)
    __ubuf__ float* sRow  = ub + 5568;   // BG3 (+192, 768)
    __ubuf__ float* sCol  = ub + 6336;   // BG3 (+192, 128)
    __ubuf__ float* mask6 = ub + 6656;   // BG0 (+0,   768)
    __ubuf__ uint64_t* m64 = reinterpret_cast<__ubuf__ uint64_t*>(mask6);
    __ubuf__ float* ones  = ub + 7552;   // BG2 (+128, 64)
    __ubuf__ uint64_t* va64 = reinterpret_cast<__ubuf__ uint64_t*>(ub + 7680); // BG0 (+0, 64 floats)
    __ubuf__ float* nBase = ub + 7936;   // BG0 (+0,   40 * 576 = 23040)
    __ubuf__ float* sBase = ub + 31040;  // BG1 (+64,  40 * 96 = 3840)
    __ubuf__ float* invS  = ub + 35008;  // BG3 (+192, 40 * 96 = 3840)
    __ubuf__ uint64_t* idx64 = reinterpret_cast<__ubuf__ uint64_t*>(ub + 38912);

    int64_t lastOff = static_cast<int64_t>(totalSteps - 1) * totalT + t0;
    if (alignedNorm) {
        uint16_t nBlk = static_cast<uint16_t>((m * 36) >> 3);
        uint16_t nGap = static_cast<uint16_t>(((totalT - m) * 36) >> 3);
        copy_gm_to_ubuf(out, go + t0 * 36, 0, 1, nBlk, 0, 0);
        copy_gm_to_ubuf(nBase + (totalSteps - 1) * stepNormPad, no + lastOff * 36, 0, 1, nBlk, 0, 0);
        copy_gm_to_ubuf_align_b32(sBase + (totalSteps - 2) * stepSumPad, so + lastOff * 6, 0, 1, static_cast<uint32_t>(m * 24), 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        copy_gm_to_ubuf(nBase, no + t0 * 36, 0, static_cast<uint16_t>(totalSteps - 1), nBlk, nGap, 0);
        if (totalSteps > 2) {
            copy_gm_to_ubuf_align_b32(sBase, so + (totalT + t0) * 6, 0, static_cast<uint16_t>(totalSteps - 2),
                static_cast<uint32_t>(m * 24), 0, 0, static_cast<uint32_t>((totalT - m) * 24), 0);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    } else {
        copy_gm_to_ubuf_align_b32(out, go + t0 * 36, 0, 1, static_cast<uint32_t>(m * 144), 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b32(nBase + (totalSteps - 1) * stepNormPad, no + lastOff * 36, 0, 1, static_cast<uint32_t>(m * 144), 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b32(sBase + (totalSteps - 2) * stepSumPad, so + lastOff * 6, 0, 1, static_cast<uint32_t>(m * 24), 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        copy_gm_to_ubuf_align_b32(nBase, no + t0 * 36, 0, static_cast<uint16_t>(totalSteps - 1),
            static_cast<uint32_t>(m * 144), 0, 0, static_cast<uint32_t>((totalT - m) * 144), 0);
        if (totalSteps > 2) {
            copy_gm_to_ubuf_align_b32(sBase, so + (totalT + t0) * 6, 0, static_cast<uint16_t>(totalSteps - 2),
                static_cast<uint32_t>(m * 24), 0, 0, static_cast<uint32_t>((totalT - m) * 24), 0);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }

    uint64_t pB = static_cast<uint64_t>(reinterpret_cast<uint64_t>(p)) >> 5;
    uint64_t dB = static_cast<uint64_t>(reinterpret_cast<uint64_t>(tmp)) >> 5;
    va64[0] = NsMhcSinkhornGrad::PackVa4(pB + 0, pB + 1, pB + 2, pB + 3);
    va64[1] = NsMhcSinkhornGrad::PackVa4(pB + 4, pB + 5, pB + 6, pB + 7);
    va64[2] = NsMhcSinkhornGrad::PackVa4(pB + 8, pB + 9, pB + 10, pB + 11);
    va64[3] = NsMhcSinkhornGrad::PackVa4(pB + 12, pB + 13, pB + 14, pB + 15);
    va64[4] = NsMhcSinkhornGrad::PackVa4(dB + 0, dB + 1, dB + 16, dB + 17);
    va64[5] = NsMhcSinkhornGrad::PackVa4(dB + 32, dB + 33, dB + 48, dB + 49);
    va64[6] = NsMhcSinkhornGrad::PackVa4(dB + 64, dB + 65, dB + 80, dB + 81);
    va64[7] = NsMhcSinkhornGrad::PackVa4(dB + 96, dB + 97, dB + 112, dB + 113);

    __ubuf__ uint64_t* exp64  = idx64 + 0;    // 384 uint64
    __ubuf__ uint64_t* sOdd64 = idx64 + 384;  // 64 uint64
    __ubuf__ uint64_t* pack64 = idx64 + 448;  // 288 uint64

    #pragma clang loop unroll(disable)
    for (int32_t r = 0; r < m6Pad16; ++r) {
        if (r < m6) {
            uint64_t b = static_cast<uint64_t>(r * 24);
            exp64[r * 4 + 0] = (b + 0) | ((b + 4) << 32);
            exp64[r * 4 + 1] = (b + 8) | ((b + 12) << 32);
            exp64[r * 4 + 2] = (b + 16) | ((b + 20) << 32);
            exp64[r * 4 + 3] = 0ULL;
            m64[r * 4 + 0] = 0x3f8000003f800000ULL;
            m64[r * 4 + 1] = 0x3f8000003f800000ULL;
            m64[r * 4 + 2] = 0x3f8000003f800000ULL;
            m64[r * 4 + 3] = 0ULL;
            uint64_t pb = static_cast<uint64_t>(r * 32);
            pack64[r * 3 + 0] = (pb + 0) | ((pb + 4) << 32);
            pack64[r * 3 + 1] = (pb + 8) | ((pb + 12) << 32);
            pack64[r * 3 + 2] = (pb + 16) | ((pb + 20) << 32);
        } else {
            exp64[r * 4 + 0] = 0ULL; exp64[r * 4 + 1] = 0ULL; exp64[r * 4 + 2] = 0ULL; exp64[r * 4 + 3] = 0ULL;
            m64[r * 4 + 0] = 0ULL;   m64[r * 4 + 1] = 0ULL;   m64[r * 4 + 2] = 0ULL;   m64[r * 4 + 3] = 0ULL;
        }
    }
    #pragma clang loop unroll(disable)
    for (int32_t j = 0; j < m; ++j) {
        uint64_t sb = static_cast<uint64_t>(j * 24);
        sOdd64[j * 4 + 0] = (sb + 0) | ((sb + 4) << 32);
        sOdd64[j * 4 + 1] = (sb + 8) | ((sb + 12) << 32);
        sOdd64[j * 4 + 2] = (sb + 16) | ((sb + 20) << 32);
        sOdd64[j * 4 + 3] = sb | (sb << 32);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

    vld_va_reg(VA0, va64 + 4, L128);
    vld_va_reg(VA1, va64 + 4, H128);
    vld_va_reg(VA2, va64 + 0, L128);
    vld_va_reg(VA3, va64 + 0, H128);

    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    if (!useInvS) {
        vector_dup(tmp, 0.0f, 16, 1, 1, 8, 0);
    } else {
        vector_dup(ones, 1.0f, 1, 1, 1, 8, 0);
    }
    pipe_barrier(PIPE_V);

    __ubuf__ uint32_t* expIdx  = reinterpret_cast<__ubuf__ uint32_t*>(exp64);
    __ubuf__ uint32_t* sOddIdx = reinterpret_cast<__ubuf__ uint32_t*>(sOdd64);
    __ubuf__ uint32_t* packIdx = reinterpret_cast<__ubuf__ uint32_t*>(pack64);
    __ubuf__ float* nBuf[2] = {nBuf0, nBuf1};
    __ubuf__ float* sSrcBase = useInvS ? invS : sBase;

    uint64_t maskM8Lo = (m >= 8) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << (m * 8)) - 1ULL);
    uint64_t maskM8Hi = (m > 8) ? ((m == 16) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << ((m - 8) * 8)) - 1ULL)) : 0ULL;

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    int32_t lastS = (totalSteps - 2) * stepSumPad;
    if (useInvS) {
        if (m6 <= 64) {
            set_vector_mask(0ULL, (m6 == 64) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << m6) - 1ULL));
            vdiv(invS + lastS, ones, sBase + lastS, 1, 1, 1, 1, 8, 0, 8);
        } else {
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vdiv(invS + lastS, ones, sBase + lastS, 1, 1, 1, 1, 8, 0, 8);
            set_vector_mask(0ULL, (1ULL << (m6 - 64)) - 1ULL);
            vdiv(invS + lastS + 64, ones, sBase + lastS + 64, 1, 1, 1, 1, 8, 0, 8);
        }
    }
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(g), expIdx, static_cast<uint32_t>(reinterpret_cast<uint64_t>(out)), 8, rep48);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(nBuf[1]), expIdx,
        static_cast<uint32_t>(reinterpret_cast<uint64_t>(nBase + (totalSteps - 1) * stepNormPad)), 8, rep48);
    pipe_barrier(PIPE_V);

    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    vmul(nBuf[1], nBuf[1], mask6, rep48, 1, 1, 1, 8, 8, 8);
    vmul(g, g, mask6, rep48, 1, 1, 1, 8, 8, 8);
    set_vector_mask(0ULL, maskM8Lo);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(sCol), sOddIdx, static_cast<uint32_t>(reinterpret_cast<uint64_t>(sSrcBase + lastS)), 8, 1);
    if (m > 8) {
        set_vector_mask(0ULL, maskM8Hi);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(sCol + 64), sOddIdx + 64, static_cast<uint32_t>(reinterpret_cast<uint64_t>(sSrcBase + lastS)), 8, 1);
    }
    pipe_barrier(PIPE_V);

    int32_t cur = 1;
    for (int32_t k = totalSteps - 1; k >= 1; --k) {
        int32_t nxt = cur ^ 1;
        if (k == totalSteps - 1) {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            if (useInvS && totalSteps > 2) {
                int32_t remS = (totalSteps - 2) * stepSumPad;
                int32_t fullS = remS & ~63;
                int32_t tailS = remS & 63;
                if (fullS > 0) {
                    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                    vdiv(invS, ones, sBase, static_cast<uint8_t>(fullS >> 6), 1, 1, 1, 8, 0, 8);
                }
                if (tailS > 0) {
                    set_vector_mask(0ULL, (1ULL << tailS) - 1ULL);
                    vdiv(invS + fullS, ones, sBase + fullS, 1, 1, 1, 1, 8, 0, 8);
                }
            }
        }
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        vmul(p, g, nBuf[cur], rep48, 1, 1, 1, 8, 8, 8);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(nBuf[nxt]), expIdx,
            static_cast<uint32_t>(reinterpret_cast<uint64_t>(nBase + (k - 1) * stepNormPad)), 8, rep48);
        if ((k & 1) == 0) {
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(sRow), reinterpret_cast<__ubuf__ uint32_t*>(sSrcBase + (k - 1) * stepSumPad), 1, 8, rep48);
            __ubuf__ float* sOddPtr = sSrcBase + (k - 2) * stepSumPad;
            set_vector_mask(0ULL, maskM8Lo);
            vgather(reinterpret_cast<__ubuf__ uint32_t*>(sCol), sOddIdx, static_cast<uint32_t>(reinterpret_cast<uint64_t>(sOddPtr)), 8, 1);
            if (m > 8) {
                set_vector_mask(0ULL, maskM8Hi);
                vgather(reinterpret_cast<__ubuf__ uint32_t*>(sCol + 64), sOddIdx + 64, static_cast<uint32_t>(reinterpret_cast<uint64_t>(sOddPtr)), 8, 1);
            }
        }
        pipe_barrier(PIPE_V);

        if ((k & 1) == 1) {
            if (useInvS) {
                set_vector_mask(0ULL, 0xFFULL);
                vadd(dot, p + 0, p + 8, repM, 1, 1, 1, 1, 6, 6);
                vadd(out, p + 16, p + 24, repM, 1, 1, 1, 1, 6, 6);
                vadd(tmp, p + 32, p + 40, repM, 1, 1, 1, 1, 6, 6);
                set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                vmul(nBuf[nxt], nBuf[nxt], mask6, rep48, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);

                vadd(dot, dot, out, repM8, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vadd(dot, dot, tmp, repM8, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
            } else {
                set_vector_mask(0ULL, 0xFFULL);
                vadd(dot, p + 0, p + 32, repM, 1, 1, 1, 1, 6, 6);
                set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                vmul(nBuf[nxt], nBuf[nxt], mask6, rep48, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);

                set_vector_mask(0ULL, 0xFFULL);
                vadd(dot, dot, p + 40, repM, 1, 1, 1, 1, 1, 6);
                pipe_barrier(PIPE_V);
                vadd(dot, dot, p + 8, repM, 1, 1, 1, 1, 1, 6);
                pipe_barrier(PIPE_V);
                vadd(dot, dot, p + 16, repM, 1, 1, 1, 1, 1, 6);
                pipe_barrier(PIPE_V);
                vadd(dot, dot, p + 24, repM, 1, 1, 1, 1, 1, 6);
                pipe_barrier(PIPE_V);
            }

            set_vector_mask(0ULL, 0x0000FFFFFFFFFFFFULL);
            vsub(p, g, dot, repM, 1, 1, 0, 6, 6, 1);
            pipe_barrier(PIPE_V);
            if (useInvS) {
                vmul(g, p, sCol, repM, 1, 1, 0, 6, 6, 1);
            } else {
                vdiv(g, p, sCol, repM, 1, 1, 0, 6, 6, 1);
            }
            pipe_barrier(PIPE_V);
        } else {
            if (useInvS) {
                set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                vcgadd(dot, p, rep48, 1, 1, 8);
                vmul(nBuf[nxt], nBuf[nxt], mask6, rep48, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
            } else {
                scatter_vnchwconv_b32(VA0, VA2, repHalf, trDstStride, trSrcStride);
                set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                vmul(nBuf[nxt], nBuf[nxt], mask6, rep48, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);

                vadd(dot, tmp + 4 * 128, tmp + 5 * 128, colAddReps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vadd(dot, tmp + 0 * 128, dot, colAddReps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vadd(dot, dot, tmp + 1 * 128, colAddReps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vadd(dot, dot, tmp + 2 * 128, colAddReps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vadd(dot, dot, tmp + 3 * 128, colAddReps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
            }

            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(p), reinterpret_cast<__ubuf__ uint32_t*>(dot), 1, 8, rep48);
            pipe_barrier(PIPE_V);

            set_vector_mask(0ULL, 0x0000FFFFFFFFFFFFULL);
            vsub(out, g, p, repM, 1, 1, 1, 6, 6, 6);
            pipe_barrier(PIPE_V);
            if (useInvS) {
                vmul(g, out, sRow, repM, 1, 1, 1, 6, 6, 6);
            } else {
                vdiv(g, out, sRow, repM, 1, 1, 1, 6, 6, 6);
            }
            pipe_barrier(PIPE_V);
        }
        cur = nxt;
    }

    // Softmax step (k = 0)
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    vmul(p, g, nBuf[cur], rep48, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if (useInvS) {
        vcgadd(dot, p, rep48, 1, 1, 8);
        pipe_barrier(PIPE_V);
    } else {
        scatter_vnchwconv_b32(VA0, VA2, repHalf, trDstStride, trSrcStride);
        pipe_barrier(PIPE_V);

        vadd(dot, tmp + 4 * 128, tmp + 5 * 128, colAddReps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(dot, tmp + 0 * 128, dot, colAddReps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(dot, dot, tmp + 1 * 128, colAddReps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(dot, dot, tmp + 2 * 128, colAddReps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(dot, dot, tmp + 3 * 128, colAddReps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }

    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(p), reinterpret_cast<__ubuf__ uint32_t*>(dot), 1, 8, rep48);
    pipe_barrier(PIPE_V);

    vsub(out, g, p, rep48, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(p, out, nBuf[cur], rep48, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    int32_t packElems = m * 36;
    uint8_t packFull = static_cast<uint8_t>(packElems >> 6);
    int32_t packTail = packElems & 63;
    if (packFull > 0) {
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(out), packIdx, static_cast<uint32_t>(reinterpret_cast<uint64_t>(p)), 8, packFull);
    }
    if (packTail > 0) {
        int32_t pOff = static_cast<int32_t>(packFull) * 64;
        set_vector_mask(0ULL, (1ULL << packTail) - 1ULL);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(out + pOff), packIdx + pOff, static_cast<uint32_t>(reinterpret_cast<uint64_t>(p)), 8, 1);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    if (alignedNorm) {
        copy_ubuf_to_gm(gi + t0 * 36, out, 0, 1, static_cast<uint16_t>((m * 36) >> 3), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(gi + t0 * 36, out, 0, 1, static_cast<uint32_t>(m * 144), 0, 0, 0, 0);
    }
#endif
}

} // namespace NsBareVec

enum class MhcSinkhornGradTilingKey : uint32_t
{
    TILING_KEY_MHCSINKHORNGRAD_MODE_0 = 0,
    TILING_KEY_MHCSINKHORNGRAD_MODE_1 = 1,
    TILING_KEY_MHCSINKHORNGRAD_MODE_2 = 2,
    TILING_KEY_MHCSINKHORNGRAD_MODE_3 = 3,
    TILING_KEY_MHCSINKHORNGRAD_MODE_4 = 4,
    TILING_KEY_MHCSINKHORNGRAD_MODE_5 = 5,
    TILING_KEY_MHCSINKHORNGRAD_MODE_6 = 6,
    TILING_KEY_MHCSINKHORNGRAD_MODE_7 = 7,
};

template <uint32_t schMode>
__global__ __aicore__ __attribute__((aligned(32768))) void mhc_sinkhorn_grad(
    GM_ADDR gradOutput, GM_ADDR normOut, GM_ADDR sumOut, GM_ADDR gradInput, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(MhcSinkhornGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(MhcSinkhornGradTilingData, tilingData, tiling);
    if constexpr (schMode == 5) {
        NsBareVec::ProcessBareTiny(gradOutput, normOut, sumOut, gradInput, &tilingData);
    } else if constexpr (schMode == 6) {
        NsBareVec::ProcessExactN8Preload(gradOutput, normOut, sumOut, gradInput, &tilingData);
    } else if constexpr (schMode == 7) {
        NsBareVec::ProcessBareN6Mid(gradOutput, normOut, sumOut, gradInput, &tilingData);
    } else {
        NsMhcSinkhornGrad::MhcSinkhornGrad<float, schMode> op;
        op.Init(gradOutput, normOut, sumOut, gradInput, &tilingData);
        op.Process();
    }
}
