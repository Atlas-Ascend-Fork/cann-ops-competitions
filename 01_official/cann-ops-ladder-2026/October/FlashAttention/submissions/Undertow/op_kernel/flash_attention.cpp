#include "kernel_operator.h"
#include "flash_attention_tiling_data.h"
#if __has_include("matmul/matmul_intf.h")
#include "matmul/matmul_intf.h"

namespace CpuMm = AscendC;
#else
#include "lib/matmul_intf.h"

namespace CpuMm = matmul;
#endif
using namespace AscendC;
namespace CpuAttention {
    template <class T> class Kernel {
        TPipe *pipe;
        TBuf<TPosition::VECCALC> work;
        GlobalTensor<T> qi, ki, vi;
        GlobalTensor<T> mask, output;
        GlobalTensor<float> q, k, v;
        GlobalTensor<float> scores, result;
        LocalTensor<float> row, temp, small;
        LocalTensor<T> raw;
        uint64_t batches, heads, length, dim, sp, dp, total;
        uint32_t cores, causal, hasMask;
        float scale;
        __aicore__ inline void ScalarReady() {
            auto e = pipe->FetchEventID(HardEvent::S_MTE3);
            SetFlag<HardEvent::S_MTE3>(e);
            WaitFlag<HardEvent::S_MTE3>(e);
        }

        __aicore__ inline void VectorReady() {
            auto e = pipe->FetchEventID(HardEvent::V_MTE3);
            SetFlag<HardEvent::V_MTE3>(e);
            WaitFlag<HardEvent::V_MTE3>(e);
        }

        __aicore__ inline void Convert(GlobalTensor<T> &in, GlobalTensor<float> &out, uint64_t head) {
            for (uint64_t r = 0; r < sp; ++r) {
                Duplicate(row, 0.0f, uint32_t(dp));
                PipeBarrier<PIPE_ALL>();
                if (r < length) {
                    if constexpr (sizeof(T) == 2) {
                        Duplicate(raw, T(0), uint32_t(dp));
                        PipeBarrier<PIPE_ALL>();
                        DataCopyPad(raw, in[head * length * dim + r * dim],
                                    DataCopyExtParams{1, uint32_t(dim * 2), 0, 0, 0},
                                    DataCopyPadExtParams<T>{true, 0, uint8_t((16 - dim % 16) % 16), 0});
                        PipeBarrier<PIPE_ALL>();
                        Cast(row, raw, RoundMode::CAST_NONE, uint32_t(dp));
                        PipeBarrier<PIPE_ALL>();
                    } else {
                        DataCopyPad(row, in[head * length * dim + r * dim],
                                    DataCopyExtParams{1, uint32_t(dim * 4), 0, 0, 0},
                                    DataCopyPadExtParams<float>{true, 0, uint8_t((8 - dim % 8) % 8), 0});
                        PipeBarrier<PIPE_ALL>();
                    }
                }
                VectorReady();
                DataCopy(out[r * dp], row, uint32_t(dp));
                PipeBarrier<PIPE_ALL>();
            }
        }

      public:
        using A = CpuMm::MatmulType<TPosition::GM, CubeFormat::ND, float>;
        using B = CpuMm::MatmulType<TPosition::GM, CubeFormat::ND, float, true>;
        CpuMm::Matmul<A, B, A> first;
        CpuMm::Matmul<A, A, A> second;
        __aicore__ inline void Init(GM_ADDR qq, GM_ADDR kk, GM_ADDR vv, GM_ADDR mm, GM_ADDR oo, GM_ADDR ws,
                                    TPipe *pp, const FlashAttentionTilingData &td) {
            pipe = pp;
            batches = td.batches;
            heads = td.heads;
            length = td.length;
            dim = td.dim;
            sp = (length + 15) / 16 * 16;
            dp = (dim + 15) / 16 * 16;
            total = batches * heads * length * dim;
            cores = td.cores;
            causal = td.causal;
            hasMask = td.hasMask;
            scale = td.scale;
            qi.SetGlobalBuffer((__gm__ T *)qq, total);
            ki.SetGlobalBuffer((__gm__ T *)kk, total);
            vi.SetGlobalBuffer((__gm__ T *)vv, total);
            output.SetGlobalBuffer((__gm__ T *)oo, total);
            if (hasMask)
                mask.SetGlobalBuffer((__gm__ T *)mm, batches * length * length);
            uint64_t chunk = 3 * sp * dp + 16 * sp + 16 * dp;
            auto base = (__gm__ float *)ws + uint64_t(GetBlockIdx()) * chunk;
            q.SetGlobalBuffer(base, sp * dp);
            k.SetGlobalBuffer(base + sp * dp, sp * dp);
            v.SetGlobalBuffer(base + 2 * sp * dp, sp * dp);
            scores.SetGlobalBuffer(base + 3 * sp * dp, 16 * sp);
            result.SetGlobalBuffer(base + 3 * sp * dp + 16 * sp, 16 * dp);
            pipe->InitBuffer(work, 65536);
            row = work.Get<float>();
            temp = row[4096];
            small = row[8192];
            raw = work.Get<T>()[49152 / sizeof(T)];
            first.SetHF32(false);
            second.SetHF32(false);
            first.SetOrgShape(int32_t(sp), int32_t(sp), int32_t(dp), int32_t(dp), int32_t(sp));
            second.SetOrgShape(16, int32_t(dp), int32_t(sp), int32_t(sp), int32_t(dp));
        }

        __aicore__ inline void Run() {
            for (uint64_t head = GetBlockIdx(); head < batches * heads; head += cores) {
                Convert(qi, q, head);
                Convert(ki, k, head);
                Convert(vi, v, head);
                for (uint64_t start = 0; start < length; start += 16) {
                    uint32_t count = uint32_t(length - start < 16 ? length - start : 16);
                    first.SetTail(int32_t(count), int32_t(sp), int32_t(dp));
                    first.SetTensorA(q[start * dp]);
                    first.SetTensorB(k, true);
                    first.template IterateAll<true>(scores);
                    first.End();
                    for (uint32_t r = 0; r < count; ++r) {
                        DataCopy(row, scores[uint64_t(r) * sp], uint32_t(sp));
                        PipeBarrier<PIPE_ALL>();
                        Muls(row, row, scale, uint32_t(sp));
                        PipeBarrier<PIPE_ALL>();
                        if (hasMask) {
                            if constexpr (sizeof(T) == 2) {
                                DataCopyPad(
                                    raw, mask[((head / heads) * length + start + r) * length],
                                    DataCopyExtParams{1, uint32_t(length * 2), 0, 0, 0},
                                    DataCopyPadExtParams<T>{true, 0, uint8_t((16 - length % 16) % 16), 0});
                                PipeBarrier<PIPE_ALL>();
                                Cast(temp, raw, RoundMode::CAST_NONE, uint32_t(sp));
                                PipeBarrier<PIPE_ALL>();
                            } else {
                                DataCopyPad(
                                    temp, mask[((head / heads) * length + start + r) * length],
                                    DataCopyExtParams{1, uint32_t(length * 4), 0, 0, 0},
                                    DataCopyPadExtParams<float>{true, 0, uint8_t((8 - length % 8) % 8), 0});
                                PipeBarrier<PIPE_ALL>();
                            }
                        }
                        for (uint32_t j = 0; j < uint32_t(sp); ++j) {
                            float z = row.GetValue(j);
                            if (j >= length)
                                z = -3.402823466e38f;
                            else {
                                if (causal && j > start + r)
                                    z = z - 1.0e4f;
                                if (hasMask)
                                    z = z + temp.GetValue(j);
                            }
                            row.SetValue(j, z);
                        }
                        auto sv = pipe->FetchEventID(HardEvent::S_V);
                        SetFlag<HardEvent::S_V>(sv);
                        WaitFlag<HardEvent::S_V>(sv);
                        ReduceMax(small, row, temp, uint32_t(sp));
                        PipeBarrier<PIPE_ALL>();
                        float maximum = small.GetValue(0);
                        Adds(row, row, -maximum, uint32_t(sp));
                        PipeBarrier<PIPE_V>();
                        Exp(row, row, uint32_t(sp));
                        PipeBarrier<PIPE_V>();
                        ReduceSum(small, row, temp, uint32_t(sp));
                        PipeBarrier<PIPE_ALL>();
                        float sum = small.GetValue(0);
                        Muls(row, row, 1.0f / sum, uint32_t(sp));
                        VectorReady();
                        DataCopy(scores[uint64_t(r) * sp], row, uint32_t(sp));
                        PipeBarrier<PIPE_ALL>();
                    }
                    second.SetTail(int32_t(count), int32_t(dp), int32_t(sp));
                    second.SetTensorA(scores);
                    second.SetTensorB(v);
                    second.template IterateAll<true>(result);
                    second.End();
                    for (uint32_t r = 0; r < count; ++r) {
                        DataCopy(row, result[uint64_t(r) * dp], uint32_t(dp));
                        PipeBarrier<PIPE_ALL>();
                        uint64_t offset = (head * length + start + r) * dim;
                        if constexpr (sizeof(T) == 2) {
                            Cast(raw, row, RoundMode::CAST_RINT, uint32_t(dp));
                            VectorReady();
                            DataCopyPad(output[offset], raw,
                                        DataCopyExtParams{1, uint32_t(dim * 2), 0, 0, 0});
                        } else {
                            VectorReady();
                            DataCopyPad(output[offset], row,
                                        DataCopyExtParams{1, uint32_t(dim * 4), 0, 0, 0});
                        }
                        PipeBarrier<PIPE_ALL>();
                    }
                }
            }
        }
    };
}

#include "kernel_operator.h"

using namespace AscendC;
namespace DirectAttention {
    template <HardEvent E> __aicore__ inline void Sync() {
        SetFlag<E>(0);
        WaitFlag<E>(0);
    }

    __aicore__ inline void LoadA(LocalTensor<float> dst, LocalTensor<float> src, uint32_t m, uint32_t k) {
        LoadData2DParams x;
        x.repeatTimes = m / 16;
        x.srcStride = 1;
        x.dstGap = k / 8 - 1;
        x.ifTranspose = false;
        for (uint32_t j = 0; j < k / 8; ++j)
            LoadData(dst[j * 128], src[j * m * 8], x);
    }

    __aicore__ inline void LoadB(LocalTensor<float> dst, LocalTensor<float> src, uint32_t k, uint32_t n) {
        LoadData2dTransposeParams x;
        x.repeatTimes = n / 16;
        x.srcStride = 1;
        x.dstGap = 0;
        x.dstFracGap = n / 16 - 1;
        for (uint32_t i = 0; i < k / 16; ++i)
            LoadDataWithTranspose(dst[i * n * 16], src[i * n * 16], x);
    }

    template <bool Duo = false, uint32_t S = 0, uint32_t D = 0, uint32_t M = 0, int32_t Mask = -1,
              int32_t Causal = -1>
    class Kernel {
      public:
        __aicore__ inline void Run(GM_ADDR qq, GM_ADDR kk, GM_ADDR vv, GM_ADDR mm, GM_ADDR oo,
                                   GM_ADDR workspace, GM_ADDR tiling) {
            if ASCEND_IS_AIC {
                ICachePreLoad(1);
            } else {
                ICachePreLoad(2);
            }
            auto t = (__gm__ FlashAttentionMeta *)tiling;
            bool masked = Mask >= 0 ? bool(Mask) : bool(t->hasMask);
            bool causal = Causal >= 0 ? bool(Causal) : bool(t->causal);
            constexpr bool fixed = M == 64 && !Duo;
            uint32_t s = S ? S : t->length;
            uint32_t d = D ? D : t->dim;
            uint32_t m = M ? M : (s <= 64 ? (Duo ? 64 : 32) : 128);
            uint32_t tiles = s / m;
            uint32_t cores = t->cores;
            uint32_t heads = t->heads;
            uint32_t tasks = t->batches * heads * tiles;
            uint32_t bid = GetBlockIdx();
            if ASCEND_IS_AIV {
                if constexpr (Duo)
                    bid /= 2;
            }
            GlobalTensor<float> q, k, v;
            GlobalTensor<float> mask, out, ws;
            q.SetGlobalBuffer((__gm__ float *)qq);
            k.SetGlobalBuffer((__gm__ float *)kk);
            v.SetGlobalBuffer((__gm__ float *)vv);
            mask.SetGlobalBuffer((__gm__ float *)mm);
            out.SetGlobalBuffer((__gm__ float *)oo);
            ws.SetGlobalBuffer(
                (__gm__ float *)((reinterpret_cast<uint64_t>(workspace) + 511) & ~uint64_t(511)) +
                bid * 32768);
            InitSocState();
            if ASCEND_IS_AIC {
                SetHF32Mode(false);
                SetMMRowMajor();
                LocalTensor<float> al1(TPosition::A1, 0, 16384);
                LocalTensor<float> bl1(TPosition::B1, 65536, 16384);
                LocalTensor<float> vl1(TPosition::B1, 131072, 16384);
                LocalTensor<float> a(TPosition::A2, 0, 16384);
                LocalTensor<float> b(TPosition::B2, 0, 16384);
                LocalTensor<float> c(TPosition::CO1, 0, 32768);
                for (uint32_t task = bid; task < tasks; task += cores) {
                    uint32_t h = task / tiles;
                    uint32_t start = task % tiles * m;
                    Nd2NzParams pa;
                    pa.ndNum = 1;
                    pa.nValue = m;
                    pa.dValue = d;
                    pa.srcDValue = d;
                    pa.dstNzC0Stride = m;
                    pa.dstNzNStride = 1;
                    Nd2NzParams pb = pa;
                    pb.nValue = s;
                    pb.dstNzC0Stride = s;
                    if constexpr (M != 64 || Duo) {
                        pa.ndNum = m / 16;
                        pa.nValue = 16;
                        pa.srcNdMatrixStride = 16 * d;
                        pa.dstNzC0Stride = 16;
                        pa.dstNzMatrixStride = 16 * d;
                    }
                    DataCopy(al1, q[(h * s + start) * d], pa);
                    DataCopy(bl1, k[h * s * d], pb);
                    Nd2NzParams pv;
                    pv.ndNum = s / 16;
                    pv.nValue = 16;
                    pv.dValue = d;
                    pv.srcDValue = d;
                    pv.srcNdMatrixStride = 16 * d;
                    pv.dstNzC0Stride = 16;
                    pv.dstNzNStride = 1;
                    pv.dstNzMatrixStride = 16 * d;
                    Sync<HardEvent::MTE2_MTE1>();
                    LoadData2DParams qa;
                    qa.repeatTimes = m * d / 128;
                    qa.srcStride = 1;
                    if constexpr (M == 64 && !Duo)
                        LoadA(a, al1, m, d);
                    else
                        LoadData(a, al1, qa);
                    LoadData2DParams lb;
                    lb.repeatTimes = s * d / 128;
                    lb.srcStride = 1;
                    lb.dstGap = 0;
                    LoadData(b, bl1, lb);
                    Sync<HardEvent::MTE1_M>();
                    MmadParams mp;
                    mp.m = m;
                    mp.n = s;
                    mp.k = d;
                    mp.cmatrixInitVal = true;
                    mp.unitFlag = 3;
                    Mmad(c, a, b, mp);
                    DataCopy(vl1, v[h * s * d], pv);
                    FixpipeParamsV220 fp;
                    fp.nSize = s;
                    fp.mSize = m;
                    fp.srcStride = m;
                    fp.dstStride = s;
                    fp.ndNum = 1;
                    fp.unitFlag = 3;
                    Fixpipe<float, float, CFG_ROW_MAJOR>(ws, c, fp);
                    CrossCoreSetFlag<2, PIPE_FIX>(0);
                    Sync<HardEvent::MTE2_MTE1>();
                    LoadB(b[8192], vl1, s, d);
                    CrossCoreWaitFlag(1);
                    pa.dValue = s;
                    pa.srcDValue = s;
                    pa.srcNdMatrixStride = 16 * s;
                    pa.dstNzMatrixStride = 16 * s;
                    DataCopy(al1, ws, pa);
                    Sync<HardEvent::MTE2_MTE1>();
                    qa.repeatTimes = m * s / 128;
                    if constexpr (M == 64 && !Duo)
                        LoadA(a, al1, m, s);
                    else
                        LoadData(a, al1, qa);
                    Sync<HardEvent::MTE1_M>();
                    mp.n = d;
                    mp.k = s;
                    Mmad(c, a, b[8192], mp);
                    fp.nSize = d;
                    fp.dstStride = d;
                    Fixpipe<float, float, CFG_ROW_MAJOR>(out[(h * s + start) * d], c, fp);
                    if (task + cores < tasks) {
                        Sync<HardEvent::FIX_M>();
                        Sync<HardEvent::M_MTE1>();
                        Sync<HardEvent::MTE1_MTE2>();
                    }
                }
            } else {
                uint32_t rbase = Duo ? GetSubBlockIdx() * (m / 2) : 0;
                if constexpr (Duo)
                    m /= 2;
                LocalTensor<float> x(TPosition::VECCALC, 0, 16384);
                LocalTensor<float> tmp(TPosition::VECCALC, 65536, 16384);
                LocalTensor<float> sum(TPosition::VECCALC, 131072, 256);
                LocalTensor<float> br(TPosition::VECCALC, 132096, 1024);
                for (uint32_t task = bid; task < tasks; task += cores) {
                    uint32_t h = task / tiles;
                    uint32_t start = task % tiles * (Duo ? m * 2 : m);
                    if (masked)
                        DataCopy(tmp, mask[((h / heads) * s + start + rbase) * s], m * s);
                    CrossCoreWaitFlag(0);
                    DataCopy(x, ws[rbase * s], m * s);
                    Sync<HardEvent::MTE2_V>();
                    if constexpr (fixed) {
                        SetMaskNorm();
                        ResetMask();
                        Muls<float, false>(x, x, float(t->scale), uint64_t(64), 64, {1, 1, 8, 8});
                    } else
                        Muls(x, x, float(t->scale), m * s);
                    PipeBarrier<PIPE_V>();
                    if (masked) {
                        if constexpr (fixed) {
                            Add<float, false>(x, x, tmp, uint64_t(64), 64, {1, 1, 1, 8, 8, 8});
                            PipeBarrier<PIPE_V>();
                            Maxs<float, false>(x, x, -3.402823466e38f, uint64_t(64), 64, {1, 1, 8, 8});
                        } else {
                            Add(x, x, tmp, m * s);
                            PipeBarrier<PIPE_V>();
                            Maxs(x, x, -3.402823466e38f, m * s);
                        }
                        PipeBarrier<PIPE_V>();
                    }
                    if (causal) {
                        for (uint32_t r = 0; r < m; ++r) {
                            uint32_t valid = start + rbase + r + 1;
                            for (uint32_t col = 0; col < s; col += 64) {
                                uint32_t keep = valid > col ? valid - col : 0;
                                if (keep < 64) {
                                    uint64_t bits[2] = {~uint64_t(0) << keep, 0};
                                    Duplicate(x[r * s + col], -3.402823466e38f, bits, 1, 1, 8);
                                }
                            }
                        }
                        PipeBarrier<PIPE_V>();
                        if constexpr (fixed)
                            ResetMask();
                    }
                    if (s > 64) {
                        Max(tmp, x, x[64], uint64_t(64), m,
                            {1, 1, 1, uint8_t(s / 8), uint8_t(s / 8), uint8_t(s / 8)});
                        PipeBarrier<PIPE_V>();
                    }
                    BlockReduceMax<float, !fixed>(br, s > 64 ? tmp : x, m, 64, 1, 1, s / 8);
                    PipeBarrier<PIPE_V>();
                    BlockReduceMax<float, !fixed>(sum, br, m / 8, 64, 1, 1, 8);
                    PipeBarrier<PIPE_V>();
                    Brcb(br, sum, m / 8, {1, 8});
                    PipeBarrier<PIPE_V>();
                    for (uint32_t col = 0; col < s; col += 64)
                        Sub<float, !fixed>(x[col], x[col], br, uint64_t(64), m,
                                           {1, 1, 0, uint8_t(s / 8), uint8_t(s / 8), 1});
                    PipeBarrier<PIPE_V>();
                    if constexpr (fixed)
                        Exp<float, false>(x, x, uint64_t(64), 64, {1, 1, 8, 8});
                    else
                        Exp(x, x, m * s);
                    PipeBarrier<PIPE_V>();
                    if (s > 64) {
                        Add(tmp, x, x[64], uint64_t(64), m,
                            {1, 1, 1, uint8_t(s / 8), uint8_t(s / 8), uint8_t(s / 8)});
                        PipeBarrier<PIPE_V>();
                    }
                    BlockReduceSum<float, !fixed>(br, s > 64 ? tmp : x, m, 64, 1, 1, s / 8);
                    PipeBarrier<PIPE_V>();
                    BlockReduceSum<float, !fixed>(sum, br, m / 8, 64, 1, 1, 8);
                    if constexpr (fixed)
                        Duplicate<float, false>(sum[128], 1.0f, uint64_t(64), 1, 1, 8);
                    else
                        Duplicate(sum[128], 1.0f, m);
                    PipeBarrier<PIPE_V>();
                    if constexpr (fixed)
                        Div<float, false>(sum, sum[128], sum, uint64_t(64), 1, {1, 1, 1, 8, 8, 8});
                    else
                        Div(sum, sum[128], sum, m);
                    PipeBarrier<PIPE_V>();
                    Brcb(br, sum, m / 8, {1, 8});
                    PipeBarrier<PIPE_V>();
                    for (uint32_t col = 0; col < s; col += 64)
                        Mul<float, !fixed>(x[col], x[col], br, uint64_t(64), m,
                                           {1, 1, 0, uint8_t(s / 8), uint8_t(s / 8), 1});
                    Sync<HardEvent::V_MTE3>();
                    DataCopy(ws[rbase * s], x, m * s);
                    CrossCoreSetFlag<2, PIPE_MTE3>(1);
                    Sync<HardEvent::MTE3_V>();
                    Sync<HardEvent::MTE3_MTE2>();
                }
            }
        }
    };
}

#include "lib/softmax/softmaxflashv2.h"

namespace LongHalfAttention {
    using DirectAttention::Sync;
    constexpr IsResetLoad3dConfig sharedLoadConfig{false, false};
    __aicore__ inline void LoadA(LocalTensor<half> dst, LocalTensor<half> src, uint32_t m, uint32_t k) {
        LoadData2DParams p;
        p.repeatTimes = m * k / 256;
        p.srcStride = 1;
        LoadData(dst, src, p);
    }

    __aicore__ inline uint32_t Task(uint32_t i, uint32_t bid, uint32_t heads, uint32_t cores, uint32_t tiles,
                                    uint32_t first, bool balance) {
        if (!balance) {
            uint32_t t = first + i;
            uint32_t q = t % tiles;
            return t - q + (q % 2 ? tiles - 1 - q / 2 : q / 2);
        }
        uint32_t groups = heads / cores;
        uint32_t tail = heads % cores;
        uint32_t group = bid / tail;
        uint32_t r = bid % tail;
        uint32_t base = groups * tiles;
        uint32_t count = base - (bid < tail * 2 ? 1 : 0);
        uint32_t total = base + (group == 0 && tiles == 6 ? 1
                                 : group == 2             ? 1
                                 : group == 3             ? 2
                                 : group == 4             ? (tiles == 6 ? 2 : 1)
                                                          : 0);
        i += count;
        if (i >= total)
            i -= total;
        if (i < count) {
            i = count - 1 - i;
            uint32_t skip = bid < tail ? 1 : 0;
            return bid * base + i + (bid < tail * 2 && i >= skip ? 1 : 0);
        }
        uint32_t extra = i - count;
        if (group < 4 && extra == 0)
            return (cores * groups + r) * tiles + tiles - group - 1;
        if (group == 0)
            return (cores * groups + r) * tiles;
        if (group == 3)
            return ((tail + r) * groups) * tiles;
        if (group == 4) {
            if (tiles == 6 && extra == 0)
                return (cores * groups + r) * tiles + 1;
            return (r * groups) * tiles + 1;
        }
        return 0;
    }

    template <uint32_t S, uint32_t D, bool CausalOnly = false> class Kernel {
        __aicore__ inline void EnsureKey(LocalTensor<half> kl, GlobalTensor<half> k, uint32_t head,
                                         uint32_t first, uint32_t end, uint32_t &valid) {
            Nd2NzParams p;
            p.nValue = 128;
            p.dValue = D;
            p.srcDValue = D;
            p.srcNdMatrixStride = 128 * D;
            p.dstNzC0Stride = 128;
            p.dstNzNStride = 1;
            p.dstNzMatrixStride = 128 * D;
            while (first < end) {
                if (valid & (uint32_t(1) << first)) {
                    ++first;
                    continue;
                }
                uint32_t stop = first + 1;
                while (stop < end && !(valid & (uint32_t(1) << stop)))
                    ++stop;
                p.ndNum = stop - first;
                DataCopy(kl[first * 128 * D], k[head * S * D + first * 128 * D], p);
                valid |= ((uint32_t(1) << (stop - first)) - 1) << first;
                first = stop;
            }
        }

      public:
        __aicore__ inline void Run(GM_ADDR qq, GM_ADDR kk, GM_ADDR vv, GM_ADDR mm, GM_ADDR oo,
                                   GM_ADDR workspace, GM_ADDR tiling) {
            auto t = (__gm__ FlashAttentionTilingData *)tiling;
            const bool causal = CausalOnly ? true : bool(t->causal);
            const bool hasMask = CausalOnly ? false : bool(t->hasMask);
            constexpr uint32_t m = 128;
            constexpr uint32_t n = 128;
            constexpr uint32_t tiles = S / m;
            uint32_t bid = GetBlockIdx();
            if ASCEND_IS_AIV {
                bid /= 2;
            }
            uint32_t tasks = t->batches * t->heads * tiles;
            uint32_t cores = t->cores;
            uint32_t pairs = tasks / 2;
            uint32_t extra = pairs % cores;
            uint32_t rounds = (pairs / cores + (bid < extra ? 1 : 0)) * 2;
            uint32_t first = (bid * (pairs / cores) + (bid < extra ? bid : extra)) * 2;
            uint32_t hs = t->batches * t->heads;
            uint32_t tail = hs % cores;
            bool balance = causal && !hasMask && hs >= cores && tail > 0 && tail * 5 <= cores;
            if (balance) {
                uint32_t group = bid / tail;
                rounds = hs / cores * tiles + (group == 0 && tiles == 6 ? 1
                                               : group == 2             ? 1
                                               : group == 3             ? 2
                                               : group == 4             ? (tiles == 6 ? 2 : 1)
                                                                        : 0);
            }
            GlobalTensor<half> q, k, v;
            GlobalTensor<half> mask, out, ph;
            GlobalTensor<half> pl;
            GlobalTensor<float> ws;
            q.SetGlobalBuffer((__gm__ half *)qq);
            k.SetGlobalBuffer((__gm__ half *)kk);
            v.SetGlobalBuffer((__gm__ half *)vv);
            mask.SetGlobalBuffer((__gm__ half *)mm);
            out.SetGlobalBuffer((__gm__ half *)oo);
            auto ptr = (__gm__ float *)workspace + bid * 1048704;
            ws.SetGlobalBuffer(ptr);
            ph.SetGlobalBuffer((__gm__ half *)(ptr + 524288));
            pl.SetGlobalBuffer((__gm__ half *)(ptr + 786432));
            q.SetL2CacheHint(CacheMode::CACHE_MODE_NORMAL);
            out.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            InitSocState();
            if ASCEND_IS_AIC {
                SetAtomicNone();
                SetMaskNorm();
                SetLoadDataBoundary(uint64_t(0));
                SetLoadDataPaddingValue(uint64_t(0));
                SetHF32Mode(false);
                SetMMRowMajor();
                uint8_t noPadding[4] = {0, 0, 0, 0};
                SetFmatrix(1, m, noPadding, FmatrixMode::FMATRIX_LEFT);
                SetLoadDataRepeat({0, 1, 0});
                LocalTensor<half> kl(TPosition::B1, 0, 196608);
                LocalTensor<half> vl(TPosition::B1, D <= 128 ? 196608 : 458752, D <= 128 ? 98304 : 32768);
                LocalTensor<half> ql(TPosition::A1, 393216, 32768);
                LocalTensor<half> pr(TPosition::A1, 0, 262144);
                LocalTensor<half> a(TPosition::A2, 0, 32768);
                LocalTensor<half> b(TPosition::B2, 0, 32768);
                LocalTensor<float> c(TPosition::CO1, 0, 32768);
                uint32_t previous = ~uint32_t(0);
                uint32_t vhead = ~uint32_t(0);
                uint32_t vprefix = 0;
                uint32_t kValidMask = 0;
                bool qPrefetched = false;
                for (uint32_t step = 0; step <= rounds + 2; ++step) {
                    if (step < rounds) {
                        uint32_t task = Task(step, bid, hs, cores, tiles, first, balance);
                        uint32_t h = task / tiles;
                        uint32_t start = task % tiles * m;
                        uint32_t slot = step % 4;
                        uint32_t u = causal && !hasMask ? (start + m + n - 1) / n * n : S;
                        Nd2NzParams pk;
                        pk.ndNum = S / n;
                        pk.nValue = n;
                        pk.dValue = D;
                        pk.srcDValue = D;
                        pk.srcNdMatrixStride = n * D;
                        pk.dstNzC0Stride = n;
                        pk.dstNzNStride = 1;
                        pk.dstNzMatrixStride = n * D;
                        if (h != previous) {
                            previous = h;
                            kValidMask = 0;
                        }
                        EnsureKey(kl, k, h, 0, u / n, kValidMask);
                        auto pq = pk;
                        pq.ndNum = m / 16;
                        pq.nValue = 16;
                        pq.srcNdMatrixStride = 16 * D;
                        pq.dstNzC0Stride = 16;
                        pq.dstNzMatrixStride = 16 * D;
                        if (!qPrefetched)
                            DataCopy(ql, q[(h * S + start) * D], pq);
                        qPrefetched = false;
                        Sync<HardEvent::MTE2_MTE1>();
                        LoadA(a, ql, m, D);
                        LoadData2DParams lb;
                        lb.repeatTimes = n * D / 256;
                        lb.srcStride = 1;
                        MmadParams mp;
                        mp.m = m;
                        mp.n = n;
                        mp.k = D;
                        mp.cmatrixInitVal = true;
                        mp.unitFlag = 3;
                        FixpipeParamsV220 fp;
                        fp.nSize = n;
                        fp.mSize = m;
                        fp.srcStride = m;
                        fp.dstStride = u;
                        fp.ndNum = 1;
                        fp.unitFlag = 3;
                        for (uint32_t col = 0; col <= u; col += n) {
                            if (col < u) {
                                uint32_t bank = col / n % 2;
                                if (col >= 2 * n) {
                                    if (bank == 0)
                                        WaitFlag<HardEvent::M_MTE1>(2);
                                    else
                                        WaitFlag<HardEvent::M_MTE1>(3);
                                }
                                LoadData(b[bank * n * D], kl[col * D], lb);
                                if (bank == 0)
                                    SetFlag<HardEvent::MTE1_M>(2);
                                else
                                    SetFlag<HardEvent::MTE1_M>(3);
                            }
                            if (col) {
                                uint32_t old = (col / n - 1) % 2;
                                if (old == 0)
                                    WaitFlag<HardEvent::MTE1_M>(2);
                                else
                                    WaitFlag<HardEvent::MTE1_M>(3);
                                Mmad(c[old * m * n], a, b[old * n * D], mp);
                                Fixpipe<float, float, CFG_ROW_MAJOR>(ws[slot * m * S + col - n],
                                                                     c[old * m * n], fp);
                                if (old == 0)
                                    SetFlag<HardEvent::M_MTE1>(2);
                                else
                                    SetFlag<HardEvent::M_MTE1>(3);
                            }
                        }
                        WaitFlag<HardEvent::M_MTE1>(2);
                        if (u >= 2 * n)
                            WaitFlag<HardEvent::M_MTE1>(3);
                        CrossCoreSetFlag<2, PIPE_FIX>(slot * 2);
                        Sync<HardEvent::MTE1_MTE2>();
                    }
                    if (step < 3)
                        continue;
                    uint32_t task = Task(step - 3, bid, hs, cores, tiles, first, balance);
                    uint32_t h = task / tiles;
                    uint32_t start = task % tiles * m;
                    uint32_t slot = (step - 3) % 4;
                    uint32_t u = causal && !hasMask ? (start + m + n - 1) / n * n : S;
                    Nd2NzParams pv;
                    pv.ndNum = 1;
                    pv.nValue = D <= 128 ? S : n;
                    pv.dValue = D;
                    pv.srcDValue = D;
                    pv.dstNzC0Stride = D <= 128 ? S : n;
                    pv.dstNzNStride = 1;
                    if constexpr (D <= 128) {
                        if (vhead != h) {
                            vprefix = 0;
                            vhead = h;
                        }
                        if (u > vprefix) {
                            auto part = pv;
                            part.nValue = u - vprefix;
                            DataCopy(vl[vprefix * 16], v[h * S * D + vprefix * D], part);
                            vprefix = u;
                        }
                    }
                    uint32_t nextHead = previous;
                    uint32_t nextBlocks = 0;
                    if (step + 1 < rounds) {
                        uint32_t nt = Task(step + 1, bid, hs, cores, tiles, first, balance);
                        nextHead = nt / tiles;
                        nextBlocks = causal && !hasMask ? nt % tiles + 1 : S / n;
                        if (nextHead != previous) {
                            previous = nextHead;
                            kValidMask = 0;
                        }
                        EnsureKey(kl, k, nextHead, 4, nextBlocks, kValidMask);
                        if (u == 128) {
                            EnsureKey(kl, k, nextHead, 1, nextBlocks < 2 ? nextBlocks : 2, kValidMask);
                            EnsureKey(kl, k, nextHead, 3, nextBlocks < 4 ? nextBlocks : 4, kValidMask);
                        }
                    }
                    CrossCoreWaitFlag(slot * 2 + 1);
                    constexpr uint32_t pn = 64;
                    constexpr uint32_t macro = 256;
                    Nd2NzParams pp;
                    pp.ndNum = 1;
                    pp.nValue = m;
                    pp.srcDValue = u;
                    pp.dstNzC0Stride = m;
                    pp.dstNzNStride = 1;
                    for (uint32_t phase = 0; phase < u / pn + 2; ++phase) {
                        if (phase < u / pn && phase % 4 == 0) {
                            uint32_t coarse = phase / 4;
                            uint32_t bank = coarse % 2;
                            uint32_t col = coarse * macro;
                            uint32_t width = u - col < macro ? u - col : macro;
                            uint32_t base = bank ? 196608 : 0;
                            pp.dValue = width;
                            if (coarse >= 2) {
                                if (bank == 0)
                                    WaitFlag<HardEvent::MTE1_MTE2>(2);
                                else
                                    WaitFlag<HardEvent::MTE1_MTE2>(3);
                            }
                            DataCopy(pr[base], ph[slot * m * S + col], pp);
                            DataCopy(pr[base + m * macro], pl[slot * m * S + col], pp);
                            if (bank == 0)
                                kValidMask &= width == macro ? ~uint32_t(15) : ~uint32_t(5);
                            if (bank == 0)
                                SetFlag<HardEvent::MTE2_MTE1>(2);
                            else
                                SetFlag<HardEvent::MTE2_MTE1>(3);
                            if (u <= macro && step + 1 < rounds) {
                                uint32_t nt = Task(step + 1, bid, hs, cores, tiles, first, balance);
                                uint32_t nh = nt / tiles;
                                uint32_t ns = nt % tiles * m;
                                Nd2NzParams nq;
                                nq.ndNum = m / 16;
                                nq.nValue = 16;
                                nq.dValue = D;
                                nq.srcDValue = D;
                                nq.srcNdMatrixStride = 16 * D;
                                nq.dstNzC0Stride = 16;
                                nq.dstNzNStride = 1;
                                nq.dstNzMatrixStride = 16 * D;
                                DataCopy(ql, q[(nh * S + ns) * D], nq);
                                qPrefetched = true;
                            }
                        }
                        if (phase >= 1 && phase - 1 < u / pn) {
                            uint32_t index = phase - 1;
                            uint32_t bank = index % 2;
                            uint32_t coarse = index / 4;
                            uint32_t coarseBank = coarse % 2;
                            uint32_t col = index * pn;
                            uint32_t width = u - coarse * macro < macro ? u - coarse * macro : macro;
                            uint32_t base = coarseBank ? 196608 : 0;
                            if (index % 4 == 0) {
                                if (coarseBank == 0)
                                    WaitFlag<HardEvent::MTE2_MTE1>(2);
                                else
                                    WaitFlag<HardEvent::MTE2_MTE1>(3);
                            }
                            if (index >= 2) {
                                if (bank == 0)
                                    WaitFlag<HardEvent::M_MTE1>(4);
                                else
                                    WaitFlag<HardEvent::M_MTE1>(5);
                            }
                            LoadData3DParamsV2<half> la;
                            la.l1H = 1;
                            la.l1W = m;
                            la.channelSize = width;
                            la.kExtension = pn;
                            la.mExtension = m;
                            la.kStartPt = (index % 4) * pn;
                            LoadData<half, sharedLoadConfig>(a[bank * 2 * m * pn], pr[base], la);
                            LoadData<half, sharedLoadConfig>(a[bank * 2 * m * pn + m * pn],
                                                             pr[base + m * macro], la);
                            if (index % 4 == 3 || col + pn == u) {
                                if (coarseBank == 0)
                                    SetFlag<HardEvent::MTE1_MTE2>(2);
                                else
                                    SetFlag<HardEvent::MTE1_MTE2>(3);
                            }
                            LoadData2DParams lb;
                            lb.repeatTimes = pn / 16;
                            lb.srcStride = 1;
                            lb.dstGap = D / 16 - 1;
                            lb.ifTranspose = true;
                            for (uint32_t j = 0; j < D / 16; ++j)
                                LoadData(b[bank * pn * D + j * 256], vl[j * S * 16 + col * 16], lb);
                            if (bank == 0)
                                SetFlag<HardEvent::MTE1_M>(4);
                            else
                                SetFlag<HardEvent::MTE1_M>(5);
                            if (step + 1 < rounds) {
                                if (index == (u > 2 * macro ? 9 : 1)) {
                                    Sync<HardEvent::MTE1_MTE2>();
                                    EnsureKey(kl, k, nextHead, 0, nextBlocks < 1 ? nextBlocks : 1,
                                              kValidMask);
                                    EnsureKey(kl, k, nextHead, 2, nextBlocks < 3 ? nextBlocks : 3,
                                              kValidMask);
                                }
                                if (u > 128 && index == (u == 3 * macro ? 11 : 3)) {
                                    Sync<HardEvent::MTE1_MTE2>();
                                    EnsureKey(kl, k, nextHead, 1, nextBlocks < 2 ? nextBlocks : 2,
                                              kValidMask);
                                    EnsureKey(kl, k, nextHead, 3, nextBlocks < 4 ? nextBlocks : 4,
                                              kValidMask);
                                }
                            }
                            if (index == 5 && step + 1 < rounds) {
                                Sync<HardEvent::MTE1_MTE2>();
                                uint32_t nt = Task(step + 1, bid, hs, cores, tiles, first, balance);
                                uint32_t nh = nt / tiles;
                                uint32_t ns = nt % tiles * m;
                                Nd2NzParams nq;
                                nq.ndNum = m / 16;
                                nq.nValue = 16;
                                nq.dValue = D;
                                nq.srcDValue = D;
                                nq.srcNdMatrixStride = 16 * D;
                                nq.dstNzC0Stride = 16;
                                nq.dstNzNStride = 1;
                                nq.dstNzMatrixStride = 16 * D;
                                DataCopy(ql, q[(nh * S + ns) * D], nq);
                                qPrefetched = true;
                            }
                        }
                        if (phase >= 2) {
                            uint32_t index = phase - 2;
                            uint32_t bank = index % 2;
                            uint32_t col = index * pn;
                            if (bank == 0)
                                WaitFlag<HardEvent::MTE1_M>(4);
                            else
                                WaitFlag<HardEvent::MTE1_M>(5);
                            MmadParams mp;
                            mp.m = m;
                            mp.n = D;
                            mp.k = pn;
                            for (uint32_t part = 0; part < 2; ++part) {
                                mp.cmatrixInitVal = col == 0 && part == 0;
                                mp.unitFlag = col + pn == u && part == 1 ? 3 : 2;
                                Mmad(c, a[bank * 2 * m * pn + part * m * pn], b[bank * pn * D], mp);
                            }
                            if (bank == 0)
                                SetFlag<HardEvent::M_MTE1>(4);
                            else
                                SetFlag<HardEvent::M_MTE1>(5);
                        }
                    }
                    WaitFlag<HardEvent::MTE1_MTE2>(2);
                    if (u > macro)
                        WaitFlag<HardEvent::MTE1_MTE2>(3);
                    FixpipeParamsV220 fp;
                    fp.nSize = D;
                    fp.mSize = m;
                    fp.srcStride = m;
                    fp.dstStride = D;
                    fp.ndNum = 1;
                    fp.quantPre = QuantMode_t::F322F16;
                    fp.unitFlag = 3;
                    Fixpipe<half, float, CFG_ROW_MAJOR>(out[(h * S + start) * D], c, fp);
                    WaitFlag<HardEvent::M_MTE1>(4);
                    WaitFlag<HardEvent::M_MTE1>(5);
                }
                Sync<HardEvent::FIX_M>();
            } else {
                uint32_t rb = GetSubBlockIdx() * (m / 2);
                LocalTensor<float> tmp(TPosition::VECCALC, 147456, 3072);
                LocalTensor<float> sum(TPosition::VECCALC, 159744, 256);
                LocalTensor<float> br(TPosition::VECCALC, 160768, 512);
                LocalTensor<half> raw(TPosition::VECCALC, 98304, 12288);
                LocalTensor<half> res(TPosition::VECCALC, 122880, 12288);
                LocalTensor<half> mb(TPosition::VECCALC, 163840, 12288);
                LocalTensor<float> exponentials(TPosition::VECCALC, 98304, 12288);
                LocalTensor<uint8_t> selected(TPosition::VECCALC, 162816, 1024);
                if (causal) {
                    auto bits = selected.ReinterpretCast<uint32_t>();
                    for (uint32_t r = 0; r < m / 2; ++r)
                        for (uint32_t j = 0; j < 4; ++j) {
                            uint32_t keep = GetSubBlockIdx() * (m / 2) + r + 1;
                            uint32_t z = keep > j * 32 ? keep - j * 32 : 0;
                            bits.SetValue(r * 4 + j, z >= 32 ? ~uint32_t(0) : (uint32_t(1) << z) - 1);
                        }
                    Sync<HardEvent::S_V>();
                }
                for (uint32_t step = 0; step < rounds; ++step) {
                    uint32_t task = Task(step, bid, hs, cores, tiles, first, balance);
                    uint32_t h = task / tiles;
                    uint32_t start = task % tiles * m;
                    uint32_t slot = step % 4;
                    uint32_t u = causal && !hasMask ? (start + m + n - 1) / n * n : S;
                    uint32_t rows = u <= 384 && !hasMask ? 32 : 16;
                    rb = GetSubBlockIdx() * (m / 2);
                    if (hasMask)
                        DataCopy(mb, mask[((h / t->heads) * S + start + rb) * S], rows * S);
                    CrossCoreWaitFlag(slot * 2);
                    LocalTensor<float> initial(TPosition::VECCALC, 0, 12288);
                    DataCopy(initial, ws[slot * m * S + rb * u], rows * u);
                    for (uint32_t group = 0; group < m / 2; group += rows) {
                        rb = GetSubBlockIdx() * (m / 2) + group;
                        LocalTensor<float> x(TPosition::VECCALC, (group / rows % 2) * 49152, 12288);
                        Sync<HardEvent::MTE2_V>();
                        Muls(x, x, float(t->scale), rows * u);
                        PipeBarrier<PIPE_V>();
                        if (causal) {
                            auto triangle = hasMask ? tmp : mb.ReinterpretCast<float>();
                            DataCopy(triangle, x[start],
                                     DataCopyParams{uint16_t(rows), 16, uint16_t((u - 128) / 8), 0});
                            PipeBarrier<PIPE_V>();
                            Select(triangle, selected[group * 16], triangle, -3.402823466e38f,
                                   SELMODE::VSEL_TENSOR_SCALAR_MODE, rows * 128);
                            PipeBarrier<PIPE_V>();
                            DataCopy(x[start], triangle,
                                     DataCopyParams{uint16_t(rows), 16, 0, uint16_t((u - 128) / 8)});
                            for (uint32_t col = start + 128; col < u; col += 64)
                                Duplicate(x[col], -3.402823466e38f, uint64_t(64), rows, 1, u / 8);
                            PipeBarrier<PIPE_V>();
                        }
                        if (hasMask) {
                            for (uint32_t r = 0; r < rows; r += 4) {
                                Cast(tmp, mb[r * S], RoundMode::CAST_NONE, 4 * S);
                                PipeBarrier<PIPE_V>();
                                Add(x[r * u], x[r * u], tmp, 4 * S);
                                PipeBarrier<PIPE_V>();
                            }
                            Maxs(x, x, -3.402823466e38f, rows * u);
                            PipeBarrier<PIPE_V>();
                        }
                        if (group + rows < m / 2) {
                            Sync<HardEvent::V_MTE2>();
                            LocalTensor<float> next(TPosition::VECCALC, ((group / rows + 1) % 2) * 49152,
                                                    12288);
                            if (hasMask)
                                DataCopy(mb, mask[((h / t->heads) * S + start + rb + rows) * S], rows * S);
                            DataCopy(next, ws[slot * m * S + (rb + rows) * u], rows * u);
                        }
                        SoftMaxTiling st;
                        st.srcM = rows;
                        st.srcK = u;
                        st.srcSize = rows * u;
                        st.outMaxM = rows;
                        st.outMaxK = 8;
                        st.outMaxSize = rows * 8;
                        st.splitM = rows;
                        st.splitK = u;
                        st.splitSize = rows * u;
                        st.reduceM = rows;
                        st.reduceK = 8;
                        st.reduceSize = rows * 8;
                        st.rangeM = 1;
                        st.tailM = 0;
                        st.tailSplitSize = 0;
                        st.tailReduceSize = 0;
                        SoftmaxFlashV2<float, false, false, true, false>(x, sum, br, x, br, sum, br,
                                                                         tmp.ReinterpretCast<uint8_t>(), st,
                                                                         SoftMaxShapeInfo{rows, u, rows, u});
                        PipeBarrier<PIPE_V>();
                        Duplicate(br, 1.0f, rows * 8);
                        PipeBarrier<PIPE_V>();
                        Div(sum, br, sum, rows * 8);
                        PipeBarrier<PIPE_V>();
                        for (uint32_t col = 0; col < u; col += 64)
                            Mul(x[col], x[col], sum, uint64_t(64), rows,
                                {1, 1, 0, uint8_t(u / 8), uint8_t(u / 8), 1});
                        PipeBarrier<PIPE_V>();
                        if (step || group)
                            WaitFlag<HardEvent::MTE3_V>(4);
                        for (uint32_t off = 0; off < rows * u; off += 12288) {
                            uint32_t count = rows * u - off;
                            if (count > 12288)
                                count = 12288;
                            Cast(raw, x[off], RoundMode::CAST_RINT, count);
                            PipeBarrier<PIPE_V>();
                            Axpy(x[off], raw, half(-1.0f), count);
                            PipeBarrier<PIPE_V>();
                            Cast(res, x[off], RoundMode::CAST_RINT, count);
                            Sync<HardEvent::V_MTE3>();
                            DataCopy(ph[slot * m * S + rb * u + off], raw, count);
                            DataCopy(pl[slot * m * S + rb * u + off], res, count);
                            SetFlag<HardEvent::MTE3_V>(4);
                        }
                        Sync<HardEvent::V_MTE2>();
                    }
                    CrossCoreSetFlag<2, PIPE_MTE3>(slot * 2 + 1);
                }
                if (rounds)
                    WaitFlag<HardEvent::MTE3_V>(4);
            }
        }
    };
}


namespace LongMaskedFallback {
    using DirectAttention::Sync;
    __aicore__ inline void LoadA(LocalTensor<half> dst, LocalTensor<half> src, uint32_t m, uint32_t k) {
        LoadData2DParams p;
        p.repeatTimes = m * k / 256;
        p.srcStride = 1;
        LoadData(dst, src, p);
    }

    __aicore__ inline uint32_t Task(uint32_t i, uint32_t bid, uint32_t heads, uint32_t cores, uint32_t tiles,
                                    uint32_t first, bool balance) {
        if (!balance) {
            uint32_t t = first + i;
            uint32_t q = t % tiles;
            return t - q + (q % 2 ? tiles - 1 - q / 2 : q / 2);
        }
        uint32_t groups = heads / cores;
        uint32_t tail = heads % cores;
        uint32_t group = bid / tail;
        uint32_t r = bid % tail;
        uint32_t base = groups * tiles;
        uint32_t count = base - (bid < tail * 2 ? 1 : 0);
        if (i < count) {
            uint32_t skip = bid < tail ? 1 : 0;
            return bid * base + i + (bid < tail * 2 && i >= skip ? 1 : 0);
        }
        uint32_t extra = i - count;
        if (group < 4 && extra == 0)
            return (cores * groups + r) * tiles + tiles - group - 1;
        if (group == 0)
            return (cores * groups + r) * tiles;
        if (group == 3)
            return ((tail + r) * groups) * tiles;
        if (group == 4) {
            if (tiles == 6 && extra == 0)
                return (cores * groups + r) * tiles + 1;
            return (r * groups) * tiles + 1;
        }
        return 0;
    }

    template <uint32_t S, uint32_t D> class Kernel {
      public:
        __aicore__ inline void Run(GM_ADDR qq, GM_ADDR kk, GM_ADDR vv, GM_ADDR mm, GM_ADDR oo,
                                   GM_ADDR workspace, GM_ADDR tiling) {
            auto t = (__gm__ FlashAttentionTilingData *)tiling;
            constexpr uint32_t m = 128;
            constexpr uint32_t n = 128;
            constexpr uint32_t rows = 32;
            constexpr uint32_t tiles = S / m;
            uint32_t bid = GetBlockIdx();
            if ASCEND_IS_AIV {
                bid /= 2;
            }
            uint32_t tasks = t->batches * t->heads * tiles;
            uint32_t cores = t->cores;
            uint32_t pairs = tasks / 2;
            uint32_t extra = pairs % cores;
            uint32_t rounds = (pairs / cores + (bid < extra ? 1 : 0)) * 2;
            uint32_t first = (bid * (pairs / cores) + (bid < extra ? bid : extra)) * 2;
            uint32_t hs = t->batches * t->heads;
            uint32_t tail = hs % cores;
            bool balance = t->causal && !t->hasMask && hs >= cores && tail > 0 && tail * 5 <= cores;
            if (balance) {
                uint32_t group = bid / tail;
                rounds = hs / cores * tiles + (group == 0 && tiles == 6 ? 1
                                               : group == 2             ? 1
                                               : group == 3             ? 2
                                               : group == 4             ? (tiles == 6 ? 2 : 1)
                                                                        : 0);
            }
            GlobalTensor<half> q, k, v;
            GlobalTensor<half> mask, out, ph;
            GlobalTensor<half> pl;
            GlobalTensor<float> ws;
            q.SetGlobalBuffer((__gm__ half *)qq);
            k.SetGlobalBuffer((__gm__ half *)kk);
            v.SetGlobalBuffer((__gm__ half *)vv);
            mask.SetGlobalBuffer((__gm__ half *)mm);
            out.SetGlobalBuffer((__gm__ half *)oo);
            auto ptr = (__gm__ float *)workspace + bid * 1048704;
            ws.SetGlobalBuffer(ptr);
            ph.SetGlobalBuffer((__gm__ half *)(ptr + 524288));
            pl.SetGlobalBuffer((__gm__ half *)(ptr + 786432));
            InitSocState();
            if ASCEND_IS_AIC {
                SetHF32Mode(false);
                SetMMRowMajor();
                LocalTensor<half> kl(TPosition::B1, 0, 196608);
                LocalTensor<half> vl(TPosition::B1, D <= 128 ? 196608 : 458752, D <= 128 ? 98304 : 32768);
                LocalTensor<half> ql(TPosition::A1, 393216, 32768);
                LocalTensor<half> pr(TPosition::A1, 393216, 32768);
                LocalTensor<half> a(TPosition::A2, 0, 32768);
                LocalTensor<half> b(TPosition::B2, 0, 32768);
                LocalTensor<float> c(TPosition::CO1, 0, 32768);
                uint32_t previous = ~uint32_t(0);
                uint32_t vhead = ~uint32_t(0);
                for (uint32_t step = 0; step <= rounds + 2; ++step) {
                    if (step < rounds) {
                        uint32_t task = Task(step, bid, hs, cores, tiles, first, balance);
                        uint32_t h = task / tiles;
                        uint32_t start = task % tiles * m;
                        uint32_t slot = step % 4;
                        uint32_t u = t->causal && !t->hasMask ? (start + m + n - 1) / n * n : S;
                        Nd2NzParams pk;
                        pk.ndNum = S / n;
                        pk.nValue = n;
                        pk.dValue = D;
                        pk.srcDValue = D;
                        pk.srcNdMatrixStride = n * D;
                        pk.dstNzC0Stride = n;
                        pk.dstNzNStride = 1;
                        pk.dstNzMatrixStride = n * D;
                        if (h != previous) {
                            DataCopy(kl, k[h * S * D], pk);
                            previous = h;
                        }
                        auto pq = pk;
                        pq.ndNum = m / 16;
                        pq.nValue = 16;
                        pq.srcNdMatrixStride = 16 * D;
                        pq.dstNzC0Stride = 16;
                        pq.dstNzMatrixStride = 16 * D;
                        DataCopy(ql, q[(h * S + start) * D], pq);
                        Sync<HardEvent::MTE2_MTE1>();
                        LoadA(a, ql, m, D);
                        LoadData2DParams lb;
                        lb.repeatTimes = n * D / 256;
                        lb.srcStride = 1;
                        MmadParams mp;
                        mp.m = m;
                        mp.n = n;
                        mp.k = D;
                        mp.cmatrixInitVal = true;
                        mp.unitFlag = 3;
                        FixpipeParamsV220 fp;
                        fp.nSize = n;
                        fp.mSize = m;
                        fp.srcStride = m;
                        fp.dstStride = u;
                        fp.ndNum = 1;
                        fp.unitFlag = 3;
                        for (uint32_t col = 0; col < u; col += n) {
                            LoadData(b, kl[col * D], lb);
                            Sync<HardEvent::MTE1_M>();
                            Mmad(c[(col / n % 2) * m * n], a, b, mp);
                            Fixpipe<float, float, CFG_ROW_MAJOR>(ws[slot * m * S + col],
                                                                 c[(col / n % 2) * m * n], fp);
                            Sync<HardEvent::M_MTE1>();
                        }
                        CrossCoreSetFlag<2, PIPE_FIX>(slot * 2);
                        Sync<HardEvent::MTE1_MTE2>();
                    }
                    if (step < 3)
                        continue;
                    uint32_t task = Task(step - 3, bid, hs, cores, tiles, first, balance);
                    uint32_t h = task / tiles;
                    uint32_t start = task % tiles * m;
                    uint32_t slot = (step - 3) % 4;
                    uint32_t u = t->causal && !t->hasMask ? (start + m + n - 1) / n * n : S;
                    Nd2NzParams pv;
                    pv.ndNum = (D <= 128 ? S : n) / 16;
                    pv.nValue = 16;
                    pv.dValue = D;
                    pv.srcDValue = D;
                    pv.srcNdMatrixStride = 16 * D;
                    pv.dstNzC0Stride = 16;
                    pv.dstNzNStride = 1;
                    pv.dstNzMatrixStride = 16 * D;
                    if constexpr (D <= 128) {
                        if (vhead != h) {
                            DataCopy(vl, v[h * S * D], pv);
                            vhead = h;
                        }
                    }
                    CrossCoreWaitFlag(slot * 2 + 1);
                    Nd2NzParams pp;
                    pp.ndNum = m / 16;
                    pp.nValue = 16;
                    pp.dValue = n;
                    pp.srcDValue = u;
                    pp.srcNdMatrixStride = 16 * u;
                    pp.dstNzC0Stride = 16;
                    pp.dstNzNStride = 1;
                    pp.dstNzMatrixStride = 16 * n;
                    for (uint32_t col = 0; col < u; col += n) {
                        DataCopy(pr, ph[slot * m * S + col], pp);
                        DataCopy(pr[m * n], pl[slot * m * S + col], pp);
                        if constexpr (D > 128)
                            DataCopy(vl, v[h * S * D + col * D], pv);
                        Sync<HardEvent::MTE2_MTE1>();
                        if (col)
                            WaitFlag<HardEvent::M_MTE1>(4);
                        LoadA(a, pr, m, n);
                        LoadA(a[m * n], pr[m * n], m, n);
                        LoadData2DParams lb;
                        lb.repeatTimes = n * D / 256;
                        lb.srcStride = 1;
                        lb.ifTranspose = true;
                        LoadData(b, vl[D <= 128 ? col * D : 0], lb);
                        Sync<HardEvent::MTE1_M>();
                        MmadParams mp;
                        mp.m = m;
                        mp.n = D;
                        mp.k = n;
                        for (uint32_t part = 0; part < 2; ++part) {
                            mp.cmatrixInitVal = col == 0 && part == 0;
                            mp.unitFlag = col + n == u && part == 1 ? 3 : 2;
                            Mmad(c, a[part * m * n], b, mp);
                        }
                        SetFlag<HardEvent::M_MTE1>(4);
                        Sync<HardEvent::MTE1_MTE2>();
                    }
                    FixpipeParamsV220 fp;
                    fp.nSize = D;
                    fp.mSize = m;
                    fp.srcStride = m;
                    fp.dstStride = D;
                    fp.ndNum = 1;
                    fp.quantPre = QuantMode_t::F322F16;
                    fp.unitFlag = 3;
                    Fixpipe<half, float, CFG_ROW_MAJOR>(out[(h * S + start) * D], c, fp);
                    WaitFlag<HardEvent::M_MTE1>(4);
                }
                Sync<HardEvent::FIX_M>();
            } else {
                uint32_t rb = GetSubBlockIdx() * (m / 2);
                LocalTensor<float> x(TPosition::VECCALC, 0, 24576);
                LocalTensor<float> tmp(TPosition::VECCALC, 98304, 4096);
                LocalTensor<float> sum(TPosition::VECCALC, 114688, 256);
                LocalTensor<float> br(TPosition::VECCALC, 115712, 512);
                LocalTensor<float> back(TPosition::VECCALC, 147456, 8192);
                LocalTensor<half> raw(TPosition::VECCALC, 131072, 8192);
                LocalTensor<half> res(TPosition::VECCALC, 180224, 8192);
                LocalTensor<uint8_t> selected(TPosition::VECCALC, 118784, 1024);
                if (t->causal) {
                    auto bits = selected.ReinterpretCast<uint32_t>();
                    for (uint32_t r = 0; r < m / 2; ++r)
                        for (uint32_t j = 0; j < 4; ++j) {
                            uint32_t keep = GetSubBlockIdx() * (m / 2) + r + 1;
                            uint32_t z = keep > j * 32 ? keep - j * 32 : 0;
                            bits.SetValue(r * 4 + j, z >= 32 ? ~uint32_t(0) : (uint32_t(1) << z) - 1);
                        }
                    Sync<HardEvent::S_V>();
                }
                for (uint32_t step = 0; step < rounds; ++step) {
                    uint32_t task = Task(step, bid, hs, cores, tiles, first, balance);
                    uint32_t h = task / tiles;
                    uint32_t start = task % tiles * m;
                    uint32_t slot = step % 4;
                    uint32_t u = t->causal && !t->hasMask ? (start + m + n - 1) / n * n : S;
                    CrossCoreWaitFlag(slot * 2);
                    for (uint32_t group = 0; group < m / 2; group += rows) {
                        rb = GetSubBlockIdx() * (m / 2) + group;
                        DataCopy(x, ws[slot * m * S + rb * u], rows * u);
                        Sync<HardEvent::MTE2_V>();
                        Muls(x, x, float(t->scale), rows * u);
                        PipeBarrier<PIPE_V>();
                        if (t->causal) {
                            DataCopy(tmp, x[start], DataCopyParams{rows, 16, uint16_t((u - 128) / 8), 0});
                            PipeBarrier<PIPE_V>();
                            Select(tmp, selected[group * 16], tmp, -3.402823466e38f,
                                   SELMODE::VSEL_TENSOR_SCALAR_MODE, rows * 128);
                            PipeBarrier<PIPE_V>();
                            DataCopy(x[start], tmp, DataCopyParams{rows, 16, 0, uint16_t((u - 128) / 8)});
                            for (uint32_t col = start + 128; col < u; col += 64)
                                Duplicate(x[col], -3.402823466e38f, uint64_t(64), rows, 1, u / 8);
                            PipeBarrier<PIPE_V>();
                        }
                        if (t->hasMask) {
                            LocalTensor<half> mb(TPosition::VECCALC, 131072, 24576);
                            DataCopy(mb, mask[((h / t->heads) * S + start + rb) * S], rows * S);
                            Sync<HardEvent::MTE2_V>();
                            for (uint32_t r = 0; r < rows; r += 4) {
                                Cast(tmp, mb[r * S], RoundMode::CAST_NONE, 4 * S);
                                PipeBarrier<PIPE_V>();
                                Add(x[r * u], x[r * u], tmp, 4 * S);
                                PipeBarrier<PIPE_V>();
                            }
                            Maxs(x, x, -3.402823466e38f, rows * u);
                            PipeBarrier<PIPE_V>();
                        }
                        Max(tmp, x, x[64], uint64_t(64), rows, {1, 1, 1, 8, uint8_t(u / 8), uint8_t(u / 8)});
                        PipeBarrier<PIPE_V>();
                        for (uint32_t col = 128; col < u; col += 64) {
                            Max(tmp, tmp, x[col], uint64_t(64), rows, {1, 1, 1, 8, 8, uint8_t(u / 8)});
                            PipeBarrier<PIPE_V>();
                        }
                        WholeReduceMax(sum, tmp, 64, rows, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                        PipeBarrier<PIPE_V>();
                        Brcb(br, sum, rows / 8, {1, 8});
                        PipeBarrier<PIPE_V>();
                        for (uint32_t col = 0; col < u; col += 64)
                            Sub(x[col], x[col], br, uint64_t(64), rows,
                                {1, 1, 0, uint8_t(u / 8), uint8_t(u / 8), 1});
                        PipeBarrier<PIPE_V>();
                        Exp(x, x, rows * u);
                        PipeBarrier<PIPE_V>();
                        Add(tmp, x, x[64], uint64_t(64), rows, {1, 1, 1, 8, uint8_t(u / 8), uint8_t(u / 8)});
                        PipeBarrier<PIPE_V>();
                        for (uint32_t col = 128; col < u; col += 64) {
                            Add(tmp, tmp, x[col], uint64_t(64), rows, {1, 1, 1, 8, 8, uint8_t(u / 8)});
                            PipeBarrier<PIPE_V>();
                        }
                        WholeReduceSum(sum, tmp, 64, rows, 1, 1, 8);
                        Duplicate(sum[128], 1.0f, rows);
                        PipeBarrier<PIPE_V>();
                        Div(sum, sum[128], sum, rows);
                        PipeBarrier<PIPE_V>();
                        Brcb(br, sum, rows / 8, {1, 8});
                        PipeBarrier<PIPE_V>();
                        for (uint32_t col = 0; col < u; col += 64)
                            Mul(x[col], x[col], br, uint64_t(64), rows,
                                {1, 1, 0, uint8_t(u / 8), uint8_t(u / 8), 1});
                        PipeBarrier<PIPE_V>();
                        for (uint32_t off = 0; off < rows * u; off += 8192) {
                            uint32_t count = rows * u - off;
                            if (count > 8192)
                                count = 8192;
                            Cast(raw, x[off], RoundMode::CAST_RINT, count);
                            PipeBarrier<PIPE_V>();
                            Cast(back, raw, RoundMode::CAST_NONE, count);
                            PipeBarrier<PIPE_V>();
                            Sub(back, x[off], back, count);
                            PipeBarrier<PIPE_V>();
                            Cast(res, back, RoundMode::CAST_RINT, count);
                            Sync<HardEvent::V_MTE3>();
                            DataCopy(ph[slot * m * S + rb * u + off], raw, count);
                            DataCopy(pl[slot * m * S + rb * u + off], res, count);
                            Sync<HardEvent::MTE3_V>();
                        }
                        Sync<HardEvent::V_MTE2>();
                        Sync<HardEvent::MTE3_MTE2>();
                    }
                    CrossCoreSetFlag<2, PIPE_MTE3>(slot * 2 + 1);
                    Sync<HardEvent::MTE3_MTE2>();
                }
            }
        }
    };
}


namespace LongMaskedAttention {
    using DirectAttention::Sync;
    __aicore__ inline void LoadA(LocalTensor<half> dst, LocalTensor<half> src, uint32_t m, uint32_t k) {
        LoadData2DParams p;
        p.repeatTimes = m * k / 256;
        p.srcStride = 1;
        LoadData(dst, src, p);
    }

    __aicore__ inline uint32_t Task(uint32_t i, uint32_t bid, uint32_t heads, uint32_t cores, uint32_t tiles,
                                    uint32_t first, bool balance, bool spread) {
        if (spread) {
            uint32_t heavy = (heads + 1) / 2;
            uint32_t spare = cores - heavy;
            if (bid < heavy)
                return (bid * 2 + (i >= tiles ? 1 : 0)) * tiles + (i >= tiles ? i - tiles : i);
            uint32_t r = bid - heavy;
            uint32_t pairs = heads / 2;
            uint32_t extra = pairs % spare;
            uint32_t first = r * (pairs / spare) + (r < extra ? r : extra);
            return (2 * (first + i / 2) + 1) * tiles + tiles - 2 + i % 2;
        }
        if (!balance) {
            uint32_t t = first + i;
            uint32_t q = t % tiles;
            return t - q + (q % 2 ? tiles - 1 - q / 2 : q / 2);
        }
        uint32_t groups = heads / cores;
        uint32_t tail = heads % cores;
        uint32_t group = bid / tail;
        uint32_t r = bid % tail;
        uint32_t base = groups * tiles;
        uint32_t count = base - (bid < tail * 2 ? 1 : 0);
        if (i < count) {
            uint32_t skip = bid < tail ? 1 : 0;
            return bid * base + i + (bid < tail * 2 && i >= skip ? 1 : 0);
        }
        uint32_t extra = i - count;
        if (group < 4 && extra == 0)
            return (cores * groups + r) * tiles + tiles - group - 1;
        if (group == 0)
            return (cores * groups + r) * tiles;
        if (group == 3)
            return ((tail + r) * groups) * tiles;
        if (group == 4) {
            if (tiles == 6 && extra == 0)
                return (cores * groups + r) * tiles + 1;
            return (r * groups) * tiles + 1;
        }
        return 0;
    }

    template <uint32_t S, uint32_t D> class Kernel {
      public:
        __aicore__ inline void Run(GM_ADDR qq, GM_ADDR kk, GM_ADDR vv, GM_ADDR mm, GM_ADDR oo,
                                   GM_ADDR workspace, GM_ADDR tiling) {
            auto t = (__gm__ FlashAttentionTilingData *)tiling;
            if (t->causal && t->hasMask) {
                LongMaskedFallback::Kernel<S, D> fallback;
                fallback.Run(qq, kk, vv, mm, oo, workspace, tiling);
                return;
            }
            constexpr uint32_t m = 128;
            constexpr uint32_t n = 128;
            constexpr uint32_t rows = 16;
            constexpr uint32_t tiles = S / m;
            uint32_t bid = GetBlockIdx();
            if ASCEND_IS_AIV {
                bid /= 2;
            }
            uint32_t tasks = t->batches * t->heads * tiles;
            uint32_t cores = t->cores;
            uint32_t pairs = tasks / 2;
            uint32_t extra = pairs % cores;
            uint32_t rounds = (pairs / cores + (bid < extra ? 1 : 0)) * 2;
            uint32_t first = (bid * (pairs / cores) + (bid < extra ? bid : extra)) * 2;
            uint32_t hs = t->batches * t->heads;
            uint32_t tail = hs % cores;
            bool balance = t->causal && !t->hasMask && hs >= cores && tail > 0 && tail * 5 <= cores;
            uint32_t heavy = (hs + 1) / 2;
            uint32_t spare = cores > heavy ? cores - heavy : 0;
            bool spread = !t->causal && spare && 2 * (tiles - 1) <= (tasks + cores - 1) / cores &&
                          2 * ((hs / 2 + spare - 1) / spare) <= 2 * (tiles - 1);
            if (spread)
                rounds = bid < heavy ? ((hs - bid * 2) > 1 ? 2 * tiles - 2 : tiles)
                                     : 2 * ((hs / 2) / spare + ((bid - heavy) < (hs / 2) % spare ? 1 : 0));
            if (balance) {
                uint32_t group = bid / tail;
                rounds = hs / cores * tiles + (group == 0 && tiles == 6 ? 1
                                               : group == 2             ? 1
                                               : group == 3             ? 2
                                               : group == 4             ? (tiles == 6 ? 2 : 1)
                                                                        : 0);
            }
            GlobalTensor<half> q, k, v;
            GlobalTensor<half> mask, out, ph;
            GlobalTensor<half> pl, xo;
            GlobalTensor<float> ws;
            q.SetGlobalBuffer((__gm__ half *)qq);
            k.SetGlobalBuffer((__gm__ half *)kk);
            v.SetGlobalBuffer((__gm__ half *)vv);
            mask.SetGlobalBuffer((__gm__ half *)mm);
            out.SetGlobalBuffer((__gm__ half *)oo);
            auto ptr = (__gm__ float *)workspace + bid * 1048704;
            ws.SetGlobalBuffer(ptr);
            ph.SetGlobalBuffer((__gm__ half *)ptr);
            pl.SetGlobalBuffer((__gm__ half *)ptr);
            xo.SetGlobalBuffer((__gm__ half *)(ptr + 524288));
            InitSocState();
            if ASCEND_IS_AIC {
                SetHF32Mode(false);
                SetMMRowMajor();
                LocalTensor<half> kl(TPosition::B1, 0, 131072);
                LocalTensor<half> vl(TPosition::B1, 327680, 98304);
                LocalTensor<half> ql(TPosition::A1, 262144, 32768);
                LocalTensor<half> pr(TPosition::A1, 262144, 131072);
                LocalTensor<half> a(TPosition::A2, 0, 32768);
                LocalTensor<half> b(TPosition::B2, 0, 32768);
                LocalTensor<float> c(TPosition::CO1, 0, 32768);
                uint32_t previous = ~uint32_t(0);
                uint32_t vhead = ~uint32_t(0);
                for (uint32_t step = 0; step <= rounds + 2; ++step) {
                    if (step < rounds) {
                        SetMMRowMajor();
                        uint32_t task = Task(step, bid, hs, cores, tiles, first, balance, spread);
                        uint32_t h = task / tiles;
                        uint32_t start = task % tiles * m;
                        uint32_t slot = step % 4;
                        uint32_t u = t->causal && !t->hasMask ? (start + m + n - 1) / n * n : S;
                        Nd2NzParams pk;
                        pk.ndNum = 512 / n;
                        pk.nValue = n;
                        pk.dValue = D;
                        pk.srcDValue = D;
                        pk.srcNdMatrixStride = n * D;
                        pk.dstNzC0Stride = n;
                        pk.dstNzNStride = 1;
                        pk.dstNzMatrixStride = n * D;
                        if (h != previous) {
                            DataCopy(kl, k[h * S * D], pk);
                            previous = h;
                        }
                        constexpr uint32_t kd = D / 2;
                        auto pq = pk;
                        pq.ndNum = m / 16;
                        pq.nValue = 16;
                        pq.dValue = kd;
                        pq.srcNdMatrixStride = 16 * D;
                        pq.dstNzC0Stride = 16;
                        pq.dstNzMatrixStride = 16 * kd;
                        DataCopy(ql, q[(h * S + start) * D], pq);
                        DataCopy(ql[m * kd], q[(h * S + start) * D + kd], pq);
                        Sync<HardEvent::MTE2_MTE1>();
                        LoadA(a, ql, m, D);
                        for (uint32_t col = 512; col < S; col += n) {
                            auto pt = pk;
                            pt.ndNum = 1;
                            DataCopy(vl[(col - 512) / n * 65536], k[h * S * D + col * D], pt);
                        }
                        LoadData2DParams lb;
                        lb.repeatTimes = n * kd / 256;
                        lb.srcStride = 1;
                        MmadParams mp;
                        mp.m = m;
                        mp.n = n;
                        mp.k = kd;
                        FixpipeParamsV220 fp;
                        fp.nSize = n;
                        fp.mSize = m;
                        fp.srcStride = m;
                        fp.dstStride = u;
                        fp.ndNum = 1;
                        fp.unitFlag = 3;
                        for (uint32_t phase = 0; phase <= 2 * u / n; ++phase) {
                            if (phase < 2 * u / n) {
                                if (phase == 8)
                                    Sync<HardEvent::MTE2_MTE1>();
                                uint32_t bank = phase % 2;
                                uint32_t col = (phase / 2) * n;
                                if (phase >= 2) {
                                    if (bank == 0)
                                        WaitFlag<HardEvent::M_MTE1>(2);
                                    else
                                        WaitFlag<HardEvent::M_MTE1>(3);
                                }
                                if (col < 512)
                                    LoadData(b[bank * n * kd], kl[col * D + bank * n * kd], lb);
                                else
                                    LoadData(b[bank * n * kd], vl[(col - 512) / n * 65536 + bank * n * kd],
                                             lb);
                                if (bank == 0)
                                    SetFlag<HardEvent::MTE1_M>(2);
                                else
                                    SetFlag<HardEvent::MTE1_M>(3);
                            }
                            if (phase) {
                                uint32_t old = (phase - 1) % 2;
                                uint32_t col = ((phase - 1) / 2) * n;
                                uint32_t cb = col / n % 2;
                                if (old == 0)
                                    WaitFlag<HardEvent::MTE1_M>(2);
                                else
                                    WaitFlag<HardEvent::MTE1_M>(3);
                                mp.cmatrixInitVal = old == 0;
                                mp.unitFlag = old ? 3 : 2;
                                Mmad(c[cb * m * n], a[old * m * kd], b[old * n * kd], mp);
                                if (old)
                                    Fixpipe<float, float, CFG_ROW_MAJOR>(ws[slot * m * S + col],
                                                                         c[cb * m * n], fp);
                                if (old == 0)
                                    SetFlag<HardEvent::M_MTE1>(2);
                                else
                                    SetFlag<HardEvent::M_MTE1>(3);
                            }
                        }
                        WaitFlag<HardEvent::M_MTE1>(2);
                        WaitFlag<HardEvent::M_MTE1>(3);
                        CrossCoreSetFlag<2, PIPE_FIX>(slot * 2);
                        Sync<HardEvent::MTE1_MTE2>();
                    }
                    if (step < 3)
                        continue;
                    uint32_t task = Task(step - 3, bid, hs, cores, tiles, first, balance, spread);
                    uint32_t h = task / tiles;
                    uint32_t start = task % tiles * m;
                    uint32_t slot = (step - 3) % 4;
                    uint32_t u = t->causal && !t->hasMask ? (start + m + n - 1) / n * n : S;
                    SetMMRowMajor();
                    Nd2NzParams pv;
                    pv.ndNum = 1;
                    pv.nValue = n;
                    pv.dValue = D;
                    pv.srcDValue = D;
                    pv.dstNzC0Stride = n;
                    pv.dstNzNStride = 1;
                    CrossCoreWaitFlag(slot * 2 + 1);
                    Nd2NzParams pp;
                    pp.ndNum = 1;
                    pp.nValue = m;
                    pp.dValue = 2 * n;
                    pp.srcDValue = 2 * u;
                    pp.dstNzC0Stride = m;
                    pp.dstNzNStride = 1;
                    constexpr uint32_t dblock = D / 2;
                    for (uint32_t phase = 0; phase <= u / n; ++phase) {
                        if (phase < u / n) {
                            uint32_t bank = phase % 2;
                            uint32_t col = phase * n;
                            if (phase >= 2) {
                                if (bank == 0)
                                    WaitFlag<HardEvent::MTE1_MTE2>(2);
                                else
                                    WaitFlag<HardEvent::MTE1_MTE2>(3);
                            }
                            DataCopy(pr[bank * 65536], ph[2 * slot * m * S + 2 * col], pp);
                            DataCopy(vl[bank * 65536], v[h * S * D + col * D], pv);
                            if (bank == 0)
                                SetFlag<HardEvent::MTE2_MTE1>(2);
                            else
                                SetFlag<HardEvent::MTE2_MTE1>(3);
                        }
                        if (phase) {
                            uint32_t bank = (phase - 1) % 2;
                            uint32_t col = (phase - 1) * n;
                            if (bank == 0)
                                WaitFlag<HardEvent::MTE2_MTE1>(2);
                            else
                                WaitFlag<HardEvent::MTE2_MTE1>(3);
                            if (col)
                                WaitFlag<HardEvent::M_MTE1>(6);
                            LoadData2DParams lb;
                            lb.repeatTimes = dblock / 16;
                            lb.srcStride = n / 16;
                            lb.ifTranspose = true;
                            for (uint32_t kr = 0; kr < n / 16; ++kr)
                                LoadData(b[kr * 16 * dblock], vl[bank * 65536 + kr * 256], lb);
                            if (col)
                                WaitFlag<HardEvent::M_MTE1>(4);
                            LoadData2DParams la;
                            la.repeatTimes = n / 16;
                            la.srcStride = m / 16;
                            for (uint32_t qr = 0; qr < m / 16; ++qr)
                                LoadData(a[qr * 16 * n], pr[bank * 65536 + qr * 256], la);
                            SetFlag<HardEvent::MTE1_M>(2);
                            if (col)
                                WaitFlag<HardEvent::M_MTE1>(5);
                            for (uint32_t kr = 0; kr < n / 16; ++kr)
                                LoadData(b[n * dblock + kr * 16 * dblock],
                                         vl[bank * 65536 + n * dblock + kr * 256], lb);
                            for (uint32_t qr = 0; qr < m / 16; ++qr)
                                LoadData(a[m * n + qr * 16 * n], pr[bank * 65536 + m * n + qr * 256], la);
                            SetFlag<HardEvent::MTE1_M>(3);
                            if (bank == 0)
                                SetFlag<HardEvent::MTE1_MTE2>(2);
                            else
                                SetFlag<HardEvent::MTE1_MTE2>(3);
                            MmadParams mp;
                            mp.m = m;
                            mp.n = dblock;
                            mp.k = n;
                            mp.unitFlag = 2;
                            WaitFlag<HardEvent::MTE1_M>(2);
                            mp.cmatrixInitVal = col == 0;
                            Mmad(c, a, b, mp);
                            WaitFlag<HardEvent::MTE1_M>(3);
                            mp.cmatrixInitVal = false;
                            mp.unitFlag = col + n == u ? 3 : 2;
                            Mmad(c, a[m * n], b, mp);
                            SetFlag<HardEvent::M_MTE1>(6);
                            mp.cmatrixInitVal = col == 0;
                            mp.unitFlag = 2;
                            Mmad(c[dblock * m], a, b[n * dblock], mp);
                            SetFlag<HardEvent::M_MTE1>(4);
                            mp.cmatrixInitVal = false;
                            mp.unitFlag = col + n == u ? 3 : 2;
                            Mmad(c[dblock * m], a[m * n], b[n * dblock], mp);
                            SetFlag<HardEvent::M_MTE1>(5);
                        }
                    }
                    WaitFlag<HardEvent::MTE1_MTE2>(2);
                    if (u >= 2 * n)
                        WaitFlag<HardEvent::MTE1_MTE2>(3);
                    FixpipeParamsV220 fp;
                    fp.nSize = D;
                    fp.mSize = m;
                    fp.srcStride = m;
                    fp.dstStride = D;
                    fp.ndNum = 1;
                    fp.quantPre = QuantMode_t::F322F16;
                    fp.unitFlag = 3;
                    Fixpipe<half, float, CFG_ROW_MAJOR>(out[(h * S + start) * D], c, fp);
                    WaitFlag<HardEvent::M_MTE1>(4);
                    WaitFlag<HardEvent::M_MTE1>(5);
                    WaitFlag<HardEvent::M_MTE1>(6);
                }
                Sync<HardEvent::FIX_M>();
            } else {
                uint32_t rb = GetSubBlockIdx() * (m / 2);
                LocalTensor<float> tmp(TPosition::VECCALC, 147456, 3072);
                LocalTensor<float> sum(TPosition::VECCALC, 159744, 256);
                LocalTensor<float> br(TPosition::VECCALC, 160768, 512);
                LocalTensor<half> raw(TPosition::VECCALC, 98304, 24576);
                LocalTensor<half> res(TPosition::VECCALC, 122880, 12288);
                LocalTensor<half> mb(TPosition::VECCALC, 163840, 12288);
                LocalTensor<uint8_t> selected(TPosition::VECCALC, 162816, 1024);
                if (t->causal) {
                    auto bits = selected.ReinterpretCast<uint32_t>();
                    for (uint32_t r = 0; r < m / 2; ++r)
                        for (uint32_t j = 0; j < 4; ++j) {
                            uint32_t keep = GetSubBlockIdx() * (m / 2) + r + 1;
                            uint32_t z = keep > j * 32 ? keep - j * 32 : 0;
                            bits.SetValue(r * 4 + j, z >= 32 ? ~uint32_t(0) : (uint32_t(1) << z) - 1);
                        }
                    Sync<HardEvent::S_V>();
                }
                for (uint32_t step = 0; step < rounds; ++step) {
                    if (step < rounds) {
                        uint32_t task = Task(step, bid, hs, cores, tiles, first, balance, spread);
                        uint32_t h = task / tiles;
                        uint32_t start = task % tiles * m;
                        uint32_t slot = step % 4;
                        uint32_t u = t->causal && !t->hasMask ? (start + m + n - 1) / n * n : S;
                        rb = GetSubBlockIdx() * (m / 2);
                        if (t->hasMask)
                            DataCopy(mb, mask[((h / t->heads) * S + start + rb) * S], rows * S);
                        CrossCoreWaitFlag(slot * 2);
                        LocalTensor<float> initial(TPosition::VECCALC, 0, 12288);
                        DataCopy(initial, ws[slot * m * S + rb * u], rows * u);
                        for (uint32_t group = 0; group < m / 2; group += rows) {
                            rb = GetSubBlockIdx() * (m / 2) + group;
                            LocalTensor<float> x(TPosition::VECCALC, (group / rows % 2) * 49152, 12288);
                            Sync<HardEvent::MTE2_V>();
                            Muls(x, x, float(t->scale), rows * u);
                            PipeBarrier<PIPE_V>();
                            if (t->causal) {
                                DataCopy(tmp, x[start], DataCopyParams{rows, 16, uint16_t((u - 128) / 8), 0});
                                PipeBarrier<PIPE_V>();
                                Select(tmp, selected[group * 16], tmp, -3.402823466e38f,
                                       SELMODE::VSEL_TENSOR_SCALAR_MODE, rows * 128);
                                PipeBarrier<PIPE_V>();
                                DataCopy(x[start], tmp, DataCopyParams{rows, 16, 0, uint16_t((u - 128) / 8)});
                                for (uint32_t col = start + 128; col < u; col += 64)
                                    Duplicate(x[col], -3.402823466e38f, uint64_t(64), rows, 1, u / 8);
                                PipeBarrier<PIPE_V>();
                            }
                            if (t->hasMask) {
                                Axpy(x, mb, half(1.0f), rows * S);
                                PipeBarrier<PIPE_V>();
                                Maxs(x, x, -3.402823466e38f, rows * u);
                                PipeBarrier<PIPE_V>();
                            }
                            if (group + rows < m / 2) {
                                Sync<HardEvent::V_MTE2>();
                                LocalTensor<float> next(TPosition::VECCALC, ((group / rows + 1) % 2) * 49152,
                                                        12288);
                                if (t->hasMask)
                                    DataCopy(mb, mask[((h / t->heads) * S + start + rb + rows) * S],
                                             rows * S);
                                DataCopy(next, ws[slot * m * S + (rb + rows) * u], rows * u);
                            }
                            uint32_t width = u / 8;
                            for (uint32_t off = 0; off < rows * u; off += 16320) {
                                uint32_t count = rows * u - off;
                                if (count > 16320)
                                    count = 16320;
                                BlockReduceMax(tmp[off / 8], x[off], count / 64, 64, 1, 1, 8);
                            }
                            PipeBarrier<PIPE_V>();
                            if (width > 64) {
                                Max(tmp, tmp, tmp[64], uint64_t(width - 64), rows,
                                    {1, 1, 1, uint8_t(width / 8), uint8_t(width / 8), uint8_t(width / 8)});
                                PipeBarrier<PIPE_V>();
                            }
                            WholeReduceMax(sum, tmp, width > 64 ? 64 : width, rows, 1, 1, width / 8,
                                           ReduceOrder::ORDER_ONLY_VALUE);
                            PipeBarrier<PIPE_V>();
                            Brcb(br, sum, rows / 8, {1, 8});
                            PipeBarrier<PIPE_V>();
                            for (uint32_t col = 0; col < u; col += 64)
                                Sub(x[col], x[col], br, uint64_t(64), rows,
                                    {1, 1, 0, uint8_t(u / 8), uint8_t(u / 8), 1});
                            PipeBarrier<PIPE_V>();
                            Exp(x, x, rows * u);
                            PipeBarrier<PIPE_V>();
                            for (uint32_t off = 0; off < rows * u; off += 16320) {
                                uint32_t count = rows * u - off;
                                if (count > 16320)
                                    count = 16320;
                                BlockReduceSum(tmp[off / 8], x[off], count / 64, 64, 1, 1, 8);
                            }
                            PipeBarrier<PIPE_V>();
                            if (width > 64) {
                                Add(tmp, tmp, tmp[64], uint64_t(width - 64), rows,
                                    {1, 1, 1, uint8_t(width / 8), uint8_t(width / 8), uint8_t(width / 8)});
                                PipeBarrier<PIPE_V>();
                            }
                            WholeReduceSum(sum, tmp, width > 64 ? 64 : width, rows, 1, 1, width / 8);
                            Duplicate(sum[128], 1.0f, rows);
                            PipeBarrier<PIPE_V>();
                            Div(sum, sum[128], sum, rows);
                            PipeBarrier<PIPE_V>();
                            Brcb(br, sum, rows / 8, {1, 8});
                            PipeBarrier<PIPE_V>();
                            for (uint32_t col = 0; col < u; col += 64)
                                Mul(x[col], x[col], br, uint64_t(64), rows,
                                    {1, 1, 0, uint8_t(u / 8), uint8_t(u / 8), 1});
                            PipeBarrier<PIPE_V>();
                            if (step || group)
                                WaitFlag<HardEvent::MTE3_V>(4);
                            Cast(raw, x, RoundMode::CAST_RINT, uint64_t(64), rows * u / 128, {1, 1, 16, 16});
                            Cast(raw[64], x[64], RoundMode::CAST_RINT, uint64_t(64), rows * u / 128,
                                 {1, 1, 16, 16});
                            PipeBarrier<PIPE_V>();
                            Axpy(x, raw, half(-1.0f), uint64_t(64), rows * u / 128, {1, 1, 16, 16});
                            Axpy(x[64], raw[64], half(-1.0f), uint64_t(64), rows * u / 128, {1, 1, 16, 16});
                            PipeBarrier<PIPE_V>();
                            Cast(raw[128], x, RoundMode::CAST_RINT, uint64_t(64), rows * u / 128,
                                 {1, 1, 16, 16});
                            Cast(raw[192], x[64], RoundMode::CAST_RINT, uint64_t(64), rows * u / 128,
                                 {1, 1, 16, 16});
                            Sync<HardEvent::V_MTE3>();
                            DataCopy(ph[2 * slot * m * S + 2 * rb * u], raw, 2 * rows * u);
                            SetFlag<HardEvent::MTE3_V>(4);
                            Sync<HardEvent::V_MTE2>();
                        }
                        CrossCoreSetFlag<2, PIPE_MTE3>(slot * 2 + 1);
                    }
                }
                if (rounds)
                    WaitFlag<HardEvent::MTE3_V>(4);
            }
        }
    };
}

#include "lib/softmax/softmaxflashv2.h"

namespace ResidentLongAttention {
    using DirectAttention::Sync;
    constexpr IsResetLoad3dConfig sharedLoadConfig{false, false};
    __aicore__ inline void LoadA(LocalTensor<half> dst, LocalTensor<half> src, uint32_t m, uint32_t k) {
        LoadData2DParams p;
        p.repeatTimes = m * k / 256;
        p.srcStride = 1;
        LoadData(dst, src, p);
    }

    __aicore__ inline uint32_t Task(uint32_t i, uint32_t bid, uint32_t heads, uint32_t cores, uint32_t tiles,
                                    uint32_t first, bool balance) {
        if (!balance) {
            uint32_t t = first + i;
            uint32_t q = t % tiles;
            return t - q + (q % 2 ? tiles - 1 - q / 2 : q / 2);
        }
        uint32_t groups = heads / cores;
        uint32_t tail = heads % cores;
        uint32_t group = bid / tail;
        uint32_t r = bid % tail;
        uint32_t base = groups * tiles;
        uint32_t count = base - (bid < tail * 2 ? 1 : 0);
        uint32_t total = base + (group == 0 && tiles == 6 ? 1
                                 : group == 2             ? 1
                                 : group == 3             ? 2
                                 : group == 4             ? (tiles == 6 ? 2 : 1)
                                                          : 0);
        i += count;
        if (i >= total)
            i -= total;
        if (i < count) {
            i = count - 1 - i;
            uint32_t skip = bid < tail ? 1 : 0;
            return bid * base + i + (bid < tail * 2 && i >= skip ? 1 : 0);
        }
        uint32_t extra = i - count;
        if (group < 4 && extra == 0)
            return (cores * groups + r) * tiles + tiles - group - 1;
        if (group == 0)
            return (cores * groups + r) * tiles;
        if (group == 3)
            return ((tail + r) * groups) * tiles;
        if (group == 4) {
            if (tiles == 6 && extra == 0)
                return (cores * groups + r) * tiles + 1;
            return (r * groups) * tiles + 1;
        }
        return 0;
    }

    template <uint32_t S, uint32_t D, bool CausalOnly = false> class Kernel {
      public:
        __aicore__ inline void Run(GM_ADDR qq, GM_ADDR kk, GM_ADDR vv, GM_ADDR mm, GM_ADDR oo,
                                   GM_ADDR workspace, GM_ADDR tiling) {
            auto t = (__gm__ FlashAttentionTilingData *)tiling;
            const bool causal = CausalOnly ? true : bool(t->causal);
            const bool hasMask = CausalOnly ? false : bool(t->hasMask);
            constexpr uint32_t m = 128;
            constexpr uint32_t n = 128;
            constexpr uint32_t rows = 16;
            constexpr uint32_t tiles = S / m;
            uint32_t bid = GetBlockIdx();
            if ASCEND_IS_AIV {
                bid /= 2;
            }
            uint32_t tasks = t->batches * t->heads * tiles;
            uint32_t cores = t->cores;
            uint32_t pairs = tasks / 2;
            uint32_t extra = pairs % cores;
            uint32_t rounds = (pairs / cores + (bid < extra ? 1 : 0)) * 2;
            uint32_t first = (bid * (pairs / cores) + (bid < extra ? bid : extra)) * 2;
            uint32_t hs = t->batches * t->heads;
            uint32_t tail = hs % cores;
            bool balance = causal && !hasMask && hs >= cores && tail > 0 && tail * 5 <= cores;
            if (balance) {
                uint32_t group = bid / tail;
                rounds = hs / cores * tiles + (group == 0 && tiles == 6 ? 1
                                               : group == 2             ? 1
                                               : group == 3             ? 2
                                               : group == 4             ? (tiles == 6 ? 2 : 1)
                                                                        : 0);
            }
            GlobalTensor<half> q, k, v;
            GlobalTensor<half> mask, out, ph;
            GlobalTensor<half> pl;
            GlobalTensor<float> ws;
            q.SetGlobalBuffer((__gm__ half *)qq);
            k.SetGlobalBuffer((__gm__ half *)kk);
            v.SetGlobalBuffer((__gm__ half *)vv);
            mask.SetGlobalBuffer((__gm__ half *)mm);
            out.SetGlobalBuffer((__gm__ half *)oo);
            auto ptr = (__gm__ float *)workspace + bid * 1048704;
            ws.SetGlobalBuffer(ptr);
            ph.SetGlobalBuffer((__gm__ half *)(ptr + 524288));
            pl.SetGlobalBuffer((__gm__ half *)(ptr + 786432));
            q.SetL2CacheHint(CacheMode::CACHE_MODE_NORMAL);
            k.SetL2CacheHint(CacheMode::CACHE_MODE_NORMAL);
            v.SetL2CacheHint(CacheMode::CACHE_MODE_NORMAL);
            out.SetL2CacheHint(CacheMode::CACHE_MODE_NORMAL);
            InitSocState();
            if ASCEND_IS_AIC {
                SetAtomicNone();
                SetMaskNorm();
                SetLoadDataBoundary(uint64_t(0));
                SetLoadDataPaddingValue(uint64_t(0));
                SetHF32Mode(false);
                SetMMRowMajor();
                uint8_t noPadding[4] = {0, 0, 0, 0};
                SetFmatrix(1, m, noPadding, FmatrixMode::FMATRIX_LEFT);
                SetLoadDataRepeat({0, 1, 0});
                LocalTensor<half> kl(TPosition::B1, 0, S * D);
                LocalTensor<half> vl(TPosition::B1, 2 * S * D, S * D);
                LocalTensor<half> ql(TPosition::A1, 4 * S * D, m * D);
                LocalTensor<half> pr(TPosition::A1, 4 * S * D, 4 * m * 256);
                LocalTensor<half> a(TPosition::A2, 0, 32768);
                LocalTensor<half> b(TPosition::B2, 0, 32768);
                LocalTensor<float> c(TPosition::CO1, 0, 32768);
                uint32_t previous = ~uint32_t(0);
                uint32_t vhead = ~uint32_t(0);
                uint32_t kprefix = 0;
                uint32_t vprefix = 0;
                bool qPrefetched = false;
                for (uint32_t step = 0; step <= rounds + 2; ++step) {
                    if (step < rounds) {
                        uint32_t task = Task(step, bid, hs, cores, tiles, first, balance);
                        uint32_t h = task / tiles;
                        uint32_t start = task % tiles * m;
                        uint32_t slot = step % 4;
                        uint32_t u = causal && !hasMask ? (start + m + n - 1) / n * n : S;
                        Nd2NzParams pk;
                        pk.ndNum = S / n;
                        pk.nValue = n;
                        pk.dValue = D;
                        pk.srcDValue = D;
                        pk.srcNdMatrixStride = n * D;
                        pk.dstNzC0Stride = n;
                        pk.dstNzNStride = 1;
                        pk.dstNzMatrixStride = n * D;
                        if (h != previous) {
                            kprefix = 0;
                            previous = h;
                        }
                        if (u > kprefix) {
                            auto part = pk;
                            part.ndNum = (u - kprefix) / n;
                            DataCopy(kl[kprefix * D], k[h * S * D + kprefix * D], part);
                            kprefix = u;
                        }
                        auto pq = pk;
                        pq.ndNum = 1;
                        pq.nValue = m;
                        pq.dstNzC0Stride = m;
                        if (!qPrefetched)
                            DataCopy(ql, q[(h * S + start) * D], pq);
                        qPrefetched = false;
                        Sync<HardEvent::MTE2_MTE1>();
                        LoadData3DParamsV2<half> lq;
                        lq.l1H = 1;
                        lq.l1W = m;
                        lq.channelSize = D;
                        lq.kExtension = D;
                        lq.mExtension = m;
                        LoadData<half, sharedLoadConfig>(a, ql, lq);
                        LoadData2DParams lb;
                        lb.repeatTimes = n * D / 256;
                        lb.srcStride = 1;
                        MmadParams mp;
                        mp.m = m;
                        mp.n = n;
                        mp.k = D;
                        mp.cmatrixInitVal = true;
                        mp.unitFlag = 3;
                        FixpipeParamsV220 fp;
                        fp.nSize = n;
                        fp.mSize = m;
                        fp.srcStride = m;
                        fp.dstStride = u;
                        fp.ndNum = 1;
                        fp.unitFlag = 3;
                        for (uint32_t col = 0; col <= u; col += n) {
                            if (col < u) {
                                uint32_t bank = col / n % 2;
                                if (col >= 2 * n) {
                                    if (bank == 0)
                                        WaitFlag<HardEvent::M_MTE1>(2);
                                    else
                                        WaitFlag<HardEvent::M_MTE1>(3);
                                }
                                LoadData(b[bank * n * D], kl[col * D], lb);
                                if (bank == 0)
                                    SetFlag<HardEvent::MTE1_M>(2);
                                else
                                    SetFlag<HardEvent::MTE1_M>(3);
                            }
                            if (col) {
                                uint32_t old = (col / n - 1) % 2;
                                if (old == 0)
                                    WaitFlag<HardEvent::MTE1_M>(2);
                                else
                                    WaitFlag<HardEvent::MTE1_M>(3);
                                Mmad(c[old * m * n], a, b[old * n * D], mp);
                                Fixpipe<float, float, CFG_ROW_MAJOR>(ws[slot * m * S + col - n],
                                                                     c[old * m * n], fp);
                                if (old == 0)
                                    SetFlag<HardEvent::M_MTE1>(2);
                                else
                                    SetFlag<HardEvent::M_MTE1>(3);
                            }
                        }
                        WaitFlag<HardEvent::M_MTE1>(2);
                        if (u >= 2 * n)
                            WaitFlag<HardEvent::M_MTE1>(3);
                        CrossCoreSetFlag<2, PIPE_FIX>(slot * 2);
                        Sync<HardEvent::MTE1_MTE2>();
                    }
                    if (step < 3)
                        continue;
                    uint32_t task = Task(step - 3, bid, hs, cores, tiles, first, balance);
                    uint32_t h = task / tiles;
                    uint32_t start = task % tiles * m;
                    uint32_t slot = (step - 3) % 4;
                    uint32_t u = causal && !hasMask ? (start + m + n - 1) / n * n : S;
                    Nd2NzParams pv;
                    pv.ndNum = 1;
                    pv.nValue = D <= 128 ? S : n;
                    pv.dValue = D;
                    pv.srcDValue = D;
                    pv.dstNzC0Stride = D <= 128 ? S : n;
                    pv.dstNzNStride = 1;
                    if constexpr (D <= 128) {
                        if (vhead != h) {
                            vprefix = 0;
                            vhead = h;
                        }
                        if (u > vprefix) {
                            auto part = pv;
                            part.nValue = u - vprefix;
                            DataCopy(vl[vprefix * 16], v[h * S * D + vprefix * D], part);
                            vprefix = u;
                        }
                    }
                    CrossCoreWaitFlag(slot * 2 + 1);
                    constexpr uint32_t pn = 64;
                    constexpr uint32_t macro = 256;
                    Nd2NzParams pp;
                    pp.ndNum = 1;
                    pp.nValue = m;
                    pp.srcDValue = u;
                    pp.dstNzC0Stride = m;
                    pp.dstNzNStride = 1;
                    for (uint32_t phase = 0; phase < u / pn + 2; ++phase) {
                        if (phase < u / pn && phase % 4 == 0) {
                            uint32_t coarse = phase / 4;
                            uint32_t bank = coarse % 2;
                            uint32_t col = coarse * macro;
                            uint32_t width = u - col < macro ? u - col : macro;
                            pp.dValue = width;
                            DataCopy(pr[bank * 2 * m * macro], ph[slot * m * S + col], pp);
                            DataCopy(pr[bank * 2 * m * macro + m * macro], pl[slot * m * S + col], pp);
                            if (bank == 0)
                                SetFlag<HardEvent::MTE2_MTE1>(2);
                            else
                                SetFlag<HardEvent::MTE2_MTE1>(3);
                            if (col + width == u && step + 1 < rounds) {
                                uint32_t nt = Task(step + 1, bid, hs, cores, tiles, first, balance);
                                uint32_t nh = nt / tiles;
                                uint32_t nu = causal && !hasMask ? (nt % tiles + 1) * m : S;
                                if (nh != previous) {
                                    previous = nh;
                                    kprefix = 0;
                                }
                                if (nu > kprefix) {
                                    Nd2NzParams nk;
                                    nk.ndNum = (nu - kprefix) / n;
                                    nk.nValue = n;
                                    nk.dValue = D;
                                    nk.srcDValue = D;
                                    nk.srcNdMatrixStride = n * D;
                                    nk.dstNzC0Stride = n;
                                    nk.dstNzNStride = 1;
                                    nk.dstNzMatrixStride = n * D;
                                    DataCopy(kl[kprefix * D], k[nh * S * D + kprefix * D], nk);
                                    kprefix = nu;
                                }
                            }
                        }
                        if (phase >= 1 && phase - 1 < u / pn) {
                            uint32_t index = phase - 1;
                            uint32_t bank = index % 2;
                            uint32_t coarse = index / 4;
                            uint32_t coarseBank = coarse % 2;
                            uint32_t col = index * pn;
                            uint32_t width = u - coarse * macro < macro ? u - coarse * macro : macro;
                            if (index % 4 == 0) {
                                if (coarseBank == 0)
                                    WaitFlag<HardEvent::MTE2_MTE1>(2);
                                else
                                    WaitFlag<HardEvent::MTE2_MTE1>(3);
                            }
                            if (index >= 2) {
                                if (bank == 0)
                                    WaitFlag<HardEvent::M_MTE1>(4);
                                else
                                    WaitFlag<HardEvent::M_MTE1>(5);
                            }
                            LoadData3DParamsV2<half> la;
                            la.l1H = 1;
                            la.l1W = m;
                            la.channelSize = width;
                            la.kExtension = pn;
                            la.mExtension = m;
                            la.kStartPt = (index % 4) * pn;
                            LoadData<half, sharedLoadConfig>(a[bank * 2 * m * pn],
                                                             pr[coarseBank * 2 * m * macro], la);
                            LoadData<half, sharedLoadConfig>(a[bank * 2 * m * pn + m * pn],
                                                             pr[coarseBank * 2 * m * macro + m * macro], la);
                            if (index % 4 == 3 || col + pn == u) {
                                if (coarseBank == 0)
                                    SetFlag<HardEvent::MTE1_MTE2>(2);
                                else
                                    SetFlag<HardEvent::MTE1_MTE2>(3);
                            }
                            LoadData2DParams lb;
                            lb.repeatTimes = pn / 16;
                            lb.srcStride = 1;
                            lb.dstGap = D / 16 - 1;
                            lb.ifTranspose = true;
                            for (uint32_t j = 0; j < D / 16; ++j)
                                LoadData(b[bank * pn * D + j * 256], vl[j * S * 16 + col * 16], lb);
                            if (bank == 0)
                                SetFlag<HardEvent::MTE1_M>(4);
                            else
                                SetFlag<HardEvent::MTE1_M>(5);
                            if (index == 1 && step + 1 < rounds) {
                                Sync<HardEvent::MTE1_MTE2>();
                                uint32_t nt = Task(step + 1, bid, hs, cores, tiles, first, balance);
                                uint32_t nh = nt / tiles;
                                uint32_t ns = nt % tiles * m;
                                Nd2NzParams nq;
                                nq.ndNum = 1;
                                nq.nValue = m;
                                nq.dValue = D;
                                nq.srcDValue = D;
                                nq.dstNzC0Stride = m;
                                nq.dstNzNStride = 1;
                                DataCopy(ql, q[(nh * S + ns) * D], nq);
                                qPrefetched = true;
                            }
                        }
                        if (phase >= 2) {
                            uint32_t index = phase - 2;
                            uint32_t bank = index % 2;
                            uint32_t col = index * pn;
                            if (bank == 0)
                                WaitFlag<HardEvent::MTE1_M>(4);
                            else
                                WaitFlag<HardEvent::MTE1_M>(5);
                            MmadParams mp;
                            mp.m = m;
                            mp.n = D;
                            mp.k = pn;
                            for (uint32_t part = 0; part < 2; ++part) {
                                mp.cmatrixInitVal = col == 0 && part == 0;
                                mp.unitFlag = col + pn == u && part == 1 ? 3 : 2;
                                Mmad(c, a[bank * 2 * m * pn + part * m * pn], b[bank * pn * D], mp);
                            }
                            if (bank == 0)
                                SetFlag<HardEvent::M_MTE1>(4);
                            else
                                SetFlag<HardEvent::M_MTE1>(5);
                        }
                    }
                    WaitFlag<HardEvent::MTE1_MTE2>(2);
                    if (u > macro)
                        WaitFlag<HardEvent::MTE1_MTE2>(3);
                    FixpipeParamsV220 fp;
                    fp.nSize = D;
                    fp.mSize = m;
                    fp.srcStride = m;
                    fp.dstStride = D;
                    fp.ndNum = 1;
                    fp.quantPre = QuantMode_t::F322F16;
                    fp.unitFlag = 3;
                    Fixpipe<half, float, CFG_ROW_MAJOR>(out[(h * S + start) * D], c, fp);
                    WaitFlag<HardEvent::M_MTE1>(4);
                    WaitFlag<HardEvent::M_MTE1>(5);
                }
                Sync<HardEvent::FIX_M>();
            } else {
                if (!hasMask) {
                    LocalTensor<float> tmp(TPosition::VECCALC, 163840, 4096);
                    LocalTensor<float> sum(TPosition::VECCALC, 180224, 256);
                    LocalTensor<float> br(TPosition::VECCALC, 181248, 512);
                    LocalTensor<half> raw(TPosition::VECCALC, 131072, 8192);
                    LocalTensor<half> res(TPosition::VECCALC, 147456, 8192);
                    LocalTensor<uint8_t> selected(TPosition::VECCALC, 183296, 1024);
                    if (causal) {
                        auto bits = selected.ReinterpretCast<uint32_t>();
                        for (uint32_t r = 0; r < m / 2; ++r)
                            for (uint32_t j = 0; j < 4; ++j) {
                                uint32_t keep = GetSubBlockIdx() * (m / 2) + r + 1;
                                uint32_t z = keep > j * 32 ? keep - j * 32 : 0;
                                bits.SetValue(r * 4 + j, z >= 32 ? ~uint32_t(0) : (uint32_t(1) << z) - 1);
                            }
                        Sync<HardEvent::S_V>();
                    }
                    bool pending = false;
                    for (uint32_t step = 0; step < rounds; ++step) {
                        uint32_t task = Task(step, bid, hs, cores, tiles, first, balance);
                        uint32_t start = task % tiles * m;
                        uint32_t slot = step % 4;
                        uint32_t u = causal ? start + m : S;
                        if (step == 0) {
                            CrossCoreWaitFlag(slot * 2);
                            LocalTensor<float> initial(TPosition::VECCALC, 0, 16384);
                            DataCopy(initial, ws[slot * m * S + GetSubBlockIdx() * (m / 2) * u], 32 * u);
                        }
                        for (uint32_t group = 0; group < m / 2; group += 32) {
                            uint32_t rb = GetSubBlockIdx() * (m / 2) + group;
                            LocalTensor<float> x(TPosition::VECCALC, (group / 32 % 2) * 65536, 16384);
                            Sync<HardEvent::MTE2_V>();
                            Muls(x, x, float(t->scale), 32 * u);
                            PipeBarrier<PIPE_V>();
                            if (causal) {
                                DataCopy(tmp, x[start], DataCopyParams{32, 16, uint16_t((u - 128) / 8), 0});
                                PipeBarrier<PIPE_V>();
                                Select(tmp, selected[group * 16], tmp, -3.402823466e38f,
                                       SELMODE::VSEL_TENSOR_SCALAR_MODE, 32 * 128);
                                PipeBarrier<PIPE_V>();
                                DataCopy(x[start], tmp, DataCopyParams{32, 16, 0, uint16_t((u - 128) / 8)});
                                PipeBarrier<PIPE_V>();
                            }
                            if (group + 32 < m / 2) {
                                Sync<HardEvent::V_MTE2>();
                                LocalTensor<float> next(TPosition::VECCALC, ((group / 32 + 1) % 2) * 65536,
                                                        16384);
                                DataCopy(next, ws[slot * m * S + (rb + 32) * u], 32 * u);
                            } else if (step + 1 < rounds) {
                                uint32_t nt = Task(step + 1, bid, hs, cores, tiles, first, balance);
                                uint32_t nu = causal ? (nt % tiles + 1) * m : S;
                                uint32_t nslot = (step + 1) % 4;
                                Sync<HardEvent::V_MTE2>();
                                CrossCoreWaitFlag(nslot * 2);
                                LocalTensor<float> next(TPosition::VECCALC, 0, 16384);
                                DataCopy(next, ws[nslot * m * S + GetSubBlockIdx() * (m / 2) * nu], 32 * nu);
                            }
                            uint32_t split = u > 448 ? 16 : 32;
                            SoftMaxTiling st;
                            st.srcM = 32;
                            st.srcK = u;
                            st.srcSize = 32 * u;
                            st.outMaxM = 32;
                            st.outMaxK = 8;
                            st.outMaxSize = 256;
                            st.splitM = split;
                            st.splitK = u;
                            st.splitSize = split * u;
                            st.reduceM = split;
                            st.reduceK = 8;
                            st.reduceSize = split * 8;
                            st.rangeM = 32 / split;
                            st.tailM = 0;
                            st.tailSplitSize = 0;
                            st.tailReduceSize = 0;
                            SoftmaxFlashV2<float, false, false, true, false>(
                                x, sum, br, x, br, sum, br, tmp.ReinterpretCast<uint8_t>(), st,
                                SoftMaxShapeInfo{32, u, 32, u});
                            PipeBarrier<PIPE_V>();
                            Duplicate(br, 1.0f, 32 * 8);
                            PipeBarrier<PIPE_V>();
                            Div(sum, br, sum, 32 * 8);
                            PipeBarrier<PIPE_V>();
                            for (uint32_t col = 0; col < u; col += 64)
                                Mul(x[col], x[col], sum, uint64_t(64), 32,
                                    {1, 1, 0, uint8_t(u / 8), uint8_t(u / 8), 1});
                            PipeBarrier<PIPE_V>();
                            for (uint32_t off = 0; off < 32 * u; off += 8192) {
                                uint32_t count = 32 * u - off;
                                if (count > 8192)
                                    count = 8192;
                                if (pending)
                                    WaitFlag<HardEvent::MTE3_V>(4);
                                Cast(raw, x[off], RoundMode::CAST_RINT, count);
                                PipeBarrier<PIPE_V>();
                                Axpy(x[off], raw, half(-1.0f), count);
                                PipeBarrier<PIPE_V>();
                                Cast(res, x[off], RoundMode::CAST_RINT, count);
                                Sync<HardEvent::V_MTE3>();
                                DataCopy(ph[slot * m * S + rb * u + off], raw, count);
                                DataCopy(pl[slot * m * S + rb * u + off], res, count);
                                SetFlag<HardEvent::MTE3_V>(4);
                                pending = true;
                            }
                            Sync<HardEvent::V_MTE2>();
                        }
                        CrossCoreSetFlag<2, PIPE_MTE3>(slot * 2 + 1);
                    }
                    if (pending)
                        WaitFlag<HardEvent::MTE3_V>(4);
                    return;
                }
                uint32_t rb = GetSubBlockIdx() * (m / 2);
                LocalTensor<float> tmp(TPosition::VECCALC, 147456, 3072);
                LocalTensor<float> sum(TPosition::VECCALC, 159744, 256);
                LocalTensor<float> br(TPosition::VECCALC, 160768, 512);
                LocalTensor<half> raw(TPosition::VECCALC, 98304, 12288);
                LocalTensor<half> res(TPosition::VECCALC, 122880, 12288);
                LocalTensor<half> mb(TPosition::VECCALC, 163840, 12288);
                LocalTensor<uint8_t> selected(TPosition::VECCALC, 162816, 1024);
                if (causal) {
                    auto bits = selected.ReinterpretCast<uint32_t>();
                    for (uint32_t r = 0; r < m / 2; ++r)
                        for (uint32_t j = 0; j < 4; ++j) {
                            uint32_t keep = GetSubBlockIdx() * (m / 2) + r + 1;
                            uint32_t z = keep > j * 32 ? keep - j * 32 : 0;
                            bits.SetValue(r * 4 + j, z >= 32 ? ~uint32_t(0) : (uint32_t(1) << z) - 1);
                        }
                    Sync<HardEvent::S_V>();
                }
                for (uint32_t step = 0; step < rounds; ++step) {
                    uint32_t task = Task(step, bid, hs, cores, tiles, first, balance);
                    uint32_t h = task / tiles;
                    uint32_t start = task % tiles * m;
                    uint32_t slot = step % 4;
                    uint32_t u = causal && !hasMask ? (start + m + n - 1) / n * n : S;
                    rb = GetSubBlockIdx() * (m / 2);
                    if (hasMask)
                        DataCopy(mb, mask[((h / t->heads) * S + start + rb) * S], rows * S);
                    CrossCoreWaitFlag(slot * 2);
                    LocalTensor<float> initial(TPosition::VECCALC, 0, 12288);
                    DataCopy(initial, ws[slot * m * S + rb * u], rows * u);
                    for (uint32_t group = 0; group < m / 2; group += rows) {
                        rb = GetSubBlockIdx() * (m / 2) + group;
                        LocalTensor<float> x(TPosition::VECCALC, (group / rows % 2) * 49152, 12288);
                        Sync<HardEvent::MTE2_V>();
                        Muls(x, x, float(t->scale), rows * u);
                        PipeBarrier<PIPE_V>();
                        if (causal) {
                            DataCopy(tmp, x[start], DataCopyParams{rows, 16, uint16_t((u - 128) / 8), 0});
                            PipeBarrier<PIPE_V>();
                            Select(tmp, selected[group * 16], tmp, -3.402823466e38f,
                                   SELMODE::VSEL_TENSOR_SCALAR_MODE, rows * 128);
                            PipeBarrier<PIPE_V>();
                            DataCopy(x[start], tmp, DataCopyParams{rows, 16, 0, uint16_t((u - 128) / 8)});
                            for (uint32_t col = start + 128; col < u; col += 64)
                                Duplicate(x[col], -3.402823466e38f, uint64_t(64), rows, 1, u / 8);
                            PipeBarrier<PIPE_V>();
                        }
                        if (hasMask) {
                            for (uint32_t r = 0; r < rows; r += 4) {
                                Cast(tmp, mb[r * S], RoundMode::CAST_NONE, 4 * S);
                                PipeBarrier<PIPE_V>();
                                Add(x[r * u], x[r * u], tmp, 4 * S);
                                PipeBarrier<PIPE_V>();
                            }
                            Maxs(x, x, -3.402823466e38f, rows * u);
                            PipeBarrier<PIPE_V>();
                        }
                        if (group + rows < m / 2) {
                            Sync<HardEvent::V_MTE2>();
                            LocalTensor<float> next(TPosition::VECCALC, ((group / rows + 1) % 2) * 49152,
                                                    12288);
                            if (hasMask)
                                DataCopy(mb, mask[((h / t->heads) * S + start + rb + rows) * S], rows * S);
                            DataCopy(next, ws[slot * m * S + (rb + rows) * u], rows * u);
                        }
                        uint32_t width = u / 8;
                        for (uint32_t off = 0; off < rows * u; off += 16320) {
                            uint32_t count = rows * u - off;
                            if (count > 16320)
                                count = 16320;
                            BlockReduceMax(tmp[off / 8], x[off], count / 64, 64, 1, 1, 8);
                        }
                        PipeBarrier<PIPE_V>();
                        if (width > 64) {
                            Max(tmp, tmp, tmp[64], uint64_t(width - 64), rows,
                                {1, 1, 1, uint8_t(width / 8), uint8_t(width / 8), uint8_t(width / 8)});
                            PipeBarrier<PIPE_V>();
                        }
                        WholeReduceMax(sum, tmp, width > 64 ? 64 : width, rows, 1, 1, width / 8,
                                       ReduceOrder::ORDER_ONLY_VALUE);
                        PipeBarrier<PIPE_V>();
                        Brcb(br, sum, rows / 8, {1, 8});
                        PipeBarrier<PIPE_V>();
                        for (uint32_t col = 0; col < u; col += 64)
                            Sub(x[col], x[col], br, uint64_t(64), rows,
                                {1, 1, 0, uint8_t(u / 8), uint8_t(u / 8), 1});
                        PipeBarrier<PIPE_V>();
                        Exp(x, x, rows * u);
                        PipeBarrier<PIPE_V>();
                        for (uint32_t off = 0; off < rows * u; off += 16320) {
                            uint32_t count = rows * u - off;
                            if (count > 16320)
                                count = 16320;
                            BlockReduceSum(tmp[off / 8], x[off], count / 64, 64, 1, 1, 8);
                        }
                        PipeBarrier<PIPE_V>();
                        if (width > 64) {
                            Add(tmp, tmp, tmp[64], uint64_t(width - 64), rows,
                                {1, 1, 1, uint8_t(width / 8), uint8_t(width / 8), uint8_t(width / 8)});
                            PipeBarrier<PIPE_V>();
                        }
                        WholeReduceSum(sum, tmp, width > 64 ? 64 : width, rows, 1, 1, width / 8);
                        Duplicate(sum[128], 1.0f, rows);
                        PipeBarrier<PIPE_V>();
                        Div(sum, sum[128], sum, rows);
                        PipeBarrier<PIPE_V>();
                        Brcb(br, sum, rows / 8, {1, 8});
                        PipeBarrier<PIPE_V>();
                        for (uint32_t col = 0; col < u; col += 64)
                            Mul(x[col], x[col], br, uint64_t(64), rows,
                                {1, 1, 0, uint8_t(u / 8), uint8_t(u / 8), 1});
                        PipeBarrier<PIPE_V>();
                        for (uint32_t off = 0; off < rows * u; off += 12288) {
                            uint32_t count = rows * u - off;
                            if (count > 12288)
                                count = 12288;
                            if (step || group || off)
                                WaitFlag<HardEvent::MTE3_V>(4);
                            Cast(raw, x[off], RoundMode::CAST_RINT, count);
                            PipeBarrier<PIPE_V>();
                            Axpy(x[off], raw, half(-1.0f), count);
                            PipeBarrier<PIPE_V>();
                            Cast(res, x[off], RoundMode::CAST_RINT, count);
                            Sync<HardEvent::V_MTE3>();
                            DataCopy(ph[slot * m * S + rb * u + off], raw, count);
                            DataCopy(pl[slot * m * S + rb * u + off], res, count);
                            SetFlag<HardEvent::MTE3_V>(4);
                        }
                        Sync<HardEvent::V_MTE2>();
                    }
                    CrossCoreSetFlag<2, PIPE_MTE3>(slot * 2 + 1);
                }
                if (rounds)
                    WaitFlag<HardEvent::MTE3_V>(4);
            }
        }
    };
}


namespace DoubleHalfAttention {
    using DirectAttention::Sync;
    template <class T>
    __aicore__ inline void LoadA(LocalTensor<T> dst, LocalTensor<T> src, uint32_t m, uint32_t k) {
        LoadData2DParams p;
        p.repeatTimes = m * k * sizeof(T) / 512;
        p.srcStride = 1;
        LoadData(dst, src, p);
    }

    template <class T>
    __aicore__ inline void LoadV(LocalTensor<T> dst, LocalTensor<T> src, uint32_t k, uint32_t n) {
        if constexpr (IsSameType<T, float>::value) {
            LoadData2dTransposeParams p;
            p.repeatTimes = n / 16;
            p.srcStride = 1;
            p.dstFracGap = n / 16 - 1;
            for (uint32_t i = 0; i < k / 16; ++i)
                LoadDataWithTranspose(dst[i * n * 16], src[i * n * 16], p);
        } else {
            LoadData2DParams p;
            p.repeatTimes = k * n / 256;
            p.srcStride = 1;
            p.ifTranspose = true;
            LoadData(dst, src, p);
        }
    }

    __aicore__ inline uint32_t DescendingQuery(uint32_t first, uint32_t count, uint32_t job, uint32_t tiles) {
        if (job >= count)
            return 0;
        uint32_t high = (first + count) / 2 - first / 2;
        if (job < high)
            return tiles - 1 - ((first | 1) + 2 * job) / 2;
        return (((first + count - 1) & ~uint32_t(1)) - 2 * (job - high)) / 2;
    }

    template <class T> class Kernel {
      public:
        __aicore__ inline void Run(GM_ADDR qq, GM_ADDR kk, GM_ADDR vv, GM_ADDR mm, GM_ADDR oo,
                                   GM_ADDR workspace, GM_ADDR tiling) {
            auto t = (__gm__ FlashAttentionTilingData *)tiling;
            constexpr uint32_t m = 128;
            constexpr uint32_t n = 64;
            constexpr uint32_t rows = 16;
            constexpr bool fp32 = IsSameType<T, float>::value;
            uint32_t s = t->length;
            uint32_t d = t->dim;
            uint32_t heads = t->heads;
            uint32_t cores = t->cores;
            uint32_t tiles = s / m;
            uint32_t tasks = t->batches * heads * tiles;
            uint32_t bid = GetBlockIdx();
            if ASCEND_IS_AIV {
                bid /= 2;
            }
            GlobalTensor<T> q, k, v;
            GlobalTensor<T> out, mask, prob;
            GlobalTensor<float> ws;
            q.SetGlobalBuffer((__gm__ T *)qq);
            k.SetGlobalBuffer((__gm__ T *)kk);
            v.SetGlobalBuffer((__gm__ T *)vv);
            out.SetGlobalBuffer((__gm__ T *)oo);
            mask.SetGlobalBuffer((__gm__ T *)mm);
            uint32_t totalHeads = t->batches * heads;
            uint32_t mainHeads = totalHeads / cores;
            uint32_t tailTasks = (totalHeads - mainHeads * cores) * tiles;
            uint32_t baseCount = tailTasks / cores;
            uint32_t extra = tailTasks % cores;
            uint32_t tailBase = mainHeads * cores * tiles + t->tailStarts[bid];
            uint32_t tailCount = t->tailStarts[bid + 1] - t->tailStarts[bid];
            uint32_t consumed = 0;
            auto ptr = (__gm__ float *)workspace + bid * 1048576;
            ws.SetGlobalBuffer(ptr);
            prob.SetGlobalBuffer((__gm__ T *)ptr);
            q.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            InitSocState();
            if ASCEND_IS_AIC {
                SetHF32Mode(false);
                SetMMRowMajor();
                LocalTensor<half> l1(TPosition::A1, 0, 262144);
                LocalTensor<half> a(TPosition::A2, 0, 32768);
                LocalTensor<half> b(TPosition::B2, 0, 32768);
                LocalTensor<float> c(TPosition::CO1, 0, 32768);
                Nd2NzParams pq;
                pq.ndNum = 8;
                pq.nValue = 16;
                pq.dValue = d;
                pq.srcDValue = d;
                pq.srcNdMatrixStride = 16 * d;
                pq.dstNzC0Stride = 16;
                pq.dstNzNStride = 1;
                pq.dstNzMatrixStride = 16 * d;
                uint32_t resident = s < 896 ? s : 896;
                Nd2NzParams pk = pq;
                pk.ndNum = resident / 64;
                pk.nValue = 64;
                pk.srcNdMatrixStride = 64 * d;
                pk.dstNzC0Stride = 64;
                pk.dstNzMatrixStride = 64 * d;
                auto tailk = pk;
                tailk.ndNum = (s - resident) / 64;
                auto pv = pq;
                pv.ndNum = s / 16;
                auto tailv = pq;
                tailv.ndNum = 4;
                auto pp = pq;
                pp.dValue = 64;
                pp.srcDValue = 64;
                pp.srcNdMatrixStride = 32 * 64;
                pp.dstNzMatrixStride = 16 * 64;
                LoadData2DParams lb;
                lb.repeatTimes = 64;
                lb.srcStride = 1;
                for (uint32_t group = 0; group < mainHeads + 2; ++group) {
                    uint32_t first, count, h;
                    if (group < mainHeads) {
                        h = bid * mainHeads + group;
                        first = 0;
                        count = tiles;
                    } else {
                        if (consumed == tailCount)
                            break;
                        uint32_t task = tailBase + consumed;
                        h = task / tiles;
                        first = task % tiles;
                        count = tailCount - consumed;
                        if (count > tiles - first)
                            count = tiles - first;
                        consumed += count;
                    }
                    uint32_t nextHead = group + 1 < mainHeads  ? bid * mainHeads + group + 1
                                        : consumed < tailCount ? (tailBase + consumed) / tiles
                                                               : totalHeads;
                    uint32_t maxPrefix = t->causal ? (DescendingQuery(first, count, 0, tiles) + 1) * m : s;
                    Sync<HardEvent::MTE1_MTE2>();
                    if (group == 0)
                        DataCopy(l1, k[h * s * d], pk);
                    for (uint32_t job = 0; job < count; ++job) {
                        uint32_t index = first + job;
                        uint32_t start = DescendingQuery(first, count, job, tiles) * m;
                        uint32_t u = t->causal && !t->hasMask ? start + m : s;
                        uint32_t futureU =
                            job + 1 < count
                                ? (t->causal ? (DescendingQuery(first, count, job + 1, tiles) + 1) * m : s)
                                : 0;
                        if (job == 0) {
                            DataCopy(l1[229376], q[(h * s + start) * d], pq);
                            SetFlag<HardEvent::MTE2_MTE1>(2);
                        }
                        WaitFlag<HardEvent::MTE2_MTE1>(2);
                        LoadA(a, l1[229376], m, d);
                        Sync<HardEvent::MTE1_MTE2>();
                        uint32_t nextIndex = first + job + 1;
                        uint32_t nextStart = DescendingQuery(first, count, job + 1, tiles) * m;
                        if (job + 1 < count && u <= resident) {
                            DataCopy(l1[229376], q[(h * s + nextStart) * d], pq);
                            SetFlag<HardEvent::MTE2_MTE1>(2);
                        }
                        if (u > resident)
                            DataCopy(l1[resident * d], k[(h * s + resident) * d], tailk);
                        LoadData(b, l1, lb);
                        Sync<HardEvent::MTE1_M>();
                        for (uint32_t col = 0; col < u; col += 64) {
                            uint32_t tile = col / 64;
                            uint32_t slot = tile % 2;
                            uint32_t qrow = t->causal && col + 64 == u ? 64 : 0;
                            MmadParams mp;
                            mp.m = m - qrow;
                            mp.n = 64;
                            mp.k = d;
                            mp.cmatrixInitVal = true;
                            mp.unitFlag = 3;
                            Mmad(c[tile % 4 * 8192], a[qrow * d], b[slot * 16384], mp);
                            if (col + 64 < u) {
                                if (col + 64 >= resident)
                                    Sync<HardEvent::MTE2_MTE1>();
                                LoadData(b[(1 - slot) * 16384], l1[(col + 64) * d], lb);
                            }
                            if (col >= futureU && col < resident) {
                                Sync<HardEvent::MTE1_MTE2>();
                                DataCopy(l1[col * d], v[(h * s + col) * d], tailv);
                            }
                            if (job + 1 < count && u > resident && col + 64 == u) {
                                Sync<HardEvent::MTE1_MTE2>();
                                DataCopy(l1[229376], q[(h * s + nextStart) * d], pq);
                                SetFlag<HardEvent::MTE2_MTE1>(2);
                            }
                            FixpipeParamsV220 fp;
                            fp.nSize = 64;
                            fp.mSize = m - qrow;
                            fp.srcStride = m - qrow;
                            fp.dstStride = 64;
                            fp.ndNum = 1;
                            fp.unitFlag = 3;
                            Fixpipe<float, float, CFG_ROW_MAJOR>(ws[job * 131072 + col * m + qrow * 64],
                                                                 c[tile % 4 * 8192], fp);
                            Sync<HardEvent::M_MTE1>();
                            Sync<HardEvent::MTE1_M>();
                        }
                        CrossCoreSetFlag<2, PIPE_FIX>(job * 2);
                        Sync<HardEvent::MTE1_MTE2>();
                    }

                    for (uint32_t job = 0; job < count; ++job) {
                        uint32_t index = first + job;
                        uint32_t start = DescendingQuery(first, count, job, tiles) * m;
                        uint32_t u = t->causal ? start + m : s;
                        uint32_t futureU =
                            job + 1 < count
                                ? (t->causal ? (DescendingQuery(first, count, job + 1, tiles) + 1) * m : s)
                                : 0;
                        if (job == 0)
                            CrossCoreWaitFlag(job * 2 + 1);
                        if (job == 0) {
                            DataCopy(l1[229376], prob[job * 262144], pp);
                            DataCopy(l1[237568], prob[job * 262144 + 1024], pp);
                            Sync<HardEvent::MTE2_MTE1>();
                            LoadA(a, l1[229376], m, 64);
                            LoadA(a[8192], l1[237568], m, 64);
                            LoadV(b, l1, 64, d);
                        }
                        Sync<HardEvent::MTE1_MTE2>();
                        if (64 < u) {
                            DataCopy(l1[245760], prob[job * 262144 + 64 * m * 2], pp);
                            DataCopy(l1[253952], prob[job * 262144 + 64 * m * 2 + 1024], pp);
                        }
                        Sync<HardEvent::MTE1_M>();
                        if (job == 0 && nextHead < totalHeads && maxPrefix < resident) {
                            auto rest = pk;
                            rest.ndNum = (resident - maxPrefix) / 64;
                            DataCopy(l1[maxPrefix * d], k[(nextHead * s + maxPrefix) * d], rest);
                        }
                        for (uint32_t col = 0; col < u; col += 64) {
                            uint32_t tile = col / 64;
                            uint32_t slot = tile % 2;
                            for (uint32_t part = 0; part < 2; ++part) {
                                MmadParams mp;
                                mp.m = m / 2;
                                mp.n = d;
                                mp.k = 64;
                                mp.cmatrixInitVal = col == 0 && part == 0;
                                if (!t->causal || col + 64 < u) {
                                    mp.unitFlag = col + (t->causal ? 128 : 64) == u && part == 1 ? 3 : 2;
                                    Mmad(c, a[slot * 16384 + part * 8192], b[slot * 16384], mp);
                                }
                                mp.unitFlag = col + 64 == u && part == 1 ? 3 : 2;
                                Mmad(c[m / 2 * d], a[slot * 16384 + part * 8192 + m / 2 * 64],
                                     b[slot * 16384], mp);
                            }
                            if (col + 64 < u) {
                                Sync<HardEvent::MTE2_MTE1>();
                                LoadA(a[(1 - slot) * 16384], l1[229376 + (1 - slot) * 16384], m, 64);
                                LoadA(a[(1 - slot) * 16384 + 8192], l1[237568 + (1 - slot) * 16384], m, 64);
                                if (col + 64 >= 896) {
                                    Sync<HardEvent::MTE1_MTE2>();
                                    DataCopy(l1[(col + 64) * d], v[(h * s + col + 64) * d], tailv);
                                    Sync<HardEvent::MTE2_MTE1>();
                                }
                                LoadV(b[(1 - slot) * 16384], l1[(col + 64) * d], 64, d);
                                Sync<HardEvent::MTE1_MTE2>();
                                if (col + 128 < u) {
                                    DataCopy(l1[229376 + slot * 16384],
                                             prob[job * 262144 + (col + 128) * m * 2], pp);
                                    DataCopy(l1[237568 + slot * 16384],
                                             prob[job * 262144 + (col + 128) * m * 2 + 1024], pp);
                                }
                            }
                            if (job + 1 < count && col + 128 == u) {
                                CrossCoreWaitFlag((job + 1) * 2 + 1);
                                Sync<HardEvent::MTE1_MTE2>();
                                DataCopy(l1[229376], prob[(job + 1) * 262144], pp);
                                DataCopy(l1[237568], prob[(job + 1) * 262144 + 1024], pp);
                                SetFlag<HardEvent::MTE2_MTE1>(3);
                            }
                            if (job + 1 < count && col + 64 == u) {
                                WaitFlag<HardEvent::MTE2_MTE1>(3);
                                LoadA(a, l1[229376], m, 64);
                                LoadA(a[8192], l1[237568], m, 64);
                                LoadV(b, l1, 64, d);
                            }
                            if (nextHead < totalHeads && col < resident && col >= futureU) {
                                Sync<HardEvent::MTE1_MTE2>();
                                auto one = pk;
                                one.ndNum = 1;
                                DataCopy(l1[col * d], k[(nextHead * s + col) * d], one);
                            }
                            Sync<HardEvent::M_MTE1>();
                            Sync<HardEvent::MTE1_M>();
                        }
                        FixpipeParamsV220 fp;
                        fp.nSize = d;
                        fp.mSize = m / 2;
                        fp.srcStride = m / 2;
                        fp.dstStride = d;
                        fp.ndNum = 1;
                        fp.unitFlag = 3;
                        fp.quantPre = QuantMode_t::F322F16;
                        Fixpipe<half, float, CFG_ROW_MAJOR>(out[(h * s + start) * d], c, fp);
                        Fixpipe<half, float, CFG_ROW_MAJOR>(out[(h * s + start + m / 2) * d], c[m / 2 * d],
                                                            fp);
                        Sync<HardEvent::MTE1_MTE2>();
                    }
                }

                Sync<HardEvent::FIX_M>();
            } else {
                uint32_t rb = GetSubBlockIdx() * rows;
                LocalTensor<float> storage(TPosition::VECCALC, 0, 32768);
                LocalTensor<float> tmp(TPosition::VECCALC, 131072, 8192);
                LocalTensor<float> sum(TPosition::VECCALC, 180224, 256);
                LocalTensor<float> br(TPosition::VECCALC, 181248, 1024);
                LocalTensor<float> back(TPosition::VECCALC, 131072, 8192);
                LocalTensor<T> raw(TPosition::VECCALC, 163840, 8192);
                LocalTensor<half> lo(TPosition::VECCALC, 131072, 16384);
                LocalTensor<uint8_t> selected(TPosition::VECCALC, 185344, 512);
                auto bits = selected.ReinterpretCast<uint32_t>();
                for (uint32_t r = 0; r < 64; ++r) {
                    uint32_t keep = r + 1;
                    bits.SetValue(r * 2, keep >= 32 ? ~uint32_t(0) : (uint32_t(1) << keep) - 1);
                    bits.SetValue(r * 2 + 1, keep <= 32   ? 0
                                             : keep == 64 ? ~uint32_t(0)
                                                          : (uint32_t(1) << (keep - 32)) - 1);
                }
                Sync<HardEvent::S_V>();
                for (uint32_t group = 0; group < mainHeads + 2; ++group) {
                    uint32_t first, count, h;
                    if (group < mainHeads) {
                        h = bid * mainHeads + group;
                        first = 0;
                        count = tiles;
                    } else {
                        if (consumed == tailCount)
                            break;
                        uint32_t task = tailBase + consumed;
                        h = task / tiles;
                        first = task % tiles;
                        count = tailCount - consumed;
                        if (count > tiles - first)
                            count = tiles - first;
                        consumed += count;
                    }
                    for (uint32_t job = 0; job < count; ++job) {
                        uint32_t index = first + job;
                        uint32_t start = DescendingQuery(first, count, job, tiles) * m;
                        uint32_t u = t->causal ? start + m : s;
                        uint32_t futureU =
                            job + 1 < count
                                ? (t->causal ? (DescendingQuery(first, count, job + 1, tiles) + 1) * m : s)
                                : 0;
                        CrossCoreWaitFlag(job * 2);
                        uint32_t fullU = u;
                        uint32_t rows = fullU <= 512 ? 32 : 16;
                        rb = GetSubBlockIdx() * rows;
                        DataCopyPad(storage, ws[job * 131072 + GetSubBlockIdx() * rows * n],
                                    DataCopyExtParams{uint16_t(u / n - (t->causal ? 1 : 0)), rows * n * 4,
                                                      (m - rows) * n * 4, 0, 0},
                                    DataCopyPadExtParams<float>{false, 0, 0, 0});
                        SetFlag<HardEvent::MTE2_V>(2);
                        for (uint32_t segment = 0; segment < 64 / rows; ++segment) {
                            rb = GetSubBlockIdx() * rows + segment * 2 * rows;
                            uint32_t u = fullU - (t->causal && rb < 64 ? n : 0);
                            auto x = storage[(segment % 2) * 16384];
                            WaitFlag<HardEvent::MTE2_V>(2);
                            if (segment + 1 < 64 / rows) {
                                Sync<HardEvent::MTE3_MTE2>();
                                DataCopyPad(
                                    storage[((segment + 1) % 2) * 16384],
                                    ws[job * 131072 + (rb + 2 * rows) * n],
                                    DataCopyExtParams{
                                        uint16_t(fullU / n - (t->causal && rb + 2 * rows < 64 ? 1 : 0)),
                                        rows * n * 4, (m - rows) * n * 4, 0, 0},
                                    DataCopyPadExtParams<float>{false, 0, 0, 0});
                                SetFlag<HardEvent::MTE2_V>(2);
                            }
                            Muls(x, x, float(t->scale), rows * u);
                            PipeBarrier<PIPE_V>();
                            if (t->hasMask) {
                                for (uint32_t col = 0; col < u; col += n) {
                                    DataCopyPad(raw, mask[((h / heads) * s + start + rb) * s + col],
                                                DataCopyExtParams{uint16_t(rows), n * sizeof(T),
                                                                  (s - n) * sizeof(T), 0, 0},
                                                DataCopyPadExtParams<T>{false, 0, 0, 0});
                                    Sync<HardEvent::MTE2_V>();
                                    if constexpr (fp32)
                                        Add(x[col * rows], x[col * rows], raw, rows * n);
                                    else {
                                        Cast(tmp, raw, RoundMode::CAST_NONE, rows * n);
                                        PipeBarrier<PIPE_V>();
                                        Add(x[col * rows], x[col * rows], tmp, rows * n);
                                    }
                                    Sync<HardEvent::V_MTE2>();
                                }
                                Maxs(x, x, -3.402823466e38f, rows * u);
                                PipeBarrier<PIPE_V>();
                            }
                            if (t->causal) {
                                Select(x[(start + (rb / 64) * 64) * rows], selected[(rb % 64) * 8],
                                       x[(start + (rb / 64) * 64) * rows], -3.402823466e38f,
                                       SELMODE::VSEL_TENSOR_SCALAR_MODE, rows * n);
                                if (start + (rb / 64) * 64 + n < u)
                                    Duplicate(x[(start + (rb / 64) * 64 + n) * rows], -3.402823466e38f,
                                              (u - start - (rb / 64) * 64 - n) * rows);
                                PipeBarrier<PIPE_V>();
                            }
                            uint32_t extentMax = (u / n / 2) * n;
                            if (!extentMax) {
                                DataCopy(tmp, x, rows * n);
                                PipeBarrier<PIPE_V>();
                            } else {
                                Max(tmp, x, x[extentMax * rows], extentMax * rows);
                                PipeBarrier<PIPE_V>();
                                if (u > 2 * extentMax) {
                                    Max(tmp, tmp, x[2 * extentMax * rows], rows * n);
                                    PipeBarrier<PIPE_V>();
                                }
                            }
                            while (extentMax > n) {
                                uint32_t half = ((extentMax / n + 1) / 2) * n;
                                Max(tmp, tmp, tmp[half * rows], (extentMax - half) * rows);
                                PipeBarrier<PIPE_V>();
                                extentMax = half;
                            }
                            WholeReduceMax(sum, tmp, n, rows, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                            PipeBarrier<PIPE_V>();
                            Brcb(br, sum, rows / 8, {1, 8});
                            PipeBarrier<PIPE_V>();
                            for (uint32_t col = 0; col < u; col += n)
                                Sub(x[col * rows], x[col * rows], br, uint64_t(n), rows, {1, 1, 0, 8, 8, 1});
                            PipeBarrier<PIPE_V>();
                            Exp(x, x, rows * u);
                            PipeBarrier<PIPE_V>();
                            uint32_t extentAdd = (u / n / 2) * n;
                            if (!extentAdd) {
                                DataCopy(tmp, x, rows * n);
                                PipeBarrier<PIPE_V>();
                            } else {
                                Add(tmp, x, x[extentAdd * rows], extentAdd * rows);
                                PipeBarrier<PIPE_V>();
                                if (u > 2 * extentAdd) {
                                    Add(tmp, tmp, x[2 * extentAdd * rows], rows * n);
                                    PipeBarrier<PIPE_V>();
                                }
                            }
                            while (extentAdd > n) {
                                uint32_t half = ((extentAdd / n + 1) / 2) * n;
                                Add(tmp, tmp, tmp[half * rows], (extentAdd - half) * rows);
                                PipeBarrier<PIPE_V>();
                                extentAdd = half;
                            }
                            WholeReduceSum(sum, tmp, n, rows, 1, 1, 8);
                            Duplicate(sum[128], 1.0f, rows);
                            PipeBarrier<PIPE_V>();
                            Div(sum, sum[128], sum, rows);
                            PipeBarrier<PIPE_V>();
                            Brcb(br, sum, rows / 8, {1, 8});
                            PipeBarrier<PIPE_V>();
                            for (uint32_t col = 0; col < u; col += n)
                                Mul(x[col * rows], x[col * rows], br, uint64_t(n), rows, {1, 1, 0, 8, 8, 1});
                            PipeBarrier<PIPE_V>();
                            for (uint32_t col = 0; col < u; col += 8192 / rows) {
                                uint32_t width = u - col < 8192 / rows ? u - col : 8192 / rows;
                                Cast(raw, x[col * rows], RoundMode::CAST_RINT, rows * width);
                                PipeBarrier<PIPE_V>();
                                Cast(back, raw, RoundMode::CAST_NONE, rows * width);
                                PipeBarrier<PIPE_V>();
                                Sub(x[col * rows], x[col * rows], back, rows * width);
                                PipeBarrier<PIPE_V>();
                                Cast(lo, x[col * rows], RoundMode::CAST_RINT, rows * width);
                                PipeBarrier<PIPE_V>();
                                auto packed = x[col * rows].ReinterpretCast<half>();
                                DataCopyParams pack;
                                pack.blockCount = width / n * (rows / 16);
                                pack.blockLen = 64;
                                pack.srcStride = 0;
                                pack.dstStride = 64;
                                DataCopy(packed, raw, pack);
                                DataCopy(packed[1024], lo, pack);
                                Sync<HardEvent::V_MTE3>();
                                DataCopyPad(prob[job * 262144 + col * m * 2 + rb * n * 2], packed,
                                            DataCopyExtParams{uint16_t(width / n), rows * n * 4, 0,
                                                              (m - rows) * n * 4, 0});
                            }
                            if (u < fullU) {
                                Duplicate(x[u * rows], 0.0f, rows * n);
                                Sync<HardEvent::V_MTE3>();
                                DataCopy(prob[job * 262144 + u * m * 2 + rb * n * 2],
                                         x[u * rows].ReinterpretCast<half>(), rows * n * 2);
                            }
                        }
                        CrossCoreSetFlag<2, PIPE_MTE3>(job * 2 + 1);
                        Sync<HardEvent::MTE3_MTE2>();
                    }
                }
            }
        }
    };
}


namespace HeadPipelineHalfAttention {
    using DirectAttention::Sync;
    template <class T>
    __aicore__ inline void LoadA(LocalTensor<T> dst, LocalTensor<T> src, uint32_t m, uint32_t k) {
        LoadData2DParams p;
        p.repeatTimes = m * k * sizeof(T) / 512;
        p.srcStride = 1;
        LoadData(dst, src, p);
    }

    template <class T>
    __aicore__ inline void LoadV(LocalTensor<T> dst, LocalTensor<T> src, uint32_t k, uint32_t n) {
        if constexpr (IsSameType<T, float>::value) {
            LoadData2dTransposeParams p;
            p.repeatTimes = n / 16;
            p.srcStride = 1;
            p.dstFracGap = n / 16 - 1;
            for (uint32_t i = 0; i < k / 16; ++i)
                LoadDataWithTranspose(dst[i * n * 16], src[i * n * 16], p);
        } else {
            LoadData2DParams p;
            p.repeatTimes = k * n / 256;
            p.srcStride = 1;
            p.ifTranspose = true;
            LoadData(dst, src, p);
        }
    }

    __aicore__ inline uint32_t DescendingQuery(uint32_t first, uint32_t count, uint32_t job, uint32_t tiles) {
        return job < count ? (first >> (job * 4)) & 15 : 0;
    }

    template <class T> class Kernel {
        static constexpr uint32_t m = 128, n = 64, rows = 16;
        static constexpr bool fp32 = IsSameType<T, float>::value;
        __gm__ FlashAttentionTilingData *t;
        __gm__ float *ptr;
        GlobalTensor<T> q, k, v;
        GlobalTensor<T> out, mask, prob;
        GlobalTensor<float> ws;
        uint32_t s, d, heads, cores, tiles, bid, totalHeads, mainHeads, tailBase, tailCount;
        struct Group {
            uint32_t h, first, count;
        };

        __aicore__ inline Group Describe(uint32_t group) {
            if (group < mainHeads)
                return {bid * mainHeads + group, 0x01234567u >> ((8 - tiles) * 4), tiles};
            uint32_t index = bid * 3 + group - mainHeads;
            uint32_t meta = t->tailHeads[index];
            return {meta >> 4, t->tailQueries[index], meta & 15};
        }

        __aicore__ inline uint32_t Groups() {
            return mainHeads + tailCount;
        }

        __aicore__ inline uint32_t SlotFloats() {
            return t->causal ? tiles * (tiles + 1) / 2 * m * m : tiles * m * s;
        }

        __aicore__ inline uint32_t ScoreOffset(uint32_t first, uint32_t count, uint32_t job) {
            uint32_t offset = 0;
            for (uint32_t j = 0; j < job; ++j)
                offset += m * (t->causal ? (DescendingQuery(first, count, j, tiles) + 1) * m : s);
            return offset;
        }

        __aicore__ inline void SelectWorkspace(uint32_t group) {
            uint32_t base = (group % 2) * SlotFloats();
            ws.SetGlobalBuffer(ptr + base);
            prob.SetGlobalBuffer((__gm__ T *)(ptr + base));
        }

        __aicore__ inline void ReplaceInput(uint32_t h, bool key, uint32_t col, uint32_t width) {
            if (h >= totalHeads || width == 0)
                return;
            LocalTensor<T> l1(TPosition::A1, 0, 262144);
            Nd2NzParams p;
            p.ndNum = key ? width / 64 : width / 16;
            p.nValue = key ? 64 : 16;
            p.dValue = d;
            p.srcDValue = d;
            p.srcNdMatrixStride = (key ? 64 : 16) * d;
            p.dstNzC0Stride = key ? 64 : 16;
            p.dstNzNStride = 1;
            p.dstNzMatrixStride = (key ? 64 : 16) * d;
            if (key) {
                k.SetL2CacheHint(h < mainHeads * cores ? CacheMode::CACHE_MODE_DISABLE
                                                       : CacheMode::CACHE_MODE_NORMAL);
                DataCopy(l1[col * d], k[(h * s + col) * d], p);
            } else
                DataCopy(l1[col * d], v[(h * s + col) * d], p);
        }

        __aicore__ inline void Score(uint32_t group, uint32_t replacement, bool key, bool initial) {
            LocalTensor<half> l1(TPosition::A1, 0, 262144);
            LocalTensor<half> a(TPosition::A2, 0, 32768);
            LocalTensor<half> b(TPosition::B2, 0, 32768);
            LocalTensor<float> c(TPosition::CO1, 0, 32768);
            Nd2NzParams pq;
            pq.ndNum = 8;
            pq.nValue = 16;
            pq.dValue = d;
            pq.srcDValue = d;
            pq.srcNdMatrixStride = 16 * d;
            pq.dstNzC0Stride = 16;
            pq.dstNzNStride = 1;
            pq.dstNzMatrixStride = 16 * d;
            uint32_t resident = s < 896 ? s : 896;
            Nd2NzParams pk = pq;
            pk.ndNum = resident / 64;
            pk.nValue = 64;
            pk.srcNdMatrixStride = 64 * d;
            pk.dstNzC0Stride = 64;
            pk.dstNzMatrixStride = 64 * d;
            auto tailk = pk;
            tailk.ndNum = (s - resident) / 64;
            auto pv = pq;
            pv.ndNum = s / 16;
            auto tailv = pq;
            tailv.ndNum = 4;
            auto pp = pq;
            pp.dValue = 64;
            pp.srcDValue = 64;
            pp.srcNdMatrixStride = 32 * 64;
            pp.dstNzMatrixStride = 16 * 64;
            LoadData2DParams lb;
            lb.repeatTimes = 64;
            lb.srcStride = 1;
            auto info = Describe(group);
            uint32_t h = info.h;
            uint32_t first = info.first;
            uint32_t count = info.count;
            uint32_t maxPrefix = t->causal ? (DescendingQuery(first, count, 0, tiles) + 1) * m : s;
            SelectWorkspace(group);
            Sync<HardEvent::MTE1_MTE2>();
            if (initial)
                ReplaceInput(h, true, 0, resident);
            if (maxPrefix < resident)
                ReplaceInput(replacement, key, maxPrefix, resident - maxPrefix);
            for (uint32_t job = 0; job < count; ++job) {
                uint32_t jobBase = ScoreOffset(first, count, job);
                uint32_t index = first + job;
                uint32_t start = DescendingQuery(first, count, job, tiles) * m;
                uint32_t u = t->causal && !t->hasMask ? start + m : s;
                uint32_t futureU =
                    job + 1 < count
                        ? (t->causal ? (DescendingQuery(first, count, job + 1, tiles) + 1) * m : s)
                        : 0;
                if (job == 0) {
                    DataCopy(l1[229376], q[(h * s + start) * d], pq);
                    SetFlag<HardEvent::MTE2_MTE1>(2);
                }
                WaitFlag<HardEvent::MTE2_MTE1>(2);
                LoadA(a, l1[229376], m, d);
                Sync<HardEvent::MTE1_MTE2>();
                uint32_t nextIndex = first + job + 1;
                uint32_t nextStart = DescendingQuery(first, count, job + 1, tiles) * m;
                if (job + 1 < count && u <= resident) {
                    DataCopy(l1[229376], q[(h * s + nextStart) * d], pq);
                    SetFlag<HardEvent::MTE2_MTE1>(2);
                }
                if (u > resident) {
                    k.SetL2CacheHint(h < mainHeads * cores ? CacheMode::CACHE_MODE_DISABLE
                                                           : CacheMode::CACHE_MODE_NORMAL);
                    DataCopy(l1[resident * d], k[(h * s + resident) * d], tailk);
                }
                LoadData(b, l1, lb);
                SetFlag<HardEvent::MTE1_M>(2);
                for (uint32_t col = 0; col < u; col += 64) {
                    uint32_t tile = col / 64;
                    uint32_t slot = tile % 2;
                    WaitFlag<HardEvent::MTE1_M>(event_t(2 + slot));
                    uint32_t qrow = t->causal && col + 64 == u ? 64 : 0;
                    MmadParams mp;
                    mp.m = m - qrow;
                    mp.n = 64;
                    mp.k = d;
                    mp.cmatrixInitVal = true;
                    mp.unitFlag = 3;
                    Mmad(c[tile % 4 * 8192], a[qrow * d], b[slot * 16384], mp);
                    SetFlag<HardEvent::M_MTE1>(event_t(2 + slot));
                    if (col + 64 < u) {
                        if (col + 64 >= resident)
                            Sync<HardEvent::MTE2_MTE1>();
                        if (tile)
                            WaitFlag<HardEvent::M_MTE1>(event_t(3 - slot));
                        LoadData(b[(1 - slot) * 16384], l1[(col + 64) * d], lb);
                        SetFlag<HardEvent::MTE1_M>(event_t(3 - slot));
                    }
                    if (col >= futureU && col < resident) {
                        Sync<HardEvent::MTE1_MTE2>();
                        ReplaceInput(replacement, key, col, 64);
                    }
                    if (job + 1 < count && u > resident && col + 64 == u) {
                        Sync<HardEvent::MTE1_MTE2>();
                        DataCopy(l1[229376], q[(h * s + nextStart) * d], pq);
                        SetFlag<HardEvent::MTE2_MTE1>(2);
                    }
                    FixpipeParamsV220 fp;
                    fp.nSize = 64;
                    fp.mSize = m - qrow;
                    fp.srcStride = m - qrow;
                    fp.dstStride = 64;
                    fp.ndNum = 1;
                    fp.unitFlag = 3;
                    Fixpipe<float, float, CFG_ROW_MAJOR>(ws[jobBase + col * m + qrow * 64],
                                                         c[tile % 4 * 8192], fp);
                }
                CrossCoreSetFlag<2, PIPE_FIX>(job * 2);
                WaitFlag<HardEvent::M_MTE1>(2);
                WaitFlag<HardEvent::M_MTE1>(3);
                Sync<HardEvent::MTE1_MTE2>();
            }
        }

        __aicore__ inline void Product(uint32_t group, uint32_t replacement, bool key) {
            LocalTensor<half> l1(TPosition::A1, 0, 262144);
            LocalTensor<half> a(TPosition::A2, 0, 32768);
            LocalTensor<half> b(TPosition::B2, 0, 32768);
            LocalTensor<float> c(TPosition::CO1, 0, 32768);
            Nd2NzParams pq;
            pq.ndNum = 8;
            pq.nValue = 16;
            pq.dValue = d;
            pq.srcDValue = d;
            pq.srcNdMatrixStride = 16 * d;
            pq.dstNzC0Stride = 16;
            pq.dstNzNStride = 1;
            pq.dstNzMatrixStride = 16 * d;
            uint32_t resident = s < 896 ? s : 896;
            Nd2NzParams pk = pq;
            pk.ndNum = resident / 64;
            pk.nValue = 64;
            pk.srcNdMatrixStride = 64 * d;
            pk.dstNzC0Stride = 64;
            pk.dstNzMatrixStride = 64 * d;
            auto tailk = pk;
            tailk.ndNum = (s - resident) / 64;
            auto pv = pq;
            pv.ndNum = s / 16;
            auto tailv = pq;
            tailv.ndNum = 4;
            auto pp = pq;
            pp.dValue = 64;
            pp.srcDValue = 64;
            pp.srcNdMatrixStride = 32 * 64;
            pp.dstNzMatrixStride = 16 * 64;
            LoadData2DParams lb;
            lb.repeatTimes = 64;
            lb.srcStride = 1;
            auto info = Describe(group);
            uint32_t h = info.h;
            uint32_t first = info.first;
            uint32_t count = info.count;
            uint32_t maxPrefix = t->causal ? (DescendingQuery(first, count, 0, tiles) + 1) * m : s;
            SelectWorkspace(group);

            for (uint32_t job = 0; job < count; ++job) {
                uint32_t jobBase = ScoreOffset(first, count, job);
                uint32_t index = first + job;
                uint32_t start = DescendingQuery(first, count, job, tiles) * m;
                uint32_t u = t->causal ? start + m : s;
                uint32_t futureU =
                    job + 1 < count
                        ? (t->causal ? (DescendingQuery(first, count, job + 1, tiles) + 1) * m : s)
                        : 0;
                if (job == 0)
                    CrossCoreWaitFlag(job * 2 + 1);
                if (job == 0) {
                    DataCopy(l1[229376], prob[jobBase * 2], pp);
                    DataCopy(l1[237568], prob[jobBase * 2 + 1024], pp);
                    Sync<HardEvent::MTE2_MTE1>();
                    LoadA(a, l1[229376], m, 64);
                    LoadA(a[8192], l1[237568], m, 64);
                    LoadV(b, l1, 64, d);
                    SetFlag<HardEvent::MTE1_M>(2);
                }
                Sync<HardEvent::MTE1_MTE2>();
                if (64 < u) {
                    DataCopy(l1[245760], prob[jobBase * 2 + 64 * m * 2], pp);
                    DataCopy(l1[253952], prob[jobBase * 2 + 64 * m * 2 + 1024], pp);
                }
                if (job == 0 && replacement < totalHeads && maxPrefix < resident)
                    ReplaceInput(replacement, key, maxPrefix, resident - maxPrefix);
                for (uint32_t col = 0; col < u; col += 64) {
                    uint32_t tile = col / 64;
                    uint32_t slot = tile % 2;
                    WaitFlag<HardEvent::MTE1_M>(event_t(2 + slot));
                    for (uint32_t part = 0; part < 2; ++part) {
                        MmadParams mp;
                        mp.m = m / 2;
                        mp.n = d;
                        mp.k = 64;
                        mp.cmatrixInitVal = col == 0 && part == 0;
                        if (!t->causal || col + 64 < u) {
                            mp.unitFlag = col + (t->causal ? 128 : 64) == u && part == 1 ? 3 : 2;
                            Mmad(c, a[slot * 16384 + part * 8192], b[slot * 16384], mp);
                        }
                        mp.unitFlag = col + 64 == u && part == 1 ? 3 : 2;
                        Mmad(c[m / 2 * d], a[slot * 16384 + part * 8192 + m / 2 * 64], b[slot * 16384], mp);
                    }
                    SetFlag<HardEvent::M_MTE1>(event_t(2 + slot));
                    if (col + 64 < u) {
                        Sync<HardEvent::MTE2_MTE1>();
                        if (tile)
                            WaitFlag<HardEvent::M_MTE1>(event_t(3 - slot));
                        LoadA(a[(1 - slot) * 16384], l1[229376 + (1 - slot) * 16384], m, 64);
                        LoadA(a[(1 - slot) * 16384 + 8192], l1[237568 + (1 - slot) * 16384], m, 64);
                        if (col + 64 >= 896) {
                            Sync<HardEvent::MTE1_MTE2>();
                            DataCopy(l1[(col + 64) * d], v[(h * s + col + 64) * d], tailv);
                            Sync<HardEvent::MTE2_MTE1>();
                        }
                        LoadV(b[(1 - slot) * 16384], l1[(col + 64) * d], 64, d);
                        SetFlag<HardEvent::MTE1_M>(event_t(3 - slot));
                        Sync<HardEvent::MTE1_MTE2>();
                        if (col + 128 < u) {
                            DataCopy(l1[229376 + slot * 16384], prob[jobBase * 2 + (col + 128) * m * 2], pp);
                            DataCopy(l1[237568 + slot * 16384],
                                     prob[jobBase * 2 + (col + 128) * m * 2 + 1024], pp);
                        }
                    }
                    if (job + 1 < count && col + 128 == u) {
                        CrossCoreWaitFlag((job + 1) * 2 + 1);
                        Sync<HardEvent::MTE1_MTE2>();
                        DataCopy(l1[229376], prob[(jobBase + u * m) * 2], pp);
                        DataCopy(l1[237568], prob[(jobBase + u * m) * 2 + 1024], pp);
                        SetFlag<HardEvent::MTE2_MTE1>(3);
                    }
                    if (job + 1 < count && col + 64 == u) {
                        WaitFlag<HardEvent::MTE2_MTE1>(3);
                        WaitFlag<HardEvent::M_MTE1>(2);
                        LoadA(a, l1[229376], m, 64);
                        LoadA(a[8192], l1[237568], m, 64);
                        LoadV(b, l1, 64, d);
                        SetFlag<HardEvent::MTE1_M>(2);
                    }
                    if (replacement < totalHeads && col < resident && col >= futureU) {
                        Sync<HardEvent::MTE1_MTE2>();
                        ReplaceInput(replacement, key, col, 64);
                    }
                }
                if (job + 1 == count)
                    WaitFlag<HardEvent::M_MTE1>(2);
                WaitFlag<HardEvent::M_MTE1>(3);
                FixpipeParamsV220 fp;
                fp.nSize = d;
                fp.mSize = m / 2;
                fp.srcStride = m / 2;
                fp.dstStride = d;
                fp.ndNum = 1;
                fp.unitFlag = 3;
                fp.quantPre = QuantMode_t::F322F16;
                Fixpipe<half, float, CFG_ROW_MAJOR>(out[(h * s + start) * d], c, fp);
                Fixpipe<half, float, CFG_ROW_MAJOR>(out[(h * s + start + m / 2) * d], c[m / 2 * d], fp);
                Sync<HardEvent::MTE1_MTE2>();
            }
        }

      public:
        __aicore__ inline void Run(GM_ADDR qq, GM_ADDR kk, GM_ADDR vv, GM_ADDR mm, GM_ADDR oo,
                                   GM_ADDR workspace, GM_ADDR tiling) {
            t = (__gm__ FlashAttentionTilingData *)tiling;
            s = t->length;
            d = t->dim;
            heads = t->heads;
            cores = t->cores;
            tiles = s / m;
            bid = GetBlockIdx();
            if ASCEND_IS_AIV {
                bid /= 2;
            }
            totalHeads = t->batches * heads;
            mainHeads = totalHeads / cores;
            tailBase = 0;
            tailCount = t->tailStarts[bid];
            uint32_t consumed = 0;
            q.SetGlobalBuffer((__gm__ T *)qq);
            k.SetGlobalBuffer((__gm__ T *)kk);
            v.SetGlobalBuffer((__gm__ T *)vv);
            out.SetGlobalBuffer((__gm__ T *)oo);
            mask.SetGlobalBuffer((__gm__ T *)mm);
            ptr = (__gm__ float *)workspace + bid * 2 * SlotFloats();
            q.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            k.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            out.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            InitSocState();
            if ASCEND_IS_AIC {
                SetHF32Mode(false);
                SetMMRowMajor();
                uint32_t groups = Groups();
                Score(0, Describe(groups > 1 ? 1 : 0).h, groups > 1, true);
                for (uint32_t group = 1; group < groups; ++group) {
                    Score(group, Describe(group - 1).h, false, false);
                    Product(group - 1, Describe(group + 1 < groups ? group + 1 : group).h,
                            group + 1 < groups);
                }
                Product(groups - 1, totalHeads, false);
                Sync<HardEvent::FIX_M>();
            } else {
                uint32_t rb = GetSubBlockIdx() * rows;
                LocalTensor<float> storage(TPosition::VECCALC, 0, 32768);
                LocalTensor<float> tmp(TPosition::VECCALC, 131072, 8192);
                LocalTensor<float> sum(TPosition::VECCALC, 180224, 256);
                LocalTensor<float> br(TPosition::VECCALC, 181248, 1024);
                LocalTensor<float> back(TPosition::VECCALC, 131072, 8192);
                LocalTensor<T> raw(TPosition::VECCALC, 163840, 8192);
                LocalTensor<half> lo(TPosition::VECCALC, 131072, 16384);
                LocalTensor<uint8_t> selected(TPosition::VECCALC, 185344, 512);
                auto bits = selected.ReinterpretCast<uint32_t>();
                for (uint32_t r = 0; r < 64; ++r) {
                    uint32_t keep = r + 1;
                    bits.SetValue(r * 2, keep >= 32 ? ~uint32_t(0) : (uint32_t(1) << keep) - 1);
                    bits.SetValue(r * 2 + 1, keep <= 32   ? 0
                                             : keep == 64 ? ~uint32_t(0)
                                                          : (uint32_t(1) << (keep - 32)) - 1);
                }
                Sync<HardEvent::S_V>();
                for (uint32_t group = 0; group < Groups(); ++group) {
                    auto info = Describe(group);
                    uint32_t first = info.first;
                    uint32_t count = info.count;
                    uint32_t h = info.h;
                    SelectWorkspace(group);
                    for (uint32_t job = 0; job < count; ++job) {
                        uint32_t jobBase = ScoreOffset(first, count, job);
                        uint32_t index = first + job;
                        uint32_t start = DescendingQuery(first, count, job, tiles) * m;
                        uint32_t u = t->causal ? start + m : s;
                        uint32_t futureU =
                            job + 1 < count
                                ? (t->causal ? (DescendingQuery(first, count, job + 1, tiles) + 1) * m : s)
                                : 0;
                        CrossCoreWaitFlag(job * 2);
                        uint32_t fullU = u;
                        uint32_t rows = fullU <= 512 ? 32 : 16;
                        rb = GetSubBlockIdx() * rows;
                        DataCopyPad(storage, ws[jobBase + GetSubBlockIdx() * rows * n],
                                    DataCopyExtParams{uint16_t(u / n - (t->causal ? 1 : 0)), rows * n * 4,
                                                      (m - rows) * n * 4, 0, 0},
                                    DataCopyPadExtParams<float>{false, 0, 0, 0});
                        SetFlag<HardEvent::MTE2_V>(2);
                        for (uint32_t segment = 0; segment < 64 / rows; ++segment) {
                            rb = GetSubBlockIdx() * rows + segment * 2 * rows;
                            uint32_t u = fullU - (t->causal && rb < 64 ? n : 0);
                            auto x = storage[(segment % 2) * 16384];
                            WaitFlag<HardEvent::MTE2_V>(2);
                            if (segment + 1 < 64 / rows) {
                                Sync<HardEvent::MTE3_MTE2>();
                                DataCopyPad(
                                    storage[((segment + 1) % 2) * 16384], ws[jobBase + (rb + 2 * rows) * n],
                                    DataCopyExtParams{
                                        uint16_t(fullU / n - (t->causal && rb + 2 * rows < 64 ? 1 : 0)),
                                        rows * n * 4, (m - rows) * n * 4, 0, 0},
                                    DataCopyPadExtParams<float>{false, 0, 0, 0});
                                SetFlag<HardEvent::MTE2_V>(2);
                            }
                            Muls(x, x, float(t->scale), rows * u);
                            PipeBarrier<PIPE_V>();
                            if (t->hasMask) {
                                for (uint32_t col = 0; col < u; col += n) {
                                    DataCopyPad(raw, mask[((h / heads) * s + start + rb) * s + col],
                                                DataCopyExtParams{uint16_t(rows), n * sizeof(T),
                                                                  (s - n) * sizeof(T), 0, 0},
                                                DataCopyPadExtParams<T>{false, 0, 0, 0});
                                    Sync<HardEvent::MTE2_V>();
                                    if constexpr (fp32)
                                        Add(x[col * rows], x[col * rows], raw, rows * n);
                                    else {
                                        Cast(tmp, raw, RoundMode::CAST_NONE, rows * n);
                                        PipeBarrier<PIPE_V>();
                                        Add(x[col * rows], x[col * rows], tmp, rows * n);
                                    }
                                    Sync<HardEvent::V_MTE2>();
                                }
                                Maxs(x, x, -3.402823466e38f, rows * u);
                                PipeBarrier<PIPE_V>();
                            }
                            if (t->causal) {
                                Select(x[(start + (rb / 64) * 64) * rows], selected[(rb % 64) * 8],
                                       x[(start + (rb / 64) * 64) * rows], -3.402823466e38f,
                                       SELMODE::VSEL_TENSOR_SCALAR_MODE, rows * n);
                                if (start + (rb / 64) * 64 + n < u)
                                    Duplicate(x[(start + (rb / 64) * 64 + n) * rows], -3.402823466e38f,
                                              (u - start - (rb / 64) * 64 - n) * rows);
                                PipeBarrier<PIPE_V>();
                            }
                            uint32_t extentMax = (u / n / 2) * n;
                            if (!extentMax) {
                                DataCopy(tmp, x, rows * n);
                                PipeBarrier<PIPE_V>();
                            } else {
                                Max(tmp, x, x[extentMax * rows], extentMax * rows);
                                PipeBarrier<PIPE_V>();
                                if (u > 2 * extentMax) {
                                    Max(tmp, tmp, x[2 * extentMax * rows], rows * n);
                                    PipeBarrier<PIPE_V>();
                                }
                            }
                            while (extentMax > n) {
                                uint32_t half = ((extentMax / n + 1) / 2) * n;
                                Max(tmp, tmp, tmp[half * rows], (extentMax - half) * rows);
                                PipeBarrier<PIPE_V>();
                                extentMax = half;
                            }
                            WholeReduceMax(sum, tmp, n, rows, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                            PipeBarrier<PIPE_V>();
                            Brcb(br, sum, rows / 8, {1, 8});
                            PipeBarrier<PIPE_V>();
                            for (uint32_t col = 0; col < u; col += n)
                                Sub(x[col * rows], x[col * rows], br, uint64_t(n), rows, {1, 1, 0, 8, 8, 1});
                            PipeBarrier<PIPE_V>();
                            Exp(x, x, rows * u);
                            PipeBarrier<PIPE_V>();
                            uint32_t extentAdd = (u / n / 2) * n;
                            if (!extentAdd) {
                                DataCopy(tmp, x, rows * n);
                                PipeBarrier<PIPE_V>();
                            } else {
                                Add(tmp, x, x[extentAdd * rows], extentAdd * rows);
                                PipeBarrier<PIPE_V>();
                                if (u > 2 * extentAdd) {
                                    Add(tmp, tmp, x[2 * extentAdd * rows], rows * n);
                                    PipeBarrier<PIPE_V>();
                                }
                            }
                            while (extentAdd > n) {
                                uint32_t half = ((extentAdd / n + 1) / 2) * n;
                                Add(tmp, tmp, tmp[half * rows], (extentAdd - half) * rows);
                                PipeBarrier<PIPE_V>();
                                extentAdd = half;
                            }
                            WholeReduceSum(sum, tmp, n, rows, 1, 1, 8);
                            Duplicate(sum[128], 1.0f, rows);
                            PipeBarrier<PIPE_V>();
                            Div(sum, sum[128], sum, rows);
                            PipeBarrier<PIPE_V>();
                            Brcb(br, sum, rows / 8, {1, 8});
                            PipeBarrier<PIPE_V>();
                            for (uint32_t col = 0; col < u; col += n)
                                Mul(x[col * rows], x[col * rows], br, uint64_t(n), rows, {1, 1, 0, 8, 8, 1});
                            PipeBarrier<PIPE_V>();
                            for (uint32_t col = 0; col < u; col += 8192 / rows) {
                                uint32_t width = u - col < 8192 / rows ? u - col : 8192 / rows;
                                Cast(raw, x[col * rows], RoundMode::CAST_RINT, rows * width);
                                PipeBarrier<PIPE_V>();
                                Cast(back, raw, RoundMode::CAST_NONE, rows * width);
                                PipeBarrier<PIPE_V>();
                                Sub(x[col * rows], x[col * rows], back, rows * width);
                                PipeBarrier<PIPE_V>();
                                Cast(lo, x[col * rows], RoundMode::CAST_RINT, rows * width);
                                PipeBarrier<PIPE_V>();
                                auto packed = x[col * rows].ReinterpretCast<half>();
                                DataCopyParams pack;
                                pack.blockCount = width / n * (rows / 16);
                                pack.blockLen = 64;
                                pack.srcStride = 0;
                                pack.dstStride = 64;
                                DataCopy(packed, raw, pack);
                                DataCopy(packed[1024], lo, pack);
                                Sync<HardEvent::V_MTE3>();
                                DataCopyPad(prob[jobBase * 2 + col * m * 2 + rb * n * 2], packed,
                                            DataCopyExtParams{uint16_t(width / n), rows * n * 4, 0,
                                                              (m - rows) * n * 4, 0});
                            }
                            if (u < fullU) {
                                Duplicate(x[u * rows], 0.0f, rows * n);
                                Sync<HardEvent::V_MTE3>();
                                DataCopy(prob[jobBase * 2 + u * m * 2 + rb * n * 2],
                                         x[u * rows].ReinterpretCast<half>(), rows * n * 2);
                            }
                        }
                        CrossCoreSetFlag<2, PIPE_MTE3>(job * 2 + 1);
                        Sync<HardEvent::MTE3_MTE2>();
                    }
                }
            }
        }
    };
}


namespace StreamFloatAttention {
    using DirectAttention::Sync;
    template <class T>
    __aicore__ inline void LoadA(LocalTensor<T> dst, LocalTensor<T> src, uint32_t m, uint32_t k) {
        LoadData2DParams p;
        p.repeatTimes = m * k * sizeof(T) / 512;
        p.srcStride = 1;
        LoadData(dst, src, p);
    }

    template <class T>
    __aicore__ inline void LoadV(LocalTensor<T> dst, LocalTensor<T> src, uint32_t k, uint32_t n) {
        if constexpr (IsSameType<T, float>::value) {
            LoadData2dTransposeParams p;
            p.repeatTimes = n / 16;
            p.srcStride = 1;
            p.dstFracGap = n / 16 - 1;
            for (uint32_t i = 0; i < k / 16; ++i)
                LoadDataWithTranspose(dst[i * n * 16], src[i * n * 16], p);
        } else {
            LoadData2DParams p;
            p.repeatTimes = k / 16;
            p.srcStride = 1;
            p.dstGap = n / 16 - 1;
            p.ifTranspose = true;
            for (uint32_t j = 0; j < n / 16; ++j)
                LoadData(dst[j * 256], src[j * k * 16], p);
        }
    }

    template <class T> class Kernel {
      public:
        __aicore__ inline void Run(GM_ADDR qq, GM_ADDR kk, GM_ADDR vv, GM_ADDR mm, GM_ADDR oo,
                                   GM_ADDR workspace, GM_ADDR tiling) {
            auto t = (__gm__ FlashAttentionTilingData *)tiling;
            constexpr uint32_t m = 64;
            constexpr uint32_t n = 32;
            constexpr uint32_t rows = 32;
            constexpr bool fp32 = IsSameType<T, float>::value;
            uint32_t s = t->length;
            uint32_t d = t->dim;
            uint32_t heads = t->heads;
            uint32_t cores = t->cores;
            uint32_t tiles = s / m;
            uint32_t tasks = t->batches * heads * tiles;
            uint32_t bid = GetBlockIdx();
            if ASCEND_IS_AIV {
                bid /= 2;
            }
            GlobalTensor<T> q, k, v;
            GlobalTensor<T> out, mask, prob;
            GlobalTensor<float> ws;
            q.SetGlobalBuffer((__gm__ T *)qq);
            k.SetGlobalBuffer((__gm__ T *)kk);
            v.SetGlobalBuffer((__gm__ T *)vv);
            out.SetGlobalBuffer((__gm__ T *)oo);
            mask.SetGlobalBuffer((__gm__ T *)mm);
            auto ptr = (__gm__ float *)workspace + bid * 1048576;
            ws.SetGlobalBuffer(ptr);
            prob.SetGlobalBuffer((__gm__ T *)(ptr + 262144));
            InitSocState();
            if ASCEND_IS_AIC {
                SetHF32Mode(false);
                SetMMRowMajor();
                LocalTensor<T> ql(TPosition::A1, 0, 32768);
                LocalTensor<T> kl(TPosition::B1, 65536, 32768);
                LocalTensor<T> vl(TPosition::B1, 131072, 32768);
                LocalTensor<T> pl(TPosition::A1, 196608, 32768);
                LocalTensor<T> a(TPosition::A2, 0, 65536 / sizeof(T));
                LocalTensor<T> b(TPosition::B2, 0, 65536 / sizeof(T));
                LocalTensor<float> c(TPosition::CO1, 0, 32768);
                for (uint32_t batch = bid * 4; batch < tasks; batch += cores * 4) {
                    uint32_t count = tasks - batch < 4 ? tasks - batch : 4;
                    for (uint32_t job = 0; job < count; ++job) {
                        uint32_t index = batch + job;
                        uint32_t task = index / tiles * tiles +
                                        (index % 2 ? tiles - 1 - index % tiles / 2 : index % tiles / 2);
                        uint32_t h = task / tiles;
                        uint32_t start = task % tiles * m;
                        uint32_t u = t->causal && !t->hasMask ? start + m : s;
                        Nd2NzParams pq;
                        pq.ndNum = m / 16;
                        pq.nValue = 16;
                        pq.dValue = d;
                        pq.srcDValue = d;
                        pq.dstNzC0Stride = 16;
                        pq.dstNzNStride = 1;
                        pq.srcNdMatrixStride = 16 * d;
                        pq.dstNzMatrixStride = 16 * d;
                        DataCopy(ql, q[(h * s + start) * d], pq);
                        Sync<HardEvent::MTE2_MTE1>();
                        LoadA(a, ql, m, d);
                        Sync<HardEvent::MTE1_MTE2>();
                        auto pk = pq;
                        pk.ndNum = 1;
                        pk.nValue = n;
                        pk.dstNzC0Stride = n;
                        DataCopy(kl, k[h * s * d], pk);
                        Sync<HardEvent::MTE2_MTE1>();
                        LoadData2DParams lb;
                        lb.repeatTimes = n * d / 128;
                        lb.srcStride = 1;
                        LoadData(b, kl, lb);
                        Sync<HardEvent::MTE1_MTE2>();
                        if (n < u)
                            DataCopy(kl[8192], k[(h * s + n) * d], pk);
                        Sync<HardEvent::MTE1_M>();
                        for (uint32_t col = 0; col < u; col += n) {
                            uint32_t tile = col / n;
                            uint32_t slot = tile % 2;
                            MmadParams mp;
                            mp.m = m;
                            mp.n = n;
                            mp.k = d;
                            mp.cmatrixInitVal = true;
                            mp.unitFlag = 3;
                            Mmad(c[(tile % 8) * 2048], a, b[slot * 8192], mp);
                            if (col + n < u) {
                                Sync<HardEvent::MTE2_MTE1>();
                                LoadData(b[(1 - slot) * 8192], kl[(1 - slot) * 8192], lb);
                                Sync<HardEvent::MTE1_MTE2>();
                                if (col + 2 * n < u)
                                    DataCopy(kl[slot * 8192], k[(h * s + col + 2 * n) * d], pk);
                            }
                            FixpipeParamsV220 p;
                            p.nSize = n;
                            p.mSize = m;
                            p.srcStride = m;
                            p.dstStride = n;
                            p.ndNum = 1;
                            p.unitFlag = 3;
                            Fixpipe<float, float, CFG_ROW_MAJOR>(ws[job * 65536 + col * m],
                                                                 c[(tile % 8) * 2048], p);
                            Sync<HardEvent::M_MTE1>();
                            Sync<HardEvent::MTE1_M>();
                        }
                        Sync<HardEvent::MTE1_MTE2>();
                        CrossCoreSetFlag<2, PIPE_FIX>(job * 2);
                    }
                    for (uint32_t job = 0; job < count; ++job) {
                        uint32_t index = batch + job;
                        uint32_t task = index / tiles * tiles +
                                        (index % 2 ? tiles - 1 - index % tiles / 2 : index % tiles / 2);
                        uint32_t h = task / tiles;
                        uint32_t start = task % tiles * m;
                        uint32_t u = t->causal && !t->hasMask ? start + m : s;
                        CrossCoreWaitFlag(job * 2 + 1);
                        Nd2NzParams pp;
                        pp.ndNum = m / 16;
                        pp.nValue = 16;
                        pp.dValue = n;
                        pp.srcDValue = n;
                        pp.dstNzC0Stride = 16;
                        pp.dstNzNStride = 1;
                        pp.srcNdMatrixStride = 16 * n;
                        pp.dstNzMatrixStride = 16 * n;
                        Nd2NzParams pv;
                        pv.ndNum = fp32 ? n / 16 : 1;
                        pv.nValue = fp32 ? 16 : n;
                        pv.dValue = d;
                        pv.srcDValue = d;
                        pv.srcNdMatrixStride = 16 * d;
                        pv.dstNzC0Stride = fp32 ? 16 : n;
                        pv.dstNzNStride = 1;
                        pv.dstNzMatrixStride = 16 * d;
                        DataCopy(vl, v[h * s * d], pv);
                        DataCopy(pl, prob[job * 131072], pp);
                        Sync<HardEvent::MTE2_MTE1>();
                        LoadV(b, vl, n, d);
                        LoadA(a, pl, m, n);
                        Sync<HardEvent::MTE1_MTE2>();
                        if (n < u) {
                            DataCopy(vl[8192], v[(h * s + n) * d], pv);
                            DataCopy(pl[2048], prob[job * 131072 + n * m], pp);
                        }
                        Sync<HardEvent::MTE1_M>();
                        for (uint32_t col = 0; col < u; col += n) {
                            uint32_t tile = col / n;
                            uint32_t slot = tile % 2;
                            MmadParams mp;
                            mp.m = m;
                            mp.n = d;
                            mp.k = n;
                            mp.cmatrixInitVal = col == 0;
                            mp.unitFlag = col + n == u ? 3 : 2;
                            Mmad(c, a[slot * 2048], b[slot * 8192], mp);
                            if (col + n < u) {
                                Sync<HardEvent::MTE2_MTE1>();
                                LoadV(b[(1 - slot) * 8192], vl[(1 - slot) * 8192], n, d);
                                LoadA(a[(1 - slot) * 2048], pl[(1 - slot) * 2048], m, n);
                                Sync<HardEvent::MTE1_MTE2>();
                                if (col + 2 * n < u) {
                                    DataCopy(vl[slot * 8192], v[(h * s + col + 2 * n) * d], pv);
                                    DataCopy(pl[slot * 2048], prob[job * 131072 + (col + 2 * n) * m], pp);
                                }
                            }
                            Sync<HardEvent::M_MTE1>();
                            Sync<HardEvent::MTE1_M>();
                        }
                        Sync<HardEvent::MTE1_MTE2>();
                        FixpipeParamsV220 p;
                        p.nSize = d;
                        p.mSize = m;
                        p.srcStride = m;
                        p.dstStride = d;
                        p.ndNum = 1;
                        p.unitFlag = 3;
                        if constexpr (!fp32)
                            p.quantPre = QuantMode_t::F322F16;
                        Fixpipe<T, float, CFG_ROW_MAJOR>(out[(h * s + start) * d], c, p);
                        Sync<HardEvent::FIX_M>();
                    }
                }
            } else {
                uint32_t rb = GetSubBlockIdx() * rows;
                LocalTensor<float> x(TPosition::VECCALC, 0, 32768);
                LocalTensor<float> tmp(TPosition::VECCALC, 131072, 2048);
                LocalTensor<float> sum(TPosition::VECCALC, 139264, 256);
                LocalTensor<float> br(TPosition::VECCALC, 140288, 1024);
                LocalTensor<float> back(TPosition::VECCALC, 147456, 4096);
                LocalTensor<T> raw(TPosition::VECCALC, 163840, 4096);
                LocalTensor<half> lo(TPosition::VECCALC, 172032, 4096);
                LocalTensor<uint8_t> selected(TPosition::VECCALC, 180224, 256);
                auto bits = selected.ReinterpretCast<uint32_t>();
                for (uint32_t r = 0; r < rows; ++r)
                    bits.SetValue(r, r == 31 ? ~uint32_t(0) : (uint32_t(1) << (r + 1)) - 1);
                Sync<HardEvent::S_V>();
                for (uint32_t batch = bid * 4; batch < tasks; batch += cores * 4) {
                    uint32_t count = tasks - batch < 4 ? tasks - batch : 4;
                    for (uint32_t job = 0; job < count; ++job) {
                        uint32_t index = batch + job;
                        uint32_t task = index / tiles * tiles +
                                        (index % 2 ? tiles - 1 - index % tiles / 2 : index % tiles / 2);
                        uint32_t h = task / tiles;
                        uint32_t start = task % tiles * m;
                        uint32_t u = t->causal && !t->hasMask ? start + m : s;
                        CrossCoreWaitFlag(job * 2);
                        DataCopyPad(
                            x, ws[job * 65536 + rb * n],
                            DataCopyExtParams{uint16_t(u / n), rows * n * 4, (m - rows) * n * 4, 0, 0},
                            DataCopyPadExtParams<float>{false, 0, 0, 0});
                        Sync<HardEvent::MTE2_V>();
                        Muls(x, x, float(t->scale), rows * u);
                        PipeBarrier<PIPE_V>();
                        if (t->hasMask) {
                            for (uint32_t col = 0; col < u; col += n) {
                                DataCopyPad(raw, mask[((h / heads) * s + start + rb) * s + col],
                                            DataCopyExtParams{rows, n * sizeof(T), (s - n) * sizeof(T), 0, 0},
                                            DataCopyPadExtParams<T>{false, 0, 0, 0});
                                Sync<HardEvent::MTE2_V>();
                                if constexpr (fp32)
                                    Add(x[col * rows], x[col * rows], raw, rows * n);
                                else {
                                    Cast(tmp, raw, RoundMode::CAST_NONE, rows * n);
                                    PipeBarrier<PIPE_V>();
                                    Add(x[col * rows], x[col * rows], tmp, rows * n);
                                }
                                Sync<HardEvent::V_MTE2>();
                            }
                            Maxs(x, x, -3.402823466e38f, rows * u);
                            PipeBarrier<PIPE_V>();
                        }
                        if (t->causal) {
                            Select(x[(start + rb) * rows], selected, x[(start + rb) * rows], -3.402823466e38f,
                                   SELMODE::VSEL_TENSOR_SCALAR_MODE, rows * n);
                            if (start + rb + n < u)
                                Duplicate(x[(start + rb + n) * rows], -3.402823466e38f,
                                          (u - start - rb - n) * rows);
                            PipeBarrier<PIPE_V>();
                        }
                        DataCopy(tmp, x, rows * n);
                        PipeBarrier<PIPE_V>();
                        for (uint32_t col = n; col < u; col += n) {
                            Max(tmp, tmp, x[col * rows], rows * n);
                            PipeBarrier<PIPE_V>();
                        }
                        WholeReduceMax(sum, tmp, n, rows, 1, 1, 4, ReduceOrder::ORDER_ONLY_VALUE);
                        PipeBarrier<PIPE_V>();
                        Brcb(br, sum, rows / 8, {1, 8});
                        PipeBarrier<PIPE_V>();
                        for (uint32_t col = 0; col < u; col += n)
                            Sub(x[col * rows], x[col * rows], br, uint64_t(n), rows, {1, 1, 0, 4, 4, 1});
                        PipeBarrier<PIPE_V>();
                        Exp(x, x, rows * u);
                        PipeBarrier<PIPE_V>();
                        DataCopy(tmp, x, rows * n);
                        PipeBarrier<PIPE_V>();
                        for (uint32_t col = n; col < u; col += n) {
                            Add(tmp, tmp, x[col * rows], rows * n);
                            PipeBarrier<PIPE_V>();
                        }
                        WholeReduceSum(sum, tmp, n, rows, 1, 1, 4);
                        Duplicate(sum[128], 1.0f, rows);
                        PipeBarrier<PIPE_V>();
                        Div(sum, sum[128], sum, rows);
                        PipeBarrier<PIPE_V>();
                        Brcb(br, sum, rows / 8, {1, 8});
                        PipeBarrier<PIPE_V>();
                        for (uint32_t col = 0; col < u; col += n) {
                            Mul(x[col * rows], x[col * rows], br, uint64_t(n), rows, {1, 1, 0, 4, 4, 1});
                            PipeBarrier<PIPE_V>();
                            if constexpr (fp32) {
                                Sync<HardEvent::V_MTE3>();
                                DataCopy(prob[job * 131072 + col * m + rb * n], x[col * rows], rows * n);
                                Sync<HardEvent::MTE3_V>();
                            } else {
                                Cast(raw, x[col * rows], RoundMode::CAST_RINT, rows * n);
                                PipeBarrier<PIPE_V>();
                                Cast(back, raw, RoundMode::CAST_NONE, rows * n);
                                PipeBarrier<PIPE_V>();
                                Sub(back, x[col * rows], back, rows * n);
                                PipeBarrier<PIPE_V>();
                                Cast(lo, back, RoundMode::CAST_RINT, rows * n);
                                Sync<HardEvent::V_MTE3>();
                                DataCopy(prob[job * 131072 + col * m + rb * n], raw, rows * n);
                                DataCopy(prob[job * 131072 + 65536 + col * m + rb * n], lo, rows * n);
                                Sync<HardEvent::MTE3_V>();
                            }
                        }
                        CrossCoreSetFlag<2, PIPE_MTE3>(job * 2 + 1);
                        Sync<HardEvent::MTE3_MTE2>();
                    }
                }
            }
        }
    };
}


namespace ResidentDoubleFloatAttention {
    using DirectAttention::Sync;
    template <class T>
    __aicore__ inline void LoadA(LocalTensor<T> dst, LocalTensor<T> src, uint32_t m, uint32_t k) {
        LoadData2DParams p;
        p.repeatTimes = m * k * sizeof(T) / 512;
        p.srcStride = 1;
        LoadData(dst, src, p);
    }

    template <class T>
    __aicore__ inline void LoadV(LocalTensor<T> dst, LocalTensor<T> src, uint32_t k, uint32_t n) {
        if constexpr (IsSameType<T, float>::value) {
            LoadData2dTransposeParams p;
            p.repeatTimes = n / 16;
            p.srcStride = 1;
            p.dstFracGap = n / 16 - 1;
            for (uint32_t i = 0; i < k / 16; ++i)
                LoadDataWithTranspose(dst[i * n * 16], src[i * n * 16], p);
        } else {
            LoadData2DParams p;
            p.repeatTimes = k / 16;
            p.srcStride = 1;
            p.dstGap = n / 16 - 1;
            p.ifTranspose = true;
            for (uint32_t j = 0; j < n / 16; ++j)
                LoadData(dst[j * 256], src[j * k * 16], p);
        }
    }

    __aicore__ inline uint32_t DescendingQuery(uint32_t first, uint32_t count, uint32_t job, uint32_t tiles) {
        if (job >= count)
            return 0;
        uint32_t high = (first + count) / 2 - first / 2;
        if (job < high)
            return tiles - 1 - ((first | 1) + 2 * job) / 2;
        return (((first + count - 1) & ~uint32_t(1)) - 2 * (job - high)) / 2;
    }

    template <class T> class Kernel {
      public:
        __aicore__ inline void Run(GM_ADDR qq, GM_ADDR kk, GM_ADDR vv, GM_ADDR mm, GM_ADDR oo,
                                   GM_ADDR workspace, GM_ADDR tiling) {
            auto t = (__gm__ FlashAttentionTilingData *)tiling;
            constexpr uint32_t m = 64;
            constexpr uint32_t n = 32;
            constexpr uint32_t rows = 32;
            constexpr bool fp32 = IsSameType<T, float>::value;
            uint32_t s = t->length;
            uint32_t d = t->dim;
            uint32_t heads = t->heads;
            uint32_t cores = t->cores;
            uint32_t tiles = s / m;
            uint32_t tasks = t->batches * heads * tiles;
            uint32_t bid = GetBlockIdx();
            if ASCEND_IS_AIV {
                bid /= 2;
            }
            GlobalTensor<T> q, k, v;
            GlobalTensor<T> out, mask, prob;
            GlobalTensor<float> ws;
            q.SetGlobalBuffer((__gm__ T *)qq);
            k.SetGlobalBuffer((__gm__ T *)kk);
            v.SetGlobalBuffer((__gm__ T *)vv);
            out.SetGlobalBuffer((__gm__ T *)oo);
            mask.SetGlobalBuffer((__gm__ T *)mm);
            uint32_t totalHeads = t->batches * heads;
            uint32_t mainHeads = totalHeads / cores;
            uint32_t tailTasks = (totalHeads - mainHeads * cores) * tiles;
            uint32_t baseCount = tailTasks / cores;
            uint32_t extra = tailTasks % cores;
            uint32_t tailBase = mainHeads * cores * tiles + bid * baseCount + (bid < extra ? bid : extra);
            uint32_t tailCount = baseCount + (bid < extra);
            uint32_t consumed = 0;
            auto ptr = (__gm__ float *)workspace + bid * 1048576;
            ws.SetGlobalBuffer(ptr);
            prob.SetGlobalBuffer((__gm__ T *)ptr);
            k.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            q.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            InitSocState();
            if ASCEND_IS_AIC {
                SetHF32Mode(false);
                SetMMRowMajor();
                LocalTensor<float> l1(TPosition::A1, 0, 131072);
                LocalTensor<float> a(TPosition::A2, 0, 16384);
                LocalTensor<float> b(TPosition::B2, 0, 16384);
                LocalTensor<float> c(TPosition::CO1, 0, 32768);
                Nd2NzParams pq;
                pq.ndNum = 4;
                pq.nValue = 16;
                pq.dValue = d;
                pq.srcDValue = d;
                pq.srcNdMatrixStride = 16 * d;
                pq.dstNzC0Stride = 16;
                pq.dstNzNStride = 1;
                pq.dstNzMatrixStride = 16 * d;
                uint32_t resident = s < 448 ? s : 448;
                Nd2NzParams pk = pq;
                pk.ndNum = resident / 32;
                pk.nValue = 32;
                pk.srcNdMatrixStride = 32 * d;
                pk.dstNzC0Stride = 32;
                pk.dstNzMatrixStride = 32 * d;
                auto tailk = pk;
                tailk.ndNum = (s - resident) / 32;
                auto pv = pq;
                pv.ndNum = s / 16;
                auto tailv = pq;
                tailv.ndNum = 2;
                auto pp = pq;
                pp.dValue = 32;
                pp.srcDValue = 32;
                pp.srcNdMatrixStride = 16 * 32;
                pp.dstNzMatrixStride = 16 * 32;
                LoadData2DParams lb;
                lb.repeatTimes = 64;
                lb.srcStride = 1;
                bool cachedQuery = false;
                for (uint32_t group = 0; group < mainHeads + 2; ++group) {
                    uint32_t first, count, h;
                    if (group < mainHeads) {
                        h = bid * mainHeads + group;
                        first = 0;
                        count = tiles;
                    } else {
                        if (consumed == tailCount)
                            break;
                        uint32_t task = tailBase + consumed;
                        h = task / tiles;
                        first = task % tiles;
                        count = tailCount - consumed;
                        if (count > tiles - first)
                            count = tiles - first;
                        consumed += count;
                    }
                    uint32_t nextHead = group + 1 < mainHeads  ? bid * mainHeads + group + 1
                                        : consumed < tailCount ? (tailBase + consumed) / tiles
                                                               : totalHeads;
                    uint32_t maxPrefix = t->causal ? (DescendingQuery(first, count, 0, tiles) + 1) * m : s;
                    uint32_t nextStart = s - m;
                    uint32_t nextQPart = 0;
                    if (group + 1 >= mainHeads && consumed < tailCount) {
                        uint32_t task = tailBase + consumed;
                        uint32_t otherFirst = task % tiles;
                        uint32_t otherCount = tailCount - consumed;
                        if (otherCount > tiles - otherFirst)
                            otherCount = tiles - otherFirst;
                        nextStart = DescendingQuery(otherFirst, otherCount, 0, tiles) * m;
                    }
                    Sync<HardEvent::MTE1_MTE2>();
                    bool partialQuery = false;
                    for (uint32_t job = 0; job < count; ++job) {
                        uint32_t index = first + job;
                        uint32_t start = DescendingQuery(first, count, job, tiles) * m;
                        uint32_t u = t->causal && !t->hasMask ? start + m : s;
                        uint32_t futureU =
                            job + 1 < count
                                ? (t->causal ? (DescendingQuery(first, count, job + 1, tiles) + 1) * m : s)
                                : 0;
                        bool initial = group == 0 && job == 0;
                        bool useCached = job == 0 && cachedQuery;
                        if (job == 0 && !useCached) {
                            DataCopy(l1[114688], q[(h * s + start) * d], pq);
                            SetFlag<HardEvent::MTE2_MTE1>(2);
                            if (initial) {
                                auto one = pk;
                                one.ndNum = 1;
                                DataCopy(l1, k[h * s * d], one);
                                SetFlag<HardEvent::MTE2_MTE1>(3);
                                DataCopy(l1[32 * d], k[(h * s + 32) * d], one);
                                SetFlag<HardEvent::MTE2_MTE1>(4);
                            }
                        }
                        if (useCached) {
                            WaitFlag<HardEvent::MTE2_MTE1>(6);
                            cachedQuery = false;
                        } else if (!partialQuery)
                            WaitFlag<HardEvent::MTE2_MTE1>(2);
                        if (partialQuery)
                            LoadA(a[m / 2 * d], l1[114688 + m / 2 * d], m / 2, d);
                        else
                            LoadA(a, l1[114688], m, d);
                        partialQuery = false;
                        Sync<HardEvent::MTE1_MTE2>();
                        uint32_t nextIndex = first + job + 1;
                        uint32_t nextStart = DescendingQuery(first, count, job + 1, tiles) * m;
                        if (job + 1 < count && u <= resident && !initial) {
                            DataCopy(l1[114688], q[(h * s + nextStart) * d], pq);
                            SetFlag<HardEvent::MTE2_MTE1>(2);
                        }
                        if (u > resident && !initial)
                            DataCopy(l1[resident * d], k[(h * s + resident) * d], tailk);
                        if (job + 1 == count && maxPrefix > resident && u <= resident) {
                            auto rest = pv;
                            rest.ndNum = (maxPrefix - resident) / 16;
                            DataCopy(l1[resident * d], v[(h * s + resident) * d], rest);
                        }
                        if (initial)
                            WaitFlag<HardEvent::MTE2_MTE1>(3);
                        else if (useCached)
                            WaitFlag<HardEvent::MTE2_MTE1>(7);
                        LoadData(b, l1, lb);
                        SetFlag<HardEvent::MTE1_M>(2);
                        for (uint32_t col = 0; col < u; col += 32) {
                            uint32_t tile = col / 32;
                            uint32_t slot = tile % 2;
                            WaitFlag<HardEvent::MTE1_M>(event_t(2 + slot));
                            uint32_t qrow = t->causal && col + 32 == u ? 32 : 0;
                            MmadParams mp;
                            mp.m = m - qrow;
                            mp.n = 32;
                            mp.k = d;
                            mp.cmatrixInitVal = true;
                            mp.unitFlag = 3;
                            Mmad(c[tile % 8 * 2048], a[qrow * d], b[slot * 8192], mp);
                            SetFlag<HardEvent::M_MTE1>(event_t(2 + slot));
                            if (col + 32 < u) {
                                if (initial)
                                    WaitFlag<HardEvent::MTE2_MTE1>(event_t(4 - slot));
                                else if (col + 32 >= resident)
                                    Sync<HardEvent::MTE2_MTE1>();
                                if (tile)
                                    WaitFlag<HardEvent::M_MTE1>(event_t(3 - slot));
                                LoadData(b[(1 - slot) * 8192], l1[(col + 32) * d], lb);
                                SetFlag<HardEvent::MTE1_M>(event_t(3 - slot));
                            }
                            if (initial && col + 64 < u) {
                                Sync<HardEvent::MTE1_MTE2>();
                                auto one = pk;
                                one.ndNum = 1;
                                DataCopy(l1[(col + 64) * d], k[(h * s + col + 64) * d], one);
                                SetFlag<HardEvent::MTE2_MTE1>(event_t(3 + slot));
                            }
                            if ((col >= futureU && col < resident) || (job + 1 == count && col >= resident)) {
                                Sync<HardEvent::MTE1_MTE2>();
                                DataCopy(l1[col * d], v[(h * s + col) * d], tailv);
                            }
                            if (job + 1 < count && (u > resident || initial) && col + 32 == u) {
                                Sync<HardEvent::MTE1_MTE2>();
                                DataCopy(l1[114688], q[(h * s + nextStart) * d], pq);
                                SetFlag<HardEvent::MTE2_MTE1>(2);
                            }
                            FixpipeParamsV220 fp;
                            fp.nSize = 32;
                            fp.mSize = m - qrow;
                            fp.srcStride = m - qrow;
                            fp.dstStride = 32;
                            fp.ndNum = 1;
                            fp.unitFlag = 3;
                            Fixpipe<float, float, CFG_ROW_MAJOR>(ws[job * 65536 + col * m + qrow * 32],
                                                                 c[tile % 8 * 2048], fp);
                            if (t->causal && job + 1 < count && col + 32 == u) {
                                WaitFlag<HardEvent::M_MTE1>(2);
                                WaitFlag<HardEvent::MTE2_MTE1>(2);
                                LoadA(a, l1[114688], m / 2, d);
                                partialQuery = true;
                            }
                        }
                        CrossCoreSetFlag<2, PIPE_FIX>(job * 2);
                        if (!partialQuery)
                            WaitFlag<HardEvent::M_MTE1>(2);
                        WaitFlag<HardEvent::M_MTE1>(3);
                        Sync<HardEvent::MTE1_MTE2>();
                    }
                    k.SetL2CacheHint(nextHead >= mainHeads * cores && nextHead < totalHeads
                                         ? CacheMode::CACHE_MODE_NORMAL
                                         : CacheMode::CACHE_MODE_DISABLE);

                    for (uint32_t job = 0; job < count; ++job) {
                        uint32_t index = first + job;
                        uint32_t start = DescendingQuery(first, count, job, tiles) * m;
                        uint32_t u = t->causal && !t->hasMask ? start + m : s;
                        uint32_t futureU =
                            job + 1 < count
                                ? (t->causal ? (DescendingQuery(first, count, job + 1, tiles) + 1) * m : s)
                                : 0;
                        if (job == 0)
                            CrossCoreWaitFlag(job * 2 + 1);
                        if (job == 0)
                            Sync<HardEvent::MTE2_MTE1>();
                        LoadData2DParams pa;
                        pa.repeatTimes = 16;
                        pa.srcStride = 1;
                        if (job == 0) {
                            LoadData(a, prob[job * 65536], pa);
                            SetFlag<HardEvent::MTE2_M>(2);
                            LoadV(b, l1, 32, d);
                            SetFlag<HardEvent::MTE1_M>(2);
                        }
                        if (job == 0 && nextHead < totalHeads && maxPrefix < resident) {
                            auto rest = pk;
                            rest.ndNum = (resident - maxPrefix) / 32;
                            DataCopy(l1[maxPrefix * d], k[(nextHead * s + maxPrefix) * d], rest);
                        }
                        for (uint32_t col = 0; col < u; col += 32) {
                            uint32_t tile = col / 32;
                            uint32_t slot = tile % 2;
                            WaitFlag<HardEvent::MTE2_M>(event_t(2 + slot));
                            WaitFlag<HardEvent::MTE1_M>(event_t(2 + slot));
                            MmadParams mp;
                            mp.m = m;
                            mp.n = d;
                            mp.k = 32;
                            mp.cmatrixInitVal = col == 0;
                            mp.unitFlag = col + 32 == u ? 3 : 2;
                            Mmad(c[job % 2 * 16384], a[slot * 2048], b[slot * 8192], mp);
                            SetFlag<HardEvent::M_MTE2>(event_t(2 + slot));
                            SetFlag<HardEvent::M_MTE1>(event_t(2 + slot));
                            if (col + 32 < u) {
                                if (tile > 0)
                                    WaitFlag<HardEvent::M_MTE2>(event_t(3 - slot));
                                LoadData(a[(1 - slot) * 2048], prob[job * 65536 + (col + 32) * m], pa);
                                SetFlag<HardEvent::MTE2_M>(event_t(3 - slot));
                                if (tile)
                                    WaitFlag<HardEvent::M_MTE1>(event_t(3 - slot));
                                LoadV(b[(1 - slot) * 8192], l1[(col + 32) * d], 32, d);
                                SetFlag<HardEvent::MTE1_M>(event_t(3 - slot));
                            } else if (job + 1 < count) {
                                CrossCoreWaitFlag((job + 1) * 2 + 1);
                                WaitFlag<HardEvent::M_MTE2>(2);
                                LoadData(a, prob[(job + 1) * 65536], pa);
                                SetFlag<HardEvent::MTE2_M>(2);
                                WaitFlag<HardEvent::M_MTE1>(2);
                                LoadV(b, l1, 32, d);
                                SetFlag<HardEvent::MTE1_M>(2);
                            }
                            if (nextHead < totalHeads && count >= 3 && nextQPart < 4 && u <= resident) {
                                auto one = pq;
                                one.ndNum = 1;
                                DataCopy(l1[114688 + nextQPart * 16 * d],
                                         q[(nextHead * s + nextStart) * d + nextQPart * 16 * d], one);
                                ++nextQPart;
                                if (nextQPart == 4) {
                                    SetFlag<HardEvent::MTE2_MTE1>(6);
                                    cachedQuery = true;
                                }
                            }
                            if (nextHead < totalHeads && col < resident && col >= futureU) {
                                Sync<HardEvent::MTE1_MTE2>();
                                auto one = pk;
                                one.ndNum = 1;
                                DataCopy(l1[col * d], k[(nextHead * s + col) * d], one);
                            }
                        }
                        if (job + 1 == count) {
                            WaitFlag<HardEvent::M_MTE2>(2);
                            WaitFlag<HardEvent::M_MTE1>(2);
                        }
                        WaitFlag<HardEvent::M_MTE2>(3);
                        WaitFlag<HardEvent::M_MTE1>(3);
                        FixpipeParamsV220 fp;
                        fp.nSize = d;
                        fp.mSize = m;
                        fp.srcStride = m;
                        fp.dstStride = d;
                        fp.ndNum = 1;
                        fp.unitFlag = 3;
                        Fixpipe<float, float, CFG_ROW_MAJOR>(out[(h * s + start) * d], c[job % 2 * 16384],
                                                             fp);
                        Sync<HardEvent::MTE1_MTE2>();
                    }
                    if (cachedQuery)
                        SetFlag<HardEvent::MTE2_MTE1>(7);
                }
                Sync<HardEvent::FIX_M>();
            } else {
                uint32_t rb = GetSubBlockIdx() * rows;
                LocalTensor<float> prefetch(TPosition::VECCALC, 147456, 1024);
                LocalTensor<float> x(TPosition::VECCALC, 0, 32768);
                LocalTensor<float> tmp(TPosition::VECCALC, 131072, 2048);
                LocalTensor<float> sum(TPosition::VECCALC, 139264, 256);
                LocalTensor<float> br(TPosition::VECCALC, 140288, 1024);
                LocalTensor<float> back(TPosition::VECCALC, 147456, 4096);
                LocalTensor<T> raw(TPosition::VECCALC, 163840, 4096);
                LocalTensor<half> lo(TPosition::VECCALC, 172032, 4096);
                LocalTensor<uint8_t> selected(TPosition::VECCALC, 180224, 256);
                auto bits = selected.ReinterpretCast<uint32_t>();
                for (uint32_t r = 0; r < rows; ++r)
                    bits.SetValue(r, r == 31 ? ~uint32_t(0) : (uint32_t(1) << (r + 1)) - 1);
                Sync<HardEvent::S_V>();
                for (uint32_t group = 0; group < mainHeads + 2; ++group) {
                    uint32_t first, count, h;
                    if (group < mainHeads) {
                        h = bid * mainHeads + group;
                        first = 0;
                        count = tiles;
                    } else {
                        if (consumed == tailCount)
                            break;
                        uint32_t task = tailBase + consumed;
                        h = task / tiles;
                        first = task % tiles;
                        count = tailCount - consumed;
                        if (count > tiles - first)
                            count = tiles - first;
                        consumed += count;
                    }
                    uint32_t nextHead = group + 1 < mainHeads  ? bid * mainHeads + group + 1
                                        : consumed < tailCount ? (tailBase + consumed) / tiles
                                                               : totalHeads;
                    uint32_t nextPrefix = s;
                    uint32_t prefetchIndex = 0;
                    uint32_t currentPrefetch = 0;
                    uint32_t currentPrefix =
                        t->causal ? (DescendingQuery(first, count, 0, tiles) + 1) * m : s;
                    uint32_t currentResident = currentPrefix < 448 ? currentPrefix : 448;
                    if (group + 1 >= mainHeads && consumed < tailCount) {
                        uint32_t task = tailBase + consumed;
                        uint32_t otherFirst = task % tiles;
                        uint32_t otherCount = tailCount - consumed;
                        if (otherCount > tiles - otherFirst)
                            otherCount = tiles - otherFirst;
                        nextPrefix =
                            t->causal ? (DescendingQuery(otherFirst, otherCount, 0, tiles) + 1) * m : s;
                    }
                    for (uint32_t job = 0; job < count; ++job) {
                        uint32_t index = first + job;
                        uint32_t start = DescendingQuery(first, count, job, tiles) * m;
                        uint32_t u = t->causal && !t->hasMask ? start + m : s;
                        uint32_t futureU =
                            job + 1 < count
                                ? (t->causal ? (DescendingQuery(first, count, job + 1, tiles) + 1) * m : s)
                                : 0;
                        CrossCoreWaitFlag(job * 2);
                        uint32_t fullU = u;
                        u -= t->causal && rb == 0 ? n : 0;
                        DataCopyPad(
                            x, ws[job * 65536 + rb * n],
                            DataCopyExtParams{uint16_t(u / n), rows * n * 4, (m - rows) * n * 4, 0, 0},
                            DataCopyPadExtParams<float>{false, 0, 0, 0});
                        Sync<HardEvent::MTE2_V>();
                        Muls(x, x, float(t->scale), rows * u);
                        PipeBarrier<PIPE_V>();
                        if (t->hasMask) {
                            for (uint32_t col = 0; col < u; col += n) {
                                DataCopyPad(raw, mask[((h / heads) * s + start + rb) * s + col],
                                            DataCopyExtParams{rows, n * sizeof(T), (s - n) * sizeof(T), 0, 0},
                                            DataCopyPadExtParams<T>{false, 0, 0, 0});
                                Sync<HardEvent::MTE2_V>();
                                if constexpr (fp32)
                                    Add(x[col * rows], x[col * rows], raw, rows * n);
                                else {
                                    Cast(tmp, raw, RoundMode::CAST_NONE, rows * n);
                                    PipeBarrier<PIPE_V>();
                                    Add(x[col * rows], x[col * rows], tmp, rows * n);
                                }
                                Sync<HardEvent::V_MTE2>();
                            }
                            Maxs(x, x, -3.402823466e38f, rows * u);
                            PipeBarrier<PIPE_V>();
                        }
                        if (t->causal) {
                            Select(x[(start + rb) * rows], selected, x[(start + rb) * rows], -3.402823466e38f,
                                   SELMODE::VSEL_TENSOR_SCALAR_MODE, rows * n);
                            if (start + rb + n < u)
                                Duplicate(x[(start + rb + n) * rows], -3.402823466e38f,
                                          (u - start - rb - n) * rows);
                            PipeBarrier<PIPE_V>();
                        }
                        DataCopy(tmp, x, rows * n);
                        PipeBarrier<PIPE_V>();
                        SetMaskNorm();
                        SetVectorMask<float>(64);
                        for (uint32_t col = n; col < u; col += n) {
                            Max<float, false>(tmp, tmp, x[col * rows], uint64_t(64), 16, {1, 1, 1, 8, 8, 8});
                            PipeBarrier<PIPE_V>();
                            uint32_t unit = 2 * currentPrefetch + GetSubBlockIdx();
                            if (count >= 3 && (unit + 1) * 1024 <= currentPrefix * d) {
                                uint32_t residentUnits = currentResident * d / 1024;
                                uint32_t groupUnits = 64 * d / 1024;
                                uint32_t offset = unit < residentUnits
                                                      ? currentResident * d -
                                                            (unit / groupUnits + 1) * 64 * d +
                                                            (unit % groupUnits) * 1024
                                                      : unit * 1024;
                                PipeBarrier<PIPE_MTE2>();
                                DataCopy(prefetch, v[h * s * d + offset], 1024);
                                ++currentPrefetch;
                            }
                        }
                        WholeReduceMax(sum, tmp, n, rows, 1, 1, 4, ReduceOrder::ORDER_ONLY_VALUE);
                        PipeBarrier<PIPE_V>();
                        Brcb(br, sum, rows / 8, {1, 8});
                        PipeBarrier<PIPE_V>();
                        SetMaskNorm();
                        SetVectorMask<float>(32);
                        for (uint32_t col = 0; col < u; col += n)
                            Sub<float, false>(x[col * rows], x[col * rows], br, uint64_t(n), rows,
                                              {1, 1, 0, 4, 4, 1});
                        PipeBarrier<PIPE_V>();
                        Exp(x, x, rows * u);
                        PipeBarrier<PIPE_V>();
                        DataCopy(tmp, x, rows * n);
                        PipeBarrier<PIPE_V>();
                        SetMaskNorm();
                        SetVectorMask<float>(64);
                        for (uint32_t col = n; col < u; col += n) {
                            Add<float, false>(tmp, tmp, x[col * rows], uint64_t(64), 16, {1, 1, 1, 8, 8, 8});
                            PipeBarrier<PIPE_V>();
                        }
                        WholeReduceSum(sum, tmp, n, rows, 1, 1, 4);
                        Duplicate(sum[128], 1.0f, rows);
                        PipeBarrier<PIPE_V>();
                        Div(sum, sum[128], sum, rows);
                        PipeBarrier<PIPE_V>();
                        Brcb(br, sum, rows / 8, {1, 8});
                        PipeBarrier<PIPE_V>();
                        if constexpr (fp32) {
                            SetMaskNorm();
                            SetVectorMask<float>(32);
                            for (uint32_t col = 0; col < u; col += n)
                                Mul<float, false>(x[col * rows], x[col * rows], br, uint64_t(n), rows,
                                                  {1, 1, 0, 4, 4, 1});
                            PipeBarrier<PIPE_V>();
                            SetVectorMask<float>(64);
                            for (uint32_t col = 0; col < u; col += n) {
                                for (uint32_t block = 0; block < 2; ++block)
                                    for (uint32_t part = 0; part < 4; ++part)
                                        Copy<float, false>(x[16384 + col * rows + block * 512 + part * 128],
                                                           x[col * rows + block * 512 + part * 8],
                                                           uint64_t(64), 2, {1, 4, 8, 32});
                                if (nextHead < totalHeads &&
                                    (2 * prefetchIndex + GetSubBlockIdx() + 1) * 1024 <= nextPrefix * d) {
                                    PipeBarrier<PIPE_MTE2>();
                                    DataCopy(prefetch,
                                             v[nextHead * s * d + nextPrefix * d -
                                               (2 * prefetchIndex + GetSubBlockIdx() + 1) * 1024],
                                             1024);
                                    ++prefetchIndex;
                                }
                            }
                        } else {
                            for (uint32_t col = 0; col < u; col += n) {
                                Mul(x[col * rows], x[col * rows], br, uint64_t(n), rows, {1, 1, 0, 4, 4, 1});
                                PipeBarrier<PIPE_V>();
                                if constexpr (fp32) {
                                    for (uint32_t block = 0; block < 2; ++block)
                                        for (uint32_t part = 0; part < 4; ++part)
                                            Copy(x[16384 + col * rows + block * 512 + part * 128],
                                                 x[col * rows + block * 512 + part * 8], uint64_t(64), 2,
                                                 {1, 4, 8, 32});
                                } else {
                                    Cast(raw, x[col * rows], RoundMode::CAST_RINT, rows * n);
                                    PipeBarrier<PIPE_V>();
                                    Cast(back, raw, RoundMode::CAST_NONE, rows * n);
                                    PipeBarrier<PIPE_V>();
                                    Sub(back, x[col * rows], back, rows * n);
                                    PipeBarrier<PIPE_V>();
                                    Cast(lo, back, RoundMode::CAST_RINT, rows * n);
                                    Sync<HardEvent::V_MTE3>();
                                    DataCopy(prob[job * 65536 + col * m + rb * n], raw, rows * n);
                                    DataCopy(prob[job * 65536 + 65536 + col * m + rb * n], lo, rows * n);
                                    Sync<HardEvent::MTE3_V>();
                                }
                            }
                        }
                        if constexpr (fp32) {
                            Sync<HardEvent::V_MTE3>();
                            DataCopyPad(
                                prob[job * 65536 + rb * n], x[16384],
                                DataCopyExtParams{uint16_t(u / n), rows * n * 4, 0, (m - rows) * n * 4, 0});
                        }
                        if (u < fullU) {
                            Duplicate(x[u * rows], 0.0f, rows * n);
                            Sync<HardEvent::V_MTE3>();
                            DataCopy(prob[job * 65536 + u * m + rb * n], x[u * rows], rows * n);
                        }
                        CrossCoreSetFlag<2, PIPE_MTE3>(job * 2 + 1);
                        Sync<HardEvent::MTE3_MTE2>();
                    }
                }
            }
        }
    };
}


namespace ResidentHalfAttention {
    using DirectAttention::Sync;
    using DirectAttention::LoadA;
    using DirectAttention::LoadB;
    template <uint32_t S = 0, uint32_t D = 0> class Kernel {
      public:
        __aicore__ inline void Run(GM_ADDR qq, GM_ADDR kk, GM_ADDR vv, GM_ADDR oo, GM_ADDR workspace,
                                   GM_ADDR tiling) {
            auto t = (__gm__ FlashAttentionTilingData *)tiling;
            uint32_t length = t->length;
            uint32_t dim = t->dim;
            uint32_t s = S ? S : (length + 63) / 64 * 64;
            uint32_t d = D ? D : (dim + 15) / 16 * 16;
            uint32_t cores = t->cores;
            uint32_t heads = t->heads;
            uint32_t total = t->batches * heads;
            constexpr uint32_t m = S == 192 ? 96 : S == 256 ? 128 : 64;
            uint32_t bid = GetBlockIdx();
            if ASCEND_IS_AIV {
                bid /= 2;
            }
            auto ptr = (__gm__ float *)workspace + bid * 90112;
            GlobalTensor<float> ws;
            GlobalTensor<half> qi, ki, vi;
            GlobalTensor<half> out, qh, kh;
            GlobalTensor<half> vh, ph, pl;
            ws.SetGlobalBuffer(ptr);
            ph.SetGlobalBuffer((__gm__ half *)(ptr + 32768));
            pl.SetGlobalBuffer((__gm__ half *)(ptr + 49152));
            qh.SetGlobalBuffer((__gm__ half *)(ptr + 65536));
            kh.SetGlobalBuffer((__gm__ half *)(ptr + 73728));
            vh.SetGlobalBuffer((__gm__ half *)(ptr + 81920));
            qi.SetGlobalBuffer((__gm__ half *)qq);
            ki.SetGlobalBuffer((__gm__ half *)kk);
            vi.SetGlobalBuffer((__gm__ half *)vv);
            out.SetGlobalBuffer((__gm__ half *)oo);
            InitSocState();
            if ASCEND_IS_AIC {
                SetHF32Mode(false);
                LocalTensor<float> al1(TPosition::A1, 0, 16384);
                LocalTensor<float> bl1(TPosition::B1, 65536, 16384);
                LocalTensor<float> vl1(TPosition::B1, 131072, 16384);
                LocalTensor<float> ql1(TPosition::A1, 196608, 16384);
                LocalTensor<float> a(TPosition::A2, 0, 16384);
                LocalTensor<float> b(TPosition::B2, 0, 16384);
                LocalTensor<float> c(TPosition::CO1, 0, 32768);
                auto ah = ql1.ReinterpretCast<half>();
                auto bh = bl1.ReinterpretCast<half>();
                auto vl = vl1.ReinterpretCast<half>();
                auto ps = al1.ReinterpretCast<half>();
                auto a2h = a.ReinterpretCast<half>();
                auto b2h = b.ReinterpretCast<half>();
                for (uint32_t h = bid; h < total; h += cores) {
                    Nd2NzParams pk;
                    pk.ndNum = 1;
                    pk.nValue = s;
                    pk.dValue = d;
                    pk.srcDValue = d;
                    pk.dstNzC0Stride = s;
                    pk.dstNzNStride = 1;
                    if (dim == d && length == s) {
                        DataCopy(ah, qi[h * s * d], pk);
                        DataCopy(bh, ki[h * s * d], pk);
                        DataCopy(vl, vi[h * s * d], pk);
                    } else {
                        CrossCoreWaitFlag(2);
                        DataCopy(ah, qh, pk);
                        DataCopy(bh, kh, pk);
                        DataCopy(vl, vh, pk);
                        CrossCoreSetFlag<2, PIPE_MTE2>(3);
                    }
                    Sync<HardEvent::MTE2_MTE1>();
                    for (uint32_t start = 0; start < length; start += m) {
                        LoadData2DParams la;
                        la.repeatTimes = m / 16;
                        la.srcStride = 1;
                        la.dstGap = d / 16 - 1;
                        for (uint32_t j = 0; j < d / 16; ++j)
                            LoadData(a2h[j * 256], ah[j * s * 16 + start * 16], la);
                        LoadData2DParams lb;
                        lb.repeatTimes = s * d / 256;
                        lb.srcStride = 1;
                        LoadData(b2h, bh, lb);
                        Sync<HardEvent::MTE1_M>();
                        MmadParams mp;
                        mp.m = m;
                        mp.n = s;
                        mp.k = d;
                        mp.cmatrixInitVal = true;
                        Mmad(c, a2h, b2h, mp);
                        Sync<HardEvent::M_FIX>();
                        FixpipeParamsV220 fp;
                        fp.nSize = s;
                        fp.mSize = m;
                        fp.srcStride = m;
                        fp.dstStride = s;
                        fp.ndNum = 1;
                        Fixpipe<float, float, CFG_ROW_MAJOR>(ws, c, fp);
                        CrossCoreSetFlag<2, PIPE_FIX>(0);
                        Sync<HardEvent::M_MTE1>();
                        LoadData2DParams lv;
                        lv.repeatTimes = s / 16;
                        lv.srcStride = 1;
                        lv.dstGap = d / 16 - 1;
                        lv.ifTranspose = true;
                        for (uint32_t j = 0; j < d / 16; ++j)
                            LoadData(b2h[j * 256], vl[j * s * 16], lv);
                        CrossCoreWaitFlag(1);
                        Nd2NzParams pp;
                        pp.ndNum = 1;
                        pp.nValue = m;
                        pp.dValue = s;
                        pp.srcDValue = s;
                        pp.dstNzC0Stride = m;
                        pp.dstNzNStride = 1;
                        for (uint32_t part = 0; part < 1; ++part) {
                            DataCopy(ps, part == 0 ? ph : pl, pp);
                            Sync<HardEvent::MTE2_MTE1>();
                            LoadData2DParams lp;
                            lp.repeatTimes = m / 16;
                            lp.srcStride = 1;
                            lp.dstGap = s / 16 - 1;
                            for (uint32_t j = 0; j < s / 16; ++j)
                                LoadData(a2h[j * 256], ps[j * m * 16], lp);
                            Sync<HardEvent::MTE1_M>();
                            Sync<HardEvent::FIX_M>();
                            mp.n = d;
                            mp.k = s;
                            mp.cmatrixInitVal = part == 0;
                            Mmad(c, a2h, b2h, mp);
                            Sync<HardEvent::M_MTE1>();
                            Sync<HardEvent::MTE1_MTE2>();
                        }
                        Sync<HardEvent::M_FIX>();
                        fp.nSize = dim;
                        fp.mSize = length - start < m ? length - start : m;
                        fp.dstStride = dim;
                        fp.quantPre = QuantMode_t::F322F16;
                        Fixpipe<half, float, CFG_ROW_MAJOR>(out[(h * length + start) * dim], c, fp);
                        Sync<HardEvent::FIX_M>();
                        Sync<HardEvent::M_MTE1>();
                        Sync<HardEvent::MTE1_MTE2>();
                    }
                }
            } else {
                uint32_t sub = GetSubBlockIdx();
                uint32_t nr = s / 2;
                uint32_t rb = sub * nr;
                uint32_t valid = length > rb ? length - rb : 0;
                if (valid > nr)
                    valid = nr;
                LocalTensor<float> x(TPosition::VECCALC, 0, 16384);
                LocalTensor<float> tmp(TPosition::VECCALC, 65536, 4096);
                LocalTensor<float> sum(TPosition::VECCALC, 81920, 256);
                LocalTensor<float> br(TPosition::VECCALC, 82944, 1024);
                LocalTensor<half> raw(TPosition::VECCALC, 155648, 16384);
                LocalTensor<float> diagonal(TPosition::VECCALC, 90112, 16384);
                LocalTensor<uint8_t> selected(TPosition::VECCALC, 87040, 2048);
                constexpr uint32_t rows = m / 2;
                for (int32_t j = 0; j < 8; ++j)
                    diagonal.SetValue(j, float(j - int32_t(sub * rows)));
                Sync<HardEvent::S_V>();
                for (uint32_t col = 8; col < s; col *= 2) {
                    uint32_t count = s - col < col ? s - col : col;
                    Adds(diagonal[col], diagonal, float(int32_t(col)), count);
                    PipeBarrier<PIPE_V>();
                }
                for (uint32_t r = 1; r < rows; ++r)
                    Adds(diagonal[r * s], diagonal, -float(int32_t(r)), s);
                PipeBarrier<PIPE_V>();
                for (uint32_t h = bid; h < total; h += cores) {
                    if (dim != d || length != s) {
                        for (uint32_t pass = 0; pass < 3; ++pass) {
                            Duplicate(raw, half(0), nr * d);
                            Sync<HardEvent::V_MTE2>();
                            auto input = pass == 0 ? qi : pass == 1 ? ki : vi;
                            auto target = pass == 0 ? qh : pass == 1 ? kh : vh;
                            if (valid)
                                DataCopyPad(raw, input[(h * length + rb) * dim],
                                            DataCopyExtParams{uint16_t(valid), dim * 2, 0, 0, 0},
                                            DataCopyPadExtParams<half>{true, 0, uint8_t(d - dim), 0});
                            Sync<HardEvent::MTE2_MTE3>();
                            DataCopy(target[rb * d], raw, nr * d);
                            Sync<HardEvent::MTE3_V>();
                            Sync<HardEvent::MTE3_MTE2>();
                        }
                        CrossCoreSetFlag<2, PIPE_MTE3>(2);
                        CrossCoreWaitFlag(3);
                    }
                    for (uint32_t start = 0; start < length; start += m) {
                        CrossCoreWaitFlag(0);
                        DataCopy(x, ws[sub * rows * s], rows * s);
                        Sync<HardEvent::MTE2_V>();
                        Muls(x, x, float(t->scale), rows * s);
                        PipeBarrier<PIPE_V>();
                        if (t->causal && length == s) {
                            CompareScalar(selected, diagonal, float(int32_t(start)), CMPMODE::LE, rows * s);
                            PipeBarrier<PIPE_V>();
                            Select(x, selected, x, -3.402823466e38f, SELMODE::VSEL_TENSOR_SCALAR_MODE,
                                   rows * s);
                            PipeBarrier<PIPE_V>();
                        } else {
                            for (uint32_t r = 0; r < rows; ++r) {
                                uint32_t keep = t->causal ? start + sub * rows + r + 1 : length;
                                if (keep > length)
                                    keep = length;
                                for (uint32_t col = 0; col < s; col += 64) {
                                    uint32_t z = keep > col ? keep - col : 0;
                                    if (z < 64) {
                                        uint64_t bits[2] = {~uint64_t(0) << z, 0};
                                        Duplicate(x[r * s + col], -3.402823466e38f, bits, 1, 1, 8);
                                    }
                                }
                            }
                            PipeBarrier<PIPE_V>();
                        }
                        Max(tmp, x, x[64], uint64_t(64), rows, {1, 1, 1, 8, uint8_t(s / 8), uint8_t(s / 8)});
                        PipeBarrier<PIPE_V>();
                        for (uint32_t col = 128; col < s; col += 64) {
                            Max(tmp, tmp, x[col], uint64_t(64), rows, {1, 1, 1, 8, 8, uint8_t(s / 8)});
                            PipeBarrier<PIPE_V>();
                        }
                        WholeReduceMax(sum, tmp, 64, rows, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                        PipeBarrier<PIPE_V>();
                        Brcb(br, sum, rows / 8, {1, 8});
                        PipeBarrier<PIPE_V>();
                        for (uint32_t col = 0; col < s; col += 64)
                            Sub(x[col], x[col], br, uint64_t(64), rows,
                                {1, 1, 0, uint8_t(s / 8), uint8_t(s / 8), 1});
                        PipeBarrier<PIPE_V>();
                        Exp(x, x, rows * s);
                        PipeBarrier<PIPE_V>();
                        Add(tmp, x, x[64], uint64_t(64), rows, {1, 1, 1, 8, uint8_t(s / 8), uint8_t(s / 8)});
                        PipeBarrier<PIPE_V>();
                        for (uint32_t col = 128; col < s; col += 64) {
                            Add(tmp, tmp, x[col], uint64_t(64), rows, {1, 1, 1, 8, 8, uint8_t(s / 8)});
                            PipeBarrier<PIPE_V>();
                        }
                        WholeReduceSum(sum, tmp, 64, rows, 1, 1, 8);
                        Duplicate(sum[128], 1.0f, rows);
                        PipeBarrier<PIPE_V>();
                        Div(sum, sum[128], sum, rows);
                        PipeBarrier<PIPE_V>();
                        Brcb(br, sum, rows / 8, {1, 8});
                        PipeBarrier<PIPE_V>();
                        for (uint32_t col = 0; col < s; col += 64)
                            Mul(x[col], x[col], br, uint64_t(64), rows,
                                {1, 1, 0, uint8_t(s / 8), uint8_t(s / 8), 1});
                        Cast(raw, x, RoundMode::CAST_RINT, rows * s);
                        Sync<HardEvent::V_MTE3>();
                        DataCopy(ph[sub * rows * s], raw, rows * s);
                        CrossCoreSetFlag<2, PIPE_MTE3>(1);
                        Sync<HardEvent::MTE3_V>();
                        Sync<HardEvent::MTE3_MTE2>();
                    }
                }
            }
        }
    };
}


namespace FullPaddedAttention {
    using DirectAttention::Sync;
    using DirectAttention::LoadA;
    using DirectAttention::LoadB;
    template <uint32_t S = 0, uint32_t D = 0> class Kernel {
      public:
        __aicore__ inline void Run(GM_ADDR qq, GM_ADDR kk, GM_ADDR vv, GM_ADDR oo, GM_ADDR workspace,
                                   GM_ADDR tiling) {
            auto t = (__gm__ FlashAttentionTilingData *)tiling;
            uint32_t length = t->length;
            uint32_t dim = t->dim;
            uint32_t s = S ? S : (length + 63) / 64 * 64;
            uint32_t d = D ? D : (dim + 15) / 16 * 16;
            uint32_t cores = t->cores;
            uint32_t heads = t->heads;
            uint32_t total = t->batches * heads;
            constexpr uint32_t m = S;
            uint32_t bid = GetBlockIdx();
            if ASCEND_IS_AIV {
                bid /= 2;
            }
            auto ptr = (__gm__ float *)workspace + bid * 524288;
            GlobalTensor<float> ws;
            GlobalTensor<half> qi, ki, vi;
            GlobalTensor<half> out, qh, kh;
            GlobalTensor<half> vh, ph, pl;
            ws.SetGlobalBuffer(ptr);
            ph.SetGlobalBuffer((__gm__ half *)(ptr + 65536));
            pl.SetGlobalBuffer((__gm__ half *)(ptr + 98304));
            qh.SetGlobalBuffer((__gm__ half *)(ptr + 131072));
            kh.SetGlobalBuffer((__gm__ half *)(ptr + 139264));
            vh.SetGlobalBuffer((__gm__ half *)(ptr + 147456));
            qi.SetGlobalBuffer((__gm__ half *)qq);
            ki.SetGlobalBuffer((__gm__ half *)kk);
            vi.SetGlobalBuffer((__gm__ half *)vv);
            out.SetGlobalBuffer((__gm__ half *)oo);
            InitSocState();
            if ASCEND_IS_AIC {
                SetHF32Mode(false);
                LocalTensor<float> al1(TPosition::A1, 0, 32768);
                LocalTensor<float> bl1(TPosition::B1, 65536, 16384);
                LocalTensor<float> vl1(TPosition::B1, 131072, 16384);
                LocalTensor<float> ql1(TPosition::A1, 327680, 16384);
                LocalTensor<float> a(TPosition::A2, 0, 16384);
                LocalTensor<float> b(TPosition::B2, 0, 16384);
                LocalTensor<float> c(TPosition::CO1, 0, 32768);
                auto ah = ql1.ReinterpretCast<half>();
                auto bh = bl1.ReinterpretCast<half>();
                auto vl = vl1.ReinterpretCast<half>();
                auto ps = al1.ReinterpretCast<half>();
                auto a2h = a.ReinterpretCast<half>();
                auto b2h = b.ReinterpretCast<half>();
                for (uint32_t task = bid; task < (total + 2) / 3; task += cores) {
                    uint32_t count = total - task * 3 >= 3 ? 3 : total - task * 3;
                    for (uint32_t job = 0; job < count; ++job) {
                        uint32_t h = task * 3 + job;
                        ws.SetGlobalBuffer(ptr + job * 65536);
                        ph.SetGlobalBuffer((__gm__ half *)(ptr + 196608 + job * 36864));
                        pl.SetGlobalBuffer((__gm__ half *)(ptr + 196608 + job * 36864 + 18432));
                        Nd2NzParams pk;
                        pk.ndNum = 1;
                        pk.nValue = s;
                        pk.dValue = d;
                        pk.srcDValue = d;
                        pk.dstNzC0Stride = s;
                        pk.dstNzNStride = 1;
                        CrossCoreWaitFlag(6 + job * 2);
                        qh.SetGlobalBuffer((__gm__ half *)(ptr + 327680 + job * 24576));
                        kh.SetGlobalBuffer((__gm__ half *)(ptr + 335872 + job * 24576));
                        vh.SetGlobalBuffer((__gm__ half *)(ptr + 344064 + job * 24576));
                        DataCopy(ah, qh, pk);
                        DataCopy(bh, kh, pk);
                        DataCopy(vl[job * 32768], vh, pk);

                        Sync<HardEvent::MTE2_MTE1>();
                        uint32_t start = 0;
                        LoadData2DParams la;
                        la.repeatTimes = m / 16;
                        la.srcStride = 1;
                        la.dstGap = d / 16 - 1;
                        for (uint32_t j = 0; j < d / 16; ++j)
                            LoadData(a2h[j * 256], ah[j * s * 16 + start * 16], la);
                        MmadParams mp;
                        mp.m = m;
                        mp.n = s / 2;
                        mp.k = d;
                        mp.cmatrixInitVal = true;
                        FixpipeParamsV220 fp;
                        fp.nSize = s / 2;
                        fp.mSize = m;
                        fp.srcStride = m;
                        fp.dstStride = s;
                        fp.ndNum = 1;
                        for (uint32_t col = 0; col < s; col += s / 2) {
                            LoadData2DParams lb;
                            lb.repeatTimes = s / 32;
                            lb.srcStride = 1;
                            for (uint32_t j = 0; j < d / 16; ++j)
                                LoadData(b2h[j * s / 2 * 16], bh[j * s * 16 + col * 16], lb);
                            if (t->causal && col) {
                                la.repeatTimes = m / 32;
                                for (uint32_t j = 0; j < d / 16; ++j)
                                    LoadData(a2h[j * 256], ah[j * s * 16 + (m / 2) * 16], la);
                                mp.m = m / 2;
                                fp.mSize = m / 2;
                                fp.srcStride = m / 2;
                            }
                            Sync<HardEvent::MTE1_M>();
                            Mmad(c, a2h, b2h, mp);
                            Sync<HardEvent::M_FIX>();
                            Fixpipe<float, float, CFG_ROW_MAJOR>(
                                ws[col + (t->causal && col ? (m / 2) * s : 0)], c, fp);
                            Sync<HardEvent::FIX_M>();
                            Sync<HardEvent::M_MTE1>();
                        }
                        CrossCoreSetFlag<2, PIPE_FIX>(job * 2);
                        Sync<HardEvent::MTE1_MTE2>();
                    }
                    for (uint32_t job = 0; job < count; ++job) {
                        uint32_t h = task * 3 + job;
                        ws.SetGlobalBuffer(ptr + job * 65536);
                        ph.SetGlobalBuffer((__gm__ half *)(ptr + 196608 + job * 36864));
                        pl.SetGlobalBuffer((__gm__ half *)(ptr + 196608 + job * 36864 + 18432));
                        CrossCoreWaitFlag(1 + job * 2);
                        LoadData2DParams lv;
                        lv.repeatTimes = s / 16;
                        lv.srcStride = 1;
                        lv.dstGap = d / 16 - 1;
                        lv.ifTranspose = true;
                        for (uint32_t j = 0; j < d / 16; ++j)
                            LoadData(b2h[j * 256], vl[job * 32768 + j * s * 16], lv);
                        for (uint32_t start = 0; start < m; start += m / 2) {
                            uint32_t width = t->causal && start == 0 ? s / 2 : s;
                            Nd2NzParams pp;
                            pp.ndNum = m / 32;
                            pp.nValue = 16;
                            pp.dValue = width;
                            pp.srcDValue = s;
                            pp.srcNdMatrixStride = 16 * s;
                            pp.dstNzC0Stride = 16;
                            pp.dstNzNStride = 1;
                            pp.dstNzMatrixStride = 16 * width;
                            DataCopy(ps, ph[start * s], pp);
                            DataCopy(ps[32768], pl[start * s], pp);
                            Sync<HardEvent::MTE2_MTE1>();
                            LoadData2DParams lp;
                            lp.repeatTimes = (m / 2) * width / 256;
                            lp.srcStride = 1;
                            MmadParams mp;
                            mp.m = m / 2;
                            mp.n = d;
                            mp.k = width;
                            for (uint32_t part = 0; part < 2; ++part) {
                                LoadData(a2h, ps[part * 32768], lp);
                                Sync<HardEvent::MTE1_M>();
                                mp.cmatrixInitVal = part == 0;
                                Mmad(c, a2h, b2h, mp);
                                Sync<HardEvent::M_MTE1>();
                            }
                            Sync<HardEvent::M_FIX>();
                            FixpipeParamsV220 fp;
                            fp.srcStride = m / 2;
                            fp.ndNum = 1;
                            fp.nSize = dim;
                            fp.mSize = m / 2;
                            fp.dstStride = dim;
                            fp.quantPre = QuantMode_t::F322F16;
                            Fixpipe<half, float, CFG_ROW_MAJOR>(out[(h * length + start) * dim], c, fp);
                            Sync<HardEvent::FIX_M>();
                            Sync<HardEvent::MTE1_MTE2>();
                        }
                    }
                }
            } else {
                TPipe pipe;
                uint32_t sub = GetSubBlockIdx();
                uint32_t nr = s / 2;
                uint32_t rb = sub * nr;
                uint32_t valid = length > rb ? length - rb : 0;
                if (valid > nr)
                    valid = nr;
                LocalTensor<float> x(TPosition::VECCALC, 0, 32768);
                LocalTensor<float> tmp(TPosition::VECCALC, 131072, 8192);
                LocalTensor<float> sum(TPosition::VECCALC, 163840, 256);
                LocalTensor<float> br(TPosition::VECCALC, 164864, 1024);
                LocalTensor<half> raw(TPosition::VECCALC, 131072, 16384);
                LocalTensor<uint8_t> selected(TPosition::VECCALC, 184320, 4096);
                constexpr uint32_t rows = m / 2;
                LocalTensor<uint32_t> offsets(TPosition::VECCALC, 73728, 3840);
                LocalTensor<uint32_t> packed(TPosition::VECCALC, 90112, 4096);
                CreateVecIndex(tmp, 8.0f, 40);
                CreateVecIndex(tmp[64], 0.0f, rows);
                PipeBarrier<PIPE_V>();
                Muls(tmp, tmp, 4.0f, 40);
                Muls(tmp[64], tmp[64], float(int32_t(dim * 2)), rows);
                PipeBarrier<PIPE_V>();
                Cast(tmp[512].ReinterpretCast<int32_t>(), tmp, RoundMode::CAST_RINT, 40);
                Cast(tmp[192].ReinterpretCast<int32_t>(), tmp[64], RoundMode::CAST_RINT, rows);
                PipeBarrier<PIPE_V>();
                Brcb(br, tmp[192], rows / 8, {1, 8});
                PipeBarrier<PIPE_V>();
                Add(offsets.ReinterpretCast<int32_t>(), tmp[512].ReinterpretCast<int32_t>(),
                    br.ReinterpretCast<int32_t>(), uint64_t(40), rows, {1, 1, 0, 5, 0, 1});
                PipeBarrier<PIPE_V>();
                uint64_t padMask[2] = {0xF000000000ULL, 0};
                Duplicate(offsets, uint32_t(0), padMask, rows, 1, 5);
                Duplicate(packed, uint32_t(0), 8);
                PipeBarrier<PIPE_V>();
                if (t->causal) {
                    Sync<HardEvent::V_S>();
                    auto pattern = tmp.ReinterpretCast<uint32_t>();
                    auto flags = tmp[1024].ReinterpretCast<uint32_t>();
                    auto output = selected.ReinterpretCast<uint32_t>();
                    auto gatherBits = sum.ReinterpretCast<uint32_t>();
                    for (uint32_t r = 0; r < 32; ++r)
                        pattern.SetValue(r, r == 31 ? ~uint32_t(0) : (uint32_t(1) << (r + 1)) - 1);
                    gatherBits.SetValue(0, 0x3F3F3F3FU);
                    gatherBits.SetValue(1, 0x3F3F3F3FU);
                    Sync<HardEvent::S_V>();
                    Brcb(tmp[64], tmp, 4, {1, 8});
                    PipeBarrier<PIPE_V>();
                    for (uint32_t group = 0; group < 3; ++group) {
                        DataCopy(flags, pattern[64], 256);
                        PipeBarrier<PIPE_V>();
                        uint32_t word = sub * 3 + group;
                        uint64_t left[2] = {((uint64_t(1) << word) - 1) * 0x0101010101010101ULL, 0},
                                 right[2] = {
                                     (255 - ((uint64_t(1) << (word + 1)) - 1)) * 0x0101010101010101ULL, 0};
                        if (word)
                            Duplicate(flags, ~uint32_t(0), left, 4, 1, 8);
                        Duplicate(flags, uint32_t(0), right, 4, 1, 8);
                        PipeBarrier<PIPE_V>();
                        uint64_t reserved;
                        GatherMask(output[group * 192], flags, gatherBits, false, 0, {1, 4, 8, 0}, reserved);
                        PipeBarrier<PIPE_V>();
                    }
                }
                for (uint32_t task = bid; task < (total + 2) / 3; task += cores) {
                    uint32_t count = total - task * 3 >= 3 ? 3 : total - task * 3;
                    for (uint32_t job = 0; job < count; ++job) {
                        uint32_t h = task * 3 + job;
                        qh.SetGlobalBuffer((__gm__ half *)(ptr + 327680 + job * 24576));
                        kh.SetGlobalBuffer((__gm__ half *)(ptr + 335872 + job * 24576));
                        vh.SetGlobalBuffer((__gm__ half *)(ptr + 344064 + job * 24576));
                        for (uint32_t pass = 0; pass < 3; ++pass) {
                            auto input = pass == 0 ? qi : pass == 1 ? ki : vi;
                            auto target = pass == 0 ? qh : pass == 1 ? kh : vh;
                            Sync<HardEvent::V_MTE2>();
                            DataCopy(packed[8].ReinterpretCast<half>(), input[(h * length + rb) * dim],
                                     nr * dim);
                            Sync<HardEvent::MTE2_V>();
                            Gather(raw.ReinterpretCast<uint32_t>(), packed, offsets, 0, nr * d / 2);
                            Sync<HardEvent::V_MTE3>();
                            DataCopy(target[rb * d], raw, nr * d);
                            Sync<HardEvent::MTE3_V>();
                        }
                        CrossCoreSetFlag<2, PIPE_MTE3>(6 + job * 2);
                    }
                    for (uint32_t job = 0; job < count; ++job) {
                        uint32_t h = task * 3 + job;
                        ws.SetGlobalBuffer(ptr + job * 65536);
                        ph.SetGlobalBuffer((__gm__ half *)(ptr + 196608 + job * 36864));
                        pl.SetGlobalBuffer((__gm__ half *)(ptr + 196608 + job * 36864 + 18432));

                        for (uint32_t start = 0; start < length; start += m) {
                            Sync<HardEvent::MTE3_V>();
                            CrossCoreWaitFlag(job * 2);
                            if (t->causal && sub == 0) {
                                Duplicate(x, -3.402823466e38f, rows * s);
                                Sync<HardEvent::V_MTE2>();
                                DataCopyPad(
                                    x, ws,
                                    DataCopyExtParams{uint16_t(rows), (s / 2) * 4, (s / 2) * 4, s / 16, 0},
                                    DataCopyPadExtParams<float>{false, 0, 0, 0});
                            } else
                                DataCopy(x, ws[sub * rows * s], rows * s);
                            Sync<HardEvent::MTE2_V>();
                            Muls(x, x, float(t->scale), rows * s);
                            PipeBarrier<PIPE_V>();
                            if (t->causal) {
                                Select(x, selected, x, -3.402823466e38f, SELMODE::VSEL_TENSOR_SCALAR_MODE,
                                       rows * s);
                                PipeBarrier<PIPE_V>();
                            }
                            Max(tmp, x, x[64], uint64_t(64), rows,
                                {1, 1, 1, 8, uint8_t(s / 8), uint8_t(s / 8)});
                            PipeBarrier<PIPE_V>();
                            for (uint32_t col = 128; col < s; col += 64) {
                                Max(tmp, tmp, x[col], uint64_t(64), rows, {1, 1, 1, 8, 8, uint8_t(s / 8)});
                                PipeBarrier<PIPE_V>();
                            }
                            WholeReduceMax(sum, tmp, 64, rows, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                            PipeBarrier<PIPE_V>();
                            Brcb(br, sum, rows / 8, {1, 8});
                            PipeBarrier<PIPE_V>();
                            for (uint32_t col = 0; col < s; col += 64)
                                Sub(x[col], x[col], br, uint64_t(64), rows,
                                    {1, 1, 0, uint8_t(s / 8), uint8_t(s / 8), 1});
                            PipeBarrier<PIPE_V>();
                            Exp(x, x, rows * s);
                            PipeBarrier<PIPE_V>();
                            Add(tmp, x, x[64], uint64_t(64), rows,
                                {1, 1, 1, 8, uint8_t(s / 8), uint8_t(s / 8)});
                            PipeBarrier<PIPE_V>();
                            for (uint32_t col = 128; col < s; col += 64) {
                                Add(tmp, tmp, x[col], uint64_t(64), rows, {1, 1, 1, 8, 8, uint8_t(s / 8)});
                                PipeBarrier<PIPE_V>();
                            }
                            WholeReduceSum(sum, tmp, 64, rows, 1, 1, 8);
                            Duplicate(sum[128], 1.0f, rows);
                            PipeBarrier<PIPE_V>();
                            Div(sum, sum[128], sum, rows);
                            PipeBarrier<PIPE_V>();
                            Brcb(br, sum, rows / 8, {1, 8});
                            PipeBarrier<PIPE_V>();
                            for (uint32_t col = 0; col < s; col += 64)
                                Mul(x[col], x[col], br, uint64_t(64), rows,
                                    {1, 1, 0, uint8_t(s / 8), uint8_t(s / 8), 1});
                            LocalTensor<half> residual(TPosition::VECCALC, 144384, 6656);
                            LocalTensor<float> back(TPosition::VECCALC, 157696, 6656);
                            for (uint32_t off = 0; off < rows * s; off += 6656) {
                                uint32_t count = rows * s - off;
                                if (count > 6656)
                                    count = 6656;
                                Cast(raw, x[off], RoundMode::CAST_RINT, count);
                                PipeBarrier<PIPE_V>();
                                Cast(back, raw, RoundMode::CAST_NONE, count);
                                PipeBarrier<PIPE_V>();
                                Sub(back, x[off], back, count);
                                PipeBarrier<PIPE_V>();
                                Cast(residual, back, RoundMode::CAST_RINT, count);
                                Sync<HardEvent::V_MTE3>();
                                DataCopy(ph[sub * rows * s + off], raw, count);
                                DataCopy(pl[sub * rows * s + off], residual, count);
                                Sync<HardEvent::MTE3_V>();
                            }
                            CrossCoreSetFlag<2, PIPE_MTE3>(1 + job * 2);
                            Sync<HardEvent::MTE3_MTE2>();
                        }
                    }
                }
            }
        }
    };
}


namespace FullHalfAttention {
    using DirectAttention::Sync;
    __aicore__ inline uint32_t Task(uint32_t bid, uint32_t job, uint32_t groups, uint32_t tail,
                                    uint32_t cores, bool balance) {
        if (!balance)
            return job;
        if (bid < tail)
            return job + 1 < groups * 2 ? bid * groups * 2 + job + 1 : (cores * groups + bid) * 2 + 1;
        if (job < groups * 2)
            return bid * groups * 2 + job;
        return bid < tail * 2 ? (bid - tail) * groups * 2 : (cores * groups + bid - tail * 2) * 2;
    }

    template <uint32_t S = 0, uint32_t D = 0> class Kernel {
      public:
        __aicore__ inline void Run(GM_ADDR qq, GM_ADDR kk, GM_ADDR vv, GM_ADDR oo, GM_ADDR workspace,
                                   GM_ADDR tiling) {
            auto t = (__gm__ FlashAttentionTilingData *)tiling;
            uint32_t s = 256;
            uint32_t d = D ? D : t->dim;
            uint32_t cores = t->cores;
            uint32_t total = t->batches * t->heads * 2;
            uint32_t bid = GetBlockIdx();
            if ASCEND_IS_AIV {
                bid /= 2;
            }
            constexpr uint32_t m = 128;
            constexpr uint32_t rows = 64;
            uint32_t chunk = (total + cores - 1) / cores;
            uint32_t first = bid * chunk;
            uint32_t end = first + chunk;
            if (end > total)
                end = total;
            uint32_t groups = total / 2 / cores;
            uint32_t tail = total / 2 % cores;
            bool balance = t->causal && groups > 0 && groups <= 3 && tail * 3 <= cores;
            if (balance) {
                first = 0;
                end = groups * 2 + (bid >= tail && bid < tail * 3 ? 1 : 0);
            }
            auto ptr = (__gm__ float *)workspace + bid * 524416;
            GlobalTensor<float> ws;
            GlobalTensor<half> q, k, v;
            GlobalTensor<half> out, ph, pl;
            q.SetGlobalBuffer((__gm__ half *)qq);
            k.SetGlobalBuffer((__gm__ half *)kk);
            v.SetGlobalBuffer((__gm__ half *)vv);
            out.SetGlobalBuffer((__gm__ half *)oo);
            InitSocState();
            if ASCEND_IS_AIC {
                SetHF32Mode(false);
                SetMMRowMajor();
                LocalTensor<half> prob(TPosition::A1, 0, 32768);
                LocalTensor<half> kh(TPosition::B1, 65536, 32768);
                LocalTensor<half> vl(TPosition::B1, 131072, 131072);
                LocalTensor<half> qh(TPosition::A1, 393216, 32768);
                LocalTensor<half> a(TPosition::A2, 0, 32768);
                LocalTensor<half> b(TPosition::B2, 0, 32768);
                LocalTensor<float> c(TPosition::CO1, 0, 32768);
                for (uint32_t base = first; base < end; base += 7) {
                    uint32_t count = end - base;
                    if (count > 7)
                        count = 7;
                    uint32_t previous = ~uint32_t(0);
                    uint32_t slot = ~uint32_t(0);
                    for (uint32_t job = 0; job < count; ++job) {
                        uint32_t task = Task(bid, base + job, groups, tail, cores, balance);
                        uint32_t h = task / 2;
                        uint32_t start = task % 2 * m;
                        uint32_t u = t->causal && start == 0 ? 128 : 256;
                        if (h != previous) {
                            ++slot;
                            previous = h;
                        }
                        if (job == 0 || h != Task(bid, base + job - 1, groups, tail, cores, balance) / 2) {
                            Nd2NzParams pk;
                            pk.ndNum = 1;
                            pk.nValue = s;
                            pk.dValue = d;
                            pk.srcDValue = d;
                            pk.dstNzC0Stride = s;
                            pk.dstNzNStride = 1;
                            auto pq = pk;
                            pq.ndNum = s / 16;
                            pq.nValue = 16;
                            pq.srcNdMatrixStride = 16 * d;
                            pq.dstNzC0Stride = 16;
                            pq.dstNzMatrixStride = 16 * d;
                            auto prefix = pk;
                            prefix.nValue = u;
                            DataCopy(qh, q[h * s * d], pq);
                            DataCopy(kh, k[h * s * d], prefix);
                            Sync<HardEvent::MTE2_MTE1>();
                            if (u < s) {
                                prefix.nValue = s - u;
                                DataCopy(kh[u * 16], k[h * s * d + u * d], prefix);
                            }
                            DataCopy(vl[slot * 32768], v[h * s * d], pq);
                        } else
                            Sync<HardEvent::MTE2_MTE1>();
                        LoadData2DParams la;
                        la.repeatTimes = m * d / 256;
                        la.srcStride = 1;
                        LoadData(a, qh[start * d], la);
                        LoadData2DParams lb;
                        lb.repeatTimes = u / 16;
                        lb.srcStride = 1;
                        for (uint32_t j = 0; j < d / 16; ++j)
                            LoadData(b[j * u * 16], kh[j * s * 16], lb);
                        Sync<HardEvent::MTE1_M>();
                        MmadParams mp;
                        mp.m = m;
                        mp.n = u;
                        mp.k = d;
                        mp.cmatrixInitVal = true;
                        mp.unitFlag = 3;
                        Mmad(c, a, b, mp);
                        ws.SetGlobalBuffer(ptr + job * 32768);
                        FixpipeParamsV220 fp;
                        fp.nSize = u;
                        fp.mSize = rows;
                        fp.srcStride = m;
                        fp.dstStride = u;
                        fp.ndNum = 1;
                        fp.unitFlag = 3;
                        Fixpipe<float, float, CFG_ROW_MAJOR>(ws, c, fp);
                        CrossCoreSetFlag<2, PIPE_FIX>(job * 2);
                        Fixpipe<float, float, CFG_ROW_MAJOR>(ws[rows * u], c[rows * 16], fp);
                        CrossCoreSetFlag<2, PIPE_FIX>(job * 2);
                        Sync<HardEvent::M_MTE1>();
                        Sync<HardEvent::MTE1_MTE2>();
                    }
                    previous = ~uint32_t(0);
                    slot = ~uint32_t(0);
                    for (uint32_t job = 0; job < count; ++job) {
                        uint32_t task = Task(bid, base + job, groups, tail, cores, balance);
                        uint32_t h = task / 2;
                        uint32_t start = task % 2 * m;
                        uint32_t u = t->causal && start == 0 ? 128 : 256;
                        if (h != previous) {
                            ++slot;
                            previous = h;
                        }
                        ph.SetGlobalBuffer((__gm__ half *)(ptr + 262144 + job * 32768));
                        pl.SetGlobalBuffer((__gm__ half *)(ptr + 262144 + job * 32768 + 16384));
                        CrossCoreWaitFlag(job * 2 + 1);
                        Nd2NzParams pp;
                        pp.ndNum = m / 16;
                        pp.nValue = 16;
                        pp.dValue = 128;
                        pp.srcDValue = u;
                        pp.srcNdMatrixStride = 16 * u;
                        pp.dstNzC0Stride = 16;
                        pp.dstNzNStride = 1;
                        pp.dstNzMatrixStride = 16 * 128;
                        MmadParams mp;
                        mp.m = m;
                        mp.n = d;
                        mp.k = 128;
                        for (uint32_t col = 0; col < u; col += 128) {
                            DataCopy(prob, ph[col], pp);
                            DataCopy(prob[16384], pl[col], pp);
                            Sync<HardEvent::MTE2_MTE1>();
                            LoadData2DParams lp;
                            lp.repeatTimes = m * 128 / 256;
                            lp.srcStride = 1;
                            for (uint32_t part = 0; part < 2; ++part)
                                LoadData(a[part * 16384], prob[part * 16384], lp);
                            LoadData2DParams lv;
                            lv.repeatTimes = 128 * d / 256;
                            lv.srcStride = 1;
                            lv.ifTranspose = true;
                            LoadData(b, vl[slot * 32768 + col * d], lv);
                            Sync<HardEvent::MTE1_M>();
                            for (uint32_t part = 0; part < 2; ++part) {
                                mp.cmatrixInitVal = col == 0 && part == 0;
                                mp.unitFlag = col + 128 == u && part == 1 ? 3 : 2;
                                Mmad(c, a[part * 16384], b, mp);
                            }
                            Sync<HardEvent::M_MTE1>();
                            Sync<HardEvent::MTE1_MTE2>();
                        }
                        FixpipeParamsV220 fp;
                        fp.nSize = d;
                        fp.mSize = m;
                        fp.srcStride = m;
                        fp.dstStride = d;
                        fp.ndNum = 1;
                        fp.quantPre = QuantMode_t::F322F16;
                        fp.unitFlag = 3;
                        Fixpipe<half, float, CFG_ROW_MAJOR>(out[(h * s + start) * d], c, fp);
                    }
                }
                Sync<HardEvent::FIX_M>();
            } else {
                constexpr uint32_t nr = 32;
                uint32_t sub = GetSubBlockIdx();
                LocalTensor<float> x(TPosition::VECCALC, 0, 16384);
                LocalTensor<float> tmp(TPosition::VECCALC, 65536, 4096);
                LocalTensor<float> sum(TPosition::VECCALC, 81920, 256);
                LocalTensor<float> br(TPosition::VECCALC, 82944, 512);
                LocalTensor<float> back(TPosition::VECCALC, 163840, 8192);
                LocalTensor<half> raw(TPosition::VECCALC, 98304, 16384);
                LocalTensor<half> residual(TPosition::VECCALC, 131072, 16384);
                LocalTensor<uint8_t> selected(TPosition::VECCALC, 86016, 512);
                auto bits = selected.ReinterpretCast<uint32_t>();
                if (t->causal) {
                    for (uint32_t r = 0; r < 32; ++r) {
                        uint32_t value = r == 31 ? ~uint32_t(0) : (uint32_t(1) << (r + 1)) - 1;
                        bits.SetValue(2 * r, value);
                        bits.SetValue(2 * r + 1, 0);
                        bits.SetValue(64 + 2 * r, ~uint32_t(0));
                        bits.SetValue(65 + 2 * r, value);
                    }
                    Sync<HardEvent::S_V>();
                }
                for (uint32_t base = first; base < end; base += 7) {
                    uint32_t count = end - base;
                    if (count > 7)
                        count = 7;
                    uint32_t initial = Task(bid, base, groups, tail, cores, balance);
                    uint32_t start0 = initial % 2 * m;
                    uint32_t full0 = t->causal && start0 == 0 ? 128 : 256;
                    uint32_t width = t->causal ? (start0 + sub * nr + nr + 63) / 64 * 64 : full0;
                    ws.SetGlobalBuffer(ptr);
                    CrossCoreWaitFlag(0);
                    DataCopyPad(x, ws[sub * nr * full0],
                                DataCopyExtParams{nr, width * 4, (full0 - width) * 4, 0, 0},
                                DataCopyPadExtParams<float>{false, 0, 0, 0});
                    SetFlag<HardEvent::MTE2_V>(2);
                    for (uint32_t chunk = 0; chunk < count * 2; ++chunk) {
                        uint32_t job = chunk / 2;
                        uint32_t part = chunk % 2;
                        uint32_t task = Task(bid, base + job, groups, tail, cores, balance);
                        uint32_t start = task % 2 * m;
                        uint32_t full = t->causal && start == 0 ? 128 : 256;
                        uint32_t rb = (part ? 3 - sub : sub) * nr;
                        uint32_t u = t->causal ? (start + rb + nr + 63) / 64 * 64 : full;
                        auto z = x[part * 8192];
                        WaitFlag<HardEvent::MTE2_V>(event_t(2 + part));
                        Sync<HardEvent::V_MTE2>();
                        if (chunk + 1 < count * 2) {
                            uint32_t next = chunk + 1;
                            uint32_t nj = next / 2;
                            uint32_t np = next % 2;
                            uint32_t nt = Task(bid, base + nj, groups, tail, cores, balance);
                            uint32_t ns = nt % 2 * m;
                            uint32_t nf = t->causal && ns == 0 ? 128 : 256;
                            uint32_t nrbase = (np ? 3 - sub : sub) * nr;
                            uint32_t nu = t->causal ? (ns + nrbase + nr + 63) / 64 * 64 : nf;
                            GlobalTensor<float> prefetch;
                            prefetch.SetGlobalBuffer(ptr + nj * 32768);
                            CrossCoreWaitFlag(nj * 2);
                            DataCopyPad(x[np * 8192], prefetch[nrbase * nf],
                                        DataCopyExtParams{nr, nu * 4, (nf - nu) * 4, 0, 0},
                                        DataCopyPadExtParams<float>{false, 0, 0, 0});
                            SetFlag<HardEvent::MTE2_V>(event_t(2 + np));
                        }
                        Muls(z, z, float(t->scale), nr * u);
                        PipeBarrier<PIPE_V>();
                        if (t->causal) {
                            Select(z[u - 64], selected[rb % 64 ? 256 : 0], z[u - 64], -3.402823466e38f,
                                   SELMODE::VSEL_TENSOR_SCALAR_MODE, uint64_t(64), nr,
                                   {1, 1, 1, uint8_t(u / 8), uint8_t(u / 8), 8});
                            PipeBarrier<PIPE_V>();
                        }
                        BlockReduceMax(tmp, z, uint8_t(nr * u / 64), uint64_t(64), 1, 1, 8);
                        PipeBarrier<PIPE_V>();
                        WholeReduceMax(sum, tmp, u / 8, nr, 1, 1, u / 64, ReduceOrder::ORDER_ONLY_VALUE);
                        PipeBarrier<PIPE_V>();
                        Brcb(br, sum, nr / 8, {1, 8});
                        PipeBarrier<PIPE_V>();
                        for (uint32_t col = 0; col < u; col += 64)
                            Sub(z[col], z[col], br, uint64_t(64), nr,
                                {1, 1, 0, uint8_t(u / 8), uint8_t(u / 8), 1});
                        PipeBarrier<PIPE_V>();
                        Exp(z, z, nr * u);
                        PipeBarrier<PIPE_V>();
                        BlockReduceSum(tmp, z, uint8_t(nr * u / 64), uint64_t(64), 1, 1, 8);
                        PipeBarrier<PIPE_V>();
                        WholeReduceSum(sum, tmp, u / 8, nr, 1, 1, u / 64);
                        Duplicate(sum[128], 1.0f, nr);
                        PipeBarrier<PIPE_V>();
                        Div(sum, sum[128], sum, nr);
                        PipeBarrier<PIPE_V>();
                        Brcb(br, sum, nr / 8, {1, 8});
                        PipeBarrier<PIPE_V>();
                        for (uint32_t col = 0; col < u; col += 64)
                            Mul(z[col], z[col], br, uint64_t(64), nr,
                                {1, 1, 0, uint8_t(u / 8), uint8_t(u / 8), 1});
                        PipeBarrier<PIPE_V>();
                        if (part == 0 && (job || base != first))
                            Sync<HardEvent::MTE3_V>();
                        uint32_t offset = part * nr * full;
                        if (u < full) {
                            Duplicate(raw[offset + u], half(0), uint64_t(64), nr, 1, uint8_t(full / 16));
                            Duplicate(residual[offset + u], half(0), uint64_t(64), nr, 1, uint8_t(full / 16));
                        }
                        for (uint32_t col = 0; col < u; col += 64)
                            Cast(raw[offset + col], z[col], RoundMode::CAST_RINT, uint64_t(64), nr,
                                 {1, 1, uint8_t(full / 16), uint8_t(u / 8)});
                        PipeBarrier<PIPE_V>();
                        for (uint32_t col = 0; col < u; col += 64)
                            Cast(back[col], raw[offset + col], RoundMode::CAST_NONE, uint64_t(64), nr,
                                 {1, 1, uint8_t(u / 8), uint8_t(full / 16)});
                        PipeBarrier<PIPE_V>();
                        Sub(back, z, back, nr * u);
                        PipeBarrier<PIPE_V>();
                        for (uint32_t col = 0; col < u; col += 64)
                            Cast(residual[offset + col], back[col], RoundMode::CAST_RINT, uint64_t(64), nr,
                                 {1, 1, uint8_t(full / 16), uint8_t(u / 8)});
                        if (part) {
                            ph.SetGlobalBuffer((__gm__ half *)(ptr + 262144 + job * 32768));
                            pl.SetGlobalBuffer((__gm__ half *)(ptr + 262144 + job * 32768 + 16384));
                            Sync<HardEvent::V_MTE3>();
                            DataCopyPad(
                                ph[sub * nr * full], raw,
                                DataCopyExtParams{2, nr * full * 2, 0, (2 - 2 * sub) * nr * full * 2, 0});
                            DataCopyPad(
                                pl[sub * nr * full], residual,
                                DataCopyExtParams{2, nr * full * 2, 0, (2 - 2 * sub) * nr * full * 2, 0});
                            CrossCoreSetFlag<2, PIPE_MTE3>(job * 2 + 1);
                        }
                    }
                }
                Sync<HardEvent::MTE3_V>();
            }
        }
    };
}


namespace BlockedFloatAttention {
    using DirectAttention::Sync;
    using DirectAttention::LoadA;
    using DirectAttention::LoadB;
    template <uint32_t S = 0, uint32_t D = 0> class Kernel {
      public:
        __aicore__ inline void Run(GM_ADDR qq, GM_ADDR kk, GM_ADDR vv, GM_ADDR mm, GM_ADDR oo,
                                   GM_ADDR workspace, GM_ADDR tiling) {
            auto t = (__gm__ FlashAttentionTilingData *)tiling;
            uint32_t s = S ? S : t->length;
            uint32_t d = D ? D : t->dim;
            uint32_t cores = t->cores;
            uint32_t heads = t->heads;
            uint32_t tiles = s / 128;
            uint32_t tasks = t->batches * heads * tiles;
            constexpr uint32_t m = 128;
            constexpr uint32_t n = 128;
            uint32_t bid = GetBlockIdx();
            if ASCEND_IS_AIV {
                bid /= 2;
            }
            GlobalTensor<float> q, k, v;
            GlobalTensor<float> mask, out, ws;
            q.SetGlobalBuffer((__gm__ float *)qq);
            k.SetGlobalBuffer((__gm__ float *)kk);
            v.SetGlobalBuffer((__gm__ float *)vv);
            mask.SetGlobalBuffer((__gm__ float *)mm);
            out.SetGlobalBuffer((__gm__ float *)oo);
            ws.SetGlobalBuffer((__gm__ float *)workspace + bid * 131200);
            InitSocState();
            if ASCEND_IS_AIC {
                SetHF32Mode(false);
                SetMMRowMajor();
                LocalTensor<float> al1(TPosition::A1, 0, 16384);
                LocalTensor<float> bl1(TPosition::B1, 65536, 65536);
                LocalTensor<float> vl1(TPosition::B1, 327680, 16384);
                LocalTensor<float> ql1(TPosition::A1, 327680, 32768);
                LocalTensor<float> a(TPosition::A2, 0, 16384);
                LocalTensor<float> b(TPosition::B2, 0, 16384);
                LocalTensor<float> c(TPosition::CO1, 0, 32768);
                for (uint32_t task = bid; task < tasks / 2; task += cores) {
                    uint32_t h = task / (tiles / 2);
                    uint32_t start = task % (tiles / 2) * m * 2;
                    Nd2NzParams pa;
                    pa.ndNum = 1;
                    pa.nValue = m;
                    pa.dValue = d;
                    pa.srcDValue = d;
                    pa.dstNzC0Stride = m;
                    pa.dstNzNStride = 1;
                    Nd2NzParams pk = pa;
                    pk.ndNum = s / n;
                    pk.nValue = n;
                    pk.srcNdMatrixStride = n * d;
                    pk.dstNzC0Stride = n;
                    pk.dstNzMatrixStride = n * d;
                    if (task == bid) {
                        DataCopy(ql1, q[(h * s + start) * d], pa);
                        DataCopy(ql1[16384], q[(h * s + start + m) * d], pa);
                        DataCopy(bl1, k[h * s * d], pk);
                    }
                    Sync<HardEvent::MTE2_MTE1>();
                    Nd2NzParams pv;
                    pv.ndNum = n / 16;
                    pv.nValue = 16;
                    pv.dValue = d;
                    pv.srcDValue = d;
                    pv.srcNdMatrixStride = 16 * d;
                    pv.dstNzC0Stride = 16;
                    pv.dstNzNStride = 1;
                    pv.dstNzMatrixStride = 16 * d;
                    for (uint32_t job = 0; job < 2; ++job) {
                        LoadA(a, ql1[job * 16384], m, d);
                        LoadData2DParams lb;
                        lb.repeatTimes = n * d / 128;
                        lb.srcStride = 1;
                        lb.dstGap = 0;
                        MmadParams mp;
                        mp.m = m;
                        mp.n = n;
                        mp.k = d;
                        mp.cmatrixInitVal = true;
                        mp.unitFlag = 3;
                        FixpipeParamsV220 fp;
                        fp.nSize = n;
                        fp.mSize = m;
                        fp.srcStride = m;
                        fp.dstStride = s;
                        fp.ndNum = 1;
                        fp.unitFlag = 3;
                        for (uint32_t j = 0; j < s / n; ++j) {
                            LoadData(b, bl1[j * n * d], lb);
                            Sync<HardEvent::MTE1_M>();
                            Sync<HardEvent::MTE1_MTE2>();
                            Mmad(c[(j % 2) * 16384], a, b, mp);
                            if (job == 1)
                                DataCopy(bl1[j * n * d], v[h * s * d + j * n * d], pv);
                            Fixpipe<float, float, CFG_ROW_MAJOR>(ws[job * m * s + j * n], c[(j % 2) * 16384],
                                                                 fp);
                            Sync<HardEvent::M_MTE1>();
                        }
                        CrossCoreSetFlag<2, PIPE_FIX>(job * 2);
                        Sync<HardEvent::MTE1_MTE2>();
                    }
                    Sync<HardEvent::MTE2_MTE1>();
                    auto pq = pa;
                    pa.dValue = n;
                    pa.srcDValue = s;
                    uint32_t next = task + cores;
                    uint32_t nh = next / (tiles / 2);
                    uint32_t ns = next % (tiles / 2) * m * 2;
                    for (uint32_t job = 0; job < 2; ++job) {
                        CrossCoreWaitFlag(job * 2 + 1);
                        MmadParams mp;
                        mp.m = m;
                        mp.n = d;
                        mp.k = n;
                        DataCopy(al1, ws[job * m * s], pa);
                        for (uint32_t j = 0; j < s / n; ++j) {
                            Sync<HardEvent::MTE2_MTE1>();
                            LoadB(b, bl1[j * n * d], n, d);
                            LoadA(a, al1, m, n);
                            Sync<HardEvent::MTE1_M>();
                            Sync<HardEvent::MTE1_MTE2>();
                            mp.cmatrixInitVal = j == 0;
                            mp.unitFlag = j + 1 == s / n ? 3 : 2;
                            Mmad(c, a, b, mp);
                            if (next < tasks / 2) {
                                if (job == 0 && j < 2)
                                    DataCopy(ql1[j * 16384], q[(nh * s + ns + j * m) * d], pq);
                                if (job == 1) {
                                    pk.ndNum = 1;
                                    DataCopy(bl1[j * n * d], k[nh * s * d + j * n * d], pk);
                                }
                            }
                            if (j + 1 < s / n) {
                                DataCopy(al1, ws[job * m * s + (j + 1) * n], pa);
                                Sync<HardEvent::M_MTE1>();
                            }
                        }
                        FixpipeParamsV220 fp;
                        fp.nSize = d;
                        fp.mSize = m;
                        fp.srcStride = m;
                        fp.dstStride = d;
                        fp.ndNum = 1;
                        fp.unitFlag = 3;
                        Fixpipe<float, float, CFG_ROW_MAJOR>(out[(h * s + start + job * m) * d], c, fp);
                        Sync<HardEvent::M_MTE1>();
                        Sync<HardEvent::MTE1_MTE2>();
                    }
                }
            } else {
                constexpr uint32_t rows = m / 2;
                uint32_t rb = GetSubBlockIdx() * rows;
                LocalTensor<float> x(TPosition::VECCALC, 0, 32768);
                LocalTensor<float> tmp(TPosition::VECCALC, 131072, 8192);
                LocalTensor<float> sum(TPosition::VECCALC, 163840, 256);
                LocalTensor<float> br(TPosition::VECCALC, 164864, 1024);
                for (uint32_t task = bid; task < tasks / 2; task += cores) {
                    uint32_t h = task / (tiles / 2);
                    for (uint32_t job = 0; job < 2; ++job) {
                        uint32_t start = task % (tiles / 2) * m * 2 + job * m;

                        CrossCoreWaitFlag(job * 2);
                        DataCopy(x, ws[job * m * s + rb * s], rows * s);
                        Sync<HardEvent::MTE2_V>();
                        Muls(x, x, float(t->scale), rows * s);
                        PipeBarrier<PIPE_V>();
                        if (t->hasMask) {
                            for (uint32_t off = 0; off < rows * s; off += 8192) {
                                uint32_t count = rows * s - off;
                                if (count > 8192)
                                    count = 8192;
                                DataCopy(tmp, mask[((h / heads) * s + start + rb) * s + off], count);
                                Sync<HardEvent::MTE2_V>();
                                Add(x[off], x[off], tmp, count);
                                Sync<HardEvent::V_MTE2>();
                            }
                            Maxs(x, x, -3.402823466e38f, rows * s);
                            PipeBarrier<PIPE_V>();
                        }
                        if (t->causal) {
                            for (uint32_t r = 0; r < rows; ++r) {
                                uint32_t keep = start + rb + r + 1;
                                for (uint32_t col = 0; col < s; col += 64) {
                                    uint32_t z = keep > col ? keep - col : 0;
                                    if (z < 64) {
                                        uint64_t bits[2] = {~uint64_t(0) << z, 0};
                                        Duplicate(x[r * s + col], -3.402823466e38f, bits, 1, 1, 8);
                                    }
                                }
                            }
                            PipeBarrier<PIPE_V>();
                        }
                        Max(tmp, x, x[64], uint64_t(64), rows, {1, 1, 1, 8, uint8_t(s / 8), uint8_t(s / 8)});
                        PipeBarrier<PIPE_V>();
                        for (uint32_t col = 128; col < s; col += 64) {
                            Max(tmp, tmp, x[col], uint64_t(64), rows, {1, 1, 1, 8, 8, uint8_t(s / 8)});
                            PipeBarrier<PIPE_V>();
                        }
                        WholeReduceMax(sum, tmp, 64, rows, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                        PipeBarrier<PIPE_V>();
                        Brcb(br, sum, rows / 8, {1, 8});
                        PipeBarrier<PIPE_V>();
                        for (uint32_t col = 0; col < s; col += 64)
                            Sub(x[col], x[col], br, uint64_t(64), rows,
                                {1, 1, 0, uint8_t(s / 8), uint8_t(s / 8), 1});
                        PipeBarrier<PIPE_V>();
                        Exp(x, x, rows * s);
                        PipeBarrier<PIPE_V>();
                        Add(tmp, x, x[64], uint64_t(64), rows, {1, 1, 1, 8, uint8_t(s / 8), uint8_t(s / 8)});
                        PipeBarrier<PIPE_V>();
                        for (uint32_t col = 128; col < s; col += 64) {
                            Add(tmp, tmp, x[col], uint64_t(64), rows, {1, 1, 1, 8, 8, uint8_t(s / 8)});
                            PipeBarrier<PIPE_V>();
                        }
                        WholeReduceSum(sum, tmp, 64, rows, 1, 1, 8);
                        Duplicate(sum[128], 1.0f, rows);
                        PipeBarrier<PIPE_V>();
                        Div(sum, sum[128], sum, rows);
                        PipeBarrier<PIPE_V>();
                        Brcb(br, sum, rows / 8, {1, 8});
                        PipeBarrier<PIPE_V>();
                        for (uint32_t col = 0; col < s; col += 64)
                            Mul(x[col], x[col], br, uint64_t(64), rows,
                                {1, 1, 0, uint8_t(s / 8), uint8_t(s / 8), 1});
                        Sync<HardEvent::V_MTE3>();
                        DataCopy(ws[job * m * s + rb * s], x, rows * s);
                        CrossCoreSetFlag<2, PIPE_MTE3>(job * 2 + 1);
                        Sync<HardEvent::MTE3_V>();
                        Sync<HardEvent::MTE3_MTE2>();
                    }
                }
            }
        }
    };
}


namespace PipelinedFloatAttention {
    using DirectAttention::Sync;
    __aicore__ inline void LoadA(LocalTensor<float> dst, LocalTensor<float> src, uint32_t m, uint32_t k) {
        LoadData2DParams p;
        p.repeatTimes = m * k / 128;
        p.srcStride = 1;
        LoadData(dst, src, p);
    }
    using DirectAttention::LoadB;
    __aicore__ inline uint32_t Task(uint32_t i, uint32_t bid, uint32_t tiles, uint32_t cores,
                                    uint32_t tasks) {
        uint32_t per = tasks / tiles / cores * tiles;
        return i < per ? bid * per + i : per * cores + bid + (i - per) * cores;
    }

    template <uint32_t S = 0, uint32_t D = 0> class Kernel {
      public:
        __aicore__ inline void Run(GM_ADDR qq, GM_ADDR kk, GM_ADDR vv, GM_ADDR mm, GM_ADDR oo,
                                   GM_ADDR workspace, GM_ADDR tiling) {
            auto t = (__gm__ FlashAttentionTilingData *)tiling;
            uint32_t s = S ? S : t->length;
            uint32_t d = D ? D : t->dim;
            uint32_t cores = t->cores;
            uint32_t heads = t->heads;
            uint32_t tiles = s / 128;
            uint32_t tasks = t->batches * heads * tiles;
            constexpr uint32_t m = 128;
            uint32_t bid = GetBlockIdx();
            if ASCEND_IS_AIV {
                bid /= 2;
            }
            GlobalTensor<float> q, k, v;
            GlobalTensor<float> mask, out, ws;
            q.SetGlobalBuffer((__gm__ float *)qq);
            k.SetGlobalBuffer((__gm__ float *)kk);
            v.SetGlobalBuffer((__gm__ float *)vv);
            mask.SetGlobalBuffer((__gm__ float *)mm);
            out.SetGlobalBuffer((__gm__ float *)oo);
            ws.SetGlobalBuffer((__gm__ float *)workspace + bid * 131200);
            uint32_t per = tasks / tiles / cores * tiles;
            uint32_t tail = tasks - per * cores;
            uint32_t rounds = per + (tail > bid ? (tail - bid + cores - 1) / cores : 0);
            if (!rounds)
                return;
            InitSocState();
            if ASCEND_IS_AIC {
                constexpr uint32_t n = 64;
                SetHF32Mode(false);
                SetMMColumnMajor();
                LocalTensor<float> l1(TPosition::A1, 0, 131072);
                LocalTensor<float> a(TPosition::A2, 0, 16384);
                LocalTensor<float> b(TPosition::B2, 0, 16384);
                LocalTensor<float> c(TPosition::CO1, 0, 32768);

                Nd2NzParams pq;
                pq.ndNum = m / 16;
                pq.nValue = 16;
                pq.dValue = d;
                pq.srcDValue = d;
                pq.srcNdMatrixStride = 16 * d;
                pq.dstNzC0Stride = 16;
                pq.dstNzNStride = 1;
                pq.dstNzMatrixStride = 16 * d;
                Nd2NzParams pk = pq;
                pk.ndNum = s / n;
                pk.nValue = n;
                pk.srcNdMatrixStride = n * d;
                pk.dstNzC0Stride = n;
                pk.dstNzMatrixStride = n * d;
                Nd2NzParams pv;
                pv.ndNum = n / 16;
                pv.nValue = 16;
                pv.dValue = d;
                pv.srcDValue = d;
                pv.srcNdMatrixStride = 16 * d;
                pv.dstNzC0Stride = 16;
                pv.dstNzNStride = 1;
                pv.dstNzMatrixStride = 16 * d;
                auto pp = pq;
                pp.dValue = n;
                pp.srcDValue = n;
                pp.srcNdMatrixStride = 16 * n;
                pp.dstNzMatrixStride = 16 * n;
                auto restore = pv;
                restore.ndNum = 8;
                bool tailSwitch = rounds > 1 && Task(rounds - 1, bid, tiles, cores, tasks) / tiles !=
                                                    Task(rounds - 2, bid, tiles, cores, tasks) / tiles;
                uint32_t first = Task(0, bid, tiles, cores, tasks);
                uint32_t h = first / tiles;
                uint32_t start = first % tiles * m;
                auto oneK = pk;
                oneK.ndNum = 1;
                DataCopy(l1[65536], q[(h * s + start) * d], pq);
                SetFlag<HardEvent::MTE2_MTE1>(7);
                DataCopy(l1, k[h * s * d], oneK);
                SetFlag<HardEvent::MTE2_MTE1>(4);
                DataCopy(l1[n * d], k[h * s * d + n * d], oneK);
                SetFlag<HardEvent::MTE2_MTE1>(5);
                WaitFlag<HardEvent::MTE2_MTE1>(7);
                LoadA(a, l1[65536], m, d);
                for (uint32_t step = 0; step <= rounds; ++step) {
                    uint32_t slot = step % 2;
                    uint32_t task = Task(step, bid, tiles, cores, tasks);
                    uint32_t h = task / tiles;
                    uint32_t start = task % tiles * m;
                    if (step < rounds) {
                        LoadData2DParams lb;
                        lb.repeatTimes = n * d / 128;
                        lb.srcStride = 1;
                        MmadParams mp;
                        mp.m = m;
                        mp.n = n;
                        mp.k = d;
                        mp.cmatrixInitVal = true;
                        mp.unitFlag = 3;
                        FixpipeParamsV220 fp;
                        fp.nSize = n;
                        fp.mSize = m;
                        fp.srcStride = m;
                        fp.dstStride = n;
                        fp.ndNum = 1;
                        fp.unitFlag = 3;
                        if (step == 0)
                            WaitFlag<HardEvent::MTE2_MTE1>(4);
                        LoadData(b, l1, lb);
                        SetFlag<HardEvent::MTE1_M>(2);
                        for (uint32_t col = 0; col < s / n; ++col) {
                            WaitFlag<HardEvent::MTE1_M>(event_t(2 + col % 2));
                            Mmad(c[(col % 4) * 8192], a, b[(col % 2) * 8192], mp);
                            SetFlag<HardEvent::M_MTE1>(event_t(2 + col % 2));
                            if (col + 1 < s / n) {
                                if (col)
                                    WaitFlag<HardEvent::M_MTE1>(event_t(3 - col % 2));
                                if (step == 0)
                                    WaitFlag<HardEvent::MTE2_MTE1>(event_t(5 - col % 2));
                                LoadData(b[((col + 1) % 2) * 8192], l1[(col + 1) * n * d], lb);
                                SetFlag<HardEvent::MTE1_M>(event_t(3 - col % 2));
                            }
                            if (step == 0) {
                                if (col + 2 < s / n) {
                                    DataCopy(l1[(col + 2) * n * d], k[h * s * d + (col + 2) * n * d], oneK);
                                    SetFlag<HardEvent::MTE2_MTE1>(event_t(4 + col % 2));
                                }
                            }
                            if (step == 0 && col + 2 == s / n && rounds > 1) {
                                uint32_t next = Task(1, bid, tiles, cores, tasks);
                                DataCopy(l1[65536], q[(next / tiles * s + next % tiles * m) * d], pq);
                                SetFlag<HardEvent::MTE2_MTE1>(6);
                            }
                            if (step + 1 < rounds && Task(step + 1, bid, tiles, cores, tasks) / tiles != h) {
                                Sync<HardEvent::MTE1_MTE2>();
                                auto pn = pk;
                                pn.ndNum = 1;
                                DataCopy(l1[col * n * d],
                                         k[(Task(step + 1, bid, tiles, cores, tasks) / tiles) * s * d +
                                           col * n * d],
                                         pn);
                            }
                            if (tailSwitch && step + 1 == rounds) {
                                Sync<HardEvent::MTE1_MTE2>();
                                DataCopy(l1[col * n * d], v[h * s * d + col * n * d], pv);
                            }
                            Fixpipe<float, float, CFG_ROW_MAJOR>(ws[slot * m * s + col * m * n],
                                                                 c[(col % 4) * 8192], fp);
                            if (col % 2)
                                CrossCoreSetFlag<2, PIPE_FIX>(slot * 5 + col / 2);
                        }
                        WaitFlag<HardEvent::M_MTE1>(2);
                        WaitFlag<HardEvent::M_MTE1>(3);
                        Sync<HardEvent::MTE1_MTE2>();
                    }
                    if (step == 0) {
                        if (rounds > 1) {
                            uint32_t next = Task(1, bid, tiles, cores, tasks);
                            uint32_t nh = next / tiles;
                            uint32_t ns = next % tiles * m;
                            WaitFlag<HardEvent::MTE2_MTE1>(6);
                            if (nh != h)
                                Sync<HardEvent::MTE2_MTE1>();
                            LoadA(a, l1[65536], m, d);
                            Sync<HardEvent::MTE1_MTE2>();
                        }
                        auto allv = pv;
                        allv.ndNum = s / 16;
                        DataCopy(l1[65536], v[h * s * d], allv);
                        continue;
                    }
                    uint32_t prev = (step - 1) % 2;
                    uint32_t old = Task(step - 1, bid, tiles, cores, tasks);
                    uint32_t ph = old / tiles;
                    uint32_t ps = old % tiles * m;
                    uint32_t next = Task(step + 1, bid, tiles, cores, tasks);
                    uint32_t nh = next / tiles;
                    uint32_t ns = next % tiles * m;
                    uint32_t vb = tailSwitch && step == rounds ? 0 : 65536;
                    CrossCoreWaitFlag(prev * 5);
                    Sync<HardEvent::MTE2_MTE1>();
                    LoadB(b, l1[vb], n, d);
                    LoadB(b[8192], l1[vb + n * d], n, d);
                    Sync<HardEvent::MTE1_MTE2>();
                    DataCopy(l1[65536], ws[prev * m * s], pp);
                    SetFlag<HardEvent::MTE2_MTE1>(4);
                    DataCopy(l1[73728], ws[prev * m * s + m * n], pp);
                    SetFlag<HardEvent::MTE2_MTE1>(5);
                    WaitFlag<HardEvent::MTE2_MTE1>(4);
                    LoadA(a, l1[65536], m, n);
                    SetFlag<HardEvent::MTE1_M>(2);
                    MmadParams mp;
                    mp.m = m;
                    mp.n = d;
                    mp.k = n;
                    for (uint32_t col = 0; col < s / n; ++col) {
                        WaitFlag<HardEvent::MTE1_M>(event_t(2 + col % 2));
                        mp.cmatrixInitVal = col == 0;
                        mp.unitFlag = col + 1 == s / n ? 3 : 2;
                        Mmad(c, a[(col % 2) * 8192], b[(col % 2) * 8192], mp);
                        SetFlag<HardEvent::M_MTE1>(event_t(2 + col % 2));
                        if (col + 1 < s / n) {
                            if (col) {
                                WaitFlag<HardEvent::M_MTE1>(event_t(3 - col % 2));
                                LoadB(b[((col + 1) % 2) * 8192], l1[vb + (col + 1) * n * d], n, d);
                            }
                            WaitFlag<HardEvent::MTE2_MTE1>(event_t(5 - col % 2));
                            LoadA(a[((col + 1) % 2) * 8192], l1[65536 + ((col + 1) % 2) * 8192], m, n);
                            SetFlag<HardEvent::MTE1_M>(event_t(3 - col % 2));
                        }
                        Sync<HardEvent::MTE1_MTE2>();
                        if (step < rounds && h != ph && col >= 2 && !(tailSwitch && step + 1 == rounds))
                            DataCopy(l1[65536 + col * n * d], v[h * s * d + col * n * d], pv);
                        if (col + 2 < s / n) {
                            uint32_t nc = col + 2;
                            if (nc % 2 == 0)
                                CrossCoreWaitFlag(prev * 5 + nc / 2);
                            DataCopy(l1[65536 + (nc % 2) * 8192], ws[prev * m * s + nc * m * n], pp);
                            SetFlag<HardEvent::MTE2_MTE1>(event_t(4 + nc % 2));
                        } else if (col + 2 == s / n && step + 1 < rounds)
                            DataCopy(l1[65536], q[(nh * s + ns) * d], pq);
                    }
                    WaitFlag<HardEvent::M_MTE1>(2);
                    WaitFlag<HardEvent::M_MTE1>(3);
                    FixpipeParamsV220 fp;
                    fp.nSize = d;
                    fp.mSize = m;
                    fp.srcStride = m;
                    fp.dstStride = d;
                    fp.ndNum = 1;
                    fp.unitFlag = 3;
                    Fixpipe<float, float, CFG_ROW_MAJOR>(out[(ph * s + ps) * d], c, fp);
                    Sync<HardEvent::M_MTE1>();
                    Sync<HardEvent::MTE1_MTE2>();
                    if (step + 1 < rounds) {
                        Sync<HardEvent::MTE2_MTE1>();
                        LoadA(a, l1[65536], m, d);
                        Sync<HardEvent::MTE1_MTE2>();
                    }
                    if (step < rounds && !(tailSwitch && step + 1 == rounds))
                        DataCopy(l1[65536], v[h * s * d], restore);
                }
                Sync<HardEvent::FIX_M>();
            } else {
                constexpr uint32_t n = 128;
                constexpr uint32_t rows = m / 2;
                uint32_t rb = GetSubBlockIdx() * rows;
                LocalTensor<float> x(TPosition::VECCALC, 0, 32768);
                LocalTensor<float> tmp(TPosition::VECCALC, 131072, 8192);
                LocalTensor<float> reduced(TPosition::VECCALC, 163840, 4096);
                LocalTensor<float> sum(TPosition::VECCALC, 180224, 256);
                LocalTensor<float> br(TPosition::VECCALC, 181248, 1024);
                for (uint32_t iteration = 0; iteration < rounds; ++iteration) {
                    uint32_t task = Task(iteration, bid, tiles, cores, tasks);
                    uint32_t h = task / tiles;
                    uint32_t job = iteration % 2;
                    uint32_t start = task % tiles * m;
                    for (uint32_t col = 0; col < s; col += n) {
                        if (t->hasMask)
                            DataCopyPad(tmp, mask[((h / heads) * s + start + rb) * s + col],
                                        DataCopyExtParams{rows, n * 4, (s - n) * 4, 0, 0},
                                        DataCopyPadExtParams<float>{false, 0, 0, 0});
                        CrossCoreWaitFlag(job * 5 + col / n);
                        DataCopyPad(x[col * rows], ws[job * m * s + col * m + rb * 64],
                                    DataCopyExtParams{2, rows * 64 * 4, (m - rows) * 64 * 4, 0, 0},
                                    DataCopyPadExtParams<float>{false, 0, 0, 0});
                        Sync<HardEvent::MTE2_V>();
                        Muls(x[col * rows], x[col * rows], float(t->scale), rows * n);
                        PipeBarrier<PIPE_V>();
                        if (t->hasMask) {
                            for (uint32_t part = 0; part < n; part += 64)
                                Add(x[col * rows + part * rows], x[col * rows + part * rows], tmp[part],
                                    uint64_t(64), rows, {1, 1, 1, 8, 8, 16});
                            PipeBarrier<PIPE_V>();
                            Maxs(x[col * rows], x[col * rows], -3.402823466e38f, rows * n);
                            PipeBarrier<PIPE_V>();
                        }
                        if (t->causal) {
                            for (uint32_t r = 0; r < rows; ++r) {
                                uint32_t keep = start + rb + r + 1;
                                for (uint32_t part = 0; part < n; part += 64) {
                                    uint32_t z = keep > col + part ? keep - col - part : 0;
                                    if (z < 64) {
                                        uint64_t bits[2] = {~uint64_t(0) << z, 0};
                                        Duplicate(x[col * rows + part * rows + r * 64], -3.402823466e38f,
                                                  bits, 1, 1, 8);
                                    }
                                }
                            }
                            PipeBarrier<PIPE_V>();
                        }
                        if (col == 0) {
                            Max(reduced, x, x[rows * 64], rows * 64);
                        } else {
                            Max(tmp, x[col * rows], x[col * rows + rows * 64], rows * 64);
                            PipeBarrier<PIPE_V>();
                            Max(reduced, reduced, tmp, rows * 64);
                        }
                        PipeBarrier<PIPE_V>();
                        Sync<HardEvent::V_MTE2>();
                    }
                    WholeReduceMax(sum, reduced, 64, rows, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                    PipeBarrier<PIPE_V>();
                    Brcb(br, sum, rows / 8, {1, 8});
                    PipeBarrier<PIPE_V>();
                    for (uint32_t col = 0; col < s; col += n)
                        for (uint32_t part = 0; part < n; part += 64)
                            Sub(x[col * rows + part * rows], x[col * rows + part * rows], br, uint64_t(64),
                                rows, {1, 1, 0, 8, 8, 1});
                    PipeBarrier<PIPE_V>();
                    Exp(x, x, rows * s);
                    PipeBarrier<PIPE_V>();
                    Add(tmp, x, x[rows * n], rows * n);
                    PipeBarrier<PIPE_V>();
                    for (uint32_t col = 2 * n; col < s; col += n) {
                        Add(tmp, tmp, x[col * rows], rows * n);
                        PipeBarrier<PIPE_V>();
                    }
                    Add(reduced, tmp, tmp[rows * 64], rows * 64);
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum(sum, reduced, 64, rows, 1, 1, 8);
                    Duplicate(sum[128], 1.0f, rows);
                    PipeBarrier<PIPE_V>();
                    Div(sum, sum[128], sum, rows);
                    PipeBarrier<PIPE_V>();
                    Brcb(br, sum, rows / 8, {1, 8});
                    PipeBarrier<PIPE_V>();
                    for (uint32_t col = 0; col < s; col += n) {
                        for (uint32_t part = 0; part < n; part += 64)
                            Mul(x[col * rows + part * rows], x[col * rows + part * rows], br, uint64_t(64),
                                rows, {1, 1, 0, 8, 8, 1});
                        Sync<HardEvent::V_MTE3>();
                        DataCopyPad(ws[job * m * s + col * m + rb * 64], x[col * rows],
                                    DataCopyExtParams{2, rows * 64 * 4, 0, (m - rows) * 64 * 4, 0});
                        CrossCoreSetFlag<2, PIPE_MTE3>(job * 5 + col / n);
                    }
                    Sync<HardEvent::MTE3_V>();
                    Sync<HardEvent::MTE3_MTE2>();
                }
            }
        }
    };
}


namespace PhasedFloatAttention {
    using DirectAttention::Sync;
    using DirectAttention::LoadB;
    template <uint32_t S, uint32_t D> class Kernel {
        static constexpr uint32_t s = S, d = D, m = 128, n = 64, rows = 64, tiles = s / m, resident = s - m,
                                  bankSize = 65536;
        __gm__ FlashAttentionTilingData *t;
        uint32_t cores, heads, bid, tailTasks, tailHead, tailStart, tailRows;
        bool hasTail;
        GlobalTensor<float> q, k, v;
        GlobalTensor<float> mask, out, ws;
        __aicore__ inline __attribute__((always_inline)) void Query(LocalTensor<float> dst, uint32_t h,
                                                                    uint32_t row, uint32_t mh = m) {
            Nd2NzParams p;
            p.ndNum = mh / 16;
            p.nValue = 16;
            p.dValue = d;
            p.srcDValue = d;
            p.srcNdMatrixStride = 16 * d;
            p.dstNzC0Stride = 16;
            p.dstNzNStride = 1;
            p.dstNzMatrixStride = 16 * d;
            DataCopy(dst, q[(h * s + row) * d], p);
        }

        __aicore__ inline __attribute__((always_inline)) void Key(LocalTensor<float> dst, uint32_t h,
                                                                  uint32_t row, uint32_t blocks = 1) {
            Nd2NzParams p;
            p.ndNum = blocks;
            p.nValue = n;
            p.dValue = d;
            p.srcDValue = d;
            p.srcNdMatrixStride = n * d;
            p.dstNzC0Stride = n;
            p.dstNzNStride = 1;
            p.dstNzMatrixStride = n * d;
            DataCopy(dst, k[(h * s + row) * d], p);
        }

        __aicore__ inline __attribute__((always_inline)) void Value(LocalTensor<float> dst, uint32_t h,
                                                                    uint32_t row, uint32_t count = n) {
            Nd2NzParams p;
            p.ndNum = count / 16;
            p.nValue = 16;
            p.dValue = d;
            p.srcDValue = d;
            p.srcNdMatrixStride = 16 * d;
            p.dstNzC0Stride = 16;
            p.dstNzNStride = 1;
            p.dstNzMatrixStride = 16 * d;
            DataCopy(dst, v[(h * s + row) * d], p);
        }

        __aicore__ inline __attribute__((always_inline)) void LoadA(LocalTensor<float> dst,
                                                                    LocalTensor<float> src, uint32_t mh = m) {
            LoadData2DParams p;
            p.repeatTimes = mh * d / 128;
            p.srcStride = 1;
            LoadData(dst, src, p);
        }

        __aicore__ inline __attribute__((always_inline)) void Score(uint32_t job, uint32_t h, uint32_t bank,
                                                                    bool initial, bool replace, bool tail,
                                                                    uint32_t mh = m) {
            LocalTensor<float> l1(TPosition::A1, 0, 131072);
            LocalTensor<float> a(TPosition::A2, 0, 16384);
            LocalTensor<float> b(TPosition::B2, 0, 16384);
            LocalTensor<float> c(TPosition::CO1, 0, 32768);
            LoadData2DParams lb;
            lb.repeatTimes = n * d / 128;
            lb.srcStride = 1;
            if (initial)
                WaitFlag<HardEvent::MTE2_MTE1>(4);
            LoadData(b, l1[bank], lb);
            SetFlag<HardEvent::MTE1_M>(2);
            MmadParams mp;
            mp.m = mh;
            mp.n = n;
            mp.k = d;
            mp.cmatrixInitVal = true;
            mp.unitFlag = 3;
            FixpipeParamsV220 fp;
            fp.nSize = n;
            fp.mSize = mh;
            fp.srcStride = mh;
            fp.dstStride = n;
            fp.ndNum = 1;
            fp.unitFlag = 3;
            for (uint32_t col = 0; col < s / n; ++col) {
                WaitFlag<HardEvent::MTE1_M>(event_t(2 + col % 2));
                Mmad(c[col % 4 * 8192], a, b[col % 2 * 8192], mp);
                SetFlag<HardEvent::M_MTE1>(event_t(2 + col % 2));
                if (col + 1 < s / n) {
                    if (col)
                        WaitFlag<HardEvent::M_MTE1>(event_t(3 - col % 2));
                    if (initial)
                        WaitFlag<HardEvent::MTE2_MTE1>(event_t(5 - col % 2));
                    if (tail && (col + 1) * n == resident)
                        WaitFlag<HardEvent::MTE2_MTE1>(6);
                    LoadData(b[(col + 1) % 2 * 8192], l1[bank + (col + 1) * n * d], lb);
                    SetFlag<HardEvent::MTE1_M>(event_t(3 - col % 2));
                }
                if (initial && col + 2 < s / n) {
                    Key(l1[(col + 2) * n * d], h, (col + 2) * n);
                    SetFlag<HardEvent::MTE2_MTE1>(event_t(4 + col % 2));
                }
                if (initial && col + 2 == s / n) {
                    Query(l1[bankSize + 16384], h, m);
                    SetFlag<HardEvent::MTE2_MTE1>(7);
                }
                if (replace) {
                    Sync<HardEvent::MTE1_MTE2>();
                    Value(l1[bank + col * n * d], h, col * n);
                }
                Fixpipe<float, float, CFG_ROW_MAJOR>(ws[job * m * s + col * m * n], c[col % 4 * 8192], fp);
                if (col % 2)
                    CrossCoreSetFlag<2, PIPE_FIX>(job * 2);
            }
            WaitFlag<HardEvent::M_MTE1>(2);
            WaitFlag<HardEvent::M_MTE1>(3);
            Sync<HardEvent::MTE1_MTE2>();
        }

        __aicore__ inline __attribute__((always_inline)) void Product(uint32_t job, uint32_t h, uint32_t row,
                                                                      uint32_t bank, uint32_t scratch,
                                                                      bool prefetch, uint32_t prefetchIndex,
                                                                      bool queryNext, uint32_t mh = m) {
            LocalTensor<float> l1(TPosition::A1, 0, 131072);
            LocalTensor<float> a(TPosition::A2, 0, 16384);
            LocalTensor<float> b(TPosition::B2, 0, 16384);
            LocalTensor<float> c(TPosition::CO1, 0, 32768);
            Nd2NzParams pp;
            pp.ndNum = mh / 16;
            pp.nValue = 16;
            pp.dValue = n;
            pp.srcDValue = n;
            pp.srcNdMatrixStride = 16 * n;
            pp.dstNzC0Stride = 16;
            pp.dstNzNStride = 1;
            pp.dstNzMatrixStride = 16 * n;
            LoadData2DParams pa;
            pa.repeatTimes = mh * n / 128;
            pa.srcStride = 1;
            CrossCoreWaitFlag(job * 2 + 1);
            Sync<HardEvent::MTE2_MTE1>();
            LoadB(b, l1[bank], n, d);
            LoadB(b[8192], l1[bank + n * d], n, d);
            Sync<HardEvent::MTE1_MTE2>();
            DataCopy(l1[scratch], ws[job * m * s], pp);
            SetFlag<HardEvent::MTE2_MTE1>(4);
            DataCopy(l1[scratch + 8192], ws[job * m * s + m * n], pp);
            SetFlag<HardEvent::MTE2_MTE1>(5);
            WaitFlag<HardEvent::MTE2_MTE1>(4);
            LoadData(a, l1[scratch], pa);
            SetFlag<HardEvent::MTE1_M>(2);
            for (uint32_t col = 0; col < s / n; ++col) {
                WaitFlag<HardEvent::MTE1_M>(event_t(2 + col % 2));
                MmadParams mp;
                mp.m = mh;
                mp.n = d;
                mp.k = n;
                mp.cmatrixInitVal = col == 0;
                mp.unitFlag = col + 1 == s / n ? 3 : 2;
                Mmad(c, a[col % 2 * 8192], b[col % 2 * 8192], mp);
                SetFlag<HardEvent::M_MTE1>(event_t(2 + col % 2));
                if (col + 1 < s / n) {
                    if (col) {
                        WaitFlag<HardEvent::M_MTE1>(event_t(3 - col % 2));
                        LoadB(b[(col + 1) % 2 * 8192], l1[bank + (col + 1) * n * d], n, d);
                    }
                    WaitFlag<HardEvent::MTE2_MTE1>(event_t(5 - col % 2));
                    LoadData(a[(col + 1) % 2 * 8192], l1[scratch + (col + 1) % 2 * 8192], pa);
                    SetFlag<HardEvent::MTE1_M>(event_t(3 - col % 2));
                }
                Sync<HardEvent::MTE1_MTE2>();
                if (col + 2 < s / n) {
                    uint32_t nc = col + 2;
                    DataCopy(l1[scratch + nc % 2 * 8192], ws[job * m * s + nc * m * n], pp);
                    SetFlag<HardEvent::MTE2_MTE1>(event_t(4 + nc % 2));
                }
                if (prefetch && col < 2) {
                    uint32_t block = prefetchIndex + col;
                    Key(l1[bankSize + block * n * d], tailHead, block * n);
                    if ((block + 1) * n == resident)
                        SetFlag<HardEvent::MTE2_MTE1>(7);
                }
                if (queryNext && col + 2 == s / n) {
                    Query(l1[bankSize + resident * d], tailHead, tailStart, tailRows);
                    SetFlag<HardEvent::MTE2_MTE1>(6);
                }
            }
            WaitFlag<HardEvent::M_MTE1>(2);
            WaitFlag<HardEvent::M_MTE1>(3);
            FixpipeParamsV220 fp;
            fp.nSize = d;
            fp.mSize = mh;
            fp.srcStride = mh;
            fp.dstStride = d;
            fp.ndNum = 1;
            fp.unitFlag = 3;
            Fixpipe<float, float, CFG_ROW_MAJOR>(out[(h * s + row) * d], c, fp);
            Sync<HardEvent::M_MTE1>();
            Sync<HardEvent::MTE1_MTE2>();
        }

        template <uint32_t R>
        __aicore__ inline __attribute__((always_inline)) void Softmax(uint32_t job, uint32_t h,
                                                                      uint32_t start, uint32_t count) {
            constexpr uint32_t n = 128;
            uint32_t rows = R ? R : count;
            uint32_t rb = GetSubBlockIdx() * rows;
            LocalTensor<float> x(TPosition::VECCALC, 0, 32768);
            LocalTensor<float> tmp(TPosition::VECCALC, 131072, 8192);
            LocalTensor<float> reduced(TPosition::VECCALC, 163840, 4096);
            LocalTensor<float> sum(TPosition::VECCALC, 180224, 256);
            LocalTensor<float> br(TPosition::VECCALC, 181248, 1024);
            for (uint32_t col = 0; col < s; col += n) {
                if (t->hasMask)
                    DataCopyPad(tmp, mask[((h / heads) * s + start + rb) * s + col],
                                DataCopyExtParams{uint16_t(rows), n * 4, (s - n) * 4, 0, 0},
                                DataCopyPadExtParams<float>{false, 0, 0, 0});
                CrossCoreWaitFlag(job * 2);
                DataCopyPad(x[col * rows], ws[job * m * s + col * m + rb * 64],
                            DataCopyExtParams{2, rows * 64 * 4, (m - rows) * 64 * 4, 0, 0},
                            DataCopyPadExtParams<float>{false, 0, 0, 0});
                Sync<HardEvent::MTE2_V>();
                Muls(x[col * rows], x[col * rows], float(t->scale), rows * n);
                PipeBarrier<PIPE_V>();
                if (t->hasMask) {
                    SetMaskNorm();
                    SetVectorMask<float>(64);
#pragma bisheng auto_sync parallel
                    for (uint32_t part = 0; part < n; part += 64)
                        Add<float, false>(x[col * rows + part * rows], x[col * rows + part * rows], tmp[part],
                                          uint64_t(64), rows, {1, 1, 1, 8, 8, 16});
                    PipeBarrier<PIPE_V>();
                    Maxs(x[col * rows], x[col * rows], -3.402823466e38f, rows * n);
                    PipeBarrier<PIPE_V>();
                }
                if (t->causal) {
                    for (uint32_t r = 0; r < rows; ++r) {
                        uint32_t keep = start + rb + r + 1;
                        for (uint32_t part = 0; part < n; part += 64) {
                            uint32_t z = keep > col + part ? keep - col - part : 0;
                            if (z < 64) {
                                uint64_t bits[2] = {~uint64_t(0) << z, 0};
                                Duplicate(x[col * rows + part * rows + r * 64], -3.402823466e38f, bits, 1, 1,
                                          8);
                            }
                        }
                    }
                    PipeBarrier<PIPE_V>();
                }
                if (col == 0) {
                    Max(reduced, x, x[rows * 64], rows * 64);
                } else {
                    Max(tmp, x[col * rows], x[col * rows + rows * 64], rows * 64);
                    PipeBarrier<PIPE_V>();
                    Max(reduced, reduced, tmp, rows * 64);
                }
                PipeBarrier<PIPE_V>();
                Sync<HardEvent::V_MTE2>();
            }
            WholeReduceMax(sum, reduced, 64, rows, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            PipeBarrier<PIPE_V>();
            Brcb(br, sum, rows / 8, {1, 8});
            PipeBarrier<PIPE_V>();
            SetMaskNorm();
            SetVectorMask<float>(64);
#pragma bisheng auto_sync parallel
            for (uint32_t col = 0; col < s; col += 64)
                Sub<float, false>(x[col * rows], x[col * rows], br, uint64_t(64), rows, {1, 1, 0, 8, 8, 1});
            PipeBarrier<PIPE_V>();
            Exp(x, x, rows * s);
            PipeBarrier<PIPE_V>();
            Add(tmp, x, x[rows * n], rows * n);
            PipeBarrier<PIPE_V>();
            for (uint32_t col = 2 * n; col < s; col += n) {
                Add(tmp, tmp, x[col * rows], rows * n);
                PipeBarrier<PIPE_V>();
            }
            Add(reduced, tmp, tmp[rows * 64], rows * 64);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(sum, reduced, 64, rows, 1, 1, 8);
            Duplicate(sum[128], 1.0f, rows);
            PipeBarrier<PIPE_V>();
            Div(sum, sum[128], sum, rows);
            PipeBarrier<PIPE_V>();
            Brcb(br, sum, rows / 8, {1, 8});
            PipeBarrier<PIPE_V>();
            SetMaskNorm();
            SetVectorMask<float>(64);
#pragma bisheng auto_sync parallel
            for (uint32_t col = 0; col < s; col += n) {
#pragma bisheng auto_sync parallel
                for (uint32_t part = 0; part < n; part += 64)
                    Mul<float, false>(x[col * rows + part * rows], x[col * rows + part * rows], br,
                                      uint64_t(64), rows, {1, 1, 0, 8, 8, 1});
                Sync<HardEvent::V_MTE3>();
                DataCopyPad(ws[job * m * s + col * m + rb * 64], x[col * rows],
                            DataCopyExtParams{2, rows * 64 * 4, 0, (m - rows) * 64 * 4, 0});
            }

            CrossCoreSetFlag<2, PIPE_MTE3>(job * 2 + 1);
            Sync<HardEvent::MTE3_V>();
            Sync<HardEvent::MTE3_MTE2>();
        }

      public:
        __aicore__ inline __attribute__((always_inline)) void
        Run(GM_ADDR qq, GM_ADDR kk, GM_ADDR vv, GM_ADDR mm, GM_ADDR oo, GM_ADDR workspace, GM_ADDR tiling) {
            t = (__gm__ FlashAttentionTilingData *)tiling;
            cores = t->cores;
            heads = t->heads;
            bid = GetBlockIdx();
            if ASCEND_IS_AIV {
                bid /= 2;
            }
            uint32_t remain = t->batches * heads - cores;
            tailTasks = remain * (s / 16);
            if (tailTasks > cores)
                tailTasks = cores;
            hasTail = bid < tailTasks;
            tailRows = m;
            tailHead = cores;
            tailStart = 0;
            if (hasTail) {
                uint32_t base = tailTasks / remain;
                uint32_t extra = tailTasks % remain;
                uint32_t cut = extra * (base + 1), h, lane, lanes;
                if (bid < cut) {
                    h = bid / (base + 1);
                    lane = bid % (base + 1);
                    lanes = base + 1;
                } else {
                    h = extra + (bid - cut) / base;
                    lane = (bid - cut) % base;
                    lanes = base;
                }
                uint32_t unit = (s / 16) / lanes;
                uint32_t left = (s / 16) % lanes;
                tailHead = cores + h;
                tailRows = (unit + uint32_t(lane < left)) * 16;
                tailStart = (lane * unit + (lane < left ? lane : left)) * 16;
            }
            q.SetGlobalBuffer((__gm__ float *)qq);
            k.SetGlobalBuffer((__gm__ float *)kk);
            v.SetGlobalBuffer((__gm__ float *)vv);
            mask.SetGlobalBuffer((__gm__ float *)mm);
            out.SetGlobalBuffer((__gm__ float *)oo);
            ws.SetGlobalBuffer((__gm__ float *)workspace + bid * ((tiles + 1) * m * s + 128));
            InitSocState();
            if ASCEND_IS_AIC {
                SetHF32Mode(false);
                SetMMRowMajor();
                LocalTensor<float> l1(TPosition::A1, 0, 131072), a(TPosition::A2, 0, 16384);
                Query(l1[bankSize], bid, 0);
                SetFlag<HardEvent::MTE2_MTE1>(6);
                Key(l1, bid, 0);
                SetFlag<HardEvent::MTE2_MTE1>(4);
                Key(l1[n * d], bid, n);
                SetFlag<HardEvent::MTE2_MTE1>(5);
                for (uint32_t j = 0; j < tiles; ++j) {
                    WaitFlag<HardEvent::MTE2_MTE1>(event_t(6 + j % 2));
                    LoadA(a, l1[bankSize + j % 2 * 16384]);
                    Sync<HardEvent::MTE1_MTE2>();
                    if (j && j + 1 < tiles) {
                        Query(l1[bankSize + (j + 1) % 2 * 16384], bid, (j + 1) * m);
                        SetFlag<HardEvent::MTE2_MTE1>(event_t(6 + (j + 1) % 2));
                    }
                    Score(j, bid, 0, j == 0, j + 1 == tiles, false);
                }
                for (uint32_t j = 0; j + 1 < tiles; ++j)
                    Product(j, bid, j * m, 0, bankSize + resident * d, hasTail, 2 * j,
                            hasTail && j + 2 == tiles);
                if (hasTail) {
                    WaitFlag<HardEvent::MTE2_MTE1>(7);
                    WaitFlag<HardEvent::MTE2_MTE1>(6);
                    LoadA(a, l1[bankSize + resident * d], tailRows);
                    Sync<HardEvent::MTE1_MTE2>();
                    Key(l1[bankSize + resident * d], tailHead, resident, 2);
                    SetFlag<HardEvent::MTE2_MTE1>(6);
                    Score(tiles, tailHead, bankSize, false, true, true, tailRows);
                }
                Product(tiles - 1, bid, (tiles - 1) * m, 0, hasTail ? 0 : bankSize + resident * d, false, 0,
                        false);
                if (hasTail)
                    Product(tiles, tailHead, tailStart, bankSize, 0, false, 0, false, tailRows);
                Sync<HardEvent::FIX_M>();
            } else {
                for (uint32_t j = 0; j < tiles; ++j)
                    Softmax<64>(j, bid, j * m, 64);
                if (hasTail)
                    Softmax<0>(tiles, tailHead, tailStart, tailRows / 2);
            }
        }
    };
}


namespace CausalFloatAttention {
    using DirectAttention::Sync;
    __aicore__ inline void LoadA(LocalTensor<float> dst, LocalTensor<float> src, uint32_t m, uint32_t k) {
        LoadData2DParams p;
        p.repeatTimes = m * k / 128;
        p.srcStride = 1;
        LoadData(dst, src, p);
    }
    using DirectAttention::LoadB;
    __aicore__ inline uint32_t Task(uint32_t i, uint32_t bid, uint32_t tiles, uint32_t cores,
                                    uint32_t tasks) {
        uint32_t per = tasks / tiles / cores * tiles;
        uint32_t rest = tasks / tiles - per / tiles * cores;
        if (tiles == 3 && rest * 2 <= cores) {
            if (i < per)
                return bid * per + i;
            if (rest * 2 + (rest + 1) / 2 <= cores) {
                uint32_t r = bid < rest ? bid : bid < rest * 2 ? bid - rest : (bid - rest * 2) * 2 + i - per;
                uint32_t query = bid < rest ? 2 : bid < rest * 2 ? 1 : 0;
                return per * cores + r * tiles + query;
            }
            return per * cores + (bid < rest ? bid * tiles + 2 : (bid - rest) * tiles + i - per);
        }
        return i < per ? bid * per + i : per * cores + bid + (i - per) * cores;
    }

    __aicore__ inline uint32_t HeadPrefix(uint32_t i, uint32_t rounds, uint32_t bid, uint32_t tiles,
                                          uint32_t cores, uint32_t tasks, uint32_t s, bool causal) {
        if (!causal)
            return s;
        uint32_t h = Task(i, bid, tiles, cores, tasks) / tiles;
        uint32_t limit = 0;
        for (; i < rounds; ++i) {
            uint32_t t = Task(i, bid, tiles, cores, tasks);
            if (t / tiles != h)
                break;
            uint32_t u = (t % tiles + 1) * 128;
            if (u > limit)
                limit = u;
        }
        return limit;
    }

    template <uint32_t S = 0, uint32_t D = 0> class Kernel {
      public:
        __aicore__ inline void Run(GM_ADDR qq, GM_ADDR kk, GM_ADDR vv, GM_ADDR mm, GM_ADDR oo,
                                   GM_ADDR workspace, GM_ADDR tiling) {
            auto t = (__gm__ FlashAttentionTilingData *)tiling;
            uint32_t s = S ? S : t->length;
            uint32_t d = D ? D : t->dim;
            uint32_t cores = t->cores;
            uint32_t heads = t->heads;
            uint32_t tiles = s / 128;
            uint32_t tasks = t->batches * heads * tiles;
            constexpr uint32_t m = 128;
            uint32_t bid = GetBlockIdx();
            if ASCEND_IS_AIV {
                bid /= 2;
            }
            GlobalTensor<float> q, k, v;
            GlobalTensor<float> mask, out, ws;
            q.SetGlobalBuffer((__gm__ float *)qq);
            k.SetGlobalBuffer((__gm__ float *)kk);
            v.SetGlobalBuffer((__gm__ float *)vv);
            mask.SetGlobalBuffer((__gm__ float *)mm);
            out.SetGlobalBuffer((__gm__ float *)oo);
            ws.SetGlobalBuffer((__gm__ float *)workspace + bid * 131200);
            uint32_t per = tasks / tiles / cores * tiles;
            uint32_t tail = tasks - per * cores;
            uint32_t rounds = per + (tail > bid ? (tail - bid + cores - 1) / cores : 0);
            uint32_t rest = tail / tiles;
            if (tiles == 3 && rest * 2 <= cores)
                rounds = per +
                         (rest * 2 + (rest + 1) / 2 <= cores
                              ? (bid < rest * 2                    ? 1
                                 : bid < rest * 2 + (rest + 1) / 2 ? ((bid - rest * 2) * 2 + 1 < rest ? 2 : 1)
                                                                   : 0)
                              : (bid < rest       ? 1
                                 : bid < rest * 2 ? 2
                                                  : 0));
            if (!rounds)
                return;
            k.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            v.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            InitSocState();
            if ASCEND_IS_AIC {
                constexpr uint32_t n = 64;
                SetHF32Mode(false);
                SetMMRowMajor();
                LocalTensor<float> l1(TPosition::A1, 0, 131072);
                LocalTensor<float> a(TPosition::A2, 0, 16384);
                LocalTensor<float> b(TPosition::B2, 0, 16384);
                LocalTensor<float> c(TPosition::CO1, 0, 32768);

                Nd2NzParams pq;
                pq.ndNum = m / 16;
                pq.nValue = 16;
                pq.dValue = d;
                pq.srcDValue = d;
                pq.srcNdMatrixStride = 16 * d;
                pq.dstNzC0Stride = 16;
                pq.dstNzNStride = 1;
                pq.dstNzMatrixStride = 16 * d;
                Nd2NzParams pk = pq;
                pk.ndNum = s / n;
                pk.nValue = n;
                pk.srcNdMatrixStride = n * d;
                pk.dstNzC0Stride = n;
                pk.dstNzMatrixStride = n * d;
                Nd2NzParams pv;
                pv.ndNum = n / 16;
                pv.nValue = 16;
                pv.dValue = d;
                pv.srcDValue = d;
                pv.srcNdMatrixStride = 16 * d;
                pv.dstNzC0Stride = 16;
                pv.dstNzNStride = 1;
                pv.dstNzMatrixStride = 16 * d;
                auto pp = pq;
                pp.dValue = n;
                pp.srcDValue = n;
                pp.srcNdMatrixStride = 16 * n;
                pp.dstNzMatrixStride = 16 * n;
                auto restore = pv;
                restore.ndNum = 8;
                auto pairp = pp;
                pairp.ndNum = 16;
                bool tailSwitch = rounds > 1 && Task(rounds - 1, bid, tiles, cores, tasks) / tiles !=
                                                    Task(rounds - 2, bid, tiles, cores, tasks) / tiles;
                uint32_t first = Task(0, bid, tiles, cores, tasks);
                uint32_t h = first / tiles;
                uint32_t start = first % tiles * m;
                DataCopy(l1[49152], q[(h * s + start) * d], pq);
                Sync<HardEvent::MTE2_MTE1>();
                LoadA(a, l1[49152], m, d);
                Sync<HardEvent::MTE1_MTE2>();
                auto firstk = pk;
                firstk.ndNum = HeadPrefix(0, rounds, bid, tiles, cores, tasks, s, t->causal) / n;
                DataCopy(l1, k[h * s * d], firstk);
                Sync<HardEvent::MTE2_MTE1>();
                auto allv = pv;
                allv.ndNum = HeadPrefix(0, rounds, bid, tiles, cores, tasks, s, t->causal) / 16;
                DataCopy(l1[65536], v[h * s * d], allv);
                for (uint32_t step = 0; step <= rounds; ++step) {
                    uint32_t slot = step % 2;
                    uint32_t task = Task(step, bid, tiles, cores, tasks);
                    uint32_t h = task / tiles;
                    uint32_t start = task % tiles * m;
                    uint32_t active = t->causal ? start + m : s;
                    uint32_t headLimit =
                        step < rounds ? HeadPrefix(step, rounds, bid, tiles, cores, tasks, s, t->causal) : 0;
                    uint32_t nextLimit = step + 1 < rounds ? HeadPrefix(step + 1, rounds, bid, tiles, cores,
                                                                        tasks, s, t->causal)
                                                           : 0;
                    if (step < rounds) {
                        LoadData2DParams lb;
                        lb.repeatTimes = n * d / 128;
                        lb.srcStride = 1;
                        MmadParams mp;
                        mp.m = m;
                        mp.n = n;
                        mp.k = d;
                        mp.cmatrixInitVal = true;
                        mp.unitFlag = 3;
                        FixpipeParamsV220 fp;
                        fp.nSize = n;
                        fp.mSize = m;
                        fp.srcStride = m;
                        fp.dstStride = n;
                        fp.ndNum = 1;
                        fp.unitFlag = 3;
                        LoadData(b, l1, lb);
                        Sync<HardEvent::MTE1_M>();
                        if (step + 1 < rounds) {
                            uint32_t qt = Task(step + 1, bid, tiles, cores, tasks);
                            DataCopy(l1[114688], q[((qt / tiles) * s + (qt % tiles) * m) * d], pq);
                        }
                        for (uint32_t col = 0; col < s / n; ++col) {
                            uint32_t qrow = t->causal && col * n == start + 64 ? 64 : 0;
                            mp.m = m - qrow;
                            fp.mSize = mp.m;
                            fp.srcStride = mp.m;
                            if (!t->causal || col * n < start + m)
                                Mmad(c[(col % 4) * 8192], a[qrow * d], b[(col % 2) * 8192], mp);
                            if (col + 1 < s / n && (!t->causal || (col + 1) * n < start + m))
                                LoadData(b[((col + 1) % 2) * 8192], l1[(col + 1) * n * d], lb);
                            if (step + 1 < rounds && Task(step + 1, bid, tiles, cores, tasks) / tiles != h &&
                                col * n < nextLimit) {
                                Sync<HardEvent::MTE1_MTE2>();
                                auto pn = pk;
                                pn.ndNum = 1;
                                DataCopy(l1[col * n * d],
                                         k[(Task(step + 1, bid, tiles, cores, tasks) / tiles) * s * d +
                                           col * n * d],
                                         pn);
                            }

                            if (!t->causal || col * n < start + m)
                                Fixpipe<float, float, CFG_ROW_MAJOR>(
                                    ws[slot * m * s + col * m * n + qrow * n], c[(col % 4) * 8192], fp);
                            if (col % 2)
                                CrossCoreSetFlag<2, PIPE_FIX>(slot * 5 + col / 2);
                            Sync<HardEvent::M_MTE1>();
                            Sync<HardEvent::MTE1_M>();
                        }
                        Sync<HardEvent::MTE1_MTE2>();
                    }
                    if (step == 0) {
                        if (rounds > 1) {
                            uint32_t next = Task(1, bid, tiles, cores, tasks);
                            uint32_t nh = next / tiles;
                            uint32_t ns = next % tiles * m;
                            Sync<HardEvent::MTE2_MTE1>();
                            LoadA(a, l1[114688], m, d);
                            Sync<HardEvent::MTE1_MTE2>();
                        }
                        continue;
                    }
                    uint32_t prev = (step - 1) % 2;
                    uint32_t old = Task(step - 1, bid, tiles, cores, tasks);
                    uint32_t ph = old / tiles;
                    uint32_t ps = old % tiles * m;
                    uint32_t next = Task(step + 1, bid, tiles, cores, tasks);
                    uint32_t nh = next / tiles;
                    uint32_t ns = next % tiles * m;
                    uint32_t vb = 65536;
                    CrossCoreWaitFlag(prev * 5);
                    uint32_t limit = t->causal ? ps + m : s;

                    Sync<HardEvent::MTE2_MTE1>();
                    LoadB(b, l1[vb], n, d);
                    if (t->causal && limit == 128) {
                        auto pn = pairp;
                        pn.ndNum = 8;
                        DataCopy(l1[49152], ws[prev * m * s], pn);
                        pn.ndNum = 4;
                        DataCopy(l1[49152 + 12288], ws[prev * m * s + 12288], pn);
                    } else
                        DataCopy(l1[49152], ws[prev * m * s], pairp);
                    Sync<HardEvent::MTE2_MTE1>();
                    LoadA(a, l1[49152], m, n);
                    Sync<HardEvent::MTE1_M>();
                    MmadParams mp;
                    mp.m = m / 2;
                    mp.n = d;
                    mp.k = n;
                    for (uint32_t col = 0; col < limit / n; ++col) {
                        mp.cmatrixInitVal = col == 0;
                        if (!t->causal || col + 1 < limit / n) {
                            mp.unitFlag = col + (t->causal ? 2 : 1) == limit / n ? 3 : 2;
                            Mmad(c, a[(col % 2) * 8192], b[(col % 2) * 8192], mp);
                        }
                        mp.unitFlag = col + 1 == limit / n ? 3 : 2;
                        Mmad(c[m / 2 * d], a[(col % 2) * 8192 + m / 2 * n], b[(col % 2) * 8192], mp);
                        if (col + 1 < limit / n)
                            LoadB(b[((col + 1) % 2) * 8192], l1[vb + (col + 1) * n * d], n, d);
                        if (step < rounds && h != ph && col * n < headLimit) {
                            Sync<HardEvent::MTE1_MTE2>();
                            DataCopy(l1[65536 + col * n * d], v[h * s * d + col * n * d], pv);
                        }
                        if (col + 1 < limit / n) {
                            uint32_t nc = col + 1;
                            if (nc % 2 == 0)
                                Sync<HardEvent::MTE2_MTE1>();
                            uint32_t r = t->causal && nc + 1 == limit / n ? 64 : 0;
                            LoadA(a[(nc % 2) * 8192 + r * n], l1[49152 + (nc % 2) * 8192 + r * n], m - r, n);
                        }
                        if (col % 2 == 0 && col + 2 < limit / n) {
                            uint32_t nc = col + 2;
                            Sync<HardEvent::MTE1_MTE2>();
                            CrossCoreWaitFlag(prev * 5 + nc / 2);
                            if (t->causal && nc + 2 == limit / n) {
                                auto pn = pairp;
                                pn.ndNum = 8;
                                DataCopy(l1[49152], ws[prev * m * s + nc * m * n], pn);
                                pn.ndNum = 4;
                                DataCopy(l1[49152 + 12288], ws[prev * m * s + nc * m * n + 12288], pn);
                            } else
                                DataCopy(l1[49152], ws[prev * m * s + nc * m * n], pairp);
                        }
                        Sync<HardEvent::M_MTE1>();
                        Sync<HardEvent::MTE1_M>();
                    }
                    for (uint32_t col = (limit + 127) / 128; col < s / 128; ++col)
                        CrossCoreWaitFlag(prev * 5 + col);
                    if (step < rounds && h != ph) {
                        for (uint32_t col = limit / n; col < headLimit / n; ++col)
                            DataCopy(l1[65536 + col * n * d], v[h * s * d + col * n * d], pv);
                    }
                    FixpipeParamsV220 fp;
                    fp.nSize = d;
                    fp.mSize = m / 2;
                    fp.srcStride = m / 2;
                    fp.dstStride = d;
                    fp.ndNum = 1;
                    fp.unitFlag = 3;
                    Fixpipe<float, float, CFG_ROW_MAJOR>(out[(ph * s + ps) * d], c, fp);
                    Fixpipe<float, float, CFG_ROW_MAJOR>(out[(ph * s + ps + m / 2) * d], c[m / 2 * d], fp);
                    CrossCoreSetFlag<2, PIPE_FIX>(12 + prev);
                    Sync<HardEvent::M_MTE1>();
                    Sync<HardEvent::MTE1_MTE2>();
                    if (step + 1 < rounds) {
                        Sync<HardEvent::MTE2_MTE1>();
                        LoadA(a, l1[114688], m, d);
                        Sync<HardEvent::MTE1_MTE2>();
                    }
                }
                Sync<HardEvent::FIX_M>();
            } else {
                constexpr uint32_t n = 128;
                constexpr uint32_t rows = m / 2;
                uint32_t rb = GetSubBlockIdx() * rows;
                LocalTensor<float> x(TPosition::VECCALC, 0, 32768);
                LocalTensor<float> tmp(TPosition::VECCALC, 131072, 8192);
                LocalTensor<float> reduced(TPosition::VECCALC, 163840, 4096);
                LocalTensor<float> sum(TPosition::VECCALC, 180224, 256);
                LocalTensor<float> br(TPosition::VECCALC, 181248, 1024);
                LocalTensor<uint8_t> triangle(TPosition::VECCALC, 185344, 512);
                auto bits = triangle.ReinterpretCast<uint32_t>();
                for (uint32_t r = 0; r < 64; ++r) {
                    bits.SetValue(r * 2, r >= 31 ? ~uint32_t(0) : (uint32_t(1) << (r + 1)) - 1);
                    bits.SetValue(r * 2 + 1, r < 32    ? 0
                                             : r == 63 ? ~uint32_t(0)
                                                       : (uint32_t(1) << (r - 31)) - 1);
                }
                Sync<HardEvent::S_V>();
                uint64_t pendingBits = 0;
                uint32_t pendingH = 0;
                uint32_t pendingStart = 0;
                for (uint32_t iteration = 0; iteration < rounds; ++iteration) {
                    uint64_t currentBits = 0;
                    uint32_t task = Task(iteration, bid, tiles, cores, tasks);
                    uint32_t h = task / tiles;
                    uint32_t job = iteration % 2;
                    uint32_t start = task % tiles * m;
                    uint32_t active = t->causal ? start + m : s;
                    LocalTensor<float> maskNext(TPosition::VECCALC, 98304, 8192);
                    if (t->hasMask)
                        DataCopyPad(tmp, mask[((h / heads) * s + start + rb) * s],
                                    DataCopyExtParams{rows, n * 4, (s - n) * 4, 0, 0},
                                    DataCopyPadExtParams<float>{false, 0, 0, 0});
                    CrossCoreWaitFlag(job * 5);
                    DataCopyPad(x, ws[job * m * s + rb * 64],
                                DataCopyExtParams{uint16_t(t->causal && rb == 0 && start == 0 ? 1 : 2),
                                                  rows * 64 * 4, (m - rows) * 64 * 4, 0, 0},
                                DataCopyPadExtParams<float>{false, 0, 0, 0});
                    SetFlag<HardEvent::MTE2_V>(2);
                    for (uint32_t col = 0; col < s; col += n) {
                        if (col >= active) {
                            CrossCoreWaitFlag(job * 5 + col / n);
                            continue;
                        }
                        WaitFlag<HardEvent::MTE2_V>(2);
                        auto maskCurrent = (col / n) % 2 ? maskNext : tmp;
                        if (t->hasMask && col + n < active) {
                            if (col)
                                WaitFlag<HardEvent::V_MTE2>(3 + ((col / n - 1) % 2));
                            auto nextMask = (col / n) % 2 ? tmp : maskNext;
                            DataCopyPad(nextMask, mask[((h / heads) * s + start + rb) * s + col + n],
                                        DataCopyExtParams{rows, n * 4, (s - n) * 4, 0, 0},
                                        DataCopyPadExtParams<float>{false, 0, 0, 0});
                        }
                        if (t->causal && rb == 0 && col == start) {
                            Duplicate(x[col * rows + rows * 64], 0.0f, rows * 64);
                            PipeBarrier<PIPE_V>();
                        }
                        Muls(x[col * rows], x[col * rows], float(t->scale), rows * n);
                        PipeBarrier<PIPE_V>();
                        if (t->hasMask) {
                            for (uint32_t part = 0; part < n; part += 64)
                                Add(x[col * rows + part * rows], x[col * rows + part * rows],
                                    maskCurrent[part], uint64_t(64), rows, {1, 1, 1, 8, 8, 16});
                            PipeBarrier<PIPE_V>();
                            if (col + 2 * n < active)
                                SetFlag<HardEvent::V_MTE2>(3 + (col / n) % 2);
                            Maxs(x[col * rows], x[col * rows], -3.402823466e38f, rows * n);
                            PipeBarrier<PIPE_V>();
                        }
                        if (t->causal && col == start) {
                            Select(x[col * rows + rb * rows], triangle, x[col * rows + rb * rows],
                                   -3.402823466e38f, SELMODE::VSEL_TENSOR_SCALAR_MODE, rows * 64);
                            if (rb == 0)
                                Duplicate(x[col * rows + rows * 64], -3.402823466e38f, rows * 64);
                            PipeBarrier<PIPE_V>();
                        }
                        if (col == 0)
                            Max(reduced, x, x[rows * 64], rows * 64);
                        else {
                            Max(reduced, reduced, x[col * rows], rows * 64);
                            PipeBarrier<PIPE_V>();
                            Max(reduced, reduced, x[col * rows + rows * 64], rows * 64);
                        }
                        PipeBarrier<PIPE_V>();
                        if (col + n < active) {
                            CrossCoreWaitFlag(job * 5 + col / n + 1);
                            DataCopyPad(
                                x[(col + n) * rows], ws[job * m * s + (col + n) * m + rb * 64],
                                DataCopyExtParams{uint16_t(t->causal && rb == 0 && col + n == start ? 1 : 2),
                                                  rows * 64 * 4, (m - rows) * 64 * 4, 0, 0},
                                DataCopyPadExtParams<float>{false, 0, 0, 0});
                            SetFlag<HardEvent::MTE2_V>(2);
                        }
                    }
                    WholeReduceMax(sum, reduced, 64, rows, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                    PipeBarrier<PIPE_V>();
                    if (t->causal && t->hasMask) {
                        CompareScalar(sum[64].ReinterpretCast<uint8_t>(), sum, -3.402823466e38f, CMPMODE::EQ,
                                      rows);
                        PipeBarrier<PIPE_V>();
                    }

                    Brcb(br, sum, rows / 8, {1, 8});
                    PipeBarrier<PIPE_V>();
                    for (uint32_t col = 0; col < active; col += n)
                        for (uint32_t part = 0; part < n; part += 64)
                            Sub(x[col * rows + part * rows], x[col * rows + part * rows], br, uint64_t(64),
                                rows, {1, 1, 0, 8, 8, 1});
                    PipeBarrier<PIPE_V>();
                    Exp(x, x, rows * active);
                    PipeBarrier<PIPE_V>();
                    DataCopy(tmp, x, rows * n);
                    PipeBarrier<PIPE_V>();
                    for (uint32_t col = n; col < active; col += n) {
                        Add(tmp, tmp, x[col * rows], rows * n);
                        PipeBarrier<PIPE_V>();
                    }
                    Add(reduced, tmp, tmp[rows * 64], rows * 64);
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum(sum, reduced, 64, rows, 1, 1, 8);
                    Duplicate(sum[128], 1.0f, rows);
                    PipeBarrier<PIPE_V>();
                    Div(sum, sum[128], sum, rows);
                    PipeBarrier<PIPE_V>();
                    Brcb(br, sum, rows / 8, {1, 8});
                    PipeBarrier<PIPE_V>();
                    for (uint32_t col = 0; col < s; col += n) {
                        if (col >= active) {
                            CrossCoreSetFlag<2, PIPE_MTE3>(job * 5 + col / n);
                            continue;
                        }
                        for (uint32_t part = 0; part < n; part += 64)
                            Mul(x[col * rows + part * rows], x[col * rows + part * rows], br, uint64_t(64),
                                rows, {1, 1, 0, 8, 8, 1});
                        Sync<HardEvent::V_MTE3>();
                        DataCopyPad(
                            ws[job * m * s + col * m + rb * 64], x[col * rows],
                            DataCopyExtParams{uint16_t(t->causal && rb == 0 && col + n == active ? 1 : 2),
                                              rows * 64 * 4, 0, (m - rows) * 64 * 4, 0});
                        CrossCoreSetFlag<2, PIPE_MTE3>(job * 5 + col / n);
                    }
                    if (t->causal && t->hasMask) {
                        Sync<HardEvent::V_S>();
                        currentBits = sum[64].ReinterpretCast<uint64_t>().GetValue(0);
                    }
                    Sync<HardEvent::MTE3_V>();
                    Sync<HardEvent::MTE3_MTE2>();
                    if (iteration) {
                        CrossCoreWaitFlag(12 + (iteration - 1) % 2);
                        if (pendingBits)
                            Repair(v, out, x, reduced, s, d, pendingH, pendingStart + rb, pendingBits);
                    }
                    pendingBits = currentBits;
                    pendingH = h;
                    pendingStart = start;
                }
                CrossCoreWaitFlag(12 + (rounds - 1) % 2);
                if (pendingBits)
                    Repair(v, out, x, reduced, s, d, pendingH, pendingStart + rb, pendingBits);
            }
        }

        __aicore__ inline void Repair(GlobalTensor<float> v, GlobalTensor<float> out, LocalTensor<float> x,
                                      LocalTensor<float> mean, uint32_t s, uint32_t d, uint32_t h,
                                      uint32_t start, uint64_t bits) {
            Duplicate(mean, 0.0f, d);
            PipeBarrier<PIPE_V>();
            for (uint32_t r = 0; r < s; r += 128) {
                uint32_t count = s - r < 128 ? s - r : 128;
                DataCopy(x, v[(h * s + r) * d], count * d);
                Sync<HardEvent::MTE2_V>();
                for (uint32_t stride = count / 2; stride > 0; stride /= 2) {
                    Add(x, x, x[stride * d], stride * d);
                    PipeBarrier<PIPE_V>();
                }
                Add(mean, mean, x, d);
                PipeBarrier<PIPE_V>();
                Sync<HardEvent::V_MTE2>();
            }

            Muls(mean, mean, 1.0f / s, d);
            Sync<HardEvent::V_MTE3>();
            for (uint32_t r = 0; r < 64; ++r)
                if (bits & (uint64_t(1) << r))
                    DataCopy(out[(h * s + start + r) * d], mean, d);
            Sync<HardEvent::MTE3_V>();
        }
    };
}

#include "kernel_operator.h"

using namespace AscendC;
namespace ResidentAttention {
    template <class T> class Kernel {
        GlobalTensor<T> queryGm, keyGm, valueGm;
        GlobalTensor<T> maskGm, outputGm;
        LocalTensor<float> query, keys, values;
        LocalTensor<float> products, scores, mask;
        LocalTensor<float> broadcast, reduction;
        LocalTensor<T> transferBuffer;
        uint32_t seqLen, headDim, headCount;
        uint32_t rows, cores;
        uint32_t causal, hasMask, paddedSeqLen;
        float scale;

        template <HardEvent E> __aicore__ inline void Sync() {
            SetFlag<E>(0);
            WaitFlag<E>(0);
        }

      public:
        __aicore__ inline void Run(GM_ADDR queryAddress, GM_ADDR keyAddress, GM_ADDR valueAddress,
                                   GM_ADDR maskAddress, GM_ADDR outputAddress, GM_ADDR tiling) {
            auto params = (__gm__ FlashAttentionTilingData *)tiling;
            seqLen = params->length;
            headDim = params->dim;
            headCount = params->heads;
            rows = params->batches * headCount * seqLen;
            cores = params->cores;
            causal = params->causal;
            hasMask = params->hasMask;
            scale = params->scale;
            paddedSeqLen = 1;
            while (paddedSeqLen < seqLen)
                paddedSeqLen *= 2;

            queryGm.SetGlobalBuffer((__gm__ T *)queryAddress);
            keyGm.SetGlobalBuffer((__gm__ T *)keyAddress);
            valueGm.SetGlobalBuffer((__gm__ T *)valueAddress);
            maskGm.SetGlobalBuffer((__gm__ T *)maskAddress);
            outputGm.SetGlobalBuffer((__gm__ T *)outputAddress);

            InitSocState();
            LocalTensor<uint8_t> storage(TPosition::VECCALC, 0, 65536);
            query = storage.ReinterpretCast<float>();
            keys = query[headDim];
            values = keys[paddedSeqLen * headDim];
            products = values[paddedSeqLen * headDim];
            scores = products[4096];
            mask = scores[64];
            broadcast = mask[64];
            reduction = broadcast[512];
            transferBuffer = storage.ReinterpretCast<T>()[49152 / sizeof(T)];

            for (uint32_t row = GetBlockIdx(); row < rows; row += cores) {
                uint32_t batchHead = row / seqLen;
                uint32_t queryPos = row % seqLen;
                uint32_t validKeys = causal ? queryPos + 1 : seqLen;

                if constexpr (sizeof(T) == 2) {
                    if (seqLen < paddedSeqLen) {
                        Duplicate(transferBuffer, T(0), (1 + 2 * paddedSeqLen) * headDim);
                        Sync<HardEvent::V_MTE2>();
                    }
                    DataCopy(transferBuffer, queryGm[row * headDim], headDim);
                    DataCopy(transferBuffer[headDim], keyGm[batchHead * seqLen * headDim], seqLen * headDim);
                    DataCopy(transferBuffer[(1 + paddedSeqLen) * headDim],
                             valueGm[batchHead * seqLen * headDim], seqLen * headDim);
                    Sync<HardEvent::MTE2_V>();
                    Cast(query, transferBuffer, RoundMode::CAST_NONE, (1 + 2 * paddedSeqLen) * headDim);
                } else {
                    if (seqLen < paddedSeqLen) {
                        Duplicate(query, 0.0f, (1 + 2 * paddedSeqLen) * headDim);
                        Sync<HardEvent::V_MTE2>();
                    }
                    DataCopy(query, queryGm[row * headDim], headDim);
                    DataCopy(keys, keyGm[batchHead * seqLen * headDim], seqLen * headDim);
                    DataCopy(values, valueGm[batchHead * seqLen * headDim], seqLen * headDim);
                    Sync<HardEvent::MTE2_V>();
                }

                Duplicate(scores, 0.0f, 64);
                Duplicate(reduction, 0.0f, 8);
                Sync<HardEvent::V_MTE2>();
                if (hasMask) {
                    DataCopyPad(transferBuffer, maskGm[(batchHead / headCount * seqLen + queryPos) * seqLen],
                                DataCopyExtParams{1, seqLen * sizeof(T), 0, 0, 0},
                                DataCopyPadExtParams<T>{false, 0, 0, 0});
                    Sync<HardEvent::MTE2_V>();
                    if constexpr (sizeof(T) == 2)
                        Cast(mask, transferBuffer, RoundMode::CAST_NONE, (seqLen + 7) / 8 * 8);
                    else
                        DataCopy(mask, transferBuffer.template ReinterpretCast<float>(),
                                 (seqLen + 7) / 8 * 8);
                }
                PipeBarrier<PIPE_V>();

                Mul(products, keys, query, uint64_t(headDim), seqLen,
                    {1, 1, 1, uint8_t(headDim / 8), uint8_t(headDim / 8), 0});
                PipeBarrier<PIPE_V>();
                WholeReduceSum(scores, products, headDim, seqLen, 1, 1, headDim / 8);
                PipeBarrier<PIPE_V>();
                Muls(scores, scores, scale, (seqLen + 7) / 8 * 8);
                PipeBarrier<PIPE_V>();
                if (hasMask) {
                    Add(scores, scores, mask, (seqLen + 7) / 8 * 8);
                    PipeBarrier<PIPE_V>();
                }

                Maxs(scores, scores, -3.402823466e38f, validKeys);
                PipeBarrier<PIPE_V>();
                WholeReduceMax(reduction, scores, validKeys, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                PipeBarrier<PIPE_V>();
                Brcb(broadcast, reduction, 1, {1, 8});
                PipeBarrier<PIPE_V>();
                Sub(scores, scores, broadcast, uint64_t(validKeys), 1, {1, 1, 0, 8, 8, 0});
                PipeBarrier<PIPE_V>();

                Exp(scores, scores, validKeys);
                PipeBarrier<PIPE_V>();
                WholeReduceSum(reduction, scores, validKeys, 1, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                Brcb(broadcast, reduction, 1, {1, 8});
                PipeBarrier<PIPE_V>();
                Div(scores, scores, broadcast, uint64_t(validKeys), 1, {1, 1, 0, 8, 8, 0});
                PipeBarrier<PIPE_V>();

                if (validKeys < paddedSeqLen) {
                    uint64_t paddingMask[2] = {
                        ((uint64_t(1) << paddedSeqLen) - 1) ^ ((uint64_t(1) << validKeys) - 1), 0};

                    Duplicate(scores, 0.0f, paddingMask, 1, 1, 8);
                    PipeBarrier<PIPE_V>();
                }

                Brcb(broadcast, scores, (paddedSeqLen + 7) / 8, {1, 8});
                PipeBarrier<PIPE_V>();
                Mul(products, values, broadcast, uint64_t(headDim), paddedSeqLen,
                    {1, 1, 0, uint8_t(headDim / 8), uint8_t(headDim / 8), 1});
                PipeBarrier<PIPE_V>();
                for (uint32_t step = paddedSeqLen / 2; step; step /= 2) {
                    Add(products, products, products[step * headDim], step * headDim);
                    PipeBarrier<PIPE_V>();
                }

                if constexpr (sizeof(T) == 2) {
                    Cast(transferBuffer, products, RoundMode::CAST_RINT, headDim);
                    Sync<HardEvent::V_MTE3>();
                    DataCopy(outputGm[row * headDim], transferBuffer, headDim);
                } else {
                    Sync<HardEvent::V_MTE3>();
                    DataCopy(outputGm[row * headDim], products, headDim);
                }
                Sync<HardEvent::MTE3_V>();
                Sync<HardEvent::MTE3_MTE2>();
            }
        }
    };
}

#include "kernel_operator.h"

using namespace AscendC;
namespace CompactHalfAttention {
    template <HardEvent E> __aicore__ inline void Sync() {
        SetFlag<E>(0);
        WaitFlag<E>(0);
    }

    template <uint32_t S = 0, uint32_t D = 0, bool Packed = false, bool Solo = false> class Kernel {
      public:
        __aicore__ inline void Run(GM_ADDR qq, GM_ADDR kk, GM_ADDR vv, GM_ADDR oo, GM_ADDR workspace,
                                   GM_ADDR tiling) {
            ICachePreLoad(1);
            auto t = (__gm__ FlashAttentionTilingData *)tiling;
            auto mt = (__gm__ FlashAttentionCompactMeta *)tiling;
            uint32_t s = S ? S : t->length;
            uint32_t d = D ? D : t->dim;
            uint32_t m = s;
            uint32_t tiles = (s + m - 1) / m;
            uint32_t tasks = Packed ? mt->tasks : t->batches * t->heads * tiles;
            uint32_t cores = Packed ? mt->cores : t->cores;
            uint32_t bid = GetBlockIdx();
            uint32_t causal = Packed ? mt->causal : t->causal;
            float scale = Packed ? mt->scale : t->scale;
            if ASCEND_IS_AIV {
                if constexpr (!Solo)
                    bid /= 2;
            }
            GlobalTensor<half> q, k, v, out;
            GlobalTensor<float> ws, vf;
            auto ptr = (__gm__ float *)workspace + bid * (Packed ? 8320 : 32768) + (Packed ? 128 : 0);
            q.SetGlobalBuffer((__gm__ half *)qq);
            k.SetGlobalBuffer((__gm__ half *)kk);
            v.SetGlobalBuffer((__gm__ half *)vv);
            out.SetGlobalBuffer((__gm__ half *)oo);
            ws.SetGlobalBuffer(ptr);
            vf.SetGlobalBuffer(ptr + (Packed ? 4096 : 8192));
            InitSocState();
            if ASCEND_IS_AIC {
                SetHF32Mode(false);
                LocalTensor<half> ql(TPosition::A1, 0, 8192);
                LocalTensor<half> kl(TPosition::B1, 16384, 8192);
                LocalTensor<half> pp(TPosition::A1, 49152, 8192);
                LocalTensor<half> a(TPosition::A2, 0, 8192), b(TPosition::B2, 0, 8192);
                LocalTensor<float> c(TPosition::CO1, 0, 8192);
                LocalTensor<float> af(TPosition::A2, 0, 8192);
                LocalTensor<float> bf(TPosition::B2, 0, 8192);
                LocalTensor<float> pf(TPosition::A1, 49152, 8192);
                LocalTensor<float> vl(TPosition::B1, 65536, 8192);
                for (uint32_t task = bid; task < tasks; task += cores) {
                    uint32_t h = task / tiles;
                    uint32_t start = task % tiles * m;
                    uint32_t nr = s - start < m ? s - start : m;
                    Nd2NzParams nq;
                    nq.ndNum = 1;
                    nq.nValue = nr;
                    nq.dValue = d;
                    nq.srcDValue = d;
                    nq.dstNzC0Stride = nr;
                    nq.dstNzNStride = 1;
                    Nd2NzParams nk = nq;
                    nk.nValue = s;
                    nk.dstNzC0Stride = s;
                    DataCopy(ql, q[(h * s + start) * d], nq);
                    DataCopy(kl, k[h * s * d], nk);
                    Sync<HardEvent::MTE2_MTE1>();
                    LoadData2DParams la;
                    la.repeatTimes = nr / 16;
                    la.srcStride = 1;
                    la.dstGap = d / 16 - 1;
                    for (uint32_t j = 0; j < d / 16; ++j)
                        LoadData(a[j * 256], ql[j * nr * 16], la);
                    LoadData2DParams lb;
                    lb.repeatTimes = s * d / 256;
                    lb.srcStride = 1;
                    LoadData(b, kl, lb);
                    Sync<HardEvent::MTE1_M>();
                    MmadParams mp;
                    mp.m = nr;
                    mp.n = s;
                    mp.k = d;
                    mp.cmatrixInitVal = true;
                    mp.unitFlag = 3;
                    Mmad(c, a, b, mp);
                    FixpipeParamsV220 fp;
                    fp.nSize = s;
                    fp.mSize = nr;
                    fp.srcStride = nr;
                    fp.dstStride = s;
                    fp.ndNum = 1;
                    fp.unitFlag = 3;
                    Fixpipe<float, float, CFG_ROW_MAJOR>(ws, c, fp);
                    CrossCoreSetFlag<2, PIPE_FIX>(0);
                    if constexpr (Packed) {
                        CrossCoreWaitFlag(2);
                        nk.ndNum = s / 16;
                        nk.nValue = 16;
                        nk.dValue = d;
                        nk.srcDValue = d;
                        nk.srcNdMatrixStride = 16 * d;
                        nk.dstNzC0Stride = 16;
                        nk.dstNzMatrixStride = 16 * d;
                        DataCopy(vl, vf, nk);
                        Sync<HardEvent::MTE2_MTE1>();
                        Sync<HardEvent::M_MTE1>();
                        if (task + cores < tasks)
                            CrossCoreSetFlag<2, PIPE_MTE2>(3);
                        LoadData2dTransposeParams pb;
                        pb.repeatTimes = d / 16;
                        pb.srcStride = 1;
                        pb.dstGap = 0;
                        pb.dstFracGap = d / 16 - 1;
                        for (uint32_t j = 0; j < s / 16; ++j)
                            LoadDataWithTranspose(bf[j * d * 16], vl[j * d * 16], pb);
                    }
                    CrossCoreWaitFlag(1);
                    nq.ndNum = nr / 16;
                    nq.nValue = 16;
                    nq.dValue = s;
                    nq.srcDValue = s;
                    nq.srcNdMatrixStride = 16 * s;
                    nq.dstNzC0Stride = 16;
                    nq.dstNzMatrixStride = 16 * s;
                    DataCopy(pf, ws, nq);
                    nk.ndNum = s / 16;
                    nk.nValue = 16;
                    nk.dValue = d;
                    nk.srcDValue = d;
                    nk.srcNdMatrixStride = 16 * d;
                    nk.dstNzC0Stride = 16;
                    nk.dstNzMatrixStride = 16 * d;
                    if constexpr (!Packed)
                        DataCopy(vl, vf, nk);
                    Sync<HardEvent::MTE2_MTE1>();
                    if constexpr (!Packed)
                        Sync<HardEvent::M_MTE1>();
                    LoadData2DParams pa;
                    pa.repeatTimes = nr * s / 128;
                    pa.srcStride = 1;
                    LoadData(af, pf, pa);
                    LoadData2dTransposeParams pb;
                    pb.repeatTimes = d / 16;
                    pb.srcStride = 1;
                    pb.dstGap = 0;
                    pb.dstFracGap = d / 16 - 1;
                    if constexpr (!Packed)
                        for (uint32_t j = 0; j < s / 16; ++j)
                            LoadDataWithTranspose(bf[j * d * 16], vl[j * d * 16], pb);
                    Sync<HardEvent::MTE1_M>();
                    Sync<HardEvent::FIX_M>();
                    mp.n = d;
                    mp.k = s;
                    Mmad(c, af, bf, mp);
                    fp.nSize = d;
                    fp.dstStride = d;
                    fp.quantPre = QuantMode_t::F322F16;
                    Fixpipe<half, float, CFG_ROW_MAJOR>(out[(h * s + start) * d], c, fp);
                    if (task + cores < tasks) {
                        Sync<HardEvent::FIX_M>();
                        Sync<HardEvent::MTE1_MTE2>();
                    }
                }
            } else {
                LocalTensor<float> x(TPosition::VECCALC, 0, 4096);
                LocalTensor<float> back(TPosition::VECCALC, 16384, 4096);
                LocalTensor<float> sums(TPosition::VECCALC, 32768, 128);
                LocalTensor<float> br(TPosition::VECCALC, 33280, 512);
                LocalTensor<half> hi(TPosition::VECCALC, 36864, 4096);
                LocalTensor<half> lo(TPosition::VECCALC, 45056, 4096);
                for (uint32_t task = bid; task < tasks; task += cores) {
                    uint32_t rbase = Solo ? 0 : GetSubBlockIdx() * (s / 2);
                    uint32_t start = rbase;
                    uint32_t nr = Solo ? s : s / 2;
                    DataCopy(hi, v[(task * s + rbase) * d], nr * d);
                    Sync<HardEvent::MTE2_V>();
                    Cast(back, hi, RoundMode::CAST_NONE, nr * d);
                    Sync<HardEvent::V_MTE3>();
                    if constexpr (Packed) {
                        DataCopy(vf[rbase * d], back, nr * d);
                        CrossCoreSetFlag<2, PIPE_MTE3>(2);
                    }
                    LocalTensor<float> bias(TPosition::VECCALC, 49152, 4096);
                    LocalTensor<uint64_t> selected(TPosition::VECCALC, 65536, 64);
                    if constexpr (Packed) {
                        if (causal) {
                            for (uint32_t r = 0; r < nr; r += 4) {
                                uint64_t a = (uint64_t(1) << (start + r + 1)) - 1;
                                uint64_t b = (uint64_t(1) << (start + r + 2)) - 1;
                                uint64_t c = (uint64_t(1) << (start + r + 3)) - 1;
                                uint64_t e = (uint64_t(1) << (start + r + 4)) - 1;
                                selected.SetValue(r / 4 * 3, a | (b << 48));
                                selected.SetValue(r / 4 * 3 + 1, (b >> 16) | (c << 32));
                                selected.SetValue(r / 4 * 3 + 2, (c >> 32) | (e << 16));
                            }
                            Sync<HardEvent::S_V>();
                        }
                    }
                    if (causal && !Packed) {
                        Duplicate(bias, 0.0f, nr * s);
                        PipeBarrier<PIPE_V>();
                        for (uint32_t r = 0; r < nr; ++r) {
                            uint32_t keep = start + r + 1;
                            if (keep < s) {
                                uint64_t bits[2] = {(~uint64_t(0) << keep) &
                                                        (s == 64 ? ~uint64_t(0) : (uint64_t(1) << s) - 1),
                                                    0};
                                Duplicate(bias[r * s], -3.402823466e38f, bits, 1, 1, 8);
                            }
                        }
                        PipeBarrier<PIPE_V>();
                    }
                    CrossCoreWaitFlag(0);
                    if constexpr (!Packed)
                        DataCopy(vf[rbase * d], back, nr * d);
                    DataCopy(x, ws[rbase * s], nr * s);
                    Sync<HardEvent::MTE2_V>();
                    Muls(x, x, scale, nr * s);
                    PipeBarrier<PIPE_V>();
                    if (causal) {
                        if constexpr (Packed)
                            Select(x, selected.ReinterpretCast<uint8_t>(), x, -3.402823466e38f,
                                   SELMODE::VSEL_TENSOR_SCALAR_MODE, nr * s);
                        else
                            Add(x, x, bias, nr * s);
                        PipeBarrier<PIPE_V>();
                    }
                    WholeReduceMax(sums, x, s, nr, 1, 1, s / 8, ReduceOrder::ORDER_ONLY_VALUE);
                    PipeBarrier<PIPE_V>();
                    Brcb(br, sums, nr / 8, {1, 8});
                    PipeBarrier<PIPE_V>();
                    Sub(x, x, br, uint64_t(s), nr, {1, 1, 0, uint8_t(s / 8), uint8_t(s / 8), 1});
                    PipeBarrier<PIPE_V>();
                    Exp(x, x, nr * s);
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum(sums, x, s, nr, 1, 1, s / 8);
                    if constexpr (Packed)
                        Duplicate(sums[64], 1.0f, nr);
                    PipeBarrier<PIPE_V>();
                    if constexpr (Packed) {
                        Div(sums, sums[64], sums, nr);
                        PipeBarrier<PIPE_V>();
                    }
                    Brcb(br, sums, nr / 8, {1, 8});
                    PipeBarrier<PIPE_V>();
                    if constexpr (Packed)
                        Mul(x, x, br, uint64_t(s), nr, {1, 1, 0, uint8_t(s / 8), uint8_t(s / 8), 1});
                    else
                        Div(x, x, br, uint64_t(s), nr, {1, 1, 0, uint8_t(s / 8), uint8_t(s / 8), 1});
                    PipeBarrier<PIPE_V>();
                    Sync<HardEvent::V_MTE3>();
                    DataCopy(ws[rbase * s], x, nr * s);
                    CrossCoreSetFlag<2, PIPE_MTE3>(1);
                    if (task + cores < tasks) {
                        if constexpr (Packed)
                            CrossCoreWaitFlag(3);
                        Sync<HardEvent::MTE3_V>();
                        Sync<HardEvent::MTE3_MTE2>();
                    }
                }
            }
        }
    };
}

#include "kernel_operator.h"

using namespace AscendC;
namespace BatchedFloatAttention {
    constexpr uint32_t QT = 2;
    constexpr uint32_t D = 32;
    template <HardEvent E> __aicore__ inline void Sync() {
        SetFlag<E>(0);
        WaitFlag<E>(0);
    }

    template <uint32_t S = 0, int HM = -1, int CA = -1> class Kernel {
      public:
        __aicore__ inline void Run(GM_ADDR qq, GM_ADDR kk, GM_ADDR vv, GM_ADDR mm, GM_ADDR oo,
                                   GM_ADDR tiling) {
            ICachePreLoad(2);
            auto t = (__gm__ FlashAttentionTilingData *)tiling;
            bool hasMask = HM < 0 ? bool(t->hasMask) : bool(HM);
            bool causal = CA < 0 ? bool(t->causal) : bool(CA);
            uint32_t s = S ? S : t->length;
            uint32_t heads = t->heads;
            uint32_t tiles = (s + QT - 1) / QT;
            uint32_t tasks = t->batches * heads * tiles;
            uint32_t cores = t->cores;
            GlobalTensor<float> qg, kg, vg;
            GlobalTensor<float> mg, og;
            qg.SetGlobalBuffer((__gm__ float *)qq);
            kg.SetGlobalBuffer((__gm__ float *)kk);
            vg.SetGlobalBuffer((__gm__ float *)vv);
            mg.SetGlobalBuffer((__gm__ float *)mm);
            og.SetGlobalBuffer((__gm__ float *)oo);
            InitSocState();
            LocalTensor<float> q(TPosition::VECCALC, 0, 128);
            LocalTensor<float> k(TPosition::VECCALC, 512, 256);
            LocalTensor<float> v(TPosition::VECCALC, 1536, 256);
            LocalTensor<float> prod(TPosition::VECCALC, 2560, 1024);
            LocalTensor<float> scores(TPosition::VECCALC, 6656, 64);
            LocalTensor<float> sums(TPosition::VECCALC, 6912, 8);
            LocalTensor<float> br(TPosition::VECCALC, 7168, 256);
            LocalTensor<float> mask(TPosition::VECCALC, 8192, 64);
            LocalTensor<float> packed(TPosition::VECCALC, 8448, 64);
            LocalTensor<uint32_t> offsets(TPosition::VECCALC, 8704, 32);
            auto wideOffsets = offsets.template ReinterpretCast<uint64_t>();
#pragma unroll
            for (uint32_t i = 0; i < QT * 4; ++i) {
                uint32_t j = i * 2;
                uint32_t a = (j / 8 * s + j % 8) * 4;
                uint32_t b = (j / 8 * s + j % 8 + 1) * 4;
                wideOffsets.SetValue(i, uint64_t(a) | (uint64_t(b) << 32));
            }
            Sync<HardEvent::S_V>();
            for (uint32_t task = GetBlockIdx(); task < tasks; task += cores) {
                uint32_t h = task / tiles;
                uint32_t start = task % tiles * QT;
                uint32_t nr = s - start < QT ? s - start : QT;
                Duplicate(q, 0.0f, QT * D);
                if (s < 8)
                    Duplicate(v[s * D], 0.0f, (8 - s) * D);
                Duplicate(packed, 0.0f, QT * 8);
                Duplicate(sums, 0.0f, 8);
                Sync<HardEvent::V_MTE2>();
                DataCopy(q, qg[(h * s + start) * D], nr * D);
                DataCopy(k, kg[h * s * D], s * D);
                DataCopy(v, vg[h * s * D], s * D);
                if (hasMask)
                    DataCopyPad(packed, mg[(h / heads * s + start) * s],
                                DataCopyExtParams{1, nr * s * 4, 0, 0, 0},
                                DataCopyPadExtParams<float>{false, 0, 0, 0});
                Sync<HardEvent::MTE2_V>();
                Duplicate(prod, 0.0f, QT * 8 * D);
                PipeBarrier<PIPE_V>();
#pragma unroll
                for (uint32_t r = 0; r < QT; ++r)
                    Mul(prod[r * 8 * D], k, q[r * D], uint64_t(D), s, {1, 1, 1, 4, 4, 0});
                PipeBarrier<PIPE_V>();
                WholeReduceSum(scores, prod, D, QT * 8, 1, 1, 4);
                PipeBarrier<PIPE_V>();
                Muls(scores, scores, float(t->scale), QT * 8);
                PipeBarrier<PIPE_V>();
                if (hasMask) {
                    Gather(mask, packed, offsets, 0, QT * 8);
                    PipeBarrier<PIPE_V>();
                    Add(scores, scores, mask, QT * 8);
                    PipeBarrier<PIPE_V>();
                    Maxs(scores, scores, -3.402823466e38f, QT * 8);
                    PipeBarrier<PIPE_V>();
                }
                if (causal) {
                    uint64_t keep = 0;
                    for (uint32_t r = 0; r < QT; ++r) {
                        uint32_t valid = causal ? start + r + 1 : s;
                        if (valid > s)
                            valid = s;
                        keep |= ((uint64_t(1) << valid) - 1) << (r * 8);
                    }
                    uint64_t invalid[2] = {((uint64_t(1) << (QT * 8)) - 1) & ~keep, 0};
                    Duplicate(scores, -3.402823466e38f, invalid, 1, 1, 8);
                    PipeBarrier<PIPE_V>();
                }
                if (s < 8) {
                    uint64_t padBits = 0;
                    for (uint32_t r = 0; r < QT; ++r)
                        padBits |= (uint64_t(255) ^ ((uint64_t(1) << s) - 1)) << (r * 8);
                    uint64_t bits[2] = {padBits, 0};
                    Duplicate(scores, -__builtin_inff(), bits, 1, 1, 8);
                    PipeBarrier<PIPE_V>();
                }
                BlockReduceMax(sums, scores, 1, QT * 8, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                Brcb(br, sums, 1, {1, 8});
                PipeBarrier<PIPE_V>();
                Sub(scores, scores, br, QT * 8);
                PipeBarrier<PIPE_V>();
                Exp(scores, scores, QT * 8);
                PipeBarrier<PIPE_V>();
                BlockReduceSum(sums, scores, 1, QT * 8, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                Brcb(br, sums, 1, {1, 8});
                PipeBarrier<PIPE_V>();
                Div(scores, scores, br, QT * 8);
                PipeBarrier<PIPE_V>();
                Brcb(br, scores, QT, {1, 8});
                PipeBarrier<PIPE_V>();
#pragma unroll
                for (uint32_t r = 0; r < QT; ++r)
                    Mul(prod[r * 8 * D], v, br[r * 64], uint64_t(D), 8, {1, 1, 0, 4, 4, 1});
                PipeBarrier<PIPE_V>();
                Add(prod, prod, prod[4 * D], uint64_t(64), QT, {1, 1, 1, 32, 32, 32});
                Add(prod[64], prod[64], prod[4 * D + 64], uint64_t(64), QT, {1, 1, 1, 32, 32, 32});
                PipeBarrier<PIPE_V>();
                Add(prod, prod, prod[2 * D], uint64_t(64), QT, {1, 1, 1, 32, 32, 32});
                PipeBarrier<PIPE_V>();
                Add(q, prod, prod[D], uint64_t(D), QT, {1, 1, 1, 4, 32, 32});
                Sync<HardEvent::V_MTE3>();
                DataCopy(og[(h * s + start) * D], q, nr * D);
                if (task + cores < tasks) {
                    Sync<HardEvent::MTE3_V>();
                    Sync<HardEvent::MTE3_MTE2>();
                }
            }
        }
    };
}


namespace PairedAttention {
    using DirectAttention::Sync;
    using DirectAttention::LoadA;
    using DirectAttention::LoadB;
    template <uint32_t D = 0, int32_t Mask = -1, int32_t Causal = -1> class Kernel {
      public:
        __aicore__ inline void Run(GM_ADDR qq, GM_ADDR kk, GM_ADDR vv, GM_ADDR mm, GM_ADDR oo,
                                   GM_ADDR workspace, GM_ADDR tiling) {
            auto t = (__gm__ FlashAttentionTilingData *)tiling;
            bool hasMask = Mask >= 0 ? bool(Mask) : bool(t->hasMask);
            bool causal = Causal >= 0 ? bool(Causal) : bool(t->causal);
            constexpr uint32_t s = 128;
            constexpr uint32_t m = 128;
            uint32_t d = D ? D : t->dim;
            uint32_t cores = t->cores;
            uint32_t heads = t->heads;
            uint32_t total = t->batches * heads;
            uint32_t tasks = (total + 1) / 2;
            uint32_t bid = GetBlockIdx();
            if ASCEND_IS_AIV {
                bid /= 2;
            }
            GlobalTensor<float> q, k, v;
            GlobalTensor<float> mask, out, ws;
            q.SetGlobalBuffer((__gm__ float *)qq);
            k.SetGlobalBuffer((__gm__ float *)kk);
            v.SetGlobalBuffer((__gm__ float *)vv);
            mask.SetGlobalBuffer((__gm__ float *)mm);
            out.SetGlobalBuffer((__gm__ float *)oo);
            ws.SetGlobalBuffer(
                (__gm__ float *)((reinterpret_cast<uint64_t>(workspace) + 511) & ~uint64_t(511)) +
                bid * 32768);
            InitSocState();
            if ASCEND_IS_AIC {
                SetHF32Mode(false);
                SetMMRowMajor();
                LocalTensor<float> al1(TPosition::A1, 0, 32768);
                LocalTensor<float> bl1(TPosition::B1, 131072, 32768);
                LocalTensor<float> vl1(TPosition::B1, 262144, 32768);
                LocalTensor<float> a(TPosition::A2, 0, 16384);
                LocalTensor<float> b(TPosition::B2, 0, 16384);
                LocalTensor<float> c(TPosition::CO1, 0, 32768);
                Nd2NzParams pa;
                pa.ndNum = 1;
                pa.nValue = s;
                pa.dValue = d;
                pa.srcDValue = d;
                pa.dstNzC0Stride = s;
                pa.dstNzNStride = 1;
                Nd2NzParams pq = pa;
                pq.ndNum = s / 16;
                pq.nValue = 16;
                pq.srcNdMatrixStride = 16 * d;
                pq.dstNzC0Stride = 16;
                pq.dstNzMatrixStride = 16 * d;
                Nd2NzParams pp = pq;
                pp.dValue = s;
                pp.srcDValue = s;
                pp.srcNdMatrixStride = 16 * s;
                pp.dstNzMatrixStride = 16 * s;
                Nd2NzParams pv;
                pv.ndNum = s / 16;
                pv.nValue = 16;
                pv.dValue = d;
                pv.srcDValue = d;
                pv.srcNdMatrixStride = 16 * d;
                pv.dstNzC0Stride = 16;
                pv.dstNzNStride = 1;
                pv.dstNzMatrixStride = 16 * d;
                LoadData2DParams lb;
                lb.repeatTimes = s * d / 128;
                lb.srcStride = 1;
                lb.dstGap = 0;
                MmadParams mp;
                mp.m = s;
                mp.n = s;
                mp.k = d;
                mp.cmatrixInitVal = true;
                mp.unitFlag = 3;
                FixpipeParamsV220 fp;
                fp.nSize = s;
                fp.mSize = s;
                fp.srcStride = s;
                fp.dstStride = s;
                fp.ndNum = 1;
                fp.unitFlag = 3;
                LoadData2DParams lq;
                lq.repeatTimes = s * d / 128;
                lq.srcStride = 1;
                LoadData2DParams lp;
                lp.repeatTimes = s * s / 128;
                lp.srcStride = 1;
                for (uint32_t task = bid; task < tasks; task += cores) {
                    uint32_t h = task * 2;
                    uint32_t n = total - h >= 2 ? 2 : 1;
                    DataCopy(al1, q[h * s * d], pq);
                    DataCopy(bl1, k[h * s * d], pa);
                    Sync<HardEvent::MTE2_MTE1>();
                    if (n > 1) {
                        DataCopy(al1[16384], q[(h + 1) * s * d], pq);
                        DataCopy(bl1[16384], k[(h + 1) * s * d], pa);
                    }
                    if constexpr (D == 64) {
                        for (uint32_t j = 0; j < n; ++j) {
                            if (j)
                                Sync<HardEvent::MTE2_MTE1>();
                            LoadData(a[j * 8192], al1[j * 16384], lq);
                            LoadData(b[j * 8192], bl1[j * 16384], lb);
                            Sync<HardEvent::MTE1_M>();
                            mp.n = s;
                            mp.k = d;
                            Mmad(c[j * 16384], a[j * 8192], b[j * 8192], mp);
                            fp.nSize = s;
                            fp.dstStride = s;
                            Fixpipe<float, float, CFG_ROW_MAJOR>(ws[j * 16384], c[j * 16384], fp);
                            CrossCoreSetFlag<2, PIPE_FIX>(j * 2);
                            if (j + 1 == n)
                                for (uint32_t k = 0; k < n; ++k)
                                    DataCopy(vl1[k * 16384], v[(h + k) * s * d], pv);
                        }
                        Sync<HardEvent::M_MTE1>();
                    } else {
                        for (uint32_t j = 0; j < n; ++j) {
                            if (j)
                                Sync<HardEvent::MTE2_MTE1>();
                            LoadData(a, al1[j * 16384], lq);
                            LoadData(b, bl1[j * 16384], lb);
                            Sync<HardEvent::MTE1_M>();
                            mp.n = s;
                            mp.k = d;
                            Mmad(c[j * 16384], a, b, mp);
                            fp.nSize = s;
                            fp.dstStride = s;
                            Fixpipe<float, float, CFG_ROW_MAJOR>(ws[j * 16384], c[j * 16384], fp);
                            CrossCoreSetFlag<2, PIPE_FIX>(j * 2);
                            Sync<HardEvent::M_MTE1>();
                            if (j + 1 == n)
                                for (uint32_t k = 0; k < n; ++k)
                                    DataCopy(vl1[k * 16384], v[(h + k) * s * d], pv);
                        }
                    }
                    Sync<HardEvent::MTE2_MTE1>();
                    LoadB(b, vl1, s, d);
                    for (uint32_t j = 0; j < n; ++j) {
                        CrossCoreWaitFlag(j * 2 + 1);
                        DataCopy(al1[j * 16384], ws[j * 16384], pp);
                        if (j)
                            LoadB(b, vl1[j * 16384], s, d);
                        Sync<HardEvent::MTE2_MTE1>();
                        LoadData(a, al1[j * 16384], lp);
                        Sync<HardEvent::MTE1_M>();
                        Sync<HardEvent::FIX_M>();
                        mp.n = d;
                        mp.k = s;
                        Mmad(c[j * 16384], a, b, mp);
                        fp.nSize = d;
                        fp.dstStride = d;
                        Fixpipe<float, float, CFG_ROW_MAJOR>(out[(h + j) * s * d], c[j * 16384], fp);
                        Sync<HardEvent::M_MTE1>();
                    }
                    Sync<HardEvent::FIX_M>();
                    Sync<HardEvent::MTE1_MTE2>();
                }
            } else {
                constexpr uint32_t m = 64;
                uint32_t sub = GetSubBlockIdx();
                LocalTensor<float> scores(TPosition::VECCALC, 0, 16384);
                LocalTensor<float> tmp(TPosition::VECCALC, 99328, 4608);
                LocalTensor<float> sum(TPosition::VECCALC, 131072, 256);
                LocalTensor<float> br(TPosition::VECCALC, 132096, 1024);
                LocalTensor<float> maskCache(TPosition::VECCALC, 65792, 8192);
                LocalTensor<float> scaleLocal(TPosition::VECCALC, 139328, 8);
                uint32_t cachedBatch = ~uint32_t(0);
                if (hasMask) {
                    Duplicate(scaleLocal, float(t->scale), 8);
                    PipeBarrier<PIPE_V>();
                }
                for (uint32_t task = bid; task < tasks; task += cores) {
                    uint32_t count = total - task * 2 >= 2 ? 2 : 1;
                    uint32_t first = task * 2;
                    if (hasMask && cachedBatch != first / heads) {
                        DataCopy(maskCache, mask[(first / heads) * s * s + sub * m * s], m * s);
                        cachedBatch = first / heads;
                    }
                    CrossCoreWaitFlag(0);
                    DataCopy(scores, ws[sub * m * s], m * s);
                    SetFlag<HardEvent::MTE2_V>(2);
                    for (uint32_t job = 0; job < count; ++job) {
                        uint32_t h = task * 2 + job;
                        if (job && hasMask && cachedBatch != h / heads) {
                            Sync<HardEvent::V_MTE2>();
                            DataCopy(maskCache, mask[(h / heads) * s * s + sub * m * s], m * s);
                            cachedBatch = h / heads;
                            Sync<HardEvent::MTE2_V>();
                        }
                        WaitFlag<HardEvent::MTE2_V>(event_t(2 + job));
                        auto x = scores[job * 8192];
                        SetMaskNorm();
                        ResetMask();
                        if (hasMask) {
                            FusedMulAdd<float, false>(x, scaleLocal, maskCache, uint64_t(64),
                                                      uint8_t(m * s / 64), {1, 0, 1, 8, 0, 8});
                            PipeBarrier<PIPE_V>();
                            Maxs<float, false>(x, x, -3.402823466e38f, uint64_t(64), uint8_t(m * s / 64),
                                               {1, 1, 8, 8});
                            PipeBarrier<PIPE_V>();
                        } else {
                            Muls<float, false>(x, x, float(t->scale), uint64_t(64), uint8_t(m * s / 64),
                                               {1, 1, 8, 8});
                            PipeBarrier<PIPE_V>();
                        }
                        if (causal) {
                            for (uint32_t r = 0; r < m; ++r) {
                                uint32_t valid = sub * m + r + 1;
                                for (uint32_t col = 0; col < s; col += 64) {
                                    uint32_t keep = valid > col ? valid - col : 0;
                                    if (keep < 64) {
                                        uint64_t bits[2] = {~uint64_t(0) << keep, 0};
                                        Duplicate(x[r * s + col], -3.402823466e38f, bits, 1, 1, 8);
                                    }
                                }
                            }
                            PipeBarrier<PIPE_V>();
                        }
                        ResetMask();
                        Max<float, false>(tmp, x, x[64], uint64_t(64), uint8_t(m), {1, 1, 1, 8, 16, 16});
                        PipeBarrier<PIPE_V>();
                        BlockReduceMax<float, false>(tmp[4096], tmp, uint8_t(m), uint64_t(64), 1, 1, 8);
                        PipeBarrier<PIPE_V>();
                        BlockReduceMax<float, false>(sum, tmp[4096], uint8_t(m / 8), uint64_t(64), 1, 1, 8);
                        PipeBarrier<PIPE_V>();
                        Brcb(br, sum, m / 8, {1, 8});
                        PipeBarrier<PIPE_V>();
                        for (uint32_t col = 0; col < s; col += 64)
                            Sub<float, false>(x[col], x[col], br, uint64_t(64), uint8_t(m),
                                              {1, 1, 0, 16, 16, 1});
                        PipeBarrier<PIPE_V>();
                        Exp<float, false>(x, x, uint64_t(64), uint8_t(m * s / 64), {1, 1, 8, 8});
                        PipeBarrier<PIPE_V>();
                        Add<float, false>(tmp, x, x[64], uint64_t(64), uint8_t(m), {1, 1, 1, 8, 16, 16});
                        PipeBarrier<PIPE_V>();
                        BlockReduceSum<float, false>(tmp[4096], tmp, uint8_t(m), uint64_t(64), 1, 1, 8);
                        PipeBarrier<PIPE_V>();
                        BlockReduceSum<float, false>(sum, tmp[4096], uint8_t(m / 8), uint64_t(64), 1, 1, 8);
                        Duplicate<float, false>(sum[128], 1.0f, uint64_t(64), 1, 1, 8);
                        PipeBarrier<PIPE_V>();
                        Div<float, false>(sum, sum[128], sum, uint64_t(64), 1, {1, 1, 1, 8, 8, 8});
                        PipeBarrier<PIPE_V>();
                        Brcb(br, sum, m / 8, {1, 8});
                        PipeBarrier<PIPE_V>();
                        for (uint32_t col = 0; col < s; col += 64)
                            Mul<float, false>(x[col], x[col], br, uint64_t(64), uint8_t(m),
                                              {1, 1, 0, 16, 16, 1});
                        if (job + 1 < count) {
                            CrossCoreWaitFlag((job + 1) * 2);
                            DataCopy(scores[(job + 1) * 8192], ws[(job + 1) * 16384 + sub * m * s], m * s);
                            SetFlag<HardEvent::MTE2_V>(event_t(3 + job));
                        }
                        Sync<HardEvent::V_MTE3>();
                        DataCopy(ws[job * 16384 + sub * m * s], x, m * s);
                        CrossCoreSetFlag<2, PIPE_MTE3>(job * 2 + 1);
                    }
                    Sync<HardEvent::MTE3_V>();
                    Sync<HardEvent::MTE3_MTE2>();
                }
            }
        }
    };
}

#include "kernel_operator.h"

using namespace AscendC;
namespace DirectPaddedAttention {
    template <HardEvent E> __aicore__ inline void Sync() {
        SetFlag<E>(0);
        WaitFlag<E>(0);
    }

    __aicore__ inline void LoadA(LocalTensor<float> dst, LocalTensor<float> src, uint32_t m, uint32_t k) {
        LoadData2DParams x;
        x.repeatTimes = m / 16;
        x.srcStride = 1;
        x.dstGap = k / 8 - 1;
        x.ifTranspose = false;
        for (uint32_t j = 0; j < k / 8; ++j)
            LoadData(dst[j * 128], src[j * m * 8], x);
    }

    __aicore__ inline void LoadB(LocalTensor<float> dst, LocalTensor<float> src, uint32_t k, uint32_t n) {
        LoadData2dTransposeParams x;
        x.repeatTimes = n / 16;
        x.srcStride = 1;
        x.dstGap = 0;
        x.dstFracGap = n / 16 - 1;
        for (uint32_t i = 0; i < k / 16; ++i)
            LoadDataWithTranspose(dst[i * n * 16], src[i * n * 16], x);
    }

    class Kernel {
      public:
        __aicore__ inline void Run(GM_ADDR qq, GM_ADDR kk, GM_ADDR vv, GM_ADDR mm, GM_ADDR oo,
                                   GM_ADDR workspace, GM_ADDR tiling) {
            auto t = (__gm__ FlashAttentionTilingData *)tiling;
            uint32_t length = t->length;
            uint32_t dim = t->dim;
            uint32_t s = 128;
            uint32_t d = (dim + 15) / 16 * 16;
            uint32_t m = s;
            uint32_t tiles = 1;
            uint32_t cores = t->cores;
            uint32_t heads = t->heads;
            uint32_t tasks = t->batches * heads;
            GlobalTensor<float> q, k, v;
            GlobalTensor<float> mask, ws;
            GlobalTensor<half> qi, ki, vi;
            GlobalTensor<half> out, qh, kh;
            uint32_t bid = GetBlockIdx();
            if ASCEND_IS_AIV {
                bid /= 2;
            }
            auto ptr = (__gm__ float *)workspace + bid * 81920;
            qh.SetGlobalBuffer((__gm__ half *)(ptr + 32768));
            kh.SetGlobalBuffer((__gm__ half *)(ptr + 49152));
            ws.SetGlobalBuffer(ptr);
            q.SetGlobalBuffer(ptr + 32768);
            k.SetGlobalBuffer(ptr + 49152);
            v.SetGlobalBuffer(ptr + 65536);
            qi.SetGlobalBuffer((__gm__ half *)qq);
            ki.SetGlobalBuffer((__gm__ half *)kk);
            vi.SetGlobalBuffer((__gm__ half *)vv);
            out.SetGlobalBuffer((__gm__ half *)oo);
            InitSocState();
            if ASCEND_IS_AIC {
                SetHF32Mode(false);
                LocalTensor<float> al1(TPosition::A1, 0, 16384);
                LocalTensor<float> bl1(TPosition::B1, 65536, 16384);
                LocalTensor<float> vl1(TPosition::B1, 131072, 16384);
                LocalTensor<float> a(TPosition::A2, 0, 16384);
                LocalTensor<float> b(TPosition::B2, 0, 16384);
                LocalTensor<float> c(TPosition::CO1, 0, 32768);
                for (uint32_t task = bid; task < tasks; task += cores) {
                    uint32_t h = task / tiles;
                    uint32_t start = task % tiles * m;
                    CrossCoreWaitFlag(2);
                    auto ah = al1.ReinterpretCast<half>();
                    auto bh = bl1.ReinterpretCast<half>();
                    auto a2h = a.ReinterpretCast<half>();
                    auto b2h = b.ReinterpretCast<half>();
                    InitConstValueParams<half> z;
                    z.repeatTimes = 1;
                    z.blockNum = m * d / 16;
                    z.initValue = half(0);
                    InitConstValue(ah, z);
                    InitConstValue(bh, z);
                    PipeBarrier<PIPE_MTE2>();
                    Nd2NzParams pa;
                    pa.ndNum = 1;
                    pa.nValue = s;
                    pa.dValue = d;
                    pa.srcDValue = d;
                    pa.dstNzC0Stride = m;
                    pa.dstNzNStride = 1;
                    DataCopy(ah, qh, pa);
                    DataCopy(bh, kh, pa);
                    Sync<HardEvent::MTE2_MTE1>();
                    LoadData2DParams la;
                    la.repeatTimes = m / 16;
                    la.srcStride = 1;
                    la.dstGap = d / 16 - 1;
                    for (uint32_t j = 0; j < d / 16; ++j)
                        LoadData(a2h[j * 256], ah[j * m * 16], la);
                    LoadData2DParams lb;
                    lb.repeatTimes = s * d / 256;
                    lb.srcStride = 1;
                    LoadData(b2h, bh, lb);
                    Sync<HardEvent::MTE1_M>();
                    MmadParams mp;
                    mp.m = m;
                    mp.n = s;
                    mp.k = d;
                    mp.cmatrixInitVal = true;
                    Mmad(c, a2h, b2h, mp);
                    Sync<HardEvent::M_FIX>();
                    FixpipeParamsV220 fp;
                    fp.nSize = s;
                    fp.mSize = m;
                    fp.srcStride = m;
                    fp.dstStride = s;
                    fp.ndNum = 1;
                    Fixpipe<float, float, CFG_ROW_MAJOR>(ws, c, fp);
                    CrossCoreSetFlag<2, PIPE_FIX>(0);
                    CrossCoreWaitFlag(4);
                    Nd2NzParams pv;
                    pv.ndNum = s / 16;
                    pv.nValue = 16;
                    pv.dValue = d;
                    pv.srcDValue = d;
                    pv.srcNdMatrixStride = 16 * d;
                    pv.dstNzC0Stride = 16;
                    pv.dstNzNStride = 1;
                    pv.dstNzMatrixStride = 16 * d;
                    DataCopy(vl1, v, pv);
                    CrossCoreSetFlag<2, PIPE_MTE2>(3);
                    Sync<HardEvent::MTE2_MTE1>();
                    Sync<HardEvent::M_MTE1>();
                    LoadB(b, vl1, s, d);
                    CrossCoreWaitFlag(1);
                    pa.nValue = m;
                    pa.dValue = s;
                    pa.srcDValue = s;
                    DataCopy(al1, ws, pa);
                    Sync<HardEvent::MTE2_MTE1>();
                    LoadA(a, al1, m, s);
                    Sync<HardEvent::MTE1_M>();
                    Sync<HardEvent::FIX_M>();
                    mp.n = d;
                    mp.k = s;
                    Mmad(c, a, b, mp);
                    Sync<HardEvent::M_FIX>();
                    fp.nSize = dim;
                    fp.mSize = length;
                    fp.dstStride = dim;
                    fp.quantPre = QuantMode_t::F322F16;
                    Fixpipe<half, float, CFG_ROW_MAJOR>(out[h * length * dim], c, fp);
                    Sync<HardEvent::FIX_M>();
                    Sync<HardEvent::M_MTE1>();
                    Sync<HardEvent::MTE1_MTE2>();
                }
            } else {
                m /= 2;
                uint32_t rbase = GetSubBlockIdx() * m;
                uint32_t nr = length > rbase ? length - rbase : 0;
                if (nr > m)
                    nr = m;
                LocalTensor<float> x(TPosition::VECCALC, 0, 16384);
                LocalTensor<float> tmp(TPosition::VECCALC, 65536, 16384);
                LocalTensor<float> sum(TPosition::VECCALC, 131072, 256);
                LocalTensor<float> br(TPosition::VECCALC, 132096, 1024);
                LocalTensor<float> bias(TPosition::VECCALC, 98304, 8192);
                LocalTensor<half> raw(TPosition::VECCALC, 139264, 16384);
                for (uint32_t task = bid; task < tasks; task += cores) {
                    uint32_t h = task / tiles;
                    uint32_t start = task % tiles * m;
                    for (uint32_t pass = 0; pass < 2; ++pass) {
                        Duplicate(raw, half(0), m * d);
                        Sync<HardEvent::V_MTE2>();
                        auto input = pass == 0 ? qi : ki;
                        auto target = pass == 0 ? qh : kh;
                        DataCopyPad(raw, input[(h * length + rbase) * dim],
                                    DataCopyExtParams{uint16_t(nr), dim * 2, 0, 0, 0},
                                    DataCopyPadExtParams<half>{true, 0, uint8_t(d - dim), 0});
                        Sync<HardEvent::MTE2_MTE3>();
                        DataCopy(target[rbase * d], raw, m * d);
                        Sync<HardEvent::MTE3_V>();
                        Sync<HardEvent::MTE3_MTE2>();
                    }
                    CrossCoreSetFlag<2, PIPE_MTE3>(2);
                    if (task == bid) {
                        Duplicate(bias, 0.0f, m * s);
                        PipeBarrier<PIPE_V>();
                        for (uint32_t r = 0; r < m; ++r) {
                            uint32_t valid = t->causal ? start + rbase + r + 1 : length;
                            if (valid > length)
                                valid = length;
                            for (uint32_t col = 0; col < s; col += 64) {
                                uint32_t keep = valid > col ? valid - col : 0;
                                if (keep < 64) {
                                    uint64_t bits[2] = {~uint64_t(0) << keep, 0};
                                    Duplicate(bias[r * s + col], -3.402823466e38f, bits, 1, 1, 8);
                                }
                            }
                        }
                        PipeBarrier<PIPE_V>();
                    }

                    Duplicate(raw, half(0), m * d);
                    Sync<HardEvent::V_MTE2>();
                    DataCopyPad(raw, vi[(h * length + rbase) * dim],
                                DataCopyExtParams{uint16_t(nr), dim * 2, 0, 0, 0},
                                DataCopyPadExtParams<half>{true, 0, uint8_t(d - dim), 0});
                    Sync<HardEvent::MTE2_V>();
                    Cast(x, raw, RoundMode::CAST_NONE, m * d);
                    Sync<HardEvent::V_MTE3>();
                    DataCopy(v[rbase * d], x, m * d);
                    Sync<HardEvent::MTE3_V>();
                    Sync<HardEvent::MTE3_MTE2>();
                    CrossCoreSetFlag<2, PIPE_MTE3>(4);

                    CrossCoreWaitFlag(0);
                    DataCopy(x, ws[rbase * s], m * s);
                    Sync<HardEvent::MTE2_V>();
                    Muls(x, x, float(t->scale), m * s);
                    PipeBarrier<PIPE_V>();
                    Add(x, x, bias, m * s);
                    PipeBarrier<PIPE_V>();
                    if (s > 64) {
                        Max(tmp, x, x[64], uint64_t(64), m,
                            {1, 1, 1, uint8_t(s / 8), uint8_t(s / 8), uint8_t(s / 8)});
                        PipeBarrier<PIPE_V>();
                    }
                    WholeReduceMax(sum, s > 64 ? tmp : x, 64, m, 1, 1, s / 8, ReduceOrder::ORDER_ONLY_VALUE);
                    PipeBarrier<PIPE_V>();
                    Brcb(br, sum, (m + 7) / 8, {1, 8});
                    PipeBarrier<PIPE_V>();
                    for (uint32_t col = 0; col < s; col += 64)
                        Sub(x[col], x[col], br, uint64_t(64), m,
                            {1, 1, 0, uint8_t(s / 8), uint8_t(s / 8), 1});
                    PipeBarrier<PIPE_V>();
                    Exp(x, x, m * s);
                    PipeBarrier<PIPE_V>();
                    if (s > 64) {
                        Add(tmp, x, x[64], uint64_t(64), m,
                            {1, 1, 1, uint8_t(s / 8), uint8_t(s / 8), uint8_t(s / 8)});
                        PipeBarrier<PIPE_V>();
                    }
                    WholeReduceSum(sum, s > 64 ? tmp : x, 64, m, 1, 1, s / 8);
                    Duplicate(sum[128], 1.0f, m);
                    PipeBarrier<PIPE_V>();
                    Div(sum, sum[128], sum, m);
                    PipeBarrier<PIPE_V>();
                    Brcb(br, sum, (m + 7) / 8, {1, 8});
                    PipeBarrier<PIPE_V>();
                    for (uint32_t col = 0; col < s; col += 64)
                        Mul(x[col], x[col], br, uint64_t(64), m,
                            {1, 1, 0, uint8_t(s / 8), uint8_t(s / 8), 1});
                    Sync<HardEvent::V_MTE3>();
                    DataCopy(ws[rbase * s], x, m * s);
                    CrossCoreSetFlag<2, PIPE_MTE3>(1);
                    Sync<HardEvent::MTE3_V>();
                    Sync<HardEvent::MTE3_MTE2>();
                    CrossCoreWaitFlag(3);
                }
            }
        }
    };
}

#include "kernel_operator.h"

using namespace AscendC;
namespace GatheredPaddedAttention {
    template <HardEvent E> __aicore__ inline void Sync() {
        SetFlag<E>(0);
        WaitFlag<E>(0);
    }

    __aicore__ inline void Index(LocalTensor<float> dst, float first, uint32_t count) {
        for (uint32_t j = 0; j < 8 && j < count; ++j)
            dst.SetValue(j, first + float(int32_t(j)));
        Sync<HardEvent::S_V>();
        for (uint32_t r = 8; r < count; r *= 2) {
            Adds(dst[r], dst, float(int32_t(r)), count - r < r ? count - r : r);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void LoadA(LocalTensor<float> dst, LocalTensor<float> src, uint32_t m, uint32_t k) {
        LoadData2DParams x;
        x.repeatTimes = m / 16;
        x.srcStride = 1;
        x.dstGap = k / 8 - 1;
        x.ifTranspose = false;
        for (uint32_t j = 0; j < k / 8; ++j)
            LoadData(dst[j * 128], src[j * m * 8], x);
    }

    __aicore__ inline void LoadB(LocalTensor<float> dst, LocalTensor<float> src, uint32_t k, uint32_t n) {
        LoadData2dTransposeParams x;
        x.repeatTimes = n / 16;
        x.srcStride = 1;
        x.dstGap = 0;
        x.dstFracGap = n / 16 - 1;
        for (uint32_t i = 0; i < k / 16; ++i)
            LoadDataWithTranspose(dst[i * n * 16], src[i * n * 16], x);
    }

    template <uint32_t D = 0> class Kernel {
      public:
        __aicore__ inline void Run(GM_ADDR qq, GM_ADDR kk, GM_ADDR vv, GM_ADDR mm, GM_ADDR oo,
                                   GM_ADDR workspace, GM_ADDR tiling) {
            ICachePreLoad(5);
            auto t = (__gm__ FlashAttentionTilingData *)tiling;
            uint32_t length = t->length;
            uint32_t dim = D ? D : t->dim;
            uint32_t s = 128;
            uint32_t d = (dim + 15) / 16 * 16;
            uint32_t m = s;
            uint32_t tiles = 1;
            uint32_t cores = t->cores;
            uint32_t heads = t->heads;
            uint32_t tasks = t->batches * heads;
            uint32_t full = tasks / cores * cores;
            uint32_t tailTiles = (length + 31) / 32;
            tasks = full + (tasks - full) * tailTiles;
            GlobalTensor<float> q, k, v;
            GlobalTensor<float> mask, ws;
            GlobalTensor<half> qi, ki, vi;
            GlobalTensor<half> out, qh, kh;
            uint32_t bid = GetBlockIdx();
            if ASCEND_IS_AIV {
                bid /= 2;
            }
            auto ptr = (__gm__ float *)((reinterpret_cast<uint64_t>(workspace) + 511) & ~uint64_t(511)) +
                       bid * 81920;
            qh.SetGlobalBuffer((__gm__ half *)(ptr + 32768));
            kh.SetGlobalBuffer((__gm__ half *)(ptr + 49152));
            ws.SetGlobalBuffer(ptr);
            q.SetGlobalBuffer(ptr + 32768);
            k.SetGlobalBuffer(ptr + 49152);
            v.SetGlobalBuffer(ptr + 65536);
            qi.SetGlobalBuffer((__gm__ half *)qq);
            ki.SetGlobalBuffer((__gm__ half *)kk);
            vi.SetGlobalBuffer((__gm__ half *)vv);
            out.SetGlobalBuffer((__gm__ half *)oo);
            InitSocState();
            if ASCEND_IS_AIC {
                SetHF32Mode(false);
                SetMMRowMajor();
                LocalTensor<float> al1(TPosition::A1, 0, 16384);
                LocalTensor<float> bl1(TPosition::B1, 65536, 16384);
                LocalTensor<float> vl1(TPosition::B1, 131072, 16384);
                LocalTensor<float> a(TPosition::A2, 0, 16384);
                LocalTensor<float> b(TPosition::B2, 0, 16384);
                LocalTensor<float> c(TPosition::CO1, 0, 32768);
                for (uint32_t task = bid; task < tasks; task += cores) {
                    uint32_t h = task < full ? task : full + (task - full) / tailTiles;
                    uint32_t start = task < full ? 0 : (task - full) % tailTiles * 32;
                    m = task < full ? 128 : 32;
                    CrossCoreWaitFlag(2);
                    auto ah = al1.ReinterpretCast<half>();
                    auto bh = bl1.ReinterpretCast<half>();
                    auto a2h = a.ReinterpretCast<half>();
                    auto b2h = b.ReinterpretCast<half>();
                    Nd2NzParams pa;
                    pa.ndNum = 1;
                    pa.nValue = m;
                    pa.dValue = d;
                    pa.srcDValue = d;
                    pa.dstNzC0Stride = m;
                    pa.dstNzNStride = 1;
                    DataCopy(ah, qh, pa);
                    auto pk = pa;
                    pk.nValue = s;
                    pk.dstNzC0Stride = s;
                    DataCopy(bh, kh, pk);
                    Sync<HardEvent::MTE2_MTE1>();
                    LoadData2DParams la;
                    la.repeatTimes = m / 16;
                    la.srcStride = 1;
                    la.dstGap = d / 16 - 1;
                    for (uint32_t j = 0; j < d / 16; ++j)
                        LoadData(a2h[j * 256], ah[j * m * 16], la);
                    LoadData2DParams lb;
                    lb.repeatTimes = s * d / 256;
                    lb.srcStride = 1;
                    LoadData(b2h, bh, lb);
                    Sync<HardEvent::MTE1_M>();
                    MmadParams mp;
                    mp.m = m;
                    mp.n = s;
                    mp.k = d;
                    mp.cmatrixInitVal = true;
                    mp.unitFlag = 3;
                    Mmad(c, a2h, b2h, mp);
                    FixpipeParamsV220 fp;
                    fp.nSize = s;
                    fp.mSize = m;
                    fp.srcStride = m;
                    fp.dstStride = s;
                    fp.ndNum = 1;
                    fp.unitFlag = 3;
                    Fixpipe<float, float, CFG_ROW_MAJOR>(ws, c, fp);
                    CrossCoreSetFlag<2, PIPE_FIX>(0);
                    CrossCoreWaitFlag(4);
                    Nd2NzParams pv;
                    pv.ndNum = s / 16;
                    pv.nValue = 16;
                    pv.dValue = d;
                    pv.srcDValue = d;
                    pv.srcNdMatrixStride = 16 * d;
                    pv.dstNzC0Stride = 16;
                    pv.dstNzNStride = 1;
                    pv.dstNzMatrixStride = 16 * d;
                    uint32_t voffset = d <= 80 ? s * d / 2 : 0;
                    DataCopy(vl1, v, s * d);
                    CrossCoreSetFlag<2, PIPE_MTE2>(3);
                    Sync<HardEvent::MTE2_MTE1>();
                    if (!voffset)
                        Sync<HardEvent::M_MTE1>();
                    LoadB(b[voffset], vl1, s, d);
                    CrossCoreWaitFlag(1);
                    pa.nValue = m;
                    pa.dValue = s;
                    pa.srcDValue = s;
                    DataCopy(al1, ws, pa);
                    Sync<HardEvent::MTE2_MTE1>();
                    LoadA(a, al1, m, s);
                    Sync<HardEvent::MTE1_M>();
                    uint32_t actual = length - start < m ? length - start : m;
                    mp.m = (actual + 15) / 16 * 16;
                    mp.n = d;
                    mp.k = s;
                    Mmad(c, a, b[voffset], mp);
                    fp.nSize = dim;
                    fp.mSize = actual;
                    fp.srcStride = mp.m;
                    fp.dstStride = dim;
                    fp.quantPre = QuantMode_t::F322F16;
                    Fixpipe<half, float, CFG_ROW_MAJOR>(out[(h * length + start) * dim], c, fp);
                    if (task + cores < tasks) {
                        Sync<HardEvent::FIX_M>();
                        Sync<HardEvent::M_MTE1>();
                        Sync<HardEvent::MTE1_MTE2>();
                    }
                }
            } else {
                m /= 2;
                uint32_t rbase = GetSubBlockIdx() * m;
                uint32_t nr = length > rbase ? length - rbase : 0;
                if (nr > m)
                    nr = m;
                LocalTensor<float> x(TPosition::VECCALC, 0, 16384);
                LocalTensor<float> tmp(TPosition::VECCALC, 65536, 16384);
                LocalTensor<float> sum(TPosition::VECCALC, D == 72 ? 131584 : 131072, 256);
                LocalTensor<float> br(TPosition::VECCALC, D == 72 ? 132608 : 132096, 1024);
                LocalTensor<float> bias(TPosition::VECCALC, D == 72 ? 98560 : 98304, 8192);
                LocalTensor<float> columns(TPosition::VECCALC, 136704, 128);
                LocalTensor<float> scaleVec(TPosition::VECCALC, 137216, 64);
                LocalTensor<half> raw(TPosition::VECCALC, 139264, 16384);
                LocalTensor<uint32_t> offsets(TPosition::VECCALC, 172032, 4096);
                LocalTensor<uint32_t> voff(TPosition::VECCALC, 32768, 4096);
                auto packed = x.ReinterpretCast<uint32_t>();
                uint32_t zeroWords = d > dim ? m * (d - dim) / 2 : 8;
                uint64_t padBits[2] = {0, 0};
                if (d > dim)
                    padBits[0] = ((uint64_t(1) << (d / 2 - dim / 2)) - 1) << (dim / 2);
                Index(tmp, float(int32_t(zeroWords)), d / 2);
                PipeBarrier<PIPE_V>();
                Muls(tmp, tmp, 4.0f, d / 2);
                PipeBarrier<PIPE_V>();
                Cast(offsets.ReinterpretCast<int32_t>(), tmp, RoundMode::CAST_RINT, d / 2);
                PipeBarrier<PIPE_V>();
                if (d > dim) {
                    Adds(offsets.ReinterpretCast<int32_t>(), offsets.ReinterpretCast<int32_t>(),
                         -int32_t(zeroWords * 4 + dim * 2), padBits, 1,
                         {1, 1, uint8_t(d / 16), uint8_t(d / 16)});
                    PipeBarrier<PIPE_V>();
                }
                for (uint32_t r = 1; r < m; r *= 2) {
                    Adds(offsets[r * d / 2].ReinterpretCast<int32_t>(), offsets.ReinterpretCast<int32_t>(),
                         int32_t(r * dim * 2), r * d / 2);
                    PipeBarrier<PIPE_V>();
                    if (d > dim) {
                        Adds(offsets[r * d / 2].ReinterpretCast<int32_t>(),
                             offsets[r * d / 2].ReinterpretCast<int32_t>(),
                             int32_t(r) * (int32_t(d - dim) * 2 - int32_t(dim) * 2), padBits, r,
                             {1, 1, uint8_t(d / 16), uint8_t(d / 16)});
                        PipeBarrier<PIPE_V>();
                    }
                }
                for (uint32_t task = bid; task < tasks; task += cores) {
                    uint32_t h = task < full ? task : full + (task - full) / tailTiles;
                    uint32_t start = task < full ? 0 : (task - full) % tailTiles * 32;
                    uint32_t qm = task < full ? 128 : 32;
                    uint32_t qrbase = GetSubBlockIdx() * (qm / 2);
                    uint32_t qnr = length > start + qrbase ? length - start - qrbase : 0;
                    if (qnr > qm / 2)
                        qnr = qm / 2;
                    for (uint32_t pass = 0; pass < 2; ++pass) {
                        uint32_t rows = pass == 0 ? qm / 2 : m;
                        uint32_t base = pass == 0 ? qrbase : rbase;
                        uint32_t valid = pass == 0 ? qnr : nr;
                        Duplicate(packed, uint32_t(0), zeroWords + rows * dim / 2);
                        Sync<HardEvent::V_MTE2>();
                        auto input = pass == 0 ? qi : ki;
                        auto target = pass == 0 ? qh : kh;
                        if (valid)
                            DataCopyPad(packed[zeroWords].ReinterpretCast<half>(),
                                        input[(h * length + base + (pass == 0 ? start : 0)) * dim],
                                        DataCopyExtParams{1, valid * dim * 2, 0, 0, 0},
                                        DataCopyPadExtParams<half>{false, 0, 0, 0});
                        Sync<HardEvent::MTE2_V>();
                        Gather(raw.ReinterpretCast<uint32_t>(), packed, offsets, 0, rows * d / 2);
                        Sync<HardEvent::V_MTE3>();
                        DataCopy(target[base * d], raw, rows * d);
                        Sync<HardEvent::MTE3_V>();
                        Sync<HardEvent::MTE3_MTE2>();
                    }
                    CrossCoreSetFlag<2, PIPE_MTE3>(2);
                    if (task == bid) {
                        for (uint32_t j = 0; j < 8; ++j)
                            voff.SetValue(j, zeroWords * 4 + (j / 4) * dim * 2 + (j % 4) * 4);
                        Sync<HardEvent::S_V>();
                        for (uint32_t r = 2; r < 16; r *= 2) {
                            Adds(voff[r * 4].ReinterpretCast<int32_t>(), voff.ReinterpretCast<int32_t>(),
                                 int32_t(r * dim * 2), r * 4);
                            PipeBarrier<PIPE_V>();
                        }
                        for (uint32_t col = 1; col < d / 8; ++col)
                            Adds(voff[col * 64].ReinterpretCast<int32_t>(), voff.ReinterpretCast<int32_t>(),
                                 int32_t(col * 16), 64);
                        PipeBarrier<PIPE_V>();
                        for (uint32_t r = 16; r < m; r *= 2) {
                            Adds(voff[r * d / 2].ReinterpretCast<int32_t>(), voff.ReinterpretCast<int32_t>(),
                                 int32_t(r * dim * 2), r * d / 2);
                            PipeBarrier<PIPE_V>();
                        }
                        if (d > dim) {
                            Index(tmp, 0.0f, (d - dim) * 8);
                            PipeBarrier<PIPE_V>();
                            Muls(tmp, tmp, 4.0f, (d - dim) * 8);
                            PipeBarrier<PIPE_V>();
                            Cast(sum.ReinterpretCast<int32_t>(), tmp, RoundMode::CAST_RINT, (d - dim) * 8);
                            PipeBarrier<PIPE_V>();
                            for (uint32_t r = 0; r < m; r += 16)
                                Adds(voff[r * d / 2 + dim / 8 * 64].ReinterpretCast<int32_t>(),
                                     sum.ReinterpretCast<int32_t>(), int32_t(r * (d - dim) * 2),
                                     (d - dim) * 8);
                            PipeBarrier<PIPE_V>();
                        }
                    }
                    Duplicate(packed, uint32_t(0), zeroWords + m * dim / 2);
                    Sync<HardEvent::V_MTE2>();
                    DataCopyPad(packed[zeroWords].ReinterpretCast<half>(), vi[(h * length + rbase) * dim],
                                DataCopyExtParams{1, nr * dim * 2, 0, 0, 0},
                                DataCopyPadExtParams<half>{false, 0, 0, 0});
                    Sync<HardEvent::MTE2_V>();
                    Gather(raw.ReinterpretCast<uint32_t>(), packed, voff, 0, m * d / 2);
                    PipeBarrier<PIPE_V>();
                    Cast(x, raw, RoundMode::CAST_NONE, m * d);
                    Sync<HardEvent::V_MTE3>();
                    DataCopy(v[rbase * d], x, m * d);
                    Sync<HardEvent::MTE3_V>();
                    Sync<HardEvent::MTE3_MTE2>();
                    CrossCoreSetFlag<2, PIPE_MTE3>(4);
                    if (task == bid || task >= full) {
                        if constexpr (D == 72) {
                            if (task == bid) {
                                Index(columns, 0.0f, s);
                                Duplicate(scaleVec, float(t->scale), 64);
                                PipeBarrier<PIPE_V>();
                            }
                            if (t->causal) {
                                Index(sum, float(int32_t(start + qrbase)), qm / 2);
                                PipeBarrier<PIPE_V>();
                                Mins(sum, sum, float(int32_t(length - 1)), qm / 2);
                            } else
                                Duplicate(sum, float(int32_t(length - 1)), qm / 2);
                            PipeBarrier<PIPE_V>();
                            Brcb(br, sum, (qm / 2 + 7) / 8, {1, 8});
                            PipeBarrier<PIPE_V>();
                            for (uint32_t col = 0; col < s; col += 64)
                                Sub(bias[col], br, columns[col], uint64_t(64), qm / 2,
                                    {1, 0, 1, uint8_t(s / 8), 1, 0});
                            PipeBarrier<PIPE_V>();
                            ShiftRight(bias.ReinterpretCast<int32_t>(), bias.ReinterpretCast<int32_t>(),
                                       int32_t(31), (qm / 2) * s);
                            PipeBarrier<PIPE_V>();
                            ShiftLeft(bias.ReinterpretCast<uint32_t>(), bias.ReinterpretCast<uint32_t>(),
                                      uint32_t(23), (qm / 2) * s);
                            PipeBarrier<PIPE_V>();
                        } else {
                            if (t->causal) {
                                Index(sum, float(int32_t(start + qrbase)), qm / 2);
                                PipeBarrier<PIPE_V>();
                                Mins(sum, sum, float(int32_t(length - 1)), qm / 2);
                            } else
                                Duplicate(sum, float(int32_t(length - 1)), qm / 2);
                            PipeBarrier<PIPE_V>();
                            Brcb(br, sum, (qm / 2 + 7) / 8, {1, 8});
                            Index(tmp, 0.0f, s);
                            PipeBarrier<PIPE_V>();
                            for (uint32_t col = 0; col < s; col += 64)
                                Sub(bias[col], tmp[col], br, uint64_t(64), qm / 2,
                                    {1, 1, 0, uint8_t(s / 8), 0, 1});
                            PipeBarrier<PIPE_V>();
                            Maxs(bias, bias, 0.0f, (qm / 2) * s);
                            PipeBarrier<PIPE_V>();
                            Mins(bias, bias, 1.0f, (qm / 2) * s);
                            PipeBarrier<PIPE_V>();
                            Muls(bias, bias, -3.402823466e38f, (qm / 2) * s);
                            PipeBarrier<PIPE_V>();
                        }
                    }

                    CrossCoreWaitFlag(0);
                    DataCopy(x, ws[qrbase * s], (qm / 2) * s);
                    Sync<HardEvent::MTE2_V>();
                    if constexpr (D == 72) {
                        FusedMulAdd(x, scaleVec, bias, uint64_t(64), uint8_t(qm), {1, 0, 1, 8, 0, 8});
                        PipeBarrier<PIPE_V>();
                    } else {
                        Muls(x, x, float(t->scale), (qm / 2) * s);
                        PipeBarrier<PIPE_V>();
                        Add(x, x, bias, (qm / 2) * s);
                        PipeBarrier<PIPE_V>();
                    }
                    if (s > 64) {
                        Max(tmp, x, x[64], uint64_t(64), qm / 2,
                            {1, 1, 1, uint8_t(s / 8), uint8_t(s / 8), uint8_t(s / 8)});
                        PipeBarrier<PIPE_V>();
                    }
                    BlockReduceMax(br, s > 64 ? tmp : x, qm / 2, 64, 1, 1, s / 8);
                    PipeBarrier<PIPE_V>();
                    BlockReduceMax(sum, br, qm / 16, 64, 1, 1, 8);
                    PipeBarrier<PIPE_V>();
                    Brcb(br, sum, (qm / 2 + 7) / 8, {1, 8});
                    PipeBarrier<PIPE_V>();
                    for (uint32_t col = 0; col < s; col += 64)
                        Sub(x[col], x[col], br, uint64_t(64), qm / 2,
                            {1, 1, 0, uint8_t(s / 8), uint8_t(s / 8), 1});
                    PipeBarrier<PIPE_V>();
                    Exp(x, x, (qm / 2) * s);
                    PipeBarrier<PIPE_V>();
                    if (s > 64) {
                        Add(tmp, x, x[64], uint64_t(64), qm / 2,
                            {1, 1, 1, uint8_t(s / 8), uint8_t(s / 8), uint8_t(s / 8)});
                        PipeBarrier<PIPE_V>();
                    }
                    BlockReduceSum(br, s > 64 ? tmp : x, qm / 2, 64, 1, 1, s / 8);
                    PipeBarrier<PIPE_V>();
                    BlockReduceSum(sum, br, qm / 16, 64, 1, 1, 8);
                    Duplicate(sum[128], 1.0f, qm / 2);
                    PipeBarrier<PIPE_V>();
                    Div(sum, sum[128], sum, qm / 2);
                    PipeBarrier<PIPE_V>();
                    Brcb(br, sum, (qm / 2 + 7) / 8, {1, 8});
                    PipeBarrier<PIPE_V>();
                    for (uint32_t col = 0; col < s; col += 64)
                        Mul(x[col], x[col], br, uint64_t(64), qm / 2,
                            {1, 1, 0, uint8_t(s / 8), uint8_t(s / 8), 1});
                    Sync<HardEvent::V_MTE3>();
                    DataCopy(ws[qrbase * s], x, (qm / 2) * s);
                    CrossCoreSetFlag<2, PIPE_MTE3>(1);
                    Sync<HardEvent::MTE3_V>();
                    Sync<HardEvent::MTE3_MTE2>();
                    CrossCoreWaitFlag(3);
                }
            }
        }
    };
}

#include "kernel_operator.h"

using namespace AscendC;
namespace BatchedShortAttention {
    constexpr uint32_t QueryTile = 2;
    template <uint32_t S = 0, bool SingleWave = false> class Kernel {
        GlobalTensor<half> qg, kg, vg, og;
        template <HardEvent E> __aicore__ inline void Sync() {
            SetFlag<E>(0);
            WaitFlag<E>(0);
        }

      public:
        __aicore__ inline void Run(GM_ADDR qq, GM_ADDR kk, GM_ADDR vv, GM_ADDR oo, GM_ADDR tiling) {
            ICachePreLoad(1);
            auto t = (__gm__ FlashAttentionTilingData *)tiling;
            uint32_t s = S ? S : t->length;
            uint32_t tiles = (s + QueryTile - 1) / QueryTile;
            uint32_t tasks = SingleWave ? GetBlockNum() : t->batches * t->heads * tiles;
            uint32_t cores = SingleWave ? GetBlockNum() : t->cores;
            float scale = SingleWave ? 0.25f : t->scale;
            qg.SetGlobalBuffer((__gm__ half *)qq);
            kg.SetGlobalBuffer((__gm__ half *)kk);
            vg.SetGlobalBuffer((__gm__ half *)vv);
            og.SetGlobalBuffer((__gm__ half *)oo);
            InitSocState();
            LocalTensor<uint8_t> storage(TPosition::VECCALC, 0, 65536);
            auto q = storage.ReinterpretCast<float>();
            auto k = q[QueryTile * 16];
            auto v = k[128];
            auto prod = v[128];
            auto scores = prod[QueryTile * 128];
            auto sum = scores[64];
            auto br = sum[8];
            auto raw = storage.ReinterpretCast<half>()[24576];
            for (uint32_t task = GetBlockIdx(); task < tasks; task += cores) {
                uint32_t head = task / tiles;
                uint32_t first = task % tiles * QueryTile;
                uint32_t nr = s - first;
                if (nr > QueryTile)
                    nr = QueryTile;
                if (s < 8 || nr < QueryTile) {
                    Duplicate(raw, half(0), QueryTile * 16 + 256);
                    Sync<HardEvent::V_MTE2>();
                }
                DataCopy(raw, qg[(head * s + first) * 16], nr * 16);
                DataCopy(raw[QueryTile * 16], kg[head * s * 16], s * 16);
                DataCopy(raw[QueryTile * 16 + 128], vg[head * s * 16], s * 16);
                Sync<HardEvent::MTE2_V>();
                Cast(q, raw, RoundMode::CAST_NONE, QueryTile * 16 + 256);
                Duplicate(sum, 0.0f, 8);
                if (s < 8)
                    Duplicate(prod, 0.0f, QueryTile * 128);
                PipeBarrier<PIPE_V>();
#pragma unroll
                for (uint32_t r = 0; r < QueryTile; ++r)
                    Mul(prod[r * 128], k, q[r * 16], uint64_t(16), s, {1, 1, 1, 2, 2, 0});
                PipeBarrier<PIPE_V>();
                WholeReduceSum(scores, prod, 16, QueryTile * 8, 1, 1, 2);
                PipeBarrier<PIPE_V>();
                Muls(scores, scores, scale, QueryTile * 8);
                PipeBarrier<PIPE_V>();
                uint64_t valid = uint64_t(0xff7f3f1f0f070301ULL) >> (first * 8);
                uint64_t active = QueryTile == 8 ? ~uint64_t(0) : (uint64_t(1) << (QueryTile * 8)) - 1;
                uint64_t invalid[2] = {active & ~valid, 0};
                if (invalid[0]) {
                    Duplicate(scores, -3.402823466e38f, invalid, 1, 1, 8);
                    PipeBarrier<PIPE_V>();
                }
                BlockReduceMax(sum, scores, 1, QueryTile * 8, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                Brcb(br, sum, 1, {1, 8});
                PipeBarrier<PIPE_V>();
                Sub(scores, scores, br, QueryTile * 8);
                PipeBarrier<PIPE_V>();
                Exp(scores, scores, QueryTile * 8);
                PipeBarrier<PIPE_V>();
                BlockReduceSum(sum, scores, 1, QueryTile * 8, 1, 1, 8);
                Brcb(br, scores, QueryTile, {1, 8});
                PipeBarrier<PIPE_V>();
#pragma unroll
                for (uint32_t r = 0; r < QueryTile; ++r)
                    Mul(prod[r * 128], v, br[r * 64], uint64_t(16), 8, {1, 1, 0, 2, 2, 1});
                Brcb(br[128], sum, 1, {1, 8});
                PipeBarrier<PIPE_V>();
                Add(prod, prod, prod[64], uint64_t(64), QueryTile, {1, 1, 1, 16, 16, 16});
                PipeBarrier<PIPE_V>();
                Add(prod, prod, prod[32], uint64_t(32), QueryTile, {1, 1, 1, 16, 16, 16});
                PipeBarrier<PIPE_V>();
                Add(prod, prod, prod[16], uint64_t(16), QueryTile, {1, 1, 1, 16, 16, 16});
                PipeBarrier<PIPE_V>();
                Div(prod, prod, br[128], uint64_t(16), QueryTile, {1, 1, 0, 16, 16, 1});
                PipeBarrier<PIPE_V>();
                Cast(raw, prod, RoundMode::CAST_RINT, uint64_t(16), QueryTile, {1, 1, 1, 16});
                Sync<HardEvent::V_MTE3>();
                DataCopy(og[(head * s + first) * 16], raw, nr * 16);
                if (task + cores < tasks) {
                    Sync<HardEvent::MTE3_V>();
                    Sync<HardEvent::MTE3_MTE2>();
                }
            }
        }
    };
}

#include "kernel_operator.h"

using namespace AscendC;
namespace TiledVectorAttention {
    class Kernel {
        template <HardEvent E> __aicore__ inline void Sync() {
            SetFlag<E>(0);
            WaitFlag<E>(0);
        }

      public:
        __aicore__ inline void Run(GM_ADDR qq, GM_ADDR kk, GM_ADDR vv, GM_ADDR oo, GM_ADDR tiling) {
            auto td = (__gm__ FlashAttentionTilingData *)tiling;
            uint32_t s = td->length;
            uint32_t d = td->dim;
            uint32_t heads = td->batches * td->heads;
            uint32_t cores = td->cores;
            uint32_t causal = td->causal;
            float scale = td->scale;
            uint32_t tile = (s + 4) / 5;
            uint32_t pad = 32;
            if (s > 32)
                pad = 64;
            GlobalTensor<half> qg, kg, vg, og;
            qg.SetGlobalBuffer((__gm__ half *)qq);
            kg.SetGlobalBuffer((__gm__ half *)kk);
            vg.SetGlobalBuffer((__gm__ half *)vv);
            og.SetGlobalBuffer((__gm__ half *)oo);
            InitSocState();
            LocalTensor<uint8_t> storage(TPosition::VECCALC, 0, 98304);
            auto q = storage.ReinterpretCast<float>();
            auto k = q[1024];
            auto v = k[4096];
            auto prod = v[4096];
            auto scores = prod[4096];
            auto br = scores[1024];
            auto sums = br[512];
            auto output = sums[64];
            auto raw = storage.ReinterpretCast<half>()[32768];
            for (uint32_t task = GetBlockIdx(); task < heads * 5; task += cores) {
                uint32_t h = task / 5;
                uint32_t start = task % 5 * tile;
                if (start >= s)
                    continue;
                uint32_t nr = s - start < tile ? s - start : tile;
                Duplicate(k, 0.0f, 8192);
                Sync<HardEvent::V_MTE2>();
                DataCopy(raw, qg[(h * s + start) * d], nr * d);
                DataCopy(raw[1024], kg[h * s * d], s * d);
                DataCopy(raw[5120], vg[h * s * d], s * d);
                Sync<HardEvent::MTE2_V>();
                Cast(q, raw, RoundMode::CAST_NONE, nr * d);
                Cast(k, raw[1024], RoundMode::CAST_NONE, s * d);
                Cast(v, raw[5120], RoundMode::CAST_NONE, s * d);
                Duplicate(sums, 0.0f, 64);
                Duplicate(scores, 0.0f, nr * pad);
                PipeBarrier<PIPE_V>();
                for (uint32_t r = 0; r < nr; ++r) {
                    uint32_t valid = causal ? start + r + 1 : s;
                    Mul(prod, k, q[r * d], uint64_t(d), valid, {1, 1, 1, uint8_t(d / 8), uint8_t(d / 8), 0});
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum(scores[r * pad], prod, d, valid, 1, 1, d / 8);
                    PipeBarrier<PIPE_V>();
                }
                Muls(scores, scores, scale, nr * pad);
                PipeBarrier<PIPE_V>();
                for (uint32_t r = 0; r < nr; ++r) {
                    uint32_t valid = causal ? start + r + 1 : s;
                    if (valid < pad) {
                        uint64_t m[2] = {(~uint64_t(0) << valid) &
                                             (pad == 64 ? ~uint64_t(0) : ((uint64_t(1) << pad) - 1)),
                                         0};
                        Duplicate(scores[r * pad], -3.402823466e38f, m, 1, 1, 8);
                    }
                }
                PipeBarrier<PIPE_V>();
                WholeReduceMax(sums, scores, pad, nr, 1, 1, pad / 8, ReduceOrder::ORDER_ONLY_VALUE);
                PipeBarrier<PIPE_V>();
                Brcb(br, sums, (nr + 7) / 8, {1, 8});
                PipeBarrier<PIPE_V>();
                Sub(scores, scores, br, uint64_t(pad), nr, {1, 1, 0, uint8_t(pad / 8), uint8_t(pad / 8), 1});
                PipeBarrier<PIPE_V>();
                Exp(scores, scores, nr * pad);
                PipeBarrier<PIPE_V>();
                WholeReduceSum(sums, scores, pad, nr, 1, 1, pad / 8);
                PipeBarrier<PIPE_V>();
                Brcb(br, sums, (nr + 7) / 8, {1, 8});
                PipeBarrier<PIPE_V>();
                Div(scores, scores, br, uint64_t(pad), nr, {1, 1, 0, uint8_t(pad / 8), uint8_t(pad / 8), 1});
                PipeBarrier<PIPE_V>();
                for (uint32_t r = 0; r < nr; ++r) {
                    uint32_t vp = 1;
                    uint32_t valid = causal ? start + r + 1 : s;
                    while (vp * 2 <= valid)
                        vp *= 2;
                    Brcb(br, scores[r * pad], (valid + 7) / 8, {1, 8});
                    PipeBarrier<PIPE_V>();
                    Mul(prod, v, br, uint64_t(d), valid, {1, 1, 0, uint8_t(d / 8), uint8_t(d / 8), 1});
                    PipeBarrier<PIPE_V>();
                    if (valid > vp) {
                        Add(prod, prod, prod[vp * d], (valid - vp) * d);
                        PipeBarrier<PIPE_V>();
                    }
                    for (uint32_t step = vp / 2; step > 1; step /= 2) {
                        Add(prod, prod, prod[step * d], step * d);
                        PipeBarrier<PIPE_V>();
                    }
                    if (vp > 1)
                        Add(output[r * d], prod, prod[d], d);
                    else
                        DataCopy(output[r * d], prod, d);
                    PipeBarrier<PIPE_V>();
                }
                Cast(raw, output, RoundMode::CAST_RINT, nr * d);
                Sync<HardEvent::V_MTE3>();
                DataCopy(og[(h * s + start) * d], raw, nr * d);
                Sync<HardEvent::MTE3_V>();
                Sync<HardEvent::MTE3_MTE2>();
            }
        }
    };
}


namespace SingleHeadAttention {
    using DirectAttention::Sync;
    using DirectAttention::LoadA;
    using DirectAttention::LoadB;
    class Kernel {
      public:
        __aicore__ inline void Run(GM_ADDR qq, GM_ADDR kk, GM_ADDR vv, GM_ADDR mm, GM_ADDR oo,
                                   GM_ADDR workspace, GM_ADDR tiling) {
            uint32_t h = GetBlockIdx();
            GlobalTensor<float> ws;
            ws.SetGlobalBuffer(
                (__gm__ float *)((reinterpret_cast<uint64_t>(workspace) + 511) & ~uint64_t(511)) + h * 4096);
            InitSocState();
            if ASCEND_IS_AIC {
                ICachePreLoad(1);
                GlobalTensor<float> q, k, v, out;
                q.SetGlobalBuffer((__gm__ float *)qq);
                k.SetGlobalBuffer((__gm__ float *)kk);
                v.SetGlobalBuffer((__gm__ float *)vv);
                out.SetGlobalBuffer((__gm__ float *)oo);
                LocalTensor<float> ql(TPosition::A1, 0, 8192);
                LocalTensor<float> kl(TPosition::B1, 16384, 4096);
                LocalTensor<float> vl(TPosition::B1, 32768, 4096);
                LocalTensor<float> a(TPosition::A2, 0, 16384);
                LocalTensor<float> b(TPosition::B2, 0, 16384);
                LocalTensor<float> c(TPosition::CO1, 0, 16384);
                Nd2NzParams p;
                p.ndNum = 1;
                p.nValue = 64;
                p.dValue = 64;
                p.srcDValue = 64;
                p.dstNzC0Stride = 64;
                p.dstNzNStride = 1;
                uint64_t qa = reinterpret_cast<uint64_t>(qq);
                uint64_t ka = reinterpret_cast<uint64_t>(kk);
                uint64_t span = ka - qa;
                if (ka >= qa && (span & 3) == 0 && span / 4 <= 65535) {
                    auto pk = p;
                    pk.ndNum = 2;
                    pk.srcNdMatrixStride = span / 4;
                    pk.dstNzMatrixStride = 4096;
                    DataCopy(ql, q[h * 4096], pk);
                } else {
                    DataCopy(ql, q[h * 4096], p);
                    DataCopy(kl, k[h * 4096], p);
                }
                SetHF32Mode(false);
                SetMMRowMajor();
                Sync<HardEvent::MTE2_MTE1>();
                auto pv = p;
                pv.ndNum = 4;
                pv.nValue = 16;
                pv.srcNdMatrixStride = 1024;
                pv.dstNzC0Stride = 16;
                pv.dstNzMatrixStride = 1024;
                DataCopy(vl, v[h * 4096], pv);
                LoadA(a, ql, 64, 64);
                LoadData2DParams ld;
                ld.repeatTimes = 32;
                ld.srcStride = 1;
                LoadData(b, kl, ld);
                Sync<HardEvent::MTE1_M>();
                MmadParams mp;
                mp.m = 64;
                mp.n = 64;
                mp.k = 64;
                mp.cmatrixInitVal = true;
                mp.unitFlag = 3;
                Mmad(c, a, b, mp);
                FixpipeParamsV220 fp;
                fp.mSize = 64;
                fp.nSize = 64;
                fp.srcStride = 64;
                fp.dstStride = 64;
                fp.ndNum = 1;
                fp.unitFlag = 3;
                Fixpipe<float, float, CFG_ROW_MAJOR>(ws, c, fp);
                CrossCoreSetFlag<2, PIPE_FIX>(0);
                Sync<HardEvent::MTE2_MTE1>();
                LoadB(b[8192], vl, 64, 64);
                CrossCoreWaitFlag(1);
                DataCopy(ql, ws, p);
                Sync<HardEvent::MTE2_MTE1>();
                LoadA(a, ql, 64, 64);
                Sync<HardEvent::MTE1_M>();
                Mmad(c, a, b[8192], mp);
                Fixpipe<float, float, CFG_ROW_MAJOR>(out[h * 4096], c, fp);
            } else {
                ICachePreLoad(1);
                auto t = (__gm__ FlashAttentionShortMeta *)tiling;
                GlobalTensor<float> mask;
                mask.SetGlobalBuffer((__gm__ float *)mm);
                LocalTensor<float> x(TPosition::VECCALC, 0, 4096);
                LocalTensor<float> tmp(TPosition::VECCALC, 65792, 4096);
                LocalTensor<float> sum(TPosition::VECCALC, 131072, 256);
                LocalTensor<float> br(TPosition::VECCALC, 133120, 1024);
                DataCopy(tmp, mask[(h / t->heads) * 4096], 4096);
                CrossCoreWaitFlag(0);
                DataCopy(x, ws, 4096);
                Sync<HardEvent::MTE2_V>();
                Axpy<float, float, false>(tmp, x, float(t->scale), uint64_t(MASK_PLACEHOLDER), 64,
                                          {1, 1, 8, 8});
                PipeBarrier<PIPE_V>();
                Maxs<float, false>(x, tmp, -3.402823466e38f, uint64_t(64), 64, {1, 1, 8, 8});
                PipeBarrier<PIPE_V>();
                BlockReduceMax<float, false>(br, x, 64, 64, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                BlockReduceMax<float, false>(sum, br, 8, 64, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                Brcb(br, sum, 8, {1, 8});
                PipeBarrier<PIPE_V>();
                Sub<float, false>(x, x, br, uint64_t(64), 64, {1, 1, 0, 8, 8, 1});
                PipeBarrier<PIPE_V>();
                Exp<float, false>(x, x, uint64_t(64), 64, {1, 1, 8, 8});
                PipeBarrier<PIPE_V>();
                BlockReduceSum<float, false>(br, x, 64, 64, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                BlockReduceSum<float, false>(sum, br, 8, 64, 1, 1, 8);
                Duplicate<float, false>(sum[128], 1.0f, uint64_t(64), 1, 1, 8);
                PipeBarrier<PIPE_V>();
                Div<float, false>(sum, sum[128], sum, uint64_t(64), 1, {1, 1, 1, 8, 8, 8});
                PipeBarrier<PIPE_V>();
                Brcb(br, sum, 8, {1, 8});
                PipeBarrier<PIPE_V>();
                Mul<float, false>(x, x, br, uint64_t(64), 64, {1, 1, 0, 8, 8, 1});
                Sync<HardEvent::V_MTE3>();
                DataCopy(ws, x, 4096);
                CrossCoreSetFlag<2, PIPE_MTE3>(1);
            }
        }
    };
}

#include "flash_attention_tiling_key.h"

template <uint32_t schMode>
__global__ __aicore__ void flash_attention(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR mask, GM_ADDR out,
                                           GM_ADDR workspace, GM_ADDR tiling) {
    if constexpr (schMode <= 1 || (schMode >= 6 && schMode <= 15 && schMode != 7 && schMode != 8 &&
                                   schMode != 9 && schMode != 10 && schMode != 12)) {
        if ASCEND_IS_AIC {
            if constexpr (schMode == 13) {
                auto params = (__gm__ FlashAttentionTilingData *)tiling;
                if (params->dim != 128)
                    CpuMm::clearWorkspace(GetSysWorkSpacePtr());
            } else
                CpuMm::clearWorkspace(GetSysWorkSpacePtr());
        }
    }
    if constexpr (schMode == 29) {
        SingleHeadAttention::Kernel kernel;
        kernel.Run(q, k, v, mask, out, GetUserWorkspace(workspace), tiling);
    } else if constexpr (schMode == 28) {
        DirectAttention::Kernel<false, 64, 64, 64, 1, 0> kernel;
        kernel.Run(q, k, v, mask, out, GetUserWorkspace(workspace), tiling);
    } else if constexpr (schMode == 27) {
        DirectAttention::Kernel<false, 64, 64, 64> kernel;
        kernel.Run(q, k, v, mask, out, GetUserWorkspace(workspace), tiling);
    } else if constexpr (schMode == 2) {
        ResidentAttention::Kernel<half> kernel;
        kernel.Run(q, k, v, mask, out, tiling);
    } else if constexpr (schMode == 3) {
        auto params = (__gm__ FlashAttentionTilingData *)tiling;
        if (params->dim == 32 && params->length <= 8) {
            if (params->length == 7) {
                if (params->hasMask && !params->causal) {
                    BatchedFloatAttention::Kernel<7, 1, 0> kernel;
                    kernel.Run(q, k, v, mask, out, tiling);
                } else {
                    BatchedFloatAttention::Kernel<7> kernel;
                    kernel.Run(q, k, v, mask, out, tiling);
                }
            } else {
                BatchedFloatAttention::Kernel<> kernel;
                kernel.Run(q, k, v, mask, out, tiling);
            }
        } else {
            ResidentAttention::Kernel<float> kernel;
            kernel.Run(q, k, v, mask, out, tiling);
        }
    } else if constexpr (schMode == 18) {
        CompactHalfAttention::Kernel<48, 64, true, true> kernel;
        kernel.Run(q, k, v, out, GetUserWorkspace(workspace), tiling);
    } else if constexpr (schMode == 6) {
        auto params = (__gm__ FlashAttentionTilingData *)tiling;
        if (params->length == 48 && params->dim == 64) {
            CompactHalfAttention::Kernel<48, 64> kernel;
            kernel.Run(q, k, v, out, GetUserWorkspace(workspace), tiling);
        } else {
            CompactHalfAttention::Kernel<> kernel;
            kernel.Run(q, k, v, out, GetUserWorkspace(workspace), tiling);
        }
    } else if constexpr (schMode == 4) {
        TiledVectorAttention::Kernel kernel;
        kernel.Run(q, k, v, out, tiling);
    } else if constexpr (schMode == 19) {
        BatchedShortAttention::Kernel<8, true> kernel;
        kernel.Run(q, k, v, out, tiling);
    } else if constexpr (schMode == 16) {
        BatchedShortAttention::Kernel<8> kernel;
        kernel.Run(q, k, v, out, tiling);
    } else if constexpr (schMode == 5) {
        auto params = (__gm__ FlashAttentionTilingData *)tiling;
        if (params->length == 8) {
            BatchedShortAttention::Kernel<8> kernel;
            kernel.Run(q, k, v, out, tiling);
        } else {
            BatchedShortAttention::Kernel<> kernel;
            kernel.Run(q, k, v, out, tiling);
        }
    } else if constexpr (schMode == 8) {
        auto params = (__gm__ FlashAttentionTilingData *)tiling;
        if (params->dim == 64) {
            DirectAttention::Kernel<true, 64, 64> kernel;
            kernel.Run(q, k, v, mask, out, GetUserWorkspace(workspace), tiling);
        } else {
            DirectAttention::Kernel<true> kernel;
            kernel.Run(q, k, v, mask, out, GetUserWorkspace(workspace), tiling);
        }
    } else if constexpr (schMode == 23) {
        PairedAttention::Kernel<64, 1, 0> kernel;
        kernel.Run(q, k, v, mask, out, GetUserWorkspace(workspace), tiling);
    } else if constexpr (schMode == 9) {
        auto params = (__gm__ FlashAttentionTilingData *)tiling;
        if (params->dim == 64) {
            PairedAttention::Kernel<64> kernel;
            kernel.Run(q, k, v, mask, out, GetUserWorkspace(workspace), tiling);
        } else {
            PairedAttention::Kernel<> kernel;
            kernel.Run(q, k, v, mask, out, GetUserWorkspace(workspace), tiling);
        }
    } else if constexpr (schMode == 24) {
        GatheredPaddedAttention::Kernel<72> kernel;
        kernel.Run(q, k, v, mask, out, GetUserWorkspace(workspace), tiling);
    } else if constexpr (schMode == 7) {
        auto params = (__gm__ FlashAttentionTilingData *)tiling;
        if (params->dim % 8 == 0) {
            GatheredPaddedAttention::Kernel<> kernel;
            kernel.Run(q, k, v, mask, out, GetUserWorkspace(workspace), tiling);
        } else {
            DirectPaddedAttention::Kernel kernel;
            kernel.Run(q, k, v, mask, out, GetUserWorkspace(workspace), tiling);
        }
    } else if constexpr (schMode == 22) {
        auto params = (__gm__ FlashAttentionTilingData *)tiling;
        if (params->length == 512) {
            PhasedFloatAttention::Kernel<512, 128> kernel;
            kernel.Run(q, k, v, mask, out, GetUserWorkspace(workspace), tiling);
        } else {
            PhasedFloatAttention::Kernel<256, 128> kernel;
            kernel.Run(q, k, v, mask, out, GetUserWorkspace(workspace), tiling);
        }
    } else if constexpr (schMode == 11) {
        auto params = (__gm__ FlashAttentionTilingData *)tiling;
        if (params->dim == 128 && params->length == 512) {
            PipelinedFloatAttention::Kernel<512, 128> kernel;
            kernel.Run(q, k, v, mask, out, GetUserWorkspace(workspace), tiling);
        } else if (params->dim == 128 && params->length == 384) {
            CausalFloatAttention::Kernel<384, 128> kernel;
            kernel.Run(q, k, v, mask, out, GetUserWorkspace(workspace), tiling);
        } else if (params->dim == 128) {
            PipelinedFloatAttention::Kernel<256, 128> kernel;
            kernel.Run(q, k, v, mask, out, GetUserWorkspace(workspace), tiling);
        } else {
            BlockedFloatAttention::Kernel<> kernel;
            kernel.Run(q, k, v, mask, out, GetUserWorkspace(workspace), tiling);
        }
    } else if constexpr (schMode == 10) {
        auto params = (__gm__ FlashAttentionTilingData *)tiling;
        if (params->length == 192 && params->dim == 72) {
            FullPaddedAttention::Kernel<192, 80> kernel;
            kernel.Run(q, k, v, out, GetUserWorkspace(workspace), tiling);
        } else if (params->length == 256 && params->dim == 64) {
            ResidentHalfAttention::Kernel<256, 64> kernel;
            kernel.Run(q, k, v, out, GetUserWorkspace(workspace), tiling);
        } else {
            ResidentHalfAttention::Kernel<> kernel;
            kernel.Run(q, k, v, out, GetUserWorkspace(workspace), tiling);
        }
    } else if constexpr (schMode == 12) {
        auto params = (__gm__ FlashAttentionTilingData *)tiling;
        if (params->dim == 64) {
            FullHalfAttention::Kernel<256, 64> kernel;
            kernel.Run(q, k, v, out, GetUserWorkspace(workspace), tiling);
        } else {
            FullHalfAttention::Kernel<256> kernel;
            kernel.Run(q, k, v, out, GetUserWorkspace(workspace), tiling);
        }
    } else if constexpr (schMode == 20) {
        ResidentLongAttention::Kernel<512, 128, true> kernel;
        kernel.Run(q, k, v, mask, out, GetUserWorkspace(workspace), tiling);
    } else if constexpr (schMode == 21) {
        LongHalfAttention::Kernel<768, 128, true> kernel;
        kernel.Run(q, k, v, mask, out, GetUserWorkspace(workspace), tiling);
    } else if constexpr (schMode == 13) {
        auto params = (__gm__ FlashAttentionTilingData *)tiling;
        if (params->length == 512) {
            if (params->dim == 128) {
                ResidentLongAttention::Kernel<512, 128> kernel;
                kernel.Run(q, k, v, mask, out, GetUserWorkspace(workspace), tiling);
            } else {
                LongMaskedAttention::Kernel<512, 256> kernel;
                kernel.Run(q, k, v, mask, out, GetUserWorkspace(workspace), tiling);
            }
        } else {
            if (params->dim == 128) {
                LongHalfAttention::Kernel<768, 128> kernel;
                kernel.Run(q, k, v, mask, out, GetUserWorkspace(workspace), tiling);
            } else {
                LongMaskedAttention::Kernel<768, 256> kernel;
                kernel.Run(q, k, v, mask, out, GetUserWorkspace(workspace), tiling);
            }
        }
    } else if constexpr (schMode == 15) {
        HeadPipelineHalfAttention::Kernel<half> kernel;
        kernel.Run(q, k, v, mask, out, GetUserWorkspace(workspace), tiling);
    } else if constexpr (schMode == 14) {
        auto params = (__gm__ FlashAttentionTilingData *)tiling;
        if (!params->hasMask) {
            ResidentDoubleFloatAttention::Kernel<float> kernel;
            kernel.Run(q, k, v, mask, out, GetUserWorkspace(workspace), tiling);
        } else {
            StreamFloatAttention::Kernel<float> kernel;
            kernel.Run(q, k, v, mask, out, GetUserWorkspace(workspace), tiling);
        }
    } else {
        REGISTER_TILING_DEFAULT(FlashAttentionTilingData);
        FlashAttentionTilingData params;
        auto in = (__gm__ uint8_t *)tiling;
        auto bytes = (uint8_t *)&params;
        for (uint32_t i = 0; i < sizeof(params); ++i)
            bytes[i] = in[i];
        TPipe pipe;
        if constexpr (schMode == 0) {
            CpuAttention::Kernel<half> kernel;
            REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), kernel.first, &params.first, kernel.second,
                              &params.second);
            kernel.Init(q, k, v, mask, out, GetUserWorkspace(workspace), &pipe, params);
            kernel.Run();
        } else {
            CpuAttention::Kernel<float> kernel;
            REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), kernel.first, &params.first, kernel.second,
                              &params.second);
            kernel.Init(q, k, v, mask, out, GetUserWorkspace(workspace), &pipe, params);
            kernel.Run();
        }
    }
}

#undef __MIX_CORE_MACRO__
