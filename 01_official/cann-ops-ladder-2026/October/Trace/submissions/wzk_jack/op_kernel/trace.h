#ifndef TRACE_H
#define TRACE_H
#include "kernel_operator.h"
#include "trace_tiling_data.h"
namespace NsTrace {
using namespace AscendC;
template<typename T>
__aicore__ inline void TraceIdentity(GM_ADDR self, GM_ADDR out) {
    // Generic L == 1 identity: exact bit copy bypassing DCache on bid == 0.
    if (GetBlockIdx() != 0) return;
    if constexpr (IsSameType<T, float>::value) {
        const uint32_t bits = ReadGmByPassDCache<uint32_t>((__gm__ uint32_t*)self);
        WriteGmByPassDCache<uint32_t>((__gm__ uint32_t*)out, bits);
    } else {
        const uint16_t bits = ReadGmByPassDCache<uint16_t>((__gm__ uint16_t*)self);
        WriteGmByPassDCache<uint16_t>((__gm__ uint16_t*)out, bits);
    }
}

__aicore__ inline void TraceTwoCubeHalfWeak(GM_ADDR self, GM_ADDR out, uint32_t stride) {
    // Generic L == 2 FP16 weak-sync Cube (bid == 0 only, b1 zeroed before *tiling,
    // omits MTE1_MTE2 and MTE1_M barriers and trailing SetAtomicNone()).
    GlobalTensor<half> x, y;
    x.SetGlobalBuffer((__gm__ half*)self);
    y.SetGlobalBuffer((__gm__ half*)out);
    LocalTensor<half> b1(TPosition::B1, 0, 256);
    LocalTensor<half> a2(TPosition::A2, 0, 256);
    LocalTensor<half> b2(TPosition::B2, 0, 256);
    LocalTensor<float> c1(TPosition::CO1, 0, 256);

    Nd2NzParams nd2nz;
    nd2nz.ndNum = 1;
    nd2nz.nValue = 2;
    nd2nz.dValue = 1;
    nd2nz.srcNdMatrixStride = 0;
    nd2nz.srcDValue = static_cast<uint16_t>(stride);
    nd2nz.dstNzC0Stride = 16;
    nd2nz.dstNzNStride = 1;
    nd2nz.dstNzMatrixStride = 0;
    DataCopy(b1, x, nd2nz);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

    InitConstValueParams<half> ones0;
    ones0.repeatTimes = 1;
    ones0.blockNum = 1;
    ones0.dstGap = 0;
    ones0.initValue = static_cast<half>(1.0f);
    InitConstValue(a2, ones0);

    LoadData2DParams loadB;
    loadB.startIndex = 0;
    loadB.repeatTimes = 1;
    loadB.srcStride = 1;
    loadB.dstGap = 0;
    loadB.ifTranspose = true;
    loadB.sid = 0;
    loadB.addrMode = 0;

    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    LoadData(b2, b1, loadB);

    SetAtomicAdd<half>();
    MmadParams mmad;
    mmad.m = 1;
    mmad.n = 16;
    mmad.k = 16;
    mmad.unitFlag = 3;
    mmad.cmatrixInitVal = true;
    mmad.cmatrixSource = false;
    Mmad(c1, a2, b2, mmad);

    FixpipeParamsV220 fix;
    fix.nSize = 1;
    fix.mSize = 1;
    fix.srcStride = 16;
    fix.dstStride = 1;
    fix.quantPre = QuantMode_t::F322F16;
    fix.reluEn = false;
    fix.ndNum = 1;
    fix.srcNdStride = 0;
    fix.dstNdStride = 0;
    fix.unitFlag = 3;
    fix.isChannelSplit = false;
    Fixpipe<half, float, CFG_ROW_MAJOR>(y, c1, fix);
}

__aicore__ inline void TraceShortScalarFloatInterleaved(GM_ADDR self, GM_ADDR out, float v0,
                                                        uint32_t count, uint32_t stride) {
    // Generic 2..8 FP32 bounded scalar path: no DataCachePreload, v0 hoisted before *tiling,
    // cacheline-leading elements (v2, v4, v6) issued first to maximize 4-line MLP.
    GlobalTensor<float> x;
    x.SetGlobalBuffer((__gm__ float*)self);
    float sum = v0;
    if (count == 8) {
        const uint32_t s2 = stride + stride;
        const uint32_t s3 = s2 + stride;
        const uint32_t s4 = s2 + s2;
        const uint32_t s5 = s4 + stride;
        const uint32_t s6 = s4 + s2;
        const uint32_t s7 = s6 + stride;
        const float v2 = x.GetValue(s2);
        const float v4 = x.GetValue(s4);
        const float v6 = x.GetValue(s6);
        const float v1 = x.GetValue(stride);
        const float v3 = x.GetValue(s3);
        const float v5 = x.GetValue(s5);
        const float v7 = x.GetValue(s7);
        sum = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
    } else {
        for (uint32_t i = 1; i < count; ++i) sum += x.GetValue(i * stride);
    }
    WriteGmByPassDCache<uint32_t>((__gm__ uint32_t*)out, GetScalarBitcodeValue<float, uint32_t>(sum));
}

template<typename T>
__aicore__ inline void TraceShortScalar(GM_ADDR self, GM_ADDR out, uint32_t count, uint32_t stride) {
    // Generic 2..8 diagonal terms (prefix <= 256B) with bounded cache preload + hoisted tree sum.
    GlobalTensor<T> x;
    x.SetGlobalBuffer((__gm__ T*)self);
    if ((reinterpret_cast<uint64_t>(self) & 7ULL) == 0) {
        GlobalTensor<uint64_t> lines;
        lines.SetGlobalBuffer((__gm__ uint64_t*)self);
        const uint64_t bytes = uint64_t(count) * (stride - 1) * sizeof(T);
        const uint64_t last = uint64_t(count - 1) * stride * sizeof(T);
        if (last >= 64 && bytes >= 72) DataCachePreload(lines, int64_t(64));
        if (last >= 128 && bytes >= 136) DataCachePreload(lines, int64_t(128));
        if (last >= 192 && bytes >= 200) DataCachePreload(lines, int64_t(192));
    }
    float sum = 0.0f;
    if (count == 8) {
        const float v0 = static_cast<float>(x.GetValue(0 * stride));
        const float v1 = static_cast<float>(x.GetValue(1 * stride));
        const float v2 = static_cast<float>(x.GetValue(2 * stride));
        const float v3 = static_cast<float>(x.GetValue(3 * stride));
        const float v4 = static_cast<float>(x.GetValue(4 * stride));
        const float v5 = static_cast<float>(x.GetValue(5 * stride));
        const float v6 = static_cast<float>(x.GetValue(6 * stride));
        const float v7 = static_cast<float>(x.GetValue(7 * stride));
        sum = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
    } else if (count == 7) {
        const float v0 = static_cast<float>(x.GetValue(0 * stride));
        const float v1 = static_cast<float>(x.GetValue(1 * stride));
        const float v2 = static_cast<float>(x.GetValue(2 * stride));
        const float v3 = static_cast<float>(x.GetValue(3 * stride));
        const float v4 = static_cast<float>(x.GetValue(4 * stride));
        const float v5 = static_cast<float>(x.GetValue(5 * stride));
        const float v6 = static_cast<float>(x.GetValue(6 * stride));
        sum = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + v6);
    } else {
        for (uint32_t i = 0; i < count; ++i) sum += static_cast<float>(x.GetValue(i * stride));
    }
    if constexpr (IsSameType<T, float>::value) {
        WriteGmByPassDCache<uint32_t>((__gm__ uint32_t*)out, GetScalarBitcodeValue<float, uint32_t>(sum));
    } else {
        const half result = static_cast<half>(sum);
        WriteGmByPassDCache<uint16_t>((__gm__ uint16_t*)out, GetScalarBitcodeValue<half, uint16_t>(result));
    }
}

__aicore__ inline void TraceD12FloatPacked(GM_ADDR self,GM_ADDR out,uint64_t selection) {
    const uint32_t span=uint32_t(64-CountLeadingZero(selection));
    GlobalTensor<float> x,y; x.SetGlobalBuffer((__gm__ float*)self);y.SetGlobalBuffer((__gm__ float*)out);
    LocalTensor<float> input(TPosition::VECCALC,0,64);
    LocalTensor<float> sum(TPosition::VECCALC,256,8);
    DataCopyPad(input,x,{1,span*4,0,0,0},{false,0,0,0.0f});
    SetMaskNorm();
    SetVectorMask<float>(0,selection);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    uint64_t mask[2]={selection,0};
    WholeReduceSum<float,false>(sum,input,mask,1,1,1,8);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(y,sum,{1,4,0,0,0});
}

__aicore__ inline void TraceShortHalfPipeline(GM_ADDR self, GM_ADDR out,
                                             const TraceTilingData* cfg) {
    // A3OnePass: true Half length65..128, single sparse DMA and single compact.
    const uint32_t count=uint32_t(cfg->totalNum),tail=count-64;
    GlobalTensor<half> x,y;x.SetGlobalBuffer((__gm__ half*)self);y.SetGlobalBuffer((__gm__ half*)out);
    LocalTensor<half> input(TPosition::VECCALC,0,2048);
    LocalTensor<half> compact(TPosition::VECCALC,4096,128);
    LocalTensor<float> fp(TPosition::VECCALC,4352,128);
    LocalTensor<float> sum(TPosition::VECCALC,4896,8);
    LocalTensor<half> result(TPosition::VECCALC,4928,16);
    LocalTensor<uint16_t> bitmap(TPosition::VECCALC,4960,128);
    DataCopyPad(input,x,{uint16_t(count),2,uint32_t((cfg->diagonalStride-1)*2),0,0},{false,0,0,half(0)});
    SetMaskNorm();
    Duplicate(bitmap,uint16_t(1),128);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    uint64_t selected=0;
    GatherMask(compact,input,bitmap,true,count*16,{1,1,8,8},selected);
    Cast(fp,compact,RoundMode::CAST_NONE,count);
    Add(fp,fp,fp[64],uint64_t(tail),1,{1,1,1,8,8,8});
    WholeReduceSum(sum,fp,uint64_t(64),1,1,1,8);
    const uint64_t one[2]={1,0};
    Cast<half,float>(result,sum,RoundMode::CAST_RINT,one,1,{1,1,4,8});
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(y,result,{1,2,0,0,0});
}

__aicore__ inline void TraceAicCubeHalf16Weak(GM_ADDR self, GM_ADDR out, uint32_t stride) {
    // Exact 16-row/core multi-AIC Cube with aggressive relaxed sync:
    // a2 already filled before *tiling, zero branches, omit MTE1_M barrier and trailing SetAtomicNone().
    const uint32_t start = GetBlockIdx() * 16U;
    GlobalTensor<half> x, y;
    x.SetGlobalBuffer((__gm__ half*)self);
    y.SetGlobalBuffer((__gm__ half*)out);
    LocalTensor<half> b1(TPosition::B1, 0, 256);
    LocalTensor<half> a2(TPosition::A2, 0, 256);
    LocalTensor<half> b2(TPosition::B2, 0, 256);
    LocalTensor<float> c1(TPosition::CO1, 0, 256);

    Nd2NzParams nd2nz;
    nd2nz.ndNum = 1;
    nd2nz.nValue = 16;
    nd2nz.dValue = 1;
    nd2nz.srcNdMatrixStride = 0;
    nd2nz.srcDValue = static_cast<uint16_t>(stride);
    nd2nz.dstNzC0Stride = 16;
    nd2nz.dstNzNStride = 1;
    nd2nz.dstNzMatrixStride = 0;
    DataCopy(b1, x[uint64_t(start) * stride], nd2nz);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

    LoadData2DParams loadB;
    loadB.startIndex = 0;
    loadB.repeatTimes = 1;
    loadB.srcStride = 1;
    loadB.dstGap = 0;
    loadB.ifTranspose = true;
    loadB.sid = 0;
    loadB.addrMode = 0;

    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    LoadData(b2, b1, loadB);

    SetAtomicAdd<half>();
    MmadParams mmad;
    mmad.m = 1;
    mmad.n = 16;
    mmad.k = 16;
    mmad.unitFlag = 3;
    mmad.cmatrixInitVal = true;
    mmad.cmatrixSource = false;
    Mmad(c1, a2, b2, mmad);

    FixpipeParamsV220 fix;
    fix.nSize = 1;
    fix.mSize = 1;
    fix.srcStride = 16;
    fix.dstStride = 1;
    fix.quantPre = QuantMode_t::F322F16;
    fix.reluEn = false;
    fix.ndNum = 1;
    fix.srcNdStride = 0;
    fix.dstNdStride = 0;
    fix.unitFlag = 3;
    fix.isChannelSplit = false;
    Fixpipe<half, float, CFG_ROW_MAJOR>(y, c1, fix);
}

__aicore__ inline void TraceAicCubeHalfDynamic(GM_ADDR self, GM_ADDR out,
                                               uint32_t totalNum, uint32_t block, uint32_t stride) {
    // Multi-AIC dynamic Cube (up to 128 rows/core) with direct Fixpipe SetAtomicAdd<half>().
    const uint32_t bid = GetBlockIdx();
    const uint32_t start = bid * block;
    if (start >= totalNum) return;
    const uint32_t rem = totalNum - start;
    const uint32_t count = rem < block ? rem : block;
    const uint32_t kAligned = (count + 15U) & ~15U;
    const uint32_t fractals = kAligned >> 4;
    GlobalTensor<half> x, y;
    x.SetGlobalBuffer((__gm__ half*)self);
    y.SetGlobalBuffer((__gm__ half*)out);
    LocalTensor<half> b1(TPosition::B1, 0, 128 * 16);
    LocalTensor<half> a2(TPosition::A2, 0, 128 * 16);
    LocalTensor<half> b2(TPosition::B2, 0, 128 * 16);
    LocalTensor<float> c1(TPosition::CO1, 0, 256);

    Nd2NzParams nd2nz;
    nd2nz.ndNum = 1;
    nd2nz.nValue = static_cast<uint16_t>(count);
    nd2nz.dValue = 1;
    nd2nz.srcNdMatrixStride = 0;
    nd2nz.srcDValue = static_cast<uint16_t>(stride);
    nd2nz.dstNzC0Stride = static_cast<uint16_t>(kAligned);
    nd2nz.dstNzNStride = 1;
    nd2nz.dstNzMatrixStride = 0;

    if (count != kAligned) {
        InitConstValueParams<half> zeroB;
        zeroB.repeatTimes = 1;
        zeroB.blockNum = 16;
        zeroB.dstGap = 0;
        zeroB.initValue = static_cast<half>(0.0f);
        InitConstValue(b1[(fractals - 1U) * 256U], zeroB);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
    }
    DataCopy(b1, x[uint64_t(start) * stride], nd2nz);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

    InitConstValueParams<half> onesA;
    onesA.repeatTimes = static_cast<uint16_t>(fractals);
    onesA.blockNum = 1;
    onesA.dstGap = 0;
    onesA.initValue = static_cast<half>(1.0f);
    InitConstValue(a2, onesA);

    LoadData2DParams loadB;
    loadB.startIndex = 0;
    loadB.repeatTimes = static_cast<uint8_t>(fractals);
    loadB.srcStride = 1;
    loadB.dstGap = 0;
    loadB.ifTranspose = true;
    loadB.sid = 0;
    loadB.addrMode = 0;

    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    LoadData(b2, b1, loadB);

    SetAtomicAdd<half>();
    MmadParams mmad;
    mmad.m = 1;
    mmad.n = 16;
    mmad.k = static_cast<uint16_t>(kAligned);
    mmad.unitFlag = 3;
    mmad.cmatrixInitVal = true;
    mmad.cmatrixSource = false;
    Mmad(c1, a2, b2, mmad);

    FixpipeParamsV220 fix;
    fix.nSize = 1;
    fix.mSize = 1;
    fix.srcStride = 16;
    fix.dstStride = 1;
    fix.quantPre = QuantMode_t::F322F16;
    fix.reluEn = false;
    fix.ndNum = 1;
    fix.srcNdStride = 0;
    fix.dstNdStride = 0;
    fix.unitFlag = 3;
    fix.isChannelSplit = false;
    Fixpipe<half, float, CFG_ROW_MAJOR>(y, c1, fix);
}

template<bool SINGLE_GROUP>
__aicore__ inline void TraceTinyHalfMasked(GM_ADDR self, GM_ADDR out,
                                          const TraceTilingData* cfg) {
    const uint32_t count = uint32_t(cfg->totalNum);
    SetMaskNorm();
    GlobalTensor<half> x, y;
    x.SetGlobalBuffer((__gm__ half*)self);
    y.SetGlobalBuffer((__gm__ half*)out);
    LocalTensor<half> input(TPosition::VECCALC, 0, 4096);
    LocalTensor<float> fp(TPosition::VECCALC, 8192, 4096);
    LocalTensor<float> sum(TPosition::VECCALC, 25088, 8);
    DataCopyPad(input, x,
        {uint16_t(count), uint32_t(sizeof(half)),
         uint32_t((cfg->diagonalStride - 1) * sizeof(half)), 0, 0},
        {false, 0, 0, half(0)});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if constexpr (SINGLE_GROUP) {
        uint64_t mask[2] = {0x0001000100010001ULL >> ((4 - count) * 16), 0};
        Cast(fp, input, RoundMode::CAST_NONE, mask, 1, {1, 1, 8, 4});
        WholeReduceSum(sum, fp, mask, 1, 1, 1, 8);
    } else {
        LocalTensor<float> partials(TPosition::VECCALC, 24576, 128);
        const uint32_t full = count / 4;
        const uint32_t tail = count % 4;
        uint64_t fullMask[2] = {0x0001000100010001ULL, 0};
        Cast(fp, input, RoundMode::CAST_NONE, fullMask, uint8_t(full), {1, 1, 8, 4});
        if (tail != 0) {
            uint64_t tailMask[2] = {0x0001000100010001ULL >> ((4 - tail) * 16), 0};
            Cast(fp[full * 64], input[full * 64], RoundMode::CAST_NONE,
                 tailMask, 1, {1, 1, 8, 4});
        }
        WholeReduceSum(partials, fp, fullMask, int32_t(full), 1, 1, 8);
        if (tail != 0) {
            uint64_t tailMask[2] = {0x0001000100010001ULL >> ((4 - tail) * 16), 0};
            WholeReduceSum(partials[full], fp[full * 64], tailMask, 1, 1, 1, 8);
        }
        WholeReduceSum(sum, partials, uint64_t(full + (tail != 0)), 1, 1, 1, 8);
    }
    Cast(input, sum, RoundMode::CAST_RINT, 1);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(y, input, {1, uint32_t(sizeof(half)), 0, 0, 0});
}

__aicore__ inline void ReduceShort(const LocalTensor<float>& sum,
    const LocalTensor<float>& src, const LocalTensor<float>& tmp, uint32_t n) {
    if (n <= 64) {
        WholeReduceSum(sum, src, uint64_t(n), 1, 1, 1, 8);
    } else {
        const uint32_t full = n / 64, tail = n % 64;
        WholeReduceSum(tmp, src, uint64_t(64), full, 1, 1, 8);
        if (tail != 0) {
            WholeReduceSum(tmp[full], src[full * 64], uint64_t(tail), 1, 1, 1, 8);
        }
        WholeReduceSum(sum, tmp, uint64_t(full + (tail != 0)), 1, 1, 1, 8);
    }
}
// Host checks the entire paired layout fits the 8192-byte input region.
__aicore__ inline void TracePairedFloat(GM_ADDR self, GM_ADDR out,
                                       const TraceTilingData* cfg) {
    SetMaskNorm();
    const uint32_t count = uint32_t(cfg->totalNum);
    const uint32_t stride = uint32_t(cfg->diagonalStride);
    const uint32_t spanBytes = (stride + 1) * sizeof(float);
    const uint32_t pitch = (spanBytes + 31) / 32 * 32;
    GlobalTensor<float> x, y;
    x.SetGlobalBuffer((__gm__ float*)self);
    y.SetGlobalBuffer((__gm__ float*)out);
    LocalTensor<float> input(TPosition::VECCALC, 0, 2048);
    LocalTensor<float> scratch(TPosition::VECCALC, 24576, 128);
    LocalTensor<float> sum(TPosition::VECCALC, 25088, 8);
    LocalTensor<float> compact(TPosition::VECCALC, 25120, 256);
    LocalTensor<uint32_t> indices(TPosition::VECCALC, 26144, 128);
    DataCopyPad(input, x,
        {uint16_t(count / 2), spanBytes, uint32_t((stride - 1) * sizeof(float)), 0, 0},
        {false, 0, 0, float(0)});
    if (count % 2 != 0) {
        DataCopyPad(input[(count / 2) * pitch / sizeof(float)],
            x[(count - 1) * stride], {1, uint32_t(sizeof(float)), 0, 0, 0},
            {false, 0, 0, float(0)});
    }
    for (uint32_t i = 0; i < count; ++i)
        indices.SetValue(i, (i / 2) * pitch + (i % 2) * stride * sizeof(float));
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Gather(compact, input, indices, 0, count);
    ReduceShort(sum, compact, scratch, count);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(y, sum, {1, uint32_t(sizeof(float)), 0, 0, 0});
}
__aicore__ inline void TraceD18DenseHalf(GM_ADDR self, GM_ADDR out, const TraceTilingData* cfg) {
    const uint32_t count = uint32_t(cfg->totalNum);
    const uint32_t stride = uint32_t(cfg->diagonalStride);
    const uint32_t prefix = (count - 1) * stride + 1;
    GlobalTensor<half> source, output;
    source.SetGlobalBuffer((__gm__ half*)self);
    output.SetGlobalBuffer((__gm__ half*)out);
    const bool compactLayout = prefix <= 24576;
    LocalTensor<half> input(TPosition::VECCALC, 0, compactLayout ? 24720 : 32768);
    LocalTensor<int32_t> indices(TPosition::VECCALC, compactLayout ? 49440 : 65536, 128);
    LocalTensor<half> compact(TPosition::VECCALC, compactLayout ? 50240 : 66048, 128);
    LocalTensor<float> fp(TPosition::VECCALC, compactLayout ? 50656 : 66304, 128);
    LocalTensor<float> sum(TPosition::VECCALC, compactLayout ? 51200 : 66816, 8);
    LocalTensor<half> result(TPosition::VECCALC, compactLayout ? 51232 : 66848, 16);
    DataCopyPad(input, source, {1, 2 * prefix, 0, 0, 0}, {false, 0, 0, half(0)});
    SetMaskNorm();
    for (int32_t lane = 0; lane < 8; ++lane) {
        indices.SetValue(lane, lane * int32_t(2 * stride));
    }
    SetFlag<HardEvent::S_V>(EVENT_ID2);
    WaitFlag<HardEvent::S_V>(EVENT_ID2);
    const uint32_t indexCount = count > 64 ? 64 : count;
    for (uint32_t first = 8; first < indexCount; first *= 2) {
        const uint32_t remaining = indexCount - first;
        Adds(indices[first], indices, int32_t(2 * stride * first), remaining < first ? remaining : first);
        PipeBarrier<PIPE_V>();
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    for (uint32_t start = 0; start < count; start += 64) {
        const uint32_t remaining = count - start;
        Gather(compact[start], input[start * stride],
               indices.ReinterpretCast<uint32_t>(), 0, remaining < 64 ? remaining : 64);
    }
    if (count <= 64) {
        SetVectorMask<float>(count);
        Cast<float,half,false>(fp, compact, RoundMode::CAST_NONE, MASK_PLACEHOLDER, 1, {1, 1, 8, 4});
        WholeReduceSum<float,false>(sum, fp, MASK_PLACEHOLDER, 1, 1, 1, 8);
    } else {
        Cast(fp, compact, RoundMode::CAST_NONE, count);
        Add(fp, fp, fp[64], uint64_t(count - 64), 1, {1, 1, 1, 8, 8, 8});
        WholeReduceSum(sum, fp, uint64_t(64), 1, 1, 1, 8);
    }
    const uint64_t one[2] = {1, 0};
    Cast<half,float>(result, sum, RoundMode::CAST_RINT, one, 1, {1, 1, 4, 8});
    SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
    DataCopyPad(output, result, {1, 2, 0, 0, 0});
}

__aicore__ inline void TraceCompactHalf(GM_ADDR self, GM_ADDR out,
                                       const TraceTilingData* cfg) {
    SetMaskNorm();
    const uint32_t count = uint32_t(cfg->totalNum);
    GlobalTensor<half> x, y;
    x.SetGlobalBuffer((__gm__ half*)self);
    y.SetGlobalBuffer((__gm__ half*)out);
    LocalTensor<half> input(TPosition::VECCALC, 0, 4096);
    LocalTensor<float> fp(TPosition::VECCALC, 8192, 4096);
    LocalTensor<float> sum(TPosition::VECCALC, 25088, 8);
    LocalTensor<half> compact(TPosition::VECCALC, 25120, 256);
    LocalTensor<uint16_t> mask(TPosition::VECCALC, 26144, 256);
    DataCopyPad(input, x,
        {uint16_t(count), uint32_t(sizeof(half)), uint32_t((cfg->diagonalStride-1)*sizeof(half)), 0, 0},
        {true, 0, 15, half(0)});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    uint64_t selected = 0;
    Duplicate(mask, uint16_t(1), mask.GetSize());
    GatherMask(compact, input, mask, true, count * 16, {1, 1, 8, 8}, selected);
    Cast(fp, compact, RoundMode::CAST_NONE, count);
    WholeReduceSum(sum, fp, uint64_t(count), 1, 1, 1, 8);
    Cast(input, sum, RoundMode::CAST_RINT, 1);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(y, input, {1, uint32_t(sizeof(half)), 0, 0, 0});
}
template<typename T, bool BYPASS>
class TraceParallel {
    template<HardEvent E> __aicore__ inline void Sync() {
        SetFlag<E>(EVENT_ID0); WaitFlag<E>(EVENT_ID0);
    }
public:
    __aicore__ inline void Process(GM_ADDR self, GM_ADDR out,
                                  const TraceTilingData* cfg) {
        SetMaskNorm();
        constexpr uint32_t PAD = 32 / sizeof(T);
        const uint32_t block = uint32_t(cfg->blockFactor);
        const uint32_t core=uint32_t(GetBlockIdx());
        const bool nativeCopy=IsSameType<T,float>::value && (uint32_t(GetBlockNum())%PAD==0) && ((reinterpret_cast<uint64_t>(self)&31ULL)==0);
        const int64_t start=nativeCopy ? int64_t(core/PAD)*PAD*block+core%PAD : int64_t(core)*block;
        const uint32_t remaining=nativeCopy ? uint32_t((cfg->totalNum-start+PAD-1)/PAD) : uint32_t(cfg->totalNum-start);
        const uint32_t count=remaining<block ? remaining : block;
        const uint32_t residue=nativeCopy ? uint32_t((start*cfg->diagonalStride)%PAD) : 0;
        const uint32_t scratchOffset = block * (IsSameType<T, half>::value ? 96 : 32);
        GlobalTensor<T> x, y;
        x.SetGlobalBuffer((__gm__ T*)self);
        if constexpr (BYPASS) x.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        y.SetGlobalBuffer((__gm__ T*)out);
        LocalTensor<T> values(TPosition::VECCALC, 0, block * PAD);
        LocalTensor<T> compact(TPosition::VECCALC, scratchOffset, block);
        LocalTensor<uint32_t> bitmap(TPosition::VECCALC, scratchOffset + 2048, 128);
        LocalTensor<float> slot(TPosition::VECCALC, 32768, 8);
        if constexpr (IsSameType<T, half>::value) {
            auto mask = bitmap.template ReinterpretCast<uint16_t>();
            LocalTensor<float> fp(TPosition::VECCALC, block * 32, block * 16);
            LocalTensor<float> tmp(TPosition::VECCALC, scratchOffset, 1024);
            LocalTensor<half> resHalf(TPosition::VECCALC, 35840, 16);
            const uint32_t strideBytes = uint32_t((cfg->diagonalStride - 1) * sizeof(half));
            if (count >= 64) {
                // 2-stage double-buffering: balanced split (e.g. 64+61 for P8/P9, 64+64 for P10) + Add+WholeReduceSum fold.
                const uint32_t c0 = ((count + 15U) / 2) & ~15U;
                const uint32_t c1 = count - c0;
                DataCopyPad(values, x[start * cfg->diagonalStride],
                    {uint16_t(c0), uint32_t(sizeof(half)), strideBytes, 0, 0},
                    {false, 0, 0, half(0)});
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                DataCopyPad(values[c0 * 16], x[(start + c0) * cfg->diagonalStride],
                    {uint16_t(c1), uint32_t(sizeof(half)), strideBytes, 0, 0},
                    {false, 0, 0, half(0)});
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                Duplicate(mask, uint16_t(1U << residue), mask.GetSize());
                uint64_t selected = 0;
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                GatherMask(compact, values, mask, true, c0 * 16, {1, 1, 8, 8}, selected);
                Cast(fp, compact, RoundMode::CAST_NONE, c0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                GatherMask(compact[c0], values[c0 * 16], mask, true, c1 * 16, {1, 1, 8, 8}, selected);
                Cast(fp[c0], compact[c0], RoundMode::CAST_NONE, c1);
                if (count > 64 && count <= 128) {
                    Add(fp, fp, fp[64], uint64_t(count - 64), 1, {1, 1, 1, 8, 8, 8});
                    WholeReduceSum(slot, fp, uint64_t(64), 1, 1, 1, 8);
                } else {
                    ReduceShort(slot, fp, tmp[256], count);
                }
            } else {
                DataCopyPad(values, x[start * cfg->diagonalStride],
                    {uint16_t(count), uint32_t(sizeof(half)), strideBytes, 0, 0},
                    {false, 0, 0, half(0)});
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Duplicate(mask, uint16_t(1U << residue), mask.GetSize());
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                uint64_t selected = 0;
                GatherMask(compact, values, mask, true, count * 16, {1, 1, 8, 8}, selected);
                Cast(fp, compact, RoundMode::CAST_NONE, count);
                ReduceShort(slot, fp, tmp[256], count);
            }
            const uint64_t one[2] = {1, 0};
            Cast<half, float>(resHalf, slot, RoundMode::CAST_RINT, one, 1, {1, 1, 4, 8});
            SetAtomicAdd<half>();
            Sync<HardEvent::V_MTE3>();
            DataCopyPad(y, resHalf, {1, uint32_t(sizeof(half)), 0, 0, 0});
            return;
        } else {
            uint64_t selected = 0;
            if (count >= 64) {
                const uint32_t c0 = (count / 2) & ~7U;
                const uint32_t c1 = count - c0;
                if (nativeCopy) {
                    const int64_t first0 = start * cfg->diagonalStride - residue;
                    const int64_t start1 = start + int64_t(c0) * PAD;
                    const int64_t first1 = start1 * cfg->diagonalStride - residue;
                    const int64_t lastElement = (start + int64_t(count - 1) * PAD) * cfg->diagonalStride - residue;
                    const int64_t prefixElements = cfg->totalNum * (cfg->diagonalStride - 1);
                    const bool tail = lastElement + PAD > prefixElements;
                    const uint32_t whole1 = c1 - uint32_t(tail);
                    DataCopy(values, x[first0], DataCopyParams{uint16_t(c0), uint16_t(1), uint16_t(cfg->diagonalStride - 1), uint16_t(0)});
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    if (whole1) {
                        DataCopy(values[c0 * PAD], x[first1], DataCopyParams{uint16_t(whole1), uint16_t(1), uint16_t(cfg->diagonalStride - 1), uint16_t(0)});
                    }
                    if (tail) {
                        DataCopyPad(values[(count - 1) * PAD], x[lastElement],
                            {uint16_t(1), uint32_t((prefixElements - lastElement) * sizeof(T)), 0, 0, 0},
                            {false, 0, 0, T(0)});
                    }
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                } else {
                    const uint32_t strideBytes = uint32_t((cfg->diagonalStride - 1) * sizeof(T));
                    DataCopyPad(values, x[start * cfg->diagonalStride],
                        {uint16_t(c0), uint32_t(sizeof(T)), strideBytes, 0, 0},
                        {false, 0, 0, T(0)});
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    DataCopyPad(values[c0 * PAD], x[(start + c0) * cfg->diagonalStride],
                        {uint16_t(c1), uint32_t(sizeof(T)), strideBytes, 0, 0},
                        {false, 0, 0, T(0)});
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                }
                Duplicate(bitmap, uint32_t(0x01010101U << residue), bitmap.GetSize());
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                GatherMask(compact, values, bitmap, true, c0 * 8, {1, 1, 8, 8}, selected);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                GatherMask(compact[c0], values[c0 * 8], bitmap, true, c1 * 8, {1, 1, 8, 8}, selected);
            } else {
                if (nativeCopy) {
                    const int64_t firstElement=start*cfg->diagonalStride-residue;
                    const int64_t lastElement=(start+int64_t(count-1)*PAD)*cfg->diagonalStride-residue;
                    const int64_t prefixElements=cfg->totalNum*(cfg->diagonalStride-1);
                    const bool tail=lastElement+PAD>prefixElements;
                    const uint32_t whole=count-uint32_t(tail);
                    if(whole) {
                        DataCopyParams params{uint16_t(whole),uint16_t(1),uint16_t(cfg->diagonalStride-1),uint16_t(0)};
                        DataCopy(values,x[firstElement],params);
                    }
                    if(tail) DataCopyPad(values[(count-1)*PAD],x[lastElement],
                        {uint16_t(1),uint32_t((prefixElements-lastElement)*sizeof(T)),0,0,0},
                        {false,0,0,T(0)});
                } else {
                    DataCopyPad(values, x[start * cfg->diagonalStride],
                        {uint16_t(count), uint32_t(sizeof(T)), uint32_t((cfg->diagonalStride-1)*sizeof(T)), 0, 0},
                        {false, 0, 0, T(0)});
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Duplicate(bitmap, uint32_t(0x01010101U << residue), bitmap.GetSize());
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                GatherMask(compact, values, bitmap, true, count * 8, {1, 1, 8, 8}, selected);
            }
            LocalTensor<float> sum(TPosition::VECCALC, scratchOffset + 4096, 8);
            LocalTensor<float> fp = compact.template ReinterpretCast<float>();
            SetMaskCount();
            SetVectorMask<float, MaskMode::COUNTER>(0, count);
            vcadd((__ubuf__ float*)sum.GetPhyAddr(), (__ubuf__ float*)fp.GetPhyAddr(), 1, 1, 1, 8, 1);
            SetMaskNorm();
            ResetMask();
            Sync<HardEvent::V_S>();
            slot.SetValue(0, GetAccVal<float>());
            SetAtomicAdd<float>();
            Sync<HardEvent::S_MTE3>();
            DataCopyPad(y, slot, {1, uint32_t(sizeof(float)), 0, 0, 0});
        }
    }
};
}
#endif
