/*!
 * \file depthwise_conv2_d_tiling_data.h
 * \brief Host 与设备共享的分块协议。紧凑头仅保存当前键需要的字段，解包后恢复宽整数。
 */

#ifndef DEPTHWISE_CONV2_D_TILING_DATA_H
#define DEPTHWISE_CONV2_D_TILING_DATA_H
#include <cstdint>
#define DW2D_COMPACT64_TILING 1

// 分块和地址范围。Bytes 表示字节预算，字段上限取决于对应指令或打包协议。
namespace DwLimit
{
constexpr auto kMaxField12 = 4095;
constexpr auto kUbReserveBytes = 16384ULL;
constexpr auto kL0aTripleSlotCapacity = 21504;
constexpr auto kL0aTripleSlotLimit = 21504ULL;
constexpr auto kL0aTripleSlotBytes = 21504U;
constexpr auto kBulkReserveBytes = 24576ULL;
constexpr auto kFoldWeightBudgetBytes = 30000ULL;
constexpr auto kMatrixChunkBytes = 49152ULL;
constexpr auto kLowUbBudgetBytes = 60000ULL;
constexpr auto kWeightPackBudgetBytes = 61440U;
constexpr auto kDupBudgetBytes = 64000ULL;
constexpr auto kL0aTripleBudgetBytes = 64512ULL;
constexpr auto kMaxField16 = 65535;
constexpr auto kMaxWideField16 = 65535ULL;
constexpr auto kMaxUnsigned16 = 65535U;
constexpr auto kCubeBankBytes = 65536ULL;
constexpr auto kVectorAddressBytes = 65536ULL;
constexpr auto kCoordLimit = 65536LL;
constexpr auto kMinCubeL0cBytes = 131072ULL;
constexpr auto kInvalidRowDistance = 200000;
constexpr auto kFallbackL1Bytes = 245760ULL;
constexpr auto kMinCubeL1Bytes = 262144ULL;
constexpr auto kMaxBatchDmaBytes = 262144;
constexpr auto kLinearIndexLimit = 8000000LL;
constexpr auto kSignaturePrime = 1099511628211ULL;
constexpr auto kSignatureSeed = 1469598103934665603ULL;
}

// 通用分块搜索的宽度以元素计，缓冲区开销以字节计。
namespace DwTile
{
constexpr auto kFloatBuffers = 7;
constexpr auto kKiBShift = 10;
constexpr auto kL1Shift = 32;
constexpr auto kL1ReserveKiB = 32ULL;
constexpr auto kL0bShift = 48;
constexpr auto kIndexBytesPerColumn = 256;
constexpr auto kFixedBytes = 384;
constexpr auto kMinSearchWidth = 1024;
constexpr auto kBytesPerKiB = 1024ULL;
constexpr auto kInitialWidth = 4096;
constexpr auto kStackBytes = 16384;
constexpr auto kMinUbBytes = 24576;
constexpr auto kFallbackL0bBytes = 32768ULL;
}

// 先按模板键选择计算族。不同族可复用同一布局编号，编码与解码两端使用相同名称。
namespace DwLayout
{
constexpr auto kDefault = 0;
constexpr auto kMapBurst = 1;
constexpr auto kDirect = 4;
constexpr auto kPointwise = 10;
constexpr auto kOrderedDot = 10;
constexpr auto kPwSingleBurst = 11;
constexpr auto kPwMini = 12;
constexpr auto kSlideC8 = 12;
constexpr auto kPwStream = 13;
constexpr auto kPwSampled = 14;
constexpr auto kPwUnaligned = 15;
constexpr auto kHalfWindow = 24;
constexpr auto kHalfPreload = 25;
constexpr auto kCompactInput = 27;
constexpr auto kAlignedInput = 28;
constexpr auto kTinyChannel = 30;
constexpr auto kCubeDirect = 31;
constexpr auto kCubeOffload = 32;
constexpr auto kUnalignedK3 = 32;
constexpr auto kCubeSplit = 33;
constexpr auto kMicroK3 = 33;
constexpr auto kFoldTwo = 34;
constexpr auto kBurstK3 = 34;
constexpr auto kFoldStrideTwo = 35;
constexpr auto kCubeStaged = 35;
constexpr auto kStreamK3 = 35;
constexpr auto kFoldTo112 = 36;
constexpr auto kChannelBatchK3 = 36;
constexpr auto kCubeStagedSplit = 37;
constexpr auto kStrideTwoBurst = 37;
constexpr auto kAxisTranspose = 38;
constexpr auto kChannelBatchK5 = 38;
constexpr auto kStrideTwoBatch = 39;
constexpr auto kPlaneTranspose = 39;
constexpr auto kStripK3 = 40;
constexpr auto kAlignedAxpy = 41;
constexpr auto kShiftedAxpy = 42;
constexpr auto kBatchAxpy = 43;
constexpr auto kUltraTiny = 44;
constexpr auto kFloatWindow = 47;
constexpr auto kFloatPreload = 48;
constexpr auto kWholeWindow = 60;
constexpr auto kTiledWindow = 61;
constexpr auto kPlanarStrip = 62;
constexpr auto kSampledStrip = 63;
constexpr auto kContiguousShift = 64;
constexpr auto kUnalignedShift = 65;
constexpr auto kStrideTwoStrip = 71;
constexpr auto kStridedC16 = 72;
constexpr auto kStridedC8 = 73;
constexpr auto kFirstReserved = 255LL;
constexpr auto kWideGeometry = 255U;
}

// 跨核同步模式、掩码和浮点位模式。保留字面量类型以匹配指令重载。
namespace DwBits
{
constexpr auto kCrossCoreMode = 0x2;
constexpr auto kShiftFieldMask = 0x3FU;
constexpr auto kInteriorOfEight = 0x7EU;
constexpr auto kLowSevenBits = 0x7FU;
constexpr auto kLaneSeven = 0x0000000000000080ULL;
constexpr auto kSkipFirstOfEight = 0xFEU;
constexpr auto kLowByte = 0xFFU;
constexpr auto kMaxPacked8 = 0xFFLL;
constexpr auto kLowByteWide = 0xFFULL;
constexpr auto kRepeatByteTwice = 0x0101U;
constexpr auto kHalfFraction = 0x03ffU;
constexpr auto kHalfOneBits = 0x3C00U;
constexpr auto kHalfExponent = 0x7c00U;
constexpr auto kInteriorLanes = 0x7FFEU;
constexpr auto kExceptLastLane = 0x7FFFU;
constexpr auto kHalfWordHighBit = 0x8000U;
constexpr auto kFinalLanePair = 0xC000U;
constexpr auto kSecondByte = 0xFF00ULL;
constexpr auto kSkipFirstPair = 0xFFFCU;
constexpr auto kExceptFirstLane = 0xFFFEU;
constexpr auto kLowHalfWordMask = 0xFFFFULL;
constexpr auto kFull16 = 0xffff;
constexpr auto kFullHalfWord = 0xFFFFU;
constexpr auto kMaxPacked16 = 0xFFFFLL;
constexpr auto kFloatFraction = 0x007fffffU;
constexpr auto kPlaneIndexMask = 0xFFFFFFULL;
constexpr auto kStrideTwoCenterLow = 0x0000000040100401ULL;
constexpr auto kFloatExponent = 0x7f800000U;
constexpr auto kQuietNanBits = 0x7fc00000U;
constexpr auto kSignBit32 = 0x80000000U;
constexpr auto kStrideTwoRightLow = 0x0000000080200802ULL;
constexpr auto kAlignDown128 = 0xFFFFFF80U;
constexpr auto kAlignDown64 = 0xFFFFFFC0U;
constexpr auto kAlignDown4 = 0xFFFFFFFCU;
constexpr auto kAlignDown2 = 0xFFFFFFFEU;
constexpr auto kLowWordMask = 0xFFFFFFFFULL;
constexpr auto kMaxPacked32 = 0xFFFFFFFFLL;
constexpr auto kFullWord = 0xFFFFFFFFU;
constexpr auto kStrideTwoLeftLow = 0x0000008020080200ULL;
constexpr auto kRepeatEvery16Bits = 0x0001000100010001ULL;
constexpr auto kRepeatSevenBytes = 0x0001010101010101ULL;
constexpr auto kFirstPairPer16 = 0x0003000300030003ULL;
constexpr auto kRightDiagonal = 0x0080402010080402ULL;
constexpr auto kLowBytes = 0x00FF00FF00FF00FFULL;
constexpr auto kLaneFiftySix = 0x0100000000000000ULL;
constexpr auto kRepeatEveryByte = 0x0101010101010101ULL;
constexpr auto kStrideTwoLeftHigh = 0x2008020000000000ULL;
constexpr auto kStrideTwoCenterHigh = 0x4010040100000000ULL;
constexpr auto kLeftDiagonal = 0x4020100804020100ULL;
constexpr auto kLastLanePer16 = 0x8000800080008000ULL;
constexpr auto kStrideTwoRightHigh = 0x8020080200000000ULL;
constexpr auto kMainDiagonal = 0x8040201008040201ULL;
constexpr auto kLastLanePerByte = 0x8080808080808080ULL;
constexpr auto kLastPairPer16 = 0xC000C000C000C000ULL;
constexpr auto kTopByteMask = 0xFF00000000000000ULL;
constexpr auto kHighBytes = 0xFF00FF00FF00FF00ULL;
constexpr auto kAlignDown32768Wide = 0xFFFFFFFFFFFF8000ULL;
constexpr auto kAlignDown128Wide = 0xFFFFFFFFFFFFFF80ULL;
constexpr auto kAlignDown64Wide = 0xFFFFFFFFFFFFFFC0ULL;
constexpr auto kAlignDown16Wide = 0xFFFFFFFFFFFFFFF0ULL;
constexpr auto kAlignDown4Wide = 0xFFFFFFFFFFFFFFFCULL;
constexpr auto kAlignDown2Wide = 0xFFFFFFFFFFFFFFFEULL;
}

// 按输出元素数乘卷积核面积估算乘加量。各路径用这些分界值判断打包或转置成本。
namespace DwPolicy
{
constexpr auto kCubeEntryMacs = 500000ULL;
constexpr auto kDownsampleFoldMacs = 800000ULL;
constexpr auto kSparsePlaneMacs = 1000000ULL;
constexpr auto kFloatNarrowMacs = 1500000ULL;
constexpr auto kDownsampleMacs = 2000000ULL;
constexpr auto kLeanStrideTwoMacs = 2500000ULL;
constexpr auto kBurstStrideTwoMacs = 3000000ULL;
constexpr auto kFoldTwoMacs = 4000000ULL;
constexpr auto kLargeFilterMacs = 4500000ULL;
constexpr auto kMediumFilterMacs = 6000000ULL;
constexpr auto kWideK3Macs = 8000000ULL;
constexpr auto kBatchFilterMacs = 10000000ULL;
constexpr auto kValidPaddingMacs = 15000000ULL;
constexpr auto kVectorCeilingMacs = 25000000ULL;
constexpr auto kWidePlaneMacs = 30000000ULL;
constexpr auto kNarrowBatchMacs = 42000000ULL;
constexpr auto kLargePlaneMacs = 50000000ULL;
}

// 单次向量重复的有效元素数和 8 位重复计数上限。
namespace DwVector
{
constexpr auto kWordLanes = 64U;
constexpr auto kWordMaskWidth = 64;
constexpr auto kHalfLanes = 128U;
constexpr auto kMaxRepeats = 255U;
}

struct DepthwiseConv2DTilingData {
    int64_t n = 0, c = 0, h = 0, w = 0, kh = 0, kw = 0, oh = 0, ow = 0;
    int64_t stride = 1, pad = 0, dilation = 1;
    uint32_t hasBias = 0, streamCubeInput = 0;
    // UB 容量决定单块向量长度；行首按 16 元素对齐以支持 FP16/FP32 两种类型。
    int64_t tileWidth = 4096, tilesPerRow = 0, taskCount = 0, tileRows = 1;
    // 通道分块与快径几何参数（layoutMode 区分同键内不同专核变体）。
    int64_t layoutMode = DwLayout::kDefault, layoutWidth = 0, layoutHeight = 0;
};

// 64 字节单 Cache Line 双模无损紧凑 Tiling：
// 常规模式（layoutMode<255）保持零位解包与单 64B 读取；超大几何（layoutMode==255U）无损承载全 64-bit SCH_MODE 参数。
struct DepthwiseConv2DCompact64 {
    uint16_t n = 0, c = 0, h = 0, w = 0; // 合法范围 N,C,H,W<=65535
    uint8_t kh = 0, kw = 0, layoutMode = DwLayout::kDefault,
            hasBias = 0;                        // layoutMode==255U 表示 64-bit 超大几何 SCH_MODE_0/1
    uint32_t oh = 0, ow = 0;                    // 255 模式下 oh 存 tileRows|(twShift<<16)
    uint32_t stride = 1, pad = 0, dilation = 1; // 255 模式下成对编码 64-bit oh/ow
    uint32_t layoutWidth = 0, layoutHeight = 0; // 255 模式下编码 64-bit stride
    uint32_t tileRows = 1, tilesPerRow = 0;     // 255 模式下编码 64-bit pad
    uint64_t taskCount = 0;                     // 全 64-bit 无损
    uint64_t tileWidth = 4096;                  // 常规路直传 tileWidth/CubeMemInfo；255 模式下存 64-bit dilation
};

// 小图仅传第一个 tap 的 UB 字节偏移。每个输出占一项，补齐至一个 DMA 块。
constexpr uint8_t kSmallMapOffsetsMode = 248;
constexpr uint8_t kGroupWindowMode = 246;

// 每项为第一个输入平面上的 UB 字节偏移；按 tap 与输出位置排列。Host 只传有效的整块数。
struct GroupWindowPacket {
    DepthwiseConv2DCompact64 header;
    uint32_t byteOffset[1024];
};

// 偏移表每个采样占 4 B，采样值按输入类型存储。工作集还含输入和 halo、权重广播区及 FP32 向量暂存。
constexpr uint32_t kMapMaxSamples = 6144;

static inline uint32_t SmallMapFixedBytes(uint32_t elemBytes)
{
    const uint32_t dmaLanes = 32U / elemBytes;
    return (2048U + 96U + 3U * dmaLanes) * elemBytes + 96U * 32U + (128U + 128U + 1920U) * 4U;
}

// 仅 FP32 Cube 1:1 消费这两种布局。普通 Vector 的 64B 描述符沿用其现有编码。
constexpr uint8_t kCubeOneAccumulator = 249;
constexpr uint8_t kCubeTwoAccumulators = 250;

struct DepthwiseConv2DSmallMapPacket {
    DepthwiseConv2DCompact64 header;
    uint32_t offsets[128];
};

static_assert(sizeof(DepthwiseConv2DSmallMapPacket) == 64 + 128 * 4, "small-map tiling layout");
static_assert(sizeof(DepthwiseConv2DTilingData) == 152, "fixed common tiling size");
static_assert(sizeof(DepthwiseConv2DCompact64) == 64, "fixed compact64 single-cache-line tiling size");
#ifndef DW2D_HOST_DEV
#ifdef __CCE_AICORE__
#define DW2D_HOST_DEV __aicore__ static inline
#else
#define DW2D_HOST_DEV static inline
#endif
#endif
// 返回原始输入或零填充输入在 UB 中的行距；0 表示当前 halo 超过专核的存储范围。
DW2D_HOST_DEV uint32_t SmallMapSeedPitch(int64_t h, int64_t w, int64_t pad, uint32_t block)
{
    if (pad == 0)
        return static_cast<uint32_t>(w);
    if (pad < 0 || pad > 8 || h > 64)
        return 0;
    const uint32_t pitch = (static_cast<uint32_t>(w + 2 * pad) + block - 1) / block * block;
    return (h + 2 * pad) * pitch <= 2048 ? pitch : 0;
}

// 先尝试常规字段。超宽属性仅在通用布局且分块宽度为二的幂时可用扩展编码。
DW2D_HOST_DEV bool TryPackTiling64(const DepthwiseConv2DTilingData& src, DepthwiseConv2DCompact64& dst)
{
    if (src.n < 1 || src.n > DwBits::kMaxPacked16 || src.c < 1 || src.c > DwBits::kMaxPacked16 || src.h < 1 ||
        src.h > DwBits::kMaxPacked16 || src.w < 1 || src.w > DwBits::kMaxPacked16 || src.kh < 1 ||
        src.kh > DwBits::kMaxPacked8 || src.kw < 1 || src.kw > DwBits::kMaxPacked8) {
        return false;
    }
    dst.n = static_cast<uint16_t>(src.n);
    dst.c = static_cast<uint16_t>(src.c);
    dst.h = static_cast<uint16_t>(src.h);
    dst.w = static_cast<uint16_t>(src.w);
    dst.kh = static_cast<uint8_t>(src.kh);
    dst.kw = static_cast<uint8_t>(src.kw);
    // bit 0 为偏置，bit 1 为平台 L2 查询生成的流式读标志（总 IO>=L2 时仅对 X 禁用 L2，保留 Y 写合并）。
    dst.hasBias = static_cast<uint8_t>((src.hasBias != 0) | ((src.streamCubeInput != 0) << 1));
    if (src.layoutMode >= 0 && src.layoutMode < DwLayout::kFirstReserved && src.oh >= 0 &&
        src.oh <= DwBits::kMaxPacked32 && src.ow >= 0 && src.ow <= DwBits::kMaxPacked32 && src.stride >= 0 &&
        src.stride <= DwBits::kMaxPacked32 && src.pad >= 0 && src.pad <= DwBits::kMaxPacked32 && src.dilation >= 0 &&
        src.dilation <= DwBits::kMaxPacked32 && src.layoutWidth >= 0 && src.layoutWidth <= DwBits::kMaxPacked32 &&
        src.layoutHeight >= 0 && src.layoutHeight <= DwBits::kMaxPacked32 && src.tileRows >= 0 &&
        src.tileRows <= DwBits::kMaxPacked32 && src.tilesPerRow >= 0 && src.tilesPerRow <= DwBits::kMaxPacked32 &&
        src.taskCount >= 0 && src.tileWidth >= 0) {
        dst.layoutMode = static_cast<uint8_t>(src.layoutMode);
        dst.oh = static_cast<uint32_t>(src.oh);
        dst.ow = static_cast<uint32_t>(src.ow);
        dst.stride = static_cast<uint32_t>(src.stride);
        dst.pad = static_cast<uint32_t>(src.pad);
        dst.dilation = static_cast<uint32_t>(src.dilation);
        dst.layoutWidth = static_cast<uint32_t>(src.layoutWidth);
        dst.layoutHeight = static_cast<uint32_t>(src.layoutHeight);
        dst.tileRows = static_cast<uint32_t>(src.tileRows);
        dst.tilesPerRow = static_cast<uint32_t>(src.tilesPerRow);
        dst.taskCount = static_cast<uint64_t>(src.taskCount);
        dst.tileWidth = static_cast<uint64_t>(src.tileWidth);
        return true;
    }
    if (src.layoutMode != DwLayout::kDefault || src.layoutWidth != 0 || src.layoutHeight != 0 || src.oh < 1 ||
        src.ow < 1 || src.stride < 1 || src.pad < 0 || src.dilation < 1 || src.taskCount < 1 || src.tileRows < 1 ||
        src.tileRows > DwBits::kMaxPacked16 || src.tileWidth < 16 || src.tileWidth > 4096 ||
        (src.tileWidth & (src.tileWidth - 1LL)) != 0) {
        return false;
    }
    uint32_t twShift = 0U;
    while ((int64_t(1) << twShift) < src.tileWidth) {
        ++twShift;
    }
    if ((((src.ow - 1LL) >> twShift) + 1LL) != src.tilesPerRow) {
        return false;
    }
    const uint64_t uOh = static_cast<uint64_t>(src.oh);
    const uint64_t uOw = static_cast<uint64_t>(src.ow);
    const uint64_t uSt = static_cast<uint64_t>(src.stride);
    const uint64_t uPd = static_cast<uint64_t>(src.pad);
    dst.layoutMode = DwLayout::kWideGeometry;
    dst.oh = static_cast<uint32_t>(src.tileRows) | (twShift << 16);
    dst.ow = static_cast<uint32_t>(uOh);
    dst.stride = static_cast<uint32_t>(uOh >> 32);
    dst.pad = static_cast<uint32_t>(uOw);
    dst.dilation = static_cast<uint32_t>(uOw >> 32);
    dst.layoutWidth = static_cast<uint32_t>(uSt);
    dst.layoutHeight = static_cast<uint32_t>(uSt >> 32);
    dst.tileRows = static_cast<uint32_t>(uPd);
    dst.tilesPerRow = static_cast<uint32_t>(uPd >> 32);
    dst.taskCount = static_cast<uint64_t>(src.taskCount);
    dst.tileWidth = static_cast<uint64_t>(src.dilation);
    return true;
}

template <bool AllowHugeGeom = true>
DW2D_HOST_DEV void UnpackTiling64(const DepthwiseConv2DCompact64& p, DepthwiseConv2DTilingData& out)
{
    out.n = static_cast<int64_t>(p.n);
    out.c = static_cast<int64_t>(p.c);
    out.h = static_cast<int64_t>(p.h);
    out.w = static_cast<int64_t>(p.w);
    out.kh = static_cast<int64_t>(p.kh);
    out.kw = static_cast<int64_t>(p.kw);
    out.hasBias = p.hasBias & 1U;
    out.streamCubeInput = (p.hasBias >> 1) & 1U;
    out.taskCount = static_cast<int64_t>(p.taskCount);
    if constexpr (!AllowHugeGeom) {
        out.layoutMode = static_cast<int64_t>(p.layoutMode);
        out.oh = static_cast<int64_t>(p.oh);
        out.ow = static_cast<int64_t>(p.ow);
        out.stride = static_cast<int64_t>(p.stride);
        out.pad = static_cast<int64_t>(p.pad);
        out.dilation = static_cast<int64_t>(p.dilation);
        out.layoutWidth = static_cast<int64_t>(p.layoutWidth);
        out.layoutHeight = static_cast<int64_t>(p.layoutHeight);
        out.tileRows = static_cast<int64_t>(p.tileRows);
        out.tilesPerRow = static_cast<int64_t>(p.tilesPerRow);
        out.tileWidth = static_cast<int64_t>(p.tileWidth);
    } else {
        if (__builtin_expect(p.layoutMode != DwLayout::kWideGeometry, 1)) {
            out.layoutMode = static_cast<int64_t>(p.layoutMode);
            out.oh = static_cast<int64_t>(p.oh);
            out.ow = static_cast<int64_t>(p.ow);
            out.stride = static_cast<int64_t>(p.stride);
            out.pad = static_cast<int64_t>(p.pad);
            out.dilation = static_cast<int64_t>(p.dilation);
            out.layoutWidth = static_cast<int64_t>(p.layoutWidth);
            out.layoutHeight = static_cast<int64_t>(p.layoutHeight);
            out.tileRows = static_cast<int64_t>(p.tileRows);
            out.tilesPerRow = static_cast<int64_t>(p.tilesPerRow);
            out.tileWidth = static_cast<int64_t>(p.tileWidth);
        } else {
            const uint32_t twShift = (p.oh >> 16) & DwBits::kShiftFieldMask;
            out.layoutMode = DwLayout::kDefault;
            out.layoutWidth = 0;
            out.layoutHeight = 0;
            out.tileRows = static_cast<int64_t>(p.oh & DwBits::kFullHalfWord);
            out.tileWidth = int64_t(1) << twShift;
            out.oh = static_cast<int64_t>(static_cast<uint64_t>(p.ow) | (static_cast<uint64_t>(p.stride) << 32));
            out.ow = static_cast<int64_t>(static_cast<uint64_t>(p.pad) | (static_cast<uint64_t>(p.dilation) << 32));
            out.stride = static_cast<int64_t>(static_cast<uint64_t>(p.layoutWidth) |
                                              (static_cast<uint64_t>(p.layoutHeight) << 32));
            out.pad =
                static_cast<int64_t>(static_cast<uint64_t>(p.tileRows) | (static_cast<uint64_t>(p.tilesPerRow) << 32));
            out.dilation = static_cast<int64_t>(p.tileWidth);
            out.tilesPerRow = ((out.ow - 1LL) >> twShift) + 1LL;
        }
    }
}
#endif
