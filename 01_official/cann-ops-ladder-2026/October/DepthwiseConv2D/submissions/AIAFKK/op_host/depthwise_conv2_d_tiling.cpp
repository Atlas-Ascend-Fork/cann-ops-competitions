/*!
 * \file depthwise_conv2_d_tiling.cpp
 * \brief 先计算通用分块，再按数据类型、核数和片上容量选择可用的专用布局。只下发几何参数和地址偏移。
 */

#include "dw2d_tiling_common.h"
#include "dw2d_tiling_pw.h"
#include "dw2d_tiling_vec.h"
#include "dw2d_tiling_cube.h"

namespace optiling
{
static ge::graphStatus DepthwiseConv2DTilingFuncImpl(gert::TilingContext* context, DepthwiseConv2DTilingData* data)
{
    const auto* x = context->GetInputShape(0);
    const auto* w = context->GetInputShape(1);
    const auto* attrs = context->GetAttrs();
    auto* platform = context->GetPlatformInfo();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (!x || !w || !attrs || !platform || !workspace)
        return ge::GRAPH_FAILED;
    const auto* strideRaw = attrs->GetAttrPointer<int64_t>(0);
    const auto* pad = attrs->GetAttrPointer<int64_t>(1);
    const auto* dilationRaw = attrs->GetAttrPointer<int64_t>(2);
    depthwise::Geometry g{};
    if (!strideRaw || !pad || !dilationRaw ||
        !depthwise::GeometryFor(x->GetStorageShape(), w->GetStorageShape(), *strideRaw, *pad, *dilationRaw, g))
        return ge::GRAPH_FAILED;
    // 全 64-bit TilingData 直传，避免属性归一化误导与 32-bit 上界拒绝；超大属性直接统一路由至 64-bit 安全兜底。
    const int64_t* stride = strideRaw;
    const int64_t* dilation = dilationRaw;
    constexpr int64_t kFastGeomMax = 255LL;
    const bool fastGeomOk = (*stride <= kFastGeomMax && *pad <= kFastGeomMax && *dilation <= kFastGeomMax &&
                             g.oh <= DwLimit::kMaxField12 && g.ow <= DwLimit::kMaxField12);
    const auto* desc = context->GetInputDesc(0);
    if (!desc || (desc->GetDataType() != ge::DT_FLOAT && desc->GetDataType() != ge::DT_FLOAT16))
        return ge::GRAPH_FAILED;
    const auto* b = context->GetOptionalInputShape(2);
    if (b && (b->GetStorageShape().GetDimNum() != 1 || b->GetStorageShape().GetDim(0) != g.c))
        return ge::GRAPH_FAILED;
    platform_ascendc::PlatformAscendC hardware(platform);
    Dw2dTilingCtx ctx{};
    ctx.context = context;
    ctx.data = data;
    ctx.workspace = workspace;
    ctx.desc = desc;
    ctx.b = b;
    ctx.stride = stride;
    ctx.pad = pad;
    ctx.dilation = dilation;
    ctx.g = g;
    ctx.hardware = &hardware;
    ctx.cores = hardware.GetCoreNumAiv();
    hardware.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ctx.ub);
    if (ctx.cores < 1 || ctx.ub < DwTile::kMinUbBytes)
        return ge::GRAPH_FAILED;
    data->n = g.n;
    data->c = g.c;
    data->h = g.h;
    data->w = g.w;
    data->kh = g.kh;
    data->kw = g.kw;
    data->oh = g.oh;
    data->ow = g.ow;
    data->stride = *stride;
    data->pad = *pad;
    data->dilation = *dilation;
    data->hasBias = (b != nullptr);
    // 1. 紧凑小图与 1D 轴向路由
    if (fastGeomOk && TryTilingSmallMapEarly(ctx)) {
        // 只有按输出建表的小图候选才可改为跨通道共表；专用 C16 和 Cube 保留各自分派。
        if (data->layoutMode == kSmallMapOffsetsMode)
            TryTilingGroupWindow(ctx);
        return ge::GRAPH_SUCCESS;
    }
    // 2. 计算通用兜底缓冲基线尺度（7 浮点等价缓冲 + 每 kw 索引 + 16 KiB 栈余量）
    int64_t capacity = DwTile::kInitialWidth;
    const auto required = [&](int64_t size) {
        return uint64_t(4 * size * (g.kw + DwTile::kFloatBuffers) + DwTile::kIndexBytesPerColumn * g.kw +
                        DwTile::kFixedBytes + DwTile::kStackBytes);
    };
    while (capacity > DwTile::kMinSearchWidth && required(capacity) > ctx.ub)
        capacity /= 2;
    if (required(capacity) > ctx.ub)
        return ge::GRAPH_FAILED;
    ctx.vectorCapacity = capacity;
    ctx.outputStride = g.ow <= capacity ? (g.ow + 15) / 16 * 16 : capacity;
    ctx.inputStride = (g.w + 15) / 16 * 16;
    data->tileRows = std::min(g.oh, std::min(capacity / ctx.outputStride, capacity / ctx.inputStride));
    const int64_t needed = data->tileRows * std::max(ctx.outputStride, ctx.inputStride);
    while (capacity > 16 && capacity / 2 >= needed)
        capacity /= 2;
    data->tileWidth = capacity;
    data->tilesPerRow = (g.ow - 1) / capacity + 1;
    const int64_t rowGroups = (g.oh - 1) / data->tileRows + 1;
    data->taskCount = g.n * g.c * rowGroups * data->tilesPerRow;
    data->layoutMode = DwLayout::kDefault;
    data->layoutWidth = 0;
    data->layoutHeight = 0;
    if (!fastGeomOk) {
        workspace[0] = 0;
        context->SetBlockDim(static_cast<uint32_t>(std::min<int64_t>(ctx.cores, data->taskCount)));
        context->SetTilingKey((desc->GetDataType() == ge::DT_FLOAT16)
                                  ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_0)
                                  : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_1));
        return ge::GRAPH_SUCCESS;
    }
    // 3. Pointwise (1x1) 与全空间单输出 OrderedDot
    if (TryTilingPointwise(ctx))
        return ge::GRAPH_SUCCESS;
    if (TryTilingOrderedDot(ctx))
        return ge::GRAPH_SUCCESS;
    // 4. 计算紧凑小图资格谓词并尝试高频 Vector 快径
    const int64_t cores = ctx.cores;
    const uint64_t ub = ctx.ub;
    ctx.denseTinyEligible = (*pad <= 8 && *stride <= 16 && *dilation <= 8 && g.oh * g.ow <= 512 &&
                             (g.h + 2 * (*pad)) * (g.w + 2 * (*pad)) <= (*stride >= 2 ? 6 : 4) * g.oh * g.ow &&
                             g.n * g.c <= cores * 8 && (g.kh * g.kw <= 9 || (*pad == 0 && g.oh * g.ow <= 64)));
    const bool halfType = (desc->GetDataType() == ge::DT_FLOAT16);
    const uint32_t tinyBlock = halfType ? 16 : 8;
    const bool tinyTapFit = g.kh * g.kw <= 81 || (*pad == 0 && g.oh * g.ow <= 64);
    const bool tinyGeom = (data->layoutMode == DwLayout::kDefault) && *pad <= 8 && g.h <= DwLimit::kMaxField12 &&
                          g.h * g.w <= 4096 && g.oh * g.ow <= 1024 && tinyTapFit && *stride <= 16 && *dilation <= 8 &&
                          !(g.h == g.kh && g.w == g.kw && *pad == 0 && g.oh == 1 && g.ow == 1 && g.c < 8) &&
                          (g.n * g.c <= cores * 2 || ctx.denseTinyEligible);
    const uint64_t tinyPaddedElems =
        tinyGeom ? uint64_t(g.h + 2 * (*pad)) * ((g.w + 2 * (*pad) + tinyBlock - 1) / tinyBlock * tinyBlock) : 0;
    const uint64_t tinyOutSpan = tinyGeom ? uint64_t(g.oh * g.ow + 127) / 128 * 128 : 0;
    const uint64_t tinyWeightSpan = uint64_t(g.kh * g.kw + tinyBlock - 1) / tinyBlock * tinyBlock;
    const uint64_t tinyUbReq = (tinyPaddedElems + tinyWeightSpan) * (halfType ? 2 : 4) +
                               tinyOutSpan * (halfType ? 12 : 16) + 16 * 1024 + (b ? 32 : 0);
    ctx.tinyWillTake = tinyGeom && tinyUbReq <= ub;
    ctx.narrowC8 = !ctx.tinyWillTake && desc->GetDataType() == ge::DT_FLOAT && g.kh == 3 && g.kw == 3 && *stride == 2 &&
                   *pad == 1 && *dilation == 1 && g.w == 32 && g.h >= 8 && g.h % 2 == 0 && g.c % 8 == 0 &&
                   g.n * g.c >= 8 * cores;
    const bool preferAicOnly = PreferHalfAicOnlyCube(ctx) || PreferFloatAicOnlyCube(ctx);
    const bool preferHalfCube = preferAicOnly || PreferHalfDownsampleCube(ctx);
    if (preferHalfCube) {
        const auto original = *data;
        if (TryTilingCubeToeplitz(ctx, true, true, preferAicOnly && !PreferHalfDownsampleCube(ctx)))
            return ge::GRAPH_SUCCESS;
        *data = original;
    }
    if (TryTilingEarlyVecFastPaths(ctx))
        return ge::GRAPH_SUCCESS;
    // FP32 下采样的非满 16 列分形优先使用向量奇偶相位，完整分形保留 Cube 的吞吐。
    if (!halfType && *stride == 2 && g.kh == 3 && (g.ow % 16) != 0 && TryTilingAlignedStrideTwo(ctx))
        return ge::GRAPH_SUCCESS;
    if (TryTilingCubeToeplitz(ctx))
        return ge::GRAPH_SUCCESS;
    // 6. 长尾 Vector 专核与全合法形状通用兜底（SCH_MODE_0 / SCH_MODE_1）
    TryTilingPostCubeVecAndFallback(ctx);
    return ge::GRAPH_SUCCESS;
}

// UB 中按输出顺序排列第一组输入坐标。后续 tap 与第一组共享行距和步长。
static void FillSmallMapOffsets(const DepthwiseConv2DTilingData& d, uint32_t elemBytes, uint32_t* offsets)
{
    const uint32_t pitch = SmallMapSeedPitch(d.h, d.w, d.pad, 32 / elemBytes);
    const uint32_t step = static_cast<uint32_t>(d.stride) * elemBytes;
    uint32_t* next = offsets;
    for (int64_t oh = 0; oh < d.oh; ++oh) {
        uint32_t offset = static_cast<uint32_t>(oh) * pitch * step;
        for (int64_t ow = 0; ow < d.ow; ++ow) {
            *next++ = offset;
            offset += step;
        }
    }
    std::fill(next, offsets + d.layoutWidth, 0U);
}

// UB 中的第二块输入区全零；填充位置指向该区，使非有限权重也经过与参考一致的乘法。
static void FillGroupWindowOffsets(const DepthwiseConv2DTilingData& d, uint32_t bytes, uint32_t* output)
{
    const uint32_t zero = static_cast<uint32_t>(d.tileRows * d.tileWidth) * bytes;
    for (int64_t kh = 0; kh < d.kh; ++kh) {
        for (int64_t kw = 0; kw < d.kw; ++kw) {
            auto* row = output + (kh * d.kw + kw) * d.layoutWidth;
            for (int64_t oh = 0; oh < d.oh; ++oh) {
                const auto ih = oh * d.stride + kh * d.dilation - d.pad;
                for (int64_t ow = 0; ow < d.ow; ++ow) {
                    const auto iw = ow * d.stride + kw * d.dilation - d.pad;
                    row[oh * d.ow + ow] = ih >= 0 && ih < d.h && iw >= 0 && iw < d.w
                                              ? static_cast<uint32_t>(ih * d.w + iw) * bytes
                                              : zero;
                }
            }
            std::fill(row + d.oh * d.ow, row + d.layoutWidth, zero);
        }
    }
}

// 根据选中布局附加有效的索引表，并用实际字节数通知运行时。
static ge::graphStatus DepthwiseConv2DTilingFunc(gert::TilingContext* context)
{
    auto* compactOut = context->GetTilingData<DepthwiseConv2DCompact64>();
    if (!compactOut)
        return ge::GRAPH_FAILED;
    DepthwiseConv2DTilingData localData{};
    const ge::graphStatus st = DepthwiseConv2DTilingFuncImpl(context, &localData);
    if (st != ge::GRAPH_SUCCESS)
        return st;
    if (localData.layoutMode == kGroupWindowMode) {
        auto* packet = context->GetTilingData<GroupWindowPacket>();
        if (!packet || !TryPackTiling64(localData, packet->header))
            return ge::GRAPH_FAILED;
        const uint32_t bytes = context->GetInputDesc(0)->GetDataType() == ge::DT_FLOAT16 ? 2U : 4U;
        FillGroupWindowOffsets(localData, bytes, packet->byteOffset);
        context->GetRawTilingData()->SetDataSize(sizeof(packet->header) +
                                                 localData.layoutHeight * localData.layoutWidth * 4U);
        return ge::GRAPH_SUCCESS;
    }
    if (localData.layoutMode == kSmallMapOffsetsMode) {
        auto* packet = context->GetTilingData<DepthwiseConv2DSmallMapPacket>();
        if (packet != nullptr) {
            if (!TryPackTiling64(localData, packet->header))
                return ge::GRAPH_FAILED;
            const uint32_t elemBytes = context->GetInputDesc(0)->GetDataType() == ge::DT_FLOAT16 ? 2 : 4;
            FillSmallMapOffsets(localData, elemBytes, packet->offsets);
            context->GetRawTilingData()->SetDataSize(sizeof(packet->header) + localData.layoutWidth * sizeof(uint32_t));
            return ge::GRAPH_SUCCESS;
        }
        // 只提供基础头部容量的调用方仍可由单平面内核生成相同的坐标。
        localData.layoutMode = DwLayout::kDefault;
    }
    if (!TryPackTiling64(localData, *compactOut))
        return ge::GRAPH_FAILED;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForDepthwiseConv2D(gert::TilingParseContext*)
{
    return ge::GRAPH_SUCCESS;
}

struct DepthwiseConv2DCompileInfo {};

IMPL_OP_OPTILING(DepthwiseConv2D)
    .Tiling(DepthwiseConv2DTilingFunc)
    .TilingParse<DepthwiseConv2DCompileInfo>(TilingParseForDepthwiseConv2D);
} // namespace optiling
