#include <algorithm>
#include "confusion_mul_grad_attributes.h"
#include "op_common/op_host/util/platform_util.h"
#include "register/op_def_registry.h"
#include "../op_kernel/confusion_mul_grad_tiling_data.h"
#include "../op_kernel/confusion_mul_grad_tiling_key.h"

namespace optiling {

static uint32_t DivUp(uint32_t count, uint32_t width)
{
    return (count + width - 1) / width;
}

static uint32_t RoundUp(uint32_t count, uint32_t width)
{
    return DivUp(count, width) * width;
}

static uint32_t WarmBlockDim(uint32_t active, uint32_t cores)
{
    const uint32_t target = std::max(active, DivUp(cores, 5U));
    return std::min(cores, (target + 1U) & ~1U);
}

static uint64_t OutputCacheBudget(uint64_t l2)
{
    constexpr uint64_t Reserve = 2ULL * 1024ULL * 1024ULL;
    return (l2 > Reserve) ? (l2 - Reserve) : (l2 / 16ULL * 15ULL);
}

static uint64_t PackFast(uint32_t per, uint32_t rem, uint32_t workers, uint32_t pitch, uint32_t extra = 0)
{
    return static_cast<uint64_t>(per) |
           (static_cast<uint64_t>(rem) << 20) |
           (static_cast<uint64_t>(workers) << 28) |
           (static_cast<uint64_t>(pitch) << 36) |
           (static_cast<uint64_t>(extra) << 52);
}

// A template selected by the compiler may have tiling key zero.
constexpr uint64_t NoFastSchedule = UINT64_MAX;

static uint64_t PickFastSchedule(ConfusionMulGradTilingData &data, uint64_t ub, uint64_t l2,
                                 uint32_t cores, bool half, uint32_t &scheduleMode, uint64_t &wsBytes)
{
    constexpr uint32_t FloatLanes = 64;
    constexpr uint32_t SumLanes = 16;
    constexpr uint32_t Leaf = SumLanes * SumLanes;
    constexpr uint32_t Node = Leaf * SumLanes;
    constexpr uint32_t SliceRows = 8;
    constexpr uint32_t SdkReserve = 2048;
    constexpr uint32_t FastReserve = 4096;
    const uint32_t rows = data.rows, cols = data.cols, total = rows * cols;
    const uint64_t ubAvail = ub > FastReserve ? ub - FastReserve : 0ULL;
    scheduleMode = 0;
    wsBytes = 0;

    if (data.reduction == CmgReduction::Identity) return NoFastSchedule;

    // Route 1A: Zero-tiling-read FP32 row grid (1..8 rows x 16/32/48/64 cols), single active core.
    if (data.reduction == CmgReduction::Rows && !half &&
        rows >= 1U && rows <= SliceRows && cols <= FloatLanes && (cols % SumLanes) == 0U &&
        12ULL * rows * cols + 1024ULL + SdkReserve <= ubAvail) {
        // Give a short row invocation enough blocks to revisit the instruction
        // working set across the available AIVs, including uneven core counts.
        data.workers = WarmBlockDim(1U, cores);
        const uint32_t geometry = (rows - 1U) * CmgShortFloatGroupsPerVector + cols / SumLanes - 1U;
        return GET_TPL_TILING_KEY(CMG_SHORT_FLOAT_KEY_BEGIN + geometry);
    }

    // Route 1B: Fallback pure-AIV FP32 row reduction for 32B-aligned rows with cols <= 64.
    if (data.reduction == CmgReduction::Rows && !half && cols <= FloatLanes && (cols % 8U) == 0U) {
        const uint32_t floatsPerRow = 3U * cols + 8U;
        const uint32_t ubFloats = static_cast<uint32_t>(ubAvail / sizeof(float));
        const uint32_t maxBatch = std::min(255U, ubFloats / floatsPerRow);
        const uint32_t workers = std::min(cores, std::min(rows, DivUp(total * sizeof(float), 4096U)));
        const uint32_t per = rows / workers;
        const uint32_t rem = rows % workers;
        const uint32_t maxRows = per + (rem != 0U ? 1U : 0U);
        if (maxRows <= maxBatch) {
            data.workers = workers;
            data.fastPack = PackFast(per, rem, workers, cols);
            return GET_TPL_TILING_KEY(CMG_FAST_SMALL_ROWS_FP32);
        }
    }

    // Route 2A: Zero-tiling-read FP16 aligned-leaf grid (cols in {256, 512, 768, 1024}, 8 rows/core).
    if (data.reduction == CmgReduction::Rows && half && cols >= Leaf && cols <= 4U * Leaf &&
        (cols % Leaf) == 0U) {
        const uint32_t leaves = cols / Leaf;
        const uint32_t blocks = DivUp(rows, CmgLeafRowTile);
        const uint32_t tail = (rows % CmgLeafRowTile == 0U) ? CmgLeafRowTile : (rows % CmgLeafRowTile);
        const uint64_t ubBytes = 6ULL * CmgLeafRowTile * cols + 8ULL * 128U * sizeof(float) + 1024ULL + SdkReserve;
        if (blocks <= cores && ubBytes <= ubAvail) {
            data.workers = blocks;
            const uint32_t geometry = (leaves - 1U) * CmgLeafRowTile + (tail - 1U);
            return GET_TPL_TILING_KEY(CMG_LEAF_KEY_BEGIN + geometry);
        }
    }

    // Route 2B-1: Asymmetric 2-active-core (1Z+1Y) pure-AIV 1D-contiguous ragged FP16 rows (rows <= 32, 64 < cols < 128, tail < 50).
    if (data.reduction == CmgReduction::Rows && half && cores >= 2U &&
        rows >= 1U && rows <= 4U * SliceRows && total >= 1024U &&
        cols > FloatLanes && cols < 2U * FloatLanes && (cols & 63U) < 50U) {
        const uint64_t countPad = RoundUp(total, 128U);
        const uint64_t ubBytes = 2ULL * (countPad + 80ULL) * sizeof(uint16_t) +
                                 (rows * 64ULL + 128ULL) * sizeof(float) + 2048ULL + SdkReserve;
        if ((countPad >> 7U) <= 255ULL && ubBytes <= ubAvail) {
            data.workers = WarmBlockDim(2U, cores);
            return GET_TPL_TILING_KEY(CMG_FAST_RAGGED_ROWS_FP16);
        }
    }

    // Route 2B: General pure-AIV 1D FP16 row reduction (widening FMA for 64-aligned, contig fold for ragged).
    if (data.reduction == CmgReduction::Rows && half) {
        if ((cols & 63U) == 0U) {
            if ((cols >> 4U) <= 255U) {
                const uint32_t workers =
                    std::min(cores, std::min(rows, DivUp(total * static_cast<uint32_t>(sizeof(uint16_t)), 8192U)));
                const uint32_t per = rows / workers;
                const uint32_t rem = rows % workers;
                const uint32_t maxRows = per + (rem != 0U ? 1U : 0U);
                const uint64_t accBytes = ((cols > FloatLanes) ? 128ULL : 64ULL) * maxRows * sizeof(float);
                const uint64_t ubBytes = 6ULL * maxRows * cols + accBytes + 2048ULL + SdkReserve;
                if (maxRows <= 255U && ubBytes <= ubAvail) {
                    data.workers = workers;
                    data.fastPack = PackFast(per, rem, workers, cols);
                    return GET_TPL_TILING_KEY(CMG_FAST_ROWS_FP16);
                }
            }
        } else if (rows <= 32U * cores) {
            const uint32_t workers =
                std::min(cores, std::min(rows, DivUp(total * static_cast<uint32_t>(sizeof(uint16_t)), 640U)));
            const uint32_t per = rows / workers;
            const uint32_t rem = rows % workers;
            const uint32_t maxRows = per + (rem != 0U ? 1U : 0U);
            const uint64_t countPad = RoundUp(maxRows * cols, 16U);
            const uint64_t ubBytes =
                (3ULL * countPad + 192ULL) * sizeof(uint16_t) + maxRows * 64ULL * sizeof(float) + 2048ULL + SdkReserve;
            if (maxRows <= 255U && ubBytes <= ubAvail) {
                data.workers = workers;
                data.fastPack = PackFast(per, rem, workers, cols);
                return GET_TPL_TILING_KEY(CMG_FAST_ROWS_FP16);
            }
        }
    }

    // Route 3: Pure-AIV 32B-aligned 1D FP32 56-lane dual-pass phase-fold row reduction (16 rows/core).
    if (data.reduction == CmgReduction::Rows && !half &&
        cols >= 4U * 56U && cols < 2U * Leaf && (cols % 8U) == 7U && (cols % SumLanes) != 0U) {
        constexpr uint32_t RowSlots16 = 16U;
        const uint32_t activeWorkers = DivUp(rows, RowSlots16);
        const uint64_t ubBytes =
            (3ULL * (static_cast<uint64_t>(RowSlots16) * cols + 128ULL) + 2816ULL) * sizeof(float) + SdkReserve;
        if (activeWorkers <= cores && ubBytes <= ubAvail) {
            data.workers = activeWorkers;
            return GET_TPL_TILING_KEY(CMG_FAST_ROWS_FP32);
        }
    }

    // Route 4A: Zero-tiling-read 9-active-core pure-AIV asymmetric 1D-contiguous FP32 column reduction (cols == 64, 32 <= rows <= 63).
    if (data.reduction == CmgReduction::Columns && !half && cols == FloatLanes &&
        cores >= 9U && rows >= 2U * SumLanes && rows < 4U * SumLanes &&
        8ULL * rows * cols + 1024ULL + SdkReserve <= ubAvail) {
        data.workers = WarmBlockDim(9U, cores);
        return GET_TPL_TILING_KEY(CMG_COLUMN_KEY_BEGIN + (rows - 2U * SumLanes));
    }

    // Route 4B: General 1-core 1-tile FP32 column reduction for UB-resident shapes.
    if (data.reduction == CmgReduction::Columns && !half && rows >= 2U && (cols % 8U) == 0U &&
        12ULL * rows * cols + 1024ULL + SdkReserve <= ubAvail) {
        data.workers = 1U;
        return GET_TPL_TILING_KEY(CMG_FAST_COLS_FP32);
    }

    // Route 5: Asymmetric pure-AIV UB-resident FP16 full reduction (Core 0 reduces Z, Cores 1..K compute Y).
    if (data.reduction == CmgReduction::All && half && cores >= 2U && total >= 6144U &&
        4ULL * (static_cast<uint64_t>(total) + 256ULL) + 4096ULL * sizeof(float) + 4096ULL <= ubAvail) {
        const uint32_t yWorkers =
            std::min(cores - 1U, std::max(1U, DivUp(total * static_cast<uint32_t>(sizeof(uint16_t)), 3072U)));
        data.workers = WarmBlockDim(1U + yWorkers, cores);
        return GET_TPL_TILING_KEY(CMG_FAST_ALL_FP16);
    }

    if (data.reduction != CmgReduction::Rows) return NoFastSchedule;

    // Large streaming row paths (P7..P15).
    if (half && cols >= FloatLanes && cols < Leaf) {
        constexpr uint32_t OwnerRows = 128 / sizeof(uint16_t);
        constexpr uint32_t MaxHalfMulElements = 128U * 255U;
        const uint32_t largestOwner = DivUp(DivUp(rows, OwnerRows), cores) * OwnerRows;
        const uint32_t smallestOwner = rows / (OwnerRows * cores) * OwnerRows;
        for (uint32_t batch = 2U * OwnerRows; batch >= SliceRows; batch -= SliceRows) {
            const uint32_t elements = RoundUp(batch * cols, 128U) + FloatLanes;
            const uint64_t ubNeeded = 10ULL * elements + static_cast<uint64_t>(batch) * 256ULL + 2560ULL + SdkReserve;
            if (elements <= MaxHalfMulElements && ubNeeded <= ub &&
                smallestOwner >= 4U * batch && largestOwner >= batch) {
                data.workers = cores;
                data.rowsPerTile = batch;
                data.tileElements = elements;
                return GET_TPL_TILING_KEY(CMG_STREAM_HALF_ROWS);
            }
        }
    }

    const uint32_t streamWorkers = std::min(cores, rows);
    const uint32_t rowsPerWorker = rows / streamWorkers;
    const uint64_t traffic = 4ULL * total * (half ? sizeof(uint16_t) : sizeof(float));
    const bool streamsThroughCache = traffic > (l2 ? l2 : 8 * ub * cores);
    const uint32_t vectorTile = FloatLanes * 255;
    constexpr uint32_t StreamScratch = SdkReserve + 4 * 128;
    if (ub <= StreamScratch || rowsPerWorker < SliceRows) return NoFastSchedule;

    if (cols % Leaf == 0 && cols <= Node) {
        if (half && cols < Node) {
            const uint32_t fmaScratch = SdkReserve + (streamsThroughCache ? 8192U : 4096U);
            const uint64_t rowBytes = streamsThroughCache
                ? (10ULL * cols + 1024ULL)
                : (12ULL * cols + 8ULL * 256ULL);
            const uint32_t maxMulRows = 255U / (cols >> 7U);
            uint32_t batch = std::min<uint64_t>(SliceRows, std::min<uint64_t>(maxMulRows,
                (ub - fmaScratch) / rowBytes));
            if (!streamsThroughCache && rowsPerWorker >= 16U && rowsPerWorker <= 64U) {
                batch = std::min<uint32_t>(4U, batch);
            }
            while (!streamsThroughCache && batch > 1U) {
                const uint64_t cap = static_cast<uint64_t>(batch) * cols;
                const uint64_t sb = RoundUp(static_cast<uint32_t>(cap * 6ULL + 512U), 512U);
                const uint64_t needUb = 2ULL * sb + static_cast<uint64_t>(batch) * 8U * 256ULL + 2048ULL + SdkReserve;
                if (needUb <= ub) break;
                --batch;
            }
            if (batch != 0U && rowsPerWorker >= 3U * batch) {
                data.workers = streamWorkers;
                data.rowsPerTile = batch;
                data.tileElements = batch * cols;
                data.cachedOutputRows = streamsThroughCache
                    ? std::min<uint64_t>(rows, OutputCacheBudget(l2) / (cols * sizeof(uint16_t)))
                    : 0U;
                return streamsThroughCache ? GET_TPL_TILING_KEY(CMG_DOUBLE_PARTNER_HALF)
                                           : GET_TPL_TILING_KEY(CMG_DOUBLE_INPUT_HALF);
            }
        }
        const uint32_t elementBytes = !half ? 20 : streamsThroughCache ? 22 : 20;
        const uint32_t effectiveScratch = !half ? (SdkReserve + 4608U) : StreamScratch;
        const uint32_t batch = std::min<uint64_t>(SliceRows,
            std::min<uint64_t>(vectorTile / cols, (ub - effectiveScratch) / (elementBytes * cols)));
        if (batch != 0 && rowsPerWorker >= 4 * batch && (half || streamsThroughCache)) {
            data.workers = streamWorkers;
            data.rowsPerTile = batch;
            data.tileElements = batch * cols;
            if (!half) {
                data.cachedOutputRows = std::min<uint64_t>(rows, OutputCacheBudget(l2) / (cols * sizeof(float)));
                return GET_TPL_TILING_KEY(CMG_ALIGNED_FLOAT_STREAM);
            }
            return streamsThroughCache ? GET_TPL_TILING_KEY(CMG_DOUBLE_PARTNER_HALF)
                                        : GET_TPL_TILING_KEY(CMG_DOUBLE_INPUT_HALF);
        }
    }
    if (!half && cols > Node && cols % Node == 0 && streamsThroughCache &&
        6ULL * Node * sizeof(float) + StreamScratch <= ub) {
        const uint32_t longTile =
            (cols % (2U * Node) == 0U && 5ULL * (2U * Node) * sizeof(float) + 8192ULL <= ub)
            ? (2U * Node) : Node;
        data.workers = streamWorkers;
        data.tileElements = longTile;
        data.cachedOutputRows = std::min<uint64_t>(rows, OutputCacheBudget(l2) / (cols * sizeof(float)));
        return GET_TPL_TILING_KEY(CMG_LONG_FLOAT_STREAM);
    }
    const uint32_t remainder = cols % SumLanes;
    const uint32_t resident = RoundUp(cols, Leaf);
    if (!half && cols > 2 * Leaf && remainder != 0 && remainder < 4 &&
        traffic >= 4 * ub && resident <= 2 * Node &&
        6ULL * resident * sizeof(float) + StreamScratch <= ub) {
        data.workers = streamWorkers;
        data.tileElements = resident;
        const uint32_t pairStride = RoundUp(2U * cols + 64U, 128U);
        const uint64_t pairUb = 5ULL * pairStride * sizeof(float) + 12288ULL + SdkReserve;
        if (rowsPerWorker >= 8U && pairUb <= ub) {
            data.rowsPerTile = 2U;
            data.tileElements = pairStride;
        }
        data.bypassInputCache = (l2 != 0 && traffic >= l2 / 2ULL) ? 1U : 0U;
        return GET_TPL_TILING_KEY(CMG_RAGGED_FLOAT_STREAM);
    }
    return NoFastSchedule;
}

static ge::graphStatus ConfusionMulGradTilingFunc(gert::TilingContext *context)
{
    const auto *input = context->GetInputShape(0);
    const auto *desc = context->GetInputDesc(0);
    auto *platformInfo = context->GetPlatformInfo();
    auto *data = context->GetTilingData<ConfusionMulGradTilingData>();
    auto *workspace = context->GetWorkspaceSizes(1);
    uint32_t axes;
    if (!input || !desc || !platformInfo || !data || !workspace || !cmg::ReadAxes(context->GetAttrs(), axes)) {
        return ge::GRAPH_FAILED;
    }
    const auto &shape = input->GetStorageShape();
    if (shape.GetDimNum() != 2) return ge::GRAPH_FAILED;
    const int64_t m = shape.GetDim(0), n = shape.GetDim(1);
    if (m <= 0 || n <= 0 || m > 65536 || n > 65536 || m * n > (1LL << 27)) return ge::GRAPH_FAILED;
    const auto dtype = desc->GetDataType();
    if (dtype != ge::DT_FLOAT16 && dtype != ge::DT_FLOAT) return ge::GRAPH_FAILED;

    platform_ascendc::PlatformAscendC platform(platformInfo);
    uint64_t ub = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    const uint32_t cores = platform.GetCoreNumAiv();
    constexpr uint32_t ScratchAndSdkBytes = 12288;
    if (cores == 0 || ub <= ScratchAndSdkBytes) return ge::GRAPH_FAILED;

    const bool half = dtype == ge::DT_FLOAT16;
    const uint32_t rows = static_cast<uint32_t>(m), cols = static_cast<uint32_t>(n);
    const uint32_t total = rows * cols;
    const uint32_t alignment = half ? 16 : 8;
    CmgReduction plan = axes == 1 ? CmgReduction::Columns : (axes == 2 ? CmgReduction::Rows : CmgReduction::All);
    if (((axes & 1) == 0 || rows == 1) && ((axes & 2) == 0 || cols == 1)) plan = CmgReduction::Identity;

    const uint32_t bytesPerElement = half ? 14 : 12;
    const uint32_t rowPitch = DivUp(cols, alignment) * alignment;
    uint32_t columnWidth = 128;
    if (plan == CmgReduction::Columns && rows >= 4 * alignment && rowPitch >= 256 && rowPitch <= 2304) {
        const uint32_t rowScratch = ScratchAndSdkBytes + 4 * sizeof(float) * (rowPitch - 128U);
        const uint32_t fourRows = DivUp(4 * rowPitch, 128) * 128;
        if (ub >= rowScratch + fourRows * bytesPerElement) columnWidth = rowPitch;
    }
    const uint32_t scratch = ScratchAndSdkBytes + 4 * sizeof(float) * (columnWidth - 128U);
    if (ub <= scratch) return ge::GRAPH_FAILED;
    const uint32_t available = static_cast<uint32_t>((ub - scratch) / bytesPerElement) / 128 * 128;
    const uint32_t tile = plan == CmgReduction::All && total <= available
        ? std::max(std::min(12288U, available), DivUp(total, 128) * 128)
        : std::min(12288U, available);
    if (tile < 128) return ge::GRAPH_FAILED;
    if (plan == CmgReduction::Rows && !half && cols > tile && tile < 4096) return ge::GRAPH_FAILED;

    uint32_t jobs = DivUp(total, tile);
    if (plan == CmgReduction::Rows) {
        jobs = DivUp(rows, half && cols <= ShortRowWidth ? ShortHalfRowGroup : alignment);
    } else if (plan == CmgReduction::Columns) {
        jobs = DivUp(rows, alignment);
    }
    if (plan == CmgReduction::Columns) jobs = std::min(jobs, tile / 128);
    if (plan != CmgReduction::Rows && total <= 16384) jobs = 1;
    const uint32_t workers = std::min(cores, jobs);
    const bool merge = workers > 1 && (plan == CmgReduction::Columns || plan == CmgReduction::All);
    const uint32_t partialPitch = plan == CmgReduction::Columns ? DivUp(cols, 128) * 128 : 128;

    uint64_t l2 = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, l2);
    *data = {rows, cols, 0ULL, workers, tile, partialPitch, plan, columnWidth, 0, 0, 0};
    uint32_t fastSched = 0;
    uint64_t fastWs = 0;
    const uint64_t fastKey = PickFastSchedule(*data, ub, l2, cores, half, fastSched, fastWs);
    if (fastKey != NoFastSchedule) {
        context->SetBlockDim(data->workers);
        context->SetScheduleMode(fastSched);
        context->SetTilingKey(fastKey);
        workspace[0] = (fastWs != 0ULL) ? (platform.GetLibApiWorkSpaceSize() + fastWs) : 0ULL;
        return ge::GRAPH_SUCCESS;
    }
    if (!half && plan == CmgReduction::All && merge) {
        const uint32_t pipelineTile =
            ub > 10240U ? std::min(7168U, static_cast<uint32_t>((ub - 10240U) / (6U * sizeof(float))) / 1024U * 1024U)
                        : 0U;
        if (pipelineTile >= 1024U && total / workers >= 4U * pipelineTile) {
            data->tileElements = pipelineTile;
            data->bypassInputCache = l2 != 0 && 3ULL * total * sizeof(float) >= l2;
            data->cachedOutputRows = static_cast<uint32_t>(std::min<uint64_t>(total, OutputCacheBudget(l2) / sizeof(float)));
            context->SetBlockDim(workers);
            context->SetScheduleMode(1);
            workspace[0] = platform.GetLibApiWorkSpaceSize() + 511ULL + 4ULL * workers * partialPitch;
            context->SetTilingKey(GET_TPL_TILING_KEY(CMG_STREAM_FLOAT_SUM));
            return ge::GRAPH_SUCCESS;
        }
    }
    if (plan == CmgReduction::Columns && merge && rowPitch == columnWidth) {
        const bool gatherContig = half && (cols != rowPitch);
        uint32_t colBatch = 0U;
        uint32_t slotElems = 0U;
        if (gatherContig) {
            const uint32_t phaseStride = RoundUp(cols + alignment, alignment);
            const uint64_t perRowBytes = 6ULL * cols * sizeof(uint16_t) + static_cast<uint64_t>(phaseStride) * sizeof(float);
            const uint64_t colReserve = static_cast<uint64_t>(ScratchAndSdkBytes) + 4096ULL + 12ULL * alignment * sizeof(uint16_t);
            constexpr uint32_t maxColBatch = 5U;
            colBatch = ub > colReserve
                ? std::min(maxColBatch, static_cast<uint32_t>((ub - colReserve) / perRowBytes))
                : 0U;
            slotElems = RoundUp(colBatch * cols + 2U * alignment, alignment);
        } else {
            const uint64_t colReserve = 8192ULL + static_cast<uint64_t>(rowPitch) * sizeof(float);
            const uint64_t inputPairBytes = 6ULL * rowPitch * (half ? sizeof(uint16_t) : sizeof(float));
            colBatch = ub > colReserve
                ? std::min(32U, static_cast<uint32_t>((ub - colReserve) / inputPairBytes))
                : 0U;
            slotElems = colBatch * rowPitch;
        }
        const uint32_t minOwned = rows / workers;
        if (colBatch >= 2U && minOwned >= 4U * colBatch &&
            static_cast<uint64_t>(workers) * 128ULL * sizeof(float) <= 2ULL * slotElems * (half ? 2ULL : 4ULL)) {
            data->tileElements = slotElems;
            data->rowsPerTile = colBatch;
            data->bypassInputCache = (l2 != 0 && 4ULL * total * (half ? 2ULL : 4ULL) >= l2 / 2ULL) ? 1U : 0U;
        }
    }
    context->SetBlockDim(workers);
    context->SetScheduleMode(merge ? 1 : 0);
    workspace[0] = merge ? platform.GetLibApiWorkSpaceSize() + 511ULL + 4ULL * workers * partialPitch : 0;
    if (merge) {
        context->SetTilingKey(half ? GET_TPL_TILING_KEY(CMG_HALF_MERGE) : GET_TPL_TILING_KEY(CMG_FLOAT_MERGE));
    } else {
        context->SetTilingKey(half ? GET_TPL_TILING_KEY(CMG_HALF_LOCAL) : GET_TPL_TILING_KEY(CMG_FLOAT_LOCAL));
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ParseConfusionMulGrad(gert::TilingParseContext *)
{
    return ge::GRAPH_SUCCESS;
}

struct ConfusionMulGradCompileInfo {};
IMPL_OP_OPTILING(ConfusionMulGrad).Tiling(ConfusionMulGradTilingFunc)
    .TilingParse<ConfusionMulGradCompileInfo>(ParseConfusionMulGrad);

} // namespace optiling
