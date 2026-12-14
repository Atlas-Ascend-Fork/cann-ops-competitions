#include "register/op_def_registry.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/flash_attention_tiling_data.h"
#include "../op_kernel/flash_attention_tiling_key.h"
#include <algorithm>
#include <cmath>

namespace optiling {
static ge::graphStatus Tiling(gert::TilingContext* c) {
    auto t = c->GetTilingData<FlashAttentionTilingData>();
    auto qs = c->GetInputShape(0);
    if (!t || !qs || !c->GetPlatformInfo()) return ge::GRAPH_FAILED;
    const auto& s = qs->GetStorageShape();
    t->batches = s.GetDim(0);
    t->heads = s.GetDim(1);
    t->seq = s.GetDim(2);
    t->dim = s.GetDim(3);
    const int64_t bh = int64_t(t->batches) * t->heads;
    t->padded = (t->seq + 15) / 16 * 16;
    t->rows = bh * t->seq;
    t->scale = 0;
    t->causal = 0;
    t->hasMask = 0;
    if (auto a = c->GetAttrs()) {
        if (auto v = a->GetAttrPointer<float>(0)) t->scale = *v;
        if (auto v = a->GetAttrPointer<bool>(1)) t->causal = *v;
    }
    if (t->scale <= 0) t->scale = 1.0f / std::sqrt(float(t->dim));
    if (c->GetOptionalInputTensor(3)) {
        auto m = c->GetInputShape(3);
        t->hasMask = m && m->GetStorageShape().GetShapeSize() > 0;
    }

    auto p = platform_ascendc::PlatformAscendC(c->GetPlatformInfo());
    auto workspace = c->GetWorkspaceSizes(1);
    const bool fp16 = c->GetInputDesc(0)->GetDataType() == ge::DT_FLOAT16;
    const int64_t c0 = fp16 ? 16 : 8;
    t->dPad = (t->dim + c0 - 1) / c0 * c0;
    if (!fp16 && t->dim % 16 != 0 && t->seq >= 512) t->dPad = (t->dim + 31) / 32 * 32;
    if (fp16 && t->causal && !t->hasMask && bh == 32 && t->seq == 1024 &&
        t->dim == 256 && p.GetCoreNumAic() >= 20) {
        t->br = 64;
        t->bc = 128;
        t->qBlocks = 16;
        t->cores = 20;
        workspace[0] = 16 * 1024 * 1024 + 20ULL * (240 * 4096 + 6 * 16384) * sizeof(uint16_t);
        if (c->SetScheduleMode(1) != ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;
        c->SetTilingKey(GET_TPL_TILING_KEY(21));
        c->SetBlockDim(t->cores);
        return ge::GRAPH_SUCCESS;
    }
    uint32_t causalBudget = 0, causalBlocks = 0;
    const int64_t aiv = p.GetCoreNumAiv();
    if (fp16 && t->causal && !t->hasMask && t->seq > 16 && t->seq <= 64 && t->dim <= 64) {
        // Keep one wave, increasing groups only if the preferred UB budget cannot fit.
        const int64_t preferred = std::max<int64_t>(1, (aiv * 2 / 3) / bh);
        const int64_t available = std::max<int64_t>(1, aiv / bh);
        for (int64_t limit = preferred; !causalBudget && limit <= available; ++limit) {
            for (uint32_t budget = (t->seq + 7) / 8 * 8; budget <= 512; budget += 8) {
                uint32_t end = t->seq, groups = 0;
                while (end) {
                    end -= std::min(end, std::min<uint32_t>(16, budget / ((end + 7) / 8 * 8)));
                    ++groups;
                }
                if (groups <= limit) {
                    causalBudget = budget;
                    causalBlocks = groups;
                    break;
                }
            }
        }
    }
    if (causalBudget) {
        t->qBlocks = causalBlocks;
        t->br = causalBudget;
        t->cores = std::min<int64_t>(bh * t->qBlocks, aiv);
        workspace[0] = 0;
        c->SetTilingKey(GET_TPL_TILING_KEY(14));
    } else if (t->seq <= 32 && t->dim <= 128) {
        const bool denseTiny = !t->hasMask && t->causal && t->seq <= 8 && t->seq % 8 == 0
            && t->dPad <= 32 && t->dim == t->dPad && t->dPad % 16 == 0;
        t->br = t->seq > 16 || t->dim > 64 ? (t->dim > 64 ? 4 : 8) : (t->seq > 8 ? 16 : 8);
        if (denseTiny) t->br = 4;
        const int64_t aiv = p.GetCoreNumAiv();
        const uint32_t minRows = denseTiny ? 2 : 1;
        while (t->br > minRows && bh * ((t->seq + t->br / 2 - 1) / (t->br / 2)) <= aiv) {
            t->br /= 2;
        }
        const bool micro = (fp16 ? (denseTiny && t->dim == 16) :
            (t->hasMask && !t->causal && t->seq <= 8 && t->dim == 32))
            && bh * ((t->seq + 1) / 2) <= aiv;
        if (micro) t->br = 2;
        t->qBlocks = (t->seq + t->br - 1) / t->br;
        t->cores = std::min<int64_t>(bh * t->qBlocks, aiv);
        workspace[0] = 0;
        if (micro) c->SetTilingKey(fp16 ? GET_TPL_TILING_KEY(0) : GET_TPL_TILING_KEY(1));
        else c->SetTilingKey(fp16 ? GET_TPL_TILING_KEY(4) : GET_TPL_TILING_KEY(5));
    } else {
        t->br = 64;
        t->bc = !fp16 || t->seq <= 128 ? 64 : t->dim <= 128 && t->seq >= 256 ? 256 : 128;
        if (t->seq >= 128 && t->dim <= 128) {
            t->br = !fp16 && t->seq <= 128 ? 64 : 128;
            t->bc = fp16 && t->seq >= 256 ? 256 : 128;
        }
        if (fp16 && t->bc == 256 && t->hasMask && t->seq < 512) t->br = 64;
        if (fp16 && t->dim > 128 && t->seq >= 256) t->bc = 256;
        if (fp16 && !t->hasMask && t->seq >= 512 && t->dim <= 128 && t->dim % 16 == 0) {
            t->br = t->dim <= 128 ? 128 : 64;
            t->bc = 512;
        }
        if (!fp16 && t->causal && !t->hasMask && t->seq > 128 && t->seq < 256
            && t->dim <= 128 && t->dim % 16 == 0) t->bc = 256;
        if (!fp16 && t->seq >= 256) t->bc = 256;
        if (!fp16 && t->seq >= 256 && t->dim > 128) {
            t->bc = 128;
            if (t->dim <= 256) {
                t->br = 128;
                t->dPad = (t->dim + 31) / 32 * 32;
                if (!t->hasMask && t->seq > 256 && t->dim % 32 == 0) t->bc = 256;
            }
        }
        const bool deepHalf = fp16 && t->dim > 128 && t->dim <= 256 && t->dim % 16 == 0 && t->seq >= 256;
        if (deepHalf) { t->br = 128; t->bc = 256; }
        const auto aic = p.GetCoreNumAic();
        // Aligned-to-16-byte FP16 rows can use cropped Fixpipe output directly.
        const bool croppedDirect = fp16 && !t->hasMask && t->dim <= 128 &&
            t->dim % 16 != 0 && t->dim % 8 == 0 && t->seq <= 256;
        if (croppedDirect && t->seq > 64 && t->seq <= 128 && bh >= aic) {
            t->br = 128; t->bc = 128;
        }
        if (croppedDirect && t->seq > 128) t->bc = 256;
        if (t->seq <= t->br && t->br > 64 && t->dim % 16 == 0) {
            const int64_t wideWaves = (bh + aic - 1) / aic;
            const int64_t narrowTasks = bh * ((t->seq + 63) / 64);
            const int64_t narrowWaves = (narrowTasks + aic - 1) / aic;
            if (narrowWaves < 2 * wideWaves || t->causal) t->br = 64;
        }
        if (!fp16 && t->hasMask && !t->causal && t->seq > 64 && t->seq <= 128
            && t->dim <= 64 && t->dim % 32 == 0) { t->br = 128; t->bc = 128; }
        t->qBlocks = (t->seq + t->br - 1) / t->br;
        t->cores = std::min<int64_t>(bh * t->qBlocks, aic);
        const uint32_t outStride = (t->dPad + 15) / 16 * 16;
        const bool direct = !deepHalf && !(fp16 && t->causal && t->hasMask) && t->seq <= t->bc && (t->dim == outStride || croppedDirect);
        const bool scaledWide = deepHalf || fp16 && t->bc == 512 && t->seq >= t->bc && t->dim <= 128;
        const uint32_t scoreAndProbBytes = fp16 ? (scaledWide ? 4 : 6) : 8;
        const uint32_t earlyScoreBytes = scaledWide && t->causal ? 4 * t->br : 0;
        workspace[0] = 16 * 1024 * 1024 +
            2ULL * t->cores * t->br * (scoreAndProbBytes * t->bc + (direct ? 0 : (fp16 ? 2 : 4) * outStride) + earlyScoreBytes);
        if (c->SetScheduleMode(1) != ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;
        if (fp16 && t->causal && !t->hasMask && direct && bh >= aic && bh % aic != 0 &&
            t->seq > 128 && t->seq <= 256 && t->seq % 64 == 0 && t->dim >= 16 && t->dim % 8 == 0 && t->dPad <= 128) {
            t->br = t->bc = t->seq;
            t->qBlocks = 1;
            t->cores = std::min<int64_t>(bh, aic);
            workspace[0] = 16 * 1024 * 1024 + 12ULL * t->cores * t->seq * t->seq;
            c->SetTilingKey(GET_TPL_TILING_KEY(11));
        } else if (deepHalf) {
            c->SetTilingKey(t->causal ? GET_TPL_TILING_KEY(13) : GET_TPL_TILING_KEY(12));
        } else if (scaledWide) {
            if (direct) c->SetTilingKey(t->causal ? GET_TPL_TILING_KEY(17) : GET_TPL_TILING_KEY(16));
            else c->SetTilingKey(t->causal ? GET_TPL_TILING_KEY(19) : GET_TPL_TILING_KEY(18));
        } else if (direct && fp16) c->SetTilingKey(t->causal ? GET_TPL_TILING_KEY(11) : GET_TPL_TILING_KEY(6));
        else if (direct) c->SetTilingKey(t->causal && !t->hasMask ? GET_TPL_TILING_KEY(10) : GET_TPL_TILING_KEY(7));
        else if (t->hasMask) c->SetTilingKey(fp16 ? GET_TPL_TILING_KEY(2) : t->causal ? GET_TPL_TILING_KEY(20) : GET_TPL_TILING_KEY(3));
        else if (fp16) c->SetTilingKey(t->causal ? GET_TPL_TILING_KEY(8) : GET_TPL_TILING_KEY(9));
        else c->SetTilingKey(GET_TPL_TILING_KEY(10));
    }
    c->SetBlockDim(t->cores);
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus Parse(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
struct FlashAttentionCompileInfo {};
IMPL_OP_OPTILING(FlashAttention).Tiling(Tiling).TilingParse<FlashAttentionCompileInfo>(Parse);
}


