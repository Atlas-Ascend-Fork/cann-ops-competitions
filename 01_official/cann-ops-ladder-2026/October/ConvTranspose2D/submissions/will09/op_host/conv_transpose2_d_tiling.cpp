#include "register/op_def_registry.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/conv_transpose2_d_tiling_data.h"
#include "../op_kernel/conv_transpose2_d_tiling_key.h"
#include <algorithm>
#include <numeric>
namespace optiling {

static int64_t DivUp(int64_t n, int64_t unit) {
    return (n + unit - 1) / unit;
}

static bool TileCube(ConvTranspose2DPlan& t, int64_t bytes, uint32_t cores,
                     int64_t& workBytes, bool& fullInput, bool specialized) {
    // Hybrid LoadData3DV2 Cube + Static LPT Per-py Task Balancing + Per-Core L2-Hot Ping-Pong Paired AIV:
    // - Full mTile (up to 128) & nTile (up to 128) minimize wp/xp MTE2 reads
    // - Per-py tasks scheduled via static LPT eliminate 1:2:2:4 phase imbalance without shrinking mTile/nTile
    // - Per-core 2-slot ypSlots stay L2-resident (zero yp HBM round-trip, zero global wait11)
    // - Paired AIVs split contiguously by rows (or W-halves when R == 1) for zero strided aiv_mte2
    // - Multi-chunk PackInput overlaps chunks 1..N-1 behind AIC compute
    if (!cores || t.inChannels < 16 || t.inChannels % 16 || t.outChannels < 16 || t.outChannels % 16 ||
        t.stride > 2 || t.kh * t.kw > 25 ||
        (t.stride == 2 && (!(t.dilation % 2) || t.kh < 2 || t.kw < 2))) {
        return false;
    }
    const int64_t s = t.stride;
    const int64_t d = t.dilation;
    const int64_t c0 = 32 / bytes;
    const int64_t c1Total = t.inChannels / c0;
    if (t.height * t.width > 65535 || c1Total > 65535 || t.oh * t.ow > 0x7fffffffLL) {
        return false;
    }

    int64_t phaseH[2] = {0, 0};
    int64_t phaseW[2] = {0, 0};
    int64_t filterH[2] = {0, 0}, filterW[2] = {0, 0};
    int64_t dyMin[2] = {0, 0};
    int64_t dxMin[2] = {0, 0};
    int64_t maxFilterSpanH = 0;

    for (int64_t py = 0; py < s; ++py) {
        phaseH[py] = t.oh > py ? DivUp(t.oh - py, s) : 0;
        const int64_t first = (s == 1) ? 0 : ((py + t.pad) & 1);
        if (first >= t.kh) return false;
        filterH[py] = (t.kh - 1 - first) / s + 1;
        const int64_t last = first + (filterH[py] - 1) * s;
        dyMin[py] = (py + t.pad - last * d) / s;
        maxFilterSpanH = std::max(maxFilterSpanH, (filterH[py] - 1) * d);
    }
    for (int64_t px = 0; px < s; ++px) {
        phaseW[px] = t.ow > px ? DivUp(t.ow - px, s) : 0;
        const int64_t first = (s == 1) ? 0 : ((px + t.pad) & 1);
        if (first >= t.kw) return false;
        filterW[px] = (t.kw - 1 - first) / s + 1;
        const int64_t last = first + (filterW[px] - 1) * s;
        dxMin[px] = (px + t.pad - last * d) / s;
        const int64_t iwFirst = dxMin[px];
        const int64_t iwLast = (phaseW[px] - 1) + dxMin[px] + (filterW[px] - 1) * d;
        const int64_t inColStart = std::max<int64_t>(0, iwFirst);
        const int64_t inColEnd = std::min<int64_t>(t.width, iwLast + 1);
        if (inColStart >= inColEnd) return false;
        const int64_t padLeft = inColStart - iwFirst;
        const int64_t padRight = (iwLast + 1) - inColEnd;
        if (padLeft < 0 || padLeft > 255 || padRight < 0 || padRight > 255) return false;
    }
    if (phaseH[0] == 0 || phaseW[0] == 0 || phaseW[0] > 256) return false;

    int64_t nTile = std::min<int64_t>(t.outChannels, 128);
    while (nTile > 16 && t.outChannels % nTile != 0) nTile -= 16;

    const int64_t maxM = 128;
    int64_t R = std::min<int64_t>(phaseH[0], std::max<int64_t>(1, maxM / phaseW[0]));
    while (R > 1 && DivUp(R * phaseW[0], 16) * 16 > maxM) --R;

    const int64_t pyTasks = (s == 2 && phaseH[1] > 0) ? 2 : 1;
    auto totalTaskCount = [&](int64_t rt) -> int64_t {
        return t.batches * (t.outChannels / nTile) * DivUp(phaseH[0], rt) * pyTasks;
    };
    while (R > 1 && totalTaskCount(R) < 2 * cores) {
        int64_t nextR = R / 2;
        if (nextR < 1) nextR = 1;
        if (nextR == R) break;
        R = nextR;
    }

    int64_t rowTiles0 = 0;
    int64_t rowTiles1 = 0;
    const int64_t groups = t.batches * (t.outChannels / nTile);
    const int64_t tilesPerGroup = std::min<int64_t>(cores / groups, phaseH[0] + phaseH[1]);
    if (specialized && pyTasks == 2 && filterH[0] == filterH[1] && tilesPerGroup >= 2 &&
        totalTaskCount(R) >= 2 * cores) {
        // Equal-cost phases can give every core one contiguous interval.
        const int64_t first = DivUp(tilesPerGroup, 2);
        const int64_t second = tilesPerGroup - first;
        const int64_t maxRows = std::max(DivUp(phaseH[0], first), DivUp(phaseH[1], second));
        if (DivUp(maxRows * phaseW[0], 16) * 16 <= maxM) {
            R = maxRows;
            rowTiles0 = first;
            rowTiles1 = second;
        }
    }

    // Stack both horizontal phases along Cube N when their shared input window is inexpensive.
    const int64_t combinedFw = std::max(dxMin[0] + filterW[0], dxMin[1] + filterW[1]) -
                               std::min(dxMin[0], dxMin[1]);
    const bool combineColumns = specialized && s == 2 && d == 1 && phaseW[0] == phaseW[1] &&
        t.outChannels <= 32 && t.inChannels <= 128 && t.width % 16 == 0 &&
        combinedFw * 8 <= t.kw * 5 && combinedFw * 2 * t.kh <= 46 && rowTiles0 == 0;
    const int64_t cubeN = combineColumns ? 2 * nTile : nTile;
    const int64_t mTile = DivUp(R * phaseW[0], 16) * 16;
    if (mTile * cubeN * 4 > 64 * 1024) return false;

    int64_t kTile = (bytes == 2) ? 128 : 64;
    while (kTile > c0 && (mTile * kTile * bytes > 32 * 1024 || kTile * cubeN * bytes > 32 * 1024)) {
        kTile /= 2;
    }
    if (mTile * kTile * bytes > 32 * 1024 || kTile * cubeN * bytes > 32 * 1024) return false;

    const int64_t biasL1Bytes = t.hasBias ? DivUp(t.outChannels * 4, 64) * 64 : 0;
    const int64_t b1Bytes = 2 * kTile * cubeN * bytes;
    const int64_t availL1 = 512 * 1024 - biasL1Bytes - b1Bytes - 16 * 1024;
    if (availL1 <= 0) return false;
    const int64_t minPhaseW = (s == 2 && phaseW[1] > 0) ? std::min(phaseW[0], phaseW[1]) : phaseW[0];
    const int64_t maxOutRows = (mTile - 1) / minPhaseW + 1;
    const int64_t maxL1H = std::min<int64_t>(t.height, maxOutRows + maxFilterSpanH);
    const int64_t bytesPerC1 = maxL1H * t.width * 32;
    if (bytesPerC1 <= 0) return false;
    const int64_t maxC1 = (availL1 / 2) / bytesPerC1;
    if (maxC1 < 1) return false;
    const int64_t fullInputBytes = c1Total * bytesPerC1;
    fullInput = specialized && bytes == 4 && s == 2 && d == 1 && t.pad == 1 && t.kh == 3 && t.kw == 3 &&
        t.inChannels >= 256 && t.inChannels % 128 == 0 && pyTasks == 2 && rowTiles0 == 0 &&
        !combineColumns && mTile == 128 && nTile == 128 && kTile == 64 &&
        t.oh == 2 * t.height && t.ow == 2 * t.width && t.width % 16 == 0 &&
        R >= 2 && R % 2 == 0 && t.height % R == 0 && R * t.width == mTile &&
        (!t.hasBias || t.outChannels <= 256) && c1Total > maxC1 &&
        fullInputBytes + 2 * b1Bytes + biasL1Bytes <= 504 * 1024;
    for (int64_t p = 0; fullInput && p < 2; ++p) {
        fullInput = dxMin[p] <= 0 && dxMin[p] + filterW[p] - 1 >= 0 &&
            dyMin[p] <= 0 && dyMin[p] + filterH[p] - 1 >= 0 &&
            c1Total * c0 * filterH[p] * std::max(filterW[0], filterW[1]) <= 65535;
    }
    const int64_t c1Chunk = fullInput ? c1Total : std::min(c1Total, maxC1);

    for (int64_t py = 0; py < s; ++py) {
        const int64_t topPad = std::max<int64_t>(0, -dyMin[py]);
        const int64_t botPad = std::max<int64_t>(0, (phaseH[py] + maxOutRows) + dyMin[py] + (filterH[py] - 1) * d - t.height);
        if (topPad > 255 || botPad > 255) return false;
    }

    // Verify 1 row of wStrip <= phaseW[0] fits in 40 KiB inSlot and 36 KiB outSlot.
    const int64_t outWPitch = DivUp(t.ow, 16) * 16;
    if (c0 * std::min<int64_t>(outWPitch, 128) * bytes > 36 * 1024) return false;
    if (s * 16 * nTile * bytes > 36 * 1024) return false;

    // Asymmetric 2-chunk PackInput pipelining for very large X (>= 6 MiB):
    // Chunk 0 packs ~1/4 of X so AIC starts immediately, while AIV packs Chunk 1 behind AIC.
    const int64_t xBytes = t.batches * t.inChannels * t.height * t.width * bytes;
    const int64_t nTiles = t.outChannels / nTile;
    int64_t numChunks = 1;
    int64_t chunkSpan = t.batches > 1 ? t.batches : phaseH[0];
    if (rowTiles0 == 0 && xBytes >= 6 * 1024 * 1024) {
        if (t.batches >= 4) {
            int64_t c0 = std::max<int64_t>(1, t.batches / 4);
            while (c0 < t.batches && c0 * nTiles * DivUp(phaseH[0], R) * pyTasks < cores) ++c0;
            if (c0 < t.batches) {
                numChunks = 2;
                chunkSpan = c0;
            }
        } else if (t.batches < 2 && phaseH[0] >= 64) {
            int64_t c0 = DivUp(phaseH[0] / 4, R) * R;
            while (c0 < phaseH[0] && nTiles * DivUp(c0, R) * pyTasks < cores) c0 += R;
            if (c0 > 0 && c0 < phaseH[0]) {
                numChunks = 2;
                chunkSpan = c0;
            }
        }
    }

    // Split only when each batch has an integral number of weighted tasks per core.
    const int64_t phaseTasksPerBatch = nTiles * DivUp(phaseH[0], R);
    if (s == 2 && rowTiles0 == 0 && numChunks == 1 && t.batches >= 2 && t.batches % 2 == 0 &&
        xBytes >= 4 * 1024 * 1024 && phaseTasksPerBatch * (t.batches / 2) * 3 == 2 * cores &&
        (filterH[0] == 2 * filterH[1] || filterH[1] == 2 * filterH[0])) {
        numChunks = 2;
        chunkSpan = t.batches / 2;
    }

    const int64_t totalTasks = rowTiles0 > 0 ? groups * (rowTiles0 + rowTiles1) : totalTaskCount(R);
    const uint32_t activeCores = static_cast<uint32_t>(std::min<int64_t>(cores, totalTasks));
    const int64_t xpElems = DivUp(t.batches * t.inChannels * t.height * t.width, 256) * 256;
    const int64_t weightTaps = combineColumns ? 2 * t.kh * combinedFw : t.kh * t.kw;
    const int64_t wpElems = DivUp(t.inChannels * t.outChannels * weightTaps, 256) * 256;
    const int64_t slotPhaseElems = DivUp(R * phaseW[0] * nTile, 256) * 256;
    const int64_t slotStride = s * slotPhaseElems;
    const int64_t ypSlotElems = activeCores * 2 * slotStride;
    workBytes = (xpElems + wpElems + ypSlotElems) * bytes + 4096;

    t.mTile = static_cast<uint16_t>(mTile);
    t.nTile = static_cast<uint16_t>(nTile);
    t.kTile = static_cast<uint16_t>(kTile);
    t.c1Chunk = static_cast<uint16_t>(c1Chunk);
    t.rowTile = static_cast<uint16_t>(R);
    t.numChunks = static_cast<uint16_t>(numChunks);
    t.chunkSpan = static_cast<uint16_t>(chunkSpan);
    t.balancedRowTiles[0] = static_cast<uint8_t>(rowTiles0);
    t.balancedRowTiles[1] = static_cast<uint8_t>(rowTiles1);
    t.combinedFw = combineColumns ? combinedFw : 0;
    t.cubeCores = activeCores;
    return true;
}

static bool TileDirectStrideOne(ConvTranspose2DPlan& t, uint32_t cores) {
    const int64_t spanH = (t.kh - 1) * t.dilation;
    const int64_t spanW = (t.kw - 1) * t.dilation;
    const int64_t taps = t.kh * t.kw;
    if (!cores || t.stride != 1 || t.inChannels < 16 || t.inChannels % 16 || t.inChannels > 64 ||
        t.outChannels < 16 || t.outChannels % 16 || t.kh < 1 || t.kw < 1 || taps > 11 || t.inChannels * taps > 192 ||
        t.dilation < 1 || t.dilation > 255 || t.pad < 0 || t.pad > std::min(spanH, spanW) ||
        t.oh + t.pad < t.height || t.ow + t.pad < t.width || t.ow + t.pad - t.width > 255 ||
        spanH - t.pad >= t.oh || spanW - t.pad >= t.ow ||
        t.pad >= std::min(t.height, t.width) || t.oh + t.pad - spanH > t.height ||
        t.height * t.width > 65535 ||
        t.oh * t.ow > 65535 || t.outChannels * taps > 65535 || t.ow > 128) return false;
    int64_t co = std::min<int64_t>(t.outChannels, 64);
    while (t.outChannels % co) co -= 16;
    const int64_t groups = t.outChannels / co;
    const int64_t active = std::min<int64_t>(cores, t.batches * t.oh * groups);
    const int64_t lanes = active / groups;
    if (!lanes) return false;
    const int64_t batchGrid = t.batches * groups;
    const int64_t bands = active % batchGrid == 0 ? active / batchGrid : 0;
    const int64_t maxInput = 32768 / t.inChannels;
    const int64_t rows = std::min(bands ? DivUp(t.oh, bands) : DivUp(t.batches * t.oh, lanes),
        std::min((maxInput / 16 * 16) / t.width - spanH, (32768 / co / 16 * 16) / t.ow));
    if (rows <= 0 || spanH + DivUp(16, t.ow) > 255) return false;
    t.cubeCores = active;
    t.tiles = bands;
    t.rowTile = rows;
    t.mTile = co;
    return true;
}

// AIC-only one-owner bands for the regular 3x3 stride-two transposed convolution.
static bool TileDirectStrideTwo(ConvTranspose2DPlan& t, uint32_t cores) {
    if (!cores || t.stride != 2 || t.dilation != 1 || t.pad != 1 ||
        t.kh != 3 || t.kw != 3 || t.oh != 2 * t.height || t.ow != 2 * t.width ||
        t.width % 16 || t.width > 32 || t.inChannels % 16 || t.outChannels % 16 ||
        t.inChannels < 16 || t.outChannels < 16 || t.inChannels > 128 ||
        t.height * t.width > 65535 || t.outChannels * 9 > 65535) return false;
    int64_t co = std::min<int64_t>(t.outChannels, 64);
    while (t.outChannels % co) co -= 16;
    const int64_t groups = t.outChannels / co;
    const int64_t grid = t.batches * groups;
    const int64_t totalRows = t.batches * t.height;
    const int64_t lanes = std::min<int64_t>(totalRows, cores / groups);
    if (!lanes) return false;
    const int64_t packed = 12 * co * t.inChannels;
    if (9 * co % t.width || packed > 32768 || 9 * co * t.inChannels > 32768) return false;
    auto fits = [&](int64_t compRows, int64_t inRows) {
        const int64_t panel = (9 * co + inRows * t.width) * t.inChannels;
        const int64_t stage = 2 * co * compRows * t.width;
        return panel <= 32768 && stage <= 32768 && 4 * 16 * compRows * t.width <= 32768 &&
            (2 * panel + packed + 2 * stage + 2048) * 2 <= 512 * 1024;
    };
    if (lanes % t.batches && lanes < 32) {
        int64_t gcd = lanes, rem = t.batches;
        while (rem) { const int64_t r = gcd % rem; gcd = rem; rem = r; }
        const int64_t periodLanes = lanes / gcd, periodBatches = t.batches / gcd;
        for (int64_t gap = 1; gap >= 0; --gap) {
            const int64_t periodRows = periodBatches * t.height + (periodBatches - 1) * gap;
            uint32_t bits[3] = {};
            int64_t prev = 0, maxSpan = 0, maxComp = 0;
            bool ok = true;
            for (int64_t k = 0; k <= lanes; ++k) {
                const int64_t local = k % periodLanes * periodRows / periodLanes;
                const int64_t batch = local / (t.height + gap);
                const int64_t cut = (k / periodLanes * periodBatches + batch) * t.height +
                    std::min<int64_t>(local % (t.height + gap), t.height);
                const int64_t delta = cut - k * totalRows / lanes;
                if (delta < -3 || delta > 4 || (k && (cut <= prev || cut - prev > t.height))) {
                    ok = false; break;
                }
                for (uint32_t bit = 0; bit < 3; ++bit)
                    bits[bit] |= static_cast<uint32_t>(((delta + 3) >> bit) & 1) << k;
                if (k) {
                    const int64_t span = cut - prev;
                    const int64_t crossing = (cut - 1) / t.height != prev / t.height;
                    maxSpan = std::max(maxSpan, span);
                    maxComp = std::max(maxComp, span + crossing);
                }
                prev = cut;
            }
            if (ok && fits(maxComp, maxComp + 1)) {
                t.cubeCores = lanes * groups;
                t.tiles = 0;
                t.rowTile = maxSpan;
                t.nTile = co;
                t.tasks = bits[0]; t.packedPlane = bits[1];
                t.mTile = bits[2] & 65535u; t.kTile = bits[2] >> 16;
                return true;
            }
        }
    }
    const int64_t bands = std::min<int64_t>(t.height, cores / grid);
    if (bands < 1) return false;
    const int64_t rows = DivUp(t.height, bands);
    if (!fits(rows, rows + 1)) return false;
    t.cubeCores = bands * grid;
    t.tiles = bands;
    t.rowTile = rows;
    t.nTile = co;
    return true;
}

// Paired cube and vector bands for a five-tap stride-two filter.
static bool TileSharedWideFp32(ConvTranspose2DPlan& t, uint32_t cores, int64_t& workBytes) {
    constexpr int64_t spatialTile = 128, channelTile = 32, step = 64;
    if (!cores || t.stride != 2 || t.dilation != 1 || t.pad != 2 || t.kh != 5 || t.kw != 5 ||
        t.oh != 2 * t.height || t.ow != 2 * t.width ||
        t.width <= 0 || t.width % 16 || spatialTile % t.width ||
        t.inChannels <= 0 || t.inChannels % step || t.outChannels <= 0 || t.outChannels % channelTile ||
        t.height * t.width > 65535) {
        return false;
    }
    const int64_t rows = spatialTile / t.width;
    if (t.height % rows) return false;
    // Two input bands and one pair of horizontal weight tiles live in L1.
    const int64_t resident = (t.inChannels * (2 * (rows + (t.kh - 1) / 2) * t.width +
        2 * channelTile * t.kh * 3) + channelTile) * sizeof(float);
    if (resident > 504 * 1024) return false;
    const int64_t tasks = 2 * t.batches * (t.height / rows) * (t.outChannels / channelTile);
    if (!tasks || tasks > UINT32_MAX) return false;
    t.mTile = spatialTile;
    t.nTile = channelTile;
    t.kTile = step;
    t.c1Chunk = t.inChannels / 8;
    t.rowTile = rows;
    t.cubeCores = std::min<int64_t>(cores, tasks);
    t.numChunks = 1;
    t.chunkSpan = t.batches > 1 ? t.batches : t.height;
    t.balancedRowTiles[0] = t.balancedRowTiles[1] = 0;
    t.combinedFw = 0;
    const int64_t x = DivUp(t.batches * t.inChannels * t.height * t.width, 256) * 256;
    const int64_t w = DivUp(t.inChannels * t.outChannels * t.kh * 6, 256) * 256;
    const int64_t y = 4 * t.cubeCores * spatialTile * channelTile;
    workBytes = (x + w + y) * sizeof(float) + 4096;
    return true;
}

static bool TileDirectStrideTwoFp32(ConvTranspose2DPlan& t, uint32_t cores, int64_t& workBytes) {
    if (!cores || t.stride != 2 || t.dilation != 1 || t.pad != 1 ||
        t.kh != 3 || t.kw != 3 || t.oh != 2 * t.height || t.ow != 2 * t.width ||
        t.width % 16 || t.width > 32 || t.inChannels % 16 || t.outChannels % 16 ||
        t.inChannels < 16 || t.outChannels < 16 || t.inChannels > 64 ||
        t.batches * t.inChannels * t.height * t.width < 32 * 32 * 32 ||
        t.height * t.width > 65535 || t.outChannels * 9 > 65535) return false;
    int64_t co = std::min<int64_t>(t.outChannels, 32);
    while (t.outChannels % co) co -= 16;
    const int64_t groups = t.outChannels / co;
    const int64_t grid = t.batches * groups;
    // Limit duplicated filter staging relative to the input stripe. Each
    // extra band owns its filter projection and reads its own input rows.
    constexpr int64_t maxWeightToInputRatio = 3;
    const int64_t minRows = 1 + t.kh * t.kw * co / (maxWeightToInputRatio * t.width);
    cores = static_cast<uint32_t>(std::min<int64_t>(cores, grid * DivUp(t.height, minRows)));
    const int64_t totalRows = t.batches * t.height;
    const int64_t lanes = std::min<int64_t>(totalRows, cores / groups);
    if (!lanes) return false;
    const int64_t packed = 12 * co * t.inChannels;
    if (9 * co % t.width || packed > 32768 || 9 * co * t.inChannels > 16384 ||
        (t.inChannels / 8) * co * 96 > 32768 || 16 * t.width * t.width / 8 > 16384) return false;
    auto fits = [&](int64_t compRows, int64_t inRows) {
        const int64_t panel = (9 * co + inRows * t.width) * t.inChannels;
        const int64_t stage = 2 * co * compRows * t.width;
        const int64_t fullStage = 4 * co * compRows * t.width;
        return panel <= 16384 && stage <= 32768 && co * 4 * t.width <= 16384 &&
            (2 * panel + packed + fullStage + 1024) * 4 <= 512 * 1024;
    };
    auto setWork = [&](int64_t maxSpan, int64_t active) {
        const int64_t maxPanel = (9 * co + (maxSpan + 2) * t.width) * t.inChannels;
        const int64_t maxStage = 4 * co * (maxSpan + 1) * t.width;
        const int64_t stride = DivUp(std::max(maxPanel, std::max(packed, maxStage)), 256) * 256;
        workBytes = active * stride * sizeof(float) + 4096;
    };
    if (lanes % t.batches && lanes < 32) {
        int64_t gcd = lanes, rem = t.batches;
        while (rem) { const int64_t r = gcd % rem; gcd = rem; rem = r; }
        const int64_t periodLanes = lanes / gcd, periodBatches = t.batches / gcd;
        for (int64_t gap = 1; gap >= 0; --gap) {
            const int64_t periodRows = periodBatches * t.height + (periodBatches - 1) * gap;
            uint32_t bits[3] = {};
            int64_t prev = 0, maxSpan = 0, maxComp = 0;
            bool ok = true;
            for (int64_t k = 0; k <= lanes; ++k) {
                const int64_t local = k % periodLanes * periodRows / periodLanes;
                const int64_t batch = local / (t.height + gap);
                const int64_t cut = (k / periodLanes * periodBatches + batch) * t.height +
                    std::min<int64_t>(local % (t.height + gap), t.height);
                const int64_t delta = cut - k * totalRows / lanes;
                if (delta < -3 || delta > 4 || (k && (cut <= prev || cut - prev > t.height))) {
                    ok = false; break;
                }
                for (uint32_t bit = 0; bit < 3; ++bit)
                    bits[bit] |= static_cast<uint32_t>(((delta + 3) >> bit) & 1) << k;
                if (k) {
                    const int64_t span = cut - prev;
                    const int64_t crossing = (cut - 1) / t.height != prev / t.height;
                    maxSpan = std::max(maxSpan, span);
                    maxComp = std::max(maxComp, span + crossing);
                }
                prev = cut;
            }
            if (ok && fits(maxComp, maxComp + 1)) {
                t.cubeCores = lanes * groups;
                t.tiles = 0;
                t.rowTile = maxSpan;
                t.nTile = co;
                t.tasks = bits[0]; t.packedPlane = bits[1];
                t.mTile = bits[2] & 65535u; t.kTile = bits[2] >> 16;
                setWork(maxSpan, t.cubeCores);
                return true;
            }
        }
    }
    const int64_t maxBands = std::min<int64_t>(t.height, cores / grid);
    if (maxBands < 1) return false;
    int64_t rows = DivUp(t.height, maxBands);
    // Avoid spawning extra cores that duplicate weight projection without shrinking max rows/core,
    // and ensure each core covers at least 32 spatial cells so weight setup is amortized.
    while (rows * t.width < 32 && rows < t.height && fits(rows * 2, rows * 2 + 1)) rows *= 2;
    const int64_t bands = DivUp(t.height, rows);
    rows = DivUp(t.height, bands);
    if (!fits(rows, rows + 1)) return false;
    t.cubeCores = bands * grid;
    t.tiles = bands;
    t.rowTile = rows;
    t.nTile = co;
    setWork(rows, t.cubeCores);
    return true;
}

static bool TileLocalStrideOne(ConvTranspose2DPlan& t, uint32_t cores, int64_t& bytes, bool resident = false) {
    if (!cores || t.batches <= 0 || t.stride != 1 || t.kh != 3 || t.kw != 3 || t.dilation <= 0 || t.dilation > 4 ||
        t.pad < 0 || t.pad > 2 * t.dilation ||
        t.outChannels < 16 || t.outChannels % 16 ||
        t.inChannels < 16 || t.inChannels % 16 || t.height <= 2 * t.dilation ||
        t.width <= 2 * t.dilation || t.ow > 64 || t.width > 64) return false;
    const int64_t ci = t.inChannels;
    int64_t n = std::min<int64_t>(64, t.outChannels);
    for (; n >= 16; n -= 16) {
        const int64_t w = ci * n * 9 * 2;
        const int64_t workspace = 2 * w + (n * 10 + 64 + n * 9 * 16) * 4;
        if (!(t.outChannels % n) && w <= 64 * 1024 && workspace <= kPhaseUbBytes) break;
    }
    if (n < 16) return false;
    const int64_t channelTiles = t.outChannels / n;
    if (channelTiles > 2 || channelTiles > cores) return false;
    const int64_t w = ci * n * 9 * 2;
    const bool shared = channelTiles > 1;
    const int64_t accLimit = shared ? 128 * 1024 : 64 * 1024;
    const int64_t maxM = std::min<int64_t>(shared ? 384 : 640, accLimit / (n * 4) / 16 * 16);
    const int64_t maxRows = maxM / t.ow;
    if (!maxRows) return false;
    int64_t bands = DivUp(t.oh, maxRows);
    int64_t laneLimit = cores / channelTiles;
    if (resident && shared) {
        // Keep contiguous resident bands within one batch when the grid can stay well occupied.
        const int64_t batchAligned = laneLimit / t.batches * t.batches;
        if (batchAligned >= DivUp(3 * laneLimit, 4)) laneLimit = batchAligned;
        int64_t ga = laneLimit, gb = t.batches;
        while (gb != 0) { const int64_t gt = ga % gb; ga = gb; gb = gt; }
        const int64_t cycle = laneLimit / (ga > 0 ? ga : 1);
        const int64_t balanced = DivUp(bands, cycle) * cycle;
        if (balanced <= bands + 1 && balanced <= t.oh) bands = balanced;
        const int64_t doubleRows = (64 * 1024 / (n * 4) / 16 * 16) / t.ow;
        if (doubleRows && DivUp(t.oh, bands) > doubleRows) {
            const int64_t doubleBands = DivUp(DivUp(t.oh, doubleRows), cycle) * cycle;
            if (doubleBands <= 2 * bands && doubleBands <= t.oh) bands = doubleBands;
        }
    }
    const int64_t r = DivUp(t.oh, bands);
    const int64_t m = DivUp(r * t.ow, 16) * 16;
    const int64_t x = (r + 2 * t.dilation) * t.width * ci;
    const int64_t stage = 2 * DivUp((r + 2 * t.dilation) * t.width, 16) * 16 * ci * 2;
    const int64_t output = 2 * DivUp(m / 2, 16) * 16 * n * 2;
    const int64_t jobs = t.batches * bands;
    const int64_t lanes = DivUp(jobs, DivUp(jobs, std::min(laneLimit, jobs)));
    const int64_t active = lanes * channelTiles;
    const int64_t plane = t.height * t.width;
    const int64_t pitch = DivUp(plane, 16) * 16;
    const int64_t sharedInput = pitch * 4 * 16;
    const int64_t sharedOutput = m * DivUp(n / 16, 2) * 16 * 4;
    const int64_t bandsPerLane = resident && shared && jobs % lanes == 0 ? jobs / lanes : 1;
    const int64_t joinedRows = std::min(t.oh, r * bandsPerLane) + 2 * t.dilation;
    const bool joinInput = bandsPerLane > 1 && joinedRows * t.width * ci * 2 + w + 16 * 1024 <= 512 * 1024;
    if ((shared ? std::max(sharedInput, sharedOutput) :
         (jobs > lanes ? stage + output : std::max(stage, output))) > kPhaseUbBytes ||
        (shared && (pitch / 16 > 255 || DivUp(t.batches * ci / 16, active) > 4)) ||
        x * 2 + w + 16 * 1024 > 512 * 1024 ||
        m * n * sizeof(float) > accLimit) return false;
    int64_t step = 128;
    if (resident) {
        const int64_t capacity = shared && m * n * 4 <= 64 * 1024 ? 16384 : 32768;
        step = std::min<int64_t>(9 * ci, capacity / m / 16 * 16);
    } else {
        while (m * step * 2 > (shared ? 64 * 1024 : 32 * 1024)) step /= 2;
    }
    t.cubeCores = active;
    t.tiles = bands;
    t.rowTile = r;
    t.mTile = m;
    t.nTile = n;
    t.kTile = step;
    if (resident && shared) {
        t.chunkSpan = joinInput ? bandsPerLane : 1;
        t.numChunks = joinInput ? joinedRows : r + 2 * t.dilation;
        const int64_t channelBlocks = ci / 16;
        const int64_t inputWorkers = 2 * active - channelTiles * channelBlocks;
        t.c1Chunk = lanes >= channelBlocks && inputWorkers >= 2 * t.batches * channelBlocks &&
            DivUp(DivUp(plane, 2), 16) * 16 < plane ? 2 : 0;
    }
    bytes = shared ? (2 * t.batches * ci * plane + channelTiles * w + active * 4 * m * n + 4096)
                   : active * (4 * x + w + 4 * m * n) + 4096;
    return true;
}

static bool TileLocalHorizontal(ConvTranspose2DPlan& t, uint32_t cores, int64_t& workBytes) {
    if (!cores || t.stride != 2 || t.dilation != 1 || t.kh != 3 || t.kw != 3 || t.pad != 1 ||
        t.oh != 2 * t.height || t.ow != 2 * t.width || t.width % 16 || t.width > 64 ||
        t.inChannels < 64 || t.inChannels % 16 || t.outChannels < 32 || t.outChannels > 64 ||
        t.outChannels % 32 || t.height * t.width > 65520) return false;
    const int64_t n = t.outChannels;
    const int64_t w = 9 * t.inChannels * n;
    const int64_t maxM = std::min<int64_t>(256, (128 * 1024) / (8 * n));
    const int64_t limit = maxM / t.width;
    if (!limit) return false;
    const int64_t bands = DivUp(t.height, limit);
    const int64_t rows = DivUp(t.height, bands);
    const int64_t m = rows * t.width;
    const int64_t x = (rows + 1) * t.width * t.inChannels;
    const int64_t output = 2 * m * n * 2;
    const int64_t vectorBytes = std::max(2 * output + n * 16, 4 * x + t.inChannels * 32);
    if (vectorBytes > kPhaseUbBytes || (x + w) * 2 + 16 * 1024 > 512 * 1024) return false;
    const int64_t tileRows = std::min<int64_t>(rows, (64 * 1024) / (t.width * n * 4));
    const int64_t tileM = tileRows * t.width;
    int64_t step = 128;
    while (step * std::max(tileM, n) * 2 > 32 * 1024) step /= 2;
    const int64_t jobs = t.batches * bands;
    const int64_t active = std::min<int64_t>(cores, DivUp(jobs, 2));
    t.smallRows = kLocalHorizontal;
    t.cubeCores = active;
    t.nTile = n;
    t.mTile = m;
    t.kTile = step;
    t.rowTile = rows;
    t.tiles = bands;
    workBytes = ((2 * x + 8 * m * n) * active + w) * 2 + 4096;
    return true;
}

static bool TileWideInputBands(ConvTranspose2DPlan& t, uint32_t cores, int64_t& workBytes) {
    constexpr int64_t n = 128, k = 64;
    if (!cores || t.stride != 2 || t.dilation != 1 || t.pad != 1 || t.kh != 3 || t.kw != 3 ||
        t.oh != 2 * t.height || t.ow != 2 * t.width || t.width > 64 ||
        t.inChannels < 256 || t.inChannels % 128 || t.outChannels % n || t.outChannels > 256 ||
        t.height * t.width > 65535) return false;
    constexpr int64_t block = 16;
    const int64_t width = DivUp(t.width, block) * block;
    if (t.height * width > 65535) return false;
    const int64_t b1 = 4 * n * k * sizeof(uint16_t);
    const int64_t row = std::min<int64_t>(192 / width,
        (512 * 1024 - b1) / (width * t.inChannels * sizeof(float)) - 1);
    if (row <= 128 / width) return false;
    const int64_t bands = DivUp(t.height, row);
    const int64_t jobs = t.batches * (t.outChannels / n) * bands;
    const int64_t active = std::min<int64_t>(cores, jobs);
    const int64_t excess = jobs - active;
    const int64_t shortJobs = t.batches * (t.outChannels / n) * (bands - t.height % bands);
    // There is enough small work to put two short heavy bands on each
    // overfull core and two short light bands on the next set of cores.
    if (3 * excess > active || 4 * excess > shortJobs) return false;
    const int64_t packedX = DivUp(t.batches * t.inChannels * t.height * width, 256) * 256;
    const int64_t packedW = DivUp(t.inChannels * t.outChannels * 9, 256) * 256;
    const int64_t m = DivUp(t.height, bands) * width;
    const int64_t slot = DivUp(m * n, 256) * 256;
    // Keep the logical width for the input DMA and output stores.
    t.balancedRowTiles[0] = width != t.width ? static_cast<uint8_t>(t.width) : 0;
    t.width = width;
    t.ow = 2 * width;
    t.nTile = n; t.mTile = m; t.kTile = k; t.rowTile = m / width;
    t.tiles = bands; t.numChunks = 1; t.chunkSpan = t.height; t.cubeCores = active;
    workBytes = (packedX + packedW + 4 * active * slot) * sizeof(float) + 4096;
    return true;
}

static bool TileEvenBands(ConvTranspose2DPlan& t, uint32_t cores, int64_t& workBytes) {
    if (!cores || t.stride != 2 || t.dilation != 1 || !(t.pad & 1) ||
        t.kh < 2 || t.kw < 2 || t.kh % 2 || t.kw % 2 || t.kh * t.kw > 16 ||
        t.oh != 2 * t.height || t.ow != 2 * t.width || t.ow % 8 || t.width < 16 || t.height < 3 ||
        t.inChannels < 64 || t.inChannels % 16 || t.outChannels % 64 ||
        t.height * t.width > 65520) return false;
    int64_t n = 64;
    constexpr int64_t maxM = 128;
    int64_t step = 32;
    const int64_t rows = maxM / (t.width + 1);
    if (!rows) return false;
    int64_t rTiles = DivUp(t.height + 1, rows);
    int64_t r = DivUp(t.height + 1, rTiles);
    int64_t m = DivUp(r * (t.width + 1), 16) * 16;
    const int64_t raw = (m * n * 2 + 64) * sizeof(float);
    const int64_t y = n / 2 * (2 * r * t.ow + 16) * sizeof(float);
    if (raw + y > kPhaseUbBytes ||
        (r + t.kh / 2 - 1) * t.width * t.inChannels * 4 + 2 * step * (4 * n) * 4 + 16 * 1024 > 512 * 1024) return false;
    const int64_t groupCount = t.batches * (t.outChannels / 32);
    const int64_t nextBands = std::min(t.height + 1, static_cast<int64_t>(cores) / groupCount);
    if (nextBands > 0) {
        const int64_t nextRows = DivUp(t.height + 1, nextBands);
        const int64_t nextM = DivUp(nextRows * (t.width + 1), 16) * 16;
        const int64_t nextStep = std::min<int64_t>(64, 32 * 1024 / (std::max<int64_t>(nextM, 128) * 4) / 8 * 8);
        const int64_t nextA1 = (nextRows + t.kh / 2 - 1) * t.width * t.inChannels * 4;
        const int64_t nextRaw = (nextM * 64 + 64) * sizeof(float);
        const int64_t nextY = 16 * (2 * nextRows * t.ow + 16) * sizeof(float);
        const int64_t oldTransfer = t.inChannels * (t.height + 1 + rTiles * (t.kh / 2 - 1)) * t.width +
            rTiles * t.inChannels * n * t.kh * t.kw;
        const int64_t nextTransfer = 2 * (t.inChannels * (t.height + 1 + nextBands * (t.kh / 2 - 1)) * t.width +
            nextBands * t.inChannels * 32 * t.kh * t.kw);
        if (nextM <= 256 && nextM <= 2 * m && nextStep >= 32 && nextRaw + nextY <= kPhaseUbBytes &&
            nextA1 + 2 * nextStep * 128 * 4 + 16 * 1024 <= 512 * 1024 && nextTransfer < oldTransfer) {
            n = 32;
            rTiles = nextBands;
            r = nextRows;
            m = nextM;
            step = nextStep;
        }
    }
    const int64_t jobs = t.batches * (t.outChannels / n) * rTiles;
    const int64_t active = std::min<int64_t>(cores, jobs);
    const int64_t packed = t.height * t.width;
    t.packedPlane = packed + (packed % 512 == 0 ? 16 : 0);
    t.mTile = m;
    t.nTile = n;
    t.kTile = step;
    t.rowTile = r;
    t.tiles = rTiles;
    t.cubeCores = active;
    const int64_t x = DivUp(t.batches * t.inChannels * t.packedPlane, 256) * 256;
    const int64_t w = t.inChannels * t.outChannels * t.kh * t.kw;
    workBytes = (x + w + 2 * active * m * 4 * n) * sizeof(float) + 4096;
    return true;
}

static bool TileSmall(ConvTranspose2DPlan& t, int64_t bytes) {
    const int64_t cols = DivUp(t.ow, t.stride);
    const int64_t spanH = (t.kh - 1) * t.dilation;
    const int64_t spanW = (t.kw - 1) * t.dilation;
    if (t.stride > 2 || cols > 64 || t.inChannels > 16 ||
        t.kh * t.kw > 9 || spanH > 8 || spanW > 8) {
        return false;
    }
    const int64_t rows = 64 / cols;
    const int64_t align = 32 / bytes;
    const int64_t haloH = std::max<int64_t>(0, DivUp(spanH - t.pad, t.stride));
    const int64_t haloW = std::max<int64_t>(0, DivUp(spanW - t.pad, t.stride));
    const int64_t prefix = DivUp(haloH * t.width + haloW, align) * align;
    const int64_t input = DivUp(t.inChannels * t.height * t.width, align) * align;
    if ((prefix + input) * bytes > 128 * 1024) return false;
    t.tiles = DivUp(DivUp(t.oh, t.stride), rows);
    if (t.stride == 2) t.tiles += DivUp(t.oh / 2, rows);
    t.tasks = t.batches * t.outChannels * t.tiles;
    t.smallRows = rows;
    t.xLeft = prefix;
    return true;
}

static bool TileCompactHalf(gert::TilingContext* c, ConvTranspose2DPlan& t,
                            uint32_t vecCores) {
    if (t.stride != 2 || t.kh != 3 || t.kw != 3 || t.dilation != 1 || t.pad != 1 ||
        t.height < 2 || t.width < 2 || t.inChannels > 8 ||
        t.oh != 2 * t.height - 1 || t.ow != 2 * t.width - 1 ||
        t.inChannels * t.outChannels > 64 ||
        (t.inChannels > 1 && t.outChannels * 9 > 255)) {
        return false;
    }
    const int64_t spatial = t.height * t.width;
    const int64_t blocks = t.batches * t.outChannels;
    if (spatial <= 48 || spatial > 64 || blocks > std::min(vecCores, 40u) ||
        t.height > 8 || 2 * t.ow >= 64) {
        return false;
    }
    t.tiles = 1;
    t.tasks = blocks;
    t.xLeft = t.height;
    t.alignedPhase = 64;
    t.smallRows = kShiftTiny;
    c->SetBlockDim(blocks);
    return true;
}

static ge::graphStatus BuildTiling(gert::TilingContext* c, ConvTranspose2DPlan* t) {
    auto x=c->GetInputShape(0); auto w=c->GetInputShape(1);
    if(!t||!x||!w||!c->GetPlatformInfo()) return ge::GRAPH_FAILED;
    if (auto raw = c->GetRawTilingData()) raw->SetDataSize(sizeof(ConvTranspose2DTilingData));
    const auto& xs=x->GetStorageShape(); const auto& ws=w->GetStorageShape();
    t->batches=xs.GetDim(0);t->inChannels=xs.GetDim(1);t->height=xs.GetDim(2);t->width=xs.GetDim(3);
    t->outChannels=ws.GetDim(1);t->kh=ws.GetDim(2);t->kw=ws.GetDim(3);
    t->stride=1;t->pad=0;t->dilation=1;int64_t op=0;
    if(auto a=c->GetAttrs()) {
        if(auto p=a->GetAttrPointer<int64_t>(0))t->stride=*p;
        if(auto p=a->GetAttrPointer<int64_t>(1))t->pad=*p;
        if(auto p=a->GetAttrPointer<int64_t>(2))op=*p;
        if(auto p=a->GetAttrPointer<int64_t>(3))t->dilation=*p;
    }
    t->oh=(t->height-1)*t->stride-2*t->pad+t->dilation*(t->kh-1)+op+1;
    t->ow=(t->width-1)*t->stride-2*t->pad+t->dilation*(t->kw-1)+op+1;
    if(t->oh<=0||t->ow<=0||t->stride<=0)return ge::GRAPH_FAILED;
    t->phases=std::min(t->stride,t->ow);
    t->tiles=((t->ow+t->stride-1)/t->stride+127)/128;
    t->tasks=t->batches*t->outChannels*t->oh*t->phases*t->tiles;
    auto bt=c->GetOptionalInputTensor(2);
    auto bs=c->GetInputShape(2);
    t->hasBias=bt && bs && bs->GetStorageShape().GetShapeSize()>0;
    auto platform=platform_ascendc::PlatformAscendC(c->GetPlatformInfo());
    const auto dtype = c->GetInputDesc(0)->GetDataType();
    const bool fp16 = dtype == ge::DT_FLOAT16;
    const int64_t bytes = fp16 ? 2 : 4;
    const uint32_t vecCores = platform.GetCoreNumAiv();
    const uint32_t cubeCores = std::min(platform.GetCoreNumAic(), vecCores / 2);
    auto workspace = c->GetWorkspaceSizes(1);
    t->smallRows = 0;
    int64_t wideWorkBytes = 0;
    if (!fp16 && TileSharedWideFp32(*t, cubeCores, wideWorkBytes)) {
        workspace[0] = platform.GetLibApiWorkSpaceSize() + wideWorkBytes;
        c->SetBlockDim(t->cubeCores);
        c->SetScheduleMode(1);
        c->SetTilingKey(GET_TPL_TILING_KEY(68));
        return ge::GRAPH_SUCCESS;
    }
    int64_t directFp32WorkBytes = 0;
    if (!fp16 && TileDirectStrideTwoFp32(*t, cubeCores, directFp32WorkBytes)) {
        workspace[0] = platform.GetLibApiWorkSpaceSize() + directFp32WorkBytes;
        c->SetBlockDim(t->cubeCores);
        c->SetTilingKey(GET_TPL_TILING_KEY(34));
        return ge::GRAPH_SUCCESS;
    }
    // One vector block reduces an eight-channel group. Use up to two
    // groups and choose an eight- or sixteen-row tile from the UB budget.
    if (!fp16 && vecCores && t->stride == 2 && t->pad == 1 && t->dilation == 1 &&
        t->kh == 3 && t->kw == 3 && t->oh == 2 * t->height && t->ow == 2 * t->width &&
        t->width > 0 && t->width <= 16 &&
        t->inChannels > 0 && t->inChannels <= 16 && t->inChannels % 8 == 0 &&
        t->height <= UINT16_MAX / 2 && t->height * t->width / 8 <= UINT16_MAX) {
        constexpr uint32_t shortBandRows = 8, longBandRows = 2 * shortBandRows;
        const int64_t planes = t->batches * t->outChannels;
        const bool longBand = t->width * sizeof(float) >= 2 * 32 &&
            t->height > shortBandRows && t->height <= longBandRows && planes <= vecCores;
        t->xLeft = longBand ? longBandRows : shortBandRows;
        t->tiles = DivUp(t->height, t->xLeft);
        t->tasks = t->batches * t->outChannels * t->tiles;
        if (t->tasks > 0 && t->tasks <= UINT32_MAX) {
            c->SetBlockDim(std::min<int64_t>(vecCores, t->tasks));
            workspace[0] = 0;
            // Mode 19 uses this word for row-tile schedules. Generic tiny
            // vector plans leave it zero. The low bits describe hardware lanes.
            const bool hasWidthTail = t->width % (32 / sizeof(float)) != 0;
            t->packedPlane = (uint32_t{1} << 31) |
                ((hasWidthTail || t->tasks > vecCores) << 30) | ((t->width >= 16) << 29) |
                ((t->inChannels / 8 - 1) << 28) | (t->hasBias << 27) |
                (t->height << 12) | (uint32_t(longBand) << 11) | (t->outChannels & 2047);
            t->combinedFw = (t->outChannels >> 11) |
                (hasWidthTail ? static_cast<uint32_t>(t->width << 8) : 0u);
            t->smallRows = kChannelBlockStrideTwo;
            c->SetTilingKey(GET_TPL_TILING_KEY(19));
            return ge::GRAPH_SUCCESS;
        }
    }
    if (fp16 && TileCompactHalf(c, *t, vecCores)) {
        workspace[0] = 0;
        const uint32_t reciprocal = DivUp(2048, t->outChannels);
        t->packedPlane = t->inChannels | (t->outChannels << 4) |
            (t->height << 10) | (t->width << 14) | (t->hasBias << 19) |
            (reciprocal << 20);
        c->SetTilingKey(GET_TPL_TILING_KEY(18));
        return ge::GRAPH_SUCCESS;
    }
    // Zero-halo stride-2, pad-1, 3x3 FP16 fast path (output_padding == 0):
    // every odd output phase falls strictly inside [0, H-2] x [0, W-2], so the
    // flat [H*W] input plane needs no per-row padding, masks, or row-strided writeback.
    // Use up to two bands per output plane when they reduce the vector repeat count.
    if (fp16 && t->inChannels <= 8 && t->outChannels <= 8 &&
        t->kh == 3 && t->kw == 3 && t->dilation == 1 &&
        t->stride == 2 && t->pad == 1 &&
        t->height >= 2 && t->oh == 2 * t->height - 1 && t->ow == 2 * t->width - 1 &&
        t->height * t->width <= 256 && t->oh * t->ow <= 1024) {
        const int64_t planes = t->batches * t->outChannels;
        if (planes <= vecCores) {
            t->tiles = 1;
            t->tasks = planes;
            t->smallRows = kShiftTiny;
            if (t->height <= 16 && t->width <= 16 && planes <= 40 && t->inChannels <= 4) {
                c->SetBlockDim(t->tasks);
                workspace[0] = 0;
                const int64_t firstBand = DivUp(t->height, 2);
                const bool groupBands = t->outChannels > 0 && t->outChannels <= 4 &&
                    t->batches >= 2 && t->batches * 2 <= std::min(vecCores, 8u) &&
                    (firstBand + 1) * t->width <= 128 && (t->height - firstBand) * t->width > 64;
                if (groupBands) {
                    t->tiles = 2;
                    t->tasks = t->batches * t->tiles;
                    c->SetBlockDim(t->tasks);
                }
                const bool compact = groupBands && t->width >= 9 && t->width <= 16 && firstBand <= 7;
                t->packedPlane = t->inChannels | (t->outChannels << 3) | (t->height << 7) |
                    (t->width << 12) | (t->hasBias << 17) | (groupBands << 18) | (compact << 19);
                c->SetTilingKey(compact ? GET_TPL_TILING_KEY(82) : GET_TPL_TILING_KEY(31));
                return ge::GRAPH_SUCCESS;
            }
            t->tiles = DivUp(DivUp(t->ow, t->stride), 128);
            t->tasks = t->batches * t->outChannels * t->oh * t->phases * t->tiles;
            t->smallRows = 0;
        }
    }
    // Each padded source row occupies one DMA block. Each result band
    // uses a single vector mask across its rows.
    if (!fp16 && t->stride == 1 && t->pad == 0 && t->dilation == 1 && op == 0 &&
        t->kh == 3 && t->kw == 3 && t->width > 0 && t->width <= kCompactRowLanes &&
        t->height > 1 && t->inChannels > 0 && t->inChannels <= kCompactRowChannels &&
        t->outChannels > 0) {
        const int64_t plane = t->batches * t->outChannels;
        const int64_t weightCount = t->inChannels * t->outChannels * 9;
        const int64_t rows = DivUp(t->oh, 2);
        if (2 * plane <= vecCores && weightCount <= kCompactRowWeights && rows <= kCompactBandRows) {
            c->SetBlockDim(2 * plane);
            workspace[0] = 0;
            const uint32_t reciprocal = DivUp(2048, t->outChannels);
            t->packedPlane = t->inChannels | (t->outChannels << 3) | (t->height << 8) |
                (t->width << 12) | (rows << 16) | (t->hasBias << 19) | (reciprocal << 20);
            c->SetTilingKey(GET_TPL_TILING_KEY(27));
            return ge::GRAPH_SUCCESS;
        }
    }
    t->alignedPhase = 0;
    int64_t cubeWorkBytes = 0;
    if (!fp16 && TileWideInputBands(*t, cubeCores, cubeWorkBytes)) {
        workspace[0] = platform.GetLibApiWorkSpaceSize() + cubeWorkBytes;
        c->SetBlockDim(t->cubeCores);
        c->SetScheduleMode(1);
        c->SetTilingKey(GET_TPL_TILING_KEY(81));
        return ge::GRAPH_SUCCESS;
    }
    if (!fp16 && TileEvenBands(*t, cubeCores, cubeWorkBytes)) {
        workspace[0] = platform.GetLibApiWorkSpaceSize() + cubeWorkBytes;
        c->SetBlockDim(t->cubeCores);
        c->SetScheduleMode(1);
        c->SetTilingKey(GET_TPL_TILING_KEY(17));
        return ge::GRAPH_SUCCESS;
    }
    if (fp16 && TileDirectStrideTwo(*t, cubeCores)) {
        workspace[0] = 0;
        c->SetBlockDim(t->cubeCores);
        c->SetTilingKey(GET_TPL_TILING_KEY(33));
        return ge::GRAPH_SUCCESS;
    }
    if (fp16 && TileDirectStrideOne(*t, cubeCores)) {
        workspace[0] = 0;
        c->SetBlockDim(t->cubeCores);
        c->SetTilingKey(GET_TPL_TILING_KEY(21));
        return ge::GRAPH_SUCCESS;
    }
    if (fp16 && TileLocalStrideOne(*t, cubeCores, cubeWorkBytes, true) && t->outChannels > t->nTile) {
        workspace[0] = platform.GetLibApiWorkSpaceSize() + cubeWorkBytes;
        c->SetBlockDim(t->cubeCores);
        c->SetScheduleMode(1);
        c->SetTilingKey(GET_TPL_TILING_KEY(22));
        return ge::GRAPH_SUCCESS;
    }
    if (fp16 && TileLocalHorizontal(*t, cubeCores, cubeWorkBytes)) {
        workspace[0] = platform.GetLibApiWorkSpaceSize() + cubeWorkBytes;
        c->SetBlockDim(t->cubeCores);
        c->SetScheduleMode(1);
        c->SetTilingKey(GET_TPL_TILING_KEY(16));
        return ge::GRAPH_SUCCESS;
    }
    bool fullInput = false;
    const int64_t logicalWidth = t->width, logicalOutputWidth = t->ow;
    if (t->stride == 2 && t->dilation == 1 && t->pad == 1 && t->kh == 3 && t->kw == 3 &&
        t->width % 16 && t->width < kCubeSpatial) {
        t->alignedPhase = t->width;
        t->width = DivUp(t->width, 16) * 16;
        t->ow += 2 * (t->width - logicalWidth);
    }
    if (TileCube(*t, bytes, cubeCores, cubeWorkBytes, fullInput, true)) {
        const bool residentWeights = fp16 && t->stride == 2 && t->dilation == 1 &&
            t->pad == 1 && t->kh == 3 && t->kw == 3 &&
            t->oh == 2 * t->height && t->ow == 2 * t->width &&
            t->width % 16 == 0 && t->height % t->rowTile == 0 &&
            t->nTile == t->outChannels && t->outChannels % 32 == 0 && !t->combinedFw &&
            t->c1Chunk * 16 == t->inChannels &&
            6 * t->inChannels * t->outChannels * bytes >= 256 * 1024 &&
            std::max(6 * t->outChannels + (t->rowTile + 1) * t->width,
                     3 * t->outChannels + 2 * t->rowTile * t->width) * t->inChannels * bytes +
                DivUp(t->outChannels * 4, 64) * 64 <= (512 - 16) * 1024 &&
            t->cubeCores >= 3 && t->batches * (t->height / t->rowTile) >= 4 * t->cubeCores &&
            (t->numChunks == 1 || (t->batches > 1 && t->chunkSpan * (t->height / t->rowTile) >= t->cubeCores));
        if (residentWeights) {
            const int64_t phaseElems = DivUp(t->mTile * t->nTile, 256) * 256;
            const int64_t extraBytes = 6 * t->cubeCores * 2 * phaseElems * bytes;
            workspace[0] = platform.GetLibApiWorkSpaceSize() + cubeWorkBytes + extraBytes;
            c->SetBlockDim(t->cubeCores);
            c->SetScheduleMode(1);
            c->SetTilingKey(GET_TPL_TILING_KEY(78));
            return ge::GRAPH_SUCCESS;
        }
        if (!fp16 && t->stride == 2 && t->dilation == 1 && t->pad == 1 &&
            t->kh == 3 && t->kw == 3 &&
            t->oh >= 2 * t->height - 1 && t->oh <= 2 * t->height &&
            t->ow >= 2 * t->width - 1 && t->ow <= 2 * t->width &&
            t->width % 16 == 0 && t->inChannels % 16 == 0 && t->outChannels % 32 == 0 &&
            t->outChannels <= 64 && t->nTile == t->outChannels && !t->combinedFw &&
            t->c1Chunk * 8 == t->inChannels && t->cubeCores >= 3 && t->height % t->rowTile == 0) {
            const int64_t a1Bytes = (t->rowTile + 1) * t->width * t->inChannels * bytes;
            const int64_t b1Bytes = 6 * t->inChannels * t->outChannels * bytes;
            const int64_t biasBytes = t->hasBias ? DivUp(t->outChannels * 4, 64) * 64 : 0;
            const int64_t rowsPerBatch = t->height / t->rowTile;
            if (2 * a1Bytes + b1Bytes + biasBytes <= 504 * 1024 &&
                t->mTile * t->nTile * 8 <= 64 * 1024 &&
                t->mTile * t->nTile * bytes * 4 <= kPhaseUbBytes &&
                t->batches * rowsPerBatch >= 2 * t->cubeCores) {
                // Cover the first task on every core, plus the heavy phase's input halo.
                const int64_t heavyCores = t->cubeCores - (t->cubeCores + 1) / 3;
                const int64_t firstRows = heavyCores * t->rowTile;
                const bool splitRows = firstRows + 1 < t->height;
                // Require full K pairs and leave one vector worker per cube
                // available to pack inputs while the other workers group the weights.
                const bool fullWeightSlices = splitRows && t->mTile == 128 &&
                    t->inChannels % (2 * 64) == 0 && t->inChannels / 16 <= t->cubeCores;
                if (fullWeightSlices) {
                    t->chunkSpan = firstRows;
                    t->smallRows = kResidentSplitStream;
                    t->numChunks = 3;
                    const int64_t slotPhase = DivUp(t->mTile * t->nTile, 256) * 256;
                    const int64_t extraOutput = (kResidentSplitSlots - 2) * t->cubeCores * 2 * slotPhase * bytes;
                    workspace[0] = platform.GetLibApiWorkSpaceSize() + cubeWorkBytes + extraOutput;
                    c->SetBlockDim(t->cubeCores);
                    c->SetScheduleMode(1);
                    c->SetTilingKey(GET_TPL_TILING_KEY(73));
                    return ge::GRAPH_SUCCESS;
                }
            }
        }
    }
    // Restore the original row pitch before planning the generic kernel.
    t->width = logicalWidth;
    t->ow = logicalOutputWidth;
    t->alignedPhase = 0;
    // The general mixed kernel uses independent phases and one tile per task.
    if (TileCube(*t, bytes, cubeCores, cubeWorkBytes, fullInput, false)) {
        workspace[0] = platform.GetLibApiWorkSpaceSize() + cubeWorkBytes;
        c->SetBlockDim(t->cubeCores);
        c->SetScheduleMode(1);
        c->SetTilingKey(fp16 ? GET_TPL_TILING_KEY(2) : GET_TPL_TILING_KEY(3));
        return ge::GRAPH_SUCCESS;
    }
    // A compact vector tile amortizes staging without launching both core types.
    const bool small = TileSmall(*t, bytes);
    {
        int64_t blocks = std::min<int64_t>(t->tasks, vecCores);
        if (small && t->stride == 2 && t->oh > 1 && t->tasks > vecCores) {
            // Keep input and weights resident for each phase when one
            // owner per phase still occupies at least half of the AIVs.
            const int64_t owners = t->batches * t->outChannels * 2;
            if (owners <= blocks && owners * 2 >= blocks) blocks = owners;
        }
        c->SetBlockDim(blocks);
        workspace[0] = 0;
        c->SetTilingKey(fp16 ? GET_TPL_TILING_KEY(0) : GET_TPL_TILING_KEY(1));
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus Tiling(gert::TilingContext* c) {
    auto packed = c->GetTilingData<ConvTranspose2DTilingData>();
    if (!packed) return ge::GRAPH_FAILED;
    ConvTranspose2DPlan plan{};
    const auto status = BuildTiling(c, &plan);
    if (status != ge::GRAPH_SUCCESS) return status;
    packed->tasks = plan.tasks;
    packed->packedPlane = plan.packedPlane;
    packed->batches = plan.batches;
    packed->inChannels = plan.inChannels;
    packed->outChannels = plan.outChannels;
    packed->height = plan.height;
    packed->width = plan.width;
    packed->kh = plan.kh;
    packed->kw = plan.kw;
    packed->oh = plan.oh;
    packed->ow = plan.ow;
    packed->stride = plan.stride;
    packed->dilation = plan.dilation;
    packed->phases = plan.phases;
    packed->tiles = plan.tiles;
    packed->smallRows = plan.smallRows;
    packed->xLeft = plan.xLeft;
    packed->cubeCores = plan.cubeCores;
    packed->mTile = plan.mTile;
    packed->nTile = plan.nTile;
    packed->kTile = plan.kTile;
    packed->c1Chunk = plan.c1Chunk;
    packed->rowTile = plan.rowTile;
    packed->numChunks = plan.numChunks;
    packed->chunkSpan = plan.chunkSpan;
    packed->alignedPhase = plan.alignedPhase;
    packed->combinedFw = plan.combinedFw;
    packed->pad = plan.pad;
    packed->hasBias = plan.hasBias;
    packed->balancedRowTiles[0] = plan.balancedRowTiles[0];
    packed->balancedRowTiles[1] = plan.balancedRowTiles[1];
    packed->reserved = 0;
    if (
        packed->tasks != plan.tasks ||
        packed->batches != plan.batches ||
        packed->inChannels != plan.inChannels ||
        packed->outChannels != plan.outChannels ||
        packed->height != plan.height ||
        packed->width != plan.width ||
        packed->kh != plan.kh ||
        packed->kw != plan.kw ||
        packed->oh != plan.oh ||
        packed->ow != plan.ow ||
        packed->stride != plan.stride ||
        packed->dilation != plan.dilation ||
        packed->phases != plan.phases ||
        packed->tiles != plan.tiles ||
        packed->smallRows != plan.smallRows ||
        packed->xLeft != plan.xLeft ||
        packed->cubeCores != plan.cubeCores ||
        packed->alignedPhase != plan.alignedPhase ||
        packed->combinedFw != plan.combinedFw ||
        packed->pad != plan.pad ||
        packed->hasBias != plan.hasBias) return ge::GRAPH_FAILED;
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus Parse(gert::TilingParseContext*){return ge::GRAPH_SUCCESS;}
struct ConvTranspose2DCompileInfo{};
IMPL_OP_OPTILING(ConvTranspose2D).Tiling(Tiling, 4096).TilingParse<ConvTranspose2DCompileInfo>(Parse);
}
