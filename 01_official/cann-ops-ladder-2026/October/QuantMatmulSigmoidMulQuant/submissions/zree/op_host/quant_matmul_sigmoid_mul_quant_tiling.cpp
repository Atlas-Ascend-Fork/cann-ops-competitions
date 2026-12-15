#include <algorithm>
#include <cstdint>
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/quant_matmul_sigmoid_mul_quant_tiling_data.h"
#include "../op_kernel/quant_matmul_sigmoid_mul_quant_tiling_key.h"

namespace optiling {
namespace {

static uint64_t Align256(uint64_t v) { return (v + 255) / 256 * 256; }
static uint32_t Align16(uint32_t v) { return (v + 15) / 16 * 16; }
static uint32_t Align32(uint32_t v) { return (v + 31) / 32 * 32; }
static uint32_t Align64(uint32_t v) { return (v + 63) / 64 * 64; }

static uint64_t UbCapacityHalf(uint64_t ubBytes, uint32_t vecTile, bool isKey2 = false)
{
    if (isKey2) {
        // Key 2 uses 12 B/lane full-overlap single-iBuf (iBuf[4B] + f[4B] + g[4B]) + 2560B BG-stagger/scalars + 512B top reserve.
        const uint64_t work = 12ULL * vecTile + 2560ULL + 512ULL;
        return work < ubBytes ? (ubBytes - work) / sizeof(uint16_t) : 0;
    }
    // Double-buffered iBase[2](8B/lane) + f(4B) + g(4B) = 16B/lane for full MTE2||V overlap on cold L2.
    const uint64_t work = 16ULL * vecTile + QUANT_MATMUL_UB_STAGGER +
        uint64_t(QUANT_MATMUL_REDUCE_BYTES) + QUANT_MATMUL_API_UB_RESERVE;
    return work < ubBytes ? (ubBytes - work) / sizeof(uint16_t) : 0;
}

static bool ChooseResidentPlan(uint64_t ubBytes, uint64_t maxElemsPerAiv, uint64_t tileElemsPerAiv,
    uint32_t& vecTile, uint32_t& localHalf, bool isKey2 = false)
{
    // Add 128-element tail slack only when maxElemsPerAiv isn't already 128-element aligned on Key 2.
    const uint64_t paddedNeed = (isKey2 && (maxElemsPerAiv & 127ULL) == 0ULL)
        ? maxElemsPerAiv
        : (((maxElemsPerAiv + 127ULL) / 128ULL) * 128ULL + 128ULL);
    if (isKey2) {
        static constexpr uint32_t kKey2Vts[] = {8192U, 7168U, 6144U, 5120U, 4096U, 3072U, 2048U, 1024U};
        for (size_t idx = 0; idx < sizeof(kKey2Vts) / sizeof(kKey2Vts[0]); ++idx) {
            const uint32_t vt = kKey2Vts[idx];
            if (idx + 1 < sizeof(kKey2Vts) / sizeof(kKey2Vts[0]) && tileElemsPerAiv <= kKey2Vts[idx + 1]) {
                continue;
            }
            const uint64_t cap = UbCapacityHalf(ubBytes, vt, true);
            const uint64_t need = std::max<uint64_t>(vt, paddedNeed);
            if (need <= cap) {
                vecTile = vt;
                localHalf = static_cast<uint32_t>(need);
                return true;
            }
        }
        return false;
    }
    for (uint32_t vt : {QUANT_MATMUL_VEC_TILE_LARGE, QUANT_MATMUL_VEC_TILE_MID,
                        QUANT_MATMUL_VEC_TILE, QUANT_MATMUL_VEC_TILE_SMALL}) {
        // Avoid oversizing vecTile beyond one full AIV tile (preserves 1-batch vt=4096 on #06/#07!).
        if (vt == QUANT_MATMUL_VEC_TILE_LARGE && tileElemsPerAiv <= QUANT_MATMUL_VEC_TILE_MID) continue;
        if (vt == QUANT_MATMUL_VEC_TILE_MID && tileElemsPerAiv <= QUANT_MATMUL_VEC_TILE) continue;
        if (vt == QUANT_MATMUL_VEC_TILE && tileElemsPerAiv <= QUANT_MATMUL_VEC_TILE_SMALL) continue;
        const uint64_t cap = UbCapacityHalf(ubBytes, vt, false);
        const uint64_t need = std::max<uint64_t>(vt, paddedNeed);
        if (need <= cap) {
            vecTile = vt;
            localHalf = static_cast<uint32_t>(need);
            return true;
        }
    }
    return false;
}

static uint32_t ChooseSpillVecTile(uint64_t ubBytes, uint32_t uPitch)
{
    // Spill working UB adds Ping-Pong bufU[2] (4B/lane) => 20B/lane.
    const uint64_t overhead = QUANT_MATMUL_UB_STAGGER +
        QUANT_MATMUL_REDUCE_BYTES + QUANT_MATMUL_API_UB_RESERVE;
    const uint64_t maxVt = (ubBytes > overhead) ? ((ubBytes - overhead) / 20ULL / 128ULL) * 128ULL : 0ULL;
    // Align spill vectorTile up to an exact Pass-2 full-row multiple when it fits UB (e.g. #12: 4*2080=8320 <= 8576).
    if (uPitch > 0U && uPitch <= maxVt) {
        const uint32_t rowsFit = static_cast<uint32_t>(maxVt / uPitch);
        const uint32_t exactVt = ((rowsFit * uPitch + 127U) / 128U) * 128U;
        if (rowsFit >= 1U && exactVt >= QUANT_MATMUL_VEC_TILE_SPILL && exactVt <= maxVt) {
            return exactVt;
        }
    }
    for (uint32_t vt : {QUANT_MATMUL_VEC_TILE_SPILL, 6144U, 5120U, QUANT_MATMUL_VEC_TILE_LARGE,
                        QUANT_MATMUL_VEC_TILE_MID, QUANT_MATMUL_VEC_TILE, QUANT_MATMUL_VEC_TILE_SMALL}) {
        if (vt <= maxVt) return vt;
    }
    return QUANT_MATMUL_VEC_TILE_SMALL;
}

// Exact per-core load under quotient-remainder reverse-tail 2D partitioning.
static void ComputeMax2DLoad(uint32_t m, uint32_t n, uint32_t tM, uint32_t tN, uint32_t cores,
    bool dual, uint32_t& maxTilesOut, uint32_t& maxFullOut, uint64_t& maxElemsOut)
{
    const uint32_t rTiles = (m + tM - 1) / tM;
    const uint32_t cTiles = (n + tN - 1) / tN;
    const uint32_t maxRowsAiv = dual ? (tM + 1) / 2 : tM;
    const uint32_t remCols = n % tN;
    const bool splitTail = (cTiles > 1) && (remCols != 0);
    const uint32_t fullStride = Align32(tN);
    const uint32_t tailStride = Align32(remCols ? remCols : tN);
    if (!splitTail) {
        const uint32_t tasks = rTiles * cTiles;
        const uint32_t maxTiles = (tasks + cores - 1) / cores;
        maxTilesOut = maxTiles;
        maxFullOut = maxTiles;
        maxElemsOut = uint64_t(maxTiles) * maxRowsAiv * fullStride;
        return;
    }
    const uint32_t fullTasks = rTiles * (cTiles - 1);
    const uint32_t qF = fullTasks / cores, rF = fullTasks % cores;
    const uint32_t qT = rTiles / cores, rT = rTiles % cores;
    const uint32_t nLight = (rF > 0U) ? (cores - rF) : 0U;
    const uint32_t cap = (remCols <= tN / 4U) ? 3U : 1U;
    const uint32_t lightAbsorb = (nLight > 0U) ? std::min(rT, nLight * cap) : 0U;
    const uint32_t leftover = rT - lightAbsorb;
    const uint32_t qL = nLight ? (lightAbsorb / nLight) : 0U;
    const uint32_t rL = nLight ? (lightAbsorb % nLight) : 0U;
    uint32_t maxT = 0, maxF = 0;
    uint64_t maxE = 0;
    for (uint32_t c = 0; c < cores; ++c) {
        const uint32_t fCnt = qF + (c < rF ? 1U : 0U);
        const uint32_t rev = cores - 1 - c;
        const uint32_t tCnt = (rev < nLight)
            ? (qT + qL + (rev < rL ? 1U : 0U))
            : (qT + ((rev - nLight) < leftover ? 1U : 0U));
        if (fCnt + tCnt > maxT) maxT = fCnt + tCnt;
        if (fCnt > maxF) maxF = fCnt;
        const uint64_t e = uint64_t(maxRowsAiv) * (uint64_t(fCnt) * fullStride + uint64_t(tCnt) * tailStride);
        if (e > maxE) maxE = e;
    }
    maxTilesOut = maxT;
    maxFullOut = maxF;
    maxElemsOut = maxE;
}

struct PlanChoice {
    bool valid = false;
    double cost = 1e30;
    uint32_t partitionMode = 0; // 0: 2D grid, 1: M-strip
    uint32_t tileM = 64;
    uint32_t tileN = 128;
    uint32_t stripM = 64;
    uint32_t cores = 1;
    uint32_t workers = 1;
    bool dualAiv = false;
    uint32_t vecTile = QUANT_MATMUL_VEC_TILE;
    uint32_t localHalf = 0;
    uint32_t splitK = 1;
    uint32_t kChunk = 0;
    uint32_t maxTiles = 1;
};

static double PipelineCost(double cubeUs, double vecUs, uint32_t maxTiles, uint32_t workers)
{
    const double syncUs = workers > 1 ? (workers >= 24U ? 2.4 : 0.8) : 0.0;
    if (maxTiles <= 1) {
        return cubeUs + vecUs + syncUs;
    }
    const double firstCube = cubeUs / double(maxTiles);
    const double restCube = cubeUs - firstCube;
    return firstCube + std::max(restCube, 0.72 * vecUs) + 0.28 * vecUs + syncUs;
}

static PlanChoice Eval2D(uint32_t m, uint32_t n, uint32_t k, uint32_t cM, uint32_t cN,
    bool ta, bool tb, uint32_t numAic, uint32_t numAiv, uint64_t ubBytes, bool forceSpill, bool prePadded = false)
{
    PlanChoice best;
    const uint32_t tM = std::min(m, cM);
    const uint32_t tN = std::min(n, cN);
    const uint32_t rTiles = (m + tM - 1) / tM;
    const uint32_t cTiles = (n + tN - 1) / tN;
    const uint32_t tasks = rTiles * cTiles;
    const uint32_t maxCores = std::min(numAic, numAiv / 2U);
    const uint32_t cores = std::min(tasks, maxCores);
    if (!cores) return best;

    {
        const bool dual = true;
        const uint32_t workers = cores * 2U;
        const uint32_t maxRowsAiv = (tM + 1) / 2;
        const uint64_t tileElemsAiv = uint64_t(maxRowsAiv) * Align32(tN);
        uint32_t maxTiles = 0, maxFull = 0;
        uint64_t maxElems = 0;
        ComputeMax2DLoad(m, n, tM, tN, cores, dual, maxTiles, maxFull, maxElems);

        const uint32_t l1PadM = ta ? Align32(tM) : Align16(tM);
        const uint32_t l1PadN = tb ? Align16(tN) : Align32(tN);
        const uint32_t kCap = std::min(98304U / l1PadM, 147456U / l1PadN);
        const bool singleTileStream = (maxTiles == 1U) && (k >= 512U) && (kCap >= 256U);
        const bool willBeKey2 = (!singleTileStream) && (Align32(k) <= kCap) && (Align32(k) <= 2048U);

        uint32_t vt = QUANT_MATMUL_VEC_TILE;
        uint32_t localHalf = 0;
        if (!forceSpill) {
            if (!ChooseResidentPlan(ubBytes, maxElems, tileElemsAiv, vt, localHalf, willBeKey2)) {
                vt = ChooseSpillVecTile(ubBytes, Align32(n));
                localHalf = 0;
            }
        } else {
            vt = ChooseSpillVecTile(ubBytes, Align32(n));
            localHalf = 0;
        }

        const uint32_t padM = Align16(tM);
        const uint32_t padN = Align16(tN);
        const uint32_t mpN = tb ? padN : Align32(tN);
        const double l0cFactor = (uint64_t(padM) * mpN * 4 <= 65536ULL) ? 1.0 : 1.06;
        // Strided narrow Nd2Nz (dValue < 96B when !tb or < 128B when ta) amplifies L2 transactions.
        const bool stridedNarrowA = ta && (tM < m) && (tM < 128U);
        const bool stridedNarrowB = (!tb) && (tN < n) && (tN < 96U);
        const double aAmp = stridedNarrowA ? (128.0 / double(std::max(32U, Align32(tM)))) : 1.0;
        const double bAmp = stridedNarrowB ? (128.0 / double(std::max(32U, Align32(tN)))) : 1.0;
        const double stridedRows = (stridedNarrowA ? 1.0 : 0.0) + (stridedNarrowB ? 1.0 : 0.0);
        const double l2Contention = (k >= 512U && stridedRows > 0.0) ?
            (1.0 + 0.14 * stridedRows * double(cores - 1U)) : 1.0;
        // Unaligned strided Nd2Nz (non-32B row stride with partial slice) splits every cacheline unless OP-2 pre-pads.
        const bool unalStridedA = !prePadded && ta && (tM < m) && (m % 32U != 0U);
        const bool unalStridedB = !prePadded && (!tb) && (tN < n) && (n % 32U != 0U);
        const double aUnal = prePadded ? 1.0 : (unalStridedA ? 2.60 : ((ta ? (m % 32U != 0U) : (k % 32U != 0U)) ? 1.35 : 1.0));
        const double bUnal = prePadded ? 1.0 : (unalStridedB ? 2.60 : ((tb ? (k % 32U != 0U) : (n % 32U != 0U)) ? 1.35 : 1.0));
        const double streamPenalty = (Align32(k) > kCap) ? 1.08 : 1.0;
        // 2-level Roofline AIC model (cold HBM scales with active AICs up to 800 GB/s; L2 reuse 1.6 TB/s
        // for aligned layouts or 480 GB/s when unaligned-strided Nd2Nz amplifies cachelines).
        const uint32_t remC = n % tN;
        const uint32_t tailPadN = remC ? Align16(remC) : padN;
        const uint32_t tailTiles = maxTiles - maxFull;
        const double effMacTiles = double(maxFull) + double(tailTiles) * (double(tailPadN) / double(padN));
        const double fullByteTerm = aAmp * aUnal * double(padM) + bAmp * bUnal * double(padN);
        const double tailByteTerm = aAmp * aUnal * double(padM) + bAmp * bUnal * double(tailPadN);
        const double effByteTiles = double(maxFull) + double(tailTiles) * (tailByteTerm / fullByteTerm);
        const double coreCubeUs = streamPenalty * (
            l0cFactor * double(padM) * padN * effMacTiles * (double(k) + 64.0) / 1.4e7 +
            l2Contention * fullByteTerm * effByteTiles * double(k) / 1.5e5 + double(maxTiles) * 0.55);
        // Full-K L1 row caching amortizes A loads across consecutive row tiles on the same core.
        const double effCTiles = (Align32(k) <= kCap && maxTiles > 1U) ?
            std::max(1.0, double(cTiles) / std::min(double(cTiles), double(maxTiles))) : double(cTiles);
        const double coldHbm = (aAmp * aUnal * double(m) + bAmp * bUnal * double(n)) * double(k);
        const double chipBytes = (aAmp * aUnal * double(m) * effCTiles +
                                  bAmp * bUnal * double(n) * double(rTiles)) * double(k);
        const double l2Reuse = std::max(0.0, chipBytes - coldHbm);
        const double hbmBw = std::min(8.0e5, double(cores) * 5.5e4);
        const double l2Bw = (unalStridedA || unalStridedB || k >= 2048U) ? 4.8e5 : 1.6e6;
        const double chipL2Us = coldHbm / hbmBw + l2Reuse / l2Bw;
        double cubeUs = std::max(coreCubeUs, chipL2Us);
        if (maxTiles == 1U && workers >= 24U && k >= 1024U) {
            cubeUs = std::max(cubeUs, chipBytes / 2.2e5);
        }
        const double vtPenalty = (vt < QUANT_MATMUL_VEC_TILE) ? 1.30 : 1.0;
        const double burstPenalty = (!localHalf && tN < 256) ? 1.25 : 1.0;
        const double wideFactor = (tN >= 256U && (n % 32U == 0U)) ? 0.94 : 1.0;
        const double vecUs = wideFactor * (double(maxElems) / 4096.0) *
            (localHalf ? 1.85 * vtPenalty : 2.55 * burstPenalty) + double(maxTiles) * 0.48;
        const double cost = PipelineCost(cubeUs, vecUs, maxTiles, workers);

        if (!best.valid || cost < best.cost) {
            best.valid = true;
            best.cost = cost;
            // Use Col-Major (partitionMode=2) on UB-resident wide tiles (e.g. #10) to pin B in L1B;
            // spill (#12) stays Row-Major so A stays pinned and Pass-2 uGm stays contiguous!
            best.partitionMode = (localHalf > 0U && maxTiles > 1U && tN > tM && rTiles >= 2U * cTiles) ? 2U : 0U;
            best.tileM = tM;
            best.tileN = tN;
            best.stripM = tM;
            best.cores = cores;
            best.workers = workers;
            best.dualAiv = dual;
            best.vecTile = vt;
            best.localHalf = localHalf;
            best.splitK = 1;
            best.kChunk = k;
            best.maxTiles = maxTiles;
        }
    }
    return best;
}

// Native Split-K 2D plan: when spatial tiles < numAic and K is deep/strided, split K across
// multiple AICs per spatial tile and perform exact INT32 reduction across paired AIVs in UB.
static PlanChoice EvalSplitK(uint32_t m, uint32_t n, uint32_t k, uint32_t cM, uint32_t cN,
    uint32_t splitK, bool ta, bool tb, uint32_t numAic, uint32_t numAiv, uint64_t ubBytes)
{
    PlanChoice p;
    if (splitK < 2U || k < 64U) return p;
    const uint32_t tM = std::min(m, cM);
    const uint32_t tN = std::min(n, cN);
    const uint32_t rTiles = (m + tM - 1) / tM;
    const uint32_t cTiles = (n + tN - 1) / tN;
    const uint32_t spatialTasks = rTiles * cTiles;
    const uint32_t cores = spatialTasks * splitK;
    if (!cores || cores > numAic || cores * 2 > numAiv || tM < 2 || m < 2) return p;

    // Align kChunk to 512B DMA burst boundaries for deep K (non-512B kStart slows Nd2Nz by +5us on 910B3!).
    uint32_t kChunk = Align32((k + splitK - 1U) / splitK);
    if (k >= 1024U) {
        const uint32_t k512 = ((k + splitK - 1U) / splitK + 511U) & ~511U;
        if (uint64_t(splitK - 1U) * k512 < k) {
            kChunk = k512;
        } else if (k >= 2048U && (k % 512U) == 0U) {
            return p;
        }
    }
    if (kChunk < 32U || uint64_t(splitK - 1U) * kChunk >= k) return p;

    const uint32_t slotStride = Align32(std::min(n, tN));
    const uint32_t slotElems = Align64(tM * slotStride);
    // Keep partial INT32 buffers comfortably L2-resident (<= 8 MiB).
    if (uint64_t(cores) * slotElems * sizeof(int32_t) > 8ULL * 1024 * 1024) return p;

    const uint32_t workers = cores * 2U;
    const uint32_t tileWorkers = splitK * 2U;
    const uint32_t maxRowsAiv = (tM + tileWorkers - 1U) / tileWorkers;
    const uint64_t maxElems = uint64_t(maxRowsAiv) * Align32(tN);

    uint32_t vt = QUANT_MATMUL_VEC_TILE;
    uint32_t localHalf = 0;
    if (!ChooseResidentPlan(ubBytes, maxElems, maxElems, vt, localHalf)) return p;

    const uint32_t padM = Align16(tM);
    const uint32_t padN = Align16(tN);
    const double l0cFactor = (uint64_t(padM) * padN * 4 <= 65536ULL) ? 1.0 : 1.06;
    const bool stridedNarrowA = ta && (tM < m) && (tM < 128U);
    const bool stridedNarrowB = (!tb) && (tN < n) && (tN < 128U);
    const double aAmp = stridedNarrowA ? (128.0 / double(std::max(32U, Align32(tM)))) : 1.0;
    const double bAmp = stridedNarrowB ? (128.0 / double(std::max(32U, Align32(tN)))) : 1.0;
    const double stridedRows = (stridedNarrowA ? 1.0 : 0.0) + (stridedNarrowB ? 1.0 : 0.0);
    const double l2Contention = (kChunk >= 256U && stridedRows > 0.0) ?
        (1.0 + 0.14 * stridedRows * double(cores - 1U)) : 1.0;
    const bool unalStridedA = ta && (tM < m) && (m % 32U != 0U);
    const bool unalStridedB = (!tb) && (tN < n) && (n % 32U != 0U);
    const double aUnal = unalStridedA ? 2.60 : ((ta ? (m % 32U != 0U) : (k % 32U != 0U)) ? 1.35 : 1.0);
    const double bUnal = unalStridedB ? 2.60 : ((tb ? (k % 32U != 0U) : (n % 32U != 0U)) ? 1.35 : 1.0);
    const uint32_t l1PadM = ta ? Align32(tM) : Align16(tM);
    const uint32_t l1PadN = tb ? Align16(tN) : Align32(tN);
    const uint32_t kCap = std::min(98304U / l1PadM, 147456U / l1PadN);
    const double streamPenalty = (Align32(kChunk) > kCap) ? 1.08 : 1.0;

    // Unified 2-level Roofline AIC model (matching Eval2D constants).
    const double coreCubeUs = streamPenalty * (
        l0cFactor * double(padM) * padN * (double(kChunk) + 64.0) / 1.4e7 +
        l2Contention * (aAmp * aUnal * double(padM) + bAmp * bUnal * double(padN)) * double(kChunk) / 1.5e5 + 0.55);
    const double coldHbm = (aAmp * aUnal * double(m) + bAmp * bUnal * double(n)) * double(k);
    const double chipBytes = (aAmp * aUnal * double(m) * double(cTiles) +
                              bAmp * bUnal * double(n) * double(rTiles)) * double(k);
    const double l2Reuse = std::max(0.0, chipBytes - coldHbm);
    const double hbmBw = std::min(8.0e5, double(cores) * 5.5e4);
    const double l2Bw = (unalStridedA || unalStridedB) ? 4.8e5 : 1.6e6;
    const double chipL2Us = coldHbm / hbmBw + l2Reuse / l2Bw;
    const double cubeUs = std::max(coreCubeUs, chipL2Us);
    const double syncUs = 1.8;
    const double reduceUs = (double(splitK) * double(maxElems) / 4096.0) * 0.55 + double(splitK) * 0.14;
    const double vtPenalty = (vt < QUANT_MATMUL_VEC_TILE) ? 1.30 : 1.0;
    const double vecUs = reduceUs + (double(maxElems) / 4096.0) * 1.85 * vtPenalty + 0.48;
    const double cost = cubeUs + vecUs + syncUs;

    p.valid = true;
    p.cost = cost;
    p.partitionMode = 0;
    p.tileM = tM;
    p.tileN = tN;
    p.stripM = tM;
    p.cores = cores;
    p.workers = workers;
    p.dualAiv = true;
    p.vecTile = vt;
    p.localHalf = localHalf;
    p.splitK = splitK;
    p.kChunk = kChunk;
    return p;
}

static PlanChoice EvalStrip(uint32_t m, uint32_t n, uint32_t k, uint32_t stripM, uint32_t cN,
    bool ta, bool tb, bool dual, uint32_t numAic, uint32_t numAiv, uint64_t ubBytes)
{
    PlanChoice p;
    const uint32_t tM = std::min(m, stripM);
    const uint32_t tN = std::min(n, cN);
    const uint32_t strips = (m + stripM - 1) / stripM;
    const uint32_t cTiles = (n + tN - 1) / tN;
    const uint32_t cores = std::min(strips, numAic);
    if (!cores) return p;
    if (dual && (cores * 2 > numAiv || stripM < 2)) return p;
    const uint32_t workers = dual ? cores * 2 : cores;
    const uint32_t maxStrips = (strips + cores - 1) / cores;
    const uint32_t myRows = dual ? std::min(tM, stripM / 2) : tM;
    const uint32_t fullCols = n / tN;
    const uint32_t remCols = n % tN;
    const uint64_t rowPacked = uint64_t(fullCols) * Align32(tN) + (remCols ? Align32(remCols) : 0);
    const uint64_t maxElems = uint64_t(maxStrips) * myRows * rowPacked;

    const uint64_t tileElemsAiv = uint64_t(myRows) * Align32(tN);
    uint32_t vt = QUANT_MATMUL_VEC_TILE;
    uint32_t localHalf = 0;
    if (!ChooseResidentPlan(ubBytes, maxElems, tileElemsAiv, vt, localHalf)) return p;

    const uint32_t padM = Align16(tM);
    const uint32_t padN = Align16(tN);
    const uint32_t padRemN = remCols ? Align16(remCols) : 0;
    const double l0cFactor = (uint64_t(padM) * padN * 4 <= 65536ULL) ? 1.0 : 1.05;
    const bool stridedNarrowA = ta && (tM < m) && (tM < 128U);
    const bool stridedNarrowB = (!tb) && (tN < n) && (tN < 128U);
    const double aAmp = stridedNarrowA ? (128.0 / double(std::max(32U, Align32(tM)))) : 1.0;
    const double bAmp = stridedNarrowB ? (128.0 / double(std::max(32U, Align32(tN)))) : 1.0;
    const bool unalStridedA = ta && (tM < m) && (m % 32U != 0U);
    const bool unalStridedB = (!tb) && (tN < n) && (n % 32U != 0U);
    const double aUnal = unalStridedA ? 2.60 : ((ta ? (m % 32U != 0U) : (k % 32U != 0U)) ? 1.35 : 1.0);
    const double bUnal = unalStridedB ? 2.60 : ((tb ? (k % 32U != 0U) : (n % 32U != 0U)) ? 1.35 : 1.0);
    const uint32_t l1PadM = ta ? Align32(tM) : Align16(tM);
    const uint32_t l1PadN = tb ? Align16(tN) : Align32(tN);
    const uint32_t kCap = std::min(98304U / l1PadM, 147456U / l1PadN);
    const double streamPenalty = (Align32(k) > kCap) ? 1.08 : 1.0;
    const double sumPadN = double(fullCols) * padN + double(padRemN);
    const double sumPadMN = double(padM) * sumPadN;
    const uint32_t maxTiles = maxStrips * cTiles;
    const uint32_t effPipeTiles = maxStrips * (fullCols + (remCols >= tN / 2U ? 1U : 0U));
    const double coreCubeUs = maxStrips * streamPenalty * (
        l0cFactor * sumPadMN * (double(k) + 64.0) / 1.4e7 +
        (aAmp * aUnal * double(cTiles) * padM + bAmp * bUnal * sumPadN) * double(k) / 1.5e5 + double(cTiles) * 0.55);
    const double chipBytes = (aAmp * aUnal * double(m) * double(cTiles) +
                              bAmp * bUnal * double(n) * double(strips)) * double(k);
    const double cubeUs = std::max(coreCubeUs, chipBytes / 4.8e5);
    const double vtPenalty = (vt < QUANT_MATMUL_VEC_TILE) ? 1.30 : 1.0;
    const double vecUs = (double(maxElems) / 4096.0) * 1.85 * vtPenalty + double(maxTiles) * 0.48;

    p.valid = true;
    p.cost = PipelineCost(cubeUs, vecUs, std::max(1U, effPipeTiles), workers);
    p.partitionMode = 1;
    p.tileM = tM;
    p.tileN = tN;
    p.stripM = stripM;
    p.cores = cores;
    p.workers = workers;
    p.dualAiv = dual;
    p.vecTile = vt;
    p.localHalf = localHalf;
    p.maxTiles = maxTiles;
    return p;
}

// Balanced M-slice partition (partitionMode=3): eliminates quotient-remainder tile skew across numAic
// when M is large, N <= 1024, and full K fits in L1 (e.g. #13 8192x256x64, #11 2048x1024x256).
static PlanChoice EvalBalancedM(uint32_t m, uint32_t n, uint32_t k, uint32_t cN, uint32_t mAlign,
    bool ta, bool tb, uint32_t numAic, uint32_t numAiv, uint64_t ubBytes)
{
    PlanChoice p;
    const uint32_t cores = std::min(numAic, numAiv / 2U);
    if (cores < 2U || (mAlign & 1U) != 0U || (m % mAlign) != 0U) return p;
    const uint32_t blocks = m / mAlign;
    if (blocks < cores) return p;
    const uint32_t maxM = ((blocks + cores - 1U) / cores) * mAlign;
    if (maxM < 64U) return p; // Avoid narrow strided M-slices (e.g. #09 512x512x1024 stays on Key 11).
    const uint32_t tN = std::min(n, cN);
    const uint32_t cTiles = (n + tN - 1U) / tN;
    if (cTiles > 4U) return p;
    const uint32_t tM = (maxM <= 128U) ? maxM : 64U;
    const uint32_t l1PadM = ta ? Align32(tM) : Align16(tM);
    const uint32_t l1PadN = tb ? Align16(tN) : Align32(tN);
    const uint32_t kCap = std::min(98304U / l1PadM, 147456U / l1PadN);
    const uint32_t kAligned = Align32(k);
    if (kAligned > kCap || kAligned > 2048U) return p;

    const uint32_t myMTiles = (maxM + tM - 1U) / tM;
    const uint32_t maxTiles = myMTiles * cTiles;
    if (maxTiles < 2U) return p;
    const uint32_t remCols = n % tN;
    const uint32_t fullCols = n / tN;
    const uint64_t rowPacked = uint64_t(fullCols) * Align32(tN) + (remCols ? Align32(remCols) : 0ULL);
    const uint64_t maxElems = uint64_t((maxM + 1U) / 2U) * rowPacked;
    const uint64_t tileElemsAiv = uint64_t((tM + 1U) / 2U) * Align32(tN);

    uint32_t vt = QUANT_MATMUL_VEC_TILE;
    uint32_t localHalf = 0;
    if (!ChooseResidentPlan(ubBytes, maxElems, tileElemsAiv, vt, localHalf, true)) return p;

    const uint32_t workers = cores * 2U;
    const uint32_t padM = Align16(tM);
    const uint32_t padN = Align16(tN);
    const uint32_t mpN = tb ? padN : Align32(tN);
    const double l0cFactor = (uint64_t(padM) * mpN * 4 <= 65536ULL) ? 1.0 : 1.06;
    const bool stridedNarrowA = ta && (tM < m) && (tM < 128U);
    const bool stridedNarrowB = (!tb) && (tN < n) && (tN < 128U);
    const double aAmp = stridedNarrowA ? (128.0 / double(std::max(32U, Align32(tM)))) : 1.0;
    const double bAmp = stridedNarrowB ? (128.0 / double(std::max(32U, Align32(tN)))) : 1.0;
    const bool unalStridedA = ta && (tM < m) && (m % 32U != 0U);
    const bool unalStridedB = (!tb) && (tN < n) && (n % 32U != 0U);
    const double aUnal = unalStridedA ? 2.60 : ((ta ? (m % 32U != 0U) : (k % 32U != 0U)) ? 1.35 : 1.0);
    const double bUnal = unalStridedB ? 2.60 : ((tb ? (k % 32U != 0U) : (n % 32U != 0U)) ? 1.35 : 1.0);
    // A stays L1-resident across all cTiles of each myMTile; B stays L1-resident across all myMTiles when cTiles <= 2!
    const double aCoreBytes = aAmp * aUnal * double(maxM) * double(k);
    const double bCoreBytes = bAmp * bUnal * double(n) * (cTiles <= 2U ? 1.0 : double(myMTiles)) * double(k);
    const double effColTiles = double(fullCols) + (remCols ? (double(Align16(remCols)) / double(padN)) : 0.0);
    const double coreCubeUs =
        l0cFactor * double(padM) * padN * double(myMTiles) * effColTiles * (double(k) + 64.0) / 1.4e7 +
        (aCoreBytes + bCoreBytes) / 1.5e5 + double(maxTiles) * 0.42;
    const double coldHbm = (aAmp * aUnal * double(m) + bAmp * bUnal * double(n)) * double(k);
    const double chipBytes = (aAmp * aUnal * double(m) + bAmp * bUnal * double(n) * double(cores)) * double(k);
    const double l2Reuse = std::max(0.0, chipBytes - coldHbm);
    const double hbmBw = std::min(8.0e5, double(cores) * 5.5e4);
    const double l2Bw = (unalStridedA || unalStridedB) ? 4.8e5 : 1.6e6;
    const double cubeUs = std::max(coreCubeUs, coldHbm / hbmBw + l2Reuse / l2Bw);
    const double wideFactor = (tN >= 128U && (n % 32U == 0U)) ? 0.94 : 1.0;
    const double vtBonus = (vt >= QUANT_MATMUL_VEC_TILE_LARGE) ? 0.96 : 1.0;
    const double vecUs = wideFactor * vtBonus * (double(maxElems) / 4096.0) * 1.85 + double(maxTiles) * 0.38;

    p.valid = true;
    p.cost = PipelineCost(cubeUs, vecUs, maxTiles, workers);
    p.partitionMode = 3;
    p.tileM = tM;
    p.tileN = tN;
    p.stripM = mAlign;
    p.cores = cores;
    p.workers = workers;
    p.dualAiv = true;
    p.vecTile = vt;
    p.localHalf = localHalf;
    p.splitK = 1;
    p.kChunk = k;
    p.maxTiles = maxTiles;
    return p;
}

// Balanced 2D N-slice partition (partitionMode=4): for short-M wide-N shapes (e.g. #14 256x8192x128 TT),
// 4x5 grid with tileM=64 keeps 100% singleL0C=TRUE, loads A ONCE into L1, cuts max AIV load -7.14%,
// and runs the 64x128/96 tail tile FIRST for 2x faster AIV wakeup!
static PlanChoice EvalBalanced2D(uint32_t m, uint32_t n, uint32_t k, uint32_t cM, uint32_t cN, uint32_t nAlign,
    bool ta, bool tb, uint32_t numAic, uint32_t numAiv, uint64_t ubBytes)
{
    PlanChoice p;
    const uint32_t cores = std::min(numAic, numAiv / 2U);
    if (cores < 4U || (m % cM) != 0U || (nAlign & 31U) != 0U || (n % nAlign) != 0U) return p;
    const uint32_t rBands = m / cM;
    if (rBands < 2U || rBands > 4U || (cores % rBands) != 0U) return p;
    const uint32_t cBands = cores / rBands;
    const uint32_t blocks = n / nAlign;
    if (blocks < cBands) return p;
    const uint32_t maxN = ((blocks + cBands - 1U) / cBands) * nAlign;
    if (maxN <= cN) return p;
    const uint32_t tM = cM;
    const uint32_t tN = cN;
    const uint32_t padM = Align16(tM);
    const uint32_t padN = Align16(tN);
    const uint32_t mpN = tb ? padN : Align32(tN);
    // Require singleL0C=TRUE so every tile executes in one Mmad + one Fixpipe!
    if (uint64_t(padM) * mpN * 4ULL > 65536ULL) return p;
    const uint32_t l1PadM = ta ? Align32(tM) : Align16(tM);
    const uint32_t l1PadN = tb ? Align16(tN) : Align32(tN);
    const uint32_t kCap = std::min(98304U / l1PadM, 147456U / l1PadN);
    const uint32_t kAligned = Align32(k);
    if (kAligned > kCap || kAligned > 2048U) return p;

    const uint32_t maxTiles = (maxN + tN - 1U) / tN;
    if (maxTiles < 2U) return p;
    const uint64_t maxElems = uint64_t(tM / 2U) * uint64_t(maxN);
    const uint64_t tileElemsAiv = uint64_t(tM / 2U) * Align32(tN);
    uint32_t vt = QUANT_MATMUL_VEC_TILE;
    uint32_t localHalf = 0;
    if (!ChooseResidentPlan(ubBytes, maxElems, tileElemsAiv, vt, localHalf, true)) return p;

    const uint32_t workers = cores * 2U;
    const bool stridedNarrowA = ta && (tM < m) && (tM < 128U);
    const bool stridedNarrowB = (!tb) && (tN < n) && (tN < 128U);
    const double aAmp = stridedNarrowA ? (128.0 / double(std::max(32U, Align32(tM)))) : 1.0;
    const double bAmp = stridedNarrowB ? (128.0 / double(std::max(32U, Align32(tN)))) : 1.0;
    const double aCoreBytes = aAmp * double(tM) * double(k); // A loaded ONCE into L1 across all N-tiles!
    const double bCoreBytes = bAmp * double(maxN) * double(k);
    const double coreCubeUs =
        double(padM) * double(maxN) * (double(k) + 64.0) / 1.4e7 +
        (aCoreBytes + bCoreBytes) / 1.5e5 + double(maxTiles) * 0.40;
    const double coldHbm = (aAmp * double(m) + bAmp * double(n)) * double(k);
    const double chipBytes = (aAmp * double(m) * double(cBands) + bAmp * double(n) * double(rBands)) * double(k);
    const double l2Reuse = std::max(0.0, chipBytes - coldHbm);
    const double hbmBw = std::min(8.0e5, double(cores) * 5.5e4);
    const double cubeUs = std::max(coreCubeUs, coldHbm / hbmBw + l2Reuse / 1.6e6);
    const uint32_t batchesPerTile = static_cast<uint32_t>((tileElemsAiv + vt - 1ULL) / vt);
    const double vecUs = 0.94 * 0.96 * (double(maxElems) / 4096.0) * 1.85 +
        double(maxTiles) * 0.24 + double(maxTiles * batchesPerTile) * 0.14;

    p.valid = true;
    p.cost = PipelineCost(cubeUs, vecUs, maxTiles, workers);
    p.partitionMode = 4;
    p.tileM = tM;
    p.tileN = tN;
    p.stripM = nAlign;
    p.cores = cores;
    p.workers = workers;
    p.dualAiv = true;
    p.vecTile = vt;
    p.localHalf = localHalf;
    p.splitK = 1;
    p.kChunk = k;
    p.maxTiles = maxTiles;
    return p;
}

static bool Better(const PlanChoice& a, const PlanChoice& b)
{
    if (!a.valid) return false;
    if (!b.valid) return true;
    return a.cost < b.cost;
}

} // namespace

static ge::graphStatus QuantMatmulSigmoidMulQuantTilingFunc(gert::TilingContext* context)
{
    if (!context) return ge::GRAPH_FAILED;
    const auto* a = context->GetInputShape(0);
    const auto* b = context->GetInputShape(1);
    const auto* s1 = context->GetInputShape(2);
    const auto* s2 = context->GetInputShape(3);
    const auto* bias = context->GetOptionalInputShape(4);
    const auto* attrs = context->GetAttrs();
    if (!a || !b || !s1 || !s2 || !context->GetPlatformInfo()) return ge::GRAPH_FAILED;
    const auto* d0 = context->GetInputDesc(0);
    const auto* d1 = context->GetInputDesc(1);
    const auto* d2 = context->GetInputDesc(2);
    const auto* d3 = context->GetInputDesc(3);
    if ((d0 && d0->GetDataType() != ge::DT_INT8) || (d1 && d1->GetDataType() != ge::DT_INT8) ||
        (d2 && d2->GetDataType() != ge::DT_FLOAT) || (d3 && d3->GetDataType() != ge::DT_FLOAT)) {
        return ge::GRAPH_FAILED;
    }
    const auto& as = a->GetStorageShape();
    const auto& bs = b->GetStorageShape();
    const auto& s1s = s1->GetStorageShape();
    const auto& s2s = s2->GetStorageShape();
    if (as.GetDimNum() != 2 || bs.GetDimNum() != 2) return ge::GRAPH_FAILED;
    if (s1s.GetDimNum() != 1 || s1s.GetDim(0) != 1 || s2s.GetDimNum() != 1 || s2s.GetDim(0) != 1)
        return ge::GRAPH_FAILED;
    if (bias && bias->GetStorageShape().GetDimNum() > 0 && bias->GetStorageShape().GetShapeSize() > 0)
        return ge::GRAPH_FAILED;
    const bool* pTa = attrs ? attrs->GetAttrPointer<bool>(0) : nullptr;
    const bool* pTb = attrs ? attrs->GetAttrPointer<bool>(1) : nullptr;
    const bool ta = pTa ? *pTa : false;
    const bool tb = pTb ? *pTb : false;
    const int64_t m64 = as.GetDim(ta ? 1 : 0);
    const int64_t n64 = bs.GetDim(tb ? 0 : 1);
    const int64_t k64 = as.GetDim(ta ? 0 : 1);
    if (k64 != bs.GetDim(tb ? 1 : 0) || m64 < 1 || n64 < 1 || k64 < 1 ||
        m64 > 8192 || n64 > 8192 || k64 > 8192) return ge::GRAPH_FAILED;

    const uint32_t m = static_cast<uint32_t>(m64);
    const uint32_t n = static_cast<uint32_t>(n64);
    const uint32_t k = static_cast<uint32_t>(k64);
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    auto* t = context->GetTilingData<QuantMatmulSigmoidMulQuantTilingData>();
    if (!t) return ge::GRAPH_FAILED;
    *t = {};

    t->small = {m, n, k, ta ? 1U : 0U, tb ? 1U : 0U, Align32(n), 0U, 0U};
    t->m = m; t->n = n; t->k = k; t->transposeX1 = ta; t->transposeX2 = tb;
    t->elements = uint64_t(m) * uint64_t(n);
    t->activationOffset = 0; t->maximaOffset = 0;
    t->slotStride = 0; t->slotElements = 0; t->uPitch = Align32(n); t->splitK = 1;
    t->vectorTile = 0; t->localHalfElements = 0; t->vectorWorkers = 1;
    t->partitionMode = 0; t->stripM = 0; t->kChunk = k;

    uint64_t rawUbBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, rawUbBytes);
    const uint64_t ubBytes = std::min<uint64_t>(rawUbBytes, 196608ULL);
    const uint32_t numAic = std::min(platform.GetCoreNumAic(), 24U);
    const uint32_t numAiv = std::min(platform.GetCoreNumAiv(), 48U);
    if (!numAic || !numAiv || !ubBytes) return ge::GRAPH_FAILED;

    // Dedicated AIV_ONLY tiling keys eliminate I-cache bloat across tiny/short-K paths.
    // Key 0: ultra-lean zero-TPipe 1x1xK (K <= 64) kernel (< 1 KiB ELF), cluster-warmed BD=4.
    if (m == 1 && n == 1 && k <= 64U) {
        t->cores = 1; t->tileM = 1; t->tileN = 1;
        auto* workspace = context->GetWorkspaceSizes(1);
        if (!workspace) return ge::GRAPH_FAILED;
        workspace[0] = 0;
        context->SetBlockDim(std::min(4U, numAic));
        context->SetTilingKey(GET_TPL_TILING_KEY(QUANTMATMULSIGMOIDMULQUANT_TPL_SCH_MODE_0));
        return ge::GRAPH_SUCCESS;
    }

    // Short K exact-FP32 vector matmul paths (K <= 32 => |sum| <= 524288 << 2^24, 100% bit-exact).
    if (t->elements > 1 && t->elements <= QUANT_MATMUL_VECTOR_DOT_ELEMENTS &&
        k <= QUANT_MATMUL_VECTOR_DOT_K) {
        // Key 4: ultra-lean Page-0 single-batch Mul + BlockReduce + 2x PairReduce for aligned K=32 NT shapes.
        if (!ta && tb && k == 32U && m <= 64U && n <= 64U &&
            (n & 7U) == 0U && ((m * n) & 127U) == 0U && uint64_t(m) * n <= 256ULL &&
            (96256ULL + QUANT_MATMUL_API_UB_RESERVE <= ubBytes)) {
            t->cores = 1; t->tileM = 0; t->tileN = n;
            t->uPitch = n;
            t->slotStride = 32U;
            t->slotElements = m * n;
            t->partitionMode = 1U;
            t->small.uPitch = n;
            t->small.slotElements = m * n;
            t->small.partitionMode = 1U;
            auto* workspace = context->GetWorkspaceSizes(1);
            if (!workspace) return ge::GRAPH_FAILED;
            workspace[0] = 0;
            context->SetBlockDim(std::min(8U, numAiv));
            context->SetTilingKey(GET_TPL_TILING_KEY(QUANTMATMULSIGMOIDMULQUANT_TPL_SCH_MODE_4));
            return ge::GRAPH_SUCCESS;
        }
        // Key 3: zero-TPipe 16-bit half-Gather + 1-shot masked vmla + BlockReduce + PairReduce (ta && !tb, M<=8, N<=8, K<=16).
        if (ta && !tb && m <= 8 && n <= 8 && k <= 16U && (16384ULL + QUANT_MATMUL_API_UB_RESERVE <= ubBytes)) {
            t->cores = 1; t->tileM = 0; t->tileN = n;
            t->slotElements = 64U;
            t->slotStride = k;
            t->vectorTile = 16384U;
            t->partitionMode = 3U;
            t->small.slotElements = 64U;
            t->small.partitionMode = 3U;
            auto* workspace = context->GetWorkspaceSizes(1);
            if (!workspace) return ge::GRAPH_FAILED;
            workspace[0] = 0;
            context->SetBlockDim(std::min(8U, numAiv));
            context->SetTilingKey(GET_TPL_TILING_KEY(QUANTMATMULSIGMOIDMULQUANT_TPL_SCH_MODE_3));
            return ge::GRAPH_SUCCESS;
        }
        // Key 5 (tileM == 0): general multi-repeat K-burst FP32 Gather for 64 < M*N <= 512.
        const uint32_t padded = Align64(static_cast<uint32_t>(t->elements));
        const uint32_t aPad = Align64(m * k);
        const uint32_t bPad = Align64(k * n);
        const uint64_t offPhase = uint64_t(padded) * 10ULL + Align64(padded) + 128ULL;
        const uint64_t offScratch = offPhase + uint64_t(padded) * 8ULL + uint64_t(aPad + bPad) * 4ULL;
        const uint64_t castEnd = offScratch + uint64_t(aPad + bPad) * 3ULL;
        const uint64_t phase2End = offPhase + uint64_t(padded) * 14ULL + Align64(padded);
        uint32_t chunkK = std::min(k, std::max(1U, 8192U / padded));
        uint64_t totalUb = 0;
        while (true) {
            const uint64_t gatherEnd = offScratch + 2ULL * chunkK * padded * 4ULL;
            totalUb = Align256(std::max({castEnd, gatherEnd, phase2End}));
            if (totalUb + QUANT_MATMUL_API_UB_RESERVE <= ubBytes || chunkK == 1) break;
            chunkK = std::max(1U, chunkK / 2);
        }
        if (totalUb + QUANT_MATMUL_API_UB_RESERVE <= ubBytes) {
            t->cores = 1; t->tileM = 0; t->tileN = n;
            t->slotElements = padded;
            t->slotStride = chunkK;
            t->vectorTile = static_cast<uint32_t>(totalUb);
            t->partitionMode = 3U;
            auto* workspace = context->GetWorkspaceSizes(1);
            if (!workspace) return ge::GRAPH_FAILED;
            workspace[0] = 0;
            context->SetBlockDim(1);
            context->SetTilingKey(GET_TPL_TILING_KEY(QUANTMATMULSIGMOIDMULQUANT_TPL_SCH_MODE_5));
            return ge::GRAPH_SUCCESS;
        }
    }

    // Key 5 (tileM == m >= 1): bounded scalar fallback for K > 32 && M*N*K <= 512.
    if (uint64_t(m) * n * k <= QUANT_MATMUL_TINY_MACS) {
        t->cores = 1; t->tileM = m; t->tileN = n;
        auto* workspace = context->GetWorkspaceSizes(1);
        if (!workspace) return ge::GRAPH_FAILED;
        workspace[0] = 0;
        context->SetBlockDim(1);
        context->SetTilingKey(GET_TPL_TILING_KEY(QUANTMATMULSIGMOIDMULQUANT_TPL_SCH_MODE_5));
        return ge::GRAPH_SUCCESS;
    }

    // Key 6 (AIV_ONLY, 1 active AIV + BD=8 cluster-warming, ZERO SyncAll, ZERO workspace):
    // Ultra-fast exact-FP32 batched Mul + 2x BlockReduceSum for small K-contiguous B (tb && m<=64, n<=64, k<=64, e.g. #04 31x47x64 TT).
    if (tb && m <= 64 && n <= 64 && k <= 64 &&
        uint64_t(m) * uint64_t(n) * uint64_t(k) <= 160000ULL && (180224ULL <= ubBytes)) {
        t->cores = 1;
        t->vectorWorkers = 1;
        auto* workspace = context->GetWorkspaceSizes(1);
        if (!workspace) return ge::GRAPH_FAILED;
        workspace[0] = 0;
        context->SetBlockDim(std::min(8U, numAiv));
        context->SetTilingKey(GET_TPL_TILING_KEY(QUANTMATMULSIGMOIDMULQUANT_TPL_SCH_MODE_6));
        return ge::GRAPH_SUCCESS;
    }

    // Key 1 fast path (MIX_AIC_1_1, 1 active AIC+AIV + BD=5 cluster-warming, ZERO SyncAll, M-Half overlap):
    // Ultra-lean single-tile Cube + Wave-C AIV for small Cube tiles (m<=64, n<=64, k<=256, e.g. #05).
    if (m <= 64 && n <= 64 && k <= 256 && numAic >= 1 && numAiv >= 1 && (65536ULL <= ubBytes)) {
        const uint32_t padN16 = Align16(n);
        const uint32_t nPad = (n <= 8) ? 8U : ((n <= 16) ? 16U : ((n <= 32) ? 32U : 64U));
        const uint32_t totalElems = Align64(m * nPad);
        t->cores = 1;
        t->tileM = m;
        t->tileN = n;
        t->vectorWorkers = 1;
        t->small.uPitch = nPad;
        t->small.slotElements = totalElems;
        t->small.partitionMode = 4U;
        auto* workspace = context->GetWorkspaceSizes(1);
        if (!workspace) return ge::GRAPH_FAILED;
        const uint64_t ringBytes = ((uint64_t(m) * uint64_t(padN16) * sizeof(int32_t) + 64ULL + 511ULL) & ~511ULL);
        workspace[0] = ringBytes;
        context->SetBlockDim(std::min(4U, std::min(numAic, numAiv / 2U)));
        context->SetScheduleMode(1U);
        context->SetTilingKey(GET_TPL_TILING_KEY(QUANTMATMULSIGMOIDMULQUANT_TPL_SCH_MODE_1));
        return ge::GRAPH_SUCCESS;
    }

    // Key 12 partitionMode=5 (100% UB-resident 2D L0A-stationary + Bulk-512B L1B for aligned TN, e.g. #11 2048x1024x256 TN):
    if (ta && !tb && (m < 16384U) && (n < 16384U) && (m % 16U) == 0U && (k % 32U) == 0U && (n % 512U) == 0U && k <= 256U &&
        t->elements > 65536ULL && ubBytes >= 196608ULL) {
        const uint32_t coresCap = std::min({numAic, numAiv / 2U, 24U});
        const uint32_t nHalves = n / 512U;
        const uint32_t rBands = (nHalves > 0U && nHalves <= coresCap) ? std::min(coresCap / nHalves, m / 64U) : 0U;
        const uint32_t maxRowsCore = rBands ? (((m / 16U) + rBands - 1U) / rBands) * 16U : 9999U;
        if (rBands > 0U && maxRowsCore <= 224U && (rBands * nHalves) <= 24U) {
            const uint32_t usedCores = rBands * nHalves;
            constexpr uint64_t kTnAicRingStride = 115328ULL;
            const uint64_t ringBytes = Align256(uint64_t(usedCores) * kTnAicRingStride * sizeof(int32_t));
            const uint64_t maximaBytes = Align256(uint64_t(usedCores * 2U) * 128ULL);
            if ((ringBytes >> 8) < (1ULL << 20)) {
                auto* workspace = context->GetWorkspaceSizes(1);
                if (!workspace) return ge::GRAPH_FAILED;
                t->cores = usedCores;
                t->tileM = rBands;
                t->tileN = nHalves;
                t->partitionMode = 5U;
                t->maximaOffset = ringBytes;
                t->vectorWorkers = usedCores * 2U;
                auto* hdr64 = reinterpret_cast<uint64_t*>(&t->small);
                hdr64[0] = uint64_t(m & 0x3FFFU) |
                           (uint64_t(n & 0x3FFFU) << 14) |
                           (uint64_t(k & 0x3FFFU) << 28) |
                           (1ULL << 42) |
                           (uint64_t(usedCores & 0x1FU) << 44) |
                           (5ULL << 49) |
                           (uint64_t(rBands & 0xFFU) << 56);
                hdr64[1] = uint64_t(nHalves & 0x1FFU) |
                           (((ringBytes >> 8) & 0xFFFFFULL) << 42);
                hdr64[2] = (uint64_t((usedCores * 2U) & 0x3FU) << 42);
                hdr64[3] = 0ULL;
                workspace[0] = platform.GetLibApiWorkSpaceSize() + ringBytes + maximaBytes;
                context->SetBlockDim(usedCores);
                context->SetTilingKey(GET_TPL_TILING_KEY(QUANTMATMULSIGMOIDMULQUANT_TPL_SCH_MODE_12));
                return ge::GRAPH_SUCCESS;
            }
        }
    }

    // Key 11 (16-AIC 128x128 2-wave N-half Snake-K TT fast path, e.g. #09 512x512x1024 TT):
    if (ta && tb && (m % 128U == 0U) && (n % 128U == 0U) && (k % 256U == 0U) &&
        (k >= 512U) && (m < 16384U) && (n < 16384U) && (k < 16384U)) {
        const uint32_t rTiles = m / 128U;
        const uint32_t cTiles = n / 128U;
        const uint32_t spCores = rTiles * cTiles;
        if (spCores >= 1U && spCores <= numAic && spCores <= 24U &&
            spCores * 2U <= numAiv && (131072ULL <= ubBytes)) {
            const uint32_t spWorkers = spCores * 2U;
            constexpr uint32_t kSlotElems = 16512U;
            const uint64_t ringBytes = Align256(uint64_t(spCores) * kSlotElems * sizeof(int32_t));
            const uint64_t maximaBytes = Align256(uint64_t(spWorkers) * 128ULL);
            if ((ringBytes >> 8) < (1ULL << 20)) {
                t->cores = spCores;
                t->tileM = 128U;
                t->tileN = 128U;
                t->stripM = 128U;
                t->partitionMode = 0U;
                t->slotStride = 64U;
                t->slotElements = kSlotElems;
                t->vectorTile = 4096U;
                t->localHalfElements = 8192U;
                t->vectorWorkers = spWorkers;
                t->splitK = 1U;
                t->kChunk = k;
                t->activationOffset = ringBytes;
                t->maximaOffset = ringBytes;
                auto* hdr64 = reinterpret_cast<uint64_t*>(&t->small);
                hdr64[0] = uint64_t(m & 0x3FFFU) |
                           (uint64_t(n & 0x3FFFU) << 14) |
                           (uint64_t(k & 0x3FFFU) << 28) |
                           (1ULL << 42) | (1ULL << 43) |
                           (uint64_t(spCores & 0x1FU) << 44) |
                           (uint64_t(1U) << 52) |
                           (uint64_t(128U) << 56);
                hdr64[1] = uint64_t(128U) |
                           (uint64_t(128U) << 9) |
                           (uint64_t(64U) << 17) |
                           (uint64_t(kSlotElems) << 26) |
                           (((ringBytes >> 8) & 0xFFFFFULL) << 42);
                hdr64[2] = uint64_t(4096U) |
                           (uint64_t(8192U) << 15) |
                           (uint64_t(((ubBytes - 512ULL) >> 8) & 0x3FFU) << 32) |
                           (uint64_t(spWorkers & 0x3FU) << 42) |
                           (uint64_t(Align32(n) & 0xFFFFU) << 48);
                hdr64[3] = ((ringBytes >> 8) & 0xFFFFFFULL) |
                           (uint64_t(k & 0x3FFFU) << 24) |
                           (uint64_t(1U) << 38);
                auto* workspace = context->GetWorkspaceSizes(1);
                if (!workspace) return ge::GRAPH_FAILED;
                workspace[0] = platform.GetLibApiWorkSpaceSize() + ringBytes + maximaBytes;
                context->SetBlockDim(spCores);
                context->SetTilingKey(GET_TPL_TILING_KEY(QUANTMATMULSIGMOIDMULQUANT_TPL_SCH_MODE_11));
                return ge::GRAPH_SUCCESS;
            }
        }
    }

    uint32_t alignedRows = 1;
    while ((uint64_t(alignedRows) * n) % 32 != 0) alignedRows *= 2;

    PlanChoice best;
    static constexpr uint32_t kTiles[][2] = {
        {128, 256}, {128, 128}, {64, 256}, {64, 128}, {64, 64}
    };
    PlanChoice bestUb, bestSpill;
    for (const auto& pair : kTiles) {
        const auto cand = Eval2D(m, n, k, pair[0], pair[1], ta, tb, numAic, numAiv, ubBytes, false);
        if (cand.localHalf > 0) {
            if (Better(cand, bestUb)) bestUb = cand;
        } else if (n % 32 == 0 || pair[1] >= 128) {
            if (Better(cand, bestSpill)) bestSpill = cand;
        }
        // Evaluate Split-K only when spatial tiles severely underutilize AICs and K is deep.
        const uint32_t tM = std::min(m, pair[0]);
        const uint32_t tN = std::min(n, pair[1]);
        const uint32_t spatialTasks = ((m + tM - 1) / tM) * ((n + tN - 1) / tN);
        const uint32_t maxSplit = spatialTasks ? (numAic / spatialTasks) : 0U;
        if (pair[0] >= 64U && ((spatialTasks <= 2U && k >= 1024U) || (spatialTasks <= 8U && k >= 4096U)) && maxSplit >= 2U) {
            const uint32_t lim = std::min(maxSplit, 10U);
            for (uint32_t sk = 2U; sk <= lim; ++sk) {
                const auto skCand = EvalSplitK(m, n, k, pair[0], pair[1], sk, ta, tb, numAic, numAiv, ubBytes);
                if (Better(skCand, bestUb)) bestUb = skCand;
            }
        }
    }
    // Evaluate 96x96 AIV Pre-Pad (Key 13) for unaligned NN shapes (e.g. #08 383x257x769 NN: 4x3=12 AIC / 24 AIV).
    if (!ta && !tb && m > 128U && n > 128U && n <= 384U && k > 256U && Align32(k) <= 1024U &&
        ((k % 32U) != 0U || (n % 32U) != 0U)) {
        const uint32_t rT96 = (m + 95U) / 96U;
        const uint32_t cT96 = (n + 95U) / 96U;
        const uint32_t c96 = rT96 * cT96;
        const uint32_t w96 = c96 * 2U;
        const uint32_t kP96 = Align32(k);
        const uint32_t nP96 = cT96 * 96U;
        const uint32_t numK96 = (kP96 + 319U) / 320U;
        const uint32_t kStep96 = Align32((kP96 + numK96 - 1U) / numK96);
        const uint32_t bChunk96 = ((96U * kStep96) + 255U) & ~255U;
        if (c96 >= 2U && c96 <= numAic && w96 <= numAiv && cT96 >= 2U && w96 >= cT96 &&
            numK96 >= 2U && numK96 * bChunk96 <= 294912U && 48U * kP96 <= 98304U && 96U * kStep96 <= 32768U) {
            const uint32_t maxA96 = (m + w96 - 1U) / w96;
            const uint32_t maxB96 = (k + w96 - 1U) / w96;
            if (Align256(uint64_t(maxA96) * kP96) + Align256(uint64_t(maxB96) * nP96) <= 65536ULL &&
                Align256(uint64_t(kP96 - k) * 96ULL) <= 4096ULL) {
                const auto candPre = Eval2D(m, n, k, 96U, 96U, ta, tb, numAic, numAiv, ubBytes, false, true);
                if (candPre.localHalf > 0 && Better(candPre, bestUb)) bestUb = candPre;
            }
        }
    }
    // Evaluate 128x96 for non-transposed A with narrow 128-mod tail N.
    if (!ta && n > 128U && n <= 384U && (n % 128U) != 0U && (n % 128U) <= 32U) {
        const auto cand96 = Eval2D(m, n, k, 128U, 96U, ta, tb, numAic, numAiv, ubBytes, false);
        if (cand96.localHalf > 0 && Better(cand96, bestUb)) bestUb = cand96;
    }
    // Evaluate exact numAic-way balanced M-slice (mode 3) when full-K fits L1 (e.g. #11, #13).
    for (uint32_t cN : {256U, 128U}) {
        for (uint32_t mAlign : {4U, 8U, 16U, 32U}) {
            const auto bmCand = EvalBalancedM(m, n, k, cN, mAlign, ta, tb, numAic, numAiv, ubBytes);
            if (Better(bmCand, bestUb)) bestUb = bmCand;
        }
    }
    // Evaluate 128B-aligned single-L0C balanced 2D N-slice (mode 4) for short-M wide-N shapes (#14: 64x256!).
    {
        const auto b2d = EvalBalanced2D(m, n, k, 64U, 256U, 128U, ta, tb, numAic, numAiv, ubBytes);
        if (Better(b2d, bestUb)) bestUb = b2d;
    }
    if (n % 32 != 0) {
        // Also evaluate UB-resident M-strips; pick whichever UB-resident plan has lower cost.
        static constexpr uint32_t kNList[] = {256, 128, 64};
        for (uint32_t cN : kNList) {
            if (cN > 64 && n <= cN / 2) continue;
            const uint32_t step12 = 2 * alignedRows;
            if (step12 <= 128 && m >= step12) {
                for (uint32_t mult : {1U, 2U, 4U, 8U, 16U, 32U}) {
                    const uint32_t sm = step12 * mult;
                    if (sm > 128) break;
                    if (sm < 16 && m >= 16) continue;
                    if (sm > m && mult > 1) break;
                    const auto cand = EvalStrip(m, n, k, sm, cN, ta, tb, true, numAic, numAiv, ubBytes);
                    if (Better(cand, bestUb)) bestUb = cand;
                }
            }
            if (m < alignedRows) {
                const auto cand = EvalStrip(m, n, k, m, cN, ta, tb, true, numAic, numAiv, ubBytes);
                if (Better(cand, bestUb)) bestUb = cand;
            } else {
                for (uint32_t mult : {1U, 2U, 4U, 8U, 16U, 32U}) {
                    const uint32_t sm = alignedRows * mult;
                    if (sm > 128) break;
                    if (sm < 16 && m >= 16) continue;
                    if (sm > m && mult > 1) break;
                    const auto cand = EvalStrip(m, n, k, sm, cN, ta, tb, true, numAic, numAiv, ubBytes);
                    if (Better(cand, bestUb)) bestUb = cand;
                }
            }
        }
        if (!bestUb.valid && !bestSpill.valid) {
            static constexpr uint32_t kSpillTiles[][2] = {
                {128, 256}, {128, 128}, {64, 256}, {64, 128}
            };
            for (const auto& pair : kSpillTiles) {
                const auto cand = Eval2D(m, n, k, pair[0], pair[1], ta, tb, numAic, numAiv, ubBytes, true);
                if (Better(cand, bestSpill)) bestSpill = cand;
            }
        }
    }
    best = bestUb.valid ? bestUb : bestSpill;
    if (!best.valid) return ge::GRAPH_FAILED;

    t->cores = best.cores;
    t->tileM = best.tileM;
    t->tileN = best.tileN;
    t->stripM = best.stripM;
    t->partitionMode = best.partitionMode;
    t->vectorTile = best.vecTile;
    t->localHalfElements = best.localHalf;
    t->vectorWorkers = best.workers;
    t->splitK = best.splitK;
    t->kChunk = best.splitK > 1U ? best.kChunk : k;

    t->slotStride = Align32(std::min(n, t->tileN));
    uint32_t rawSlotElems = Align64(t->tileM * t->slotStride);
    const uint32_t maxPadM = ta ? Align32(t->tileM) : Align16(t->tileM);
    const uint32_t maxPadN = tb ? Align16(t->tileN) : Align32(t->tileN);
    const uint32_t kCap = std::min(98304U / maxPadM, 147456U / maxPadN);
    const uint32_t kAligned = Align32(k);
    const bool singleTileStream = (best.maxTiles == 1U) && (k >= 512U) && (kCap >= 256U);
    const bool fullKInL1 = (!singleTileStream) && (kAligned <= kCap) && (kAligned <= 2048U);
    const bool isSpill = (t->localHalfElements == 0);
    const bool useKey2FullUb = (best.splitK == 1U) && fullKInL1 && !isSpill &&
        !((best.partitionMode == 0U) && (best.maxTiles == 1U) && (t->vectorWorkers > 1U) &&
          (t->vectorWorkers <= 40U) && (t->tileM <= 128U) && (t->tileN <= 256U) &&
          (t->vectorTile <= 4096U) && (t->localHalfElements <= 16512U) &&
          (152576ULL + QUANT_MATMUL_API_UB_RESERVE <= ubBytes));
    const uint32_t usableUbBytes = static_cast<uint32_t>(
        ubBytes - (useKey2FullUb ? 512ULL : uint64_t(QUANT_MATMUL_API_UB_RESERVE)));
    const uint32_t alignedN = Align32(n);
    // Key 8 Hybrid M-Slice UB+Spill (#12 4093x2053x129 NN): L0A-pinned M-slice + 512-col B panel streaming + partial UB tail residency.
    bool useKey8TileU = false;
    uint32_t k8Rows = 0U, k8SpillWaves = 0U;
    if (isSpill && (best.splitK == 1U) && !ta && !tb && ubBytes >= 194816ULL &&
        (m < 16384U) && (n < 16384U) && (k < 16384U) &&
        (kAligned <= 256U) && (alignedN <= 2080U) && ((n / 128U) >= 4U) && (((n / 128U) % 4U) == 0U) &&
        (512U * kAligned <= 131072U)) {
        const uint32_t sliceCores = std::min(std::min(numAic, numAiv / 2U), m / 32U);
        if (sliceCores >= 1U) {
            const uint32_t rowBlks = (m + 15U) / 16U;
            const uint32_t maxSliceM = ((rowBlks + sliceCores - 1U) / sliceCores) * 16U;
            const uint32_t maxAivRows = maxSliceM / 2U;
            const uint32_t fullCols128 = n / 128U;
            const uint32_t totalCols128 = (n + 127U) / 128U;
            uint32_t spillCnt = 2U;
            while (spillCnt < fullCols128 &&
                   uint64_t(alignedN - 128U * spillCnt) * uint64_t(maxAivRows) > 60800ULL) {
                spillCnt += 2U;
            }
            if (maxSliceM <= 224U && spillCnt <= fullCols128 && spillCnt < totalCols128) {
                useKey8TileU = true;
                k8Rows = sliceCores;
                k8SpillWaves = spillCnt;
            }
        }
    }
    const uint32_t fullUbBytes = static_cast<uint32_t>(ubBytes - 512ULL);
    // Key 2 no-wrap ring (slotsPerCore == maxTiles <= 8, total <= 12 MiB L2-resident): eliminates ALL AIC<->AIV
    // FLAG_DONE backpressure bubbles on #10/#11/#13/#14! Keep Key 8 spill at 2 slots (<=3 MiB) to avoid cold L2 eviction.
    const bool allowNoWrapKey2 = (!isSpill) && (best.splitK == 1U) && fullKInL1 &&
        (m < 16384U) && (n < 16384U) && (k < 16384U) &&
        (rawSlotElems + 128U <= 65535U) && (best.localHalf < 131072U) &&
        (best.maxTiles >= 2U) && (best.maxTiles <= 8U) &&
        (uint64_t(t->cores) * uint64_t(best.maxTiles) * uint64_t(rawSlotElems + 128U) * 4ULL <= 12582912ULL);
    const uint32_t maxSlotsByL2 =
        (uint64_t(t->cores) * uint64_t(rawSlotElems) * 16ULL <= 3145728ULL) ? QUANT_MATMUL_RING_SLOTS : 2U;
    const uint32_t slotsPerCore = (best.splitK > 1U) ? 1U :
        (allowNoWrapKey2 ? best.maxTiles :
         ((best.maxTiles >= 4U && maxSlotsByL2 >= 4U) ? QUANT_MATMUL_RING_SLOTS : ((best.maxTiles >= 2U) ? 2U : 1U)));
    // Break power-of-2 L2 set aliasing on multi-slot rings (#10/#11/#12/#13/#14) AND Split-K partials (#15)!
    if ((slotsPerCore >= 2U || best.splitK > 1U) && (rawSlotElems & 4095U) == 0U && rawSlotElems >= 4096U) {
        rawSlotElems += 128U; // +512 B
    }
    if (useKey8TileU) {
        t->cores = k8Rows;
        t->vectorWorkers = k8Rows * 2U;
        t->stripM = k8SpillWaves;
        rawSlotElems = 28800U;
    }
    t->slotElements = rawSlotElems;
    t->small.uPitch = useKey8TileU ? fullUbBytes : usableUbBytes;
    t->small.slotElements = slotsPerCore;
    const uint64_t ringBytes = useKey8TileU
        ? Align256(uint64_t(k8Rows) * 115328ULL * sizeof(int32_t))
        : Align256(uint64_t(t->cores) * slotsPerCore * t->slotElements * sizeof(int32_t));
    t->activationOffset = ringBytes;
    uint64_t uBytes = 0ULL;
    if (isSpill) {
        t->uPitch = alignedN;
        if (useKey8TileU) {
            // Per-AIV private 16-row-batched spill U (first k8SpillWaves 128-col waves; tail stays 100% UB-resident!).
            uBytes = Align256(uint64_t(k8Rows) * 2ULL * (uint64_t(k8SpillWaves) * 14336ULL + 256ULL) * sizeof(uint16_t));
        } else {
            // 64B-aligned 2D (M, Align32(N)) U spill buffer fallback for Key 9.
            uBytes = Align256(uint64_t(m) * uint64_t(t->uPitch) * sizeof(uint16_t));
        }
    }
    const uint32_t kPad32 = Align32(k);
    const uint32_t cTilesPre = (n + t->tileN - 1U) / t->tileN;
    const uint32_t nPadPre = cTilesPre * t->tileN;
    const uint32_t maxARowsPre = t->vectorWorkers ? ((m + t->vectorWorkers - 1U) / t->vectorWorkers) : 0U;
    const uint32_t maxBRowsPre = t->vectorWorkers ? ((k + t->vectorWorkers - 1U) / t->vectorWorkers) : 0U;
    const uint32_t k13NumK = (kPad32 + 319U) / 320U;
    const uint32_t k13KStep = Align32((kPad32 + k13NumK - 1U) / k13NumK);
    const uint32_t k13BChunk = ((t->tileN * k13KStep) + 255U) & ~255U;
    const bool usePrePadK13 = (best.splitK == 1U) && (best.partitionMode == 0U) &&
        (m < 16384U) && (n < 16384U) && (k < 16384U) &&
        (best.maxTiles == 1U) && !isSpill && !ta && !tb &&
        ((k % 32U != 0U) || (n % 32U != 0U)) &&
        (t->tileM == 96U) && (t->tileN == 96U) &&
        (k > 256U) && (kPad32 <= 1024U) &&
        (cTilesPre >= 2U) && (t->vectorWorkers >= cTilesPre) &&
        (t->vectorWorkers > 1U) && (t->vectorWorkers <= 40U) &&
        (t->vectorTile <= 4096U) && (t->localHalfElements <= 16512U) &&
        (152576ULL + QUANT_MATMUL_API_UB_RESERVE <= ubBytes) &&
        (k13NumK >= 2U) && (k13NumK * k13BChunk <= 294912U) &&
        (48U * kPad32 <= 98304U) && (96U * k13KStep <= 32768U) &&
        (Align256(uint64_t(maxARowsPre) * kPad32) + Align256(uint64_t(maxBRowsPre) * nPadPre) <= 65536ULL) &&
        (Align256(uint64_t(kPad32 - k) * 96ULL) <= 4096ULL);
    if (usePrePadK13) {
        const uint64_t aPadBytes = Align256(uint64_t(m) * uint64_t(kPad32));
        const uint64_t bPadBytes = Align256(uint64_t(cTilesPre) * uint64_t(kPad32) * 96ULL);
        uBytes = aPadBytes + bPadBytes;
    }
    t->maximaOffset = t->activationOffset + uBytes;
    const uint64_t maximaBytes = t->vectorWorkers > 1 ? Align256(uint64_t(t->vectorWorkers) * 128ULL) : 0ULL;

    const bool canPackMix = (m < 16384U) && (n < 16384U) && (k < 16384U) &&
        (t->slotElements <= 65535U) && ((t->maximaOffset >> 8) < (1ULL << 20)) &&
        ((t->activationOffset >> 8) < (1ULL << 24)) && (t->localHalfElements < 131072U);

    const bool useFastSplitK = canPackMix && (best.splitK > 1U) && !isSpill &&
        (best.partitionMode == 0U) &&
        (t->tileM <= 128U) && (t->tileN <= 256U) && (t->vectorTile <= 4096U) &&
        (20ULL * uint64_t(t->vectorTile) + 5120ULL + uint64_t(t->localHalfElements) * 2ULL <= usableUbBytes);

    const bool useFastSingleTile = canPackMix && (best.splitK == 1U) && (best.partitionMode == 0U) &&
        (best.maxTiles == 1U) && !isSpill && (t->vectorWorkers > 1U) && (t->vectorWorkers <= 40U) &&
        (t->tileM <= 128U) && (t->tileN <= 256U) && (t->vectorTile <= 4096U) &&
        (t->localHalfElements <= 16512U) && (152576ULL + QUANT_MATMUL_API_UB_RESERVE <= ubBytes);

    // Key 11 is dedicated to 128x128 2-wave Snake-K TT above; non-TT single-tile shapes route to Key 7.
    const bool useFastSingleTileNQ = false;

    // Dedicated Key 13 (AIV Pre-Pad 96x96 M-Half 48x96x2 with 100% 32B-aligned hot-L2 Nd2Nz, e.g. #08 383x257x769 NN):
    const bool useFastSingleTileMQ = useFastSingleTile && !useFastSingleTileNQ && usePrePadK13;

    const bool useKey2Kernel = canPackMix && !useFastSplitK && (best.splitK == 1U) && !useFastSingleTile && fullKInL1 && !isSpill;

    // Dedicated Key 12 (ultra-lean single-batch-per-tile vt=(tileM/2)*tileN <= 8192 via top-of-UB iBuf,
    // singleL0C, noWrap, aligned, L0A/L0B-resident): routes aligned balanced mode-3/4 shapes (#13/#14)
    // so every tile executes in ONE full-tile batch with ZERO inner batch loop and full MTE2 || V overlap!
    bool useKey12Kernel = false;
    if (useKey2Kernel && allowNoWrapKey2 && (t->vectorWorkers > 1U) &&
        (best.partitionMode == 3U || best.partitionMode == 4U) &&
        ((n & 63U) == 0U) && ((t->tileN & 63U) == 0U) && ((t->tileM & 3U) == 0U) &&
        (t->tileM >= 4U) && (t->tileN >= 64U) &&
        ((best.partitionMode == 4U) ? ((t->stripM & 63U) == 0U) : (((t->stripM & 3U) == 0U) && ((n % t->tileN) == 0U))) &&
        (uint64_t(Align16(t->tileM)) * uint64_t(tb ? Align16(t->tileN) : Align32(t->tileN)) <= 16384ULL)) {
        const uint32_t myRowsFull = t->tileM >> 1;
        const uint32_t vtFull = myRowsFull * t->tileN;
        uint32_t minSlice = 0U;
        if (best.partitionMode == 3U) {
            minSlice = ((m / t->stripM) / t->cores) * t->stripM;
        } else {
            const uint32_t cBands = t->cores / (m / t->tileM);
            minSlice = ((n / t->stripM) / cBands) * t->stripM;
        }
        const uint32_t minTileDim = (best.partitionMode == 4U) ? t->tileN : t->tileM;
        if (vtFull >= 128U && vtFull <= 8192U && ((vtFull & 127U) == 0U) && (minSlice >= minTileDim) &&
            usableUbBytes >= 4U * vtFull + 1024U) {
            auto alignBg = [](uint32_t x, uint32_t bg) -> uint32_t {
                return ((x + 1023U - bg) & ~1023U) + bg;
            };
            const uint32_t fOff = 256U;
            const uint32_t gOff = alignBg(fOff + 4U * vtFull, 512U);
            const uint32_t scOff = gOff + 4U * vtFull;
            const uint32_t accOff = alignBg(scOff + 256U, 0U);
            const uint32_t uOff = alignBg(accOff + 4096U, 768U);
            const uint32_t uEnd = uOff + 2U * t->localHalfElements;
            const uint32_t iBufOff = (usableUbBytes - 4U * vtFull) & ~1023U;
            const uint32_t preLastHalf = (t->localHalfElements > vtFull) ? (t->localHalfElements - vtFull) : 0U;
            const uint32_t uPreLastEnd = uOff + 2U * preLastHalf;
            const uint32_t p2OutOff = alignBg(uEnd, 256U);
            if (uOff >= 4096U && uEnd <= usableUbBytes && uPreLastEnd <= iBufOff &&
                p2OutOff + 2U * vtFull <= usableUbBytes) {
                t->vectorTile = vtFull;
                useKey12Kernel = true;
            }
        }
    }
    bool useKey14Kernel = false;
    if (useKey12Kernel && (best.partitionMode == 3U) && (!ta) &&
        ((n / t->tileN) == 1U) && ((t->tileM & 15U) == 0U)) {
        const uint32_t blocks = m / t->stripM;
        const uint32_t maxSlice = ((blocks + t->cores - 1U) / t->cores) * t->stripM;
        const uint32_t minSlice = (blocks / t->cores) * t->stripM;
        const uint32_t maxSub = (maxSlice + t->tileM - 1U) / t->tileM;
        const uint32_t minSub = (minSlice + t->tileM - 1U) / t->tileM;
        if (minSub > 1U && Align16((maxSub - 1U) * t->tileM) * Align32(k) <= 98304U) {
            useKey14Kernel = true;
        }
    }
    const bool useKey8Kernel = canPackMix && !useFastSplitK && (best.splitK == 1U) && !useFastSingleTile && !useKey2Kernel && useKey8TileU;

    uint32_t schMode = QUANTMATMULSIGMOIDMULQUANT_TPL_SCH_MODE_9;
    if (useFastSplitK) {
        schMode = QUANTMATMULSIGMOIDMULQUANT_TPL_SCH_MODE_10;
    } else if (best.splitK > 1U) {
        schMode = QUANTMATMULSIGMOIDMULQUANT_TPL_SCH_MODE_9;
    } else if (useFastSingleTileNQ) {
        schMode = QUANTMATMULSIGMOIDMULQUANT_TPL_SCH_MODE_11;
    } else if (useFastSingleTileMQ) {
        schMode = QUANTMATMULSIGMOIDMULQUANT_TPL_SCH_MODE_13;
    } else if (useFastSingleTile) {
        schMode = QUANTMATMULSIGMOIDMULQUANT_TPL_SCH_MODE_7;
    } else if (useKey14Kernel) {
        schMode = QUANTMATMULSIGMOIDMULQUANT_TPL_SCH_MODE_14;
    } else if (useKey12Kernel) {
        schMode = QUANTMATMULSIGMOIDMULQUANT_TPL_SCH_MODE_12;
    } else if (useKey2Kernel) {
        schMode = QUANTMATMULSIGMOIDMULQUANT_TPL_SCH_MODE_2;
    } else if (useKey8Kernel) {
        schMode = QUANTMATMULSIGMOIDMULQUANT_TPL_SCH_MODE_8;
    }

    // Pack all MIX kernel fields into t->small (bytes 0..31 = 1 single 32B cacheline = 2..4 scalar GM loads!)
    // ONLY when dispatching to a bit-packed MIX kernel; preserve t->small.slotElements (ringSlots) on SCH_MODE_9.
    if (schMode != QUANTMATMULSIGMOIDMULQUANT_TPL_SCH_MODE_9) {
        const uint32_t mixUb = useKey8TileU ? fullUbBytes : usableUbBytes;
        auto* hdr64 = reinterpret_cast<uint64_t*>(&t->small);
        hdr64[0] = uint64_t(m & 0x3FFFU) |
                   (uint64_t(n & 0x3FFFU) << 14) |
                   (uint64_t(k & 0x3FFFU) << 28) |
                   (uint64_t(ta ? 1U : 0U) << 42) |
                   (uint64_t(tb ? 1U : 0U) << 43) |
                   (uint64_t(t->cores & 0x1FU) << 44) |
                   (uint64_t(t->partitionMode & 0x7U) << 49) |
                   (uint64_t(slotsPerCore & 0xFU) << 52) |
                   (uint64_t(t->tileM & 0xFFU) << 56);
        hdr64[1] = uint64_t(t->tileN & 0x1FFU) |
                   (uint64_t(t->stripM & 0xFFU) << 9) |
                   (uint64_t(t->slotStride & 0x1FFU) << 17) |
                   (uint64_t(t->slotElements & 0xFFFFU) << 26) |
                   (((t->maximaOffset >> 8) & 0xFFFFFULL) << 42);
        hdr64[2] = uint64_t(t->vectorTile & 0x7FFFU) |
                   (uint64_t(t->localHalfElements & 0x1FFFFU) << 15) |
                   (uint64_t((mixUb >> 8) & 0x3FFU) << 32) |
                   (uint64_t(t->vectorWorkers & 0x3FU) << 42) |
                   (uint64_t(t->uPitch & 0xFFFFU) << 48);
        hdr64[3] = ((t->activationOffset >> 8) & 0xFFFFFFULL) |
                   (uint64_t(t->kChunk & 0x3FFFU) << 24) |
                   (uint64_t(t->splitK & 0xFU) << 38);
    }

    auto* workspace = context->GetWorkspaceSizes(1);
    if (!workspace) return ge::GRAPH_FAILED;
    workspace[0] = platform.GetLibApiWorkSpaceSize() + t->maximaOffset + maximaBytes;
    context->SetBlockDim(t->cores);
    context->SetTilingKey(GET_TPL_TILING_KEY(schMode));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForQuantMatmulSigmoidMulQuant(gert::TilingParseContext*)
{
    return ge::GRAPH_SUCCESS;
}

struct QuantMatmulSigmoidMulQuantCompileInfo {};
IMPL_OP_OPTILING(QuantMatmulSigmoidMulQuant).Tiling(QuantMatmulSigmoidMulQuantTilingFunc)
    .TilingParse<QuantMatmulSigmoidMulQuantCompileInfo>(TilingParseForQuantMatmulSigmoidMulQuant);

} // namespace optiling
