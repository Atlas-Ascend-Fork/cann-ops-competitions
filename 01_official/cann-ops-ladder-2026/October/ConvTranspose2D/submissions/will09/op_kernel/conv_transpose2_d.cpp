#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "conv_transpose2_d_tiling_data.h"
#include "conv_transpose2_d_tiling_key.h"
#include "conv_transpose2_d.h"
#ifndef CANNJUDGE_PRIVATE_3568FD7A4D8E6FB5139D_H
#define CANNJUDGE_PRIVATE_3568FD7A4D8E6FB5139D_H
namespace LocalBands {
template<HardEvent Event>
__aicore__ inline void BandSync(TEventID id = EVENT_ID0) {
    SetFlag<Event>(id);
    WaitFlag<Event>(id);
}

template<typename T, bool Shared = false>
class Workspace {
protected:
    static constexpr uint32_t C0 = 32 / sizeof(T);
    ConvTranspose2DPlan t;
    GlobalTensor<T> xp, wp, ypSlots;
    uint32_t slotStride;

    __aicore__ inline bool KeepBandWeightsInL0(uint32_t fullK, uint32_t n) const {
        // The whole reduction fits in one L0 tile, so B2 can survive between bands.
        return Shared && fullK * n * sizeof(T) <= 64 * 1024 &&
            fullK * t.mTile * sizeof(T) <= 64 * 1024 && fullK / C0 * (n / 16) <= 255;
    }

    __aicore__ inline void Bind(GM_ADDR workspace, const ConvTranspose2DPlan& td, uint32_t aic) {
        t = td;
        const auto ptr = reinterpret_cast<__gm__ T*>(GetUserWorkspace(workspace));
        const int64_t xElems = 2 * (t.rowTile + 1) * t.width * t.inChannels;
        const int64_t weight = (t.inChannels * t.nTile * 16 + 255) / 256 * 256;
        const int64_t xEnd = xElems * t.cubeCores;
        xp.SetGlobalBuffer(ptr + xElems * aic);
        wp.SetGlobalBuffer(ptr + xEnd + weight * (Shared ? 0 : aic));
        ypSlots.SetGlobalBuffer(ptr + xEnd + weight * (Shared ? 1 : t.cubeCores));
        slotStride = 4 * ((t.rowTile * t.width * t.nTile + 255) / 256 * 256);
    }

    struct BandChunk { uint32_t firstBatch, taskCount, firstTask; };

    __aicore__ inline BandChunk PlanBands(uint32_t, uint32_t aic) const {
        return {0, static_cast<uint32_t>(t.batches * t.tiles), aic};
    }

    __aicore__ inline void DescribeBand(uint32_t task, uint32_t, uint32_t& batch,
                                        uint32_t& nIdx, uint32_t& first, uint32_t& rows) const {
        const uint32_t r = task % t.tiles;
        batch = task / t.tiles;
        nIdx = 0;
        if constexpr (Shared) {
            rows = t.rowTile;
            first = r * rows;
        } else {
            first = r * t.height / t.tiles;
            rows = (r + 1) * t.height / t.tiles - first;
        }
    }
};

template<typename T, bool Shared = false>
class Vector : private Workspace<T, Shared> {
    using Workspace<T, Shared>::C0;
    using Workspace<T, Shared>::t;
    using Workspace<T, Shared>::xp;
    using Workspace<T, Shared>::wp;
    using Workspace<T, Shared>::ypSlots;
    using Workspace<T, Shared>::slotStride;
    TPipe pipe;
    TBuf<TPosition::VECCALC> ub;
    GlobalTensor<T> x, w, y;

    __aicore__ inline void AppendCompactTap(const LocalTensor<int32_t>& map,
        const LocalTensor<int32_t>& lanes, uint32_t& cursor, int32_t tap) {
        constexpr uint32_t n = 32;
#pragma unroll
        for (uint32_t co = 0; co < n; co += 16) {
            if (tap < 0) Duplicate(map[cursor], static_cast<int32_t>(n * 9 * 32), 16);
            else Adds(map[cursor], lanes, static_cast<int32_t>((co * 9 + tap) * 32), 16);
            cursor += 16;
        }
    }

    __aicore__ inline void PackCompactPhaseWeights(uint32_t id) {
        const uint32_t core = id / 2;
        if ((id & 1) || core >= 2 * t.c1Chunk) return;
        const uint32_t channelBlock = core / 2, part = core & 1;
        constexpr uint32_t n = 32, cols = n * 9;
        constexpr uint32_t pad = (cols / C0) % 4 == 0 ? 1 : 0;
        constexpr uint32_t rawPitch = cols + pad * C0;
        constexpr uint32_t rawElems = rawPitch * C0, transElems = (cols + 1) * C0;
        constexpr uint32_t oneTap = n * C0, packedElems = 5 * oneTap;
        auto raw = ub.GetWithOffset<T>(rawElems, 0);
        auto trans = ub.GetWithOffset<T>(transElems, rawElems * sizeof(T));
        auto packed = ub.GetWithOffset<T>(packedElems, (rawElems + transElems) * sizeof(T));
        auto index = ub.GetWithOffset<int32_t>(5 * n + 16, (rawElems + transElems + packedElems) * sizeof(T));
        const auto lanes = index[5 * n];
        DataCopy(raw, w[channelBlock * cols * C0], {static_cast<uint16_t>(C0),
            static_cast<uint16_t>(cols / C0), 0, static_cast<uint16_t>(pad)});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        CreateVecIndex(lanes, int32_t{0}, 16);
        Duplicate(trans[cols * C0], static_cast<T>(0), C0);
        PipeBarrier<PIPE_V>();
        Muls(lanes, lanes, int32_t{9 * 32}, 16);
        PipeBarrier<PIPE_V>();
        uint32_t cursor = 0;
        if (!part) {
            AppendCompactTap(index, lanes, cursor, 4);
            AppendCompactTap(index, lanes, cursor, 5);
            AppendCompactTap(index, lanes, cursor, -1);
            AppendCompactTap(index, lanes, cursor, 3);
            AppendCompactTap(index, lanes, cursor, 7);
        } else {
            AppendCompactTap(index, lanes, cursor, 1);
            AppendCompactTap(index, lanes, cursor, 8);
            AppendCompactTap(index, lanes, cursor, 6);
            AppendCompactTap(index, lanes, cursor, 2);
            AppendCompactTap(index, lanes, cursor, 0);
        }
        uint64_t src[16], dst[16];
        const uint64_t srcBase = reinterpret_cast<uint64_t>(raw.GetPhyAddr());
        const uint64_t dstBase = reinterpret_cast<uint64_t>(trans.GetPhyAddr());
#pragma unroll
        for (uint32_t lane = 0; lane < 16; ++lane) {
            src[lane] = srcBase + (lane & 7) * rawPitch * sizeof(T) + (lane >> 3) * 32;
            dst[lane] = dstBase + ((lane >> 1) + (lane & 1) * 8) * 32;
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        TransDataTo5HD<T>(dst, src, {false, false, cols / 16, 16, 16 / C0});
        PipeBarrier<PIPE_V>();
        Gatherb(packed.template ReinterpretCast<uint32_t>(), trans.template ReinterpretCast<uint32_t>(),
            index.template ReinterpretCast<uint32_t>(), 5 * n / 8, {1, 8});
        BandSync<HardEvent::V_MTE3>();
        const uint32_t panel = 2 * t.inChannels * n;
        const uint32_t vertical = 2 * panel + (2 * channelBlock + part) * oneTap;
        if (!part) {
            DataCopy(wp[channelBlock * 4 * oneTap], packed, 4 * oneTap);
            DataCopy(wp[vertical], packed[4 * oneTap], oneTap);
        } else {
            DataCopy(wp[vertical], packed, oneTap);
            // Equal input-channel blocks in both panels share one MTE3 descriptor.
            DataCopy(wp[3 * panel + 2 * channelBlock * oneTap], packed[oneTap],
                {2, static_cast<uint16_t>(2 * oneTap / C0), 0,
                    static_cast<uint16_t>((panel - 2 * oneTap) / C0)});
        }
    }

    __aicore__ inline void PackPrivateWeights() {
        const uint32_t id = GetBlockIdx();
        const uint32_t sub = id & 1;
        const uint32_t c1Groups = t.inChannels / C0;
        const uint32_t c1Total = Shared ? 1 : c1Groups;
        const uint32_t parts = Shared && t.cubeCores >= 2 * c1Groups ? 2 : 1;
        if (!sub && (!Shared || id / 2 < c1Groups * parts)) {
            const uint32_t c1First = Shared ? (id / 2) / parts : 0;
            const uint32_t part = Shared ? (id / 2) % parts : 0;
            const uint32_t tapsPerWorker = 4 / parts;
            constexpr uint32_t nTile = 32;
            constexpr uint32_t cols = nTile * 9;
            const uint32_t pad = (cols / C0) % 4 == 0 ? 1 : 0;
            const uint32_t rawPitch = cols + pad * C0;
            const uint32_t rawBlock = rawPitch * C0;
            const uint32_t rawElems = rawBlock * c1Total;
            const uint32_t mappedBlocks = 4 * tapsPerWorker * nTile;
            const uint32_t packedBlock = mappedBlocks * C0;
            const uint32_t packedElems = packedBlock * c1Total;
            const uint32_t transElems = (cols + 1) * C0;
            auto raw = ub.GetWithOffset<T>(rawElems, 0);
            auto packed = ub.GetWithOffset<T>(packedElems, rawElems * sizeof(T));
            auto trans = ub.GetWithOffset<T>(transElems, (rawElems + packedElems) * sizeof(T));
            auto index = ub.GetWithOffset<int32_t>(mappedBlocks + 16,
                (rawElems + packedElems + transElems) * sizeof(T));
            auto range = index[mappedBlocks];
            if (pad) {
                DataCopy(raw, w[c1First * cols * C0],
                    {static_cast<uint16_t>(c1Total * C0), static_cast<uint16_t>(cols / C0),
                    0, static_cast<uint16_t>(pad)});
            } else {
                DataCopy(raw, w[c1First * cols * C0], rawElems);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            CreateVecIndex(range, int32_t{0}, 16);
            Duplicate(trans[cols * C0], static_cast<T>(0), C0);
            PipeBarrier<PIPE_V>();
            Muls(range, range, int32_t{9 * 32}, 16);
            PipeBarrier<PIPE_V>();
            constexpr int8_t taps[4][4] = {{4, 5, 7, 8}, {-1, 3, -1, 6},
                                          {-1, -1, 1, 2}, {-1, -1, -1, 0}};
            uint32_t i = 0;
            for (uint32_t pos = part * tapsPerWorker; pos < (part + 1) * tapsPerWorker; ++pos) {
#pragma unroll
                for (uint32_t co = 0; co < nTile; co += 16) {
#pragma unroll 4
                    for (uint32_t phase = 0; phase < 4; ++phase, i += 16) {
                        const int8_t tap = taps[pos][phase];
                        if (tap < 0) Duplicate(index[i], static_cast<int32_t>(cols * 32), 16);
                        else Adds(index[i], range, static_cast<int32_t>((co * 9 + tap) * 32), 16);
                    }
                }
            }
            uint64_t src[16], dst[16];
            const uint64_t readAt = reinterpret_cast<uint64_t>(raw.GetPhyAddr());
            const uint64_t writeAt = reinterpret_cast<uint64_t>(trans.GetPhyAddr());
            const uint64_t rowBytes = rawPitch * sizeof(T);
            for (uint32_t lane = 0; lane < 16; ++lane) {
                if constexpr (sizeof(T) == 2) {
                    src[lane] = readAt + lane * rowBytes;
                    dst[lane] = writeAt + lane * 32;
                } else {
                    src[lane] = readAt + (lane & 7) * rowBytes + (lane >> 3) * 32;
                    dst[lane] = writeAt + ((lane >> 1) + (lane & 1) * 8) * 32;
                }
            }
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            using Bits = typename std::conditional<sizeof(T) == 2, uint16_t, uint32_t>::type;
            for (uint32_t c = 0; c < c1Total; ++c) {
                TransDataTo5HD<T>(dst, src, {false, false, static_cast<uint8_t>(cols / 16), 16, 16 / C0});
                PipeBarrier<PIPE_V>();
                Gatherb(packed[c * packedBlock].template ReinterpretCast<Bits>(),
                    trans.template ReinterpretCast<Bits>(), index.template ReinterpretCast<uint32_t>(),
                    static_cast<uint8_t>(mappedBlocks / 8), {1, 8});
                PipeBarrier<PIPE_V>();
                for (uint32_t lane = 0; lane < 16; ++lane) src[lane] += rawBlock * sizeof(T);
            }
            BandSync<HardEvent::V_MTE3>();
            DataCopy(wp[(c1First * parts + part) * packedBlock], packed, packedElems);
        }
        if constexpr (!Shared) CrossCoreSetFlag<2, PIPE_MTE3>(9);
    }

    template<bool NotifyAfterStore = false>
    __aicore__ inline void PublishPrivateInput(uint32_t batch, uint32_t first, uint32_t rows,
                                                uint32_t sub, uint32_t slot) {
        if (sub != 0) {
            const uint32_t width = t.width;
            const uint32_t plane = t.height * width;
            const uint32_t liveRows = t.height - first < rows + 1 ? t.height - first : rows + 1;
            const uint32_t cells = liveRows * width;
            const uint32_t c1Total = t.inChannels / C0;
            const uint32_t laneElems = cells * C0;
            const uint32_t totalElems = cells * t.inChannels;
            const int64_t dest = static_cast<int64_t>(slot) * (t.rowTile + 1) * width * t.inChannels;
            const int64_t srcBase = static_cast<int64_t>(batch) * t.inChannels * plane + first * width;
            const bool separate = t.batches * t.tiles > t.cubeCores;
            const uint32_t storeBytes = separate ? (Shared ? 6 : 4) * t.rowTile * width * t.nTile * sizeof(T) : 0;
            auto read = ub.GetWithOffset<T>(totalElems, storeBytes);
            auto pack = ub.GetWithOffset<T>(totalElems, storeBytes + totalElems * sizeof(T));
            DataCopy(read, x[srcBase], {static_cast<uint16_t>(t.inChannels), static_cast<uint16_t>(cells / C0),
                 static_cast<uint16_t>((plane - cells) / C0), 0});
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            const uint8_t repeats = cells / 16;
            const uint16_t outStep = repeats == 1 ? 0 : 16;
            const uint16_t inStep = repeats == 1 ? 0 : 16 / C0;
            uint64_t from[16], to[16];
            const uint64_t tBase = reinterpret_cast<uint64_t>(read.GetPhyAddr());
            const uint64_t pBase = reinterpret_cast<uint64_t>(pack.GetPhyAddr());
            const uint64_t rowBytes = cells * sizeof(T);
            const uint64_t groupBytes = laneElems * sizeof(T);
            for (uint32_t j = 0; j < 16; ++j) {
                if constexpr (sizeof(T) == 2) {
                    from[j] = tBase + j * rowBytes;
                    to[j] = pBase + j * 32;
                } else {
                    from[j] = tBase + (j & 7) * rowBytes + (j >> 3) * 32;
                    to[j] = pBase + ((j >> 1) + (j & 1) * 8) * 32;
                }
            }
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            for (uint32_t c = 0; c < c1Total; ++c) {
                TransDataTo5HD<T>(to, from, {false, false, repeats, outStep, inStep});
                for (uint32_t j = 0; j < 16; ++j) {
                    from[j] += groupBytes;
                    to[j] += groupBytes;
                }
            }
            BandSync<HardEvent::V_MTE3>();
            DataCopy(xp[dest], pack, totalElems);
            if constexpr (NotifyAfterStore) CrossCoreSetFlag<2, PIPE_MTE3>(4 + slot);
            BandSync<HardEvent::MTE3_V>();
            BandSync<HardEvent::V_MTE2>();
        }
        if constexpr (!NotifyAfterStore) CrossCoreSetFlag<2, PIPE_MTE3>(4 + slot);
    }

    __aicore__ inline void TransposeSharedBand(const LocalTensor<T>& out, const LocalTensor<T>& in,
                                              const LocalTensor<T>& phases, uint32_t cells) {
        constexpr uint32_t width = 32, ow = 2 * width;
        const uint32_t phaseElements = cells * 16;
        const uint32_t phaseBytes = phaseElements * sizeof(T);
        const uint32_t rowBytes = 2 * cells * sizeof(T);
        const uint64_t read = reinterpret_cast<uint64_t>(in.GetPhyAddr());
        const uint64_t write = reinterpret_cast<uint64_t>(phases.GetPhyAddr());
        const uint8_t repeats = cells * 2 / 16;
        for (uint32_t py = 0; py < 2; ++py) {
            uint64_t src[16], dst[16];
#pragma unroll
            for (uint32_t k = 0; k < 16; ++k) {
                src[k] = read + (2 * py + (k & 1)) * phaseBytes + (k / 2) * 16 * sizeof(T);
                dst[k] = write + py * 2 * phaseBytes + (k / 2) * rowBytes + (k & 1) * 32;
            }
            TransDataTo5HD<T>(dst, src, {false, false, repeats, 16 / C0, 128 / C0});
#pragma unroll
            for (uint32_t k = 0; k < 16; ++k) {
                src[k] += 32;
                dst[k] += 8 * rowBytes;
            }
            TransDataTo5HD<T>(dst, src, {false, false, repeats, 16 / C0, 128 / C0});
        }
        PipeBarrier<PIPE_V>();
        const uint8_t copyRepeats = phaseElements * 2 / ow;
        Copy(out, phases, uint64_t{64}, copyRepeats, {1, 1, 16, 8});
        Copy(out[ow], phases[2 * phaseElements], uint64_t{64}, copyRepeats, {1, 1, 16, 8});
    }

    __aicore__ inline void StorePrivateBands(uint32_t aicIdx, uint32_t sub) {
        const auto plan = this->PlanBands(0, aicIdx);
        const uint32_t width = t.width, ow = 2 * width, n = t.nTile;
        const bool compact = Shared && t.smallRows == kCompactBandPhases;
        const uint32_t yPlane = t.oh * ow;
        const uint32_t inBound = 2 * t.rowTile * width * n;
        const uint32_t nCount = n / 2;
        const auto in = ub.GetWithOffset<T>(inBound, 0);
        const auto out = ub.GetWithOffset<T>(inBound, inBound * sizeof(T));
        const uint8_t repeats = ow / 16;
        const uint16_t dstRep = repeats == 1 ? 0 : 16 / C0;
        const uint16_t srcRep = repeats == 1 ? 0 : 128 / C0;
        uint32_t iteration = 0;
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        for (uint32_t task = plan.firstTask; task < plan.taskCount; task += t.cubeCores, ++iteration) {
            uint32_t batch, nIdx, first, rows;
            this->DescribeBand(task, plan.firstBatch, batch, nIdx, first, rows);
            const uint32_t slot = iteration & 1;
            if (!Shared && iteration == 0) PublishPrivateInput(batch, first, rows, sub, slot);
            if (task + t.cubeCores < plan.taskCount) {
                uint32_t nb, nt, nf, nr;
                this->DescribeBand(task + t.cubeCores, plan.firstBatch, nb, nt, nf, nr);
                PublishPrivateInput(nb, nf, nr, sub, slot ^ 1);
            }
            const uint32_t cells = rows * width;
            const uint32_t count = 2 * cells * n;
            const uint32_t phaseElements = cells * 16;
            const uint32_t outPitch = 2 * rows * ow;
            const int64_t zOff = static_cast<int64_t>(aicIdx * 2 + slot) * slotStride;
            CrossCoreWaitFlag<2>(slot);
            if (!sub && iteration == 0) BandSync<HardEvent::MTE3_MTE2>();
            if (compact) {
                const uint16_t phaseBlocks = phaseElements / C0;
                DataCopy(in, ypSlots[zOff + sub * phaseElements], {4, phaseBlocks, phaseBlocks, 0});
            } else {
                DataCopy(in, ypSlots[zOff + sub * count], count);
            }
            if (task + 2 * t.cubeCores < plan.taskCount) CrossCoreSetFlag<2, PIPE_MTE2>(2 + slot);
            BandSync<HardEvent::MTE2_V>();
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
            if constexpr (Shared) {
                TransposeSharedBand(out, in, ub.GetWithOffset<T>(inBound, 2 * inBound * sizeof(T)), cells);
            } else for (uint32_t j = 0; j < 2 * rows; ++j) {
                const uint32_t row = j / 2;
                const uint32_t py = j & 1;
                uint64_t src[16], dst[16];
                const uint32_t local = py * 2 * phaseElements + row * width * 16;
                const uint64_t base = reinterpret_cast<uint64_t>(out[j * ow].GetPhyAddr());
                const uint64_t a = reinterpret_cast<uint64_t>(in[local].GetPhyAddr());
                const uint64_t b = reinterpret_cast<uint64_t>(in[local + phaseElements].GetPhyAddr());
                const uint64_t rowBytes = outPitch * sizeof(T);
                for (uint32_t k = 0; k < 8; ++k) {
                    src[2 * k] = a + k * 16 * sizeof(T);
                    src[2 * k + 1] = b + k * 16 * sizeof(T);
                }
                if constexpr (sizeof(T) == 2) {
                    for (uint32_t k = 0; k < 16; ++k) dst[k] = base + k * rowBytes;
                } else {
                    for (uint32_t k = 0; k < 8; ++k) {
                        dst[2 * k] = base + k * rowBytes;
                        dst[2 * k + 1] = base + k * rowBytes + 32;
                    }
                }
                TransDataTo5HD<T>(dst, src, {false, false, repeats, dstRep, srcRep});
                if constexpr (sizeof(T) == 4) {
                    for (uint32_t k = 0; k < 16; ++k) {
                        src[k] += 32;
                        dst[k] += 8 * rowBytes;
                    }
                    TransDataTo5HD<T>(dst, src, {false, false, repeats, dstRep, srcRep});
                }
            }
            BandSync<HardEvent::V_MTE2>();
            BandSync<HardEvent::V_MTE3>();
            const int64_t yOff = (static_cast<int64_t>(batch) * t.outChannels + sub * nCount) * yPlane + 2 * first * ow;
            DataCopyPad(y[yOff], out, {static_cast<uint16_t>(nCount),
                static_cast<uint32_t>(outPitch * sizeof(T)), 0,
                static_cast<uint32_t>((yPlane - outPitch) * sizeof(T)), 0});
            SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        }
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        PipeBarrier<PIPE_ALL>();
    }

public:
    __aicore__ inline void Run(GM_ADDR xx, GM_ADDR ww, GM_ADDR yy,
                               GM_ADDR wk, const ConvTranspose2DPlan& td) {
        const uint32_t id = GetBlockIdx();
        this->Bind(wk, td, id / 2);
        x.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(xx));
        w.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ww));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(yy));
        pipe.InitBuffer(ub, kPhaseUbBytes);
        const uint32_t sub = id & 1;
        const bool earlyInput = this->KeepBandWeightsInL0(4 * t.inChannels, 4 * t.nTile);
        if (earlyInput && !sub) CrossCoreSetFlag<2, PIPE_MTE3>(4);
        if constexpr (Shared && sizeof(T) == 4) {
            if (t.smallRows == kCompactBandPhases) PackCompactPhaseWeights(id);
            else PackPrivateWeights();
        } else {
            PackPrivateWeights();
        }
        if constexpr (Shared) {
            if (sub || !earlyInput) {
                uint32_t batch, nIdx, first, rows;
                this->DescribeBand(id / 2, 0, batch, nIdx, first, rows);
                if (earlyInput) PublishPrivateInput<true>(batch, first, rows, sub, 0);
                else PublishPrivateInput(batch, first, rows, sub, 0);
            }
            CrossCoreSetFlag<0, PIPE_MTE3>(8);
            CrossCoreWaitFlag<0>(8);
            CrossCoreSetFlag<2, PIPE_MTE3>(9);
        }
        StorePrivateBands(id / 2, sub);
    }
};

template<typename T, bool Shared = false>
class Cube : private Workspace<T, Shared> {
    using Workspace<T, Shared>::C0;
    using Workspace<T, Shared>::t;
    using Workspace<T, Shared>::xp;
    using Workspace<T, Shared>::wp;
    using Workspace<T, Shared>::ypSlots;
    using Workspace<T, Shared>::slotStride;
    TPipe pipe;
    TBuf<TPosition::A1> a1Buf;
    TBuf<TPosition::A2> a2Buf0, a2Buf1;
    TBuf<TPosition::B2> b2Buf0, b2Buf1;
    TBuf<TPosition::B1> allWeights;
    TBuf<TPosition::CO1> cBuf0, cBuf1;
    TBuf<TPosition::C1> biasL1;
    TBuf<TPosition::C2> biasBT;

    template<bool Initialize, uint8_t Flag>
    __aicore__ inline void MmadCompactPhase(const LocalTensor<float>& c, const LocalTensor<T>& a,
        const LocalTensor<T>& b, const LocalTensor<float>& bias, uint16_t m, uint16_t n, uint16_t k) {
        MmadParams mm{};
        mm.m = m;
        mm.n = n;
        mm.k = k;
        mm.unitFlag = Flag;
        mm.cmatrixInitVal = Initialize && !t.hasBias;
        mm.cmatrixSource = Initialize && t.hasBias;
        if constexpr (Initialize) {
            if (t.hasBias) Mmad(c, a, b, bias, mm);
            else Mmad(c, a, b, mm);
        } else {
            Mmad(c, a, b, mm);
        }
    }

    __aicore__ inline void RunCompactPhases(GM_ADDR bb, uint32_t core) {
        const uint16_t m = t.mTile, co = t.nTile, k = 2 * t.inChannels;
        const uint32_t width = t.width, rows = t.rowTile;
        const uint32_t a1Elems = (rows + 1) * width * t.inChannels;
        const uint32_t bPanel = k * co, weightElems = 5 * bPanel;
        const uint32_t cPanel = m * co;
        pipe.InitBuffer(a1Buf, 2 * a1Elems * sizeof(T));
        pipe.InitBuffer(a2Buf0, m * k * sizeof(T));
        pipe.InitBuffer(a2Buf1, m * k * sizeof(T));
        pipe.InitBuffer(allWeights, weightElems * sizeof(T));
        pipe.InitBuffer(b2Buf0, weightElems * sizeof(T));
        pipe.InitBuffer(cBuf0, 4 * cPanel * sizeof(float));
        pipe.InitBuffer(cBuf1, 4 * cPanel * sizeof(float));
        SetHF32Mode(false);

        LocalTensor<float> bias;
        if (t.hasBias) {
            GlobalTensor<float> b;
            b.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bb));
            pipe.InitBuffer(biasL1, co * sizeof(float));
            pipe.InitBuffer(biasBT, 2 * co * sizeof(float));
            bias = biasBT.Get<float>();
            DataCopy(biasL1.Get<float>(), b, co);
            BandSync<HardEvent::MTE2_MTE1>(EVENT_ID3);
            const DataCopyParams biasCopy{1, static_cast<uint16_t>(co / 16), 0, 0};
            DataCopy(bias, biasL1.Get<float>(), biasCopy);
            DataCopy(bias[co], biasL1.Get<float>(), biasCopy);
            BandSync<HardEvent::MTE1_M>(EVENT_ID3);
        }

        const auto a1 = a1Buf.Get<T>();
        const auto aHorizontal = a2Buf0.Get<T>();
        const auto aVertical = a2Buf1.Get<T>();
        const auto b2 = b2Buf0.Get<T>();
        SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID7);
        uint32_t batch, nIdx, first, bandRows;
        this->DescribeBand(core, 0, batch, nIdx, first, bandRows);
        uint32_t live = t.height - first < rows + 1 ? t.height - first : rows + 1;
        CrossCoreWaitFlag<2>(4);
        DataCopy(a1, xp, live * width * static_cast<uint32_t>(t.inChannels));
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);

        const uint32_t slots = t.batches * t.tiles > t.cubeCores ? 2 : 1;
        for (uint32_t slot = 0; slot < slots; ++slot) {
            const auto a = a1[slot * a1Elems];
            const auto c = (slot ? cBuf1 : cBuf0).template Get<float>();
            const uint8_t padBottom = rows + 1 - live;
            LoadData3DParamsV2<T> horizontal{};
            horizontal.padList[1] = 1;
            horizontal.l1H = live;
            horizontal.l1W = width;
            horizontal.channelSize = t.inChannels;
            horizontal.mExtension = m;
            horizontal.kExtension = k;
            horizontal.strideW = horizontal.strideH = 1;
            horizontal.filterW = 2;
            horizontal.filterH = 1;
            horizontal.dilationFilterW = horizontal.dilationFilterH = 1;
            auto vertical = horizontal;
            vertical.padList[1] = 0;
            vertical.padList[3] = padBottom;
            vertical.filterW = 1;
            vertical.filterH = 2;
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
            LoadData(aHorizontal, a, horizontal);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID7);
            LoadData(aVertical, a, vertical);
            if (!slot) {
                const auto weight = allWeights.Get<T>();
                CrossCoreWaitFlag<2>(9);
                DataCopy(weight, wp, weightElems);
                BandSync<HardEvent::MTE2_MTE1>(EVENT_ID2);
                LoadData2DParams ld{};
                ld.srcStride = 1;
                ld.repeatTimes = weightElems / (16 * C0);
                LoadData(b2, weight, ld);
            }
            SetFlag<HardEvent::MTE1_M>(EVENT_ID6);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID7);

            WaitFlag<HardEvent::MTE1_M>(EVENT_ID6);
            MmadCompactPhase<true, 3>(c, aHorizontal, b2, bias, m, 2 * co, k);
            MmadCompactPhase<true, 2>(c[3 * cPanel], aHorizontal, b2[3 * bPanel], bias, m, co, k);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID6);

            horizontal.padList[3] = padBottom;
            horizontal.mStartPt = width;
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
            LoadData(aHorizontal, a, horizontal);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID6);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID7);
            MmadCompactPhase<true, 3>(c[2 * cPanel], aVertical, b2[2 * bPanel], bias, m, co, k);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID7);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID6);
            MmadCompactPhase<false, 3>(c[3 * cPanel], aHorizontal, b2[4 * bPanel], bias, m, co, k);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID6);

            const auto z = ypSlots[static_cast<int64_t>(2 * core + slot) * slotStride];
            const FixpipeParamsV220 fix{static_cast<uint16_t>(4 * co), m, m, 2u * m,
                false, QuantMode_t::NoQuant, 0, 1, 0, 0, 3};
            Fixpipe<T, float, CFG_NZ>(z, c, fix);
            SetFlag<HardEvent::FIX_M>(static_cast<TEventID>(slot));
            CrossCoreSetFlag<2, PIPE_FIX>(slot);
            if (!slot && slots > 1) {
                this->DescribeBand(core + t.cubeCores, 0, batch, nIdx, first, bandRows);
                live = t.height - first < rows + 1 ? t.height - first : rows + 1;
                CrossCoreWaitFlag<2>(5);
                DataCopy(a1[a1Elems], xp[a1Elems], live * width * static_cast<uint32_t>(t.inChannels));
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
            }
        }
        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        if (slots > 1) WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID7);
    }

    __aicore__ inline void LoadReadyWeights(const LocalTensor<T>& weight, const LocalTensor<T>& b2,
                                           uint32_t fullK, uint32_t n, bool residentB2) {
        CrossCoreWaitFlag<2>(9);
        DataCopy(weight, wp, fullK * n);
        if (residentB2) {
            BandSync<HardEvent::MTE2_MTE1>(EVENT_ID2);
            LoadData2DParams ld{};
            ld.srcStride = 1;
            ld.repeatTimes = fullK / C0 * (n / 16);
            LoadData(b2, weight, ld);
        } else if constexpr (!Shared) {
            BandSync<HardEvent::MTE2_MTE1>(EVENT_ID2);
        }
    }

    __aicore__ inline void ComputePrivateBands(uint32_t aicIdx, uint32_t& iter) {
        const auto plan = this->PlanBands(0, aicIdx);
        const uint32_t width = t.width;
        const uint32_t n = 4 * t.nTile;
        const uint32_t fullK = 4 * t.inChannels;
        const uint32_t nt = n / 16;
        const bool residentB2 = this->KeepBandWeightsInL0(fullK, n);
        const bool single = t.mTile * n * sizeof(float) > 64 * 1024;
        const auto weight = allWeights.Get<T>();
        const auto a1 = a1Buf.Get<T>();
        const auto a2_0 = a2Buf0.Get<T>();
        const auto b2_0 = b2Buf0.Get<T>();
        const auto a2_1 = residentB2 ? a2_0 : a2Buf1.Get<T>();
        const auto b2_1 = residentB2 ? b2_0 : b2Buf1.Get<T>();
        SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
        if (!residentB2) SetFlag<HardEvent::M_MTE1>(EVENT_ID7);
        if (!residentB2) LoadReadyWeights(weight, b2_0, fullK, n, false);
        for (uint32_t task = plan.firstTask; task < plan.taskCount; task += t.cubeCores, ++iter) {
            uint32_t batch, nIdx, first, rows;
            this->DescribeBand(task, plan.firstBatch, batch, nIdx, first, rows);
            const uint16_t m = Shared ? kCubeSpatial : rows * width;
            const uint16_t live = t.height - first < rows + 1 ? t.height - first : rows + 1;
            const uint32_t slot = iter & 1;
            const uint32_t accSlot = single ? 0 : slot;
            const TEventID ev = static_cast<TEventID>(accSlot);
            if (iter >= 2) CrossCoreWaitFlag<2>(2 + slot);
            if (iter) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
            CrossCoreWaitFlag<2>(4 + slot);
            const int64_t xOff = static_cast<int64_t>(slot) * (t.rowTile + 1) * width * t.inChannels;
            DataCopy(a1, xp[xOff], live * width * static_cast<uint32_t>(t.inChannels));
            BandSync<HardEvent::MTE2_MTE1>(EVENT_ID2);
            const auto acc = (accSlot ? cBuf1 : cBuf0).template Get<float>();
            LoadData3DParamsV2<T> load{};
            load.padList[1] = 1;
            load.padList[3] = rows + 1 - live;
            load.l1H = live;
            load.l1W = width;
            load.channelSize = t.inChannels;
            load.mExtension = m;
            load.strideW = 1;
            load.strideH = 1;
            load.filterW = 2;
            load.filterH = 2;
            load.dilationFilterW = 1;
            load.dilationFilterH = 1;
            load.padValue = static_cast<T>(0);

            if (residentB2) {
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
                load.kExtension = fullK;
                LoadData(a2_0, a1, load);
                // The first A panel is already issued when the shared weights are still publishing.
                if (!iter) LoadReadyWeights(weight, b2_0, fullK, n, true);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID6);
                if (iter >= (single ? 1 : 2)) WaitFlag<HardEvent::FIX_M>(ev);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID6);
                MmadParams mm{};
                mm.m = m;
                mm.n = n;
                mm.k = fullK;
                mm.unitFlag = 3;
                mm.cmatrixSource = t.hasBias;
                mm.cmatrixInitVal = !t.hasBias;
                if (t.hasBias) Mmad(acc, a2_0, b2_0, biasBT.Get<float>(), mm);
                else Mmad(acc, a2_0, b2_0, mm);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
            } else {
                const uint16_t step0 = fullK < t.kTile ? fullK : t.kTile;
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
                load.kExtension = step0;
                load.kStartPt = 0;
                LoadData(a2_0, a1, load);
                LoadData2DParams ld{};
                ld.srcStride = 1;
                ld.repeatTimes = step0 / C0 * nt;
                LoadData(b2_0, weight, ld);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID6);

                if (iter >= (single ? 1 : 2)) WaitFlag<HardEvent::FIX_M>(ev);
                uint32_t s = 0;
                for (uint32_t k = 0; k < fullK; k += t.kTile, s ^= 1) {
                    const uint16_t step = fullK - k < t.kTile ? fullK - k : t.kTile;
                    const uint32_t nextK = k + step;
                    if (nextK < fullK) {
                        const uint16_t nextStep = fullK - nextK < t.kTile ? fullK - nextK : t.kTile;
                        const TEventID nev = (s ^ 1) ? EVENT_ID7 : EVENT_ID6;
                        WaitFlag<HardEvent::M_MTE1>(nev);
                        load.kExtension = nextStep;
                        load.kStartPt = nextK;
                        LoadData<T, kReuseLoad3dParams>(s ? a2_0 : a2_1, a1, load);
                        ld.repeatTimes = nextStep / C0 * nt;
                        LoadData(s ? b2_0 : b2_1, weight[nextK * n], ld);
                        SetFlag<HardEvent::MTE1_M>(nev);
                    }
                    const TEventID curEv = s ? EVENT_ID7 : EVENT_ID6;
                    WaitFlag<HardEvent::MTE1_M>(curEv);
                    if (m == 16 && k) PipeBarrier<PIPE_M>();
                    MmadParams mm{};
                    mm.m = m;
                    mm.n = n;
                    mm.k = step;
                    mm.unitFlag = nextK == fullK ? 3 : 2;
                    if (!k && t.hasBias) {
                        mm.cmatrixInitVal = false;
                        mm.cmatrixSource = true;
                        Mmad(acc, s ? a2_1 : a2_0, s ? b2_1 : b2_0, biasBT.Get<float>(), mm);
                    } else {
                        mm.cmatrixInitVal = !k;
                        Mmad(acc, s ? a2_1 : a2_0, s ? b2_1 : b2_0, mm);
                    }
                    SetFlag<HardEvent::M_MTE1>(curEv);
                }
            }
            if (task + t.cubeCores < plan.taskCount) SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
            const auto z = ypSlots[static_cast<int64_t>(aicIdx * 2 + slot) * slotStride];
            constexpr QuantMode_t mode = sizeof(T) == 2 ? QuantMode_t::F322F16 : QuantMode_t::NoQuant;
            const FixpipeParamsV220 fix{static_cast<uint16_t>(n), m, m,
                static_cast<uint32_t>(m * (16 / C0)), false, mode, 0, 1, 0, 0, 3};
            Fixpipe<T, float, CFG_NZ>(z, acc, fix);
            SetFlag<HardEvent::FIX_M>(ev);
            CrossCoreSetFlag<2, PIPE_FIX>(slot);
        }
        if (iter > 0) WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        if (!single && iter > 1) WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
        if (!residentB2) WaitFlag<HardEvent::M_MTE1>(EVENT_ID7);
    }

public:
    __aicore__ inline void Run(GM_ADDR bb, GM_ADDR wk, const ConvTranspose2DPlan& td) {
        const uint32_t aic = GetBlockIdx();
        this->Bind(wk, td, aic);
        if constexpr (Shared && sizeof(T) == 4) {
            if (t.smallRows == kCompactBandPhases) {
                RunCompactPhases(bb, aic);
                return;
            }
        }
        const uint32_t n = 4 * t.nTile;
        const uint32_t acc = t.mTile * n * sizeof(float);
        const uint32_t fullK = 4 * t.inChannels;
        const bool residentB2 = this->KeepBandWeightsInL0(fullK, n);
        pipe.InitBuffer(a1Buf, (t.rowTile + 1) * t.width * t.inChannels * sizeof(T));
        const uint32_t k = residentB2 ? fullK : t.kTile;
        pipe.InitBuffer(a2Buf0, t.mTile * k * sizeof(T));
        pipe.InitBuffer(b2Buf0, k * n * sizeof(T));
        if (!residentB2) {
            pipe.InitBuffer(a2Buf1, t.mTile * k * sizeof(T));
            pipe.InitBuffer(b2Buf1, k * n * sizeof(T));
        }
        pipe.InitBuffer(allWeights, fullK * n * sizeof(T));
        pipe.InitBuffer(cBuf0, acc);
        if (acc <= 64 * 1024) pipe.InitBuffer(cBuf1, acc);
        if constexpr (sizeof(T) == 4) SetHF32Mode(false);
        if (t.hasBias) {
            GlobalTensor<float> b;
            b.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bb));
            pipe.InitBuffer(biasL1, t.nTile * sizeof(float));
            pipe.InitBuffer(biasBT, n * sizeof(float));
            DataCopy(biasL1.Get<float>(), b, {1, static_cast<uint16_t>(t.nTile / 8), 0, 0});
            BandSync<HardEvent::MTE2_MTE1>(EVENT_ID3);
            for (uint32_t group = 0; group < t.nTile / 16; ++group) {
                for (uint32_t phase = 0; phase < 4; ++phase) {
                    DataCopy(biasBT.Get<float>()[(4 * group + phase) * 16],
                        biasL1.Get<float>()[group * 16], {1, 1, 0, 0});
                }
            }
            BandSync<HardEvent::MTE1_M>(EVENT_ID3);
        }
        uint32_t iter = 0;
        ComputePrivateBands(aic, iter);
    }
};

template<typename T, bool Shared = false>
__aicore__ inline void Run(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                           GM_ADDR wk, const ConvTranspose2DPlan& td) {
    if ASCEND_IS_AIV {
        Vector<T, Shared> op;
        op.Run(x, w, y, wk, td);
    } else {
        Cube<T, Shared> op;
        op.Run(b, wk, td);
    }
}
}

#endif  // CANNJUDGE_PRIVATE_3568FD7A4D8E6FB5139D_H
#ifndef CANNJUDGE_PRIVATE_C0DFE225AC7AA39C517C_H
#define CANNJUDGE_PRIVATE_C0DFE225AC7AA39C517C_H
namespace DirectStrideOne {

constexpr uint32_t C0 = 16;

alignas(256) static __gm__ const uint16_t identityFractal[C0 * C0] = {
    0x3c00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0x3c00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0x3c00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0x3c00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0x3c00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0x3c00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0x3c00, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0x3c00, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0x3c00, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3c00, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3c00, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3c00, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3c00, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3c00, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3c00, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3c00,
};
__aicore__ inline int32_t Min(int32_t a, int32_t b) { return a < b ? a : b; }
__aicore__ inline int32_t Max(int32_t a, int32_t b) { return a > b ? a : b; }
__aicore__ inline uint32_t Align(uint32_t n) { return (n + C0 - 1) / C0 * C0; }

__aicore__ inline void LoadIdentity(const LocalTensor<half>& dst, const LocalTensor<half>& identity,
                                    uint16_t size) {
    const uint16_t blocks = size / C0;
    if (blocks > 1) {
        InitConstValue(dst, InitConstValueParams<half>{1, static_cast<uint16_t>(blocks * blocks), 0, half(0)});
    }
    LoadData2DParams ld{};
    ld.repeatTimes = blocks;
    ld.dstGap = blocks;
    LoadData(dst, identity, ld);
}

__aicore__ inline void LoadLinearTranspose(const LocalTensor<half>& a, const LocalTensor<half>& raw,
                                          uint16_t ci, uint16_t cells) {
    LoadData3DParamsV2<half> load{};
    load.l1H = ci;
    load.l1W = cells / C0;
    load.channelSize = C0;
    load.filterW = load.strideW = load.l1W;
    load.mExtension = ci;
    load.kExtension = cells;
    load.enTranspose = true;
    LoadData(a, raw, load);
}

__aicore__ inline void FinishTranspose(const LocalTensor<half>& dst, const LocalTensor<half>& a,
                                      const LocalTensor<half>& unit, const LocalTensor<float>& acc,
                                      uint16_t ci, uint16_t cells) {
    const uint16_t padded = Align(cells);
    LocalBands::BandSync<HardEvent::MTE1_M>(EVENT_ID0);
    MmadParams mm{};
    mm.m = padded;
    mm.n = ci;
    mm.k = ci;
    mm.unitFlag = 3;
    mm.cmatrixInitVal = true;
    Mmad(acc, a, unit, mm);
    const FixpipeParamsV220 fix{ci, cells, padded, cells, false, QuantMode_t::F322F16,
                               0, 1, 0, 0, 3};
    Fixpipe<half, float, CFG_NZ>(dst, acc, fix);
}

__aicore__ inline void Transpose(const LocalTensor<half>& dst, const LocalTensor<half>& raw,
                               const LocalTensor<half>& a, const LocalTensor<half>& unit,
                               const LocalTensor<float>& acc, uint16_t ci, uint16_t cells) {
    LoadData2dTransposeParams transpose{};
    transpose.repeatTimes = Align(cells) * ci / (C0 * C0);
    transpose.srcStride = 1;
    LoadDataWithTranspose(a, raw, transpose);
    LocalBands::BandSync<HardEvent::MTE1_MTE2>(EVENT_ID0);
    FinishTranspose(dst, a, unit, acc, ci, cells);
    LocalBands::BandSync<HardEvent::FIX_M>(EVENT_ID0);
    LocalBands::BandSync<HardEvent::M_MTE1>(EVENT_ID0);
}

__aicore__ inline void Run(GM_ADDR xx, GM_ADDR ww, GM_ADDR bb, GM_ADDR yy,
                           const ConvTranspose2DTilingData& t) {
    const uint32_t core = GetBlockIdx();
    const uint32_t groups = t.outChannels / t.mTile;
    const uint32_t group = core % groups;
    const uint32_t lane = core / groups;
    const uint32_t lanes = (t.cubeCores + groups - 1 - group) / groups;
    const uint32_t bands = t.tiles ? t.tiles : lanes;
    const uint32_t band = t.tiles ? lane % bands : lane;
    const uint32_t batchStart = t.tiles ? (lane / bands) * t.oh : 0;
    const uint32_t span = t.tiles ? t.oh : t.batches * t.oh;
    const uint32_t first = batchStart + band * span / bands;
    const uint32_t last = batchStart + (band + 1) * span / bands;
    const uint16_t co = t.mTile, ci = t.inChannels;
    const uint16_t taps = t.kh * t.kw;
    const uint16_t weightCells = co * taps;
    const uint16_t fullK = ci * taps;
    const uint32_t inPlane = t.height * t.width;
    const uint32_t outPlane = t.oh * t.ow;
    LocalMemAllocator<AscendC::Hardware::L1> l1;
    LocalMemAllocator<AscendC::Hardware::L0A> l0a;
    LocalMemAllocator<AscendC::Hardware::L0B> l0b;
    LocalMemAllocator<AscendC::Hardware::L0C> l0c;
    LocalMemAllocator<AscendC::Hardware::BIAS> bt;
    const auto identity = l1.Alloc<TPosition::B1, half>(C0 * C0);
    const auto raw = l1.Alloc<TPosition::A1, half>(32768);
    const uint32_t weightSpace = weightCells * ci;
    const auto weight = l1.Alloc<TPosition::C1, half>(weightSpace + 32768);
    const auto input = weight[weightSpace];
    const auto packedW = l1.Alloc<TPosition::C1, half>(weightCells * ci);
    const auto intermediate = l1.Alloc<TPosition::C1, half>(32768);
    const auto bias = l1.Alloc<TPosition::C1, float>(co);
    const auto biasTable = bt.Alloc<TPosition::C2, float>(co);
    const auto a = l0a.Alloc<TPosition::A2, half>(32768);
    const auto b = l0b.Alloc<TPosition::B2, half>(32768);
    const auto c = l0c.Alloc<TPosition::CO1, float>(32768);
    GlobalTensor<half> x, w, y, unit;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(xx));
    w.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(ww));
    y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(yy));
    unit.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(const_cast<__gm__ uint16_t*>(identityFractal)));
    DataCopy(identity, unit, C0 * C0);
    if (t.hasBias) {
        GlobalTensor<float> biasGm;
        biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bb));
        DataCopy(bias, biasGm[group * co], co);
    }
    const int32_t firstRow = first % t.oh;
    const int32_t firstRows = Min(t.rowTile, Min(last - first, t.oh - firstRow));
    const int32_t firstInTop = Max(0, firstRow + t.pad - (t.kh - 1) * t.dilation);
    const int32_t firstInEnd = Min(t.height, firstRow + firstRows + t.pad);
    const uint16_t firstCells = (firstInEnd - firstInTop) * t.width;
    const bool fuseInput = ci == C0 && (weightCells + Align(firstCells)) * ci <= 32768;
    const bool linear = fuseInput && firstRows == last - first && t.width % C0 == 0;
    const uint16_t weightStride = t.outChannels * taps;
    if (linear) {
        DataCopy(raw, w[group * weightCells], {ci, static_cast<uint16_t>(weightCells / C0),
            static_cast<uint16_t>((weightStride - weightCells) / C0), 0});
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
    } else {
        DataCopy(raw, w[group * weightCells], Nd2NzParams{1, ci, weightCells, 0, weightStride, ci, 1, 0});
    }
    if (fuseInput) {
        const int64_t inputOffset = static_cast<int64_t>(first / t.oh) * ci * inPlane + firstInTop * t.width;
        if (linear) {
            DataCopy(raw[weightSpace], x[inputOffset], {ci, static_cast<uint16_t>(firstCells / C0),
                static_cast<uint16_t>((inPlane - firstCells) / C0), 0});
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
        } else {
            DataCopy(raw[weightSpace], x[inputOffset],
                     Nd2NzParams{1, ci, firstCells, 0, static_cast<uint16_t>(inPlane), ci, 1, 0});
        }
    }
    const uint16_t kGroup = taps * C0;
    const auto reverseB = linear ? b[C0 * C0] : b;
    const InitConstValueParams<half> zero{1, static_cast<uint16_t>(taps * taps), 0, half(0)};
    LoadData2DParams reverse{};
    reverse.repeatTimes = taps;
    reverse.dstGap = taps > 1 ? taps - 2 : 0;
    const auto antiDiagonal = reverseB[(taps - 1) * C0 * C0];
    // Initialize the tap permutation while the DMA reads the linear panels.
    if (linear) {
        InitConstValue(reverseB, zero);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
    } else {
        LocalBands::BandSync<HardEvent::MTE2_MTE1>(EVENT_ID0);
    }
    LoadIdentity(b, identity, ci);
    if (t.hasBias) DataCopy(biasTable, bias, {1, static_cast<uint16_t>(co / C0), 0, 0});
    if (linear) {
        LoadData(antiDiagonal, identity, reverse);
        LoadLinearTranspose(a, raw, ci, weightCells);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
        LoadLinearTranspose(a[weightSpace], raw[weightSpace], ci, firstCells);
        FinishTranspose(weight, a, b, c, ci, weightCells + firstCells);
        LocalBands::BandSync<HardEvent::FIX_MTE1>(EVENT_ID0);
    } else {
        // With one input channel block, both panels can share a single format conversion.
        Transpose(weight, raw, a, b, c, ci, fuseInput ? weightCells + firstCells : weightCells);
        InitConstValue(reverseB, zero);
        LoadData(antiDiagonal, identity, reverse);
    }
    // The anti-diagonal projection reverses the spatial taps in each input block.
    // The NZ result is already the ZN right operand for the convolution.
    LoadData3DParamsV2<half> weightLoad{};
    weightLoad.l1H = co;
    weightLoad.l1W = taps;
    weightLoad.channelSize = C0;
    weightLoad.filterW = taps;
    weightLoad.strideW = taps;
    weightLoad.mExtension = co;
    weightLoad.kExtension = kGroup;
    for (uint32_t cb = 0; cb < ci / C0; ++cb) {
        LoadData(a, weight[cb * weightCells * C0], weightLoad);
        LocalBands::BandSync<HardEvent::MTE1_M>(EVENT_ID0);
        MmadParams mm{};
        mm.m = co;
        mm.n = kGroup;
        mm.k = kGroup;
        mm.unitFlag = 3;
        mm.cmatrixInitVal = true;
        Mmad(c, a, reverseB, mm);
        const FixpipeParamsV220 fix{kGroup, co, co, co, false, QuantMode_t::F322F16, 0, 1, 0, 0, 3};
        Fixpipe<half, float, CFG_NZ>(packedW[cb * co * kGroup], c, fix);
        LocalBands::BandSync<HardEvent::FIX_MTE1>(EVENT_ID0);
    }


    for (uint32_t row = first; row < last;) {
        const uint32_t batch = row / t.oh;
        const int32_t oh = row % t.oh;
        const int32_t rows = Min(t.rowTile, Min(last - row, t.oh - oh));
        const int32_t inTop = Max(0, oh + t.pad - (t.kh - 1) * t.dilation);
        const int32_t inBottom = Min(t.height, oh + rows + t.pad);
        const uint16_t inRows = inBottom - inTop;
        const uint16_t cells = inRows * t.width;
        const uint16_t n = Align(rows * t.ow);
        const uint16_t limit = 32768 / Max(co, n) / C0 * C0;
        if (row != first || !fuseInput) {
            DataCopy(raw, x[(static_cast<int64_t>(batch) * ci) * inPlane + inTop * t.width],
                     Nd2NzParams{1, ci, cells, 0, static_cast<uint16_t>(inPlane), ci, 1, 0});
            LocalBands::BandSync<HardEvent::MTE2_MTE1>(EVENT_ID0);
            LoadIdentity(b, identity, ci);
            Transpose(input, raw, a, b, c, ci, cells);
        }

        LoadData3DParamsV2<half> im2col{};
        im2col.l1H = inRows;
        im2col.l1W = t.width;
        im2col.channelSize = ci;
        im2col.filterW = t.kw;
        im2col.filterH = t.kh;
        im2col.dilationFilterH = im2col.dilationFilterW = t.dilation;
        im2col.padList[0] = (t.kw - 1) * t.dilation - t.pad;
        im2col.padList[1] = t.ow + t.pad - t.width;
        im2col.padList[2] = inTop + (t.kh - 1) * t.dilation - t.pad - oh;
        im2col.padList[3] = oh + rows + t.pad - inBottom + (n - 1) / t.ow + 1 - rows;
        im2col.mExtension = n;

        for (uint32_t k = 0; k < fullK; k += limit) {
            const uint16_t live = Min(limit, fullK - k);
            im2col.kStartPt = k;
            im2col.kExtension = live;
            LoadData(a, input, im2col);
            LoadData2DParams ld{};
            ld.repeatTimes = live * co / (C0 * C0);
            ld.srcStride = 1;
            LoadData(b, packedW[k * co], ld);
            LocalBands::BandSync<HardEvent::MTE1_M>(EVENT_ID0);
            MmadParams mm{};
            mm.m = n;
            mm.n = co;
            mm.k = live;
            mm.unitFlag = k + live == fullK ? 3 : 2;
            mm.cmatrixInitVal = k == 0 && !t.hasBias;
            mm.cmatrixSource = k == 0 && t.hasBias;
            if (mm.cmatrixSource) Mmad(c, a, b, biasTable, mm);
            else Mmad(c, a, b, mm);
            if (k + live < fullK) LocalBands::BandSync<HardEvent::M_MTE1>(EVENT_ID0);
            if (n / C0 * (co / C0) < 10) PipeBarrier<PIPE_M>();
        }
        // This NZ result is also the transposed view consumed by L0B.
        const FixpipeParamsV220 stage{co, n, n, n, false, QuantMode_t::F322F16, 0, 1, 0, 0, 3};
        Fixpipe<half, float, CFG_NZ>(intermediate, c, stage);
        LocalBands::BandSync<HardEvent::FIX_MTE1>(EVENT_ID0);

        LoadIdentity(a, identity, co);
        LoadData2DParams loadOutput{};
        loadOutput.srcStride = 1;
        loadOutput.repeatTimes = co * n / (C0 * C0);
        LoadData(b, intermediate, loadOutput);
        LocalBands::BandSync<HardEvent::MTE1_M>(EVENT_ID0);
        MmadParams transpose{};
        transpose.m = co;
        transpose.n = n;
        transpose.k = co;
        transpose.unitFlag = 3;
        transpose.cmatrixInitVal = true;
        Mmad(c, a, b, transpose);
        const FixpipeParamsV220 fix{static_cast<uint16_t>(rows * t.ow), co, co, outPlane,
                                    false, QuantMode_t::F322F16, 0, 1, 0, 0, 3};
        Fixpipe<half, float, CFG_ROW_MAJOR>(y[(static_cast<int64_t>(batch) * t.outChannels +
                                           group * co) * outPlane + oh * t.ow], c, fix);
        row += rows;
        if (row < last) LocalBands::BandSync<HardEvent::FIX_MTE1>(EVENT_ID0);
        else LocalBands::BandSync<HardEvent::FIX_M>(EVENT_ID0);
    }
}
}


#endif  // CANNJUDGE_PRIVATE_C0DFE225AC7AA39C517C_H
#ifndef CANNJUDGE_PRIVATE_0EA4D6AD6AC4CD803469_H
#define CANNJUDGE_PRIVATE_0EA4D6AD6AC4CD803469_H
namespace DirectStrideTwo {
using LocalBands::BandSync;
using DirectStrideOne::Min;
using DirectStrideOne::Max;
constexpr uint32_t C0 = 16;

// Identity fractal + four elementary 16x16 column-expansion fractals in one contiguous table.
alignas(512) static __gm__ const uint16_t projectionFractals[5 * C0 * C0] = {
    0x3c00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0x3c00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0x3c00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0x3c00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0x3c00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0x3c00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0x3c00, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0x3c00, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0x3c00, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3c00, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3c00, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3c00, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3c00, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3c00, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3c00, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3c00,

    0x3c00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0x3c00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0x3c00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0x3c00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0x3c00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0x3c00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0x3c00, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0x3c00, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0x3c00, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3c00, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3c00, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3c00, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3c00, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3c00, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3c00, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3c00,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0x3c00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0x3c00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0x3c00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0x3c00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0x3c00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0x3c00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0x3c00, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0x3c00, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0x3c00, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3c00, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3c00, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3c00, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3c00, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3c00, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3c00, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3c00,
};

__aicore__ inline void BuildWeightProjection(const LocalTensor<half>& b,
                                             const LocalTensor<half>& identity) {
    constexpr uint32_t slots = 12;
    InitConstValue(b, InitConstValueParams<half>{1, 9 * slots, 0, half(0)});
    LoadData2DParams ld{};
    ld.repeatTimes = 1;
    const uint8_t tapSlot[9] = {11, 8, 9, 3, 0, 1, 7, 4, 5};
    for (uint32_t tap = 0; tap < 9; ++tap)
        LoadData(b[(tap * slots + tapSlot[tap]) * C0 * C0], identity, ld);
}

__aicore__ inline void BuildHorizontalProjection(const LocalTensor<half>& b,
        const LocalTensor<half>& projections, uint32_t width) {
    const uint32_t wBlocks = width / C0, blocks = 4 * wBlocks;
    InitConstValue(b, InitConstValueParams<half>{1, static_cast<uint16_t>(blocks * blocks), 0, half(0)});
    LoadData2DParams ld{};
    ld.repeatTimes = wBlocks;
    ld.dstGap = blocks + 1;
    for (uint32_t py = 0; py < 2; ++py) {
        for (uint32_t px = 0; px < 2; ++px) {
            const uint32_t at = ((2 * py + px) * wBlocks * blocks + 2 * py * wBlocks) * C0 * C0;
            LoadData(b[at], projections[(2 * px) * C0 * C0], ld);
            LoadData(b[at + C0 * C0], projections[(2 * px + 1) * C0 * C0], ld);
        }
    }
}

template<bool Flat>
__aicore__ inline void EmitRows(const LocalTensor<half>& a, const LocalTensor<half>& b,
        const LocalTensor<float>& c, const LocalTensor<half>& stage, const GlobalTensor<half>& y,
        const ConvTranspose2DTilingData& t, uint32_t group, uint32_t batch, uint32_t first,
        uint32_t rows0, uint32_t rows1, uint16_t cells) {
    const uint32_t co = t.nTile, width = t.width, coBlocks = co / C0;
    const uint32_t wBlocks = width / C0, kBlocks = 4 * wBlocks;
    const uint32_t outPlane = t.oh * t.ow;
    const uint16_t n = 4 * width;
    const uint32_t rowTile = 32768 / (co * n);
    for (uint32_t row = 0; row < rows0 + rows1;) {
        const bool second = Flat && row >= rows0;
        const uint32_t stageRow = row + second;
        const uint32_t outRow = second ? row - rows0 : first + row;
        const uint16_t live = Min(rowTile, (second ? rows0 + rows1 : rows0) - row);
        LoadData2dTransposeParams tr{};
        tr.repeatTimes = live; tr.srcStride = wBlocks;
        tr.dstGap = coBlocks * kBlocks - 1;
        for (uint32_t phase = 0; phase < 4; ++phase) {
            for (uint32_t cb = 0; cb < coBlocks; ++cb) {
                const uint32_t src = (phase * coBlocks + cb) * C0 * cells + stageRow * width * C0;
                const uint32_t dst = (cb * kBlocks + phase * wBlocks) * C0 * C0;
                for (uint32_t xb = 0; xb < wBlocks; ++xb)
                    LoadDataWithTranspose(a[dst + xb * C0 * C0], stage[src + xb * C0 * C0], tr);
            }
        }
        BandSync<HardEvent::MTE1_M>();
        if (row) WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        const uint16_t m = live * co;
        MmadParams mm{};
        mm.m = m; mm.n = n; mm.k = n;
        mm.cmatrixInitVal = true; mm.unitFlag = 3;
        Mmad(c, a, b, mm);
        const FixpipeParamsV220 outFix{n, static_cast<uint16_t>(co), m, outPlane, false,
            QuantMode_t::F322F16, 0, live, static_cast<uint16_t>(co / C0), n, 3};
        Fixpipe<half, float, CFG_ROW_MAJOR>(y[(static_cast<int64_t>(batch + second) * t.outChannels +
                                    group * co) * outPlane + outRow * n], c, outFix);
        SetFlag<HardEvent::FIX_M>(EVENT_ID0);
        BandSync<HardEvent::M_MTE1>();
        row += live;
    }
}

template<bool Split>
__aicore__ inline void RunImpl(GM_ADDR xx, GM_ADDR ww, GM_ADDR bb, GM_ADDR yy,
                               const ConvTranspose2DTilingData& t, uint32_t group,
                               uint32_t batch, uint32_t first, uint32_t rows0, uint32_t rows1) {
    const uint32_t co = t.nTile, ci = t.inChannels, width = t.width;
    const uint32_t groups = t.outChannels / co;
    const uint16_t actualRows = rows0 + (first + rows0 < t.height);
    const uint16_t rows = Split ? rows0 + rows1 + 1 : rows0;
    const uint16_t cells = rows * width, inputCells = (rows + 1) * width;
    const uint32_t inPlane = t.height * width;
    const uint16_t weightCells = 9 * co, panelCells = weightCells + inputCells;
    const uint32_t weightSpace = ci * weightCells, panelSpace = ci * panelCells;
    const uint32_t coBlocks = co / C0, ciBlocks = ci / C0;
    const uint32_t packs = ciBlocks * co;
    LocalMemAllocator<AscendC::Hardware::L1> l1;
    LocalMemAllocator<AscendC::Hardware::L0A> l0a;
    LocalMemAllocator<AscendC::Hardware::L0B> l0b;
    LocalMemAllocator<AscendC::Hardware::L0C> l0c;
    LocalMemAllocator<AscendC::Hardware::BIAS> bt;
    auto identity = l1.Alloc<TPosition::B1, half>(5 * C0 * C0);
    auto projections = identity[C0 * C0];
    auto raw = l1.Alloc<TPosition::A1, half>(panelSpace);
    auto panel = l1.Alloc<TPosition::C1, half>(panelSpace);
    auto packedW = l1.Alloc<TPosition::C1, half>(12 * ci * co);
    auto stage = l1.Alloc<TPosition::C1, half>(4 * co * cells);
    auto bias = l1.Alloc<TPosition::C1, float>(co);
    auto biasTable = bt.Alloc<TPosition::C2, float>(2 * co);
    auto a = l0a.Alloc<TPosition::A2, half>(32768);
    auto b = l0b.Alloc<TPosition::B2, half>(32768);
    auto c = l0c.Alloc<TPosition::CO1, float>(32768);
    GlobalTensor<half> x, w, y, projectionGm;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(xx));
    w.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(ww));
    y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(yy));
    projectionGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(const_cast<__gm__ uint16_t*>(projectionFractals)));
    DataCopy(identity, projectionGm, 5 * C0 * C0);
    if (t.hasBias) {
        GlobalTensor<float> bGm;
        bGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bb));
        DataCopy(bias, bGm[group * co], co);
    }

    if (groups == 1) DataCopy(raw, w, weightSpace);
    else DataCopy(raw, w[group * weightCells], {static_cast<uint16_t>(ci),
                static_cast<uint16_t>(weightCells / C0),
                static_cast<uint16_t>((t.outChannels * 9 - weightCells) / C0), 0});
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
    const uint32_t actualCells = actualRows * width;
    const int64_t xOff = static_cast<int64_t>(batch) * ci * inPlane + first * width;
    DataCopy(raw[weightSpace], x[xOff], {static_cast<uint16_t>(ci),
                static_cast<uint16_t>(actualCells / C0),
                static_cast<uint16_t>((inPlane - actualCells) / C0),
                static_cast<uint16_t>((inputCells - actualCells) / C0)});
    if (actualRows == rows0) {
        InitConstValue(raw[weightSpace + actualCells],
            InitConstValueParams<half>{static_cast<uint16_t>(ci), static_cast<uint16_t>(width / C0),
                static_cast<uint16_t>((inputCells - width) / C0), half(0)});
    }
    if constexpr (Split) {
        const uint32_t start1 = (rows0 + 1) * width;
        const uint32_t actualCells1 = (rows1 + (rows1 < t.height)) * width;
        const int64_t xOff1 = static_cast<int64_t>(batch + 1) * ci * inPlane;
        DataCopy(raw[weightSpace + start1], x[xOff1], {static_cast<uint16_t>(ci),
            static_cast<uint16_t>(actualCells1 / C0),
            static_cast<uint16_t>((inPlane - actualCells1) / C0),
            static_cast<uint16_t>((inputCells - actualCells1) / C0)});
        if (rows1 == t.height) {
            InitConstValue(raw[weightSpace + start1 + actualCells1],
                InitConstValueParams<half>{static_cast<uint16_t>(ci), static_cast<uint16_t>(width / C0),
                static_cast<uint16_t>((inputCells - width) / C0), half(0)});
        }
    }
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
    DirectStrideOne::LoadIdentity(b, identity, ci);
    if (t.hasBias) {
        DataCopy(biasTable, bias, {1, static_cast<uint16_t>(co / C0), 0, 0});
        DataCopy(biasTable[co], bias, {1, static_cast<uint16_t>(co / C0), 0, 0});
    }
    DirectStrideOne::LoadLinearTranspose(a, raw, ci, weightCells);
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
    DirectStrideOne::LoadLinearTranspose(a[weightSpace], raw[weightSpace], ci, inputCells);
    DirectStrideOne::FinishTranspose(panel, a, b, c, ci, panelCells);
    SetFlag<HardEvent::FIX_MTE1>(EVENT_ID0);
    BandSync<HardEvent::M_MTE1>();

    BuildWeightProjection(b, identity);
    WaitFlag<HardEvent::FIX_MTE1>(EVENT_ID0);
    LoadData3DParamsV2<half> ldW{};
    ldW.l1H = co; ldW.l1W = 9; ldW.channelSize = C0;
    ldW.filterW = 9; ldW.strideW = 9;
    ldW.mExtension = co; ldW.kExtension = 9 * C0;
    for (uint32_t cb = 0; cb < ciBlocks; ++cb)
        LoadData(a[cb * co * 9 * C0], panel[cb * panelCells * C0], ldW);
    BandSync<HardEvent::MTE1_M>();
    MmadParams wp{};
    wp.m = packs; wp.n = 12 * C0; wp.k = 9 * C0;
    wp.cmatrixInitVal = true; wp.unitFlag = 3;
    Mmad(c, a, b, wp);
    const FixpipeParamsV220 wFix{12 * C0, static_cast<uint16_t>(packs),
        static_cast<uint16_t>(packs), packs, false, QuantMode_t::F322F16, 0, 1, 0, 0, 3};
    Fixpipe<half, float, CFG_NZ>(packedW, c, wFix);
    SetFlag<HardEvent::FIX_MTE1>(EVENT_ID0);
    BandSync<HardEvent::M_MTE1>();

    for (uint32_t py = 0; py < 2; ++py) {
        const uint32_t cbK = (1 + py) * 2 * C0;
        const uint32_t slots = 2 * cbK / C0;
        const uint16_t cubeN = 2 * co;
        const uint32_t maxK = 32768 / Max(cells, cubeN) / cbK * cbK;
        const uint32_t fullK = (ci / C0) * cbK;
        LoadData3DParamsV2<half> ldX{};
        ldX.l1H = panelCells / width; ldX.l1W = width; ldX.channelSize = ci;
        ldX.filterW = 2; ldX.filterH = 1 + py;
        ldX.padList[1] = 1;
        ldX.mExtension = cells;
        for (uint32_t k = 0; k < fullK; k += maxK) {
            const uint16_t liveK = Min(maxK, fullK - k);
            ldX.kStartPt = k; ldX.kExtension = liveK;
            LoadData(a, panel[weightCells * C0], ldX);
            if (py == 0 && k == 0) WaitFlag<HardEvent::FIX_MTE1>(EVENT_ID0);
            LoadData2DParams ld{};
            ld.repeatTimes = slots;
            ld.srcStride = packs / C0;
            ld.dstGap = coBlocks - 1;
            for (uint32_t j = 0; j < liveK / cbK; ++j) {
                const uint32_t cb = k / cbK + j;
                for (uint32_t g = 0; g < coBlocks; ++g) {
                    LoadData(b[(j * slots * coBlocks + g) * C0 * C0],
                        packedW[(py * 4 * packs + cb * co + g * C0) * C0], ld);
                }
            }
            BandSync<HardEvent::MTE1_M>();
            if (py == 1 && k == 0) WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
            MmadParams mm{};
            mm.m = cells; mm.n = cubeN; mm.k = liveK;
            mm.unitFlag = k + liveK == fullK ? 3 : 2;
            mm.cmatrixInitVal = !k && !t.hasBias;
            mm.cmatrixSource = !k && t.hasBias;
            if (mm.cmatrixSource) Mmad(c, a, b, biasTable, mm);
            else Mmad(c, a, b, mm);
            if (k + liveK < fullK) BandSync<HardEvent::M_MTE1>();
        }

        const FixpipeParamsV220 fix{cubeN, cells, cells, cells, false,
                                    QuantMode_t::F322F16, 0, 1, 0, 0, 3};
        Fixpipe<half, float, CFG_NZ>(stage[py * 2 * co * cells], c, fix);
        if (py == 0) SetFlag<HardEvent::FIX_M>(EVENT_ID0);
        else SetFlag<HardEvent::FIX_MTE1>(EVENT_ID0);
        BandSync<HardEvent::M_MTE1>();
    }

    BuildHorizontalProjection(b, projections, width);
    WaitFlag<HardEvent::FIX_MTE1>(EVENT_ID0);
    EmitRows<Split>(a, b, c, stage, y, t, group, batch, first, rows0, Split ? rows1 : 0, cells);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
}

__aicore__ inline void Run(GM_ADDR xx, GM_ADDR ww, GM_ADDR bb, GM_ADDR yy,
                           const ConvTranspose2DTilingData& t) {
    const uint32_t groups = t.outChannels / t.nTile;
    const uint32_t core = GetBlockIdx(), group = core % groups, lane = core / groups;
    uint32_t batch, first, end, rows1 = 0;
    if (!t.tiles) {
        const uint32_t lanes = t.cubeCores / groups, totalRows = static_cast<uint32_t>(t.batches) * t.height;
        const uint32_t hi = t.mTile | (static_cast<uint32_t>(t.kTile) << 16);
        const uint32_t lo = t.tasks, mid = t.packedPlane;
        const uint32_t off0 = ((lo >> lane) & 1) | (((mid >> lane) & 1) << 1) | (((hi >> lane) & 1) << 2);
        const uint32_t next = lane + 1;
        const uint32_t off1 = ((lo >> next) & 1) | (((mid >> next) & 1) << 1) | (((hi >> next) & 1) << 2);
        const uint32_t gFirst = lane * totalRows / lanes + off0 - 3;
        const uint32_t gEnd = next * totalRows / lanes + off1 - 3;
        batch = gFirst / t.height;
        first = gFirst % t.height;
        end = Min(gEnd - batch * t.height, static_cast<uint32_t>(t.height));
        rows1 = gEnd - batch * t.height - end;
    } else {
        batch = lane / t.tiles;
        const uint32_t band = lane % t.tiles;
        first = band * t.height / t.tiles;
        end = (band + 1) * t.height / t.tiles;
    }
    if (rows1) RunImpl<true>(xx, ww, bb, yy, t, group, batch, first, end - first, rows1);
    else RunImpl<false>(xx, ww, bb, yy, t, group, batch, first, end - first, 0);
}
}
#endif  // CANNJUDGE_PRIVATE_0EA4D6AD6AC4CD803469_H
#ifndef CANNJUDGE_PRIVATE_92F90178B2B0CE4B2879_H
#define CANNJUDGE_PRIVATE_92F90178B2B0CE4B2879_H
namespace DirectStrideTwoFp32 {
using LocalBands::BandSync;
using DirectStrideOne::Min;
using DirectStrideOne::Max;
constexpr uint32_t C0 = 8;
constexpr uint32_t M0 = 16;
constexpr uint32_t FRAC = M0 * C0; // 128 floats = 512B

// 4 FP32 L0B fractals (16_N x 8_K = 128 floats each):
// [0] idTop:    diag(0..7, 0..7) = 1
// [1] idBot:    diag(8..15, 0..7) = 1
// [2] evenProj: (2*k, k) = 1 for k=0..7
// [3] oddProj:  (2*k+1, k) = 1 for k=0..7
alignas(512) static __gm__ const float projectionFractalsF32[4 * FRAC] = {
    // [0] idTop
    1,0,0,0,0,0,0,0,  0,1,0,0,0,0,0,0,  0,0,1,0,0,0,0,0,  0,0,0,1,0,0,0,0,
    0,0,0,0,1,0,0,0,  0,0,0,0,0,1,0,0,  0,0,0,0,0,0,1,0,  0,0,0,0,0,0,0,1,
    0,0,0,0,0,0,0,0,  0,0,0,0,0,0,0,0,  0,0,0,0,0,0,0,0,  0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,  0,0,0,0,0,0,0,0,  0,0,0,0,0,0,0,0,  0,0,0,0,0,0,0,0,
    // [1] idBot
    0,0,0,0,0,0,0,0,  0,0,0,0,0,0,0,0,  0,0,0,0,0,0,0,0,  0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,  0,0,0,0,0,0,0,0,  0,0,0,0,0,0,0,0,  0,0,0,0,0,0,0,0,
    1,0,0,0,0,0,0,0,  0,1,0,0,0,0,0,0,  0,0,1,0,0,0,0,0,  0,0,0,1,0,0,0,0,
    0,0,0,0,1,0,0,0,  0,0,0,0,0,1,0,0,  0,0,0,0,0,0,1,0,  0,0,0,0,0,0,0,1,
    // [2] evenProj
    1,0,0,0,0,0,0,0,  0,0,0,0,0,0,0,0,  0,1,0,0,0,0,0,0,  0,0,0,0,0,0,0,0,
    0,0,1,0,0,0,0,0,  0,0,0,0,0,0,0,0,  0,0,0,1,0,0,0,0,  0,0,0,0,0,0,0,0,
    0,0,0,0,1,0,0,0,  0,0,0,0,0,0,0,0,  0,0,0,0,0,1,0,0,  0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,1,0,  0,0,0,0,0,0,0,0,  0,0,0,0,0,0,0,1,  0,0,0,0,0,0,0,0,
    // [3] oddProj
    0,0,0,0,0,0,0,0,  1,0,0,0,0,0,0,0,  0,0,0,0,0,0,0,0,  0,1,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,  0,0,1,0,0,0,0,0,  0,0,0,0,0,0,0,0,  0,0,0,1,0,0,0,0,
    0,0,0,0,0,0,0,0,  0,0,0,0,1,0,0,0,  0,0,0,0,0,0,0,0,  0,0,0,0,0,1,0,0,
    0,0,0,0,0,0,0,0,  0,0,0,0,0,0,1,0,  0,0,0,0,0,0,0,0,  0,0,0,0,0,0,0,1,
};

__aicore__ inline void LoadIdentityF32(const LocalTensor<float>& b,
                                       const LocalTensor<float>& id, uint16_t ci) {
    const uint16_t nBlocks = ci / M0;
    const uint16_t kBlocks = ci / C0;
    if (nBlocks > 1) {
        InitConstValue(b, InitConstValueParams<float>{1, static_cast<uint16_t>(kBlocks * nBlocks), 0, 0.0f});
        PipeBarrier<PIPE_MTE1>();
    }
    LoadData2DParams ld{};
    ld.repeatTimes = 1;
    for (uint16_t nb = 0; nb < nBlocks; ++nb) {
        LoadData(b[((2 * nb) * nBlocks + nb) * FRAC], id[0], ld);
        LoadData(b[((2 * nb + 1) * nBlocks + nb) * FRAC], id[FRAC], ld);
    }
}

__aicore__ inline void LoadLinearTransposeF32(const LocalTensor<float>& a,
                                              const LocalTensor<float>& raw,
                                              uint16_t ci, uint16_t cells) {
    LoadData3DParamsV2<float> load{};
    load.l1H = ci;
    load.l1W = cells / C0;
    load.channelSize = C0;
    load.filterW = load.strideW = load.l1W;
    load.mExtension = ci;
    load.kExtension = cells;
    load.enTranspose = true;
    LoadData(a, raw, load);
}

__aicore__ inline void BuildWeightProjectionF32(const LocalTensor<float>& b,
                                                const LocalTensor<float>& id) {
    constexpr uint16_t nBlocks = 6; // 12 slots * 8 / 16
    InitConstValue(b, InitConstValueParams<float>{1, static_cast<uint16_t>(9 * nBlocks), 0, 0.0f});
    PipeBarrier<PIPE_MTE1>();
    LoadData2DParams ld{};
    ld.repeatTimes = 1;
    const uint8_t tapSlot[9] = {11, 8, 9, 3, 0, 1, 7, 4, 5};
    for (uint32_t tap = 0; tap < 9; ++tap) {
        const uint32_t slot = tapSlot[tap];
        LoadData(b[(tap * nBlocks + (slot >> 1)) * FRAC], id[(slot & 1) * FRAC], ld);
    }
}

__aicore__ inline void BuildHorizontalProjectionF32(const LocalTensor<float>& b,
                                                    const LocalTensor<float>& proj,
                                                    uint32_t width) {
    const uint32_t wBlocks8 = width / C0;
    const uint32_t kBlocks8 = 4 * wBlocks8;
    const uint32_t nBlocks16 = 2 * wBlocks8;
    InitConstValue(b, InitConstValueParams<float>{1, static_cast<uint16_t>(kBlocks8 * nBlocks16), 0, 0.0f});
    PipeBarrier<PIPE_MTE1>();
    LoadData2DParams ld{};
    ld.repeatTimes = wBlocks8;
    ld.dstGap = nBlocks16;
    for (uint32_t py = 0; py < 2; ++py) {
        for (uint32_t px = 0; px < 2; ++px) {
            const uint32_t kb = (2 * py + px) * wBlocks8;
            const uint32_t nb = py * wBlocks8;
            LoadData(b[(kb * nBlocks16 + nb) * FRAC], proj[px * FRAC], ld);
        }
    }
}

template<bool Flat>
__aicore__ inline void EmitRowsF32(const LocalTensor<float>& a, const LocalTensor<float>& b,
        const LocalTensor<float>& c, const LocalTensor<float>& stage, const GlobalTensor<float>& y,
        const ConvTranspose2DTilingData& t, uint32_t group, uint32_t batch, uint32_t first,
        uint32_t rows0, uint32_t rows1, uint16_t rows, uint16_t cells) {
    const uint32_t co = t.nTile, width = t.width, coBlocks16 = co / M0;
    const uint32_t outPlane = t.oh * t.ow;
    const uint16_t n = 4 * width;
    // L0A holds 16384 floats (m * n <= 16384), L0C holds 32768 floats (m * n <= 32768).
    const uint32_t rowTile = 16384 / (co * n);
    LoadData3DParamsV2<float> ld{};
    ld.l1H = rows;
    ld.l1W = width;
    ld.channelSize = co;
    ld.filterW = 1;
    ld.filterH = 1;
    ld.strideW = 1;
    ld.strideH = 1;
    ld.mExtension = width;
    ld.kExtension = M0;
    ld.enTranspose = true;
    for (uint32_t row = 0; row < rows0 + rows1;) {
        const bool second = Flat && row >= rows0;
        const uint32_t stageRow = row + second;
        const uint32_t outRow = second ? row - rows0 : first + row;
        const uint16_t live = Min(rowTile, (second ? rows0 + rows1 : rows0) - row);
        for (uint32_t r = 0; r < live; ++r) {
            ld.mStartPt = (stageRow + r) * width;
            for (uint32_t cb16 = 0; cb16 < coBlocks16; ++cb16) {
                ld.kStartPt = cb16 * M0;
                const uint32_t mBlock = r * coBlocks16 + cb16;
                for (uint32_t phase = 0; phase < 4; ++phase) {
                    const uint32_t dstOff = (mBlock * 4 + phase) * M0 * width;
                    if (r == 0 && cb16 == 0 && phase == 0) {
                        LoadData(a[dstOff], stage[phase * co * cells], ld);
                    } else {
                        LoadData<float, kReuseLoad3dParams>(a[dstOff], stage[phase * co * cells], ld);
                    }
                }
            }
        }
        BandSync<HardEvent::MTE1_M>();
        if (row) WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        const uint16_t m = live * co;
        MmadParams mm{};
        mm.m = m; mm.n = n; mm.k = n;
        mm.cmatrixInitVal = true; mm.unitFlag = 3;
        Mmad(c, a, b, mm);
        const FixpipeParamsV220 outFix{n, static_cast<uint16_t>(co), m, outPlane, false,
            QuantMode_t::NoQuant, 0, live, static_cast<uint16_t>(co / M0), n, 3};
        Fixpipe<float, float, CFG_ROW_MAJOR>(y[(static_cast<int64_t>(batch + second) * t.outChannels +
                                    group * co) * outPlane + outRow * n], c, outFix);
        SetFlag<HardEvent::FIX_M>(EVENT_ID0);
        BandSync<HardEvent::M_MTE1>();
        row += live;
    }
}

__aicore__ inline void BuildRowProjectionF32(const LocalTensor<float>& b,
                                                    const LocalTensor<float>& proj,
                                                    uint32_t width) {
    const uint32_t wBlocks = width / C0;
    const uint32_t kBlocks = 2 * wBlocks;
    InitConstValue(b, InitConstValueParams<float>{1, static_cast<uint16_t>(kBlocks * wBlocks), 0, 0.0f});
    PipeBarrier<PIPE_MTE1>();
    LoadData2DParams ld{};
    ld.repeatTimes = wBlocks;
    ld.dstGap = wBlocks;
    LoadData(b, proj, ld);
    LoadData(b[wBlocks * wBlocks * FRAC], proj[FRAC], ld);
}

template<uint32_t Py, bool CrossBatch>
__aicore__ inline void EmitDiagonalPhaseF32(const LocalTensor<float>& a, const LocalTensor<float>& b,
        const LocalTensor<float>& c, const LocalTensor<float>& stage, const GlobalTensor<float>& y,
        const ConvTranspose2DTilingData& t, uint32_t group, uint32_t batch, uint32_t first,
        uint32_t rows0, uint32_t rows1, uint16_t rows, uint16_t cells) {
    const uint32_t co = t.nTile, width = t.width, coBlocks = co / M0;
    const uint32_t outPlane = t.oh * t.ow;
    const uint16_t nCols = 2 * width;
    const uint32_t rowTile = 8192 / (co * nCols);
    constexpr auto ev = Py == 0 ? EVENT_ID2 : EVENT_ID3;
    const auto aa = a[Py * 8192];
    const auto cc = c[Py * 16384];
    LoadData3DParamsV2<float> ld{};
    ld.l1H = rows;
    ld.l1W = width;
    ld.channelSize = co;
    ld.filterW = ld.filterH = ld.strideW = ld.strideH = 1;
    ld.mExtension = width;
    ld.kExtension = M0;
    ld.enTranspose = true;
    for (uint32_t row = 0; row < rows0 + rows1;) {
        const bool second = CrossBatch && row >= rows0;
        const uint32_t stageRow = row + second;
        const uint32_t outRow = second ? row - rows0 : first + row;
        const uint16_t live = Min(rowTile, (second ? rows0 + rows1 : rows0) - row);
        for (uint32_t r = 0; r < live; ++r) {
            ld.mStartPt = (stageRow + r) * width;
            for (uint32_t cb = 0; cb < coBlocks; ++cb) {
                ld.kStartPt = cb * M0;
                const uint32_t d = (r * coBlocks + cb) * 2 * M0 * width;
                if (!r && !cb) LoadData(aa[d], stage[2 * Py * co * cells], ld);
                else LoadData<float, kReuseLoad3dParams>(aa[d], stage[2 * Py * co * cells], ld);
                LoadData<float, kReuseLoad3dParams>(aa[d + M0 * width], stage[(2 * Py + 1) * co * cells], ld);
            }
        }
        BandSync<HardEvent::MTE1_M>();
        if (row) WaitFlag<HardEvent::FIX_M>(ev);
        // Last odd convolution Fixpipe can overlap even rows in the other L0C half.
        if constexpr (Py == 0) {
            if (!row && cells * (2 * co) > 16384) WaitFlag<HardEvent::FIX_M>(EVENT_ID4);
        }
        const uint16_t m = live * co;
        MmadParams mm{};
        mm.m = m; mm.n = nCols; mm.k = nCols;
        mm.cmatrixInitVal = true; mm.unitFlag = 3;
        Mmad(cc, aa, b, mm);
        const int64_t base = (static_cast<int64_t>(batch + second) * t.outChannels + group * co) *
            outPlane + (2 * outRow + Py) * nCols;
        const FixpipeParamsV220 outFix{nCols, static_cast<uint16_t>(co), m, outPlane, false,
            QuantMode_t::NoQuant, 0, live, static_cast<uint16_t>(co / M0),
            static_cast<uint16_t>(2 * nCols), 3};
        Fixpipe<float, float, CFG_ROW_MAJOR>(y[base], cc, outFix);
        SetFlag<HardEvent::FIX_M>(ev);
        BandSync<HardEvent::M_MTE1>();
        row += live;
    }
}

template<bool Diagonal>
__aicore__ inline void RunImpl(GM_ADDR xx, GM_ADDR ww, GM_ADDR bb, GM_ADDR yy, GM_ADDR wk,
                               const ConvTranspose2DTilingData& t, uint32_t core, uint32_t group,
                               uint32_t batch, uint32_t first, uint32_t rows0, uint32_t rows1) {
    SetHF32Mode(false);
    const uint32_t co = t.nTile, ci = t.inChannels, width = t.width;
    const uint32_t groups = t.outChannels / co;
    const uint16_t actualRows = rows0 + (first + rows0 < t.height);
    const bool bridge = rows1 != 0;
    const uint16_t rows = rows0 + rows1 + bridge;
    const uint16_t cells = rows * width, inputCells = (rows + 1) * width;
    const uint32_t inPlane = t.height * width;
    const uint16_t weightCells = 9 * co, panelCells = weightCells + inputCells;
    const uint32_t weightSpace = ci * weightCells, panelSpace = ci * panelCells;
    const uint32_t coBlocks16 = co / M0, ciBlocks8 = ci / C0;
    const uint32_t packs = ciBlocks8 * co;
    const uint32_t maxPanelSpace = ci * (weightCells + (t.rowTile + 2) * width);
    const uint32_t maxStageSpace = 4 * co * (t.rowTile + 1) * width;
    const uint32_t packedWSpace = 12 * ci * co;
    const uint32_t wsStride = ((Max(maxPanelSpace, Max(packedWSpace, maxStageSpace)) + 255) / 256) * 256;

    LocalMemAllocator<AscendC::Hardware::L1> l1;
    LocalMemAllocator<AscendC::Hardware::L0A> l0a;
    LocalMemAllocator<AscendC::Hardware::L0B> l0b;
    LocalMemAllocator<AscendC::Hardware::L0C> l0c;
    LocalMemAllocator<AscendC::Hardware::BIAS> bt;
    auto identity = l1.Alloc<TPosition::B1, float>(4 * FRAC);
    auto projections = identity[2 * FRAC];
    auto raw = l1.Alloc<TPosition::A1, float>(panelSpace);
    auto panel = l1.Alloc<TPosition::C1, float>(panelSpace);
    auto packedW = l1.Alloc<TPosition::C1, float>(packedWSpace);
    auto stage = l1.Alloc<TPosition::C1, float>(4 * co * cells);
    auto bias = l1.Alloc<TPosition::C1, float>(co);
    auto biasTable = bt.Alloc<TPosition::C2, float>(2 * co);
    auto a = l0a.Alloc<TPosition::A2, float>(16384);
    auto b = l0b.Alloc<TPosition::B2, float>(16384);
    auto c = l0c.Alloc<TPosition::CO1, float>(32768);

    GlobalTensor<float> x, w, y, projectionGm, wsCore;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(xx));
    w.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ww));
    y.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(yy));
    projectionGm.SetGlobalBuffer(const_cast<__gm__ float*>(projectionFractalsF32));
    wsCore.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(GetUserWorkspace(wk)) +
                           static_cast<int64_t>(core) * wsStride);

    DataCopy(identity, projectionGm, 4 * FRAC);
    if (t.hasBias) {
        GlobalTensor<float> bGm;
        bGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bb));
        DataCopy(bias, bGm[group * co], co);
    }

    if (groups == 1) DataCopy(raw, w, weightSpace);
    else DataCopy(raw, w[group * weightCells], {static_cast<uint16_t>(ci),
                static_cast<uint16_t>(weightCells / C0),
                static_cast<uint16_t>((t.outChannels * 9 - weightCells) / C0), 0});
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);

    const uint32_t actualCells = actualRows * width;
    const int64_t xOff = static_cast<int64_t>(batch) * ci * inPlane + first * width;
    DataCopy(raw[weightSpace], x[xOff], {static_cast<uint16_t>(ci),
                static_cast<uint16_t>(actualCells / C0),
                static_cast<uint16_t>((inPlane - actualCells) / C0),
                static_cast<uint16_t>((inputCells - actualCells) / C0)});
    if (actualRows == rows0) {
        InitConstValue(raw[weightSpace + actualCells],
            InitConstValueParams<float>{static_cast<uint16_t>(ci), static_cast<uint16_t>(width / C0),
                static_cast<uint16_t>((inputCells - width) / C0), 0.0f});
    }
    if (bridge) {
        const uint32_t start1 = (rows0 + 1) * width;
        const uint32_t actualCells1 = (rows1 + (rows1 < t.height)) * width;
        const int64_t xOff1 = static_cast<int64_t>(batch + 1) * ci * inPlane;
        DataCopy(raw[weightSpace + start1], x[xOff1], {static_cast<uint16_t>(ci),
            static_cast<uint16_t>(actualCells1 / C0),
            static_cast<uint16_t>((inPlane - actualCells1) / C0),
            static_cast<uint16_t>((inputCells - actualCells1) / C0)});
        if (rows1 == t.height) {
            InitConstValue(raw[weightSpace + start1 + actualCells1],
                InitConstValueParams<float>{static_cast<uint16_t>(ci), static_cast<uint16_t>(width / C0),
                static_cast<uint16_t>((inputCells - width) / C0), 0.0f});
        }
    }
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);

    LoadIdentityF32(b, identity, ci);
    if (t.hasBias) {
        DataCopy(biasTable, bias, {1, static_cast<uint16_t>(co / M0), 0, 0});
        DataCopy(biasTable[co], bias, {1, static_cast<uint16_t>(co / M0), 0, 0});
    }
    LoadLinearTransposeF32(a, raw, ci, weightCells);
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
    LoadLinearTransposeF32(a[weightSpace], raw[weightSpace], ci, inputCells);
    BandSync<HardEvent::MTE1_M>();
    MmadParams trMm{};
    trMm.m = panelCells;
    trMm.n = ci;
    trMm.k = ci;
    trMm.unitFlag = 3;
    trMm.cmatrixInitVal = true;
    Mmad(c, a, b, trMm);
    const FixpipeParamsV220 trFix{static_cast<uint16_t>(ci), panelCells, panelCells, panelCells,
        false, QuantMode_t::NoQuant, 0, 1, 0, 0, 3, true};
    Fixpipe<float, float, CFG_NZ>(wsCore, c, trFix);
    SetFlag<HardEvent::FIX_MTE2>(EVENT_ID0);
    BandSync<HardEvent::M_MTE1>();

    BuildWeightProjectionF32(b, identity);
    WaitFlag<HardEvent::FIX_MTE2>(EVENT_ID0);
    DataCopy(panel, wsCore, panelSpace);
    BandSync<HardEvent::MTE2_MTE1>();

    LoadData3DParamsV2<float> ldW{};
    ldW.l1H = co; ldW.l1W = 9; ldW.channelSize = C0;
    ldW.filterW = 9; ldW.strideW = 9;
    ldW.mExtension = co; ldW.kExtension = 9 * C0;
    for (uint32_t cb = 0; cb < ciBlocks8; ++cb) {
        if (cb == 0) LoadData(a[cb * co * 9 * C0], panel[cb * panelCells * C0], ldW);
        else LoadData<float, kReuseLoad3dParams>(a[cb * co * 9 * C0], panel[cb * panelCells * C0], ldW);
    }
    BandSync<HardEvent::MTE1_M>();
    MmadParams wp{};
    wp.m = packs; wp.n = 12 * C0; wp.k = 9 * C0;
    wp.cmatrixInitVal = true; wp.unitFlag = 3;
    Mmad(c, a, b, wp);
    const FixpipeParamsV220 wFix{12 * C0, static_cast<uint16_t>(packs),
        static_cast<uint16_t>(packs), packs, false, QuantMode_t::NoQuant, 0, 1, 0, 0, 3, true};
    Fixpipe<float, float, CFG_NZ>(wsCore, c, wFix);
    SetFlag<HardEvent::FIX_MTE2>(EVENT_ID0);
    BandSync<HardEvent::M_MTE1>();

    WaitFlag<HardEvent::FIX_MTE2>(EVENT_ID0);
    DataCopy(packedW, wsCore, packedWSpace);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

    for (uint32_t py = 0; py < 2; ++py) {
        const bool oddSeparate = Diagonal && py == 1 && cells * (2 * co) <= 16384;
        const auto convAcc = c[oddSeparate ? 16384 : 0];
        const uint32_t cbK = (1 + py) * 2 * C0;
        const uint32_t slots = 2 * cbK / C0;
        const uint16_t cubeN = 2 * co;
        const uint32_t maxK = 16384 / Max(cells, cubeN) / cbK * cbK;
        const uint32_t fullK = ciBlocks8 * cbK;
        LoadData3DParamsV2<float> ldX{};
        ldX.l1H = panelCells / width; ldX.l1W = width; ldX.channelSize = ci;
        ldX.filterW = 2; ldX.filterH = 1 + py;
        ldX.padList[1] = 1;
        ldX.mExtension = cells;
        for (uint32_t k = 0; k < fullK; k += maxK) {
            const uint16_t liveK = Min(maxK, fullK - k);
            ldX.kStartPt = k; ldX.kExtension = liveK;
            if (k == 0) LoadData(a, panel[weightCells * C0], ldX);
            else LoadData<float, kReuseLoad3dParams>(a, panel[weightCells * C0], ldX);
            if (py == 0 && k == 0) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            LoadData2DParams ld{};
            ld.repeatTimes = slots;
            ld.srcStride = packs / M0;
            ld.dstGap = coBlocks16 - 1;
            for (uint32_t j = 0; j < liveK / cbK; ++j) {
                const uint32_t cb = k / cbK + j;
                for (uint32_t g = 0; g < coBlocks16; ++g) {
                    LoadData(b[(j * slots * coBlocks16 + g) * FRAC],
                        packedW[(py * 4 * packs + cb * co + g * M0) * C0], ld);
                }
            }
            BandSync<HardEvent::MTE1_M>();
            if (py == 1 && k == 0) {
                WaitFlag<HardEvent::FIX_MTE2>(EVENT_ID1);
                DataCopy(stage, wsCore, 2 * co * cells);
                if constexpr (Diagonal) SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
                WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
            }
            if ((cells / M0) * (cubeN / M0) < 10 && k > 0) PipeBarrier<PIPE_M>();
            MmadParams mm{};
            mm.m = cells; mm.n = cubeN; mm.k = liveK;
            mm.unitFlag = k + liveK == fullK ? 3 : 2;
            mm.cmatrixInitVal = !k && !t.hasBias;
            mm.cmatrixSource = !k && t.hasBias;
            if (mm.cmatrixSource) Mmad(convAcc, a, b, biasTable, mm);
            else Mmad(convAcc, a, b, mm);
            if (k + liveK < fullK) BandSync<HardEvent::M_MTE1>();
        }

        const FixpipeParamsV220 fix{cubeN, cells, cells, cells, false,
                                    QuantMode_t::NoQuant, 0, 1, 0, 0, 3, true};
        Fixpipe<float, float, CFG_NZ>(wsCore[py * 2 * co * cells], convAcc, fix);
        if (py == 0) {
            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
            SetFlag<HardEvent::FIX_MTE2>(EVENT_ID1);
        } else {
            SetFlag<HardEvent::FIX_MTE2>(EVENT_ID0);
            if constexpr (Diagonal) {
                if (!oddSeparate) SetFlag<HardEvent::FIX_M>(EVENT_ID4);
            }
        }
        BandSync<HardEvent::M_MTE1>();
    }

    if constexpr (Diagonal) {
        // Start the odd GM readback and leave MTE1/M free to emit ready even rows.
        WaitFlag<HardEvent::FIX_MTE2>(EVENT_ID0);
        DataCopy(stage[2 * co * cells], wsCore[2 * co * cells], 2 * co * cells);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
        BuildRowProjectionF32(b, projections, width);
        // Only the even-stage DMA needs to finish before the first emit.
        // The odd-stage DMA stays in flight until the odd phase starts.
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
        // Compile the output address calculation without a batch transition
        // for bands that stay inside one batch. The producer remains shared.
        if (bridge) {
            EmitDiagonalPhaseF32<0, true>(a, b, c, stage, y, t, group, batch, first,
                rows0, rows1, rows, cells);
        } else {
            EmitDiagonalPhaseF32<0, false>(a, b, c, stage, y, t, group, batch, first,
                rows0, 0, rows, cells);
        }
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
        // Compile the output address calculation without a batch transition
        // for bands that stay inside one batch. The producer remains shared.
        if (bridge) {
            EmitDiagonalPhaseF32<1, true>(a, b, c, stage, y, t, group, batch, first,
                rows0, rows1, rows, cells);
        } else {
            EmitDiagonalPhaseF32<1, false>(a, b, c, stage, y, t, group, batch, first,
                rows0, 0, rows, cells);
        }
        WaitFlag<HardEvent::FIX_M>(EVENT_ID2);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID3);
    } else {
        BuildHorizontalProjectionF32(b, projections, width);
        WaitFlag<HardEvent::FIX_MTE2>(EVENT_ID0);
        DataCopy(stage[2 * co * cells], wsCore[2 * co * cells], 2 * co * cells);
        BandSync<HardEvent::MTE2_MTE1>();
        EmitRowsF32<true>(a, b, c, stage, y, t, group, batch, first, rows0, rows1, rows, cells);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
    }
}

template<bool Diagonal = false>
__aicore__ inline void Run(GM_ADDR xx, GM_ADDR ww, GM_ADDR bb, GM_ADDR yy, GM_ADDR wk,
                           const ConvTranspose2DTilingData& t) {
    const uint32_t groups = t.outChannels / t.nTile;
    const uint32_t core = GetBlockIdx(), group = core % groups, lane = core / groups;
    uint32_t batch, first, end, rows1 = 0;
    if (!t.tiles) {
        const uint32_t lanes = t.cubeCores / groups, totalRows = static_cast<uint32_t>(t.batches) * t.height;
        const uint32_t hi = t.mTile | (static_cast<uint32_t>(t.kTile) << 16);
        const uint32_t lo = t.tasks, mid = t.packedPlane;
        const uint32_t off0 = ((lo >> lane) & 1) | (((mid >> lane) & 1) << 1) | (((hi >> lane) & 1) << 2);
        const uint32_t next = lane + 1;
        const uint32_t off1 = ((lo >> next) & 1) | (((mid >> next) & 1) << 1) | (((hi >> next) & 1) << 2);
        const uint32_t gFirst = lane * totalRows / lanes + off0 - 3;
        const uint32_t gEnd = next * totalRows / lanes + off1 - 3;
        batch = gFirst / t.height;
        first = gFirst % t.height;
        end = Min(gEnd - batch * t.height, static_cast<uint32_t>(t.height));
        rows1 = gEnd - batch * t.height - end;
    } else {
        batch = lane / t.tiles;
        const uint32_t band = lane % t.tiles;
        first = band * t.height / t.tiles;
        end = (band + 1) * t.height / t.tiles;
    }
    // Both ordinary and cross-batch windows use the same generated Cube
    // pipeline. A halo row is loaded only when the window crosses a batch.
    RunImpl<Diagonal>(xx, ww, bb, yy, wk, t, core, group, batch, first, end - first, rows1);
}
}
#endif  // CANNJUDGE_PRIVATE_92F90178B2B0CE4B2879_H
#ifndef CANNJUDGE_PRIVATE_91C8E6C353552E8DB7EA_H
#define CANNJUDGE_PRIVATE_91C8E6C353552E8DB7EA_H
namespace LocalStrideOne {
using LocalBands::BandSync;

struct Window {
    uint32_t batch, row0, rows, inRow, inRows, bottom;
};

class Plan {
protected:
    static constexpr uint32_t C0 = 16;
    ConvTranspose2DPlan t;
    GlobalTensor<half> xp, wp, yp, x, w, y;
    uint32_t xSlot, ySlot, lanes, channel;
    bool shared;

    __aicore__ inline void Bind(GM_ADDR wk, const ConvTranspose2DPlan& td, uint32_t core) {
        t = td;
        const uint32_t channelTiles = t.outChannels / t.nTile;
        shared = channelTiles > 1;
        lanes = t.cubeCores / channelTiles;
        channel = core / lanes * t.nTile;
        const auto base = reinterpret_cast<__gm__ half*>(GetUserWorkspace(wk));
        xSlot = (t.rowTile + 2 * t.dilation) * t.width * t.inChannels;
        ySlot = t.mTile * t.nTile;
        const int64_t weight = t.inChannels * t.nTile * 9;
        const int64_t xAll = shared ? t.batches * t.inChannels * t.height * t.width :
                                     2 * static_cast<int64_t>(t.cubeCores) * xSlot;
        const uint32_t weightTiles = shared ? channelTiles : t.cubeCores;
        xp.SetGlobalBuffer(base + (shared ? 0 : 2 * static_cast<int64_t>(core) * xSlot));
        wp.SetGlobalBuffer(base + xAll + (shared ? core / lanes : core) * weight);
        yp.SetGlobalBuffer(base + xAll + weightTiles * weight + 2 * static_cast<int64_t>(core) * ySlot);
    }

    __aicore__ inline Window Describe(uint32_t task) const {
        const uint32_t band = task % t.tiles;
        const int32_t first = band * t.oh / t.tiles;
        const int32_t last = (band + 1) * t.oh / t.tiles;
        const int32_t lo = first + t.pad - 2 * t.dilation;
        const int32_t hi = last + t.pad;
        const uint32_t y0 = lo < 0 ? 0 : lo;
        const uint32_t y1 = hi < t.height ? hi : t.height;
        const uint32_t mPad = ((last - first) * t.ow + 15) / 16 * 16;
        const uint32_t extra = (mPad - 1) / t.ow + 1 - (last - first);
        return {static_cast<uint32_t>(task / t.tiles), static_cast<uint32_t>(first),
                static_cast<uint32_t>(last - first), y0, y1 - y0, static_cast<uint32_t>(hi - y1 + extra)};
    }

    __aicore__ inline uint32_t ResidentTask(uint32_t task, uint32_t iter) const {
        return t.chunkSpan > 1 ? (task % lanes) * t.chunkSpan + iter : task;
    }
};

template<bool Resident = false>
class Vector : private Plan {
    TPipe pipe;
    TBuf<TPosition::VECCALC> scratch;

    __aicore__ inline void PackWeights(uint32_t lane) {
        constexpr uint32_t taps = 9;
        const uint32_t ciBlocks = t.inChannels / C0;
        if (shared && lane >= ciBlocks) return;
        const uint32_t cols = t.nTile * taps, group = cols * C0;
        const uint32_t count = shared ? (ciBlocks - lane + lanes - 1) / lanes : ciBlocks;
        const uint32_t elems = count * group;
        auto raw = scratch.GetWithOffset<half>(elems, 0);
        auto packed = scratch.GetWithOffset<half>(elems, 2 * elems);
        auto nc = scratch.GetWithOffset<half>(group, 4 * elems);
        const uint32_t rangeLen = Resident ? t.nTile : C0;
        auto index = scratch.GetWithOffset<int32_t>(cols + rangeLen, (2 * elems + group) * 2);
        auto range = index[cols];
        if (!shared) {
            DataCopy(raw, w, elems);
        } else {
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t c = lane + i * lanes;
                DataCopy(raw[i * group], w[(c * C0 * t.outChannels + channel) * taps],
                    {C0, static_cast<uint16_t>(cols / C0),
                     static_cast<uint16_t>((t.outChannels * taps - cols) / C0), 0});
            }
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        CreateVecIndex(range, int32_t{0}, rangeLen);
        PipeBarrier<PIPE_V>();
        Muls(range, range, int32_t{9 * 32}, rangeLen);
        PipeBarrier<PIPE_V>();
        for (uint32_t tap = 0; tap < taps; ++tap) {
            for (uint32_t c = 0; c < t.nTile; c += rangeLen) {
                Adds(index[tap * t.nTile + c], range,
                    static_cast<int32_t>((c * 9 + 8 - tap) * 32), rangeLen);
            }
        }
        uint64_t a[16], b[16];
        const uint64_t from = reinterpret_cast<uint64_t>(raw.GetPhyAddr());
        const uint64_t to = reinterpret_cast<uint64_t>(nc.GetPhyAddr());
        const uint8_t reps = cols / 16;
        for (uint32_t i = 0; i < 16; ++i) {
            a[i] = from + i * cols * 2;
            b[i] = to + i * 32;
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for (uint32_t c = 0; c < count; ++c) {
            TransDataTo5HD<half>(b, a, {false, false, reps, 16, 1});
            PipeBarrier<PIPE_V>();
            Gatherb(packed[c * group].ReinterpretCast<uint16_t>(), nc.ReinterpretCast<uint16_t>(),
                index.ReinterpretCast<uint32_t>(), static_cast<uint8_t>(cols / 8), {1, 8});
            PipeBarrier<PIPE_V>();
            for (uint32_t i = 0; i < 16; ++i) a[i] += group * 2;
        }
        BandSync<HardEvent::V_MTE3>();
        if (!shared) DataCopy(wp, packed, elems);
        else {
            DataCopy(wp[lane * group], packed, {static_cast<uint16_t>(count),
                static_cast<uint16_t>(group / C0), 0, static_cast<uint16_t>((lanes - 1) * group / C0)});
        }
    }

    __aicore__ inline void PackSharedInput(uint32_t core) {
        const uint32_t plane = t.height * t.width;
        const uint32_t pitch = (plane + 15) / 16 * 16;
        const uint32_t groups = t.batches * t.inChannels / C0;
        const auto raw = scratch.GetWithOffset<half>(pitch * C0, 0);
        const auto packed = scratch.GetWithOffset<half>(pitch * C0, pitch * 32);
        const uint64_t readAt = reinterpret_cast<uint64_t>(raw.GetPhyAddr());
        const uint64_t packAt = reinterpret_cast<uint64_t>(packed.GetPhyAddr());
        uint64_t from[16], to[16];
        for (uint32_t lane = 0; lane < C0; ++lane) {
            from[lane] = readAt + lane * pitch * sizeof(half);
            to[lane] = packAt + lane * 32;
        }
        const uint8_t repeat = pitch / 16;
        for (uint32_t g = core; g < groups; g += t.cubeCores) {
            DataCopyPad(raw, x[g * plane * C0], {C0, plane * 2, 0, 0, 0}, {false, 0, 0, 0});
            BandSync<HardEvent::MTE2_V>();
            TransDataTo5HD<half>(to, from, {false, false, repeat,
                static_cast<uint16_t>(repeat > 1 ? 16 : 0), static_cast<uint16_t>(repeat > 1 ? 1 : 0)});
            BandSync<HardEvent::V_MTE3>();
            DataCopy(xp[g * plane * C0], packed, plane * C0);
            BandSync<HardEvent::MTE3_V>();
            BandSync<HardEvent::V_MTE2>();
        }
    }

    __aicore__ inline void PackSharedInputHalf(uint32_t task) {
        const uint32_t groups = t.batches * t.inChannels / C0;
        if (task >= 2 * groups) return;
        const uint32_t group = task / 2;
        const uint32_t plane = t.height * t.width;
        const uint32_t split = DirectStrideOne::Align((plane + 1) / 2);
        const uint32_t first = (task & 1) ? split : 0;
        const uint32_t cells = first ? plane - split : split;
        const uint32_t pitch = DirectStrideOne::Align(cells);
        const auto raw = scratch.GetWithOffset<half>(pitch * C0, 0);
        const auto packed = scratch.GetWithOffset<half>(pitch * C0, pitch * 32);
        DataCopyPad(raw, x[group * plane * C0 + first],
            {C0, cells * 2, (plane - cells) * 2, 0, 0}, {false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        const uint64_t readAt = reinterpret_cast<uint64_t>(raw.GetPhyAddr());
        const uint64_t packAt = reinterpret_cast<uint64_t>(packed.GetPhyAddr());
        uint64_t from[16], to[16];
        for (uint32_t lane = 0; lane < C0; ++lane) {
            from[lane] = readAt + lane * pitch * sizeof(half);
            to[lane] = packAt + lane * 32;
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        const uint8_t repeat = pitch / C0;
        TransDataTo5HD<half>(to, from, {false, false, repeat,
            static_cast<uint16_t>(repeat > 1 ? 16 : 0), static_cast<uint16_t>(repeat > 1 ? 1 : 0)});
        BandSync<HardEvent::V_MTE3>();
        DataCopy(xp[(group * plane + first) * C0], packed, cells * C0);
    }

    __aicore__ inline void PackInput(const Window& win, uint32_t slot, uint32_t offset) {
        const uint32_t plane = t.height * t.width;
        const uint32_t spatial = win.inRows * t.width;
        const uint32_t pitch = (spatial + 15) / 16 * 16;
        const uint32_t total = pitch * t.inChannels;
        const auto raw = scratch.GetWithOffset<half>(total, offset);
        const auto packed = scratch.GetWithOffset<half>(total, offset + total * sizeof(half));
        const auto input = x[static_cast<int64_t>(win.batch) * t.inChannels * plane + win.inRow * t.width];
        if (!(plane % C0) && !(spatial % C0) && !(win.inRow * t.width % C0)) {
            DataCopy(raw, input, {static_cast<uint16_t>(t.inChannels), static_cast<uint16_t>(spatial / C0),
                static_cast<uint16_t>((plane - spatial) / C0), 0});
        } else {
            DataCopyPad(raw, input, {static_cast<uint16_t>(t.inChannels), static_cast<uint32_t>(spatial * sizeof(half)),
                static_cast<uint32_t>((plane - spatial) * sizeof(half)), 0, 0}, {false, 0, 0, 0});
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        uint64_t src[16], dst[16];
        const uint64_t readAt = reinterpret_cast<uint64_t>(raw.GetPhyAddr());
        const uint64_t packAt = reinterpret_cast<uint64_t>(packed.GetPhyAddr());
        for (uint32_t lane = 0; lane < 16; ++lane) {
            src[lane] = readAt + lane * pitch * sizeof(half);
            dst[lane] = packAt + lane * 32;
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        const uint8_t repeat = pitch / 16;
        const uint16_t repeatStep = repeat == 1 ? 0 : 16;
        const uint16_t blockStep = repeat == 1 ? 0 : 1;
        const uint32_t groupBytes = pitch * 32;
        for (uint32_t c = 0; c < t.inChannels / C0; ++c) {
            TransDataTo5HD<half>(dst, src, {false, false, repeat, repeatStep, blockStep});
            for (uint32_t lane = 0; lane < 16; ++lane) {
                src[lane] += groupBytes;
                dst[lane] += groupBytes;
            }
        }
        BandSync<HardEvent::V_MTE3>();
        DataCopy(xp[slot * xSlot], packed, {static_cast<uint16_t>(t.inChannels / C0),
            static_cast<uint16_t>(spatial), static_cast<uint16_t>(pitch - spatial), 0});
        CrossCoreSetFlag<2, PIPE_MTE3>(4 + slot);
        BandSync<HardEvent::MTE3_V>();
    }

    __aicore__ inline void Save(const Window& win, uint32_t sub, uint32_t slot, bool reply, uint32_t bufLen) {
        const uint32_t n = t.nTile;
        const uint32_t m = win.rows * t.ow;
        const uint32_t split = (m / 2 + 15) / 16 * 16;
        const uint32_t start = sub ? (split < m ? split : m) : 0;
        const uint32_t len = sub ? m - start : (split < m ? split : m);
        if (!len) {
            if (reply) CrossCoreSetFlag<2, PIPE_MTE2>(2 + slot);
            return;
        }
        const uint32_t pitch = (len + 15) / 16 * 16;
        const auto in = scratch.GetWithOffset<half>(bufLen, 0);
        const auto out = scratch.GetWithOffset<half>(bufLen, bufLen * sizeof(half));
        DataCopy(in, yp[slot * ySlot + start * n], len * n);
        if (reply) CrossCoreSetFlag<2, PIPE_MTE2>(2 + slot);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        uint64_t src[16], dst[16];
        const uint64_t readAt = reinterpret_cast<uint64_t>(in.GetPhyAddr());
        const uint64_t writeAt = reinterpret_cast<uint64_t>(out.GetPhyAddr());
        for (uint32_t lane = 0; lane < 16; ++lane) {
            src[lane] = readAt + lane * n * sizeof(half);
            dst[lane] = writeAt + lane * pitch * sizeof(half);
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        const uint8_t reps = pitch / 16;
        const uint16_t dstStep = reps == 1 ? 0 : 1;
        const uint16_t srcStep = reps == 1 ? 0 : n;
        for (uint32_t group = 0; group < n / C0; ++group) {
            TransDataTo5HD<half>(dst, src, {false, false, reps, dstStep, srcStep});
            for (uint32_t lane = 0; lane < 16; ++lane) {
                src[lane] += 32;
                dst[lane] += pitch * 32;
            }
        }
        BandSync<HardEvent::V_MTE3>();
        const uint32_t plane = t.oh * t.ow;
        DataCopyPad(y[(static_cast<int64_t>(win.batch) * t.outChannels + channel) * plane + win.row0 * t.ow + start], out,
            {static_cast<uint16_t>(n), static_cast<uint32_t>(len * sizeof(half)), 0,
             static_cast<uint32_t>((plane - len) * sizeof(half)), 0});
        BandSync<HardEvent::MTE3_V>();
    }

    __aicore__ inline void SaveShared(const Window& win, uint32_t sub, uint32_t slot, bool reply) {
        const uint32_t live = win.rows * t.ow;
        const uint32_t pitch = (live + 15) / 16 * 16;
        const uint32_t groups = t.nTile / C0;
        const uint32_t split = (groups + 1) / 2;
        const uint32_t first = sub * split;
        const uint32_t channels = (sub ? groups - split : split) * C0;
        if (!channels) {
            if (reply) CrossCoreSetFlag<2, PIPE_MTE2>(2 + slot);
            return;
        }
        const uint32_t elems = pitch * channels;
        const auto in = scratch.GetWithOffset<half>(elems, 0);
        const auto out = scratch.GetWithOffset<half>(elems, elems * 2);
        DataCopy(in, yp[slot * ySlot + first * pitch * C0], elems);
        if (reply) CrossCoreSetFlag<2, PIPE_MTE2>(2 + slot);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        const uint64_t readAt = reinterpret_cast<uint64_t>(in.GetPhyAddr());
        const uint64_t writeAt = reinterpret_cast<uint64_t>(out.GetPhyAddr());
        uint64_t src[16], dst[16];
        for (uint32_t lane = 0; lane < C0; ++lane) {
            src[lane] = readAt + lane * 32;
            dst[lane] = writeAt + lane * pitch * 2;
        }
        const uint8_t reps = pitch / 16;
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        for (uint32_t g = 0; g < channels / C0; ++g) {
            TransDataTo5HD<half>(dst, src, {false, false, reps,
                static_cast<uint16_t>(reps > 1 ? 1 : 0), static_cast<uint16_t>(reps > 1 ? 16 : 0)});
            for (uint32_t lane = 0; lane < C0; ++lane) {
                src[lane] += pitch * 32;
                dst[lane] += pitch * 32;
            }
        }
        BandSync<HardEvent::V_MTE3>();
        const uint32_t plane = t.oh * t.ow;
        const int64_t off = (static_cast<int64_t>(win.batch) * t.outChannels + channel + first * C0) *
                            plane + win.row0 * t.ow;
        DataCopyPad(y[off], out, {static_cast<uint16_t>(channels), live * 2, 0, (plane - live) * 2, 0});
        BandSync<HardEvent::MTE3_V>();
        BandSync<HardEvent::V_MTE2>();
    }

public:
    __aicore__ inline void Run(GM_ADDR xx, GM_ADDR ww, GM_ADDR yy, GM_ADDR wk, const ConvTranspose2DPlan& td) {
        const uint32_t id = GetBlockIdx(), core = id / 2, sub = id & 1;
        Bind(wk, td, core);
        x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(xx));
        w.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(ww));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(yy));
        pipe.InitBuffer(scratch, kPhaseUbBytes);
        const uint32_t lane = core % lanes;
        if (Resident && t.c1Chunk == 2) {
            const uint32_t channelBlocks = t.inChannels / C0;
            if (!sub && lane < channelBlocks) {
                PackWeights(lane);
            } else {
                const uint32_t priorWeights = (core / lanes) * channelBlocks +
                    DirectStrideOne::Min(lane + sub, channelBlocks);
                PackSharedInputHalf(id - priorWeights);
            }
        } else {
            if (!sub) PackWeights(lane);
            if (shared && sub) PackSharedInput(core);
        }
        if (shared) {
            CrossCoreSetFlag<0, PIPE_MTE3>(8);
            CrossCoreWaitFlag<0>(8);
        }
        CrossCoreSetFlag<2, PIPE_MTE3>(9);
        const uint32_t taskCount = t.batches * t.tiles;
        const uint32_t slice = ((t.mTile / 2 + 15) / 16 * 16) * t.nTile;
        const uint32_t offset = taskCount > lanes ? 2 * slice * sizeof(half) : 0;
        uint32_t iter = 0;
        for (uint32_t task = core % lanes; task < taskCount; task += lanes, ++iter) {
            const uint32_t slot = iter & 1;
            const auto win = Describe(Resident ? ResidentTask(task, iter) : task);
            if (!shared) {
                if (!iter) {
                    if (sub) PackInput(win, slot, offset);
                    else CrossCoreSetFlag<2, PIPE_MTE3>(4 + slot);
                }
                if (task + lanes < taskCount) {
                    if (sub) PackInput(Describe(task + lanes), slot ^ 1, offset);
                    else CrossCoreSetFlag<2, PIPE_MTE3>(4 + (slot ^ 1));
                }
            }
            CrossCoreWaitFlag<2>(slot);
            if (!sub && !iter) BandSync<HardEvent::MTE3_MTE2>();
            if (shared) SaveShared(win, sub, slot, task + 2 * lanes < taskCount);
            else Save(win, sub, slot, task + 2 * lanes < taskCount, slice);
        }
        PipeBarrier<PIPE_ALL>();
    }
};

class Cube : private Plan {
    TPipe pipe;
    TQue<TPosition::A1, 1> input;
    TQue<TPosition::A2, 2> a2q;
    TBuf<TPosition::B1> packedW;
    TBuf<TPosition::B2> weight;
    TBuf<TPosition::CO1> accum;
    TBuf<TPosition::C1> biasL1;
    TBuf<TPosition::C2> biasBT;

public:
    __aicore__ inline void Run(GM_ADDR bb, GM_ADDR wk, const ConvTranspose2DPlan& td) {
        const uint32_t core = GetBlockIdx();
        Bind(wk, td, core);
        const uint16_t n = t.nTile;
        const uint32_t fullK = 9 * t.inChannels;
        const uint32_t aBytes = t.mTile * t.kTile * sizeof(half);
        const uint32_t accElems = t.mTile * n;
        const bool single = accElems * sizeof(float) > 64 * 1024;
        pipe.InitBuffer(input, 1, xSlot * sizeof(half));
        pipe.InitBuffer(a2q, aBytes > 32 * 1024 ? 1 : 2, aBytes);
        pipe.InitBuffer(packedW, fullK * n * sizeof(half));
        pipe.InitBuffer(weight, fullK * n * sizeof(half));
        pipe.InitBuffer(accum, (single ? 1 : 2) * accElems * sizeof(float));
        if (t.hasBias) {
            GlobalTensor<float> bias;
            bias.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bb));
            pipe.InitBuffer(biasL1, n * sizeof(float));
            pipe.InitBuffer(biasBT, n * sizeof(float));
            DataCopy(biasL1.Get<float>(), bias[channel], n);
            BandSync<HardEvent::MTE2_MTE1>(EVENT_ID3);
            DataCopy(biasBT.Get<float>(), biasL1.Get<float>(), {1, static_cast<uint16_t>(n / 16), 0, 0});
            BandSync<HardEvent::MTE1_M>(EVENT_ID3);
        }

        CrossCoreWaitFlag<2>(9);
        auto w1 = packedW.Get<half>();
        DataCopy(w1, wp, fullK * n);
        BandSync<HardEvent::MTE2_MTE1>(EVENT_ID3);
        auto w2 = weight.Get<half>();
        LoadData2DParams ld{};
        ld.srcStride = 1;
        ld.repeatTimes = static_cast<uint8_t>(fullK / 16 * (n / 16));
        LoadData(w2, w1, ld);
        BandSync<HardEvent::MTE1_M>(EVENT_ID3);
        uint32_t iter = 0;
        for (uint32_t task = core % lanes; task < t.batches * t.tiles; task += lanes, ++iter) {
            const auto win = Describe(task);
            const uint32_t slot = iter & 1;
            const uint32_t accSlot = single ? 0 : slot;
            const auto ev = static_cast<TEventID>(accSlot);
            if (iter >= 2) CrossCoreWaitFlag<2>(2 + slot);
            if (iter >= (single ? 1 : 2)) WaitFlag<HardEvent::FIX_M>(ev);
            const uint16_t mLive = win.rows * t.ow;
            const uint16_t m = (mLive + 15) / 16 * 16;
            const auto acc = accum.Get<float>()[accSlot * accElems];
            auto a1 = input.AllocTensor<half>();
            const uint32_t cells = win.inRows * t.width;
            if (shared) {
                const uint32_t plane = t.height * t.width;
                const int64_t start = static_cast<int64_t>(win.batch) * t.inChannels * plane + win.inRow * t.width * C0;
                DataCopy(a1, xp[start], {static_cast<uint16_t>(t.inChannels / C0), static_cast<uint16_t>(cells),
                    static_cast<uint16_t>(plane - cells), 0});
            } else {
                CrossCoreWaitFlag<2>(4 + slot);
                DataCopy(a1, xp[slot * xSlot], cells * static_cast<uint32_t>(t.inChannels));
            }
            input.EnQue(a1);
            a1 = input.DeQue<half>();
            LoadData3DParamsV2<half> load{};
            load.l1H = win.inRows;
            load.l1W = t.width;
            load.channelSize = t.inChannels;
            load.mExtension = m;
            load.strideW = load.strideH = 1;
            load.filterW = load.filterH = 3;
            load.dilationFilterW = load.dilationFilterH = t.dilation;
            load.padList[0] = 2 * t.dilation - t.pad;
            load.padList[1] = t.ow + t.pad - t.width;
            load.padList[2] = win.inRow + 2 * t.dilation - t.pad - win.row0;
            load.padList[3] = win.bottom;
            const uint16_t kTile = t.kTile;
            for (uint32_t k = 0; k < fullK; k += kTile) {
                const uint16_t live = fullK - k < kTile ? fullK - k : kTile;
                auto a2 = a2q.AllocTensor<half>();
                load.kStartPt = k;
                load.kExtension = live;
                LoadData(a2, a1, load);
                a2q.EnQue(a2);
                a2 = a2q.DeQue<half>();
                MmadParams mm{};
                mm.m = m;
                mm.n = n;
                mm.k = live;
                mm.unitFlag = k + live == fullK ? 3 : 2;
                if (n == 16 && k) PipeBarrier<PIPE_M>();
                if (!k && t.hasBias) {
                    mm.cmatrixSource = true;
                    mm.cmatrixInitVal = false;
                    Mmad(acc, a2, w2[k * n], biasBT.Get<float>(), mm);
                } else {
                    mm.cmatrixInitVal = !k;
                    Mmad(acc, a2, w2[k * n], mm);
                }
                a2q.FreeTensor(a2);
            }
            input.FreeTensor(a1);
            if (shared) {
                const FixpipeParamsV220 fix{n, m, m, m, false, QuantMode_t::F322F16, 0, 1, 0, 0, 3};
                Fixpipe<half, float, CFG_NZ>(yp[slot * ySlot], acc, fix);
            } else {
                const FixpipeParamsV220 fix{n, mLive, m, n, false, QuantMode_t::F322F16, 0, 1, 0, 0, 3};
                Fixpipe<half, float, CFG_ROW_MAJOR>(yp[slot * ySlot], acc, fix);
            }
            SetFlag<HardEvent::FIX_M>(ev);
            CrossCoreSetFlag<2, PIPE_FIX>(slot);
        }
        if (iter > 0) WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        if (!single && iter > 1) WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
    }
};

__aicore__ inline void Run(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                           GM_ADDR wk, const ConvTranspose2DPlan& td) {
    if ASCEND_IS_AIV {
        Vector<> op;
        op.Run(x, w, y, wk, td);
    } else {
        Cube op;
        op.Run(b, wk, td);
    }
}
}

#endif  // CANNJUDGE_PRIVATE_91C8E6C353552E8DB7EA_H
#ifndef CANNJUDGE_PRIVATE_65F71CDC6DB163EECD11_H
#define CANNJUDGE_PRIVATE_65F71CDC6DB163EECD11_H
namespace FastResidentStrideOne {
using namespace AscendC;
constexpr IsResetLoad3dConfig ReuseFmatrix{false, false};

class Cube : private LocalStrideOne::Plan {
public:
    __aicore__ inline void Run(GM_ADDR bb, GM_ADDR wk, const ConvTranspose2DPlan& td) {
        const uint32_t core = GetBlockIdx();
        Bind(wk, td, core);
        TPipe pipe;
        TBuf<TPosition::A1> xL1;
        TBuf<TPosition::B1> wL1;
        TBuf<TPosition::A2> xL0;
        TBuf<TPosition::B2> wL0;
        TBuf<TPosition::CO1> cL0;
        TBuf<TPosition::C1> biasL1;
        TBuf<TPosition::C2> biasL0;
        const uint16_t n = t.nTile;
        const uint32_t fullK = 9 * t.inChannels;
        const uint16_t step = t.kTile;
        const uint32_t accSize = t.mTile * n;
        const uint32_t accSlots = accSize <= 16384 ? 2 : 1;
        const uint32_t aSize = t.mTile * step;
        const bool stream = shared && accSlots == 2;
        pipe.InitBuffer(xL1, t.numChunks * t.width * t.inChannels * sizeof(half));
        pipe.InitBuffer(wL1, fullK * n * 2);
        pipe.InitBuffer(xL0, (stream ? 4 : 2) * aSize);
        pipe.InitBuffer(wL0, fullK * n * 2);
        pipe.InitBuffer(cL0, accSlots * accSize * 4);
        const auto x1 = xL1.Get<half>();
        const auto a = xL0.Get<half>();
        const auto w1 = wL1.Get<half>();
        const auto b = wL0.Get<half>();
        const auto c = cL0.Get<float>();
        if (t.hasBias) {
            GlobalTensor<float> bias;
            bias.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bb));
            pipe.InitBuffer(biasL1, n * 4);
            pipe.InitBuffer(biasL0, n * 4);
            DataCopy(biasL1.Get<float>(), bias[channel], n);
            LocalBands::BandSync<HardEvent::MTE2_MTE1>(EVENT_ID5);
            DataCopy(biasL0.Get<float>(), biasL1.Get<float>(), {1, static_cast<uint16_t>(n / C0), 0, 0});
        }
        CrossCoreWaitFlag<2>(9);
        DataCopy(w1, wp, fullK * n);
        LocalBands::BandSync<HardEvent::MTE2_MTE1>(EVENT_ID5);
        LoadData2DParams ld{};
        ld.srcStride = 1;
        ld.repeatTimes = fullK * n / (C0 * C0);
        LoadData(b, w1, ld);

        LoadData3DParamsV2<half> load{};
        load.l1W = t.width;
        load.channelSize = t.inChannels;
        load.strideW = load.strideH = 1;
        load.filterW = load.filterH = 3;
        load.dilationFilterW = load.dilationFilterH = t.dilation;
        load.padList[0] = 2 * t.dilation - t.pad;
        load.padList[1] = t.ow + t.pad - t.width;
        uint32_t iter = 0;
        uint32_t abSlot = 0;
        if (stream) {
            SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID7);
        }
        LocalStrideOne::Window first{};
        for (uint32_t task = core % lanes; task < t.batches * t.tiles; task += lanes, ++iter) {
            const uint32_t job = ResidentTask(task, iter);
            const auto win = Describe(job);
            const uint32_t slot = iter & 1;
            const uint32_t cSlot = slot & (accSlots - 1);
            const auto ev = static_cast<TEventID>(EVENT_ID6 + cSlot);
            if (iter >= 2) CrossCoreWaitFlag<2>(2 + slot);
            if (iter >= accSlots) WaitFlag<HardEvent::FIX_M>(ev);
            const uint16_t mLive = win.rows * t.ow;
            const uint16_t m = (mLive + C0 - 1) / C0 * C0;
            const auto acc = c[cSlot * accSize];
            const bool loadWindow = !iter || t.chunkSpan <= 1 || win.batch != first.batch;
            if (loadWindow) {
                first = win;
                const uint32_t remaining = t.chunkSpan > 1 ? t.chunkSpan - iter : 1;
                const uint32_t inBatch = t.tiles - job % t.tiles;
                const auto last = Describe(job + (remaining < inBatch ? remaining : inBatch) - 1);
                const uint16_t rows = last.inRow + last.inRows - first.inRow;
                const uint16_t cells = rows * t.width;
                if (iter) LocalBands::BandSync<HardEvent::MTE1_MTE2>(EVENT_ID5);
                const uint16_t plane = t.height * t.width;
                const uint32_t start = win.batch * t.inChannels * plane + first.inRow * t.width * C0;
                DataCopy(x1, xp[start], {static_cast<uint16_t>(t.inChannels / C0), cells,
                    static_cast<uint16_t>(plane - cells), 0});
                load.l1H = rows;
                load.padList[2] = first.inRow + 2 * t.dilation - t.pad - first.row0;
                load.padList[3] = last.bottom;
                LocalBands::BandSync<HardEvent::MTE2_MTE1>(EVENT_ID5);
            }
            load.mExtension = m;
            load.mStartPt = (win.row0 - first.row0) * t.ow;
            MmadParams mm{};
            mm.m = m;
            mm.n = n;
            for (uint32_t k = 0; k < fullK; k += step) {
                const uint16_t live = fullK - k < step ? fullK - k : step;
                load.kStartPt = k;
                load.kExtension = live;
                const auto ae = static_cast<TEventID>(EVENT_ID6 + abSlot);
                auto av = a[abSlot * aSize];
                if (stream) WaitFlag<HardEvent::M_MTE1>(ae);
                if (k || !loadWindow) LoadData<half, ReuseFmatrix>(av, x1, load);
                else LoadData(av, x1, load);
                LocalBands::BandSync<HardEvent::MTE1_M>(ae);
                mm.k = live;
                mm.unitFlag = k + live == fullK ? 3 : 2;
                mm.cmatrixInitVal = k == 0 && !t.hasBias;
                mm.cmatrixSource = k == 0 && t.hasBias;
                if (m / C0 * (n / C0) < 10 && k) PipeBarrier<PIPE_M>();
                if (mm.cmatrixSource) Mmad(acc, av, b[k * n], biasL0.Get<float>(), mm);
                else Mmad(acc, av, b[k * n], mm);
                if (stream) {
                    SetFlag<HardEvent::M_MTE1>(ae);
                    abSlot ^= 1;
                } else {
                    LocalBands::BandSync<HardEvent::M_MTE1>(EVENT_ID5);
                }
            }
            if (shared) {
                const FixpipeParamsV220 fix{n, m, m, m, false, QuantMode_t::F322F16, 0, 1, 0, 0, 3};
                Fixpipe<half, float, CFG_NZ>(yp[slot * ySlot], acc, fix);
            } else {
                const FixpipeParamsV220 fix{n, mLive, m, n, false, QuantMode_t::F322F16, 0, 1, 0, 0, 3};
                Fixpipe<half, float, CFG_ROW_MAJOR>(yp[slot * ySlot], acc, fix);
            }
            SetFlag<HardEvent::FIX_M>(ev);
            CrossCoreSetFlag<2, PIPE_FIX>(slot);
        }
        WaitFlag<HardEvent::FIX_M>(EVENT_ID6);
        if (accSlots == 2 && iter > 1) WaitFlag<HardEvent::FIX_M>(EVENT_ID7);
        if (stream) {
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID7);
        }
    }
};

__aicore__ inline void Run(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR wk,
                           const ConvTranspose2DPlan& t) {
    if ASCEND_IS_AIV {
        LocalStrideOne::Vector<true> op;
        op.Run(x, w, y, wk, t);
    } else {
        Cube op;
        op.Run(b, wk, t);
    }
}
}

#endif  // CANNJUDGE_PRIVATE_65F71CDC6DB163EECD11_H
#ifndef CANNJUDGE_PRIVATE_34504829D85FDC93C773_H
#define CANNJUDGE_PRIVATE_34504829D85FDC93C773_H
namespace LocalHalfHorizontal {
using LocalBands::BandSync;
constexpr uint32_t C0 = 16;
__aicore__ inline uint32_t TapBase(uint32_t phase) {
    return phase == 0 ? 0 : phase == 1 ? 1 : phase == 2 ? 3 : 5;
}

struct Band {uint32_t batch, first, rows, live;};

class Plan {
protected:
    ConvTranspose2DPlan t;
    uint32_t width, n, cubeN, localX, localW, localY;
    GlobalTensor<half> x, w, y, xp, wp, z;
    __aicore__ inline void Bind(GM_ADDR wk, const ConvTranspose2DPlan& td, uint32_t core) {
        t = td;
        width = t.width;
        n = t.nTile;
        cubeN = n;
        localX = (t.rowTile + 1) * width * t.inChannels;
        localW = 9 * t.inChannels * n;
        localY = 4 * t.mTile * n;
        const int64_t fullX = 2 * static_cast<int64_t>(t.cubeCores) * localX;
        const auto base = reinterpret_cast<__gm__ half*>(GetUserWorkspace(wk));
        xp.SetGlobalBuffer(base + 2 * static_cast<int64_t>(core) * localX);
        wp.SetGlobalBuffer(base + fullX);
        z.SetGlobalBuffer(base + fullX + localW + 2 * static_cast<int64_t>(core) * localY);
    }
    __aicore__ inline Band Describe(uint32_t task) const {
        const uint32_t idx = task % t.tiles;
        const uint32_t y0 = idx * t.height / t.tiles;
        const uint32_t y1 = (idx + 1) * t.height / t.tiles;
        const uint32_t rows = y1 - y0;
        return {static_cast<uint32_t>(task / t.tiles), y0, rows, rows + (y1 < t.height)};
    }
};
class Vector : private Plan {
    TPipe pipe;
    TBuf<TPosition::VECCALC> ub;

    __aicore__ inline void WeightPack(uint32_t worker) {
        const uint32_t groups = t.inChannels / C0;
        if (worker >= groups) return;
        const uint32_t rawWidth = 9 * n;
        const uint32_t stride = rawWidth * C0;
        const uint32_t cols = 9 * n;
        const uint32_t packedElems = cols * C0;
        auto raw = ub.GetWithOffset<half>(stride, 0);
        auto nc = ub.GetWithOffset<half>(stride + C0, stride * 2);
        auto packed = ub.GetWithOffset<half>(packedElems, (2 * stride + C0) * 2);
        auto index = ub.GetWithOffset<int32_t>(cols + 16, (2 * stride + C0 + packedElems) * 2);
        auto range = index[cols];
        CreateVecIndex(range, int32_t{0}, 16);
        Duplicate(nc[stride], static_cast<half>(0), C0);
        PipeBarrier<PIPE_V>();
        Muls(range, range, int32_t{9 * 32}, 16);
        PipeBarrier<PIPE_V>();
        uint32_t to = 0;
        for (uint32_t phase = 0; phase < 4; ++phase) {
            const uint32_t py = phase >> 1, px = phase & 1;
            for (uint32_t ly = 0; ly <= py; ++ly) {
                const uint32_t ky = 1 + py - 2 * ly;
                for (uint32_t lx = 0; lx <= px; ++lx) {
                    const uint32_t kx = 1 + px - 2 * lx;
                    for (uint32_t co = 0; co < n; co += C0, to += C0) {
                        Adds(index[to], range, static_cast<int32_t>((co*9 + ky*3 + kx)*32), C0);
                    }
                }
            }
        }
        uint64_t a[16], b[16];
        const uint64_t in = reinterpret_cast<uint64_t>(raw.GetPhyAddr());
        const uint64_t out = reinterpret_cast<uint64_t>(nc.GetPhyAddr());
        for (uint32_t i = 0; i < 16; ++i) {
            a[i] = in + i * rawWidth * 2;
            b[i] = out + i * 32;
        }
        for (uint32_t c = worker; c < groups; c += t.cubeCores) {
            DataCopy(raw, w[c * stride], stride);
            BandSync<HardEvent::MTE2_V>();
            TransDataTo5HD<half>(b, a, {false, false, static_cast<uint8_t>(rawWidth / 16), 16, 1});
            PipeBarrier<PIPE_V>();
            Gatherb(packed.ReinterpretCast<uint16_t>(), nc.ReinterpretCast<uint16_t>(),
                index.ReinterpretCast<uint32_t>(), static_cast<uint8_t>(cols / 8), {1, 8});
            BandSync<HardEvent::V_MTE3>();
            for (uint32_t phase = 0; phase < 4; ++phase) {
                const uint32_t tap = TapBase(phase);
                const uint32_t elems = (1+(phase>>1)) * (1+(phase&1)) * n * C0;
                DataCopy(wp[tap * t.inChannels * n + c*elems],packed[tap*n*C0],elems);
            }
            BandSync<HardEvent::MTE3_V>();
            BandSync<HardEvent::V_MTE2>();
        }
    }

    __aicore__ inline void InputPack(const Band& band, uint32_t slot) {
        const uint32_t len = band.live * width;
        const uint32_t plane = t.height * width;
        const uint32_t channels = t.inChannels;
        const uint32_t elems = len * channels;
        const uint32_t pad = (len / C0) % 4 == 0 ? 1 : 0;
        const uint32_t pitch = len + pad * C0;
        const uint32_t rawElems = pitch * channels;
        auto raw = ub.GetWithOffset<half>(rawElems, 0);
        auto packed = ub.GetWithOffset<half>(elems, rawElems * sizeof(half));
        const int64_t batch = (static_cast<int64_t>(band.batch) * t.inChannels * t.height + band.first) * width;
        DataCopy(raw, x[batch], {static_cast<uint16_t>(channels), static_cast<uint16_t>(len / C0),
            static_cast<uint16_t>((plane - len) / C0), static_cast<uint16_t>(pad)});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        const uint64_t read = reinterpret_cast<uint64_t>(raw.GetPhyAddr());
        const uint64_t done = reinterpret_cast<uint64_t>(packed.GetPhyAddr());
        uint64_t a[16], b[16];
        for (uint32_t i = 0; i < 16; ++i) {
            a[i] = read + i * pitch * 2;
            b[i] = done + i * 32;
        }
        const uint8_t reps = len / 16;
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for (uint32_t c = 0; c < channels / C0; ++c) {
            TransDataTo5HD<half>(b, a, {false, false, reps,
                static_cast<uint16_t>(reps > 1 ? 16 : 0), static_cast<uint16_t>(reps > 1 ? 1 : 0)});
            for (uint32_t i = 0; i < 16; ++i) {
                a[i] += pitch * C0 * sizeof(half);
                b[i] += len * C0 * sizeof(half);
            }
        }
        BandSync<HardEvent::V_MTE3>();
        DataCopy(xp[slot * localX], packed, elems);
        CrossCoreSetFlag<2, PIPE_MTE3>(4 + slot);
        BandSync<HardEvent::MTE3_V>();
        BandSync<HardEvent::V_MTE2>();
    }

    __aicore__ inline void Save(const Band& band, uint32_t slot, uint32_t sub, bool ack) {
        const uint32_t m = band.rows * width, count = n / 2, ow = 2 * width;
        const uint32_t inElems = 2 * t.mTile * n;
        const uint32_t perPhase = m * n;
        const uint32_t grpPitch = m * 16;
        const uint32_t pitch = 4 * m + 16;
        auto raw = ub.GetWithOffset<half>(inElems, 0);
        auto out = ub.GetWithOffset<half>(count * pitch, inElems * 2);
        const uint16_t strip = static_cast<uint16_t>(width);
        for (uint32_t g = 0; g < count / C0; ++g) {
            const uint32_t gDst = 4 * g * grpPitch;
            const uint32_t gSrc = slot * localY + (sub * (count / C0) + g) * grpPitch;
            for (uint32_t px = 0; px < 2; ++px) {
                const uint32_t dst = gDst + 2 * px * grpPitch;
                const uint32_t src = gSrc + px * perPhase;
                DataCopy(raw[dst],z[src],{static_cast<uint16_t>(band.rows),strip,0,strip});
                DataCopy(raw[dst + width*C0],z[src + 2*perPhase],
                    {static_cast<uint16_t>(band.rows),strip,0,strip});
            }
        }
        if (ack) CrossCoreSetFlag<2, PIPE_MTE2>(2 + slot);
        BandSync<HardEvent::MTE2_V>();
        const uint64_t inAddr = reinterpret_cast<uint64_t>(raw.GetPhyAddr());
        const uint64_t outAddr = reinterpret_cast<uint64_t>(out.GetPhyAddr());
        const uint8_t repeat = 4 * m / 16;
        const uint16_t srcRep = repeat > 1 ? 8 : 0;
        const uint16_t dstRep = repeat > 1 ? 1 : 0;
        for (uint32_t g = 0; g < count / C0; ++g) {
            const uint64_t from = inAddr + 8 * g * grpPitch;
            const uint64_t to = outAddr + g * C0 * pitch * 2;
            uint64_t a[16], b[16];
            for (uint32_t c = 0; c < 8; ++c) {
                a[2 * c] = from + c * 32;
                a[2 * c + 1] = from + 4 * grpPitch + c * 32;
            }
            for (uint32_t c = 0; c < 16; ++c) b[c] = to + c * pitch * 2;
            TransDataTo5HD<half>(b, a, {false, false, repeat, dstRep, srcRep});
        }
        BandSync<HardEvent::V_MTE3>();
        const uint32_t plane = t.oh * ow;
        const int64_t at = (static_cast<int64_t>(band.batch) * n + sub * count) * plane + 2 * band.first * ow;
        DataCopyPad(y[at], out,
            {static_cast<uint16_t>(count), 4 * m * 2, 1, (plane - 4 * m) * 2, 0});
        BandSync<HardEvent::MTE3_V>();
        BandSync<HardEvent::V_MTE2>();
    }

public:
    __aicore__ inline void Run(GM_ADDR xx, GM_ADDR ww, GM_ADDR yy, GM_ADDR wk, const ConvTranspose2DPlan& td) {
        const uint32_t id = GetBlockIdx(), sub = id & 1, core = id / 2;
        Bind(wk, td, core);
        x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(xx));
        w.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(ww));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(yy));
        pipe.InitBuffer(ub, kPhaseUbBytes);
        const uint32_t tasks = t.batches * t.tiles;
        if (sub) InputPack(Describe(core), 0);
        else WeightPack(core);
        CrossCoreSetFlag<0, PIPE_MTE3>(8);
        CrossCoreWaitFlag<0>(8);
        CrossCoreSetFlag<2, PIPE_MTE3>(9);
        uint32_t iter = 0;
        for (uint32_t j = core; j < tasks; j += t.cubeCores, ++iter) {
            const uint32_t slot = iter & 1;
            const auto band = Describe(j);
            if (!iter && !sub) CrossCoreSetFlag<2, PIPE_MTE3>(4 + slot);
            if (j + t.cubeCores < tasks) {
                if (sub) InputPack(Describe(j + t.cubeCores), slot ^ 1);
                else CrossCoreSetFlag<2, PIPE_MTE3>(4 + (slot ^ 1));
            }
            CrossCoreWaitFlag<2>(slot);
            if (!sub && !iter) BandSync<HardEvent::MTE3_MTE2>();
            Save(band, slot, sub, j + 2 * t.cubeCores < tasks);
        }
    }
};

class Cube : private Plan {
    TPipe pipe;
    TBuf<TPosition::A1> xBuf0, xBuf1;
    TBuf<TPosition::A2> aBuf0, aBuf1;
    TBuf<TPosition::B2> bBuf0, bBuf1;
    TBuf<TPosition::B1> wf;
    TBuf<TPosition::CO1> cBuf0, cBuf1;
    TBuf<TPosition::C1> rawBias;
    TBuf<TPosition::C2> bias;

    __aicore__ inline void Compute(const LocalTensor<half>& x1, const Band& band, uint32_t slot,
                                  uint32_t tileRows, uint32_t& tile, uint32_t nextLive = 0,
                                  bool waitWeights = false) {
        const uint16_t bandM = band.rows * width;
        const auto a0 = aBuf0.Get<half>();
        const auto a1 = aBuf1.Get<half>();
        const auto b0 = bBuf0.Get<half>();
        const auto b1 = bBuf1.Get<half>();
        const auto wAll = wf.Get<half>();
        for (uint32_t phase = 0; phase < 4; ++phase) {
            const uint32_t py = phase >> 1, px = phase & 1;
            if (phase == 1 && waitWeights) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
            const uint32_t fullK = t.inChannels * (1 + px) * (1 + py);
            const auto wBase = wAll[TapBase(phase) * t.inChannels * n];
            LoadData3DParamsV2<half> load{};
            load.l1H = band.live;
            load.l1W = width;
            load.channelSize = t.inChannels;
            load.filterH = 1 + py;
            load.filterW = 1 + px;
            load.padList[1] = px;
            load.padList[3] = band.rows + 1 - band.live;
            load.dilationFilterH = load.dilationFilterW = 1;
            load.strideH = load.strideW = 1;
            bool fmatSet = false;
            for (uint32_t row = 0; row < band.rows; row += tileRows, ++tile) {
                const uint32_t cSlot = tile & 1;
                const TEventID fixEvent = static_cast<TEventID>(cSlot);
                const uint16_t m = (band.rows - row < tileRows ? band.rows - row : tileRows) * width;
                const auto acc = (cSlot ? cBuf1 : cBuf0).Get<float>();
                load.mStartPt = row * width;
                load.mExtension = m;
                LoadData2DParams ld{};
                ld.srcStride = 1;

                const uint16_t live0 = fullK < t.kTile ? fullK : t.kTile;
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
                load.kStartPt = 0;
                load.kExtension = live0;
                if (fmatSet) LoadData<half, kReuseLoad3dParams>(a0, x1, load);
                else {
                    LoadData(a0, x1, load);
                    fmatSet = true;
                }
                ld.repeatTimes = static_cast<uint8_t>(live0 / 16 * (cubeN / 16));
                LoadData(b0, wBase, ld);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID6);

                if (tile >= 2) WaitFlag<HardEvent::FIX_M>(fixEvent);
                uint32_t s = 0;
                for (uint32_t k = 0; k < fullK; k += t.kTile, s ^= 1) {
                    const uint16_t live = fullK - k < t.kTile ? fullK - k : t.kTile;
                    const uint32_t nextK = k + live;
                    if (nextK < fullK) {
                        const uint16_t nextLive = fullK - nextK < t.kTile ? fullK - nextK : t.kTile;
                        const TEventID nev = (s ^ 1) ? EVENT_ID7 : EVENT_ID6;
                        WaitFlag<HardEvent::M_MTE1>(nev);
                        load.kStartPt = nextK;
                        load.kExtension = nextLive;
                        LoadData<half, kReuseLoad3dParams>(s ? a0 : a1, x1, load);
                        ld.repeatTimes = static_cast<uint8_t>(nextLive / 16 * (cubeN / 16));
                        LoadData(s ? b0 : b1, wBase[nextK * cubeN], ld);
                        SetFlag<HardEvent::MTE1_M>(nev);
                    }
                    const TEventID curEv = s ? EVENT_ID7 : EVENT_ID6;
                    WaitFlag<HardEvent::MTE1_M>(curEv);
                    MmadParams mm{};
                    mm.m = m;
                    mm.n = cubeN;
                    mm.k = live;
                    mm.unitFlag = nextK == fullK ? 3 : 2;
                    if (m == 16 && k) PipeBarrier<PIPE_M>();
                    if (!k && t.hasBias) {
                        mm.cmatrixSource = true;
                        mm.cmatrixInitVal = false;
                        Mmad(acc, s ? a1 : a0, s ? b1 : b0, bias.Get<float>(), mm);
                    } else {
                        mm.cmatrixInitVal = k == 0;
                        Mmad(acc, s ? a1 : a0, s ? b1 : b0, mm);
                    }
                    SetFlag<HardEvent::M_MTE1>(curEv);
                }
                const FixpipeParamsV220 fix{static_cast<uint16_t>(cubeN), m, m, static_cast<uint32_t>(bandM),
                    false, QuantMode_t::F322F16, 0, 1, 0, 0, 3};
                Fixpipe<half, float, CFG_NZ>(z[slot * localY + phase * bandM * n + row * width * C0], acc, fix);
                SetFlag<HardEvent::FIX_M>(fixEvent);
                if (nextLive && phase == 0 && row == 0) {
                    const uint32_t nextSlot = slot ^ 1;
                    const auto ev = nextSlot ? EVENT_ID5 : EVENT_ID4;
                    const auto nextX = (nextSlot ? xBuf1 : xBuf0).Get<half>();
                    // Issue the first Cube tile before waiting on the next band's input.
                    WaitFlag<HardEvent::MTE1_MTE2>(ev);
                    CrossCoreWaitFlag<2>(4 + nextSlot);
                    DataCopy(nextX, xp[nextSlot * localX], nextLive * width * static_cast<uint32_t>(t.inChannels));
                    SetFlag<HardEvent::MTE2_MTE1>(ev);
                }
            }
        }
    }

public:
    __aicore__ inline void Run(GM_ADDR bb, GM_ADDR wk, const ConvTranspose2DPlan& td) {
        const uint32_t core = GetBlockIdx();
        Bind(wk, td, core);
        const uint32_t maxRows = (64 * 1024) / (width * cubeN * sizeof(float));
        const uint32_t tileRows = t.rowTile < maxRows ? t.rowTile : maxRows;
        const uint32_t tileM = tileRows * width;
        const bool dblX = (2 * localX + localW) * 2 + 16 * 1024 <= 512 * 1024 &&
            t.batches * t.tiles > t.cubeCores && t.batches * t.tiles <= 2 * t.cubeCores;
        pipe.InitBuffer(xBuf0, localX * 2);
        if (dblX) pipe.InitBuffer(xBuf1, localX * 2);
        pipe.InitBuffer(aBuf0, tileM * t.kTile * sizeof(half));
        pipe.InitBuffer(aBuf1, tileM * t.kTile * sizeof(half));
        pipe.InitBuffer(bBuf0, cubeN * t.kTile * 2);
        pipe.InitBuffer(bBuf1, cubeN * t.kTile * 2);
        pipe.InitBuffer(wf, localW * 2);
        pipe.InitBuffer(cBuf0, tileM * cubeN * sizeof(float));
        pipe.InitBuffer(cBuf1, tileM * cubeN * sizeof(float));
        if (t.hasBias) {
            GlobalTensor<float> b;
            b.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bb));
            pipe.InitBuffer(rawBias, n * 4);
            pipe.InitBuffer(bias, cubeN * 4);
            DataCopy(rawBias.Get<float>(), b, n);
            BandSync<HardEvent::MTE2_MTE1>(EVENT_ID3);
            DataCopy(bias.Get<float>(), rawBias.Get<float>(),{1,static_cast<uint16_t>(n/C0),0,0});
            BandSync<HardEvent::MTE1_M>(EVENT_ID3);
        }
        SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID7);
        const auto x1_0 = xBuf0.Get<half>();
        CrossCoreWaitFlag<2>(9);
        uint32_t iter = 0;
        uint32_t tile = 0;
        if (dblX) {
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
            const uint32_t totalJobs = t.batches * t.tiles;
            if (core < totalJobs) {
                const auto band0 = Describe(core);
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
                CrossCoreWaitFlag<2>(4);
                const uint32_t firstWeights = localW / 9;
                const auto w1 = wf.Get<half>();
                DataCopy(w1, wp, firstWeights);
                DataCopy(x1_0, xp[0], band0.live * width * static_cast<uint32_t>(t.inChannels));
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
                DataCopy(w1[firstWeights], wp[firstWeights], localW - firstWeights);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
            }
            for (uint32_t j = core; j < totalJobs; j += t.cubeCores, ++iter) {
                const uint32_t slot = iter & 1;
                const TEventID xEv = slot ? EVENT_ID5 : EVENT_ID4;
                const auto curX = slot ? xBuf1.Get<half>() : x1_0;
                const auto band = Describe(j);
                if (iter >= 2) CrossCoreWaitFlag<2>(2 + slot);
                WaitFlag<HardEvent::MTE2_MTE1>(xEv);
                const uint32_t next = j + t.cubeCores;
                const uint32_t nextLive = next < totalJobs ? Describe(next).live : 0;
                Compute(curX, band, slot, tileRows, tile, nextLive, iter == 0);
                SetFlag<HardEvent::MTE1_MTE2>(xEv);
                CrossCoreSetFlag<2, PIPE_FIX>(slot);
            }
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
        } else {
            DataCopy(wf.Get<half>(), wp, localW);
            BandSync<HardEvent::MTE2_MTE1>(EVENT_ID3);
            for (uint32_t j = core; j < t.batches * t.tiles; j += t.cubeCores, ++iter) {
                const uint32_t slot = iter & 1;
                if (iter >= 2) CrossCoreWaitFlag<2>(2 + slot);
                const auto band = Describe(j);
                if (iter) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
                CrossCoreWaitFlag<2>(4 + slot);
                DataCopy(x1_0, xp[slot * localX], band.live * width * static_cast<uint32_t>(t.inChannels));
                BandSync<HardEvent::MTE2_MTE1>(EVENT_ID3);
                Compute(x1_0, band, slot, tileRows, tile);
                if (j + t.cubeCores < t.batches * t.tiles) SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
                CrossCoreSetFlag<2, PIPE_FIX>(slot);
            }
        }
        if (tile) WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        if (tile > 1) WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID7);
    }
};
__aicore__ inline void Run(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR wk,
                           const ConvTranspose2DPlan& td) {
    if ASCEND_IS_AIV {
        Vector op;
        op.Run(x, w, y, wk, td);
    } else {
        Cube op;
        op.Run(b, wk, td);
    }
}
}

#endif  // CANNJUDGE_PRIVATE_34504829D85FDC93C773_H
#ifndef CANNJUDGE_PRIVATE_112695097E90C76E292F_H
#define CANNJUDGE_PRIVATE_112695097E90C76E292F_H
namespace EvenPhaseBands {
using LocalBands::BandSync;
using T = float;

struct Band {
    uint32_t batch, co, row, rows, inRow, inRows, m, alignedM;
};

class Plan {
protected:
    static constexpr uint32_t C0 = 8;
    static constexpr uint32_t C0H = 16;
    ConvTranspose2DPlan t;
    uint32_t width, virtualW, virtualH, fy, fx, taps, n, cubeN, slot, slices;
    bool odd;
    GlobalTensor<T> x, w, y, z;
    GlobalTensor<half> xpHi, xpLo, wpHi, wpLo;

    __aicore__ inline void Bind(GM_ADDR wk, const ConvTranspose2DPlan& td) {
        t = td;
        width = t.width;
        odd = t.kh & 1;
        virtualW = width + !odd;
        virtualH = t.height + !odd;
        fy = (t.kh + odd) / 2;
        fx = (t.kw + odd) / 2;
        taps = fy * fx;
        n = t.nTile;
        cubeN = n * 4;
        slot = t.mTile * cubeN;
        slices = t.inChannels >= 128 && t.inChannels % (2 * C0H) == 0 &&
            Tasks() == t.cubeCores ? 2 : 1;
        const auto fptr = reinterpret_cast<__gm__ float*>(GetUserWorkspace(wk));
        const auto hptr = reinterpret_cast<__gm__ half*>(GetUserWorkspace(wk));
        const int64_t xElems = (t.batches * t.inChannels * t.packedPlane + 255) / 256 * 256;
        const int64_t wElems = t.inChannels * t.outChannels * (4 * taps);
        xpHi.SetGlobalBuffer(hptr);
        xpLo.SetGlobalBuffer(hptr + xElems);
        wpHi.SetGlobalBuffer(hptr + 2 * xElems);
        wpLo.SetGlobalBuffer(hptr + 2 * xElems + wElems);
        z.SetGlobalBuffer(fptr + xElems + wElems);
    }

    __aicore__ inline uint32_t Tasks() const {
        return t.batches * (t.outChannels / n) * t.tiles;
    }

    __aicore__ inline Band Describe(uint32_t task) const {
        const uint32_t r = task % t.tiles;
        const uint32_t group = task / t.tiles;
        const uint32_t row = r * virtualH / t.tiles;
        const uint32_t last = (r + 1) * virtualH / t.tiles;
        const int32_t shift = (t.pad - (t.kh - 1)) / 2;
        const int32_t low = static_cast<int32_t>(row) + shift;
        const int32_t end = static_cast<int32_t>(last) + shift + fy - 1;
        const uint32_t inRow = low < 0 ? 0 : low;
        const uint32_t inEnd = end < t.height ? end : t.height;
        const uint32_t m = (last - row) * virtualW;
        return {static_cast<uint32_t>(group / (t.outChannels / n)),
                static_cast<uint32_t>(group % (t.outChannels / n) * n), row, last - row,
                inRow, inEnd - inRow, m, (m + 15) / 16 * 16};
    }

    __aicore__ inline int64_t OutputSlot(uint32_t core, uint32_t which) const {
        return static_cast<int64_t>(core * 2 + which) * slot;
    }
};

class Vector : private Plan {
    TPipe pipe;
    TBuf<TPosition::VECCALC> ub;

    __aicore__ inline void IssueInputLoad(const LocalTensor<float>& dst, int64_t tsk,
                                          int64_t bcTotal, uint32_t c1Count, uint32_t slice,
                                          uint32_t posTile, uint32_t totalPos, int64_t plane,
                                          bool planeAligned) {
        const uint32_t bc = static_cast<uint32_t>(tsk % bcTotal);
        const uint32_t batch = bc / c1Count;
        const uint32_t channelBlock = slice * c1Count + bc % c1Count;
        const uint32_t posStart = static_cast<uint32_t>(tsk / bcTotal) * posTile;
        const uint32_t len = totalPos - posStart < posTile ? totalPos - posStart : posTile;
        const uint32_t posStride = ((len + 15) / 16) * 16;
        const uint16_t bankPad = (posStride % 128 == 0) ? 16 : 0;
        const uint32_t rawPitch = posStride + bankPad;
        const int64_t gmChanBase = (static_cast<int64_t>(batch) * t.inChannels + channelBlock * C0H) * plane + posStart;
        if (!bankPad && len == plane && posStart == 0 && planeAligned && posStride == plane) {
            DataCopy(dst, x[gmChanBase], C0H * static_cast<uint32_t>(plane));
        } else if (planeAligned && (posStart % 8 == 0) && (len % 8 == 0) && posStride == len) {
            DataCopy(dst, x[gmChanBase],
                {static_cast<uint16_t>(C0H), static_cast<uint16_t>(len / 8),
                 static_cast<uint16_t>((plane - len) / 8), static_cast<uint16_t>(bankPad / 8)});
        } else {
            const uint32_t filledBlks = (len + 7) / 8;
            const uint32_t dstGapBlks = rawPitch / 8 - filledBlks;
            const DataCopyExtParams copy{
                static_cast<uint16_t>(C0H),
                static_cast<uint32_t>(len * sizeof(float)),
                static_cast<uint32_t>((plane - len) * sizeof(float)),
                dstGapBlks, 0};
            const DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
            DataCopyPad(dst, x[gmChanBase], copy, pad);
        }
    }

    __aicore__ inline void PackInputChunk(uint32_t workerId, uint32_t workerNum, uint32_t slice) {
        const uint32_t batchCount = t.batches;
        const uint32_t totalPos = static_cast<uint32_t>(t.height * t.width);
        const uint32_t c1Total = static_cast<uint32_t>(t.inChannels) / C0H;
        const uint32_t c1Count = c1Total / slices;
        constexpr uint32_t kMaxPosTile = 512;
        constexpr uint32_t kMaxRawPitch = 528;
        const int64_t bcTotal = static_cast<int64_t>(batchCount) * c1Count;
        uint32_t posTile = kMaxPosTile;
        const uint32_t partsPerGroup = bcTotal > 0 ? (workerNum + bcTotal - 1) / bcTotal : 1;
        if (partsPerGroup >= 1) {
            const uint32_t candidate = ((totalPos + partsPerGroup * 16 - 1) / (partsPerGroup * 16)) * 16;
            if (candidate >= 64 && candidate <= kMaxPosTile) posTile = candidate;
        }
        while (posTile > 128 && bcTotal * ((totalPos + posTile - 1) / posTile) < workerNum) {
            posTile >>= 1;
        }
        const uint32_t posTiles = (totalPos + posTile - 1) / posTile;
        const int64_t plane = t.height * t.width;
        const int64_t totalPackTasks = bcTotal * posTiles;
        if (workerId >= totalPackTasks) return;

        constexpr uint32_t rawSlotElems = C0H * kMaxRawPitch;
        constexpr uint32_t packSlotElems = C0H * kMaxPosTile;
        constexpr uint32_t rawF32Bytes = rawSlotElems * sizeof(float);
        constexpr uint32_t rawF16Bytes = rawSlotElems * sizeof(half);
        constexpr uint32_t packF16Bytes = packSlotElems * sizeof(half);
        LocalTensor<float> rawBuf[2] = {
            ub.GetWithOffset<float>(rawSlotElems, 0),
            ub.GetWithOffset<float>(rawSlotElems, rawF32Bytes)
        };
        auto tmpF32 = ub.GetWithOffset<float>(rawSlotElems, 2 * rawF32Bytes);
        auto rawHalf = ub.GetWithOffset<half>(rawSlotElems, 3 * rawF32Bytes);
        LocalTensor<half> packBuf[2] = {
            ub.GetWithOffset<half>(packSlotElems, 3 * rawF32Bytes + rawF16Bytes),
            ub.GetWithOffset<half>(packSlotElems, 3 * rawF32Bytes + rawF16Bytes + packF16Bytes)
        };
        const uint32_t tailLen = totalPos % posTile;
        const bool needZero = (posTile % 128 == 0) || (tailLen != 0 && (((tailLen + 15) / 16 * 16) % 128 == 0)) || (totalPos % 16 != 0);
        if (needZero) {
            Duplicate(rawBuf[0], 0.0f, rawSlotElems);
            Duplicate(rawBuf[1], 0.0f, rawSlotElems);
            PipeBarrier<PIPE_V>();
        }

        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID3);

        const bool planeAligned = (plane % 8 == 0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        IssueInputLoad(rawBuf[0], workerId, bcTotal, c1Count, slice, posTile, totalPos, plane, planeAligned);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        uint32_t iter = 0;
        for (int64_t task = workerId; task < totalPackTasks; task += workerNum, ++iter) {
            const uint32_t slot = iter & 1;
            const TEventID ev = slot ? EVENT_ID1 : EVENT_ID0;
            const TEventID nev = slot ? EVENT_ID0 : EVENT_ID1;
            const int64_t nextTsk = task + workerNum;
            if (nextTsk < totalPackTasks) {
                WaitFlag<HardEvent::V_MTE2>(nev);
                IssueInputLoad(rawBuf[slot ^ 1], nextTsk, bcTotal, c1Count, slice, posTile, totalPos, plane, planeAligned);
                SetFlag<HardEvent::MTE2_V>(nev);
            }

            const uint32_t bc = static_cast<uint32_t>(task % bcTotal);
            const uint32_t batch = bc / c1Count;
            const uint32_t channelBlock = slice * c1Count + bc % c1Count;
            const uint32_t posStart = static_cast<uint32_t>(task / bcTotal) * posTile;
            const uint32_t len = totalPos - posStart < posTile ? totalPos - posStart : posTile;
            const uint32_t posStride = ((len + 15) / 16) * 16;
            const uint16_t bankPad = (posStride % 128 == 0) ? 16 : 0;
            const uint32_t rawPitch = posStride + bankPad;
            const uint32_t rawCount = C0H * rawPitch;

            uint64_t sHalf[16], dHi[16], dLo[16];
            const uint64_t rBase = reinterpret_cast<uint64_t>(rawHalf.GetPhyAddr());
            const uint64_t pHiBase = reinterpret_cast<uint64_t>(packBuf[0].GetPhyAddr());
            const uint64_t pLoBase = reinterpret_cast<uint64_t>(packBuf[1].GetPhyAddr());
            const uint64_t rowBytes = static_cast<uint64_t>(rawPitch) * sizeof(half);
            for (uint32_t i = 0; i < 16; ++i) {
                sHalf[i] = rBase + i * rowBytes;
                dHi[i] = pHiBase + i * 32;
                dLo[i] = pLoBase + i * 32;
            }
            const uint8_t reps = static_cast<uint8_t>(posStride / 16);
            const TransDataTo5HDParams transP{false, false, reps,
                static_cast<uint16_t>(reps == 1 ? 0 : 16), static_cast<uint16_t>(reps == 1 ? 0 : 1)};
            const int64_t dstOff = ((static_cast<int64_t>(batch) * c1Total + channelBlock) * t.packedPlane + posStart) * C0H;

            WaitFlag<HardEvent::MTE2_V>(ev);
            Cast(rawHalf, rawBuf[slot], RoundMode::CAST_RINT, rawCount);
            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
            TransDataTo5HD<half>(dHi, sHalf, transP);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            DataCopy(xpHi[dstOff], packBuf[0], len * C0H);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID2);

            Axpy<float, half>(rawBuf[slot], rawHalf, half(-1.0f), rawCount);
            PipeBarrier<PIPE_V>();
            Cast(rawHalf, rawBuf[slot], RoundMode::CAST_RINT, rawCount);
            SetFlag<HardEvent::V_MTE2>(ev);
            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
            TransDataTo5HD<half>(dLo, sHalf, transP);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
            DataCopy(xpLo[dstOff], packBuf[1], len * C0H);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
        }

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void PackWeights(uint32_t worker, uint32_t workers, uint32_t slice) {
        const uint32_t channelBlock = t.inChannels / C0H / slices;
        const uint32_t c1Base = slice * channelBlock;
        constexpr uint32_t channelPack = 16;
        const uint32_t rawTaps = t.kh * t.kw;
        const uint32_t rawCols = channelPack * rawTaps;
        const uint32_t packedCols = channelPack * 4 * taps;
        const uint32_t rowPitch = rawCols + ((rawCols % 128 == 0) ? 16 : 0);
        const uint32_t rawElems = rowPitch * C0H;
        const uint32_t transElems = (rawCols + 1) * C0H;
        const uint32_t converted = packedCols * C0H;
        const uint32_t rawF32Bytes = rawElems * sizeof(float);
        const uint32_t rawF16Bytes = rawElems * sizeof(half);
        const uint32_t transF16Bytes = ((transElems * sizeof(half) + 31) / 32) * 32;
        const uint32_t convF16Bytes = converted * sizeof(half);

        uint32_t off = 0;
        LocalTensor<float> rawBuf[2] = {
            ub.GetWithOffset<float>(rawElems, off),
            ub.GetWithOffset<float>(rawElems, off + rawF32Bytes)
        };
        off += 2 * rawF32Bytes;
        auto tmpF32 = ub.GetWithOffset<float>(rawElems, off); off += rawF32Bytes;
        auto rawHalf = ub.GetWithOffset<half>(rawElems, off); off += rawF16Bytes;
        auto transHalf = ub.GetWithOffset<half>(transElems, off); off += transF16Bytes;
        LocalTensor<half> packBuf[2] = {
            ub.GetWithOffset<half>(converted, off),
            ub.GetWithOffset<half>(converted, off + convF16Bytes)
        };
        off += 2 * convF16Bytes;
        auto index = ub.GetWithOffset<int32_t>(packedCols + 16, off);
        auto range = index[packedCols];

        const uint32_t groups = t.outChannels / channelPack;
        const uint32_t tasks = groups * channelBlock;
        if (worker >= tasks) return;

        if (rowPitch != rawCols) {
            Duplicate(rawBuf[0], 0.0f, rawElems);
            Duplicate(rawBuf[1], 0.0f, rawElems);
        }
        CreateVecIndex(range, int32_t{0}, 16);
        PipeBarrier<PIPE_V>();
        Muls(range, range, static_cast<int32_t>(rawTaps * 32), 16);
        if (odd) Duplicate(transHalf[rawCols * C0H], half(0), C0H);
        PipeBarrier<PIPE_V>();

        uint32_t offset = 0;
        for (uint32_t r = 0; r < fy; ++r) {
            for (uint32_t q = 0; q < fx; ++q) {
                for (uint32_t py = 0; py < 2; ++py) {
                    for (uint32_t px = 0; px < 2; ++px) {
                        const uint32_t ky = odd ? t.kh - 1 - 2 * r + py : t.kh - 1 - 2 * r - py;
                        const uint32_t kx = odd ? t.kw - 1 - 2 * q + px : t.kw - 1 - 2 * q - px;
                        if (ky >= t.kh || kx >= t.kw) {
                            Duplicate(index[offset], static_cast<int32_t>(rawCols * 32), 16);
                        } else {
                            const int32_t at = (ky * t.kw + kx) * 32;
                            Adds(index[offset], range, at, 16);
                        }
                        offset += 16;
                    }
                }
            }
        }
        PipeBarrier<PIPE_V>();

        uint64_t srcH[16], dstH[16];
        const uint64_t p0 = reinterpret_cast<uint64_t>(rawHalf.GetPhyAddr());
        const uint64_t p1 = reinterpret_cast<uint64_t>(transHalf.GetPhyAddr());
        const uint64_t rowBytesH = static_cast<uint64_t>(rowPitch) * sizeof(half);
        for (uint32_t lane = 0; lane < 16; ++lane) {
            srcH[lane] = p0 + lane * rowBytesH;
            dstH[lane] = p1 + lane * 32;
        }
        const DataCopyParams read{static_cast<uint16_t>(C0H), static_cast<uint16_t>(rawCols / 8),
            static_cast<uint16_t>((t.outChannels - channelPack) * rawTaps / 8),
            static_cast<uint16_t>((rowPitch - rawCols) / 8)};
        const int64_t channelStride = static_cast<int64_t>(C0H) * t.outChannels * rawTaps;
        const uint32_t groupStride = channelPack * rawTaps;
        const uint8_t transReps = static_cast<uint8_t>(rawCols / 16);
        const uint8_t gatherReps = static_cast<uint8_t>(packedCols / 8);

        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID3);

        const uint32_t first = c1Base + worker % channelBlock;
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        DataCopy(rawBuf[0], w[first * channelStride + (worker / channelBlock) * groupStride], read);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        uint32_t iter = 0;
        for (uint32_t job = worker; job < tasks; job += workers, ++iter) {
            const uint32_t ci = c1Base + job % channelBlock;
            const uint32_t co = (job / channelBlock) * channelPack;
            const uint32_t slot = iter & 1;
            const TEventID ev = slot ? EVENT_ID1 : EVENT_ID0;
            const TEventID nev = slot ? EVENT_ID0 : EVENT_ID1;
            const uint32_t next = job + workers;
            if (next < tasks) {
                WaitFlag<HardEvent::V_MTE2>(nev);
                DataCopy(rawBuf[slot ^ 1],
                    w[(c1Base + next % channelBlock) * channelStride + (next / channelBlock) * groupStride], read);
                SetFlag<HardEvent::MTE2_V>(nev);
            }

            const uint32_t flattenedK = ci * taps * C0H;
            const int64_t wTile = static_cast<int64_t>(co / n) * t.inChannels * taps * cubeN;
            const uint32_t to = flattenedK * cubeN + (co % n) * 4 * C0H;
            const DataCopyParams writeP{static_cast<uint16_t>(taps),
                static_cast<uint16_t>(channelPack * 4), 0,
                static_cast<uint16_t>((n - channelPack) * 4)};

            WaitFlag<HardEvent::MTE2_V>(ev);
            Cast(rawHalf, rawBuf[slot], RoundMode::CAST_RINT, rawElems);
            PipeBarrier<PIPE_V>();
            TransDataTo5HD<half>(dstH, srcH, {false, false, transReps, 16, 1});
            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
            Gatherb(packBuf[0].ReinterpretCast<uint16_t>(), transHalf.ReinterpretCast<uint16_t>(),
                index.ReinterpretCast<uint32_t>(), gatherReps, {1, 8});
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            DataCopy(wpHi[wTile + to], packBuf[0], writeP);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID2);

            Axpy<float, half>(rawBuf[slot], rawHalf, half(-1.0f), rawElems);
            PipeBarrier<PIPE_V>();
            Cast(rawHalf, rawBuf[slot], RoundMode::CAST_RINT, rawElems);
            SetFlag<HardEvent::V_MTE2>(ev);
            PipeBarrier<PIPE_V>();
            TransDataTo5HD<half>(dstH, srcH, {false, false, transReps, 16, 1});
            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
            Gatherb(packBuf[1].ReinterpretCast<uint16_t>(), transHalf.ReinterpretCast<uint16_t>(),
                index.ReinterpretCast<uint32_t>(), gatherReps, {1, 8});
            SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
            DataCopy(wpLo[wTile + to], packBuf[1], writeP);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
        }

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Store(const Band& tile, uint32_t core, uint32_t sub, uint32_t i, bool ack) {
        const uint32_t ch = n / 2;
        const uint32_t copies = 4 * tile.m * ch;
        const uint32_t rawMax = 4 * t.mTile * ch + 64;
        const uint32_t firstY = odd || tile.row == 0 ? 2 * tile.row : 2 * tile.row - 1;
        const uint32_t end = tile.row + tile.rows;
        const uint32_t lastY = odd ? 2 * end : (end > t.height ? t.oh : 2 * end - 1);
        const uint32_t ow = t.ow, rows = lastY - firstY;
        const uint32_t rowPad = (16 - ow % 16) % 16;
        const uint32_t pitch = rows * ow + rowPad;
        const uint32_t phase = tile.m * 16;
        auto raw = ub.GetWithOffset<T>(rawMax, 0);
        auto output = ub.GetWithOffset<T>(ch * pitch, rawMax * sizeof(T));
        CrossCoreWaitFlag<2>(i & 1);
        DataCopy(raw, z[OutputSlot(core, i & 1) + sub * copies], copies);
        if (ack) CrossCoreSetFlag<2, PIPE_MTE2>(2 + (i & 1));
        BandSync<HardEvent::MTE2_V>();
        const uint8_t reps = (ow + 15) / 16;
        for (uint32_t g = 0; g < ch / 16; ++g) {
            for (uint32_t row = 0; row < rows; ++row) {
                const uint32_t yy = firstY + row;
                const uint32_t py = yy & 1;
                const uint32_t iy = (yy + (odd ? 0 : py)) / 2 - tile.row;
                const uint32_t base = (4 * g + 2 * py) * phase + iy * virtualW * 16;
                const uint64_t s0 = reinterpret_cast<uint64_t>(raw[base].GetPhyAddr());
                const uint64_t s1 = reinterpret_cast<uint64_t>(raw[base + phase + (odd ? 0 : 16)].GetPhyAddr());
                const uint64_t d0 = reinterpret_cast<uint64_t>(output[g * 16 * pitch + row * ow].GetPhyAddr());
                uint64_t src[16], dst[16];
                for (uint32_t col = 0; col < 8; ++col) {
                    src[2 * col] = s0 + col * 64;
                    src[2 * col + 1] = s1 + col * 64;
                    dst[2 * col] = d0 + col * pitch * 4;
                    dst[2 * col + 1] = d0 + col * pitch * 4 + 32;
                }
                TransDataTo5HD<T>(dst, src, {false, false, reps, static_cast<uint16_t>(reps > 1 ? 2 : 0),
                                                             static_cast<uint16_t>(reps > 1 ? 16 : 0)});
                for (uint32_t k = 0; k < 16; ++k) {
                    src[k] += 32;
                    dst[k] += 8 * pitch * 4;
                }
                TransDataTo5HD<T>(dst, src, {false, false, reps, static_cast<uint16_t>(reps > 1 ? 2 : 0),
                                                             static_cast<uint16_t>(reps > 1 ? 16 : 0)});
                if (rowPad) PipeBarrier<PIPE_V>();
            }
        }
        BandSync<HardEvent::V_MTE3>();
        const uint32_t plane = t.oh * ow;
        const int64_t off = (static_cast<int64_t>(tile.batch) * t.outChannels + tile.co + sub * ch) * plane + firstY * ow;
        DataCopyPad(y[off], output, {static_cast<uint16_t>(ch), static_cast<uint32_t>(rows * ow * 4),
            rowPad / 8, (plane - rows * ow) * 4, 0});
        BandSync<HardEvent::MTE3_V>();
        BandSync<HardEvent::V_MTE2>();
    }

public:
    __aicore__ inline void Run(GM_ADDR xx, GM_ADDR ww, GM_ADDR yy, GM_ADDR wk, const ConvTranspose2DPlan& td) {
        Bind(wk, td);
        x.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(xx));
        w.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ww));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(yy));
        pipe.InitBuffer(ub, kPhaseUbBytes);
        const uint32_t id = GetBlockIdx(), core = id / 2, sub = id & 1;
        const uint32_t workers = 2 * t.cubeCores;
        // Partition AIV workers between W and X proportionally so both finish simultaneously.
        const uint32_t wWork = static_cast<uint32_t>(t.outChannels * t.kh * t.kw) * 2;
        const uint32_t xWork = static_cast<uint32_t>(t.batches * t.height * t.width);
        uint32_t wWorkers = (workers * wWork + (wWork + xWork) / 2) / (wWork + xWork);
        if (wWorkers < 8) wWorkers = 8;
        if (wWorkers > workers - 8) wWorkers = workers - 8;
        const uint32_t xWorkers = workers - wWorkers;
        for (uint32_t slice = 0; slice < slices; ++slice) {
            if (id < wWorkers) {
                PackWeights(id, wWorkers, slice);
            } else {
                PackInputChunk(id - wWorkers, xWorkers, slice);
            }
            CrossCoreSetFlag<0, PIPE_MTE3>(8);
            CrossCoreWaitFlag<0>(8);
            CrossCoreSetFlag<2, PIPE_MTE3>(9);
        }
        uint32_t iter = 0;
        for (uint32_t j = core; j < Tasks(); j += t.cubeCores, ++iter) {
            Store(Describe(j), core, sub, iter, j + 2 * t.cubeCores < Tasks());
        }
    }
};

class Cube : private Plan {
    static constexpr uint16_t kStep = 64;
    static constexpr TEventID kInputHeadEv0 = EVENT_ID2;
    static constexpr TEventID kInputTailEv0 = EVENT_ID3;
    TPipe pipe;
    TBuf<TPosition::A1> a1HiBuf0, a1LoBuf0, a1HiBuf1, a1LoBuf1;
    TBuf<TPosition::A2> a2Buf0, a2Buf1;
    TBuf<TPosition::B1> b1HiBuf0, b1LoBuf0, b1HiBuf1, b1LoBuf1;
    TBuf<TPosition::B2> b2Buf0, b2Buf1;
    TBuf<TPosition::CO1> cBuf;
    TBuf<TPosition::C1> b1Bias;
    TBuf<TPosition::C2> bt;

    template<bool Slot>
    __aicore__ inline void LoadWeightStep(int64_t from, uint32_t elems) {
        constexpr TEventID ev = Slot ? EVENT_ID1 : EVENT_ID0;
        const auto b1Hi = (Slot ? b1HiBuf1 : b1HiBuf0).Get<half>();
        const auto b1Lo = (Slot ? b1LoBuf1 : b1LoBuf0).Get<half>();
        WaitFlag<HardEvent::MTE1_MTE2>(ev);
        DataCopy(b1Hi, wpHi[from], elems);
        DataCopy(b1Lo, wpLo[from], elems);
        SetFlag<HardEvent::MTE2_MTE1>(ev);
    }

    template<bool First, bool Last>
    __aicore__ inline void IssueMmad(const LocalTensor<float>& acc,
                                     const LocalTensor<half>& a2,
                                     const LocalTensor<half>& b2,
                                     uint16_t m, uint16_t kLen) {
        MmadParams mm{};
        mm.m = m;
        mm.n = cubeN;
        mm.k = kLen;
        mm.unitFlag = Last ? 3 : 2;
        mm.cmatrixSource = First && t.hasBias;
        mm.cmatrixInitVal = First && !t.hasBias;
        if constexpr (First) {
            if (t.hasBias) Mmad(acc, a2, b2, bt.Get<float>(), mm);
            else Mmad(acc, a2, b2, mm);
        } else {
            Mmad(acc, a2, b2, mm);
        }
    }

    template<bool WSlot, bool HiIs1, bool FirstLoad3D, bool FirstMmad, bool LastMmad>
    __aicore__ inline void SplitStep(const LocalTensor<half>& a1Hi, const LocalTensor<half>& a1Lo,
                                     const LocalTensor<float>& acc,
                                     LoadData3DParamsV2<half>& load,
                                     uint32_t kInSlice, uint16_t m, uint16_t kLen,
                                     bool checkTail, uint32_t headK,
                                     bool doPrefetchW, int64_t nextWFrom, uint32_t nextWElems) {
        constexpr TEventID wEv = WSlot ? EVENT_ID1 : EVENT_ID0;
        constexpr TEventID evHiB = HiIs1 ? EVENT_ID7 : EVENT_ID6;
        constexpr TEventID evLoB = HiIs1 ? EVENT_ID6 : EVENT_ID7;
        const auto b1Hi = (WSlot ? b1HiBuf1 : b1HiBuf0).Get<half>();
        const auto b1Lo = (WSlot ? b1LoBuf1 : b1LoBuf0).Get<half>();
        const auto a2Hi = a2Buf0.Get<half>();
        const auto a2Lo = a2Buf1.Get<half>();
        const auto b2Hi = (HiIs1 ? b2Buf1 : b2Buf0).Get<half>();
        const auto b2Lo = (HiIs1 ? b2Buf0 : b2Buf1).Get<half>();

        if (doPrefetchW) LoadWeightStep<!WSlot>(nextWFrom, nextWElems);

        WaitFlag<HardEvent::MTE2_MTE1>(wEv);
        if (checkTail && kInSlice == headK) WaitFlag<HardEvent::MTE2_MTE1>(kInputTailEv0);

        LoadData2DParams ldB{};
        ldB.srcStride = 1;
        ldB.repeatTimes = static_cast<uint8_t>((kLen / C0H) * (cubeN / 16));

        // 1. Load A_hi + B_hi
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::M_MTE1>(evHiB);
        load.kExtension = kLen;
        load.kStartPt = kInSlice;
        if constexpr (FirstLoad3D) LoadData(a2Hi, a1Hi, load);
        else LoadData<half, kReuseLoad3dParams>(a2Hi, a1Hi, load);
        LoadData(b2Hi, b1Hi, ldB);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID4);
        SetFlag<HardEvent::MTE1_M>(evHiB);

        // 2. M1: A_hi * B_hi
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID4);
        WaitFlag<HardEvent::MTE1_M>(evHiB);
        IssueMmad<FirstMmad, false>(acc, a2Hi, b2Hi, m, kLen);

        // 3. Load B_lo (overlaps M1) -> immediately free b1[WSlot]!
        WaitFlag<HardEvent::M_MTE1>(evLoB);
        LoadData(b2Lo, b1Lo, ldB);
        SetFlag<HardEvent::MTE1_M>(evLoB);
        SetFlag<HardEvent::MTE1_MTE2>(wEv);

        // 4. M2: A_hi * B_lo
        WaitFlag<HardEvent::MTE1_M>(evLoB);
        IssueMmad<false, false>(acc, a2Hi, b2Lo, m, kLen);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
        SetFlag<HardEvent::M_MTE1>(evLoB);

        // 5. Load A_lo (overlaps M2)
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
        LoadData<half, kReuseLoad3dParams>(a2Lo, a1Lo, load);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID5);

        // 6. M3: A_lo * B_hi
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID5);
        IssueMmad<false, LastMmad>(acc, a2Lo, b2Hi, m, kLen);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
        SetFlag<HardEvent::M_MTE1>(evHiB);
    }

public:
    __aicore__ inline void Run(GM_ADDR bb, GM_ADDR wk, const ConvTranspose2DPlan& td) {
        Bind(wk, td);
        const uint32_t core = GetBlockIdx();
        const uint32_t fullK = taps * t.inChannels;
        const uint32_t c1H = t.inChannels / C0H / slices;
        const uint32_t sliceK = fullK / slices;
        const uint32_t tasks = Tasks();
        const uint32_t aSliceElems = (t.rowTile + fy - 1) * width * (t.inChannels / slices);
        const bool doubleA = (slices == 2) && (4 * aSliceElems * sizeof(half) + 4 * kStep * cubeN * sizeof(half) + 16 * 1024 <= 512 * 1024);
        const uint32_t cSlots = slot * 4 <= 64 * 1024 && tasks > t.cubeCores ? 2 : 1;

        pipe.InitBuffer(a1HiBuf0, aSliceElems * sizeof(half));
        pipe.InitBuffer(a1LoBuf0, aSliceElems * sizeof(half));
        if (doubleA) {
            pipe.InitBuffer(a1HiBuf1, aSliceElems * sizeof(half));
            pipe.InitBuffer(a1LoBuf1, aSliceElems * sizeof(half));
        }
        pipe.InitBuffer(b1HiBuf0, kStep * cubeN * sizeof(half));
        pipe.InitBuffer(b1LoBuf0, kStep * cubeN * sizeof(half));
        pipe.InitBuffer(b1HiBuf1, kStep * cubeN * sizeof(half));
        pipe.InitBuffer(b1LoBuf1, kStep * cubeN * sizeof(half));
        pipe.InitBuffer(a2Buf0, t.mTile * kStep * sizeof(half));
        pipe.InitBuffer(a2Buf1, t.mTile * kStep * sizeof(half));
        pipe.InitBuffer(b2Buf0, kStep * cubeN * sizeof(half));
        pipe.InitBuffer(b2Buf1, kStep * cubeN * sizeof(half));
        pipe.InitBuffer(cBuf, cSlots * slot * sizeof(float));

        GlobalTensor<float> bias;
        if (t.hasBias) {
            bias.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bb));
            pipe.InitBuffer(b1Bias, n * sizeof(float));
            pipe.InitBuffer(bt, cubeN * sizeof(float));
        }

        const int32_t left = (t.kw - 1 - t.pad) / 2;
        const int32_t top = (t.kh - 1 - t.pad) / 2;
        if (slices == 1) CrossCoreWaitFlag<2>(9);

        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE1_MTE2>(kInputHeadEv0);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID7);

        uint32_t iter = 0;
        for (uint32_t j = core; j < tasks; j += t.cubeCores, ++iter) {
            const auto tile = Describe(j);
            const uint32_t cSlot = iter & (cSlots - 1);
            const auto cEvent = static_cast<TEventID>(cSlot);
            if (iter >= 2) CrossCoreWaitFlag<2>(2 + (iter & 1));
            const int64_t xAt = (static_cast<int64_t>(tile.batch) * (t.inChannels / C0H) * t.packedPlane + tile.inRow * width) * C0H;
            if (t.hasBias) {
                if (iter) BandSync<HardEvent::M_MTE1>(EVENT_ID3);
                DataCopy(b1Bias.Get<float>(), bias[tile.co], n);
                BandSync<HardEvent::MTE2_MTE1>(EVENT_ID3);
                for (uint32_t group = 0; group < n / 16; ++group) {
                    for (uint32_t p = 0; p < 4; ++p) {
                        DataCopy(bt.Get<float>()[(group * 4 + p) * 16], b1Bias.Get<float>()[group * 16], {1, 1, 0, 0});
                    }
                }
                BandSync<HardEvent::MTE1_M>(EVENT_ID3);
            }
            LoadData3DParamsV2<half> load{};
            load.l1H = tile.inRows;
            load.l1W = width;
            load.channelSize = t.inChannels / slices;
            load.mExtension = tile.alignedM;
            load.strideH = load.strideW = 1;
            load.dilationFilterH = load.dilationFilterW = 1;
            load.filterH = fy;
            load.filterW = fx;
            load.padList[0] = left;
            load.padList[1] = fx - left - odd;
            load.padList[2] = tile.inRow + top - tile.row;
            load.padList[3] = static_cast<int32_t>(tile.row + (tile.alignedM - 1) / virtualW + fy) -
                top - tile.inRow - tile.inRows;

            const int64_t wAt = static_cast<int64_t>(tile.co / n) * fullK * cubeN;
            const auto acc = cBuf.Get<float>()[cSlot * slot];
            if (iter >= cSlots) WaitFlag<HardEvent::FIX_M>(cEvent);

            const uint16_t liveBlks = static_cast<uint16_t>(tile.inRows * width);
            const uint16_t xGap = static_cast<uint16_t>(t.packedPlane - liveBlks);
            const uint16_t headC1 = static_cast<uint16_t>(c1H / 2);
            const uint16_t tailC1 = static_cast<uint16_t>(c1H - headC1);
            const uint32_t headK = static_cast<uint32_t>(headC1) * C0H * taps;
            const bool splitHeadTail = (headC1 > 0 && tailC1 > 0 && headK % kStep == 0);

            const uint32_t k0Len = sliceK < kStep ? sliceK : kStep;
            bool prefetchedSlice1 = false;
            for (uint32_t slice = 0; slice < slices; ++slice) {
                const bool useA1 = doubleA && (slice & 1);
                const auto a1Hi = (useA1 ? a1HiBuf1 : a1HiBuf0).Get<half>();
                const auto a1Lo = (useA1 ? a1LoBuf1 : a1LoBuf0).Get<half>();
                const uint32_t startK = slice * sliceK;
                const int64_t xSlice = xAt + static_cast<int64_t>(slice) * c1H * t.packedPlane * C0H;

                if (!prefetchedSlice1) {
                    if (slices > 1) CrossCoreWaitFlag<2>(9);
                    if (!useA1) WaitFlag<HardEvent::MTE1_MTE2>(kInputHeadEv0);
                    // Load first weight step + head of A1 FIRST so Cube starts immediately!
                    LoadWeightStep<false>(wAt + static_cast<int64_t>(startK) * cubeN, k0Len * cubeN);
                    if (splitHeadTail) {
                        DataCopy(a1Hi, xpHi[xSlice], {headC1, liveBlks, xGap, 0});
                        DataCopy(a1Lo, xpLo[xSlice], {headC1, liveBlks, xGap, 0});
                        SetFlag<HardEvent::MTE2_MTE1>(kInputHeadEv0);
                        const int64_t tailSrc = xSlice + static_cast<int64_t>(headC1) * t.packedPlane * C0H;
                        const uint32_t tailDst = static_cast<uint32_t>(headC1) * liveBlks * C0H;
                        DataCopy(a1Hi[tailDst], xpHi[tailSrc], {tailC1, liveBlks, xGap, 0});
                        DataCopy(a1Lo[tailDst], xpLo[tailSrc], {tailC1, liveBlks, xGap, 0});
                        SetFlag<HardEvent::MTE2_MTE1>(kInputTailEv0);
                    } else {
                        DataCopy(a1Hi, xpHi[xSlice], {static_cast<uint16_t>(c1H), liveBlks, xGap, 0});
                        DataCopy(a1Lo, xpLo[xSlice], {static_cast<uint16_t>(c1H), liveBlks, xGap, 0});
                        SetFlag<HardEvent::MTE2_MTE1>(kInputHeadEv0);
                    }
                }
                WaitFlag<HardEvent::MTE2_MTE1>(kInputHeadEv0);

                // sliceK is an even multiple of kStep (e.g. 512 = 8 * 64) when slices == 2 or fullK >= 128.
                uint32_t stepIdx = 0;
                for (uint32_t kInSlice = 0; kInSlice < sliceK; kInSlice += kStep, ++stepIdx) {
                    const uint16_t kLen = static_cast<uint16_t>(sliceK - kInSlice < kStep ? sliceK - kInSlice : kStep);
                    const uint32_t nextKInSlice = kInSlice + kLen;
                    const bool hasNextK = nextKInSlice < sliceK;
                    const uint32_t nextKLen = hasNextK ? (sliceK - nextKInSlice < kStep ? sliceK - nextKInSlice : kStep) : 0;
                    const int64_t nextWFrom = wAt + static_cast<int64_t>(startK + nextKInSlice) * cubeN;
                    const bool isFirst3D = (kInSlice == 0);
                    const bool isFirstM = (slice == 0 && kInSlice == 0);
                    const bool isLastM = (slice + 1 == slices && !hasNextK);
                    if (!hasNextK && slice + 1 < slices && doubleA && ((stepIdx & 1) == 1)) {
                        // Overlap slice 1's first weight + A1 load behind slice 0's final step!
                        CrossCoreWaitFlag<2>(9);
                        LoadWeightStep<false>(wAt + static_cast<int64_t>(sliceK) * cubeN, k0Len * cubeN);
                        const auto nextA1Hi = a1HiBuf1.Get<half>();
                        const auto nextA1Lo = a1LoBuf1.Get<half>();
                        const int64_t nextXSlice = xAt + static_cast<int64_t>(c1H) * t.packedPlane * C0H;
                        if (splitHeadTail) {
                            DataCopy(nextA1Hi, xpHi[nextXSlice], {headC1, liveBlks, xGap, 0});
                            DataCopy(nextA1Lo, xpLo[nextXSlice], {headC1, liveBlks, xGap, 0});
                            SetFlag<HardEvent::MTE2_MTE1>(kInputHeadEv0);
                            const int64_t tailSrc = nextXSlice + static_cast<int64_t>(headC1) * t.packedPlane * C0H;
                            const uint32_t tailDst = static_cast<uint32_t>(headC1) * liveBlks * C0H;
                            DataCopy(nextA1Hi[tailDst], xpHi[tailSrc], {tailC1, liveBlks, xGap, 0});
                            DataCopy(nextA1Lo[tailDst], xpLo[tailSrc], {tailC1, liveBlks, xGap, 0});
                            SetFlag<HardEvent::MTE2_MTE1>(kInputTailEv0);
                        } else {
                            DataCopy(nextA1Hi, xpHi[nextXSlice], {static_cast<uint16_t>(c1H), liveBlks, xGap, 0});
                            DataCopy(nextA1Lo, xpLo[nextXSlice], {static_cast<uint16_t>(c1H), liveBlks, xGap, 0});
                            SetFlag<HardEvent::MTE2_MTE1>(kInputHeadEv0);
                        }
                        prefetchedSlice1 = true;
                    }
                    if ((stepIdx & 1) == 0) {
                        if (isFirstM && isLastM) {
                            SplitStep<false, false, true, true, true>(a1Hi, a1Lo, acc, load, kInSlice, tile.alignedM, kLen, splitHeadTail, headK, hasNextK, nextWFrom, nextKLen * cubeN);
                        } else if (isFirstM) {
                            SplitStep<false, false, true, true, false>(a1Hi, a1Lo, acc, load, kInSlice, tile.alignedM, kLen, splitHeadTail, headK, hasNextK, nextWFrom, nextKLen * cubeN);
                        } else if (isFirst3D) {
                            SplitStep<false, false, true, false, false>(a1Hi, a1Lo, acc, load, kInSlice, tile.alignedM, kLen, splitHeadTail, headK, hasNextK, nextWFrom, nextKLen * cubeN);
                        } else if (isLastM) {
                            SplitStep<false, false, false, false, true>(a1Hi, a1Lo, acc, load, kInSlice, tile.alignedM, kLen, splitHeadTail, headK, hasNextK, nextWFrom, nextKLen * cubeN);
                        } else {
                            SplitStep<false, false, false, false, false>(a1Hi, a1Lo, acc, load, kInSlice, tile.alignedM, kLen, splitHeadTail, headK, hasNextK, nextWFrom, nextKLen * cubeN);
                        }
                    } else {
                        if (isLastM) {
                            SplitStep<true, true, false, false, true>(a1Hi, a1Lo, acc, load, kInSlice, tile.alignedM, kLen, splitHeadTail, headK, hasNextK, nextWFrom, nextKLen * cubeN);
                        } else {
                            SplitStep<true, true, false, false, false>(a1Hi, a1Lo, acc, load, kInSlice, tile.alignedM, kLen, splitHeadTail, headK, hasNextK, nextWFrom, nextKLen * cubeN);
                        }
                    }
                }
                if (!useA1) SetFlag<HardEvent::MTE1_MTE2>(kInputHeadEv0);
            }

            const FixpipeParamsV220 fix{static_cast<uint16_t>(cubeN), static_cast<uint16_t>(tile.m),
                static_cast<uint16_t>(tile.alignedM), 2 * tile.m, false, QuantMode_t::NoQuant, 0, 1, 0, 0, 3};
            Fixpipe<T, float, CFG_NZ>(z[OutputSlot(core, iter & 1)], acc, fix);
            SetFlag<HardEvent::FIX_M>(cEvent);
            CrossCoreSetFlag<2, PIPE_FIX>(iter & 1);
        }
        if (iter) WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        if (cSlots == 2 && iter > 1) WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE1_MTE2>(kInputHeadEv0);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID7);
    }
};

__aicore__ inline void Run(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR wk,
                           const ConvTranspose2DPlan& td) {
    if ASCEND_IS_AIV {
        Vector op;
        op.Run(x, w, y, wk, td);
    } else {
        Cube op;
        op.Run(b, wk, td);
    }
}
}
#endif  // CANNJUDGE_PRIVATE_112695097E90C76E292F_H
#ifndef CANNJUDGE_PRIVATE_0D48227EC43A4F397B77_H
#define CANNJUDGE_PRIVATE_0D48227EC43A4F397B77_H
template<uint16_t channels>
class ResidentSplitFullWeightVector : private ResidentSplitStreamWorkspace {
    TPipe pipe;
    TBuf<TPosition::VECCALC> ub;
    GlobalTensor<float> x, w, y;

    __aicore__ inline void SplitFloatToHalf(const LocalTensor<half>& hi,
                                            const LocalTensor<half>& lo,
                                            const LocalTensor<float>& src,
                                            const LocalTensor<float>& tmp,
                                            uint32_t count) {
        Cast(hi, src, RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_V>();
        Axpy<float, half>(src, hi, half(-1.0f), count);
        PipeBarrier<PIPE_V>();
        Cast(lo, src, RoundMode::CAST_RINT, count);
    }

    template<uint32_t Tap, uint32_t Slot>
    __aicore__ inline void TapOffsets(LocalTensor<int32_t> offsets, LocalTensor<int32_t> cols) {
#pragma unroll
        for (uint32_t n = 0; n < channels / C0H; ++n) {
            Adds(offsets[((channels / C0H) * Slot + n) * 16], cols, static_cast<int32_t>((Tap + n * 16 * 9) * 32), 16);
        }
    }

    __aicore__ inline void PackWeightChannelBlock(uint32_t group, uint32_t groups) {
        constexpr uint32_t taps = 9;
        constexpr uint32_t row = channels * taps, elems = C0H * row;
        constexpr uint32_t rawBytes = elems * sizeof(float), halfBytes = elems * sizeof(half);
        const auto raw = ub.GetWithOffset<float>(elems, 0);
        const auto tmp = ub.GetWithOffset<float>(elems, rawBytes);
        const auto hi = ub.GetWithOffset<half>(elems, 2 * rawBytes);
        const auto lo = ub.GetWithOffset<half>(elems, 2 * rawBytes + halfBytes);
        const auto transHi = ub.GetWithOffset<half>(elems, 3 * rawBytes);
        const auto transLo = ub.GetWithOffset<half>(elems, 3 * rawBytes + halfBytes);
        const auto packedHi = ub.GetWithOffset<half>(elems, 0);
        const auto packedLo = ub.GetWithOffset<half>(elems, halfBytes);
        const auto offsets = ub.GetWithOffset<int32_t>(row, 4 * rawBytes);
        const auto cols = ub.GetWithOffset<int32_t>(16, 4 * rawBytes + row * sizeof(int32_t));
        DataCopy(raw, w[group * elems], elems);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        CreateVecIndex(cols, int32_t{0}, 16);
        PipeBarrier<PIPE_V>();
        Muls(cols, cols, int32_t{taps * 32}, 16);
        PipeBarrier<PIPE_V>();
        TapOffsets<4, 0>(offsets, cols);
        TapOffsets<5, 1>(offsets, cols);
        TapOffsets<3, 2>(offsets, cols);
        TapOffsets<7, 3>(offsets, cols);
        TapOffsets<1, 4>(offsets, cols);
        TapOffsets<8, 5>(offsets, cols);
        TapOffsets<6, 6>(offsets, cols);
        TapOffsets<2, 7>(offsets, cols);
        TapOffsets<0, 8>(offsets, cols);
        const auto srcHi = reinterpret_cast<uint64_t>(hi.GetPhyAddr());
        const auto srcLo = reinterpret_cast<uint64_t>(lo.GetPhyAddr());
        const auto dstHi = reinterpret_cast<uint64_t>(transHi.GetPhyAddr());
        const auto dstLo = reinterpret_cast<uint64_t>(transLo.GetPhyAddr());
        uint64_t a[16], b[16], c[16], d[16];
#pragma unroll
        for (uint32_t i = 0; i < 16; ++i) {
            a[i] = srcHi + i * row * sizeof(half);
            b[i] = srcLo + i * row * sizeof(half);
            c[i] = dstHi + i * 32;
            d[i] = dstLo + i * 32;
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        SplitFloatToHalf(hi, lo, raw, tmp, elems);
        PipeBarrier<PIPE_V>();
        TransDataTo5HD<half>(c, a, {false, false, row / 16, 16, 1});
        TransDataTo5HD<half>(d, b, {false, false, row / 16, 16, 1});
        PipeBarrier<PIPE_V>();
        const auto index = offsets.ReinterpretCast<uint32_t>();
        Gatherb(packedHi.ReinterpretCast<uint16_t>(), transHi.ReinterpretCast<uint16_t>(), index, 2 * row / 16, {1, 8});
        Gatherb(packedLo.ReinterpretCast<uint16_t>(), transLo.ReinterpretCast<uint16_t>(), index, 2 * row / 16, {1, 8});
        PhaseSync<HardEvent::V_MTE3>(EVENT_ID0);

        constexpr uint32_t unit = (channels / C0H) * kFractalElemsH;
        const uint32_t evenHi = 0, evenLo = 3 * groups;
        const uint32_t oddHi = 6 * groups, oddLo = 12 * groups;
        DataCopy(wpHi[(evenHi + group) * unit], packedHi, unit);
        DataCopy(wpHi[(evenHi + groups + 2 * group) * unit], packedHi[unit], 2 * unit);
        DataCopy(wpHi[(evenLo + group) * unit], packedLo, unit);
        DataCopy(wpHi[(evenLo + groups + 2 * group) * unit], packedLo[unit], 2 * unit);
        DataCopy(wpHi[(oddHi + 2 * group) * unit], packedHi[3 * unit], 2 * unit);
        DataCopy(wpHi[(oddHi + 2 * groups + 4 * group) * unit], packedHi[5 * unit], 4 * unit);
        DataCopy(wpHi[(oddLo + 2 * group) * unit], packedLo[3 * unit], 2 * unit);
        DataCopy(wpHi[(oddLo + 2 * groups + 4 * group) * unit], packedLo[5 * unit], 4 * unit);
    }

    static constexpr uint32_t kPackPositions = 496;
    static constexpr uint32_t kRawPositions = kPackPositions + 16;

    struct PackWindow {
        uint32_t firstBatch, firstPos, headPos, headParts, bodyParts, bodyBatches, tailPos;
        uint32_t posTile, plane, groups;
    };

    struct InputTile {
        uint32_t batch, group, pos, len, pitch;
    };

    __aicore__ inline InputTile DescribeInput(const PackWindow& win, uint32_t task) {
        const uint32_t group = task % win.groups;
        uint32_t part = task / win.groups;
        uint32_t batch = win.firstBatch;
        uint32_t first = win.firstPos;
        uint32_t live = win.headPos;
        if (part >= win.headParts) {
            part -= win.headParts;
            batch += 1 + part / win.bodyParts;
            first = 0;
            live = batch <= win.firstBatch + win.bodyBatches ? win.plane : win.tailPos;
            part %= win.bodyParts;
        }
        const uint32_t pos = part * win.posTile;
        const uint32_t len = live - pos < win.posTile ? live - pos : win.posTile;
        return {batch, group, first + pos, len, len + (len % 128 == 0 ? 16 : 0)};
    }

    __aicore__ inline void FetchInput(const LocalTensor<float>& raw, const InputTile& tile,
                                     uint32_t plane) {
        const int64_t batchGroup = static_cast<int64_t>(tile.batch) * t.inChannels + tile.group * C0H;
        if (t.alignedPhase) {
            const uint32_t logical = t.alignedPhase, inputPlane = t.height * logical;
            const int64_t from = batchGroup * inputPlane + tile.pos / t.width * logical;
            LoadResidentPaddedRows(raw, x, from, inputPlane, logical, t.width, tile.len / t.width,
                                   tile.pitch, C0H);
        } else {
            DataCopy(raw, x[batchGroup * plane + tile.pos], {C0H, static_cast<uint16_t>(tile.len / 8),
                static_cast<uint16_t>((plane - tile.len) / 8), static_cast<uint16_t>((tile.pitch - tile.len) / 8)});
        }
    }

    __aicore__ inline void PackInputWindow(uint32_t begin, uint32_t end, uint32_t id, uint32_t workers) {
        if (begin >= end || id >= workers) return;
        const uint32_t height = t.height, width = t.width, plane = height * width;
        const uint32_t groups = t.inChannels / C0H;
        const uint32_t headRows = end - begin < height - begin % height ? end - begin : height - begin % height;
        const uint32_t headPos = headRows * width;
        const uint32_t bodyBatches = (end - begin - headRows) / height;
        const uint32_t tailPos = (end - begin - headRows) % height * width;
        uint32_t posTile = kPackPositions;
        if (t.alignedPhase) {
            posTile = kPackPositions / width * width;
        } else if (!bodyBatches && !tailPos) {
            const uint32_t parts = (headPos + posTile - 1) / posTile;
            uint32_t best = (parts * groups + workers - 1) / workers * posTile;
            for (uint32_t n = parts; n <= parts + 4; ++n) {
                const uint32_t span = (headPos + 16 * n - 1) / (16 * n) * 16;
                const uint32_t count = (headPos + span - 1) / span;
                const uint32_t cost = (count * groups + workers - 1) / workers * span;
                if (cost < best) {
                    best = cost;
                    posTile = span;
                }
            }
        }
        const PackWindow win{begin / height, begin % height * width, headPos,
            (headPos + posTile - 1) / posTile, (plane + posTile - 1) / posTile,
            bodyBatches, tailPos, posTile, plane, groups};
        const uint32_t tasks = groups * (win.headParts + bodyBatches * win.bodyParts +
            (tailPos + posTile - 1) / posTile);
        if (id >= tasks) return;

        constexpr uint32_t rawElements = C0H * kRawPositions;
        constexpr uint32_t rawBytes = rawElements * sizeof(float);
        constexpr uint32_t halfBytes = rawElements * sizeof(half);
        constexpr uint32_t pairElements = 2 * C0H * kPackPositions;
        constexpr uint32_t pairBytes = pairElements * sizeof(half);
        LocalTensor<float> raw[2] = {ub.GetWithOffset<float>(rawElements, 0),
                                      ub.GetWithOffset<float>(rawElements, rawBytes)};
        const auto scratch = ub.GetWithOffset<float>(rawElements, 2 * rawBytes);
        const auto halfTile = ub.GetWithOffset<half>(rawElements, 3 * rawBytes);
        LocalTensor<half> packed[2] = {
            ub.GetWithOffset<half>(pairElements, 3 * rawBytes + halfBytes),
            ub.GetWithOffset<half>(pairElements, 3 * rawBytes + halfBytes + pairBytes)};
        static_assert(3 * rawBytes + halfBytes + 2 * pairBytes <= 176 * 1024);

        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
        InputTile tile = DescribeInput(win, id);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        FetchInput(raw[0], tile, plane);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for (uint32_t task = id, slot = 0; task < tasks; task += workers, slot ^= 1) {
            const auto ev = static_cast<TEventID>(slot);
            const auto outEv = static_cast<TEventID>(2 + slot);
            InputTile next = tile;
            if (task + workers < tasks) {
                next = DescribeInput(win, task + workers);
                const auto nextEv = static_cast<TEventID>(slot ^ 1);
                WaitFlag<HardEvent::V_MTE2>(nextEv);
                FetchInput(raw[slot ^ 1], next, plane);
                SetFlag<HardEvent::MTE2_V>(nextEv);
            }

            const uint32_t rawCount = C0H * tile.pitch, count = C0H * tile.len;
            const auto hi = packed[slot];
            const auto lo = hi[count];
            uint64_t input[16], hiAt[16], loAt[16];
            const uint64_t in = reinterpret_cast<uint64_t>(halfTile.GetPhyAddr());
            const uint64_t h = reinterpret_cast<uint64_t>(hi.GetPhyAddr());
            const uint64_t l = reinterpret_cast<uint64_t>(lo.GetPhyAddr());
            for (uint32_t i = 0; i < 16; ++i) {
                input[i] = in + i * tile.pitch * sizeof(half);
                hiAt[i] = h + i * 32;
                loAt[i] = l + i * 32;
            }
            const uint8_t reps = tile.len / 16;
            const TransDataTo5HDParams tr{false, false, reps,
                static_cast<uint16_t>(reps == 1 ? 0 : 16), static_cast<uint16_t>(reps == 1 ? 0 : 1)};
            WaitFlag<HardEvent::MTE2_V>(ev);
            Cast(halfTile, raw[slot], RoundMode::CAST_RINT, rawCount);
            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE3_V>(outEv);
            TransDataTo5HD<half>(hiAt, input, tr);
            Axpy<float, half>(raw[slot], halfTile, half(-1.0f), rawCount);
            PipeBarrier<PIPE_V>();
            Cast(halfTile, raw[slot], RoundMode::CAST_RINT, rawCount);
            SetFlag<HardEvent::V_MTE2>(ev);
            PipeBarrier<PIPE_V>();
            TransDataTo5HD<half>(loAt, input, tr);
            PhaseSync<HardEvent::V_MTE3>(outEv);
            const uint32_t batchElements = t.inChannels * plane;
            const int64_t at = (static_cast<int64_t>(2 * tile.batch) * groups + tile.group) * plane * C0H +
                tile.pos * C0H;
            const DataCopyExtParams store{2, static_cast<uint32_t>(count * sizeof(half)), 0,
                static_cast<uint32_t>((batchElements - count) * sizeof(half)), 0};
            DataCopyPad(xpHi[at], hi, store);
            SetFlag<HardEvent::MTE3_V>(outEv);
            tile = next;
        }
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void StoreResident(uint32_t core, uint32_t sub) {
        const uint32_t m = t.mTile;
        const uint32_t n = t.nTile / 2;
        const uint32_t phaseElems = m * n;
        const uint32_t tileElems = 2 * phaseElems;
        const uint32_t ow = t.alignedPhase ? t.ow - 2 * (t.width - t.alignedPhase) : t.ow;
        const uint32_t plane = t.oh * ow;
        const uint32_t rowPitch = 2 * t.width;
        const auto plan = this->PlanResidentTasks(core);
        uint32_t iter = 0;
        for (uint32_t task = plan.first; task < plan.end; task += plan.step, ++iter) {
            const uint32_t batch = task / plan.rowsPerBatch;
            const uint32_t row = task % plan.rowsPerBatch * t.rowTile;
            const bool nextSlotUse = task + 2 * plan.step < plan.end;
            const uint32_t slot = iter & 1;
            const auto inEv = static_cast<TEventID>(slot);
            const auto outEv = static_cast<TEventID>(2 + slot);
            const auto in = ub.GetWithOffset<float>(tileElems, slot * tileElems * sizeof(float));
            const auto out = ub.GetWithOffset<float>(tileElems, (2 + slot) * tileElems * sizeof(float));
            const int64_t from = static_cast<int64_t>(core * kResidentSplitSlots + iter % kResidentSplitSlots) * slotStride + sub * phaseElems;
            CrossCoreWaitFlag<2>(0);
            if (iter >= 2) WaitFlag<HardEvent::V_MTE2>(inEv);
            DataCopy(in, ypSlots[from], phaseElems);
            DataCopy(in[phaseElems], ypSlots[from + slotPhaseElems], phaseElems);
            if (task + kResidentSplitSlots * plan.step < plan.end) CrossCoreSetFlag<2, PIPE_MTE2>(2);
            PhaseSync<HardEvent::MTE2_V>(inEv);
            if (iter >= 2) WaitFlag<HardEvent::MTE3_V>(outEv);

            uint64_t src[16], dst[16];
            const uint64_t p0 = reinterpret_cast<uint64_t>(in.GetPhyAddr());
            const uint64_t p1 = reinterpret_cast<uint64_t>(in[phaseElems].GetPhyAddr());
            const uint64_t d0 = reinterpret_cast<uint64_t>(out.GetPhyAddr());
            constexpr uint32_t colStride = 16 * sizeof(float);
            const uint16_t srcRep = 8 * colStride / 32;
            for (uint32_t x = 0; x < 8; ++x) {
                src[2 * x] = p0 + x * colStride;
                src[2 * x + 1] = p1 + x * colStride;
            }
            for (uint32_t x = 0; x < 8; ++x) {
                dst[2 * x] = d0 + x * 2 * m * sizeof(float);
                dst[2 * x + 1] = dst[2 * x] + 32;
            }
            for (uint32_t group = 0; group < n / 16; ++group) {
                TransDataTo5HD<float>(dst, src, {false, false, static_cast<uint8_t>(m / 8), 16 / C0, srcRep});
                for (uint32_t x = 0; x < 16; ++x) {
                    src[x] += 32;
                    dst[x] += 2 * m * C0 * sizeof(float);
                }
                TransDataTo5HD<float>(dst, src, {false, false, static_cast<uint8_t>(m / 8), 16 / C0, srcRep});
                for (uint32_t x = 0; x < 16; ++x) {
                    src[x] += m * colStride - 32;
                    dst[x] += 2 * m * C0 * sizeof(float);
                }
            }

            if (nextSlotUse) SetFlag<HardEvent::V_MTE2>(inEv);
            PhaseSync<HardEvent::V_MTE3>(outEv);
            const int64_t base = (static_cast<int64_t>(batch) * t.outChannels + sub * n) * plane +
                (2 * row + plan.py) * ow;
            const uint32_t remaining = phaseH[plan.py] - row;
            const uint32_t rows = remaining < t.rowTile ? remaining : t.rowTile;
            if (ow == rowPitch) {
                const DataCopyParams copy{static_cast<uint16_t>(n), static_cast<uint16_t>(ow / C0),
                    static_cast<uint16_t>((2 * m - rowPitch) / C0), static_cast<uint16_t>((plane - ow) / C0)};
                for (uint32_t r = 0; r < rows; ++r) DataCopy(y[base + 2 * r * ow], out[r * rowPitch], copy);
            } else {
                const uint32_t rounded = t.alignedPhase ? (ow + C0 - 1) / C0 * C0 : rowPitch;
                const DataCopyExtParams copy{static_cast<uint16_t>(n), static_cast<uint32_t>(ow * sizeof(float)),
                    (2 * m - rounded) / C0, static_cast<uint32_t>((plane - ow) * sizeof(float)), 0};
                for (uint32_t r = 0; r < rows; ++r) DataCopyPad(y[base + 2 * r * ow], out[r * rowPitch], copy);
            }
            if (nextSlotUse) SetFlag<HardEvent::MTE3_V>(outEv);
        }
        PipeBarrier<PIPE_ALL>();
    }

public:
    __aicore__ inline void Run(GM_ADDR xx, GM_ADDR ww, GM_ADDR yy, GM_ADDR workspace,
                               const ConvTranspose2DPlan& td) {
        BindSplit(workspace, td);
        x.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(xx));
        w.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ww));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(yy));
        pipe.InitBuffer(ub, 176 * 1024);

        const uint32_t id = GetBlockIdx();
        const uint32_t workers = 2 * t.cubeCores;
        const uint32_t groups = t.inChannels / C0H;
        const uint32_t weightWorkers = groups;
        uint32_t begin = 0;
        for (uint32_t wave = 0; wave < t.numChunks; ++wave) {
            const uint32_t end = PackedWaveEnd(wave);
            if (wave == 0 && id < weightWorkers) PackWeightChannelBlock(id, groups);
            else {
                const uint32_t skip = wave == 0 ? weightWorkers : 0;
                PackInputWindow(begin, end, id - skip, workers - skip);
            }
            CrossCoreSetFlag<0, PIPE_MTE3>(8);
            CrossCoreWaitFlag<0>(8);
            CrossCoreSetFlag<2, PIPE_MTE3>(9);
            begin = end;
        }
        StoreResident(id >> 1, id & 1);
    }
};


template<uint16_t Channels>
__aicore__ inline void RunFullWeightSlices(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR workspace,
                                           const ConvTranspose2DPlan& t) {
    if ASCEND_IS_AIV {
        ResidentSplitFullWeightVector<Channels> op;
        op.Run(x, w, y, workspace, t);
    } else {
        ResidentSplitFp16Cube<Channels> op;
        op.Run(b, workspace, t);
    }
}

static __aicore__ __attribute__((noinline)) void RunNarrowFullWeightSlices(
    GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR workspace, const ConvTranspose2DPlan& t) {
    RunFullWeightSlices<2 * 16>(x, w, b, y, workspace, t);
}
#endif  // CANNJUDGE_PRIVATE_0D48227EC43A4F397B77_H
#ifndef CANNJUDGE_PRIVATE_2EC5F60E96BDF1B80B77_H
#define CANNJUDGE_PRIVATE_2EC5F60E96BDF1B80B77_H
constexpr uint32_t kResidentHalfOutputSlots = 8;

template<typename T, bool BalancedRows, bool CombineColumns, bool RowBand,
         bool ResidentWeights = false, bool FullInput = false>
class ResidentHalfEightVector : private HybridPhaseWorkspace<T, BalancedRows, CombineColumns> {
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::C0;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::kFractalElems;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::t;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::xp;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::wp;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::ypSlots;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::filterH;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::filterW;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::khLast;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::kwLast;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::dxMin;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::phaseH;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::phaseW;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::wpPhaseOffset;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::phases;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::nTiles;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::slotPhaseElems;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::slotStride;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::pyOrder;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::pyWeight;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::pyActiveCount;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::NeedInRowEnd;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::ChunkBounds;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::PlanChunkLpt;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::TaskRows;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::CountTotalMyTasks;
    using HybridPhaseWorkspace<T, BalancedRows, CombineColumns>::GetMyTask;
    static constexpr bool kResidentFp32 = ResidentWeights && sizeof(T) == 4;
    static constexpr uint32_t kPackUbBytes = kResidentFp32 ? 176 * 1024 : kPhaseUbBytes;

    TPipe pipe;
    TBuf<TPosition::VECCALC> ub;
    GlobalTensor<T> x, w, y;

    __aicore__ inline void PackInputChunk(uint32_t chunk, uint32_t workerId, uint32_t workerNum) {
        uint32_t batchBegin, batchEnd, rowBeginUnused, rowLimitUnused;
        ChunkBounds(chunk, batchBegin, batchEnd, rowBeginUnused, rowLimitUnused);
        const uint32_t inRowStart = t.batches > 1 ? 0 : (chunk == 0 ? 0 : NeedInRowEnd(chunk - 1));
        const uint32_t inRowEnd = t.batches > 1 ? static_cast<uint32_t>(t.height) : NeedInRowEnd(chunk);
        PackInputRows(batchBegin, batchEnd - batchBegin, inRowStart, inRowEnd, workerId, workerNum);
    }

    __aicore__ inline void PackInputRows(uint32_t batchBegin, uint32_t batchCount, uint32_t inRowStart,
                                        uint32_t inRowEnd, uint32_t workerId, uint32_t workerNum) {
        if (batchCount == 0 || inRowStart >= inRowEnd) return;

        const uint32_t totalPos = (inRowEnd - inRowStart) * static_cast<uint32_t>(t.width);
        const uint32_t c1Total = static_cast<uint32_t>(t.inChannels) / C0;
        constexpr uint32_t kMaxPosTile = kResidentFp32 ? kPackUbBytes / (4 * 32) : 1024;
        const int64_t bcTotal = static_cast<int64_t>(batchCount) * c1Total;
        uint32_t posTile = kMaxPosTile;
        if constexpr (kResidentFp32) {
            const uint32_t partsPerGroup = workerNum / c1Total;
            if (batchCount == 1 && partsPerGroup && workerNum % c1Total == 0 &&
                totalPos <= partsPerGroup * kMaxPosTile) {
                const uint32_t align = partsPerGroup * 16;
                posTile = (totalPos + align - 1) / align * 16;
            } else {
                const uint32_t minParts = (totalPos + kMaxPosTile - 1) / kMaxPosTile;
                int64_t bestLoad = (bcTotal * minParts + workerNum - 1) / workerNum * kMaxPosTile;
                for (uint32_t parts = minParts; parts <= minParts + 4; ++parts) {
                    const uint32_t len = (totalPos + parts * 16 - 1) / (parts * 16) * 16;
                    const uint32_t tiles = (totalPos + len - 1) / len;
                    const int64_t load = (bcTotal * tiles + workerNum - 1) / workerNum * len;
                    if (load < bestLoad) {
                        bestLoad = load;
                        posTile = len;
                    }
                }
            }
        } else {
            while (posTile > 128 && bcTotal * ((totalPos + posTile - 1) / posTile) < workerNum) posTile >>= 1;
        }
        if (t.alignedPhase && ResidentWeights && sizeof(T) == 2)
            posTile = kMaxPosTile / t.width * t.width;
        const uint32_t posTiles = (totalPos + posTile - 1) / posTile;
        const int64_t plane = t.height * t.width;
        const int64_t rowBase = static_cast<int64_t>(inRowStart) * t.width;
        const int64_t totalPackTasks = bcTotal * posTiles;
        if (workerId >= totalPackTasks) return;

        constexpr uint32_t slotElems = kMaxPosTile * C0;
        constexpr uint32_t slotBytes = kMaxPosTile * 32;
        LocalTensor<T> tileBuf[2] = {
            ub.GetWithOffset<T>(slotElems, 0),
            ub.GetWithOffset<T>(slotElems, slotBytes)
        };
        LocalTensor<T> packBuf[2] = {
            ub.GetWithOffset<T>(slotElems, 2 * slotBytes),
            ub.GetWithOffset<T>(slotElems, 3 * slotBytes)
        };

        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

        const bool planeAligned = (plane % C0 == 0);
        const bool rowBaseAligned = (rowBase % C0 == 0);
        uint32_t iter = 0;
        for (int64_t task = workerId; task < totalPackTasks; task += workerNum, ++iter) {
            const uint32_t slot = iter & 1;
            const TEventID ev = static_cast<TEventID>(slot);
            const uint32_t bc = static_cast<uint32_t>(task / posTiles);
            const uint32_t batch = batchBegin + bc / c1Total;
            const uint32_t channelBlock = bc % c1Total;
            const uint32_t posStart = static_cast<uint32_t>(task % posTiles) * posTile;
            const uint32_t len = totalPos - posStart < posTile ? totalPos - posStart : posTile;
            const uint32_t posStride = ((len + 15) / 16) * 16;

            WaitFlag<HardEvent::V_MTE2>(ev);
            const int64_t batchGroup = static_cast<int64_t>(batch) * t.inChannels + channelBlock * C0;
            const int64_t gmChanBase = batchGroup * plane + rowBase + posStart;
            if (t.alignedPhase && ResidentWeights && sizeof(T) == 2) {
                const uint32_t logical = t.alignedPhase, inputPlane = t.height * logical;
                const int64_t from = batchGroup * inputPlane + (rowBase + posStart) / t.width * logical;
                LoadResidentPaddedRows(tileBuf[slot], x, from, inputPlane, logical, t.width,
                                       len / t.width, posStride, C0);
            } else if (len == plane && rowBase == 0 && posStart == 0 && planeAligned && posStride == plane) {
                DataCopy(tileBuf[slot], x[gmChanBase], C0 * static_cast<uint32_t>(plane));
            } else if (planeAligned && rowBaseAligned && (posStart % C0 == 0) && (len % C0 == 0) && posStride == len) {
                DataCopy(tileBuf[slot], x[gmChanBase],
                    {static_cast<uint16_t>(C0), static_cast<uint16_t>(len / C0),
                     static_cast<uint16_t>((plane - len) / C0), 0});
            } else {
                const uint32_t filledBlks = (len + C0 - 1) / C0;
                const uint32_t dstGapBlks = posStride / C0 - filledBlks;
                const DataCopyExtParams copy{
                    static_cast<uint16_t>(C0),
                    static_cast<uint32_t>(len * sizeof(T)),
                    static_cast<uint32_t>((plane - len) * sizeof(T)),
                    dstGapBlks, 0};
                const DataCopyPadExtParams<T> pad{false, 0, 0, static_cast<T>(0)};
                DataCopyPad(tileBuf[slot], x[gmChanBase], copy, pad);
            }
            SetFlag<HardEvent::MTE2_V>(ev);
            WaitFlag<HardEvent::MTE2_V>(ev);
            WaitFlag<HardEvent::MTE3_V>(ev);

            uint64_t src[16], dst[16];
            const uint64_t tBase = reinterpret_cast<uint64_t>(tileBuf[slot].GetPhyAddr());
            const uint64_t pBase = reinterpret_cast<uint64_t>(packBuf[slot].GetPhyAddr());
            const uint64_t rowBytes = static_cast<uint64_t>(posStride) * sizeof(T);
            for (uint32_t i = 0; i < 16; ++i) {
                if constexpr (sizeof(T) == 2) {
                    src[i] = tBase + i * rowBytes;
                    dst[i] = pBase + i * 32;
                } else {
                    src[i] = tBase + (i & 7) * rowBytes + (i >> 3) * 32;
                    dst[i] = pBase + ((i >> 1) + (i & 1) * 8) * 32;
                }
            }
            const uint8_t repeats = static_cast<uint8_t>((len + 15) / 16);
            TransDataTo5HD<T>(dst, src, {false, false, repeats,
                static_cast<uint16_t>(repeats == 1 ? 0 : 16),
                static_cast<uint16_t>(repeats == 1 ? 0 : 16 / C0)});
            SetFlag<HardEvent::V_MTE2>(ev);
            SetFlag<HardEvent::V_MTE3>(ev);
            WaitFlag<HardEvent::V_MTE3>(ev);
            DataCopy(xp[((static_cast<int64_t>(batch) * c1Total + channelBlock) * plane + rowBase + posStart) * C0],
                packBuf[slot], len * C0);
            SetFlag<HardEvent::MTE3_V>(ev);
        }

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void PackWeights(uint32_t workerId, uint32_t workerNum) {
        const uint32_t taps = static_cast<uint32_t>(t.kh * t.kw);
        const uint32_t packedTaps = CombineColumns ? 2 * t.kh * t.combinedFw : taps;
        const uint32_t c1Total = static_cast<uint32_t>(t.inChannels) / C0;
        const uint32_t n1PerTile = static_cast<uint32_t>(t.nTile) / 16;
        const uint32_t s = static_cast<uint32_t>(t.stride);
        uint32_t n1Pack = n1PerTile;
        while (n1Pack > 1 && (n1Pack * packedTaps > 48 || n1PerTile % n1Pack != 0 ||
               (kResidentFp32 && 2 * c1Total * nTiles * n1PerTile / n1Pack < workerNum))) {
            --n1Pack;
        }
        const uint32_t groupsPerTile = n1PerTile / n1Pack;
        const uint32_t totalGroups = nTiles * groupsPerTile;
        const uint32_t totalBlocks = c1Total * totalGroups;
        if (workerId >= totalBlocks) return;

        constexpr uint32_t kSlotBytes = 24 * 1024;
        constexpr uint32_t kSlotElems = kSlotBytes / sizeof(T);
        LocalTensor<T> rawBuf[2] = {
            ub.GetWithOffset<T>(kSlotElems, 0),
            ub.GetWithOffset<T>(kSlotElems, kSlotBytes)
        };
        LocalTensor<T> packBuf[2] = {
            ub.GetWithOffset<T>(kSlotElems, 2 * kSlotBytes),
            ub.GetWithOffset<T>(kSlotElems, 3 * kSlotBytes)
        };
        const uint32_t rawWidth = n1Pack * 16 * taps;
        const uint32_t pad = (rawWidth + C0) * C0 * sizeof(T) <= kSlotBytes;
        const uint32_t rawPitch = rawWidth + pad * C0;
        auto trans = ub.GetWithOffset<T>((rawWidth + 1) * C0, 4 * kSlotBytes);
        auto series = ub.GetWithOffset<int32_t>(n1Pack * packedTaps * 16, 5 * kSlotBytes + 32);
        auto lanes = ub.GetWithOffset<int32_t>(16, 5 * kSlotBytes + 32 + 3072);
        auto offsets = series.template ReinterpretCast<uint32_t>();
        CreateVecIndex(lanes, int32_t{0}, 16);
        if constexpr (CombineColumns) Duplicate(trans[rawWidth * C0], static_cast<T>(0), C0);
        PipeBarrier<PIPE_V>();
        Muls(lanes, lanes, static_cast<int32_t>(taps * 32), 16);
        PipeBarrier<PIPE_V>();

        uint32_t phasePackStart[4] = {0, 0, 0, 0};
        uint32_t phaseTaps[4] = {0, 0, 0, 0};
        uint32_t fracIdx = 0;
        for (uint32_t p = 0; p < phases; ++p) {
            const uint32_t py = CombineColumns ? p : p / s;
            const uint32_t px = CombineColumns ? 0 : p % s;
            const uint32_t fhCnt = filterH[py];
            const uint32_t fwCnt = CombineColumns ? t.combinedFw : filterW[px];
            phasePackStart[p] = fracIdx;
            phaseTaps[p] = fhCnt * fwCnt;
            for (uint32_t fh = 0; fh < fhCnt; ++fh) {
                const uint32_t kh = khLast[py] - fh * s;
                for (uint32_t fw = 0; fw < fwCnt; ++fw) {
                    if constexpr (CombineColumns) {
                        const int32_t first = dxMin[0] < dxMin[1] ? dxMin[0] : dxMin[1];
                        const int32_t dx = first + static_cast<int32_t>(fw);
                        for (int32_t parity = 0; parity < 2; ++parity) {
                            const int32_t kw = parity + static_cast<int32_t>(t.pad) - 2 * dx;
                            for (uint32_t ng = 0; ng < n1Pack; ++ng) {
                                auto dst = series[fracIdx * 16];
                                if (kw >= 0 && kw < t.kw) {
                                    const int32_t offset = static_cast<int32_t>((ng * 16 * taps + kh * t.kw + kw) * 32);
                                    Adds(dst, lanes, offset, 16);
                                } else {
                                    Duplicate(dst, static_cast<int32_t>(rawWidth * 32), 16);
                                }
                                ++fracIdx;
                            }
                        }
                    } else {
                        const uint32_t kw = kwLast[px] - fw * s;
                        for (uint32_t ng = 0; ng < n1Pack; ++ng) {
                            const int32_t delta = static_cast<int32_t>((ng * 16 * taps + kh * t.kw + kw) * 32);
                            Adds(series[fracIdx * 16], lanes, delta, 16);
                            ++fracIdx;
                        }
                    }
                }
            }
        }
        PipeBarrier<PIPE_V>();

        const uint32_t totalPackElems = fracIdx * kFractalElems;
        const uint16_t blkLen = static_cast<uint16_t>((n1Pack * 16 * taps * sizeof(T)) / 32);
        const uint16_t srcGap = static_cast<uint16_t>(((t.outChannels - n1Pack * 16) * taps * sizeof(T)) / 32);
        const DataCopyParams loadParams{static_cast<uint16_t>(C0), blkLen, srcGap, static_cast<uint16_t>(pad)};
        const uint64_t transAddr = reinterpret_cast<uint64_t>(trans.GetPhyAddr());
        uint64_t target[16];
        for (uint32_t j = 0; j < 16; ++j) {
            if constexpr (sizeof(T) == 2) target[j] = transAddr + j * 32;
            else target[j] = transAddr + ((j >> 1) + (j & 1) * 8) * 32;
        }
        const uint16_t dstFracGap = static_cast<uint16_t>((n1PerTile - n1Pack) * 16);

        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

        uint32_t iter = 0;
        for (uint32_t block = workerId; block < totalBlocks; block += workerNum, ++iter) {
            const uint32_t slot = iter & 1;
            const TEventID ev = static_cast<TEventID>(slot);
            const uint32_t channelBlock = block / totalGroups;
            const uint32_t grp = block % totalGroups;
            const uint32_t nTileIdx = grp / groupsPerTile;
            const uint32_t localN1 = (grp % groupsPerTile) * n1Pack;
            const uint32_t co = nTileIdx * t.nTile + localN1 * 16;
            const uint32_t ci = channelBlock * C0;

            WaitFlag<HardEvent::V_MTE2>(ev);
            DataCopy(rawBuf[slot], w[(static_cast<int64_t>(ci) * t.outChannels + co) * taps], loadParams);
            SetFlag<HardEvent::MTE2_V>(ev);
            const uint64_t rawAddr = reinterpret_cast<uint64_t>(rawBuf[slot].GetPhyAddr());
            const uint32_t pitch = rawPitch * sizeof(T);
            uint64_t source[16];
            for (uint32_t j = 0; j < 16; ++j) {
                if constexpr (sizeof(T) == 2) source[j] = rawAddr + j * pitch;
                else source[j] = rawAddr + (j & 7) * pitch + (j >> 3) * 32;
            }
            WaitFlag<HardEvent::MTE2_V>(ev);
            TransDataTo5HD<T>(target, source, {false, false, static_cast<uint8_t>(rawWidth / 16), 16, 16 / C0});
            SetFlag<HardEvent::V_MTE2>(ev);
            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE3_V>(ev);
            using Bits = typename std::conditional<sizeof(T) == 2, uint16_t, uint32_t>::type;
            Gatherb(packBuf[slot].template ReinterpretCast<Bits>(), trans.template ReinterpretCast<Bits>(),
                offsets, static_cast<uint8_t>(2 * fracIdx), {1, 8});
            SetFlag<HardEvent::V_MTE3>(ev);
            WaitFlag<HardEvent::V_MTE3>(ev);

            for (uint32_t p = 0; p < phases; ++p) {
                const uint32_t tapsP = phaseTaps[p];
                if constexpr (CombineColumns) {
                    const int64_t dst = static_cast<int64_t>(wpPhaseOffset[p]) +
                                        static_cast<int64_t>(channelBlock) * tapsP * n1PerTile * 2 + localN1;
                    const uint32_t src = phasePackStart[p];
                    if (n1Pack == n1PerTile) {
                        DataCopy(wp[dst * kFractalElems], packBuf[slot][src * kFractalElems],
                            tapsP * 2 * n1Pack * kFractalElems);
                    } else {
                        const DataCopyParams copy{static_cast<uint16_t>(tapsP),
                            static_cast<uint16_t>(n1Pack * 16), static_cast<uint16_t>(n1Pack * 16),
                            static_cast<uint16_t>((2 * n1PerTile - n1Pack) * 16)};
                        DataCopy(wp[dst * kFractalElems], packBuf[slot][src * kFractalElems], copy);
                        DataCopy(wp[(dst + n1PerTile) * kFractalElems],
                            packBuf[slot][(src + n1Pack) * kFractalElems], copy);
                    }
                    continue;
                }
                const int64_t dstFrac = static_cast<int64_t>(wpPhaseOffset[p]) +
                                        static_cast<int64_t>(nTileIdx) * c1Total * tapsP * n1PerTile +
                                        static_cast<int64_t>(channelBlock * tapsP) * n1PerTile + localN1;
                if (dstFracGap == 0) {
                    DataCopy(wp[dstFrac * kFractalElems], packBuf[slot][phasePackStart[p] * kFractalElems],
                        tapsP * n1Pack * kFractalElems);
                } else {
                    DataCopy(wp[dstFrac * kFractalElems], packBuf[slot][phasePackStart[p] * kFractalElems],
                        {static_cast<uint16_t>(tapsP), static_cast<uint16_t>(n1Pack * 16), 0, dstFracGap});
                }
            }
            SetFlag<HardEvent::MTE3_V>(ev);
        }

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void StoreChunk(uint32_t chunk, uint32_t aicIdx, uint32_t subIdx,
                                      uint32_t& globalIter, uint32_t totalMyTasks) {
        const uint32_t s = static_cast<uint32_t>(t.stride);
        const uint32_t nTile = t.nTile;
        const uint32_t ow = static_cast<uint32_t>(t.ow);
        const int64_t yPlane = t.oh * t.ow;

        constexpr uint32_t kInSlotBytes = 40 * 1024;
        constexpr uint32_t kOutSlotBytes = 36 * 1024;
        LocalTensor<T> inBuf[2] = {
            ub.GetWithOffset<T>(kInSlotBytes / sizeof(T), 0),
            ub.GetWithOffset<T>(kInSlotBytes / sizeof(T), kInSlotBytes)
        };
        LocalTensor<T> outBuf[2] = {
            ub.GetWithOffset<T>(kOutSlotBytes / sizeof(T), 2 * kInSlotBytes),
            ub.GetWithOffset<T>(kOutSlotBytes / sizeof(T), 2 * kInSlotBytes + kOutSlotBytes)
        };

        const uint32_t w0Full = phaseW[0];
        const uint32_t w1Full = (s == 2) ? phaseW[1] : 0;
        const uint32_t slackCols = (s == 1) ? 16 : 8;
        const uint32_t colBytes = nTile * sizeof(T);
        // Max columns per contiguous strip so (s * wStrip + slackCols) * nTile * sizeof(T) <= 40 KiB
        // AND Ceiled(s * wStrip, 16) * C0 * sizeof(T) <= 36 KiB.
        uint32_t maxWStrip = (kInSlotBytes / colBytes > slackCols)
            ? ((kInSlotBytes / colBytes - slackCols) / s) : 8;
        maxWStrip = (maxWStrip / 8) * 8;
        if (maxWStrip < 8) maxWStrip = 8;
        const uint32_t maxWByOut = ((kOutSlotBytes / (C0 * sizeof(T))) / s) / 8 * 8;
        if (maxWByOut < maxWStrip) maxWStrip = maxWByOut;
        const uint32_t c0StepBytes = C0 * sizeof(T);

        const auto plan = PlanChunkLpt(chunk, aicIdx);
        uint32_t batchBegin, batchEnd, rowBegin, rowLimit;
        ChunkBounds(chunk, batchBegin, batchEnd, rowBegin, rowLimit);

        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID3);

        uint32_t inIter = 0;
        uint32_t outIter = 0;

        for (uint32_t li = 0; li < plan.myTotal; ++li) {
            uint32_t py, tk, rTiles, tasksPerBatch;
            GetMyTask(plan, li, py, tk, rTiles, tasksPerBatch);
            const uint32_t pyEnd = rowLimit < phaseH[py] ? rowLimit : phaseH[py];

            const uint32_t pipeSlot = globalIter & 1;
            const bool needAck = (globalIter + 2 < totalMyTasks);
            ++globalIter;

            const uint32_t batch = batchBegin + tk / tasksPerBatch;
            const uint32_t rem = tk % tasksPerBatch;
            const uint32_t nTileIdx = rem / rTiles;
            const uint32_t rIdx = rem % rTiles;
            uint32_t qhStart, totalRows;
            TaskRows(py, rIdx, rowBegin, pyEnd, qhStart, totalRows);
            const uint32_t coBase = nTileIdx * nTile;
            const int64_t yTileBase = (static_cast<int64_t>(batch) * t.outChannels + coBase) * yPlane;
            const int64_t slotGmBase = static_cast<int64_t>(aicIdx * 2 + pipeSlot) * slotStride;

            // Split work contiguously between the 2 paired AIVs:
            // - If totalRows >= 2: split rows (zero strided MTE2!)
            // - If totalRows == 1: split W at an 8-column boundary (zero strided MTE2!)
            uint32_t rBegin = 0, myRows = totalRows;
            uint32_t wBegin = 0, wEnd = w0Full;
            if (s == 1) {
                const uint32_t elements = totalRows * w0Full;
                const uint32_t half = (elements / 2 + 15) / 16 * 16;
                myRows = 1;
                if (half < elements) {
                    wBegin = subIdx ? half : 0;
                    wEnd = subIdx ? elements : half;
                } else {
                    wEnd = elements;
                    if (subIdx) myRows = 0;
                }
            } else if (totalRows >= 2) {
                const uint32_t rHalf = totalRows / 2;
                rBegin = subIdx == 0 ? 0 : rHalf;
                myRows = subIdx == 0 ? rHalf : (totalRows - rHalf);
            } else {
                const uint32_t wHalf = ((w0Full / 2 + 7) / 8) * 8;
                if (wHalf > 0 && wHalf < w0Full) {
                    wBegin = subIdx == 0 ? 0 : wHalf;
                    wEnd = subIdx == 0 ? wHalf : w0Full;
                } else {
                    if (subIdx == 1) myRows = 0;
                }
            }

            CrossCoreWaitFlag<2>(pipeSlot);

            if (myRows == 0 || wBegin >= wEnd) {
                if (needAck) CrossCoreSetFlag<2, PIPE_MTE2>(2 + pipeSlot);
                continue;
            }

            const uint32_t myW = wEnd - wBegin;
            const uint32_t wStrip = myW < maxWStrip ? myW : maxWStrip;
            const uint32_t wStrips = (myW + wStrip - 1) / wStrip;

            for (uint32_t j = 0; j < myRows; ++j) {
                const uint32_t rowIdx = rBegin + j;
                const int64_t oh = static_cast<int64_t>(qhStart + rowIdx) * s + py;
                for (uint32_t ws = 0; ws < wStrips; ++ws) {
                    const bool isLastRead = (j + 1 == myRows) && (ws + 1 == wStrips);
                    const uint32_t wStart = wBegin + ws * wStrip;
                    const uint32_t w0 = wEnd - wStart < wStrip ? wEnd - wStart : wStrip;
                    const uint32_t w1 = (s == 2 && wStart < w1Full)
                        ? ((w1Full - wStart < w0) ? (w1Full - wStart) : w0) : 0;
                    const uint32_t outColStart = wStart * s;
                    const uint32_t outW = (s == 1) ? w0 : (w0 + w1);
                    const uint8_t colRepeats = static_cast<uint8_t>((outW + 15) / 16);
                    const uint32_t outWPitch = static_cast<uint32_t>(colRepeats) * 16;

                    const uint32_t inS = inIter & 1;
                    const TEventID inEv = static_cast<TEventID>(inS);
                    ++inIter;
                    auto in0 = inBuf[inS];
                    auto in1 = inBuf[inS][w0 * nTile];

                    WaitFlag<HardEvent::V_MTE2>(inEv);
                    const int64_t gm0 = slotGmBase + (static_cast<int64_t>(rowIdx) * w0Full + wStart) * nTile;
                    if constexpr (CombineColumns) {
                        DataCopy(in0, ypSlots[slotGmBase + (gm0 - slotGmBase) * 2], 2 * w0 * nTile);
                    } else {
                        DataCopy(in0, ypSlots[gm0], w0 * nTile);
                        if (s == 2 && w1 > 0) {
                            const int64_t gm1 = slotGmBase + static_cast<int64_t>(slotPhaseElems) +
                                                (static_cast<int64_t>(rowIdx) * w1Full + wStart) * nTile;
                            DataCopy(in1, ypSlots[gm1], w1 * nTile);
                        }
                    }
                    if (isLastRead && needAck) {
                        CrossCoreSetFlag<2, PIPE_MTE2>(2 + pipeSlot);
                    }
                    SetFlag<HardEvent::MTE2_V>(inEv);
                    WaitFlag<HardEvent::MTE2_V>(inEv);

                    const uint16_t dstRep = colRepeats == 1 ? 0 : static_cast<uint16_t>(16 / C0);
                    const uint16_t srcRep = colRepeats == 1 ? 0 : static_cast<uint16_t>((16 / s) * (nTile / C0) * (CombineColumns ? 2 : 1));
                    const uint32_t outSrcGap = outWPitch / C0 - (outW + C0 - 1) / C0;
                    const uint32_t c0BlockBytes = C0 * outWPitch * sizeof(T);
                    uint32_t maxCoBlocks = kOutSlotBytes / c0BlockBytes;
                    if (maxCoBlocks < 1) maxCoBlocks = 1;
                    const uint32_t coStep = maxCoBlocks * C0;

                    uint64_t src[16];
                    const uint64_t r0 = reinterpret_cast<uint64_t>(in0.GetPhyAddr());
                    if constexpr (CombineColumns) {
                        for (uint32_t k = 0; k < 16; ++k) src[k] = r0 + k * colBytes;
                    } else if (s == 1) {
                        for (uint32_t k = 0; k < 16; ++k) src[k] = r0 + k * colBytes;
                    } else {
                        const uint64_t r1 = reinterpret_cast<uint64_t>((w1 > 0 ? in1 : in0).GetPhyAddr());
                        for (uint32_t k = 0; k < 8; ++k) {
                            src[2 * k] = r0 + k * colBytes;
                            src[2 * k + 1] = r1 + k * colBytes;
                        }
                    }

                    const uint64_t outRowBytes = static_cast<uint64_t>(outWPitch) * sizeof(T);
                    for (uint32_t co = 0; co < nTile; co += coStep, ++outIter) {
                        const uint32_t coCnt = nTile - co < coStep ? nTile - co : coStep;
                        const uint32_t blocks = coCnt / C0;
                        const uint32_t outS = outIter & 1;
                        const TEventID outEv = static_cast<TEventID>(outS + 2);
                        uint64_t dst[16];
                        const uint64_t oBase = reinterpret_cast<uint64_t>(outBuf[outS].GetPhyAddr());
                        if constexpr (sizeof(T) == 2) {
                            for (uint32_t c = 0; c < 16; ++c) dst[c] = oBase + c * outRowBytes;
                        } else {
                            for (uint32_t c = 0; c < 8; ++c) {
                                dst[2 * c] = oBase + c * outRowBytes;
                                dst[2 * c + 1] = oBase + c * outRowBytes + 32;
                            }
                        }
                        WaitFlag<HardEvent::MTE3_V>(outEv);
                        for (uint32_t b = 0; b < blocks; ++b) {
                            TransDataTo5HD<T>(dst, src, {false, false, colRepeats, dstRep, srcRep});
                            for (uint32_t i = 0; i < 16; ++i) {
                                src[i] += c0StepBytes;
                                dst[i] += c0BlockBytes;
                            }
                        }
                        SetFlag<HardEvent::V_MTE3>(outEv);
                        WaitFlag<HardEvent::V_MTE3>(outEv);
                        const DataCopyExtParams storeParams{
                            static_cast<uint16_t>(coCnt),
                            static_cast<uint32_t>(outW * sizeof(T)),
                            outSrcGap,
                            static_cast<uint32_t>((yPlane - outW) * sizeof(T)), 0};
                        DataCopyPad(y[yTileBase + static_cast<int64_t>(co) * yPlane + oh * ow + outColStart],
                            outBuf[outS], storeParams);
                        SetFlag<HardEvent::MTE3_V>(outEv);
                    }
                    SetFlag<HardEvent::V_MTE2>(inEv);
                }
            }
        }

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void StoreBands(uint32_t chunk, uint32_t aicIdx, uint32_t sub,
                                     uint32_t& iter, uint32_t total) {
        const auto plan = this->PlanBands(chunk, aicIdx);
        const uint32_t width = t.width, ow = 2 * width, nTile = t.nTile;
        const uint32_t xyElems = width * nTile;
        const uint32_t yPlane = t.oh * ow;
        const uint32_t maxRows = t.rowTile == 1 ? 1 : 2 * ((t.rowTile + 1) / 2);
        const auto in = ub.GetWithOffset<T>(2 * xyElems, 0);
        const auto out = ub.GetWithOffset<T>(maxRows * ow * nTile, 2 * xyElems * sizeof(T));
        const uint8_t repeats = ow / 16;
        const uint16_t srcRep = repeats == 1 ? 0 : 8 * nTile / C0;
        const uint16_t dstRep = repeats == 1 ? 0 : 16 / C0;
        const uint64_t colBytes = nTile * sizeof(T);

        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        for (uint32_t task = plan.firstTask; task < plan.taskCount; task += t.cubeCores, ++iter) {
            const uint32_t slot = iter & 1;
            uint32_t batch, nIdx, first, rows;
            this->DescribeBand(task, plan.firstBatch, batch, nIdx, first, rows);
            const bool byPhase = rows == 1;
            const uint32_t split = rows / 2;
            const uint32_t start = sub ? split : 0;
            const uint32_t myRows = sub ? rows - split : split;
            const uint32_t count = byPhase ? 1 : 2 * myRows;
            const uint32_t row0 = byPhase ? sub : 2 * start;
            const uint32_t nPitch = count * ow;
            const int64_t zOff = static_cast<int64_t>(aicIdx * 2 + slot) * slotStride;
            CrossCoreWaitFlag<2>(slot);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
            for (uint32_t j = 0; j < count; ++j) {
                const uint32_t row = (row0 + j) / 2;
                const uint32_t py = (row0 + j) & 1;
                const int64_t from = zOff + 2 * py * slotPhaseElems + row * xyElems;
                DataCopy(in, ypSlots[from], xyElems);
                DataCopy(in[xyElems], ypSlots[from + slotPhaseElems], xyElems);
                if (j + 1 == count && iter + 2 < total) CrossCoreSetFlag<2, PIPE_MTE2>(2 + slot);
                PhaseSync<HardEvent::MTE2_V>();
                uint64_t src[16], dst[16];
                const uint64_t s0 = reinterpret_cast<uint64_t>(in.GetPhyAddr());
                const uint64_t s1 = reinterpret_cast<uint64_t>(in[xyElems].GetPhyAddr());
                const uint64_t base = reinterpret_cast<uint64_t>(out[j * ow].GetPhyAddr());
                const uint64_t stride = static_cast<uint64_t>(nPitch) * sizeof(T);
                for (uint32_t k = 0; k < 8; ++k) {
                    src[2 * k] = s0 + k * colBytes;
                    src[2 * k + 1] = s1 + k * colBytes;
                }
                if constexpr (sizeof(T) == 2) {
                    for (uint32_t k = 0; k < 16; ++k) dst[k] = base + k * stride;
                } else {
                    for (uint32_t k = 0; k < 8; ++k) {
                        dst[2 * k] = base + k * stride;
                        dst[2 * k + 1] = base + k * stride + 32;
                    }
                }
                for (uint32_t c = 0; c < nTile / C0; ++c) {
                    TransDataTo5HD<T>(dst, src, {false, false, repeats, dstRep, srcRep});
                    for (uint32_t i = 0; i < 16; ++i) {
                        src[i] += 32;
                        dst[i] += C0 * stride;
                    }
                }
                PhaseSync<HardEvent::V_MTE2>();
            }
            PhaseSync<HardEvent::V_MTE3>();
            const int64_t yOff = (static_cast<int64_t>(batch) * t.outChannels + nIdx * nTile) * yPlane +
                (2 * first + row0) * ow;
            DataCopyPad(y[yOff], out, {static_cast<uint16_t>(nTile),
                static_cast<uint32_t>(nPitch * sizeof(T)), 0,
                static_cast<uint32_t>((yPlane - nPitch) * sizeof(T)), 0});
            SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        }
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void StoreResident(uint32_t core, uint32_t sub) {
        const uint32_t m = t.mTile;
        const uint32_t n = t.nTile / 2;
        const uint32_t phaseElems = m * n;
        const uint32_t tileElems = 2 * phaseElems;
        const uint32_t ow = t.alignedPhase ? t.ow - 2 * (t.width - t.alignedPhase) : t.ow;
        const uint32_t plane = t.oh * ow;
        const uint32_t rowPitch = 2 * t.width;
        const auto plan = this->PlanResidentTasks(core);
        uint32_t iter = 0;
        for (uint32_t task = plan.first; task < plan.end; task += plan.step, ++iter) {
            const uint32_t batch = task / plan.rowsPerBatch;
            const uint32_t row = task % plan.rowsPerBatch * t.rowTile;
            const bool nextSlotUse = task + 2 * plan.step < plan.end;
            const uint32_t slot = iter & 1;
            const auto inEv = static_cast<TEventID>(slot);
            const auto outEv = static_cast<TEventID>(2 + slot);
            const auto in = ub.GetWithOffset<T>(tileElems, slot * tileElems * sizeof(T));
            const auto out = ub.GetWithOffset<T>(tileElems, (2 + slot) * tileElems * sizeof(T));
            const int64_t from = static_cast<int64_t>(core * kResidentHalfOutputSlots + iter % kResidentHalfOutputSlots) * slotStride + sub * phaseElems;
            CrossCoreWaitFlag<2>(slot);
            if (iter >= 2) WaitFlag<HardEvent::V_MTE2>(inEv);
            DataCopy(in, ypSlots[from], phaseElems);
            DataCopy(in[phaseElems], ypSlots[from + slotPhaseElems], phaseElems);
            if (task + kResidentHalfOutputSlots * plan.step < plan.end)
                CrossCoreSetFlag<2, PIPE_MTE2>(2 + slot);
            PhaseSync<HardEvent::MTE2_V>(inEv);
            if (iter >= 2) WaitFlag<HardEvent::MTE3_V>(outEv);

            uint64_t src[16], dst[16];
            const uint64_t p0 = reinterpret_cast<uint64_t>(in.GetPhyAddr());
            const uint64_t p1 = reinterpret_cast<uint64_t>(in[phaseElems].GetPhyAddr());
            const uint64_t d0 = reinterpret_cast<uint64_t>(out.GetPhyAddr());
            constexpr uint32_t colStride = 16 * sizeof(T);
            const uint16_t srcRep = 8 * colStride / 32;
            for (uint32_t x = 0; x < 8; ++x) {
                src[2 * x] = p0 + x * colStride;
                src[2 * x + 1] = p1 + x * colStride;
            }
            if constexpr (sizeof(T) == 2) {
                for (uint32_t x = 0; x < 16; ++x) dst[x] = d0 + x * 2 * m * sizeof(T);
            } else {
                for (uint32_t x = 0; x < 8; ++x) {
                    dst[2 * x] = d0 + x * 2 * m * sizeof(T);
                    dst[2 * x + 1] = dst[2 * x] + 32;
                }
            }
            for (uint32_t group = 0; group < n / 16; ++group) {
                TransDataTo5HD<T>(dst, src, {false, false, static_cast<uint8_t>(m / 8), 16 / C0, srcRep});
                if constexpr (sizeof(T) == 4) {
                    for (uint32_t x = 0; x < 16; ++x) {
                        src[x] += 32;
                        dst[x] += 2 * m * C0 * sizeof(T);
                    }
                    TransDataTo5HD<T>(dst, src, {false, false, static_cast<uint8_t>(m / 8), 16 / C0, srcRep});
                }
                for (uint32_t x = 0; x < 16; ++x) {
                    src[x] += m * colStride - (sizeof(T) == 4 ? 32 : 0);
                    dst[x] += 2 * m * C0 * sizeof(T);
                }
            }

            if (nextSlotUse) SetFlag<HardEvent::V_MTE2>(inEv);
            PhaseSync<HardEvent::V_MTE3>(outEv);
            const int64_t base = (static_cast<int64_t>(batch) * t.outChannels + sub * n) * plane +
                (2 * row + plan.py) * ow;
            const uint32_t remaining = phaseH[plan.py] - row;
            const uint32_t rows = remaining < t.rowTile ? remaining : t.rowTile;
            if (ow == rowPitch) {
                const DataCopyParams copy{static_cast<uint16_t>(n), static_cast<uint16_t>(ow / C0),
                    static_cast<uint16_t>((2 * m - rowPitch) / C0), static_cast<uint16_t>((plane - ow) / C0)};
                for (uint32_t r = 0; r < rows; ++r) DataCopy(y[base + 2 * r * ow], out[r * rowPitch], copy);
            } else {
                const uint32_t rounded = t.alignedPhase ? (ow + C0 - 1) / C0 * C0 : rowPitch;
                const DataCopyExtParams copy{static_cast<uint16_t>(n), static_cast<uint32_t>(ow * sizeof(T)),
                    (2 * m - rounded) / C0, static_cast<uint32_t>((plane - ow) * sizeof(T)), 0};
                for (uint32_t r = 0; r < rows; ++r) DataCopyPad(y[base + 2 * r * ow], out[r * rowPitch], copy);
            }
            if (nextSlotUse) SetFlag<HardEvent::MTE3_V>(outEv);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void PackAndStoreResidentFp32(uint32_t id, uint32_t workers) {
        const uint32_t weightGroups = t.inChannels / C0;
        const uint32_t weightWorkers = weightGroups < workers / 3 ? weightGroups : workers / 3;
        const bool splitRows = t.numChunks == 2;
        const uint32_t height = t.height;
        const uint32_t firstRows = splitRows ? t.chunkSpan + 1 : height;
        if (id < weightWorkers) {
            PackWeights(id, weightWorkers);
        } else {
            PackInputRows(0, splitRows ? 1 : t.batches, 0, firstRows, id - weightWorkers, workers - weightWorkers);
        }
        CrossCoreSetFlag<0, PIPE_MTE3>(8);
        CrossCoreWaitFlag<0>(8);
        CrossCoreSetFlag<2, PIPE_MTE3>(9);
        if (splitRows) {
            uint32_t tailWorkers = workers;
            if (t.batches > 1) {
                tailWorkers = workers * (height - firstRows) / (t.batches * height - firstRows);
                if (tailWorkers == 0) tailWorkers = 1;
            }
            if (id < tailWorkers) {
                PackInputRows(0, 1, firstRows, height, id, tailWorkers);
            } else {
                PackInputRows(1, t.batches - 1, 0, height, id - tailWorkers, workers - tailWorkers);
            }
            CrossCoreSetFlag<0, PIPE_MTE3>(8);
            CrossCoreWaitFlag<0>(8);
            CrossCoreSetFlag<2, PIPE_MTE3>(9);
        }
        StoreResident(id >> 1, id & 1);
    }

    __aicore__ inline void StoreFullInput(uint32_t chunk, uint32_t aicIdx, uint32_t sub,
                                         uint32_t& iter, uint32_t total) {
        const uint32_t planCore = (chunk & 1) ? (t.cubeCores - 1 - aicIdx) : aicIdx;
        const auto plan = PlanChunkLpt(chunk, planCore);
        const uint32_t width = t.width, ow = t.ow, n = t.nTile;
        const uint32_t rows = t.rowTile, channels = n / 2;
        const uint32_t m = rows * width;
        const uint32_t phaseElems = m * channels;
        const uint32_t yPlane = t.oh * ow;
        const auto src0 = ub.GetWithOffset<T>(phaseElems, 0);
        const auto src1 = ub.GetWithOffset<T>(phaseElems, phaseElems * sizeof(T));
        const auto out = ub.GetWithOffset<T>(2 * phaseElems, 2 * phaseElems * sizeof(T));
        const DataCopyParams store{static_cast<uint16_t>(channels), static_cast<uint16_t>(ow / C0),
            static_cast<uint16_t>((2 * m - ow) / C0), static_cast<uint16_t>((yPlane - ow) / C0)};
        const uint8_t repeats = m / 8;
        const uint64_t rowBytes = 2 * m * sizeof(T);
        constexpr uint64_t colBytes = 16 * sizeof(T);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);

        for (uint32_t li = 0; li < plan.myTotal; ++li, ++iter) {
            uint32_t py, batch, nIdx;
            int32_t row;
            this->GetFullInputTask(plan, li, py, batch, nIdx, row);
            const uint32_t slot = iter & 1;
            const int64_t from = static_cast<int64_t>(aicIdx * 2 + slot) * slotStride + sub * phaseElems;
            CrossCoreWaitFlag<2>(slot);
            DataCopy(src0, ypSlots[from], phaseElems);
            DataCopy(src1, ypSlots[from + slotPhaseElems], phaseElems);
            if (iter + 2 < total) CrossCoreSetFlag<2, PIPE_MTE2>(2 + slot);
            PhaseSync<HardEvent::MTE2_V>();

            const int64_t yOff = (static_cast<int64_t>(batch) * t.outChannels + nIdx * n + sub * channels) * yPlane +
                (2 * row + py) * ow;
            uint64_t src[16], dest[16];
            const uint64_t s0 = reinterpret_cast<uint64_t>(src0.GetPhyAddr());
            const uint64_t s1 = reinterpret_cast<uint64_t>(src1.GetPhyAddr());
            const uint64_t base = reinterpret_cast<uint64_t>(out.GetPhyAddr());
            for (uint32_t k = 0; k < 8; ++k) {
                src[2 * k] = s0 + k * colBytes;
                src[2 * k + 1] = s1 + k * colBytes;
                dest[2 * k] = base + k * rowBytes;
                dest[2 * k + 1] = base + k * rowBytes + 32;
            }
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            for (uint32_t c = 0; c < channels / 16; ++c) {
                TransDataTo5HD<T>(dest, src, {false, false, repeats, 16 / C0, 8 * 16 / C0});
                for (uint32_t k = 0; k < 16; ++k) {
                    src[k] += 32;
                    dest[k] += C0 * rowBytes;
                }
                TransDataTo5HD<T>(dest, src, {false, false, repeats, 16 / C0, 8 * 16 / C0});
                for (uint32_t k = 0; k < 16; ++k) {
                    src[k] += m * colBytes - 32;
                    dest[k] += C0 * rowBytes;
                }
            }
            PhaseSync<HardEvent::V_MTE3>(EVENT_ID0);
            for (uint32_t j = 0; j < rows; ++j) {
                DataCopy(y[yOff + 2 * j * ow], out[j * ow], store);
            }
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            PhaseSync<HardEvent::V_MTE2>();
        }
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

public:
    __aicore__ inline void Run(GM_ADDR xx, GM_ADDR ww, GM_ADDR yy, GM_ADDR workspace,
                               const ConvTranspose2DPlan& td) {
        this->Bind(workspace, td);
        x.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(xx));
        w.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ww));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(yy));
        pipe.InitBuffer(ub, kPackUbBytes);

        const uint32_t aivId = GetBlockIdx();
        const uint32_t aivNum = 2 * t.cubeCores;
        const uint32_t subIdx = aivId & 1;
        const uint32_t aicIdx = aivId >> 1;
        uint32_t totalMyTasks = 0;
        if constexpr (FullInput) {
            for (uint32_t c = 0; c < t.numChunks; ++c) {
                const uint32_t planCore = (c & 1) ? (t.cubeCores - 1 - aicIdx) : aicIdx;
                totalMyTasks += PlanChunkLpt(c, planCore).myTotal;
            }
        } else {
            totalMyTasks = ResidentWeights ? 0 :
                (RowBand ? this->CountBands(aicIdx) : CountTotalMyTasks(aicIdx));
        }

        if constexpr (kResidentFp32) {
            PackAndStoreResidentFp32(aivId, aivNum);
            return;
        }
        PackWeights(aivId, aivNum);
        if constexpr (ResidentWeights) {
            CrossCoreSetFlag<0, PIPE_MTE3>(8);
            CrossCoreWaitFlag<0>(8);
            CrossCoreSetFlag<2, PIPE_MTE3>(10);
        }
        PackInputChunk(0, aivId, aivNum);
        CrossCoreSetFlag<0, PIPE_MTE3>(8);
        CrossCoreWaitFlag<0>(8);
        CrossCoreSetFlag<2, PIPE_MTE3>(9);

        uint32_t globalIter = 0;
        for (uint32_t c = 0; c < t.numChunks; ++c) {
            if (c + 1 < t.numChunks) {
                PackInputChunk(c + 1, aivId, aivNum);
                CrossCoreSetFlag<0, PIPE_MTE3>(8);
                CrossCoreWaitFlag<0>(8);
                CrossCoreSetFlag<2, PIPE_MTE3>(9);
            }
            if constexpr (ResidentWeights) {
                if (c + 1 == t.numChunks) StoreResident(aicIdx, subIdx);
            } else if constexpr (FullInput) {
                StoreFullInput(c, aicIdx, subIdx, globalIter, totalMyTasks);
            } else if constexpr (RowBand) {
                StoreBands(c, aicIdx, subIdx, globalIter, totalMyTasks);
            } else {
                StoreChunk(c, aicIdx, subIdx, globalIter, totalMyTasks);
            }
        }
    }
};

template<typename T>
class ResidentHalfEightCube : private HybridPhaseWorkspace<T, false, false> {
    using HybridPhaseWorkspace<T, false, false>::C0;
    using HybridPhaseWorkspace<T, false, false>::kFractalElems;
    using HybridPhaseWorkspace<T, false, false>::t;
    using HybridPhaseWorkspace<T, false, false>::xp;
    using HybridPhaseWorkspace<T, false, false>::wp;
    using HybridPhaseWorkspace<T, false, false>::ypSlots;
    using HybridPhaseWorkspace<T, false, false>::filterH;
    using HybridPhaseWorkspace<T, false, false>::filterW;
    using HybridPhaseWorkspace<T, false, false>::wpPhaseOffset;
    using HybridPhaseWorkspace<T, false, false>::slotPhaseElems;
    using HybridPhaseWorkspace<T, false, false>::slotStride;

    TPipe pipe;
    TBuf<TPosition::A1> a1Buf;
    TBuf<TPosition::B1> b1Buf;
    TBuf<TPosition::A2> a2Buf;
    TBuf<TPosition::B2> b2Buf;
    TBuf<TPosition::CO1> cBuf;
    TBuf<TPosition::C1> biasL1;
    TBuf<TPosition::C2> biasBT;

    static constexpr uint16_t kM = 128;
    static constexpr uint16_t kN = sizeof(T) == 2 ? 128 : 64;
    static constexpr uint16_t kK = sizeof(T) == 2 ? 128 : 64;
    TBuf<TPosition::A1> a1Buf0, a1Buf1;
    TBuf<TPosition::A2> a2Buf0, a2Buf1;
    TBuf<TPosition::B2> b2Buf0, b2Buf1;
    TBuf<TPosition::CO1> cBuf0, cBuf1;

    template<bool Slot, bool First = false>
    __aicore__ inline void LoadStep(const LocalTensor<T>& a1, const LocalTensor<T>& b1,
                                    LoadData3DParamsV2<T>& load, uint32_t k) {
        constexpr TEventID ev = Slot ? EVENT_ID7 : EVENT_ID6;
        const auto a2 = (Slot ? a2Buf1 : a2Buf0).template Get<T>();
        const auto b2 = (Slot ? b2Buf1 : b2Buf0).template Get<T>();
        WaitFlag<HardEvent::M_MTE1>(ev);
        load.kStartPt = k;
        if constexpr (First) LoadData(a2, a1, load);
        else LoadData<T, kReuseLoad3dParams>(a2, a1, load);
        LoadData2DParams ld{};
        ld.srcStride = 1;
        ld.repeatTimes = kK / C0 * (kN / 16);
        LoadData(b2, b1[k * kN], ld);
        SetFlag<HardEvent::MTE1_M>(ev);
    }

    template<bool Slot>
    __aicore__ inline void MultiplyStep(const LocalTensor<float>& acc, bool first, bool last) {
        constexpr TEventID ev = Slot ? EVENT_ID7 : EVENT_ID6;
        const auto a2 = (Slot ? a2Buf1 : a2Buf0).template Get<T>();
        const auto b2 = (Slot ? b2Buf1 : b2Buf0).template Get<T>();
        WaitFlag<HardEvent::MTE1_M>(ev);
        MmadParams mm{};
        mm.m = kM;
        mm.n = kN;
        mm.k = kK;
        mm.unitFlag = last ? 3 : 2;
        mm.cmatrixSource = first && t.hasBias;
        mm.cmatrixInitVal = first && !t.hasBias;
        if (mm.cmatrixSource) Mmad(acc, a2, b2, biasBT.Get<float>(), mm);
        else Mmad(acc, a2, b2, mm);
        SetFlag<HardEvent::M_MTE1>(ev);
    }

    template<uint32_t Px, TEventID FixEvent = EVENT_ID0>
    __aicore__ inline void ComputePairedColumn(const LocalTensor<T>& a1, const LocalTensor<float>& acc,
                                              uint32_t py, uint16_t live, bool waitFix = false) {
        const uint32_t p = 2 * py;
        const auto b1 = b1Buf.Get<T>()[(wpPhaseOffset[p + Px] - wpPhaseOffset[p]) * kFractalElems];
        const uint32_t kTotal = t.inChannels * filterH[py] * filterW[Px];
        LoadData3DParamsV2<T> load{};
        load.padList[1] = Px;
        load.padList[3] = t.rowTile + py - live;
        load.l1H = live;
        load.l1W = t.width;
        load.channelSize = t.inChannels;
        load.mExtension = kM;
        load.kExtension = kK;
        load.strideW = load.strideH = 1;
        load.filterW = filterW[Px];
        load.filterH = filterH[py];
        load.dilationFilterW = load.dilationFilterH = 1;

        LoadStep<false, true>(a1, b1, load, 0);
        LoadStep<true>(a1, b1, load, kK);
        if (waitFix) WaitFlag<HardEvent::FIX_M>(FixEvent);
        MultiplyStep<false>(acc, true, false);
        for (uint32_t k = 2 * kK; k < kTotal; k += 2 * kK) {
            LoadStep<false>(a1, b1, load, k);
            MultiplyStep<true>(acc, false, false);
            LoadStep<true>(a1, b1, load, k + kK);
            MultiplyStep<false>(acc, false, false);
        }
        MultiplyStep<true>(acc, false, true);
    }

    template<bool Slot>
    __aicore__ inline void ComputePairedTile(const LocalTensor<T>& a1, uint32_t py, uint16_t live,
                                           uint32_t iter, int64_t yOff) {
        constexpr QuantMode_t qmode = sizeof(T) == 2 ? QuantMode_t::F322F16 : QuantMode_t::NoQuant;
        constexpr uint32_t dstStride = sizeof(T) == 2 ? kM : 2 * kM;
        if constexpr (sizeof(T) == 4) {
            // Consecutive NZ channel groups can share one Fixpipe transfer.
            constexpr TEventID ev = Slot ? EVENT_ID1 : EVENT_ID0;
            const auto acc = (Slot ? cBuf1 : cBuf0).template Get<float>();
            ComputePairedColumn<0, ev>(a1, acc, py, live, iter >= 2);
            ComputePairedColumn<1>(a1, acc[kM * kN], py, live);
            if (iter >= kResidentHalfOutputSlots) CrossCoreWaitFlag<2>(2 + Slot);
            const FixpipeParamsV220 fix{2 * kN, kM, kM, dstStride, false, qmode, 0, 1, 0, 0, 3};
            Fixpipe<T, float, CFG_NZ>(ypSlots[yOff], acc, fix);
            SetFlag<HardEvent::FIX_M>(ev);
        } else {
            const FixpipeParamsV220 fix{kN, kM, kM, dstStride, false, qmode, 0, 1, 0, 0, 3};
            const auto even = cBuf0.Get<float>();
            const auto odd = cBuf1.Get<float>();
            ComputePairedColumn<0>(a1, even, py, live, iter != 0);
            Fixpipe<T, float, CFG_NZ>(ypSlots[yOff], even, fix);
            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
            ComputePairedColumn<1, EVENT_ID1>(a1, odd, py, live, iter != 0);
            Fixpipe<T, float, CFG_NZ>(ypSlots[yOff + slotPhaseElems], odd, fix);
            SetFlag<HardEvent::FIX_M>(EVENT_ID1);
        }
    }

    __aicore__ inline bool TaskNeedsNextChunk(uint32_t task, uint32_t rowsPerBatch) const {
        const uint32_t batch = task / rowsPerBatch;
        const uint32_t row = task % rowsPerBatch * t.rowTile;
        if constexpr (sizeof(T) == 4) return batch != 0 || row >= t.chunkSpan;
        return (t.batches > 1 ? batch : row) >= t.chunkSpan;
    }

    template<bool Slot>
    __aicore__ inline uint16_t PrefetchInput(uint32_t task, uint32_t rowsPerBatch, uint32_t py) {
        constexpr TEventID ev = Slot ? EVENT_ID5 : EVENT_ID4;
        const uint32_t batch = task / rowsPerBatch;
        const uint32_t row = task % rowsPerBatch * t.rowTile;
        const uint32_t width = t.width;
        const uint32_t plane = t.height * width;
        const uint32_t channelBlock = t.inChannels / C0;
        const uint16_t live = row + t.rowTile + py > t.height ? t.height - row : t.rowTile + py;
        const int64_t xOff = (static_cast<int64_t>(batch) * channelBlock * plane + row * width) * C0;
        const auto a1 = (Slot ? a1Buf1 : a1Buf0).template Get<T>();
        WaitFlag<HardEvent::MTE1_MTE2>(ev);
        DataCopy(a1, xp[xOff], {static_cast<uint16_t>(channelBlock),
            static_cast<uint16_t>(live * width), static_cast<uint16_t>(plane - live * width), 0});
        SetFlag<HardEvent::MTE2_MTE1>(ev);
        return live;
    }

    template<bool Slot, typename Plan>
    __aicore__ inline void ComputeTask(const Plan& plan, uint32_t task, uint32_t iter, uint32_t core,
                                       uint16_t& live, bool& inputReady) {
        constexpr TEventID ev = Slot ? EVENT_ID5 : EVENT_ID4;
        const uint32_t next = task + plan.step;
        const bool prefetch = next < plan.end && (inputReady || !TaskNeedsNextChunk(next, plan.rowsPerBatch));
        uint16_t nextLive = 0;
        if (prefetch) nextLive = PrefetchInput<!Slot>(next, plan.rowsPerBatch, plan.py);

        const auto a1 = (Slot ? a1Buf1 : a1Buf0).template Get<T>();
        const int64_t yOff = static_cast<int64_t>(kResidentHalfOutputSlots * core + iter % kResidentHalfOutputSlots) * slotStride;
        WaitFlag<HardEvent::MTE2_MTE1>(ev);
        if constexpr (sizeof(T) == 2) {
            if (iter >= kResidentHalfOutputSlots) CrossCoreWaitFlag<2>(2 + Slot);
        }
        ComputePairedTile<Slot>(a1, plan.py, live, iter, yOff);
        SetFlag<HardEvent::MTE1_MTE2>(ev);
        CrossCoreSetFlag<2, PIPE_FIX>(Slot);

        if (next < plan.end && !prefetch) {
            CrossCoreWaitFlag<2>(9);
            inputReady = true;
            nextLive = PrefetchInput<!Slot>(next, plan.rowsPerBatch, plan.py);
        }
        live = nextLive;
    }

#ifndef CONV_TRANSPOSE2_D_EIGHT_SLOT_PREFIX_H
#define CONV_TRANSPOSE2_D_EIGHT_SLOT_PREFIX_H

    static constexpr uint32_t kPrefixCi = 64;
    static constexpr TEventID kHeavyTailEvent = EVENT_ID4;

    __aicore__ inline void LoadHeavyInput(const LocalTensor<T>& dst, uint32_t task,
                                        uint32_t rowsPerBatch, uint32_t firstCi, uint32_t channels) {
        const uint32_t width = t.width;
        const uint32_t plane = t.height * width;
        const uint32_t row = (task % rowsPerBatch) * t.rowTile;
        const uint32_t batch = task / rowsPerBatch;
        const uint32_t live = t.height - row < t.rowTile + 1 ? t.height - row : t.rowTile + 1;
        const uint16_t blocks = live * width;
        const int64_t from = (static_cast<int64_t>(batch) * t.inChannels / C0 * plane
                            + firstCi / C0 * plane + row * width) * C0;
        DataCopy(dst, xp[from], {static_cast<uint16_t>(channels / C0), blocks,
                               static_cast<uint16_t>(plane - blocks), 0});
    }

    template<uint32_t Px, TEventID FixEvent>
    __aicore__ inline void ComputeHeavyPrefixColumn(const LocalTensor<T>& prefix,
                                                  const LocalTensor<T>& tail,
                                                  const LocalTensor<float>& acc,
                                                  uint16_t live, bool waitFix) {
        constexpr uint32_t filterWidth = 1 + Px;
        constexpr uint32_t prefixK = kPrefixCi * 2 * filterWidth;
        const uint32_t tailCi = t.inChannels - kPrefixCi;
        const uint32_t tailK = tailCi * 2 * filterWidth;
        const auto b1 = b1Buf.Get<T>()[(wpPhaseOffset[2 + Px] - wpPhaseOffset[2]) * kFractalElems];
        const auto tailW = b1[prefixK * kN];
        LoadData3DParamsV2<T> load{};
        load.padList[1] = Px;
        load.padList[3] = t.rowTile + 1 - live;
        load.l1H = live;
        load.l1W = t.width;
        load.channelSize = kPrefixCi;
        load.mExtension = kM;
        load.kExtension = kK;
        load.strideW = 1;
        load.strideH = 1;
        load.filterW = filterWidth;
        load.filterH = 2;
        load.dilationFilterW = 1;
        load.dilationFilterH = 1;

        LoadStep<false, true>(prefix, b1, load, 0);
        if constexpr (Px == 1) LoadStep<true>(prefix, b1, load, kK);
        if (waitFix) WaitFlag<HardEvent::FIX_M>(FixEvent);
        MultiplyStep<false>(acc, true, false);

        load.channelSize = tailCi;
        if constexpr (Px == 0) {
            WaitFlag<HardEvent::MTE2_MTE1>(kHeavyTailEvent);
            LoadStep<true, true>(tail, tailW, load, 0);
        }
        for (uint32_t k = Px == 0 ? kK : 0; k < tailK; k += 2 * kK) {
            if constexpr (Px == 1) {
                if (k == 0) LoadStep<false, true>(tail, tailW, load, k);
                else LoadStep<false>(tail, tailW, load, k);
            } else {
                LoadStep<false>(tail, tailW, load, k);
            }
            MultiplyStep<true>(acc, false, false);
            LoadStep<true>(tail, tailW, load, k + kK);
            MultiplyStep<false>(acc, false, false);
        }
        MultiplyStep<true>(acc, false, true);
    }

    template<typename Plan>
    __aicore__ inline void RunHeavyPrefix(const Plan& plan, uint32_t core, uint32_t prefixElems) {
        const auto tail = a1Buf0.Get<T>();
        const auto prefixes = a1Buf1.Get<T>();
        const auto even = cBuf0.Get<float>();
        const auto odd = cBuf1.Get<float>();
        const FixpipeParamsV220 fix{kN, kM, kM, kM, false, QuantMode_t::F322F16, 0, 1, 0, 0, 3};
        bool inputReady = t.numChunks == 1 || TaskNeedsNextChunk(plan.first, plan.rowsPerBatch);
        if (t.numChunks > 1 && inputReady) CrossCoreWaitFlag<2>(9);
        LoadHeavyInput(prefixes, plan.first, plan.rowsPerBatch, 0, kPrefixCi);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);

        uint32_t iter = 0;
        for (uint32_t task = plan.first; task < plan.end; task += plan.step, ++iter) {
            const uint32_t slot = iter & 1;
            const auto prefixEvent = slot ? EVENT_ID2 : EVENT_ID5;
            const auto nextPrefixEvent = slot ? EVENT_ID5 : EVENT_ID2;
            const uint32_t next = task + plan.step;
            const bool hasNext = next < plan.end;
            const bool prefetch = hasNext && (inputReady || !TaskNeedsNextChunk(next, plan.rowsPerBatch));
            const auto prefix = prefixes[slot * prefixElems];
            const auto nextPrefix = prefixes[(slot ^ 1) * prefixElems];
            const uint32_t row = (task % plan.rowsPerBatch) * t.rowTile;
            const uint16_t live = t.height - row < t.rowTile + 1 ? t.height - row : t.rowTile + 1;
            const int64_t yOff = static_cast<int64_t>(kResidentHalfOutputSlots * core + iter % kResidentHalfOutputSlots) * slotStride;

            if (iter) WaitFlag<HardEvent::MTE1_MTE2>(kHeavyTailEvent);
            LoadHeavyInput(tail, task, plan.rowsPerBatch, kPrefixCi, t.inChannels - kPrefixCi);
            SetFlag<HardEvent::MTE2_MTE1>(kHeavyTailEvent);
            WaitFlag<HardEvent::MTE2_MTE1>(prefixEvent);
            if (prefetch) {
                LoadHeavyInput(nextPrefix, next, plan.rowsPerBatch, 0, kPrefixCi);
                SetFlag<HardEvent::MTE2_MTE1>(nextPrefixEvent);
            }
            if (iter >= kResidentHalfOutputSlots) CrossCoreWaitFlag<2>(2 + slot);

            ComputeHeavyPrefixColumn<0, EVENT_ID0>(prefix, tail, even, live, iter != 0);
            Fixpipe<T, float, CFG_NZ>(ypSlots[yOff], even, fix);
            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
            ComputeHeavyPrefixColumn<1, EVENT_ID1>(prefix, tail, odd, live, iter != 0);
            if (hasNext) SetFlag<HardEvent::MTE1_MTE2>(kHeavyTailEvent);
            Fixpipe<T, float, CFG_NZ>(ypSlots[yOff + slotPhaseElems], odd, fix);
            SetFlag<HardEvent::FIX_M>(EVENT_ID1);
            CrossCoreSetFlag<2, PIPE_FIX>(slot);

            if (hasNext && !prefetch) {
                CrossCoreWaitFlag<2>(9);
                inputReady = true;
                LoadHeavyInput(nextPrefix, next, plan.rowsPerBatch, 0, kPrefixCi);
                SetFlag<HardEvent::MTE2_MTE1>(nextPrefixEvent);
            }
        }
    }

#endif

    template<typename Plan>
    __aicore__ inline void RunPaired(const Plan& plan, uint32_t core, uint32_t aElems, uint32_t aSlots) {
        const uint32_t prefixElems = (t.rowTile + 1) * t.width * kPrefixCi;
        const bool heavyPrefix = sizeof(T) == 2 && aSlots == 1 && plan.py == 1 &&
            filterH[1] == 2 && filterW[0] == 1 && filterW[1] == 2 &&
            (aElems + prefixElems + 6 * t.inChannels * kN) * sizeof(T)
                + (t.hasBias ? kN * sizeof(float) : 0) <= 512 * 1024;
        pipe.InitBuffer(a1Buf0, (aElems - (heavyPrefix ? prefixElems : 0)) * sizeof(T));
        if (heavyPrefix) pipe.InitBuffer(a1Buf1, 2 * prefixElems * sizeof(T));
        else if (aSlots >= 2) pipe.InitBuffer(a1Buf1, aElems * sizeof(T));
        pipe.InitBuffer(a2Buf0, kM * kK * sizeof(T));
        pipe.InitBuffer(a2Buf1, kM * kK * sizeof(T));
        pipe.InitBuffer(b2Buf0, kN * kK * sizeof(T));
        pipe.InitBuffer(b2Buf1, kN * kK * sizeof(T));
        constexpr uint32_t accBytes = kM * kN * sizeof(float) * (sizeof(T) == 4 ? 2 : 1);
        pipe.InitBuffer(cBuf0, accBytes);
        pipe.InitBuffer(cBuf1, accBytes);
        if (plan.first >= plan.end) return;

        bool inputReady = t.numChunks == 1;
        uint32_t iter = 0;
        if (heavyPrefix) {
            RunHeavyPrefix(plan, core, prefixElems);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
            return;
        }
        if (aSlots >= 2) {
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
            uint16_t live = PrefetchInput<false>(plan.first, plan.rowsPerBatch, plan.py);
            for (uint32_t task = plan.first; task < plan.end; task += plan.step) {
                ComputeTask<false>(plan, task, iter++, core, live, inputReady);
                task += plan.step;
                if (task >= plan.end) break;
                ComputeTask<true>(plan, task, iter++, core, live, inputReady);
            }
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
        } else {
            const auto a1 = a1Buf0.template Get<T>();
            const uint32_t width = t.width;
            const uint32_t plane = t.height * width;
            const uint32_t channelBlock = t.inChannels / C0;
            for (uint32_t task = plan.first; task < plan.end; task += plan.step, ++iter) {
                if (!inputReady && TaskNeedsNextChunk(task, plan.rowsPerBatch)) {
                    CrossCoreWaitFlag<2>(9);
                    inputReady = true;
                }
                if (iter) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
                const uint32_t batch = task / plan.rowsPerBatch;
                const uint32_t row = task % plan.rowsPerBatch * t.rowTile;
                const uint16_t live = row + t.rowTile + plan.py > t.height ? t.height - row : t.rowTile + plan.py;
                const int64_t xOff = (static_cast<int64_t>(batch) * channelBlock * plane + row * width) * C0;
                DataCopy(a1, xp[xOff], {static_cast<uint16_t>(channelBlock),
                    static_cast<uint16_t>(live * width), static_cast<uint16_t>(plane - live * width), 0});
                PhaseSync<HardEvent::MTE2_MTE1>(EVENT_ID4);
                const uint32_t slot = iter & 1;
                if (iter >= kResidentHalfOutputSlots) CrossCoreWaitFlag<2>(2 + slot);
                const int64_t yOff = static_cast<int64_t>(kResidentHalfOutputSlots * core + iter % kResidentHalfOutputSlots) * slotStride;
                ComputePairedTile<false>(a1, plan.py, live, iter, yOff);
                if (task + plan.step < plan.end) SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
                CrossCoreSetFlag<2, PIPE_FIX>(slot);
            }
        }
        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        if (sizeof(T) == 2 || iter > 1) WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
    }

    __aicore__ inline void ComputeColumn(const LocalTensor<T>& a1, uint32_t px, uint32_t py,
                                         uint16_t live, uint32_t iter, int64_t yOff, uint32_t& abSlot) {
        const uint16_t m = t.mTile;
        const uint16_t n = t.nTile;
        const uint32_t p = py * 2;
        const uint32_t kTotal = t.inChannels * filterH[py] * filterW[px];
        const auto b1 = b1Buf.Get<T>()[(wpPhaseOffset[p + px] - wpPhaseOffset[p]) * kFractalElems];
        const auto acc = cBuf.Get<float>()[px * m * n];
        const auto fixEvent = static_cast<TEventID>(px);
        if (iter) WaitFlag<HardEvent::FIX_M>(fixEvent);

        LoadData3DParamsV2<T> load{};
        load.padList[1] = px;
        load.padList[3] = t.rowTile + py - live;
        load.l1H = live;
        load.l1W = t.width;
        load.channelSize = t.inChannels;
        load.mExtension = m;
        load.strideW = load.strideH = 1;
        load.filterW = filterW[px];
        load.filterH = filterH[py];
        load.dilationFilterW = load.dilationFilterH = 1;

        MmadParams mm{};
        mm.m = m;
        mm.n = n;
        for (uint32_t k = 0; k < kTotal; k += t.kTile, abSlot ^= 1) {
            const uint16_t kActual = kTotal - k < t.kTile ? kTotal - k : t.kTile;
            const auto event = static_cast<TEventID>(EVENT_ID6 + abSlot);
            const auto a2 = a2Buf.Get<T>()[abSlot * m * t.kTile];
            const auto b2 = b2Buf.Get<T>()[abSlot * n * t.kTile];
            WaitFlag<HardEvent::M_MTE1>(event);

            load.kExtension = kActual;
            load.kStartPt = k;
            if (k) LoadData<T, kReuseLoad3dParams>(a2, a1, load);
            else LoadData(a2, a1, load);
            LoadData2DParams ld{};
            ld.srcStride = 1;
            ld.repeatTimes = kActual / C0 * (n / 16);
            LoadData(b2, b1[k * n], ld);
            PhaseSync<HardEvent::MTE1_M>(event);

            if constexpr (sizeof(T) == 4) {
                if (m == 16 && k) PipeBarrier<PIPE_M>();
            }
            mm.k = kActual;
            mm.unitFlag = k + kActual == kTotal ? 3 : 2;
            mm.cmatrixSource = !k && t.hasBias;
            mm.cmatrixInitVal = !k && !t.hasBias;
            if (mm.cmatrixSource) Mmad(acc, a2, b2, biasBT.Get<float>(), mm);
            else Mmad(acc, a2, b2, mm);
            SetFlag<HardEvent::M_MTE1>(event);
        }
        if constexpr (sizeof(T) == 2) {
            const FixpipeParamsV220 fix{n, m, m, m, false, QuantMode_t::F322F16, 0, 1, 0, 0, 3};
            Fixpipe<T, float, CFG_NZ>(ypSlots[yOff + px * slotPhaseElems], acc, fix);
        } else {
            FixpipeParamsV220 fix{};
            fix.nSize = n;
            fix.mSize = m;
            fix.srcStride = m;
            fix.dstStride = 2 * m;
            fix.unitFlag = 3;
            Fixpipe<T, float, CFG_NZ>(ypSlots[yOff + px * slotPhaseElems], acc, fix);
        }
        SetFlag<HardEvent::FIX_M>(fixEvent);
    }

public:
    __aicore__ inline void Run(GM_ADDR bb, GM_ADDR workspace, const ConvTranspose2DPlan& td) {
        this->Bind(workspace, td);
        const uint32_t channelBlock = t.inChannels / C0;
        const uint32_t n = t.nTile;
        const uint32_t width = t.width;
        const uint32_t plane = t.height * width;
        const uint32_t core = GetBlockIdx();
        const auto plan = this->PlanResidentTasks(core);
        const uint32_t py = plan.py;
        const uint32_t aElems = (t.rowTile + py) * width * t.inChannels;
        const uint32_t aSlots = sizeof(T) == 4 ? 2 : 2 - py;
        const uint32_t bElems = (1 + py) * 3 * t.inChannels * n;
        pipe.InitBuffer(b1Buf, bElems * sizeof(T));
        if (t.hasBias) {
            GlobalTensor<float> bias;
            bias.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bb));
            pipe.InitBuffer(biasL1, (n * sizeof(float) + 63) / 64 * 64);
            pipe.InitBuffer(biasBT, n * sizeof(float));
            DataCopy(biasL1.Get<float>(), bias, {1, static_cast<uint16_t>(n / 8), 0, 0});
            PhaseSync<HardEvent::MTE2_MTE1>(EVENT_ID3);
            DataCopy(biasBT.Get<float>(), biasL1.Get<float>(), {1, static_cast<uint16_t>(n / 16), 0, 0});
            PhaseSync<HardEvent::MTE1_M>(EVENT_ID3);
        }

        if constexpr (sizeof(T) == 4) SetHF32Mode(false);
        uint32_t abSlot = 0;
        bool inputReady = t.numChunks == 1;
        uint32_t iter = 0;
        SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID7);
        if constexpr (sizeof(T) == 4) CrossCoreWaitFlag<2>(9);
        else CrossCoreWaitFlag<2>(10);
        DataCopy(b1Buf.Get<T>(), wp[wpPhaseOffset[2 * py] * kFractalElems],
            {1, static_cast<uint16_t>(bElems * sizeof(T) / 32), 0, 0});
        if constexpr (sizeof(T) == 2) CrossCoreWaitFlag<2>(9);
        if (t.mTile == kM && t.nTile == kN && t.kTile == kK && t.inChannels % (2 * kK) == 0) {
            RunPaired(plan, core, aElems, aSlots);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID7);
            return;
        }
        pipe.InitBuffer(a1Buf, aSlots * aElems * sizeof(T));
        pipe.InitBuffer(a2Buf, 2 * t.mTile * t.kTile * sizeof(T));
        pipe.InitBuffer(b2Buf, 2 * n * t.kTile * sizeof(T));
        pipe.InitBuffer(cBuf, 2 * t.mTile * n * sizeof(float));
        for (uint32_t task = plan.first; task < plan.end; task += plan.step, ++iter) {
            const uint32_t batch = task / plan.rowsPerBatch;
            const uint32_t row = task % plan.rowsPerBatch * t.rowTile;
            const bool needsNextChunk = sizeof(T) == 4 ? batch != 0 || row >= t.chunkSpan :
                (t.batches > 1 ? batch : row) >= t.chunkSpan;
            if (!inputReady && needsNextChunk) {
                CrossCoreWaitFlag<2>(9);
                inputReady = true;
            }

            const uint32_t aSlot = iter & (aSlots - 1);
            const auto aEvent = static_cast<TEventID>(4 + aSlot);
            if (iter >= aSlots) WaitFlag<HardEvent::MTE1_MTE2>(aEvent);
            const auto a1 = a1Buf.Get<T>()[aSlot * aElems];
            const uint16_t live = row + t.rowTile + py > t.height ? t.height - row : t.rowTile + py;
            const int64_t xOff = (static_cast<int64_t>(batch) * channelBlock * plane + row * width) * C0;
            DataCopy(a1, xp[xOff], {static_cast<uint16_t>(channelBlock),
                static_cast<uint16_t>(live * width), static_cast<uint16_t>(plane - live * width), 0});
            PhaseSync<HardEvent::MTE2_MTE1>(aEvent);

            const uint32_t slot = iter & 1;
            if (iter >= kResidentHalfOutputSlots) CrossCoreWaitFlag<2>(2 + slot);
            const int64_t yOff = static_cast<int64_t>(kResidentHalfOutputSlots * core + iter % kResidentHalfOutputSlots) * slotStride;
            ComputeColumn(a1, 0, py, live, iter, yOff, abSlot);
            ComputeColumn(a1, 1, py, live, iter, yOff, abSlot);
            if (task + aSlots * plan.step < plan.end) SetFlag<HardEvent::MTE1_MTE2>(aEvent);
            CrossCoreSetFlag<2, PIPE_FIX>(slot);
        }
        if (iter) {
            WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        }
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID7);
    }
};

#endif  // CANNJUDGE_PRIVATE_2EC5F60E96BDF1B80B77_H
__aicore__ inline ConvTranspose2DPlan ExpandTiling(const ConvTranspose2DTilingData& packed) {
    ConvTranspose2DPlan t;
    t.tasks = packed.tasks;
    t.packedPlane = packed.packedPlane;
    t.batches = packed.batches;
    t.inChannels = packed.inChannels;
    t.outChannels = packed.outChannels;
    t.height = packed.height;
    t.width = packed.width;
    t.kh = packed.kh;
    t.kw = packed.kw;
    t.oh = packed.oh;
    t.ow = packed.ow;
    t.stride = packed.stride;
    t.dilation = packed.dilation;
    t.phases = packed.phases;
    t.tiles = packed.tiles;
    t.smallRows = packed.smallRows;
    t.xLeft = packed.xLeft;
    t.cubeCores = packed.cubeCores;
    t.mTile = packed.mTile;
    t.nTile = packed.nTile;
    t.kTile = packed.kTile;
    t.c1Chunk = packed.c1Chunk;
    t.rowTile = packed.rowTile;
    t.numChunks = packed.numChunks;
    t.chunkSpan = packed.chunkSpan;
    t.alignedPhase = packed.alignedPhase;
    t.combinedFw = packed.combinedFw;
    t.pad = packed.pad;
    t.hasBias = packed.hasBias;
    t.balancedRowTiles[0] = packed.balancedRowTiles[0];
    t.balancedRowTiles[1] = packed.balancedRowTiles[1];
    return t;
}

__aicore__ inline ConvTranspose2DTilingData ReadVectorTiling(GM_ADDR tiling) {
    ConvTranspose2DTilingData packed;
    const auto words = reinterpret_cast<__gm__ const uint64_t*>(tiling);
    auto bytes = reinterpret_cast<unsigned char*>(&packed);
#pragma unroll
    for (uint32_t i = 0; i < sizeof(packed) / sizeof(uint64_t); ++i) {
        const uint64_t word = words[i];
        __builtin_memcpy(bytes + i * sizeof(word), &word, sizeof(word));
    }
    return packed;
}

struct SmallHalfGrid {
    static constexpr uint32_t batches = 0;
    static constexpr uint32_t alignedPhase = 0;
    uint32_t inChannels, outChannels, height, width, oh, ow, hasBias;

    __aicore__ explicit SmallHalfGrid(uint32_t bits)
        : inChannels(bits & 7), outChannels((bits >> 3) & 15),
          height((bits >> 7) & 31), width((bits >> 12) & 31),
          oh(2 * height - 1), ow(2 * width - 1), hasBias((bits >> 17) & 1) {}
};

struct CompactHalfGrid {
    static constexpr uint32_t alignedPhase = 64;
    uint32_t inChannels, outChannels, height, width, hasBias, oh, ow, reciprocal;
    __aicore__ explicit CompactHalfGrid(uint32_t bits)
        : inChannels(bits & 15), outChannels((bits >> 4) & 63),
          height((bits >> 10) & 15), width((bits >> 14) & 31), hasBias((bits >> 19) & 1),
          oh(2 * height - 1), ow(2 * width - 1), reciprocal(bits >> 20) {}
};

template<typename T>
__aicore__ inline void RunVectorKernel(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
                                       const ConvTranspose2DTilingData& t) {
    if (t.smallRows) {
        NsConvTranspose2D::SmallVectorKernel<T> op;
        op.Init(x, w, b, y, t);
        op.Process();
    } else {
        ReferenceKernel<T> op;
        op.Init(x, w, b, y, ExpandTiling(t));
        op.Process();
    }
}

template<uint32_t schMode>
__global__ __aicore__ void conv_transpose2_d(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR workspace,GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(ConvTranspose2DTilingData);
    if constexpr (schMode == 82) {
        const auto plan = reinterpret_cast<__gm__ const ConvTranspose2DTilingData*>(tiling)->packedPlane;
        NsConvTranspose2D::RunTapMajorHalfBands(x, w, b, y, SmallHalfGrid(plan));
    } else if constexpr (schMode == 31) {
        const auto plan = reinterpret_cast<__gm__ const ConvTranspose2DTilingData*>(tiling)->packedPlane;
        const SmallHalfGrid grid(plan);
        if (plan & (1u << 18)) {
            NsConvTranspose2D::RunBatchHalfBands(x, w, b, y, grid);
        } else {
            NsConvTranspose2D::RunShiftHalf<false, true>(x, w, b, y, grid);
        }
    } else if constexpr (schMode == 18) {
        const auto bits = reinterpret_cast<__gm__ const ConvTranspose2DTilingData*>(tiling)->packedPlane;
        NsConvTranspose2D::RunShiftHalf<true>(x, w, b, y, CompactHalfGrid(bits));
    } else if constexpr (schMode == 27) {
        const auto bits = reinterpret_cast<__gm__ const ConvTranspose2DTilingData*>(tiling)->packedPlane;
        NsConvTranspose2D::RunCompactRows(x, w, b, y, bits);
    } else if constexpr (schMode == 19) {
        const auto bits = reinterpret_cast<__gm__ const ConvTranspose2DTilingData*>(tiling)->packedPlane;
        NsConvTranspose2D::RunChannelBlockStrideTwo(x, w, b, y, tiling, bits);
    } else if constexpr (schMode == 0 || schMode == 1) {
        const auto t = ReadVectorTiling(tiling);
        if constexpr (schMode == 0) {
            RunVectorKernel<half>(x, w, b, y, t);
        } else {
            RunVectorKernel<float>(x, w, b, y, t);
        }
    } else if constexpr (schMode == 34) {
        GET_TILING_DATA_WITH_STRUCT(ConvTranspose2DTilingData, packed, tiling);
        DirectStrideTwoFp32::Run<true>(x, w, b, y, workspace, packed);
    } else if constexpr (schMode == 33) {
        GET_TILING_DATA_WITH_STRUCT(ConvTranspose2DTilingData, packed, tiling);
        DirectStrideTwo::Run(x, w, b, y, packed);
    } else if constexpr (schMode == 21) {
        GET_TILING_DATA_WITH_STRUCT(ConvTranspose2DTilingData, packed, tiling);
        DirectStrideOne::Run(x, w, b, y, packed);
    } else if constexpr (schMode == 73) {
        GET_TILING_DATA_WITH_STRUCT(ConvTranspose2DTilingData, packed, tiling);
        const auto t = ExpandTiling(packed);
        if (t.nTile == 2 * 16) {
            RunNarrowFullWeightSlices(x, w, b, y, workspace, t);
        } else {
            RunFullWeightSlices<4 * 16>(x, w, b, y, workspace, t);
        }
    } else if constexpr (schMode == 78) {
        GET_TILING_DATA_WITH_STRUCT(ConvTranspose2DTilingData, packed, tiling);
        const auto t = ExpandTiling(packed);
        if ASCEND_IS_AIV {
            ResidentHalfEightVector<half, false, false, false, true> op;
            op.Run(x, w, y, workspace, t);
        } else {
            ResidentHalfEightCube<half> op;
            op.Run(b, workspace, t);
        }
    } else if constexpr (schMode == 81) {
        GET_TILING_DATA_WITH_STRUCT(ConvTranspose2DTilingData, packed, tiling);
        const auto t = ExpandTiling(packed);
        if ASCEND_IS_AIV {
            FullInputSplitFp16Vector op;
            op.RunWideBands(x, w, y, workspace, t);
        } else {
            FullInputWideBandCube op;
            op.Run(b, workspace, t);
        }
    } else {
        GET_TILING_DATA_WITH_STRUCT(ConvTranspose2DTilingData, packed, tiling);
        const auto t = ExpandTiling(packed);
        if constexpr (schMode == 68) {
            if ASCEND_IS_AIV {
                FullInputSplitFp16Vector op;
                op.RunSmallPhase<true>(x,w,y,workspace,t);
            } else {
                SmallWidePhaseSplitCube op;
                op.Run(b,workspace,t);
            }
        } else if constexpr (schMode == 22) {
            FastResidentStrideOne::Run(x, w, b, y, workspace, t);
        } else if constexpr (schMode == 17) {
            EvenPhaseBands::Run(x, w, b, y, workspace, t);
        } else if constexpr (schMode == 16) {
            LocalHalfHorizontal::Run(x, w, b, y, workspace, t);
        } else if constexpr (schMode == 2) {
            RunPhaseKernel<half, false>(x, w, b, y, workspace, t);
        } else if constexpr (schMode == 3) {
            RunPhaseKernel<float, false>(x, w, b, y, workspace, t);
        }
    }
}
