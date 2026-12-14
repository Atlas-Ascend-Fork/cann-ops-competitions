#include <algorithm>
#include <cstring>
#include "dw_plan.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/depthwise_conv2_d_tiling_data.h"
#include "../op_kernel/depthwise_conv2_d_tiling_key.h"

namespace optiling {
static ge::graphStatus DepthwiseConv2DTilingFunc(gert::TilingContext* context)
{
    const auto* xs = context->GetInputShape(0);
    const auto* ws = context->GetInputShape(1);
    const auto* xd = context->GetInputDesc(0);
    const auto* wd = context->GetInputDesc(1);
    const auto* attrs = context->GetAttrs();
    if (!xs || !ws || !xd || !wd || !attrs) return ge::GRAPH_FAILED;
    const auto& x = xs->GetStorageShape();
    const auto& w = ws->GetStorageShape();
    if (x.GetDimNum() != 4 || w.GetDimNum() != 4) return ge::GRAPH_FAILED;
    DwHeader d{};
    d.n=x.GetDim(0); d.c=x.GetDim(1); d.h=x.GetDim(2); d.w=x.GetDim(3);
    d.kh=w.GetDim(2); d.kw=w.GetDim(3);
    if (d.n<1 || d.n>4096 || d.c<1 || d.c>4096 || d.h<1 || d.h>1024 ||
        d.w<1 || d.w>1024 || d.kh<1 || d.kh>15 || d.kw<1 || d.kw>15 ||
        d.kh>d.h || d.kw>d.w || w.GetDim(0)!=d.c || w.GetDim(1)!=1) return ge::GRAPH_FAILED;
    const auto dtype=xd->GetDataType();
    if ((dtype!=ge::DT_FLOAT16 && dtype!=ge::DT_FLOAT) || dtype!=wd->GetDataType()) return ge::GRAPH_FAILED;
    const auto* s=attrs->GetInt(0); const auto* p=attrs->GetInt(1); const auto* a=attrs->GetInt(2);
    d.stride=s?*s:1; d.pad=p?*p:0; d.dilation=a?*a:1;
    if (d.stride<1 || d.pad<0 || d.dilation<1) return ge::GRAPH_FAILED;
    const int64_t hn=d.h+2*d.pad-d.dilation*(d.kh-1)-1;
    const int64_t wn=d.w+2*d.pad-d.dilation*(d.kw-1)-1;
    if (hn<0 || wn<0) return ge::GRAPH_FAILED;
    d.oh=hn/d.stride+1; d.ow=wn/d.stride+1;
    const auto* bs=context->GetOptionalInputShape(2);
    d.hasBias=bs!=nullptr;
    if (d.hasBias) {
        const auto& b=bs->GetStorageShape();
        const auto* bd=context->GetOptionalInputDesc(2);
        if (b.GetDimNum()!=1 || b.GetDim(0)!=d.c || !bd || bd->GetDataType()!=ge::DT_FLOAT) return ge::GRAPH_FAILED;
    }
    if (!context->GetPlatformInfo()) return ge::GRAPH_FAILED;
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const int64_t cores=std::min<int64_t>(40,platform.GetCoreNumAiv());
    if (cores<1) return ge::GRAPH_FAILED;
    auto* dst=context->GetTilingData<DepthwiseConv2DTilingData>();
    auto* workspace=context->GetWorkspaceSizes(1);
    if (!dst || !workspace) return ge::GRAPH_FAILED;
    *dst=DepthwiseConv2DTilingData{};
    const DwPlanShape shape{d.n,d.c,d.h,d.w,d.kh,d.kw,d.stride,d.pad,d.dilation,dtype==ge::DT_FLOAT16,d.hasBias};
    const int mode=DwPlan(shape,*dst,cores);
    if(mode<0)return ge::GRAPH_FAILED;
    int implementation=DwSelectImplementation(mode,dst->h,dst->launchPacket);
    const bool isFp16 = (dtype == ge::DT_FLOAT16);
    if (!isFp16 && d.kh == 5 && d.kw == 5 && d.stride == 2 && d.pad == 2 && d.dilation == 1 &&
        d.w == 64 && d.h >= 8 && d.h <= 64 && (d.h & 1) == 0 && d.n <= 65535 && d.c <= 65535) {
        if (d.n == 1 && d.h == 64 && (d.c & 1) == 0 && d.c > cores && d.c <= 2 * cores) {
            dst->h.coreCount = d.c / 2;
            dst->h.taskCount = d.c / 2;
            implementation = 379 + (d.hasBias != 0);
            workspace[0] = 0;
            context->SetBlockDim(dst->h.coreCount);
            context->SetTilingKey(GET_TPL_TILING_KEY(implementation));
            return ge::GRAPH_SUCCESS;
        }
        const int64_t totalPlanes = d.n * d.c;
        const int64_t ohVal = d.h / 2;
        const int64_t useCores = std::min<int64_t>(cores, totalPlanes * ohVal);
        dst->h.coreCount = useCores;
        dst->h.taskCount = totalPlanes;
        dst->launchPacket[0] = uint64_t(d.n) | (uint64_t(d.c) << 16) |
            (uint64_t(d.h) << 32) | (uint64_t(useCores) << 48);
        const int64_t fullQ = totalPlanes / useCores;
        const int64_t remP = totalPlanes % useCores;
        const int64_t remRows = remP * ohVal;
        const int64_t takeA = (remP > 0 && remP < useCores) ? (((remRows + useCores - 1) / useCores + 1) & ~int64_t(1)) : 0;
        const int64_t leftPerPlane = ohVal - takeA;
        const int64_t remCores = useCores - remP;
        const int64_t leftTotal = remP * leftPerPlane;
        const int64_t maxL = (remCores > 0) ? ((leftTotal + remCores - 1) / remCores) : 0;
        const bool useBalanced = (remP > 0 && remP < useCores && (ohVal & 1) == 0 && takeA > 0 && leftPerPlane > 0 &&
                                  (maxL <= leftPerPlane || (maxL * 2 == 3 * leftPerPlane && (leftTotal % remCores) == 0)));
        const bool prepack = (fullQ <= 1 && useCores <= 40);
        for (int64_t slot = 0; slot < useCores && slot < 40; ++slot) {
            auto* sPtr = reinterpret_cast<uint64_t*>(dst->masks + slot * 16);
            sPtr[0] = dst->launchPacket[0];
            sPtr[1] = 0;
            sPtr[2] = 0;
            sPtr[3] = 0;
            if (prepack) {
                int64_t sp[3] = {0, 0, 0}, so[3] = {0, 0, 0}, sc[3] = {0, 0, 0};
                int seg = 0;
                if (fullQ == 1) { sp[seg] = slot; so[seg] = 0; sc[seg] = ohVal; ++seg; }
                if (useBalanced) {
                    if (slot < remP) {
                        sp[seg] = useCores * fullQ + slot; so[seg] = 0; sc[seg] = takeA; ++seg;
                    } else {
                        const int64_t sub = slot - remP;
                        const int64_t lq = leftTotal / remCores, lr = leftTotal % remCores;
                        const int64_t l0 = sub * lq + (sub < lr ? sub : lr);
                        const int64_t l1 = l0 + lq + (sub < lr ? 1 : 0);
                        if (l1 > l0) {
                            const int64_t p0 = useCores * fullQ + l0 / leftPerPlane;
                            const int64_t off0 = l0 % leftPerPlane;
                            const int64_t take0 = leftPerPlane - off0, lLen = l1 - l0;
                            sp[seg] = p0; so[seg] = takeA + off0; sc[seg] = (lLen < take0 ? lLen : take0); ++seg;
                            if (lLen > take0) {
                                sp[seg] = p0 + 1; so[seg] = takeA; sc[seg] = lLen - take0; ++seg;
                            }
                        }
                    }
                } else {
                    const int64_t rq = remRows / useCores, rr = remRows % useCores;
                    const int64_t r0 = slot * rq + (slot < rr ? slot : rr);
                    const int64_t r1 = r0 + rq + (slot < rr ? 1 : 0);
                    if (r1 > r0) {
                        const int64_t p0 = useCores * fullQ + r0 / ohVal;
                        const int64_t off0 = r0 % ohVal;
                        const int64_t take0 = ohVal - off0, rLen = r1 - r0;
                        sp[seg] = p0; so[seg] = off0; sc[seg] = (rLen < take0 ? rLen : take0); ++seg;
                        if (rLen > take0) {
                            sp[seg] = p0 + 1; so[seg] = 0; sc[seg] = rLen - take0; ++seg;
                        }
                    }
                }
                sPtr[1] = uint64_t(seg) | (uint64_t(sp[0]) << 8) | (uint64_t(so[0]) << 24) |
                    (uint64_t(sc[0]) << 32) | (uint64_t(sp[1]) << 40) | (uint64_t(so[1]) << 56);
                sPtr[2] = uint64_t(sc[1]) | (uint64_t(sp[2]) << 8) | (uint64_t(so[2]) << 24) |
                    (uint64_t(sc[2]) << 32);
            }
        }
        implementation = 375 + (d.hasBias != 0);
        workspace[0] = 0;
        context->SetBlockDim(dst->h.coreCount);
        context->SetTilingKey(GET_TPL_TILING_KEY(implementation));
        return ge::GRAPH_SUCCESS;
    }
    if (implementation == 182 || implementation == 183) {
        if (d.c * 2 <= cores) {
            dst->h.coreCount = d.c * 2;
            dst->h.taskCount = d.c * 2;
        } else {
            const auto& hh = dst->h;
            dst->launchPacket[0] = uint64_t(hh.n) | (uint64_t(hh.c) << 8) | (uint64_t(hh.h) << 16) |
                (uint64_t(hh.w) << 24) | (uint64_t(hh.oh) << 32) | (uint64_t(hh.ow) << 40) |
                (uint64_t(hh.outputPitch) << 48) | (uint64_t(hh.coreCount) << 56);
            dst->launchPacket[1] = uint64_t(hh.inputPitch) | (uint64_t(hh.tileWidth) << 16) |
                (uint64_t(hh.pad) << 32) | (uint64_t(hh.dilation) << 40) | (uint64_t(hh.hasBias) << 48);
            implementation = 56;
        }
    }
    if (implementation == 184 || implementation == 185) {
        dst->h.coreCount = d.c / 2;
        dst->h.taskCount = d.c / 2;
    }
    if (implementation == 186 || implementation == 187) {
        dst->h.coreCount = d.c / 2;
        dst->h.taskCount = d.c / 2;
    }
    const int64_t owners = dst->h.coreCount;
    // Keep the original owner partition when each worker can cache its coefficients.
    if (mode == 45 && d.n == 1 && d.h == 64 && d.w == 64 &&
        (d.c + owners - 1) / owners <= 8) {
        dst->launchPacket[1] = uint64_t(d.c) * d.h * d.w;
        dst->launchPacket[0] = uint64_t(d.c / owners) | (uint64_t(d.c % owners) << 8);
        implementation = (d.c == 2 * owners ? 370 : 290) + (d.hasBias != 0);
    }
    if (mode == 97 && d.h == 64 && d.n == 2 && d.c >= cores) {
        const int64_t batches = d.n / 2;
        const int64_t pairs = batches * d.c;
        const int64_t pairOwners = std::min(cores, pairs);
        const int64_t completePairs = pairs / pairOwners;
        const int64_t remainder = pairs % pairOwners;
        const bool splitTail = remainder > 0 && 2 * remainder <= pairOwners;
        const int64_t maxChannels = completePairs + (splitTail ? 0 : remainder > 0);
        const int64_t inputPlanes = 2 * pairs;
        const int64_t previousMax = (inputPlanes + cores - 1) / cores;
        const int64_t newMax = 2 * completePairs + (remainder == 0 ? 0 : (splitTail ? 1 : 2));
        if (maxChannels <= 240 / 9 && newMax <= previousMax) {
            constexpr int64_t Rows = 2 * (64 / 2 + 1);
            constexpr int64_t ShiftPrefix = 7;
            constexpr int64_t ShiftWords = (Rows * 32 + ShiftPrefix + 255) / 256 * 8;
            std::fill_n(dst->masks, ShiftWords, ~uint32_t(0));
            dst->masks[0] <<= ShiftPrefix;
            dst->launchPacket[0] = uint64_t(d.c) | (uint64_t(batches) << 16) |
                (uint64_t(pairs / pairOwners) << 32) | (uint64_t(pairs % pairOwners) << 48);
            dst->h.coreCount = pairOwners;
            dst->h.taskCount = pairs;
            implementation = 331 + 2 * splitTail + d.hasBias;
            constexpr int64_t fixedOwners = 40;
            if (pairOwners == fixedOwners && d.c >= 64 && d.c <= 1024 && (d.c & (d.c - 1)) == 0) {
                int exponent = 0;
                for (int64_t channels = d.c; channels > 64; channels /= 2) ++exponent;
                implementation = 350 + 2 * exponent + d.hasBias;
            }
        }
    }
    if (mode == 97 && d.h == 64 && implementation > 0 && implementation < 331) {
        const int64_t owners = dst->h.coreCount;
        const int64_t maxPlanes = (d.n * d.c + owners - 1) / owners;
        const int64_t maxCachedChannels = 1 + (maxPlanes + d.n - 2) / d.n;
        if (maxCachedChannels <= 240 / 9) implementation = 292;
    }
    // Each owner receives one full pair (or full quad when n==4) in the aligned, dilation-two half route.
    if (mode == 74 && d.h == 32 && d.n == 4 && d.c <= cores) {
        dst->h.coreCount = d.c;
        dst->h.taskCount = d.c;
        implementation = 300 + d.hasBias;
    } else if (mode == 74 && d.h == 32 && d.n % 2 == 0 && d.n * d.c == 2 * dst->h.coreCount) {
        const int64_t pairs = d.n / 2;
        implementation = 115;
        // The block index encodes channel and the batch pair directly.
        if ((pairs & (pairs - 1)) == 0) {
            int log = 0;
            for (int64_t count = pairs; count > 1; count >>= 1) ++log;
            implementation = 298 + 2 * log + d.hasBias;
        }
    }
    if (mode == 112 && d.h == 32 && d.dilation == 1 && (d.w == 32 || d.w == 64) &&
        (d.n == 8 || d.n == 16) && d.c == dst->h.coreCount) {
        implementation = 323 + 4 * (d.w == 64) + 2 * (d.n == 16) + d.hasBias;
    }
    if(implementation<0)return ge::GRAPH_FAILED;
    if (mode == 107 && d.n == 1 && (d.c + owners - 1) / owners <= 26) {
        constexpr int64_t Pitch = 40;
        // An odd-width plane shares its odd samples across both side taps.
        const bool shiftRight = d.w % 2 != 0;
        const int64_t tailEnd = d.h * d.w / 8 * 8 + 16 + (d.w + 7) / 8 * 8;
        const int64_t Guard = shiftRight ? ((tailEnd + 63) / 64 * 64 < 5120 ? (tailEnd + 63) / 64 * 64 : 5120) : 5120;
        const int64_t MaskWords = shiftRight ? (Guard + 128 + 255) / 256 * 8 : 168;
        const int64_t taps = shiftRight ? 2 : 3;
        const int64_t outputMask = 2 * taps * MaskWords;
        const bool pairRightShift = shiftRight && owners == 40 && d.c >= 64 && d.c <= 1024 &&
            (d.c & (d.c - 1)) == 0;
        const int64_t lanes = pairRightShift ? d.oh * Pitch : (d.oh * Pitch + 63) / 64 * 64;
        const int64_t ShiftWords = pairRightShift ? 88 : 48;
        std::fill_n(dst->masks, outputMask + 40 + (shiftRight ? ShiftWords : 0), 0);
        for (int64_t parity = 0; parity < 2; ++parity) {
            for (int64_t tap = 0; tap < taps; ++tap) {
                uint32_t* mask = dst->masks + (parity * taps + tap) * MaskWords;
                for (int64_t y = 0; y < d.oh; ++y) {
                    const int64_t row = 2 * y + parity;
                    if (row >= d.h) {
                        for (int64_t i = Guard; i < Guard + Pitch; ++i) {
                            mask[i / 32] |= uint32_t(1) << (i % 32);
                        }
                        continue;
                    }
                    const int64_t start = 8 + row * d.w + tap - 1;
                    for (int64_t x = 0; x < d.ow; ++x) {
                        const int64_t i = start + 2 * x;
                        mask[i / 32] |= uint32_t(1) << (i % 32);
                    }
                    // Fill the unused tail of the UB row from the skipped row.
                    const int64_t first = start + 2 * (d.ow - 1) + 1;
                    for (int64_t i = first; i < first + Pitch - d.ow; ++i) {
                        mask[i / 32] |= uint32_t(1) << (i % 32);
                    }
                }
                const int64_t tail = Guard + ((parity && d.h % 2) ? Pitch : 0);
                for (int64_t i = tail; i < tail + lanes - d.oh * Pitch; ++i) {
                    mask[i / 32] |= uint32_t(1) << (i % 32);
                }
            }
        }
        for (int64_t i = 0; i < d.oh * Pitch; ++i) {
            if (i % Pitch < d.ow) dst->masks[outputMask + i / 32] |= uint32_t(1) << (i % 32);
        }
        if (shiftRight) {
            auto* shiftMask = dst->masks + outputMask + 40;
            if (pairRightShift) {
                constexpr int64_t View = 1408;
                constexpr int64_t LowerLeft = View + 8;
                // The intervening zero lanes preserve each result's View stride.
                for (int64_t i = 1; i <= View; ++i)
                    shiftMask[i / 32] |= uint32_t(1) << (i % 32);
                for (int64_t i = LowerLeft + 1; i <= LowerLeft + lanes; ++i)
                    shiftMask[i / 32] |= uint32_t(1) << (i % 32);
            } else {
                std::fill_n(shiftMask, ShiftWords, ~uint32_t(0));
                shiftMask[0] = ~uint32_t(1);
            }
        }
        if (shiftRight) dst->launchPacket[0] |= uint64_t(Guard / 64) << 56;
        implementation = shiftRight ? 322 : 293;
        if (pairRightShift) {
            int exponent = 0;
            for (int64_t channels = d.c; channels > 64; channels /= 2) ++exponent;
            implementation = 360 + 2 * exponent + d.hasBias;
            constexpr int64_t AttrBase = 13504;
            // Build HALF-LENGTH evenAll/oddAll masks for DwUnalignedRowsAlignedFast at masks[1024 + cpy*448] (16 copies, handles up to w=79!)
            if (d.w >= 41) {
                const int64_t halfGuard = ((d.h * d.w / 2 + 64 + 63) / 64 * 64);
                const int64_t halfMaskWords = (halfGuard + 128 + 255) / 256 * 8;
                const int64_t halfMetaWords = 4 * halfMaskWords + 40;
                if (halfMetaWords <= 448) {
                    uint32_t* hm = dst->masks + 1024;
                    std::fill_n(hm, 448, uint32_t(0));
                    uint32_t* mUL = hm + 0 * halfMaskWords;
                    uint32_t* mUC = hm + 1 * halfMaskWords;
                    uint32_t* mLL = hm + 2 * halfMaskWords;
                    uint32_t* mLC = hm + 3 * halfMaskWords;
                    for (int64_t y = 0; y < d.oh; ++y) {
                        // UL (oddAll): i = 8 + y*w + x - 1
                        for (int64_t x = 0; x < d.ow; ++x) {
                            const int64_t i = 8 + y * d.w + x - 1;
                            mUL[i / 32] |= uint32_t(1) << (i % 32);
                        }
                        for (int64_t t = 0; t < Pitch - d.ow; ++t) {
                            const int64_t i = 8 + y * d.w + d.ow - 1 + t;
                            mUL[i / 32] |= uint32_t(1) << (i % 32);
                        }
                        // UC (evenAll): i = 8 + y*w + x
                        for (int64_t x = 0; x < d.ow; ++x) {
                            const int64_t i = 8 + y * d.w + x;
                            mUC[i / 32] |= uint32_t(1) << (i % 32);
                        }
                        for (int64_t t = 0; t < Pitch - d.ow; ++t) {
                            const int64_t i = 8 + y * d.w + d.ow + t;
                            mUC[i / 32] |= uint32_t(1) << (i % 32);
                        }
                        // LL (evenAll) & LC (oddAll): row = 2*y + 1
                        if (2 * y + 1 >= d.h) {
                            for (int64_t i = halfGuard; i < halfGuard + Pitch; ++i) {
                                mLL[i / 32] |= uint32_t(1) << (i % 32);
                                mLC[i / 32] |= uint32_t(1) << (i % 32);
                            }
                        } else {
                            const int64_t base = 8 + y * d.w + (d.w - 1) / 2;
                            for (int64_t x = 0; x < d.ow; ++x) {
                                const int64_t i = base + x;
                                mLL[i / 32] |= uint32_t(1) << (i % 32);
                                mLC[i / 32] |= uint32_t(1) << (i % 32);
                            }
                            for (int64_t t = 0; t < Pitch - d.ow; ++t) {
                                const int64_t i = base + d.ow + t;
                                mLL[i / 32] |= uint32_t(1) << (i % 32);
                                mLC[i / 32] |= uint32_t(1) << (i % 32);
                            }
                        }
                    }
                    std::memcpy(hm + 4 * halfMaskWords, dst->masks + outputMask, 40 * sizeof(uint32_t));
                    for (int cpy = 1; cpy < 16; ++cpy) {
                        std::memcpy(dst->masks + 1024 + cpy * 448, hm, size_t(halfMetaWords) * sizeof(uint32_t));
                    }
                }
            }
            for (int core = 0; core < 40; ++core) {
                *reinterpret_cast<uint64_t*>(dst->masks + AttrBase + core * 128) = dst->launchPacket[0];
            }
        }
    }
    const int64_t inputCount = d.h * d.w;
    const int64_t outputCount = d.oh * d.ow;
    // Two planes share one nine-tap vector chain when each fits in 64 lanes.
    const bool shortPair = mode == 30 && d.n == 2 && d.c <= cores &&
        d.dilation == 1 && d.pad <= 1 && inputCount <= 128 && outputCount <= 64 &&
        (d.pad == 0 || (inputCount + d.w + 1 <= 80 && d.w <= 15));
    if (shortPair) {
        constexpr int64_t View = 128;
        constexpr int64_t PlanePitch = 64;
        constexpr int64_t Guard = 2 * View;
        dst->launchPacket[0] = uint64_t(inputCount) | (uint64_t(outputCount) << 16) | (uint64_t(d.w) << 24);
        if (d.pad == 1) {
            uint64_t maskNotCol0 = 0, maskNotColLast = 0;
            for (int64_t lane = 0; lane < outputCount; ++lane) {
                const int64_t col = lane % d.ow;
                if (col > 0) maskNotCol0 |= uint64_t(1) << lane;
                if (col + 1 < d.ow) maskNotColLast |= uint64_t(1) << lane;
            }
            const int64_t repCores = std::min<int64_t>(d.c, 40);
            for (int64_t core = 0; core < repCores; ++core) {
                auto* slotPtr = reinterpret_cast<uint64_t*>(dst->masks + 64 + core * 32);
                slotPtr[0] = dst->launchPacket[0];
                slotPtr[1] = maskNotCol0;
                slotPtr[2] = maskNotColLast;
            }
            uint32_t tapMasks[9 * 8];
            std::fill_n(tapMasks, 9 * 8, uint32_t(0));
            for (int64_t tap = 0; tap < 9; ++tap) {
                const int64_t shift = (tap / 3 - 1) * d.w + (tap % 3 - 1);
                uint32_t* m = tapMasks + tap * 8;
                for (int64_t k = 0; k < 64; ++k) {
                    const int64_t b0 = 32 + shift + k;
                    const int64_t b1 = 112 + shift + k;
                    m[b0 >> 5] |= uint32_t(1) << (b0 & 31);
                    m[b1 >> 5] |= uint32_t(1) << (b1 & 31);
                }
            }
            for (int cpy = 0; cpy < 16; ++cpy) {
                std::memcpy(dst->masks + 1536 + cpy * 128, tapMasks, sizeof(tapMasks));
            }
            dst->h.coreCount = d.c;
            dst->h.taskCount = d.c;
        } else {
            for (int64_t tap = 0; tap < 9; ++tap) {
                for (int64_t lane = 0; lane < PlanePitch; ++lane) {
                    const int64_t row = lane / d.ow + tap / 3;
                    const int64_t col = lane % d.ow + tap % 3;
                    const bool valid = lane < outputCount &&
                        row >= 0 && row < d.h && col >= 0 && col < d.w;
                    for (int64_t batch = 0; batch < 2; ++batch) {
                        const int64_t input = valid ? batch * View + row * d.w + col : Guard;
                        dst->masks[tap * View + batch * PlanePitch + lane] =
                            uint32_t(input * sizeof(uint16_t));
                    }
                }
            }
            dst->h.coreCount = d.c;
            dst->h.taskCount = d.c;
        }
        implementation = 294 + 2 * d.pad + d.hasBias;
    } else if (implementation >= 266 && implementation <= 289 && d.pad == 0 &&
               inputCount <= 512 && outputCount <= 256) {
        const int64_t batchLog = (implementation - 266) / 4;
        const int64_t roundedInput = (inputCount + 15) & ~int64_t(15);
        const int64_t rawPitch = roundedInput + 16;
        const int64_t outPitch = (outputCount + 15) & ~int64_t(15);
        const bool usePairHalf = (batchLog >= 1 && batchLog <= 5 && 2 * rawPitch <= 512 && 2 * outPitch <= 512 &&
                                  (d.n / 2) * d.c >= 12 && (d.n / 2) * d.c <= cores);
        if (usePairHalf) {
            const int64_t maskWords = ((2 * rawPitch + 255) / 256) * 8;
            std::fill_n(dst->masks, 9 * maskWords, 0);
            for (int64_t tap = 0; tap < 9; ++tap) {
                for (int64_t row = 0; row < d.oh; ++row) {
                    for (int64_t col = 0; col < d.ow; ++col) {
                        const int64_t idx = (row + tap / 3) * d.w + col + tap % 3;
                        dst->masks[tap * maskWords + idx / 32] |= uint32_t(1) << (idx % 32);
                        const int64_t idx1 = rawPitch + idx;
                        dst->masks[tap * maskWords + idx1 / 32] |= uint32_t(1) << (idx1 % 32);
                    }
                }
                for (int64_t padIdx = 0; padIdx < outPitch - outputCount; ++padIdx) {
                    const int64_t idx = roundedInput + padIdx;
                    dst->masks[tap * maskWords + idx / 32] |= uint32_t(1) << (idx % 32);
                }
            }
            dst->launchPacket[0] = uint64_t(inputCount) | (uint64_t(outputCount) << 16);
            for (int core = 0; core < 40; ++core) {
                *reinterpret_cast<uint64_t*>(dst->masks + 160 + core * 32) = dst->launchPacket[0];
            }
            for (int cpy = 0; cpy < 16; ++cpy) {
                std::memcpy(dst->masks + 1536 + cpy * 144, dst->masks, size_t(9 * maskWords) * sizeof(uint32_t));
            }
            dst->h.coreCount = (d.n / 2) * d.c;
            dst->h.taskCount = dst->h.coreCount;
            implementation = 340 + 2 * (batchLog - 1) + d.hasBias;
        } else {
            const int64_t maskWords = (inputCount + 255) / 256 * 8;
            std::fill_n(dst->masks, 9 * maskWords, 0);
            for (int64_t tap = 0; tap < 9; ++tap) {
                for (int64_t row = 0; row < d.oh; ++row) {
                    for (int64_t col = 0; col < d.ow; ++col) {
                        const int64_t input = (row + tap / 3) * d.w + col + tap % 3;
                        dst->masks[tap * maskWords + input / 32] |= uint32_t(1) << (input % 32);
                    }
                }
            }
            dst->launchPacket[0] = uint64_t(inputCount) | (uint64_t(outputCount) << 16);
            for (int core = 0; core < 40; ++core) {
                *reinterpret_cast<uint64_t*>(dst->masks + 160 + core * 32) = dst->launchPacket[0];
            }
            for (int cpy = 0; cpy < 16; ++cpy) {
                std::memcpy(dst->masks + 1536 + cpy * 144, dst->masks, size_t(9 * maskWords) * sizeof(uint32_t));
            }
            implementation = 310 + 2 * batchLog + d.hasBias;
        }
    } else if (implementation >= 266 && implementation <= 289) {
        // Unpadded windows share one index. Padded windows use their own
        // sentinels so the device can skip the separate edge clears.
        const int tapTables = d.pad == 0 ? 1 : 3;
        const uint32_t zeroOffset = (d.pad == 0 ? 1056 : 1024) * sizeof(uint16_t);
        const int64_t span = (d.h * 16 + 127) / 128 * 128;
        const uint64_t inputElements = d.h * d.w;
        const uint64_t outputElements = d.oh * d.ow;
        // One geometry word for the short FP16 kernel. The route has at most
        // 1024 input and output lanes and one plane per owner.
        dst->launchPacket[0] = (inputElements * sizeof(uint16_t)) |
            ((outputElements * sizeof(uint16_t)) << 16) |
            (uint64_t(span / 128) << 32) | (uint64_t(d.oh) << 40) |
            (uint64_t(d.c) << 48) | (((16 - inputElements % 16) % 16) << 56);
        for (int tap = 0; tap < tapTables; ++tap) {
            for (int64_t i = 0; i < span; ++i) {
                const int64_t row = i / 16;
                const int64_t col = i % 16;
                const int64_t source = col + tap - d.pad;
                const bool valid = row < d.h && col < d.ow && source >= 0 && source < d.w;
                dst->masks[tap * span + i] = valid
                    ? uint32_t((row * d.w + source) * sizeof(uint16_t)) : zeroOffset;
            }
        }
        const uint32_t rowMask = (uint32_t(1) << d.ow) - 1;
        std::fill_n(dst->masks + tapTables * span, 32, rowMask | (rowMask << 16));
    }
    if (mode == 202) {
        workspace[0] = platform.GetLibApiWorkSpaceSize() + size_t(dst->h.coreCount) * 491520;
    } else if (mode == DwSpatialBtMode) {
        const size_t maxCh = size_t(dst->launchPacket[1] & 65535);
        size_t totalWs = size_t(dst->h.coreCount) * maxCh * DwSpatialBtSlotBytes;
        if (implementation == 373 || implementation == 374 || implementation == 377 || implementation == 378) {
            // Replicate (packet[0], packet[1]) to 60 disjoint 64B slots inside Page 0 (20 AIC + 40 AIV).
            for (int slot = 0; slot < 60; ++slot) {
                auto *dstSlot = reinterpret_cast<uint64_t *>(dst->masks + slot * 16);
                dstSlot[0] = dst->launchPacket[0];
                dstSlot[1] = dst->launchPacket[1];
            }
            if (d.h != 64 || d.w != 64) {
                const size_t aicChannels = size_t((dst->launchPacket[1] >> 16) & 65535);
                const size_t maxPlanes = (size_t(d.n) * aicChannels + size_t(dst->h.coreCount) - 1) / size_t(dst->h.coreCount);
                const size_t mPad = size_t((d.h + 15) & ~15);
                const size_t weightPoolAligned = (totalWs + 511) & ~size_t(511);
                totalWs = weightPoolAligned + size_t(dst->h.coreCount) * maxPlanes * mPad * 128;
                if (mPad <= 80) {
                    const int64_t plane = d.h * d.w;
                    const uint32_t zeroByteOff = uint32_t(((plane + 15) & ~int64_t(15)) * 2);
                    const int64_t validWords = (d.w + 1) >> 1;
                    const int64_t row1BaseOff = (d.w & 1) ? (12032 + (d.w - 1) * 2) : (d.w * 2);
                    uint32_t* g0 = dst->masks + 1024;
                    for (int64_t r = 0; r < int64_t(mPad); ++r) {
                        for (int64_t cw = 0; cw < 32; ++cw) {
                            if (r < d.h && cw < validWords) {
                                const int64_t pair = r >> 1;
                                const int64_t base = (r & 1) ? row1BaseOff : 0;
                                g0[r * 32 + cw] = uint32_t(base + pair * 4 * d.w + cw * 4);
                            } else {
                                g0[r * 32 + cw] = zeroByteOff;
                            }
                        }
                    }
                    for (int cpy = 1; cpy < 6; ++cpy) {
                        std::memcpy(dst->masks + 1024 + cpy * 2560, g0, mPad * 32 * sizeof(uint32_t));
                    }
                }
            }
        }
        workspace[0] = platform.GetLibApiWorkSpaceSize() + totalWs;
    } else {
        workspace[0] = 0;
    }
    context->SetBlockDim(dst->h.coreCount);
    context->SetTilingKey(GET_TPL_TILING_KEY(implementation));
    return ge::GRAPH_SUCCESS;
}
struct DepthwiseConv2DCompileInfo {};
static ge::graphStatus TilingParse(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(DepthwiseConv2D).Tiling(DepthwiseConv2DTilingFunc).TilingParse<DepthwiseConv2DCompileInfo>(TilingParse);
}
