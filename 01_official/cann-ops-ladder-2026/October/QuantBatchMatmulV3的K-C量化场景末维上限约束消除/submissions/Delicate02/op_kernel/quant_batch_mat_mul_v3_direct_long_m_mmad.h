#ifndef QUANT_BATCH_MAT_MUL_V3_DIRECT_LONG_M_MMAD_H
#define QUANT_BATCH_MAT_MUL_V3_DIRECT_LONG_M_MMAD_H
#include "kernel_operator.h"
namespace NsQuantBatchMatMulV3 {
// Stream 512B-aligned 512x256 A slabs across 3 L1 slots while retaining B in
// L1 (128 KiB), publishing two L2-resident K-half planes per group (exact
// transpose of the 512B-aligned row-major long-N engine).
template<bool TRANS_B>
class QuantBatchMatMulV3DirectLongMMmad {
	static constexpr uint32_t TM = 256U;
	static constexpr uint32_t SM = 128U, TN = 128U;
	static constexpr uint32_t TK = 256U, LK = 512U, MK = 1024U;
	static constexpr uint32_t WM = 512U, WK = 256U, W_SLOT_BYTES = WM * WK;
	static_assert(!TRANS_B, "Row-major B engine");
	static_assert(2U * TM * LK + TN * MK <= 512U * 1024U, "L1 capacity");
	static_assert(3U * W_SLOT_BYTES + TN * MK <= 512U * 1024U, "Wide-M L1 capacity");
	static_assert(2U * SM * TK == 64U * 1024U, "L0A capacity");
	static_assert(2U * TN * TK == 64U * 1024U, "L0B capacity");
	static_assert(2U * SM * TN * 4U == 128U * 1024U, "L0C capacity");
	__aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
	__aicore__ inline event_t AEvent(uint32_t slot)
	{
		return static_cast<event_t>(slot < 2U ? 2U + slot : 6U);
	}
	template <bool USE_FLOAT_CARRIER = false>
	__aicore__ inline void Copy(AscendC::LocalTensor<int8_t> dst,
		AscendC::GlobalTensor<int8_t> src, uint32_t rows, uint32_t cols, uint32_t stride)
	{
		AscendC::Nd2NzParams p{};
		p.ndNum = 1U; p.nValue = rows; p.dValue = cols;
		p.srcDValue = stride; p.dstNzC0Stride = rows; p.dstNzNStride = 1U;
		if (stride <= 65535U) {
			AscendC::DataCopy(dst, src, p);
		} else if (!USE_FLOAT_CARRIER && stride % 2U == 0U && cols % 2U == 0U && stride / 2U <= 65535U) {
			AscendC::GlobalTensor<half> view;
			view.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(
				const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
			view.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
			p.dValue = cols / 2U;
			p.srcDValue = stride / 2U;
			AscendC::DataCopy(dst.ReinterpretCast<half>(), view, p);
		} else {
			AscendC::GlobalTensor<float> view;
			view.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(
				const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
			view.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
			p.dValue = cols / 4U;
			p.srcDValue = stride / 4U;
			AscendC::DataCopy(dst.ReinterpretCast<float>(), view, p);
		}
	}
	__aicore__ inline void GroupGeom(uint32_t g, bool sweepMode, uint32_t core,
		uint32_t workers, uint32_t fullSweeps, uint32_t tailRow,
		uint32_t firstM, uint32_t blockM, bool lead256,
		uint32_t& gmRow, uint32_t& groupM)
	{
		if (sweepMode) {
			if (g < fullSweeps) {
				const uint32_t lane = (core + g * 3U) % workers;
				gmRow = (g * workers + lane) * WM;
				groupM = WM;
			} else {
				gmRow = tailRow;
				groupM = TM;
			}
		} else if (lead256) {
			if (g == 0U) {
				gmRow = firstM;
				groupM = TM;
			} else {
				const uint32_t localRow = TM + (g - 1U) * WM;
				gmRow = firstM + localRow;
				groupM = Min(WM, blockM - localRow);
			}
		} else {
			const uint32_t localRow = g * WM;
			gmRow = firstM + localRow;
			groupM = Min(WM, blockM - localRow);
		}
	}
	template <bool SET_ATOMIC_MODE = false>
	__aicore__ inline void RunQuarter512(AscendC::LocalTensor<int8_t> b1,
		AscendC::LocalTensor<int8_t> a1Slot, AscendC::LocalTensor<int8_t> a2,
		AscendC::LocalTensor<int8_t> b2, AscendC::LocalTensor<int32_t> c,
		AscendC::GlobalTensor<int32_t> out, uint32_t panel, uint32_t q,
		bool isInit, bool doFix, bool releaseSlot, event_t slotEv,
		uint64_t outBase, bool waitFree, uint16_t freeEv, bool signalReady, uint16_t readyEv,
		bool atomicAdd, bool switchAtomic, uint32_t& bOp, uint32_t& aOp)
	{
		using namespace AscendC;
		const uint32_t bs = bOp++ & 1U;
		const event_t bEv = static_cast<event_t>(4U + bs);
		WaitFlag<HardEvent::M_MTE1>(bEv);
		auto bl = b2[bs * TN * WK];
		LoadData2dTransposeParams bp{};
		bp.repeatTimes = TN / 32U;
		bp.srcStride = MK / 32U;
		bp.dstGap = 1U;
		bp.dstFracGap = 0U;
		#pragma unroll
		for (uint32_t gf = 0U; gf < WK / 32U; ++gf) {
			LoadDataWithTranspose(bl[gf * TN * 32U], b1[(q * WK + gf * 32U) * 32U], bp);
		}
		#pragma unroll
		for (uint32_t sub = 0U; sub < 2U; ++sub) {
			const uint32_t as = aOp++ & 1U;
			const event_t aEv = static_cast<event_t>(6U + as);
			WaitFlag<HardEvent::M_MTE1>(aEv);
			auto al = a2[as * SM * WK];
			LoadData2dTransposeParams ap{};
			ap.repeatTimes = WK / 32U;
			ap.srcStride = 1U;
			ap.dstGap = 0U;
			ap.dstFracGap = WK / 32U - 1U;
			const uint32_t baseRow = panel * TM + sub * SM;
			#pragma unroll
			for (uint32_t row = 0U; row < SM; row += 32U) {
				LoadDataWithTranspose(al[row * WK], a1Slot[(baseRow + row) * WK], ap);
			}
			if (releaseSlot && sub == 1U) {
				SetFlag<HardEvent::MTE1_MTE2>(slotEv);
			}
			SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
			WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
			MmadParams mp{};
			mp.m = SM; mp.n = TN; mp.k = WK;
			mp.cmatrixInitVal = isInit;
			mp.unitFlag = doFix ? 3U : 2U;
			Mmad(c[sub * SM * TN], al, bl, mp);
			SetFlag<HardEvent::M_MTE1>(aEv);
			if (doFix) {
				if constexpr (SET_ATOMIC_MODE) {
					if (sub == 0U && switchAtomic) {
						PipeBarrier<PIPE_FIX>();
						if (atomicAdd) { SetAtomicAdd<int32_t>(); }
						else { SetAtomicNone(); }
					}
				}
				if (sub == 0U && waitFree) {
					CrossCoreWaitFlag<2, PIPE_FIX>(freeEv);
				}
				FixpipeParamsV220 fp{};
				fp.nSize = TN; fp.mSize = SM; fp.srcStride = SM;
				fp.dstStride = TN; fp.ndNum = 1U;
				fp.quantPre = QuantMode_t::NoQuant; fp.unitFlag = 3U;
				Fixpipe(out[outBase + static_cast<uint64_t>(sub * SM) * TN], c[sub * SM * TN], fp);
				if (signalReady && sub == 1U) {
					CrossCoreSetFlag<2, PIPE_FIX>(readyEv);
				}
			}
		}
		SetFlag<HardEvent::M_MTE1>(bEv);
	}
public:
	template <bool USE_FLOAT_CARRIER = false, bool USE_ATOMIC_ADD = false, uint32_t RING_GROUPS = 1U>
	__aicore__ inline void ComputeWide512(AscendC::GlobalTensor<int8_t> a,
		AscendC::GlobalTensor<int8_t> b, AscendC::GlobalTensor<int32_t> out,
		uint32_t aStride, bool sweepMode, uint32_t core, uint32_t workers,
		uint32_t fullSweeps, uint32_t tailRow, uint32_t firstM, uint32_t blockM,
		bool lead256, uint32_t numGroups, uint16_t readyBase = 4U, uint16_t freeBase = 8U)
	{
		using namespace AscendC;
		static_assert(RING_GROUPS == 1U || RING_GROUPS == 2U, "Supported ring groups");
		if (numGroups == 0U) { return; }
		SetMMLayoutTransform(false);
		LocalTensor<int8_t> b1(TPosition::B1, 0U, TN * MK);
		LocalTensor<int8_t> a1(TPosition::A1, TN * MK, 3U * W_SLOT_BYTES);
		LocalTensor<int8_t> a2(TPosition::A2, 0U, 2U * SM * WK);
		LocalTensor<int8_t> b2(TPosition::B2, 0U, 2U * TN * WK);
		LocalTensor<int32_t> c(TPosition::CO1, 0U, 2U * SM * TN);
		const uint32_t totalPkgs = numGroups * 4U;
		constexpr uint64_t PANEL_ELEMS = static_cast<uint64_t>(TM) * TN;
		Copy<USE_FLOAT_CARRIER>(b1, b, MK, TN, TN);
		SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
		// B1 and A1 are disjoint: seed all 3 A1 slots immediately behind B1.
		const uint32_t kXor = (core & 1U) << 1U;
		#pragma unroll
		for (uint32_t seed = 0U; seed < 3U; ++seed) {
			const uint32_t sg = seed >> 2U, sq = (seed & 3U) ^ kXor;
			uint32_t sRow = 0U, sM = 0U;
			GroupGeom(sg, sweepMode, core, workers, fullSweeps, tailRow,
				firstM, blockM, lead256, sRow, sM);
			Copy<USE_FLOAT_CARRIER>(a1[seed * W_SLOT_BYTES],
				a[static_cast<uint64_t>(sq * WK) * aStride + sRow],
				WK, sM, aStride);
			SetFlag<HardEvent::MTE2_MTE1>(AEvent(seed));
		}
		WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID7);
		uint32_t bOp = 0U, aOp = 0U;
		uint32_t s0 = 0U;
		bool usedLeft[2] = {false, false};
		bool usedRight[2] = {false, false};
		for (uint32_t g = 0U; g < numGroups; ++g) {
			uint32_t gmRow = 0U, groupM = 0U;
			GroupGeom(g, sweepMode, core, workers, fullSweeps, tailRow,
				firstM, blockM, lead256, gmRow, groupM);
			const uint32_t panels = groupM / TM;
			const uint32_t rSlot = (USE_ATOMIC_ADD || RING_GROUPS == 2U) ? (g & 1U) : 0U;
			const bool waitLeftBase = usedLeft[rSlot];
			const bool waitRightBase = usedRight[rSlot];
			const uint64_t slotBase = USE_ATOMIC_ADD ?
				(static_cast<uint64_t>(rSlot) * 2UL * PANEL_ELEMS) :
				(static_cast<uint64_t>(rSlot) * 4UL * PANEL_ELEMS);
			for (uint32_t h = 0U; h < 2U; ++h) {
				const uint32_t p0 = g * 4U + h * 2U;
				const uint32_t p1 = p0 + 1U;
				const uint32_t s1 = (s0 == 2U) ? 0U : (s0 + 1U);
				const event_t ev0 = AEvent(s0);
				const event_t ev1 = AEvent(s1);
				const uint16_t readyLeftEv = USE_ATOMIC_ADD ? readyBase :
					static_cast<uint16_t>(readyBase + rSlot * 2U + h);
				const uint16_t readyRightEv = USE_ATOMIC_ADD ? static_cast<uint16_t>(readyBase + 1U) :
					static_cast<uint16_t>(readyBase + rSlot * 2U + h);
				const uint16_t freeLeftEv = USE_ATOMIC_ADD ? static_cast<uint16_t>(freeBase + rSlot * 2U) :
					static_cast<uint16_t>(freeBase + rSlot * 2U + h);
				const uint16_t freeRightEv = USE_ATOMIC_ADD ? static_cast<uint16_t>(freeBase + rSlot * 2U + 1U) :
					static_cast<uint16_t>(freeBase + 4U + rSlot * 2U + h);
				const uint64_t planeBase = USE_ATOMIC_ADD ?
					slotBase : (slotBase + static_cast<uint64_t>(h) * 2UL * PANEL_ELEMS);
				const bool waitLeft = USE_ATOMIC_ADD ? (h == 0U && waitLeftBase) : waitLeftBase;
				const bool waitRight = USE_ATOMIC_ADD ? (h == 0U && waitRightBase) : waitRightBase;
				const bool signalReady = USE_ATOMIC_ADD ? (h == 1U) : true;
				const bool atomicAdd = USE_ATOMIC_ADD && (h == 1U);
				const bool switchAtomic = USE_ATOMIC_ADD && (h == 1U || g > 0U);
				auto a1Slot0 = a1[s0 * W_SLOT_BYTES];
				auto a1Slot1 = a1[s1 * W_SLOT_BYTES];
				WaitFlag<HardEvent::MTE2_MTE1>(ev0);
				RunQuarter512<USE_ATOMIC_ADD>(b1, a1Slot0, a2, b2, c, out, 0U, (h * 2U) ^ kXor,
					true, false, panels == 1U, ev0, planeBase, false, freeLeftEv, false, readyLeftEv,
					atomicAdd, false, bOp, aOp);
				if (panels == 1U && p0 + 3U < totalPkgs) {
					const uint32_t fPkg = p0 + 3U;
					uint32_t fRow = 0U, fM = 0U;
					GroupGeom(fPkg >> 2U, sweepMode, core, workers, fullSweeps, tailRow,
						firstM, blockM, lead256, fRow, fM);
					WaitFlag<HardEvent::MTE1_MTE2>(ev0);
					Copy<USE_FLOAT_CARRIER>(a1Slot0,
						a[static_cast<uint64_t>(((fPkg & 3U) ^ kXor) * WK) * aStride + fRow],
						WK, fM, aStride);
					SetFlag<HardEvent::MTE2_MTE1>(ev0);
				}
				WaitFlag<HardEvent::MTE2_MTE1>(ev1);
				RunQuarter512<USE_ATOMIC_ADD>(b1, a1Slot1, a2, b2, c, out, 0U, ((h * 2U) ^ kXor) + 1U,
					false, true, panels == 1U, ev1, planeBase, waitLeft, freeLeftEv, signalReady, readyLeftEv,
					atomicAdd, switchAtomic, bOp, aOp);
				if (panels == 1U) {
					if (p1 + 3U < totalPkgs) {
						const uint32_t fPkg = p1 + 3U;
						uint32_t fRow = 0U, fM = 0U;
						GroupGeom(fPkg >> 2U, sweepMode, core, workers, fullSweeps, tailRow,
							firstM, blockM, lead256, fRow, fM);
						WaitFlag<HardEvent::MTE1_MTE2>(ev1);
						Copy<USE_FLOAT_CARRIER>(a1Slot1,
							a[static_cast<uint64_t>(((fPkg & 3U) ^ kXor) * WK) * aStride + fRow],
							WK, fM, aStride);
						SetFlag<HardEvent::MTE2_MTE1>(ev1);
					}
				} else {
					RunQuarter512<USE_ATOMIC_ADD>(b1, a1Slot0, a2, b2, c, out, 1U, (h * 2U) ^ kXor,
						true, false, true, ev0, planeBase + PANEL_ELEMS, false, freeRightEv, false, readyRightEv,
						atomicAdd, false, bOp, aOp);
					if (p0 + 3U < totalPkgs) {
						const uint32_t fPkg = p0 + 3U;
						uint32_t fRow = 0U, fM = 0U;
						GroupGeom(fPkg >> 2U, sweepMode, core, workers, fullSweeps, tailRow,
							firstM, blockM, lead256, fRow, fM);
						WaitFlag<HardEvent::MTE1_MTE2>(ev0);
						Copy<USE_FLOAT_CARRIER>(a1Slot0,
							a[static_cast<uint64_t>(((fPkg & 3U) ^ kXor) * WK) * aStride + fRow],
							WK, fM, aStride);
						SetFlag<HardEvent::MTE2_MTE1>(ev0);
					}
					RunQuarter512<USE_ATOMIC_ADD>(b1, a1Slot1, a2, b2, c, out, 1U, ((h * 2U) ^ kXor) + 1U,
						false, true, true, ev1, planeBase + PANEL_ELEMS, waitRight, freeRightEv,
						signalReady, readyRightEv, atomicAdd, false, bOp, aOp);
					if (p1 + 3U < totalPkgs) {
						const uint32_t fPkg = p1 + 3U;
						uint32_t fRow = 0U, fM = 0U;
						GroupGeom(fPkg >> 2U, sweepMode, core, workers, fullSweeps, tailRow,
							firstM, blockM, lead256, fRow, fM);
						WaitFlag<HardEvent::MTE1_MTE2>(ev1);
						Copy<USE_FLOAT_CARRIER>(a1Slot1,
							a[static_cast<uint64_t>(((fPkg & 3U) ^ kXor) * WK) * aStride + fRow],
							WK, fM, aStride);
						SetFlag<HardEvent::MTE2_MTE1>(ev1);
					}
				}
				s0 = (s1 == 2U) ? 0U : (s1 + 1U);
			}
			usedLeft[rSlot] = true;
			if (panels == 2U) { usedRight[rSlot] = true; }
		}
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
		PipeBarrier<PIPE_FIX>();
		if constexpr (USE_ATOMIC_ADD) { SetAtomicNone(); }
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID7);
	}

	__aicore__ inline void Compute(AscendC::GlobalTensor<int8_t> a,
		AscendC::GlobalTensor<int8_t> b, AscendC::GlobalTensor<int32_t> out,
		uint32_t m, uint32_t n, uint32_t k, uint32_t aStride, uint32_t bStride,
		uint32_t outStride, bool reuseB = false, uint16_t readyBase = 0U)
	{
		using namespace AscendC;
		SetMMLayoutTransform(false);
		LocalTensor<int8_t> a1(TPosition::A1, 0U, 2U * TM * LK);
		LocalTensor<int8_t> b1(TPosition::B1, 2U * TM * LK, TN * MK);
		LocalTensor<int8_t> a2(TPosition::A2, 0U, 2U * SM * TK);
		LocalTensor<int8_t> b2(TPosition::B2, 0U, 2U * TN * TK);
		LocalTensor<int32_t> c(TPosition::CO1, 0U, 2U * SM * TN);
		if (!reuseB) {
			Copy<true>(b1, b, k, n, bStride);
			SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
			WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
		}
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID7);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		Copy<true>(a1, a, Min(LK, k), Min(TM, m), aStride);
		SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
		uint32_t panel = 0U, op = 0U;
		for (uint32_t mi = 0U, tile = 0U; mi < m; mi += TM, ++tile) {
			const uint32_t cm = Min(TM, m - mi);
			for (uint32_t kg = 0U; kg < k; kg += LK, ++panel) {
				const uint32_t groupK = Min(LK, k - kg), slot = panel & 1U;
				const uint32_t nextMi = kg + LK < k ? mi : mi + TM;
				const uint32_t nextKi = kg + LK < k ? kg + LK : 0U;
				if (nextMi < m) {
					const uint32_t next = slot ^ 1U;
					const event_t e = static_cast<event_t>(2U + next);
					WaitFlag<HardEvent::MTE1_MTE2>(e);
					Copy<true>(a1[next * TM * LK], a[static_cast<uint64_t>(nextKi) * aStride + nextMi],
						Min(LK, k - nextKi), Min(TM, m - nextMi), aStride);
					SetFlag<HardEvent::MTE2_MTE1>(e);
				}
				WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(2U + slot));
				for (uint32_t inner = 0U; inner < groupK; inner += TK, ++op) {
					const uint32_t ki = kg + inner, ck = Min(TK, groupK - inner);
					const uint32_t bs = op & 1U;
					const event_t be = static_cast<event_t>(4U + bs);
					WaitFlag<HardEvent::M_MTE1>(be);
					auto bl = b2[bs * TN * TK];
					LoadData2dTransposeParams bp{};
					bp.repeatTimes = n / 32U; bp.srcStride = k / 32U;
					bp.dstGap = 1U; bp.dstFracGap = 0U;
					for (uint32_t g = 0U; g < ck / 32U; ++g) {
						LoadDataWithTranspose(bl[g * n * 32U], b1[(ki + g * 32U) * 32U], bp);
					}
					for (uint32_t sub = 0U; sub < cm; sub += SM) {
						const uint32_t as = sub / SM, am = Min(SM, cm - sub);
						const event_t ae = static_cast<event_t>(6U + as);
						WaitFlag<HardEvent::M_MTE1>(ae);
						auto al = a2[as * SM * TK];
						LoadData2dTransposeParams ap{};
						ap.repeatTimes = ck / 32U; ap.srcStride = 1U;
						ap.dstGap = 0U; ap.dstFracGap = ck / 32U - 1U;
						for (uint32_t row = 0U; row < am; row += 32U) {
							LoadDataWithTranspose(al[row * ck],
								a1[slot * TM * LK + (sub + row) * groupK + inner * 32U], ap);
						}
						SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
						WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
						MmadParams mp{};
						mp.m = am; mp.n = n; mp.k = ck; mp.cmatrixInitVal = ki == 0U;
						mp.unitFlag = ki + TK >= k ? 3U : 2U;
						Mmad(c[as * SM * TN], al, bl, mp);
						if (am * n < 10U * 256U) { PipeBarrier<PIPE_M>(); }
						SetFlag<HardEvent::M_MTE1>(ae);
					}
					SetFlag<HardEvent::M_MTE1>(be);
				}
				SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(2U + slot));
			}
			for (uint32_t sub = 0U; sub < cm; sub += SM) {
				const uint32_t am = Min(SM, cm - sub);
				FixpipeParamsV220 fp{};
				fp.nSize = n; fp.mSize = am; fp.srcStride = am;
				fp.dstStride = outStride; fp.ndNum = 1U;
				fp.quantPre = QuantMode_t::NoQuant; fp.unitFlag = 3U;
				Fixpipe(out[static_cast<uint64_t>(mi + sub) * outStride], c[sub / SM * SM * TN], fp);
			}
			CrossCoreSetFlag<2, PIPE_FIX>(static_cast<uint16_t>(readyBase + (tile & 1U)));
		}
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID7);
		PipeBarrier<PIPE_FIX>();
	}
};
}
#endif
