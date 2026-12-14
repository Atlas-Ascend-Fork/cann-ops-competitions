#ifndef QUANT_BATCH_MAT_MUL_V3_RAW_LONG_N_MMAD_H
#define QUANT_BATCH_MAT_MUL_V3_RAW_LONG_N_MMAD_H
#include "kernel_operator.h"

namespace NsQuantBatchMatMulV3 {
// Keep A resident in L1, prefetch B on a flattened (N,K-panel) stream.
// For row-major M=128, K=1024 streamed C with a 2-plane L2 ring, double the
// HBM burst width per K-row to 512B across 3 L1 slots while keeping every 512B
// burst 512B-aligned (leading-256 on odd blocks or 20-core interleaved sweeps).
template<bool TRANS_B, uint32_t MAX_K, bool STREAM_C = false>
class QuantBatchMatMulV3RawLongNMmad {
	static constexpr uint32_t TM = TRANS_B ? 64 : 128;
	static constexpr uint32_t TN = 256, SN = 128, TK = 128, TK2 = 256, LK = 512, BS = 2;
	static constexpr uint32_t WN = 512, WK = 256, W_SLOT_BYTES = WN * WK;
	static constexpr uint32_t CS = TRANS_B ? 2 : 1;
	static constexpr uint32_t B_STAGES = (!TRANS_B && STREAM_C && MAX_K == 1024U) ? 3U : 2U;
	static_assert(MAX_K == 512 || MAX_K == 1024, "Bounded resident K");
	static_assert(!STREAM_C || MAX_K <= 1024, "Streamed C uses one bounded M tile");
	static_assert(BS * TM * TK <= 64 * 1024 && BS * TN * TK <= 64 * 1024, "L0 operands");
	static_assert(BS * TM * TK2 <= 64 * 1024 && BS * SN * TK2 <= 64 * 1024, "Split-N L0 operands");
	static_assert(CS * TM * TN * 4 <= 128 * 1024, "L0C capacity");
	static_assert(2U * TM * SN * 4 <= 128 * 1024, "Split-N L0C capacity");
	static_assert(TM * MAX_K + B_STAGES * TN * LK <= 512 * 1024, "L1 capacity");
	static_assert(W_SLOT_BYTES == TN * LK, "Wide-N slot matches B stage size");
	__aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
	__aicore__ inline uint32_t Up(uint32_t a, uint32_t b) { return (a + b - 1) / b * b; }
	__aicore__ inline event_t BEvent(uint32_t slot)
	{
		return static_cast<event_t>(slot < 2U ? 2U + slot : 6U);
	}
	template <bool USE_FLOAT_CARRIER = false>
	__aicore__ inline void Copy(AscendC::LocalTensor<int8_t> dst,
		AscendC::GlobalTensor<int8_t> src, uint32_t rows, uint32_t cols,
		uint32_t stride, uint32_t paddedRows)
	{
		AscendC::Nd2NzParams p{};
		p.ndNum = 1; p.nValue = rows; p.dValue = cols;
		p.srcDValue = stride; p.dstNzC0Stride = paddedRows; p.dstNzNStride = 1;
		if (stride <= 65535U) {
			AscendC::DataCopy(dst, src, p);
		} else if (!USE_FLOAT_CARRIER && stride % 2U == 0U && cols % 2U == 0U && stride / 2U <= 65535U) {
			AscendC::GlobalTensor<half> view;
			view.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(
				const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
			view.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
			p.dValue = cols / 2U; p.srcDValue = stride / 2U;
			AscendC::DataCopy(dst.ReinterpretCast<half>(), view, p);
		} else {
			AscendC::GlobalTensor<float> view;
			view.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(
				const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
			view.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
			p.dValue = cols / 4U; p.srcDValue = stride / 4U;
			AscendC::DataCopy(dst.ReinterpretCast<float>(), view, p);
		}
	}
	template <bool USE_FLOAT_CARRIER = false>
	__aicore__ inline void CopyB(AscendC::LocalTensor<int8_t> dst,
		AscendC::GlobalTensor<int8_t> b, uint32_t ni, uint32_t ki,
		uint32_t cn, uint32_t ck, uint32_t stride)
	{
		const uint64_t offset = TRANS_B ? static_cast<uint64_t>(ni) * stride + ki :
			static_cast<uint64_t>(ki) * stride + ni;
		Copy<USE_FLOAT_CARRIER>(dst, b[offset], TRANS_B ? cn : ck, TRANS_B ? ck : cn,
			stride, TRANS_B ? Up(cn, 32) : ck);
	}
	template <bool SET_ATOMIC_MODE = false>
	__aicore__ inline void RunQuarter512(AscendC::LocalTensor<int8_t> a1,
		AscendC::LocalTensor<int8_t> b1Slot, AscendC::LocalTensor<int8_t> a2,
		AscendC::LocalTensor<int8_t> b2, AscendC::LocalTensor<int32_t> c,
		AscendC::GlobalTensor<int32_t> out, uint32_t panel, uint32_t q,
		bool isInit, bool doFix, bool releaseSlot, event_t slotEv,
		uint64_t outBase, bool waitFree, uint16_t freeEv, bool signalReady, uint16_t readyEv,
		bool atomicAdd, bool switchAtomic, uint32_t& aOp, uint32_t& bOp)
	{
		using namespace AscendC;
		const uint32_t as = aOp++ & 1U;
		const event_t aEv = static_cast<event_t>(4U + as);
		WaitFlag<HardEvent::M_MTE1>(aEv);
		auto al = a2[as * TM * WK];
		LoadData2DParams ap{};
		ap.repeatTimes = WK / 32U;
		ap.srcStride = TM / 16U;
		const uint32_t a1Off = q * WK * TM;
		#pragma unroll
		for (uint32_t row = 0U; row < TM; row += 16U) {
			LoadData(al[row * WK], a1[a1Off + row * 32U], ap);
		}
		#pragma unroll
		for (uint32_t sub = 0U; sub < 2U; ++sub) {
			const uint32_t bs = bOp++ & 1U;
			const event_t bEv = static_cast<event_t>(6U + bs);
			WaitFlag<HardEvent::M_MTE1>(bEv);
			auto bl = b2[bs * SN * WK];
			LoadData2dTransposeParams bp{};
			bp.repeatTimes = SN / 32U;
			bp.srcStride = WK / 32U;
			bp.dstGap = 1U;
			bp.dstFracGap = 0U;
			const uint32_t subOff = (panel * TN + sub * SN) * WK;
			#pragma unroll
			for (uint32_t gf = 0U; gf < WK / 32U; ++gf) {
				LoadDataWithTranspose(bl[gf * SN * 32U], b1Slot[subOff + gf * 1024U], bp);
			}
			if (releaseSlot && sub == 1U) {
				SetFlag<HardEvent::MTE1_MTE2>(slotEv);
			}
			SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
			WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
			MmadParams mp{};
			mp.m = TM; mp.n = SN; mp.k = WK;
			mp.cmatrixInitVal = isInit;
			mp.unitFlag = doFix ? 3U : 2U;
			Mmad(c[sub * TM * SN], al, bl, mp);
			SetFlag<HardEvent::M_MTE1>(bEv);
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
				fp.nSize = SN; fp.mSize = TM; fp.srcStride = TM;
				fp.dstStride = TN; fp.quantPre = QuantMode_t::NoQuant;
				fp.ndNum = 1U; fp.unitFlag = 3U;
				Fixpipe(out[outBase + sub * SN], c[sub * TM * SN], fp);
				if (signalReady && sub == 1U) {
					CrossCoreSetFlag<2, PIPE_FIX>(readyEv);
				}
			}
		}
		SetFlag<HardEvent::M_MTE1>(aEv);
	}

	__aicore__ inline void GroupGeom(uint32_t g, bool sweepMode, uint32_t core,
		uint32_t workers, uint32_t fullSweeps, uint32_t tailCol,
		uint32_t firstN, uint32_t blockN, bool lead256,
		uint32_t& gmCol, uint32_t& groupN)
	{
		if (sweepMode) {
			if (g < fullSweeps) {
				const uint32_t lane = (core + g * 3U) % workers;
				gmCol = (g * workers + lane) * WN;
				groupN = WN;
			} else {
				gmCol = tailCol;
				groupN = TN;
			}
		} else if (lead256) {
			if (g == 0U) {
				gmCol = firstN;
				groupN = TN;
			} else {
				const uint32_t localCol = TN + (g - 1U) * WN;
				gmCol = firstN + localCol;
				groupN = Min(WN, blockN - localCol);
			}
		} else {
			const uint32_t localCol = g * WN;
			gmCol = firstN + localCol;
			groupN = Min(WN, blockN - localCol);
		}
	}

public:
	template <uint32_t RING_GROUPS = 1U, bool USE_FLOAT_CARRIER = false, bool USE_ATOMIC_ADD = false>
	__aicore__ inline void ComputeWide512(AscendC::GlobalTensor<int8_t> a,
		AscendC::GlobalTensor<int8_t> b, AscendC::GlobalTensor<int32_t> out,
		uint32_t bStride, bool sweepMode, uint32_t core, uint32_t workers,
		uint32_t fullSweeps, uint32_t tailCol, uint32_t firstN, uint32_t blockN,
		bool lead256, uint32_t numGroups, uint16_t readyFlag = 4U, uint16_t freeFlag = 8U)
	{
		using namespace AscendC;
		static_assert(RING_GROUPS == 1U || RING_GROUPS == 2U, "Supported ring groups");
		SetMMLayoutTransform(true);
		LocalTensor<int8_t> a1(TPosition::A1, 0U, TM * MAX_K);
		LocalTensor<int8_t> b1(TPosition::B1, TM * MAX_K, B_STAGES * W_SLOT_BYTES);
		LocalTensor<int8_t> a2(TPosition::A2, 0U, BS * TM * WK);
		LocalTensor<int8_t> b2(TPosition::B2, 0U, BS * SN * WK);
		LocalTensor<int32_t> c(TPosition::CO1, 0U, 2U * TM * SN);
		const uint32_t totalPkgs = numGroups * 4U;
		constexpr uint64_t PANEL_ELEMS = static_cast<uint64_t>(TM) * TN;
		Copy<USE_FLOAT_CARRIER>(a1, a, TM, MAX_K, MAX_K, TM);
		SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
		// A1 and B1 are disjoint: seed all 3 B1 slots immediately behind A1.
		const uint32_t kXor = (core & 1U) << 1U;
		#pragma unroll
		for (uint32_t seed = 0U; seed < 3U; ++seed) {
			const uint32_t sg = seed >> 2U, sq = (seed & 3U) ^ kXor;
			uint32_t sCol = 0U, sN = 0U;
			GroupGeom(sg, sweepMode, core, workers, fullSweeps, tailCol,
				firstN, blockN, lead256, sCol, sN);
			CopyB<USE_FLOAT_CARRIER>(b1[seed * W_SLOT_BYTES], b, sCol, sq * WK, sN, WK, bStride);
			SetFlag<HardEvent::MTE2_MTE1>(BEvent(seed));
		}
		WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID7);
		uint32_t aOp = 0U, bOp = 0U;
		uint32_t s0 = 0U;
		bool usedLeft[2] = {false, false};
		bool usedRight[2] = {false, false};
		for (uint32_t g = 0U; g < numGroups; ++g) {
			uint32_t gmCol = 0U, groupN = 0U;
			GroupGeom(g, sweepMode, core, workers, fullSweeps, tailCol,
				firstN, blockN, lead256, gmCol, groupN);
			const uint32_t panels = groupN / TN;
			const uint32_t rSlot = RING_GROUPS == 1U ? 0U : (g & 1U);
			const bool waitLeftBase = usedLeft[rSlot];
			const bool waitRightBase = usedRight[rSlot];
			const uint64_t slotBase = USE_ATOMIC_ADD ?
				(static_cast<uint64_t>(rSlot) * 2UL * PANEL_ELEMS) :
				(static_cast<uint64_t>(rSlot) * 4UL * PANEL_ELEMS);
			for (uint32_t h = 0U; h < 2U; ++h) {
				const uint32_t p0 = g * 4U + h * 2U;
				const uint32_t p1 = p0 + 1U;
				const uint32_t s1 = (s0 == 2U) ? 0U : (s0 + 1U);
				const event_t ev0 = BEvent(s0);
				const event_t ev1 = BEvent(s1);
				const uint16_t readyLeftEv = USE_ATOMIC_ADD ? readyFlag :
					static_cast<uint16_t>(readyFlag + rSlot * 2U + h);
				const uint16_t readyRightEv = USE_ATOMIC_ADD ? static_cast<uint16_t>(readyFlag + 1U) :
					static_cast<uint16_t>(readyFlag + rSlot * 2U + h);
				const uint16_t freeLeftEv = USE_ATOMIC_ADD ? static_cast<uint16_t>(freeFlag + rSlot * 2U) :
					static_cast<uint16_t>(freeFlag + rSlot * 2U + h);
				const uint16_t freeRightEv = USE_ATOMIC_ADD ? static_cast<uint16_t>(freeFlag + rSlot * 2U + 1U) :
					static_cast<uint16_t>(freeFlag + 4U + rSlot * 2U + h);
				const uint64_t planeBase = USE_ATOMIC_ADD ?
					slotBase : (slotBase + static_cast<uint64_t>(h) * 2UL * PANEL_ELEMS);
				const bool waitLeft = USE_ATOMIC_ADD ? (h == 0U && waitLeftBase) : waitLeftBase;
				const bool waitRight = USE_ATOMIC_ADD ? (h == 0U && waitRightBase) : waitRightBase;
				const bool signalReady = USE_ATOMIC_ADD ? (h == 1U) : true;
				const bool atomicAdd = USE_ATOMIC_ADD && (h == 1U);
				const bool switchAtomic = USE_ATOMIC_ADD && (h == 1U || g > 0U);
				auto b1Slot0 = b1[s0 * W_SLOT_BYTES];
				auto b1Slot1 = b1[s1 * W_SLOT_BYTES];
				WaitFlag<HardEvent::MTE2_MTE1>(ev0);
				RunQuarter512<USE_ATOMIC_ADD>(a1, b1Slot0, a2, b2, c, out, 0U, (h * 2U) ^ kXor,
					true, false, panels == 1U, ev0, planeBase, false, freeLeftEv, false, readyLeftEv,
					atomicAdd, false, aOp, bOp);
				if (panels == 1U && p0 + 3U < totalPkgs) {
					const uint32_t fPkg = p0 + 3U;
					uint32_t fCol = 0U, fN = 0U;
					GroupGeom(fPkg >> 2U, sweepMode, core, workers, fullSweeps, tailCol,
						firstN, blockN, lead256, fCol, fN);
					WaitFlag<HardEvent::MTE1_MTE2>(ev0);
					CopyB<USE_FLOAT_CARRIER>(b1Slot0, b, fCol, ((fPkg & 3U) ^ kXor) * WK, fN, WK, bStride);
					SetFlag<HardEvent::MTE2_MTE1>(ev0);
				}
				WaitFlag<HardEvent::MTE2_MTE1>(ev1);
				RunQuarter512<USE_ATOMIC_ADD>(a1, b1Slot1, a2, b2, c, out, 0U, ((h * 2U) ^ kXor) + 1U,
					false, true, panels == 1U, ev1, planeBase, waitLeft, freeLeftEv, signalReady, readyLeftEv,
					atomicAdd, switchAtomic, aOp, bOp);
				if (panels == 1U) {
					if (p1 + 3U < totalPkgs) {
						const uint32_t fPkg = p1 + 3U;
						uint32_t fCol = 0U, fN = 0U;
						GroupGeom(fPkg >> 2U, sweepMode, core, workers, fullSweeps, tailCol,
							firstN, blockN, lead256, fCol, fN);
						WaitFlag<HardEvent::MTE1_MTE2>(ev1);
						CopyB<USE_FLOAT_CARRIER>(b1Slot1, b, fCol, ((fPkg & 3U) ^ kXor) * WK, fN, WK, bStride);
						SetFlag<HardEvent::MTE2_MTE1>(ev1);
					}
				} else {
					RunQuarter512<USE_ATOMIC_ADD>(a1, b1Slot0, a2, b2, c, out, 1U, (h * 2U) ^ kXor,
						true, false, true, ev0, planeBase + PANEL_ELEMS, false, freeRightEv, false, readyRightEv,
						atomicAdd, false, aOp, bOp);
					if (p0 + 3U < totalPkgs) {
						const uint32_t fPkg = p0 + 3U;
						uint32_t fCol = 0U, fN = 0U;
						GroupGeom(fPkg >> 2U, sweepMode, core, workers, fullSweeps, tailCol,
							firstN, blockN, lead256, fCol, fN);
						WaitFlag<HardEvent::MTE1_MTE2>(ev0);
						CopyB<USE_FLOAT_CARRIER>(b1Slot0, b, fCol, ((fPkg & 3U) ^ kXor) * WK, fN, WK, bStride);
						SetFlag<HardEvent::MTE2_MTE1>(ev0);
					}
					RunQuarter512<USE_ATOMIC_ADD>(a1, b1Slot1, a2, b2, c, out, 1U, ((h * 2U) ^ kXor) + 1U,
						false, true, true, ev1, planeBase + PANEL_ELEMS, waitRight, freeRightEv,
						signalReady, readyRightEv, atomicAdd, false, aOp, bOp);
					if (p1 + 3U < totalPkgs) {
						const uint32_t fPkg = p1 + 3U;
						uint32_t fCol = 0U, fN = 0U;
						GroupGeom(fPkg >> 2U, sweepMode, core, workers, fullSweeps, tailCol,
							firstN, blockN, lead256, fCol, fN);
						WaitFlag<HardEvent::MTE1_MTE2>(ev1);
						CopyB<USE_FLOAT_CARRIER>(b1Slot1, b, fCol, ((fPkg & 3U) ^ kXor) * WK, fN, WK, bStride);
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
		uint32_t m, uint32_t n, uint32_t k, uint32_t bStride, uint32_t outStride,
		uint16_t readyFlag = 0, bool reuseA = false,
		bool releaseB = false, uint16_t bReleaseFlag = 0, bool drainFix = true,
		bool continuePipeline = false, uint16_t freeFlag = 0, uint32_t tileStep = 1U)
	{
		using namespace AscendC;
		SetMMLayoutTransform(true);
		LocalTensor<int8_t> a1(TPosition::A1, 0, TM * MAX_K);
		LocalTensor<int8_t> b1(TPosition::B1, TM * MAX_K, B_STAGES * TN * LK);
		if constexpr (!TRANS_B && STREAM_C && MAX_K == 1024U) {
			if (m <= TM && (n % TN == 0U) && (k % TK2 == 0U) && !continuePipeline && drainFix) {
				const uint32_t cm = m, pm = Up(cm, 32U);
				LocalTensor<int8_t> a2(TPosition::A2, 0U, BS * TM * TK2);
				LocalTensor<int8_t> b2(TPosition::B2, 0U, BS * SN * TK2);
				LocalTensor<int32_t> c(TPosition::CO1, 0U, 2U * TM * SN);
				if (!reuseA) {
					Copy(a1, a, cm, k, k, pm);
					SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
				}
				SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
				SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
				SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
				SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
				SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
				SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
				SetFlag<HardEvent::M_MTE1>(EVENT_ID7);
				const uint32_t kSteps = (k + LK - 1U) / LK;
				const uint32_t nTiles = n / TN;
				const uint32_t totalPanels = nTiles * kSteps;
				for (uint32_t seed = 0U; seed < Min(2U, totalPanels); ++seed) {
					const uint32_t sn = (seed / kSteps) * tileStep * TN;
					const uint32_t sk = (seed % kSteps) * LK;
					WaitFlag<HardEvent::MTE1_MTE2>(BEvent(seed));
					CopyB(b1[seed * TN * LK], b, sn, sk, TN, Min(LK, k - sk), bStride);
					SetFlag<HardEvent::MTE2_MTE1>(BEvent(seed));
				}
				if (!reuseA) {
					WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
				}
				uint32_t panel = 0U, aOp = 0U, bOp = 0U;
				for (uint32_t pIdx = 0U; pIdx < nTiles; ++pIdx) {
					const uint64_t offset = freeFlag != 0U ?
						static_cast<uint64_t>(pIdx & 3U) * TN * m :
						static_cast<uint64_t>(pIdx) * TN * m;
					for (uint32_t ks = 0U; ks < kSteps; ++ks) {
						const uint32_t kg = ks * LK;
						const uint32_t current = panel++;
						const uint32_t group = current % B_STAGES;
						const uint32_t groupK = Min(LK, k - kg);
						const uint32_t future = current + 2U;
						if (future < totalPanels) {
							const uint32_t next = future % B_STAGES;
							const uint32_t fn = (future / kSteps) * tileStep * TN;
							const uint32_t fk = (future % kSteps) * LK;
							WaitFlag<HardEvent::MTE1_MTE2>(BEvent(next));
							CopyB(b1[next * TN * LK], b, fn, fk, TN, Min(LK, k - fk), bStride);
							SetFlag<HardEvent::MTE2_MTE1>(BEvent(next));
						}
						WaitFlag<HardEvent::MTE2_MTE1>(BEvent(group));
						auto bg = b1[group * TN * LK];
						for (uint32_t innerK = 0U; innerK < groupK; innerK += TK2) {
							const uint32_t ki = kg + innerK;
							const uint32_t as = aOp++ & 1U;
							const event_t aEv = static_cast<event_t>(4U + as);
							WaitFlag<HardEvent::M_MTE1>(aEv);
							auto al = a2[as * TM * TK2];
							LoadData2DParams ap{};
							ap.repeatTimes = TK2 / 32U;
							ap.srcStride = pm / 16U;
							for (uint32_t row = 0U; row < cm; row += 16U) {
								LoadData(al[row * TK2], a1[ki * pm + row * 32U], ap);
							}
							const bool lastSlice = (ks + 1U == kSteps) && (innerK + TK2 >= groupK);
							#pragma unroll
							for (uint32_t sub = 0U; sub < 2U; ++sub) {
								const uint32_t bs = bOp++ & 1U;
								const event_t bEv = static_cast<event_t>(6U + bs);
								WaitFlag<HardEvent::M_MTE1>(bEv);
								auto bl = b2[bs * SN * TK2];
								LoadData2dTransposeParams bp{};
								bp.repeatTimes = SN / 32U;
								bp.srcStride = groupK / 32U;
								bp.dstGap = 1U;
								bp.dstFracGap = 0U;
								const uint32_t subOff = sub * SN * groupK;
								#pragma unroll
								for (uint32_t g = 0U; g < TK2 / 32U; ++g) {
									LoadDataWithTranspose(bl[g * SN * 32U],
										bg[subOff + (innerK + g * 32U) * 32U], bp);
								}
								if (sub == 1U && innerK + TK2 >= groupK) {
									SetFlag<HardEvent::MTE1_MTE2>(BEvent(group));
								}
								SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
								WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
								MmadParams mp{};
								mp.m = cm; mp.n = SN; mp.k = TK2;
								mp.cmatrixInitVal = (ks == 0U && innerK == 0U);
								mp.unitFlag = lastSlice ? 3U : 2U;
								Mmad(c[sub * TM * SN], al, bl, mp);
								if (Up(cm, 16U) * SN < 10U * 16U * 16U) { PipeBarrier<PIPE_M>(); }
								SetFlag<HardEvent::M_MTE1>(bEv);
								if (lastSlice) {
									if (sub == 0U && freeFlag != 0U && pIdx >= 4U) {
										CrossCoreWaitFlag<2, PIPE_FIX>(
											static_cast<uint16_t>(freeFlag + (pIdx & 1U)));
									}
									FixpipeParamsV220 fp{};
									fp.nSize = SN; fp.mSize = cm; fp.srcStride = Up(cm, 16U);
									fp.dstStride = TN; fp.quantPre = QuantMode_t::NoQuant;
									fp.ndNum = 1U; fp.unitFlag = 3U;
									Fixpipe(out[offset + sub * SN], c[sub * TM * SN], fp);
									if (sub == 1U) {
										CrossCoreSetFlag<2, PIPE_FIX>(
											static_cast<uint16_t>(readyFlag + (pIdx & 1U)));
									}
								}
							}
							SetFlag<HardEvent::M_MTE1>(aEv);
						}
					}
				}
				WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
				WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
				WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
				PipeBarrier<PIPE_FIX>();
				WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
				WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
				WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
				WaitFlag<HardEvent::M_MTE1>(EVENT_ID7);
				return;
			}
		}
		LocalTensor<int8_t> a2(TPosition::A2, 0, BS * TM * TK);
		LocalTensor<int8_t> b2(TPosition::B2, 0, BS * TN * TK);
		LocalTensor<int32_t> c(TPosition::CO1, 0, CS * TM * TN);
		if (!continuePipeline) {
			SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
			SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
		}
		uint32_t op = 0, tile = 0;
		for (uint32_t mi = 0; mi < m; mi += TM) {
			const uint32_t cm = Min(TM, m - mi), pm = Up(cm, 32);
			if (!reuseA || mi != 0) {
				if constexpr (!TRANS_B) {
					SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
					WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
				}
				Copy(a1, a[static_cast<uint64_t>(mi) * k], cm, k, k, pm);
				SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
				WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
			}
			if (!continuePipeline || mi != 0) {
				SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
				SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
				if constexpr (B_STAGES == 3U) { SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID6); }
			}
			uint32_t panel = 0;
			const uint32_t kSteps = (k + LK - 1U) / LK;
			const uint32_t nTiles = (n + TN - 1U) / TN;
			const uint32_t totalPanels = nTiles * kSteps;
			if constexpr (B_STAGES == 3U) {
				for (uint32_t seed = 0U; seed < Min(2U, totalPanels); ++seed) {
					const uint32_t sn = (seed / kSteps) * tileStep * TN;
					const uint32_t sk = (seed % kSteps) * LK;
					WaitFlag<HardEvent::MTE1_MTE2>(BEvent(seed));
					CopyB(b1[seed * TN * LK], b, sn, sk,
						Min(TN, n - (seed / kSteps) * TN), Min(LK, k - sk), bStride);
					SetFlag<HardEvent::MTE2_MTE1>(BEvent(seed));
				}
			}
			for (uint32_t pIdx = 0; pIdx < nTiles; ++pIdx) {
				const uint32_t ni = pIdx * TN;
				const uint32_t cn = Min(TN, n - ni), pn = Up(cn, 32);
				auto acc = c[(tile++ % CS) * TM * TN];
				for (uint32_t ks = 0; ks < kSteps; ++ks) {
					const uint32_t kg = ks * LK;
					const uint32_t current = panel++;
					const uint32_t group = current % B_STAGES, groupK = Min(LK, k - kg);
					if constexpr (B_STAGES == 3U) {
						const uint32_t future = current + 2U;
						if (future < totalPanels) {
							const uint32_t next = future % B_STAGES;
							const uint32_t fn = (future / kSteps) * tileStep * TN;
							const uint32_t fk = (future % kSteps) * LK;
							WaitFlag<HardEvent::MTE1_MTE2>(BEvent(next));
							CopyB(b1[next * TN * LK], b, fn, fk,
								Min(TN, n - (future / kSteps) * TN), Min(LK, k - fk), bStride);
							SetFlag<HardEvent::MTE2_MTE1>(BEvent(next));
						}
					} else {
						if (pIdx == 0 && ks == 0) {
							WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
							CopyB(b1, b, 0, kg, cn, groupK, bStride);
							if (releaseB && mi + TM >= m && n <= TN && k <= LK) {
								CrossCoreSetFlag<2, PIPE_MTE2>(bReleaseFlag);
							}
							SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
						}
						const uint32_t nextKs = ks + 1U < kSteps ? ks + 1U : 0U;
						const uint32_t nextK = nextKs * LK;
						const uint32_t nextPIdx = ks + 1U < kSteps ? pIdx : pIdx + 1U;
						if (nextPIdx < nTiles) {
							const uint32_t next = group ^ 1U;
							const event_t e = static_cast<event_t>(2 + next);
							WaitFlag<HardEvent::MTE1_MTE2>(e);
							CopyB(b1[next * TN * LK], b, nextPIdx * tileStep * TN, nextK,
								Min(TN, n - nextPIdx * TN), Min(LK, k - nextK), bStride);
							if (releaseB && mi + TM >= m && nextPIdx + 1U >= nTiles && nextKs + 1U == kSteps) {
								CrossCoreSetFlag<2, PIPE_MTE2>(bReleaseFlag);
							}
							SetFlag<HardEvent::MTE2_MTE1>(e);
						}
					}
					WaitFlag<HardEvent::MTE2_MTE1>(BEvent(group));
					for (uint32_t innerK = 0; innerK < groupK; innerK += TK) {
						const uint32_t ki = kg + innerK, ck = Min(TK, groupK - innerK);
						const uint32_t slot = op++ & 1U;
						const event_t e = static_cast<event_t>(4 + slot);
						WaitFlag<HardEvent::M_MTE1>(e);
						auto al = a2[slot * TM * TK], bl = b2[slot * TN * TK];
						LoadData2DParams ap{};
						ap.repeatTimes = ck / 32; ap.srcStride = pm / 16;
						for (uint32_t row = 0; row < cm; row += 16) {
							LoadData(al[row * ck], a1[ki * pm + row * 32], ap);
						}
						auto bg = b1[group * TN * LK];
						if constexpr (TRANS_B) {
							LoadData2DParams bp{};
							bp.repeatTimes = pn / 16; bp.srcStride = 1;
							for (uint32_t g = 0; g < ck / 32; ++g) {
								LoadData(bl[g * pn * 32], bg[(innerK + g * 32) * pn], bp);
							}
						} else {
							LoadData2dTransposeParams bp{};
							bp.repeatTimes = pn / 32; bp.srcStride = groupK / 32;
							bp.dstGap = 1; bp.dstFracGap = 0;
							for (uint32_t g = 0; g < ck / 32; ++g) {
								LoadDataWithTranspose(bl[g * pn * 32], bg[(innerK + g * 32) * 32], bp);
							}
						}
						if (innerK + TK >= groupK) {
							SetFlag<HardEvent::MTE1_MTE2>(BEvent(group));
						}
						SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
						WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
						MmadParams mp{};
						mp.m = cm; mp.n = pn; mp.k = ck; mp.cmatrixInitVal = (ks == 0U && innerK == 0U);
						mp.unitFlag = (ks + 1U == kSteps && innerK + TK >= groupK) ? 3 : 2;
						Mmad(acc, al, bl, mp);
						if (Up(cm, 16) * pn < 10U * 16U * 16U) { PipeBarrier<PIPE_M>(); }
						SetFlag<HardEvent::M_MTE1>(e);
					}
				}
				if constexpr (STREAM_C) {
					if (freeFlag != 0U && pIdx >= 4U) {
						CrossCoreWaitFlag<2, PIPE_FIX>(static_cast<uint16_t>(freeFlag + (pIdx & 1U)));
					}
				}
				FixpipeParamsV220 fp{};
				fp.nSize = pn; fp.mSize = cm; fp.srcStride = Up(cm, 16);
				fp.dstStride = STREAM_C ? cn : outStride; fp.quantPre = QuantMode_t::NoQuant;
				fp.ndNum = 1; fp.unitFlag = 3;
				const uint64_t offset = STREAM_C ?
					(freeFlag != 0U ? static_cast<uint64_t>(pIdx & 3U) * TN * m :
						static_cast<uint64_t>(pIdx) * TN * m) :
					static_cast<uint64_t>(mi) * outStride + ni;
				Fixpipe(out[offset], acc, fp);
				if constexpr (STREAM_C) {
					CrossCoreSetFlag<2, PIPE_FIX>(static_cast<uint16_t>(readyFlag + (pIdx & 1U)));
				}
			}
			if (drainFix || mi + TM < m) {
				WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
				WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
				if constexpr (B_STAGES == 3U) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6); }
			}
		}
		if (drainFix) {
			PipeBarrier<PIPE_FIX>();
			WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
			WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
		}
	}
};
}
#endif
