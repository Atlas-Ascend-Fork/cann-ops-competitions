#ifndef QUANT_BATCH_MAT_MUL_V3_LONG_N_MMAD_H
#define QUANT_BATCH_MAT_MUL_V3_LONG_N_MMAD_H
#include "kernel_operator.h"

namespace NsQuantBatchMatMulV3 {
// Keep A resident in L1/L0A, prefetch B on a flattened (N,K-panel) stream.
// Supports optional 4-slot L2 output ring (freeFlag) and 2x256 KiB wide FT512
// B loading with A1 aliased at slot 1.
template<bool TRANS_B, uint32_t MAX_K, bool STREAM_C = false, bool RESIDENT_A0 = false,
	uint32_t B_STAGES = 2U>
class QuantBatchMatMulV3LongNMmad {
	static constexpr uint32_t TM = TRANS_B ? 64 : 128;
	static constexpr uint32_t TN = 256, TK = 128, LK = 512, BS = 2;
	static constexpr uint32_t CS = TRANS_B ? 2 : 1;
	static_assert(MAX_K == 512 || MAX_K == 1024, "Bounded resident K");
	static_assert(!STREAM_C || (TRANS_B && MAX_K == 512), "Streamed C uses one short-M tile");
	static_assert(BS * TM * TK <= 64 * 1024 && BS * TN * TK <= 64 * 1024, "L0 operands");
	static_assert(CS * TM * TN * 4 <= 128 * 1024, "L0C capacity");
	static_assert(TM * MAX_K + B_STAGES * TN * LK <= 512 * 1024, "L1 capacity");
	static_assert(B_STAGES == 2U || (B_STAGES == 3U && RESIDENT_A0 && STREAM_C && TRANS_B),
		"Three independent FT B slots");
	static_assert(!RESIDENT_A0 || (TRANS_B && STREAM_C && TM * MAX_K <= 64U * 1024U),
		"Resident A0 fits one complete streamed FT M tile");
	__aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
	__aicore__ inline uint32_t Up(uint32_t a, uint32_t b) { return (a + b - 1) / b * b; }
	__aicore__ inline event_t BEvent(uint32_t slot)
	{
		return static_cast<event_t>(slot < 2U ? 2U + slot : 6U);
	}
	__aicore__ inline event_t BEvent4(uint32_t slot)
	{
		return static_cast<event_t>(slot < 2U ? 2U + slot : 4U + slot);
	}
	template <bool USE_FLOAT = false>
	__aicore__ inline void Copy(AscendC::LocalTensor<int8_t> dst,
		AscendC::GlobalTensor<int8_t> src, uint32_t rows, uint32_t cols,
		uint32_t stride, uint32_t paddedRows)
	{
		AscendC::Nd2NzParams p{};
		p.ndNum = 1; p.nValue = rows; p.dValue = cols;
		p.srcDValue = stride; p.dstNzC0Stride = paddedRows; p.dstNzNStride = 1;
		if constexpr (USE_FLOAT) {
			if (cols % 4U == 0U && stride % 4U == 0U && stride / 4U <= 65535U) {
				AscendC::GlobalTensor<float> view;
				view.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(
					const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
				view.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
				p.dValue = cols / 4U;
				p.srcDValue = stride / 4U;
				AscendC::DataCopy(dst.ReinterpretCast<float>(), view, p);
				return;
			}
		}
		AscendC::DataCopy(dst, src, p);
	}
	template <bool USE_FLOAT = false>
	__aicore__ inline void CopyB(AscendC::LocalTensor<int8_t> dst,
		AscendC::GlobalTensor<int8_t> b, uint32_t ni, uint32_t ki,
		uint32_t cn, uint32_t ck, uint32_t stride)
	{
		const uint64_t offset = TRANS_B ? static_cast<uint64_t>(ni) * stride + ki :
			static_cast<uint64_t>(ki) * stride + ni;
		Copy<USE_FLOAT>(dst, b[offset], TRANS_B ? cn : ck, TRANS_B ? ck : cn,
			stride, TRANS_B ? Up(cn, 32) : ck);
	}
public:
	template <uint32_t RING = 4U, bool USE_FLOAT = false>
	__aicore__ inline void ComputeSweeps3Slot(AscendC::GlobalTensor<int8_t> a,
		AscendC::GlobalTensor<int8_t> b, AscendC::GlobalTensor<int32_t> out,
		uint32_t ownedN, uint16_t readyFlag, uint16_t freeFlag,
		bool sweepMode, uint32_t core, uint32_t workers,
		uint32_t fullSweeps, uint32_t tailCol)
	{
		using namespace AscendC;
		static_assert(TRANS_B && STREAM_C && RESIDENT_A0 && MAX_K == 512U && B_STAGES == 3U,
			"3-slot FT sweeps require resident A0 and 3 B stages");
		static_assert((RING & (RING - 1U)) == 0U && RING >= 2U && RING <= 16U, "Power-of-2 ring");
		constexpr uint32_t WN = 512U;
		const uint32_t nTiles = ownedN / TN;
		if (nTiles < 2U) { return; }
		SetMMLayoutTransform(true);
		LocalTensor<int8_t> a1(TPosition::A1, 0U, TM * MAX_K);
		LocalTensor<int8_t> b1(TPosition::B1, TM * MAX_K, B_STAGES * TN * LK);
		LocalTensor<int8_t> a2(TPosition::A2, 0U, TM * MAX_K);
		LocalTensor<int8_t> b2(TPosition::B2, 0U, BS * TN * TK);
		LocalTensor<int32_t> c(TPosition::CO1, 0U, CS * TM * TN);
		// A1 [0, 32 KiB) and B1 [32 KiB, 416 KiB) are disjoint: seed 2 B tiles behind A.
		Copy<false>(a1, a, TM, MAX_K, MAX_K, TM);
		SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
		#pragma unroll
		for (uint32_t seed = 0U; seed < 2U; ++seed) {
			const uint32_t sg = seed >> 1U, sp = seed & 1U;
			const uint32_t sCol = sweepMode ?
				((sg < fullSweeps ? (sg * workers + core) * WN : tailCol) + sp * TN) :
				(seed * TN);
			CopyB<USE_FLOAT>(b1[seed * TN * LK], b, sCol, 0U, TN, MAX_K, MAX_K);
			SetFlag<HardEvent::MTE2_MTE1>(BEvent(seed));
		}
		WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
		for (uint32_t ki = 0U; ki < MAX_K; ki += TK) {
			auto local = a2[(ki / TK) * TM * TK];
			LoadData2DParams ap{};
			ap.repeatTimes = TK / 32U; ap.srcStride = TM / 16U;
			#pragma unroll
			for (uint32_t row = 0U; row < TM; row += 16U) {
				LoadData(local[row * TK], a1[ki * TM + row * 32U], ap);
			}
		}
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
		uint32_t op = 0U, slot = 0U, nextSlot = 2U;
		for (uint32_t tIdx = 0U; tIdx < nTiles; ++tIdx) {
			const event_t curEv = BEvent(slot);
			if (tIdx + 2U < nTiles) {
				const uint32_t ft = tIdx + 2U;
				const event_t nextEv = BEvent(nextSlot);
				const uint32_t fg = ft >> 1U, fp = ft & 1U;
				const uint32_t fCol = sweepMode ?
					((fg < fullSweeps ? (fg * workers + core) * WN : tailCol) + fp * TN) :
					(ft * TN);
				WaitFlag<HardEvent::MTE1_MTE2>(nextEv);
				CopyB<USE_FLOAT>(b1[nextSlot * TN * LK], b, fCol, 0U, TN, MAX_K, MAX_K);
				SetFlag<HardEvent::MTE2_MTE1>(nextEv);
			}
			WaitFlag<HardEvent::MTE2_MTE1>(curEv);
			auto bg = b1[slot * TN * LK];
			auto acc = c[(tIdx & 1U) * TM * TN];
			#pragma unroll
			for (uint32_t innerK = 0U; innerK < MAX_K; innerK += TK) {
				const uint32_t bSlot = op++ & 1U;
				const event_t bEv = static_cast<event_t>(4U + bSlot);
				WaitFlag<HardEvent::M_MTE1>(bEv);
				auto al = a2[(innerK / TK) * TM * TK];
				auto bl = b2[bSlot * TN * TK];
				LoadData2DParams bp{};
				bp.repeatTimes = (TN / 16U) * (TK / 32U); bp.srcStride = 1U;
				LoadData(bl, bg[innerK * TN], bp);
				if (innerK + TK >= MAX_K) {
					SetFlag<HardEvent::MTE1_MTE2>(curEv);
				}
				SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
				WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
				MmadParams mp{};
				mp.m = TM; mp.n = TN; mp.k = TK;
				mp.cmatrixInitVal = (innerK == 0U);
				mp.unitFlag = (innerK + TK >= MAX_K) ? 3U : 2U;
				Mmad(acc, al, bl, mp);
				SetFlag<HardEvent::M_MTE1>(bEv);
			}
			if (freeFlag != 0U && tIdx >= RING) {
				CrossCoreWaitFlag<2, PIPE_FIX>(static_cast<uint16_t>(freeFlag + (tIdx & 1U)));
			}
			FixpipeParamsV220 fp{};
			fp.nSize = TN; fp.mSize = TM; fp.srcStride = TM;
			fp.dstStride = TN; fp.quantPre = QuantMode_t::NoQuant;
			fp.ndNum = 1U; fp.unitFlag = 3U;
			const uint64_t offset = freeFlag != 0U ?
				static_cast<uint64_t>(tIdx & (RING - 1U)) * TN * TM :
				static_cast<uint64_t>(tIdx) * TN * TM;
			Fixpipe(out[offset], acc, fp);
			CrossCoreSetFlag<2, PIPE_FIX>(static_cast<uint16_t>(readyFlag + (tIdx & 1U)));
			slot = (slot == 2U) ? 0U : (slot + 1U);
			nextSlot = (nextSlot == 2U) ? 0U : (nextSlot + 1U);
		}
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
		PipeBarrier<PIPE_FIX>();
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
	}

	template <bool ROTATE_SWEEP = false>
	__aicore__ inline void FineTileGeom(uint32_t tIdx, uint32_t core, uint32_t workers,
		uint32_t fullPairs, uint32_t extraFull256, uint32_t fineTailCol, uint32_t fineTailN,
		uint32_t& col, uint32_t& cn)
	{
		if (tIdx < fullPairs * 2U) {
			const uint32_t g = tIdx >> 1U, p = tIdx & 1U;
			const uint32_t lane = ROTATE_SWEEP ? ((core + g * 3U + (g >> 1U)) % workers) : core;
			col = (g * workers + lane) * 512U + p * TN;
			cn = TN;
		} else if (tIdx < fullPairs * 2U + extraFull256) {
			const uint32_t e = tIdx - fullPairs * 2U;
			const uint32_t g = fullPairs + e;
			const uint32_t lane = ROTATE_SWEEP ? ((core + g * 3U + (g >> 1U)) % workers) : core;
			col = (fullPairs * 2U + e) * workers * TN + lane * TN;
			cn = TN;
		} else {
			col = fineTailCol;
			cn = fineTailN;
		}
	}

	template <uint32_t RING = 4U, bool USE_FLOAT = false, bool ROTATE_SWEEP = false>
	__aicore__ inline void ComputeSweeps3SlotFine(AscendC::GlobalTensor<int8_t> a,
		AscendC::GlobalTensor<int8_t> b, AscendC::GlobalTensor<int32_t> out,
		uint32_t nTiles, uint16_t readyFlag, uint16_t freeFlag,
		uint32_t core, uint32_t workers, uint32_t fullPairs,
		uint32_t extraFull256, uint32_t fineTailCol, uint32_t fineTailN)
	{
		using namespace AscendC;
		static_assert(TRANS_B && STREAM_C && RESIDENT_A0 && MAX_K == 512U && B_STAGES == 3U,
			"3-slot fine FT sweeps require resident A0 and 3 B stages");
		static_assert((RING & (RING - 1U)) == 0U && RING >= 2U && RING <= 16U, "Power-of-2 ring");
		if (nTiles < 2U) { return; }
		SetMMLayoutTransform(true);
		LocalTensor<int8_t> a1(TPosition::A1, 0U, TM * MAX_K);
		LocalTensor<int8_t> b1(TPosition::B1, TM * MAX_K, B_STAGES * TN * LK);
		LocalTensor<int8_t> a2(TPosition::A2, 0U, TM * MAX_K);
		LocalTensor<int8_t> b2(TPosition::B2, 0U, BS * TN * TK);
		LocalTensor<int32_t> c(TPosition::CO1, 0U, CS * TM * TN);
		Copy<false>(a1, a, TM, MAX_K, MAX_K, TM);
		SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
		#pragma unroll
		for (uint32_t seed = 0U; seed < 2U; ++seed) {
			uint32_t sCol = 0U, sN = 0U;
			FineTileGeom<ROTATE_SWEEP>(seed, core, workers, fullPairs, extraFull256, fineTailCol, fineTailN, sCol, sN);
			CopyB<USE_FLOAT>(b1[seed * TN * LK], b, sCol, 0U, sN, MAX_K, MAX_K);
			SetFlag<HardEvent::MTE2_MTE1>(BEvent(seed));
		}
		WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
		for (uint32_t ki = 0U; ki < MAX_K; ki += TK) {
			auto local = a2[(ki / TK) * TM * TK];
			LoadData2DParams ap{};
			ap.repeatTimes = TK / 32U; ap.srcStride = TM / 16U;
			#pragma unroll
			for (uint32_t row = 0U; row < TM; row += 16U) {
				LoadData(local[row * TK], a1[ki * TM + row * 32U], ap);
			}
		}
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
		uint32_t op = 0U, slot = 0U, nextSlot = 2U;
		for (uint32_t tIdx = 0U; tIdx < nTiles; ++tIdx) {
			const event_t curEv = BEvent(slot);
			if (tIdx + 2U < nTiles) {
				const uint32_t ft = tIdx + 2U;
				const event_t nextEv = BEvent(nextSlot);
				uint32_t fCol = 0U, fN = 0U;
				FineTileGeom<ROTATE_SWEEP>(ft, core, workers, fullPairs, extraFull256, fineTailCol, fineTailN, fCol, fN);
				WaitFlag<HardEvent::MTE1_MTE2>(nextEv);
				CopyB<USE_FLOAT>(b1[nextSlot * TN * LK], b, fCol, 0U, fN, MAX_K, MAX_K);
				SetFlag<HardEvent::MTE2_MTE1>(nextEv);
			}
			uint32_t curCol = 0U, cn = 0U;
			FineTileGeom<ROTATE_SWEEP>(tIdx, core, workers, fullPairs, extraFull256, fineTailCol, fineTailN, curCol, cn);
			WaitFlag<HardEvent::MTE2_MTE1>(curEv);
			auto bg = b1[slot * TN * LK];
			auto acc = c[(tIdx & 1U) * TM * TN];
			#pragma unroll
			for (uint32_t innerK = 0U; innerK < MAX_K; innerK += TK) {
				const uint32_t bSlot = op++ & 1U;
				const event_t bEv = static_cast<event_t>(4U + bSlot);
				WaitFlag<HardEvent::M_MTE1>(bEv);
				auto al = a2[(innerK / TK) * TM * TK];
				auto bl = b2[bSlot * TN * TK];
				LoadData2DParams bp{};
				bp.repeatTimes = (cn / 16U) * (TK / 32U); bp.srcStride = 1U;
				LoadData(bl, bg[innerK * cn], bp);
				if (innerK + TK >= MAX_K) {
					SetFlag<HardEvent::MTE1_MTE2>(curEv);
				}
				SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
				WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
				MmadParams mp{};
				mp.m = TM; mp.n = cn; mp.k = TK;
				mp.cmatrixInitVal = (innerK == 0U);
				mp.unitFlag = (innerK + TK >= MAX_K) ? 3U : 2U;
				Mmad(acc, al, bl, mp);
				SetFlag<HardEvent::M_MTE1>(bEv);
			}
			if (freeFlag != 0U && tIdx >= RING) {
				CrossCoreWaitFlag<2, PIPE_FIX>(static_cast<uint16_t>(freeFlag + (tIdx & 1U)));
			}
			FixpipeParamsV220 fp{};
			fp.nSize = cn; fp.mSize = TM; fp.srcStride = TM;
			fp.dstStride = cn; fp.quantPre = QuantMode_t::NoQuant;
			fp.ndNum = 1U; fp.unitFlag = 3U;
			const uint64_t offset = freeFlag != 0U ?
				static_cast<uint64_t>(tIdx & (RING - 1U)) * TN * TM :
				static_cast<uint64_t>(tIdx) * TN * TM;
			Fixpipe(out[offset], acc, fp);
			CrossCoreSetFlag<2, PIPE_FIX>(static_cast<uint16_t>(readyFlag + (tIdx & 1U)));
			slot = (slot == 2U) ? 0U : (slot + 1U);
			nextSlot = (nextSlot == 2U) ? 0U : (nextSlot + 1U);
		}
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
		PipeBarrier<PIPE_FIX>();
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
	}


	template <uint32_t RING = 8U, bool USE_FLOAT = false, bool ROTATE_SWEEP = false>
	__aicore__ inline void ComputeSweeps4SlotFine(AscendC::GlobalTensor<int8_t> a,
		AscendC::GlobalTensor<int8_t> b, AscendC::GlobalTensor<int32_t> out,
		uint32_t nTiles, uint16_t readyFlag, uint16_t freeFlag,
		uint32_t core, uint32_t workers, uint32_t fullPairs,
		uint32_t extraFull256, uint32_t fineTailCol, uint32_t fineTailN)
	{
		using namespace AscendC;
		static_assert(TRANS_B && STREAM_C && RESIDENT_A0 && MAX_K == 512U,
			"4-slot fine FT sweeps require resident A0");
		static_assert(4U * TN * LK == 512U * 1024U, "4-slot L1 capacity");
		static_assert((RING & (RING - 1U)) == 0U && RING >= 2U && RING <= 16U, "Power-of-2 ring");
		if (nTiles < 3U) { return; }
		SetMMLayoutTransform(true);
		LocalTensor<int8_t> b1(TPosition::B1, 0U, 4U * TN * LK);
		LocalTensor<int8_t> a1(TPosition::A1, 3U * TN * LK, TM * MAX_K);
		LocalTensor<int8_t> a2(TPosition::A2, 0U, TM * MAX_K);
		LocalTensor<int8_t> b2(TPosition::B2, 0U, BS * TN * TK);
		LocalTensor<int32_t> c(TPosition::CO1, 0U, CS * TM * TN);
		Copy<false>(a1, a, TM, MAX_K, MAX_K, TM);
		SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
		#pragma unroll
		for (uint32_t seed = 0U; seed < 3U; ++seed) {
			uint32_t sCol = 0U, sN = 0U;
			FineTileGeom<ROTATE_SWEEP>(seed, core, workers, fullPairs, extraFull256, fineTailCol, fineTailN, sCol, sN);
			CopyB<USE_FLOAT>(b1[seed * TN * LK], b, sCol, 0U, sN, MAX_K, MAX_K);
			SetFlag<HardEvent::MTE2_MTE1>(BEvent4(seed));
		}
		WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
		for (uint32_t ki = 0U; ki < MAX_K; ki += TK) {
			auto local = a2[(ki / TK) * TM * TK];
			LoadData2DParams ap{};
			ap.repeatTimes = TK / 32U; ap.srcStride = TM / 16U;
			#pragma unroll
			for (uint32_t row = 0U; row < TM; row += 16U) {
				LoadData(local[row * TK], a1[ki * TM + row * 32U], ap);
			}
		}
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
		uint32_t op = 0U;
		for (uint32_t tIdx = 0U; tIdx < nTiles; ++tIdx) {
			const uint32_t slot = tIdx & 3U;
			const event_t curEv = BEvent4(slot);
			if (tIdx + 3U < nTiles) {
				const uint32_t ft = tIdx + 3U;
				const uint32_t nextSlot = ft & 3U;
				const event_t nextEv = BEvent4(nextSlot);
				uint32_t fCol = 0U, fN = 0U;
				FineTileGeom<ROTATE_SWEEP>(ft, core, workers, fullPairs, extraFull256, fineTailCol, fineTailN, fCol, fN);
				WaitFlag<HardEvent::MTE1_MTE2>(nextEv);
				CopyB<USE_FLOAT>(b1[nextSlot * TN * LK], b, fCol, 0U, fN, MAX_K, MAX_K);
				SetFlag<HardEvent::MTE2_MTE1>(nextEv);
			}
			uint32_t curCol = 0U, cn = 0U;
			FineTileGeom<ROTATE_SWEEP>(tIdx, core, workers, fullPairs, extraFull256, fineTailCol, fineTailN, curCol, cn);
			WaitFlag<HardEvent::MTE2_MTE1>(curEv);
			auto bg = b1[slot * TN * LK];
			auto acc = c[(tIdx & 1U) * TM * TN];
			#pragma unroll
			for (uint32_t innerK = 0U; innerK < MAX_K; innerK += TK) {
				const uint32_t bSlot = op++ & 1U;
				const event_t bEv = static_cast<event_t>(4U + bSlot);
				WaitFlag<HardEvent::M_MTE1>(bEv);
				auto al = a2[(innerK / TK) * TM * TK];
				auto bl = b2[bSlot * TN * TK];
				LoadData2DParams bp{};
				bp.repeatTimes = (cn / 16U) * (TK / 32U); bp.srcStride = 1U;
				LoadData(bl, bg[innerK * cn], bp);
				if (innerK + TK >= MAX_K) {
					SetFlag<HardEvent::MTE1_MTE2>(curEv);
				}
				SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
				WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
				MmadParams mp{};
				mp.m = TM; mp.n = cn; mp.k = TK;
				mp.cmatrixInitVal = (innerK == 0U);
				mp.unitFlag = (innerK + TK >= MAX_K) ? 3U : 2U;
				Mmad(acc, al, bl, mp);
				SetFlag<HardEvent::M_MTE1>(bEv);
			}
			if (freeFlag != 0U && tIdx >= RING) {
				CrossCoreWaitFlag<2, PIPE_FIX>(static_cast<uint16_t>(freeFlag + (tIdx & 1U)));
			}
			FixpipeParamsV220 fp{};
			fp.nSize = cn; fp.mSize = TM; fp.srcStride = TM;
			fp.dstStride = cn; fp.quantPre = QuantMode_t::NoQuant;
			fp.ndNum = 1U; fp.unitFlag = 3U;
			const uint64_t offset = freeFlag != 0U ?
				static_cast<uint64_t>(tIdx & (RING - 1U)) * TN * TM :
				static_cast<uint64_t>(tIdx) * TN * TM;
			Fixpipe(out[offset], acc, fp);
			CrossCoreSetFlag<2, PIPE_FIX>(static_cast<uint16_t>(readyFlag + (tIdx & 1U)));
		}
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
		PipeBarrier<PIPE_FIX>();
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
	}

	// 4x128 KiB L1 ring with A1 aliased onto slot 3 (freed once resident A0 loads),
	// sustaining a 3-deep continuous MTE2 queue with power-of-2 slot indexing.
	template <uint32_t RING = 8U, bool USE_FLOAT = false>
	__aicore__ inline void ComputeSweeps4Slot(AscendC::GlobalTensor<int8_t> a,
		AscendC::GlobalTensor<int8_t> b, AscendC::GlobalTensor<int32_t> out,
		uint32_t ownedN, uint16_t readyFlag, uint16_t freeFlag,
		bool sweepMode, uint32_t core, uint32_t workers,
		uint32_t fullSweeps, uint32_t tailCol)
	{
		using namespace AscendC;
		static_assert(TRANS_B && STREAM_C && RESIDENT_A0 && MAX_K == 512U,
			"4-slot FT sweeps require resident A0");
		static_assert(4U * TN * LK == 512U * 1024U, "4-slot L1 capacity");
		static_assert((RING & (RING - 1U)) == 0U && RING >= 2U && RING <= 16U, "Power-of-2 ring");
		constexpr uint32_t WN = 512U;
		const uint32_t nTiles = ownedN / TN;
		if (nTiles < 3U) {
			ComputeSweeps3Slot<RING, USE_FLOAT>(a, b, out, ownedN, readyFlag, freeFlag,
				sweepMode, core, workers, fullSweeps, tailCol);
			return;
		}
		SetMMLayoutTransform(true);
		LocalTensor<int8_t> b1(TPosition::B1, 0U, 4U * TN * LK);
		LocalTensor<int8_t> a1(TPosition::A1, 3U * TN * LK, TM * MAX_K);
		LocalTensor<int8_t> a2(TPosition::A2, 0U, TM * MAX_K);
		LocalTensor<int8_t> b2(TPosition::B2, 0U, BS * TN * TK);
		LocalTensor<int32_t> c(TPosition::CO1, 0U, CS * TM * TN);
		// Load A1 at slot 3 and immediately seed B slots 0, 1, 2 behind it.
		Copy<false>(a1, a, TM, MAX_K, MAX_K, TM);
		SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
		#pragma unroll
		for (uint32_t seed = 0U; seed < 3U; ++seed) {
			const uint32_t sg = seed >> 1U, sp = seed & 1U;
			const uint32_t sCol = sweepMode ?
				((sg < fullSweeps ? (sg * workers + core) * WN : tailCol) + sp * TN) :
				(seed * TN);
			CopyB<USE_FLOAT>(b1[seed * TN * LK], b, sCol, 0U, TN, MAX_K, MAX_K);
			SetFlag<HardEvent::MTE2_MTE1>(BEvent4(seed));
		}
		WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
		for (uint32_t ki = 0U; ki < MAX_K; ki += TK) {
			auto local = a2[(ki / TK) * TM * TK];
			LoadData2DParams ap{};
			ap.repeatTimes = TK / 32U; ap.srcStride = TM / 16U;
			#pragma unroll
			for (uint32_t row = 0U; row < TM; row += 16U) {
				LoadData(local[row * TK], a1[ki * TM + row * 32U], ap);
			}
		}
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
		uint32_t op = 0U;
		for (uint32_t tIdx = 0U; tIdx < nTiles; ++tIdx) {
			const uint32_t slot = tIdx & 3U;
			const event_t curEv = BEvent4(slot);
			if (tIdx + 3U < nTiles) {
				const uint32_t ft = tIdx + 3U;
				const uint32_t nextSlot = ft & 3U;
				const event_t nextEv = BEvent4(nextSlot);
				const uint32_t fg = ft >> 1U, fp = ft & 1U;
				const uint32_t fCol = sweepMode ?
					((fg < fullSweeps ? (fg * workers + core) * WN : tailCol) + fp * TN) :
					(ft * TN);
				WaitFlag<HardEvent::MTE1_MTE2>(nextEv);
				CopyB<USE_FLOAT>(b1[nextSlot * TN * LK], b, fCol, 0U, TN, MAX_K, MAX_K);
				SetFlag<HardEvent::MTE2_MTE1>(nextEv);
			}
			WaitFlag<HardEvent::MTE2_MTE1>(curEv);
			auto bg = b1[slot * TN * LK];
			auto acc = c[(tIdx & 1U) * TM * TN];
			#pragma unroll
			for (uint32_t innerK = 0U; innerK < MAX_K; innerK += TK) {
				const uint32_t bSlot = op++ & 1U;
				const event_t bEv = static_cast<event_t>(4U + bSlot);
				WaitFlag<HardEvent::M_MTE1>(bEv);
				auto al = a2[(innerK / TK) * TM * TK];
				auto bl = b2[bSlot * TN * TK];
				LoadData2DParams bp{};
				bp.repeatTimes = (TN / 16U) * (TK / 32U); bp.srcStride = 1U;
				LoadData(bl, bg[innerK * TN], bp);
				if (innerK + TK >= MAX_K) {
					SetFlag<HardEvent::MTE1_MTE2>(curEv);
				}
				SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
				WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
				MmadParams mp{};
				mp.m = TM; mp.n = TN; mp.k = TK;
				mp.cmatrixInitVal = (innerK == 0U);
				mp.unitFlag = (innerK + TK >= MAX_K) ? 3U : 2U;
				Mmad(acc, al, bl, mp);
				SetFlag<HardEvent::M_MTE1>(bEv);
			}
			if (freeFlag != 0U && tIdx >= RING) {
				CrossCoreWaitFlag<2, PIPE_FIX>(static_cast<uint16_t>(freeFlag + (tIdx & 1U)));
			}
			FixpipeParamsV220 fp{};
			fp.nSize = TN; fp.mSize = TM; fp.srcStride = TM;
			fp.dstStride = TN; fp.quantPre = QuantMode_t::NoQuant;
			fp.ndNum = 1U; fp.unitFlag = 3U;
			const uint64_t offset = freeFlag != 0U ?
				static_cast<uint64_t>(tIdx & (RING - 1U)) * TN * TM :
				static_cast<uint64_t>(tIdx) * TN * TM;
			Fixpipe(out[offset], acc, fp);
			CrossCoreSetFlag<2, PIPE_FIX>(static_cast<uint16_t>(readyFlag + (tIdx & 1U)));
		}
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
		PipeBarrier<PIPE_FIX>();
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
	}

	template <uint32_t RING = 4U>
	__aicore__ inline void Compute(AscendC::GlobalTensor<int8_t> a,
		AscendC::GlobalTensor<int8_t> b, AscendC::GlobalTensor<int32_t> out,
		uint32_t m, uint32_t n, uint32_t k, uint32_t bStride, uint32_t outStride,
		uint16_t readyFlag = 0, bool reuseA = false,
		bool releaseB = false, uint16_t bReleaseFlag = 0, bool drainFix = true,
		bool continuePipeline = false, uint16_t freeFlag = 0)
	{
		using namespace AscendC;
		SetMMLayoutTransform(true);
		LocalTensor<int8_t> a1(TPosition::A1, 0, TM * MAX_K);
		LocalTensor<int8_t> b1(TPosition::B1, TM * MAX_K, B_STAGES * TN * LK);
		LocalTensor<int8_t> a2(TPosition::A2, 0, RESIDENT_A0 ? TM * MAX_K : BS * TM * TK);
		LocalTensor<int8_t> b2(TPosition::B2, 0, BS * TN * TK);
		LocalTensor<int32_t> c(TPosition::CO1, 0, CS * TM * TN);
		if (!continuePipeline) {
			SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
			SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
		}
		uint32_t op = 0, tile = 0;
		for (uint32_t mi = 0; mi < m; mi += TM) {
			const uint32_t cm = Min(TM, m - mi), pm = Up(cm, 32);
			const bool loadA = (!reuseA || mi != 0);
			if (loadA) {
				if constexpr (!TRANS_B) {
					SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
					WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
				}
				Copy(a1, a[static_cast<uint64_t>(mi) * k], cm, k, k, pm);
				SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
				if constexpr (B_STAGES != 3U) {
					WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
				}
			}
			if (!continuePipeline || mi != 0) {
				SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
				SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
				if constexpr (B_STAGES == 3U) { SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID6); }
			}
			const uint32_t groupsK = MAX_K <= LK ? 1U : (k + LK - 1U) / LK;
			const uint32_t totalPanels = (n + TN - 1U) / TN * groupsK;
			if constexpr (B_STAGES == 3U) {
				// A1 and B1 are disjoint. Enqueue B behind A before waiting for A.
				for (uint32_t seed = 0U; seed < Min(2U, totalPanels); ++seed) {
					const uint32_t pn = MAX_K <= LK ? seed * TN : seed / groupsK * TN;
					const uint32_t pk = MAX_K <= LK ? 0U : seed % groupsK * LK;
					WaitFlag<HardEvent::MTE1_MTE2>(BEvent(seed));
					CopyB(b1[seed * TN * LK], b, pn, pk,
						Min(TN, n - pn), Min(LK, k - pk), bStride);
					SetFlag<HardEvent::MTE2_MTE1>(BEvent(seed));
				}
				if (loadA) {
					WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
				}
			}
			if constexpr (RESIDENT_A0) {
				for (uint32_t ki = 0U; ki < k; ki += TK) {
					const uint32_t ck = Min(TK, k - ki);
					auto local = a2[(ki / TK) * TM * TK];
					LoadData2DParams ap{};
					ap.repeatTimes = ck / 32U; ap.srcStride = pm / 16U;
					for (uint32_t row = 0U; row < cm; row += 16U) {
						LoadData(local[row * ck], a1[ki * pm + row * 32U], ap);
					}
				}
			}
			uint32_t panel = 0;
			for (uint32_t ni = 0; ni < n; ni += TN) {
				const uint32_t tIdx = ni / TN;
				const uint32_t cn = Min(TN, n - ni), pn = Up(cn, 32);
				auto acc = c[(tile++ % CS) * TM * TN];
				for (uint32_t kg = 0; kg < k; kg += LK) {
					const uint32_t current = panel++;
					const uint32_t group = current % B_STAGES, groupK = Min(LK, k - kg);
					if constexpr (B_STAGES == 3U) {
						const uint32_t future = current + 2U;
						if (future < totalPanels) {
							const uint32_t next = future % B_STAGES;
							const uint32_t fn = MAX_K <= LK ? future * TN : future / groupsK * TN;
							const uint32_t fk = MAX_K <= LK ? 0U : future % groupsK * LK;
							WaitFlag<HardEvent::MTE1_MTE2>(BEvent(next));
							CopyB(b1[next * TN * LK], b, fn, fk,
								Min(TN, n - fn), Min(LK, k - fk), bStride);
							SetFlag<HardEvent::MTE2_MTE1>(BEvent(next));
						}
					} else {
						if (ni == 0 && kg == 0) {
							WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
							CopyB(b1, b, ni, kg, cn, groupK, bStride);
							if (releaseB && mi + TM >= m && n <= TN && k <= LK) {
								CrossCoreSetFlag<2, PIPE_MTE2>(bReleaseFlag);
							}
							SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
						}
						const uint32_t nextK = kg + LK < k ? kg + LK : 0;
						const uint32_t nextN = kg + LK < k ? ni : ni + TN;
						if (nextN < n) {
							const uint32_t next = group ^ 1U;
							const event_t e = static_cast<event_t>(2 + next);
							WaitFlag<HardEvent::MTE1_MTE2>(e);
							CopyB(b1[next * TN * LK], b, nextN, nextK,
								Min(TN, n - nextN), Min(LK, k - nextK), bStride);
							if (releaseB && mi + TM >= m && nextN + TN >= n && nextK + LK >= k) {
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
						auto al = a2[RESIDENT_A0 ? ki / TK * TM * TK : slot * TM * TK];
						auto bl = b2[slot * TN * TK];
						if constexpr (!RESIDENT_A0) {
							LoadData2DParams ap{};
							ap.repeatTimes = ck / 32; ap.srcStride = pm / 16;
							for (uint32_t row = 0; row < cm; row += 16) {
								LoadData(al[row * ck], a1[ki * pm + row * 32], ap);
							}
						}
						auto bg = b1[group * TN * LK];
						if constexpr (TRANS_B) {
							LoadData2DParams bp{};
							bp.repeatTimes = (pn / 16U) * (ck / 32U); bp.srcStride = 1;
							LoadData(bl, bg[innerK * pn], bp);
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
						mp.m = cm; mp.n = pn; mp.k = ck; mp.cmatrixInitVal = ki == 0;
						mp.unitFlag = ki + TK >= k ? 3 : 2;
						Mmad(acc, al, bl, mp);
						if (Up(cm, 16) * pn < 10U * 16U * 16U) { PipeBarrier<PIPE_M>(); }
						SetFlag<HardEvent::M_MTE1>(e);
					}
				}
				if constexpr (STREAM_C) {
					if (freeFlag != 0U && tIdx >= RING) {
						CrossCoreWaitFlag<2, PIPE_FIX>(static_cast<uint16_t>(freeFlag + (tIdx & 1U)));
					}
				}
				FixpipeParamsV220 fp{};
				fp.nSize = pn; fp.mSize = cm; fp.srcStride = Up(cm, 16);
				fp.dstStride = STREAM_C ? cn : outStride; fp.quantPre = QuantMode_t::NoQuant;
				fp.ndNum = 1; fp.unitFlag = 3;
				const uint64_t offset = STREAM_C ?
					(freeFlag != 0U ? static_cast<uint64_t>(tIdx & (RING - 1U)) * TN * m :
						static_cast<uint64_t>(ni) * m) :
					static_cast<uint64_t>(mi) * outStride + ni;
				Fixpipe(out[offset], acc, fp);
				if constexpr (STREAM_C) {
					CrossCoreSetFlag<2, PIPE_FIX>(static_cast<uint16_t>(readyFlag + (tIdx & 1U)));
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
