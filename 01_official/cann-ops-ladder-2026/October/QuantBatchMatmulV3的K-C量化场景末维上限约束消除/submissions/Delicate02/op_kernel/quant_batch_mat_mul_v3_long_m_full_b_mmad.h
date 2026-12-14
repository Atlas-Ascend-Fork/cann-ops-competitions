#ifndef QUANT_BATCH_MAT_MUL_V3_LONG_M_FULL_B_MMAD_H
#define QUANT_BATCH_MAT_MUL_V3_LONG_M_FULL_B_MMAD_H
#include "kernel_operator.h"

namespace NsQuantBatchMatMulV3 {
// TT with a short B: retain its complete NZ matrix in L0B. Once B has
// left L1, two full-K A stages can each cover two independent M tiles.
class QuantBatchMatMulV3LongMFullBMmad {
	static constexpr uint32_t LM = 512U, TM = 256U, TN = 64U;
	static constexpr uint32_t TK = 128U, MK = 512U;
	static_assert(2U * LM * MK <= 512U * 1024U, "L1 capacity");
	static_assert(2U * TM * TK <= 64U * 1024U, "L0A capacity");
	static_assert(TN * MK <= 64U * 1024U, "L0B capacity");
	static_assert(2U * TM * TN * sizeof(int32_t) <= 128U * 1024U, "L0C capacity");

	__aicore__ inline uint32_t Min(uint32_t x, uint32_t y) { return x < y ? x : y; }

	__aicore__ inline void CopyA(AscendC::LocalTensor<int8_t> dst,
		AscendC::GlobalTensor<int8_t> src, uint32_t m, uint32_t k, uint32_t pitch)
	{
		AscendC::Nd2NzParams p{};
		p.ndNum = 1U; p.nValue = k; p.dValue = m;
		p.srcDValue = pitch; p.dstNzC0Stride = k; p.dstNzNStride = 1U;
		AscendC::DataCopy(dst, src, p);
	}

public:
	__aicore__ inline void PreloadB(AscendC::GlobalTensor<int8_t> b,
		uint32_t n, uint32_t k, uint32_t bStride)
	{
		using namespace AscendC;
		SetMMLayoutTransform(false);
		LocalTensor<int8_t> b1(TPosition::B1, 0U, TN * MK);
		LocalTensor<int8_t> b0(TPosition::B2, 0U, TN * MK);
		Nd2NzParams p{};
		p.ndNum = 1U; p.nValue = n; p.dValue = k;
		p.srcDValue = bStride; p.dstNzC0Stride = n; p.dstNzNStride = 1U;
		DataCopy(b1, b, p);
		SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
		WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
		LoadData2DParams lp{};
		lp.repeatTimes = k / 32U * n / 16U; lp.srcStride = 1U;
		LoadData(b0, b1, lp);
		// B1 aliases A1. Retire the reader before the caller can fill A1.
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
	}

	__aicore__ inline void Compute(AscendC::GlobalTensor<int8_t> a,
		AscendC::GlobalTensor<int8_t> b, AscendC::GlobalTensor<int32_t> out,
		uint32_t m, uint32_t n, uint32_t k, uint32_t aStride, uint32_t bStride,
		uint32_t outStride, bool reuseB = false, bool deferFixDrain = false)
	{
		using namespace AscendC;
		if (!reuseB) {
			PreloadB(b, n, k, bStride);
		} else {
			SetMMLayoutTransform(false);
		}
		LocalTensor<int8_t> a1(TPosition::A1, 0U, 2U * LM * MK);
		LocalTensor<int8_t> a0(TPosition::A2, 0U, 2U * TM * TK);
		LocalTensor<int8_t> b0(TPosition::B2, 0U, TN * MK);
		LocalTensor<int32_t> c0(TPosition::CO1, 0U, 2U * TM * TN);
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		CopyA(a1, a, Min(LM, m), k, aStride);
		SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
		uint32_t operation = 0U, tile = 0U;
		for (uint32_t first = 0U, group = 0U; first < m; first += LM, ++group) {
			const uint32_t slot = group & 1U, groupM = Min(LM, m - first);
			const event_t ready = static_cast<event_t>(2U + slot);
			if (first + LM < m) {
				const uint32_t next = slot ^ 1U;
				const event_t nextReady = static_cast<event_t>(2U + next);
				WaitFlag<HardEvent::MTE1_MTE2>(nextReady);
				CopyA(a1[next * LM * MK], a[first + LM], Min(LM, m - first - LM), k, aStride);
				SetFlag<HardEvent::MTE2_MTE1>(nextReady);
			}
			WaitFlag<HardEvent::MTE2_MTE1>(ready);
			for (uint32_t mi = 0U; mi < groupM; mi += TM, ++tile) {
				const uint32_t cm = Min(TM, groupM - mi);
				auto acc = c0[(tile & 1U) * TM * TN];
				for (uint32_t ki = 0U; ki < k; ki += TK, ++operation) {
					const uint32_t ck = Min(TK, k - ki), operand = operation & 1U;
					const event_t consumed = static_cast<event_t>(4U + operand);
					WaitFlag<HardEvent::M_MTE1>(consumed);
					auto al = a0[operand * TM * TK];
					LoadData2dTransposeParams ap{};
					const uint32_t kFractals = ck / 32U;
					const uint32_t a1Offset = slot * LM * MK + mi * k + ki * 32U;
					ap.dstFracGap = kFractals - 1U;
					if (cm > ck) {
						// Advance one M fractal in each repeat. Issue one load per K fractal.
						ap.repeatTimes = cm / 32U;
						ap.srcStride = k / 32U;
						ap.dstGap = 2U * kFractals - 1U;
						for (uint32_t innerK = 0U; innerK < ck; innerK += 32U) {
							LoadDataWithTranspose(al[innerK * 16U],
								a1[a1Offset + innerK * 32U], ap);
						}
					} else {
						ap.repeatTimes = kFractals;
						ap.srcStride = 1U;
						ap.dstGap = 0U;
						for (uint32_t row = 0U; row < cm; row += 32U) {
							LoadDataWithTranspose(al[row * ck], a1[a1Offset + row * k], ap);
						}
					}
					if (mi + TM >= groupM && ki + TK >= k) {
						SetFlag<HardEvent::MTE1_MTE2>(ready);
					}
					SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
					WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
					MmadParams mp{};
					mp.m = cm; mp.n = n; mp.k = ck;
					mp.cmatrixInitVal = ki == 0U; mp.unitFlag = ki + TK >= k ? 3U : 2U;
					Mmad(acc, al, b0[ki * n], mp);
					if (cm * n < 10U * 256U) { PipeBarrier<PIPE_M>(); }
					SetFlag<HardEvent::M_MTE1>(consumed);
				}
				FixpipeParamsV220 fp{};
				fp.mSize = cm; fp.nSize = n; fp.srcStride = cm; fp.dstStride = outStride;
				fp.ndNum = 1U; fp.quantPre = QuantMode_t::NoQuant; fp.unitFlag = 3U;
				Fixpipe(out[static_cast<uint64_t>(first + mi) * outStride], acc, fp);
			}
		}
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
		// The streamed caller publishes readiness on PIPE_FIX. An even
		// number of M tiles preserves the L0C slot sequence across calls.
		if (!deferFixDrain || m % (2U * TM) != 0U) {
			PipeBarrier<PIPE_FIX>();
		}
	}
};
}
#endif
