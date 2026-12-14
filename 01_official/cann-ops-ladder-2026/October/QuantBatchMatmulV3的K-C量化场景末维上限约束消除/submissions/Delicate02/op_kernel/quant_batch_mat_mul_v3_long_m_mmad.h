#ifndef QUANT_BATCH_MAT_MUL_V3_LONG_M_MMAD_H
#define QUANT_BATCH_MAT_MUL_V3_LONG_M_MMAD_H
#include "kernel_operator.h"
namespace NsQuantBatchMatMulV3 {
// Packed transposed operands: stream wide A slices, retain B in L1,
// and independently retire the L1, operand and accumulator stages.
template<bool TRANS_B>
class QuantBatchMatMulV3LongMMmad {
	static constexpr uint32_t TM = 256;
	static constexpr uint32_t TN = TRANS_B ? 64 : 128;
	static constexpr uint32_t TK = 128, MK = 1024;
	static constexpr uint32_t C_SLOTS = TRANS_B ? 2 : 1;
	__aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
	__aicore__ inline void Copy(AscendC::LocalTensor<int8_t> dst,
		AscendC::GlobalTensor<int8_t> src, uint32_t rows, uint32_t cols, uint32_t stride)
	{
		AscendC::Nd2NzParams p{};
		p.ndNum = 1; p.nValue = rows; p.dValue = cols;
		p.srcDValue = stride; p.dstNzC0Stride = rows; p.dstNzNStride = 1;
		AscendC::DataCopy(dst, src, p);
	}
public:
	__aicore__ inline void Compute(AscendC::GlobalTensor<int8_t> a,
		AscendC::GlobalTensor<int8_t> b, AscendC::GlobalTensor<int32_t> out,
		uint32_t m, uint32_t n, uint32_t k, uint32_t aStride, uint32_t bStride,
		uint32_t outStride, bool reuseB = false)
	{
		using namespace AscendC;
		SetMMLayoutTransform(false);
		LocalTensor<int8_t> a1(TPosition::A1, 0, 2 * TM * TK);
		LocalTensor<int8_t> b1(TPosition::B1, 2 * TM * TK, TN * MK);
		LocalTensor<int8_t> a2(TPosition::A2, 0, 2 * TM * TK);
		LocalTensor<int8_t> b2(TPosition::B2, 0, 2 * TN * TK);
		LocalTensor<int32_t> c(TPosition::CO1, 0, C_SLOTS * TM * TN);
		if (!reuseB) {
			Copy(b1, b, TRANS_B ? n : k, TRANS_B ? k : n, bStride);
			SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
			WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
		}
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		Copy(a1, a, Min(TK, k), Min(TM, m), aStride);
		SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
		uint32_t op = 0;
		for (uint32_t mi = 0, tile = 0; mi < m; mi += TM, ++tile) {
			const uint32_t cm = Min(TM, m - mi);
			auto acc = c[(tile % C_SLOTS) * TM * TN];
			for (uint32_t ki = 0; ki < k; ki += TK, ++op) {
				const uint32_t ck = Min(TK, k - ki), slot = op & 1U;
				const uint32_t nextMi = ki + TK < k ? mi : mi + TM;
				const uint32_t nextKi = ki + TK < k ? ki + TK : 0;
				if (nextMi < m) {
					const uint32_t next = slot ^ 1U;
					const event_t e = static_cast<event_t>(2 + next);
					WaitFlag<HardEvent::MTE1_MTE2>(e);
					Copy(a1[next * TM * TK], a[static_cast<uint64_t>(nextKi) * aStride + nextMi],
						Min(TK, k - nextKi), Min(TM, m - nextMi), aStride);
					SetFlag<HardEvent::MTE2_MTE1>(e);
				}
				WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(2 + slot));
				const event_t e = static_cast<event_t>(4 + slot);
				WaitFlag<HardEvent::M_MTE1>(e);
				auto al = a2[slot * TM * TK], bl = b2[slot * TN * TK];
				LoadData2dTransposeParams ap{};
				ap.repeatTimes = ck / 32; ap.srcStride = 1;
				ap.dstGap = 0; ap.dstFracGap = ck / 32 - 1;
				for (uint32_t row = 0; row < cm; row += 32) {
					LoadDataWithTranspose(al[row * ck], a1[slot * TM * TK + row * ck], ap);
				}
				if constexpr (TRANS_B) {
					LoadData2DParams bp{};
					bp.repeatTimes = (ck / 32) * (n / 16); bp.srcStride = 1;
					LoadData(bl, b1[ki * n], bp);
				} else {
					LoadData2dTransposeParams bp{};
					bp.repeatTimes = n / 32; bp.srcStride = k / 32;
					bp.dstGap = 1; bp.dstFracGap = 0;
					for (uint32_t g = 0; g < ck / 32; ++g) {
						LoadDataWithTranspose(bl[g * n * 32], b1[(ki + g * 32) * 32], bp);
					}
				}
				SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(2 + slot));
				SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
				WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
				MmadParams mp{};
				mp.m = cm; mp.n = n; mp.k = ck; mp.cmatrixInitVal = ki == 0;
				mp.unitFlag = ki + TK >= k ? 3 : 2;
				// UnitFlag owns accumulator reuse, including the single-buffer configuration.
				Mmad(acc, al, bl, mp);
				if (cm * n < 10 * 256) { PipeBarrier<PIPE_M>(); }
				SetFlag<HardEvent::M_MTE1>(e);
			}
			FixpipeParamsV220 fp{};
			fp.nSize = n; fp.mSize = cm; fp.srcStride = cm;
			fp.dstStride = outStride; fp.ndNum = 1;
			fp.quantPre = QuantMode_t::NoQuant; fp.unitFlag = 3;
			Fixpipe(out[static_cast<uint64_t>(mi) * outStride], acc, fp);
		}
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
		PipeBarrier<PIPE_FIX>();
	}
};
}
#endif
