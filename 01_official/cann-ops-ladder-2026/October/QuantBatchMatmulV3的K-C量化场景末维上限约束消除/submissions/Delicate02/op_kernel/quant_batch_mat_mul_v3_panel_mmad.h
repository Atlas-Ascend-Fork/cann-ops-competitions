#ifndef QUANT_BATCH_MAT_MUL_V3_PANEL_MMAD_H
#define QUANT_BATCH_MAT_MUL_V3_PANEL_MMAD_H
#include "kernel_operator.h"

namespace NsQuantBatchMatMulV3 {
// Inactive diagnostic prototype (P8); not included by the production entry.
// Failed device accuracy with an L0B conflict. Do not enable without fixing it.
// See .workflow/reports/quantbatchmatmulv3/qbmmv3_panel_p1b_20260926/experiment.md.
// FF, one 16-row fragment, K aligned to 32 and no larger than 256.
// L1: resident A plus one 192-KiB B panel. L0B: one 64-KiB slice.
// L0C: one 48-KiB panel. Serialized control for the wider transfer geometry.
class QuantBatchMatMulV3PanelMmad {
	static constexpr uint32_t PN = 768, LN = 256, LK = 256, MAX_K = 256;
	__aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
	__aicore__ inline void LoadB(AscendC::LocalTensor<int8_t> dst,
		AscendC::GlobalTensor<int8_t> src, uint32_t n, uint32_t k,
		uint32_t stride, event_t ev)
	{
		using namespace AscendC;
		Nd2NzParams p{};
		p.ndNum = 1; p.nValue = k; p.dValue = n;
		p.srcDValue = stride; p.dstNzC0Stride = k; p.dstNzNStride = 1;
		DataCopy(dst, src, p);
		SetFlag<HardEvent::MTE2_MTE1>(ev);
	}
public:
	__aicore__ inline void Compute(AscendC::GlobalTensor<int8_t> a,
		AscendC::GlobalTensor<int8_t> b, AscendC::GlobalTensor<int32_t> out,
		uint32_t n, uint32_t k, uint32_t bStride, uint32_t outStride)
	{
		using namespace AscendC;
		LocalTensor<int8_t> a1(TPosition::A1, 0, 32 * MAX_K);
		LocalTensor<int8_t> b1(TPosition::B1, 32 * MAX_K, PN * MAX_K);
		LocalTensor<int8_t> a2(TPosition::A2, 0, 16 * MAX_K);
		LocalTensor<int8_t> b2(TPosition::B2, 0, LN * LK);
		LocalTensor<int32_t> c(TPosition::CO1, 0, 16 * PN);
		Nd2NzParams ap{};
		ap.ndNum = 1; ap.nValue = 16; ap.dValue = k;
		ap.srcDValue = k; ap.dstNzC0Stride = 32; ap.dstNzNStride = 1;
		DataCopy(a1, a, ap);
		SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
		WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
		LoadData2DParams al{};
		al.repeatTimes = k / 32; al.srcStride = 2;
		LoadData(a2, a1, al);
		for (uint32_t no = 0; no < n; no += PN) {
			const uint32_t width = Min(PN, n - no);
			LoadB(b1, b[no], width, k, bStride, EVENT_ID0);
			WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
			for (uint32_t ni = 0; ni < width; ni += LN) {
				// Keep L0B geometry invariant, including the final N slice.
				// L1/L0C reserve full panels; Fixpipe discards padded columns.
				const uint32_t paddedN = LN;
				for (uint32_t ki = 0; ki < k; ki += LK) {
					const uint32_t ck = Min(LK, k - ki);
					LoadData2dTransposeParams bp{};
					bp.repeatTimes = paddedN / 32; bp.srcStride = k / 32;
					bp.dstGap = 1; bp.dstFracGap = 0;
					for (uint32_t g = 0; g < ck / 32; ++g) {
						LoadDataWithTranspose(b2[g * paddedN * 32],
							b1[ni * k + (ki + g * 32) * 32], bp);
					}
					SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
					WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
					SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
					WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
					MmadParams mp{};
					mp.m = 16; mp.n = paddedN; mp.k = ck; mp.cmatrixInitVal = ki == 0;
					Mmad(c[ni * 16], a2[ki * 16], b2, mp);
					if (paddedN < 160) { PipeBarrier<PIPE_M>(); }
					SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
					WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
				}
			}
			SetFlag<HardEvent::M_FIX>(EVENT_ID0);
			WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
			FixpipeParamsV220 fp{};
			fp.nSize = width; fp.mSize = 16; fp.srcStride = 16;
			fp.dstStride = outStride; fp.quantPre = QuantMode_t::NoQuant; fp.ndNum = 1;
			Fixpipe(out[no], c, fp);
			SetFlag<HardEvent::FIX_M>(EVENT_ID0);
			WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
		}
	}
};
}
#endif
