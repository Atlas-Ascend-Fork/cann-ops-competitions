#ifndef QUANT_BATCH_MAT_MUL_V3_SHORT_K_PIPE_H
#define QUANT_BATCH_MAT_MUL_V3_SHORT_K_PIPE_H

#include "kernel_operator.h"

namespace NsQuantBatchMatMulV3 {

// A single M fractal remains in L0A. Wide B panels are split along K so
// independent L1 and L0B banks can overlap without narrowing GM transfers.
template <uint32_t STATIC_K = 0U, bool CONTIG_C = true>
class QuantBatchMatMulV3ShortKPipe {
	static constexpr uint32_t M = 16U, N = 256U, K = 128U;
	static constexpr uint32_t NT = 7U, GROUP = N * NT, A_BYTES = 32U * 256U;
	static constexpr uint32_t L1_BYTES = GROUP * K, B0_BYTES = N * K;
	static constexpr uint32_t C_ELEMS = M * N;
	static_assert(A_BYTES + 2U * L1_BYTES <= 512U * 1024U, "L1 capacity");
	static_assert(2U * B0_BYTES <= 64U * 1024U, "L0B capacity");
	static_assert(NT * C_ELEMS * sizeof(int32_t) <= 128U * 1024U, "L0C capacity");
	static_assert(STATIC_K == 0U || STATIC_K == 256U, "Full static operand");
	__aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
	__aicore__ inline uint32_t Up(uint32_t a, uint32_t b) { return (a + b - 1U) / b * b; }
	__aicore__ inline void CopyNd(AscendC::LocalTensor<int8_t> dst,
		AscendC::GlobalTensor<int8_t> src, uint32_t rows, uint32_t cols,
		uint32_t stride, uint32_t paddedRows)
	{
		using namespace AscendC;
		Nd2NzParams p{};
		p.ndNum = 1U;
		p.nValue = rows;
		p.dValue = cols;
		p.srcDValue = stride;
		p.dstNzC0Stride = paddedRows;
		p.dstNzNStride = 1U;
		if (stride <= 65535U) {
			DataCopy(dst, src, p);
		} else {
			// The wrapper accepts even pitches with a representable half pitch.
			GlobalTensor<half> bytes;
			bytes.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(
				const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
			p.dValue = cols / 2U;
			p.srcDValue = stride / 2U;
			DataCopy(dst.template ReinterpretCast<half>(), bytes, p);
		}
	}

public:
	__aicore__ inline void Compute(AscendC::GlobalTensor<int8_t> a,
		AscendC::GlobalTensor<int8_t> b, AscendC::GlobalTensor<int32_t> out,
		uint32_t n, uint32_t runtimeK, uint32_t bStride, uint16_t ready,
		uint32_t outStride = N)
	{
		using namespace AscendC;
		const uint32_t k = STATIC_K == 0U ? runtimeK : STATIC_K;
		const uint32_t parts = (k + K - 1U) / K;
		const uint32_t groups = (n + GROUP - 1U) / GROUP;
		LocalTensor<int8_t> a1(TPosition::A1, 0U, A_BYTES);
		LocalTensor<int8_t> b1(TPosition::B1, A_BYTES, 2U * L1_BYTES);
		LocalTensor<int8_t> a0(TPosition::A2, 0U, A_BYTES);
		LocalTensor<int8_t> b0(TPosition::B2, 0U, 2U * B0_BYTES);
		LocalTensor<int32_t> c0(TPosition::CO1, 0U, NT * C_ELEMS);
		SetMMLayoutTransform(true);
		CopyNd(a1, a, M, k, k, 32U);
		SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
		WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
		LoadData2DParams ap{};
		ap.repeatTimes = k / 32U;
		ap.srcStride = 2U;
		LoadData(a0, a1, ap);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
		uint32_t operation = 0U;
		for (uint32_t package = 0U; package < groups * parts; ++package) {
			const uint32_t group = package / parts, part = package % parts;
			const uint32_t firstN = group * GROUP, firstK = part * K;
			const uint32_t ck = Min(K, k - firstK), pk = Up(ck, 32U);
			const uint32_t bank = package & 1U;
			const event_t l1Event = static_cast<event_t>(2U + bank);
			if (package == 0U) {
				WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
				CopyNd(b1, b, ck, Min(GROUP, n), bStride, pk);
				SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
			}
			if (package + 1U < groups * parts) {
				const uint32_t nextPackage = package + 1U;
				const uint32_t nextGroup = nextPackage / parts;
				const uint32_t nextK = (nextPackage % parts) * K;
				const uint32_t nextN = nextGroup * GROUP;
				const uint32_t nextCk = Min(K, k - nextK);
				const uint32_t nextBank = bank ^ 1U;
				const event_t nextEvent = static_cast<event_t>(2U + nextBank);
				WaitFlag<HardEvent::MTE1_MTE2>(nextEvent);
				CopyNd(b1[nextBank * L1_BYTES],
					b[static_cast<uint64_t>(nextK) * bStride + nextN],
					nextCk, Min(GROUP, n - nextN), bStride, Up(nextCk, 32U));
				SetFlag<HardEvent::MTE2_MTE1>(nextEvent);
			}
			WaitFlag<HardEvent::MTE2_MTE1>(l1Event);
			const uint32_t tiles = (Min(GROUP, n - firstN) + N - 1U) / N;
			for (uint32_t tile = 0U; tile < tiles; ++tile) {
				const uint32_t col = firstN + tile * N;
				const uint32_t cn = Min(N, n - col), pn = Up(cn, 32U);
				const uint32_t bSlot = operation++ & 1U;
				const event_t bEvent = static_cast<event_t>(4U + bSlot);
				auto bs = b1[bank * L1_BYTES + tile * N * pk];
				auto bd = b0[bSlot * B0_BYTES];
				auto c = c0[tile * C_ELEMS];
				WaitFlag<HardEvent::M_MTE1>(bEvent);
				LoadData2dTransposeParams bp{};
				bp.repeatTimes = pn / 32U;
				bp.srcStride = pk / 32U;
				bp.dstGap = 1U;
				bp.dstFracGap = 0U;
				if constexpr (STATIC_K == 256U) {
					#pragma unroll
					for (uint32_t fractal = 0U; fractal < K / 32U; ++fractal) {
						LoadDataWithTranspose(bd[fractal * pn * 32U], bs[fractal * 1024U], bp);
					}
				} else {
					for (uint32_t fractal = 0U; fractal < pk / 32U; ++fractal) {
						LoadDataWithTranspose(bd[fractal * pn * 32U], bs[fractal * 1024U], bp);
					}
				}
				if (tile + 1U == tiles) { SetFlag<HardEvent::MTE1_MTE2>(l1Event); }
				SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
				WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
				MmadParams mp{};
				mp.m = M;
				mp.n = pn;
				mp.k = ck;
				mp.cmatrixInitVal = part == 0U;
				mp.unitFlag = part + 1U == parts ? 0b11 : 0b10;
				Mmad(c, a0[firstK * M], bd, mp);
				if (M * pn < 10U * 16U * 16U) { PipeBarrier<PIPE_M>(); }
				SetFlag<HardEvent::M_MTE1>(bEvent);
				if (part + 1U == parts) {
					FixpipeParamsV220 fp{};
					fp.nSize = pn;
					fp.mSize = M;
					fp.srcStride = M;
					fp.dstStride = CONTIG_C ? N : outStride;
					fp.quantPre = QuantMode_t::NoQuant;
					fp.ndNum = 1U;
					fp.unitFlag = 0b11;
					const uint64_t outOffset = CONTIG_C ? static_cast<uint64_t>(col) * M : col;
					Fixpipe(out[outOffset], c, fp);
					CrossCoreSetFlag<2, PIPE_FIX>(static_cast<uint16_t>(ready + (col / N & 1U)));
				}
			}
		}
		PipeBarrier<PIPE_FIX>();
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
	}
};
}
#endif
