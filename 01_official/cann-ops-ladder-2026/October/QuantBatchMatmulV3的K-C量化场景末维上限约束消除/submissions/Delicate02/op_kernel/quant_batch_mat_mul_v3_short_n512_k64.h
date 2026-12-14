#ifndef QUANT_BATCH_MAT_MUL_V3_SHORT_N512_K64_H
#define QUANT_BATCH_MAT_MUL_V3_SHORT_N512_K64_H

#include "kernel_operator.h"

namespace NsQuantBatchMatMulV3 {

// A remains in L0A.
// - ComputeSweeps: 4x128 KiB L1 (GROUP=2048, K=64) with 512B-aligned 2048-col
//   interleaved sweeps + 512B-aligned tail group.
// - ComputeG2048K128: 2x256 KiB L1 (GROUP=2048, K=128) with A1 aliased at slot 1
//   (4 DMAs per 3584 columns, 512B-aligned).
// - Compute: general 4x128 KiB (GROUP=2048, K=64) contiguous engine.
template <uint32_t STATIC_K = 0U>
class QuantBatchMatMulV3ShortN512K64 {
	static constexpr uint32_t M = 16U, N = 512U, K = 64U;
	static constexpr uint32_t NT = 4U, GROUP = N * NT, STAGES = 4U;
	static constexpr uint32_t A_BYTES = 32U * 256U;
	static constexpr uint32_t L1_BYTES = GROUP * K, B0_BYTES = N * K;
	static constexpr uint32_t K128 = 128U, SLOT128_BYTES = GROUP * K128;
	static constexpr uint32_t C_ELEMS = M * N;
	static_assert(STAGES * L1_BYTES == 512U * 1024U, "L1 capacity");
	static_assert(2U * SLOT128_BYTES == 512U * 1024U, "2x256KiB L1 capacity");
	static_assert(2U * B0_BYTES == 64U * 1024U, "L0B capacity");
	static_assert(NT * C_ELEMS * sizeof(int32_t) == 128U * 1024U, "L0C capacity");
	static_assert(STATIC_K == 0U || STATIC_K == 256U, "Full static operand");
	__aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
	__aicore__ inline uint32_t Up(uint32_t a, uint32_t b) { return (a + b - 1U) / b * b; }
	template <bool USE_FLOAT = true, bool BYPASS_L2 = false>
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
			if constexpr (BYPASS_L2) {
				GlobalTensor<int8_t> view;
				view.SetGlobalBuffer(const_cast<__gm__ int8_t*>(src.GetPhyAddr()));
				view.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
				DataCopy(dst, view, p);
			} else {
				DataCopy(dst, src, p);
			}
		} else if (USE_FLOAT && stride % 4U == 0U && cols % 4U == 0U && stride / 4U <= 65535U) {
			GlobalTensor<float> bytes;
			bytes.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(
				const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
			if constexpr (BYPASS_L2) {
				bytes.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
			}
			p.dValue = cols / 4U;
			p.srcDValue = stride / 4U;
			DataCopy(dst.template ReinterpretCast<float>(), bytes, p);
		} else {
			GlobalTensor<half> bytes;
			bytes.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(
				const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
			if constexpr (BYPASS_L2) {
				bytes.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
			}
			p.dValue = cols / 2U;
			p.srcDValue = stride / 2U;
			DataCopy(dst.template ReinterpretCast<half>(), bytes, p);
		}
	}
	__aicore__ inline void Enqueue(AscendC::LocalTensor<int8_t> b1,
		AscendC::GlobalTensor<int8_t> b, uint32_t package, uint32_t parts,
		uint32_t n, uint32_t k, uint32_t bStride)
	{
		using namespace AscendC;
		const uint32_t slot = package & (STAGES - 1U);
		const event_t event = static_cast<event_t>(slot);
		const uint32_t firstN = package / parts * GROUP;
		const uint32_t firstK = package % parts * K;
		const uint32_t ck = Min(K, k - firstK);
		WaitFlag<HardEvent::MTE1_MTE2>(event);
		CopyNd(b1[slot * L1_BYTES], b[static_cast<uint64_t>(firstK) * bStride + firstN],
			ck, Min(GROUP, n - firstN), bStride, Up(ck, 32U));
		SetFlag<HardEvent::MTE2_MTE1>(event);
	}

public:

	template <bool USE_FLOAT = false, bool BYPASS_B_L2 = false, bool K_STAGGER = true>
	__aicore__ inline void ComputeSweeps4SlotG2048K64(AscendC::GlobalTensor<int8_t> a,
		AscendC::GlobalTensor<int8_t> b, AscendC::GlobalTensor<int32_t> out,
		uint32_t core, uint32_t workers, uint32_t fullSweeps,
		uint32_t tailStart, uint32_t tailN, uint32_t bStride, uint16_t ready,
		bool sweepMode = true, uint32_t firstN = 0U, uint32_t blockN = 0U)
	{
		using namespace AscendC;
		static_assert(STATIC_K == 256U, "4SlotG2048K64 requires K=256");
		const uint32_t numGroups = sweepMode ?
			(fullSweeps + (tailN > 0U ? 1U : 0U)) :
			((blockN + GROUP - 1U) / GROUP);
		if (numGroups == 0U) { return; }
		const uint32_t packages = numGroups * 4U;
		LocalTensor<int8_t> b1(TPosition::B1, 0U, STAGES * L1_BYTES);
		LocalTensor<int8_t> a1(TPosition::A1, (STAGES - 1U) * L1_BYTES, A_BYTES);
		LocalTensor<int8_t> a0(TPosition::A2, 0U, A_BYTES);
		LocalTensor<int8_t> b0(TPosition::B2, 0U, 2U * B0_BYTES);
		LocalTensor<int32_t> c0(TPosition::CO1, 0U, NT * C_ELEMS);
		SetMMLayoutTransform(true);
		CopyNd<true, false>(a1, a, M, 256U, 256U, 32U);
		SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
		#pragma unroll
		for (uint32_t s = 0U; s < 3U; ++s) {
			SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(s));
		}

		const uint32_t seeds = Min(3U, packages);
		for (uint32_t s = 0U; s < seeds; ++s) {
			const uint32_t sg = s >> 2U, spart = s & 3U;
			const uint32_t skp = K_STAGGER ? ((spart + core) & 3U) : spart;
			const uint32_t sStart = sweepMode ?
				(sg < fullSweeps ? (sg * workers + core) * GROUP : tailStart) :
				(firstN + sg * GROUP);
			const uint32_t sN = sweepMode ?
				(sg < fullSweeps ? GROUP : tailN) :
				Min(GROUP, blockN - sg * GROUP);
			WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(s));
			CopyNd<USE_FLOAT, BYPASS_B_L2>(b1[s * L1_BYTES],
				b[static_cast<uint64_t>(skp * K) * bStride + sStart], K, sN, bStride, K);
			SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(s));
		}
		WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
		LoadData2DParams ap{};
		ap.repeatTimes = 8U;
		ap.srcStride = 2U;
		LoadData(a0, a1, ap);
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID5);

		uint32_t operation = 0U, panelIdx = 0U;
		for (uint32_t pkg = 0U; pkg < packages; ++pkg) {
			const uint32_t g = pkg >> 2U, part = pkg & 3U;
			const uint32_t kp = K_STAGGER ? ((part + core) & 3U) : part;
			const uint32_t gN = sweepMode ?
				(g < fullSweeps ? GROUP : tailN) :
				Min(GROUP, blockN - g * GROUP);
			const uint32_t slot = pkg & 3U;
			const event_t l1Event = static_cast<event_t>(slot);
			if (pkg + 3U < packages) {
				const uint32_t np = pkg + 3U;
				const uint32_t ng = np >> 2U, npart = np & 3U;
				const uint32_t nkp = K_STAGGER ? ((npart + core) & 3U) : npart;
				const uint32_t nStart = sweepMode ?
					(ng < fullSweeps ? (ng * workers + core) * GROUP : tailStart) :
					(firstN + ng * GROUP);
				const uint32_t nN = sweepMode ?
					(ng < fullSweeps ? GROUP : tailN) :
					Min(GROUP, blockN - ng * GROUP);
				const uint32_t nextSlot = np & 3U;
				const event_t nextEv = static_cast<event_t>(nextSlot);
				WaitFlag<HardEvent::MTE1_MTE2>(nextEv);
				CopyNd<USE_FLOAT, BYPASS_B_L2>(b1[nextSlot * L1_BYTES],
					b[static_cast<uint64_t>(nkp * K) * bStride + nStart], K, nN, bStride, K);
				SetFlag<HardEvent::MTE2_MTE1>(nextEv);
			}
			WaitFlag<HardEvent::MTE2_MTE1>(l1Event);
			const uint32_t tiles = (gN + N - 1U) / N;
			for (uint32_t tile = 0U; tile < tiles; ++tile) {
				const uint32_t localCol = tile * N;
				const uint32_t cn = Min(N, gN - localCol), pn = Up(cn, 32U);
				const uint32_t bSlot = operation++ & 1U;
				const event_t bEvent = static_cast<event_t>(4U + bSlot);
				auto bs = b1[slot * L1_BYTES + localCol * K];
				auto bd = b0[bSlot * B0_BYTES];
				auto c = c0[tile * C_ELEMS];
				WaitFlag<HardEvent::M_MTE1>(bEvent);
				LoadData2dTransposeParams bp{};
				bp.repeatTimes = pn / 32U;
				bp.srcStride = K / 32U;
				bp.dstGap = 1U;
				bp.dstFracGap = 0U;
				#pragma unroll
				for (uint32_t fractal = 0U; fractal < K / 32U; ++fractal) {
					LoadDataWithTranspose(bd[fractal * pn * 32U], bs[fractal * 1024U], bp);
				}
				if (tile + 1U == tiles) {
					SetFlag<HardEvent::MTE1_MTE2>(l1Event);
				}
				SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
				WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
				MmadParams mp{};
				mp.m = M; mp.n = pn; mp.k = K;
				mp.cmatrixInitVal = (part == 0U);
				mp.unitFlag = (part == 3U) ? 0b11 : 0b10;
				Mmad(c, a0[kp * K * M], bd, mp);
				if (M * pn < 10U * 16U * 16U) { PipeBarrier<PIPE_M>(); }
				SetFlag<HardEvent::M_MTE1>(bEvent);
				if (part == 3U) {
					FixpipeParamsV220 fp{};
					fp.nSize = pn; fp.mSize = M; fp.srcStride = M; fp.dstStride = N;
					fp.quantPre = QuantMode_t::NoQuant; fp.ndNum = 1U; fp.unitFlag = 0b11;
					Fixpipe(out[static_cast<uint64_t>(panelIdx) * C_ELEMS], c, fp);
					CrossCoreSetFlag<2, PIPE_FIX>(static_cast<uint16_t>(ready + (panelIdx & 1U)));
					++panelIdx;
				}
			}
		}
		PipeBarrier<PIPE_FIX>();
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
		#pragma unroll
		for (uint32_t slot = 0U; slot < STAGES; ++slot) {
			WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(slot));
		}
	}

	template <bool USE_FLOAT = true, bool BYPASS_B_L2 = false>
	__aicore__ inline void ComputeSweepsG2048K128(AscendC::GlobalTensor<int8_t> a,
		AscendC::GlobalTensor<int8_t> b, AscendC::GlobalTensor<int32_t> out,
		uint32_t core, uint32_t workers, uint32_t fullSweeps,
		uint32_t tailStart, uint32_t tailN, uint32_t bStride, uint16_t ready)
	{
		using namespace AscendC;
		static_assert(STATIC_K == 256U, "SweepsG2048K128 requires K=256");
		const uint32_t numGroups = fullSweeps + (tailN > 0U ? 1U : 0U);
		if (numGroups == 0U) { return; }
		const uint32_t packages = numGroups * 2U;
		LocalTensor<int8_t> b1(TPosition::B1, 0U, 2U * SLOT128_BYTES);
		LocalTensor<int8_t> a1(TPosition::A1, SLOT128_BYTES, A_BYTES);
		LocalTensor<int8_t> a0(TPosition::A2, 0U, A_BYTES);
		LocalTensor<int8_t> b0(TPosition::B2, 0U, 2U * B0_BYTES);
		LocalTensor<int32_t> c0(TPosition::CO1, 0U, NT * C_ELEMS);
		SetMMLayoutTransform(true);
		CopyNd<true, false>(a1, a, M, 256U, 256U, 32U);
		SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
		{
			const uint32_t gStart0 = fullSweeps > 0U ? core * GROUP : tailStart;
			const uint32_t gN0 = fullSweeps > 0U ? GROUP : tailN;
			const uint32_t kp0 = core & 1U;
			CopyNd<USE_FLOAT, BYPASS_B_L2>(b1,
				b[static_cast<uint64_t>(kp0 * K128) * bStride + gStart0], K128, gN0, bStride, K128);
			SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
		}
		WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
		LoadData2DParams ap{};
		ap.repeatTimes = 8U;
		ap.srcStride = 2U;
		LoadData(a0, a1, ap);
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
		uint32_t operation = 0U, panelIdx = 0U;
		for (uint32_t pkg = 0U; pkg < packages; ++pkg) {
			const uint32_t g = pkg >> 1U, part = pkg & 1U;
			const uint32_t gN = g < fullSweeps ? GROUP : tailN;
			const uint32_t slot = pkg & 1U;
			const event_t l1Event = static_cast<event_t>(slot);
			if (pkg + 1U < packages) {
				const uint32_t np = pkg + 1U;
				const uint32_t ng = np >> 1U, npart = np & 1U;
				const uint32_t nStart = ng < fullSweeps ? (ng * workers + core) * GROUP : tailStart;
				const uint32_t nN = ng < fullSweeps ? GROUP : tailN;
				const uint32_t nextSlot = slot ^ 1U;
				const event_t nextEv = static_cast<event_t>(nextSlot);
				WaitFlag<HardEvent::MTE1_MTE2>(nextEv);
				const uint32_t knp = (npart + core) & 1U;
				CopyNd<USE_FLOAT, BYPASS_B_L2>(b1[nextSlot * SLOT128_BYTES],
					b[static_cast<uint64_t>(knp * K128) * bStride + nStart],
					K128, nN, bStride, K128);
				SetFlag<HardEvent::MTE2_MTE1>(nextEv);
			}
			WaitFlag<HardEvent::MTE2_MTE1>(l1Event);
			const uint32_t tiles = (gN + N - 1U) / N;
			for (uint32_t tile = 0U; tile < tiles; ++tile) {
				const uint32_t localCol = tile * N;
				const uint32_t cn = Min(N, gN - localCol), pn = Up(cn, 32U);
				auto bs = b1[slot * SLOT128_BYTES + localCol * K128];
				auto c = c0[tile * C_ELEMS];
				for (uint32_t inner = 0U; inner < K128; inner += K) {
					const uint32_t bSlot = operation++ & 1U;
					const event_t bEvent = static_cast<event_t>(4U + bSlot);
					auto bd = b0[bSlot * B0_BYTES];
					WaitFlag<HardEvent::M_MTE1>(bEvent);
					LoadData2dTransposeParams bp{};
					bp.repeatTimes = pn / 32U;
					bp.srcStride = K128 / 32U;
					bp.dstGap = 1U;
					bp.dstFracGap = 0U;
					#pragma unroll
					for (uint32_t fractal = 0U; fractal < K / 32U; ++fractal) {
						LoadDataWithTranspose(bd[fractal * pn * 32U],
							bs[(inner / 32U + fractal) * 1024U], bp);
					}
					if (tile + 1U == tiles && inner + K >= K128) {
						SetFlag<HardEvent::MTE1_MTE2>(l1Event);
					}
					SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
					WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
					MmadParams mp{};
					mp.m = M; mp.n = pn; mp.k = K;
					mp.cmatrixInitVal = (part == 0U && inner == 0U);
					mp.unitFlag = (part == 1U && inner + K >= K128) ? 0b11 : 0b10;
					Mmad(c, a0[(((part + core) & 1U) * K128 + inner) * M], bd, mp);
					if (M * pn < 10U * 16U * 16U) { PipeBarrier<PIPE_M>(); }
					SetFlag<HardEvent::M_MTE1>(bEvent);
				}
				if (part == 1U) {
					FixpipeParamsV220 fp{};
					fp.nSize = pn; fp.mSize = M; fp.srcStride = M; fp.dstStride = N;
					fp.quantPre = QuantMode_t::NoQuant; fp.ndNum = 1U; fp.unitFlag = 0b11;
					Fixpipe(out[static_cast<uint64_t>(panelIdx) * C_ELEMS], c, fp);
					CrossCoreSetFlag<2, PIPE_FIX>(static_cast<uint16_t>(ready + (panelIdx & 1U)));
					++panelIdx;
				}
			}
		}
		PipeBarrier<PIPE_FIX>();
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
	}

	__aicore__ inline void Compute(AscendC::GlobalTensor<int8_t> a,
		AscendC::GlobalTensor<int8_t> b, AscendC::GlobalTensor<int32_t> out,
		uint32_t n, uint32_t runtimeK, uint32_t bStride, uint16_t ready)
	{
		using namespace AscendC;
		const uint32_t k = STATIC_K == 0U ? runtimeK : STATIC_K;
		const uint32_t parts = (k + K - 1U) / K;
		const uint32_t packages = (n + GROUP - 1U) / GROUP * parts;
		LocalTensor<int8_t> a1(TPosition::A1, (STAGES - 1U) * L1_BYTES, A_BYTES);
		LocalTensor<int8_t> b1(TPosition::B1, 0U, STAGES * L1_BYTES);
		LocalTensor<int8_t> a0(TPosition::A2, 0U, A_BYTES);
		LocalTensor<int8_t> b0(TPosition::B2, 0U, 2U * B0_BYTES);
		LocalTensor<int32_t> c0(TPosition::CO1, 0U, NT * C_ELEMS);
		SetMMLayoutTransform(true);
		CopyNd(a1, a, M, k, k, 32U);
		SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
		#pragma unroll
		for (uint32_t slot = 0U; slot < STAGES - 1U; ++slot) {
			SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(slot));
		}
		for (uint32_t seed = 0U; seed < Min(STAGES - 1U, packages); ++seed) {
			Enqueue(b1, b, seed, parts, n, k, bStride);
		}
		WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
		LoadData2DParams ap{};
		ap.repeatTimes = k / 32U;
		ap.srcStride = 2U;
		LoadData(a0, a1, ap);
		SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(STAGES - 1U));
		uint32_t operation = 0U;
		for (uint32_t package = 0U; package < packages; ++package) {
			const uint32_t group = package / parts, part = package % parts;
			const uint32_t firstN = group * GROUP, firstK = part * K;
			const uint32_t ck = Min(K, k - firstK), pk = Up(ck, 32U);
			const uint32_t slot = package & (STAGES - 1U);
			const event_t l1Event = static_cast<event_t>(slot);
			if (package + STAGES - 1U < packages) {
				Enqueue(b1, b, package + STAGES - 1U, parts, n, k, bStride);
			}
			WaitFlag<HardEvent::MTE2_MTE1>(l1Event);
			const uint32_t tiles = (Min(GROUP, n - firstN) + N - 1U) / N;
			for (uint32_t tile = 0U; tile < tiles; ++tile) {
				const uint32_t col = firstN + tile * N;
				const uint32_t cn = Min(N, n - col), pn = Up(cn, 32U);
				const uint32_t bSlot = operation++ & 1U;
				const event_t bEvent = static_cast<event_t>(4U + bSlot);
				auto bs = b1[slot * L1_BYTES + tile * N * pk];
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
					fp.dstStride = N;
					fp.quantPre = QuantMode_t::NoQuant;
					fp.ndNum = 1U;
					fp.unitFlag = 0b11;
					Fixpipe(out[static_cast<uint64_t>(col) * M], c, fp);
					CrossCoreSetFlag<2, PIPE_FIX>(static_cast<uint16_t>(ready + (col / N & 1U)));
				}
			}
		}
		PipeBarrier<PIPE_FIX>();
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
		#pragma unroll
		for (uint32_t slot = 0U; slot < STAGES; ++slot) {
			WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(slot));
		}
	}
};
}
#endif
