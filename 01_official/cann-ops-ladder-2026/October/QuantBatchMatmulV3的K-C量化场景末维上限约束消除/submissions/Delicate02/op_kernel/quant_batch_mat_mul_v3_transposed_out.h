#ifndef QUANT_BATCH_MAT_MUL_V3_TRANSPOSED_OUT_H
#define QUANT_BATCH_MAT_MUL_V3_TRANSPOSED_OUT_H
#include "kernel_operator.h"
#include "quant_batch_mat_mul_v3_tiling_data.h"

namespace NsQuantBatchMatMulV3 {
// Single 16-column output fractal (transposeX1=true, transposeX2=false, n=16,
// k<=256): zero-TPipe AIV packs small B ([k,16] -> [16,k]) then AIC streams
// wide A slabs with L2 cache bypass (eliminating 64KiB power-of-2 L2 set
// thrashing).
// USE_WIDE_512=false: clean ShortKPipe 2-stage GROUP=1792 x K=128 + L2 bypass.
// USE_WIDE_512=true : 512B-aligned 20-core interleaved GROUP=2048 x K=128
//                     (2x256 KiB L1, A1 aliased, 512-col contiguous Fixpipe).
// DIRECT_AIC_B=true : AIC loads [k,16] x2 directly via ND2NZ + LoadDataWithTranspose,
//                     eliminating AIV packing and PACK_READY wait, with 256-col
//                     balanced tail and 4-panel L2 ring + DB AIV input.
template <bool USE_WIDE_512 = false, bool BYPASS_X1_L2 = true,
	bool DIRECT_AIC_B = false, bool USE_FLOAT_A = true,
	bool USE_4STAGE_WIDE = false, bool K_STAGGER = false, bool DISABLE_RING = false>
class QuantBatchMatMulV3TransposedOut {
	static constexpr uint32_t M = 16U, N = 256U, K = 128U, NT = 7U, GROUP = N * NT;
	static constexpr uint32_t A_BYTES = 32U * 256U;
	static constexpr uint32_t L1_BYTES = GROUP * K, B0_BYTES = N * K;
	static constexpr uint32_t C_ELEMS = M * N;
	// Wide 512-col sweep geometry (2x256 KiB L1, 2x32 KiB L0B, 4x32 KiB L0C).
	static constexpr uint32_t WN = 512U, WNT = 4U, WGROUP = WN * WNT;
	static constexpr uint32_t WK = 64U, WK128 = 128U;
	static constexpr uint32_t WL1_BYTES = WGROUP * WK128, WB0_BYTES = WN * WK;
	static constexpr uint32_t WC_ELEMS = M * WN;
	static constexpr uint32_t WRING = 4U;
	static constexpr uint16_t FREE = 7U, PACK_READY = 8U, READY = 9U;
	static_assert(A_BYTES + 2U * L1_BYTES <= 512U * 1024U, "L1 capacity");
	static_assert(2U * WL1_BYTES == 512U * 1024U, "Wide 512 L1 capacity");
	static_assert(2U * B0_BYTES <= 64U * 1024U && 2U * WB0_BYTES == 64U * 1024U, "L0B capacity");
	static_assert(NT * C_ELEMS * sizeof(int32_t) <= 128U * 1024U, "L0C capacity");
	static_assert(WNT * WC_ELEMS * sizeof(int32_t) == 128U * 1024U, "Wide L0C capacity");

	__aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
	__aicore__ inline uint32_t Up(uint32_t a, uint32_t b) { return (a + b - 1U) / b * b; }

	template <bool USE_FLOAT = false, bool BYPASS_L2 = BYPASS_X1_L2>
	__aicore__ inline void CopyA(AscendC::LocalTensor<int8_t> dst,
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
		const bool alignedBypass = BYPASS_L2 && (stride % 512U == 0U) &&
			(DIRECT_AIC_B ? (cols % 256U == 0U) : (cols % 512U == 0U));
		if (stride <= 65535U) {
			if (alignedBypass) {
				GlobalTensor<int8_t> view;
				view.SetGlobalBuffer(const_cast<__gm__ int8_t*>(src.GetPhyAddr()));
				view.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
				DataCopy(dst, view, p);
			} else {
				DataCopy(dst, src, p);
			}
		} else if (USE_FLOAT && (cols % 4U == 0U) && (stride % 4U == 0U) && (stride / 4U <= 65535U)) {
			GlobalTensor<float> view;
			view.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(
				const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
			if (alignedBypass) {
				view.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
			}
			p.dValue = cols / 4U;
			p.srcDValue = stride / 4U;
			DataCopy(dst.template ReinterpretCast<float>(), view, p);
		} else {
			GlobalTensor<half> view;
			view.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(
				const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
			if (alignedBypass) {
				view.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
			}
			p.dValue = cols / 2U;
			p.srcDValue = stride / 2U;
			DataCopy(dst.template ReinterpretCast<half>(), view, p);
		}
	}

	__aicore__ inline void ComputeCubeShortK(AscendC::GlobalTensor<int8_t> packedLeft,
		AscendC::GlobalTensor<int8_t> rightA, AscendC::GlobalTensor<int32_t> out,
		uint32_t blockM, uint32_t k, uint32_t aStride, uint32_t outStride)
	{
		using namespace AscendC;
		const uint32_t parts = (k + K - 1U) / K;
		const uint32_t groups = (blockM + GROUP - 1U) / GROUP;
		if (groups == 0U) { return; }
		const uint32_t packages = groups * parts;
		LocalTensor<int8_t> a1(TPosition::A1, 0U, A_BYTES);
		LocalTensor<int8_t> b1(TPosition::B1, A_BYTES, 2U * L1_BYTES);
		LocalTensor<int8_t> a0(TPosition::A2, 0U, A_BYTES);
		LocalTensor<int8_t> b0(TPosition::B2, 0U, 2U * B0_BYTES);
		LocalTensor<int32_t> c0(TPosition::CO1, 0U, NT * C_ELEMS);
		SetMMLayoutTransform(true);

		CrossCoreWaitFlag<2, PIPE_MTE2>(PACK_READY);
		CopyA<false, false>(a1, packedLeft, M, k, k, 32U);
		SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
		WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
		LoadData2DParams lp{};
		lp.repeatTimes = static_cast<uint8_t>(k / 32U);
		lp.srcStride = 2U;
		LoadData(a0, a1, lp);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);

		uint32_t operation = 0U;
		for (uint32_t pkg = 0U; pkg < packages; ++pkg) {
			const uint32_t group = pkg / parts, part = pkg % parts;
			const uint32_t firstN = group * GROUP, firstK = part * K;
			const uint32_t ck = Min(K, k - firstK), pk = Up(ck, 32U);
			const uint32_t bank = pkg & 1U;
			const event_t l1Event = static_cast<event_t>(2U + bank);
			if (pkg == 0U) {
				WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
				CopyA<false, BYPASS_X1_L2>(b1, rightA, ck, Min(GROUP, blockM), aStride, pk);
				SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
			}
			if (pkg + 1U < packages) {
				const uint32_t np = pkg + 1U;
				const uint32_t ng = np / parts, npart = np % parts;
				const uint32_t nFirstN = ng * GROUP, nFirstK = npart * K;
				const uint32_t nck = Min(K, k - nFirstK);
				const uint32_t nextBank = bank ^ 1U;
				const event_t nextEv = static_cast<event_t>(2U + nextBank);
				WaitFlag<HardEvent::MTE1_MTE2>(nextEv);
				CopyA<false, BYPASS_X1_L2>(b1[nextBank * L1_BYTES],
					rightA[static_cast<uint64_t>(nFirstK) * aStride + nFirstN],
					nck, Min(GROUP, blockM - nFirstN), aStride, Up(nck, 32U));
				SetFlag<HardEvent::MTE2_MTE1>(nextEv);
			}
			WaitFlag<HardEvent::MTE2_MTE1>(l1Event);
			const uint32_t tiles = (Min(GROUP, blockM - firstN) + N - 1U) / N;
			for (uint32_t tile = 0U; tile < tiles; ++tile) {
				const uint32_t col = firstN + tile * N;
				const uint32_t cn = Min(N, blockM - col), pn = Up(cn, 32U);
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
				if (pk == K) {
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
				mp.m = M; mp.n = pn; mp.k = ck;
				mp.cmatrixInitVal = (part == 0U);
				mp.unitFlag = (part + 1U == parts) ? 3U : 2U;
				Mmad(c, a0[firstK * M], bd, mp);
				if (M * pn < 10U * 256U) { PipeBarrier<PIPE_M>(); }
				SetFlag<HardEvent::M_MTE1>(bEvent);
				if (part + 1U == parts) {
					FixpipeParamsV220 fp{};
					fp.nSize = pn; fp.mSize = M; fp.srcStride = M; fp.dstStride = outStride;
					fp.quantPre = QuantMode_t::NoQuant; fp.ndNum = 1U; fp.unitFlag = 3U;
					Fixpipe(out[col], c, fp);
					CrossCoreSetFlag<2, PIPE_FIX>(static_cast<uint16_t>(READY + (col / N & 1U)));
				}
			}
		}
		PipeBarrier<PIPE_FIX>();
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
	}

	__aicore__ inline void ComputeCubeWide512(AscendC::GlobalTensor<int8_t> leftSource,
		AscendC::GlobalTensor<int8_t> rightA, AscendC::GlobalTensor<int32_t> out,
		uint32_t core, uint32_t workers, uint32_t fullSweeps,
		uint32_t tailStart, uint32_t tailN, uint32_t aStride, bool useRing)
	{
		using namespace AscendC;
		const uint32_t numGroups = fullSweeps + (tailN > 0U ? 1U : 0U);
		if (numGroups == 0U) { return; }
		const uint32_t packages = numGroups * 2U;
		LocalTensor<int8_t> b1(TPosition::B1, 0U, 2U * WL1_BYTES);
		LocalTensor<int8_t> a1(TPosition::A1, WL1_BYTES, A_BYTES);
		LocalTensor<int8_t> a0(TPosition::A2, 0U, A_BYTES);
		LocalTensor<int8_t> b0(TPosition::B2, 0U, 2U * WB0_BYTES);
		LocalTensor<int32_t> c0(TPosition::CO1, 0U, WNT * WC_ELEMS);
		SetMMLayoutTransform(true);

		if constexpr (DIRECT_AIC_B) {
			// Issue 256 KiB slot 0 HBM load IMMEDIATELY at cycle 0 while AIV sub 0
			// packs 4 KiB x2, completely hiding PACK_READY latency behind b1[0].
			const uint32_t gStart0 = fullSweeps > 0U ? core * WGROUP : tailStart;
			const uint32_t gN0 = fullSweeps > 0U ? WGROUP : tailN;
			CopyA<USE_FLOAT_A, BYPASS_X1_L2>(b1, rightA[gStart0], WK128, gN0, aStride, WK128);
			SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
			CrossCoreWaitFlag<2, PIPE_MTE2>(PACK_READY);
			CopyA<false, false>(a1, leftSource, M, 256U, 256U, 32U);
			SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
		} else {
			// Wait cleanly for packedLeft, load A1 at slot 1 [256K, 264K), and start
			// slot 0 [0, 256K) immediately in parallel while LoadData(a0, a1) runs.
			CrossCoreWaitFlag<2, PIPE_MTE2>(PACK_READY);
			CopyA<false, false>(a1, leftSource, M, 256U, 256U, 32U);
			SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
			const uint32_t gStart0 = fullSweeps > 0U ? core * WGROUP : tailStart;
			const uint32_t gN0 = fullSweeps > 0U ? WGROUP : tailN;
			CopyA<USE_FLOAT_A, BYPASS_X1_L2>(b1, rightA[gStart0], WK128, gN0, aStride, WK128);
			SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
		}
		WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
		LoadData2DParams lp{};
		lp.repeatTimes = 8U;
		lp.srcStride = 2U;
		LoadData(a0, a1, lp);
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID5);

		uint32_t operation = 0U, panelIdx = 0U;
		for (uint32_t pkg = 0U; pkg < packages; ++pkg) {
			const uint32_t g = pkg >> 1U, part = pkg & 1U;
			const uint32_t gN = g < fullSweeps ? WGROUP : tailN;
			const uint32_t slot = pkg & 1U;
			const event_t l1Event = static_cast<event_t>(slot);
			if (pkg + 1U < packages) {
				const uint32_t np = pkg + 1U;
				const uint32_t ng = np >> 1U, npart = np & 1U;
				const uint32_t nStart = ng < fullSweeps ? (ng * workers + core) * WGROUP : tailStart;
				const uint32_t nN = ng < fullSweeps ? WGROUP : tailN;
				const uint32_t nextSlot = slot ^ 1U;
				const event_t nextEv = static_cast<event_t>(nextSlot);
				WaitFlag<HardEvent::MTE1_MTE2>(nextEv);
				CopyA<USE_FLOAT_A, BYPASS_X1_L2>(b1[nextSlot * WL1_BYTES],
					rightA[static_cast<uint64_t>(npart * WK128) * aStride + nStart],
					WK128, nN, aStride, WK128);
				SetFlag<HardEvent::MTE2_MTE1>(nextEv);
			}
			WaitFlag<HardEvent::MTE2_MTE1>(l1Event);
			const uint32_t tiles = (gN + WN - 1U) / WN;
			for (uint32_t tile = 0U; tile < tiles; ++tile) {
				const uint32_t localCol = tile * WN;
				const uint32_t cn = Min(WN, gN - localCol), pn = Up(cn, 32U);
				auto bs = b1[slot * WL1_BYTES + localCol * WK128];
				auto c = c0[tile * WC_ELEMS];
				#pragma unroll
				for (uint32_t inner = 0U; inner < WK128; inner += WK) {
					const uint32_t bSlot = operation++ & 1U;
					const event_t bEvent = static_cast<event_t>(4U + bSlot);
					auto bd = b0[bSlot * WB0_BYTES];
					WaitFlag<HardEvent::M_MTE1>(bEvent);
					LoadData2dTransposeParams bp{};
					bp.repeatTimes = pn / 32U;
					bp.srcStride = WK128 / 32U;
					bp.dstGap = 1U;
					bp.dstFracGap = 0U;
					#pragma unroll
					for (uint32_t fractal = 0U; fractal < WK / 32U; ++fractal) {
						LoadDataWithTranspose(bd[fractal * pn * 32U],
							bs[(inner / 32U + fractal) * 1024U], bp);
					}
					if (tile + 1U == tiles && inner + WK >= WK128) {
						SetFlag<HardEvent::MTE1_MTE2>(l1Event);
					}
					SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
					WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
					MmadParams mp{};
					mp.m = M; mp.n = pn; mp.k = WK;
					mp.cmatrixInitVal = (part == 0U && inner == 0U);
					mp.unitFlag = (part == 1U && inner + WK >= WK128) ? 3U : 2U;
					Mmad(c, a0[(part * WK128 + inner) * M], bd, mp);
					if (M * pn < 10U * 256U) { PipeBarrier<PIPE_M>(); }
					SetFlag<HardEvent::M_MTE1>(bEvent);
				}
				if (part == 1U) {
					if (useRing && panelIdx >= WRING) {
						CrossCoreWaitFlag<2, PIPE_FIX>(static_cast<uint16_t>(FREE + (panelIdx & 1U)));
					}
					FixpipeParamsV220 fp{};
					fp.nSize = pn; fp.mSize = M; fp.srcStride = M;
					fp.dstStride = DIRECT_AIC_B ? pn : WN;
					fp.quantPre = QuantMode_t::NoQuant; fp.ndNum = 1U; fp.unitFlag = 3U;
					const uint64_t dstOff = useRing ?
						static_cast<uint64_t>(panelIdx & (WRING - 1U)) * WC_ELEMS :
						static_cast<uint64_t>(panelIdx) * WC_ELEMS;
					Fixpipe(out[dstOff], c, fp);
					CrossCoreSetFlag<2, PIPE_FIX>(static_cast<uint16_t>(READY + (panelIdx & 1U)));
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


	__aicore__ inline void ComputeCubeWide512x64EarlyA(AscendC::GlobalTensor<int8_t> leftSource,
		AscendC::GlobalTensor<int8_t> rightA, AscendC::GlobalTensor<int32_t> out,
		uint32_t core, uint32_t workers, uint32_t fullSweeps,
		uint32_t tailStart, uint32_t tailN, uint32_t aStride, bool useRing)
	{
		using namespace AscendC;
		constexpr uint32_t SLOT_BYTES = WGROUP * WK;
		static_assert(4U * SLOT_BYTES == 512U * 1024U, "Wide512x64 L1 capacity");
		const uint32_t numGroups = fullSweeps + (tailN > 0U ? 1U : 0U);
		if (numGroups == 0U) { return; }
		const uint32_t packages = numGroups * 4U;
		LocalTensor<int8_t> b1(TPosition::B1, 0U, 4U * SLOT_BYTES);
		LocalTensor<int8_t> a1(TPosition::A1, 3U * SLOT_BYTES, A_BYTES);
		LocalTensor<int8_t> a0(TPosition::A2, 0U, A_BYTES);
		LocalTensor<int8_t> b0(TPosition::B2, 0U, 2U * WB0_BYTES);
		LocalTensor<int32_t> c0(TPosition::CO1, 0U, WNT * WC_ELEMS);
		SetMMLayoutTransform(true);

		const uint32_t gStart0 = fullSweeps > 0U ? core * WGROUP : tailStart;
		const uint32_t gN0 = fullSweeps > 0U ? WGROUP : tailN;
		const uint32_t kp0 = K_STAGGER ? (core & 3U) : 0U;
		const uint32_t kp1 = K_STAGGER ? ((1U + core) & 3U) : 1U;
		const uint32_t kp2 = K_STAGGER ? ((2U + core) & 3U) : 2U;
		CopyA<USE_FLOAT_A, BYPASS_X1_L2>(b1,
			rightA[static_cast<uint64_t>(kp0 * WK) * aStride + gStart0], WK, gN0, aStride, WK);
		SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
		CrossCoreWaitFlag<2, PIPE_MTE2>(PACK_READY);
		CopyA<false, false>(a1, leftSource, M, 256U, 256U, 32U);
		SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
		CopyA<USE_FLOAT_A, BYPASS_X1_L2>(b1[SLOT_BYTES],
			rightA[static_cast<uint64_t>(kp1 * WK) * aStride + gStart0], WK, gN0, aStride, WK);
		SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
		CopyA<USE_FLOAT_A, BYPASS_X1_L2>(b1[2U * SLOT_BYTES],
			rightA[static_cast<uint64_t>(kp2 * WK) * aStride + gStart0], WK, gN0, aStride, WK);
		SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);

		WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
		LoadData2DParams lp{};
		lp.repeatTimes = 8U; lp.srcStride = 2U;
		LoadData(a0, a1, lp);
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID5);

		uint32_t operation = 0U, panelIdx = 0U;
		for (uint32_t pkg = 0U; pkg < packages; ++pkg) {
			const uint32_t g = pkg >> 2U, part = pkg & 3U;
			const uint32_t kPart = K_STAGGER ? ((part + core) & 3U) : part;
			const uint32_t gN = g < fullSweeps ? WGROUP : tailN;
			const uint32_t slot = pkg & 3U;
			const event_t l1Event = static_cast<event_t>(slot);
			if (pkg + 3U < packages) {
				const uint32_t np = pkg + 3U;
				const uint32_t ng = np >> 2U, npart = np & 3U;
				const uint32_t nkPart = K_STAGGER ? ((npart + core) & 3U) : npart;
				const uint32_t nStart = ng < fullSweeps ? (ng * workers + core) * WGROUP : tailStart;
				const uint32_t nN = ng < fullSweeps ? WGROUP : tailN;
				const uint32_t nextSlot = np & 3U;
				const event_t nextEv = static_cast<event_t>(nextSlot);
				WaitFlag<HardEvent::MTE1_MTE2>(nextEv);
				CopyA<USE_FLOAT_A, BYPASS_X1_L2>(b1[nextSlot * SLOT_BYTES],
					rightA[static_cast<uint64_t>(nkPart * WK) * aStride + nStart], WK, nN, aStride, WK);
				SetFlag<HardEvent::MTE2_MTE1>(nextEv);
			}
			WaitFlag<HardEvent::MTE2_MTE1>(l1Event);
			const uint32_t tiles = (gN + WN - 1U) / WN;
			for (uint32_t tile = 0U; tile < tiles; ++tile) {
				const uint32_t localCol = tile * WN;
				const uint32_t cn = Min(WN, gN - localCol), pn = Up(cn, 32U);
				auto bs = b1[slot * SLOT_BYTES + localCol * WK];
				auto c = c0[tile * WC_ELEMS];
				const uint32_t bSlot = operation++ & 1U;
				const event_t bEvent = static_cast<event_t>(4U + bSlot);
				const event_t mEv = static_cast<event_t>(bSlot);
				auto bd = b0[bSlot * WB0_BYTES];
				WaitFlag<HardEvent::M_MTE1>(bEvent);
				LoadData2dTransposeParams bp{};
				bp.repeatTimes = pn / 32U; bp.srcStride = WK / 32U;
				bp.dstGap = 1U; bp.dstFracGap = 0U;
				#pragma unroll
				for (uint32_t fractal = 0U; fractal < WK / 32U; ++fractal) {
					LoadDataWithTranspose(bd[fractal * pn * 32U], bs[fractal * 1024U], bp);
				}
				if (tile + 1U == tiles) { SetFlag<HardEvent::MTE1_MTE2>(l1Event); }
				SetFlag<HardEvent::MTE1_M>(mEv);
				WaitFlag<HardEvent::MTE1_M>(mEv);
				MmadParams mp{};
				mp.m = M; mp.n = pn; mp.k = WK;
				mp.cmatrixInitVal = (part == 0U);
				mp.unitFlag = (part == 3U) ? 3U : 2U;
				Mmad(c, a0[kPart * WK * M], bd, mp);
				SetFlag<HardEvent::M_MTE1>(bEvent);
				if (part == 3U) {
					if (useRing && panelIdx >= WRING) {
						CrossCoreWaitFlag<2, PIPE_FIX>(static_cast<uint16_t>(FREE + (panelIdx & 1U)));
					}
					FixpipeParamsV220 fp{};
					fp.nSize = pn; fp.mSize = M; fp.srcStride = M; fp.dstStride = pn;
					fp.quantPre = QuantMode_t::NoQuant; fp.ndNum = 1U; fp.unitFlag = 3U;
					const uint64_t dstOff = useRing ?
						static_cast<uint64_t>(panelIdx & (WRING - 1U)) * WC_ELEMS :
						static_cast<uint64_t>(panelIdx) * WC_ELEMS;
					Fixpipe(out[dstOff], c, fp);
					CrossCoreSetFlag<2, PIPE_FIX>(static_cast<uint16_t>(READY + (panelIdx & 1U)));
					++panelIdx;
				}
			}
		}
		PipeBarrier<PIPE_FIX>();
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
	}

public:
	__aicore__ inline void Run(GM_ADDR x1, GM_ADDR x2, GM_ADDR scales, GM_ADDR tokens,
		GM_ADDR output, GM_ADDR workspace, AscendC::TPipe* pipe,
		const QuantBatchMatMulV3TilingData* td)
	{
		(void)pipe;
		using namespace AscendC;
		const uint32_t m = td->m, k = td->k;
		const uint32_t singleM = td->matmulTiling.singleCoreM;
		const uint32_t workers = td->matmulTiling.usedCoreNum;
		uint32_t core = static_cast<uint32_t>(GetBlockIdx());
		if ASCEND_IS_AIV { core /= static_cast<uint32_t>(GetTaskRation()); }
		if (core >= workers) { return; }

		const uint32_t sweepSpan = WGROUP * workers;
		const uint32_t fullSweeps = (m >= sweepSpan) ? (m / sweepSpan) : 0U;
		const uint32_t remCols = m - fullSweeps * sweepSpan;
		constexpr uint32_t TAIL_GRAIN = DIRECT_AIC_B ? 256U : WN;
		const uint32_t remUnits = remCols / TAIL_GRAIN;
		const uint32_t remBase = remUnits / workers;
		const uint32_t remExtra = remUnits % workers;
		const uint32_t tailFirstUnit = core * remBase + (core < remExtra ? core : remExtra);
		const uint32_t tailUnitCount = remBase + (core < remExtra ? 1U : 0U);
		const uint32_t tailStart = fullSweeps * sweepSpan + tailFirstUnit * TAIL_GRAIN;
		const uint32_t tailN = tailUnitCount * TAIL_GRAIN;
		const uint32_t tailPanelCount = (tailN + WN - 1U) / WN;
		const uint32_t totalWidePanels = m / WN;
		const uint32_t maxTailN = ((remUnits + workers - 1U) / workers) * TAIL_GRAIN;
		const uint32_t maxUsedCols = fullSweeps * WGROUP + maxTailN;
		const bool useWide512 = USE_WIDE_512 && (k == 256U) && (m % WN == 0U) &&
			(workers > 1U) && (fullSweeps >= 1U) && (maxTailN <= WGROUP) &&
			(!DISABLE_RING || (maxUsedCols <= singleM)) &&
			(static_cast<uint64_t>(totalWidePanels) * WN <= static_cast<uint64_t>(workers) * singleM);
		const bool useRing = !DISABLE_RING && DIRECT_AIC_B && useWide512 && (singleM >= WRING * WN);

		const uint32_t firstM = core * singleM;
		const uint32_t blockM = firstM < m ? Min(singleM, m - firstM) : 0U;
		if (!useWide512 && blockM == 0U) { return; }
		const uint32_t wideBase = totalWidePanels / workers;
		const uint32_t wideExtra = totalWidePanels % workers;
		const uint32_t wideOwnPanels = fullSweeps * WNT + tailPanelCount;
		const uint64_t ringStride = static_cast<uint64_t>(WRING) * WC_ELEMS + 2048U;
		const uint64_t partialElemsTotal = useRing ?
			(static_cast<uint64_t>(workers) * ringStride) :
			(static_cast<uint64_t>(workers) * M * singleM);
		const uint64_t partialBytes = partialElemsTotal * sizeof(int32_t);
		const uint64_t plane = useRing ?
			(static_cast<uint64_t>(core) * ringStride) :
			(static_cast<uint64_t>(core) * M * singleM);

		GlobalTensor<int8_t> left, right, packedLeft;
		GlobalTensor<int32_t> partial;
		GlobalTensor<float> sg, tg;
		GlobalTensor<bfloat16_t> og;
		left.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2), static_cast<uint64_t>(k) * M);
		right.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1), static_cast<uint64_t>(k) * m);
		partial.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace), partialElemsTotal);
		packedLeft.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(workspace + partialBytes),
			static_cast<uint64_t>(workers) * M * k);
		sg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales), td->scaleLen);
		tg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tokens), m);
		og.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output), static_cast<uint64_t>(m) * M);

		if ASCEND_IS_AIC {
			if (useWide512) {
				if constexpr (USE_4STAGE_WIDE) {
					ComputeCubeWide512x64EarlyA(packedLeft[static_cast<uint64_t>(core) * M * k],
						right, partial[plane], core, workers, fullSweeps, tailStart, tailN, m, useRing);
				} else {
					ComputeCubeWide512(packedLeft[static_cast<uint64_t>(core) * M * k],
						right, partial[plane], core, workers, fullSweeps, tailStart, tailN, m, useRing);
				}
			} else {
				ComputeCubeShortK(packedLeft[static_cast<uint64_t>(core) * M * k],
					right[firstM], partial[plane], blockM, k, m, singleM);
			}
		}
		if ASCEND_IS_AIV {
			const uint32_t ratio = static_cast<uint32_t>(GetTaskRation());
			const uint32_t sub = static_cast<uint32_t>(GetSubBlockIdx());
			if (DIRECT_AIC_B && useWide512) {
				// Only sub 0 packs the 4 KiB x2 matrix once (halving startup AIV traffic);
				// sub 1 immediately signals PACK_READY so AIC wakes as soon as sub 0 writes.
				if (sub == 0U) {
					LocalTensor<int8_t> bytes(TPosition::VECCALC, 0U, 4096U);
					LocalTensor<half> halfInput(TPosition::VECCALC, 4096U, 4096U);
					LocalTensor<half> halfTrans(TPosition::VECCALC, 12288U, 4096U);
					LocalTensor<int8_t> packed(TPosition::VECCALC, 20480U, 4096U);
					DataCopy(bytes, left, k * M);
					SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
					WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
					Cast(halfInput, bytes, RoundMode::CAST_NONE, k * M);
					PipeBarrier<PIPE_V>();
					uint64_t packSrc[16], packDst[16];
					const uint64_t psBase = static_cast<uint64_t>(halfInput.GetPhyAddr());
					const uint64_t pdBase = static_cast<uint64_t>(halfTrans.GetPhyAddr());
					#pragma unroll
					for (uint32_t row = 0U; row < M; ++row) {
						packSrc[row] = psBase + row * M * sizeof(half);
						packDst[row] = pdBase + row * k * sizeof(half);
					}
					TransDataTo5HDParams packParams{false, false, static_cast<uint8_t>(k / M), 1U, 16U};
					TransDataTo5HD<uint16_t>(packDst, packSrc, packParams);
					PipeBarrier<PIPE_V>();
					Cast(packed, halfTrans, RoundMode::CAST_RINT, M * k);
					SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
					WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
					DataCopy(packedLeft[static_cast<uint64_t>(core) * M * k], packed, M * k);
					CrossCoreSetFlag<2, PIPE_MTE3>(PACK_READY);
					SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
					WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
					SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
					WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
				} else {
					CrossCoreSetFlag<2, PIPE_MTE3>(PACK_READY);
				}
			} else {
				// Zero-TPipe fast B transpose [k,16] -> [16,k].
				LocalTensor<int8_t> bytes(TPosition::VECCALC, 0U, 4096U);
				LocalTensor<half> halfInput(TPosition::VECCALC, 4096U, 4096U);
				LocalTensor<half> halfTrans(TPosition::VECCALC, 12288U, 4096U);
				LocalTensor<int8_t> packed(TPosition::VECCALC, 20480U, 4096U);
				DataCopy(bytes, left, k * M);
				SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
				WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
				Cast(halfInput, bytes, RoundMode::CAST_NONE, k * M);
				PipeBarrier<PIPE_V>();
				uint64_t packSrc[16], packDst[16];
				const uint64_t psBase = static_cast<uint64_t>(halfInput.GetPhyAddr());
				const uint64_t pdBase = static_cast<uint64_t>(halfTrans.GetPhyAddr());
				#pragma unroll
				for (uint32_t row = 0U; row < M; ++row) {
					packSrc[row] = psBase + row * M * sizeof(half);
					packDst[row] = pdBase + row * k * sizeof(half);
				}
				TransDataTo5HDParams packParams{false, false, static_cast<uint8_t>(k / M), 1U, 16U};
				TransDataTo5HD<uint16_t>(packDst, packSrc, packParams);
				PipeBarrier<PIPE_V>();
				const uint32_t ownedRows = M / ratio;
				Cast(packed, halfTrans[sub * ownedRows * k], RoundMode::CAST_RINT, ownedRows * k);
				SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
				WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
				DataCopy(packedLeft[static_cast<uint64_t>(core) * M * k + sub * ownedRows * k],
					packed, ownedRows * k);
				CrossCoreSetFlag<2, PIPE_MTE3>(PACK_READY);
				SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
				WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
				SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
				WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
			}

			if (useWide512) {
				constexpr uint32_t TOK_CACHE_ELEMS = 4096U;
				constexpr uint32_t IN_SLOTS = DIRECT_AIC_B ? 2U : 1U;
				constexpr uint32_t IN_BYTES = IN_SLOTS * WC_ELEMS * sizeof(int32_t);
				constexpr uint32_t FP_BYTES = WC_ELEMS * sizeof(float);
				constexpr uint32_t BF_BYTES = WC_ELEMS * sizeof(bfloat16_t);
				constexpr uint32_t OUT_BYTES = 2U * WC_ELEMS * sizeof(bfloat16_t);
				constexpr uint32_t CH_BYTES = M * sizeof(float);
				constexpr uint32_t BC_BYTES = M * 8U * sizeof(float);
				constexpr uint32_t TOK_BYTES = TOK_CACHE_ELEMS * sizeof(float);
				static_assert(IN_BYTES + FP_BYTES + BF_BYTES + OUT_BYTES + CH_BYTES + BC_BYTES + TOK_BYTES <= 192U * 1024U,
					"Wide 512 epilogue UB capacity");
				LocalTensor<int32_t> input(TPosition::VECCALC, 0U, IN_SLOTS * WC_ELEMS);
				LocalTensor<float> values(TPosition::VECCALC, IN_BYTES, WC_ELEMS);
				LocalTensor<bfloat16_t> bf(TPosition::VECCALC, IN_BYTES + FP_BYTES, WC_ELEMS);
				LocalTensor<bfloat16_t> result(TPosition::VECCALC, IN_BYTES + FP_BYTES + BF_BYTES, 2U * WC_ELEMS);
				LocalTensor<float> channel(TPosition::VECCALC, IN_BYTES + FP_BYTES + BF_BYTES + OUT_BYTES, M);
				LocalTensor<float> broadcast(TPosition::VECCALC,
					IN_BYTES + FP_BYTES + BF_BYTES + OUT_BYTES + CH_BYTES, M * 8U);
				LocalTensor<float> token(TPosition::VECCALC,
					IN_BYTES + FP_BYTES + BF_BYTES + OUT_BYTES + CH_BYTES + BC_BYTES, TOK_CACHE_ELEMS);
				const float scalar = td->scaleLen == 1U ? sg.GetValue(0U) : 1.0f;
				const uint32_t subPanels = (wideOwnPanels + ratio - 1U - sub) / ratio;
				const bool prefTok = (subPanels * WN <= TOK_CACHE_ELEMS);
				if (td->scaleLen != 1U) { DataCopy(channel, sg, M); }
				if (prefTok) {
					uint32_t tOff = 0U;
					for (uint32_t pIdx0 = sub; pIdx0 < wideOwnPanels; pIdx0 += ratio) {
						const uint32_t g = pIdx0 >> 2U, subTile = pIdx0 & 3U;
						const uint32_t gStart = g < fullSweeps ? (g * workers + core) * WGROUP : tailStart;
						const uint32_t gN = g < fullSweeps ? WGROUP : tailN;
						const uint32_t gmCol = gStart + subTile * WN;
						const uint32_t cn = Min(WN, gN - subTile * WN);
						DataCopy(token[tOff], tg[gmCol], cn);
						tOff += cn;
					}
				}
				if (td->scaleLen != 1U || prefTok) {
					SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
					WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
				}
				if (td->scaleLen != 1U) {
					Brcb(broadcast, channel, 2U, {1, 8});
					PipeBarrier<PIPE_V>();
				}
				SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
				SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
				SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
				SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
				uint32_t ownIdx = 0U, tokCursor = 0U;
				for (uint32_t pIdx = 0U; pIdx < wideOwnPanels; ++pIdx) {
					const uint16_t readyEv = static_cast<uint16_t>(READY + (pIdx & 1U));
					const uint16_t freeEv = static_cast<uint16_t>(FREE + (pIdx & 1U));
					CrossCoreWaitFlag<2, PIPE_MTE2>(readyEv);
					if (pIdx % ratio != sub) {
						if (useRing && pIdx + WRING < wideOwnPanels) {
							CrossCoreSetFlag<2, PIPE_MTE2>(freeEv);
						}
						continue;
					}
					const uint32_t g = pIdx >> 2U, subTile = pIdx & 3U;
					const uint32_t gStart = g < fullSweeps ? (g * workers + core) * WGROUP : tailStart;
					const uint32_t gN = g < fullSweeps ? WGROUP : tailN;
					const uint32_t gmCol = gStart + subTile * WN;
					const uint32_t cn = Min(WN, gN - subTile * WN);
					const uint32_t curElems = M * cn;
					const uint32_t inSlot = DIRECT_AIC_B ? (ownIdx & 1U) : 0U;
					const event_t inEv = static_cast<event_t>(2U + inSlot);
					const uint64_t srcOff = useRing ?
						(plane + static_cast<uint64_t>(pIdx & (WRING - 1U)) * WC_ELEMS) :
						(plane + static_cast<uint64_t>(pIdx) * WC_ELEMS);
					WaitFlag<HardEvent::V_MTE2>(inEv);
					DataCopy(input[inSlot * WC_ELEMS], partial[srcOff], curElems);
					if (useRing && pIdx + WRING < wideOwnPanels) {
						CrossCoreSetFlag<2, PIPE_MTE2>(freeEv);
					}
					if (!prefTok) { DataCopy(token[inSlot * WN], tg[gmCol], cn); }
					SetFlag<HardEvent::MTE2_V>(inEv);
					WaitFlag<HardEvent::MTE2_V>(inEv);
					Cast(values, input[inSlot * WC_ELEMS], RoundMode::CAST_RINT, curElems);
					if (prefTok) { SetFlag<HardEvent::V_MTE2>(inEv); }
					PipeBarrier<PIPE_V>();
					if (td->scaleLen == 1U) {
						Muls(values, values, scalar, curElems);
					} else {
						BinaryRepeatParams chRp{1, 1, 0, static_cast<uint8_t>(cn / 8U),
							static_cast<uint8_t>(cn / 8U), 1};
						for (uint32_t col = 0U; col < cn; col += 64U) {
							Mul(values[col], values[col], broadcast, 64U, M, chRp);
						}
					}
					PipeBarrier<PIPE_V>();
					auto tokTile = prefTok ? token[tokCursor] : token[inSlot * WN];
					BinaryRepeatParams tokRp{1, 1, 1, static_cast<uint8_t>(cn / 8U),
						static_cast<uint8_t>(cn / 8U), 0};
					for (uint32_t col = 0U; col < cn; col += 64U) {
						Mul(values[col], values[col], tokTile[col], 64U, M, tokRp);
					}
					tokCursor += cn;
					PipeBarrier<PIPE_V>();
					if (!prefTok) { SetFlag<HardEvent::V_MTE2>(inEv); }
					Cast(bf, values, RoundMode::CAST_RINT, curElems);
					PipeBarrier<PIPE_V>();
					const uint32_t outSlot = ownIdx++ & 1U;
					const event_t outEv = static_cast<event_t>(outSlot);
					WaitFlag<HardEvent::MTE3_V>(outEv);
					uint64_t srcList[16], dstList[16];
					const uint64_t srcBase = static_cast<uint64_t>(bf.GetPhyAddr());
					const uint64_t dstBase = static_cast<uint64_t>(result[outSlot * WC_ELEMS].GetPhyAddr());
					#pragma unroll
					for (uint32_t row = 0U; row < M; ++row) {
						srcList[row] = srcBase + row * cn * sizeof(bfloat16_t);
						dstList[row] = dstBase + row * M * sizeof(bfloat16_t);
					}
					TransDataTo5HDParams tp{false, false, static_cast<uint8_t>(cn / 16U), 16U, 1U};
					TransDataTo5HD<uint16_t>(dstList, srcList, tp);
					SetFlag<HardEvent::V_MTE3>(outEv);
					WaitFlag<HardEvent::V_MTE3>(outEv);
					DataCopy(og[static_cast<uint64_t>(gmCol) * M],
						result[outSlot * WC_ELEMS], curElems);
					SetFlag<HardEvent::MTE3_V>(outEv);
				}
				WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
				WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
				WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
				WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
				return;
			}

			// Clean zero-TPipe ShortKPipe epilogue (exact ref schedule + DB output).
			constexpr uint32_t IN_BYTES = C_ELEMS * sizeof(int32_t);
			constexpr uint32_t FP_BYTES = C_ELEMS * sizeof(float);
			constexpr uint32_t BF_BYTES = C_ELEMS * sizeof(bfloat16_t);
			constexpr uint32_t OUT_BYTES = 2U * C_ELEMS * sizeof(bfloat16_t);
			constexpr uint32_t CH_BYTES = M * sizeof(float);
			constexpr uint32_t BC_BYTES = M * 8U * sizeof(float);
			constexpr uint32_t TOK_BYTES = N * sizeof(float);
			LocalTensor<int32_t> input(TPosition::VECCALC, 0U, C_ELEMS);
			LocalTensor<float> values(TPosition::VECCALC, IN_BYTES, C_ELEMS);
			LocalTensor<bfloat16_t> bf(TPosition::VECCALC, IN_BYTES + FP_BYTES, C_ELEMS);
			LocalTensor<bfloat16_t> result(TPosition::VECCALC, IN_BYTES + FP_BYTES + BF_BYTES, 2U * C_ELEMS);
			LocalTensor<float> channel(TPosition::VECCALC, IN_BYTES + FP_BYTES + BF_BYTES + OUT_BYTES, M);
			LocalTensor<float> broadcast(TPosition::VECCALC,
				IN_BYTES + FP_BYTES + BF_BYTES + OUT_BYTES + CH_BYTES, M * 8U);
			LocalTensor<float> token(TPosition::VECCALC,
				IN_BYTES + FP_BYTES + BF_BYTES + OUT_BYTES + CH_BYTES + BC_BYTES, N);
			const float scalar = td->scaleLen == 1U ? sg.GetValue(0U) : 1.0f;
			if (td->scaleLen != 1U) {
				DataCopy(channel, sg, M);
				SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
				WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
				Brcb(broadcast, channel, 2U, {1, 8});
				PipeBarrier<PIPE_V>();
			}
			SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
			SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
			SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
			uint32_t ownIdx = 0U;
			for (uint32_t offset = 0U, tile = 0U; offset < blockM; offset += N, ++tile) {
				CrossCoreWaitFlag<2, PIPE_MTE2>(static_cast<uint16_t>(READY + (tile & 1U)));
				if (tile % ratio != sub) { continue; }
				WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
				DataCopyParams cp{M, N / 8U,
					static_cast<uint16_t>((singleM - N) / 8U), 0U};
				DataCopy(input, partial[plane + offset], cp);
				DataCopy(token, tg[firstM + offset], N);
				SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
				WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
				Cast(values, input, RoundMode::CAST_RINT, C_ELEMS);
				PipeBarrier<PIPE_V>();
				if (td->scaleLen == 1U) {
					Muls(values, values, scalar, C_ELEMS);
				} else {
					BinaryRepeatParams chRp{1, 1, 0, 32, 32, 1};
					#pragma unroll
					for (uint32_t col = 0U; col < N; col += 64U) {
						Mul(values[col], values[col], broadcast, 64U, M, chRp);
					}
				}
				PipeBarrier<PIPE_V>();
				BinaryRepeatParams tokRp{1, 1, 1, 32, 32, 0};
				#pragma unroll
				for (uint32_t col = 0U; col < N; col += 64U) {
					Mul(values[col], values[col], token[col], 64U, M, tokRp);
				}
				PipeBarrier<PIPE_V>();
				SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
				Cast(bf, values, RoundMode::CAST_RINT, C_ELEMS);
				PipeBarrier<PIPE_V>();
				const uint32_t outSlot = ownIdx++ & 1U;
				const event_t outEv = static_cast<event_t>(outSlot);
				WaitFlag<HardEvent::MTE3_V>(outEv);
				uint64_t srcList[16], dstList[16];
				const uint64_t srcBase = static_cast<uint64_t>(bf.GetPhyAddr());
				const uint64_t dstBase = static_cast<uint64_t>(result[outSlot * C_ELEMS].GetPhyAddr());
				#pragma unroll
				for (uint32_t row = 0U; row < M; ++row) {
					srcList[row] = srcBase + row * N * sizeof(bfloat16_t);
					dstList[row] = dstBase + row * M * sizeof(bfloat16_t);
				}
				TransDataTo5HDParams tp{false, false, 16U, 16U, 1U};
				TransDataTo5HD<uint16_t>(dstList, srcList, tp);
				SetFlag<HardEvent::V_MTE3>(outEv);
				WaitFlag<HardEvent::V_MTE3>(outEv);
				DataCopy(og[static_cast<uint64_t>(firstM + offset) * M],
					result[outSlot * C_ELEMS], C_ELEMS);
				SetFlag<HardEvent::MTE3_V>(outEv);
			}
			WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
			WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
			WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
		}
	}
};
}
#endif
