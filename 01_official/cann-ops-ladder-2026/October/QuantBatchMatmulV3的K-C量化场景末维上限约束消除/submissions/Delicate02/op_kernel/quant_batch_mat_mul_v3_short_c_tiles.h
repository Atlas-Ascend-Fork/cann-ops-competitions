#ifndef QUANT_BATCH_MAT_MUL_V3_SHORT_C_TILES_H
#define QUANT_BATCH_MAT_MUL_V3_SHORT_C_TILES_H
#include "kernel_operator.h"
#include "quant_batch_mat_mul_v3_mmad.h"
#include "quant_batch_mat_mul_v3_short_k_pipe.h"
#include "quant_batch_mat_mul_v3_short_n512_k64.h"
#include "quant_batch_mat_mul_v3_tiling_data.h"

namespace NsQuantBatchMatMulV3 {
// One output M-fractal: 512B-aligned N-panel Cube engines with pre-fused
// channel*token scales on AIV (zero TPipe).
// SHORT_MODE: 0 = contiguous G2048xK64, 1 = 512B-aligned 2048-col sweep +
// 512B-aligned tail (G2048xK64), 2 = contiguous G2048xK128 (2x256 KiB L1),
// 3 = contiguous G1024xK256 (2x256 KiB L1, full K per DMA).
template <uint32_t PANEL_N = 256U, uint32_t SHORT_MODE = 0U, bool USE_FLOAT = true,
	bool BYPASS_B_L2 = false, uint32_t RING_PANELS = 0U, bool BYPASS_OUT_L2 = false>
class QuantBatchMatMulV3ShortCTiles {
	static constexpr uint32_t M = 16U, N = PANEL_N, ROWS = M / 2U, ELEMS = ROWS * N;
	static constexpr uint32_t GROUP = 4U * N;
	static constexpr uint32_t SCALE_CACHE_ELEMS = 4096U;
	static constexpr uint32_t FUSED_MAX_N = 3584U;
	static_assert(N == 256U || N == 512U, "Supported panel widths");
	static_assert(SCALE_CACHE_ELEMS >= 2U * N, "Scale cache capacity");
	static constexpr uint16_t FREE = 7U, READY = 9U;
	__aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
	__aicore__ inline void PanelGeom(uint32_t pIdx, bool useSweep, bool useRing, uint32_t core,
		uint32_t workers, uint32_t fullSweeps, uint32_t tailStart, uint32_t tailN,
		uint32_t firstN, uint32_t blockN,
		uint32_t& gmCol, uint32_t& localChOff, uint32_t& cn, uint64_t& panelElemOff)
	{
		if (useSweep) {
			const uint32_t g = pIdx >> 2U;
			const uint32_t subTile = pIdx & 3U;
			const uint32_t gStart = g < fullSweeps ? (g * workers + core) * GROUP : tailStart;
			const uint32_t gN = g < fullSweeps ? GROUP : tailN;
			gmCol = gStart + subTile * N;
			localChOff = g * GROUP + subTile * N;
			cn = Min(N, gN - subTile * N);
			panelElemOff = static_cast<uint64_t>(pIdx) * M * N;
		} else {
			localChOff = pIdx * N;
			gmCol = firstN + localChOff;
			cn = Min(N, blockN - localChOff);
			panelElemOff = useRing ?
				static_cast<uint64_t>(pIdx & (RING_PANELS - 1U)) * M * N :
				static_cast<uint64_t>(localChOff) * M;
		}
	}
public:
	__aicore__ inline void Run(GM_ADDR x1, GM_ADDR x2, GM_ADDR scales,
		GM_ADDR tokens, GM_ADDR output, GM_ADDR workspace, AscendC::TPipe* pipe,
		const QuantBatchMatMulV3TilingData* td)
	{
		(void)pipe;
		using namespace AscendC;
		const uint32_t n = td->n, k = td->k;
		const uint32_t singleN = td->matmulTiling.singleCoreN;
		const uint32_t workers = td->matmulTiling.usedCoreNum;
		uint32_t core = static_cast<uint32_t>(GetBlockIdx());
		if ASCEND_IS_AIV { core /= static_cast<uint32_t>(GetTaskRation()); }
		if (core >= workers) { return; }
		uint32_t firstN = core * singleN;
		uint32_t blockN = firstN < n ? Min(singleN, n - firstN) : 0U;
		if constexpr (SHORT_MODE == 7U) {
			if (workers > 1U && n % 16U == 0U && (n / 32U) >= workers) {
				const uint32_t tot32 = n / 32U, b32 = tot32 / workers, e32 = tot32 % workers;
				const uint32_t cf = (core * b32 + (core < e32 ? core : e32)) * 32U;
				const uint32_t cb = (b32 + (core < e32 ? 1U : 0U)) * 32U + (core + 1U == workers ? (n % 32U) : 0U);
				if (cb <= singleN) { firstN = cf; blockN = cb; }
			}
		}
		const uint32_t sweepSpan = GROUP * workers;
		const uint32_t fullSweeps = (N == 512U) ? (n / sweepSpan) : 0U;
		const uint32_t remCols = n - fullSweeps * sweepSpan;
		const uint32_t tailCore = (core + 7U) % workers;
		const uint32_t total32 = remCols / 32U;
		const uint32_t rem16 = remCols % 32U;
		const uint32_t base32 = total32 / workers;
		const uint32_t extra32 = total32 % workers;
		const uint32_t tailStart = fullSweeps * sweepSpan +
			(tailCore * base32 + (tailCore < extra32 ? tailCore : extra32)) * 32U;
		const uint32_t tailN = (base32 + (tailCore < extra32 ? 1U : 0U)) * 32U +
			(tailCore + 1U == workers ? rem16 : 0U);
		const uint32_t sweepPanels = fullSweeps * 4U + (tailN > 0U ? (tailN + N - 1U) / N : 0U);
		const bool useSweep = (SHORT_MODE == 1U || SHORT_MODE == 4U || SHORT_MODE == 5U || SHORT_MODE == 6U) &&
			(N == 512U) && (workers > 1U) && (n % 16U == 0U) && (fullSweeps >= 1U) && (tailN <= GROUP) &&
			(sweepPanels * N <= singleN);
		const uint32_t totalOwnedN = useSweep ? (fullSweeps * GROUP + tailN) : blockN;
		if (totalOwnedN == 0U) { return; }
		const bool useRing = (RING_PANELS > 0U) && !useSweep && (N == 512U) && (k == 256U) &&
			(SHORT_MODE == 2U || SHORT_MODE == 3U) && (singleN >= RING_PANELS * N);
		const uint64_t planeStride = useRing ?
			static_cast<uint64_t>(M) * RING_PANELS * N :
			static_cast<uint64_t>(M) * singleN;
		const uint64_t plane = static_cast<uint64_t>(core) * planeStride;
		GlobalTensor<int8_t> a, b;
		GlobalTensor<int32_t> partial;
		GlobalTensor<float> sg, tg;
		GlobalTensor<bfloat16_t> og;
		a.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1), M * k);
		b.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2),
			static_cast<uint64_t>(k) * n);
		if constexpr (!(N == 512U && (SHORT_MODE >= 2U && SHORT_MODE <= 7U))) {
			if (BYPASS_B_L2 || td->inputL2BypassOffset == 1UL) {
				b.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
			}
		}
		partial.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace),
			static_cast<uint64_t>(workers) * planeStride);
		sg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales), td->scaleLen);
		tg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tokens), M);
		og.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output), static_cast<uint64_t>(M) * n);
		if constexpr (BYPASS_OUT_L2) {
			og.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
		}
		if ASCEND_IS_AIC {
			if constexpr (N == 512U) {
				if constexpr (SHORT_MODE == 4U) {
					if (useSweep && k == 256U) {
						QuantBatchMatMulV3ShortN512K64<256U> engine;
						engine.template ComputeSweepsG2048K128<USE_FLOAT, BYPASS_B_L2>(a, b, partial[plane],
							core, workers, fullSweeps, tailStart, tailN, n, READY);
						return;
					}
				} else if constexpr (SHORT_MODE == 5U || SHORT_MODE == 6U) {
					if (useSweep && k == 256U) {
						QuantBatchMatMulV3ShortN512K64<256U> engine;
						engine.template ComputeSweeps4SlotG2048K64<USE_FLOAT, BYPASS_B_L2, (SHORT_MODE == 5U)>(
							a, b, partial[plane], core, workers, fullSweeps, tailStart, tailN, n, READY, true);
						return;
					}
				} else if constexpr (SHORT_MODE == 7U) {
					if (k == 256U) {
						QuantBatchMatMulV3ShortN512K64<256U> engine;
						engine.template ComputeSweeps4SlotG2048K64<USE_FLOAT, BYPASS_B_L2, true>(
							a, b, partial[plane], core, workers, 0U, 0U, 0U, n, READY, false, firstN, blockN);
						return;
					}
				}
				if (k == 256U) {
					QuantBatchMatMulV3ShortN512K64<256U> engine;
					engine.Compute(a, b[firstN], partial[plane], blockN, k, n, READY);
				} else {
					QuantBatchMatMulV3ShortN512K64<> engine;
					engine.Compute(a, b[firstN], partial[plane], blockN, k, n, READY);
				}
			} else {
				if (k == 256U) {
					QuantBatchMatMulV3ShortKPipe<256U> engine;
					engine.Compute(a, b[firstN], partial[plane], blockN, k, n, READY);
				} else {
					QuantBatchMatMulV3ShortKPipe<> engine;
					engine.Compute(a, b[firstN], partial[plane], blockN, k, n, READY);
				}
			}
		}
		if ASCEND_IS_AIV {
			const uint32_t sub = GetSubBlockIdx();
			constexpr uint32_t IN_BYTES = 2U * ELEMS * sizeof(int32_t);
			constexpr uint32_t FP_BYTES = ELEMS * sizeof(float);
			constexpr uint32_t BF_BYTES = 2U * ELEMS * sizeof(bfloat16_t);
			constexpr uint32_t TOK_BYTES = ROWS * sizeof(float);
			constexpr uint32_t BC_BYTES = ROWS * 8U * sizeof(float);
			constexpr uint32_t HEAD_BYTES = IN_BYTES + FP_BYTES + BF_BYTES + TOK_BYTES + BC_BYTES;
			constexpr uint32_t FUSED_CH_BYTES = FUSED_MAX_N * sizeof(float);
			constexpr uint32_t FUSED_BYTES = ROWS * FUSED_MAX_N * sizeof(float);
			static_assert(HEAD_BYTES + FUSED_CH_BYTES + FUSED_BYTES <= 192U * 1024U,
				"Fused-scale UB capacity");
			static_assert(HEAD_BYTES + SCALE_CACHE_ELEMS * sizeof(float) <= 192U * 1024U,
				"Fallback UB capacity");
			LocalTensor<int32_t> input(TPosition::VECCALC, 0U, 2U * ELEMS);
			LocalTensor<float> values(TPosition::VECCALC, IN_BYTES, ELEMS);
			LocalTensor<bfloat16_t> bf(TPosition::VECCALC, IN_BYTES + FP_BYTES, 2U * ELEMS);
			LocalTensor<float> token(TPosition::VECCALC, IN_BYTES + FP_BYTES + BF_BYTES, ROWS);
			LocalTensor<float> broadcast(TPosition::VECCALC,
				IN_BYTES + FP_BYTES + BF_BYTES + TOK_BYTES, ROWS * 8U);
			const uint32_t numPanels = useSweep ? sweepPanels : ((blockN + N - 1U) / N);
			const bool useFusedScale = (N == 512U) && (td->scaleLen != 1U) &&
				(numPanels * N <= FUSED_MAX_N) && (totalOwnedN <= FUSED_MAX_N) &&
				(totalOwnedN % 8U == 0U) && (useSweep || (firstN % 8U == 0U));
			const bool prefetchScale = useFusedScale || (td->scaleLen != 1U &&
				totalOwnedN <= SCALE_CACHE_ELEMS && totalOwnedN % 8U == 0U &&
				(useSweep || firstN % 8U == 0U));
			LocalTensor<float> channel(TPosition::VECCALC, HEAD_BYTES,
				useFusedScale ? FUSED_MAX_N : SCALE_CACHE_ELEMS);
			LocalTensor<float> fused(TPosition::VECCALC, HEAD_BYTES + FUSED_CH_BYTES,
				ROWS * FUSED_MAX_N);
			DataCopy(token, tg[sub * ROWS], ROWS);
			if (prefetchScale) {
				if (useSweep) {
					const uint32_t numGroups = fullSweeps + (tailN > 0U ? 1U : 0U);
					for (uint32_t g = 0U; g < numGroups; ++g) {
						const uint32_t gStart = g < fullSweeps ? (g * workers + core) * GROUP : tailStart;
						const uint32_t gN = g < fullSweeps ? GROUP : tailN;
						DataCopy(channel[g * GROUP], sg[gStart], gN);
					}
				} else {
					DataCopy(channel, sg[firstN], blockN);
				}
			}
			if (useFusedScale) {
				SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
				SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
				WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
				WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
				float tokVals[ROWS];
				#pragma unroll
				for (uint32_t r = 0U; r < ROWS; ++r) {
					tokVals[r] = token.GetValue(r);
				}
				uint32_t fOff = 0U;
				for (uint32_t pIdx = 0U; pIdx < numPanels; ++pIdx) {
					uint32_t gmC = 0U, chOff = 0U, cn = 0U;
					uint64_t pOff = 0UL;
					PanelGeom(pIdx, useSweep, useRing, core, workers, fullSweeps, tailStart, tailN,
						firstN, blockN, gmC, chOff, cn, pOff);
					const uint32_t pn = (cn + 31U) / 32U * 32U;
					#pragma unroll
					for (uint32_t r = 0U; r < ROWS; ++r) {
						Muls(fused[fOff + r * pn], channel[chOff], tokVals[r], cn);
					}
					fOff += ROWS * pn;
				}
				PipeBarrier<PIPE_V>();
			} else {
				SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
				WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
				Brcb(broadcast, token, 1U, {1, 8});
				PipeBarrier<PIPE_V>();
			}
			const float scalar = td->scaleLen == 1U ? sg.GetValue(0U) : 1.0f;

			SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
			SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
			SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
			{
				uint32_t gmC0 = 0U, ch0 = 0U, cn0 = 0U;
				uint64_t pOff0 = 0UL;
				PanelGeom(0U, useSweep, useRing, core, workers, fullSweeps, tailStart, tailN,
					firstN, blockN, gmC0, ch0, cn0, pOff0);
				const uint32_t pn0 = (cn0 + 31U) / 32U * 32U;
				CrossCoreWaitFlag<2, PIPE_MTE2>(static_cast<uint16_t>(READY));
				DataCopyParams cp0{ROWS, static_cast<uint16_t>(pn0 / 8U),
					static_cast<uint16_t>((N - pn0) / 8U), 0U};
				DataCopy(input, partial[plane + pOff0 + sub * ROWS * N], cp0);
				if (useRing && RING_PANELS < numPanels) {
					CrossCoreSetFlag<2, PIPE_MTE2>(static_cast<uint16_t>(FREE));
				}
				if (td->scaleLen != 1U && !prefetchScale) { DataCopy(channel, sg[gmC0], cn0); }
				SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
			}
			uint32_t fusedOff = 0U;
			for (uint32_t tile = 0U; tile < numPanels; ++tile) {
				const uint32_t slot = tile & 1U;
				const event_t ev = static_cast<event_t>(slot);
				uint32_t gmCol = 0U, chOff = 0U, cn = 0U;
				uint64_t pOff = 0UL;
				PanelGeom(tile, useSweep, useRing, core, workers, fullSweeps, tailStart, tailN,
					firstN, blockN, gmCol, chOff, cn, pOff);
				const uint32_t pn = (cn + 31U) / 32U * 32U;
				if (tile + 1U < numPanels) {
					const uint32_t nextSlot = slot ^ 1U;
					const event_t nextEv = static_cast<event_t>(nextSlot);
					uint32_t ngmC = 0U, nCh = 0U, ncn = 0U;
					uint64_t npOff = 0UL;
					PanelGeom(tile + 1U, useSweep, useRing, core, workers, fullSweeps, tailStart, tailN,
						firstN, blockN, ngmC, nCh, ncn, npOff);
					const uint32_t npn = (ncn + 31U) / 32U * 32U;
					CrossCoreWaitFlag<2, PIPE_MTE2>(static_cast<uint16_t>(READY + nextSlot));
					WaitFlag<HardEvent::V_MTE2>(nextEv);
					DataCopyParams ncp{ROWS, static_cast<uint16_t>(npn / 8U),
						static_cast<uint16_t>((N - npn) / 8U), 0U};
					DataCopy(input[nextSlot * ELEMS],
						partial[plane + npOff + sub * ROWS * N], ncp);
					if (useRing && tile + 1U + RING_PANELS < numPanels) {
						CrossCoreSetFlag<2, PIPE_MTE2>(static_cast<uint16_t>(FREE + nextSlot));
					}
					if (td->scaleLen != 1U && !prefetchScale) {
						DataCopy(channel[nextSlot * N], sg[ngmC], ncn);
					}
					SetFlag<HardEvent::MTE2_V>(nextEv);
				}
				WaitFlag<HardEvent::MTE2_V>(ev);
				Cast(values, input[slot * ELEMS], RoundMode::CAST_RINT, ROWS * pn);
				if (prefetchScale || td->scaleLen == 1U) {
					SetFlag<HardEvent::V_MTE2>(ev);
				}
				PipeBarrier<PIPE_V>();
				if (useFusedScale) {
					if (cn == pn) {
						Mul(values, values, fused[fusedOff], ROWS * pn);
					} else {
						#pragma unroll
						for (uint32_t r = 0U; r < ROWS; ++r) {
							Mul(values[r * pn], values[r * pn], fused[fusedOff + r * pn], cn);
						}
					}
					fusedOff += ROWS * pn;
				} else {
					if (td->scaleLen == 1U) {
						Muls(values, values, scalar, ROWS * pn);
					} else {
						auto scaleTile = prefetchScale ? channel[chOff] : channel[slot * N];
						BinaryRepeatParams rp{1, 1, 1, static_cast<uint8_t>(pn / 8U),
							static_cast<uint8_t>(pn / 8U), 0};
						for (uint32_t offset = 0U; offset < cn; offset += 64U) {
							Mul(values[offset], values[offset], scaleTile[offset],
								Min(64U, cn - offset), ROWS, rp);
						}
						if (!prefetchScale) {
							SetFlag<HardEvent::V_MTE2>(ev);
						}
					}
					PipeBarrier<PIPE_V>();
					BinaryRepeatParams tp{1, 1, 0, static_cast<uint8_t>(pn / 8U),
						static_cast<uint8_t>(pn / 8U), 1};
					for (uint32_t offset = 0U; offset < cn; offset += 64U) {
						Mul(values[offset], values[offset], broadcast,
							Min(64U, cn - offset), ROWS, tp);
					}
				}
				PipeBarrier<PIPE_V>();
				WaitFlag<HardEvent::MTE3_V>(ev);
				Cast(bf[slot * ELEMS], values, RoundMode::CAST_RINT, ROWS * pn);
				SetFlag<HardEvent::V_MTE3>(ev);
				WaitFlag<HardEvent::V_MTE3>(ev);
				auto dst = og[static_cast<uint64_t>(sub * ROWS) * n + gmCol];
				if (cn % 16U == 0U && n % 16U == 0U && gmCol % 16U == 0U &&
					(n - cn) / 16U <= 65535U) {
					DataCopyParams op{ROWS, static_cast<uint16_t>(cn / 16U),
						static_cast<uint16_t>((pn - cn) / 16U),
						static_cast<uint16_t>((n - cn) / 16U)};
					DataCopy(dst, bf[slot * ELEMS], op);
				} else {
					DataCopyExtParams op{ROWS, cn * 2U, (pn - cn) / 16U, (n - cn) * 2U, 0U};
					DataCopyPad(dst, bf[slot * ELEMS], op);
				}
				SetFlag<HardEvent::MTE3_V>(ev);
			}
			WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
			WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
			WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
			WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
		}
	}
};
}
#endif
