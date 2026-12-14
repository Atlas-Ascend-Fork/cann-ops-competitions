#ifndef QUANT_BATCH_MAT_MUL_V3_DIRECT_LONG_M_H
#define QUANT_BATCH_MAT_MUL_V3_DIRECT_LONG_M_H
#include "kernel_operator.h"
#include "quant_batch_mat_mul_v3_direct_long_m_mmad.h"
#include "quant_batch_mat_mul_v3_direct_long_m_full_b_mmad.h"

namespace NsQuantBatchMatMulV3 {
// Long-M direct engines:
// - TRANS_B == true (TT): 1-plane configurable L2 ring with selectable engine:
//   TT_ENGINE=0 (4-slot 512x256), 1 (2-slot 1024x256 atomic K-half),
//   2 (8-slot 512x128 7-deep MTE2); OPT_FLAG selects float vs half carrier on A.
// - TRANS_B == false (TF): 3-slot 512x256 engine with optional private atomic
//   K-half merge (TF_ATOMIC_DB) or 2-plane double-buffered 64-row AIV
//   (TF_NONATOMIC_DB); OPT_FLAG selects float vs half carrier on A.
template<bool TRANS_B, bool OPT_FLAG = true, uint32_t TT_RING = 4U, uint32_t TT_ENGINE = 0U,
	bool TF_ATOMIC_DB = false, bool TF_NONATOMIC_DB = false, bool BYPASS_OUT_L2 = false,
	uint32_t TF_RING_GROUPS = 1U>
class QuantBatchMatMulV3DirectLongM {
	static constexpr uint32_t TM = 256U, WM_TT = (TT_ENGINE == 1U) ? 1024U : 512U;
	static constexpr uint32_t WM_TF = 512U, RING = TT_RING;
	static constexpr uint32_t NC = TRANS_B ? 64U : 128U;
	static constexpr uint32_t ROWS = TRANS_B ? 128U : 64U;
	static constexpr uint32_t ELEMS = ROWS * NC;
	static constexpr uint64_t TF_PANEL_ELEMS = static_cast<uint64_t>(TM) * 128U;
	static constexpr uint16_t READY_2K = 4U, FREE_2K = 8U;
	static constexpr uint16_t FREE = 7U, READY = 9U;
	static_assert(TF_RING_GROUPS == 1U || TF_RING_GROUPS == 2U, "Supported TF ring groups");
	__aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
	__aicore__ inline void TfGroupGeom(uint32_t g, bool sweepMode, uint32_t core,
		uint32_t workers, uint32_t fullSweeps, uint32_t tailRow,
		uint32_t firstM, uint32_t blockM, bool lead256,
		uint32_t& gmRow, uint32_t& groupM)
	{
		if (sweepMode) {
			if (g < fullSweeps) {
				const uint32_t lane = (core + g * 3U) % workers;
				gmRow = (g * workers + lane) * WM_TF;
				groupM = WM_TF;
			} else {
				gmRow = tailRow;
				groupM = TM;
			}
		} else if (lead256) {
			if (g == 0U) {
				gmRow = firstM;
				groupM = TM;
			} else {
				const uint32_t localRow = TM + (g - 1U) * WM_TF;
				gmRow = firstM + localRow;
				groupM = Min(WM_TF, blockM - localRow);
			}
		} else {
			const uint32_t localRow = g * WM_TF;
			gmRow = firstM + localRow;
			groupM = Min(WM_TF, blockM - localRow);
		}
	}
	__aicore__ inline void LoadTtTile(uint32_t slot, uint32_t t, uint32_t tilesPerSweep,
		uint32_t sweepW, uint32_t totalTiles, uint32_t core, uint32_t workers,
		uint32_t fullSweeps, uint32_t tailStart, uint32_t tailM, uint32_t n,
		uint32_t sub, uint32_t ratio, uint64_t plane,
		AscendC::LocalTensor<int32_t> input, AscendC::LocalTensor<float> token,
		AscendC::GlobalTensor<int32_t> partial, AscendC::GlobalTensor<float> tokenGm)
	{
		using namespace AscendC;
		const event_t ev = static_cast<event_t>(slot);
		const uint32_t g = t / tilesPerSweep;
		const uint32_t mi = (t % tilesPerSweep) * TM;
		const uint32_t lane = (core + g * 3U) % workers;
		const uint32_t gStart = g < fullSweeps ? (g * workers + lane) * sweepW : tailStart;
		const uint32_t groupM = g < fullSweeps ? sweepW : tailM;
		const uint32_t cm = Min(TM, groupM - mi);
		const uint32_t subRows = cm / ratio;
		const uint32_t subStart = sub * subRows;
		const uint64_t ringBase = plane + static_cast<uint64_t>(t & (RING - 1U)) * TM * n;
		CrossCoreWaitFlag<2, PIPE_MTE2>(static_cast<uint16_t>(READY + (t & 1U)));
		WaitFlag<HardEvent::V_MTE2>(ev);
		DataCopy(input[slot * ELEMS], partial[ringBase + static_cast<uint64_t>(subStart) * n],
			subRows * n);
		if (t + RING < totalTiles) {
			CrossCoreSetFlag<2, PIPE_MTE2>(static_cast<uint16_t>(FREE + (t & 1U)));
		}
		DataCopy(token[slot * ROWS], tokenGm[gStart + mi + subStart], subRows);
		SetFlag<HardEvent::MTE2_V>(ev);
	}
public:
	__aicore__ inline void Run(GM_ADDR x1, GM_ADDR x2, GM_ADDR scales,
		GM_ADDR tokens, GM_ADDR output, GM_ADDR workspace, AscendC::TPipe* pipe,
		const QuantBatchMatMulV3TilingData* td)
	{
		(void)pipe;
		using namespace AscendC;
		const uint32_t m = td->m, n = td->n, k = td->k;
		const uint32_t singleM = td->matmulTiling.singleCoreM;
		const uint32_t workers = td->matmulTiling.usedCoreNum;
		uint32_t core = GetBlockIdx();
		if ASCEND_IS_AIV { core /= static_cast<uint32_t>(GetTaskRation()); }
		if (core >= workers) { return; }
		if constexpr (TRANS_B) {
			const uint64_t ringElems = static_cast<uint64_t>(RING) * TM * n;
			const uint64_t ringStride = ringElems + 2048U;
			const bool ringFits = (static_cast<uint64_t>(singleM) * n + 2048U >= ringStride);
			const bool useFastEngine = (k == 512U) && (m >= WM_TT * workers) && ringFits;
			const uint32_t sweepW = useFastEngine ? WM_TT : 512U;
			const uint32_t sweepSpan = sweepW * workers;
			const uint32_t fullSweeps = m / sweepSpan;
			const uint32_t fullSweepRows = fullSweeps * sweepSpan;
			const uint32_t remRows = m - fullSweepRows;
			const uint32_t remChunks = remRows / 32U;
			const uint32_t remBase = remChunks / workers;
			const uint32_t remExtra = remChunks % workers;
			const uint32_t tailStart = fullSweepRows +
				(core * remBase + (core < remExtra ? core : remExtra)) * 32U;
			const uint32_t tailM = (remBase + (core < remExtra ? 1U : 0U)) * 32U;
			const uint32_t numGroups = fullSweeps + (tailM > 0U ? 1U : 0U);
			if (numGroups == 0U) { return; }
			const uint64_t plane = static_cast<uint64_t>(core) * ringStride;
			GlobalTensor<int8_t> a, b;
			GlobalTensor<int32_t> partial;
			GlobalTensor<float> channelGm, tokenGm;
			GlobalTensor<bfloat16_t> out;
			a.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1), static_cast<uint64_t>(m) * k);
			b.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2), static_cast<uint64_t>(n) * k);
			partial.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace),
				static_cast<uint64_t>(workers) * ringStride);
			channelGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales), td->scaleLen);
			tokenGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tokens), m);
			out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output), static_cast<uint64_t>(m) * n);
			if constexpr (BYPASS_OUT_L2) {
				if ((static_cast<uint64_t>(m) * n * sizeof(bfloat16_t)) >= 4UL * 1024UL * 1024UL &&
					(n * sizeof(bfloat16_t) * 4U) % 512U == 0U) {
					out.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
				}
			}
			if ASCEND_IS_AIC {
				QuantBatchMatMulV3DirectLongMFullBMmad engine;
				if (useFastEngine) {
					if constexpr (TT_ENGINE == 3U) {
						engine.template ComputeSweeps4Slot512<RING, OPT_FLAG>(a, b, partial[plane], core, workers,
							fullSweeps, tailStart, tailM, n, m, k, n, false, READY, FREE);
					} else {
						engine.template ComputeSweeps8Slot512<RING, OPT_FLAG>(a, b, partial[plane], core, workers,
							fullSweeps, tailStart, tailM, n, m, k, n, false, READY, FREE);
					}
				} else {
					engine.template ComputeSweeps<RING, OPT_FLAG>(a, b, partial[plane], core, workers,
						fullSweeps, tailStart, tailM, n, k, m, k, n, false, READY, FREE);
				}
			}
			if ASCEND_IS_AIV {
				constexpr uint32_t IN_BYTES = 2U * ELEMS * sizeof(int32_t);
				constexpr uint32_t FP_BYTES = ELEMS * sizeof(float);
				constexpr uint32_t OUT_BYTES = 2U * ELEMS * sizeof(bfloat16_t);
				constexpr uint32_t CH_BYTES = NC * sizeof(float);
				constexpr uint32_t TOK_BYTES = 2U * ROWS * sizeof(float);
				constexpr uint32_t BC_BYTES = ROWS * 8U * sizeof(float);
				static_assert(IN_BYTES + FP_BYTES + OUT_BYTES + CH_BYTES + TOK_BYTES + BC_BYTES <= 192U * 1024U,
					"UB capacity");
				LocalTensor<int32_t> input(TPosition::VECCALC, 0U, 2U * ELEMS);
				LocalTensor<float> fp(TPosition::VECCALC, IN_BYTES, ELEMS);
				LocalTensor<bfloat16_t> result(TPosition::VECCALC, IN_BYTES + FP_BYTES, 2U * ELEMS);
				LocalTensor<float> channel(TPosition::VECCALC, IN_BYTES + FP_BYTES + OUT_BYTES, NC);
				LocalTensor<float> token(TPosition::VECCALC, IN_BYTES + FP_BYTES + OUT_BYTES + CH_BYTES, 2U * ROWS);
				LocalTensor<float> broadcast(TPosition::VECCALC,
					IN_BYTES + FP_BYTES + OUT_BYTES + CH_BYTES + TOK_BYTES, ROWS * 8U);
				const uint32_t sub = GetSubBlockIdx(), ratio = GetTaskRation();
				const uint32_t tilesPerSweep = sweepW / TM;
				const uint32_t totalTiles = fullSweeps * tilesPerSweep +
					(tailM > 0U ? (tailM + TM - 1U) / TM : 0U);
				const float scalar = td->scaleLen == 1U ? channelGm.GetValue(0U) : 1.0f;
				if (td->scaleLen != 1U) {
					DataCopy(channel, channelGm, n);
					SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
					WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
				}
				SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
				SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
				SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
				SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
				LoadTtTile(0U, 0U, tilesPerSweep, sweepW, totalTiles, core, workers,
					fullSweeps, tailStart, tailM, n, sub, ratio, plane, input, token, partial, tokenGm);
				for (uint32_t t = 0U; t < totalTiles; ++t) {
					const uint32_t slot = t & 1U;
					const event_t ev = static_cast<event_t>(slot);
					if (t + 1U < totalTiles) {
						LoadTtTile(slot ^ 1U, t + 1U, tilesPerSweep, sweepW, totalTiles, core, workers,
							fullSweeps, tailStart, tailM, n, sub, ratio, plane, input, token, partial, tokenGm);
					}
					const uint32_t g = t / tilesPerSweep;
					const uint32_t mi = (t % tilesPerSweep) * TM;
					const uint32_t lane = (core + g * 3U) % workers;
					const uint32_t gStart = g < fullSweeps ? (g * workers + lane) * sweepW : tailStart;
					const uint32_t groupM = g < fullSweeps ? sweepW : tailM;
					const uint32_t cm = Min(TM, groupM - mi);
					const uint32_t subRows = cm / ratio;
					const uint32_t subStart = sub * subRows;
					const uint32_t count = subRows * n;
					WaitFlag<HardEvent::MTE2_V>(ev);
					Brcb(broadcast, token[slot * ROWS], subRows / 8U, {1, 8});
					Cast(fp, input[slot * ELEMS], RoundMode::CAST_RINT, count);
					SetFlag<HardEvent::V_MTE2>(ev);
					PipeBarrier<PIPE_V>();
					if (td->scaleLen == 1U) {
						Muls(fp, fp, scalar, count);
					} else {
						BinaryRepeatParams p{1, 1, 1, static_cast<uint8_t>(n / 8U),
							static_cast<uint8_t>(n / 8U), 0};
						for (uint32_t col = 0U; col < n; col += 64U) {
							Mul(fp[col], fp[col], channel[col], Min(64U, n - col), subRows, p);
						}
					}
					PipeBarrier<PIPE_V>();
					BinaryRepeatParams tp{1, 1, 0, static_cast<uint8_t>(n / 8U),
						static_cast<uint8_t>(n / 8U), 1};
					for (uint32_t col = 0U; col < n; col += 64U) {
						Mul(fp[col], fp[col], broadcast, Min(64U, n - col), subRows, tp);
					}
					PipeBarrier<PIPE_V>();
					WaitFlag<HardEvent::MTE3_V>(ev);
					Cast(result[slot * ELEMS], fp, RoundMode::CAST_RINT, count);
					SetFlag<HardEvent::V_MTE3>(ev);
					WaitFlag<HardEvent::V_MTE3>(ev);
					DataCopy(out[static_cast<uint64_t>(gStart + mi + subStart) * n],
						result[slot * ELEMS], count);
					SetFlag<HardEvent::MTE3_V>(ev);
				}
				WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
				WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
				WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
				WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
			}
			return;
		}
		// TF path (TRANS_B == false): 512B-aligned 3-slot wide-M 2-half-K engine
		// with single-shot 128-row AIV (isomorphic to the row-major long-N engine).
		const uint32_t firstM = core * singleM;
		const uint32_t blockM = firstM < m ? Min(singleM, m - firstM) : 0U;
		const uint32_t sweepSpan = WM_TF * workers;
		const uint32_t fullSweeps = m / sweepSpan;
		const uint32_t remRows = m - fullSweeps * sweepSpan;
		const uint32_t remTiles = remRows / TM;
		const uint64_t tfRingStride = (TF_ATOMIC_DB ? 4UL : (4UL * TF_RING_GROUPS)) * TF_PANEL_ELEMS + 2048U;
		const bool sweepEligible = (n == 128U) && (k == 1024U) &&
			(m % TM == 0U) && (fullSweeps >= 1U) && (remTiles <= workers) &&
			(static_cast<uint64_t>(singleM) * n >= tfRingStride);
		const bool contigWideEligible = !sweepEligible && (n == 128U) && (k == 1024U) &&
			(blockM >= WM_TF) && (blockM % TM == 0U) &&
			(static_cast<uint64_t>(singleM) * n >= tfRingStride);
		const bool useWide512 = sweepEligible || contigWideEligible;
		const bool sweepMode = sweepEligible;
		const bool lead256 = !sweepMode && ((firstM % WM_TF) != 0U);
		const uint32_t tailRow = fullSweeps * sweepSpan + core * TM;
		const uint32_t numGroups = sweepMode ?
			(fullSweeps + (core < remTiles ? 1U : 0U)) :
			(useWide512 ?
				(lead256 ? (1U + (blockM - TM + WM_TF - 1U) / WM_TF) : ((blockM + WM_TF - 1U) / WM_TF)) : 0U);
		if (useWide512 ? (numGroups == 0U) : (blockM == 0U)) { return; }
		const uint64_t stridePerCore = useWide512 ? tfRingStride : (static_cast<uint64_t>(singleM) * n);
		const uint64_t plane = static_cast<uint64_t>(core) * stridePerCore;
		GlobalTensor<int8_t> a, b;
		GlobalTensor<int32_t> partial;
		GlobalTensor<float> channelGm, tokenGm;
		GlobalTensor<bfloat16_t> out;
		a.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1), static_cast<uint64_t>(m) * k);
		b.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2), static_cast<uint64_t>(n) * k);
		partial.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace),
			static_cast<uint64_t>(workers) * stridePerCore);
		channelGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales), td->scaleLen);
		tokenGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tokens), m);
		out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output), static_cast<uint64_t>(m) * n);
		if constexpr (BYPASS_OUT_L2) {
			if ((static_cast<uint64_t>(m) * n * sizeof(bfloat16_t)) >= 4UL * 1024UL * 1024UL &&
				(n * sizeof(bfloat16_t) * 2U) % 512U == 0U) {
				out.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
			}
		}
		if ASCEND_IS_AIC {
			QuantBatchMatMulV3DirectLongMMmad<false> engine;
			if (useWide512) {
				engine.template ComputeWide512<OPT_FLAG, TF_ATOMIC_DB, TF_RING_GROUPS>(
					a, b, partial[plane], m, sweepMode,
					core, workers, fullSweeps, tailRow, firstM, blockM, lead256, numGroups,
					READY_2K, FREE_2K);
			} else {
				engine.Compute(a[firstM], b, partial[plane], blockM, n, k,
					m, n, n, false, READY);
			}
		}
		if ASCEND_IS_AIV {
			if (useWide512) {
				if constexpr (TF_ATOMIC_DB) {
					constexpr uint32_t CHUNK_ROWS = 64U, CHUNK_ELEMS = CHUNK_ROWS * NC;
					constexpr uint32_t FULL_OUT_ELEMS = 2U * CHUNK_ELEMS;
					constexpr uint32_t IN_BYTES = 2U * CHUNK_ELEMS * sizeof(int32_t);
					constexpr uint32_t FP_BYTES = CHUNK_ELEMS * sizeof(float);
					constexpr uint32_t OUT_BYTES = 2U * FULL_OUT_ELEMS * sizeof(bfloat16_t);
					constexpr uint32_t CH_BYTES = NC * sizeof(float);
					constexpr uint32_t TOK_BYTES = 2U * CHUNK_ROWS * sizeof(float);
					constexpr uint32_t BC_BYTES = CHUNK_ROWS * 8U * sizeof(float);
					static_assert(IN_BYTES + FP_BYTES + OUT_BYTES + CH_BYTES + TOK_BYTES + BC_BYTES <= 192U * 1024U,
						"Atomic 64-row DB + 128-row coalesced MTE3 TF UB capacity");
					LocalTensor<int32_t> input(TPosition::VECCALC, 0U, 2U * CHUNK_ELEMS);
					LocalTensor<float> fp(TPosition::VECCALC, IN_BYTES, CHUNK_ELEMS);
					LocalTensor<bfloat16_t> result(TPosition::VECCALC, IN_BYTES + FP_BYTES, 2U * FULL_OUT_ELEMS);
					LocalTensor<float> channel(TPosition::VECCALC, IN_BYTES + FP_BYTES + OUT_BYTES, NC);
					LocalTensor<float> token(TPosition::VECCALC, IN_BYTES + FP_BYTES + OUT_BYTES + CH_BYTES,
						2U * CHUNK_ROWS);
					LocalTensor<float> broadcast(TPosition::VECCALC,
						IN_BYTES + FP_BYTES + OUT_BYTES + CH_BYTES + TOK_BYTES, CHUNK_ROWS * 8U);
					const uint32_t sub = GetSubBlockIdx();
					const uint32_t subStart = sub * 128U;
					const float scalar = td->scaleLen == 1U ? channelGm.GetValue(0U) : 1.0f;
					if (td->scaleLen != 1U) {
						DataCopy(channel, channelGm, NC);
						SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
						WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
					}
					SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
					SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
					SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
					SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
					uint32_t chunkIdx = 0U, panelIdx = 0U;
					for (uint32_t g = 0U; g < numGroups; ++g) {
						uint32_t gmGroupRow = 0U, groupM = 0U;
						TfGroupGeom(g, sweepMode, core, workers, fullSweeps, tailRow,
							firstM, blockM, lead256, gmGroupRow, groupM);
						const uint32_t panels = groupM / TM;
						const uint32_t rSlot = g & 1U;
						const uint64_t slotBase = plane + static_cast<uint64_t>(rSlot) * 2UL * TF_PANEL_ELEMS;
						const bool hasNextLeft = (g + 2U < numGroups);
						bool hasNextRight = false;
						if (g + 2U < numGroups) {
							uint32_t ngR = 0U, ngM = 0U;
							TfGroupGeom(g + 2U, sweepMode, core, workers, fullSweeps, tailRow,
								firstM, blockM, lead256, ngR, ngM);
							hasNextRight = (ngM == WM_TF);
						}
						for (uint32_t p = 0U; p < panels; ++p, ++panelIdx) {
							const uint32_t gmPanelRow = gmGroupRow + p * TM + subStart;
							const bool needFree = (p == 0U) ? hasNextLeft : hasNextRight;
							const uint16_t readyEv = static_cast<uint16_t>(READY_2K + p);
							const uint16_t freeEv = static_cast<uint16_t>(FREE_2K + rSlot * 2U + p);
							const uint64_t pBase = slotBase + static_cast<uint64_t>(p) * TF_PANEL_ELEMS +
								static_cast<uint64_t>(subStart) * NC;
							const uint32_t outSlot = panelIdx & 1U;
							const event_t outEv = static_cast<event_t>(outSlot);
							const uint32_t s0 = chunkIdx & 1U;
							const event_t e0 = static_cast<event_t>(s0);
							CrossCoreWaitFlag<2, PIPE_MTE2>(readyEv);
							WaitFlag<HardEvent::V_MTE2>(e0);
							DataCopy(input[s0 * CHUNK_ELEMS], partial[pBase], CHUNK_ELEMS);
							DataCopy(token[s0 * CHUNK_ROWS], tokenGm[gmPanelRow], CHUNK_ROWS);
							SetFlag<HardEvent::MTE2_V>(e0);
							#pragma unroll
							for (uint32_t c = 0U; c < 2U; ++c, ++chunkIdx) {
								const uint32_t slot = chunkIdx & 1U;
								const event_t ev = static_cast<event_t>(slot);
								if (c == 0U) {
									const uint32_t ns = slot ^ 1U;
									const event_t nev = static_cast<event_t>(ns);
									WaitFlag<HardEvent::V_MTE2>(nev);
									DataCopy(input[ns * CHUNK_ELEMS], partial[pBase + CHUNK_ELEMS], CHUNK_ELEMS);
									if (needFree) {
										CrossCoreSetFlag<2, PIPE_MTE2>(freeEv);
									}
									DataCopy(token[ns * CHUNK_ROWS], tokenGm[gmPanelRow + CHUNK_ROWS], CHUNK_ROWS);
									SetFlag<HardEvent::MTE2_V>(nev);
								}
								WaitFlag<HardEvent::MTE2_V>(ev);
								Brcb(broadcast, token[slot * CHUNK_ROWS], CHUNK_ROWS / 8U, {1, 8});
								Cast(fp, input[slot * CHUNK_ELEMS], RoundMode::CAST_RINT, CHUNK_ELEMS);
								SetFlag<HardEvent::V_MTE2>(ev);
								PipeBarrier<PIPE_V>();
								if (td->scaleLen == 1U) {
									Muls(fp, fp, scalar, CHUNK_ELEMS);
								} else {
									BinaryRepeatParams rp{1, 1, 1, NC / 8U, NC / 8U, 0};
									Mul(fp[0U], fp[0U], channel[0U], 64U, CHUNK_ROWS, rp);
									Mul(fp[64U], fp[64U], channel[64U], 64U, CHUNK_ROWS, rp);
								}
								PipeBarrier<PIPE_V>();
								BinaryRepeatParams tp{1, 1, 0, NC / 8U, NC / 8U, 1};
								Mul(fp[0U], fp[0U], broadcast, 64U, CHUNK_ROWS, tp);
								Mul(fp[64U], fp[64U], broadcast, 64U, CHUNK_ROWS, tp);
								PipeBarrier<PIPE_V>();
								if (c == 0U) {
									WaitFlag<HardEvent::MTE3_V>(outEv);
									Cast(result[outSlot * FULL_OUT_ELEMS], fp, RoundMode::CAST_RINT, CHUNK_ELEMS);
								} else {
									Cast(result[outSlot * FULL_OUT_ELEMS + CHUNK_ELEMS], fp,
										RoundMode::CAST_RINT, CHUNK_ELEMS);
									SetFlag<HardEvent::V_MTE3>(outEv);
									WaitFlag<HardEvent::V_MTE3>(outEv);
									DataCopy(out[static_cast<uint64_t>(gmPanelRow) * NC],
										result[outSlot * FULL_OUT_ELEMS], FULL_OUT_ELEMS);
									SetFlag<HardEvent::MTE3_V>(outEv);
								}
							}
						}
					}
					WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
					WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
					WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
					WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
					return;
				}
			}
			constexpr uint32_t IN_BYTES = 2U * ELEMS * sizeof(int32_t);
			constexpr uint32_t FP_BYTES = ELEMS * sizeof(float);
			constexpr uint32_t OUT_BYTES = 2U * ELEMS * sizeof(bfloat16_t);
			constexpr uint32_t CH_BYTES = NC * sizeof(float);
			constexpr uint32_t TOK_BYTES = 2U * ROWS * sizeof(float);
			constexpr uint32_t BC_BYTES = ROWS * 8U * sizeof(float);
			static_assert(IN_BYTES + FP_BYTES + OUT_BYTES + CH_BYTES + TOK_BYTES + BC_BYTES <= 192U * 1024U,
				"UB capacity");
			LocalTensor<int32_t> input(TPosition::VECCALC, 0U, 2U * ELEMS);
			LocalTensor<float> fp(TPosition::VECCALC, IN_BYTES, ELEMS);
			LocalTensor<bfloat16_t> result(TPosition::VECCALC, IN_BYTES + FP_BYTES, 2U * ELEMS);
			LocalTensor<float> channel(TPosition::VECCALC, IN_BYTES + FP_BYTES + OUT_BYTES, NC);
			LocalTensor<float> token(TPosition::VECCALC, IN_BYTES + FP_BYTES + OUT_BYTES + CH_BYTES, 2U * ROWS);
			LocalTensor<float> broadcast(TPosition::VECCALC,
				IN_BYTES + FP_BYTES + OUT_BYTES + CH_BYTES + TOK_BYTES, ROWS * 8U);
			const uint32_t sub = GetSubBlockIdx(), ratio = GetTaskRation();
			const float scalar = td->scaleLen == 1U ? channelGm.GetValue(0U) : 1.0f;
			if (td->scaleLen != 1U) {
				DataCopy(channel, channelGm, n);
				SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
				WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
			}
			SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
			SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
			SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
			SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
			uint32_t subTile = 0U;
			for (uint32_t offset = 0U, tile = 0U; offset < blockM; offset += TM, ++tile) {
				CrossCoreWaitFlag<2, PIPE_MTE2>(static_cast<uint16_t>(READY + (tile & 1U)));
				const uint32_t tileRows = Min(TM, blockM - offset);
				const uint32_t subRows = tileRows / ratio;
				const uint32_t subStart = sub * subRows;
				const uint64_t tileBase = plane + static_cast<uint64_t>(offset) * n;
				const uint32_t chunks = (subRows + ROWS - 1U) / ROWS;
				{
					const uint32_t s0 = subTile & 1U;
					const event_t e0 = static_cast<event_t>(s0);
					const uint32_t r0 = Min(ROWS, subRows);
					WaitFlag<HardEvent::V_MTE2>(e0);
					DataCopy(input[s0 * ELEMS], partial[tileBase + static_cast<uint64_t>(subStart) * n], r0 * n);
					DataCopy(token[s0 * ROWS], tokenGm[firstM + offset + subStart], r0);
					SetFlag<HardEvent::MTE2_V>(e0);
				}
				for (uint32_t c = 0U; c < chunks; ++c, ++subTile) {
					const uint32_t slot = subTile & 1U;
					const event_t ev = static_cast<event_t>(slot);
					const uint32_t row = c * ROWS;
					const uint32_t curRows = Min(ROWS, subRows - row);
					const uint32_t count = curRows * n;
					if (c + 1U < chunks) {
						const uint32_t nextSlot = slot ^ 1U;
						const event_t nextEv = static_cast<event_t>(nextSlot);
						const uint32_t nextRow = row + ROWS;
						const uint32_t nextRows = Min(ROWS, subRows - nextRow);
						WaitFlag<HardEvent::V_MTE2>(nextEv);
						DataCopy(input[nextSlot * ELEMS],
							partial[tileBase + static_cast<uint64_t>(subStart + nextRow) * n], nextRows * n);
						DataCopy(token[nextSlot * ROWS], tokenGm[firstM + offset + subStart + nextRow], nextRows);
						SetFlag<HardEvent::MTE2_V>(nextEv);
					}
					WaitFlag<HardEvent::MTE2_V>(ev);
					Brcb(broadcast, token[slot * ROWS], curRows / 8U, {1, 8});
					Cast(fp, input[slot * ELEMS], RoundMode::CAST_RINT, count);
					SetFlag<HardEvent::V_MTE2>(ev);
					PipeBarrier<PIPE_V>();
					if (td->scaleLen == 1U) {
						Muls(fp, fp, scalar, count);
					} else {
						BinaryRepeatParams p{1, 1, 1, static_cast<uint8_t>(n / 8U),
							static_cast<uint8_t>(n / 8U), 0};
						for (uint32_t col = 0U; col < n; col += 64U) {
							Mul(fp[col], fp[col], channel[col], Min(64U, n - col), curRows, p);
						}
					}
					PipeBarrier<PIPE_V>();
					BinaryRepeatParams tp{1, 1, 0, static_cast<uint8_t>(n / 8U),
						static_cast<uint8_t>(n / 8U), 1};
					for (uint32_t col = 0U; col < n; col += 64U) {
						Mul(fp[col], fp[col], broadcast, Min(64U, n - col), curRows, tp);
					}
					PipeBarrier<PIPE_V>();
					WaitFlag<HardEvent::MTE3_V>(ev);
					Cast(result[slot * ELEMS], fp, RoundMode::CAST_RINT, count);
					SetFlag<HardEvent::V_MTE3>(ev);
					WaitFlag<HardEvent::V_MTE3>(ev);
					DataCopy(out[static_cast<uint64_t>(firstM + offset + subStart + row) * n],
						result[slot * ELEMS], count);
					SetFlag<HardEvent::MTE3_V>(ev);
				}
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
