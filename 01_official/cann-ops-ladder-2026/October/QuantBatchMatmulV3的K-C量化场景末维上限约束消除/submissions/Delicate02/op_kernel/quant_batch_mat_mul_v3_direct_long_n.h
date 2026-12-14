#ifndef QUANT_BATCH_MAT_MUL_V3_DIRECT_LONG_N_H
#define QUANT_BATCH_MAT_MUL_V3_DIRECT_LONG_N_H
#include "kernel_operator.h"
#include "quant_batch_mat_mul_v3_raw_long_n_mmad.h"
#include "quant_batch_mat_mul_v3_long_n_mmad.h"

namespace NsQuantBatchMatMulV3 {
// Row-major long-N (M<=128, K<=1024): for M=128, K=1024, stream 512B-aligned
// 512x256 B slabs across 3 L1 slots and sum two L2-resident K-half planes.
template<bool INTERLEAVED_SWEEP = false, uint32_t RING_GROUPS = 1U,
	bool USE_FLOAT_CARRIER = false, bool USE_ATOMIC_DB = false,
	bool USE_NONATOMIC_DB = false, bool BYPASS_OUT_L2 = false>
class QuantBatchMatMulV3DirectLongN {
	static constexpr uint32_t ROWS = 64U, CN = 256U, WN = 512U, ELEMS = ROWS * CN;
	static constexpr uint32_t SCALE_CACHE_ELEMS = 3584U;
	static constexpr uint16_t READY_2K = 4U, FREE_2K = 8U;
	static constexpr uint16_t READY = 9U;
	static_assert(RING_GROUPS == 1U || RING_GROUPS == 2U, "Supported ring groups");
	__aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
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
				groupN = CN;
			}
		} else if (lead256) {
			if (g == 0U) {
				gmCol = firstN;
				groupN = CN;
			} else {
				const uint32_t localCol = CN + (g - 1U) * WN;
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
	__aicore__ inline void Run(GM_ADDR x1, GM_ADDR x2, GM_ADDR scales,
		GM_ADDR tokens, GM_ADDR output, GM_ADDR workspace, AscendC::TPipe* pipe,
		const QuantBatchMatMulV3TilingData* td)
	{
		(void)pipe;
		using namespace AscendC;
		const uint32_t m = td->m, n = td->n, k = td->k;
		const uint32_t singleN = td->matmulTiling.singleCoreN;
		const uint32_t workers = td->matmulTiling.usedCoreNum;
		uint32_t core = GetBlockIdx();
		if ASCEND_IS_AIV { core /= static_cast<uint32_t>(GetTaskRation()); }
		if (core >= workers) { return; }
		const uint32_t firstN = core * singleN;
		const uint32_t blockN = firstN < n ? Min(singleN, n - firstN) : 0U;
		if (blockN == 0U) { return; }
		const bool useWide512 = (m == 128U) && (k == 1024U) &&
			(blockN >= WN) && (blockN % CN == 0U) &&
			(singleN >= (USE_ATOMIC_DB ? RING_GROUPS * WN : RING_GROUPS * 2U * WN));
		const uint32_t sweepSpan = WN * workers;
		const uint32_t fullSweeps = n / sweepSpan;
		const uint32_t remCols = n - fullSweeps * sweepSpan;
		const uint32_t remTiles = remCols / CN;
		const bool sweepMode = INTERLEAVED_SWEEP && useWide512 &&
			(fullSweeps >= 1U) && (remTiles <= workers) && (n % CN == 0U);
		const bool lead256 = !sweepMode && ((firstN % WN) != 0U);
		const uint32_t tailCol = fullSweeps * sweepSpan + core * CN;
		const uint32_t numGroups = sweepMode ?
			(fullSweeps + (core < remTiles ? 1U : 0U)) :
			(lead256 ? (1U + (blockN - CN + WN - 1U) / WN) : ((blockN + WN - 1U) / WN));
		const uint64_t plane = static_cast<uint64_t>(core) * m * singleN;
		GlobalTensor<int8_t> a, b;
		GlobalTensor<int32_t> partial;
		GlobalTensor<float> channelGm, tokenGm;
		GlobalTensor<bfloat16_t> out;
		a.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1), static_cast<uint64_t>(m) * k);
		b.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2), static_cast<uint64_t>(n) * k);
		partial.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace),
			static_cast<uint64_t>(workers) * m * singleN);
		channelGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales), td->scaleLen);
		tokenGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tokens), m);
		out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output), static_cast<uint64_t>(m) * n);
		if constexpr (BYPASS_OUT_L2) {
			if (n % 256U == 0U) {
				out.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
			}
		}
		if ASCEND_IS_AIC {
			QuantBatchMatMulV3RawLongNMmad<false, 1024U, true> engine;
			if (useWide512) {
				engine.template ComputeWide512<RING_GROUPS, USE_FLOAT_CARRIER, USE_ATOMIC_DB>(
					a, b, partial[plane], n, sweepMode,
					core, workers, fullSweeps, tailCol, firstN, blockN, lead256, numGroups,
					READY_2K, FREE_2K);
			} else {
				engine.Compute(a, b[firstN], partial[plane], m, blockN, k, n, CN,
					READY, false, false, 0U, true, false, 0U, 1U);
			}
		}
		if ASCEND_IS_AIV {
			const uint32_t sub = GetSubBlockIdx(), ratio = GetTaskRation();
			const uint32_t rows = m / ratio, firstRow = sub * rows, count = rows * CN;
			if (useWide512) {
				constexpr uint32_t CHUNK_ROWS = 32U, CHUNK_ELEMS = CHUNK_ROWS * CN;
				constexpr uint32_t FULL_OUT_ELEMS = 2U * CHUNK_ELEMS;
				constexpr uint32_t IN_BYTES = 2U * CHUNK_ELEMS * sizeof(int32_t);
				constexpr uint32_t FP_BYTES = CHUNK_ELEMS * sizeof(float);
				constexpr uint32_t OUT_BYTES = 2U * FULL_OUT_ELEMS * sizeof(bfloat16_t);
				constexpr uint32_t META_ELEMS = SCALE_CACHE_ELEMS + ROWS + ROWS * 8U;
				constexpr uint32_t BASE_BYTES = IN_BYTES + FP_BYTES + OUT_BYTES;
				static_assert(BASE_BYTES + META_ELEMS * sizeof(float) <= 192U * 1024U,
					"DB 32-row long-N UB capacity");
				LocalTensor<int32_t> in0(TPosition::VECCALC, 0U, 2U * CHUNK_ELEMS);
				LocalTensor<float> fp(TPosition::VECCALC, IN_BYTES, CHUNK_ELEMS);
				LocalTensor<bfloat16_t> result(TPosition::VECCALC, IN_BYTES + FP_BYTES, 2U * FULL_OUT_ELEMS);
				LocalTensor<float> channel(TPosition::VECCALC, BASE_BYTES, META_ELEMS);
				auto token = channel[SCALE_CACHE_ELEMS];
				auto broadcast = token[ROWS];
				const float scalar = td->scaleLen == 1U ? channelGm.GetValue(0U) : 1.0f;
				const bool alignedOut = (n % 16U == 0U) && ((n - CN) / 16U <= 65535U);
				const uint32_t totalOwnedN = sweepMode ?
					(fullSweeps * WN + (core < remTiles ? CN : 0U)) : blockN;
				const bool prefetchChannel = td->scaleLen != 1U &&
					totalOwnedN <= SCALE_CACHE_ELEMS && (totalOwnedN % 8U == 0U) && (firstN % 8U == 0U);
				DataCopy(token, tokenGm[firstRow], rows);
				if (prefetchChannel) {
					if (sweepMode) {
						uint32_t dstOff = 0U;
						for (uint32_t g = 0U; g < numGroups; ++g) {
							uint32_t gCol = 0U, gN = 0U;
							GroupGeom(g, true, core, workers, fullSweeps, tailCol,
								firstN, blockN, false, gCol, gN);
							DataCopy(channel[dstOff], channelGm[gCol], gN);
							dstOff += gN;
						}
					} else {
						DataCopy(channel, channelGm[firstN], blockN);
					}
				}
				SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
				WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
				Brcb(broadcast, token, rows / 8U, {1, 8});
				PipeBarrier<PIPE_V>();
				SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
				SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
				SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
				SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
				constexpr uint64_t PANEL_ELEMS = static_cast<uint64_t>(128U) * CN;
				uint32_t sweepChOff = 0U, chunkIdx = 0U, panelCount = 0U;
				for (uint32_t g = 0U; g < numGroups; ++g) {
					uint32_t gmGroupCol = 0U, groupN = 0U;
					GroupGeom(g, sweepMode, core, workers, fullSweeps, tailCol,
						firstN, blockN, lead256, gmGroupCol, groupN);
					const uint32_t panels = groupN / CN;
					const uint32_t rSlot = RING_GROUPS == 1U ? 0U : (g & 1U);
					const uint64_t slotBase = plane + static_cast<uint64_t>(rSlot) * 2UL * PANEL_ELEMS;
					const bool hasNextLeft = (g + RING_GROUPS < numGroups);
					bool hasNextRight = false;
					if (g + RING_GROUPS < numGroups) {
						uint32_t ngCol = 0U, ngN = 0U;
						GroupGeom(g + RING_GROUPS, sweepMode, core, workers, fullSweeps, tailCol,
							firstN, blockN, lead256, ngCol, ngN);
						hasNextRight = (ngN == WN);
					}
					for (uint32_t p = 0U; p < panels; ++p, ++panelCount) {
						const uint32_t gmCol = gmGroupCol + p * CN;
						const uint32_t chOff = sweepMode ? (sweepChOff + p * CN) : (gmCol - firstN);
						const bool needFree = (p == 0U) ? hasNextLeft : hasNextRight;
						const uint64_t pOff = static_cast<uint64_t>(p) * PANEL_ELEMS + firstRow * CN;
						const uint32_t outSlot = panelCount & 1U;
						const event_t outEv = static_cast<event_t>(outSlot);
						const uint32_t s0 = chunkIdx & 1U;
						const event_t e0 = static_cast<event_t>(s0);
						CrossCoreWaitFlag<2, PIPE_MTE2>(static_cast<uint16_t>(READY_2K + p));
						WaitFlag<HardEvent::V_MTE2>(e0);
						DataCopy(in0[s0 * CHUNK_ELEMS], partial[slotBase + pOff], CHUNK_ELEMS);
						if (td->scaleLen != 1U && !prefetchChannel) {
							DataCopy(channel[(p & 1U) * CN], channelGm[gmCol], CN);
						}
						SetFlag<HardEvent::MTE2_V>(e0);
						#pragma unroll
						for (uint32_t c = 0U; c < 2U; ++c, ++chunkIdx) {
							const uint32_t slot = chunkIdx & 1U;
							const event_t ev = static_cast<event_t>(slot);
							if (c == 0U) {
								const uint32_t ns = slot ^ 1U;
								const event_t nev = static_cast<event_t>(ns);
								WaitFlag<HardEvent::V_MTE2>(nev);
								DataCopy(in0[ns * CHUNK_ELEMS],
									partial[slotBase + pOff + CHUNK_ELEMS], CHUNK_ELEMS);
								if (needFree) {
									CrossCoreSetFlag<2, PIPE_MTE2>(
										static_cast<uint16_t>(FREE_2K + rSlot * 2U + p));
								}
								SetFlag<HardEvent::MTE2_V>(nev);
							}
							WaitFlag<HardEvent::MTE2_V>(ev);
							Cast(fp, in0[slot * CHUNK_ELEMS], RoundMode::CAST_RINT, CHUNK_ELEMS);
							if (prefetchChannel || td->scaleLen == 1U) {
								SetFlag<HardEvent::V_MTE2>(ev);
							}
							PipeBarrier<PIPE_V>();
							if (td->scaleLen == 1U) {
								Muls(fp, fp, scalar, CHUNK_ELEMS);
							} else {
								auto chTile = prefetchChannel ? channel[chOff] : channel[(p & 1U) * CN];
								BinaryRepeatParams rp{1, 1, 1, CN / 8U, CN / 8U, 0};
								#pragma unroll
								for (uint32_t col = 0U; col < CN; col += 64U) {
									Mul(fp[col], fp[col], chTile[col], 64U, CHUNK_ROWS, rp);
								}
							}
							PipeBarrier<PIPE_V>();
							BinaryRepeatParams rp{1, 1, 0, CN / 8U, CN / 8U, 1};
							auto bcSlice = broadcast[c * CHUNK_ROWS * 8U];
							#pragma unroll
							for (uint32_t col = 0U; col < CN; col += 64U) {
								Mul(fp[col], fp[col], bcSlice, 64U, CHUNK_ROWS, rp);
							}
							PipeBarrier<PIPE_V>();
							if (c == 0U) {
								WaitFlag<HardEvent::MTE3_V>(outEv);
								Cast(result[outSlot * FULL_OUT_ELEMS], fp, RoundMode::CAST_RINT, CHUNK_ELEMS);
								if (!(prefetchChannel || td->scaleLen == 1U)) {
									SetFlag<HardEvent::V_MTE2>(ev);
								}
							} else {
								Cast(result[outSlot * FULL_OUT_ELEMS + CHUNK_ELEMS], fp,
									RoundMode::CAST_RINT, CHUNK_ELEMS);
								if (!(prefetchChannel || td->scaleLen == 1U)) {
									SetFlag<HardEvent::V_MTE2>(ev);
								}
								SetFlag<HardEvent::V_MTE3>(outEv);
								WaitFlag<HardEvent::V_MTE3>(outEv);
								auto dst = out[static_cast<uint64_t>(firstRow) * n + gmCol];
								if (alignedOut && (gmCol % 16U == 0U)) {
									DataCopyParams op{static_cast<uint16_t>(ROWS), CN / 16U, 0U,
										static_cast<uint16_t>((n - CN) / 16U)};
									DataCopy(dst, result[outSlot * FULL_OUT_ELEMS], op);
								} else {
									DataCopyExtParams op{static_cast<uint16_t>(ROWS), CN * 2U, 0U,
										(n - CN) * 2U, 0U};
									DataCopyPad(dst, result[outSlot * FULL_OUT_ELEMS], op);
								}
								SetFlag<HardEvent::MTE3_V>(outEv);
							}
						}
					}
					sweepChOff += groupN;
				}
				WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
				WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
				WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
				WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
				return;
			}
			constexpr uint32_t IN_BYTES = ELEMS * sizeof(int32_t);
			constexpr uint32_t FP_BYTES = ELEMS * sizeof(float);
			constexpr uint32_t OUT_BYTES = ELEMS * sizeof(bfloat16_t);
			constexpr uint32_t META_ELEMS = SCALE_CACHE_ELEMS + ROWS + ROWS * 8U;
			static_assert(IN_BYTES + FP_BYTES + OUT_BYTES + META_ELEMS * sizeof(float) <= 192U * 1024U,
				"UB capacity");
			LocalTensor<int32_t> input(TPosition::VECCALC, 0U, ELEMS);
			LocalTensor<float> fp(TPosition::VECCALC, IN_BYTES, ELEMS);
			LocalTensor<bfloat16_t> result(TPosition::VECCALC, IN_BYTES + FP_BYTES, ELEMS);
			LocalTensor<float> channel(TPosition::VECCALC, IN_BYTES + FP_BYTES + OUT_BYTES, META_ELEMS);
			auto token = channel[SCALE_CACHE_ELEMS];
			auto broadcast = token[ROWS];
			const float scalar = td->scaleLen == 1U ? channelGm.GetValue(0U) : 1.0f;
			const bool alignedOut = (n % 16U == 0U) && ((n - CN) / 16U <= 65535U);
			const bool prefetchChannel = td->scaleLen != 1U &&
				blockN <= SCALE_CACHE_ELEMS && (blockN % 8U == 0U) && (firstN % 8U == 0U);
			DataCopy(token, tokenGm[firstRow], rows);
			if (prefetchChannel) {
				DataCopy(channel, channelGm[firstN], blockN);
			}
			SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
			WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
			Brcb(broadcast, token, rows / 8U, {1, 8});
			PipeBarrier<PIPE_V>();
			SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
			bool outputPending = false;
			{
				const uint32_t nTiles = blockN / CN;
				for (uint32_t tile = 0U; tile < nTiles; ++tile) {
					const uint32_t localCol = tile * CN;
					const uint32_t gmCol = firstN + localCol;
					CrossCoreWaitFlag<2, PIPE_MTE2>(static_cast<uint16_t>(READY + (tile & 1U)));
					WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
					DataCopy(input,
						partial[plane + static_cast<uint64_t>(tile) * CN * m + firstRow * CN],
						count);
					if (td->scaleLen != 1U && !prefetchChannel) {
						DataCopy(channel, channelGm[gmCol], CN);
					}
					SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
					WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
					Cast(fp, input, RoundMode::CAST_RINT, count);
					if (prefetchChannel || td->scaleLen == 1U) {
						SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
					}
					PipeBarrier<PIPE_V>();
					if (td->scaleLen == 1U) {
						Muls(fp, fp, scalar, count);
					} else {
						auto chTile = prefetchChannel ? channel[localCol] : channel;
						BinaryRepeatParams rp{1, 1, 1, CN / 8U, CN / 8U, 0};
						for (uint32_t col = 0U; col < CN; col += 64U) {
							Mul(fp[col], fp[col], chTile[col], 64U, rows, rp);
						}
						if (!prefetchChannel) {
							SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
						}
					}
					PipeBarrier<PIPE_V>();
					BinaryRepeatParams rp{1, 1, 0, CN / 8U, CN / 8U, 1};
					for (uint32_t col = 0U; col < CN; col += 64U) {
						Mul(fp[col], fp[col], broadcast, 64U, rows, rp);
					}
					PipeBarrier<PIPE_V>();
					if (outputPending) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID1); }
					Cast(result, fp, RoundMode::CAST_RINT, count);
					SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
					WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
					auto dst = out[static_cast<uint64_t>(firstRow) * n + gmCol];
					if (alignedOut && (gmCol % 16U == 0U)) {
						DataCopyParams op{static_cast<uint16_t>(rows), CN / 16U, 0U,
							static_cast<uint16_t>((n - CN) / 16U)};
						DataCopy(dst, result, op);
					} else {
						DataCopyExtParams op{static_cast<uint16_t>(rows), CN * 2U, 0U, (n - CN) * 2U, 0U};
						DataCopyPad(dst, result, op);
					}
					SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
					outputPending = true;
				}
			}
			if (outputPending) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID1); }
			WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
		}
	}
};

// Transposed-B long-N (M<=64, K<=512, N%512==0): zero-TPipe odd/even full-M-row
// AIV panels with configurable L2-resident partial ring, per-subblock UB channel
// scale gather, 20-core interleaved 512-col sweep, and selectable 3x128 KiB
// (2-deep MTE2, zero-modulo) vs 4x128 KiB (3-deep MTE2) B loading.
template<bool USE_4SLOT = false, uint32_t FT_RING = 4U, bool CONTIG_BALANCED = false,
	bool USE_FLOAT = false, bool DB_32ROW_AIV = false, bool BYPASS_OUT_L2 = false,
	bool INPLACE_DB_OUT = false, bool ROW_SPLIT_AIV = false, uint32_t TAIL_GRAIN = 512U,
	bool HYBRID_TAIL_SPLIT = false, bool ROTATE_SWEEP = false, bool PAIR_SPLIT_512 = false>
class QuantBatchMatMulV3DirectLongNFt {
	static constexpr uint32_t MAX_ROWS = 64U, CN = 256U, WN = 512U, RING = FT_RING;
	static constexpr uint32_t ELEMS = MAX_ROWS * CN;
	static constexpr uint32_t SCALE_CACHE_ELEMS = 4096U;
	static constexpr uint32_t FULL_SCALE_CACHE_ELEMS = 6656U;
	static constexpr uint16_t FREE = 7U, READY = 9U;
	__aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
	__aicore__ inline void FineTileGeom(uint32_t tIdx, uint32_t core, uint32_t workers,
		uint32_t fullPairs, uint32_t extraFull256, uint32_t fineTailCol, uint32_t fineTailN,
		uint32_t& gmCol, uint32_t& cn)
	{
		if (tIdx < fullPairs * 2U) {
			const uint32_t g = tIdx >> 1U, p = tIdx & 1U;
			const uint32_t lane = ROTATE_SWEEP ? ((core + g * 3U + (g >> 1U)) % workers) : core;
			gmCol = (g * workers + lane) * WN + p * CN;
			cn = CN;
		} else if (tIdx < fullPairs * 2U + extraFull256) {
			const uint32_t e = tIdx - fullPairs * 2U;
			const uint32_t g = fullPairs + e;
			const uint32_t lane = ROTATE_SWEEP ? ((core + g * 3U + (g >> 1U)) % workers) : core;
			gmCol = (fullPairs * 2U + e) * workers * CN + lane * CN;
			cn = CN;
		} else {
			gmCol = fineTailCol;
			cn = fineTailN;
		}
	}
public:
	__aicore__ inline void Run(GM_ADDR x1, GM_ADDR x2, GM_ADDR scales,
		GM_ADDR tokens, GM_ADDR output, GM_ADDR workspace, AscendC::TPipe* pipe,
		const QuantBatchMatMulV3TilingData* td)
	{
		(void)pipe;
		using namespace AscendC;
		const uint32_t m = td->m, n = td->n, k = td->k;
		const uint32_t singleN = td->matmulTiling.singleCoreN;
		const uint32_t workers = td->matmulTiling.usedCoreNum;
		uint32_t core = GetBlockIdx();
		if ASCEND_IS_AIV { core /= static_cast<uint32_t>(GetTaskRation()); }
		if (core >= workers) { return; }
		uint32_t firstN = core * singleN;
		uint32_t blockN = firstN < n ? Min(singleN, n - firstN) : 0U;
		if constexpr (CONTIG_BALANCED) {
			if (workers > 1U && (n % CN == 0U) && (n / CN >= workers)) {
				const uint32_t units = n / CN;
				const uint32_t base = units / workers;
				const uint32_t extra = units % workers;
				const uint32_t candFirst = (core * base + (core < extra ? core : extra)) * CN;
				const uint32_t candBlock = (base + (core < extra ? 1U : 0U)) * CN;
				if (candBlock <= singleN) {
					firstN = candFirst;
					blockN = candBlock;
				}
			}
		} else {
			if (workers > 1U && (n % WN == 0U) && (n / WN >= workers)) {
				const uint32_t units = n / WN;
				const uint32_t base = units / workers;
				const uint32_t extra = units % workers;
				const uint32_t candFirst = (core * base + (core < extra ? core : extra)) * WN;
				const uint32_t candBlock = (base + (core < extra ? 1U : 0U)) * WN;
				if (candBlock <= singleN) {
					firstN = candFirst;
					blockN = candBlock;
				}
			}
		}
		const uint32_t sweepSpan = WN * workers;
		const uint32_t fullSweeps = n / sweepSpan;
		const uint32_t remCols = n - fullSweeps * sweepSpan;
		const uint32_t remGroups = remCols / WN;
		const bool sweepMode = !CONTIG_BALANCED && (m == 64U) && (k == 512U) && (workers > 1U) &&
			(n % WN == 0U) && (fullSweeps >= (USE_4SLOT ? 2U : 1U)) && (remGroups <= workers);
		const uint32_t tailCol = fullSweeps * sweepSpan + core * WN;
		const uint32_t extraFull256 = remCols / (CN * workers);
		const uint32_t remAfter256 = remCols - extraFull256 * CN * workers;
		const uint32_t fineUnits = (TAIL_GRAIN < WN) ? (remAfter256 / TAIL_GRAIN) : 0U;
		const uint32_t fineBase = fineUnits / workers;
		const uint32_t fineExtra = fineUnits % workers;
		const uint32_t fineTailCol = (fullSweeps * 2U + extraFull256) * workers * CN +
			(core * fineBase + (core < fineExtra ? core : fineExtra)) * TAIL_GRAIN;
		const uint32_t fineTailN = (fineBase + (core < fineExtra ? 1U : 0U)) * TAIL_GRAIN;
		const bool useFineTail = (TAIL_GRAIN < WN) && sweepMode &&
			(fineTailN <= CN) && (fineTailN % 64U == 0U);
		const uint32_t nTiles = useFineTail ?
			(fullSweeps * 2U + extraFull256 + (fineTailN > 0U ? 1U : 0U)) :
			(sweepMode ? ((fullSweeps + (core < remGroups ? 1U : 0U)) * 2U) : (blockN / CN));
		if (nTiles == 0U) { return; }
		const bool useRing = (singleN >= RING * CN + 512U);
		const uint64_t ringStride = useRing ?
			(static_cast<uint64_t>(RING) * CN * m + 2048U) :
			static_cast<uint64_t>(singleN) * m;
		const uint64_t plane = static_cast<uint64_t>(core) * ringStride;
		GlobalTensor<int8_t> a, b;
		GlobalTensor<int32_t> partial;
		GlobalTensor<float> channelGm, tokenGm;
		GlobalTensor<bfloat16_t> out;
		a.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1), static_cast<uint64_t>(m) * k);
		b.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2), static_cast<uint64_t>(n) * k);
		if constexpr (!USE_FLOAT) {
			b.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
		}
		partial.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace),
			static_cast<uint64_t>(workers) * ringStride);
		channelGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales), td->scaleLen);
		tokenGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tokens), m);
		out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output), static_cast<uint64_t>(m) * n);
		if constexpr (BYPASS_OUT_L2) {
			if (n % 256U == 0U) {
				out.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
			}
		}
		if ASCEND_IS_AIC {
			QuantBatchMatMulV3LongNMmad<true, 512U, true, true, 3U> engine;
			if constexpr (USE_4SLOT && TAIL_GRAIN < WN) {
				if (useFineTail) {
					engine.template ComputeSweeps4SlotFine<RING, USE_FLOAT, ROTATE_SWEEP>(a, b, partial[plane], nTiles,
						READY, useRing ? FREE : 0U, core, workers, fullSweeps, extraFull256,
						fineTailCol, fineTailN);
					return;
				}
			} else {
				if (useFineTail) {
					engine.template ComputeSweeps3SlotFine<RING, USE_FLOAT, ROTATE_SWEEP>(a, b, partial[plane], nTiles,
						READY, useRing ? FREE : 0U, core, workers, fullSweeps, extraFull256,
						fineTailCol, fineTailN);
					return;
				}
				if (sweepMode) {
					if constexpr (USE_4SLOT) {
						engine.template ComputeSweeps4Slot<RING, USE_FLOAT>(a, b, partial[plane], nTiles * CN,
							READY, useRing ? FREE : 0U, true, core, workers, fullSweeps, tailCol);
					} else {
						engine.template ComputeSweeps3Slot<RING, USE_FLOAT>(a, b, partial[plane], nTiles * CN,
							READY, useRing ? FREE : 0U, true, core, workers, fullSweeps, tailCol);
					}
					return;
				}
				if (m == 64U && k == 512U && nTiles >= 2U) {
					if constexpr (USE_4SLOT) {
						engine.template ComputeSweeps4Slot<RING, USE_FLOAT>(a,
							b[static_cast<uint64_t>(firstN) * k], partial[plane], nTiles * CN,
							READY, useRing ? FREE : 0U, false, core, workers, 0U, 0U);
					} else {
						engine.template ComputeSweeps3Slot<RING, USE_FLOAT>(a,
							b[static_cast<uint64_t>(firstN) * k], partial[plane], nTiles * CN,
							READY, useRing ? FREE : 0U, false, core, workers, 0U, 0U);
					}
					return;
				}
			}
			engine.template Compute<RING>(a, b[static_cast<uint64_t>(firstN) * k],
				partial[plane], m, blockN, k, k, CN, READY,
				false, false, 0U, true, false, useRing ? FREE : 0U);
		}
		if ASCEND_IS_AIV {
			const uint32_t sub = GetSubBlockIdx();
			const uint32_t rows = m, count = rows * CN;
			if constexpr (PAIR_SPLIT_512) {
				if (m == MAX_ROWS && useFineTail && fullSweeps >= 1U) {
					constexpr uint32_t IN_BYTES = ELEMS * sizeof(int32_t);
					constexpr uint32_t OUT512_ELEMS = MAX_ROWS * WN;
					constexpr uint32_t OUT_BYTES = OUT512_ELEMS * sizeof(bfloat16_t);
					constexpr uint32_t META_ELEMS = SCALE_CACHE_ELEMS + MAX_ROWS + MAX_ROWS * 8U;
					static_assert(IN_BYTES + OUT_BYTES + META_ELEMS * sizeof(float) <= 192U * 1024U,
						"Pair-split 64x512 FT UB capacity");
					LocalTensor<int32_t> input(TPosition::VECCALC, 0U, ELEMS);
					LocalTensor<float> fp(TPosition::VECCALC, 0U, ELEMS);
					LocalTensor<bfloat16_t> out512(TPosition::VECCALC, IN_BYTES, OUT512_ELEMS);
					LocalTensor<float> channel(TPosition::VECCALC, IN_BYTES + OUT_BYTES, META_ELEMS);
					auto token = channel[SCALE_CACHE_ELEMS];
					auto broadcast = token[MAX_ROWS];
					const float scalar = td->scaleLen == 1U ? channelGm.GetValue(0U) : 1.0f;
					const uint32_t pairLimit = fullSweeps * 2U;
					const uint32_t ownPairs = (fullSweeps + 1U - sub) / 2U;
					const uint32_t subOwnedN = ownPairs * WN + extraFull256 * CN + fineTailN;
					const bool prefCh = td->scaleLen != 1U && (subOwnedN <= SCALE_CACHE_ELEMS);
					const bool alignedOut = (n % 16U == 0U) && ((n - 64U) / 16U <= 65535U);
					DataCopy(token, tokenGm, MAX_ROWS);
					if (prefCh) {
						uint32_t chOff = 0U;
						for (uint32_t g = sub; g < fullSweeps; g += 2U) {
							const uint32_t lane = ROTATE_SWEEP ? ((core + g * 3U + (g >> 1U)) % workers) : core;
							DataCopy(channel[chOff], channelGm[(g * workers + lane) * WN], WN);
							chOff += WN;
						}
						for (uint32_t lt = pairLimit; lt < nTiles; ++lt) {
							uint32_t gCol = 0U, cn = CN;
							FineTileGeom(lt, core, workers, fullSweeps, extraFull256,
								fineTailCol, fineTailN, gCol, cn);
							DataCopy(channel[chOff], channelGm[gCol], cn);
							chOff += cn;
						}
					}
					SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
					WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
					Brcb(broadcast, token, MAX_ROWS / 8U, {1, 8});
					PipeBarrier<PIPE_V>();
					SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
					SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
					uint32_t chCursor = 0U, pairCol0 = 0U;
					for (uint32_t tile = 0U; tile < nTiles; ++tile) {
						const uint16_t readyEv = static_cast<uint16_t>(READY + (tile & 1U));
						const uint16_t freeEv = static_cast<uint16_t>(FREE + (tile & 1U));
						const bool isPair = (tile < pairLimit);
						if (isPair && (((tile >> 1U) & 1U) != sub)) {
							CrossCoreWaitFlag<2, PIPE_MTE2>(readyEv);
							if (useRing && tile + RING < nTiles) {
								CrossCoreSetFlag<2, PIPE_MTE2>(freeEv);
							}
							continue;
						}
						uint32_t gmCol = 0U, cn = CN;
						FineTileGeom(tile, core, workers, fullSweeps, extraFull256,
							fineTailCol, fineTailN, gmCol, cn);
						const uint32_t tileRows = isPair ? MAX_ROWS : (MAX_ROWS / 2U);
						const uint32_t tileFirstRow = isPair ? 0U : (sub * (MAX_ROWS / 2U));
						const uint32_t tileElems = tileRows * cn;
						const uint64_t tileBase = useRing ?
							(plane + static_cast<uint64_t>(tile & (RING - 1U)) * CN * m) :
							(plane + static_cast<uint64_t>(tile) * CN * m);
						CrossCoreWaitFlag<2, PIPE_MTE2>(readyEv);
						WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
						DataCopy(input, partial[tileBase + static_cast<uint64_t>(tileFirstRow) * cn], tileElems);
						if (useRing && tile + RING < nTiles) {
							CrossCoreSetFlag<2, PIPE_MTE2>(freeEv);
						}
						if (td->scaleLen != 1U && !prefCh) {
							DataCopy(channel, channelGm[gmCol], cn);
						}
						SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
						WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
						Cast(fp, input, RoundMode::CAST_RINT, tileElems);
						PipeBarrier<PIPE_V>();
						if (td->scaleLen == 1U) {
							Muls(fp, fp, scalar, tileElems);
						} else {
							auto chTile = prefCh ? channel[chCursor] : channel;
							BinaryRepeatParams rp{1, 1, 1, static_cast<uint8_t>(cn / 8U),
								static_cast<uint8_t>(cn / 8U), 0};
							for (uint32_t col = 0U; col < cn; col += 64U) {
								Mul(fp[col], fp[col], chTile[col], 64U, tileRows, rp);
							}
						}
						chCursor += cn;
						PipeBarrier<PIPE_V>();
						BinaryRepeatParams rp{1, 1, 0, static_cast<uint8_t>(cn / 8U),
							static_cast<uint8_t>(cn / 8U), 1};
						auto bcSlice = broadcast[tileFirstRow * 8U];
						for (uint32_t col = 0U; col < cn; col += 64U) {
							Mul(fp[col], fp[col], bcSlice, 64U, tileRows, rp);
						}
						PipeBarrier<PIPE_V>();
						if (isPair) {
							const uint32_t halfP = tile & 1U;
							if (halfP == 0U) {
								pairCol0 = gmCol;
								WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
							}
							UnaryRepeatParams crp(1U, 1U, 32U, 32U);
							#pragma unroll
							for (uint32_t col = 0U; col < CN; col += 64U) {
								Cast(out512[halfP * CN + col], fp[col], RoundMode::CAST_RINT,
									64ULL, static_cast<uint8_t>(MAX_ROWS), crp);
							}
							SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
							if (halfP == 1U) {
								SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
								WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
								auto dst = out[pairCol0];
								if (alignedOut && (pairCol0 % 16U == 0U)) {
									DataCopyParams op{static_cast<uint16_t>(MAX_ROWS), static_cast<uint16_t>(WN / 16U),
										0U, static_cast<uint16_t>((n - WN) / 16U)};
									DataCopy(dst, out512, op);
								} else {
									DataCopyExtParams op{static_cast<uint16_t>(MAX_ROWS), WN * 2U, 0U, (n - WN) * 2U, 0U};
									DataCopyPad(dst, out512, op);
								}
								SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
							}
						} else {
							WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
							Cast(out512, fp, RoundMode::CAST_RINT, tileElems);
							SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
							SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
							WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
							auto dst = out[static_cast<uint64_t>(tileFirstRow) * n + gmCol];
							if (alignedOut && (gmCol % 16U == 0U)) {
								DataCopyParams op{static_cast<uint16_t>(tileRows), static_cast<uint16_t>(cn / 16U),
									0U, static_cast<uint16_t>((n - cn) / 16U)};
								DataCopy(dst, out512, op);
							} else {
								DataCopyExtParams op{static_cast<uint16_t>(tileRows), cn * 2U, 0U, (n - cn) * 2U, 0U};
								DataCopyPad(dst, out512, op);
							}
							SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
						}
					}
					WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
					WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
					return;
				}
			}
			const uint32_t subOwnedTiles = (nTiles + 1U - sub) / 2U + (HYBRID_TAIL_SPLIT ? 2U : 0U);
			const bool prefetchChannel = td->scaleLen != 1U &&
				(subOwnedTiles * CN <= SCALE_CACHE_ELEMS) &&
				(useFineTail || sweepMode || (firstN % 8U == 0U));
			constexpr uint32_t IN_BYTES = ELEMS * sizeof(int32_t);
			constexpr uint32_t FP_BYTES = INPLACE_DB_OUT ? 0U : ELEMS * sizeof(float);
			constexpr uint32_t OUT_BYTES = (INPLACE_DB_OUT ? 2U : 1U) * ELEMS * sizeof(bfloat16_t);
			constexpr uint32_t META_ELEMS = SCALE_CACHE_ELEMS + MAX_ROWS + MAX_ROWS * 8U;
			static_assert(IN_BYTES + FP_BYTES + OUT_BYTES + META_ELEMS * sizeof(float) <= 192U * 1024U,
				"Odd/even full-M-row UB capacity");
			LocalTensor<int32_t> input(TPosition::VECCALC, 0U, ELEMS);
			LocalTensor<float> fp(TPosition::VECCALC, INPLACE_DB_OUT ? 0U : IN_BYTES, ELEMS);
			LocalTensor<bfloat16_t> result(TPosition::VECCALC, IN_BYTES + FP_BYTES,
				(INPLACE_DB_OUT ? 2U : 1U) * ELEMS);
			LocalTensor<float> channel(TPosition::VECCALC, IN_BYTES + FP_BYTES + OUT_BYTES, META_ELEMS);
			auto token = channel[SCALE_CACHE_ELEMS];
			auto broadcast = token[MAX_ROWS];
			const float scalar = td->scaleLen == 1U ? channelGm.GetValue(0U) : 1.0f;
			const bool alignedOut = (n % 16U == 0U) && (useFineTail || sweepMode || (firstN % 16U == 0U)) &&
				((n - 64U) / 16U <= 65535U);
			const bool useHybridLast = HYBRID_TAIL_SPLIT && (m == MAX_ROWS) && (nTiles >= 2U);
			const uint32_t splitStart = useHybridLast ? (nTiles - 2U) : nTiles;
			DataCopy(token, tokenGm, rows);
			if (prefetchChannel) {
				uint32_t chOff = 0U;
				for (uint32_t t = sub; t < splitStart; t += 2U) {
					uint32_t gCol = 0U, cn = CN;
					if (useFineTail) {
						FineTileGeom(t, core, workers, fullSweeps, extraFull256,
							fineTailCol, fineTailN, gCol, cn);
					} else {
						const uint32_t g = t >> 1U;
						gCol = sweepMode ?
							((g < fullSweeps ? (g * workers + core) * WN : tailCol) + (t & 1U) * CN) :
							(firstN + t * CN);
					}
					DataCopy(channel[chOff], channelGm[gCol], cn);
					chOff += cn;
				}
				if (useHybridLast) {
					for (uint32_t lt = splitStart; lt < nTiles; ++lt) {
						uint32_t gCol = 0U, cn = CN;
						if (useFineTail) {
							FineTileGeom(lt, core, workers, fullSweeps, extraFull256,
								fineTailCol, fineTailN, gCol, cn);
						} else {
							const uint32_t g = lt >> 1U;
							gCol = sweepMode ?
								((g < fullSweeps ? (g * workers + core) * WN : tailCol) + (lt & 1U) * CN) :
								(firstN + lt * CN);
						}
						DataCopy(channel[chOff], channelGm[gCol], cn);
						chOff += cn;
					}
				}
			}
			SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
			WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
			Brcb(broadcast, token, rows / 8U, {1, 8});
			PipeBarrier<PIPE_V>();
			SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
			if constexpr (INPLACE_DB_OUT) {
				SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
				SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
			}
			bool outputPending = false;
			uint32_t ownIdx = 0U, chCursor = 0U;
			for (uint32_t tile = 0U; tile < nTiles; ++tile) {
				const uint16_t readyEv = static_cast<uint16_t>(READY + (tile & 1U));
				const uint16_t freeEv = static_cast<uint16_t>(FREE + (tile & 1U));
				const bool isHybridLast = useHybridLast && (tile >= splitStart);
				if (!isHybridLast && (tile & 1U) != sub) {
					CrossCoreWaitFlag<2, PIPE_MTE2>(readyEv);
					if (useRing && tile + RING < nTiles) {
						CrossCoreSetFlag<2, PIPE_MTE2>(freeEv);
					}
					continue;
				}
				uint32_t gmCol = 0U, cn = CN;
				if (useFineTail) {
					FineTileGeom(tile, core, workers, fullSweeps, extraFull256,
						fineTailCol, fineTailN, gmCol, cn);
				} else {
					gmCol = sweepMode ?
						(((tile >> 1U) < fullSweeps ? ((tile >> 1U) * workers + core) * WN : tailCol) +
							(tile & 1U) * CN) :
						(firstN + tile * CN);
				}
				const uint32_t tileRows = isHybridLast ? (MAX_ROWS / 2U) : rows;
				const uint32_t tileFirstRow = isHybridLast ? (sub * (MAX_ROWS / 2U)) : 0U;
				const uint32_t tileElems = tileRows * cn;
				const uint64_t tileBase = useRing ?
					(plane + static_cast<uint64_t>(tile & (RING - 1U)) * CN * m) :
					(plane + static_cast<uint64_t>(tile) * CN * m);
				CrossCoreWaitFlag<2, PIPE_MTE2>(readyEv);
				WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
				DataCopy(input, partial[tileBase + static_cast<uint64_t>(tileFirstRow) * cn], tileElems);
				if (useRing && tile + RING < nTiles) {
					CrossCoreSetFlag<2, PIPE_MTE2>(freeEv);
				}
				if (td->scaleLen != 1U && !prefetchChannel) {
					DataCopy(channel, channelGm[gmCol], cn);
				}
				SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
				WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
				Cast(fp, input, RoundMode::CAST_RINT, tileElems);
				if constexpr (!INPLACE_DB_OUT) {
					if (prefetchChannel || td->scaleLen == 1U) {
						SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
					}
				}
				PipeBarrier<PIPE_V>();
				if (td->scaleLen == 1U) {
					Muls(fp, fp, scalar, tileElems);
				} else {
					auto chTile = prefetchChannel ? channel[chCursor] : channel;
					BinaryRepeatParams rp{1, 1, 1, static_cast<uint8_t>(cn / 8U),
						static_cast<uint8_t>(cn / 8U), 0};
					for (uint32_t col = 0U; col < cn; col += 64U) {
						Mul(fp[col], fp[col], chTile[col], 64U, tileRows, rp);
					}
					if constexpr (!INPLACE_DB_OUT) {
						if (!prefetchChannel) {
							SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
						}
					}
				}
				chCursor += cn;
				PipeBarrier<PIPE_V>();
				BinaryRepeatParams rp{1, 1, 0, static_cast<uint8_t>(cn / 8U),
					static_cast<uint8_t>(cn / 8U), 1};
				auto bcSlice = broadcast[tileFirstRow * 8U];
				for (uint32_t col = 0U; col < cn; col += 64U) {
					Mul(fp[col], fp[col], bcSlice, 64U, tileRows, rp);
				}
				PipeBarrier<PIPE_V>();
				const uint32_t outSlot = INPLACE_DB_OUT ? (ownIdx++ & 1U) : 0U;
				const event_t outEv = INPLACE_DB_OUT ? static_cast<event_t>(outSlot) : EVENT_ID1;
				if constexpr (INPLACE_DB_OUT) {
					WaitFlag<HardEvent::MTE3_V>(outEv);
				} else {
					if (outputPending) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID1); }
				}
				auto resSlot = result[outSlot * ELEMS];
				Cast(resSlot, fp, RoundMode::CAST_RINT, tileElems);
				if constexpr (INPLACE_DB_OUT) {
					SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
				}
				SetFlag<HardEvent::V_MTE3>(outEv);
				WaitFlag<HardEvent::V_MTE3>(outEv);
				auto dst = out[static_cast<uint64_t>(tileFirstRow) * n + gmCol];
				if (alignedOut && (gmCol % 16U == 0U)) {
					DataCopyParams op{static_cast<uint16_t>(tileRows), static_cast<uint16_t>(cn / 16U), 0U,
						static_cast<uint16_t>((n - cn) / 16U)};
					DataCopy(dst, resSlot, op);
				} else {
					DataCopyExtParams op{static_cast<uint16_t>(tileRows), cn * 2U, 0U, (n - cn) * 2U, 0U};
					DataCopyPad(dst, resSlot, op);
				}
				SetFlag<HardEvent::MTE3_V>(outEv);
				outputPending = true;
			}
			if constexpr (INPLACE_DB_OUT) {
				WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
				WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
			} else {
				if (outputPending) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID1); }
			}
			WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
		}
	}
};
}
#endif
