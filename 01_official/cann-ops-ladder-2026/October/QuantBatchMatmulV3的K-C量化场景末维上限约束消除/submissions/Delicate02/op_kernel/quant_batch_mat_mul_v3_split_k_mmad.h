#ifndef QUANT_BATCH_MAT_MUL_V3_SPLIT_K_MMAD_H
#define QUANT_BATCH_MAT_MUL_V3_SPLIT_K_MMAD_H

#include "kernel_operator.h"

namespace NsQuantBatchMatMulV3 {

constexpr uint32_t QBM_SPLIT_PACK_STAGE_K = 2048U;

// Unique per-stage readiness avoids overwriting an unconsumed event. The
// bounded producer has at most8 stages;4 is output-ready and11..14 are SDK-owned.
__aicore__ inline uint16_t QbmNzBReadyFlag(uint32_t stage)
{
	return static_cast<uint16_t>(stage < 3U ? 8U + stage : (stage == 3U ? 15U : stage - 4U));
}

// One complete aligned output tile per split-K worker. Stream 1024-wide K
// slabs through two L1 slots and 256-wide operands through two L0 slots.
// All M rows share each B slab; no M-tile loop reloads B from GM.
template<bool TRANS_A = false, bool TRANS_B = false, uint32_t M_CAP = 128, uint32_t N_CAP = 128,
	bool SINGLE_COLUMN_B = false, bool NZ_STAGE_B = false, bool FT_FULL_RAW_B = false,
	bool TILE_MAJOR_C = false, bool RETILE_RAW_B = false, bool WIDE_A_L1 = false>
class QuantBatchMatMulV3SplitKMmad {
	static constexpr uint32_t QBM_SPLIT_PACK_STAGE_K = NZ_STAGE_B ?
		1024U : NsQuantBatchMatMulV3::QBM_SPLIT_PACK_STAGE_K;
	static constexpr uint32_t MAX_M = M_CAP, MAX_N = N_CAP;
	// The bounded row-major B tile reserves only its public N capacity in L1.
	// Keep the original L0 slot spacing and C allocation for this experiment.
	static constexpr bool NARROW_L1 = !TRANS_A && !TRANS_B && !SINGLE_COLUMN_B &&
		!NZ_STAGE_B && MAX_M == 128U && MAX_N == 64U;
	static constexpr bool NARROW_TF_L1 = TRANS_A && !TRANS_B && !SINGLE_COLUMN_B &&
		!NZ_STAGE_B && MAX_M == 128U && MAX_N == 64U;
	static constexpr bool NARROW_CAPACITY = NARROW_L1 || NARROW_TF_L1;
	static constexpr bool MEDIUM_N_L1 = !TRANS_A && !TRANS_B && !SINGLE_COLUMN_B &&
		!NZ_STAGE_B && MAX_M == 128U && MAX_N == 96U;
	static constexpr uint32_t STAGES = (NARROW_TF_L1 && !WIDE_A_L1) ? 4U : 2U;
	static_assert(!TILE_MAJOR_C || NARROW_CAPACITY, "Tile-major C uses the bounded narrow domain");
	static_assert(!RETILE_RAW_B || (!TRANS_A && !TRANS_B && !SINGLE_COLUMN_B &&
		!NZ_STAGE_B && !FT_FULL_RAW_B), "Raw B layout uses dense aligned NN inputs");
	static constexpr uint32_t L0_N_CAP = NARROW_CAPACITY ? 128U : MAX_N;
	static constexpr uint32_t L1_K = NARROW_TF_L1 ? 512U :
		(NARROW_L1 ? (WIDE_A_L1 ? 512U : 1280U) :
		(MEDIUM_N_L1 ? (WIDE_A_L1 ? 512U : 1024U) :
		(M_CAP == 96 && N_CAP == 64 ? (FT_FULL_RAW_B ? 1280U : 1536U) :
		(M_CAP == 128 && N_CAP == 128 ? 1024U : 512U))));
	static constexpr uint32_t L0_K = (NARROW_CAPACITY || MEDIUM_N_L1) ? 256U :
		M_CAP == 96 && N_CAP == 64 ? 320U :
		(M_CAP == 128 && N_CAP == 128 ? 256U : 128U);
	static constexpr uint32_t A_L1_K = WIDE_A_L1 ? 2U * L1_K : L1_K;
	static constexpr uint32_t A1_BYTES = STAGES * MAX_M * A_L1_K;
	static constexpr uint32_t B1_BYTES = FT_FULL_RAW_B ? MAX_N * 4096U : STAGES * MAX_N * L1_K;
	static_assert(!WIDE_A_L1 || (!TRANS_B && !NZ_STAGE_B && !SINGLE_COLUMN_B &&
		MAX_M >= 128U && MAX_N <= 96U && (A_L1_K == 1024U || A_L1_K == 1536U)),
		"Wide A uses the tall narrow split-K layout");
	static_assert(!FT_FULL_RAW_B || (!TRANS_A && TRANS_B && MAX_M == 96U && MAX_N == 64U),
		"Full raw B is bounded by the packed FT capacity");
	static_assert(A1_BYTES + B1_BYTES <= 512U * 1024U, "L1 capacity");
	static_assert(2 * MAX_M * L0_K <= 64 * 1024 && 2 * L0_N_CAP * L0_K <= 64 * 1024,
		"L0 operand capacity");
	static_assert(MAX_M * L0_N_CAP * 4 <= 128 * 1024, "L0C capacity");

	__aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
	__aicore__ inline uint32_t Up(uint32_t a) { return (a + 31U) / 32U * 32U; }
	__aicore__ inline uint32_t NzMacroRows(uint32_t cols) { return cols == 256U ? 128U : 256U; }
	__aicore__ inline event_t StageEvent(uint32_t slot)
	{
		return static_cast<event_t>(slot < 2U ? 2U + slot : 4U + slot);
	}

	__aicore__ inline void Copy(AscendC::LocalTensor<int8_t> dst,
		AscendC::GlobalTensor<int8_t> src, uint32_t rows, uint32_t cols, uint32_t stride,
		bool singleB = false, bool halfView = false, bool bypassL2 = false)
	{
		AscendC::Nd2NzParams p{};
		p.ndNum = 1; p.nValue = rows; p.dValue = cols;
		p.srcDValue = rows == 1U ? 0U : stride;
		p.dstNzC0Stride = singleB ? 16U : Up(rows); p.dstNzNStride = 1;
		if (halfView) {
			p.dValue = cols / 4U;
			p.srcDValue = rows == 1U ? 0U : stride / 4U;
			AscendC::GlobalTensor<float> bytes;
			bytes.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(
				const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
			if (bypassL2) {
				bytes.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
			}
			AscendC::DataCopy(dst.template ReinterpretCast<float>(), bytes, p);
		} else {
			AscendC::DataCopy(dst, src, p);
		}
	}

	__aicore__ inline void CopyA(AscendC::LocalTensor<int8_t> dst,
		AscendC::GlobalTensor<int8_t> src, uint32_t rows, uint32_t cols, uint32_t stride,
		bool halfView = false, bool bypassL2 = false)
	{
		if constexpr (NARROW_TF_L1) {
			if (rows % 32U == 0U && cols == MAX_M) {
				AscendC::Nd2NzParams p{};
				p.ndNum = static_cast<uint16_t>(rows / 32U);
				p.nValue = 32U; p.dValue = MAX_M;
				p.srcNdMatrixStride = static_cast<uint16_t>(32U * stride);
				p.srcDValue = stride;
				p.dstNzC0Stride = 32U; p.dstNzNStride = 1U;
				p.dstNzMatrixStride = static_cast<uint16_t>(32U * MAX_M);
				AscendC::DataCopy(dst, src, p);
				return;
			}
		}
		Copy(dst, src, rows, cols, stride, false, halfView, bypassL2);
	}

	__aicore__ inline void CopyB(AscendC::LocalTensor<int8_t> dst,
		AscendC::GlobalTensor<int8_t> src, uint32_t rows, uint32_t cols, uint32_t stride,
		bool singleB, bool carrierB, bool bypassL2 = false)
	{
		if constexpr (NARROW_TF_L1 || RETILE_RAW_B) {
			if (NARROW_TF_L1 ? cols == MAX_N : cols >= 64U) {
				// Keep each32-K group together in L1. The L0B transpose can
				// then consume all N fractals with one contiguous repeat.
				AscendC::Nd2NzParams p{};
				p.ndNum = static_cast<uint16_t>(rows / 32U);
				p.nValue = 32U; p.dValue = cols;
				p.srcNdMatrixStride = static_cast<uint16_t>(32U * stride);
				p.srcDValue = stride;
				p.dstNzC0Stride = 32U; p.dstNzNStride = 1U;
				p.dstNzMatrixStride = static_cast<uint16_t>(32U * cols);
				AscendC::DataCopy(dst, src, p);
				return;
			}
		}
		if constexpr (NZ_STAGE_B) {
			static_assert(!TRANS_B && !SINGLE_COLUMN_B, "NZ stages contain row-major B");
			const uint32_t macroK = NzMacroRows(cols);
			// A whole macro occupies consecutive bytes in GM and can keep its pitch in L1.
			if (macroK % L0_K == 0U && rows % macroK == 0U) {
				AscendC::DataCopy(dst, src, rows * cols);
				return;
			}
			// A partial macro has holes between its valid N fractals.
			for (uint32_t first = 0U; first < rows; first += macroK) {
				const uint32_t valid = Min(macroK, rows - first);
				AscendC::DataCopyParams p{static_cast<uint16_t>(cols / 32U),
					static_cast<uint16_t>(valid), static_cast<uint16_t>(macroK - valid),
					static_cast<uint16_t>(Up(rows) - valid)};
				AscendC::DataCopy(dst[first * 32U], src[first * cols], p);
			}
		} else {
			Copy(dst, src, rows, cols, stride, singleB, carrierB, bypassL2);
		}
	}

public:
	__aicore__ inline void Compute(AscendC::GlobalTensor<int8_t> a,
		AscendC::GlobalTensor<int8_t> b, AscendC::GlobalTensor<int32_t> out,
		uint32_t m, uint32_t n, uint32_t k, uint32_t aStride, uint32_t bStride,
		uint32_t outStride, bool deferStore = false, bool stagedPack = false, bool packedB = false,
		bool atomicOutput = true, bool halfA = false, bool carrierB = false, uint32_t validN = 0U,
		uint16_t packedAReady = 0U, bool retainedPaddedB = false, bool skipFixBarrier = false,
		uint32_t nzStageK = QBM_SPLIT_PACK_STAGE_K, uint16_t storeReadyFlag = 0U,
		uint32_t nzRingSlots = 0U, bool bypassInputL2 = false)
	{
		using namespace AscendC;
		SetMMLayoutTransform(false);
		LocalTensor<int8_t> a1(TPosition::A1, 0, A1_BYTES);
		LocalTensor<int8_t> b1(TPosition::B1, A1_BYTES, B1_BYTES);
		LocalTensor<int8_t> a2(TPosition::A2, 0, 2 * MAX_M * L0_K);
		LocalTensor<int8_t> b2(TPosition::B2, 0, 2 * L0_N_CAP * L0_K);
		LocalTensor<int32_t> c(TPosition::CO1, 0, MAX_M * L0_N_CAP);
		const uint32_t sourceN = validN == 0U ? n : validN;
		const uint32_t totalNzStages = (nzRingSlots > 0U) ? ((k + nzStageK - 1U) / nzStageK) : 0U;
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
		if constexpr (STAGES == 4U) {
			SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
			SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
		}
		SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
		if constexpr (FT_FULL_RAW_B) {
			Copy(b1, b, n, k, bStride, false, true);
			WaitEvent(packedAReady);
		}
		if constexpr (WIDE_A_L1) {
			SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
			SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
			WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
			Copy(a1, a, TRANS_A ? Min(A_L1_K, k) : m, TRANS_A ? m : Min(A_L1_K, k),
				aStride, false, halfA, bypassInputL2);
			SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
		}
		if constexpr (STAGES == 4U) {
			const uint32_t totalSlabs = (k + L1_K - 1U) / L1_K;
			for (uint32_t seed = 0U; seed < Min(STAGES - 1U, totalSlabs); ++seed) {
				const uint32_t seedStart = seed * L1_K;
				const uint32_t seedK = Min(L1_K, k - seedStart);
				const event_t ev = StageEvent(seed);
				WaitFlag<HardEvent::MTE1_MTE2>(ev);
				CopyA(a1[seed * MAX_M * L1_K],
					a[TRANS_A ? static_cast<uint64_t>(seedStart) * aStride : seedStart],
					TRANS_A ? seedK : m, TRANS_A ? m : seedK, aStride, halfA);
				CopyB(b1[seed * MAX_N * L1_K],
					b[static_cast<uint64_t>(seedStart) * bStride],
					seedK, sourceN, bStride, false, carrierB);
				SetFlag<HardEvent::MTE2_MTE1>(ev);
			}
		} else {
			WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
			if (stagedPack && !halfA) { WaitEvent(8U); }
			if constexpr (!WIDE_A_L1) {
				CopyA(a1, a, TRANS_A ? Min(L1_K, k) : m, TRANS_A ? m : Min(L1_K, k), aStride, halfA, bypassInputL2);
			}
			if ((stagedPack && halfA) || retainedPaddedB) { WaitEvent(8U); }
			if constexpr (NZ_STAGE_B) {
				// Raw A starts first. Only the full-B producer uses this one-shot flag.
				if (packedAReady != 0U) { WaitEvent(packedAReady); }
			}
			if constexpr (!FT_FULL_RAW_B) {
				CopyB(b1, b, SINGLE_COLUMN_B ? 1U : (TRANS_B ? sourceN : Min(L1_K, k)),
					TRANS_B ? Min(L1_K, k) : sourceN, bStride, SINGLE_COLUMN_B, carrierB, bypassInputL2 && !packedB);
			}
			if constexpr (NZ_STAGE_B) {
				if (nzRingSlots > 0U && (Min(L1_K, k) == nzStageK || Min(L1_K, k) == k) &&
					nzRingSlots < totalNzStages) {
					NotifyEvent<PIPE_MTE2>(5U);
				}
			}
			if (stagedPack && (Min(L1_K, k) == QBM_SPLIT_PACK_STAGE_K || Min(L1_K, k) == k)) {
				NotifyEvent<PIPE_MTE2>(6U);
			}
			SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
		}
		uint32_t operation = 0;
		for (uint32_t ki = 0, slab = 0; ki < k; ki += L1_K, ++slab) {
			const uint32_t slot = slab & (STAGES - 1U);
			const uint32_t slabK = Min(L1_K, k - ki);
			if constexpr (STAGES == 4U) {
				const uint32_t futureStart = ki + (STAGES - 1U) * L1_K;
				if (futureStart < k) {
					const uint32_t next = (slab + STAGES - 1U) & (STAGES - 1U);
					const event_t ev = StageEvent(next);
					const uint32_t nextK = Min(L1_K, k - futureStart);
					WaitFlag<HardEvent::MTE1_MTE2>(ev);
					CopyA(a1[next * MAX_M * L1_K],
						a[TRANS_A ? static_cast<uint64_t>(futureStart) * aStride : futureStart],
						TRANS_A ? nextK : m, TRANS_A ? m : nextK, aStride, halfA);
					CopyB(b1[next * MAX_N * L1_K],
						b[static_cast<uint64_t>(futureStart) * bStride],
						nextK, sourceN, bStride, false, carrierB);
					SetFlag<HardEvent::MTE2_MTE1>(ev);
				}
			} else if (ki + L1_K < k) {
				const uint32_t next = slot ^ 1U;
				const event_t ev = static_cast<event_t>(2 + next);
				WaitFlag<HardEvent::MTE1_MTE2>(ev);
				const uint32_t nextK = Min(L1_K, k - ki - L1_K);
				const uint32_t nextStart = ki + L1_K;
				if (stagedPack && !halfA && nextStart % QBM_SPLIT_PACK_STAGE_K == 0U) {
					WaitEvent(static_cast<uint16_t>(8U + (nextStart / QBM_SPLIT_PACK_STAGE_K & 1U)));
				}
				if constexpr (!WIDE_A_L1) {
					CopyA(a1[next * MAX_M * L1_K],
						a[stagedPack && !halfA && !TRANS_A ?
							static_cast<uint64_t>((nextStart / QBM_SPLIT_PACK_STAGE_K) & 1U) *
								m * QBM_SPLIT_PACK_STAGE_K + nextStart % QBM_SPLIT_PACK_STAGE_K :
							(TRANS_A ? static_cast<uint64_t>(nextStart) * aStride : nextStart)],
						TRANS_A ? nextK : m, TRANS_A ? m : nextK, aStride, halfA, bypassInputL2);
				}
				if (stagedPack && halfA && nextStart % QBM_SPLIT_PACK_STAGE_K == 0U) {
					WaitEvent(static_cast<uint16_t>(8U + (nextStart / QBM_SPLIT_PACK_STAGE_K & 1U)));
				}
				if (retainedPaddedB && nextStart % QBM_SPLIT_PACK_STAGE_K == 0U) {
					WaitEvent(QbmNzBReadyFlag(nextStart / QBM_SPLIT_PACK_STAGE_K));
				}
				uint32_t nextNzSlot = 0U;
				if constexpr (NZ_STAGE_B) {
					if (packedAReady != 0U && nextStart % nzStageK == 0U) {
						const uint32_t nextStage = nextStart / nzStageK;
						if (nzRingSlots > 0U) {
							nextNzSlot = nextStage % nzRingSlots;
							WaitEvent(static_cast<uint16_t>(8U + nextNzSlot));
						} else {
							WaitEvent(QbmNzBReadyFlag(nextStage));
						}
					} else if (nzRingSlots > 0U) {
						nextNzSlot = (nextStart / nzStageK) % nzRingSlots;
					}
				}
				if constexpr (!FT_FULL_RAW_B) {
				const uint64_t bOff = (NZ_STAGE_B && nzRingSlots > 0U) ?
					static_cast<uint64_t>(nextNzSlot * nzStageK + nextStart % nzStageK) * bStride :
					(stagedPack && packedB ? (TRANS_B ?
						static_cast<uint64_t>((nextStart / QBM_SPLIT_PACK_STAGE_K) & 1U) *
							n * QBM_SPLIT_PACK_STAGE_K + nextStart % QBM_SPLIT_PACK_STAGE_K :
						static_cast<uint64_t>(((nextStart / QBM_SPLIT_PACK_STAGE_K) & 1U) *
							QBM_SPLIT_PACK_STAGE_K + nextStart % QBM_SPLIT_PACK_STAGE_K) * bStride) :
						(TRANS_B ? nextStart : static_cast<uint64_t>(nextStart) * bStride));
				CopyB(b1[next * MAX_N * L1_K], b[bOff],
					SINGLE_COLUMN_B ? 1U : (TRANS_B ? sourceN : nextK), TRANS_B ? nextK : sourceN,
					bStride, SINGLE_COLUMN_B, carrierB, bypassInputL2 && !packedB);
				}
				if constexpr (NZ_STAGE_B) {
					if (nzRingSlots > 0U &&
						((nextStart + nextK) % nzStageK == 0U || nextStart + nextK == k)) {
						const uint32_t nextStage = nextStart / nzStageK;
						if (nextStage + nzRingSlots < totalNzStages) {
							NotifyEvent<PIPE_MTE2>(static_cast<uint16_t>(5U + nextNzSlot));
						}
					}
				}
				if (stagedPack && ((nextStart + nextK) % QBM_SPLIT_PACK_STAGE_K == 0U || nextStart + nextK == k)) {
					NotifyEvent<PIPE_MTE2>(static_cast<uint16_t>(6U + (nextStart / QBM_SPLIT_PACK_STAGE_K & 1U)));
				}
				SetFlag<HardEvent::MTE2_MTE1>(ev);
			}
			const uint32_t aSlot = (ki / A_L1_K) & 1U;
			const uint32_t aInner = ki % A_L1_K;
			if constexpr (WIDE_A_L1) {
				if (aInner == 0U) {
					const uint32_t nextStart = ki + A_L1_K;
					if (nextStart < k) {
						const uint32_t nextA = aSlot ^ 1U;
						const auto ready = static_cast<event_t>(6U + nextA);
						const uint32_t nextAK = Min(A_L1_K, k - nextStart);
						WaitFlag<HardEvent::MTE1_MTE2>(ready);
						Copy(a1[nextA * MAX_M * A_L1_K],
							a[TRANS_A ? static_cast<uint64_t>(nextStart) * aStride : nextStart],
							TRANS_A ? nextAK : m, TRANS_A ? m : nextAK, aStride, false, halfA, bypassInputL2);
						SetFlag<HardEvent::MTE2_MTE1>(ready);
					}
					WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(6U + aSlot));
				}
			}
			WaitFlag<HardEvent::MTE2_MTE1>(StageEvent(slot));
			for (uint32_t inner = 0; inner < slabK; inner += L0_K, ++operation) {
				const uint32_t ck = Min(L0_K, slabK - inner);
				const uint32_t pk = Up(ck);
				const uint32_t operand = operation & 1U;
				const event_t ev = static_cast<event_t>(4 + operand);
				WaitFlag<HardEvent::M_MTE1>(ev);
				auto al = a2[operand * MAX_M * L0_K];
				auto bl = b2[operand * L0_N_CAP * L0_K];
				if constexpr (TRANS_A) {
					if constexpr (NARROW_TF_L1 && WIDE_A_L1) {
						const uint32_t aSlabK = Min(A_L1_K, k - (ki - aInner));
						const uint32_t aBase = aSlot * MAX_M * A_L1_K;
						const uint32_t aKOff = aInner + inner;
						LoadData2dTransposeParams ap{};
						ap.repeatTimes = pk / 32U; ap.srcStride = 1U;
						ap.dstGap = 0U; ap.dstFracGap = pk / 32U - 1U;
						if (m == MAX_M) {
#pragma unroll
							for (uint32_t row = 0U; row < MAX_M; row += 32U) {
								LoadDataWithTranspose(al[row * pk],
									a1[aBase + row * Up(aSlabK) + aKOff * 32U], ap);
							}
						} else {
							for (uint32_t row = 0U; row < m; row += 32U) {
								LoadDataWithTranspose(al[row * pk],
									a1[aBase + row * Up(aSlabK) + aKOff * 32U], ap);
							}
						}
					} else if constexpr (NARROW_TF_L1) {
						if (m == MAX_M && slabK % 32U == 0U) {
							LoadData2dTransposeParams ap{};
							ap.repeatTimes = pk / 32U; ap.srcStride = MAX_M / 32U;
							ap.dstGap = 0U; ap.dstFracGap = pk / 32U - 1U;
#pragma unroll
							for (uint32_t row = 0U; row < MAX_M; row += 32U) {
								LoadDataWithTranspose(al[row * pk],
									a1[slot * MAX_M * L1_K + inner * MAX_M + row * 32U], ap);
							}
						} else {
							LoadData2dTransposeParams ap{};
							ap.repeatTimes = pk / 32; ap.srcStride = 1;
							ap.dstGap = 0; ap.dstFracGap = pk / 32 - 1;
							for (uint32_t row = 0U; row < m; row += 32U) {
								LoadDataWithTranspose(al[row * pk],
									a1[slot * MAX_M * L1_K + row * Up(slabK) + inner * 32U], ap);
							}
						}
					} else {
						LoadData2dTransposeParams ap{};
						ap.repeatTimes = pk / 32; ap.srcStride = 1;
						ap.dstGap = 0; ap.dstFracGap = pk / 32 - 1;
						if constexpr (!TRANS_B && MAX_M == 128U && MAX_N == 128U && L0_K == 256U) {
							if (m == MAX_M && pk == L0_K) {
#pragma unroll
								for (uint32_t row = 0U; row < MAX_M; row += 32U) {
									LoadDataWithTranspose(al[row * L0_K],
										a1[slot * MAX_M * L1_K + row * Up(slabK) + inner * 32U], ap);
								}
							} else {
								for (uint32_t row = 0U; row < m; row += 32U) {
									LoadDataWithTranspose(al[row * pk],
										a1[slot * MAX_M * L1_K + row * Up(slabK) + inner * 32U], ap);
								}
							}
						} else {
							for (uint32_t row = 0U; row < m; row += 32U) {
								LoadDataWithTranspose(al[row * pk],
									a1[slot * MAX_M * L1_K + row * Up(slabK) + inner * 32U], ap);
							}
						}
					}
				} else if constexpr (SINGLE_COLUMN_B ||
					(!TRANS_A && !TRANS_B && MAX_M == 128U &&
						(MAX_N == 128U || NARROW_L1 || MEDIUM_N_L1 || NZ_STAGE_B))) {
					const uint32_t aSlabK = WIDE_A_L1 ? Min(A_L1_K, k - (ki - aInner)) : slabK;
					const uint32_t aBase = WIDE_A_L1 ? aSlot * MAX_M * A_L1_K : slot * MAX_M * L1_K;
					LoadData3DParamsV2<int8_t> ap{};
					ap.l1H = 1U; ap.l1W = Up(m); ap.channelSize = Up(aSlabK);
					ap.strideH = 1U; ap.strideW = 1U;
					ap.filterH = 1U; ap.filterW = 1U;
					ap.dilationFilterH = 1U; ap.dilationFilterW = 1U;
					ap.mStartPt = 0U; ap.kStartPt = (WIDE_A_L1 ? aInner : 0U) + inner;
					ap.mExtension = (m + 15U) / 16U * 16U; ap.kExtension = pk;
					LoadData(al, a1[aBase], ap);
				} else if constexpr (MAX_M > 128U && MAX_N <= 128U) {
					LoadData2DParams ap{};
					ap.repeatTimes = (m + 15U) / 16U; ap.srcStride = 1U;
					ap.dstGap = pk / 32U - 1U;
					const uint32_t aOffset = WIDE_A_L1 ?
						aSlot * MAX_M * A_L1_K + aInner * Up(m) : slot * MAX_M * L1_K;
					for (uint32_t group = 0U; group < pk / 32U; ++group) {
						LoadData(al[group * 512U],
							a1[aOffset + (inner + group * 32U) * Up(m)], ap);
					}
				} else {
					LoadData2DParams ap{};
					ap.repeatTimes = pk / 32; ap.srcStride = Up(m) / 16;
					for (uint32_t row = 0; row < m; row += 16) {
						LoadData(al[row * pk], a1[slot * MAX_M * L1_K + inner * Up(m) + row * 32], ap);
					}
				}
				if constexpr (TRANS_B) {
					LoadData2DParams bp{};
					bp.repeatTimes = (pk / 32) * (n / 16); bp.srcStride = 1;
					if constexpr (FT_FULL_RAW_B) {
						LoadData(bl, b1[(ki + inner) * n], bp);
					} else {
						LoadData(bl, b1[slot * MAX_N * L1_K + inner * n], bp);
					}
				} else {
					if constexpr (NZ_STAGE_B) {
						const uint32_t macroK = NzMacroRows(n);
						const bool wholeMacros = macroK % L0_K == 0U && slabK % macroK == 0U;
						const uint32_t fractalPitch = wholeMacros ? macroK : Up(slabK);
						const uint32_t tileOffset = wholeMacros ?
							(inner / macroK) * macroK * n + (inner % macroK) * 32U : inner * 32U;
						LoadData2dTransposeParams bp{};
						bp.repeatTimes = n / 32; bp.srcStride = fractalPitch / 32;
						bp.dstGap = 1; bp.dstFracGap = 0;
						for (uint32_t group = 0U; group < pk / 32U; ++group) {
							LoadDataWithTranspose(bl[group * n * 32U],
								b1[slot * MAX_N * L1_K + tileOffset + group * 1024U], bp);
						}
					} else if constexpr (NARROW_TF_L1 || RETILE_RAW_B) {
						if (NARROW_TF_L1 ? n == MAX_N : n >= 64U) {
							LoadData2dTransposeParams bp{};
							bp.repeatTimes = pk / 32U * (n / 32U); bp.srcStride = 1U;
							bp.dstGap = 1U; bp.dstFracGap = 0U;
							LoadDataWithTranspose(bl, b1[slot * MAX_N * L1_K + inner * n], bp);
						} else {
							LoadData2dTransposeParams bp{};
							bp.repeatTimes = n / 32; bp.srcStride = Up(slabK) / 32;
							bp.dstGap = 1; bp.dstFracGap = 0;
							if (NARROW_CAPACITY && pk > n) {
								// Repeat along contiguous K fractals; interleave their
								// two512B output halves at the original L0B N pitch.
								bp.repeatTimes = pk / 32U; bp.srcStride = 1U;
								bp.dstGap = n / 16U - 1U; bp.dstFracGap = 0U;
		#pragma unroll
								for (uint32_t column = 0U; column < MAX_N; column += 32U) {
									if (column < n) {
										LoadDataWithTranspose(bl[column * 32U],
											b1[slot * MAX_N * L1_K + column * Up(slabK) + inner * 32U], bp);
									}
								}
							} else {
								if constexpr (MAX_M == 128U && (MAX_N == 128U || NARROW_CAPACITY) && L0_K == 256U) {
									if (pk == L0_K) {
			#pragma unroll
										for (uint32_t group = 0U; group < L0_K / 32U; ++group) {
											LoadDataWithTranspose(bl[group * n * 32U],
												b1[slot * MAX_N * L1_K + (inner + group * 32U) * 32U], bp);
										}
									} else {
										for (uint32_t group = 0U; group < pk / 32U; ++group) {
											LoadDataWithTranspose(bl[group * n * 32U],
												b1[slot * MAX_N * L1_K + (inner + group * 32U) * 32U], bp);
										}
									}
								} else {
									for (uint32_t group = 0; group < pk / 32; ++group) {
										LoadDataWithTranspose(bl[group * n * 32],
											b1[slot * MAX_N * L1_K + (inner + group * 32) * 32], bp);
									}
								}
							}
						}
					} else {
						LoadData2dTransposeParams bp{};
						bp.repeatTimes = n / 32; bp.srcStride = Up(slabK) / 32;
						bp.dstGap = 1; bp.dstFracGap = 0;
						if (NARROW_CAPACITY && pk > n) {
							// Repeat along contiguous K fractals; interleave their
							// two512B output halves at the original L0B N pitch.
							bp.repeatTimes = pk / 32U; bp.srcStride = 1U;
							bp.dstGap = n / 16U - 1U; bp.dstFracGap = 0U;
	#pragma unroll
							for (uint32_t column = 0U; column < MAX_N; column += 32U) {
								if (column < n) {
									LoadDataWithTranspose(bl[column * 32U],
										b1[slot * MAX_N * L1_K + column * Up(slabK) + inner * 32U], bp);
								}
							}
						} else {
							if constexpr (MAX_M == 128U && (MAX_N == 128U || NARROW_CAPACITY) && L0_K == 256U) {
								if (pk == L0_K) {
		#pragma unroll
									for (uint32_t group = 0U; group < L0_K / 32U; ++group) {
										LoadDataWithTranspose(bl[group * n * 32U],
											b1[slot * MAX_N * L1_K + (inner + group * 32U) * 32U], bp);
									}
								} else {
									for (uint32_t group = 0U; group < pk / 32U; ++group) {
										LoadDataWithTranspose(bl[group * n * 32U],
											b1[slot * MAX_N * L1_K + (inner + group * 32U) * 32U], bp);
									}
								}
							} else {
								for (uint32_t group = 0; group < pk / 32; ++group) {
									LoadDataWithTranspose(bl[group * n * 32],
										b1[slot * MAX_N * L1_K + (inner + group * 32) * 32], bp);
								}
							}
						}
					}
				}
				SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
				WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
				MmadParams mp{};
				// Keep the matrix-mode L0A interpretation for a one-row GEMM;
				// Fixpipe emits only the requested valid M rows.
				mp.m = (m + 15U) / 16U * 16U; mp.n = n; mp.k = pk;
				mp.cmatrixInitVal = ki == 0 && inner == 0;
				mp.unitFlag = m % 16U == 0U ? (ki + inner + ck == k ? 3 : 2) : 0;
				Mmad(c, al, bl, mp);
				if (m * n < 10U * 256U) { PipeBarrier<PIPE_M>(); }
				SetFlag<HardEvent::M_MTE1>(ev);
			}
			SetFlag<HardEvent::MTE1_MTE2>(StageEvent(slot));
			if constexpr (WIDE_A_L1) {
				if (aInner + slabK == A_L1_K || ki + slabK == k) {
					SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(6U + aSlot));
				}
			}
		}
		if (!deferStore) {
			if (storeReadyFlag != 0U) { if (storeReadyFlag == 2U) { CrossCoreWaitFlag(storeReadyFlag); } else { WaitEvent(storeReadyFlag); } }
			Store(out, m, n, outStride, atomicOutput);
		}
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
		if constexpr (STAGES == 4U || WIDE_A_L1) {
			WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
			WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
		}
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
		if (!deferStore && !skipFixBarrier) { PipeBarrier<PIPE_FIX>(); }
	}

	__aicore__ inline void Store(AscendC::GlobalTensor<int32_t> out,
		uint32_t m, uint32_t n, uint32_t outStride, bool atomic)
	{
		using namespace AscendC;
		LocalTensor<int32_t> c(TPosition::CO1, 0, MAX_M * MAX_N);
		if (m % 16U != 0U) {
			SetFlag<HardEvent::M_FIX>(EVENT_ID0);
			WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
		}
		FixpipeParamsV220 fp{};
		fp.nSize = n; fp.mSize = m; fp.srcStride = (m + 15U) / 16U * 16U;
		fp.dstStride = outStride; fp.ndNum = 1;
		if constexpr (TILE_MAJOR_C) {
			if (m % 16U == 0U) {
				// Each ND reads another 16 M rows from the same complete L0C tile.
				// srcNdStride counts 1024B; one 16x16 INT32 row fractal is 1024B.
				fp.mSize = 16U; fp.dstStride = n; fp.ndNum = m / 16U;
				fp.srcNdStride = 1U; fp.dstNdStride = outStride * 16U * n;
			}
		}
		fp.quantPre = QuantMode_t::NoQuant; fp.unitFlag = m % 16U == 0U ? 3 : 0;
		if (atomic) { SetAtomicAdd<int32_t>(); }
		else { SetAtomicNone(); }
		Fixpipe(out, c, fp);
		SetAtomicNone();
	}
};

// Wide-A (A_L1_K=2048) + NZ-staged-B (B_L1_K=512) engine for short-M wide-N
// (m<=64, pn<=224): 2x(64x2048) A1 + 2x(224x512) B1 = 480 KiB L1, zero div/mod
// compile-time NZ ring (0 or 2 slots), 4x wider 2048B HBM bursts on x1.

// Resident-A + L2-hot NZ-B ring engine (448 KiB L1, leaving upper L1 for async plane clear):
// Loads the core A slice once during AIV stage-0 packing, streams 512-row NZ-B stages through
// 2x112 KiB L1 with 2/3-slot L2 ring reuse, and supports AIC-zeroed atomic Fixpipe output.
template <uint32_t RING_SLOTS = 3U>
class QbmNzRingResidentA512Engine {
	static constexpr uint32_t MAX_M = 64U, MAX_N = 224U;
	static constexpr uint32_t A_L1_K = 3584U, B_L1_K = 512U, L0_K = 128U, MACRO_K = 256U;
	static constexpr uint32_t A1_BYTES = MAX_M * A_L1_K, B1_SLOT = MAX_N * B_L1_K;
	static_assert(A1_BYTES + 2U * B1_SLOT <= 460800U, "ResidentA512 L1 capacity");
	static_assert(2U * MAX_M * L0_K <= 64U * 1024U && 2U * MAX_N * L0_K <= 64U * 1024U, "L0");
	static_assert(MAX_M * MAX_N * 4U <= 128U * 1024U, "CO1");

	__aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
	__aicore__ inline uint32_t Up(uint32_t a, uint32_t b) { return (a + b - 1U) / b * b; }

	__aicore__ inline void CopyA(AscendC::LocalTensor<int8_t> dst,
		AscendC::GlobalTensor<int8_t> src, uint32_t m, uint32_t slabK, uint32_t aStride, uint32_t c0Stride)
	{
		using namespace AscendC;
		GlobalTensor<float> carrier;
		carrier.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(
			const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
		Nd2NzParams p{};
		p.ndNum = 1U; p.nValue = m; p.dValue = slabK / 4U;
		p.srcDValue = aStride / 4U; p.dstNzC0Stride = c0Stride; p.dstNzNStride = 1U;
		DataCopy(dst.template ReinterpretCast<float>(), carrier, p);
	}

	__aicore__ inline void CopyB(AscendC::LocalTensor<int8_t> dst,
		AscendC::GlobalTensor<int8_t> src, uint32_t rows, uint32_t pn)
	{
		if (rows % MACRO_K == 0U) {
			AscendC::DataCopy(dst, src, rows * pn);
			return;
		}
		for (uint32_t first = 0U; first < rows; first += MACRO_K) {
			const uint32_t valid = Min(MACRO_K, rows - first);
			AscendC::DataCopyParams p{static_cast<uint16_t>(pn / 32U),
				static_cast<uint16_t>(valid), static_cast<uint16_t>(MACRO_K - valid),
				static_cast<uint16_t>(Up(rows, 32U) - valid)};
			AscendC::DataCopy(dst[first * 32U], src[static_cast<uint64_t>(first) * pn], p);
		}
	}

public:
	__aicore__ inline void Compute(AscendC::GlobalTensor<int8_t> a,
		AscendC::GlobalTensor<int8_t> b, AscendC::GlobalTensor<int32_t> out,
		uint32_t m, uint32_t pn, uint32_t k, uint32_t aStride, uint32_t outStride,
		bool useAtomic = false, uint16_t readyStoreFlag = 0U)
	{
		using namespace AscendC;
		const uint32_t pm16 = Up(m, 16U), pm32 = Up(m, 32U);
		const bool exactM16 = (m % 16U == 0U);
		const uint32_t aC0Stride = exactM16 ? m : pm32;
		const uint32_t paK = Up(k, 32U);
		const uint32_t totalSlabs = (k + B_L1_K - 1U) / B_L1_K;

		SetMMLayoutTransform(false);
		LocalTensor<int8_t> a1(TPosition::A1, 0U, A1_BYTES);
		LocalTensor<int8_t> b1(TPosition::B1, A1_BYTES, 2U * B1_SLOT);
		LocalTensor<int8_t> a2(TPosition::A2, 0U, 2U * MAX_M * L0_K);
		LocalTensor<int8_t> b2(TPosition::B2, 0U, 2U * MAX_N * L0_K);
		LocalTensor<int32_t> c(TPosition::CO1, 0U, MAX_M * MAX_N);

		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID5);

		CopyA(a1, a, m, k, aStride, aC0Stride);
		SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);

		WaitEvent(RING_SLOTS > 0U ? 8U : QbmNzBReadyFlag(0U));
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		CopyB(b1, b, Min(B_L1_K, k), pn);
		if constexpr (RING_SLOTS > 0U) {
			if (RING_SLOTS < totalSlabs) { NotifyEvent<PIPE_MTE2>(5U); }
		}
		SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);

		WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
		uint32_t operation = 0U;
		for (uint32_t ki = 0U, slab = 0U; ki < k; ki += B_L1_K, ++slab) {
			const uint32_t bSlot = slab & 1U;
			const uint32_t bSlabK = Min(B_L1_K, k - ki);

			if (ki + B_L1_K < k) {
				const uint32_t nextSlab = slab + 1U;
				const uint32_t nextBSlot = bSlot ^ 1U;
				const uint32_t nextBK = Min(B_L1_K, k - (ki + B_L1_K));
				const event_t nextBEv = static_cast<event_t>(2U + nextBSlot);
				WaitFlag<HardEvent::MTE1_MTE2>(nextBEv);
				if constexpr (RING_SLOTS > 0U) {
					const uint32_t nextRing = (RING_SLOTS == 2U) ? (nextSlab & 1U) : (nextSlab % RING_SLOTS);
					WaitEvent(static_cast<uint16_t>(8U + nextRing));
					CopyB(b1[nextBSlot * B1_SLOT],
						b[static_cast<uint64_t>(nextRing * B_L1_K) * pn], nextBK, pn);
					if (nextSlab + RING_SLOTS < totalSlabs) {
						NotifyEvent<PIPE_MTE2>(static_cast<uint16_t>(5U + nextRing));
					}
				} else {
					WaitEvent(QbmNzBReadyFlag(nextSlab));
					CopyB(b1[nextBSlot * B1_SLOT],
						b[static_cast<uint64_t>(nextSlab * B_L1_K) * pn], nextBK, pn);
				}
				SetFlag<HardEvent::MTE2_MTE1>(nextBEv);
			}

			WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(2U + bSlot));
			const bool wholeMacros = (bSlabK % MACRO_K == 0U);
			const uint32_t fractalPitch = wholeMacros ? MACRO_K : Up(bSlabK, 32U);
			for (uint32_t inner = 0U; inner < bSlabK; inner += L0_K, ++operation) {
				const uint32_t ck = Min(L0_K, bSlabK - inner), pk = Up(ck, 32U);
				const uint32_t operand = operation & 1U;
				const event_t reuseEv = static_cast<event_t>(4U + operand);
				const event_t mEv = static_cast<event_t>(operand);
				WaitFlag<HardEvent::M_MTE1>(reuseEv);
				auto al = a2[operand * MAX_M * L0_K];
				auto bl = b2[operand * MAX_N * L0_K];

				if (exactM16) {
					LoadData2DParams ap{};
					ap.repeatTimes = static_cast<uint8_t>(pk / 32U);
					ap.srcStride = static_cast<uint16_t>(m / 16U);
					for (uint32_t row = 0U; row < m; row += 16U) {
						LoadData(al[row * pk], a1[(ki + inner) * m + row * 32U], ap);
					}
				} else {
					LoadData3DParamsV2<int8_t> ap{};
					ap.l1H = 1U; ap.l1W = pm32; ap.channelSize = paK;
					ap.strideH = 1U; ap.strideW = 1U; ap.filterH = 1U; ap.filterW = 1U;
					ap.dilationFilterH = 1U; ap.dilationFilterW = 1U;
					ap.mStartPt = 0U; ap.kStartPt = ki + inner;
					ap.mExtension = pm16; ap.kExtension = pk;
					LoadData(al, a1, ap);
				}

				const uint32_t tileOffset = wholeMacros ?
					((inner / MACRO_K) * MACRO_K * pn + (inner % MACRO_K) * 32U) : (inner * 32U);
				LoadData2dTransposeParams bp{};
				bp.repeatTimes = static_cast<uint8_t>(pn / 32U);
				bp.srcStride = static_cast<uint16_t>(fractalPitch / 32U);
				bp.dstGap = 1U; bp.dstFracGap = 0U;
				if (pk == L0_K) {
					#pragma unroll
					for (uint32_t g = 0U; g < L0_K / 32U; ++g) {
						LoadDataWithTranspose(bl[g * pn * 32U],
							b1[bSlot * B1_SLOT + tileOffset + g * 1024U], bp);
					}
				} else {
					for (uint32_t g = 0U; g < pk / 32U; ++g) {
						LoadDataWithTranspose(bl[g * pn * 32U],
							b1[bSlot * B1_SLOT + tileOffset + g * 1024U], bp);
					}
				}

				if (inner + ck >= bSlabK) {
					SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(2U + bSlot));
				}
				SetFlag<HardEvent::MTE1_M>(mEv);
				WaitFlag<HardEvent::MTE1_M>(mEv);
				MmadParams mp{};
				mp.m = pm16; mp.n = pn; mp.k = pk;
				mp.cmatrixInitVal = (ki == 0U && inner == 0U);
				mp.unitFlag = (m % 16U == 0U) ? ((ki + inner + ck >= k) ? 3U : 2U) : 0U;
				Mmad(c, al, bl, mp);
				if (pm16 * pn < 10U * 256U) { PipeBarrier<PIPE_M>(); }
				SetFlag<HardEvent::M_MTE1>(reuseEv);
			}
		}

		if (m % 16U != 0U) {
			SetFlag<HardEvent::M_FIX>(EVENT_ID0);
			WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
		}
		if (readyStoreFlag != 0U) {
			CrossCoreWaitFlag(readyStoreFlag);
		}
		FixpipeParamsV220 fp{};
		fp.mSize = m; fp.nSize = pn; fp.srcStride = pm16; fp.dstStride = outStride;
		fp.ndNum = 1U; fp.quantPre = QuantMode_t::NoQuant;
		fp.unitFlag = (m % 16U == 0U) ? 3U : 0U;
		if (useAtomic) {
			SetAtomicAdd<int32_t>();
		} else {
			SetAtomicNone();
		}
		Fixpipe(out, c, fp);
		if (useAtomic) {
			SetAtomicNone();
		}

		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
	}
};

template<uint32_t NZ_RING_SLOTS_T = 0U>
class QbmNzStageWideAEngine {
	static constexpr uint32_t MAX_M = 64U, MAX_N = 224U;
	static constexpr uint32_t A_L1_K = 2048U, B_L1_K = 512U, L0_K = 128U, MACRO_K = 256U;
	static constexpr uint32_t A1_SLOT = MAX_M * A_L1_K, B1_SLOT = MAX_N * B_L1_K;
	static_assert(2U * A1_SLOT + 2U * B1_SLOT <= 512U * 1024U, "L1 capacity");
	static_assert(2U * MAX_M * L0_K <= 64U * 1024U && 2U * MAX_N * L0_K <= 64U * 1024U, "L0");
	static_assert(MAX_M * MAX_N * 4U <= 128U * 1024U, "CO1");

	__aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
	__aicore__ inline uint32_t Up(uint32_t a, uint32_t b) { return (a + b - 1U) / b * b; }

	__aicore__ inline void CopyA(AscendC::LocalTensor<int8_t> dst,
		AscendC::GlobalTensor<int8_t> src, uint32_t m, uint32_t slabK, uint32_t aStride, uint32_t c0Stride)
	{
		using namespace AscendC;
		GlobalTensor<float> carrier;
		carrier.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(
			const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
		// Preserve default L2 caching for arbitrary non-512B row strides.
		Nd2NzParams p{};
		p.ndNum = 1U; p.nValue = m; p.dValue = slabK / 4U;
		p.srcDValue = aStride / 4U; p.dstNzC0Stride = c0Stride; p.dstNzNStride = 1U;
		DataCopy(dst.template ReinterpretCast<float>(), carrier, p);
	}

	__aicore__ inline void CopyB(AscendC::LocalTensor<int8_t> dst,
		AscendC::GlobalTensor<int8_t> src, uint32_t rows, uint32_t cols)
	{
		using namespace AscendC;
		if (rows % MACRO_K == 0U) {
			DataCopy(dst, src, rows * cols);
			return;
		}
		const uint32_t upRows = Up(rows, 32U);
		for (uint32_t first = 0U; first < rows; first += MACRO_K) {
			const uint32_t valid = Min(MACRO_K, rows - first);
			DataCopyParams p{static_cast<uint16_t>(cols / 32U),
				static_cast<uint16_t>(valid), static_cast<uint16_t>(MACRO_K - valid),
				static_cast<uint16_t>(upRows - valid)};
			DataCopy(dst[first * 32U], src[first * cols], p);
		}
	}

public:
	__aicore__ inline void Compute(AscendC::GlobalTensor<int8_t> a,
		AscendC::GlobalTensor<int8_t> b, AscendC::GlobalTensor<int32_t> out,
		uint32_t m, uint32_t pn, uint32_t k, uint32_t aStride, uint32_t outStride,
		bool atomicOutput, uint16_t storeReadyFlag)
	{
		using namespace AscendC;
		const uint32_t pm16 = Up(m, 16U), pm32 = Up(m, 32U);
		const bool exactM16 = (m % 16U == 0U);
		const uint32_t aC0Stride = exactM16 ? m : pm32;
		const uint32_t totalSlabs = (k + B_L1_K - 1U) / B_L1_K;
		SetMMLayoutTransform(false);
		LocalTensor<int8_t> a1(TPosition::A1, 0U, 2U * A1_SLOT);
		LocalTensor<int8_t> b1(TPosition::B1, 2U * A1_SLOT, 2U * B1_SLOT);
		LocalTensor<int8_t> a2(TPosition::A2, 0U, 2U * MAX_M * L0_K);
		LocalTensor<int8_t> b2(TPosition::B2, 0U, 2U * MAX_N * L0_K);
		LocalTensor<int32_t> c(TPosition::CO1, 0U, MAX_M * MAX_N);

		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID5);

		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
		CopyA(a1, a, m, Min(A_L1_K, k), aStride, aC0Stride);
		SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);

		WaitEvent(8U);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		CopyB(b1, b, Min(B_L1_K, k), pn);
		if (totalSlabs > 4U) { NotifyEvent<PIPE_MTE2>(6U); }
		SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);

		uint32_t operation = 0U;
		for (uint32_t ki = 0U, slab = 0U; ki < k; ki += B_L1_K, ++slab) {
			const uint32_t bSlot = slab & 1U;
			const uint32_t bSlabK = Min(B_L1_K, k - ki);
			const uint32_t aSlab = slab >> 2U;
			const uint32_t aSlot = aSlab & 1U;
			const uint32_t aInner = (slab & 3U) * B_L1_K;
			const uint32_t aSlabK = Min(A_L1_K, k - aSlab * A_L1_K);
			const uint32_t paSlabK = Up(aSlabK, 32U);

			if (slab == 1U && A_L1_K < k) {
				WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
				CopyA(a1[A1_SLOT], a[A_L1_K], m, Min(A_L1_K, k - A_L1_K), aStride, aC0Stride);
				SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
			}
			if (slab >= 1U && ki + B_L1_K < k) {
				const uint32_t nextSlab = slab + 1U;
				const uint32_t nextBSlot = bSlot ^ 1U;
				const uint32_t nextBKi = ki + B_L1_K;
				const uint32_t nextBK = Min(B_L1_K, k - nextBKi);
				const event_t nextBEv = static_cast<event_t>(2U + nextBSlot);
				WaitFlag<HardEvent::MTE1_MTE2>(nextBEv);
				WaitEvent(static_cast<uint16_t>(8U + (nextSlab & 1U)));
				CopyB(b1[nextBSlot * B1_SLOT], b[static_cast<uint64_t>((nextSlab & 3U) * B_L1_K) * pn], nextBK, pn);
				if (nextSlab + 4U < totalSlabs) {
					NotifyEvent<PIPE_MTE2>(static_cast<uint16_t>(6U + (nextSlab & 1U)));
				}
				SetFlag<HardEvent::MTE2_MTE1>(nextBEv);
			}
			if (aInner == 0U) {
				WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(6U + aSlot));
			}
			WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(2U + bSlot));
			const bool wholeMacros = (bSlabK % MACRO_K == 0U);
			const uint32_t fractalPitch = wholeMacros ? MACRO_K : Up(bSlabK, 32U);
			for (uint32_t inner = 0U; inner < bSlabK; inner += L0_K, ++operation) {
				const uint32_t ck = Min(L0_K, bSlabK - inner), pk = Up(ck, 32U);
				const uint32_t operand = operation & 1U;
				const event_t reuseEv = static_cast<event_t>(4U + operand);
				const event_t mEv = static_cast<event_t>(operand);
				WaitFlag<HardEvent::M_MTE1>(reuseEv);
				auto al = a2[operand * MAX_M * L0_K];
				auto bl = b2[operand * MAX_N * L0_K];

				if (exactM16) {
					LoadData2DParams ap{};
					ap.repeatTimes = static_cast<uint8_t>(pk / 32U);
					ap.srcStride = static_cast<uint16_t>(m / 16U);
					for (uint32_t row = 0U; row < m; row += 16U) {
						LoadData(al[row * pk],
							a1[aSlot * A1_SLOT + (aInner + inner) * m + row * 32U], ap);
					}
				} else {
					LoadData3DParamsV2<int8_t> ap{};
					ap.l1H = 1U; ap.l1W = pm32; ap.channelSize = paSlabK;
					ap.strideH = 1U; ap.strideW = 1U; ap.filterH = 1U; ap.filterW = 1U;
					ap.dilationFilterH = 1U; ap.dilationFilterW = 1U;
					ap.mStartPt = 0U; ap.kStartPt = aInner + inner;
					ap.mExtension = pm16; ap.kExtension = pk;
					LoadData(al, a1[aSlot * A1_SLOT], ap);
				}

				const uint32_t tileOffset = wholeMacros ?
					((inner / MACRO_K) * MACRO_K * pn + (inner % MACRO_K) * 32U) : (inner * 32U);
				LoadData2dTransposeParams bp{};
				bp.repeatTimes = static_cast<uint8_t>(pn / 32U);
				bp.srcStride = static_cast<uint16_t>(fractalPitch / 32U);
				bp.dstGap = 1U; bp.dstFracGap = 0U;
				if (pk == L0_K) {
					#pragma unroll
					for (uint32_t g = 0U; g < L0_K / 32U; ++g) {
						LoadDataWithTranspose(bl[g * pn * 32U],
							b1[bSlot * B1_SLOT + tileOffset + g * 1024U], bp);
					}
				} else {
					for (uint32_t g = 0U; g < pk / 32U; ++g) {
						LoadDataWithTranspose(bl[g * pn * 32U],
							b1[bSlot * B1_SLOT + tileOffset + g * 1024U], bp);
					}
				}

				SetFlag<HardEvent::MTE1_M>(mEv);
				WaitFlag<HardEvent::MTE1_M>(mEv);
				MmadParams mp{};
				mp.m = pm16; mp.n = pn; mp.k = pk;
				mp.cmatrixInitVal = (ki == 0U && inner == 0U);
				mp.unitFlag = (m % 16U == 0U) ? ((ki + inner + ck >= k) ? 3U : 2U) : 0U;
				Mmad(c, al, bl, mp);
				if (pm16 * pn < 10U * 256U) { PipeBarrier<PIPE_M>(); }
				SetFlag<HardEvent::M_MTE1>(reuseEv);
			}
			SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(2U + bSlot));
			if (slab == 0U && B_L1_K < k) {
				const uint32_t nextBK = Min(B_L1_K, k - B_L1_K);
				WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
				WaitEvent(9U);
				CopyB(b1[B1_SLOT], b[static_cast<uint64_t>(B_L1_K) * pn], nextBK, pn);
				if (1U + 4U < totalSlabs) {
					NotifyEvent<PIPE_MTE2>(7U);
				}
				SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
			}
			if (aInner + bSlabK >= aSlabK) {
				SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(6U + aSlot));
				if ((aSlab + 2U) * A_L1_K < k) {
					const uint32_t nextAKi = (aSlab + 2U) * A_L1_K;
					const event_t nextAEv = static_cast<event_t>(6U + aSlot);
					WaitFlag<HardEvent::MTE1_MTE2>(nextAEv);
					CopyA(a1[aSlot * A1_SLOT], a[nextAKi], m, Min(A_L1_K, k - nextAKi), aStride, aC0Stride);
					SetFlag<HardEvent::MTE2_MTE1>(nextAEv);
				}
			}
		}

		if (m % 16U != 0U) {
			SetFlag<HardEvent::M_FIX>(EVENT_ID0);
			WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
		}
		if (storeReadyFlag != 0U) { if (storeReadyFlag == 2U) { CrossCoreWaitFlag(storeReadyFlag); } else { WaitEvent(storeReadyFlag); } }
		FixpipeParamsV220 fp{};
		fp.nSize = pn; fp.mSize = m; fp.srcStride = pm16; fp.dstStride = outStride;
		fp.ndNum = 1U; fp.quantPre = QuantMode_t::NoQuant;
		fp.unitFlag = (m % 16U == 0U) ? 3U : 0U;
		if (atomicOutput) { SetAtomicAdd<int32_t>(); }
		else { SetAtomicNone(); }
		Fixpipe(out, c, fp);
		SetAtomicNone();

		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
	}
};

} // namespace NsQuantBatchMatMulV3
#endif
