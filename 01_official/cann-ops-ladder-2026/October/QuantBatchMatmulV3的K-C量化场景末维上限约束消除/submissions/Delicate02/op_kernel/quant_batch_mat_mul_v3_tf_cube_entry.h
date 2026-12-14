#ifndef QUANT_BATCH_MAT_MUL_V3_TF_CUBE_ENTRY_H
#define QUANT_BATCH_MAT_MUL_V3_TF_CUBE_ENTRY_H
#include "kernel_operator.h"
#include "quant_batch_mat_mul_v3_raw_split_k.h"
#include "quant_batch_mat_mul_v3_split_k_mmad.h"
#include "quant_batch_mat_mul_v3_tiling_data.h"

namespace NsQuantBatchMatMulV3 {

template<uint32_t M_CAP, uint32_t N_CAP, bool TILE_MAJOR_C = false, uint32_t ATOMIC_PLANES = 0U,
	bool WIDE_A_TF = true>
__aicore__ inline void RunTfSplitKCubeEntryBounded(GM_ADDR x1, GM_ADDR x2,
	GM_ADDR workspace, const QuantBatchMatMulV3TilingData* td)
{
	using namespace AscendC;
	const uint32_t core = GetBlockIdx(), workers = td->matmulTiling.usedCoreNum;
	if (core >= workers) { return; }
	const uint32_t m = td->m, n = td->n, k = td->k;

	const uint32_t singleK = td->matmulTiling.singleCoreK;
	uint32_t firstK = core * singleK;
	uint32_t countK = firstK < k ? (k - firstK < singleK ? k - firstK : singleK) : 0U;
	if (k % 32U == 0U) {
		const uint32_t totalBlocks = k / 32U;
		const uint32_t baseBlocks = totalBlocks / workers;
		const uint32_t extra = totalBlocks % workers;
		firstK = (core * baseBlocks + (core < extra ? core : extra)) * 32U;
		countK = (baseBlocks + (core < extra ? 1U : 0U)) * 32U;
	}

	constexpr bool USE_ATOMIC = ATOMIC_PLANES > 0U;
	static_assert(!USE_ATOMIC || !TILE_MAJOR_C, "Atomic planes write contiguous row-major partials");
	const uint32_t activePlanes = USE_ATOMIC ?
		(ATOMIC_PLANES < workers ? ATOMIC_PLANES : workers) : workers;
	const uint32_t dstSlot = USE_ATOMIC ? (core % activePlanes) : core;
	const uint16_t readyFlag = USE_ATOMIC ? QBM_ZERO_TO_AIC_FLAG : 0U;

	GlobalTensor<int8_t> a, b;
	GlobalTensor<int32_t> partial;
	a.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1), static_cast<uint64_t>(m) * k);
	b.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2), static_cast<uint64_t>(n) * k);
	if (td->inputL2BypassOffset != 0UL) {
		a.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
		b.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
	}
	partial.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace),
		static_cast<uint64_t>(activePlanes) * m * n);

	if (countK == 0U) {
		if constexpr (USE_ATOMIC) { WaitEvent(QBM_ZERO_TO_AIC_FLAG); }
	} else {
		QuantBatchMatMulV3SplitKMmad<true, false, M_CAP, N_CAP,
			false, false, false, TILE_MAJOR_C, false,
			(WIDE_A_TF && M_CAP == 128U && N_CAP == 64U)> engine;
		if constexpr (M_CAP == 128U && N_CAP == 64U) {
			if (m == M_CAP && n == N_CAP) {
				engine.Compute(a[static_cast<uint64_t>(firstK) * M_CAP],
					b[static_cast<uint64_t>(firstK) * N_CAP],
					partial[static_cast<uint64_t>(dstSlot) * (TILE_MAJOR_C ? 16U : M_CAP) * N_CAP],
					M_CAP, N_CAP, countK, M_CAP, N_CAP, TILE_MAJOR_C ? workers : N_CAP,
					false, false, false, USE_ATOMIC, false, false, 0U, 0U, false, true,
					QBM_SPLIT_PACK_STAGE_K, readyFlag);
			} else {
				const bool tm = !USE_ATOMIC && TILE_MAJOR_C && (m % 16U == 0U);
				engine.Compute(a[static_cast<uint64_t>(firstK) * m],
					b[static_cast<uint64_t>(firstK) * n],
					partial[static_cast<uint64_t>(dstSlot) * (tm ? 16U : m) * n],
					m, n, countK, m, n, tm ? workers : n,
					false, false, false, USE_ATOMIC, false, false, 0U, 0U, false, true,
					QBM_SPLIT_PACK_STAGE_K, readyFlag);
			}
		} else {
			engine.Compute(a[static_cast<uint64_t>(firstK) * m],
				b[static_cast<uint64_t>(firstK) * n],
				partial[static_cast<uint64_t>(dstSlot) * (TILE_MAJOR_C ? 16U : m) * n],
				m, n, countK, m, n, TILE_MAJOR_C ? workers : n,
				false, false, false, USE_ATOMIC, false, false, 0U, 0U, false, true,
				QBM_SPLIT_PACK_STAGE_K, readyFlag);
		}
	}
	CrossCoreSetFlag<0, PIPE_FIX>(SYNC_AIC_FLAG);
	CrossCoreWaitFlag(SYNC_AIC_FLAG);
	NotifyEvent<PIPE_FIX>(4U);
}

template<uint32_t ATOMIC_PLANES = 0U>
__aicore__ inline void RunTfSplitKCubeEntry(GM_ADDR x1, GM_ADDR x2,
	GM_ADDR workspace, const QuantBatchMatMulV3TilingData* td)
{
	RunTfSplitKCubeEntryBounded<128U, 128U, false, ATOMIC_PLANES>(x1, x2, workspace, td);
}


template<uint32_t STAGES = 2U, uint32_t L1_K = 1280U, bool USE_FLOAT_ND = true,
	bool BYPASS_L2 = false, bool CONTIG_ND1 = true, uint32_t ATOMIC_PLANES = 2U>
class QbmRawTnSplitKEngine {
	static constexpr uint32_t MAX_M = 128U, MAX_N = 64U, L0_K = 256U;
	static constexpr uint32_t A1_SLOT = MAX_M * L1_K;
	static constexpr uint32_t B1_SLOT = MAX_N * L1_K;
	static_assert(STAGES == 2U || STAGES == 4U, "STAGES");
	static_assert(STAGES * (A1_SLOT + B1_SLOT) <= 512U * 1024U, "L1 capacity");
	static_assert(2U * MAX_M * L0_K <= 64U * 1024U && 2U * MAX_N * L0_K <= 64U * 1024U, "L0");
	static_assert(MAX_M * MAX_N * 4U <= 128U * 1024U, "L0C");

	__aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
	__aicore__ inline event_t StageEv(uint32_t slot)
	{
		return static_cast<event_t>(slot < 2U ? 2U + slot : 4U + slot);
	}

	__aicore__ inline void CopyMat(AscendC::LocalTensor<int8_t> dst,
		AscendC::GlobalTensor<int8_t> src, uint32_t rows, uint32_t cols, uint32_t stride)
	{
		using namespace AscendC;
		Nd2NzParams p{};
		if constexpr (CONTIG_ND1) {
			p.ndNum = 1U; p.nValue = rows; p.dstNzC0Stride = rows; p.dstNzNStride = 1U;
			if constexpr (USE_FLOAT_ND) {
				GlobalTensor<float> v;
				v.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
				if constexpr (BYPASS_L2) { v.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE); }
				p.dValue = cols / 4U; p.srcDValue = stride / 4U;
				DataCopy(dst.template ReinterpretCast<float>(), v, p);
			} else {
				GlobalTensor<int8_t> v;
				v.SetGlobalBuffer(const_cast<__gm__ int8_t*>(src.GetPhyAddr()));
				if constexpr (BYPASS_L2) { v.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE); }
				p.dValue = cols; p.srcDValue = stride;
				DataCopy(dst, v, p);
			}
		} else {
			p.ndNum = static_cast<uint16_t>(rows / 32U); p.nValue = 32U;
			p.dstNzC0Stride = 32U; p.dstNzNStride = 1U;
			if constexpr (USE_FLOAT_ND) {
				GlobalTensor<float> v;
				v.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
				if constexpr (BYPASS_L2) { v.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE); }
				p.dValue = cols / 4U; p.srcDValue = stride / 4U;
				p.srcNdMatrixStride = static_cast<uint16_t>(32U * stride / 4U);
				p.dstNzMatrixStride = static_cast<uint16_t>(32U * cols / 4U);
				DataCopy(dst.template ReinterpretCast<float>(), v, p);
			} else {
				GlobalTensor<int8_t> v;
				v.SetGlobalBuffer(const_cast<__gm__ int8_t*>(src.GetPhyAddr()));
				if constexpr (BYPASS_L2) { v.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE); }
				p.dValue = cols; p.srcDValue = stride;
				p.srcNdMatrixStride = static_cast<uint16_t>(32U * stride);
				p.dstNzMatrixStride = static_cast<uint16_t>(32U * cols);
				DataCopy(dst, v, p);
			}
		}
	}

public:
	static __aicore__ inline bool Supports(const QuantBatchMatMulV3TilingData* td)
	{
		const uint32_t m = td->m, n = td->n, k = td->k;
		const uint32_t workers = td->matmulTiling.usedCoreNum;
		return m >= 32U && m <= MAX_M && n >= 32U && n <= MAX_N &&
			m % 32U == 0U && n % 32U == 0U && k % 32U == 0U && k >= 32U * workers &&
			(static_cast<uint64_t>(m + n) * k >= 8UL * 1024UL * 1024UL);
	}
	__aicore__ inline void Run(GM_ADDR x1, GM_ADDR x2, GM_ADDR workspace,
		const QuantBatchMatMulV3TilingData* td)
	{
		using namespace AscendC;
		const uint32_t core = GetBlockIdx(), workers = td->matmulTiling.usedCoreNum;
		if (core >= workers) { return; }
		const uint32_t m = td->m, n = td->n, k = td->k;
		const uint32_t totalBlocks = k / 32U;
		const uint32_t baseBlocks = totalBlocks / workers;
		const uint32_t extra = totalBlocks % workers;
		const uint32_t firstK = (core * baseBlocks + (core < extra ? core : extra)) * 32U;
		const uint32_t countK = (baseBlocks + (core < extra ? 1U : 0U)) * 32U;

		constexpr bool USE_ATOMIC = (ATOMIC_PLANES > 0U);
		const uint32_t activePlanes = USE_ATOMIC ? (ATOMIC_PLANES < workers ? ATOMIC_PLANES : workers) : workers;
		const uint32_t dstSlot = USE_ATOMIC ? (core % activePlanes) : core;

		GlobalTensor<int8_t> a, b;
		GlobalTensor<int32_t> partial;
		a.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1), static_cast<uint64_t>(m) * k);
		b.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2), static_cast<uint64_t>(n) * k);
		partial.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace),
			static_cast<uint64_t>(activePlanes) * m * n);

		if (countK == 0U) {
			if constexpr (USE_ATOMIC) { WaitEvent(QBM_ZERO_TO_AIC_FLAG); }
			CrossCoreSetFlag<0, PIPE_FIX>(SYNC_AIC_FLAG);
			CrossCoreWaitFlag(SYNC_AIC_FLAG);
			NotifyEvent<PIPE_FIX>(4U);
			return;
		}

		auto aBase = a[static_cast<uint64_t>(firstK) * m];
		auto bBase = b[static_cast<uint64_t>(firstK) * n];
		SetMMLayoutTransform(false);
		LocalTensor<int8_t> a1(TPosition::A1, 0U, STAGES * A1_SLOT);
		LocalTensor<int8_t> b1(TPosition::B1, STAGES * A1_SLOT, STAGES * B1_SLOT);
		LocalTensor<int8_t> a2(TPosition::A2, 0U, 2U * MAX_M * L0_K);
		LocalTensor<int8_t> b2(TPosition::B2, 0U, 2U * MAX_N * L0_K);
		LocalTensor<int32_t> c(TPosition::CO1, 0U, MAX_M * MAX_N);

		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
		if constexpr (STAGES == 4U) {
			SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
			SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
		}
		SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID5);

		const uint32_t totalSlabs = (countK + L1_K - 1U) / L1_K;
		const uint32_t seedCount = Min(STAGES - 1U, totalSlabs);
		for (uint32_t s = 0U; s < seedCount; ++s) {
			const uint32_t sk = s * L1_K, ck = Min(L1_K, countK - sk);
			const event_t ev = StageEv(s);
			WaitFlag<HardEvent::MTE1_MTE2>(ev);
			CopyMat(b1[s * B1_SLOT], bBase[static_cast<uint64_t>(sk) * n], ck, n, n);
			CopyMat(a1[s * A1_SLOT], aBase[static_cast<uint64_t>(sk) * m], ck, m, m);
			SetFlag<HardEvent::MTE2_MTE1>(ev);
		}

		uint32_t operation = 0U;
		for (uint32_t ki = 0U, slab = 0U; ki < countK; ki += L1_K, ++slab) {
			const uint32_t slot = slab & (STAGES - 1U);
			const uint32_t slabK = Min(L1_K, countK - ki);
			const uint32_t futStart = ki + (STAGES - 1U) * L1_K;
			if (futStart < countK) {
				const uint32_t next = (slab + STAGES - 1U) & (STAGES - 1U);
				const event_t nev = StageEv(next);
				const uint32_t nextK = Min(L1_K, countK - futStart);
				WaitFlag<HardEvent::MTE1_MTE2>(nev);
				CopyMat(b1[next * B1_SLOT], bBase[static_cast<uint64_t>(futStart) * n], nextK, n, n);
				CopyMat(a1[next * A1_SLOT], aBase[static_cast<uint64_t>(futStart) * m], nextK, m, m);
				SetFlag<HardEvent::MTE2_MTE1>(nev);
			}
			const event_t curEv = StageEv(slot);
			WaitFlag<HardEvent::MTE2_MTE1>(curEv);
			for (uint32_t inner = 0U; inner < slabK; inner += L0_K, ++operation) {
				const uint32_t ck = Min(L0_K, slabK - inner);
				const uint32_t operand = operation & 1U;
				const event_t reuseEv = static_cast<event_t>(4U + operand);
				WaitFlag<HardEvent::M_MTE1>(reuseEv);
				auto al = a2[operand * MAX_M * L0_K];
				auto bl = b2[operand * MAX_N * L0_K];
				if constexpr (CONTIG_ND1) {
					LoadData2dTransposeParams ap{};
					ap.repeatTimes = ck / 32U; ap.srcStride = 1U;
					ap.dstGap = 0U; ap.dstFracGap = ck / 32U - 1U;
					if (m == MAX_M) {
						#pragma unroll
						for (uint32_t row = 0U; row < MAX_M; row += 32U) {
							LoadDataWithTranspose(al[row * ck],
								a1[slot * A1_SLOT + row * slabK + inner * 32U], ap);
						}
					} else {
						for (uint32_t row = 0U; row < m; row += 32U) {
							LoadDataWithTranspose(al[row * ck],
								a1[slot * A1_SLOT + row * slabK + inner * 32U], ap);
						}
					}
					LoadData2dTransposeParams bp{};
					bp.repeatTimes = ck / 32U; bp.srcStride = 1U;
					bp.dstGap = n / 16U - 1U; bp.dstFracGap = 0U;
					if (n == MAX_N) {
						#pragma unroll
						for (uint32_t col = 0U; col < MAX_N; col += 32U) {
							LoadDataWithTranspose(bl[col * 32U],
								b1[slot * B1_SLOT + col * slabK + inner * 32U], bp);
						}
					} else {
						for (uint32_t col = 0U; col < n; col += 32U) {
							LoadDataWithTranspose(bl[col * 32U],
								b1[slot * B1_SLOT + col * slabK + inner * 32U], bp);
						}
					}
				} else {
					LoadData2dTransposeParams ap{};
					ap.repeatTimes = ck / 32U; ap.srcStride = m / 32U;
					ap.dstGap = 0U; ap.dstFracGap = ck / 32U - 1U;
					if (m == MAX_M) {
						#pragma unroll
						for (uint32_t row = 0U; row < MAX_M; row += 32U) {
							LoadDataWithTranspose(al[row * ck],
								a1[slot * A1_SLOT + inner * MAX_M + row * 32U], ap);
						}
					} else {
						for (uint32_t row = 0U; row < m; row += 32U) {
							LoadDataWithTranspose(al[row * ck],
								a1[slot * A1_SLOT + inner * m + row * 32U], ap);
						}
					}
					LoadData2dTransposeParams bp{};
					bp.repeatTimes = (ck / 32U) * (n / 32U); bp.srcStride = 1U;
					bp.dstGap = 1U; bp.dstFracGap = 0U;
					LoadDataWithTranspose(bl, b1[slot * B1_SLOT + inner * n], bp);
				}
				if (inner + ck >= slabK) { SetFlag<HardEvent::MTE1_MTE2>(curEv); }
				SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
				WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
				MmadParams mp{};
				mp.m = m; mp.n = n; mp.k = ck;
				mp.cmatrixInitVal = (ki == 0U && inner == 0U);
				mp.unitFlag = 0U;
				Mmad(c, al, bl, mp);
				if (m * n < 10U * 256U) { PipeBarrier<PIPE_M>(); }
				SetFlag<HardEvent::M_MTE1>(reuseEv);
			}
		}
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
		if constexpr (STAGES == 4U) {
			WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
			WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
		}
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
		SetFlag<HardEvent::M_FIX>(EVENT_ID0);
		WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
		if constexpr (USE_ATOMIC) {
			WaitEvent(QBM_ZERO_TO_AIC_FLAG);
			SetAtomicAdd<int32_t>();
		} else {
			SetAtomicNone();
		}
		FixpipeParamsV220 fp{};
		fp.mSize = m; fp.nSize = n; fp.srcStride = m; fp.dstStride = n;
		fp.ndNum = 1U; fp.quantPre = QuantMode_t::NoQuant; fp.unitFlag = 0U;
		Fixpipe(partial[static_cast<uint64_t>(dstSlot) * m * n], c, fp);
		SetAtomicNone();
		CrossCoreSetFlag<0, PIPE_FIX>(SYNC_AIC_FLAG);
		CrossCoreWaitFlag(SYNC_AIC_FLAG);
		NotifyEvent<PIPE_FIX>(4U);
	}
};

}
#endif
