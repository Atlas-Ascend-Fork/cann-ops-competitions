#ifndef QUANT_BATCH_MAT_MUL_V3_ROW_MATRIX_H
#define QUANT_BATCH_MAT_MUL_V3_ROW_MATRIX_H
#include "kernel_operator.h"
#include "quant_batch_mat_mul_v3_tiling_data.h"

namespace NsQuantBatchMatMulV3 {
template<uint32_t SLAB_K = 512U, uint32_t STAGE_CNT = 3U, bool BYPASS_B_L2 = false,
	bool ATOMIC_OUT = false>
class QuantBatchMatMulV3RowMatrix {
	static constexpr uint32_t PM = 16U, PA = 16U, NC = 256U;
	static constexpr uint32_t MAX_K = 4096U, LK = SLAB_K, TK = 128U, STAGES = STAGE_CNT;
	static constexpr uint32_t MAX_SPLITS = 20U;
	static constexpr uint16_t READY = 9U, GLOBAL_DONE = 0U;
	static constexpr uint16_t ZERO_AIV_FLAG = 1U, ZERO_TO_AIC_FLAG = 6U;
	static_assert(STAGES >= 2U && STAGES <= 5U, "Stage events fit IDs 1,2,3,6,7");
	static_assert(PA * MAX_K + STAGES * NC * LK <= 512U * 1024U, "L1 capacity");
	static_assert(PM * MAX_K == 64U * 1024U, "Resident A0 capacity");
	static_assert(2U * NC * TK == 64U * 1024U, "Paired B0 capacity");
	__aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
	__aicore__ inline event_t StageEvent(uint32_t slot)
	{
		if (slot < 2U) { return static_cast<event_t>(2U + slot); }
		if (slot < 4U) { return static_cast<event_t>(4U + slot); }
		return EVENT_ID1;
	}
	__aicore__ inline void CopyB(AscendC::LocalTensor<int8_t> dst,
		AscendC::GlobalTensor<int8_t> src, uint32_t k, uint32_t n)
	{
		AscendC::Nd2NzParams p{};
		if (k % 32U == 0U && 32U * n <= 65535U) {
			p.ndNum = static_cast<uint16_t>(k / 32U);
			p.nValue = 32U; p.dValue = n;
			p.srcNdMatrixStride = static_cast<uint16_t>(32U * n);
			p.srcDValue = n;
			p.dstNzC0Stride = 32U; p.dstNzNStride = 1U;
			p.dstNzMatrixStride = static_cast<uint16_t>(32U * n);
		} else {
			const uint32_t paddedK = (k + 31U) / 32U * 32U;
			p.ndNum = 1U;
			p.nValue = static_cast<uint16_t>(k); p.dValue = n;
			p.srcDValue = n;
			p.dstNzC0Stride = static_cast<uint16_t>(paddedK); p.dstNzNStride = 1U;
		}
		AscendC::DataCopy(dst, src, p);
	}
	__aicore__ inline void Compute(AscendC::GlobalTensor<int8_t> a,
		AscendC::GlobalTensor<int8_t> b, AscendC::GlobalTensor<int32_t> out,
		uint32_t k, uint32_t n)
	{
		using namespace AscendC;
		SetMMLayoutTransform(true);
		LocalTensor<int8_t> a1(TPosition::A1, 0U, PA * MAX_K);
		LocalTensor<int8_t> b1(TPosition::B1, PA * MAX_K, STAGES * NC * LK);
		LocalTensor<int8_t> a0(TPosition::A2, 0U, PM * MAX_K);
		LocalTensor<int8_t> b0(TPosition::B2, 0U, 2U * NC * TK);
		LocalTensor<int32_t> c0(TPosition::CO1, 0U, PM * NC);
		Nd2NzParams ap{};
		ap.ndNum = 1U; ap.nValue = 1U; ap.dValue = k; ap.srcDValue = k;
		ap.dstNzC0Stride = PA; ap.dstNzNStride = 1U;
		DataCopy(a1, a, ap);
		SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
		#pragma unroll
		for (uint32_t s = 0U; s < STAGES; ++s) {
			SetFlag<HardEvent::MTE1_MTE2>(StageEvent(s));
		}
		const uint32_t totalSlabs = (k + LK - 1U) / LK;
		for (uint32_t seed = 0U; seed < Min(STAGES - 1U, totalSlabs); ++seed) {
			const event_t e = StageEvent(seed);
			const uint32_t seedStart = seed * LK;
			WaitFlag<HardEvent::MTE1_MTE2>(e);
			CopyB(b1[seed * NC * LK], b[static_cast<uint64_t>(seedStart) * n],
				Min(LK, k - seedStart), n);
			SetFlag<HardEvent::MTE2_MTE1>(e);
		}
		WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
		LoadData2DParams lp{};
		lp.repeatTimes = static_cast<uint8_t>(k / 32U);
		lp.srcStride = PA / PM;
		LoadData(a0, a1, lp);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
		uint32_t operation = 0U;
		uint32_t slot = 0U, nextSlot = STAGES - 1U;
		for (uint32_t first = 0U; first < k; first += LK) {
			const uint32_t groupK = Min(LK, k - first);
			const uint32_t futureStart = first + (STAGES - 1U) * LK;
			if (futureStart < k) {
				const event_t e = StageEvent(nextSlot);
				WaitFlag<HardEvent::MTE1_MTE2>(e);
				CopyB(b1[nextSlot * NC * LK], b[static_cast<uint64_t>(futureStart) * n],
					Min(LK, k - futureStart), n);
				SetFlag<HardEvent::MTE2_MTE1>(e);
				if (++nextSlot == STAGES) { nextSlot = 0U; }
			}
			const event_t curEv = StageEvent(slot);
			WaitFlag<HardEvent::MTE2_MTE1>(curEv);
			for (uint32_t inner = 0U; inner < groupK; inner += TK, ++operation) {
				const uint32_t ck = Min(TK, groupK - inner), bs = operation & 1U;
				const event_t e = static_cast<event_t>(4U + bs);
				WaitFlag<HardEvent::M_MTE1>(e);
				auto bl = b0[bs * NC * TK];
				if (groupK % 32U == 0U && 32U * n <= 65535U) {
					LoadData2dTransposeParams bp{};
					bp.repeatTimes = static_cast<uint8_t>((ck / 32U) * (n / 32U));
					bp.srcStride = 1U;
					bp.dstGap = 1U; bp.dstFracGap = 0U;
					LoadDataWithTranspose(bl, b1[slot * NC * LK + inner * n], bp);
				} else {
					const uint32_t paddedGroupK = (groupK + 31U) / 32U * 32U;
					LoadData2dTransposeParams bp{};
					bp.repeatTimes = static_cast<uint8_t>(n / 32U);
					bp.srcStride = static_cast<uint16_t>(paddedGroupK / 32U);
					bp.dstGap = 1U; bp.dstFracGap = 0U;
					for (uint32_t g = 0U; g < ck / 32U; ++g) {
						LoadDataWithTranspose(bl[g * n * 32U],
							b1[slot * NC * LK + (inner + g * 32U) * 32U], bp);
					}
				}
				if (inner + ck == groupK) {
					SetFlag<HardEvent::MTE1_MTE2>(curEv);
				}
				SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
				WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
				MmadParams mp{};
				mp.m = PM; mp.n = n; mp.k = ck;
				mp.cmatrixInitVal = first == 0U && inner == 0U;
				mp.unitFlag = ATOMIC_OUT ? 0U : ((first + inner + ck == k) ? 3U : 2U);
				Mmad(c0, a0[(first + inner) * PM], bl, mp);
				SetFlag<HardEvent::M_MTE1>(e);
			}
			if (++slot == STAGES) { slot = 0U; }
		}
		if constexpr (ATOMIC_OUT) {
			SetFlag<HardEvent::M_FIX>(EVENT_ID0);
			WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
			WaitEvent(ZERO_TO_AIC_FLAG);
		}
		FixpipeParamsV220 fp{};
		fp.nSize = n; fp.mSize = 1U; fp.srcStride = PM; fp.dstStride = n;
		fp.ndNum = 1U; fp.quantPre = QuantMode_t::NoQuant;
		fp.unitFlag = ATOMIC_OUT ? 0U : 3U;
		if constexpr (ATOMIC_OUT) { SetAtomicAdd<int32_t>(); }
		else { SetAtomicNone(); }
		Fixpipe(out, c0, fp);
		SetAtomicNone();
		#pragma unroll
		for (uint32_t s = 0U; s < STAGES; ++s) {
			WaitFlag<HardEvent::MTE1_MTE2>(StageEvent(s));
		}
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
	}
public:
	__aicore__ inline void Run(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR token,
		GM_ADDR output, GM_ADDR workspace, AscendC::TPipe* pipe,
		const QuantBatchMatMulV3TilingData* td)
	{
		using namespace AscendC;
		const uint32_t n = td->n, k = td->k, splits = td->matmulTiling.usedCoreNum;
		const uint32_t singleK = td->matmulTiling.singleCoreK, worker = GetBlockIdx();
		if (worker >= splits) { return; }
		GlobalTensor<int8_t> a, b;
		GlobalTensor<int32_t> partial;
		GlobalTensor<float> channels, tokens;
		GlobalTensor<bfloat16_t> dst;
		a.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1), k);
		b.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2), static_cast<uint64_t>(k) * n);
		if constexpr (BYPASS_B_L2) {
			if ((n % 32U == 0U) && (static_cast<uint64_t>(k) * n >= 8UL * 1024UL * 1024UL)) {
				b.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
			}
		}
		partial.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace),
			ATOMIC_OUT ? n : splits * n);
		channels.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale), td->scaleLen);
		tokens.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(token), 1U);
		dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output), n);
		if ASCEND_IS_AIC {
			uint32_t first = worker * singleK;
			uint32_t countK = Min(singleK, k - first);
			if (k % 32U == 0U) {
				const uint32_t totalBlocks = k / 32U;
				const uint32_t baseBlocks = totalBlocks / splits;
				const uint32_t extra = totalBlocks % splits;
				const uint32_t cf = (worker * baseBlocks + (worker < extra ? worker : extra)) * 32U;
				const uint32_t cc = (baseBlocks + (worker < extra ? 1U : 0U)) * 32U;
				if (cc <= MAX_K) { first = cf; countK = cc; }
			}
			Compute(a[first], b[static_cast<uint64_t>(first) * n],
				ATOMIC_OUT ? partial : partial[worker * n], countK, n);
			CrossCoreSetFlag<0, PIPE_FIX>(GLOBAL_DONE);
			CrossCoreWaitFlag(GLOBAL_DONE);
			CrossCoreSetFlag<2, PIPE_FIX>(READY);
		}
		if ASCEND_IS_AIV {
			(void)pipe;
			if constexpr (ATOMIC_OUT) {
				if (worker == 0U) {
					LocalTensor<int32_t> zeros(TPosition::VECCALC, 0U, NC);
					Duplicate(zeros, static_cast<int32_t>(0), n);
					SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
					WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
					DataCopy(partial, zeros, n);
				}
				CrossCoreSetFlag<0, PIPE_MTE3>(ZERO_AIV_FLAG);
				CrossCoreWaitFlag(ZERO_AIV_FLAG);
				NotifyEvent<PIPE_MTE3>(ZERO_TO_AIC_FLAG);
				if (worker != 0U) {
					CrossCoreWaitFlag<2, PIPE_MTE2>(READY);
					return;
				}
				SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
				WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
			} else if (worker != 0U) {
				CrossCoreWaitFlag<2, PIPE_MTE2>(READY);
				return;
			}
			constexpr uint32_t OFF_VALUES = 0U;
			constexpr uint32_t OFF_FP32 = MAX_SPLITS * NC * sizeof(int32_t);
			constexpr uint32_t OFF_SCALE = OFF_FP32 + NC * sizeof(float);
			constexpr uint32_t OFF_OUT = OFF_SCALE + NC * sizeof(float);
			LocalTensor<int32_t> values(TPosition::VECCALC, OFF_VALUES, MAX_SPLITS * NC);
			LocalTensor<float> fp32(TPosition::VECCALC, OFF_FP32, NC);
			LocalTensor<float> scaleLocal(TPosition::VECCALC, OFF_SCALE, NC);
			LocalTensor<bfloat16_t> outLocal(TPosition::VECCALC, OFF_OUT, NC);
			const float tokenScale = tokens.GetValue(0U);
			float fusedScalar = tokenScale;
			if (td->scaleLen == 1U) {
				fusedScalar = channels.GetValue(0U) * tokenScale;
			} else {
				DataCopy(scaleLocal, channels, n);
				SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
				WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
				Muls(scaleLocal, scaleLocal, tokenScale, n);
				PipeBarrier<PIPE_V>();
			}
			CrossCoreWaitFlag<2, PIPE_MTE2>(READY);
			if constexpr (ATOMIC_OUT) {
				DataCopy(values, partial, n);
			} else {
				DataCopy(values, partial, splits * n);
			}
			SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
			WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
			if constexpr (!ATOMIC_OUT) {
				for (uint32_t active = splits; active > 1U;) {
					const uint32_t keep = (active + 1U) / 2U;
					Add(values, values, values[keep * n], (active / 2U) * n);
					PipeBarrier<PIPE_V>();
					active = keep;
				}
			}
			Cast(fp32, values, RoundMode::CAST_RINT, n);
			PipeBarrier<PIPE_V>();
			if (td->scaleLen == 1U) { Muls(fp32, fp32, fusedScalar, n); }
			else { Mul(fp32, fp32, scaleLocal, n); }
			PipeBarrier<PIPE_V>();
			Cast(outLocal, fp32, RoundMode::CAST_RINT, n);
			SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
			WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
			DataCopy(dst, outLocal, n);
			PipeBarrier<PIPE_MTE3>();
		}
	}
};
}
#endif
