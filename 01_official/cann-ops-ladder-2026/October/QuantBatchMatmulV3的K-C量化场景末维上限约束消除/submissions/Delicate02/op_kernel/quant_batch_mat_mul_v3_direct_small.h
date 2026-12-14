#ifndef QUANT_BATCH_MAT_MUL_V3_DIRECT_SMALL_H
#define QUANT_BATCH_MAT_MUL_V3_DIRECT_SMALL_H
#include "kernel_operator.h"
#include "quant_batch_mat_mul_v3_split_k_mmad.h"
#include "quant_batch_mat_mul_v3_raw_split_k.h"

namespace NsQuantBatchMatMulV3 {
// A bounded output is split only over K. Every worker writes its own INT32
// plane, then AIV reduces planes and applies both FP32 scales once.
template<bool TA, bool TB, uint32_t TILE_ELEMS = 512U, bool PRE_FUSE = true>
class QuantBatchMatMulV3DirectSmall {
	static constexpr uint32_t TILE = TILE_ELEMS, SPLITS = 20U;
	static constexpr uint32_t TOKENS = TILE / 32U;
	static_assert(TILE == 512U || TILE == 1024U, "Bounded epilogue UB capacity");
	__aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
public:
	__aicore__ inline void Run(GM_ADDR x1, GM_ADDR x2, GM_ADDR scales,
		GM_ADDR tokens, GM_ADDR output, GM_ADDR workspace, AscendC::TPipe* pipe,
		const QuantBatchMatMulV3TilingData* td)
	{
		using namespace AscendC;
		const uint32_t m = td->m, n = td->n, k = td->k;
		const uint32_t stride = (n + 31U) / 32U * 32U;
		const uint32_t singleK = td->matmulTiling.singleCoreK;
		const uint32_t workers = td->matmulTiling.usedCoreNum;
		uint32_t core = GetBlockIdx();
		if ASCEND_IS_AIV { core /= static_cast<uint32_t>(GetTaskRation()); }
		if (core >= workers) { return; }
		const uint64_t plane = static_cast<uint64_t>(m) * stride;
		GlobalTensor<int8_t> a, b;
		GlobalTensor<int32_t> partial;
		GlobalTensor<float> channelGm, tokenGm;
		GlobalTensor<bfloat16_t> out;
		a.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1), static_cast<uint64_t>(m) * k);
		b.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2), static_cast<uint64_t>(n) * k);
		partial.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace), plane * workers);
		channelGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales), td->scaleLen);
		tokenGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tokens), m);
		out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output), static_cast<uint64_t>(m) * n);
		if ASCEND_IS_AIC {
			if (static_cast<uint64_t>(m + n) * k >= 8UL * 1024UL * 1024UL) {
				a.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
				b.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
			}
			uint32_t firstK = core * singleK, blockK = firstK < k ? Min(singleK, k - firstK) : 0U;
			if (k % 32U == 0U && (k / 32U) >= workers) {
				const uint32_t tb = k / 32U, bb = tb / workers, ex = tb % workers;
				firstK = (core * bb + (core < ex ? core : ex)) * 32U;
				blockK = (bb + (core < ex ? 1U : 0U)) * 32U;
			}
			QuantBatchMatMulV3SplitKMmad<TA, TB> engine;
			engine.Compute(a[TA ? static_cast<uint64_t>(firstK) * m : firstK],
				b[TB ? firstK : static_cast<uint64_t>(firstK) * n],
				partial[core * plane], m, stride, blockK, TA ? m : k,
				TB ? k : n, stride, false, false, false, false, !TA, TB, n);
			CrossCoreSetFlag<0, PIPE_FIX>(SYNC_AIC_FLAG);
			CrossCoreWaitFlag(SYNC_AIC_FLAG);
			NotifyEvent<PIPE_FIX>(4U);
		}
		if ASCEND_IS_AIV {
			(void)pipe;
			const uint32_t vector = GetBlockIdx(), vectors = workers * GetTaskRation();
			const uint32_t rowsPerVector = Min(TILE / stride, (m + vectors - 1U) / vectors);
			const uint32_t firstRow = vector * rowsPerVector;
			if (firstRow >= m) { WaitEvent(4U); return; }
			const uint32_t rows = Min(rowsPerVector, m - firstRow), elems = rows * stride;
			constexpr uint32_t PLANES_BYTES = SPLITS * TILE * sizeof(int32_t);
			constexpr uint32_t FP_BYTES = TILE * sizeof(float);
			constexpr uint32_t OUT_BYTES = TILE * sizeof(bfloat16_t);
			constexpr uint32_t META_ELEMS = 128U + TOKENS + TOKENS * 8U + TILE;
			static_assert(PLANES_BYTES + FP_BYTES + OUT_BYTES + META_ELEMS * sizeof(float) <= 192U * 1024U,
				"UB capacity");
			LocalTensor<int32_t> planes;
			LocalTensor<float> fp;
			LocalTensor<bfloat16_t> result;
			LocalTensor<float> channel;
			TBuf<TPosition::VECCALC> planesBuf, fpBuf, outBuf, metaBuf;
			if (pipe != nullptr) {
				pipe->InitBuffer(planesBuf, PLANES_BYTES);
				pipe->InitBuffer(fpBuf, FP_BYTES);
				pipe->InitBuffer(outBuf, OUT_BYTES);
				pipe->InitBuffer(metaBuf, META_ELEMS * sizeof(float));
				planes = planesBuf.Get<int32_t>();
				fp = fpBuf.Get<float>();
				result = outBuf.Get<bfloat16_t>();
				channel = metaBuf.Get<float>();
			} else {
				planes = LocalTensor<int32_t>(TPosition::VECCALC, 0U, SPLITS * TILE);
				fp = LocalTensor<float>(TPosition::VECCALC, PLANES_BYTES, TILE);
				result = LocalTensor<bfloat16_t>(TPosition::VECCALC, PLANES_BYTES + FP_BYTES, TILE);
				channel = LocalTensor<float>(TPosition::VECCALC, PLANES_BYTES + FP_BYTES + OUT_BYTES, META_ELEMS);
			}
			auto token = channel[128U];
			auto broadcast = token[TOKENS];
			auto fused = broadcast[TOKENS * 8U];
			DataCopyParams dp{static_cast<uint16_t>(workers),
				static_cast<uint16_t>(elems / 8U),
				static_cast<uint16_t>((plane - elems) / 8U), 0U};
			DataCopyPadExtParams<float> padding{false, 0U, 0U, 0.0f};
			const float scalarScale = td->scaleLen == 1U ? channelGm.GetValue(0U) : 1.0f;
			if (td->scaleLen != 1U) {
				if (n % 8U == 0U) {
					DataCopy(channel, channelGm, n);
				} else {
					DataCopyExtParams cp{1U, n * 4U, 0U, 0U, 0U};
					DataCopyPad(channel, channelGm, cp, padding);
				}
			}
			if (firstRow % 8U == 0U && rows % 8U == 0U) {
				DataCopy(token, tokenGm[firstRow], rows);
			} else {
				DataCopyExtParams tp{1U, rows * 4U, 0U, 0U, 0U};
				DataCopyPad(token, tokenGm[firstRow], tp, padding);
			}
			if constexpr (PRE_FUSE) {
				// Pre-fuse channel*token scale matrix in UB while AIC computes.
				SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
				WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
				if (td->scaleLen == 1U) {
					Duplicate(channel, scalarScale, n);
				}
				if (n < stride) {
					Duplicate(fused, 0.0f, elems);
				}
				Brcb(broadcast, token, (rows + 7U) / 8U, {1, 8});
				PipeBarrier<PIPE_V>();
				BinaryRepeatParams frp{1, 1, 0, static_cast<uint8_t>(stride / 8U), 0, 1};
				for (uint32_t col = 0U; col < n; col += 64U) {
					Mul(fused[col], channel[col], broadcast, Min(64U, n - col), rows, frp);
				}
				PipeBarrier<PIPE_V>();
			}
			WaitEvent(4U);
			DataCopy(planes, partial[static_cast<uint64_t>(firstRow) * stride], dp);
			SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
			WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
			for (uint32_t active = workers; active > 1U;) {
				const uint32_t keep = (active + 1U) / 2U;
				Add(planes, planes, planes[keep * elems], (active / 2U) * elems);
				PipeBarrier<PIPE_V>();
				active = keep;
			}
			Cast(fp, planes, RoundMode::CAST_RINT, elems);
			if constexpr (PRE_FUSE) {
				PipeBarrier<PIPE_V>();
				Mul(fp, fp, fused, elems);
			} else {
				Brcb(broadcast, token, (rows + 7U) / 8U, {1, 8});
				PipeBarrier<PIPE_V>();
				if (td->scaleLen == 1U) {
					Muls(fp, fp, scalarScale, elems);
				} else {
					BinaryRepeatParams rp{1, 1, 1, static_cast<uint8_t>(stride / 8U),
						static_cast<uint8_t>(stride / 8U), 0};
					for (uint32_t col = 0U; col < n; col += 64U) {
						Mul(fp[col], fp[col], channel[col], Min(64U, n - col), rows, rp);
					}
				}
				PipeBarrier<PIPE_V>();
				BinaryRepeatParams rp{1, 1, 0, static_cast<uint8_t>(stride / 8U),
					static_cast<uint8_t>(stride / 8U), 1};
				for (uint32_t col = 0U; col < n; col += 64U) {
					Mul(fp[col], fp[col], broadcast, Min(64U, n - col), rows, rp);
				}
			}
			PipeBarrier<PIPE_V>();
			Cast(result, fp, RoundMode::CAST_RINT, elems);
			SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
			WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
			if (stride == n && (static_cast<uint64_t>(firstRow) * n) % 16U == 0U && elems % 16U == 0U) {
				DataCopy(out[static_cast<uint64_t>(firstRow) * n], result, elems);
			} else {
				DataCopyExtParams op{static_cast<uint16_t>(rows), n * 2U,
					(stride - n) / 16U, 0U, 0U};
				DataCopyPad(out[static_cast<uint64_t>(firstRow) * n], result, op);
			}
			PipeBarrier<PIPE_MTE3>();
		}
	}
};

template<uint32_t STAGES = 4U, uint32_t L1_K = 640U, bool USE_FLOAT_A = false,
	bool BYPASS_L2 = true, uint32_t ATOMIC_PLANES = 2U>
class QbmRawTtSplitKEngine {
	static constexpr uint32_t L0_K = 256U;
	static_assert(STAGES == 2U || STAGES == 4U, "STAGES");
	__aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
	__aicore__ inline event_t StageEv(uint32_t slot)
	{
		return static_cast<event_t>(slot < 2U ? 2U + slot : 4U + slot);
	}
	__aicore__ inline void CopyA(AscendC::LocalTensor<int8_t> dst,
		AscendC::GlobalTensor<int8_t> src, uint32_t rows, uint32_t m)
	{
		using namespace AscendC;
		Nd2NzParams p{};
		p.ndNum = static_cast<uint16_t>(rows / 32U);
		p.nValue = 32U;
		p.dstNzC0Stride = 32U;
		p.dstNzNStride = 1U;
		if constexpr (USE_FLOAT_A) {
			GlobalTensor<float> v;
			v.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
			if constexpr (BYPASS_L2) { v.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE); }
			p.dValue = m / 4U;
			p.srcDValue = m / 4U;
			p.srcNdMatrixStride = static_cast<uint16_t>(32U * m / 4U);
			p.dstNzMatrixStride = static_cast<uint16_t>(32U * m / 4U);
			DataCopy(dst.template ReinterpretCast<float>(), v, p);
		} else {
			GlobalTensor<int8_t> v;
			v.SetGlobalBuffer(const_cast<__gm__ int8_t*>(src.GetPhyAddr()));
			if constexpr (BYPASS_L2) { v.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE); }
			p.dValue = m;
			p.srcDValue = m;
			p.srcNdMatrixStride = static_cast<uint16_t>(32U * m);
			p.dstNzMatrixStride = static_cast<uint16_t>(32U * m);
			DataCopy(dst, v, p);
		}
	}
	__aicore__ inline void CopyB(AscendC::LocalTensor<int8_t> dst,
		AscendC::GlobalTensor<int8_t> src, uint32_t n, uint32_t slabK, uint32_t kStride)
	{
		using namespace AscendC;
		GlobalTensor<float> v;
		v.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
		if constexpr (BYPASS_L2) { v.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE); }
		Nd2NzParams p{};
		p.ndNum = 1U;
		p.nValue = n;
		p.dValue = slabK / 4U;
		p.srcDValue = kStride / 4U;
		p.dstNzC0Stride = n;
		p.dstNzNStride = 1U;
		DataCopy(dst.template ReinterpretCast<float>(), v, p);
	}
public:
	static __aicore__ inline bool Supports(const QuantBatchMatMulV3TilingData* td)
	{
		const uint32_t m = td->m, n = td->n, k = td->k;
		return m <= 128U && n <= 128U && m % 32U == 0U && n % 16U == 0U &&
			k % 32U == 0U && (k / 4U) <= 65535U &&
			(STAGES * (m + n) * L1_K <= 512U * 1024U);
	}
	__aicore__ inline void RunCube(GM_ADDR x1, GM_ADDR x2, GM_ADDR workspace,
		const QuantBatchMatMulV3TilingData* td)
	{
		using namespace AscendC;
		const uint32_t core = GetBlockIdx(), workers = td->matmulTiling.usedCoreNum;
		if (core >= workers) { return; }
		const uint32_t m = td->m, n = td->n, k = td->k;
		const uint32_t stride = (n + 31U) / 32U * 32U;
		const uint32_t grain = (k % 512U == 0U && k / 512U >= workers) ? 512U : 32U;
		const uint32_t totalBlocks = k / grain;
		const uint32_t baseBlocks = totalBlocks / workers;
		const uint32_t extra = totalBlocks % workers;
		const uint32_t firstK = (core * baseBlocks + (core < extra ? core : extra)) * grain;
		const uint32_t countK = (baseBlocks + (core < extra ? 1U : 0U)) * grain;

		constexpr bool USE_ATOMIC = (ATOMIC_PLANES > 0U);
		const uint32_t activePlanes = USE_ATOMIC ? (ATOMIC_PLANES < workers ? ATOMIC_PLANES : workers) : workers;
		const uint32_t dstSlot = USE_ATOMIC ? (core % activePlanes) : core;
		const uint64_t plane = static_cast<uint64_t>(m) * stride;

		GlobalTensor<int8_t> a, b;
		GlobalTensor<int32_t> partial;
		a.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1), static_cast<uint64_t>(m) * k);
		b.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2), static_cast<uint64_t>(n) * k);
		partial.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace), plane * activePlanes);

		if (countK == 0U) {
			if constexpr (USE_ATOMIC) { WaitEvent(QBM_ZERO_TO_AIC_FLAG); }
			CrossCoreSetFlag<0, PIPE_FIX>(SYNC_AIC_FLAG);
			CrossCoreWaitFlag(SYNC_AIC_FLAG);
			NotifyEvent<PIPE_FIX>(4U);
			return;
		}

		const uint32_t a1Slot = m * L1_K;
		const uint32_t b1Slot = n * L1_K;
		auto aBase = a[static_cast<uint64_t>(firstK) * m];
		auto bBase = b[firstK];
		SetMMLayoutTransform(false);
		LocalTensor<int8_t> a1(TPosition::A1, 0U, STAGES * a1Slot);
		LocalTensor<int8_t> b1(TPosition::B1, STAGES * a1Slot, STAGES * b1Slot);
		LocalTensor<int8_t> a2(TPosition::A2, 0U, 2U * m * L0_K);
		LocalTensor<int8_t> b2(TPosition::B2, 0U, 2U * n * L0_K);
		LocalTensor<int32_t> c(TPosition::CO1, 0U, m * n);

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
			CopyA(a1[s * a1Slot], aBase[static_cast<uint64_t>(sk) * m], ck, m);
			CopyB(b1[s * b1Slot], bBase[sk], n, ck, k);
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
				CopyA(a1[next * a1Slot], aBase[static_cast<uint64_t>(futStart) * m], nextK, m);
				CopyB(b1[next * b1Slot], bBase[futStart], n, nextK, k);
				SetFlag<HardEvent::MTE2_MTE1>(nev);
			}
			const event_t curEv = StageEv(slot);
			WaitFlag<HardEvent::MTE2_MTE1>(curEv);
			for (uint32_t inner = 0U; inner < slabK; inner += L0_K, ++operation) {
				const uint32_t ck = Min(L0_K, slabK - inner);
				const uint32_t operand = operation & 1U;
				const event_t reuseEv = static_cast<event_t>(4U + operand);
				WaitFlag<HardEvent::M_MTE1>(reuseEv);
				auto al = a2[operand * m * L0_K];
				auto bl = b2[operand * n * L0_K];

				LoadData2dTransposeParams ap{};
				ap.repeatTimes = ck / 32U; ap.srcStride = m / 32U;
				ap.dstGap = 0U; ap.dstFracGap = ck / 32U - 1U;
				for (uint32_t row = 0U; row < m; row += 32U) {
					LoadDataWithTranspose(al[row * ck],
						a1[slot * a1Slot + inner * m + row * 32U], ap);
				}
				LoadData2DParams bp{};
				bp.repeatTimes = static_cast<uint8_t>((ck / 32U) * (n / 16U));
				bp.srcStride = 1U;
				LoadData(bl, b1[slot * b1Slot + inner * n], bp);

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
		fp.mSize = m; fp.nSize = n; fp.srcStride = m; fp.dstStride = stride;
		fp.ndNum = 1U; fp.quantPre = QuantMode_t::NoQuant; fp.unitFlag = 0U;
		Fixpipe(partial[static_cast<uint64_t>(dstSlot) * plane], c, fp);
		SetAtomicNone();
		CrossCoreSetFlag<0, PIPE_FIX>(SYNC_AIC_FLAG);
		CrossCoreWaitFlag(SYNC_AIC_FLAG);
		NotifyEvent<PIPE_FIX>(4U);
	}
};


template<bool BYPASS_L2 = true, uint32_t ATOMIC_PLANES = 2U>
class QbmRawTtAsymWideBEngine {
	static constexpr uint32_t MAX_M = 96U, MAX_N = 80U;
	static constexpr uint32_t A_L1_K = 1024U, B_L1_K = 2048U, L0_K = 256U;
	static constexpr uint32_t A1_SLOT = MAX_M * A_L1_K;
	static constexpr uint32_t B1_SLOT = MAX_N * B_L1_K;
	static_assert(2U * A1_SLOT + 2U * B1_SLOT == 512U * 1024U, "512 KiB exact");
	static_assert(2U * MAX_M * L0_K <= 64U * 1024U && 2U * MAX_N * L0_K <= 64U * 1024U, "L0");
	static_assert(MAX_M * MAX_N * 4U <= 128U * 1024U, "CO1");
	__aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
	__aicore__ inline void CopyA(AscendC::LocalTensor<int8_t> dst,
		AscendC::GlobalTensor<int8_t> src, uint32_t rows, uint32_t m)
	{
		using namespace AscendC;
		GlobalTensor<int8_t> v;
		v.SetGlobalBuffer(const_cast<__gm__ int8_t*>(src.GetPhyAddr()));
		if constexpr (BYPASS_L2) { v.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE); }
		Nd2NzParams p{};
		p.ndNum = static_cast<uint16_t>(rows / 32U);
		p.nValue = 32U; p.dValue = m; p.srcDValue = m;
		p.srcNdMatrixStride = static_cast<uint16_t>(32U * m);
		p.dstNzC0Stride = 32U; p.dstNzNStride = 1U;
		p.dstNzMatrixStride = static_cast<uint16_t>(32U * m);
		DataCopy(dst, v, p);
	}
	__aicore__ inline void CopyB(AscendC::LocalTensor<int8_t> dst,
		AscendC::GlobalTensor<int8_t> src, uint32_t n, uint32_t slabK, uint32_t kStride)
	{
		using namespace AscendC;
		GlobalTensor<float> v;
		v.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
		if constexpr (BYPASS_L2) { v.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE); }
		Nd2NzParams p{};
		p.ndNum = 1U; p.nValue = n; p.dValue = slabK / 4U;
		p.srcDValue = kStride / 4U; p.dstNzC0Stride = n; p.dstNzNStride = 1U;
		DataCopy(dst.template ReinterpretCast<float>(), v, p);
	}
public:
	static __aicore__ inline bool Supports(const QuantBatchMatMulV3TilingData* td)
	{
		const uint32_t m = td->m, n = td->n, k = td->k;
		return m <= MAX_M && n <= MAX_N && m % 32U == 0U && n % 16U == 0U &&
			k % 512U == 0U && (k / 4U) <= 65535U;
	}
	__aicore__ inline void RunCube(GM_ADDR x1, GM_ADDR x2, GM_ADDR workspace,
		const QuantBatchMatMulV3TilingData* td)
	{
		using namespace AscendC;
		const uint32_t core = GetBlockIdx(), workers = td->matmulTiling.usedCoreNum;
		if (core >= workers) { return; }
		const uint32_t m = td->m, n = td->n, k = td->k;
		const uint32_t stride = (n + 31U) / 32U * 32U;
		const uint32_t grain = (k % 512U == 0U && k / 512U >= workers) ? 512U : 32U;
		const uint32_t totalBlocks = k / grain;
		const uint32_t baseBlocks = totalBlocks / workers;
		const uint32_t extra = totalBlocks % workers;
		const uint32_t firstK = (core * baseBlocks + (core < extra ? core : extra)) * grain;
		const uint32_t countK = (baseBlocks + (core < extra ? 1U : 0U)) * grain;

		constexpr bool USE_ATOMIC = (ATOMIC_PLANES > 0U);
		const uint32_t activePlanes = USE_ATOMIC ? (ATOMIC_PLANES < workers ? ATOMIC_PLANES : workers) : workers;
		const uint32_t dstSlot = USE_ATOMIC ? (core % activePlanes) : core;
		const uint64_t plane = static_cast<uint64_t>(m) * stride;

		GlobalTensor<int8_t> a, b;
		GlobalTensor<int32_t> partial;
		a.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1), static_cast<uint64_t>(m) * k);
		b.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2), static_cast<uint64_t>(n) * k);
		partial.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace), plane * activePlanes);

		if (countK == 0U) {
			if constexpr (USE_ATOMIC) { WaitEvent(QBM_ZERO_TO_AIC_FLAG); }
			CrossCoreSetFlag<0, PIPE_FIX>(SYNC_AIC_FLAG);
			CrossCoreWaitFlag(SYNC_AIC_FLAG);
			NotifyEvent<PIPE_FIX>(4U);
			return;
		}

		auto aBase = a[static_cast<uint64_t>(firstK) * m];
		auto bBase = b[firstK];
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

		// Seed B slab 0 (2048K) + A slab 0 (1024K)
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
		CopyB(b1, bBase, n, Min(B_L1_K, countK), k);
		SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		CopyA(a1, aBase, Min(A_L1_K, countK), m);
		SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);

		uint32_t operation = 0U;
		for (uint32_t ki = 0U, aSlab = 0U; ki < countK; ki += A_L1_K, ++aSlab) {
			const uint32_t aSlot = aSlab & 1U;
			const uint32_t aSlabK = Min(A_L1_K, countK - ki);
			const uint32_t bSlab = aSlab >> 1U;
			const uint32_t bSlot = bSlab & 1U;
			const uint32_t bInner = (aSlab & 1U) * A_L1_K;
			const uint32_t bSlabK = Min(B_L1_K, countK - bSlab * B_L1_K);

			if (bInner == 0U && (bSlab + 1U) * B_L1_K < countK) {
				const uint32_t nbSlot = bSlot ^ 1U;
				const uint32_t nbKi = (bSlab + 1U) * B_L1_K;
				const event_t nbEv = static_cast<event_t>(6U + nbSlot);
				WaitFlag<HardEvent::MTE1_MTE2>(nbEv);
				CopyB(b1[nbSlot * B1_SLOT], bBase[nbKi], n, Min(B_L1_K, countK - nbKi), k);
				SetFlag<HardEvent::MTE2_MTE1>(nbEv);
			}
			if (ki + A_L1_K < countK) {
				const uint32_t naSlot = aSlot ^ 1U;
				const uint32_t naKi = ki + A_L1_K;
				const event_t naEv = static_cast<event_t>(2U + naSlot);
				WaitFlag<HardEvent::MTE1_MTE2>(naEv);
				CopyA(a1[naSlot * A1_SLOT], aBase[static_cast<uint64_t>(naKi) * m],
					Min(A_L1_K, countK - naKi), m);
				SetFlag<HardEvent::MTE2_MTE1>(naEv);
			}

			if (bInner == 0U) {
				WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(6U + bSlot));
			}
			WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(2U + aSlot));
			for (uint32_t inner = 0U; inner < aSlabK; inner += L0_K, ++operation) {
				const uint32_t ck = Min(L0_K, aSlabK - inner);
				const uint32_t operand = operation & 1U;
				const event_t reuseEv = static_cast<event_t>(4U + operand);
				WaitFlag<HardEvent::M_MTE1>(reuseEv);
				auto al = a2[operand * MAX_M * L0_K];
				auto bl = b2[operand * MAX_N * L0_K];

				LoadData2dTransposeParams ap{};
				ap.repeatTimes = ck / 32U; ap.srcStride = m / 32U;
				ap.dstGap = 0U; ap.dstFracGap = ck / 32U - 1U;
				for (uint32_t row = 0U; row < m; row += 32U) {
					LoadDataWithTranspose(al[row * ck],
						a1[aSlot * A1_SLOT + inner * m + row * 32U], ap);
				}
				LoadData2DParams bp{};
				bp.repeatTimes = static_cast<uint8_t>((ck / 32U) * (n / 16U));
				bp.srcStride = 1U;
				LoadData(bl, b1[bSlot * B1_SLOT + (bInner + inner) * n], bp);

				if (inner + ck >= aSlabK) {
					SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(2U + aSlot));
					if (bInner + aSlabK >= bSlabK) {
						SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(6U + bSlot));
					}
				}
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
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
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
		fp.mSize = m; fp.nSize = n; fp.srcStride = m; fp.dstStride = stride;
		fp.ndNum = 1U; fp.quantPre = QuantMode_t::NoQuant; fp.unitFlag = 0U;
		Fixpipe(partial[static_cast<uint64_t>(dstSlot) * plane], c, fp);
		SetAtomicNone();
		CrossCoreSetFlag<0, PIPE_FIX>(SYNC_AIC_FLAG);
		CrossCoreWaitFlag(SYNC_AIC_FLAG);
		NotifyEvent<PIPE_FIX>(4U);
	}
};

}
#endif
