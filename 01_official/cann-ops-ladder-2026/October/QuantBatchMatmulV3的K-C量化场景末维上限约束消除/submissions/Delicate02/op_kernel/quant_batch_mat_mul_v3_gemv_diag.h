#ifndef QUANT_BATCH_MAT_MUL_V3_GEMV_DIAG_H
#define QUANT_BATCH_MAT_MUL_V3_GEMV_DIAG_H
#include "kernel_operator.h"
#include "quant_batch_mat_mul_v3_tiling_data.h"

namespace NsQuantBatchMatMulV3 {
// Reuse the padded N lanes of an integer GEMV for different K windows.
// Each original row contributes G windows. Accumulate the corresponding
// window matrices across K groups in separate L0C rows, then write once.
template <uint32_t A_TILE_ROWS = 4U, uint32_t A_STAGE_CNT = 3U>
class QuantBatchMatMulV3GemvDiag {
	static constexpr uint32_t ROWS = 4U, TILE_ROWS = A_TILE_ROWS, REDUCE_ROWS = 8U, CORE_ROWS = 16U, G = 16U;
	static constexpr uint32_t KC = 2048U, TK = 256U, GROUP_K = G * KC;
	static constexpr uint32_t TM = ROWS * G, TN = G, CE = TM * TN;
	static constexpr uint32_t DIAG_ELEMS = REDUCE_ROWS * G;
	static constexpr uint32_t SUM_ELEMS = CORE_ROWS / ROWS * REDUCE_ROWS;
	static constexpr uint32_t FINAL_CE = CORE_ROWS * G * TN;
	static constexpr uint32_t A_STAGES = A_STAGE_CNT, B_STAGES = 2U;
	static constexpr uint32_t A_SLOT_BYTES = TILE_ROWS * GROUP_K, B_SLOT_BYTES = GROUP_K;
	static_assert(A_STAGES >= 2U && A_STAGES <= 6U, "A stages fit event IDs 2..7");
	static_assert(FINAL_CE * sizeof(int32_t) <= 128U * 1024U, "Final L0C capacity");
	static_assert(A_STAGES * A_SLOT_BYTES + B_STAGES * B_SLOT_BYTES <= 512U * 1024U, "L1 capacity");
	static_assert(2U * TM * TK <= 64U * 1024U, "L0A capacity");
	static_assert(2U * TN * TK <= 64U * 1024U, "L0B capacity");
	static_assert(2U * G * KC <= 64U * 1024U && 2U * TN * KC <= 64U * 1024U,
		"Whole-window L0 operands");
	static_assert(2U * CE * sizeof(int32_t) <= 128U * 1024U, "L0C capacity");

	__aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
	__aicore__ inline event_t AEvent(uint32_t slot) { return static_cast<event_t>(2U + slot); }
	__aicore__ inline event_t BEvent(uint32_t slot) { return static_cast<event_t>(slot); }

	__aicore__ inline void CopyATile(AscendC::LocalTensor<int8_t> dst,
		AscendC::GlobalTensor<int8_t> a, uint32_t k, uint32_t rowOffset,
		uint32_t rows, uint32_t kOffset)
	{
		using namespace AscendC;
		const uint32_t strideBlocks = (k - GROUP_K) / 32U;
		if (rows == 1U) {
			DataCopy(dst, a[static_cast<uint64_t>(rowOffset) * k + kOffset], GROUP_K);
		} else if (strideBlocks <= 65535U) {
			DataCopyParams dp{static_cast<uint16_t>(rows), static_cast<uint16_t>(GROUP_K / 32U),
				static_cast<uint16_t>(strideBlocks), 0U};
			DataCopy(dst, a[static_cast<uint64_t>(rowOffset) * k + kOffset], dp);
		} else {
			for (uint32_t r = 0U; r < rows; ++r) {
				DataCopy(dst[r * GROUP_K], a[static_cast<uint64_t>(rowOffset + r) * k + kOffset], GROUP_K);
			}
		}
	}

	__aicore__ inline void IssueStep(AscendC::LocalTensor<int8_t> a1,
		AscendC::LocalTensor<int8_t> b1, AscendC::GlobalTensor<int8_t> a,
		AscendC::GlobalTensor<int8_t> b, uint32_t k, uint32_t validRows,
		uint32_t rowTiles, uint32_t& kg, uint32_t& rt, uint32_t& aSlot)
	{
		using namespace AscendC;
		const uint32_t kOffset = kg * GROUP_K;
		if (rt == 0U) {
			const uint32_t bSlot = kg & 1U;
			const event_t bEv = BEvent(bSlot);
			WaitFlag<HardEvent::MTE1_MTE2>(bEv);
			DataCopy(b1[bSlot * B_SLOT_BYTES], b[kOffset], GROUP_K);
			SetFlag<HardEvent::MTE2_MTE1>(bEv);
		}
		const event_t aEv = AEvent(aSlot);
		const uint32_t rowOffset = rt * TILE_ROWS;
		const uint32_t rows = Min(TILE_ROWS, validRows - rowOffset);
		WaitFlag<HardEvent::MTE1_MTE2>(aEv);
		CopyATile(a1[aSlot * A_SLOT_BYTES], a, k, rowOffset, rows, kOffset);
		SetFlag<HardEvent::MTE2_MTE1>(aEv);
		if (++aSlot == A_STAGES) { aSlot = 0U; }
		if (++rt == rowTiles) { rt = 0U; ++kg; }
	}

	__aicore__ inline void Compute(AscendC::GlobalTensor<int8_t> a,
		AscendC::GlobalTensor<int8_t> b, AscendC::GlobalTensor<int32_t> out, uint32_t k, uint32_t validRows)
	{
		using namespace AscendC;
		if (validRows == 0U) {
			NotifyEvent<PIPE_FIX>(4U);
			return;
		}
		SetMMLayoutTransform(false);
		LocalTensor<int8_t> a1(TPosition::A1, 0U, A_STAGES * A_SLOT_BYTES);
		LocalTensor<int8_t> b1(TPosition::B1, A_STAGES * A_SLOT_BYTES, B_STAGES * B_SLOT_BYTES);
		LocalTensor<int8_t> a2(TPosition::A2, 0U, 2U * G * KC);
		LocalTensor<int8_t> b2(TPosition::B2, 0U, 2U * TN * KC);
		LocalTensor<int32_t> c(TPosition::CO1, 0U, FINAL_CE);
		const uint32_t kGroups = k / GROUP_K;
		const uint32_t rowTiles = (validRows + TILE_ROWS - 1U) / TILE_ROWS;
		const uint32_t totalTiles = kGroups * rowTiles;
		const uint32_t prefetchDepth = Min(totalTiles, Min(A_STAGES - 1U, 2U * rowTiles - 1U));
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
		#pragma unroll
		for (uint32_t s = 0U; s < A_STAGES; ++s) {
			SetFlag<HardEvent::MTE1_MTE2>(AEvent(s));
		}
		SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID7);
		uint32_t issueKg = 0U, issueRt = 0U, issueASlot = 0U;
		for (uint32_t seed = 0U; seed < prefetchDepth; ++seed) {
			IssueStep(a1, b1, a, b, k, validRows, rowTiles, issueKg, issueRt, issueASlot);
		}
		uint32_t operation = 0U;
		uint32_t kg = 0U, rt = 0U, aSlot = 0U;
		for (uint32_t tile = 0U; tile < totalTiles; ++tile) {
			if (tile + prefetchDepth < totalTiles) {
				IssueStep(a1, b1, a, b, k, validRows, rowTiles, issueKg, issueRt, issueASlot);
			}
			const uint32_t bSlot = kg & 1U;
			auto bl = b2[bSlot * TN * KC];
			if (rt == 0U) {
				const event_t b1Ev = BEvent(bSlot);
				const event_t b2Ev = static_cast<event_t>(6U + bSlot);
				WaitFlag<HardEvent::MTE2_MTE1>(b1Ev);
				WaitFlag<HardEvent::M_MTE1>(b2Ev);
				LoadData2DParams bp{};
				bp.repeatTimes = KC / 32U * TN / 16U; bp.srcStride = 1U;
				LoadData(bl, b1[bSlot * B_SLOT_BYTES], bp);
				SetFlag<HardEvent::MTE1_MTE2>(b1Ev);
			}
			const event_t aEv = AEvent(aSlot);
			WaitFlag<HardEvent::MTE2_MTE1>(aEv);
			const uint32_t rowOffset = rt * TILE_ROWS;
			const uint32_t rows = Min(TILE_ROWS, validRows - rowOffset);
			for (uint32_t r = 0U; r < rows; ++r, ++operation) {
				const uint32_t operand = operation & 1U;
				const event_t a2Ev = static_cast<event_t>(4U + operand);
				WaitFlag<HardEvent::M_MTE1>(a2Ev);
				auto al = a2[operand * G * KC];
				auto acc = c[(rowOffset + r) * G * TN];
				LoadData2DParams ap{};
				ap.repeatTimes = KC / 32U; ap.srcStride = 1U;
				LoadData(al, a1[aSlot * A_SLOT_BYTES + r * GROUP_K], ap);
				const event_t mEv = static_cast<event_t>(operand);
				SetFlag<HardEvent::MTE1_M>(mEv);
				WaitFlag<HardEvent::MTE1_M>(mEv);
				MmadParams mp{};
				mp.m = G; mp.n = TN; mp.k = KC; mp.cmatrixInitVal = kg == 0U;
				mp.unitFlag = 0U;
				Mmad(acc, al, bl, mp);
				if (validRows < 2U) { PipeBarrier<PIPE_M>(); }
				SetFlag<HardEvent::M_MTE1>(a2Ev);
			}
			SetFlag<HardEvent::MTE1_MTE2>(aEv);
			if (++aSlot == A_STAGES) { aSlot = 0U; }
			if (++rt == rowTiles) {
				SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(6U + bSlot));
				rt = 0U;
				++kg;
			}
		}
		SetFlag<HardEvent::M_FIX>(EVENT_ID0);
		WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
		FixpipeParamsV220 fp{};
		fp.mSize = validRows * G; fp.nSize = TN;
		fp.srcStride = CORE_ROWS * G; fp.dstStride = TN;
		fp.ndNum = 1U; fp.quantPre = QuantMode_t::NoQuant; fp.unitFlag = 0U;
		Fixpipe(out, c, fp);
		NotifyEvent<PIPE_FIX>(4U);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
		#pragma unroll
		for (uint32_t s = 0U; s < A_STAGES; ++s) {
			WaitFlag<HardEvent::MTE1_MTE2>(AEvent(s));
		}
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID7);
	}

public:
	__aicore__ inline void Run(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR tokens,
		GM_ADDR output, GM_ADDR workspace, AscendC::TPipe* pipe,
		const QuantBatchMatMulV3TilingData* tiling)
	{
		using namespace AscendC;
		uint32_t block = static_cast<uint32_t>(GetBlockIdx());
		if ASCEND_IS_AIV { block /= static_cast<uint32_t>(GetTaskRation()); }
		const uint32_t m = tiling->m, k = tiling->k;
		const uint32_t workers = tiling->matmulTiling.usedCoreNum;
		const uint32_t baseRows = m / workers;
		const uint32_t extraRows = m % workers;
		const uint32_t firstRow = block * baseRows + (block < extraRows ? block : extraRows);
		const uint32_t validRows = baseRows + (block < extraRows ? 1U : 0U);
		const uint32_t tiles = k / GROUP_K * (CORE_ROWS / ROWS);
		GlobalTensor<int8_t> a, b;
		GlobalTensor<int32_t> c;
		a.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1), static_cast<uint64_t>(m) * k);
		if (static_cast<uint64_t>(m) * k >= 8UL * 1024UL * 1024UL && k % 512U == 0U) {
			a.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
		}
		b.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2), k);
		c.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace) +
			static_cast<uint64_t>(block) * tiles * CE, static_cast<uint64_t>(tiles) * CE);
		if ASCEND_IS_AIC {
			Compute(a[static_cast<uint64_t>(firstRow) * k], b, c, k, validRows);
		}
		if ASCEND_IS_AIV {
			(void)pipe;
			if (GetTaskRation() > 1U && GetSubBlockIdx() != 0U) {
				WaitEvent(4U);
				return;
			}
			if (validRows == 0U) {
				WaitEvent(4U);
				return;
			}
			LocalTensor<int32_t> ints(TPosition::VECCALC, 0U, 20U * 1024U / sizeof(int32_t));
			auto indices = ints[FINAL_CE].template ReinterpretCast<uint32_t>();
			auto diagonal = ints[FINAL_CE + CORE_ROWS * G];
			auto values = ints[FINAL_CE + 2U * CORE_ROWS * G].template ReinterpretCast<float>();
			auto tokenValues = ints[FINAL_CE + 2U * CORE_ROWS * G + CORE_ROWS].template ReinterpretCast<float>();
			auto result = ints[FINAL_CE + 2U * CORE_ROWS * G + 2U * CORE_ROWS].template ReinterpretCast<bfloat16_t>();
			GlobalTensor<float> sg, tg;
			GlobalTensor<bfloat16_t> og;
			sg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale), 1U);
			tg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tokens), m);
			og.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output), m);
			// Prefetch read-only per-token and channel scales while AIC runs.
			if (firstRow % 8U == 0U && validRows % 8U == 0U) {
				DataCopy(tokenValues, tg[firstRow], validRows);
			} else {
				DataCopyPad(tokenValues, tg[firstRow], {1U, validRows * 4U, 0U, 0U, 0U},
					{false, 0U, 0U, 0.0f});
			}
			SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
			const float channel = sg.GetValue(0U);
			// Index(group,row) = row*(G*TN*4) + group*((TN+1)*4).
			// Diagonal storage is scratch until the later Gather overwrites it.
			auto rowSteps = indices.template ReinterpretCast<int32_t>();
			auto groupSteps = diagonal;
			auto groupBroadcast = groupSteps[G];
			#pragma unroll
			for (uint32_t r = 0U; r < CORE_ROWS; ++r) {
				rowSteps.SetValue(r, static_cast<int32_t>(r * G * TN * sizeof(int32_t)));
			}
			#pragma unroll
			for (uint32_t g = 0U; g < G; ++g) {
				groupSteps.SetValue(g, static_cast<int32_t>(g * (TN + 1U) * sizeof(int32_t)));
			}
			SetFlag<HardEvent::S_V>(EVENT_ID0);
			WaitFlag<HardEvent::S_V>(EVENT_ID0);
			Brcb(groupBroadcast, groupSteps, G / 8U, {1, 8});
			PipeBarrier<PIPE_V>();
			BinaryRepeatParams indexRepeat{1, 1, 0, CORE_ROWS / 8U, 0, 1};
			Add(rowSteps[CORE_ROWS], rowSteps, groupBroadcast[8U], CORE_ROWS,
				static_cast<uint8_t>(G - 1U), indexRepeat);
			WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
			Muls(tokenValues, tokenValues, channel, CORE_ROWS);
			PipeBarrier<PIPE_V>();
			if (validRows < CORE_ROWS) {
				Duplicate(ints, int32_t{0}, FINAL_CE);
				SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
				WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
			}
			WaitEvent(4U);
			DataCopy(ints, c, validRows * G * TN);
			SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
			WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
			Gather(diagonal, ints, indices, 0U, CORE_ROWS * G);
			PipeBarrier<PIPE_V>();
			for (uint32_t groups = G; groups > 1U; groups /= 2U) {
				Add(diagonal, diagonal, diagonal[groups / 2U * CORE_ROWS],
					groups / 2U * CORE_ROWS);
				PipeBarrier<PIPE_V>();
			}
			Cast(values, diagonal, RoundMode::CAST_RINT, CORE_ROWS);
			PipeBarrier<PIPE_V>();
			Mul(values, values, tokenValues, CORE_ROWS);
			PipeBarrier<PIPE_V>();
			Cast(result, values, RoundMode::CAST_RINT, CORE_ROWS);
			SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
			WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
			if (firstRow % 16U == 0U && validRows % 16U == 0U) {
				DataCopy(og[firstRow], result, validRows);
			} else {
				DataCopyPad(og[firstRow], result, {1U, validRows * 2U, 0U, 0U, 0U});
			}
			PipeBarrier<PIPE_MTE3>();
		}
	}
};
}
#endif
