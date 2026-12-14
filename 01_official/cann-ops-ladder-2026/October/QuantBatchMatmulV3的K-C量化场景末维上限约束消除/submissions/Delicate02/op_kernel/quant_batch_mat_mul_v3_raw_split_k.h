#ifndef QUANT_BATCH_MAT_MUL_V3_RAW_SPLIT_K_H
#define QUANT_BATCH_MAT_MUL_V3_RAW_SPLIT_K_H

#include "kernel_operator.h"
#include "quant_batch_mat_mul_v3_split_k_mmad.h"
#include "quant_batch_mat_mul_v3_tiling_data.h"

namespace NsQuantBatchMatMulV3 {

constexpr uint16_t QBM_ZERO_ALL_AIV_FLAG = 1U;
constexpr uint16_t QBM_ZERO_TO_AIC_FLAG = 6U;

// Fast row-major NN split-K Cube engine:
// - Contiguous balanced K-split preserving HBM row-buffer locality.
// - L1_K = 1312 for 128x64 (503.8 KiB <= 512 KiB) fits 6560K in exactly 5 slabs.
// - Fast FP32-carrier ND2NZ + LoadData3D(1x1) for A and single-ND FP32-carrier ND2NZ for B.
// - Smaller operand B issued FIRST (CopyB -> CopyA) with split B/A ready events.
// - Single-plane atomic Fixpipe synchronized with AIV-overlapped workspace zeroing.
template<uint32_t M_CAP, uint32_t N_CAP>
class QbmRawNnSplitKEngine {
	static constexpr uint32_t MAX_M = M_CAP;
	static constexpr uint32_t MAX_N = N_CAP;
	static constexpr bool ASYM_WIDE_A = (N_CAP <= 64U);
	static constexpr uint32_t A_L1_K = ASYM_WIDE_A ? 1536U : 1024U;
	static constexpr uint32_t B_L1_K = ASYM_WIDE_A ? 768U : 1024U;
	static constexpr uint32_t L0_K = 256U;
	static constexpr uint32_t A1_BYTES = 2U * MAX_M * A_L1_K;
	static constexpr uint32_t B1_BYTES = 2U * MAX_N * B_L1_K;

	static_assert(A1_BYTES + B1_BYTES <= 512U * 1024U, "L1 capacity");
	static_assert(2U * MAX_M * L0_K <= 64U * 1024U && 2U * MAX_N * L0_K <= 64U * 1024U,
		"L0 operand capacity");
	static_assert(MAX_M * MAX_N * 4U <= 128U * 1024U, "L0C capacity");

	__aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
	__aicore__ inline uint32_t Up(uint32_t a) { return (a + 31U) / 32U * 32U; }

	__aicore__ inline void CopyA(AscendC::LocalTensor<int8_t> dst,
		AscendC::GlobalTensor<int8_t> src, uint32_t m, uint32_t slabK, uint32_t stride)
	{
		using namespace AscendC;
		GlobalTensor<float> carrier;
		carrier.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(
			const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
		Nd2NzParams p{};
		p.ndNum = 1U;
		p.nValue = m;
		p.dValue = slabK / 4U;
		p.srcDValue = stride / 4U;
		p.dstNzC0Stride = Up(m);
		p.dstNzNStride = 1U;
		DataCopy(dst.template ReinterpretCast<float>(), carrier, p);
	}

	__aicore__ inline void CopyB(AscendC::LocalTensor<int8_t> dst,
		AscendC::GlobalTensor<int8_t> src, uint32_t slabK, uint32_t n, uint32_t stride)
	{
		using namespace AscendC;
		GlobalTensor<float> carrier;
		carrier.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(
			const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
		Nd2NzParams p{};
		if constexpr (ASYM_WIDE_A) {
			p.ndNum = static_cast<uint16_t>(slabK / 32U);
			p.nValue = 32U;
			p.dValue = n / 4U;
			p.srcDValue = stride / 4U;
			p.srcNdMatrixStride = static_cast<uint16_t>(32U * stride / 4U);
			p.dstNzC0Stride = 32U;
			p.dstNzNStride = 1U;
			p.dstNzMatrixStride = static_cast<uint16_t>(32U * n / 4U);
			DataCopy(dst.template ReinterpretCast<float>(), carrier, p);
		} else {
			p.ndNum = 1U;
			p.nValue = slabK;
			p.dValue = n / 4U;
			p.srcDValue = stride / 4U;
			p.dstNzC0Stride = slabK;
			p.dstNzNStride = 1U;
			DataCopy(dst.template ReinterpretCast<float>(), carrier, p);
		}
	}

public:
	__aicore__ inline void Compute(AscendC::GlobalTensor<int8_t> a,
		AscendC::GlobalTensor<int8_t> b, AscendC::GlobalTensor<int32_t> out,
		uint32_t m, uint32_t n, uint32_t k, uint32_t aStride, uint32_t bStride,
		uint32_t outStride, bool atomicOutput, uint32_t tileWorkers = 0U)
	{
		using namespace AscendC;
		SetMMLayoutTransform(false);
		LocalTensor<int8_t> a1(TPosition::A1, 0U, A1_BYTES);
		LocalTensor<int8_t> b1(TPosition::B1, A1_BYTES, B1_BYTES);
		LocalTensor<int8_t> a2(TPosition::A2, 0U, 2U * MAX_M * L0_K);
		LocalTensor<int8_t> b2(TPosition::B2, 0U, 2U * MAX_N * L0_K);
		LocalTensor<int32_t> c(TPosition::CO1, 0U, MAX_M * MAX_N);

		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID5);

		if constexpr (ASYM_WIDE_A) {
			// Asymmetric wide-A (A_L1_K=1536, B_L1_K=768): 512B-aligned 5-slab A fetches
			// (+20% longer burst per 128KiB-strided row) overlapped with 2x smaller B slabs.
			SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
			SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
			WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
			CopyA(a1, a, m, Min(A_L1_K, k), aStride);
			SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
			WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
			CopyB(b1, b, Min(B_L1_K, k), n, bStride);
			SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);

			uint32_t operation = 0U;
			for (uint32_t ki = 0U, bSlab = 0U; ki < k; ki += B_L1_K, ++bSlab) {
				const uint32_t bSlot = bSlab & 1U;
				const uint32_t bSlabK = Min(B_L1_K, k - ki);
				const uint32_t aSlab = bSlab >> 1U;
				const uint32_t aSlot = aSlab & 1U;
				const uint32_t aInner = (bSlab & 1U) * B_L1_K;
				const uint32_t aSlabK = Min(A_L1_K, k - aSlab * A_L1_K);

				if (aInner == 0U && (aSlab + 1U) * A_L1_K < k) {
					const uint32_t nextASlot = aSlot ^ 1U;
					const uint32_t nextAKi = (aSlab + 1U) * A_L1_K;
					const event_t nextAEv = static_cast<event_t>(6U + nextASlot);
					WaitFlag<HardEvent::MTE1_MTE2>(nextAEv);
					CopyA(a1[nextASlot * MAX_M * A_L1_K], a[nextAKi], m, Min(A_L1_K, k - nextAKi), aStride);
					SetFlag<HardEvent::MTE2_MTE1>(nextAEv);
				}
				if (ki + B_L1_K < k) {
					const uint32_t nextBSlot = bSlot ^ 1U;
					const uint32_t nextBKi = ki + B_L1_K;
					const event_t nextBEv = static_cast<event_t>(2U + nextBSlot);
					WaitFlag<HardEvent::MTE1_MTE2>(nextBEv);
					CopyB(b1[nextBSlot * MAX_N * B_L1_K],
						b[static_cast<uint64_t>(nextBKi) * bStride], Min(B_L1_K, k - nextBKi), n, bStride);
					SetFlag<HardEvent::MTE2_MTE1>(nextBEv);
				}

				if (aInner == 0U) {
					WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(6U + aSlot));
				}
				WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(2U + bSlot));
				for (uint32_t inner = 0U; inner < bSlabK; inner += L0_K, ++operation) {
					const uint32_t ck = Min(L0_K, bSlabK - inner);
					const uint32_t pk = Up(ck);
					const uint32_t operand = operation & 1U;
					const event_t reuseEv = static_cast<event_t>(4U + operand);
					WaitFlag<HardEvent::M_MTE1>(reuseEv);
					auto al = a2[operand * MAX_M * L0_K];
					auto bl = b2[operand * MAX_N * L0_K];

					LoadData3DParamsV2<int8_t> ap{};
					ap.l1H = 1U; ap.l1W = Up(m); ap.channelSize = aSlabK;
					ap.strideH = 1U; ap.strideW = 1U;
					ap.filterH = 1U; ap.filterW = 1U;
					ap.dilationFilterH = 1U; ap.dilationFilterW = 1U;
					ap.mStartPt = 0U; ap.kStartPt = aInner + inner;
					ap.mExtension = m; ap.kExtension = pk;
					LoadData(al, a1[aSlot * MAX_M * A_L1_K], ap);

					LoadData2dTransposeParams bp{};
					bp.repeatTimes = static_cast<uint8_t>((pk / 32U) * (n / 32U));
					bp.srcStride = 1U;
					bp.dstGap = 1U;
					bp.dstFracGap = 0U;
					LoadDataWithTranspose(bl, b1[bSlot * MAX_N * B_L1_K + inner * n], bp);

					SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
					WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
					MmadParams mp{};
					mp.m = m; mp.n = n; mp.k = pk;
					mp.cmatrixInitVal = (ki == 0U && inner == 0U);
					mp.unitFlag = (ki + inner + ck == k) ? 3U : 2U;
					Mmad(c, al, bl, mp);
					if (m * n < 10U * 256U) { PipeBarrier<PIPE_M>(); }
					SetFlag<HardEvent::M_MTE1>(reuseEv);
				}
				SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(2U + bSlot));
				if (aInner + bSlabK == aSlabK) {
					SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(6U + aSlot));
				}
			}
		} else {
			const uint32_t firstK = Min(B_L1_K, k);
			WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
			// Issue smaller B first so LoadB2 overlaps in-flight CopyA DMA.
			CopyB(b1, b, firstK, n, bStride);
			SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
			CopyA(a1, a, m, firstK, aStride);
			SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

			uint32_t operation = 0U;
			for (uint32_t ki = 0U, slab = 0U; ki < k; ki += B_L1_K, ++slab) {
				const uint32_t slot = slab & 1U;
				const uint32_t slabK = Min(B_L1_K, k - ki);
				const uint32_t nextKi = ki + B_L1_K;
				if (nextKi < k) {
					const uint32_t next = slot ^ 1U;
					const uint32_t nextK = Min(B_L1_K, k - nextKi);
					const event_t nextSlotEv = static_cast<event_t>(2U + next);
					WaitFlag<HardEvent::MTE1_MTE2>(nextSlotEv);
					CopyB(b1[next * MAX_N * B_L1_K],
						b[static_cast<uint64_t>(nextKi) * bStride], nextK, n, bStride);
					SetFlag<HardEvent::MTE2_MTE1>(nextSlotEv);
					CopyA(a1[next * MAX_M * A_L1_K], a[nextKi], m, nextK, aStride);
					SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(next));
				}

				WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(2U + slot));
				for (uint32_t inner = 0U; inner < slabK; inner += L0_K, ++operation) {
					const uint32_t ck = Min(L0_K, slabK - inner);
					const uint32_t pk = Up(ck);
					const uint32_t operand = operation & 1U;
					const event_t reuseEv = static_cast<event_t>(4U + operand);
					WaitFlag<HardEvent::M_MTE1>(reuseEv);
					auto al = a2[operand * MAX_M * L0_K];
					auto bl = b2[operand * MAX_N * L0_K];

					LoadData2dTransposeParams bp{};
					bp.repeatTimes = pk / 32U;
					bp.srcStride = 1U;
					bp.dstGap = n / 16U - 1U;
					bp.dstFracGap = 0U;
					if (n == MAX_N) {
						#pragma unroll
						for (uint32_t col = 0U; col < MAX_N; col += 32U) {
							LoadDataWithTranspose(bl[col * 32U],
								b1[slot * MAX_N * B_L1_K + col * slabK + inner * 32U], bp);
						}
					} else {
						for (uint32_t col = 0U; col < n; col += 32U) {
							LoadDataWithTranspose(bl[col * 32U],
								b1[slot * MAX_N * B_L1_K + col * slabK + inner * 32U], bp);
						}
					}
					if (inner == 0U) {
						WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(slot));
					}
					LoadData3DParamsV2<int8_t> ap{};
					ap.l1H = 1U; ap.l1W = Up(m); ap.channelSize = slabK;
					ap.strideH = 1U; ap.strideW = 1U;
					ap.filterH = 1U; ap.filterW = 1U;
					ap.dilationFilterH = 1U; ap.dilationFilterW = 1U;
					ap.mStartPt = 0U; ap.kStartPt = inner;
					ap.mExtension = m; ap.kExtension = pk;
					LoadData(al, a1[slot * MAX_M * A_L1_K], ap);

					SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
					WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
					MmadParams mp{};
					mp.m = m; mp.n = n; mp.k = pk;
					mp.cmatrixInitVal = (ki == 0U && inner == 0U);
					mp.unitFlag = (nextKi >= k && inner + ck == slabK) ? 3U : 2U;
					Mmad(c, al, bl, mp);
					if (m * n < 10U * 256U) { PipeBarrier<PIPE_M>(); }
					SetFlag<HardEvent::M_MTE1>(reuseEv);
				}
				SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(2U + slot));
			}
		}

		if (atomicOutput) {
			WaitEvent(QBM_ZERO_TO_AIC_FLAG);
		}
		FixpipeParamsV220 fp{};
		fp.nSize = n;
		fp.mSize = m;
		fp.srcStride = m;
		fp.dstStride = outStride;
		fp.ndNum = 1U;
		if (!atomicOutput && tileWorkers != 0U) {
			fp.mSize = 16U;
			fp.dstStride = outStride;
			fp.ndNum = m / 16U;
			fp.srcNdStride = 1U;
			fp.dstNdStride = tileWorkers * 16U * outStride;
		}
		fp.quantPre = QuantMode_t::NoQuant;
		fp.unitFlag = 3U;
		if (atomicOutput) { SetAtomicAdd<int32_t>(); }
		else { SetAtomicNone(); }
		Fixpipe(out, c, fp);
		SetAtomicNone();

		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
		if constexpr (ASYM_WIDE_A) {
			WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
			WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
		}
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
	}
};

// Double-buffered Split-M wide-K engine for tall-narrow NN (128x64 K=2048):
// Zero B reloads, wider contiguous HBM row bursts on strided x1, 1-op LoadDataWithTranspose(B).
template<uint32_t K_SLAB_VAL = 2048U, bool BYPASS_AB = false>
class QbmRawNnSplitM2048Engine {
	static constexpr uint32_t HALF_M = 64U, N = 64U, K_SLAB = K_SLAB_VAL, L0_K = 512U;
	static constexpr uint32_t A1_SLOT = HALF_M * K_SLAB, B1_SLOT = K_SLAB * N;
	static_assert(2U * A1_SLOT + 2U * B1_SLOT <= 512U * 1024U, "512 KiB L1");
	static_assert(2U * HALF_M * L0_K <= 64U * 1024U && 2U * N * L0_K <= 64U * 1024U, "L0");
	static_assert(2U * HALF_M * N * 4U <= 128U * 1024U, "CO1");
	__aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
	__aicore__ inline uint32_t Up(uint32_t a) { return (a + 31U) / 32U * 32U; }

	__aicore__ inline void CopyA(AscendC::LocalTensor<int8_t> dst,
		AscendC::GlobalTensor<int8_t> src, uint32_t slabK, uint32_t stride)
	{
		using namespace AscendC;
		GlobalTensor<float> carrier;
		carrier.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(
			const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
		if constexpr (BYPASS_AB) {
			if ((reinterpret_cast<uint64_t>(src.GetPhyAddr()) & 511ULL) == 0ULL && (slabK & 511U) == 0U) {
				carrier.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
			}
		}
		Nd2NzParams p{};
		p.ndNum = 1U; p.nValue = HALF_M; p.dValue = slabK / 4U;
		p.srcDValue = stride / 4U; p.dstNzC0Stride = HALF_M; p.dstNzNStride = 1U;
		DataCopy(dst.template ReinterpretCast<float>(), carrier, p);
	}

	__aicore__ inline void CopyB(AscendC::LocalTensor<int8_t> dst,
		AscendC::GlobalTensor<int8_t> src, uint32_t slabK)
	{
		using namespace AscendC;
		GlobalTensor<float> carrier;
		carrier.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(
			const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
		if constexpr (BYPASS_AB) {
			if ((reinterpret_cast<uint64_t>(src.GetPhyAddr()) & 511ULL) == 0ULL && (slabK & 511U) == 0U) {
				carrier.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
			}
		}
		Nd2NzParams p{};
		p.ndNum = static_cast<uint16_t>(slabK / 32U);
		p.nValue = 32U; p.dValue = N / 4U; p.srcDValue = N / 4U;
		p.srcNdMatrixStride = static_cast<uint16_t>(32U * (N / 4U));
		p.dstNzC0Stride = 32U; p.dstNzNStride = 1U;
		p.dstNzMatrixStride = static_cast<uint16_t>(32U * (N / 4U));
		DataCopy(dst.template ReinterpretCast<float>(), carrier, p);
	}

public:
	__aicore__ inline void Compute(AscendC::GlobalTensor<int8_t> a,
		AscendC::GlobalTensor<int8_t> b, AscendC::GlobalTensor<int32_t> out,
		uint32_t k, uint32_t aStride, bool atomicOutput, uint32_t firstHalf = 0U)
	{
		using namespace AscendC;
		const uint32_t numSlabs = (k + K_SLAB - 1U) / K_SLAB;
		const uint64_t h0A = static_cast<uint64_t>(firstHalf * HALF_M) * aStride;
		const uint64_t h1A = static_cast<uint64_t>((firstHalf ^ 1U) * HALF_M) * aStride;
		const uint32_t h0C = firstHalf * HALF_M * N;
		const uint32_t h1C = (firstHalf ^ 1U) * HALF_M * N;
		SetMMLayoutTransform(false);
		LocalTensor<int8_t> a1(TPosition::A1, 0U, 2U * A1_SLOT);
		LocalTensor<int8_t> b1(TPosition::B1, 2U * A1_SLOT, 2U * B1_SLOT);
		LocalTensor<int8_t> a2(TPosition::A2, 0U, 2U * HALF_M * L0_K);
		LocalTensor<int8_t> b2(TPosition::B2, 0U, 2U * N * L0_K);
		LocalTensor<int32_t> c(TPosition::CO1, 0U, 2U * HALF_M * N);

		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID5);

		const uint32_t firstK = Min(K_SLAB, k);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		CopyB(b1, b, firstK);
		SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
		CopyA(a1, a[h0A], firstK, aStride);
		SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);

		uint32_t operation = 0U;
		for (uint32_t s = 0U; s < numSlabs; ++s) {
			const uint32_t ki = s * K_SLAB;
			const uint32_t bSlot = s & 1U;
			const event_t bEv = static_cast<event_t>(2U + bSlot);
			const uint32_t slabK = Min(K_SLAB, k - ki);

			WaitFlag<HardEvent::MTE2_MTE1>(bEv);
			WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
			WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
			CopyA(a1[A1_SLOT], a[h1A + ki], slabK, aStride);
			SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
			for (uint32_t inner = 0U; inner < slabK; inner += L0_K, ++operation) {
				const uint32_t ck = Min(L0_K, slabK - inner), pk = Up(ck);
				const uint32_t operand = operation & 1U;
				const event_t reuseEv = static_cast<event_t>(4U + operand);
				const event_t mEv = static_cast<event_t>(operand);
				WaitFlag<HardEvent::M_MTE1>(reuseEv);
				auto al = a2[operand * HALF_M * L0_K], bl = b2[operand * N * L0_K];
				LoadData3DParamsV2<int8_t> ap{};
				ap.l1H = 1U; ap.l1W = HALF_M; ap.channelSize = slabK;
				ap.strideH = 1U; ap.strideW = 1U; ap.filterH = 1U; ap.filterW = 1U;
				ap.dilationFilterH = 1U; ap.dilationFilterW = 1U;
				ap.mStartPt = 0U; ap.kStartPt = inner; ap.mExtension = HALF_M; ap.kExtension = pk;
				LoadData(al, a1, ap);
				LoadData2dTransposeParams bp{};
				bp.repeatTimes = static_cast<uint8_t>((pk / 32U) * (N / 32U));
				bp.srcStride = 1U; bp.dstGap = 1U; bp.dstFracGap = 0U;
				LoadDataWithTranspose(bl, b1[bSlot * B1_SLOT + inner * N], bp);
				SetFlag<HardEvent::MTE1_M>(mEv);
				WaitFlag<HardEvent::MTE1_M>(mEv);
				MmadParams mp{};
				mp.m = HALF_M; mp.n = N; mp.k = pk;
				mp.cmatrixInitVal = (s == 0U && inner == 0U);
				mp.unitFlag = 0U;
				Mmad(c[h0C], al, bl, mp);
				SetFlag<HardEvent::M_MTE1>(reuseEv);
			}
			SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);

			if (s + 1U < numSlabs) {
				const uint32_t nextBSlot = bSlot ^ 1U;
				const event_t nextBEv = static_cast<event_t>(2U + nextBSlot);
				const uint32_t nextKi = (s + 1U) * K_SLAB;
				const uint32_t nextK = Min(K_SLAB, k - nextKi);
				WaitFlag<HardEvent::MTE1_MTE2>(nextBEv);
				CopyB(b1[nextBSlot * B1_SLOT], b[static_cast<uint64_t>(nextKi) * N], nextK);
				SetFlag<HardEvent::MTE2_MTE1>(nextBEv);
				WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
				CopyA(a1, a[h0A + nextKi], nextK, aStride);
				SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
			}

			WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
			for (uint32_t inner = 0U; inner < slabK; inner += L0_K, ++operation) {
				const uint32_t ck = Min(L0_K, slabK - inner), pk = Up(ck);
				const uint32_t operand = operation & 1U;
				const event_t reuseEv = static_cast<event_t>(4U + operand);
				const event_t mEv = static_cast<event_t>(operand);
				WaitFlag<HardEvent::M_MTE1>(reuseEv);
				auto al = a2[operand * HALF_M * L0_K], bl = b2[operand * N * L0_K];
				LoadData3DParamsV2<int8_t> ap{};
				ap.l1H = 1U; ap.l1W = HALF_M; ap.channelSize = slabK;
				ap.strideH = 1U; ap.strideW = 1U; ap.filterH = 1U; ap.filterW = 1U;
				ap.dilationFilterH = 1U; ap.dilationFilterW = 1U;
				ap.mStartPt = 0U; ap.kStartPt = inner; ap.mExtension = HALF_M; ap.kExtension = pk;
				LoadData(al, a1[A1_SLOT], ap);
				LoadData2dTransposeParams bp{};
				bp.repeatTimes = static_cast<uint8_t>((pk / 32U) * (N / 32U));
				bp.srcStride = 1U; bp.dstGap = 1U; bp.dstFracGap = 0U;
				LoadDataWithTranspose(bl, b1[bSlot * B1_SLOT + inner * N], bp);
				SetFlag<HardEvent::MTE1_M>(mEv);
				WaitFlag<HardEvent::MTE1_M>(mEv);
				MmadParams mp{};
				mp.m = HALF_M; mp.n = N; mp.k = pk;
				mp.cmatrixInitVal = (s == 0U && inner == 0U);
				mp.unitFlag = 0U;
				Mmad(c[h1C], al, bl, mp);
				SetFlag<HardEvent::M_MTE1>(reuseEv);
			}
			SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
			SetFlag<HardEvent::MTE1_MTE2>(bEv);
		}

		SetFlag<HardEvent::M_FIX>(EVENT_ID0);
		WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
		if (atomicOutput) { WaitEvent(QBM_ZERO_TO_AIC_FLAG); }
		FixpipeParamsV220 fp{};
		fp.nSize = N; fp.mSize = HALF_M; fp.srcStride = HALF_M; fp.dstStride = N;
		fp.ndNum = 2U; fp.srcNdStride = HALF_M * N * sizeof(int32_t) / 1024U;
		fp.dstNdStride = HALF_M * N;
		fp.quantPre = QuantMode_t::NoQuant; fp.unitFlag = 0U;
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

// Double-buffered Split-M wide-K engine for 128x96 NN (A_L1_K=2048, B_L1_K=1024, 448 KiB L1):
// Zero B reloads, 2048B contiguous bursts on strided A, 1024-row B slabs,
// 1-op LoadDataWithTranspose(B), and ndNum=2 Fixpipe.
template<uint32_t A_K_VAL = 2048U, uint32_t B_K_VAL = 1024U, bool BYPASS_AB = false>
class QbmRawNnSplitM2048N96Engine {
	static constexpr uint32_t HALF_M = 64U, N = 96U, A_L1_K = A_K_VAL, B_L1_K = B_K_VAL, L0_K = 256U;
	static constexpr uint32_t A1_SLOT = HALF_M * A_L1_K, B1_SLOT = B_L1_K * N;
	static_assert(2U * A1_SLOT + 2U * B1_SLOT <= 512U * 1024U, "512 KiB L1");
	static_assert(2U * HALF_M * L0_K <= 64U * 1024U && 2U * N * L0_K <= 64U * 1024U, "L0");
	static_assert(2U * HALF_M * N * 4U <= 128U * 1024U, "CO1");
	__aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
	__aicore__ inline uint32_t Up(uint32_t a) { return (a + 31U) / 32U * 32U; }

	__aicore__ inline void CopyA(AscendC::LocalTensor<int8_t> dst,
		AscendC::GlobalTensor<int8_t> src, uint32_t slabK, uint32_t stride)
	{
		using namespace AscendC;
		GlobalTensor<float> carrier;
		carrier.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(
			const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
		if constexpr (BYPASS_AB) {
			if ((reinterpret_cast<uint64_t>(src.GetPhyAddr()) & 511ULL) == 0ULL && (slabK & 511U) == 0U) {
				carrier.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
			}
		}
		Nd2NzParams p{};
		p.ndNum = 1U; p.nValue = HALF_M; p.dValue = slabK / 4U;
		p.srcDValue = stride / 4U; p.dstNzC0Stride = HALF_M; p.dstNzNStride = 1U;
		DataCopy(dst.template ReinterpretCast<float>(), carrier, p);
	}

	__aicore__ inline void CopyB(AscendC::LocalTensor<int8_t> dst,
		AscendC::GlobalTensor<int8_t> src, uint32_t slabK)
	{
		using namespace AscendC;
		GlobalTensor<float> carrier;
		carrier.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(
			const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
		if constexpr (BYPASS_AB) {
			if ((reinterpret_cast<uint64_t>(src.GetPhyAddr()) & 511ULL) == 0ULL && (slabK & 511U) == 0U) {
				carrier.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
			}
		}
		Nd2NzParams p{};
		p.ndNum = static_cast<uint16_t>(slabK / 32U);
		p.nValue = 32U; p.dValue = N / 4U; p.srcDValue = N / 4U;
		p.srcNdMatrixStride = static_cast<uint16_t>(32U * (N / 4U));
		p.dstNzC0Stride = 32U; p.dstNzNStride = 1U;
		p.dstNzMatrixStride = static_cast<uint16_t>(32U * (N / 4U));
		DataCopy(dst.template ReinterpretCast<float>(), carrier, p);
	}

	__aicore__ inline void RunHalfSub(AscendC::LocalTensor<int8_t> a1Half,
		AscendC::LocalTensor<int8_t> b1Sub, AscendC::LocalTensor<int8_t> a2,
		AscendC::LocalTensor<int8_t> b2, AscendC::LocalTensor<int32_t> cHalf,
		uint32_t aSlabK, uint32_t kBaseInA, uint32_t subK, bool isFirstSub, uint32_t& operation)
	{
		using namespace AscendC;
		for (uint32_t inner = 0U; inner < subK; inner += L0_K, ++operation) {
			const uint32_t ck = Min(L0_K, subK - inner), pk = Up(ck);
			const uint32_t operand = operation & 1U;
			const event_t reuseEv = static_cast<event_t>(4U + operand);
			const event_t mEv = static_cast<event_t>(operand);
			WaitFlag<HardEvent::M_MTE1>(reuseEv);
			auto al = a2[operand * HALF_M * L0_K], bl = b2[operand * N * L0_K];
			LoadData3DParamsV2<int8_t> ap{};
			ap.l1H = 1U; ap.l1W = HALF_M; ap.channelSize = aSlabK;
			ap.strideH = 1U; ap.strideW = 1U; ap.filterH = 1U; ap.filterW = 1U;
			ap.dilationFilterH = 1U; ap.dilationFilterW = 1U;
			ap.mStartPt = 0U; ap.kStartPt = kBaseInA + inner; ap.mExtension = HALF_M; ap.kExtension = pk;
			LoadData(al, a1Half, ap);
			LoadData2dTransposeParams bp{};
			bp.repeatTimes = static_cast<uint8_t>((pk / 32U) * (N / 32U));
			bp.srcStride = 1U; bp.dstGap = 1U; bp.dstFracGap = 0U;
			LoadDataWithTranspose(bl, b1Sub[inner * N], bp);
			SetFlag<HardEvent::MTE1_M>(mEv);
			WaitFlag<HardEvent::MTE1_M>(mEv);
			MmadParams mp{};
			mp.m = HALF_M; mp.n = N; mp.k = pk;
			mp.cmatrixInitVal = (isFirstSub && inner == 0U);
			mp.unitFlag = 0U;
			Mmad(cHalf, al, bl, mp);
			SetFlag<HardEvent::M_MTE1>(reuseEv);
		}
	}

public:
	__aicore__ inline void Compute(AscendC::GlobalTensor<int8_t> a,
		AscendC::GlobalTensor<int8_t> b, AscendC::GlobalTensor<int32_t> out,
		uint32_t k, uint32_t aStride, bool atomicOutput, uint32_t firstHalf = 0U)
	{
		using namespace AscendC;
		const uint32_t numASlabs = (k + A_L1_K - 1U) / A_L1_K;
		const uint64_t h0A = static_cast<uint64_t>(firstHalf * HALF_M) * aStride;
		const uint64_t h1A = static_cast<uint64_t>((firstHalf ^ 1U) * HALF_M) * aStride;
		const uint32_t h0C = firstHalf * HALF_M * N;
		const uint32_t h1C = (firstHalf ^ 1U) * HALF_M * N;
		SetMMLayoutTransform(false);
		LocalTensor<int8_t> a1(TPosition::A1, 0U, 2U * A1_SLOT);
		LocalTensor<int8_t> b1(TPosition::B1, 2U * A1_SLOT, 2U * B1_SLOT);
		LocalTensor<int8_t> a2(TPosition::A2, 0U, 2U * HALF_M * L0_K);
		LocalTensor<int8_t> b2(TPosition::B2, 0U, 2U * N * L0_K);
		LocalTensor<int32_t> c(TPosition::CO1, 0U, 2U * HALF_M * N);

		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID5);

		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		CopyB(b1, b, Min(B_L1_K, k));
		SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
		CopyA(a1, a[h0A], Min(A_L1_K, k), aStride);
		SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);

		uint32_t operation = 0U;
		for (uint32_t s = 0U; s < numASlabs; ++s) {
			const uint32_t aKi = s * A_L1_K;
			const uint32_t aSlabK = Min(A_L1_K, k - aKi);
			const uint32_t b0K = Min(B_L1_K, aSlabK);

			WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
			WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
			WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
			CopyA(a1[A1_SLOT], a[h1A + aKi], aSlabK, aStride);
			SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
			if (aSlabK > B_L1_K) {
				WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
				CopyB(b1[B1_SLOT], b[static_cast<uint64_t>(aKi + B_L1_K) * N], aSlabK - B_L1_K);
				SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
			}

			RunHalfSub(a1, b1, a2, b2, c[h0C], aSlabK, 0U, b0K, s == 0U, operation);
			WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
			RunHalfSub(a1[A1_SLOT], b1, a2, b2, c[h1C], aSlabK, 0U, b0K, s == 0U, operation);
			SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);

			if (aSlabK > B_L1_K) {
				const uint32_t b1K = aSlabK - B_L1_K;
				WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
				RunHalfSub(a1, b1[B1_SLOT], a2, b2, c[h0C], aSlabK, B_L1_K, b1K, false, operation);
				SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);

				if (s + 1U < numASlabs) {
					const uint32_t nextAKi = (s + 1U) * A_L1_K;
					const uint32_t nextAK = Min(A_L1_K, k - nextAKi);
					WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
					CopyB(b1, b[static_cast<uint64_t>(nextAKi) * N], Min(B_L1_K, nextAK));
					SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
					WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
					CopyA(a1, a[h0A + nextAKi], nextAK, aStride);
					SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
				}

				RunHalfSub(a1[A1_SLOT], b1[B1_SLOT], a2, b2, c[h1C], aSlabK, B_L1_K, b1K, false, operation);
				SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
				SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
			} else {
				SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
				SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
			}
		}

		SetFlag<HardEvent::M_FIX>(EVENT_ID0);
		WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
		if (atomicOutput) { WaitEvent(QBM_ZERO_TO_AIC_FLAG); }
		FixpipeParamsV220 fp{};
		fp.nSize = N; fp.mSize = HALF_M; fp.srcStride = HALF_M; fp.dstStride = N;
		fp.ndNum = 2U; fp.srcNdStride = HALF_M * N * sizeof(int32_t) / 1024U;
		fp.dstNdStride = HALF_M * N;
		fp.quantPre = QuantMode_t::NoQuant; fp.unitFlag = 0U;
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

template<uint32_t M_CAP, uint32_t N_CAP, uint32_t ATOMIC_PLANES = 4U, bool TILE_MAJOR_C = false,
	uint32_t NN_ENGINE_MODE = 0U, bool BYPASS_L2_8MB = false>
__aicore__ inline void RunRawRowMajorCubeBounded(GM_ADDR x1, GM_ADDR x2,
	GM_ADDR workspace, const QuantBatchMatMulV3TilingData* td)
{
	using namespace AscendC;
	const uint32_t core = GetBlockIdx(), workers = td->matmulTiling.usedCoreNum;
	if (core >= workers) { return; }
	const uint32_t m = td->m, n = td->n, k = td->k;
	const uint32_t stride = (n + 31U) / 32U * 32U;

	uint32_t firstK = 0U, countK = 0U;
	const uint32_t grain = (k % 512U == 0U && k / 512U >= workers) ? 512U : 32U;
	if (k % grain == 0U && k / grain >= workers) {
		const uint32_t chunks = k / grain;
		const uint32_t base = chunks / workers;
		const uint32_t extra = chunks % workers;
		firstK = (core * base + (core < extra ? core : extra)) * grain;
		countK = (base + (core < extra ? 1U : 0U)) * grain;
	} else {
		const uint32_t singleK = td->matmulTiling.singleCoreK;
		firstK = core * singleK;
		countK = firstK < k ? (k - firstK < singleK ? k - firstK : singleK) : 0U;
	}

	constexpr bool USE_ATOMIC = ATOMIC_PLANES > 0U;
	const uint32_t activePlanes = USE_ATOMIC ?
		(ATOMIC_PLANES < workers ? ATOMIC_PLANES : workers) : workers;
	const uint32_t dstSlot = USE_ATOMIC ? (core % activePlanes) : core;
	const uint64_t planeElems = static_cast<uint64_t>(m) * stride;
	const bool bypassL2 = BYPASS_L2_8MB ?
		(td->inputL2BypassOffset != 0UL || static_cast<uint64_t>(m + n) * k >= 8UL * 1024UL * 1024UL) :
		(td->inputL2BypassOffset != 0UL && static_cast<uint64_t>(m + n) * k > 28UL * 1024UL * 1024UL);

	GlobalTensor<int8_t> a, b;
	GlobalTensor<int32_t> partial;
	a.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1), static_cast<uint64_t>(m) * k);
	b.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2), static_cast<uint64_t>(n) * k);
	if (bypassL2) {
		if constexpr (NN_ENGINE_MODE == 0U) {
			a.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
			b.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
		} else if constexpr (NN_ENGINE_MODE == 3U) {
			b.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
		}
	}
	partial.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace), planeElems * activePlanes);
	const bool useFast = (M_CAP == 128U && (N_CAP == 64U || N_CAP == 128U)) &&
		m % 16U == 0U && n % 32U == 0U && k % 32U == 0U && (k / 4U) <= 65535U;
	const bool useTileMajor = !USE_ATOMIC && TILE_MAJOR_C && useFast;
	auto dstPlane = useTileMajor ?
		partial[static_cast<uint64_t>(core) * 16U * stride] :
		partial[static_cast<uint64_t>(dstSlot) * planeElems];

	if (countK == 0U) {
		if constexpr (USE_ATOMIC) { WaitEvent(QBM_ZERO_TO_AIC_FLAG); }
	} else if constexpr (M_CAP == 128U && N_CAP == 64U && NN_ENGINE_MODE == 3U) {
		QuantBatchMatMulV3SplitKMmad<false, false, 128U, 64U,
			false, false, false, TILE_MAJOR_C, true, true> engine;
		const uint16_t readyFlag = USE_ATOMIC ? QBM_ZERO_TO_AIC_FLAG : 0U;
		const bool tm = !USE_ATOMIC && TILE_MAJOR_C && (m % 16U == 0U);
		if (m == 128U && n == 64U) {
			engine.Compute(a[firstK], b[static_cast<uint64_t>(firstK) * 64U],
				partial[static_cast<uint64_t>(dstSlot) * (tm ? 16U : 128U) * 64U],
				128U, 64U, countK, k, 64U, tm ? workers : 64U,
				false, false, false, USE_ATOMIC, true, false, 64U, 0U, false, true,
				QBM_SPLIT_PACK_STAGE_K, readyFlag, 0U, bypassL2);
		} else {
			engine.Compute(a[firstK], b[static_cast<uint64_t>(firstK) * n],
				tm ? partial[static_cast<uint64_t>(dstSlot) * 16U * stride] :
					 partial[static_cast<uint64_t>(dstSlot) * planeElems],
				m, stride, countK, k, n, tm ? workers : stride,
				false, false, false, USE_ATOMIC, true, false, n, 0U, false, true,
				QBM_SPLIT_PACK_STAGE_K, readyFlag, 0U, bypassL2);
		}
	} else if constexpr (M_CAP == 128U && N_CAP == 64U && (NN_ENGINE_MODE == 1U || NN_ENGINE_MODE == 4U)) {
		if (m == 128U && n == 64U && k % 32U == 0U && (k / 4U) <= 65535U && !useTileMajor) {
			QbmRawNnSplitM2048Engine<(NN_ENGINE_MODE == 4U ? 1536U : 2048U), BYPASS_L2_8MB> splitM;
			splitM.Compute(a[firstK], b[static_cast<uint64_t>(firstK) * n],
				dstPlane, countK, k, USE_ATOMIC, core & 1U);
		} else {
			QuantBatchMatMulV3SplitKMmad<false, false, 128U, 64U,
				false, false, false, false, true, true> engine;
			engine.Compute(a[firstK], b[static_cast<uint64_t>(firstK) * n],
				partial[static_cast<uint64_t>(dstSlot) * planeElems],
				m, stride, countK, k, n, stride, false, false, false,
				USE_ATOMIC, true, false, n, 0U, false, true,
				QBM_SPLIT_PACK_STAGE_K, USE_ATOMIC ? QBM_ZERO_TO_AIC_FLAG : 0U);
		}
	} else if constexpr (M_CAP == 128U && N_CAP == 128U && (NN_ENGINE_MODE == 2U || NN_ENGINE_MODE == 4U)) {
		if (m == 128U && n == 96U && k % 32U == 0U && (k / 4U) <= 65535U && !useTileMajor) {
			QbmRawNnSplitM2048N96Engine<(NN_ENGINE_MODE == 4U ? 1536U : 2048U), 1024U, BYPASS_L2_8MB> splitM96;
			splitM96.Compute(a[firstK], b[static_cast<uint64_t>(firstK) * n],
				dstPlane, countK, k, USE_ATOMIC, core & 1U);
		} else if (useFast) {
			QbmRawNnSplitKEngine<M_CAP, N_CAP> fastEngine;
			fastEngine.Compute(a[firstK], b[static_cast<uint64_t>(firstK) * n],
				dstPlane, m, n, countK, k, n, stride, USE_ATOMIC,
				useTileMajor ? workers : 0U);
		} else {
			QuantBatchMatMulV3SplitKMmad<false, false, M_CAP, N_CAP,
				false, false, false, false, true> engine;
			engine.Compute(a[firstK], b[static_cast<uint64_t>(firstK) * n],
				partial[static_cast<uint64_t>(dstSlot) * planeElems],
				m, stride, countK, k, n, stride, USE_ATOMIC, false, false,
				USE_ATOMIC, true, false, n, 0U, false, true);
			if constexpr (USE_ATOMIC) {
				WaitEvent(QBM_ZERO_TO_AIC_FLAG);
				engine.Store(partial[static_cast<uint64_t>(dstSlot) * planeElems],
					m, stride, stride, true);
			}
		}
	} else if constexpr (M_CAP == 128U && (N_CAP == 128U || N_CAP == 64U)) {
		if (useFast) {
			QbmRawNnSplitKEngine<M_CAP, N_CAP> fastEngine;
			fastEngine.Compute(a[firstK], b[static_cast<uint64_t>(firstK) * n],
				dstPlane, m, n, countK, k, n, stride, USE_ATOMIC,
				useTileMajor ? workers : 0U);
		} else {
			QuantBatchMatMulV3SplitKMmad<false, false, M_CAP, N_CAP,
				false, false, false, false, true> engine;
			engine.Compute(a[firstK], b[static_cast<uint64_t>(firstK) * n],
				partial[static_cast<uint64_t>(dstSlot) * planeElems],
				m, stride, countK, k, n, stride, USE_ATOMIC, false, false,
				USE_ATOMIC, true, false, n, 0U, false, true);
			if constexpr (USE_ATOMIC) {
				WaitEvent(QBM_ZERO_TO_AIC_FLAG);
				engine.Store(partial[static_cast<uint64_t>(dstSlot) * planeElems],
					m, stride, stride, true);
			}
		}
	} else {
		QuantBatchMatMulV3SplitKMmad<false, false, M_CAP, N_CAP,
			false, false, false, TILE_MAJOR_C, true, (M_CAP == 128U && N_CAP == 64U)> engine;
		const uint16_t readyFlag = USE_ATOMIC ? QBM_ZERO_TO_AIC_FLAG : 0U;
		const bool tm = !USE_ATOMIC && TILE_MAJOR_C && (m % 16U == 0U);
		if constexpr (M_CAP == 128U && N_CAP == 64U) {
			if (m == M_CAP && n == N_CAP) {
				engine.Compute(a[firstK], b[static_cast<uint64_t>(firstK) * N_CAP],
					partial[static_cast<uint64_t>(dstSlot) * (TILE_MAJOR_C && !USE_ATOMIC ? 16U : M_CAP) * N_CAP],
					M_CAP, N_CAP, countK, k, N_CAP,
					(TILE_MAJOR_C && !USE_ATOMIC) ? workers : N_CAP,
					false, false, false, USE_ATOMIC, true, false, N_CAP, 0U, false, true,
					QBM_SPLIT_PACK_STAGE_K, readyFlag);
			} else {
				engine.Compute(a[firstK], b[static_cast<uint64_t>(firstK) * n],
					tm ? partial[static_cast<uint64_t>(dstSlot) * 16U * stride] :
						 partial[static_cast<uint64_t>(dstSlot) * planeElems],
					m, stride, countK, k, n, tm ? workers : stride,
					false, false, false, USE_ATOMIC, true, false, n, 0U, false, true,
					QBM_SPLIT_PACK_STAGE_K, readyFlag);
			}
		} else {
			engine.Compute(a[firstK], b[static_cast<uint64_t>(firstK) * n],
				partial[static_cast<uint64_t>(dstSlot) * planeElems],
				m, stride, countK, k, n, stride, false, false, false,
				USE_ATOMIC, true, false, n, 0U, false, true,
				QBM_SPLIT_PACK_STAGE_K, readyFlag);
		}
	}
	CrossCoreSetFlag<0, PIPE_FIX>(SYNC_AIC_FLAG);
	CrossCoreWaitFlag(SYNC_AIC_FLAG);
	NotifyEvent<PIPE_FIX>(4U);
}


template<uint32_t C1_MODE = 0U, bool BYPASS_L2_8MB = false, uint32_t ATOMIC_PLANES = 4U>
__aicore__ inline void RunRawRowMajorCube(GM_ADDR x1, GM_ADDR x2,
	GM_ADDR workspace, const QuantBatchMatMulV3TilingData* td)
{
	if (td->m > 128U) {
		RunRawRowMajorCubeBounded<256U, 128U, ATOMIC_PLANES, false, 0U, BYPASS_L2_8MB>(x1, x2, workspace, td);
	} else if (td->n > 128U) {
		RunRawRowMajorCubeBounded<128U, 256U, ATOMIC_PLANES, false, 0U, BYPASS_L2_8MB>(x1, x2, workspace, td);
	} else {
		RunRawRowMajorCubeBounded<128U, 128U, ATOMIC_PLANES, false, C1_MODE, BYPASS_L2_8MB>(x1, x2, workspace, td);
	}
}

template<uint32_t TILE_ELEMS = 1024U, bool PREFETCH_METADATA = false, bool TILE_MAJOR_C = false,
	uint32_t ATOMIC_PLANES = 0U, bool SKIP_ZERO = false,
	uint16_t ZERO_AIV_FLAG = QBM_ZERO_ALL_AIV_FLAG, uint16_t ZERO_AIC_FLAG = QBM_ZERO_TO_AIC_FLAG,
	bool EXACT_BALANCED_ROWS = false>
class QuantBatchMatMulV3RawSplitKPost {
	static constexpr uint32_t TILE = TILE_ELEMS, SPLITS = 24U;
	static constexpr bool USE_ATOMIC = ATOMIC_PLANES > 0U;
	static constexpr uint32_t MAX_PLANES = USE_ATOMIC ? ATOMIC_PLANES : SPLITS;
	static_assert(TILE == 512U || TILE == 1024U, "Bounded epilogue tiles");
	static_assert(ATOMIC_PLANES <= 8U, "Bounded atomic plane count");
	static constexpr uint32_t C_PANEL_ROWS = 16U;
	static constexpr uint32_t CHANNELS = 256U, TOKENS = 16U;
	__aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
public:
	__aicore__ inline void Run(GM_ADDR scales, GM_ADDR tokens, GM_ADDR output,
		GM_ADDR workspace, AscendC::TPipe* /*pipe*/, const QuantBatchMatMulV3TilingData* td,
		uint32_t outputStride = 0U)
	{
		using namespace AscendC;
		const uint32_t m = td->m, n = td->n;
		const uint32_t stride = outputStride == 0U ? (n + 31U) / 32U * 32U : outputStride;
		const uint32_t splits = td->matmulTiling.usedCoreNum;
		const uint32_t worker = GetBlockIdx(), workers = splits * GetTaskRation();
		const uint32_t maxRowsPerTile = Min(TOKENS, TILE / stride);
		const bool useTileMajor = !USE_ATOMIC && TILE_MAJOR_C && (m % C_PANEL_ROWS == 0U);
		const uint32_t balancedRows = (m + workers - 1U) / workers;
		const uint32_t alignedRows = (!EXACT_BALANCED_ROWS && maxRowsPerTile >= 8U) ?
			((balancedRows + 7U) / 8U * 8U) : balancedRows;
		const uint32_t rowsPerTile = useTileMajor ? maxRowsPerTile :
			Min(maxRowsPerTile, alignedRows);
		const uint64_t plane = static_cast<uint64_t>(m) * stride;
		const uint32_t activePlanes = USE_ATOMIC ? Min(ATOMIC_PLANES, splits) : splits;

		GlobalTensor<int32_t> partial;
		partial.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace), plane * activePlanes);

		if constexpr (USE_ATOMIC && !SKIP_ZERO) {
			constexpr uint32_t DMA_BLOCK_ELEMS = 8U;
			constexpr uint32_t ZERO_TILE = 8192U;
			const uint32_t totalBlocks = static_cast<uint32_t>((plane * activePlanes) / DMA_BLOCK_ELEMS);
			const uint32_t begin = (worker * totalBlocks / workers) * DMA_BLOCK_ELEMS;
			const uint32_t end = ((worker + 1U) * totalBlocks / workers) * DMA_BLOCK_ELEMS;
			if (begin < end) {
				LocalTensor<int32_t> zeros(TPosition::VECCALC, 0U, ZERO_TILE);
				Duplicate(zeros, static_cast<int32_t>(0), Min(end - begin, ZERO_TILE));
				SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
				WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
				for (uint32_t off = begin; off < end; off += ZERO_TILE) {
					DataCopy(partial[off], zeros, Min(end - off, ZERO_TILE));
				}
			}
			CrossCoreSetFlag<0, PIPE_MTE3>(ZERO_AIV_FLAG);
			CrossCoreWaitFlag(ZERO_AIV_FLAG);
			NotifyEvent<PIPE_MTE3>(ZERO_AIC_FLAG);
		}

		if (worker * rowsPerTile >= m) {
			WaitEvent(4U);
			return;
		}

		GlobalTensor<float> channelGm, tokenGm;
		GlobalTensor<bfloat16_t> out;
		channelGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales), td->scaleLen);
		tokenGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tokens), m);
		out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output), static_cast<uint64_t>(m) * n);

		// Direct UB allocation (zero TPipe init/destroy overhead for both atomic and multi-plane).
		constexpr uint32_t OFF_PLANES = 0U;
		constexpr uint32_t OFF_FP = OFF_PLANES + MAX_PLANES * TILE * sizeof(int32_t);
		constexpr uint32_t OFF_RES = OFF_FP + TILE * sizeof(float);
		constexpr uint32_t OFF_META = OFF_RES + TILE * sizeof(bfloat16_t);
		LocalTensor<int32_t> planes(TPosition::VECCALC, OFF_PLANES, MAX_PLANES * TILE);
		LocalTensor<float> fp(TPosition::VECCALC, OFF_FP, TILE);
		LocalTensor<bfloat16_t> result(TPosition::VECCALC, OFF_RES, TILE);
		LocalTensor<float> channel(TPosition::VECCALC, OFF_META, CHANNELS + TOKENS + TOKENS * 8U + TILE);
		if constexpr (USE_ATOMIC && !SKIP_ZERO) {
			SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
			WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
		}
		auto token = channel[CHANNELS];
		auto broadcast = token[TOKENS];
		auto fused = broadcast[TOKENS * 8U];
		DataCopyPadExtParams<float> padding{false, 0U, 0U, 0.0f};
		float scalarScale = 1.0f;
		if (td->scaleLen == 1U) {
			scalarScale = channelGm.GetValue(0U);
		} else if (n % 8U == 0U) {
			DataCopy(channel, channelGm, n);
		} else {
			DataCopyExtParams cp{1U, n * 4U, 0U, 0U, 0U};
			DataCopyPad(channel, channelGm, cp, padding);
		}
		const bool metadataPrefetched = PREFETCH_METADATA && m <= workers * rowsPerTile;
		if constexpr (PREFETCH_METADATA) {
			if (metadataPrefetched) {
				const uint32_t firstRow = worker * rowsPerTile;
				const uint32_t rows = Min(rowsPerTile, m - firstRow);
				const uint32_t elems = rows * stride;
				if (firstRow % 8U == 0U && rows % 8U == 0U) {
					DataCopy(token, tokenGm[firstRow], rows);
				} else {
					DataCopyExtParams tp{1U, rows * 4U, 0U, 0U, 0U};
					DataCopyPad(token, tokenGm[firstRow], tp, padding);
				}
				SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
				WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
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
		}
		WaitEvent(4U);
		for (uint32_t row = worker * rowsPerTile; row < m;
			row += workers * rowsPerTile) {
			const uint32_t rows = Min(rowsPerTile, m - row), elems = rows * stride;
			if constexpr (USE_ATOMIC) {
				if (activePlanes == 1U) {
					DataCopy(planes, partial[static_cast<uint64_t>(row) * stride], elems);
				} else {
					DataCopyParams dp{static_cast<uint16_t>(activePlanes),
						static_cast<uint16_t>(elems / 8U),
						static_cast<uint16_t>((plane - elems) / 8U), 0U};
					DataCopy(planes, partial[static_cast<uint64_t>(row) * stride], dp);
				}
			} else if (useTileMajor) {
				const uint64_t sourceRow = static_cast<uint64_t>(row / C_PANEL_ROWS) *
					splits * C_PANEL_ROWS + row % C_PANEL_ROWS;
				DataCopyParams dp{};
				if (rows == C_PANEL_ROWS) {
					dp.blockCount = 1U;
					dp.blockLen = static_cast<uint16_t>(splits * elems / 8U);
				} else {
					dp.blockCount = static_cast<uint16_t>(splits);
					dp.blockLen = static_cast<uint16_t>(elems / 8U);
					dp.srcStride = static_cast<uint16_t>((C_PANEL_ROWS * stride - elems) / 8U);
				}
				DataCopy(planes, partial[sourceRow * stride], dp);
			} else {
				DataCopyParams dp{static_cast<uint16_t>(splits),
					static_cast<uint16_t>(elems / 8U),
					static_cast<uint16_t>((plane - elems) / 8U), 0U};
				DataCopy(planes, partial[static_cast<uint64_t>(row) * stride], dp);
			}
			if (!metadataPrefetched) {
				if (row % 8U == 0U && rows % 8U == 0U) {
					DataCopy(token, tokenGm[row], rows);
				} else {
					DataCopyExtParams tp{1U, rows * 4U, 0U, 0U, 0U};
					DataCopyPad(token, tokenGm[row], tp, padding);
				}
			}
			SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
			WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
			for (uint32_t active = activePlanes; active > 1U;) {
				const uint32_t keep = (active + 1U) / 2U;
				Add(planes, planes, planes[keep * elems], (active / 2U) * elems);
				PipeBarrier<PIPE_V>();
				active = keep;
			}
			Cast(fp, planes, RoundMode::CAST_RINT, elems);
			if (!metadataPrefetched) { Brcb(broadcast, token, (rows + 7U) / 8U, {1, 8}); }
			PipeBarrier<PIPE_V>();
			if (metadataPrefetched) {
				Mul(fp, fp, fused, elems);
				PipeBarrier<PIPE_V>();
			} else {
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
				PipeBarrier<PIPE_V>();
			}
			Cast(result, fp, RoundMode::CAST_RINT, elems);
			SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
			WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
			if (stride == n && (static_cast<uint64_t>(row) * n) % 16U == 0U &&
				elems % 16U == 0U) {
				DataCopy(out[static_cast<uint64_t>(row) * n], result, elems);
			} else {
				DataCopyExtParams op{static_cast<uint16_t>(rows), n * 2U,
					(stride - n) / 16U, 0U, 0U};
				DataCopyPad(out[static_cast<uint64_t>(row) * n], result, op);
			}
			if (row + workers * rowsPerTile < m) {
				SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
				WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
			}
		}
		PipeBarrier<PIPE_MTE3>();
	}
};
}
#endif

#ifndef QUANT_BATCH_MAT_MUL_V3_RAW_FT_PANEL_H
#define QUANT_BATCH_MAT_MUL_V3_RAW_FT_PANEL_H
#include "kernel_operator.h"
#include "quant_batch_mat_mul_v3_tiling_data.h"
namespace NsQuantBatchMatMulV3 {
// Keep the complete transposed B window in L1 and overlap whole-K A row panels.
// The FP32 views carry bytes; all arithmetic remains signed INT8 -> INT32.
template <bool SKIP_PIPE_M = false, uint32_t ATOMIC_PLANES = 0U, bool GRAIN_512 = false, bool BYPASS_L2 = false>
class QuantBatchMatMulV3RawFtPanel {
	static constexpr uint32_t PM = 32U, NC = 64U, MAX_K = 4096U, TK = 512U;
	static constexpr uint32_t A_BYTES = PM * MAX_K;
	static_assert(2U * A_BYTES + NC * MAX_K <= 512U * 1024U, "L1 capacity");
	static_assert(2U * PM * TK <= 64U * 1024U && 2U * NC * TK <= 64U * 1024U,
		"L0 operand capacity");
	__aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
	__aicore__ inline void Copy(AscendC::LocalTensor<int8_t> dst,
		AscendC::GlobalTensor<int8_t> src, uint32_t rows, uint32_t k, uint32_t stride)
	{
		using namespace AscendC;
		GlobalTensor<float> bytes;
		bytes.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(
			const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
		if constexpr (BYPASS_L2) { bytes.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE); }
		Nd2NzParams dp{};
		dp.ndNum = 1U; dp.nValue = rows; dp.dValue = k / 4U;
		dp.srcDValue = stride / 4U; dp.dstNzC0Stride = rows; dp.dstNzNStride = 1U;
		DataCopy(dst.ReinterpretCast<float>(), bytes, dp);
	}
public:
	__aicore__ inline void Run(GM_ADDR x1, GM_ADDR x2, GM_ADDR workspace,
		const QuantBatchMatMulV3TilingData* td)
	{
		using namespace AscendC;
		const uint32_t core = GetBlockIdx(), workers = td->matmulTiling.usedCoreNum;
		if (core >= workers) { return; }
		const uint32_t m = td->m, n = td->n, k = td->k;
		const uint32_t singleK = td->matmulTiling.singleCoreK;
		uint32_t firstK = core * singleK;
		uint32_t curK = firstK < k ? Min(singleK, k - firstK) : 0U;
		if constexpr (GRAIN_512) {
			if (k / 512U >= workers) {
				const uint32_t tb = k / 512U, rem = k % 512U;
				const uint32_t bb = tb / workers, ex = tb % workers;
				const uint32_t cf = (core * bb + (core < ex ? core : ex)) * 512U;
				const uint32_t cc = (bb + (core < ex ? 1U : 0U)) * 512U + (core + 1U == workers ? rem : 0U);
				if (cc <= MAX_K) { firstK = cf; curK = cc; }
			}
		}
		const uint32_t panels = m / PM;
		GlobalTensor<int8_t> a, b;
		GlobalTensor<int32_t> out;
		a.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1), static_cast<uint64_t>(m) * k);
		b.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2), static_cast<uint64_t>(n) * k);
		constexpr bool USE_ATOMIC = (ATOMIC_PLANES > 0U);
		const uint32_t activePlanes = USE_ATOMIC ?
			(ATOMIC_PLANES < workers ? ATOMIC_PLANES : workers) : workers;
		const uint32_t dstSlot = USE_ATOMIC ? (core % activePlanes) : core;
		out.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace) +
			static_cast<uint64_t>(dstSlot) * m * n, m * n);
		SetMMLayoutTransform(false);
		LocalTensor<int8_t> a1(TPosition::A1, 0U, 2U * A_BYTES);
		LocalTensor<int8_t> b1(TPosition::B1, 2U * A_BYTES, NC * MAX_K);
		LocalTensor<int8_t> a0(TPosition::A2, 0U, 2U * PM * TK);
		LocalTensor<int8_t> b0(TPosition::B2, 0U, 2U * NC * TK);
		LocalTensor<int32_t> c0(TPosition::CO1, 0U, 96U * NC);
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
		Copy(b1, b[firstK], n, curK, k);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		Copy(a1, a[firstK], PM, curK, k);
		SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
		uint32_t op = 0U;
		for (uint32_t panel = 0U; panel < panels; ++panel) {
			const uint32_t slot = panel & 1U;
			if (panel + 1U < panels) {
				const uint32_t next = slot ^ 1U;
				const event_t ready = static_cast<event_t>(2U + next);
				WaitFlag<HardEvent::MTE1_MTE2>(ready);
				Copy(a1[next * A_BYTES], a[static_cast<uint64_t>(panel + 1U) * PM * k + firstK],
					PM, curK, k);
				SetFlag<HardEvent::MTE2_MTE1>(ready);
			}
			WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(2U + slot));
			for (uint32_t inner = 0U; inner < curK; inner += TK, ++op) {
				const uint32_t pk = (Min(TK, curK - inner) + 31U) / 32U * 32U;
				const uint32_t operand = op & 1U;
				const event_t free = static_cast<event_t>(4U + operand);
				WaitFlag<HardEvent::M_MTE1>(free);
				auto al = a0[operand * PM * TK]; auto bl = b0[operand * NC * TK];
				LoadData2DParams ap{};
				ap.repeatTimes = pk / 32U; ap.srcStride = PM / 16U;
				for (uint32_t row = 0U; row < PM; row += 16U) {
					LoadData(al[row * pk], a1[slot * A_BYTES + inner * PM + row * 32U], ap);
				}
				LoadData2DParams bp{};
				bp.repeatTimes = pk / 32U * (n / 16U); bp.srcStride = 1U;
				LoadData(bl, b1[inner * n], bp);
				SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
				WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
				MmadParams mp{};
				mp.m = PM; mp.n = n; mp.k = pk; mp.cmatrixInitVal = inner == 0U; mp.unitFlag = 0U;
				Mmad(c0[panel * PM * n], al, bl, mp);
				if constexpr (!SKIP_PIPE_M) {
					if (PM * n < 10U * 256U) { PipeBarrier<PIPE_M>(); }
				}
				SetFlag<HardEvent::M_MTE1>(free);
			}
			SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(2U + slot));
		}
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
		SetFlag<HardEvent::M_FIX>(EVENT_ID0); WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
		if constexpr (USE_ATOMIC) {
			WaitEvent(QBM_ZERO_TO_AIC_FLAG);
		}
		FixpipeParamsV220 fp{};
		fp.mSize = PM; fp.nSize = n; fp.srcStride = PM; fp.dstStride = n;
		fp.ndNum = panels; fp.srcNdStride = PM * n * sizeof(int32_t) / 1024U;
		fp.dstNdStride = PM * n; fp.quantPre = QuantMode_t::NoQuant; fp.unitFlag = 0U;
		if constexpr (USE_ATOMIC) {
			SetAtomicAdd<int32_t>();
		} else {
			SetAtomicNone();
		}
		Fixpipe(out, c0, fp);
		SetAtomicNone();
		CrossCoreSetFlag<0, PIPE_FIX>(SYNC_AIC_FLAG); CrossCoreWaitFlag(SYNC_AIC_FLAG);
		NotifyEvent<PIPE_FIX>(4U);
	}
};
}
#endif
