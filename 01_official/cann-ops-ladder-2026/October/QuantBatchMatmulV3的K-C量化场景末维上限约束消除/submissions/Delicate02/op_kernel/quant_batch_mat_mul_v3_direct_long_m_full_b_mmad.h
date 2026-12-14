#ifndef QUANT_BATCH_MAT_MUL_V3_DIRECT_LONG_M_FULL_B_MMAD_H
#define QUANT_BATCH_MAT_MUL_V3_DIRECT_LONG_M_FULL_B_MMAD_H
#include "kernel_operator.h"

namespace NsQuantBatchMatMulV3 {
// TT with a short B: retain its complete NZ matrix in L0B.
// - ComputeSweeps8Slot512: 8x64 KiB L1 ring (WM=512, WK=128), B1 aliased at
//   slot 7, 7-deep continuous MTE2 queue, configurable L2 ring depth and carrier.
// - ComputeSweeps: general k<=512 fallback with 2x256 KiB L1 and configurable ring.
class QuantBatchMatMulV3DirectLongMFullBMmad {
	static constexpr uint32_t LM = 512U, TM = 256U, TN = 64U;
	static constexpr uint32_t TK = 128U, MK = 512U;
	static constexpr uint32_t WM8 = 512U, WK8 = 128U, SLOT8_BYTES = WM8 * WK8;
	static_assert(2U * LM * MK <= 512U * 1024U, "L1 capacity");
	static_assert(8U * SLOT8_BYTES == 512U * 1024U, "8-slot 512x128 L1 capacity");
	static_assert(7U * SLOT8_BYTES + TN * MK <= 512U * 1024U, "B1 alias capacity");
	static_assert(2U * TM * TK <= 64U * 1024U, "L0A capacity");
	static_assert(TN * MK <= 64U * 1024U, "L0B capacity");
	static_assert(2U * TM * TN * sizeof(int32_t) <= 128U * 1024U, "L0C capacity");

	__aicore__ inline uint32_t Min(uint32_t x, uint32_t y) { return x < y ? x : y; }

	template <bool USE_FLOAT = false>
	__aicore__ inline void CopyA(AscendC::LocalTensor<int8_t> dst,
		AscendC::GlobalTensor<int8_t> src, uint32_t m, uint32_t k, uint32_t pitch,
		bool bypassL2 = true)
	{
		AscendC::Nd2NzParams p{};
		p.ndNum = 1U; p.nValue = k; p.dValue = m;
		p.srcDValue = pitch; p.dstNzC0Stride = k; p.dstNzNStride = 1U;
		if (pitch <= 65535U) {
			AscendC::DataCopy(dst, src, p);
		} else if (!USE_FLOAT && m % 2U == 0U && pitch % 2U == 0U && pitch / 2U <= 65535U) {
			AscendC::GlobalTensor<half> view;
			view.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(
				const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
			if (bypassL2) { view.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE); }
			p.dValue = m / 2U;
			p.srcDValue = pitch / 2U;
			AscendC::DataCopy(dst.ReinterpretCast<half>(), view, p);
		} else {
			AscendC::GlobalTensor<float> view;
			view.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(
				const_cast<__gm__ int8_t*>(src.GetPhyAddr())));
			if (bypassL2) { view.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE); }
			p.dValue = m / 4U;
			p.srcDValue = pitch / 4U;
			AscendC::DataCopy(dst.ReinterpretCast<float>(), view, p);
		}
	}

	template <bool USE_FLOAT = false>
	__aicore__ inline void EnqueuePkg8(AscendC::LocalTensor<int8_t> a1,
		AscendC::GlobalTensor<int8_t> a, uint32_t pkg,
		uint32_t core, uint32_t workers, uint32_t fullSweeps,
		uint32_t tailStart, uint32_t tailM, uint32_t aStride)
	{
		using namespace AscendC;
		const uint32_t slot = pkg & 7U;
		const event_t ev = static_cast<event_t>(slot);
		const uint32_t g = pkg >> 2U;
		const uint32_t q = pkg & 3U;
		const uint32_t lane = (core + g * 3U) % workers;
		const uint32_t gStart = g < fullSweeps ? (g * workers + lane) * WM8 : tailStart;
		const uint32_t gM = g < fullSweeps ? WM8 : tailM;
		const bool bypass = g < fullSweeps || ((tailStart & 511U) == 0U && (tailM & 511U) == 0U);
		WaitFlag<HardEvent::MTE1_MTE2>(ev);
		CopyA<USE_FLOAT>(a1[slot * SLOT8_BYTES],
			a[static_cast<uint64_t>(q * WK8) * aStride + gStart], gM, WK8, aStride, bypass);
		SetFlag<HardEvent::MTE2_MTE1>(ev);
	}

public:
	// 8x64 KiB (WM=512, WK=128) engine: B1 aliased at slot 7, 7-deep MTE2 queue,
	// zero atomic overhead.
	template <uint32_t RING = 4U, bool USE_FLOAT = true>
	__aicore__ inline void ComputeSweeps8Slot512(AscendC::GlobalTensor<int8_t> a,
		AscendC::GlobalTensor<int8_t> b, AscendC::GlobalTensor<int32_t> out,
		uint32_t core, uint32_t workers, uint32_t fullSweeps,
		uint32_t tailStart, uint32_t tailM,
		uint32_t n, uint32_t aStride, uint32_t bStride,
		uint32_t outStride, bool reuseB = false, uint16_t readyBase = 0U,
		uint16_t freeBase = 0U)
	{
		using namespace AscendC;
		static_assert((RING & (RING - 1U)) == 0U && RING >= 2U && RING <= 8U, "Power-of-2 ring");
		const uint32_t numGroups = fullSweeps + (tailM > 0U ? 1U : 0U);
		if (numGroups == 0U) { return; }
		const uint32_t totalPkgs = numGroups * 4U;
		SetMMLayoutTransform(false);
		LocalTensor<int8_t> a1(TPosition::A1, 0U, 8U * SLOT8_BYTES);
		LocalTensor<int8_t> b1(TPosition::B1, 7U * SLOT8_BYTES, TN * MK);
		LocalTensor<int8_t> a0(TPosition::A2, 0U, 2U * TM * TK);
		LocalTensor<int8_t> b0(TPosition::B2, 0U, TN * MK);
		LocalTensor<int32_t> c0(TPosition::CO1, 0U, 2U * TM * TN);
		if (!reuseB) {
			Nd2NzParams p{};
			p.ndNum = 1U; p.nValue = n; p.dValue = MK;
			p.srcDValue = bStride; p.dstNzC0Stride = n; p.dstNzNStride = 1U;
			DataCopy(b1, b, p);
			SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
		}
		#pragma unroll
		for (uint32_t slot = 0U; slot < 7U; ++slot) {
			SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(slot));
		}
		const uint32_t seeds = Min(7U, totalPkgs);
		for (uint32_t seed = 0U; seed < seeds; ++seed) {
			EnqueuePkg8<USE_FLOAT>(a1, a, seed, core, workers, fullSweeps, tailStart, tailM, aStride);
		}
		if (!reuseB) {
			WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
			LoadData2DParams lp{};
			lp.repeatTimes = (MK / 32U) * (n / 16U); lp.srcStride = 1U;
			LoadData(b0, b1, lp);
		}
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
		constexpr uint32_t K_FRACTALS = TK / 32U;
		uint32_t operation = 0U, tile = 0U;
		for (uint32_t pkg = 0U; pkg < totalPkgs; ++pkg) {
			const uint32_t g = pkg >> 2U;
			const uint32_t q = pkg & 3U;
			const uint32_t slot = pkg & 7U;
			const event_t curEv = static_cast<event_t>(slot);
			if (pkg + 7U < totalPkgs) {
				EnqueuePkg8<USE_FLOAT>(a1, a, pkg + 7U, core, workers, fullSweeps, tailStart, tailM, aStride);
			}
			WaitFlag<HardEvent::MTE2_MTE1>(curEv);
			const uint32_t groupM = g < fullSweeps ? WM8 : tailM;
			for (uint32_t mi = 0U, sub = 0U; mi < groupM; mi += TM, ++sub) {
				const uint32_t cm = Min(TM, groupM - mi);
				const bool lastSub = (mi + TM >= groupM);
				auto acc = c0[sub * TM * TN];
				const uint32_t operand = operation++ & 1U;
				const event_t consumed = static_cast<event_t>(4U + operand);
				WaitFlag<HardEvent::M_MTE1>(consumed);
				auto al = a0[operand * TM * TK];
				LoadData2dTransposeParams ap{};
				const uint32_t a1Offset = slot * SLOT8_BYTES + mi * WK8;
				ap.dstFracGap = K_FRACTALS - 1U;
				if (cm > TK) {
					ap.repeatTimes = cm / 32U;
					ap.srcStride = WK8 / 32U;
					ap.dstGap = 2U * K_FRACTALS - 1U;
					for (uint32_t innerK = 0U; innerK < TK; innerK += 32U) {
						LoadDataWithTranspose(al[innerK * 16U],
							a1[a1Offset + innerK * 32U], ap);
					}
				} else {
					ap.repeatTimes = K_FRACTALS;
					ap.srcStride = 1U;
					ap.dstGap = 0U;
					for (uint32_t row = 0U; row < cm; row += 32U) {
						LoadDataWithTranspose(al[row * TK], a1[a1Offset + row * WK8], ap);
					}
				}
				if (lastSub) {
					SetFlag<HardEvent::MTE1_MTE2>(curEv);
				}
				SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
				WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
				MmadParams mp{};
				mp.m = cm; mp.n = n; mp.k = TK;
				mp.cmatrixInitVal = (q == 0U);
				mp.unitFlag = (q == 3U) ? 3U : 2U;
				Mmad(acc, al, b0[q * WK8 * n], mp);
				if (cm * n < 10U * 256U) { PipeBarrier<PIPE_M>(); }
				SetFlag<HardEvent::M_MTE1>(consumed);
				if (q == 3U) {
					if (freeBase != 0U && tile >= RING) {
						CrossCoreWaitFlag<2, PIPE_FIX>(static_cast<uint16_t>(freeBase + (tile & 1U)));
					}
					FixpipeParamsV220 fp{};
					fp.mSize = cm; fp.nSize = n; fp.srcStride = cm; fp.dstStride = outStride;
					fp.ndNum = 1U; fp.quantPre = QuantMode_t::NoQuant; fp.unitFlag = 3U;
					const uint64_t outOffset = static_cast<uint64_t>(tile & (RING - 1U)) * TM * outStride;
					Fixpipe(out[outOffset], acc, fp);
					CrossCoreSetFlag<2, PIPE_FIX>(static_cast<uint16_t>(readyBase + (tile & 1U)));
					++tile;
				}
			}
		}
		#pragma unroll
		for (uint32_t slot = 0U; slot < 8U; ++slot) {
			WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(slot));
		}
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
		PipeBarrier<PIPE_FIX>();
	}

	template <bool USE_FLOAT = false>
	__aicore__ inline void EnqueuePkg4(AscendC::LocalTensor<int8_t> a1,
		AscendC::GlobalTensor<int8_t> a, uint32_t pkg,
		uint32_t core, uint32_t workers, uint32_t fullSweeps,
		uint32_t tailStart, uint32_t tailM, uint32_t aStride)
	{
		using namespace AscendC;
		constexpr uint32_t WK4 = 256U, SLOT4_BYTES = WM8 * WK4;
		const uint32_t slot = pkg & 3U;
		const event_t ev = static_cast<event_t>(slot);
		const uint32_t g = pkg >> 1U, q = pkg & 1U;
		const uint32_t lane = (core + g * 3U) % workers;
		const uint32_t gStart = g < fullSweeps ? (g * workers + lane) * WM8 : tailStart;
		const uint32_t gM = g < fullSweeps ? WM8 : tailM;
		const bool bypass = g < fullSweeps || ((tailStart & 511U) == 0U && (tailM & 511U) == 0U);
		WaitFlag<HardEvent::MTE1_MTE2>(ev);
		CopyA<USE_FLOAT>(a1[slot * SLOT4_BYTES],
			a[static_cast<uint64_t>(q * WK4) * aStride + gStart], gM, WK4, aStride, bypass);
		SetFlag<HardEvent::MTE2_MTE1>(ev);
	}

	// 4x128 KiB (WM=512, WK=256) engine: B1 aliased at slot 3, 3-deep MTE2 queue,
	// half the Nd2Nz DMA commands of 8x64 KiB.
	template <uint32_t RING = 4U, bool USE_FLOAT = false>
	__aicore__ inline void ComputeSweeps4Slot512(AscendC::GlobalTensor<int8_t> a,
		AscendC::GlobalTensor<int8_t> b, AscendC::GlobalTensor<int32_t> out,
		uint32_t core, uint32_t workers, uint32_t fullSweeps,
		uint32_t tailStart, uint32_t tailM,
		uint32_t n, uint32_t aStride, uint32_t bStride,
		uint32_t outStride, bool reuseB = false, uint16_t readyBase = 0U,
		uint16_t freeBase = 0U)
	{
		using namespace AscendC;
		static_assert((RING & (RING - 1U)) == 0U && RING >= 2U && RING <= 8U, "Power-of-2 ring");
		constexpr uint32_t WK4 = 256U, SLOT4_BYTES = WM8 * WK4;
		static_assert(4U * SLOT4_BYTES == 512U * 1024U, "4-slot 512x256 L1 capacity");
		const uint32_t numGroups = fullSweeps + (tailM > 0U ? 1U : 0U);
		if (numGroups == 0U) { return; }
		const uint32_t totalPkgs = numGroups * 2U;
		SetMMLayoutTransform(false);
		LocalTensor<int8_t> a1(TPosition::A1, 0U, 4U * SLOT4_BYTES);
		LocalTensor<int8_t> b1(TPosition::B1, 3U * SLOT4_BYTES, TN * MK);
		LocalTensor<int8_t> a0(TPosition::A2, 0U, 2U * TM * TK);
		LocalTensor<int8_t> b0(TPosition::B2, 0U, TN * MK);
		LocalTensor<int32_t> c0(TPosition::CO1, 0U, 2U * TM * TN);
		if (!reuseB) {
			Nd2NzParams p{};
			p.ndNum = 1U; p.nValue = n; p.dValue = MK;
			p.srcDValue = bStride; p.dstNzC0Stride = n; p.dstNzNStride = 1U;
			DataCopy(b1, b, p);
			SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
		}
		#pragma unroll
		for (uint32_t slot = 0U; slot < 3U; ++slot) {
			SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(slot));
		}
		const uint32_t seeds = Min(3U, totalPkgs);
		for (uint32_t seed = 0U; seed < seeds; ++seed) {
			EnqueuePkg4<USE_FLOAT>(a1, a, seed, core, workers, fullSweeps, tailStart, tailM, aStride);
		}
		if (!reuseB) {
			WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
			LoadData2DParams lp{};
			lp.repeatTimes = (MK / 32U) * (n / 16U); lp.srcStride = 1U;
			LoadData(b0, b1, lp);
		}
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
		constexpr uint32_t K_FRACTALS = TK / 32U;
		uint32_t operation = 0U, tile = 0U;
		for (uint32_t pkg = 0U; pkg < totalPkgs; ++pkg) {
			const uint32_t g = pkg >> 1U, q = pkg & 1U;
			const uint32_t slot = pkg & 3U;
			const event_t curEv = static_cast<event_t>(slot);
			if (pkg + 3U < totalPkgs) {
				EnqueuePkg4<USE_FLOAT>(a1, a, pkg + 3U, core, workers, fullSweeps, tailStart, tailM, aStride);
			}
			WaitFlag<HardEvent::MTE2_MTE1>(curEv);
			const uint32_t groupM = g < fullSweeps ? WM8 : tailM;
			for (uint32_t mi = 0U, sub = 0U; mi < groupM; mi += TM, ++sub) {
				const uint32_t cm = Min(TM, groupM - mi);
				const bool lastSub = (mi + TM >= groupM);
				auto acc = c0[sub * TM * TN];
				#pragma unroll
				for (uint32_t inner = 0U; inner < WK4; inner += TK) {
					const uint32_t operand = operation++ & 1U;
					const event_t consumed = static_cast<event_t>(4U + operand);
					WaitFlag<HardEvent::M_MTE1>(consumed);
					auto al = a0[operand * TM * TK];
					LoadData2dTransposeParams ap{};
					const uint32_t a1Offset = slot * SLOT4_BYTES + mi * WK4 + inner * 32U;
					ap.dstFracGap = K_FRACTALS - 1U;
					if (cm > TK) {
						ap.repeatTimes = cm / 32U;
						ap.srcStride = WK4 / 32U;
						ap.dstGap = 2U * K_FRACTALS - 1U;
						for (uint32_t innerK = 0U; innerK < TK; innerK += 32U) {
							LoadDataWithTranspose(al[innerK * 16U],
								a1[a1Offset + innerK * 32U], ap);
						}
					} else {
						ap.repeatTimes = K_FRACTALS;
						ap.srcStride = 1U;
						ap.dstGap = 0U;
						for (uint32_t row = 0U; row < cm; row += 32U) {
							LoadDataWithTranspose(al[row * TK], a1[a1Offset + row * WK4], ap);
						}
					}
					if (lastSub && inner + TK >= WK4) {
						SetFlag<HardEvent::MTE1_MTE2>(curEv);
					}
					SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
					WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
					MmadParams mp{};
					mp.m = cm; mp.n = n; mp.k = TK;
					mp.cmatrixInitVal = (q == 0U && inner == 0U);
					mp.unitFlag = (q == 1U && inner + TK >= WK4) ? 3U : 2U;
					Mmad(acc, al, b0[(q * WK4 + inner) * n], mp);
					if (cm * n < 10U * 256U) { PipeBarrier<PIPE_M>(); }
					SetFlag<HardEvent::M_MTE1>(consumed);
				}
				if (q == 1U) {
					if (freeBase != 0U && tile >= RING) {
						CrossCoreWaitFlag<2, PIPE_FIX>(static_cast<uint16_t>(freeBase + (tile & 1U)));
					}
					FixpipeParamsV220 fp{};
					fp.mSize = cm; fp.nSize = n; fp.srcStride = cm; fp.dstStride = outStride;
					fp.ndNum = 1U; fp.quantPre = QuantMode_t::NoQuant; fp.unitFlag = 3U;
					const uint64_t outOffset = static_cast<uint64_t>(tile & (RING - 1U)) * TM * outStride;
					Fixpipe(out[outOffset], acc, fp);
					CrossCoreSetFlag<2, PIPE_FIX>(static_cast<uint16_t>(readyBase + (tile & 1U)));
					++tile;
				}
			}
		}
		#pragma unroll
		for (uint32_t slot = 0U; slot < 4U; ++slot) {
			if (slot < totalPkgs || slot == 3U) {
				WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(slot));
			}
		}
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
		PipeBarrier<PIPE_FIX>();
	}

	template <uint32_t RING = 4U, bool USE_FLOAT = false>
	__aicore__ inline void ComputeSweeps(AscendC::GlobalTensor<int8_t> a,
		AscendC::GlobalTensor<int8_t> b, AscendC::GlobalTensor<int32_t> out,
		uint32_t core, uint32_t workers, uint32_t fullSweeps,
		uint32_t tailStart, uint32_t tailM,
		uint32_t n, uint32_t k, uint32_t aStride, uint32_t bStride,
		uint32_t outStride, bool reuseB = false, uint16_t readyBase = 0U,
		uint16_t freeBase = 0U)
	{
		using namespace AscendC;
		const uint32_t numGroups = fullSweeps + (tailM > 0U ? 1U : 0U);
		if (numGroups == 0U) { return; }
		SetMMLayoutTransform(false);
		LocalTensor<int8_t> a1(TPosition::A1, 0U, 2U * LM * MK);
		LocalTensor<int8_t> b1(TPosition::B1, LM * MK, TN * MK);
		LocalTensor<int8_t> a0(TPosition::A2, 0U, 2U * TM * TK);
		LocalTensor<int8_t> b0(TPosition::B2, 0U, TN * MK);
		LocalTensor<int32_t> c0(TPosition::CO1, 0U, 2U * TM * TN);
		if (!reuseB) {
			Nd2NzParams p{};
			p.ndNum = 1U; p.nValue = n; p.dValue = k;
			p.srcDValue = bStride; p.dstNzC0Stride = n; p.dstNzNStride = 1U;
			DataCopy(b1, b, p);
			SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
		}
		{
			const uint32_t gStart0 = fullSweeps > 0U ? core * LM : tailStart;
			const uint32_t gM0 = fullSweeps > 0U ? LM : tailM;
			const bool bypass0 = fullSweeps > 0U || ((tailStart & 511U) == 0U && (tailM & 511U) == 0U);
			CopyA<USE_FLOAT>(a1, a[gStart0], gM0, k, aStride, bypass0);
			SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
		}
		if (!reuseB) {
			WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
			LoadData2DParams lp{};
			lp.repeatTimes = k / 32U * n / 16U; lp.srcStride = 1U;
			LoadData(b0, b1, lp);
		}
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
		uint32_t operation = 0U, tile = 0U;
		for (uint32_t group = 0U; group < numGroups; ++group) {
			const uint32_t slot = group & 1U;
			const uint32_t groupM = group < fullSweeps ? LM : tailM;
			const event_t ready = static_cast<event_t>(2U + slot);
			if (group + 1U < numGroups) {
				const uint32_t nextG = group + 1U;
				const uint32_t nextLane = (core + nextG * 3U) % workers;
				const uint32_t nextStart = nextG < fullSweeps ?
					(nextG * workers + nextLane) * LM : tailStart;
				const uint32_t nextM = nextG < fullSweeps ? LM : tailM;
				const bool nextBypass = nextG < fullSweeps ||
					((tailStart & 511U) == 0U && (tailM & 511U) == 0U);
				const uint32_t next = slot ^ 1U;
				const event_t nextReady = static_cast<event_t>(2U + next);
				WaitFlag<HardEvent::MTE1_MTE2>(nextReady);
				CopyA<USE_FLOAT>(a1[next * LM * MK], a[nextStart], nextM, k, aStride, nextBypass);
				SetFlag<HardEvent::MTE2_MTE1>(nextReady);
			}
			WaitFlag<HardEvent::MTE2_MTE1>(ready);
			for (uint32_t mi = 0U; mi < groupM; mi += TM, ++tile) {
				const uint32_t cm = Min(TM, groupM - mi);
				auto acc = c0[(tile & 1U) * TM * TN];
				for (uint32_t ki = 0U; ki < k; ki += TK, ++operation) {
					const uint32_t ck = Min(TK, k - ki), operand = operation & 1U;
					const event_t consumed = static_cast<event_t>(4U + operand);
					WaitFlag<HardEvent::M_MTE1>(consumed);
					auto al = a0[operand * TM * TK];
					LoadData2dTransposeParams ap{};
					const uint32_t kFractals = ck / 32U;
					const uint32_t a1Offset = slot * LM * MK + mi * k + ki * 32U;
					ap.dstFracGap = kFractals - 1U;
					if (cm > ck) {
						ap.repeatTimes = cm / 32U;
						ap.srcStride = k / 32U;
						ap.dstGap = 2U * kFractals - 1U;
						for (uint32_t innerK = 0U; innerK < ck; innerK += 32U) {
							LoadDataWithTranspose(al[innerK * 16U],
								a1[a1Offset + innerK * 32U], ap);
						}
					} else {
						ap.repeatTimes = kFractals;
						ap.srcStride = 1U;
						ap.dstGap = 0U;
						for (uint32_t row = 0U; row < cm; row += 32U) {
							LoadDataWithTranspose(al[row * ck], a1[a1Offset + row * k], ap);
						}
					}
					if (mi + TM >= groupM && ki + TK >= k) {
						SetFlag<HardEvent::MTE1_MTE2>(ready);
					}
					SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
					WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
					MmadParams mp{};
					mp.m = cm; mp.n = n; mp.k = ck;
					mp.cmatrixInitVal = ki == 0U; mp.unitFlag = ki + TK >= k ? 3U : 2U;
					Mmad(acc, al, b0[ki * n], mp);
					if (cm * n < 10U * 256U) { PipeBarrier<PIPE_M>(); }
					SetFlag<HardEvent::M_MTE1>(consumed);
				}
				if (freeBase != 0U && tile >= RING) {
					CrossCoreWaitFlag<2, PIPE_FIX>(static_cast<uint16_t>(freeBase + (tile & 1U)));
				}
				FixpipeParamsV220 fp{};
				fp.mSize = cm; fp.nSize = n; fp.srcStride = cm; fp.dstStride = outStride;
				fp.ndNum = 1U; fp.quantPre = QuantMode_t::NoQuant; fp.unitFlag = 3U;
				const uint64_t outOffset = static_cast<uint64_t>(tile & (RING - 1U)) * TM * outStride;
				Fixpipe(out[outOffset], acc, fp);
				CrossCoreSetFlag<2, PIPE_FIX>(static_cast<uint16_t>(readyBase + (tile & 1U)));
			}
		}
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
		PipeBarrier<PIPE_FIX>();
	}
};
}
#endif
