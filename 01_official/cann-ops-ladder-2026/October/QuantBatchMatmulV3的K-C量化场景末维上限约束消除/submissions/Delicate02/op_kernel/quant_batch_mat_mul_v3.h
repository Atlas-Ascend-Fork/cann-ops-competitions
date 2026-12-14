/*!
 * \file quant_batch_mat_mul_v3.h
 * \brief QuantBatchMatMulV3 kernel implementation.
 */

#ifndef QUANTBATCHMATMULV3_H
#define QUANTBATCHMATMULV3_H

#include "quant_batch_mat_mul_v3_tiling_data.h"
#include "quant_batch_mat_mul_v3_tiling_key.h"
#include "kernel_operator.h"
#include "quant_batch_mat_mul_v3_mmad.h"
#include "quant_batch_mat_mul_v3_split_k_mmad.h"
#include "quant_batch_mat_mul_v3_long_n_mmad.h"
#include "quant_batch_mat_mul_v3_long_m_mmad.h"
#include "quant_batch_mat_mul_v3_long_m_full_b_mmad.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/quantization/ascend_dequant.h"

namespace NsQuantBatchMatMulV3 {

using namespace AscendC;

constexpr auto QBM_CFG_MDL_INTRINSICS = GetMDLConfig(true);
constexpr auto QBM_CFG_MDL_DIRECT_SPLIT = GetMDLConfig(false);
constexpr auto QBM_CFG_DEQUANT_MDL =
	GetMDLConfig(false, false, 0, false, false, false, true, true, true, false, false, true);

// One-pass packed-A streaming heuristic, not the physical L2 capacity.
constexpr uint64_t QBM_PACKED_A_L2_BYPASS_MIN_BYTES = 32ULL * 1024ULL * 1024ULL;

using QbmCompactFtAMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int8_t, false>;
using QbmCompactFtBMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int8_t, true>;
using QbmCompactFtCMatmulType = matmul::MatmulType<TPosition::VECIN, CubeFormat::ND, int32_t>;
using QbmCompactFtBiasMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;

__aicore__ constexpr MatmulConfig GetQbmCompactFtStaticBaseConfig()
{
	MatmulConfig cfg = GetMDLConfig(true);
	cfg.basicM = 64;
	cfg.basicN = 256;
	cfg.basicK = 128;
	return cfg;
}

constexpr auto QBM_CFG_COMPACT_FT_STATIC_BASE = GetQbmCompactFtStaticBaseConfig();
constexpr auto QBM_TILING_COMPACT_FT_STATIC_BASE = GetMatmulApiTiling<
	QbmCompactFtAMatmulType, QbmCompactFtBMatmulType, QbmCompactFtCMatmulType,
	QbmCompactFtBiasMatmulType>(QBM_CFG_COMPACT_FT_STATIC_BASE);

template <bool TRANS_X1, bool TRANS_X2, bool VECTOR_LARGE_M = false, bool AIV_ONLY_SINGLE_COLUMN = false>
class QuantBatchMatMulV3Matmul {
public:
	using AMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int8_t, TRANS_X1>;
	using BMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int8_t, TRANS_X2>;
	using CMatmulType = matmul::MatmulType<TPosition::VECIN, CubeFormat::ND, int32_t>;
	using BiasMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;

	matmul::Matmul<AMatmulType, BMatmulType, CMatmulType, BiasMatmulType, QBM_CFG_MDL_INTRINSICS> mm;

	__aicore__ inline QuantBatchMatMulV3Matmul() {}

	__aicore__ inline void Init(
		GM_ADDR x1,
		GM_ADDR x2,
		GM_ADDR scale,
		GM_ADDR pertokenScale,
		GM_ADDR out,
		GM_ADDR userWorkspace,
		TPipe* pipe,
		const QuantBatchMatMulV3TilingData* tilingData)
	{
		const uint32_t rawBlockIdx = static_cast<uint32_t>(GetBlockIdx());
		blockIdx_ = rawBlockIdx;
		pipe_ = pipe;
		tilingData_ = tilingData;
		if (!AIV_ONLY_SINGLE_COLUMN && GetSubBlockIdx() > 0) {
			return;
		}
		m_ = static_cast<uint32_t>(tilingData->m);
		n_ = static_cast<uint32_t>(tilingData->n);
		k_ = static_cast<uint32_t>(tilingData->k);
		scaleLen_ = static_cast<uint32_t>(tilingData->scaleLen);
		vectorLargeM_ = VECTOR_LARGE_M && TRANS_X1 && !TRANS_X2 && m_ > MATMUL_M_LIMIT &&
			k_ <= LARGE_M_VECTOR_K_LIMIT && n_ <= LARGE_M_VECTOR_N_LIMIT;
		singleCoreM_ = static_cast<uint32_t>(tilingData->matmulTiling.singleCoreM);
		singleCoreN_ = static_cast<uint32_t>(tilingData->matmulTiling.singleCoreN);
		singleCoreK_ = static_cast<uint32_t>(tilingData->matmulTiling.singleCoreK);
		baseM_ = static_cast<uint32_t>(tilingData->matmulTiling.baseM);
		baseN_ = static_cast<uint32_t>(tilingData->matmulTiling.baseN);
		usedCoreNum_ = static_cast<uint32_t>(tilingData->matmulTiling.usedCoreNum);
		isMOuter_ = tilingData->matmulTiling.iterateOrder == 0;
		workspacePerCore_ = tilingData->workspacePerCore;

		x1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1),
			static_cast<uint64_t>(tilingData->x1Dim0) * static_cast<uint64_t>(tilingData->x1Dim1));
		x2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2),
			static_cast<uint64_t>(tilingData->x2Dim0) * static_cast<uint64_t>(tilingData->x2Dim1));
		scaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale), scaleLen_);
		pertokenScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pertokenScale), m_);
		outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out), static_cast<uint64_t>(m_) * n_);

		if (singleCoreK_ == 0) {
			singleCoreK_ = k_;
		}
		if (blockIdx_ < usedCoreNum_) {
			GM_ADDR coreWorkspace = userWorkspace + static_cast<uint64_t>(blockIdx_) * workspacePerCore_;
			const uint64_t normalWorkspace =
				AlignUp64(static_cast<uint64_t>(baseM_) * baseN_ * sizeof(int32_t), WORKSPACE_ALIGN);
			matmulWorkspacePerCore_ = normalWorkspace;
			cWorkspacePerCore_ = matmulWorkspacePerCore_;
			aCompactStride_ = AlignUp(baseM_, GM_BLOCK_BYTES);
			if constexpr (!VECTOR_LARGE_M) {
				mm.SetWorkspace(coreWorkspace, matmulWorkspacePerCore_);
			}
			mmOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(coreWorkspace + matmulWorkspacePerCore_),
				cWorkspacePerCore_ / sizeof(int32_t));
			aCompactGm_.SetGlobalBuffer(
				reinterpret_cast<__gm__ int8_t*>(coreWorkspace + matmulWorkspacePerCore_ + cWorkspacePerCore_),
				static_cast<uint64_t>(A_COMPACT_K_STEP) * aCompactStride_);
		}

		ubNAligned_ = AlignUp(baseN_, BF16_BLOCK_ELEMS);
		if (pipe_ != nullptr && blockIdx_ < usedCoreNum_ && ubNAligned_ > 0) {
			const bool singleColumnVector = !TRANS_X1 && !TRANS_X2 && n_ == 1U && k_ > MATMUL_K_LIMIT;
			const bool largeKTransBVector = NeedLargeKTransBVector();
			const bool largeMVector = TRANS_X1 && m_ > MATMUL_M_LIMIT && k_ <= LARGE_M_VECTOR_K_LIMIT &&
				n_ <= LARGE_M_VECTOR_N_LIMIT;
			const bool directOriginalStride = NeedDirectOriginalStrideAic();
			const uint32_t vectorKTile = singleColumnVector ? SINGLE_COLUMN_VECTOR_K_TILE :
				(largeKTransBVector ? LARGE_K_TRANS_B_VECTOR_K_TILE : 0U);
			const uint32_t compactCopyRows = VECTOR_LARGE_M ? 1U : A_COMPACT_COPY_ROWS;
			const uint32_t directElems = directOriginalStride ? DIRECT_AIC_ROW_STEP * ubNAligned_ : 0U;
			const uint32_t srcElems = Max(Max(Max(ubNAligned_, AlignUp(baseM_, FP32_BLOCK_ELEMS)), vectorKTile),
				directElems);
			const uint32_t int8Elems = Max(Max(compactCopyRows * AlignUp(baseM_, GM_BLOCK_BYTES),
				AlignUp(baseN_, GM_BLOCK_BYTES)), AlignUp(vectorKTile, GM_BLOCK_BYTES));
			pipe_->InitBuffer(vecQueA_, BUFFER_NUM,
				int8Elems * sizeof(int8_t));
			const bool largeMTransBCache = TRANS_X2 && largeMVector &&
				n_ * k_ <= LARGE_M_TRANS_B_CACHE_ELEMS;
			const uint32_t srcBytes = Max(srcElems * static_cast<uint32_t>(sizeof(int32_t)),
				largeMTransBCache ? LARGE_M_TRANS_B_CACHE_ELEMS * static_cast<uint32_t>(sizeof(int8_t)) : 0U);
			if constexpr (AIV_ONLY_SINGLE_COLUMN) {
				pipe_->InitBuffer(vecQueSingleColumnA_, 2,
					AlignUp(vectorKTile, GM_BLOCK_BYTES) * static_cast<uint32_t>(sizeof(int8_t)));
			} else {
				pipe_->InitBuffer(vecQueSrc_, BUFFER_NUM, srcBytes);
			}
			uint32_t scaleElems = ubNAligned_;
			if constexpr (AIV_ONLY_SINGLE_COLUMN) {
				scaleElems = Max(scaleElems, AlignUp(singleCoreM_, FP32_BLOCK_ELEMS));
			}
			pipe_->InitBuffer(vecQueScale_, BUFFER_NUM, scaleElems * sizeof(float));
			uint32_t outElems = (VECTOR_LARGE_M || largeMVector) ?
				Max(ubNAligned_, AlignUp(baseM_, BF16_BLOCK_ELEMS)) : ubNAligned_;
			if (largeMVector && n_ >= 64U) {
				outElems = Max(outElems, LARGE_M_BLOCK16_OUT_ELEMS);
			}
			if (directOriginalStride) {
				outElems = Max(outElems, directElems);
			}
			if constexpr (AIV_ONLY_SINGLE_COLUMN) {
				outElems = Max(outElems, AlignUp(singleCoreM_, BF16_BLOCK_ELEMS));
			}
			pipe_->InitBuffer(vecQueOut_, BUFFER_NUM, outElems * sizeof(bfloat16_t));
			pipe_->InitBuffer(vecFp32Tmp_, srcElems * sizeof(float));
			pipe_->InitBuffer(vecHalfTmp_, Max(Max(AlignUp(baseM_, BF16_BLOCK_ELEMS), ubNAligned_), vectorKTile) *
				sizeof(half));
			if (!TRANS_X2 && n_ > MATMUL_N_LIMIT && k_ <= LARGE_N_VECTOR_K_LIMIT) {
				pipe_->InitBuffer(vecLargeNB_, ubNAligned_ * sizeof(float));
			}
			if constexpr (TRANS_X1) {
				pipe_->InitBuffer(vecTokenScale_, AlignUp(baseM_, FP32_BLOCK_ELEMS) * sizeof(float));
			} else {
				if (directOriginalStride) {
					pipe_->InitBuffer(vecTokenScale_, AlignUp(baseM_, FP32_BLOCK_ELEMS) * sizeof(float));
				}
			}
			const uint32_t accumRows = AIV_ONLY_SINGLE_COLUMN ?
				AlignUp(singleCoreM_, FP32_BLOCK_ELEMS) :
				AlignUp(baseM_, FP32_BLOCK_ELEMS);
			uint64_t accumElems = directOriginalStride ? FP32_BLOCK_ELEMS :
				static_cast<uint64_t>(accumRows) * ubNAligned_;
			if (vectorKTile > 0U) {
				const uint32_t vectorScratchTiles =
					singleColumnVector && AIV_ONLY_SINGLE_COLUMN ? 2U : 3U;
				accumElems += static_cast<uint64_t>(vectorKTile) * vectorScratchTiles + FP32_BLOCK_ELEMS;
			}
			if (largeMVector) {
				const uint32_t largeMExtraVecs = n_ >= 64U ? 3U : 1U;
				accumElems += static_cast<uint64_t>(AlignUp(baseM_, FP32_BLOCK_ELEMS)) * largeMExtraVecs;
			}
			pipe_->InitBuffer(vecAccum_, accumElems * sizeof(float));
		}
	}

	__aicore__ inline void Process()
	{
		if (blockIdx_ >= usedCoreNum_ || (!AIV_ONLY_SINGLE_COLUMN && GetSubBlockIdx() > 0) ||
			m_ == 0 || n_ == 0 || k_ == 0 ||
			singleCoreM_ == 0 || singleCoreN_ == 0 || baseM_ == 0 || baseN_ == 0 || scaleLen_ == 0) {
			return;
		}
		if constexpr (VECTOR_LARGE_M) {
			if (!vectorLargeM_) {
				return;
			}
		}

		const uint32_t mBlocks = CeilDiv(m_, singleCoreM_);
		const uint32_t nBlocks = CeilDiv(n_, singleCoreN_);
		const uint64_t totalBlocks = static_cast<uint64_t>(mBlocks) * nBlocks;
		if (mBlocks == 0 || nBlocks == 0 || static_cast<uint64_t>(blockIdx_) >= totalBlocks) {
			return;
		}

		for (uint64_t taskIdx = blockIdx_; taskIdx < totalBlocks; taskIdx += usedCoreNum_) {
			ProcessBlock(taskIdx, mBlocks);
		}
	}

private:
	__aicore__ inline void ProcessBlock(uint64_t taskIdx, uint32_t mBlocks)
	{
		const uint32_t mBlockIdx = static_cast<uint32_t>(taskIdx % mBlocks);
		const uint32_t nBlockIdx = static_cast<uint32_t>(taskIdx / mBlocks);
		const uint32_t mOffset = mBlockIdx * singleCoreM_;
		const uint32_t nOffset = nBlockIdx * singleCoreN_;
		const uint32_t singleM = Min(singleCoreM_, m_ - mOffset);
		const uint32_t singleN = Min(singleCoreN_, n_ - nOffset);

		const bool compactK = NeedCompactK();
		const uint32_t tileM = NeedSplitKOriginalAStride() ? singleCoreM_ :
			(compactK && !TRANS_X1 ? 1U : baseM_);
		const uint32_t tileN = NeedSplitKOriginalBStride() ? singleCoreN_ :
			(compactK && TRANS_X2 ? 1U : baseN_);
		const uint32_t mTileNum = CeilDiv(singleM, tileM);
		const uint32_t nTileNum = CeilDiv(singleN, tileN);
		if (isMOuter_) {
			for (uint32_t mTile = 0; mTile < mTileNum; ++mTile) {
				const uint32_t curM = Min(tileM, singleM - mTile * tileM);
				for (uint32_t nTile = 0; nTile < nTileNum; ++nTile) {
					const uint32_t curN = Min(tileN, singleN - nTile * tileN);
					ProcessBaseTile(mOffset + mTile * tileM, nOffset + nTile * tileN, curM, curN);
				}
			}
		} else {
			for (uint32_t nTile = 0; nTile < nTileNum; ++nTile) {
				const uint32_t curN = Min(tileN, singleN - nTile * tileN);
				for (uint32_t mTile = 0; mTile < mTileNum; ++mTile) {
					const uint32_t curM = Min(tileM, singleM - mTile * tileM);
					ProcessBaseTile(mOffset + mTile * tileM, nOffset + nTile * tileN, curM, curN);
				}
			}
		}
	}

	__aicore__ inline uint32_t CeilDiv(uint32_t value, uint32_t factor) const
	{
		return (value + factor - 1U) / factor;
	}

	__aicore__ inline uint32_t Min(uint32_t lhs, uint32_t rhs) const
	{
		return lhs < rhs ? lhs : rhs;
	}

	__aicore__ inline uint32_t Max(uint32_t lhs, uint32_t rhs) const
	{
		return lhs > rhs ? lhs : rhs;
	}

	__aicore__ inline uint64_t Max64(uint64_t lhs, uint64_t rhs) const
	{
		return lhs > rhs ? lhs : rhs;
	}

	__aicore__ inline uint32_t AlignUp(uint32_t value, uint32_t align) const
	{
		return (value + align - 1U) / align * align;
	}

	__aicore__ inline uint64_t AlignUp64(uint64_t value, uint64_t align) const
	{
		return (value + align - 1U) / align * align;
	}

	__aicore__ inline bool NeedCompactK() const
	{
		return k_ > MATMUL_K_LIMIT;
	}

	__aicore__ inline bool NeedCompactN() const
	{
		return n_ > MATMUL_N_LIMIT;
	}

	__aicore__ inline bool NeedCompactNUnitK() const
	{
		return !TRANS_X2 && n_ > MATMUL_N_LIMIT;
	}

	__aicore__ inline bool NeedCompactM() const
	{
		return TRANS_X1 && m_ > MATMUL_M_LIMIT;
	}

	__aicore__ inline bool NeedSplitKOriginalAStride() const
	{
		return !TRANS_X1 && NeedCompactK() && singleCoreM_ > 1U;
	}

	__aicore__ inline bool NeedSplitKOriginalBStride() const
	{
		return TRANS_X2 && NeedCompactK() && singleCoreN_ > 1U;
	}

	__aicore__ inline bool NeedDirectOriginalStrideAic() const
	{
		const bool storageStrideExceedsApiLimit = NeedCompactM() || NeedCompactN();
		return storageStrideExceedsApiLimit && !NeedCompactK() && k_ <= DIRECT_AIC_K_LIMIT;
	}

	__aicore__ inline uint32_t SelectKStep(bool compactNUnitK, bool compactA, bool compactK) const
	{
		if (compactNUnitK) {
			return 1U;
		}
		if (compactA) {
			return A_COMPACT_K_STEP;
		}
		if (compactK) {
			return K_CHUNK_LIMIT;
		}
		return k_;
	}

	__aicore__ inline uint64_t GetAOffset(uint32_t mOffset, uint32_t kOffset) const
	{
		return TRANS_X1 ? static_cast<uint64_t>(kOffset) * m_ + mOffset : static_cast<uint64_t>(mOffset) * k_ + kOffset;
	}

	__aicore__ inline uint64_t GetBOffset(uint32_t nOffset, uint32_t kOffset) const
	{
		return TRANS_X2 ? static_cast<uint64_t>(nOffset) * k_ + kOffset : static_cast<uint64_t>(kOffset) * n_ + nOffset;
	}

	__aicore__ inline void ProcessBaseTile(
		uint32_t globalMOffset,
		uint32_t globalNOffset,
		uint32_t curM,
		uint32_t curN)
	{
		if constexpr (AIV_ONLY_SINGLE_COLUMN) {
			if (!NeedSingleColumnVector()) {
				return;
			}
		}
		const bool compactK = NeedCompactK();
		const bool compactN = NeedCompactN();
		if (NeedDirectOriginalStrideAic()) {
			ProcessDirectOriginalStrideAicTile(globalMOffset, globalNOffset, curM, curN);
			return;
		}
		LocalTensor<float> accumLocal = vecAccum_.Get<float>();
		Duplicate(accumLocal, 0.0f, curM * ubNAligned_);
		PipeBarrier<PIPE_V>();

		const bool compactNUnitK = NeedCompactNUnitK();
		const bool compactM = NeedCompactM();
		const bool compactA = compactM && !compactNUnitK;
		if (NeedLargeMIntVector()) {
			ProcessLargeMIntVectorTile(globalMOffset, globalNOffset, curM, curN);
			return;
		}
		if (NeedLargeMVector()) {
			ProcessLargeMVectorTile(accumLocal, globalMOffset, globalNOffset, curM, curN);
			return;
		}
		if (NeedLargeNVector()) {
			ProcessLargeNVectorTile(accumLocal, globalMOffset, globalNOffset, curM, curN);
			return;
		}
		if (NeedSingleColumnVector()) {
			ProcessSingleColumnVectorTile(accumLocal, globalMOffset, globalNOffset, curM, curN);
			return;
		}
		if (NeedLargeKTransBVector()) {
			ProcessLargeKTransBVectorTile(accumLocal, globalMOffset, globalNOffset, curM, curN);
			return;
		}
		const uint32_t kStep = SelectKStep(compactNUnitK, compactA, compactK);
		for (uint32_t kOffset = 0; kOffset < k_; kOffset += kStep) {
			const uint32_t curK = Min(kStep, k_ - kOffset);
			if (compactA) {
				CopyCompactA(globalMOffset, kOffset, curM, curK);
			}
			const uint32_t orgM = (compactA || compactM) ? (compactA ? aCompactStride_ : curM) : m_;
			const uint32_t orgN = compactN ? curN : n_;
			const uint32_t orgKa = NeedSplitKOriginalAStride() ? k_ : (compactK || compactM ? curK : k_);
			const uint32_t orgKb = NeedSplitKOriginalBStride() ? k_ :
				(compactK || compactNUnitK || (compactM && !TRANS_X2) ? curK : k_);
			const uint32_t orgKc = compactN ? curN : n_;
			mm.SetOrgShape(orgM, orgN, orgKa, orgKb, orgKc);
			mm.SetTail(curM, curN, curK);
			if (compactA) {
				mm.SetTensorA(aCompactGm_, TRANS_X1);
			} else {
				mm.SetTensorA(x1Gm_[GetAOffset(globalMOffset, kOffset)], TRANS_X1);
			}
			mm.SetTensorB(x2Gm_[GetBOffset(globalNOffset, kOffset)], TRANS_X2);
			if (compactA) {
				mm.SetSingleShape(curM, curN, curK);
				mm.Iterate();
				mm.GetTensorC(mmOutGm_[0], 0, true);
				mm.End();
				AccumulatePartial(mmOutGm_, accumLocal, curM, curN);
			} else {
				mm.template Iterate<false>();
				auto mmOutGm = mm.GetTensorC();
				AccumulatePartial(mmOutGm, accumLocal, curM, curN);
				mm.End();
			}
		}

		ScaleAccumAndStore(accumLocal, globalMOffset, globalNOffset, curM, curN);
	}

	__aicore__ inline void ProcessDirectOriginalStrideAicTile(
		uint32_t globalMOffset,
		uint32_t globalNOffset,
		uint32_t curM,
		uint32_t curN)
	{
		mm.SetOrgShape(m_, n_, k_, k_, n_);
		mm.SetTail(curM, curN, k_);
		mm.SetTensorA(x1Gm_[GetAOffset(globalMOffset, 0U)], TRANS_X1);
		mm.SetTensorB(x2Gm_[GetBOffset(globalNOffset, 0U)], TRANS_X2);
		mm.template Iterate<false>();
		auto mmOutGm = mm.GetTensorC();
		ScaleMatmulOutAndStore(mmOutGm, globalMOffset, globalNOffset, curM, curN);
		mm.End();
	}

	__aicore__ inline void CopyCompactA(uint32_t globalMOffset, uint32_t kOffset, uint32_t curM, uint32_t curK)
	{
		for (uint32_t row = 0; row < curK; row += A_COMPACT_COPY_ROWS) {
			const uint32_t copyRows = Min(A_COMPACT_COPY_ROWS, curK - row);
			LocalTensor<int8_t> aLocal = vecQueA_.AllocTensor<int8_t>();
			DataCopyExtParams copyInParams{
				static_cast<uint16_t>(copyRows),
				static_cast<uint32_t>(curM * sizeof(int8_t)),
				static_cast<uint32_t>((m_ - curM) * sizeof(int8_t)),
				static_cast<uint32_t>((aCompactStride_ - curM) * sizeof(int8_t)),
				0};
			DataCopyPadExtParams<int8_t> padParams{false, 0, 0, 0};
			DataCopyPad(aLocal, x1Gm_[static_cast<uint64_t>(kOffset + row) * m_ + globalMOffset], copyInParams,
				padParams);
			vecQueA_.EnQue<int8_t>(aLocal);

			aLocal = vecQueA_.DeQue<int8_t>();
			DataCopyExtParams copyOutParams{
				static_cast<uint16_t>(copyRows),
				static_cast<uint32_t>(curM * sizeof(int8_t)),
				static_cast<uint32_t>((aCompactStride_ - curM) * sizeof(int8_t)),
				static_cast<uint32_t>((aCompactStride_ - curM) * sizeof(int8_t)),
				0};
			DataCopyPad(aCompactGm_[static_cast<uint64_t>(row) * aCompactStride_], aLocal, copyOutParams);
			SetFlag<HardEvent::MTE3_MTE1>(static_cast<event_t>(0));
			WaitFlag<HardEvent::MTE3_MTE1>(static_cast<event_t>(0));
			vecQueA_.FreeTensor<int8_t>(aLocal);
		}
	}

	__aicore__ inline void AccumulatePartial(
		GlobalTensor<int32_t>& mmOutGm,
		LocalTensor<float>& accumLocal,
		uint32_t curM,
		uint32_t curN)
	{
		for (uint32_t row = 0; row < curM; ++row) {
			LocalTensor<int32_t> srcLocal = vecQueSrc_.AllocTensor<int32_t>();
			DataCopyExtParams copyInParams{1, static_cast<uint32_t>(curN * sizeof(int32_t)), 0, 0, 0};
			DataCopyPadExtParams<int32_t> padParams{false, 0, 0, 0};
			DataCopyPad(srcLocal, mmOutGm[static_cast<uint64_t>(row) * curN], copyInParams, padParams);
			vecQueSrc_.EnQue<int32_t>(srcLocal);

			srcLocal = vecQueSrc_.DeQue<int32_t>();
			LocalTensor<float> fp32Local = vecFp32Tmp_.Get<float>();
			Cast(fp32Local, srcLocal, RoundMode::CAST_RINT, curN);
			PipeBarrier<PIPE_V>();
			Add(accumLocal[row * ubNAligned_], accumLocal[row * ubNAligned_], fp32Local, curN);
			PipeBarrier<PIPE_V>();
			vecQueSrc_.FreeTensor<int32_t>(srcLocal);
		}
	}

	__aicore__ inline void ScaleMatmulOutAndStore(
		GlobalTensor<int32_t>& mmOutGm,
		uint32_t globalMOffset,
		uint32_t globalNOffset,
		uint32_t curM,
		uint32_t curN)
	{
		LocalTensor<float> tokenScaleLocal = vecTokenScale_.Get<float>();
		DataCopyExtParams tokenCopyParams{1, static_cast<uint32_t>(curM * sizeof(float)), 0, 0, 0};
		DataCopyPadExtParams<float> tokenPadParams{false, 0, 0, 0.0f};
		DataCopyPad(tokenScaleLocal, pertokenScaleGm_[globalMOffset], tokenCopyParams, tokenPadParams);
		SetFlag<HardEvent::MTE2_S>(static_cast<event_t>(0));
		WaitFlag<HardEvent::MTE2_S>(static_cast<event_t>(0));

		LocalTensor<float> scaleLocal;
		if (scaleLen_ != 1U) {
			scaleLocal = vecQueScale_.AllocTensor<float>();
			DataCopyExtParams scaleCopyParams{1, static_cast<uint32_t>(curN * sizeof(float)), 0, 0, 0};
			DataCopyPadExtParams<float> scalePadParams{false, 0, 0, 0.0f};
			DataCopyPad(scaleLocal, scaleGm_[globalNOffset], scaleCopyParams, scalePadParams);
			vecQueScale_.EnQue<float>(scaleLocal);
			scaleLocal = vecQueScale_.DeQue<float>();
		}

		const float scaleScalar = scaleLen_ == 1U ? scaleGm_.GetValue(0) : 1.0f;
		LocalTensor<float> fp32Local = vecFp32Tmp_.Get<float>();
		const uint32_t inputRowStride = AlignUp(curN, FP32_BLOCK_ELEMS);
		const uint32_t outputRowStride = AlignUp(curN, BF16_BLOCK_ELEMS);
		for (uint32_t rowBlock = 0; rowBlock < curM; rowBlock += DIRECT_AIC_ROW_STEP) {
			const uint32_t rowsThis = Min(DIRECT_AIC_ROW_STEP, curM - rowBlock);
			LocalTensor<int32_t> srcLocal = vecQueSrc_.AllocTensor<int32_t>();
			DataCopyExtParams copyInParams{
				static_cast<uint16_t>(rowsThis),
				static_cast<uint32_t>(curN * sizeof(int32_t)),
				0,
				0,
				0};
			DataCopyPadExtParams<int32_t> padParams{false, 0, 0, 0};
			DataCopyPad(srcLocal, mmOutGm[static_cast<uint64_t>(rowBlock) * curN], copyInParams, padParams);
			vecQueSrc_.EnQue<int32_t>(srcLocal);

			srcLocal = vecQueSrc_.DeQue<int32_t>();
			Cast(fp32Local, srcLocal, RoundMode::CAST_RINT, rowsThis * inputRowStride);
			PipeBarrier<PIPE_V>();

			for (uint32_t rowInner = 0; rowInner < rowsThis; ++rowInner) {
				float tokenScale = 1.0f;
				const uint32_t row = rowBlock + rowInner;
				tokenScale = tokenScaleLocal.GetValue(row);
				if (scaleLen_ == 1U) {
					Muls(fp32Local[rowInner * inputRowStride], fp32Local[rowInner * inputRowStride],
						scaleScalar * tokenScale, curN);
				} else {
					Mul(fp32Local[rowInner * inputRowStride], fp32Local[rowInner * inputRowStride], scaleLocal, curN);
					PipeBarrier<PIPE_V>();
					Muls(fp32Local[rowInner * inputRowStride], fp32Local[rowInner * inputRowStride], tokenScale, curN);
				}
				PipeBarrier<PIPE_V>();
			}

			LocalTensor<bfloat16_t> outLocal = vecQueOut_.AllocTensor<bfloat16_t>();
			if (curN == outputRowStride) {
				Cast(outLocal, fp32Local, RoundMode::CAST_RINT, rowsThis * curN);
			} else {
				// Multi-row DMA advances through 32-byte-aligned UB rows.
				for (uint32_t rowInner = 0U; rowInner < rowsThis; ++rowInner) {
					Cast(outLocal[rowInner * outputRowStride], fp32Local[rowInner * inputRowStride],
						RoundMode::CAST_RINT, curN);
				}
			}
			PipeBarrier<PIPE_V>();
			vecQueOut_.EnQue<bfloat16_t>(outLocal);

			outLocal = vecQueOut_.DeQue<bfloat16_t>();
			DataCopyExtParams copyOutParams{
				static_cast<uint16_t>(rowsThis),
				static_cast<uint32_t>(curN * sizeof(bfloat16_t)),
				0,
				static_cast<uint32_t>((n_ - curN) * sizeof(bfloat16_t)),
				0};
			DataCopyPad(outGm_[static_cast<uint64_t>(globalMOffset + rowBlock) * n_ + globalNOffset],
				outLocal, copyOutParams);
			vecQueOut_.FreeTensor<bfloat16_t>(outLocal);
			vecQueSrc_.FreeTensor<int32_t>(srcLocal);
		}

		if (scaleLen_ != 1U) {
			vecQueScale_.FreeTensor<float>(scaleLocal);
		}
	}

	__aicore__ inline void ProcessLargeMIntVectorTile(
		uint32_t globalMOffset,
		uint32_t globalNOffset,
		uint32_t curM,
		uint32_t curN)
	{
		LocalTensor<int32_t> accumLocal = vecAccum_.Get<int32_t>();
		LocalTensor<float> tokenScaleLocal = vecTokenScale_.Get<float>();
		DataCopyExtParams tokenCopyParams{1, static_cast<uint32_t>(curM * sizeof(float)), 0, 0, 0};
		DataCopyPadExtParams<float> tokenPadParams{false, 0, 0, 0.0f};
		DataCopyPad(tokenScaleLocal, pertokenScaleGm_[globalMOffset], tokenCopyParams, tokenPadParams);

		const uint32_t colStride = curM;
		for (uint32_t col = 0; col < curN; ++col) {
			Duplicate(accumLocal[col * colStride], static_cast<int32_t>(0), curM);
		}
		PipeBarrier<PIPE_V>();

		LocalTensor<int32_t> aInt32Local = vecFp32Tmp_.Get<int32_t>();
		LocalTensor<half> aHalfLocal = vecHalfTmp_.Get<half>();
		const uint32_t tmpStride = AlignUp(baseM_, FP32_BLOCK_ELEMS);
		LocalTensor<int32_t> tmpLocal = accumLocal[curN * colStride];
		LocalTensor<int32_t> tmp2Local = tmpLocal;
		LocalTensor<int32_t> tmp3Local = tmpLocal[tmpStride];
		LocalTensor<int32_t> genericTmpLocal = tmpLocal[2U * tmpStride];

		for (uint32_t kk = 0; kk < k_; ++kk) {
			LocalTensor<int8_t> aLocal = vecQueA_.AllocTensor<int8_t>();
			DataCopyExtParams aCopyParams{1, static_cast<uint32_t>(curM * sizeof(int8_t)), 0, 0, 0};
			DataCopyPadExtParams<int8_t> aPadParams{false, 0, 0, 0};
			DataCopyPad(aLocal, x1Gm_[static_cast<uint64_t>(kk) * m_ + globalMOffset], aCopyParams, aPadParams);
			vecQueA_.EnQue<int8_t>(aLocal);

			aLocal = vecQueA_.DeQue<int8_t>();
			Cast(aHalfLocal, aLocal, RoundMode::CAST_NONE, curM);
			PipeBarrier<PIPE_V>();
			Cast(aInt32Local, aHalfLocal, RoundMode::CAST_RINT, curM);
			PipeBarrier<PIPE_V>();
			Add(tmp2Local, aInt32Local, aInt32Local, curM);
			PipeBarrier<PIPE_V>();
			Add(tmp3Local, tmp2Local, aInt32Local, curM);
			PipeBarrier<PIPE_V>();

			LocalTensor<int8_t> bLocal = vecQueSrc_.AllocTensor<int8_t>();
			DataCopyExtParams bCopyParams{1, static_cast<uint32_t>(curN * sizeof(int8_t)), 0, 0, 0};
			DataCopyPadExtParams<int8_t> bPadParams{false, 0, 0, 0};
			DataCopyPad(bLocal, x2Gm_[static_cast<uint64_t>(kk) * n_ + globalNOffset], bCopyParams, bPadParams);
			vecQueSrc_.EnQue<int8_t>(bLocal);
			bLocal = vecQueSrc_.DeQue<int8_t>();

			for (uint32_t col = 0; col < curN; ++col) {
				const int8_t bValue = bLocal.GetValue(col);
				if (bValue == 0) {
					continue;
				}
				if (bValue == 1) {
					Add(accumLocal[col * colStride], accumLocal[col * colStride], aInt32Local, curM);
					continue;
				}
				if (bValue == -1) {
					Sub(accumLocal[col * colStride], accumLocal[col * colStride], aInt32Local, curM);
					continue;
				}
				if (bValue == 2) {
					Add(accumLocal[col * colStride], accumLocal[col * colStride], tmp2Local, curM);
					continue;
				}
				if (bValue == -2) {
					Sub(accumLocal[col * colStride], accumLocal[col * colStride], tmp2Local, curM);
					continue;
				}
				if (bValue == 3) {
					Add(accumLocal[col * colStride], accumLocal[col * colStride], tmp3Local, curM);
					continue;
				}
				if (bValue == -3) {
					Sub(accumLocal[col * colStride], accumLocal[col * colStride], tmp3Local, curM);
					continue;
				}
				Muls(genericTmpLocal, aInt32Local, static_cast<int32_t>(bValue), curM);
				PipeBarrier<PIPE_V>();
				Add(accumLocal[col * colStride], accumLocal[col * colStride], genericTmpLocal, curM);
			}
			PipeBarrier<PIPE_V>();
			vecQueSrc_.FreeTensor<int8_t>(bLocal);
			vecQueA_.FreeTensor<int8_t>(aLocal);
		}

		StoreLargeMIntAccumBlock16(tokenScaleLocal, accumLocal, globalMOffset, globalNOffset, curM, curN, colStride);
	}

	__aicore__ inline void ProcessLargeMVectorTile(
		LocalTensor<float>& accumLocal,
		uint32_t globalMOffset,
		uint32_t globalNOffset,
		uint32_t curM,
		uint32_t curN)
	{
		LocalTensor<float> tokenScaleLocal = vecTokenScale_.Get<float>();
		DataCopyExtParams tokenCopyParams{1, static_cast<uint32_t>(curM * sizeof(float)), 0, 0, 0};
		DataCopyPadExtParams<float> tokenPadParams{false, 0, 0, 0.0f};
		DataCopyPad(tokenScaleLocal, pertokenScaleGm_[globalMOffset], tokenCopyParams, tokenPadParams);

		const uint32_t colStride = curM;
		for (uint32_t col = 0; col < curN; ++col) {
			Duplicate(accumLocal[col * colStride], 0.0f, curM);
		}
		PipeBarrier<PIPE_V>();

		LocalTensor<float> aFp32Local = vecFp32Tmp_.Get<float>();
		LocalTensor<half> aHalfLocal = vecHalfTmp_.Get<half>();
		const uint32_t tmpStride = AlignUp(baseM_, FP32_BLOCK_ELEMS);
		LocalTensor<float> tmpLocal = accumLocal[curN * colStride];
		LocalTensor<float> tmp2Local = tmpLocal;
		LocalTensor<float> tmp3Local = tmpLocal[tmpStride];
		LocalTensor<float> genericTmpLocal = tmpLocal[2U * tmpStride];
		LocalTensor<int8_t> transBLocal;
		bool cacheTransB = false;
		if constexpr (TRANS_X2) {
			cacheTransB = curN * k_ <= LARGE_M_TRANS_B_CACHE_ELEMS;
			if (cacheTransB) {
				transBLocal = vecQueSrc_.AllocTensor<int8_t>();
				DataCopyExtParams bCopyParams{1, static_cast<uint32_t>(curN * k_ * sizeof(int8_t)), 0, 0, 0};
				DataCopyPadExtParams<int8_t> bPadParams{false, 0, 0, 0};
				DataCopyPad(transBLocal, x2Gm_[static_cast<uint64_t>(globalNOffset) * k_], bCopyParams, bPadParams);
				vecQueSrc_.EnQue<int8_t>(transBLocal);
				transBLocal = vecQueSrc_.DeQue<int8_t>();
			}
		}
		for (uint32_t kk = 0; kk < k_; ++kk) {
			LocalTensor<int8_t> aLocal = vecQueA_.AllocTensor<int8_t>();
			DataCopyExtParams aCopyParams{1, static_cast<uint32_t>(curM * sizeof(int8_t)), 0, 0, 0};
			DataCopyPadExtParams<int8_t> aPadParams{false, 0, 0, 0};
			DataCopyPad(aLocal, x1Gm_[static_cast<uint64_t>(kk) * m_ + globalMOffset], aCopyParams, aPadParams);
			vecQueA_.EnQue<int8_t>(aLocal);

			aLocal = vecQueA_.DeQue<int8_t>();
			Cast(aHalfLocal, aLocal, RoundMode::CAST_NONE, curM);
			PipeBarrier<PIPE_V>();
			Cast(aFp32Local, aHalfLocal, RoundMode::CAST_NONE, curM);
			PipeBarrier<PIPE_V>();
			const bool reuseSmallB = curN >= 64U;
			if (reuseSmallB) {
				Add(tmp2Local, aFp32Local, aFp32Local, curM);
				PipeBarrier<PIPE_V>();
				Add(tmp3Local, tmp2Local, aFp32Local, curM);
				PipeBarrier<PIPE_V>();
			}
			LocalTensor<int8_t> bLocal;
			bool cacheBRow = false;
			if constexpr (!TRANS_X2) {
				cacheBRow = curN > 64U;
				if (cacheBRow) {
					bLocal = vecQueSrc_.AllocTensor<int8_t>();
					DataCopyExtParams bCopyParams{1, static_cast<uint32_t>(curN * sizeof(int8_t)), 0, 0, 0};
					DataCopyPadExtParams<int8_t> bPadParams{false, 0, 0, 0};
					DataCopyPad(bLocal, x2Gm_[static_cast<uint64_t>(kk) * n_ + globalNOffset], bCopyParams,
						bPadParams);
					vecQueSrc_.EnQue<int8_t>(bLocal);
					bLocal = vecQueSrc_.DeQue<int8_t>();
				}
			}
			for (uint32_t col = 0; col < curN; ++col) {
				int8_t bValue = 0;
				if constexpr (TRANS_X2) {
					bValue = cacheTransB ?
						transBLocal.GetValue(col * k_ + kk) :
						x2Gm_.GetValue(static_cast<uint64_t>(globalNOffset + col) * k_ + kk);
				} else {
					bValue = cacheBRow ?
						bLocal.GetValue(col) :
						x2Gm_.GetValue(static_cast<uint64_t>(kk) * n_ + globalNOffset + col);
				}
				if (reuseSmallB) {
					if (bValue == 0) {
						continue;
					}
					if (bValue == 1) {
						Add(accumLocal[col * colStride], accumLocal[col * colStride], aFp32Local, curM);
						continue;
					}
					if (bValue == -1) {
						Sub(accumLocal[col * colStride], accumLocal[col * colStride], aFp32Local, curM);
						continue;
					}
					if (bValue == 2) {
						Add(accumLocal[col * colStride], accumLocal[col * colStride], tmp2Local, curM);
						continue;
					}
					if (bValue == -2) {
						Sub(accumLocal[col * colStride], accumLocal[col * colStride], tmp2Local, curM);
						continue;
					}
					if (bValue == 3) {
						Add(accumLocal[col * colStride], accumLocal[col * colStride], tmp3Local, curM);
						continue;
					}
					if (bValue == -3) {
						Sub(accumLocal[col * colStride], accumLocal[col * colStride], tmp3Local, curM);
						continue;
					}
				}
				LocalTensor<float> mulTmpLocal = reuseSmallB ? genericTmpLocal : tmpLocal;
				Muls(mulTmpLocal, aFp32Local, static_cast<float>(bValue), curM);
				PipeBarrier<PIPE_V>();
				Add(accumLocal[col * colStride], accumLocal[col * colStride], mulTmpLocal, curM);
			}
			PipeBarrier<PIPE_V>();
			if constexpr (!TRANS_X2) {
				if (cacheBRow) {
					vecQueSrc_.FreeTensor<int8_t>(bLocal);
				}
			}
			vecQueA_.FreeTensor<int8_t>(aLocal);
		}
		if constexpr (TRANS_X2) {
			if (cacheTransB) {
				vecQueSrc_.FreeTensor<int8_t>(transBLocal);
			}
		}

		if (curN >= 16U && curN <= 64U && (curN % 16U) == 0U && (curM % 16U) == 0U) {
			StoreLargeMAccumBlock16Small(tokenScaleLocal, accumLocal, tmpLocal, globalMOffset, globalNOffset, curM, curN,
				colStride);
		} else if (curN <= 64U) {
			StoreLargeMAccumRowMajor(tokenScaleLocal, accumLocal, globalMOffset, globalNOffset, curM, curN, colStride);
		} else if constexpr (!TRANS_X2) {
			StoreLargeMAccumBlock16(tokenScaleLocal, accumLocal, tmpLocal, globalMOffset, globalNOffset, curM, curN,
				colStride);
		} else {
			StoreLargeMAccumColumnMajor(tokenScaleLocal, accumLocal, tmpLocal, globalMOffset, globalNOffset, curM, curN,
				colStride);
		}
	}

	__aicore__ inline void StoreLargeMAccumRowMajor(
		LocalTensor<float>& tokenScaleLocal,
		LocalTensor<float>& accumLocal,
		uint32_t globalMOffset,
		uint32_t globalNOffset,
		uint32_t curM,
		uint32_t curN,
		uint32_t colStride)
	{
		LocalTensor<float> scaleLocal;
		if (scaleLen_ != 1U) {
			scaleLocal = vecQueScale_.AllocTensor<float>();
			DataCopyExtParams scaleCopyParams{1, static_cast<uint32_t>(curN * sizeof(float)), 0, 0, 0};
			DataCopyPadExtParams<float> scalePadParams{false, 0, 0, 0.0f};
			DataCopyPad(scaleLocal, scaleGm_[globalNOffset], scaleCopyParams, scalePadParams);
			vecQueScale_.EnQue<float>(scaleLocal);
			scaleLocal = vecQueScale_.DeQue<float>();
		}

		const float scaleScalar = scaleLen_ == 1U ? scaleGm_.GetValue(0) : 1.0f;
		LocalTensor<float> rowFp32Local = vecFp32Tmp_.Get<float>();
		for (uint32_t row = 0; row < curM; ++row) {
			const float tokenScale = tokenScaleLocal.GetValue(row);
			for (uint32_t col = 0; col < curN; ++col) {
				const float scaleValue = scaleLen_ == 1U ? scaleScalar : scaleLocal.GetValue(col);
				rowFp32Local.SetValue(col,
					accumLocal.GetValue(static_cast<uint64_t>(col) * colStride + row) * tokenScale * scaleValue);
			}
			SetFlag<HardEvent::S_V>(static_cast<event_t>(0));
			WaitFlag<HardEvent::S_V>(static_cast<event_t>(0));

			LocalTensor<bfloat16_t> outLocal = vecQueOut_.AllocTensor<bfloat16_t>();
			Cast(outLocal, rowFp32Local, RoundMode::CAST_RINT, curN);
			PipeBarrier<PIPE_V>();
			vecQueOut_.EnQue<bfloat16_t>(outLocal);

			outLocal = vecQueOut_.DeQue<bfloat16_t>();
			DataCopyExtParams copyOutParams{1, static_cast<uint32_t>(curN * sizeof(bfloat16_t)), 0, 0, 0};
			DataCopyPad(outGm_[static_cast<uint64_t>(globalMOffset + row) * n_ + globalNOffset],
				outLocal, copyOutParams);
			vecQueOut_.FreeTensor<bfloat16_t>(outLocal);
		}

		if (scaleLen_ != 1U) {
			vecQueScale_.FreeTensor<float>(scaleLocal);
		}
	}

	__aicore__ inline void StoreLargeMAccumColumnMajor(
		LocalTensor<float>& tokenScaleLocal,
		LocalTensor<float>& accumLocal,
		LocalTensor<float>& tmpLocal,
		uint32_t globalMOffset,
		uint32_t globalNOffset,
		uint32_t curM,
		uint32_t curN,
		uint32_t colStride)
	{
		for (uint32_t col = 0; col < curN; ++col) {
			const float scaleValue = scaleLen_ == 1U ? scaleGm_.GetValue(0) :
				scaleGm_.GetValue(globalNOffset + col);
			LocalTensor<float> outFp32Local = tmpLocal;
			Mul(outFp32Local, accumLocal[col * colStride], tokenScaleLocal, curM);
			PipeBarrier<PIPE_V>();
			Muls(outFp32Local, outFp32Local, scaleValue, curM);
			PipeBarrier<PIPE_V>();

			LocalTensor<bfloat16_t> outLocal = vecQueOut_.AllocTensor<bfloat16_t>();
			Cast(outLocal, outFp32Local, RoundMode::CAST_RINT, curM);
			PipeBarrier<PIPE_V>();
			vecQueOut_.EnQue<bfloat16_t>(outLocal);

			outLocal = vecQueOut_.DeQue<bfloat16_t>();
			for (uint32_t row = 0; row < curM; ++row) {
				outGm_.SetValue(static_cast<uint64_t>(globalMOffset + row) * n_ + globalNOffset + col,
					outLocal.GetValue(row));
			}
			vecQueOut_.FreeTensor<bfloat16_t>(outLocal);
		}
	}

	__aicore__ inline void StoreLargeMIntAccumBlock16(
		LocalTensor<float>& tokenScaleLocal,
		LocalTensor<int32_t>& accumLocal,
		uint32_t globalMOffset,
		uint32_t globalNOffset,
		uint32_t curM,
		uint32_t curN,
		uint32_t colStride)
	{
		constexpr uint32_t block = 16U;
		constexpr uint32_t rowStep = 32U;
		if (curN != LARGE_M_VECTOR_N_LIMIT || (curM % block) != 0U) {
			return;
		}

		LocalTensor<float> scaleLocal;
		if (scaleLen_ != 1U) {
			scaleLocal = vecQueScale_.AllocTensor<float>();
			DataCopyExtParams scaleCopyParams{1, static_cast<uint32_t>(curN * sizeof(float)), 0, 0, 0};
			DataCopyPadExtParams<float> scalePadParams{false, 0, 0, 0.0f};
			DataCopyPad(scaleLocal, scaleGm_[globalNOffset], scaleCopyParams, scalePadParams);
			vecQueScale_.EnQue<float>(scaleLocal);
			scaleLocal = vecQueScale_.DeQue<float>();
		}

		const float scaleScalar = scaleLen_ == 1U ? scaleGm_.GetValue(0) : 1.0f;
		LocalTensor<float> outFp32Local = vecFp32Tmp_.Get<float>();
		LocalTensor<bfloat16_t> bf16SrcLocal = vecHalfTmp_.Get<half>().template ReinterpretCast<bfloat16_t>();
		for (uint32_t rowBlock = 0; rowBlock < curM; rowBlock += rowStep) {
			const uint32_t rowsThis = Min(rowStep, curM - rowBlock);
			for (uint32_t colBlock = 0; colBlock < curN; colBlock += block) {
				LocalTensor<bfloat16_t> outLocal = vecQueOut_.AllocTensor<bfloat16_t>();
				LocalTensor<uint16_t> transSrc = bf16SrcLocal.template ReinterpretCast<uint16_t>();
				for (uint32_t rowInner = 0; rowInner < rowsThis; rowInner += block) {
					const uint32_t rowBase = rowBlock + rowInner;
					for (uint32_t col = 0; col < block; ++col) {
						const uint32_t globalCol = colBlock + col;
						const float scaleValue = scaleLen_ == 1U ? scaleScalar : scaleLocal.GetValue(globalCol);
						Cast(outFp32Local[col * block], accumLocal[globalCol * colStride + rowBase],
							RoundMode::CAST_NONE, block);
						PipeBarrier<PIPE_V>();
						Mul(outFp32Local[col * block], outFp32Local[col * block], tokenScaleLocal[rowBase], block);
						PipeBarrier<PIPE_V>();
						Muls(outFp32Local[col * block], outFp32Local[col * block], scaleValue, block);
						PipeBarrier<PIPE_V>();
						Cast(bf16SrcLocal[col * block], outFp32Local[col * block], RoundMode::CAST_RINT, block);
						PipeBarrier<PIPE_V>();
					}
					LocalTensor<uint16_t> transDst = outLocal[rowInner * block].template ReinterpretCast<uint16_t>();
					Transpose(transDst, transSrc);
					PipeBarrier<PIPE_V>();
				}
				vecQueOut_.EnQue<bfloat16_t>(outLocal);

				outLocal = vecQueOut_.DeQue<bfloat16_t>();
				DataCopyExtParams copyOutParams{
					static_cast<uint16_t>(rowsThis),
					static_cast<uint32_t>(block * sizeof(bfloat16_t)),
					0,
					static_cast<uint32_t>((n_ - block) * sizeof(bfloat16_t)),
					0};
				DataCopyPad(outGm_[static_cast<uint64_t>(globalMOffset + rowBlock) * n_ + globalNOffset + colBlock],
					outLocal, copyOutParams);
				vecQueOut_.FreeTensor<bfloat16_t>(outLocal);
			}
		}

		if (scaleLen_ != 1U) {
			vecQueScale_.FreeTensor<float>(scaleLocal);
		}
	}

	__aicore__ inline void StoreLargeMAccumBlock16(
		LocalTensor<float>& tokenScaleLocal,
		LocalTensor<float>& accumLocal,
		LocalTensor<float>& tmpLocal,
		uint32_t globalMOffset,
		uint32_t globalNOffset,
		uint32_t curM,
		uint32_t curN,
		uint32_t colStride)
	{
		constexpr uint32_t block = 16U;
		constexpr uint32_t rowStep = 32U;
		if (curN != LARGE_M_VECTOR_N_LIMIT || (curM % block) != 0U) {
			StoreLargeMAccumColumnMajor(tokenScaleLocal, accumLocal, tmpLocal, globalMOffset, globalNOffset, curM, curN,
				colStride);
			return;
		}

		LocalTensor<float> scaleLocal;
		if (scaleLen_ != 1U) {
			scaleLocal = vecQueScale_.AllocTensor<float>();
			DataCopyExtParams scaleCopyParams{1, static_cast<uint32_t>(curN * sizeof(float)), 0, 0, 0};
			DataCopyPadExtParams<float> scalePadParams{false, 0, 0, 0.0f};
			DataCopyPad(scaleLocal, scaleGm_[globalNOffset], scaleCopyParams, scalePadParams);
			vecQueScale_.EnQue<float>(scaleLocal);
			scaleLocal = vecQueScale_.DeQue<float>();
		}

		const float scaleScalar = scaleLen_ == 1U ? scaleGm_.GetValue(0) : 1.0f;
		LocalTensor<float> outFp32Local = vecFp32Tmp_.Get<float>();
		LocalTensor<bfloat16_t> bf16SrcLocal = vecHalfTmp_.Get<half>().template ReinterpretCast<bfloat16_t>();
		for (uint32_t rowBlock = 0; rowBlock < curM; rowBlock += rowStep) {
			const uint32_t rowsThis = Min(rowStep, curM - rowBlock);
			for (uint32_t colBlock = 0; colBlock < curN; colBlock += block) {
				LocalTensor<bfloat16_t> outLocal = vecQueOut_.AllocTensor<bfloat16_t>();
				LocalTensor<uint16_t> transSrc = bf16SrcLocal.template ReinterpretCast<uint16_t>();
				for (uint32_t rowInner = 0; rowInner < rowsThis; rowInner += block) {
					const uint32_t rowBase = rowBlock + rowInner;
					for (uint32_t col = 0; col < block; ++col) {
						const uint32_t globalCol = colBlock + col;
						const float scaleValue = scaleLen_ == 1U ? scaleScalar : scaleLocal.GetValue(globalCol);
						Mul(outFp32Local[col * block], accumLocal[globalCol * colStride + rowBase],
							tokenScaleLocal[rowBase], block);
						PipeBarrier<PIPE_V>();
						Muls(outFp32Local[col * block], outFp32Local[col * block], scaleValue, block);
						PipeBarrier<PIPE_V>();
						Cast(bf16SrcLocal[col * block], outFp32Local[col * block], RoundMode::CAST_RINT, block);
						PipeBarrier<PIPE_V>();
					}
					LocalTensor<uint16_t> transDst = outLocal[rowInner * block].template ReinterpretCast<uint16_t>();
					Transpose(transDst, transSrc);
					PipeBarrier<PIPE_V>();
				}
				vecQueOut_.EnQue<bfloat16_t>(outLocal);

				outLocal = vecQueOut_.DeQue<bfloat16_t>();
				DataCopyExtParams copyOutParams{
					static_cast<uint16_t>(rowsThis),
					static_cast<uint32_t>(block * sizeof(bfloat16_t)),
					0,
					static_cast<uint32_t>((n_ - block) * sizeof(bfloat16_t)),
					0};
				DataCopyPad(outGm_[static_cast<uint64_t>(globalMOffset + rowBlock) * n_ + globalNOffset + colBlock],
					outLocal, copyOutParams);
				vecQueOut_.FreeTensor<bfloat16_t>(outLocal);
			}
		}

		if (scaleLen_ != 1U) {
			vecQueScale_.FreeTensor<float>(scaleLocal);
		}
	}

	__aicore__ inline void StoreLargeMAccumBlock16Small(
		LocalTensor<float>& tokenScaleLocal,
		LocalTensor<float>& accumLocal,
		LocalTensor<float>& tmpLocal,
		uint32_t globalMOffset,
		uint32_t globalNOffset,
		uint32_t curM,
		uint32_t curN,
		uint32_t colStride)
	{
		constexpr uint32_t block = 16U;
		constexpr uint32_t rowStep = 32U;
		if ((curN % block) != 0U || (curM % block) != 0U) {
			StoreLargeMAccumColumnMajor(tokenScaleLocal, accumLocal, tmpLocal, globalMOffset, globalNOffset, curM, curN,
				colStride);
			return;
		}

		LocalTensor<float> scaleLocal;
		if (scaleLen_ != 1U) {
			scaleLocal = vecQueScale_.AllocTensor<float>();
			DataCopyExtParams scaleCopyParams{1, static_cast<uint32_t>(curN * sizeof(float)), 0, 0, 0};
			DataCopyPadExtParams<float> scalePadParams{false, 0, 0, 0.0f};
			DataCopyPad(scaleLocal, scaleGm_[globalNOffset], scaleCopyParams, scalePadParams);
			vecQueScale_.EnQue<float>(scaleLocal);
			scaleLocal = vecQueScale_.DeQue<float>();
		}

		const float scaleScalar = scaleLen_ == 1U ? scaleGm_.GetValue(0) : 1.0f;
		LocalTensor<float> outFp32Local = vecFp32Tmp_.Get<float>();
		LocalTensor<bfloat16_t> bf16SrcLocal = vecHalfTmp_.Get<half>().template ReinterpretCast<bfloat16_t>();
		for (uint32_t rowBlock = 0; rowBlock < curM; rowBlock += rowStep) {
			const uint32_t rowsThis = Min(rowStep, curM - rowBlock);
			for (uint32_t colBlock = 0; colBlock < curN; colBlock += block) {
				LocalTensor<bfloat16_t> outLocal = vecQueOut_.AllocTensor<bfloat16_t>();
				LocalTensor<uint16_t> transSrc = bf16SrcLocal.template ReinterpretCast<uint16_t>();
				for (uint32_t rowInner = 0; rowInner < rowsThis; rowInner += block) {
					const uint32_t rowBase = rowBlock + rowInner;
					for (uint32_t col = 0; col < block; ++col) {
						const uint32_t globalCol = colBlock + col;
						const float scaleValue = scaleLen_ == 1U ? scaleScalar : scaleLocal.GetValue(globalCol);
						Mul(outFp32Local[col * block], accumLocal[globalCol * colStride + rowBase],
							tokenScaleLocal[rowBase], block);
						PipeBarrier<PIPE_V>();
						Muls(outFp32Local[col * block], outFp32Local[col * block], scaleValue, block);
						PipeBarrier<PIPE_V>();
						Cast(bf16SrcLocal[col * block], outFp32Local[col * block], RoundMode::CAST_RINT, block);
						PipeBarrier<PIPE_V>();
					}
					LocalTensor<uint16_t> transDst = outLocal[rowInner * block].template ReinterpretCast<uint16_t>();
					Transpose(transDst, transSrc);
					PipeBarrier<PIPE_V>();
				}
				vecQueOut_.EnQue<bfloat16_t>(outLocal);

				outLocal = vecQueOut_.DeQue<bfloat16_t>();
				DataCopyExtParams copyOutParams{
					static_cast<uint16_t>(rowsThis),
					static_cast<uint32_t>(block * sizeof(bfloat16_t)),
					0,
					static_cast<uint32_t>((n_ - block) * sizeof(bfloat16_t)),
					0};
				DataCopyPad(outGm_[static_cast<uint64_t>(globalMOffset + rowBlock) * n_ + globalNOffset + colBlock],
					outLocal, copyOutParams);
				vecQueOut_.FreeTensor<bfloat16_t>(outLocal);
			}
		}

		if (scaleLen_ != 1U) {
			vecQueScale_.FreeTensor<float>(scaleLocal);
		}
	}

	__aicore__ inline bool NeedLargeNVector() const
	{
		if constexpr (!TRANS_X1 && !TRANS_X2) {
			return n_ > MATMUL_N_LIMIT && k_ <= LARGE_N_VECTOR_K_LIMIT && !NeedDirectOriginalStrideAic();
		}
		return false;
	}

	__aicore__ inline bool NeedLargeMVector() const
	{
		return TRANS_X1 && m_ > MATMUL_M_LIMIT && k_ <= LARGE_M_VECTOR_K_LIMIT && n_ <= LARGE_M_VECTOR_N_LIMIT;
	}

	__aicore__ inline bool NeedLargeMIntVector() const
	{
		if constexpr (TRANS_X1 && !TRANS_X2) {
			return m_ > MATMUL_M_LIMIT && k_ <= LARGE_M_VECTOR_K_LIMIT &&
				n_ == LARGE_M_VECTOR_N_LIMIT && (m_ % CUBE_MIN_M) == 0U;
		}
		return false;
	}

	__aicore__ inline bool NeedSingleColumnVector() const
	{
		return !TRANS_X1 && !TRANS_X2 && n_ == 1U && k_ > MATMUL_K_LIMIT;
	}

	__aicore__ inline bool NeedLargeKTransBVector() const
	{
		return !TRANS_X1 && TRANS_X2 && k_ > MATMUL_K_LIMIT &&
			m_ <= LARGE_K_TRANS_B_VECTOR_M_LIMIT && n_ <= LARGE_K_TRANS_B_VECTOR_N_LIMIT &&
			(m_ < CUBE_MIN_M || n_ < CUBE_MIN_M);
	}

	__aicore__ inline void CopySingleColumnInt8(
		LocalTensor<int8_t>& dst,
		GlobalTensor<int8_t>& src,
		uint64_t srcOffset,
		uint32_t length)
	{
		if ((srcOffset % GM_BLOCK_BYTES) == 0U && (length % GM_BLOCK_BYTES) == 0U) {
			DataCopyParams copyParams{
				1U, static_cast<uint16_t>(length / GM_BLOCK_BYTES), 0U, 0U};
			DataCopy(dst, src[srcOffset], copyParams);
			return;
		}

		const uint32_t tailBytes = length % GM_BLOCK_BYTES;
		const uint8_t rightPadding = tailBytes == 0U ? 0U :
			static_cast<uint8_t>(GM_BLOCK_BYTES - tailBytes);
		DataCopyExtParams copyParams{1, length * static_cast<uint32_t>(sizeof(int8_t)), 0, 0, 0};
		DataCopyPadExtParams<int8_t> padParams{rightPadding != 0U, 0, rightPadding, 0};
		DataCopyPad(dst, src[srcOffset], copyParams, padParams);
	}

	__aicore__ inline void ReduceSingleColumnProduct(
		LocalTensor<float>& dst,
		LocalTensor<float>& src,
		LocalTensor<float>& tmp,
		uint32_t length)
	{
		if (length <= FP32_REDUCE_REPEAT_ELEMS) {
			ReduceSum(dst, src, tmp, static_cast<int32_t>(length));
			return;
		}

		const uint32_t alignedLength = length / BF16_BLOCK_ELEMS * BF16_BLOCK_ELEMS;
		const uint32_t tailLength = length - alignedLength;
		LocalTensor<float> tail = src[alignedLength];
		uint32_t activeLength = alignedLength;
		BinaryRepeatParams addParams;
		SetMaskCount();
		while (activeLength > FP32_REDUCE_REPEAT_ELEMS) {
			const uint32_t halfLength = CeilDiv(activeLength, BF16_BLOCK_ELEMS) * FP32_BLOCK_ELEMS;
			SetVectorMask<uint8_t, MaskMode::COUNTER>(0, activeLength - halfLength);
			Add<float, false>(src, src, src[halfLength], MASK_PLACEHOLDER, 1, addParams);
			activeLength = halfLength;
		}
		if (tailLength != 0U) {
			SetVectorMask<uint8_t, MaskMode::COUNTER>(0, tailLength);
			Add<float, false>(src, src, tail, MASK_PLACEHOLDER, 1, addParams);
		}
		SetVectorMask<uint8_t, MaskMode::COUNTER>(0, activeLength);
		WholeReduceSum<float, false>(dst, src, MASK_PLACEHOLDER, 1, 1, 1, 8);
		ResetMask();
		SetMaskNorm();
	}

	__aicore__ inline void ProcessSingleColumnVectorTile(
		LocalTensor<float>& accumLocal,
		uint32_t globalMOffset,
		uint32_t globalNOffset,
		uint32_t curM,
		uint32_t curN)
	{
		if (globalNOffset != 0U || curN != 1U) {
			return;
		}

		const uint32_t accumRows = AIV_ONLY_SINGLE_COLUMN ?
			AlignUp(singleCoreM_, FP32_BLOCK_ELEMS) :
			AlignUp(baseM_, FP32_BLOCK_ELEMS);
		const uint32_t accumElems = accumRows * ubNAligned_;
		LocalTensor<float> bFp32Local = accumLocal[accumElems];
		LocalTensor<float> reduceTmpLocal = accumLocal[
			accumElems + SINGLE_COLUMN_VECTOR_K_TILE * (AIV_ONLY_SINGLE_COLUMN ? 1U : 2U)];
		LocalTensor<float> reduceOutLocal = accumLocal[
			accumElems + SINGLE_COLUMN_VECTOR_K_TILE * (AIV_ONLY_SINGLE_COLUMN ? 2U : 3U)];
		LocalTensor<half> halfLocal = vecHalfTmp_.Get<half>();
		LocalTensor<float> aFp32Local = vecFp32Tmp_.Get<float>();
		const uint32_t baseKTileCount = CeilDiv(k_, SINGLE_COLUMN_VECTOR_BASE_K_TILE);
		const uint32_t largeKTileCount = CeilDiv(k_, SINGLE_COLUMN_VECTOR_K_TILE);
		const uint32_t activeKTile = AIV_ONLY_SINGLE_COLUMN &&
			baseKTileCount >= largeKTileCount + MIN_SINGLE_COLUMN_SAVED_K_TILES ?
			SINGLE_COLUMN_VECTOR_K_TILE : SINGLE_COLUMN_VECTOR_BASE_K_TILE;

		for (uint32_t kOffset = 0; kOffset < k_; kOffset += activeKTile) {
			const uint32_t curK = Min(activeKTile, k_ - kOffset);

			LocalTensor<int8_t> bLocal = vecQueA_.AllocTensor<int8_t>();
			CopySingleColumnInt8(bLocal, x2Gm_, kOffset, curK);
			vecQueA_.EnQue<int8_t>(bLocal);

			bLocal = vecQueA_.DeQue<int8_t>();
			Cast(halfLocal, bLocal, RoundMode::CAST_NONE, curK);
			PipeBarrier<PIPE_V>();
			Cast(bFp32Local, halfLocal, RoundMode::CAST_NONE, curK);
			PipeBarrier<PIPE_V>();
			vecQueA_.FreeTensor<int8_t>(bLocal);

			if constexpr (AIV_ONLY_SINGLE_COLUMN) {
				LocalTensor<int8_t> firstALocal = vecQueSingleColumnA_.AllocTensor<int8_t>();
				CopySingleColumnInt8(firstALocal, x1Gm_,
					static_cast<uint64_t>(globalMOffset) * k_ + kOffset, curK);
				vecQueSingleColumnA_.EnQue<int8_t>(firstALocal);

				for (uint32_t row = 0; row < curM; ++row) {
					LocalTensor<int8_t> aLocal = vecQueSingleColumnA_.DeQue<int8_t>();
					if (row + 1U < curM) {
						LocalTensor<int8_t> nextALocal = vecQueSingleColumnA_.AllocTensor<int8_t>();
						CopySingleColumnInt8(nextALocal, x1Gm_,
							static_cast<uint64_t>(globalMOffset + row + 1U) * k_ + kOffset, curK);
						vecQueSingleColumnA_.EnQue<int8_t>(nextALocal);
					}

					Cast(halfLocal, aLocal, RoundMode::CAST_NONE, curK);
					PipeBarrier<PIPE_V>();
					Cast(aFp32Local, halfLocal, RoundMode::CAST_NONE, curK);
					PipeBarrier<PIPE_V>();
					vecQueSingleColumnA_.FreeTensor<int8_t>(aLocal);

					Mul(aFp32Local, aFp32Local, bFp32Local, curK);
					PipeBarrier<PIPE_V>();
					ReduceSingleColumnProduct(reduceOutLocal, aFp32Local, reduceTmpLocal, curK);
					const uint32_t accumOffset = row * ubNAligned_;
					Add(accumLocal[accumOffset], accumLocal[accumOffset], reduceOutLocal, 1U);
				}
			} else {
				for (uint32_t row = 0; row < curM; ++row) {
					LocalTensor<int8_t> aLocal = vecQueSrc_.AllocTensor<int8_t>();
					CopySingleColumnInt8(aLocal, x1Gm_,
						static_cast<uint64_t>(globalMOffset + row) * k_ + kOffset, curK);
					vecQueSrc_.EnQue<int8_t>(aLocal);

					aLocal = vecQueSrc_.DeQue<int8_t>();
					Cast(halfLocal, aLocal, RoundMode::CAST_NONE, curK);
					PipeBarrier<PIPE_V>();
					Cast(aFp32Local, halfLocal, RoundMode::CAST_NONE, curK);
					PipeBarrier<PIPE_V>();
					vecQueSrc_.FreeTensor<int8_t>(aLocal);

					LocalTensor<float> mulLocal = accumLocal[accumElems + SINGLE_COLUMN_VECTOR_K_TILE];
					Mul(mulLocal, aFp32Local, bFp32Local, curK);
					PipeBarrier<PIPE_V>();
					ReduceSingleColumnProduct(reduceOutLocal, mulLocal, reduceTmpLocal, curK);
					const uint32_t accumOffset = row * ubNAligned_;
					Add(accumLocal[accumOffset], accumLocal[accumOffset], reduceOutLocal, 1U);
				}
			}
		}
		if constexpr (AIV_ONLY_SINGLE_COLUMN) {
			ScaleSingleColumnAccumAndStore(accumLocal, globalMOffset, curM);
		} else {
			ScaleAccumAndStore(accumLocal, globalMOffset, globalNOffset, curM, curN);
		}
	}

	__aicore__ inline void ProcessLargeKTransBVectorTile(
		LocalTensor<float>& accumLocal,
		uint32_t globalMOffset,
		uint32_t globalNOffset,
		uint32_t curM,
		uint32_t curN)
	{
		const uint32_t accumElems = AlignUp(baseM_, FP32_BLOCK_ELEMS) * ubNAligned_;
		LocalTensor<float> bFp32Local = accumLocal[accumElems];
		LocalTensor<float> mulLocal = accumLocal[accumElems + LARGE_K_TRANS_B_VECTOR_K_TILE];
		LocalTensor<float> reduceTmpLocal = accumLocal[accumElems + LARGE_K_TRANS_B_VECTOR_K_TILE * 2U];
		LocalTensor<float> reduceOutLocal = accumLocal[accumElems + LARGE_K_TRANS_B_VECTOR_K_TILE * 3U];
		LocalTensor<half> halfLocal = vecHalfTmp_.Get<half>();
		LocalTensor<float> aFp32Local = vecFp32Tmp_.Get<float>();

		for (uint32_t col = 0; col < curN; ++col) {
			const uint32_t globalCol = globalNOffset + col;
			for (uint32_t kOffset = 0; kOffset < k_; kOffset += LARGE_K_TRANS_B_VECTOR_K_TILE) {
				const uint32_t curK = Min(LARGE_K_TRANS_B_VECTOR_K_TILE, k_ - kOffset);

				LocalTensor<int8_t> bLocal = vecQueA_.AllocTensor<int8_t>();
				DataCopyExtParams bCopyParams{1, static_cast<uint32_t>(curK * sizeof(int8_t)), 0, 0, 0};
				DataCopyPadExtParams<int8_t> bPadParams{false, 0, 0, 0};
				DataCopyPad(bLocal, x2Gm_[static_cast<uint64_t>(globalCol) * k_ + kOffset], bCopyParams, bPadParams);
				vecQueA_.EnQue<int8_t>(bLocal);

				bLocal = vecQueA_.DeQue<int8_t>();
				Cast(halfLocal, bLocal, RoundMode::CAST_NONE, curK);
				PipeBarrier<PIPE_V>();
				Cast(bFp32Local, halfLocal, RoundMode::CAST_NONE, curK);
				PipeBarrier<PIPE_V>();
				vecQueA_.FreeTensor<int8_t>(bLocal);

				for (uint32_t row = 0; row < curM; ++row) {
					LocalTensor<int8_t> aLocal = vecQueSrc_.AllocTensor<int8_t>();
					DataCopyExtParams aCopyParams{1, static_cast<uint32_t>(curK * sizeof(int8_t)), 0, 0, 0};
					DataCopyPadExtParams<int8_t> aPadParams{false, 0, 0, 0};
					DataCopyPad(aLocal, x1Gm_[static_cast<uint64_t>(globalMOffset + row) * k_ + kOffset],
						aCopyParams, aPadParams);
					vecQueSrc_.EnQue<int8_t>(aLocal);

					aLocal = vecQueSrc_.DeQue<int8_t>();
					Cast(halfLocal, aLocal, RoundMode::CAST_NONE, curK);
					PipeBarrier<PIPE_V>();
					Cast(aFp32Local, halfLocal, RoundMode::CAST_NONE, curK);
					PipeBarrier<PIPE_V>();
					vecQueSrc_.FreeTensor<int8_t>(aLocal);

					Mul(mulLocal, aFp32Local, bFp32Local, curK);
					PipeBarrier<PIPE_V>();
					ReduceSum(reduceOutLocal, mulLocal, reduceTmpLocal, static_cast<int32_t>(curK));
					SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
					WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
					const uint32_t accumOffset = row * ubNAligned_ + col;
					accumLocal.SetValue(accumOffset, accumLocal.GetValue(accumOffset) + reduceOutLocal.GetValue(0));
				}
			}
		}
		SetFlag<HardEvent::S_V>(static_cast<event_t>(0));
		WaitFlag<HardEvent::S_V>(static_cast<event_t>(0));
		ScaleAccumAndStore(accumLocal, globalMOffset, globalNOffset, curM, curN);
	}

	__aicore__ inline void ProcessLargeKTransBTiledVectorTile(
		LocalTensor<float>& accumLocal,
		uint32_t globalMOffset,
		uint32_t globalNOffset,
		uint32_t curM,
		uint32_t curN)
	{
		constexpr uint32_t kTile = 3584U;
		const uint32_t accumElems = AlignUp(baseM_, FP32_BLOCK_ELEMS) * ubNAligned_;
		LocalTensor<float> bFp32Base = accumLocal[accumElems];
		LocalTensor<float> mulLocal = accumLocal[accumElems + curN * kTile];
		LocalTensor<float> reduceTmpLocal = accumLocal[accumElems + curN * kTile + kTile];
		LocalTensor<float> reduceOutLocal = accumLocal[accumElems + curN * kTile + kTile * 2U];
		LocalTensor<half> halfLocal = vecHalfTmp_.Get<half>();
		LocalTensor<float> aFp32Local = vecFp32Tmp_.Get<float>();

		for (uint32_t kOffset = 0; kOffset < k_; kOffset += kTile) {
			const uint32_t curK = Min(kTile, k_ - kOffset);
			for (uint32_t col = 0; col < curN; ++col) {
				const uint32_t globalCol = globalNOffset + col;
				LocalTensor<int8_t> bLocal = vecQueA_.AllocTensor<int8_t>();
				DataCopyExtParams bCopyParams{1, static_cast<uint32_t>(curK * sizeof(int8_t)), 0, 0, 0};
				DataCopyPadExtParams<int8_t> bPadParams{false, 0, 0, 0};
				DataCopyPad(bLocal, x2Gm_[static_cast<uint64_t>(globalCol) * k_ + kOffset], bCopyParams, bPadParams);
				vecQueA_.EnQue<int8_t>(bLocal);

				bLocal = vecQueA_.DeQue<int8_t>();
				Cast(halfLocal, bLocal, RoundMode::CAST_NONE, curK);
				PipeBarrier<PIPE_V>();
				Cast(bFp32Base[col * kTile], halfLocal, RoundMode::CAST_NONE, curK);
				PipeBarrier<PIPE_V>();
				vecQueA_.FreeTensor<int8_t>(bLocal);
			}

			for (uint32_t row = 0; row < curM; ++row) {
				LocalTensor<int8_t> aLocal = vecQueSrc_.AllocTensor<int8_t>();
				DataCopyExtParams aCopyParams{1, static_cast<uint32_t>(curK * sizeof(int8_t)), 0, 0, 0};
				DataCopyPadExtParams<int8_t> aPadParams{false, 0, 0, 0};
				DataCopyPad(aLocal, x1Gm_[static_cast<uint64_t>(globalMOffset + row) * k_ + kOffset],
					aCopyParams, aPadParams);
				vecQueSrc_.EnQue<int8_t>(aLocal);

				aLocal = vecQueSrc_.DeQue<int8_t>();
				Cast(halfLocal, aLocal, RoundMode::CAST_NONE, curK);
				PipeBarrier<PIPE_V>();
				Cast(aFp32Local, halfLocal, RoundMode::CAST_NONE, curK);
				PipeBarrier<PIPE_V>();
				vecQueSrc_.FreeTensor<int8_t>(aLocal);

				for (uint32_t col = 0; col < curN; ++col) {
					Mul(mulLocal, aFp32Local, bFp32Base[col * kTile], curK);
					PipeBarrier<PIPE_V>();
					ReduceSum(reduceOutLocal, mulLocal, reduceTmpLocal, static_cast<int32_t>(curK));
					SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
					WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
					const uint32_t accumOffset = row * ubNAligned_ + col;
					accumLocal.SetValue(accumOffset, accumLocal.GetValue(accumOffset) + reduceOutLocal.GetValue(0));
				}
			}
		}
		SetFlag<HardEvent::S_V>(static_cast<event_t>(0));
		WaitFlag<HardEvent::S_V>(static_cast<event_t>(0));
		ScaleAccumAndStore(accumLocal, globalMOffset, globalNOffset, curM, curN);
	}

	__aicore__ inline void ProcessLargeNVectorTile(
		LocalTensor<float>& accumLocal,
		uint32_t globalMOffset,
		uint32_t globalNOffset,
		uint32_t curM,
		uint32_t curN)
	{
		LocalTensor<half> bHalfLocal = vecHalfTmp_.Get<half>();
		LocalTensor<float> bFp32Local = vecLargeNB_.Get<float>();
		LocalTensor<float> tmpLocal = vecFp32Tmp_.Get<float>();
		for (uint32_t kk = 0; kk < k_; ++kk) {
			LocalTensor<int8_t> bLocal = vecQueA_.AllocTensor<int8_t>();
			DataCopyExtParams bCopyParams{1, static_cast<uint32_t>(curN * sizeof(int8_t)), 0, 0, 0};
			DataCopyPadExtParams<int8_t> bPadParams{false, 0, 0, 0};
			DataCopyPad(bLocal, x2Gm_[static_cast<uint64_t>(kk) * n_ + globalNOffset], bCopyParams, bPadParams);
			vecQueA_.EnQue<int8_t>(bLocal);

			bLocal = vecQueA_.DeQue<int8_t>();
			Cast(bHalfLocal, bLocal, RoundMode::CAST_NONE, curN);
			PipeBarrier<PIPE_V>();
			Cast(bFp32Local, bHalfLocal, RoundMode::CAST_NONE, curN);
			PipeBarrier<PIPE_V>();
			vecQueA_.FreeTensor<int8_t>(bLocal);

			bool hasMul2 = false;
			bool tmpBusy = false;
			const bool enableSmallA = k_ > 256U;
			for (uint32_t row = 0; row < curM; ++row) {
				const float aValue = static_cast<float>(TRANS_X1 ?
					x1Gm_.GetValue(static_cast<uint64_t>(kk) * m_ + globalMOffset + row) :
					x1Gm_.GetValue(static_cast<uint64_t>(globalMOffset + row) * k_ + kk));
				if (aValue == 0.0f) {
					continue;
				}
				if (enableSmallA) {
					if (aValue == 1.0f) {
						Add(accumLocal[row * ubNAligned_], accumLocal[row * ubNAligned_], bFp32Local, curN);
						continue;
					}
					if (aValue == -1.0f) {
						Sub(accumLocal[row * ubNAligned_], accumLocal[row * ubNAligned_], bFp32Local, curN);
						continue;
					}
					if (aValue == 2.0f || aValue == -2.0f) {
						if (!hasMul2) {
							if (tmpBusy) {
								PipeBarrier<PIPE_V>();
								tmpBusy = false;
							}
							Muls(tmpLocal, bFp32Local, 2.0f, curN);
							PipeBarrier<PIPE_V>();
							hasMul2 = true;
						}
						if (aValue == 2.0f) {
							Add(accumLocal[row * ubNAligned_], accumLocal[row * ubNAligned_], tmpLocal, curN);
						} else {
							Sub(accumLocal[row * ubNAligned_], accumLocal[row * ubNAligned_], tmpLocal, curN);
						}
						tmpBusy = true;
						continue;
					}
				}
				if (tmpBusy) {
					PipeBarrier<PIPE_V>();
					tmpBusy = false;
				}
				hasMul2 = false;
				Muls(tmpLocal, bFp32Local, aValue, curN);
				PipeBarrier<PIPE_V>();
				Add(accumLocal[row * ubNAligned_], accumLocal[row * ubNAligned_], tmpLocal, curN);
				tmpBusy = true;
			}
			PipeBarrier<PIPE_V>();
		}
		ScaleAccumAndStore(accumLocal, globalMOffset, globalNOffset, curM, curN);
	}

	__aicore__ inline void ScaleAccumAndStore(
		LocalTensor<float>& accumLocal,
		uint32_t globalMOffset,
		uint32_t globalNOffset,
		uint32_t curM,
		uint32_t curN)
	{
		LocalTensor<float> tokenScaleLocal;
		if constexpr (TRANS_X1 && !TRANS_X2) {
			tokenScaleLocal = vecTokenScale_.Get<float>();
			DataCopyExtParams tokenCopyParams{1, static_cast<uint32_t>(curM * sizeof(float)), 0, 0, 0};
			DataCopyPadExtParams<float> tokenPadParams{false, 0, 0, 0.0f};
			DataCopyPad(tokenScaleLocal, pertokenScaleGm_[globalMOffset], tokenCopyParams, tokenPadParams);
			SetFlag<HardEvent::MTE2_S>(static_cast<event_t>(0));
			WaitFlag<HardEvent::MTE2_S>(static_cast<event_t>(0));
		}

		const float scaleScalar = scaleLen_ == 1U ? scaleGm_.GetValue(0) : 1.0f;
		for (uint32_t colOffset = 0; colOffset < curN; colOffset += baseN_) {
			const uint32_t tileN = Min(baseN_, curN - colOffset);
			LocalTensor<float> scaleLocal;
			if (scaleLen_ != 1U) {
				scaleLocal = vecQueScale_.AllocTensor<float>();
				DataCopyExtParams scaleCopyParams{1, static_cast<uint32_t>(tileN * sizeof(float)), 0, 0, 0};
				DataCopyPadExtParams<float> scalePadParams{false, 0, 0, 0.0f};
				DataCopyPad(scaleLocal, scaleGm_[globalNOffset + colOffset], scaleCopyParams, scalePadParams);
				vecQueScale_.EnQue<float>(scaleLocal);
				scaleLocal = vecQueScale_.DeQue<float>();
			}

			for (uint32_t row = 0; row < curM; ++row) {
				const uint32_t globalRow = globalMOffset + row;
				float tokenScale = 1.0f;
				if constexpr (TRANS_X1 && !TRANS_X2) {
					tokenScale = tokenScaleLocal.GetValue(row);
				} else {
					tokenScale = pertokenScaleGm_.GetValue(globalRow);
				}
				LocalTensor<float> fp32Local = vecFp32Tmp_.Get<float>();
				if (scaleLen_ == 1U) {
					Muls(fp32Local, accumLocal[row * ubNAligned_ + colOffset], scaleScalar * tokenScale, tileN);
				} else {
					Mul(fp32Local, accumLocal[row * ubNAligned_ + colOffset], scaleLocal, tileN);
					PipeBarrier<PIPE_V>();
					Muls(fp32Local, fp32Local, tokenScale, tileN);
				}
				PipeBarrier<PIPE_V>();

				LocalTensor<bfloat16_t> outLocal = vecQueOut_.AllocTensor<bfloat16_t>();
				Cast(outLocal, fp32Local, RoundMode::CAST_RINT, tileN);
				PipeBarrier<PIPE_V>();
				vecQueOut_.EnQue<bfloat16_t>(outLocal);

				outLocal = vecQueOut_.DeQue<bfloat16_t>();
				DataCopyExtParams copyOutParams{1, static_cast<uint32_t>(tileN * sizeof(bfloat16_t)), 0, 0, 0};
				DataCopyPad(outGm_[static_cast<uint64_t>(globalRow) * n_ + globalNOffset + colOffset],
					outLocal, copyOutParams);
				vecQueOut_.FreeTensor<bfloat16_t>(outLocal);
			}

			if (scaleLen_ != 1U) {
				vecQueScale_.FreeTensor<float>(scaleLocal);
			}
		}
	}

	__aicore__ inline void ScaleSingleColumnAccumAndStore(
		LocalTensor<float>& accumLocal,
		uint32_t globalMOffset,
		uint32_t curM)
	{
		LocalTensor<float> tokenScaleLocal = vecQueScale_.AllocTensor<float>();
		DataCopyExtParams tokenCopyParams{1, static_cast<uint32_t>(curM * sizeof(float)), 0, 0, 0};
		DataCopyPadExtParams<float> tokenPadParams{false, 0, 0, 0.0f};
		DataCopyPad(tokenScaleLocal, pertokenScaleGm_[globalMOffset], tokenCopyParams, tokenPadParams);
		vecQueScale_.EnQue<float>(tokenScaleLocal);
		tokenScaleLocal = vecQueScale_.DeQue<float>();

		LocalTensor<float> fp32Local = vecFp32Tmp_.Get<float>();
		SetFlag<HardEvent::V_S>(static_cast<event_t>(0));
		WaitFlag<HardEvent::V_S>(static_cast<event_t>(0));
		for (uint32_t row = 0; row < curM; ++row) {
			fp32Local.SetValue(row, accumLocal.GetValue(row * ubNAligned_));
		}
		SetFlag<HardEvent::S_V>(static_cast<event_t>(0));
		WaitFlag<HardEvent::S_V>(static_cast<event_t>(0));

		Mul(fp32Local, fp32Local, tokenScaleLocal, curM);
		PipeBarrier<PIPE_V>();
		const float scaleScalar = scaleGm_.GetValue(0);
		Muls(fp32Local, fp32Local, scaleScalar, curM);
		PipeBarrier<PIPE_V>();

		LocalTensor<bfloat16_t> outLocal = vecQueOut_.AllocTensor<bfloat16_t>();
		Cast(outLocal, fp32Local, RoundMode::CAST_RINT, curM);
		PipeBarrier<PIPE_V>();
		vecQueOut_.EnQue<bfloat16_t>(outLocal);

		outLocal = vecQueOut_.DeQue<bfloat16_t>();
		DataCopyExtParams copyOutParams{1, static_cast<uint32_t>(curM * sizeof(bfloat16_t)), 0, 0, 0};
		DataCopyPad(outGm_[globalMOffset], outLocal, copyOutParams);
		vecQueOut_.FreeTensor<bfloat16_t>(outLocal);
		vecQueScale_.FreeTensor<float>(tokenScaleLocal);
	}

private:
	static constexpr uint32_t BUFFER_NUM = 1;
	static constexpr uint32_t GM_BLOCK_BYTES = 32;
	static constexpr uint64_t WORKSPACE_ALIGN = 32;
	static constexpr uint32_t FP32_BLOCK_ELEMS = 8;
	static constexpr uint32_t BF16_BLOCK_ELEMS = 16;
	static constexpr uint32_t FP32_REDUCE_REPEAT_ELEMS = 64;
	static constexpr uint32_t CUBE_MIN_M = 16;
	static constexpr uint32_t MATMUL_M_LIMIT = 65535;
	static constexpr uint32_t MATMUL_K_LIMIT = 65535;
	static constexpr uint32_t MATMUL_N_LIMIT = 65535;
	static constexpr uint32_t K_CHUNK_LIMIT = 64512;
	static constexpr uint32_t DIRECT_AIC_K_LIMIT = 1024;
	static constexpr uint32_t LARGE_N_VECTOR_K_LIMIT = 1024;
	static constexpr uint32_t LARGE_M_VECTOR_K_LIMIT = 1024;
	static constexpr uint32_t LARGE_M_VECTOR_N_LIMIT = 128;
	static constexpr uint32_t LARGE_M_TRANS_B_CACHE_ELEMS = 32768;
	static constexpr uint32_t LARGE_M_BLOCK16_OUT_ELEMS = 512;
	static constexpr uint32_t DIRECT_AIC_ROW_STEP = 32;
	static constexpr uint32_t DUAL_AIV_RATIO = 2;
	static constexpr uint32_t SINGLE_COLUMN_VECTOR_BASE_K_TILE = 8192;
	static constexpr uint32_t SINGLE_COLUMN_VECTOR_K_TILE =
		AIV_ONLY_SINGLE_COLUMN ? 10240U : 8192U;
	static constexpr uint32_t MIN_SINGLE_COLUMN_SAVED_K_TILES = 2;
	static constexpr uint32_t LARGE_K_TRANS_B_VECTOR_K_TILE = 7168;
	static constexpr uint32_t LARGE_K_TRANS_B_VECTOR_M_LIMIT = 128;
	static constexpr uint32_t LARGE_K_TRANS_B_VECTOR_N_LIMIT = 128;
	static constexpr uint32_t A_COMPACT_K_STEP = 1024;
	static constexpr uint32_t A_COMPACT_COPY_ROWS = 64;

	const QuantBatchMatMulV3TilingData* tilingData_ = nullptr;
	TPipe* pipe_ = nullptr;
	TQue<QuePosition::VECIN, 1> vecQueA_;
	TQue<QuePosition::VECIN, 1> vecQueSrc_;
	TQue<QuePosition::VECIN, 1> vecQueSingleColumnA_;
	TQue<QuePosition::VECIN, 1> vecQueScale_;
	TQue<QuePosition::VECOUT, 1> vecQueOut_;
	TBuf<TPosition::VECCALC> vecFp32Tmp_;
	TBuf<TPosition::VECCALC> vecLargeNB_;
	TBuf<TPosition::VECCALC> vecHalfTmp_;
	TBuf<TPosition::VECCALC> vecTokenScale_;
	TBuf<TPosition::VECCALC> vecAccum_;

	GlobalTensor<int8_t> x1Gm_;
	GlobalTensor<int8_t> x2Gm_;
	GlobalTensor<int8_t> aCompactGm_;
	GlobalTensor<int32_t> mmOutGm_;
	GlobalTensor<float> scaleGm_;
	GlobalTensor<float> pertokenScaleGm_;
	GlobalTensor<bfloat16_t> outGm_;

	uint32_t blockIdx_ = 0;
	uint32_t subBlockIdx_ = 0;
	uint32_t usedCoreNum_ = 0;
	uint32_t m_ = 0;
	uint32_t n_ = 0;
	uint32_t k_ = 0;
	uint32_t scaleLen_ = 0;
	uint32_t singleCoreM_ = 0;
	uint32_t singleCoreN_ = 0;
	uint32_t singleCoreK_ = 0;
	uint32_t baseM_ = 0;
	uint32_t baseN_ = 0;
	uint32_t ubNAligned_ = 0;
	uint32_t aCompactStride_ = 0;
	uint64_t matmulWorkspacePerCore_ = 0;
	uint64_t cWorkspacePerCore_ = 0;
	uint64_t workspacePerCore_ = 0;
	bool isMOuter_ = true;
	bool vectorLargeM_ = false;
};

template <bool TRANS_X1, bool TRANS_X2, bool USE_PACKED_A = false, bool USE_PACKED_B = false,
	bool DUAL_AIV_POST = false, bool FIRST_PARTIAL_INIT = false,
	bool PAD_NARROW_TRANS_A_INPUTS = false, bool PIPELINE_LOCAL_PACKED_A = false,
	bool TAIL_FIRST_PARTIAL = false, bool BYPASS_DIRECT_INPUT_L2 = false,
	const MatmulConfig& MM_CFG = QBM_CFG_MDL_INTRINSICS, bool ENABLE_EXTRA_B_PACK = true,
	bool HAND_PACKED_SPLIT_K = false, uint32_t HAND_M_CAP = 128, uint32_t HAND_N_CAP = 128,
	bool STAGED_PACK = HAND_PACKED_SPLIT_K && USE_PACKED_A && ENABLE_EXTRA_B_PACK &&
		!TRANS_X1 && !TRANS_X2, bool HAND_SINGLE_COLUMN = false, bool NZ_STAGE_B = false,
	bool FT_FULL_RAW_B = false, bool PRIVATE_PACKED_C = false, bool DB_PAD_B = false,
	bool BYPASS_X2_L2 = false, bool RING_NZ_B = false, uint32_t NZ_RING_SLOTS = 0U,
	uint32_t ATOMIC_PLANES = 0U, uint16_t ZERO_AIC_FLAG = 0U, bool USE_WIDE_A_NZ = false>
class QuantBatchMatMulV3DirectLargeK {
	static constexpr uint32_t QBM_SPLIT_PACK_STAGE_K = NZ_STAGE_B ?
		1024U : NsQuantBatchMatMulV3::QBM_SPLIT_PACK_STAGE_K;
public:
	static_assert(!PRIVATE_PACKED_C || (HAND_PACKED_SPLIT_K && USE_PACKED_A &&
		ENABLE_EXTRA_B_PACK && STAGED_PACK && !TRANS_X1 && !TRANS_X2 && !FIRST_PARTIAL_INIT),
		"Private packed planes require a staged row-major producer");
	static_assert(!FT_FULL_RAW_B || (!TRANS_X1 && TRANS_X2 && USE_PACKED_A &&
		HAND_PACKED_SPLIT_K && HAND_M_CAP == 96U && HAND_N_CAP == 64U && !STAGED_PACK),
		"Full original B preload retains the packed FT A producer");
	static_assert(!NZ_STAGE_B || (HAND_PACKED_SPLIT_K && STAGED_PACK && USE_PACKED_A &&
		ENABLE_EXTRA_B_PACK && !TRANS_X1 && !TRANS_X2 && HAND_M_CAP <= 128U && HAND_N_CAP == 256U),
		"NZ B stages require the short-M wide-N padded split-K layout");
	static_assert(!HAND_PACKED_SPLIT_K || (!PAD_NARROW_TRANS_A_INPUTS &&
		((USE_PACKED_A && !TRANS_X1) || (!USE_PACKED_A && !USE_PACKED_B && !TRANS_X2) ||
			(USE_PACKED_B && TRANS_X1 && TRANS_X2))),
		"Hand split K requires a supported direct or packed operand layout");
	static_assert(!USE_PACKED_A || !TRANS_X1, "packed A workspace only supports row-major A");
	static_assert(!USE_PACKED_B || TRANS_X2, "packed B workspace requires transposed B");
	static_assert(!FIRST_PARTIAL_INIT || (!USE_PACKED_A && !USE_PACKED_B),
		"first-partial initialization only supports direct GM inputs");
	static_assert(!TAIL_FIRST_PARTIAL || FIRST_PARTIAL_INIT,
		"tail-first partial ownership requires first-partial initialization");
	static_assert(!PAD_NARROW_TRANS_A_INPUTS ||
		(TRANS_X1 && !TRANS_X2 && !USE_PACKED_A && !USE_PACKED_B),
		"narrow input padding only supports direct T/F split-K inputs");
	static_assert(!BYPASS_DIRECT_INPUT_L2 || (!USE_PACKED_A && !USE_PACKED_B),
		"direct input L2 bypass does not support packed inputs");
	using AMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int8_t, TRANS_X1>;
	using BMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int8_t, TRANS_X2>;
	using CMatmulType = matmul::MatmulType<TPosition::VECIN, CubeFormat::ND, int32_t>;
	using BiasMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;

	__aicore__ inline QuantBatchMatMulV3DirectLargeK() {}

	__aicore__ inline void EnableRawAPrefetch()
	{
		directWideA_ = true;
		prefetchRawA_ = true;
	}

	__aicore__ inline void Init(
		GM_ADDR x1,
		GM_ADDR x2,
		GM_ADDR scale,
		GM_ADDR pertokenScale,
		GM_ADDR out,
		GM_ADDR userWorkspace,
		TPipe* pipe,
		const QuantBatchMatMulV3TilingData* tilingData)
	{
		if ASCEND_IS_AIV {
			blockIdx_ = static_cast<uint32_t>(GetBlockIdx()) / static_cast<uint32_t>(GetTaskRation());
			subBlockIdx_ = static_cast<uint32_t>(GetSubBlockIdx());
		} else {
			blockIdx_ = static_cast<uint32_t>(GetBlockIdx());
		}
		pipe_ = pipe;
		m_ = static_cast<uint32_t>(tilingData->m);
		n_ = static_cast<uint32_t>(tilingData->n);
		k_ = static_cast<uint32_t>(tilingData->k);
		scaleLen_ = static_cast<uint32_t>(tilingData->scaleLen);
		singleCoreM_ = static_cast<uint32_t>(tilingData->matmulTiling.singleCoreM);
		singleCoreN_ = static_cast<uint32_t>(tilingData->matmulTiling.singleCoreN);
		singleCoreK_ = static_cast<uint32_t>(tilingData->matmulTiling.singleCoreK);
		baseM_ = static_cast<uint32_t>(tilingData->matmulTiling.baseM);
		baseN_ = static_cast<uint32_t>(tilingData->matmulTiling.baseN);
		usedCoreNum_ = static_cast<uint32_t>(tilingData->matmulTiling.usedCoreNum);
		if constexpr (HAND_PACKED_SPLIT_K && USE_PACKED_A && !ENABLE_EXTRA_B_PACK &&
			!TRANS_X1 && !TRANS_X2) {
			directWideA_ = k_ % 32U == 0U && k_ > 131070U && k_ / 4U <= 65535U;
		}
		if constexpr (HAND_PACKED_SPLIT_K && !TRANS_X2 &&
			((USE_PACKED_A && !ENABLE_EXTRA_B_PACK) || (!USE_PACKED_A && !USE_PACKED_B && TRANS_X1))) {
			separatePartials_ = singleCoreK_ != 0U && m_ == singleCoreM_ && n_ == singleCoreN_ &&
				CeilDiv(k_, singleCoreK_) == usedCoreNum_ && usedCoreNum_ <= 20U;
		}
		if constexpr (STAGED_PACK) {
			stagedPack_ = singleCoreK_ >= 2U * QBM_SPLIT_PACK_STAGE_K && singleCoreK_ <= 8U * 1024U &&
				singleCoreM_ == m_ && singleCoreN_ == n_ &&
				CeilDiv(k_, singleCoreK_) == usedCoreNum_;
		}
		if constexpr (USE_PACKED_A) {
			const uint32_t kBlocks = CeilDiv(k_, singleCoreK_);
			aPackedWorkspaceBytes_ = AlignUp64(
				static_cast<uint64_t>(m_) * kBlocks * singleCoreK_, PACKED_WORKSPACE_ALIGN);
			const uint32_t alignedBStride = n_ <= 64U ? 64U :
				(n_ <= 128U ? 128U : (n_ % 8U == 0U ? AlignUp(n_, 32U) : 256U));
			if constexpr (ENABLE_EXTRA_B_PACK && !TRANS_X2) {
				if (n_ % DATA_COPY_BLOCK_BYTES != 0U && n_ <= 256U &&
					n_ == singleCoreN_ &&
					static_cast<uint64_t>(k_) * alignedBStride <= 32UL * 1024UL * 1024UL) {
					paddedRowMajorBStride_ = alignedBStride;
				}
			}
			if constexpr (ENABLE_EXTRA_B_PACK && TRANS_X2 && !USE_PACKED_B) {
				const uint64_t workspaceBytes = AlignUp64(
					static_cast<uint64_t>(n_) * kBlocks * singleCoreK_, PACKED_WORKSPACE_ALIGN);
				if (k_ % DATA_COPY_BLOCK_BYTES != 0U && n_ <= 256U &&
					workspaceBytes <= 32UL * 1024UL * 1024UL) {
					transposedBKSplitWorkspaceBytes_ = workspaceBytes;
				}
			}
		}
		if constexpr (USE_PACKED_B) {
			const uint32_t nBlocks = CeilDiv(n_, singleCoreN_);
			const uint32_t kBlocks = CeilDiv(k_, singleCoreK_);
			const uint32_t alignedN = AlignUp(n_, DATA_COPY_BLOCK_BYTES);
			if (n_ == singleCoreN_ && n_ % 16U == 0U && n_ % DATA_COPY_BLOCK_BYTES != 0U &&
				n_ <= 256U && static_cast<uint64_t>(kBlocks) * alignedN * singleCoreK_ <=
					32UL * 1024UL * 1024UL) {
				paddedTransposedBN_ = alignedN;
			}
			packedBWorkspaceBytes_ = AlignUp64(
				static_cast<uint64_t>(nBlocks) * kBlocks * PackedBPanelN() * singleCoreK_,
				PACKED_WORKSPACE_ALIGN);
		}
		if constexpr (PAD_NARROW_TRANS_A_INPUTS) {
			const uint32_t kBlocks = CeilDiv(k_, singleCoreK_);
			if (m_ == DATA_COPY_BLOCK_BYTES) {
				narrowPackedAWorkspaceBytes_ = AlignUp64(
					static_cast<uint64_t>(kBlocks) * singleCoreK_ * NARROW_PAD_ROW_BYTES,
					PACKED_WORKSPACE_ALIGN);
			}
			if (n_ == DATA_COPY_BLOCK_BYTES) {
				narrowPackedBWorkspaceBytes_ = AlignUp64(
					static_cast<uint64_t>(kBlocks) * singleCoreK_ * NARROW_PAD_ROW_BYTES,
					PACKED_WORKSPACE_ALIGN);
			}
		}
		if constexpr (PRIVATE_PACKED_C) {
			separatePartials_ = true;
		}
		separatePartials_ = separatePartials_ && OutputStride() <= 256U &&
			OutputStride() % BF16_BLOCK_ELEMS == 0U;
		directWideA_ = HAND_PACKED_SPLIT_K && USE_PACKED_A && !TRANS_X1 && !TRANS_X2 &&
			UseStagedPack() && m_ > 128U && n_ <= 128U &&
			PaddedRowMajorBStride() != 0U && n_ % 8U == 0U &&
			k_ % 4U == 0U && k_ / 4U <= 65535U;
		if constexpr (NZ_STAGE_B) {
			directWideA_ = UseStagedPack() && k_ % 4U == 0U && k_ / 4U <= 65535U;
		}
		if (blockIdx_ >= usedCoreNum_) {
			return;
		}

		x1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1),
			static_cast<uint64_t>(tilingData->x1Dim0) * static_cast<uint64_t>(tilingData->x1Dim1));
		x2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2),
			static_cast<uint64_t>(tilingData->x2Dim0) * static_cast<uint64_t>(tilingData->x2Dim1));
		if constexpr (BYPASS_DIRECT_INPUT_L2) {
			x1Gm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
			x2Gm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
		}
		if constexpr (USE_PACKED_B) {
			x2Gm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
		}
		// Keep small packed-A sources cacheable instead of bypassing every source.
		if constexpr (USE_PACKED_A) {
			if (static_cast<uint64_t>(m_) * k_ * sizeof(int8_t) >=
				QBM_PACKED_A_L2_BYPASS_MIN_BYTES) {
				x1Gm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
			}
			if constexpr (BYPASS_X2_L2) {
				if (static_cast<uint64_t>(n_) * k_ * sizeof(int8_t) >= 4UL * 1024UL * 1024UL &&
					(n_ % 8U == 0U)) {
					x2Gm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
				}
			}
		}
		scaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale), scaleLen_);
		pertokenScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pertokenScale), m_);
		outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out), static_cast<uint64_t>(m_) * n_);

		if constexpr (USE_PACKED_A) {
			aPackedGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(userWorkspace),
				aPackedWorkspaceBytes_);
		}
		uint64_t narrowWorkspaceOffset = aPackedWorkspaceBytes_;
		if constexpr (PAD_NARROW_TRANS_A_INPUTS) {
			if (narrowPackedAWorkspaceBytes_ > 0U) {
				narrowPackedAGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(
					userWorkspace + narrowWorkspaceOffset), narrowPackedAWorkspaceBytes_);
				narrowWorkspaceOffset += narrowPackedAWorkspaceBytes_;
			}
			if (narrowPackedBWorkspaceBytes_ > 0U) {
				narrowPackedBGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(
					userWorkspace + narrowWorkspaceOffset), narrowPackedBWorkspaceBytes_);
				narrowWorkspaceOffset += narrowPackedBWorkspaceBytes_;
			}
		}
		mmOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(userWorkspace + narrowWorkspaceOffset),
			static_cast<uint64_t>(m_) * OutputStride() * OutputPlaneCount() + FP32_BLOCK_ELEMS);
		if (PaddedRowMajorBStride() != 0U) {
			const uint64_t outputWorkspaceBytes = AlignUp64(
				static_cast<uint64_t>(m_) * OutputStride() * OutputPlaneCount() * sizeof(int32_t) + FP32_BLOCK_ELEMS * sizeof(int32_t),
				PACKED_WORKSPACE_ALIGN);
			paddedRowMajorBGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(
				userWorkspace + narrowWorkspaceOffset + outputWorkspaceBytes),
				(NZ_STAGE_B ? static_cast<uint64_t>(CeilDiv(k_, singleCoreK_)) * singleCoreK_ :
					static_cast<uint64_t>(k_)) * PaddedRowMajorBStride());
		}
		if (TransposedBKSplitBytes() != 0U) {
			const uint64_t outputWorkspaceBytes = AlignUp64(
				static_cast<uint64_t>(m_) * n_ * OutputPlaneCount() * sizeof(int32_t) + FP32_BLOCK_ELEMS * sizeof(int32_t),
				PACKED_WORKSPACE_ALIGN);
			transposedBKSplitGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(
				userWorkspace + narrowWorkspaceOffset + outputWorkspaceBytes),
				TransposedBKSplitBytes());
		}
		if constexpr (USE_PACKED_B) {
			const uint64_t outputWorkspaceBytes = AlignUp64(
				static_cast<uint64_t>(m_) * OutputStride() * OutputPlaneCount() * sizeof(int32_t) + FP32_BLOCK_ELEMS * sizeof(int32_t),
				PACKED_WORKSPACE_ALIGN);
			packedBGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(
				userWorkspace + aPackedWorkspaceBytes_ + outputWorkspaceBytes), packedBWorkspaceBytes_);
		}

		if constexpr (!HAND_PACKED_SPLIT_K) { mm_.SetSubBlockIdx(0); }
		if ASCEND_IS_AIC {
			if constexpr (!FIRST_PARTIAL_INIT && !PRIVATE_PACKED_C) {
				pipe_->InitBuffer(clearBuf_, CLEAR_BUFFER_BYTES);
			}
		}
		if constexpr (!HAND_PACKED_SPLIT_K) {
		if (PaddedRowMajorBStride() != 0U || PaddedTransposedBN() != 0U) {
			paddedMatmulTiling_ = tilingData->matmulTiling;
			paddedMatmulTiling_.N = PaddedRowMajorBStride() != 0U ?
				PaddedRowMajorBStride() : PaddedTransposedBN();
			paddedMatmulTiling_.singleCoreN = paddedMatmulTiling_.N;
			mm_.Init(&paddedMatmulTiling_, pipe_);
		} else {
			mm_.Init(&(tilingData->matmulTiling), pipe_);
		}
		}

		if ASCEND_IS_AIV {
			if (pipe_ != nullptr) {
				if constexpr (HAND_PACKED_SPLIT_K) {
					if ((separatePartials_ && !PRIVATE_PACKED_C) || UseBatchedPackedPost()) {
						pipe_->InitBuffer(partialReduceBuf_, 48U * 1024U);
					}
				}
				if constexpr (USE_PACKED_A) {
					const bool compactWide = PaddedRowMajorBStride() > 128U &&
						PaddedRowMajorBStride() < 256U && n_ % 8U == 0U;
					pipe_->InitBuffer(packABuf_, NZ_STAGE_B ? 184U * 1024U : (compactWide ? 176U * 1024U + 512U :
						PACK_A_PIPELINE_BUFFER_BYTES +
						(n_ > 128U && PaddedRowMajorBStride() != 0U && n_ % 8U == 0U ?
							512U : 0U)));
				}
				if constexpr (USE_PACKED_B) {
					pipe_->InitBuffer(packBBuf_, PACK_B_BUFFER_BYTES);
				}
			}
			if constexpr (PRIVATE_PACKED_C) { return; }
			if constexpr (!USE_PACKED_A && !USE_PACKED_B && !PAD_NARROW_TRANS_A_INPUTS) {
				const uint64_t outputBlocks = static_cast<uint64_t>(CeilDiv(m_, singleCoreM_)) *
					CeilDiv(n_, singleCoreN_);
				if (!separatePartials_ && static_cast<uint64_t>(blockIdx_) >= outputBlocks) {
					return;
				}
			}
			ubNAligned_ = AlignUp(Max(baseN_, singleCoreN_), FP32_BLOCK_ELEMS);
			const uint32_t vectorTileElems = HAND_SINGLE_COLUMN ||
				(separatePartials_ && !USE_PACKED_A && !USE_PACKED_B) ? 512U :
				(DUAL_AIV_POST ? DUAL_AIV_POST_TILE_ELEMS : ubNAligned_);
			const uint32_t scaleBufferElems = DUAL_AIV_POST ?
				Max(DUAL_AIV_SCALE_BUFFER_ELEMS, ubNAligned_) : ubNAligned_;
			const uint32_t wideRowScaleElems = Max(scaleBufferElems,
				AlignUp(Max(singleCoreM_, baseM_), FP32_BLOCK_ELEMS) +
					AlignUp(Max(singleCoreN_, baseN_), FP32_BLOCK_ELEMS));
			pipe_->InitBuffer(vecQueSrc_, BUFFER_NUM, vectorTileElems * sizeof(int32_t));
			pipe_->InitBuffer(vecQueScale_, BUFFER_NUM, wideRowScaleElems * sizeof(float));
			pipe_->InitBuffer(vecQueOut_, BUFFER_NUM, vectorTileElems * sizeof(bfloat16_t));
			pipe_->InitBuffer(vecFp32Tmp_, vectorTileElems * sizeof(float));
		}
	}

	__aicore__ inline void Process()
	{
		if (blockIdx_ >= usedCoreNum_ || m_ == 0U || n_ == 0U || k_ == 0U ||
			singleCoreM_ == 0U || singleCoreN_ == 0U || singleCoreK_ == 0U ||
			baseM_ == 0U || baseN_ == 0U) {
			return;
		}

		const uint32_t mBlocks = CeilDiv(m_, singleCoreM_);
		const uint32_t nBlocks = CeilDiv(n_, singleCoreN_);
		const uint32_t kBlocks = CeilDiv(k_, singleCoreK_);
		const uint64_t outputBlocks = static_cast<uint64_t>(mBlocks) * nBlocks;
		const uint64_t totalBlocks = outputBlocks * kBlocks;
		const bool useLocalPackedAProducer = USE_PACKED_A && !USE_PACKED_B &&
			outputBlocks == 1U && kBlocks == usedCoreNum_ && GetTaskRation() == 2;
		const bool useLocalPackedBProducer = !USE_PACKED_A && USE_PACKED_B &&
			outputBlocks == 1U && kBlocks == usedCoreNum_ && GetTaskRation() == 2;
		const bool useLocalPackedProducer = useLocalPackedAProducer || useLocalPackedBProducer;
		const bool useLocalNarrowPadProducer = PAD_NARROW_TRANS_A_INPUTS &&
			outputBlocks == 1U && kBlocks == usedCoreNum_ && GetTaskRation() == 2;
		if (static_cast<uint64_t>(blockIdx_) >= totalBlocks) {
			return;
		}

		if ASCEND_IS_AIV {
			if (prefetchRawA_) {
				PrefetchRawALocalKSplit();
			}
			if constexpr (PAD_NARROW_TRANS_A_INPUTS) {
				if (useLocalNarrowPadProducer) {
					PackNarrowInputsLocalKSplit();
					NotifyEvent<PIPE_MTE3>(EVENT_ID_PACK_A_TO_CUBE);
				}
			}
			if constexpr (USE_PACKED_A || USE_PACKED_B) {
				if (!directWideA_ || UseStagedPack()) {
				if constexpr (USE_PACKED_A) {
					if (UseStagedPack()) {
						PackStagedInputs();
					} else {
					if (useLocalPackedAProducer) {
						PackALocalKSplit();
					} else {
						PackAByKSplit();
					}
					if (PaddedRowMajorBStride() != 0U) {
						PackPaddedRowMajorB(useLocalPackedAProducer);
					}
					if (TransposedBKSplitBytes() != 0U && !FT_FULL_RAW_B) {
						PackTransposedBKSplit(useLocalPackedAProducer);
					}
					}
				}
				if constexpr (USE_PACKED_B) {
					if (useLocalPackedBProducer) {
						PackBLocalKSplit();
					} else {
						PackBByKSplit();
					}
				}
				if (UseStagedPack()) {
					// Every K stage publishes its own ready event.
				} else if (useLocalPackedProducer) {
					if constexpr (USE_PACKED_A && PIPELINE_LOCAL_PACKED_A) {
						if (singleCoreK_ > PACK_A_LOCAL_SLOT_K || TransposedBKSplitBytes() != 0U) {
							NotifyEvent<PIPE_MTE3>(EVENT_ID_PACK_A_TO_CUBE);
						}
					} else {
						NotifyEvent<PIPE_MTE3>(EVENT_ID_PACK_A_TO_CUBE);
					}
				} else {
					SyncAll();
					NotifyEvent<PIPE_MTE3>(EVENT_ID_PACK_A_TO_CUBE);
					PipeBarrier<PIPE_ALL>();
				}
				}
			}
		}

		if ASCEND_IS_AIC {
			if constexpr (!FIRST_PARTIAL_INIT) {
				if (!separatePartials_) {
					ClearOutput();
					CrossCoreSetFlag<0, PIPE_MTE3>(SYNC_AIC_FLAG);
					CrossCoreWaitFlag(SYNC_AIC_FLAG);
				}
			}
			if constexpr (USE_PACKED_A || USE_PACKED_B || PAD_NARROW_TRANS_A_INPUTS) {
				if ((!directWideA_ || prefetchRawA_) && !UseStagedPack() && !FT_FULL_RAW_B) {
					WaitEvent(EVENT_ID_PACK_A_TO_CUBE);
				}
			}
			const uint64_t taskIdx = blockIdx_;
			const uint64_t outputBlockIdx = taskIdx % outputBlocks;
			const uint32_t kBlockIdx = static_cast<uint32_t>(taskIdx / outputBlocks);
			const uint32_t inputKBlockIdx = TAIL_FIRST_PARTIAL && kBlocks > 1U ?
				(kBlockIdx + kBlocks - 1U) % kBlocks : kBlockIdx;
			const uint32_t mBlockIdx = static_cast<uint32_t>(outputBlockIdx % mBlocks);
			const uint32_t nBlockIdx = static_cast<uint32_t>(outputBlockIdx / mBlocks);
			const uint32_t mOffset = mBlockIdx * singleCoreM_;
			const uint32_t nOffset = nBlockIdx * singleCoreN_;
			const uint32_t curM = Min(singleCoreM_, m_ - mOffset);
			const uint32_t curN = Min(singleCoreN_, n_ - nOffset);
			StartPartial(mOffset, nOffset, inputKBlockIdx, curM, curN);
			if constexpr (FIRST_PARTIAL_INIT) {
				if (!separatePartials_) {
				if (kBlockIdx == 0U) {
					StorePartial(mOffset, nOffset, 0U);
				}
				CrossCoreSetFlag<0, PIPE_FIX>(SYNC_AIC_FLAG);
				CrossCoreWaitFlag(SYNC_AIC_FLAG);
				if (kBlockIdx != 0U) {
					StorePartial(mOffset, nOffset, 1U);
				}
				}
			} else {
				StorePartial(mOffset, nOffset, 1U);
			}
			CrossCoreSetFlag<0, PIPE_FIX>(SYNC_AIC_FLAG);
			CrossCoreWaitFlag(SYNC_AIC_FLAG);
			if constexpr (USE_PACKED_A || USE_PACKED_B) {
				NotifyEvent<PIPE_FIX>(EVENT_ID_CUBE_TO_VEC);
			} else if (separatePartials_ || static_cast<uint64_t>(blockIdx_) < outputBlocks) {
				NotifyEvent<PIPE_FIX>(EVENT_ID_CUBE_TO_VEC);
			}
			if constexpr (!HAND_PACKED_SPLIT_K) { mm_.End(); }
		}

		if ASCEND_IS_AIV {
			if constexpr (PRIVATE_PACKED_C) {
				SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
				WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
				PipeBarrier<PIPE_MTE3>();
				return;
			}
			if (separatePartials_) {
				WaitEvent(EVENT_ID_CUBE_TO_VEC);
				ReduceAndStorePartials();
				return;
			}
			if constexpr (USE_PACKED_A || USE_PACKED_B) {
				WaitEvent(EVENT_ID_CUBE_TO_VEC);
				ScaleAndStorePackedParallel();
				return;
			}
			if (static_cast<uint64_t>(blockIdx_) >= outputBlocks) {
				return;
			}
			WaitEvent(EVENT_ID_CUBE_TO_VEC);
			const uint32_t mBlockIdx = static_cast<uint32_t>(static_cast<uint64_t>(blockIdx_) % mBlocks);
			const uint32_t nBlockIdx = static_cast<uint32_t>(static_cast<uint64_t>(blockIdx_) / mBlocks);
			const uint32_t mOffset = mBlockIdx * singleCoreM_;
			const uint32_t nOffset = nBlockIdx * singleCoreN_;
			const uint32_t curM = Min(singleCoreM_, m_ - mOffset);
			const uint32_t curN = Min(singleCoreN_, n_ - nOffset);
			if constexpr (DUAL_AIV_POST) {
				const uint32_t taskRatio = static_cast<uint32_t>(GetTaskRation());
				const uint32_t rowsPerSubBlock = CeilDiv(curM, taskRatio);
				const uint32_t localMOffset = static_cast<uint32_t>(GetSubBlockIdx()) * rowsPerSubBlock;
				if (localMOffset < curM) {
					ScaleAndStoreBatched(mOffset + localMOffset, nOffset,
						Min(rowsPerSubBlock, curM - localMOffset), curN);
				}
			} else {
				ScaleAndStore(mOffset, nOffset, curM, curN);
			}
		}
	}

	__aicore__ inline GM_ADDR PartialWorkspace() const
	{
		return reinterpret_cast<GM_ADDR>(const_cast<__gm__ int32_t*>(mmOutGm_.GetPhyAddr()));
	}

	__aicore__ inline uint32_t PartialStride() const { return OutputStride(); }

private:
	__aicore__ inline void ClearOutput()
	{
		const uint64_t totalElems = AlignUp64(static_cast<uint64_t>(m_) * OutputStride(), FP32_BLOCK_ELEMS);
		const uint64_t clearElemsPerCore = AlignUp64(
			CeilDiv64(totalElems, usedCoreNum_), FP32_BLOCK_ELEMS);
		uint64_t clearOffset = static_cast<uint64_t>(blockIdx_) * clearElemsPerCore;
		if (clearOffset >= totalElems) {
			return;
		}

		LocalTensor<int32_t> clearLocal = clearBuf_.Get<int32_t>();
		InitConstValue(clearLocal, {1, CLEAR_BUFFER_BLOCKS, 0, 0U});
		uint64_t remainingElems = Min64(clearElemsPerCore, totalElems - clearOffset);
		while (remainingElems > 0U) {
			const uint16_t copyBlocks = static_cast<uint16_t>(Min64(
				CLEAR_BUFFER_BLOCKS, remainingElems / FP32_BLOCK_ELEMS));
			DataCopyParams copyParams{1, copyBlocks, 0, 0};
			DataCopy(mmOutGm_[clearOffset], clearLocal, copyParams);
			const uint64_t copiedElems = static_cast<uint64_t>(copyBlocks) * FP32_BLOCK_ELEMS;
			clearOffset += copiedElems;
			remainingElems -= copiedElems;
		}
	}

	__aicore__ inline void StartPartial(
		uint32_t globalMOffset,
		uint32_t globalNOffset,
		uint32_t kBlockIdx,
		uint32_t curM,
		uint32_t curN)
	{
		uint32_t kOffset = kBlockIdx * singleCoreK_;
		uint32_t curK = Min(singleCoreK_, k_ - kOffset);
		const bool useNzRing = UseNzRing();
		if (useNzRing || UseAligned64RingK() || (USE_WIDE_A_NZ && NZ_STAGE_B && !RING_NZ_B && NZ_RING_SLOTS == 0U && UseFullNzB())) {
			NzRingKRange(kBlockIdx, kOffset, curK);
		}
		if constexpr (HAND_PACKED_SPLIT_K) {
			const bool retainedPaddedB = UseRetainedPaddedB();
			const bool useAtomicOut = (PRIVATE_PACKED_C && ATOMIC_PLANES > 0U) ? true : !separatePartials_;
			const uint16_t readyStoreFlag = (PRIVATE_PACKED_C && ATOMIC_PLANES > 0U) ? ZERO_AIC_FLAG : 0U;
			if constexpr (PRIVATE_PACKED_C && ATOMIC_PLANES > 0U && (ZERO_AIC_FLAG == 2U || ZERO_AIC_FLAG == 6U)) {
				constexpr uint32_t CLEAR_ELEMS = 2560U;
				const uint64_t totalBlocks = (static_cast<uint64_t>(m_) * OutputStride() * OutputPlaneCount() + 7ULL) / 8ULL;
				const uint64_t begin = (static_cast<uint64_t>(blockIdx_) * totalBlocks / usedCoreNum_) * 8ULL;
				const uint64_t end = (static_cast<uint64_t>(blockIdx_ + 1U) * totalBlocks / usedCoreNum_) * 8ULL;
				if (begin < end) {
					LocalTensor<int32_t> clearLocal(TPosition::TSCM, 460800U, CLEAR_ELEMS);
					const uint16_t initBlks = static_cast<uint16_t>(Min(static_cast<uint32_t>((end - begin) / 8ULL), CLEAR_ELEMS / 8U));
					InitConstValue(clearLocal, {1U, initBlks, 0U, 0U});
					SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID7);
					WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID7);
					for (uint64_t off = begin; off < end; off += CLEAR_ELEMS) {
						const uint16_t blks = static_cast<uint16_t>(Min(static_cast<uint32_t>((end - off) / 8ULL), CLEAR_ELEMS / 8U));
						DataCopyParams cp{1U, blks, 0U, 0U};
						DataCopy(mmOutGm_[off], clearLocal, cp);
					}
				}
				CrossCoreSetFlag<0, PIPE_MTE3>(ZERO_AIC_FLAG);
			}
			QuantBatchMatMulV3SplitKMmad<TRANS_X1, TRANS_X2, HAND_M_CAP, HAND_N_CAP,
				HAND_SINGLE_COLUMN, NZ_STAGE_B, FT_FULL_RAW_B> backend;
			auto a = x1Gm_[GetAOffset(globalMOffset, kOffset)];
			auto b = x2Gm_[GetBOffset(globalNOffset, kOffset)];
			uint32_t aStride = TRANS_X1 ? m_ : k_;
			uint32_t bStride = TRANS_X2 ? k_ : n_;
			if constexpr (USE_PACKED_A) {
				if (!directWideA_) {
				a = aPackedGm_[static_cast<uint64_t>(kBlockIdx) * m_ * singleCoreK_ +
					static_cast<uint64_t>(globalMOffset) * singleCoreK_];
				aStride = singleCoreK_;
				if (UseStagedPack()) { aStride = QBM_SPLIT_PACK_STAGE_K; }
				}
			}
			if constexpr (USE_PACKED_B) {
				const uint32_t nBlocks = CeilDiv(n_, singleCoreN_);
				b = packedBGm_[(static_cast<uint64_t>(kBlockIdx) * nBlocks +
					globalNOffset / singleCoreN_) * PackedBPanelN() * singleCoreK_];
				bStride = singleCoreK_;
			} else if constexpr (TRANS_X2 && !HAND_SINGLE_COLUMN && !FT_FULL_RAW_B) {
				b = transposedBKSplitGm_[static_cast<uint64_t>(kBlockIdx) * n_ * singleCoreK_ +
					static_cast<uint64_t>(globalNOffset) * singleCoreK_];
				bStride = singleCoreK_;
			} else if (PaddedRowMajorBStride() != 0U) {
				if (useNzRing) {
					b = paddedRowMajorBGm_[static_cast<uint64_t>(kBlockIdx) * NZ_RING_SLOTS *
						NzStageK() * PaddedRowMajorBStride() + globalNOffset];
				} else if (UseAligned64RingK()) {
					const uint64_t coreStride = 2048UL * PaddedRowMajorBStride() + 4096UL;
					b = paddedRowMajorBGm_[static_cast<uint64_t>(kBlockIdx) * coreStride + globalNOffset];
				} else {
					b = paddedRowMajorBGm_[static_cast<uint64_t>(kOffset) * PaddedRowMajorBStride() + globalNOffset];
				}
				bStride = PaddedRowMajorBStride();
			}
			const uint64_t partialSlot = (PRIVATE_PACKED_C && ATOMIC_PLANES > 0U) ?
				static_cast<uint64_t>(kBlockIdx % OutputPlaneCount()) :
				(separatePartials_ ? static_cast<uint64_t>(kBlockIdx) : 0UL);
			auto partial = mmOutGm_[partialSlot * m_ * OutputStride() +
				static_cast<uint64_t>(globalMOffset) * OutputStride() + globalNOffset];
			if constexpr (USE_WIDE_A_NZ && NZ_STAGE_B && !RING_NZ_B && (NZ_RING_SLOTS == 0U || (NZ_RING_SLOTS >= 2U && NZ_RING_SLOTS <= 3U))) {
				if ((NZ_RING_SLOTS == 0U ? UseFullNzB() : useNzRing) && curM <= 64U && bStride <= 224U && (bStride % 32U == 0U) &&
					curK >= 32U && curK <= 3584U && (curK % 4U == 0U) &&
					(k_ % 4U == 0U) && (k_ / 4U <= 65535U)) {
					QbmNzRingResidentA512Engine<NZ_RING_SLOTS> nzRingResA;
					nzRingResA.Compute(a, b, partial, curM, bStride, curK, aStride, OutputStride(),
						useAtomicOut, readyStoreFlag);
					return;
				}
			}
			if constexpr (PRIVATE_PACKED_C && ATOMIC_PLANES > 0U && (ZERO_AIC_FLAG == 2U || ZERO_AIC_FLAG == 6U)) {
				SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID7);
				WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID7);
			}
			if constexpr (USE_WIDE_A_NZ && NZ_STAGE_B && RING_NZ_B) {
				if (UseAligned64RingK() && curM <= 64U && bStride <= 224U && (bStride % 32U == 0U) &&
					curK >= 4U && (curK % 4U == 0U) && (k_ % 4U == 0U) && (k_ / 4U <= 65535U)) {
					QbmNzStageWideAEngine<0U> nzWideA;
					nzWideA.Compute(a, b, partial, curM, bStride, curK, aStride, OutputStride(),
						useAtomicOut, readyStoreFlag);
					return;
				}
			}
			if constexpr (PRIVATE_PACKED_C && !NZ_STAGE_B && HAND_M_CAP > 128U && HAND_N_CAP <= 128U) {
				if (retainedPaddedB && curM <= 224U && bStride == 64U) {
					QuantBatchMatMulV3SplitKMmad<false, false, 224U, 64U,
						false, false, false, false, false, true> wideA;
					wideA.Compute(a, b, partial, curM, bStride, curK, aStride, bStride, OutputStride(),
						false, false, true, useAtomicOut, true, false, 0U, 0U, true, true,
						QBM_SPLIT_PACK_STAGE_K, readyStoreFlag, 0U,
						static_cast<uint64_t>(m_) * k_ >= 16UL * 1024UL * 1024UL);
					return;
				}
			}
			backend.Compute(a, b, partial,
				curM, HAND_SINGLE_COLUMN ? 16U :
					(PaddedRowMajorBStride() != 0U ? PaddedRowMajorBStride() :
						(PaddedTransposedBN() != 0U ? PaddedTransposedBN() : curN)),
				curK, aStride, bStride, OutputStride(), FIRST_PARTIAL_INIT && !separatePartials_,
				UseStagedPack() && !UseFullNzB() && !retainedPaddedB,
				USE_PACKED_B || PaddedRowMajorBStride() != 0U, useAtomicOut, directWideA_,
				false, 0U, NZ_STAGE_B ? (UseFullNzB() ? 8U : 0U) : EVENT_ID_PACK_A_TO_CUBE,
				retainedPaddedB, PRIVATE_PACKED_C,
				UseFullNzB() ? NzStageK() : QBM_SPLIT_PACK_STAGE_K, readyStoreFlag,
				useNzRing ? NZ_RING_SLOTS : 0U);
			return;
		}
		const uint32_t orgKa = TRANS_X1 ? curK : k_;
		const uint32_t orgKb = USE_PACKED_B || TransposedBKSplitBytes() != 0U ?
			singleCoreK_ : (TRANS_X2 ? k_ : curK);
		const uint32_t orgM = PAD_NARROW_TRANS_A_INPUTS && m_ == DATA_COPY_BLOCK_BYTES ?
			NARROW_PAD_ROW_BYTES : m_;
		const uint32_t orgN = PAD_NARROW_TRANS_A_INPUTS && n_ == DATA_COPY_BLOCK_BYTES ?
			NARROW_PAD_ROW_BYTES : n_;
		if constexpr (USE_PACKED_A) {
			mm_.SetOrgShape(m_, PaddedRowMajorBStride() != 0U ? PaddedRowMajorBStride() : n_,
				singleCoreK_, orgKb, OutputStride());
		} else {
			mm_.SetOrgShape(orgM, PaddedTransposedBN() != 0U ? PaddedTransposedBN() : orgN,
				orgKa, orgKb, OutputStride());
		}
		mm_.SetSingleShape(curM, PaddedRowMajorBStride() != 0U ? PaddedRowMajorBStride() :
			(PaddedTransposedBN() != 0U ? PaddedTransposedBN() : curN), curK);
		if constexpr (USE_PACKED_A) {
			const uint64_t aOffset = static_cast<uint64_t>(kBlockIdx) * m_ * singleCoreK_ +
				static_cast<uint64_t>(globalMOffset) * singleCoreK_;
			mm_.SetTensorA(aPackedGm_[aOffset], false);
		} else if constexpr (PAD_NARROW_TRANS_A_INPUTS) {
			if (m_ == DATA_COPY_BLOCK_BYTES) {
				const uint64_t aOffset = static_cast<uint64_t>(kBlockIdx) * singleCoreK_ *
					NARROW_PAD_ROW_BYTES + globalMOffset;
				mm_.SetTensorA(narrowPackedAGm_[aOffset], TRANS_X1);
			} else {
				mm_.SetTensorA(x1Gm_[GetAOffset(globalMOffset, kOffset)], TRANS_X1);
			}
		} else {
			mm_.SetTensorA(x1Gm_[GetAOffset(globalMOffset, kOffset)], TRANS_X1);
		}
		if (TransposedBKSplitBytes() != 0U) {
			const uint64_t bOffset = static_cast<uint64_t>(kBlockIdx) * n_ * singleCoreK_ +
				static_cast<uint64_t>(globalNOffset) * singleCoreK_;
			mm_.SetTensorB(transposedBKSplitGm_[bOffset], true);
		} else if (PaddedRowMajorBStride() != 0U) {
			mm_.SetTensorB(paddedRowMajorBGm_[static_cast<uint64_t>(kOffset) *
				PaddedRowMajorBStride() + globalNOffset], false);
		} else if constexpr (USE_PACKED_B) {
			const uint32_t nBlocks = CeilDiv(n_, singleCoreN_);
			const uint32_t nBlockIdx = globalNOffset / singleCoreN_;
			const uint64_t packedBOffset =
				(static_cast<uint64_t>(kBlockIdx) * nBlocks + nBlockIdx) * PackedBPanelN() * singleCoreK_;
			mm_.SetTensorB(packedBGm_[packedBOffset], TRANS_X2);
		} else if constexpr (PAD_NARROW_TRANS_A_INPUTS) {
			if (n_ == DATA_COPY_BLOCK_BYTES) {
				const uint64_t bOffset = static_cast<uint64_t>(kBlockIdx) * singleCoreK_ *
					NARROW_PAD_ROW_BYTES + globalNOffset;
				mm_.SetTensorB(narrowPackedBGm_[bOffset], TRANS_X2);
			} else {
				mm_.SetTensorB(x2Gm_[GetBOffset(globalNOffset, kOffset)], TRANS_X2);
			}
		} else {
			mm_.SetTensorB(x2Gm_[GetBOffset(globalNOffset, kOffset)], TRANS_X2);
		}
		SetAtomicNone();
		mm_.Iterate();
	}

	__aicore__ inline void StorePartial(
		uint32_t globalMOffset,
		uint32_t globalNOffset,
		uint8_t enAtomic)
	{
		if constexpr (HAND_PACKED_SPLIT_K && FIRST_PARTIAL_INIT) {
			QuantBatchMatMulV3SplitKMmad<TRANS_X1, TRANS_X2, HAND_M_CAP, HAND_N_CAP> backend;
			backend.Store(mmOutGm_[static_cast<uint64_t>(globalMOffset) * n_ + globalNOffset],
				Min(singleCoreM_, m_ - globalMOffset), Min(singleCoreN_, n_ - globalNOffset),
				n_, enAtomic != 0U);
		} else if constexpr (!HAND_PACKED_SPLIT_K) {
		const uint64_t outputOffset = static_cast<uint64_t>(globalMOffset) * OutputStride() + globalNOffset;
		mm_.GetTensorC(mmOutGm_[outputOffset], enAtomic);
		SetAtomicNone();
		}
	}

	__aicore__ inline void PackNarrowInputsLocalKSplit()
	{
		if (m_ == DATA_COPY_BLOCK_BYTES) {
			PackNarrowInputLocalKSplit(true);
		}
		if (n_ == DATA_COPY_BLOCK_BYTES) {
			PackNarrowInputLocalKSplit(false);
		}
	}

	__aicore__ inline void PackNarrowInputLocalKSplit(bool packA)
	{
		const uint32_t sourceRowBytes = packA ? m_ : n_;
		const uint32_t kBlockIdx = blockIdx_;
		const uint32_t kBlockOffset = kBlockIdx * singleCoreK_;
		const uint32_t curK = Min(singleCoreK_, k_ - kBlockOffset);
		const uint32_t tileCount = CeilDiv(curK, NARROW_PACK_ROWS_PER_TILE);
		const uint32_t taskRatio = static_cast<uint32_t>(GetTaskRation());
		LocalTensor<int8_t> packLocals[2] = {
			vecQueSrc_.AllocTensor<int8_t>(), vecFp32Tmp_.Get<int8_t>()};
		bool slotUsed[2] = {false, false};
		uint32_t localLoop = 0U;
		for (uint32_t tileIdx = subBlockIdx_; tileIdx < tileCount;
			tileIdx += taskRatio, ++localLoop) {
			const uint32_t slot = localLoop & 1U;
			const event_t slotEvent = static_cast<event_t>(slot);
			if (slotUsed[slot]) {
				WaitFlag<HardEvent::MTE3_MTE2>(slotEvent);
			}
			const uint32_t localRowOffset = tileIdx * NARROW_PACK_ROWS_PER_TILE;
			const uint32_t curRows = Min(NARROW_PACK_ROWS_PER_TILE, curK - localRowOffset);
			const uint64_t globalRowOffset = static_cast<uint64_t>(kBlockOffset) + localRowOffset;
			auto packLocalUint16 = packLocals[slot].template ReinterpretCast<uint16_t>();
			InitConstValueParams<uint16_t> zeroParams{
				1U, static_cast<uint16_t>(curRows * NARROW_PAD_ROW_BYTES / DATA_COPY_BLOCK_BYTES),
				0U, 0U};
			InitConstValue(packLocalUint16, zeroParams);
			DataCopyParams copyInParams{
				static_cast<uint16_t>(curRows), 1U, 0U, 1U};
			if (packA) {
				DataCopy(packLocals[slot], x1Gm_[globalRowOffset * sourceRowBytes], copyInParams);
			} else {
				DataCopy(packLocals[slot], x2Gm_[globalRowOffset * sourceRowBytes], copyInParams);
			}
			SetFlag<HardEvent::MTE2_MTE3>(slotEvent);
			WaitFlag<HardEvent::MTE2_MTE3>(slotEvent);
			const uint64_t panelOffset = static_cast<uint64_t>(kBlockIdx) * singleCoreK_ *
				NARROW_PAD_ROW_BYTES;
			const uint64_t dstOffset = panelOffset +
				static_cast<uint64_t>(localRowOffset) * NARROW_PAD_ROW_BYTES;
			DataCopyExtParams copyOutParams{
				static_cast<uint16_t>(curRows), NARROW_PAD_ROW_BYTES, 0U, 0U, 0U};
			if (packA) {
				DataCopyPad(narrowPackedAGm_[dstOffset], packLocals[slot], copyOutParams);
			} else {
				DataCopyPad(narrowPackedBGm_[dstOffset], packLocals[slot], copyOutParams);
			}
			SetFlag<HardEvent::MTE3_MTE2>(slotEvent);
			slotUsed[slot] = true;
		}
		for (uint32_t slot = 0U; slot < 2U; ++slot) {
			if (slotUsed[slot]) {
				WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));
			}
		}
		vecQueSrc_.FreeTensor<int8_t>(packLocals[0]);
	}

	__aicore__ inline LocalTensor<int8_t> PackAStorage()
	{
		if constexpr (PRIVATE_PACKED_C) {
			if (pipe_ == nullptr) {
				return LocalTensor<int8_t>(TPosition::VECCALC, 0U,
					NZ_STAGE_B ? 184U * 1024U : 144U * 1024U);
			}
		}
		return packABuf_.Get<int8_t>();
	}

	__aicore__ inline LocalTensor<int32_t> PartialReduceStorage()
	{
		if constexpr (PRIVATE_PACKED_C) {
			if (pipe_ == nullptr) {
				return LocalTensor<int32_t>(TPosition::VECCALC, 144U * 1024U,
					48U * 1024U / sizeof(int32_t));
			}
		}
		return partialReduceBuf_.Get<int32_t>();
	}

	__aicore__ inline bool UseLargePaddedBTile() const
	{
		if constexpr (HAND_M_CAP <= 128U || HAND_N_CAP > 128U) { return false; }
		return directWideA_ && UseStagedPack() && UseBatchedPackedPost() &&
			paddedRowMajorBStride_ <= 128U && n_ % 8U == 0U;
	}

	__aicore__ inline void BuildPaddedBOffsets()
	{
		SetFlag<HardEvent::MTE3_S>(EVENT_ID3);
		WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
		constexpr uint32_t SLOT_BYTES = 32U * 1024U;
		LocalTensor<int8_t> storage = PackAStorage();
		auto offsets = UseLargePaddedBTile() ? PartialReduceStorage() :
			storage.template ReinterpretCast<int32_t>();
		const uint32_t words = SLOT_BYTES / sizeof(uint32_t);
		const uint32_t wordsPerRow = paddedRowMajorBStride_ / sizeof(uint32_t);
		const uint32_t validWords = n_ / sizeof(uint32_t);
		for (uint32_t i = 0U; i < 64U; ++i) {
			offsets.SetValue(i, static_cast<int32_t>((i / wordsPerRow) * n_ +
				Min(i % wordsPerRow, validWords - 1U) * sizeof(uint32_t)));
		}
		const uint32_t step = (64U / wordsPerRow) * n_;
		if constexpr (HAND_M_CAP <= 128U || HAND_N_CAP > 128U) {
			SetFlag<HardEvent::S_V>(EVENT_ID2);
			WaitFlag<HardEvent::S_V>(EVENT_ID2);
			for (uint32_t block = 1U; block < words / 64U; ++block) {
				Adds(offsets[block * 64U], offsets, static_cast<int32_t>(block * step), 64U);
			}
			PipeBarrier<PIPE_V>();
		} else {
			constexpr uint32_t blocks = SLOT_BYTES / sizeof(uint32_t) / 64U;
			auto blockSteps = storage[SLOT_BYTES].template ReinterpretCast<int32_t>();
			auto broadcast = blockSteps[blocks];
			for (uint32_t b = 0U; b < blocks; ++b) {
				blockSteps.SetValue(b, static_cast<int32_t>(b * step));
			}
			SetFlag<HardEvent::S_V>(EVENT_ID2);
			WaitFlag<HardEvent::S_V>(EVENT_ID2);
			Brcb(broadcast, blockSteps, blocks / 8U, {1, 8});
			PipeBarrier<PIPE_V>();
			BinaryRepeatParams rp{1, 1, 0, 8, 0, 1};
			Add(offsets[64U], offsets, broadcast[8U], 64U, static_cast<uint8_t>(blocks - 1U), rp);
			PipeBarrier<PIPE_V>();
		}
		PipeBarrier<PIPE_ALL>();
	}

	__aicore__ inline void PackPaddedBTranspose(bool localKSplit,
		uint32_t innerOffset, uint32_t innerRows)
	{
		constexpr uint32_t SLOT_BYTES = 32U * 1024U;
		const uint32_t ratio = static_cast<uint32_t>(GetTaskRation());
		const uint32_t firstRow = (localKSplit ? blockIdx_ * singleCoreK_ : 0U) + innerOffset;
		const uint32_t firstPackedRow = UseFullNzB() ? firstRow :
			(UseStagedPack() ? blockIdx_ * singleCoreK_ +
				((innerOffset / QBM_SPLIT_PACK_STAGE_K) & 1U) * QBM_SPLIT_PACK_STAGE_K : firstRow);
		const uint32_t rowCount = innerRows != 0U ? innerRows :
			(localKSplit ? Min(singleCoreK_, k_ - firstRow) : k_);
		const uint32_t worker = localKSplit ? subBlockIdx_ : static_cast<uint32_t>(GetBlockIdx());
		const uint32_t workers = localKSplit ? ratio : usedCoreNum_ * ratio;
		const bool compactWide = paddedRowMajorBStride_ > 128U && paddedRowMajorBStride_ < 256U;
		const uint32_t tileRows = compactWide ? 256U : Min(256U, SLOT_BYTES / paddedRowMajorBStride_);
		const uint32_t groupRows = tileRows / 16U;
		const uint32_t outputGroupBytes = groupRows * paddedRowMajorBStride_ + 32U;
		const uint32_t width = n_ / 2U;
		const uint32_t outputWidth = paddedRowMajorBStride_ / 2U;
		const uint32_t transCols = width * groupRows;
		auto storage = PackAStorage();
		auto source = storage[compactWide ? 0U : SLOT_BYTES];
		auto transposed = storage[NZ_STAGE_B ? 128U * 1024U :
			(compactWide ? 56U * 1024U : 2U * SLOT_BYTES)];
		auto padded = storage[compactWide ? 112U * 1024U : 3U * SLOT_BYTES];
		uint64_t srcList[16], dstList[16];
		const uint32_t tiles = CeilDiv(rowCount, tileRows);
		const uint32_t localTiles = worker < tiles ? CeilDiv(tiles - worker, workers) : 0U;
		if constexpr (NZ_STAGE_B) {
			if (worker < tiles) {
				const uint32_t initSlot = nzBankCursor_;
				const event_t initEv = static_cast<event_t>(initSlot);
				if (nzBankPending_[initSlot]) {
					WaitFlag<HardEvent::MTE3_MTE2>(initEv);
					nzBankPending_[initSlot] = false;
				}
				const uint32_t first = worker * tileRows;
				const uint32_t curBytes = Min(tileRows, rowCount - first) * n_;
				const uint64_t srcOff = static_cast<uint64_t>(firstRow + first) * n_;
				if (srcOff % 32U == 0U && curBytes % 32U == 0U) {
					DataCopy(storage[initSlot * 64U * 1024U], x2Gm_[srcOff], curBytes);
				} else {
					DataCopyExtParams input{1U, curBytes, 0U, 0U, 0U};
					DataCopyPadExtParams<int8_t> inputPad{false, 0U, 0U, 0};
					DataCopyPad(storage[initSlot * 64U * 1024U], x2Gm_[srcOff], input, inputPad);
				}
				SetFlag<HardEvent::MTE2_V>(initEv);
			}
		}
		for (uint32_t tile = worker, local = 0U; tile < tiles; tile += workers, ++local) {
			const uint32_t row = tile * tileRows;
			const uint32_t rows = Min(tileRows, rowCount - row);
			uint32_t curSlot = 0U;
			if constexpr (NZ_STAGE_B) {
				curSlot = nzBankCursor_;
				nzBankCursor_ ^= 1U;
			}
			const event_t currentEvent = static_cast<event_t>(NZ_STAGE_B ? curSlot : 0U);
			if constexpr (NZ_STAGE_B) {
				source = storage[curSlot * 64U * 1024U];
				// The source dies after the first transpose. Reuse that bank
				// for NZ output, leaving one shared56KiB transpose scratch.
				padded = source;
				if (tile + workers < tiles) {
					const uint32_t nextSlot = curSlot ^ 1U;
					const event_t nextEvent = static_cast<event_t>(nextSlot);
					if (nzBankPending_[nextSlot]) {
						WaitFlag<HardEvent::MTE3_MTE2>(nextEvent);
						nzBankPending_[nextSlot] = false;
					}
					const uint32_t nextRow = (tile + workers) * tileRows;
					const uint32_t nextBytes = Min(tileRows, rowCount - nextRow) * n_;
					const uint64_t nextOff = static_cast<uint64_t>(firstRow + nextRow) * n_;
					if (nextOff % 32U == 0U && nextBytes % 32U == 0U) {
						DataCopy(storage[nextSlot * 64U * 1024U], x2Gm_[nextOff], nextBytes);
					} else {
						DataCopyExtParams input{1U, nextBytes, 0U, 0U, 0U};
						DataCopyPadExtParams<int8_t> inputPad{false, 0U, 0U, 0};
						DataCopyPad(storage[nextSlot * 64U * 1024U], x2Gm_[nextOff], input, inputPad);
					}
					SetFlag<HardEvent::MTE2_V>(nextEvent);
				}
			} else {
				DataCopyExtParams input{1U, rows * n_, 0U, 0U, 0U};
				DataCopyPadExtParams<int8_t> inputPad{false, 0U, 0U, 0};
				DataCopyPad(source, x2Gm_[static_cast<uint64_t>(firstRow + row) * n_], input, inputPad);
				SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
			}
			WaitFlag<HardEvent::MTE2_V>(currentEvent);
			for (uint32_t j = 0U; j < 16U; ++j) {
				srcList[j] = (uint64_t)source.GetPhyAddr() + j * transCols * 2U;
				dstList[j] = (uint64_t)transposed.GetPhyAddr() + j * 32U;
			}
			TransDataTo5HDParams first{false, false,
				static_cast<uint8_t>(transCols / 16U), 16U, 1U};
			TransDataTo5HD<uint16_t>(dstList, srcList, first);
			PipeBarrier<PIPE_V>();
			// Preserve a 32B gap between row groups to avoid UB bank conflicts.
			// The NZ variant fuses the original padding with the final layout.
			for (uint32_t col = 0U; col < CeilDiv(width, 16U); ++col) {
				for (uint32_t j = 0U; j < 16U; ++j) {
					srcList[j] = (uint64_t)transposed.GetPhyAddr() + (col * 256U + j * 16U) * 2U;
					if constexpr (NZ_STAGE_B) {
						dstList[j] = (uint64_t)padded.GetPhyAddr() +
							col * (tileRows + 16U) * 32U + j * (groupRows + 1U) * 32U;
					} else {
						dstList[j] = (uint64_t)padded.GetPhyAddr() + col * 32U + j * outputGroupBytes;
					}
				}
				TransDataTo5HDParams second{false, false, static_cast<uint8_t>(groupRows),
					static_cast<uint16_t>(NZ_STAGE_B ? 1U : outputWidth / 16U),
					static_cast<uint16_t>(width)};
				TransDataTo5HD<uint16_t>(dstList, srcList, second);
			}
			SetFlag<HardEvent::V_MTE3>(currentEvent);
			WaitFlag<HardEvent::V_MTE3>(currentEvent);
			const uint32_t fullGroups = rows / groupRows;
			const uint64_t destination = static_cast<uint64_t>(firstPackedRow + row) * paddedRowMajorBStride_;
			if constexpr (NZ_STAGE_B) {
				if (rows == tileRows) {
					DataCopyParams output{static_cast<uint16_t>(paddedRowMajorBStride_ / 32U * 16U),
						static_cast<uint16_t>(groupRows), 1U, 0U};
					DataCopy(paddedRowMajorBGm_[destination], padded, output);
				} else {
					for (uint32_t col = 0U; col < paddedRowMajorBStride_ / 32U; ++col) {
						const uint64_t dst = destination + col * tileRows * 32U;
						const uint32_t src = col * (tileRows + 16U) * 32U;
						if (fullGroups != 0U) {
							DataCopyParams output{static_cast<uint16_t>(fullGroups),
								static_cast<uint16_t>(groupRows), 1U, 0U};
							DataCopy(paddedRowMajorBGm_[dst], padded[src], output);
						}
						if (rows % groupRows != 0U) {
							DataCopy(paddedRowMajorBGm_[dst + fullGroups * groupRows * 32U],
								padded[src + fullGroups * (groupRows + 1U) * 32U],
								rows % groupRows * 32U);
						}
					}
				}
			} else {
				if (fullGroups != 0U) {
					DataCopyParams output{static_cast<uint16_t>(fullGroups),
						static_cast<uint16_t>(groupRows * paddedRowMajorBStride_ / 32U), 1U, 0U};
					DataCopy(paddedRowMajorBGm_[destination], padded, output);
				}
				if (rows % groupRows != 0U) {
					DataCopy(paddedRowMajorBGm_[destination + fullGroups * groupRows * paddedRowMajorBStride_],
						padded[fullGroups * outputGroupBytes], rows % groupRows * paddedRowMajorBStride_);
				}
			}
			SetFlag<HardEvent::MTE3_MTE2>(currentEvent);
			if constexpr (NZ_STAGE_B) { nzBankPending_[curSlot] = true; }
			if constexpr (!NZ_STAGE_B) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); }
		}
	}

	__aicore__ inline void CopyPaddedBRows(LocalTensor<int8_t>& storage, uint32_t slot,
		uint32_t firstRow, uint32_t rowCount, uint32_t rowsPerGather, uint32_t tIdx)
	{
		constexpr uint32_t SLOT_BYTES = 32U * 1024U;
		const uint32_t r = tIdx * rowsPerGather;
		const uint32_t curRows = Min(rowsPerGather, rowCount - r);
		const uint32_t curBytes = curRows * n_;
		const uint64_t srcOff = static_cast<uint64_t>(firstRow + r) * n_;
		auto dst = storage[slot * SLOT_BYTES];
		if (srcOff % 32U == 0U && curBytes % 32U == 0U) {
			DataCopy(dst, x2Gm_[srcOff], curBytes);
		} else {
			DataCopyExtParams input{1U, curBytes, 0U, 0U, 0U};
			DataCopyPadExtParams<int8_t> padding{false, 0U, 0U, 0};
			DataCopyPad(dst, x2Gm_[srcOff], input, padding);
		}
		SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
	}

	__aicore__ inline void PackPaddedRowMajorB(bool localKSplit,
		uint32_t innerOffset = 0U, uint32_t innerRows = 0U, bool reuseIndices = false)
	{
		if (n_ > 128U && n_ % 8U == 0U) {
			PackPaddedBTranspose(localKSplit, innerOffset, innerRows);
			return;
		}
		if (!reuseIndices) { BuildPaddedBOffsets(); }
		const uint32_t ratio = static_cast<uint32_t>(GetTaskRation());
		const uint32_t firstRow = (localKSplit ? blockIdx_ * singleCoreK_ : 0U) + innerOffset;
		const uint32_t firstPackedRow = UseStagedPack() && !UseRetainedPaddedB() ? blockIdx_ * singleCoreK_ +
			((innerOffset / QBM_SPLIT_PACK_STAGE_K) & 1U) * QBM_SPLIT_PACK_STAGE_K : firstRow;
		const uint32_t rowCount = innerRows != 0U ? innerRows :
			(localKSplit ? Min(singleCoreK_, k_ - firstRow) : k_);
		const uint32_t worker = localKSplit ? subBlockIdx_ : static_cast<uint32_t>(GetBlockIdx());
		const uint32_t workers = localKSplit ? ratio : usedCoreNum_ * ratio;
		constexpr uint32_t SLOT_BYTES = 32U * 1024U;
		const bool largeTile = UseLargePaddedBTile();
		const uint32_t rowsPerGather = SLOT_BYTES / paddedRowMajorBStride_;
		const uint32_t rowsPerTile = (largeTile ? 2U : 1U) * rowsPerGather;
		LocalTensor<int8_t> storage = PackAStorage();
		auto offsets = largeTile ? PartialReduceStorage() :
			storage.template ReinterpretCast<int32_t>();
		if constexpr (DB_PAD_B) {
			if (largeTile) {
				const uint32_t tiles = CeilDiv(rowCount, rowsPerGather);
				bool srcBusy[2] = {false, false};
				bool bufBusy[2] = {false, false};
				if (worker < tiles) {
					CopyPaddedBRows(storage, 0U, firstRow, rowCount, rowsPerGather, worker);
				}
				for (uint32_t tile = worker, iter = 0U; tile < tiles; tile += workers, ++iter) {
					const uint32_t slot = iter & 1U;
					const event_t ev = static_cast<event_t>(slot);
					if (tile + workers < tiles) {
						const uint32_t nextSlot = slot ^ 1U;
						const event_t nextEv = static_cast<event_t>(nextSlot);
						if (srcBusy[nextSlot]) {
							WaitFlag<HardEvent::V_MTE2>(nextEv);
							srcBusy[nextSlot] = false;
						}
						CopyPaddedBRows(storage, nextSlot, firstRow, rowCount, rowsPerGather, tile + workers);
					}
					const uint32_t row = tile * rowsPerGather;
					const uint32_t rows = Min(rowsPerGather, rowCount - row);
					auto source = storage[slot * SLOT_BYTES];
					auto buffer = storage[(2U + slot) * SLOT_BYTES];
					WaitFlag<HardEvent::MTE2_V>(ev);
					if (bufBusy[slot]) {
						WaitFlag<HardEvent::MTE3_V>(ev);
						bufBusy[slot] = false;
					}
					Gather(buffer.template ReinterpretCast<uint32_t>(),
						source.template ReinterpretCast<uint32_t>(),
						offsets.template ReinterpretCast<uint32_t>(), 0U,
						rows * paddedRowMajorBStride_ / 4U);
					SetFlag<HardEvent::V_MTE2>(ev);
					srcBusy[slot] = true;
					SetFlag<HardEvent::V_MTE3>(ev);
					WaitFlag<HardEvent::V_MTE3>(ev);
					DataCopyParams output{1U,
						static_cast<uint16_t>(rows * paddedRowMajorBStride_ / DATA_COPY_BLOCK_BYTES), 0U, 0U};
					DataCopy(paddedRowMajorBGm_[static_cast<uint64_t>(firstPackedRow + row) * paddedRowMajorBStride_],
						buffer, output);
					SetFlag<HardEvent::MTE3_V>(ev);
					bufBusy[slot] = true;
				}
				for (uint32_t s = 0U; s < 2U; ++s) {
					const event_t ev = static_cast<event_t>(s);
					if (srcBusy[s]) { WaitFlag<HardEvent::V_MTE2>(ev); }
					if (bufBusy[s]) { WaitFlag<HardEvent::MTE3_V>(ev); }
				}
				return;
			}
		}
		uint32_t iteration = 0U;
		for (uint32_t tile = worker; tile < CeilDiv(rowCount, rowsPerTile);
			tile += workers, ++iteration) {
			const uint32_t slot = iteration & 1U;
			const event_t event = static_cast<event_t>(slot);
			const uint32_t row = tile * rowsPerTile;
			const uint32_t rows = Min(rowsPerTile, rowCount - row);
			auto source = storage[largeTile ? 0U : SLOT_BYTES];
			auto buffer = storage[2U * SLOT_BYTES];
			const uint32_t curBytes = rows * n_;
			const uint64_t srcOff = static_cast<uint64_t>(firstRow + row) * n_;
			if (srcOff % 32U == 0U && curBytes % 32U == 0U) {
				DataCopy(source, x2Gm_[srcOff], curBytes);
			} else {
				DataCopyExtParams input{1U, curBytes, 0U, 0U, 0U};
				DataCopyPadExtParams<int8_t> padding{false, 0U, 0U, 0};
				DataCopyPad(source, x2Gm_[srcOff], input, padding);
			}
			SetFlag<HardEvent::MTE2_V>(event);
			WaitFlag<HardEvent::MTE2_V>(event);
			// Padding lanes duplicate the last valid word of their own row;
			// the original logical-N tail discards them after MMAD.
			if constexpr (HAND_M_CAP <= 128U || HAND_N_CAP > 128U) {
				Gather(buffer.template ReinterpretCast<uint32_t>(),
					source.template ReinterpretCast<uint32_t>(),
					offsets.template ReinterpretCast<uint32_t>(), 0U,
					rows * paddedRowMajorBStride_ / 4U);
			} else {
			for (uint32_t first = 0U; first < rows; first += rowsPerGather) {
				const uint32_t activeWords = Min(rowsPerGather, rows - first) * paddedRowMajorBStride_ / 4U;
				Gather(buffer[first * paddedRowMajorBStride_].template ReinterpretCast<uint32_t>(),
					source[first * n_].template ReinterpretCast<uint32_t>(),
					offsets.template ReinterpretCast<uint32_t>(), 0U, activeWords);
			}
			}
			PipeBarrier<PIPE_V>();
			SetFlag<HardEvent::V_MTE3>(event);
			WaitFlag<HardEvent::V_MTE3>(event);
			DataCopyParams output{1U,
				static_cast<uint16_t>(rows * paddedRowMajorBStride_ / DATA_COPY_BLOCK_BYTES), 0U, 0U};
			DataCopy(paddedRowMajorBGm_[static_cast<uint64_t>(firstPackedRow + row) * paddedRowMajorBStride_],
				buffer, output);
			SetFlag<HardEvent::MTE3_MTE2>(event);
			WaitFlag<HardEvent::MTE3_MTE2>(event);
		}
	}

	__aicore__ inline bool UseFullNzB() const
	{
		if constexpr (NZ_STAGE_B && !RING_NZ_B) {
			return UseStagedPack() && directWideA_ && (singleCoreK_ <= 3584U) &&
				(m_ <= 64U) && (n_ > 128U) && (n_ % 8U == 0U) &&
				(paddedRowMajorBStride_ > 128U) && (paddedRowMajorBStride_ <= 224U) &&
				(paddedRowMajorBStride_ % 32U == 0U) && (k_ <= usedCoreNum_ * 3584U) &&
				(k_ >= 32U * usedCoreNum_) && (k_ % 4U == 0U) && (k_ / 4U <= 65535U);
		}
		return false;
	}

	__aicore__ inline uint32_t NzStageK() const
	{
		if constexpr (NZ_STAGE_B) {
			return singleCoreK_ <= 4096U ? 512U : QBM_SPLIT_PACK_STAGE_K;
		}
		return QBM_SPLIT_PACK_STAGE_K;
	}

	__aicore__ inline bool UseNzRing() const
	{
		if constexpr (NZ_STAGE_B && !RING_NZ_B && NZ_RING_SLOTS >= 2U && NZ_RING_SLOTS <= 3U) {
			const bool compactWide = paddedRowMajorBStride_ > 128U && paddedRowMajorBStride_ < 256U;
			return UseFullNzB() && compactWide && (n_ > 128U && n_ % 8U == 0U) &&
				(NzStageK() == 512U) && (usedCoreNum_ > 1U) &&
				(static_cast<uint64_t>(NZ_RING_SLOTS) * NzStageK() <= static_cast<uint64_t>(singleCoreK_));
		}
		return false;
	}

	__aicore__ inline bool UseAligned64RingK() const
	{
		if constexpr (NZ_STAGE_B && RING_NZ_B && USE_WIDE_A_NZ) {
			const bool compactWide = paddedRowMajorBStride_ > 128U && paddedRowMajorBStride_ < 256U;
			return directWideA_ && compactWide && (n_ > 128U && n_ % 8U == 0U) &&
				(usedCoreNum_ > 1U) && (k_ / 64U >= usedCoreNum_) &&
				(static_cast<uint64_t>(usedCoreNum_) * (2048UL * paddedRowMajorBStride_ + 4096UL) <=
					static_cast<uint64_t>(k_) * paddedRowMajorBStride_);
		}
		return false;
	}

	__aicore__ inline void NzRingKRange(uint32_t kBlockIdx, uint32_t& firstK, uint32_t& countK) const
	{
		if (UseAligned64RingK()) {
			const uint32_t fullChunks = k_ / 64U;
			const uint32_t rem = k_ % 64U;
			const uint32_t base = fullChunks / usedCoreNum_;
			const uint32_t extra = fullChunks % usedCoreNum_;
			firstK = (kBlockIdx * base + (kBlockIdx < extra ? kBlockIdx : extra)) * 64U;
			countK = (base + (kBlockIdx < extra ? 1U : 0U)) * 64U +
				(kBlockIdx + 1U == usedCoreNum_ ? rem : 0U);
			return;
		}
		if ((UseNzRing() || (USE_WIDE_A_NZ && NZ_STAGE_B && !RING_NZ_B && NZ_RING_SLOTS == 0U && UseFullNzB())) && (k_ / 32U >= usedCoreNum_)) {
			const uint32_t fullChunks = k_ / 32U;
			const uint32_t rem = k_ % 32U;
			const uint32_t base = fullChunks / usedCoreNum_;
			const uint32_t extra = fullChunks % usedCoreNum_;
			firstK = (kBlockIdx * base + (kBlockIdx < extra ? kBlockIdx : extra)) * 32U;
			countK = (base + (kBlockIdx < extra ? 1U : 0U)) * 32U +
				(kBlockIdx + 1U == usedCoreNum_ ? rem : 0U);
			return;
		}
		firstK = kBlockIdx * singleCoreK_;
		countK = firstK < k_ ? Min(singleCoreK_, k_ - firstK) : 0U;
	}

	__aicore__ inline bool UseRetainedPaddedB() const
	{
		if constexpr (PRIVATE_PACKED_C && !NZ_STAGE_B && HAND_M_CAP > 128U && HAND_N_CAP <= 128U) {
			// A goes directly to L1. The existing padded B allocation covers
			// every K row, so each stage has its own destination.
			return UseStagedPack() && directWideA_ && PaddedRowMajorBStride() != 0U;
		}
		return false;
	}

	__aicore__ inline void PackStagedInputs()
	{
		constexpr uint32_t STAGE_K = QBM_SPLIT_PACK_STAGE_K;
		constexpr uint32_t SLOT_BYTES = 64U * 1024U;
		uint32_t firstK = blockIdx_ * singleCoreK_;
		uint32_t blockK = Min(singleCoreK_, k_ - firstK);
		if (UseAligned64RingK()) {
			NzRingKRange(blockIdx_, firstK, blockK);
		}
		if constexpr (NZ_STAGE_B) {
			if (UseFullNzB()) {
				// Retain every stage in the original complete workspace, or stream
				// through an L2-resident per-core ring when NZ_RING_SLOTS is set.
				const bool useNzRing = UseNzRing();
				if (useNzRing || (USE_WIDE_A_NZ && NZ_STAGE_B && !RING_NZ_B && NZ_RING_SLOTS == 0U)) {
					NzRingKRange(blockIdx_, firstK, blockK);
				}
				const uint32_t nzStageK = NzStageK();
				const uint32_t retainedStages = CeilDiv(blockK, nzStageK);
				const uint32_t ratio = static_cast<uint32_t>(GetTaskRation());
				const bool compactWide = paddedRowMajorBStride_ > 128U && paddedRowMajorBStride_ < 256U;
				if (compactWide && (n_ > 128U && n_ % 8U == 0U) &&
					(nzStageK == 256U * ratio) && (ratio == 2U)) {
					// Continuous zero-break double-buffered NZ packing across all stages:
					// sub0 handles even 256-row tiles, sub1 handles odd 256-row tiles;
					// each stage = 512 rows = 1 tile per subblock, so MTE2(tile+2) overlaps
					// 100% with V(tile) + MTE3(tile) without stalling at stage boundaries.
					constexpr uint32_t tileRows = 256U;
					constexpr uint32_t groupRows = 16U;
					const uint32_t width = n_ / 2U;
					const uint32_t transCols = width * groupRows;
					auto storage = PackAStorage();
					auto transposed = storage[128U * 1024U];
					uint64_t srcList[16], dstList[16];
					const uint32_t totalTiles = CeilDiv(blockK, tileRows);
					const uint32_t worker = subBlockIdx_;
					const uint64_t coreRingBase = useNzRing ?
						(static_cast<uint64_t>(blockIdx_) * NZ_RING_SLOTS * nzStageK * paddedRowMajorBStride_) : 0UL;
					uint32_t ringSlot = 0U;
					if (worker < totalTiles) {
						const uint32_t initSlot = nzBankCursor_;
						const event_t initEv = static_cast<event_t>(initSlot);
						if (nzBankPending_[initSlot]) {
							WaitFlag<HardEvent::MTE3_MTE2>(initEv);
							nzBankPending_[initSlot] = false;
						}
						const uint32_t r0 = worker * tileRows;
						const uint32_t curBytes = Min(tileRows, blockK - r0) * n_;
						const uint64_t srcOff = static_cast<uint64_t>(firstK + r0) * n_;
						if (srcOff % 32U == 0U && curBytes % 32U == 0U) {
							DataCopy(storage[initSlot * 64U * 1024U], x2Gm_[srcOff], curBytes);
						} else {
							DataCopyExtParams input{1U, curBytes, 0U, 0U, 0U};
							DataCopyPadExtParams<int8_t> inputPad{false, 0U, 0U, 0};
							DataCopyPad(storage[initSlot * 64U * 1024U], x2Gm_[srcOff], input, inputPad);
						}
						SetFlag<HardEvent::MTE2_V>(initEv);
					}
					for (uint32_t stage = 0U; stage < retainedStages; ++stage) {
						const uint32_t tile = stage * ratio + worker;
						if (tile < totalTiles) {
							const uint32_t row = tile * tileRows;
							const uint32_t rows = Min(tileRows, blockK - row);
							const uint32_t curSlot = nzBankCursor_;
							nzBankCursor_ ^= 1U;
							const event_t currentEvent = static_cast<event_t>(curSlot);
							auto source = storage[curSlot * 64U * 1024U];
							auto padded = source;
							if (tile + ratio < totalTiles) {
								const uint32_t nextSlot = curSlot ^ 1U;
								const event_t nextEvent = static_cast<event_t>(nextSlot);
								if (nzBankPending_[nextSlot]) {
									WaitFlag<HardEvent::MTE3_MTE2>(nextEvent);
									nzBankPending_[nextSlot] = false;
								}
								const uint32_t nextRow = (tile + ratio) * tileRows;
								const uint32_t nextBytes = Min(tileRows, blockK - nextRow) * n_;
								const uint64_t nextOff = static_cast<uint64_t>(firstK + nextRow) * n_;
								if (nextOff % 32U == 0U && nextBytes % 32U == 0U) {
									DataCopy(storage[nextSlot * 64U * 1024U], x2Gm_[nextOff], nextBytes);
								} else {
									DataCopyExtParams input{1U, nextBytes, 0U, 0U, 0U};
									DataCopyPadExtParams<int8_t> inputPad{false, 0U, 0U, 0};
									DataCopyPad(storage[nextSlot * 64U * 1024U], x2Gm_[nextOff], input, inputPad);
								}
								SetFlag<HardEvent::MTE2_V>(nextEvent);
							}
							WaitFlag<HardEvent::MTE2_V>(currentEvent);
							#pragma unroll
							for (uint32_t j = 0U; j < 16U; ++j) {
								srcList[j] = (uint64_t)source.GetPhyAddr() + j * transCols * 2U;
								dstList[j] = (uint64_t)transposed.GetPhyAddr() + j * 32U;
							}
							TransDataTo5HDParams first{false, false,
								static_cast<uint8_t>(transCols / 16U), 16U, 1U};
							TransDataTo5HD<uint16_t>(dstList, srcList, first);
							PipeBarrier<PIPE_V>();
							for (uint32_t col = 0U; col < CeilDiv(width, 16U); ++col) {
								#pragma unroll
								for (uint32_t j = 0U; j < 16U; ++j) {
									srcList[j] = (uint64_t)transposed.GetPhyAddr() + (col * 256U + j * 16U) * 2U;
									dstList[j] = (uint64_t)padded.GetPhyAddr() +
										col * (tileRows + 16U) * 32U + j * (groupRows + 1U) * 32U;
								}
								TransDataTo5HDParams second{false, false, static_cast<uint8_t>(groupRows),
									1U, static_cast<uint16_t>(width)};
								TransDataTo5HD<uint16_t>(dstList, srcList, second);
							}
							SetFlag<HardEvent::V_MTE3>(currentEvent);
							WaitFlag<HardEvent::V_MTE3>(currentEvent);
							if (useNzRing && stage >= NZ_RING_SLOTS) {
								WaitEvent(static_cast<uint16_t>(5U + ringSlot));
							}
							const uint32_t fullGroups = rows / groupRows;
							const uint64_t destination = useNzRing ?
								(coreRingBase + (static_cast<uint64_t>(ringSlot) * nzStageK +
									static_cast<uint64_t>(worker) * tileRows) * paddedRowMajorBStride_) :
								(static_cast<uint64_t>(firstK + row) * paddedRowMajorBStride_);
							if (rows == tileRows) {
								DataCopyParams output{static_cast<uint16_t>(paddedRowMajorBStride_ / 32U * 16U),
									static_cast<uint16_t>(groupRows), 1U, 0U};
								DataCopy(paddedRowMajorBGm_[destination], padded, output);
							} else {
								for (uint32_t col = 0U; col < paddedRowMajorBStride_ / 32U; ++col) {
									const uint64_t dst = destination + col * tileRows * 32U;
									const uint32_t src = col * (tileRows + 16U) * 32U;
									if (fullGroups != 0U) {
										DataCopyParams output{static_cast<uint16_t>(fullGroups),
											static_cast<uint16_t>(groupRows), 1U, 0U};
										DataCopy(paddedRowMajorBGm_[dst], padded[src], output);
									}
									if (rows % groupRows != 0U) {
										DataCopy(paddedRowMajorBGm_[dst + fullGroups * groupRows * 32U],
											padded[src + fullGroups * (groupRows + 1U) * 32U],
											rows % groupRows * 32U);
									}
								}
							}
							SetFlag<HardEvent::MTE3_MTE2>(currentEvent);
							nzBankPending_[curSlot] = true;
						} else if (useNzRing && stage >= NZ_RING_SLOTS) {
							WaitEvent(static_cast<uint16_t>(5U + ringSlot));
						}
						if (useNzRing) {
							NotifyEvent<PIPE_MTE3>(static_cast<uint16_t>(8U + ringSlot));
							ringSlot = (ringSlot + 1U == NZ_RING_SLOTS) ? 0U : (ringSlot + 1U);
						} else {
							NotifyEvent<PIPE_MTE3>(QbmNzBReadyFlag(stage));
						}
					}
				} else {
					for (uint32_t stage = 0U; stage < retainedStages; ++stage) {
						const uint32_t innerK = stage * nzStageK;
						PackPaddedBTranspose(true, innerK, Min(nzStageK, blockK - innerK));
						NotifyEvent<PIPE_MTE3>(QbmNzBReadyFlag(stage));
					}
				}
				for (uint32_t slot = 0U; slot < 2U; ++slot) {
					if (nzBankPending_[slot]) {
						WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));
						nzBankPending_[slot] = false;
					}
				}
				return;
			}
		}
		const uint32_t stages = CeilDiv(blockK, STAGE_K);
		const bool padB = PaddedRowMajorBStride() != 0U;
		if (padB && !(n_ > 128U && n_ % 8U == 0U)) { BuildPaddedBOffsets(); }
		if (UseRetainedPaddedB()) {
			for (uint32_t stage = 0U; stage < stages; ++stage) {
				const uint32_t innerK = stage * STAGE_K;
				PackPaddedRowMajorB(true, innerK, Min(STAGE_K, blockK - innerK), true);
				NotifyEvent<PIPE_MTE3>(QbmNzBReadyFlag(stage));
			}
			return;
		}
		if constexpr (NZ_STAGE_B && RING_NZ_B) {
			const uint32_t ratio = static_cast<uint32_t>(GetTaskRation());
			if (UseAligned64RingK() && (STAGE_K == 1024U) && (ratio == 2U)) {
				constexpr uint32_t tileRows = 256U;
				constexpr uint32_t groupRows = 16U;
				const uint32_t width = n_ / 2U;
				const uint32_t transCols = width * groupRows;
				const uint32_t colBlocks = CeilDiv(width, 16U);
				const uint64_t coreBase = static_cast<uint64_t>(blockIdx_) * (2048UL * paddedRowMajorBStride_ + 4096UL);
				const uint32_t stages512 = CeilDiv(blockK, 512U);
				auto storage = PackAStorage();
				auto transposed = storage[128U * 1024U];
				uint64_t src1[2][16], dst1[16];
				uint64_t src2[8][16], dst2[2][8][16];
				const uint64_t trBase = static_cast<uint64_t>(transposed.GetPhyAddr());
				#pragma unroll
				for (uint32_t j = 0U; j < 16U; ++j) {
					src1[0][j] = static_cast<uint64_t>(storage[0U].GetPhyAddr()) + j * transCols * 2U;
					src1[1][j] = static_cast<uint64_t>(storage[64U * 1024U].GetPhyAddr()) + j * transCols * 2U;
					dst1[j] = trBase + j * 32U;
				}
				for (uint32_t col = 0U; col < colBlocks; ++col) {
					#pragma unroll
					for (uint32_t j = 0U; j < 16U; ++j) {
						src2[col][j] = trBase + (col * 256U + j * 16U) * 2U;
						const uint32_t dOff = col * (tileRows + 16U) * 32U + j * (groupRows + 1U) * 32U;
						dst2[0][col][j] = static_cast<uint64_t>(storage[0U].GetPhyAddr()) + dOff;
						dst2[1][col][j] = static_cast<uint64_t>(storage[64U * 1024U].GetPhyAddr()) + dOff;
					}
				}
				const uint32_t totalTiles = CeilDiv(blockK, tileRows);
				const uint32_t worker = subBlockIdx_;
				if (worker < totalTiles) {
					const uint32_t initSlot = nzBankCursor_;
					const event_t initEv = static_cast<event_t>(initSlot);
					if (nzBankPending_[initSlot]) {
						WaitFlag<HardEvent::MTE3_MTE2>(initEv);
						nzBankPending_[initSlot] = false;
					}
					const uint32_t r0 = worker * tileRows;
					const uint32_t curBytes = Min(tileRows, blockK - r0) * n_;
					const uint64_t srcOff = static_cast<uint64_t>(firstK + r0) * n_;
					if (srcOff % 32U == 0U && curBytes % 32U == 0U) {
						DataCopy(storage[initSlot * 64U * 1024U], x2Gm_[srcOff], curBytes);
					} else {
						DataCopyPad(storage[initSlot * 64U * 1024U], x2Gm_[srcOff],
							{1U, curBytes, 0U, 0U, 0U}, {false, 0U, 0U, 0});
					}
					SetFlag<HardEvent::MTE2_V>(initEv);
				}
				for (uint32_t stage = 0U; stage < stages512; ++stage) {
					const uint32_t tile = stage * 2U + worker;
					if (tile < totalTiles) {
						const uint32_t row = tile * tileRows;
						const uint32_t rows = Min(tileRows, blockK - row);
						const uint32_t curSlot = nzBankCursor_;
						nzBankCursor_ ^= 1U;
						const event_t currentEvent = static_cast<event_t>(curSlot);
						auto padded = storage[curSlot * 64U * 1024U];
						if (tile + 2U < totalTiles) {
							const uint32_t nextSlot = curSlot ^ 1U;
							const event_t nextEvent = static_cast<event_t>(nextSlot);
							if (nzBankPending_[nextSlot]) {
								WaitFlag<HardEvent::MTE3_MTE2>(nextEvent);
								nzBankPending_[nextSlot] = false;
							}
							const uint32_t nextRow = (tile + 2U) * tileRows;
							const uint32_t nextBytes = Min(tileRows, blockK - nextRow) * n_;
							const uint64_t nextOff = static_cast<uint64_t>(firstK + nextRow) * n_;
							if (nextOff % 32U == 0U && nextBytes % 32U == 0U) {
								DataCopy(storage[nextSlot * 64U * 1024U], x2Gm_[nextOff], nextBytes);
							} else {
								DataCopyPad(storage[nextSlot * 64U * 1024U], x2Gm_[nextOff],
									{1U, nextBytes, 0U, 0U, 0U}, {false, 0U, 0U, 0});
							}
							SetFlag<HardEvent::MTE2_V>(nextEvent);
						}
						WaitFlag<HardEvent::MTE2_V>(currentEvent);
						TransDataTo5HDParams first{false, false,
							static_cast<uint8_t>(transCols / 16U), 16U, 1U};
						TransDataTo5HD<uint16_t>(dst1, src1[curSlot], first);
						PipeBarrier<PIPE_V>();
						TransDataTo5HDParams second{false, false, static_cast<uint8_t>(groupRows),
							1U, static_cast<uint16_t>(width)};
						for (uint32_t col = 0U; col < colBlocks; ++col) {
							TransDataTo5HD<uint16_t>(dst2[curSlot][col], src2[col], second);
						}
						const uint64_t destination = coreBase +
							static_cast<uint64_t>((stage & 3U) * 512U + worker * tileRows) * paddedRowMajorBStride_;
						SetFlag<HardEvent::V_MTE3>(currentEvent);
						WaitFlag<HardEvent::V_MTE3>(currentEvent);
						if (stage >= 4U) {
							WaitEvent(static_cast<uint16_t>(6U + (stage & 1U)));
						}
						if (rows == tileRows && paddedRowMajorBStride_ <= 256U) {
							DataCopyParams output{static_cast<uint16_t>(paddedRowMajorBStride_ / 32U * 16U),
								static_cast<uint16_t>(groupRows), 1U, 0U};
							DataCopy(paddedRowMajorBGm_[destination], padded, output);
						} else {
							const uint32_t fullGroups = rows / groupRows;
							for (uint32_t col = 0U; col < paddedRowMajorBStride_ / 32U; ++col) {
								const uint64_t dst = destination + col * tileRows * 32U;
								const uint32_t src = col * (tileRows + 16U) * 32U;
								if (fullGroups != 0U) {
									DataCopyParams output{static_cast<uint16_t>(fullGroups),
										static_cast<uint16_t>(groupRows), 1U, 0U};
									DataCopy(paddedRowMajorBGm_[dst], padded[src], output);
								}
								if (rows % groupRows != 0U) {
									DataCopy(paddedRowMajorBGm_[dst + fullGroups * groupRows * 32U],
										padded[src + fullGroups * (groupRows + 1U) * 32U],
										rows % groupRows * 32U);
								}
							}
						}
						SetFlag<HardEvent::MTE3_MTE2>(currentEvent);
						nzBankPending_[curSlot] = true;
					} else if (stage >= 4U) {
						WaitEvent(static_cast<uint16_t>(6U + (stage & 1U)));
					}
					NotifyEvent<PIPE_MTE3>(static_cast<uint16_t>(8U + (stage & 1U)));
				}
				for (uint32_t s = 0U; s < 2U; ++s) {
					if (nzBankPending_[s]) {
						WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(s));
						nzBankPending_[s] = false;
					}
				}
				return;
			}
		}
		LocalTensor<int8_t> storage = PackAStorage();
		// B's index table owns [0,32KiB) for the whole producer stream.
		// A and B data reuse the remaining UB only after the previous DMA drains.
		auto aLocal = storage[padB ? 32U * 1024U : 0U];
		for (uint32_t stage = 0U; stage < stages; ++stage) {
			if (stage >= 2U) { WaitEvent(static_cast<uint16_t>(6U + (stage & 1U))); }
			const uint32_t innerK = stage * STAGE_K;
			const uint32_t stageK = Min(STAGE_K, blockK - innerK);
			const uint32_t rowsPerCopy = Max(16U,
				(SLOT_BYTES / AlignUp(stageK, DATA_COPY_BLOCK_BYTES) / 16U) * 16U);
			const uint32_t rowsPerAiv = CeilDiv(m_, 2U);
			const uint32_t firstM = subBlockIdx_ * rowsPerAiv;
			const uint32_t localM = firstM < m_ ? Min(rowsPerAiv, m_ - firstM) : 0U;
			if constexpr (NZ_STAGE_B) {
				if (!directWideA_) {
					// A staging spans both NZ source/output banks. Drain their
					// final output reads before the next A DMA reuses that UB.
					for (uint32_t slot = 0U; slot < 2U; ++slot) {
						if (nzBankPending_[slot]) {
							WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));
							nzBankPending_[slot] = false;
						}
					}
				}
			}
			for (uint32_t row = 0U; !directWideA_ && row < localM; row += rowsPerCopy) {
				CopyAStageToRing(aLocal, firstM + row, innerK,
					Min(rowsPerCopy, localM - row), stageK);
				WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
			}
			if (padB) { PackPaddedRowMajorB(true, innerK, stageK, true); }
			NotifyEvent<PIPE_MTE3>(static_cast<uint16_t>(8U + (stage & 1U)));
		}
		if constexpr (NZ_STAGE_B) {
			for (uint32_t slot = 0U; slot < 2U; ++slot) {
				if (nzBankPending_[slot]) {
					WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));
					nzBankPending_[slot] = false;
				}
			}
		}
		const uint32_t firstDrain = stages > 2U ? stages - 2U : 0U;
		for (uint32_t stage = firstDrain; stage < stages; ++stage) {
			WaitEvent(static_cast<uint16_t>(6U + (stage & 1U)));
		}
	}

	__aicore__ inline void CopyAStageToRing(LocalTensor<int8_t>& local,
		uint32_t row, uint32_t innerK, uint32_t rows, uint32_t stageK)
	{
		const uint32_t globalK = blockIdx_ * singleCoreK_ + innerK;
		DataCopyExtParams input{static_cast<uint16_t>(rows), stageK, k_ - stageK, 0U, 0U};
		DataCopyPadExtParams<int8_t> padding{false, 0U, 0U, 0};
		DataCopyPad(local, x1Gm_[static_cast<uint64_t>(row) * k_ + globalK], input, padding);
		SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
		WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
		const uint64_t destination = static_cast<uint64_t>(blockIdx_) * m_ * singleCoreK_ +
			static_cast<uint64_t>((innerK / QBM_SPLIT_PACK_STAGE_K) & 1U) * m_ * QBM_SPLIT_PACK_STAGE_K +
			static_cast<uint64_t>(row) * QBM_SPLIT_PACK_STAGE_K;
		if (stageK == QBM_SPLIT_PACK_STAGE_K) {
			DataCopyParams output{1U, static_cast<uint16_t>(rows * QBM_SPLIT_PACK_STAGE_K / DATA_COPY_BLOCK_BYTES),
				0U, 0U};
			DataCopy(aPackedGm_[destination], local, output);
		} else {
			DataCopyExtParams output{static_cast<uint16_t>(rows), stageK, 0U, QBM_SPLIT_PACK_STAGE_K - stageK, 0U};
			DataCopyPad(aPackedGm_[destination], local, output);
		}
		SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
	}

	__aicore__ inline void PackTransposedBKSplit(bool localKSplit)
	{
		const uint32_t taskRatio = static_cast<uint32_t>(GetTaskRation());
		const uint32_t worker = localKSplit ? subBlockIdx_ : static_cast<uint32_t>(GetBlockIdx());
		const uint32_t workers = localKSplit ? taskRatio : usedCoreNum_ * taskRatio;
		if (workers == 0U) {
			return;
		}
		const uint32_t nTiles = CeilDiv(n_, PACK_A_BASE_M);
		const uint32_t kTiles = CeilDiv(singleCoreK_, PACK_A_BASE_K);
		const uint64_t tilesPerSplit = static_cast<uint64_t>(nTiles) * kTiles;
		const uint64_t totalTiles = tilesPerSplit * (localKSplit ? 1U : CeilDiv(k_, singleCoreK_));
		LocalTensor<int8_t> storage = PackAStorage();
		LocalTensor<int8_t> slots[2] = {storage, storage[PACK_A_BUFFER_BYTES]};
		bool slotUsed[2] = {false, false};
		uint32_t iteration = 0U;
		for (uint64_t tile = worker; tile < totalTiles; tile += workers, ++iteration) {
			const uint32_t kBlockIdx = localKSplit ? blockIdx_ : static_cast<uint32_t>(tile / tilesPerSplit);
			const uint64_t innerTile = tile % tilesPerSplit;
			const uint32_t nOffset = static_cast<uint32_t>(innerTile / kTiles) * PACK_A_BASE_M;
			const uint32_t kInnerOffset = static_cast<uint32_t>(innerTile % kTiles) * PACK_A_BASE_K;
			const uint32_t kBlockOffset = kBlockIdx * singleCoreK_;
			if (kBlockOffset + kInnerOffset >= k_) {
				continue;
			}
			const uint32_t realN = Min(PACK_A_BASE_M, n_ - nOffset);
			const uint32_t realK = Min(PACK_A_BASE_K, Min(singleCoreK_, k_ - kBlockOffset) - kInnerOffset);
			const uint32_t slot = iteration & 1U;
			const event_t event = static_cast<event_t>(slot);
			if (slotUsed[slot]) {
				WaitFlag<HardEvent::MTE3_MTE2>(event);
			}
			DataCopyExtParams input{static_cast<uint16_t>(realN), realK, k_ - realK, 0U, 0U};
			DataCopyPadExtParams<int8_t> padding{false, 0U, 0U, 0};
			DataCopyPad(slots[slot], x2Gm_[static_cast<uint64_t>(nOffset) * k_ +
				kBlockOffset + kInnerOffset], input, padding);
			SetFlag<HardEvent::MTE2_MTE3>(event);
			WaitFlag<HardEvent::MTE2_MTE3>(event);
			const uint64_t destination = static_cast<uint64_t>(kBlockIdx) * n_ * singleCoreK_ +
				static_cast<uint64_t>(nOffset) * singleCoreK_ + kInnerOffset;
			DataCopyExtParams output{static_cast<uint16_t>(realN), realK, 0U, singleCoreK_ - realK, 0U};
			DataCopyPad(transposedBKSplitGm_[destination], slots[slot], output);
			SetFlag<HardEvent::MTE3_MTE2>(event);
			slotUsed[slot] = true;
		}
		for (uint32_t slot = 0U; slot < 2U; ++slot) {
			if (slotUsed[slot]) {
				WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));
			}
		}
	}

	__aicore__ inline void PackAByKSplit()
	{
		const uint32_t vectorCoreNum = usedCoreNum_ * static_cast<uint32_t>(GetTaskRation());
		if (vectorCoreNum == 0U) {
			return;
		}
		const uint64_t mTileNum = CeilDiv(m_, PACK_A_BASE_M);
		const uint64_t kBlockNum = CeilDiv(k_, singleCoreK_);
		const uint64_t kTileNumPerBlock = CeilDiv(singleCoreK_, PACK_A_BASE_K);
		const uint64_t tilesPerM = kBlockNum * kTileNumPerBlock;
		const uint64_t totalTiles = mTileNum * tilesPerM;
		const uint64_t rawBlockIdx = static_cast<uint32_t>(GetBlockIdx());
		LocalTensor<int8_t> packedBuffer = PackAStorage();
		LocalTensor<int8_t> packedLocals[2] = {
			packedBuffer, packedBuffer[PACK_A_BUFFER_BYTES]};
		bool slotUsed[2] = {false, false};
		uint32_t localTileIdx = 0U;
		for (uint64_t tileIndex = rawBlockIdx; tileIndex < totalTiles; tileIndex += vectorCoreNum) {
			const uint32_t slot = localTileIdx & 1U;
			const event_t slotEvent = static_cast<event_t>(slot);
			const uint32_t mTileIdx = static_cast<uint32_t>(tileIndex / tilesPerM);
			const uint64_t kTileLinearIdx = tileIndex % tilesPerM;
			const uint32_t kBlockIdx = static_cast<uint32_t>(kTileLinearIdx / kTileNumPerBlock);
			const uint32_t kTileIdx = static_cast<uint32_t>(kTileLinearIdx % kTileNumPerBlock);
			const uint32_t mOffset = mTileIdx * PACK_A_BASE_M;
			const uint32_t kInnerOffset = kTileIdx * PACK_A_BASE_K;
			const uint32_t kBlockOffset = kBlockIdx * singleCoreK_;
			if (mOffset >= m_ || kBlockOffset + kInnerOffset >= k_) {
				continue;
			}
			const uint32_t realM = Min(PACK_A_BASE_M, m_ - mOffset);
			const uint32_t curBlockK = Min(singleCoreK_, k_ - kBlockOffset);
			if (kInnerOffset >= curBlockK) {
				continue;
			}
			const uint32_t realK = Min(PACK_A_BASE_K, curBlockK - kInnerOffset);
			if (slotUsed[slot]) {
				WaitFlag<HardEvent::MTE3_MTE2>(slotEvent);
			}
			CopyATileToPacked(packedLocals[slot], slotEvent, mOffset, kBlockIdx, kInnerOffset, realM, realK);
			slotUsed[slot] = true;
			++localTileIdx;
		}
		for (uint32_t slot = 0U; slot < 2U; ++slot) {
			if (slotUsed[slot]) {
				WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));
			}
		}
	}

	__aicore__ inline void PrefetchRawALocalKSplit()
	{
		const uint32_t kOffset = blockIdx_ * singleCoreK_;
		const uint32_t curK = Min(singleCoreK_, k_ - kOffset);
		const uint32_t mTiles = CeilDiv(m_, PACK_A_BASE_M);
		auto local = PackAStorage();
		for (uint32_t innerK = 0U; innerK < curK; innerK += PACK_A_BASE_K) {
			const uint32_t width = Min(PACK_A_BASE_K, curK - innerK);
			for (uint32_t tile = subBlockIdx_; tile < mTiles;
				tile += static_cast<uint32_t>(GetTaskRation())) {
			const uint32_t row = tile * PACK_A_BASE_M;
			const uint32_t rows = Min(PACK_A_BASE_M, m_ - row);
			DataCopyExtParams cp{static_cast<uint16_t>(rows), width, k_ - width, 0U, 0U};
			DataCopyPadExtParams<int8_t> pad{false, 0U, 0U, 0};
			// MTE2 alone owns this UB bank. Its consecutive DMA writes are
			// ordered, and only the terminal notification releases the AIC.
			DataCopyPad(local, x1Gm_[static_cast<uint64_t>(row) * k_ + kOffset + innerK], cp, pad);
			}
			// Publish after the first complete K window. Remaining read-only
			// prefetches can proceed while the AIC consumes the ready prefix.
			if (innerK == 0U) { NotifyEvent<PIPE_MTE2>(EVENT_ID_PACK_A_TO_CUBE); }
		}
	}

	__aicore__ inline void PackALocalKSplit()
	{
		if constexpr (PIPELINE_LOCAL_PACKED_A) {
			if (singleCoreK_ <= PACK_A_LOCAL_SLOT_K) {
				PackALocalKSplitPipelined();
				return;
			}
		}
		const uint32_t taskRatio = static_cast<uint32_t>(GetTaskRation());
		const uint32_t kBlockIdx = blockIdx_;
		uint32_t localPackM = PACK_A_BASE_M;
		if constexpr (!TRANS_X2) {
			const uint32_t coalescedPackM = PACK_A_BASE_M * 2U;
			const bool coalescedFitsUb = singleCoreK_ != 0U &&
				static_cast<uint64_t>(coalescedPackM) * singleCoreK_ <= PACK_A_BUFFER_BYTES;
			const bool balancedAcrossAiv = taskRatio != 0U &&
				m_ % (coalescedPackM * taskRatio) == 0U;
			if (coalescedFitsUb && balancedAcrossAiv) {
				localPackM = coalescedPackM;
			}
		}
		const uint64_t mTileNum = CeilDiv(m_, localPackM);
		const uint64_t kTileNum = CeilDiv(singleCoreK_, PACK_A_BASE_K);
		const uint64_t localTileNum = mTileNum * kTileNum;
		LocalTensor<int8_t> packedBuffer = PackAStorage();
		LocalTensor<int8_t> packedLocals[2] = {
			packedBuffer, packedBuffer[PACK_A_BUFFER_BYTES]};
		bool slotUsed[2] = {false, false};
		uint32_t localLoop = 0U;
		for (uint64_t tileIndex = subBlockIdx_; tileIndex < localTileNum; tileIndex += taskRatio, ++localLoop) {
			const uint32_t slot = localLoop & 1U;
			const event_t slotEvent = static_cast<event_t>(slot);
			const uint32_t mTileIdx = static_cast<uint32_t>(tileIndex / kTileNum);
			const uint32_t kTileIdx = static_cast<uint32_t>(tileIndex % kTileNum);
			const uint32_t mOffset = mTileIdx * localPackM;
			const uint32_t kInnerOffset = kTileIdx * PACK_A_BASE_K;
			const uint32_t kBlockOffset = kBlockIdx * singleCoreK_;
			if (mOffset >= m_ || kBlockOffset + kInnerOffset >= k_) {
				continue;
			}
			const uint32_t realM = Min(localPackM, m_ - mOffset);
			const uint32_t curBlockK = Min(singleCoreK_, k_ - kBlockOffset);
			if (kInnerOffset >= curBlockK) {
				continue;
			}
			const uint32_t realK = Min(PACK_A_BASE_K, curBlockK - kInnerOffset);
			if (slotUsed[slot]) {
				WaitFlag<HardEvent::MTE3_MTE2>(slotEvent);
			}
			CopyATileToPacked(packedLocals[slot], slotEvent, mOffset, kBlockIdx, kInnerOffset, realM, realK);
			slotUsed[slot] = true;
		}
		for (uint32_t slot = 0U; slot < 2U; ++slot) {
			if (slotUsed[slot]) {
				WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));
			}
		}
	}

	__aicore__ inline void PackALocalKSplitPipelined()
	{
		const uint32_t taskRatio = static_cast<uint32_t>(GetTaskRation());
		const uint32_t kBlockIdx = blockIdx_;
		const uint32_t kBlockOffset = kBlockIdx * singleCoreK_;
		if (taskRatio == 0U || kBlockOffset >= k_) {
			return;
		}
		const uint32_t realK = Min(singleCoreK_, k_ - kBlockOffset);
		const uint64_t mTileNum = CeilDiv(m_, PACK_A_BASE_M);
		LocalTensor<int8_t> packedBuffer = PackAStorage();
		LocalTensor<int8_t> packedLocals[2] = {
			packedBuffer, packedBuffer[PACK_A_LOCAL_SLOT_BYTES]};
		bool slotUsed[2] = {false, false};
		uint32_t localLoop = 0U;
		for (uint64_t mTileIdx = subBlockIdx_; mTileIdx < mTileNum;
			mTileIdx += taskRatio, ++localLoop) {
			const uint32_t slot = localLoop & 1U;
			const event_t slotEvent = static_cast<event_t>(slot);
			if (slotUsed[slot]) {
				WaitFlag<HardEvent::MTE3_MTE2>(slotEvent);
			}
			const uint32_t mOffset = static_cast<uint32_t>(mTileIdx) * PACK_A_BASE_M;
			const uint32_t realM = Min(PACK_A_BASE_M, m_ - mOffset);
			CopyATileToPackedPipelined(
				packedLocals[slot], slotEvent, mOffset, kBlockIdx, realM, realK);
			slotUsed[slot] = true;
		}
		if (TransposedBKSplitBytes() == 0U) {
			NotifyEvent<PIPE_MTE3>(EVENT_ID_PACK_A_TO_CUBE);
		}
		for (uint32_t slot = 0U; slot < 2U; ++slot) {
			if (slotUsed[slot]) {
				WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));
			}
		}
	}

	__aicore__ inline void CopyATileToPackedPipelined(
		LocalTensor<int8_t>& packedLocal,
		event_t slotEvent,
		uint32_t mOffset,
		uint32_t kBlockIdx,
		uint32_t realM,
		uint32_t realK)
	{
		const uint32_t globalKOffset = kBlockIdx * singleCoreK_;
		DataCopyExtParams copyParams{
			static_cast<uint16_t>(realM),
			static_cast<uint32_t>(realK * sizeof(int8_t)),
			static_cast<uint32_t>((k_ - realK) * sizeof(int8_t)),
			0,
			0};
		DataCopyPadExtParams<int8_t> padParams{false, 0, 0, 0};
		DataCopyPad(packedLocal, x1Gm_[static_cast<uint64_t>(mOffset) * k_ + globalKOffset],
			copyParams, padParams);
		SetFlag<HardEvent::MTE2_MTE3>(slotEvent);
		WaitFlag<HardEvent::MTE2_MTE3>(slotEvent);
		const uint64_t dstOffset = static_cast<uint64_t>(kBlockIdx) * m_ * singleCoreK_ +
			static_cast<uint64_t>(mOffset) * singleCoreK_;
		DataCopyExtParams copyOutParams{
			static_cast<uint16_t>(realM),
			static_cast<uint32_t>(realK * sizeof(int8_t)),
			0,
			static_cast<uint32_t>((singleCoreK_ - realK) * sizeof(int8_t)),
			0};
		DataCopyPad(aPackedGm_[dstOffset], packedLocal, copyOutParams);
		SetFlag<HardEvent::MTE3_MTE2>(slotEvent);
	}

	__aicore__ inline void CopyATileToPacked(
		LocalTensor<int8_t>& packedLocal,
		event_t slotEvent,
		uint32_t mOffset,
		uint32_t kBlockIdx,
		uint32_t kInnerOffset,
		uint32_t realM,
		uint32_t realK)
	{
		const uint32_t globalKOffset = kBlockIdx * singleCoreK_ + kInnerOffset;
		DataCopyExtParams copyParams{
			static_cast<uint16_t>(realM),
			static_cast<uint32_t>(realK * sizeof(int8_t)),
			static_cast<uint32_t>((k_ - realK) * sizeof(int8_t)),
			0,
			0};
		DataCopyPadExtParams<int8_t> padParams{false, 0, 0, 0};
		DataCopyPad(packedLocal, x1Gm_[static_cast<uint64_t>(mOffset) * k_ + globalKOffset],
			copyParams, padParams);
		SetFlag<HardEvent::MTE2_MTE3>(slotEvent);
		WaitFlag<HardEvent::MTE2_MTE3>(slotEvent);
		const uint64_t dstOffset = static_cast<uint64_t>(kBlockIdx) * m_ * singleCoreK_ +
			static_cast<uint64_t>(mOffset) * singleCoreK_ + kInnerOffset;
		DataCopyExtParams copyOutParams{
			static_cast<uint16_t>(realM),
			static_cast<uint32_t>(realK * sizeof(int8_t)),
			0,
			static_cast<uint32_t>((singleCoreK_ - realK) * sizeof(int8_t)),
			0};
		DataCopyPad(aPackedGm_[dstOffset], packedLocal, copyOutParams);
		SetFlag<HardEvent::MTE3_MTE2>(slotEvent);
	}

	__aicore__ inline void PackBByKSplit()
	{
		const uint32_t vectorCoreNum = usedCoreNum_ * static_cast<uint32_t>(GetTaskRation());
		if (vectorCoreNum == 0U) {
			return;
		}
		const uint32_t nBlocks = CeilDiv(n_, singleCoreN_);
		const uint32_t kBlocks = CeilDiv(k_, singleCoreK_);
		const uint32_t nTilesPerBlock = CeilDiv(PackedBPanelN(), PACK_B_BASE_N);
		const uint32_t kTilesPerBlock = CeilDiv(singleCoreK_, PACK_B_BASE_K);
		const uint64_t tilesPerPanel = static_cast<uint64_t>(nTilesPerBlock) * kTilesPerBlock;
		const uint64_t totalTiles = static_cast<uint64_t>(nBlocks) * kBlocks * tilesPerPanel;
		const uint64_t rawBlockIdx = static_cast<uint32_t>(GetBlockIdx());
		LocalTensor<int8_t> packedBuffer = packBBuf_.Get<int8_t>();
		LocalTensor<int8_t> packedLocals[2] = {
			packedBuffer, packedBuffer[PACK_B_SLOT_BYTES]};
		bool slotUsed[2] = {false, false};
		uint32_t localTileIdx = 0U;
		for (uint64_t tileIdx = rawBlockIdx; tileIdx < totalTiles; tileIdx += vectorCoreNum) {
			const uint32_t slot = localTileIdx & 1U;
			const event_t slotEvent = static_cast<event_t>(slot);
			const uint32_t kBlockIdx = static_cast<uint32_t>(tileIdx / (nBlocks * tilesPerPanel));
			const uint64_t panelTileIdx = tileIdx % (nBlocks * tilesPerPanel);
			const uint32_t nBlockIdx = static_cast<uint32_t>(panelTileIdx / tilesPerPanel);
			const uint64_t innerTileIdx = panelTileIdx % tilesPerPanel;
			const uint32_t nTileIdx = static_cast<uint32_t>(innerTileIdx / kTilesPerBlock);
			const uint32_t kTileIdx = static_cast<uint32_t>(innerTileIdx % kTilesPerBlock);
			const uint32_t nOffset = nBlockIdx * singleCoreN_ + nTileIdx * PACK_B_BASE_N;
			const uint32_t kInnerOffset = kTileIdx * PACK_B_BASE_K;
			const uint32_t kBlockOffset = kBlockIdx * singleCoreK_;
			if (nOffset >= (paddedTransposedBN_ != 0U ? paddedTransposedBN_ : n_) ||
				kBlockOffset + kInnerOffset >= k_) {
				continue;
			}
			const uint32_t realN = Min(PACK_B_BASE_N,
				(paddedTransposedBN_ != 0U ? paddedTransposedBN_ : n_) - nOffset);
			const uint32_t curBlockK = Min(singleCoreK_, k_ - kBlockOffset);
			if (kInnerOffset >= curBlockK) {
				continue;
			}
			const uint32_t realK = Min(PACK_B_BASE_K, curBlockK - kInnerOffset);
			if (slotUsed[slot]) {
				WaitFlag<HardEvent::MTE3_MTE2>(slotEvent);
			}
			CopyBTileToPacked(packedLocals[slot], slotEvent, nOffset, nBlockIdx, kBlockIdx,
				kInnerOffset, realN, realK);
			slotUsed[slot] = true;
			++localTileIdx;
		}
		for (uint32_t slot = 0U; slot < 2U; ++slot) {
			if (slotUsed[slot]) {
				WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));
			}
		}
	}

	__aicore__ inline void PackBLocalKSplit()
	{
		const uint32_t taskRatio = static_cast<uint32_t>(GetTaskRation());
		const uint32_t kBlockIdx = blockIdx_;
		const uint32_t nBlocks = CeilDiv(n_, singleCoreN_);
		const uint32_t nTilesPerBlock = CeilDiv(PackedBPanelN(), PACK_B_BASE_N);
		const uint32_t kTilesPerBlock = CeilDiv(singleCoreK_, PACK_B_BASE_K);
		const uint64_t tilesPerPanel = static_cast<uint64_t>(nTilesPerBlock) * kTilesPerBlock;
		const uint64_t localTileNum = static_cast<uint64_t>(nBlocks) * tilesPerPanel;
		LocalTensor<int8_t> packedBuffer = packBBuf_.Get<int8_t>();
		LocalTensor<int8_t> packedLocals[2] = {
			packedBuffer, packedBuffer[PACK_B_SLOT_BYTES]};
		bool slotUsed[2] = {false, false};
		uint32_t localLoop = 0U;
		for (uint64_t tileIdx = subBlockIdx_; tileIdx < localTileNum; tileIdx += taskRatio, ++localLoop) {
			const uint32_t slot = localLoop & 1U;
			const event_t slotEvent = static_cast<event_t>(slot);
			const uint32_t nBlockIdx = static_cast<uint32_t>(tileIdx / tilesPerPanel);
			const uint64_t innerTileIdx = tileIdx % tilesPerPanel;
			const uint32_t nTileIdx = static_cast<uint32_t>(innerTileIdx / kTilesPerBlock);
			const uint32_t kTileIdx = static_cast<uint32_t>(innerTileIdx % kTilesPerBlock);
			const uint32_t nOffset = nBlockIdx * singleCoreN_ + nTileIdx * PACK_B_BASE_N;
			const uint32_t kInnerOffset = kTileIdx * PACK_B_BASE_K;
			const uint32_t kBlockOffset = kBlockIdx * singleCoreK_;
			if (nOffset >= (paddedTransposedBN_ != 0U ? paddedTransposedBN_ : n_) ||
				kBlockOffset + kInnerOffset >= k_) {
				continue;
			}
			const uint32_t realN = Min(PACK_B_BASE_N,
				(paddedTransposedBN_ != 0U ? paddedTransposedBN_ : n_) - nOffset);
			const uint32_t curBlockK = Min(singleCoreK_, k_ - kBlockOffset);
			if (kInnerOffset >= curBlockK) {
				continue;
			}
			const uint32_t realK = Min(PACK_B_BASE_K, curBlockK - kInnerOffset);
			if (slotUsed[slot]) {
				WaitFlag<HardEvent::MTE3_MTE2>(slotEvent);
			}
			CopyBTileToPacked(packedLocals[slot], slotEvent, nOffset, nBlockIdx, kBlockIdx,
				kInnerOffset, realN, realK);
			slotUsed[slot] = true;
		}
		for (uint32_t slot = 0U; slot < 2U; ++slot) {
			if (slotUsed[slot]) {
				WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));
			}
		}
	}

	__aicore__ inline void CopyBTileToPacked(
		LocalTensor<int8_t>& packedLocal,
		event_t slotEvent,
		uint32_t nOffset,
		uint32_t nBlockIdx,
		uint32_t kBlockIdx,
		uint32_t kInnerOffset,
		uint32_t realN,
		uint32_t realK)
	{
		const uint32_t nBlocks = CeilDiv(n_, singleCoreN_);
		const uint32_t globalKOffset = kBlockIdx * singleCoreK_ + kInnerOffset;
		if (nOffset >= n_) {
			SetFlag<HardEvent::MTE3_V>(slotEvent);
			WaitFlag<HardEvent::MTE3_V>(slotEvent);
			Duplicate(packedLocal.ReinterpretCast<int32_t>(), 0,
				realN * AlignUp(realK, DATA_COPY_BLOCK_BYTES) / sizeof(int32_t));
			SetFlag<HardEvent::V_MTE3>(slotEvent);
			WaitFlag<HardEvent::V_MTE3>(slotEvent);
		} else {
			DataCopyExtParams copyParams{static_cast<uint16_t>(realN), realK,
				k_ - realK, 0U, 0U};
			DataCopyPadExtParams<int8_t> padParams{false, 0, 0, 0};
			DataCopyPad(packedLocal, x2Gm_[static_cast<uint64_t>(nOffset) * k_ + globalKOffset],
				copyParams, padParams);
			SetFlag<HardEvent::MTE2_MTE3>(slotEvent);
			WaitFlag<HardEvent::MTE2_MTE3>(slotEvent);
		}
		const uint64_t panelOffset =
			(static_cast<uint64_t>(kBlockIdx) * nBlocks + nBlockIdx) * PackedBPanelN() * singleCoreK_;
		const uint64_t dstOffset = panelOffset +
			static_cast<uint64_t>(nOffset - nBlockIdx * singleCoreN_) * singleCoreK_ + kInnerOffset;
		DataCopyExtParams copyOutParams{
			static_cast<uint16_t>(realN),
			static_cast<uint32_t>(realK * sizeof(int8_t)),
			0,
			static_cast<uint32_t>((singleCoreK_ - realK) * sizeof(int8_t)),
			0};
		DataCopyPad(packedBGm_[dstOffset], packedLocal, copyOutParams);
		SetFlag<HardEvent::MTE3_MTE2>(slotEvent);
	}

	__aicore__ inline void ScaleAndStorePackedParallel()
	{
		if constexpr (HAND_PACKED_SPLIT_K) {
			if (separatePartials_ || UseBatchedPackedPost() || UseWidePackedPost()) {
				ReduceAndStorePartials(); return;
			}
		}
		if constexpr (HAND_SINGLE_COLUMN) {
			ScaleAndStorePackedSingleColumn();
			return;
		}
		const uint32_t vectorCoreNum = usedCoreNum_ * static_cast<uint32_t>(GetTaskRation());
		if (vectorCoreNum == 0U) {
			return;
		}
		const uint32_t rawBlockIdx = static_cast<uint32_t>(GetBlockIdx());
		const uint32_t mTileNum = CeilDiv(m_, PACKED_POSTPROCESS_M_TILE);
		const uint32_t nTileNum = CeilDiv(n_, singleCoreN_);
		const uint64_t totalTiles = static_cast<uint64_t>(mTileNum) * nTileNum;
		for (uint64_t tileIdx = rawBlockIdx; tileIdx < totalTiles; tileIdx += vectorCoreNum) {
			const uint32_t mTileIdx = static_cast<uint32_t>(tileIdx / nTileNum);
			const uint32_t nTileIdx = static_cast<uint32_t>(tileIdx % nTileNum);
			const uint32_t mOffset = mTileIdx * PACKED_POSTPROCESS_M_TILE;
			const uint32_t nOffset = nTileIdx * singleCoreN_;
			const uint32_t curM = Min(PACKED_POSTPROCESS_M_TILE, m_ - mOffset);
			const uint32_t curN = Min(singleCoreN_, n_ - nOffset);
			ScaleAndStore(mOffset, nOffset, curM, curN);
		}
	}

	__aicore__ inline bool UseWidePackedPost() const
	{
		if constexpr (HAND_PACKED_SPLIT_K && USE_PACKED_A && !TRANS_X1 && !TRANS_X2 &&
			!HAND_SINGLE_COLUMN && HAND_M_CAP <= 128U && HAND_N_CAP > 128U) {
			return m_ == singleCoreM_ && n_ == singleCoreN_ && n_ > 128U &&
				n_ % FP32_BLOCK_ELEMS == 0U && OutputStride() == 256U;
		}
		return false;
	}

	__aicore__ inline bool UseBatchedPackedPost() const
	{
		if constexpr (HAND_PACKED_SPLIT_K && USE_PACKED_A && !TRANS_X1 && !TRANS_X2 &&
			!HAND_SINGLE_COLUMN) {
			return m_ == singleCoreM_ && n_ == singleCoreN_ && n_ % FP32_BLOCK_ELEMS == 0U &&
				OutputStride() <= 128U &&
				OutputStride() % BF16_BLOCK_ELEMS == 0U;
		}
		return false;
	}

	__aicore__ inline void ReduceAndStorePartials()
	{
		const uint32_t tileElems = separatePartials_ ? 512U : 2048U;
		const uint32_t stride = OutputStride();
		const uint32_t rowsPerTile = Min(16U, tileElems / stride);
		const uint32_t worker = static_cast<uint32_t>(GetBlockIdx());
		const uint32_t workers = usedCoreNum_ * static_cast<uint32_t>(GetTaskRation());
		const uint64_t planeElems = static_cast<uint64_t>(m_) * stride;
		const uint32_t splits = separatePartials_ ? CeilDiv(k_, singleCoreK_) : 1U;
		// All pack DMAs and Cube consumers have completed at the final output
		// barrier. Reuse the retired pack UB without changing its pack layout.
		auto storage = UseWidePackedPost() ? packABuf_.Get<int32_t>() :
			partialReduceBuf_.Get<int32_t>();
		const uint32_t tokenOffset = HAND_SINGLE_COLUMN ? 16U : AlignUp(n_, FP32_BLOCK_ELEMS);
		for (uint32_t row = worker * rowsPerTile; row < m_; row += workers * rowsPerTile) {
			const uint32_t rows = Min(rowsPerTile, m_ - row);
			const uint32_t elems = rows * stride;
			LocalTensor<float> scales = vecQueScale_.AllocTensor<float>();
			DataCopyParams input{static_cast<uint16_t>(splits),
				static_cast<uint16_t>(elems / FP32_BLOCK_ELEMS),
				static_cast<uint16_t>((planeElems - elems) / FP32_BLOCK_ELEMS), 0U};
			DataCopy(storage, mmOutGm_[static_cast<uint64_t>(row) * stride], input);
			DataCopyPadExtParams<float> padding{false, 0U, 0U, 0.0f};
			if (scaleLen_ != 1U) {
				DataCopyExtParams channel{1U, static_cast<uint32_t>(n_ * sizeof(float)), 0U, 0U, 0U};
				DataCopyPad(scales, scaleGm_, channel, padding);
			}
			DataCopyExtParams token{1U, static_cast<uint32_t>(rows * sizeof(float)), 0U, 0U, 0U};
			DataCopyPad(scales[tokenOffset], pertokenScaleGm_[row], token, padding);
			SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
			WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
			for (uint32_t split = 1U; split < splits; ++split) {
				Add(storage, storage, storage[split * elems], elems);
				PipeBarrier<PIPE_V>();
			}
			auto fp32 = storage[2U * tileElems].template ReinterpretCast<float>();
			if constexpr (HAND_SINGLE_COLUMN) {
				auto indices = scales.template ReinterpretCast<uint32_t>();
				for (uint32_t i = 0U; i < rows; ++i) { indices.SetValue(i, i * stride * sizeof(int32_t)); }
				SetFlag<HardEvent::S_V>(EVENT_ID2);
				WaitFlag<HardEvent::S_V>(EVENT_ID2);
				auto compact = storage[tileElems];
				Gather(compact, storage, indices, 0U, rows);
				PipeBarrier<PIPE_V>();
				Cast(fp32, compact, RoundMode::CAST_RINT, rows);
				PipeBarrier<PIPE_V>();
				Muls(fp32, fp32, scaleGm_.GetValue(0U), rows);
				PipeBarrier<PIPE_V>();
				Mul(fp32, fp32, scales[tokenOffset], rows);
				PipeBarrier<PIPE_V>();
			} else {
				Cast(fp32, storage, RoundMode::CAST_RINT, elems);
				PipeBarrier<PIPE_V>();
				if (scaleLen_ == 1U) {
					Muls(fp32, fp32, scaleGm_.GetValue(0U), elems);
				} else {
					const uint8_t rowBlocks = static_cast<uint8_t>(stride / FP32_BLOCK_ELEMS);
					BinaryRepeatParams channelParams{1, 1, 1, rowBlocks, rowBlocks, 0};
					for (uint32_t column = 0U; column < n_; column += VECTOR_FP32_ELEMS) {
						Mul(fp32[column], fp32[column], scales[column], Min(VECTOR_FP32_ELEMS, n_ - column),
							static_cast<uint8_t>(rows), channelParams);
					}
				}
				PipeBarrier<PIPE_V>();
				auto broadcast = storage.template ReinterpretCast<float>();
				Brcb(broadcast, scales[tokenOffset], static_cast<uint8_t>(CeilDiv(rows, 8U)), {1, 8});
				PipeBarrier<PIPE_V>();
				const uint8_t rowBlocks = static_cast<uint8_t>(stride / FP32_BLOCK_ELEMS);
				BinaryRepeatParams tokenParams{1, 1, 0, rowBlocks, rowBlocks, 1};
				for (uint32_t column = 0U; column < n_; column += VECTOR_FP32_ELEMS) {
					Mul(fp32[column], fp32[column], broadcast, Min(VECTOR_FP32_ELEMS, n_ - column),
						static_cast<uint8_t>(rows), tokenParams);
				}
				PipeBarrier<PIPE_V>();
			}
			auto result = storage.template ReinterpretCast<bfloat16_t>();
			Cast(result, fp32, RoundMode::CAST_RINT, HAND_SINGLE_COLUMN ? rows : elems);
			SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
			WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
			if constexpr (HAND_SINGLE_COLUMN) {
				DataCopy(outGm_[row], result, rows);
			} else {
				DataCopyExtParams output{static_cast<uint16_t>(rows), static_cast<uint32_t>(n_ * sizeof(bfloat16_t)),
					(stride - AlignUp(n_, BF16_BLOCK_ELEMS)) / BF16_BLOCK_ELEMS, 0U, 0U};
				DataCopyPad(outGm_[static_cast<uint64_t>(row) * n_], result, output);
			}
			SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
			WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
			vecQueScale_.FreeTensor<float>(scales);
		}
	}

	__aicore__ inline void ScaleAndStorePackedSingleColumn()
	{
		constexpr uint32_t ROWS = 16U;
		constexpr uint32_t PHYSICAL_N = 16U;
		const uint32_t worker = static_cast<uint32_t>(GetBlockIdx());
		const uint32_t workers = usedCoreNum_ * static_cast<uint32_t>(GetTaskRation());
		for (uint32_t row = worker * ROWS; row < m_; row += workers * ROWS) {
			LocalTensor<int32_t> source = vecQueSrc_.AllocTensor<int32_t>();
			LocalTensor<float> scales = vecQueScale_.AllocTensor<float>();
			DataCopy(source, mmOutGm_[static_cast<uint64_t>(row) * PHYSICAL_N], ROWS * PHYSICAL_N);
			DataCopy(scales[ROWS], pertokenScaleGm_[row], ROWS);
			vecQueSrc_.EnQue<int32_t>(source);
			vecQueScale_.EnQue<float>(scales);
			source = vecQueSrc_.DeQue<int32_t>();
			scales = vecQueScale_.DeQue<float>();
			auto indices = scales.template ReinterpretCast<uint32_t>();
			for (uint32_t i = 0U; i < ROWS; ++i) { indices.SetValue(i, i * PHYSICAL_N * sizeof(int32_t)); }
			SetFlag<HardEvent::S_V>(EVENT_ID2);
			WaitFlag<HardEvent::S_V>(EVENT_ID2);
			auto compact = source[ROWS * PHYSICAL_N];
			Gather(compact, source, indices, 0U, ROWS);
			PipeBarrier<PIPE_V>();
			auto fp32 = vecFp32Tmp_.Get<float>();
			Cast(fp32, compact, RoundMode::CAST_RINT, ROWS);
			PipeBarrier<PIPE_V>();
			Muls(fp32, fp32, scaleGm_.GetValue(0U), ROWS);
			PipeBarrier<PIPE_V>();
			Mul(fp32, fp32, scales[ROWS], ROWS);
			PipeBarrier<PIPE_V>();
			auto result = vecQueOut_.AllocTensor<bfloat16_t>();
			Cast(result, fp32, RoundMode::CAST_RINT, ROWS);
			vecQueOut_.EnQue<bfloat16_t>(result);
			result = vecQueOut_.DeQue<bfloat16_t>();
			DataCopy(outGm_[row], result, ROWS);
			vecQueOut_.FreeTensor<bfloat16_t>(result);
			vecQueSrc_.FreeTensor<int32_t>(source);
			vecQueScale_.FreeTensor<float>(scales);
		}
	}

	__aicore__ inline void ScaleAndStoreBatched(
		uint32_t globalMOffset,
		uint32_t globalNOffset,
		uint32_t curM,
		uint32_t curN)
	{
		if (curN % BF16_BLOCK_ELEMS != 0U) {
			ScaleAndStore(globalMOffset, globalNOffset, curM, curN);
			return;
		}
		const uint32_t rowCapacity = Min(DUAL_AIV_POST_MAX_M, DUAL_AIV_POST_TILE_ELEMS / curN);
		const uint32_t alignedRowCapacity = curN % FP32_BLOCK_ELEMS == 0U ?
			Max(FP32_BLOCK_ELEMS, rowCapacity / FP32_BLOCK_ELEMS * FP32_BLOCK_ELEMS) : rowCapacity;
		for (uint32_t rowOffset = 0U; rowOffset < curM; rowOffset += alignedRowCapacity) {
			const uint32_t rowsThis = Min(alignedRowCapacity, curM - rowOffset);
			const uint32_t tileElems = rowsThis * curN;
			const bool useNarrowPostprocess = rowsThis % FP32_BLOCK_ELEMS == 0U &&
				curN % FP32_BLOCK_ELEMS == 0U && curN <= DUAL_AIV_NARROW_N_LIMIT;
			const uint32_t tokenScaleOffset = curN;

			LocalTensor<float> scaleLocal;
			if (scaleLen_ != 1U || useNarrowPostprocess) {
				scaleLocal = vecQueScale_.AllocTensor<float>();
				if (scaleLen_ != 1U) {
					DataCopyExtParams scaleCopyParams{
						1U, static_cast<uint32_t>(curN * sizeof(float)), 0U, 0U, 0U};
					DataCopyPadExtParams<float> scalePadParams{false, 0U, 0U, 0.0f};
					DataCopyPad(scaleLocal, scaleGm_[globalNOffset], scaleCopyParams, scalePadParams);
				}
				if (useNarrowPostprocess) {
					DataCopyExtParams tokenCopyParams{
						1U, static_cast<uint32_t>(rowsThis * sizeof(float)), 0U, 0U, 0U};
					DataCopyPadExtParams<float> tokenPadParams{false, 0U, 0U, 0.0f};
					DataCopyPad(scaleLocal[tokenScaleOffset],
						pertokenScaleGm_[globalMOffset + rowOffset], tokenCopyParams, tokenPadParams);
				}
				vecQueScale_.EnQue<float>(scaleLocal);
				scaleLocal = vecQueScale_.DeQue<float>();
			}
			const float scaleScalar = scaleLen_ == 1U ? scaleGm_.GetValue(0U) : 1.0f;

			LocalTensor<int32_t> srcLocal = vecQueSrc_.AllocTensor<int32_t>();
			DataCopyExtParams copyInParams{
				static_cast<uint16_t>(rowsThis),
				static_cast<uint32_t>(curN * sizeof(int32_t)),
				static_cast<uint32_t>((n_ - curN) * sizeof(int32_t)),
				0U,
				0U};
			DataCopyPadExtParams<int32_t> copyInPadParams{false, 0U, 0U, 0};
			const uint64_t inputOffset =
				static_cast<uint64_t>(globalMOffset + rowOffset) * n_ + globalNOffset;
			DataCopyPad(srcLocal, mmOutGm_[inputOffset], copyInParams, copyInPadParams);
			vecQueSrc_.EnQue<int32_t>(srcLocal);
			srcLocal = vecQueSrc_.DeQue<int32_t>();

			LocalTensor<float> fp32Local = vecFp32Tmp_.Get<float>();
			LocalTensor<bfloat16_t> outLocal = vecQueOut_.AllocTensor<bfloat16_t>();
			Cast(fp32Local, srcLocal, RoundMode::CAST_RINT, tileElems);
			PipeBarrier<PIPE_V>();
			if (useNarrowPostprocess) {
				if (scaleLen_ == 1U) {
					Muls(fp32Local, fp32Local, scaleScalar, tileElems);
				} else {
					BinaryRepeatParams rowBroadcastParams;
					const uint16_t rowBlocks = static_cast<uint16_t>(curN / FP32_BLOCK_ELEMS);
					rowBroadcastParams.dstBlkStride = 1;
					rowBroadcastParams.src0BlkStride = 1;
					rowBroadcastParams.src1BlkStride = 1;
					rowBroadcastParams.dstRepStride = rowBlocks;
					rowBroadcastParams.src0RepStride = rowBlocks;
					rowBroadcastParams.src1RepStride = 0;
					for (uint32_t columnOffset = 0U; columnOffset < curN;
						columnOffset += VECTOR_FP32_ELEMS) {
						const uint64_t mask = Min(VECTOR_FP32_ELEMS, curN - columnOffset);
						Mul(fp32Local[columnOffset], fp32Local[columnOffset], scaleLocal[columnOffset],
							mask, static_cast<uint8_t>(rowsThis), rowBroadcastParams);
					}
				}
				PipeBarrier<PIPE_V>();
				LocalTensor<float> tokenBroadcast = srcLocal.ReinterpretCast<float>();
				LocalTensor<float> tokenScaleLocal = scaleLocal[tokenScaleOffset];
				Brcb(tokenBroadcast, tokenScaleLocal,
					static_cast<uint8_t>(rowsThis / FP32_BLOCK_ELEMS), {1, FP32_BLOCK_ELEMS});
				PipeBarrier<PIPE_V>();
				BinaryRepeatParams columnBroadcastParams;
				const uint16_t rowBlocks = static_cast<uint16_t>(curN / FP32_BLOCK_ELEMS);
				columnBroadcastParams.dstBlkStride = rowBlocks;
				columnBroadcastParams.src0BlkStride = rowBlocks;
				columnBroadcastParams.src1BlkStride = 1;
				columnBroadcastParams.dstRepStride = 1;
				columnBroadcastParams.src0RepStride = 1;
				columnBroadcastParams.src1RepStride = 0;
				for (uint32_t localRowOffset = 0U; localRowOffset < rowsThis;
					localRowOffset += FP32_BLOCK_ELEMS) {
					const uint64_t mask =
						Min(FP32_BLOCK_ELEMS, rowsThis - localRowOffset) * FP32_BLOCK_ELEMS;
					Mul(fp32Local[localRowOffset * curN], fp32Local[localRowOffset * curN],
						tokenBroadcast[localRowOffset * FP32_BLOCK_ELEMS], mask,
						static_cast<uint8_t>(rowBlocks), columnBroadcastParams);
				}
			} else {
				if (scaleLen_ != 1U) {
					for (uint32_t row = 0U; row < rowsThis; ++row) {
						const uint32_t localOffset = row * curN;
						Mul(fp32Local[localOffset], fp32Local[localOffset], scaleLocal, curN);
					}
					PipeBarrier<PIPE_V>();
				}
				for (uint32_t row = 0U; row < rowsThis; ++row) {
					const uint32_t localOffset = row * curN;
					const float tokenScale = pertokenScaleGm_.GetValue(globalMOffset + rowOffset + row);
					Muls(fp32Local[localOffset], fp32Local[localOffset],
						scaleLen_ == 1U ? scaleScalar * tokenScale : tokenScale, curN);
				}
			}
			PipeBarrier<PIPE_V>();
			Cast(outLocal, fp32Local, RoundMode::CAST_RINT, tileElems);
			PipeBarrier<PIPE_V>();
			vecQueOut_.EnQue<bfloat16_t>(outLocal);
			outLocal = vecQueOut_.DeQue<bfloat16_t>();
			DataCopyExtParams copyOutParams{
				static_cast<uint16_t>(rowsThis),
				static_cast<uint32_t>(curN * sizeof(bfloat16_t)),
				0U,
				static_cast<uint32_t>((n_ - curN) * sizeof(bfloat16_t)),
				0U};
			DataCopyPad(outGm_[static_cast<uint64_t>(globalMOffset + rowOffset) * n_ + globalNOffset],
				outLocal, copyOutParams);
			vecQueOut_.FreeTensor<bfloat16_t>(outLocal);
			vecQueSrc_.FreeTensor<int32_t>(srcLocal);
			if (scaleLen_ != 1U || useNarrowPostprocess) {
				vecQueScale_.FreeTensor<float>(scaleLocal);
			}
		}
	}

	__aicore__ inline void ScaleAndStore(
		uint32_t globalMOffset,
		uint32_t globalNOffset,
		uint32_t curM,
		uint32_t curN)
	{
		const bool wideRow = curN % FP32_BLOCK_ELEMS == 0U && curM % FP32_BLOCK_ELEMS == 0U;
		const bool useWideRowPath = wideRow && curN >= 64U && TRANS_X1 == false && scaleLen_ != 1U;
		const uint32_t tokenScaleOffset = curN;
		LocalTensor<float> scaleLocal;
		if (useWideRowPath || scaleLen_ != 1U) {
			scaleLocal = vecQueScale_.AllocTensor<float>();
			if (scaleLen_ != 1U) {
				DataCopyExtParams scaleCopyParams{1, static_cast<uint32_t>(curN * sizeof(float)), 0, 0, 0};
				DataCopyPadExtParams<float> scalePadParams{false, 0, 0, 0.0f};
				DataCopyPad(scaleLocal, scaleGm_[globalNOffset], scaleCopyParams, scalePadParams);
			}
			if (useWideRowPath) {
				DataCopyExtParams tokenCopyParams{
					1, static_cast<uint32_t>(curM * sizeof(float)), 0, 0, 0};
				DataCopyPadExtParams<float> tokenPadParams{false, 0, 0, 0.0f};
				DataCopyPad(scaleLocal[tokenScaleOffset], pertokenScaleGm_[globalMOffset],
					tokenCopyParams, tokenPadParams);
			}
			vecQueScale_.EnQue<float>(scaleLocal);
			scaleLocal = vecQueScale_.DeQue<float>();
		}
		const float scaleScalar = scaleLen_ == 1U ? scaleGm_.GetValue(0) : 1.0f;
		LocalTensor<float> fp32Local = vecFp32Tmp_.Get<float>();

		if (useWideRowPath) {
			const uint32_t tileElems = curM * curN;
			LocalTensor<int32_t> srcLocal = vecQueSrc_.AllocTensor<int32_t>();
			DataCopyExtParams copyInParams{
				static_cast<uint16_t>(curM),
				static_cast<uint32_t>(curN * sizeof(int32_t)),
				0, 0, 0};
			DataCopyPadExtParams<int32_t> copyInPadParams{false, 0, 0, 0};
			const uint64_t inputOffset =
				static_cast<uint64_t>(globalMOffset) * n_ + globalNOffset;
			DataCopyPad(srcLocal, mmOutGm_[inputOffset], copyInParams, copyInPadParams);
			vecQueSrc_.EnQue<int32_t>(srcLocal);
			srcLocal = vecQueSrc_.DeQue<int32_t>();
			Cast(fp32Local, srcLocal, RoundMode::CAST_RINT, tileElems);
			PipeBarrier<PIPE_V>();
			if (scaleLen_ == 1U) {
				Muls(fp32Local, fp32Local, scaleScalar, tileElems);
			} else {
				BinaryRepeatParams rowBroadcastParams;
				const uint16_t rowBlocks = static_cast<uint16_t>(curN / FP32_BLOCK_ELEMS);
				rowBroadcastParams.dstBlkStride = 1;
				rowBroadcastParams.src0BlkStride = 1;
				rowBroadcastParams.src1BlkStride = 1;
				rowBroadcastParams.dstRepStride = rowBlocks;
				rowBroadcastParams.src0RepStride = rowBlocks;
				rowBroadcastParams.src1RepStride = 0;
				for (uint32_t columnOffset = 0U; columnOffset < curN;
					columnOffset += VECTOR_FP32_ELEMS) {
					const uint64_t mask = Min(VECTOR_FP32_ELEMS, curN - columnOffset);
					Mul(fp32Local[columnOffset], fp32Local[columnOffset], scaleLocal[columnOffset],
						mask, static_cast<uint8_t>(curM), rowBroadcastParams);
				}
			}
			PipeBarrier<PIPE_V>();
			LocalTensor<float> tokenBroadcast = srcLocal.ReinterpretCast<float>();
			LocalTensor<float> tokenScaleLocal = scaleLocal[tokenScaleOffset];
			Brcb(tokenBroadcast, tokenScaleLocal,
				static_cast<uint8_t>(curM / FP32_BLOCK_ELEMS), {1, FP32_BLOCK_ELEMS});
			PipeBarrier<PIPE_V>();
			BinaryRepeatParams columnBroadcastParams;
			const uint16_t rowBlocks = static_cast<uint16_t>(curN / FP32_BLOCK_ELEMS);
			columnBroadcastParams.dstBlkStride = rowBlocks;
			columnBroadcastParams.src0BlkStride = rowBlocks;
			columnBroadcastParams.src1BlkStride = 1;
			columnBroadcastParams.dstRepStride = 1;
			columnBroadcastParams.src0RepStride = 1;
			columnBroadcastParams.src1RepStride = 0;
			for (uint32_t rowOffset = 0U; rowOffset < curM; rowOffset += FP32_BLOCK_ELEMS) {
				const uint64_t mask = Min(FP32_BLOCK_ELEMS, curM - rowOffset) * FP32_BLOCK_ELEMS;
				Mul(fp32Local[rowOffset * curN], fp32Local[rowOffset * curN],
					tokenBroadcast[rowOffset * FP32_BLOCK_ELEMS], mask,
					static_cast<uint8_t>(rowBlocks), columnBroadcastParams);
			}
			PipeBarrier<PIPE_V>();
			LocalTensor<bfloat16_t> outLocal = vecQueOut_.AllocTensor<bfloat16_t>();
			Cast(outLocal, fp32Local, RoundMode::CAST_RINT, tileElems);
			PipeBarrier<PIPE_V>();
			vecQueOut_.EnQue<bfloat16_t>(outLocal);
			outLocal = vecQueOut_.DeQue<bfloat16_t>();
			DataCopyExtParams copyOutParams{
				static_cast<uint16_t>(curM),
				static_cast<uint32_t>(curN * sizeof(bfloat16_t)),
				0,
				static_cast<uint32_t>((n_ - curN) * sizeof(bfloat16_t)),
				0};
			DataCopyPad(outGm_[static_cast<uint64_t>(globalMOffset) * n_ + globalNOffset],
				outLocal, copyOutParams);
			vecQueOut_.FreeTensor<bfloat16_t>(outLocal);
			vecQueSrc_.FreeTensor<int32_t>(srcLocal);
			vecQueScale_.FreeTensor<float>(scaleLocal);
			return;
		}

		for (uint32_t row = 0U; row < curM; ++row) {
			LocalTensor<int32_t> srcLocal = vecQueSrc_.AllocTensor<int32_t>();
			DataCopyExtParams copyInParams{1, static_cast<uint32_t>(curN * sizeof(int32_t)), 0, 0, 0};
			DataCopyPadExtParams<int32_t> copyInPadParams{false, 0, 0, 0};
			const uint64_t inputOffset = static_cast<uint64_t>(globalMOffset + row) * OutputStride() + globalNOffset;
			DataCopyPad(srcLocal, mmOutGm_[inputOffset], copyInParams, copyInPadParams);
			vecQueSrc_.EnQue<int32_t>(srcLocal);
			srcLocal = vecQueSrc_.DeQue<int32_t>();

			Cast(fp32Local, srcLocal, RoundMode::CAST_RINT, curN);
			PipeBarrier<PIPE_V>();
			if (scaleLen_ == 1U) {
				const float tokenScale = pertokenScaleGm_.GetValue(globalMOffset + row);
				Muls(fp32Local, fp32Local, scaleScalar * tokenScale, curN);
			} else {
				Mul(fp32Local, fp32Local, scaleLocal, curN);
				PipeBarrier<PIPE_V>();
				const float tokenScale = pertokenScaleGm_.GetValue(globalMOffset + row);
				Muls(fp32Local, fp32Local, tokenScale, curN);
			}
			PipeBarrier<PIPE_V>();

			LocalTensor<bfloat16_t> outLocal = vecQueOut_.AllocTensor<bfloat16_t>();
			Cast(outLocal, fp32Local, RoundMode::CAST_RINT, curN);
			PipeBarrier<PIPE_V>();
			vecQueOut_.EnQue<bfloat16_t>(outLocal);
			outLocal = vecQueOut_.DeQue<bfloat16_t>();
			DataCopyExtParams copyOutParams{1, static_cast<uint32_t>(curN * sizeof(bfloat16_t)), 0, 0, 0};
			DataCopyPad(outGm_[static_cast<uint64_t>(globalMOffset + row) * n_ + globalNOffset],
				outLocal, copyOutParams);
			vecQueOut_.FreeTensor<bfloat16_t>(outLocal);
			vecQueSrc_.FreeTensor<int32_t>(srcLocal);
		}

		if (scaleLen_ != 1U) {
			vecQueScale_.FreeTensor<float>(scaleLocal);
		}
	}

	__aicore__ inline uint32_t CeilDiv(uint32_t value, uint32_t factor) const
	{
		return (value + factor - 1U) / factor;
	}

	__aicore__ inline uint64_t CeilDiv64(uint64_t value, uint64_t factor) const
	{
		return (value + factor - 1U) / factor;
	}

	__aicore__ inline uint32_t Min(uint32_t lhs, uint32_t rhs) const
	{
		return lhs < rhs ? lhs : rhs;
	}

	__aicore__ inline uint32_t Max(uint32_t lhs, uint32_t rhs) const
	{
		return lhs > rhs ? lhs : rhs;
	}

	__aicore__ inline uint64_t Min64(uint64_t lhs, uint64_t rhs) const
	{
		return lhs < rhs ? lhs : rhs;
	}

	__aicore__ inline uint32_t AlignUp(uint32_t value, uint32_t align) const
	{
		return (value + align - 1U) / align * align;
	}

	__aicore__ inline uint64_t AlignUp64(uint64_t value, uint64_t align) const
	{
		return (value + align - 1U) / align * align;
	}

	__aicore__ inline uint32_t OutputStride() const
	{
		if constexpr (HAND_SINGLE_COLUMN) { return 16U; }
		if (PaddedRowMajorBStride() > 128U) {
			if constexpr (NZ_STAGE_B && PRIVATE_PACKED_C) { return PaddedRowMajorBStride(); }
			return 256U;
		}
		if constexpr (HAND_PACKED_SPLIT_K && USE_PACKED_A && !ENABLE_EXTRA_B_PACK &&
			!TRANS_X1 && !TRANS_X2) {
			if (separatePartials_ && n_ > 64U && n_ <= 128U) { return 128U; }
		}
		return PaddedRowMajorBStride() != 0U ? PaddedRowMajorBStride() :
			(PaddedTransposedBN() != 0U ? PaddedTransposedBN() : n_);
	}

	__aicore__ inline uint32_t OutputPlaneCount() const
	{
		if constexpr (PRIVATE_PACKED_C && ATOMIC_PLANES > 0U) {
			return Min(ATOMIC_PLANES, usedCoreNum_);
		}
		return separatePartials_ ? CeilDiv(k_, singleCoreK_) : 1U;
	}

	__aicore__ inline uint32_t PaddedTransposedBN() const
	{
		if constexpr (USE_PACKED_B) { return paddedTransposedBN_; }
		return 0U;
	}

	__aicore__ inline uint32_t PackedBPanelN() const
	{
		return PaddedTransposedBN() != 0U ? PaddedTransposedBN() : singleCoreN_;
	}

	__aicore__ inline bool UseStagedPack() const
	{
		if constexpr (STAGED_PACK) { return stagedPack_; }
		return false;
	}

	__aicore__ inline uint32_t PaddedRowMajorBStride() const
	{
		if constexpr (ENABLE_EXTRA_B_PACK && USE_PACKED_A && !TRANS_X2) {
			return paddedRowMajorBStride_;
		}
		return 0U;
	}

	__aicore__ inline uint64_t TransposedBKSplitBytes() const
	{
		if constexpr (ENABLE_EXTRA_B_PACK && USE_PACKED_A && TRANS_X2 && !USE_PACKED_B) {
			return transposedBKSplitWorkspaceBytes_;
		}
		return 0UL;
	}

	__aicore__ inline uint64_t GetAOffset(uint32_t mOffset, uint32_t kOffset) const
	{
		return TRANS_X1 ? static_cast<uint64_t>(kOffset) * m_ + mOffset :
			static_cast<uint64_t>(mOffset) * k_ + kOffset;
	}

	__aicore__ inline uint64_t GetBOffset(uint32_t nOffset, uint32_t kOffset) const
	{
		return TRANS_X2 ? static_cast<uint64_t>(nOffset) * k_ + kOffset :
			static_cast<uint64_t>(kOffset) * n_ + nOffset;
	}

	static constexpr uint32_t BUFFER_NUM = 1;
	static constexpr uint32_t DATA_COPY_BLOCK_BYTES = 32;
	static constexpr uint32_t FP32_BLOCK_ELEMS = 8;
	static constexpr uint32_t BF16_BLOCK_ELEMS = 16;
	static constexpr uint32_t VECTOR_FP32_ELEMS = 64;
	static constexpr uint32_t DUAL_AIV_POST_TILE_ELEMS = 16384;
	static constexpr uint32_t DUAL_AIV_POST_MAX_M = 128;
	static constexpr uint32_t DUAL_AIV_NARROW_N_LIMIT = 256;
	static constexpr uint32_t DUAL_AIV_SCALE_BUFFER_ELEMS =
		DUAL_AIV_NARROW_N_LIMIT + DUAL_AIV_POST_MAX_M;
	static constexpr uint32_t CLEAR_BUFFER_BYTES = 8192;
	static constexpr uint16_t CLEAR_BUFFER_BLOCKS = CLEAR_BUFFER_BYTES / 32;
	static constexpr uint32_t PACK_A_BASE_M = 16;
	// Two pack slots must leave room for postprocessing in the 192KiB UB.
	static constexpr uint32_t PACK_A_BASE_K = 4096;
	static constexpr uint32_t PACK_A_BUFFER_BYTES = PACK_A_BASE_M * PACK_A_BASE_K;
	static constexpr uint32_t PACK_A_PIPELINE_SLOTS = 2;
	static constexpr uint32_t PACK_A_PIPELINE_BUFFER_BYTES = PACK_A_PIPELINE_SLOTS * PACK_A_BUFFER_BYTES;
	static constexpr uint32_t PACK_A_LOCAL_SLOT_K = 4096;
	static constexpr uint32_t PACK_A_LOCAL_SLOT_BYTES = PACK_A_BASE_M * PACK_A_LOCAL_SLOT_K;
	static constexpr uint32_t PACK_B_BASE_N = 16;
	static constexpr uint32_t PACK_B_BASE_K = 4096;
	static constexpr uint32_t PACK_B_SLOT_BYTES = PACK_B_BASE_N * PACK_B_BASE_K;
	static constexpr uint32_t PACK_B_BUFFER_BYTES = 2U * PACK_B_SLOT_BYTES;
	static constexpr uint32_t NARROW_PAD_ROW_BYTES = 64;
	static constexpr uint32_t NARROW_PACK_ROWS_PER_TILE = 512;
	static constexpr uint32_t PACKED_POSTPROCESS_M_TILE = HAND_SINGLE_COLUMN ? 16U : 4U;
	static constexpr uint64_t PACKED_WORKSPACE_ALIGN = 512;
	static constexpr uint32_t EVENT_ID_PACK_A_TO_CUBE = 8;
	static constexpr uint32_t EVENT_ID_CUBE_TO_VEC = 4;

	matmul::MatmulImpl<AMatmulType, BMatmulType, CMatmulType, BiasMatmulType, MM_CFG> mm_;
	TPipe* pipe_ = nullptr;
	TQue<QuePosition::VECIN, 1> vecQueSrc_;
	TQue<QuePosition::VECIN, 1> vecQueScale_;
	TQue<QuePosition::VECOUT, 1> vecQueOut_;
	TBuf<TPosition::VECCALC> vecFp32Tmp_;
	TBuf<TPosition::VECCALC> packABuf_;
	TBuf<TPosition::VECCALC> packBBuf_;
	TBuf<TPosition::VECCALC> partialReduceBuf_;
	TBuf<TPosition::TSCM> clearBuf_;
	GlobalTensor<int8_t> x1Gm_;
	GlobalTensor<int8_t> x2Gm_;
	GlobalTensor<int8_t> aPackedGm_;
	GlobalTensor<int8_t> packedBGm_;
	GlobalTensor<int8_t> paddedRowMajorBGm_;
	GlobalTensor<int8_t> transposedBKSplitGm_;
	GlobalTensor<int8_t> narrowPackedAGm_;
	GlobalTensor<int8_t> narrowPackedBGm_;
	GlobalTensor<int32_t> mmOutGm_;
	GlobalTensor<float> scaleGm_;
	GlobalTensor<float> pertokenScaleGm_;
	GlobalTensor<bfloat16_t> outGm_;
	uint32_t blockIdx_ = 0;
	uint32_t subBlockIdx_ = 0;
	uint32_t usedCoreNum_ = 0;
	uint32_t m_ = 0;
	uint32_t n_ = 0;
	uint32_t k_ = 0;
	uint32_t scaleLen_ = 0;
	uint32_t singleCoreM_ = 0;
	uint32_t singleCoreN_ = 0;
	uint32_t singleCoreK_ = 0;
	uint32_t baseM_ = 0;
	uint32_t baseN_ = 0;
	uint32_t ubNAligned_ = 0;
	uint64_t aPackedWorkspaceBytes_ = 0;
	uint64_t packedBWorkspaceBytes_ = 0;
	uint32_t paddedRowMajorBStride_ = 0;
	uint32_t paddedTransposedBN_ = 0;
	bool separatePartials_ = false;
	bool directWideA_ = false;
	bool prefetchRawA_ = false;
	uint64_t transposedBKSplitWorkspaceBytes_ = 0;
	bool stagedPack_ = false;
	bool nzBankPending_[2] = {false, false};
	uint32_t nzBankCursor_ = 0U;
	TCubeTiling paddedMatmulTiling_;
	uint64_t narrowPackedAWorkspaceBytes_ = 0;
	uint64_t narrowPackedBWorkspaceBytes_ = 0;
};

template <bool TRANS_X1, bool TRANS_X2, bool ENABLE_ALIGNED_PACK_A = false,
	bool ENABLE_ALIGNED_PACK_B = false,
	const auto& MM_CFG = QBM_CFG_MDL_INTRINSICS,
	bool ENABLE_PERSISTENT_PANEL_MATMUL = false,
	bool ENABLE_FULL_PACKED_B_PANEL_PIPELINE = false,
	bool ENABLE_FULL_PACKED_A_PANEL_PIPELINE = false,
	bool FIXPIPE_COLUMN_SCALE = false,
	bool ENABLE_C_PANEL_PREFETCH = false,
	bool CACHE_C_PANEL_SCALE_TOKENS = false,
	bool COLUMN_TOKEN_SCALE_MUL = false,
	bool HAND_MMAD = false, bool PANEL_MMAD = false, bool RESIDENT_FT_A0 = false>
class QuantBatchMatMulV3CompactLongAxis {
public:
	using AMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int8_t, TRANS_X1>;
	using BMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int8_t, TRANS_X2>;
	using CMatmulType = AscendC::Std::conditional_t<FIXPIPE_COLUMN_SCALE,
		matmul::MatmulType<TPosition::VECIN, CubeFormat::ND, half>,
		matmul::MatmulType<TPosition::VECIN, CubeFormat::ND, int32_t>>;
	using BiasMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;

	__aicore__ inline QuantBatchMatMulV3CompactLongAxis() {}

	__aicore__ inline void Init(
		GM_ADDR x1,
		GM_ADDR x2,
		GM_ADDR scale,
		GM_ADDR pertokenScale,
		GM_ADDR out,
		GM_ADDR userWorkspace,
		TPipe* pipe,
		const QuantBatchMatMulV3TilingData* tilingData)
	{
		if ASCEND_IS_AIV {
			blockIdx_ = static_cast<uint32_t>(GetBlockIdx()) / static_cast<uint32_t>(GetTaskRation());
		} else {
			blockIdx_ = static_cast<uint32_t>(GetBlockIdx());
		}
		pipe_ = pipe;
		m_ = static_cast<uint32_t>(tilingData->m);
		n_ = static_cast<uint32_t>(tilingData->n);
		k_ = static_cast<uint32_t>(tilingData->k);
		scaleLen_ = static_cast<uint32_t>(tilingData->scaleLen);
		singleCoreM_ = static_cast<uint32_t>(tilingData->matmulTiling.singleCoreM);
		singleCoreN_ = static_cast<uint32_t>(tilingData->matmulTiling.singleCoreN);
		baseM_ = static_cast<uint32_t>(tilingData->matmulTiling.baseM);
		baseN_ = static_cast<uint32_t>(tilingData->matmulTiling.baseN);
		usedCoreNum_ = static_cast<uint32_t>(tilingData->matmulTiling.usedCoreNum);
		packA_ = TRANS_X1 && m_ > AXIS_API_LIMIT;
		packB_ = !TRANS_X2 && n_ > AXIS_API_LIMIT;
		if constexpr (HAND_MMAD) {
			if (n_ % 2U == 0U && n_ / 2U <= 65535U) { packB_ = false; }
		}

		if (blockIdx_ >= usedCoreNum_ || singleCoreM_ == 0U || singleCoreN_ == 0U) {
			return;
		}

		mBlocks_ = CeilDiv(m_, singleCoreM_);
		nBlocks_ = CeilDiv(n_, singleCoreN_);
		outputBlocks_ = static_cast<uint64_t>(mBlocks_) * nBlocks_;
		const uint32_t packedAWorkspaceStride = ENABLE_FULL_PACKED_A_PANEL_PIPELINE ?
			PACKED_A_PIPELINE_SLOTS * GetOutputMPanelSize() : singleCoreM_;
		packedAWorkspaceBytes_ = packA_ ? AlignUp64(
			static_cast<uint64_t>(mBlocks_) * packedAWorkspaceStride * k_, WORKSPACE_ALIGN) : 0U;
		const uint32_t packedBWorkspaceStrideN = GetPackedBWorkspaceStrideN();
		packedBWorkspaceBytes_ = packB_ ? AlignUp64(
			static_cast<uint64_t>(nBlocks_) * packedBWorkspaceStrideN * k_, WORKSPACE_ALIGN) : 0U;
		const uint32_t outputWorkspaceStrideM = ENABLE_FULL_PACKED_A_PANEL_PIPELINE ?
			OUTPUT_M_PIPELINE_SLOTS * GetOutputMPanelSize() : singleCoreM_;
		outputBlockElems_ = static_cast<uint64_t>(outputWorkspaceStrideM) * singleCoreN_;

		x1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1),
			static_cast<uint64_t>(tilingData->x1Dim0) * static_cast<uint64_t>(tilingData->x1Dim1));
		x2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2),
			static_cast<uint64_t>(tilingData->x2Dim0) * static_cast<uint64_t>(tilingData->x2Dim1));
		if constexpr (ENABLE_ALIGNED_PACK_B) {
			if (packB_) {
				x2Gm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
			}
		}
		// A single N block makes the original A a one-pass source. Bypass only large streams.
		if (packA_ && nBlocks_ == 1U &&
			static_cast<uint64_t>(m_) * k_ * sizeof(int8_t) >= QBM_PACKED_A_L2_BYPASS_MIN_BYTES) {
			x1Gm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
		}
		if constexpr (TRANS_X2) {
			const bool streamTransposedB = !packA_ && !packB_ && mBlocks_ == 1U &&
				singleCoreN_ > OUTPUT_PANEL_N &&
				singleCoreN_ <= OUTPUT_PANEL_N * MAX_OUTPUT_PANELS;
			if (streamTransposedB) {
				x2Gm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
			}
		}
		scaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale), scaleLen_);
		scaleBitsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(scale), scaleLen_);
		pertokenScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pertokenScale), m_);
		outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out), static_cast<uint64_t>(m_) * n_);

		uint64_t workspaceOffset = 0U;
		if (packA_) {
			packedAGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(userWorkspace + workspaceOffset),
				packedAWorkspaceBytes_);
			workspaceOffset += packedAWorkspaceBytes_;
		}
		if (packB_) {
			packedBGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(userWorkspace + workspaceOffset),
				packedBWorkspaceBytes_);
			workspaceOffset += packedBWorkspaceBytes_;
		}
		mmOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(userWorkspace + workspaceOffset),
			outputBlocks_ * outputBlockElems_);
		if constexpr (FIXPIPE_COLUMN_SCALE) {
			mmScaledOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(userWorkspace + workspaceOffset),
				outputBlocks_ * outputBlockElems_);
			workspaceOffset += AlignUp64(outputBlocks_ * outputBlockElems_ * sizeof(half), WORKSPACE_ALIGN);
			quantScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(userWorkspace + workspaceOffset),
				outputBlocks_ * singleCoreN_);
		}

		if constexpr (!HAND_MMAD && !PANEL_MMAD) {
			if (!UseHandLongM()) {
				mm_.SetSubBlockIdx(0);
				mm_.Init(&(tilingData->matmulTiling), pipe_);
			}
		}
		if ASCEND_IS_AIV {
			if constexpr (ENABLE_C_PANEL_PREFETCH) {
				pipe_->InitBuffer(vecQueSrc_, BUFFER_NUM, PREFETCH_PRIMARY_BYTES);
				pipe_->InitBuffer(vecFp32Tmp_, PREFETCH_FP32_WORK_BYTES);
			} else {
				pipe_->InitBuffer(vecQueSrc_, BUFFER_NUM, POST_TILE_ELEMS * sizeof(int32_t));
				const uint32_t scaleBufferElems = singleCoreN_ > NARROW_POST_N_LIMIT ?
					POST_N_TILE : BASE_POST_N_TILE;
				// Token scales are cached per post tile, not per M block.
				const uint32_t wideScaleElems = Max(scaleBufferElems + POST_M_TILE,
					AlignUp(Min(singleCoreM_, NARROW_POST_M_TILE), FP32_BLOCK_ELEMS) +
						AlignUp(Min(singleCoreN_, POST_N_TILE), FP32_BLOCK_ELEMS));
				pipe_->InitBuffer(vecQueScale_, BUFFER_NUM, wideScaleElems * sizeof(float));
				pipe_->InitBuffer(vecQueOut_, BUFFER_NUM, POST_TILE_ELEMS * sizeof(bfloat16_t));
				pipe_->InitBuffer(vecFp32Tmp_, POST_TILE_ELEMS * sizeof(float));
			}
			pipe_->InitBuffer(vecTokenScaleCache_, POST_M_TILE * sizeof(float));
		}
	}

	__aicore__ inline void Process()
	{
		if (blockIdx_ >= usedCoreNum_ || m_ == 0U || n_ == 0U || k_ == 0U ||
			singleCoreM_ == 0U || singleCoreN_ == 0U || baseM_ == 0U || baseN_ == 0U ||
			outputBlocks_ == 0U) {
			return;
		}

		if ASCEND_IS_AIV {
			PrepareFixpipeColumnScale(blockIdx_);
		}

		if constexpr (HAND_MMAD) {
			if ASCEND_IS_AIV {
				PackInputs(blockIdx_);
				CrossCoreSetFlag<2, PIPE_MTE3>(PACK_READY_FLAG);
			}
			if ASCEND_IS_AIC {
				CrossCoreWaitFlag<2, PIPE_MTE2>(PACK_READY_FLAG);
				const uint32_t nb = blockIdx_ / mBlocks_;
				auto b = packB_ ? packedBGm_[static_cast<uint64_t>(nb) * k_ * singleCoreN_] :
					x2Gm_[GetBOffset(nb * singleCoreN_)];
				QuantBatchMatMulV3Mmad<false, false, 7, true, false, false, 4, 1, true> engine;
				engine.Compute(x1Gm_, b,
					mmOutGm_[static_cast<uint64_t>(blockIdx_) * outputBlockElems_],
					Min(singleCoreM_, m_), Min(singleCoreN_, n_ - nb * singleCoreN_), k_, k_,
					packB_ ? singleCoreN_ : n_, singleCoreN_, false, packB_ ? 0U : CUBE_READY_FLAG);
				if (packB_) { CrossCoreSetFlag<2, PIPE_FIX>(CUBE_READY_FLAG); }
			}
			if ASCEND_IS_AIV {
				if (packB_) {
					CrossCoreWaitFlag<2, PIPE_MTE2>(CUBE_READY_FLAG);
					ScaleAndStoreBlock(blockIdx_);
				} else {
					const uint32_t nb = blockIdx_ / mBlocks_;
					const uint32_t nOffset = nb * singleCoreN_;
					const uint32_t blockN = Min(singleCoreN_, n_ - nOffset);
					const uint32_t ratio = static_cast<uint32_t>(GetTaskRation());
					const uint32_t sub = static_cast<uint32_t>(GetSubBlockIdx());
					for (uint32_t ni = 0U; ni < blockN; ni += 256U) {
						CrossCoreWaitFlag<2, PIPE_MTE2>(static_cast<uint16_t>(CUBE_READY_FLAG + (ni / 256U & 1U)));
						if (ni / 256U % ratio == sub) {
							ScaleAndStoreTile<true>(static_cast<uint64_t>(blockIdx_) * outputBlockElems_,
								0U, ni, 0U, nOffset + ni, Min(singleCoreM_, m_),
								Min(256U, blockN - ni), singleCoreN_);
						}
					}
				}
			}
			return;
		}

		if constexpr (PANEL_MMAD && TRANS_X2) {
			if (m_ == singleCoreM_ && singleCoreM_ <= 64 && k_ <= 512) {
				ProcessStreamingHandN();
				return;
			}
		}

		if (UseOutputMPanelPipeline()) {
			ProcessOutputMPanels(blockIdx_);
			return;
		}

		if (UseOutputPanelPipeline()) {
			ProcessOutputPanels(blockIdx_);
			return;
		}

		const uint32_t outputBlockIdx = blockIdx_;
		if ASCEND_IS_AIV {
			if (packA_ || packB_) {
				PackInputs(outputBlockIdx);
				CrossCoreSetFlag<2, PIPE_MTE3>(PACK_READY_FLAG);
			}
		}

		if ASCEND_IS_AIC {
			if (packA_ || packB_) {
				CrossCoreWaitFlag<2, PIPE_MTE2>(PACK_READY_FLAG);
			}
			ComputeOutputBlock(outputBlockIdx);
			CrossCoreSetFlag<2, PIPE_FIX>(CUBE_READY_FLAG);
		}

		if ASCEND_IS_AIV {
			CrossCoreWaitFlag<2, PIPE_MTE2>(CUBE_READY_FLAG);
			ScaleAndStoreBlock(outputBlockIdx);
		}
	}

private:
	__aicore__ inline void ProcessStreamingHandN()
	{
		const uint32_t nb = blockIdx_ / mBlocks_;
		const uint32_t nOffset = nb * singleCoreN_;
		const uint32_t blockN = Min(singleCoreN_, n_ - nOffset);
		if ASCEND_IS_AIC {
			QuantBatchMatMulV3LongNMmad<true, 512, true, RESIDENT_FT_A0,
				RESIDENT_FT_A0 ? 3U : 2U> engine;
			engine.Compute(x1Gm_, x2Gm_[GetBOffset(nOffset)],
				mmOutGm_[static_cast<uint64_t>(blockIdx_) * outputBlockElems_],
				singleCoreM_, blockN, k_, k_, 256, PACK_READY_FLAG);
		}
		if ASCEND_IS_AIV {
			for (uint32_t ni = 0; ni < blockN; ni += 256) {
				CrossCoreWaitFlag<2, PIPE_MTE2>(
					static_cast<uint16_t>(PACK_READY_FLAG + (ni / 256 & 1U)));
				if (ni / 256 % static_cast<uint32_t>(GetTaskRation()) ==
					static_cast<uint32_t>(GetSubBlockIdx())) {
					ScaleAndStorePanelSingleAiv(blockIdx_, ni, Min(256U, blockN - ni));
				}
			}
		}
	}

	__aicore__ inline void PrepareFixpipeColumnScale(uint32_t outputBlockIdx)
	{
		if constexpr (!FIXPIPE_COLUMN_SCALE) {
			return;
		}
		const uint32_t nBlockIdx = outputBlockIdx / mBlocks_;
		const uint32_t nOffset = nBlockIdx * singleCoreN_;
		const uint32_t curN = Min(singleCoreN_, n_ - nOffset);
		const uint32_t subBlockIdx = static_cast<uint32_t>(GetSubBlockIdx());
		const uint32_t taskRatio = static_cast<uint32_t>(GetTaskRation());
		const uint32_t columnsPerAiv = CeilDiv(curN, taskRatio);
		const uint32_t columnBegin = subBlockIdx * columnsPerAiv;
		if (columnBegin >= curN) {
			return;
		}
		const uint32_t columnCount = Min(columnsPerAiv, curN - columnBegin);
		LocalTensor<uint64_t> encodedScale = vecQueSrc_.AllocTensor<uint64_t>();
		for (uint32_t column = 0U; column < columnCount; ++column) {
			const uint32_t scaleBits = scaleBitsGm_.GetValue(nOffset + columnBegin + column);
			encodedScale.SetValue(column, static_cast<uint64_t>(scaleBits & FIXPIPE_SCALE_MASK));
		}
		const event_t scalarToMte3 =
			static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
		SetFlag<HardEvent::S_MTE3>(scalarToMte3);
		WaitFlag<HardEvent::S_MTE3>(scalarToMte3);
		const uint64_t outputOffset = static_cast<uint64_t>(outputBlockIdx) * singleCoreN_ + columnBegin;
		if (columnCount % UINT64_BLOCK_ELEMS == 0U) {
			DataCopyParams copyOutParams{
				1U, static_cast<uint16_t>(columnCount / UINT64_BLOCK_ELEMS), 0U, 0U};
			DataCopy(quantScaleGm_[outputOffset], encodedScale, copyOutParams);
		} else {
			DataCopyExtParams copyOutParams{
				1U, static_cast<uint32_t>(columnCount * sizeof(uint64_t)), 0U, 0U, 0U};
			DataCopyPad(quantScaleGm_[outputOffset], encodedScale, copyOutParams);
		}
		const event_t mte3ToScalar =
			static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));
		SetFlag<HardEvent::MTE3_S>(mte3ToScalar);
		WaitFlag<HardEvent::MTE3_S>(mte3ToScalar);
		vecQueSrc_.FreeTensor<uint64_t>(encodedScale);
	}

	__aicore__ inline uint32_t GetOutputMPanelSize() const
	{
		if constexpr (ENABLE_ALIGNED_PACK_A && TRANS_X1 && !TRANS_X2) {
			return ALIGNED_PACK_A_OUTPUT_PANEL_M;
		}
		return OUTPUT_PANEL_M;
	}

	__aicore__ inline bool CanStreamPackedAMPanels(
		uint32_t blockM,
		uint32_t outputPanelM) const
	{
		if (blockM < outputPanelM ||
			(!ENABLE_FULL_PACKED_A_PANEL_PIPELINE && blockM == outputPanelM) ||
			blockM % outputPanelM != 0U ||
			outputPanelM % DATA_COPY_BLOCK_BYTES != 0U ||
			singleCoreM_ % DATA_COPY_BLOCK_BYTES != 0U ||
			m_ % DATA_COPY_BLOCK_BYTES != 0U) {
			return false;
		}
		const uint32_t srcGapBytes = m_ - outputPanelM;
		const uint32_t dstGapBytes = singleCoreM_ - outputPanelM;
		const uint64_t panelBytes = static_cast<uint64_t>(k_) * outputPanelM;
		return outputPanelM / DATA_COPY_BLOCK_BYTES <= DATA_COPY_MAX_BLOCKS &&
			srcGapBytes / DATA_COPY_BLOCK_BYTES <= DATA_COPY_MAX_BLOCKS &&
			dstGapBytes / DATA_COPY_BLOCK_BYTES <= DATA_COPY_MAX_BLOCKS &&
			panelBytes >= static_cast<uint64_t>(PACK_BUFFER_BYTES) * MIN_STREAM_PACK_TILES;
	}

	__aicore__ inline bool UseOutputMPanelPipeline() const
	{
		if constexpr (TRANS_X1 && (ENABLE_ALIGNED_PACK_A || TRANS_X2)) {
			const uint64_t packedABlockBytes = static_cast<uint64_t>(singleCoreM_) * k_ * sizeof(int8_t);
			const uint64_t outputBlockBytes =
				static_cast<uint64_t>(singleCoreM_) * singleCoreN_ * sizeof(int32_t);
			const uint32_t outputPanelM = GetOutputMPanelSize();
			return packA_ && !packB_ && singleCoreN_ <= NARROW_POST_N_LIMIT &&
				packedABlockBytes >= MIN_M_PANEL_PACKED_A_BYTES &&
				outputBlockBytes >= MIN_M_PANEL_OUTPUT_BYTES &&
				singleCoreM_ > outputPanelM &&
				singleCoreM_ <= outputPanelM * MAX_OUTPUT_M_PANELS;
		}
		return false;
	}

	__aicore__ inline bool UseOutputPanelPipeline() const
	{
		if constexpr (ENABLE_ALIGNED_PACK_B) {
			const uint32_t outputPanelN = GetOutputNPanelSize();
			const bool directTransposedBPanel = TRANS_X2 && !packA_ && !packB_;
			return (directTransposedBPanel || packB_) && singleCoreN_ > outputPanelN &&
				singleCoreN_ <= outputPanelN * MAX_OUTPUT_PANELS;
		} else {
			return TRANS_X2 && !packA_ && !packB_ && singleCoreN_ > OUTPUT_PANEL_N &&
				singleCoreN_ <= OUTPUT_PANEL_N * MAX_OUTPUT_PANELS;
		}
	}

	__aicore__ inline uint32_t GetOutputNPanelSize() const
	{
		if constexpr (ENABLE_ALIGNED_PACK_B) {
			if (packB_ && usedCoreNum_ * FINE_PANEL_CORE_UTIL_DEN <=
				PHYSICAL_AIC_CORE_NUM * FINE_PANEL_CORE_UTIL_NUM) {
				return ALIGNED_PACK_B_OUTPUT_PANEL_N;
			}
		}
		return OUTPUT_PANEL_N;
	}

	__aicore__ inline uint32_t GetPackedBWorkspaceStrideN() const
	{
		if constexpr (ENABLE_FULL_PACKED_B_PANEL_PIPELINE) {
			return PACKED_B_PIPELINE_SLOTS * ALIGNED_PACK_B_OUTPUT_PANEL_N;
		}
		return singleCoreN_;
	}

	__aicore__ inline uint16_t GetOutputPanelReadyFlag(uint32_t panelIdx) const
	{
		if constexpr (ENABLE_ALIGNED_PACK_B) {
			if (packB_) {
				return static_cast<uint16_t>(CUBE_READY_FLAG - (panelIdx & 1U));
			}
		}
		return static_cast<uint16_t>(PACK_READY_FLAG + (panelIdx & 1U));
	}

	__aicore__ inline void ProcessOutputMPanels(uint32_t outputBlockIdx)
	{
		const uint32_t mBlockIdx = outputBlockIdx % mBlocks_;
		const uint32_t blockMOffset = mBlockIdx * singleCoreM_;
		if (blockMOffset >= m_) {
			return;
		}
		const uint32_t blockM = Min(singleCoreM_, m_ - blockMOffset);
		const uint32_t outputPanelM = GetOutputMPanelSize();
		const uint32_t panelCount = CeilDiv(blockM, outputPanelM);
		if (CanStreamPackedAMPanels(blockM, outputPanelM)) {
			if constexpr (ENABLE_FULL_PACKED_A_PANEL_PIPELINE) {
				if constexpr (ENABLE_C_PANEL_PREFETCH) {
					ProcessPackedAOutputMPanelPrefetchPipeline(outputBlockIdx, mBlockIdx,
						outputPanelM, panelCount);
				} else {
					ProcessPackedAOutputMPanelPipeline(outputBlockIdx, mBlockIdx,
						outputPanelM, panelCount);
				}
			} else {
				ProcessPackedAOutputMPanels(outputBlockIdx, mBlockIdx, blockM,
					outputPanelM, panelCount);
			}
			return;
		}
		if ASCEND_IS_AIV {
			PackInputs(outputBlockIdx);
			CrossCoreSetFlag<2, PIPE_MTE3>(PACK_READY_FLAG);
		}
		if ASCEND_IS_AIC {
			CrossCoreWaitFlag<2, PIPE_MTE2>(PACK_READY_FLAG);
			for (uint32_t panelIdx = 0U; panelIdx < panelCount; ++panelIdx) {
				const uint32_t panelMOffset = panelIdx * outputPanelM;
				const uint32_t panelM = Min(outputPanelM, blockM - panelMOffset);
				ComputeOutputMPanel(outputBlockIdx, panelMOffset, panelM);
				CrossCoreSetFlag<2, PIPE_FIX>(static_cast<uint16_t>(CUBE_READY_FLAG - (panelIdx & 1U)));
			}
		}
		if ASCEND_IS_AIV {
			for (uint32_t panelIdx = 0U; panelIdx < panelCount; ++panelIdx) {
				const uint32_t panelMOffset = panelIdx * outputPanelM;
				const uint32_t panelM = Min(outputPanelM, blockM - panelMOffset);
				CrossCoreWaitFlag<2, PIPE_MTE2>(
					static_cast<uint16_t>(CUBE_READY_FLAG - (panelIdx & 1U)));
				ScaleAndStoreMPanel(outputBlockIdx, panelMOffset, panelM);
			}
		}
	}

	__aicore__ inline void ProcessPackedAOutputMPanels(
		uint32_t outputBlockIdx,
		uint32_t mBlockIdx,
		uint32_t blockM,
		uint32_t outputPanelM,
		uint32_t panelCount)
	{
		if ASCEND_IS_AIV {
			PackAOutputMPanel(mBlockIdx, 0U, outputPanelM);
			CrossCoreSetFlag<2, PIPE_MTE3>(PACK_PANEL_READY_FLAG);
			PackAOutputMPanel(mBlockIdx, outputPanelM, blockM - outputPanelM);
			CrossCoreSetFlag<2, PIPE_MTE3>(PACK_PANEL_READY_FLAG + 1U);
			for (uint32_t panelIdx = 0U; panelIdx < panelCount; ++panelIdx) {
				const uint32_t panelMOffset = panelIdx * outputPanelM;
				const uint32_t panelM = Min(outputPanelM, blockM - panelMOffset);
				CrossCoreWaitFlag<2, PIPE_MTE2>(
					static_cast<uint16_t>(CUBE_READY_FLAG - (panelIdx & 1U)));
				ScaleAndStoreMPanel(outputBlockIdx, panelMOffset, panelM);
			}
		}
		if ASCEND_IS_AIC {
			CrossCoreWaitFlag<2, PIPE_MTE2>(PACK_PANEL_READY_FLAG);
			ComputeOutputMPanel(outputBlockIdx, 0U, outputPanelM);
			CrossCoreSetFlag<2, PIPE_FIX>(CUBE_READY_FLAG);
			CrossCoreWaitFlag<2, PIPE_MTE2>(PACK_PANEL_READY_FLAG + 1U);
			for (uint32_t panelIdx = 1U; panelIdx < panelCount; ++panelIdx) {
				const uint32_t panelMOffset = panelIdx * outputPanelM;
				const uint32_t panelM = Min(outputPanelM, blockM - panelMOffset);
				ComputeOutputMPanel(outputBlockIdx, panelMOffset, panelM);
				CrossCoreSetFlag<2, PIPE_FIX>(
					static_cast<uint16_t>(CUBE_READY_FLAG - (panelIdx & 1U)));
			}
		}
	}

	__aicore__ inline void ProcessPackedAOutputMPanelPipeline(
		uint32_t outputBlockIdx,
		uint32_t mBlockIdx,
		uint32_t outputPanelM,
		uint32_t panelCount)
	{
		if ASCEND_IS_AIV {
			for (uint32_t panelIdx = 0U; panelIdx < Min(panelCount, PACKED_A_PIPELINE_SLOTS); ++panelIdx) {
				const uint32_t panelMOffset = panelIdx * outputPanelM;
				PackAOutputMPanel(mBlockIdx, panelMOffset, outputPanelM);
				CrossCoreSetFlag<2, PIPE_MTE3>(
					static_cast<uint16_t>(PACK_PANEL_READY_FLAG + (panelIdx & 1U)));
			}
			for (uint32_t panelIdx = 0U; panelIdx < panelCount; ++panelIdx) {
				const uint32_t panelMOffset = panelIdx * outputPanelM;
				CrossCoreWaitFlag<2, PIPE_MTE2>(
					static_cast<uint16_t>(CUBE_READY_FLAG - (panelIdx & 1U)));
				const uint32_t nextPanelIdx = panelIdx + PACKED_A_PIPELINE_SLOTS;
				if (nextPanelIdx < panelCount) {
					PackAOutputMPanel(mBlockIdx, nextPanelIdx * outputPanelM, outputPanelM);
					CrossCoreSetFlag<2, PIPE_MTE3>(
						static_cast<uint16_t>(PACK_PANEL_READY_FLAG + (nextPanelIdx & 1U)));
				}
				ScaleAndStoreMPanel(outputBlockIdx, panelMOffset, outputPanelM);
			}
		}
		if ASCEND_IS_AIC {
			for (uint32_t panelIdx = 0U; panelIdx < panelCount; ++panelIdx) {
				const uint32_t panelMOffset = panelIdx * outputPanelM;
				CrossCoreWaitFlag<2, PIPE_MTE2>(
					static_cast<uint16_t>(PACK_PANEL_READY_FLAG + (panelIdx & 1U)));
				ComputeOutputMPanel(outputBlockIdx, panelMOffset, outputPanelM);
				CrossCoreSetFlag<2, PIPE_FIX>(
					static_cast<uint16_t>(CUBE_READY_FLAG - (panelIdx & 1U)));
			}
		}
	}

	__aicore__ inline void ProcessPackedAOutputMPanelPrefetchPipeline(
		uint32_t outputBlockIdx,
		uint32_t mBlockIdx,
		uint32_t outputPanelM,
		uint32_t panelCount)
	{
		if ASCEND_IS_AIV {
			float scaleScalar = 1.0f;
			if constexpr (CACHE_C_PANEL_SCALE_TOKENS) {
				scaleScalar = scaleLen_ == 1U ? scaleGm_.GetValue(0) : 1.0f;
			}
			for (uint32_t panelIdx = 0U; panelIdx < Min(panelCount, PACKED_A_PIPELINE_SLOTS); ++panelIdx) {
				const uint32_t panelMOffset = panelIdx * outputPanelM;
				PackAOutputMPanel(mBlockIdx, panelMOffset, outputPanelM);
				CrossCoreSetFlag<2, PIPE_MTE3>(
					static_cast<uint16_t>(PACK_PANEL_READY_FLAG + (panelIdx & 1U)));
			}
			for (uint32_t panelIdx = 0U; panelIdx < panelCount; ++panelIdx) {
				const uint32_t panelMOffset = panelIdx * outputPanelM;
				CrossCoreWaitFlag<2, PIPE_MTE2>(
					static_cast<uint16_t>(CUBE_READY_FLAG - (panelIdx & 1U)));
				const uint32_t nextPanelIdx = panelIdx + PACKED_A_PIPELINE_SLOTS;
				if (nextPanelIdx < panelCount) {
					PackAOutputMPanel(mBlockIdx, nextPanelIdx * outputPanelM, outputPanelM);
					CrossCoreSetFlag<2, PIPE_MTE3>(
						static_cast<uint16_t>(PACK_PANEL_READY_FLAG + (nextPanelIdx & 1U)));
				}
				PrefetchScaleAndStoreMPanel(outputBlockIdx, panelMOffset, outputPanelM,
					nextPanelIdx < panelCount, scaleScalar);
			}
		}
		if ASCEND_IS_AIC {
			bool bResident = false;
			if constexpr (TRANS_X1 && TRANS_X2) {
				// Only the full-B engine can pin B across all M panels.
				bResident = k_ <= 512U && UseHandLongM();
				if (bResident) {
					QuantBatchMatMulV3LongMFullBMmad engine;
					engine.PreloadB(x2Gm_, n_, k_, k_);
				}
			}
			for (uint32_t panelIdx = 0U; panelIdx < panelCount; ++panelIdx) {
				const uint32_t panelMOffset = panelIdx * outputPanelM;
				CrossCoreWaitFlag<2, PIPE_MTE2>(
					static_cast<uint16_t>(PACK_PANEL_READY_FLAG + (panelIdx & 1U)));
				if (panelIdx >= OUTPUT_M_PIPELINE_SLOTS) {
					CrossCoreWaitFlag<2, PIPE_MTE2>(
						static_cast<uint16_t>(C_PANEL_RELEASE_FLAG + (panelIdx & 1U)));
				}
				const bool deferFixDrain = bResident && panelIdx + 1U < panelCount;
				ComputeOutputMPanel(outputBlockIdx, panelMOffset, outputPanelM, bResident, deferFixDrain);
				CrossCoreSetFlag<2, PIPE_FIX>(
					static_cast<uint16_t>(CUBE_READY_FLAG - (panelIdx & 1U)));
			}
		}
	}

	__aicore__ inline void ProcessOutputPanels(uint32_t outputBlockIdx)
	{
		const uint32_t nBlockIdx = outputBlockIdx / mBlocks_;
		const uint32_t blockNOffset = nBlockIdx * singleCoreN_;
		if (blockNOffset >= n_) {
			return;
		}
		const uint32_t blockN = Min(singleCoreN_, n_ - blockNOffset);
		if constexpr (ENABLE_ALIGNED_PACK_B) {
			const uint32_t outputPanelN = GetOutputNPanelSize();
			const uint32_t panelCount = CeilDiv(blockN, outputPanelN);
			if (CanStreamPackedBHeadAndRemainder(blockN, outputPanelN, panelCount)) {
				if constexpr (ENABLE_FULL_PACKED_B_PANEL_PIPELINE) {
					ProcessPackedBPanelPipeline(outputBlockIdx, nBlockIdx,
						outputPanelN, panelCount);
				} else {
					ProcessPackedBHeadAndRemainder(outputBlockIdx, nBlockIdx, blockN,
						outputPanelN, panelCount);
				}
				return;
			}
			if ASCEND_IS_AIV {
				if (packB_) {
					PackInputs(outputBlockIdx);
					CrossCoreSetFlag<2, PIPE_MTE3>(PACK_READY_FLAG);
				}
			}
			if ASCEND_IS_AIC {
				if (packB_) {
					CrossCoreWaitFlag<2, PIPE_MTE2>(PACK_READY_FLAG);
				}
				for (uint32_t panelIdx = 0U; panelIdx < panelCount; ++panelIdx) {
					const uint32_t panelNOffset = panelIdx * outputPanelN;
					const uint32_t panelN = Min(outputPanelN, blockN - panelNOffset);
					ComputeOutputPanel(outputBlockIdx, panelNOffset, panelN);
					CrossCoreSetFlag<2, PIPE_FIX>(GetOutputPanelReadyFlag(panelIdx));
				}
			}
			if ASCEND_IS_AIV {
				for (uint32_t panelIdx = 0U; panelIdx < panelCount; ++panelIdx) {
					const uint32_t panelNOffset = panelIdx * outputPanelN;
					const uint32_t panelN = Min(outputPanelN, blockN - panelNOffset);
					CrossCoreWaitFlag<2, PIPE_MTE2>(GetOutputPanelReadyFlag(panelIdx));
					ScaleAndStorePanel(outputBlockIdx, panelNOffset, panelN);
				}
			}
			return;
		}

		if (CanUsePersistentOutputPanelMatmul(blockN)) {
			ProcessPersistentOutputPanels(outputBlockIdx, blockNOffset, blockN / baseN_);
			return;
		}
		const uint32_t panelCount = CeilDiv(blockN, OUTPUT_PANEL_N);
		if ASCEND_IS_AIC {
			for (uint32_t panelIdx = 0U; panelIdx < panelCount; ++panelIdx) {
				const uint32_t panelNOffset = panelIdx * OUTPUT_PANEL_N;
				const uint32_t panelN = Min(OUTPUT_PANEL_N, blockN - panelNOffset);
				ComputeOutputPanel(outputBlockIdx, panelNOffset, panelN);
				CrossCoreSetFlag<2, PIPE_FIX>(GetOutputPanelReadyFlag(panelIdx));
			}
		}
		if ASCEND_IS_AIV {
			for (uint32_t panelIdx = 0U; panelIdx < panelCount; ++panelIdx) {
				const uint32_t panelNOffset = panelIdx * OUTPUT_PANEL_N;
				const uint32_t panelN = Min(OUTPUT_PANEL_N, blockN - panelNOffset);
				CrossCoreWaitFlag<2, PIPE_MTE2>(GetOutputPanelReadyFlag(panelIdx));
				ScaleAndStorePanel(outputBlockIdx, panelNOffset, panelN);
			}
		}
	}

	__aicore__ inline bool CanUsePersistentOutputPanelMatmul(uint32_t blockN) const
	{
		if constexpr (ENABLE_PERSISTENT_PANEL_MATMUL && TRANS_X2 && !ENABLE_ALIGNED_PACK_B) {
			return !packA_ && !packB_ && blockN == singleCoreN_ &&
				singleCoreM_ <= baseM_ && baseN_ > 0U &&
				baseN_ <= NARROW_POST_N_LIMIT && baseN_ % FP32_BLOCK_ELEMS == 0U &&
				baseN_ % BF16_BLOCK_ELEMS == 0U && n_ % BF16_BLOCK_ELEMS == 0U &&
				(n_ - baseN_) / BF16_BLOCK_ELEMS <= DATA_COPY_MAX_BLOCKS &&
				blockN % baseN_ == 0U && blockN / baseN_ >= 2U;
		}
		return false;
	}

	__aicore__ inline void ProcessPersistentOutputPanels(
		uint32_t outputBlockIdx,
		uint32_t blockNOffset,
		uint32_t panelCount)
	{
		if ASCEND_IS_AIC {
			const uint32_t mBlockIdx = outputBlockIdx % mBlocks_;
			const uint32_t mOffset = mBlockIdx * singleCoreM_;
			const uint32_t curM = Min(singleCoreM_, m_ - mOffset);
			const uint32_t orgM = !TRANS_X1 ? singleCoreM_ : m_;
			mm_.SetOrgShape(orgM, baseN_, k_, k_, baseN_);
			mm_.SetTensorA(x1Gm_[GetAOffset(mOffset)], TRANS_X1);
			for (uint32_t panelIdx = 0U; panelIdx < panelCount; ++panelIdx) {
				const uint32_t panelNOffset = panelIdx * baseN_;
				const uint32_t nOffset = blockNOffset + panelNOffset;
				mm_.SetSingleShape(curM, baseN_, k_);
				mm_.SetTensorB(x2Gm_[GetBOffset(nOffset)], TRANS_X2);
				if constexpr (FIXPIPE_COLUMN_SCALE) {
					mm_.SetQuantVector(quantScaleGm_[static_cast<uint64_t>(outputBlockIdx) * singleCoreN_ +
						panelNOffset]);
				}
				const uint64_t outputOffset = static_cast<uint64_t>(outputBlockIdx) * outputBlockElems_ +
					static_cast<uint64_t>(panelNOffset) * singleCoreM_;
				mm_.Iterate();
				if constexpr (FIXPIPE_COLUMN_SCALE) {
					mm_.GetTensorC(mmScaledOutGm_[outputOffset], 0, true);
				} else {
					mm_.GetTensorC(mmOutGm_[outputOffset], 0, true);
				}
				CrossCoreSetFlag<2, PIPE_FIX>(GetOutputPanelReadyFlag(panelIdx));
			}
			mm_.End();
		}
		if ASCEND_IS_AIV {
			const uint32_t subBlockIdx = static_cast<uint32_t>(GetSubBlockIdx());
			const uint32_t taskRatio = static_cast<uint32_t>(GetTaskRation());
			for (uint32_t panelIdx = 0U; panelIdx < panelCount; ++panelIdx) {
				const uint32_t panelNOffset = panelIdx * baseN_;
				CrossCoreWaitFlag<2, PIPE_MTE2>(GetOutputPanelReadyFlag(panelIdx));
				if (panelIdx % taskRatio == subBlockIdx) {
					ScaleAndStorePanelSingleAiv(outputBlockIdx, panelNOffset, baseN_);
				}
			}
		}
	}

	__aicore__ inline bool CanStreamPackedBHeadAndRemainder(
		uint32_t blockN,
		uint32_t outputPanelN,
		uint32_t panelCount) const
	{
		if constexpr (ENABLE_ALIGNED_PACK_B) {
			const uint64_t packedBytes = static_cast<uint64_t>(blockN) * k_;
			return packB_ && blockN == singleCoreN_ && panelCount >= 2U &&
				blockN % outputPanelN == 0U &&
				outputPanelN % DATA_COPY_BLOCK_BYTES == 0U &&
				packedBytes >= static_cast<uint64_t>(PACK_BUFFER_BYTES) * MIN_PIPELINED_PACK_TILES;
		}
		return false;
	}

	__aicore__ inline uint16_t GetPackedBPanelReadyFlag(uint32_t panelIdx) const
	{
		return static_cast<uint16_t>(PACK_PANEL_READY_FLAG + (panelIdx & 1U));
	}

	__aicore__ inline void ProcessPackedBHeadAndRemainder(
		uint32_t outputBlockIdx,
		uint32_t nBlockIdx,
		uint32_t blockN,
		uint32_t outputPanelN,
		uint32_t panelCount)
	{
		if ASCEND_IS_AIV {
			PackBOutputNPanel(nBlockIdx, 0U, outputPanelN);
			CrossCoreSetFlag<2, PIPE_MTE3>(PACK_PANEL_READY_FLAG);
			PackBOutputNPanel(nBlockIdx, outputPanelN, blockN - outputPanelN);
			CrossCoreSetFlag<2, PIPE_MTE3>(PACK_PANEL_READY_FLAG + 1U);
			for (uint32_t panelIdx = 0U; panelIdx < panelCount; ++panelIdx) {
				const uint32_t panelNOffset = panelIdx * outputPanelN;
				CrossCoreWaitFlag<2, PIPE_MTE2>(GetOutputPanelReadyFlag(panelIdx));
				ScaleAndStorePanel(outputBlockIdx, panelNOffset, outputPanelN);
			}
		}
		if ASCEND_IS_AIC {
			CrossCoreWaitFlag<2, PIPE_MTE2>(PACK_PANEL_READY_FLAG);
			ComputeOutputPanel(outputBlockIdx, 0U, outputPanelN);
			CrossCoreSetFlag<2, PIPE_FIX>(GetOutputPanelReadyFlag(0U));
			CrossCoreWaitFlag<2, PIPE_MTE2>(PACK_PANEL_READY_FLAG + 1U);
			for (uint32_t panelIdx = 1U; panelIdx < panelCount; ++panelIdx) {
				const uint32_t panelNOffset = panelIdx * outputPanelN;
				ComputeOutputPanel(outputBlockIdx, panelNOffset, outputPanelN);
				CrossCoreSetFlag<2, PIPE_FIX>(GetOutputPanelReadyFlag(panelIdx));
			}
		}
	}

	__aicore__ inline void ProcessPackedBPanelPipeline(
		uint32_t outputBlockIdx,
		uint32_t nBlockIdx,
		uint32_t outputPanelN,
		uint32_t panelCount)
	{
		if ASCEND_IS_AIV {
			for (uint32_t panelIdx = 0U; panelIdx < Min(panelCount, 2U); ++panelIdx) {
				const uint32_t panelNOffset = panelIdx * outputPanelN;
				PackBOutputNPanel(nBlockIdx, panelNOffset, outputPanelN);
				CrossCoreSetFlag<2, PIPE_MTE3>(GetPackedBPanelReadyFlag(panelIdx));
			}
			for (uint32_t panelIdx = 0U; panelIdx < panelCount; ++panelIdx) {
				const uint32_t panelNOffset = panelIdx * outputPanelN;
				const uint32_t nextPanelIdx = panelIdx + 2U;
				if constexpr (!PANEL_MMAD) {
					CrossCoreWaitFlag<2, PIPE_MTE2>(GetOutputPanelReadyFlag(panelIdx));
				}
				if (nextPanelIdx < panelCount) {
					if constexpr (PANEL_MMAD) {
						CrossCoreWaitFlag<2, PIPE_MTE2>(
							static_cast<uint16_t>(PACKED_B_RELEASE_FLAG + (panelIdx & 1U)));
					}
					const uint32_t nextPanelNOffset = nextPanelIdx * outputPanelN;
					PackBOutputNPanel(nBlockIdx, nextPanelNOffset, outputPanelN);
					CrossCoreSetFlag<2, PIPE_MTE3>(GetPackedBPanelReadyFlag(nextPanelIdx));
				}
				if constexpr (PANEL_MMAD) {
					CrossCoreWaitFlag<2, PIPE_MTE2>(GetOutputPanelReadyFlag(panelIdx));
				}
				ScaleAndStorePanel(outputBlockIdx, panelNOffset, outputPanelN);
			}
		}
		if ASCEND_IS_AIC {
			for (uint32_t panelIdx = 0U; panelIdx < panelCount; ++panelIdx) {
				const uint32_t panelNOffset = panelIdx * outputPanelN;
				CrossCoreWaitFlag<2, PIPE_MTE2>(GetPackedBPanelReadyFlag(panelIdx));
				ComputeOutputPanel(outputBlockIdx, panelNOffset, outputPanelN,
					PANEL_MMAD && panelIdx + 2U < panelCount,
					static_cast<uint16_t>(PACKED_B_RELEASE_FLAG + (panelIdx & 1U)),
					!PANEL_MMAD || panelIdx + 1U == panelCount,
					PANEL_MMAD && panelIdx != 0U);
				CrossCoreSetFlag<2, PIPE_FIX>(GetOutputPanelReadyFlag(panelIdx));
			}
		}
	}

	__aicore__ inline void PackInputs(uint32_t outputBlockIdx)
	{
		const uint32_t mBlockIdx = outputBlockIdx % mBlocks_;
		const uint32_t nBlockIdx = outputBlockIdx / mBlocks_;
		if (packA_) {
			if constexpr (ENABLE_ALIGNED_PACK_A) {
				if (ShouldPipelineAlignedPackedAxis(true, mBlockIdx)) {
					PackMatrixAxisPipelined(true, mBlockIdx);
				} else {
					PackMatrixAxis(true, mBlockIdx);
				}
			} else {
				PackMatrixAxis(true, mBlockIdx);
			}
		}
		if (packB_) {
			if constexpr (ENABLE_ALIGNED_PACK_B) {
				if (ShouldPipelineAlignedPackedAxis(false, nBlockIdx)) {
					PackMatrixAxisPipelined(false, nBlockIdx);
				} else {
					PackMatrixAxis(false, nBlockIdx);
				}
			} else {
				PackMatrixAxis(false, nBlockIdx);
			}
		}
	}

	__aicore__ inline bool ShouldPipelineAlignedPackedAxis(bool packA, uint32_t axisBlockIdx) const
	{
		const uint32_t axisStride = packA ? singleCoreM_ : singleCoreN_;
		const uint32_t fullAxis = packA ? m_ : n_;
		const uint32_t axisOffset = axisBlockIdx * axisStride;
		if (axisOffset >= fullAxis) {
			return false;
		}
		const uint32_t curAxis = Min(axisStride, fullAxis - axisOffset);
		const uint32_t srcGapBytes = fullAxis - curAxis;
		const uint32_t dstGapBytes = axisStride - curAxis;
		const uint64_t packedBytes = static_cast<uint64_t>(k_) * curAxis;
		const uint32_t minPipelinedPackTiles = ENABLE_ALIGNED_PACK_A && packA ?
			MIN_ALIGNED_PACK_A_PIPELINED_TILES : MIN_PIPELINED_PACK_TILES;
		return curAxis % DATA_COPY_BLOCK_BYTES == 0U &&
			srcGapBytes % DATA_COPY_BLOCK_BYTES == 0U &&
			dstGapBytes % DATA_COPY_BLOCK_BYTES == 0U &&
			curAxis / DATA_COPY_BLOCK_BYTES <= DATA_COPY_MAX_BLOCKS &&
			srcGapBytes / DATA_COPY_BLOCK_BYTES <= DATA_COPY_MAX_BLOCKS &&
			dstGapBytes / DATA_COPY_BLOCK_BYTES <= DATA_COPY_MAX_BLOCKS &&
			packedBytes >= static_cast<uint64_t>(PACK_BUFFER_BYTES) * minPipelinedPackTiles;
	}

	__aicore__ inline void PackMatrixAxisPipelined(bool packA, uint32_t axisBlockIdx)
	{
		const uint32_t axisStride = packA ? singleCoreM_ : singleCoreN_;
		const uint32_t fullAxis = packA ? m_ : n_;
		const uint32_t axisOffset = axisBlockIdx * axisStride;
		if (axisOffset >= fullAxis) {
			return;
		}
		const uint32_t curAxis = Min(axisStride, fullAxis - axisOffset);
		const uint32_t rowsPerTile = Max(1U, Min(k_, PACK_BUFFER_BYTES / Max(1U, curAxis)));
		const uint16_t blockLen = static_cast<uint16_t>(curAxis / DATA_COPY_BLOCK_BYTES);
		const uint16_t srcStride = static_cast<uint16_t>((fullAxis - curAxis) / DATA_COPY_BLOCK_BYTES);
		const uint16_t dstStride = static_cast<uint16_t>((axisStride - curAxis) / DATA_COPY_BLOCK_BYTES);
		const uint32_t subBlockIdx = static_cast<uint32_t>(GetSubBlockIdx());
		const uint32_t taskRatio = static_cast<uint32_t>(GetTaskRation());
		LocalTensor<int8_t> packLocals[2] = {
			vecQueSrc_.AllocTensor<int8_t>(), vecFp32Tmp_.Get<int8_t>()};
		bool slotUsed[2] = {false, false};
		uint32_t tileIndex = 0U;
		for (uint32_t kOffset = subBlockIdx * rowsPerTile; kOffset < k_;
			kOffset += rowsPerTile * taskRatio) {
			const uint32_t slot = tileIndex & 1U;
			const event_t slotEvent = static_cast<event_t>(slot);
			if (slotUsed[slot]) {
				WaitFlag<HardEvent::MTE3_MTE2>(slotEvent);
			}
			LocalTensor<int8_t> packLocal = packLocals[slot];
			const uint32_t curRows = Min(rowsPerTile, k_ - kOffset);
			DataCopyParams copyInParams{
				static_cast<uint16_t>(curRows), blockLen, srcStride, 0U};
			const uint64_t srcOffset = static_cast<uint64_t>(kOffset) * fullAxis + axisOffset;
			if (packA) {
				if (packA) {
					DataCopy(packLocal, x1Gm_[srcOffset], copyInParams);
				} else {
					DataCopy(packLocal, x2Gm_[srcOffset], copyInParams);
				}
			} else {
				DataCopy(packLocal, x2Gm_[srcOffset], copyInParams);
			}
			SetFlag<HardEvent::MTE2_MTE3>(slotEvent);
			WaitFlag<HardEvent::MTE2_MTE3>(slotEvent);
			DataCopyParams copyOutParams{
				static_cast<uint16_t>(curRows), blockLen, 0U, dstStride};
			const uint64_t dstOffset = static_cast<uint64_t>(axisBlockIdx) * k_ * axisStride +
				static_cast<uint64_t>(kOffset) * axisStride;
			if (packA) {
				if (packA) {
					DataCopy(packedAGm_[dstOffset], packLocal, copyOutParams);
				} else {
					DataCopy(packedBGm_[dstOffset], packLocal, copyOutParams);
				}
			} else {
				DataCopy(packedBGm_[dstOffset], packLocal, copyOutParams);
			}
			SetFlag<HardEvent::MTE3_MTE2>(slotEvent);
			slotUsed[slot] = true;
			++tileIndex;
		}
		for (uint32_t slot = 0U; slot < 2U; ++slot) {
			if (slotUsed[slot]) {
				WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));
			}
		}
		vecQueSrc_.FreeTensor<int8_t>(packLocals[0]);
	}

	__aicore__ inline void PackAOutputMPanel(
		uint32_t mBlockIdx,
		uint32_t panelMOffset,
		uint32_t panelM)
	{
		const uint32_t axisOffset = mBlockIdx * singleCoreM_ + panelMOffset;
		const uint32_t rowsPerTile = Max(1U, Min(k_, PACK_BUFFER_BYTES / panelM));
		const uint16_t blockLen = static_cast<uint16_t>(panelM / DATA_COPY_BLOCK_BYTES);
		const uint16_t srcStride = static_cast<uint16_t>((m_ - panelM) / DATA_COPY_BLOCK_BYTES);
		const uint16_t dstStride = ENABLE_FULL_PACKED_A_PANEL_PIPELINE ? 0U :
			static_cast<uint16_t>((singleCoreM_ - panelM) / DATA_COPY_BLOCK_BYTES);
		const uint32_t subBlockIdx = static_cast<uint32_t>(GetSubBlockIdx());
		const uint32_t taskRatio = static_cast<uint32_t>(GetTaskRation());
		LocalTensor<int8_t> packLocals[2] = {
			vecQueSrc_.AllocTensor<int8_t>(), vecFp32Tmp_.Get<int8_t>()};
		bool slotUsed[2] = {false, false};
		uint32_t tileIndex = 0U;
		for (uint32_t kOffset = subBlockIdx * rowsPerTile; kOffset < k_;
			kOffset += rowsPerTile * taskRatio) {
			const uint32_t slot = tileIndex & 1U;
			const event_t slotEvent = static_cast<event_t>(slot);
			if (slotUsed[slot]) {
				WaitFlag<HardEvent::MTE3_MTE2>(slotEvent);
			}
			LocalTensor<int8_t> packLocal = packLocals[slot];
			const uint32_t curRows = Min(rowsPerTile, k_ - kOffset);
			DataCopyParams copyInParams{
				static_cast<uint16_t>(curRows), blockLen, srcStride, 0U};
			const uint64_t srcOffset = static_cast<uint64_t>(kOffset) * m_ + axisOffset;
			DataCopy(packLocal, x1Gm_[srcOffset], copyInParams);
			SetFlag<HardEvent::MTE2_MTE3>(slotEvent);
			WaitFlag<HardEvent::MTE2_MTE3>(slotEvent);
			DataCopyParams copyOutParams{
				static_cast<uint16_t>(curRows), blockLen, 0U, dstStride};
			uint64_t dstOffset = static_cast<uint64_t>(mBlockIdx) * k_ * singleCoreM_ +
				static_cast<uint64_t>(kOffset) * singleCoreM_ + panelMOffset;
			if constexpr (ENABLE_FULL_PACKED_A_PANEL_PIPELINE) {
				const uint32_t panelIdx = panelMOffset / panelM;
				const uint32_t packedSlotM = GetOutputMPanelSize();
				const uint64_t packedABlockStride =
					static_cast<uint64_t>(PACKED_A_PIPELINE_SLOTS * packedSlotM) * k_;
				dstOffset = static_cast<uint64_t>(mBlockIdx) * packedABlockStride +
					static_cast<uint64_t>(panelIdx & 1U) * packedSlotM * k_ +
					static_cast<uint64_t>(kOffset) * panelM;
			}
			DataCopy(packedAGm_[dstOffset], packLocal, copyOutParams);
			SetFlag<HardEvent::MTE3_MTE2>(slotEvent);
			slotUsed[slot] = true;
			++tileIndex;
		}
		for (uint32_t slot = 0U; slot < 2U; ++slot) {
			if (slotUsed[slot]) {
				WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));
			}
		}
		vecQueSrc_.FreeTensor<int8_t>(packLocals[0]);
	}

	__aicore__ inline void PackBOutputNPanel(
		uint32_t nBlockIdx,
		uint32_t panelNOffset,
		uint32_t panelN)
	{
		const uint32_t globalNOffset = nBlockIdx * singleCoreN_ + panelNOffset;
		const uint32_t rowsPerTile = Max(1U, Min(k_, PACK_BUFFER_BYTES / panelN));
		const uint16_t blockLen = static_cast<uint16_t>(panelN / DATA_COPY_BLOCK_BYTES);
		const uint16_t srcStride = static_cast<uint16_t>((n_ - panelN) / DATA_COPY_BLOCK_BYTES);
		const uint16_t dstStride = ENABLE_FULL_PACKED_B_PANEL_PIPELINE ? 0U :
			static_cast<uint16_t>((singleCoreN_ - panelN) / DATA_COPY_BLOCK_BYTES);
		const uint32_t subBlockIdx = static_cast<uint32_t>(GetSubBlockIdx());
		const uint32_t taskRatio = static_cast<uint32_t>(GetTaskRation());
		LocalTensor<int8_t> packLocals[2] = {
			vecQueSrc_.AllocTensor<int8_t>(), vecFp32Tmp_.Get<int8_t>()};
		bool slotUsed[2] = {false, false};
		uint32_t tileIndex = 0U;
		for (uint32_t kOffset = subBlockIdx * rowsPerTile; kOffset < k_;
			kOffset += rowsPerTile * taskRatio) {
			const uint32_t slot = tileIndex & 1U;
			const event_t slotEvent = static_cast<event_t>(slot);
			if (slotUsed[slot]) {
				WaitFlag<HardEvent::MTE3_MTE2>(slotEvent);
			}
			LocalTensor<int8_t> packLocal = packLocals[slot];
			const uint32_t curRows = Min(rowsPerTile, k_ - kOffset);
			DataCopyParams copyInParams{
				static_cast<uint16_t>(curRows), blockLen, srcStride, 0U};
			const uint64_t srcOffset = static_cast<uint64_t>(kOffset) * n_ + globalNOffset;
			DataCopy(packLocal, x2Gm_[srcOffset], copyInParams);
			SetFlag<HardEvent::MTE2_MTE3>(slotEvent);
			WaitFlag<HardEvent::MTE2_MTE3>(slotEvent);
			DataCopyParams copyOutParams{
				static_cast<uint16_t>(curRows), blockLen, 0U, dstStride};
			const uint32_t packedBWorkspaceStrideN = GetPackedBWorkspaceStrideN();
			uint64_t dstOffset = static_cast<uint64_t>(nBlockIdx) * k_ * packedBWorkspaceStrideN +
				static_cast<uint64_t>(kOffset) * singleCoreN_ + panelNOffset;
			if constexpr (ENABLE_FULL_PACKED_B_PANEL_PIPELINE) {
				const uint32_t panelSlot = panelNOffset / panelN % PACKED_B_PIPELINE_SLOTS;
				dstOffset = static_cast<uint64_t>(nBlockIdx) * k_ * packedBWorkspaceStrideN +
					static_cast<uint64_t>(panelSlot) * panelN * k_ +
					static_cast<uint64_t>(kOffset) * panelN;
			}
			DataCopy(packedBGm_[dstOffset], packLocal, copyOutParams);
			SetFlag<HardEvent::MTE3_MTE2>(slotEvent);
			slotUsed[slot] = true;
			++tileIndex;
		}
		for (uint32_t slot = 0U; slot < 2U; ++slot) {
			if (slotUsed[slot]) {
				WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));
			}
		}
		vecQueSrc_.FreeTensor<int8_t>(packLocals[0]);
	}

	__aicore__ inline void PackMatrixAxis(bool packA, uint32_t axisBlockIdx)
	{
		const uint32_t axisStride = packA ? singleCoreM_ : singleCoreN_;
		const uint32_t fullAxis = packA ? m_ : n_;
		const uint32_t axisOffset = axisBlockIdx * axisStride;
		if (axisOffset >= fullAxis) {
			return;
		}
		const uint32_t curAxis = Min(axisStride, fullAxis - axisOffset);
		const uint32_t localRowBytes = AlignUp(curAxis, DATA_COPY_BLOCK_BYTES);
		const uint32_t rowsPerTile = Max(1U, Min(k_, PACK_BUFFER_BYTES / Max(1U, localRowBytes)));
		const uint32_t srcGapBytes = fullAxis - curAxis;
		const uint32_t dstGapBytes = axisStride - curAxis;
		const bool useAlignedPackCopy = ((ENABLE_ALIGNED_PACK_A && packA) ||
			(ENABLE_ALIGNED_PACK_B && !packA)) &&
			curAxis % DATA_COPY_BLOCK_BYTES == 0U &&
			srcGapBytes % DATA_COPY_BLOCK_BYTES == 0U &&
			dstGapBytes % DATA_COPY_BLOCK_BYTES == 0U &&
			curAxis / DATA_COPY_BLOCK_BYTES <= DATA_COPY_MAX_BLOCKS &&
			srcGapBytes / DATA_COPY_BLOCK_BYTES <= DATA_COPY_MAX_BLOCKS &&
			dstGapBytes / DATA_COPY_BLOCK_BYTES <= DATA_COPY_MAX_BLOCKS;
		const uint32_t subBlockIdx = static_cast<uint32_t>(GetSubBlockIdx());
		const uint32_t taskRatio = static_cast<uint32_t>(GetTaskRation());
		// Two-slot double buffering (same pattern as PackBOutputNPanel): the MTE3 store of tile i
		// overlaps the MTE2 load of tile i+1 instead of a full barrier after every single tile.
		LocalTensor<int8_t> packLocals[2] = {
			vecQueSrc_.AllocTensor<int8_t>(), vecFp32Tmp_.Get<int8_t>()};
		bool slotUsed[2] = {false, false};
		uint32_t tileIndex = 0U;
		for (uint32_t kOffset = subBlockIdx * rowsPerTile; kOffset < k_;
			kOffset += rowsPerTile * taskRatio) {
			const uint32_t slot = tileIndex & 1U;
			const event_t slotEvent = static_cast<event_t>(slot);
			if (slotUsed[slot]) {
				WaitFlag<HardEvent::MTE3_MTE2>(slotEvent);
			}
			LocalTensor<int8_t> packLocal = packLocals[slot];
			const uint32_t curRows = Min(rowsPerTile, k_ - kOffset);
			const uint64_t srcOffset = static_cast<uint64_t>(kOffset) * fullAxis + axisOffset;
			if (useAlignedPackCopy) {
				DataCopyParams copyInParams{
					static_cast<uint16_t>(curRows),
					static_cast<uint16_t>(curAxis / DATA_COPY_BLOCK_BYTES),
					static_cast<uint16_t>(srcGapBytes / DATA_COPY_BLOCK_BYTES),
					0U};
				if (packA) {
					DataCopy(packLocal, x1Gm_[srcOffset], copyInParams);
				} else {
					DataCopy(packLocal, x2Gm_[srcOffset], copyInParams);
				}
			} else {
				DataCopyExtParams copyInParams{
					static_cast<uint16_t>(curRows),
					static_cast<uint32_t>(curAxis * sizeof(int8_t)),
					static_cast<uint32_t>(srcGapBytes * sizeof(int8_t)),
					0,
					0};
				DataCopyPadExtParams<int8_t> padParams{false, 0, 0, 0};
				if (packA) {
					DataCopyPad(packLocal, x1Gm_[srcOffset], copyInParams, padParams);
				} else {
					DataCopyPad(packLocal, x2Gm_[srcOffset], copyInParams, padParams);
				}
			}
			SetFlag<HardEvent::MTE2_MTE3>(slotEvent);
			WaitFlag<HardEvent::MTE2_MTE3>(slotEvent);
			const uint64_t dstOffset = static_cast<uint64_t>(axisBlockIdx) * k_ * axisStride +
				static_cast<uint64_t>(kOffset) * axisStride;
			if (useAlignedPackCopy) {
				DataCopyParams copyOutParams{
					static_cast<uint16_t>(curRows),
					static_cast<uint16_t>(curAxis / DATA_COPY_BLOCK_BYTES),
					0U,
					static_cast<uint16_t>(dstGapBytes / DATA_COPY_BLOCK_BYTES)};
				if (packA) {
					DataCopy(packedAGm_[dstOffset], packLocal, copyOutParams);
				} else {
					DataCopy(packedBGm_[dstOffset], packLocal, copyOutParams);
				}
			} else {
				DataCopyExtParams copyOutParams{
					static_cast<uint16_t>(curRows),
					static_cast<uint32_t>(curAxis * sizeof(int8_t)),
					0,
					static_cast<uint32_t>(dstGapBytes * sizeof(int8_t)),
					0};
				if (packA) {
					DataCopyPad(packedAGm_[dstOffset], packLocal, copyOutParams);
				} else {
					DataCopyPad(packedBGm_[dstOffset], packLocal, copyOutParams);
				}
			}
			SetFlag<HardEvent::MTE3_MTE2>(slotEvent);
			slotUsed[slot] = true;
			++tileIndex;
		}
		for (uint32_t slot = 0U; slot < 2U; ++slot) {
			if (slotUsed[slot]) {
				WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));
			}
		}
		vecQueSrc_.FreeTensor<int8_t>(packLocals[0]);
	}

	__aicore__ inline void ComputeOutputBlock(uint32_t outputBlockIdx)
	{
		const uint32_t mBlockIdx = outputBlockIdx % mBlocks_;
		const uint32_t nBlockIdx = outputBlockIdx / mBlocks_;
		const uint32_t mOffset = mBlockIdx * singleCoreM_;
		const uint32_t nOffset = nBlockIdx * singleCoreN_;
		const uint32_t curM = Min(singleCoreM_, m_ - mOffset);
		const uint32_t curN = Min(singleCoreN_, n_ - nOffset);

		if constexpr (TRANS_X1) {
			if (UseHandLongM()) {
				if constexpr (TRANS_X2) {
					if (k_ <= 512U) {
						QuantBatchMatMulV3LongMFullBMmad engine;
						engine.Compute(packedAGm_[static_cast<uint64_t>(mBlockIdx) * k_ * singleCoreM_],
							x2Gm_[GetBOffset(nOffset)],
							mmOutGm_[static_cast<uint64_t>(outputBlockIdx) * outputBlockElems_],
							curM, curN, k_, singleCoreM_, k_, singleCoreN_);
						return;
					}
				}
				QuantBatchMatMulV3LongMMmad<TRANS_X2> engine;
				engine.Compute(packedAGm_[static_cast<uint64_t>(mBlockIdx) * k_ * singleCoreM_],
					x2Gm_[GetBOffset(nOffset)],
					mmOutGm_[static_cast<uint64_t>(outputBlockIdx) * outputBlockElems_],
					curM, curN, k_, singleCoreM_, TRANS_X2 ? k_ : n_, singleCoreN_);
				return;
			}
		}

		if constexpr (PANEL_MMAD) {
			ComputeOutputPanel(outputBlockIdx, 0, curN);
			return;
		}

		const uint32_t orgM = packA_ || !TRANS_X1 ? singleCoreM_ : m_;
		const uint32_t orgN = packB_ || TRANS_X2 ? singleCoreN_ : n_;
		mm_.SetOrgShape(orgM, orgN, k_, k_, singleCoreN_);
		mm_.SetSingleShape(curM, curN, k_);
		if (packA_) {
			mm_.SetTensorA(packedAGm_[static_cast<uint64_t>(mBlockIdx) * k_ * singleCoreM_], TRANS_X1);
		} else {
			mm_.SetTensorA(x1Gm_[GetAOffset(mOffset)], TRANS_X1);
		}
		if (packB_) {
			mm_.SetTensorB(packedBGm_[static_cast<uint64_t>(nBlockIdx) * k_ * singleCoreN_], TRANS_X2);
		} else {
			mm_.SetTensorB(x2Gm_[GetBOffset(nOffset)], TRANS_X2);
		}
		const uint64_t outputOffset = static_cast<uint64_t>(outputBlockIdx) * outputBlockElems_;
		if constexpr (FIXPIPE_COLUMN_SCALE) {
			mm_.SetQuantVector(quantScaleGm_[static_cast<uint64_t>(outputBlockIdx) * singleCoreN_]);
			mm_.IterateAll(mmScaledOutGm_[outputOffset], 0, false);
		} else {
			mm_.IterateAll(mmOutGm_[outputOffset], 0, false);
		}
		mm_.End();
	}

	__aicore__ inline bool UseHandLongM() const
	{
		if constexpr (TRANS_X1 && !FIXPIPE_COLUMN_SCALE && !HAND_MMAD && !PANEL_MMAD) {
			return packA_ && singleCoreM_ <= 65535 && n_ == singleCoreN_ &&
				n_ <= (TRANS_X2 ? 64U : 128U) && n_ % 32 == 0 &&
				m_ % 32 == 0 && singleCoreM_ % 32 == 0 && k_ <= 1024 && k_ % 32 == 0;
		}
		return false;
	}

	__aicore__ inline void ComputeOutputMPanel(
		uint32_t outputBlockIdx,
		uint32_t panelMOffset,
		uint32_t panelM,
		bool bResident = false,
		bool deferFixDrain = false)
	{
		const uint32_t mBlockIdx = outputBlockIdx % mBlocks_;
		const uint32_t nBlockIdx = outputBlockIdx / mBlocks_;
		const uint32_t mOffset = mBlockIdx * singleCoreM_ + panelMOffset;
		const uint32_t nOffset = nBlockIdx * singleCoreN_;
		const uint32_t curM = Min(panelM, m_ - mOffset);
		const uint32_t curN = Min(singleCoreN_, n_ - nOffset);

		const uint32_t packedAOrgM = ENABLE_FULL_PACKED_A_PANEL_PIPELINE ? panelM : singleCoreM_;
		uint64_t packedAOffset = static_cast<uint64_t>(mBlockIdx) * k_ * singleCoreM_ +
			panelMOffset;
		if constexpr (ENABLE_FULL_PACKED_A_PANEL_PIPELINE) {
			const uint32_t panelIdx = panelMOffset / panelM;
			const uint32_t packedSlotM = GetOutputMPanelSize();
			const uint64_t packedABlockStride =
				static_cast<uint64_t>(PACKED_A_PIPELINE_SLOTS * packedSlotM) * k_;
			packedAOffset = static_cast<uint64_t>(mBlockIdx) * packedABlockStride +
				static_cast<uint64_t>(panelIdx & 1U) * packedSlotM * k_;
		}
		uint32_t outputMOffset = panelMOffset;
		if constexpr (ENABLE_FULL_PACKED_A_PANEL_PIPELINE) {
			const uint32_t panelIdx = panelMOffset / panelM;
			outputMOffset = (panelIdx % OUTPUT_M_PIPELINE_SLOTS) * GetOutputMPanelSize();
		}
		const uint64_t outputOffset = static_cast<uint64_t>(outputBlockIdx) * outputBlockElems_ +
			static_cast<uint64_t>(outputMOffset) * singleCoreN_;
		if constexpr (TRANS_X1) {
			if (UseHandLongM()) {
				if constexpr (TRANS_X2) {
					if (k_ <= 512U) {
						QuantBatchMatMulV3LongMFullBMmad engine;
						engine.Compute(packedAGm_[packedAOffset], x2Gm_[GetBOffset(nOffset)],
							mmOutGm_[outputOffset], curM, curN, k_, packedAOrgM,
							k_, singleCoreN_, bResident || panelMOffset != 0U, deferFixDrain);
						return;
					}
				}
				QuantBatchMatMulV3LongMMmad<TRANS_X2> engine;
				engine.Compute(packedAGm_[packedAOffset], x2Gm_[GetBOffset(nOffset)],
					mmOutGm_[outputOffset], curM, curN, k_, packedAOrgM,
					TRANS_X2 ? k_ : n_, singleCoreN_, panelMOffset != 0);
				return;
			}
		}
		mm_.SetOrgShape(packedAOrgM, singleCoreN_, k_, k_, singleCoreN_);
		mm_.SetSingleShape(curM, curN, k_);
		mm_.SetTensorA(packedAGm_[packedAOffset], TRANS_X1);
		mm_.SetTensorB(x2Gm_[GetBOffset(nOffset)], TRANS_X2);
		if constexpr (FIXPIPE_COLUMN_SCALE) {
			mm_.SetQuantVector(quantScaleGm_[static_cast<uint64_t>(outputBlockIdx) * singleCoreN_]);
			mm_.IterateAll(mmScaledOutGm_[outputOffset], 0, false);
		} else {
			mm_.IterateAll(mmOutGm_[outputOffset], 0, false);
		}
		mm_.End();
	}

	__aicore__ inline void ComputeOutputPanel(
		uint32_t outputBlockIdx,
		uint32_t panelNOffset,
		uint32_t panelN,
		bool releaseB = false, uint16_t bReleaseFlag = 0, bool drainFix = true,
		bool continuePipeline = false)
	{
		const uint32_t mBlockIdx = outputBlockIdx % mBlocks_;
		const uint32_t nBlockIdx = outputBlockIdx / mBlocks_;
		const uint32_t mOffset = mBlockIdx * singleCoreM_;
		const uint32_t nOffset = nBlockIdx * singleCoreN_ + panelNOffset;
		if (mOffset >= m_ || nOffset >= n_) {
			return;
		}
		const uint32_t curM = Min(singleCoreM_, m_ - mOffset);
		const uint32_t curN = Min(panelN, n_ - nOffset);

		if constexpr (PANEL_MMAD) {
			static_assert(!TRANS_X1 && !FIXPIPE_COLUMN_SCALE,
				"N-panel MMAD uses direct A and INT32 workspace");
			auto b = x2Gm_[GetBOffset(nOffset)];
			uint32_t bStride = TRANS_X2 ? k_ : n_;
			if (packB_) {
				uint64_t packedOffset = static_cast<uint64_t>(nBlockIdx) * k_ *
					GetPackedBWorkspaceStrideN() + panelNOffset;
				bStride = singleCoreN_;
				if constexpr (ENABLE_FULL_PACKED_B_PANEL_PIPELINE) {
					const uint32_t slot = panelNOffset / panelN % PACKED_B_PIPELINE_SLOTS;
					packedOffset = static_cast<uint64_t>(nBlockIdx) * k_ *
						GetPackedBWorkspaceStrideN() + static_cast<uint64_t>(slot) * panelN * k_;
					bStride = panelN;
				}
				b = packedBGm_[packedOffset];
			}
			const uint64_t outputOffset = static_cast<uint64_t>(outputBlockIdx) * outputBlockElems_ +
				(packB_ ? panelNOffset : static_cast<uint64_t>(panelNOffset) * singleCoreM_);
			if (k_ <= 512) {
				QuantBatchMatMulV3LongNMmad<TRANS_X2, 512> engine;
				engine.Compute(x1Gm_[GetAOffset(mOffset)], b, mmOutGm_[outputOffset],
					curM, curN, k_, bStride, packB_ ? singleCoreN_ : curN,
					0, !TRANS_X2 && panelNOffset != 0 && curM <= 128,
					releaseB, bReleaseFlag, drainFix, continuePipeline);
			} else {
				QuantBatchMatMulV3LongNMmad<TRANS_X2, 1024> engine;
				engine.Compute(x1Gm_[GetAOffset(mOffset)], b, mmOutGm_[outputOffset],
					curM, curN, k_, bStride, packB_ ? singleCoreN_ : curN,
					0, !TRANS_X2 && panelNOffset != 0 && curM <= 128,
					releaseB, bReleaseFlag, drainFix, continuePipeline);
			}
			return;
		}

		const uint32_t orgM = !TRANS_X1 ? singleCoreM_ : m_;
		if constexpr (ENABLE_ALIGNED_PACK_B) {
			const uint32_t orgN = packB_ && ENABLE_FULL_PACKED_B_PANEL_PIPELINE ? panelN :
				(packB_ ? singleCoreN_ : curN);
			const uint32_t orgKc = packB_ && ENABLE_FULL_PACKED_B_PANEL_PIPELINE ?
				singleCoreN_ : orgN;
			mm_.SetOrgShape(orgM, orgN, k_, k_, orgKc);
			mm_.SetSingleShape(curM, curN, k_);
			mm_.SetTensorA(x1Gm_[GetAOffset(mOffset)], TRANS_X1);
			if (packB_) {
				const uint32_t packedBWorkspaceStrideN = GetPackedBWorkspaceStrideN();
				uint64_t packedBOffset =
					static_cast<uint64_t>(nBlockIdx) * k_ * packedBWorkspaceStrideN + panelNOffset;
				if constexpr (ENABLE_FULL_PACKED_B_PANEL_PIPELINE) {
					const uint32_t panelSlot = panelNOffset / panelN % PACKED_B_PIPELINE_SLOTS;
					packedBOffset = static_cast<uint64_t>(nBlockIdx) * k_ * packedBWorkspaceStrideN +
						static_cast<uint64_t>(panelSlot) * panelN * k_;
				}
				mm_.SetTensorB(packedBGm_[packedBOffset], TRANS_X2);
			} else {
				mm_.SetTensorB(x2Gm_[GetBOffset(nOffset)], TRANS_X2);
			}
			const uint64_t outputBlockOffset = static_cast<uint64_t>(outputBlockIdx) * outputBlockElems_;
			const uint64_t outputOffset = packB_ ? outputBlockOffset + panelNOffset :
				outputBlockOffset + static_cast<uint64_t>(panelNOffset) * singleCoreM_;
			if constexpr (FIXPIPE_COLUMN_SCALE) {
				mm_.SetQuantVector(quantScaleGm_[static_cast<uint64_t>(outputBlockIdx) * singleCoreN_ +
					panelNOffset]);
				mm_.IterateAll(mmScaledOutGm_[outputOffset], 0, false);
			} else {
				mm_.IterateAll(mmOutGm_[outputOffset], 0, false);
			}
		} else {
			mm_.SetOrgShape(orgM, curN, k_, k_, curN);
			mm_.SetSingleShape(curM, curN, k_);
			mm_.SetTensorA(x1Gm_[GetAOffset(mOffset)], TRANS_X1);
			mm_.SetTensorB(x2Gm_[GetBOffset(nOffset)], TRANS_X2);
			const uint64_t outputOffset = static_cast<uint64_t>(outputBlockIdx) * outputBlockElems_ +
				static_cast<uint64_t>(panelNOffset) * singleCoreM_;
			if constexpr (FIXPIPE_COLUMN_SCALE) {
				mm_.SetQuantVector(quantScaleGm_[static_cast<uint64_t>(outputBlockIdx) * singleCoreN_ +
					panelNOffset]);
				mm_.IterateAll(mmScaledOutGm_[outputOffset], 0, false);
			} else {
				mm_.IterateAll(mmOutGm_[outputOffset], 0, false);
			}
		}
		mm_.End();
	}

	__aicore__ inline void ScaleAndStoreBlock(uint32_t outputBlockIdx)
	{
		if (singleCoreN_ <= ALIGNED_DMA_N_LIMIT) {
			ScaleAndStoreBlockImpl<true>(outputBlockIdx);
		} else {
			ScaleAndStoreBlockImpl<false>(outputBlockIdx);
		}
	}

	__aicore__ inline void ScaleAndStoreMPanel(
		uint32_t outputBlockIdx,
		uint32_t panelMOffset,
		uint32_t panelM)
	{
		if (singleCoreN_ <= ALIGNED_DMA_N_LIMIT) {
			ScaleAndStoreMPanelImpl<true>(outputBlockIdx, panelMOffset, panelM);
		} else {
			ScaleAndStoreMPanelImpl<false>(outputBlockIdx, panelMOffset, panelM);
		}
	}

	__aicore__ inline void PrefetchScaleAndStoreMPanel(
		uint32_t outputBlockIdx,
		uint32_t panelMOffset,
		uint32_t panelM,
		bool releaseSlot,
		float scaleScalar)
	{
		const uint32_t subBlockIdx = static_cast<uint32_t>(GetSubBlockIdx());
		const uint32_t taskRatio = static_cast<uint32_t>(GetTaskRation());
		const uint32_t rowsPerAiv = CeilDiv(panelM, taskRatio);
		const uint32_t aivPanelMOffset = subBlockIdx * rowsPerAiv;
		if (aivPanelMOffset >= panelM) {
			return;
		}
		const uint32_t aivPanelM = Min(rowsPerAiv, panelM - aivPanelMOffset);
		const uint32_t panelIdx = panelMOffset / panelM;
		const uint32_t panelSlot = panelIdx % OUTPUT_M_PIPELINE_SLOTS;
		const uint64_t inputOffset = static_cast<uint64_t>(outputBlockIdx) * outputBlockElems_ +
			static_cast<uint64_t>(panelSlot * GetOutputMPanelSize() + aivPanelMOffset) * singleCoreN_;

		LocalTensor<int32_t> primaryLocal = vecQueSrc_.AllocTensor<int32_t>();
		DataCopyParams primaryCopyParams{
			1U,
			static_cast<uint16_t>(aivPanelM * singleCoreN_ / FP32_BLOCK_ELEMS),
			0U,
			0U};
		DataCopy(primaryLocal, mmOutGm_[inputOffset], primaryCopyParams);
		if (releaseSlot) {
			CrossCoreSetFlag<2, PIPE_MTE2>(
				static_cast<uint16_t>(C_PANEL_RELEASE_FLAG + (panelIdx & 1U)));
		}
		vecQueSrc_.EnQue<int32_t>(primaryLocal);
		primaryLocal = vecQueSrc_.DeQue<int32_t>();

		const uint32_t mBlockIdx = outputBlockIdx % mBlocks_;
		const uint32_t nBlockIdx = outputBlockIdx / mBlocks_;
		const uint32_t globalMBase = mBlockIdx * singleCoreM_ + panelMOffset + aivPanelMOffset;
		const uint32_t globalNOffset = nBlockIdx * singleCoreN_;
		if constexpr (CACHE_C_PANEL_SCALE_TOKENS) {
			LocalTensor<float> scaleLocal = vecFp32Tmp_.Get<float>()[
				PREFETCH_VECTOR_M_TILE * singleCoreN_];
			LocalTensor<float> tokenScaleLocal = scaleLocal[AlignUp(singleCoreN_, FP32_BLOCK_ELEMS)];
			SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(0));
			WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(0));
			if (scaleLen_ != 1U) {
				DataCopyParams scaleCopyParams{
					1U, static_cast<uint16_t>(singleCoreN_ / FP32_BLOCK_ELEMS), 0U, 0U};
				DataCopy(scaleLocal, scaleGm_[globalNOffset], scaleCopyParams);
			}
			DataCopyParams tokenCopyParams{
				1U, static_cast<uint16_t>(aivPanelM / FP32_BLOCK_ELEMS), 0U, 0U};
			DataCopy(tokenScaleLocal, pertokenScaleGm_[globalMBase], tokenCopyParams);
			SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
			WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
			for (uint32_t rowOffset = 0U; rowOffset < aivPanelM;
				rowOffset += PREFETCH_VECTOR_M_TILE) {
				const uint32_t curM = Min(PREFETCH_VECTOR_M_TILE, aivPanelM - rowOffset);
				ScaleAndStorePrefetchedRows(primaryLocal[rowOffset * singleCoreN_],
					globalMBase + rowOffset, globalNOffset, curM, singleCoreN_, scaleLocal,
					tokenScaleLocal[rowOffset], scaleScalar);
			}
			// Disjoint retired INT32 row chunks keep their output alive until
			// this drain, while the next vector chunk reuses only FP32 work UB.
			SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
			WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
		} else {
			for (uint32_t rowOffset = 0U; rowOffset < aivPanelM;
				rowOffset += PREFETCH_VECTOR_M_TILE) {
				const uint32_t curM = Min(PREFETCH_VECTOR_M_TILE, aivPanelM - rowOffset);
				ScaleAndStoreUncachedPrefetchedRows(primaryLocal[rowOffset * singleCoreN_],
					globalMBase + rowOffset, globalNOffset, curM, singleCoreN_);
			}
		}
		vecQueSrc_.FreeTensor<int32_t>(primaryLocal);
	}

	__aicore__ inline void ScaleAndStorePrefetchedRows(
		LocalTensor<int32_t> srcLocal,
		uint32_t globalMOffset,
		uint32_t globalNOffset,
		uint32_t curM,
		uint32_t curN,
		LocalTensor<float> scaleLocal,
		LocalTensor<float> tokenScaleLocal,
		float scaleScalar)
	{
		const uint32_t tileElems = curM * curN;
		LocalTensor<float> fp32Local = vecFp32Tmp_.Get<float>();
		Cast(fp32Local, srcLocal, RoundMode::CAST_RINT, tileElems);

		LocalTensor<float> scratchLocal = srcLocal.ReinterpretCast<float>();
		const uint32_t tokenBroadcastOffset = 0U;

		if (scaleLen_ == 1U) {
			Muls(fp32Local, fp32Local, scaleScalar, tileElems);
		} else {
			BinaryRepeatParams rowBroadcastParams;
			const uint16_t rowBlocks = static_cast<uint16_t>(curN / FP32_BLOCK_ELEMS);
			rowBroadcastParams.dstBlkStride = 1;
			rowBroadcastParams.src0BlkStride = 1;
			rowBroadcastParams.src1BlkStride = 1;
			rowBroadcastParams.dstRepStride = rowBlocks;
			rowBroadcastParams.src0RepStride = rowBlocks;
			rowBroadcastParams.src1RepStride = 0;
			for (uint32_t columnOffset = 0U; columnOffset < curN;
				columnOffset += VECTOR_FP32_ELEMS) {
				const uint64_t mask = Min(VECTOR_FP32_ELEMS, curN - columnOffset);
				Mul(fp32Local[columnOffset], fp32Local[columnOffset], scaleLocal[columnOffset],
					mask, static_cast<uint8_t>(curM), rowBroadcastParams);
			}
		}
		PipeBarrier<PIPE_V>();

		LocalTensor<float> tokenBroadcast = scratchLocal[tokenBroadcastOffset];
		Brcb(tokenBroadcast, tokenScaleLocal, static_cast<uint8_t>(curM / FP32_BLOCK_ELEMS),
			{1, FP32_BLOCK_ELEMS});
		PipeBarrier<PIPE_V>();
		BinaryRepeatParams tokenBroadcastParams;
		const uint16_t rowBlocks = static_cast<uint16_t>(curN / FP32_BLOCK_ELEMS);
		tokenBroadcastParams.dstBlkStride = 1;
		tokenBroadcastParams.src0BlkStride = 1;
		tokenBroadcastParams.src1BlkStride = 0;
		tokenBroadcastParams.dstRepStride = rowBlocks;
		tokenBroadcastParams.src0RepStride = rowBlocks;
		tokenBroadcastParams.src1RepStride = 1;
		for (uint32_t columnOffset = 0U; columnOffset < curN;
			columnOffset += VECTOR_FP32_ELEMS) {
			const uint64_t mask = Min(VECTOR_FP32_ELEMS, curN - columnOffset);
			Mul(fp32Local[columnOffset], fp32Local[columnOffset], tokenBroadcast,
				mask, static_cast<uint8_t>(curM), tokenBroadcastParams);
		}
		PipeBarrier<PIPE_V>();

		LocalTensor<bfloat16_t> outLocal = srcLocal.ReinterpretCast<bfloat16_t>();
		Cast(outLocal, fp32Local, RoundMode::CAST_RINT, tileElems);
		SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(0));
		WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(0));
		DataCopyParams outputCopyParams{
			1U, static_cast<uint16_t>(tileElems / BF16_BLOCK_ELEMS), 0U, 0U};
		DataCopy(outGm_[static_cast<uint64_t>(globalMOffset) * n_ + globalNOffset],
			outLocal, outputCopyParams);
	}

	__aicore__ inline void ScaleAndStoreUncachedPrefetchedRows(
		LocalTensor<int32_t> srcLocal,
		uint32_t globalMOffset,
		uint32_t globalNOffset,
		uint32_t curM,
		uint32_t curN)
	{
		const uint32_t tileElems = curM * curN;
		LocalTensor<float> fp32Local = vecFp32Tmp_.Get<float>();
		Cast(fp32Local, srcLocal, RoundMode::CAST_RINT, tileElems);

		SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(0));
		WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(0));
		LocalTensor<float> scratchLocal = srcLocal.ReinterpretCast<float>();
		const uint32_t tokenScaleOffset = scaleLen_ == 1U ? 0U : curN;
		const uint32_t tokenBroadcastOffset = tokenScaleOffset + curM;
		if (scaleLen_ != 1U) {
			DataCopyParams scaleCopyParams{
				1U, static_cast<uint16_t>(curN / FP32_BLOCK_ELEMS), 0U, 0U};
			DataCopy(scratchLocal, scaleGm_[globalNOffset], scaleCopyParams);
		}
		DataCopyParams tokenCopyParams{
			1U, static_cast<uint16_t>(curM / FP32_BLOCK_ELEMS), 0U, 0U};
		DataCopy(scratchLocal[tokenScaleOffset], pertokenScaleGm_[globalMOffset], tokenCopyParams);
		SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
		WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));

		if (scaleLen_ == 1U) {
			const float scaleScalar = scaleGm_.GetValue(0);
			Muls(fp32Local, fp32Local, scaleScalar, tileElems);
		} else {
			BinaryRepeatParams rowBroadcastParams;
			const uint16_t rowBlocks = static_cast<uint16_t>(curN / FP32_BLOCK_ELEMS);
			rowBroadcastParams.dstBlkStride = 1;
			rowBroadcastParams.src0BlkStride = 1;
			rowBroadcastParams.src1BlkStride = 1;
			rowBroadcastParams.dstRepStride = rowBlocks;
			rowBroadcastParams.src0RepStride = rowBlocks;
			rowBroadcastParams.src1RepStride = 0;
			for (uint32_t columnOffset = 0U; columnOffset < curN;
				columnOffset += VECTOR_FP32_ELEMS) {
				const uint64_t mask = Min(VECTOR_FP32_ELEMS, curN - columnOffset);
				Mul(fp32Local[columnOffset], fp32Local[columnOffset], scratchLocal[columnOffset],
					mask, static_cast<uint8_t>(curM), rowBroadcastParams);
			}
		}
		PipeBarrier<PIPE_V>();

		LocalTensor<float> tokenScaleLocal = scratchLocal[tokenScaleOffset];
		LocalTensor<float> tokenBroadcast = scratchLocal[tokenBroadcastOffset];
		Brcb(tokenBroadcast, tokenScaleLocal, static_cast<uint8_t>(curM / FP32_BLOCK_ELEMS),
			{1, FP32_BLOCK_ELEMS});
		PipeBarrier<PIPE_V>();
		const uint16_t rowBlocks = static_cast<uint16_t>(curN / FP32_BLOCK_ELEMS);
		if constexpr (COLUMN_TOKEN_SCALE_MUL) {
			BinaryRepeatParams tokenBroadcastParams;
			tokenBroadcastParams.dstBlkStride = 1;
			tokenBroadcastParams.src0BlkStride = 1;
			tokenBroadcastParams.src1BlkStride = 0;
			tokenBroadcastParams.dstRepStride = rowBlocks;
			tokenBroadcastParams.src0RepStride = rowBlocks;
			tokenBroadcastParams.src1RepStride = 1;
			for (uint32_t columnOffset = 0U; columnOffset < curN;
				columnOffset += VECTOR_FP32_ELEMS) {
				const uint64_t mask = Min(VECTOR_FP32_ELEMS, curN - columnOffset);
				Mul(fp32Local[columnOffset], fp32Local[columnOffset], tokenBroadcast,
					mask, static_cast<uint8_t>(curM), tokenBroadcastParams);
			}
		} else {
			BinaryRepeatParams columnBroadcastParams;
			columnBroadcastParams.dstBlkStride = rowBlocks;
			columnBroadcastParams.src0BlkStride = rowBlocks;
			columnBroadcastParams.src1BlkStride = 1;
			columnBroadcastParams.dstRepStride = 1;
			columnBroadcastParams.src0RepStride = 1;
			columnBroadcastParams.src1RepStride = 0;
			for (uint32_t rowOffset = 0U; rowOffset < curM; rowOffset += FP32_BLOCK_ELEMS) {
				const uint64_t mask = Min(FP32_BLOCK_ELEMS, curM - rowOffset) * FP32_BLOCK_ELEMS;
				Mul(fp32Local[rowOffset * curN], fp32Local[rowOffset * curN],
					tokenBroadcast[rowOffset * FP32_BLOCK_ELEMS], mask,
					static_cast<uint8_t>(rowBlocks), columnBroadcastParams);
			}
		}
		PipeBarrier<PIPE_V>();

		LocalTensor<bfloat16_t> outLocal = srcLocal.ReinterpretCast<bfloat16_t>();
		Cast(outLocal, fp32Local, RoundMode::CAST_RINT, tileElems);
		SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(0));
		WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(0));
		DataCopyParams outputCopyParams{
			1U, static_cast<uint16_t>(tileElems / BF16_BLOCK_ELEMS), 0U, 0U};
		DataCopy(outGm_[static_cast<uint64_t>(globalMOffset) * n_ + globalNOffset],
			outLocal, outputCopyParams);
		SetFlag<HardEvent::MTE3_V>(static_cast<event_t>(0));
		WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>(0));
	}

	template <bool USE_ALIGNED_DMA>
	__aicore__ inline void ScaleAndStoreMPanelImpl(
		uint32_t outputBlockIdx,
		uint32_t panelMOffset,
		uint32_t panelM)
	{
		const bool useNarrowMTile = singleCoreN_ % FP32_BLOCK_ELEMS == 0U &&
			singleCoreN_ <= NARROW_POST_N_LIMIT;
		const uint32_t narrowMCapacity = useNarrowMTile ? POST_TILE_ELEMS / singleCoreN_ : POST_M_TILE;
		const uint32_t postMTile = useNarrowMTile ?
			Min(NARROW_POST_M_TILE, narrowMCapacity / FP32_BLOCK_ELEMS * FP32_BLOCK_ELEMS) : POST_M_TILE;
		const uint32_t mTilesPerPanel = CeilDiv(panelM, postMTile);
		const uint32_t nTilesPerBlock = CeilDiv(singleCoreN_, POST_N_TILE);
		const uint64_t tilesPerPanel = static_cast<uint64_t>(mTilesPerPanel) * nTilesPerBlock;
		const uint32_t subBlockIdx = static_cast<uint32_t>(GetSubBlockIdx());
		const uint32_t taskRatio = static_cast<uint32_t>(GetTaskRation());
		const uint32_t mBlockIdx = outputBlockIdx % mBlocks_;
		const uint32_t nBlockIdx = outputBlockIdx / mBlocks_;
		for (uint64_t innerTileIdx = subBlockIdx; innerTileIdx < tilesPerPanel;
			innerTileIdx += taskRatio) {
			const uint32_t panelMTileIdx = static_cast<uint32_t>(innerTileIdx / nTilesPerBlock);
			const uint32_t localNTileIdx = static_cast<uint32_t>(innerTileIdx % nTilesPerBlock);
			const uint32_t panelLocalMOffset = panelMTileIdx * postMTile;
			const uint32_t localMOffset = panelMOffset + panelLocalMOffset;
			uint32_t inputMOffset = localMOffset;
			if constexpr (ENABLE_FULL_PACKED_A_PANEL_PIPELINE) {
				const uint32_t panelIdx = panelMOffset / panelM;
				inputMOffset = (panelIdx % OUTPUT_M_PIPELINE_SLOTS) * GetOutputMPanelSize() +
					panelLocalMOffset;
			}
			const uint32_t localNOffset = localNTileIdx * POST_N_TILE;
			const uint32_t globalMOffset = mBlockIdx * singleCoreM_ + localMOffset;
			const uint32_t globalNOffset = nBlockIdx * singleCoreN_ + localNOffset;
			if (globalMOffset >= m_ || globalNOffset >= n_) {
				continue;
			}
			const uint32_t curM = Min(postMTile,
				Min(panelM - panelLocalMOffset,
					Min(singleCoreM_ - localMOffset, m_ - globalMOffset)));
			const uint32_t curN = Min(POST_N_TILE,
				Min(singleCoreN_ - localNOffset, n_ - globalNOffset));
			ScaleAndStoreTile<USE_ALIGNED_DMA>(
				static_cast<uint64_t>(outputBlockIdx) * outputBlockElems_,
				inputMOffset, localNOffset, globalMOffset, globalNOffset,
				curM, curN, singleCoreN_);
		}
	}

	__aicore__ inline void ScaleAndStorePanel(
		uint32_t outputBlockIdx,
		uint32_t panelNOffset,
		uint32_t panelN)
	{
		if (panelN <= ALIGNED_DMA_N_LIMIT) {
			ScaleAndStorePanelImpl<true>(outputBlockIdx, panelNOffset, panelN);
		} else {
			ScaleAndStorePanelImpl<false>(outputBlockIdx, panelNOffset, panelN);
		}
	}

	__aicore__ inline void ScaleAndStorePanelSingleAiv(
		uint32_t outputBlockIdx,
		uint32_t panelNOffset,
		uint32_t panelN)
	{
		ScaleAndStorePanelImpl<true, true>(outputBlockIdx, panelNOffset, panelN);
	}

	template <bool USE_ALIGNED_DMA, bool SINGLE_AIV = false>
	__aicore__ inline void ScaleAndStorePanelImpl(
		uint32_t outputBlockIdx,
		uint32_t panelNOffset,
		uint32_t panelN)
	{
		const bool useNarrowMTile = panelN % FP32_BLOCK_ELEMS == 0U &&
			panelN <= NARROW_POST_N_LIMIT;
		const uint32_t narrowMCapacity = useNarrowMTile ? POST_TILE_ELEMS / panelN : POST_M_TILE;
		const uint32_t postMTile = useNarrowMTile ?
			Min(NARROW_POST_M_TILE, narrowMCapacity / FP32_BLOCK_ELEMS * FP32_BLOCK_ELEMS) : POST_M_TILE;
		const uint32_t mTilesPerPanel = CeilDiv(singleCoreM_, postMTile);
		const uint32_t nTilesPerPanel = CeilDiv(panelN, POST_N_TILE);
		const uint64_t tilesPerPanel = static_cast<uint64_t>(mTilesPerPanel) * nTilesPerPanel;
		const uint32_t subBlockIdx = SINGLE_AIV ? 0U : static_cast<uint32_t>(GetSubBlockIdx());
		const uint32_t taskRatio = SINGLE_AIV ? 1U : static_cast<uint32_t>(GetTaskRation());
		const uint32_t nBlockIdx = outputBlockIdx / mBlocks_;
		const uint32_t blockNOffset = nBlockIdx * singleCoreN_ + panelNOffset;
		const uint64_t outputBlockOffset = static_cast<uint64_t>(outputBlockIdx) * outputBlockElems_;
		const bool cachePanelScale = !FIXPIPE_COLUMN_SCALE && scaleLen_ != 1U &&
			panelN > NARROW_POST_N_LIMIT &&
			tilesPerPanel > taskRatio;
		if (cachePanelScale) {
			panelScaleLocal_ = vecQueScale_.AllocTensor<float>();
			if (panelN % FP32_BLOCK_ELEMS == 0U && blockNOffset % FP32_BLOCK_ELEMS == 0U) {
				DataCopyParams scaleCopyParams{
					1U, static_cast<uint16_t>(panelN / FP32_BLOCK_ELEMS), 0U, 0U};
				DataCopy(panelScaleLocal_, scaleGm_[blockNOffset], scaleCopyParams);
			} else {
				DataCopyExtParams scaleCopyParams{
					1, static_cast<uint32_t>(panelN * sizeof(float)), 0, 0, 0};
				DataCopyPadExtParams<float> scalePadParams{false, 0, 0, 0.0f};
				DataCopyPad(panelScaleLocal_, scaleGm_[blockNOffset], scaleCopyParams, scalePadParams);
			}
			vecQueScale_.EnQue<float>(panelScaleLocal_);
			panelScaleLocal_ = vecQueScale_.DeQue<float>();
			reusePanelScale_ = true;
		}
		uint64_t inputBlockOffset;
		if constexpr (ENABLE_ALIGNED_PACK_B) {
			inputBlockOffset = packB_ ? outputBlockOffset :
				outputBlockOffset + static_cast<uint64_t>(panelNOffset) * singleCoreM_;
		} else {
			inputBlockOffset = outputBlockOffset + static_cast<uint64_t>(panelNOffset) * singleCoreM_;
		}
		for (uint64_t innerTileIdx = subBlockIdx; innerTileIdx < tilesPerPanel;
			innerTileIdx += taskRatio) {
			uint32_t localMTileIdx;
			uint32_t localNTileIdx;
			if constexpr (ENABLE_ALIGNED_PACK_B) {
				localMTileIdx = static_cast<uint32_t>(innerTileIdx % mTilesPerPanel);
				localNTileIdx = static_cast<uint32_t>(innerTileIdx / mTilesPerPanel);
			} else {
				localMTileIdx = static_cast<uint32_t>(innerTileIdx / nTilesPerPanel);
				localNTileIdx = static_cast<uint32_t>(innerTileIdx % nTilesPerPanel);
			}
			const uint32_t mBlockIdx = outputBlockIdx % mBlocks_;
			const uint32_t localMOffset = localMTileIdx * postMTile;
			const uint32_t localNOffset = localNTileIdx * POST_N_TILE;
			const uint32_t globalMOffset = mBlockIdx * singleCoreM_ + localMOffset;
			const uint32_t globalNOffset = blockNOffset + localNOffset;
			if (globalMOffset >= m_ || globalNOffset >= n_) {
				continue;
			}
			const uint32_t curM = Min(postMTile,
				Min(singleCoreM_ - localMOffset, m_ - globalMOffset));
			const uint32_t curN = Min(POST_N_TILE,
				Min(panelN - localNOffset, n_ - globalNOffset));
			if constexpr (ENABLE_ALIGNED_PACK_B) {
				const uint32_t inputLocalNOffset = packB_ ? panelNOffset + localNOffset : localNOffset;
				const uint32_t inputBlockN = packB_ ? singleCoreN_ : panelN;
				ScaleAndStoreTile<USE_ALIGNED_DMA>(inputBlockOffset, localMOffset, inputLocalNOffset,
					globalMOffset, globalNOffset, curM, curN, inputBlockN);
			} else {
				ScaleAndStoreTile<USE_ALIGNED_DMA>(inputBlockOffset, localMOffset, localNOffset,
					globalMOffset, globalNOffset, curM, curN, panelN);
			}
		}
		if (cachePanelScale) {
			reusePanelScale_ = false;
			vecQueScale_.FreeTensor<float>(panelScaleLocal_);
		}
	}

	template <bool USE_ALIGNED_DMA>
	__aicore__ inline void ScaleAndStoreBlockImpl(uint32_t outputBlockIdx)
	{
		const bool useNarrowMTile = singleCoreN_ % FP32_BLOCK_ELEMS == 0U &&
			singleCoreN_ <= NARROW_POST_N_LIMIT;
		const uint32_t narrowMCapacity = useNarrowMTile ? POST_TILE_ELEMS / singleCoreN_ : POST_M_TILE;
		const uint32_t postMTile = useNarrowMTile ?
			Min(NARROW_POST_M_TILE, narrowMCapacity / FP32_BLOCK_ELEMS * FP32_BLOCK_ELEMS) : POST_M_TILE;
		const uint32_t mTilesPerBlock = CeilDiv(singleCoreM_, postMTile);
		const uint32_t nTilesPerBlock = CeilDiv(singleCoreN_, POST_N_TILE);
		const uint64_t tilesPerBlock = static_cast<uint64_t>(mTilesPerBlock) * nTilesPerBlock;
		const uint32_t subBlockIdx = static_cast<uint32_t>(GetSubBlockIdx());
		const uint32_t taskRatio = static_cast<uint32_t>(GetTaskRation());
		const uint32_t nBlockIdx = outputBlockIdx / mBlocks_;
		const uint32_t blockNOffset = nBlockIdx * singleCoreN_;
		const uint64_t inputBlockOffset = static_cast<uint64_t>(outputBlockIdx) * outputBlockElems_;
		const bool cacheBlockScale = !FIXPIPE_COLUMN_SCALE && scaleLen_ != 1U &&
			useNarrowMTile && tilesPerBlock > taskRatio;
		if (cacheBlockScale) {
			panelScaleLocal_ = vecQueScale_.AllocTensor<float>();
			if (singleCoreN_ % FP32_BLOCK_ELEMS == 0U &&
				blockNOffset % FP32_BLOCK_ELEMS == 0U) {
				DataCopyParams scaleCopyParams{
					1U, static_cast<uint16_t>(singleCoreN_ / FP32_BLOCK_ELEMS), 0U, 0U};
				DataCopy(panelScaleLocal_, scaleGm_[blockNOffset], scaleCopyParams);
			} else {
				DataCopyExtParams scaleCopyParams{
					1U, static_cast<uint32_t>(singleCoreN_ * sizeof(float)), 0U, 0U, 0U};
				DataCopyPadExtParams<float> scalePadParams{false, 0U, 0U, 0.0f};
				DataCopyPad(panelScaleLocal_, scaleGm_[blockNOffset], scaleCopyParams, scalePadParams);
			}
			vecQueScale_.EnQue<float>(panelScaleLocal_);
			panelScaleLocal_ = vecQueScale_.DeQue<float>();
			reusePanelScale_ = true;
		}
		for (uint64_t innerTileIdx = subBlockIdx; innerTileIdx < tilesPerBlock;
			innerTileIdx += taskRatio) {
			const uint32_t localMTileIdx = static_cast<uint32_t>(innerTileIdx / nTilesPerBlock);
			const uint32_t localNTileIdx = static_cast<uint32_t>(innerTileIdx % nTilesPerBlock);
			const uint32_t mBlockIdx = outputBlockIdx % mBlocks_;
			const uint32_t localMOffset = localMTileIdx * postMTile;
			const uint32_t localNOffset = localNTileIdx * POST_N_TILE;
			const uint32_t globalMOffset = mBlockIdx * singleCoreM_ + localMOffset;
			const uint32_t globalNOffset = nBlockIdx * singleCoreN_ + localNOffset;
			if (globalMOffset >= m_ || globalNOffset >= n_) {
				continue;
			}
			const uint32_t curM = Min(postMTile,
				Min(singleCoreM_ - localMOffset, m_ - globalMOffset));
			const uint32_t curN = Min(POST_N_TILE,
				Min(singleCoreN_ - localNOffset, n_ - globalNOffset));
			ScaleAndStoreTile<USE_ALIGNED_DMA>(inputBlockOffset, localMOffset, localNOffset,
				globalMOffset, globalNOffset, curM, curN, singleCoreN_);
		}
		if (cacheBlockScale) {
			reusePanelScale_ = false;
			vecQueScale_.FreeTensor<float>(panelScaleLocal_);
		}
	}

	template <bool USE_ALIGNED_DMA>
	__aicore__ inline void ScaleAndStoreTile(
		uint64_t inputBlockOffset,
		uint32_t localMOffset,
		uint32_t localNOffset,
		uint32_t globalMOffset,
		uint32_t globalNOffset,
		uint32_t curM,
		uint32_t curN,
		uint32_t blockN)
	{
		if constexpr (FIXPIPE_COLUMN_SCALE) {
			ScaleTokenAndStoreTile<USE_ALIGNED_DMA>(inputBlockOffset, localMOffset, localNOffset,
				globalMOffset, globalNOffset, curM, curN, blockN);
			return;
		}
		const uint64_t inputOffset = inputBlockOffset +
			static_cast<uint64_t>(localMOffset) * blockN + localNOffset;
		const bool useNarrowPostprocess = curM % FP32_BLOCK_ELEMS == 0U &&
			curN % FP32_BLOCK_ELEMS == 0U && curN <= NARROW_POST_N_LIMIT;
		const bool useWideTokenBroadcast = HAND_MMAD && scaleLen_ != 1U && !reusePanelScale_ &&
			curM % FP32_BLOCK_ELEMS == 0U && curN % FP32_BLOCK_ELEMS == 0U && curM <= POST_M_TILE;
		const bool useAlignedScaleCopy = USE_ALIGNED_DMA && curN % FP32_BLOCK_ELEMS == 0U &&
			globalNOffset % FP32_BLOCK_ELEMS == 0U;
		const bool useAlignedTokenCopy = USE_ALIGNED_DMA && curM % FP32_BLOCK_ELEMS == 0U &&
			globalMOffset % FP32_BLOCK_ELEMS == 0U;
		const bool useAlignedInputCopy = USE_ALIGNED_DMA && curN % FP32_BLOCK_ELEMS == 0U &&
			blockN % FP32_BLOCK_ELEMS == 0U && inputOffset % FP32_BLOCK_ELEMS == 0U;
		const bool useAlignedOutputCopy = USE_ALIGNED_DMA && curN % BF16_BLOCK_ELEMS == 0U &&
			n_ % BF16_BLOCK_ELEMS == 0U && globalNOffset % BF16_BLOCK_ELEMS == 0U;
		const uint32_t tokenScaleOffset = curN;
		LocalTensor<float> scaleLocal;
		const bool useCachedPanelScale = reusePanelScale_ && scaleLen_ != 1U;
		if (useCachedPanelScale) {
			scaleLocal = panelScaleLocal_;
			if (useNarrowPostprocess) {
				SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(0));
				WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(0));
				if (useAlignedTokenCopy) {
					DataCopyParams tokenCopyParams{
						1U, static_cast<uint16_t>(curM / FP32_BLOCK_ELEMS), 0U, 0U};
					DataCopy(scaleLocal[tokenScaleOffset], pertokenScaleGm_[globalMOffset], tokenCopyParams);
				} else {
					DataCopyExtParams tokenCopyParams{
						1U, static_cast<uint32_t>(curM * sizeof(float)), 0U, 0U, 0U};
					DataCopyPadExtParams<float> tokenPadParams{false, 0U, 0U, 0.0f};
					DataCopyPad(scaleLocal[tokenScaleOffset], pertokenScaleGm_[globalMOffset],
						tokenCopyParams, tokenPadParams);
				}
				SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
				WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
			}
		} else if (scaleLen_ != 1U || useNarrowPostprocess) {
			scaleLocal = vecQueScale_.AllocTensor<float>();
			if (scaleLen_ != 1U) {
				if (useAlignedScaleCopy) {
					DataCopyParams scaleCopyParams{
						1U, static_cast<uint16_t>(curN / FP32_BLOCK_ELEMS), 0U, 0U};
					DataCopy(scaleLocal, scaleGm_[globalNOffset], scaleCopyParams);
				} else {
					DataCopyExtParams scaleCopyParams{
						1, static_cast<uint32_t>(curN * sizeof(float)), 0, 0, 0};
					DataCopyPadExtParams<float> scalePadParams{false, 0, 0, 0.0f};
					DataCopyPad(scaleLocal, scaleGm_[globalNOffset], scaleCopyParams, scalePadParams);
				}
			}
			if (useNarrowPostprocess || useWideTokenBroadcast) {
				if (useAlignedTokenCopy) {
					DataCopyParams tokenCopyParams{
						1U, static_cast<uint16_t>(curM / FP32_BLOCK_ELEMS), 0U, 0U};
					DataCopy(scaleLocal[tokenScaleOffset], pertokenScaleGm_[globalMOffset], tokenCopyParams);
				} else {
					DataCopyExtParams tokenCopyParams{
						1, static_cast<uint32_t>(curM * sizeof(float)), 0, 0, 0};
					DataCopyPadExtParams<float> tokenPadParams{false, 0, 0, 0.0f};
					DataCopyPad(scaleLocal[tokenScaleOffset], pertokenScaleGm_[globalMOffset],
						tokenCopyParams, tokenPadParams);
				}
			}
			vecQueScale_.EnQue<float>(scaleLocal);
			scaleLocal = vecQueScale_.DeQue<float>();
		}
		const float scaleScalar = scaleLen_ == 1U ? scaleGm_.GetValue(0) : 1.0f;

		LocalTensor<int32_t> srcLocal = vecQueSrc_.AllocTensor<int32_t>();
		if (useAlignedInputCopy) {
			DataCopyParams copyInParams{
				static_cast<uint16_t>(curM),
				static_cast<uint16_t>(curN / FP32_BLOCK_ELEMS),
				static_cast<uint16_t>((blockN - curN) / FP32_BLOCK_ELEMS),
				0U};
			DataCopy(srcLocal, mmOutGm_[inputOffset], copyInParams);
		} else {
			DataCopyExtParams copyInParams{
				static_cast<uint16_t>(curM),
				static_cast<uint32_t>(curN * sizeof(int32_t)),
				static_cast<uint32_t>((blockN - curN) * sizeof(int32_t)),
				0,
				0};
			DataCopyPadExtParams<int32_t> copyInPadParams{false, 0, 0, 0};
			DataCopyPad(srcLocal, mmOutGm_[inputOffset], copyInParams, copyInPadParams);
		}
		vecQueSrc_.EnQue<int32_t>(srcLocal);
		srcLocal = vecQueSrc_.DeQue<int32_t>();

		LocalTensor<float> fp32Local = vecFp32Tmp_.Get<float>();
		LocalTensor<bfloat16_t> outLocal = vecQueOut_.AllocTensor<bfloat16_t>();
		if (useNarrowPostprocess) {
			const uint32_t tileElems = curM * curN;
			Cast(fp32Local, srcLocal, RoundMode::CAST_RINT, tileElems);
			PipeBarrier<PIPE_V>();
			if (scaleLen_ == 1U) {
				Muls(fp32Local, fp32Local, scaleScalar, tileElems);
			} else {
				BinaryRepeatParams rowBroadcastParams;
				const uint16_t rowBlocks = static_cast<uint16_t>(curN / FP32_BLOCK_ELEMS);
				rowBroadcastParams.dstBlkStride = 1;
				rowBroadcastParams.src0BlkStride = 1;
				rowBroadcastParams.src1BlkStride = 1;
				rowBroadcastParams.dstRepStride = rowBlocks;
				rowBroadcastParams.src0RepStride = rowBlocks;
				rowBroadcastParams.src1RepStride = 0;
				for (uint32_t columnOffset = 0U; columnOffset < curN; columnOffset += VECTOR_FP32_ELEMS) {
					const uint64_t mask = Min(VECTOR_FP32_ELEMS, curN - columnOffset);
					Mul(fp32Local[columnOffset], fp32Local[columnOffset], scaleLocal[columnOffset],
						mask, static_cast<uint8_t>(curM), rowBroadcastParams);
				}
			}
			PipeBarrier<PIPE_V>();
			LocalTensor<float> tokenBroadcast = srcLocal.ReinterpretCast<float>();
			LocalTensor<float> tokenScaleLocal = scaleLocal[tokenScaleOffset];
			Brcb(tokenBroadcast, tokenScaleLocal, static_cast<uint8_t>(curM / FP32_BLOCK_ELEMS),
				{1, FP32_BLOCK_ELEMS});
			PipeBarrier<PIPE_V>();
			if (curN >= 128U) {
				const uint8_t rowBlocks = static_cast<uint8_t>(curN / FP32_BLOCK_ELEMS);
				BinaryRepeatParams tokenParams{1, 1, 0, rowBlocks, rowBlocks, 1};
				for (uint32_t column = 0U; column < curN; column += VECTOR_FP32_ELEMS) {
					const uint64_t mask = Min(VECTOR_FP32_ELEMS, curN - column);
					Mul(fp32Local[column], fp32Local[column], tokenBroadcast,
						mask, static_cast<uint8_t>(curM), tokenParams);
				}
			} else {
			BinaryRepeatParams columnBroadcastParams;
			const uint16_t rowBlocks = static_cast<uint16_t>(curN / FP32_BLOCK_ELEMS);
			columnBroadcastParams.dstBlkStride = rowBlocks;
			columnBroadcastParams.src0BlkStride = rowBlocks;
			columnBroadcastParams.src1BlkStride = 1;
			columnBroadcastParams.dstRepStride = 1;
			columnBroadcastParams.src0RepStride = 1;
			columnBroadcastParams.src1RepStride = 0;
			for (uint32_t rowOffset = 0U; rowOffset < curM; rowOffset += FP32_BLOCK_ELEMS) {
				const uint64_t mask = Min(FP32_BLOCK_ELEMS, curM - rowOffset) * FP32_BLOCK_ELEMS;
				Mul(fp32Local[rowOffset * curN], fp32Local[rowOffset * curN],
					tokenBroadcast[rowOffset * FP32_BLOCK_ELEMS], mask,
					static_cast<uint8_t>(rowBlocks), columnBroadcastParams);
			}
			}
			PipeBarrier<PIPE_V>();
			Cast(outLocal, fp32Local, RoundMode::CAST_RINT, tileElems);
			PipeBarrier<PIPE_V>();
		} else {
			const uint32_t tileElems = curM * curN;
			Cast(fp32Local, srcLocal, RoundMode::CAST_RINT, tileElems);
			PipeBarrier<PIPE_V>();
			if (scaleLen_ != 1U) {
				for (uint32_t row = 0U; row < curM; ++row) {
					const uint32_t localOffset = row * curN;
					Mul(fp32Local[localOffset], fp32Local[localOffset], scaleLocal, curN);
				}
				PipeBarrier<PIPE_V>();
			}
			const bool wideCompactRow = scaleLen_ != 1U && !useCachedPanelScale &&
				curM % FP32_BLOCK_ELEMS == 0U && curN % FP32_BLOCK_ELEMS == 0U &&
				curM <= POST_M_TILE && localNOffset == 0U && curN == blockN &&
				globalNOffset % FP32_BLOCK_ELEMS == 0U;
			if (useWideTokenBroadcast) {
				LocalTensor<float> tokenBroadcast = srcLocal.ReinterpretCast<float>();
				Brcb(tokenBroadcast, scaleLocal[tokenScaleOffset],
					static_cast<uint8_t>(curM / FP32_BLOCK_ELEMS), {1, FP32_BLOCK_ELEMS});
				PipeBarrier<PIPE_V>();
				// Sweep each contiguous row: a 2048-column row exceeds the
				// 8-bit block stride limit of the cross-row broadcast form.
				BinaryRepeatParams tokenParams{1, 1, 0, 8, 8, 0};
				const uint32_t fullRepeats = curN / VECTOR_FP32_ELEMS;
				const uint32_t tail = curN % VECTOR_FP32_ELEMS;
				for (uint32_t row = 0U; row < curM; ++row) {
					const uint32_t localOffset = row * curN;
					if (fullRepeats != 0U) {
						Mul(fp32Local[localOffset], fp32Local[localOffset],
							tokenBroadcast[row * FP32_BLOCK_ELEMS], VECTOR_FP32_ELEMS,
							static_cast<uint8_t>(fullRepeats), tokenParams);
					}
					if (tail != 0U) {
						const uint32_t tailOffset = localOffset + fullRepeats * VECTOR_FP32_ELEMS;
						Mul(fp32Local[tailOffset], fp32Local[tailOffset],
							tokenBroadcast[row * FP32_BLOCK_ELEMS], tail, 1U, tokenParams);
					}
				}
			} else if (wideCompactRow) {
				LocalTensor<float> tokenScaleLocal = scaleLocal[tokenScaleOffset];
				DataCopyExtParams tokenCopyParams{
					1U, static_cast<uint32_t>(curM * sizeof(float)), 0U, 0U, 0U};
				DataCopyPadExtParams<float> tokenPadParams{false, 0U, 0U, 0.0f};
				DataCopyPad(tokenScaleLocal, pertokenScaleGm_[globalMOffset],
					tokenCopyParams, tokenPadParams);
				SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
				WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
				LocalTensor<float> tokenBroadcast = srcLocal.ReinterpretCast<float>();
				Brcb(tokenBroadcast, tokenScaleLocal,
					static_cast<uint8_t>(curM / FP32_BLOCK_ELEMS), {1, FP32_BLOCK_ELEMS});
				PipeBarrier<PIPE_V>();
				BinaryRepeatParams wideTokenParams;
				const uint16_t rowBlocks = static_cast<uint16_t>(curN / FP32_BLOCK_ELEMS);
				wideTokenParams.dstBlkStride = rowBlocks;
				wideTokenParams.src0BlkStride = rowBlocks;
				wideTokenParams.src1BlkStride = 1;
				wideTokenParams.dstRepStride = 1;
				wideTokenParams.src0RepStride = 1;
				wideTokenParams.src1RepStride = 0;
				for (uint32_t rowOffset = 0U; rowOffset < curM; rowOffset += FP32_BLOCK_ELEMS) {
					const uint64_t mask = Min(FP32_BLOCK_ELEMS, curM - rowOffset) * FP32_BLOCK_ELEMS;
					Mul(fp32Local[rowOffset * curN], fp32Local[rowOffset * curN],
						tokenBroadcast[rowOffset * FP32_BLOCK_ELEMS], mask,
						static_cast<uint8_t>(rowBlocks), wideTokenParams);
				}
			} else {
				const bool cacheTokenScale = scaleLen_ != 1U && curM <= POST_M_TILE;
				if (cacheTokenScale) {
					LocalTensor<float> tokenScaleCache = vecTokenScaleCache_.Get<float>();
					DataCopyExtParams tokenCopyParams{
						1U, static_cast<uint32_t>(curM * sizeof(float)), 0U, 0U, 0U};
					DataCopyPadExtParams<float> tokenPadParams{false, 0U, 0U, 0.0f};
					DataCopyPad(tokenScaleCache, pertokenScaleGm_[globalMOffset],
						tokenCopyParams, tokenPadParams);
					SetFlag<HardEvent::MTE2_S>(static_cast<event_t>(0));
					WaitFlag<HardEvent::MTE2_S>(static_cast<event_t>(0));
					for (uint32_t row = 0U; row < curM; ++row) {
						const float tokenScale = tokenScaleCache.GetValue(row);
						Muls(fp32Local[row * curN], fp32Local[row * curN], tokenScale, curN);
					}
				} else {
					for (uint32_t row = 0U; row < curM; ++row) {
						const float tokenScale = pertokenScaleGm_.GetValue(globalMOffset + row);
						if (scaleLen_ == 1U) {
							Muls(fp32Local[row * curN], fp32Local[row * curN],
								scaleScalar * tokenScale, curN);
						} else {
							Muls(fp32Local[row * curN], fp32Local[row * curN], tokenScale, curN);
						}
					}
				}
			}
			PipeBarrier<PIPE_V>();
			Cast(outLocal, fp32Local, RoundMode::CAST_RINT, tileElems);
			PipeBarrier<PIPE_V>();
		}
		vecQueOut_.EnQue<bfloat16_t>(outLocal);
		outLocal = vecQueOut_.DeQue<bfloat16_t>();
		if (useAlignedOutputCopy) {
			DataCopyParams copyOutParams{
				static_cast<uint16_t>(curM),
				static_cast<uint16_t>(curN / BF16_BLOCK_ELEMS),
				0U,
				static_cast<uint16_t>((n_ - curN) / BF16_BLOCK_ELEMS)};
			DataCopy(outGm_[static_cast<uint64_t>(globalMOffset) * n_ + globalNOffset],
				outLocal, copyOutParams);
		} else {
			DataCopyExtParams copyOutParams{
				static_cast<uint16_t>(curM),
				static_cast<uint32_t>(curN * sizeof(bfloat16_t)),
				0,
				static_cast<uint32_t>((n_ - curN) * sizeof(bfloat16_t)),
				0};
			DataCopyPad(outGm_[static_cast<uint64_t>(globalMOffset) * n_ + globalNOffset],
				outLocal, copyOutParams);
		}
		vecQueOut_.FreeTensor<bfloat16_t>(outLocal);
		vecQueSrc_.FreeTensor<int32_t>(srcLocal);
		if (!useCachedPanelScale && (scaleLen_ != 1U || useNarrowPostprocess)) {
			vecQueScale_.FreeTensor<float>(scaleLocal);
		}
	}

	template <bool USE_ALIGNED_DMA>
	__aicore__ inline void ScaleTokenAndStoreTile(
		uint64_t inputBlockOffset,
		uint32_t localMOffset,
		uint32_t localNOffset,
		uint32_t globalMOffset,
		uint32_t globalNOffset,
		uint32_t curM,
		uint32_t curN,
		uint32_t blockN)
	{
		const uint64_t inputOffset = inputBlockOffset +
			static_cast<uint64_t>(localMOffset) * blockN + localNOffset;
		const bool useNarrowPostprocess = curM % FP32_BLOCK_ELEMS == 0U &&
			curN % FP32_BLOCK_ELEMS == 0U && curN <= NARROW_POST_N_LIMIT;
		const bool useAlignedTokenCopy = USE_ALIGNED_DMA && curM % FP32_BLOCK_ELEMS == 0U &&
			globalMOffset % FP32_BLOCK_ELEMS == 0U;
		const bool useAlignedInputCopy = USE_ALIGNED_DMA && curN % FP16_BLOCK_ELEMS == 0U &&
			blockN % FP16_BLOCK_ELEMS == 0U && inputOffset % FP16_BLOCK_ELEMS == 0U;
		const bool useAlignedOutputCopy = USE_ALIGNED_DMA && curN % BF16_BLOCK_ELEMS == 0U &&
			n_ % BF16_BLOCK_ELEMS == 0U && globalNOffset % BF16_BLOCK_ELEMS == 0U;
		const uint32_t tileElems = curM * curN;

		LocalTensor<float> tokenScaleLocal;
		if (useNarrowPostprocess) {
			tokenScaleLocal = vecQueScale_.AllocTensor<float>();
			if (useAlignedTokenCopy) {
				DataCopyParams tokenCopyParams{
					1U, static_cast<uint16_t>(curM / FP32_BLOCK_ELEMS), 0U, 0U};
				DataCopy(tokenScaleLocal, pertokenScaleGm_[globalMOffset], tokenCopyParams);
			} else {
				DataCopyExtParams tokenCopyParams{
					1U, static_cast<uint32_t>(curM * sizeof(float)), 0U, 0U, 0U};
				DataCopyPadExtParams<float> tokenPadParams{false, 0U, 0U, 0.0f};
				DataCopyPad(tokenScaleLocal, pertokenScaleGm_[globalMOffset],
					tokenCopyParams, tokenPadParams);
			}
			vecQueScale_.EnQue<float>(tokenScaleLocal);
			tokenScaleLocal = vecQueScale_.DeQue<float>();
		}

		LocalTensor<half> scaledLocal = vecQueSrc_.AllocTensor<half>();
		if (useAlignedInputCopy) {
			DataCopyParams copyInParams{
				static_cast<uint16_t>(curM),
				static_cast<uint16_t>(curN / FP16_BLOCK_ELEMS),
				static_cast<uint16_t>((blockN - curN) / FP16_BLOCK_ELEMS),
				0U};
			DataCopy(scaledLocal, mmScaledOutGm_[inputOffset], copyInParams);
		} else {
			DataCopyExtParams copyInParams{
				static_cast<uint16_t>(curM),
				static_cast<uint32_t>(curN * sizeof(half)),
				static_cast<uint32_t>((blockN - curN) * sizeof(half)),
				0U,
				0U};
			DataCopyPadExtParams<half> copyInPadParams{false, 0U, 0U, static_cast<half>(0.0f)};
			DataCopyPad(scaledLocal, mmScaledOutGm_[inputOffset], copyInParams, copyInPadParams);
		}
		vecQueSrc_.EnQue<half>(scaledLocal);
		scaledLocal = vecQueSrc_.DeQue<half>();

		LocalTensor<float> fp32Local = vecFp32Tmp_.Get<float>();
		LocalTensor<bfloat16_t> outLocal = vecQueOut_.AllocTensor<bfloat16_t>();
		Cast(fp32Local, scaledLocal, RoundMode::CAST_NONE, tileElems);
		PipeBarrier<PIPE_V>();
		if (useNarrowPostprocess) {
			LocalTensor<float> tokenBroadcast = outLocal.template ReinterpretCast<float>();
			Brcb(tokenBroadcast, tokenScaleLocal, static_cast<uint8_t>(curM / FP32_BLOCK_ELEMS),
				{1, FP32_BLOCK_ELEMS});
			PipeBarrier<PIPE_V>();
			BinaryRepeatParams columnBroadcastParams;
			const uint16_t rowBlocks = static_cast<uint16_t>(curN / FP32_BLOCK_ELEMS);
			columnBroadcastParams.dstBlkStride = rowBlocks;
			columnBroadcastParams.src0BlkStride = rowBlocks;
			columnBroadcastParams.src1BlkStride = 1;
			columnBroadcastParams.dstRepStride = 1;
			columnBroadcastParams.src0RepStride = 1;
			columnBroadcastParams.src1RepStride = 0;
			for (uint32_t rowOffset = 0U; rowOffset < curM; rowOffset += FP32_BLOCK_ELEMS) {
				const uint64_t mask = Min(FP32_BLOCK_ELEMS, curM - rowOffset) * FP32_BLOCK_ELEMS;
				Mul(fp32Local[rowOffset * curN], fp32Local[rowOffset * curN],
					tokenBroadcast[rowOffset * FP32_BLOCK_ELEMS], mask,
					static_cast<uint8_t>(rowBlocks), columnBroadcastParams);
			}
		} else {
			for (uint32_t row = 0U; row < curM; ++row) {
				const uint32_t localOffset = row * curN;
				const float tokenScale = pertokenScaleGm_.GetValue(globalMOffset + row);
				Muls(fp32Local[localOffset], fp32Local[localOffset], tokenScale, curN);
			}
		}
		PipeBarrier<PIPE_V>();
		Cast(outLocal, fp32Local, RoundMode::CAST_RINT, tileElems);
		PipeBarrier<PIPE_V>();
		vecQueOut_.EnQue<bfloat16_t>(outLocal);
		outLocal = vecQueOut_.DeQue<bfloat16_t>();
		if (useAlignedOutputCopy) {
			DataCopyParams copyOutParams{
				static_cast<uint16_t>(curM),
				static_cast<uint16_t>(curN / BF16_BLOCK_ELEMS),
				0U,
				static_cast<uint16_t>((n_ - curN) / BF16_BLOCK_ELEMS)};
			DataCopy(outGm_[static_cast<uint64_t>(globalMOffset) * n_ + globalNOffset],
				outLocal, copyOutParams);
		} else {
			DataCopyExtParams copyOutParams{
				static_cast<uint16_t>(curM),
				static_cast<uint32_t>(curN * sizeof(bfloat16_t)),
				0U,
				static_cast<uint32_t>((n_ - curN) * sizeof(bfloat16_t)),
				0U};
			DataCopyPad(outGm_[static_cast<uint64_t>(globalMOffset) * n_ + globalNOffset],
				outLocal, copyOutParams);
		}
		vecQueOut_.FreeTensor<bfloat16_t>(outLocal);
		vecQueSrc_.FreeTensor<half>(scaledLocal);
		if (useNarrowPostprocess) {
			vecQueScale_.FreeTensor<float>(tokenScaleLocal);
		}
	}

	__aicore__ inline uint64_t GetAOffset(uint32_t mOffset) const
	{
		return TRANS_X1 ? static_cast<uint64_t>(mOffset) : static_cast<uint64_t>(mOffset) * k_;
	}

	__aicore__ inline uint64_t GetBOffset(uint32_t nOffset) const
	{
		return TRANS_X2 ? static_cast<uint64_t>(nOffset) * k_ : static_cast<uint64_t>(nOffset);
	}

	__aicore__ inline uint32_t CeilDiv(uint32_t value, uint32_t factor) const
	{
		return (value + factor - 1U) / factor;
	}

	__aicore__ inline uint32_t Min(uint32_t lhs, uint32_t rhs) const
	{
		return lhs < rhs ? lhs : rhs;
	}

	__aicore__ inline uint32_t Max(uint32_t lhs, uint32_t rhs) const
	{
		return lhs > rhs ? lhs : rhs;
	}

	__aicore__ inline uint64_t AlignUp64(uint64_t value, uint64_t align) const
	{
		return (value + align - 1U) / align * align;
	}

	static constexpr uint32_t BUFFER_NUM = 1;
	static constexpr uint32_t AXIS_API_LIMIT = 65535;
	static constexpr uint32_t DATA_COPY_BLOCK_BYTES = 32;
	static constexpr uint32_t DATA_COPY_MAX_BLOCKS = 65535;
	static constexpr uint32_t PACK_BUFFER_BYTES = 64U * 1024U;
	static constexpr uint32_t MIN_ALIGNED_PACK_A_PIPELINED_TILES = 16;
	static constexpr uint32_t MIN_PIPELINED_PACK_TILES = 12;
	static constexpr uint32_t MIN_STREAM_PACK_TILES = 4;
	static constexpr uint32_t FP32_BLOCK_ELEMS = 8;
	static constexpr uint32_t FP16_BLOCK_ELEMS = 16;
	static constexpr uint32_t UINT64_BLOCK_ELEMS = DATA_COPY_BLOCK_BYTES / sizeof(uint64_t);
	static constexpr uint32_t BF16_BLOCK_ELEMS = 16;
	static constexpr uint32_t ALIGNED_DMA_N_LIMIT = 64;
	static constexpr uint32_t VECTOR_FP32_ELEMS = 64;
	static constexpr uint32_t POST_M_TILE = 8;
	static constexpr uint32_t POST_N_TILE = 2048;
	static constexpr uint32_t BASE_POST_N_TILE = 1024;
	static constexpr uint32_t NARROW_POST_M_TILE = 128;
	static constexpr uint32_t NARROW_POST_N_LIMIT = 256;
	static constexpr uint64_t MIN_M_PANEL_PACKED_A_BYTES = 2U * 1024U * 1024U;
	static constexpr uint64_t MIN_M_PANEL_OUTPUT_BYTES = 1024U * 1024U;
	static constexpr uint32_t ALIGNED_PACK_A_OUTPUT_PANEL_M = 512;
	static constexpr uint32_t PACKED_A_PIPELINE_SLOTS = 2;
	static constexpr uint32_t OUTPUT_M_PIPELINE_SLOTS = ENABLE_C_PANEL_PREFETCH ? 2U : 3U;
	static constexpr uint32_t PREFETCH_VECTOR_M_TILE = 128;
	static constexpr uint32_t PREFETCH_PRIMARY_BYTES = 128U * 1024U;
	static constexpr uint32_t PREFETCH_FP32_WORK_BYTES = 64U * 1024U;
	static constexpr uint32_t OUTPUT_PANEL_M = 1024;
	static constexpr uint32_t MAX_OUTPUT_M_PANELS = 30;
	static constexpr uint32_t ALIGNED_PACK_B_OUTPUT_PANEL_N = 1024;
	static constexpr uint32_t PACKED_B_PIPELINE_SLOTS = 2;
	static constexpr uint32_t OUTPUT_PANEL_N = 2048;
	static constexpr uint32_t MAX_OUTPUT_PANELS = 30;
	static constexpr uint32_t PHYSICAL_AIC_CORE_NUM = 20;
	static constexpr uint32_t FINE_PANEL_CORE_UTIL_NUM = 4;
	static constexpr uint32_t FINE_PANEL_CORE_UTIL_DEN = 5;
	static constexpr uint32_t POST_TILE_ELEMS = POST_M_TILE * POST_N_TILE;
	static constexpr uint64_t WORKSPACE_ALIGN = 512;
	static constexpr uint32_t PACK_PANEL_READY_FLAG = 4;
	static constexpr uint32_t C_PANEL_RELEASE_FLAG = 6;
	// This B-panel path is disjoint from the M-panel C-slot protocol.
	static constexpr uint32_t PACKED_B_RELEASE_FLAG = 6;
	static constexpr uint32_t PACK_READY_FLAG = 8;
	static constexpr uint32_t CUBE_READY_FLAG = 9;
	static constexpr uint32_t FIXPIPE_SCALE_MASK = 0xFFFFE000U;

	matmul::MatmulImpl<AMatmulType, BMatmulType, CMatmulType, BiasMatmulType, MM_CFG> mm_;
	TPipe* pipe_ = nullptr;
	TQue<QuePosition::VECIN, 1> vecQueSrc_;
	TQue<QuePosition::VECIN, 1> vecQueScale_;
	TQue<QuePosition::VECOUT, 1> vecQueOut_;
	TBuf<TPosition::VECCALC> vecFp32Tmp_;
	TBuf<TPosition::VECCALC> vecTokenScaleCache_;
	LocalTensor<float> panelScaleLocal_;
	GlobalTensor<int8_t> x1Gm_;
	GlobalTensor<int8_t> x2Gm_;
	GlobalTensor<int8_t> packedAGm_;
	GlobalTensor<int8_t> packedBGm_;
	GlobalTensor<int32_t> mmOutGm_;
	GlobalTensor<half> mmScaledOutGm_;
	GlobalTensor<float> scaleGm_;
	GlobalTensor<uint32_t> scaleBitsGm_;
	GlobalTensor<uint64_t> quantScaleGm_;
	GlobalTensor<float> pertokenScaleGm_;
	GlobalTensor<bfloat16_t> outGm_;
	uint32_t blockIdx_ = 0;
	uint32_t usedCoreNum_ = 0;
	uint32_t m_ = 0;
	uint32_t n_ = 0;
	uint32_t k_ = 0;
	uint32_t scaleLen_ = 0;
	uint32_t singleCoreM_ = 0;
	uint32_t singleCoreN_ = 0;
	uint32_t baseM_ = 0;
	uint32_t baseN_ = 0;
	uint32_t mBlocks_ = 0;
	uint32_t nBlocks_ = 0;
	bool packA_ = false;
	bool packB_ = false;
	uint64_t outputBlocks_ = 0;
	uint64_t outputBlockElems_ = 0;
	uint64_t packedAWorkspaceBytes_ = 0;
	uint64_t packedBWorkspaceBytes_ = 0;
	bool reusePanelScale_ = false;
};

template <bool DIRECT_WIDE = false>
class QuantBatchMatMulV3CoarsePackedA {
public:
	__aicore__ inline QuantBatchMatMulV3CoarsePackedA() {}

	__aicore__ inline void Init(
		GM_ADDR x1,
		GM_ADDR x2,
		GM_ADDR scale,
		GM_ADDR pertokenScale,
		GM_ADDR out,
		GM_ADDR userWorkspace,
		TPipe* pipe,
		const QuantBatchMatMulV3TilingData* tilingData)
	{
		if ASCEND_IS_AIV {
			blockIdx_ = static_cast<uint32_t>(GetBlockIdx()) /
				static_cast<uint32_t>(GetTaskRation());
		} else {
			blockIdx_ = static_cast<uint32_t>(GetBlockIdx());
		}
		pipe_ = pipe;
		m_ = static_cast<uint32_t>(tilingData->m);
		n_ = static_cast<uint32_t>(tilingData->n);
		k_ = static_cast<uint32_t>(tilingData->k);
		scaleLen_ = static_cast<uint32_t>(tilingData->scaleLen);
		singleCoreM_ = static_cast<uint32_t>(tilingData->matmulTiling.singleCoreM);
		usedCoreNum_ = static_cast<uint32_t>(tilingData->matmulTiling.usedCoreNum);
		if (blockIdx_ >= usedCoreNum_ || singleCoreM_ == 0U) {
			return;
		}

		mBlocks_ = CeilDiv(m_, singleCoreM_);
		packedAWorkspaceBytes_ = AlignUp64(
			static_cast<uint64_t>(mBlocks_) * singleCoreM_ * k_, WORKSPACE_ALIGN);
		outputBlockElems_ = static_cast<uint64_t>(singleCoreM_) * n_;
		useStagedPack_ = !DIRECT_WIDE && k_ > PACK_STAGE_K && k_ <= 2U * PACK_STAGE_K &&
			(singleCoreM_ / PANEL_M) * CeilDiv(k_, PACK_STAGE_K) <= PACK_STAGE_FLAGS;

		x1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1),
			static_cast<uint64_t>(tilingData->x1Dim0) * tilingData->x1Dim1);
		x2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2),
			static_cast<uint64_t>(tilingData->x2Dim0) * tilingData->x2Dim1);
		scaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale), scaleLen_);
		pertokenScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pertokenScale), m_);
		outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out),
			static_cast<uint64_t>(m_) * n_);
		packedAGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(userWorkspace),
			packedAWorkspaceBytes_);
		mmOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(
			userWorkspace + packedAWorkspaceBytes_),
			static_cast<uint64_t>(mBlocks_) * outputBlockElems_);

		if ASCEND_IS_AIV {
			pipe_->InitBuffer(packBuffer_, 2U * PACK_BUFFER_BYTES);
			pipe_->InitBuffer(postSrcBuf_, POST_SLOTS * POST_TILE_ELEMS * sizeof(int32_t));
			pipe_->InitBuffer(postScaleBuf_, POST_SLOTS * MAX_POST_ROWS * sizeof(float));
			pipe_->InitBuffer(vecFp32Tmp_, POST_TILE_ELEMS * sizeof(float));
			pipe_->InitBuffer(channelScaleBuf_, MAX_N * sizeof(float));
		}
	}

	__aicore__ inline void Process()
	{
		if (blockIdx_ >= usedCoreNum_ || m_ == 0U || n_ == 0U || k_ == 0U ||
			singleCoreM_ == 0U || mBlocks_ == 0U) {
			return;
		}
		if ASCEND_IS_AIV {
			for (uint32_t slot = 0U; slot < POST_SLOTS; ++slot) {
				SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(POST_EVENT_BASE + slot));
			}
			if constexpr (DIRECT_WIDE) {
				for (uint32_t groupIdx = 0U; groupIdx < GetGroupCount(); ++groupIdx) {
					CrossCoreWaitFlag<2, PIPE_MTE2>(static_cast<uint16_t>(C_READY_FLAG - groupIdx));
					ScaleAndStoreGroup(groupIdx);
				}
			} else {
				if (useStagedPack_) {
					PackStagedGroups();
				} else {
					PackGroups();
				}
			// PackGroups consumes all but the final two groups while packing.
			for (uint32_t groupIdx = GetGroupCount() - 2U;
				groupIdx < GetGroupCount(); ++groupIdx) {
				CrossCoreWaitFlag<2, PIPE_MTE2>(
					static_cast<uint16_t>(C_READY_FLAG - groupIdx));
				ScaleAndStoreGroup(groupIdx);
			}
			}
			for (uint32_t slot = 0U; slot < POST_SLOTS; ++slot) {
				WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(POST_EVENT_BASE + slot));
			}
		}
		if ASCEND_IS_AIC {
			ComputeGroups();
		}
	}

private:
	__aicore__ inline uint32_t GetGroupCount() const
	{
		// Publish smaller complete panels when four equal groups are possible.
		return (singleCoreM_ / PANEL_M) % 4U == 0U ? 4U : 2U;
	}

	__aicore__ inline uint32_t PhysicalPanel(uint32_t panel) const
	{
		if constexpr (DIRECT_WIDE) {
			const uint32_t groups = GetGroupCount();
			const uint32_t panelsPerGroup = singleCoreM_ / PANEL_M / groups;
			return ((panel / panelsPerGroup + blockIdx_) % groups) * panelsPerGroup +
				panel % panelsPerGroup;
		}
		return panel;
	}

	__aicore__ inline void PackGroups()
	{
		const uint32_t totalPanels = singleCoreM_ / PANEL_M;
		const uint32_t panelsPerGroup = totalPanels / GetGroupCount();
		const uint32_t mBlockIdx = blockIdx_;
		const uint32_t subBlockIdx = static_cast<uint32_t>(GetSubBlockIdx());
		const uint32_t taskRatio = static_cast<uint32_t>(GetTaskRation());
		const uint32_t rowsPerTile = Min(k_, 2U * PACK_BUFFER_BYTES / PANEL_M);
		const uint16_t blockLen = static_cast<uint16_t>(PANEL_M / DATA_COPY_BLOCK_BYTES);
		const uint16_t srcStride = static_cast<uint16_t>(
			(m_ - PANEL_M) / DATA_COPY_BLOCK_BYTES);
		LocalTensor<int8_t> packLocal = packBuffer_.Get<int8_t>();
		bool slotUsed = false;
		for (uint32_t groupIdx = 0U; groupIdx < GetGroupCount(); ++groupIdx) {
			const uint32_t firstPanel = groupIdx * panelsPerGroup;
			for (uint32_t localPanel = 0U; localPanel < panelsPerGroup; ++localPanel) {
				const uint32_t panelIdx = firstPanel + localPanel;
				const uint32_t globalMOffset = mBlockIdx * singleCoreM_ + panelIdx * PANEL_M;
				for (uint32_t kOffset = subBlockIdx * rowsPerTile; kOffset < k_;
					kOffset += rowsPerTile * taskRatio) {
					if (slotUsed) {
						WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
					}
					const uint32_t curRows = Min(rowsPerTile, k_ - kOffset);
					DataCopyParams copyInParams{
						static_cast<uint16_t>(curRows), blockLen, srcStride, 0U};
					DataCopy(packLocal,
						x1Gm_[static_cast<uint64_t>(kOffset) * m_ + globalMOffset],
						copyInParams);
					SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
					WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
					DataCopyParams copyOutParams{
						static_cast<uint16_t>(curRows), blockLen, 0U, 0U};
					const uint64_t packedOffset =
						static_cast<uint64_t>(mBlockIdx) * singleCoreM_ * k_ +
						static_cast<uint64_t>(panelIdx) * PANEL_M * k_ +
						static_cast<uint64_t>(kOffset) * PANEL_M;
					DataCopy(packedAGm_[packedOffset], packLocal, copyOutParams);
					SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
					slotUsed = true;
				}
			}
			CrossCoreSetFlag<2, PIPE_MTE3>(
				static_cast<uint16_t>(PACK_READY_FLAG + groupIdx));
			// Keep two newer groups published before consuming an older result.
			// Postprocessing owns separate UB; the pack slot events stay live.
			if (groupIdx >= 2U) {
				CrossCoreWaitFlag<2, PIPE_MTE2>(C_READY_FLAG - (groupIdx - 2U));
				ScaleAndStoreGroup(groupIdx - 2U);
			}
		}
		// MTE3 publishes each group after its stores. Drain the final slot.
		if (slotUsed) {
			WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
		}
	}

	__aicore__ inline void PackStagedGroups()
	{
		const uint32_t chunks = CeilDiv(k_, PACK_STAGE_K);
		const uint32_t panelsPerGroup = singleCoreM_ / PANEL_M / GetGroupCount();
		const uint32_t subBlockIdx = static_cast<uint32_t>(GetSubBlockIdx());
		const uint32_t taskRatio = static_cast<uint32_t>(GetTaskRation());
		const uint16_t blockLen = static_cast<uint16_t>(PANEL_M / DATA_COPY_BLOCK_BYTES);
		const uint16_t srcStride = static_cast<uint16_t>((m_ - PANEL_M) / DATA_COPY_BLOCK_BYTES);
		LocalTensor<int8_t> packLocal = packBuffer_.Get<int8_t>();
		SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
		SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
		for (uint32_t group = 0U; group < GetGroupCount(); ++group) {
			for (uint32_t localPanel = 0U; localPanel < panelsPerGroup; ++localPanel) {
				const uint32_t panel = group * panelsPerGroup + localPanel;
				const uint32_t globalMOffset = blockIdx_ * singleCoreM_ + panel * PANEL_M;
				for (uint32_t chunk = 0U; chunk < chunks; ++chunk) {
					const uint32_t stage = panel * chunks + chunk;
					const uint32_t slot = stage & 1U;
					const event_t event = static_cast<event_t>(slot);
					const uint32_t rows = Min(PACK_STAGE_K, k_ - chunk * PACK_STAGE_K) / taskRatio;
					const uint32_t kOffset = chunk * PACK_STAGE_K + subBlockIdx * rows;
					WaitFlag<HardEvent::MTE3_MTE2>(event);
					auto local = packLocal[slot * PACK_BUFFER_BYTES];
					DataCopyParams cpIn{static_cast<uint16_t>(rows), blockLen, srcStride, 0U};
					DataCopy(local, x1Gm_[static_cast<uint64_t>(kOffset) * m_ + globalMOffset], cpIn);
					SetFlag<HardEvent::MTE2_MTE3>(event);
					WaitFlag<HardEvent::MTE2_MTE3>(event);
					const uint64_t offset = static_cast<uint64_t>(blockIdx_) * singleCoreM_ * k_ +
						static_cast<uint64_t>(panel) * PANEL_M * k_ +
						static_cast<uint64_t>(kOffset) * PANEL_M;
					DataCopyParams cpOut{static_cast<uint16_t>(rows), blockLen, 0U, 0U};
					DataCopy(packedAGm_[offset], local, cpOut);
					SetFlag<HardEvent::MTE3_MTE2>(event);
					CrossCoreSetFlag<2, PIPE_MTE3>(static_cast<uint16_t>(stage));
				}
			}
			if (group >= 2U) {
				CrossCoreWaitFlag<2, PIPE_MTE2>(C_READY_FLAG - (group - 2U));
				ScaleAndStoreGroup(group - 2U);
			}
		}
		WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
		WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
	}

	__aicore__ inline void CopyNarrowSlice(
		LocalTensor<int8_t> dst, uint32_t panel, uint32_t chunk)
	{
		constexpr uint32_t sliceK = 128U;
		if constexpr (DIRECT_WIDE) {
			CopyWideInput(dst, panel, chunk * sliceK, Min(sliceK, k_ - chunk * sliceK));
			return;
		}
		Nd2NzParams cp{};
		cp.ndNum = 1; cp.nValue = Min(sliceK, k_ - chunk * sliceK);
		cp.dValue = PANEL_M; cp.srcDValue = PANEL_M;
		cp.dstNzC0Stride = cp.nValue; cp.dstNzNStride = 1;
		const uint64_t offset = static_cast<uint64_t>(blockIdx_) * singleCoreM_ * k_ +
			static_cast<uint64_t>(panel) * PANEL_M * k_ + chunk * sliceK * PANEL_M;
		DataCopy(dst, packedAGm_[offset], cp);
	}

	__aicore__ inline void ComputeGroups()
	{
		// Narrow output: retain a larger M accumulator while streaming K slices.
		constexpr uint32_t sliceK = 128U;
		constexpr uint32_t innerK = 32U;
		const uint32_t panels = singleCoreM_ / PANEL_M;
		const uint32_t perGroup = panels / GetGroupCount();
		const bool fullPanelPipeline = !useStagedPack_ && k_ > sliceK && k_ <= 256U;
		const uint32_t a1SlotBytes = PANEL_M * (fullPanelPipeline ? k_ : sliceK);
		LocalTensor<int8_t> a1(TPosition::A1, 0U, 2U * a1SlotBytes);
		LocalTensor<int8_t> b1(TPosition::B1,
			fullPanelPipeline ? 0U : 2U * a1SlotBytes, B1_BYTES);
		LocalTensor<int8_t> a2(TPosition::A2, 0U, 2U * PANEL_M * innerK);
		LocalTensor<int8_t> b2(TPosition::B2, 0U, L0B_BYTES);
		LocalTensor<int32_t> c(TPosition::CO1, 0U, PANEL_M * MAX_N);
		CopyBToB1(b1);
		SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
		WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
		LoadBToB2(b1, b2, n_);
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
		SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
		SetFlag<HardEvent::FIX_M>(EVENT_ID6);
		uint32_t op = 0U;
		if (fullPanelPipeline) {
			// B is resident in L0B; its former L1 space becomes the first A slot.
			SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
			WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
			if constexpr (!DIRECT_WIDE) { CrossCoreWaitFlag<2, PIPE_MTE2>(PACK_READY_FLAG); }
			WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
			CopyPanelToA1(a1, 0U);
			SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
			for (uint32_t panel = 0U; panel < panels; ++panel) {
				const uint32_t slot = panel & 1U;
				const event_t ready = static_cast<event_t>(2U + slot);
				WaitFlag<HardEvent::MTE2_MTE1>(ready);
				WaitFlag<HardEvent::FIX_M>(EVENT_ID6);
				for (uint32_t ki = 0U; ki < k_; ki += innerK, ++op) {
					const uint32_t operand = op & 1U;
					const event_t consumed = static_cast<event_t>(4U + operand);
					WaitFlag<HardEvent::M_MTE1>(consumed);
					auto al = a2[operand * PANEL_M * innerK];
					LoadData2dTransposeParams lp{};
					lp.repeatTimes = PANEL_M / 32U;
					lp.srcStride = k_ / 32U;
					lp.dstGap = 1;
					lp.dstFracGap = 0;
					LoadDataWithTranspose(al,
						a1[slot * a1SlotBytes + ki * 32U], lp);
					SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
					WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
					MmadParams mp{};
					mp.m = PANEL_M; mp.n = n_; mp.k = innerK;
					mp.cmatrixInitVal = ki == 0U;
					Mmad(c, al, b2[ki * 32U], mp);
					SetFlag<HardEvent::M_MTE1>(consumed);
					if (ki == 0U && panel + 1U < panels) {
						const uint32_t next = slot ^ 1U;
						const event_t nextReady = static_cast<event_t>(2U + next);
						if (!DIRECT_WIDE && (panel + 1U) % perGroup == 0U) {
							CrossCoreWaitFlag<2, PIPE_MTE2>(
								PACK_READY_FLAG + (panel + 1U) / perGroup);
						}
						WaitFlag<HardEvent::MTE1_MTE2>(nextReady);
						CopyPanelToA1(a1[next * a1SlotBytes], panel + 1U);
						SetFlag<HardEvent::MTE2_MTE1>(nextReady);
					}
				}
				SetFlag<HardEvent::MTE1_MTE2>(ready);
				SetFlag<HardEvent::M_FIX>(EVENT_ID0);
				WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
				FixpipeParamsV220 fp{};
				fp.nSize = n_; fp.mSize = PANEL_M; fp.srcStride = PANEL_M;
				fp.dstStride = n_; fp.ndNum = 1; fp.quantPre = QuantMode_t::NoQuant;
				Fixpipe(mmOutGm_[(static_cast<uint64_t>(blockIdx_) * singleCoreM_ +
					PhysicalPanel(panel) * PANEL_M) * n_], c, fp);
				SetFlag<HardEvent::FIX_M>(EVENT_ID6);
				if ((panel + 1U) % perGroup == 0U) {
					CrossCoreSetFlag<2, PIPE_FIX>(C_READY_FLAG - PhysicalPanel(panel) / perGroup);
				}
			}
			WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
			WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
			WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
			WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
			WaitFlag<HardEvent::FIX_M>(EVENT_ID6);
			PipeBarrier<PIPE_ALL>();
			return;
		}
		const uint32_t chunks = CeilDiv(k_, sliceK);
		if (useStagedPack_) {
			CrossCoreWaitFlag<2, PIPE_MTE2>(0U);
			WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
			CopyNarrowSlice(a1, 0U, 0U);
			SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
		}
		for (uint32_t panel = 0; panel < panels; ++panel) {
			if (!DIRECT_WIDE && !useStagedPack_ && panel % perGroup == 0U) {
				CrossCoreWaitFlag<2, PIPE_MTE2>(PACK_READY_FLAG + panel / perGroup);
			}
			WaitFlag<HardEvent::FIX_M>(EVENT_ID6);
			if (!useStagedPack_) {
				WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
				CopyNarrowSlice(a1, panel, 0U);
				SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
			}
			for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
				const uint32_t stage = panel * chunks + chunk;
				const uint32_t slot = (useStagedPack_ ? stage : chunk) & 1U;
				const event_t ready = static_cast<event_t>(2U + slot);
				const uint32_t ck = Min(sliceK, k_ - chunk * sliceK);
				if (!useStagedPack_ && chunk + 1U < chunks) {
					const uint32_t next = slot ^ 1U;
					const event_t nextReady = static_cast<event_t>(2U + next);
					WaitFlag<HardEvent::MTE1_MTE2>(nextReady);
					CopyNarrowSlice(a1[next * PANEL_M * sliceK], panel, chunk + 1U);
					SetFlag<HardEvent::MTE2_MTE1>(nextReady);
				}
				WaitFlag<HardEvent::MTE2_MTE1>(ready);
				for (uint32_t ki = 0; ki < ck; ki += innerK, ++op) {
					const uint32_t operand = op & 1U;
					const event_t consumed = static_cast<event_t>(4U + operand);
					WaitFlag<HardEvent::M_MTE1>(consumed);
					auto al = a2[operand * PANEL_M * innerK];
					LoadData2dTransposeParams lp{};
					// Each repeat transposes 32x32 bytes. Source panels are ck
					// bytes wide; destination pairs of 512-byte fractals are contiguous.
					lp.repeatTimes = PANEL_M / 32U;
					lp.srcStride = ck / 32U;
					lp.dstGap = 1;
					lp.dstFracGap = 0;
					LoadDataWithTranspose(al,
						a1[slot * PANEL_M * sliceK + ki * 32U], lp);
					SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
					WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
					MmadParams mp{};
					mp.m = PANEL_M; mp.n = n_; mp.k = innerK;
					mp.cmatrixInitVal = chunk == 0U && ki == 0U;
					Mmad(c, al, b2[(chunk * sliceK + ki) * 32U], mp);
					SetFlag<HardEvent::M_MTE1>(consumed);
					if (useStagedPack_ && ki == 0U && stage + 1U < panels * chunks) {
						// Consume this stage before waiting for a future producer.
						const uint32_t next = slot ^ 1U;
						const event_t nextReady = static_cast<event_t>(2U + next);
						WaitFlag<HardEvent::MTE1_MTE2>(nextReady);
						CrossCoreWaitFlag<2, PIPE_MTE2>(static_cast<uint16_t>(stage + 1U));
						const uint32_t nextPanel = chunk + 1U < chunks ? panel : panel + 1U;
						const uint32_t nextChunk = chunk + 1U < chunks ? chunk + 1U : 0U;
						CopyNarrowSlice(a1[next * PANEL_M * sliceK], nextPanel, nextChunk);
						SetFlag<HardEvent::MTE2_MTE1>(nextReady);
					}
				}
				SetFlag<HardEvent::MTE1_MTE2>(ready);
			}
			SetFlag<HardEvent::M_FIX>(EVENT_ID0);
			WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
			FixpipeParamsV220 fp{};
			fp.nSize = n_; fp.mSize = PANEL_M; fp.srcStride = PANEL_M;
			fp.dstStride = n_; fp.ndNum = 1; fp.quantPre = QuantMode_t::NoQuant;
			Fixpipe(mmOutGm_[(static_cast<uint64_t>(blockIdx_) * singleCoreM_ +
				PhysicalPanel(panel) * PANEL_M) * n_], c, fp);
			SetFlag<HardEvent::FIX_M>(EVENT_ID6);
			if ((panel + 1U) % perGroup == 0U) {
				CrossCoreSetFlag<2, PIPE_FIX>(C_READY_FLAG - PhysicalPanel(panel) / perGroup);
			}
		}
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
		WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
		WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
		WaitFlag<HardEvent::FIX_M>(EVENT_ID6);
		PipeBarrier<PIPE_ALL>();
	}

	__aicore__ inline void ScaleAndStoreGroup(uint32_t groupIdx)
	{
		const uint32_t groupRows = singleCoreM_ / GetGroupCount();
		const uint32_t taskRatio = static_cast<uint32_t>(GetTaskRation());
		const uint32_t subBlockIdx = static_cast<uint32_t>(GetSubBlockIdx());
		const uint32_t rowsPerAiv = groupRows / taskRatio;
		const uint32_t groupMOffset = groupIdx * groupRows;
		const uint32_t aivMOffset = groupMOffset + subBlockIdx * rowsPerAiv;
		const uint32_t postCapacity = POST_TILE_ELEMS / n_;
		PrefetchPostRows(aivMOffset, Min(postCapacity, rowsPerAiv), postSlot_);
		for (uint32_t rowOffset = 0U; rowOffset < rowsPerAiv; rowOffset += postCapacity) {
			const uint32_t curM = Min(postCapacity, rowsPerAiv - rowOffset);
			const uint32_t nextSlot = postSlot_ ^ 1U;
			if (rowOffset + curM < rowsPerAiv) {
				PrefetchPostRows(aivMOffset + rowOffset + curM,
					Min(postCapacity, rowsPerAiv - rowOffset - curM), nextSlot);
			}
			ScaleAndStoreRows(aivMOffset + rowOffset, curM, postSlot_);
			postSlot_ = nextSlot;
		}
	}

	__aicore__ inline void PrefetchPostRows(
		uint32_t localMOffset, uint32_t curM, uint32_t slot)
	{
		const event_t event = static_cast<event_t>(POST_EVENT_BASE + slot);
		// C, token broadcast and BF16 output share a slot until its GM store completes.
		WaitFlag<HardEvent::MTE3_MTE2>(event);
		const uint64_t inputOffset = static_cast<uint64_t>(blockIdx_) * outputBlockElems_ +
			static_cast<uint64_t>(localMOffset) * n_;
		DataCopyParams inputCopyParams{
			1U, static_cast<uint16_t>(curM * n_ / FP32_BLOCK_ELEMS), 0U, 0U};
		DataCopy(postSrcBuf_.Get<int32_t>()[slot * POST_TILE_ELEMS],
			mmOutGm_[inputOffset], inputCopyParams);
		DataCopyParams tokenCopyParams{
			1U, static_cast<uint16_t>(curM / FP32_BLOCK_ELEMS), 0U, 0U};
		DataCopy(postScaleBuf_.Get<float>()[slot * MAX_POST_ROWS],
			pertokenScaleGm_[blockIdx_ * singleCoreM_ + localMOffset], tokenCopyParams);
		SetFlag<HardEvent::MTE2_V>(event);
	}

	__aicore__ inline void ScaleAndStoreRows(
		uint32_t localMOffset, uint32_t curM, uint32_t slot)
	{
		const uint32_t globalMOffset = blockIdx_ * singleCoreM_ + localMOffset;
		const uint32_t tileElems = curM * n_;
		if (scaleLen_ != 1U && !channelScaleCached_) {
			DataCopyParams channelCopyParams{
				1U, static_cast<uint16_t>(n_ / FP32_BLOCK_ELEMS), 0U, 0U};
			DataCopy(channelScaleBuf_.Get<float>(), scaleGm_, channelCopyParams);
			SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
			WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
			channelScaleCached_ = true;
		}
		const event_t event = static_cast<event_t>(POST_EVENT_BASE + slot);
		WaitFlag<HardEvent::MTE2_V>(event);
		LocalTensor<float> scaleLocal = postScaleBuf_.Get<float>()[slot * MAX_POST_ROWS];
		LocalTensor<int32_t> srcLocal = postSrcBuf_.Get<int32_t>()[slot * POST_TILE_ELEMS];

		LocalTensor<float> fp32Local = vecFp32Tmp_.Get<float>();
		Cast(fp32Local, srcLocal, RoundMode::CAST_RINT, tileElems);
		PipeBarrier<PIPE_V>();
		if (scaleLen_ == 1U) {
			Muls(fp32Local, fp32Local, scaleGm_.GetValue(0), tileElems);
		} else {
			BinaryRepeatParams rowBroadcastParams;
			const uint16_t rowBlocks = static_cast<uint16_t>(n_ / FP32_BLOCK_ELEMS);
			rowBroadcastParams.dstBlkStride = 1;
			rowBroadcastParams.src0BlkStride = 1;
			rowBroadcastParams.src1BlkStride = 1;
			rowBroadcastParams.dstRepStride = rowBlocks;
			rowBroadcastParams.src0RepStride = rowBlocks;
			rowBroadcastParams.src1RepStride = 0;
			for (uint32_t rowOffset = 0U; rowOffset < curM; rowOffset += VECTOR_ROW_CHUNK) {
				const uint32_t rows = Min(VECTOR_ROW_CHUNK, curM - rowOffset);
				Mul(fp32Local[rowOffset * n_], fp32Local[rowOffset * n_], channelScaleBuf_.Get<float>(),
					n_, static_cast<uint8_t>(rows), rowBroadcastParams);
			}
		}
		PipeBarrier<PIPE_V>();

		LocalTensor<float> tokenBroadcast = srcLocal.ReinterpretCast<float>();
		Brcb(tokenBroadcast, scaleLocal,
			static_cast<uint8_t>(curM / FP32_BLOCK_ELEMS), {1, FP32_BLOCK_ELEMS});
		PipeBarrier<PIPE_V>();
		BinaryRepeatParams tokenBroadcastParams;
		const uint16_t rowBlocks = static_cast<uint16_t>(n_ / FP32_BLOCK_ELEMS);
		tokenBroadcastParams.dstBlkStride = 1;
		tokenBroadcastParams.src0BlkStride = 1;
		tokenBroadcastParams.src1BlkStride = 0;
		tokenBroadcastParams.dstRepStride = rowBlocks;
		tokenBroadcastParams.src0RepStride = rowBlocks;
		tokenBroadcastParams.src1RepStride = 1;
		for (uint32_t rowOffset = 0U; rowOffset < curM; rowOffset += VECTOR_ROW_CHUNK) {
			const uint32_t rows = Min(VECTOR_ROW_CHUNK, curM - rowOffset);
			Mul(fp32Local[rowOffset * n_], fp32Local[rowOffset * n_],
				tokenBroadcast[rowOffset * FP32_BLOCK_ELEMS], n_,
				static_cast<uint8_t>(rows), tokenBroadcastParams);
		}
		PipeBarrier<PIPE_V>();

		LocalTensor<bfloat16_t> outLocal = srcLocal.ReinterpretCast<bfloat16_t>();
		Cast(outLocal, fp32Local, RoundMode::CAST_RINT, tileElems);
		SetFlag<HardEvent::V_MTE3>(event);
		WaitFlag<HardEvent::V_MTE3>(event);
		DataCopyParams outputCopyParams{
			1U, static_cast<uint16_t>(tileElems / BF16_BLOCK_ELEMS), 0U, 0U};
		DataCopy(outGm_[static_cast<uint64_t>(globalMOffset) * n_],
			outLocal, outputCopyParams);
		SetFlag<HardEvent::MTE3_MTE2>(event);
	}

	__aicore__ inline void CopyWideInput(LocalTensor<int8_t> dst,
		uint32_t panel, uint32_t firstK, uint32_t rows)
	{
		// ND2NZ strides count elements. Bitwise half views retain the same
		// 32-byte C0 groups while expressing twice the physical byte pitch.
		GlobalTensor<half> source;
		source.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(
			const_cast<__gm__ int8_t*>(x1Gm_.GetPhyAddr())),
			static_cast<uint64_t>(m_) * k_ / 2U);
		Nd2NzParams p{};
		p.ndNum = 1U; p.nValue = rows; p.dValue = PANEL_M / 2U;
		p.srcDValue = m_ / 2U; p.dstNzC0Stride = rows; p.dstNzNStride = 1U;
		const uint64_t offset = static_cast<uint64_t>(firstK) * m_ +
			blockIdx_ * singleCoreM_ + PhysicalPanel(panel) * PANEL_M;
		DataCopy(dst.template ReinterpretCast<half>(), source[offset / 2U], p);
	}

	__aicore__ inline void CopyPanelToA1(
		const LocalTensor<int8_t>& a1Local, uint32_t panelIdx)
	{
		if constexpr (DIRECT_WIDE) {
			CopyWideInput(a1Local, panelIdx, 0U, k_);
			return;
		}
		Nd2NzParams copyParams;
		copyParams.ndNum = 1;
		copyParams.nValue = static_cast<uint16_t>(k_);
		copyParams.dValue = static_cast<uint16_t>(PANEL_M);
		copyParams.srcNdMatrixStride = 0;
		copyParams.srcDValue = static_cast<uint16_t>(PANEL_M);
		copyParams.dstNzC0Stride = static_cast<uint16_t>(k_);
		copyParams.dstNzNStride = 1;
		copyParams.dstNzMatrixStride = 0;
		const uint64_t packedOffset =
			static_cast<uint64_t>(blockIdx_) * singleCoreM_ * k_ +
			static_cast<uint64_t>(panelIdx) * PANEL_M * k_;
		DataCopy(a1Local, packedAGm_[packedOffset], copyParams);
	}

	__aicore__ inline void CopyBToB1(const LocalTensor<int8_t>& b1Local)
	{
		Nd2NzParams copyParams;
		copyParams.ndNum = 1;
		copyParams.nValue = static_cast<uint16_t>(k_);
		copyParams.dValue = static_cast<uint16_t>(n_);
		copyParams.srcNdMatrixStride = 0;
		copyParams.srcDValue = static_cast<uint16_t>(n_);
		copyParams.dstNzC0Stride = static_cast<uint16_t>(k_);
		copyParams.dstNzNStride = 1;
		copyParams.dstNzMatrixStride = 0;
		DataCopy(b1Local, x2Gm_, copyParams);
	}

	__aicore__ inline void LoadAToA2(
		const LocalTensor<int8_t>& a1Local,
		const LocalTensor<int8_t>& a2Local,
		uint32_t panelMOffset,
		uint32_t curM)
	{
		const uint32_t kFractals = k_ / FRACTAL_K;
		const uint32_t groupElems = kFractals * FRACTAL_ELEMS;
		LoadData2dTransposeParams loadParams;
		loadParams.startIndex = 0;
		loadParams.repeatTimes = static_cast<uint8_t>(kFractals);
		loadParams.srcStride = 1;
		loadParams.dstGap = 0;
		loadParams.dstFracGap = static_cast<uint8_t>(kFractals - 1U);
		for (uint32_t group = 0U; group < curM / FRACTAL_M; ++group) {
			const uint32_t srcGroup = panelMOffset / FRACTAL_M + group;
			LoadDataWithTranspose(a2Local[group * groupElems],
				a1Local[srcGroup * groupElems], loadParams);
		}
	}

	__aicore__ inline void LoadBToB2(
		const LocalTensor<int8_t>& b1Local,
		const LocalTensor<int8_t>& b2Local,
		uint32_t curN)
	{
		const uint32_t kFractals = k_ / FRACTAL_K;
		const uint32_t nFractals = CeilDiv(curN, FRACTAL_K);
		const uint32_t groupElems = nFractals * FRACTAL_ELEMS;
		LoadData2dTransposeParams loadParams;
		loadParams.startIndex = 0;
		loadParams.repeatTimes = static_cast<uint8_t>(nFractals);
		loadParams.srcStride = static_cast<uint16_t>(kFractals);
		loadParams.dstGap = 1;
		loadParams.dstFracGap = 0;
		for (uint32_t group = 0U; group < kFractals; ++group) {
			LoadDataWithTranspose(b2Local[group * groupElems],
				b1Local[group * FRACTAL_ELEMS], loadParams);
		}
	}

	__aicore__ inline uint32_t CeilDiv(uint32_t value, uint32_t factor) const
	{
		return (value + factor - 1U) / factor;
	}

	__aicore__ inline uint32_t Min(uint32_t lhs, uint32_t rhs) const
	{
		return lhs < rhs ? lhs : rhs;
	}

	__aicore__ inline uint64_t AlignUp64(uint64_t value, uint64_t align) const
	{
		return (value + align - 1U) / align * align;
	}

	static constexpr uint32_t DATA_COPY_BLOCK_BYTES = 32U;
	static constexpr uint32_t WORKSPACE_ALIGN = 512U;
	static constexpr uint32_t PACK_BUFFER_BYTES = 64U * 1024U;
	static constexpr uint32_t PANEL_M = 1024U;
	static constexpr uint32_t PACK_READY_FLAG = 4U;
	static constexpr uint32_t C_READY_FLAG = 12U;
	static constexpr uint32_t PACK_STAGE_K = 128U;
	static constexpr uint32_t PACK_STAGE_FLAGS = 8U;
	static constexpr uint32_t B_READY_EVENT = 2U;
	static constexpr uint32_t MTE1_REUSE_EVENT = 6U;
	static constexpr uint32_t FRACTAL_M = 32U;
	static constexpr uint32_t FRACTAL_K = 32U;
	static constexpr uint32_t FRACTAL_ELEMS = 1024U;
	static constexpr uint32_t SMALL_MN_FRACTALS = 10U;
	static constexpr uint32_t A1_SLOT_BYTES = 240U * 1024U;
	static constexpr uint32_t B1_BYTES = 16U * 1024U;
	static constexpr uint32_t L0A_BYTES = 64U * 1024U;
	static constexpr uint32_t L0B_BYTES = 16U * 1024U;
	static constexpr uint32_t L0C_SLOT_BYTES = 32U * 1024U;
	static constexpr uint32_t L0C_SLOT_ELEMS = L0C_SLOT_BYTES / sizeof(int32_t);
	static constexpr uint32_t POST_TILE_ELEMS = 4U * 1024U;
	static constexpr uint32_t POST_SLOTS = 2U;
	static constexpr uint32_t POST_EVENT_BASE = 4U;
	static constexpr uint32_t MAX_POST_ROWS = 256U;
	static constexpr uint32_t MAX_N = 32U;
	static constexpr uint32_t VECTOR_ROW_CHUNK = 128U;
	static constexpr uint32_t FP32_BLOCK_ELEMS = 8U;
	static constexpr uint32_t BF16_BLOCK_ELEMS = 16U;

	TPipe* pipe_ = nullptr;
	TBuf<TPosition::VECCALC> packBuffer_;
	TBuf<TPosition::VECCALC> postSrcBuf_;
	TBuf<TPosition::VECCALC> postScaleBuf_;
	TBuf<TPosition::VECCALC> vecFp32Tmp_;
	TBuf<TPosition::VECCALC> channelScaleBuf_;
	GlobalTensor<int8_t> x1Gm_;
	GlobalTensor<int8_t> x2Gm_;
	GlobalTensor<int8_t> packedAGm_;
	GlobalTensor<int32_t> mmOutGm_;
	GlobalTensor<float> scaleGm_;
	GlobalTensor<float> pertokenScaleGm_;
	GlobalTensor<bfloat16_t> outGm_;
	uint32_t blockIdx_ = 0U;
	uint32_t usedCoreNum_ = 0U;
	uint32_t m_ = 0U;
	uint32_t n_ = 0U;
	uint32_t k_ = 0U;
	uint32_t scaleLen_ = 0U;
	uint32_t singleCoreM_ = 0U;
	uint32_t mBlocks_ = 0U;
	uint64_t packedAWorkspaceBytes_ = 0U;
	uint64_t outputBlockElems_ = 0U;
	bool channelScaleCached_ = false;
	uint32_t postSlot_ = 0U;
	bool useStagedPack_ = false;
};

template <bool TRANS_X1, bool TRANS_X2>
class QuantBatchMatMulV3L1ResidentLongAxis {
public:
	using AMatmulType = matmul::MatmulType<TPosition::A1, CubeFormat::NZ, int8_t, TRANS_X1>;
	using BMatmulType = matmul::MatmulType<TPosition::B1, CubeFormat::NZ, int8_t, TRANS_X2>;
	using CMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;
	using BiasMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;

	__aicore__ inline QuantBatchMatMulV3L1ResidentLongAxis() {}

	__aicore__ inline void Init(
		GM_ADDR x1,
		GM_ADDR x2,
		GM_ADDR scale,
		GM_ADDR pertokenScale,
		GM_ADDR out,
		GM_ADDR userWorkspace,
		TPipe* pipe,
		const QuantBatchMatMulV3TilingData* tilingData)
	{
		if ASCEND_IS_AIV {
			blockIdx_ = static_cast<uint32_t>(GetBlockIdx()) / static_cast<uint32_t>(GetTaskRation());
		} else {
			blockIdx_ = static_cast<uint32_t>(GetBlockIdx());
		}
		pipe_ = pipe;
		m_ = static_cast<uint32_t>(tilingData->m);
		n_ = static_cast<uint32_t>(tilingData->n);
		k_ = static_cast<uint32_t>(tilingData->k);
		scaleLen_ = static_cast<uint32_t>(tilingData->scaleLen);
		singleCoreM_ = static_cast<uint32_t>(tilingData->matmulTiling.singleCoreM);
		singleCoreN_ = static_cast<uint32_t>(tilingData->matmulTiling.singleCoreN);
		baseM_ = static_cast<uint32_t>(tilingData->matmulTiling.baseM);
		baseN_ = static_cast<uint32_t>(tilingData->matmulTiling.baseN);
		usedCoreNum_ = static_cast<uint32_t>(tilingData->matmulTiling.usedCoreNum);
		if (blockIdx_ >= usedCoreNum_ || singleCoreM_ == 0U || singleCoreN_ == 0U) {
			return;
		}

		mBlocks_ = CeilDiv(m_, singleCoreM_);
		nBlocks_ = CeilDiv(n_, singleCoreN_);
		outputBlocks_ = static_cast<uint64_t>(mBlocks_) * nBlocks_;
		outputBlockElems_ = static_cast<uint64_t>(singleCoreM_) * singleCoreN_;

		x1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1),
			static_cast<uint64_t>(tilingData->x1Dim0) * static_cast<uint64_t>(tilingData->x1Dim1));
		x2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2),
			static_cast<uint64_t>(tilingData->x2Dim0) * static_cast<uint64_t>(tilingData->x2Dim1));
		scaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale), scaleLen_);
		pertokenScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pertokenScale), m_);
		outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out), static_cast<uint64_t>(m_) * n_);
		mmOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(userWorkspace),
			outputBlocks_ * outputBlockElems_);

		mm_.SetSubBlockIdx(0);
		mm_.Init(&(tilingData->matmulTiling), pipe_);
		if ASCEND_IS_AIC {
			pipe_->InitBuffer(aL1Buf_[0], GetAL1Bytes());
			if (UseDoubleBufferedLongM()) {
				pipe_->InitBuffer(aL1Buf_[1], GetAL1Bytes());
			}
			pipe_->InitBuffer(bL1Buf_, GetBL1Bytes());
		}
		if ASCEND_IS_AIV {
			pipe_->InitBuffer(vecQueSrc_, BUFFER_NUM, POST_TILE_ELEMS * sizeof(int32_t));
			pipe_->InitBuffer(vecQueScale_, BUFFER_NUM,
				(POST_N_TILE + NARROW_POST_M_TILE) * sizeof(float));
			pipe_->InitBuffer(vecQueOut_, BUFFER_NUM, POST_TILE_ELEMS * sizeof(bfloat16_t));
			pipe_->InitBuffer(vecFp32Tmp_, POST_TILE_ELEMS * sizeof(float));
		}
	}

	__aicore__ inline void Process()
	{
		if (blockIdx_ >= usedCoreNum_ || m_ == 0U || n_ == 0U || k_ == 0U ||
			singleCoreM_ == 0U || singleCoreN_ == 0U || outputBlocks_ == 0U) {
			return;
		}

		if ASCEND_IS_AIC {
			ComputeAssignedBlocks();
		}
		if ASCEND_IS_AIV {
			for (uint64_t outputBlockIdx = blockIdx_; outputBlockIdx < outputBlocks_;
				outputBlockIdx += usedCoreNum_) {
				WaitEvent(EVENT_ID_CUBE_TO_VEC);
				ScaleAndStoreBlock(static_cast<uint32_t>(outputBlockIdx));
			}
		}
	}

private:
	__aicore__ inline void ComputeAssignedBlocks()
	{
		LocalTensor<int8_t> aL1 = aL1Buf_[0].Get<int8_t>();
		LocalTensor<int8_t> bL1 = bL1Buf_.Get<int8_t>();
		const bool longM = m_ > AXIS_API_LIMIT;
		const bool doubleBufferedLongM = UseDoubleBufferedLongM();
		if (longM) {
			CopyBToL1(bL1, 0U, n_);
		} else {
			CopyAToL1(aL1, 0U, m_);
		}
		SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
		WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));

		if (doubleBufferedLongM) {
			LocalTensor<int8_t> aL1Pair[2] = {aL1, aL1Buf_[1].Get<int8_t>()};
			ComputeLongMBlocks(aL1Pair, bL1);
			return;
		}

		bool hasPreviousLongTile = false;
		for (uint64_t outputBlockIdx = blockIdx_; outputBlockIdx < outputBlocks_;
			outputBlockIdx += usedCoreNum_) {
			const uint32_t mBlockIdx = static_cast<uint32_t>(outputBlockIdx % mBlocks_);
			const uint32_t nBlockIdx = static_cast<uint32_t>(outputBlockIdx / mBlocks_);
			const uint32_t mOffset = mBlockIdx * singleCoreM_;
			const uint32_t nOffset = nBlockIdx * singleCoreN_;
			const uint32_t curM = Min(singleCoreM_, m_ - mOffset);
			const uint32_t curN = Min(singleCoreN_, n_ - nOffset);
			if (hasPreviousLongTile) {
				WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(1));
			}
			if (longM) {
				CopyAToL1(aL1, mOffset, curM);
			} else {
				CopyBToL1(bL1, nOffset, curN);
			}
			SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
			WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));

			mm_.SetOrgShape(singleCoreM_, singleCoreN_, k_, k_, singleCoreN_);
			mm_.SetSingleShape(curM, curN, k_);
			mm_.SetTensorA(aL1, TRANS_X1);
			mm_.SetTensorB(bL1, TRANS_X2);
			mm_.SetTail(curM, curN, k_);
			mm_.IterateAll(mmOutGm_[outputBlockIdx * outputBlockElems_], 0, false);
			mm_.End();
			NotifyEvent<PIPE_FIX>(EVENT_ID_CUBE_TO_VEC);
			SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(1));
			hasPreviousLongTile = true;
		}
		if (hasPreviousLongTile) {
			WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(1));
		}
	}

	__aicore__ inline void ComputeLongMBlocks(LocalTensor<int8_t> (&aL1)[2], LocalTensor<int8_t>& bL1)
	{
		if (blockIdx_ >= outputBlocks_) {
			return;
		}

		uint64_t outputBlockIdx = blockIdx_;
		uint32_t activeBuffer = 0U;
		bool bufferInFlight[2] = {false, false};
		LoadLongMBlock(aL1[activeBuffer], outputBlockIdx);
		SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));

		while (outputBlockIdx < outputBlocks_) {
			WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
			const uint32_t mBlockIdx = static_cast<uint32_t>(outputBlockIdx % mBlocks_);
			const uint32_t nBlockIdx = static_cast<uint32_t>(outputBlockIdx / mBlocks_);
			const uint32_t mOffset = mBlockIdx * singleCoreM_;
			const uint32_t nOffset = nBlockIdx * singleCoreN_;
			const uint32_t curM = Min(singleCoreM_, m_ - mOffset);
			const uint32_t curN = Min(singleCoreN_, n_ - nOffset);

			mm_.SetOrgShape(singleCoreM_, singleCoreN_, k_, k_, singleCoreN_);
			mm_.SetSingleShape(curM, curN, k_);
			mm_.SetTensorA(aL1[activeBuffer], TRANS_X1);
			mm_.SetTensorB(bL1, TRANS_X2);
			mm_.SetTail(curM, curN, k_);
			mm_.IterateAll(mmOutGm_[outputBlockIdx * outputBlockElems_], 0, false);
			mm_.End();
			NotifyEvent<PIPE_FIX>(EVENT_ID_CUBE_TO_VEC);
			SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(activeBuffer + 1U));
			bufferInFlight[activeBuffer] = true;

			const uint64_t nextOutputBlockIdx = outputBlockIdx + usedCoreNum_;
			if (nextOutputBlockIdx >= outputBlocks_) {
				break;
			}
			const uint32_t nextBuffer = activeBuffer ^ 1U;
			if (bufferInFlight[nextBuffer]) {
				WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(nextBuffer + 1U));
				bufferInFlight[nextBuffer] = false;
			}
			LoadLongMBlock(aL1[nextBuffer], nextOutputBlockIdx);
			SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
			outputBlockIdx = nextOutputBlockIdx;
			activeBuffer = nextBuffer;
		}

		for (uint32_t bufferIdx = 0U; bufferIdx < 2U; ++bufferIdx) {
			if (bufferInFlight[bufferIdx]) {
				WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(bufferIdx + 1U));
			}
		}
	}

	__aicore__ inline void LoadLongMBlock(LocalTensor<int8_t>& aL1, uint64_t outputBlockIdx)
	{
		const uint32_t mBlockIdx = static_cast<uint32_t>(outputBlockIdx % mBlocks_);
		const uint32_t mOffset = mBlockIdx * singleCoreM_;
		const uint32_t curM = Min(singleCoreM_, m_ - mOffset);
		CopyAToL1(aL1, mOffset, curM);
	}

	__aicore__ inline bool UseDoubleBufferedLongM() const
	{
		if constexpr (!TRANS_X1 || TRANS_X2) {
			return false;
		}
		const uint64_t residentBBytes = TRANS_X2 ?
			static_cast<uint64_t>(AlignUp(n_, INT8_C0_ELEMS)) * k_ :
			static_cast<uint64_t>(AlignUp(k_, INT8_C0_ELEMS)) * n_;
		return m_ > AXIS_API_LIMIT && residentBBytes <= L1_CAPACITY_BYTES / 4U;
	}

	__aicore__ inline void CopyAToL1(LocalTensor<int8_t>& dst, uint32_t mOffset, uint32_t curM)
	{
		if constexpr (TRANS_X1) {
			if (m_ > AXIS_API_LIMIT) {
				CopyStridedRowsToNz(dst, x1Gm_[mOffset], k_, curM, m_);
				return;
			}
		}
		Nd2NzParams params;
		params.ndNum = 1;
		params.srcNdMatrixStride = 0;
		params.dstNzNStride = 1;
		params.dstNzMatrixStride = 0;
		if constexpr (TRANS_X1) {
			params.nValue = k_;
			params.dValue = curM;
			params.srcDValue = m_;
			params.dstNzC0Stride = AlignUp(k_, INT8_C0_ELEMS);
			DataCopy(dst, x1Gm_[mOffset], params);
		} else {
			params.nValue = curM;
			params.dValue = k_;
			params.srcDValue = k_;
			params.dstNzC0Stride = AlignUp(curM, CUBE_AXIS_ELEMS);
			DataCopy(dst, x1Gm_[static_cast<uint64_t>(mOffset) * k_], params);
		}
	}

	__aicore__ inline void CopyBToL1(LocalTensor<int8_t>& dst, uint32_t nOffset, uint32_t curN)
	{
		if constexpr (!TRANS_X2) {
			if (n_ > AXIS_API_LIMIT) {
				CopyStridedRowsToNz(dst, x2Gm_[nOffset], k_, curN, n_);
				return;
			}
		}
		Nd2NzParams params;
		params.ndNum = 1;
		params.srcNdMatrixStride = 0;
		params.dstNzNStride = 1;
		params.dstNzMatrixStride = 0;
		if constexpr (TRANS_X2) {
			params.nValue = curN;
			params.dValue = k_;
			params.srcDValue = k_;
			params.dstNzC0Stride = AlignUp(curN, CUBE_AXIS_ELEMS);
			DataCopy(dst, x2Gm_[static_cast<uint64_t>(nOffset) * k_], params);
		} else {
			params.nValue = k_;
			params.dValue = curN;
			params.srcDValue = n_;
			params.dstNzC0Stride = AlignUp(k_, INT8_C0_ELEMS);
			DataCopy(dst, x2Gm_[nOffset], params);
		}
	}

	__aicore__ inline void CopyStridedRowsToNz(
		LocalTensor<int8_t>& dst,
		const GlobalTensor<int8_t>& src,
		uint32_t rows,
		uint32_t columns,
		uint32_t srcRowStride)
	{
		const uint16_t srcGap = static_cast<uint16_t>(srcRowStride / INT8_C0_ELEMS - 1U);
		const uint32_t alignedRows = AlignUp(rows, INT8_C0_ELEMS);
		const DataCopyParams copyParams{
			static_cast<uint16_t>(rows),
			1U,
			srcGap,
			0U};
		for (uint32_t columnOffset = 0U; columnOffset < columns; columnOffset += INT8_C0_ELEMS) {
			DataCopy(dst[columnOffset * alignedRows], src[columnOffset], copyParams);
		}
	}

	__aicore__ inline void ScaleAndStoreBlock(uint32_t outputBlockIdx)
	{
		if (singleCoreN_ <= ALIGNED_DMA_N_LIMIT) {
			ScaleAndStoreBlockImpl<true>(outputBlockIdx);
		} else {
			ScaleAndStoreBlockImpl<false>(outputBlockIdx);
		}
	}

	template <bool USE_ALIGNED_DMA>
	__aicore__ inline void ScaleAndStoreBlockImpl(uint32_t outputBlockIdx)
	{
		const bool useNarrowMTile = singleCoreN_ % FP32_BLOCK_ELEMS == 0U &&
			singleCoreN_ <= NARROW_POST_N_LIMIT;
		const uint32_t narrowMCapacity = useNarrowMTile ? POST_TILE_ELEMS / singleCoreN_ : POST_M_TILE;
		const uint32_t postMTile = useNarrowMTile ?
			Min(NARROW_POST_M_TILE, narrowMCapacity / FP32_BLOCK_ELEMS * FP32_BLOCK_ELEMS) : POST_M_TILE;
		const uint32_t mTilesPerBlock = CeilDiv(singleCoreM_, postMTile);
		const uint32_t nTilesPerBlock = CeilDiv(singleCoreN_, POST_N_TILE);
		const uint64_t tilesPerBlock = static_cast<uint64_t>(mTilesPerBlock) * nTilesPerBlock;
		const uint32_t subBlockIdx = static_cast<uint32_t>(GetSubBlockIdx());
		const uint32_t taskRatio = static_cast<uint32_t>(GetTaskRation());
		const uint32_t nBlockIdx = outputBlockIdx / mBlocks_;
		for (uint64_t innerTileIdx = subBlockIdx; innerTileIdx < tilesPerBlock;
			innerTileIdx += taskRatio) {
			const uint32_t localMTileIdx = static_cast<uint32_t>(innerTileIdx / nTilesPerBlock);
			const uint32_t localNTileIdx = static_cast<uint32_t>(innerTileIdx % nTilesPerBlock);
			const uint32_t mBlockIdx = outputBlockIdx % mBlocks_;
			const uint32_t localMOffset = localMTileIdx * postMTile;
			const uint32_t localNOffset = localNTileIdx * POST_N_TILE;
			const uint32_t globalMOffset = mBlockIdx * singleCoreM_ + localMOffset;
			const uint32_t globalNOffset = nBlockIdx * singleCoreN_ + localNOffset;
			if (globalMOffset >= m_ || globalNOffset >= n_) {
				continue;
			}
			const uint32_t curM = Min(postMTile,
				Min(singleCoreM_ - localMOffset, m_ - globalMOffset));
			const uint32_t curN = Min(POST_N_TILE,
				Min(singleCoreN_ - localNOffset, n_ - globalNOffset));
			ScaleAndStoreTile<USE_ALIGNED_DMA>(outputBlockIdx, localMOffset, localNOffset,
				globalMOffset, globalNOffset, curM, curN, singleCoreN_);
		}
	}

	template <bool USE_ALIGNED_DMA>
	__aicore__ inline void ScaleAndStoreTile(
		uint32_t outputBlockIdx,
		uint32_t localMOffset,
		uint32_t localNOffset,
		uint32_t globalMOffset,
		uint32_t globalNOffset,
		uint32_t curM,
		uint32_t curN,
		uint32_t blockN)
	{
		const uint64_t inputOffset = static_cast<uint64_t>(outputBlockIdx) * outputBlockElems_ +
			static_cast<uint64_t>(localMOffset) * blockN + localNOffset;
		const bool useNarrowPostprocess = curM % FP32_BLOCK_ELEMS == 0U &&
			curN % FP32_BLOCK_ELEMS == 0U && curN <= NARROW_POST_N_LIMIT;
		const bool useAlignedScaleCopy = USE_ALIGNED_DMA && curN % FP32_BLOCK_ELEMS == 0U &&
			globalNOffset % FP32_BLOCK_ELEMS == 0U;
		const bool useAlignedTokenCopy = USE_ALIGNED_DMA && curM % FP32_BLOCK_ELEMS == 0U &&
			globalMOffset % FP32_BLOCK_ELEMS == 0U;
		const bool useAlignedInputCopy = USE_ALIGNED_DMA && curN % FP32_BLOCK_ELEMS == 0U &&
			blockN % FP32_BLOCK_ELEMS == 0U && inputOffset % FP32_BLOCK_ELEMS == 0U;
		const bool useAlignedOutputCopy = USE_ALIGNED_DMA && curN % BF16_BLOCK_ELEMS == 0U &&
			n_ % BF16_BLOCK_ELEMS == 0U && globalNOffset % BF16_BLOCK_ELEMS == 0U;
		const uint32_t tokenScaleOffset = curN;
		LocalTensor<float> scaleLocal;
		if (scaleLen_ != 1U || useNarrowPostprocess) {
			scaleLocal = vecQueScale_.AllocTensor<float>();
			if (scaleLen_ != 1U) {
				if (useAlignedScaleCopy) {
					DataCopyParams scaleCopyParams{
						1U, static_cast<uint16_t>(curN / FP32_BLOCK_ELEMS), 0U, 0U};
					DataCopy(scaleLocal, scaleGm_[globalNOffset], scaleCopyParams);
				} else {
					DataCopyExtParams scaleCopyParams{
						1, static_cast<uint32_t>(curN * sizeof(float)), 0, 0, 0};
					DataCopyPadExtParams<float> scalePadParams{false, 0, 0, 0.0f};
					DataCopyPad(scaleLocal, scaleGm_[globalNOffset], scaleCopyParams, scalePadParams);
				}
			}
			if (useNarrowPostprocess) {
				if (useAlignedTokenCopy) {
					DataCopyParams tokenCopyParams{
						1U, static_cast<uint16_t>(curM / FP32_BLOCK_ELEMS), 0U, 0U};
					DataCopy(scaleLocal[tokenScaleOffset], pertokenScaleGm_[globalMOffset], tokenCopyParams);
				} else {
					DataCopyExtParams tokenCopyParams{
						1, static_cast<uint32_t>(curM * sizeof(float)), 0, 0, 0};
					DataCopyPadExtParams<float> tokenPadParams{false, 0, 0, 0.0f};
					DataCopyPad(scaleLocal[tokenScaleOffset], pertokenScaleGm_[globalMOffset],
						tokenCopyParams, tokenPadParams);
				}
			}
			vecQueScale_.EnQue<float>(scaleLocal);
			scaleLocal = vecQueScale_.DeQue<float>();
		}
		const float scaleScalar = scaleLen_ == 1U ? scaleGm_.GetValue(0) : 1.0f;

		LocalTensor<int32_t> srcLocal = vecQueSrc_.AllocTensor<int32_t>();
		if (useAlignedInputCopy) {
			DataCopyParams copyInParams{
				static_cast<uint16_t>(curM),
				static_cast<uint16_t>(curN / FP32_BLOCK_ELEMS),
				static_cast<uint16_t>((blockN - curN) / FP32_BLOCK_ELEMS),
				0U};
			DataCopy(srcLocal, mmOutGm_[inputOffset], copyInParams);
		} else {
			DataCopyExtParams copyInParams{
				static_cast<uint16_t>(curM),
				static_cast<uint32_t>(curN * sizeof(int32_t)),
				static_cast<uint32_t>((blockN - curN) * sizeof(int32_t)),
				0,
				0};
			DataCopyPadExtParams<int32_t> copyInPadParams{false, 0, 0, 0};
			DataCopyPad(srcLocal, mmOutGm_[inputOffset], copyInParams, copyInPadParams);
		}
		vecQueSrc_.EnQue<int32_t>(srcLocal);
		srcLocal = vecQueSrc_.DeQue<int32_t>();

		LocalTensor<float> fp32Local = vecFp32Tmp_.Get<float>();
		LocalTensor<bfloat16_t> outLocal = vecQueOut_.AllocTensor<bfloat16_t>();
		if (useNarrowPostprocess) {
			const uint32_t tileElems = curM * curN;
			Cast(fp32Local, srcLocal, RoundMode::CAST_RINT, tileElems);
			PipeBarrier<PIPE_V>();
			if (scaleLen_ == 1U) {
				Muls(fp32Local, fp32Local, scaleScalar, tileElems);
			} else {
				BinaryRepeatParams rowBroadcastParams;
				const uint16_t rowBlocks = static_cast<uint16_t>(curN / FP32_BLOCK_ELEMS);
				rowBroadcastParams.dstBlkStride = 1;
				rowBroadcastParams.src0BlkStride = 1;
				rowBroadcastParams.src1BlkStride = 1;
				rowBroadcastParams.dstRepStride = rowBlocks;
				rowBroadcastParams.src0RepStride = rowBlocks;
				rowBroadcastParams.src1RepStride = 0;
				for (uint32_t columnOffset = 0U; columnOffset < curN; columnOffset += VECTOR_FP32_ELEMS) {
					const uint64_t mask = Min(VECTOR_FP32_ELEMS, curN - columnOffset);
					Mul(fp32Local[columnOffset], fp32Local[columnOffset], scaleLocal[columnOffset],
						mask, static_cast<uint8_t>(curM), rowBroadcastParams);
				}
			}
			PipeBarrier<PIPE_V>();
			LocalTensor<float> tokenBroadcast = srcLocal.ReinterpretCast<float>();
			LocalTensor<float> tokenScaleLocal = scaleLocal[tokenScaleOffset];
			Brcb(tokenBroadcast, tokenScaleLocal, static_cast<uint8_t>(curM / FP32_BLOCK_ELEMS),
				{1, FP32_BLOCK_ELEMS});
			PipeBarrier<PIPE_V>();
			BinaryRepeatParams columnBroadcastParams;
			const uint16_t rowBlocks = static_cast<uint16_t>(curN / FP32_BLOCK_ELEMS);
			columnBroadcastParams.dstBlkStride = rowBlocks;
			columnBroadcastParams.src0BlkStride = rowBlocks;
			columnBroadcastParams.src1BlkStride = 1;
			columnBroadcastParams.dstRepStride = 1;
			columnBroadcastParams.src0RepStride = 1;
			columnBroadcastParams.src1RepStride = 0;
			for (uint32_t rowOffset = 0U; rowOffset < curM; rowOffset += FP32_BLOCK_ELEMS) {
				const uint64_t mask = Min(FP32_BLOCK_ELEMS, curM - rowOffset) * FP32_BLOCK_ELEMS;
				Mul(fp32Local[rowOffset * curN], fp32Local[rowOffset * curN],
					tokenBroadcast[rowOffset * FP32_BLOCK_ELEMS], mask,
					static_cast<uint8_t>(rowBlocks), columnBroadcastParams);
			}
			PipeBarrier<PIPE_V>();
			Cast(outLocal, fp32Local, RoundMode::CAST_RINT, tileElems);
			PipeBarrier<PIPE_V>();
		} else {
			for (uint32_t row = 0U; row < curM; ++row) {
				const uint32_t localOffset = row * curN;
				Cast(fp32Local[localOffset], srcLocal[localOffset], RoundMode::CAST_RINT, curN);
				PipeBarrier<PIPE_V>();
				const float tokenScale = pertokenScaleGm_.GetValue(globalMOffset + row);
				if (scaleLen_ == 1U) {
					Muls(fp32Local[localOffset], fp32Local[localOffset], scaleScalar * tokenScale, curN);
				} else {
					Mul(fp32Local[localOffset], fp32Local[localOffset], scaleLocal, curN);
					PipeBarrier<PIPE_V>();
					Muls(fp32Local[localOffset], fp32Local[localOffset], tokenScale, curN);
				}
				PipeBarrier<PIPE_V>();
				Cast(outLocal[localOffset], fp32Local[localOffset], RoundMode::CAST_RINT, curN);
				PipeBarrier<PIPE_V>();
			}
		}
		vecQueOut_.EnQue<bfloat16_t>(outLocal);
		outLocal = vecQueOut_.DeQue<bfloat16_t>();
		if (useAlignedOutputCopy) {
			DataCopyParams copyOutParams{
				static_cast<uint16_t>(curM),
				static_cast<uint16_t>(curN / BF16_BLOCK_ELEMS),
				0U,
				static_cast<uint16_t>((n_ - curN) / BF16_BLOCK_ELEMS)};
			DataCopy(outGm_[static_cast<uint64_t>(globalMOffset) * n_ + globalNOffset],
				outLocal, copyOutParams);
		} else {
			DataCopyExtParams copyOutParams{
				static_cast<uint16_t>(curM),
				static_cast<uint32_t>(curN * sizeof(bfloat16_t)),
				0,
				static_cast<uint32_t>((n_ - curN) * sizeof(bfloat16_t)),
				0};
			DataCopyPad(outGm_[static_cast<uint64_t>(globalMOffset) * n_ + globalNOffset],
				outLocal, copyOutParams);
		}
		vecQueOut_.FreeTensor<bfloat16_t>(outLocal);
		vecQueSrc_.FreeTensor<int32_t>(srcLocal);
		if (scaleLen_ != 1U || useNarrowPostprocess) {
			vecQueScale_.FreeTensor<float>(scaleLocal);
		}
	}

	__aicore__ inline uint32_t GetAL1Bytes() const
	{
		const uint32_t rows = TRANS_X1 ? k_ : singleCoreM_;
		const uint32_t columns = TRANS_X1 ? singleCoreM_ : k_;
		return AlignUp(rows, TRANS_X1 ? INT8_C0_ELEMS : CUBE_AXIS_ELEMS) * columns;
	}

	__aicore__ inline uint32_t GetBL1Bytes() const
	{
		const uint32_t rows = TRANS_X2 ? singleCoreN_ : k_;
		const uint32_t columns = TRANS_X2 ? k_ : singleCoreN_;
		return AlignUp(rows, TRANS_X2 ? CUBE_AXIS_ELEMS : INT8_C0_ELEMS) * columns;
	}

	__aicore__ inline uint32_t CeilDiv(uint32_t value, uint32_t factor) const
	{
		return (value + factor - 1U) / factor;
	}

	__aicore__ inline uint32_t Min(uint32_t lhs, uint32_t rhs) const
	{
		return lhs < rhs ? lhs : rhs;
	}

	__aicore__ inline uint32_t AlignUp(uint32_t value, uint32_t align) const
	{
		return (value + align - 1U) / align * align;
	}

	static constexpr uint32_t BUFFER_NUM = 1;
	static constexpr uint32_t AXIS_API_LIMIT = 65535;
	static constexpr uint32_t INT8_C0_ELEMS = 32;
	static constexpr uint32_t CUBE_AXIS_ELEMS = 16;
	static constexpr uint32_t FP32_BLOCK_ELEMS = 8;
	static constexpr uint32_t BF16_BLOCK_ELEMS = 16;
	static constexpr uint32_t ALIGNED_DMA_N_LIMIT = 64;
	static constexpr uint32_t VECTOR_FP32_ELEMS = 64;
	static constexpr uint32_t POST_M_TILE = 16;
	static constexpr uint32_t POST_N_TILE = 1024;
	static constexpr uint32_t NARROW_POST_M_TILE = 128;
	static constexpr uint32_t NARROW_POST_N_LIMIT = 256;
	static constexpr uint32_t POST_TILE_ELEMS = POST_M_TILE * POST_N_TILE;
	static constexpr uint32_t EVENT_ID_CUBE_TO_VEC = 10;
	static constexpr uint64_t L1_CAPACITY_BYTES = 512UL * 1024UL - 256UL;

	matmul::MatmulImpl<AMatmulType, BMatmulType, CMatmulType, BiasMatmulType, QBM_CFG_MDL_INTRINSICS> mm_;
	TPipe* pipe_ = nullptr;
	TBuf<TPosition::A1> aL1Buf_[2];
	TBuf<TPosition::B1> bL1Buf_;
	TQue<QuePosition::VECIN, 1> vecQueSrc_;
	TQue<QuePosition::VECIN, 1> vecQueScale_;
	TQue<QuePosition::VECOUT, 1> vecQueOut_;
	TBuf<TPosition::VECCALC> vecFp32Tmp_;
	GlobalTensor<int8_t> x1Gm_;
	GlobalTensor<int8_t> x2Gm_;
	GlobalTensor<int32_t> mmOutGm_;
	GlobalTensor<float> scaleGm_;
	GlobalTensor<float> pertokenScaleGm_;
	GlobalTensor<bfloat16_t> outGm_;
	uint32_t blockIdx_ = 0;
	uint32_t usedCoreNum_ = 0;
	uint32_t m_ = 0;
	uint32_t n_ = 0;
	uint32_t k_ = 0;
	uint32_t scaleLen_ = 0;
	uint32_t singleCoreM_ = 0;
	uint32_t singleCoreN_ = 0;
	uint32_t baseM_ = 0;
	uint32_t baseN_ = 0;
	uint32_t mBlocks_ = 0;
	uint32_t nBlocks_ = 0;
	uint64_t outputBlocks_ = 0;
	uint64_t outputBlockElems_ = 0;
};

class QuantBatchMatMulV3SingleColumnL1 {
public:
	using AMatmulType = matmul::MatmulType<TPosition::A1, CubeFormat::NZ, int8_t, false>;
	using BMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int8_t, false>;
	using CMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;
	using BiasMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;

	__aicore__ inline QuantBatchMatMulV3SingleColumnL1() {}

	__aicore__ inline void Init(
		GM_ADDR x1,
		GM_ADDR x2,
		GM_ADDR scale,
		GM_ADDR pertokenScale,
		GM_ADDR out,
		GM_ADDR userWorkspace,
		TPipe* pipe,
		const QuantBatchMatMulV3TilingData* tilingData)
	{
		const uint32_t rawBlockIdx = static_cast<uint32_t>(GetBlockIdx());
		if ASCEND_IS_AIV {
			blockIdx_ = rawBlockIdx / static_cast<uint32_t>(GetTaskRation());
			subBlockIdx_ = static_cast<uint32_t>(GetSubBlockIdx());
		} else {
			blockIdx_ = rawBlockIdx;
		}
		pipe_ = pipe;
		m_ = static_cast<uint32_t>(tilingData->m);
		k_ = static_cast<uint32_t>(tilingData->k);
		singleCoreM_ = static_cast<uint32_t>(tilingData->matmulTiling.singleCoreM);
		baseM_ = static_cast<uint32_t>(tilingData->matmulTiling.baseM);
		baseN_ = static_cast<uint32_t>(tilingData->matmulTiling.baseN);
		usedCoreNum_ = static_cast<uint32_t>(tilingData->matmulTiling.usedCoreNum);
		if (blockIdx_ >= usedCoreNum_ || singleCoreM_ == 0U || baseM_ == 0U || baseN_ == 0U) {
			return;
		}
		outputTileElems_ = static_cast<uint64_t>(baseM_) * baseN_;

		x1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1), static_cast<uint64_t>(m_) * k_);
		x2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2), k_);
		scaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale), 1U);
		pertokenScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pertokenScale), m_);
		outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out), m_);
		mmOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(userWorkspace),
			static_cast<uint64_t>(usedCoreNum_) * outputTileElems_ + FP32_BLOCK_ELEMS);

		if ASCEND_IS_AIC {
			pipe_->InitBuffer(aL1Buf_,
				AlignUp(singleCoreM_, CUBE_AXIS_ELEMS) * L1_K_TILE * sizeof(int8_t));
			mm_.SetSubBlockIdx(0);
			mm_.Init(&(tilingData->matmulTiling), pipe_);
		}
		if ASCEND_IS_AIV {
			const uint32_t rowsPerVectorCore = CeilDiv(singleCoreM_, VECTOR_CORE_RATIO);
			const uint32_t fp32Rows = AlignUp(rowsPerVectorCore, FP32_BLOCK_ELEMS);
			pipe_->InitBuffer(vecQueSrc_, BUFFER_NUM,
				rowsPerVectorCore * FP32_BLOCK_ELEMS * sizeof(int32_t));
			pipe_->InitBuffer(vecQueScale_, BUFFER_NUM, fp32Rows * sizeof(float));
			pipe_->InitBuffer(vecQueOut_, BUFFER_NUM,
				rowsPerVectorCore * BF16_BLOCK_ELEMS * sizeof(bfloat16_t));
			pipe_->InitBuffer(vecFp32Tmp_, rowsPerVectorCore * FP32_BLOCK_ELEMS * sizeof(float));
		}
	}

	__aicore__ inline void Process()
	{
		if (blockIdx_ >= usedCoreNum_ || singleCoreM_ == 0U || m_ == 0U || k_ == 0U) {
			return;
		}
		const uint32_t mOffset = blockIdx_ * singleCoreM_;
		if (mOffset >= m_) {
			return;
		}
		const uint32_t curM = Min(singleCoreM_, m_ - mOffset);
		if ASCEND_IS_AIC {
			Compute(mOffset, curM);
			NotifyEvent<PIPE_FIX>(EVENT_ID_CUBE_TO_VEC);
		}
		if ASCEND_IS_AIV {
			WaitEvent(EVENT_ID_CUBE_TO_VEC);
			ScaleAndStore(mOffset, curM);
		}
	}

private:
	__aicore__ inline void Compute(uint32_t mOffset, uint32_t curM)
	{
		LocalTensor<int8_t> aL1 = aL1Buf_.Get<int8_t>();
		bool accumulate = false;
		for (uint32_t kOffset = 0U; kOffset < k_; kOffset += L1_K_TILE) {
			const uint32_t curK = Min(L1_K_TILE, k_ - kOffset);
			CopyAToL1(aL1, mOffset, kOffset, curM, curK);
			SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
			WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));

			mm_.SetOrgShape(curM, 1U, curK, curK, 1U);
			mm_.SetSingleShape(curM, 1U, curK);
			mm_.SetTensorA(aL1, false);
			mm_.SetTensorB(x2Gm_[kOffset], false);
			mm_.SetTail(curM, 1U, curK);
			mm_.Iterate(accumulate);
			accumulate = true;

			SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(1));
			WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(1));
		}
		mm_.GetTensorC(mmOutGm_[static_cast<uint64_t>(blockIdx_) * outputTileElems_], 0, true);
		mm_.End();
	}

	__aicore__ inline void CopyAToL1(
		LocalTensor<int8_t>& dst,
		uint32_t mOffset,
		uint32_t kOffset,
		uint32_t curM,
		uint32_t curK)
	{
		const uint32_t alignedM = AlignUp(curM, CUBE_AXIS_ELEMS);
		const DataCopyParams copyParams{
			static_cast<uint16_t>(curM),
			1U,
			static_cast<uint16_t>(k_ / INT8_C0_ELEMS - 1U),
			0U};
		const GlobalTensor<int8_t> src =
			x1Gm_[static_cast<uint64_t>(mOffset) * k_ + kOffset];
		for (uint32_t columnOffset = 0U; columnOffset < curK; columnOffset += INT8_C0_ELEMS) {
			DataCopy(dst[columnOffset * alignedM], src[columnOffset], copyParams);
		}
	}

	__aicore__ inline void ScaleAndStore(uint32_t mOffset, uint32_t curM)
	{
		const uint32_t rowsPerVectorCore = CeilDiv(curM, VECTOR_CORE_RATIO);
		const uint32_t localRowOffset = subBlockIdx_ * rowsPerVectorCore;
		if (localRowOffset >= curM) {
			return;
		}
		const uint32_t rows = Min(rowsPerVectorCore, curM - localRowOffset);
		const uint32_t alignedRows = AlignUp(rows, FP32_BLOCK_ELEMS);
		const uint32_t globalRowOffset = mOffset + localRowOffset;
		const uint64_t tileOutputOffset = static_cast<uint64_t>(blockIdx_) * outputTileElems_ +
			static_cast<uint64_t>(localRowOffset);

		LocalTensor<int32_t> srcLocal = vecQueSrc_.AllocTensor<int32_t>();
		DataCopyExtParams srcCopyParams{
			static_cast<uint16_t>(rows), static_cast<uint32_t>(sizeof(int32_t)),
			0U, 0U, 0U};
		DataCopyPadExtParams<int32_t> srcPadParams{
			true, 0U, static_cast<uint8_t>(FP32_BLOCK_ELEMS - 1U), 0};
		DataCopyPad(srcLocal, mmOutGm_[tileOutputOffset], srcCopyParams, srcPadParams);
		vecQueSrc_.EnQue<int32_t>(srcLocal);

		LocalTensor<float> tokenScaleLocal = vecQueScale_.AllocTensor<float>();
		DataCopyExtParams scaleCopyParams{
			1U, static_cast<uint32_t>(rows * sizeof(float)), 0U, 0U, 0U};
		DataCopyPadExtParams<float> scalePadParams{
			alignedRows != rows, 0U, static_cast<uint8_t>(alignedRows - rows), 0.0f};
		DataCopyPad(tokenScaleLocal, pertokenScaleGm_[globalRowOffset], scaleCopyParams, scalePadParams);
		vecQueScale_.EnQue<float>(tokenScaleLocal);

		srcLocal = vecQueSrc_.DeQue<int32_t>();
		tokenScaleLocal = vecQueScale_.DeQue<float>();
		LocalTensor<float> fp32Local = vecFp32Tmp_.Get<float>();
		LocalTensor<bfloat16_t> outLocal = vecQueOut_.AllocTensor<bfloat16_t>();
		const float scaleScalar = scaleGm_.GetValue(0U);
		for (uint32_t row = 0U; row < rows; ++row) {
			const uint32_t fp32Offset = row * FP32_BLOCK_ELEMS;
			const uint32_t bf16Offset = row * BF16_BLOCK_ELEMS;
			Cast(fp32Local[fp32Offset], srcLocal[fp32Offset], RoundMode::CAST_RINT, 1U);
			PipeBarrier<PIPE_V>();
			Muls(fp32Local[fp32Offset], fp32Local[fp32Offset],
				scaleScalar * tokenScaleLocal.GetValue(row), 1U);
			PipeBarrier<PIPE_V>();
			Cast(outLocal[bf16Offset], fp32Local[fp32Offset], RoundMode::CAST_RINT, 1U);
			PipeBarrier<PIPE_V>();
		}
		vecQueOut_.EnQue<bfloat16_t>(outLocal);
		outLocal = vecQueOut_.DeQue<bfloat16_t>();
		for (uint32_t row = 0U; row < rows; ++row) {
			DataCopyExtParams outCopyParams{1U, static_cast<uint32_t>(sizeof(bfloat16_t)), 0U, 0U, 0U};
			DataCopyPad(outGm_[globalRowOffset + row], outLocal[row * BF16_BLOCK_ELEMS], outCopyParams);
		}

		vecQueOut_.FreeTensor<bfloat16_t>(outLocal);
		vecQueScale_.FreeTensor<float>(tokenScaleLocal);
		vecQueSrc_.FreeTensor<int32_t>(srcLocal);
	}

	__aicore__ inline uint32_t CeilDiv(uint32_t value, uint32_t factor) const
	{
		return (value + factor - 1U) / factor;
	}

	__aicore__ inline uint32_t Min(uint32_t lhs, uint32_t rhs) const
	{
		return lhs < rhs ? lhs : rhs;
	}

	__aicore__ inline uint32_t AlignUp(uint32_t value, uint32_t align) const
	{
		return (value + align - 1U) / align * align;
	}

	static constexpr uint32_t BUFFER_NUM = 1;
	static constexpr uint32_t VECTOR_CORE_RATIO = 2;
	static constexpr uint32_t CUBE_AXIS_ELEMS = 16;
	static constexpr uint32_t INT8_C0_ELEMS = 32;
	static constexpr uint32_t FP32_BLOCK_ELEMS = 8;
	static constexpr uint32_t BF16_BLOCK_ELEMS = 16;
	static constexpr uint32_t L1_K_TILE = 4096;
	static constexpr uint32_t EVENT_ID_CUBE_TO_VEC = 11;

	matmul::MatmulImpl<AMatmulType, BMatmulType, CMatmulType, BiasMatmulType, QBM_CFG_MDL_INTRINSICS> mm_;
	TPipe* pipe_ = nullptr;
	TBuf<TPosition::A1> aL1Buf_;
	TQue<QuePosition::VECIN, 1> vecQueSrc_;
	TQue<QuePosition::VECIN, 1> vecQueScale_;
	TQue<QuePosition::VECOUT, 1> vecQueOut_;
	TBuf<TPosition::VECCALC> vecFp32Tmp_;
	GlobalTensor<int8_t> x1Gm_;
	GlobalTensor<int8_t> x2Gm_;
	GlobalTensor<int32_t> mmOutGm_;
	GlobalTensor<float> scaleGm_;
	GlobalTensor<float> pertokenScaleGm_;
	GlobalTensor<bfloat16_t> outGm_;
	uint32_t blockIdx_ = 0;
	uint32_t subBlockIdx_ = 0;
	uint32_t usedCoreNum_ = 0;
	uint32_t m_ = 0;
	uint32_t k_ = 0;
	uint32_t singleCoreM_ = 0;
	uint32_t baseM_ = 0;
	uint32_t baseN_ = 0;
	uint64_t outputTileElems_ = 0;
};

} // namespace NsQuantBatchMatMulV3
#endif // QUANTBATCHMATMULV3_H
