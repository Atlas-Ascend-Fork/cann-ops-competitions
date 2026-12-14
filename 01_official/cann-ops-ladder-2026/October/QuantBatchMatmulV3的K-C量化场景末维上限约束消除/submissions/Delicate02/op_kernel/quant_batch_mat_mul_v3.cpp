/*!
 * \file quant_batch_mat_mul_v3.cpp
 * \brief QuantBatchMatMulV3 算子 kernel 入口
 */

#include "quant_batch_mat_mul_v3.h"
#include "quant_batch_mat_mul_v3_gemv_diag.h"
#include "quant_batch_mat_mul_v3_transposed_out.h"
#include "quant_batch_mat_mul_v3_short_c_tiles.h"
#include "quant_batch_mat_mul_v3_direct_long_m.h"
#include "quant_batch_mat_mul_v3_direct_long_n.h"
#include "quant_batch_mat_mul_v3_direct_small.h"
#include "quant_batch_mat_mul_v3_row_matrix.h"
#include "quant_batch_mat_mul_v3_tf_cube_entry.h"
#include "quant_batch_mat_mul_v3_raw_split_k.h"

enum class QuantBatchMatMulV3TilingKey : uint32_t
{
	TILING_KEY_QUANTBATCHMATMULV3_MODE_0 = 0,
	TILING_KEY_QUANTBATCHMATMULV3_MODE_1 = 1,
	TILING_KEY_QUANTBATCHMATMULV3_MODE_2 = 2,
	TILING_KEY_QUANTBATCHMATMULV3_MODE_3 = 3,
	TILING_KEY_QUANTBATCHMATMULV3_MODE_4 = 4,
	TILING_KEY_QUANTBATCHMATMULV3_MODE_5 = 5,
	TILING_KEY_QUANTBATCHMATMULV3_MODE_6 = 6,
	TILING_KEY_QUANTBATCHMATMULV3_MODE_7 = 7,
	TILING_KEY_QUANTBATCHMATMULV3_MODE_8 = 8,
	TILING_KEY_QUANTBATCHMATMULV3_MODE_9 = 9,
	TILING_KEY_QUANTBATCHMATMULV3_MODE_10 = 10,
	TILING_KEY_QUANTBATCHMATMULV3_MODE_11 = 11,
	TILING_KEY_QUANTBATCHMATMULV3_MODE_12 = 12,
	TILING_KEY_QUANTBATCHMATMULV3_MODE_13 = 13,
	TILING_KEY_QUANTBATCHMATMULV3_MODE_14 = 14,
	TILING_KEY_QUANTBATCHMATMULV3_MODE_15 = 15,
	TILING_KEY_QUANTBATCHMATMULV3_MODE_16 = 16,
	TILING_KEY_QUANTBATCHMATMULV3_MODE_17 = 17,
	TILING_KEY_QUANTBATCHMATMULV3_MODE_18 = 18,
	TILING_KEY_QUANTBATCHMATMULV3_MODE_19 = 19,
	TILING_KEY_QUANTBATCHMATMULV3_MODE_20 = 20,
	TILING_KEY_QUANTBATCHMATMULV3_MODE_21 = 21,
	TILING_KEY_QUANTBATCHMATMULV3_MODE_23 = 23,
};

template <uint32_t schMode>
__global__ __aicore__ void quant_batch_mat_mul_v3(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR pertokenScale, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
	KERNEL_TASK_TYPE(QUANTBATCHMATMULV3_TPL_SCH_MODE_8, KERNEL_TYPE_MIX_AIC_1_2);
	KERNEL_TASK_TYPE(QUANTBATCHMATMULV3_TPL_SCH_MODE_9, KERNEL_TYPE_MIX_AIC_1_2);
	KERNEL_TASK_TYPE(QUANTBATCHMATMULV3_TPL_SCH_MODE_10, KERNEL_TYPE_MIX_AIC_1_2);
	KERNEL_TASK_TYPE(QUANTBATCHMATMULV3_TPL_SCH_MODE_11, KERNEL_TYPE_MIX_AIC_1_2);
	KERNEL_TASK_TYPE(QUANTBATCHMATMULV3_TPL_SCH_MODE_12, KERNEL_TYPE_MIX_AIC_1_2);
	KERNEL_TASK_TYPE(QUANTBATCHMATMULV3_TPL_SCH_MODE_13, KERNEL_TYPE_AIV_ONLY);
	KERNEL_TASK_TYPE(QUANTBATCHMATMULV3_TPL_SCH_MODE_14, KERNEL_TYPE_MIX_AIC_1_2);
	KERNEL_TASK_TYPE(QUANTBATCHMATMULV3_TPL_SCH_MODE_15, KERNEL_TYPE_MIX_AIC_1_2);
	KERNEL_TASK_TYPE(QUANTBATCHMATMULV3_TPL_SCH_MODE_16, KERNEL_TYPE_MIX_AIC_1_2);
	KERNEL_TASK_TYPE(QUANTBATCHMATMULV3_TPL_SCH_MODE_17, KERNEL_TYPE_MIX_AIC_1_1);
	KERNEL_TASK_TYPE(QUANTBATCHMATMULV3_TPL_SCH_MODE_18, KERNEL_TYPE_MIX_AIC_1_2);
	KERNEL_TASK_TYPE(QUANTBATCHMATMULV3_TPL_SCH_MODE_19, KERNEL_TYPE_MIX_AIC_1_2);
	KERNEL_TASK_TYPE(QUANTBATCHMATMULV3_TPL_SCH_MODE_20, KERNEL_TYPE_MIX_AIC_1_2);
	KERNEL_TASK_TYPE(QUANTBATCHMATMULV3_TPL_SCH_MODE_21, KERNEL_TYPE_MIX_AIC_1_2);
	// Task metadata uses the encoded list index. With value22 omitted,
	// template schMode23 has encoded key22.
	KERNEL_TASK_TYPE(22, KERNEL_TYPE_MIX_AIC_1_2);
	// Encoded indices of template values25,26,28 in the explicit list.
	KERNEL_TASK_TYPE(23, KERNEL_TYPE_MIX_AIC_1_2);
	KERNEL_TASK_TYPE(24, KERNEL_TYPE_MIX_AIC_1_2);
	KERNEL_TASK_TYPE(25, KERNEL_TYPE_MIX_AIC_1_2);
	KERNEL_TASK_TYPE(26, KERNEL_TYPE_MIX_AIC_1_1); // template value29
	KERNEL_TASK_TYPE(27, KERNEL_TYPE_MIX_AIC_1_2); // template value30
	KERNEL_TASK_TYPE(28, KERNEL_TYPE_MIX_AIC_1_2); // template value34
	KERNEL_TASK_TYPE(29, KERNEL_TYPE_MIX_AIC_1_2); // template value35
	KERNEL_TASK_TYPE(30, KERNEL_TYPE_MIX_AIC_1_2); // template value36
	KERNEL_TASK_TYPE(31, KERNEL_TYPE_MIX_AIC_1_2); // template value37
	KERNEL_TASK_TYPE(32, KERNEL_TYPE_MIX_AIC_1_1); // template value38
	KERNEL_TASK_TYPE(33, KERNEL_TYPE_MIX_AIC_1_2); // template value39
	KERNEL_TASK_TYPE(34, KERNEL_TYPE_MIX_AIC_1_1); // template value40
	KERNEL_TASK_TYPE(35, KERNEL_TYPE_MIX_AIC_1_2); // template value41
	KERNEL_TASK_TYPE(36, KERNEL_TYPE_MIX_AIC_1_2); // template value42
	KERNEL_TASK_TYPE(37, KERNEL_TYPE_MIX_AIC_1_1); // template value43
	KERNEL_TASK_TYPE(38, KERNEL_TYPE_MIX_AIC_1_1); // template value44
	KERNEL_TASK_TYPE(QUANTBATCHMATMULV3_TPL_SCH_MODE_4, KERNEL_TYPE_MIX_AIC_1_2);
	KERNEL_TASK_TYPE(39, KERNEL_TYPE_MIX_AIC_1_1); // template value45
	KERNEL_TASK_TYPE(40, KERNEL_TYPE_MIX_AIC_1_2); // template value46
	KERNEL_TASK_TYPE(41, KERNEL_TYPE_MIX_AIC_1_2); // template value47
	KERNEL_TASK_TYPE(42, KERNEL_TYPE_MIX_AIC_1_1); // template value48
	KERNEL_TASK_TYPE(43, KERNEL_TYPE_MIX_AIC_1_1); // template value49
	KERNEL_TASK_TYPE(44, KERNEL_TYPE_MIX_AIC_1_2); // template value50
	KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
	if (workspace == nullptr) {
		return;
	}
	GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
	if (userWorkspace == nullptr) {
		return;
	}
	REGISTER_TILING_DEFAULT(QuantBatchMatMulV3TilingData);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
	if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_29 ||
				  schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_30 ||
				  schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_36 ||
				  schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_37 ||
				  schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_38 ||
				  schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_40 ||
				  schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_41 ||
				  schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_42 ||
				  schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_43 ||
				  schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_44 ||
				  schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_45 ||
				  schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_46 ||
				  schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_47 ||
				  schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_48 ||
				  schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_49 ||
				  schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_50) {
		if ASCEND_IS_AIC {
			AscendC::SetAtomicNone();
			AscendC::SetMaskNorm();
			AscendC::SetLoadDataBoundary(static_cast<uint64_t>(0));
			AscendC::SetLoadDataPaddingValue(static_cast<uint64_t>(0));
		}
	}
#endif
	if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_49) {
		GET_TILING_DATA_WITH_STRUCT(QuantBatchMatMulV3TilingData, narrowTfTiling, tiling);
		if (NsQuantBatchMatMulV3::QbmRawTnSplitKEngine<4U, 512U, false, true, false, 2U>::Supports(&narrowTfTiling)) {
			if ASCEND_IS_AIC {
				NsQuantBatchMatMulV3::QbmRawTnSplitKEngine<4U, 512U, false, true, false, 2U> eng;
				eng.Run(x1, x2, userWorkspace, &narrowTfTiling);
			}
			if ASCEND_IS_AIV {
				NsQuantBatchMatMulV3::QuantBatchMatMulV3RawSplitKPost<512U, true, false, 2U> epilogue;
				epilogue.Run(scale, pertokenScale, out, userWorkspace, nullptr, &narrowTfTiling);
			}
			return;
		}
		if ASCEND_IS_AIC {
			NsQuantBatchMatMulV3::RunTfSplitKCubeEntryBounded<128U, 64U, true, 0U, false>(
				x1, x2, userWorkspace, &narrowTfTiling);
		}
		if ASCEND_IS_AIV {
			NsQuantBatchMatMulV3::QuantBatchMatMulV3RawSplitKPost<512U, true, true, 0U> epilogue;
			epilogue.Run(scale, pertokenScale, out, userWorkspace, nullptr, &narrowTfTiling);
		}
		return;
	}
	if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_48) {
		GET_TILING_DATA_WITH_STRUCT(QuantBatchMatMulV3TilingData, narrowTiling, tiling);
		if ASCEND_IS_AIC {
			NsQuantBatchMatMulV3::RunRawRowMajorCubeBounded<128U, 64U, 2U, false, 1U, true>(
				x1, x2, userWorkspace, &narrowTiling);
		}
		if ASCEND_IS_AIV {
			NsQuantBatchMatMulV3::QuantBatchMatMulV3RawSplitKPost<512U, true, false, 2U> epilogue;
			epilogue.Run(scale, pertokenScale, out, userWorkspace, nullptr, &narrowTiling);
		}
		return;
	}

	if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_45) {
		GET_TILING_DATA_WITH_STRUCT(QuantBatchMatMulV3TilingData, rawTiling, tiling);
		if ASCEND_IS_AIC {
			NsQuantBatchMatMulV3::RunRawRowMajorCube<2U, true, 4U>(x1, x2, userWorkspace, &rawTiling);
		}
		if ASCEND_IS_AIV {
			NsQuantBatchMatMulV3::QuantBatchMatMulV3RawSplitKPost<1024U, true, false, 4U> epilogue;
			epilogue.Run(scale, pertokenScale, out, userWorkspace, nullptr, &rawTiling);
		}
		return;
	}

	if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_43) {
		GET_TILING_DATA_WITH_STRUCT(QuantBatchMatMulV3TilingData, tfCubeTiling, tiling);
		if ASCEND_IS_AIC {
			NsQuantBatchMatMulV3::RunTfSplitKCubeEntry<4U>(x1, x2, userWorkspace, &tfCubeTiling);
		}
		if ASCEND_IS_AIV {
			NsQuantBatchMatMulV3::QuantBatchMatMulV3RawSplitKPost<1024U, true, false, 4U> epilogue;
			epilogue.Run(scale, pertokenScale, out, userWorkspace, nullptr, &tfCubeTiling);
		}
		return;
	}
	if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_50) {
		GET_TILING_DATA_WITH_STRUCT(QuantBatchMatMulV3TilingData, directLongMTtTiling, tiling);
		NsQuantBatchMatMulV3::QuantBatchMatMulV3DirectLongM<true, true, 4U, 3U, false, false, false> op;
		op.Run(x1, x2, scale, pertokenScale, out, userWorkspace, nullptr, &directLongMTtTiling);
		return;
	}
	if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_38) {
		GET_TILING_DATA_WITH_STRUCT(QuantBatchMatMulV3TilingData, directSmallTtTiling, tiling);
		if (NsQuantBatchMatMulV3::QbmRawTtAsymWideBEngine<true, 2U>::Supports(&directSmallTtTiling)) {
			if ASCEND_IS_AIC {
				NsQuantBatchMatMulV3::QbmRawTtAsymWideBEngine<true, 2U> eng;
				eng.RunCube(x1, x2, userWorkspace, &directSmallTtTiling);
			}
			if ASCEND_IS_AIV {
				NsQuantBatchMatMulV3::QuantBatchMatMulV3RawSplitKPost<1024U, true, false, 2U> epilogue;
				epilogue.Run(scale, pertokenScale, out, userWorkspace, nullptr, &directSmallTtTiling);
			}
			return;
		}
		NsQuantBatchMatMulV3::QuantBatchMatMulV3DirectSmall<true, true, 1024U> op;
		op.Run(x1, x2, scale, pertokenScale, out, userWorkspace, nullptr, &directSmallTtTiling);
		return;
	}
	if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_44) {
		GET_TILING_DATA_WITH_STRUCT(QuantBatchMatMulV3TilingData, ftPanelTiling, tiling);
		if ASCEND_IS_AIC {
			NsQuantBatchMatMulV3::QuantBatchMatMulV3RawFtPanel<true, 2U, true, false> engine;
			engine.Run(x1, x2, userWorkspace, &ftPanelTiling);
		}
		if ASCEND_IS_AIV {
			NsQuantBatchMatMulV3::QuantBatchMatMulV3RawSplitKPost<512U, false, false, 2U> epilogue;
			epilogue.Run(scale, pertokenScale, out, userWorkspace, nullptr, &ftPanelTiling);
		}
		return;
	}
	if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_30) {
		GET_TILING_DATA_WITH_STRUCT(QuantBatchMatMulV3TilingData, transposedOutTiling, tiling);
		NsQuantBatchMatMulV3::QuantBatchMatMulV3TransposedOut<true, false, true, true, true, true, false> op;
		op.Run(x1, x2, scale, pertokenScale, out, userWorkspace, nullptr, &transposedOutTiling);
		return;
	}
	if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_36) {
		GET_TILING_DATA_WITH_STRUCT(QuantBatchMatMulV3TilingData, directLongMTfTiling, tiling);
		NsQuantBatchMatMulV3::QuantBatchMatMulV3DirectLongM<false, false, 4U, 0U, true, false, false, 2U> op;
		op.Run(x1, x2, scale, pertokenScale, out, userWorkspace, nullptr, &directLongMTfTiling);
		return;
	}
	if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_37) {
		GET_TILING_DATA_WITH_STRUCT(QuantBatchMatMulV3TilingData, directLongNTiling, tiling);
		NsQuantBatchMatMulV3::QuantBatchMatMulV3DirectLongN<true, 2U, false, true, false, false> op;
		op.Run(x1, x2, scale, pertokenScale, out, userWorkspace, nullptr, &directLongNTiling);
		return;
	}
	if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_42) {
		GET_TILING_DATA_WITH_STRUCT(QuantBatchMatMulV3TilingData, directLongNFtTiling, tiling);
		NsQuantBatchMatMulV3::QuantBatchMatMulV3DirectLongNFt<false, 4U, false, false, false, false, true, false, 64U, true, true, false> op;
		op.Run(x1, x2, scale, pertokenScale, out, userWorkspace, nullptr, &directLongNFtTiling);
		return;
	}
	if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_41) {
		GET_TILING_DATA_WITH_STRUCT(QuantBatchMatMulV3TilingData, shortTiling, tiling);
		NsQuantBatchMatMulV3::QuantBatchMatMulV3ShortCTiles<512U, 5U, true, false, 0U, false> op;
		op.Run(x1, x2, scale, pertokenScale, out, userWorkspace, nullptr, &shortTiling);
		return;
	}
	if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_29) {
		GET_TILING_DATA_WITH_STRUCT(QuantBatchMatMulV3TilingData, gemvTiling, tiling);
		NsQuantBatchMatMulV3::QuantBatchMatMulV3GemvDiag<2U, 6U> engine;
		engine.Run(x1, x2, scale, pertokenScale, out, userWorkspace, nullptr, &gemvTiling);
		return;
	}
	if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_40) {
		GET_TILING_DATA_WITH_STRUCT(QuantBatchMatMulV3TilingData, rowTiling, tiling);
		NsQuantBatchMatMulV3::QuantBatchMatMulV3RowMatrix<512U, 3U, true, true> engine;
		engine.Run(x1, x2, scale, pertokenScale, out, userWorkspace, nullptr, &rowTiling);
		return;
	}
	if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_46) {
		GET_TILING_DATA_WITH_STRUCT(QuantBatchMatMulV3TilingData, packedTiling, tiling);
		if ASCEND_IS_AIC {
			NsQuantBatchMatMulV3::QuantBatchMatMulV3DirectLargeK<false, false, true, false,
				false, false, false, false, false, false,
				NsQuantBatchMatMulV3::QBM_CFG_MDL_INTRINSICS, true, true,
				128U, 256U, true, false, true, false, true, false, true, false, 0U,
				0U, 0U, true> op;
			op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, nullptr, &packedTiling);
			op.Process();
		}
		if ASCEND_IS_AIV {
			NsQuantBatchMatMulV3::QuantBatchMatMulV3DirectLargeK<false, false, true, false,
				false, false, false, false, false, false,
				NsQuantBatchMatMulV3::QBM_CFG_MDL_INTRINSICS, true, true,
				128U, 256U, true, false, true, false, true, false, true, false, 0U,
				0U, 0U, true> op;
			op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, nullptr, &packedTiling);
			op.Process();
			GM_ADDR partial = op.PartialWorkspace();
			const uint32_t stride = op.PartialStride();
			NsQuantBatchMatMulV3::QuantBatchMatMulV3RawSplitKPost<512U, true, false, 0U> epilogue;
			epilogue.Run(scale, pertokenScale, out, partial, nullptr, &packedTiling, stride);
		}
		return;
	}
	if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_47) {
		GET_TILING_DATA_WITH_STRUCT(QuantBatchMatMulV3TilingData, packedTiling, tiling);
		if ASCEND_IS_AIC {
			NsQuantBatchMatMulV3::QuantBatchMatMulV3DirectLargeK<false, false, true, false,
				false, false, false, false, false, false,
				NsQuantBatchMatMulV3::QBM_CFG_MDL_INTRINSICS, true, true,
				256U, 128U, true, false, false, false, true, true, true> op;
			op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, nullptr, &packedTiling);
			op.Process();
		}
		if ASCEND_IS_AIV {
			NsQuantBatchMatMulV3::QuantBatchMatMulV3DirectLargeK<false, false, true, false,
				false, false, false, false, false, false,
				NsQuantBatchMatMulV3::QBM_CFG_MDL_INTRINSICS, true, true,
				256U, 128U, true, false, false, false, true, true, true> op;
			op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, nullptr, &packedTiling);
			op.Process();
			GM_ADDR partial = op.PartialWorkspace();
			const uint32_t stride = op.PartialStride();
			NsQuantBatchMatMulV3::QuantBatchMatMulV3RawSplitKPost<512U, true, false, 0U> epilogue;
			epilogue.Run(scale, pertokenScale, out, partial, nullptr, &packedTiling, stride);
		}
		return;
	}
	AscendC::TPipe tPipe;
	GET_TILING_DATA_WITH_STRUCT(QuantBatchMatMulV3TilingData, tilingData, tiling);
	if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_43) {
		NsQuantBatchMatMulV3::QuantBatchMatMulV3DirectLargeK<true, false, false, false, true, true,
			false, false, false, false, NsQuantBatchMatMulV3::QBM_CFG_MDL_INTRINSICS,
			true, true> op;
		op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
		op.Process();
		tPipe.Destroy();
		return;
	}
	if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_39) {
		NsQuantBatchMatMulV3::QuantBatchMatMulV3DirectLargeK<false, false, true, false,
			false, false, false, false, false, false,
			NsQuantBatchMatMulV3::QBM_CFG_MDL_INTRINSICS, false, true> op;
		op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
		op.EnableRawAPrefetch();
		op.Process();
		tPipe.Destroy();
		return;
	}
	if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_35) {
		NsQuantBatchMatMulV3::QuantBatchMatMulV3ShortCTiles<> op;
		op.Run(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
		tPipe.Destroy();
		return;
	}
	if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_34) {
		NsQuantBatchMatMulV3::QuantBatchMatMulV3DirectLargeK<false, false, true, false,
			false, false, false, false, false, false,
			NsQuantBatchMatMulV3::QBM_CFG_MDL_INTRINSICS, true, true, 128, 256, true, false, true> op;
		op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
		op.Process();
		tPipe.Destroy();
		return;
	}
	if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_25) {
		NsQuantBatchMatMulV3::QuantBatchMatMulV3DirectLargeK<true, false, false, false, true, true,
			false, false, false, false, NsQuantBatchMatMulV3::QBM_CFG_MDL_INTRINSICS,
			true, true> op;
		op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
		op.Process();
		tPipe.Destroy();
		return;
	}
	if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_26) {
		NsQuantBatchMatMulV3::QuantBatchMatMulV3DirectLargeK<true, true, false, true,
			false, false, false, false, false, false,
			NsQuantBatchMatMulV3::QBM_CFG_MDL_INTRINSICS, true, true> op;
		op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
		op.Process();
		tPipe.Destroy();
		return;
	}
	if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_28) {
		NsQuantBatchMatMulV3::QuantBatchMatMulV3CompactLongAxis<false, false, false, true,
			NsQuantBatchMatMulV3::QBM_CFG_MDL_INTRINSICS, false, true, false, false,
			false, false, false, false, true> op;
		op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
		op.Process();
		tPipe.Destroy();
		return;
	}
	if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_21) {
		NsQuantBatchMatMulV3::QuantBatchMatMulV3DirectLargeK<false, false, true, false,
			false, false, false, false, false, false,
			NsQuantBatchMatMulV3::QBM_CFG_MDL_INTRINSICS, false, true> op;
		op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
		op.Process();
		tPipe.Destroy();
		return;
	}
	if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_23) {
		NsQuantBatchMatMulV3::QuantBatchMatMulV3DirectLargeK<false, false, true, false,
			false, false, false, false, false, false,
			NsQuantBatchMatMulV3::QBM_CFG_MDL_INTRINSICS, true, true, 256, 128> op;
		op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
		op.Process();
		tPipe.Destroy();
		return;
	}
	if constexpr (schMode == static_cast<uint32_t>(QuantBatchMatMulV3TilingKey::TILING_KEY_QUANTBATCHMATMULV3_MODE_20)) {
		if (tilingData.k % 32768 == 0 && tilingData.matmulTiling.singleCoreM > 0 &&
			tilingData.matmulTiling.singleCoreM <= 16 &&
			tilingData.matmulTiling.singleCoreK == tilingData.k) {
			NsQuantBatchMatMulV3::QuantBatchMatMulV3GemvDiag<> op;
			op.Run(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
			tPipe.Destroy();
			return;
		}
		// A one-column row-major B is also one contiguous transposed row.
		NsQuantBatchMatMulV3::QuantBatchMatMulV3DirectLargeK<false, true, true, false,
			false, false, false, false, false, false,
			NsQuantBatchMatMulV3::QBM_CFG_MDL_INTRINSICS, false, true, 256, 32, true, true> op;
		op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
		op.Process();
		tPipe.Destroy();
	}
	if constexpr (schMode == static_cast<uint32_t>(QuantBatchMatMulV3TilingKey::TILING_KEY_QUANTBATCHMATMULV3_MODE_0)) {
		NsQuantBatchMatMulV3::QuantBatchMatMulV3Matmul<false, false> op;
		REGIST_MATMUL_OBJ(&tPipe, GetSysWorkSpacePtr(), op.mm, &tilingData.matmulTiling);
		op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
		op.Process();
		tPipe.Destroy();
	}
	if constexpr (schMode == static_cast<uint32_t>(QuantBatchMatMulV3TilingKey::TILING_KEY_QUANTBATCHMATMULV3_MODE_1)) {
		NsQuantBatchMatMulV3::QuantBatchMatMulV3Matmul<false, true> op;
		REGIST_MATMUL_OBJ(&tPipe, GetSysWorkSpacePtr(), op.mm, &tilingData.matmulTiling);
		op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
		op.Process();
		tPipe.Destroy();
	}
	if constexpr (schMode == static_cast<uint32_t>(QuantBatchMatMulV3TilingKey::TILING_KEY_QUANTBATCHMATMULV3_MODE_2)) {
		NsQuantBatchMatMulV3::QuantBatchMatMulV3Matmul<true, false> op;
		REGIST_MATMUL_OBJ(&tPipe, GetSysWorkSpacePtr(), op.mm, &tilingData.matmulTiling);
		op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
		op.Process();
		tPipe.Destroy();
	}
	if constexpr (schMode == static_cast<uint32_t>(QuantBatchMatMulV3TilingKey::TILING_KEY_QUANTBATCHMATMULV3_MODE_3)) {
		NsQuantBatchMatMulV3::QuantBatchMatMulV3Matmul<true, true> op;
		REGIST_MATMUL_OBJ(&tPipe, GetSysWorkSpacePtr(), op.mm, &tilingData.matmulTiling);
		op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
		op.Process();
		tPipe.Destroy();
	}
	if constexpr (schMode == static_cast<uint32_t>(QuantBatchMatMulV3TilingKey::TILING_KEY_QUANTBATCHMATMULV3_MODE_4)) {
		if (tilingData.m == 16 && tilingData.k % 32 == 0 && tilingData.k <= 256 &&
			tilingData.n % 16 == 0 && tilingData.matmulTiling.singleCoreM == 16 &&
			tilingData.matmulTiling.singleCoreN <= 65535 &&
			static_cast<uint64_t>(tilingData.matmulTiling.singleCoreN) * tilingData.k <
				4UL * 1024UL * 1024UL) {
			NsQuantBatchMatMulV3::QuantBatchMatMulV3CompactLongAxis<false, false, false, false,
				NsQuantBatchMatMulV3::QBM_CFG_MDL_INTRINSICS, false, false, false, false,
				false, false, false, true> op;
			op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
			op.Process();
			tPipe.Destroy();
			return;
		}
		const bool useAlignedPackedB = tilingData.m % 16 == 0 && tilingData.n % 32 == 0 &&
			tilingData.k % 32 == 0 && tilingData.m <= 1024 && tilingData.k <= 1024 &&
			tilingData.matmulTiling.singleCoreN % 32 == 0 && tilingData.n / 32 <= 65535 &&
			static_cast<uint64_t>(tilingData.n) * static_cast<uint64_t>(tilingData.k) <= 128UL * 1024UL * 1024UL;
		if (useAlignedPackedB) {
			const uint64_t packedBytesPerBlock =
				static_cast<uint64_t>(tilingData.matmulTiling.singleCoreN) *
				static_cast<uint64_t>(tilingData.k);
			const bool useFullPackedBPanelPipeline =
				tilingData.matmulTiling.usedCoreNum * 5 <= 20 * 4 &&
				tilingData.matmulTiling.singleCoreN >= 3 * 1024 &&
				tilingData.matmulTiling.singleCoreN % 1024 == 0 &&
				tilingData.n % tilingData.matmulTiling.singleCoreN == 0 &&
				packedBytesPerBlock >= 4UL * 1024UL * 1024UL;
			if (useFullPackedBPanelPipeline) {
				NsQuantBatchMatMulV3::QuantBatchMatMulV3CompactLongAxis<false, false, false, true,
					NsQuantBatchMatMulV3::QBM_CFG_MDL_INTRINSICS, false, true, false, false,
					false, false, false, false, true> op;
				op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
				op.Process();
			} else {
				NsQuantBatchMatMulV3::QuantBatchMatMulV3CompactLongAxis<false, false, false, true> op;
				op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
				op.Process();
			}
		} else {
			NsQuantBatchMatMulV3::QuantBatchMatMulV3CompactLongAxis<false, false> op;
			op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
			op.Process();
		}
		tPipe.Destroy();
	}
	if constexpr (schMode == static_cast<uint32_t>(QuantBatchMatMulV3TilingKey::TILING_KEY_QUANTBATCHMATMULV3_MODE_5)) {
		NsQuantBatchMatMulV3::QuantBatchMatMulV3DirectLargeK<false, false, false, false, true, true> op;
		op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
		op.Process();
		tPipe.Destroy();
	}
	if constexpr (schMode == static_cast<uint32_t>(QuantBatchMatMulV3TilingKey::TILING_KEY_QUANTBATCHMATMULV3_MODE_6)) {
		NsQuantBatchMatMulV3::QuantBatchMatMulV3DirectLargeK<true, true> op;
		op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
		op.Process();
		tPipe.Destroy();
	}
	if constexpr (schMode == static_cast<uint32_t>(QuantBatchMatMulV3TilingKey::TILING_KEY_QUANTBATCHMATMULV3_MODE_7)) {
		NsQuantBatchMatMulV3::QuantBatchMatMulV3DirectLargeK<false, true> op;
		op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
		op.Process();
		tPipe.Destroy();
	}
	if constexpr (schMode == static_cast<uint32_t>(QuantBatchMatMulV3TilingKey::TILING_KEY_QUANTBATCHMATMULV3_MODE_8)) {
		if (tilingData.transposeX2 != 0) {
			NsQuantBatchMatMulV3::QuantBatchMatMulV3DirectLargeK<false, true, true> op;
			op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
			op.Process();
		} else if (tilingData.m <= 256 && tilingData.n <= 256 &&
			tilingData.n % 32 != 0 &&
			tilingData.matmulTiling.singleCoreM == tilingData.m &&
			tilingData.matmulTiling.singleCoreN == tilingData.n &&
			tilingData.matmulTiling.singleCoreK > 0 &&
			tilingData.matmulTiling.singleCoreK % 32 == 0 &&
			tilingData.matmulTiling.singleCoreK <= 65535 &&
			static_cast<uint64_t>(tilingData.k) *
				(tilingData.n <= 64 ? 64U : (tilingData.n <= 128 ? 128U : 256U)) <=
				32UL * 1024UL * 1024UL &&
			(tilingData.m <= 128 || tilingData.n <= 128)) {
			if (tilingData.m <= 128) {
				NsQuantBatchMatMulV3::QuantBatchMatMulV3DirectLargeK<false, false, true, false,
					false, false, false, false, false, false,
					NsQuantBatchMatMulV3::QBM_CFG_MDL_INTRINSICS, true, true, 128, 256> op;
				op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
				op.Process();
			} else {
				NsQuantBatchMatMulV3::QuantBatchMatMulV3DirectLargeK<false, false, true, false,
					false, false, false, false, false, false,
					NsQuantBatchMatMulV3::QBM_CFG_MDL_INTRINSICS, true, true, 256, 128> op;
				op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
				op.Process();
			}
		} else if (tilingData.m <= 128 && tilingData.n <= 128 &&
			tilingData.m % 32 == 0 && tilingData.n % 32 == 0 &&
			tilingData.k % 32 == 0 && tilingData.matmulTiling.singleCoreK % 32 == 0 &&
			tilingData.matmulTiling.singleCoreK <= 65535 &&
			tilingData.matmulTiling.singleCoreM == tilingData.m &&
			tilingData.matmulTiling.singleCoreN == tilingData.n) {
			NsQuantBatchMatMulV3::QuantBatchMatMulV3DirectLargeK<false, false, true, false,
				false, false, false, false, false, false,
				NsQuantBatchMatMulV3::QBM_CFG_MDL_INTRINSICS, false, true> op;
			op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
			op.Process();
		} else if (tilingData.n % 32 == 0) {
			// A complete DMA row needs no auxiliary B layout or its runtime state.
			NsQuantBatchMatMulV3::QuantBatchMatMulV3DirectLargeK<false, false, true, false,
				false, false, false, false, false, false,
				NsQuantBatchMatMulV3::QBM_CFG_MDL_INTRINSICS, false> op;
			op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
			op.Process();
		} else {
			NsQuantBatchMatMulV3::QuantBatchMatMulV3DirectLargeK<false, false, true> op;
			op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
			op.Process();
		}
		tPipe.Destroy();
	}
	if constexpr (schMode == static_cast<uint32_t>(QuantBatchMatMulV3TilingKey::TILING_KEY_QUANTBATCHMATMULV3_MODE_9)) {
		NsQuantBatchMatMulV3::QuantBatchMatMulV3CompactLongAxis<true, true> op;
		op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
		op.Process();
		tPipe.Destroy();
	}
	if constexpr (schMode == static_cast<uint32_t>(QuantBatchMatMulV3TilingKey::TILING_KEY_QUANTBATCHMATMULV3_MODE_10)) {
		if (tilingData.transposeX1 != 0) {
			if (tilingData.transposeX2 != 0) {
				NsQuantBatchMatMulV3::QuantBatchMatMulV3L1ResidentLongAxis<true, true> op;
				op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
				op.Process();
			} else {
				NsQuantBatchMatMulV3::QuantBatchMatMulV3L1ResidentLongAxis<true, false> op;
				op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
				op.Process();
			}
		} else {
			if (tilingData.transposeX2 != 0) {
				NsQuantBatchMatMulV3::QuantBatchMatMulV3L1ResidentLongAxis<false, true> op;
				op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
				op.Process();
			} else {
				NsQuantBatchMatMulV3::QuantBatchMatMulV3L1ResidentLongAxis<false, false> op;
				op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
				op.Process();
			}
		}
		tPipe.Destroy();
	}
	if constexpr (schMode == static_cast<uint32_t>(QuantBatchMatMulV3TilingKey::TILING_KEY_QUANTBATCHMATMULV3_MODE_11)) {
		if (tilingData.m <= 128 && tilingData.n <= 128 && tilingData.m % 32 == 0 &&
			tilingData.n % 16 == 0 &&
			tilingData.matmulTiling.singleCoreM == tilingData.m &&
			tilingData.matmulTiling.singleCoreN == tilingData.n &&
			tilingData.matmulTiling.singleCoreK > 0 &&
			tilingData.matmulTiling.singleCoreK % 32 == 0 &&
			tilingData.matmulTiling.singleCoreK <= 65535) {
			NsQuantBatchMatMulV3::QuantBatchMatMulV3DirectLargeK<true, true, false, true,
				false, false, false, false, false, false,
				NsQuantBatchMatMulV3::QBM_CFG_MDL_INTRINSICS, true, true> op;
			op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
			op.Process();
		} else {
			NsQuantBatchMatMulV3::QuantBatchMatMulV3DirectLargeK<true, true, false, true> op;
			op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
			op.Process();
		}
		tPipe.Destroy();
	}
	if constexpr (schMode == static_cast<uint32_t>(QuantBatchMatMulV3TilingKey::TILING_KEY_QUANTBATCHMATMULV3_MODE_12)) {
		if (tilingData.m <= 128 && tilingData.n <= 128 &&
			tilingData.m % 32 == 0 && tilingData.n % 32 == 0 && tilingData.k % 32 == 0 &&
			tilingData.matmulTiling.singleCoreM == tilingData.m &&
			tilingData.matmulTiling.singleCoreN == tilingData.n &&
			tilingData.matmulTiling.singleCoreK > 0 &&
			tilingData.matmulTiling.singleCoreK % 32 == 0 &&
			tilingData.matmulTiling.singleCoreK <= 65535) {
			NsQuantBatchMatMulV3::QuantBatchMatMulV3DirectLargeK<true, false, false, false, true, true,
				false, false, false, false, NsQuantBatchMatMulV3::QBM_CFG_MDL_INTRINSICS,
				true, true> op;
			op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
			op.Process();
			tPipe.Destroy();
			return;
		}
		NsQuantBatchMatMulV3::QuantBatchMatMulV3DirectLargeK<true, false, false, false, true, true> op;
		op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
		op.Process();
		tPipe.Destroy();
	}
	if constexpr (schMode == static_cast<uint32_t>(QuantBatchMatMulV3TilingKey::TILING_KEY_QUANTBATCHMATMULV3_MODE_13)) {
		NsQuantBatchMatMulV3::QuantBatchMatMulV3Matmul<false, false, false, true> op;
		op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
		op.Process();
		tPipe.Destroy();
	}
	if constexpr (schMode == static_cast<uint32_t>(QuantBatchMatMulV3TilingKey::TILING_KEY_QUANTBATCHMATMULV3_MODE_14)) {
		if (tilingData.transposeX1 != 0) {
			const uint64_t packedBytesPerBlock =
				static_cast<uint64_t>(tilingData.matmulTiling.singleCoreM) *
				static_cast<uint64_t>(tilingData.k);
			const bool useCoarsePackedAPipeline =
				tilingData.matmulTiling.usedCoreNum <= 20 &&
				tilingData.n == tilingData.matmulTiling.singleCoreN &&
				tilingData.m % tilingData.matmulTiling.singleCoreM == 0 &&
				tilingData.matmulTiling.usedCoreNum ==
					tilingData.m / tilingData.matmulTiling.singleCoreM &&
				tilingData.matmulTiling.singleCoreM >= 4 * 512 &&
				tilingData.matmulTiling.singleCoreM % (2 * 1024) == 0 &&
				tilingData.m % 32 == 0 &&
				tilingData.m / 32 <= 65535 &&
				tilingData.matmulTiling.singleCoreN % 16 == 0 &&
				tilingData.matmulTiling.singleCoreN <= 32 &&
				tilingData.k >= 128 && tilingData.k <= 480 && tilingData.k % 32 == 0 &&
				packedBytesPerBlock >= 512UL * 1024UL &&
				packedBytesPerBlock < 4UL * 1024UL * 1024UL;
			const bool useFullPackedAPanelPipeline =
				tilingData.matmulTiling.usedCoreNum <= 20 &&
				tilingData.n <= tilingData.matmulTiling.singleCoreN &&
				tilingData.m % tilingData.matmulTiling.singleCoreM == 0 &&
				tilingData.matmulTiling.usedCoreNum ==
					tilingData.m / tilingData.matmulTiling.singleCoreM &&
				tilingData.matmulTiling.singleCoreM >= 8 * 512 &&
				tilingData.matmulTiling.singleCoreM <= 30 * 512 &&
				tilingData.matmulTiling.singleCoreM % 512 == 0 &&
				tilingData.matmulTiling.singleCoreN <= 256 &&
				static_cast<uint64_t>(tilingData.matmulTiling.singleCoreM) *
					static_cast<uint64_t>(tilingData.matmulTiling.singleCoreN) * sizeof(int32_t) >=
					1024UL * 1024UL &&
				static_cast<uint64_t>(tilingData.k) * 512 >= 4UL * 64UL * 1024UL &&
				tilingData.m % 32 == 0 &&
				tilingData.m / 32 <= 65535 &&
				packedBytesPerBlock >= 4UL * 1024UL * 1024UL;
			if (useCoarsePackedAPipeline) {
				if (tilingData.m % 2 == 0 && tilingData.m / 2 <= 65535) {
					NsQuantBatchMatMulV3::QuantBatchMatMulV3CoarsePackedA<true> op;
					op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
					op.Process();
				} else {
					NsQuantBatchMatMulV3::QuantBatchMatMulV3CoarsePackedA<> op;
					op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
					op.Process();
				}
			} else if (useFullPackedAPanelPipeline) {
				const bool useCPanelPrefetch =
					tilingData.n == tilingData.matmulTiling.singleCoreN &&
					tilingData.n <= 128 && tilingData.n % 16 == 0;
				if (useCPanelPrefetch) {
					NsQuantBatchMatMulV3::QuantBatchMatMulV3CompactLongAxis<true, false, true, false,
						NsQuantBatchMatMulV3::QBM_CFG_MDL_INTRINSICS, false, false, true, false, true,
						false, true> op;
					op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
					op.Process();
				} else {
					NsQuantBatchMatMulV3::QuantBatchMatMulV3CompactLongAxis<true, false, true, false,
						NsQuantBatchMatMulV3::QBM_CFG_MDL_INTRINSICS, false, false, true> op;
					op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
					op.Process();
				}
			} else {
				NsQuantBatchMatMulV3::QuantBatchMatMulV3CompactLongAxis<true, false, true> op;
				op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
				op.Process();
			}
		} else {
			NsQuantBatchMatMulV3::QuantBatchMatMulV3CompactLongAxis<false, true> op;
			op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
			op.Process();
		}
		tPipe.Destroy();
	}
	if constexpr (schMode == static_cast<uint32_t>(QuantBatchMatMulV3TilingKey::TILING_KEY_QUANTBATCHMATMULV3_MODE_19)) {
		NsQuantBatchMatMulV3::QuantBatchMatMulV3CompactLongAxis<true, true, false, false,
			NsQuantBatchMatMulV3::QBM_CFG_MDL_INTRINSICS, false, false, true, false, true, true> op;
		op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
		op.Process();
		tPipe.Destroy();
	}
	if constexpr (schMode == static_cast<uint32_t>(QuantBatchMatMulV3TilingKey::TILING_KEY_QUANTBATCHMATMULV3_MODE_15)) {
		// UnitFlag writeback consumes complete 32-column units. Keep arbitrary
		// tails on the existing backend until their workspace pitch is padded.
		if (tilingData.m % 16 == 0 && tilingData.n % 32 == 0 &&
			tilingData.k % 32 == 0 && tilingData.k <= 512 &&
			tilingData.m == tilingData.matmulTiling.singleCoreM && tilingData.m <= 64 &&
			tilingData.n <= 1024 * 1024 &&
			tilingData.matmulTiling.singleCoreM % 16 == 0 &&
			tilingData.matmulTiling.singleCoreN % 32 == 0) {
			NsQuantBatchMatMulV3::QuantBatchMatMulV3CompactLongAxis<false, true, false, false,
				NsQuantBatchMatMulV3::QBM_CFG_MDL_INTRINSICS, false, false, false, false,
				false, false, false, false, true> op;
			op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
			op.Process();
			tPipe.Destroy();
			return;
		}
		NsQuantBatchMatMulV3::QuantBatchMatMulV3CompactLongAxis<false, true, false, false,
			NsQuantBatchMatMulV3::QBM_TILING_COMPACT_FT_STATIC_BASE, true> op;
		op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
		op.Process();
		tPipe.Destroy();
	}
	if constexpr (schMode == static_cast<uint32_t>(QuantBatchMatMulV3TilingKey::TILING_KEY_QUANTBATCHMATMULV3_MODE_16)) {
		NsQuantBatchMatMulV3::QuantBatchMatMulV3DirectLargeK<true, false, false, false, true,
			false, true> op;
		op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
		op.Process();
		tPipe.Destroy();
	}
	if constexpr (schMode == static_cast<uint32_t>(QuantBatchMatMulV3TilingKey::TILING_KEY_QUANTBATCHMATMULV3_MODE_17)) {
		NsQuantBatchMatMulV3::QuantBatchMatMulV3DirectLargeK<true, false, false, false, true,
			true, false, false, true, true, NsQuantBatchMatMulV3::QBM_CFG_MDL_DIRECT_SPLIT> op;
		op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
		op.Process();
		tPipe.Destroy();
	}
	if constexpr (schMode == static_cast<uint32_t>(QuantBatchMatMulV3TilingKey::TILING_KEY_QUANTBATCHMATMULV3_MODE_18)) {
		NsQuantBatchMatMulV3::QuantBatchMatMulV3DirectLargeK<false, true, true, false, false, false,
			false, true> op;
		op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tPipe, &tilingData);
		op.Process();
		tPipe.Destroy();
	}
}

// Skip matmul::clearWorkspace (KFC init) on pure-AIC direct split-K/GEMV keys
// that do not invoke SDK MatmulImpl or require AIV-first workspace synchronization.
#if defined(__MIX_CORE_MACRO__) && defined(TILING_KEY_VAR) && ( \
	(TILING_KEY_VAR == 26UL) || (TILING_KEY_VAR == 27UL) || \
	(TILING_KEY_VAR == 30UL) || (TILING_KEY_VAR == 31UL) || \
	(TILING_KEY_VAR == 32UL) || (TILING_KEY_VAR == 34UL) || \
	(TILING_KEY_VAR == 35UL) || (TILING_KEY_VAR == 36UL) || \
	(TILING_KEY_VAR == 37UL) || (TILING_KEY_VAR == 38UL) || (TILING_KEY_VAR == 39UL) || \
	(TILING_KEY_VAR == 40UL) || (TILING_KEY_VAR == 41UL) || (TILING_KEY_VAR == 42UL) || \
	(TILING_KEY_VAR == 43UL) || (TILING_KEY_VAR == 44UL))
#undef __MIX_CORE_MACRO__
#endif
