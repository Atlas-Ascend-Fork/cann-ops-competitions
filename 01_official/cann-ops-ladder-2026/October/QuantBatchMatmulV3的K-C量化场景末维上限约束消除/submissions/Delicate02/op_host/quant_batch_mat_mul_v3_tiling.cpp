/*!
 * \file quant_batch_mat_mul_v3_tiling.cpp
 * \brief QuantBatchMatMulV3 tiling implementation.
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "tiling/tiling_api.h"
#if __has_include("quant_batch_mat_mul_v3_tiling_data.h")
#include "quant_batch_mat_mul_v3_tiling_data.h"
#include "quant_batch_mat_mul_v3_tiling_key.h"
#else
#include "../op_kernel/quant_batch_mat_mul_v3_tiling_data.h"
#include "../op_kernel/quant_batch_mat_mul_v3_tiling_key.h"
#endif

#include <algorithm>
#include <climits>
#include <cstdint>

namespace optiling {

using Ops::Base::CeilDiv;

constexpr int64_t COL_TILE = 8;
constexpr uint64_t A_COMPACT_K_STEP = 1024;
constexpr int64_t LARGE_K_CHUNK_LIMIT = 64512;
constexpr int64_t MAX_SKEWED_K_SPLITS = 10;
constexpr int64_t SKEWED_ASPECT_RATIO = 3;
constexpr int64_t MAX_SKEWED_OUTPUT_TILE = 256;
constexpr int64_t COMPACT_M_TILING_SIZE = 1024;
constexpr int64_t AXIS_API_LIMIT = 65535;
constexpr int64_t DATA_COPY_BLOCK_BYTES = 32;
constexpr int64_t DATA_COPY_MAX_GAP_BLOCKS = 65535;
constexpr int64_t COMPACT_AXIS_SHORT_LIMIT = 1024;
constexpr int64_t COMPACT_AXIS_K_LIMIT = 1024;
constexpr int64_t SINGLE_WAVE_OUTPUT_BYTES_PER_CORE_LIMIT = 512 * 1024;
constexpr uint64_t L1_CAPACITY_BYTES = 512UL * 1024UL - 256UL;
constexpr uint64_t L1_RESIDENT_RESERVE_BYTES = 32UL * 1024UL;
constexpr uint64_t L1_LONG_M_BUFFER_COUNT = 2UL;
constexpr uint64_t L0C_CAPACITY_BYTES = 128UL * 1024UL;
constexpr int64_t L1_RESIDENT_LONG_TILE_LIMIT = 2048;
constexpr int32_t LARGE_N_ROW_MAJOR_M_TILE = 16;
constexpr int32_t LARGE_N_REUSE_M_TILE = 128;
constexpr int32_t LARGE_N_DIRECT_N_TILE = 256;
constexpr int32_t LARGE_N_REUSE_SINGLE_N_TILE = 512;
constexpr int32_t LARGE_M_SMALL_N_M_TILE = 576;
constexpr int32_t LARGE_M_SMALL_N_TRANS_B_M_TILE = 256;
constexpr int32_t LARGE_M_WIDE_N_M_TILE = 256;
constexpr int32_t LARGE_M_SMALL_N_SINGLE_M_TILE = 1024;
constexpr int32_t LARGE_M_WIDE_N_SINGLE_M_TILE = 512;
constexpr int64_t ROW_MAJOR_WIDE_M_LIMIT = 64;
constexpr int64_t ROW_MAJOR_WIDE_M_START = 32;
constexpr int64_t ROW_MAJOR_WIDE_N_START = 128;
constexpr int64_t ROW_MAJOR_TALL_M_START = 160;
constexpr int64_t ROW_MAJOR_TALL_N_START = 32;
constexpr int64_t ROW_MAJOR_TALL_N_LIMIT = 64;
constexpr int32_t ROW_MAJOR_WIDE_N_TILE = 64;
constexpr int32_t TRANS_B_LARGE_K_N_TILE = 16;
constexpr int64_t CUBE_MIN_AXIS = 16;
constexpr int64_t SPLIT_K_L0C_CAPACITY_BYTES = 128 * 1024;
constexpr int64_t SPLIT_K_MTE2_K_TARGET = 4096;
constexpr uint64_t PACKED_WORKSPACE_ALIGN = 512;
constexpr uint64_t PACKED_A_K_STRIDE_ALIGN = 512;
constexpr uint64_t PACKED_B_PER_PANEL_LIMIT = 1024UL * 1024UL;
constexpr uint64_t PACKED_B_WORKSPACE_LIMIT = 32UL * 1024UL * 1024UL;
constexpr uint64_t PACKED_LONG_AXIS_INPUT_LIMIT = 128UL * 1024UL * 1024UL;
constexpr int32_t SINGLE_COLUMN_VECTOR_BASE_M_CAP = 256;
constexpr int64_t PACK_DMA_SLOT_BYTES = 64 * 1024;
constexpr int64_t PACK_DMA_ROWS_PER_TILE = 16;
constexpr int64_t COMPACT_OUTPUT_PANEL_M = 1024;
constexpr int64_t COMPACT_OUTPUT_PANEL_N = 2048;
constexpr int64_t ALIGNED_PACK_A_OUTPUT_PANEL_M = 512;
constexpr int64_t ALIGNED_PACK_B_OUTPUT_PANEL_N = 1024;
constexpr int64_t PACKED_B_PANEL_RING_SLOTS = 2;
constexpr int64_t PACKED_A_PIPELINE_SLOTS = 2;
constexpr uint64_t C_PANEL_PREFETCH_PRIMARY_BYTES = 128UL * 1024UL;
constexpr int64_t C_PANEL_PREFETCH_AIV_COUNT = 2;
constexpr int64_t MIN_PACKED_AXIS_CORE_UTIL_NUM = 4;
constexpr int64_t MIN_PACKED_AXIS_CORE_UTIL_DEN = 5;
constexpr int64_t REDUCED_SPLIT_K_CORE_UTIL_NUM = 4;
constexpr int64_t REDUCED_SPLIT_K_CORE_UTIL_DEN = 5;
constexpr int64_t NARROW_PAD_INPUT_MIN_BYTES = 32;
constexpr int64_t NARROW_PAD_INPUT_ROW_BYTES = 64;
constexpr int64_t FIRST_PARTIAL_K_TILE_LIMIT = 9 * 512;
constexpr int64_t PHYSICAL_AIC_CORE_NUM = 20;

static ge::graphStatus GetPlatformInfo(
	gert::TilingContext* context,
	fe::PlatFormInfos*& platformInfoPtr,
	int64_t& coreNum,
	int64_t& aivCoreNum)
{
	platformInfoPtr = context->GetPlatformInfo();
	OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
	auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
	const int64_t aicNum = ascendcPlatform.GetCoreNumAic();
	const int64_t aivNum = ascendcPlatform.GetCoreNumAiv();
	coreNum = aicNum > 0 ? aicNum : aivNum;
	aivCoreNum = aivNum;
	OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is invalid"), return ge::GRAPH_FAILED);
	return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SetWorkspaceSize(gert::TilingContext* context, size_t workspaceSize)
{
	size_t* currentWorkspace = context->GetWorkspaceSizes(1);
	OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
	currentWorkspace[0] = workspaceSize;
	return ge::GRAPH_SUCCESS;
}

static bool GetTransposeAttr(const gert::RuntimeAttrs* attrs, size_t index)
{
	if (attrs == nullptr) {
		return false;
	}
	const bool* attr = attrs->GetBool(index);
	return attr != nullptr && *attr;
}

static ge::graphStatus GetMatrixShape(
	gert::TilingContext* context,
	const gert::StorageShape* storageShape,
	int64_t& dim0,
	int64_t& dim1,
	const char* name)
{
	OP_CHECK_NULL_WITH_CONTEXT(context, storageShape);
	const gert::Shape& shape = storageShape->GetStorageShape();
	OP_CHECK_IF(shape.GetDimNum() != 2, OP_LOGE(context, "%s must be 2D", name), return ge::GRAPH_FAILED);
	dim0 = shape.GetDim(0);
	dim1 = shape.GetDim(1);
	OP_CHECK_IF(dim0 <= 0 || dim1 <= 0, OP_LOGE(context, "%s dims must be positive", name), return ge::GRAPH_FAILED);
	return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetVectorLength(
	gert::TilingContext* context,
	const gert::StorageShape* storageShape,
	int64_t& length,
	const char* name)
{
	OP_CHECK_NULL_WITH_CONTEXT(context, storageShape);
	const gert::Shape& shape = storageShape->GetStorageShape();
	if (shape.GetDimNum() == 0) {
		length = 1;
		return ge::GRAPH_SUCCESS;
	}
	OP_CHECK_IF(shape.GetDimNum() != 1, OP_LOGE(context, "%s must be 1D", name), return ge::GRAPH_FAILED);
	length = shape.GetDim(0);
	OP_CHECK_IF(length <= 0, OP_LOGE(context, "%s length must be positive", name), return ge::GRAPH_FAILED);
	return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetMatmulTiling(
	gert::TilingContext* context,
	const platform_ascendc::PlatformAscendC& ascendcPlatform,
	int64_t m,
	int64_t n,
	int64_t k,
	bool transposeX1,
	bool transposeX2,
	AscendC::tiling::TCubeTiling& matmulTiling,
	bool useFixpipeColumnScale = false)
{
	OP_CHECK_IF(
		m > static_cast<int64_t>(INT32_MAX) || n > static_cast<int64_t>(INT32_MAX) ||
			k > static_cast<int64_t>(INT32_MAX),
		OP_LOGE(context, "m/n/k exceed int32 range for matmul tiling"),
		return ge::GRAPH_FAILED);

	matmul_tiling::MatmulApiTiling mmTiling(ascendcPlatform);
	mmTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
		matmul_tiling::DataType::DT_INT8, transposeX1);
	mmTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
		matmul_tiling::DataType::DT_INT8, transposeX2);
	mmTiling.SetCType(
		useFixpipeColumnScale ? matmul_tiling::TPosition::VECIN : matmul_tiling::TPosition::GM,
		matmul_tiling::CubeFormat::ND,
		useFixpipeColumnScale ? matmul_tiling::DataType::DT_FLOAT16 : matmul_tiling::DataType::DT_INT32);
	mmTiling.SetBias(false);
	mmTiling.SetShape(static_cast<int32_t>(m), static_cast<int32_t>(n), static_cast<int32_t>(k));
	mmTiling.SetOrgShape(static_cast<int32_t>(m), static_cast<int32_t>(n), static_cast<int32_t>(k));
	mmTiling.SetBufferSpace(-1, -1, -1);
	OP_CHECK_IF(
		mmTiling.GetTiling(matmulTiling) == -1,
		OP_LOGE(context, "Get matmul tiling failed"),
		return ge::GRAPH_FAILED);
	OP_CHECK_IF(
		matmulTiling.usedCoreNum <= 0 || matmulTiling.singleCoreM <= 0 ||
			matmulTiling.singleCoreN <= 0 || matmulTiling.baseM <= 0 ||
			matmulTiling.baseN <= 0,
		OP_LOGE(context, "matmul tiling result is invalid"),
		return ge::GRAPH_FAILED);
	return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetL1ResidentMatmulTiling(
	gert::TilingContext* context,
	const platform_ascendc::PlatformAscendC& ascendcPlatform,
	int64_t m,
	int64_t n,
	int64_t k,
	bool transposeX1,
	bool transposeX2,
	AscendC::tiling::TCubeTiling& matmulTiling)
{
	matmul_tiling::MatmulApiTiling mmTiling(ascendcPlatform);
	mmTiling.SetAType(matmul_tiling::TPosition::A1, matmul_tiling::CubeFormat::ND,
		matmul_tiling::DataType::DT_INT8, transposeX1);
	mmTiling.SetBType(matmul_tiling::TPosition::A1, matmul_tiling::CubeFormat::ND,
		matmul_tiling::DataType::DT_INT8, transposeX2);
	mmTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
		matmul_tiling::DataType::DT_INT32);
	mmTiling.SetBias(false);
	mmTiling.SetShape(static_cast<int32_t>(m), static_cast<int32_t>(n), static_cast<int32_t>(k));
	mmTiling.SetOrgShape(static_cast<int32_t>(m), static_cast<int32_t>(n), static_cast<int32_t>(k));
	mmTiling.SetBufferSpace(static_cast<int32_t>(L1_CAPACITY_BYTES),
		static_cast<int32_t>(L0C_CAPACITY_BYTES));
	OP_CHECK_IF(
		mmTiling.GetTiling(matmulTiling) == -1,
		OP_LOGE(context, "Get L1-resident matmul tiling failed"),
		return ge::GRAPH_FAILED);
	OP_CHECK_IF(
		matmulTiling.baseM <= 0 || matmulTiling.baseN <= 0 || matmulTiling.baseK <= 0,
		OP_LOGE(context, "L1-resident matmul tiling result is invalid"),
		return ge::GRAPH_FAILED);
	matmulTiling.shareL1Size = 0;
	return ge::GRAPH_SUCCESS;
}

static uint64_t AlignUp(uint64_t value, uint64_t align)
{
	return (value + align - 1) / align * align;
}

static uint64_t AlignDown(uint64_t value, uint64_t align)
{
	return value / align * align;
}

static int32_t SelectWaveTile(int64_t extent, int64_t otherBlockNum, int64_t coreNum, int32_t maxTile)
{
	const int64_t safeOtherBlockNum = std::max<int64_t>(1, otherBlockNum);
	const int64_t parallelSlices = std::max<int64_t>(1, coreNum / safeOtherBlockNum);
	const int64_t waveTile = CeilDiv(extent, parallelSlices);
	return static_cast<int32_t>(std::max<int64_t>(1, std::min<int64_t>(maxTile, waveTile)));
}

static uint32_t SelectTilingKey(
	bool transposeX1,
	bool transposeX2,
	bool useVectorLargeM,
	bool useSplitKLargeK,
	bool usePackedASplitK,
	bool usePackedBSplitK,
	bool useCompactLongAxis,
	bool useCompactLongAxisStaticBase,
	bool useAlignedPackedATransfer,
	bool useAlignedPackedBTransfer,
	bool useL1ResidentLongAxis,
	bool useSingleColumnDualVector,
	bool useNarrowPaddedTransASplitK,
	bool useAlignedFirstPartialTransASplitK,
	bool useFullPackedATransposedBPanelPipeline)
{
	if (useSingleColumnDualVector) {
		return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_13);
	}
	if (useL1ResidentLongAxis) {
		return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_10);
	}
	if (useNarrowPaddedTransASplitK) {
		return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_16);
	}
	if (useAlignedFirstPartialTransASplitK) {
		return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_17);
	}
	if (useFullPackedATransposedBPanelPipeline) {
		return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_19);
	}
	if (useAlignedPackedATransfer || (useCompactLongAxis && transposeX1 && !transposeX2)) {
		return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_14);
	}
	if (useCompactLongAxisStaticBase) {
		return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_15);
	}
	if (useCompactLongAxis && !transposeX1 && transposeX2) {
		return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_14);
	}
	if (useAlignedPackedBTransfer || (useCompactLongAxis && !transposeX1 && !transposeX2)) {
		return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_4);
	}
	if (useCompactLongAxis) {
		return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_9);
	}
	if (usePackedASplitK) {
		if (!transposeX1 && transposeX2) {
			return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_18);
		}
		return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_8);
	}
	if (usePackedBSplitK) {
		return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_11);
	}
	if (useSplitKLargeK) {
		if (transposeX1 && transposeX2) {
			return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_6);
		}
		if (transposeX1) {
			return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_12);
		}
		return transposeX2 ? GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_7) :
			GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_5);
	}
	if (useVectorLargeM) {
		return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_4);
	}
	if (transposeX1 && transposeX2) {
		return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_3);
	}
	if (transposeX1) {
		return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_2);
	}
	if (transposeX2) {
		return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_1);
	}
	return GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_0);
}

static ge::graphStatus QuantBatchMatMulV3TilingFunc(gert::TilingContext* context)
{
	int64_t coreNum = 0;
	int64_t aivCoreNum = 0;
	fe::PlatFormInfos* platformInfoPtr = nullptr;
	OP_CHECK_IF(
		GetPlatformInfo(context, platformInfoPtr, coreNum, aivCoreNum) != ge::GRAPH_SUCCESS,
		OP_LOGE(context, "GetPlatformInfo error"),
		return ge::GRAPH_FAILED);
	auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);

	int64_t x1Dim0 = 0;
	int64_t x1Dim1 = 0;
	int64_t x2Dim0 = 0;
	int64_t x2Dim1 = 0;
	OP_CHECK_IF(
		GetMatrixShape(context, context->GetInputShape(0), x1Dim0, x1Dim1, "x1") != ge::GRAPH_SUCCESS,
		OP_LOGE(context, "invalid x1 shape"),
		return ge::GRAPH_FAILED);
	OP_CHECK_IF(
		GetMatrixShape(context, context->GetInputShape(1), x2Dim0, x2Dim1, "x2") != ge::GRAPH_SUCCESS,
		OP_LOGE(context, "invalid x2 shape"),
		return ge::GRAPH_FAILED);

	int64_t scaleLen = 0;
	int64_t pertokenScaleLen = 0;
	OP_CHECK_IF(
		GetVectorLength(context, context->GetInputShape(2), scaleLen, "scale") != ge::GRAPH_SUCCESS,
		OP_LOGE(context, "invalid scale shape"),
		return ge::GRAPH_FAILED);
	OP_CHECK_IF(
		GetVectorLength(context, context->GetInputShape(3), pertokenScaleLen, "pertokenScale") != ge::GRAPH_SUCCESS,
		OP_LOGE(context, "invalid pertokenScale shape"),
		return ge::GRAPH_FAILED);

	const gert::RuntimeAttrs* attrs = context->GetAttrs();
	const bool transposeX1 = GetTransposeAttr(attrs, 0);
	const bool transposeX2 = GetTransposeAttr(attrs, 1);

	const int64_t m = transposeX1 ? x1Dim1 : x1Dim0;
	const int64_t k1 = transposeX1 ? x1Dim0 : x1Dim1;
	const int64_t k2 = transposeX2 ? x2Dim1 : x2Dim0;
	const int64_t n = transposeX2 ? x2Dim0 : x2Dim1;
	OP_CHECK_IF(k1 != k2, OP_LOGE(context, "x1/x2 K dims mismatch"), return ge::GRAPH_FAILED);
	OP_CHECK_IF(scaleLen != 1 && scaleLen != n, OP_LOGE(context, "scale length must be 1 or n"), return ge::GRAPH_FAILED);
	OP_CHECK_IF(
		pertokenScaleLen != m,
		OP_LOGE(context, "pertokenScale length must match m"),
		return ge::GRAPH_FAILED);
	const int64_t nTileNum = CeilDiv(n, COL_TILE);
	const int64_t totalNum = m * nTileNum;
	OP_CHECK_IF(totalNum <= 0, OP_LOGE(context, "work size is invalid"), return ge::GRAPH_FAILED);

	QuantBatchMatMulV3TilingData tiling;
	// Long-row integer GEMV: distribute K over the Cube workers and overlap
	// compact A stages with their consumption. Domain follows L0A capacity.
	if (!transposeX1 && !transposeX2 && n == 1 && m >= 32 && m <= 256 && m % 16 == 0 &&
		k1 > AXIS_API_LIMIT && k1 <= 131040 && k1 % 32 == 0) {
		const int64_t requested = std::min(coreNum, CeilDiv(k1, static_cast<int64_t>(4096)));
		const bool diagonalWindows = k1 % 32768 == 0;
		const bool exactDiagTileWave = diagonalWindows && m % 16 == 0 &&
			(m / 16) <= coreNum && (m / 16) * 5 >= coreNum * 4;
		const int64_t rowsPerWorker = exactDiagTileWave ? 16 :
			(diagonalWindows && m >= 192 ? std::min<int64_t>(16, CeilDiv(m, coreNum)) : 16);
		const int64_t singleK = diagonalWindows ? k1 : static_cast<int64_t>(AlignUp(
			static_cast<uint64_t>(CeilDiv(k1, requested)), 512UL));
		const uint32_t workers = static_cast<uint32_t>(diagonalWindows ? CeilDiv(m, rowsPerWorker) : CeilDiv(k1, singleK));
		tiling.m = m; tiling.n = n; tiling.k = k1;
		tiling.totalNum = totalNum; tiling.blockFactor = CeilDiv(totalNum, static_cast<int64_t>(workers));
		tiling.ubFactor = COL_TILE; tiling.scaleLen = scaleLen;
		tiling.x1Dim0 = x1Dim0; tiling.x1Dim1 = x1Dim1;
		tiling.x2Dim0 = x2Dim0; tiling.x2Dim1 = x2Dim1;
		tiling.nTileNum = nTileNum; tiling.colTile = COL_TILE;
		if (diagonalWindows) {
			tiling.inputL2BypassOffset = 0UL;
		}
		tiling.matmulTiling.singleCoreM = static_cast<int32_t>(diagonalWindows ? rowsPerWorker : m);
		tiling.matmulTiling.singleCoreN = 1;
		tiling.matmulTiling.singleCoreK = static_cast<int32_t>(singleK);
		tiling.matmulTiling.baseM = static_cast<int32_t>(std::min<int64_t>(m, 128));
		tiling.matmulTiling.baseN = 16; tiling.matmulTiling.baseK = 128;
		tiling.matmulTiling.usedCoreNum = workers;
		auto* outputTiling = context->GetTilingData<QuantBatchMatMulV3TilingData>();
		OP_CHECK_NULL_WITH_CONTEXT(context, outputTiling);
		*outputTiling = tiling;
		const uint64_t packedBytes = diagonalWindows ? 0UL :
			AlignUp(static_cast<uint64_t>(m) * workers * singleK, 512UL);
		const uint64_t outputBytes = diagonalWindows ?
			AlignUp(static_cast<uint64_t>(workers) * (k1 / 32768) * 4U * 64U * 16U * sizeof(int32_t), 512UL) :
			AlignUp(static_cast<uint64_t>(m) * 16U * sizeof(int32_t) + 32U, 512UL);
		OP_CHECK_IF(SetWorkspaceSize(context, ascendcPlatform.GetLibApiWorkSpaceSize() +
			packedBytes + outputBytes) != ge::GRAPH_SUCCESS,
			OP_LOGE(context, "SetWorkspaceSize error"), return ge::GRAPH_FAILED);
		context->SetBlockDim(workers);
		context->SetTilingKey(diagonalWindows ?
			GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_29) :
			GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_20));
		return ge::GRAPH_SUCCESS;
	}
	// If exactly one output axis is oversized and the opposite input matrix is
	// small enough for L1, keep that matrix resident and stream capacity-sized
	// tiles of the long matrix.  This is a layout/capacity rule rather than a
	// fixed-shape dispatch.
	// The kernel keeps the original GM strides, so this removes repeated Matmul
	// launches without paying an INT8 pack round trip through workspace.
	const bool oneOversizedOutputAxis = (m > AXIS_API_LIMIT) != (n > AXIS_API_LIMIT);
	const bool longM = m > AXIS_API_LIMIT;
	const uint64_t residentMatrixBytes = longM ?
		(transposeX2 ? AlignUp(static_cast<uint64_t>(n), 32UL) * static_cast<uint64_t>(k1) :
			AlignUp(static_cast<uint64_t>(k1), 32UL) * static_cast<uint64_t>(n)) :
		(transposeX1 ? AlignUp(static_cast<uint64_t>(k1), 32UL) * static_cast<uint64_t>(m) :
			AlignUp(static_cast<uint64_t>(m), 32UL) * static_cast<uint64_t>(k1));
	const uint64_t l1LongTileBudget = residentMatrixBytes + L1_RESIDENT_RESERVE_BYTES < L1_CAPACITY_BYTES ?
		L1_CAPACITY_BYTES - residentMatrixBytes - L1_RESIDENT_RESERVE_BYTES : 0UL;
	// Long-M T/F gathers every 32-byte A column group from a distant GM row
	// while B remains contiguous. Reserve two A1 tiles so MTE2 can refill one
	// while MTE1/Cube consume the other; the T/T layout retains the proven
	// single-A1 path because its B NZ traversal already serializes this stage.
	const bool doubleBufferedLongM = longM && transposeX1 && !transposeX2 &&
		residentMatrixBytes <= L1_CAPACITY_BYTES / L1_LONG_M_BUFFER_COUNT / L1_LONG_M_BUFFER_COUNT;
	const uint64_t l1LongAxisBufferCount = doubleBufferedLongM ? L1_LONG_M_BUFFER_COUNT : 1UL;
	const int64_t l1ResidentLongTile = static_cast<int64_t>(std::min<uint64_t>(
		L1_RESIDENT_LONG_TILE_LIMIT,
		AlignDown(k1 > 0 ? l1LongTileBudget / (l1LongAxisBufferCount * static_cast<uint64_t>(k1)) : 0UL,
			32UL)));
	const int64_t streamedPhysicalStride = longM && transposeX1 ? m :
		(!longM && !transposeX2 ? n : k1);
	const bool streamedMatrixRequiresCompaction = (longM && transposeX1) ||
		(!longM && !transposeX2);
	const bool stridedNzCopySupported = std::max(m, n) % DATA_COPY_BLOCK_BYTES == 0 &&
		streamedPhysicalStride / DATA_COPY_BLOCK_BYTES - 1 <= DATA_COPY_MAX_GAP_BLOCKS;
	const bool l1ResidentLayoutSupported = streamedMatrixRequiresCompaction && stridedNzCopySupported;
	const bool usePackedTransposedALongM = longM && transposeX1 &&
		m % 16 == 0 && n % 16 == 0 && k1 % 32 == 0 &&
		n <= COMPACT_AXIS_SHORT_LIMIT && k1 <= COMPACT_AXIS_K_LIMIT &&
		static_cast<uint64_t>(m) * static_cast<uint64_t>(k1) <= PACKED_LONG_AXIS_INPUT_LIMIT;
	const bool usePackedRowMajorBLongN = !longM && !transposeX1 && !transposeX2 &&
		m % 16 == 0 && n % 16 == 0 && k1 % 32 == 0 &&
		m <= COMPACT_AXIS_SHORT_LIMIT && k1 <= COMPACT_AXIS_K_LIMIT &&
		static_cast<uint64_t>(n) * static_cast<uint64_t>(k1) <= PACKED_LONG_AXIS_INPUT_LIMIT;
	const bool useL1ResidentLongAxis = !usePackedTransposedALongM && !usePackedRowMajorBLongN &&
		l1ResidentLayoutSupported && oneOversizedOutputAxis &&
		m % 16 == 0 && n % 16 == 0 &&
		k1 % 32 == 0 && k1 <= COMPACT_AXIS_K_LIMIT && std::min(m, n) >= CUBE_MIN_AXIS &&
		residentMatrixBytes <= L1_CAPACITY_BYTES / 2 && l1ResidentLongTile >= 32;
	const int64_t l1ResidentTilingM = longM ? l1ResidentLongTile : m;
	const int64_t l1ResidentTilingN = longM ? n : l1ResidentLongTile;
	const int64_t outputBytesPerCore = CeilDiv(m * n * static_cast<int64_t>(sizeof(int32_t)), coreNum);
	const bool transposedBLargeN = !transposeX1 && transposeX2 && n > AXIS_API_LIMIT;
	const bool useCompactLongAxis = !useL1ResidentLongAxis && oneOversizedOutputAxis && m % 16 == 0 && n % 16 == 0 &&
		std::min(m, n) <= COMPACT_AXIS_SHORT_LIMIT &&
		k1 <= COMPACT_AXIS_K_LIMIT &&
		CeilDiv(std::max(m, n), coreNum) <= AXIS_API_LIMIT &&
		(outputBytesPerCore <= SINGLE_WAVE_OUTPUT_BYTES_PER_CORE_LIMIT || transposedBLargeN ||
			usePackedTransposedALongM || usePackedRowMajorBLongN);
	const bool compactMForTiling = (transposeX1 && m > AXIS_API_LIMIT && !(n > AXIS_API_LIMIT && !transposeX2)) ||
		(useCompactLongAxis && m > AXIS_API_LIMIT);
	const bool compactNForTiling = useCompactLongAxis && n > AXIS_API_LIMIT;
	const bool useVectorLargeM = false;
	const uint64_t compactAxisMAlignment = usePackedTransposedALongM && !transposeX2 && m % 32 == 0 ? 32UL : 16UL;
	const uint64_t compactAxisNAlignment = usePackedRowMajorBLongN &&
		(n % 32 == 0 || (m == 16 && k1 <= 256)) ? 32UL : 16UL;
	const int64_t defaultCompactAxisTilingM = static_cast<int64_t>(AlignUp(
		static_cast<uint64_t>(m > AXIS_API_LIMIT ? CeilDiv(m, coreNum) : m), compactAxisMAlignment));
	const int64_t packedATransposedBPanelTilingM = static_cast<int64_t>(AlignUp(
		static_cast<uint64_t>(m > AXIS_API_LIMIT ? CeilDiv(m, coreNum) : m),
		static_cast<uint64_t>(COMPACT_OUTPUT_PANEL_M)));
	const int64_t packedATransposedBPanelBlocks = CeilDiv(m, packedATransposedBPanelTilingM);
	const bool usePackedATransposedBPanelTiling = usePackedTransposedALongM && transposeX2 &&
		packedATransposedBPanelTilingM <= AXIS_API_LIMIT &&
		packedATransposedBPanelBlocks <= coreNum &&
		packedATransposedBPanelBlocks * MIN_PACKED_AXIS_CORE_UTIL_DEN >=
			coreNum * MIN_PACKED_AXIS_CORE_UTIL_NUM;
	const int64_t alignedPackAxisTile = PACK_DMA_SLOT_BYTES / PACK_DMA_ROWS_PER_TILE;
	const int64_t alignedPackMBlocks = CeilDiv(m, alignedPackAxisTile);
	const int64_t alignedPackNBlocks = CeilDiv(n, alignedPackAxisTile);
	const bool useExactPackedATiling = usePackedTransposedALongM && !transposeX2 &&
		m % alignedPackAxisTile == 0 && alignedPackMBlocks <= coreNum &&
		alignedPackMBlocks * MIN_PACKED_AXIS_CORE_UTIL_DEN >=
			coreNum * MIN_PACKED_AXIS_CORE_UTIL_NUM;
	const bool useExactPackedBTiling = usePackedRowMajorBLongN &&
		n % alignedPackAxisTile == 0 && alignedPackNBlocks <= coreNum &&
		alignedPackNBlocks * MIN_PACKED_AXIS_CORE_UTIL_DEN >=
			coreNum * MIN_PACKED_AXIS_CORE_UTIL_NUM;
	const int64_t compactAxisTilingM = useExactPackedATiling ? alignedPackAxisTile :
		(usePackedATransposedBPanelTiling ? packedATransposedBPanelTilingM : defaultCompactAxisTilingM);
	const int64_t defaultCompactAxisTilingN = static_cast<int64_t>(AlignUp(
		static_cast<uint64_t>(n > AXIS_API_LIMIT ? CeilDiv(n, coreNum) : n), compactAxisNAlignment));
	const int64_t directTransposedBPanelCount = CeilDiv(n, COMPACT_OUTPUT_PANEL_N);
	const int64_t directTransposedBPanelsPerCore = CeilDiv(directTransposedBPanelCount, coreNum);
	const int64_t directTransposedBTile = directTransposedBPanelsPerCore * COMPACT_OUTPUT_PANEL_N;
	const int64_t directTransposedBBlocks = CeilDiv(n, directTransposedBTile);
	const bool streamDirectTransposedB = useCompactLongAxis && !transposeX1 && transposeX2 &&
		m <= 64 && m % 16 == 0 && k1 <= 512 && k1 % 32 == 0 && n % 256 == 0;
	// The streamed MMAD path publishes every 256 columns and already handles
	// a final partial core block. Schedule those tiles over all Cube workers.
	const int64_t streamedTransposedBTile = CeilDiv(CeilDiv(n, 256L), coreNum) * 256;
	const int64_t streamedTransposedBBlocks = CeilDiv(n, streamedTransposedBTile);
	const bool useBalancedTransposedBTiling = streamDirectTransposedB &&
		streamedTransposedBTile <= AXIS_API_LIMIT && streamedTransposedBBlocks <= coreNum &&
		streamedTransposedBBlocks * MIN_PACKED_AXIS_CORE_UTIL_DEN >=
			coreNum * MIN_PACKED_AXIS_CORE_UTIL_NUM;
	const bool useExactDirectTransposedBPanelTiling = useCompactLongAxis && !transposeX1 && transposeX2 &&
		k1 * COMPACT_OUTPUT_PANEL_N <= static_cast<int64_t>(PACKED_B_PER_PANEL_LIMIT) &&
		n % COMPACT_OUTPUT_PANEL_N == 0 && n % directTransposedBTile == 0 &&
		directTransposedBTile <= AXIS_API_LIMIT && directTransposedBBlocks <= coreNum &&
		directTransposedBBlocks * MIN_PACKED_AXIS_CORE_UTIL_DEN >=
			coreNum * MIN_PACKED_AXIS_CORE_UTIL_NUM;
	const int64_t compactAxisTilingN = useExactPackedBTiling ? alignedPackAxisTile :
		(useBalancedTransposedBTiling ? streamedTransposedBTile :
			(useExactDirectTransposedBPanelTiling ? directTransposedBTile : defaultCompactAxisTilingN));
	const int64_t matmulTilingM = useL1ResidentLongAxis ? l1ResidentTilingM :
		(useCompactLongAxis ? compactAxisTilingM :
			(compactMForTiling ? std::min(m, COMPACT_M_TILING_SIZE) : m));
	const int64_t matmulTilingN = useL1ResidentLongAxis ? l1ResidentTilingN :
		(useCompactLongAxis ? compactAxisTilingN :
			(compactNForTiling ? std::min(n, COMPACT_M_TILING_SIZE) : n));
	const bool useSingleColumnAivOnly = !transposeX1 && !transposeX2 && n == 1 &&
		k1 > AXIS_API_LIMIT && aivCoreNum > 0 && m >= aivCoreNum;
	const int64_t schedulingCoreNum = useSingleColumnAivOnly ? aivCoreNum : coreNum;
	const ge::graphStatus matmulTilingStatus = useL1ResidentLongAxis ?
		GetL1ResidentMatmulTiling(context, ascendcPlatform, matmulTilingM, matmulTilingN, k1,
			transposeX1, transposeX2, tiling.matmulTiling) :
		GetMatmulTiling(context, ascendcPlatform, matmulTilingM, matmulTilingN, k1,
			transposeX1, transposeX2, tiling.matmulTiling);
	OP_CHECK_IF(
		matmulTilingStatus != ge::GRAPH_SUCCESS,
		OP_LOGE(context, "GetMatmulTiling error"),
		return ge::GRAPH_FAILED);
	const bool rowMajorLargeK = !transposeX1 && !transposeX2 && k1 > 65535;
	const bool transBLargeK = transposeX2 && k1 > 65535;
	const bool transALargeK = transposeX1 && !transposeX2 && k1 > 65535;
	if (rowMajorLargeK && n == 1) {
		tiling.matmulTiling.baseM =
			std::min<int32_t>(tiling.matmulTiling.baseM, SINGLE_COLUMN_VECTOR_BASE_M_CAP);
	}
	if (!useL1ResidentLongAxis && !transposeX1 && !transposeX2 && n > 65535 && k1 <= 1024) {
		const int32_t targetM = (m >= LARGE_N_REUSE_M_TILE && k1 >= 512) ?
			LARGE_N_REUSE_M_TILE : LARGE_N_ROW_MAJOR_M_TILE;
		tiling.matmulTiling.baseM =
			std::min<int32_t>(tiling.matmulTiling.baseM, targetM);
		// CATLASS L0 guard: only enlarge baseN when L0B=K*N*2<=64K and L0C=M*N*4<=128K still hold.
		const int64_t curBaseK = static_cast<int64_t>(tiling.matmulTiling.baseK);
		const int64_t curBaseM = static_cast<int64_t>(tiling.matmulTiling.baseM);
		const int64_t targetN = static_cast<int64_t>(LARGE_N_DIRECT_N_TILE);
		const bool l0bFits =
			curBaseK <= 0 || curBaseK * targetN * 2 <= 64 * 1024;
		const bool l0cFits =
			curBaseM <= 0 || curBaseM * targetN * 4 <= 128 * 1024;
		if (l0bFits && l0cFits) {
			tiling.matmulTiling.baseN =
				std::max<int32_t>(tiling.matmulTiling.baseN, LARGE_N_DIRECT_N_TILE);
		}
	}
	if (!useL1ResidentLongAxis && !useCompactLongAxis && transposeX1 && m > 65535 && k1 <= 1024 && n <= 64 &&
		!useVectorLargeM) {
		const int32_t targetM = transposeX2 ? LARGE_M_SMALL_N_TRANS_B_M_TILE : LARGE_M_SMALL_N_M_TILE;
		// CATLASS L0 capacity guard for int8 double-buffer: L0A=M*K*2<=64K, L0C=M*N*4<=128K.
		// Only enlarge baseM when the enlarged tile still fits L0A/L0C with current baseK/baseN.
		const int64_t curBaseK = static_cast<int64_t>(tiling.matmulTiling.baseK);
		const int64_t curBaseN = static_cast<int64_t>(tiling.matmulTiling.baseN);
		const bool l0aFits =
			curBaseK <= 0 || static_cast<int64_t>(targetM) * curBaseK * 2 <= 64 * 1024;
		const bool l0cFits =
			curBaseN <= 0 || static_cast<int64_t>(targetM) * curBaseN * 4 <= 128 * 1024;
		if (l0aFits && l0cFits) {
			tiling.matmulTiling.baseM = std::max<int32_t>(tiling.matmulTiling.baseM, targetM);
		}
	}
	if (!useL1ResidentLongAxis && !useCompactLongAxis && transposeX1 && m > 65535 && k1 <= 1024 && n > 64 &&
		n <= 128) {
		const int64_t curBaseK = static_cast<int64_t>(tiling.matmulTiling.baseK);
		const int64_t curBaseN = static_cast<int64_t>(tiling.matmulTiling.baseN);
		const int64_t targetM = static_cast<int64_t>(LARGE_M_WIDE_N_M_TILE);
		const bool l0aFits =
			curBaseK <= 0 || targetM * curBaseK * 2 <= 64 * 1024;
		const bool l0cFits =
			curBaseN <= 0 || targetM * curBaseN * 4 <= 128 * 1024;
		if (l0aFits && l0cFits) {
			tiling.matmulTiling.baseM = std::max<int32_t>(tiling.matmulTiling.baseM, LARGE_M_WIDE_N_M_TILE);
		}
	}
	int32_t singleCoreM = tiling.matmulTiling.baseM;
	const bool transBOriginalStrideCube = !transposeX1 && transposeX2 && k1 > 65535 &&
		m >= TRANS_B_LARGE_K_N_TILE && n >= TRANS_B_LARGE_K_N_TILE;
	if (transBOriginalStrideCube) {
		const int64_t nBlockNum = CeilDiv(n, static_cast<int64_t>(TRANS_B_LARGE_K_N_TILE));
		const int64_t mGroups = std::max<int64_t>(1, coreNum / nBlockNum);
		singleCoreM = static_cast<int32_t>(std::min<int64_t>(singleCoreM, CeilDiv(m, mGroups)));
	} else if (rowMajorLargeK) {
		if (m >= ROW_MAJOR_WIDE_M_START && m <= ROW_MAJOR_WIDE_M_LIMIT &&
			n >= ROW_MAJOR_WIDE_N_START) {
			const int64_t nBlockNum = CeilDiv(n, static_cast<int64_t>(ROW_MAJOR_WIDE_N_TILE));
			const int64_t mGroups = std::max<int64_t>(1, coreNum / nBlockNum);
			singleCoreM = static_cast<int32_t>(std::min<int64_t>(singleCoreM, CeilDiv(m, mGroups)));
		} else if (m >= ROW_MAJOR_TALL_M_START && n > ROW_MAJOR_TALL_N_START &&
			n <= ROW_MAJOR_TALL_N_LIMIT) {
			const int64_t mGroups = std::max<int64_t>(1, coreNum / 2);
			singleCoreM = static_cast<int32_t>(std::min<int64_t>(singleCoreM, CeilDiv(m, mGroups)));
		} else {
			const int64_t nBlockNum = CeilDiv(n, static_cast<int64_t>(tiling.matmulTiling.baseN));
			singleCoreM = SelectWaveTile(m, nBlockNum, schedulingCoreNum, singleCoreM);
		}
	}
	if (!useL1ResidentLongAxis && transposeX1 && m > 65535 && k1 <= 1024) {
		const int32_t targetSingleM = n <= 32 ? LARGE_M_SMALL_N_SINGLE_M_TILE :
			LARGE_M_WIDE_N_SINGLE_M_TILE;
		singleCoreM = std::max<int32_t>(singleCoreM, targetSingleM);
	}
	tiling.matmulTiling.singleCoreM = singleCoreM;
	int32_t singleCoreN = tiling.matmulTiling.baseN;
	if (transBOriginalStrideCube) {
		singleCoreN = std::min<int32_t>(singleCoreN, TRANS_B_LARGE_K_N_TILE);
	} else if (transBLargeK) {
		const int64_t mBlockNum = CeilDiv(m, static_cast<int64_t>(singleCoreM));
		singleCoreN = SelectWaveTile(n, mBlockNum, coreNum, singleCoreN);
	}
	if (rowMajorLargeK && m >= ROW_MAJOR_WIDE_M_START && m <= ROW_MAJOR_WIDE_M_LIMIT &&
		n >= ROW_MAJOR_WIDE_N_START) {
		singleCoreN = std::min<int32_t>(singleCoreN, ROW_MAJOR_WIDE_N_TILE);
	}
	if (!useL1ResidentLongAxis && !transposeX1 && !transposeX2 && n > 65535 && m >= LARGE_N_REUSE_M_TILE && k1 >= 512 &&
		k1 <= 1024) {
		singleCoreN = std::max<int32_t>(singleCoreN, LARGE_N_REUSE_SINGLE_N_TILE);
	}
	if (useCompactLongAxis) {
		if (m > AXIS_API_LIMIT) {
			singleCoreM = static_cast<int32_t>(compactAxisTilingM);
			singleCoreN = static_cast<int32_t>(AlignUp(static_cast<uint64_t>(n), 16UL));
		} else {
			singleCoreM = static_cast<int32_t>(AlignUp(static_cast<uint64_t>(m), 16UL));
			singleCoreN = static_cast<int32_t>(compactAxisTilingN);
		}
	}
	if (useL1ResidentLongAxis) {
		singleCoreM = static_cast<int32_t>(l1ResidentTilingM);
		singleCoreN = static_cast<int32_t>(l1ResidentTilingN);
	}
	tiling.matmulTiling.singleCoreN = singleCoreN;
	tiling.matmulTiling.singleCoreM = singleCoreM;
	if (useCompactLongAxis) {
		const int64_t compactMBlocks = CeilDiv(m, static_cast<int64_t>(singleCoreM));
		const int64_t compactNBlocks = CeilDiv(n, static_cast<int64_t>(singleCoreN));
		const int64_t compactTaskBlocks = compactMBlocks * compactNBlocks;
		OP_CHECK_IF(
			compactTaskBlocks > coreNum,
			OP_LOGE(context, "compact long-axis tiling exceeds physical core count"),
			return ge::GRAPH_FAILED);
		tiling.matmulTiling.M = static_cast<int32_t>(compactMBlocks * singleCoreM);
		tiling.matmulTiling.N = static_cast<int32_t>(compactNBlocks * singleCoreN);
		tiling.matmulTiling.Ka = static_cast<int32_t>(k1);
		tiling.matmulTiling.Kb = static_cast<int32_t>(k1);
		tiling.matmulTiling.usedCoreNum = static_cast<int32_t>(compactTaskBlocks);
	}

	const int64_t shortAxis = std::min(m, n);
	const int64_t longAxis = std::max(m, n);

	bool useSplitKLargeK = false;
	bool usePackedASplitK = false;
	const bool splitKOutputSupported = rowMajorLargeK ?
		(m > 0 && n > 0 && n % COL_TILE == 0) :
		(m >= CUBE_MIN_AXIS && n >= CUBE_MIN_AXIS);
	if ((rowMajorLargeK || transBLargeK || transALargeK) &&
		splitKOutputSupported && m <= 65535 && n <= 65535) {
		const int64_t normalMBlocks = CeilDiv(m, static_cast<int64_t>(singleCoreM));
		const int64_t normalNBlocks = CeilDiv(n, static_cast<int64_t>(singleCoreN));
		const int64_t normalOutputBlocks = normalMBlocks * normalNBlocks;
		const int64_t minimumKSplits = CeilDiv(k1, LARGE_K_CHUNK_LIMIT);
		const int64_t splitNBlocks = CeilDiv(n, static_cast<int64_t>(tiling.matmulTiling.baseN));
		const bool skewedOutput = longAxis >= shortAxis * SKEWED_ASPECT_RATIO;
		const bool l0cResidentOutput = m * n * static_cast<int64_t>(sizeof(int32_t)) <=
			SPLIT_K_L0C_CAPACITY_BYTES;
		const bool searchKDominantSplit = skewedOutput || l0cResidentOutput;
		const int64_t outputPartialBytes = m * n * static_cast<int64_t>(sizeof(int32_t));
		const int64_t reducedSplitKTaskBudget = std::max<int64_t>(
			1, coreNum * REDUCED_SPLIT_K_CORE_UTIL_NUM / REDUCED_SPLIT_K_CORE_UTIL_DEN);
		const bool reduceTransASyncFanout = transALargeK && l0cResidentOutput &&
			outputPartialBytes <= SPLIT_K_L0C_CAPACITY_BYTES / 8;
		const bool reducePackedAPanelFanout = rowMajorLargeK &&
			m >= CUBE_MIN_AXIS && n >= CUBE_MIN_AXIS && l0cResidentOutput &&
			outputPartialBytes <= SPLIT_K_L0C_CAPACITY_BYTES / 2 &&
			CeilDiv(k1, reducedSplitKTaskBudget) <= SPLIT_K_MTE2_K_TARGET;
		const bool reducePackedBPanelFanout = transposeX1 && transposeX2 && l0cResidentOutput &&
			outputPartialBytes <= SPLIT_K_L0C_CAPACITY_BYTES / 4;
		const bool exactReducedSplitK = l0cResidentOutput &&
			!transposeX2 && m <= 128 && n <= 128 && n % 32 == 0 &&
			reducedSplitKTaskBudget < coreNum &&
			k1 % (reducedSplitKTaskBudget * 1024) == 0 &&
			k1 % (coreNum * 512) != 0 &&
			(k1 / reducedSplitKTaskBudget) <= 8192;
		const bool reduceSyncFanout = reduceTransASyncFanout ||
			reducePackedAPanelFanout || reducePackedBPanelFanout || exactReducedSplitK;
		const int64_t maxTaskBlocks = reduceSyncFanout ?
			reducedSplitKTaskBudget :
			coreNum;
		const int64_t maximumKSplits = searchKDominantSplit ? maxTaskBlocks : minimumKSplits;
		int64_t selectedKSplits = 0;
		int64_t selectedSingleM = 0;
		int64_t selectedSingleN = 0;
		int64_t selectedTaskBlocks = 0;
		int64_t selectedInputWork = LLONG_MAX;
		if (searchKDominantSplit) {
			const int64_t maxSingleM = MAX_SKEWED_OUTPUT_TILE;
			const int64_t maxSingleN = MAX_SKEWED_OUTPUT_TILE;
			for (int64_t kSplits = minimumKSplits; kSplits <= maximumKSplits; ++kSplits) {
				const int64_t maxOutputBlocks = maxTaskBlocks / kSplits;
				for (int64_t mBlockBudget = 1; mBlockBudget <= maxOutputBlocks; ++mBlockBudget) {
					const int64_t candidateSingleM = static_cast<int64_t>(AlignUp(
						static_cast<uint64_t>(CeilDiv(m, mBlockBudget)), 16UL));
					if (candidateSingleM > maxSingleM) {
						continue;
					}
					const int64_t candidateMBlocks = CeilDiv(m, candidateSingleM);
					for (int64_t nBlockBudget = 1; nBlockBudget <= maxOutputBlocks; ++nBlockBudget) {
						const int64_t candidateSingleN = static_cast<int64_t>(AlignUp(
							static_cast<uint64_t>(CeilDiv(n, nBlockBudget)), 16UL));
						if (candidateSingleN > maxSingleN) {
							continue;
						}
						const int64_t candidateNBlocks = CeilDiv(n, candidateSingleN);
						const int64_t candidateOutputBlocks = candidateMBlocks * candidateNBlocks;
						const int64_t candidateTaskBlocks = candidateOutputBlocks * kSplits;
						if (candidateTaskBlocks > maxTaskBlocks || candidateTaskBlocks * 5 < coreNum * 4) {
							continue;
						}
						const int64_t candidateKTile = static_cast<int64_t>(AlignUp(
							static_cast<uint64_t>(CeilDiv(k1, kSplits)), 32UL));
						// CATLASS capacity guard: L0C per-core output partial = M*N*4 <= 128K.
						// Large-K K-slabs stream via packed workspace, so no L1 slab guard here.
						if (candidateSingleM * candidateSingleN * 4 > 128 * 1024) {
							continue;
						}
						// Packed-A reality check: the packed K stride is 512B-aligned, so model
						// the effective slab grid and skip tiny tails (<50%) that would idle
						// a full Matmul call + sync for a sliver of K. Direct (non-packed)
						// families keep the 32B-granularity accounting below.
						if (rowMajorLargeK && m >= CUBE_MIN_AXIS && n >= CUBE_MIN_AXIS &&
							minimumKSplits >= 2) {
							const int64_t packedKTile = static_cast<int64_t>(AlignUp(
								static_cast<uint64_t>(CeilDiv(k1, kSplits)), PACKED_A_K_STRIDE_ALIGN));
							if (packedKTile > 0) {
								const int64_t packedKBlocks = CeilDiv(k1, packedKTile);
								const int64_t packedKTail = k1 - (packedKBlocks - 1) * packedKTile;
								if (packedKTail * 2 < packedKTile) {
									continue;
								}
							}
						}
						const int64_t candidateInputWork =
							(candidateSingleM + candidateSingleN) * candidateKTile;
						if (candidateInputWork < selectedInputWork ||
							(candidateInputWork == selectedInputWork && candidateTaskBlocks > selectedTaskBlocks)) {
							selectedKSplits = kSplits;
							selectedSingleM = candidateSingleM;
							selectedSingleN = candidateSingleN;
							selectedTaskBlocks = candidateTaskBlocks;
							selectedInputWork = candidateInputWork;
						}
					}
				}
			}
		} else {
			const int64_t maxOutputBlocks = coreNum / minimumKSplits;
			if (maxOutputBlocks >= splitNBlocks) {
				const int64_t mBlockBudget = maxOutputBlocks / splitNBlocks;
				const int64_t candidateSingleM = static_cast<int64_t>(AlignUp(
					static_cast<uint64_t>(CeilDiv(m, mBlockBudget)), 16UL));
				const int64_t candidateOutputBlocks = CeilDiv(m, candidateSingleM) * splitNBlocks;
				const int64_t candidateTaskBlocks = candidateOutputBlocks * minimumKSplits;
				if (candidateSingleM <= tiling.matmulTiling.baseM && candidateTaskBlocks <= coreNum) {
					selectedKSplits = minimumKSplits;
					selectedSingleM = candidateSingleM;
					selectedSingleN = tiling.matmulTiling.baseN;
					selectedTaskBlocks = candidateTaskBlocks;
				}
			}
		}
		const bool improvesWaveCount = selectedTaskBlocks * 2 >= normalOutputBlocks * 3;
		const bool improvesSkewedReuse = skewedOutput && selectedTaskBlocks * 5 >= coreNum * 4;
		const bool improvesResidentOutputReuse = l0cResidentOutput &&
			CeilDiv(k1, coreNum) <= SPLIT_K_MTE2_K_TARGET && selectedTaskBlocks * 5 >= coreNum * 4;
		const bool improvesTransposeStrideReuse = transposeX2 && l0cResidentOutput &&
			selectedTaskBlocks * 5 >= coreNum * 4;
		const bool packedASplitRemovesOriginalStride = !transposeX1 && k1 > 65535 && minimumKSplits >= 2 &&
			m >= CUBE_MIN_AXIS && n >= CUBE_MIN_AXIS && selectedTaskBlocks * 5 >= coreNum * 4;
		if (selectedKSplits > 1 &&
			(packedASplitRemovesOriginalStride || improvesWaveCount || improvesSkewedReuse || improvesResidentOutputReuse ||
				improvesTransposeStrideReuse)) {
			const bool selectedUsesPackedA = packedASplitRemovesOriginalStride;
			// Packed A is read by Cube as a 2D GM matrix.  Keeping its physical
			// K stride 512B aligned preserves an aligned row start for each MTE2
			// fetch while the logical K tail remains controlled by curK.
			const uint64_t singleKAlign = selectedUsesPackedA ? PACKED_A_K_STRIDE_ALIGN : 32UL;
			const int64_t selectedSingleK = static_cast<int64_t>(AlignUp(
				static_cast<uint64_t>(CeilDiv(k1, selectedKSplits)), singleKAlign));
			const int64_t actualSingleM = std::min(selectedSingleM, m);
			const int64_t actualSingleN = std::min(selectedSingleN, n);
			AscendC::tiling::TCubeTiling splitTiling;
			ge::graphStatus splitStatus = GetMatmulTiling(context, ascendcPlatform, actualSingleM,
				actualSingleN, selectedSingleK, transposeX1, transposeX2, splitTiling);
			OP_CHECK_IF(
				splitStatus != ge::GRAPH_SUCCESS,
				OP_LOGE(context, "Get split-K matmul tiling error"),
				return ge::GRAPH_FAILED);
			tiling.matmulTiling = splitTiling;
			singleCoreM = static_cast<int32_t>(actualSingleM);
			singleCoreN = static_cast<int32_t>(actualSingleN);
			tiling.matmulTiling.singleCoreM = singleCoreM;
			tiling.matmulTiling.singleCoreN = singleCoreN;
			tiling.matmulTiling.singleCoreK = static_cast<int32_t>(selectedSingleK);
			useSplitKLargeK = true;
			usePackedASplitK = selectedUsesPackedA;
		}
	}

	if (usePackedASplitK && !transposeX1 && !transposeX2 && m <= 128 &&
		n > 128 && n <= 256 && n % 8 == 0 && n % 32 != 0 &&
		tiling.matmulTiling.singleCoreM == m && tiling.matmulTiling.singleCoreN == n) {
		const int64_t balancedK = static_cast<int64_t>(AlignUp(
			static_cast<uint64_t>(CeilDiv(k1, coreNum)), 512UL));
		if (balancedK >= 2048 && balancedK <= 8192) {
			tiling.matmulTiling.singleCoreK = static_cast<int32_t>(balancedK);
		}
	}
	const int64_t mBlockNum = CeilDiv(m, static_cast<int64_t>(tiling.matmulTiling.singleCoreM));
	const int64_t nBlockNum = CeilDiv(n, static_cast<int64_t>(tiling.matmulTiling.singleCoreN));
	const int64_t kBlockNum = useSplitKLargeK ?
		CeilDiv(k1, static_cast<int64_t>(tiling.matmulTiling.singleCoreK)) : 1;
	const int64_t taskBlockNum = std::max<int64_t>(1, mBlockNum * nBlockNum * kBlockNum);
	const uint32_t blockDim = static_cast<uint32_t>(std::min(schedulingCoreNum, taskBlockNum));
	// The existing full packed-B panel pipeline publishes two panels first,
	// then waits for C-ready(i) before producing panel i+2.  Exact full blocks
	// can therefore reuse two GM panel slots without changing the flag graph.
	const uint64_t packedBBytesPerBlock =
		static_cast<uint64_t>(singleCoreN) * static_cast<uint64_t>(k1);
	const bool usePackedBPanelRing = useCompactLongAxis && usePackedRowMajorBLongN &&
		!transposeX1 && !transposeX2 &&
		m % 16 == 0 && n % DATA_COPY_BLOCK_BYTES == 0 && k1 % DATA_COPY_BLOCK_BYTES == 0 &&
		m <= COMPACT_AXIS_SHORT_LIMIT && k1 <= COMPACT_AXIS_K_LIMIT &&
		singleCoreN % DATA_COPY_BLOCK_BYTES == 0 &&
		n / DATA_COPY_BLOCK_BYTES <= DATA_COPY_MAX_GAP_BLOCKS &&
		static_cast<uint64_t>(n) * static_cast<uint64_t>(k1) <= PACKED_LONG_AXIS_INPUT_LIMIT &&
		static_cast<int64_t>(blockDim) * MIN_PACKED_AXIS_CORE_UTIL_DEN <=
			PHYSICAL_AIC_CORE_NUM * MIN_PACKED_AXIS_CORE_UTIL_NUM &&
		singleCoreN >= 3 * ALIGNED_PACK_B_OUTPUT_PANEL_N &&
		singleCoreN % ALIGNED_PACK_B_OUTPUT_PANEL_N == 0 &&
		n % static_cast<int64_t>(singleCoreN) == 0 &&
		packedBBytesPerBlock >= 4UL * 1024UL * 1024UL;
	const bool useNarrowPaddedTransASplitK = useSplitKLargeK && transposeX1 && !transposeX2 &&
		!usePackedASplitK && mBlockNum == 1 && nBlockNum == 1 &&
		taskBlockNum == kBlockNum && static_cast<int64_t>(blockDim) == kBlockNum &&
		(m == NARROW_PAD_INPUT_MIN_BYTES || n == NARROW_PAD_INPUT_MIN_BYTES);
	const bool useAlignedFirstPartialTransASplitK = useSplitKLargeK && transposeX1 && !transposeX2 &&
		!usePackedASplitK && mBlockNum == 1 && nBlockNum == 1 &&
		m % CUBE_MIN_AXIS == 0 && n % CUBE_MIN_AXIS == 0 &&
		tiling.matmulTiling.singleCoreK <= FIRST_PARTIAL_K_TILE_LIMIT;
	tiling.matmulTiling.usedCoreNum = static_cast<int32_t>(blockDim);
	const uint64_t alignedTransposedBN = AlignUp(static_cast<uint64_t>(n), 32UL);
	const bool padTransposedBPanelN = useSplitKLargeK && transposeX1 && transposeX2 &&
		n == singleCoreN && n % 16 == 0 && n % DATA_COPY_BLOCK_BYTES != 0 && n <= 256 &&
		static_cast<uint64_t>(kBlockNum) * alignedTransposedBN *
			static_cast<uint64_t>(tiling.matmulTiling.singleCoreK) <= PACKED_B_WORKSPACE_LIMIT;
	const uint64_t packedBPanelN = padTransposedBPanelN ? alignedTransposedBN :
		static_cast<uint64_t>(tiling.matmulTiling.singleCoreN);
	const uint64_t packedBPanelWorkspace = useSplitKLargeK && transposeX1 && transposeX2 ? AlignUp(
		packedBPanelN *
			static_cast<uint64_t>(tiling.matmulTiling.singleCoreK),
		PACKED_WORKSPACE_ALIGN) : 0UL;
	const uint64_t packedBPanelCount = useSplitKLargeK ?
		static_cast<uint64_t>(nBlockNum) * static_cast<uint64_t>(kBlockNum) : 0UL;
	const bool packedBWorkspaceFits = packedBPanelWorkspace > 0 &&
		packedBPanelWorkspace <= PACKED_B_PER_PANEL_LIMIT &&
		packedBPanelCount <= PACKED_B_WORKSPACE_LIMIT / packedBPanelWorkspace;
	const uint64_t packedBWorkspace = packedBWorkspaceFits ?
		packedBPanelWorkspace * packedBPanelCount : 0UL;
	const bool usePackedBSplitK = packedBWorkspaceFits && transposeX1 && transposeX2 &&
		taskBlockNum <= coreNum && packedBWorkspace <= PACKED_B_WORKSPACE_LIMIT;
	const uint64_t matmulWorkspacePerCore = AlignUp(
		static_cast<uint64_t>(std::max(tiling.matmulTiling.singleCoreM, tiling.matmulTiling.baseM)) *
			static_cast<uint64_t>(std::max(tiling.matmulTiling.singleCoreN, tiling.matmulTiling.baseN)) *
			sizeof(int32_t),
		32UL);
	const uint64_t aCompactWorkspacePerCore =
		AlignUp(AlignUp(static_cast<uint64_t>(tiling.matmulTiling.baseM), 32UL) * A_COMPACT_K_STEP *
			sizeof(int8_t), 32UL);
	const uint64_t cWorkspacePerCore = matmulWorkspacePerCore;
	const uint64_t workspacePerCore = matmulWorkspacePerCore + cWorkspacePerCore + aCompactWorkspacePerCore;
	const uint64_t normalUserWorkspace =
		workspacePerCore * static_cast<uint64_t>(std::max(1, tiling.matmulTiling.usedCoreNum));
	const uint64_t packedAWorkspace = usePackedASplitK ? AlignUp(
		static_cast<uint64_t>(m) * static_cast<uint64_t>(kBlockNum) *
			static_cast<uint64_t>(tiling.matmulTiling.singleCoreK),
		PACKED_WORKSPACE_ALIGN) : 0UL;
	// A row-major B with a partial DMA block is first copied to a 64-byte
	// pitch. Bound the extra workspace and retain the direct-input fallback.
	const uint64_t paddedRowMajorBStride = n <= 64 ? 64UL : (n <= 128 ? 128UL :
		(n % 8 == 0 ? AlignUp(static_cast<uint64_t>(n), 32UL) : 256UL));
	const bool usePaddedRowMajorB = usePackedASplitK && !transposeX2 &&
		n % DATA_COPY_BLOCK_BYTES != 0 && n <= MAX_SKEWED_OUTPUT_TILE &&
		n == tiling.matmulTiling.singleCoreN &&
		static_cast<uint64_t>(k1) * paddedRowMajorBStride <= PACKED_B_WORKSPACE_LIMIT;
	const uint64_t nzStageBBytes = AlignUp(static_cast<uint64_t>(kBlockNum) *
		static_cast<uint64_t>(tiling.matmulTiling.singleCoreK) * paddedRowMajorBStride,
		PACKED_WORKSPACE_ALIGN);
	const bool useNzStageB = usePaddedRowMajorB && !transposeX1 && !transposeX2 &&
		m <= 128 && n > 128 && n % 8 == 0 && n % 32 != 0 &&
		mBlockNum == 1 && nBlockNum == 1 && taskBlockNum == kBlockNum &&
		kBlockNum == blockDim && blockDim <= 20 &&
		tiling.matmulTiling.singleCoreK >= 2048 && tiling.matmulTiling.singleCoreK <= 8192 &&
		tiling.matmulTiling.singleCoreK % 32 == 0 &&
		nzStageBBytes <= PACKED_B_WORKSPACE_LIMIT;
	uint64_t splitKOutputStride = usePaddedRowMajorB ?
		(n > 128 ? 256UL : paddedRowMajorBStride) :
		(usePackedBSplitK && padTransposedBPanelN ? alignedTransposedBN : static_cast<uint64_t>(n));
	const bool rawPartialGeometry = mBlockNum == 1 && nBlockNum == 1 && kBlockNum == blockDim &&
		blockDim <= 20 && m <= 128 && n <= 128 && m % 32 == 0 && n % 32 == 0 &&
		k1 % 32 == 0 && tiling.matmulTiling.singleCoreK % 32 == 0 &&
		tiling.matmulTiling.singleCoreK <= 65535;
	const bool useSeparateRawPartials = useSplitKLargeK && rawPartialGeometry &&
		((usePackedASplitK && !transposeX1 && !transposeX2) ||
			(transposeX1 && !transposeX2 && !usePackedASplitK &&
				!useNarrowPaddedTransASplitK && !useAlignedFirstPartialTransASplitK));
	const bool usePrivateGatherPartials = usePaddedRowMajorB && !transposeX1 && !transposeX2 &&
		m > 128 && m <= 256 && n <= 128 && n % 8 == 0 &&
		mBlockNum == 1 && nBlockNum == 1 && taskBlockNum == kBlockNum &&
		kBlockNum == blockDim && blockDim <= 20 &&
		tiling.matmulTiling.singleCoreK >= 4096 && tiling.matmulTiling.singleCoreK <= 8192 &&
		tiling.matmulTiling.singleCoreK % 32 == 0;
	const bool usePrivatePackedPartials = useNzStageB || usePrivateGatherPartials;
	const uint64_t partialPlanes = useSeparateRawPartials || usePrivatePackedPartials ?
		static_cast<uint64_t>(kBlockNum) : 1UL;
	if (useSeparateRawPartials && usePackedASplitK && !transposeX1 && !transposeX2 &&
		n > 64 && n <= 128) { splitKOutputStride = 128UL; }
	const uint64_t splitKOutputWorkspace = useSplitKLargeK ? AlignUp(
		static_cast<uint64_t>(m) * splitKOutputStride * partialPlanes * sizeof(int32_t) + 32UL,
		PACKED_WORKSPACE_ALIGN) : 0UL;
	const uint64_t paddedRowMajorBWorkspace = usePaddedRowMajorB ? (useNzStageB ? nzStageBBytes : AlignUp(
		static_cast<uint64_t>(k1) * paddedRowMajorBStride, PACKED_WORKSPACE_ALIGN)) : 0UL;
	// Transposed B has K as its physical row pitch. Compact each K slab to
	// the same aligned pitch already used by packed A, within the pack budget.
	const uint64_t transposedBKSplitBytes = AlignUp(
		static_cast<uint64_t>(n) * static_cast<uint64_t>(kBlockNum) *
			static_cast<uint64_t>(tiling.matmulTiling.singleCoreK), PACKED_WORKSPACE_ALIGN);
	const bool useTransposedBKSplit = usePackedASplitK && transposeX2 &&
		k1 % DATA_COPY_BLOCK_BYTES != 0 && n <= MAX_SKEWED_OUTPUT_TILE &&
		transposedBKSplitBytes <= PACKED_B_WORKSPACE_LIMIT;
	const uint64_t transposedBKSplitWorkspace = useTransposedBKSplit ? transposedBKSplitBytes : 0UL;
	const uint64_t narrowPaddedInputRows = useNarrowPaddedTransASplitK ?
		static_cast<uint64_t>((m == NARROW_PAD_INPUT_MIN_BYTES ? NARROW_PAD_INPUT_ROW_BYTES : 0) +
			(n == NARROW_PAD_INPUT_MIN_BYTES ? NARROW_PAD_INPUT_ROW_BYTES : 0)) : 0UL;
	const uint64_t narrowPaddedInputWorkspace = useNarrowPaddedTransASplitK ? AlignUp(
		static_cast<uint64_t>(kBlockNum) * static_cast<uint64_t>(tiling.matmulTiling.singleCoreK) *
			narrowPaddedInputRows,
		PACKED_WORKSPACE_ALIGN) : 0UL;
	const uint64_t compactAxisMBlocks = useCompactLongAxis ?
		static_cast<uint64_t>(CeilDiv(m, static_cast<int64_t>(singleCoreM))) : 0UL;
	const uint64_t compactAxisNBlocks = useCompactLongAxis ?
		static_cast<uint64_t>(CeilDiv(n, static_cast<int64_t>(singleCoreN))) : 0UL;
	const bool useFullPackedAPanelPipeline = useCompactLongAxis && usePackedTransposedALongM &&
		transposeX1 && !transposeX2 && nBlockNum == 1 &&
		m % static_cast<int64_t>(singleCoreM) == 0 &&
		singleCoreM >= 8 * ALIGNED_PACK_A_OUTPUT_PANEL_M &&
		// Ring allocation must match UseOutputMPanelPipeline and its pack-stream guard.
		singleCoreM <= 30 * ALIGNED_PACK_A_OUTPUT_PANEL_M && singleCoreN <= 256 &&
		static_cast<uint64_t>(singleCoreM) * static_cast<uint64_t>(singleCoreN) *
			sizeof(int32_t) >= 1024UL * 1024UL &&
		static_cast<uint64_t>(k1) * ALIGNED_PACK_A_OUTPUT_PANEL_M >= 4UL * 64UL * 1024UL &&
		singleCoreM % ALIGNED_PACK_A_OUTPUT_PANEL_M == 0 &&
		m % DATA_COPY_BLOCK_BYTES == 0 && singleCoreM % DATA_COPY_BLOCK_BYTES == 0 &&
		m / DATA_COPY_BLOCK_BYTES <= DATA_COPY_MAX_GAP_BLOCKS &&
		static_cast<uint64_t>(singleCoreM) * static_cast<uint64_t>(k1) >= 4UL * 1024UL * 1024UL;
	const bool useFullPackedATransposedBPanelPipeline = useCompactLongAxis &&
		usePackedTransposedALongM && transposeX1 && transposeX2 && nBlockNum == 1 &&
		singleCoreM >= 4 * COMPACT_OUTPUT_PANEL_M &&
		// Ring allocation is valid only when the kernel enters its bounded
		// streaming panel path. Otherwise retain the full-workspace route.
		singleCoreM <= 30 * COMPACT_OUTPUT_PANEL_M &&
		static_cast<uint64_t>(k1) * COMPACT_OUTPUT_PANEL_M >= 4UL * 64UL * 1024UL &&
		singleCoreM % COMPACT_OUTPUT_PANEL_M == 0 &&
		m % COMPACT_OUTPUT_PANEL_M == 0 &&
		compactAxisMBlocks <= static_cast<uint64_t>(coreNum) &&
		compactAxisMBlocks * MIN_PACKED_AXIS_CORE_UTIL_DEN >=
			static_cast<uint64_t>(coreNum) * MIN_PACKED_AXIS_CORE_UTIL_NUM &&
		n == static_cast<int64_t>(singleCoreN) && n <= 128 && n % 16 == 0 &&
		// The prefetched postprocess uses one complete 128 KiB half-panel.
		static_cast<uint64_t>(CeilDiv(COMPACT_OUTPUT_PANEL_M, C_PANEL_PREFETCH_AIV_COUNT)) *
				static_cast<uint64_t>(n) * sizeof(int32_t) == C_PANEL_PREFETCH_PRIMARY_BYTES &&
		m % DATA_COPY_BLOCK_BYTES == 0 && singleCoreM % DATA_COPY_BLOCK_BYTES == 0 &&
		m / DATA_COPY_BLOCK_BYTES <= DATA_COPY_MAX_GAP_BLOCKS &&
		static_cast<uint64_t>(singleCoreM) * static_cast<uint64_t>(k1) >= 2UL * 1024UL * 1024UL;
	const uint64_t compactAxisPackedAStride = useFullPackedAPanelPipeline ?
		static_cast<uint64_t>(PACKED_A_PIPELINE_SLOTS * ALIGNED_PACK_A_OUTPUT_PANEL_M) :
		(useFullPackedATransposedBPanelPipeline ?
			static_cast<uint64_t>(PACKED_A_PIPELINE_SLOTS * COMPACT_OUTPUT_PANEL_M) :
			static_cast<uint64_t>(singleCoreM));
	const uint64_t compactAxisPackedAWorkspace = useCompactLongAxis && transposeX1 && m > AXIS_API_LIMIT ? AlignUp(
		compactAxisMBlocks * compactAxisPackedAStride * static_cast<uint64_t>(k1),
		PACKED_WORKSPACE_ALIGN) : 0UL;
	const uint64_t compactAxisPackedBStride = usePackedBPanelRing ?
		static_cast<uint64_t>(PACKED_B_PANEL_RING_SLOTS * ALIGNED_PACK_B_OUTPUT_PANEL_N) :
		static_cast<uint64_t>(singleCoreN);
	const uint64_t compactAxisPackedBWorkspace = useCompactLongAxis && !transposeX2 && n > AXIS_API_LIMIT ? AlignUp(
		compactAxisNBlocks * compactAxisPackedBStride * static_cast<uint64_t>(k1),
		PACKED_WORKSPACE_ALIGN) : 0UL;
	const uint64_t compactAxisOutputStrideM = useFullPackedATransposedBPanelPipeline ?
		static_cast<uint64_t>(2 * COMPACT_OUTPUT_PANEL_M) : static_cast<uint64_t>(singleCoreM);
	const uint64_t compactAxisOutputWorkspace = useCompactLongAxis ? AlignUp(
		compactAxisMBlocks * compactAxisNBlocks * compactAxisOutputStrideM *
			static_cast<uint64_t>(singleCoreN) * sizeof(int32_t),
		PACKED_WORKSPACE_ALIGN) : 0UL;
	const uint64_t compactAxisWorkspace = compactAxisPackedAWorkspace + compactAxisPackedBWorkspace +
		compactAxisOutputWorkspace;
	const uint64_t l1ResidentOutputWorkspace = useL1ResidentLongAxis ? AlignUp(
		static_cast<uint64_t>(mBlockNum) * static_cast<uint64_t>(nBlockNum) *
			static_cast<uint64_t>(singleCoreM) * static_cast<uint64_t>(singleCoreN) * sizeof(int32_t),
		PACKED_WORKSPACE_ALIGN) : 0UL;
	const uint64_t splitKWorkspace = packedAWorkspace + narrowPaddedInputWorkspace + splitKOutputWorkspace +
		(usePackedBSplitK ? packedBWorkspace : 0UL) + paddedRowMajorBWorkspace + transposedBKSplitWorkspace;
	const uint64_t userWorkspace = std::max(normalUserWorkspace,
		std::max(splitKWorkspace, std::max(compactAxisWorkspace, l1ResidentOutputWorkspace)));
	const size_t workspaceSize = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize() + userWorkspace);
	const bool useAlignedPackedATransfer = useCompactLongAxis && usePackedTransposedALongM &&
		transposeX1 && !transposeX2 && m % DATA_COPY_BLOCK_BYTES == 0 &&
		singleCoreM % DATA_COPY_BLOCK_BYTES == 0 &&
		m / DATA_COPY_BLOCK_BYTES <= DATA_COPY_MAX_GAP_BLOCKS;
	const bool useAlignedPackedBTransfer = useCompactLongAxis && usePackedRowMajorBLongN &&
		!transposeX1 && !transposeX2 && n % DATA_COPY_BLOCK_BYTES == 0 &&
		singleCoreN % DATA_COPY_BLOCK_BYTES == 0 &&
		n / DATA_COPY_BLOCK_BYTES <= DATA_COPY_MAX_GAP_BLOCKS;
	const bool useCompactLongAxisStaticBase = useCompactLongAxis && !transposeX1 && transposeX2 &&
		(useBalancedTransposedBTiling || (tiling.matmulTiling.baseM == 64 &&
			tiling.matmulTiling.baseN == 256 && tiling.matmulTiling.baseK == 128));

	tiling.totalNum = totalNum;
	tiling.blockFactor = CeilDiv(totalNum, static_cast<int64_t>(std::max<uint32_t>(1, blockDim)));
	tiling.ubFactor = COL_TILE;
	tiling.m = m;
	tiling.n = n;
	tiling.k = k1;
	tiling.x1Dim0 = x1Dim0;
	tiling.x1Dim1 = x1Dim1;
	tiling.x2Dim0 = x2Dim0;
	tiling.x2Dim1 = x2Dim1;
	tiling.scaleLen = scaleLen;
	tiling.transposeX1 = transposeX1 ? 1 : 0;
	tiling.transposeX2 = transposeX2 ? 1 : 0;
	tiling.nTileNum = nTileNum;
	tiling.colTile = COL_TILE;
	tiling.workspacePerCore = workspacePerCore;

	QuantBatchMatMulV3TilingData* outputTiling = context->GetTilingData<QuantBatchMatMulV3TilingData>();
	OP_CHECK_NULL_WITH_CONTEXT(context, outputTiling);
	*outputTiling = tiling;

	OP_CHECK_IF(
		SetWorkspaceSize(context, workspaceSize) != ge::GRAPH_SUCCESS,
		OP_LOGE(context, "SetWorkspaceSize error"),
		return ge::GRAPH_FAILED);

	context->SetBlockDim(blockDim);
	// One bounded output tile streams original row-major byte carriers.
	// Retired pack scratch holds independently reduced INT32 K planes.
	if (useSplitKLargeK && !transposeX1 && !transposeX2 &&
		m >= 16 && m <= 256 && n >= 16 && n <= 256 &&
		(m <= 128 || n <= 128) && n % 32 == 0 && k1 % 32 == 0 && k1 / 4 <= 65535 &&
		mBlockNum == 1 && nBlockNum == 1 && kBlockNum == blockDim && blockDim <= 20 &&
		tiling.matmulTiling.usedCoreNum == static_cast<int32_t>(blockDim) &&
		tiling.matmulTiling.singleCoreK > 0 && tiling.matmulTiling.singleCoreK <= 65535 &&
		tiling.matmulTiling.singleCoreK % 32 == 0) {
		const uint64_t rawStride = AlignUp(static_cast<uint64_t>(n), 32UL);
		const uint64_t rawBytes = static_cast<uint64_t>(m) * rawStride * blockDim * sizeof(int32_t);
		if (rawBytes <= userWorkspace) {
			// Separate the smaller L1 B capacity at compile time. This is
			// the same bounded raw split-K domain and workspace contract.
			// These raw entries do not consume the generic colTile field.
			const bool isNarrowRaw = m <= 128 && n <= 64;
			const uint64_t rawInputBytes =
				(static_cast<uint64_t>(m) + static_cast<uint64_t>(n)) * static_cast<uint64_t>(k1);
			tiling.inputL2BypassOffset =
				(isNarrowRaw && rawInputBytes >= 8UL * 1024UL * 1024UL) ? 1UL : 0UL;
			*outputTiling = tiling;
			context->SetTilingKey(isNarrowRaw ?
				GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_48) :
				GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_45));
			return ge::GRAPH_SUCCESS;
		}
	}

	// A single output M-fractal with bounded K can retain A0 and store each
	// N panel contiguously. The scratch holds every padded panel until AIV use.
	if (!transposeX1 && !transposeX2 && m == 16 && n > AXIS_API_LIMIT &&
		n % 16 == 0 && n / 2 <= 65535 && k1 >= 32 && k1 <= 256 && k1 % 32 == 0) {
		const int64_t wideSingleN = CeilDiv(CeilDiv(n, static_cast<int64_t>(512)), coreNum) * 512;
		const int64_t wideWorkers = CeilDiv(n, wideSingleN);
		const uint64_t wideBytes = static_cast<uint64_t>(wideWorkers) * wideSingleN * 16UL * sizeof(int32_t);
		if (wideSingleN <= 65535 && wideSingleN / 512 <= 30 && wideBytes <= userWorkspace) {
			tiling.matmulTiling.singleCoreM = 16;
			tiling.matmulTiling.singleCoreN = static_cast<int32_t>(wideSingleN);
			tiling.matmulTiling.usedCoreNum = static_cast<int32_t>(wideWorkers);
			tiling.inputL2BypassOffset = 0UL;
			*outputTiling = tiling;
			context->SetBlockDim(static_cast<uint32_t>(wideWorkers));
			context->SetTilingKey(GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_41));
			return ge::GRAPH_SUCCESS;
		}
		const int64_t panelSingleN = CeilDiv(CeilDiv(n, static_cast<int64_t>(256)), coreNum) * 256;
		const int64_t panelWorkers = CeilDiv(n, panelSingleN);
		const uint64_t panelBytes = static_cast<uint64_t>(panelWorkers) * panelSingleN * 16UL * sizeof(int32_t);
		if (panelSingleN <= 65535 && panelSingleN / 256 <= 30 && panelBytes <= userWorkspace) {
			tiling.matmulTiling.singleCoreM = 16;
			tiling.matmulTiling.singleCoreN = static_cast<int32_t>(panelSingleN);
			tiling.matmulTiling.usedCoreNum = static_cast<int32_t>(panelWorkers);
			tiling.inputL2BypassOffset = 0UL;
			*outputTiling = tiling;
			context->SetBlockDim(static_cast<uint32_t>(panelWorkers));
			context->SetTilingKey(GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_35));
			return ge::GRAPH_SUCCESS;
		}
	}
	const uint32_t rowSplits = tiling.matmulTiling.usedCoreNum;
	const int64_t rowSingleK = tiling.matmulTiling.singleCoreK;
	const uint64_t rowPlanes = 16UL * static_cast<uint64_t>(n) * rowSplits * sizeof(int32_t);
	if (!transposeX1 && !transposeX2 && m == 1 && n >= 160 && n <= 256 && n % 32 == 0 &&
		k1 > AXIS_API_LIMIT && k1 % 32 == 0 &&
		tiling.matmulTiling.singleCoreM == 1 && tiling.matmulTiling.singleCoreN == n &&
		rowSingleK > 0 && rowSingleK <= 4096 && rowSingleK % 32 == 0 &&
		rowSplits > 0 && rowSplits <= 20 && CeilDiv(k1, rowSingleK) == rowSplits &&
		rowPlanes <= userWorkspace) {
		const uint32_t selectedRowSplits = rowSplits;
		tiling.inputL2BypassOffset = 0UL;
		*outputTiling = tiling;
		context->SetBlockDim(selectedRowSplits);
		context->SetTilingKey(GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_40));
		return ge::GRAPH_SUCCESS;
	}
	if (usePrivatePackedPartials) {
		if (useNzStageB) {
			tiling.inputL2BypassOffset = 0UL;
			*outputTiling = tiling;
		}
		context->SetTilingKey(useNzStageB ?
			GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_46) :
			GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_47));
		return ge::GRAPH_SUCCESS;
	}
	// Separate compiler units for the existing aligned and padded layouts.
	// Their arithmetic, workspaces and producer/consumer protocols are shared
	// with the original MODE8 instances; arbitrary other layouts keep MODE8.
	if (usePackedASplitK && !transposeX1 && !transposeX2 &&
		tiling.matmulTiling.singleCoreM == m && tiling.matmulTiling.singleCoreN == n &&
		tiling.matmulTiling.singleCoreK > 0 && tiling.matmulTiling.singleCoreK % 32 == 0 &&
		tiling.matmulTiling.singleCoreK <= 65535) {
		if (m <= 128 && n > 64 && n <= 128 && m % 32 == 0 && n % 32 == 0 && k1 % 32 == 0) {
			context->SetTilingKey(GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_21));
			return ge::GRAPH_SUCCESS;
		}
		const uint64_t originalPaddedPitch = n <= 64 ? 64UL : (n <= 128 ? 128UL : 256UL);
		if (m <= 256 && n <= 256 && n % 32 != 0 && n % 8 == 0 &&
			static_cast<uint64_t>(k1) * originalPaddedPitch <= 32UL * 1024UL * 1024UL) {
			if (m > 128 && n <= 128) {
				context->SetTilingKey(GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_23));
				return ge::GRAPH_SUCCESS;
			}
		}
	}
	const uint32_t smallStride = static_cast<uint32_t>(AlignUp(n, 32));
	const uint32_t smallWorkers = tiling.matmulTiling.usedCoreNum;
	const uint64_t smallBytes = static_cast<uint64_t>(m) * smallStride * smallWorkers * sizeof(int32_t);
	if (transposeX1 && transposeX2 && m >= 32 && m <= 128 && m % 32 == 0 &&
		n >= 32 && n <= 128 && n % 16 == 0 && k1 > AXIS_API_LIMIT &&
		k1 % 4 == 0 && k1 / 4 <= 65535 &&
		tiling.matmulTiling.singleCoreM == m && tiling.matmulTiling.singleCoreN == n &&
		tiling.matmulTiling.singleCoreK > 0 && tiling.matmulTiling.singleCoreK % 32 == 0 &&
		tiling.matmulTiling.singleCoreK <= 65535 && smallWorkers > 0 && smallWorkers <= 20 &&
		static_cast<uint64_t>(smallWorkers) * 2U * (512U / smallStride) >= static_cast<uint64_t>(m) &&
		CeilDiv(k1, static_cast<int64_t>(tiling.matmulTiling.singleCoreK)) == smallWorkers &&
		smallBytes <= userWorkspace) {
		context->SetTilingKey(GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_38));
		return ge::GRAPH_SUCCESS;
	}
	if (!transposeX1 && !transposeX2 && m >= 32 && m <= 128 && m % 32 == 0 &&
		n > AXIS_API_LIMIT && n % 256 == 0 && n / 4 <= 65535 &&
		k1 >= 32 && k1 <= 1024 && k1 % 32 == 0 && useCompactLongAxis) {
		const int64_t rawSingleN = CeilDiv(n / 256, coreNum) * 256;
		const int64_t rawWorkers = CeilDiv(n, rawSingleN);
		const uint64_t rawBytes = static_cast<uint64_t>(m) * rawSingleN *
			rawWorkers * sizeof(int32_t);
		if (rawSingleN <= 30 * 256 && rawBytes <= userWorkspace) {
			tiling.matmulTiling.singleCoreM = static_cast<int32_t>(m);
			tiling.matmulTiling.singleCoreN = static_cast<int32_t>(rawSingleN);
			tiling.matmulTiling.usedCoreNum = static_cast<int32_t>(rawWorkers);
			*outputTiling = tiling;
			context->SetBlockDim(static_cast<uint32_t>(rawWorkers));
			context->SetTilingKey(GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_37));
			return ge::GRAPH_SUCCESS;
		}
	}
	const auto selectedKey =
		SelectTilingKey(transposeX1, transposeX2, useVectorLargeM, useSplitKLargeK, usePackedASplitK,
			usePackedBSplitK,
			useCompactLongAxis, useCompactLongAxisStaticBase,
			useAlignedPackedATransfer, useAlignedPackedBTransfer,
			useL1ResidentLongAxis, useSingleColumnAivOnly, useNarrowPaddedTransASplitK,
			useAlignedFirstPartialTransASplitK, useFullPackedATransposedBPanelPipeline);
	if (selectedKey == GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_18) &&
		!transposeX1 && transposeX2 && usePackedASplitK && useTransposedBKSplit &&
		m >= 32 && m <= 96 && m % 32 == 0 &&
		n >= 32 && n <= 64 && n % 32 == 0 && k1 % 4 == 0 && k1 % 32 != 0 && k1 / 4 <= 65535 &&
		tiling.matmulTiling.singleCoreM == m && tiling.matmulTiling.singleCoreN == n &&
		tiling.matmulTiling.singleCoreK >= 1024 && tiling.matmulTiling.singleCoreK <= 4096 &&
		tiling.matmulTiling.singleCoreK % 32 == 0 &&
		kBlockNum == blockDim && blockDim <= 20 &&
		tiling.matmulTiling.usedCoreNum == static_cast<int32_t>(blockDim) &&
		static_cast<uint64_t>(blockDim) * (512U / static_cast<uint64_t>(n)) >= static_cast<uint64_t>(m)) {
		// Raw panels no longer use the packed-A 512-byte physical stride.
		// Preserve the existing worker/plane grid while balancing K in 32B units.
		const int64_t balancedK = static_cast<int64_t>(AlignUp(
			static_cast<uint64_t>(CeilDiv(k1, static_cast<int64_t>(blockDim))), 32UL));
		if (balancedK >= 1024 && balancedK <= 4096 &&
			balancedK <= tiling.matmulTiling.singleCoreK &&
			CeilDiv(k1, balancedK) == static_cast<int64_t>(blockDim)) {
			tiling.matmulTiling.singleCoreK = static_cast<int32_t>(balancedK);
			*outputTiling = tiling;
		}
		context->SetTilingKey(GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_44));
		return ge::GRAPH_SUCCESS;
	}
	if (selectedKey == GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_15) &&
		!transposeX1 && transposeX2 && m >= 32 && m <= 64 && m % 32 == 0 &&
		k1 >= 32 && k1 <= 512 && k1 % 32 == 0 && n <= 1024 * 1024 && n % 512 == 0 &&
		tiling.matmulTiling.singleCoreM == m && tiling.matmulTiling.singleCoreN % 512 == 0 &&
		tiling.matmulTiling.singleCoreN <= 30 * 256) {
		context->SetTilingKey(GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_42));
		return ge::GRAPH_SUCCESS;
	}
	if (selectedKey == GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_8) &&
		!transposeX1 && !transposeX2 && m >= 32 && m <= 128 && m % 32 == 0 &&
		(n == 32 || n == 64) && k1 > 131070 && k1 % 32 == 0 && k1 / 4 <= 65535 &&
		tiling.matmulTiling.singleCoreM == m && tiling.matmulTiling.singleCoreN == n &&
		tiling.matmulTiling.singleCoreK % 32 == 0 && kBlockNum == blockDim && blockDim <= 20) {
		context->SetTilingKey(GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_39));
		return ge::GRAPH_SUCCESS;
	}
	if (selectedKey == GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_14) &&
		transposeX1 && !transposeX2 && n == 16 && k1 >= 32 && k1 <= 256 && k1 % 32 == 0 &&
		m > AXIS_API_LIMIT && m % 256 == 0 && m / 2 <= 65535) {
		const int64_t tilesPerWorker = CeilDiv(m / 256, coreNum);
		const int64_t transposeSingleM = tilesPerWorker * 256;
		const int64_t transposeWorkers = CeilDiv(m, transposeSingleM);
		const uint64_t transposeBytes = static_cast<uint64_t>(transposeWorkers) *
			(transposeSingleM * sizeof(int32_t) + k1) * 16UL;
		if (transposeSingleM <= 65535 && transposeBytes <= userWorkspace) {
			tiling.matmulTiling.singleCoreM = static_cast<int32_t>(transposeSingleM);
			tiling.matmulTiling.singleCoreN = 16;
			tiling.matmulTiling.usedCoreNum = static_cast<int32_t>(transposeWorkers);
			*outputTiling = tiling;
			context->SetBlockDim(static_cast<uint32_t>(transposeWorkers));
			context->SetTilingKey(GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_30));
			return ge::GRAPH_SUCCESS;
		}
	}
	if (selectedKey == GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_19) &&
		transposeX1 && transposeX2 && n >= 32 && n <= 64 && n % 32 == 0 &&
		k1 >= 32 && k1 <= 512 && k1 % 32 == 0 &&
		m > AXIS_API_LIMIT && m % 256 == 0 && m / 4 <= 65535) {
		const int64_t tileM = CeilDiv(m / 256, coreNum) * 256;
		const int64_t workers = CeilDiv(m, tileM);
		const uint64_t bytes = static_cast<uint64_t>(workers) *
			(static_cast<uint64_t>(std::max<int64_t>(tileM, 2048)) * n + 2048UL) * sizeof(int32_t);
		if (tileM <= 30 * 256 && bytes <= userWorkspace) {
			tiling.matmulTiling.singleCoreM = static_cast<int32_t>(tileM);
			tiling.matmulTiling.singleCoreN = static_cast<int32_t>(n);
			tiling.matmulTiling.usedCoreNum = static_cast<int32_t>(workers);
			tiling.inputL2BypassOffset = 0UL;
			*outputTiling = tiling;
			context->SetBlockDim(static_cast<uint32_t>(workers));
			context->SetTilingKey(GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_50));
			return ge::GRAPH_SUCCESS;
		}
	}
	if (selectedKey == GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_14) &&
		transposeX1 && !transposeX2 && n >= 32 && n <= 128 && n % 32 == 0 &&
		k1 >= 32 && k1 <= 1024 && k1 % 32 == 0 &&
		m > AXIS_API_LIMIT && m % 256 == 0 && m / 4 <= 65535) {
		const int64_t tileM = CeilDiv(m / 256, coreNum) * 256;
		const int64_t workers = CeilDiv(m, tileM);
		const uint64_t bytes = static_cast<uint64_t>(workers) * tileM * n * sizeof(int32_t);
		if (tileM <= 30 * 256 && bytes <= userWorkspace) {
			tiling.matmulTiling.singleCoreM = static_cast<int32_t>(tileM);
			tiling.matmulTiling.singleCoreN = static_cast<int32_t>(n);
			tiling.matmulTiling.usedCoreNum = static_cast<int32_t>(workers);
			*outputTiling = tiling;
			context->SetBlockDim(static_cast<uint32_t>(workers));
			context->SetTilingKey(GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_36));
			return ge::GRAPH_SUCCESS;
		}
	}
	const bool wholeSmallOutput = m <= 128 && n <= 128 && m % 32 == 0 &&
		tiling.matmulTiling.singleCoreM == m && tiling.matmulTiling.singleCoreN == n &&
		tiling.matmulTiling.singleCoreK > 0 && tiling.matmulTiling.singleCoreK % 32 == 0 &&
		tiling.matmulTiling.singleCoreK <= 65535;
	if (selectedKey == GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_12) &&
		wholeSmallOutput && n % 32 == 0 && k1 % 32 == 0) {
		const uint64_t planes = static_cast<uint64_t>(blockDim) * m * n * sizeof(int32_t);
		if (kBlockNum == blockDim && blockDim <= 20 &&
			tiling.matmulTiling.usedCoreNum == static_cast<int32_t>(blockDim) &&
			planes <= userWorkspace) {
			// The same bounded transposed-A domain uses its public N capacity in L1.
			const uint64_t totalInputBytes =
				(static_cast<uint64_t>(m) + static_cast<uint64_t>(n)) * static_cast<uint64_t>(k1);
			tiling.inputL2BypassOffset =
				(n <= 64 || totalInputBytes >= 8UL * 1024UL * 1024UL) ? 1UL : 0UL;
			*outputTiling = tiling;
			context->SetTilingKey(n <= 64 ?
				GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_49) :
				GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_43));
		} else {
			context->SetTilingKey(GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_25));
		}
		return ge::GRAPH_SUCCESS;
	}
	if (selectedKey == GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_11) &&
		wholeSmallOutput && n % 16 == 0) {
		context->SetTilingKey(GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_26));
		return ge::GRAPH_SUCCESS;
	}
	if (selectedKey == GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_4)) {
		const bool usesDirectShortRow = m == 16 && k1 % 32 == 0 && k1 <= 256 &&
			n % 16 == 0 && tiling.matmulTiling.singleCoreM == 16 && singleCoreN <= 65535 &&
			static_cast<uint64_t>(singleCoreN) * k1 < 4UL * 1024UL * 1024UL;
		if (m % 16 == 0 && n % 32 == 0 && k1 % 32 == 0 && m <= 1024 && k1 <= 1024 &&
			!usesDirectShortRow &&
			singleCoreN % 32 == 0 && n / 32 <= 65535 &&
			static_cast<uint64_t>(n) * k1 <= 128UL * 1024UL * 1024UL &&
			tiling.matmulTiling.usedCoreNum * 5 <= 20 * 4 &&
			singleCoreN >= 3 * 1024 && singleCoreN % 1024 == 0 && n % singleCoreN == 0 &&
			static_cast<uint64_t>(singleCoreN) * k1 >= 4UL * 1024UL * 1024UL) {
			context->SetTilingKey(GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_28));
			return ge::GRAPH_SUCCESS;
		}
	}
	context->SetTilingKey(selectedKey);
	return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForQuantBatchMatMulV3([[maybe_unused]] gert::TilingParseContext* context)
{
	return ge::GRAPH_SUCCESS;
}

struct QuantBatchMatMulV3CompileInfo {};

IMPL_OP_OPTILING(QuantBatchMatMulV3)
	.Tiling(QuantBatchMatMulV3TilingFunc)
	.TilingParse<QuantBatchMatMulV3CompileInfo>(TilingParseForQuantBatchMatMulV3);

} // namespace optiling
