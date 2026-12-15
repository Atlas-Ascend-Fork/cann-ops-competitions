#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "quant_matmul_sigmoid_mul_quant_tiling_data.h"

namespace QuantMatmulSigmoidMulQuantUT {
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "QuantMatmulSigmoidMulQuant";

struct QuantMatmulSigmoidMulQuantTestParam {
    std::string caseName;
    std::initializer_list<int64_t> x1Shape;
    ge::DataType x1Dtype;
    ge::Format x1Format;
    std::initializer_list<int64_t> x2Shape;
    ge::DataType x2Dtype;
    ge::Format x2Format;
    std::initializer_list<int64_t> x1ScaleShape;
    ge::DataType x1ScaleDtype;
    ge::Format x1ScaleFormat;
    std::initializer_list<int64_t> x2ScaleShape;
    ge::DataType x2ScaleDtype;
    ge::Format x2ScaleFormat;
    std::initializer_list<int64_t> biasShape;
    ge::DataType biasDtype;
    ge::Format biasFormat;
    std::initializer_list<int64_t> yShape;
    ge::DataType yDtype;
    ge::Format yFormat;
    std::initializer_list<int64_t> yScaleShape;
    ge::DataType yScaleDtype;
    ge::Format yScaleFormat;
    std::string socVersion;
    ge::graphStatus status;
    uint64_t expectTilingKey;
    std::string expectTilingData;
    std::vector<size_t> expectWorkspaces;
    uint64_t maxAIVNum;
    uint64_t ubSize;
    uint64_t tilingDataMaxSize;
    bool transposeX1 = false;
    bool transposeX2 = false;
};

static QuantMatmulSigmoidMulQuantTestParam testCases[] = {
    {"tiny_1x1_k16", {1, 16}, ge::DT_INT8, ge::FORMAT_ND, {16, 1}, ge::DT_INT8, ge::FORMAT_ND, {1}, ge::DT_FLOAT, ge::FORMAT_ND, {1}, ge::DT_FLOAT, ge::FORMAT_ND, {}, ge::DT_UNDEFINED, ge::FORMAT_ND, {1, 1}, ge::DT_INT8, ge::FORMAT_ND, {1}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 0UL, EMPTY_EXPECT_TILING_DATA, {0}, 64, 262144, 4096, false, false},
    {"tiny_small64_tn", {16, 4}, ge::DT_INT8, ge::FORMAT_ND, {16, 5}, ge::DT_INT8, ge::FORMAT_ND, {1}, ge::DT_FLOAT, ge::FORMAT_ND, {1}, ge::DT_FLOAT, ge::FORMAT_ND, {}, ge::DT_UNDEFINED, ge::FORMAT_ND, {4, 5}, ge::DT_INT8, ge::FORMAT_ND, {1}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 3UL, EMPTY_EXPECT_TILING_DATA, {0}, 64, 262144, 4096, true, false},
    {"vec_dot_nt_16x16x32", {16, 32}, ge::DT_INT8, ge::FORMAT_ND, {16, 32}, ge::DT_INT8, ge::FORMAT_ND, {1}, ge::DT_FLOAT, ge::FORMAT_ND, {1}, ge::DT_FLOAT, ge::FORMAT_ND, {}, ge::DT_UNDEFINED, ge::FORMAT_ND, {16, 16}, ge::DT_INT8, ge::FORMAT_ND, {1}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 4UL, EMPTY_EXPECT_TILING_DATA, {0}, 64, 262144, 4096, false, true},
    {"small_dot_tb_31x47x64", {64, 31}, ge::DT_INT8, ge::FORMAT_ND, {47, 64}, ge::DT_INT8, ge::FORMAT_ND, {1}, ge::DT_FLOAT, ge::FORMAT_ND, {1}, ge::DT_FLOAT, ge::FORMAT_ND, {}, ge::DT_UNDEFINED, ge::FORMAT_ND, {31, 47}, ge::DT_INT8, ge::FORMAT_ND, {1}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 6UL, EMPTY_EXPECT_TILING_DATA, {0}, 64, 262144, 4096, true, true},
    {"small_cube_64x64x256", {64, 256}, ge::DT_INT8, ge::FORMAT_ND, {256, 64}, ge::DT_INT8, ge::FORMAT_ND, {1}, ge::DT_FLOAT, ge::FORMAT_ND, {1}, ge::DT_FLOAT, ge::FORMAT_ND, {}, ge::DT_UNDEFINED, ge::FORMAT_ND, {64, 64}, ge::DT_INT8, ge::FORMAT_ND, {1}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, EMPTY_EXPECT_TILING_DATA, {16896}, 64, 262144, 4096, false, false},
    {"invalid_k_mismatch", {16, 32}, ge::DT_INT8, ge::FORMAT_ND, {64, 16}, ge::DT_INT8, ge::FORMAT_ND, {1}, ge::DT_FLOAT, ge::FORMAT_ND, {1}, ge::DT_FLOAT, ge::FORMAT_ND, {}, ge::DT_UNDEFINED, ge::FORMAT_ND, {16, 16}, ge::DT_INT8, ge::FORMAT_ND, {1}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_FAILED, 0UL, EMPTY_EXPECT_TILING_DATA, {}, 64, 262144, 4096, false, false},
    {"invalid_x1_dtype", {16, 32}, ge::DT_FLOAT16, ge::FORMAT_ND, {32, 16}, ge::DT_INT8, ge::FORMAT_ND, {1}, ge::DT_FLOAT, ge::FORMAT_ND, {1}, ge::DT_FLOAT, ge::FORMAT_ND, {}, ge::DT_UNDEFINED, ge::FORMAT_ND, {16, 16}, ge::DT_INT8, ge::FORMAT_ND, {1}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_FAILED, 0UL, EMPTY_EXPECT_TILING_DATA, {}, 64, 262144, 4096, false, false},
    {"invalid_2d_scale", {16, 32}, ge::DT_INT8, ge::FORMAT_ND, {32, 16}, ge::DT_INT8, ge::FORMAT_ND, {1, 1}, ge::DT_FLOAT, ge::FORMAT_ND, {1}, ge::DT_FLOAT, ge::FORMAT_ND, {}, ge::DT_UNDEFINED, ge::FORMAT_ND, {16, 16}, ge::DT_INT8, ge::FORMAT_ND, {1}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_FAILED, 0UL, EMPTY_EXPECT_TILING_DATA, {}, 64, 262144, 4096, false, false},
};

class QuantMatmulSigmoidMulQuantTilingTest : public testing::TestWithParam<QuantMatmulSigmoidMulQuantTestParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "QuantMatmulSigmoidMulQuantTilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "QuantMatmulSigmoidMulQuantTilingTest TearDown." << std::endl;
    }
};

struct QuantMatmulSigmoidMulQuantCompileInfo {} compileInfo;

static void TestOneParamCase(const QuantMatmulSigmoidMulQuantTestParam &param)
{
    gert::StorageShape x1Shape = {param.x1Shape, param.x1Shape};
    gert::StorageShape x2Shape = {param.x2Shape, param.x2Shape};
    gert::StorageShape x1ScaleShape = {param.x1ScaleShape, param.x1ScaleShape};
    gert::StorageShape x2ScaleShape = {param.x2ScaleShape, param.x2ScaleShape};
    gert::StorageShape biasShape = {param.biasShape, param.biasShape};
    gert::StorageShape yShape = {param.yShape, param.yShape};
    gert::StorageShape yScaleShape = {param.yScaleShape, param.yScaleShape};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{x1Shape, param.x1Dtype, param.x1Format},
        {x2Shape, param.x2Dtype, param.x2Format},
        {x1ScaleShape, param.x1ScaleDtype, param.x1ScaleFormat},
        {x2ScaleShape, param.x2ScaleDtype, param.x2ScaleFormat},
        {biasShape, param.biasDtype, param.biasFormat}});
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
        {{yShape, param.yDtype, param.yFormat},
        {yScaleShape, param.yScaleDtype, param.yScaleFormat}});
    std::vector<gert::TilingContextPara::OpAttr> attrs_;
    attrs_.push_back(gert::TilingContextPara::OpAttr("transposeX1", Ops::Math::AnyValue::CreateFrom<bool>(param.transposeX1)));
    attrs_.push_back(gert::TilingContextPara::OpAttr("transposeX2", Ops::Math::AnyValue::CreateFrom<bool>(param.transposeX2)));
    gert::TilingContextPara tilingContextPara(
        OP_NAME,
        inputTensorDesc_,
        outputTensorDesc_,
        attrs_,
        &compileInfo,
        param.maxAIVNum,
        param.ubSize,
        param.tilingDataMaxSize);
    ExecuteTestCase(tilingContextPara, param.status, param.expectTilingKey,
                    param.expectTilingData, param.expectWorkspaces);
}

TEST_P(QuantMatmulSigmoidMulQuantTilingTest, tiling_test)
{
    const QuantMatmulSigmoidMulQuantTestParam &param = GetParam();
    TestOneParamCase(param);
}

INSTANTIATE_TEST_SUITE_P(
    QuantMatmulSigmoidMulQuantTilingTests,
    QuantMatmulSigmoidMulQuantTilingTest,
    testing::ValuesIn(testCases));

}
