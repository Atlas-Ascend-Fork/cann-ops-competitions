#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "causal_conv1d_update_tiling_data.h"

namespace CausalConv1dUpdateUT {
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "CausalConv1dUpdate";

struct CausalConv1dUpdateTestParam {
    std::string caseName;
    std::initializer_list<int64_t> xShape;
    ge::DataType xDtype;
    ge::Format xFormat;
    std::initializer_list<int64_t> conv_stateShape;
    ge::DataType conv_stateDtype;
    ge::Format conv_stateFormat;
    std::initializer_list<int64_t> weightShape;
    ge::DataType weightDtype;
    ge::Format weightFormat;
    std::initializer_list<int64_t> biasShape;
    ge::DataType biasDtype;
    ge::Format biasFormat;
    std::initializer_list<int64_t> query_start_locShape;
    ge::DataType query_start_locDtype;
    ge::Format query_start_locFormat;
    std::initializer_list<int64_t> num_accepted_tokensShape;
    ge::DataType num_accepted_tokensDtype;
    ge::Format num_accepted_tokensFormat;
    std::initializer_list<int64_t> conv_state_indicesShape;
    ge::DataType conv_state_indicesDtype;
    ge::Format conv_state_indicesFormat;
    std::initializer_list<int64_t> outputShape;
    ge::DataType outputDtype;
    ge::Format outputFormat;
    std::string socVersion;
    ge::graphStatus status;
    uint64_t expectTilingKey;
    std::string expectTilingData;
    std::vector<size_t> expectWorkspaces;
    uint64_t maxAIVNum;
    uint64_t ubSize;
    uint64_t tilingDataMaxSize;
};

static CausalConv1dUpdateTestParam testCases[] = {
    {"causal_conv1d_update_0", {63318, 16}, ge::DT_BF16, ge::FORMAT_ND, {128, 8, 16}, ge::DT_BF16, ge::FORMAT_ND, {4, 16}, ge::DT_BF16, ge::FORMAT_ND, {16}, ge::DT_BF16, ge::FORMAT_ND, {5}, ge::DT_INT32, ge::FORMAT_ND, {4}, ge::DT_INT32, ge::FORMAT_ND, {4}, ge::DT_INT32, ge::FORMAT_ND, {63318, 16}, ge::DT_BF16, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "0 1 0 ", {0}, 64, 262144, 4096},
};

class CausalConv1dUpdateTilingTest : public testing::TestWithParam<CausalConv1dUpdateTestParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "CausalConv1dUpdateTilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "CausalConv1dUpdateTilingTest TearDown." << std::endl;
    }
};

struct CausalConv1dUpdateCompileInfo {} compileInfo;

static void TestOneParamCase(const CausalConv1dUpdateTestParam &param)
{
    gert::StorageShape xShape = {param.xShape, param.xShape};
    gert::StorageShape conv_stateShape = {param.conv_stateShape, param.conv_stateShape};
    gert::StorageShape weightShape = {param.weightShape, param.weightShape};
    gert::StorageShape biasShape = {param.biasShape, param.biasShape};
    gert::StorageShape query_start_locShape = {param.query_start_locShape, param.query_start_locShape};
    gert::StorageShape num_accepted_tokensShape = {param.num_accepted_tokensShape, param.num_accepted_tokensShape};
    gert::StorageShape conv_state_indicesShape = {param.conv_state_indicesShape, param.conv_state_indicesShape};
    gert::StorageShape outputShape = {param.outputShape, param.outputShape};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{xShape, param.xDtype, param.xFormat},
        {conv_stateShape, param.conv_stateDtype, param.conv_stateFormat},
        {weightShape, param.weightDtype, param.weightFormat},
        {biasShape, param.biasDtype, param.biasFormat},
        {query_start_locShape, param.query_start_locDtype, param.query_start_locFormat},
        {num_accepted_tokensShape, param.num_accepted_tokensDtype, param.num_accepted_tokensFormat},
        {conv_state_indicesShape, param.conv_state_indicesDtype, param.conv_state_indicesFormat}});
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
        {{outputShape, param.outputDtype, param.outputFormat}});
    std::vector<gert::TilingContextPara::OpAttr> attrs_;
    attrs_.push_back(gert::TilingContextPara::OpAttr("activation", Ops::Math::AnyValue::CreateFrom<std::string>("silu")));
    attrs_.push_back(gert::TilingContextPara::OpAttr("pad_slot_id", Ops::Math::AnyValue::CreateFrom<int64_t>(-1)));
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

TEST_P(CausalConv1dUpdateTilingTest, tiling_test)
{
    const CausalConv1dUpdateTestParam &param = GetParam();
    TestOneParamCase(param);
}

INSTANTIATE_TEST_SUITE_P(
    CausalConv1dUpdateTilingTests,
    CausalConv1dUpdateTilingTest,
    testing::ValuesIn(testCases));

}
