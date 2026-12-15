#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "tiling/tiling_api.h"
#include "conv2_d_tiling_data.h"
namespace Conv2DUT {
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "Conv2D";
struct Conv2DTestParam {
    std::string caseName;
    std::initializer_list<int64_t> inputShape;
    ge::DataType inputDtype;
    ge::Format inputFormat;
    std::initializer_list<int64_t> weightShape;
    ge::DataType weightDtype;
    ge::Format weightFormat;
    std::initializer_list<int64_t> biasShape;
    ge::DataType biasDtype;
    ge::Format biasFormat;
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
static Conv2DTestParam testCases[] = {
    {"conv2_d_0", {2, 64, 56, 56}, ge::DT_FLOAT16, ge::FORMAT_ND, {128, 64, 3, 3}, ge::DT_FLOAT16, ge::FORMAT_ND, {128}, ge::DT_FLOAT16, ge::FORMAT_ND, {2, 128, 56, 56}, ge::DT_FLOAT16, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 21UL, "0 1 0 ", {4302368767UL}, 64, 262144, 4096},
};
class Conv2DTilingTest : public testing::TestWithParam<Conv2DTestParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "Conv2DTilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "Conv2DTilingTest TearDown." << std::endl;
    }
};
struct Conv2DCompileInfo {} compileInfo;
static void TestOneParamCase(const Conv2DTestParam &param)
{
    gert::StorageShape inputShape = {param.inputShape, param.inputShape};
    gert::StorageShape weightShape = {param.weightShape, param.weightShape};
    gert::StorageShape biasShape = {param.biasShape, param.biasShape};
    gert::StorageShape outputShape = {param.outputShape, param.outputShape};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{inputShape, param.inputDtype, param.inputFormat},
        {weightShape, param.weightDtype, param.weightFormat},
        {biasShape, param.biasDtype, param.biasFormat}});
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
        {{outputShape, param.outputDtype, param.outputFormat}});
    std::vector<gert::TilingContextPara::OpAttr> attrs_;
    attrs_.push_back(gert::TilingContextPara::OpAttr("stride", Ops::Math::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})));
    attrs_.push_back(gert::TilingContextPara::OpAttr("padding", Ops::Math::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})));
    attrs_.push_back(gert::TilingContextPara::OpAttr("groups", Ops::Math::AnyValue::CreateFrom<int64_t>(1)));
    attrs_.push_back(gert::TilingContextPara::OpAttr("dilation", Ops::Math::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})));
    attrs_.push_back(gert::TilingContextPara::OpAttr("use_bias", Ops::Math::AnyValue::CreateFrom<bool>(true)));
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
                    param.expectWorkspaces);
}
TEST_P(Conv2DTilingTest, tiling_test)
{
    const Conv2DTestParam &param = GetParam();
    TestOneParamCase(param);
}
INSTANTIATE_TEST_SUITE_P(
    Conv2DTilingTests,
    Conv2DTilingTest,
    testing::ValuesIn(testCases));
}
