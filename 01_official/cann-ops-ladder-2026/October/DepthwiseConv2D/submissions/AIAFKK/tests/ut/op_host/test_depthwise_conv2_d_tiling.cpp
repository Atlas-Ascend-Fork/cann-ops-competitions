#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include <cstring>
#include "../op_kernel/depthwise_conv2_d_tiling.h"
#include "depthwise_conv2_d_tiling_key.h"

namespace DepthwiseConv2DUT
{
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "DepthwiseConv2D";

struct DepthwiseConv2DTestParam {
    std::string caseName;
    std::initializer_list<int64_t> xShape;
    ge::DataType xDtype;
    ge::Format xFormat;
    std::initializer_list<int64_t> wShape;
    ge::DataType wDtype;
    ge::Format wFormat;
    std::initializer_list<int64_t> bShape;
    ge::DataType bDtype;
    ge::Format bFormat;
    std::initializer_list<int64_t> yShape;
    ge::DataType yDtype;
    ge::Format yFormat;
    std::string socVersion;
    uint64_t maxAIVNum;
    uint64_t ubSize;
    uint64_t tilingDataMaxSize;
};

static DepthwiseConv2DTestParam testCases[] = {
    {"depthwise_conv2_d_0",
     {1, 4, 8, 8},
     ge::DT_FLOAT,
     ge::FORMAT_ND,
     {4, 1, 3, 3},
     ge::DT_FLOAT,
     ge::FORMAT_ND,
     {4},
     ge::DT_FLOAT,
     ge::FORMAT_ND,
     {1, 4, 8, 8},
     ge::DT_FLOAT,
     ge::FORMAT_ND,
     "Ascend910B",
     64,
     262144,
     4096},
};

class DepthwiseConv2DTilingTest : public testing::TestWithParam<DepthwiseConv2DTestParam>
{
  protected:
    static void SetUpTestCase() { std::cout << "DepthwiseConv2DTilingTest SetUp." << std::endl; }

    static void TearDownTestCase() { std::cout << "DepthwiseConv2DTilingTest TearDown." << std::endl; }
};

struct DepthwiseConv2DCompileInfo {
} compileInfo;

static void TestOneParamCase(const DepthwiseConv2DTestParam& param)
{
    gert::StorageShape xShape = {param.xShape, param.xShape};
    gert::StorageShape wShape = {param.wShape, param.wShape};
    gert::StorageShape bShape = {param.bShape, param.bShape};
    gert::StorageShape yShape = {param.yShape, param.yShape};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_({{xShape, param.xDtype, param.xFormat},
                                                                              {wShape, param.wDtype, param.wFormat},
                                                                              {bShape, param.bDtype, param.bFormat}});
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_({{yShape, param.yDtype, param.yFormat}});
    std::vector<gert::TilingContextPara::OpAttr> attrs_;
    attrs_.push_back(gert::TilingContextPara::OpAttr("stride", Ops::Math::AnyValue::CreateFrom<int64_t>(1)));
    attrs_.push_back(gert::TilingContextPara::OpAttr("pad", Ops::Math::AnyValue::CreateFrom<int64_t>(1)));
    attrs_.push_back(gert::TilingContextPara::OpAttr("dilation", Ops::Math::AnyValue::CreateFrom<int64_t>(1)));
    gert::TilingContextPara tilingContextPara(OP_NAME, inputTensorDesc_, outputTensorDesc_, attrs_, &compileInfo,
                                              param.maxAIVNum, param.ubSize, param.tilingDataMaxSize);
    TilingInfo actual{};
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, actual));
    EXPECT_EQ(actual.tilingKey, GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SMALL_MAP_FLOAT));
    EXPECT_EQ(actual.blockNum, DwTest::kChannels);
    EXPECT_EQ(actual.workspaceSizes, std::vector<int64_t>{0});
    const auto expected = DwTest::ExpectedPacket();
    ASSERT_EQ(actual.tilingDataSize, sizeof(expected));
    ASSERT_NE(actual.tilingData.get(), nullptr);
    EXPECT_EQ(std::memcmp(actual.tilingData.get(), &expected, sizeof(expected)), 0);
}

TEST_P(DepthwiseConv2DTilingTest, tiling_test)
{
    const DepthwiseConv2DTestParam& param = GetParam();
    TestOneParamCase(param);
}

INSTANTIATE_TEST_SUITE_P(DepthwiseConv2DTilingTests, DepthwiseConv2DTilingTest, testing::ValuesIn(testCases));

}
