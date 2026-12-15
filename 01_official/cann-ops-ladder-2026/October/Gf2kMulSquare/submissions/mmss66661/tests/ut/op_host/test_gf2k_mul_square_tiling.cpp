#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "gf2k_mul_square_tiling_data.h"

namespace Gf2kMulSquareUT {
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "Gf2kMulSquare";

struct Gf2kMulSquareTestParam {
    std::string caseName;
    std::initializer_list<int64_t> aShape;
    ge::DataType aDtype;
    ge::Format aFormat;
    std::initializer_list<int64_t> bShape;
    ge::DataType bDtype;
    ge::Format bFormat;
    std::initializer_list<int64_t> cShape;
    ge::DataType cDtype;
    ge::Format cFormat;
    std::string socVersion;
    ge::graphStatus status;
    uint64_t expectTilingKey;
    std::string expectTilingData;
    std::vector<size_t> expectWorkspaces;
    uint64_t maxAIVNum;
    uint64_t ubSize;
    uint64_t tilingDataMaxSize;
};

// TODO: 以下期望值基于初始模板实现，修改 tiling 逻辑后请更新：
//   expectTilingKey:  参考 op_kernel/gf2k_mul_square_tiling_key.h 和 op_host/gf2k_mul_square_tiling.cpp 中 tilingKey 的逻辑
//   expectTilingData: 参考 op_host/gf2k_mul_square_tiling.cpp 中 TilingData 各字段的赋值
//   expectWorkspaces: 参考 op_host/gf2k_mul_square_tiling.cpp 中 GetWorkspaceSize 的逻辑
static Gf2kMulSquareTestParam testCases[] = {
    {"gf2k_mul_square_0", {1, 1}, ge::DT_UINT8, ge::FORMAT_ND, {1, 1}, ge::DT_UINT8, ge::FORMAT_ND, {1, 1}, ge::DT_UINT8, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "0 1 0 ", {0}, 64, 262144, 4096},
};

class Gf2kMulSquareTilingTest : public testing::TestWithParam<Gf2kMulSquareTestParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "Gf2kMulSquareTilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "Gf2kMulSquareTilingTest TearDown." << std::endl;
    }
};

struct Gf2kMulSquareCompileInfo {} compileInfo;

static void TestOneParamCase(const Gf2kMulSquareTestParam &param)
{
    gert::StorageShape aShape = {param.aShape, param.aShape};
    gert::StorageShape bShape = {param.bShape, param.bShape};
    gert::StorageShape cShape = {param.cShape, param.cShape};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{aShape, param.aDtype, param.aFormat},
        {bShape, param.bDtype, param.bFormat}});
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
        {{cShape, param.cDtype, param.cFormat}});
    std::vector<gert::TilingContextPara::OpAttr> attrs_;
    attrs_.push_back(gert::TilingContextPara::OpAttr("k", Ops::Math::AnyValue::CreateFrom<int64_t>(8)));
    attrs_.push_back(gert::TilingContextPara::OpAttr("operation", Ops::Math::AnyValue::CreateFrom<std::string>("mul")));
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

TEST_P(Gf2kMulSquareTilingTest, tiling_test)
{
    const Gf2kMulSquareTestParam &param = GetParam();
    TestOneParamCase(param);
}

INSTANTIATE_TEST_SUITE_P(
    Gf2kMulSquareTilingTests,
    Gf2kMulSquareTilingTest,
    testing::ValuesIn(testCases));

}
