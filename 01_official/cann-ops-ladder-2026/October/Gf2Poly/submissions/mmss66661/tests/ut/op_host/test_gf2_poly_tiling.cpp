#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "gf2_poly_tiling_data.h"

namespace Gf2PolyUT {
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "Gf2Poly";

struct Gf2PolyTestParam {
    std::string caseName;
    std::initializer_list<int64_t> aShape;
    ge::DataType aDtype;
    ge::Format aFormat;
    std::initializer_list<int64_t> bShape;
    ge::DataType bDtype;
    ge::Format bFormat;
    std::initializer_list<int64_t> tShape;
    ge::DataType tDtype;
    ge::Format tFormat;
    std::initializer_list<int64_t> mod_polyShape;
    ge::DataType mod_polyDtype;
    ge::Format mod_polyFormat;
    std::initializer_list<int64_t> yShape;
    ge::DataType yDtype;
    ge::Format yFormat;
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
//   expectTilingKey:  参考 op_kernel/gf2_poly_tiling_key.h 和 op_host/gf2_poly_tiling.cpp 中 tilingKey 的逻辑
//   expectTilingData: 参考 op_host/gf2_poly_tiling.cpp 中 TilingData 各字段的赋值
//   expectWorkspaces: 参考 op_host/gf2_poly_tiling.cpp 中 GetWorkspaceSize 的逻辑
static Gf2PolyTestParam testCases[] = {
    {"gf2_poly_0", {1, 1}, ge::DT_UINT8, ge::FORMAT_ND, {1, 1}, ge::DT_UINT8, ge::FORMAT_ND, {1, 2}, ge::DT_UINT8, ge::FORMAT_ND, {2}, ge::DT_UINT8, ge::FORMAT_ND, {1, 1}, ge::DT_UINT8, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "0 1 0 ", {0}, 64, 262144, 4096},
};

class Gf2PolyTilingTest : public testing::TestWithParam<Gf2PolyTestParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "Gf2PolyTilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "Gf2PolyTilingTest TearDown." << std::endl;
    }
};

struct Gf2PolyCompileInfo {} compileInfo;

static void TestOneParamCase(const Gf2PolyTestParam &param)
{
    gert::StorageShape aShape = {param.aShape, param.aShape};
    gert::StorageShape bShape = {param.bShape, param.bShape};
    gert::StorageShape tShape = {param.tShape, param.tShape};
    gert::StorageShape mod_polyShape = {param.mod_polyShape, param.mod_polyShape};
    gert::StorageShape yShape = {param.yShape, param.yShape};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{aShape, param.aDtype, param.aFormat},
        {bShape, param.bDtype, param.bFormat},
        {tShape, param.tDtype, param.tFormat},
        {mod_polyShape, param.mod_polyDtype, param.mod_polyFormat}});
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
        {{yShape, param.yDtype, param.yFormat}});
    std::vector<gert::TilingContextPara::OpAttr> attrs_;
    attrs_.push_back(gert::TilingContextPara::OpAttr("m", Ops::Math::AnyValue::CreateFrom<int64_t>(8)));
    attrs_.push_back(gert::TilingContextPara::OpAttr("mode", Ops::Math::AnyValue::CreateFrom<std::string>("mul_reduce")));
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

TEST_P(Gf2PolyTilingTest, tiling_test)
{
    const Gf2PolyTestParam &param = GetParam();
    TestOneParamCase(param);
}

INSTANTIATE_TEST_SUITE_P(
    Gf2PolyTilingTests,
    Gf2PolyTilingTest,
    testing::ValuesIn(testCases));

}
