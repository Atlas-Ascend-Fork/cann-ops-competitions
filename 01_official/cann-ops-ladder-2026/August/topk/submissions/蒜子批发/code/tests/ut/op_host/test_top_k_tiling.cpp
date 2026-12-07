#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "top_k_tiling_data.h"

namespace TopKUT {
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "TopK";

struct TopKTestParam {
    std::string caseName;
    std::initializer_list<int64_t> xShape;
    ge::DataType xDtype;
    ge::Format xFormat;
    std::initializer_list<int64_t> kShape;
    ge::DataType kDtype;
    ge::Format kFormat;
    std::initializer_list<int64_t> valuesShape;
    ge::DataType valuesDtype;
    ge::Format valuesFormat;
    std::initializer_list<int64_t> indicesShape;
    ge::DataType indicesDtype;
    ge::Format indicesFormat;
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
//   expectTilingKey:  参考 op_kernel/top_k_tiling_key.h 和 op_host/top_k_tiling.cpp 中 tilingKey 的逻辑
//   expectTilingData: 参考 op_host/top_k_tiling.cpp 中 TilingData 各字段的赋值
//   expectWorkspaces: 参考 op_host/top_k_tiling.cpp 中 GetWorkspaceSize 的逻辑
static TopKTestParam testCases[] = {
    {"top_k_0", {128}, ge::DT_FLOAT, ge::FORMAT_ND, {1}, ge::DT_INT32, ge::FORMAT_ND, {5}, ge::DT_FLOAT, ge::FORMAT_ND, {5}, ge::DT_INT32, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "0 1 0 ", {0}, 64, 262144, 4096},
};

class TopKTilingTest : public testing::TestWithParam<TopKTestParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "TopKTilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "TopKTilingTest TearDown." << std::endl;
    }
};

struct TopKCompileInfo {} compileInfo;

static void TestOneParamCase(const TopKTestParam &param)
{
    gert::StorageShape xShape = {param.xShape, param.xShape};
    gert::StorageShape kShape = {param.kShape, param.kShape};
    gert::StorageShape valuesShape = {param.valuesShape, param.valuesShape};
    gert::StorageShape indicesShape = {param.indicesShape, param.indicesShape};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{xShape, param.xDtype, param.xFormat},
        {kShape, param.kDtype, param.kFormat}});
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
        {{valuesShape, param.valuesDtype, param.valuesFormat},
        {indicesShape, param.indicesDtype, param.indicesFormat}});
    std::vector<gert::TilingContextPara::OpAttr> attrs_;
    attrs_.push_back(gert::TilingContextPara::OpAttr("dim", Ops::Math::AnyValue::CreateFrom<int64_t>(-1)));
    attrs_.push_back(gert::TilingContextPara::OpAttr("largest", Ops::Math::AnyValue::CreateFrom<bool>(true)));
    attrs_.push_back(gert::TilingContextPara::OpAttr("sorted", Ops::Math::AnyValue::CreateFrom<bool>(true)));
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

TEST_P(TopKTilingTest, tiling_test)
{
    const TopKTestParam &param = GetParam();
    TestOneParamCase(param);
}

INSTANTIATE_TEST_SUITE_P(
    TopKTilingTests,
    TopKTilingTest,
    testing::ValuesIn(testCases));

}
