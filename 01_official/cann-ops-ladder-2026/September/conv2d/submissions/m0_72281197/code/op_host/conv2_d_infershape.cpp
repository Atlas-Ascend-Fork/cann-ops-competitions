#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/runtime_attrs.h"
#include "exe_graph/runtime/shape.h"
using namespace ge;
namespace ops{
static int64_t CalcOutSize(int64_t inSize,int64_t kernel,int64_t stride,int64_t dilation,
int64_t padBefore,int64_t padAfter)
{
int64_t dilatedKernel=dilation*(kernel-1)+1;
int64_t numerator=inSize+padBefore+padAfter-dilatedKernel;
if(numerator<0){
numerator=0;
}
return numerator/stride+1;
}
static ge::graphStatus InferShapeConv2D(gert::InferShapeContext*context)
{
const gert::Shape*inputShape=context->GetInputShape(0);
const gert::Shape*weightShape=context->GetInputShape(1);
if(inputShape==nullptr||weightShape==nullptr){
return ge::GRAPH_FAILED;
}
if(inputShape->GetDimNum()!=4||weightShape->GetDimNum()!=4){
return ge::GRAPH_FAILED;
}
int64_t N=inputShape->GetDim(0);
int64_t CIn=inputShape->GetDim(1);
int64_t HIn=inputShape->GetDim(2);
int64_t WIn=inputShape->GetDim(3);
int64_t COut=weightShape->GetDim(0);
int64_t KH=weightShape->GetDim(2);
int64_t KW=weightShape->GetDim(3);
const auto*attrs=context->GetAttrs();
int64_t strideH=1,strideW=1;
int64_t padH=0,padW=0;
int64_t dilationH=1,dilationW=1;
if(attrs!=nullptr){
const auto*strideVec=attrs->GetListInt(0);
if(strideVec!=nullptr&&strideVec->GetSize()>=2){
const int64_t*d=strideVec->GetData();
strideH=d[0];
strideW=d[1];
}
const auto*padVec=attrs->GetListInt(1);
if(padVec!=nullptr&&padVec->GetSize()>=2){
const int64_t*d=padVec->GetData();
padH=d[0];
padW=d[1];
}
const auto*dilVec=attrs->GetListInt(3);
if(dilVec!=nullptr&&dilVec->GetSize()>=2){
const int64_t*d=dilVec->GetData();
dilationH=d[0];
dilationW=d[1];
}
}
int64_t HOut=CalcOutSize(HIn,KH,strideH,dilationH,padH,padH);
int64_t WOut=CalcOutSize(WIn,KW,strideW,dilationW,padW,padW);
gert::Shape*outputShape=context->GetOutputShape(0);
if(outputShape==nullptr){
return ge::GRAPH_FAILED;
}
outputShape->SetDimNum(0);
outputShape->AppendDim(N);
outputShape->AppendDim(COut);
outputShape->AppendDim(HOut);
outputShape->AppendDim(WOut);
return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(Conv2D).InferShape(InferShapeConv2D);
}
