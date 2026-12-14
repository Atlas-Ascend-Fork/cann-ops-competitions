#ifndef DEPTHWISE_CONV2D_KERNEL_H
#define DEPTHWISE_CONV2D_KERNEL_H
#include "kernel_operator.h"
#include "depthwise_conv2_d_tiling_data.h"
namespace NsDepthwiseConv2D {
using namespace AscendC;
template <HardEvent E> __aicore__ inline void Sync() { SetFlag<E>(EVENT_ID0); WaitFlag<E>(EVENT_ID0); }
template<typename T> __aicore__ inline T DwCoefficientRead(const LocalTensor<T>& tensor,uint32_t index){
return *(reinterpret_cast<__ubuf__ T*>(tensor.GetPhyAddr(index)));
}
template <typename T> class DepthwiseConv2D {
public:
__aicore__ inline void Init(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,const DwHeader* td) {
d=*td; xgm.SetGlobalBuffer((__gm__ T*)x); wgm.SetGlobalBuffer((__gm__ T*)w);
bgm.SetGlobalBuffer((__gm__ float*)b); ygm.SetGlobalBuffer((__gm__ T*)y);
pipe.InitBuffer(rawRow,8*1040*sizeof(T)); pipe.InitBuffer(floatRow,8*1040*sizeof(float));
pipe.InitBuffer(rawWeight,240*sizeof(T)); pipe.InitBuffer(floatWeight,240*sizeof(float));
pipe.InitBuffer(indices,15*256*sizeof(uint32_t)); pipe.InitBuffer(sample,256*sizeof(float));
pipe.InitBuffer(accumulator,256*sizeof(float)); pipe.InitBuffer(out,256*sizeof(T));
pipe.InitBuffer(bias,32);
}
__aicore__ inline void Process() {
auto rr=rawRow.Get<T>(); auto fr=floatRow.Get<float>();
auto rw=rawWeight.Get<T>(); auto fw=floatWeight.Get<float>(); auto ix=indices.Get<uint32_t>();
auto v=sample.Get<float>(); auto acc=accumulator.Get<float>(); auto dst=out.Get<T>();
int64_t previousChannel=-1,previousTile=-1; float bv=0;
const int32_t align=32/sizeof(T);
const int32_t rowAligned=(d.w+align-1)/align*align;
for (int64_t task=GetBlockIdx(); task<d.taskCount; task+=d.coreCount) {
const int64_t tile=task%d.widthTiles,group=task/d.widthTiles;
const int64_t oy=(group%d.heightTiles)*d.tileRows,nc=group/d.heightTiles,c=nc%d.c;
const int64_t start=tile*256;
const int32_t count=(d.ow-start<256)?d.ow-start:256;
const int32_t outPitch=(count+align-1)/align*align;
const int32_t rows=d.oh-oy<d.tileRows?d.oh-oy:d.tileRows;
const int32_t lanes=rows*outPitch;
if (c!=previousChannel) {
const int32_t weights=d.kh*d.kw,wa=(weights+align-1)/align*align;
DataCopyPad(rw,wgm[c*weights],DataCopyExtParams{1,uint32_t(weights*sizeof(T)),0,0,0},DataCopyPadExtParams<T>{true,0,uint8_t(wa-weights),T(0)});
Sync<HardEvent::MTE2_V>();
if constexpr (sizeof(T)==2) Cast(fw,rw,RoundMode::CAST_NONE,wa);
else DataCopy(fw,rw,wa);
Sync<HardEvent::V_S>();
if (d.hasBias) {
auto bt=bias.Get<float>();
DataCopyPad(bt,bgm[c],DataCopyExtParams{1,4,0,0,0},DataCopyPadExtParams<float>{true,0,7,0.0f});
Sync<HardEvent::MTE2_S>(); bv=DwCoefficientRead(bt,0);
}
previousChannel=c;
}
if (tile!=previousTile) {
for (int32_t kw=0;kw<d.kw;++kw) for (int32_t j=0;j<d.tileRows*outPitch;++j) {
const int32_t col=j%outPitch;
const int64_t pos=(start+col)*d.stride-d.pad+kw*d.dilation;
ix.SetValue(kw*256+j,uint32_t((col<count && pos>=0 && pos<d.w)?((j/outPitch)*rowAligned+pos)*4:8*rowAligned*4));
}
Sync<HardEvent::S_V>(); previousTile=tile;
}
Duplicate(acc,0.0f,lanes); PipeBarrier<PIPE_V>();
for (int32_t kh=0;kh<d.kh;++kh) {
const int64_t iy=oy*d.stride-d.pad+kh*d.dilation;
int32_t first=iy<0?(-iy+d.stride-1)/d.stride:0;
int32_t last=iy>=d.h?0:((d.h-1-iy)/d.stride+1);
if(first<0)first=0;if(last>rows)last=rows;
if(first>=last) continue;
Duplicate(fr,0.0f,8*rowAligned+8);PipeBarrier<PIPE_V>();
const int32_t validRows=last-first;
DataCopyPad(rr[first*rowAligned],xgm[(nc*d.h+iy+first*d.stride)*d.w],
DataCopyExtParams{uint16_t(validRows),uint32_t(d.w*sizeof(T)),uint32_t((d.stride-1)*d.w*sizeof(T)),0,0},
DataCopyPadExtParams<T>{true,0,uint8_t(rowAligned-d.w),T(0)});
Sync<HardEvent::MTE2_V>();
if constexpr (sizeof(T)==2) Cast(fr[first*rowAligned],rr[first*rowAligned],RoundMode::CAST_NONE,validRows*rowAligned);
else DataCopy(fr[first*rowAligned],rr[first*rowAligned],validRows*rowAligned);
PipeBarrier<PIPE_V>();
for (int32_t kw=0;kw<d.kw;++kw) {
Gather(v,fr,ix[kw*256],0,lanes); PipeBarrier<PIPE_V>();
Axpy(acc,v,DwCoefficientRead(fw,kh*d.kw+kw),lanes);PipeBarrier<PIPE_V>();
}
Sync<HardEvent::V_MTE2>();
}
if (d.hasBias) { Adds(acc,acc,bv,lanes); PipeBarrier<PIPE_V>(); }
if constexpr (sizeof(T)==2) Cast(dst,acc,RoundMode::CAST_RINT,lanes);
else DataCopy(dst,acc,lanes);
Sync<HardEvent::V_MTE3>();
DataCopyPad(ygm[(nc*d.oh+oy)*d.ow+start],dst,
DataCopyExtParams{uint16_t(rows),uint32_t(count*sizeof(T)),0,uint32_t((d.ow-count)*sizeof(T)),0});
Sync<HardEvent::MTE3_V>();
Sync<HardEvent::V_S>();
}
}
private:
TPipe pipe;
TBuf<TPosition::VECCALC> rawRow,floatRow,rawWeight,floatWeight,indices,sample,accumulator,out,bias;
GlobalTensor<T> xgm,wgm,ygm; GlobalTensor<float> bgm;
DwHeader d;
};
template<class T> class DepthwiseRepeat {
public:
__aicore__ inline void Init(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,const DwHeader* td,GM_ADDR tiling) {
d=*td;xgm.SetGlobalBuffer((__gm__ T*)x);wgm.SetGlobalBuffer((__gm__ T*)w);bgm.SetGlobalBuffer((__gm__ float*)b);ygm.SetGlobalBuffer((__gm__ T*)y);
patternGm.SetGlobalBuffer((__gm__ uint32_t*)(tiling+sizeof(DwHeader)));
pipe.InitBuffer(patternBuffer,5*512*sizeof(uint32_t));
pipe.InitBuffer(packedBuffer,16000*sizeof(float));
pipe.InitBuffer(raw,8192*sizeof(T));
if constexpr(sizeof(T)==2) pipe.InitBuffer(floats,8192*sizeof(float));
pipe.InitBuffer(rawWeights,240*sizeof(T));pipe.InitBuffer(weights,240*sizeof(float));
pipe.InitBuffer(accBuffer,2048*sizeof(float));pipe.InitBuffer(tempBuffer,2048*sizeof(float));
pipe.InitBuffer(outBuffer,2048*sizeof(T));pipe.InitBuffer(biasBuffer,32);
}
__aicore__ inline LocalTensor<float> FloatValues() {
if constexpr(sizeof(T)==2) return floats.Get<float>();
else return raw.Get<float>();
}
__aicore__ inline void Process() {
auto input=raw.Get<T>();auto f=FloatValues();auto rw=rawWeights.Get<T>();auto fw=weights.Get<float>();
auto acc=accBuffer.Get<float>();auto temp=tempBuffer.Get<float>();auto output=outBuffer.Get<T>();
auto pattern=patternBuffer.Get<uint32_t>();
DataCopy(pattern,patternGm,d.kw*d.stride*256);Sync<HardEvent::MTE2_V>();
int64_t previousChannel=-1;float bv=0;const int32_t alignment=32/sizeof(T);
for(int64_t task=GetBlockIdx();task<d.taskCount;task+=d.coreCount) {
const int64_t nc=task/d.heightTiles,c=nc%d.c,oy=task%d.heightTiles*d.tileRows;
const int32_t rows=d.oh-oy<d.tileRows?d.oh-oy:d.tileRows;
const int32_t patchRows=(rows-1)*d.stride+(d.kh-1)*d.dilation+1,patchElements=patchRows*d.inputPitch;
const int32_t count=rows*d.ow,lanes=rows*d.outputPitch;
if(c!=previousChannel) {
const int32_t k=d.kh*d.kw,ka=(k+alignment-1)/alignment*alignment;
DataCopyPad(rw,wgm[c*k],DataCopyExtParams{1,uint32_t(k*sizeof(T)),0,0,0},DataCopyPadExtParams<T>{true,0,uint8_t(ka-k),T(0)});
Sync<HardEvent::MTE2_V>();
if constexpr(sizeof(T)==2) Cast(fw,rw,RoundMode::CAST_NONE,ka);
else DataCopy(fw,rw,ka);
Sync<HardEvent::V_S>();
if(d.hasBias) {
auto bt=biasBuffer.Get<float>();DataCopyPad(bt,bgm[c],DataCopyExtParams{1,4,0,0,0},DataCopyPadExtParams<float>{true,0,7,0.0f});
Sync<HardEvent::MTE2_S>();bv=DwCoefficientRead(bt,0);
}
previousChannel=c;
}
Duplicate(input,T(0),patchElements);Sync<HardEvent::V_MTE2>();
const int64_t iy=oy*d.stride-d.pad;
int32_t first=iy<0?-iy:0,last=iy+patchRows>d.h?d.h-iy:patchRows;
if(first<last) {
int32_t right=d.inputPitch-d.w-d.pad;
const int32_t gap=right/alignment;right-=gap*alignment;
DataCopyPad(input[first*d.inputPitch],xgm[(nc*d.h+iy+first)*d.w],
DataCopyExtParams{uint16_t(last-first),uint32_t(d.w*sizeof(T)),0,uint32_t(gap),0},
DataCopyPadExtParams<T>{true,uint8_t(d.pad),uint8_t(right),T(0)});
Sync<HardEvent::MTE2_V>();
}
if constexpr(sizeof(T)==2) Cast(f,input,RoundMode::CAST_NONE,patchElements);
PipeBarrier<PIPE_V>();
auto packed=packedBuffer.Get<float>();
for(int32_t parity=0;parity<d.stride;++parity) for(int32_t kw=0;kw<d.kw;++kw) {
uint64_t selected=0;
const int32_t id=parity*d.kw+kw;
GatherMask(packed[id*d.packStride],f,pattern[id*256],true,uint32_t(patchElements),GatherMaskParams{1,1,8,0},selected);
PipeBarrier<PIPE_V>();
}
Duplicate(acc,0.0f,lanes);PipeBarrier<PIPE_V>();
for(int32_t kh=0;kh<d.kh;++kh) for(int32_t kw=0;kw<d.kw;++kw) {
const int32_t row=kh*d.dilation,id=(row%d.stride)*d.kw+kw;
Axpy(acc,packed[id*d.packStride+(row/d.stride)*d.outputPitch],DwCoefficientRead(fw,kh*d.kw+kw),lanes);PipeBarrier<PIPE_V>();
}
if(d.hasBias){Adds(acc,acc,bv,lanes);PipeBarrier<PIPE_V>();}
if constexpr(sizeof(T)==2) Cast(output,acc,RoundMode::CAST_RINT,lanes);
else DataCopy(output,acc,lanes);
Sync<HardEvent::V_MTE3>();
DataCopyPad(ygm[(nc*d.oh+oy)*d.ow],output,DataCopyExtParams{uint16_t(rows),uint32_t(d.ow*sizeof(T)),0,0,0});
Sync<HardEvent::MTE3_V>();Sync<HardEvent::V_S>();
}
}
private:
TPipe pipe;TBuf<TPosition::VECCALC> raw,floats,rawWeights,weights,accBuffer,tempBuffer,outBuffer,biasBuffer,patternBuffer,packedBuffer;
GlobalTensor<uint32_t> patternGm;GlobalTensor<T> xgm,wgm,ygm;GlobalTensor<float> bgm;DwHeader d;
};
template<uint32_t Offset,uint32_t Bytes> struct DwStaticBuffer {
template<class U> __aicore__ inline LocalTensor<U> Get() {return LocalTensor<U>(TPosition::VECCALC,Offset,Bytes/sizeof(U));}
};
template<class T> class DepthwiseDirect {
public:
__aicore__ inline void Init(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,const DwHeader* td) {
d=*td;xgm.SetGlobalBuffer((__gm__ T*)x);wgm.SetGlobalBuffer((__gm__ T*)w);bgm.SetGlobalBuffer((__gm__ float*)b);ygm.SetGlobalBuffer((__gm__ T*)y);
}
template<int KH,int KW> __aicore__ inline void Calculate(LocalTensor<float> acc,LocalTensor<float> temp,LocalTensor<float> packed,LocalTensor<float> fw,int32_t lanes) {
#pragma unroll
for(int kh=0;kh<KH;++kh) {
#pragma unroll
for(int kw=0;kw<KW;++kw) {
auto values=packed[kw*d.packStride+kh*d.dilation*d.outputPitch];
const float weight=DwCoefficientRead(fw,kh*KW+kw);
if constexpr(sizeof(T)==2) {Axpy(acc,values,weight,lanes);PipeBarrier<PIPE_V>();}
else {Axpy(acc,values,weight,lanes);PipeBarrier<PIPE_V>();}
}
}
}
__aicore__ inline void Process() {
auto halfRaw=rawBuffer.template Get<T>();auto packed=packedBuffer.template Get<float>();
auto acc=accBuffer.template Get<float>();auto temp=tempBuffer.template Get<float>();auto output=outBuffer.template Get<T>();
auto rw=rawWeightBuffer.template Get<T>();auto fw=weightBuffer.template Get<float>();
int64_t previousChannel=-1;float bv=0;const int32_t alignment=32/sizeof(T);
for(int64_t task=GetBlockIdx();task<d.taskCount;task+=d.coreCount) {
const int64_t nc=task/d.heightTiles,c=nc%d.c,oy=task%d.heightTiles*d.tileRows;
const int32_t rows=d.oh-oy<d.tileRows?d.oh-oy:d.tileRows;
const int32_t patchRows=rows+(d.kh-1)*d.dilation,patchElements=patchRows*d.outputPitch;
const int32_t lanes=rows*d.outputPitch,count=rows*d.ow;
if(c!=previousChannel) {
const int32_t k=d.kh*d.kw,ka=(k+alignment-1)/alignment*alignment;
DataCopyPad(rw,wgm[c*k],DataCopyExtParams{1,uint32_t(k*sizeof(T)),0,0,0},DataCopyPadExtParams<T>{true,0,uint8_t(ka-k),T(0)});
Sync<HardEvent::MTE2_V>();
if constexpr(sizeof(T)==2) Cast(fw,rw,RoundMode::CAST_NONE,ka);
else DataCopy(fw,rw,ka);
Sync<HardEvent::V_S>();
if(d.hasBias) {
auto bt=biasBuffer.template Get<float>();DataCopyPad(bt,bgm[c],DataCopyExtParams{1,4,0,0,0},DataCopyPadExtParams<float>{true,0,7,0.0f});
Sync<HardEvent::MTE2_S>();bv=DwCoefficientRead(bt,0);
}
previousChannel=c;
}
const int64_t iy=oy-d.pad;
int32_t first=iy<0?-iy:0,last=iy+patchRows>d.h?d.h-iy:patchRows;
for(int32_t kw=0;kw<d.kw;++kw) {
LocalTensor<T> input;
if constexpr(sizeof(T)==2) input=halfRaw;
else input=packed[kw*d.packStride].template ReinterpretCast<T>();
Duplicate(input,T(0),patchElements);Sync<HardEvent::V_MTE2>();
const int64_t ix=kw*d.dilation-d.pad;
const int32_t left=ix<0?-ix:0;
int32_t valid=d.w-(ix+left);if(valid>d.ow-left)valid=d.ow-left;
if(first<last && valid>0) {
int32_t right=d.outputPitch-left-valid,gap=right/alignment;right%=alignment;
DataCopyPad(input[first*d.outputPitch],xgm[(nc*d.h+iy+first)*d.w+ix+left],
DataCopyExtParams{uint16_t(last-first),uint32_t(valid*sizeof(T)),uint32_t((d.w-valid)*sizeof(T)),uint32_t(gap),0},
DataCopyPadExtParams<T>{true,uint8_t(left),uint8_t(right),T(0)});
Sync<HardEvent::MTE2_V>();
}
if constexpr(sizeof(T)==2) Cast(packed[kw*d.packStride],input,RoundMode::CAST_NONE,patchElements);
PipeBarrier<PIPE_V>();
}
Duplicate(acc,0.0f,lanes);PipeBarrier<PIPE_V>();
if(d.kh==3 && d.kw==3) Calculate<3,3>(acc,temp,packed,fw,lanes);
else if(d.kh==5 && d.kw==5) Calculate<5,5>(acc,temp,packed,fw,lanes);
else {
for(int32_t kh=0;kh<d.kh;++kh) for(int32_t kw=0;kw<d.kw;++kw) {
auto values=packed[kw*d.packStride+kh*d.dilation*d.outputPitch];
const float weight=DwCoefficientRead(fw,kh*d.kw+kw);
if constexpr(sizeof(T)==2){Axpy(acc,values,weight,lanes);PipeBarrier<PIPE_V>();}
else {Axpy(acc,values,weight,lanes);PipeBarrier<PIPE_V>();}
}
}
if(d.hasBias){Adds(acc,acc,bv,lanes);PipeBarrier<PIPE_V>();}
if constexpr(sizeof(T)==2) Cast(output,acc,RoundMode::CAST_RINT,lanes);
else DataCopy(output,acc,lanes);
Sync<HardEvent::V_MTE3>();
if(d.outputPitch==d.ow)DataCopyPad(ygm[(nc*d.oh+oy)*d.ow],output,DataCopyExtParams{1,uint32_t(count*sizeof(T)),0,0,0});
else DataCopyPad(ygm[(nc*d.oh+oy)*d.ow],output,DataCopyExtParams{uint16_t(rows),uint32_t(d.ow*sizeof(T)),0,0,0});
Sync<HardEvent::MTE3_V>();Sync<HardEvent::V_S>();
}
}
private:
DwStaticBuffer<0,16384> rawBuffer;DwStaticBuffer<16384,64000> packedBuffer;
DwStaticBuffer<80384,16384> accBuffer;DwStaticBuffer<96768,16384> tempBuffer;
DwStaticBuffer<113152,16384> outBuffer;DwStaticBuffer<129536,960> rawWeightBuffer;
DwStaticBuffer<130496,960> weightBuffer;DwStaticBuffer<131456,32> biasBuffer;
GlobalTensor<T>xgm,wgm,ygm;GlobalTensor<float>bgm;DwHeader d;
};
__aicore__ inline void ZeroSpatialColumns(LocalTensor<float> target,int32_t rows,int32_t width,uint64_t columns) {
SetMaskNorm();
for(int32_t block=0;block<width/8;++block) {
const uint64_t byte=(columns>>(block*8))&255;
if(!byte)continue;
const uint64_t mask=byte*uint64_t(0x0101010101010101);
const int32_t repeats=rows/8,tail=rows%8;
if(repeats) {
SetVectorMask<float>(0,mask);
Duplicate<float,false>(target[block*8],0.0f,uint64_t(64),uint8_t(repeats),uint16_t(width/8),uint16_t(width));
PipeBarrier<PIPE_V>();
}
if(tail) {
SetVectorMask<float>(0,mask&((uint64_t(1)<<(tail*8))-1));
Duplicate<float,false>(target[repeats*8*width+block*8],0.0f,uint64_t(64),1,uint16_t(width/8),uint16_t(width));
PipeBarrier<PIPE_V>();
}
}
ResetMask();SetMaskNorm();
}
template<class T,bool Common=false> class DepthwisePlane {
public:
__aicore__ inline uint64_t LowMask(int32_t count) {return count>=64?~uint64_t(0):count<=0?0:(uint64_t(1)<<count)-1;}
__aicore__ inline void Init(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,const DwHeader* td,GM_ADDR tiling) {
patternGm.SetGlobalBuffer((__gm__ uint32_t*)(tiling+sizeof(DwHeader)));
d=*td;if constexpr(Common){d.kh=3;d.kw=3;d.stride=1;d.pad=1;d.dilation=1;}
xgm.SetGlobalBuffer((__gm__ T*)x);wgm.SetGlobalBuffer((__gm__ T*)w);bgm.SetGlobalBuffer((__gm__ float*)b);ygm.SetGlobalBuffer((__gm__ T*)y);
}
template<int KH,int KW> __aicore__ inline void Calculate(LocalTensor<float> acc,LocalTensor<float> temp,LocalTensor<float> packed,LocalTensor<float> fw) {
#pragma unroll
for(int kh=0;kh<KH;++kh) {
const int32_t shift=kh*d.dilation-d.pad;
int32_t first=shift<0?(-shift+d.stride-1)/d.stride:0,last=(d.h-1-shift)/d.stride+1;
if(last>d.oh)last=d.oh;if(first>d.oh)first=d.oh;
const int32_t rows=last-first;if(rows<=0)continue;
const int32_t inputRow=first*d.stride+shift,destination=first*d.ow,source=(inputRow/d.stride)*d.ow;
const int32_t parity=inputRow%d.stride,lanes=rows*d.ow;
SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(lanes));
#pragma unroll
for(int kw=0;kw<KW;++kw) {
auto values=packed[(parity*KW+kw)*d.packStride+source];const float weight=DwCoefficientRead(fw,kh*KW+kw);
if constexpr(sizeof(T)==2){Axpy<float,float,false>(acc[destination],values,weight,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();}
else {Axpy<float,float,false>(acc[destination],values,weight,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();}
}
}
ResetMask();SetMaskNorm();
}
__aicore__ inline void LoadInput(LocalTensor<T> target,int64_t nc,int64_t plane) {
DataCopyPad(target,xgm[nc*plane],DataCopyExtParams{1,uint32_t(plane*sizeof(T)),0,0,0},
DataCopyPadExtParams<T>{true,uint8_t(d.pad),uint8_t(d.inputPitch-d.pad-plane),T(0)});
}
__aicore__ inline void Process() {
auto rawStorage=rawBuffer.template Get<T>();auto packed=packedBuffer.template Get<float>();
auto acc=accBuffer.template Get<float>();auto temp=tempBuffer.template Get<float>();auto output=outBuffer.template Get<T>();
auto rw=rawWeightBuffer.template Get<T>();auto fw=weightBuffer.template Get<float>();auto bt=biasBuffer.template Get<float>();
if constexpr(sizeof(T)==4){fw=rw.template ReinterpretCast<float>();output=acc.template ReinterpretCast<T>();}
auto pattern=patternBuffer.template Get<uint32_t>();
DataCopy(pattern,patternGm,d.kw*d.stride*256);Sync<HardEvent::MTE2_V>();
const int64_t plane=d.h*d.w;const int32_t alignment=32/sizeof(T),rawStride=20000/sizeof(T);
const int32_t outCount=d.oh*d.ow,lanes=(outCount+alignment-1)/alignment*alignment;
int64_t previousChannel=-1;float bv=0;int32_t slot=0;
const int64_t total=d.n*d.c,block=GetBlockIdx(),quotient=total/d.coreCount,remainder=total%d.coreCount;
const int64_t begin=block*quotient+(block<remainder?block:remainder),end=begin+quotient+(block<remainder);
const int32_t kernelElements=d.kh*d.kw,firstChannel=begin/d.n,lastChannel=(end-1)/d.n+1,channels=lastChannel-firstChannel;
const bool cacheWeights=end-begin>=4 && channels*kernelElements<=240 && channels<=32;
auto cacheBias=biasBuffer.template Get<float>();
if(cacheWeights) {
const int32_t count=channels*kernelElements,rounded=(count+alignment-1)/alignment*alignment;
DataCopyPad(rw,wgm[firstChannel*kernelElements],DataCopyExtParams{1,uint32_t(count*sizeof(T)),0,0,0},DataCopyPadExtParams<T>{true,0,uint8_t(rounded-count),T(0)});
if(d.hasBias)DataCopyPad(cacheBias,bgm[firstChannel],DataCopyExtParams{1,uint32_t(channels*4),0,0,0},DataCopyPadExtParams<float>{true,0,uint8_t((channels+7)/8*8-channels),0.0f});
Sync<HardEvent::MTE2_V>();
if constexpr(sizeof(T)==2)Cast(fw,rw,RoundMode::CAST_NONE,rounded);
Sync<HardEvent::V_S>();
}
for(int64_t task=begin;task<end;++task) {
const int64_t c=task/d.n,nc=(task%d.n)*d.c+c;const bool changed=c!=previousChannel;
const int32_t k=d.kh*d.kw,ka=(k+alignment-1)/alignment*alignment;
if(changed && !cacheWeights) {
DataCopyPad(rw,wgm[c*k],DataCopyExtParams{1,uint32_t(k*sizeof(T)),0,0,0},DataCopyPadExtParams<T>{true,0,uint8_t(ka-k),T(0)});
if(d.hasBias)DataCopyPad(bt,bgm[c],DataCopyExtParams{1,4,0,0,0},DataCopyPadExtParams<float>{true,0,7,0.0f});
}
auto raw=rawStorage[slot*rawStride];
if(task==begin)LoadInput(raw,nc,plane);
Sync<HardEvent::MTE2_V>();
if(changed) {
if(!cacheWeights){if constexpr(sizeof(T)==2)Cast(fw,rw,RoundMode::CAST_NONE,ka);Sync<HardEvent::V_S>();}
if(d.hasBias)bv=DwCoefficientRead(cacheBias,cacheWeights?c-firstChannel:0);previousChannel=c;
}
auto values=temp;
if constexpr(sizeof(T)==2){Cast(values,raw,RoundMode::CAST_NONE,d.inputPitch);PipeBarrier<PIPE_V>();}
else values=raw.template ReinterpretCast<float>();
if(sizeof(T)==4 && d.stride==2) {
for(int32_t kw=0;kw<d.kw;++kw) {
uint64_t selected=0;
GatherMask(temp,values,pattern[kw*256],true,uint32_t(d.inputPitch),GatherMaskParams{1,1,8,0},selected);
PipeBarrier<PIPE_V>();
const int32_t dx=kw*d.dilation-d.pad;
int32_t first=dx<0?(-dx+1)/2:0,last=(d.w-1-dx)/2+1;
if(last>d.ow)last=d.ow;if(first>d.ow)first=d.ow;
const uint64_t invalid=LowMask(d.ow)&~(LowMask(last)&~LowMask(first));
if(invalid) {
ZeroSpatialColumns(temp,d.h,d.ow,invalid);
}
const int32_t rowBlocks=d.ow/8;
DataCopy(packed[kw*d.packStride],temp,DataCopyParams{uint16_t((d.h+1)/2),uint16_t(rowBlocks),uint16_t(rowBlocks),0});
if(d.h>1)DataCopy(packed[(d.kw+kw)*d.packStride],temp[d.ow],DataCopyParams{uint16_t(d.h/2),uint16_t(rowBlocks),uint16_t(rowBlocks),0});
PipeBarrier<PIPE_V>();
}
} else {
for(int32_t parity=0;parity<d.stride;++parity)for(int32_t kw=0;kw<d.kw;++kw) {
const int32_t id=parity*d.kw+kw;uint64_t selected=0;
GatherMask(packed[id*d.packStride],values,pattern[id*256],true,uint32_t(d.inputPitch),GatherMaskParams{1,1,8,0},selected);
PipeBarrier<PIPE_V>();
const int32_t dx=kw*d.dilation-d.pad;
int32_t first=dx<0?(-dx+d.stride-1)/d.stride:0,last=(d.w-1-dx)/d.stride+1;
if(last>d.ow)last=d.ow;if(first>d.ow)first=d.ow;
const uint64_t invalid=LowMask(d.ow)&~(LowMask(last)&~LowMask(first));
if(invalid) {
const int32_t packedRows=(d.h-1-parity)/d.stride+1;
ZeroSpatialColumns(packed[id*d.packStride],packedRows,d.ow,invalid);
}
}
}
if(task+1<end) {
const int64_t next=task+1,nextNc=(next%d.n)*d.c+next/d.n;
Sync<HardEvent::V_MTE2>();
LoadInput(rawStorage[(slot^1)*rawStride],nextNc,plane);
}
Duplicate(acc,0.0f,lanes);PipeBarrier<PIPE_V>();
if(d.kh==3 && d.kw==3)Calculate<3,3>(acc,temp,packed,fw[cacheWeights?(c-firstChannel)*kernelElements:0]);
else if(d.kh==5 && d.kw==5)Calculate<5,5>(acc,temp,packed,fw[cacheWeights?(c-firstChannel)*kernelElements:0]);
else if(d.kh==1 && d.kw==1)Calculate<1,1>(acc,temp,packed,fw[cacheWeights?(c-firstChannel)*kernelElements:0]);
if(d.hasBias){Adds(acc,acc,bv,lanes);PipeBarrier<PIPE_V>();}
if constexpr(sizeof(T)==2)Cast(output,acc,RoundMode::CAST_RINT,lanes);
Sync<HardEvent::V_MTE3>();DataCopyPad(ygm[nc*outCount],output,DataCopyExtParams{1,uint32_t(outCount*sizeof(T)),0,0,0});
Sync<HardEvent::MTE3_V>();slot^=1;
}
}
private:
DwStaticBuffer<0,40000> rawBuffer;DwStaticBuffer<40000,10240> patternBuffer;DwStaticBuffer<65536,64000> packedBuffer;
DwStaticBuffer<129536,16384> accBuffer;DwStaticBuffer<145920,16448> tempBuffer;
DwStaticBuffer<162368,16384> outBuffer;DwStaticBuffer<178752,960> rawWeightBuffer;
DwStaticBuffer<179712,960> weightBuffer;DwStaticBuffer<191104,128> biasBuffer;
GlobalTensor<uint32_t>patternGm;GlobalTensor<T>xgm,wgm,ygm;GlobalTensor<float>bgm;DwHeader d;
};
template<class T> class DepthwiseViews {
public:
__aicore__ inline uint64_t LowMask(int32_t count) {return count>=64?~uint64_t(0):count<=0?0:(uint64_t(1)<<count)-1;}
__aicore__ inline void Init(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,const DwHeader* td,GM_ADDR tiling) {
patternGm.SetGlobalBuffer((__gm__ uint32_t*)(tiling+sizeof(DwHeader)));
d=*td;{d.kh=3;d.kw=3;d.stride=1;d.pad=1;d.dilation=1;}
xgm.SetGlobalBuffer((__gm__ T*)x);wgm.SetGlobalBuffer((__gm__ T*)w);bgm.SetGlobalBuffer((__gm__ float*)b);ygm.SetGlobalBuffer((__gm__ T*)y);
}
template<int KH,int KW> __aicore__ inline void Calculate(LocalTensor<float> acc,LocalTensor<float> temp,LocalTensor<float> packed,LocalTensor<float> fw) {
#pragma unroll
for(int kh=0;kh<KH;++kh) {
const int32_t shift=kh*d.dilation-d.pad;
int32_t first=shift<0?(-shift+d.stride-1)/d.stride:0,last=(d.h-1-shift)/d.stride+1;
if(last>d.oh)last=d.oh;if(first>d.oh)first=d.oh;
const int32_t rows=last-first;if(rows<=0)continue;
const int32_t inputRow=first*d.stride+shift,destination=first*d.ow,source=(inputRow/d.stride)*d.ow;
const int32_t parity=inputRow%d.stride,lanes=rows*d.ow;
SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(lanes));
#pragma unroll
for(int kw=0;kw<KW;++kw) {
auto values=packed[(parity*KW+kw)*d.packStride+source];const float weight=DwCoefficientRead(fw,kh*KW+kw);
if constexpr(sizeof(T)==2){Axpy<float,float,false>(acc[destination],values,weight,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();}
else {Axpy<float,float,false>(acc[destination],values,weight,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();}
}
}
ResetMask();SetMaskNorm();
}
__aicore__ inline void LoadViews(int64_t nc,int32_t slot,int64_t plane,int32_t rawViewStride) {
auto a=firstBuffer.template Get<T>();auto b=secondBuffer.template Get<T>();
const int64_t total=d.n*d.c*plane;
#pragma unroll
for(int32_t kw=0;kw<3;++kw) {
const int64_t start=nc*plane+kw-1;
const int32_t left=start<0?-start:0,right=start+plane>total?start+plane-total:0,copied=plane-left-right;
LocalTensor<T> target;
if constexpr(sizeof(T)==2)target=a[slot*16000+kw*rawViewStride];
else target=(slot?b:a)[kw*d.packStride];
const int32_t pitch=sizeof(T)==2?rawViewStride:d.packStride;
if(kw==1 && plane%(32/sizeof(T))==0)DataCopy(target,xgm[start],plane);
else DataCopyPad(target,xgm[start+left],DataCopyExtParams{1,uint32_t(copied*sizeof(T)),0,0,0},DataCopyPadExtParams<T>{true,uint8_t(left),uint8_t(pitch-left-copied),T(0)});
}
}
__aicore__ inline void Process() {
auto first=firstBuffer.template Get<T>();auto second=secondBuffer.template Get<float>();
auto acc=accBuffer.template Get<float>();auto temp=tempBuffer.template Get<float>();auto output=outBuffer.template Get<T>();
auto rw=rawWeightBuffer.template Get<T>();auto fw=weightBuffer.template Get<float>();auto bt=biasBuffer.template Get<float>();
if constexpr(sizeof(T)==4){fw=rw.template ReinterpretCast<float>();output=acc.template ReinterpretCast<T>();}
const int64_t plane=d.h*d.w;const int32_t alignment=32/sizeof(T),rawViewStride=(plane+alignment-1)/alignment*alignment;
const int32_t outCount=d.oh*d.ow,lanes=(outCount+alignment-1)/alignment*alignment;
int64_t previousChannel=-1;float bv=0;int32_t slot=0;
const int64_t perCore=(d.n*d.c+d.coreCount-1)/d.coreCount;
const int64_t begin=GetBlockIdx()*perCore,end=begin+perCore<d.n*d.c?begin+perCore:d.n*d.c;
for(int64_t task=begin;task<end;++task) {
const int64_t c=task/d.n,nc=(task%d.n)*d.c+c;const bool changed=c!=previousChannel;
const int32_t k=9,ka=(k+alignment-1)/alignment*alignment;
if(changed) {
DataCopyPad(rw,wgm[c*k],DataCopyExtParams{1,uint32_t(k*sizeof(T)),0,0,0},DataCopyPadExtParams<T>{true,0,uint8_t(ka-k),T(0)});
if(d.hasBias)DataCopyPad(bt,bgm[c],DataCopyExtParams{1,4,0,0,0},DataCopyPadExtParams<float>{true,0,7,0.0f});
}
if(task==begin)LoadViews(nc,slot,plane,rawViewStride);
Sync<HardEvent::MTE2_V>();
if(changed) {
if constexpr(sizeof(T)==2)Cast(fw,rw,RoundMode::CAST_NONE,ka);
Sync<HardEvent::V_S>();if(d.hasBias)bv=DwCoefficientRead(bt,0);previousChannel=c;
}
auto packed=second;
if constexpr(sizeof(T)==4)packed=(slot?second:first.template ReinterpretCast<float>());
#pragma unroll
for(int32_t kw=0;kw<3;++kw) {
if constexpr(sizeof(T)==2){Cast(packed[kw*d.packStride],first[slot*16000+kw*rawViewStride],RoundMode::CAST_NONE,rawViewStride);PipeBarrier<PIPE_V>();}
const uint64_t invalid=kw==0?uint64_t(1):kw==2?(uint64_t(1)<<(d.ow-1)):0;
if(invalid) {
ZeroSpatialColumns(packed[kw*d.packStride],d.h,d.ow,invalid);
}
}
if(task+1<end){const int64_t next=task+1;Sync<HardEvent::V_MTE2>();LoadViews((next%d.n)*d.c+next/d.n,slot^1,plane,rawViewStride);}
Duplicate(acc,0.0f,lanes);PipeBarrier<PIPE_V>();Calculate<3,3>(acc,temp,packed,fw);
if(d.hasBias){Adds(acc,acc,bv,lanes);PipeBarrier<PIPE_V>();}
if constexpr(sizeof(T)==2)Cast(output,acc,RoundMode::CAST_RINT,lanes);
Sync<HardEvent::V_MTE3>();if(outCount%alignment==0)DataCopy(ygm[nc*outCount],output,outCount);else DataCopyPad(ygm[nc*outCount],output,DataCopyExtParams{1,uint32_t(outCount*sizeof(T)),0,0,0});
Sync<HardEvent::MTE3_V>();slot^=1;
}
}
private:
DwStaticBuffer<0,64000> firstBuffer;DwStaticBuffer<64000,64000> secondBuffer;
DwStaticBuffer<128000,16384> accBuffer;DwStaticBuffer<144384,16448> tempBuffer;
DwStaticBuffer<160832,16384> outBuffer;DwStaticBuffer<177216,960> rawWeightBuffer;
DwStaticBuffer<178176,960> weightBuffer;DwStaticBuffer<179136,32> biasBuffer;
GlobalTensor<uint32_t>patternGm;GlobalTensor<T>xgm,wgm,ygm;GlobalTensor<float>bgm;DwHeader d;
};
template<class T> class DepthwisePaddedViews {
public:
__aicore__ inline uint64_t LowMask(int32_t count) {return count>=64?~uint64_t(0):count<=0?0:(uint64_t(1)<<count)-1;}
__aicore__ inline void Init(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,const DwHeader* td,GM_ADDR tiling) {
patternGm.SetGlobalBuffer((__gm__ uint32_t*)(tiling+sizeof(DwHeader)));
d=*td;{d.kh=3;d.kw=3;d.stride=1;d.pad=1;d.dilation=1;}
xgm.SetGlobalBuffer((__gm__ T*)x);wgm.SetGlobalBuffer((__gm__ T*)w);bgm.SetGlobalBuffer((__gm__ float*)b);ygm.SetGlobalBuffer((__gm__ T*)y);
}
template<int KH,int KW> __aicore__ inline void Calculate(LocalTensor<float> acc,LocalTensor<float> temp,LocalTensor<float> packed,LocalTensor<float> fw) {
#pragma unroll
for(int kh=0;kh<KH;++kh) {
const int32_t shift=kh*d.dilation-d.pad;
int32_t first=shift<0?(-shift+d.stride-1)/d.stride:0,last=(d.h-1-shift)/d.stride+1;
if(last>d.oh)last=d.oh;if(first>d.oh)first=d.oh;
const int32_t rows=last-first;if(rows<=0)continue;
const int32_t inputRow=first*d.stride+shift,destination=first*d.outputPitch,source=(inputRow/d.stride)*d.outputPitch;
const int32_t parity=inputRow%d.stride,lanes=rows*d.outputPitch;
SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(lanes));
#pragma unroll
for(int kw=0;kw<KW;++kw) {
auto values=packed[(parity*KW+kw)*d.packStride+source];const float weight=DwCoefficientRead(fw,kh*KW+kw);
if constexpr(sizeof(T)==2){Axpy<float,float,false>(acc[destination],values,weight,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();}
else {Axpy<float,float,false>(acc[destination],values,weight,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();}
}
}
ResetMask();SetMaskNorm();
}
__aicore__ inline void LoadViews(int64_t nc,int32_t slot,int64_t plane,int32_t rawViewStride) {
auto storage=firstBuffer.template Get<T>();
#pragma unroll
for(int32_t kw=0;kw<3;++kw) {
const int32_t shift=kw-1,left=shift<0?-shift:0,sourceColumn=shift+left;
int32_t copied=d.w-sourceColumn;if(copied>d.ow-left)copied=d.ow-left;
const int32_t right=d.outputPitch-left-copied;
DataCopyPad(storage[slot*16000+kw*rawViewStride],xgm[nc*plane+sourceColumn],
DataCopyExtParams{uint16_t(d.h),uint32_t(copied*sizeof(T)),uint32_t((d.w-copied)*sizeof(T)),0,0},
DataCopyPadExtParams<T>{true,uint8_t(left),uint8_t(right),T(0)});
}
}
__aicore__ inline void Process() {
auto first=firstBuffer.template Get<T>();auto second=secondBuffer.template Get<float>();
auto acc=accBuffer.template Get<float>();auto temp=tempBuffer.template Get<float>();auto output=outBuffer.template Get<T>();
auto rw=rawWeightBuffer.template Get<T>();auto fw=weightBuffer.template Get<float>();auto bt=biasBuffer.template Get<float>();
if constexpr(sizeof(T)==4){fw=rw.template ReinterpretCast<float>();output=acc.template ReinterpretCast<T>();}
const int64_t plane=d.h*d.w;const int32_t alignment=32/sizeof(T),rawViewStride=d.h*d.outputPitch;
const int32_t outCount=d.oh*d.ow,lanes=d.oh*d.outputPitch;
int64_t previousChannel=-1;float bv=0;int32_t slot=0;
const int64_t perCore=(d.n*d.c+d.coreCount-1)/d.coreCount;
const int64_t begin=GetBlockIdx()*perCore,end=begin+perCore<d.n*d.c?begin+perCore:d.n*d.c;
for(int64_t task=begin;task<end;++task) {
const int64_t c=task/d.n,nc=(task%d.n)*d.c+c;const bool changed=c!=previousChannel;
const int32_t k=9,ka=(k+alignment-1)/alignment*alignment;
if(changed) {
DataCopyPad(rw,wgm[c*k],DataCopyExtParams{1,uint32_t(k*sizeof(T)),0,0,0},DataCopyPadExtParams<T>{true,0,uint8_t(ka-k),T(0)});
if(d.hasBias)DataCopyPad(bt,bgm[c],DataCopyExtParams{1,4,0,0,0},DataCopyPadExtParams<float>{true,0,7,0.0f});
}
if(task==begin)LoadViews(nc,slot,plane,rawViewStride);
Sync<HardEvent::MTE2_V>();
if(changed) {
if constexpr(sizeof(T)==2)Cast(fw,rw,RoundMode::CAST_NONE,ka);
Sync<HardEvent::V_S>();if(d.hasBias)bv=DwCoefficientRead(bt,0);previousChannel=c;
}
auto packed=second;
if constexpr(sizeof(T)==4)packed=(slot?second:first.template ReinterpretCast<float>());
#pragma unroll
for(int32_t kw=0;kw<3;++kw) {
if constexpr(sizeof(T)==2){Cast(packed[kw*d.packStride],first[slot*16000+kw*rawViewStride],RoundMode::CAST_NONE,rawViewStride);PipeBarrier<PIPE_V>();}
}
if(task+1<end){const int64_t next=task+1;Sync<HardEvent::V_MTE2>();LoadViews((next%d.n)*d.c+next/d.n,slot^1,plane,rawViewStride);}
Duplicate(acc,0.0f,lanes);PipeBarrier<PIPE_V>();Calculate<3,3>(acc,temp,packed,fw);
if(d.hasBias){Adds(acc,acc,bv,lanes);PipeBarrier<PIPE_V>();}
if constexpr(sizeof(T)==2)Cast(output,acc,RoundMode::CAST_RINT,lanes);
Sync<HardEvent::V_MTE3>();DataCopyPad(ygm[nc*outCount],output,DataCopyExtParams{uint16_t(d.oh),uint32_t(d.ow*sizeof(T)),0,0,0});
Sync<HardEvent::MTE3_V>();slot^=1;
}
}
private:
DwStaticBuffer<0,64000> firstBuffer;DwStaticBuffer<64000,64000> secondBuffer;
DwStaticBuffer<128000,32768> accBuffer;DwStaticBuffer<160768,32> tempBuffer;
DwStaticBuffer<160800,16384> outBuffer;DwStaticBuffer<177184,960> rawWeightBuffer;
DwStaticBuffer<178144,960> weightBuffer;DwStaticBuffer<179104,32> biasBuffer;
GlobalTensor<uint32_t>patternGm;GlobalTensor<T>xgm,wgm,ygm;GlobalTensor<float>bgm;DwHeader d;
};
template<class T> class DepthwisePadded {
public:
__aicore__ inline uint64_t LowMask(int32_t count) {return count>=64?~uint64_t(0):count<=0?0:(uint64_t(1)<<count)-1;}
__aicore__ inline void Init(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,const DwHeader* td,GM_ADDR tiling) {
patternGm.SetGlobalBuffer((__gm__ uint32_t*)(tiling+sizeof(DwHeader)));
d=*td;xgm.SetGlobalBuffer((__gm__ T*)x);wgm.SetGlobalBuffer((__gm__ T*)w);bgm.SetGlobalBuffer((__gm__ float*)b);ygm.SetGlobalBuffer((__gm__ T*)y);
}
template<int KH,int KW> __aicore__ inline void Calculate(LocalTensor<float> acc,LocalTensor<float> temp,LocalTensor<float> packed,LocalTensor<float> fw) {
#pragma unroll
for(int kh=0;kh<KH;++kh) {
const int32_t shift=kh*d.dilation-d.pad;
int32_t first=shift<0?(-shift+d.stride-1)/d.stride:0,last=(d.h-1-shift)/d.stride+1;
if(last>d.oh)last=d.oh;if(first>d.oh)first=d.oh;
const int32_t rows=last-first;if(rows<=0)continue;
const int32_t inputRow=first*d.stride+shift,destination=first*d.outputPitch,source=(inputRow/d.stride)*d.outputPitch;
const int32_t parity=inputRow%d.stride,lanes=rows*d.outputPitch;
SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(lanes));
#pragma unroll
for(int kw=0;kw<KW;++kw) {
auto values=packed[(parity*KW+kw)*d.packStride+source];const float weight=DwCoefficientRead(fw,kh*KW+kw);
if constexpr(sizeof(T)==2){Axpy<float,float,false>(acc[destination],values,weight,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();}
else {Axpy<float,float,false>(acc[destination],values,weight,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();}
}
}
ResetMask();SetMaskNorm();
}
__aicore__ inline void Process() {
auto raw=rawBuffer.template Get<T>();auto packed=packedBuffer.template Get<float>();
auto acc=accBuffer.template Get<float>();auto temp=tempBuffer.template Get<float>();auto output=outBuffer.template Get<T>();
auto rw=rawWeightBuffer.template Get<T>();auto fw=weightBuffer.template Get<float>();
if constexpr(sizeof(T)==4)fw=rw.template ReinterpretCast<float>();
auto pattern=patternBuffer.template Get<uint32_t>();
DataCopy(pattern,patternGm,d.kw*d.stride*256);Sync<HardEvent::MTE2_V>();
if constexpr(sizeof(T)==4)output=acc.template ReinterpretCast<T>();
const int64_t plane=d.h*d.w;const int32_t alignment=32/sizeof(T);
const int32_t outCount=d.oh*d.ow,lanes=d.oh*d.outputPitch;
int64_t previousChannel=-1;float bv=0;
const int64_t total=d.n*d.c,block=GetBlockIdx(),quotient=total/d.coreCount,remainder=total%d.coreCount;
const int64_t begin=block*quotient+(block<remainder?block:remainder),end=begin+quotient+(block<remainder);
const int32_t kernelElements=d.kh*d.kw,firstChannel=begin/d.n,lastChannel=(end-1)/d.n+1,channels=lastChannel-firstChannel;
const bool cacheWeights=channels*kernelElements<=240 && channels<=32;
auto cacheBias=biasBuffer.template Get<float>();
if(cacheWeights) {
const int32_t count=channels*kernelElements,rounded=(count+alignment-1)/alignment*alignment;
DataCopyPad(rw,wgm[firstChannel*kernelElements],DataCopyExtParams{1,uint32_t(count*sizeof(T)),0,0,0},DataCopyPadExtParams<T>{true,0,uint8_t(rounded-count),T(0)});
if(d.hasBias)DataCopyPad(cacheBias,bgm[firstChannel],DataCopyExtParams{1,uint32_t(channels*4),0,0,0},DataCopyPadExtParams<float>{true,0,uint8_t((channels+7)/8*8-channels),0.0f});
Sync<HardEvent::MTE2_V>();
if constexpr(sizeof(T)==2)Cast(fw,rw,RoundMode::CAST_NONE,rounded);
Sync<HardEvent::V_S>();
}
for(int64_t task=begin;task<end;++task) {
const int64_t c=task/d.n,nc=(task%d.n)*d.c+c;
if(c!=previousChannel) {
if(!cacheWeights) {
const int32_t count=kernelElements,rounded=(count+alignment-1)/alignment*alignment;
DataCopyPad(rw,wgm[c*kernelElements],DataCopyExtParams{1,uint32_t(count*sizeof(T)),0,0,0},DataCopyPadExtParams<T>{true,0,uint8_t(rounded-count),T(0)});
if(d.hasBias)DataCopyPad(cacheBias,bgm[c],DataCopyExtParams{1,4,0,0,0},DataCopyPadExtParams<float>{true,0,7,0.0f});
Sync<HardEvent::MTE2_V>();
if constexpr(sizeof(T)==2)Cast(fw,rw,RoundMode::CAST_NONE,rounded);
Sync<HardEvent::V_S>();
}
if(d.hasBias)bv=DwCoefficientRead(cacheBias,cacheWeights?c-firstChannel:0);
previousChannel=c;
}
LocalTensor<T> input;
if constexpr(sizeof(T)==2)input=raw;
else input=temp.template ReinterpretCast<T>();
const int32_t inputCount=d.h*d.inputPitch,trailing=d.inputPitch-d.pad-d.w;
Duplicate(input,T(0),inputCount);Sync<HardEvent::V_MTE2>();
DataCopyPad(input,xgm[nc*plane],DataCopyExtParams{uint16_t(d.h),uint32_t(d.w*sizeof(T)),0,uint32_t(trailing/alignment),0},
DataCopyPadExtParams<T>{true,uint8_t(d.pad),uint8_t(trailing%alignment),T(0)});
Sync<HardEvent::MTE2_V>();
if constexpr(sizeof(T)==2){Cast(temp,input,RoundMode::CAST_NONE,inputCount);PipeBarrier<PIPE_V>();}
if(sizeof(T)==4 && d.stride==2 && d.h*d.outputPitch<=4096) {
auto allRows=raw.template ReinterpretCast<float>();
const int32_t rowBlocks=d.outputPitch/8;
for(int32_t kw=0;kw<d.kw;++kw) {
uint64_t selected=0;
GatherMask(allRows,temp,pattern[kw*256],true,uint32_t(inputCount),GatherMaskParams{1,1,8,0},selected);PipeBarrier<PIPE_V>();
DataCopy(packed[kw*d.packStride],allRows,DataCopyParams{uint16_t((d.h+1)/2),uint16_t(rowBlocks),uint16_t(rowBlocks),0});
if(d.h>1)DataCopy(packed[(d.kw+kw)*d.packStride],allRows[d.outputPitch],DataCopyParams{uint16_t(d.h/2),uint16_t(rowBlocks),uint16_t(rowBlocks),0});
PipeBarrier<PIPE_V>();
}
} else {
for(int32_t id=0;id<d.kw*d.stride;++id) {
uint64_t selected=0;
GatherMask(packed[id*d.packStride],temp,pattern[id*256],true,uint32_t(inputCount),GatherMaskParams{1,1,8,0},selected);
PipeBarrier<PIPE_V>();
}
}
Duplicate(acc,0.0f,lanes);PipeBarrier<PIPE_V>();
if(d.kh==3 && d.kw==3)Calculate<3,3>(acc,temp,packed,fw[cacheWeights?(c-firstChannel)*kernelElements:0]);
else if(d.kh==5 && d.kw==5)Calculate<5,5>(acc,temp,packed,fw[cacheWeights?(c-firstChannel)*kernelElements:0]);
else if(d.kh==1 && d.kw==1)Calculate<1,1>(acc,temp,packed,fw[cacheWeights?(c-firstChannel)*kernelElements:0]);
if(d.hasBias){Adds(acc,acc,bv,lanes);PipeBarrier<PIPE_V>();}
if constexpr(sizeof(T)==2)Cast(output,acc,RoundMode::CAST_RINT,lanes);
Sync<HardEvent::V_MTE3>();
DataCopyPad(ygm[nc*outCount],output,DataCopyExtParams{uint16_t(d.oh),uint32_t(d.ow*sizeof(T)),0,0,0});
Sync<HardEvent::MTE3_V>();
}
}
private:
DwStaticBuffer<0,16384> rawBuffer;DwStaticBuffer<16384,64000> packedBuffer;
DwStaticBuffer<80384,32768> accBuffer;DwStaticBuffer<113152,32768> tempBuffer;
DwStaticBuffer<145920,32768> outBuffer;DwStaticBuffer<178688,960> rawWeightBuffer;
DwStaticBuffer<179648,960> weightBuffer;DwStaticBuffer<191104,128> biasBuffer;
DwStaticBuffer<180640,10240> patternBuffer;
GlobalTensor<uint32_t>patternGm;GlobalTensor<T>xgm,wgm,ygm;GlobalTensor<float>bgm;DwHeader d;
};
template<class T> class DepthwiseNativeHalfPlane {
public:
__aicore__ inline uint64_t LowMask(int32_t count) {return count>=64?~uint64_t(0):count<=0?0:(uint64_t(1)<<count)-1;}
__aicore__ inline void Init(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,const DwHeader* td,GM_ADDR tiling) {
patternGm.SetGlobalBuffer((__gm__ uint32_t*)(tiling+sizeof(DwHeader)));
d=*td;if constexpr(false){d.kh=3;d.kw=3;d.stride=1;d.pad=1;d.dilation=1;}
xgm.SetGlobalBuffer((__gm__ T*)x);wgm.SetGlobalBuffer((__gm__ T*)w);bgm.SetGlobalBuffer((__gm__ float*)b);ygm.SetGlobalBuffer((__gm__ T*)y);
}
template<int KH,int KW> __aicore__ inline void Calculate(LocalTensor<float> acc,LocalTensor<float> temp,LocalTensor<T> packed,LocalTensor<T> fw) {
#pragma unroll
for(int kh=0;kh<KH;++kh) {
const int32_t shift=kh*d.dilation-d.pad;
int32_t first=shift<0?(-shift+d.stride-1)/d.stride:0,last=(d.h-1-shift)/d.stride+1;
if(last>d.oh)last=d.oh;if(first>d.oh)first=d.oh;
const int32_t rows=last-first;if(rows<=0)continue;
const int32_t inputRow=first*d.stride+shift,destination=first*d.ow,source=(inputRow/d.stride)*d.ow;
const int32_t parity=inputRow%d.stride,lanes=rows*d.ow;
SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(lanes));
#pragma unroll
for(int kw=0;kw<KW;++kw) {
auto values=packed[(parity*KW+kw)*d.packStride+source];const T weight=DwCoefficientRead(fw,kh*KW+kw);
if constexpr(sizeof(T)==2){Axpy<float,T,false>(acc[destination],values,weight,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();}
else {Axpy<float,float,false>(acc[destination],values,weight,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();}
}
}
ResetMask();SetMaskNorm();
}
__aicore__ inline void LoadInput(LocalTensor<T> target,int64_t nc,int64_t plane) {
DataCopyPad(target,xgm[nc*plane],DataCopyExtParams{1,uint32_t(plane*sizeof(T)),0,0,0},
DataCopyPadExtParams<T>{true,uint8_t(d.pad),uint8_t(d.inputPitch-d.pad-plane),T(0)});
}
__aicore__ inline void Process() {
auto rawStorage=rawBuffer.template Get<T>();auto packed=packedBuffer.template Get<T>();
auto acc=accBuffer.template Get<float>();auto temp=tempBuffer.template Get<float>();auto output=outBuffer.template Get<T>();
auto rw=rawWeightBuffer.template Get<T>();auto fw=rw;auto bt=biasBuffer.template Get<float>();
if constexpr(sizeof(T)==4){fw=rw.template ReinterpretCast<float>();output=acc.template ReinterpretCast<T>();}
auto pattern=patternBuffer.template Get<uint32_t>();
DataCopy(pattern,patternGm,d.kw*d.stride*256);Sync<HardEvent::MTE2_V>();
const int64_t plane=d.h*d.w;const int32_t alignment=32/sizeof(T),rawStride=20000/sizeof(T);
const int32_t outCount=d.oh*d.ow,lanes=(outCount+alignment-1)/alignment*alignment;
int64_t previousChannel=-1;float bv=0;int32_t slot=0;
const int64_t perCore=(d.n*d.c+d.coreCount-1)/d.coreCount;
const int64_t begin=GetBlockIdx()*perCore,end=begin+perCore<d.n*d.c?begin+perCore:d.n*d.c;
for(int64_t task=begin;task<end;++task) {
const int64_t c=task/d.n,nc=(task%d.n)*d.c+c;const bool changed=c!=previousChannel;
const int32_t k=d.kh*d.kw,ka=(k+alignment-1)/alignment*alignment;
if(changed) {
DataCopyPad(rw,wgm[c*k],DataCopyExtParams{1,uint32_t(k*sizeof(T)),0,0,0},DataCopyPadExtParams<T>{true,0,uint8_t(ka-k),T(0)});
if(d.hasBias)DataCopyPad(bt,bgm[c],DataCopyExtParams{1,4,0,0,0},DataCopyPadExtParams<float>{true,0,7,0.0f});
}
auto raw=rawStorage[slot*rawStride];
if(task==begin)LoadInput(raw,nc,plane);
Sync<HardEvent::MTE2_V>();
if(changed) {
Sync<HardEvent::V_S>();if(d.hasBias)bv=DwCoefficientRead(bt,0);previousChannel=c;
}
auto values=raw;
for(int32_t parity=0;parity<d.stride;++parity)for(int32_t kw=0;kw<d.kw;++kw) {
const int32_t id=parity*d.kw+kw;uint64_t selected=0;
GatherMask(packed[id*d.packStride],values,pattern.template ReinterpretCast<uint16_t>()[id*512],true,uint32_t(d.inputPitch),GatherMaskParams{1,1,8,0},selected);
PipeBarrier<PIPE_V>();
const int32_t dx=kw*d.dilation-d.pad;
int32_t first=dx<0?(-dx+d.stride-1)/d.stride:0,last=(d.w-1-dx)/d.stride+1;
if(last>d.ow)last=d.ow;if(first>d.ow)first=d.ow;
const uint64_t invalid=LowMask(d.ow)&~(LowMask(last)&~LowMask(first));
if(invalid) {
SetMaskNorm();SetVectorMask<T>(0,invalid);
const int32_t packedRows=(d.h-1-parity)/d.stride+1;
for(int32_t row=0;row<packedRows;row+=255) {
const int32_t count=packedRows-row<255?packedRows-row:255;
Duplicate<T,false>(packed[id*d.packStride+row*d.ow],T(0),uint64_t(64),uint8_t(count),1,uint8_t(d.ow/16));
PipeBarrier<PIPE_V>();
}
ResetMask();SetMaskNorm();
}
}
if(task+1<end) {
const int64_t next=task+1,nextNc=(next%d.n)*d.c+next/d.n;
Sync<HardEvent::V_MTE2>();
LoadInput(rawStorage[(slot^1)*rawStride],nextNc,plane);
}
Duplicate(acc,0.0f,lanes);PipeBarrier<PIPE_V>();
if(d.kh==3 && d.kw==3)Calculate<3,3>(acc,temp,packed,fw);
else if(d.kh==5 && d.kw==5)Calculate<5,5>(acc,temp,packed,fw);
else if(d.kh==1 && d.kw==1)Calculate<1,1>(acc,temp,packed,fw);
if(d.hasBias){Adds(acc,acc,bv,lanes);PipeBarrier<PIPE_V>();}
if constexpr(sizeof(T)==2)Cast(output,acc,RoundMode::CAST_RINT,lanes);
Sync<HardEvent::V_MTE3>();DataCopyPad(ygm[nc*outCount],output,DataCopyExtParams{1,uint32_t(outCount*sizeof(T)),0,0,0});
Sync<HardEvent::MTE3_V>();slot^=1;
}
}
private:
DwStaticBuffer<0,40000> rawBuffer;DwStaticBuffer<40000,10240> patternBuffer;DwStaticBuffer<65536,64000> packedBuffer;
DwStaticBuffer<129536,16384> accBuffer;DwStaticBuffer<145920,16448> tempBuffer;
DwStaticBuffer<162368,16384> outBuffer;DwStaticBuffer<178752,960> rawWeightBuffer;
DwStaticBuffer<179712,960> weightBuffer;DwStaticBuffer<180672,32> biasBuffer;
GlobalTensor<uint32_t>patternGm;GlobalTensor<T>xgm,wgm,ygm;GlobalTensor<float>bgm;DwHeader d;
};
template<class T> class DepthwiseNativeHalfPadded {
public:
__aicore__ inline uint64_t LowMask(int32_t count) {return count>=64?~uint64_t(0):count<=0?0:(uint64_t(1)<<count)-1;}
__aicore__ inline void Init(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,const DwHeader* td,GM_ADDR tiling) {
patternGm.SetGlobalBuffer((__gm__ uint32_t*)(tiling+sizeof(DwHeader)));
d=*td;xgm.SetGlobalBuffer((__gm__ T*)x);wgm.SetGlobalBuffer((__gm__ T*)w);bgm.SetGlobalBuffer((__gm__ float*)b);ygm.SetGlobalBuffer((__gm__ T*)y);
}
template<int KH,int KW> __aicore__ inline void Calculate(LocalTensor<float> acc,LocalTensor<float> temp,LocalTensor<T> packed,LocalTensor<T> fw) {
#pragma unroll
for(int kh=0;kh<KH;++kh) {
const int32_t shift=kh*d.dilation-d.pad;
int32_t first=shift<0?(-shift+d.stride-1)/d.stride:0,last=(d.h-1-shift)/d.stride+1;
if(last>d.oh)last=d.oh;if(first>d.oh)first=d.oh;
const int32_t rows=last-first;if(rows<=0)continue;
const int32_t inputRow=first*d.stride+shift,destination=first*d.outputPitch,source=(inputRow/d.stride)*d.outputPitch;
const int32_t parity=inputRow%d.stride,lanes=rows*d.outputPitch;
SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(lanes));
#pragma unroll
for(int kw=0;kw<KW;++kw) {
auto values=packed[(parity*KW+kw)*d.packStride+source];const T weight=DwCoefficientRead(fw,kh*KW+kw);
if constexpr(sizeof(T)==2){Axpy<float,T,false>(acc[destination],values,weight,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();}
else {Axpy<float,float,false>(acc[destination],values,weight,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();}
}
}
ResetMask();SetMaskNorm();
}
__aicore__ inline void Process() {
auto raw=rawBuffer.template Get<T>();auto packed=packedBuffer.template Get<T>();
auto acc=accBuffer.template Get<float>();auto temp=tempBuffer.template Get<float>();auto output=outBuffer.template Get<T>();
auto rw=rawWeightBuffer.template Get<T>();auto fw=rw;
if constexpr(sizeof(T)==4)fw=rw.template ReinterpretCast<float>();
auto pattern=patternBuffer.template Get<uint32_t>();
DataCopy(pattern,patternGm,d.kw*d.stride*256);Sync<HardEvent::MTE2_V>();
if constexpr(sizeof(T)==4)output=acc.template ReinterpretCast<T>();
const int64_t plane=d.h*d.w;const int32_t alignment=32/sizeof(T);
const int32_t outCount=d.oh*d.ow,lanes=d.oh*d.outputPitch;
int64_t previousChannel=-1;float bv=0;
const int64_t total=d.n*d.c,block=GetBlockIdx(),quotient=total/d.coreCount,remainder=total%d.coreCount;
const int64_t begin=block*quotient+(block<remainder?block:remainder),end=begin+quotient+(block<remainder);
const int32_t kernelElements=d.kh*d.kw,firstChannel=begin/d.n,lastChannel=(end-1)/d.n+1,channels=lastChannel-firstChannel;
const bool cacheWeights=channels*kernelElements<=240 && channels<=32;
auto cacheBias=biasBuffer.template Get<float>();
if(cacheWeights) {
const int32_t count=channels*kernelElements,rounded=(count+alignment-1)/alignment*alignment;
DataCopyPad(rw,wgm[firstChannel*kernelElements],DataCopyExtParams{1,uint32_t(count*sizeof(T)),0,0,0},DataCopyPadExtParams<T>{true,0,uint8_t(rounded-count),T(0)});
if(d.hasBias)DataCopyPad(cacheBias,bgm[firstChannel],DataCopyExtParams{1,uint32_t(channels*4),0,0,0},DataCopyPadExtParams<float>{true,0,uint8_t((channels+7)/8*8-channels),0.0f});
Sync<HardEvent::MTE2_V>();
Sync<HardEvent::V_S>();
}
for(int64_t task=begin;task<end;++task) {
const int64_t c=task/d.n,nc=(task%d.n)*d.c+c;
if(c!=previousChannel) {
if(!cacheWeights) {
const int32_t count=kernelElements,rounded=(count+alignment-1)/alignment*alignment;
DataCopyPad(rw,wgm[c*kernelElements],DataCopyExtParams{1,uint32_t(count*sizeof(T)),0,0,0},DataCopyPadExtParams<T>{true,0,uint8_t(rounded-count),T(0)});
if(d.hasBias)DataCopyPad(cacheBias,bgm[c],DataCopyExtParams{1,4,0,0,0},DataCopyPadExtParams<float>{true,0,7,0.0f});
Sync<HardEvent::MTE2_V>();
Sync<HardEvent::V_S>();
}
if(d.hasBias)bv=DwCoefficientRead(cacheBias,cacheWeights?c-firstChannel:0);
previousChannel=c;
}
LocalTensor<T> input;
if constexpr(sizeof(T)==2)input=raw;
else input=temp.template ReinterpretCast<T>();
const int32_t inputCount=d.h*d.inputPitch,trailing=d.inputPitch-d.pad-d.w;
Duplicate(input,T(0),inputCount);Sync<HardEvent::V_MTE2>();
DataCopyPad(input,xgm[nc*plane],DataCopyExtParams{uint16_t(d.h),uint32_t(d.w*sizeof(T)),0,uint32_t(trailing/alignment),0},
DataCopyPadExtParams<T>{true,uint8_t(d.pad),uint8_t(trailing%alignment),T(0)});
Sync<HardEvent::MTE2_V>();
for(int32_t id=0;id<d.kw*d.stride;++id) {
uint64_t selected=0;
GatherMask(packed[id*d.packStride],input,pattern.template ReinterpretCast<uint16_t>()[id*512],true,uint32_t(inputCount),GatherMaskParams{1,1,8,0},selected);
PipeBarrier<PIPE_V>();
}
Duplicate(acc,0.0f,lanes);PipeBarrier<PIPE_V>();
if(d.kh==3 && d.kw==3)Calculate<3,3>(acc,temp,packed,fw[cacheWeights?(c-firstChannel)*kernelElements:0]);
else if(d.kh==5 && d.kw==5)Calculate<5,5>(acc,temp,packed,fw[cacheWeights?(c-firstChannel)*kernelElements:0]);
else if(d.kh==1 && d.kw==1)Calculate<1,1>(acc,temp,packed,fw[cacheWeights?(c-firstChannel)*kernelElements:0]);
if(d.hasBias){Adds(acc,acc,bv,lanes);PipeBarrier<PIPE_V>();}
if constexpr(sizeof(T)==2)Cast(output,acc,RoundMode::CAST_RINT,lanes);
Sync<HardEvent::V_MTE3>();
DataCopyPad(ygm[nc*outCount],output,DataCopyExtParams{uint16_t(d.oh),uint32_t(d.ow*sizeof(T)),0,0,0});
Sync<HardEvent::MTE3_V>();
}
}
private:
DwStaticBuffer<0,16384> rawBuffer;DwStaticBuffer<16384,64000> packedBuffer;
DwStaticBuffer<80384,32768> accBuffer;DwStaticBuffer<113152,32768> tempBuffer;
DwStaticBuffer<145920,32768> outBuffer;DwStaticBuffer<178688,960> rawWeightBuffer;
DwStaticBuffer<179648,960> weightBuffer;DwStaticBuffer<191104,128> biasBuffer;
DwStaticBuffer<180640,10240> patternBuffer;
GlobalTensor<uint32_t>patternGm;GlobalTensor<T>xgm,wgm,ygm;GlobalTensor<float>bgm;DwHeader d;
};
template<class T> class DepthwiseLeanViews {
public:
__aicore__ inline void Init(GM_ADDR x,GM_ADDR weights,GM_ADDR bias,GM_ADDR y,GM_ADDR tiling) {
const auto* header=(__gm__ DwHeader*)tiling;
n=header->n;c=header->c;h=header->h;w=header->w;hasBias=header->hasBias;cores=header->coreCount;
xgm.SetGlobalBuffer((__gm__ T*)x);wgm.SetGlobalBuffer((__gm__ T*)weights);
bgm.SetGlobalBuffer((__gm__ float*)bias);ygm.SetGlobalBuffer((__gm__ T*)y);
}
__aicore__ inline void LoadViews(int32_t nc,int32_t slot,int32_t plane,int32_t pitch) {
auto first=firstBuffer.template Get<T>();auto second=secondBuffer.template Get<T>();
const int64_t total=int64_t(n)*c*plane;
#pragma unroll
for(int32_t kw=0;kw<3;++kw) {
const int64_t start=int64_t(nc)*plane+kw-1;
const int32_t left=start<0?-start:0,right=start+plane>total?start+plane-total:0;
LocalTensor<T> target;
if constexpr(sizeof(T)==2)target=first[slot*16000+kw*pitch];
else target=(slot?second:first)[kw*plane];
DataCopyPad(target,xgm[start+left],DataCopyExtParams{1,uint32_t((plane-left-right)*sizeof(T)),0,0,0},
DataCopyPadExtParams<T>{true,uint8_t(left),uint8_t(pitch-plane+right),T(0)});
}
}
template<int KH> __aicore__ inline void Row(LocalTensor<float> acc,LocalTensor<float> packed,LocalTensor<float> weights,int32_t plane) {
const int32_t destination=KH==0?w:0,source=KH==2?w:0,count=(KH==1?h:h-1)*w;
if(count<=0)return;
SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(count));
#pragma unroll
for(int32_t kw=0;kw<3;++kw) {
Axpy<float,float,false>(acc[destination],packed[kw*plane+source],DwCoefficientRead(weights,KH*3+kw),
uint64_t(64),1,UnaryRepeatParams{1,1,8,8});
PipeBarrier<PIPE_V>();
}
}
__aicore__ inline void Process() {
auto first=firstBuffer.template Get<T>();auto second=secondBuffer.template Get<float>();
auto acc=accBuffer.template Get<float>();auto output=outBuffer.template Get<T>();
auto rawWeights=rawWeightBuffer.template Get<T>();auto weights=weightBuffer.template Get<float>();
auto bias=biasBuffer.template Get<float>();
if constexpr(sizeof(T)==4){weights=rawWeights.template ReinterpretCast<float>();output=acc.template ReinterpretCast<T>();}
const int32_t plane=h*w,alignment=32/sizeof(T),pitch=(plane+alignment-1)/alignment*alignment;
const int32_t block=GetBlockIdx(),total=n*c,quotient=total/cores,remainder=total%cores;
const int32_t begin=block*quotient+(block<remainder?block:remainder),end=begin+quotient+(block<remainder);
const int32_t firstChannel=begin/n,lastChannel=(end-1)/n+1,channelCount=lastChannel-firstChannel;
const bool cacheWeights=channelCount*9<=240;
if(cacheWeights) {
const int32_t count=channelCount*9,rounded=(count+alignment-1)/alignment*alignment;
DataCopyPad(rawWeights,wgm[firstChannel*9],DataCopyExtParams{1,uint32_t(count*sizeof(T)),0,0,0},
DataCopyPadExtParams<T>{true,0,uint8_t(rounded-count),T(0)});
if(hasBias)DataCopyPad(bias,bgm[firstChannel],DataCopyExtParams{1,uint32_t(channelCount*4),0,0,0},
DataCopyPadExtParams<float>{true,0,uint8_t((channelCount+7)/8*8-channelCount),0.0f});
Sync<HardEvent::MTE2_V>();
if constexpr(sizeof(T)==2)Cast(weights,rawWeights,RoundMode::CAST_NONE,rounded);
Sync<HardEvent::V_S>();
}
int32_t previous=-1,slot=0;float bv=0.0f;
for(int32_t task=begin;task<end;++task) {
const int32_t channel=task/n,nc=(task%n)*c+channel;
if(channel!=previous && !cacheWeights) {
DataCopyPad(rawWeights,wgm[channel*9],DataCopyExtParams{1,uint32_t(9*sizeof(T)),0,0,0},
DataCopyPadExtParams<T>{true,0,uint8_t((9+alignment-1)/alignment*alignment-9),T(0)});
if(hasBias)DataCopyPad(bias,bgm[channel],DataCopyExtParams{1,4,0,0,0},DataCopyPadExtParams<float>{true,0,7,0.0f});
}
if(task==begin)LoadViews(nc,slot,plane,pitch);
Sync<HardEvent::MTE2_V>();
if(channel!=previous) {
if(!cacheWeights) {
if constexpr(sizeof(T)==2)Cast(weights,rawWeights,RoundMode::CAST_NONE,(9+alignment-1)/alignment*alignment);
Sync<HardEvent::V_S>();
}
if(hasBias)bv=DwCoefficientRead(bias,cacheWeights?channel-firstChannel:0);
previous=channel;
}
auto packed=second;
if constexpr(sizeof(T)==4)packed=slot?second:first.template ReinterpretCast<float>();
#pragma unroll
for(int32_t kw=0;kw<3;++kw) {
if constexpr(sizeof(T)==2){Cast(packed[kw*plane],first[slot*16000+kw*pitch],RoundMode::CAST_NONE,pitch);PipeBarrier<PIPE_V>();}
if(kw!=1)ZeroSpatialColumns(packed[kw*plane],h,w,kw==0?uint64_t(1):uint64_t(1)<<(w-1));
}
if(task+1<end) {
const int32_t next=task+1;Sync<HardEvent::V_MTE2>();
LoadViews((next%n)*c+next/n,slot^1,plane,pitch);
}
Duplicate(acc,0.0f,plane);PipeBarrier<PIPE_V>();
auto channelWeights=weights[cacheWeights?(channel-firstChannel)*9:0];
SetMaskCount();Row<0>(acc,packed,channelWeights,plane);Row<1>(acc,packed,channelWeights,plane);Row<2>(acc,packed,channelWeights,plane);ResetMask();SetMaskNorm();
if(hasBias){Adds(acc,acc,bv,plane);PipeBarrier<PIPE_V>();}
if constexpr(sizeof(T)==2)Cast(output,acc,RoundMode::CAST_RINT,plane);
Sync<HardEvent::V_MTE3>();DataCopyPad(ygm[int64_t(nc)*plane],output,DataCopyExtParams{1,uint32_t(plane*sizeof(T)),0,0,0});
Sync<HardEvent::MTE3_V>();slot^=1;
}
}
private:
DwStaticBuffer<0,64000>firstBuffer;DwStaticBuffer<64000,64000>secondBuffer;
DwStaticBuffer<128000,16384>accBuffer;DwStaticBuffer<160832,16384>outBuffer;
DwStaticBuffer<177216,960>rawWeightBuffer;DwStaticBuffer<178176,960>weightBuffer;
DwStaticBuffer<179136,128>biasBuffer;
GlobalTensor<T>xgm,wgm,ygm;GlobalTensor<float>bgm;const __gm__ T* wRaw=nullptr;const __gm__ float* bRaw=nullptr;int32_t n,c,h,w,hasBias,cores;
};
__aicore__ inline void DepthwiseSmallEntry(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling){
const auto* td=(__gm__ DwHeader*)tiling;
const int32_t n=td->n,c=td->c,h=td->h,width=td->w,hasBias=td->hasBias,plane=h*width;
const int32_t task=GetBlockIdx(),channel=task/n,nc=(task%n)*c+channel;
GlobalTensor<float>xgm,wgm,bgm,ygm;xgm.SetGlobalBuffer((__gm__ float*)x);wgm.SetGlobalBuffer((__gm__ float*)w);bgm.SetGlobalBuffer((__gm__ float*)b);ygm.SetGlobalBuffer((__gm__ float*)y);
LocalTensor<float>v0(TPosition::VECCALC,0,512),v1(TPosition::VECCALC,2048,512),v2(TPosition::VECCALC,4096,512);
LocalTensor<float>acc(TPosition::VECCALC,8192,512),weights(TPosition::VECCALC,10240,16),bias(TPosition::VECCALC,10304,8);
DataCopyPad(weights,wgm[channel*9],DataCopyExtParams{1,36,0,0,0},DataCopyPadExtParams<float>{true,0,7,0.0f});
if(hasBias)DataCopyPad(bias,bgm[channel],DataCopyExtParams{1,4,0,0,0},DataCopyPadExtParams<float>{true,0,7,0.0f});
const int64_t total=int64_t(n)*c*plane;
#pragma unroll
for(int32_t kw=0;kw<3;++kw){
auto target=kw==0?v0:kw==1?v1:v2;
if(kw==1){DataCopy(target,xgm[int64_t(nc)*plane],plane);}
else {const int64_t start=int64_t(nc)*plane+kw-1;const int32_t left=start<0?-start:0,right=start+plane>total?start+plane-total:0;DataCopyPad(target,xgm[start+left],DataCopyExtParams{1,uint32_t((plane-left-right)*4),0,0,0},DataCopyPadExtParams<float>{true,uint8_t(left),uint8_t(right),0.0f});}
}
Sync<HardEvent::MTE2_S>();const float bv=hasBias?DwCoefficientRead(bias,0):0.0f;Sync<HardEvent::MTE2_V>();
ZeroSpatialColumns(v0,h,width,uint64_t(1));ZeroSpatialColumns(v2,h,width,uint64_t(1)<<(width-1));
Duplicate(acc,0.0f,plane);PipeBarrier<PIPE_V>();SetMaskCount();
SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(plane-width));
Axpy<float,float,false>(acc[width],v0,DwCoefficientRead(weights,0),uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
Axpy<float,float,false>(acc[width],v1,DwCoefficientRead(weights,1),uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
Axpy<float,float,false>(acc[width],v2,DwCoefficientRead(weights,2),uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(plane));
Axpy<float,float,false>(acc,v0,DwCoefficientRead(weights,3),uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
Axpy<float,float,false>(acc,v1,DwCoefficientRead(weights,4),uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
Axpy<float,float,false>(acc,v2,DwCoefficientRead(weights,5),uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(plane-width));
Axpy<float,float,false>(acc,v0[width],DwCoefficientRead(weights,6),uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
Axpy<float,float,false>(acc,v1[width],DwCoefficientRead(weights,7),uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
Axpy<float,float,false>(acc,v2[width],DwCoefficientRead(weights,8),uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
ResetMask();SetMaskNorm();if(hasBias){Adds(acc,acc,bv,plane);PipeBarrier<PIPE_V>();}
Sync<HardEvent::V_MTE3>();DataCopy(ygm[int64_t(nc)*plane],acc,plane);Sync<HardEvent::MTE3_V>();
}
__aicore__ inline void SmallHalfZeroColumns(LocalTensor<half> target,int32_t rows,int32_t width,uint64_t columns){
SetMaskNorm();
for(int32_t block=0;block<width/16;++block){
const uint64_t word=(columns>>(block*16))&65535;if(!word)continue;
const uint64_t mask=word*uint64_t(0x0001000100010001);const int32_t repeats=rows/8,tail=rows%8;
if(repeats){SetVectorMask<half>(mask,mask);Duplicate<half,false>(target[block*16],half(0),uint64_t(128),uint8_t(repeats),uint16_t(width/16),uint16_t(width/2));PipeBarrier<PIPE_V>();}
if(tail){const uint64_t low=tail>=4?mask:mask&((uint64_t(1)<<(tail*16))-1),high=tail<=4?0:mask&((uint64_t(1)<<((tail-4)*16))-1);SetVectorMask<half>(high,low);Duplicate<half,false>(target[repeats*8*width+block*16],half(0),uint64_t(128),1,uint16_t(width/16),uint16_t(width/2));PipeBarrier<PIPE_V>();}
}
ResetMask();SetMaskNorm();
}
__aicore__ inline uint64_t SmallHalfLowMask(int32_t count){return count>=64?~uint64_t(0):count<=0?0:(uint64_t(1)<<count)-1;}
__aicore__ inline void SmallHalfLoad(LocalTensor<half> raw,GlobalTensor<half> xgm,int64_t nc,int32_t plane,int32_t pad,int32_t rawSpan){const int32_t right=rawSpan-pad-plane;DataCopyPad(raw,xgm[nc*plane],DataCopyExtParams{1,uint32_t(plane*2),0,0,0},DataCopyPadExtParams<half>{true,uint8_t(pad),uint8_t(right%16),half(0)});}
template<int KH> __aicore__ inline void SmallHalfRow(LocalTensor<float> acc,LocalTensor<half> packed,LocalTensor<half> weights,int32_t viewStride,int32_t h,int32_t oh,int32_t pitch,int32_t pad,int32_t dilation){
const int32_t shift=KH*dilation-pad,first=shift<0?-shift:0;int32_t last=h-shift;if(last>oh)last=oh;if(first>=last)return;
SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t((last-first)*pitch));
#pragma unroll
for(int32_t kw=0;kw<3;++kw){Axpy<float,half,false>(acc[first*pitch],packed[kw*viewStride+(first+shift)*pitch],DwCoefficientRead(weights,KH*3+kw),uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();}
}
__aicore__ inline void DepthwiseSmallHalfEntry(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling){
const auto* td=(__gm__ DwHeader*)tiling;
const int32_t n=td->n,c=td->c,h=td->h,width=td->w,oh=td->oh,ow=td->ow,pitch=td->outputPitch,pad=td->pad,dilation=td->dilation,hasBias=td->hasBias,cores=td->coreCount,rawSpan=td->inputPitch,maskWords=td->tileWidth;
const int32_t plane=h*width,count=h*pitch,lanes=oh*pitch,outputCount=oh*ow,total=n*c,block=GetBlockIdx(),quotient=total/cores,remainder=total%cores;
const int32_t begin=block*quotient+(block<remainder?block:remainder),end=begin+quotient+(block<remainder),firstChannel=begin/n,channels=(end-1)/n-firstChannel+1;
GlobalTensor<half>xgm,wgm,ygm;GlobalTensor<float>bgm;GlobalTensor<uint32_t>metaGm;
xgm.SetGlobalBuffer((__gm__ half*)x);wgm.SetGlobalBuffer((__gm__ half*)w);bgm.SetGlobalBuffer((__gm__ float*)b);ygm.SetGlobalBuffer((__gm__ half*)y);metaGm.SetGlobalBuffer((__gm__ uint32_t*)(tiling+sizeof(DwHeader)));
LocalTensor<uint32_t>meta(TPosition::VECCALC,0,2048);
LocalTensor<half>raw0(TPosition::VECCALC,8192,2048),raw1(TPosition::VECCALC,12288,2048),packed(TPosition::VECCALC,16384,3072),output(TPosition::VECCALC,26624,1024),weights(TPosition::VECCALC,28672,32);
LocalTensor<float>acc(TPosition::VECCALC,22528,1024),bias(TPosition::VECCALC,28736,8);
Duplicate(raw0,half(0),rawSpan);if(end-begin>1)Duplicate(raw1,half(0),rawSpan);Sync<HardEvent::V_MTE2>();
const int32_t weightCount=channels*9,weightRounded=(weightCount+15)/16*16;
DataCopy(meta,metaGm,count+maskWords);
DataCopyPad(weights,wgm[firstChannel*9],DataCopyExtParams{1,uint32_t(weightCount*2),0,0,0},DataCopyPadExtParams<half>{true,0,uint8_t(weightRounded-weightCount),half(0)});
if(hasBias)DataCopyPad(bias,bgm[firstChannel],DataCopyExtParams{1,uint32_t(channels*4),0,0,0},DataCopyPadExtParams<float>{true,0,uint8_t(8-channels),0.0f});
SmallHalfLoad(raw0,xgm,(begin%n)*c+begin/n,plane,pad,rawSpan);int32_t slot=0;
for(int32_t task=begin;task<end;++task){
const int32_t channel=task/n,weightOffset=(channel-firstChannel)*9;const int64_t nc=(task%n)*c+channel;auto raw=slot?raw1:raw0;
Sync<HardEvent::MTE2_S>();const float bv=hasBias?DwCoefficientRead(bias,channel-firstChannel):0.0f;Sync<HardEvent::MTE2_V>();
#pragma unroll
for(int32_t kw=0;kw<3;++kw){
Gather(packed[kw*count],raw,meta,uint32_t(kw*dilation*2),uint32_t(count));PipeBarrier<PIPE_V>();
const int32_t dx=kw*dilation-pad;int32_t first=dx<0?-dx:0,last=width-dx;if(first>ow)first=ow;if(last>ow)last=ow;
const uint64_t invalid=SmallHalfLowMask(ow)&~(SmallHalfLowMask(last)&~SmallHalfLowMask(first));if(invalid)SmallHalfZeroColumns(packed[kw*count],h,pitch,invalid);
}
if(task+1<end){const int32_t next=task+1;Sync<HardEvent::V_MTE2>();SmallHalfLoad(slot?raw0:raw1,xgm,(next%n)*c+next/n,plane,pad,rawSpan);}
Duplicate(acc,0.0f,lanes);PipeBarrier<PIPE_V>();auto fw=weights[weightOffset];
SetMaskCount();SmallHalfRow<0>(acc,packed,fw,count,h,oh,pitch,pad,dilation);SmallHalfRow<1>(acc,packed,fw,count,h,oh,pitch,pad,dilation);SmallHalfRow<2>(acc,packed,fw,count,h,oh,pitch,pad,dilation);ResetMask();SetMaskNorm();
if(hasBias){Adds(acc,acc,bv,lanes);PipeBarrier<PIPE_V>();}Cast(output,acc,RoundMode::CAST_RINT,lanes);PipeBarrier<PIPE_V>();
if(ow==pitch){Sync<HardEvent::V_MTE3>();DataCopy(ygm[nc*outputCount],output,outputCount);}
else {uint64_t selected=0;GatherMask(raw,output,meta.ReinterpretCast<uint16_t>()[count*2],true,uint32_t(lanes),GatherMaskParams{1,1,8,0},selected);PipeBarrier<PIPE_V>();Sync<HardEvent::V_MTE3>();DataCopyPad(ygm[nc*outputCount],raw,DataCopyExtParams{1,uint32_t(outputCount*2),0,0,0});}
Sync<HardEvent::MTE3_V>();slot^=1;
}
}
#pragma begin_pipe(V)
template<int Width,int Plane,int Pitch> __aicore__ inline void DwGuardNativePairMath(
__ubuf__ float* __restrict__ a,__ubuf__ float* __restrict__ z,
__ubuf__ float* __restrict__ src,const __ubuf__ float* __restrict__ fw,
const __ubuf__ float* __restrict__ bias,int32_t hasBias,int32_t slot){
{float value=fw[0];vmuls(a,src+Width,value,1,1,1,8,8);vmuls(z,src+Width+Plane/2,value,1,1,1,8,8);}
PipeBarrier<PIPE_V>();
{float value=fw[1];vaxpy(a,src+Pitch+Width,value,1,1,1,8,8);vaxpy(z,src+Pitch+Width+Plane/2,value,1,1,1,8,8);}
{float value=fw[2];vaxpy(a,src+2*Pitch+Width,value,1,1,1,8,8);vaxpy(z,src+2*Pitch+Width+Plane/2,value,1,1,1,8,8);}
{float value=fw[3];vaxpy(a,src+2*Width,value,1,1,1,8,8);vaxpy(z,src+2*Width+Plane/2,value,1,1,1,8,8);}
{float value=fw[4];vaxpy(a,src+Pitch+2*Width,value,1,1,1,8,8);vaxpy(z,src+Pitch+2*Width+Plane/2,value,1,1,1,8,8);}
{float value=fw[5];vaxpy(a,src+2*Pitch+2*Width,value,1,1,1,8,8);vaxpy(z,src+2*Pitch+2*Width+Plane/2,value,1,1,1,8,8);}
{float value=fw[6];vaxpy(a,src+3*Width,value,1,1,1,8,8);vaxpy(z,src+3*Width+Plane/2,value,1,1,1,8,8);}
{float value=fw[7];vaxpy(a,src+Pitch+3*Width,value,1,1,1,8,8);vaxpy(z,src+Pitch+3*Width+Plane/2,value,1,1,1,8,8);}
{float value=fw[8];vaxpy(a,src+2*Pitch+3*Width,value,1,1,1,8,8);vaxpy(z,src+2*Pitch+3*Width+Plane/2,value,1,1,1,8,8);}
if(slot)SetFlag<HardEvent::V_MTE2>(EVENT_ID2);else SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
if(hasBias){float value=*bias;vadds(a,a,value,1,1,1,8,8);vadds(z,z,value,1,1,1,8,8);}
}
#pragma end_pipe
#pragma begin_pipe(V)
template<int Width,int Pitch> __aicore__ inline void DwGuardFullNativeMath(
__ubuf__ float* __restrict__ acc,__ubuf__ float* __restrict__ src,
const __ubuf__ float* __restrict__ fw,const __ubuf__ float* __restrict__ bias,
int32_t hasBias,int32_t slot){
{float value=fw[0];vmuls(acc,src+Width,value,1,1,1,8,8);}PipeBarrier<PIPE_V>();
{float value=fw[1];vaxpy(acc,src+Pitch+Width,value,1,1,1,8,8);}PipeBarrier<PIPE_V>();
{float value=fw[2];vaxpy(acc,src+2*Pitch+Width,value,1,1,1,8,8);}PipeBarrier<PIPE_V>();
{float value=fw[3];vaxpy(acc,src+2*Width,value,1,1,1,8,8);}PipeBarrier<PIPE_V>();
{float value=fw[4];vaxpy(acc,src+Pitch+2*Width,value,1,1,1,8,8);}PipeBarrier<PIPE_V>();
{float value=fw[5];vaxpy(acc,src+2*Pitch+2*Width,value,1,1,1,8,8);}PipeBarrier<PIPE_V>();
{float value=fw[6];vaxpy(acc,src+3*Width,value,1,1,1,8,8);}PipeBarrier<PIPE_V>();
{float value=fw[7];vaxpy(acc,src+Pitch+3*Width,value,1,1,1,8,8);}PipeBarrier<PIPE_V>();
{float value=fw[8];vaxpy(acc,src+2*Pitch+3*Width,value,1,1,1,8,8);}PipeBarrier<PIPE_V>();
if(slot)SetFlag<HardEvent::V_MTE2>(EVENT_ID2);else SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
if(hasBias){float value=*bias;vadds(acc,acc,value,1,1,1,8,8);}
}
#pragma end_pipe
#pragma begin_pipe(V)
template<int Width,int Pitch> __aicore__ inline void DwGuardRotateMath(
__ubuf__ float* __restrict__ acc,__ubuf__ float* __restrict__ tmp,
__ubuf__ float* __restrict__ src,const __ubuf__ float* __restrict__ fw,
const __ubuf__ float* __restrict__ bias,int32_t hasBias,int32_t slot){
{float value=fw[0];vmuls(acc,src+Width,value,1,1,1,8,8);}PipeBarrier<PIPE_V>();
{float value=fw[1];vaxpy(acc,src+Pitch+Width,value,1,1,1,8,8);}PipeBarrier<PIPE_V>();
{float value=fw[2];vaxpy(acc,src+2*Pitch+Width,value,1,1,1,8,8);}PipeBarrier<PIPE_V>();
{float value=fw[3];vmuls(tmp,src+2*Width,value,1,1,1,8,8);}PipeBarrier<PIPE_V>();
vadd(tmp,acc,tmp,1,1,1,1,8,8,8);PipeBarrier<PIPE_V>();
{float value=fw[4];vaxpy(tmp,src+Pitch+2*Width,value,1,1,1,8,8);}PipeBarrier<PIPE_V>();
{float value=fw[5];vaxpy(tmp,src+2*Pitch+2*Width,value,1,1,1,8,8);}PipeBarrier<PIPE_V>();
{float value=fw[6];vmuls(acc,src+3*Width,value,1,1,1,8,8);}PipeBarrier<PIPE_V>();
vadd(acc,tmp,acc,1,1,1,1,8,8,8);PipeBarrier<PIPE_V>();
{float value=fw[7];vaxpy(acc,src+Pitch+3*Width,value,1,1,1,8,8);}PipeBarrier<PIPE_V>();
{float value=fw[8];vaxpy(acc,src+2*Pitch+3*Width,value,1,1,1,8,8);}PipeBarrier<PIPE_V>();
if(slot)SetFlag<HardEvent::V_MTE2>(EVENT_ID2);else SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
if(hasBias){float value=*bias;vadds(acc,acc,value,1,1,1,8,8);}
}
#pragma end_pipe
#pragma begin_pipe(V)
template<int Width,int Pitch> __aicore__ inline void DwGuardCopyRotateMath(
__ubuf__ float* __restrict__ acc,__ubuf__ float* __restrict__ tmp,
__ubuf__ float* __restrict__ src,const __ubuf__ float* __restrict__ fw,
const __ubuf__ float* __restrict__ bias,int32_t hasBias,int32_t slot){
{float value=fw[0];vmuls(acc,src+Width,value,1,1,1,8,8);}PipeBarrier<PIPE_V>();
{float value=fw[1];vaxpy(acc,src+Pitch+Width,value,1,1,1,8,8);}PipeBarrier<PIPE_V>();
WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
SetMaskNorm();
SetVectorMask<float>(0, uint64_t(0x8080808080808080));
vector_dup(src + 2 * Pitch + Width + 56, 0.0f, uint8_t(8), uint16_t(8), 1, uint8_t(64), 0);
PipeBarrier<PIPE_V>();
SetMaskCount();
SetVectorMask<float,MaskMode::COUNTER>(0, uint64_t(64 * Width));
{float value=fw[2];vaxpy(acc,src+2*Pitch+Width,value,1,1,1,8,8);}PipeBarrier<PIPE_V>();
copy_ubuf_to_ubuf((__ubuf__ void*)tmp,(__ubuf__ void*)acc,0,1,512,0,0);PipeBarrier<PIPE_V>();
{float value=fw[3];vaxpy(tmp,src+2*Width,value,1,1,1,8,8);}PipeBarrier<PIPE_V>();
{float value=fw[4];vaxpy(tmp,src+Pitch+2*Width,value,1,1,1,8,8);}PipeBarrier<PIPE_V>();
{float value=fw[5];vaxpy(tmp,src+2*Pitch+2*Width,value,1,1,1,8,8);}PipeBarrier<PIPE_V>();
copy_ubuf_to_ubuf((__ubuf__ void*)acc,(__ubuf__ void*)tmp,0,1,512,0,0);PipeBarrier<PIPE_V>();
{float value=fw[6];vaxpy(acc,src+3*Width,value,1,1,1,8,8);}PipeBarrier<PIPE_V>();
{float value=fw[7];vaxpy(acc,src+Pitch+3*Width,value,1,1,1,8,8);}PipeBarrier<PIPE_V>();
{float value=fw[8];vaxpy(acc,src+2*Pitch+3*Width,value,1,1,1,8,8);}PipeBarrier<PIPE_V>();
if(slot)SetFlag<HardEvent::V_MTE2>(EVENT_ID2);else SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
if(hasBias){float value=*bias;vadds(acc,acc,value,1,1,1,8,8);}
}
#pragma end_pipe
template<class T,int StaticWidth=0> class DepthwiseGuardViews {
public:
__aicore__ inline void Init(GM_ADDR x,GM_ADDR weights,GM_ADDR bias,GM_ADDR y,GM_ADDR tiling) {
const auto* header=(__gm__ DwHeader*)tiling;
n=header->n;c=header->c;h=header->h;w=header->w;hasBias=header->hasBias;cores=header->coreCount;
xgm.SetGlobalBuffer((__gm__ T*)x);wgm.SetGlobalBuffer((__gm__ T*)weights);
bgm.SetGlobalBuffer((__gm__ float*)bias);ygm.SetGlobalBuffer((__gm__ T*)y);
wRaw=(const __gm__ T*)weights;bRaw=(const __gm__ float*)bias;
}
__aicore__ inline void Init(GM_ADDR x,GM_ADDR weights,GM_ADDR bias,GM_ADDR y,const DwHeader* header) {
n=header->n;c=header->c;h=header->h;w=header->w;hasBias=header->hasBias;cores=header->coreCount;
xgm.SetGlobalBuffer((__gm__ T*)x);wgm.SetGlobalBuffer((__gm__ T*)weights);
bgm.SetGlobalBuffer((__gm__ float*)bias);ygm.SetGlobalBuffer((__gm__ T*)y);
wRaw=(const __gm__ T*)weights;bRaw=(const __gm__ float*)bias;
}
template<bool CenterOnly = false, bool EdgesOnly = false, bool SeparateReady = false>
__aicore__ inline void LoadViews(int32_t nc,int32_t slot,int32_t plane,int32_t pitch,bool skipRight=false) {
auto first=firstBuffer.template Get<T>();auto second=secondBuffer.template Get<T>();
const int32_t width=StaticWidth?StaticWidth:w;
const int64_t total=int64_t(n)*c*plane;
if constexpr(StaticWidth==64){
static_assert(sizeof(T)==4,"aligned float views");
auto values=slot?second:first;
auto left=values[2*width],center=values[pitch+2*width],right=values[2*pitch+2*width];
const int64_t origin=int64_t(nc)*plane;
if constexpr (!EdgesOnly) DataCopy(center,xgm[origin],plane);
if constexpr (!CenterOnly) {
DataCopyPad(left,xgm[origin],DataCopyExtParams{1,uint32_t(plane*4),0,0,0},
DataCopyPadExtParams<float>{true,1,7,0.0f});
if constexpr (SeparateReady) {
if (slot) SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
else SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
}
if(!skipRight)DataCopyPad(values[2*pitch+2*width-8],xgm[origin],DataCopyExtParams{1,uint32_t(plane*4),0,0,0},
DataCopyPadExtParams<float>{true,7,1,0.0f});
}
return;
}
#pragma unroll
for(int32_t kw=0;kw<3;++kw) {
const int64_t start=int64_t(nc)*plane+kw-1;
const int32_t left=start<0?-start:0,right=start+plane>total?start+plane-total:0;
LocalTensor<T> target;
if constexpr(sizeof(T)==2)target=first[slot*16000+kw*pitch+2*width];
else target=(slot?second:first)[kw*pitch+2*width];
if(kw==1 && plane%(32/sizeof(T))==0)DataCopy(target,xgm[start],plane);
else DataCopyPad(target,xgm[start+left],DataCopyExtParams{1,uint32_t((plane-left-right)*sizeof(T)),0,0,0},
DataCopyPadExtParams<T>{true,uint8_t(left),uint8_t(right),T(0)});
}
}
__aicore__ inline void Process() {
auto first=firstBuffer.template Get<T>();auto second=secondBuffer.template Get<float>();
auto acc0=accBuffer.template Get<float>();auto acc1=accAltBuffer.template Get<float>();auto output=outBuffer.template Get<T>();
auto rawWeights=rawWeightBuffer.template Get<T>();auto weights=weightBuffer.template Get<float>();
auto bias=biasBuffer.template Get<float>();
if constexpr(sizeof(T)==4)weights=rawWeights.template ReinterpretCast<float>();
const int32_t plane=h*w,alignment=32/sizeof(T),pitch=(plane+3*w+127)/128*128;
Duplicate(first,T(0),3*pitch);
if constexpr(sizeof(T)==2)Duplicate(first[16000],T(0),3*pitch);
else Duplicate(second,0.0f,3*pitch);
Sync<HardEvent::V_MTE2>();
const int32_t block=GetBlockIdx(),total=n*c,quotient=total/cores,remainder=total%cores;
const int32_t begin=block*quotient+(block<remainder?block:remainder),end=begin+quotient+(block<remainder);
const int32_t firstChannel=begin/n,lastChannel=(end-1)/n+1,channelCount=lastChannel-firstChannel;
const bool cacheWeights=end-begin>=4 && channelCount*9<=240;
if(cacheWeights) {
const int32_t count=channelCount*9,rounded=(count+alignment-1)/alignment*alignment;
DataCopyPad(rawWeights,wgm[firstChannel*9],DataCopyExtParams{1,uint32_t(count*sizeof(T)),0,0,0},
DataCopyPadExtParams<T>{true,0,uint8_t(rounded-count),T(0)});
if(hasBias)DataCopyPad(bias,bgm[firstChannel],DataCopyExtParams{1,uint32_t(channelCount*4),0,0,0},
DataCopyPadExtParams<float>{true,0,uint8_t((channelCount+7)/8*8-channelCount),0.0f});
LoadViews((begin%n)*c+begin/n,0,plane,pitch);
Sync<HardEvent::MTE2_V>();
if constexpr(sizeof(T)==2)Cast(weights,rawWeights,RoundMode::CAST_NONE,rounded);
Sync<HardEvent::V_S>();
}
int32_t previous=-1,slot=0;float bv=0.0f;
for(int32_t task=begin;task<end;++task) {
const int32_t channel=task/n,nc=(task%n)*c+channel;
if(channel!=previous && !cacheWeights) {
DataCopyPad(rawWeights,wgm[channel*9],DataCopyExtParams{1,uint32_t(9*sizeof(T)),0,0,0},
DataCopyPadExtParams<T>{true,0,uint8_t((9+alignment-1)/alignment*alignment-9),T(0)});
if(hasBias)DataCopyPad(bias,bgm[channel],DataCopyExtParams{1,4,0,0,0},DataCopyPadExtParams<float>{true,0,7,0.0f});
}
if(task==begin && !cacheWeights)LoadViews(nc,slot,plane,pitch);
Sync<HardEvent::MTE2_V>();
if(channel!=previous) {
if(!cacheWeights) {
if constexpr(sizeof(T)==2)Cast(weights,rawWeights,RoundMode::CAST_NONE,(9+alignment-1)/alignment*alignment);
Sync<HardEvent::V_S>();
}
if(hasBias)bv=DwCoefficientRead(bias,cacheWeights?channel-firstChannel:0);
previous=channel;
}
auto packed=second;
if constexpr(sizeof(T)==4)packed=slot?second:first.template ReinterpretCast<float>();
if constexpr(sizeof(T)==4) {
if(task+1<end) {
const int32_t next=task+1;Sync<HardEvent::V_MTE2>();
LoadViews((next%n)*c+next/n,slot^1,plane,pitch);
}
}
#pragma unroll
for(int32_t kw=0;kw<3;++kw) {
if constexpr(sizeof(T)==2){Cast(packed[kw*pitch],first[slot*16000+kw*pitch],RoundMode::CAST_NONE,pitch);PipeBarrier<PIPE_V>();}
if(kw!=1)ZeroSpatialColumns(packed[kw*pitch+2*w],h,w,kw==0?uint64_t(1):uint64_t(1)<<(w-1));
}
if constexpr(sizeof(T)==2) {
if(task+1<end) {
const int32_t next=task+1;Sync<HardEvent::V_MTE2>();
LoadViews((next%n)*c+next/n,slot^1,plane,pitch);
}
}
if constexpr(sizeof(T)==4) {
if(task-begin>=2){if(slot)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);}
}
auto acc=acc0;
if constexpr(sizeof(T)==4){if(slot)acc=acc1;output=acc.template ReinterpretCast<T>();}
auto channelWeights=weights[cacheWeights?(channel-firstChannel)*9:0];
SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(plane));
Muls<float,false>(acc,packed[w],DwCoefficientRead(channelWeights,0),uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
#pragma unroll
for(int32_t k=1;k<9;++k) {
Axpy<float,float,false>(acc,packed[(k%3)*pitch+(k/3+1)*w],DwCoefficientRead(channelWeights,k),uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
}
ResetMask();SetMaskNorm();
if(hasBias){Adds(acc,acc,bv,plane);PipeBarrier<PIPE_V>();}
if constexpr(sizeof(T)==2)Cast(output,acc,RoundMode::CAST_RINT,plane);
Sync<HardEvent::V_MTE3>();if(plane%alignment==0)DataCopy(ygm[int64_t(nc)*plane],output,plane);else DataCopyPad(ygm[int64_t(nc)*plane],output,DataCopyExtParams{1,uint32_t(plane*sizeof(T)),0,0,0});
if constexpr(sizeof(T)==4){if(slot)SetFlag<HardEvent::MTE3_V>(EVENT_ID2);else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);}
else Sync<HardEvent::MTE3_V>();
slot^=1;
}
if constexpr(sizeof(T)==4){WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);}
}
__aicore__ inline void ProcessNCOrder(GM_ADDR tiling=nullptr) {
static_assert(sizeof(T)==4,"NC order uses float buffers");
const int32_t width=StaticWidth?StaticWidth:this->w;
auto first=firstBuffer.template Get<float>();auto second=secondBuffer.template Get<float>();
auto acc0=accBuffer.template Get<float>();auto acc1=accAltBuffer.template Get<float>();
auto weights=outBuffer.template Get<float>();
LocalTensor<float> bias(TPosition::VECCALC,177216,512);
const int32_t plane=h*width,zeroRows=StaticWidth==64?((h+9)/8*8):h;
const int32_t pitch=StaticWidth==64?((zeroRows+1)*width+127)/128*128:(plane+3*width+127)/128*128;
LocalTensor<uint32_t> shiftMasks(TPosition::VECCALC,180224,136);
const int32_t block=GetBlockIdx(),total=n*c,quotient=total/cores,remainder=total%cores;
const int32_t begin=block*quotient+(block<remainder?block:remainder),end=begin+quotient+(block<remainder);
const int32_t count=end-begin,firstChannel=begin%c,firstCount=count<c-firstChannel?count:c-firstChannel;
const int32_t secondCount=count-firstCount,weightSecond=(firstCount*9+7)/8*8,biasSecond=(firstCount+7)/8*8;
if constexpr(StaticWidth==64){
if(count>=3){
GlobalTensor<uint32_t> maskGm;maskGm.SetGlobalBuffer((__gm__ uint32_t*)(tiling+sizeof(DwHeader)));
DataCopy(shiftMasks,maskGm,((plane+1+31)/32+7)/8*8);
}
}
DataCopyPad(weights,wgm[firstChannel*9],DataCopyExtParams{1,uint32_t(firstCount*9*4),0,0,0},
DataCopyPadExtParams<float>{true,0,uint8_t(weightSecond-firstCount*9),0.0f});
if(secondCount)DataCopyPad(weights[weightSecond],wgm[0],DataCopyExtParams{1,uint32_t(secondCount*9*4),0,0,0},
DataCopyPadExtParams<float>{true,0,uint8_t((secondCount*9+7)/8*8-secondCount*9),0.0f});
if(hasBias){
DataCopyPad(bias,bgm[firstChannel],DataCopyExtParams{1,uint32_t(firstCount*4),0,0,0},
DataCopyPadExtParams<float>{true,0,uint8_t(biasSecond-firstCount),0.0f});
if(secondCount)DataCopyPad(bias[biasSecond],bgm[0],DataCopyExtParams{1,uint32_t(secondCount*4),0,0,0},
DataCopyPadExtParams<float>{true,0,uint8_t((secondCount+7)/8*8-secondCount),0.0f});
}
SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
if constexpr(StaticWidth==64){
SetMaskNorm();SetVectorMask<float>(0,~uint64_t(0));
#pragma unroll
for(int view=0;view<3;++view){
Duplicate<float,false>(first[view*pitch],0.0f,uint64_t(64),uint8_t(2),uint16_t(1),uint8_t(8));
Duplicate<float,false>(second[view*pitch],0.0f,uint64_t(64),uint8_t(2),uint16_t(1),uint8_t(8));
Duplicate<float,false>(first[view*pitch+2*width+plane],0.0f,uint64_t(64),uint8_t(1),uint16_t(1),uint8_t(8));
Duplicate<float,false>(second[view*pitch+2*width+plane],0.0f,uint64_t(64),uint8_t(1),uint16_t(1),uint8_t(8));
}
ResetMask();SetMaskNorm();
}else{Duplicate(first,0.0f,3*pitch);Duplicate(second,0.0f,3*pitch);}
Sync<HardEvent::V_MTE2>();
LoadViews(begin,0,plane,pitch);WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
int32_t slot=0,phase=0;
for(int32_t task=begin;task<end;++task){
SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
auto packed=slot?second:first;
if(task+1<end){Sync<HardEvent::V_MTE2>();LoadViews(task+1,slot^1,plane,pitch,phase==1);}
WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
if constexpr(StaticWidth==64){
if(phase==2){
SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(plane+1));
auto values=(__ubuf__ uint32_t*)packed.GetPhyAddr();
vreducev2(values+2*pitch+2*width,values+pitch+2*width,(__ubuf__ uint32_t*)shiftMasks.GetPhyAddr(),uint8_t(1),uint8_t(1),uint8_t(0),uint16_t(8),uint16_t(0));PipeBarrier<PIPE_V>();
ResetMask();SetMaskNorm();
}
SetMaskNorm();SetVectorMask<float>(0,uint64_t(0x0101010101010101));
Duplicate<float,false>(packed[width],0.0f,uint64_t(64),uint8_t(zeroRows/8),uint16_t(8),uint8_t(64));
SetVectorMask<float>(0,uint64_t(0x8080808080808080));
Duplicate<float,false>(packed[2*pitch+width+56],0.0f,uint64_t(64),uint8_t(zeroRows/8),uint16_t(8),uint8_t(64));
PipeBarrier<PIPE_V>();
}else{
ZeroSpatialColumns(packed[2*width],h,width,uint64_t(1));
ZeroSpatialColumns(packed[2*pitch+2*width],h,width,uint64_t(1)<<(width-1));
}
if(task-begin>=2){if(slot)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);}
auto acc=slot?acc1:acc0;const int32_t local=task-begin;
auto fw=weights[local<firstCount?local*9:weightSecond+(local-firstCount)*9];
const float bv=hasBias?DwCoefficientRead(bias,local<firstCount?local:biasSecond+local-firstCount):0.0f;
SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(plane));
Muls<float,false>(acc,packed[width],DwCoefficientRead(fw,0),uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
#pragma unroll
for(int32_t k=1;k<9;++k){
Axpy<float,float,false>(acc,packed[(k%3)*pitch+(k/3+1)*width],DwCoefficientRead(fw,k),uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
}
if(hasBias)Adds<float,false>(acc,acc,bv,plane);ResetMask();SetMaskNorm();
Sync<HardEvent::V_MTE3>();DataCopy(ygm[int64_t(task)*plane],acc,plane);
if(slot)SetFlag<HardEvent::MTE3_V>(EVENT_ID2);else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
slot^=1;++phase;if(phase==3)phase=0;
}
WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
}
template<int ReadPeriod=5> __aicore__ inline void ProcessChannelOrder(GM_ADDR tiling) {
static_assert(sizeof(T)==4,"NC order uses float buffers");
static_assert(ReadPeriod==0 || ReadPeriod>=2,"a full first input precedes reconstructed views");
const int32_t width=StaticWidth?StaticWidth:this->w;
auto first=firstBuffer.template Get<float>();auto second=secondBuffer.template Get<float>();
auto acc0=accBuffer.template Get<float>();auto acc1=accAltBuffer.template Get<float>();
auto weights=outBuffer.template Get<float>();
LocalTensor<float> bias(TPosition::VECCALC,177216,512);
const int32_t plane=h*width,zeroRows=StaticWidth==64?((h+9)/8*8):h;
const int32_t pitch=StaticWidth==64?((zeroRows+1)*width+127)/128*128:(plane+3*width+127)/128*128;
LocalTensor<uint32_t> shiftMasks(TPosition::VECCALC,180224,136);
const int32_t block=GetBlockIdx(),total=n*c,quotient=total/cores,remainder=total%cores;
const int32_t begin=block*quotient+(block<remainder?block:remainder),end=begin+quotient+(block<remainder);
const int32_t count=end-begin,firstChannel=begin/n,channels=(end-1)/n-firstChannel+1;
const int32_t weightCount=channels*9;
if constexpr(StaticWidth==64){
if constexpr(ReadPeriod>0)if(count>=3){
GlobalTensor<uint32_t> maskGm;maskGm.SetGlobalBuffer((__gm__ uint32_t*)(tiling+sizeof(DwHeader)));
DataCopy(shiftMasks,maskGm,((plane+1+31)/32+7)/8*8);
}
}
DataCopyPad(weights,wgm[firstChannel*9],DataCopyExtParams{1,uint32_t(weightCount*4),0,0,0},
DataCopyPadExtParams<float>{true,0,uint8_t((weightCount+7)/8*8-weightCount),0.0f});
if(hasBias)DataCopyPad(bias,bgm[firstChannel],DataCopyExtParams{1,uint32_t(channels*4),0,0,0},
DataCopyPadExtParams<float>{true,0,uint8_t((channels+7)/8*8-channels),0.0f});
SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
if constexpr(StaticWidth==64){
SetMaskNorm();SetVectorMask<float>(0,uint64_t(0x00ffffff));
Duplicate<float,false>(first,0.0f,uint64_t(64),uint8_t(16),uint16_t(pitch/8),uint8_t(1));
Duplicate<float,false>(second,0.0f,uint64_t(64),uint8_t(16),uint16_t(pitch/8),uint8_t(1));
Duplicate<float,false>(first[2*width+plane],0.0f,uint64_t(64),uint8_t(8),uint16_t(pitch/8),uint8_t(1));
Duplicate<float,false>(second[2*width+plane],0.0f,uint64_t(64),uint8_t(8),uint16_t(pitch/8),uint8_t(1));
ResetMask();SetMaskNorm();
}else{Duplicate(first,0.0f,3*pitch);Duplicate(second,0.0f,3*pitch);}
Sync<HardEvent::V_MTE2>();
int32_t channel=firstChannel,batch=begin%n,previous=-1;int64_t nc=int64_t(batch)*c+channel;
LoadViews(nc,0,plane,pitch);WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,a8=0,bv=0;
int32_t slot=0,phase=0;
for(int32_t task=begin;task<end;++task){
SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
auto packed=slot?second:first;
int32_t nextBatch=batch+1,nextChannel=channel;if(nextBatch==n){nextBatch=0;++nextChannel;}
const int64_t nextNc=int64_t(nextBatch)*c+nextChannel;
if(task+1<end){if(task>begin){if(slot)WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);else WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);}LoadViews(nextNc,slot^1,plane,pitch,(ReadPeriod>0 && phase==ReadPeriod-2));}
WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
if constexpr(StaticWidth==64){
if constexpr(ReadPeriod>0)if(phase==ReadPeriod-1){
SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(plane+1));
auto values=(__ubuf__ uint32_t*)packed.GetPhyAddr();
vreducev2(values+2*pitch+2*width,values+pitch+2*width,(__ubuf__ uint32_t*)shiftMasks.GetPhyAddr(),uint8_t(1),uint8_t(1),uint8_t(0),uint16_t(8),uint16_t(0));PipeBarrier<PIPE_V>();
ResetMask();SetMaskNorm();
}
SetMaskNorm();SetVectorMask<float>(0,uint64_t(0x0101010101010101));
Duplicate<float,false>(packed[width],0.0f,uint64_t(64),uint8_t(zeroRows/8),uint16_t(8),uint8_t(64));
SetVectorMask<float>(0,uint64_t(0x8080808080808080));
Duplicate<float,false>(packed[2*pitch+width+56],0.0f,uint64_t(64),uint8_t(zeroRows/8),uint16_t(8),uint8_t(64));
PipeBarrier<PIPE_V>();
}else{
ZeroSpatialColumns(packed[2*width],h,width,uint64_t(1));
ZeroSpatialColumns(packed[2*pitch+2*width],h,width,uint64_t(1)<<(width-1));
}
if(task-begin>=2){if(slot)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);}
auto acc=slot?acc1:acc0;
if(channel!=previous){
auto fw=weights[(channel-firstChannel)*9];
a0=DwCoefficientRead(fw,0);a1=DwCoefficientRead(fw,1);a2=DwCoefficientRead(fw,2);
a3=DwCoefficientRead(fw,3);a4=DwCoefficientRead(fw,4);a5=DwCoefficientRead(fw,5);
a6=DwCoefficientRead(fw,6);a7=DwCoefficientRead(fw,7);a8=DwCoefficientRead(fw,8);
bv=hasBias?DwCoefficientRead(bias,channel-firstChannel):0.0f;previous=channel;
}
SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(plane));
Muls<float,false>(acc,packed[width],a0,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
Axpy<float,float,false>(acc,packed[1*pitch+width],a1,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
Axpy<float,float,false>(acc,packed[2*pitch+width],a2,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
Axpy<float,float,false>(acc,packed[2*width],a3,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
Axpy<float,float,false>(acc,packed[1*pitch+2*width],a4,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
Axpy<float,float,false>(acc,packed[2*pitch+2*width],a5,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
Axpy<float,float,false>(acc,packed[3*width],a6,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
Axpy<float,float,false>(acc,packed[1*pitch+3*width],a7,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
Axpy<float,float,false>(acc,packed[2*pitch+3*width],a8,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
if(slot)SetFlag<HardEvent::V_MTE2>(EVENT_ID2);else SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
if(hasBias)Adds<float,false>(acc,acc,bv,plane);ResetMask();SetMaskNorm();
Sync<HardEvent::V_MTE3>();DataCopy(ygm[nc*plane],acc,plane);
if(slot)SetFlag<HardEvent::MTE3_V>(EVENT_ID2);else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
slot^=1;if constexpr(ReadPeriod>0){++phase;if(phase==ReadPeriod)phase=0;}batch=nextBatch;channel=nextChannel;nc=nextNc;
}
WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
}
template<int ReadPeriod=0> __aicore__ inline void ProcessCoefficientStream(GM_ADDR tiling) {
static_assert(sizeof(T)==4,"NC order uses float buffers");
static_assert(ReadPeriod==0,"coefficient stream retains three full input reads");
const int32_t width=StaticWidth?StaticWidth:this->w;
auto first=firstBuffer.template Get<float>();auto second=secondBuffer.template Get<float>();
auto acc0=accBuffer.template Get<float>();auto acc1=accAltBuffer.template Get<float>();
auto weights=outBuffer.template Get<float>();
LocalTensor<float> bias(TPosition::VECCALC,177216,512);
const int32_t plane=h*width,zeroRows=StaticWidth==64?((h+9)/8*8):h;
const int32_t pitch=StaticWidth==64?((zeroRows+1)*width+127)/128*128:(plane+3*width+127)/128*128;
LocalTensor<uint32_t> shiftMasks(TPosition::VECCALC,180224,136);
const int32_t block=GetBlockIdx(),total=n*c,quotient=total/cores,remainder=total%cores;
const int32_t begin=block*quotient+(block<remainder?block:remainder),end=begin+quotient+(block<remainder);
const int32_t count=end-begin,firstChannel=begin/n,channels=(end-1)/n-firstChannel+1;
const int32_t weightCount=channels*9;
if constexpr(StaticWidth==64){
if constexpr(ReadPeriod>0)if(count>=3){
GlobalTensor<uint32_t> maskGm;maskGm.SetGlobalBuffer((__gm__ uint32_t*)(tiling+sizeof(DwHeader)));
DataCopy(shiftMasks,maskGm,((plane+1+31)/32+7)/8*8);
}
}
DataCopyPad(weights,wgm[firstChannel*9],DataCopyExtParams{1,uint32_t(weightCount*4),0,0,0},
DataCopyPadExtParams<float>{true,0,uint8_t((weightCount+7)/8*8-weightCount),0.0f});
if(hasBias)DataCopyPad(bias,bgm[firstChannel],DataCopyExtParams{1,uint32_t(channels*4),0,0,0},
DataCopyPadExtParams<float>{true,0,uint8_t((channels+7)/8*8-channels),0.0f});
SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
if constexpr(StaticWidth==64){
SetMaskNorm();SetVectorMask<float>(0,uint64_t(0x00ffffff));
Duplicate<float,false>(first,0.0f,uint64_t(64),uint8_t(16),uint16_t(pitch/8),uint8_t(1));
Duplicate<float,false>(second,0.0f,uint64_t(64),uint8_t(16),uint16_t(pitch/8),uint8_t(1));
Duplicate<float,false>(first[2*width+plane],0.0f,uint64_t(64),uint8_t(8),uint16_t(pitch/8),uint8_t(1));
Duplicate<float,false>(second[2*width+plane],0.0f,uint64_t(64),uint8_t(8),uint16_t(pitch/8),uint8_t(1));
ResetMask();SetMaskNorm();
}else{Duplicate(first,0.0f,3*pitch);Duplicate(second,0.0f,3*pitch);}
Sync<HardEvent::V_MTE2>();
int32_t channel=firstChannel,batch=begin%n,previous=-1;int64_t nc=int64_t(batch)*c+channel;
LoadViews(nc,0,plane,pitch);WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
int32_t slot=0,phase=0;
for(int32_t task=begin;task<end;++task){
SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
auto packed=slot?second:first;
int32_t nextBatch=batch+1,nextChannel=channel;if(nextBatch==n){nextBatch=0;++nextChannel;}
const int64_t nextNc=int64_t(nextBatch)*c+nextChannel;
if(task+1<end){if(task>begin){if(slot)WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);else WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);}LoadViews(nextNc,slot^1,plane,pitch,(ReadPeriod>0 && phase==ReadPeriod-2));}
WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
if constexpr(StaticWidth==64){
if constexpr(ReadPeriod>0)if(phase==ReadPeriod-1){
SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(plane+1));
auto values=(__ubuf__ uint32_t*)packed.GetPhyAddr();
vreducev2(values+2*pitch+2*width,values+pitch+2*width,(__ubuf__ uint32_t*)shiftMasks.GetPhyAddr(),uint8_t(1),uint8_t(1),uint8_t(0),uint16_t(8),uint16_t(0));PipeBarrier<PIPE_V>();
ResetMask();SetMaskNorm();
}
SetMaskNorm();SetVectorMask<float>(0,uint64_t(0x0101010101010101));
Duplicate<float,false>(packed[width],0.0f,uint64_t(64),uint8_t(zeroRows/8),uint16_t(8),uint8_t(64));
SetVectorMask<float>(0,uint64_t(0x8080808080808080));
Duplicate<float,false>(packed[2*pitch+width+56],0.0f,uint64_t(64),uint8_t(zeroRows/8),uint16_t(8),uint8_t(64));
PipeBarrier<PIPE_V>();
}else{
ZeroSpatialColumns(packed[2*width],h,width,uint64_t(1));
ZeroSpatialColumns(packed[2*pitch+2*width],h,width,uint64_t(1)<<(width-1));
}
if(task-begin>=2){if(slot)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);}
auto acc=slot?acc1:acc0;
auto fw=weights[(channel-firstChannel)*9];
SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(plane));
Muls<float,false>(acc,packed[width],DwCoefficientRead(fw,0),uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
Axpy<float,float,false>(acc,packed[1*pitch+width],DwCoefficientRead(fw,1),uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
Axpy<float,float,false>(acc,packed[2*pitch+width],DwCoefficientRead(fw,2),uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
Axpy<float,float,false>(acc,packed[2*width],DwCoefficientRead(fw,3),uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
Axpy<float,float,false>(acc,packed[1*pitch+2*width],DwCoefficientRead(fw,4),uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
Axpy<float,float,false>(acc,packed[2*pitch+2*width],DwCoefficientRead(fw,5),uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
Axpy<float,float,false>(acc,packed[3*width],DwCoefficientRead(fw,6),uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
Axpy<float,float,false>(acc,packed[1*pitch+3*width],DwCoefficientRead(fw,7),uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
Axpy<float,float,false>(acc,packed[2*pitch+3*width],DwCoefficientRead(fw,8),uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
if(slot)SetFlag<HardEvent::V_MTE2>(EVENT_ID2);else SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
if(hasBias)Adds<float,false>(acc,acc,DwCoefficientRead(bias,channel-firstChannel),plane);ResetMask();SetMaskNorm();
Sync<HardEvent::V_MTE3>();DataCopy(ygm[nc*plane],acc,plane);
if(slot)SetFlag<HardEvent::MTE3_V>(EVENT_ID2);else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
slot^=1;if constexpr(ReadPeriod>0){++phase;if(phase==ReadPeriod)phase=0;}batch=nextBatch;channel=nextChannel;nc=nextNc;
}
WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
}
template<int ReadPeriod=0> __aicore__ inline void ProcessCoefficientPointer(GM_ADDR tiling) {
static_assert(sizeof(T)==4,"NC order uses float buffers");
static_assert(ReadPeriod==0,"coefficient stream retains three full input reads");
const int32_t width=StaticWidth?StaticWidth:this->w;
auto first=firstBuffer.template Get<float>();auto second=secondBuffer.template Get<float>();
auto acc0=accBuffer.template Get<float>();auto acc1=accAltBuffer.template Get<float>();
auto weights=outBuffer.template Get<float>();
LocalTensor<float> bias(TPosition::VECCALC,177216,512);
const int32_t plane=h*width,zeroRows=StaticWidth==64?((h+9)/8*8):h;
const int32_t pitch=StaticWidth==64?((zeroRows+1)*width+127)/128*128:(plane+3*width+127)/128*128;
LocalTensor<uint32_t> shiftMasks(TPosition::VECCALC,180224,136);
const int32_t block=GetBlockIdx(),total=n*c,quotient=total/cores,remainder=total%cores;
const int32_t begin=block*quotient+(block<remainder?block:remainder),end=begin+quotient+(block<remainder);
const int32_t count=end-begin,firstChannel=begin/n,channels=(end-1)/n-firstChannel+1;
const int32_t weightCount=channels*9;
if constexpr(StaticWidth==64){
if constexpr(ReadPeriod>0)if(count>=3){
GlobalTensor<uint32_t> maskGm;maskGm.SetGlobalBuffer((__gm__ uint32_t*)(tiling+sizeof(DwHeader)));
DataCopy(shiftMasks,maskGm,((plane+1+31)/32+7)/8*8);
}
}
DataCopyPad(weights,wgm[firstChannel*9],DataCopyExtParams{1,uint32_t(weightCount*4),0,0,0},
DataCopyPadExtParams<float>{true,0,uint8_t((weightCount+7)/8*8-weightCount),0.0f});
if(hasBias)DataCopyPad(bias,bgm[firstChannel],DataCopyExtParams{1,uint32_t(channels*4),0,0,0},
DataCopyPadExtParams<float>{true,0,uint8_t((channels+7)/8*8-channels),0.0f});
SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
if constexpr(StaticWidth==64){
SetMaskNorm();SetVectorMask<float>(0,uint64_t(0x00ffffff));
Duplicate<float,false>(first,0.0f,uint64_t(64),uint8_t(16),uint16_t(pitch/8),uint8_t(1));
Duplicate<float,false>(second,0.0f,uint64_t(64),uint8_t(16),uint16_t(pitch/8),uint8_t(1));
Duplicate<float,false>(first[2*width+plane],0.0f,uint64_t(64),uint8_t(8),uint16_t(pitch/8),uint8_t(1));
Duplicate<float,false>(second[2*width+plane],0.0f,uint64_t(64),uint8_t(8),uint16_t(pitch/8),uint8_t(1));
ResetMask();SetMaskNorm();
}else{Duplicate(first,0.0f,3*pitch);Duplicate(second,0.0f,3*pitch);}
Sync<HardEvent::V_MTE2>();
int32_t channel=firstChannel,batch=begin%n,previous=-1;int64_t nc=int64_t(batch)*c+channel;
LoadViews(nc,0,plane,pitch);WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
int32_t slot=0,phase=0;
for(int32_t task=begin;task<end;++task){
SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
auto packed=slot?second:first;
int32_t nextBatch=batch+1,nextChannel=channel;if(nextBatch==n){nextBatch=0;++nextChannel;}
const int64_t nextNc=int64_t(nextBatch)*c+nextChannel;
if(task+1<end){if(task>begin){if(slot)WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);else WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);}LoadViews(nextNc,slot^1,plane,pitch,(ReadPeriod>0 && phase==ReadPeriod-2));}
WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
if constexpr(StaticWidth==64){
if constexpr(ReadPeriod>0)if(phase==ReadPeriod-1){
SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(plane+1));
auto values=(__ubuf__ uint32_t*)packed.GetPhyAddr();
vreducev2(values+2*pitch+2*width,values+pitch+2*width,(__ubuf__ uint32_t*)shiftMasks.GetPhyAddr(),uint8_t(1),uint8_t(1),uint8_t(0),uint16_t(8),uint16_t(0));PipeBarrier<PIPE_V>();
ResetMask();SetMaskNorm();
}
SetMaskNorm();SetVectorMask<float>(0,uint64_t(0x0101010101010101));
Duplicate<float,false>(packed[width],0.0f,uint64_t(64),uint8_t(zeroRows/8),uint16_t(8),uint8_t(64));
SetVectorMask<float>(0,uint64_t(0x8080808080808080));
Duplicate<float,false>(packed[2*pitch+width+56],0.0f,uint64_t(64),uint8_t(zeroRows/8),uint16_t(8),uint8_t(64));
PipeBarrier<PIPE_V>();
}else{
ZeroSpatialColumns(packed[2*width],h,width,uint64_t(1));
ZeroSpatialColumns(packed[2*pitch+2*width],h,width,uint64_t(1)<<(width-1));
}
if(task-begin>=2){if(slot)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);}
auto acc=slot?acc1:acc0;
auto fw=reinterpret_cast<__ubuf__ float*>(weights.GetPhyAddr((channel-firstChannel)*9));
SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(plane));
Muls<float,false>(acc,packed[width],float(fw[0]),uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
Axpy<float,float,false>(acc,packed[1*pitch+width],float(fw[1]),uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
Axpy<float,float,false>(acc,packed[2*pitch+width],float(fw[2]),uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
Axpy<float,float,false>(acc,packed[2*width],float(fw[3]),uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
Axpy<float,float,false>(acc,packed[1*pitch+2*width],float(fw[4]),uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
Axpy<float,float,false>(acc,packed[2*pitch+2*width],float(fw[5]),uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
Axpy<float,float,false>(acc,packed[3*width],float(fw[6]),uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
Axpy<float,float,false>(acc,packed[1*pitch+3*width],float(fw[7]),uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
Axpy<float,float,false>(acc,packed[2*pitch+3*width],float(fw[8]),uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
if(slot)SetFlag<HardEvent::V_MTE2>(EVENT_ID2);else SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
if(hasBias)Adds<float,false>(acc,acc,float(*(reinterpret_cast<__ubuf__ float*>(bias.GetPhyAddr(channel-firstChannel)))),plane);ResetMask();SetMaskNorm();
Sync<HardEvent::V_MTE3>();DataCopy(ygm[nc*plane],acc,plane);
if(slot)SetFlag<HardEvent::MTE3_V>(EVENT_ID2);else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
slot^=1;if constexpr(ReadPeriod>0){++phase;if(phase==ReadPeriod)phase=0;}batch=nextBatch;channel=nextChannel;nc=nextNc;
}
WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
}
template<int ReadPeriod=0> __aicore__ inline void ProcessCoefficientTwin(GM_ADDR tiling) {
static_assert(sizeof(T)==4,"NC order uses float buffers");
static_assert(ReadPeriod==0,"coefficient stream retains three full input reads");
const int32_t width=StaticWidth?StaticWidth:this->w;
auto first=firstBuffer.template Get<float>();auto second=secondBuffer.template Get<float>();
auto acc0=accBuffer.template Get<float>();auto acc1=accAltBuffer.template Get<float>();
auto weights=outBuffer.template Get<float>();
LocalTensor<float> bias(TPosition::VECCALC,177216,512);
const int32_t plane=h*width,zeroRows=StaticWidth==64?((h+9)/8*8):h;
const int32_t pitch=StaticWidth==64?((zeroRows+1)*width+127)/128*128:(plane+3*width+127)/128*128;
LocalTensor<uint32_t> shiftMasks(TPosition::VECCALC,180224,136);
const int32_t block=GetBlockIdx(),total=n*c,quotient=total/cores,remainder=total%cores;
const int32_t begin=block*quotient+(block<remainder?block:remainder),end=begin+quotient+(block<remainder);
const int32_t count=end-begin,firstChannel=begin/n,channels=(end-1)/n-firstChannel+1;
const int32_t weightCount=channels*9;
if constexpr(StaticWidth==64){
if constexpr(ReadPeriod>0)if(count>=3){
GlobalTensor<uint32_t> maskGm;maskGm.SetGlobalBuffer((__gm__ uint32_t*)(tiling+sizeof(DwHeader)));
DataCopy(shiftMasks,maskGm,((plane+1+31)/32+7)/8*8);
}
}
DataCopyPad(weights,wgm[firstChannel*9],DataCopyExtParams{1,uint32_t(weightCount*4),0,0,0},
DataCopyPadExtParams<float>{true,0,uint8_t((weightCount+7)/8*8-weightCount),0.0f});
if(hasBias)DataCopyPad(bias,bgm[firstChannel],DataCopyExtParams{1,uint32_t(channels*4),0,0,0},
DataCopyPadExtParams<float>{true,0,uint8_t((channels+7)/8*8-channels),0.0f});
SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
if constexpr(StaticWidth==64){
SetMaskNorm();SetVectorMask<float>(0,uint64_t(0x00ffffff));
Duplicate<float,false>(first,0.0f,uint64_t(64),uint8_t(16),uint16_t(pitch/8),uint8_t(1));
Duplicate<float,false>(second,0.0f,uint64_t(64),uint8_t(16),uint16_t(pitch/8),uint8_t(1));
Duplicate<float,false>(first[2*width+plane],0.0f,uint64_t(64),uint8_t(8),uint16_t(pitch/8),uint8_t(1));
Duplicate<float,false>(second[2*width+plane],0.0f,uint64_t(64),uint8_t(8),uint16_t(pitch/8),uint8_t(1));
ResetMask();SetMaskNorm();
}else{Duplicate(first,0.0f,3*pitch);Duplicate(second,0.0f,3*pitch);}
Sync<HardEvent::V_MTE2>();
int32_t channel=firstChannel,batch=begin%n,previous=-1;int64_t nc=int64_t(batch)*c+channel;
LoadViews(nc,0,plane,pitch);WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
int32_t slot=0,phase=0;
for(int32_t task=begin;task<end;++task){
SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
auto packed=slot?second:first;
int32_t nextBatch=batch+1,nextChannel=channel;if(nextBatch==n){nextBatch=0;++nextChannel;}
const int64_t nextNc=int64_t(nextBatch)*c+nextChannel;
if(task+1<end){if(task>begin){if(slot)WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);else WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);}LoadViews(nextNc,slot^1,plane,pitch,(ReadPeriod>0 && phase==ReadPeriod-2));}
WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
if constexpr(StaticWidth==64){
if constexpr(ReadPeriod>0)if(phase==ReadPeriod-1){
SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(plane+1));
auto values=(__ubuf__ uint32_t*)packed.GetPhyAddr();
vreducev2(values+2*pitch+2*width,values+pitch+2*width,(__ubuf__ uint32_t*)shiftMasks.GetPhyAddr(),uint8_t(1),uint8_t(1),uint8_t(0),uint16_t(8),uint16_t(0));PipeBarrier<PIPE_V>();
ResetMask();SetMaskNorm();
}
SetMaskNorm();SetVectorMask<float>(0,uint64_t(0x0101010101010101));
Duplicate<float,false>(packed[width],0.0f,uint64_t(64),uint8_t(zeroRows/8),uint16_t(8),uint8_t(64));
SetVectorMask<float>(0,uint64_t(0x8080808080808080));
Duplicate<float,false>(packed[2*pitch+width+56],0.0f,uint64_t(64),uint8_t(zeroRows/8),uint16_t(8),uint8_t(64));
PipeBarrier<PIPE_V>();
}else{
ZeroSpatialColumns(packed[2*width],h,width,uint64_t(1));
ZeroSpatialColumns(packed[2*pitch+2*width],h,width,uint64_t(1)<<(width-1));
}
if(task-begin>=2){if(slot)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);}
auto acc=slot?acc1:acc0;auto upper=acc[plane/2];
auto fw=reinterpret_cast<__ubuf__ float*>(weights.GetPhyAddr((channel-firstChannel)*9));
SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(plane/2));
{const float tapValue=float(fw[0]);Muls<float,false>(acc,packed[width],tapValue,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});Muls<float,false>(upper,packed[width+plane/2],tapValue,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});}
PipeBarrier<PIPE_V>();
{const float tapValue=float(fw[1]);Axpy<float,float,false>(acc,packed[1*pitch+width],tapValue,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});Axpy<float,float,false>(upper,packed[1*pitch+width+plane/2],tapValue,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});}
{const float tapValue=float(fw[2]);Axpy<float,float,false>(acc,packed[2*pitch+width],tapValue,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});Axpy<float,float,false>(upper,packed[2*pitch+width+plane/2],tapValue,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});}
{const float tapValue=float(fw[3]);Axpy<float,float,false>(acc,packed[2*width],tapValue,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});Axpy<float,float,false>(upper,packed[2*width+plane/2],tapValue,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});}
{const float tapValue=float(fw[4]);Axpy<float,float,false>(acc,packed[1*pitch+2*width],tapValue,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});Axpy<float,float,false>(upper,packed[1*pitch+2*width+plane/2],tapValue,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});}
{const float tapValue=float(fw[5]);Axpy<float,float,false>(acc,packed[2*pitch+2*width],tapValue,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});Axpy<float,float,false>(upper,packed[2*pitch+2*width+plane/2],tapValue,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});}
{const float tapValue=float(fw[6]);Axpy<float,float,false>(acc,packed[3*width],tapValue,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});Axpy<float,float,false>(upper,packed[3*width+plane/2],tapValue,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});}
{const float tapValue=float(fw[7]);Axpy<float,float,false>(acc,packed[1*pitch+3*width],tapValue,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});Axpy<float,float,false>(upper,packed[1*pitch+3*width+plane/2],tapValue,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});}
{const float tapValue=float(fw[8]);Axpy<float,float,false>(acc,packed[2*pitch+3*width],tapValue,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});Axpy<float,float,false>(upper,packed[2*pitch+3*width+plane/2],tapValue,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});}
if(slot)SetFlag<HardEvent::V_MTE2>(EVENT_ID2);else SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
if(hasBias){const float value=float(*(reinterpret_cast<__ubuf__ float*>(bias.GetPhyAddr(channel-firstChannel))));
Adds<float,false>(acc,acc,value,plane/2);Adds<float,false>(upper,upper,value,plane/2);}
ResetMask();SetMaskNorm();
Sync<HardEvent::V_MTE3>();DataCopy(ygm[nc*plane],acc,plane);
if(slot)SetFlag<HardEvent::MTE3_V>(EVENT_ID2);else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
slot^=1;if constexpr(ReadPeriod>0){++phase;if(phase==ReadPeriod)phase=0;}batch=nextBatch;channel=nextChannel;nc=nextNc;
}
WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
}
template<int ReadPeriod=0> __aicore__ inline void ProcessNativeTwin(GM_ADDR tiling) {
static_assert(sizeof(T)==4,"NC order uses float buffers");
static_assert(ReadPeriod==0,"coefficient stream retains three full input reads");
const int32_t width=StaticWidth?StaticWidth:this->w;
auto first=firstBuffer.template Get<float>();auto second=secondBuffer.template Get<float>();
auto acc0=accBuffer.template Get<float>();auto acc1=accAltBuffer.template Get<float>();
auto weights=outBuffer.template Get<float>();
LocalTensor<float> bias(TPosition::VECCALC,177216,512);
const int32_t plane=h*width,zeroRows=StaticWidth==64?((h+9)/8*8):h;
const int32_t pitch=StaticWidth==64?((zeroRows+1)*width+127)/128*128:(plane+3*width+127)/128*128;
LocalTensor<uint32_t> shiftMasks(TPosition::VECCALC,180224,136);
const int32_t block=GetBlockIdx(),total=n*c,quotient=total/cores,remainder=total%cores;
const int32_t begin=block*quotient+(block<remainder?block:remainder),end=begin+quotient+(block<remainder);
const int32_t count=end-begin,firstChannel=begin/n,channels=(end-1)/n-firstChannel+1;
const int32_t weightCount=channels*9;
if constexpr(StaticWidth==64){
if constexpr(ReadPeriod>0)if(count>=3){
GlobalTensor<uint32_t> maskGm;maskGm.SetGlobalBuffer((__gm__ uint32_t*)(tiling+sizeof(DwHeader)));
DataCopy(shiftMasks,maskGm,((plane+1+31)/32+7)/8*8);
}
}
DataCopyPad(weights,wgm[firstChannel*9],DataCopyExtParams{1,uint32_t(weightCount*4),0,0,0},
DataCopyPadExtParams<float>{true,0,uint8_t((weightCount+7)/8*8-weightCount),0.0f});
if(hasBias)DataCopyPad(bias,bgm[firstChannel],DataCopyExtParams{1,uint32_t(channels*4),0,0,0},
DataCopyPadExtParams<float>{true,0,uint8_t((channels+7)/8*8-channels),0.0f});
SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
if constexpr(StaticWidth==64){
SetMaskNorm();SetVectorMask<float>(0,uint64_t(0x00ffffff));
Duplicate<float,false>(first,0.0f,uint64_t(64),uint8_t(16),uint16_t(pitch/8),uint8_t(1));
Duplicate<float,false>(second,0.0f,uint64_t(64),uint8_t(16),uint16_t(pitch/8),uint8_t(1));
Duplicate<float,false>(first[2*width+plane],0.0f,uint64_t(64),uint8_t(8),uint16_t(pitch/8),uint8_t(1));
Duplicate<float,false>(second[2*width+plane],0.0f,uint64_t(64),uint8_t(8),uint16_t(pitch/8),uint8_t(1));
ResetMask();SetMaskNorm();
}else{Duplicate(first,0.0f,3*pitch);Duplicate(second,0.0f,3*pitch);}
Sync<HardEvent::V_MTE2>();
int32_t channel=firstChannel,batch=begin%n,previous=-1;int64_t nc=int64_t(batch)*c+channel;
LoadViews(nc,0,plane,pitch);WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
int32_t slot=0,phase=0;
for(int32_t task=begin;task<end;++task){
SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
auto packed=slot?second:first;
int32_t nextBatch=batch+1,nextChannel=channel;if(nextBatch==n){nextBatch=0;++nextChannel;}
const int64_t nextNc=int64_t(nextBatch)*c+nextChannel;
if(task+1<end){if(task>begin){if(slot)WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);else WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);}LoadViews(nextNc,slot^1,plane,pitch,(ReadPeriod>0 && phase==ReadPeriod-2));}
WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
if constexpr(StaticWidth==64){
if constexpr(ReadPeriod>0)if(phase==ReadPeriod-1){
SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(plane+1));
auto values=(__ubuf__ uint32_t*)packed.GetPhyAddr();
vreducev2(values+2*pitch+2*width,values+pitch+2*width,(__ubuf__ uint32_t*)shiftMasks.GetPhyAddr(),uint8_t(1),uint8_t(1),uint8_t(0),uint16_t(8),uint16_t(0));PipeBarrier<PIPE_V>();
ResetMask();SetMaskNorm();
}
SetMaskNorm();SetVectorMask<float>(0,uint64_t(0x0101010101010101));
Duplicate<float,false>(packed[width],0.0f,uint64_t(64),uint8_t(zeroRows/8),uint16_t(8),uint8_t(64));
SetVectorMask<float>(0,uint64_t(0x8080808080808080));
Duplicate<float,false>(packed[2*pitch+width+56],0.0f,uint64_t(64),uint8_t(zeroRows/8),uint16_t(8),uint8_t(64));
PipeBarrier<PIPE_V>();
}else{
ZeroSpatialColumns(packed[2*width],h,width,uint64_t(1));
ZeroSpatialColumns(packed[2*pitch+2*width],h,width,uint64_t(1)<<(width-1));
}
if(task-begin>=2){if(slot)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);}
auto acc=slot?acc1:acc0;
SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(plane/2));
DwGuardNativePairMath<64,4096,4736>(
reinterpret_cast<__ubuf__ float*>(acc.GetPhyAddr()),
reinterpret_cast<__ubuf__ float*>(acc.GetPhyAddr()+sizeof(float)*(plane/2)),
reinterpret_cast<__ubuf__ float*>(packed.GetPhyAddr()),
reinterpret_cast<__ubuf__ float*>(weights.GetPhyAddr((channel-firstChannel)*9)),
reinterpret_cast<__ubuf__ float*>(bias.GetPhyAddr(channel-firstChannel)),hasBias,slot);
ResetMask();SetMaskNorm();
Sync<HardEvent::V_MTE3>();DataCopy(ygm[nc*plane],acc,plane);
if(slot)SetFlag<HardEvent::MTE3_V>(EVENT_ID2);else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
slot^=1;if constexpr(ReadPeriod>0){++phase;if(phase==ReadPeriod)phase=0;}batch=nextBatch;channel=nextChannel;nc=nextNc;
}
WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
}
template<int ReadPeriod=0> __aicore__ inline void ProcessFullNative(GM_ADDR tiling) {
static_assert(sizeof(T)==4,"NC order uses float buffers");
static_assert(ReadPeriod==0,"coefficient stream retains three full input reads");
const int32_t width=StaticWidth?StaticWidth:this->w;
auto first=firstBuffer.template Get<float>();auto second=secondBuffer.template Get<float>();
auto acc0=accBuffer.template Get<float>();auto acc1=accAltBuffer.template Get<float>();
auto weights=outBuffer.template Get<float>();
LocalTensor<float> bias(TPosition::VECCALC,177216,512);
const int32_t plane=h*width,zeroRows=StaticWidth==64?((h+9)/8*8):h;
const int32_t pitch=StaticWidth==64?((zeroRows+1)*width+127)/128*128:(plane+3*width+127)/128*128;
LocalTensor<uint32_t> shiftMasks(TPosition::VECCALC,180224,136);
const int32_t block=GetBlockIdx(),total=n*c,quotient=total/cores,remainder=total%cores;
const int32_t begin=block*quotient+(block<remainder?block:remainder),end=begin+quotient+(block<remainder);
const int32_t count=end-begin,firstChannel=begin/n,channels=(end-1)/n-firstChannel+1;
const int32_t weightCount=channels*9;
if constexpr(StaticWidth==64){
if constexpr(ReadPeriod>0)if(count>=3){
GlobalTensor<uint32_t> maskGm;maskGm.SetGlobalBuffer((__gm__ uint32_t*)(tiling+sizeof(DwHeader)));
DataCopy(shiftMasks,maskGm,((plane+1+31)/32+7)/8*8);
}
}
DataCopyPad(weights,wgm[firstChannel*9],DataCopyExtParams{1,uint32_t(weightCount*4),0,0,0},
DataCopyPadExtParams<float>{true,0,uint8_t((weightCount+7)/8*8-weightCount),0.0f});
if(hasBias)DataCopyPad(bias,bgm[firstChannel],DataCopyExtParams{1,uint32_t(channels*4),0,0,0},
DataCopyPadExtParams<float>{true,0,uint8_t((channels+7)/8*8-channels),0.0f});
SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
if constexpr(StaticWidth==64){
SetMaskNorm();SetVectorMask<float>(0,uint64_t(0x00ffffff));
Duplicate<float,false>(first,0.0f,uint64_t(64),uint8_t(16),uint16_t(pitch/8),uint8_t(1));
Duplicate<float,false>(second,0.0f,uint64_t(64),uint8_t(16),uint16_t(pitch/8),uint8_t(1));
Duplicate<float,false>(first[2*width+plane],0.0f,uint64_t(64),uint8_t(8),uint16_t(pitch/8),uint8_t(1));
Duplicate<float,false>(second[2*width+plane],0.0f,uint64_t(64),uint8_t(8),uint16_t(pitch/8),uint8_t(1));
ResetMask();SetMaskNorm();
}else{Duplicate(first,0.0f,3*pitch);Duplicate(second,0.0f,3*pitch);}
Sync<HardEvent::V_MTE2>();
int32_t channel=firstChannel,batch=begin%n,previous=-1;int64_t nc=int64_t(batch)*c+channel;
LoadViews(nc,0,plane,pitch);WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
int32_t slot=0,phase=0;
for(int32_t task=begin;task<end;++task){
SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
auto packed=slot?second:first;
int32_t nextBatch=batch+1,nextChannel=channel;if(nextBatch==n){nextBatch=0;++nextChannel;}
const int64_t nextNc=int64_t(nextBatch)*c+nextChannel;
if(task+1<end){if(task>begin){if(slot)WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);else WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);}LoadViews(nextNc,slot^1,plane,pitch,(ReadPeriod>0 && phase==ReadPeriod-2));}
WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
if constexpr(StaticWidth==64){
if constexpr(ReadPeriod>0)if(phase==ReadPeriod-1){
SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(plane+1));
auto values=(__ubuf__ uint32_t*)packed.GetPhyAddr();
vreducev2(values+2*pitch+2*width,values+pitch+2*width,(__ubuf__ uint32_t*)shiftMasks.GetPhyAddr(),uint8_t(1),uint8_t(1),uint8_t(0),uint16_t(8),uint16_t(0));PipeBarrier<PIPE_V>();
ResetMask();SetMaskNorm();
}
SetMaskNorm();SetVectorMask<float>(0,uint64_t(0x0101010101010101));
Duplicate<float,false>(packed[width],0.0f,uint64_t(64),uint8_t(zeroRows/8),uint16_t(8),uint8_t(64));
SetVectorMask<float>(0,uint64_t(0x8080808080808080));
Duplicate<float,false>(packed[2*pitch+width+56],0.0f,uint64_t(64),uint8_t(zeroRows/8),uint16_t(8),uint8_t(64));
PipeBarrier<PIPE_V>();
}else{
ZeroSpatialColumns(packed[2*width],h,width,uint64_t(1));
ZeroSpatialColumns(packed[2*pitch+2*width],h,width,uint64_t(1)<<(width-1));
}
if(task-begin>=2){if(slot)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);}
auto acc=slot?acc1:acc0;
SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(plane));
DwGuardFullNativeMath<64,4736>(
reinterpret_cast<__ubuf__ float*>(acc.GetPhyAddr()),
reinterpret_cast<__ubuf__ float*>(packed.GetPhyAddr()),
reinterpret_cast<__ubuf__ float*>(weights.GetPhyAddr((channel-firstChannel)*9)),
reinterpret_cast<__ubuf__ float*>(bias.GetPhyAddr(channel-firstChannel)),hasBias,slot);
ResetMask();SetMaskNorm();
Sync<HardEvent::V_MTE3>();DataCopy(ygm[nc*plane],acc,plane);
if(slot)SetFlag<HardEvent::MTE3_V>(EVENT_ID2);else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
slot^=1;if constexpr(ReadPeriod>0){++phase;if(phase==ReadPeriod)phase=0;}batch=nextBatch;channel=nextChannel;nc=nextNc;
}
WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
}
template<int ReadPeriod=0> __aicore__ inline void ProcessRotate(GM_ADDR tiling) {
static_assert(sizeof(T)==4,"NC order uses float buffers");
static_assert(ReadPeriod==0,"coefficient stream retains three full input reads");
const int32_t width=StaticWidth?StaticWidth:this->w;
auto first=firstBuffer.template Get<float>();auto second=secondBuffer.template Get<float>();
auto acc0=accBuffer.template Get<float>();auto acc1=accAltBuffer.template Get<float>();
LocalTensor<float> weights(TPosition::VECCALC,178176,240);
LocalTensor<float> scratch(TPosition::VECCALC,161024,4096);
LocalTensor<float> bias(TPosition::VECCALC,179200,32);
const int32_t plane=h*width,zeroRows=StaticWidth==64?((h+9)/8*8):h;
const int32_t pitch=StaticWidth==64?((zeroRows+1)*width+127)/128*128:(plane+3*width+127)/128*128;
LocalTensor<uint32_t> shiftMasks(TPosition::VECCALC,180224,136);
const int32_t block=GetBlockIdx(),total=n*c,quotient=total/cores,remainder=total%cores;
const int32_t begin=block*quotient+(block<remainder?block:remainder),end=begin+quotient+(block<remainder);
const int32_t count=end-begin,firstChannel=begin/n,channels=(end-1)/n-firstChannel+1;
const int32_t weightCount=channels*9;
if constexpr(StaticWidth==64){
if constexpr(ReadPeriod>0)if(count>=3){
GlobalTensor<uint32_t> maskGm;maskGm.SetGlobalBuffer((__gm__ uint32_t*)(tiling+sizeof(DwHeader)));
DataCopy(shiftMasks,maskGm,((plane+1+31)/32+7)/8*8);
}
}
DataCopyPad(weights,wgm[firstChannel*9],DataCopyExtParams{1,uint32_t(weightCount*4),0,0,0},
DataCopyPadExtParams<float>{true,0,uint8_t((weightCount+7)/8*8-weightCount),0.0f});
if(hasBias)DataCopyPad(bias,bgm[firstChannel],DataCopyExtParams{1,uint32_t(channels*4),0,0,0},
DataCopyPadExtParams<float>{true,0,uint8_t((channels+7)/8*8-channels),0.0f});
SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
if constexpr(StaticWidth==64){
SetMaskNorm();SetVectorMask<float>(0,uint64_t(0x00ffffff));
Duplicate<float,false>(first,0.0f,uint64_t(64),uint8_t(16),uint16_t(pitch/8),uint8_t(1));
Duplicate<float,false>(second,0.0f,uint64_t(64),uint8_t(16),uint16_t(pitch/8),uint8_t(1));
Duplicate<float,false>(first[2*width+plane],0.0f,uint64_t(64),uint8_t(8),uint16_t(pitch/8),uint8_t(1));
Duplicate<float,false>(second[2*width+plane],0.0f,uint64_t(64),uint8_t(8),uint16_t(pitch/8),uint8_t(1));
ResetMask();SetMaskNorm();
}else{Duplicate(first,0.0f,3*pitch);Duplicate(second,0.0f,3*pitch);}
Sync<HardEvent::V_MTE2>();
int32_t channel=firstChannel,batch=begin%n,previous=-1;int64_t nc=int64_t(batch)*c+channel;
LoadViews(nc,0,plane,pitch);WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
int32_t slot=0,phase=0;
for(int32_t task=begin;task<end;++task){
SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
auto packed=slot?second:first;
int32_t nextBatch=batch+1,nextChannel=channel;if(nextBatch==n){nextBatch=0;++nextChannel;}
const int64_t nextNc=int64_t(nextBatch)*c+nextChannel;
if(task+1<end){if(task>begin){if(slot)WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);else WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);}LoadViews(nextNc,slot^1,plane,pitch,(ReadPeriod>0 && phase==ReadPeriod-2));}
WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
if constexpr(StaticWidth==64){
if constexpr(ReadPeriod>0)if(phase==ReadPeriod-1){
SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(plane+1));
auto values=(__ubuf__ uint32_t*)packed.GetPhyAddr();
vreducev2(values+2*pitch+2*width,values+pitch+2*width,(__ubuf__ uint32_t*)shiftMasks.GetPhyAddr(),uint8_t(1),uint8_t(1),uint8_t(0),uint16_t(8),uint16_t(0));PipeBarrier<PIPE_V>();
ResetMask();SetMaskNorm();
}
SetMaskNorm();SetVectorMask<float>(0,uint64_t(0x0101010101010101));
Duplicate<float,false>(packed[width],0.0f,uint64_t(64),uint8_t(zeroRows/8),uint16_t(8),uint8_t(64));
SetVectorMask<float>(0,uint64_t(0x8080808080808080));
Duplicate<float,false>(packed[2*pitch+width+56],0.0f,uint64_t(64),uint8_t(zeroRows/8),uint16_t(8),uint8_t(64));
PipeBarrier<PIPE_V>();
}else{
ZeroSpatialColumns(packed[2*width],h,width,uint64_t(1));
ZeroSpatialColumns(packed[2*pitch+2*width],h,width,uint64_t(1)<<(width-1));
}
if(task-begin>=2){if(slot)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);}
auto acc=slot?acc1:acc0;
SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(plane));
DwGuardRotateMath<64,4736>(
reinterpret_cast<__ubuf__ float*>(acc.GetPhyAddr()),
reinterpret_cast<__ubuf__ float*>(scratch.GetPhyAddr()),
reinterpret_cast<__ubuf__ float*>(packed.GetPhyAddr()),
reinterpret_cast<__ubuf__ float*>(weights.GetPhyAddr((channel-firstChannel)*9)),
reinterpret_cast<__ubuf__ float*>(bias.GetPhyAddr(channel-firstChannel)),hasBias,slot);
ResetMask();SetMaskNorm();
Sync<HardEvent::V_MTE3>();DataCopy(ygm[nc*plane],acc,plane);
if(slot)SetFlag<HardEvent::MTE3_V>(EVENT_ID2);else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
slot^=1;if constexpr(ReadPeriod>0){++phase;if(phase==ReadPeriod)phase=0;}batch=nextBatch;channel=nextChannel;nc=nextNc;
}
WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
}
template<int ReadPeriod=0> __aicore__ inline void ProcessCopyRotate(GM_ADDR xAddr, GM_ADDR wAddr, GM_ADDR bAddr, GM_ADDR yAddr) {
static_assert(sizeof(T)==4,"NC order uses float buffers");
static_assert(ReadPeriod==0,"1x aligned GM read + channel-outer + L2 write-bypass + pure CCE");
static_assert(StaticWidth == 64, "Staged views use 64-wide planes");
constexpr int Width = 64;
constexpr int Guard = 8;
constexpr int TopGuard = Width;
constexpr int RawLead = Guard + TopGuard;
constexpr int ViewSlotFloats = 4240;
constexpr int MaskWords = 136;
constexpr uint64_t Center0Base = 224ULL;
constexpr uint64_t Center1Base = 17632ULL;
constexpr uint64_t AccOddBase  = 36096ULL;
constexpr uint64_t LeftBase    = 65792ULL;
constexpr uint64_t RightBase   = 83200ULL;
constexpr uint64_t AccEven0Base = 131072ULL;
constexpr uint64_t AccEven1Base = 147456ULL;
constexpr uint64_t MaskLBase    = 164096ULL;
constexpr uint64_t MaskRBase    = 164864ULL;
constexpr uint64_t WUbBase      = 165888ULL;
constexpr uint64_t BUbBase      = 184832ULL;
static_assert(Center1Base + uint64_t(ViewSlotFloats) * 4ULL <= AccOddBase && AccOddBase + 16384ULL <= 65536ULL);
static_assert(RightBase + uint64_t(ViewSlotFloats) * 4ULL <= 131072ULL);
static_assert(AccEven1Base + 16384ULL <= MaskLBase && MaskRBase + uint64_t(MaskWords) * 4ULL <= WUbBase);
static_assert(WUbBase + 18944ULL == BUbBase && BUbBase + 2560ULL <= 196608ULL);
const int32_t plane = h * Width;
const uint16_t planeBlocks32B = uint16_t(plane >> 3);
const int32_t block = GetBlockIdx(), total = n * c, quotient = total / cores, remainder = total % cores;
const int32_t begin = block * quotient + (block < remainder ? block : remainder);
const int32_t end = begin + quotient + (block < remainder);
const int32_t count = end - begin;
if (count <= 0) return;
if (int64_t(n) * c * plane * int64_t(sizeof(T)) >= (32LL << 20)) {
xgm.template SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
}
auto* xGm = xgm.GetPhyAddr(0);
auto* yGm = reinterpret_cast<__gm__ float*>(yAddr);
const auto* wGm = reinterpret_cast<const __gm__ float*>(wAddr);
const auto* bGm = reinterpret_cast<const __gm__ float*>(bAddr);
auto* center0Ptr = reinterpret_cast<__ubuf__ float*>(Center0Base);
auto* center1Ptr = reinterpret_cast<__ubuf__ float*>(Center1Base);
auto* leftPtr    = reinterpret_cast<__ubuf__ float*>(LeftBase);
auto* rightPtr   = reinterpret_cast<__ubuf__ float*>(RightBase);
auto* accOddPtr  = reinterpret_cast<__ubuf__ float*>(AccOddBase);
auto* accEven0Ptr = reinterpret_cast<__ubuf__ float*>(AccEven0Base);
auto* accEven1Ptr = reinterpret_cast<__ubuf__ float*>(AccEven1Base);
auto* maskLPtr   = reinterpret_cast<__ubuf__ uint32_t*>(MaskLBase);
auto* maskRPtr   = reinterpret_cast<__ubuf__ uint32_t*>(MaskRBase);
int32_t curC = begin / n;
int32_t curB = begin - curC * n;
const int32_t firstC = curC;
const int32_t lastC = (end - 1) / n;
const int32_t chCount = lastC - firstC + 1;
int64_t curNc = int64_t(curB) * c + curC;
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
vector_dup(center0Ptr, 0.0f, uint8_t(1), 1, 1, 8, 0);
vector_dup(center0Ptr + RawLead + plane, 0.0f, uint8_t(1), 1, 1, 8, 0);
if (count > 1) {
vector_dup(center1Ptr, 0.0f, uint8_t(1), 1, 1, 8, 0);
vector_dup(center1Ptr + RawLead + plane, 0.0f, uint8_t(1), 1, 1, 8, 0);
}
set_vector_mask(0, uint64_t(0xFFULL));
vector_dup(center0Ptr + 64, 0.0f, uint8_t(1), 1, 1, 8, 0);
vector_dup(center0Ptr + RawLead + plane + 64, 0.0f, uint8_t(1), 1, 1, 8, 0);
if (count > 1) {
vector_dup(center1Ptr + 64, 0.0f, uint8_t(1), 1, 1, 8, 0);
vector_dup(center1Ptr + RawLead + plane + 64, 0.0f, uint8_t(1), 1, 1, 8, 0);
}
SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(center0Ptr + RawLead),
reinterpret_cast<__gm__ void*>(xGm + curNc * plane),
0, uint16_t(1), planeBlocks32B, uint16_t(0), uint16_t(0));
SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
const bool cacheWB = (chCount <= 512);
const __ubuf__ float* wUbBase = reinterpret_cast<const __ubuf__ float*>(WUbBase);
const __ubuf__ float* bUbBase = reinterpret_cast<const __ubuf__ float*>(BUbBase);
if (cacheWB) {
const int32_t wByte0 = firstC * 36;
const int32_t wOff0 = wByte0 & ~31;
const int32_t wEnd0 = ((firstC + chCount) * 36 + 31) & ~31;
if (wEnd0 <= c * 36) {
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(WUbBase),
reinterpret_cast<__gm__ void*>(wAddr + wOff0),
0, uint16_t(1), uint16_t((wEnd0 - wOff0) >> 5), uint16_t(0), uint16_t(0));
wUbBase = reinterpret_cast<const __ubuf__ float*>(WUbBase) + ((wByte0 - wOff0) >> 2);
} else {
copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ half*>(WUbBase),
reinterpret_cast<__gm__ half*>(wAddr + wByte0),
0, uint16_t(1), uint32_t(chCount * 36), 0, 0, 0, 0);
}
if (hasBias) {
const int32_t bByte0 = firstC * 4;
const int32_t bOff0 = bByte0 & ~31;
const int32_t bEnd0 = ((firstC + chCount) * 4 + 31) & ~31;
if (bEnd0 <= c * 4) {
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(BUbBase),
reinterpret_cast<__gm__ void*>(bAddr + bOff0),
0, uint16_t(1), uint16_t((bEnd0 - bOff0) >> 5), uint16_t(0), uint16_t(0));
bUbBase = reinterpret_cast<const __ubuf__ float*>(BUbBase) + ((bByte0 - bOff0) >> 2);
} else {
copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ half*>(BUbBase),
reinterpret_cast<__gm__ half*>(bAddr + bByte0),
0, uint16_t(1), uint32_t(chCount * 4), 0, 0, 0, 0);
}
}
SetFlag<HardEvent::MTE2_S>(EVENT_ID3);
}
set_vector_mask(0, ~uint64_t(0));
vector_dup(leftPtr, 0.0f, uint8_t(1), 1, 1, 8, 0);
vector_dup(leftPtr + TopGuard + plane, 0.0f, uint8_t(1), 1, 1, 8, 0);
vector_dup(rightPtr, 0.0f, uint8_t(1), 1, 1, 8, 0);
vector_dup(rightPtr + TopGuard + plane, 0.0f, uint8_t(1), 1, 1, 8, 0);
vector_dup(maskLPtr, ~uint32_t(0), uint8_t(3), 1, 1, 8, 0);
vector_dup(maskRPtr, ~uint32_t(0), uint8_t(3), 1, 1, 8, 0);
PipeBarrier<PIPE_V>();
set_vector_mask(0, uint64_t(1));
vector_dup(maskLPtr, uint32_t(0xFFFFFF80u), uint8_t(1), 1, 1, 8, 0);
vector_dup(maskRPtr, uint32_t(0xFFFFFFFEu), uint8_t(1), 1, 1, 8, 0);
PipeBarrier<PIPE_V>();
if (cacheWB) {
WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
}
const uint8_t colFullRep = uint8_t(h >> 3);
const int32_t colTailRows = h & 7;
const uint64_t colTailMask = colTailRows ? ((uint64_t(1) << (colTailRows * 8)) - 1ULL) : 0ULL;
int32_t prevC = -1;
float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, w4 = 0.0f, w5 = 0.0f, w6 = 0.0f, w7 = 0.0f, w8 = 0.0f, bv = 0.0f;
for (int32_t iter = 0; iter < count; ++iter) {
const int32_t slot = iter & 1;
int32_t nextB = curB + 1, nextC = curC;
if (nextB == n) { nextB = 0; ++nextC; }
const int64_t nextNc = int64_t(nextB) * c + nextC;
if (iter + 1 < count) {
if (iter > 0) {
if (slot) WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
else WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
}
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>((slot ? center0Ptr : center1Ptr) + RawLead),
reinterpret_cast<__gm__ void*>(xGm + nextNc * plane),
0, uint16_t(1), planeBlocks32B, uint16_t(0), uint16_t(0));
if (slot) SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
else SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
}
if (curC != prevC) {
if (cacheWB) {
const auto* cw = wUbBase + (curC - firstC) * 9;
w0 = cw[0]; w1 = cw[1]; w2 = cw[2];
w3 = cw[3]; w4 = cw[4]; w5 = cw[5];
w6 = cw[6]; w7 = cw[7]; w8 = cw[8];
if (hasBias) bv = bUbBase[curC - firstC];
} else {
const auto* cw = wGm + curC * 9;
w0 = cw[0]; w1 = cw[1]; w2 = cw[2];
w3 = cw[3]; w4 = cw[4]; w5 = cw[5];
w6 = cw[6]; w7 = cw[7]; w8 = cw[8];
if (hasBias) bv = bGm[curC];
}
prevC = curC;
}
if (slot) WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
else WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
auto* centerPtr = slot ? center1Ptr : center0Ptr;
set_mask_count();
set_vector_mask(0, uint64_t(plane + 7));
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(leftPtr + TopGuard),
reinterpret_cast<__ubuf__ uint32_t*>(centerPtr + TopGuard),
maskLPtr, uint8_t(1), uint8_t(1), uint8_t(0), uint16_t(8), uint16_t(0));
set_vector_mask(0, uint64_t(plane + 1));
vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(rightPtr + TopGuard),
reinterpret_cast<__ubuf__ uint32_t*>(centerPtr + RawLead),
maskRPtr, uint8_t(1), uint8_t(1), uint8_t(0), uint16_t(8), uint16_t(0));
PipeBarrier<PIPE_V>();
set_mask_norm();
if (colFullRep > 0) {
set_vector_mask(0, uint64_t(0x0101010101010101ULL));
vector_dup(leftPtr + TopGuard, 0.0f, colFullRep, 8, 1, 64, 0);
set_vector_mask(0, uint64_t(0x8080808080808080ULL));
vector_dup(rightPtr + TopGuard + 56, 0.0f, colFullRep, 8, 1, 64, 0);
}
if (colTailRows > 0) {
const int32_t tailRowBase = int32_t(colFullRep) * 8 * Width;
set_vector_mask(0, uint64_t(0x0101010101010101ULL) & colTailMask);
vector_dup(leftPtr + TopGuard + tailRowBase, 0.0f, uint8_t(1), 8, 1, 64, 0);
set_vector_mask(0, uint64_t(0x8080808080808080ULL) & colTailMask);
vector_dup(rightPtr + TopGuard + tailRowBase + 56, 0.0f, uint8_t(1), 8, 1, 64, 0);
}
PipeBarrier<PIPE_V>();
if (iter >= 2) {
if (slot) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
}
auto* accEvenPtr = slot ? accEven1Ptr : accEven0Ptr;
set_mask_count();
set_vector_mask(0, uint64_t(plane));
vmuls(accEvenPtr, centerPtr + Guard, w1, 1, 1, 1, 8, 8);
vmuls(accOddPtr,  centerPtr + RawLead, w4, 1, 1, 1, 8, 8);
PipeBarrier<PIPE_V>();
vaxpy(accEvenPtr, centerPtr + RawLead + Width, w7, 1, 1, 1, 8, 8);
vaxpy(accOddPtr,  leftPtr + Width, w3, 1, 1, 1, 8, 8);
PipeBarrier<PIPE_V>();
if (slot) SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
else SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
vaxpy(accEvenPtr, leftPtr, w0, 1, 1, 1, 8, 8);
vaxpy(accOddPtr,  rightPtr + Width, w5, 1, 1, 1, 8, 8);
PipeBarrier<PIPE_V>();
vaxpy(accEvenPtr, leftPtr + 2 * Width, w6, 1, 1, 1, 8, 8);
PipeBarrier<PIPE_V>();
vaxpy(accEvenPtr, rightPtr, w2, 1, 1, 1, 8, 8);
PipeBarrier<PIPE_V>();
vaxpy(accEvenPtr, rightPtr + 2 * Width, w8, 1, 1, 1, 8, 8);
PipeBarrier<PIPE_V>();
vadd(accEvenPtr, accEvenPtr, accOddPtr, 1, 1, 1, 1, 8, 8, 8);
if (hasBias) {
PipeBarrier<PIPE_V>();
vadds(accEvenPtr, accEvenPtr, bv, 1, 1, 1, 8, 8);
}
SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(yGm + curNc * plane),
reinterpret_cast<__ubuf__ void*>(accEvenPtr),
0, uint16_t(1), planeBlocks32B, uint16_t(0), uint16_t(0));
if (slot) SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
curB = nextB;
curC = nextC;
curNc = nextNc;
}
set_mask_norm();
set_vector_mask(uint64_t(-1), uint64_t(-1));
WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
if (count > 1) WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
if (count > 1) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
}
private:
DwStaticBuffer<0,64000>firstBuffer;DwStaticBuffer<64000,64000>secondBuffer;
DwStaticBuffer<128000,16384>accBuffer;DwStaticBuffer<144384,16384>accAltBuffer;DwStaticBuffer<160832,16384>outBuffer;
DwStaticBuffer<177216,960>rawWeightBuffer;DwStaticBuffer<178176,960>weightBuffer;
DwStaticBuffer<179136,128>biasBuffer;
GlobalTensor<T>xgm,wgm,ygm;GlobalTensor<float>bgm;const __gm__ T* wRaw=nullptr;const __gm__ float* bRaw=nullptr;int32_t n,c,h,w,hasBias,cores;
};
class DepthwiseIndexedFlat {
public:
__aicore__ inline void Init(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,const DwHeader* td,GM_ADDR tiling){d=*td;d.stride=2;xgm.SetGlobalBuffer((__gm__ float*)x);wgm.SetGlobalBuffer((__gm__ float*)w);bgm.SetGlobalBuffer((__gm__ float*)b);ygm.SetGlobalBuffer((__gm__ float*)y);}
template<int KH,int KW> __aicore__ inline void Calculate(LocalTensor<float> acc,LocalTensor<float> temp,LocalTensor<float> packed,LocalTensor<float> fw) {
#pragma unroll
for(int kh=0;kh<KH;++kh) {
const int32_t shift=kh*d.dilation-d.pad;
int32_t first=shift<0?(-shift+d.stride-1)/d.stride:0,last=(d.h-1-shift)/d.stride+1;
if(last>d.oh)last=d.oh;if(first>d.oh)first=d.oh;
const int32_t rows=last-first;if(rows<=0)continue;
const int32_t inputRow=first*d.stride+shift,destination=first*d.outputPitch,source=(inputRow/d.stride)*d.outputPitch;
const int32_t parity=inputRow%d.stride,lanes=rows*d.outputPitch;
SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(lanes));
#pragma unroll
for(int kw=0;kw<KW;++kw) {
auto values=packed[(parity*KW+kw)*d.packStride+source];const float weight=DwCoefficientRead(fw,kh*KW+kw);
{Axpy<float,float,false>(acc[destination],values,weight,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();}
}
}
ResetMask();SetMaskNorm();
}
__aicore__ inline uint64_t LowMask(int32_t count){return count>=64?~uint64_t(0):count<=0?0:(uint64_t(1)<<count)-1;}
__aicore__ inline void LoadInput(LocalTensor<float> raw,int64_t nc,int64_t plane) {
const int32_t right=d.inputPitch-d.pad-plane;
DataCopyPad(raw,xgm[nc*plane],DataCopyExtParams{1,uint32_t(plane*4),0,0,0},DataCopyPadExtParams<float>{true,uint8_t(d.pad),uint8_t(right%8),0.0f});
}
__aicore__ inline void Process(){
auto index=indexBuffer.Get<int32_t>(),row=rowBuffer.Get<int32_t>(),scaled=scaledBuffer.Get<int32_t>();auto offsets=index.template ReinterpretCast<uint32_t>();
const int32_t count=d.packStride,q=d.outputPitch/8,magic=(65536+q-1)/q,pitch=d.outputPitch,maxColumn=d.ow-1,rowBytes=8*d.w;
for(int32_t i=0;i<8 && i<count;++i)index.SetValue(i,i);
Sync<HardEvent::S_V>();
for(int32_t length=8;length<count;length*=2) {
const int32_t active=count-length<length?count-length:length;
Adds(index[length],index,int32_t(length),active);PipeBarrier<PIPE_V>();
}SetMaskCount();SetVectorMask<int32_t,MaskMode::COUNTER>(0,uint64_t(count));
ShiftRight<int32_t,false>(row,index,int32_t(3),uint64_t(64),1,UnaryRepeatParams{1,1,8,8},false);PipeBarrier<PIPE_V>();
Muls<int32_t,false>(row,row,magic,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
ShiftRight<int32_t,false>(row,row,int32_t(16),uint64_t(64),1,UnaryRepeatParams{1,1,8,8},false);PipeBarrier<PIPE_V>();
Muls<int32_t,false>(scaled,row,pitch,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
Sub<int32_t,false>(index,index,scaled,uint64_t(64),1,BinaryRepeatParams{1,1,1,8,8,8});PipeBarrier<PIPE_V>();
Mins<int32_t,false>(index,index,maxColumn,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
ShiftLeft<int32_t,false>(index,index,int32_t(3),uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
Muls<int32_t,false>(row,row,rowBytes,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
Add<int32_t,false>(index,index,row,uint64_t(64),1,BinaryRepeatParams{1,1,1,8,8,8});PipeBarrier<PIPE_V>();ResetMask();SetMaskNorm();
auto raw=rawBuffer.Get<float>(),packed=packedBuffer.Get<float>(),acc=accBuffer.Get<float>(),temp=tempBuffer.Get<float>(),weights=weightBuffer.Get<float>(),bt=biasBuffer.Get<float>();
const int64_t plane=d.h*d.w,total=d.n*d.c,block=GetBlockIdx(),quotient=total/d.coreCount,remainder=total%d.coreCount;
const int64_t begin=block*quotient+(block<remainder?block:remainder),end=begin+quotient+(block<remainder);
const int32_t kernelElements=d.kh*d.kw,firstChannel=begin/d.n,lastChannel=(end-1)/d.n+1,channels=lastChannel-firstChannel;
const bool cacheWeights=channels*kernelElements<=240 && channels<=32;
if(cacheWeights){const int32_t count=channels*kernelElements,rounded=(count+7)/8*8;DataCopyPad(weights,wgm[firstChannel*kernelElements],DataCopyExtParams{1,uint32_t(count*4),0,0,0},DataCopyPadExtParams<float>{true,0,uint8_t(rounded-count),0.0f});if(d.hasBias)DataCopyPad(bt,bgm[firstChannel],DataCopyExtParams{1,uint32_t(channels*4),0,0,0},DataCopyPadExtParams<float>{true,0,uint8_t((channels+7)/8*8-channels),0.0f});Sync<HardEvent::MTE2_S>();}
const int32_t inputCount=d.inputPitch,lanes=d.oh*d.outputPitch;int64_t previousChannel=-1;float bv=0;int32_t slot=0;
Duplicate(raw,0.0f,inputCount);Duplicate(temp,0.0f,inputCount);Sync<HardEvent::V_MTE2>();
for(int64_t task=begin;task<end;++task){
const int64_t c=task/d.n,nc=(task%d.n)*d.c+c;const bool changed=c!=previousChannel;
if(changed && !cacheWeights){const int32_t k=d.kh*d.kw,ka=(k+7)/8*8;DataCopyPad(weights,wgm[c*k],DataCopyExtParams{1,uint32_t(k*4),0,0,0},DataCopyPadExtParams<float>{true,0,uint8_t(ka-k),0.0f});if(d.hasBias)DataCopyPad(bt,bgm[c],DataCopyExtParams{1,4,0,0,0},DataCopyPadExtParams<float>{true,0,7,0.0f});}
auto input=slot?temp:raw;if(task==begin)LoadInput(input,nc,plane);Sync<HardEvent::MTE2_V>();
if(changed){Sync<HardEvent::MTE2_S>();if(d.hasBias)bv=DwCoefficientRead(bt,cacheWeights?c-firstChannel:0);previousChannel=c;}
for(int32_t parity=0;parity<2;++parity)for(int32_t kw=0;kw<d.kw;++kw){
const int32_t rows=(d.h-1-parity)/2+1,count=rows*d.outputPitch,id=parity*d.kw+kw;if(count<=0)continue;
Gather(packed[id*d.packStride],input,offsets,uint32_t((parity*d.w+kw*d.dilation)*4),count);PipeBarrier<PIPE_V>();
const int32_t dx=kw*d.dilation-d.pad;
int32_t first=dx<0?(-dx+1)/2:0,last=(d.w-1-dx)/2+1;
if(first>d.ow)first=d.ow;if(last>d.ow)last=d.ow;
const uint64_t invalid=LowMask(d.outputPitch)&~(LowMask(last)&~LowMask(first));
if(invalid)ZeroSpatialColumns(packed[id*d.packStride],rows,d.outputPitch,invalid);
}
if(task+1<end){const int64_t next=task+1;Sync<HardEvent::V_MTE2>();LoadInput(slot?raw:temp,(next%d.n)*d.c+next/d.n,plane);}
Duplicate(acc,0.0f,lanes);PipeBarrier<PIPE_V>();
auto fw=weights[cacheWeights?(c-firstChannel)*kernelElements:0];
if(d.kh==3)Calculate<3,3>(acc,temp,packed,fw);else if(d.kh==5)Calculate<5,5>(acc,temp,packed,fw);else Calculate<1,1>(acc,temp,packed,fw);
if(d.hasBias){Adds(acc,acc,bv,lanes);PipeBarrier<PIPE_V>();}
Sync<HardEvent::V_MTE3>();DataCopyPad(ygm[nc*d.oh*d.ow],acc,DataCopyExtParams{uint16_t(d.oh),uint32_t(d.ow*4),0,0,0});Sync<HardEvent::MTE3_V>();slot^=1;
}
}
private:
DwStaticBuffer<0,8192>indexBuffer;DwStaticBuffer<8192,8192>rowBuffer;DwStaticBuffer<16384,8192>scaledBuffer;
DwStaticBuffer<24576,32768>rawBuffer;DwStaticBuffer<57344,64000>packedBuffer;
DwStaticBuffer<121344,32768>accBuffer;DwStaticBuffer<154112,32768>tempBuffer;
DwStaticBuffer<186880,960>weightBuffer;DwStaticBuffer<187840,128>biasBuffer;GlobalTensor<float>xgm,wgm,bgm,ygm;DwHeader d;
};
template<class T> class DepthwiseDilatedViews {
public:
__aicore__ inline uint64_t LowMask(int32_t count) {return count>=64?~uint64_t(0):count<=0?0:(uint64_t(1)<<count)-1;}
__aicore__ inline void Init(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,const DwHeader* td,GM_ADDR tiling) {
patternGm.SetGlobalBuffer((__gm__ uint32_t*)(tiling+sizeof(DwHeader)));
d=*td;{d.kh=3;d.kw=3;d.stride=1;}
xgm.SetGlobalBuffer((__gm__ T*)x);wgm.SetGlobalBuffer((__gm__ T*)w);bgm.SetGlobalBuffer((__gm__ float*)b);ygm.SetGlobalBuffer((__gm__ T*)y);
}
template<int KH,int KW> __aicore__ inline void Calculate(LocalTensor<float> acc,LocalTensor<float> temp,LocalTensor<float> packed,LocalTensor<float> fw) {
#pragma unroll
for(int kh=0;kh<KH;++kh) {
const int32_t shift=kh*d.dilation-d.pad;
int32_t first=shift<0?(-shift+d.stride-1)/d.stride:0,last=(d.h-1-shift)/d.stride+1;
if(last>d.oh)last=d.oh;if(first>d.oh)first=d.oh;
const int32_t rows=last-first;if(rows<=0)continue;
const int32_t inputRow=first*d.stride+shift,destination=first*d.ow,source=(inputRow/d.stride)*d.ow;
const int32_t parity=inputRow%d.stride,lanes=rows*d.ow;
SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(lanes));
#pragma unroll
for(int kw=0;kw<KW;++kw) {
auto values=packed[(parity*KW+kw)*d.packStride+source];const float weight=DwCoefficientRead(fw,kh*KW+kw);
if constexpr(sizeof(T)==2){Axpy<float,float,false>(acc[destination],values,weight,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();}
else {Axpy<float,float,false>(acc[destination],values,weight,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();}
}
}
ResetMask();SetMaskNorm();
}
__aicore__ inline void LoadViews(int64_t nc,int32_t slot,int64_t plane,int32_t rawViewStride) {
auto a=firstBuffer.template Get<T>();auto b=secondBuffer.template Get<T>();
const int64_t total=d.n*d.c*plane;
#pragma unroll
for(int32_t kw=0;kw<3;++kw) {
const int64_t start=nc*plane+kw*d.dilation-d.pad;
const int32_t left=start<0?-start:0,right=start+plane>total?start+plane-total:0,copied=plane-left-right;
LocalTensor<T> target;
if constexpr(sizeof(T)==2)target=a[slot*16000+kw*rawViewStride];
else target=(slot?b:a)[kw*d.packStride];
const int32_t pitch=sizeof(T)==2?rawViewStride:d.packStride;
DataCopyPad(target,xgm[start+left],DataCopyExtParams{1,uint32_t(copied*sizeof(T)),0,0,0},DataCopyPadExtParams<T>{true,uint8_t(left),uint8_t(pitch-left-copied),T(0)});
}
}
__aicore__ inline void Process() {
auto first=firstBuffer.template Get<T>();auto second=secondBuffer.template Get<float>();
auto acc=accBuffer.template Get<float>();auto temp=tempBuffer.template Get<float>();auto output=outBuffer.template Get<T>();
auto rw=rawWeightBuffer.template Get<T>();auto fw=weightBuffer.template Get<float>();auto bt=biasBuffer.template Get<float>();
if constexpr(sizeof(T)==4){fw=rw.template ReinterpretCast<float>();output=acc.template ReinterpretCast<T>();}
const int64_t plane=d.h*d.w;const int32_t alignment=32/sizeof(T),rawViewStride=(plane+alignment-1)/alignment*alignment;
const int32_t outCount=d.oh*d.ow,lanes=(outCount+alignment-1)/alignment*alignment;
int64_t previousChannel=-1;float bv=0;int32_t slot=0;
const int64_t perCore=(d.n*d.c+d.coreCount-1)/d.coreCount;
const int64_t begin=GetBlockIdx()*perCore,end=begin+perCore<d.n*d.c?begin+perCore:d.n*d.c;
for(int64_t task=begin;task<end;++task) {
const int64_t c=task/d.n,nc=(task%d.n)*d.c+c;const bool changed=c!=previousChannel;
const int32_t k=9,ka=(k+alignment-1)/alignment*alignment;
if(changed) {
DataCopyPad(rw,wgm[c*k],DataCopyExtParams{1,uint32_t(k*sizeof(T)),0,0,0},DataCopyPadExtParams<T>{true,0,uint8_t(ka-k),T(0)});
if(d.hasBias)DataCopyPad(bt,bgm[c],DataCopyExtParams{1,4,0,0,0},DataCopyPadExtParams<float>{true,0,7,0.0f});
}
if(task==begin)LoadViews(nc,slot,plane,rawViewStride);
Sync<HardEvent::MTE2_V>();
if(changed) {
if constexpr(sizeof(T)==2)Cast(fw,rw,RoundMode::CAST_NONE,ka);
Sync<HardEvent::V_S>();if(d.hasBias)bv=DwCoefficientRead(bt,0);previousChannel=c;
}
auto packed=second;
if constexpr(sizeof(T)==4)packed=(slot?second:first.template ReinterpretCast<float>());
#pragma unroll
for(int32_t kw=0;kw<3;++kw) {
if constexpr(sizeof(T)==2){Cast(packed[kw*d.packStride],first[slot*16000+kw*rawViewStride],RoundMode::CAST_NONE,rawViewStride);PipeBarrier<PIPE_V>();}
const uint64_t invalid=kw==0?LowMask(d.pad):kw==2?(LowMask(d.ow)&~LowMask(d.ow-d.pad)):0;
if(invalid) {
ZeroSpatialColumns(packed[kw*d.packStride],d.h,d.ow,invalid);
}
}
if(task+1<end){const int64_t next=task+1;Sync<HardEvent::V_MTE2>();LoadViews((next%d.n)*d.c+next/d.n,slot^1,plane,rawViewStride);}
Duplicate(acc,0.0f,lanes);PipeBarrier<PIPE_V>();Calculate<3,3>(acc,temp,packed,fw);
if(d.hasBias){Adds(acc,acc,bv,lanes);PipeBarrier<PIPE_V>();}
if constexpr(sizeof(T)==2)Cast(output,acc,RoundMode::CAST_RINT,lanes);
Sync<HardEvent::V_MTE3>();DataCopyPad(ygm[nc*outCount],output,DataCopyExtParams{1,uint32_t(outCount*sizeof(T)),0,0,0});
Sync<HardEvent::MTE3_V>();slot^=1;
}
}
private:
DwStaticBuffer<0,64000> firstBuffer;DwStaticBuffer<64000,64000> secondBuffer;
DwStaticBuffer<128000,16384> accBuffer;DwStaticBuffer<144384,16448> tempBuffer;
DwStaticBuffer<160832,16384> outBuffer;DwStaticBuffer<177216,960> rawWeightBuffer;
DwStaticBuffer<178176,960> weightBuffer;DwStaticBuffer<179136,32> biasBuffer;
GlobalTensor<uint32_t>patternGm;GlobalTensor<T>xgm,wgm,ygm;GlobalTensor<float>bgm;DwHeader d;
};
template<class T> class DepthwiseCompactHalfPadded {
public:
__aicore__ inline uint64_t LowMask(int32_t count) {return count>=64?~uint64_t(0):count<=0?0:(uint64_t(1)<<count)-1;}
__aicore__ inline void Init(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,const DwHeader* td,GM_ADDR tiling) {
patternGm.SetGlobalBuffer((__gm__ uint32_t*)(tiling+sizeof(DwHeader)));
d=*td;xgm.SetGlobalBuffer((__gm__ T*)x);wgm.SetGlobalBuffer((__gm__ T*)w);bgm.SetGlobalBuffer((__gm__ float*)b);ygm.SetGlobalBuffer((__gm__ T*)y);
}
template<int KH,int KW> __aicore__ inline void Calculate(LocalTensor<float> acc,LocalTensor<float> temp,LocalTensor<T> packed,LocalTensor<T> fw) {
#pragma unroll
for(int kh=0;kh<KH;++kh) {
const int32_t shift=kh*d.dilation-d.pad;
int32_t first=shift<0?(-shift+d.stride-1)/d.stride:0,last=(d.h-1-shift)/d.stride+1;
if(last>d.oh)last=d.oh;if(first>d.oh)first=d.oh;
const int32_t rows=last-first;if(rows<=0)continue;
const int32_t inputRow=first*d.stride+shift,destination=first*d.outputPitch,source=(inputRow/d.stride)*d.outputPitch;
const int32_t parity=inputRow%d.stride,lanes=rows*d.outputPitch;
SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(lanes));
#pragma unroll
for(int kw=0;kw<KW;++kw) {
auto values=packed[(parity*KW+kw)*d.packStride+source];const T weight=DwCoefficientRead(fw,kh*KW+kw);
if constexpr(sizeof(T)==2){Axpy<float,T,false>(acc[destination],values,weight,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();}
else {Axpy<float,float,false>(acc[destination],values,weight,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();}
}
}
ResetMask();SetMaskNorm();
}
__aicore__ inline void Process() {
auto raw=rawBuffer.template Get<T>();auto packed=packedBuffer.template Get<T>();
auto acc=accBuffer.template Get<float>();auto temp=tempBuffer.template Get<float>();auto output=outBuffer.template Get<T>();
auto rw=rawWeightBuffer.template Get<T>();auto fw=rw;
if constexpr(sizeof(T)==4)fw=rw.template ReinterpretCast<float>();
auto pattern=patternBuffer.template Get<uint32_t>();
DataCopy(pattern,patternGm,d.kw*d.stride*d.tileWidth);Sync<HardEvent::MTE2_V>();
if constexpr(sizeof(T)==4)output=acc.template ReinterpretCast<T>();
const int64_t plane=d.h*d.w;const int32_t alignment=32/sizeof(T);
const int32_t outCount=d.oh*d.ow,lanes=d.oh*d.outputPitch;
int64_t previousChannel=-1;float bv=0;
const int64_t total=d.n*d.c,block=GetBlockIdx(),quotient=total/d.coreCount,remainder=total%d.coreCount;
const int64_t begin=block*quotient+(block<remainder?block:remainder),end=begin+quotient+(block<remainder);
const int32_t kernelElements=d.kh*d.kw,firstChannel=begin/d.n,lastChannel=(end-1)/d.n+1,channels=lastChannel-firstChannel;
const bool cacheWeights=channels*kernelElements<=240 && channels<=32;
auto cacheBias=biasBuffer.template Get<float>();
if(cacheWeights) {
const int32_t count=channels*kernelElements,rounded=(count+alignment-1)/alignment*alignment;
DataCopyPad(rw,wgm[firstChannel*kernelElements],DataCopyExtParams{1,uint32_t(count*sizeof(T)),0,0,0},DataCopyPadExtParams<T>{true,0,uint8_t(rounded-count),T(0)});
if(d.hasBias)DataCopyPad(cacheBias,bgm[firstChannel],DataCopyExtParams{1,uint32_t(channels*4),0,0,0},DataCopyPadExtParams<float>{true,0,uint8_t((channels+7)/8*8-channels),0.0f});
Sync<HardEvent::MTE2_V>();
Sync<HardEvent::V_S>();
}
for(int64_t task=begin;task<end;++task) {
const int64_t c=task/d.n,nc=(task%d.n)*d.c+c;
if(c!=previousChannel) {
if(!cacheWeights) {
const int32_t count=kernelElements,rounded=(count+alignment-1)/alignment*alignment;
DataCopyPad(rw,wgm[c*kernelElements],DataCopyExtParams{1,uint32_t(count*sizeof(T)),0,0,0},DataCopyPadExtParams<T>{true,0,uint8_t(rounded-count),T(0)});
if(d.hasBias)DataCopyPad(cacheBias,bgm[c],DataCopyExtParams{1,4,0,0,0},DataCopyPadExtParams<float>{true,0,7,0.0f});
Sync<HardEvent::MTE2_V>();
Sync<HardEvent::V_S>();
}
if(d.hasBias)bv=DwCoefficientRead(cacheBias,cacheWeights?c-firstChannel:0);
previousChannel=c;
}
LocalTensor<T> input;
if constexpr(sizeof(T)==2)input=raw;
else input=temp.template ReinterpretCast<T>();
const int32_t inputCount=d.h*d.inputPitch,trailing=d.inputPitch-d.pad-d.w;
Duplicate(input,T(0),inputCount);Sync<HardEvent::V_MTE2>();
DataCopyPad(input,xgm[nc*plane],DataCopyExtParams{uint16_t(d.h),uint32_t(d.w*sizeof(T)),0,uint32_t(trailing/alignment),0},
DataCopyPadExtParams<T>{true,uint8_t(d.pad),uint8_t(trailing%alignment),T(0)});
Sync<HardEvent::MTE2_V>();
for(int32_t id=0;id<d.kw*d.stride;++id) {
uint64_t selected=0;
GatherMask(packed[id*d.packStride],input,pattern.template ReinterpretCast<uint16_t>()[id*d.tileWidth*2],true,uint32_t(inputCount),GatherMaskParams{1,1,8,0},selected);
PipeBarrier<PIPE_V>();
}
Duplicate(acc,0.0f,lanes);PipeBarrier<PIPE_V>();
if(d.kh==3 && d.kw==3)Calculate<3,3>(acc,temp,packed,fw[cacheWeights?(c-firstChannel)*kernelElements:0]);
else if(d.kh==5 && d.kw==5)Calculate<5,5>(acc,temp,packed,fw[cacheWeights?(c-firstChannel)*kernelElements:0]);
else if(d.kh==1 && d.kw==1)Calculate<1,1>(acc,temp,packed,fw[cacheWeights?(c-firstChannel)*kernelElements:0]);
if(d.hasBias){Adds(acc,acc,bv,lanes);PipeBarrier<PIPE_V>();}
if constexpr(sizeof(T)==2)Cast(output,acc,RoundMode::CAST_RINT,lanes);
Sync<HardEvent::V_MTE3>();
DataCopyPad(ygm[nc*outCount],output,DataCopyExtParams{uint16_t(d.oh),uint32_t(d.ow*sizeof(T)),0,0,0});
Sync<HardEvent::MTE3_V>();
}
}
private:
DwStaticBuffer<0,16384> rawBuffer;DwStaticBuffer<16384,64000> packedBuffer;
DwStaticBuffer<80384,32768> accBuffer;DwStaticBuffer<113152,32768> tempBuffer;
DwStaticBuffer<145920,32768> outBuffer;DwStaticBuffer<178688,960> rawWeightBuffer;
DwStaticBuffer<179648,960> weightBuffer;DwStaticBuffer<191104,128> biasBuffer;
DwStaticBuffer<180640,10240> patternBuffer;
GlobalTensor<uint32_t>patternGm;GlobalTensor<T>xgm,wgm,ygm;GlobalTensor<float>bgm;DwHeader d;
};
class DepthwiseFullHalfWindows {
public:
__aicore__ inline void Init(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,const DwHeader* td,GM_ADDR tiling){d.n=int32_t(td->n);d.c=int32_t(td->c);d.h=int32_t(td->h);d.w=int32_t(td->w);d.coreCount=int32_t(td->coreCount);d.hasBias=int32_t(td->hasBias);d.dilation=int32_t(td->dilation);d.pad=int32_t(td->pad);d.packStride=int32_t(td->packStride);d.tileWidth=int32_t(td->tileWidth);xgm.SetGlobalBuffer((__gm__ half*)x);wgm.SetGlobalBuffer((__gm__ half*)w);bgm.SetGlobalBuffer((__gm__ float*)b);ygm.SetGlobalBuffer((__gm__ half*)y);maskGm.SetGlobalBuffer((__gm__ uint32_t*)(tiling+sizeof(DwHeader)));}
template<bool ThreeRead=false> __aicore__ inline void LoadWindows(LocalTensor<half> raw,int64_t nc,int32_t plane,int32_t lanes,int32_t shared){
const int64_t total=int64_t(d.n)*d.c*plane;
if constexpr(ThreeRead){
if(nc>0 && nc+1<d.n*d.c){
const int64_t origin=nc*plane;
const int longSpan=plane+2*d.dilation+shared,sourceSpan=plane+2*d.dilation;
DataCopyPad(raw,xgm[origin-d.dilation*d.w-d.dilation],DataCopyExtParams{1,uint32_t(longSpan*2),0,0,0},DataCopyPadExtParams<half>{true,0,uint8_t((-longSpan)&15),half(0)});
DataCopyPad(raw[3*lanes+shared],xgm[origin-d.dilation],DataCopyExtParams{1,uint32_t(sourceSpan*2),0,0,0},DataCopyPadExtParams<half>{true,0,uint8_t((-sourceSpan)&15),half(0)});
DataCopyPad(raw[6*lanes+shared],xgm[origin+d.dilation*d.w],DataCopyExtParams{1,uint32_t(plane*2),0,0,0},DataCopyPadExtParams<half>{true,0,uint8_t((-plane)&15),half(0)});
DataCopyPad(raw[7*lanes+shared],xgm[origin+d.dilation*d.w+d.dilation],DataCopyExtParams{1,uint32_t(plane*2),0,0,0},DataCopyPadExtParams<half>{true,0,uint8_t((-plane)&15),half(0)});
return;
}
#pragma unroll
for(int id=0;id<9;++id){
if(id!=0 && id!=3 && id!=7 && id!=8)continue;
const int32_t span=plane+(id==0?2*d.dilation+shared:id==3?2*d.dilation:0);
const int32_t shift=(id/3*d.dilation-d.pad)*d.w+(id%3*d.dilation-d.pad),offset=(id>=7?id-1:id)*lanes+(id>=3?shared:0);
const int64_t start=nc*plane+shift;
const int32_t left=start<0?-start:0,right=start+span>total?start+span-total:0,copied=span-left-right;
const int32_t lead=left%16,tail=(copied+lead+15)/16*16-copied-lead;
if(copied>0)DataCopyPad(raw[offset+left/16*16],xgm[start+left],DataCopyExtParams{1,uint32_t(copied*2),0,0,0},
DataCopyPadExtParams<half>{true,uint8_t(lead),uint8_t(tail),half(0)});
}
return;
}
#pragma unroll
for(int32_t id=0;id<9;++id){
if(id==6 && shared)continue;
const int32_t shift=(id/3*d.dilation-d.pad)*d.w+(id%3*d.dilation-d.pad);const int64_t start=nc*plane+shift;
const int32_t span=plane+(id==2?shared:0),offset=id*lanes+(id>=3?shared:0);
const int32_t left=start<0?-start:0,right=start+span>total?start+span-total:0,copied=span-left-right;
if(copied>0)DataCopyPad(raw[offset+left/16*16],xgm[start+left],DataCopyExtParams{1,uint32_t(copied*2),0,0,0},DataCopyPadExtParams<half>{true,uint8_t(left%16),uint8_t((lanes+(id==2?shared:0)-left-copied)%16),half(0)});
}
}
template<bool USE_OWNER_PARAMS=false,bool ThreeRead=false> __aicore__ inline void Process(uint32_t ownerQuotient=0,uint32_t ownerRemainder=0){
auto rawStorage=rawBuffer.Get<half>(),weights=weightBuffer.Get<half>();auto masks=maskBuffer.Get<uint32_t>();
auto acc=accBuffer.Get<float>(),bias=biasBuffer.Get<float>();const int32_t plane=d.h*d.w,lanes=d.packStride,words=d.tileWidth;
const int32_t delta=2*d.dilation*(d.w-1),shared=ThreeRead?delta:((delta%16==0 && 9*lanes+delta<=38880)?delta:0);
const int32_t sourceSpan=plane+2*d.dilation,longSpan=sourceSpan+shared,dropWords=((longSpan+31)/32+7)/8*8;
auto dropMasks=outBuffer.Get<uint32_t>();
const int32_t slotSpan=ThreeRead?8*lanes+shared:38880;
DataCopy(masks,maskGm,9*words);
if constexpr(ThreeRead)DataCopy(dropMasks,maskGm[9*words],2*dropWords);
const int32_t batches=int32_t(d.n),channelsTotal=int32_t(d.c),coreCount=int32_t(d.coreCount);
const int32_t block=GetBlockIdx();int32_t quotient=int32_t(ownerQuotient),remainder=int32_t(ownerRemainder);
if constexpr(!USE_OWNER_PARAMS){const int32_t total=batches*channelsTotal;quotient=total/coreCount;remainder=total%coreCount;}
const int32_t begin=block*quotient+(block<remainder?block:remainder),end=begin+quotient+(block<remainder);
const int32_t firstChannel=begin/batches,lastChannel=(end-1)/batches+1,channels=lastChannel-firstChannel;const bool cacheWeights=channels*9<=240;
const int32_t weightCount=(cacheWeights?channels:1)*9,biasCount=cacheWeights?channels:1;
DataCopyPad(weights,wgm[firstChannel*9],DataCopyExtParams{1,uint32_t(weightCount*2),0,0,0},
DataCopyPadExtParams<half>{true,0,uint8_t((weightCount+15)/16*16-weightCount),half(0)});
if(d.hasBias)DataCopyPad(bias,bgm[firstChannel],DataCopyExtParams{1,uint32_t(biasCount*4),0,0,0},
DataCopyPadExtParams<float>{true,0,uint8_t((biasCount+7)/8*8-biasCount),0.0f});
SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
int32_t channel=begin/batches,batch=begin%batches;int64_t nc=int64_t(batch)*channelsTotal+channel;
LoadWindows<ThreeRead>(rawStorage,nc,plane,lanes,shared);
Duplicate(acc,0.0f,8);PipeBarrier<PIPE_V>();SetCmpMask(acc);PipeBarrier<PIPE_V>();
int64_t previous=-1;int32_t slot=0;float bv=0.0f;
half a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,a8=0;
for(int32_t task=begin;task<end;++task){
if(previous>=0 && channel!=previous && !cacheWeights){
Sync<HardEvent::V_MTE2>();
DataCopyPad(weights,wgm[channel*9],DataCopyExtParams{1,18,0,0,0},DataCopyPadExtParams<half>{true,0,7,half(0)});
if(d.hasBias)DataCopyPad(bias,bgm[channel],DataCopyExtParams{1,4,0,0,0},DataCopyPadExtParams<float>{true,0,7,0.0f});
SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
}
auto raw=rawStorage[slot*slotSpan];SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
int32_t nextBatch=batch+1,nextChannel=channel;if(nextBatch==batches){nextBatch=0;++nextChannel;}
const int64_t nextNc=int64_t(nextBatch)*channelsTotal+nextChannel;
if(task+1<end){
if constexpr(!ThreeRead){if(task>begin){if(slot)WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);else WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);}}
if constexpr(ThreeRead){if(task>begin){if(slot)WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);else WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);}}
else Sync<HardEvent::V_MTE2>();
LoadWindows<ThreeRead>(rawStorage[(slot^1)*slotSpan],nextNc,plane,lanes,shared);
}
if(task==begin || (!cacheWeights && channel!=previous))WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
if(channel!=previous){
auto fw=weights[cacheWeights?(channel-firstChannel)*9:0];
a0=DwCoefficientRead(fw,0);a1=DwCoefficientRead(fw,1);a2=DwCoefficientRead(fw,2);
a3=DwCoefficientRead(fw,3);a4=DwCoefficientRead(fw,4);a5=DwCoefficientRead(fw,5);
a6=DwCoefficientRead(fw,6);a7=DwCoefficientRead(fw,7);a8=DwCoefficientRead(fw,8);
if(d.hasBias)bv=DwCoefficientRead(bias,cacheWeights?channel-firstChannel:0);
previous=channel;
}
WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
if constexpr(ThreeRead){
if(nc==0 || nc+1==d.n*d.c){
#pragma unroll
for(int part=0;part<2;++part){
const int root=part?3:0,span=part?sourceSpan:longSpan,offset=root*lanes+(part?shared:0);
const int32_t shift=(part*d.dilation-d.pad)*d.w-d.pad;
const int64_t start=nc*plane+shift,total=int64_t(d.n)*d.c*plane;
const int32_t left=start<0?-start:0,right=start+span>total?start+span-total:0;
if(left/16>0)Duplicate(raw[offset],half(0),left/16*16);
const int32_t suffix=(span-right+15)/16*16;
if(suffix<(span+15)/16*16)Duplicate(raw[offset+suffix],half(0),(span+15)/16*16-suffix);
}
}
auto values=(__ubuf__ uint16_t*)raw.GetPhyAddr();auto patterns=(__ubuf__ uint16_t*)dropMasks.GetPhyAddr();
PipeBarrier<PIPE_V>();SetMaskCount();SetVectorMask<half,MaskMode::COUNTER>(0,uint64_t(longSpan));
vreducev2(values+2*lanes,values,patterns+2*dropWords,uint8_t(1),uint8_t(1),uint8_t(0),uint16_t(8),uint16_t(0));
PipeBarrier<PIPE_V>();SetVectorMask<half,MaskMode::COUNTER>(0,uint64_t(sourceSpan));
vreducev2(values+lanes,values,patterns,uint8_t(1),uint8_t(1),uint8_t(0),uint16_t(8),uint16_t(0));
vreducev2(values+4*lanes+shared,values+3*lanes+shared,patterns,uint8_t(1),uint8_t(1),uint8_t(0),uint16_t(8),uint16_t(0));
vreducev2(values+5*lanes+shared,values+3*lanes+shared,patterns+2*dropWords,uint8_t(1),uint8_t(1),uint8_t(0),uint16_t(8),uint16_t(0));
PipeBarrier<PIPE_V>();ResetMask();SetMaskNorm();
}
const int32_t edge=d.dilation*d.w,bottom=plane-edge,aligned=bottom/16*16,lead=bottom-aligned,upper=lead+edge;
Duplicate(raw[lanes],half(0),edge);PipeBarrier<PIPE_V>();
SetMaskNorm();SetVectorMask<half>(SmallHalfLowMask(upper-64),SmallHalfLowMask(upper)&~SmallHalfLowMask(lead));
Duplicate<half,false>(raw[(ThreeRead?6:7)*lanes+shared+aligned],half(0),uint64_t(128),1,1,8);PipeBarrier<PIPE_V>();
if(upper>128){SetVectorMask<half>(0,SmallHalfLowMask(upper-128));Duplicate<half,false>(raw[(ThreeRead?6:7)*lanes+shared+aligned+128],half(0),uint64_t(128),1,1,8);PipeBarrier<PIPE_V>();}
ResetMask();SetMaskNorm();
SetMaskCount();SetVectorMask<half,MaskMode::COUNTER>(0,uint64_t(lanes));
if constexpr(!ThreeRead)if(shared){Select<half,uint32_t>(raw[6*lanes+shared],masks[6*words],raw[2*lanes+shared],1,BinaryRepeatParams{1,1,1,8,8,8});PipeBarrier<PIPE_V>();}
#pragma unroll
for(int32_t id=0;id<9;++id){if(id!=1 && id!=4 && id!=7 && (id!=6 || !shared)){if constexpr(ThreeRead){if(id==2)continue;}const int32_t offset=(ThreeRead && id>=7?id-1:id)*lanes+(id>=3?shared:0);Select<half,uint32_t>(raw[offset],masks[id*words],raw[offset],1,BinaryRepeatParams{1,1,1,8,8,8});}}
PipeBarrier<PIPE_V>();
Cast<float,half,false>(acc,raw[0*lanes],RoundMode::CAST_NONE,uint64_t(64),uint8_t(1),UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
Muls<float,false>(acc,acc,float(a0),uint64_t(64),uint8_t(1),UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
if constexpr(ThreeRead){Select<half,uint32_t>(raw,masks[2*words],raw[2*lanes],1,BinaryRepeatParams{1,1,1,8,8,8});PipeBarrier<PIPE_V>();}
Axpy<float,half,false>(acc,raw[1*lanes],a1,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
Axpy<float,half,false>(acc,raw[ThreeRead?0:2*lanes],a2,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
Axpy<float,half,false>(acc,raw[3*lanes+shared],a3,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
Axpy<float,half,false>(acc,raw[4*lanes+shared],a4,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
Axpy<float,half,false>(acc,raw[5*lanes+shared],a5,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
if constexpr(ThreeRead){Select<half,uint32_t>(raw,masks[6*words],raw[2*lanes+shared],1,BinaryRepeatParams{1,1,1,8,8,8});PipeBarrier<PIPE_V>();}
Axpy<float,half,false>(acc,raw[ThreeRead?0:6*lanes+shared],a6,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
Axpy<float,half,false>(acc,raw[(ThreeRead?6:7)*lanes+shared],a7,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
Axpy<float,half,false>(acc,raw[(ThreeRead?7:8)*lanes+shared],a8,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
if constexpr(ThreeRead){if(slot)SetFlag<HardEvent::V_MTE2>(EVENT_ID2);else SetFlag<HardEvent::V_MTE2>(EVENT_ID1);}
if(d.hasBias){Adds<float,false>(acc,acc,bv,lanes);PipeBarrier<PIPE_V>();}
if constexpr(ThreeRead){
if(task-begin>=2){if(slot)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);}
auto output=rawStorage[2*slotSpan+slot*lanes];
Cast<half,float,false>(output,acc,RoundMode::CAST_RINT,uint64_t(64),uint8_t(1),UnaryRepeatParams{1,1,4,8});ResetMask();SetMaskNorm();
Sync<HardEvent::V_MTE3>();if(plane%16==0)DataCopy(ygm[nc*plane],output,plane);else DataCopyPad(ygm[nc*plane],output,DataCopyExtParams{1,uint32_t(plane*2),0,0,0});
if(slot)SetFlag<HardEvent::MTE3_V>(EVENT_ID2);else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
}else{
Cast<half,float,false>(raw,acc,RoundMode::CAST_RINT,uint64_t(64),uint8_t(1),UnaryRepeatParams{1,1,4,8});ResetMask();SetMaskNorm();
Sync<HardEvent::V_MTE3>();if(plane%16==0)DataCopy(ygm[nc*plane],raw,plane);else DataCopyPad(ygm[nc*plane],raw,DataCopyExtParams{1,uint32_t(plane*2),0,0,0});
if(slot)SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);else SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
}
slot^=1;batch=nextBatch;channel=nextChannel;nc=nextNc;
}
if constexpr(ThreeRead){WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);}
else{WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);}
}
private:
DwStaticBuffer<0,155520>rawBuffer;DwStaticBuffer<155520,17280>accBuffer;DwStaticBuffer<172800,8640>outBuffer;
DwStaticBuffer<181440,4896>maskBuffer;DwStaticBuffer<186336,960>weightBuffer;DwStaticBuffer<187296,128>biasBuffer;
struct WindowConfig {int32_t n,c,h,w,coreCount,hasBias,dilation,pad,packStride,tileWidth;};
GlobalTensor<half>xgm,wgm,ygm;GlobalTensor<float>bgm;GlobalTensor<uint32_t>maskGm;WindowConfig d;
};
}
#endif
