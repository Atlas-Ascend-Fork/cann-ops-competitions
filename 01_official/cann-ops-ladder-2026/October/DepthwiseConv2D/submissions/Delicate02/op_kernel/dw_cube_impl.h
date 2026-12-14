#ifndef DW_CUBE_TAIL_H
#define DW_CUBE_TAIL_H
namespace DwCubeTail {
using namespace AscendC;
constexpr IsResetLoad3dConfig DW_KEEP_LOAD3D_CONFIG{false,false};
constexpr int TILE_M=1024;
constexpr int WORKSPACE_BYTES=327680;
constexpr int WEIGHT_OFFSET=139264;
constexpr int OUTPUT_OFFSET=147456;
constexpr int OUTPUT_SLOT_BYTES=TILE_M*16*4;
__aicore__ inline uint16_t OutputReadyFlag(int tile) {
return static_cast<uint16_t>(tile < 4 ? 8 + tile : 5);
}
template<HardEvent E> __aicore__ inline void Fence(){SetFlag<E>(EVENT_ID0);WaitFlag<E>(EVENT_ID0);}
__aicore__ inline void ProgramTranspose(uint64_t dstBase,int dstStep,uint64_t srcBase,int srcStep){
uint64_t dstList[16],srcList[16];
#pragma unroll
for(int j=0;j<16;++j){dstList[j]=dstBase+uint64_t(j)*dstStep;srcList[j]=srcBase+uint64_t(j)*srcStep;}
AscendC::SetVaReg(dstList,srcList);
}
__aicore__ inline void ProgramTransposeSource(uint64_t base,int step){
uint64_t list[16];
#pragma unroll
for(int j=0;j<16;++j)list[j]=base+uint64_t(j)*step;
set_va_reg_sb(VA2,list);
set_va_reg_sb(VA3,list+8);
}
template<bool Alternate = false>
__aicore__ inline void ProgramTransposeDestination(uint64_t base, int step) {
uint64_t addresses[16];
#pragma unroll
for (int lane = 0; lane < 16; ++lane) {
addresses[lane] = base + uint64_t(lane) * step;
}
if constexpr (Alternate) {
set_va_reg_sb(VA4, addresses);
set_va_reg_sb(VA5, addresses + 8);
} else {
set_va_reg_sb(VA0, addresses);
set_va_reg_sb(VA1, addresses + 8);
}
}
constexpr int INPUT_TILE_M=2048;
constexpr int INPUT_SLOT_HALF=17408;
template<int InputTile=INPUT_TILE_M>
__aicore__ inline int InputExtent(int plane,int start){
const int remaining=plane-start,rounded=(remaining+31)/32*32;
return remaining>=InputTile?InputTile:(rounded<256?256:rounded);
}
template<bool NormalizeInputPitch=false>
__aicore__ inline void CopyInputSegment(LocalTensor<half> raw,GlobalTensor<half> xgm,
int64_t nc,int plane,int start,int sub,int halfCount){
const int rawPitch=NormalizeInputPitch?((halfCount+63)/64*64+16):(halfCount+16);
const int remaining=plane-start-sub*halfCount;
const int copied=remaining<0?0:(remaining<halfCount?remaining:halfCount);
if(copied<halfCount){
Duplicate(raw,half(0),rawPitch*16);
Fence<HardEvent::V_MTE2>();
}
if(copied>0){
const int rounded=(copied+15)/16*16;
DataCopyPad(raw,xgm[nc*plane+start+sub*halfCount],
DataCopyExtParams{16,uint32_t(copied*2),uint32_t((plane-copied)*2),uint32_t((rawPitch-rounded)/16),0},
DataCopyPadExtParams<half>{true,0,uint8_t(rounded-copied),half(0)});
}
}
template<int TileM,bool UniqueOutput=false,bool TrimOutputTail=false,bool FineOutputTail=false>
__aicore__ inline void WholeTileOutput(GlobalTensor<half> ygm,GlobalTensor<float> outputGm,
LocalTensor<float> oldBias,int64_t nc,int plane,int sub){
constexpr int FloatBase=75264,HalfBase=141312,BiasBase=180480;
constexpr int ChannelPitch=TileM+16,RawSlotHalf=16*ChannelPitch;
LocalTensor<float> values(TPosition::VECCALC,FloatBase,TileM*16),bias(TPosition::VECCALC,BiasBase,64);
LocalTensor<half> valuesHalf(TPosition::VECCALC,HalfBase,TileM*16),raw(TPosition::VECCALC,0,34816);
DataCopy(bias,oldBias,64);Fence<HardEvent::V_MTE2>();
ProgramTransposeSource(uint64_t(valuesHalf.GetPhyAddr()),32);
bool pending0=false,pending1=false;
for(int start=0,tile=0;start<plane;start+=TileM,++tile){
const int gmSlot=tile&1;
CrossCoreWaitFlag<2,PIPE_MTE2>(uint16_t(UniqueOutput?OutputReadyFlag(tile):8+gmSlot));
if(sub==gmSlot){
const int tailM=(plane-start+(FineOutputTail?15:31))/(FineOutputTail?16:32)*(FineOutputTail?16:32);
const int m=plane-start>=TileM?TileM:(TrimOutputTail?tailM:(tailM<256?256:tailM)),rawSlot=(tile/2)&1;
Fence<HardEvent::V_MTE2>();
DataCopy(values,outputGm[(UniqueOutput?tile:gmSlot)*(TileM*16)],m*16);
if constexpr(!UniqueOutput)CrossCoreSetFlag<2,PIPE_MTE2>(uint16_t(6+gmSlot));
Fence<HardEvent::MTE2_V>();
SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(m*16));
Add<float,false>(values,values,bias,uint64_t(64),uint8_t(1),BinaryRepeatParams{1,1,1,8,8,0});
PipeBarrier<PIPE_V>();
Cast<half,float,false>(valuesHalf,values,RoundMode::CAST_RINT,uint64_t(64),uint8_t(1),UnaryRepeatParams{1,1,4,8});
PipeBarrier<PIPE_V>();ResetMask();SetMaskNorm();
if(rawSlot==0 && pending0){WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);pending0=false;}
if(rawSlot==1 && pending1){WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);pending1=false;}
auto outputRaw=raw[rawSlot*RawSlotHalf];
ProgramTransposeDestination(uint64_t(outputRaw.GetPhyAddr()),ChannelPitch*2);
scatter_vnchwconv_b16(VA0,VA2,uint8_t(m/16),1,16);
Fence<HardEvent::V_MTE3>();
const int copied=plane-start<TileM?plane-start:TileM,rounded=(copied+15)/16*16;
DataCopyPad(ygm[nc*plane+start],outputRaw,
DataCopyExtParams{16,uint32_t(copied*2),uint32_t((ChannelPitch-rounded)/16),uint32_t((plane-copied)*2),0});
if(rawSlot==0){SetFlag<HardEvent::MTE3_V>(EVENT_ID1);pending0=true;}
else{SetFlag<HardEvent::MTE3_V>(EVENT_ID2);pending1=true;}
}else{
if constexpr(!UniqueOutput)CrossCoreSetFlag<2,PIPE_MTE2>(uint16_t(6+gmSlot));
}
}
if(pending0)WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
if(pending1)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
Fence<HardEvent::V_MTE2>();
}
template<int InputTile,bool ProgressiveInput,int FirstInputTile=512>
__aicore__ inline int ProgressiveExtent(int plane,int start){
if constexpr(ProgressiveInput)if(start==0)return InputExtent<FirstInputTile>(plane,start);
return InputExtent<InputTile>(plane,start);
}
template<int FixedPlane=0,int TileM=512,bool WholeTiles=false,bool UniqueOutput=false,int InputTile=INPUT_TILE_M,bool TrimOutputTail=false,bool CompactWeights=false,bool ProgressiveInput=false,int FirstInputTile=512,bool NormalizeInputPitch=false,bool FineOutputTail=false>
__aicore__ inline void VectorSide(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,GM_ADDR workspace,uint64_t attrs){
constexpr int LocalWorkspaceBytes=UniqueOutput?491520:(TileM==1024?327680:262144),LocalOutputBytes=TileM*16*4;
const int n=attrs&65535,c=(attrs>>16)&65535,h=(attrs>>32)&255,width=(attrs>>40)&255,cores=(attrs>>48)&255,hasBias=(attrs>>56)&1;
const int group=GetBlockIdx()/2,sub=GetSubBlockIdx(),plane=FixedPlane?FixedPlane:h*width,halfPlane=(plane+31)/32*16,channelGroups=c/16;
GlobalTensor<half>xgm,wgm,ygm,packedGm,weightGm;
GlobalTensor<float>bgm,outputGm;
xgm.SetGlobalBuffer((__gm__ half*)x);wgm.SetGlobalBuffer((__gm__ half*)w);ygm.SetGlobalBuffer((__gm__ half*)y);bgm.SetGlobalBuffer((__gm__ float*)b);
const int64_t base=int64_t(group)*LocalWorkspaceBytes;
packedGm.SetGlobalBuffer((__gm__ half*)(workspace+base));
weightGm.SetGlobalBuffer((__gm__ half*)(workspace+base+WEIGHT_OFFSET));
outputGm.SetGlobalBuffer((__gm__ float*)(workspace+base+OUTPUT_OFFSET));
LocalTensor<half>raw(TPosition::VECCALC,0,34816),packed(TPosition::VECCALC,69632,34816);
LocalTensor<float>output(TPosition::VECCALC,69632,TileM*8),biasRaw(TPosition::VECCALC,139264,16),biasPattern(TPosition::VECCALC,139520,64);
LocalTensor<half>outputHalf(TPosition::VECCALC,102400,TileM*8),rawWeight(TPosition::VECCALC,139776,160),bmatrix(TPosition::VECCALC,140288,2304);
LocalTensor<uint32_t>weightIndex(TPosition::VECCALC,69632,2304);GlobalTensor<uint32_t>indexGm;
indexGm.SetGlobalBuffer((__gm__ uint32_t*)(tiling+sizeof(DwHeader)));
{
const int task=group;
const int channelGroup=task/n,batch=task-channelGroup*n,channel=channelGroup*16;
const int64_t nc=int64_t(batch)*c+channel;
if(hasBias)DataCopy(biasRaw,bgm[channel],16);
if(sub==0){
Duplicate(rawWeight[144],half(0),16);Fence<HardEvent::V_MTE2>();
DataCopy(rawWeight,wgm[channel*9],144);
if constexpr(CompactWeights)DataCopy(weightIndex,indexGm[2304],216);
else DataCopy(weightIndex,indexGm,2304);
}
SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
CopyInputSegment<NormalizeInputPitch>(raw,xgm,nc,plane,0,sub,ProgressiveExtent<InputTile,ProgressiveInput,FirstInputTile>(plane,0)/2);
WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
if(hasBias){
#pragma unroll
for(int j=0;j<4;++j)DataCopy(biasPattern[j*16],biasRaw,16);
}else Duplicate(biasPattern,0.0f,64);
if(sub==0){
if constexpr(CompactWeights){
LocalTensor<half> compact(TPosition::VECCALC,70496,144);
LocalTensor<uint8_t> diagonalMask(TPosition::VECCALC,70208,288);
Gather(compact,rawWeight,weightIndex,uint32_t(0),uint32_t(144));
PipeBarrier<PIPE_V>();
Brcb(bmatrix,compact,uint8_t(18),BrcbRepeatParams{1,8});
PipeBarrier<PIPE_V>();
Select(bmatrix,diagonalMask,bmatrix,half(0),SELMODE::VSEL_TENSOR_SCALAR_MODE,uint32_t(2304));
}else Gather(bmatrix,rawWeight,weightIndex,uint32_t(0),uint32_t(2304));
Fence<HardEvent::V_MTE3>();DataCopy(weightGm,bmatrix,2304);
}
int inputTiles=0;
for(int inputStart=0;inputStart<plane;inputStart+=(ProgressiveInput&&inputStart==0?FirstInputTile:InputTile),++inputTiles){
const int inputSlot=inputTiles&1,halfCount=ProgressiveExtent<InputTile,ProgressiveInput,FirstInputTile>(plane,inputStart)/2;
SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
if(inputStart+(ProgressiveInput&&inputStart==0?FirstInputTile:InputTile)<plane){
if(inputTiles>0){
if(inputSlot)WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
else WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
}
const int nextStart=inputStart+(ProgressiveInput&&inputStart==0?FirstInputTile:InputTile);
CopyInputSegment<NormalizeInputPitch>(raw[(inputSlot^1)*INPUT_SLOT_HALF],xgm,nc,plane,nextStart,sub,ProgressiveExtent<InputTile,ProgressiveInput,FirstInputTile>(plane,nextStart)/2);
}
WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
if(inputTiles>=2){
if(inputSlot)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
}
auto rawInput=raw[inputSlot*INPUT_SLOT_HALF],packedInput=packed[inputSlot*INPUT_SLOT_HALF];
ProgramTranspose(uint64_t(packedInput.GetPhyAddr()),32,uint64_t(rawInput.GetPhyAddr()),(NormalizeInputPitch?((halfCount+63)/64*64+16):(halfCount+16))*2);
scatter_vnchwconv_b16(VA0,VA2,uint8_t(halfCount/16),16,1);
if(inputSlot)SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
else SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
Fence<HardEvent::V_MTE3>();
DataCopy(packedGm[(inputStart+sub*halfCount)*16],packedInput,halfCount*16);
if constexpr(InputTile<1440||(ProgressiveInput&&FirstInputTile+2*InputTile<4320)){
static_assert(UniqueOutput,"The fourth input flag requires the ACK-free output protocol");
CrossCoreSetFlag<2,PIPE_MTE3>(uint16_t(inputTiles<3?12+inputTiles:6));
}else CrossCoreSetFlag<2,PIPE_MTE3>(uint16_t(12+inputTiles));
if(inputSlot)SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
}
WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
if(inputTiles>1)WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
if(inputTiles>1)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
if constexpr(WholeTiles){
WholeTileOutput<TileM,UniqueOutput,TrimOutputTail,FineOutputTail>(ygm,outputGm,biasPattern,nc,plane,sub);
}else{
ProgramTransposeSource(uint64_t(outputHalf.GetPhyAddr()),32);
bool outputPending0=false,outputPending1=false;
for(int start=0,tile=0;start<plane;start+=TileM,++tile){
const int tailM=(plane-start+31)/32*32;
const int m=plane-start>=TileM?TileM:(tailM<256?256:tailM),chunk=m/2,slot=tile&1;
CrossCoreWaitFlag<2,PIPE_MTE2>(uint16_t(8+slot));
Fence<HardEvent::V_MTE2>();
DataCopy(output,outputGm[slot*(LocalOutputBytes/4)+sub*chunk*16],chunk*16);
CrossCoreSetFlag<2,PIPE_MTE2>(uint16_t(6+slot));
Fence<HardEvent::MTE2_V>();
Add(output,output,biasPattern,uint64_t(64),uint8_t(chunk/4),BinaryRepeatParams{1,1,1,8,8,0});
PipeBarrier<PIPE_V>();Cast(outputHalf,output,RoundMode::CAST_RINT,chunk*16);PipeBarrier<PIPE_V>();
auto outputRaw=raw[slot*((TileM+32)*8)];
if(slot==0 && outputPending0){WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);outputPending0=false;}
if(slot==1 && outputPending1){WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);outputPending1=false;}
ProgramTransposeDestination(uint64_t(outputRaw.GetPhyAddr()),TileM+32);
scatter_vnchwconv_b16(VA0,VA2,uint8_t(chunk/16),1,16);
Fence<HardEvent::V_MTE3>();
const int remaining=plane-start-sub*chunk,copiedOutput=remaining<0?0:(remaining<chunk?remaining:chunk);
if(copiedOutput>0){
const int roundedOutput=(copiedOutput+15)/16*16;
DataCopyPad(ygm[nc*plane+start+sub*chunk],outputRaw,DataCopyExtParams{16,uint32_t(copiedOutput*2),uint32_t((TileM/2+16-roundedOutput)/16),uint32_t((plane-copiedOutput)*2),0});
if(slot==0){SetFlag<HardEvent::MTE3_V>(EVENT_ID1);outputPending0=true;}
else{SetFlag<HardEvent::MTE3_V>(EVENT_ID2);outputPending1=true;}
}
}
if(outputPending0)WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
if(outputPending1)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
Fence<HardEvent::V_MTE2>();
}
}
}
template<int TileM,bool UniqueOutput=false,bool TrimOutputTail=false,bool FineOutputTail=false,bool FiveTiles=false>
__aicore__ inline void StagedTileOutput(GlobalTensor<half> ygm,GlobalTensor<float> outputGm,
LocalTensor<float> oldBias,int64_t nc,int plane,int sub){
constexpr int FloatBase=75264,HalfBase=141312,BiasBase=180480;
constexpr int ChannelPitch=(TileM+31)/32*32+16,RawSlotHalf=16*ChannelPitch;
LocalTensor<float> values(TPosition::VECCALC,FloatBase,TileM*16),bias(TPosition::VECCALC,BiasBase,64);
LocalTensor<half> valuesHalf(TPosition::VECCALC,HalfBase,TileM*16),raw(TPosition::VECCALC,0,34816);
DataCopy(bias,oldBias,64);Fence<HardEvent::V_MTE2>();
ProgramTransposeSource(uint64_t(valuesHalf.GetPhyAddr()), 32);
ProgramTransposeDestination(uint64_t(raw.GetPhyAddr()), ChannelPitch * 2);
if (plane > (2 + sub) * TileM) {
ProgramTransposeDestination<true>(uint64_t(raw[RawSlotHalf].GetPhyAddr()), ChannelPitch * 2);
}
bool pending0=false,pending1=false;
#pragma unroll
for(int tile=0;tile<5;++tile){
const int start=tile*TileM;
if (!FiveTiles && start >= plane) break;
const int gmSlot=tile&1;
CrossCoreWaitFlag<2,PIPE_MTE2>(uint16_t(UniqueOutput?OutputReadyFlag(tile):8+gmSlot));
if(sub==gmSlot){
const int tailM=(plane-start+(FineOutputTail?15:31))/(FineOutputTail?16:32)*(FineOutputTail?16:32);
const bool fullTile = FiveTiles ? tile < 4 : plane - start >= TileM;
const int m=fullTile?TileM:(TrimOutputTail?tailM:(tailM<256?256:tailM)),rawSlot=(tile/2)&1;
Fence<HardEvent::V_MTE2>();
DataCopy(values,outputGm[(UniqueOutput?tile:gmSlot)*(TileM*16)],m*16);
if constexpr(!UniqueOutput)CrossCoreSetFlag<2,PIPE_MTE2>(uint16_t(6+gmSlot));
Fence<HardEvent::MTE2_V>();
SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(m*16));
Add<float,false>(values,values,bias,uint64_t(64),uint8_t(1),BinaryRepeatParams{1,1,1,8,8,0});
PipeBarrier<PIPE_V>();
Cast<half,float,false>(valuesHalf,values,RoundMode::CAST_RINT,uint64_t(64),uint8_t(1),UnaryRepeatParams{1,1,4,8});
PipeBarrier<PIPE_V>();ResetMask();SetMaskNorm();
if(rawSlot==0 && pending0){WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);pending0=false;}
if(rawSlot==1 && pending1){WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);pending1=false;}
auto outputRaw=raw[rawSlot*RawSlotHalf];
if (rawSlot == 0) {
scatter_vnchwconv_b16(VA0, VA2, uint8_t(m / 16), 1, 16);
} else {
scatter_vnchwconv_b16(VA4, VA2, uint8_t(m / 16), 1, 16);
}
Fence<HardEvent::V_MTE3>();
const int copied=plane-start<TileM?plane-start:TileM,rounded=(copied+15)/16*16;
DataCopyPad(ygm[nc*plane+start],outputRaw,
DataCopyExtParams{16,uint32_t(copied*2),uint32_t((ChannelPitch-rounded)/16),uint32_t((plane-copied)*2),0});
if(rawSlot==0){SetFlag<HardEvent::MTE3_V>(EVENT_ID1);pending0=true;}
else{SetFlag<HardEvent::MTE3_V>(EVENT_ID2);pending1=true;}
}else{
if constexpr(!UniqueOutput)CrossCoreSetFlag<2,PIPE_MTE2>(uint16_t(6+gmSlot));
}
}
if(pending0)WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
if(pending1)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
Fence<HardEvent::V_MTE2>();
}
template<int FixedPlane=0,int TileM=512,bool WholeTiles=false,bool UniqueOutput=false,int InputTile=INPUT_TILE_M,bool TrimOutputTail=false,bool CompactWeights=false,bool ProgressiveInput=false,int FirstInputTile=512,bool NormalizeInputPitch=false,bool FineOutputTail=false,bool FiveTiles=false>
__aicore__ inline void VectorStagedSide(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,GM_ADDR workspace,uint64_t attrs){
constexpr int LocalWorkspaceBytes=UniqueOutput?491520:(TileM==1024?327680:262144),LocalOutputBytes=TileM*16*4;
const int n=attrs&65535,c=(attrs>>16)&65535,h=(attrs>>32)&255,width=(attrs>>40)&255,cores=(attrs>>48)&255,hasBias=(attrs>>56)&1;
const int group=GetBlockIdx()/2,sub=GetSubBlockIdx(),plane=FixedPlane?FixedPlane:h*width,halfPlane=(plane+31)/32*16,channelGroups=c/16;
GlobalTensor<half>xgm,wgm,ygm,packedGm,weightGm;
GlobalTensor<float>bgm,outputGm;
xgm.SetGlobalBuffer((__gm__ half*)x);wgm.SetGlobalBuffer((__gm__ half*)w);ygm.SetGlobalBuffer((__gm__ half*)y);bgm.SetGlobalBuffer((__gm__ float*)b);
const int64_t base=int64_t(group)*LocalWorkspaceBytes;
packedGm.SetGlobalBuffer((__gm__ half*)(workspace+base));
weightGm.SetGlobalBuffer((__gm__ half*)(workspace+base+WEIGHT_OFFSET));
outputGm.SetGlobalBuffer((__gm__ float*)(workspace+base+OUTPUT_OFFSET));
LocalTensor<half>raw(TPosition::VECCALC,0,34816),packed(TPosition::VECCALC,69632,34816);
LocalTensor<float>output(TPosition::VECCALC,69632,TileM*8),biasRaw(TPosition::VECCALC,139264,16),biasPattern(TPosition::VECCALC,139520,64);
LocalTensor<half>outputHalf(TPosition::VECCALC,102400,TileM*8),rawWeight(TPosition::VECCALC,139776,160),bmatrix(TPosition::VECCALC,140288,2304);
LocalTensor<uint32_t>weightIndex(TPosition::VECCALC,69632,2304);GlobalTensor<uint32_t>indexGm;
indexGm.SetGlobalBuffer((__gm__ uint32_t*)(tiling+sizeof(DwHeader)));
{
const int task=group;
const int channelGroup=task/n,batch=task-channelGroup*n,channel=channelGroup*16;
const int64_t nc=int64_t(batch)*c+channel;
if(hasBias)DataCopy(biasRaw,bgm[channel],16);
if(sub==0){
if constexpr (!CompactWeights) {
Duplicate(rawWeight[144], half(0), 16);
Fence<HardEvent::V_MTE2>();
}
DataCopy(rawWeight,wgm[channel*9],144);
if constexpr(CompactWeights)DataCopy(weightIndex,indexGm[2304],216);
else DataCopy(weightIndex,indexGm,2304);
}
SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
static_assert(InputTile==1536 && !ProgressiveInput && !FixedPlane);
CopyInputSegment<NormalizeInputPitch>(raw,xgm,nc,plane,0,sub,InputTile/2);
WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
if(sub==0){
if constexpr(CompactWeights){
LocalTensor<half> compact(TPosition::VECCALC,70496,144);
LocalTensor<uint8_t> diagonalMask(TPosition::VECCALC,70208,288);
Gather(compact,rawWeight,weightIndex,uint32_t(0),uint32_t(144));
PipeBarrier<PIPE_V>();
Brcb(bmatrix,compact,uint8_t(18),BrcbRepeatParams{1,8});
PipeBarrier<PIPE_V>();
Select(bmatrix,diagonalMask,bmatrix,half(0),SELMODE::VSEL_TENSOR_SCALAR_MODE,uint32_t(2304));
}else Gather(bmatrix,rawWeight,weightIndex,uint32_t(0),uint32_t(2304));
Fence<HardEvent::V_MTE3>();DataCopy(weightGm,bmatrix,2304);
}
int inputTiles=0;
#pragma unroll
for(int inputIndex=0;inputIndex<3;++inputIndex){
const int inputStart=inputIndex*InputTile;
if (!FiveTiles && inputStart >= plane) break;
inputTiles=inputIndex;
const int inputSlot=inputTiles&1,halfCount=FiveTiles && inputIndex < 2 ? InputTile / 2 : ProgressiveExtent<InputTile,ProgressiveInput,FirstInputTile>(plane,inputStart)/2;
SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
if (FiveTiles ? inputIndex < 2 : inputStart + InputTile < plane) {
if(inputTiles>0){
if(inputSlot)WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
else WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
}
const int nextStart=inputStart+(ProgressiveInput&&inputStart==0?FirstInputTile:InputTile);
CopyInputSegment<NormalizeInputPitch>(raw[(inputSlot^1)*INPUT_SLOT_HALF],xgm,nc,plane,nextStart,sub,ProgressiveExtent<InputTile,ProgressiveInput,FirstInputTile>(plane,nextStart)/2);
}
WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
if(inputTiles>=2){
if(inputSlot)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
}
auto rawInput=raw[inputSlot*INPUT_SLOT_HALF],packedInput=packed[inputSlot*INPUT_SLOT_HALF];
ProgramTranspose(uint64_t(packedInput.GetPhyAddr()),32,uint64_t(rawInput.GetPhyAddr()),(NormalizeInputPitch?((halfCount+63)/64*64+16):(halfCount+16))*2);
scatter_vnchwconv_b16(VA0,VA2,uint8_t(halfCount/16),16,1);
if(inputSlot)SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
else SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
Fence<HardEvent::V_MTE3>();
DataCopy(packedGm[(inputStart+sub*halfCount)*16],packedInput,halfCount*16);
if constexpr(InputTile<1440||(ProgressiveInput&&FirstInputTile+2*InputTile<4320)){
static_assert(UniqueOutput,"The fourth input flag requires the ACK-free output protocol");
CrossCoreSetFlag<2,PIPE_MTE3>(uint16_t(inputTiles<3?12+inputTiles:6));
}else CrossCoreSetFlag<2,PIPE_MTE3>(uint16_t(12+inputTiles));
if(inputSlot)SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
++inputTiles;
}
if(hasBias){
#pragma unroll
for(int j=0;j<4;++j)DataCopy(biasPattern[j*16],biasRaw,16);
}else Duplicate(biasPattern,0.0f,64);
WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
if(inputTiles>1)WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
if(inputTiles>1)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
if constexpr(WholeTiles){
StagedTileOutput<TileM,UniqueOutput,TrimOutputTail,FineOutputTail,FiveTiles>(ygm,outputGm,biasPattern,nc,plane,sub);
}else{
ProgramTransposeSource(uint64_t(outputHalf.GetPhyAddr()),32);
bool outputPending0=false,outputPending1=false;
for(int start=0,tile=0;start<plane;start+=TileM,++tile){
const int tailM=(plane-start+31)/32*32;
const int m=plane-start>=TileM?TileM:(tailM<256?256:tailM),chunk=m/2,slot=tile&1;
CrossCoreWaitFlag<2,PIPE_MTE2>(uint16_t(8+slot));
Fence<HardEvent::V_MTE2>();
DataCopy(output,outputGm[slot*(LocalOutputBytes/4)+sub*chunk*16],chunk*16);
CrossCoreSetFlag<2,PIPE_MTE2>(uint16_t(6+slot));
Fence<HardEvent::MTE2_V>();
Add(output,output,biasPattern,uint64_t(64),uint8_t(chunk/4),BinaryRepeatParams{1,1,1,8,8,0});
PipeBarrier<PIPE_V>();Cast(outputHalf,output,RoundMode::CAST_RINT,chunk*16);PipeBarrier<PIPE_V>();
auto outputRaw=raw[slot*((TileM+32)*8)];
if(slot==0 && outputPending0){WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);outputPending0=false;}
if(slot==1 && outputPending1){WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);outputPending1=false;}
ProgramTransposeDestination(uint64_t(outputRaw.GetPhyAddr()),TileM+32);
scatter_vnchwconv_b16(VA0,VA2,uint8_t(chunk/16),1,16);
Fence<HardEvent::V_MTE3>();
const int remaining=plane-start-sub*chunk,copiedOutput=remaining<0?0:(remaining<chunk?remaining:chunk);
if(copiedOutput>0){
const int roundedOutput=(copiedOutput+15)/16*16;
DataCopyPad(ygm[nc*plane+start+sub*chunk],outputRaw,DataCopyExtParams{16,uint32_t(copiedOutput*2),uint32_t((TileM/2+16-roundedOutput)/16),uint32_t((plane-copiedOutput)*2),0});
if(slot==0){SetFlag<HardEvent::MTE3_V>(EVENT_ID1);outputPending0=true;}
else{SetFlag<HardEvent::MTE3_V>(EVENT_ID2);outputPending1=true;}
}
}
if(outputPending0)WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
if(outputPending1)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
Fence<HardEvent::V_MTE2>();
}
}
}
__aicore__ inline int FullK112Extent(int remaining){
return remaining>112?(remaining==128?96:112):remaining;
}
template<int FirstSlot>
__aicore__ inline void FullK112BulkPrefetch(LocalTensor<float> acc,LocalTensor<half> a2,LocalTensor<half> b2,
LocalTensor<half> image,LoadData3DParamsV2<half>& load,int start,int plane,int width,int loadedInput,
bool hadPrefetch,bool& prefetched){
constexpr int TileM=1008,PartM=112,SlotHalf=PartM*144;
load.mExtension=PartM;
if(!hadPrefetch){
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2[FirstSlot*SlotHalf],image,load);
if constexpr(FirstSlot==0)SetFlag<HardEvent::MTE1_M>(EVENT_ID0);else SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
}
#pragma unroll
for(int part=0;part<9;++part){
const int aSlot=(part&1)^FirstSlot;
if(aSlot==0)WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);else WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
MmadParams math{};math.m=PartM;math.n=16;math.k=144;math.cmatrixInitVal=true;
Mmad(acc[part*PartM*16],a2[aSlot*SlotHalf],b2,math);
if(aSlot==0)SetFlag<HardEvent::M_MTE1>(EVENT_ID0);else SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
if(part<8){
if(part>=1){if(aSlot==0)WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);else WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);}
load.mStartPt=start+(part+1)*PartM;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2[(aSlot^1)*SlotHalf],image,load);
if(aSlot==0)SetFlag<HardEvent::MTE1_M>(EVENT_ID1);else SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
}
}
const int nextStart=start+TileM,nextValid=plane-nextStart;
if(nextValid>0){
const int roundedNext=(nextValid+15)/16*16;
const int nextMath=nextValid>=TileM?TileM:(roundedNext<32?32:roundedNext);
const int nextRows=nextValid>=TileM?PartM:FullK112Extent(nextMath);
const int required=plane<nextStart+nextRows+width+1?plane:nextStart+nextRows+width+1;
if(loadedInput>=required){
if constexpr(FirstSlot==0)WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);else WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
load.mExtension=nextRows;load.mStartPt=nextStart;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2[(FirstSlot^1)*SlotHalf],image,load);
if constexpr(FirstSlot==0)SetFlag<HardEvent::MTE1_M>(EVENT_ID1);else SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
prefetched=true;
}
}
if constexpr(FirstSlot==0)WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);else WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
if(!prefetched){
if constexpr(FirstSlot==0)WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);else WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
}
}
template<bool FiveTiles=false>
__aicore__ inline void CubeBoundedPrefetchSide(GM_ADDR workspace,uint64_t attrs){
constexpr int TileM=1008,PartM=112,SlotHalf=PartM*144;
constexpr int LocalWorkspaceBytes=491520,LocalOutputBytes=TileM*16*4;
static_assert(2*SlotHalf*2<=65536 && SlotHalf%256==0);
static_assert(9*PartM==TileM && 5*LocalOutputBytes+OUTPUT_OFFSET<=LocalWorkspaceBytes);
const int h=int((attrs>>32)&255),width=int((attrs>>40)&255),plane=h*width,group=GetBlockIdx();
const int64_t base=int64_t(group)*LocalWorkspaceBytes;
GlobalTensor<half>imageGm,weightGm;GlobalTensor<float>outputGm;
imageGm.SetGlobalBuffer((__gm__ half*)(workspace+base));
weightGm.SetGlobalBuffer((__gm__ half*)(workspace+base+WEIGHT_OFFSET));
outputGm.SetGlobalBuffer((__gm__ float*)(workspace+base+OUTPUT_OFFSET));
LocalTensor<half>image(TPosition::A1,0,69632),weights(TPosition::B1,139264,2304);
LocalTensor<half>a2(TPosition::A2,0,2*SlotHalf),b2(TPosition::B2,0,2304);
LocalTensor<float>acc0(TPosition::CO1,0,TileM*16),acc1(TPosition::CO1,LocalOutputBytes,TileM*16);
uint8_t padList[4]={1,1,1,1};
LoadData3DParamsV2<half>load(padList,uint16_t(h),uint16_t(width),16,144,PartM,0,0,1,1,3,3,1,1,false,false,half(0));
SetFmatrix(uint16_t(h),uint16_t(width),padList,FmatrixMode::FMATRIX_LEFT);
SetLoadDataPaddingValue(half(0));
CrossCoreWaitFlag<2,PIPE_MTE2>(12);
int loadedInput=InputExtent<1536>(plane,0);
DataCopy(image,imageGm,loadedInput*16);DataCopy(weights,weightGm,2304);
Fence<HardEvent::MTE2_MTE1>();
LoadData2DParams bload{};bload.repeatTimes=9;bload.srcStride=1;LoadData(b2,weights,bload);
Fence<HardEvent::MTE1_M>();
bool prefetched=false;
#pragma unroll
for(int tile=0;tile<5;++tile){
const int start=tile*TileM;
if (!FiveTiles && start >= plane) break;
const int remaining=plane-start,rounded=(remaining+15)/16*16;
const bool fullTile = FiveTiles ? tile < 4 : remaining >= TileM;
const int mathM=fullTile?TileM:(rounded<32?32:rounded),slot=tile&1;
const int required=plane<start+mathM+width+1?plane:start+mathM+width+1;
if(loadedInput<required){
const int index=loadedInput/1536,extent=InputExtent<1536>(plane,loadedInput);
CrossCoreWaitFlag<2,PIPE_MTE2>(uint16_t(12+index));
DataCopy(image[loadedInput*16],imageGm[loadedInput*16],extent*16);
Fence<HardEvent::MTE2_MTE1>();loadedInput+=extent;
}
if(tile>=2){if(slot==0)WaitFlag<HardEvent::FIX_M>(EVENT_ID1);else WaitFlag<HardEvent::FIX_M>(EVENT_ID2);}
auto acc=slot==0?acc0:acc1;
load.kStartPt=0;load.kExtension=144;load.mStartPt=start;
const bool hadPrefetch=prefetched;prefetched=false;
if (fullTile) {
if(slot==0)FullK112BulkPrefetch<0>(acc,a2,b2,image,load,start,plane,width,loadedInput,hadPrefetch,prefetched);
else FullK112BulkPrefetch<1>(acc,a2,b2,image,load,start,plane,width,loadedInput,hadPrefetch,prefetched);
}else{
int done=0,rows=FullK112Extent(mathM),parts=0;
load.mExtension=rows;
if(!hadPrefetch){
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2[slot*SlotHalf],image,load);
if(slot==0)SetFlag<HardEvent::MTE1_M>(EVENT_ID0);else SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
}
for(;done<mathM;++parts){
const int aSlot=(parts&1)^slot;
if(aSlot==0)WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);else WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
MmadParams math{};math.m=rows;math.n=16;math.k=144;math.cmatrixInitVal=true;
Mmad(acc[done*16],a2[aSlot*SlotHalf],b2,math);
if(aSlot==0)SetFlag<HardEvent::M_MTE1>(EVENT_ID0);else SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
done+=rows;
if(done<mathM){
if(parts>=1){if(aSlot==0)WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);else WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);}
rows=FullK112Extent(mathM-done);load.mExtension=rows;load.mStartPt=start+done;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2[(aSlot^1)*SlotHalf],image,load);
if(aSlot==0)SetFlag<HardEvent::MTE1_M>(EVENT_ID1);else SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
}
}
if(slot==0)WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);else WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
if(parts>1){if(slot==0)WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);else WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);}
}
Fence<HardEvent::M_FIX>();
FixpipeParamsV220 write{};write.mSize=mathM;write.nSize=16;write.srcStride=mathM;write.dstStride=2*mathM;write.quantPre=QuantMode_t::NoQuant;
Fixpipe<float,float,CFG_NZ>(outputGm[tile*(LocalOutputBytes/4)],acc,write);
CrossCoreSetFlag<2,PIPE_FIX>(OutputReadyFlag(tile));
if(slot==0)SetFlag<HardEvent::FIX_M>(EVENT_ID1);else SetFlag<HardEvent::FIX_M>(EVENT_ID2);
}
WaitFlag<HardEvent::FIX_M>(EVENT_ID1);if(plane>TileM)WaitFlag<HardEvent::FIX_M>(EVENT_ID2);
}
template<int FixedH=0,int FixedW=0,int TileM=512,bool UniqueOutput=false,int InputTile=INPUT_TILE_M>
__aicore__ inline void CubeSide(GM_ADDR workspace,uint64_t attrs){
constexpr int LocalWorkspaceBytes=UniqueOutput?491520:(TileM==1024?327680:262144),LocalOutputBytes=TileM*16*4;
const int n=attrs&65535,c=(attrs>>16)&65535,h=FixedH?FixedH:int((attrs>>32)&255),width=FixedW?FixedW:int((attrs>>40)&255),cores=(attrs>>48)&255;
const int group=GetBlockIdx(),plane=h*width,alignedPlane=(plane+31)/32*32;
const int64_t base=int64_t(group)*LocalWorkspaceBytes;
GlobalTensor<half>imageGm,weightGm;GlobalTensor<float>outputGm;
imageGm.SetGlobalBuffer((__gm__ half*)(workspace+base));weightGm.SetGlobalBuffer((__gm__ half*)(workspace+base+WEIGHT_OFFSET));
outputGm.SetGlobalBuffer((__gm__ float*)(workspace+base+OUTPUT_OFFSET));
LocalTensor<half>image(TPosition::A1,0,69632),weights(TPosition::B1,139264,2304);
LocalTensor<half>a2(TPosition::A2,0,2*TileM*16),b2(TPosition::B2,0,2304);
LocalTensor<float>acc0(TPosition::CO1,0,TileM*16),acc1(TPosition::CO1,LocalOutputBytes,TileM*16);
uint8_t padList[4]={1,1,1,1};
LoadData3DParamsV2<half>load(padList,uint16_t(h),uint16_t(width),16,16,TileM,0,0,1,1,3,3,1,1,false,false,half(0));
SetFmatrix(uint16_t(h),uint16_t(width),padList,FmatrixMode::FMATRIX_LEFT);
SetLoadDataPaddingValue(half(0));
{
const int task=group;
const int channelGroup=task/n;
CrossCoreWaitFlag<2,PIPE_MTE2>(12);
int loadedInput=InputExtent<InputTile>(plane,0);
DataCopy(image,imageGm,loadedInput*16);
DataCopy(weights,weightGm,2304);
Fence<HardEvent::MTE2_MTE1>();
{
LoadData2DParams bload{};bload.repeatTimes=9;bload.srcStride=1;LoadData(b2,weights,bload);
Fence<HardEvent::MTE1_M>();
}
for(int start=0,tile=0;start<plane;start+=TileM,++tile){
const int tailM=(plane-start+31)/32*32;
const int m=plane-start>=TileM?TileM:(tailM<256?256:tailM),slot=tile&1;
const int requiredInput=plane<start+m+width+1?plane:start+m+width+1;
while(loadedInput<requiredInput){
const int inputTile=loadedInput/InputTile,extent=InputExtent<InputTile>(plane,loadedInput);
CrossCoreWaitFlag<2,PIPE_MTE2>(uint16_t(12+inputTile));
DataCopy(image[loadedInput*16],imageGm[loadedInput*16],extent*16);
Fence<HardEvent::MTE2_MTE1>();loadedInput+=extent;
}
if(tile>=2){if(slot==0)WaitFlag<HardEvent::FIX_M>(EVENT_ID1);else WaitFlag<HardEvent::FIX_M>(EVENT_ID2);}
auto acc=slot==0?acc0:acc1;
load.mExtension=m;load.mStartPt=start;load.kStartPt=0;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2,image,load);SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
#pragma unroll
for(int id=0;id<9;++id){
if((id&1)==0)WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);else WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
MmadParams math{};math.m=m;math.n=16;math.k=16;math.cmatrixInitVal=id==0;
Mmad(acc,a2[(id&1)*TileM*16],b2[id*256],math);PipeBarrier<PIPE_M>();
if((id&1)==0)SetFlag<HardEvent::M_MTE1>(EVENT_ID0);else SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
if(id<8){
if(id>=1){if((id&1)==0)WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);else WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);}
load.kStartPt=(id+1)*16;LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2[((id+1)&1)*TileM*16],image,load);
if((id&1)==0)SetFlag<HardEvent::MTE1_M>(EVENT_ID1);else SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
}
}
WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
Fence<HardEvent::M_FIX>();
if constexpr(!UniqueOutput)if(tile>=2)CrossCoreWaitFlag<2,PIPE_FIX>(uint16_t(6+slot));
FixpipeParamsV220 write{};write.mSize=m;write.nSize=16;write.srcStride=m;write.dstStride=2*m;write.quantPre=QuantMode_t::NoQuant;
Fixpipe<float,float,CFG_NZ>(outputGm[(UniqueOutput?tile:slot)*(LocalOutputBytes/4)],acc,write);
CrossCoreSetFlag<2,PIPE_FIX>(uint16_t(UniqueOutput?OutputReadyFlag(tile):8+slot));
if(slot==0)SetFlag<HardEvent::FIX_M>(EVENT_ID1);else SetFlag<HardEvent::FIX_M>(EVENT_ID2);
}
if constexpr(!UniqueOutput){CrossCoreWaitFlag<2,PIPE_FIX>(6);if(plane>TileM)CrossCoreWaitFlag<2,PIPE_FIX>(7);}
WaitFlag<HardEvent::FIX_M>(EVENT_ID1);if(plane>TileM)WaitFlag<HardEvent::FIX_M>(EVENT_ID2);
}
}
template<int InputTile=1792>
__aicore__ inline void CubeFixedTileSide(GM_ADDR workspace,uint64_t attrs){
constexpr int TileM=1024;
constexpr bool UniqueOutput=true;
static_assert(128*128==TileM*16);
constexpr int LocalWorkspaceBytes=UniqueOutput?491520:(TileM==1024?327680:262144),LocalOutputBytes=TileM*16*4;
const int n=attrs&65535,c=(attrs>>16)&65535,h=int((attrs>>32)&255),width=int((attrs>>40)&255),cores=(attrs>>48)&255;
const int group=GetBlockIdx(),plane=h*width,alignedPlane=(plane+31)/32*32;
const int64_t base=int64_t(group)*LocalWorkspaceBytes;
GlobalTensor<half>imageGm,weightGm;GlobalTensor<float>outputGm;
imageGm.SetGlobalBuffer((__gm__ half*)(workspace+base));weightGm.SetGlobalBuffer((__gm__ half*)(workspace+base+WEIGHT_OFFSET));
outputGm.SetGlobalBuffer((__gm__ float*)(workspace+base+OUTPUT_OFFSET));
LocalTensor<half>image(TPosition::A1,0,69632),weights(TPosition::B1,139264,2304);
LocalTensor<half>a2(TPosition::A2,0,2*TileM*16),b2(TPosition::B2,0,2304);
LocalTensor<float>acc0(TPosition::CO1,0,TileM*16),acc1(TPosition::CO1,LocalOutputBytes,TileM*16);
uint8_t padList[4]={1,1,1,1};
LoadData3DParamsV2<half>load(padList,uint16_t(h),uint16_t(width),16,16,TileM,0,0,1,1,3,3,1,1,false,false,half(0));
SetFmatrix(uint16_t(h),uint16_t(width),padList,FmatrixMode::FMATRIX_LEFT);
SetLoadDataPaddingValue(half(0));
{
const int task=group;
const int channelGroup=task/n;
CrossCoreWaitFlag<2,PIPE_MTE2>(12);
int loadedInput=InputExtent<InputTile>(plane,0);
DataCopy(image,imageGm,loadedInput*16);
DataCopy(weights,weightGm,2304);
Fence<HardEvent::MTE2_MTE1>();
{
LoadData2DParams bload{};bload.repeatTimes=9;bload.srcStride=1;LoadData(b2,weights,bload);
Fence<HardEvent::MTE1_M>();
}
for(int start=0,tile=0;start<plane;start+=TileM,++tile){
const int tailM=(plane-start+31)/32*32;
const int m=plane-start>=TileM?TileM:(tailM<256?256:tailM),slot=tile&1;
const int requiredInput=plane<start+m+width+1?plane:start+m+width+1;
while(loadedInput<requiredInput){
const int inputTile=loadedInput/InputTile,extent=InputExtent<InputTile>(plane,loadedInput);
if constexpr(InputTile<1440)CrossCoreWaitFlag<2,PIPE_MTE2>(uint16_t(inputTile<3?12+inputTile:6));
else CrossCoreWaitFlag<2,PIPE_MTE2>(uint16_t(12+inputTile));
DataCopy(image[loadedInput*16],imageGm[loadedInput*16],extent*16);
Fence<HardEvent::MTE2_MTE1>();loadedInput+=extent;
}
if(tile>=2){if(slot==0)WaitFlag<HardEvent::FIX_M>(EVENT_ID1);else WaitFlag<HardEvent::FIX_M>(EVENT_ID2);}
auto acc=slot==0?acc0:acc1;
if(plane-start<TileM){
load.kExtension=16;
load.mExtension=m;load.mStartPt=start;load.kStartPt=0;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2,image,load);SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
#pragma unroll
for(int id=0;id<9;++id){
if((id&1)==0)WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);else WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
MmadParams math{};math.m=m;math.n=16;math.k=16;math.cmatrixInitVal=id==0;
Mmad(acc,a2[(id&1)*TileM*16],b2[id*256],math);PipeBarrier<PIPE_M>();
if((id&1)==0)SetFlag<HardEvent::M_MTE1>(EVENT_ID0);else SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
if(id<8){
if(id>=1){if((id&1)==0)WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);else WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);}
load.kStartPt=(id+1)*16;LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2[((id+1)&1)*TileM*16],image,load);
if((id&1)==0)SetFlag<HardEvent::MTE1_M>(EVENT_ID1);else SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
}
}
WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
}else{
load.mExtension=128;load.mStartPt=start;load.kStartPt=0;load.kExtension=128;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2,image,load);SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
#pragma unroll
for(int part=0;part<8;++part){
const int aSlot=part&1;
if(aSlot==0)WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);else WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
MmadParams math{};math.m=128;math.n=16;math.k=128;math.cmatrixInitVal=true;
Mmad(acc[part*128*16],a2[aSlot*TileM*16],b2,math);PipeBarrier<PIPE_M>();
if(aSlot==0)SetFlag<HardEvent::M_MTE1>(EVENT_ID0);else SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
if(part<7){
if(part>=1){if(aSlot==0)WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);else WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);}
load.mStartPt=start+(part+1)*128;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2[(aSlot^1)*TileM*16],image,load);
if(aSlot==0)SetFlag<HardEvent::MTE1_M>(EVENT_ID1);else SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
}
}
WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
load.mExtension=TileM;load.mStartPt=start;load.kStartPt=128;load.kExtension=16;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2,image,load);SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
MmadParams last{};last.m=TileM;last.n=16;last.k=16;last.cmatrixInitVal=false;
Mmad(acc,a2,b2[8*256],last);PipeBarrier<PIPE_M>();SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
}
Fence<HardEvent::M_FIX>();
if constexpr(!UniqueOutput)if(tile>=2)CrossCoreWaitFlag<2,PIPE_FIX>(uint16_t(6+slot));
FixpipeParamsV220 write{};write.mSize=m;write.nSize=16;write.srcStride=m;write.dstStride=2*m;write.quantPre=QuantMode_t::NoQuant;
Fixpipe<float,float,CFG_NZ>(outputGm[(UniqueOutput?tile:slot)*(LocalOutputBytes/4)],acc,write);
CrossCoreSetFlag<2,PIPE_FIX>(uint16_t(UniqueOutput?OutputReadyFlag(tile):8+slot));
if(slot==0)SetFlag<HardEvent::FIX_M>(EVENT_ID1);else SetFlag<HardEvent::FIX_M>(EVENT_ID2);
}
if constexpr(!UniqueOutput){CrossCoreWaitFlag<2,PIPE_FIX>(6);if(plane>TileM)CrossCoreWaitFlag<2,PIPE_FIX>(7);}
WaitFlag<HardEvent::FIX_M>(EVENT_ID1);if(plane>TileM)WaitFlag<HardEvent::FIX_M>(EVENT_ID2);
}
}
template<int InputTile=1792>
__aicore__ inline void CubeTailMathSide(GM_ADDR workspace,uint64_t attrs){
constexpr int TileM=1024;
constexpr bool UniqueOutput=true;
static_assert(128*128==TileM*16);
constexpr int LocalWorkspaceBytes=UniqueOutput?491520:(TileM==1024?327680:262144),LocalOutputBytes=TileM*16*4;
const int n=attrs&65535,c=(attrs>>16)&65535,h=int((attrs>>32)&255),width=int((attrs>>40)&255),cores=(attrs>>48)&255;
const int group=GetBlockIdx(),plane=h*width,alignedPlane=(plane+31)/32*32;
const int64_t base=int64_t(group)*LocalWorkspaceBytes;
GlobalTensor<half>imageGm,weightGm;GlobalTensor<float>outputGm;
imageGm.SetGlobalBuffer((__gm__ half*)(workspace+base));weightGm.SetGlobalBuffer((__gm__ half*)(workspace+base+WEIGHT_OFFSET));
outputGm.SetGlobalBuffer((__gm__ float*)(workspace+base+OUTPUT_OFFSET));
LocalTensor<half>image(TPosition::A1,0,69632),weights(TPosition::B1,139264,2304);
LocalTensor<half>a2(TPosition::A2,0,2*TileM*16),b2(TPosition::B2,0,2304);
LocalTensor<float>acc0(TPosition::CO1,0,TileM*16),acc1(TPosition::CO1,LocalOutputBytes,TileM*16);
uint8_t padList[4]={1,1,1,1};
LoadData3DParamsV2<half>load(padList,uint16_t(h),uint16_t(width),16,16,TileM,0,0,1,1,3,3,1,1,false,false,half(0));
SetFmatrix(uint16_t(h),uint16_t(width),padList,FmatrixMode::FMATRIX_LEFT);
SetLoadDataPaddingValue(half(0));
{
const int task=group;
const int channelGroup=task/n;
CrossCoreWaitFlag<2,PIPE_MTE2>(12);
int loadedInput=InputExtent<InputTile>(plane,0);
DataCopy(image,imageGm,loadedInput*16);
DataCopy(weights,weightGm,2304);
Fence<HardEvent::MTE2_MTE1>();
{
LoadData2DParams bload{};bload.repeatTimes=9;bload.srcStride=1;LoadData(b2,weights,bload);
Fence<HardEvent::MTE1_M>();
}
for(int start=0,tile=0;start<plane;start+=TileM,++tile){
const int tailM=(plane-start+31)/32*32;
const int m=plane-start>=TileM?TileM:(tailM<256?256:tailM),slot=tile&1;
const int mathM=plane-start>=TileM?TileM:tailM;
const int requiredInput=plane<start+m+width+1?plane:start+m+width+1;
while(loadedInput<requiredInput){
const int inputTile=loadedInput/InputTile,extent=InputExtent<InputTile>(plane,loadedInput);
if constexpr(InputTile<1440)CrossCoreWaitFlag<2,PIPE_MTE2>(uint16_t(inputTile<3?12+inputTile:6));
else CrossCoreWaitFlag<2,PIPE_MTE2>(uint16_t(12+inputTile));
DataCopy(image[loadedInput*16],imageGm[loadedInput*16],extent*16);
Fence<HardEvent::MTE2_MTE1>();loadedInput+=extent;
}
if(tile>=2){if(slot==0)WaitFlag<HardEvent::FIX_M>(EVENT_ID1);else WaitFlag<HardEvent::FIX_M>(EVENT_ID2);}
auto acc=slot==0?acc0:acc1;
if(plane-start<TileM){
load.kExtension=16;
load.mExtension=m;load.mStartPt=start;load.kStartPt=0;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2,image,load);SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
#pragma unroll
for(int id=0;id<9;++id){
if((id&1)==0)WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);else WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
MmadParams math{};math.m=mathM;math.n=16;math.k=16;math.cmatrixInitVal=id==0;
Mmad(acc,a2[(id&1)*TileM*16],b2[id*256],math);PipeBarrier<PIPE_M>();
if((id&1)==0)SetFlag<HardEvent::M_MTE1>(EVENT_ID0);else SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
if(id<8){
if(id>=1){if((id&1)==0)WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);else WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);}
load.kStartPt=(id+1)*16;LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2[((id+1)&1)*TileM*16],image,load);
if((id&1)==0)SetFlag<HardEvent::MTE1_M>(EVENT_ID1);else SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
}
}
WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
}else{
load.mExtension=128;load.mStartPt=start;load.kStartPt=0;load.kExtension=128;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2,image,load);SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
#pragma unroll
for(int part=0;part<8;++part){
const int aSlot=part&1;
if(aSlot==0)WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);else WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
MmadParams math{};math.m=128;math.n=16;math.k=128;math.cmatrixInitVal=true;
Mmad(acc[part*128*16],a2[aSlot*TileM*16],b2,math);PipeBarrier<PIPE_M>();
if(aSlot==0)SetFlag<HardEvent::M_MTE1>(EVENT_ID0);else SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
if(part<7){
if(part>=1){if(aSlot==0)WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);else WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);}
load.mStartPt=start+(part+1)*128;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2[(aSlot^1)*TileM*16],image,load);
if(aSlot==0)SetFlag<HardEvent::MTE1_M>(EVENT_ID1);else SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
}
}
WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
load.mExtension=TileM;load.mStartPt=start;load.kStartPt=128;load.kExtension=16;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2,image,load);SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
MmadParams last{};last.m=TileM;last.n=16;last.k=16;last.cmatrixInitVal=false;
Mmad(acc,a2,b2[8*256],last);PipeBarrier<PIPE_M>();SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
}
Fence<HardEvent::M_FIX>();
if constexpr(!UniqueOutput)if(tile>=2)CrossCoreWaitFlag<2,PIPE_FIX>(uint16_t(6+slot));
FixpipeParamsV220 write{};write.mSize=mathM;write.nSize=16;write.srcStride=mathM;write.dstStride=2*mathM;write.quantPre=QuantMode_t::NoQuant;
Fixpipe<float,float,CFG_NZ>(outputGm[(UniqueOutput?tile:slot)*(LocalOutputBytes/4)],acc,write);
CrossCoreSetFlag<2,PIPE_FIX>(uint16_t(UniqueOutput?OutputReadyFlag(tile):8+slot));
if(slot==0)SetFlag<HardEvent::FIX_M>(EVENT_ID1);else SetFlag<HardEvent::FIX_M>(EVENT_ID2);
}
if constexpr(!UniqueOutput){CrossCoreWaitFlag<2,PIPE_FIX>(6);if(plane>TileM)CrossCoreWaitFlag<2,PIPE_FIX>(7);}
WaitFlag<HardEvent::FIX_M>(EVENT_ID1);if(plane>TileM)WaitFlag<HardEvent::FIX_M>(EVENT_ID2);
}
}
template<int InputTile=1792>
__aicore__ inline void CubeIndependentSide(GM_ADDR workspace,uint64_t attrs){
constexpr int TileM=1024;
constexpr bool UniqueOutput=true;
static_assert(128*128==TileM*16);
constexpr int LocalWorkspaceBytes=UniqueOutput?491520:(TileM==1024?327680:262144),LocalOutputBytes=TileM*16*4;
const int n=attrs&65535,c=(attrs>>16)&65535,h=int((attrs>>32)&255),width=int((attrs>>40)&255),cores=(attrs>>48)&255;
const int group=GetBlockIdx(),plane=h*width,alignedPlane=(plane+31)/32*32;
const int64_t base=int64_t(group)*LocalWorkspaceBytes;
GlobalTensor<half>imageGm,weightGm;GlobalTensor<float>outputGm;
imageGm.SetGlobalBuffer((__gm__ half*)(workspace+base));weightGm.SetGlobalBuffer((__gm__ half*)(workspace+base+WEIGHT_OFFSET));
outputGm.SetGlobalBuffer((__gm__ float*)(workspace+base+OUTPUT_OFFSET));
LocalTensor<half>image(TPosition::A1,0,69632),weights(TPosition::B1,139264,2304);
LocalTensor<half>a2(TPosition::A2,0,2*TileM*16),b2(TPosition::B2,0,2304);
LocalTensor<float>acc0(TPosition::CO1,0,TileM*16),acc1(TPosition::CO1,LocalOutputBytes,TileM*16);
uint8_t padList[4]={1,1,1,1};
LoadData3DParamsV2<half>load(padList,uint16_t(h),uint16_t(width),16,16,TileM,0,0,1,1,3,3,1,1,false,false,half(0));
SetFmatrix(uint16_t(h),uint16_t(width),padList,FmatrixMode::FMATRIX_LEFT);
SetLoadDataPaddingValue(half(0));
{
const int task=group;
const int channelGroup=task/n;
CrossCoreWaitFlag<2,PIPE_MTE2>(12);
int loadedInput=InputExtent<InputTile>(plane,0);
DataCopy(image,imageGm,loadedInput*16);
DataCopy(weights,weightGm,2304);
Fence<HardEvent::MTE2_MTE1>();
{
LoadData2DParams bload{};bload.repeatTimes=9;bload.srcStride=1;LoadData(b2,weights,bload);
Fence<HardEvent::MTE1_M>();
}
for(int start=0,tile=0;start<plane;start+=TileM,++tile){
const int tailM=(plane-start+31)/32*32;
const int m=plane-start>=TileM?TileM:(tailM<256?256:tailM),slot=tile&1;
const int mathM=plane-start>=TileM?TileM:tailM;
const int requiredInput=plane<start+m+width+1?plane:start+m+width+1;
while(loadedInput<requiredInput){
const int inputTile=loadedInput/InputTile,extent=InputExtent<InputTile>(plane,loadedInput);
if constexpr(InputTile<1440)CrossCoreWaitFlag<2,PIPE_MTE2>(uint16_t(inputTile<3?12+inputTile:6));
else CrossCoreWaitFlag<2,PIPE_MTE2>(uint16_t(12+inputTile));
DataCopy(image[loadedInput*16],imageGm[loadedInput*16],extent*16);
Fence<HardEvent::MTE2_MTE1>();loadedInput+=extent;
}
if(tile>=2){if(slot==0)WaitFlag<HardEvent::FIX_M>(EVENT_ID1);else WaitFlag<HardEvent::FIX_M>(EVENT_ID2);}
auto acc=slot==0?acc0:acc1;
if(plane-start<TileM){
load.kExtension=16;
load.mExtension=m;load.mStartPt=start;load.kStartPt=0;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2,image,load);SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
#pragma unroll
for(int id=0;id<9;++id){
if((id&1)==0)WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);else WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
MmadParams math{};math.m=mathM;math.n=16;math.k=16;math.cmatrixInitVal=id==0;
Mmad(acc,a2[(id&1)*TileM*16],b2[id*256],math);PipeBarrier<PIPE_M>();
if((id&1)==0)SetFlag<HardEvent::M_MTE1>(EVENT_ID0);else SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
if(id<8){
if(id>=1){if((id&1)==0)WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);else WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);}
load.kStartPt=(id+1)*16;LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2[((id+1)&1)*TileM*16],image,load);
if((id&1)==0)SetFlag<HardEvent::MTE1_M>(EVENT_ID1);else SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
}
}
WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
}else{
load.mExtension=128;load.mStartPt=start;load.kStartPt=0;load.kExtension=128;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2,image,load);SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
#pragma unroll
for(int part=0;part<8;++part){
const int aSlot=part&1;
if(aSlot==0)WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);else WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
MmadParams math{};math.m=128;math.n=16;math.k=128;math.cmatrixInitVal=true;
Mmad(acc[part*128*16],a2[aSlot*TileM*16],b2,math);
if(aSlot==0)SetFlag<HardEvent::M_MTE1>(EVENT_ID0);else SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
if(part<7){
if(part>=1){if(aSlot==0)WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);else WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);}
load.mStartPt=start+(part+1)*128;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2[(aSlot^1)*TileM*16],image,load);
if(aSlot==0)SetFlag<HardEvent::MTE1_M>(EVENT_ID1);else SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
}
}
WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
load.mExtension=TileM;load.mStartPt=start;load.kStartPt=128;load.kExtension=16;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2,image,load);SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
MmadParams last{};last.m=TileM;last.n=16;last.k=16;last.cmatrixInitVal=false;
Mmad(acc,a2,b2[8*256],last);PipeBarrier<PIPE_M>();SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
}
Fence<HardEvent::M_FIX>();
if constexpr(!UniqueOutput)if(tile>=2)CrossCoreWaitFlag<2,PIPE_FIX>(uint16_t(6+slot));
FixpipeParamsV220 write{};write.mSize=mathM;write.nSize=16;write.srcStride=mathM;write.dstStride=2*mathM;write.quantPre=QuantMode_t::NoQuant;
Fixpipe<float,float,CFG_NZ>(outputGm[(UniqueOutput?tile:slot)*(LocalOutputBytes/4)],acc,write);
CrossCoreSetFlag<2,PIPE_FIX>(uint16_t(UniqueOutput?OutputReadyFlag(tile):8+slot));
if(slot==0)SetFlag<HardEvent::FIX_M>(EVENT_ID1);else SetFlag<HardEvent::FIX_M>(EVENT_ID2);
}
if constexpr(!UniqueOutput){CrossCoreWaitFlag<2,PIPE_FIX>(6);if(plane>TileM)CrossCoreWaitFlag<2,PIPE_FIX>(7);}
WaitFlag<HardEvent::FIX_M>(EVENT_ID1);if(plane>TileM)WaitFlag<HardEvent::FIX_M>(EVENT_ID2);
}
}
template<int InputTile=1792>
__aicore__ inline void CubeJoinedSide(GM_ADDR workspace,uint64_t attrs){
constexpr int TileM=1024;
constexpr bool UniqueOutput=true;
static_assert(128*128==TileM*16);
constexpr int LocalWorkspaceBytes=UniqueOutput?491520:(TileM==1024?327680:262144),LocalOutputBytes=TileM*16*4;
const int n=attrs&65535,c=(attrs>>16)&65535,h=int((attrs>>32)&255),width=int((attrs>>40)&255),cores=(attrs>>48)&255;
const int group=GetBlockIdx(),plane=h*width,alignedPlane=(plane+31)/32*32;
const int64_t base=int64_t(group)*LocalWorkspaceBytes;
GlobalTensor<half>imageGm,weightGm;GlobalTensor<float>outputGm;
imageGm.SetGlobalBuffer((__gm__ half*)(workspace+base));weightGm.SetGlobalBuffer((__gm__ half*)(workspace+base+WEIGHT_OFFSET));
outputGm.SetGlobalBuffer((__gm__ float*)(workspace+base+OUTPUT_OFFSET));
LocalTensor<half>image(TPosition::A1,0,69632),weights(TPosition::B1,139264,2304);
LocalTensor<half>a2(TPosition::A2,0,2*TileM*16),b2(TPosition::B2,0,2304);
LocalTensor<float>acc0(TPosition::CO1,0,TileM*16),acc1(TPosition::CO1,LocalOutputBytes,TileM*16);
uint8_t padList[4]={1,1,1,1};
LoadData3DParamsV2<half>load(padList,uint16_t(h),uint16_t(width),16,16,TileM,0,0,1,1,3,3,1,1,false,false,half(0));
SetFmatrix(uint16_t(h),uint16_t(width),padList,FmatrixMode::FMATRIX_LEFT);
SetLoadDataPaddingValue(half(0));
{
const int task=group;
const int channelGroup=task/n;
CrossCoreWaitFlag<2,PIPE_MTE2>(12);
int loadedInput=InputExtent<InputTile>(plane,0);
DataCopy(image,imageGm,loadedInput*16);
DataCopy(weights,weightGm,2304);
Fence<HardEvent::MTE2_MTE1>();
{
LoadData2DParams bload{};bload.repeatTimes=9;bload.srcStride=1;LoadData(b2,weights,bload);
Fence<HardEvent::MTE1_M>();
}
for(int start=0,tile=0;start<plane;start+=TileM,++tile){
const int tailM=(plane-start+31)/32*32;
const int m=plane-start>=TileM?TileM:(tailM<256?256:tailM),slot=tile&1;
const int mathM=plane-start>=TileM?TileM:tailM;
const int requiredInput=plane<start+m+width+1?plane:start+m+width+1;
while(loadedInput<requiredInput){
const int inputTile=loadedInput/InputTile,extent=InputExtent<InputTile>(plane,loadedInput);
if constexpr(InputTile<1440)CrossCoreWaitFlag<2,PIPE_MTE2>(uint16_t(inputTile<3?12+inputTile:6));
else CrossCoreWaitFlag<2,PIPE_MTE2>(uint16_t(12+inputTile));
DataCopy(image[loadedInput*16],imageGm[loadedInput*16],extent*16);
Fence<HardEvent::MTE2_MTE1>();loadedInput+=extent;
}
if(tile>=2){if(slot==0)WaitFlag<HardEvent::FIX_M>(EVENT_ID1);else WaitFlag<HardEvent::FIX_M>(EVENT_ID2);}
auto acc=slot==0?acc0:acc1;
if(plane-start<TileM){
load.kExtension=16;
load.mExtension=m;load.mStartPt=start;load.kStartPt=0;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2,image,load);SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
#pragma unroll
for(int id=0;id<9;++id){
if((id&1)==0)WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);else WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
MmadParams math{};math.m=mathM;math.n=16;math.k=16;math.cmatrixInitVal=id==0;
Mmad(acc,a2[(id&1)*TileM*16],b2[id*256],math);PipeBarrier<PIPE_M>();
if((id&1)==0)SetFlag<HardEvent::M_MTE1>(EVENT_ID0);else SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
if(id<8){
if(id>=1){if((id&1)==0)WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);else WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);}
load.kStartPt=(id+1)*16;LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2[((id+1)&1)*TileM*16],image,load);
if((id&1)==0)SetFlag<HardEvent::MTE1_M>(EVENT_ID1);else SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
}
}
WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
}else{
load.mExtension=128;load.mStartPt=start;load.kStartPt=0;load.kExtension=128;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2,image,load);SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
#pragma unroll
for(int part=0;part<8;++part){
const int aSlot=part&1;
if(aSlot==0)WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);else WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
MmadParams math{};math.m=128;math.n=16;math.k=128;math.cmatrixInitVal=true;
Mmad(acc[part*128*16],a2[aSlot*TileM*16],b2,math);
if(aSlot==0)SetFlag<HardEvent::M_MTE1>(EVENT_ID0);else SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
if(part<7){
if(part>=1){if(aSlot==0)WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);else WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);}
load.mStartPt=start+(part+1)*128;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2[(aSlot^1)*TileM*16],image,load);
if(aSlot==0)SetFlag<HardEvent::MTE1_M>(EVENT_ID1);else SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
}
}
WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
load.mExtension=TileM;load.mStartPt=start;load.kStartPt=128;load.kExtension=16;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2,image,load);SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
MmadParams last{};last.m=TileM;last.n=16;last.k=16;last.cmatrixInitVal=false;
PipeBarrier<PIPE_M>();
Mmad(acc,a2,b2[8*256],last);PipeBarrier<PIPE_M>();SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
}
Fence<HardEvent::M_FIX>();
if constexpr(!UniqueOutput)if(tile>=2)CrossCoreWaitFlag<2,PIPE_FIX>(uint16_t(6+slot));
FixpipeParamsV220 write{};write.mSize=mathM;write.nSize=16;write.srcStride=mathM;write.dstStride=2*mathM;write.quantPre=QuantMode_t::NoQuant;
Fixpipe<float,float,CFG_NZ>(outputGm[(UniqueOutput?tile:slot)*(LocalOutputBytes/4)],acc,write);
CrossCoreSetFlag<2,PIPE_FIX>(uint16_t(UniqueOutput?OutputReadyFlag(tile):8+slot));
if(slot==0)SetFlag<HardEvent::FIX_M>(EVENT_ID1);else SetFlag<HardEvent::FIX_M>(EVENT_ID2);
}
if constexpr(!UniqueOutput){CrossCoreWaitFlag<2,PIPE_FIX>(6);if(plane>TileM)CrossCoreWaitFlag<2,PIPE_FIX>(7);}
WaitFlag<HardEvent::FIX_M>(EVENT_ID1);if(plane>TileM)WaitFlag<HardEvent::FIX_M>(EVENT_ID2);
}
}
template<int InputTile=1792>
__aicore__ inline void CubeJoinedFineSide(GM_ADDR workspace,uint64_t attrs){
constexpr int TileM=1024;
constexpr bool UniqueOutput=true;
static_assert(128*128==TileM*16);
constexpr int LocalWorkspaceBytes=UniqueOutput?491520:(TileM==1024?327680:262144),LocalOutputBytes=TileM*16*4;
const int n=attrs&65535,c=(attrs>>16)&65535,h=int((attrs>>32)&255),width=int((attrs>>40)&255),cores=(attrs>>48)&255;
const int group=GetBlockIdx(),plane=h*width,alignedPlane=(plane+31)/32*32;
const int64_t base=int64_t(group)*LocalWorkspaceBytes;
GlobalTensor<half>imageGm,weightGm;GlobalTensor<float>outputGm;
imageGm.SetGlobalBuffer((__gm__ half*)(workspace+base));weightGm.SetGlobalBuffer((__gm__ half*)(workspace+base+WEIGHT_OFFSET));
outputGm.SetGlobalBuffer((__gm__ float*)(workspace+base+OUTPUT_OFFSET));
LocalTensor<half>image(TPosition::A1,0,69632),weights(TPosition::B1,139264,2304);
LocalTensor<half>a2(TPosition::A2,0,2*TileM*16),b2(TPosition::B2,0,2304);
LocalTensor<float>acc0(TPosition::CO1,0,TileM*16),acc1(TPosition::CO1,LocalOutputBytes,TileM*16);
uint8_t padList[4]={1,1,1,1};
LoadData3DParamsV2<half>load(padList,uint16_t(h),uint16_t(width),16,16,TileM,0,0,1,1,3,3,1,1,false,false,half(0));
SetFmatrix(uint16_t(h),uint16_t(width),padList,FmatrixMode::FMATRIX_LEFT);
SetLoadDataPaddingValue(half(0));
{
const int task=group;
const int channelGroup=task/n;
CrossCoreWaitFlag<2,PIPE_MTE2>(12);
int loadedInput=InputExtent<InputTile>(plane,0);
DataCopy(image,imageGm,loadedInput*16);
DataCopy(weights,weightGm,2304);
Fence<HardEvent::MTE2_MTE1>();
{
LoadData2DParams bload{};bload.repeatTimes=9;bload.srcStride=1;LoadData(b2,weights,bload);
Fence<HardEvent::MTE1_M>();
}
for(int start=0,tile=0;start<plane;start+=TileM,++tile){
const int tailM=(plane-start+31)/32*32;
const int m=plane-start>=TileM?TileM:(tailM<256?256:tailM),slot=tile&1;
const int mathM=plane-start>=TileM?TileM:(plane-start+15)/16*16;
const int requiredInput=plane<start+m+width+1?plane:start+m+width+1;
while(loadedInput<requiredInput){
const int inputTile=loadedInput/InputTile,extent=InputExtent<InputTile>(plane,loadedInput);
if constexpr(InputTile<1440)CrossCoreWaitFlag<2,PIPE_MTE2>(uint16_t(inputTile<3?12+inputTile:6));
else CrossCoreWaitFlag<2,PIPE_MTE2>(uint16_t(12+inputTile));
DataCopy(image[loadedInput*16],imageGm[loadedInput*16],extent*16);
Fence<HardEvent::MTE2_MTE1>();loadedInput+=extent;
}
if(tile>=2){if(slot==0)WaitFlag<HardEvent::FIX_M>(EVENT_ID1);else WaitFlag<HardEvent::FIX_M>(EVENT_ID2);}
auto acc=slot==0?acc0:acc1;
if(plane-start<TileM){
load.kExtension=16;
load.mExtension=m;load.mStartPt=start;load.kStartPt=0;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2,image,load);SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
#pragma unroll
for(int id=0;id<9;++id){
if((id&1)==0)WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);else WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
MmadParams math{};math.m=mathM;math.n=16;math.k=16;math.cmatrixInitVal=id==0;
Mmad(acc,a2[(id&1)*TileM*16],b2[id*256],math);PipeBarrier<PIPE_M>();
if((id&1)==0)SetFlag<HardEvent::M_MTE1>(EVENT_ID0);else SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
if(id<8){
if(id>=1){if((id&1)==0)WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);else WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);}
load.kStartPt=(id+1)*16;LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2[((id+1)&1)*TileM*16],image,load);
if((id&1)==0)SetFlag<HardEvent::MTE1_M>(EVENT_ID1);else SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
}
}
WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
}else{
load.mExtension=128;load.mStartPt=start;load.kStartPt=0;load.kExtension=128;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2,image,load);SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
#pragma unroll
for(int part=0;part<8;++part){
const int aSlot=part&1;
if(aSlot==0)WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);else WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
MmadParams math{};math.m=128;math.n=16;math.k=128;math.cmatrixInitVal=true;
Mmad(acc[part*128*16],a2[aSlot*TileM*16],b2,math);
if(aSlot==0)SetFlag<HardEvent::M_MTE1>(EVENT_ID0);else SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
if(part<7){
if(part>=1){if(aSlot==0)WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);else WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);}
load.mStartPt=start+(part+1)*128;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2[(aSlot^1)*TileM*16],image,load);
if(aSlot==0)SetFlag<HardEvent::MTE1_M>(EVENT_ID1);else SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
}
}
WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
load.mExtension=TileM;load.mStartPt=start;load.kStartPt=128;load.kExtension=16;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2,image,load);SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
MmadParams last{};last.m=TileM;last.n=16;last.k=16;last.cmatrixInitVal=false;
PipeBarrier<PIPE_M>();
Mmad(acc,a2,b2[8*256],last);PipeBarrier<PIPE_M>();SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
}
Fence<HardEvent::M_FIX>();
if constexpr(!UniqueOutput)if(tile>=2)CrossCoreWaitFlag<2,PIPE_FIX>(uint16_t(6+slot));
FixpipeParamsV220 write{};write.mSize=mathM;write.nSize=16;write.srcStride=mathM;write.dstStride=2*mathM;write.quantPre=QuantMode_t::NoQuant;
Fixpipe<float,float,CFG_NZ>(outputGm[(UniqueOutput?tile:slot)*(LocalOutputBytes/4)],acc,write);
CrossCoreSetFlag<2,PIPE_FIX>(uint16_t(UniqueOutput?OutputReadyFlag(tile):8+slot));
if(slot==0)SetFlag<HardEvent::FIX_M>(EVENT_ID1);else SetFlag<HardEvent::FIX_M>(EVENT_ID2);
}
if constexpr(!UniqueOutput){CrossCoreWaitFlag<2,PIPE_FIX>(6);if(plane>TileM)CrossCoreWaitFlag<2,PIPE_FIX>(7);}
WaitFlag<HardEvent::FIX_M>(EVENT_ID1);if(plane>TileM)WaitFlag<HardEvent::FIX_M>(EVENT_ID2);
}
}
template<int InputTile,int FirstInputTile=512>
__aicore__ inline void EnsureProgressiveInput(LocalTensor<half> image,GlobalTensor<half> imageGm,
int plane,int required,int& loadedInput,int& inputIndex){
const int needed=required<plane?required:plane;
while(loadedInput<needed){
const int extent=InputExtent<InputTile>(plane,loadedInput);
if constexpr(FirstInputTile+2*InputTile>=4320)CrossCoreWaitFlag<2,PIPE_MTE2>(uint16_t(12+inputIndex));
else CrossCoreWaitFlag<2,PIPE_MTE2>(uint16_t(inputIndex<3?12+inputIndex:6));
DataCopy(image[loadedInput*16],imageGm[loadedInput*16],extent*16);
Fence<HardEvent::MTE2_MTE1>();loadedInput+=extent;++inputIndex;
}
}
template<int InputTile=1792,int FirstInputTile=512>
__aicore__ inline void CubeProgressiveSide(GM_ADDR workspace,uint64_t attrs){
constexpr int TileM=1024;
constexpr bool UniqueOutput=true;
static_assert(128*128==TileM*16);
constexpr int LocalWorkspaceBytes=UniqueOutput?491520:(TileM==1024?327680:262144),LocalOutputBytes=TileM*16*4;
const int n=attrs&65535,c=(attrs>>16)&65535,h=int((attrs>>32)&255),width=int((attrs>>40)&255),cores=(attrs>>48)&255;
const int group=GetBlockIdx(),plane=h*width,alignedPlane=(plane+31)/32*32;
const int64_t base=int64_t(group)*LocalWorkspaceBytes;
GlobalTensor<half>imageGm,weightGm;GlobalTensor<float>outputGm;
imageGm.SetGlobalBuffer((__gm__ half*)(workspace+base));weightGm.SetGlobalBuffer((__gm__ half*)(workspace+base+WEIGHT_OFFSET));
outputGm.SetGlobalBuffer((__gm__ float*)(workspace+base+OUTPUT_OFFSET));
LocalTensor<half>image(TPosition::A1,0,69632),weights(TPosition::B1,139264,2304);
LocalTensor<half>a2(TPosition::A2,0,2*TileM*16),b2(TPosition::B2,0,2304);
LocalTensor<float>acc0(TPosition::CO1,0,TileM*16),acc1(TPosition::CO1,LocalOutputBytes,TileM*16);
uint8_t padList[4]={1,1,1,1};
LoadData3DParamsV2<half>load(padList,uint16_t(h),uint16_t(width),16,16,TileM,0,0,1,1,3,3,1,1,false,false,half(0));
SetFmatrix(uint16_t(h),uint16_t(width),padList,FmatrixMode::FMATRIX_LEFT);
SetLoadDataPaddingValue(half(0));
{
const int task=group;
const int channelGroup=task/n;
CrossCoreWaitFlag<2,PIPE_MTE2>(12);
int loadedInput=InputExtent<FirstInputTile>(plane,0),inputIndex=1;
DataCopy(image,imageGm,loadedInput*16);
DataCopy(weights,weightGm,2304);
Fence<HardEvent::MTE2_MTE1>();
{
LoadData2DParams bload{};bload.repeatTimes=9;bload.srcStride=1;LoadData(b2,weights,bload);
Fence<HardEvent::MTE1_M>();
}
for(int start=0,tile=0;start<plane;start+=TileM,++tile){
const int tailM=(plane-start+31)/32*32;
const int m=plane-start>=TileM?TileM:(tailM<256?256:tailM),slot=tile&1;
const int mathM=plane-start>=TileM?TileM:tailM;
if(plane-start<TileM)
EnsureProgressiveInput<InputTile,FirstInputTile>(image,imageGm,plane,start+m+width+1,loadedInput,inputIndex);
if(tile>=2){if(slot==0)WaitFlag<HardEvent::FIX_M>(EVENT_ID1);else WaitFlag<HardEvent::FIX_M>(EVENT_ID2);}
auto acc=slot==0?acc0:acc1;
if(plane-start<TileM){
load.kExtension=16;
load.mExtension=m;load.mStartPt=start;load.kStartPt=0;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2,image,load);SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
#pragma unroll
for(int id=0;id<9;++id){
if((id&1)==0)WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);else WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
MmadParams math{};math.m=mathM;math.n=16;math.k=16;math.cmatrixInitVal=id==0;
Mmad(acc,a2[(id&1)*TileM*16],b2[id*256],math);PipeBarrier<PIPE_M>();
if((id&1)==0)SetFlag<HardEvent::M_MTE1>(EVENT_ID0);else SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
if(id<8){
if(id>=1){if((id&1)==0)WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);else WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);}
load.kStartPt=(id+1)*16;LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2[((id+1)&1)*TileM*16],image,load);
if((id&1)==0)SetFlag<HardEvent::MTE1_M>(EVENT_ID1);else SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
}
}
WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
}else{
EnsureProgressiveInput<InputTile,FirstInputTile>(image,imageGm,plane,start+128+width+1,loadedInput,inputIndex);
load.mExtension=128;load.mStartPt=start;load.kStartPt=0;load.kExtension=128;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2,image,load);SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
#pragma unroll
for(int part=0;part<8;++part){
const int aSlot=part&1;
if(aSlot==0)WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);else WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
MmadParams math{};math.m=128;math.n=16;math.k=128;math.cmatrixInitVal=true;
Mmad(acc[part*128*16],a2[aSlot*TileM*16],b2,math);PipeBarrier<PIPE_M>();
if(aSlot==0)SetFlag<HardEvent::M_MTE1>(EVENT_ID0);else SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
if(part<7){
if(part>=1){if(aSlot==0)WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);else WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);}
load.mStartPt=start+(part+1)*128;
EnsureProgressiveInput<InputTile,FirstInputTile>(image,imageGm,plane,start+(part+2)*128+width+1,loadedInput,inputIndex);
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2[(aSlot^1)*TileM*16],image,load);
if(aSlot==0)SetFlag<HardEvent::MTE1_M>(EVENT_ID1);else SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
}
}
WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
EnsureProgressiveInput<InputTile,FirstInputTile>(image,imageGm,plane,start+TileM+width+1,loadedInput,inputIndex);
load.mExtension=TileM;load.mStartPt=start;load.kStartPt=128;load.kExtension=16;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2,image,load);SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
MmadParams last{};last.m=TileM;last.n=16;last.k=16;last.cmatrixInitVal=false;
Mmad(acc,a2,b2[8*256],last);PipeBarrier<PIPE_M>();SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
}
Fence<HardEvent::M_FIX>();
if constexpr(!UniqueOutput)if(tile>=2)CrossCoreWaitFlag<2,PIPE_FIX>(uint16_t(6+slot));
FixpipeParamsV220 write{};write.mSize=mathM;write.nSize=16;write.srcStride=mathM;write.dstStride=2*mathM;write.quantPre=QuantMode_t::NoQuant;
Fixpipe<float,float,CFG_NZ>(outputGm[(UniqueOutput?tile:slot)*(LocalOutputBytes/4)],acc,write);
CrossCoreSetFlag<2,PIPE_FIX>(uint16_t(UniqueOutput?OutputReadyFlag(tile):8+slot));
if(slot==0)SetFlag<HardEvent::FIX_M>(EVENT_ID1);else SetFlag<HardEvent::FIX_M>(EVENT_ID2);
}
if constexpr(!UniqueOutput){CrossCoreWaitFlag<2,PIPE_FIX>(6);if(plane>TileM)CrossCoreWaitFlag<2,PIPE_FIX>(7);}
WaitFlag<HardEvent::FIX_M>(EVENT_ID1);if(plane>TileM)WaitFlag<HardEvent::FIX_M>(EVENT_ID2);
}
}
template<int InputTile=1792,int FirstInputTile=512>
__aicore__ inline void CubeStagedPrimeSide(GM_ADDR workspace,uint64_t attrs){
constexpr int TileM=1024;
constexpr bool UniqueOutput=true;
static_assert(128*128==TileM*16);
constexpr int LocalWorkspaceBytes=UniqueOutput?491520:(TileM==1024?327680:262144),LocalOutputBytes=TileM*16*4;
const int n=attrs&65535,c=(attrs>>16)&65535,h=int((attrs>>32)&255),width=int((attrs>>40)&255),cores=(attrs>>48)&255;
const int group=GetBlockIdx(),plane=h*width,alignedPlane=(plane+31)/32*32;
const int64_t base=int64_t(group)*LocalWorkspaceBytes;
GlobalTensor<half>imageGm,weightGm;GlobalTensor<float>outputGm;
imageGm.SetGlobalBuffer((__gm__ half*)(workspace+base));weightGm.SetGlobalBuffer((__gm__ half*)(workspace+base+WEIGHT_OFFSET));
outputGm.SetGlobalBuffer((__gm__ float*)(workspace+base+OUTPUT_OFFSET));
LocalTensor<half>image(TPosition::A1,0,69632),weights(TPosition::B1,139264,2304);
LocalTensor<half>a2(TPosition::A2,0,2*TileM*16),b2(TPosition::B2,0,2304);
LocalTensor<float>acc0(TPosition::CO1,0,TileM*16),acc1(TPosition::CO1,LocalOutputBytes,TileM*16);
uint8_t padList[4]={1,1,1,1};
LoadData3DParamsV2<half>load(padList,uint16_t(h),uint16_t(width),16,16,TileM,0,0,1,1,3,3,1,1,false,false,half(0));
SetFmatrix(uint16_t(h),uint16_t(width),padList,FmatrixMode::FMATRIX_LEFT);
SetLoadDataPaddingValue(half(0));
{
const int task=group;
const int channelGroup=task/n;
CrossCoreWaitFlag<2,PIPE_MTE2>(12);
int loadedInput=InputExtent<FirstInputTile>(plane,0),inputIndex=1;
DataCopy(image,imageGm,loadedInput*16);
DataCopy(weights,weightGm,2304);
Fence<HardEvent::MTE2_MTE1>();
{
LoadData2DParams bload{};bload.repeatTimes=9;bload.srcStride=1;LoadData(b2,weights,bload);
Fence<HardEvent::MTE1_M>();
}
for(int start=0,tile=0;start<plane;start+=TileM,++tile){
const int tailM=(plane-start+31)/32*32;
const int m=plane-start>=TileM?TileM:(tailM<256?256:tailM),slot=tile&1;
const int mathM=plane-start>=TileM?TileM:(plane-start+15)/16*16;
if(plane-start<TileM)
EnsureProgressiveInput<InputTile,FirstInputTile>(image,imageGm,plane,start+m+width+1,loadedInput,inputIndex);
if(tile>=2){if(slot==0)WaitFlag<HardEvent::FIX_M>(EVENT_ID1);else WaitFlag<HardEvent::FIX_M>(EVENT_ID2);}
auto acc=slot==0?acc0:acc1;
if(plane-start<TileM){
load.kExtension=16;
load.mExtension=m;load.mStartPt=start;load.kStartPt=0;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2,image,load);SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
#pragma unroll
for(int id=0;id<9;++id){
if((id&1)==0)WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);else WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
MmadParams math{};math.m=mathM;math.n=16;math.k=16;math.cmatrixInitVal=id==0;
Mmad(acc,a2[(id&1)*TileM*16],b2[id*256],math);PipeBarrier<PIPE_M>();
if((id&1)==0)SetFlag<HardEvent::M_MTE1>(EVENT_ID0);else SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
if(id<8){
if(id>=1){if((id&1)==0)WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);else WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);}
load.kStartPt=(id+1)*16;LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2[((id+1)&1)*TileM*16],image,load);
if((id&1)==0)SetFlag<HardEvent::MTE1_M>(EVENT_ID1);else SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
}
}
WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
}else{
EnsureProgressiveInput<InputTile,FirstInputTile>(image,imageGm,plane,start+128+width+1,loadedInput,inputIndex);
load.mExtension=128;load.mStartPt=start;load.kStartPt=0;load.kExtension=128;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2,image,load);SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
#pragma unroll
for(int part=0;part<8;++part){
const int aSlot=part&1;
if(aSlot==0)WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);else WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
MmadParams math{};math.m=128;math.n=16;math.k=128;math.cmatrixInitVal=true;
Mmad(acc[part*128*16],a2[aSlot*TileM*16],b2,math);
if(aSlot==0)SetFlag<HardEvent::M_MTE1>(EVENT_ID0);else SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
if(part<7){
if(part>=1){if(aSlot==0)WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);else WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);}
load.mStartPt=start+(part+1)*128;
EnsureProgressiveInput<InputTile,FirstInputTile>(image,imageGm,plane,start+(part+2)*128+width+1,loadedInput,inputIndex);
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2[(aSlot^1)*TileM*16],image,load);
if(aSlot==0)SetFlag<HardEvent::MTE1_M>(EVENT_ID1);else SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
}
}
WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
EnsureProgressiveInput<InputTile,FirstInputTile>(image,imageGm,plane,start+TileM+width+1,loadedInput,inputIndex);
load.mExtension=TileM;load.mStartPt=start;load.kStartPt=128;load.kExtension=16;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2,image,load);SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
MmadParams last{};last.m=TileM;last.n=16;last.k=16;last.cmatrixInitVal=false;
PipeBarrier<PIPE_M>();
Mmad(acc,a2,b2[8*256],last);PipeBarrier<PIPE_M>();SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
}
Fence<HardEvent::M_FIX>();
if constexpr(!UniqueOutput)if(tile>=2)CrossCoreWaitFlag<2,PIPE_FIX>(uint16_t(6+slot));
FixpipeParamsV220 write{};write.mSize=mathM;write.nSize=16;write.srcStride=mathM;write.dstStride=2*mathM;write.quantPre=QuantMode_t::NoQuant;
Fixpipe<float,float,CFG_NZ>(outputGm[(UniqueOutput?tile:slot)*(LocalOutputBytes/4)],acc,write);
CrossCoreSetFlag<2,PIPE_FIX>(uint16_t(UniqueOutput?OutputReadyFlag(tile):8+slot));
if(slot==0)SetFlag<HardEvent::FIX_M>(EVENT_ID1);else SetFlag<HardEvent::FIX_M>(EVENT_ID2);
}
if constexpr(!UniqueOutput){CrossCoreWaitFlag<2,PIPE_FIX>(6);if(plane>TileM)CrossCoreWaitFlag<2,PIPE_FIX>(7);}
WaitFlag<HardEvent::FIX_M>(EVENT_ID1);if(plane>TileM)WaitFlag<HardEvent::FIX_M>(EVENT_ID2);
}
}
template<int InputTile=1792,int FirstInputTile=512>
__aicore__ inline void CubePrimeIndependentSide(GM_ADDR workspace,uint64_t attrs){
constexpr int TileM=1024;
constexpr bool UniqueOutput=true;
static_assert(128*128==TileM*16);
constexpr int LocalWorkspaceBytes=UniqueOutput?491520:(TileM==1024?327680:262144),LocalOutputBytes=TileM*16*4;
const int n=attrs&65535,c=(attrs>>16)&65535,h=int((attrs>>32)&255),width=int((attrs>>40)&255),cores=(attrs>>48)&255;
const int group=GetBlockIdx(),plane=h*width,alignedPlane=(plane+31)/32*32;
const int64_t base=int64_t(group)*LocalWorkspaceBytes;
GlobalTensor<half>imageGm,weightGm;GlobalTensor<float>outputGm;
imageGm.SetGlobalBuffer((__gm__ half*)(workspace+base));weightGm.SetGlobalBuffer((__gm__ half*)(workspace+base+WEIGHT_OFFSET));
outputGm.SetGlobalBuffer((__gm__ float*)(workspace+base+OUTPUT_OFFSET));
LocalTensor<half>image(TPosition::A1,0,69632),weights(TPosition::B1,139264,2304);
LocalTensor<half>a2(TPosition::A2,0,2*TileM*16),b2(TPosition::B2,0,2304);
LocalTensor<float>acc0(TPosition::CO1,0,TileM*16),acc1(TPosition::CO1,LocalOutputBytes,TileM*16);
uint8_t padList[4]={1,1,1,1};
LoadData3DParamsV2<half>load(padList,uint16_t(h),uint16_t(width),16,16,TileM,0,0,1,1,3,3,1,1,false,false,half(0));
SetFmatrix(uint16_t(h),uint16_t(width),padList,FmatrixMode::FMATRIX_LEFT);
SetLoadDataPaddingValue(half(0));
{
const int task=group;
const int channelGroup=task/n;
CrossCoreWaitFlag<2,PIPE_MTE2>(12);
int loadedInput=InputExtent<FirstInputTile>(plane,0),inputIndex=1;
DataCopy(image,imageGm,loadedInput*16);
DataCopy(weights,weightGm,2304);
Fence<HardEvent::MTE2_MTE1>();
{
LoadData2DParams bload{};bload.repeatTimes=9;bload.srcStride=1;LoadData(b2,weights,bload);
Fence<HardEvent::MTE1_M>();
}
for(int start=0,tile=0;start<plane;start+=TileM,++tile){
const int tailM=(plane-start+31)/32*32;
const int m=plane-start>=TileM?TileM:(tailM<256?256:tailM),slot=tile&1;
const int mathM=plane-start>=TileM?TileM:tailM;
if(plane-start<TileM)
EnsureProgressiveInput<InputTile,FirstInputTile>(image,imageGm,plane,start+m+width+1,loadedInput,inputIndex);
if(tile>=2){if(slot==0)WaitFlag<HardEvent::FIX_M>(EVENT_ID1);else WaitFlag<HardEvent::FIX_M>(EVENT_ID2);}
auto acc=slot==0?acc0:acc1;
if(plane-start<TileM){
load.kExtension=16;
load.mExtension=m;load.mStartPt=start;load.kStartPt=0;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2,image,load);SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
#pragma unroll
for(int id=0;id<9;++id){
if((id&1)==0)WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);else WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
MmadParams math{};math.m=mathM;math.n=16;math.k=16;math.cmatrixInitVal=id==0;
Mmad(acc,a2[(id&1)*TileM*16],b2[id*256],math);PipeBarrier<PIPE_M>();
if((id&1)==0)SetFlag<HardEvent::M_MTE1>(EVENT_ID0);else SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
if(id<8){
if(id>=1){if((id&1)==0)WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);else WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);}
load.kStartPt=(id+1)*16;LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2[((id+1)&1)*TileM*16],image,load);
if((id&1)==0)SetFlag<HardEvent::MTE1_M>(EVENT_ID1);else SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
}
}
WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
}else{
EnsureProgressiveInput<InputTile,FirstInputTile>(image,imageGm,plane,start+128+width+1,loadedInput,inputIndex);
load.mExtension=128;load.mStartPt=start;load.kStartPt=0;load.kExtension=128;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2,image,load);SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
#pragma unroll
for(int part=0;part<8;++part){
const int aSlot=part&1;
if(aSlot==0)WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);else WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
MmadParams math{};math.m=128;math.n=16;math.k=128;math.cmatrixInitVal=true;
Mmad(acc[part*128*16],a2[aSlot*TileM*16],b2,math);
if(aSlot==0)SetFlag<HardEvent::M_MTE1>(EVENT_ID0);else SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
if(part<7){
if(part>=1){if(aSlot==0)WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);else WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);}
load.mStartPt=start+(part+1)*128;
EnsureProgressiveInput<InputTile,FirstInputTile>(image,imageGm,plane,start+(part+2)*128+width+1,loadedInput,inputIndex);
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2[(aSlot^1)*TileM*16],image,load);
if(aSlot==0)SetFlag<HardEvent::MTE1_M>(EVENT_ID1);else SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
}
}
WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
EnsureProgressiveInput<InputTile,FirstInputTile>(image,imageGm,plane,start+TileM+width+1,loadedInput,inputIndex);
load.mExtension=TileM;load.mStartPt=start;load.kStartPt=128;load.kExtension=16;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2,image,load);SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
MmadParams last{};last.m=TileM;last.n=16;last.k=16;last.cmatrixInitVal=false;
Mmad(acc,a2,b2[8*256],last);PipeBarrier<PIPE_M>();SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
}
Fence<HardEvent::M_FIX>();
if constexpr(!UniqueOutput)if(tile>=2)CrossCoreWaitFlag<2,PIPE_FIX>(uint16_t(6+slot));
FixpipeParamsV220 write{};write.mSize=mathM;write.nSize=16;write.srcStride=mathM;write.dstStride=2*mathM;write.quantPre=QuantMode_t::NoQuant;
Fixpipe<float,float,CFG_NZ>(outputGm[(UniqueOutput?tile:slot)*(LocalOutputBytes/4)],acc,write);
CrossCoreSetFlag<2,PIPE_FIX>(uint16_t(UniqueOutput?OutputReadyFlag(tile):8+slot));
if(slot==0)SetFlag<HardEvent::FIX_M>(EVENT_ID1);else SetFlag<HardEvent::FIX_M>(EVENT_ID2);
}
if constexpr(!UniqueOutput){CrossCoreWaitFlag<2,PIPE_FIX>(6);if(plane>TileM)CrossCoreWaitFlag<2,PIPE_FIX>(7);}
WaitFlag<HardEvent::FIX_M>(EVENT_ID1);if(plane>TileM)WaitFlag<HardEvent::FIX_M>(EVENT_ID2);
}
}
template<int TileM=864,int InputTile=1792,bool StaticParts=false>
__aicore__ inline void CubeFullPipeSide(GM_ADDR workspace,uint64_t attrs){
constexpr bool UniqueOutput=true;
static_assert(TileM==96*9);
constexpr int LocalWorkspaceBytes=UniqueOutput?491520:(TileM==1024?327680:262144),LocalOutputBytes=TileM*16*4;
const int n=attrs&65535,c=(attrs>>16)&65535,h=int((attrs>>32)&255),width=int((attrs>>40)&255),cores=(attrs>>48)&255;
const int group=GetBlockIdx(),plane=h*width,alignedPlane=(plane+31)/32*32;
const int64_t base=int64_t(group)*LocalWorkspaceBytes;
GlobalTensor<half>imageGm,weightGm;GlobalTensor<float>outputGm;
imageGm.SetGlobalBuffer((__gm__ half*)(workspace+base));weightGm.SetGlobalBuffer((__gm__ half*)(workspace+base+WEIGHT_OFFSET));
outputGm.SetGlobalBuffer((__gm__ float*)(workspace+base+OUTPUT_OFFSET));
LocalTensor<half>image(TPosition::A1,0,69632),weights(TPosition::B1,139264,2304);
LocalTensor<half>a2(TPosition::A2,0,2*TileM*16),b2(TPosition::B2,0,2304);
LocalTensor<float>acc0(TPosition::CO1,0,TileM*16),acc1(TPosition::CO1,LocalOutputBytes,TileM*16);
uint8_t padList[4]={1,1,1,1};
LoadData3DParamsV2<half>load(padList,uint16_t(h),uint16_t(width),16,16,TileM,0,0,1,1,3,3,1,1,false,false,half(0));
SetFmatrix(uint16_t(h),uint16_t(width),padList,FmatrixMode::FMATRIX_LEFT);
SetLoadDataPaddingValue(half(0));
{
const int task=group;
const int channelGroup=task/n;
CrossCoreWaitFlag<2,PIPE_MTE2>(12);
int loadedInput=InputExtent<InputTile>(plane,0);
DataCopy(image,imageGm,loadedInput*16);
DataCopy(weights,weightGm,2304);
Fence<HardEvent::MTE2_MTE1>();
{
LoadData2DParams bload{};bload.repeatTimes=9;bload.srcStride=1;LoadData(b2,weights,bload);
Fence<HardEvent::MTE1_M>();
}
for(int start=0,tile=0;start<plane;start+=TileM,++tile){
const int tailM=(plane-start+31)/32*32;
const int m=plane-start>=TileM?TileM:(tailM<256?256:tailM),slot=tile&1;
const int requiredInput=plane<start+m+width+1?plane:start+m+width+1;
while(loadedInput<requiredInput){
const int inputTile=loadedInput/InputTile,extent=InputExtent<InputTile>(plane,loadedInput);
CrossCoreWaitFlag<2,PIPE_MTE2>(uint16_t(12+inputTile));
DataCopy(image[loadedInput*16],imageGm[loadedInput*16],extent*16);
Fence<HardEvent::MTE2_MTE1>();loadedInput+=extent;
}
if(tile>=2){if(slot==0)WaitFlag<HardEvent::FIX_M>(EVENT_ID1);else WaitFlag<HardEvent::FIX_M>(EVENT_ID2);}
auto acc=slot==0?acc0:acc1;
if(m<=256){
load.kExtension=16;
load.mExtension=m;load.mStartPt=start;load.kStartPt=0;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2,image,load);SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
#pragma unroll
for(int id=0;id<9;++id){
if((id&1)==0)WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);else WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
MmadParams math{};math.m=m;math.n=16;math.k=16;math.cmatrixInitVal=id==0;
Mmad(acc,a2[(id&1)*TileM*16],b2[id*256],math);PipeBarrier<PIPE_M>();
if((id&1)==0)SetFlag<HardEvent::M_MTE1>(EVENT_ID0);else SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
if(id<8){
if(id>=1){if((id&1)==0)WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);else WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);}
load.kStartPt=(id+1)*16;LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2[((id+1)&1)*TileM*16],image,load);
if((id&1)==0)SetFlag<HardEvent::MTE1_M>(EVENT_ID1);else SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
}
}
WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
}else{
const int parts=(m+95)/96;
load.mExtension=96;load.mStartPt=start;load.kStartPt=0;load.kExtension=144;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2,image,load);SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
if constexpr(StaticParts){
#pragma unroll
for(int part=0;part<9;++part){
if(part<parts){
const int aSlot=part&1,offset=part*96,rows=m-offset<96?m-offset:96;
if(aSlot==0)WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);else WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
MmadParams math{};math.m=rows;math.n=16;math.k=144;math.cmatrixInitVal=true;
Mmad(acc[offset*16],a2[aSlot*TileM*16],b2,math);PipeBarrier<PIPE_M>();
if(aSlot==0)SetFlag<HardEvent::M_MTE1>(EVENT_ID0);else SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
if(part+1<parts){
if(part>=1){if(aSlot==0)WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);else WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);}
const int nextOffset=offset+96;
load.mStartPt=start+nextOffset;load.mExtension=m-nextOffset<96?m-nextOffset:96;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2[(aSlot^1)*TileM*16],image,load);
if(aSlot==0)SetFlag<HardEvent::MTE1_M>(EVENT_ID1);else SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
}
}
}
}else{
for(int part=0;part<parts;++part){
const int aSlot=part&1,offset=part*96,rows=m-offset<96?m-offset:96;
if(aSlot==0)WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);else WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
MmadParams math{};math.m=rows;math.n=16;math.k=144;math.cmatrixInitVal=true;
Mmad(acc[offset*16],a2[aSlot*TileM*16],b2,math);PipeBarrier<PIPE_M>();
if(aSlot==0)SetFlag<HardEvent::M_MTE1>(EVENT_ID0);else SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
if(part+1<parts){
if(part>=1){if(aSlot==0)WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);else WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);}
const int nextOffset=offset+96;
load.mStartPt=start+nextOffset;load.mExtension=m-nextOffset<96?m-nextOffset:96;
LoadData<half,DW_KEEP_LOAD3D_CONFIG>(a2[(aSlot^1)*TileM*16],image,load);
if(aSlot==0)SetFlag<HardEvent::MTE1_M>(EVENT_ID1);else SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
}
}
}
WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
}
Fence<HardEvent::M_FIX>();
if constexpr(!UniqueOutput)if(tile>=2)CrossCoreWaitFlag<2,PIPE_FIX>(uint16_t(6+slot));
FixpipeParamsV220 write{};write.mSize=m;write.nSize=16;write.srcStride=m;write.dstStride=2*m;write.quantPre=QuantMode_t::NoQuant;
Fixpipe<float,float,CFG_NZ>(outputGm[(UniqueOutput?tile:slot)*(LocalOutputBytes/4)],acc,write);
CrossCoreSetFlag<2,PIPE_FIX>(uint16_t(UniqueOutput?OutputReadyFlag(tile):8+slot));
if(slot==0)SetFlag<HardEvent::FIX_M>(EVENT_ID1);else SetFlag<HardEvent::FIX_M>(EVENT_ID2);
}
if constexpr(!UniqueOutput){CrossCoreWaitFlag<2,PIPE_FIX>(6);if(plane>TileM)CrossCoreWaitFlag<2,PIPE_FIX>(7);}
WaitFlag<HardEvent::FIX_M>(EVENT_ID1);if(plane>TileM)WaitFlag<HardEvent::FIX_M>(EVENT_ID2);
}
}
}
namespace DwSpatialCubeBT {
using namespace AscendC;
constexpr int Columns = 16;
constexpr int RowK = 3 * Columns;
constexpr int WeightBlocks = 9;
constexpr int FullK = WeightBlocks * Columns;
constexpr int WeightElements = WeightBlocks * Columns * Columns;
constexpr int SlotBytes = DwSpatialBtSlotBytes;
constexpr int SlotHalfs = SlotBytes / sizeof(half);
constexpr int MaxPlane = 4096;
constexpr int PartM = 112;
constexpr int ASlotElements = PartM * FullK;
static_assert(WeightElements * sizeof(half) == 4608);
static_assert(SlotBytes == 4736 && (SlotBytes % 128) == 0);
static_assert(2 * ASlotElements * sizeof(half) <= 65536 && (ASlotElements * sizeof(half)) % 512 == 0, "L0A capacity");
struct Geometry {
explicit __aicore__ Geometry(uint64_t packet, uint64_t extra, int owner)
: batch(int(packet & 65535)), channels(int((packet >> 16) & 65535)),
height(int((packet >> 32) & 255)), width(int((packet >> 40) & 255)),
cores(int((packet >> 48) & 255)), hasBias(((packet >> 56) & 1) != 0),
maxChannels(int(extra & 65535)),
aicChannels(int((extra >> 16) & 65535))
{
const int total = batch * aicChannels;
const int q = total / cores;
const int r = total % cores;
begin = owner * q + (owner < r ? owner : r);
end = begin + q + (owner < r ? 1 : 0);
}
int batch, channels, height, width, cores;
bool hasBias;
int maxChannels;
int aicChannels;
int begin, end;
};
template<int Shift, int Half>
__aicore__ constexpr uint64_t DiagonalMask(int high)
{
uint64_t mask = 0;
for (int row = 0; row < 8; ++row) {
const int lane = row + Half * 8 + Shift;
const int bit = row * 16 + lane;
if (lane >= 0 && lane < 16 && bit / 64 == high) {
mask |= uint64_t(1) << (bit % 64);
}
}
return mask;
}
__aicore__ inline void PackChannelMatrixU16(__ubuf__ uint16_t *ptr,
uint16_t w0, uint16_t w1, uint16_t w2,
uint16_t w3, uint16_t w4, uint16_t w5,
uint16_t w6, uint16_t w7, uint16_t w8)
{
constexpr int Tile = 16 * 16;
constexpr int RowElements = RowK * Columns;
set_mask_norm();
set_vector_mask(DiagonalMask<-1, 0>(1), DiagonalMask<-1, 0>(0));
vector_dup(ptr + Tile, w0, 1, 1, 1, 8, 0);
vector_dup(ptr + RowElements + Tile, w3, 1, 1, 1, 8, 0);
vector_dup(ptr + 2 * RowElements + Tile, w6, 1, 1, 1, 8, 0);
set_vector_mask(DiagonalMask<-1, 1>(1), DiagonalMask<-1, 1>(0));
vector_dup(ptr + Tile + 128, w0, 1, 1, 1, 8, 0);
vector_dup(ptr + RowElements + Tile + 128, w3, 1, 1, 1, 8, 0);
vector_dup(ptr + 2 * RowElements + Tile + 128, w6, 1, 1, 1, 8, 0);
set_vector_mask(0, uint64_t(1) << 15);
vector_dup(ptr, w0, 1, 1, 1, 8, 0);
vector_dup(ptr + RowElements, w3, 1, 1, 1, 8, 0);
vector_dup(ptr + 2 * RowElements, w6, 1, 1, 1, 8, 0);
PipeBarrier<PIPE_V>();
set_vector_mask(DiagonalMask<0, 0>(1), DiagonalMask<0, 0>(0));
vector_dup(ptr + Tile, w1, 1, 1, 1, 8, 0);
vector_dup(ptr + RowElements + Tile, w4, 1, 1, 1, 8, 0);
vector_dup(ptr + 2 * RowElements + Tile, w7, 1, 1, 1, 8, 0);
set_vector_mask(DiagonalMask<0, 1>(1), DiagonalMask<0, 1>(0));
vector_dup(ptr + Tile + 128, w1, 1, 1, 1, 8, 0);
vector_dup(ptr + RowElements + Tile + 128, w4, 1, 1, 1, 8, 0);
vector_dup(ptr + 2 * RowElements + Tile + 128, w7, 1, 1, 1, 8, 0);
PipeBarrier<PIPE_V>();
set_vector_mask(DiagonalMask<1, 0>(1), DiagonalMask<1, 0>(0));
vector_dup(ptr + Tile, w2, 1, 1, 1, 8, 0);
vector_dup(ptr + RowElements + Tile, w5, 1, 1, 1, 8, 0);
vector_dup(ptr + 2 * RowElements + Tile, w8, 1, 1, 1, 8, 0);
set_vector_mask(DiagonalMask<1, 1>(1), DiagonalMask<1, 1>(0));
vector_dup(ptr + Tile + 128, w2, 1, 1, 1, 8, 0);
vector_dup(ptr + RowElements + Tile + 128, w5, 1, 1, 1, 8, 0);
vector_dup(ptr + 2 * RowElements + Tile + 128, w8, 1, 1, 1, 8, 0);
set_vector_mask(uint64_t(1) << 48, 0);
vector_dup(ptr + 2 * Tile + 128, w2, 1, 1, 1, 8, 0);
vector_dup(ptr + RowElements + 2 * Tile + 128, w5, 1, 1, 1, 8, 0);
vector_dup(ptr + 2 * RowElements + 2 * Tile + 128, w8, 1, 1, 1, 8, 0);
}
__aicore__ inline uint16_t ExtractU16_3Q(uint64_t q0, uint64_t q1, uint64_t q2, int pos)
{
const uint64_t qw = (pos < 4) ? q0 : ((pos < 8) ? q1 : q2);
return uint16_t((qw >> ((pos & 3) * 16)) & 0xFFFFULL);
}
__aicore__ inline void PackChannelMatrixFrom3Q(__ubuf__ uint16_t *ptr,
uint64_t q0, uint64_t q1, uint64_t q2, int lead)
{
constexpr int Tile = 16 * 16;
constexpr int RowElements = RowK * Columns;
set_mask_norm();
{
uint16_t w0 = ExtractU16_3Q(q0, q1, q2, lead + 0);
uint16_t w3 = ExtractU16_3Q(q0, q1, q2, lead + 3);
uint16_t w6 = ExtractU16_3Q(q0, q1, q2, lead + 6);
set_vector_mask(DiagonalMask<-1, 0>(1), DiagonalMask<-1, 0>(0));
vector_dup(ptr + Tile, w0, 1, 1, 1, 8, 0);
vector_dup(ptr + RowElements + Tile, w3, 1, 1, 1, 8, 0);
vector_dup(ptr + 2 * RowElements + Tile, w6, 1, 1, 1, 8, 0);
set_vector_mask(DiagonalMask<-1, 1>(1), DiagonalMask<-1, 1>(0));
vector_dup(ptr + Tile + 128, w0, 1, 1, 1, 8, 0);
vector_dup(ptr + RowElements + Tile + 128, w3, 1, 1, 1, 8, 0);
vector_dup(ptr + 2 * RowElements + Tile + 128, w6, 1, 1, 1, 8, 0);
set_vector_mask(0, uint64_t(1) << 15);
vector_dup(ptr, w0, 1, 1, 1, 8, 0);
vector_dup(ptr + RowElements, w3, 1, 1, 1, 8, 0);
vector_dup(ptr + 2 * RowElements, w6, 1, 1, 1, 8, 0);
PipeBarrier<PIPE_V>();
}
{
uint16_t w1 = ExtractU16_3Q(q0, q1, q2, lead + 1);
uint16_t w4 = ExtractU16_3Q(q0, q1, q2, lead + 4);
uint16_t w7 = ExtractU16_3Q(q0, q1, q2, lead + 7);
set_vector_mask(DiagonalMask<0, 0>(1), DiagonalMask<0, 0>(0));
vector_dup(ptr + Tile, w1, 1, 1, 1, 8, 0);
vector_dup(ptr + RowElements + Tile, w4, 1, 1, 1, 8, 0);
vector_dup(ptr + 2 * RowElements + Tile, w7, 1, 1, 1, 8, 0);
set_vector_mask(DiagonalMask<0, 1>(1), DiagonalMask<0, 1>(0));
vector_dup(ptr + Tile + 128, w1, 1, 1, 1, 8, 0);
vector_dup(ptr + RowElements + Tile + 128, w4, 1, 1, 1, 8, 0);
vector_dup(ptr + 2 * RowElements + Tile + 128, w7, 1, 1, 1, 8, 0);
PipeBarrier<PIPE_V>();
}
{
uint16_t w2 = ExtractU16_3Q(q0, q1, q2, lead + 2);
uint16_t w5 = ExtractU16_3Q(q0, q1, q2, lead + 5);
uint16_t w8 = ExtractU16_3Q(q0, q1, q2, lead + 8);
set_vector_mask(DiagonalMask<1, 0>(1), DiagonalMask<1, 0>(0));
vector_dup(ptr + Tile, w2, 1, 1, 1, 8, 0);
vector_dup(ptr + RowElements + Tile, w5, 1, 1, 1, 8, 0);
vector_dup(ptr + 2 * RowElements + Tile, w8, 1, 1, 1, 8, 0);
set_vector_mask(DiagonalMask<1, 1>(1), DiagonalMask<1, 1>(0));
vector_dup(ptr + Tile + 128, w2, 1, 1, 1, 8, 0);
vector_dup(ptr + RowElements + Tile + 128, w5, 1, 1, 1, 8, 0);
vector_dup(ptr + 2 * RowElements + Tile + 128, w8, 1, 1, 1, 8, 0);
set_vector_mask(uint64_t(1) << 48, 0);
vector_dup(ptr + 2 * Tile + 128, w2, 1, 1, 1, 8, 0);
vector_dup(ptr + RowElements + 2 * Tile + 128, w5, 1, 1, 1, 8, 0);
vector_dup(ptr + 2 * RowElements + 2 * Tile + 128, w8, 1, 1, 1, 8, 0);
}
}
inline __aicore__ void PackChannelMatrixFromUb(__ubuf__ uint16_t *ptr,
const __ubuf__ uint16_t *wCh)
{
if ASCEND_IS_AIV {
constexpr int Tile = 16 * 16;
constexpr int RowElements = RowK * Columns;
set_mask_norm();
{
uint16_t w0 = wCh[0], w3 = wCh[3], w6 = wCh[6];
set_vector_mask(DiagonalMask<-1, 0>(1), DiagonalMask<-1, 0>(0));
vector_dup(ptr + Tile, w0, 1, 1, 1, 8, 0);
vector_dup(ptr + RowElements + Tile, w3, 1, 1, 1, 8, 0);
vector_dup(ptr + 2 * RowElements + Tile, w6, 1, 1, 1, 8, 0);
set_vector_mask(DiagonalMask<-1, 1>(1), DiagonalMask<-1, 1>(0));
vector_dup(ptr + Tile + 128, w0, 1, 1, 1, 8, 0);
vector_dup(ptr + RowElements + Tile + 128, w3, 1, 1, 1, 8, 0);
vector_dup(ptr + 2 * RowElements + Tile + 128, w6, 1, 1, 1, 8, 0);
set_vector_mask(0, uint64_t(1) << 15);
vector_dup(ptr, w0, 1, 1, 1, 8, 0);
vector_dup(ptr + RowElements, w3, 1, 1, 1, 8, 0);
vector_dup(ptr + 2 * RowElements, w6, 1, 1, 1, 8, 0);
PipeBarrier<PIPE_V>();
}
{
uint16_t w1 = wCh[1], w4 = wCh[4], w7 = wCh[7];
set_vector_mask(DiagonalMask<0, 0>(1), DiagonalMask<0, 0>(0));
vector_dup(ptr + Tile, w1, 1, 1, 1, 8, 0);
vector_dup(ptr + RowElements + Tile, w4, 1, 1, 1, 8, 0);
vector_dup(ptr + 2 * RowElements + Tile, w7, 1, 1, 1, 8, 0);
set_vector_mask(DiagonalMask<0, 1>(1), DiagonalMask<0, 1>(0));
vector_dup(ptr + Tile + 128, w1, 1, 1, 1, 8, 0);
vector_dup(ptr + RowElements + Tile + 128, w4, 1, 1, 1, 8, 0);
vector_dup(ptr + 2 * RowElements + Tile + 128, w7, 1, 1, 1, 8, 0);
PipeBarrier<PIPE_V>();
}
{
uint16_t w2 = wCh[2], w5 = wCh[5], w8 = wCh[8];
set_vector_mask(DiagonalMask<1, 0>(1), DiagonalMask<1, 0>(0));
vector_dup(ptr + Tile, w2, 1, 1, 1, 8, 0);
vector_dup(ptr + RowElements + Tile, w5, 1, 1, 1, 8, 0);
vector_dup(ptr + 2 * RowElements + Tile, w8, 1, 1, 1, 8, 0);
set_vector_mask(DiagonalMask<1, 1>(1), DiagonalMask<1, 1>(0));
vector_dup(ptr + Tile + 128, w2, 1, 1, 1, 8, 0);
vector_dup(ptr + RowElements + Tile + 128, w5, 1, 1, 1, 8, 0);
vector_dup(ptr + 2 * RowElements + Tile + 128, w8, 1, 1, 1, 8, 0);
set_vector_mask(uint64_t(1) << 48, 0);
vector_dup(ptr + 2 * Tile + 128, w2, 1, 1, 1, 8, 0);
vector_dup(ptr + RowElements + 2 * Tile + 128, w5, 1, 1, 1, 8, 0);
vector_dup(ptr + 2 * RowElements + 2 * Tile + 128, w8, 1, 1, 1, 8, 0);
}
}
}
namespace Fast64Ub {
constexpr int Width = 64, TileRows = 64, D = 1, MidGuard = 4;
constexpr int Plane = Width * TileRows;
constexpr int PlaneBytes = Plane * 2;
constexpr uint16_t PlaneBlocks32B = uint16_t(Plane / 16);
constexpr uint16_t MidGapBlocks32B = uint16_t(MidGuard * Width / 16);
constexpr int ViewRows = 136;
constexpr int View = ViewRows * Width;
constexpr uint64_t ViewBytes = uint64_t(View) * 2ULL;
constexpr int PairHalfRows = 66;
constexpr uint64_t AccHalfBytes = uint64_t(PairHalfRows) * 256ULL;
constexpr uint64_t Center0Base   = 0ULL;
constexpr uint64_t Center1Base   = ViewBytes;
constexpr uint64_t Out0Base      = 2ULL * ViewBytes;
constexpr uint64_t Packed0Base   = 51200ULL;
constexpr uint64_t Packed1Base   = Packed0Base + uint64_t(SlotBytes);
constexpr uint64_t LeftBase      = 65536ULL;
constexpr uint64_t RightBase     = LeftBase + ViewBytes;
constexpr uint64_t TmpDstBase    = 65792ULL;
constexpr uint64_t Out1Base      = 100352ULL;
constexpr uint64_t WUbBase       = 116736ULL;
constexpr uint64_t BUbBase       = 121856ULL;
constexpr uint64_t PackWUbBase   = 122912ULL;
constexpr uint64_t PackBUbBase   = 123424ULL;
constexpr uint64_t ShiftMaskLBase = 123648ULL;
constexpr uint64_t ShiftMaskRBase = 125184ULL;
constexpr uint64_t E2Base        = 128000ULL;
constexpr uint64_t O2Base        = E2Base + AccHalfBytes;
constexpr uint64_t E1Base        = O2Base + AccHalfBytes + 256ULL;
constexpr uint64_t O1Base        = E1Base + AccHalfBytes;
static_assert(Out0Base + 16384ULL == Packed0Base);
static_assert(Packed1Base + uint64_t(SlotBytes) <= 65536ULL);
static_assert(RightBase + ViewBytes == Out1Base && Out1Base + 16384ULL == WUbBase);
static_assert(TmpDstBase >= LeftBase + 128ULL && TmpDstBase + 2ULL * AccHalfBytes <= RightBase + 133ULL * 128ULL);
static_assert(WUbBase + 4640ULL <= BUbBase && BUbBase + 1056ULL == PackWUbBase);
static_assert(PackWUbBase + 512ULL == PackBUbBase && PackBUbBase + 224ULL == ShiftMaskLBase);
static_assert(ShiftMaskLBase + 1280ULL <= ShiftMaskRBase && ShiftMaskRBase + 1280ULL <= E2Base);
static_assert(O1Base + AccHalfBytes <= 196608ULL);
static_assert((Center0Base % 512) == 0 && (Center1Base % 512) == 0 && (ViewBytes % 512) == 0);
static_assert((LeftBase % 512) == 0 && (RightBase % 512) == 0);
static_assert((Out0Base % 512) == 0 && (Out1Base % 512) == 0 && (E2Base % 512) == 0 && (O2Base % 512) == 0);
static_assert((E1Base % 512) == 256 && (O1Base % 512) == 256 && (TmpDstBase % 512) == 256);
static_assert((ShiftMaskLBase % 512) == 256 && (ShiftMaskRBase % 512) == 256);
}
__aicore__ inline void ClearCenterGuardRows(uint64_t centerBase)
{
using namespace Fast64Ub;
auto *r = reinterpret_cast<__ubuf__ uint16_t *>(centerBase);
set_mask_norm();
set_vector_mask(0, uint64_t(-1));
vector_dup(r,                uint16_t(0), 1, 1, 1, 8, 0);
vector_dup(r + 133 * Width,  uint16_t(0), 1, 1, 1, 8, 0);
set_vector_mask(uint64_t(-1), uint64_t(-1));
vector_dup(r + 65 * Width,   uint16_t(0), 2, 1, 1, 8, 0);
}
template<bool FastCopy>
__aicore__ inline void LoadCenter1x(__ubuf__ half *centerPtr, __gm__ half *srcPtr,
bool isPair, uint32_t gmStrideBytes)
{
using namespace Fast64Ub;
if (isPair) {
if constexpr (FastCopy) {
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(centerPtr + Width),
reinterpret_cast<__gm__ void *>(srcPtr),
0, uint16_t(2), PlaneBlocks32B, uint16_t(gmStrideBytes >> 5), MidGapBlocks32B);
} else {
copy_gm_to_ubuf_align_b16(centerPtr + Width, srcPtr, 0, uint16_t(2), uint32_t(PlaneBytes),
uint8_t(0), uint8_t(0), gmStrideBytes, uint32_t(MidGapBlocks32B));
}
} else {
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(centerPtr + Width),
reinterpret_cast<__gm__ void *>(srcPtr),
0, uint16_t(1), PlaneBlocks32B, uint16_t(0), uint16_t(0));
}
}
__aicore__ inline void DrainPackMte3(uint32_t &packPending)
{
if (packPending & 1u) WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
if (packPending & 2u) WaitFlag<HardEvent::MTE3_V>(EVENT_ID4);
packPending = 0u;
}
__aicore__ inline void BuildFast64Masks()
{
using namespace Fast64Ub;
auto *sL = reinterpret_cast<__ubuf__ uint16_t *>(ShiftMaskLBase);
auto *sR = reinterpret_cast<__ubuf__ uint16_t *>(ShiftMaskRBase);
auto *leftU16  = reinterpret_cast<__ubuf__ uint16_t *>(LeftBase);
auto *rightU16 = reinterpret_cast<__ubuf__ uint16_t *>(RightBase);
set_mask_norm();
set_vector_mask(uint64_t(-1), uint64_t(-1));
vector_dup(sL, uint16_t(0xFFFF), 5, 1, 1, 8, 0);
vector_dup(sR, uint16_t(0xFFFF), 5, 1, 1, 8, 0);
set_vector_mask(0, uint64_t(-1));
vector_dup(leftU16,               uint16_t(0), 1, 1, 1, 8, 0);
vector_dup(rightU16 + 133 * Width, uint16_t(0), 1, 1, 1, 8, 0);
PipeBarrier<PIPE_V>();
set_vector_mask(0, uint64_t(1));
vector_dup(sL, uint16_t(0x8000), 1, 1, 1, 8, 0);
vector_dup(sR, uint16_t(0xFFFE), 1, 1, 1, 8, 0);
PipeBarrier<PIPE_V>();
}
template<int BiasMode = -1, bool TwoSignal = false>
__aicore__ __attribute__((noinline)) uint32_t PackWeights(
GM_ADDR w, GM_ADDR b, GM_ADDR workspace, uint64_t packet, uint64_t extra)
{
uint32_t mte3PendingMask = 0u;
if ASCEND_IS_AIV {
const int owner = GetBlockIdx() >> 1;
const int sub = GetSubBlockIdx();
const int batch = int(packet & 65535);
const int channels = int((packet >> 16) & 65535);
const int cores = int((packet >> 48) & 255);
const bool hasBias = (BiasMode < 0) ? (((packet >> 56) & 1) != 0) : (BiasMode != 0);
const int maxChannels = int(extra & 65535);
const int aicChannels = int((extra >> 16) & 65535);
const int total = batch * aicChannels;
const int q = total / cores;
const int r = total % cores;
const int begin = owner * q + (owner < r ? owner : r);
const int end = begin + q + (owner < r ? 1 : 0);
if (begin >= end) return 0u;
const int firstChannel = begin / batch;
const int lastChannel = (end - 1) / batch;
const int channelCount = lastChannel - firstChannel + 1;
const int pairCount = (channelCount + 1) >> 1;
auto *packedGmBase = workspace + int64_t(owner) * int64_t(maxChannels) * SlotBytes;
const auto *biasGm = reinterpret_cast<const __gm__ float *>(b);
constexpr uint16_t SlotBlocks32B = uint16_t(SlotBytes / 32);
const int wStartByte = (firstChannel * 18) & ~31;
const int wEndByte = ((lastChannel + 1) * 18 + 31) & ~31;
const int bStartByte = (firstChannel * 4) & ~31;
const int bEndByte = ((lastChannel + 1) * 4 + 31) & ~31;
const bool useUbW = (sub < channelCount) && (channelCount <= 26) &&
(wEndByte <= channels * 18) && (!hasBias || bEndByte <= channels * 4);
if (useUbW) {
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(Fast64Ub::PackWUbBase),
reinterpret_cast<__gm__ void *>(w + wStartByte),
0, uint16_t(1), uint16_t((wEndByte - wStartByte) >> 5), uint16_t(0), uint16_t(0));
if constexpr (BiasMode != 0) {
if (hasBias) {
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(Fast64Ub::PackBUbBase),
reinterpret_cast<__gm__ void *>(b + bStartByte),
0, uint16_t(1), uint16_t((bEndByte - bStartByte) >> 5), uint16_t(0), uint16_t(0));
}
}
SetFlag<HardEvent::MTE2_S>(EVENT_ID3);
}
if (sub < channelCount) {
set_mask_count();
set_vector_mask(0, uint64_t(SlotHalfs));
vector_dup(reinterpret_cast<__ubuf__ uint16_t *>(Fast64Ub::Packed0Base), uint16_t(0), 1, 1, 1, 8, 0);
}
if (useUbW) {
WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
}
const auto *wUbBase = reinterpret_cast<const __ubuf__ uint16_t *>(Fast64Ub::PackWUbBase) +
((firstChannel * 18 - wStartByte) >> 1);
const auto *bUbBase = reinterpret_cast<const __ubuf__ float *>(Fast64Ub::PackBUbBase) +
((firstChannel * 4 - bStartByte) >> 2);
for (int p = 0; p < pairCount; ++p) {
const int rel = 2 * p + sub;
if (rel < channelCount) {
const int pSlot = p & 1;
const uint64_t slotBase = pSlot ? Fast64Ub::Packed1Base : Fast64Ub::Packed0Base;
auto *ptr = reinterpret_cast<__ubuf__ uint16_t *>(slotBase);
auto *biasPtr = reinterpret_cast<__ubuf__ float *>(slotBase + 4608ULL);
if (p >= 2 && (mte3PendingMask & (1u << pSlot))) {
if (pSlot) WaitFlag<HardEvent::MTE3_V>(EVENT_ID4);
else WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
mte3PendingMask &= ~(1u << pSlot);
}
if (p <= 1) {
PipeBarrier<PIPE_V>();
}
float bv = 0.0f;
if (useUbW) {
PackChannelMatrixFromUb(ptr, wUbBase + rel * 9);
if constexpr (BiasMode != 0) {
if (hasBias) bv = bUbBase[rel];
}
} else {
const uint64_t wAddr = reinterpret_cast<uint64_t>(w) + uint64_t(firstChannel + rel) * 18ULL;
const uint64_t wAligned = wAddr & ~7ULL;
const int lead = int((wAddr - wAligned) >> 1);
const auto *wq = reinterpret_cast<const __gm__ uint64_t *>(wAligned);
const uint64_t q0 = wq[0], q1 = wq[1], q2 = wq[2];
if constexpr (BiasMode != 0) {
if (hasBias) bv = biasGm[firstChannel + rel];
}
PackChannelMatrixFrom3Q(ptr, q0, q1, q2, lead);
}
if constexpr (BiasMode != 0) {
if (hasBias) {
set_mask_norm();
set_vector_mask(0, uint64_t(0xFFFFFFFFULL));
vector_dup(biasPtr, bv, 1, 1, 1, 8, 0);
}
}
if (pSlot) {
SetFlag<HardEvent::V_MTE3>(EVENT_ID4);
WaitFlag<HardEvent::V_MTE3>(EVENT_ID4);
} else {
SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
}
copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(packedGmBase + int64_t(rel) * SlotBytes),
reinterpret_cast<__ubuf__ void *>(slotBase),
0, uint16_t(1), SlotBlocks32B, uint16_t(0), uint16_t(0));
if (pSlot) SetFlag<HardEvent::MTE3_V>(EVENT_ID4);
else SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
mte3PendingMask |= (1u << pSlot);
if (p == 0 && sub + 2 < channelCount) {
set_mask_count();
set_vector_mask(0, uint64_t(SlotHalfs));
vector_dup(reinterpret_cast<__ubuf__ uint16_t *>(Fast64Ub::Packed1Base), uint16_t(0), 1, 1, 1, 8, 0);
}
}
if constexpr (TwoSignal) {
if (p == 0) {
CrossCoreSetFlag<2, PIPE_MTE3>(0);
} else if (p == pairCount - 1) {
CrossCoreSetFlag<2, PIPE_MTE3>(1);
}
} else {
CrossCoreSetFlag<2, PIPE_MTE3>(uint16_t(p));
}
}
}
return mte3PendingMask;
}
template<bool FastCopy>
__aicore__ inline half GetWeightHalf(const __ubuf__ half *wUb, const __gm__ half *wGm, int idx)
{
if constexpr (FastCopy) return wUb[idx];
else return wGm[idx];
}
__aicore__ inline int DwMapMixAiv40(int rawBlk, int aivCores)
{
if (aivCores == 40 && rawBlk >= 24 && rawBlk < 40) {
const int t = rawBlk - 24;
return (t & 1) ? (24 + (t >> 1)) : (32 + (t >> 1));
}
return rawBlk;
}
__aicore__ inline void AivFast64PlaneRange(
int block, int n, int aivCores, int startChannel, int totalPlanes,
int& beginPlane, int& endPlane)
{
const int slot = DwMapMixAiv40(block, aivCores);
if ((n & 1) == 0) {
const int totalPairs = totalPlanes >> 1;
const int pq = totalPairs / aivCores;
const int pr = totalPairs % aivCores;
const int pBegin = slot * pq + (slot < pr ? slot : pr);
const int pEnd = pBegin + pq + (slot < pr ? 1 : 0);
beginPlane = startChannel * n + (pBegin << 1);
endPlane = startChannel * n + (pEnd << 1);
} else {
const int q = totalPlanes / aivCores;
const int r = totalPlanes % aivCores;
beginPlane = startChannel * n + slot * q + (slot < r ? slot : r);
endPlane = beginPlane + q + (slot < r ? 1 : 0);
}
}
template<bool HasBias, bool FastCopy, bool PreloadedPrepWB = false>
__aicore__ inline void HalfNativePipeFast64Impl(
GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
int n, int c, int startChannel, int cores)
{
if ASCEND_IS_AIV {
using namespace Fast64Ub;
const int totalPlanes = n * (c - startChannel);
const int block = GetBlockIdx();
int beginPlane = 0, endPlane = 0;
AivFast64PlaneRange(block, n, cores, startChannel, totalPlanes, beginPlane, endPlane);
if (beginPlane >= endPlane) return;
auto *xGm = reinterpret_cast<__gm__ half *>(x);
auto *yGm = reinterpret_cast<__gm__ half *>(y);
const uint32_t gmStrideBytes = uint32_t(int64_t(c - 1) * PlaneBytes);
int planeIdx = beginPlane;
int channel = planeIdx / n;
int batch = planeIdx - channel * n;
const bool firstIsPair = (planeIdx + 1 < endPlane) && (batch + 1 < n);
const bool hasSecondChunk = (planeIdx + (firstIsPair ? 2 : 1) < endPlane);
const int wAlignByte = (channel * 18) & ~31;
const int wLeadHalfs = ((channel * 18) - wAlignByte) >> 1;
const int bAlignByte = (channel * 4) & ~31;
const int bLeadFloats = ((channel * 4) - bAlignByte) >> 2;
if constexpr (PreloadedPrepWB) {
WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
LoadCenter1x<FastCopy>(reinterpret_cast<__ubuf__ half *>(Center0Base),
xGm + (int64_t(batch) * c + channel) * Plane, firstIsPair, gmStrideBytes);
SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
} else {
if constexpr (FastCopy) {
const int lastAivCh = (endPlane - 1) / n;
const int wEndByte = ((lastAivCh + 1) * 18 + 31) & ~31;
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(WUbBase),
reinterpret_cast<__gm__ void *>(w + wAlignByte),
0, uint16_t(1), uint16_t((wEndByte - wAlignByte) >> 5), uint16_t(0), uint16_t(0));
if constexpr (HasBias) {
const int bEndByte = ((lastAivCh + 1) * 4 + 31) & ~31;
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(BUbBase),
reinterpret_cast<__gm__ void *>(b + bAlignByte),
0, uint16_t(1), uint16_t((bEndByte - bAlignByte) >> 5), uint16_t(0), uint16_t(0));
}
SetFlag<HardEvent::MTE2_S>(EVENT_ID3);
}
ClearCenterGuardRows(Center0Base);
SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
LoadCenter1x<FastCopy>(reinterpret_cast<__ubuf__ half *>(Center0Base),
xGm + (int64_t(batch) * c + channel) * Plane, firstIsPair, gmStrideBytes);
SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
BuildFast64Masks();
ClearCenterGuardRows(Center1Base);
SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
}
const __ubuf__ half *wUbCh = reinterpret_cast<const __ubuf__ half *>(WUbBase) + wLeadHalfs;
const __ubuf__ float *bUbCh = reinterpret_cast<const __ubuf__ float *>(BUbBase) + bLeadFloats;
const __gm__ half *wGmCh = reinterpret_cast<const __gm__ half *>(w) + int64_t(channel) * 9;
const __gm__ float *bGmCh = reinterpret_cast<const __gm__ float *>(b) + channel;
if constexpr (FastCopy) {
if constexpr (PreloadedPrepWB) WaitFlag<HardEvent::MTE2_S>(EVENT_ID4);
else WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
}
float initVal = 0.0f;
if constexpr (HasBias) {
if constexpr (FastCopy) initVal = *bUbCh;
else initVal = *bGmCh;
}
auto *leftPtr  = reinterpret_cast<__ubuf__ half *>(LeftBase);
auto *rightPtr = reinterpret_cast<__ubuf__ half *>(RightBase);
auto *maskLPtr = reinterpret_cast<__ubuf__ uint16_t *>(ShiftMaskLBase);
auto *maskRPtr = reinterpret_cast<__ubuf__ uint16_t *>(ShiftMaskRBase);
auto *tmpDst   = reinterpret_cast<__ubuf__ float *>(TmpDstBase);
int slot = 0;
int iter = 0;
while (planeIdx < endPlane) {
const bool curIsPair = (planeIdx + 1 < endPlane) && (batch + 1 < n);
const int step = curIsPair ? 2 : 1;
const int nextPlane = planeIdx + step;
if (nextPlane < endPlane) {
int nb = batch + step;
int nch = channel;
if (nb >= n) {
nb -= n;
++nch;
}
const bool nextIsPair = (nextPlane + 1 < endPlane) && (nb + 1 < n);
if (slot) WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
else WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
LoadCenter1x<FastCopy>(reinterpret_cast<__ubuf__ half *>(slot ? Center0Base : Center1Base),
xGm + (int64_t(nb) * c + nch) * Plane, nextIsPair, gmStrideBytes);
if (slot) SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
else SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
}
float zeroF = 0.0f;
set_mask_norm();
set_vector_mask(0, uint64_t(-1));
if (curIsPair) {
vector_dup(reinterpret_cast<__ubuf__ float *>(E1Base), initVal, uint8_t(132), 1, 1, 8, 0);
vector_dup(reinterpret_cast<__ubuf__ float *>(E2Base), zeroF,   uint8_t(132), 1, 1, 8, 0);
PipeBarrier<PIPE_V>();
vector_dup(reinterpret_cast<__ubuf__ uint16_t *>(rightPtr),               uint16_t(0), 1, 1, 1, 8, 0);
vector_dup(reinterpret_cast<__ubuf__ uint16_t *>(leftPtr + 133 * Width),  uint16_t(0), 1, 1, 1, 8, 0);
} else {
vector_dup(reinterpret_cast<__ubuf__ float *>(E1Base), initVal, uint8_t(32), 1, 1, 8, 0);
vector_dup(reinterpret_cast<__ubuf__ float *>(O1Base), initVal, uint8_t(32), 1, 1, 8, 0);
vector_dup(reinterpret_cast<__ubuf__ float *>(E2Base), zeroF,   uint8_t(32), 1, 1, 8, 0);
vector_dup(reinterpret_cast<__ubuf__ float *>(O2Base), zeroF,   uint8_t(32), 1, 1, 8, 0);
PipeBarrier<PIPE_V>();
vector_dup(reinterpret_cast<__ubuf__ uint16_t *>(rightPtr),               uint16_t(0), 1, 1, 1, 8, 0);
vector_dup(reinterpret_cast<__ubuf__ uint16_t *>(leftPtr + 65 * Width),   uint16_t(0), 1, 1, 1, 8, 0);
vector_dup(reinterpret_cast<__ubuf__ uint16_t *>(rightPtr + 65 * Width),  uint16_t(0), 1, 1, 1, 8, 0);
}
if (slot) WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
else WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
auto *centerPtr = reinterpret_cast<__ubuf__ half *>(slot ? Center1Base : Center0Base);
set_mask_count();
set_vector_mask(0, uint64_t(curIsPair ? (132 * Width + 15) : (Plane + 15)));
vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(leftPtr + Width),
reinterpret_cast<__ubuf__ uint16_t *>(centerPtr + Width - 16),
maskLPtr, uint8_t(1), uint8_t(1), uint8_t(0), uint16_t(8), uint16_t(0));
set_vector_mask(0, uint64_t(curIsPair ? (132 * Width + 1) : (Plane + 1)));
vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(rightPtr + Width),
reinterpret_cast<__ubuf__ uint16_t *>(centerPtr + Width),
maskRPtr, uint8_t(1), uint8_t(1), uint8_t(0), uint16_t(8), uint16_t(0));
PipeBarrier<PIPE_V>();
const uint8_t colRep = curIsPair ? uint8_t(17) : uint8_t(9);
set_mask_norm();
set_vector_mask(uint64_t(0x0001000100010001ULL), uint64_t(0x0001000100010001ULL));
vector_dup(reinterpret_cast<__ubuf__ uint16_t *>(leftPtr), uint16_t(0), colRep, 4, 1, 32, 0);
set_vector_mask(uint64_t(0x8000800080008000ULL), uint64_t(0x8000800080008000ULL));
vector_dup(reinterpret_cast<__ubuf__ uint16_t *>(rightPtr + 48), uint16_t(0), colRep, 4, 1, 32, 0);
PipeBarrier<PIPE_V>();
const uint8_t vRep = curIsPair ? uint8_t(66) : uint8_t(32);
#define DW_GET_W(idx) GetWeightHalf<FastCopy>(wUbCh, wGmCh, (idx))
set_vector_mask(0, uint64_t(-1));
{
half c1 = DW_GET_W(1), c4 = DW_GET_W(4), c7 = DW_GET_W(7);
vaxpy(reinterpret_cast<__ubuf__ float *>(E1Base), centerPtr + 0 * Width, c1, vRep, 1, 1, 8, 8);
vaxpy(reinterpret_cast<__ubuf__ float *>(E2Base), centerPtr + 2 * Width, c7, vRep, 1, 1, 8, 8);
vaxpy(reinterpret_cast<__ubuf__ float *>(O1Base), centerPtr + 1 * Width, c1, vRep, 1, 1, 8, 8);
vaxpy(reinterpret_cast<__ubuf__ float *>(O2Base), centerPtr + 2 * Width, c4, vRep, 1, 1, 8, 8);
PipeBarrier<PIPE_V>();
vaxpy(reinterpret_cast<__ubuf__ float *>(E1Base), centerPtr + 1 * Width, c4, vRep, 1, 1, 8, 8);
vaxpy(reinterpret_cast<__ubuf__ float *>(O2Base), centerPtr + 3 * Width, c7, vRep, 1, 1, 8, 8);
PipeBarrier<PIPE_V>();
if (slot) SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
else SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
}
{
half c0 = DW_GET_W(0), c3 = DW_GET_W(3), c6 = DW_GET_W(6), c2 = DW_GET_W(2);
vaxpy(reinterpret_cast<__ubuf__ float *>(E1Base), leftPtr + 0 * Width, c0, vRep, 1, 1, 8, 8);
vaxpy(reinterpret_cast<__ubuf__ float *>(E2Base), leftPtr + 2 * Width, c6, vRep, 1, 1, 8, 8);
vaxpy(reinterpret_cast<__ubuf__ float *>(O1Base), leftPtr + 1 * Width, c0, vRep, 1, 1, 8, 8);
vaxpy(reinterpret_cast<__ubuf__ float *>(O2Base), leftPtr + 2 * Width, c3, vRep, 1, 1, 8, 8);
PipeBarrier<PIPE_V>();
half c8 = DW_GET_W(8);
vaxpy(reinterpret_cast<__ubuf__ float *>(E1Base), leftPtr  + 1 * Width, c3, vRep, 1, 1, 8, 8);
vaxpy(reinterpret_cast<__ubuf__ float *>(O2Base), leftPtr  + 3 * Width, c6, vRep, 1, 1, 8, 8);
vaxpy(reinterpret_cast<__ubuf__ float *>(E2Base), rightPtr + 2 * Width, c8, vRep, 1, 1, 8, 8);
vaxpy(reinterpret_cast<__ubuf__ float *>(O1Base), rightPtr + 1 * Width, c2, vRep, 1, 1, 8, 8);
PipeBarrier<PIPE_V>();
half c5 = DW_GET_W(5);
vaxpy(reinterpret_cast<__ubuf__ float *>(E1Base), rightPtr + 0 * Width, c2, vRep, 1, 1, 8, 8);
vaxpy(reinterpret_cast<__ubuf__ float *>(O2Base), rightPtr + 2 * Width, c5, vRep, 1, 1, 8, 8);
PipeBarrier<PIPE_V>();
vaxpy(reinterpret_cast<__ubuf__ float *>(E1Base), rightPtr + 1 * Width, c5, vRep, 1, 1, 8, 8);
vaxpy(reinterpret_cast<__ubuf__ float *>(O2Base), rightPtr + 3 * Width, c8, vRep, 1, 1, 8, 8);
}
#undef DW_GET_W
PipeBarrier<PIPE_V>();
if (curIsPair) {
vadd(tmpDst, reinterpret_cast<__ubuf__ float *>(E1Base),
reinterpret_cast<__ubuf__ float *>(E2Base), uint8_t(132), 1, 1, 1, 8, 8, 8);
} else {
vadd(tmpDst, reinterpret_cast<__ubuf__ float *>(E1Base),
reinterpret_cast<__ubuf__ float *>(E2Base), uint8_t(32), 1, 1, 1, 8, 8, 8);
vadd(tmpDst + PairHalfRows * Width, reinterpret_cast<__ubuf__ float *>(O1Base),
reinterpret_cast<__ubuf__ float *>(O2Base), uint8_t(32), 1, 1, 1, 8, 8, 8);
}
PipeBarrier<PIPE_V>();
if (iter >= 2) {
if (slot) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
}
auto *outPtr = reinterpret_cast<__ubuf__ half *>(slot ? Out1Base : Out0Base);
vconv_f322f16r(outPtr,         tmpDst,                        uint8_t(32), 1, 1, 8, 8);
vconv_f322f16r(outPtr + Width, tmpDst + PairHalfRows * Width, uint8_t(32), 1, 1, 8, 8);
if (curIsPair) {
vconv_f322f16r(outPtr + Plane,         tmpDst + 34 * Width,                  uint8_t(32), 1, 1, 8, 8);
vconv_f322f16r(outPtr + Plane + Width, tmpDst + (PairHalfRows + 34) * Width, uint8_t(32), 1, 1, 8, 8);
}
SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
auto *dstGm = yGm + (int64_t(batch) * c + channel) * Plane;
if (curIsPair) {
if constexpr (FastCopy) {
copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(dstGm),
reinterpret_cast<__ubuf__ void *>(outPtr),
0, uint16_t(2), PlaneBlocks32B, uint16_t(0), uint16_t(gmStrideBytes >> 5));
} else {
copy_ubuf_to_gm_align_b16(dstGm, outPtr, 0, uint16_t(2), uint32_t(PlaneBytes),
uint8_t(0), uint8_t(0), uint32_t(0), gmStrideBytes);
}
} else {
copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(dstGm),
reinterpret_cast<__ubuf__ void *>(outPtr),
0, uint16_t(1), PlaneBlocks32B, uint16_t(0), uint16_t(0));
}
if (slot) SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
planeIdx = nextPlane;
if (planeIdx < endPlane) {
batch += step;
if (batch >= n) {
batch -= n;
++channel;
if constexpr (FastCopy) {
wUbCh += 9;
if constexpr (HasBias) { ++bUbCh; initVal = *bUbCh; }
} else {
wGmCh += 9;
if constexpr (HasBias) { ++bGmCh; initVal = *bGmCh; }
}
}
}
slot ^= 1;
++iter;
}
set_mask_norm();
set_vector_mask(uint64_t(-1), uint64_t(-1));
WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
if (hasSecondChunk) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
}
}
template<bool HasBias>
__aicore__ inline void LaunchAivFast64WBPreload(
GM_ADDR w, GM_ADDR b,
int block, int batch, int aivCores, int aicChannels, int aivTotal)
{
if ASCEND_IS_AIV {
using namespace Fast64Ub;
int aBegin = 0, aEnd = 0;
AivFast64PlaneRange(block, batch, aivCores, aicChannels, aivTotal, aBegin, aEnd);
if (aBegin >= aEnd) return;
const int firstAivCh = aBegin / batch;
const int lastAivCh = (aEnd - 1) / batch;
const int awStart = (firstAivCh * 18) & ~31;
const int awEnd = ((lastAivCh + 1) * 18 + 31) & ~31;
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(WUbBase),
reinterpret_cast<__gm__ void *>(w + awStart),
0, uint16_t(1), uint16_t((awEnd - awStart) >> 5), uint16_t(0), uint16_t(0));
if constexpr (HasBias) {
const int abStart = (firstAivCh * 4) & ~31;
const int abEnd = ((lastAivCh + 1) * 4 + 31) & ~31;
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(BUbBase),
reinterpret_cast<__gm__ void *>(b + abStart),
0, uint16_t(1), uint16_t((abEnd - abStart) >> 5), uint16_t(0), uint16_t(0));
}
SetFlag<HardEvent::MTE2_S>(EVENT_ID4);
}
}
template<bool HasBias>
__aicore__ inline uint32_t PackWeightsFast64Inline(
GM_ADDR w, GM_ADDR b, GM_ADDR workspace,
int batch, int channels, int cores, int maxChannels, int aicChannels)
{
uint32_t mte3PendingMask = 0u;
if ASCEND_IS_AIV {
using namespace Fast64Ub;
const int block = GetBlockIdx();
const int owner = block >> 1;
const int sub = GetSubBlockIdx();
const int total = batch * aicChannels;
const int q = total / cores;
const int r = total % cores;
const int begin = owner * q + (owner < r ? owner : r);
const int end = begin + q + (owner < r ? 1 : 0);
const int aivCores = cores * 2;
const int aivTotal = batch * (channels - aicChannels);
const int mappedSlot = DwMapMixAiv40(block, aivCores);
const bool hasAiv = ((batch & 1) == 0) ? (mappedSlot < (aivTotal >> 1)) : (mappedSlot < aivTotal);
if (begin >= end) {
if (hasAiv) {
ClearCenterGuardRows(Center0Base);
SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
ClearCenterGuardRows(Center1Base);
SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
BuildFast64Masks();
LaunchAivFast64WBPreload<HasBias>(w, b, block, batch, aivCores, aicChannels, aivTotal);
}
return 0u;
}
const int firstChannel = begin / batch;
const int lastChannel = (end - 1) / batch;
const int firstBatch = begin - firstChannel * batch;
const int lastBatch = (end - 1) - lastChannel * batch;
const int channelCount = lastChannel - firstChannel + 1;
const int pairCount = (channelCount + 1) >> 1;
const bool wideFast = (firstBatch == 0 && lastBatch == batch - 1 &&
                       batch >= 2 && batch <= 12 && channelCount <= 24);
const bool useFourSig = wideFast && (channelCount > 6);
const bool useThreeSig = wideFast && (channelCount > 4) && !useFourSig;
auto *packedGmBase = workspace + int64_t(owner) * int64_t(maxChannels) * SlotBytes;
constexpr uint16_t SlotBlocks32B = uint16_t(SlotBytes / 32);
const int wStartByte = (firstChannel * 18) & ~31;
const int wEndByte = ((lastChannel + 1) * 18 + 31) & ~31;
const int bStartByte = (firstChannel * 4) & ~31;
const int bEndByte = ((lastChannel + 1) * 4 + 31) & ~31;
int wLeadHalfs = 0;
int bLeadFloats = 0;
// v107d C12/C14: UB-cached PackWUbBase + overlapped AIV guard/mask build during MTE2_S flight
// + 3-stage signaling (id0 after p=0, id1 after p=1, id2 after last pair) + 64-float bias dup for 1-call BT load!
if (sub < channelCount) {
if (wEndByte <= channels * 18) {
wLeadHalfs = (firstChannel * 18 - wStartByte) >> 1;
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(PackWUbBase),
reinterpret_cast<__gm__ void *>(w + wStartByte),
0, uint16_t(1), uint16_t((wEndByte - wStartByte) >> 5), uint16_t(0), uint16_t(0));
} else {
copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ half *>(PackWUbBase),
reinterpret_cast<__gm__ half *>(w) + firstChannel * 9,
0, uint16_t(1), uint32_t(channelCount * 18), 0, 0, 0, 0);
}
if constexpr (HasBias) {
if (bEndByte <= channels * 4) {
bLeadFloats = (firstChannel * 4 - bStartByte) >> 2;
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(PackBUbBase),
reinterpret_cast<__gm__ void *>(b + bStartByte),
0, uint16_t(1), uint16_t((bEndByte - bStartByte) >> 5), uint16_t(0), uint16_t(0));
} else {
copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ half *>(PackBUbBase),
reinterpret_cast<__gm__ half *>(reinterpret_cast<__gm__ float *>(b) + firstChannel),
0, uint16_t(1), uint32_t(channelCount * 4), 0, 0, 0, 0);
}
}
SetFlag<HardEvent::MTE2_S>(EVENT_ID3);
set_mask_count();
set_vector_mask(0, uint64_t(SlotHalfs));
vector_dup(reinterpret_cast<__ubuf__ uint16_t *>(Packed0Base), uint16_t(0), 1, 1, 1, 8, 0);
if (hasAiv) {
ClearCenterGuardRows(Center0Base);
SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
ClearCenterGuardRows(Center1Base);
SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
BuildFast64Masks();
}
WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
} else if (hasAiv) {
ClearCenterGuardRows(Center0Base);
SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
ClearCenterGuardRows(Center1Base);
SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
BuildFast64Masks();
}
const auto *wUbBase = reinterpret_cast<const __ubuf__ uint16_t *>(PackWUbBase) + wLeadHalfs;
const auto *bUbBase = reinterpret_cast<const __ubuf__ float *>(PackBUbBase) + bLeadFloats;
for (int p = 0; p < pairCount; ++p) {
const int rel = 2 * p + sub;
if (rel < channelCount) {
const int pSlot = p & 1;
const uint64_t slotBase = pSlot ? Packed1Base : Packed0Base;
auto *ptr = reinterpret_cast<__ubuf__ uint16_t *>(slotBase);
auto *biasPtr = reinterpret_cast<__ubuf__ float *>(slotBase + 4608ULL);
if (p >= 2 && (mte3PendingMask & (1u << pSlot))) {
if (pSlot) WaitFlag<HardEvent::MTE3_V>(EVENT_ID4);
else WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
mte3PendingMask &= ~(1u << pSlot);
}
if (p <= 1) {
PipeBarrier<PIPE_V>();
}
PackChannelMatrixFromUb(ptr, wUbBase + rel * 9);
if constexpr (HasBias) {
float bv = bUbBase[rel];
set_mask_norm();
set_vector_mask(0, uint64_t(0xFFFFFFFFULL));
vector_dup(biasPtr, bv, 1, 1, 1, 8, 0);
}
if (pSlot) {
SetFlag<HardEvent::V_MTE3>(EVENT_ID4);
WaitFlag<HardEvent::V_MTE3>(EVENT_ID4);
} else {
SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
}
copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(packedGmBase + int64_t(rel) * SlotBytes),
reinterpret_cast<__ubuf__ void *>(slotBase),
0, uint16_t(1), SlotBlocks32B, uint16_t(0), uint16_t(0));
if (pSlot) SetFlag<HardEvent::MTE3_V>(EVENT_ID4);
else SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
mte3PendingMask |= (1u << pSlot);
if (p == 0 && sub + 2 < channelCount) {
set_mask_count();
set_vector_mask(0, uint64_t(SlotHalfs));
vector_dup(reinterpret_cast<__ubuf__ uint16_t *>(Packed1Base), uint16_t(0), 1, 1, 1, 8, 0);
}
}
if (p == 0) {
CrossCoreSetFlag<2, PIPE_MTE3>(0);
} else if ((useThreeSig || useFourSig) && p == 1) {
CrossCoreSetFlag<2, PIPE_MTE3>(1);
} else if (useFourSig && p == 2) {
CrossCoreSetFlag<2, PIPE_MTE3>(2);
} else if (p == pairCount - 1) {
if (useFourSig) CrossCoreSetFlag<2, PIPE_MTE3>(3);
else if (useThreeSig) CrossCoreSetFlag<2, PIPE_MTE3>(2);
else CrossCoreSetFlag<2, PIPE_MTE3>(1);
}
if (p == pairCount - 1 && hasAiv) {
LaunchAivFast64WBPreload<HasBias>(w, b, block, batch, aivCores, aicChannels, aivTotal);
}
}
}
return mte3PendingMask;
}
static __aicore__ inline void PadPlaneB32Gather(
uint64_t padBase, uint64_t rawBase, uint64_t gatherIdxBase, uint64_t shiftMaskBase, uint64_t colMaskBase,
int h, int wDim, int plane, uint8_t gatherRepeats)
{
if ASCEND_IS_AIV {
if (wDim & 1) {
set_mask_count();
set_vector_mask(0, uint64_t(plane + 1));
vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(rawBase + 12032ULL),
reinterpret_cast<__ubuf__ uint16_t *>(rawBase),
reinterpret_cast<__ubuf__ uint16_t *>(shiftMaskBase),
uint8_t(1), uint8_t(1), uint8_t(0), uint16_t(8), uint16_t(0));
PipeBarrier<PIPE_V>();
}
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
vgather(reinterpret_cast<__ubuf__ uint32_t *>(padBase),
reinterpret_cast<__ubuf__ uint32_t *>(gatherIdxBase),
uint32_t(rawBase), uint16_t(8), gatherRepeats);
if (wDim & 1) {
PipeBarrier<PIPE_V>();
set_vector_mask(~uint64_t(0), ~uint64_t(0));
vand(reinterpret_cast<__ubuf__ uint16_t *>(padBase),
reinterpret_cast<__ubuf__ uint16_t *>(padBase),
reinterpret_cast<__ubuf__ uint16_t *>(colMaskBase),
uint8_t((h + 1) >> 1), 1, 1, 1, 8, 8, 8);
}
}
}
static __aicore__ inline void PadPlaneB32GatherHalf(
uint64_t padBase, uint64_t rawBase, uint64_t gatherIdxBase, uint64_t shiftMaskBase, uint64_t colMaskBase,
int h, int wDim, int plane, int halfM, int sub)
{
if ASCEND_IS_AIV {
if (wDim & 1) {
set_mask_count();
if (sub == 0) {
int cnt0 = halfM * wDim + 1;
if (cnt0 > plane + 1) cnt0 = plane + 1;
set_vector_mask(0, uint64_t(cnt0));
vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(rawBase + 12032ULL),
reinterpret_cast<__ubuf__ uint16_t *>(rawBase),
reinterpret_cast<__ubuf__ uint16_t *>(shiftMaskBase),
uint8_t(1), uint8_t(1), uint8_t(0), uint16_t(8), uint16_t(0));
} else {
const int startElem = (halfM * wDim) & ~15;
if (startElem < plane) {
set_vector_mask(0, uint64_t(plane - startElem + 1));
vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(rawBase + 12032ULL) + startElem,
reinterpret_cast<__ubuf__ uint16_t *>(rawBase) + startElem,
reinterpret_cast<__ubuf__ uint16_t *>(shiftMaskBase),
uint8_t(1), uint8_t(1), uint8_t(0), uint16_t(8), uint16_t(0));
}
}
PipeBarrier<PIPE_V>();
}
const int validRows = sub ? (h > halfM ? (h - halfM) : 0) : (h < halfM ? h : halfM);
const uint8_t validRep = uint8_t((validRows + 1) >> 1);
const uint64_t idxOff = sub ? (uint64_t(halfM) * 128ULL) : 0ULL;
set_mask_norm();
if (validRep > 0) {
set_vector_mask(0, ~uint64_t(0));
vgather(reinterpret_cast<__ubuf__ uint32_t *>(padBase),
reinterpret_cast<__ubuf__ uint32_t *>(gatherIdxBase + idxOff),
uint32_t(rawBase), uint16_t(8), validRep);
if (wDim & 1) {
PipeBarrier<PIPE_V>();
set_vector_mask(~uint64_t(0), ~uint64_t(0));
vand(reinterpret_cast<__ubuf__ uint16_t *>(padBase),
reinterpret_cast<__ubuf__ uint16_t *>(padBase),
reinterpret_cast<__ubuf__ uint16_t *>(colMaskBase),
validRep, 1, 1, 1, 8, 8, 8);
}
}
const int tailRows = halfM - int(validRep) * 2;
if (tailRows > 0) {
PipeBarrier<PIPE_V>();
set_vector_mask(uint64_t(-1), uint64_t(-1));
vector_dup(reinterpret_cast<__ubuf__ uint16_t *>(padBase) + int(validRep) * 128,
uint16_t(0), uint8_t(tailRows >> 1), 1, 1, 8, 0);
}
}
}
__aicore__ inline int DwMapOwner20(int rawOwner, int cores)
{
if (cores != 20) return rawOwner;
if (rawOwner >= 1 && rawOwner <= 3) return 15 + rawOwner;
if (rawOwner >= 16 && rawOwner <= 18) return rawOwner - 15;
return rawOwner;
}
template<bool HasBias>
__aicore__ inline void VectorSideWideGeneral(
GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR workspace, GM_ADDR masksGm,
int batch, int channels, int h, int wDim, int cores, int maxChannels, int aicChannels)
{
if ASCEND_IS_AIV {
using namespace Fast64Ub;
(void)y;
const int block = GetBlockIdx();
const int owner = DwMapOwner20(block >> 1, cores);
const int sub = GetSubBlockIdx();
const int total = batch * aicChannels;
const int q = total / cores;
const int r = total % cores;
const int begin = owner * q + (owner < r ? owner : r);
const int end = begin + q + (owner < r ? 1 : 0);
const int totalOwned = end - begin;
if (totalOwned <= 0) return;
const int maxPlanes = (total + cores - 1) / cores;
const int mPad = (h + 15) & ~15;
const int plane = h * wDim;
const uint32_t planeBytes = uint32_t(plane * 2);
const int zeroElem = (plane + 15) & ~15;
const int firstChannel = begin / batch;
const int lastChannel = (end - 1) / batch;
const int channelCount = lastChannel - firstChannel + 1;
const int pairCount = (channelCount + 1) >> 1;
const bool splitFirst = ((totalOwned & 1) == 1 && totalOwned >= 5 && mPad >= 16);
const int lastWave = splitFirst ? (totalOwned >> 1) : ((totalOwned - 1) >> 1);
const int halfM = mPad >> 1;
auto *packedGmBase = workspace + int64_t(owner) * int64_t(maxChannels) * SlotBytes;
const int64_t wsPadPoolOff = (int64_t(cores) * int64_t(maxChannels) * SlotBytes + 511LL) & ~511LL;
auto *wsPadCore = reinterpret_cast<__gm__ half *>(workspace + wsPadPoolOff) +
int64_t(owner) * int64_t(maxPlanes) * int64_t(mPad) * 64LL;
auto *xPtr = reinterpret_cast<__gm__ half *>(x);
constexpr uint64_t PadBuf0       = 0ULL;
constexpr uint64_t PadBuf1       = 16384ULL;
constexpr uint64_t RawBuf0       = 65792ULL;
constexpr uint64_t RawBuf1       = 90368ULL;
constexpr uint64_t ShiftMaskBase = 114816ULL;
constexpr uint64_t GatherIdxBase = 131200ULL;
constexpr uint64_t ColMaskBase   = 141568ULL; // Slab 2, %512==256 (40*256B=10240B, != PadBuf0/1 %512==0 -> 0% conflict!)
constexpr uint16_t SlotBlocks32B = uint16_t(SlotBytes / 32);
const uint16_t padBlocks32B = uint16_t(mPad * 4);
const uint8_t gatherRepeats = uint8_t((h + 1) >> 1);
const uint64_t padColMask = (wDim < 64) ? (~((uint64_t(1) << wDim) - 1ULL)) : 0ULL;
const int gCopy = block % 6;
auto *gatherGmBase = masksGm + size_t(1024 + gCopy * 2560) * sizeof(uint32_t);

// v107b C10: UB-cached PackWUbBase (zero 40-core scalar GM DCache storm) + deferred p>=1 weight pack after Wave 1
//          + per-wave 2-plane CrossCoreSetFlag (0..6) eliminating 4-plane batching bubbles on id2/id3!
int wLeadHalfs = 0;
int bLeadFloats = 0;
if (sub < channelCount) {
const int wStartByte = (firstChannel * 18) & ~31;
const int wEndByte = ((lastChannel + 1) * 18 + 31) & ~31;
if (wEndByte <= channels * 18) {
wLeadHalfs = (firstChannel * 18 - wStartByte) >> 1;
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(PackWUbBase),
reinterpret_cast<__gm__ void *>(w + wStartByte),
0, uint16_t(1), uint16_t((wEndByte - wStartByte) >> 5), uint16_t(0), uint16_t(0));
} else {
copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ half *>(PackWUbBase),
reinterpret_cast<__gm__ half *>(w) + firstChannel * 9,
0, uint16_t(1), uint32_t(channelCount * 18), 0, 0, 0, 0);
}
if constexpr (HasBias) {
const int bStartByte = (firstChannel * 4) & ~31;
const int bEndByte = ((lastChannel + 1) * 4 + 31) & ~31;
if (bEndByte <= channels * 4) {
bLeadFloats = (firstChannel * 4 - bStartByte) >> 2;
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(PackBUbBase),
reinterpret_cast<__gm__ void *>(b + bStartByte),
0, uint16_t(1), uint16_t((bEndByte - bStartByte) >> 5), uint16_t(0), uint16_t(0));
} else {
copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ half *>(PackBUbBase),
reinterpret_cast<__gm__ half *>(reinterpret_cast<__gm__ float *>(b) + firstChannel),
0, uint16_t(1), uint32_t(channelCount * 4), 0, 0, 0, 0);
}
}
SetFlag<HardEvent::MTE2_S>(EVENT_ID3);
}

set_mov_pad_val(uint64_t(0));
if (splitFirst) {
// Wave 0: split Plane 0 across sub=0 and sub=1 (HALF RawBuf0 + HALF GatherIdxBase before EV0!)
const int t0 = begin;
const int ch0 = t0 / batch;
const int b0 = t0 - ch0 * batch;
const int64_t p0Base = (int64_t(b0) * channels + ch0) * plane;
if (sub == 0) {
int cnt0 = halfM * wDim + (wDim & 1);
if (cnt0 > plane) cnt0 = plane;
copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ half *>(RawBuf0),
xPtr + p0Base, 0, uint16_t(1), uint32_t(cnt0 * 2),
0, uint8_t((-cnt0) & 15), 0, 0);
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(GatherIdxBase),
reinterpret_cast<__gm__ void *>(gatherGmBase),
0, uint16_t(1), uint16_t(halfM * 4), uint16_t(0), uint16_t(0));
} else {
const int startElem = (halfM * wDim) & ~15;
if (startElem < plane) {
const int remHalfs = plane - startElem;
copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ half *>(RawBuf0) + startElem,
xPtr + p0Base + startElem, 0, uint16_t(1), uint32_t(remHalfs * 2),
0, uint8_t((-remHalfs) & 15), 0, 0);
}
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(GatherIdxBase + uint64_t(halfM) * 128ULL),
reinterpret_cast<__gm__ void *>(gatherGmBase + size_t(halfM) * 128),
0, uint16_t(1), uint16_t(halfM * 4), uint16_t(0), uint16_t(0));
}
SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
// Queue other half of GatherIdxBase + Wave 1 RawBuf1 behind EV0 (arrives before EV1!)
const uint64_t otherOff = sub ? 0ULL : (uint64_t(halfM) * 128ULL);
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(GatherIdxBase + otherOff),
reinterpret_cast<__gm__ void *>(gatherGmBase + size_t(otherOff)),
0, uint16_t(1), uint16_t(halfM * 4), uint16_t(0), uint16_t(0));
const int t1 = begin + 1 + sub;
const int ch1 = t1 / batch;
const int b1 = t1 - ch1 * batch;
copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ half *>(RawBuf1),
xPtr + (int64_t(b1) * channels + ch1) * plane,
0, uint16_t(1), planeBytes, 0, 0, 0, 0);
SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
} else {
if (sub < totalOwned) {
const int t0 = begin + sub;
const int ch0 = t0 / batch;
const int b0 = t0 - ch0 * batch;
copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ half *>(RawBuf0),
xPtr + (int64_t(b0) * channels + ch0) * plane,
0, uint16_t(1), planeBytes, 0, 0, 0, 0);
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(GatherIdxBase),
reinterpret_cast<__gm__ void *>(gatherGmBase),
0, uint16_t(1), uint16_t(mPad * 4), uint16_t(0), uint16_t(0));
SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
}
if (lastWave >= 1 && (2 + sub) < totalOwned) {
const int t1 = begin + 2 + sub;
const int ch1 = t1 / batch;
const int b1 = t1 - ch1 * batch;
copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ half *>(RawBuf1),
xPtr + (int64_t(b1) * channels + ch1) * plane,
0, uint16_t(1), planeBytes, 0, 0, 0, 0);
SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
}
}

set_mask_count();
set_vector_mask(0, uint64_t(16));
vector_dup(reinterpret_cast<__ubuf__ uint16_t *>(RawBuf0) + zeroElem, uint16_t(0), 1, 1, 1, 8, 0);
vector_dup(reinterpret_cast<__ubuf__ uint16_t *>(RawBuf1) + zeroElem, uint16_t(0), 1, 1, 1, 8, 0);
if (int(gatherRepeats) * 2 < mPad) {
const uint64_t tailHalfs = uint64_t((mPad - int(gatherRepeats) * 2) * 64);
set_vector_mask(0, tailHalfs);
vector_dup(reinterpret_cast<__ubuf__ uint16_t *>(PadBuf0) + int(gatherRepeats) * 128, uint16_t(0), 1, 1, 1, 8, 0);
vector_dup(reinterpret_cast<__ubuf__ uint16_t *>(PadBuf1) + int(gatherRepeats) * 128, uint16_t(0), 1, 1, 1, 8, 0);
}
if (wDim & 1) {
const uint8_t colMaskReps = uint8_t(mPad >> 1);
set_mask_norm();
set_vector_mask(0, ~uint64_t(0));
vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(ShiftMaskBase), ~uint32_t(0), uint8_t(3), 1, 1, 8, 0);
set_vector_mask(~uint64_t(0), ~uint64_t(0));
auto *cm = reinterpret_cast<__ubuf__ uint16_t *>(ColMaskBase);
vector_dup(cm, uint16_t(0xFFFFu), colMaskReps, 1, 1, 8, 0);
PipeBarrier<PIPE_V>();
set_vector_mask(0, uint64_t(1));
vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(ShiftMaskBase), uint32_t(0xFFFFFFFEu), 1, 1, 1, 8, 0);
set_vector_mask(padColMask, padColMask);
vector_dup(cm, uint16_t(0), colMaskReps, 1, 1, 8, 0);
}
if (sub < channelCount) {
set_mask_count();
set_vector_mask(0, uint64_t(SlotHalfs));
vector_dup(reinterpret_cast<__ubuf__ uint16_t *>(Packed0Base), uint16_t(0), 1, 1, 1, 8, 0);
}
PipeBarrier<PIPE_V>();

const auto *wUbBase = reinterpret_cast<const __ubuf__ uint16_t *>(PackWUbBase) + wLeadHalfs;
const auto *bUbBase = reinterpret_cast<const __ubuf__ float *>(PackBUbBase) + bLeadFloats;
uint32_t mte3PendingMask = 0u;
bool ranSlot[2] = {false, false};
const int flag1Wave = (lastWave < 2) ? lastWave : 2;
const int flag2Wave = (lastWave < 4) ? lastWave : 4;
const int sfFlag2Wave = (lastWave < 3) ? lastWave : 3;
const int sfFlag3Wave = (lastWave < 5) ? lastWave : 5;

// Overlap pair-0 weight packing + MTE3 inside Wave 0 MTE2 flight!
if (sub < channelCount) {
WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
auto *ptr = reinterpret_cast<__ubuf__ uint16_t *>(Packed0Base);
auto *biasPtr = reinterpret_cast<__ubuf__ float *>(Packed0Base + 4608ULL);
PackChannelMatrixFromUb(ptr, wUbBase + sub * 9);
if constexpr (HasBias) {
float bv = bUbBase[sub];
set_mask_norm();
set_vector_mask(0, uint64_t(0xFFFFFFFFULL));
vector_dup(biasPtr, bv, 1, 1, 1, 8, 0);
}
SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(packedGmBase + int64_t(sub) * SlotBytes),
reinterpret_cast<__ubuf__ void *>(Packed0Base),
0, uint16_t(1), SlotBlocks32B, uint16_t(0), uint16_t(0));
SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
mte3PendingMask |= 1u;
}

constexpr bool deferWeightRest = false;
#pragma nounroll
for (int wave = 0; wave <= lastWave; ++wave) {
const int padSlot = wave & 1;
const bool isSplit = (splitFirst && wave == 0);
const int curIdx = isSplit ? 0 : (splitFirst ? (2 * wave - 1 + sub) : (2 * wave + sub));
if (curIdx < totalOwned) {
if (padSlot) WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
else WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
if (ranSlot[padSlot]) {
if (padSlot) WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
else WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
}
const uint64_t padBase = padSlot ? PadBuf1 : PadBuf0;
const uint64_t rawBase = padSlot ? RawBuf1 : RawBuf0;
if (isSplit) {
PadPlaneB32GatherHalf(padBase, rawBase, GatherIdxBase, ShiftMaskBase, ColMaskBase, h, wDim, plane, halfM, sub);
} else {
PadPlaneB32Gather(padBase, rawBase, GatherIdxBase, ShiftMaskBase, ColMaskBase, h, wDim, plane, gatherRepeats);
}
if (padSlot) SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
else SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
if (wave + 2 <= lastWave) {
const int prefIdx = splitFirst ? (2 * (wave + 2) - 1 + sub) : (2 * (wave + 2) + sub);
if (prefIdx < totalOwned) {
if (padSlot) WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
else WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
const int tn = begin + prefIdx;
const int chn = tn / batch;
const int bn = tn - chn * batch;
copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ half *>(rawBase),
xPtr + (int64_t(bn) * channels + chn) * plane,
0, uint16_t(1), planeBytes, 0, 0, 0, 0);
if (padSlot) SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
else SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
}
}
WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
const int64_t wsOff = isSplit
? (int64_t(sub ? halfM : 0) * 64)
: (int64_t(curIdx) * mPad * 64);
const uint16_t outBlocks = isSplit ? uint16_t(halfM * 4) : padBlocks32B;
copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(wsPadCore + wsOff),
reinterpret_cast<__ubuf__ void *>(padBase),
0, uint16_t(1), outBlocks, uint16_t(0), uint16_t(0));
if (padSlot) SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
else SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
ranSlot[padSlot] = true;
}
if (wave == 0) {
CrossCoreSetFlag<2, PIPE_MTE3>(0);
} else if (splitFirst) {
if (wave == 1) {
CrossCoreSetFlag<2, PIPE_MTE3>(1);
}
if (totalOwned > 3 && wave == sfFlag2Wave) {
CrossCoreSetFlag<2, PIPE_MTE3>(2);
}
if (totalOwned > 7 && wave == sfFlag3Wave) {
CrossCoreSetFlag<2, PIPE_MTE3>(3);
}
if (totalOwned > 11 && wave == lastWave) {
CrossCoreSetFlag<2, PIPE_MTE3>(4);
}
} else {
if (totalOwned > 2 && wave == flag1Wave) {
CrossCoreSetFlag<2, PIPE_MTE3>(1);
}
if (totalOwned > 6 && wave == flag2Wave) {
CrossCoreSetFlag<2, PIPE_MTE3>(2);
}
if (totalOwned > 10 && wave == lastWave) {
CrossCoreSetFlag<2, PIPE_MTE3>(3);
}
}
if (wave == (deferWeightRest ? 1 : 0)) {
if (sub + 2 < channelCount) {
set_mask_count();
set_vector_mask(0, uint64_t(SlotHalfs));
vector_dup(reinterpret_cast<__ubuf__ uint16_t *>(Packed1Base), uint16_t(0), 1, 1, 1, 8, 0);
PipeBarrier<PIPE_V>();
}
#pragma nounroll
for (int p = 1; p < pairCount; ++p) {
const int rel = 2 * p + sub;
if (rel < channelCount) {
const int pSlot = p & 1;
const uint64_t slotBase = pSlot ? Packed1Base : Packed0Base;
auto *ptr = reinterpret_cast<__ubuf__ uint16_t *>(slotBase);
auto *biasPtr = reinterpret_cast<__ubuf__ float *>(slotBase + 4608ULL);
if (p >= 2 && (mte3PendingMask & (1u << pSlot))) {
if (pSlot) WaitFlag<HardEvent::MTE3_V>(EVENT_ID4);
else WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
mte3PendingMask &= ~(1u << pSlot);
}
PackChannelMatrixFromUb(ptr, wUbBase + rel * 9);
if constexpr (HasBias) {
float bv = bUbBase[rel];
set_mask_norm();
set_vector_mask(0, uint64_t(0xFFFFFFFFULL));
vector_dup(biasPtr, bv, 1, 1, 1, 8, 0);
}
if (pSlot) {
SetFlag<HardEvent::V_MTE3>(EVENT_ID4);
WaitFlag<HardEvent::V_MTE3>(EVENT_ID4);
} else {
SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
}
copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(packedGmBase + int64_t(rel) * SlotBytes),
reinterpret_cast<__ubuf__ void *>(slotBase),
0, uint16_t(1), SlotBlocks32B, uint16_t(0), uint16_t(0));
if (pSlot) SetFlag<HardEvent::MTE3_V>(EVENT_ID4);
else SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
mte3PendingMask |= (1u << pSlot);
}
}
}
}
DrainPackMte3(mte3PendingMask);
if (ranSlot[0]) {
WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
}
if (ranSlot[1]) {
WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
}
set_mask_norm();
set_vector_mask(uint64_t(-1), uint64_t(-1));
}
}
template<bool HasBias>
__aicore__ inline void VectorSideWideGeneralEntry(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
GM_ADDR workspace, GM_ADDR masksGm, uint64_t packet, uint64_t extra)
{
if ASCEND_IS_AIV {
const int batch = int(packet & 65535);
const int channels = int((packet >> 16) & 65535);
const int h = int((packet >> 32) & 255);
const int wDim = int((packet >> 40) & 255);
const int cores = int((packet >> 48) & 255);
const int maxChannels = int(extra & 65535);
const int aicChannels = int((extra >> 16) & 65535);
VectorSideWideGeneral<HasBias>(x, w, b, y, workspace, masksGm, batch, channels, h, wDim, cores, maxChannels, aicChannels);
}
}
template<bool HasBias>
__aicore__ inline void VectorSideFast64(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
GM_ADDR workspace, GM_ADDR masksGm, uint64_t packet, uint64_t extra)
{
if ASCEND_IS_AIV {
(void)masksGm;
const int batch = int(packet & 65535);
const int channels = int((packet >> 16) & 65535);
const int cores = int((packet >> 48) & 255);
const int maxChannels = int(extra & 65535);
const int aicChannels = int((extra >> 16) & 65535);
uint32_t packState = PackWeightsFast64Inline<HasBias>(
w, b, workspace, batch, channels, cores, maxChannels, aicChannels);
if (aicChannels < channels) {
HalfNativePipeFast64Impl<HasBias, true, true>(
x, w, b, y, batch, channels, aicChannels, cores * 2);
}
DrainPackMte3(packState);
}
}
__aicore__ inline __attribute__((noinline)) void HalfNativePipeFast64Slow(
GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
int n, int c, int startChannel, int cores, bool hasBias)
{
if (hasBias) HalfNativePipeFast64Impl<true, false>(x, w, b, y, n, c, startChannel, cores);
else HalfNativePipeFast64Impl<false, false>(x, w, b, y, n, c, startChannel, cores);
}
__aicore__ inline void VectorSide(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
GM_ADDR workspace, uint64_t packet, uint64_t extra)
{
const int channels = int((packet >> 16) & 65535);
const int aicChannels = int((extra >> 16) & 65535);
const bool runAivConv = (aicChannels < channels);
uint32_t packPending = PackWeights<-1, false>(w, b, workspace, packet, extra);
if (runAivConv) {
const int batch = int(packet & 65535);
const int aivCores = int((packet >> 48) & 255) * 2;
const bool hasBias = ((packet >> 56) & 1) != 0;
if (channels <= 256) {
if (hasBias) HalfNativePipeFast64Impl<true, true>(x, w, b, y, batch, channels, aicChannels, aivCores);
else HalfNativePipeFast64Impl<false, true>(x, w, b, y, batch, channels, aicChannels, aivCores);
} else {
HalfNativePipeFast64Slow(x, w, b, y, batch, channels, aicChannels, aivCores, hasBias);
}
}
DrainPackMte3(packPending);
}
__aicore__ inline int CountGt(int lo, int hi, int thresh)
{
const int start = lo > thresh + 1 ? lo : thresh + 1;
return hi > start ? (hi - start) : 0;
}
__aicore__ inline void BatchSliceInfo(int s, bool allBatchesUsed, int begin, int batch,
int firstChannel, int lastChannel, int firstBatch, int lastBatch,
int& outB, int& outCStart, int& outCnt, int& outL1Start)
{
if (allBatchesUsed) {
int b = firstBatch + s;
if (b >= batch) b -= batch;
const int cStart = firstChannel + (b < firstBatch ? 1 : 0);
const int cEnd = lastChannel - (b > lastBatch ? 1 : 0);
const int sWrap = batch - firstBatch;
const int base = lastChannel - firstChannel + 1;
const int s1 = s < sWrap ? s : sWrap;
const int subStart = s > sWrap ? (s - sWrap) : 0;
const int subEnd = CountGt(firstBatch, firstBatch + s1, lastBatch) +
(s > sWrap ? CountGt(0, s - sWrap, lastBatch) : 0);
outB = b;
outCStart = cStart;
outCnt = cEnd - cStart + 1;
outL1Start = s * base - subStart - subEnd;
} else {
const int task = begin + s;
const int ch = task / batch;
outB = task - ch * batch;
outCStart = ch;
outCnt = 1;
outL1Start = s;
}
}
struct BatchSlice {
int b, cStart, cnt, l1Start;
};
__aicore__ inline BatchSlice MakeBatchSlice(int s, int l1Start, bool allBatchesUsed, int begin, int batch,
int firstChannel, int lastChannel, int firstBatch, int lastBatch)
{
BatchSlice res;
res.l1Start = l1Start;
if (allBatchesUsed) {
int b = firstBatch + s;
if (b >= batch) b -= batch;
const int cStart = firstChannel + (b < firstBatch ? 1 : 0);
const int cEnd = lastChannel - (b > lastBatch ? 1 : 0);
res.b = b;
res.cStart = cStart;
res.cnt = cEnd - cStart + 1;
} else {
const int task = begin + s;
const int ch = task / batch;
res.b = task - ch * batch;
res.cStart = ch;
res.cnt = 1;
}
return res;
}
__aicore__ inline int MetaFirstCh(uint64_t m) { return int(m & 65535ULL); }
__aicore__ inline int MetaLastCh(uint64_t m)  { return int((m >> 16) & 65535ULL); }
__aicore__ inline int MetaFirstB(uint64_t m)  { return int((m >> 32) & 65535ULL); }
__aicore__ inline int MetaLastB(uint64_t m)   { return int((m >> 48) & 65535ULL); }
__aicore__ inline void WaitMte1M(bool odd) { if (odd) WaitFlag<HardEvent::MTE1_M>(EVENT_ID1); else WaitFlag<HardEvent::MTE1_M>(EVENT_ID0); }
__aicore__ inline void SetMte1M(bool odd)  { if (odd) SetFlag<HardEvent::MTE1_M>(EVENT_ID1);  else SetFlag<HardEvent::MTE1_M>(EVENT_ID0); }
__aicore__ inline void WaitMMte1(bool odd) { if (odd) WaitFlag<HardEvent::M_MTE1>(EVENT_ID1); else WaitFlag<HardEvent::M_MTE1>(EVENT_ID0); }
__aicore__ inline void SetMMte1(bool odd)  { if (odd) SetFlag<HardEvent::M_MTE1>(EVENT_ID1);  else SetFlag<HardEvent::M_MTE1>(EVENT_ID0); }
template<bool HasBias, bool TwoSignal = false>
__aicore__ inline uint32_t LoadWeightToL0B(
__gm__ half *wScratch, uint64_t chMeta, uint32_t bState, int nextRel, bool isFirst)
{
constexpr uint64_t WL1Base = 327680ULL;
constexpr int SlotBlocks32B = SlotBytes / 32;
const int chCnt = MetaLastCh(chMeta) - MetaFirstCh(chMeta) + 1;
if constexpr (!TwoSignal) {
if (isFirst && chCnt > 2) {
CrossCoreWaitFlag<2, PIPE_MTE2>(1);
const int nCh1 = (3 < chCnt) ? 2 : 1;
copy_gm_to_cbuf(reinterpret_cast<__cbuf__ void *>(WL1Base + 2ULL * uint64_t(SlotBytes)),
reinterpret_cast<__gm__ void *>(wScratch + 2LL * SlotHalfs),
(int8_t)0, uint16_t(1), uint16_t(nCh1 * SlotBlocks32B), uint16_t(0), uint16_t(0), (pad_t)0);
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
bState |= (1u << 30);
}
}
if (!(bState & (1u << nextRel))) {
if constexpr (TwoSignal) {
if (nextRel >= 2 && !(bState & (1u << 29))) {
CrossCoreWaitFlag<2, PIPE_MTE2>(1);
copy_gm_to_cbuf(
reinterpret_cast<__cbuf__ void *>(WL1Base + 2ULL * uint64_t(SlotBytes)),
reinterpret_cast<__gm__ void *>(wScratch + 2LL * SlotHalfs),
(int8_t)0, uint16_t(1), uint16_t((chCnt - 2) * SlotBlocks32B), uint16_t(0), uint16_t(0), (pad_t)0);
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
bState |= (1u << 29);
}
} else {
const int needPair = nextRel >> 1;
int rp = int((bState >> 16) & 255u);
if (rp <= needPair) {
WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
++rp;
if (rp < ((chCnt + 1) >> 1)) {
CrossCoreWaitFlag<2, PIPE_MTE2>(uint16_t(rp));
const int r0 = 2 * rp;
const int nCh = (r0 + 1 < chCnt) ? 2 : 1;
copy_gm_to_cbuf(
reinterpret_cast<__cbuf__ void *>(WL1Base + uint64_t(r0) * uint64_t(SlotBytes)),
reinterpret_cast<__gm__ void *>(wScratch + int64_t(r0) * SlotHalfs),
(int8_t)0, uint16_t(1), uint16_t(nCh * SlotBlocks32B), uint16_t(0), uint16_t(0), (pad_t)0);
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
} else {
bState &= ~(1u << 30);
}
bState = (bState & ~0x00FF0000u) | (uint32_t(rp) << 16);
}
}
load_cbuf_to_cb(
reinterpret_cast<__cb__ half *>(uint64_t(nextRel) * uint64_t(WeightElements * 2)),
reinterpret_cast<__cbuf__ half *>(WL1Base + uint64_t(nextRel) * uint64_t(SlotBytes)),
0, uint8_t(WeightBlocks), 1, 0, 0, 0, inc);
if constexpr (HasBias) {
copy_cbuf_to_bt(
uint64_t(nextRel) * 64ULL,
reinterpret_cast<__cbuf__ void *>(WL1Base + uint64_t(nextRel) * uint64_t(SlotBytes) + 4608ULL),
0, 1, 1, 0, 0);
}
SetFlag<HardEvent::MTE1_M>(EVENT_ID2);
bState |= (1u << nextRel) | (1u << 31);
}
return bState;
}
template<bool HasBias, bool ThreeParts, bool Fixed64 = false, bool TwoSignal = false>
__aicore__ inline void CubeImplCachedCore(
GM_ADDR x, GM_ADDR y, GM_ADDR workspace, uint64_t packet, uint64_t extra)
{
if ASCEND_IS_AIC {
const int owner = GetBlockIdx();
const int batch = int(packet & 65535);
const int channels = int((packet >> 16) & 65535);
const int cores = int((packet >> 48) & 255);
const int maxChannels = int(extra & 65535);
const int aicChannels = int((extra >> 16) & 65535);
const int total = batch * aicChannels;
const int q = total / cores;
const int r = total % cores;
const int begin = owner * q + (owner < r ? owner : r);
const int end = begin + q + (owner < r ? 1 : 0);
if (begin >= end) return;
const int firstChannel = begin / batch;
const int lastChannel = (end - 1) / batch;
const int firstBatch = begin - firstChannel * batch;
const int lastBatch = (end - 1) - lastChannel * batch;
const int channelCount = lastChannel - firstChannel + 1;
auto *xPtr = reinterpret_cast<__gm__ half *>(x);
auto *yPtr = reinterpret_cast<__gm__ half *>(y);
auto *wScratch = reinterpret_cast<__gm__ half *>(
workspace + int64_t(owner) * int64_t(maxChannels) * SlotBytes);
const int height = Fixed64 ? 64 : int((packet >> 32) & 255);
const int width = Fixed64 ? 64 : int((packet >> 40) & 255);
const int plane = Fixed64 ? 4096 : (height * width);
const int planeBytes = Fixed64 ? 8192 : (plane * 2);
const int positions = Fixed64 ? 256 : (plane / Columns);
const int packedWidth = Fixed64 ? 4 : (width / Columns);
constexpr int MaxCachedCh = 14;
constexpr uint64_t ImgBufBytes = 327680ULL;
constexpr uint64_t WL1Base = ImgBufBytes;
constexpr uint64_t ASlotBytes = uint64_t(ASlotElements) * 2ULL;
constexpr uint64_t GroupBytes = uint64_t(2 * MaxPlane) * 4ULL;
constexpr int MaxGroup = 2;
constexpr int SlotBlocks32B = SlotBytes / 32;
static_assert((SlotBytes % 32) == 0 && SlotBlocks32B == 148);
static_assert(WL1Base + uint64_t(DwSpatialBtMaxChannelsPerCube) * uint64_t(SlotBytes) <= 524288ULL, "L1 capacity");
static_assert(uint64_t(MaxCachedCh * WeightElements) * 2ULL <= 65536ULL, "L0B capacity");
static_assert(uint64_t(MaxCachedCh) * 64ULL <= 1024ULL, "BT capacity");
static_assert(2ULL * GroupBytes <= 131072ULL, "128 KB L0C capacity");
const int m0 = Fixed64 ? 96 : (ThreeParts ? 96 : (((positions / 2) + 15) & ~15));
const int m1 = Fixed64 ? 96 : (ThreeParts ? 96 : (positions - m0));
const int m2 = Fixed64 ? 64 : (ThreeParts ? (positions - m0 - m1) : 0);
const uint64_t regFMatrix = Fixed64
? (uint64_t(4) | (uint64_t(64) << 16) | (uint64_t(1) << 32) | (uint64_t(1) << 40) |
(uint64_t(1) << 48) | (uint64_t(1) << 56))
: (uint64_t(packedWidth & 0xFFFF) | (uint64_t(height & 0xFFFF) << 16) |
(uint64_t(1) << 32) | (uint64_t(1) << 40) | (uint64_t(1) << 48) | (uint64_t(1) << 56));
set_fmatrix(regFMatrix);
set_padding(0ULL);
const uint64_t chMeta = uint64_t(firstChannel) | (uint64_t(lastChannel) << 16) |
(uint64_t(firstBatch) << 32) | (uint64_t(lastBatch) << 48);
int curB = firstBatch;
int curCStart = firstChannel;
int curCnt = (lastChannel - (curB > lastBatch ? 1 : 0)) - curCStart + 1;
copy_gm_to_cbuf(reinterpret_cast<__cbuf__ void *>(0ULL),
reinterpret_cast<__gm__ void *>(xPtr + (int64_t(curB) * channels + curCStart) * plane),
(int8_t)0, uint16_t(1), uint16_t(curCnt * positions), uint16_t(0), uint16_t(0), (pad_t)0);
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
int enqL1 = curCnt;
if (batch >= 2) {
const int b1 = (curB + 1 == batch) ? 0 : (curB + 1);
const int cs1 = firstChannel + (b1 < firstBatch ? 1 : 0);
const int cnt1 = (lastChannel - (b1 > lastBatch ? 1 : 0)) - cs1 + 1;
copy_gm_to_cbuf(reinterpret_cast<__cbuf__ void *>(uint64_t(enqL1) * uint64_t(planeBytes)),
reinterpret_cast<__gm__ void *>(xPtr + (int64_t(b1) * channels + cs1) * plane),
(int8_t)0, uint16_t(1), uint16_t(cnt1 * positions), uint16_t(0), uint16_t(0), (pad_t)0);
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
enqL1 += cnt1;
}
WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
img2colv2_cbuf_to_ca(reinterpret_cast<__ca__ half *>(0ULL),
reinterpret_cast<__cbuf__ half *>(0ULL),
uint16_t(FullK), uint16_t(m0), uint16_t(0), uint16_t(0),
1, 1, 3, 3, 1, 1, false, false, false, false, uint16_t(Columns));
SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
img2colv2_cbuf_to_ca(reinterpret_cast<__ca__ half *>(ASlotBytes),
reinterpret_cast<__cbuf__ half *>(0ULL),
uint16_t(FullK), uint16_t(m1), uint16_t(0), uint16_t(m0),
1, 1, 3, 3, 1, 1, false, false, false, false, uint16_t(Columns));
SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
CrossCoreWaitFlag<2, PIPE_MTE2>(0);
const int chCnt0 = lastChannel - firstChannel + 1;
const int pair0Ch = chCnt0 >= 2 ? 2 : 1;
copy_gm_to_cbuf(reinterpret_cast<__cbuf__ void *>(WL1Base),
reinterpret_cast<__gm__ void *>(wScratch),
(int8_t)0, uint16_t(1), uint16_t(pair0Ch * SlotBlocks32B), uint16_t(0), uint16_t(0), (pad_t)0);
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
load_cbuf_to_cb(reinterpret_cast<__cb__ half *>(0ULL),
reinterpret_cast<__cbuf__ half *>(WL1Base),
0, uint8_t(WeightBlocks), 1, 0, 0, 0, inc);
if constexpr (HasBias) {
copy_cbuf_to_bt(0ULL, reinterpret_cast<__cbuf__ void *>(WL1Base + 4608ULL), 0, 1, 1, 0, 0);
}
SetFlag<HardEvent::MTE1_M>(EVENT_ID2);
uint32_t bState = 1u | (1u << 16) | (1u << 31);
int gIssued = 0;
int imgIdx = 0;
const uint64_t planeAccBytes = Fixed64 ? 16384ULL : (uint64_t(plane) * 4ULL);
const uint64_t m0AccBytes = Fixed64 ? 6144ULL : (uint64_t(m0 * Columns) * 4ULL);
const uint64_t m01AccBytes = Fixed64 ? 12288ULL : (uint64_t((m0 + m1) * Columns) * 4ULL);
uint64_t sMeta = uint64_t(curB) | (uint64_t(enqL1) << 16) |
(uint64_t(batch) << 32) | (uint64_t(channels) << 48);
for (int s = 0; s < int((sMeta >> 32) & 65535ULL); ++s) {
const int sb = int(sMeta & 65535ULL);
const int sBatch = int((sMeta >> 32) & 65535ULL);
const int sCh = int((sMeta >> 48) & 65535ULL);
const int sFirstCh = MetaFirstCh(chMeta);
const int sFirstB = MetaFirstB(chMeta);
const int sLastCh = MetaLastCh(chMeta);
const int sLastB = MetaLastB(chMeta);
int curRel = (sb < sFirstB) ? 1 : 0;
const int sCnt = (sLastCh - (sb > sLastB ? 1 : 0)) - (sFirstCh + curRel) + 1;
auto *yBatchPtr = yPtr + (int64_t(sb) * sCh + (sFirstCh + curRel)) * plane;
for (int j = 0; j < sCnt; ++j, ++imgIdx, ++curRel) {
const uint64_t curImgByte = uint64_t(imgIdx) * uint64_t(planeBytes);
const bool s0 = ThreeParts ? ((imgIdx & 1) != 0) : false;
const bool lastInBatch = (j + 1 == sCnt);
const bool hasNext = (!lastInBatch) || (s + 1 < int((sMeta >> 32) & 65535ULL));
if (imgIdx != 0) {
WaitMMte1(!s0);
img2colv2_cbuf_to_ca(reinterpret_cast<__ca__ half *>(s0 ? 0ULL : ASlotBytes),
reinterpret_cast<__cbuf__ half *>(curImgByte),
uint16_t(FullK), uint16_t(m1), uint16_t(0), uint16_t(m0),
1, 1, 3, 3, 1, 1, false, false, false, false, uint16_t(Columns));
SetMte1M(!s0);
}
if ((j & 1) == 0 && gIssued >= 2) {
if (gIssued & 1) WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
else WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
}
WaitMte1M(s0);
if (bState & (1u << 31)) {
WaitFlag<HardEvent::MTE1_M>(EVENT_ID2);
bState &= ~(1u << 31);
}
const uint64_t accByte = ((gIssued & 1) ? GroupBytes : 0ULL) + uint64_t(j & 1) * planeAccBytes;
const uint64_t bByte = uint64_t(curRel) * uint64_t(WeightElements * 2);
const uint64_t btByte = uint64_t(curRel) * 64ULL;
if constexpr (HasBias) {
mad(reinterpret_cast<__cc__ float *>(accByte),
reinterpret_cast<__ca__ half *>(s0 ? ASlotBytes : 0ULL),
reinterpret_cast<__cb__ half *>(bByte),
btByte, uint16_t(m0), uint16_t(FullK), uint16_t(Columns), 0, false, true, false);
} else {
mad(reinterpret_cast<__cc__ float *>(accByte),
reinterpret_cast<__ca__ half *>(s0 ? ASlotBytes : 0ULL),
reinterpret_cast<__cb__ half *>(bByte),
uint16_t(m0), uint16_t(FullK), uint16_t(Columns), 0, false, false, true);
}
SetMMte1(s0);
if constexpr (ThreeParts) {
WaitMMte1(s0);
img2colv2_cbuf_to_ca(reinterpret_cast<__ca__ half *>(s0 ? ASlotBytes : 0ULL),
reinterpret_cast<__cbuf__ half *>(curImgByte),
uint16_t(FullK), uint16_t(m2), uint16_t(0), uint16_t(m0 + m1),
1, 1, 3, 3, 1, 1, false, false, false, false, uint16_t(Columns));
SetMte1M(s0);
WaitMte1M(!s0);
if constexpr (HasBias) {
mad(reinterpret_cast<__cc__ float *>(accByte + m0AccBytes),
reinterpret_cast<__ca__ half *>(s0 ? 0ULL : ASlotBytes),
reinterpret_cast<__cb__ half *>(bByte),
btByte, uint16_t(m1), uint16_t(FullK), uint16_t(Columns), 0, false, true, false);
} else {
mad(reinterpret_cast<__cc__ float *>(accByte + m0AccBytes),
reinterpret_cast<__ca__ half *>(s0 ? 0ULL : ASlotBytes),
reinterpret_cast<__cb__ half *>(bByte),
uint16_t(m1), uint16_t(FullK), uint16_t(Columns), 0, false, false, true);
}
SetMMte1(!s0);
if (hasNext) {
int nextRel = curRel + 1;
if (lastInBatch) {
const int nb = (int(sMeta & 65535ULL) + 1 == int((sMeta >> 32) & 65535ULL)) ? 0 : (int(sMeta & 65535ULL) + 1);
nextRel = (nb < MetaFirstB(chMeta)) ? 1 : 0;
}
if ((!TwoSignal && imgIdx == 0) || !(bState & (1u << nextRel))) {
bState = LoadWeightToL0B<HasBias, TwoSignal>(wScratch, chMeta, bState, nextRel, imgIdx == 0);
}
if (lastInBatch) {
if ((s + 1) & 1) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
else WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
}
WaitMMte1(!s0);
img2colv2_cbuf_to_ca(reinterpret_cast<__ca__ half *>(s0 ? 0ULL : ASlotBytes),
reinterpret_cast<__cbuf__ half *>(curImgByte + uint64_t(planeBytes)),
uint16_t(FullK), uint16_t(m0), uint16_t(0), uint16_t(0),
1, 1, 3, 3, 1, 1, false, false, false, false, uint16_t(Columns));
SetMte1M(!s0);
}
WaitMte1M(s0);
if constexpr (HasBias) {
mad(reinterpret_cast<__cc__ float *>(accByte + m01AccBytes),
reinterpret_cast<__ca__ half *>(s0 ? ASlotBytes : 0ULL),
reinterpret_cast<__cb__ half *>(bByte),
btByte, uint16_t(m2), uint16_t(FullK), uint16_t(Columns), 0, false, true, false);
} else {
mad(reinterpret_cast<__cc__ float *>(accByte + m01AccBytes),
reinterpret_cast<__ca__ half *>(s0 ? ASlotBytes : 0ULL),
reinterpret_cast<__cb__ half *>(bByte),
uint16_t(m2), uint16_t(FullK), uint16_t(Columns), 0, false, false, true);
}
SetMMte1(s0);
} else {
if (hasNext) {
int nextRel = curRel + 1;
if (lastInBatch) {
const int nb = (int(sMeta & 65535ULL) + 1 == int((sMeta >> 32) & 65535ULL)) ? 0 : (int(sMeta & 65535ULL) + 1);
nextRel = (nb < MetaFirstB(chMeta)) ? 1 : 0;
}
if ((!TwoSignal && imgIdx == 0) || !(bState & (1u << nextRel))) {
bState = LoadWeightToL0B<HasBias, TwoSignal>(wScratch, chMeta, bState, nextRel, imgIdx == 0);
}
if (lastInBatch) {
if ((s + 1) & 1) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
else WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
}
WaitMMte1(false);
img2colv2_cbuf_to_ca(reinterpret_cast<__ca__ half *>(0ULL),
reinterpret_cast<__cbuf__ half *>(curImgByte + uint64_t(planeBytes)),
uint16_t(FullK), uint16_t(m0), uint16_t(0), uint16_t(0),
1, 1, 3, 3, 1, 1, false, false, false, false, uint16_t(Columns));
SetMte1M(false);
}
WaitMte1M(true);
if constexpr (HasBias) {
mad(reinterpret_cast<__cc__ float *>(accByte + m0AccBytes),
reinterpret_cast<__ca__ half *>(ASlotBytes),
reinterpret_cast<__cb__ half *>(bByte),
btByte, uint16_t(m1), uint16_t(FullK), uint16_t(Columns), 0, false, true, false);
} else {
mad(reinterpret_cast<__cc__ float *>(accByte + m0AccBytes),
reinterpret_cast<__ca__ half *>(ASlotBytes),
reinterpret_cast<__cb__ half *>(bByte),
uint16_t(m1), uint16_t(FullK), uint16_t(Columns), 0, false, false, true);
}
SetMMte1(true);
}
if ((j & 1) == 1 || lastInBatch) {
const uint16_t gm = uint16_t(((j & 1) + 1) * positions);
auto *yDst = yBatchPtr + int64_t(j & ~1) * plane;
const bool gOdd = (gIssued & 1) != 0;
if (gOdd) {
SetFlag<HardEvent::M_FIX>(EVENT_ID1);
WaitFlag<HardEvent::M_FIX>(EVENT_ID1);
} else {
SetFlag<HardEvent::M_FIX>(EVENT_ID0);
WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
}
copy_matrix_cc_to_gm(yDst, reinterpret_cast<__cc__ float *>(gOdd ? GroupBytes : 0ULL),
0, uint16_t(Columns), gm, gm, gm, 0, QuantMode_t::F322F16, 0, false, false);
if (gOdd) SetFlag<HardEvent::FIX_M>(EVENT_ID1);
else SetFlag<HardEvent::FIX_M>(EVENT_ID0);
++gIssued;
}
}
int curEnq = int((sMeta >> 16) & 65535ULL);
const int curBVal = int(sMeta & 65535ULL);
const int batchVal = int((sMeta >> 32) & 65535ULL);
const int chVal = int((sMeta >> 48) & 65535ULL);
if (s + 2 < batchVal) {
int eB = curBVal + 2;
if (eB >= batchVal) eB -= batchVal;
const int enqCS = MetaFirstCh(chMeta) + (eB < MetaFirstB(chMeta) ? 1 : 0);
const int enqCnt = (MetaLastCh(chMeta) - (eB > MetaLastB(chMeta) ? 1 : 0)) - enqCS + 1;
copy_gm_to_cbuf(
reinterpret_cast<__cbuf__ void *>(uint64_t(curEnq) * uint64_t(planeBytes)),
reinterpret_cast<__gm__ void *>(xPtr + (int64_t(eB) * chVal + enqCS) * plane),
(int8_t)0, uint16_t(1), uint16_t(enqCnt * positions), uint16_t(0), uint16_t(0), (pad_t)0);
if ((s + 2) & 1) SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
else SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
curEnq += enqCnt;
}
const int nextBVal = (curBVal + 1 == batchVal) ? 0 : (curBVal + 1);
sMeta = (sMeta & 0xFFFFFFFF00000000ULL) | uint64_t(nextBVal) | (uint64_t(curEnq) << 16);
}
if (bState & (1u << 30)) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
if (gIssued >= 1) WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
if (gIssued >= 2) WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
}
}
template<bool HasBias>
__aicore__ __attribute__((noinline)) void CubeImplCachedTwoSignalFallback(
GM_ADDR x, GM_ADDR y, GM_ADDR workspace, uint64_t packet, uint64_t extra)
{
CubeImplCachedCore<HasBias, true, true, true>(x, y, workspace, packet, extra);
}
template<bool HasBias>
__aicore__ inline void LoadChannelWide64ToL0B(int bSlot, uint64_t wL1Byte)
{
if ASCEND_IS_AIC {
constexpr uint64_t BSlotBytes = 24576ULL;
auto *bDst = reinterpret_cast<__cb__ half *>(bSlot ? BSlotBytes : 0ULL);
auto *wSrc = reinterpret_cast<__cbuf__ half *>(wL1Byte);
#pragma unroll
for (int kh = 0; kh < 3; ++kh) {
load_cbuf_to_cb(bDst + (4 * kh + 0) * 256, wSrc, uint16_t(3 * kh + 1), uint8_t(4), uint16_t(0), uint16_t(12), 0, 0, inc);
load_cbuf_to_cb(bDst + (4 * kh + 1) * 256, wSrc, uint16_t(3 * kh + 0), uint8_t(3), uint16_t(0), uint16_t(12), 0, 0, inc);
load_cbuf_to_cb(bDst + (4 * kh + 12) * 256, wSrc, uint16_t(3 * kh + 2), uint8_t(3), uint16_t(0), uint16_t(12), 0, 0, inc);
}
if constexpr (HasBias) {
const uint64_t btBase = bSlot ? 256ULL : 0ULL;
auto *biasSrc = reinterpret_cast<__cbuf__ void *>(wL1Byte + 4608ULL);
copy_cbuf_to_bt(btBase,          biasSrc, 0, 1, 2, 0, 0);
copy_cbuf_to_bt(btBase + 128ULL, biasSrc, 0, 1, 2, 0, 0);
}
}
}
__aicore__ inline void LoadBatchNd2Nz64(uint64_t l1Byte, __gm__ half *srcPtr, int chCnt)
{
if ASCEND_IS_AIC {
const uint16_t matStride = uint16_t(chCnt > 1 ? 4096 : 0);
copy_gm_to_cbuf_multi_nd2nz_b16(
reinterpret_cast<__cbuf__ half *>(l1Byte), srcPtr,
uint8_t(0), uint16_t(chCnt), uint16_t(64), uint16_t(64),
matStride, uint16_t(64), uint16_t(64), uint16_t(1), matStride);
}
}
static __aicore__ inline void LoadPairNd2Nz64(uint64_t slotL1Base, __gm__ half *xPairBase,
int64_t batchStrideHalfs, int batch, int gCnt)
{
if ASCEND_IS_AIC {
const uint16_t matStride = uint16_t(gCnt > 1 ? 4096 : 0);
const uint64_t stepBytes = uint64_t(gCnt) * 8192ULL;
#pragma nounroll
for (int b = 0; b < batch; ++b) {
copy_gm_to_cbuf_multi_nd2nz_b16(
reinterpret_cast<__cbuf__ half *>(slotL1Base + uint64_t(b) * stepBytes),
xPairBase + int64_t(b) * batchStrideHalfs,
uint8_t(0), uint16_t(gCnt), uint16_t(64), uint16_t(64),
matStride, uint16_t(64), uint16_t(64), uint16_t(1), matStride);
}
}
}
__aicore__ inline void WaitFixM4(int gSlot)
{
if (gSlot == 0) WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
else if (gSlot == 1) WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
else if (gSlot == 2) WaitFlag<HardEvent::FIX_M>(EVENT_ID2);
else WaitFlag<HardEvent::FIX_M>(EVENT_ID3);
}
__aicore__ inline void SyncMFix4(int gSlot)
{
if (gSlot == 0) { SetFlag<HardEvent::M_FIX>(EVENT_ID0); WaitFlag<HardEvent::M_FIX>(EVENT_ID0); }
else if (gSlot == 1) { SetFlag<HardEvent::M_FIX>(EVENT_ID1); WaitFlag<HardEvent::M_FIX>(EVENT_ID1); }
else if (gSlot == 2) { SetFlag<HardEvent::M_FIX>(EVENT_ID2); WaitFlag<HardEvent::M_FIX>(EVENT_ID2); }
else { SetFlag<HardEvent::M_FIX>(EVENT_ID3); WaitFlag<HardEvent::M_FIX>(EVENT_ID3); }
}
__aicore__ inline void SetFixM4(int gSlot)
{
if (gSlot == 0) SetFlag<HardEvent::FIX_M>(EVENT_ID0);
else if (gSlot == 1) SetFlag<HardEvent::FIX_M>(EVENT_ID1);
else if (gSlot == 2) SetFlag<HardEvent::FIX_M>(EVENT_ID2);
else SetFlag<HardEvent::FIX_M>(EVENT_ID3);
}
template<bool HasBias>
__aicore__ inline void CubeImplWide64(
__gm__ half *xPtr, __gm__ half *yPtr, __gm__ half *wScratch,
int batch, int channels, int firstChannel, int chCnt)
{
if ASCEND_IS_AIC {
constexpr int Plane = 4096;
constexpr uint64_t PlaneBytes = 8192ULL;
constexpr uint64_t WL1Base = 409600ULL;
constexpr uint64_t ASlotBytes = 24576ULL;
constexpr uint64_t BSlotBytes = 24576ULL;
constexpr uint64_t CSlotBytes = 16384ULL;
constexpr int SlotBlocks32B = SlotBytes / 32;
static_assert(WL1Base + 24ULL * uint64_t(SlotBytes) <= 524288ULL, "L1 capacity");
static_assert(2ULL * ASlotBytes <= 65536ULL, "L0A capacity");
static_assert(2ULL * BSlotBytes <= 65536ULL, "L0B capacity");
static_assert(4ULL * CSlotBytes <= 131072ULL, "L0C capacity");
const int64_t batchStrideHalfs = int64_t(channels) * Plane;
const uint64_t pairSlotBytes = uint64_t(2 * batch) * PlaneBytes;
const int pairCount = (chCnt + 1) >> 1;
const bool multiSlot = (batch >= 2 && chCnt * batch <= 50);
const bool useFourSig = (batch >= 2 && chCnt > 6);
const bool useThreeSig = (batch >= 2 && chCnt > 4 && !useFourSig);
const int g0Cnt = chCnt >= 2 ? 2 : 1;
const uint64_t g0Step = uint64_t(g0Cnt) * PlaneBytes;
auto *xBase = xPtr + int64_t(firstChannel) * Plane;
auto *yBase = yPtr + int64_t(firstChannel) * Plane;
set_nd_para(1ULL);
PipeBarrier<PIPE_FIX>();
set_fmatrix(uint64_t(64) | (uint64_t(1) << 16) | (uint64_t(1) << 32) | (uint64_t(1) << 40));
set_padding(0ULL);
LoadBatchNd2Nz64(0ULL, xBase, g0Cnt);
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
if (batch >= 2) {
const int preEnd = (batch <= 4) ? batch : 4;
#pragma nounroll
for (int b = 1; b < preEnd; ++b) {
LoadBatchNd2Nz64(uint64_t(b) * g0Step, xBase + int64_t(b) * batchStrideHalfs, g0Cnt);
}
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
}
create_cb_matrix(reinterpret_cast<__cb__ half *>(0ULL), int64_t((96ULL << 16) | 1ULL), half(0));
PipeBarrier<PIPE_MTE1>();
WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
img2colv2_cbuf_to_ca(reinterpret_cast<__ca__ half *>(0ULL),
reinterpret_cast<__cbuf__ half *>(0ULL),
uint16_t(192), uint16_t(64), uint16_t(0), uint16_t(0),
1, 1, 3, 1, 1, 1, false, false, false, false, uint16_t(64));
SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
CrossCoreWaitFlag<2, PIPE_MTE2>(0);
copy_gm_to_cbuf(reinterpret_cast<__cbuf__ void *>(WL1Base),
reinterpret_cast<__gm__ void *>(wScratch),
(int8_t)0, uint16_t(1), uint16_t(g0Cnt * SlotBlocks32B),
uint16_t(0), uint16_t(0), (pad_t)0);
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
if (batch >= 5) {
const int midEnd = (batch < 6) ? batch : 6;
#pragma nounroll
for (int b = 4; b < midEnd; ++b) {
LoadBatchNd2Nz64(uint64_t(b) * g0Step, xBase + int64_t(b) * batchStrideHalfs, g0Cnt);
}
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
if (batch >= 7) {
#pragma nounroll
for (int b = 6; b < batch; ++b) {
LoadBatchNd2Nz64(uint64_t(b) * g0Step, xBase + int64_t(b) * batchStrideHalfs, g0Cnt);
}
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
}
}
if (pairCount >= 2) {
const int g1Cnt = (chCnt >= 4) ? 2 : 1;
LoadPairNd2Nz64(pairSlotBytes, xBase + 2 * Plane, batchStrideHalfs, batch, g1Cnt);
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
}
WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
LoadChannelWide64ToL0B<HasBias>(0, WL1Base);
SetFlag<HardEvent::MTE1_M>(EVENT_ID2);
bool wRestWaitPending = false;
int aSlot = 0;
int bSlot = 0;
int gIssued = 0;
for (int p = 0; p < pairCount; ++p) {
const int pSlot = p & 1;
const int gCnt = (2 * p + 2 <= chCnt) ? 2 : 1;
const uint64_t slotL1Base = multiSlot ? (uint64_t(p) * pairSlotBytes) : (pSlot ? pairSlotBytes : 0ULL);
const uint64_t stepL1Bytes = uint64_t(gCnt) * PlaneBytes;
for (int k = 0; k < gCnt; ++k) {
const int j = 2 * p + k;
const bool lastChInPair = (k + 1 == gCnt);
const bool hasNextCh = (j + 1 < chCnt);
auto *yChBase = yBase + int64_t(j) * Plane;
if (bSlot) WaitFlag<HardEvent::MTE1_M>(EVENT_ID3);
else WaitFlag<HardEvent::MTE1_M>(EVENT_ID2);
for (int b = 0; b < batch; ++b) {
const bool lastB = (b + 1 == batch);
const bool lastPlaneInPair = lastChInPair && lastB;
const int nextASlot = aSlot ^ 1;
const int gSlot = gIssued & 3;
if (!lastPlaneInPair) {
if (p == 0 && k == 0) {
if (b == 0 && batch >= 2) {
WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
}
if (batch >= 5) {
if (b == 3) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
else if (b == 5 && batch >= 7) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
}
}
const int nextK = lastB ? (k + 1) : k;
const int nextB = lastB ? 0 : (b + 1);
const uint64_t nextImgL1 = slotL1Base + uint64_t(nextB) * stepL1Bytes + uint64_t(nextK) * PlaneBytes;
if (gIssued >= 1) WaitMMte1(nextASlot != 0);
img2colv2_cbuf_to_ca(reinterpret_cast<__ca__ half *>(nextASlot ? ASlotBytes : 0ULL),
reinterpret_cast<__cbuf__ half *>(nextImgL1),
uint16_t(192), uint16_t(64), uint16_t(0), uint16_t(0),
1, 1, 3, 1, 1, 1, false, false, false, false, uint16_t(64));
SetMte1M(nextASlot != 0);
if (!multiSlot && nextK + 1 == gCnt && nextB + 1 == batch && p + 2 < pairCount) {
if (pSlot) SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
else SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
}
if (lastB) {
const int nextBSlot = bSlot ^ 1;
if (j >= 1) {
if (nextBSlot) WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
else WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
}
LoadChannelWide64ToL0B<HasBias>(nextBSlot, WL1Base + uint64_t(j + 1) * uint64_t(SlotBytes));
if (nextBSlot) SetFlag<HardEvent::MTE1_M>(EVENT_ID3);
else SetFlag<HardEvent::MTE1_M>(EVENT_ID2);
}
} else if (hasNextCh) {
const int nextPSlot = pSlot ^ 1;
if (nextPSlot) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
else WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
const uint64_t nextPairL1 = multiSlot ? (uint64_t(p + 1) * pairSlotBytes)
: (nextPSlot ? pairSlotBytes : 0ULL);
if (gIssued >= 1) WaitMMte1(nextASlot != 0);
img2colv2_cbuf_to_ca(reinterpret_cast<__ca__ half *>(nextASlot ? ASlotBytes : 0ULL),
reinterpret_cast<__cbuf__ half *>(nextPairL1),
uint16_t(192), uint16_t(64), uint16_t(0), uint16_t(0),
1, 1, 3, 1, 1, 1, false, false, false, false, uint16_t(64));
SetMte1M(nextASlot != 0);
if (p == 0 && batch == 1 && gCnt == 2 && chCnt > 2) {
CrossCoreWaitFlag<2, PIPE_MTE2>(1);
copy_gm_to_cbuf(reinterpret_cast<__cbuf__ void *>(WL1Base + 2ULL * uint64_t(SlotBytes)),
reinterpret_cast<__gm__ void *>(wScratch + 2 * SlotHalfs),
(int8_t)0, uint16_t(1), uint16_t((chCnt - 2) * SlotBlocks32B),
uint16_t(0), uint16_t(0), (pad_t)0);
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
wRestWaitPending = true;
}
if (wRestWaitPending) {
WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
wRestWaitPending = false;
}
const int nextBSlot = bSlot ^ 1;
if (nextBSlot) WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
else WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
LoadChannelWide64ToL0B<HasBias>(nextBSlot, WL1Base + uint64_t(j + 1) * uint64_t(SlotBytes));
if (nextBSlot) SetFlag<HardEvent::MTE1_M>(EVENT_ID3);
else SetFlag<HardEvent::MTE1_M>(EVENT_ID2);
if (!multiSlot && p + 2 < pairCount) {
if (pSlot) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
else WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
const int next2Ch = 2 * (p + 2);
const int g2Cnt = (next2Ch + 2 <= chCnt) ? 2 : 1;
LoadPairNd2Nz64(slotL1Base, xBase + int64_t(next2Ch) * Plane, batchStrideHalfs, batch, g2Cnt);
if (pSlot) SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
else SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
}
}
if (gIssued >= 4) WaitFixM4(gSlot);
WaitMte1M(aSlot != 0);
const uint64_t accByte = uint64_t(gSlot) * CSlotBytes;
if constexpr (HasBias) {
mad(reinterpret_cast<__cc__ float *>(accByte),
reinterpret_cast<__ca__ half *>(aSlot ? ASlotBytes : 0ULL),
reinterpret_cast<__cb__ half *>(bSlot ? BSlotBytes : 0ULL),
bSlot ? 256ULL : 0ULL,
uint16_t(64), uint16_t(192), uint16_t(64), 0, false, true, false);
} else {
mad(reinterpret_cast<__cc__ float *>(accByte),
reinterpret_cast<__ca__ half *>(aSlot ? ASlotBytes : 0ULL),
reinterpret_cast<__cb__ half *>(bSlot ? BSlotBytes : 0ULL),
uint16_t(64), uint16_t(192), uint16_t(64), 0, false, false, true);
}
SetMMte1(aSlot != 0);
if (lastB) {
if (bSlot) SetFlag<HardEvent::M_MTE1>(EVENT_ID3);
else SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
}
SyncMFix4(gSlot);
copy_matrix_cc_to_gm(yChBase + int64_t(b) * batchStrideHalfs,
reinterpret_cast<__cc__ float *>(accByte),
0, uint16_t(64), uint16_t(64), uint32_t(64), uint16_t(64),
0, QuantMode_t::F322F16, 0, false, true);
SetFixM4(gSlot);
++gIssued;
aSlot = nextASlot;
if (k == 0 && b == 1 && batch >= 2) {
if (p == 0 && chCnt > 2) {
CrossCoreWaitFlag<2, PIPE_MTE2>(1);
const int loadCnt = (useThreeSig || useFourSig) ? 2 : (chCnt - 2);
copy_gm_to_cbuf(reinterpret_cast<__cbuf__ void *>(WL1Base + 2ULL * uint64_t(SlotBytes)),
reinterpret_cast<__gm__ void *>(wScratch + 2 * SlotHalfs),
(int8_t)0, uint16_t(1), uint16_t(loadCnt * SlotBlocks32B),
uint16_t(0), uint16_t(0), (pad_t)0);
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
wRestWaitPending = true;
} else if (p == 1 && (useThreeSig || useFourSig)) {
CrossCoreWaitFlag<2, PIPE_MTE2>(2);
const int loadCnt = useFourSig ? 2 : (chCnt - 4);
copy_gm_to_cbuf(reinterpret_cast<__cbuf__ void *>(WL1Base + 4ULL * uint64_t(SlotBytes)),
reinterpret_cast<__gm__ void *>(wScratch + 4 * SlotHalfs),
(int8_t)0, uint16_t(1), uint16_t(loadCnt * SlotBlocks32B),
uint16_t(0), uint16_t(0), (pad_t)0);
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
wRestWaitPending = true;
} else if (p == 2 && useFourSig) {
CrossCoreWaitFlag<2, PIPE_MTE2>(3);
copy_gm_to_cbuf(reinterpret_cast<__cbuf__ void *>(WL1Base + 6ULL * uint64_t(SlotBytes)),
reinterpret_cast<__gm__ void *>(wScratch + 6 * SlotHalfs),
(int8_t)0, uint16_t(1), uint16_t((chCnt - 6) * SlotBlocks32B),
uint16_t(0), uint16_t(0), (pad_t)0);
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
wRestWaitPending = true;
}
if (multiSlot && p + 2 < pairCount) {
const int next2Ch = 2 * (p + 2);
const int g2Cnt = (next2Ch + 2 <= chCnt) ? 2 : 1;
LoadPairNd2Nz64(uint64_t(p + 2) * pairSlotBytes,
xBase + int64_t(next2Ch) * Plane, batchStrideHalfs, batch, g2Cnt);
if (pSlot) SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
else SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
}
}
}
bSlot ^= 1;
}
}
if (wRestWaitPending) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
if (gIssued >= 1) WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
if (gIssued >= 2) WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
if (chCnt >= 2) WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
const int drainFix = gIssued < 4 ? gIssued : 4;
for (int k = 0; k < drainFix; ++k) {
WaitFixM4(k);
}
}
}
template<bool HasBias>
__aicore__ inline void CubeImplWide64Grouped(
__gm__ half *xPtr, __gm__ half *yPtr, __gm__ half *wScratch,
int batch, int channels, int begin, int end)
{
if ASCEND_IS_AIC {
constexpr int Plane = 4096;
constexpr uint64_t PlaneBytes = 8192ULL;
constexpr uint64_t WL1Base = 409600ULL;
constexpr uint64_t ASlotBytes = 24576ULL;
constexpr uint64_t BSlotBytes = 24576ULL;
constexpr uint64_t CSlotBytes = 16384ULL;
constexpr int SlotBlocks32B = SlotBytes / 32;
const int firstChannel = begin / batch;
const int lastChannel = (end - 1) / batch;
const int firstBatch = begin - firstChannel * batch;
const int lastBatch = (end - 1) - lastChannel * batch;
const int chCnt = lastChannel - firstChannel + 1;
const int64_t batchStrideHalfs = int64_t(channels) * Plane;
auto *xBase = xPtr + int64_t(firstChannel) * Plane;
auto *yBase = yPtr + int64_t(firstChannel) * Plane;
int gCh0[16], gCnt[16], gB0[16], gBCnt[16];
uint64_t gL1[16];
int nGrp = 0;
uint64_t curL1 = 0ULL;
int jj = 0;
if (firstBatch > 0) {
int bc = (chCnt == 1) ? (lastBatch - firstBatch + 1) : (batch - firstBatch);
gCh0[nGrp] = 0; gCnt[nGrp] = 1; gB0[nGrp] = firstBatch; gBCnt[nGrp] = bc; gL1[nGrp] = curL1;
curL1 += uint64_t(bc) * PlaneBytes;
++nGrp; ++jj;
}
const int fullEnd = (lastBatch < batch - 1) ? (chCnt - 1) : chCnt;
while (jj < fullEnd) {
int cnt = (jj + 2 <= fullEnd) ? 2 : 1;
gCh0[nGrp] = jj; gCnt[nGrp] = cnt; gB0[nGrp] = 0; gBCnt[nGrp] = batch; gL1[nGrp] = curL1;
curL1 += uint64_t(cnt * batch) * PlaneBytes;
++nGrp; jj += cnt;
}
if (jj < chCnt) {
int bc = lastBatch + 1;
gCh0[nGrp] = jj; gCnt[nGrp] = 1; gB0[nGrp] = 0; gBCnt[nGrp] = bc; gL1[nGrp] = curL1;
curL1 += uint64_t(bc) * PlaneBytes;
++nGrp;
}
set_nd_para(1ULL);
PipeBarrier<PIPE_FIX>();
set_fmatrix(uint64_t(64) | (uint64_t(1) << 16) | (uint64_t(1) << 32) | (uint64_t(1) << 40));
set_padding(0ULL);
const int g0Cnt = gCnt[0];
const int g0BCnt = gBCnt[0];
const uint64_t g0Step = uint64_t(g0Cnt) * PlaneBytes;
auto *xG0 = xBase + int64_t(gB0[0]) * batchStrideHalfs;
LoadBatchNd2Nz64(0ULL, xG0, g0Cnt);
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
if (g0BCnt >= 2) {
const int preEnd = (g0BCnt <= 4) ? g0BCnt : 2;
#pragma nounroll
for (int bi = 1; bi < preEnd; ++bi) {
LoadBatchNd2Nz64(uint64_t(bi) * g0Step, xG0 + int64_t(bi) * batchStrideHalfs, g0Cnt);
}
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
}
create_cb_matrix(reinterpret_cast<__cb__ half *>(0ULL), int64_t((96ULL << 16) | 1ULL), half(0));
PipeBarrier<PIPE_MTE1>();
WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
img2colv2_cbuf_to_ca(reinterpret_cast<__ca__ half *>(0ULL),
reinterpret_cast<__cbuf__ half *>(0ULL),
uint16_t(192), uint16_t(64), uint16_t(0), uint16_t(0),
1, 1, 3, 1, 1, 1, false, false, false, false, uint16_t(64));
SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
const int w0Cnt = (chCnt >= 2) ? 2 : 1;
CrossCoreWaitFlag<2, PIPE_MTE2>(0);
copy_gm_to_cbuf(reinterpret_cast<__cbuf__ void *>(WL1Base),
reinterpret_cast<__gm__ void *>(wScratch),
(int8_t)0, uint16_t(1), uint16_t(w0Cnt * SlotBlocks32B),
uint16_t(0), uint16_t(0), (pad_t)0);
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
if (g0BCnt >= 5) {
#pragma nounroll
for (int bi = 2; bi < g0BCnt; ++bi) {
LoadBatchNd2Nz64(uint64_t(bi) * g0Step, xG0 + int64_t(bi) * batchStrideHalfs, g0Cnt);
}
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
}
if (nGrp >= 2) {
LoadPairNd2Nz64(gL1[1],
xBase + int64_t(gB0[1]) * batchStrideHalfs + int64_t(gCh0[1]) * Plane,
batchStrideHalfs, gBCnt[1], gCnt[1]);
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
}
WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
LoadChannelWide64ToL0B<HasBias>(0, WL1Base);
SetFlag<HardEvent::MTE1_M>(EVENT_ID2);
bool wRestIssued = false;
bool wRestWaitPending = false;
int aSlot = 0;
int bSlot = 0;
int gIssued = 0;
for (int g = 0; g < nGrp; ++g) {
const int gSlot = g & 1;
const int ch0 = gCh0[g];
const int cnt = gCnt[g];
const int b0 = gB0[g];
const int bCnt = gBCnt[g];
const uint64_t slotL1Base = gL1[g];
const uint64_t stepL1Bytes = uint64_t(cnt) * PlaneBytes;
for (int k = 0; k < cnt; ++k) {
const int j = ch0 + k;
const bool lastChInGrp = (k + 1 == cnt);
const bool hasNextCh = (j + 1 < chCnt);
auto *yChBase = yBase + int64_t(j) * Plane;
if (bSlot) WaitFlag<HardEvent::MTE1_M>(EVENT_ID3);
else WaitFlag<HardEvent::MTE1_M>(EVENT_ID2);
for (int bi = 0; bi < bCnt; ++bi) {
const int b = b0 + bi;
const bool lastB = (bi + 1 == bCnt);
const bool lastPlaneInGrp = lastChInGrp && lastB;
const int nextASlot = aSlot ^ 1;
const int cSlot = gIssued & 3;
if (!lastPlaneInGrp) {
if (g == 0 && k == 0 && bi == 0 && bCnt >= 2) {
WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
}
if (g == 0 && k == 0 && bi == 1 && bCnt >= 5) {
WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
}
const int nextK = lastB ? (k + 1) : k;
const int nextBi = lastB ? 0 : (bi + 1);
const uint64_t nextImgL1 = slotL1Base + uint64_t(nextBi) * stepL1Bytes + uint64_t(nextK) * PlaneBytes;
if (gIssued >= 1) WaitMMte1(nextASlot != 0);
img2colv2_cbuf_to_ca(reinterpret_cast<__ca__ half *>(nextASlot ? ASlotBytes : 0ULL),
reinterpret_cast<__cbuf__ half *>(nextImgL1),
uint16_t(192), uint16_t(64), uint16_t(0), uint16_t(0),
1, 1, 3, 1, 1, 1, false, false, false, false, uint16_t(64));
SetMte1M(nextASlot != 0);
if (lastB) {
if (j + 1 == 2 && wRestWaitPending) {
WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
wRestWaitPending = false;
}
const int nextBSlot = bSlot ^ 1;
if (j >= 1) {
if (nextBSlot) WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
else WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
}
LoadChannelWide64ToL0B<HasBias>(nextBSlot, WL1Base + uint64_t(j + 1) * uint64_t(SlotBytes));
if (nextBSlot) SetFlag<HardEvent::MTE1_M>(EVENT_ID3);
else SetFlag<HardEvent::MTE1_M>(EVENT_ID2);
}
} else if (hasNextCh) {
const int nextGSlot = gSlot ^ 1;
if (nextGSlot) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
else WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
if (gIssued >= 1) WaitMMte1(nextASlot != 0);
img2colv2_cbuf_to_ca(reinterpret_cast<__ca__ half *>(nextASlot ? ASlotBytes : 0ULL),
reinterpret_cast<__cbuf__ half *>(gL1[g + 1]),
uint16_t(192), uint16_t(64), uint16_t(0), uint16_t(0),
1, 1, 3, 1, 1, 1, false, false, false, false, uint16_t(64));
SetMte1M(nextASlot != 0);
if (j + 1 == 2 && !wRestIssued && chCnt > 2) {
CrossCoreWaitFlag<2, PIPE_MTE2>(1);
copy_gm_to_cbuf(reinterpret_cast<__cbuf__ void *>(WL1Base + 2ULL * uint64_t(SlotBytes)),
reinterpret_cast<__gm__ void *>(wScratch + 2 * SlotHalfs),
(int8_t)0, uint16_t(1), uint16_t((chCnt - 2) * SlotBlocks32B),
uint16_t(0), uint16_t(0), (pad_t)0);
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
wRestIssued = true;
wRestWaitPending = true;
}
if (j + 1 == 2 && wRestWaitPending) {
WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
wRestWaitPending = false;
}
const int nextBSlot = bSlot ^ 1;
if (j >= 1) {
if (nextBSlot) WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
else WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
}
LoadChannelWide64ToL0B<HasBias>(nextBSlot, WL1Base + uint64_t(j + 1) * uint64_t(SlotBytes));
if (nextBSlot) SetFlag<HardEvent::MTE1_M>(EVENT_ID3);
else SetFlag<HardEvent::MTE1_M>(EVENT_ID2);
}
if (gIssued >= 4) WaitFixM4(cSlot);
WaitMte1M(aSlot != 0);
const uint64_t accByte = uint64_t(cSlot) * CSlotBytes;
if constexpr (HasBias) {
mad(reinterpret_cast<__cc__ float *>(accByte),
reinterpret_cast<__ca__ half *>(aSlot ? ASlotBytes : 0ULL),
reinterpret_cast<__cb__ half *>(bSlot ? BSlotBytes : 0ULL),
bSlot ? 256ULL : 0ULL,
uint16_t(64), uint16_t(192), uint16_t(64), 0, false, true, false);
} else {
mad(reinterpret_cast<__cc__ float *>(accByte),
reinterpret_cast<__ca__ half *>(aSlot ? ASlotBytes : 0ULL),
reinterpret_cast<__cb__ half *>(bSlot ? BSlotBytes : 0ULL),
uint16_t(64), uint16_t(192), uint16_t(64), 0, false, false, true);
}
SetMMte1(aSlot != 0);
if (lastB) {
if (bSlot) SetFlag<HardEvent::M_MTE1>(EVENT_ID3);
else SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
}
SyncMFix4(cSlot);
copy_matrix_cc_to_gm(yChBase + int64_t(b) * batchStrideHalfs,
reinterpret_cast<__cc__ float *>(accByte),
0, uint16_t(64), uint16_t(64), uint32_t(64), uint16_t(64),
0, QuantMode_t::F322F16, 0, false, true);
SetFixM4(cSlot);
++gIssued;
aSlot = nextASlot;
if (j == 1 && bi == 0 && !wRestIssued && chCnt > 2) {
CrossCoreWaitFlag<2, PIPE_MTE2>(1);
copy_gm_to_cbuf(reinterpret_cast<__cbuf__ void *>(WL1Base + 2ULL * uint64_t(SlotBytes)),
reinterpret_cast<__gm__ void *>(wScratch + 2 * SlotHalfs),
(int8_t)0, uint16_t(1), uint16_t((chCnt - 2) * SlotBlocks32B),
uint16_t(0), uint16_t(0), (pad_t)0);
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
wRestIssued = true;
wRestWaitPending = true;
}
if (lastChInGrp && bi == 0 && g + 2 < nGrp) {
LoadPairNd2Nz64(gL1[g + 2],
xBase + int64_t(gB0[g + 2]) * batchStrideHalfs + int64_t(gCh0[g + 2]) * Plane,
batchStrideHalfs, gBCnt[g + 2], gCnt[g + 2]);
if (gSlot) SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
else SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
}
}
bSlot ^= 1;
}
}
if (wRestWaitPending) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
if (gIssued >= 1) WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
if (gIssued >= 2) WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
if (chCnt >= 2) WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
const int drainFix = gIssued < 4 ? gIssued : 4;
for (int k = 0; k < drainFix; ++k) {
WaitFixM4(k);
}
}
}
static __aicore__ inline void LoadGeneralAlignedNd2Nz(
__gm__ half *wsPadCore, int idx0, int cnt, int mPad, uint64_t planeL1Bytes)
{
if ASCEND_IS_AIC {
const uint16_t matStride = uint16_t(cnt > 1 ? (mPad * 64) : 0);
copy_gm_to_cbuf_multi_nd2nz_b16(
reinterpret_cast<__cbuf__ half *>(uint64_t(idx0) * planeL1Bytes),
wsPadCore + int64_t(idx0) * int64_t(mPad) * 64LL,
uint8_t(0), uint16_t(cnt), uint16_t(mPad), uint16_t(64),
matStride, uint16_t(64), uint16_t(mPad), uint16_t(1), matStride);
}
}
template<bool HasBias>
__aicore__ inline void CubeImplWideGeneral(
__gm__ half *wsPadCore, __gm__ half *yPtr, __gm__ half *wScratch,
int batch, int channels, int h, int w, int begin, int end)
{
if ASCEND_IS_AIC {
constexpr uint64_t WL1Base = 409600ULL;
constexpr uint64_t ASlotBytes = 32768ULL;
constexpr uint64_t BSlotBytes = 24576ULL;
constexpr uint64_t CSlotBytes = 24576ULL;
constexpr int SlotBlocks32B = SlotBytes / 32;
const int mPad = (h + 15) & ~15;
const int plane = h * w;
const uint64_t planeL1Bytes = uint64_t(mPad) * 64ULL * 2ULL;
const int totalOwned = end - begin;
const int firstChannel = begin / batch;
const int lastChannel = (end - 1) / batch;
const int chCnt = lastChannel - firstChannel + 1;
const int w0Ch = (chCnt < 2) ? chCnt : 2;
const bool splitFirst = ((totalOwned & 1) == 1 && totalOwned >= 5 && mPad >= 16);
set_nd_para(1ULL);
PipeBarrier<PIPE_FIX>();
set_fmatrix(uint64_t(mPad) | (uint64_t(1) << 16) | (uint64_t(1) << 32) | (uint64_t(1) << 40));
set_padding(0ULL);
create_cb_matrix(reinterpret_cast<__cb__ half *>(0ULL), int64_t((96ULL << 16) | 1ULL), half(0));
PipeBarrier<PIPE_MTE1>();
CrossCoreWaitFlag<2, PIPE_MTE2>(0);
LoadGeneralAlignedNd2Nz(wsPadCore, 0, 1, mPad, planeL1Bytes);
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
copy_gm_to_cbuf(reinterpret_cast<__cbuf__ void *>(WL1Base),
reinterpret_cast<__gm__ void *>(wScratch),
(int8_t)0, uint16_t(1), uint16_t(w0Ch * SlotBlocks32B),
uint16_t(0), uint16_t(0), (pad_t)0);
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
if (!splitFirst && totalOwned >= 2) {
LoadGeneralAlignedNd2Nz(wsPadCore, 1, 1, mPad, planeL1Bytes);
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
}
WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
img2colv2_cbuf_to_ca(reinterpret_cast<__ca__ half *>(0ULL),
reinterpret_cast<__cbuf__ half *>(0ULL),
uint16_t(192), uint16_t(mPad), uint16_t(0), uint16_t(0),
1, 1, 3, 1, 1, 1, false, false, false, false, uint16_t(64));
SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
LoadChannelWide64ToL0B<HasBias>(0, WL1Base);
SetFlag<HardEvent::MTE1_M>(EVENT_ID2);
int aSlot = 0;
int bSlot = 0;
int l0bLoads = 1;
int curCh = firstChannel;
int curB = begin - curCh * batch;
bool waitB = true;
bool wRestPending = false;
for (int idx = 0; idx < totalOwned; ++idx) {
if (waitB) {
if (bSlot) WaitFlag<HardEvent::MTE1_M>(EVENT_ID3);
else WaitFlag<HardEvent::MTE1_M>(EVENT_ID2);
waitB = false;
}
const int nextIdx = idx + 1;
const bool hasNext = (nextIdx < totalOwned);
const int nextASlot = aSlot ^ 1;
const int gSlot = idx & 3;
int nextCh = curCh;
int nextB = curB + 1;
if (nextB == batch) {
nextB = 0;
++nextCh;
}
const bool chChanges = hasNext && (nextCh != curCh);
const bool deferNext1 = (splitFirst && idx == 0);
if (hasNext && !deferNext1) {
if (splitFirst) {
if (nextIdx == 3) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
else if (nextIdx == 7) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
else if (nextIdx == 11) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
} else {
if (nextIdx == 1) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
else if (nextIdx == 2) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
else if (nextIdx == 6) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
else if (nextIdx == 10) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
}
if (idx >= 1) WaitMMte1(nextASlot != 0);
img2colv2_cbuf_to_ca(reinterpret_cast<__ca__ half *>(nextASlot ? ASlotBytes : 0ULL),
reinterpret_cast<__cbuf__ half *>(uint64_t(nextIdx) * planeL1Bytes),
uint16_t(192), uint16_t(mPad), uint16_t(0), uint16_t(0),
1, 1, 3, 1, 1, 1, false, false, false, false, uint16_t(64));
SetMte1M(nextASlot != 0);
if (chChanges) {
const int nextRel = nextCh - firstChannel;
if (nextRel >= 2 && wRestPending) {
WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
wRestPending = false;
}
const int nextBSlot = bSlot ^ 1;
if (l0bLoads >= 2) {
if (nextBSlot) WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
else WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
}
LoadChannelWide64ToL0B<HasBias>(nextBSlot, WL1Base + uint64_t(nextRel) * uint64_t(SlotBytes));
if (nextBSlot) SetFlag<HardEvent::MTE1_M>(EVENT_ID3);
else SetFlag<HardEvent::MTE1_M>(EVENT_ID2);
++l0bLoads;
}
}
if (idx >= 4) WaitFixM4(gSlot);
WaitMte1M(aSlot != 0);
const uint64_t accByte = uint64_t(gSlot) * CSlotBytes;
if constexpr (HasBias) {
mad(reinterpret_cast<__cc__ float *>(accByte),
reinterpret_cast<__ca__ half *>(aSlot ? ASlotBytes : 0ULL),
reinterpret_cast<__cb__ half *>(bSlot ? BSlotBytes : 0ULL),
bSlot ? 256ULL : 0ULL,
uint16_t(mPad), uint16_t(192), uint16_t(64), 0, false, true, false);
} else {
mad(reinterpret_cast<__cc__ float *>(accByte),
reinterpret_cast<__ca__ half *>(aSlot ? ASlotBytes : 0ULL),
reinterpret_cast<__cb__ half *>(bSlot ? BSlotBytes : 0ULL),
uint16_t(mPad), uint16_t(192), uint16_t(64), 0, false, false, true);
}
SetMMte1(aSlot != 0);
if (chChanges || !hasNext) {
if (bSlot) SetFlag<HardEvent::M_MTE1>(EVENT_ID3);
else SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
}
SyncMFix4(gSlot);
copy_matrix_cc_to_gm(yPtr + (int64_t(curB) * channels + curCh) * plane,
reinterpret_cast<__cc__ float *>(accByte),
0, uint16_t(w), uint16_t(h), uint32_t(w), uint16_t(mPad),
0, QuantMode_t::F322F16, 0, false, true);
SetFixM4(gSlot);
if (splitFirst) {
constexpr bool deferWeightRest = false;
if (idx == 0) {
CrossCoreWaitFlag<2, PIPE_MTE2>(1);
LoadGeneralAlignedNd2Nz(wsPadCore, 1, 2, mPad, planeL1Bytes);
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
if (!deferWeightRest && chCnt > 2) {
copy_gm_to_cbuf(reinterpret_cast<__cbuf__ void *>(WL1Base + 2ULL * uint64_t(SlotBytes)),
reinterpret_cast<__gm__ void *>(wScratch + 2 * SlotHalfs),
(int8_t)0, uint16_t(1), uint16_t((chCnt - 2) * SlotBlocks32B),
uint16_t(0), uint16_t(0), (pad_t)0);
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
wRestPending = true;
}
WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
img2colv2_cbuf_to_ca(reinterpret_cast<__ca__ half *>(ASlotBytes),
reinterpret_cast<__cbuf__ half *>(planeL1Bytes),
uint16_t(192), uint16_t(mPad), uint16_t(0), uint16_t(0),
1, 1, 3, 1, 1, 1, false, false, false, false, uint16_t(64));
SetMte1M(true);
if (chChanges) {
LoadChannelWide64ToL0B<HasBias>(1, WL1Base + uint64_t(SlotBytes));
SetFlag<HardEvent::MTE1_M>(EVENT_ID3);
++l0bLoads;
}
} else if (idx == 1 && totalOwned > 3) {
CrossCoreWaitFlag<2, PIPE_MTE2>(2);
const int cnt2 = (totalOwned < 7 ? totalOwned : 7) - 3;
LoadGeneralAlignedNd2Nz(wsPadCore, 3, cnt2, mPad, planeL1Bytes);
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
if (deferWeightRest && chCnt > 2) {
copy_gm_to_cbuf(reinterpret_cast<__cbuf__ void *>(WL1Base + 2ULL * uint64_t(SlotBytes)),
reinterpret_cast<__gm__ void *>(wScratch + 2 * SlotHalfs),
(int8_t)0, uint16_t(1), uint16_t((chCnt - 2) * SlotBlocks32B),
uint16_t(0), uint16_t(0), (pad_t)0);
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
wRestPending = true;
}
} else if (idx == 4 && totalOwned > 7) {
CrossCoreWaitFlag<2, PIPE_MTE2>(3);
const int cnt3 = (totalOwned < 11 ? totalOwned : 11) - 7;
LoadGeneralAlignedNd2Nz(wsPadCore, 7, cnt3, mPad, planeL1Bytes);
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
} else if (idx == 8 && totalOwned > 11) {
CrossCoreWaitFlag<2, PIPE_MTE2>(4);
LoadGeneralAlignedNd2Nz(wsPadCore, 11, totalOwned - 11, mPad, planeL1Bytes);
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
}
} else {
if (idx == 0 && totalOwned > 2) {
CrossCoreWaitFlag<2, PIPE_MTE2>(1);
const int cnt1 = (totalOwned < 6 ? totalOwned : 6) - 2;
LoadGeneralAlignedNd2Nz(wsPadCore, 2, cnt1, mPad, planeL1Bytes);
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
if (chCnt > 2) {
copy_gm_to_cbuf(reinterpret_cast<__cbuf__ void *>(WL1Base + 2ULL * uint64_t(SlotBytes)),
reinterpret_cast<__gm__ void *>(wScratch + 2 * SlotHalfs),
(int8_t)0, uint16_t(1), uint16_t((chCnt - 2) * SlotBlocks32B),
uint16_t(0), uint16_t(0), (pad_t)0);
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
wRestPending = true;
}
} else if (idx == 3 && totalOwned > 6) {
CrossCoreWaitFlag<2, PIPE_MTE2>(2);
const int cnt2 = (totalOwned < 10 ? totalOwned : 10) - 6;
LoadGeneralAlignedNd2Nz(wsPadCore, 6, cnt2, mPad, planeL1Bytes);
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
} else if (idx == 7 && totalOwned > 10) {
CrossCoreWaitFlag<2, PIPE_MTE2>(3);
LoadGeneralAlignedNd2Nz(wsPadCore, 10, totalOwned - 10, mPad, planeL1Bytes);
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
}
}
aSlot = nextASlot;
if (chChanges) {
bSlot ^= 1;
waitB = true;
}
curCh = nextCh;
curB = nextB;
}
if (wRestPending) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
if (totalOwned >= 1) WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
if (totalOwned >= 2) WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
if (l0bLoads >= 2) WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
const int drainFix = totalOwned < 4 ? totalOwned : 4;
for (int k = 0; k < drainFix; ++k) {
WaitFixM4(k);
}
}
}
template<bool HasBias>
__aicore__ inline void CubeWideGeneralEntry(
GM_ADDR x, GM_ADDR y, GM_ADDR workspace, uint64_t packet, uint64_t extra)
{
if ASCEND_IS_AIC {
(void)x;
const int batch = int(packet & 65535);
const int channels = int((packet >> 16) & 65535);
const int h = int((packet >> 32) & 255);
const int w = int((packet >> 40) & 255);
const int cores = int((packet >> 48) & 255);
const int owner = DwMapOwner20(GetBlockIdx(), cores);
const int maxChannels = int(extra & 65535);
const int aicChannels = int((extra >> 16) & 65535);
const int total = batch * aicChannels;
const int q = total / cores;
const int r = total % cores;
const int begin = owner * q + (owner < r ? owner : r);
const int end = begin + q + (owner < r ? 1 : 0);
if (begin >= end) return;
auto *yPtr = reinterpret_cast<__gm__ half *>(y);
auto *wScratch = reinterpret_cast<__gm__ half *>(
workspace + int64_t(owner) * int64_t(maxChannels) * SlotBytes);
const int maxPlanes = (total + cores - 1) / cores;
const int mPad = (h + 15) & ~15;
const int64_t wsPadPoolOff = (int64_t(cores) * int64_t(maxChannels) * SlotBytes + 511LL) & ~511LL;
auto *wsPadCore = reinterpret_cast<__gm__ half *>(workspace + wsPadPoolOff) +
int64_t(owner) * int64_t(maxPlanes) * int64_t(mPad) * 64LL;
CubeImplWideGeneral<HasBias>(wsPadCore, yPtr, wScratch, batch, channels, h, w, begin, end);
}
}
template<bool HasBias>
__aicore__ inline void CubeFast64Entry(
GM_ADDR x, GM_ADDR y, GM_ADDR workspace, uint64_t packet, uint64_t extra)
{
if ASCEND_IS_AIC {
const int owner = GetBlockIdx();
const int batch = int(packet & 65535);
const int channels = int((packet >> 16) & 65535);
const int cores = int((packet >> 48) & 255);
const int maxChannels = int(extra & 65535);
const int aicChannels = int((extra >> 16) & 65535);
const int total = batch * aicChannels;
const int q = total / cores;
const int r = total % cores;
const int begin = owner * q + (owner < r ? owner : r);
const int end = begin + q + (owner < r ? 1 : 0);
if (begin >= end) return;
auto *xPtr = reinterpret_cast<__gm__ half *>(x);
auto *yPtr = reinterpret_cast<__gm__ half *>(y);
auto *wScratch = reinterpret_cast<__gm__ half *>(
workspace + int64_t(owner) * int64_t(maxChannels) * SlotBytes);
const int firstChannel = begin / batch;
const int lastChannel = (end - 1) / batch;
const int firstBatch = begin - firstChannel * batch;
const int lastBatch = (end - 1) - lastChannel * batch;
const int chCnt = lastChannel - firstChannel + 1;
const int totalOwned = end - begin;
if (__builtin_expect(firstBatch == 0 && lastBatch == batch - 1 && batch <= 12 && chCnt <= 24, 1)) {
CubeImplWide64<HasBias>(xPtr, yPtr, wScratch, batch, channels, firstChannel, chCnt);
} else if (batch >= 2 && batch <= 12 && chCnt <= 24 && totalOwned <= 50) {
CubeImplWide64Grouped<HasBias>(xPtr, yPtr, wScratch, batch, channels, begin, end);
} else {
CubeImplCachedTwoSignalFallback<HasBias>(x, y, workspace, packet, extra);
}
}
}
template<bool HasBias, bool ThreeParts>
__aicore__ __attribute__((noinline)) void CubeImplCachedGeneral(
GM_ADDR x, GM_ADDR y, GM_ADDR workspace, uint64_t packet, uint64_t extra)
{
CubeImplCachedCore<HasBias, ThreeParts, false>(x, y, workspace, packet, extra);
}
template<bool HasBias>
__aicore__ __attribute__((noinline)) void CubeImplStreamed(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, uint64_t packet, uint64_t extra)
{
const int owner = GetBlockIdx();
const Geometry geometry(packet, extra, owner);
const int totalPlanes = geometry.end - geometry.begin;
if (totalPlanes <= 0) return;
const int plane = geometry.height * geometry.width;
const int positions = plane / Columns;
const int packedWidth = geometry.width / Columns;
auto *scratch = workspace + int64_t(owner) * int64_t(geometry.maxChannels) * SlotBytes;
const int firstChannel = geometry.begin / geometry.batch;
const int lastChannel = (geometry.end - 1) / geometry.batch;
const int firstBatch = geometry.begin - firstChannel * geometry.batch;
const int lastBatch = (geometry.end - 1) - lastChannel * geometry.batch;
const int channelCount = lastChannel - firstChannel + 1;
GlobalTensor<half> input, packedWeights, output;
input.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x));
packedWeights.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(scratch));
output.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y));
constexpr int ImgBufBytes = 327680;
constexpr int WL1Base = ImgBufBytes;
constexpr int MaxGroup = 4;
constexpr int GroupFloats = MaxGroup * MaxPlane;
static_assert(WL1Base + DwSpatialBtMaxChannelsPerCube * SlotBytes <= 524288, "L1 capacity");
static_assert(2 * GroupFloats * sizeof(float) <= 131072, "128 KB L0C capacity");
LocalTensor<half> imgAll(TPosition::A1, 0, ImgBufBytes / sizeof(half));
LocalTensor<half> wL1All(TPosition::B1, WL1Base, DwSpatialBtMaxChannelsPerCube * SlotHalfs);
LocalTensor<half> a2_0(TPosition::A2, 0, ASlotElements);
LocalTensor<half> a2_1(TPosition::A2, ASlotElements * sizeof(half), ASlotElements);
LocalTensor<half> b2_0(TPosition::B2, 0, WeightElements);
LocalTensor<half> b2_1(TPosition::B2, WeightElements * sizeof(half), WeightElements);
LocalTensor<float> biasC2_0(TPosition::C2, 0, 16);
LocalTensor<float> biasC2_1(TPosition::C2, 128, 16);
LocalTensor<float> accum0(TPosition::CO1, 0, GroupFloats);
LocalTensor<float> accum1(TPosition::CO1, GroupFloats * sizeof(float), GroupFloats);
const bool allBatchesUsed = totalPlanes >= geometry.batch;
const int numBatches = allBatchesUsed ? geometry.batch : totalPlanes;
const bool threeParts = positions > 224;
const int m0 = threeParts ? 96 : (((positions / 2) + 15) & ~15);
const int m1 = threeParts ? 96 : (positions - m0);
const int m2 = threeParts ? (positions - m0 - m1) : 0;
uint8_t padding[4] = {1, 1, 1, 1};
SetFmatrix(uint16_t(geometry.height), uint16_t(packedWidth), padding, FmatrixMode::FMATRIX_LEFT);
SetLoadDataPaddingValue(half(0));
LoadData3DParamsV2<half> load(padding, uint16_t(geometry.height), uint16_t(packedWidth),
Columns, FullK, uint16_t(m0), 0, 0, 1, 1, 3, 3, 1, 1, false, false, half(0));
LoadData2DParams weightLoad{};
weightLoad.repeatTimes = WeightBlocks;
weightLoad.srcStride = 1;
int curB, curCStart, curCnt, curL1Start;
BatchSliceInfo(0, allBatchesUsed, geometry.begin, geometry.batch,
firstChannel, lastChannel, firstBatch, lastBatch,
curB, curCStart, curCnt, curL1Start);
{
const int64_t off0 = (int64_t(curB) * geometry.channels + curCStart) * plane;
DataCopy(imgAll[curL1Start * plane], input[off0], curCnt * plane);
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
}
WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
load.mStartPt = 0;
load.mExtension = uint16_t(m0);
LoadData<half, DwCubeTail::DW_KEEP_LOAD3D_CONFIG>(a2_0, imgAll[curL1Start * plane], load);
SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
int loadedPairs = 1;
int readyPairs = 1;
CrossCoreWaitFlag<2, PIPE_MTE2>(0);
const int pair0Ch = channelCount >= 2 ? 2 : 1;
DataCopy(wL1All, packedWeights, pair0Ch * SlotHalfs);
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
if (numBatches >= 2) {
int b1, cs1, cnt1, l11;
BatchSliceInfo(1, allBatchesUsed, geometry.begin, geometry.batch,
firstChannel, lastChannel, firstBatch, lastBatch, b1, cs1, cnt1, l11);
const int64_t off1 = (int64_t(b1) * geometry.channels + cs1) * plane;
DataCopy(imgAll[l11 * plane], input[off1], cnt1 * plane);
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
}
WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
const int rel0 = curCStart - firstChannel;
LoadData(b2_0, wL1All[rel0 * SlotHalfs], weightLoad);
if constexpr (HasBias) {
LocalTensor<float> biasSrc(TPosition::C1, WL1Base + rel0 * SlotBytes + 4608, 16);
DataCopy(biasC2_0, biasSrc, DataCopyParams{1, 1, 0, 0});
}
SetFlag<HardEvent::MTE1_M>(EVENT_ID2);
uint32_t aReleaseMask = 0u;
uint32_t gPendingMask = 0u;
uint32_t b2ReadyMask = 1u;
uint32_t b2ReleaseMask = 0u;
int aSlot = 0;
int bSlot = 0;
int gSlot = 0;
int curRel = rel0;
int curS = 0;
int curJ = 0;
for (int iter = 0; iter < totalPlanes; ++iter) {
const auto gEv = gSlot ? EVENT_ID1 : EVENT_ID0;
const auto bEv = bSlot ? EVENT_ID3 : EVENT_ID2;
const int nextBSlot = 1 - bSlot;
const auto nextBEv = nextBSlot ? EVENT_ID3 : EVENT_ID2;
const int inGroup = curJ & 3;
const int groupBase = curJ & ~3;
const int groupRem = curCnt - groupBase;
const int gLen = groupRem < MaxGroup ? groupRem : MaxGroup;
const bool groupStart = (inGroup == 0);
const bool groupEnd = (inGroup + 1 == gLen);
const bool lastInBatch = (curJ + 1 == curCnt);
const bool hasNext = (iter + 1 < totalPlanes);
int nextS = curS;
int nextJ = curJ + 1;
int nextB = curB, nextCStart = curCStart, nextCnt = curCnt, nextL1Start = curL1Start;
if (hasNext && lastInBatch) {
nextS = curS + 1;
nextJ = 0;
BatchSliceInfo(nextS, allBatchesUsed, geometry.begin, geometry.batch,
firstChannel, lastChannel, firstBatch, lastBatch,
nextB, nextCStart, nextCnt, nextL1Start);
}
const int nextRel = hasNext ? (nextCStart + nextJ - firstChannel) : curRel;
const bool weightChanges = hasNext && (nextRel != curRel);
auto srcImg = imgAll[(curL1Start + curJ) * plane];
auto bCur = bSlot ? b2_1 : b2_0;
auto biasCur = bSlot ? biasC2_1 : biasC2_0;
auto accGroup = gSlot ? accum1 : accum0;
auto accCur = accGroup[inGroup * plane];
if (weightChanges) {
const int needPair = nextRel >> 1;
while (loadedPairs <= needPair) {
CrossCoreWaitFlag<2, PIPE_MTE2>(uint16_t(loadedPairs));
const int r0 = 2 * loadedPairs;
const int nCh = (r0 + 1 < channelCount) ? 2 : 1;
DataCopy(wL1All[r0 * SlotHalfs], packedWeights[r0 * SlotHalfs], nCh * SlotHalfs);
++loadedPairs;
}
if (readyPairs < loadedPairs) {
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
}
}
const int s0 = aSlot;
const int s1 = aSlot ^ 1;
const auto ev0 = s0 ? EVENT_ID1 : EVENT_ID0;
const auto ev1 = s1 ? EVENT_ID1 : EVENT_ID0;
auto a0 = s0 ? a2_1 : a2_0;
auto a1 = s1 ? a2_1 : a2_0;
if (aReleaseMask & (1u << s1)) {
WaitFlag<HardEvent::M_MTE1>(ev1);
aReleaseMask &= ~(1u << s1);
}
load.mStartPt = uint16_t(m0);
load.mExtension = uint16_t(m1);
LoadData<half, DwCubeTail::DW_KEEP_LOAD3D_CONFIG>(a1, srcImg, load);
SetFlag<HardEvent::MTE1_M>(ev1);
if (groupStart && (gPendingMask & (1u << gSlot))) {
WaitFlag<HardEvent::FIX_M>(gEv);
gPendingMask &= ~(1u << gSlot);
}
WaitFlag<HardEvent::MTE1_M>(ev0);
if (b2ReadyMask & (1u << bSlot)) {
WaitFlag<HardEvent::MTE1_M>(bEv);
b2ReadyMask &= ~(1u << bSlot);
}
MmadParams math{};
math.m = uint16_t(m0);
math.n = Columns;
math.k = FullK;
if constexpr (HasBias) {
math.cmatrixInitVal = false;
Mmad(accCur, a0, bCur, biasCur, math);
} else {
math.cmatrixInitVal = true;
Mmad(accCur, a0, bCur, math);
}
SetFlag<HardEvent::M_MTE1>(ev0);
aReleaseMask |= (1u << s0);
if (threeParts) {
WaitFlag<HardEvent::M_MTE1>(ev0);
aReleaseMask &= ~(1u << s0);
load.mStartPt = uint16_t(m0 + m1);
load.mExtension = uint16_t(m2);
LoadData<half, DwCubeTail::DW_KEEP_LOAD3D_CONFIG>(a0, srcImg, load);
SetFlag<HardEvent::MTE1_M>(ev0);
WaitFlag<HardEvent::MTE1_M>(ev1);
math.m = uint16_t(m1);
if constexpr (HasBias) {
Mmad(accCur[m0 * Columns], a1, bCur, biasCur, math);
} else {
Mmad(accCur[m0 * Columns], a1, bCur, math);
}
SetFlag<HardEvent::M_MTE1>(ev1);
aReleaseMask |= (1u << s1);
if (weightChanges) {
if (readyPairs < loadedPairs) {
WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
readyPairs = loadedPairs;
}
if (b2ReleaseMask & (1u << nextBSlot)) {
WaitFlag<HardEvent::M_MTE1>(nextBEv);
b2ReleaseMask &= ~(1u << nextBSlot);
}
LoadData(nextBSlot ? b2_1 : b2_0, wL1All[nextRel * SlotHalfs], weightLoad);
if constexpr (HasBias) {
LocalTensor<float> biasSrc(TPosition::C1, WL1Base + nextRel * SlotBytes + 4608, 16);
DataCopy(nextBSlot ? biasC2_1 : biasC2_0, biasSrc, DataCopyParams{1, 1, 0, 0});
}
SetFlag<HardEvent::MTE1_M>(nextBEv);
b2ReadyMask |= (1u << nextBSlot);
}
if (hasNext) {
if (lastInBatch) {
const auto nextImgEv = (nextS & 1) ? EVENT_ID5 : EVENT_ID4;
WaitFlag<HardEvent::MTE2_MTE1>(nextImgEv);
if (nextS + 1 < numBatches) {
int be, cse, cnte, l1e;
BatchSliceInfo(nextS + 1, allBatchesUsed, geometry.begin, geometry.batch,
firstChannel, lastChannel, firstBatch, lastBatch, be, cse, cnte, l1e);
const int64_t offEnq = (int64_t(be) * geometry.channels + cse) * plane;
DataCopy(imgAll[l1e * plane], input[offEnq], cnte * plane);
SetFlag<HardEvent::MTE2_MTE1>(((nextS + 1) & 1) ? EVENT_ID5 : EVENT_ID4);
}
}
WaitFlag<HardEvent::M_MTE1>(ev1);
aReleaseMask &= ~(1u << s1);
load.mStartPt = 0;
load.mExtension = uint16_t(m0);
LoadData<half, DwCubeTail::DW_KEEP_LOAD3D_CONFIG>(a1, imgAll[(nextL1Start + nextJ) * plane], load);
SetFlag<HardEvent::MTE1_M>(ev1);
aSlot = s1;
}
WaitFlag<HardEvent::MTE1_M>(ev0);
math.m = uint16_t(m2);
if constexpr (HasBias) {
Mmad(accCur[(m0 + m1) * Columns], a0, bCur, biasCur, math);
} else {
Mmad(accCur[(m0 + m1) * Columns], a0, bCur, math);
}
SetFlag<HardEvent::M_MTE1>(ev0);
aReleaseMask |= (1u << s0);
} else {
if (weightChanges) {
if (readyPairs < loadedPairs) {
WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
readyPairs = loadedPairs;
}
if (b2ReleaseMask & (1u << nextBSlot)) {
WaitFlag<HardEvent::M_MTE1>(nextBEv);
b2ReleaseMask &= ~(1u << nextBSlot);
}
LoadData(nextBSlot ? b2_1 : b2_0, wL1All[nextRel * SlotHalfs], weightLoad);
if constexpr (HasBias) {
LocalTensor<float> biasSrc(TPosition::C1, WL1Base + nextRel * SlotBytes + 4608, 16);
DataCopy(nextBSlot ? biasC2_1 : biasC2_0, biasSrc, DataCopyParams{1, 1, 0, 0});
}
SetFlag<HardEvent::MTE1_M>(nextBEv);
b2ReadyMask |= (1u << nextBSlot);
}
if (hasNext) {
if (lastInBatch) {
const auto nextImgEv = (nextS & 1) ? EVENT_ID5 : EVENT_ID4;
WaitFlag<HardEvent::MTE2_MTE1>(nextImgEv);
if (nextS + 1 < numBatches) {
int be, cse, cnte, l1e;
BatchSliceInfo(nextS + 1, allBatchesUsed, geometry.begin, geometry.batch,
firstChannel, lastChannel, firstBatch, lastBatch, be, cse, cnte, l1e);
const int64_t offEnq = (int64_t(be) * geometry.channels + cse) * plane;
DataCopy(imgAll[l1e * plane], input[offEnq], cnte * plane);
SetFlag<HardEvent::MTE2_MTE1>(((nextS + 1) & 1) ? EVENT_ID5 : EVENT_ID4);
}
}
WaitFlag<HardEvent::M_MTE1>(ev0);
aReleaseMask &= ~(1u << s0);
load.mStartPt = 0;
load.mExtension = uint16_t(m0);
LoadData<half, DwCubeTail::DW_KEEP_LOAD3D_CONFIG>(a0, imgAll[(nextL1Start + nextJ) * plane], load);
SetFlag<HardEvent::MTE1_M>(ev0);
aSlot = s0;
}
WaitFlag<HardEvent::MTE1_M>(ev1);
math.m = uint16_t(m1);
if constexpr (HasBias) {
Mmad(accCur[m0 * Columns], a1, bCur, biasCur, math);
} else {
Mmad(accCur[m0 * Columns], a1, bCur, math);
}
SetFlag<HardEvent::M_MTE1>(ev1);
aReleaseMask |= (1u << s1);
}
if (weightChanges) {
SetFlag<HardEvent::M_MTE1>(bEv);
b2ReleaseMask |= (1u << bSlot);
bSlot = nextBSlot;
curRel = nextRel;
}
if (groupEnd) {
SetFlag<HardEvent::M_FIX>(gEv);
WaitFlag<HardEvent::M_FIX>(gEv);
FixpipeParamsV220 store{};
store.mSize = uint16_t(gLen * positions);
store.nSize = Columns;
store.srcStride = uint16_t(gLen * positions);
store.dstStride = uint16_t(gLen * positions);
store.quantPre = QuantMode_t::F322F16;
store.deqScalar = 0x3f800000;
const int64_t groupOutOff = (int64_t(curB) * geometry.channels + curCStart + groupBase) * plane;
Fixpipe<half, float, CFG_NZ>(output[groupOutOff], accGroup, store);
SetFlag<HardEvent::FIX_M>(gEv);
gPendingMask |= (1u << gSlot);
gSlot ^= 1;
}
curS = nextS;
curJ = nextJ;
curB = nextB;
curCStart = nextCStart;
curCnt = nextCnt;
curL1Start = nextL1Start;
}
if (aReleaseMask & 1u) WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
if (aReleaseMask & 2u) WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
if (gPendingMask & 1u) WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
if (gPendingMask & 2u) WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
if (b2ReleaseMask & 1u) WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
if (b2ReleaseMask & 2u) WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
}
__aicore__ inline void Cube(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, uint64_t packet, uint64_t extra)
{
const int owner = GetBlockIdx();
const int batch = int(packet & 65535);
const int height = int((packet >> 32) & 255);
const int width = int((packet >> 40) & 255);
const int cores = int((packet >> 48) & 255);
const bool hasBias = ((packet >> 56) & 1) != 0;
const int aicChannels = int((extra >> 16) & 65535);
const int total = batch * aicChannels;
const int q = total / cores;
const int r = total % cores;
const int begin = owner * q + (owner < r ? owner : r);
const int end = begin + q + (owner < r ? 1 : 0);
if (begin >= end) return;
const int firstChannel = begin / batch;
const int lastChannel = (end - 1) / batch;
const int channelCount = lastChannel - firstChannel + 1;
if (channelCount <= 14 && (end - begin) >= batch) {
if (height == 64 && width == 64) {
if (hasBias) CubeImplCachedCore<true, true, true>(x, y, workspace, packet, extra);
else CubeImplCachedCore<false, true, true>(x, y, workspace, packet, extra);
} else if ((height * width) / Columns > 224) {
if (hasBias) CubeImplCachedGeneral<true, true>(x, y, workspace, packet, extra);
else CubeImplCachedGeneral<false, true>(x, y, workspace, packet, extra);
} else {
if (hasBias) CubeImplCachedGeneral<true, false>(x, y, workspace, packet, extra);
else CubeImplCachedGeneral<false, false>(x, y, workspace, packet, extra);
}
} else {
if (hasBias) CubeImplStreamed<true>(x, y, workspace, packet, extra);
else CubeImplStreamed<false>(x, y, workspace, packet, extra);
}
}
}
#endif
