#include "group_norm.h"
#include "matmul_intf.h"
#include "group_norm_tiling_key.h"
template<bool F> struct ResidentElement {using Type=half;};
template<> struct ResidentElement<true> {using Type=float;};
template<uint32_t Mode> __aicore__ inline void LoadSmallTiling(GM_ADDR address,GroupNormTilingData& t) {
    auto src=reinterpret_cast<__gm__ const SmallGroupNormTilingData*>(address);
    t.spatial=src->spatial;t.groupSize=src->groupSize;t.groups=src->groups;
    t.channelsPerGroup=src->channelsPerGroup;t.totalGroups=src->totalGroups;t.tile=src->tile;
    t.epsilon=src->epsilon;t.invGroupSize=src->invGroupSize;
    t.blocks=AscendC::GetBlockNum();t.parts=1;t.batchRows=1;t.channelTile=0;
    t.resident=Mode==3?2:Mode==7?6:0;t.flags=Mode==11?16:0;
}
template<class T,uint32_t Mode,bool SingleWave=false> __aicore__ inline void RunGroupEntry(GM_ADDR xp,GM_ADDR gp,GM_ADDR bp,
    GM_ADDR yp,GM_ADDR workspace,GroupNormTilingData& t) {
    if constexpr(Mode==7 || Mode==11 || Mode==15 || Mode==16 || Mode==17 || Mode==19 || Mode==20 || Mode==21) {
        AscendC::GlobalTensor<T> x,y;
        AscendC::GlobalTensor<float> g,b;
        x.SetGlobalBuffer((__gm__ T*)xp);y.SetGlobalBuffer((__gm__ T*)yp);
        g.SetGlobalBuffer((__gm__ float*)gp);b.SetGlobalBuffer((__gm__ float*)bp);
        if constexpr(SingleWave && Mode==17 && AscendC::IsSameType<T,float>::value)NsGroupNorm::RunRegisterGroup(x,y,g,b,t);
        else if constexpr(SingleWave)NsGroupNorm::RunShortSingleWave<T,Mode>(x,y,g,b,t);
        else if constexpr(Mode==21)NsGroupNorm::RunHalfResidentCandidate(x,y,g,b,t);
        else if constexpr(Mode==7)NsGroupNorm::RunSingleton<T>(x,y,g,b,t);
        else if constexpr(Mode==15)NsGroupNorm::RunShortFlat<T>(x,y,g,b,t);
        else if constexpr(Mode==16)NsGroupNorm::RunShortPadded<T>(x,y,g,b,t);
        else if constexpr(Mode==19)NsGroupNorm::RunPackedGroups<T>(x,y,g,b,t);
        else if constexpr(Mode==20)NsGroupNorm::RunPaddedRetained<T>(x,y,g,b,t);
        else if constexpr(Mode==17) {
            NsGroupNorm::RunShortPairs<T>(x,y,g,b,t);
        }
        else NsGroupNorm::RunShortTiny<T>(x,y,g,b,t);
    } else {
        NsGroupNorm::GroupNorm<T,(Mode==1 || Mode==10),Mode> op;
        op.Init(xp,gp,bp,yp,&t,(Mode==1 || Mode==10 || Mode==14 || Mode==18)?AscendC::GetUserWorkspace(workspace):nullptr);
        op.Process();
    }
}

template <uint32_t entryMode>
__global__ __aicore__ void group_norm(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    constexpr uint32_t schMode=entryMode<8?entryMode+80:entryMode<88?entryMode-8:entryMode;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(88,KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(91,KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(90,KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(126,KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(10, KERNEL_TYPE_MIX_AIV_1_0);
    KERNEL_TASK_TYPE(11, KERNEL_TYPE_MIX_AIV_1_0);
    KERNEL_TASK_TYPE(28, KERNEL_TYPE_MIX_AIV_1_0);
    KERNEL_TASK_TYPE(29, KERNEL_TYPE_MIX_AIV_1_0);
    KERNEL_TASK_TYPE(36, KERNEL_TYPE_MIX_AIV_1_0);
    KERNEL_TASK_TYPE(37, KERNEL_TYPE_MIX_AIV_1_0);
    KERNEL_TASK_TYPE(50, KERNEL_TYPE_MIX_AIV_1_0);
    KERNEL_TASK_TYPE(51, KERNEL_TYPE_MIX_AIV_1_0);
    
    KERNEL_TASK_TYPE(57, KERNEL_TYPE_MIX_AIV_1_0);

    if constexpr(schMode>=118 && schMode<126) {if(AscendC::GetBlockIdx()!=0)return;}
    AscendC::InitSocState();
    REGISTER_TILING_DEFAULT(ReplicatedGroupNormTilingData);
    GroupNormTilingData tilingData;
    if constexpr(schMode==127) {
        NsGroupNorm::LoadGroupNormTiling<9>(tiling,tilingData);
        NsGroupNorm::GroupNorm<half,false,9> op;op.Init(x,gamma,beta,y,&tilingData);op.ProcessHalfTail();return;
    } else if constexpr(schMode==117) {
        NsGroupNorm::LoadGroupNormTiling<13>(tiling,tilingData);tilingData.tile=16384;tilingData.parts=3;
        RunGroupEntry<float,13>(x,gamma,beta,y,workspace,tilingData);return;
    } else if constexpr(schMode>=118 && schMode<126) {
        AscendC::GlobalTensor<float> gx,gy,gg,gb;
        gx.SetGlobalBuffer((__gm__ float*)x);gy.SetGlobalBuffer((__gm__ float*)y);gg.SetGlobalBuffer((__gm__ float*)gamma);gb.SetGlobalBuffer((__gm__ float*)beta);
        NsGroupNorm::RunRegisterEight<(1U<<((schMode-118)%4)),2,true,(schMode>=122),true>(gx,gy,gg,gb,tilingData,tiling);return;
    } else if constexpr(schMode==116) {
        LoadSmallTiling<3>(tiling,tilingData);
        AscendC::GlobalTensor<half> gx,gy;AscendC::GlobalTensor<float> gg,gb;
        gx.SetGlobalBuffer((__gm__ half*)x);gy.SetGlobalBuffer((__gm__ half*)y);gg.SetGlobalBuffer((__gm__ float*)gamma);gb.SetGlobalBuffer((__gm__ float*)beta);
        NsGroupNorm::RunDenseResident(gx,gy,gg,gb,tilingData);return;
    } else if constexpr(schMode>=108 && schMode<116) {
        LoadSmallTiling<3>(tiling+(AscendC::GetBlockIdx()&1)*512,tilingData);
        AscendC::GlobalTensor<half> gx,gy;AscendC::GlobalTensor<float> gg,gb;
        gx.SetGlobalBuffer((__gm__ half*)x);gy.SetGlobalBuffer((__gm__ half*)y);gg.SetGlobalBuffer((__gm__ float*)gamma);gb.SetGlobalBuffer((__gm__ float*)beta);
        NsGroupNorm::RunVectorResident<half,schMode-107>(gx,gy,gg,gb,tilingData);return;
    } else if constexpr(schMode>=92 && schMode<108) {
        AscendC::GlobalTensor<float> gx,gy,gg,gb;
        gx.SetGlobalBuffer((__gm__ float*)x);gy.SetGlobalBuffer((__gm__ float*)y);gg.SetGlobalBuffer((__gm__ float*)gamma);gb.SetGlobalBuffer((__gm__ float*)beta);
        NsGroupNorm::RunChannelResident<(512U<<((schMode-92)%4)),true,(1U<<((schMode-92)/4)),true>(gx,gy,gg,gb,tilingData,tiling);return;
    } else if constexpr((schMode>=88 && schMode<92) || schMode==126) {
        NsGroupNorm::LoadGroupNormTiling<9>(tiling,tilingData);
        if constexpr(schMode==88 || schMode==90 || schMode==91 || schMode==126) {if ASCEND_IS_AIC {
            if constexpr(schMode==126)NsGroupNorm::CubeAlignedHalfMoments(x,AscendC::GetUserWorkspace(workspace),tilingData);
            if constexpr(schMode==91)NsGroupNorm::CubeStageMoments(x,y,AscendC::GetUserWorkspace(workspace),tilingData);
            if constexpr(schMode==90)NsGroupNorm::CubeGroupMoments(x,AscendC::GetUserWorkspace(workspace),tilingData);
            if constexpr(schMode==88)NsGroupNorm::CubePairMoments(x,AscendC::GetUserWorkspace(workspace),tilingData);
            return;
        }}
        if constexpr(schMode==88)NsGroupNorm::RunLargePairFloat<float>(x,gamma,beta,y,AscendC::GetUserWorkspace(workspace),tilingData);
        if constexpr(schMode==126)NsGroupNorm::RunAlignedHalf<half>(x,gamma,beta,y,AscendC::GetUserWorkspace(workspace),tilingData);
        if constexpr(schMode==90) {
            if(tilingData.tile==16384)NsGroupNorm::RunLargePairHalf<half,16384>(x,gamma,beta,y,AscendC::GetUserWorkspace(workspace),tilingData);
            else NsGroupNorm::RunLargePairHalf<half>(x,gamma,beta,y,AscendC::GetUserWorkspace(workspace),tilingData);
        }
        if constexpr(schMode==89 || schMode==91) {
            bool correct;
            if constexpr(schMode==89)correct=NsGroupNorm::RunLargeChannelFloat<float>(x,gamma,beta,y,tilingData);
            else correct=NsGroupNorm::RunLargeStageFloat<float>(x,gamma,beta,y,AscendC::GetUserWorkspace(workspace),tilingData);
            if(!correct) {NsGroupNorm::GroupNorm<float,false,9> op;op.Init(x,gamma,beta,y,&tilingData);op.Process();}
        }
        return;
    } else if constexpr(schMode>=72 && schMode<76) {
        AscendC::GlobalTensor<float> gx,gy,gg,gb;
        gx.SetGlobalBuffer((__gm__ float*)x);gy.SetGlobalBuffer((__gm__ float*)y);gg.SetGlobalBuffer((__gm__ float*)gamma);gb.SetGlobalBuffer((__gm__ float*)beta);
        NsGroupNorm::RunChannelResident<(512U<<(schMode-72)),true>(gx,gy,gg,gb,tilingData,tiling);return;
    } else if constexpr((schMode>=60 && schMode<64) || schMode>=76) {
        AscendC::GlobalTensor<float> gx,gy,gg,gb;
        gx.SetGlobalBuffer((__gm__ float*)x);gy.SetGlobalBuffer((__gm__ float*)y);gg.SetGlobalBuffer((__gm__ float*)gamma);gb.SetGlobalBuffer((__gm__ float*)beta);
        NsGroupNorm::RunRegisterEight<(1U<<((schMode-60)%4)),((schMode>=76 && schMode<84)?2:1),true,(schMode>=80)>(gx,gy,gg,gb,tilingData,tiling);return;
    } else if constexpr(schMode==58 || schMode==59 || (schMode>=64 && schMode<72)) {
        LoadSmallTiling<3>(tiling,tilingData);
        using Element=typename ResidentElement<schMode==59>::Type;
        AscendC::GlobalTensor<Element> gx,gy;AscendC::GlobalTensor<float> gg,gb;
        gx.SetGlobalBuffer((__gm__ Element*)x);gy.SetGlobalBuffer((__gm__ Element*)y);gg.SetGlobalBuffer((__gm__ float*)gamma);gb.SetGlobalBuffer((__gm__ float*)beta);
        if constexpr(schMode==59)NsGroupNorm::RunChannelResident(gx,gy,gg,gb,tilingData);
        else NsGroupNorm::RunVectorResident<Element,(schMode>=64?schMode-63:0)>(gx,gy,gg,gb,tilingData);return;
    } else if constexpr(schMode==49) {
        NsGroupNorm::LoadGroupNormTiling<99>(tiling,tilingData);NsGroupNorm::RunCooperativeGroup(x,gamma,beta,y,AscendC::GetUserWorkspace(workspace),tilingData);
    } else {
    constexpr bool singleWave=schMode>=50 && schMode<58;
    constexpr uint32_t mode=singleWave?(schMode<52?11:schMode<54?15:schMode<56?16:17):(schMode>=48?21:schMode>=46?20:schMode>=44?19:schMode>=42?18:schMode>=40?17:schMode>=38?16:schMode>=36?15:schMode>=34?7:schMode>=32?11:schMode>=30?3:schMode/2);
    if constexpr(singleWave || (schMode>=30 && schMode<42) || (schMode>=44 && schMode<46))LoadSmallTiling<mode>(tiling,tilingData);
    else NsGroupNorm::LoadGroupNormTiling<mode>(tiling,tilingData);
    if constexpr (schMode % 2 == 0) {
        RunGroupEntry<half,mode,singleWave>(x,gamma,beta,y,workspace,tilingData);
    }
    if constexpr (schMode % 2 == 1) {
        RunGroupEntry<float,mode,singleWave>(x,gamma,beta,y,workspace,tilingData);
    }
}
}


#if defined(TILING_KEY_VAR) && (TILING_KEY_VAR < 8 || (TILING_KEY_VAR >= 118 && TILING_KEY_VAR < 126))
extern "C" __attribute__((cce_kernel)) __aicore__ __attribute__((aligned(2048))) void auto_gen_group_norm_kernel(GM_ADDR,GM_ADDR,GM_ADDR,GM_ADDR,GM_ADDR,GM_ADDR,GM_ADDR);
#define set_ffts_base_addr(address) ((void)0)
namespace AscendC { __aicore__ inline void InitLocalOnlyKernel() {} }
#define SetSysWorkspaceForce(address) InitLocalOnlyKernel()
#endif
#if defined(TILING_KEY_VAR) && TILING_KEY_VAR >= 108 && TILING_KEY_VAR < 117
namespace AscendC { __aicore__ inline void InitResidentLocalOnlyKernel() {} }
#define SetSysWorkspaceForce(address) InitResidentLocalOnlyKernel()
#define set_ffts_base_addr(address) ((void)0)
#endif
