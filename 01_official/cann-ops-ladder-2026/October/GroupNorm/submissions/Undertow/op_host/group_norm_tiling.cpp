#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling_plan.h"
#include "../op_kernel/group_norm_tiling_key.h"
#include <cstring>
namespace optiling {
static ge::graphStatus GroupNormTilingFunc(gert::TilingContext* context) {
    auto shape=context->GetInputShape(0);
    auto desc=context->GetInputDesc(0);
    auto attrs=context->GetAttrs();
    if(!shape || !desc || !attrs || !context->GetPlatformInfo())return ge::GRAPH_FAILED;
    const auto& dims=shape->GetStorageShape();
    if(dims.GetDimNum()<2)return ge::GRAPH_FAILED;
    int64_t n=dims.GetDim(0),c=dims.GetDim(1);
    auto gp=attrs->GetAttrPointer<int64_t>(0);
    auto ep=attrs->GetAttrPointer<float>(1);
    if(!gp || *gp<=0 || c<=0 || n<=0 || c%*gp)return ge::GRAPH_FAILED;
    uint64_t s=1;
    for(size_t i=2;i<dims.GetDimNum();++i) {
        if(dims.GetDim(i)<=0)return ge::GRAPH_FAILED;
        s*=dims.GetDim(i);
    }
    auto platform=platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t ub=0; platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB,ub);
    uint64_t l2=0; platform.GetCoreMemSize(platform_ascendc::CoreMemType::L2,l2);
    uint32_t cores=platform.GetCoreNumAiv();
    if(!cores || ub<65536)return ge::GRAPH_FAILED;
    bool fp32=desc->GetDataType()==ge::DT_FLOAT;
    auto t=context->GetTilingData<GroupNormTilingData>();
    if(!t)return ge::GRAPH_FAILED;
    *t=PlanGroupNorm(n,c,s,*gp,ep?*ep:1e-5f,fp32?4:2,cores,ub,l2);
    context->SetBlockDim(t->blocks);
    uint32_t mode=(t->flags&(1U<<22))?21:(t->flags&8192)?20:(t->flags&4096)?19:(t->flags&2048)?18:(t->flags&1024)?17:(t->flags&512)?16:(t->flags&256)?15:(t->flags&128)?14:(t->flags&64)?13:(t->flags&32)?12:(t->flags&16)?11:(t->flags&8)?10:(t->flags&4)?9:(t->flags&2)?8:t->resident?t->resident+1:(t->parts>1?1:0);
    uint32_t key=mode*2+(fp32?1:0);
    bool smallEntry=mode==3 || mode==7 || mode==11 || (mode>=15 && mode<=17) || mode==19;
    if(smallEntry)key=(mode==19?44:mode==17?40:mode==16?38:mode==15?36:mode==3?30:mode==11?32:34)+(fp32?1:0);
    if(mode==18)key=42+(fp32?1:0);
    if(mode==20)key=46+(fp32?1:0);
    if(mode==21)key=48;

    if(t->totalGroups<=cores && t->totalGroups==t->blocks &&
       (mode==11 || mode==15 || mode==16 || mode==17)) {
        key=50+(mode==11?0:mode==15?2:mode==16?4:6)+(fp32?1:0);
    }
    if(!fp32 && t->totalGroups<=cores && t->channelsPerGroup<=8 && s>=64 && ((s+63)/64*64)*t->channelsPerGroup<=4096) {key=63+t->channelsPerGroup;smallEntry=true;}
    if(!fp32 && t->totalGroups*2<=cores && s>=64 && s<1984 && ((s+15)/16*16)%64==0 && t->groupSize>=16384) {
        uint32_t parts=1;
        while(parts<4 && t->totalGroups*parts*2<=cores && t->channelsPerGroup%(parts*2)==0)parts*=2;
        uint32_t count=((s+15)/16*16)*(t->channelsPerGroup/parts);
        if(parts==4 && count<=16384 && t->channelsPerGroup/parts<=64) {
            t->parts=parts;t->blocks=t->totalGroups*parts;t->tile=count;
            key=49;smallEntry=false;context->SetBlockDim(t->blocks);
        }
    }
    if(fp32 && t->totalGroups<=cores && t->channelsPerGroup==1 && s>=512 && s<=4096 && s%512==0 && t->groups%2==0) {key=59;smallEntry=true;t->blocks=t->totalGroups/2;context->SetBlockDim(t->blocks);}
    if(fp32 && t->groupSize==8 && s<=8 && (s==1 || s==2 || s==4 || s==8) && t->totalGroups<=cores) {key=60+(s==1?0:s==2?1:s==4?2:3);smallEntry=true;t->blocks=t->totalGroups;context->SetBlockDim(t->blocks);}
    if(key>=60 && key<=63 && t->groups%2==0) {key+=16;t->blocks=t->totalGroups/2;context->SetBlockDim(t->blocks);}
    if(key==59 && (s==512 || s==1024 || s==2048 || s==4096))key=72+(s==512?0:s==1024?1:s==2048?2:3);
    if(!ep || *ep==1e-5f) {if(key>=76 && key<=79)key+=4;else if(key>=60 && key<=63)key+=24;}
    if(t->flags&(1U<<24)) {key=t->channelTile;smallEntry=false;if(key==88 || key==90 || key==91 || key==126)context->SetBlockDim(t->blocks/2);}
    if(key>=72 && key<76 && (!ep || *ep==1e-5f) && (n==1 || n==2 || n==4 || n==8))key=92+(key-72)+4*(n==1?0:n==2?1:n==4?2:3);
    if(!fp32 && t->totalGroups<=cores && s>=64 && t->channelsPerGroup<=64 && t->groupSize>=16384 && ((t->groupSize+63)/64*64)*8+((t->channelsPerGroup+7)/8*8)*8+256<=ub) {key=116;smallEntry=true;t->parts=1;t->blocks=t->totalGroups;context->SetBlockDim(t->blocks);}
    if(!fp32 && s>=2048 && s<=2880 && t->channelsPerGroup>=24 && t->channelsPerGroup<=96 && t->channelsPerGroup%24==0 && t->totalGroups<=cores) {key=127;smallEntry=false;t->blocks=t->totalGroups;context->SetBlockDim(t->blocks);}
    uint32_t tilingCopies=t->blocks>1?2:1;
    size_t replicatedBytes=size_t(tilingCopies-1)*512+sizeof(SmallGroupNormTilingData);
    bool replicated=key>=64 && key<72 && tilingCopies>1 && context->GetRawTilingData()->GetCapacity()>=replicatedBytes;
    if(replicated)key+=44;
    if(t->blocks==1 && t->totalGroups==2 && key>=76 && key<84) {key+=42;t->blocks=cores<8?cores:8;context->SetBlockDim(t->blocks);}
    if(fp32 && mode==13 && t->tile==16384 && t->parts==3)key=117;
    uint32_t entryKey=key>=80 && key<88?key-80:key<80?key+8:key;
    context->SetTilingKey(GET_TPL_TILING_KEY(entryKey));
    auto ws=context->GetWorkspaceSizes(1);
    if(!ws)return ge::GRAPH_FAILED;
    ws[0]=t->parts>1 && !(t->flags&(2|32|64))?platform.GetLibApiWorkSpaceSize()+t->blocks*64:0;
    if(t->flags&128)ws[0]=platform.GetLibApiWorkSpaceSize()+uint64_t(t->totalGroups)*128;
    if(t->flags&2048) {
        ws[0]=platform.GetLibApiWorkSpaceSize()+uint64_t(t->blocks)*64;
        context->SetScheduleMode(1);
    }
    if(key==49) {ws[0]=platform.GetLibApiWorkSpaceSize()+uint64_t(t->blocks)*512;context->SetScheduleMode(1);}
    if(key==88 || key==90 || key==91 || key==126) {ws[0]=platform.GetLibApiWorkSpaceSize()+uint64_t(t->blocks)*(key==90 || key==91 || key==126?4096:4128);context->SetScheduleMode(1);}
    if(smallEntry) {
        SmallGroupNormTilingData small{uint32_t(t->spatial),uint32_t(t->groupSize),t->groups,
            t->channelsPerGroup,t->totalGroups,t->tile,t->epsilon,t->invGroupSize};
        if(replicated) {
            auto raw=reinterpret_cast<uint8_t*>(context->GetRawTilingData()->GetData());
            std::memset(raw,0,replicatedBytes);
            for(uint32_t i=0;i<tilingCopies;++i)std::memcpy(raw+i*512,&small,sizeof(small));
            context->GetRawTilingData()->SetDataSize(replicatedBytes);
        } else {std::memcpy(t,&small,sizeof(small));context->GetRawTilingData()->SetDataSize(sizeof(small));}
    }
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus TilingParseForGroupNorm(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(GroupNorm).Tiling(GroupNormTilingFunc,sizeof(ReplicatedGroupNormTilingData)).TilingParse<GroupNormTilingData>(TilingParseForGroupNorm);
}
