#ifndef GROUPNORM_H
#define GROUPNORM_H
#ifndef ASCENDC_DUMP
#define ASCENDC_DUMP 0
#endif

#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "group_norm_tiling_data.h"
namespace NsGroupNorm {
using namespace AscendC;
template<uint32_t Mode=99,bool OutputBypass=false> __aicore__ inline void LoadGroupNormTiling(GM_ADDR address,GroupNormTilingData& t) {
    const auto* src=reinterpret_cast<__gm__ const GroupNormTilingData*>(address);
    t.spatial=src->spatial;t.groupSize=src->groupSize;t.groups=src->groups;
    t.channelsPerGroup=src->channelsPerGroup;t.totalGroups=src->totalGroups;
    t.blocks=src->blocks;t.tile=src->tile;t.resident=src->resident;t.parts=src->parts;
    t.batchRows=src->batchRows;t.channelTile=src->channelTile;
    t.flags=(src->flags&(1U<<20))|(OutputBypass?1U:0U)|(Mode==8?2U:0U)|(Mode==9?4U:0U)|(Mode==10?8U:0U)|(Mode==11?16U:0U)|(Mode==12?32U:0U)|(Mode==13?64U:0U)|(Mode==14?128U:0U)|(Mode==18?2048U:0U);
    t.epsilon=src->epsilon;t.invGroupSize=src->invGroupSize;
    if constexpr(Mode<8) {
        t.resident=Mode>=2?Mode-1:0;
        if constexpr(Mode!=1)t.parts=1;
        if constexpr(Mode!=4 && Mode!=6)t.batchRows=1;
        if constexpr(Mode>=2)t.channelTile=0;
        if constexpr(Mode==6)t.spatial=1;
        if constexpr(Mode==7) {t.spatial=1;t.groupSize=1;t.channelsPerGroup=1;t.tile=256;t.invGroupSize=1.0f;}
    }
    if constexpr(Mode==8 || Mode==9 || Mode==10 || Mode==13 || Mode==14 || Mode==18) {
        t.resident=0;t.batchRows=1;t.channelTile=0;
        if constexpr(Mode==9 || Mode==14)t.parts=1;
    }
    if constexpr(Mode==12) {t.resident=0;t.batchRows=1;}
}
template<HardEvent E> __aicore__ inline void Fence() { SetFlag<E>(EVENT_ID0); WaitFlag<E>(EVENT_ID0); }


__aicore__ inline void ShortStoreWait() {
#if defined(GN_SHORT_SYNC) && GN_SHORT_SYNC == 0
    Fence<HardEvent::MTE3_MTE2>();Fence<HardEvent::MTE3_V>();Fence<HardEvent::V_MTE2>();
#else
    Fence<HardEvent::MTE3_S>();
#endif
}
__aicore__ inline void ShortFinish() {
#if defined(GN_SHORT_SYNC) && GN_SHORT_SYNC == 0
    PipeBarrier<PIPE_ALL>();
#endif
}
template<class T> __aicore__ inline void Load(LocalTensor<T> a,GlobalTensor<T> b,uint32_t n) {
    DataCopyPad(a,b,DataCopyExtParams{1,uint32_t(n*sizeof(T)),0,0,0},DataCopyPadExtParams<T>{false,0,0,0});
}
template<class T> __aicore__ inline void Store(GlobalTensor<T> a,LocalTensor<T> b,uint32_t n) {
    DataCopyPad(a,b,DataCopyExtParams{1,uint32_t(n*sizeof(T)),0,0,0});
}
#ifndef GROUP_NORM_SHORT_DMA_CANDIDATE_H
#define GROUP_NORM_SHORT_DMA_CANDIDATE_H





#ifndef GN_SHORT_DMA_COMBINE
#define GN_SHORT_DMA_COMBINE 1
#endif

template<uint32_t UBPitchBytes>
__aicore__ inline void LoadShortAffineDmaCandidate(LocalTensor<float> gain,LocalTensor<float> bias,
    GlobalTensor<float> gamma,GlobalTensor<float> beta,uint32_t count) {
    static_assert(UBPitchBytes>=32 && UBPitchBytes%32==0,
        "The affine UB spacing must be a positive whole data block.");
#if GN_SHORT_DMA_COMBINE


    if(count>0 && count<=UBPitchBytes/sizeof(float)) {
        uint32_t bytes=count*sizeof(float);
        uint64_t gammaAddress=reinterpret_cast<uint64_t>(gamma.GetPhyAddr());
        uint64_t betaAddress=reinterpret_cast<uint64_t>(beta.GetPhyAddr());
        if(betaAddress>=gammaAddress) {
            uint64_t distance=betaAddress-gammaAddress;
            if(distance>=bytes && distance-bytes<=uint64_t(0xffffffffU)) {
                uint32_t paddedBytes=(bytes+31U)&~31U;
                uint32_t dstStride=(UBPitchBytes-paddedBytes)/32U;



                DataCopyPad(gain,gamma,
                    DataCopyExtParams{2,bytes,uint32_t(distance-bytes),dstStride,0},
                    DataCopyPadExtParams<float>{false,0,0,0.0f});
                return;
            }
        }
    }
#endif


    Load(gain,gamma,count);
    Load(bias,beta,count);
}

#endif

__aicore__ inline void SmallStandardDeviation(LocalTensor<float> value,float reciprocal,float epsilon) {
    set_mask_norm();set_vector_mask(0,1);
    Muls<float,false>(value,value,reciprocal,MASK_PLACEHOLDER,1,{1,1,8,8});PipeBarrier<PIPE_V>();
    Adds<float,false>(value,value,epsilon,MASK_PLACEHOLDER,1,{1,1,8,8});PipeBarrier<PIPE_V>();
    Sqrt<float,false>(value,value,MASK_PLACEHOLDER,1,{1,1,8,8});PipeBarrier<PIPE_V>();
    set_vector_mask(uint64_t(-1),uint64_t(-1));
}

__aicore__ inline float Sum(LocalTensor<float> src,uint32_t n) {
    set_mask_count(); set_vector_mask(0,n);
    while(n>=512 && n%8==0) {
        BlockReduceSum<float,false>(src,src,1,MASK_PLACEHOLDER,1,1,8);
        PipeBarrier<PIPE_V>(); n/=8; set_vector_mask(0,n);
    }
    vcadd((__ubuf__ float*)src.GetPhyAddr(),(__ubuf__ float*)src.GetPhyAddr(),1,
          DEFAULT_REDUCE_DST_REP_STRIDE,DEFAULT_BLK_STRIDE,DEFAULT_REPEAT_STRIDE,true);
    Fence<HardEvent::V_S>(); float v=GetAccVal<float>();
    set_mask_norm(); set_vector_mask(uint64_t(-1),uint64_t(-1)); return v;
}
#ifndef GROUP_NORM_BATCH_H
#define GROUP_NORM_BATCH_H

__aicore__ inline void BatchReduce(LocalTensor<float> dst,LocalTensor<float> src,
                                  LocalTensor<float> temp,uint32_t width,uint32_t rows) {
    while(width>64 && width%64==0) {
        set_mask_count();set_vector_mask(0,width*rows);
        BlockReduceSum<float,false>(src,src,1,MASK_PLACEHOLDER,1,1,8);
        PipeBarrier<PIPE_V>();set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));
        width/=8;
    }
    WholeReduceSum(dst,src,width<64?width:64,rows,1,1,width/8);
    PipeBarrier<PIPE_V>();
    for(uint32_t off=64;off<width;off+=64) {
        WholeReduceSum(temp,src[off],width-off<64?width-off:64,rows,1,1,width/8);
        PipeBarrier<PIPE_V>(); Add(dst,dst,temp,rows); PipeBarrier<PIPE_V>();
    }
}
template<int Op> __aicore__ inline void BatchBroadcast(LocalTensor<float> values,LocalTensor<float> param,
    LocalTensor<float> scratch,uint32_t rows,uint32_t width) {
    if(width>=2048) {
        Fence<HardEvent::V_S>();
        for(uint32_t r=0;r<rows;++r) {
            float v=param.GetValue(r);
            if constexpr(Op==0)Adds(values[r*width],values[r*width],-v,width);
            if constexpr(Op==1)Muls(values[r*width],values[r*width],v,width);
            if constexpr(Op==2)Adds(values[r*width],values[r*width],v,width);
        }
    } else {
        Brcb(scratch,param,(rows+7)/8,{1,8}); PipeBarrier<PIPE_V>();
        for(uint32_t first=0;first<rows;first+=128) {
            uint32_t nr=rows-first<128?rows-first:128;
            for(uint32_t off=0;off<width;off+=64) {
                uint32_t pos=first*width+off;
                uint32_t mask=width-off<64?width-off:64;
                BinaryRepeatParams rep{1,1,0,uint8_t(width/8),uint8_t(width/8),1};
                if constexpr(Op==0)Sub(values[pos],values[pos],scratch[first*8],mask,nr,rep);
                if constexpr(Op==1)Mul(values[pos],values[pos],scratch[first*8],mask,nr,rep);
                if constexpr(Op==2)Add(values[pos],values[pos],scratch[first*8],mask,nr,rep);
            }
        }
    }
    PipeBarrier<PIPE_V>();
}
__aicore__ inline void BatchClearPadding(LocalTensor<float> v,uint32_t spatial,uint32_t pitch,uint32_t channels) {
    if(spatial%64==0)return;
    uint64_t mask[2]={~((uint64_t(1)<<(spatial%64))-1),0};
    if(pitch>=2048) {
        for(uint32_t c=0;c<channels;++c)Duplicate(v[c*pitch+spatial/64*64],0.0f,mask,1,1,8);
    } else for(uint32_t c=0;c<channels;c+=128) {
        uint32_t nr=channels-c<128?channels-c:128;
        Duplicate(v[c*pitch+spatial/64*64],0.0f,mask,nr,1,pitch/8);
    }
    PipeBarrier<PIPE_V>();
}
__aicore__ inline bool GammaCanFuse(LocalTensor<float> gamma,LocalTensor<float> work,
    LocalTensor<float> partial,LocalTensor<float> result,uint32_t n,
    uint32_t realWidth=0,uint32_t pitch=0,uint32_t rows=0) {
    uint32_t padded=(n+63)/64*64,repeats=padded/64;
    Duplicate(work,0.0f,padded);PipeBarrier<PIPE_V>();Abs(work,gamma,n);PipeBarrier<PIPE_V>();
    if(realWidth)BatchClearPadding(work,realWidth,pitch,rows);
    WholeReduceMax(partial,work,64,repeats,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);PipeBarrier<PIPE_V>();
    float maximum;
    if(repeats<=64) {
        WholeReduceMax(result,partial,repeats,1,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);
        Fence<HardEvent::V_S>();maximum=result.GetValue(0);
    } else {
        uint32_t full=repeats/64,tail=repeats%64;
        WholeReduceMax(result,partial,64,full,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);
        if(tail)WholeReduceMax(result[8],partial[full*64],tail,1,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        WholeReduceMax(result[16],result,full,1,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);
        Fence<HardEvent::V_S>();maximum=result.GetValue(16);
        if(tail) {float v=result.GetValue(8);if(v>maximum)maximum=v;}
    }

    return maximum<0x1p48f;
}
template<class T,bool Flat=false> __aicore__ inline void RunBatch(GlobalTensor<T> x,GlobalTensor<T> y,
    GlobalTensor<float> gamma,GlobalTensor<float> beta,LocalTensor<float> z,LocalTensor<float> work,
    LocalTensor<float> g,LocalTensor<float> b,LocalTensor<float> meta,LocalTensor<T> raw,
    const GroupNormTilingData& t) {
    constexpr bool fp32=IsSameType<T,float>::value;
    uint32_t spatial=Flat?t.channelsPerGroup:uint32_t(t.spatial);
    uint32_t pitch=(spatial+63)/64*64,width=pitch*(Flat?1:t.channelsPerGroup);
    uint32_t gap=(pitch*sizeof(T)-(spatial*sizeof(T)+31)/32*32)/32;
    uint8_t right=(32/sizeof(T)-spatial%(32/sizeof(T)))%(32/sizeof(T));
    auto pivot=meta,mean=meta[64],var=meta[128],ones=meta[192],temp=meta[256];
    uint32_t begin=uint64_t(t.totalGroups)*GetBlockIdx()/t.blocks;
    uint32_t end=uint64_t(t.totalGroups)*(GetBlockIdx()+1)/t.blocks;
    for(uint32_t row=begin;row<end;) {
        uint32_t nr=t.batchRows;
        if(nr>end-row)nr=end-row;
        bool cross=Flat || (t.channelsPerGroup%8==0 && (t.groups==1 || t.batchRows*t.channelsPerGroup<=128)) ||
                   (t.groups==1 && t.channelsPerGroup==1);
        if(!cross && nr>t.groups-row%t.groups)nr=t.groups-row%t.groups;
        uint32_t channels=nr*(Flat?1:t.channelsPerGroup),count=nr*width,c0=(row%t.groups)*t.channelsPerGroup;
        uint64_t base=uint64_t(row)*t.groupSize;

        if(spatial%64) {Duplicate(raw,T(0),count); Fence<HardEvent::V_MTE2>();}
        DataCopyPad(raw,x[base],DataCopyExtParams{uint16_t(channels),uint32_t(spatial*sizeof(T)),0,gap,0},
                    DataCopyPadExtParams<T>{true,0,right,T(0)});
        if constexpr(Flat) {
            uint32_t paramGap=(pitch*4-(spatial*4+31)/32*32)/32;
            uint32_t firstRows=t.groups-row%t.groups;if(firstRows>nr)firstRows=nr;
            DataCopyExtParams cp{uint16_t(firstRows),spatial*4,0,paramGap,0};
            DataCopyPadExtParams<float> pd{true,0,uint8_t((8-spatial%8)%8),0};
            DataCopyPad(g,gamma[c0],cp,pd);DataCopyPad(b,beta[c0],cp,pd);
            if(t.groups>1 && firstRows<nr) {
                cp.blockCount=nr-firstRows;
                DataCopyPad(g[firstRows*pitch],gamma,cp,pd);DataCopyPad(b[firstRows*pitch],beta,cp,pd);
            }
        } else {
            uint32_t firstChannels=(t.groups-row%t.groups)*t.channelsPerGroup;
            if(firstChannels>channels)firstChannels=channels;
            Load(g,gamma[c0],firstChannels);Load(b,beta[c0],firstChannels);
            if(t.groups>1 && firstChannels<channels) {
                Load(g[firstChannels],gamma,channels-firstChannels);Load(b[firstChannels],beta,channels-firstChannels);
            }
        }
        Fence<HardEvent::MTE2_V>(); Fence<HardEvent::MTE2_S>();
        if constexpr(!fp32) {Cast(z,raw,RoundMode::CAST_NONE,count);PipeBarrier<PIPE_V>();}
        if(t.groups==1 && nr>1) {
            if(!Flat && t.channelsPerGroup==1) {
                float gain=g.GetValue(0),bias=b.GetValue(0);
                Duplicate(g,gain,nr);Duplicate(b,bias,nr);PipeBarrier<PIPE_V>();
            } else {
                uint32_t pw=Flat?pitch:t.channelsPerGroup;
                for(uint32_t filled=1;filled<nr;) {
                    uint32_t copied=nr-filled<filled?nr-filled:filled;
                    Adds(g[filled*pw],g,0.0f,copied*pw);Adds(b[filled*pw],b,0.0f,copied*pw);
                    PipeBarrier<PIPE_V>();filled+=copied;
                }
            }
        }
        if(width<2048) {
            WholeReduceSum(pivot,z,1,nr,1,1,width/8); PipeBarrier<PIPE_V>();
        } else {
            Fence<HardEvent::V_S>();
            for(uint32_t r=0;r<nr;++r)pivot.SetValue(r,z.GetValue(r*width));
            Fence<HardEvent::S_V>();
        }
        BatchBroadcast<0>(z,pivot,work,nr,width);
        Adds(work,z,0.0f,count);PipeBarrier<PIPE_V>();
        BatchClearPadding(work,spatial,pitch,channels);
        BatchReduce(mean,work,temp,width,nr);
        Muls(mean,mean,t.invGroupSize,nr);PipeBarrier<PIPE_V>();
        BatchBroadcast<0>(z,mean,work,nr,width);
        Mul(work,z,z,count);PipeBarrier<PIPE_V>();
        BatchClearPadding(work,spatial,pitch,channels);
        BatchReduce(var,work,temp,width,nr);
        Muls(var,var,t.invGroupSize,nr);PipeBarrier<PIPE_V>();
        Adds(var,var,t.epsilon,nr);PipeBarrier<PIPE_V>();
        Sqrt(var,var,nr);Duplicate(ones,1.0f,nr);PipeBarrier<PIPE_V>();
        Div(var,ones,var,nr);PipeBarrier<PIPE_V>();

        bool fuse=(Flat || t.channelsPerGroup%8==0) &&
            GammaCanFuse(g,work,meta[320],meta[256],Flat?count:channels,Flat?spatial:0,pitch,nr);
        if constexpr(Flat) {
            if(fuse)BatchBroadcast<1>(g,var,work,nr,width);
            else BatchBroadcast<1>(z,var,work,nr,width);
            if(fuse) {FusedMulAdd(z,g,b,count);PipeBarrier<PIPE_V>();}
            else {Mul(z,z,g,count);PipeBarrier<PIPE_V>();Add(z,z,b,count);PipeBarrier<PIPE_V>();}
        } else {
            if(fuse && t.channelsPerGroup%8==0)BatchBroadcast<1>(g,var,work,nr,t.channelsPerGroup);
            else BatchBroadcast<1>(z,var,work,nr,width);
            BatchBroadcast<1>(z,g,work,channels,pitch);
            BatchBroadcast<2>(z,b,work,channels,pitch);
        }
        if constexpr(!fp32)Cast(raw,z,RoundMode::CAST_RINT,count);
        Fence<HardEvent::V_MTE3>();
        DataCopyPad(y[base],raw,DataCopyExtParams{uint16_t(channels),uint32_t(spatial*sizeof(T)),gap,0,0});
        Fence<HardEvent::MTE3_V>();Fence<HardEvent::MTE3_MTE2>();Fence<HardEvent::V_MTE2>();
        row+=nr;
    }
    PipeBarrier<PIPE_ALL>();
}
#endif

#ifndef GROUP_NORM_RETAINED_H
#define GROUP_NORM_RETAINED_H

__aicore__ inline float RetainedSum(LocalTensor<float> values,LocalTensor<float> scratch,uint32_t n) {
    set_mask_count();set_vector_mask(0,n);
    BlockReduceSum<float,false>(scratch,values,1,MASK_PLACEHOLDER,1,1,8);
    PipeBarrier<PIPE_V>();set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));
    return Sum(scratch,n/8);
}
template<class T> __aicore__ inline void RunRetained(GlobalTensor<T> input,GlobalTensor<T> output,
    GlobalTensor<float> gamma,GlobalTensor<float> beta,const GroupNormTilingData& t) {
    constexpr bool fp32=IsSameType<T,float>::value;
    uint32_t length=t.groupSize,padded=(length+63)/64*64,cp=(t.channelsPerGroup+7)/8*8;
    uint32_t dataBytes=4*padded+(fp32?4:6)*t.tile;
    bool reuse=t.blocks%t.groups==0 && t.totalGroups>t.blocks;
    LocalTensor<uint8_t> mem(TPosition::VECCALC,0,dataBytes+cp*(reuse?16:8)+t.tile);
    auto values=mem.ReinterpretCast<float>(),work=values[padded];
    auto raw=mem[4*padded+4*t.tile].template ReinterpretCast<T>();
    auto g=mem[dataBytes].template ReinterpretCast<float>(),b=g[cp];
    auto originalG=b[cp],originalB=originalG[cp];
    auto sumAcc=mem[dataBytes+cp*(reuse?16:8)].template ReinterpretCast<float>();
    uint32_t lanes=t.tile/8;auto squareAcc=sumAcc[lanes];
    uint32_t checked=0,unsafe=0;
    bool loaded=false,prefetched=false;
    float nextSum=0.0f,nextSq=0.0f;
    const bool pipeline=fp32 && length%t.tile==0 && dataBytes+cp*(reuse?16:8)+t.tile*3<=196608;
    LocalTensor<float> preScratch(TPosition::VECCALC,dataBytes+cp*(reuse?16:8)+t.tile,t.tile/2);
    for(uint32_t row=GetBlockIdx();row<t.totalGroups;row+=t.blocks) {
        uint64_t base=uint64_t(row)*length;
        uint32_t c0=(row%t.groups)*t.channelsPerGroup;
        if(reuse) {
            if(!loaded) {Load(originalG,gamma[c0],t.channelsPerGroup);Load(originalB,beta[c0],t.channelsPerGroup);loaded=true;}
        } else {Load(g,gamma[c0],t.channelsPerGroup);Load(b,beta[c0],t.channelsPerGroup);}
        bool ready=prefetched;prefetched=false;
        float sum=ready?nextSum:0.0f,sq=ready?nextSq:0.0f;
        Duplicate(sumAcc,0.0f,lanes*2);PipeBarrier<PIPE_V>();
        uint32_t first=length<t.tile?length:t.tile;
        if constexpr(fp32) {
            if(ready) {Adds(values,work,0.0f,first);PipeBarrier<PIPE_V>();}
            else Load(values,input[base],first);
        } else Load(raw,input[base],first);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for(uint32_t off=0;off<length;off+=t.tile) {
            uint32_t n=length-off<t.tile?length-off:t.tile;
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if(reuse && !off) {Adds(g,originalG,0.0f,t.channelsPerGroup);Adds(b,originalB,0.0f,t.channelsPerGroup);PipeBarrier<PIPE_V>();}
            if constexpr(!fp32) {
                Cast(values[off],raw,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();
                Fence<HardEvent::V_MTE2>();
            }
            if(off+t.tile<length) {
                uint32_t next=length-off-t.tile<t.tile?length-off-t.tile:t.tile;
                if constexpr(fp32)Load(values[off+t.tile],input[base+off+t.tile],next);
                else Load(raw,input[base+off+t.tile],next);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }
            if(ready && off==0)continue;
            set_mask_count();set_vector_mask(0,n);
            BlockReduceSum<float,false>(work,values[off],1,MASK_PLACEHOLDER,1,1,8);PipeBarrier<PIPE_V>();
            set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));
            Add(sumAcc,sumAcc,work,n/8);PipeBarrier<PIPE_V>();
            Mul(work,values[off],values[off],n);PipeBarrier<PIPE_V>();
            set_mask_count();set_vector_mask(0,n);
            BlockReduceSum<float,false>(work,work,1,MASK_PLACEHOLDER,1,1,8);PipeBarrier<PIPE_V>();
            set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));
            Add(squareAcc,squareAcc,work,n/8);PipeBarrier<PIPE_V>();
        }
        sum+=Sum(sumAcc,lanes);sq+=Sum(squareAcc,lanes);
        float mean=sum*t.invGroupSize,second=sq*t.invGroupSize,variance=second-mean*mean;
        bool stable=!(second<0x1.fffffep127f) || !(variance>=0.0f) || (second>0.0f && variance<=second*0.0625f);
        if(stable) {
            Fence<HardEvent::V_S>();float shift=values.GetValue(0);sum=0.0f;sq=0.0f;
            for(uint32_t off=0;off<length;off+=t.tile) {
                uint32_t n=length-off<t.tile?length-off:t.tile;
                Adds(work,values[off],-shift,n);PipeBarrier<PIPE_V>();sum+=Sum(work,n);
            }
            mean=sum*t.invGroupSize;
            for(uint32_t off=0;off<length;off+=t.tile) {
                uint32_t n=length-off<t.tile?length-off:t.tile;
                Adds(values[off],values[off],-shift,n);PipeBarrier<PIPE_V>();
                Adds(values[off],values[off],-mean,n);PipeBarrier<PIPE_V>();
                Mul(work,values[off],values[off],n);PipeBarrier<PIPE_V>();
                Muls(work,work,t.invGroupSize,n);PipeBarrier<PIPE_V>();sq+=Sum(work,n);
            }
            variance=sq;
        }
        float inv=1.0f/::sqrt(variance+t.epsilon);
        uint32_t bit=1U<<(row%t.groups);
        if(!(checked&bit)) {
            if(!GammaCanFuse(g,work,work[t.tile-256],work[t.tile-64],t.channelsPerGroup))unsafe|=bit;
            checked|=bit;
        }
        if(unsafe&bit) {
            for(uint32_t off=0;off<length;off+=t.tile) {
                uint32_t n=length-off<t.tile?length-off:t.tile;
                if(!stable) {Adds(values[off],values[off],-mean,n);PipeBarrier<PIPE_V>();}
                Muls(values[off],values[off],inv,n);PipeBarrier<PIPE_V>();
            }
        } else {
            Muls(g,g,inv,t.channelsPerGroup);PipeBarrier<PIPE_V>();
            if(!stable) {
                Muls(work,g,mean,t.channelsPerGroup);PipeBarrier<PIPE_V>();
                Sub(b,b,work,t.channelsPerGroup);PipeBarrier<PIPE_V>();
            }
        }
        BatchBroadcast<1>(values,g,work,t.channelsPerGroup,t.spatial);
        BatchBroadcast<2>(values,b,work,t.channelsPerGroup,t.spatial);
        if constexpr(fp32) {
            Fence<HardEvent::V_MTE3>();Store(output[base],values,length);
            if(pipeline && row+t.blocks<t.totalGroups) {
                Load(work,input[uint64_t(row+t.blocks)*length],t.tile);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID4);WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
                nextSum=RetainedSum(work,sumAcc,t.tile);nextSq=0.0f;
                for(uint32_t off=0;off<t.tile;off+=t.tile/2) {
                    Mul(preScratch,work[off],work[off],t.tile/2);PipeBarrier<PIPE_V>();
                    nextSq+=RetainedSum(preScratch,sumAcc,t.tile/2);
                }
                prefetched=true;
            }
            Fence<HardEvent::MTE3_V>();
        } else {
            auto out=work.template ReinterpretCast<T>();
            uint32_t iteration=0,pending=0;
            for(uint32_t off=0;off<length;off+=t.tile,++iteration) {
                uint32_t n=length-off<t.tile?length-off:t.tile,slot=iteration&1;
                if(pending&(1U<<slot))WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>(slot));
                Cast(out[slot*t.tile],values[off],RoundMode::CAST_RINT,n);Fence<HardEvent::V_MTE3>();
                Store(output[base+off],out[slot*t.tile],n);
                SetFlag<HardEvent::MTE3_V>(static_cast<event_t>(slot));pending|=1U<<slot;
            }
            if(pending&1)WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            if(pending&2)WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }
        Fence<HardEvent::MTE3_MTE2>();Fence<HardEvent::V_MTE2>();
    }
    PipeBarrier<PIPE_ALL>();
}
#endif

#ifndef GROUP_NORM_HALF_RESIDENT_CANDIDATE_H
#define GROUP_NORM_HALF_RESIDENT_CANDIDATE_H







__aicore__ inline void RunHalfResidentCandidate(GlobalTensor<half> input,GlobalTensor<half> output,
    GlobalTensor<float> gamma,GlobalTensor<float> beta,const GroupNormTilingData& t) {
    const uint32_t length=uint32_t(t.groupSize),spatial=uint32_t(t.spatial);
    const uint32_t tile=t.tile,width=tile/2;
    const uint32_t rawBytes=(length*sizeof(half)+31U)&~31U;
    const uint32_t parameterPitch=(t.channelsPerGroup+7U)&~7U;
    const uint32_t parameterOffset=rawBytes+tile*sizeof(float);
    LocalTensor<uint8_t> mem(TPosition::VECCALC,0,parameterOffset+parameterPitch*8);
    auto raw=mem.ReinterpretCast<half>();
    auto work=mem[rawBytes].ReinterpretCast<float>();
    auto sumAcc=work,squareAcc=work[width];
    auto g=mem[parameterOffset].ReinterpretCast<float>(),b=g[parameterPitch];
    uint32_t lastParameters=uint32_t(-1);

    for(uint32_t row=GetBlockIdx();row<t.totalGroups;row+=t.blocks) {
        const uint64_t base=uint64_t(row)*length;
        const uint32_t c0=(row%t.groups)*t.channelsPerGroup;


        Load(raw,input[base],length);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if(c0!=lastParameters) {
            Load(g,gamma[c0],t.channelsPerGroup);
            Load(b,beta[c0],t.channelsPerGroup);
            lastParameters=c0;
        }
        Duplicate(work,0.0f,tile);PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for(uint32_t off=0;off<length;off+=width) {
            const uint32_t n=length-off<width?length-off:width;
            auto values=raw[off];
            Axpy(sumAcc,values,half(1.0f),n);
            MulAddDst(squareAcc,values,values,n);
            PipeBarrier<PIPE_V>();
        }
        float shift=0.0f;
        float mean=Sum(sumAcc,width)*t.invGroupSize;
        const float second=Sum(squareAcc,width)*t.invGroupSize;
        float variance=second-mean*mean;


        if(!(second<0x1.fffffep127f) || !(variance>=0.0f) ||
            (second>0.0f && variance<=second*0.0625f)) {
            Cast(work,raw,RoundMode::CAST_NONE,8);
            Fence<HardEvent::V_S>();shift=work.GetValue(0);
            float total=0.0f;
            for(uint32_t off=0;off<length;off+=tile) {
                const uint32_t n=length-off<tile?length-off:tile;
                Cast(work,raw[off],RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();
                Adds(work,work,-shift,n);PipeBarrier<PIPE_V>();
                total+=Sum(work,n);
            }
            mean=total*t.invGroupSize;
            total=0.0f;
            for(uint32_t off=0;off<length;off+=tile) {
                const uint32_t n=length-off<tile?length-off:tile;
                Cast(work,raw[off],RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();
                Adds(work,work,-shift,n);PipeBarrier<PIPE_V>();
                Adds(work,work,-mean,n);PipeBarrier<PIPE_V>();
                Mul(work,work,work,n);PipeBarrier<PIPE_V>();
                total+=Sum(work,n);
            }
            variance=total*t.invGroupSize;
        }
        const float inv=1.0f/::sqrt(variance+t.epsilon);
        const bool foldAll=(shift<0.0f?-shift:shift)*inv<16.0f;
        const bool foldMean=(mean<0.0f?-mean:mean)*inv<16.0f;
        Fence<HardEvent::MTE2_S>();
        uint32_t channel=0,channelEnd=spatial;
        float gain=g.GetValue(0),channelBias=b.GetValue(0);
        for(uint32_t off=0;off<length;off+=tile) {
            const uint32_t n=length-off<tile?length-off:tile,next=off+n;
            Cast(work,raw[off],RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();
            uint32_t offset=0;
            for(uint32_t cursor=off;cursor<next;) {
                const uint32_t stop=channelEnd<next?channelEnd:next;
                const uint32_t count=stop-cursor;
                auto segment=work[offset];
                const float scale=gain*inv;
                float bias=channelBias;


                const bool safe=gain<0x1p48f && gain> -0x1p48f &&
                    scale<0x1.fffffep127f && scale> -0x1.fffffep127f;
                set_mask_count();set_vector_mask(0,count);
                if(foldAll && safe)bias-=(shift+mean)*scale;
                else {
                    Adds<float,false>(segment,segment,-shift,MASK_PLACEHOLDER,1,{1,1,8,8});
                    PipeBarrier<PIPE_V>();
                    if(foldMean && safe)bias-=mean*scale;
                    else {
                        Adds<float,false>(segment,segment,-mean,MASK_PLACEHOLDER,1,{1,1,8,8});
                        PipeBarrier<PIPE_V>();
                    }
                }
                if(!safe) {
                    Muls<float,false>(segment,segment,inv,MASK_PLACEHOLDER,1,{1,1,8,8});
                    PipeBarrier<PIPE_V>();
                    Muls<float,false>(segment,segment,gain,MASK_PLACEHOLDER,1,{1,1,8,8});
                } else {
                    Muls<float,false>(segment,segment,scale,MASK_PLACEHOLDER,1,{1,1,8,8});
                }
                PipeBarrier<PIPE_V>();
                Adds<float,false>(segment,segment,bias,MASK_PLACEHOLDER,1,{1,1,8,8});

                offset+=count;cursor=stop;
                if(cursor==channelEnd && cursor<length) {
                    ++channel;channelEnd+=spatial;
                    gain=g.GetValue(channel);channelBias=b.GetValue(channel);
                }
            }
            set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));
            PipeBarrier<PIPE_V>();
            Cast(raw[off],work,RoundMode::CAST_RINT,n);

            PipeBarrier<PIPE_V>();
        }
        Fence<HardEvent::V_MTE3>();
        Store(output[base],raw,length);
        Fence<HardEvent::MTE3_V>();
        Fence<HardEvent::MTE3_MTE2>();
        Fence<HardEvent::V_MTE2>();
    }
    PipeBarrier<PIPE_ALL>();
}

#endif

template<bool Multiply> __aicore__ inline void DenseScalar(LocalTensor<float> values,uint32_t offset,uint32_t count,float scalar) {
    while(count) {
        uint32_t head=offset%8,n=count;
        auto v=values[offset-head];
        if(head) {
            n=count<8-head?count:8-head;
            set_mask_norm();set_vector_mask(0,((uint64_t(1)<<n)-1)<<head);
        } else {set_mask_count();set_vector_mask(0,n);}
        if constexpr(Multiply)Muls<float,false>(v,v,scalar,MASK_PLACEHOLDER,1,{1,1,8,8});
        else Adds<float,false>(v,v,scalar,MASK_PLACEHOLDER,1,{1,1,8,8});
        offset+=n;count-=n;
    }
}

__aicore__ inline void DenseAffine(LocalTensor<float> values,uint32_t offset,uint32_t count,
    float gain,float bias,float mean,float inv,bool centered) {
    const bool safe=gain<0x1p48f && gain> -0x1p48f;
    float scale=gain*inv;
    if(safe && !centered)bias-=mean*scale;
    while(count) {
        uint32_t head=offset%8,n=count;
        auto v=values[offset-head];
        if(head) {
            n=count<8-head?count:8-head;
            set_mask_norm();set_vector_mask(0,((uint64_t(1)<<n)-1)<<head);
        } else {set_mask_count();set_vector_mask(0,n);}
        if(!safe) {
            if(!centered) {Adds<float,false>(v,v,-mean,MASK_PLACEHOLDER,1,{1,1,8,8});PipeBarrier<PIPE_V>();}
            Muls<float,false>(v,v,inv,MASK_PLACEHOLDER,1,{1,1,8,8});PipeBarrier<PIPE_V>();scale=gain;
        }
        Muls<float,false>(v,v,scale,MASK_PLACEHOLDER,1,{1,1,8,8});PipeBarrier<PIPE_V>();
        Adds<float,false>(v,v,bias,MASK_PLACEHOLDER,1,{1,1,8,8});PipeBarrier<PIPE_V>();
        offset+=n;count-=n;
    }
}

__aicore__ inline void RunDenseHalf(GlobalTensor<half> x,GlobalTensor<half> y,
    GlobalTensor<float> gamma,GlobalTensor<float> beta,const GroupNormTilingData& t) {
    const uint32_t length=t.groupSize,padded=(length+63)/64*64,tile=t.tile;
    const uint32_t cp=t.channelsPerGroup,p=(cp+7)/8*8,lanes=tile/8;
    const uint32_t parameterOffset=p<=192?195072:padded*6+tile*5;
    const bool whole=p<=192 && padded*8+256<=parameterOffset;
    LocalTensor<uint8_t> mem(TPosition::VECCALC,0,parameterOffset+p*8);
    auto values=mem.ReinterpretCast<float>(),work=values[padded];
    auto raw=mem[padded*4+tile*4].ReinterpretCast<half>();
    auto sumAcc=mem[padded*6+tile*4].ReinterpretCast<float>(),squareAcc=sumAcc[lanes];
    auto g=mem[parameterOffset].ReinterpretCast<float>(),b=g[p];
    for(uint32_t row=GetBlockIdx();row<t.totalGroups;row+=t.blocks) {
        uint64_t base=uint64_t(row)*length;
        uint32_t c0=(row%t.groups)*cp;
        Load(raw,x[base],length);SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Load(g,gamma[c0],cp);Load(b,beta[c0],cp);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Duplicate(values[padded-64],0.0f,64);PipeBarrier<PIPE_V>();
        Cast(values,raw,RoundMode::CAST_NONE,length);PipeBarrier<PIPE_V>();
        float mean=0.0f,second=0.0f,variance=0.0f;
        if(whole) {
            LocalTensor<float> square(TPosition::VECCALC,padded*4+256,padded);
            mean=RetainedSum(values,square,padded)*t.invGroupSize;
            Mul(square,values,values,padded);PipeBarrier<PIPE_V>();
            second=Sum(square,padded)*t.invGroupSize;variance=second-mean*mean;
        } else {
        Duplicate(sumAcc,0.0f,lanes*2);PipeBarrier<PIPE_V>();
        for(uint32_t off=0;off<padded;off+=tile) {
            uint32_t n=padded-off<tile?padded-off:tile;
            set_mask_count();set_vector_mask(0,n);
            BlockReduceSum<float,false>(work,values[off],1,MASK_PLACEHOLDER,1,1,8);PipeBarrier<PIPE_V>();
            set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));
            Add(sumAcc,sumAcc,work,n/8);PipeBarrier<PIPE_V>();
            Mul(work,values[off],values[off],n);PipeBarrier<PIPE_V>();
            set_mask_count();set_vector_mask(0,n);
            BlockReduceSum<float,false>(work,work,1,MASK_PLACEHOLDER,1,1,8);PipeBarrier<PIPE_V>();
            set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));
            Add(squareAcc,squareAcc,work,n/8);PipeBarrier<PIPE_V>();
        }
        mean=Sum(sumAcc,lanes)*t.invGroupSize;
        second=Sum(squareAcc,lanes)*t.invGroupSize;variance=second-mean*mean;
        }
        bool centered=!(second<0x1.fffffep127f) || !(variance>=0.0f) || (second>0.0f && variance<=second*0.0625f);
        if(centered) {
            float shift=values.GetValue(0),sum=0.0f,square=0.0f;
            for(uint32_t off=0;off<length;off+=tile) {
                uint32_t n=length-off<tile?length-off:tile;
                Adds(work,values[off],-shift,n);PipeBarrier<PIPE_V>();sum+=Sum(work,n);
            }
            mean=sum*t.invGroupSize;
            for(uint32_t off=0;off<length;off+=tile) {
                uint32_t n=length-off<tile?length-off:tile;
                Adds(values[off],values[off],-shift,n);PipeBarrier<PIPE_V>();
                Adds(values[off],values[off],-mean,n);PipeBarrier<PIPE_V>();
                Mul(work,values[off],values[off],n);PipeBarrier<PIPE_V>();square+=Sum(work,n);
            }
            variance=square*t.invGroupSize;
        }
        float inv=1.0f/::sqrt(variance+t.epsilon);
        Fence<HardEvent::V_S>();Fence<HardEvent::MTE2_S>();
        for(uint32_t channel=0;channel<cp;++channel) {
            float gain=g.GetValue(channel);
            if(gain<0x1p48f && gain> -0x1p48f)
                DenseScalar<true>(values,channel*t.spatial,t.spatial,gain*inv);
            else DenseAffine(values,channel*t.spatial,t.spatial,gain,b.GetValue(channel),mean,inv,centered);
        }
        PipeBarrier<PIPE_V>();
        for(uint32_t channel=0;channel<cp;++channel) {
            float gain=g.GetValue(channel),bias=b.GetValue(channel);
            if(gain<0x1p48f && gain> -0x1p48f) {
                if(!centered)bias-=mean*(gain*inv);
                DenseScalar<false>(values,channel*t.spatial,t.spatial,bias);
            }
        }
        PipeBarrier<PIPE_V>();
        set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));
        Cast(raw,values,RoundMode::CAST_RINT,length);Fence<HardEvent::V_MTE3>();
        Store(y[base],raw,length);Fence<HardEvent::MTE3_MTE2>();Fence<HardEvent::MTE3_V>();Fence<HardEvent::V_MTE2>();
    }
    PipeBarrier<PIPE_ALL>();
}

#ifndef GROUP_NORM_PADDED_RETAINED_H
#define GROUP_NORM_PADDED_RETAINED_H
__aicore__ inline uint32_t PaddedSpanSize(uint32_t off,uint32_t length,uint32_t pitch,uint32_t tile) {
    if(pitch<=tile) {
        uint32_t step=tile/pitch*pitch;return length-off<step?length-off:step;
    }
    uint32_t left=pitch-off%pitch;return left<tile?left:tile;
}
__aicore__ inline void LoadPaddedFloat(LocalTensor<float> dst,GlobalTensor<float> src,
    uint64_t base,uint32_t off,uint32_t count,uint32_t spatial,uint32_t pitch) {
    uint32_t channel=off/pitch,column=off%pitch;
    if(column==0 && count%pitch==0) {
        DataCopyPad(dst,src[base+uint64_t(channel)*spatial],DataCopyExtParams{uint16_t(count/pitch),spatial*4,0,0,0},
                    DataCopyPadExtParams<float>{true,0,uint8_t(pitch-spatial),0});
    } else {
        uint32_t valid=spatial-column<count?spatial-column:count;
        DataCopyPad(dst,src[base+uint64_t(channel)*spatial+column],DataCopyExtParams{1,valid*4,0,0,0},
                    DataCopyPadExtParams<float>{true,0,uint8_t(count-valid),0});
    }
}
template<class T> __aicore__ inline void RunPaddedRetained(GlobalTensor<T> x,GlobalTensor<T> y,
    GlobalTensor<float> gamma,GlobalTensor<float> beta,const GroupNormTilingData& t) {
    constexpr bool fp32=IsSameType<T,float>::value;
    if constexpr(!fp32) {
        uint32_t padded=(t.groupSize+63)/64*64,p=(t.channelsPerGroup+7)/8*8;
        if(padded*6+t.tile*5+p*8<=191*1024) {RunDenseHalf(x,y,gamma,beta,t);return;}
    }
    uint32_t s=t.spatial,pitch=t.channelTile,cp=t.channelsPerGroup;
    uint32_t length=pitch*cp,padded=(length+63)/64*64,p=(cp+7)/8*8;
    bool reuse=t.blocks%t.groups==0 && t.totalGroups>t.blocks;
    const bool denseHalf=!fp32 && padded*6+t.tile*5+p*(reuse?16:8)<=191*1024;
    uint32_t dataBytes=padded*4+4*t.tile+(fp32?0:2*(denseHalf?padded:t.tile)),lanes=t.tile/8;
    LocalTensor<uint8_t> mem(TPosition::VECCALC,0,dataBytes+p*(reuse?16:8)+t.tile);
    auto values=mem.ReinterpretCast<float>(),work=values[padded];
    auto raw=mem[padded*4+4*t.tile].template ReinterpretCast<T>();
    auto g=mem[dataBytes].template ReinterpretCast<float>(),b=g[p],originalG=b[p],originalB=originalG[p];
    auto sumAcc=mem[dataBytes+p*(reuse?16:8)].template ReinterpretCast<float>(),squareAcc=sumAcc[lanes];
    bool loaded=false;uint32_t checked=0,unsafe=0;
    for(uint32_t row=GetBlockIdx();row<t.totalGroups;row+=t.blocks) {
        uint64_t base=uint64_t(row)*t.groupSize;uint32_t c0=(row%t.groups)*cp;
        if(reuse) {
            if(!loaded) {Load(originalG,gamma[c0],cp);Load(originalB,beta[c0],cp);loaded=true;}
        } else {Load(g,gamma[c0],cp);Load(b,beta[c0],cp);}
        if constexpr(fp32) {
            uint32_t first=PaddedSpanSize(0,length,pitch,t.tile);
            LoadPaddedFloat(values,x,base,0,first,s,pitch);SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        } else {
            if(denseHalf) {
                DataCopyPad(raw,x[base],DataCopyExtParams{uint16_t(cp),s*2,0,0,0},
                            DataCopyPadExtParams<T>{true,0,uint8_t(pitch-s),T(0)});
                Fence<HardEvent::MTE2_V>();
                Cast(values,raw,RoundMode::CAST_NONE,length);
                Fence<HardEvent::V_MTE2>();
            } else if(pitch<=t.tile) {
                uint32_t capacity=t.tile/pitch;
                for(uint32_t c=0;c<cp;) {
                    uint32_t nr=cp-c<capacity?cp-c:capacity;
                    DataCopyPad(raw,x[base+uint64_t(c)*s],DataCopyExtParams{uint16_t(nr),s*2,0,0,0},
                                DataCopyPadExtParams<T>{true,0,uint8_t(pitch-s),T(0)});
                    Fence<HardEvent::MTE2_V>();Cast(values[c*pitch],raw,RoundMode::CAST_NONE,nr*pitch);
                    Fence<HardEvent::V_MTE2>();c+=nr;
                }
            } else for(uint32_t c=0;c<cp;++c)for(uint32_t off=0;off<s;off+=t.tile) {
                uint32_t n=s-off<t.tile?s-off:t.tile,round=(n+15)/16*16;
                DataCopyPad(raw,x[base+uint64_t(c)*s+off],DataCopyExtParams{1,n*2,0,0,0},
                            DataCopyPadExtParams<T>{true,0,uint8_t(round-n),T(0)});
                Fence<HardEvent::MTE2_V>();Cast(values[c*pitch+off],raw,RoundMode::CAST_NONE,round);
                Fence<HardEvent::V_MTE2>();
            }
        }
        if(reuse) {Adds(g,originalG,0.0f,cp);Adds(b,originalB,0.0f,cp);PipeBarrier<PIPE_V>();}
        Duplicate(sumAcc,0.0f,lanes*2);PipeBarrier<PIPE_V>();
        for(uint32_t off=0;off<length;) {
            uint32_t n=fp32?PaddedSpanSize(off,length,pitch,t.tile):(length-off<t.tile?length-off:t.tile);
            if constexpr(fp32) {
                if(off)WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                if(off+n<length) {
                    uint32_t next=PaddedSpanSize(off+n,length,pitch,t.tile);
                    LoadPaddedFloat(values[off+n],x,base,off+n,next,s,pitch);SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                }
            }
            set_mask_count();set_vector_mask(0,n);
            BlockReduceSum<float,false>(work,values[off],1,MASK_PLACEHOLDER,1,1,8);PipeBarrier<PIPE_V>();
            set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));
            Add(sumAcc,sumAcc,work,n/8);PipeBarrier<PIPE_V>();
            Mul(work,values[off],values[off],n);PipeBarrier<PIPE_V>();
            set_mask_count();set_vector_mask(0,n);
            BlockReduceSum<float,false>(work,work,1,MASK_PLACEHOLDER,1,1,8);PipeBarrier<PIPE_V>();
            set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));
            Add(squareAcc,squareAcc,work,n/8);PipeBarrier<PIPE_V>();
            if constexpr(fp32)Fence<HardEvent::V_MTE2>();
            off+=n;
        }
        float mean=Sum(sumAcc,lanes)*t.invGroupSize;
        float second=Sum(squareAcc,lanes)*t.invGroupSize,variance=second-mean*mean;
        bool stable=!(second<0x1.fffffep127f) || !(variance>=0.0f) || (second>0.0f && variance<=second*0.0625f);
        if(stable) {
            float shift=values.GetValue(0),sum=0.0f,square=0.0f;
            for(uint32_t c=0;c<cp;++c)for(uint32_t off=0;off<s;off+=t.tile) {
                uint32_t n=s-off<t.tile?s-off:t.tile;
                Adds(work,values[c*pitch+off],-shift,n);PipeBarrier<PIPE_V>();sum+=Sum(work,n);
            }
            mean=sum*t.invGroupSize;
            for(uint32_t c=0;c<cp;++c)for(uint32_t off=0;off<s;off+=t.tile) {
                uint32_t n=s-off<t.tile?s-off:t.tile;auto v=values[c*pitch+off];
                Adds(v,v,-shift,n);PipeBarrier<PIPE_V>();Adds(v,v,-mean,n);PipeBarrier<PIPE_V>();
                Mul(work,v,v,n);PipeBarrier<PIPE_V>();square+=Sum(work,n);
            }
            variance=square*t.invGroupSize;
        }
        float inv=1.0f/::sqrt(variance+t.epsilon);uint32_t bit=1U<<(row%t.groups);
        if(denseHalf && pitch>=512) {
            Fence<HardEvent::V_S>();
            set_mask_count();set_vector_mask(0,pitch);
            for(uint32_t c=0;c<cp;++c) {
                auto v=values[c*pitch];
                float gain=g.GetValue(c),bias=b.GetValue(c);
                const bool safe=gain<0x1p48f && gain> -0x1p48f;
                float scale=gain*inv;
                if(safe) {
                    if(!stable)bias-=mean*scale;
                } else {
                    if(!stable) {Adds<float,false>(v,v,-mean,MASK_PLACEHOLDER,1,{1,1,8,8});PipeBarrier<PIPE_V>();}
                    Muls<float,false>(v,v,inv,MASK_PLACEHOLDER,1,{1,1,8,8});PipeBarrier<PIPE_V>();scale=gain;
                }
                Muls<float,false>(v,v,scale,MASK_PLACEHOLDER,1,{1,1,8,8});PipeBarrier<PIPE_V>();
                Adds<float,false>(v,v,bias,MASK_PLACEHOLDER,1,{1,1,8,8});
            }
            set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));PipeBarrier<PIPE_V>();
        } else {
            if(!(checked&bit)) {
                if(!GammaCanFuse(g,work,work[t.tile-256],work[t.tile-64],cp))unsafe|=bit;
                checked|=bit;
            }
            if(unsafe&bit) {
                for(uint32_t off=0;off<length;off+=t.tile) {
                    uint32_t n=length-off<t.tile?length-off:t.tile;
                    if(!stable) {Adds(values[off],values[off],-mean,n);PipeBarrier<PIPE_V>();}
                    Muls(values[off],values[off],inv,n);PipeBarrier<PIPE_V>();
                }
            } else {
                Muls(g,g,inv,cp);PipeBarrier<PIPE_V>();
                if(!stable) {Muls(work,g,mean,cp);PipeBarrier<PIPE_V>();Sub(b,b,work,cp);PipeBarrier<PIPE_V>();}
            }
            BatchBroadcast<1>(values,g,work,cp,pitch);
            BatchBroadcast<2>(values,b,work,cp,pitch);
        }
        if constexpr(fp32) {
            Fence<HardEvent::V_MTE3>();
            DataCopyPad(y[base],values,DataCopyExtParams{uint16_t(cp),s*4,0,0,0});
            Fence<HardEvent::MTE3_V>();
        } else {
            auto output=work.template ReinterpretCast<T>();uint32_t iteration=0,pending=0;
            if(denseHalf) {
                Cast(raw,values,RoundMode::CAST_RINT,length);
                Fence<HardEvent::V_MTE3>();
                DataCopyPad(y[base],raw,DataCopyExtParams{uint16_t(cp),s*2,0,0,0});
                Fence<HardEvent::MTE3_V>();
            } else if(pitch<=t.tile) {
                uint32_t capacity=t.tile/pitch;
                for(uint32_t c=0;c<cp;++iteration) {
                    uint32_t nr=cp-c<capacity?cp-c:capacity,slot=iteration&1;
                    if(pending&(1U<<slot))WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>(slot));
                    Cast(output[slot*t.tile],values[c*pitch],RoundMode::CAST_RINT,nr*pitch);Fence<HardEvent::V_MTE3>();
                    DataCopyPad(y[base+uint64_t(c)*s],output[slot*t.tile],DataCopyExtParams{uint16_t(nr),s*2,0,0,0});
                    SetFlag<HardEvent::MTE3_V>(static_cast<event_t>(slot));pending|=1U<<slot;c+=nr;
                }
            } else for(uint32_t c=0;c<cp;++c)for(uint32_t off=0;off<s;off+=t.tile,++iteration) {
                uint32_t n=s-off<t.tile?s-off:t.tile,slot=iteration&1;
                if(pending&(1U<<slot))WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>(slot));
                Cast(output[slot*t.tile],values[c*pitch+off],RoundMode::CAST_RINT,n);Fence<HardEvent::V_MTE3>();
                Store(y[base+uint64_t(c)*s+off],output[slot*t.tile],n);
                SetFlag<HardEvent::MTE3_V>(static_cast<event_t>(slot));pending|=1U<<slot;
            }
            if(pending&1)WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            if(pending&2)WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }
        Fence<HardEvent::MTE3_MTE2>();Fence<HardEvent::V_MTE2>();
    }
    PipeBarrier<PIPE_ALL>();
}
#endif

#ifndef GROUP_NORM_SINGLETON_H
#define GROUP_NORM_SINGLETON_H
template<class T> __aicore__ inline void RunSingletonRows(GlobalTensor<T> input,GlobalTensor<T> output,
    GlobalTensor<float> gamma,GlobalTensor<float> beta,const GroupNormTilingData& t) {
    constexpr bool fp32=IsSameType<T,float>::value;
    uint32_t channels=t.groups,pitch=(channels+15)/16*16,capacity=256/pitch,rows=t.totalGroups/channels;
    uint32_t cp=(channels+7)/8*8;
    LocalTensor<uint8_t> mem(TPosition::VECCALC,0,1536+cp*8);
    auto value=mem.ReinterpretCast<float>();auto raw=mem[fp32?0:1024].template ReinterpretCast<T>();
    auto g=mem[1536].ReinterpretCast<float>(),b=g[cp];
    Load(g,gamma,channels);Load(b,beta,channels);
    uint32_t gap=(pitch*sizeof(T)-(channels*sizeof(T)+31)/32*32)/32;
    uint8_t right=(32/sizeof(T)-channels%(32/sizeof(T)))%(32/sizeof(T));
    float inv=t.epsilon>0.0f?1.0f:1.0f/::sqrt(t.epsilon);
    for(uint32_t first=GetBlockIdx()*capacity;first<rows;first+=t.blocks*capacity) {
        uint32_t nr=rows-first<capacity?rows-first:capacity,count=nr*pitch;
        DataCopyPad(raw,input[uint64_t(first)*channels],DataCopyExtParams{uint16_t(nr),uint32_t(channels*sizeof(T)),0,gap,0},
                    DataCopyPadExtParams<T>{true,0,right,T(0)});
        Fence<HardEvent::MTE2_V>();
        if constexpr(!fp32) {Cast(value,raw,RoundMode::CAST_NONE,count);PipeBarrier<PIPE_V>();}
        Sub(value,value,value,count);PipeBarrier<PIPE_V>();
        if(!(t.epsilon>0.0f)) {Muls(value,value,inv,count);PipeBarrier<PIPE_V>();}
        BinaryRepeatParams rep{1,1,1,uint8_t(pitch/8),uint8_t(pitch/8),0};
        Mul(value,value,g,channels,nr,rep);PipeBarrier<PIPE_V>();
        Add(value,value,b,channels,nr,rep);PipeBarrier<PIPE_V>();
        if constexpr(!fp32)Cast(raw,value,RoundMode::CAST_RINT,count);
        Fence<HardEvent::V_MTE3>();
        DataCopyPad(output[uint64_t(first)*channels],raw,DataCopyExtParams{uint16_t(nr),uint32_t(channels*sizeof(T)),gap,0,0});
        Fence<HardEvent::MTE3_V>();Fence<HardEvent::MTE3_MTE2>();Fence<HardEvent::V_MTE2>();
    }
    PipeBarrier<PIPE_ALL>();
}
template<class T> __aicore__ inline void RunSingleton(GlobalTensor<T> input,GlobalTensor<T> output,
    GlobalTensor<float> gamma,GlobalTensor<float> beta,const GroupNormTilingData& t) {
    if(t.groups>1 && t.groups<=64) {RunSingletonRows(input,output,gamma,beta,t);return;}
    constexpr bool fp32=IsSameType<T,float>::value;
    uint32_t cp=(t.groups+7)/8*8;
    LocalTensor<uint8_t> mem(TPosition::VECCALC,0,5632+cp*8);
    auto value=mem.ReinterpretCast<float>(),indexFloat=value[256],quotient=value[512];
    auto indices=mem[3072].template ReinterpretCast<uint32_t>();
    auto g=value[1024],b=g[cp],affine=b[cp];
    auto raw=affine[256].template ReinterpretCast<T>();
    Load(g,gamma,t.groups);Load(b,beta,t.groups);
    float inv=t.epsilon>0.0f?1.0f:1.0f/::sqrt(t.epsilon),invC=1.0f/float(int32_t(t.groups));
    bool power=t.groups<=256 && (t.groups&(t.groups-1))==0;
    float singletonGain=0.0f,singletonBias=0.0f;
    if(power) {
        Fence<HardEvent::MTE2_S>();Fence<HardEvent::MTE2_V>();
        if(t.groups==1) {singletonGain=g.GetValue(0);singletonBias=b.GetValue(0);}
        else {
            uint32_t filled=t.groups;
            if(filled<8) {
                for(uint32_t i=0;i<8;++i) {
                    indexFloat.SetValue(i,g.GetValue(i%t.groups));quotient.SetValue(i,b.GetValue(i%t.groups));
                }
                Fence<HardEvent::S_V>();filled=8;
            } else {
                Adds(indexFloat,g,0.0f,filled);Adds(quotient,b,0.0f,filled);PipeBarrier<PIPE_V>();
            }
            while(filled<256) {
                Adds(indexFloat[filled],indexFloat,0.0f,filled);Adds(quotient[filled],quotient,0.0f,filled);
                PipeBarrier<PIPE_V>();filled*=2;
            }
        }
    }
    for(uint32_t pos=GetBlockIdx()*256;pos<t.totalGroups;pos+=t.blocks*256) {
        uint32_t n=t.totalGroups-pos<256?t.totalGroups-pos:256;
        if constexpr(fp32)Load(value,input[pos],n);else Load(raw,input[pos],n);
        Fence<HardEvent::MTE2_V>();
        if constexpr(!fp32) {Cast(value,raw,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();}

        Sub(value,value,value,n);PipeBarrier<PIPE_V>();
        if(!(t.epsilon>0.0f)) {Muls(value,value,inv,n);PipeBarrier<PIPE_V>();}
        if(t.groups==1) {
            Muls(value,value,singletonGain,n);PipeBarrier<PIPE_V>();Adds(value,value,singletonBias,n);PipeBarrier<PIPE_V>();
        } else if(power) {
            Mul(value,value,indexFloat,n);PipeBarrier<PIPE_V>();Add(value,value,quotient,n);PipeBarrier<PIPE_V>();
        } else {
        Fence<HardEvent::V_S>();
        uint32_t seed=n<8?n:8;
        for(uint32_t i=0;i<seed;++i)indexFloat.SetValue(i,float(int32_t(pos%t.groups+i)));
        Fence<HardEvent::S_V>();
        for(uint32_t filled=seed;filled<n;) {
            uint32_t k=n-filled<filled?n-filled:filled;
            Adds(indexFloat[filled],indexFloat,float(int32_t(filled)),k);PipeBarrier<PIPE_V>();filled+=k;
        }
        Muls(quotient,indexFloat,invC,n);PipeBarrier<PIPE_V>();

        Adds(quotient,quotient,0.25f*invC,n);PipeBarrier<PIPE_V>();
        Cast(quotient,quotient,RoundMode::CAST_FLOOR,n);PipeBarrier<PIPE_V>();
        Muls(quotient,quotient,float(int32_t(t.groups)),n);PipeBarrier<PIPE_V>();
        Sub(indexFloat,indexFloat,quotient,n);PipeBarrier<PIPE_V>();
        Muls(indexFloat,indexFloat,4.0f,n);PipeBarrier<PIPE_V>();
        Cast(indices.template ReinterpretCast<int32_t>(),indexFloat,RoundMode::CAST_RINT,n);PipeBarrier<PIPE_V>();
        Gather(affine,g,indices,0,n);PipeBarrier<PIPE_V>();
        Mul(value,value,affine,n);PipeBarrier<PIPE_V>();
        Gather(affine,b,indices,0,n);PipeBarrier<PIPE_V>();
        Add(value,value,affine,n);PipeBarrier<PIPE_V>();
        }
        if constexpr(fp32) {Fence<HardEvent::V_MTE3>();Store(output[pos],value,n);}
        else {Cast(raw,value,RoundMode::CAST_RINT,n);Fence<HardEvent::V_MTE3>();Store(output[pos],raw,n);}
        Fence<HardEvent::MTE3_V>();Fence<HardEvent::MTE3_MTE2>();Fence<HardEvent::V_MTE2>();
    }
    PipeBarrier<PIPE_ALL>();
}
#endif

#ifndef GROUP_NORM_GATHER_H
#define GROUP_NORM_GATHER_H
__aicore__ inline void GatherAffine(LocalTensor<float> values,LocalTensor<float> temp,
    LocalTensor<uint32_t> indices,LocalTensor<float> gamma,LocalTensor<float> beta,
    uint32_t offset,uint32_t spatial,uint32_t n) {
    bool power=(spatial&(spatial-1))==0;
    Fence<HardEvent::V_S>();
    uint32_t seed=n<8?n:8;
    for(uint32_t i=0;i<seed;++i)temp.SetValue(i,float(int32_t(offset+i))+(power?0.0f:0.25f));
    Fence<HardEvent::S_V>();
    for(uint32_t filled=seed;filled<n;) {
        uint32_t copied=n-filled<filled?n-filled:filled;
        Adds(temp[filled],temp,float(int32_t(filled)),copied);PipeBarrier<PIPE_V>();filled+=copied;
    }
    if(power) {
        uint32_t shift=0;while((1U<<shift)<spatial)++shift;
        Cast(indices.ReinterpretCast<int32_t>(),temp,RoundMode::CAST_RINT,n);PipeBarrier<PIPE_V>();
        ShiftRight(indices,indices,shift,n);PipeBarrier<PIPE_V>();
    } else {
        Muls(temp,temp,1.0f/float(int32_t(spatial)),n);PipeBarrier<PIPE_V>();
        Cast(indices.ReinterpretCast<int32_t>(),temp,RoundMode::CAST_FLOOR,n);PipeBarrier<PIPE_V>();
    }
    ShiftLeft(indices,indices,uint32_t(2),n);PipeBarrier<PIPE_V>();
    Gather(temp,gamma,indices,0,n);PipeBarrier<PIPE_V>();Mul(values,values,temp,n);PipeBarrier<PIPE_V>();
    Gather(temp,beta,indices,0,n);PipeBarrier<PIPE_V>();Add(values,values,temp,n);PipeBarrier<PIPE_V>();
}

__aicore__ inline bool GatherIndexCacheEnabled(const GroupNormTilingData& t) {
#if defined(GN_GATHER_INDEX_CACHE_PROBE) && GN_GATHER_INDEX_CACHE_PROBE != 0
    return (t.flags&(1U<<16))!=0;
#else
    return true;
#endif
}
__aicore__ inline uint32_t GatherIndexCacheStride(uint32_t tile,uint32_t spatial) {
    uint32_t divisor=spatial,other=8;
    while(other) {uint32_t remainder=divisor%other;divisor=other;other=remainder;}
    const uint32_t alignment=spatial/divisor*8;
    return tile/alignment*alignment;
}

__aicore__ inline void BuildGatherIndexTemplate(LocalTensor<float> temp,
    LocalTensor<uint32_t> indices,uint32_t offset,uint32_t spatial,uint32_t n) {
    bool power=(spatial&(spatial-1))==0;
    Fence<HardEvent::V_S>();
    uint32_t seed=n<8?n:8;
    for(uint32_t i=0;i<seed;++i)temp.SetValue(i,float(int32_t(offset+i))+(power?0.0f:0.25f));
    Fence<HardEvent::S_V>();
    for(uint32_t filled=seed;filled<n;) {
        uint32_t copied=n-filled<filled?n-filled:filled;
        Adds(temp[filled],temp,float(int32_t(filled)),copied);PipeBarrier<PIPE_V>();filled+=copied;
    }
    if(power) {
        uint32_t shift=0;while((1U<<shift)<spatial)++shift;
        Cast(indices.ReinterpretCast<int32_t>(),temp,RoundMode::CAST_RINT,n);PipeBarrier<PIPE_V>();
        ShiftRight(indices,indices,shift,n);PipeBarrier<PIPE_V>();
    } else {
        Muls(temp,temp,1.0f/float(int32_t(spatial)),n);PipeBarrier<PIPE_V>();
        Cast(indices.ReinterpretCast<int32_t>(),temp,RoundMode::CAST_FLOOR,n);PipeBarrier<PIPE_V>();
    }
    ShiftLeft(indices,indices,uint32_t(2),n);PipeBarrier<PIPE_V>();
}
#endif

#ifndef GROUP_NORM_TINY_H
#define GROUP_NORM_TINY_H
template<class T> __aicore__ inline void RunTinyFlat(GlobalTensor<T> input,GlobalTensor<T> output,
    GlobalTensor<float> gamma,GlobalTensor<float> beta,const GroupNormTilingData& t) {
    constexpr bool fp32=IsSameType<T,float>::value;
    LocalTensor<uint8_t> mem(TPosition::VECCALC,0,128);
    auto value=mem.ReinterpretCast<float>();auto raw=mem[32].template ReinterpretCast<T>();
    auto gain=mem[64].template ReinterpretCast<float>(),bias=mem[96].template ReinterpretCast<float>();
    uint32_t last=uint32_t(-1),n=uint32_t(t.groupSize);
    for(uint32_t row=GetBlockIdx();row<t.totalGroups;row+=t.blocks) {
        uint64_t base=uint64_t(row)*n;uint32_t c0=(row%t.groups)*n;
        if constexpr(fp32)Load(value,input[base],n);else Load(raw,input[base],n);
        if(c0!=last) {Load(gain,gamma[c0],n);Load(bias,beta[c0],n);last=c0;}
        Fence<HardEvent::MTE2_S>();
        if constexpr(!fp32) {Fence<HardEvent::MTE2_V>();Cast(value,raw,RoundMode::CAST_NONE,n);Fence<HardEvent::V_S>();}
        float shift=value.GetValue(0),centered[5]={},mean=0.0f,sq=0.0f;
        #pragma unroll
        for(uint32_t i=0;i<5;++i)if(i<n)centered[i]=value.GetValue(i)-shift;
        #pragma unroll
        for(uint32_t i=0;i<5;++i)mean+=centered[i];
        mean*=t.invGroupSize;
        #pragma unroll
        for(uint32_t i=0;i<5;++i)if(i<n) {float v=centered[i]-mean;sq+=v*v;}
        float inv=1.0f/::sqrt(sq*t.invGroupSize+t.epsilon);
        #pragma unroll
        for(uint32_t i=0;i<5;++i)if(i<n)value.SetValue(i,((centered[i]-mean)*inv)*gain.GetValue(i)+bias.GetValue(i));
        if constexpr(fp32) {Fence<HardEvent::S_MTE3>();Store(output[base],value,n);Fence<HardEvent::MTE3_S>();}
        else {Fence<HardEvent::S_V>();Cast(raw,value,RoundMode::CAST_RINT,n);Fence<HardEvent::V_MTE3>();Store(output[base],raw,n);Fence<HardEvent::MTE3_V>();}
        Fence<HardEvent::MTE3_MTE2>();
    }
    PipeBarrier<PIPE_ALL>();
}
template<class T> __aicore__ inline void RunTiny(GlobalTensor<T> input,GlobalTensor<T> output,
    GlobalTensor<float> gamma,GlobalTensor<float> beta,const GroupNormTilingData& t) {
    if(t.spatial==1 && t.groupSize<=5) {RunTinyFlat(input,output,gamma,beta,t);return;}
    constexpr bool fp32=IsSameType<T,float>::value;
    LocalTensor<uint8_t> mem(TPosition::VECCALC,0,128);
    auto value=mem.ReinterpretCast<float>();auto raw=mem[32].template ReinterpretCast<T>();
    auto gain=mem[64].template ReinterpretCast<float>(),bias=mem[96].template ReinterpretCast<float>();
    uint32_t last=uint32_t(-1),n=uint32_t(t.groupSize);
    for(uint32_t row=GetBlockIdx();row<t.totalGroups;row+=t.blocks) {
        uint64_t base=uint64_t(row)*n;uint32_t c0=(row%t.groups)*t.channelsPerGroup;
        if constexpr(fp32)Load(value,input[base],n);else Load(raw,input[base],n);
        if(c0!=last) {Load(gain,gamma[c0],t.channelsPerGroup);Load(bias,beta[c0],t.channelsPerGroup);last=c0;}
        Fence<HardEvent::MTE2_S>();
        if constexpr(!fp32) {Fence<HardEvent::MTE2_V>();Cast(value,raw,RoundMode::CAST_NONE,n);Fence<HardEvent::V_S>();}
        float shift=value.GetValue(0),mean=0.0f,sq=0.0f;
        for(uint32_t i=0;i<n;++i)mean+=value.GetValue(i)-shift;
        mean*=t.invGroupSize;
        for(uint32_t i=0;i<n;++i) {float v=(value.GetValue(i)-shift)-mean;sq+=v*v;}
        float inv=1.0f/::sqrt(sq*t.invGroupSize+t.epsilon);
        uint32_t i=0;
        for(uint32_t c=0;c<t.channelsPerGroup;++c) {
            float gv=gain.GetValue(c),bv=bias.GetValue(c);
            for(uint32_t j=0;j<t.spatial;++j,++i) {
                float v=((value.GetValue(i)-shift)-mean)*inv;
                value.SetValue(i,v*gv+bv);
            }
        }
        if constexpr(fp32) {Fence<HardEvent::S_MTE3>();Store(output[base],value,n);Fence<HardEvent::MTE3_S>();}
        else {Fence<HardEvent::S_V>();Cast(raw,value,RoundMode::CAST_RINT,n);Fence<HardEvent::V_MTE3>();Store(output[base],raw,n);Fence<HardEvent::MTE3_V>();}
        Fence<HardEvent::MTE3_MTE2>();
    }
    PipeBarrier<PIPE_ALL>();
}
#endif

#ifndef GROUP_NORM_SMALL_H
#define GROUP_NORM_SMALL_H

template<class T> __aicore__ inline void RunSmallVector(GlobalTensor<T> x,GlobalTensor<T> y,
    GlobalTensor<float> gamma,GlobalTensor<float> beta,const GroupNormTilingData& t) {
    constexpr bool fp32=IsSameType<T,float>::value;
    uint32_t align=fp32?8:16,pitch=(uint32_t(t.spatial)+align-1)/align*align;
    uint32_t count=pitch*t.channelsPerGroup;

    LocalTensor<uint8_t> mem(TPosition::VECCALC,0,1024);
    auto z=mem.ReinterpretCast<float>(),work=mem[256].template ReinterpretCast<float>();
    auto g=mem[512].template ReinterpretCast<float>(),b=g[8],meta=b[8];
    auto raw=mem[fp32?0:832].template ReinterpretCast<T>();
    uint32_t gap=(pitch*sizeof(T)-(t.spatial*sizeof(T)+31)/32*32)/32;
    uint8_t right=(32/sizeof(T)-t.spatial%(32/sizeof(T)))%(32/sizeof(T));
    uint32_t last=uint32_t(-1);
    uint64_t laneBits=t.spatial==64?uint64_t(-1):((uint64_t(1)<<t.spatial)-1);
    uint64_t valid[2]={0,0};
    for(uint32_t channel=0;channel<t.channelsPerGroup;++channel)valid[0]|=laneBits<<(channel*pitch);
    for(uint32_t row=GetBlockIdx();row<t.totalGroups;row+=t.blocks) {
        uint64_t base=uint64_t(row)*t.groupSize;
        uint32_t c0=(row%t.groups)*t.channelsPerGroup;
        DataCopyPad(raw,x[base],DataCopyExtParams{uint16_t(t.channelsPerGroup),uint32_t(t.spatial*sizeof(T)),0,gap,0},
                    DataCopyPadExtParams<T>{true,0,right,T(0)});
        if(c0!=last) {Load(g,gamma[c0],t.channelsPerGroup);Load(b,beta[c0],t.channelsPerGroup);last=c0;}
        Fence<HardEvent::MTE2_V>();
        if constexpr(!fp32) {Cast(z,raw,RoundMode::CAST_NONE,count);PipeBarrier<PIPE_V>();}
        Brcb(work,z,1,{1,8});PipeBarrier<PIPE_V>();
        Sub(z,z,work,count,1,{1,1,0,8,8,0});PipeBarrier<PIPE_V>();
        WholeReduceSum(meta,z,valid,1,1,1,8);PipeBarrier<PIPE_V>();
        Muls(meta,meta,t.invGroupSize,1);PipeBarrier<PIPE_V>();
        Brcb(work,meta,1,{1,8});PipeBarrier<PIPE_V>();
        Sub(z,z,work,count,1,{1,1,0,8,8,0});PipeBarrier<PIPE_V>();
        Mul(work,z,z,count);PipeBarrier<PIPE_V>();
        WholeReduceSum(meta,work,valid,1,1,1,8);PipeBarrier<PIPE_V>();
        SmallStandardDeviation(meta,t.invGroupSize,t.epsilon);
        Brcb(work,meta,1,{1,8});PipeBarrier<PIPE_V>();
        Div(z,z,work,count,1,{1,1,0,8,8,0});PipeBarrier<PIPE_V>();
        Brcb(work,g,(t.channelsPerGroup+7)/8,{1,8});PipeBarrier<PIPE_V>();
        Mul(z,z,work,uint32_t(t.spatial),t.channelsPerGroup,{1,1,0,uint8_t(pitch/8),uint8_t(pitch/8),1});PipeBarrier<PIPE_V>();
        Brcb(work,b,(t.channelsPerGroup+7)/8,{1,8});PipeBarrier<PIPE_V>();
        Add(z,z,work,uint32_t(t.spatial),t.channelsPerGroup,{1,1,0,uint8_t(pitch/8),uint8_t(pitch/8),1});PipeBarrier<PIPE_V>();
        if constexpr(!fp32)Cast(raw,z,RoundMode::CAST_RINT,count);
        Fence<HardEvent::V_MTE3>();
        DataCopyPad(y[base],raw,DataCopyExtParams{uint16_t(t.channelsPerGroup),uint32_t(t.spatial*sizeof(T)),gap,0,0});
        ShortStoreWait();
    }
    ShortFinish();
}
#endif

#ifndef GROUP_NORM_FLAT_H
#define GROUP_NORM_FLAT_H

template<class T> __aicore__ inline void RunFlatVector(GlobalTensor<T> x,GlobalTensor<T> y,
    GlobalTensor<float> gamma,GlobalTensor<float> beta,const GroupNormTilingData& t) {
    constexpr bool fp32=IsSameType<T,float>::value;
    LocalTensor<uint8_t> mem(TPosition::VECCALC,0,2048);
    auto z=mem.ReinterpretCast<float>(),work=mem[256].template ReinterpretCast<float>();
    auto meta=mem[512].template ReinterpretCast<float>();
    auto g=mem[768].template ReinterpretCast<float>(),b=mem[1280].template ReinterpretCast<float>();
    auto raw=mem[fp32?0:1792].template ReinterpretCast<T>();
    uint32_t count=t.groupSize,last=uint32_t(-1);
    for(uint32_t row=GetBlockIdx();row<t.totalGroups;row+=t.blocks) {
        uint64_t base=uint64_t(row)*count;uint32_t c0=(row%t.groups)*count;
        Load(raw,x[base],count);
        if(c0!=last) {Load(g,gamma[c0],count);Load(b,beta[c0],count);last=c0;}
        Fence<HardEvent::MTE2_V>();
        if constexpr(!fp32) {Cast(z,raw,RoundMode::CAST_NONE,count);PipeBarrier<PIPE_V>();}
        Brcb(work,z,1,{1,8});PipeBarrier<PIPE_V>();
        Sub(z,z,work,count,1,{1,1,0,8,8,0});PipeBarrier<PIPE_V>();
        WholeReduceSum(meta,z,count,1,1,1,8);PipeBarrier<PIPE_V>();
        Muls(meta,meta,t.invGroupSize,1);PipeBarrier<PIPE_V>();
        Brcb(work,meta,1,{1,8});PipeBarrier<PIPE_V>();
        Sub(z,z,work,count,1,{1,1,0,8,8,0});PipeBarrier<PIPE_V>();
        Mul(work,z,z,count);PipeBarrier<PIPE_V>();
        WholeReduceSum(meta,work,count,1,1,1,8);PipeBarrier<PIPE_V>();
        SmallStandardDeviation(meta,t.invGroupSize,t.epsilon);
        Brcb(work,meta,1,{1,8});PipeBarrier<PIPE_V>();
        Div(z,z,work,count,1,{1,1,0,8,8,0});PipeBarrier<PIPE_V>();
        Mul(z,z,g,count);PipeBarrier<PIPE_V>();Add(z,z,b,count);PipeBarrier<PIPE_V>();
        if constexpr(!fp32)Cast(raw,z,RoundMode::CAST_RINT,count);
        Fence<HardEvent::V_MTE3>();Store(y[base],raw,count);
        ShortStoreWait();
    }
    ShortFinish();
}
#endif

#ifndef GROUP_NORM_PAIRWISE_H
#define GROUP_NORM_PAIRWISE_H


template<class T> __aicore__ inline void RunTinyPairs(GlobalTensor<T> x,GlobalTensor<T> y,
    GlobalTensor<float> gamma,GlobalTensor<float> beta,const GroupNormTilingData& t) {
    constexpr bool fp32=IsSameType<T,float>::value;
    LocalTensor<uint8_t> mem(TPosition::VECCALC,0,1024);
    auto z=mem.ReinterpretCast<float>(),pairs=mem[256].template ReinterpretCast<float>();
    auto squares=mem[512].template ReinterpretCast<float>(),meta=mem[768].template ReinterpretCast<float>();
    auto indices=mem[832].template ReinterpretCast<uint32_t>();
    auto g=mem[896].template ReinterpretCast<float>(),b=mem[928].template ReinterpretCast<float>();
    auto raw=mem[fp32?0:960].template ReinterpretCast<T>();
    uint32_t n=uint32_t(t.groupSize),last=uint32_t(-1);
    uint64_t rowBits=(uint64_t(1)<<n)-1,valid[2]={0,0};
    for(uint32_t row=0;row<n;++row)valid[0]|=rowBits<<(row*8);
    uint64_t channelBits=(uint64_t(1)<<t.spatial)-1;
    if(t.spatial>1 && t.channelsPerGroup>1) {
        for(uint32_t c=0;c<t.channelsPerGroup;++c) {
            uint64_t active[2]={channelBits<<(c*uint32_t(t.spatial)),0};
            Duplicate(indices,c*4,active,1,1,8);
        }
        PipeBarrier<PIPE_V>();
    }
    for(uint32_t row=GetBlockIdx();row<t.totalGroups;row+=t.blocks) {
        uint64_t base=uint64_t(row)*n;uint32_t c0=(row%t.groups)*t.channelsPerGroup;
        Load(raw,x[base],n);
        if(c0!=last) {Load(g,gamma[c0],t.channelsPerGroup);Load(b,beta[c0],t.channelsPerGroup);last=c0;}
        Fence<HardEvent::MTE2_V>();
        if constexpr(!fp32) {Cast(z,raw,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();}
        Brcb(pairs,z,1,{1,8});PipeBarrier<PIPE_V>();
        Sub(pairs,pairs,z,64,1,{1,1,0,8,8,0});PipeBarrier<PIPE_V>();
        BlockReduceSum(z,pairs,1,valid,1,1,8);PipeBarrier<PIPE_V>();
        Muls(z,z,t.invGroupSize,n);PipeBarrier<PIPE_V>();
        Mul(squares,z,z,n);PipeBarrier<PIPE_V>();
        WholeReduceSum(meta,squares,n,1,1,1,8);PipeBarrier<PIPE_V>();
        SmallStandardDeviation(meta,t.invGroupSize,t.epsilon);
        Brcb(pairs,meta,1,{1,8});PipeBarrier<PIPE_V>();
        Div(z,z,pairs,n,1,{1,1,0,8,8,0});PipeBarrier<PIPE_V>();
        if(t.spatial==1) {
            Mul(z,z,g,n);PipeBarrier<PIPE_V>();
            Add(z,z,b,n);PipeBarrier<PIPE_V>();
        } else if(t.channelsPerGroup==1) {
            Brcb(pairs,g,1,{1,8});PipeBarrier<PIPE_V>();
            Mul(z,z,pairs,n);PipeBarrier<PIPE_V>();
            Brcb(pairs,b,1,{1,8});PipeBarrier<PIPE_V>();
            Add(z,z,pairs,n);PipeBarrier<PIPE_V>();
        } else {
            Gather(pairs,g,indices,0,n);PipeBarrier<PIPE_V>();
            Mul(z,z,pairs,n);PipeBarrier<PIPE_V>();
            Gather(pairs,b,indices,0,n);PipeBarrier<PIPE_V>();
            Add(z,z,pairs,n);PipeBarrier<PIPE_V>();
        }
        if constexpr(!fp32)Cast(raw,z,RoundMode::CAST_RINT,n);
        Fence<HardEvent::V_MTE3>();Store(y[base],raw,n);
        ShortStoreWait();
    }
    ShortFinish();
}
#endif

#ifndef GROUP_NORM_MICRO_BATCH_H
#define GROUP_NORM_MICRO_BATCH_H

template<class T> __aicore__ inline void RunMicroBatch(GlobalTensor<T> x,GlobalTensor<T> y,
    GlobalTensor<float> gamma,GlobalTensor<float> beta,const GroupNormTilingData& t) {
    constexpr bool fp32=IsSameType<T,float>::value;
    uint32_t spatial=t.spatial,align=fp32?8:16,pitch=(spatial+align-1)/align*align;
    uint32_t rows=t.totalGroups,width=pitch*t.channelsPerGroup,count=rows*width;
    uint32_t allChannels=rows*t.channelsPerGroup;
    LocalTensor<uint8_t> mem(TPosition::VECCALC,0,1024);
    auto z=mem.ReinterpretCast<float>(),work=mem[256].template ReinterpretCast<float>();
    auto g=mem[512].template ReinterpretCast<float>(),b=g[8],meta=b[8];
    auto mean=meta[8],var=meta[16],ones=meta[24];
    auto raw=mem[fp32?0:832].template ReinterpretCast<T>();
    uint32_t gap=(pitch*sizeof(T)-(spatial*sizeof(T)+31)/32*32)/32;
    uint8_t right=(32/sizeof(T)-spatial%(32/sizeof(T)))%(32/sizeof(T));
    DataCopyPad(raw,x,DataCopyExtParams{uint16_t(allChannels),uint32_t(spatial*sizeof(T)),0,gap,0},
                DataCopyPadExtParams<T>{true,0,right,T(0)});
    Load(g,gamma,allChannels);Load(b,beta,allChannels);
    Fence<HardEvent::MTE2_V>();
    if constexpr(!fp32) {Cast(z,raw,RoundMode::CAST_NONE,count);PipeBarrier<PIPE_V>();}
    uint64_t padding=spatial==pitch?0:
        (pitch==64?uint64_t(-1):((uint64_t(1)<<pitch)-1))&~((uint64_t(1)<<spatial)-1);
    uint64_t padMask[2]={padding,0};
    BinaryRepeatParams rep{1,1,0,uint8_t(width/8),uint8_t(width/8),1};
    WholeReduceSum(meta,z,1,rows,1,1,width/8);PipeBarrier<PIPE_V>();
    Brcb(work,meta,1,{1,8});PipeBarrier<PIPE_V>();
    Sub(z,z,work,width,rows,rep);PipeBarrier<PIPE_V>();
    if(padding) {Duplicate(z,0.0f,padMask,allChannels,1,pitch/8);PipeBarrier<PIPE_V>();}
    WholeReduceSum(mean,z,width,rows,1,1,width/8);PipeBarrier<PIPE_V>();
    Brcb(work,mean,1,{1,8});PipeBarrier<PIPE_V>();
    Axpy(z,work,-t.invGroupSize,width,rows,{1,0,uint8_t(width/8),1});PipeBarrier<PIPE_V>();
    Mul(work,z,z,count);PipeBarrier<PIPE_V>();
    if(padding) {Duplicate(work,0.0f,padMask,allChannels,1,pitch/8);PipeBarrier<PIPE_V>();}
    WholeReduceSum(var,work,width,rows,1,1,width/8);PipeBarrier<PIPE_V>();
    Muls(var,var,t.invGroupSize,rows);PipeBarrier<PIPE_V>();
    Adds(var,var,t.epsilon,rows);PipeBarrier<PIPE_V>();
    Sqrt(var,var,rows);Duplicate(ones,1.0f,rows);PipeBarrier<PIPE_V>();
    Div(var,ones,var,rows);PipeBarrier<PIPE_V>();
    Brcb(work,var,1,{1,8});PipeBarrier<PIPE_V>();
    Mul(z,z,work,width,rows,rep);PipeBarrier<PIPE_V>();
    BinaryRepeatParams affine{1,1,0,uint8_t(pitch/8),uint8_t(pitch/8),1};
    Brcb(work,g,1,{1,8});PipeBarrier<PIPE_V>();
    Mul(z,z,work,spatial,allChannels,affine);PipeBarrier<PIPE_V>();
    Brcb(work,b,1,{1,8});PipeBarrier<PIPE_V>();
    Add(z,z,work,spatial,allChannels,affine);PipeBarrier<PIPE_V>();
    if constexpr(!fp32)Cast(raw,z,RoundMode::CAST_RINT,count);
    Fence<HardEvent::V_MTE3>();
    DataCopyPad(y,raw,DataCopyExtParams{uint16_t(allChannels),uint32_t(spatial*sizeof(T)),gap,0,0});
    PipeBarrier<PIPE_ALL>();
}
#endif

#ifndef GROUP_NORM_PACKED_PAIRS_H
#define GROUP_NORM_PACKED_PAIRS_H


template<class T> __aicore__ inline void RunPackedGroups(GlobalTensor<T> x,GlobalTensor<T> y,
    GlobalTensor<float> gamma,GlobalTensor<float> beta,const GroupNormTilingData& t) {
    if constexpr(!IsSameType<T,float>::value) {RunMicroBatch<T>(x,y,gamma,beta,t);return;}
    else {
        uint32_t length=uint32_t(t.groupSize),rows=t.groups,count=rows*8;
        uint32_t channels=rows*t.channelsPerGroup,samples=t.totalGroups/rows;
        uint32_t parameterOffset=256+rows*256;
        LocalTensor<uint8_t> mem(TPosition::VECCALC,0,4096);
        auto z=mem.ReinterpretCast<float>(),pairs=mem[256].template ReinterpretCast<float>();
        auto g=mem[parameterOffset].template ReinterpretCast<float>(),b=g[8],variance=b[8];
        auto indices=mem[parameterOffset+96].template ReinterpretCast<uint32_t>();
        uint64_t rowBits=(uint64_t(1)<<length)-1,pairMask[2]={0,0},realMask[2]={0,0};
        for(uint32_t i=0;i<length;++i)pairMask[0]|=rowBits<<(i*8);
        for(uint32_t r=0;r<rows;++r)realMask[0]|=rowBits<<(r*8);
        if(t.channelsPerGroup>1) {
            Duplicate(indices,uint32_t(0),count);PipeBarrier<PIPE_V>();
            uint64_t bits=(uint64_t(1)<<t.spatial)-1;
            for(uint32_t r=0;r<rows;++r)for(uint32_t c=0;c<t.channelsPerGroup;++c) {
                uint64_t active[2]={bits<<(r*8+c*uint32_t(t.spatial)),0};
                Duplicate(indices,(r*t.channelsPerGroup+c)*4,active,1,1,8);
            }
            PipeBarrier<PIPE_V>();
        }
        Load(g,gamma,channels);Load(b,beta,channels);
        for(uint32_t sample=GetBlockIdx();sample<samples;sample+=t.blocks) {
            uint64_t base=uint64_t(sample)*rows*length;
            DataCopyPad(z,x[base],DataCopyExtParams{uint16_t(rows),length*4,0,0,0},
                DataCopyPadExtParams<float>{true,0,uint8_t(8-length),0.0f});
            Fence<HardEvent::MTE2_V>();
            Brcb(pairs,z,rows,{1,8});PipeBarrier<PIPE_V>();
            Sub(pairs,pairs,z,64,rows,{1,1,0,8,8,1});PipeBarrier<PIPE_V>();
            BlockReduceSum(z,pairs,rows,pairMask,1,1,8);PipeBarrier<PIPE_V>();
            Muls(z,z,t.invGroupSize,count);PipeBarrier<PIPE_V>();
            Mul(pairs,z,z,count);PipeBarrier<PIPE_V>();
            BlockReduceSum(variance,pairs,1,realMask,1,1,8);PipeBarrier<PIPE_V>();
            set_mask_norm();set_vector_mask(0,(uint64_t(1)<<rows)-1);
            Muls<float,false>(variance,variance,t.invGroupSize,MASK_PLACEHOLDER,1,{1,1,8,8});PipeBarrier<PIPE_V>();
            Adds<float,false>(variance,variance,t.epsilon,MASK_PLACEHOLDER,1,{1,1,8,8});PipeBarrier<PIPE_V>();
            Sqrt<float,false>(variance,variance,MASK_PLACEHOLDER,1,{1,1,8,8});PipeBarrier<PIPE_V>();
            set_vector_mask(uint64_t(-1),uint64_t(-1));
            Brcb(pairs,variance,1,{1,8});PipeBarrier<PIPE_V>();
            Div(z,z,pairs,count);PipeBarrier<PIPE_V>();
            if(t.channelsPerGroup==1) {
                Brcb(pairs,g,1,{1,8});PipeBarrier<PIPE_V>();
                Mul(z,z,pairs,count);PipeBarrier<PIPE_V>();
                Brcb(pairs,b,1,{1,8});PipeBarrier<PIPE_V>();
                Add(z,z,pairs,count);PipeBarrier<PIPE_V>();
            } else {
                Gather(pairs,g,indices,0,count);PipeBarrier<PIPE_V>();
                Mul(z,z,pairs,count);PipeBarrier<PIPE_V>();
                Gather(pairs,b,indices,0,count);PipeBarrier<PIPE_V>();
                Add(z,z,pairs,count);PipeBarrier<PIPE_V>();
            }
            Fence<HardEvent::V_MTE3>();
            DataCopyPad(y[base],z,DataCopyExtParams{uint16_t(rows),length*4,0,0,0});
            ShortStoreWait();
        }
        ShortFinish();
    }
}
#endif

#ifndef GROUP_NORM_SHORT_CANDIDATE_H
#define GROUP_NORM_SHORT_CANDIDATE_H





#ifndef GN_SHORT_CANDIDATE_SPLIT_EVENT
#define GN_SHORT_CANDIDATE_SPLIT_EVENT 1
#endif
#ifndef GN_SHORT_CANDIDATE_EARLY_MOD
#define GN_SHORT_CANDIDATE_EARLY_MOD 1
#endif

__aicore__ inline uint32_t ShortCandidateChannel(uint32_t row,const GroupNormTilingData& t) {
#if GN_SHORT_CANDIDATE_EARLY_MOD

    uint32_t group=row<t.groups?row:row%t.groups;
    return group*t.channelsPerGroup;
#else
    return (row%t.groups)*t.channelsPerGroup;
#endif
}
__aicore__ inline void ShortCandidateInputReady() {
#if GN_SHORT_CANDIDATE_SPLIT_EVENT
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
#endif
}
__aicore__ inline void ShortCandidateAffineReady(bool changed) {
#if GN_SHORT_CANDIDATE_SPLIT_EVENT
    if(changed)SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
#endif
}
__aicore__ inline void ShortCandidateInputWait() {
#if GN_SHORT_CANDIDATE_SPLIT_EVENT
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
#else
    Fence<HardEvent::MTE2_V>();
#endif
}
__aicore__ inline void ShortCandidateAffineWait(bool changed) {
#if GN_SHORT_CANDIDATE_SPLIT_EVENT
    if(changed)WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
#endif
}

template<class T> __aicore__ inline void RunTinyPairsCandidate(GlobalTensor<T> x,GlobalTensor<T> y,
    GlobalTensor<float> gamma,GlobalTensor<float> beta,const GroupNormTilingData& t) {
    constexpr bool fp32=IsSameType<T,float>::value;
    LocalTensor<uint8_t> mem(TPosition::VECCALC,0,1024);
    auto z=mem.ReinterpretCast<float>(),pairs=mem[256].template ReinterpretCast<float>();
    auto squares=mem[512].template ReinterpretCast<float>(),meta=mem[768].template ReinterpretCast<float>();
    auto indices=mem[832].template ReinterpretCast<uint32_t>();
    auto g=mem[896].template ReinterpretCast<float>(),b=mem[928].template ReinterpretCast<float>();
    auto raw=mem[fp32?0:960].template ReinterpretCast<T>();
    uint32_t n=uint32_t(t.groupSize),last=uint32_t(-1);
    uint64_t rowBits=(uint64_t(1)<<n)-1;

    uint64_t valid[2]={(rowBits*0x0101010101010101ULL)>>((8-n)*8),0};
    uint64_t channelBits=(uint64_t(1)<<t.spatial)-1;
    bool needsIndices=t.spatial>1 && t.channelsPerGroup>1;
    bool makeIndices=needsIndices;
    for(uint32_t row=GetBlockIdx();row<t.totalGroups;row+=t.blocks) {
        uint64_t base=uint64_t(row)*n;
        Load(raw,x[base],n);
        ShortCandidateInputReady();
        uint32_t c0=ShortCandidateChannel(row,t);
        bool changed=c0!=last;
        if(changed) {LoadShortAffineDmaCandidate<32>(g,b,gamma[c0],beta[c0],t.channelsPerGroup);last=c0;}
        ShortCandidateAffineReady(changed);

        if(makeIndices) {
            for(uint32_t c=0;c<t.channelsPerGroup;++c) {
                uint64_t active[2]={channelBits<<(c*uint32_t(t.spatial)),0};
                Duplicate(indices,c*4,active,1,1,8);
            }
            PipeBarrier<PIPE_V>();makeIndices=false;
        }
        ShortCandidateInputWait();
        if constexpr(!fp32) {Cast(z,raw,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();}
        Brcb(pairs,z,1,{1,8});PipeBarrier<PIPE_V>();
        Sub(pairs,pairs,z,64,1,{1,1,0,8,8,0});PipeBarrier<PIPE_V>();
        BlockReduceSum(z,pairs,1,valid,1,1,8);PipeBarrier<PIPE_V>();
        Muls(z,z,t.invGroupSize,n);PipeBarrier<PIPE_V>();
        Mul(squares,z,z,n);PipeBarrier<PIPE_V>();
        WholeReduceSum(meta,squares,n,1,1,1,8);PipeBarrier<PIPE_V>();
        SmallStandardDeviation(meta,t.invGroupSize,t.epsilon);
        Brcb(pairs,meta,1,{1,8});PipeBarrier<PIPE_V>();
        Div(z,z,pairs,n,1,{1,1,0,8,8,0});PipeBarrier<PIPE_V>();
        ShortCandidateAffineWait(changed);
        if(t.spatial==1) {
            Mul(z,z,g,n);PipeBarrier<PIPE_V>();
            Add(z,z,b,n);PipeBarrier<PIPE_V>();
        } else if(t.channelsPerGroup==1) {
            Brcb(pairs,g,1,{1,8});PipeBarrier<PIPE_V>();
            Mul(z,z,pairs,n);PipeBarrier<PIPE_V>();
            Brcb(pairs,b,1,{1,8});PipeBarrier<PIPE_V>();
            Add(z,z,pairs,n);PipeBarrier<PIPE_V>();
        } else {
            Gather(pairs,g,indices,0,n);PipeBarrier<PIPE_V>();
            Mul(z,z,pairs,n);PipeBarrier<PIPE_V>();
            Gather(pairs,b,indices,0,n);PipeBarrier<PIPE_V>();
            Add(z,z,pairs,n);PipeBarrier<PIPE_V>();
        }
        if constexpr(!fp32)Cast(raw,z,RoundMode::CAST_RINT,n);
        Fence<HardEvent::V_MTE3>();Store(y[base],raw,n);
        ShortStoreWait();
    }
    ShortFinish();
}

template<class T> __aicore__ inline void RunSmallVectorCandidate(GlobalTensor<T> x,GlobalTensor<T> y,
    GlobalTensor<float> gamma,GlobalTensor<float> beta,const GroupNormTilingData& t) {
    constexpr bool fp32=IsSameType<T,float>::value;
    uint32_t align=fp32?8:16,pitch=(uint32_t(t.spatial)+align-1)/align*align;
    uint32_t count=pitch*t.channelsPerGroup;
    LocalTensor<uint8_t> mem(TPosition::VECCALC,0,1024);
    auto z=mem.ReinterpretCast<float>(),work=mem[256].template ReinterpretCast<float>();
    auto g=mem[512].template ReinterpretCast<float>(),b=g[8],meta=b[8];
    auto raw=mem[fp32?0:832].template ReinterpretCast<T>();
    uint32_t gap=(pitch*sizeof(T)-(t.spatial*sizeof(T)+31)/32*32)/32;
    uint8_t right=(32/sizeof(T)-t.spatial%(32/sizeof(T)))%(32/sizeof(T));
    uint32_t last=uint32_t(-1);
    uint64_t laneBits=t.spatial==64?uint64_t(-1):((uint64_t(1)<<t.spatial)-1);
    uint64_t valid[2]={0,0};
    for(uint32_t channel=0;channel<t.channelsPerGroup;++channel)valid[0]|=laneBits<<(channel*pitch);
    for(uint32_t row=GetBlockIdx();row<t.totalGroups;row+=t.blocks) {
        uint64_t base=uint64_t(row)*t.groupSize;
        DataCopyPad(raw,x[base],DataCopyExtParams{uint16_t(t.channelsPerGroup),uint32_t(t.spatial*sizeof(T)),0,gap,0},
                    DataCopyPadExtParams<T>{true,0,right,T(0)});
        ShortCandidateInputReady();
        uint32_t c0=ShortCandidateChannel(row,t);
        bool changed=c0!=last;
        if(changed) {LoadShortAffineDmaCandidate<32>(g,b,gamma[c0],beta[c0],t.channelsPerGroup);last=c0;}
        ShortCandidateAffineReady(changed);
        ShortCandidateInputWait();
        if constexpr(!fp32) {Cast(z,raw,RoundMode::CAST_NONE,count);PipeBarrier<PIPE_V>();}
        Brcb(work,z,1,{1,8});PipeBarrier<PIPE_V>();
        Sub(z,z,work,count,1,{1,1,0,8,8,0});PipeBarrier<PIPE_V>();
        WholeReduceSum(meta,z,valid,1,1,1,8);PipeBarrier<PIPE_V>();
        Muls(meta,meta,t.invGroupSize,1);PipeBarrier<PIPE_V>();
        Brcb(work,meta,1,{1,8});PipeBarrier<PIPE_V>();
        Sub(z,z,work,count,1,{1,1,0,8,8,0});PipeBarrier<PIPE_V>();
        Mul(work,z,z,count);PipeBarrier<PIPE_V>();
        WholeReduceSum(meta,work,valid,1,1,1,8);PipeBarrier<PIPE_V>();
        SmallStandardDeviation(meta,t.invGroupSize,t.epsilon);
        Brcb(work,meta,1,{1,8});PipeBarrier<PIPE_V>();
        Div(z,z,work,count,1,{1,1,0,8,8,0});PipeBarrier<PIPE_V>();
        ShortCandidateAffineWait(changed);
        Brcb(work,g,(t.channelsPerGroup+7)/8,{1,8});PipeBarrier<PIPE_V>();
        Mul(z,z,work,uint32_t(t.spatial),t.channelsPerGroup,{1,1,0,uint8_t(pitch/8),uint8_t(pitch/8),1});PipeBarrier<PIPE_V>();
        Brcb(work,b,(t.channelsPerGroup+7)/8,{1,8});PipeBarrier<PIPE_V>();
        Add(z,z,work,uint32_t(t.spatial),t.channelsPerGroup,{1,1,0,uint8_t(pitch/8),uint8_t(pitch/8),1});PipeBarrier<PIPE_V>();
        if constexpr(!fp32)Cast(raw,z,RoundMode::CAST_RINT,count);
        Fence<HardEvent::V_MTE3>();
        DataCopyPad(y[base],raw,DataCopyExtParams{uint16_t(t.channelsPerGroup),uint32_t(t.spatial*sizeof(T)),gap,0,0});
        ShortStoreWait();
    }
    ShortFinish();
}

template<class T> __aicore__ inline void RunFlatVectorCandidate(GlobalTensor<T> x,GlobalTensor<T> y,
    GlobalTensor<float> gamma,GlobalTensor<float> beta,const GroupNormTilingData& t) {
    constexpr bool fp32=IsSameType<T,float>::value;
    LocalTensor<uint8_t> mem(TPosition::VECCALC,0,2048);
    auto z=mem.ReinterpretCast<float>(),work=mem[256].template ReinterpretCast<float>();
    auto meta=mem[512].template ReinterpretCast<float>();
    auto g=mem[768].template ReinterpretCast<float>(),b=mem[1280].template ReinterpretCast<float>();
    auto raw=mem[fp32?0:1792].template ReinterpretCast<T>();
    uint32_t count=t.groupSize,last=uint32_t(-1);
    for(uint32_t row=GetBlockIdx();row<t.totalGroups;row+=t.blocks) {
        uint64_t base=uint64_t(row)*count;
        Load(raw,x[base],count);
        ShortCandidateInputReady();
        uint32_t c0=ShortCandidateChannel(row,t);
        bool changed=c0!=last;
        if(changed) {LoadShortAffineDmaCandidate<512>(g,b,gamma[c0],beta[c0],count);last=c0;}
        ShortCandidateAffineReady(changed);
        ShortCandidateInputWait();
        if constexpr(!fp32) {Cast(z,raw,RoundMode::CAST_NONE,count);PipeBarrier<PIPE_V>();}
        Brcb(work,z,1,{1,8});PipeBarrier<PIPE_V>();
        Sub(z,z,work,count,1,{1,1,0,8,8,0});PipeBarrier<PIPE_V>();
        WholeReduceSum(meta,z,count,1,1,1,8);PipeBarrier<PIPE_V>();
        Muls(meta,meta,t.invGroupSize,1);PipeBarrier<PIPE_V>();
        Brcb(work,meta,1,{1,8});PipeBarrier<PIPE_V>();
        Sub(z,z,work,count,1,{1,1,0,8,8,0});PipeBarrier<PIPE_V>();
        Mul(work,z,z,count);PipeBarrier<PIPE_V>();
        WholeReduceSum(meta,work,count,1,1,1,8);PipeBarrier<PIPE_V>();
        SmallStandardDeviation(meta,t.invGroupSize,t.epsilon);
        Brcb(work,meta,1,{1,8});PipeBarrier<PIPE_V>();
        Div(z,z,work,count,1,{1,1,0,8,8,0});PipeBarrier<PIPE_V>();
        ShortCandidateAffineWait(changed);
        Mul(z,z,g,count);PipeBarrier<PIPE_V>();Add(z,z,b,count);PipeBarrier<PIPE_V>();
        if constexpr(!fp32)Cast(raw,z,RoundMode::CAST_RINT,count);
        Fence<HardEvent::V_MTE3>();Store(y[base],raw,count);
        ShortStoreWait();
    }
    ShortFinish();
}

#endif

#ifndef GROUP_NORM_NEXT_SHORT_SINGLEWAVE_H
#define GROUP_NORM_NEXT_SHORT_SINGLEWAVE_H




template<class T> __aicore__ inline void RunTinyFlatNextShortSingleWave(GlobalTensor<T> input,GlobalTensor<T> output,
    GlobalTensor<float> gamma,GlobalTensor<float> beta,const GroupNormTilingData& t) {
    constexpr bool fp32=IsSameType<T,float>::value;
    LocalTensor<uint8_t> mem(TPosition::VECCALC,0,128);
    auto value=mem.ReinterpretCast<float>();auto raw=mem[32].template ReinterpretCast<T>();
    auto gain=mem[64].template ReinterpretCast<float>(),bias=mem[96].template ReinterpretCast<float>();
    uint32_t n=uint32_t(t.groupSize);
    {
        const uint32_t row=GetBlockIdx();
        uint64_t base=uint64_t(row)*n;uint32_t c0=(row%t.groups)*n;
        if constexpr(fp32)Load(value,input[base],n);else Load(raw,input[base],n);
        {Load(gain,gamma[c0],n);Load(bias,beta[c0],n);}
        Fence<HardEvent::MTE2_S>();
        if constexpr(!fp32) {Fence<HardEvent::MTE2_V>();Cast(value,raw,RoundMode::CAST_NONE,n);Fence<HardEvent::V_S>();}
        float shift=value.GetValue(0),centered[5]={},mean=0.0f,sq=0.0f;
        #pragma unroll
        for(uint32_t i=0;i<5;++i)if(i<n)centered[i]=value.GetValue(i)-shift;
        #pragma unroll
        for(uint32_t i=0;i<5;++i)mean+=centered[i];
        mean*=t.invGroupSize;
        #pragma unroll
        for(uint32_t i=0;i<5;++i)if(i<n) {float v=centered[i]-mean;sq+=v*v;}
        float inv=1.0f/::sqrt(sq*t.invGroupSize+t.epsilon);
        #pragma unroll
        for(uint32_t i=0;i<5;++i)if(i<n)value.SetValue(i,((centered[i]-mean)*inv)*gain.GetValue(i)+bias.GetValue(i));
        if constexpr(fp32) {Fence<HardEvent::S_MTE3>();Store(output[base],value,n);Fence<HardEvent::MTE3_S>();}
        else {Fence<HardEvent::S_V>();Cast(raw,value,RoundMode::CAST_RINT,n);Fence<HardEvent::V_MTE3>();Store(output[base],raw,n);Fence<HardEvent::MTE3_V>();}
        Fence<HardEvent::MTE3_MTE2>();
    }
    PipeBarrier<PIPE_ALL>();
}

template<class T> __aicore__ inline void RunTinyNextShortSingleWave(GlobalTensor<T> input,GlobalTensor<T> output,
    GlobalTensor<float> gamma,GlobalTensor<float> beta,const GroupNormTilingData& t) {
    if(t.spatial==1 && t.groupSize<=5) {RunTinyFlatNextShortSingleWave(input,output,gamma,beta,t);return;}
    constexpr bool fp32=IsSameType<T,float>::value;
    LocalTensor<uint8_t> mem(TPosition::VECCALC,0,128);
    auto value=mem.ReinterpretCast<float>();auto raw=mem[32].template ReinterpretCast<T>();
    auto gain=mem[64].template ReinterpretCast<float>(),bias=mem[96].template ReinterpretCast<float>();
    uint32_t n=uint32_t(t.groupSize);
    {
        const uint32_t row=GetBlockIdx();
        uint64_t base=uint64_t(row)*n;uint32_t c0=(row%t.groups)*t.channelsPerGroup;
        if constexpr(fp32)Load(value,input[base],n);else Load(raw,input[base],n);
        {Load(gain,gamma[c0],t.channelsPerGroup);Load(bias,beta[c0],t.channelsPerGroup);}
        Fence<HardEvent::MTE2_S>();
        if constexpr(!fp32) {Fence<HardEvent::MTE2_V>();Cast(value,raw,RoundMode::CAST_NONE,n);Fence<HardEvent::V_S>();}
        float shift=value.GetValue(0),mean=0.0f,sq=0.0f;
        for(uint32_t i=0;i<n;++i)mean+=value.GetValue(i)-shift;
        mean*=t.invGroupSize;
        for(uint32_t i=0;i<n;++i) {float v=(value.GetValue(i)-shift)-mean;sq+=v*v;}
        float inv=1.0f/::sqrt(sq*t.invGroupSize+t.epsilon);
        uint32_t i=0;
        for(uint32_t c=0;c<t.channelsPerGroup;++c) {
            float gv=gain.GetValue(c),bv=bias.GetValue(c);
            for(uint32_t j=0;j<t.spatial;++j,++i) {
                float v=((value.GetValue(i)-shift)-mean)*inv;
                value.SetValue(i,v*gv+bv);
            }
        }
        if constexpr(fp32) {Fence<HardEvent::S_MTE3>();Store(output[base],value,n);Fence<HardEvent::MTE3_S>();}
        else {Fence<HardEvent::S_V>();Cast(raw,value,RoundMode::CAST_RINT,n);Fence<HardEvent::V_MTE3>();Store(output[base],raw,n);Fence<HardEvent::MTE3_V>();}
        Fence<HardEvent::MTE3_MTE2>();
    }
    PipeBarrier<PIPE_ALL>();
}

template<class T> __aicore__ inline void RunTinyPairsNextShortSingleWave(GlobalTensor<T> x,GlobalTensor<T> y,
    GlobalTensor<float> gamma,GlobalTensor<float> beta,const GroupNormTilingData& t) {
    constexpr bool fp32=IsSameType<T,float>::value;
    LocalTensor<uint8_t> mem(TPosition::VECCALC,0,1024);
    auto z=mem.ReinterpretCast<float>(),pairs=mem[256].template ReinterpretCast<float>();
    auto squares=mem[512].template ReinterpretCast<float>(),meta=mem[768].template ReinterpretCast<float>();
    auto indices=mem[832].template ReinterpretCast<uint32_t>();
    auto g=mem[896].template ReinterpretCast<float>(),b=mem[928].template ReinterpretCast<float>();
    auto raw=mem[fp32?0:960].template ReinterpretCast<T>();
    uint32_t n=uint32_t(t.groupSize);
    uint64_t rowBits=(uint64_t(1)<<n)-1;

    uint64_t valid[2]={(rowBits*0x0101010101010101ULL)>>((8-n)*8),0};
    uint64_t channelBits=(uint64_t(1)<<t.spatial)-1;
    bool needsIndices=t.spatial>1 && t.channelsPerGroup>1;
    bool makeIndices=needsIndices;
    {
        const uint32_t row=GetBlockIdx();
        uint64_t base=uint64_t(row)*n;
        Load(raw,x[base],n);
        ShortCandidateInputReady();
        uint32_t c0=ShortCandidateChannel(row,t);
        constexpr bool changed=true;
        {LoadShortAffineDmaCandidate<32>(g,b,gamma[c0],beta[c0],t.channelsPerGroup);}
        ShortCandidateAffineReady(changed);

        if(makeIndices) {
            for(uint32_t c=0;c<t.channelsPerGroup;++c) {
                uint64_t active[2]={channelBits<<(c*uint32_t(t.spatial)),0};
                Duplicate(indices,c*4,active,1,1,8);
            }
            PipeBarrier<PIPE_V>();makeIndices=false;
        }
        ShortCandidateInputWait();
        if constexpr(!fp32) {Cast(z,raw,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();}
        Brcb(pairs,z,1,{1,8});PipeBarrier<PIPE_V>();
        Sub(pairs,pairs,z,64,1,{1,1,0,8,8,0});PipeBarrier<PIPE_V>();
        BlockReduceSum(z,pairs,1,valid,1,1,8);PipeBarrier<PIPE_V>();
        Muls(z,z,t.invGroupSize,n);PipeBarrier<PIPE_V>();
        Mul(squares,z,z,n);PipeBarrier<PIPE_V>();
        WholeReduceSum(meta,squares,n,1,1,1,8);PipeBarrier<PIPE_V>();
        SmallStandardDeviation(meta,t.invGroupSize,t.epsilon);
        Brcb(pairs,meta,1,{1,8});PipeBarrier<PIPE_V>();
        Div(z,z,pairs,n,1,{1,1,0,8,8,0});PipeBarrier<PIPE_V>();
        ShortCandidateAffineWait(changed);
        if(t.spatial==1) {
            Mul(z,z,g,n);PipeBarrier<PIPE_V>();
            Add(z,z,b,n);PipeBarrier<PIPE_V>();
        } else if(t.channelsPerGroup==1) {
            Brcb(pairs,g,1,{1,8});PipeBarrier<PIPE_V>();
            Mul(z,z,pairs,n);PipeBarrier<PIPE_V>();
            Brcb(pairs,b,1,{1,8});PipeBarrier<PIPE_V>();
            Add(z,z,pairs,n);PipeBarrier<PIPE_V>();
        } else {
            Gather(pairs,g,indices,0,n);PipeBarrier<PIPE_V>();
            Mul(z,z,pairs,n);PipeBarrier<PIPE_V>();
            Gather(pairs,b,indices,0,n);PipeBarrier<PIPE_V>();
            Add(z,z,pairs,n);PipeBarrier<PIPE_V>();
        }
        if constexpr(!fp32)Cast(raw,z,RoundMode::CAST_RINT,n);
        Fence<HardEvent::V_MTE3>();Store(y[base],raw,n);
        ShortStoreWait();
    }
    ShortFinish();
}

template<class T> __aicore__ inline void RunSmallVectorNextShortSingleWave(GlobalTensor<T> x,GlobalTensor<T> y,
    GlobalTensor<float> gamma,GlobalTensor<float> beta,const GroupNormTilingData& t) {
    constexpr bool fp32=IsSameType<T,float>::value;
    uint32_t align=fp32?8:16,pitch=(uint32_t(t.spatial)+align-1)/align*align;
    uint32_t count=pitch*t.channelsPerGroup;
    LocalTensor<uint8_t> mem(TPosition::VECCALC,0,1024);
    auto z=mem.ReinterpretCast<float>(),work=mem[256].template ReinterpretCast<float>();
    auto g=mem[512].template ReinterpretCast<float>(),b=g[8],meta=b[8];
    auto raw=mem[fp32?0:832].template ReinterpretCast<T>();
    uint32_t gap=(pitch*sizeof(T)-(t.spatial*sizeof(T)+31)/32*32)/32;
    uint8_t right=(32/sizeof(T)-t.spatial%(32/sizeof(T)))%(32/sizeof(T));
    uint64_t laneBits=t.spatial==64?uint64_t(-1):((uint64_t(1)<<t.spatial)-1);
    uint64_t valid[2]={0,0};
    for(uint32_t channel=0;channel<t.channelsPerGroup;++channel)valid[0]|=laneBits<<(channel*pitch);
    {
        const uint32_t row=GetBlockIdx();
        uint64_t base=uint64_t(row)*t.groupSize;
        DataCopyPad(raw,x[base],DataCopyExtParams{uint16_t(t.channelsPerGroup),uint32_t(t.spatial*sizeof(T)),0,gap,0},
                    DataCopyPadExtParams<T>{true,0,right,T(0)});
        ShortCandidateInputReady();
        uint32_t c0=ShortCandidateChannel(row,t);
        constexpr bool changed=true;
        {LoadShortAffineDmaCandidate<32>(g,b,gamma[c0],beta[c0],t.channelsPerGroup);}
        ShortCandidateAffineReady(changed);
        ShortCandidateInputWait();
        if constexpr(!fp32) {Cast(z,raw,RoundMode::CAST_NONE,count);PipeBarrier<PIPE_V>();}
        Brcb(work,z,1,{1,8});PipeBarrier<PIPE_V>();
        Sub(z,z,work,count,1,{1,1,0,8,8,0});PipeBarrier<PIPE_V>();
        WholeReduceSum(meta,z,valid,1,1,1,8);PipeBarrier<PIPE_V>();
        Muls(meta,meta,t.invGroupSize,1);PipeBarrier<PIPE_V>();
        Brcb(work,meta,1,{1,8});PipeBarrier<PIPE_V>();
        Sub(z,z,work,count,1,{1,1,0,8,8,0});PipeBarrier<PIPE_V>();
        Mul(work,z,z,count);PipeBarrier<PIPE_V>();
        WholeReduceSum(meta,work,valid,1,1,1,8);PipeBarrier<PIPE_V>();
        SmallStandardDeviation(meta,t.invGroupSize,t.epsilon);
        Brcb(work,meta,1,{1,8});PipeBarrier<PIPE_V>();
        Div(z,z,work,count,1,{1,1,0,8,8,0});PipeBarrier<PIPE_V>();
        ShortCandidateAffineWait(changed);
        Brcb(work,g,(t.channelsPerGroup+7)/8,{1,8});PipeBarrier<PIPE_V>();
        Mul(z,z,work,uint32_t(t.spatial),t.channelsPerGroup,{1,1,0,uint8_t(pitch/8),uint8_t(pitch/8),1});PipeBarrier<PIPE_V>();
        Brcb(work,b,(t.channelsPerGroup+7)/8,{1,8});PipeBarrier<PIPE_V>();
        Add(z,z,work,uint32_t(t.spatial),t.channelsPerGroup,{1,1,0,uint8_t(pitch/8),uint8_t(pitch/8),1});PipeBarrier<PIPE_V>();
        if constexpr(!fp32)Cast(raw,z,RoundMode::CAST_RINT,count);
        Fence<HardEvent::V_MTE3>();
        DataCopyPad(y[base],raw,DataCopyExtParams{uint16_t(t.channelsPerGroup),uint32_t(t.spatial*sizeof(T)),gap,0,0});
        ShortStoreWait();
    }
    ShortFinish();
}

template<class T> __aicore__ inline void RunFlatVectorNextShortSingleWave(GlobalTensor<T> x,GlobalTensor<T> y,
    GlobalTensor<float> gamma,GlobalTensor<float> beta,const GroupNormTilingData& t) {
    constexpr bool fp32=IsSameType<T,float>::value;
    LocalTensor<uint8_t> mem(TPosition::VECCALC,0,2048);
    auto z=mem.ReinterpretCast<float>(),work=mem[256].template ReinterpretCast<float>();
    auto meta=mem[512].template ReinterpretCast<float>();
    auto g=mem[768].template ReinterpretCast<float>(),b=mem[1280].template ReinterpretCast<float>();
    auto raw=mem[fp32?0:1792].template ReinterpretCast<T>();
    uint32_t count=t.groupSize;
    {
        const uint32_t row=GetBlockIdx();
        uint64_t base=uint64_t(row)*count;
        Load(raw,x[base],count);
        ShortCandidateInputReady();
        uint32_t c0=ShortCandidateChannel(row,t);
        constexpr bool changed=true;
        {LoadShortAffineDmaCandidate<512>(g,b,gamma[c0],beta[c0],count);}
        ShortCandidateAffineReady(changed);
        ShortCandidateInputWait();
        if constexpr(!fp32) {Cast(z,raw,RoundMode::CAST_NONE,count);PipeBarrier<PIPE_V>();}
        Brcb(work,z,1,{1,8});PipeBarrier<PIPE_V>();
        Sub(z,z,work,count,1,{1,1,0,8,8,0});PipeBarrier<PIPE_V>();
        WholeReduceSum(meta,z,count,1,1,1,8);PipeBarrier<PIPE_V>();
        Muls(meta,meta,t.invGroupSize,1);PipeBarrier<PIPE_V>();
        Brcb(work,meta,1,{1,8});PipeBarrier<PIPE_V>();
        Sub(z,z,work,count,1,{1,1,0,8,8,0});PipeBarrier<PIPE_V>();
        Mul(work,z,z,count);PipeBarrier<PIPE_V>();
        WholeReduceSum(meta,work,count,1,1,1,8);PipeBarrier<PIPE_V>();
        SmallStandardDeviation(meta,t.invGroupSize,t.epsilon);
        Brcb(work,meta,1,{1,8});PipeBarrier<PIPE_V>();
        Div(z,z,work,count,1,{1,1,0,8,8,0});PipeBarrier<PIPE_V>();
        ShortCandidateAffineWait(changed);
        Mul(z,z,g,count);PipeBarrier<PIPE_V>();Add(z,z,b,count);PipeBarrier<PIPE_V>();
        if constexpr(!fp32)Cast(raw,z,RoundMode::CAST_RINT,count);
        Fence<HardEvent::V_MTE3>();Store(y[base],raw,count);
        ShortStoreWait();
    }
    ShortFinish();
}

template<class T,uint32_t Mode> __aicore__ inline void RunShortSingleWave(GlobalTensor<T> x,GlobalTensor<T> y,
    GlobalTensor<float> g,GlobalTensor<float> b,const GroupNormTilingData& t) {
    static_assert(Mode==11 || Mode==15 || Mode==16 || Mode==17);
    if constexpr(Mode==15)RunFlatVectorNextShortSingleWave<T>(x,y,g,b,t);
    else if constexpr(Mode==16)RunSmallVectorNextShortSingleWave<T>(x,y,g,b,t);
    else if constexpr(Mode==17)RunTinyPairsNextShortSingleWave<T>(x,y,g,b,t);
    else {
        if constexpr(!IsSameType<T,float>::value) {
            if(t.spatial>1 && t.groupSize>=4) {RunTinyPairsNextShortSingleWave<T>(x,y,g,b,t);return;}
        }
        RunTinyNextShortSingleWave<T>(x,y,g,b,t);
    }
}

#endif

#ifndef GROUP_NORM_REGISTER_H
#define GROUP_NORM_REGISTER_H
template<uint32_t Spatial,uint32_t Rows=1,bool Direct=false,bool DefaultEpsilon=false,bool Compact=false> __aicore__ inline void RunRegisterEight(GlobalTensor<float> x,GlobalTensor<float> y,
    GlobalTensor<float> gamma,GlobalTensor<float> beta,const GroupNormTilingData& t,GM_ADDR packed=nullptr) {
    constexpr uint32_t n=8*Rows;uint32_t row=Compact?0:GetBlockIdx()*Rows,c0=0;

    LocalTensor<float> z(TPosition::VECCALC,0,64),work(TPosition::VECCALC,256,192);
    LocalTensor<float> g(TPosition::VECCALC,1024,64),b(TPosition::VECCALC,1280,64);
    LocalTensor<float> gg(TPosition::VECCALC,1536,64),bb(TPosition::VECCALC,1792,64),meta(TPosition::VECCALC,2048,64);
    DataCopy(z,x[uint64_t(row)*8],n);if constexpr(!Compact)SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if(row) {
        uint32_t groups;
        if constexpr(Direct)groups=reinterpret_cast<volatile __gm__ SmallGroupNormTilingData*>(packed)->groups;
        else groups=t.groups;
        c0=(row<groups?row:row%groups)*(8/Spatial);
    }
    if constexpr(Compact) {
        constexpr uint32_t bytes=n/Spatial*4;
        uint64_t gap=reinterpret_cast<uint64_t>(beta.GetPhyAddr())-reinterpret_cast<uint64_t>(gamma.GetPhyAddr())-bytes;
        if(gap<=0xffffffffULL)DataCopyPad(g,gamma,DataCopyExtParams{2,bytes,uint32_t(gap),(256-((bytes+31)/32*32))/32,0},DataCopyPadExtParams<float>{false,0,0,0.0f});
        else {Load(g,gamma,n/Spatial);Load(b,beta,n/Spatial);}
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }
    else {LoadShortAffineDmaCandidate<256>(g,b,gamma[c0],beta[c0],n/Spatial);SetFlag<HardEvent::MTE2_V>(EVENT_ID1);}
    float epsilon;
    if constexpr(DefaultEpsilon)epsilon=1e-5f;
    else if constexpr(Direct)epsilon=reinterpret_cast<volatile __gm__ SmallGroupNormTilingData*>(packed)->epsilon;
    else epsilon=t.epsilon;
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Brcb(work,z,Rows,{1,8});PipeBarrier<PIPE_V>();
    set_vector_mask(0,~uint64_t(0));
    Sub<float,false>(work,work,z,MASK_PLACEHOLDER,Rows,{1,1,0,8,8,1});PipeBarrier<PIPE_V>();
    BlockReduceSum<float,false>(z,work,Rows,MASK_PLACEHOLDER,1,1,8);PipeBarrier<PIPE_V>();
    set_vector_mask(0,(uint64_t(1)<<n)-1);
    Muls<float,false>(z,z,0.125f,MASK_PLACEHOLDER,1,{1,1,8,8});PipeBarrier<PIPE_V>();
    Mul<float,false>(work,z,z,MASK_PLACEHOLDER,1,{1,1,1,8,8,8});PipeBarrier<PIPE_V>();
    BlockReduceSum<float,false>(meta,work,1,MASK_PLACEHOLDER,1,1,8);PipeBarrier<PIPE_V>();
    set_vector_mask(0,(uint64_t(1)<<Rows)-1);
    Muls<float,false>(meta,meta,0.125f,MASK_PLACEHOLDER,1,{1,1,8,8});PipeBarrier<PIPE_V>();
    Adds<float,false>(meta,meta,epsilon,MASK_PLACEHOLDER,1,{1,1,8,8});PipeBarrier<PIPE_V>();
    Sqrt<float,false>(meta,meta,MASK_PLACEHOLDER,1,{1,1,8,8});PipeBarrier<PIPE_V>();
    if constexpr(!Compact)WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    if constexpr(Spatial==1) {gg=g;bb=b;}
    else if constexpr(Spatial==8) {Brcb(gg,g,1,{1,8});Brcb(bb,b,1,{1,8});}
    else {
        Brcb(work,g,1,{1,8});Brcb(work[64],b,1,{1,8});PipeBarrier<PIPE_V>();
        set_vector_mask(0,0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(gg.GetPhyAddr()),reinterpret_cast<__ubuf__ uint32_t*>(work.GetPhyAddr()),reinterpret_cast<__ubuf__ uint32_t*>(work[128].GetPhyAddr()),1,1,uint8_t(Spatial==4?1:3),8,0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(bb.GetPhyAddr()),reinterpret_cast<__ubuf__ uint32_t*>(work[64].GetPhyAddr()),reinterpret_cast<__ubuf__ uint32_t*>(work[128].GetPhyAddr()),1,1,uint8_t(Spatial==4?1:3),8,0);
        PipeBarrier<PIPE_V>();
    }
    Brcb(work,meta,1,{1,8});PipeBarrier<PIPE_V>();
    set_vector_mask(0,(uint64_t(1)<<n)-1);
    Div<float,false>(gg,gg,work,MASK_PLACEHOLDER,1,{1,1,1,8,8,8});PipeBarrier<PIPE_V>();
    FusedMulAdd<float,false>(z,gg,bb,MASK_PLACEHOLDER,1,{1,1,1,8,8,8});Fence<HardEvent::V_MTE3>();DataCopy(y[uint64_t(row)*8],z,n);PipeBarrier<PIPE_ALL>();
}__aicore__ inline void RunRegisterGroup(GlobalTensor<float> x,GlobalTensor<float> y,
    GlobalTensor<float> gamma,GlobalTensor<float> beta,const GroupNormTilingData& t,GM_ADDR packed=nullptr) {
    if(t.groupSize!=8) {RunShortSingleWave<float,17>(x,y,gamma,beta,t);return;}
    if(t.spatial==4)RunRegisterEight<4>(x,y,gamma,beta,t);
    else if(t.spatial==2)RunRegisterEight<2>(x,y,gamma,beta,t);
    else if(t.spatial==1)RunRegisterEight<1>(x,y,gamma,beta,t);
    else RunRegisterEight<8>(x,y,gamma,beta,t);
}
#endif

#ifndef GROUP_NORM_VECTOR_RESIDENT_H
#define GROUP_NORM_VECTOR_RESIDENT_H
__aicore__ inline void ResidentVectorMoments(LocalTensor<float> dst,LocalTensor<float> src,LocalTensor<float> squares,uint32_t count) {
    LocalTensor<float> scratch(TPosition::VECCALC,40960,2048);
    Mul(squares,src,src,count);PipeBarrier<PIPE_V>();
    set_mask_count();set_vector_mask(0,count*2);
    BlockReduceSum<float,false>(scratch,src,1,MASK_PLACEHOLDER,1,1,8);PipeBarrier<PIPE_V>();
    set_vector_mask(0,count/4);
    BlockReduceSum<float,false>(scratch,scratch,1,MASK_PLACEHOLDER,1,1,8);PipeBarrier<PIPE_V>();
    set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));
    WholeReduceSum(dst,scratch,count/64,2,8,1,count/512);PipeBarrier<PIPE_V>();
}
template<class T,uint32_t Channels=0> __aicore__ inline void RunVectorResident(GlobalTensor<T> x,GlobalTensor<T> y,
    GlobalTensor<float> gamma,GlobalTensor<float> beta,const GroupNormTilingData& t) {
    uint32_t s=t.spatial,c=Channels?Channels:t.channelsPerGroup,n=t.groupSize,count=(n+15)/16*16;
    uint32_t momentCount=(count+511)/512*512;
    uint32_t row=GetBlockIdx(),c0=(row<t.groups?row:row%t.groups)*c;
    LocalTensor<float> z(TPosition::VECCALC,0,8192),w(TPosition::VECCALC,momentCount*4,4096);
    LocalTensor<T> raw(TPosition::VECCALC,32768,4096);
    LocalTensor<float> meta(TPosition::VECCALC,49152,256);auto gain=meta[64],bias=meta[72];
    constexpr bool scalarAffine=Channels>0 && Channels<=4;
    float gains[Channels?Channels:8],biases[Channels?Channels:8];
    auto gp=reinterpret_cast<volatile __gm__ const float*>(gamma.GetPhyAddr())+c0;
    auto bp=reinterpret_cast<volatile __gm__ const float*>(beta.GetPhyAddr())+c0;
    DataCopyPad(raw,x[uint64_t(row)*n],DataCopyExtParams{1,uint32_t(n*sizeof(T)),0,0,0},DataCopyPadExtParams<T>{true,0,uint8_t(count-n),T(0)});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if constexpr(scalarAffine)DataCacheCleanAndInvalid<float,CacheLine::ENTIRE_DATA_CACHE,DcciDst::CACHELINE_OUT>(gamma);
    if constexpr(!scalarAffine) {LoadShortAffineDmaCandidate<32>(gain,bias,gamma[c0],beta[c0],c);SetFlag<HardEvent::MTE2_S>(EVENT_ID1);}
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast(z,raw,RoundMode::CAST_NONE,count);
    if(momentCount>count)Duplicate(z[count],0.0f,momentCount-count);
    PipeBarrier<PIPE_V>();
    ResidentVectorMoments(meta,z,w,momentCount);
    if constexpr(scalarAffine) {
        #pragma unroll
        for(uint32_t i=0;i<Channels;++i) {gains[i]=gp[i];biases[i]=bp[i];}
    }
    Fence<HardEvent::V_S>();
    float mean=meta.GetValue(0)*t.invGroupSize;
    float second=meta.GetValue(8)*t.invGroupSize,variance=second-mean*mean;
    bool centered=!(variance>second*0.0625f);
    if(centered) {
        Adds(z,z,-mean,count);PipeBarrier<PIPE_V>();Mul(w,z,z,count);PipeBarrier<PIPE_V>();
        if(count!=n) {
            uint64_t mask[2]={(count%64?((uint64_t(1)<<(count%64))-1):~uint64_t(0))&~((uint64_t(1)<<(n%64))-1),0};
            Duplicate(w[n/64*64],0.0f,mask,1,1,8);PipeBarrier<PIPE_V>();
        }
        variance=Sum(w,count)*t.invGroupSize;
    }
    float inv=1.0f/::sqrt(variance+t.epsilon);if constexpr(!scalarAffine)WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
    set_mask_count();
    #pragma unroll
    for(int32_t i=int32_t(c)-1;i>=0;--i) {
        float scale=(scalarAffine?gains[i]:gain.GetValue(i))*inv,add=scalarAffine?biases[i]:bias.GetValue(i);if(!centered)add-=mean*scale;
        uint32_t start=uint32_t(i)*s,aligned=start/8*8;
        set_vector_mask(0,s+start-aligned);
        Muls<float,false>(w[aligned],z[aligned],scale,MASK_PLACEHOLDER,1,{1,1,8,8});PipeBarrier<PIPE_V>();
        Adds<float,false>(w[aligned],w[aligned],add,MASK_PLACEHOLDER,1,{1,1,8,8});PipeBarrier<PIPE_V>();
    }    set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));Cast(raw,w,RoundMode::CAST_RINT,count);Fence<HardEvent::V_MTE3>();
    DataCopyPad(y[uint64_t(row)*n],raw,DataCopyExtParams{1,uint32_t(n*sizeof(T)),0,0,0});PipeBarrier<PIPE_ALL>();
}
#endif

#ifndef GROUP_NORM_DENSE_RESIDENT_H
#define GROUP_NORM_DENSE_RESIDENT_H
__aicore__ inline void RunDenseResident(GlobalTensor<half> x,GlobalTensor<half> y,GlobalTensor<float> gamma,GlobalTensor<float> beta,const GroupNormTilingData& t) {
    uint32_t n=t.groupSize,count=(n+63)/64*64,s=t.spatial,cp=t.channelsPerGroup,p=(cp+7)/8*8;
    LocalTensor<float> z(TPosition::VECCALC,0,count),w(TPosition::VECCALC,count*4,count);
    LocalTensor<float> gain(TPosition::VECCALC,count*8,p),bias(TPosition::VECCALC,count*8+p*4,p);
    auto raw=w.ReinterpretCast<half>();
    for(uint32_t row=GetBlockIdx();row<t.totalGroups;row+=GetBlockNum()) {
        uint64_t base=uint64_t(row)*n;uint32_t c0=(row%t.groups)*cp;
        DataCopyPad(raw,x[base],DataCopyExtParams{1,n*2,0,0,0},DataCopyPadExtParams<half>{true,0,uint8_t((n+15)/16*16-n),half(0)});
        Load(gain,gamma[c0],cp);Load(bias,beta[c0],cp);
        Fence<HardEvent::MTE2_V>();
        Cast(z,raw,RoundMode::CAST_NONE,(n+15)/16*16);
        if(count>(n+15)/16*16)Duplicate(z[(n+15)/16*16],0.0f,count-(n+15)/16*16);
        PipeBarrier<PIPE_V>();
        set_mask_count();set_vector_mask(0,count);
        BlockReduceSum<float,false>(w,z,1,MASK_PLACEHOLDER,1,1,8);PipeBarrier<PIPE_V>();
        set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));
        float mean=Sum(w,count/8)*t.invGroupSize;
        Mul(w,z,z,count);PipeBarrier<PIPE_V>();
        float second=Sum(w,count)*t.invGroupSize,variance=second-mean*mean;
        bool centered=!(variance>second*0.0625f);
        if(centered) {
            Adds(z,z,-mean,n);PipeBarrier<PIPE_V>();
            if(count>n) {uint64_t mask[2]={~uint64_t(0)<<uint32_t(n%64),0};Duplicate(z[n/64*64],0.0f,mask,1,1,8);}
            PipeBarrier<PIPE_V>();Mul(w,z,z,count);PipeBarrier<PIPE_V>();
            variance=Sum(w,count)*t.invGroupSize;
            set_mask_count();set_vector_mask(0,count);
            BlockReduceSum<float,false>(w,z,1,MASK_PLACEHOLDER,1,1,8);PipeBarrier<PIPE_V>();
            set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));
            float residual=Sum(w,count/8)*t.invGroupSize;
            Adds(z,z,-residual,n);PipeBarrier<PIPE_V>();
            variance=variance-residual*residual;if(variance<0.0f)variance=0.0f;
        }
        float inv=1.0f/::sqrt(variance+t.epsilon);
        Fence<HardEvent::MTE2_S>();
        set_mask_count();
        for(int32_t c=int32_t(cp)-1;c>=0;--c) {
            uint32_t start=uint32_t(c)*s,aligned=start/8*8;
            float g=gain.GetValue(c)*inv,b=bias.GetValue(c);if(!centered)b-=mean*g;
            set_vector_mask(0,s+start-aligned);
            Muls<float,false>(w[aligned],z[aligned],g,MASK_PLACEHOLDER,1,{1,1,8,8});PipeBarrier<PIPE_V>();
            Adds<float,false>(w[aligned],w[aligned],b,MASK_PLACEHOLDER,1,{1,1,8,8});PipeBarrier<PIPE_V>();
        }
        set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));
        auto out=z.ReinterpretCast<half>();Cast(out,w,RoundMode::CAST_RINT,(n+15)/16*16);Fence<HardEvent::V_MTE3>();
        DataCopyPad(y[base],out,DataCopyExtParams{1,n*2,0,0,0});Fence<HardEvent::MTE3_MTE2>();Fence<HardEvent::MTE3_V>();
    }
    PipeBarrier<PIPE_ALL>();
}
#endif

#ifndef GROUP_NORM_COOPERATIVE_H
#define GROUP_NORM_COOPERATIVE_H
template<uint32_t Parts=4> __aicore__ inline void RunCooperativeGroup(GM_ADDR xp,GM_ADDR gp,GM_ADDR bp,GM_ADDR yp,GM_ADDR wsp,const GroupNormTilingData& t) {
    GlobalTensor<half> x,y;GlobalTensor<float> gamma,beta,ws;
    x.SetGlobalBuffer((__gm__ half*)xp);y.SetGlobalBuffer((__gm__ half*)yp);
    gamma.SetGlobalBuffer((__gm__ float*)gp);beta.SetGlobalBuffer((__gm__ float*)bp);ws.SetGlobalBuffer((__gm__ float*)wsp);
    uint32_t id=GetBlockIdx(),part=id%Parts,row=id/Parts;
    uint32_t c=t.channelsPerGroup/Parts,s=t.spatial,pitch=(s+15)/16*16,count=pitch*c;
    uint32_t c0=row%t.groups*t.channelsPerGroup+part*c;
    uint64_t base=uint64_t(row)*t.groupSize+uint64_t(part)*c*s;
    LocalTensor<float> z(TPosition::VECCALC,0,count),work(TPosition::VECCALC,65536,count);
    LocalTensor<half> raw(TPosition::VECCALC,131072,count);
    LocalTensor<float> meta(TPosition::VECCALC,163840,512);
    auto gain=meta[256],bias=meta[320];
    DataCopyPad(raw,x[base],DataCopyExtParams{uint16_t(c),s*2,0,0,0},DataCopyPadExtParams<half>{true,0,uint8_t(pitch-s),half(0)});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    LoadShortAffineDmaCandidate<256>(gain,bias,gamma[c0],beta[c0],c);SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    Duplicate(meta,0.0f,8);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast(z,raw,RoundMode::CAST_NONE,count);PipeBarrier<PIPE_V>();
    float localMean=RetainedSum(z,work,count)*(t.invGroupSize*float(int32_t(Parts)));
    Mul(work,z,z,count);PipeBarrier<PIPE_V>();
    float second=Sum(work,count)*(t.invGroupSize*float(int32_t(Parts))),localVariance=second-localMean*localMean;
    bool centered=!(localVariance>second*0.0625f);float residual=0.0f;
    if(centered) {
    Adds(z,z,-localMean,count);PipeBarrier<PIPE_V>();
    if(pitch!=s) {
        uint64_t mask[2]={(pitch%64?((uint64_t(1)<<(pitch%64))-1):~uint64_t(0))&~((uint64_t(1)<<(s%64))-1),0};
        if(pitch%64==0)mask[0]=~((uint64_t(1)<<(s%64))-1);
        Duplicate(z[s/64*64],0.0f,mask,c,1,pitch/8);
        PipeBarrier<PIPE_V>();
    }
    residual=RetainedSum(z,work,count)*(t.invGroupSize*float(int32_t(Parts)));
    Mul(work,z,z,count);PipeBarrier<PIPE_V>();
    localVariance=Sum(work,count)*(t.invGroupSize*float(int32_t(Parts)))-residual*residual;
    }
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    Brcb(work,gain,(c+7)/8,{1,8});Brcb(work[512],bias,(c+7)/8,{1,8});
    meta.SetValue(0,localMean);meta.SetValue(1,localVariance);meta.SetValue(2,residual);
    Fence<HardEvent::S_MTE3>();DataCopy(ws[id*128],meta,8);
    SyncAll();
    DataCopyPad(meta,ws[row*Parts*128],DataCopyExtParams{uint16_t(Parts),32,480,0,0},DataCopyPadExtParams<float>{false,0,0,0});Fence<HardEvent::MTE2_S>();
    float anchor=meta.GetValue(0),mean=0.0f,variance=0.0f;
    for(uint32_t p=0;p<Parts;++p)mean+=(meta.GetValue(p*8)-anchor)+meta.GetValue(p*8+2);
    mean/=float(int32_t(Parts));
    for(uint32_t p=0;p<Parts;++p) {
        float delta=((meta.GetValue(p*8)-anchor)+meta.GetValue(p*8+2))-mean;
        variance+=meta.GetValue(p*8+1)+delta*delta;
    }
    float inv=1.0f/::sqrt(variance/float(int32_t(Parts))+t.epsilon);
    Muls(work,work,inv,c*8);PipeBarrier<PIPE_V>();
    Axpy(work[512],work,centered?((localMean-anchor)-mean):-(anchor+mean),c*8);PipeBarrier<PIPE_V>();
    for(uint32_t begin=0;begin<c;begin+=4) {
        uint32_t take=c-begin<4?c-begin:4;
        for(uint32_t j=begin;j<begin+take;++j) {
            FusedMulAdd<float,false>(z[j*pitch],work[j*8],work[512+j*8],64,pitch/64,{1,0,0,8,0,0});
        }
        PipeBarrier<PIPE_V>();Cast(raw[begin*pitch],z[begin*pitch],RoundMode::CAST_RINT,take*pitch);
        Fence<HardEvent::V_MTE3>();
        DataCopyPad(y[base+uint64_t(begin)*s],raw[begin*pitch],DataCopyExtParams{uint16_t(take),s*2,0,0,0});
    }
    PipeBarrier<PIPE_ALL>();
}
#endif
#ifndef GROUP_NORM_CHANNEL_H
#define GROUP_NORM_CHANNEL_H
__aicore__ inline void ChannelVectorSum(LocalTensor<float> out,LocalTensor<float> src,LocalTensor<float> tmp,uint32_t n,uint32_t rows) {
    set_mask_count();set_vector_mask(0,n*rows);
    BlockReduceSum<float,false>(tmp,src,1,MASK_PLACEHOLDER,1,1,8);PipeBarrier<PIPE_V>();
    set_vector_mask(0,n*rows/8);
    BlockReduceSum<float,false>(tmp,tmp,1,MASK_PLACEHOLDER,1,1,8);PipeBarrier<PIPE_V>();
    set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));
    WholeReduceSum(out,tmp,n/64,rows,1,1,n/512);PipeBarrier<PIPE_V>();
}
template<uint32_t Spatial=0,bool Direct=false,uint32_t Batch=0,bool DefaultEpsilon=false> __aicore__ inline void RunChannelResident(GlobalTensor<float> x,GlobalTensor<float> y,
    GlobalTensor<float> gamma,GlobalTensor<float> beta,const GroupNormTilingData& t,GM_ADDR packed=nullptr) {
    uint32_t n=Spatial?Spatial:t.spatial;constexpr uint32_t rows=2;uint32_t row=GetBlockIdx()*rows;
    LocalTensor<float> z(TPosition::VECCALC,0,16384);auto w=z[n*rows];
    LocalTensor<float> g(TPosition::VECCALC,65536,8),b(TPosition::VECCALC,65568,8);
    LocalTensor<float> meta(TPosition::VECCALC,65600,32),tmp(TPosition::VECCALC,66048,2048);
    DataCopy(z,x[uint64_t(row)*n],n*rows);SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    uint32_t groups;
    if constexpr(Batch)groups=GetBlockNum()*rows/Batch;
    else if constexpr(Direct)groups=reinterpret_cast<volatile __gm__ SmallGroupNormTilingData*>(packed)->groups;
    else groups=t.groups;
    uint32_t c=row<groups?row:row%groups;
    LoadShortAffineDmaCandidate<32>(g,b,gamma[c],beta[c],rows);SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Mul(w,z,z,n*rows);PipeBarrier<PIPE_V>();
    ChannelVectorSum(meta,z,tmp,n,rows*2);
    float epsilon;
    if constexpr(DefaultEpsilon)epsilon=1e-5f;
    else if constexpr(Direct)epsilon=reinterpret_cast<volatile __gm__ SmallGroupNormTilingData*>(packed)->epsilon;
    else epsilon=t.epsilon;
    float invGroupSize=Spatial?1.0f/float(int32_t(Spatial)):t.invGroupSize;
    Fence<HardEvent::V_S>();WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
    for(uint32_t r=0;r<rows;++r) {
        float mean=meta.GetValue(r)*invGroupSize;
        float second=meta.GetValue(rows+r)*invGroupSize,variance=second-mean*mean;
        float rowEpsilon=epsilon;
        bool rescaled=!(second<=3.402823466e38f);
        if(rescaled) {
            constexpr float factor=0x1p-72f;
            Muls(z[r*n],z[r*n],factor,n);Fence<HardEvent::V_S>();
            float shift=z.GetValue(r*n);
            Adds(z[r*n],z[r*n],-shift,n);PipeBarrier<PIPE_V>();
            ChannelVectorSum(meta[8],z[r*n],tmp,n,1);Fence<HardEvent::V_S>();
            mean=meta.GetValue(8)*invGroupSize;
            Mul(w,z[r*n],z[r*n],n);PipeBarrier<PIPE_V>();
            second=Sum(w,n)*invGroupSize;variance=second-mean*mean;
            rowEpsilon=(epsilon*factor)*factor;
        }
        bool centered=!(variance>second*0.0625f);
        if(centered) {
            if(!rescaled) {
                float shift=z.GetValue(r*n);
                Adds(z[r*n],z[r*n],-shift,n);PipeBarrier<PIPE_V>();
                ChannelVectorSum(meta[8],z[r*n],tmp,n,1);Fence<HardEvent::V_S>();
                mean=meta.GetValue(8)*invGroupSize;
            }
            Adds(z[r*n],z[r*n],-mean,n);PipeBarrier<PIPE_V>();
            Mul(w,z[r*n],z[r*n],n);PipeBarrier<PIPE_V>();
            variance=Sum(w,n)*invGroupSize;
        }
        float scale=(rescaled && variance==0.0f && rowEpsilon==0.0f)?0.0f:g.GetValue(r)/::sqrt(variance+rowEpsilon),add=b.GetValue(r);
        if(!centered)add-=mean*scale;
        Muls(z[r*n],z[r*n],scale,n);PipeBarrier<PIPE_V>();Adds(z[r*n],z[r*n],add,n);
        Fence<HardEvent::V_MTE3>();DataCopy(y[uint64_t(row+r)*n],z[r*n],n);
    }

    PipeBarrier<PIPE_ALL>();
}
#endif

template<class T> __aicore__ inline void RunShortPairs(GlobalTensor<T> x,GlobalTensor<T> y,
    GlobalTensor<float> g,GlobalTensor<float> b,const GroupNormTilingData& t) {
#if defined(GN_SHORT_CANDIDATE) && GN_SHORT_CANDIDATE == 0
    RunTinyPairs<T>(x,y,g,b,t);
#else
    RunTinyPairsCandidate<T>(x,y,g,b,t);
#endif
}
template<class T> __aicore__ inline void RunShortPadded(GlobalTensor<T> x,GlobalTensor<T> y,
    GlobalTensor<float> g,GlobalTensor<float> b,const GroupNormTilingData& t) {
#if defined(GN_SHORT_CANDIDATE) && GN_SHORT_CANDIDATE == 0
    RunSmallVector<T>(x,y,g,b,t);
#else
    RunSmallVectorCandidate<T>(x,y,g,b,t);
#endif
}
template<class T> __aicore__ inline void RunShortFlat(GlobalTensor<T> x,GlobalTensor<T> y,
    GlobalTensor<float> g,GlobalTensor<float> b,const GroupNormTilingData& t) {
#if defined(GN_SHORT_CANDIDATE) && GN_SHORT_CANDIDATE == 0
    RunFlatVector<T>(x,y,g,b,t);
#else
    RunFlatVectorCandidate<T>(x,y,g,b,t);
#endif
}
template<class T> __aicore__ inline void RunShortTiny(GlobalTensor<T> x,GlobalTensor<T> y,
    GlobalTensor<float> g,GlobalTensor<float> b,const GroupNormTilingData& t) {
#if !defined(GN_SHORT_CANDIDATE) || GN_SHORT_CANDIDATE != 0
    if constexpr(!IsSameType<T,float>::value) {
        if(t.spatial>1 && t.groupSize>=4) {RunTinyPairsCandidate<T>(x,y,g,b,t);return;}
    }
#endif
    RunTiny<T>(x,y,g,b,t);
}
template<class T,bool Parallel=false,uint32_t Mode=99,bool OutputBypass=false> class GroupNorm {
    static constexpr bool fp32=IsSameType<T,float>::value;
    static constexpr bool compact=Mode==9 || Mode==13 || Mode==14 || Mode==18;
    GlobalTensor<T> x,y;
    GlobalTensor<float> gamma,beta;
    GlobalTensor<float> ws;
    LocalTensor<float> z,work,g,b,meta,accumulated,owned,partialMean;
    LocalTensor<T> raw;
    GroupNormTilingData t;
    uint32_t lastParameters=uint32_t(-1);
    uint32_t parameterBase=0;
    __aicore__ inline void LoadParameters(uint32_t c0) {
        parameterBase=0;
        if(c0!=lastParameters || t.channelTile==1) {
            Load(g,gamma[c0],t.channelsPerGroup);Load(b,beta[c0],t.channelsPerGroup);lastParameters=c0;
        }
    }
    __aicore__ inline void LoadOutputParameters(uint32_t c0,uint64_t begin,uint64_t end) {
        uint32_t first=uint32_t(begin/t.spatial);
        uint32_t last=uint32_t((end-1)/t.spatial)+1;
        parameterBase=first;
        Load(g,gamma[c0+first],last-first);
        Load(b,beta[c0+first],last-first);
    }
    __aicore__ inline void RawRange(uint64_t base,uint64_t begin,uint64_t end,float& sum,float& square) {
        if constexpr(!fp32) {HalfRawRange(base,begin,end,sum,square);return;}
        uint32_t lanes=t.tile/8,iteration=0;auto sumAcc=accumulated,squareAcc=accumulated[lanes];
        sum=0.0f;square=0.0f;
        Duplicate(sumAcc,0.0f,lanes*2);PipeBarrier<PIPE_V>();
        Load(raw,x[base+begin],Count(end-begin));SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for(uint64_t off=begin;off<end;off+=t.tile,++iteration) {
            uint32_t n=Count(end-off),slot=iteration&1;
            WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
            if constexpr(fp32)z=raw[slot*t.tile];
            else {Cast(z,raw[slot*t.tile],RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();}
            if(off+t.tile<end) {
                Load(raw[(1-slot)*t.tile],x[base+off+t.tile],Count(end-off-t.tile));
                SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(1-slot));
            }
            set_mask_count();set_vector_mask(0,n);
            BlockReduceSum<float,false>(partialMean,z,1,MASK_PLACEHOLDER,1,1,8);PipeBarrier<PIPE_V>();
            Mul<float,false>(z,z,z,MASK_PLACEHOLDER,1,{1,1,1,8,8,8});PipeBarrier<PIPE_V>();
            BlockReduceSum<float,false>(z,z,1,MASK_PLACEHOLDER,1,1,8);PipeBarrier<PIPE_V>();
            set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));
            Add(sumAcc,sumAcc,partialMean,n/8);Add(squareAcc,squareAcc,z,n/8);PipeBarrier<PIPE_V>();
            if((iteration+1)%32==0 || off+n>=end) {
                sum+=Sum(sumAcc,lanes);square+=Sum(squareAcc,lanes);
                Duplicate(sumAcc,0.0f,lanes*2);PipeBarrier<PIPE_V>();
            }
            Fence<HardEvent::V_MTE2>();
        }
    }
template<bool Shifted> __aicore__ inline void AccumulateCompact(uint64_t base,uint64_t begin,uint64_t end,
        float shift,float& sum,float& square) {
        uint32_t lanes=t.tile/8,iteration=0;
        auto sumAcc=accumulated,squareAcc=accumulated[lanes];
        for(uint64_t off=begin;off<end;off+=t.tile,++iteration) {
            uint32_t n=Count(end-off),slot=iteration&1;
            WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
            auto input=raw[slot*t.tile];
            if(off+t.tile<end && !(Mode==13 && off==begin)) {
                Load(raw[(1-slot)*t.tile],x[base+off+t.tile],Count(end-off-t.tile));
                SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(1-slot));
            }
            if constexpr(Shifted) {Adds(input,input,-shift,n);PipeBarrier<PIPE_V>();}
            uint32_t rounded=(n+7)/8*8;
            if(n%8) {
                uint32_t tail=n%64,pad=rounded%64;
                uint64_t mask[2]={(pad?((uint64_t(1)<<pad)-1):uint64_t(-1))&~((uint64_t(1)<<tail)-1),0};
                Duplicate(input[n/64*64],0.0f,mask,1,1,8);PipeBarrier<PIPE_V>();
            }
            set_mask_count();set_vector_mask(0,rounded);
            BlockReduceSum<float,false>(partialMean,input,1,MASK_PLACEHOLDER,1,1,8);PipeBarrier<PIPE_V>();
            Mul<float,false>(input,input,input,MASK_PLACEHOLDER,1,{1,1,1,8,8,8});PipeBarrier<PIPE_V>();
            BlockReduceSum<float,false>(input,input,1,MASK_PLACEHOLDER,1,1,8);PipeBarrier<PIPE_V>();
            set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));
            Add(sumAcc,sumAcc,partialMean,rounded/8);Add(squareAcc,squareAcc,input,rounded/8);PipeBarrier<PIPE_V>();
            if((iteration+1)%32==0 || off+n>=end) {
                sum+=Sum(sumAcc,lanes);square+=Sum(squareAcc,lanes);
                Duplicate(sumAcc,0.0f,lanes*2);PipeBarrier<PIPE_V>();
            }
            Fence<HardEvent::V_MTE2>();
        }
    }
    __aicore__ inline void CompactMomentsReduced(uint64_t base,uint64_t begin,uint64_t end,
        float& shift,float& sum,float& square) {
        sum=0.0f;square=0.0f;shift=0.0f;
        Duplicate(accumulated,0.0f,t.tile/4);PipeBarrier<PIPE_V>();
        uint32_t first=Count(end-begin);
        Load(raw,x[base+begin],first);
        if constexpr(Mode==13) {
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);SetFlag<HardEvent::MTE2_S>(EVENT_ID3);
            if(begin+t.tile<end) {
                Load(raw[t.tile],x[base+begin+t.tile],Count(end-begin-t.tile));
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
        } else Fence<HardEvent::MTE2_S>();
        float pivot=raw.GetValue(0),d1=pivot-raw.GetValue(first-1),d2=pivot-raw.GetValue(first/2);
        float magnitude=pivot<0.0f?-pivot:pivot;
        float spread=d1<0.0f?-d1:d1,other=d2<0.0f?-d2:d2;
        if(other>spread)spread=other;
        if constexpr(Mode!=13)SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if(magnitude>4.0f*spread) {
            shift=pivot;AccumulateCompact<true>(base,begin,end,shift,sum,square);
        } else AccumulateCompact<false>(base,begin,end,shift,sum,square);
    }




    template<bool Shifted> __aicore__ inline void AccumulateCompactVector(
        uint64_t base,uint64_t begin,uint64_t end,float shift,float& sum,float& square) {
        uint32_t width=t.tile/2,iteration=0;
        auto sumAcc=raw[t.tile],squareAcc=raw[t.tile+width];
        for(uint64_t off=begin;off<end;off+=width,++iteration) {
            uint32_t n=end-off<width?uint32_t(end-off):width,slot=iteration&1;
            WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
            auto input=raw[slot*width];
            if(off+width<end) {
                uint32_t next=end-off-width<width?uint32_t(end-off-width):width;
                Load(raw[(1-slot)*width],x[base+off+width],next);
                SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(1-slot));
            }
            if constexpr(Shifted) {Adds(input,input,-shift,n);PipeBarrier<PIPE_V>();}
            Add(sumAcc,sumAcc,input,n);
            MulAddDst(squareAcc,input,input,n);PipeBarrier<PIPE_V>();
            if((iteration+1)%32==0 || off+n>=end) {
                sum+=Sum(sumAcc,width);square+=Sum(squareAcc,width);
                Duplicate(sumAcc,0.0f,t.tile);PipeBarrier<PIPE_V>();
            }
            Fence<HardEvent::V_MTE2>();
        }
    }
    __aicore__ inline void CompactMoments(uint64_t base,uint64_t begin,uint64_t end,
        float& shift,float& sum,float& square) {
#if !defined(GN_COMPACT_VECTOR) || GN_COMPACT_VECTOR == 0
        CompactMomentsReduced(base,begin,end,shift,sum,square);
#else
        sum=0.0f;square=0.0f;shift=0.0f;
        uint32_t width=t.tile/2,first=end-begin<width?uint32_t(end-begin):width;
        Duplicate(raw[t.tile],0.0f,t.tile);PipeBarrier<PIPE_V>();
        Load(raw,x[base+begin],first);Fence<HardEvent::MTE2_S>();
        float pivot=raw.GetValue(0),d1=pivot-raw.GetValue(first-1),d2=pivot-raw.GetValue(first/2);
        float magnitude=pivot<0.0f?-pivot:pivot;
        float spread=d1<0.0f?-d1:d1,other=d2<0.0f?-d2:d2;
        if(other>spread)spread=other;
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if(magnitude>4.0f*spread) {
            shift=pivot;AccumulateCompactVector<true>(base,begin,end,shift,sum,square);
        } else AccumulateCompactVector<false>(base,begin,end,shift,sum,square);
#endif
    }

    __aicore__ inline void HalfBulkMoments(uint64_t base,uint64_t begin,uint64_t end,float& sum,float& square) {
        const uint32_t width=t.tile/2;
        auto sumAcc=z,squareAcc=z[width];
        sum=0.0f;square=0.0f;
        Duplicate(sumAcc,0.0f,t.tile);PipeBarrier<PIPE_V>();
        Load(raw,x[base+begin],Count(end-begin));SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        uint32_t iteration=0;
        for(uint64_t off=begin;off<end;off+=t.tile,++iteration) {
            uint32_t n=Count(end-off),slot=iteration&1;
            WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
            auto input=raw[slot*t.tile];
            if(off+t.tile<end) {
                Load(raw[(1-slot)*t.tile],x[base+off+t.tile],Count(end-off-t.tile));
                SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(1-slot));
            }
            for(uint32_t part=0;part<n;part+=width) {
                uint32_t count=n-part<width?n-part:width;
                Axpy(sumAcc,input[part],half(1.0f),count);
                MulAddDst(squareAcc,input[part],input[part],count);PipeBarrier<PIPE_V>();
            }
            if((iteration+1)%16==0 || off+n==end) {
                sum+=Sum(sumAcc,width);square+=Sum(squareAcc,width);
                Duplicate(sumAcc,0.0f,t.tile);PipeBarrier<PIPE_V>();
            }
            Fence<HardEvent::V_MTE2>();
        }
    }

    __aicore__ inline void HalfRawRange(uint64_t base,uint64_t begin,uint64_t end,float& sum,float& square) {
        if constexpr(compact && !fp32) if(t.spatial>t.tile/2 && t.spatial<t.tile) {HalfBulkMoments(base,begin,end,sum,square);return;}
        if constexpr(!fp32) {
            uint32_t width=t.tile/2,iteration=0;
            auto sumAcc=z,squareAcc=z[width];
            uint64_t ownedBegin=0,ownedEnd=0;
            if constexpr(Mode==8) {
                uint64_t span=((t.groupSize+t.parts-1)/t.parts+63)/64*64;
                ownedBegin=span*(GetBlockIdx()%t.parts);
                ownedEnd=ownedBegin+span<t.groupSize?ownedBegin+span:t.groupSize;
            }
            sum=0.0f;square=0.0f;
            Duplicate(sumAcc,0.0f,t.tile);PipeBarrier<PIPE_V>();
            uint32_t first=end-begin<width?uint32_t(end-begin):width;
            Load(raw,x[base+begin],first);SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            for(uint64_t off=begin;off<end;off+=width,++iteration) {
                uint32_t n=end-off<width?uint32_t(end-off):width,slot=iteration&1;
                WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
                auto input=raw[slot*t.tile];
                if(off+width<end) {
                    uint32_t next=end-off-width<width?uint32_t(end-off-width):width;
                    Load(raw[(1-slot)*t.tile],x[base+off+width],next);
                    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(1-slot));
                }
                if constexpr(Mode==8) {
                    uint64_t lo=off>ownedBegin?off:ownedBegin,hi=off+n<ownedEnd?off+n:ownedEnd;
                    if(lo<hi)Cast(owned[uint32_t(lo-ownedBegin)],input[uint32_t(lo-off)],RoundMode::CAST_NONE,uint32_t(hi-lo));
                }
                Axpy(sumAcc,input,half(1.0f),n);
                MulAddDst(squareAcc,input,input,n);PipeBarrier<PIPE_V>();
                if((iteration+1)%32==0 || off+n>=end) {
                    sum+=Sum(sumAcc,width);square+=Sum(squareAcc,width);
                    Duplicate(sumAcc,0.0f,t.tile);PipeBarrier<PIPE_V>();
                }
                Fence<HardEvent::V_MTE2>();
            }
        }
    }
__aicore__ inline bool SelectParallelShiftCandidate(uint64_t base,float& shift) {
    const uint32_t samples=t.groupSize<64?uint32_t(t.groupSize):64;
    Read(base,samples);
    Fence<HardEvent::MTE2_S>();Fence<HardEvent::V_S>();
    const float pivot=z.GetValue(0);
    const float middle=z.GetValue(samples/2),last=z.GetValue(samples-1);
    const float magnitude=pivot<0.0f?-pivot:pivot;
    const float middleMagnitude=middle<0.0f?-middle:middle;
    const float lastMagnitude=last<0.0f?-last:last;
    const float d1=pivot-middle,d2=pivot-last;
    float spread=d1<0.0f?-d1:d1;
    const float other=d2<0.0f?-d2:d2;
    if(other>spread)spread=other;
    float largest=magnitude;
    if(middleMagnitude>largest)largest=middleMagnitude;
    if(lastMagnitude>largest)largest=lastMagnitude;
    constexpr float maxFinite=0x1.fffffep127f;




    const bool finiteSamples=(magnitude<=maxFinite) &&
        (middleMagnitude<=maxFinite) && (lastMagnitude<=maxFinite) &&
        (spread<=maxFinite) && (other<=maxFinite);
    const bool rawMomentSafe=largest*largest<=maxFinite*t.invGroupSize*0.25f;
    const bool useShift=!finiteSamples || !rawMomentSafe || magnitude>4.0f*spread;
    shift=pivot;
    Fence<HardEvent::V_MTE2>();
    return useShift && shift!=0.0f;
}




__aicore__ inline void CenterParallelRawMeanCandidate(float& mean,float shift,
    bool shiftedMoments) {
    if constexpr(Parallel) {
        if(!shiftedMoments)mean-=shift;
    }
}




__aicore__ inline bool ParallelHalfMomentsCandidate(uint64_t base,uint64_t begin,
    uint64_t end,bool shiftedMoments,float& sum,float& square) {
    if constexpr(Parallel && Mode==1 && !fp32) {
        if(!shiftedMoments && end>begin && end-begin>=uint64_t(t.tile)*2) {
            HalfRawRange(base,begin,end,sum,square);
            return true;
        }
    }
    return false;
}

public:
    __aicore__ inline void StableWhole(uint64_t base,float& shift,float& mean,float& variance) {
        Read(base,1);Fence<HardEvent::V_S>();shift=z.GetValue(0);Fence<HardEvent::V_MTE2>();
        mean=0.0f;float square=0.0f;uint64_t count=0;
        for(uint64_t off=0;off<t.groupSize;off+=t.tile) {
            uint32_t n=Count(t.groupSize-off);Read(base+off,n);
            Adds(z,z,-shift,n);PipeBarrier<PIPE_V>();Adds(work,z,0.0f,n);PipeBarrier<PIPE_V>();
            float localMean=Sum(work,n)/float(int64_t(n));
            Adds(z,z,-localMean,n);PipeBarrier<PIPE_V>();Mul(work,z,z,n);PipeBarrier<PIPE_V>();
            float localSquare=Sum(work,n),delta=localMean-mean,ratio=float(int64_t(n))/float(int64_t(count+n));
            if(count==0) {square=localSquare;mean=localMean;}
            else {square+=localSquare+delta*delta*(float(int64_t(count))*ratio);mean+=delta*ratio;}
            count+=n;
            Fence<HardEvent::V_MTE2>();
        }
        variance=square*t.invGroupSize;
    }    __aicore__ inline void StableWholeScaled(uint64_t base,float& shift,float& mean,float& variance) {
        Read(base,1);Fence<HardEvent::V_S>();shift=z.GetValue(0);Fence<HardEvent::V_MTE2>();
        mean=0.0f;float square=0.0f;uint64_t count=0;
        for(uint64_t off=0;off<t.groupSize;off+=t.tile) {
            uint32_t n=Count(t.groupSize-off);Read(base+off,n);
            Adds(z,z,-shift,n);PipeBarrier<PIPE_V>();Adds(work,z,0.0f,n);PipeBarrier<PIPE_V>();
            float localMean=Sum(work,n)/float(int64_t(n));
            Adds(z,z,-localMean,n);PipeBarrier<PIPE_V>();Mul(work,z,z,n);PipeBarrier<PIPE_V>();
            Muls(work,work,1.0f/float(int64_t(n)),n);PipeBarrier<PIPE_V>();
            float localSquare=Sum(work,n),delta=localMean-mean,ratio=float(int64_t(n))/float(int64_t(count+n));
            if(count==0) {square=localSquare;mean=localMean;}
            else {square=square*(1.0f-ratio)+localSquare*ratio+delta*delta*((1.0f-ratio)*ratio);mean+=delta*ratio;}
            count+=n;
            Fence<HardEvent::V_MTE2>();
        }
        variance=square;
    }
private:
    __aicore__ inline void ProcessBalanced() {
        uint64_t total=uint64_t(t.totalGroups)*t.groupSize,units=total/64;
        uint64_t first=units*GetBlockIdx()/t.blocks*64,last=units*(GetBlockIdx()+1)/t.blocks*64;
        for(uint64_t pos=first;pos<last;) {
            uint32_t row=pos/t.groupSize;uint64_t base=uint64_t(row)*t.groupSize;
            uint64_t stop=base+t.groupSize<last?base+t.groupSize:last;
            float sum,square;RawRange(base,pos-base,stop-base,sum,square);
            Fence<HardEvent::V_S>();work.SetValue(0,sum);work.SetValue(1,square);Fence<HardEvent::S_MTE3>();
            Store(ws[uint64_t(row)*32+(pos>base?16:0)],work,2);Fence<HardEvent::MTE3_MTE2>();pos=stop;
        }
        PipeBarrier<PIPE_ALL>();SyncAll();
        for(uint64_t pos=first;pos<last;) {
            uint32_t row=pos/t.groupSize,c0=(row%t.groups)*t.channelsPerGroup;
            uint64_t base=uint64_t(row)*t.groupSize,stop=base+t.groupSize<last?base+t.groupSize:last;
            uint32_t owner=((base/64+1)*t.blocks-1)/units;
            bool split=units*(owner+1)/t.blocks*64<base+t.groupSize;
            Load(work,ws[uint64_t(row)*32],split?18:2);Fence<HardEvent::MTE2_S>();
            float sum=work.GetValue(0),square=work.GetValue(1);
            if(split) {sum+=work.GetValue(16);square+=work.GetValue(17);}
            float mean=sum*t.invGroupSize,second=square*t.invGroupSize,variance=second-mean*mean,shift=0.0f;
            if(!(second<0x1.fffffep127f) || !(variance>=0.0f) || (second>0.0f && variance<=second*0.0625f))StableWhole(base,shift,mean,variance);
            LoadParameters(c0);Fence<HardEvent::MTE2_S>();
            OutputStream(base,pos-base,stop-base,shift,mean,1.0f/::sqrt(variance+t.epsilon));pos=stop;
        }
        PipeBarrier<PIPE_ALL>();
    }
#ifdef GN_PROFILE
    GlobalTensor<uint64_t> profiling;
    uint64_t profileStart=0,profileLast=0,profileCycles[8]={};
    __aicore__ inline void ProfileMark(uint32_t phase) {
        PipeBarrier<PIPE_ALL>();uint64_t now=GetSystemCycle();
        profileCycles[phase]+=now-profileLast;profileLast=now;
    }
    __aicore__ inline void ProfileFinish() {
        PipeBarrier<PIPE_ALL>();profileCycles[5]=GetSystemCycle()-profileStart;
        auto output=work.template ReinterpretCast<uint64_t>();
        Fence<HardEvent::V_S>();
        for(uint32_t i=0;i<8;++i)output.SetValue(i,profileCycles[i]);
        Fence<HardEvent::S_MTE3>();Store(profiling[GetBlockIdx()*8],output,8);Fence<HardEvent::MTE3_S>();
    }
#endif
    __aicore__ inline void ClearPadding(LocalTensor<float> v,uint32_t pitch) {
        if(t.spatial==pitch)return;
        uint32_t tail=t.spatial%64;
        if(!tail)return;
        uint32_t last=pitch%64;
        uint64_t mask[2]={(last?((uint64_t(1)<<last)-1):uint64_t(-1))&~((uint64_t(1)<<tail)-1),0};
        for(uint32_t c=0;c<t.channelsPerGroup;c+=128) {
            uint32_t nr=t.channelsPerGroup-c<128?t.channelsPerGroup-c:128;
            Duplicate(v[c*pitch+uint32_t(t.spatial)/64*64],0.0f,mask,nr,1,pitch/8);
        }
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline uint32_t PaddedPitch() {
        if(t.spatial<64 && t.groupSize>256 && t.tile<uint64_t(64)*t.channelsPerGroup) {
            constexpr uint32_t nativeAlign=fp32?8:16;
            return uint32_t((t.spatial+nativeAlign-1)/nativeAlign*nativeAlign);
        }
        uint32_t align=t.groupSize<=256?(fp32?8:16):64;
        return (t.spatial+align-1)/align*align;
    }
    template<bool Multiply> __aicore__ inline void Broadcast(LocalTensor<float> param,uint32_t pitch) {
        Brcb(work,param,(t.channelsPerGroup+7)/8,{1,8}); PipeBarrier<PIPE_V>();
        for(uint32_t c=0;c<t.channelsPerGroup;c+=128) {
            uint32_t nr=t.channelsPerGroup-c<128?t.channelsPerGroup-c:128;
            for(uint32_t off=0;off<t.spatial;off+=64) {
                uint32_t n=t.spatial-off<64?t.spatial-off:64;
                uint32_t pos=c*pitch+off;
                if constexpr(Multiply)Mul(z[pos],z[pos],work[c*8],n,nr,{1,1,0,uint8_t(pitch/8),uint8_t(pitch/8),1});
                else Add(z[pos],z[pos],work[c*8],n,nr,{1,1,0,uint8_t(pitch/8),uint8_t(pitch/8),1});
            }
        }
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline float PaddedStableVariance(uint32_t count,uint32_t pitch) {
        Fence<HardEvent::V_S>();float shift=z.GetValue(0);
        Adds(z,z,-shift,count);PipeBarrier<PIPE_V>();
        Adds(work,z,0.0f,count);PipeBarrier<PIPE_V>();ClearPadding(work,pitch);
        float mean=Sum(work,count)*t.invGroupSize;
        Adds(z,z,-mean,count);PipeBarrier<PIPE_V>();
        Mul(work,z,z,count);PipeBarrier<PIPE_V>();ClearPadding(work,pitch);
        return Sum(work,count)*t.invGroupSize;
    }
    __aicore__ inline bool PaddedFusedAffine(uint32_t pitch) {
        if(t.groupSize>256 || t.channelsPerGroup>4)return false;
        for(uint32_t c=0;c<t.channelsPerGroup;++c) {
            float gain=g.GetValue(c);
            if(!(gain<0x1p48f && gain> -0x1p48f))return false;
        }
        uint32_t width=(t.channelsPerGroup+7)/8*64;
        Brcb(work,g,(t.channelsPerGroup+7)/8,{1,8});
        Brcb(work[width],b,(t.channelsPerGroup+7)/8,{1,8});PipeBarrier<PIPE_V>();
        for(uint32_t off=0;off<t.spatial;off+=64) {
            uint32_t n=t.spatial-off<64?t.spatial-off:64;
            FusedMulAdd(z[off],work,work[width],n,t.channelsPerGroup,{1,0,0,uint8_t(pitch/8),1,1});
        }
        PipeBarrier<PIPE_V>();return true;
    }
    __aicore__ inline void ProcessPaddedStable() {
        uint32_t pitch=PaddedPitch(), count=pitch*t.channelsPerGroup;
        uint32_t gap=(pitch*sizeof(T)-(t.spatial*sizeof(T)+31)/32*32)/32;
        uint8_t right=(32/sizeof(T)-t.spatial%(32/sizeof(T)))%(32/sizeof(T));
        for(uint32_t row=GetBlockIdx();row<t.totalGroups;row+=t.blocks) {
            uint64_t base=uint64_t(row)*t.groupSize;
            uint32_t c0=(row%t.groups)*t.channelsPerGroup;

            DataCopyPad(raw,x[base],DataCopyExtParams{uint16_t(t.channelsPerGroup),uint32_t(t.spatial*sizeof(T)),0,gap,0},
                        DataCopyPadExtParams<T>{true,0,right,T(0)});
            LoadParameters(c0);
            Fence<HardEvent::MTE2_V>(); Fence<HardEvent::MTE2_S>();
            if constexpr(!fp32) {Cast(z,raw,RoundMode::CAST_NONE,count); PipeBarrier<PIPE_V>();}
            float variance;
            if(t.groupSize<=256) {
                Adds(work,z,0.0f,count);PipeBarrier<PIPE_V>();ClearPadding(work,pitch);
                float mean=Sum(work,count)*t.invGroupSize;
                Adds(z,z,-mean,count);PipeBarrier<PIPE_V>();
                Mul(work,z,z,count);PipeBarrier<PIPE_V>();ClearPadding(work,pitch);
                variance=Sum(work,count)*t.invGroupSize;
                if(!(mean<0x1.fffffep127f && mean> -0x1.fffffep127f) || (variance>0.0f && mean*mean>variance*16.0f)) {
                    Fence<HardEvent::V_MTE2>();
                    DataCopyPad(raw,x[base],DataCopyExtParams{uint16_t(t.channelsPerGroup),uint32_t(t.spatial*sizeof(T)),0,gap,0},
                                DataCopyPadExtParams<T>{true,0,right,T(0)});
                    Fence<HardEvent::MTE2_V>();
                    if constexpr(!fp32) {Cast(z,raw,RoundMode::CAST_NONE,count);PipeBarrier<PIPE_V>();}
                    variance=PaddedStableVariance(count,pitch);
                }
            } else variance=PaddedStableVariance(count,pitch);
            float inv=1.0f/::sqrt(variance+t.epsilon);
            Muls(z,z,inv,count);PipeBarrier<PIPE_V>();
            if(!PaddedFusedAffine(pitch)) {Broadcast<true>(g,pitch);Broadcast<false>(b,pitch);}
            if constexpr(!fp32)Cast(raw,z,RoundMode::CAST_RINT,count);
            Fence<HardEvent::V_MTE3>();
            DataCopyPad(y[base],raw,DataCopyExtParams{uint16_t(t.channelsPerGroup),uint32_t(t.spatial*sizeof(T)),gap,0,0});
            Fence<HardEvent::MTE3_V>(); Fence<HardEvent::MTE3_MTE2>(); Fence<HardEvent::V_MTE2>();
        }
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void ProcessPadded() {
        if(t.channelsPerGroup!=1 || t.spatial<512) {ProcessPaddedStable();return;}
        uint32_t pitch=PaddedPitch(),count=pitch*t.channelsPerGroup;
        uint32_t gap=(pitch*sizeof(T)-(t.spatial*sizeof(T)+31)/32*32)/32;
        uint8_t right=(32/sizeof(T)-t.spatial%(32/sizeof(T)))%(32/sizeof(T));
        for(uint32_t row=GetBlockIdx();row<t.totalGroups;row+=t.blocks) {
            uint64_t base=uint64_t(row)*t.groupSize;uint32_t c0=(row%t.groups)*t.channelsPerGroup;
            Duplicate(raw,T(0),count);Fence<HardEvent::V_MTE2>();
            DataCopyPad(raw,x[base],DataCopyExtParams{uint16_t(t.channelsPerGroup),uint32_t(t.spatial*sizeof(T)),0,gap,0},
                        DataCopyPadExtParams<T>{true,0,right,T(0)});
            LoadParameters(c0);
            Fence<HardEvent::MTE2_V>();Fence<HardEvent::MTE2_S>();
            if constexpr(!fp32) {Cast(z,raw,RoundMode::CAST_NONE,count);PipeBarrier<PIPE_V>();}
            float mean=RetainedSum(z,work,count)*t.invGroupSize;
            Mul(work,z,z,count);PipeBarrier<PIPE_V>();
            float second=Sum(work,count)*t.invGroupSize,variance=second-mean*mean;
            bool stable=!(second<0x1.fffffep127f) || !(variance>=0.0f) || (second>0.0f && variance<=second*0.0625f);
            if(stable) {
                Fence<HardEvent::V_S>();float shift=z.GetValue(0);
                Adds(z,z,-shift,count);PipeBarrier<PIPE_V>();Adds(work,z,0.0f,count);PipeBarrier<PIPE_V>();ClearPadding(work,pitch);
                mean=Sum(work,count)*t.invGroupSize;
                Adds(z,z,-mean,count);PipeBarrier<PIPE_V>();Mul(work,z,z,count);PipeBarrier<PIPE_V>();ClearPadding(work,pitch);
                variance=Sum(work,count)*t.invGroupSize;
            }
            float inv=1.0f/::sqrt(variance+t.epsilon);
            if(t.channelsPerGroup<=2) {
                for(uint32_t c=0;c<t.channelsPerGroup;++c) {
                    float gain=g.GetValue(c),bias=b.GetValue(c);auto v=z[c*pitch];uint32_t n=t.spatial;
                    bool fuse=gain<0x1p48f && gain> -0x1p48f && inv<0x1.fffffep127f;
                    if(fuse) {
                        float scale=gain*inv;if(!stable)bias-=mean*scale;
                        Muls(v,v,scale,n);PipeBarrier<PIPE_V>();
                    } else {
                        if(!stable) {Adds(v,v,-mean,n);PipeBarrier<PIPE_V>();}
                        Muls(v,v,inv,n);PipeBarrier<PIPE_V>();Muls(v,v,gain,n);PipeBarrier<PIPE_V>();
                    }
                    Adds(v,v,bias,n);PipeBarrier<PIPE_V>();
                }
            } else {
                if(!stable) {Adds(z,z,-mean,count);PipeBarrier<PIPE_V>();}
                Muls(z,z,inv,count);PipeBarrier<PIPE_V>();
                Broadcast<true>(g,pitch);Broadcast<false>(b,pitch);
            }
            if constexpr(!fp32)Cast(raw,z,RoundMode::CAST_RINT,count);
            Fence<HardEvent::V_MTE3>();
            DataCopyPad(y[base],raw,DataCopyExtParams{uint16_t(t.channelsPerGroup),uint32_t(t.spatial*sizeof(T)),gap,0,0});
            Fence<HardEvent::MTE3_V>();Fence<HardEvent::MTE3_MTE2>();Fence<HardEvent::V_MTE2>();
        }
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void Merge(float& mean,float& sq,uint64_t& count,uint32_t row) {
        Fence<HardEvent::V_S>(); work.SetValue(0,mean); work.SetValue(8,sq); Fence<HardEvent::S_MTE3>();
        Store(ws[GetBlockIdx()*16],work,9);
        PipeBarrier<PIPE_ALL>(); SyncAll();
        Load(work,ws[row*t.parts*16],t.parts*16); Fence<HardEvent::MTE2_S>();
        uint64_t span=((t.groupSize+t.parts-1)/t.parts+63)/64*64;
        if(t.parts<=64) {


            Fence<HardEvent::MTE2_V>();
            WholeReduceSum(z,work,1,t.parts,1,1,2);
            WholeReduceSum(z[64],work[8],1,t.parts,1,1,2);PipeBarrier<PIPE_V>();
            WholeReduceSum(z[128],z,t.parts,1,1,1,8);Fence<HardEvent::V_S>();
            float full=float(int64_t(span)),last=float(int64_t(t.groupSize-span*(t.parts-1)));
            float lastMean=z.GetValue(t.parts-1);
            mean=(z.GetValue(128)*full+lastMean*(last-full))*t.invGroupSize;
            Adds(z,z,-mean,t.parts);PipeBarrier<PIPE_V>();
            Mul(z,z,z,t.parts);PipeBarrier<PIPE_V>();
            if(last==full)Muls(z,z,full,t.parts);
            else {
                uint64_t lastBit=uint64_t(1)<<(t.parts-1),other[2]={lastBit-1,0},tail[2]={lastBit,0};
                Muls(z,z,full,other,1,{1,1,8,8});Muls(z,z,last,tail,1,{1,1,8,8});
            }
            PipeBarrier<PIPE_V>();
            Add(z,z,z[64],t.parts);PipeBarrier<PIPE_V>();
            sq=Sum(z,t.parts);
            count=t.groupSize;Fence<HardEvent::S_V>();return;
        }
        if(t.parts>8) {
            float meanSum=0.0f;
            for(uint32_t p=0;p<t.parts;++p)meanSum+=work.GetValue(p*16);
            float full=float(int64_t(span)),last=float(int64_t(t.groupSize-span*(t.parts-1)));
            float lastMean=work.GetValue((t.parts-1)*16);
            mean=(meanSum*full+lastMean*(last-full))*t.invGroupSize;
            sq=0.0f;
            for(uint32_t p=0;p<t.parts;++p) {
                float delta=work.GetValue(p*16)-mean;
                sq+=work.GetValue(p*16+8)+delta*delta*(p+1==t.parts?last:full);
            }
            count=t.groupSize;Fence<HardEvent::S_V>();return;
        }
        mean=0.0f; sq=0.0f; count=0;
        for(uint32_t p=0;p<t.parts;++p) {
            uint64_t left=t.groupSize-p*span;
            uint64_t n=left<span?left:span;
            float m=work.GetValue(p*16),v=work.GetValue(p*16+8);
            float delta=m-mean,ratio=float(int64_t(n))/float(int64_t(count+n));
            if(count==0) {sq=v;mean=m;}
            else {sq+=v+delta*delta*(float(int64_t(count))*ratio);mean+=delta*ratio;}
            count+=n;
        }
        Fence<HardEvent::S_V>();
    }
    __aicore__ inline uint32_t Count(uint64_t left) { return left<t.tile?uint32_t(left):t.tile; }
    __aicore__ inline uint32_t Segment(uint64_t pos,uint64_t end) {
        uint64_t channelLeft=t.spatial-pos%t.spatial;
        return Count(channelLeft<end-pos?channelLeft:end-pos);
    }
__aicore__ inline void OutputStreamCursor(uint64_t base,uint64_t begin,uint64_t end,float shift,float mean,float inv) {
        uint32_t channel=uint32_t(begin/t.spatial),iteration=0,pending=0;
        uint64_t channelEnd=uint64_t(channel+1)*t.spatial;
        uint32_t n=Count((channelEnd<end?channelEnd:end)-begin);
        float gain=g.GetValue(channel-parameterBase),channelBias=b.GetValue(channel-parameterBase);
        float shiftCondition=(shift<0.0f?-shift:shift)*inv;
        float meanCondition=(mean<0.0f?-mean:mean)*inv;
        bool foldAll=shiftCondition<16.0f,foldShifted=meanCondition<16.0f;
        Load(raw,x[base+begin],n);SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for(uint64_t pos=begin;pos<end;++iteration) {
            uint32_t slot=iteration&1;
            auto input=raw[slot*t.tile];
            auto value=slot?work:z;
            if constexpr(compact)value=z;
            if constexpr(fp32)value=input;
            WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
            if constexpr(!fp32) {Cast(value,input,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();}
            uint64_t next=pos+n;uint32_t nextCount=0;
            if(next<end) {
                uint32_t nextSlot=1-slot;
                if(pending&(1U<<nextSlot)) {
                    WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(nextSlot));
                    pending&=~(1U<<nextSlot);
                }
                uint64_t boundary=next==channelEnd?channelEnd+t.spatial:channelEnd;
                nextCount=Count((boundary<end?boundary:end)-next);
                Load(raw[nextSlot*t.tile],x[base+next],nextCount);
                SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(nextSlot));
            }
            float gv=gain,scale=gv*inv,bias=channelBias;
            bool safe=gv<0x1p48f && gv> -0x1p48f;
            if(foldAll && safe)bias-=(shift+mean)*scale;
            else {
                Adds(value,value,-shift,n);PipeBarrier<PIPE_V>();
                if(foldShifted && safe)bias-=mean*scale;
                else {Adds(value,value,-mean,n);PipeBarrier<PIPE_V>();}
            }
            if(!safe) {Muls(value,value,inv,n);PipeBarrier<PIPE_V>();scale=gv;}
            Muls(value,value,scale,n);PipeBarrier<PIPE_V>();
            Adds(value,value,bias,n);PipeBarrier<PIPE_V>();
            if constexpr(!fp32)Cast(input,value,RoundMode::CAST_RINT,n);
            Fence<HardEvent::V_MTE3>();Store(y[base+pos],input,n);
            SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));pending|=1U<<slot;
            pos=next;n=nextCount;
            if(pos==channelEnd && pos<end) {
                ++channel;channelEnd+=t.spatial;
                gain=g.GetValue(channel-parameterBase);channelBias=b.GetValue(channel-parameterBase);
            }
        }
        if(pending&1)WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        if(pending&2)WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        Fence<HardEvent::MTE3_V>();Fence<HardEvent::V_MTE2>();
    }





    __aicore__ inline void OutputChannelStreamCandidate(uint64_t base,uint64_t begin,uint64_t end,
        float shift,float mean,float inv) {
        uint32_t channel=uint32_t(begin/t.spatial),iteration=0,pending=0;
        uint64_t channelEnd=uint64_t(channel+1)*t.spatial;
        float gain=g.GetValue(channel-parameterBase),channelBias=b.GetValue(channel-parameterBase);
        const float shiftCondition=(shift<0.0f?-shift:shift)*inv;
        const float meanCondition=(mean<0.0f?-mean:mean)*inv;
        const bool foldAll=shiftCondition<16.0f,foldShifted=meanCondition<16.0f;
        uint32_t n=Count(end-begin);
        Load(raw,x[base+begin],n);SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for(uint64_t pos=begin;pos<end;++iteration) {
            const uint32_t slot=iteration&1;
            auto input=raw[slot*t.tile];
            auto value=slot?work:z;
            if constexpr(compact)value=z;
            if constexpr(fp32)value=input;
            WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
            if constexpr(!fp32) {Cast(value,input,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();}

            const uint64_t next=pos+n;
            uint32_t nextCount=0;
            if(next<end) {
                const uint32_t nextSlot=1-slot;
                if(pending&(1U<<nextSlot)) {
                    WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(nextSlot));
                    pending&=~(1U<<nextSlot);
                }
                nextCount=Count(end-next);
                Load(raw[nextSlot*t.tile],x[base+next],nextCount);
                SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(nextSlot));
            }

            uint32_t offset=0;
            for(uint64_t cursor=pos;cursor<next;) {
                const uint64_t stop=channelEnd<next?channelEnd:next;
                const uint32_t length=uint32_t(stop-cursor);
                auto segment=value[offset];
                const float scale=gain*inv;
                float bias=channelBias;
                const bool safe=gain<0x1p48f && gain> -0x1p48f;
                if(foldAll && safe)bias-=(shift+mean)*scale;
                else {
                    Adds(segment,segment,-shift,length);PipeBarrier<PIPE_V>();
                    if(foldShifted && safe)bias-=mean*scale;
                    else {Adds(segment,segment,-mean,length);PipeBarrier<PIPE_V>();}
                }
                if(!safe) {
                    Muls(segment,segment,inv,length);PipeBarrier<PIPE_V>();
                    Muls(segment,segment,gain,length);PipeBarrier<PIPE_V>();
                } else {Muls(segment,segment,scale,length);PipeBarrier<PIPE_V>();}
                Adds(segment,segment,bias,length);PipeBarrier<PIPE_V>();
                offset+=length;cursor=stop;
                if(cursor==channelEnd && cursor<end) {
                    ++channel;channelEnd+=t.spatial;
                    gain=g.GetValue(channel-parameterBase);channelBias=b.GetValue(channel-parameterBase);
                }
            }

            if constexpr(!fp32)Cast(input,value,RoundMode::CAST_RINT,n);
            Fence<HardEvent::V_MTE3>();Store(y[base+pos],input,n);
            SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));pending|=1U<<slot;
            pos=next;n=nextCount;
        }
        if(pending&1)WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        if(pending&2)WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        Fence<HardEvent::MTE3_V>();Fence<HardEvent::V_MTE2>();
    }






    __aicore__ inline void OutputChannelStreamOptimized(uint64_t base,uint64_t begin,uint64_t end,
        float shift,float mean,float inv) {
        uint32_t channel=uint32_t(begin/t.spatial),iteration=0,pending=0;
        uint64_t channelEnd=uint64_t(channel+1)*t.spatial;
        float gain=g.GetValue(channel-parameterBase),channelBias=b.GetValue(channel-parameterBase);
        const float shiftCondition=(shift<0.0f?-shift:shift)*inv;
        const float meanCondition=(mean<0.0f?-mean:mean)*inv;
        const bool foldAll=shiftCondition<16.0f,foldShifted=meanCondition<16.0f;
        uint32_t n=Count(end-begin);
        Load(raw,x[base+begin],n);SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for(uint64_t pos=begin;pos<end;++iteration) {
            const uint32_t slot=iteration&1;
            auto input=raw[slot*t.tile];
            auto value=slot?work:z;
            if constexpr(compact)value=z;
            if constexpr(fp32)value=input;
            WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
            if constexpr(!fp32) {Cast(value,input,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();}

            const uint64_t next=pos+n;
            uint32_t nextCount=0;
            if(next<end) {
                const uint32_t nextSlot=1-slot;
                if(pending&(1U<<nextSlot)) {
                    WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(nextSlot));
                    pending&=~(1U<<nextSlot);
                }
                nextCount=Count(end-next);
                Load(raw[nextSlot*t.tile],x[base+next],nextCount);
                SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(nextSlot));
            }

            uint32_t offset=0;
            for(uint64_t cursor=pos;cursor<next;) {
                const uint64_t stop=channelEnd<next?channelEnd:next;
                const uint32_t length=uint32_t(stop-cursor);
                auto segment=value[offset];
                const float scale=gain*inv;
                float bias=channelBias;
                const bool safe=gain<0x1p48f && gain> -0x1p48f;
                set_mask_count();set_vector_mask(0,length);
                if(foldAll && safe)bias-=(shift+mean)*scale;
                else {
                    Adds<float,false>(segment,segment,-shift,MASK_PLACEHOLDER,1,{1,1,8,8});
                    PipeBarrier<PIPE_V>();
                    if(foldShifted && safe)bias-=mean*scale;
                    else {
                        Adds<float,false>(segment,segment,-mean,MASK_PLACEHOLDER,1,{1,1,8,8});
                        PipeBarrier<PIPE_V>();
                    }
                }
                if(!safe) {
                    Muls<float,false>(segment,segment,inv,MASK_PLACEHOLDER,1,{1,1,8,8});
                    PipeBarrier<PIPE_V>();
                    Muls<float,false>(segment,segment,gain,MASK_PLACEHOLDER,1,{1,1,8,8});
                    PipeBarrier<PIPE_V>();
                } else {
                    Muls<float,false>(segment,segment,scale,MASK_PLACEHOLDER,1,{1,1,8,8});
                    PipeBarrier<PIPE_V>();
                }
                Adds<float,false>(segment,segment,bias,MASK_PLACEHOLDER,1,{1,1,8,8});
                offset+=length;cursor=stop;
                if(cursor==channelEnd && cursor<end) {
                    ++channel;channelEnd+=t.spatial;
                    gain=g.GetValue(channel-parameterBase);channelBias=b.GetValue(channel-parameterBase);
                }
            }

            set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));
            if constexpr(!fp32) {
                PipeBarrier<PIPE_V>();
                Cast(input,value,RoundMode::CAST_RINT,n);
            }
            Fence<HardEvent::V_MTE3>();Store(y[base+pos],input,n);
            SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));pending|=1U<<slot;
            pos=next;n=nextCount;
        }
        if(pending&1)WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        if(pending&2)WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        Fence<HardEvent::MTE3_V>();Fence<HardEvent::V_MTE2>();
    }

    __aicore__ inline void OutputChannelBatch(uint64_t base,float shift,float mean,float inv) {
        const uint32_t s=t.spatial,pitch=(s+15)/16*16,capacity=17408/pitch;
        const uint32_t width=capacity*pitch;
        LocalTensor<float> batchValues(TPosition::VECCALC,width*6,width);
        LocalTensor<float> batchParameters(TPosition::VECCALC,180224,2048);
        uint32_t pending=0,iteration=0;
        uint32_t nr=t.channelsPerGroup<capacity?t.channelsPerGroup:capacity;
        DataCopyPad(raw,x[base],DataCopyExtParams{uint16_t(nr),s*2,0,0,0},
                    DataCopyPadExtParams<T>{false,0,0,0});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        const bool foldAll=(shift<0?-shift:shift)*inv<16.0f;
        const bool foldMean=(mean<0?-mean:mean)*inv<16.0f;
        const uint32_t parameterPitch=(t.channelsPerGroup+63)/64*64;
        const bool fast=foldAll && parameterPitch*2+128<=t.tile/8 &&
            GammaCanFuse(g,batchParameters,batchParameters[parameterPitch*2],batchParameters[parameterPitch*2+64],t.channelsPerGroup);
        if(fast) {
            Muls(batchParameters,g,inv,t.channelsPerGroup);PipeBarrier<PIPE_V>();
            Muls(batchParameters[parameterPitch],batchParameters,shift+mean,t.channelsPerGroup);PipeBarrier<PIPE_V>();
            Sub(batchParameters[parameterPitch],b,batchParameters[parameterPitch],t.channelsPerGroup);PipeBarrier<PIPE_V>();
            Fence<HardEvent::V_S>();
        }
        for(uint32_t c=0;c<t.channelsPerGroup;++iteration) {
            float scales[6],biases[6];
            if(fast && capacity<=6) {
                #pragma unroll
                for(uint32_t r=0;r<6;++r)if(r<nr) {
                    scales[r]=batchParameters.GetValue(c+r);
                    biases[r]=batchParameters.GetValue(parameterPitch+c+r);
                }
            }
            uint32_t slot=iteration%3;
            auto input=raw[slot*width];
            WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
            Cast(batchValues,input,RoundMode::CAST_NONE,nr*pitch);PipeBarrier<PIPE_V>();
            uint32_t next=c+nr,nextCount=0;
            if(next<t.channelsPerGroup) {
                uint32_t ns=(slot+1)%3;
                if(pending&(1U<<ns)) {
                    WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(ns));
                    pending&=~(1U<<ns);
                }
                nextCount=t.channelsPerGroup-next<capacity?t.channelsPerGroup-next:capacity;
                DataCopyPad(raw[ns*width],x[base+uint64_t(next)*s],
                            DataCopyExtParams{uint16_t(nextCount),s*2,0,0,0},DataCopyPadExtParams<T>{false,0,0,0});
                SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(ns));
            }
            set_mask_count();set_vector_mask(0,s);
            if(fast && capacity<=6) {
                #pragma unroll
                for(uint32_t r=0;r<6;++r)if(r<nr) {
                    auto v=batchValues[r*pitch];
                    Muls<float,false>(v,v,scales[r],MASK_PLACEHOLDER,1,{1,1,8,8});PipeBarrier<PIPE_V>();
                    Adds<float,false>(v,v,biases[r],MASK_PLACEHOLDER,1,{1,1,8,8});
                }
            } else
            for(uint32_t r=0;r<nr;++r) {
                auto v=batchValues[r*pitch];
                if(fast) {
                    Muls<float,false>(v,v,batchParameters.GetValue(c+r),MASK_PLACEHOLDER,1,{1,1,8,8});PipeBarrier<PIPE_V>();
                    Adds<float,false>(v,v,batchParameters.GetValue(parameterPitch+c+r),MASK_PLACEHOLDER,1,{1,1,8,8});
                    continue;
                }
                float gain=g.GetValue(c+r),scale=gain*inv,bias=b.GetValue(c+r);
                bool safe=gain<0x1p48f && gain> -0x1p48f;
                if(foldAll && safe)bias-=(shift+mean)*scale;
                else {
                    Adds<float,false>(v,v,-shift,MASK_PLACEHOLDER,1,{1,1,8,8});PipeBarrier<PIPE_V>();
                    if(foldMean && safe)bias-=mean*scale;
                    else {Adds<float,false>(v,v,-mean,MASK_PLACEHOLDER,1,{1,1,8,8});PipeBarrier<PIPE_V>();}
                }
                if(!safe) {Muls<float,false>(v,v,inv,MASK_PLACEHOLDER,1,{1,1,8,8});PipeBarrier<PIPE_V>();scale=gain;}
                Muls<float,false>(v,v,scale,MASK_PLACEHOLDER,1,{1,1,8,8});PipeBarrier<PIPE_V>();
                Adds<float,false>(v,v,bias,MASK_PLACEHOLDER,1,{1,1,8,8});
            }
            set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));PipeBarrier<PIPE_V>();
            Cast(input,batchValues,RoundMode::CAST_RINT,nr*pitch);
            Fence<HardEvent::V_MTE3>();
            DataCopyPad(y[base+uint64_t(c)*s],input,DataCopyExtParams{uint16_t(nr),s*2,0,0,0});
            SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));pending|=1U<<slot;
            c=next;nr=nextCount;
        }
        for(uint32_t slot=0;slot<3;++slot)if(pending&(1U<<slot))WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));
        Fence<HardEvent::MTE3_V>();Fence<HardEvent::V_MTE2>();
    }

__aicore__ inline void OutputRingChannels(uint64_t base,uint64_t begin,uint64_t end,float shift,float mean,float inv) {
        const uint32_t width=(uint32_t(t.spatial)<t.tile?uint32_t(t.spatial)+15:t.tile)/16*16;
        const uint32_t buffers=width*12<=t.tile*10?4:3;
        uint32_t channel=uint32_t(begin/t.spatial),iteration=0,pending=0;
        uint64_t channelEnd=uint64_t(channel+1)*t.spatial;
        uint32_t n=Count((channelEnd<end?channelEnd:end)-begin);
        float gain=g.GetValue(channel-parameterBase),channelBias=b.GetValue(channel-parameterBase);
        float shiftCondition=(shift<0.0f?-shift:shift)*inv;
        float meanCondition=(mean<0.0f?-mean:mean)*inv;
        bool foldAll=shiftCondition<16.0f,foldShifted=meanCondition<16.0f;
        Load(raw,x[base+begin],n);SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for(uint64_t pos=begin;pos<end;++iteration) {
            uint32_t slot=iteration%buffers;
            auto input=raw[slot*width];
            LocalTensor<float> value(TPosition::VECCALC,2*buffers*width,width);
            WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
            if constexpr(!fp32) {Cast(value,input,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();}
            uint64_t next=pos+n;uint32_t nextCount=0;
            if(next<end) {
                uint32_t nextSlot=(slot+1)%buffers;
                if(pending&(1U<<nextSlot)) {
                    WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(nextSlot));
                    pending&=~(1U<<nextSlot);
                }
                uint64_t boundary=next==channelEnd?channelEnd+t.spatial:channelEnd;
                nextCount=Count((boundary<end?boundary:end)-next);
                Load(raw[nextSlot*width],x[base+next],nextCount);
                SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(nextSlot));
            }
            float gv=gain,scale=gv*inv,bias=channelBias;
            bool safe=gv<0x1p48f && gv> -0x1p48f;
            if(foldAll && safe)bias-=(shift+mean)*scale;
            else {
                Adds(value,value,-shift,n);PipeBarrier<PIPE_V>();
                if(foldShifted && safe)bias-=mean*scale;
                else {Adds(value,value,-mean,n);PipeBarrier<PIPE_V>();}
            }
            if(!safe) {Muls(value,value,inv,n);PipeBarrier<PIPE_V>();scale=gv;}
            Muls(value,value,scale,n);PipeBarrier<PIPE_V>();
            Adds(value,value,bias,n);PipeBarrier<PIPE_V>();
            if constexpr(!fp32)Cast(input,value,RoundMode::CAST_RINT,n);
            Fence<HardEvent::V_MTE3>();Store(y[base+pos],input,n);
            SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));pending|=1U<<slot;
            pos=next;n=nextCount;
            if(pos==channelEnd && pos<end) {
                ++channel;channelEnd+=t.spatial;
                gain=g.GetValue(channel-parameterBase);channelBias=b.GetValue(channel-parameterBase);
            }
        }
        for(uint32_t slot=0;slot<buffers;++slot)if(pending&(1U<<slot))WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));
        Fence<HardEvent::MTE3_V>();Fence<HardEvent::V_MTE2>();
    }






    __aicore__ inline void OutputRing(uint64_t base,uint64_t begin,uint64_t end,
        float shift,float mean,float inv) {
        constexpr uint32_t buffers=fp32?3:4;
        const uint32_t width=t.tile<16128?t.tile:16128;
        uint32_t channel=uint32_t(begin/t.spatial),iteration=0,pending=0;
        uint64_t channelEnd=uint64_t(channel+1)*t.spatial;
        float gain=g.GetValue(channel-parameterBase),channelBias=b.GetValue(channel-parameterBase);
        const float shiftCondition=(shift<0.0f?-shift:shift)*inv;
        const float meanCondition=(mean<0.0f?-mean:mean)*inv;
        const bool foldAll=shiftCondition<16.0f,foldShifted=meanCondition<16.0f;
        uint32_t n=(end-begin<width?uint32_t(end-begin):width);
        Load(raw,x[base+begin],n);SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for(uint64_t pos=begin;pos<end;++iteration) {
            const uint32_t slot=iteration%buffers;
            auto input=raw[slot*width];
            LocalTensor<float> value(TPosition::VECCALC,width*8,width);
            if constexpr(fp32)value=input;
            WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
            if constexpr(!fp32) {Cast(value,input,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();}

            const uint64_t next=pos+n;
            uint32_t nextCount=0;
            if(next<end) {
                const uint32_t nextSlot=(slot+1)%buffers;
                if(pending&(1U<<nextSlot)) {
                    WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(nextSlot));
                    pending&=~(1U<<nextSlot);
                }
                nextCount=(end-next<width?uint32_t(end-next):width);
                Load(raw[nextSlot*width],x[base+next],nextCount);
                SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(nextSlot));
            }

            uint32_t offset=0;
            for(uint64_t cursor=pos;cursor<next;) {
                const uint64_t stop=channelEnd<next?channelEnd:next;
                const uint32_t length=uint32_t(stop-cursor);
                auto segment=value[offset];
                const float scale=gain*inv;
                float bias=channelBias;
                const bool safe=gain<0x1p48f && gain> -0x1p48f;
                set_mask_count();set_vector_mask(0,length);
                if(foldAll && safe)bias-=(shift+mean)*scale;
                else {
                    Adds<float,false>(segment,segment,-shift,MASK_PLACEHOLDER,1,{1,1,8,8});
                    PipeBarrier<PIPE_V>();
                    if(foldShifted && safe)bias-=mean*scale;
                    else {
                        Adds<float,false>(segment,segment,-mean,MASK_PLACEHOLDER,1,{1,1,8,8});
                        PipeBarrier<PIPE_V>();
                    }
                }
                if(!safe) {
                    Muls<float,false>(segment,segment,inv,MASK_PLACEHOLDER,1,{1,1,8,8});
                    PipeBarrier<PIPE_V>();
                    Muls<float,false>(segment,segment,gain,MASK_PLACEHOLDER,1,{1,1,8,8});
                    PipeBarrier<PIPE_V>();
                } else {
                    Muls<float,false>(segment,segment,scale,MASK_PLACEHOLDER,1,{1,1,8,8});
                    PipeBarrier<PIPE_V>();
                }
                Adds<float,false>(segment,segment,bias,MASK_PLACEHOLDER,1,{1,1,8,8});
                offset+=length;cursor=stop;
                if(cursor==channelEnd && cursor<end) {
                    ++channel;channelEnd+=t.spatial;
                    gain=g.GetValue(channel-parameterBase);channelBias=b.GetValue(channel-parameterBase);
                }
            }

            set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));
            if constexpr(!fp32) {
                PipeBarrier<PIPE_V>();
                Cast(input,value,RoundMode::CAST_RINT,n);
            }
            Fence<HardEvent::V_MTE3>();Store(y[base+pos],input,n);
            SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));pending|=1U<<slot;
            pos=next;n=nextCount;
        }
        for(uint32_t slot=0;slot<buffers;++slot)if(pending&(1U<<slot))WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));
        Fence<HardEvent::MTE3_V>();Fence<HardEvent::V_MTE2>();
    }

template<bool UseFma> __aicore__ inline void PrepareWideAffine(uint32_t channel,float shift,float mean,float inv,
        bool foldAll,bool foldShifted,float& scale,float& bias,bool& subtractShift,
        bool& subtractMean,bool& separateInv) {
        float gain=g.GetValue(channel-parameterBase);
        scale=gain*inv;bias=b.GetValue(channel-parameterBase);
        bool safe=gain<0x1p48f && gain> -0x1p48f;
        subtractShift=!(foldAll && safe);
        subtractMean=subtractShift && !(foldShifted && safe);
        separateInv=!safe;
        if(!subtractShift)bias-=(shift+mean)*scale;
        else if(!subtractMean)bias-=mean*scale;
        if(separateInv)scale=gain;
        if constexpr(UseFma) if(!separateInv) {
            Duplicate(partialMean,scale,8);
            Duplicate(partialMean[8],bias,8);PipeBarrier<PIPE_V>();
        }
    }

    template<bool UseFma> __aicore__ inline void OutputWideForwardCandidate(uint64_t base,uint64_t begin,uint64_t end,
        float shift,float mean,float inv) {
        uint32_t channel=uint32_t(begin/t.spatial),iteration=0,pending=0;
        uint64_t channelEnd=uint64_t(channel+1)*t.spatial;
        uint32_t n=Count((channelEnd<end?channelEnd:end)-begin);
        float shiftCondition=(shift<0.0f?-shift:shift)*inv;
        float meanCondition=(mean<0.0f?-mean:mean)*inv;
        bool foldAll=shiftCondition<16.0f,foldShifted=meanCondition<16.0f;
        float scale,bias;bool subtractShift,subtractMean,separateInv;
        PrepareWideAffine<UseFma>(channel,shift,mean,inv,foldAll,foldShifted,
                          scale,bias,subtractShift,subtractMean,separateInv);
        Load(raw,x[base+begin],n);SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for(uint64_t pos=begin;pos<end;++iteration) {
            uint32_t slot=iteration&1;
            auto value=raw[slot*t.tile];
            WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
            uint64_t next=pos+n;uint32_t nextCount=0;
            if(next<end) {
                uint32_t nextSlot=1-slot;
                if(pending&(1U<<nextSlot)) {
                    WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(nextSlot));
                    pending&=~(1U<<nextSlot);
                }
                uint64_t boundary=next==channelEnd?channelEnd+t.spatial:channelEnd;
                nextCount=Count((boundary<end?boundary:end)-next);
                Load(raw[nextSlot*t.tile],x[base+next],nextCount);
                SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(nextSlot));
            }
            if(subtractShift) {Adds(value,value,-shift,n);PipeBarrier<PIPE_V>();}
            if(subtractMean) {Adds(value,value,-mean,n);PipeBarrier<PIPE_V>();}
            if(separateInv) {Muls(value,value,inv,n);PipeBarrier<PIPE_V>();}
            if(UseFma && !separateInv) {
                set_mask_count();set_vector_mask(0,n);
                FusedMulAdd<float,false>(value,partialMean,partialMean[8],
                    MASK_PLACEHOLDER,1,{1,0,0,8,0,0});PipeBarrier<PIPE_V>();
                set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));
            } else {
                Muls(value,value,scale,n);PipeBarrier<PIPE_V>();
                Adds(value,value,bias,n);PipeBarrier<PIPE_V>();
            }
            Fence<HardEvent::V_MTE3>();Store(y[base+pos],value,n);
            SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));pending|=1U<<slot;
            pos=next;n=nextCount;
            if(pos==channelEnd && pos<end) {
                ++channel;channelEnd+=t.spatial;
                PrepareWideAffine<UseFma>(channel,shift,mean,inv,foldAll,foldShifted,
                                  scale,bias,subtractShift,subtractMean,separateInv);
            }
        }
        if(pending&1)WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        if(pending&2)WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        Fence<HardEvent::MTE3_V>();Fence<HardEvent::V_MTE2>();
    }




    template<bool UseFma> __aicore__ inline void OutputWideReverseCandidate(uint64_t base,uint64_t begin,uint64_t end,
        float shift,float mean,float inv) {
        uint32_t channel=uint32_t((end-1)/t.spatial),iteration=0,pending=0;
        uint64_t channelBegin=uint64_t(channel)*t.spatial;
        uint32_t n=Count(end-(channelBegin>begin?channelBegin:begin));
        float shiftCondition=(shift<0.0f?-shift:shift)*inv;
        float meanCondition=(mean<0.0f?-mean:mean)*inv;
        bool foldAll=shiftCondition<16.0f,foldShifted=meanCondition<16.0f;
        float scale,bias;bool subtractShift,subtractMean,separateInv;
        PrepareWideAffine<UseFma>(channel,shift,mean,inv,foldAll,foldShifted,
                          scale,bias,subtractShift,subtractMean,separateInv);
        Load(raw,x[base+end-n],n);SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for(uint64_t cursor=end;cursor>begin;++iteration) {
            uint32_t slot=iteration&1;
            auto value=raw[slot*t.tile];
            uint64_t pos=cursor-n;
            WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
            uint32_t nextCount=0;
            if(pos>begin) {
                uint32_t nextSlot=1-slot;
                if(pending&(1U<<nextSlot)) {
                    WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(nextSlot));
                    pending&=~(1U<<nextSlot);
                }
                uint64_t boundary=pos==channelBegin?channelBegin-t.spatial:channelBegin;
                nextCount=Count(pos-(boundary>begin?boundary:begin));
                Load(raw[nextSlot*t.tile],x[base+pos-nextCount],nextCount);
                SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(nextSlot));
            }
            if(subtractShift) {Adds(value,value,-shift,n);PipeBarrier<PIPE_V>();}
            if(subtractMean) {Adds(value,value,-mean,n);PipeBarrier<PIPE_V>();}
            if(separateInv) {Muls(value,value,inv,n);PipeBarrier<PIPE_V>();}
            if(UseFma && !separateInv) {
                set_mask_count();set_vector_mask(0,n);
                FusedMulAdd<float,false>(value,partialMean,partialMean[8],
                    MASK_PLACEHOLDER,1,{1,0,0,8,0,0});PipeBarrier<PIPE_V>();
                set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));
            } else {
                Muls(value,value,scale,n);PipeBarrier<PIPE_V>();
                Adds(value,value,bias,n);PipeBarrier<PIPE_V>();
            }
            Fence<HardEvent::V_MTE3>();Store(y[base+pos],value,n);
            SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));pending|=1U<<slot;
            cursor=pos;n=nextCount;
            if(cursor==channelBegin && cursor>begin) {
                --channel;channelBegin-=t.spatial;
                PrepareWideAffine<UseFma>(channel,shift,mean,inv,foldAll,foldShifted,
                                  scale,bias,subtractShift,subtractMean,separateInv);
            }
        }
        if(pending&1)WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        if(pending&2)WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        Fence<HardEvent::MTE3_V>();Fence<HardEvent::V_MTE2>();
    }

    __aicore__ inline void OutputWideCandidate(uint64_t base,uint64_t begin,uint64_t end,
        float shift,float mean,float inv) {
#if defined(GN_WIDE_PROBE) && GN_WIDE_PROBE != 0


        switch(t.flags>>28) {
        case 0:OutputStreamCursor(base,begin,end,shift,mean,inv);break;
        case 1:OutputWideForwardCandidate<false>(base,begin,end,shift,mean,inv);break;
        case 2:OutputWideForwardCandidate<true>(base,begin,end,shift,mean,inv);break;
        case 3:OutputWideReverseCandidate<false>(base,begin,end,shift,mean,inv);break;
        default:OutputWideReverseCandidate<true>(base,begin,end,shift,mean,inv);break;
        }
#else
#if !defined(GN_WIDE_FMA) || GN_WIDE_FMA != 0
        constexpr bool useFma=true;
#else
        constexpr bool useFma=false;
#endif
#if defined(GN_WIDE_REVERSE) && GN_WIDE_REVERSE != 0
        OutputWideReverseCandidate<useFma>(base,begin,end,shift,mean,inv);
#else
        OutputWideForwardCandidate<useFma>(base,begin,end,shift,mean,inv);
#endif
#endif
    }

__aicore__ inline void OutputOwnedAffineCandidate(uint64_t base,uint64_t begin,uint64_t end,
        float shift,float mean,float inv) {
        const float shiftCondition=(shift<0.0f?-shift:shift)*inv;
        const float meanCondition=(mean<0.0f?-mean:mean)*inv;
        const bool foldAll=shiftCondition<16.0f,foldShifted=meanCondition<16.0f;
        uint32_t channel=uint32_t(begin/t.spatial);
        uint64_t boundary=uint64_t(channel+1)*t.spatial;
        for(uint64_t pos=begin;pos<end;++channel,boundary+=t.spatial) {
            const uint64_t stop=boundary<end?boundary:end;
            const uint32_t n=uint32_t(stop-pos);
            auto value=owned[uint32_t(pos-begin)];
            const float gain=g.GetValue(channel-parameterBase);
            const float channelBias=b.GetValue(channel-parameterBase);
            const bool safe=gain<0x1p48f && gain> -0x1p48f;
            if(!safe) {


                if(shift!=0.0f) {Adds(value,value,-shift,n);PipeBarrier<PIPE_V>();}
                if(mean!=0.0f) {Adds(value,value,-mean,n);PipeBarrier<PIPE_V>();}
                Muls(value,value,inv,n);PipeBarrier<PIPE_V>();
                Muls(value,value,gain,n);PipeBarrier<PIPE_V>();
                Adds(value,value,channelBias,n);PipeBarrier<PIPE_V>();
            } else {

                const float scale=gain*inv;
                float bias=channelBias;
                if(foldAll)bias-=(shift+mean)*scale;
                else {
                    Adds(value,value,-shift,n);PipeBarrier<PIPE_V>();
                    if(foldShifted)bias-=mean*scale;
                    else {Adds(value,value,-mean,n);PipeBarrier<PIPE_V>();}
                }
                Muls(value,value,scale,n);PipeBarrier<PIPE_V>();
                Adds(value,value,bias,n);PipeBarrier<PIPE_V>();
            }
            pos=stop;
        }
        Fence<HardEvent::V_MTE3>();
        Store(y[base+begin],owned,uint32_t(end-begin));
        Fence<HardEvent::MTE3_V>();Fence<HardEvent::MTE3_MTE2>();Fence<HardEvent::V_MTE2>();
    }

__aicore__ inline void ProcessTailWave() {
    const uint32_t block=GetBlockIdx(),workers=t.blocks;
    const uint32_t tail=t.totalGroups%workers,full=t.totalGroups-tail;


    ws.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    for(uint32_t row=block;row<full;row+=workers) {
        uint64_t base=uint64_t(row)*t.groupSize;
        LoadParameters((row%t.groups)*t.channelsPerGroup);
        float sum,square,shift=0.0f;
        if constexpr(fp32)CompactMoments(base,0,t.groupSize,shift,sum,square);
        else RawRange(base,0,t.groupSize,sum,square);
        float mean=sum*t.invGroupSize,second=square*t.invGroupSize;
        float variance=second-mean*mean;
        if(!(second<0x1.fffffep127f) || !(variance>=0.0f) ||
           (second>0.0f && variance<=second*0.0625f))
            StableWhole(base,shift,mean,variance);
        Fence<HardEvent::MTE2_S>();
        OutputStream(base,0,t.groupSize,shift,mean,1.0f/::sqrt(variance+t.epsilon));
    }

    const uint32_t owner=block/t.parts,part=block%t.parts;
    const bool active=owner<tail;
    const uint64_t units=t.groupSize/64;


    const uint64_t begin=units*part/t.parts*64;
    const uint64_t end=units*(part+1)/t.parts*64;
    const uint32_t row=full+owner;
    const uint64_t base=uint64_t(row)*t.groupSize;
    if(active) {
        LoadParameters((row%t.groups)*t.channelsPerGroup);
        float sum,square;RawRange(base,begin,end,sum,square);
        Fence<HardEvent::V_S>();
        work.SetValue(0,sum);work.SetValue(1,square);
        Fence<HardEvent::S_MTE3>();
        Store(ws[uint64_t(block)*16],work,2);
        Fence<HardEvent::MTE3_MTE2>();
    }


    PipeBarrier<PIPE_ALL>();SyncAll();
    if(active) {
        uint64_t firstSlot=uint64_t(owner)*t.parts*16;
        Load(work,ws[firstSlot],(t.parts-1)*16+2);
        Fence<HardEvent::MTE2_S>();
        float sum=0.0f,square=0.0f;
        for(uint32_t p=0;p<t.parts;++p) {
            sum+=work.GetValue(p*16);square+=work.GetValue(p*16+1);
        }
        float mean=sum*t.invGroupSize,second=square*t.invGroupSize;
        float variance=second-mean*mean,shift=0.0f;
        if(!(second<0x1.fffffep127f) || !(variance>=0.0f) ||
           (second>0.0f && variance<=second*0.0625f))
            StableWhole(base,shift,mean,variance);
        Fence<HardEvent::MTE2_S>();
        OutputStream(base,begin,end,shift,mean,1.0f/::sqrt(variance+t.epsilon));
    }
    PipeBarrier<PIPE_ALL>();
}

    __aicore__ inline void OutputStream(uint64_t base,uint64_t begin,uint64_t end,float shift,float mean,float inv) {
        if constexpr(!fp32 && compact) {
            if(begin==0 && end==t.groupSize && t.channelsPerGroup<=192 && t.spatial>=512 &&
               ((t.spatial+15)/16*16)*2<=t.tile) {
                OutputChannelBatch(base,shift,mean,inv);return;
            }
        }
        if constexpr(Mode==9 && fp32) if(t.channelsPerGroup<=192 && t.spatial%8192==0) {OutputRing(base,begin,end,shift,mean,inv);return;}
        if constexpr(compact && !fp32) if(t.spatial>t.tile/2 && t.spatial<t.tile) {OutputRingChannels(base,begin,end,shift,mean,inv);return;}
        bool channelStream=true;
#if defined(GN_CHANNEL_PROBE) && GN_CHANNEL_PROBE != 0
        channelStream=(t.flags&(1U<<25))!=0;
#endif


        if(channelStream && t.spatial>=2048 && t.spatial*3<=t.tile &&
           t.spatial*(2*sizeof(T))<32768 && t.spatial%8==0 && begin%8==0) {
#if defined(GN_CHANNEL_PROBE) && GN_CHANNEL_PROBE != 0
            if(t.flags&(1U<<24)) {OutputChannelStreamOptimized(base,begin,end,shift,mean,inv);return;}
#endif
            OutputChannelStreamCandidate(base,begin,end,shift,mean,inv);return;
        }
#if defined(GN_WIDE_PROBE) && GN_WIDE_PROBE != 0
        if constexpr(fp32 && compact) {
            if(t.groupSize>=uint64_t(t.tile)*4 && t.spatial>=t.tile) {
                OutputWideCandidate(base,begin,end,shift,mean,inv);return;
            }
        }
#else
        if constexpr(fp32 && compact) {
            if((t.flags&(1U<<20)) && begin==0 && end==t.groupSize) {
                OutputWideReverseCandidate<false>(base,begin,end,shift,mean,inv);return;
            }
        }
#endif
        bool cursor=true;
#if defined(GN_CURSOR_PROBE) && GN_CURSOR_PROBE != 0
        cursor=(t.flags&(1U<<26)) || (fp32 && t.groupSize>=uint64_t(t.tile)*4 && t.spatial>=t.tile);
#endif
        if(cursor && t.spatial>=64) {
            OutputStreamCursor(base,begin,end,shift,mean,inv);return;
        }
        uint32_t n=Segment(begin,end),iteration=0,pending=0;
        float shiftCondition=(shift<0.0f?-shift:shift)*inv;
        float meanCondition=(mean<0.0f?-mean:mean)*inv;
        bool foldAll=shiftCondition<16.0f,foldShifted=meanCondition<16.0f;
        Load(raw,x[base+begin],n); SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for(uint64_t pos=begin;pos<end;++iteration) {
            uint32_t slot=iteration&1;
            auto input=raw[slot*t.tile];
            auto value=slot?work:z;
            if constexpr(compact)value=z;
            if constexpr(fp32)value=input;
            WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
            if constexpr(!fp32) {Cast(value,input,RoundMode::CAST_NONE,n); PipeBarrier<PIPE_V>();}
            uint64_t next=pos+n; uint32_t nextCount=0;
            if(next<end) {
                uint32_t nextSlot=1-slot;
                if(pending&(1U<<nextSlot)) {
                    WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(nextSlot));
                    pending&=~(1U<<nextSlot);
                }
                nextCount=Segment(next,end);
                Load(raw[nextSlot*t.tile],x[base+next],nextCount);
                SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(nextSlot));
            }
            uint32_t c=pos/t.spatial;
            float gv=g.GetValue(c-parameterBase),scale=gv*inv,bias=b.GetValue(c-parameterBase);
            bool safe=gv<0x1p48f && gv> -0x1p48f;
            if(foldAll && safe)bias-=(shift+mean)*scale;
            else {
                Adds(value,value,-shift,n);PipeBarrier<PIPE_V>();
                if(foldShifted && safe)bias-=mean*scale;
                else {Adds(value,value,-mean,n);PipeBarrier<PIPE_V>();}
            }
            if(!safe) {Muls(value,value,inv,n);PipeBarrier<PIPE_V>();scale=gv;}
            Muls(value,value,scale,n);PipeBarrier<PIPE_V>();
            Adds(value,value,bias,n); PipeBarrier<PIPE_V>();
            if constexpr(!fp32)Cast(input,value,RoundMode::CAST_RINT,n);
            Fence<HardEvent::V_MTE3>(); Store(y[base+pos],input,n);
            SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot)); pending|=1U<<slot;
            pos=next; n=nextCount;
        }
        if(pending&1)WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        if(pending&2)WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        Fence<HardEvent::MTE3_V>(); Fence<HardEvent::V_MTE2>();
    }
    __aicore__ inline void LoadChannels(uint64_t base,uint32_t c,uint32_t nr,uint32_t slot,uint32_t pitch) {
        uint32_t gap=(pitch*sizeof(T)-(t.spatial*sizeof(T)+31)/32*32)/32;
        uint8_t right=(32/sizeof(T)-t.spatial%(32/sizeof(T)))%(32/sizeof(T));
        DataCopyPad(raw[slot*t.tile],x[base+uint64_t(c)*t.spatial],
                    DataCopyExtParams{uint16_t(nr),uint32_t(t.spatial*sizeof(T)),0,gap,0},
                    DataCopyPadExtParams<T>{true,0,right,T(0)});
    }
    template<bool Multiply> __aicore__ inline void ChannelAffine(LocalTensor<float> value,uint32_t c,uint32_t nr,uint32_t pitch) {
        auto param=Multiply?g:b;
        Brcb(meta,param[c],(nr+7)/8,{1,8});PipeBarrier<PIPE_V>();
        for(uint32_t first=0;first<nr;first+=128) {
            uint32_t rows=nr-first<128?nr-first:128;
            for(uint32_t off=0;off<t.spatial;off+=64) {
                uint32_t n=t.spatial-off<64?t.spatial-off:64,pos=first*pitch+off;
                BinaryRepeatParams rep{1,1,0,uint8_t(pitch/8),uint8_t(pitch/8),1};
                if constexpr(Multiply)Mul(value[pos],value[pos],meta[first*8],n,rows,rep);
                else Add(value[pos],value[pos],meta[first*8],n,rows,rep);
            }
        }
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void OutputChannels(uint64_t base,uint64_t begin,uint64_t end,float shift,float mean,float inv) {
        uint32_t first=((begin+t.spatial-1)/t.spatial+7)/8*8;
        uint64_t aligned=uint64_t(first)*t.spatial;
        if(aligned>=end) {OutputStream(base,begin,end,shift,mean,inv);return;}
        if(begin<aligned)OutputStream(base,begin,aligned,shift,mean,inv);
        uint32_t last=end/t.spatial;
        if(uint64_t(last)*t.spatial<end)OutputStream(base,uint64_t(last)*t.spatial,end,shift,mean,inv);
        if(first>=last)return;
        uint32_t pitch=(t.spatial+63)/64*64,capacity=t.tile/pitch/8*8;
        uint32_t gap=(pitch*sizeof(T)-(t.spatial*sizeof(T)+31)/32*32)/32;
        bool fuse=GammaCanFuse(g,work,work[t.tile-256],work[t.tile-64],t.channelsPerGroup);
        if(fuse) {Muls(g,g,inv,t.channelsPerGroup);PipeBarrier<PIPE_V>();}
        Fence<HardEvent::V_MTE2>();
        uint32_t nr=last-first<capacity?last-first:capacity,iteration=0,pending=0;
        LoadChannels(base,first,nr,0,pitch);SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for(uint32_t c=first;c<last;++iteration) {
            uint32_t slot=iteration&1,count=nr*pitch;
            auto input=raw[slot*t.tile];auto value=slot?work:z;
            if constexpr(fp32)value=input;
            WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
            if constexpr(!fp32) {Cast(value,input,RoundMode::CAST_NONE,count);PipeBarrier<PIPE_V>();}
            uint32_t next=c+nr,nextRows=0;
            if(next<last) {
                uint32_t other=1-slot;
                if(pending&(1U<<other)) {WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(other));pending&=~(1U<<other);}
                nextRows=last-next<capacity?last-next:capacity;
                LoadChannels(base,next,nextRows,other,pitch);SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(other));
            }
            if(shift!=0.0f) {Adds(value,value,-shift,count);PipeBarrier<PIPE_V>();}
            if(mean!=0.0f) {Adds(value,value,-mean,count);PipeBarrier<PIPE_V>();}
            if(!fuse) {Muls(value,value,inv,count);PipeBarrier<PIPE_V>();}
            ChannelAffine<true>(value,c,nr,pitch);ChannelAffine<false>(value,c,nr,pitch);
            if constexpr(!fp32)Cast(input,value,RoundMode::CAST_RINT,count);
            Fence<HardEvent::V_MTE3>();
            DataCopyPad(y[base+uint64_t(c)*t.spatial],input,
                        DataCopyExtParams{uint16_t(nr),uint32_t(t.spatial*sizeof(T)),gap,0,0});
            SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));pending|=1U<<slot;
            c=next;nr=nextRows;
        }
        if(pending&1)WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        if(pending&2)WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        Fence<HardEvent::MTE3_V>();Fence<HardEvent::V_MTE2>();
    }
    __aicore__ inline void OutputGather(uint64_t base,uint64_t begin,uint64_t end,float shift,float mean,float inv) {



        if constexpr(fp32) {
            if(t.spatial>1 && t.spatial<=32 && end>begin+uint64_t(t.tile) && GatherIndexCacheEnabled(t)) {
                const uint32_t spatial=uint32_t(t.spatial);
                const uint32_t stride=GatherIndexCacheStride(t.tile,spatial);
                if(stride) {
                    auto cachedIndices=raw[t.tile].template ReinterpretCast<uint32_t>();
                    const uint32_t phase=uint32_t(begin%t.spatial);
                    uint32_t parameterByteBase=uint32_t(begin/t.spatial-parameterBase)*4;
                    const uint32_t parameterByteStep=stride/spatial*4;
                    BuildGatherIndexTemplate(work,cachedIndices,phase,spatial,stride);
                    for(uint64_t off=begin;off<end;off+=stride) {
                        const uint32_t n=end-off<stride?uint32_t(end-off):stride;
                        Read(base+off,n);
                        if(shift!=0.0f) {Adds(z,z,-shift,n);PipeBarrier<PIPE_V>();}
                        if(mean!=0.0f) {Adds(z,z,-mean,n);PipeBarrier<PIPE_V>();}
                        Muls(z,z,inv,n);PipeBarrier<PIPE_V>();


                        Gather(work,g,cachedIndices,parameterByteBase,n);PipeBarrier<PIPE_V>();
                        Mul(z,z,work,n);PipeBarrier<PIPE_V>();
                        Gather(work,b,cachedIndices,parameterByteBase,n);PipeBarrier<PIPE_V>();
                        Add(z,z,work,n);PipeBarrier<PIPE_V>();
                        Write(base+off,z,n);Fence<HardEvent::V_MTE2>();
                        parameterByteBase+=parameterByteStep;
                    }
                    return;
                }
            }
        }
        auto indices=fp32?raw[t.tile].template ReinterpretCast<uint32_t>():raw.template ReinterpretCast<uint32_t>();
        for(uint64_t off=begin;off<end;off+=t.tile) {
            uint32_t n=Count(end-off);Read(base+off,n);
            if(shift!=0.0f) {Adds(z,z,-shift,n);PipeBarrier<PIPE_V>();}
            if(mean!=0.0f) {Adds(z,z,-mean,n);PipeBarrier<PIPE_V>();}
            Muls(z,z,inv,n);PipeBarrier<PIPE_V>();
            GatherAffine(z,work,indices,g,b,uint32_t(off-uint64_t(parameterBase)*t.spatial),uint32_t(t.spatial),n);
            Write(base+off,z,n);Fence<HardEvent::V_MTE2>();
        }
    }
    __aicore__ inline void OutputResidentGather(uint64_t base,float inv) {
        uint32_t chunk=t.tile/2/64*64;
        auto indices=fp32?work.template ReinterpretCast<uint32_t>():raw.template ReinterpretCast<uint32_t>();
        auto temp=fp32?work[chunk]:work;
        Muls(z,z,inv,uint32_t(t.groupSize));PipeBarrier<PIPE_V>();
        for(uint32_t off=0;off<t.groupSize;off+=chunk) {
            uint32_t n=t.groupSize-off<chunk?uint32_t(t.groupSize-off):chunk;
            GatherAffine(z[off],temp,indices,g,b,off,uint32_t(t.spatial),n);
        }
        Write(base,z,uint32_t(t.groupSize));Fence<HardEvent::V_MTE2>();
    }
    __aicore__ inline void Read(uint64_t off,uint32_t n) {
        Load(raw,x[off],n); Fence<HardEvent::MTE2_V>();
        if constexpr(fp32)z=raw;
        if constexpr(!fp32) { Cast(z,raw,RoundMode::CAST_NONE,n); PipeBarrier<PIPE_V>(); }
    }
    __aicore__ inline void OutputOwned(uint64_t base,uint32_t row,uint64_t begin,uint64_t end,float shift,float mean,float inv) {
        if constexpr(fp32) {
#if defined(GN_OWNED_PROBE) && GN_OWNED_PROBE != 0
            if((t.flags&(1U<<27)) && t.spatial>=2048) {
#else
            if(t.spatial>=2048) {
#endif
                OutputOwnedAffineCandidate(base,begin,end,shift,mean,inv);return;
            }
        }
        uint32_t n=end-begin;
        if(shift!=0.0f) {Adds(owned,owned,-shift,n);PipeBarrier<PIPE_V>();}
        if(mean!=0.0f) {Adds(owned,owned,-mean,n);PipeBarrier<PIPE_V>();}
        Muls(owned,owned,inv,n);PipeBarrier<PIPE_V>();
        if(t.spatial>1 && t.spatial%8!=0 && t.spatial<=64) {
            auto indices=raw.template ReinterpretCast<uint32_t>();
            uint32_t first=begin/t.spatial,offset=begin%t.spatial;
            GatherAffine(owned,work,indices,g[first-parameterBase],b[first-parameterBase],offset,uint32_t(t.spatial),n);
        } else if(t.spatial==1) {
            Mul(owned,owned,g,n);PipeBarrier<PIPE_V>();Add(owned,owned,b,n);PipeBarrier<PIPE_V>();
        } else {
        uint32_t first=(begin+t.spatial-1)/t.spatial,last=end/t.spatial;
        if(begin%t.spatial) {
            uint32_t c=begin/t.spatial,k=uint64_t(first)*t.spatial<end?uint64_t(first)*t.spatial-begin:end-begin;
            Muls(owned,owned,g.GetValue(c-parameterBase),k);PipeBarrier<PIPE_V>();Adds(owned,owned,b.GetValue(c-parameterBase),k);PipeBarrier<PIPE_V>();
        }
        if(last>first) {
            auto values=owned[uint32_t(uint64_t(first)*t.spatial-begin)];
            uint32_t rows=last-first;
            if(t.spatial<2048) {
                uint32_t c0=(row%t.groups)*t.channelsPerGroup+first,p=(rows+7)/8*8;
                auto params=raw.template ReinterpretCast<float>();
                Load(params,gamma[c0],rows);Load(params[p],beta[c0],rows);Fence<HardEvent::MTE2_V>();
                BatchBroadcast<1>(values,params,work,rows,uint32_t(t.spatial));
                BatchBroadcast<2>(values,params[p],work,rows,uint32_t(t.spatial));
            } else {
                BatchBroadcast<1>(values,g[first-parameterBase],work,rows,uint32_t(t.spatial));
                BatchBroadcast<2>(values,b[first-parameterBase],work,rows,uint32_t(t.spatial));
            }
        }
        uint64_t lastStart=uint64_t(last)*t.spatial;
        if(lastStart<end && lastStart>=begin) {
            auto values=owned[uint32_t(lastStart-begin)];uint32_t k=end-lastStart;
            Muls(values,values,g.GetValue(last-parameterBase),k);PipeBarrier<PIPE_V>();Adds(values,values,b.GetValue(last-parameterBase),k);PipeBarrier<PIPE_V>();
        }
        }
        if constexpr(fp32) {Fence<HardEvent::V_MTE3>();Store(y[base+begin],owned,n);Fence<HardEvent::MTE3_V>();}
        else {Cast(raw,owned,RoundMode::CAST_RINT,n);Fence<HardEvent::V_MTE3>();Store(y[base+begin],raw,n);Fence<HardEvent::MTE3_V>();}
        Fence<HardEvent::MTE3_MTE2>();Fence<HardEvent::V_MTE2>();
    }
    __aicore__ inline void Write(uint64_t off,LocalTensor<float> v,uint32_t n) {
        if constexpr(fp32) { Fence<HardEvent::V_MTE3>(); Store(y[off],v,n); }
        else { Cast(raw,v,RoundMode::CAST_RINT,n); Fence<HardEvent::V_MTE3>(); Store(y[off],raw,n); }
        Fence<HardEvent::MTE3_V>(); Fence<HardEvent::MTE3_MTE2>();
    }
public:
    __aicore__ inline void ProcessHalfTail() {
        uint32_t row=GetBlockIdx(),s=t.spatial,pitch=(s+15)/16*16,width=pitch*8,chunks=t.channelsPerGroup/8;
        uint64_t base=uint64_t(row)*t.groupSize;
        LocalTensor<half> values(TPosition::VECCALC,0,width*3);
        LocalTensor<float> acc(TPosition::VECCALC,width*6,pitch*4),v(TPosition::VECCALC,width*6,pitch*4);
        LocalTensor<float> temp(TPosition::VECCALC,188416,1024);
        LoadParameters(row%t.groups*t.channelsPerGroup);
        Duplicate(acc,0.0f,pitch*4);PipeBarrier<PIPE_V>();
        DataCopyPad(values,x[base],DataCopyExtParams{8,s*2,0,0,0},DataCopyPadExtParams<half>{false,0,0,0});SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for(uint32_t j=0;j<chunks;++j) {
            uint32_t slot=j%3;auto input=values[slot*width];WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
            if(j+1<chunks) {
                uint32_t next=(j+1)%3;DataCopyPad(values[next*width],x[base+uint64_t(j+1)*8*s],DataCopyExtParams{8,s*2,0,0,0},DataCopyPadExtParams<half>{false,0,0,0});SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(next));
            }
            if(s%16) {
                uint32_t begin=s/128*128,tail=s%128,end=pitch-begin;
                uint64_t low=tail>=64?0:~uint64_t(0)<<tail;
                uint64_t high=tail>=64?~uint64_t(0)<<(tail-64):~uint64_t(0);
                if(end<64)low&=(uint64_t(1)<<end)-1;
                if(end<=64)high=0;else if(end<128)high&=(uint64_t(1)<<(end-64))-1;
                uint64_t mask[2]={low,high};Duplicate(input[begin],half(0),mask,8,1,pitch/16);PipeBarrier<PIPE_V>();
            }
            for(uint32_t r=0;r<4;++r) {
                Axpy(acc,input[r*2*pitch],half(1.0f),2*pitch);MulAddDst(acc[2*pitch],input[r*2*pitch],input[r*2*pitch],2*pitch);PipeBarrier<PIPE_V>();
            }
            Fence<HardEvent::V_MTE2>();
        }
        float mean=Sum(acc,2*pitch)*t.invGroupSize,second=Sum(acc[2*pitch],2*pitch)*t.invGroupSize,variance=second-mean*mean,shift=0.0f;
        if(!(second<0x1.fffffep127f) || !(variance>=0.0f) || (second>0.0f && variance<=second*0.0625f)) {
            StableWhole(base,shift,mean,variance);OutputChannelBatch(base,shift,mean,1.0f/::sqrt(variance+t.epsilon));return;
        }
        float inv=1.0f/::sqrt(variance+t.epsilon);Fence<HardEvent::MTE2_S>();
        bool fast=GammaCanFuse(g,temp,temp[512],temp[576],t.channelsPerGroup);
        if(fast) {Muls(g,g,inv,t.channelsPerGroup);PipeBarrier<PIPE_V>();Muls(temp,g,mean,t.channelsPerGroup);PipeBarrier<PIPE_V>();Sub(b,b,temp,t.channelsPerGroup);Fence<HardEvent::V_S>();}
        uint32_t pending=0;
        for(uint32_t j=0;j<chunks;++j) {
            uint32_t slot=j%3,index=j<3?chunks-3+j:j-3;auto input=values[slot*width];
            if(j>=3)WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
            for(uint32_t halfBatch=0;halfBatch<2;++halfBatch) {
                Cast(v,input[halfBatch*4*pitch],RoundMode::CAST_NONE,4*pitch);PipeBarrier<PIPE_V>();
                for(uint32_t r=0;r<4;++r) {
                    uint32_t channel=index*8+halfBatch*4+r;auto z=v[r*pitch];
                    if(!fast) {Adds(z,z,-mean,s);PipeBarrier<PIPE_V>();Muls(z,z,inv,s);PipeBarrier<PIPE_V>();}
                    Muls(z,z,g.GetValue(channel),s);PipeBarrier<PIPE_V>();Adds(z,z,b.GetValue(channel),s);
                }
                PipeBarrier<PIPE_V>();Cast(input[halfBatch*4*pitch],v,RoundMode::CAST_RINT,4*pitch);PipeBarrier<PIPE_V>();
            }
            Fence<HardEvent::V_MTE3>();DataCopyPad(y[base+uint64_t(index)*8*s],input,DataCopyExtParams{8,s*2,0,0,0});SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));pending|=1U<<slot;
            if(j+3<chunks) {
                WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));pending&=~(1U<<slot);
                DataCopyPad(input,x[base+uint64_t(j)*8*s],DataCopyExtParams{8,s*2,0,0,0},DataCopyPadExtParams<half>{false,0,0,0});SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
            }
        }
        for(uint32_t slot=0;slot<3;++slot)if(pending&(1U<<slot))WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Init(GM_ADDR xp,GM_ADDR gp,GM_ADDR bp,GM_ADDR yp,const GroupNormTilingData* td,GM_ADDR wp=nullptr,GM_ADDR pp=nullptr) {
#ifdef GN_PROFILE
        profileStart=GetSystemCycle();profileLast=profileStart;profiling.SetGlobalBuffer((__gm__ uint64_t*)pp);
#endif
        t=*td;
        if constexpr(Mode<8) {
            t.resident=Mode>=2?Mode-1:0;
            if constexpr(Mode!=1)t.parts=1;
            if constexpr(Mode!=4 && Mode!=6)t.batchRows=1;
            if constexpr(Mode>=2)t.channelTile=0;
        }
        if constexpr(Mode==8 || Mode==9 || Mode==10 || Mode==13 || Mode==14 || Mode==18) {
            t.resident=0;t.batchRows=1;t.channelTile=0;
            if constexpr(Mode==9 || Mode==14)t.parts=1;
        }
        if constexpr(Mode==12) {t.resident=0;t.batchRows=1;}
        x.SetGlobalBuffer((__gm__ T*)xp); y.SetGlobalBuffer((__gm__ T*)yp);
        if constexpr(OutputBypass)y.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        gamma.SetGlobalBuffer((__gm__ float*)gp); beta.SetGlobalBuffer((__gm__ float*)bp);
        ws.SetGlobalBuffer((__gm__ float*)wp);
        uint32_t p=(t.channelsPerGroup*t.batchRows+7)/8*8;
        if constexpr(Mode==8 || Mode==10 || Mode==13 || Mode==12 || Parallel) {
            if(Mode==8 || Mode==10 || t.channelTile!=1) {
                uint64_t span=((t.groupSize+t.parts-1)/t.parts+63)/64*64;
                uint64_t channels=(span+t.spatial-1)/t.spatial+(t.spatial==1?0:1);
                if(channels>t.channelsPerGroup)channels=t.channelsPerGroup;
                p=(uint32_t(channels)+7)/8*8;
            }
        }
        if constexpr(Mode==3) {
            uint32_t parameterSpace=p*(t.groupSize<=256 && t.channelsPerGroup<=4?16:8);
            uint32_t workSize=t.tile>parameterSpace?t.tile:parameterSpace;
            uint32_t dataBytes=t.tile*4+workSize*4+(fp32?0:t.tile*2);
            LocalTensor<uint8_t> mem(TPosition::VECCALC,0,dataBytes+p*8);
            z=mem.ReinterpretCast<float>();work=z[t.tile];
            raw=mem[fp32?0:t.tile*4+workSize*4].template ReinterpretCast<T>();
            g=mem[dataBytes].template ReinterpretCast<float>();b=g[p];return;
        }
        if constexpr(compact) {
            LocalTensor<uint8_t> mem(TPosition::VECCALC,0,(Mode==13?t.tile*10:(p<=192?195072:t.tile*10))+p*8);
            raw=mem.template ReinterpretCast<T>();
            z=mem[fp32?0:t.tile*4].template ReinterpretCast<float>();
            work=mem[fp32?t.tile*4:0].template ReinterpretCast<float>();
            partialMean=mem[t.tile*8].template ReinterpretCast<float>();
            accumulated=mem[t.tile*8+t.tile/2].template ReinterpretCast<float>();
            g=mem[Mode==13?t.tile*10:(p<=192?195072:t.tile*10)].template ReinterpretCast<float>();b=g[p];
            return;
        }
        if(t.resident==5)p=t.tile;
        uint32_t bytes=t.resident?(fp32?8:10):12;
        uint32_t extra=t.channelTile==1?(t.tile/uint32_t((t.spatial+63)/64*64)/8*8)*32:
                       (t.resident==3 || t.resident==5)?2048:0;
        uint32_t accumBytes=!t.resident && (t.parts==1 || Mode==8 || Mode==12 || Parallel) && t.groupSize>=uint64_t(t.tile)*4?t.tile:0;
        uint32_t ownedBytes=(Mode==8 || Mode==10)?uint32_t(((t.groupSize+t.parts-1)/t.parts+63)/64*64)*4:0;
        LocalTensor<uint8_t> mem(TPosition::VECCALC,0,t.tile*bytes+p*8+extra+accumBytes+ownedBytes);
        z=mem.ReinterpretCast<float>(); work=z[t.tile];
        if constexpr(fp32)if(!t.resident)work=z[2*t.tile];
        raw=mem[fp32?0:t.tile*8].template ReinterpretCast<T>();
        g=mem[t.tile*bytes].template ReinterpretCast<float>(); b=g[p];
        meta=b[p];
        accumulated=mem[t.tile*bytes+p*8+extra].template ReinterpretCast<float>();
        owned=mem[t.tile*bytes+p*8+extra+accumBytes].template ReinterpretCast<float>();
    }
    __aicore__ inline void OutputChannelLookahead(uint64_t base,uint64_t nextBase,float shift,float mean,float inv,float& nextSum,float& nextSquare) {
        constexpr uint32_t width=8192,buffers=2,lanes=8192;
        const uint32_t pitch=(t.spatial+63)/64*64;
        LocalTensor<T> out(TPosition::VECCALC,0,buffers*pitch);
        LocalTensor<float> value(TPosition::VECCALC,pitch*4,pitch);
        LocalTensor<T> stat(TPosition::VECCALC,pitch*8,width*2);
        LocalTensor<float> sums(TPosition::VECCALC,pitch*8+width*4+256,lanes*2);
        auto squares=sums[lanes];
        Duplicate(sums,0.0f,lanes*2);PipeBarrier<PIPE_V>();
        Load(out,x[base],t.spatial);SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Load(stat,x[nextBase],width);SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
        uint32_t pending=0,iteration=0,statIteration=0;uint64_t statPos=0;
        float condition=(shift<0?-shift:shift)*inv;
        float meanCondition=(mean<0?-mean:mean)*inv;
        for(uint64_t pos=0;pos<t.groupSize;pos+=t.spatial,++iteration) {
            uint32_t n=t.spatial;
            uint32_t slot=iteration%buffers;
            auto input=out[slot*pitch];
            WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
            Cast(value,input,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();
            if(pos+n<t.groupSize) {
                uint32_t ns=(slot+1)%buffers;
                if(pending&(1U<<ns)) {WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(ns));pending&=~(1U<<ns);}
                Load(out[ns*pitch],x[base+pos+n],n);SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(ns));
            }
            uint32_t channel=uint32_t(pos/t.spatial);
            float gain=g.GetValue(channel),bias=b.GetValue(channel),scale=gain*inv;
            bool safe=gain<0x1p48f && gain> -0x1p48f;
            if(condition<16.0f && safe)bias-=(shift+mean)*scale;
            else {
                Adds(value,value,-shift,n);PipeBarrier<PIPE_V>();
                if(meanCondition<16.0f && safe)bias-=mean*scale;
                else {Adds(value,value,-mean,n);PipeBarrier<PIPE_V>();}
            }
            if(!safe) {Muls(value,value,inv,n);PipeBarrier<PIPE_V>();scale=gain;}
            Muls(value,value,scale,n);PipeBarrier<PIPE_V>();
            Adds(value,value,bias,n);PipeBarrier<PIPE_V>();
            Cast(input,value,RoundMode::CAST_RINT,n);
            Fence<HardEvent::V_MTE3>();Store(y[base+pos],input,n);
            SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));pending|=1U<<slot;
            while(statPos<pos+n && statPos<t.groupSize) {
                uint32_t sn=t.groupSize-statPos<width?uint32_t(t.groupSize-statPos):width;
                uint32_t ss=statIteration%2;
                WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(4+ss));
                if(statPos+sn<t.groupSize) {
                    uint32_t nc=t.groupSize-statPos-sn<width?uint32_t(t.groupSize-statPos-sn):width;
                    Load(stat[(1-ss)*width],x[nextBase+statPos+sn],nc);SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(5-ss));
                }
                auto sample=stat[ss*width];
                Cast(value,sample,RoundMode::CAST_NONE,sn);PipeBarrier<PIPE_V>();
                Add(sums,sums,value,sn);
                MulAddDst(squares,value,value,sn);PipeBarrier<PIPE_V>();
                Fence<HardEvent::V_MTE2>();statPos+=sn;++statIteration;
            }
        }
        nextSum=Sum(sums,lanes);nextSquare=Sum(squares,lanes);
        for(uint32_t slot=0;slot<buffers;++slot)if(pending&(1U<<slot))WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));
        Fence<HardEvent::MTE3_V>();Fence<HardEvent::V_MTE2>();
    }

    __aicore__ inline void OutputFp32Lookahead(uint64_t base,uint64_t nextBase,float shift,float mean,float inv,float& nextSum,float& nextSquare) {
        constexpr uint32_t width=8192,buffers=3;
        LocalTensor<T> out(TPosition::VECCALC,0,buffers*width);
        LocalTensor<float> value(TPosition::VECCALC,49152,width);
        LocalTensor<T> stat(TPosition::VECCALC,163840-65536,2*width);
        LocalTensor<float> sums(TPosition::VECCALC,163840,width/4);
        auto squares=sums[width/8];
        LocalTensor<float> partial(TPosition::VECCALC,172032,width/8);
        Duplicate(sums,0.0f,width/4);PipeBarrier<PIPE_V>();
        Load(out,x[base],width);SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Load(stat,x[nextBase],width);SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
        uint32_t pending=0,iteration=0;
        float condition=(shift<0?-shift:shift)*inv;
        float meanCondition=(mean<0?-mean:mean)*inv;
        for(uint64_t pos=0;pos<t.groupSize;pos+=width,++iteration) {
            uint32_t slot=iteration%buffers,ss=iteration%2;
            auto input=out[slot*width];
            WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
            value=input;
            if(pos+width<t.groupSize) {
                uint32_t ns=(slot+1)%buffers;
                if(pending&(1U<<ns)) {WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(ns));pending&=~(1U<<ns);}
                Load(out[ns*width],x[base+pos+width],width);SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(ns));
            }
            uint32_t channel=uint32_t(pos/t.spatial);
            float gain=g.GetValue(channel),bias=b.GetValue(channel),scale=gain*inv;
            bool safe=gain<0x1p48f && gain> -0x1p48f;
            if(condition<16.0f && safe)bias-=(shift+mean)*scale;
            else {
                Adds(value,value,-shift,width);PipeBarrier<PIPE_V>();
                if(meanCondition<16.0f && safe)bias-=mean*scale;
                else {Adds(value,value,-mean,width);PipeBarrier<PIPE_V>();}
            }
            if(!safe) {Muls(value,value,inv,width);PipeBarrier<PIPE_V>();scale=gain;}
            Muls(value,value,scale,width);PipeBarrier<PIPE_V>();
            Adds(value,value,bias,width);PipeBarrier<PIPE_V>();

            Fence<HardEvent::V_MTE3>();Store(y[base+pos],input,width);
            SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));pending|=1U<<slot;
            WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(4+ss));
            if(pos+width<t.groupSize) {
                Load(stat[(1-ss)*width],x[nextBase+pos+width],width);
                SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(5-ss));
            }
            auto sample=stat[ss*width];
            set_mask_count();set_vector_mask(0,width);
            BlockReduceSum<float,false>(partial,sample,1,MASK_PLACEHOLDER,1,1,8);PipeBarrier<PIPE_V>();
            Mul<float,false>(sample,sample,sample,MASK_PLACEHOLDER,1,{1,1,1,8,8,8});PipeBarrier<PIPE_V>();
            BlockReduceSum<float,false>(sample,sample,1,MASK_PLACEHOLDER,1,1,8);PipeBarrier<PIPE_V>();
            set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));
            Add(sums,sums,partial,width/8);Add(squares,squares,sample,width/8);PipeBarrier<PIPE_V>();
            Fence<HardEvent::V_MTE2>();
        }
        nextSum=Sum(sums,width/8);nextSquare=Sum(squares,width/8);
        for(uint32_t slot=0;slot<buffers;++slot)if(pending&(1U<<slot))WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));
        Fence<HardEvent::MTE3_V>();Fence<HardEvent::V_MTE2>();
    }

    __aicore__ inline void Process() {
        if constexpr(Mode==20) {RunPaddedRetained<T>(x,y,gamma,beta,t);return;}
        if constexpr(Mode==19) {RunPackedGroups<T>(x,y,gamma,beta,t);return;}
        if constexpr(Mode==18) {ProcessTailWave();return;}
        if constexpr(Mode==17) {
            RunShortPairs<T>(x,y,gamma,beta,t);
            return;
        }
        if constexpr(Mode==16) {RunShortPadded<T>(x,y,gamma,beta,t);return;}
        if constexpr(Mode==15) {RunShortFlat<T>(x,y,gamma,beta,t);return;}
        if constexpr(Mode==14) {ProcessBalanced();return;}
        if constexpr(Mode==11) {RunShortTiny<T>(x,y,gamma,beta,t);return;}
        if constexpr(Mode==7) {RunSingleton<T>(x,y,gamma,beta,t);return;}
        if constexpr(Mode==5) {RunRetained<T>(x,y,gamma,beta,t);return;}
        if constexpr(Mode==4) {RunBatch<T>(x,y,gamma,beta,z,work,g,b,meta,raw,t);return;}
        if constexpr(Mode==6) {RunBatch<T,true>(x,y,gamma,beta,z,work,g,b,meta,raw,t);return;}
        if constexpr(Mode==3) {
            if(t.tile<=64)RunShortPadded<T>(x,y,gamma,beta,t);
            else ProcessPadded();
            return;
        }
        if constexpr(Mode==99) {
        if constexpr(!Parallel)if(t.resident==6) {RunSingleton<T>(x,y,gamma,beta,t);return;}
        if constexpr(!Parallel)if(t.resident==4) {RunRetained<T>(x,y,gamma,beta,t);return;}
        if constexpr(!Parallel)if(t.resident==3) { RunBatch<T>(x,y,gamma,beta,z,work,g,b,meta,raw,t); return; }
        if constexpr(!Parallel)if(t.resident==5) { RunBatch<T,true>(x,y,gamma,beta,z,work,g,b,meta,raw,t); return; }
        if constexpr(!Parallel)if(t.resident==2) { ProcessPadded(); return; }
        }
        bool cachedMoments=false;float cachedSum=0.0f,cachedSquare=0.0f;
        const bool fp32Lookahead=Mode==9 && fp32 && t.channelsPerGroup<=192 && t.spatial%8192==0;
        const bool lookahead=fp32Lookahead || (Mode==9 && !fp32 && t.tile==16384 && t.groupSize%8==0 && t.channelsPerGroup<=192 && t.spatial>t.tile/2 && ((t.spatial+63)/64*64)*8+8192*12+256<=195072);
        for(uint32_t row=GetBlockIdx()/t.parts;row<t.totalGroups;row+=t.blocks/t.parts) {
#ifdef GN_PROFILE
            ProfileMark(0);
#endif
            uint64_t base=uint64_t(row)*t.groupSize;
            uint32_t c0=(row%t.groups)*t.channelsPerGroup;
            float mean=0.0f,sq=0.0f,shift=0.0f;
            bool moments=Parallel || (t.resident==0 || (t.resident==1 && t.spatial>1 && t.groupSize>=4096));
            bool shiftedMoments=false,parallelShifted=false;
            bool deferred=compact || (moments && !t.resident && t.groupSize>=uint64_t(t.tile)*4*(Parallel?t.parts:1));
            bool residentCentered=false;
            uint32_t lanes=t.tile/8;
            auto sumAcc=accumulated,squareAcc=accumulated[lanes];
            uint64_t count=0;
            uint64_t begin=0,end=t.groupSize;
            uint64_t ownedBegin=0,ownedEnd=t.groupSize;
            if constexpr(Mode==8 || Mode==10 || Mode==12 || Mode==13) {
                uint64_t span=((t.groupSize+t.parts-1)/t.parts+63)/64*64;
                ownedBegin=span*(GetBlockIdx()%t.parts);ownedEnd=ownedBegin+span<t.groupSize?ownedBegin+span:t.groupSize;
            }
            if constexpr(Parallel) {
                uint64_t span=((t.groupSize+t.parts-1)/t.parts+63)/64*64;
                begin=span*(GetBlockIdx()%t.parts);
                end=begin+span<t.groupSize?begin+span:t.groupSize;
            }
            if constexpr(Mode==8 || Mode==10) {
                if(t.spatial==1) {
                    Load(g,gamma[c0+uint32_t(ownedBegin)],uint32_t(ownedEnd-ownedBegin));
                    Load(b,beta[c0+uint32_t(ownedBegin)],uint32_t(ownedEnd-ownedBegin));
                } else {LoadOutputParameters(c0,ownedBegin,ownedEnd);}
            } else if constexpr(Mode==12 || Mode==13) {
                if(t.channelTile!=1)LoadOutputParameters(c0,ownedBegin,ownedEnd);
                else LoadParameters(c0);
            } else if constexpr(Parallel) {
                if(t.channelTile!=1)LoadOutputParameters(c0,begin,end);
                else LoadParameters(c0);
            } else {LoadParameters(c0);}
            if constexpr(Parallel) {
#if defined(GN_PARALLEL_FAST) && GN_PARALLEL_FAST == 0
                Read(base,1); Fence<HardEvent::MTE2_S>(); Fence<HardEvent::V_S>();
                shift=z.GetValue(0); Fence<HardEvent::V_MTE2>();
                parallelShifted=true;
#else
                parallelShifted=SelectParallelShiftCandidate(base,shift);
#endif
            }

            if(lookahead && cachedMoments) {mean=cachedSum;sq=cachedSquare;cachedMoments=false;} else {
            const bool mixedMoments=!fp32 && !Parallel && !t.resident &&
                (compact || t.groupSize>=uint64_t(t.tile)*4);
            if constexpr(fp32 && (Mode==9 || Mode==13)) {
                CompactMoments(base,begin,end,shift,mean,sq);
            } else {
            bool parallelHalf=false;
#if !defined(GN_PARALLEL_FAST) || GN_PARALLEL_FAST != 0
            parallelHalf=ParallelHalfMomentsCandidate(base,begin,end,parallelShifted,mean,sq);
#endif
            if(parallelHalf) {

            } else if(mixedMoments) {
                HalfRawRange(base,begin,end,mean,sq);
            } else {
            if(!t.resident) { Load(raw,x[base+begin],Count(end-begin)); SetFlag<HardEvent::MTE2_V>(EVENT_ID0); }
            if(deferred) {Duplicate(sumAcc,0.0f,lanes*2);PipeBarrier<PIPE_V>();}
            uint32_t statsIteration=0;
            for(uint64_t off=begin;off<end;off+=t.tile,++statsIteration) {
                uint32_t n=Count(end-off),slot=statsIteration&1;
                if(t.resident)Read(base+off,n);
                else {
                    WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
                    auto input=raw[slot*t.tile];
                    if constexpr(fp32)z=input;
                    else {Cast(z,input,RoundMode::CAST_NONE,n); PipeBarrier<PIPE_V>();}
                }
                if constexpr(!Parallel)if((!moments || (fp32 && !t.resident)) && off==0) {
                    Fence<HardEvent::MTE2_S>();Fence<HardEvent::V_S>();
                    float pivot=z.GetValue(0);
                    if(!moments)shift=pivot;
                    else {
                        float difference=pivot-z.GetValue(n-1);
                        float magnitude=pivot<0.0f?-pivot:pivot;
                        float spread=difference<0.0f?-difference:difference;


                        shiftedMoments=magnitude>4.0f*spread;
                        if(shiftedMoments)shift=pivot;
                    }
                }
                if(!t.resident && off+t.tile<end) {
                    Load(raw[(1-slot)*t.tile],x[base+off+t.tile],Count(end-off-t.tile));
                    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(1-slot));
                }
                if constexpr(Mode==8 || Mode==10) {
                    uint64_t lo=off>ownedBegin?off:ownedBegin,hi=off+n<ownedEnd?off+n:ownedEnd;
                    if(lo<hi) {Adds(owned[uint32_t(lo-ownedBegin)],z[uint32_t(lo-off)],0.0f,uint32_t(hi-lo));PipeBarrier<PIPE_V>();}
                }
                if(!moments || parallelShifted || shiftedMoments) {Adds(z,z,-shift,n); PipeBarrier<PIPE_V>();}
                if(moments) {
                    if(t.resident) {
                        uint32_t rounded=(n+7)/8*8;
                        if(n%8) {
                            uint32_t tail=n%64,pad=rounded%64;
                            uint64_t mask[2]={(pad?((uint64_t(1)<<pad)-1):uint64_t(-1))&~((uint64_t(1)<<tail)-1),0};
                            Duplicate(z[n/64*64],0.0f,mask,1,1,8);PipeBarrier<PIPE_V>();
                        }
                        mean+=RetainedSum(z,work,rounded);
                        Mul(work,z,z,rounded);PipeBarrier<PIPE_V>();sq+=Sum(work,rounded);
                    } else {
                    if constexpr(!compact) {Mul(work,z,z,n);PipeBarrier<PIPE_V>();}
                    if(deferred) {
                        uint32_t rounded=(n+7)/8*8;
                        if(n%8) {
                            uint32_t tail=n%64,pad=rounded%64;
                            uint64_t mask[2]={(pad?((uint64_t(1)<<pad)-1):uint64_t(-1))&~((uint64_t(1)<<tail)-1),0};
                            Duplicate(z[n/64*64],0.0f,mask,1,1,8);
                            if constexpr(!compact)Duplicate(work[n/64*64],0.0f,mask,1,1,8);
                            PipeBarrier<PIPE_V>();
                        }
                        set_mask_count();set_vector_mask(0,rounded);
                        if constexpr(compact) {
                            BlockReduceSum<float,false>(partialMean,z,1,MASK_PLACEHOLDER,1,1,8);PipeBarrier<PIPE_V>();
                            Mul<float,false>(z,z,z,MASK_PLACEHOLDER,1,{1,1,1,8,8,8});PipeBarrier<PIPE_V>();
                            BlockReduceSum<float,false>(z,z,1,MASK_PLACEHOLDER,1,1,8);PipeBarrier<PIPE_V>();
                            set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));
                            Add(sumAcc,sumAcc,partialMean,rounded/8);Add(squareAcc,squareAcc,z,rounded/8);PipeBarrier<PIPE_V>();
                        } else {
                        BlockReduceSum<float,false>(z,z,1,MASK_PLACEHOLDER,1,1,8);
                        BlockReduceSum<float,false>(work,work,1,MASK_PLACEHOLDER,1,1,8);PipeBarrier<PIPE_V>();
                        set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));
                        Add(sumAcc,sumAcc,z,rounded/8);Add(squareAcc,squareAcc,work,rounded/8);PipeBarrier<PIPE_V>();
                        }
                        if((statsIteration+1)%32==0 || off+n>=end) {
                            mean+=Sum(sumAcc,lanes);sq+=Sum(squareAcc,lanes);
                            Duplicate(sumAcc,0.0f,lanes*2);PipeBarrier<PIPE_V>();
                        }
                    } else {sq+=Sum(work,n);mean+=Sum(z,n);}
                    }
                } else {
                    Adds(work,z,0.0f,n); PipeBarrier<PIPE_V>();
                    float localMean=Sum(work,n)/float(int64_t(n));
                    Adds(z,z,-localMean,n); PipeBarrier<PIPE_V>();
                    Mul(work,z,z,n); PipeBarrier<PIPE_V>();
                    float localSq=Sum(work,n);
                    float delta=localMean-mean,ratio=float(int64_t(n))/float(int64_t(count+n));
                    if(count==0) {sq=localSq;mean=localMean;}
                    else {sq+=localSq+delta*delta*(float(int64_t(count))*ratio);mean+=delta*ratio;}
                    count+=n;
                }
                Fence<HardEvent::V_MTE2>();
            }
            }
            }
            }
#ifdef GN_PROFILE
            ProfileMark(1);
#endif
            if constexpr(Parallel) {
                count=end-begin;float reciprocal=1.0f/float(int64_t(count));
                mean*=reciprocal;
                float second=sq*reciprocal,localVariance=second-mean*mean;
                if(!(second<0x1.fffffep127f) || !(localVariance>=0.0f) || (second>0.0f && localVariance<=second*0.0625f)) {
                    mean=0.0f;sq=0.0f;count=0;
                    for(uint64_t off=begin;off<end;off+=t.tile) {
                        uint32_t n=Count(end-off);Read(base+off,n);
                        Adds(z,z,-shift,n);PipeBarrier<PIPE_V>();
                        Adds(work,z,0.0f,n);PipeBarrier<PIPE_V>();
                        float localMean=Sum(work,n)/float(int64_t(n));
                        Adds(z,z,-localMean,n);PipeBarrier<PIPE_V>();
                        Mul(work,z,z,n);PipeBarrier<PIPE_V>();float localSq=Sum(work,n);
                        float delta=localMean-mean,ratio=float(int64_t(n))/float(int64_t(count+n));
                        if(count==0) {sq=localSq;mean=localMean;}
                        else {sq+=localSq+delta*delta*(float(int64_t(count))*ratio);mean+=delta*ratio;}
                        count+=n;Fence<HardEvent::V_MTE2>();
                    }
                } else {
                    sq=localVariance*float(int64_t(count));
#if !defined(GN_PARALLEL_FAST) || GN_PARALLEL_FAST != 0
                    CenterParallelRawMeanCandidate(mean,shift,parallelShifted);
#endif
                }
                Merge(mean,sq,count,row);moments=false;
            }
#ifdef GN_PROFILE
            ProfileMark(2);
#endif
            float variance=sq*t.invGroupSize;
            if(moments) {
                mean*=t.invGroupSize;
                float second=variance;
                variance-=mean*mean;

                if(!(second<0x1.fffffep127f) || !(variance>=0.0f) || (second>0.0f && variance<=second*0.0625f)) {
                    if constexpr(fp32 && (Mode==13 || Mode==9)) {StableWholeScaled(base,shift,mean,variance);} else {
                    sq=0.0f;mean=0.0f;count=0;
                    for(uint64_t off=begin;off<end;off+=t.tile) {
                        uint32_t n=Count(end-off);if(!t.resident)Read(base+off,n);
                        if(off==begin) {Fence<HardEvent::MTE2_S>();Fence<HardEvent::V_S>();shift=z.GetValue(0);}
                        Adds(z,z,-shift,n); PipeBarrier<PIPE_V>();
                        Adds(work,z,0.0f,n);PipeBarrier<PIPE_V>();
                        float localMean=Sum(work,n)/float(int64_t(n));
                        Adds(z,z,-localMean,n);PipeBarrier<PIPE_V>();
                        Mul(work,z,z,n);PipeBarrier<PIPE_V>();float localSq=Sum(work,n);
                        float delta=localMean-mean,ratio=float(int64_t(n))/float(int64_t(count+n));
                        if(count==0) {sq=localSq;mean=localMean;}
                        else {sq+=localSq+delta*delta*(float(int64_t(count))*ratio);mean+=delta*ratio;}
                        count+=n;
                        Fence<HardEvent::V_MTE2>();
                    }
                    variance=sq*t.invGroupSize;
                    if(t.resident)residentCentered=true;
                    }
                }
            }
            float inv=1.0f/::sqrt(variance+t.epsilon);
            Fence<HardEvent::MTE2_S>();
#ifdef GN_PROFILE
            ProfileMark(3);
#endif
            if constexpr(Mode==8 || Mode==10) {OutputOwned(base,row,ownedBegin,ownedEnd,shift,mean,inv);continue;}
            if constexpr(Mode==12 || Mode==13) {begin=ownedBegin;end=ownedEnd;}
            if constexpr(Mode==9 && fp32) if(fp32Lookahead && row+t.blocks<t.totalGroups) {
                OutputFp32Lookahead(base,uint64_t(row+t.blocks)*t.groupSize,shift,mean,inv,cachedSum,cachedSquare);
                cachedMoments=true;continue;
            }
            if constexpr(Mode==9 && !fp32) if(lookahead && row+t.blocks<t.totalGroups) {
                OutputChannelLookahead(base,uint64_t(row+t.blocks)*t.groupSize,shift,mean,inv,cachedSum,cachedSquare);
                cachedMoments=true;continue;
            }
            if(!t.resident) {
                if(t.channelTile==2)OutputGather(base,begin,end,shift,mean,inv);
                else if(t.channelTile==1)OutputChannels(base,begin,end,shift,mean,inv);
                else OutputStream(base,begin,end,shift,mean,inv);
#ifdef GN_PROFILE
                ProfileMark(4);
#endif
                continue;
            }
            if(moments && !residentCentered) {Adds(z,z,-mean,uint32_t(t.groupSize));PipeBarrier<PIPE_V>();}
            if(t.spatial>1 && t.spatial<=32) {OutputResidentGather(base,inv);continue;}
            if(t.resident && t.spatial==1) {
                Muls(z,z,inv,t.channelsPerGroup); PipeBarrier<PIPE_V>();
                Mul(z,z,g,t.channelsPerGroup); PipeBarrier<PIPE_V>();
                Add(z,z,b,t.channelsPerGroup); PipeBarrier<PIPE_V>();
                Write(base,z,t.channelsPerGroup);
            } else for(uint32_t c=uint32_t(begin/t.spatial);c<t.channelsPerGroup && uint64_t(c)*t.spatial<end;++c) {
                float gv=g.GetValue(c),bv=b.GetValue(c);
                uint64_t start=uint64_t(c)*t.spatial;
                uint64_t lo=begin>start?begin-start:0;
                uint64_t hi=end-start<t.spatial?end-start:t.spatial;
                for(uint64_t off=lo;off<hi;off+=t.tile) {
                    uint32_t n=Count(hi-off);
                    uint64_t pos=uint64_t(c)*t.spatial+off;
                    auto v=z;
                    if(t.resident)v=z[uint32_t(pos)];
                    else {
                        Read(base+pos,n); Adds(z,z,-shift,n); PipeBarrier<PIPE_V>();
                        Adds(z,z,-mean,n); PipeBarrier<PIPE_V>();
                    }
                    if(gv<0x1p48f && gv> -0x1p48f) {Muls(v,v,gv*inv,n);PipeBarrier<PIPE_V>();}
                    else {Muls(v,v,inv,n);PipeBarrier<PIPE_V>();Muls(v,v,gv,n);PipeBarrier<PIPE_V>();}
                    Adds(v,v,bv,n); PipeBarrier<PIPE_V>();
                    if(!t.resident) { Write(base+pos,v,n); Fence<HardEvent::V_MTE2>(); }
                }
            }
            if(t.resident && t.spatial!=1)Write(base,z,uint32_t(t.groupSize));
            Fence<HardEvent::V_MTE2>();
        }
#ifdef GN_PROFILE
        ProfileFinish();
#endif
        PipeBarrier<PIPE_ALL>();
    }
};
__aicore__ inline void ScaledPairMoments(GlobalTensor<float> x,uint64_t base,const GroupNormTilingData& t,float& shift,float& mean,float& variance) {
    constexpr float scale=0x1p-100f;
    LocalTensor<float> value(TPosition::VECCALC,0,8192),work(TPosition::VECCALC,32768,8192);
    Load(value,x[base],1);Fence<HardEvent::MTE2_V>();Muls(value,value,scale,1);Fence<HardEvent::V_S>();
    shift=value.GetValue(0);Fence<HardEvent::V_MTE2>();
    mean=0.0f;float square=0.0f;uint64_t count=0;
    for(uint64_t off=0;off<t.groupSize;off+=8192) {
        uint32_t n=t.groupSize-off<8192?uint32_t(t.groupSize-off):8192;
        Load(value,x[base+off],n);Fence<HardEvent::MTE2_V>();
        Muls(value,value,scale,n);PipeBarrier<PIPE_V>();Adds(value,value,-shift,n);PipeBarrier<PIPE_V>();
        Adds(work,value,0.0f,n);PipeBarrier<PIPE_V>();
        float localMean=Sum(work,n)/float(int64_t(n));
        Adds(value,value,-localMean,n);PipeBarrier<PIPE_V>();Mul(work,value,value,n);PipeBarrier<PIPE_V>();
        float localSquare=Sum(work,n),delta=localMean-mean,ratio=float(int64_t(n))/float(int64_t(count+n));
        if(count==0) {square=localSquare;mean=localMean;}
        else {square+=localSquare+delta*delta*(float(int64_t(count))*ratio);mean+=delta*ratio;}
        count+=n;Fence<HardEvent::V_MTE2>();
    }
    variance=square*t.invGroupSize;
}

__aicore__ inline void WaitCubePairCohort(GlobalTensor<int32_t> flags,LocalTensor<int32_t> epoch,uint32_t block,int32_t value) {
    epoch.SetValue(0,value);Fence<HardEvent::S_MTE3>();DataCopy(flags[block*8],epoch,8);Fence<HardEvent::MTE3_MTE2>();
    for(;;) {
        DataCopy(epoch,flags[(block/4)*32],32);Fence<HardEvent::MTE2_S>();
        if(epoch.GetValue(0)>=value && epoch.GetValue(8)>=value && epoch.GetValue(16)>=value && epoch.GetValue(24)>=value)break;
    }
}
__aicore__ inline void CubePairLoadFloat(LocalTensor<float> raw,GlobalTensor<float> x,uint64_t base,uint32_t count,event_t event) {
    uint32_t padded=(count+4095)/4096*4096;
    if(count<padded){InitConstValue(raw[count],InitConstValueParams<float>{1,static_cast<uint16_t>((padded-count)/8),0,0.0f});PipeBarrier<PIPE_MTE2>();}
    DataCopy(raw,x[base],count);SetFlag<HardEvent::MTE2_MTE1>(event);
}
__aicore__ inline void CubePairMoments(GM_ADDR source,GM_ADDR workspace,const GroupNormTilingData& t) {
    SetHF32Mode(false);
    const uint32_t cohorts=t.blocks/4,block=GetBlockIdx();
    GlobalTensor<float> x;GlobalTensor<float> ws;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(source));ws.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));
    LocalTensor<float> raw(TPosition::A1,0,65536);
    LocalTensor<float> a(TPosition::A2,0,8192);
    LocalTensor<float> b(TPosition::B2,0,16384);
    LocalTensor<float> c(TPosition::CO1,0,512);
    InitConstValue(b[128],InitConstValueParams<float>{32,1,1,float(1)});InitConstValue(b[8320],InitConstValueParams<float>{32,1,1,float(1)});PipeBarrier<PIPE_ALL>();
    uint32_t produced=0;
    for(uint32_t row=block/2;row<t.totalGroups;row+=cohorts,++produced) {
        if(produced>=4)CrossCoreWaitFlag(1);
        uint64_t whole=uint64_t(row)*t.groupSize/8*8;
        uint32_t units=(uint64_t(row+1)*t.groupSize/8*8-whole)/8;
        uint32_t start=units*(block%2)/2,stop=units*(block%2+1)/2;
        uint64_t base=whole+uint64_t(start)*8;uint32_t length=(stop-start)*8,rawPending=0;
        CubePairLoadFloat(raw,x,base,length<32768?length:32768,EVENT_ID0);
        uint32_t matrixIndex=0,l0Pending=0;
        for(uint32_t off=0,iteration=0;off<length;off+=32768,++iteration) {
            uint32_t slot=iteration&1;event_t event=static_cast<event_t>(slot);
            WaitFlag<HardEvent::MTE2_MTE1>(event);
            if(off+32768<length) {
                uint32_t next=1-slot;
                if(rawPending&(1U<<next)) {WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(next));rawPending&=~(1U<<next);}
                uint32_t count=length-off-32768<32768?length-off-32768:32768;
                CubePairLoadFloat(raw[next*32768],x,base+off+32768,count,static_cast<event_t>(next));
            }
            uint32_t size=length-off<32768?length-off:32768;
            if(l0Pending&1) {WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);l0Pending&=~1U;}
            LoadData(a,raw[slot*32768],LoadData2DParams{0,32,1,0,0,false,0});
            LoadData(b,raw[slot*32768],LoadData2DParams{0,32,1,0,1,false,0});
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            for(uint32_t sub=0;sub<size;sub+=4096,++matrixIndex) {
                uint32_t buffer=(sub/4096)&1;event_t ready=static_cast<event_t>(buffer);
                WaitFlag<HardEvent::MTE1_M>(ready);
                if(sub+4096<size) {
                    uint32_t other=1-buffer;event_t free=static_cast<event_t>(other);
                    if(l0Pending&(1U<<other)) {WaitFlag<HardEvent::M_MTE1>(free);l0Pending&=~(1U<<other);}
                    LoadData(a[other*4096],raw[slot*32768+sub+4096],LoadData2DParams{0,32,1,0,0,false,0});
                    LoadData(b[other*8192],raw[slot*32768+sub+4096],LoadData2DParams{0,32,1,0,1,false,0});
                    SetFlag<HardEvent::MTE1_M>(free);
                } else {SetFlag<HardEvent::MTE1_MTE2>(event);rawPending|=1U<<slot;}
                PipeBarrier<PIPE_M>();
                MmadParams p;p.m=16;p.n=32;p.k=256;p.cmatrixInitVal=(matrixIndex==0);
                Mmad(c,a[buffer*4096],b[buffer*8192],p);
                SetFlag<HardEvent::M_MTE1>(ready);l0Pending|=1U<<buffer;
            }
        }
        if(l0Pending&1)WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        if(l0Pending&2)WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
        if(rawPending&1)WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        if(rawPending&2)WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
        FixpipeParamsV220 p;p.nSize=32;p.mSize=16;p.srcStride=16;p.dstStride=32;
        Fixpipe(ws[((produced%4)*(t.blocks/2)+block)*512],c,p);
        CrossCoreSetFlag<2,PIPE_FIX>(0);
        SetFlag<HardEvent::FIX_M>(EVENT_ID0);WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
    }
    for(uint32_t i=0;i<(produced<4?produced:4);++i)CrossCoreWaitFlag(1);
    PipeBarrier<PIPE_ALL>();
}

template<class T> __aicore__ inline bool RunLargePairFloat(GM_ADDR xp,GM_ADDR gp,GM_ADDR bp,GM_ADDR yp,GM_ADDR wp,const GroupNormTilingData& t) {
    const uint32_t block=GetBlockIdx(),part=block%4,cohorts=t.blocks/4,channels=t.groups*t.channelsPerGroup;
    constexpr uint32_t outTile=14352;
    GlobalTensor<float> x,y;GlobalTensor<float> gamma,beta,ws;
    x.SetGlobalBuffer((__gm__ float*)xp);y.SetGlobalBuffer((__gm__ float*)yp);
    gamma.SetGlobalBuffer((__gm__ float*)gp);beta.SetGlobalBuffer((__gm__ float*)bp);ws.SetGlobalBuffer((__gm__ float*)wp);
    LocalTensor<uint8_t> mem(TPosition::VECCALC,0,144384);
    auto out=mem.ReinterpretCast<float>();
    auto params=mem[115200].ReinterpretCast<float>();auto stats=mem[123136].ReinterpretCast<float>();auto tail=mem[127488].ReinterpretCast<float>();
    auto offsets=mem[127744].ReinterpretCast<uint32_t>();auto reduced=mem[128000].ReinterpretCast<float>();
    Load(params,gamma,channels);Load(params[channels],beta,channels);Fence<HardEvent::MTE2_S>();
    for(uint32_t p=0;p<2;++p)for(uint32_t j=0;j<16;++j){offsets.SetValue(p*32+j,(p*512+j*33)*4);offsets.SetValue(p*32+16+j,(p*512+j*32+16)*4);}
    Fence<HardEvent::S_V>();
    GlobalTensor<int32_t> flags;flags.SetGlobalBuffer((__gm__ int32_t*)wp+t.blocks*1024);
    auto epoch=mem[128256].ReinterpretCast<int32_t>();
    Duplicate(epoch,0,32);Fence<HardEvent::V_MTE3>();DataCopy(flags[block*8],epoch,8);
    CrossCoreSetFlag<0,PIPE_MTE3>(3);CrossCoreWaitFlag(3);
    const uint32_t firstChannel=t.channelsPerGroup*part/4,lastChannel=t.channelsPerGroup*(part+1)/4;
    const uint64_t begin=uint64_t(firstChannel)*t.spatial,end=uint64_t(lastChannel)*t.spatial;
    for(uint32_t row=block/4,wave=0;row<t.totalGroups;row+=cohorts,++wave) {
        const uint32_t firstSpan=uint32_t(t.spatial)<outTile?uint32_t(t.spatial):outTile;
        const uint32_t firstCount=end-begin<firstSpan?uint32_t(end-begin):firstSpan;
        Load(out,x[uint64_t(row)*t.groupSize+begin],firstCount);
        CrossCoreWaitFlag(0);
        WaitCubePairCohort(flags,epoch,block,int32_t(wave+1));
        if(wave)CrossCoreSetFlag<2,PIPE_MTE3>(1);
        Load(stats,ws[((wave%4)*(t.blocks/2)+block/4*2)*512],1024);Fence<HardEvent::MTE2_V>();
        Gather(reduced,stats,offsets,0,64);PipeBarrier<PIPE_V>();
        Add(reduced,reduced,reduced[32],32);PipeBarrier<PIPE_V>();
        WholeReduceSum(reduced[32],reduced,16,1,1,1,8);
        WholeReduceSum(reduced[40],reduced[16],16,1,1,1,8);Fence<HardEvent::V_S>();
        float square=reduced.GetValue(32),sum=reduced.GetValue(40);
        uint64_t base=uint64_t(row)*t.groupSize,aligned=base/8*8,last=(base+t.groupSize)/8*8;
        if(base>aligned) {
            uint32_t count=base-aligned;Load(tail,x[aligned],count);Fence<HardEvent::MTE2_V>();auto value=tail;Fence<HardEvent::V_S>();
            for(uint32_t j=0;j<count;++j) {float v=value.GetValue(j);sum-=v;square-=v*v;}
        }
        if(last<base+t.groupSize) {
            uint32_t count=base+t.groupSize-last;Load(tail,x[last],count);Fence<HardEvent::MTE2_V>();auto value=tail;Fence<HardEvent::V_S>();
            for(uint32_t j=0;j<count;++j) {float v=value.GetValue(j);sum+=v;square+=v*v;}
        }
        float mean=sum*t.invGroupSize,second=square*t.invGroupSize,variance=second-mean*mean,shift=0.0f,inputScale=1.0f;
        if(!(second<0x1.fffffep127f) || !(variance>=0.0f) || (second>0.0f && variance<=second*0.0625f)) {
            GroupNorm<float,false,9> stable;stable.Init(xp,gp,bp,yp,&t);stable.StableWhole(base,shift,mean,variance);PipeBarrier<PIPE_ALL>();
            if(!(variance<0x1.fffffep127f) || !(mean<0x1.fffffep127f && mean> -0x1.fffffep127f)) {
                inputScale=0x1p-100f;ScaledPairMoments(x,base,t,shift,mean,variance);PipeBarrier<PIPE_ALL>();
            }
            for(uint32_t p=0;p<2;++p)for(uint32_t j=0;j<16;++j){offsets.SetValue(p*32+j,(p*512+j*33)*4);offsets.SetValue(p*32+16+j,(p*512+j*32+16)*4);}
            Fence<HardEvent::S_V>();
            Load(out,x[base+begin],firstCount);
            Load(params,gamma,channels);Load(params[channels],beta,channels);Fence<HardEvent::MTE2_S>();
        }
        float inv=1.0f/::sqrt(variance+t.epsilon*inputScale*inputScale);
        uint32_t channel=firstChannel,index=0,pending=0;
        uint64_t pos=begin,channelEnd=uint64_t(channel+1)*t.spatial;
        const uint32_t span=uint32_t(t.spatial)<outTile?uint32_t(t.spatial):outTile;
        uint32_t n=end-begin<span?uint32_t(end-begin):span;
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        while(pos<end) {
            uint32_t slot=index&1;WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));auto input=out[slot*outTile];
            uint64_t next=pos+n;uint32_t nn=0;
            if(next<end) {
                uint32_t other=1-slot;
                if(pending&(1U<<other)) {WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(other));pending&=~(1U<<other);}
                uint64_t limit=next==channelEnd?channelEnd+t.spatial:channelEnd;nn=limit-next<outTile?uint32_t(limit-next):outTile;
                Load(out[other*outTile],x[base+next],nn);SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(other));
            }
            auto chunk=input;
            {
            auto value=chunk;uint32_t length=n;channel=uint32_t(pos/t.spatial);
            if(inputScale!=1.0f) {Muls(value,value,inputScale,length);PipeBarrier<PIPE_V>();}
            if(shift!=0.0f) {Adds(value,value,-shift,length);PipeBarrier<PIPE_V>();}
            uint32_t affine=(row%t.groups)*t.channelsPerGroup+channel;
            float gain=params.GetValue(affine),bias=params.GetValue(channels+affine),scale=gain*inv;
            if(gain<0x1p48f && gain> -0x1p48f) {
                if((mean<0.0f?-mean:mean)*inv<16.0f)bias-=mean*scale;
                else {Adds(value,value,-mean,length);PipeBarrier<PIPE_V>();}
                Muls(value,value,scale,length);PipeBarrier<PIPE_V>();
            } else {Adds(value,value,-mean,length);PipeBarrier<PIPE_V>();Muls(value,value,inv,length);PipeBarrier<PIPE_V>();Muls(value,value,gain,length);PipeBarrier<PIPE_V>();}
            Adds(value,value,bias,length);PipeBarrier<PIPE_V>();
            }
            Fence<HardEvent::V_MTE3>();Store(y[base+pos],input,n);SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));pending|=1U<<slot;
            pos=next;n=nn;++index;if(pos==channelEnd) {++channel;channelEnd+=t.spatial;}
        }
        if(pending&1)WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        if(pending&2)WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    }
    WaitCubePairCohort(flags,epoch,block,int32_t(t.totalGroups/cohorts+1));
    CrossCoreSetFlag<2,PIPE_MTE3>(1);
    PipeBarrier<PIPE_ALL>();return true;
}

template<class T> __aicore__ inline bool RunLargeChannelFloat(GM_ADDR xp,GM_ADDR gp,GM_ADDR bp,GM_ADDR yp,const GroupNormTilingData& t) {
    constexpr bool fp32=IsSameType<T,float>::value;
    constexpr uint32_t tile=8192,outTile=14336,lanes=1024;
    GlobalTensor<T> x,y;
    GlobalTensor<float> gamma,beta;
    x.SetGlobalBuffer((__gm__ T*)xp);y.SetGlobalBuffer((__gm__ T*)yp);
    gamma.SetGlobalBuffer((__gm__ float*)gp);beta.SetGlobalBuffer((__gm__ float*)bp);
    LocalTensor<uint8_t> mem(TPosition::VECCALC,0,194048);
    auto sr=mem.template ReinterpretCast<T>();
    auto out=mem[tile*2*sizeof(T)].template ReinterpretCast<T>();
    auto sv=mem[65536].template ReinterpretCast<float>();
    auto ov=mem[98304].template ReinterpretCast<float>();
    auto acc=mem[180480].template ReinterpretCast<float>();
    auto partial=mem[188928].template ReinterpretCast<float>();
    auto params=mem[193024].template ReinterpretCast<float>();
    float previousMean=0.0f,previousInv=1.0f;
    bool correct=true,haveOut=false;
    uint32_t previousRow=0;
    for(uint32_t row=GetBlockIdx();row<t.totalGroups || haveOut;row+=t.blocks) {
        bool haveStats=row<t.totalGroups;
        uint64_t statBase=uint64_t(row)*t.groupSize,outBase=uint64_t(previousRow)*t.groupSize;
        uint32_t si=0,oi=0,pending=0,statPending=0,channel=0;
        uint64_t sp=0,op=0,channelEnd=t.spatial;
        uint32_t sn=t.groupSize<tile?uint32_t(t.groupSize):tile;
        const uint32_t outSpan=outTile/uint32_t(t.spatial)*uint32_t(t.spatial);
        uint32_t on=t.groupSize<outSpan?uint32_t(t.groupSize):outSpan;
        if(haveStats) {
            Duplicate(acc,0.0f,lanes*2);PipeBarrier<PIPE_V>();
            Load(sr,x[statBase],sn);SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if(sn<t.groupSize){uint32_t n=t.groupSize-sn<tile?uint32_t(t.groupSize-sn):tile;Load(sr[tile],x[statBase+sn],n);SetFlag<HardEvent::MTE2_V>(EVENT_ID1);}
        }
        if(haveOut) {
            uint32_t c0=(previousRow%t.groups)*t.channelsPerGroup;
            Load(params,gamma[c0],t.channelsPerGroup);
            Load(params[128],beta[c0],t.channelsPerGroup);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID4);
            Load(out,x[outBase],on);SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        }
        while((haveStats && sp<t.groupSize) || (haveOut && op<t.groupSize)) {
            if(haveStats && sp<t.groupSize) {
                uint32_t slot=si&1;
                WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
                auto input=sr[slot*tile];
                auto value=sv;
                if constexpr(fp32)value=input;
                else {Cast(value,input,RoundMode::CAST_NONE,sn);PipeBarrier<PIPE_V>();}
                uint64_t next=sp+sn;
                uint32_t nn=t.groupSize-next<tile?uint32_t(t.groupSize-next):tile;
                uint32_t rounded=(sn+7)/8*8;
                if(sn%8) {
                    uint32_t lo=sn%64,hi=rounded%64;
                    uint64_t mask[2]={(hi?((uint64_t(1)<<hi)-1):uint64_t(-1))&~((uint64_t(1)<<lo)-1),0};
                    Duplicate(value[sn/64*64],0.0f,mask,1,1,8);PipeBarrier<PIPE_V>();
                }
                set_mask_count();set_vector_mask(0,rounded);
                BlockReduceSum<float,false>(partial,value,1,MASK_PLACEHOLDER,1,1,8);PipeBarrier<PIPE_V>();
                Mul<float,false>(value,value,value,MASK_PLACEHOLDER,1,{1,1,1,8,8,8});PipeBarrier<PIPE_V>();
                BlockReduceSum<float,false>(value,value,1,MASK_PLACEHOLDER,1,1,8);PipeBarrier<PIPE_V>();
                set_mask_norm();set_vector_mask(uint64_t(-1),uint64_t(-1));
                Add(acc,acc,partial,rounded/8);Add(acc[lanes],acc[lanes],value,rounded/8);PipeBarrier<PIPE_V>();
                if(next+nn<t.groupSize) {
                    SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(slot));WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(slot));
                    uint32_t n=t.groupSize-next-nn<tile?uint32_t(t.groupSize-next-nn):tile;
                    Load(sr[slot*tile],x[statBase+next+nn],n);SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
                }
                sp=next;sn=nn;++si;
            }
            if(haveOut && op<t.groupSize && (!haveStats || sp>=t.groupSize || op<sp)) {
                if(oi==0)WaitFlag<HardEvent::MTE2_S>(EVENT_ID4);
                uint32_t slot=oi&1;
                WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot+2));
                auto input=out[slot*outTile];
                auto value=ov;
                if constexpr(fp32)value=input;
                else {Cast(value,input,RoundMode::CAST_NONE,on);PipeBarrier<PIPE_V>();}
                uint64_t next=op+on;
                uint32_t nn=0;
                if(next<t.groupSize) {
                    uint32_t other=1-slot;
                    if(pending&(1U<<other)) {
                        WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(other+2));pending&=~(1U<<other);
                    }
                    nn=t.groupSize-next<outSpan?uint32_t(t.groupSize-next):outSpan;
                    Load(out[other*outTile],x[outBase+next],nn);
                    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(other+2));
                }
                auto chunk=value;
                for(uint32_t off=0;off<on;off+=uint32_t(t.spatial)) {
                    channel=uint32_t((op+off)/t.spatial);
                    uint32_t length=uint32_t(t.spatial);value=chunk[off];
                float gain=params.GetValue(channel),bias=params.GetValue(128+channel),scale=gain*previousInv;
                if(gain<0x1p48f && gain> -0x1p48f) {
                    if((previousMean<0.0f?-previousMean:previousMean)*previousInv<16.0f)bias-=previousMean*scale;
                    else {Adds(value,value,-previousMean,length);PipeBarrier<PIPE_V>();}
                    Muls(value,value,scale,length);PipeBarrier<PIPE_V>();
                } else {
                    Adds(value,value,-previousMean,length);PipeBarrier<PIPE_V>();
                    Muls(value,value,previousInv,length);PipeBarrier<PIPE_V>();
                    Muls(value,value,gain,length);PipeBarrier<PIPE_V>();
                }
                Adds(value,value,bias,length);PipeBarrier<PIPE_V>();
                }
                if constexpr(!fp32) {Cast(input,value,RoundMode::CAST_RINT,on);PipeBarrier<PIPE_V>();}
                Fence<HardEvent::V_MTE3>();Store(y[outBase+op],input,on);
                SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot+2));pending|=1U<<slot;
                op=next;on=nn;++oi;
                if(op==channelEnd) {++channel;channelEnd+=t.spatial;}
            }
        }
        if(statPending&1)WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        if(statPending&2)WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        if(pending&1)WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
        if(pending&2)WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
        Fence<HardEvent::MTE3_V>();
        if(haveStats) {
            float sum=Sum(acc,lanes),square=Sum(acc[lanes],lanes);
            previousMean=sum*t.invGroupSize;
            float second=square*t.invGroupSize,variance=second-previousMean*previousMean;
            if(!(second<0x1.fffffep127f) || !(variance>=0.0f) ||
               (second>0.0f && variance<=second*0.0625f))correct=false;
            previousInv=1.0f/::sqrt(variance+t.epsilon);
            previousRow=row;
        }
        haveOut=haveStats;
    }
    PipeBarrier<PIPE_ALL>();return correct;
}

__aicore__ inline void CubeLoadHalf(LocalTensor<half> raw,GlobalTensor<half> x,uint64_t base,uint32_t count,event_t event) {
    if(count<16384){InitConstValue(raw[count],InitConstValueParams<half>{1,static_cast<uint16_t>((16384-count)/16),0,half(0)});PipeBarrier<PIPE_MTE2>();}
    DataCopy(raw,x[base],count);SetFlag<HardEvent::MTE2_MTE1>(event);
}
__aicore__ inline void CubeGroupMoments(GM_ADDR source,GM_ADDR workspace,const GroupNormTilingData& t) {
    SetHF32Mode(false);
    const uint32_t cohorts=t.blocks/2,block=GetBlockIdx();
    GlobalTensor<half> x;GlobalTensor<float> ws;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(source));ws.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));
    LocalTensor<half> raw(TPosition::A1,0,32768);
    LocalTensor<half> a(TPosition::A2,0,16384);
    LocalTensor<half> b(TPosition::B2,0,32768);
    LocalTensor<float> c(TPosition::CO1,0,512);
    InitConstValue(b[256],InitConstValueParams<half>{64,1,1,half(1)});PipeBarrier<PIPE_ALL>();
    uint32_t produced=0;
    for(uint32_t row=block;row<t.totalGroups;row+=cohorts,++produced) {
        if(produced>=4)CrossCoreWaitFlag(1);
        uint64_t base=(uint64_t(row)*t.groupSize+15)/16*16;
        uint32_t length=uint64_t(row+1)*t.groupSize/16*16-base,rawPending=0;
        CubeLoadHalf(raw,x,base,length<16384?length:16384,EVENT_ID0);
        for(uint32_t off=0,iteration=0;off<length;off+=16384,++iteration) {
            uint32_t slot=iteration&1;event_t event=static_cast<event_t>(slot);
            WaitFlag<HardEvent::MTE2_MTE1>(event);
            if(iteration)WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            LoadData(a,raw[slot*16384],LoadData2DParams{0,64,1,0,0,false,0});
            LoadData(b,raw[slot*16384],LoadData2DParams{0,64,1,0,1,false,0});
            SetFlag<HardEvent::MTE1_MTE2>(event);rawPending|=1U<<slot;
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            if(off+16384<length) {
                uint32_t next=1-slot;
                if(rawPending&(1U<<next)) {WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(next));rawPending&=~(1U<<next);}
                uint32_t count=length-off-16384<16384?length-off-16384:16384;
                CubeLoadHalf(raw[next*16384],x,base+off+16384,count,static_cast<event_t>(next));
            }
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            MmadParams p;p.m=16;p.n=32;p.k=1024;p.cmatrixInitVal=(off==0);
            Mmad(c,a,b,p);SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        }
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        if(rawPending&1)WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        if(rawPending&2)WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
        FixpipeParamsV220 p;p.nSize=32;p.mSize=16;p.srcStride=16;p.dstStride=32;
        Fixpipe(ws[((produced%4)*cohorts+block)*512],c,p);
        CrossCoreSetFlag<2,PIPE_FIX>(0);
        SetFlag<HardEvent::FIX_M>(EVENT_ID0);WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
    }
    for(uint32_t i=0;i<(produced<4?produced:4);++i)CrossCoreWaitFlag(1);
    PipeBarrier<PIPE_ALL>();
}

template<class T,uint32_t Width=10880> __aicore__ inline bool RunLargePairHalf(GM_ADDR xp,GM_ADDR gp,GM_ADDR bp,GM_ADDR yp,GM_ADDR wp,const GroupNormTilingData& t) {
    const uint32_t block=GetBlockIdx(),part=block%2,cohorts=t.blocks/2,channels=t.groups*t.channelsPerGroup;
    constexpr uint32_t outTile=Width;
    constexpr uint32_t parameterOffset=8*Width+(Width>=16384?0:256),statOffset=parameterOffset+4352,tailOffset=statOffset+2304;
    GlobalTensor<half> x,y;GlobalTensor<float> gamma,beta,ws;
    x.SetGlobalBuffer((__gm__ half*)xp);y.SetGlobalBuffer((__gm__ half*)yp);
    gamma.SetGlobalBuffer((__gm__ float*)gp);beta.SetGlobalBuffer((__gm__ float*)bp);ws.SetGlobalBuffer((__gm__ float*)wp);
    LocalTensor<uint8_t> mem(TPosition::VECCALC,0,tailOffset+768);
    auto out=mem.ReinterpretCast<half>();auto value=mem[4*Width].ReinterpretCast<float>();
    auto params=mem[parameterOffset].ReinterpretCast<float>();auto stats=mem[statOffset].ReinterpretCast<float>();auto tail=mem[tailOffset].ReinterpretCast<half>();
    Load(params,gamma,channels);Load(params[channels],beta,channels);Fence<HardEvent::MTE2_S>();
    auto offsets=mem[tailOffset+256].ReinterpretCast<uint32_t>();auto reduced=mem[tailOffset+512].ReinterpretCast<float>();
    for(uint32_t j=0;j<16;++j){offsets.SetValue(j,j*33*4);offsets.SetValue(16+j,(j*32+16)*4);}
    Fence<HardEvent::S_V>();
    const uint32_t firstChannel=t.channelsPerGroup*part/2,lastChannel=t.channelsPerGroup*(part+1)/2;
    const uint64_t begin=uint64_t(firstChannel)*t.spatial,end=uint64_t(lastChannel)*t.spatial;
    for(uint32_t row=block/2,wave=0;row<t.totalGroups;row+=cohorts,++wave) {
        uint64_t base=uint64_t(row)*t.groupSize,aligned=(base+15)/16*16,last=(base+t.groupSize)/16*16;
        uint32_t firstCount=t.spatial<outTile?uint32_t(t.spatial):outTile;
        Load(out,x[base+begin],firstCount);
        uint32_t headCount=uint32_t(aligned-base),tailCount=uint32_t(base+t.groupSize-last);
        if(headCount)Load(tail,x[base],headCount);
        if(tailCount)Load(tail[16],x[last],tailCount);
        CrossCoreWaitFlag(0);
        Load(stats,ws[((wave%4)*cohorts+block/2)*512],512);Fence<HardEvent::MTE2_V>();
        Gather(reduced,stats,offsets,0,32);PipeBarrier<PIPE_V>();
        WholeReduceSum(reduced[32],reduced,16,1,1,1,8);
        WholeReduceSum(reduced[40],reduced[16],16,1,1,1,8);Fence<HardEvent::V_S>();
        float square=reduced.GetValue(32),sum=reduced.GetValue(40);
        if(headCount || tailCount) {
            if(headCount)Cast(value,tail,RoundMode::CAST_NONE,headCount);
            if(tailCount)Cast(value[16],tail[16],RoundMode::CAST_NONE,tailCount);
            Fence<HardEvent::V_S>();
            for(uint32_t j=0;j<headCount;++j) {float v=value.GetValue(j);sum+=v;square+=v*v;}
            for(uint32_t j=0;j<tailCount;++j) {float v=value.GetValue(16+j);sum+=v;square+=v*v;}
        }
        float mean=sum*t.invGroupSize,second=square*t.invGroupSize,variance=second-mean*mean,shift=0.0f;
        if(!(second<0x1.fffffep127f) || !(variance>=0.0f) || (second>0.0f && variance<=second*0.0625f)) {
            GroupNorm<half,false,9> stable;stable.Init(xp,gp,bp,yp,&t);stable.StableWhole(base,shift,mean,variance);PipeBarrier<PIPE_ALL>();
            for(uint32_t j=0;j<16;++j){offsets.SetValue(j,j*33*4);offsets.SetValue(16+j,(j*32+16)*4);}
            Fence<HardEvent::S_V>();
            Load(params,gamma,channels);Load(params[channels],beta,channels);Fence<HardEvent::MTE2_S>();
            Load(out,x[base+begin],firstCount);
        }
        float inv=1.0f/::sqrt(variance+t.epsilon);
        uint32_t channel=firstChannel,index=0,pending=0;
        uint64_t pos=begin,channelEnd=uint64_t(channel+1)*t.spatial;
        uint32_t n=t.spatial<outTile?uint32_t(t.spatial):outTile;
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        while(pos<end) {
            uint32_t slot=index&1;WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));auto input=out[slot*outTile];
            uint64_t next=pos+n;uint32_t nn=0;
            if(next<end) {
                uint32_t other=1-slot;
                if(pending&(1U<<other)) {WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(other));pending&=~(1U<<other);}
                uint64_t limit=next==channelEnd?channelEnd+t.spatial:channelEnd;nn=limit-next<outTile?uint32_t(limit-next):outTile;
                Load(out[other*outTile],x[base+next],nn);SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(other));
            }
            Cast(value,input,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();
            if(shift!=0.0f) {Adds(value,value,-shift,n);PipeBarrier<PIPE_V>();}
            uint32_t affine=(row%t.groups)*t.channelsPerGroup+channel;
            float gain=params.GetValue(affine),bias=params.GetValue(channels+affine),scale=gain*inv;
            if(gain<0x1p48f && gain> -0x1p48f) {
                if((mean<0.0f?-mean:mean)*inv<16.0f)bias-=mean*scale;
                else {Adds(value,value,-mean,n);PipeBarrier<PIPE_V>();}
                Muls(value,value,scale,n);PipeBarrier<PIPE_V>();
            } else {Adds(value,value,-mean,n);PipeBarrier<PIPE_V>();Muls(value,value,inv,n);PipeBarrier<PIPE_V>();Muls(value,value,gain,n);PipeBarrier<PIPE_V>();}
            Adds(value,value,bias,n);PipeBarrier<PIPE_V>();Cast(input,value,RoundMode::CAST_RINT,n);PipeBarrier<PIPE_V>();
            Fence<HardEvent::V_MTE3>();Store(y[base+pos],input,n);SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));pending|=1U<<slot;
            pos=next;n=nn;++index;if(pos==channelEnd) {++channel;channelEnd+=t.spatial;}
        }
        if(pending&1)WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        if(pending&2)WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        CrossCoreSetFlag<2,PIPE_MTE3>(1);
    }
    PipeBarrier<PIPE_ALL>();return true;
}

__aicore__ inline void CubeLoadAlignedHalf(LocalTensor<half> raw,GlobalTensor<half> x,uint64_t base,uint32_t count,event_t event) {
    uint32_t padded=(count+8191)/8192*8192;
    if(count<padded){InitConstValue(raw[count],InitConstValueParams<half>{1,static_cast<uint16_t>((padded-count)/16),0,half(0)});PipeBarrier<PIPE_MTE2>();}
    DataCopy(raw,x[base],count);SetFlag<HardEvent::MTE2_MTE1>(event);
}
__aicore__ inline void CubeAlignedHalfMoments(GM_ADDR source,GM_ADDR workspace,const GroupNormTilingData& t) {
    SetHF32Mode(false);
    const uint32_t cohorts=t.blocks/2,block=GetBlockIdx();
    GlobalTensor<half> x;GlobalTensor<float> ws;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(source));ws.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));
    LocalTensor<half> raw(TPosition::A1,0,131072);
    LocalTensor<half> a(TPosition::A2,0,16384);
    LocalTensor<half> b(TPosition::B2,0,32768);
    LocalTensor<float> c(TPosition::CO1,0,512);
    InitConstValue(b[256],InitConstValueParams<half>{32,1,1,half(1)});InitConstValue(b[16640],InitConstValueParams<half>{32,1,1,half(1)});PipeBarrier<PIPE_ALL>();
    uint32_t produced=0;
    for(uint32_t row=block;row<t.totalGroups;row+=cohorts,++produced) {
        if(produced>=4)CrossCoreWaitFlag(1);
        uint64_t base=uint64_t(row)*t.groupSize/16*16;
        uint32_t length=uint64_t(row+1)*t.groupSize/16*16-base,rawPending=0;
        for(uint32_t q=0;q<4 && q*32768<length;++q) {
            uint32_t count=length-q*32768<32768?length-q*32768:32768;
            CubeLoadAlignedHalf(raw[q*32768],x,base+q*32768,count,static_cast<event_t>(q));
        }
        uint32_t matrixIndex=0,l0Pending=0;
        for(uint32_t off=0,iteration=0;off<length;off+=32768,++iteration) {
            uint32_t slot=iteration%4;event_t event=static_cast<event_t>(slot);
            WaitFlag<HardEvent::MTE2_MTE1>(event);
            uint32_t size=length-off<32768?length-off:32768;
            if(l0Pending&1) {WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);l0Pending&=~1U;}
            LoadData(a,raw[slot*32768],LoadData2DParams{0,32,1,0,0,false,0});
            LoadData(b,raw[slot*32768],LoadData2DParams{0,32,1,0,1,false,0});
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            for(uint32_t sub=0;sub<size;sub+=8192,++matrixIndex) {
                uint32_t buffer=(sub/8192)&1;event_t ready=static_cast<event_t>(buffer);
                WaitFlag<HardEvent::MTE1_M>(ready);
                if(sub+8192<size) {
                    uint32_t other=1-buffer;event_t free=static_cast<event_t>(other);
                    if(l0Pending&(1U<<other)) {WaitFlag<HardEvent::M_MTE1>(free);l0Pending&=~(1U<<other);}
                    LoadData(a[other*8192],raw[slot*32768+sub+8192],LoadData2DParams{0,32,1,0,0,false,0});
                    LoadData(b[other*16384],raw[slot*32768+sub+8192],LoadData2DParams{0,32,1,0,1,false,0});
                    SetFlag<HardEvent::MTE1_M>(free);
                } else {SetFlag<HardEvent::MTE1_MTE2>(event);rawPending|=1U<<slot;}
                PipeBarrier<PIPE_M>();
                MmadParams p;p.m=16;p.n=32;p.k=512;p.cmatrixInitVal=(matrixIndex==0);
                Mmad(c,a[buffer*8192],b[buffer*16384],p);
                SetFlag<HardEvent::M_MTE1>(ready);l0Pending|=1U<<buffer;
            }
            if(off+4*32768<length) {
                WaitFlag<HardEvent::MTE1_MTE2>(event);rawPending&=~(1U<<slot);
                uint32_t next=off+4*32768,count=length-next<32768?length-next:32768;
                CubeLoadAlignedHalf(raw[slot*32768],x,base+next,count,event);
            }
        }
        if(l0Pending&1)WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        if(l0Pending&2)WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
        if(rawPending&1)WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        if(rawPending&2)WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        if(rawPending&4)WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        if(rawPending&8)WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
        FixpipeParamsV220 p;p.nSize=32;p.mSize=16;p.srcStride=16;p.dstStride=32;
        Fixpipe(ws[((produced%4)*(t.blocks/2)+block)*512],c,p);
        CrossCoreSetFlag<2,PIPE_FIX>(0);
        SetFlag<HardEvent::FIX_M>(EVENT_ID0);WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
    }
    for(uint32_t i=0;i<(produced<4?produced:4);++i)CrossCoreWaitFlag(1);
    PipeBarrier<PIPE_ALL>();
}

template<class T> __aicore__ inline bool RunAlignedHalf(GM_ADDR xp,GM_ADDR gp,GM_ADDR bp,GM_ADDR yp,GM_ADDR wp,const GroupNormTilingData& t) {
    const uint32_t block=GetBlockIdx(),part=block%2,cohorts=t.blocks/2,channels=t.groups*t.channelsPerGroup;
    constexpr uint32_t outTile=16384;
    GlobalTensor<half> x,y;GlobalTensor<float> gamma,beta,ws;
    x.SetGlobalBuffer((__gm__ half*)xp);y.SetGlobalBuffer((__gm__ half*)yp);
    gamma.SetGlobalBuffer((__gm__ float*)gp);beta.SetGlobalBuffer((__gm__ float*)bp);ws.SetGlobalBuffer((__gm__ float*)wp);
    LocalTensor<uint8_t> mem(TPosition::VECCALC,0,138752);
    auto out=mem.ReinterpretCast<half>();auto value=mem[65536].ReinterpretCast<float>();
    auto params=mem[131328].ReinterpretCast<float>();auto stats=mem[135680].ReinterpretCast<float>();auto tail=mem[137984].ReinterpretCast<half>();
    Load(params,gamma,channels);Load(params[channels],beta,channels);Fence<HardEvent::MTE2_S>();
    auto offsets=mem[138240].ReinterpretCast<uint32_t>();auto reduced=mem[138496].ReinterpretCast<float>();
    for(uint32_t j=0;j<16;++j){offsets.SetValue(j,j*33*4);offsets.SetValue(16+j,(j*32+16)*4);}
    Fence<HardEvent::S_V>();
    const uint32_t firstChannel=t.channelsPerGroup*part/2,lastChannel=t.channelsPerGroup*(part+1)/2;
    const uint64_t begin=uint64_t(firstChannel)*t.spatial,end=uint64_t(lastChannel)*t.spatial;
    for(uint32_t row=block/2,wave=0;row<t.totalGroups;row+=cohorts,++wave) {
        uint64_t base=uint64_t(row)*t.groupSize,aligned=base/16*16,last=(base+t.groupSize)/16*16;
        uint32_t firstCount=t.spatial<outTile?uint32_t(t.spatial):outTile;
        Load(out,x[base+begin],firstCount);
        uint32_t boundaryCount=base>aligned?uint32_t(base-aligned):uint32_t(base+t.groupSize-last);
        uint64_t boundaryBase=base>aligned?aligned:last;
        if(boundaryCount)Load(tail,x[boundaryBase],boundaryCount);
        CrossCoreWaitFlag(0);
        Load(stats,ws[((wave%4)*cohorts+block/2)*512],512);Fence<HardEvent::MTE2_V>();
        Gather(reduced,stats,offsets,0,32);PipeBarrier<PIPE_V>();
        WholeReduceSum(reduced[32],reduced,16,1,1,1,8);
        WholeReduceSum(reduced[40],reduced[16],16,1,1,1,8);Fence<HardEvent::V_S>();
        float square=reduced.GetValue(32),sum=reduced.GetValue(40);
        if(boundaryCount) {
            Cast(value,tail,RoundMode::CAST_NONE,boundaryCount);Fence<HardEvent::V_S>();
            float boundarySum=0.0f,boundarySquare=0.0f;
            for(uint32_t j=0;j<boundaryCount;++j) {float v=value.GetValue(j);boundarySum+=v;boundarySquare+=v*v;}
            if(base>aligned) {sum-=boundarySum;square-=boundarySquare;}else {sum+=boundarySum;square+=boundarySquare;}
        }
        float mean=sum*t.invGroupSize,second=square*t.invGroupSize,variance=second-mean*mean,shift=0.0f;
        if(!(second<0x1.fffffep127f) || !(variance>=0.0f) || (second>0.0f && variance<=second*0.0625f)) {
            GroupNorm<half,false,9> stable;stable.Init(xp,gp,bp,yp,&t);stable.StableWhole(base,shift,mean,variance);PipeBarrier<PIPE_ALL>();
            for(uint32_t j=0;j<16;++j){offsets.SetValue(j,j*33*4);offsets.SetValue(16+j,(j*32+16)*4);}
            Fence<HardEvent::S_V>();
            Load(params,gamma,channels);Load(params[channels],beta,channels);Fence<HardEvent::MTE2_S>();
            Load(out,x[base+begin],firstCount);
        }
        float inv=1.0f/::sqrt(variance+t.epsilon);
        uint32_t channel=firstChannel,index=0,pending=0;
        uint64_t pos=begin,channelEnd=uint64_t(channel+1)*t.spatial;
        uint32_t n=t.spatial<outTile?uint32_t(t.spatial):outTile;
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        while(pos<end) {
            uint32_t slot=index&1;WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));auto input=out[slot*outTile];
            uint64_t next=pos+n;uint32_t nn=0;
            if(next<end) {
                uint32_t other=1-slot;
                if(pending&(1U<<other)) {WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(other));pending&=~(1U<<other);}
                uint64_t limit=next==channelEnd?channelEnd+t.spatial:channelEnd;nn=limit-next<outTile?uint32_t(limit-next):outTile;
                Load(out[other*outTile],x[base+next],nn);SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(other));
            }
            Cast(value,input,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();
            if(shift!=0.0f) {Adds(value,value,-shift,n);PipeBarrier<PIPE_V>();}
            uint32_t affine=(row%t.groups)*t.channelsPerGroup+channel;
            float gain=params.GetValue(affine),bias=params.GetValue(channels+affine),scale=gain*inv;
            if(gain<0x1p48f && gain> -0x1p48f) {
                if((mean<0.0f?-mean:mean)*inv<16.0f)bias-=mean*scale;
                else {Adds(value,value,-mean,n);PipeBarrier<PIPE_V>();}
                Muls(value,value,scale,n);PipeBarrier<PIPE_V>();
            } else {Adds(value,value,-mean,n);PipeBarrier<PIPE_V>();Muls(value,value,inv,n);PipeBarrier<PIPE_V>();Muls(value,value,gain,n);PipeBarrier<PIPE_V>();}
            Adds(value,value,bias,n);PipeBarrier<PIPE_V>();Cast(input,value,RoundMode::CAST_RINT,n);PipeBarrier<PIPE_V>();
            Fence<HardEvent::V_MTE3>();Store(y[base+pos],input,n);SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));pending|=1U<<slot;
            pos=next;n=nn;++index;if(pos==channelEnd) {++channel;channelEnd+=t.spatial;}
        }
        if(pending&1)WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        if(pending&2)WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        CrossCoreSetFlag<2,PIPE_MTE3>(1);
    }
    PipeBarrier<PIPE_ALL>();return true;
}

__aicore__ inline void ScaledStageMoments(GlobalTensor<float> x,uint64_t base,const GroupNormTilingData& t,float& shift,float& mean,float& variance) {
    constexpr float scale=0x1p-100f;
    LocalTensor<float> value(TPosition::VECCALC,0,8192),work(TPosition::VECCALC,32768,8192);
    Load(value,x[base],1);Fence<HardEvent::MTE2_V>();Muls(value,value,scale,1);Fence<HardEvent::V_S>();
    shift=value.GetValue(0);Fence<HardEvent::V_MTE2>();
    mean=0.0f;float square=0.0f;uint64_t count=0;
    for(uint64_t off=0;off<t.groupSize;off+=8192) {
        uint32_t n=t.groupSize-off<8192?uint32_t(t.groupSize-off):8192;
        Load(value,x[base+off],n);Fence<HardEvent::MTE2_V>();
        Muls(value,value,scale,n);PipeBarrier<PIPE_V>();Adds(value,value,-shift,n);PipeBarrier<PIPE_V>();
        Adds(work,value,0.0f,n);PipeBarrier<PIPE_V>();
        float localMean=Sum(work,n)/float(int64_t(n));
        Adds(value,value,-localMean,n);PipeBarrier<PIPE_V>();Mul(work,value,value,n);PipeBarrier<PIPE_V>();
        float localSquare=Sum(work,n),delta=localMean-mean,ratio=float(int64_t(n))/float(int64_t(count+n));
        if(count==0) {square=localSquare;mean=localMean;}
        else {square+=localSquare+delta*delta*(float(int64_t(count))*ratio);mean+=delta*ratio;}
        count+=n;Fence<HardEvent::V_MTE2>();
    }
    variance=square*t.invGroupSize;
}

__aicore__ inline void CubeLoadFloat(LocalTensor<float> raw,GlobalTensor<float> x,uint64_t base,uint32_t count,event_t event) {
    uint32_t padded=(count+4095)/4096*4096;
    if(count<padded){InitConstValue(raw[count],InitConstValueParams<float>{1,static_cast<uint16_t>((padded-count)/8),0,0.0f});PipeBarrier<PIPE_MTE2>();}
    DataCopy(raw,x[base],count);SetFlag<HardEvent::MTE2_MTE1>(event);
}
__aicore__ inline void CubeStageMoments(GM_ADDR source,GM_ADDR destination,GM_ADDR workspace,const GroupNormTilingData& t) {
    SetHF32Mode(false);
    const uint32_t cohorts=t.blocks/2,block=GetBlockIdx();
    GlobalTensor<float> x,y;GlobalTensor<float> ws;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(source));ws.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));
    x.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);y.SetGlobalBuffer((__gm__ float*)destination);
    LocalTensor<float> raw(TPosition::A1,0,65536);
    LocalTensor<float> a(TPosition::A2,0,8192);
    LocalTensor<float> b(TPosition::B2,0,16384);
    LocalTensor<float> c(TPosition::CO1,0,512);
    InitConstValue(b[128],InitConstValueParams<float>{32,1,1,float(1)});InitConstValue(b[8320],InitConstValueParams<float>{32,1,1,float(1)});PipeBarrier<PIPE_ALL>();
    uint32_t produced=0;
    for(uint32_t row=block;row<t.totalGroups;row+=cohorts,++produced) {
        if(produced>=4)CrossCoreWaitFlag(1);
        uint64_t base=uint64_t(row)*t.groupSize;
        uint32_t length=uint32_t(t.groupSize),rawPending=0;
        CubeLoadFloat(raw,x,base,length<32768?length:32768,EVENT_ID0);
        uint32_t matrixIndex=0,l0Pending=0;
        for(uint32_t off=0,iteration=0;off<length;off+=32768,++iteration) {
            uint32_t slot=iteration&1;event_t event=static_cast<event_t>(slot);
            WaitFlag<HardEvent::MTE2_MTE1>(event);
            Fence<HardEvent::MTE2_MTE3>();
            uint32_t valid=length-off<32768?length-off:32768;
            DataCopy(y[base+off],raw[slot*32768],valid);
            SetFlag<HardEvent::MTE3_MTE2>(event);
            if(off+32768<length) {
                uint32_t next=1-slot;
                if(rawPending&(1U<<next)) {WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(next));WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(next));rawPending&=~(1U<<next);}
                uint32_t count=length-off-32768<32768?length-off-32768:32768;
                CubeLoadFloat(raw[next*32768],x,base+off+32768,count,static_cast<event_t>(next));
            }
            uint32_t size=length-off<32768?length-off:32768;
            if(l0Pending&1) {WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);l0Pending&=~1U;}
            LoadData(a,raw[slot*32768],LoadData2DParams{0,32,1,0,0,false,0});
            LoadData(b,raw[slot*32768],LoadData2DParams{0,32,1,0,1,false,0});
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            for(uint32_t sub=0;sub<size;sub+=4096,++matrixIndex) {
                uint32_t buffer=(sub/4096)&1;event_t ready=static_cast<event_t>(buffer);
                WaitFlag<HardEvent::MTE1_M>(ready);
                if(sub+4096<size) {
                    uint32_t other=1-buffer;event_t free=static_cast<event_t>(other);
                    if(l0Pending&(1U<<other)) {WaitFlag<HardEvent::M_MTE1>(free);l0Pending&=~(1U<<other);}
                    LoadData(a[other*4096],raw[slot*32768+sub+4096],LoadData2DParams{0,32,1,0,0,false,0});
                    LoadData(b[other*8192],raw[slot*32768+sub+4096],LoadData2DParams{0,32,1,0,1,false,0});
                    SetFlag<HardEvent::MTE1_M>(free);
                } else {SetFlag<HardEvent::MTE1_MTE2>(event);rawPending|=1U<<slot;}
                PipeBarrier<PIPE_M>();
                MmadParams p;p.m=16;p.n=32;p.k=256;p.cmatrixInitVal=(matrixIndex==0);
                Mmad(c,a[buffer*4096],b[buffer*8192],p);
                SetFlag<HardEvent::M_MTE1>(ready);l0Pending|=1U<<buffer;
            }
        }
        if(l0Pending&1)WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        if(l0Pending&2)WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
        if(rawPending&1) {WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);}
        if(rawPending&2) {WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);}
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
        FixpipeParamsV220 p;p.nSize=32;p.mSize=16;p.srcStride=16;p.dstStride=32;
        Fixpipe(ws[((produced%4)*(t.blocks/2)+block)*512],c,p);
        CrossCoreSetFlag<2,PIPE_FIX>(0);
        SetFlag<HardEvent::FIX_M>(EVENT_ID0);WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
    }
    for(uint32_t i=0;i<(produced<4?produced:4);++i)CrossCoreWaitFlag(1);
    PipeBarrier<PIPE_ALL>();
}

template<class T> __aicore__ inline bool RunLargeStageFloat(GM_ADDR xp,GM_ADDR gp,GM_ADDR bp,GM_ADDR yp,GM_ADDR wp,const GroupNormTilingData& t) {
    const uint32_t block=GetBlockIdx(),part=block%2,cohorts=t.blocks/2,channels=t.groups*t.channelsPerGroup;
    constexpr uint32_t outTile=16384;
    GlobalTensor<float> x,y;GlobalTensor<float> gamma,beta,ws;
    x.SetGlobalBuffer((__gm__ float*)xp);y.SetGlobalBuffer((__gm__ float*)yp);
    gamma.SetGlobalBuffer((__gm__ float*)gp);beta.SetGlobalBuffer((__gm__ float*)bp);ws.SetGlobalBuffer((__gm__ float*)wp);
    LocalTensor<uint8_t> mem(TPosition::VECCALC,0,144384);
    auto out=mem.ReinterpretCast<float>();
    auto params=mem[131328].ReinterpretCast<float>();auto stats=mem[135680].ReinterpretCast<float>();auto tail=mem[137984].ReinterpretCast<float>();
    auto offsets=mem[138240].ReinterpretCast<uint32_t>();auto reduced=mem[138496].ReinterpretCast<float>();
    Load(params,gamma,channels);Load(params[channels],beta,channels);Fence<HardEvent::MTE2_S>();
    for(uint32_t j=0;j<16;++j){offsets.SetValue(j,j*33*4);offsets.SetValue(16+j,(j*32+16)*4);}
    Fence<HardEvent::S_V>();
    const uint32_t firstChannel=t.channelsPerGroup*part/2,lastChannel=t.channelsPerGroup*(part+1)/2;
    const uint64_t begin=uint64_t(firstChannel)*t.spatial,end=uint64_t(lastChannel)*t.spatial;
    for(uint32_t row=block/2,wave=0;row<t.totalGroups;row+=cohorts,++wave) {
        const uint32_t firstSpan=outTile/uint32_t(t.spatial)*uint32_t(t.spatial);
        const uint32_t firstCount=end-begin<firstSpan?uint32_t(end-begin):firstSpan;
        CrossCoreWaitFlag(0);
        Load(out,y[uint64_t(row)*t.groupSize+begin],firstCount);
        Load(stats,ws[((wave%4)*cohorts+block/2)*512],512);Fence<HardEvent::MTE2_V>();
        Gather(reduced,stats,offsets,0,32);PipeBarrier<PIPE_V>();
        WholeReduceSum(reduced[32],reduced,16,1,1,1,8);
        WholeReduceSum(reduced[40],reduced[16],16,1,1,1,8);Fence<HardEvent::V_S>();
        float square=reduced.GetValue(32),sum=reduced.GetValue(40);
        uint64_t base=uint64_t(row)*t.groupSize,aligned=base/8*8,last=(base+t.groupSize)/8*8;
        if(base>aligned) {
            uint32_t count=base-aligned;Load(tail,x[aligned],count);Fence<HardEvent::MTE2_V>();auto value=tail;Fence<HardEvent::V_S>();
            for(uint32_t j=0;j<count;++j) {float v=value.GetValue(j);sum-=v;square-=v*v;}
        }
        if(last<base+t.groupSize) {
            uint32_t count=base+t.groupSize-last;Load(tail,x[last],count);Fence<HardEvent::MTE2_V>();auto value=tail;Fence<HardEvent::V_S>();
            for(uint32_t j=0;j<count;++j) {float v=value.GetValue(j);sum+=v;square+=v*v;}
        }
        float mean=sum*t.invGroupSize,second=square*t.invGroupSize,variance=second-mean*mean,shift=0.0f,inputScale=1.0f;
        if(!(second<0x1.fffffep127f) || !(variance>=0.0f) || (second>0.0f && variance<=second*0.0625f)) {
            GroupNorm<float,false,9> stable;stable.Init(xp,gp,bp,yp,&t);stable.StableWhole(base,shift,mean,variance);PipeBarrier<PIPE_ALL>();
            if(!(variance<0x1.fffffep127f) || !(mean<0x1.fffffep127f && mean> -0x1.fffffep127f)) {
                inputScale=0x1p-100f;ScaledStageMoments(x,base,t,shift,mean,variance);PipeBarrier<PIPE_ALL>();
            }
            for(uint32_t j=0;j<16;++j){offsets.SetValue(j,j*33*4);offsets.SetValue(16+j,(j*32+16)*4);}
            Fence<HardEvent::S_V>();
            Load(out,y[base+begin],firstCount);
            Load(params,gamma,channels);Load(params[channels],beta,channels);Fence<HardEvent::MTE2_S>();
        }
        float inv=1.0f/::sqrt(variance+t.epsilon*inputScale*inputScale);
        uint32_t channel=firstChannel,index=0,pending=0;
        uint64_t pos=begin,channelEnd=uint64_t(channel+1)*t.spatial;
        const uint32_t span=outTile/uint32_t(t.spatial)*uint32_t(t.spatial);
        uint32_t n=end-begin<span?uint32_t(end-begin):span;
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        while(pos<end) {
            uint32_t slot=index&1;WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));auto input=out[slot*outTile];
            uint64_t next=pos+n;uint32_t nn=0;
            if(next<end) {
                uint32_t other=1-slot;
                if(pending&(1U<<other)) {WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(other));pending&=~(1U<<other);}
                nn=end-next<span?uint32_t(end-next):span;
                Load(out[other*outTile],y[base+next],nn);SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(other));
            }
            auto chunk=input;
            for(uint32_t off=0;off<n;off+=uint32_t(t.spatial)) {
            auto value=chunk[off];uint32_t length=uint32_t(t.spatial);channel=uint32_t((pos+off)/t.spatial);
            if(inputScale!=1.0f) {Muls(value,value,inputScale,length);PipeBarrier<PIPE_V>();}
            if(shift!=0.0f) {Adds(value,value,-shift,length);PipeBarrier<PIPE_V>();}
            uint32_t affine=(row%t.groups)*t.channelsPerGroup+channel;
            float gain=params.GetValue(affine),bias=params.GetValue(channels+affine),scale=gain*inv;
            if(gain<0x1p48f && gain> -0x1p48f) {
                if((mean<0.0f?-mean:mean)*inv<16.0f)bias-=mean*scale;
                else {Adds(value,value,-mean,length);PipeBarrier<PIPE_V>();}
                Muls(value,value,scale,length);PipeBarrier<PIPE_V>();
            } else {Adds(value,value,-mean,length);PipeBarrier<PIPE_V>();Muls(value,value,inv,length);PipeBarrier<PIPE_V>();Muls(value,value,gain,length);PipeBarrier<PIPE_V>();}
            Adds(value,value,bias,length);PipeBarrier<PIPE_V>();
            }
            Fence<HardEvent::V_MTE3>();Store(y[base+pos],input,n);SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(slot));pending|=1U<<slot;
            pos=next;n=nn;++index;if(pos==channelEnd) {++channel;channelEnd+=t.spatial;}
        }
        if(pending&1)WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        if(pending&2)WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        CrossCoreSetFlag<2,PIPE_MTE3>(1);
    }
    PipeBarrier<PIPE_ALL>();return true;
}

}
#endif
