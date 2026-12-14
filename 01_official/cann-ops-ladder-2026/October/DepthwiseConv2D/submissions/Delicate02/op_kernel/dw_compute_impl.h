#ifndef DW_COMPUTE_IMPL_H
#define DW_COMPUTE_IMPL_H
#include "dw_device_impl.h"
__aicore__ inline DwHeader DwLoadHeader(GM_ADDR tiling){const auto* src=(const __gm__ DwHeader*)tiling;DwHeader d;d.n=src->n;d.c=src->c;d.h=src->h;d.w=src->w;d.kh=src->kh;d.kw=src->kw;d.oh=src->oh;d.ow=src->ow;d.stride=src->stride;d.pad=src->pad;d.dilation=src->dilation;d.hasBias=src->hasBias;d.tileRows=src->tileRows;d.heightTiles=src->heightTiles;d.fastPath=src->fastPath;d.inputPitch=src->inputPitch;d.outputPitch=src->outputPitch;d.packStride=src->packStride;d.patchRows=src->patchRows;d.fillerStart=src->fillerStart;d.tileWidth=src->tileWidth;d.widthTiles=src->widthTiles;d.taskCount=src->taskCount;d.coreCount=src->coreCount;return d;}
template<uint32_t schMode>
__aicore__ inline void dw_vector_entry(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling) {
    AscendC::InitSocState();
    if constexpr(schMode/2==20){const auto d=DwLoadHeader(tiling);NsDepthwiseConv2D::DepthwiseFullHalfWindows op;op.Init(x,w,b,y,&d,tiling);op.Process();}
    else if constexpr(schMode/2==12 || schMode/2==13 || schMode/2==14) {
        const auto combinedHeader=DwLoadHeader(tiling);
        if constexpr(schMode/2==12){NsDepthwiseConv2D::DepthwiseCompactHalfPadded<half> op;op.Init(x,w,b,y,&combinedHeader,tiling);op.Process();}
        else if constexpr(schMode/2==13){NsDepthwiseConv2D::DepthwiseIndexedFlat op;op.Init(x,w,b,y,&combinedHeader,tiling);op.Process();}
        else {
            if constexpr(schMode%2==0){NsDepthwiseConv2D::DepthwiseDilatedViews<half> op;op.Init(x,w,b,y,&combinedHeader,tiling);op.Process();}
            else {NsDepthwiseConv2D::DepthwiseDilatedViews<float> op;op.Init(x,w,b,y,&combinedHeader,tiling);op.Process();}
        }
    } else if constexpr(schMode/2==15) {
        if constexpr(schMode%2==0)NsDepthwiseConv2D::DepthwiseSmallHalfEntry(x,w,b,y,tiling);
        else NsDepthwiseConv2D::DepthwiseSmallEntry(x,w,b,y,tiling);
    } else if constexpr(schMode/2==6) {
        if constexpr(schMode%2==0) {const auto halfViewsHeader=DwLoadHeader(tiling);NsDepthwiseConv2D::DepthwiseViews<half> op;op.Init(x,w,b,y,&halfViewsHeader,tiling);op.Process();}
        else {NsDepthwiseConv2D::DepthwiseGuardViews<float> op;op.Init(x,w,b,y,tiling);op.Process();}
    } else {
    const auto d=DwLoadHeader(tiling);
    if constexpr(schMode%2==0) {
        if constexpr(schMode/2==10) {
            NsDepthwiseConv2D::DepthwiseNativeHalfPadded<half> op;op.Init(x,w,b,y,&d,tiling);op.Process();
        } else if constexpr(schMode/2==9) {
            NsDepthwiseConv2D::DepthwiseNativeHalfPlane<half> op;op.Init(x,w,b,y,&d,tiling);op.Process();
        } else if constexpr(schMode/2==7) {
            NsDepthwiseConv2D::DepthwisePaddedViews<half> op;op.Init(x,w,b,y,&d,tiling);op.Process();
        } else if constexpr(schMode/2==6) {
            NsDepthwiseConv2D::DepthwiseViews<half> op;op.Init(x,w,b,y,&d,tiling);op.Process();
        } else if constexpr(schMode/2==5) {
            NsDepthwiseConv2D::DepthwisePlane<half,true> op;op.Init(x,w,b,y,&d,tiling);op.Process();
        } else if constexpr(schMode/2==4) {
            NsDepthwiseConv2D::DepthwisePadded<half> op;op.Init(x,w,b,y,&d,tiling);op.Process();
        }
        else if constexpr(schMode/2==3) {
            NsDepthwiseConv2D::DepthwisePlane<half> op;op.Init(x,w,b,y,&d,tiling);op.Process();
        }
        else if constexpr(schMode/2==2) {
            NsDepthwiseConv2D::DepthwiseDirect<half> op;op.Init(x,w,b,y,&d);op.Process();
        }
        else if constexpr(schMode/2==1) {
            NsDepthwiseConv2D::DepthwiseRepeat<half> op;op.Init(x,w,b,y,&d,tiling);op.Process();
        }
        else if constexpr(schMode/2==0) {
            NsDepthwiseConv2D::DepthwiseConv2D<half> op;op.Init(x,w,b,y,&d);op.Process();
        }
    }
    if constexpr(schMode%2==1) {
        if constexpr(schMode/2==10) {
            NsDepthwiseConv2D::DepthwisePadded<float> op;op.Init(x,w,b,y,&d,tiling);op.Process();
        } else if constexpr(schMode/2==9) {
            NsDepthwiseConv2D::DepthwisePlane<float> op;op.Init(x,w,b,y,&d,tiling);op.Process();
        } else if constexpr(schMode/2==7) {
            NsDepthwiseConv2D::DepthwisePadded<float> op;op.Init(x,w,b,y,&d,tiling);op.Process();
        } else if constexpr(schMode/2==6) {
            NsDepthwiseConv2D::DepthwiseViews<float> op;op.Init(x,w,b,y,&d,tiling);op.Process();
        } else if constexpr(schMode/2==5) {
            NsDepthwiseConv2D::DepthwisePlane<float,true> op;op.Init(x,w,b,y,&d,tiling);op.Process();
        } else if constexpr(schMode/2==4) {
            NsDepthwiseConv2D::DepthwisePadded<float> op;op.Init(x,w,b,y,&d,tiling);op.Process();
        }
        else if constexpr(schMode/2==3) {
            NsDepthwiseConv2D::DepthwisePlane<float> op;op.Init(x,w,b,y,&d,tiling);op.Process();
        }
        else if constexpr(schMode/2==2) {
            NsDepthwiseConv2D::DepthwiseDirect<float> op;op.Init(x,w,b,y,&d);op.Process();
        }
        else if constexpr(schMode/2==1) {
            NsDepthwiseConv2D::DepthwiseRepeat<float> op;op.Init(x,w,b,y,&d,tiling);op.Process();
        }
        else if constexpr(schMode/2==0) {
            NsDepthwiseConv2D::DepthwiseConv2D<float> op;op.Init(x,w,b,y,&d);op.Process();
        }
    }
    }
}

__aicore__ inline DwHeader DwDecodePacket(uint64_t a,uint64_t b,uint64_t c,uint64_t d,uint64_t e,uint64_t f){
    DwHeader h;
    h.n=(a>>0)&65535;
    h.c=(a>>16)&65535;
    h.h=(a>>32)&65535;
    h.w=(a>>48)&65535;
    h.kh=(b>>0)&65535;
    h.kw=(b>>16)&65535;
    h.oh=(b>>32)&65535;
    h.ow=(b>>48)&65535;
    h.stride=(c>>0)&65535;
    h.pad=(c>>16)&65535;
    h.dilation=(c>>32)&65535;
    h.hasBias=(c>>48)&65535;
    h.tileRows=(d>>0)&65535;
    h.heightTiles=(d>>16)&65535;
    h.fastPath=(d>>32)&65535;
    h.inputPitch=(d>>48)&65535;
    h.outputPitch=(e>>0)&65535;
    h.packStride=(e>>16)&65535;
    h.patchRows=(e>>32)&65535;
    h.fillerStart=(e>>48)&65535;
    h.tileWidth=(f>>0)&65535;
    h.widthTiles=(f>>16)&65535;
    h.taskCount=(f>>32)&65535;
    h.coreCount=(f>>48)&65535;
    return h;
}
template<uint32_t schMode>
__aicore__ inline void dw_packet_entry(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,uint64_t p0,uint64_t p1,uint64_t p2,uint64_t p3,uint64_t p4,uint64_t p5) {
    AscendC::InitSocState();
    const auto decodedHeader=DwDecodePacket(p0,p1,p2,p3,p4,p5);
    if constexpr(schMode/2==20){const auto d=decodedHeader;NsDepthwiseConv2D::DepthwiseFullHalfWindows op;op.Init(x,w,b,y,&d,tiling);op.Process();}
    else if constexpr(schMode/2==12 || schMode/2==13 || schMode/2==14) {
        const auto combinedHeader=decodedHeader;
        if constexpr(schMode/2==12){NsDepthwiseConv2D::DepthwiseCompactHalfPadded<half> op;op.Init(x,w,b,y,&combinedHeader,tiling);op.Process();}
        else if constexpr(schMode/2==13){NsDepthwiseConv2D::DepthwiseIndexedFlat op;op.Init(x,w,b,y,&combinedHeader,tiling);op.Process();}
        else {
            if constexpr(schMode%2==0){NsDepthwiseConv2D::DepthwiseDilatedViews<half> op;op.Init(x,w,b,y,&combinedHeader,tiling);op.Process();}
            else {NsDepthwiseConv2D::DepthwiseDilatedViews<float> op;op.Init(x,w,b,y,&combinedHeader,tiling);op.Process();}
        }
    } else if constexpr(schMode/2==15) {
        if constexpr(schMode%2==0)NsDepthwiseConv2D::DepthwiseSmallHalfEntry(x,w,b,y,tiling);
        else NsDepthwiseConv2D::DepthwiseSmallEntry(x,w,b,y,tiling);
    } else if constexpr(schMode/2==6) {
        if constexpr(schMode%2==0) {const auto halfViewsHeader=decodedHeader;NsDepthwiseConv2D::DepthwiseViews<half> op;op.Init(x,w,b,y,&halfViewsHeader,tiling);op.Process();}
        else {NsDepthwiseConv2D::DepthwiseGuardViews<float> op;op.Init(x,w,b,y,&decodedHeader);op.Process();}
    } else {
    const auto d=decodedHeader;
    if constexpr(schMode%2==0) {
        if constexpr(schMode/2==10) {
            NsDepthwiseConv2D::DepthwiseNativeHalfPadded<half> op;op.Init(x,w,b,y,&d,tiling);op.Process();
        } else if constexpr(schMode/2==9) {
            NsDepthwiseConv2D::DepthwiseNativeHalfPlane<half> op;op.Init(x,w,b,y,&d,tiling);op.Process();
        } else if constexpr(schMode/2==7) {
            NsDepthwiseConv2D::DepthwisePaddedViews<half> op;op.Init(x,w,b,y,&d,tiling);op.Process();
        } else if constexpr(schMode/2==6) {
            NsDepthwiseConv2D::DepthwiseViews<half> op;op.Init(x,w,b,y,&d,tiling);op.Process();
        } else if constexpr(schMode/2==5) {
            NsDepthwiseConv2D::DepthwisePlane<half,true> op;op.Init(x,w,b,y,&d,tiling);op.Process();
        } else if constexpr(schMode/2==4) {
            NsDepthwiseConv2D::DepthwisePadded<half> op;op.Init(x,w,b,y,&d,tiling);op.Process();
        }
        else if constexpr(schMode/2==3) {
            NsDepthwiseConv2D::DepthwisePlane<half> op;op.Init(x,w,b,y,&d,tiling);op.Process();
        }
        else if constexpr(schMode/2==2) {
            NsDepthwiseConv2D::DepthwiseDirect<half> op;op.Init(x,w,b,y,&d);op.Process();
        }
        else if constexpr(schMode/2==1) {
            NsDepthwiseConv2D::DepthwiseRepeat<half> op;op.Init(x,w,b,y,&d,tiling);op.Process();
        }
        else if constexpr(schMode/2==0) {
            NsDepthwiseConv2D::DepthwiseConv2D<half> op;op.Init(x,w,b,y,&d);op.Process();
        }
    }
    if constexpr(schMode%2==1) {
        if constexpr(schMode/2==10) {
            NsDepthwiseConv2D::DepthwisePadded<float> op;op.Init(x,w,b,y,&d,tiling);op.Process();
        } else if constexpr(schMode/2==9) {
            NsDepthwiseConv2D::DepthwisePlane<float> op;op.Init(x,w,b,y,&d,tiling);op.Process();
        } else if constexpr(schMode/2==7) {
            NsDepthwiseConv2D::DepthwisePadded<float> op;op.Init(x,w,b,y,&d,tiling);op.Process();
        } else if constexpr(schMode/2==6) {
            NsDepthwiseConv2D::DepthwiseViews<float> op;op.Init(x,w,b,y,&d,tiling);op.Process();
        } else if constexpr(schMode/2==5) {
            NsDepthwiseConv2D::DepthwisePlane<float,true> op;op.Init(x,w,b,y,&d,tiling);op.Process();
        } else if constexpr(schMode/2==4) {
            NsDepthwiseConv2D::DepthwisePadded<float> op;op.Init(x,w,b,y,&d,tiling);op.Process();
        }
        else if constexpr(schMode/2==3) {
            NsDepthwiseConv2D::DepthwisePlane<float> op;op.Init(x,w,b,y,&d,tiling);op.Process();
        }
        else if constexpr(schMode/2==2) {
            NsDepthwiseConv2D::DepthwiseDirect<float> op;op.Init(x,w,b,y,&d);op.Process();
        }
        else if constexpr(schMode/2==1) {
            NsDepthwiseConv2D::DepthwiseRepeat<float> op;op.Init(x,w,b,y,&d,tiling);op.Process();
        }
        else if constexpr(schMode/2==0) {
            NsDepthwiseConv2D::DepthwiseConv2D<float> op;op.Init(x,w,b,y,&d);op.Process();
        }
    }
    }
}

__aicore__ inline int DwMapCore40(int rawBlk)
{
    // Ascend 910B 40-core hardware topology (verified on 910B3 + 910B4):
    // - rawBlk 3..10       (8 cores): worst scalar hotspot -> lightest slots 32..39 (6 planes C09, 24 planes C13)
    // - rawBlk 0..2,11..15 (8 cores): secondary scalar hotspot -> light slots 24..31 (6 planes C09, 8-way swizzled)
    // - rawBlk 32..39      (8 cores): late-starting wave-2 cores -> light slots 16..23 (6 planes C09, 8-way swizzled)
    // - rawBlk 16..31     (16 cores): cleanest early wave-1 cores -> heavy slots 0..15 (7 planes C09, 8-way swizzled)
    if (rawBlk >= 16 && rawBlk < 32) {
        const int t = rawBlk - 16;
        return (t & 7) * 2 + (t >> 3);
    }
    if (rawBlk >= 32) {
        return 16 + (((rawBlk - 32) * 3) & 7);
    }
    if (rawBlk >= 3 && rawBlk <= 10) {
        return 32 + (rawBlk - 3);
    }
    const int s = (rawBlk < 3) ? rawBlk : (rawBlk - 8);
    return 24 + ((s * 3) & 7);
}

static __aicore__ inline int DwBankPhase(int idx, int count)
{
    if ((count & 7) == 0 && count >= 8) return idx & 7;
    if ((count & 3) == 0 && count >= 4) return (idx >> 1) & 3;
    if ((count & 1) == 0 && count >= 2) return (idx >> 2) & 1;
    return 0;
}

__aicore__ inline void DwLoadF32SliceToUb(
    __ubuf__ float* dst, GM_ADDR srcGm, int startElem, int countElems, int totalElems, int& leadElems, uint8_t& blocks32B)
{
    const int startByte = (startElem * 4) & ~31;
    const int endByte = ((startElem + countElems) * 4 + 31) & ~31;
    if (endByte <= totalElems * 4) {
        leadElems = (startElem * 4 - startByte) >> 2;
        blocks32B = uint8_t((endByte - startByte) >> 5);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(dst),
                        reinterpret_cast<__gm__ void*>(srcGm + startByte),
                        0, uint16_t(1), uint16_t(blocks32B), uint16_t(0), uint16_t(0));
    } else {
        leadElems = 0;
        blocks32B = uint8_t((countElems + 7) >> 3);
        copy_gm_to_ubuf_align_b32(dst, reinterpret_cast<__gm__ float*>(srcGm) + startElem,
                                  0, uint16_t(1), uint32_t(countElems * 4), 0, 0, 0, 0);
    }
}

__aicore__ inline void DwLoadF16SliceToUb(
    __ubuf__ half* dst, GM_ADDR srcGm, int startElem, int countElems, int totalElems, int& leadElems, uint8_t& brcbReps)
{
    const int startByte = (startElem * 2) & ~31;
    const int endByte = ((startElem + countElems) * 2 + 31) & ~31;
    if (endByte <= totalElems * 2) {
        leadElems = (startElem * 2 - startByte) >> 1;
        const uint16_t blocks = uint16_t((endByte - startByte) >> 5);
        brcbReps = uint8_t((leadElems + countElems + 7) >> 3);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(dst),
                        reinterpret_cast<__gm__ void*>(srcGm + startByte),
                        0, uint16_t(1), blocks, uint16_t(0), uint16_t(0));
    } else {
        leadElems = 0;
        brcbReps = uint8_t((countElems + 7) >> 3);
        copy_gm_to_ubuf_align_b16(dst, reinterpret_cast<__gm__ half*>(srcGm) + startElem,
                                  0, uint16_t(1), uint32_t(countElems * 2), 0, 0, 0, 0);
    }
}

namespace NsDepthwiseConv2D {
template<bool SingleBatch=false,int StaticWidth=0,int StaticHeight=0> __aicore__ inline void DepthwiseSmallEntryValue(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,uint64_t packed0,uint64_t packed1){
    const int32_t n=SingleBatch?1:(packed0&255),c=(packed0>>8)&255,h=StaticHeight?StaticHeight:((packed0>>16)&255),width=StaticWidth?StaticWidth:((packed0>>24)&255);
    const int32_t hasBias=(packed1>>48)&255,plane=h*width;
    const int32_t task=GetBlockIdx(),channel=task/n,nc=(task%n)*c+channel;
    GlobalTensor<float>xgm,wgm,bgm,ygm;xgm.SetGlobalBuffer((__gm__ float*)x);wgm.SetGlobalBuffer((__gm__ float*)w);bgm.SetGlobalBuffer((__gm__ float*)b);ygm.SetGlobalBuffer((__gm__ float*)y);
    LocalTensor<float>v0(TPosition::VECCALC,0,512),v1(TPosition::VECCALC,2048,512),v2(TPosition::VECCALC,4096,512);
    LocalTensor<float>acc(TPosition::VECCALC,8192,512),weights(TPosition::VECCALC,10240,16),bias(TPosition::VECCALC,10304,8);
    DataCopyPad(weights,wgm[channel*9],DataCopyExtParams{1,36,0,0,0},DataCopyPadExtParams<float>{true,0,7,0.0f});
    if(hasBias)DataCopyPad(bias,bgm[channel],DataCopyExtParams{1,4,0,0,0},DataCopyPadExtParams<float>{true,0,7,0.0f});
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    const int64_t total=int64_t(n)*c*plane;
    #pragma unroll
    for(int32_t order=0;order<3;++order){
        const int32_t kw=order==0?1:order==1?0:2;
        auto target=kw==0?v0:kw==1?v1:v2;
        if(kw==1){DataCopy(target,xgm[int64_t(nc)*plane],plane);}
        else {const int64_t start=int64_t(nc)*plane+kw-1;const int32_t left=start<0?-start:0,right=start+plane>total?start+plane-total:0;DataCopyPad(target,xgm[start+left],DataCopyExtParams{1,uint32_t((plane-left-right)*4),0,0,0},DataCopyPadExtParams<float>{true,uint8_t(left),uint8_t(right),0.0f});}
    }
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);const float bv=hasBias?DwCoefficientRead(bias,0):0.0f;
    const float a0=DwCoefficientRead(weights,0),a1=DwCoefficientRead(weights,1),a2=DwCoefficientRead(weights,2);
    const float a3=DwCoefficientRead(weights,3),a4=DwCoefficientRead(weights,4),a5=DwCoefficientRead(weights,5);
    const float a6=DwCoefficientRead(weights,6),a7=DwCoefficientRead(weights,7),a8=DwCoefficientRead(weights,8);
    Sync<HardEvent::MTE2_V>();
    if constexpr(StaticWidth==16){
        SetMaskNorm();SetVectorMask<float>(0,uint64_t(0x0001000100010001));
        Duplicate<float,false>(v0,0.0f,uint64_t(64),uint8_t((h+3)/4),uint16_t(1),uint8_t(8));
        SetVectorMask<float>(0,uint64_t(0x8000800080008000));
        Duplicate<float,false>(v2,0.0f,uint64_t(64),uint8_t((h+3)/4),uint16_t(1),uint8_t(8));PipeBarrier<PIPE_V>();
        ResetMask();SetMaskNorm();
    }else{ZeroSpatialColumns(v0,h,width,uint64_t(1));ZeroSpatialColumns(v2,h,width,uint64_t(1)<<(width-1));}
    SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(width));
    Duplicate<float,false>(acc,0.0f,uint64_t(64),uint8_t(1),uint16_t(1),uint8_t(8));PipeBarrier<PIPE_V>();
    SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(plane-width));
    Muls<float,false>(acc[width],v0,a0,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
    Axpy<float,float,false>(acc[width],v1,a1,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
    Axpy<float,float,false>(acc[width],v2,a2,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
    SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(plane));
    Axpy<float,float,false>(acc,v0,a3,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
    Axpy<float,float,false>(acc,v1,a4,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
    Axpy<float,float,false>(acc,v2,a5,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
    SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(plane-width));
    Axpy<float,float,false>(acc,v0[width],a6,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
    Axpy<float,float,false>(acc,v1[width],a7,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
    Axpy<float,float,false>(acc,v2[width],a8,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
    if(hasBias){SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(plane));Adds<float,false>(acc,acc,bv,plane);}
    ResetMask();SetMaskNorm();
    Sync<HardEvent::V_MTE3>();DataCopy(ygm[int64_t(nc)*plane],acc,plane);Sync<HardEvent::MTE3_V>();
}
template<bool SingleBatch=false,int StaticWidth=0,int StaticHeight=0> __aicore__ inline void DepthwiseTinyPaddedValue(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,uint64_t packed0,uint64_t packed1){
    const int32_t n=SingleBatch?1:(packed0&255),c=(packed0>>8)&255,h=StaticHeight?StaticHeight:((packed0>>16)&255),width=StaticWidth?StaticWidth:((packed0>>24)&255);
    const int32_t hasBias=(packed1>>48)&255,plane=h*width;
    const int32_t task=GetBlockIdx(),channel=task/n,nc=(task%n)*c+channel;
    GlobalTensor<float>xgm,wgm,bgm,ygm;xgm.SetGlobalBuffer((__gm__ float*)x);wgm.SetGlobalBuffer((__gm__ float*)w);bgm.SetGlobalBuffer((__gm__ float*)b);ygm.SetGlobalBuffer((__gm__ float*)y);
    LocalTensor<float>v0(TPosition::VECCALC,0,520),v1(TPosition::VECCALC,2112,512),rightRaw(TPosition::VECCALC,4192,520);auto v2=rightRaw[8];
    LocalTensor<float>acc(TPosition::VECCALC,8192,512),weights(TPosition::VECCALC,10240,16),bias(TPosition::VECCALC,10304,8);
    DataCopyPad(weights,wgm[channel*9],DataCopyExtParams{1,36,0,0,0},DataCopyPadExtParams<float>{true,0,7,0.0f});
    if(hasBias)DataCopyPad(bias,bgm[channel],DataCopyExtParams{1,4,0,0,0},DataCopyPadExtParams<float>{true,0,7,0.0f});
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    // All payloads come from the current plane. Padding forms aligned shifts;
    // the existing spatial-column masks remove inter-row neighbors.
    const int64_t origin=int64_t(nc)*plane;
    DataCopy(v1,xgm[origin],plane);
    DataCopyPad(v0,xgm[origin],DataCopyExtParams{1,uint32_t(plane*4),0,0,0},
        DataCopyPadExtParams<float>{true,1,7,0.0f});
    DataCopyPad(rightRaw,xgm[origin],DataCopyExtParams{1,uint32_t(plane*4),0,0,0},
        DataCopyPadExtParams<float>{true,7,1,0.0f});
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);const float bv=hasBias?DwCoefficientRead(bias,0):0.0f;
    const float a0=DwCoefficientRead(weights,0),a1=DwCoefficientRead(weights,1),a2=DwCoefficientRead(weights,2);
    const float a3=DwCoefficientRead(weights,3),a4=DwCoefficientRead(weights,4),a5=DwCoefficientRead(weights,5);
    const float a6=DwCoefficientRead(weights,6),a7=DwCoefficientRead(weights,7),a8=DwCoefficientRead(weights,8);
    Sync<HardEvent::MTE2_V>();
    if constexpr(StaticWidth==8){
        SetMaskNorm();SetVectorMask<float>(0,uint64_t(0x0101010101010101));
        Duplicate<float,false>(v0,0.0f,uint64_t(64),uint8_t((h+7)/8),uint16_t(1),uint8_t(8));
        SetVectorMask<float>(0,uint64_t(0x8080808080808080));
        Duplicate<float,false>(v2,0.0f,uint64_t(64),uint8_t((h+7)/8),uint16_t(1),uint8_t(8));PipeBarrier<PIPE_V>();
        ResetMask();SetMaskNorm();
    }else if constexpr(StaticWidth==16){
        SetMaskNorm();SetVectorMask<float>(0,uint64_t(0x0001000100010001));
        Duplicate<float,false>(v0,0.0f,uint64_t(64),uint8_t((h+3)/4),uint16_t(1),uint8_t(8));
        SetVectorMask<float>(0,uint64_t(0x8000800080008000));
        Duplicate<float,false>(v2,0.0f,uint64_t(64),uint8_t((h+3)/4),uint16_t(1),uint8_t(8));PipeBarrier<PIPE_V>();
        ResetMask();SetMaskNorm();
    }else{ZeroSpatialColumns(v0,h,width,uint64_t(1));ZeroSpatialColumns(v2,h,width,uint64_t(1)<<(width-1));}
    SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(width));
    Duplicate<float,false>(acc,0.0f,uint64_t(64),uint8_t(1),uint16_t(1),uint8_t(8));PipeBarrier<PIPE_V>();
    SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(plane-width));
    Muls<float,false>(acc[width],v0,a0,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
    Axpy<float,float,false>(acc[width],v1,a1,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
    Axpy<float,float,false>(acc[width],v2,a2,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
    SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(plane));
    Axpy<float,float,false>(acc,v0,a3,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
    Axpy<float,float,false>(acc,v1,a4,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
    Axpy<float,float,false>(acc,v2,a5,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
    SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(plane-width));
    Axpy<float,float,false>(acc,v0[width],a6,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
    Axpy<float,float,false>(acc,v1[width],a7,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
    Axpy<float,float,false>(acc,v2[width],a8,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
    if(hasBias){SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(plane));Adds<float,false>(acc,acc,bv,plane);}
    ResetMask();SetMaskNorm();
    Sync<HardEvent::V_MTE3>();DataCopy(ygm[int64_t(nc)*plane],acc,plane);Sync<HardEvent::MTE3_V>();
}


template<int Width,int Height,bool HasBias>
__aicore__ inline void DepthwiseTinyFirstTap(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR tiling = nullptr)
{
    (void)tiling;
    static_assert((Width == 8 || Width == 16) && (Height == Width), "One plane per owner");
    if constexpr (Width == 16) {
        // v107h C03 (bdim=c/2=8): wUb/bUb FIRST via MTE2_S (ZERO scalar GM reads!) + HW MTE2 shift
        // + direct disjoint vector_dup boundary clear (vc 0.30->0.25us) + Wave-4 fused vadds bias + 0%-BG/0%-bank acc layout
        constexpr int Plane = 256;
        constexpr int ChStride = 288;
        const uint32_t blk = GetBlockIdx();
        const int totalCh = int(GetBlockNum()) * 2;
        const uint32_t baseCh = blk * 2u;
        auto* xGm = reinterpret_cast<__gm__ float*>(x) + int64_t(baseCh) * Plane;
        auto* yGm = reinterpret_cast<__gm__ float*>(y) + int64_t(baseCh) * Plane;

        auto* centerPtr   = reinterpret_cast<__ubuf__ float*>(256ULL);    // %512==256 (+16=%512==320, +32=%512==384)
        auto* leftPtr     = reinterpret_cast<__ubuf__ float*>(2816ULL);   // %512==256
        auto* rightRaw    = reinterpret_cast<__ubuf__ float*>(5344ULL);
        auto* rightPtr    = rightRaw + 8;                                 // 5376 (%512==256)
        auto* acc0_0      = reinterpret_cast<__ubuf__ float*>(65536ULL);  // %512==0   (+256B opp of +0 %512==256!)
        auto* acc0_1      = reinterpret_cast<__ubuf__ float*>(66560ULL);  // %512==0
        auto* acc2_0      = reinterpret_cast<__ubuf__ float*>(67712ULL);  // %512==128 (+256B opp of +32 %512==384!)
        auto* acc2_1      = reinterpret_cast<__ubuf__ float*>(68736ULL);  // %512==128
        auto* acc1Base    = reinterpret_cast<__ubuf__ float*>(131136ULL); // %512==64  (+256B opp of +16 %512==320!)
        auto* wUb         = reinterpret_cast<__ubuf__ float*>(135168ULL); // Slab 2, disjoint from Slab 0 MTE2!
        auto* bUb         = reinterpret_cast<__ubuf__ float*>(135424ULL); // Slab 2

        int wLead = 0, bLead = 0;
        uint8_t wBlk = 3, bBlk = 1;
        set_mov_pad_val(uint64_t(0));
        copy_gm_to_ubuf_align_b32(centerPtr + 16, xGm, 0, uint16_t(2), uint32_t(1024),
                                  uint8_t(0), uint8_t(0), uint32_t(0), uint32_t(4));
        copy_gm_to_ubuf_align_b32(leftPtr + 16, xGm, 0, uint16_t(2), uint32_t(1024),
                                  uint8_t(1), uint8_t(7), uint32_t(0), uint32_t(3));
        copy_gm_to_ubuf_align_b32(rightRaw + 16, xGm, 0, uint16_t(2), uint32_t(1024),
                                  uint8_t(7), uint8_t(1), uint32_t(0), uint32_t(3));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        DwLoadF32SliceToUb(wUb, w, int(baseCh) * 9, 18, totalCh * 9, wLead, wBlk);
        if constexpr (HasBias) {
            DwLoadF32SliceToUb(bUb, b, int(baseCh), 2, totalCh, bLead, bBlk);
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID3);

        // Pre-zero disjoint guard rows during MTE2 flight (ZERO prologue PipeBarrier!)
        set_mask_norm();
        set_vector_mask(0, uint64_t(0xFFFFULL));
        vector_dup(centerPtr,                  0.0f, 1, 1, 1, 8, 0);
        vector_dup(centerPtr + ChStride + 272, 0.0f, 1, 1, 1, 8, 0);
        vector_dup(leftPtr,                    0.0f, 1, 1, 1, 8, 0);
        vector_dup(rightPtr  + ChStride + 272, 0.0f, 1, 1, 1, 8, 0);
        set_vector_mask(0, uint64_t(0xFFFFFFFFULL));
        vector_dup(centerPtr + 272,            0.0f, 1, 1, 1, 8, 0);

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        // Disjoint 1-port vector_dup clears for cols 0/15 + DMA-overwritten guards (0% bank conflict!)
        set_vector_mask(0, uint64_t(0x0001000100010001ULL));
        vector_dup(leftPtr + 16,            0.0f, uint8_t(4), 1, 1, 8, 0);
        vector_dup(leftPtr + ChStride + 16, 0.0f, uint8_t(4), 1, 1, 8, 0);
        set_vector_mask(0, uint64_t(0x8000800080008000ULL));
        vector_dup(rightPtr + 16,            0.0f, uint8_t(4), 1, 1, 8, 0);
        vector_dup(rightPtr + ChStride + 16, 0.0f, uint8_t(4), 1, 1, 8, 0);
        set_vector_mask(0, uint64_t(0xFFFFFFFFULL));
        vector_dup(leftPtr  + 272, 0.0f, 1, 1, 1, 8, 0);
        vector_dup(rightPtr + 272, 0.0f, 1, 1, 1, 8, 0);
        set_vector_mask(0, uint64_t(0xFFFFULL));
        vector_dup(rightPtr,                   0.0f, 1, 1, 1, 8, 0);
        vector_dup(leftPtr  + ChStride + 272,  0.0f, 1, 1, 1, 8, 0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
        const auto* cw = wUb + wLead;
        float wv[18];
        #pragma unroll
        for (int i = 0; i < 18; ++i) wv[i] = float(cw[i]);
        float bv0 = 0.0f, bv1 = 0.0f;
        if constexpr (HasBias) {
            bv0 = float(bUb[bLead]);
            bv1 = float(bUb[bLead + 1]);
        }
        PipeBarrier<PIPE_V>();

        // 6-Acc interleaved k=0 & k=1 + Wave-4 fused vadds bias
        set_vector_mask(0, ~uint64_t(0));
        auto* c0 = centerPtr;           auto* c1 = centerPtr + ChStride;
        auto* l0 = leftPtr;             auto* l1 = leftPtr   + ChStride;
        auto* r0 = rightPtr;            auto* r1 = rightPtr  + ChStride;
        auto* a1_0 = acc1Base;          auto* a1_1 = acc1Base + Plane;
        vmuls(acc0_0, l0,      wv[0],  uint8_t(4), 1, 1, 8, 8);
        vmuls(a1_0,   l0 + 16, wv[3],  uint8_t(4), 1, 1, 8, 8);
        vmuls(acc2_0, l0 + 32, wv[6],  uint8_t(4), 1, 1, 8, 8);
        vmuls(acc0_1, l1,      wv[9],  uint8_t(4), 1, 1, 8, 8);
        vmuls(a1_1,   l1 + 16, wv[12], uint8_t(4), 1, 1, 8, 8);
        vmuls(acc2_1, l1 + 32, wv[15], uint8_t(4), 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vaxpy(acc0_0, c0,      wv[1],  uint8_t(4), 1, 1, 8, 8);
        vaxpy(a1_0,   c0 + 16, wv[4],  uint8_t(4), 1, 1, 8, 8);
        vaxpy(acc2_0, c0 + 32, wv[7],  uint8_t(4), 1, 1, 8, 8);
        vaxpy(acc0_1, c1,      wv[10], uint8_t(4), 1, 1, 8, 8);
        vaxpy(a1_1,   c1 + 16, wv[13], uint8_t(4), 1, 1, 8, 8);
        vaxpy(acc2_1, c1 + 32, wv[16], uint8_t(4), 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vaxpy(acc0_0, r0,      wv[2],  uint8_t(4), 1, 1, 8, 8);
        vaxpy(a1_0,   r0 + 16, wv[5],  uint8_t(4), 1, 1, 8, 8);
        vaxpy(acc2_0, r0 + 32, wv[8],  uint8_t(4), 1, 1, 8, 8);
        vaxpy(acc0_1, r1,      wv[11], uint8_t(4), 1, 1, 8, 8);
        vaxpy(a1_1,   r1 + 16, wv[14], uint8_t(4), 1, 1, 8, 8);
        vaxpy(acc2_1, r1 + 32, wv[17], uint8_t(4), 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vadd(a1_0, a1_0, acc0_0, uint8_t(4), 1, 1, 1, 8, 8, 8);
        vadd(a1_1, a1_1, acc0_1, uint8_t(4), 1, 1, 1, 8, 8, 8);
        if constexpr (HasBias) {
            vadds(acc2_0, acc2_0, bv0, uint8_t(4), 1, 1, 8, 8);
            vadds(acc2_1, acc2_1, bv1, uint8_t(4), 1, 1, 8, 8);
        }
        PipeBarrier<PIPE_V>();
        vadd(a1_0, a1_0, acc2_0, uint8_t(4), 1, 1, 1, 8, 8, 8);
        vadd(a1_1, a1_1, acc2_1, uint8_t(4), 1, 1, 1, 8, 8, 8);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(yGm),
                        reinterpret_cast<__ubuf__ void*>(acc1Base),
                        0, uint16_t(1), uint16_t(64), uint16_t(0), uint16_t(0));
        set_mask_norm();
        set_vector_mask(uint64_t(-1), uint64_t(-1));
        return;
    }

    // v108b C01 (b=2*C=8, W=8, H=8): 2 row-halves/ch (4 out rows = 32 floats/core) + 1 SINGLE contiguous copy_gm_to_ubuf (5 rows)
    // + MTE2_S wUb/bUb (ZERO scalar GM contention!) + BD=8 wakes DVFS turbo by Launch #6 (1.17us on npu16!)
    constexpr int Plane = 64;
    const uint32_t blk = GetBlockIdx();
    const uint32_t channel = blk >> 1;
    const uint32_t halfId = blk & 1u;
    const int totalCh = int(GetBlockNum()) >> 1;

    auto* xGm = reinterpret_cast<__gm__ float*>(x) + int64_t(channel) * Plane + (halfId ? 24 : 0);
    auto* yGm = reinterpret_cast<__gm__ float*>(y) + int64_t(channel) * Plane + (halfId ? 32 : 0);

    auto* centerPtr = reinterpret_cast<__ubuf__ float*>(224ULL);    // +8f=256 (%512==256), +16f=288, +24f=320
    auto* maskLPtr  = reinterpret_cast<__ubuf__ uint32_t*>(4096ULL);
    auto* maskRPtr  = reinterpret_cast<__ubuf__ uint32_t*>(4224ULL);
    auto* leftPtr   = reinterpret_cast<__ubuf__ float*>(65792ULL);  // %512==256 (+8f=288, +16f=320)
    auto* rightPtr  = reinterpret_cast<__ubuf__ float*>(67840ULL);  // %512==256 (+8f=288, +16f=320)
    auto* acc0Ptr   = reinterpret_cast<__ubuf__ float*>(131072ULL); // %512==0   (+256B opp of 256!)
    auto* acc1Ptr   = reinterpret_cast<__ubuf__ float*>(131616ULL); // %512==32  (+256B opp of 288!)
    auto* acc2Ptr   = reinterpret_cast<__ubuf__ float*>(132160ULL); // %512==64  (+256B opp of 320!)
    auto* wUb       = reinterpret_cast<__ubuf__ float*>(135168ULL); // Slab 2
    auto* bUb       = reinterpret_cast<__ubuf__ float*>(135424ULL); // Slab 2

    int wLead = 0, bLead = 0;
    uint8_t wBlk = 2, bBlk = 1;
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(centerPtr + (halfId ? 8 : 16)),
                    reinterpret_cast<__gm__ void*>(xGm),
                    0, uint16_t(1), uint16_t(5), uint16_t(0), uint16_t(0));
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    DwLoadF32SliceToUb(wUb, w, int(channel) * 9, 9, totalCh * 9, wLead, wBlk);
    if constexpr (HasBias) {
        DwLoadF32SliceToUb(bUb, b, int(channel), 1, totalCh, bLead, bBlk);
    }
    SetFlag<HardEvent::MTE2_S>(EVENT_ID3);

    set_mask_norm();
    if (halfId == 0u) {
        set_vector_mask(0, uint64_t(0xFFFFULL));
        vector_dup(centerPtr, 0.0f, 1, 1, 1, 8, 0);
        set_vector_mask(0, uint64_t(0xFFULL));
        vector_dup(centerPtr + 56, 0.0f, 1, 1, 1, 8, 0);
    } else {
        set_vector_mask(0, uint64_t(0xFFULL));
        vector_dup(centerPtr, 0.0f, 1, 1, 1, 8, 0);
        set_vector_mask(0, uint64_t(0xFFFFULL));
        vector_dup(centerPtr + 48, 0.0f, 1, 1, 1, 8, 0);
    }
    set_vector_mask(0, uint64_t(0xFFFEULL));
    vector_dup(maskLPtr, ~uint32_t(0), 1, 1, 1, 8, 0);
    vector_dup(maskRPtr, ~uint32_t(0), 1, 1, 1, 8, 0);
    PipeBarrier<PIPE_V>();
    set_vector_mask(0, uint64_t(1ULL));
    vector_dup(maskLPtr, uint32_t(0xFFFFFF80u), 1, 1, 1, 8, 0);
    vector_dup(maskRPtr, uint32_t(0xFFFFFFFEu), 1, 1, 1, 8, 0);
    PipeBarrier<PIPE_V>();

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    set_mask_count();
    set_vector_mask(0, uint64_t(55));
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(leftPtr),
              reinterpret_cast<__ubuf__ uint32_t*>(centerPtr),
              maskLPtr, uint8_t(1), uint8_t(1), uint8_t(0), uint16_t(8), uint16_t(0));
    set_vector_mask(0, uint64_t(49));
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(rightPtr),
              reinterpret_cast<__ubuf__ uint32_t*>(centerPtr + 8),
              maskRPtr, uint8_t(1), uint8_t(1), uint8_t(0), uint16_t(8), uint16_t(0));
    PipeBarrier<PIPE_V>();

    set_mask_norm();
    set_vector_mask(0, uint64_t(0x0000010101010101ULL));
    vector_dup(leftPtr,  0.0f, 1, 1, 1, 8, 0);
    set_vector_mask(0, uint64_t(0x0000808080808080ULL));
    vector_dup(rightPtr, 0.0f, 1, 1, 1, 8, 0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
    const auto* cw = wUb + wLead;
    float w0 = float(cw[0]), w1 = float(cw[1]), w2 = float(cw[2]);
    float w3 = float(cw[3]), w4 = float(cw[4]), w5 = float(cw[5]);
    float w6 = float(cw[6]), w7 = float(cw[7]), w8 = float(cw[8]);
    float bv = 0.0f;
    if constexpr (HasBias) bv = float(bUb[bLead]);
    PipeBarrier<PIPE_V>();

    set_vector_mask(0, uint64_t(0xFFFFFFFFULL));
    vmuls(acc0Ptr, leftPtr,      w0, 1, 1, 1, 8, 8);
    vmuls(acc1Ptr, leftPtr + 8,  w3, 1, 1, 1, 8, 8);
    vmuls(acc2Ptr, leftPtr + 16, w6, 1, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    vaxpy(acc0Ptr, centerPtr + 8,  w1, 1, 1, 1, 8, 8);
    vaxpy(acc1Ptr, centerPtr + 16, w4, 1, 1, 1, 8, 8);
    vaxpy(acc2Ptr, centerPtr + 24, w7, 1, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    vaxpy(acc0Ptr, rightPtr,      w2, 1, 1, 1, 8, 8);
    vaxpy(acc1Ptr, rightPtr + 8,  w5, 1, 1, 1, 8, 8);
    vaxpy(acc2Ptr, rightPtr + 16, w8, 1, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    vadd(acc1Ptr, acc1Ptr, acc0Ptr, 1, 1, 1, 1, 8, 8, 8);
    if constexpr (HasBias) vadds(acc2Ptr, acc2Ptr, bv, 1, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    vadd(acc1Ptr, acc1Ptr, acc2Ptr, 1, 1, 1, 1, 8, 8, 8);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(yGm),
                    reinterpret_cast<__ubuf__ void*>(acc1Ptr),
                    0, uint16_t(1), uint16_t(4), uint16_t(0), uint16_t(0));
    set_mask_norm();
    set_vector_mask(uint64_t(-1), uint64_t(-1));
}

template<int StaticBatchLog=-1,int StaticBias=-1> __aicore__ inline void DepthwiseSmallHalfEntryValue(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,uint64_t packed0,uint64_t packed1){
    constexpr int BatchShift=StaticBatchLog<0?0:StaticBatchLog;
    const int32_t n=StaticBatchLog<0?(packed0&255):(1<<BatchShift),c=StaticBatchLog<0?((packed0>>8)&255):(GetBlockNum()>>BatchShift),h=(packed0>>16)&255,width=(packed0>>24)&255;
    const int32_t oh=(packed0>>32)&255,ow=(packed0>>40)&255,pitch=(packed0>>48)&255,cores=(packed0>>56)&255;
    const int32_t rawSpan=packed1&65535,maskWords=(packed1>>16)&65535,pad=(packed1>>32)&255,dilation=(packed1>>40)&255,hasBias=StaticBias<0?((packed1>>48)&255):StaticBias;
    const int32_t plane=h*width,count=h*pitch,lanes=oh*pitch,outputCount=oh*ow,total=n*c,block=GetBlockIdx(),quotient=total/cores,remainder=total%cores;
    const int32_t begin=StaticBatchLog<0?(block*quotient+(block<remainder?block:remainder)):block,end=StaticBatchLog<0?(begin+quotient+(block<remainder)):(block+1),firstChannel=begin/n,channels=StaticBatchLog<0?((end-1)/n-firstChannel+1):1;
    GlobalTensor<half>xgm,wgm,ygm;GlobalTensor<float>bgm;GlobalTensor<uint32_t>metaGm;
    xgm.SetGlobalBuffer((__gm__ half*)x);wgm.SetGlobalBuffer((__gm__ half*)w);bgm.SetGlobalBuffer((__gm__ float*)b);ygm.SetGlobalBuffer((__gm__ half*)y);metaGm.SetGlobalBuffer((__gm__ uint32_t*)(tiling+sizeof(DwHeader)));
    LocalTensor<uint32_t>meta(TPosition::VECCALC,0,2048);
    LocalTensor<half>raw0(TPosition::VECCALC,8192,2048),raw1(TPosition::VECCALC,12288,2048),packed(TPosition::VECCALC,16384,3072),output(TPosition::VECCALC,26624,1024),weights(TPosition::VECCALC,28672,32);
    LocalTensor<float>acc(TPosition::VECCALC,22528,1024),bias(TPosition::VECCALC,28736,8);
    const int32_t weightCount=channels*9,weightRounded=(weightCount+15)/16*16;
    if constexpr(StaticBatchLog>=0){
    DataCopyPad(weights,wgm[firstChannel*9],DataCopyExtParams{1,uint32_t(weightCount*2),0,0,0},DataCopyPadExtParams<half>{true,0,uint8_t(weightRounded-weightCount),half(0)});
    if(hasBias)DataCopyPad(bias,bgm[firstChannel],DataCopyExtParams{1,uint32_t(channels*4),0,0,0},DataCopyPadExtParams<float>{true,0,uint8_t(8-channels),0.0f});
    }
    Duplicate(raw0,half(0),rawSpan);if(end-begin>1)Duplicate(raw1,half(0),rawSpan);Sync<HardEvent::V_MTE2>();
    DataCopy(meta,metaGm,count+maskWords);
    if constexpr(StaticBatchLog<0){
    DataCopyPad(weights,wgm[firstChannel*9],DataCopyExtParams{1,uint32_t(weightCount*2),0,0,0},DataCopyPadExtParams<half>{true,0,uint8_t(weightRounded-weightCount),half(0)});
    if(hasBias)DataCopyPad(bias,bgm[firstChannel],DataCopyExtParams{1,uint32_t(channels*4),0,0,0},DataCopyPadExtParams<float>{true,0,uint8_t(8-channels),0.0f});
    }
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


}

template<uint32_t Mode,bool SingleBatch=false,int StaticWidth=0,int StaticHeight=0> __aicore__ inline void dw_tiny_value_entry(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,uint64_t packed0,uint64_t packed1){
    AscendC::InitSocState();
    if constexpr(Mode==30)NsDepthwiseConv2D::DepthwiseSmallHalfEntryValue(x,w,b,y,tiling,packed0,packed1);
    else NsDepthwiseConv2D::DepthwiseSmallEntryValue<SingleBatch,StaticWidth,StaticHeight>(x,w,b,y,tiling,packed0,packed1);
}

template<bool SingleBatch=false,int StaticWidth=8,int StaticHeight=0> __aicore__ inline void dw_tiny_padded_entry(
    GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,uint64_t packed0,uint64_t packed1){
    AscendC::InitSocState();NsDepthwiseConv2D::DepthwiseTinyPaddedValue<SingleBatch,StaticWidth,StaticHeight>(x,w,b,y,tiling,packed0,packed1);
}

template<int K,int Pitch,int TileRows> __aicore__ inline void DwStencilLoad(AscendC::LocalTensor<float> raw,
    AscendC::GlobalTensor<float> xgm,int64_t nc,int h,int width,int64_t tensorElements){
    using namespace AscendC;
    constexpr int Plane=TileRows*Pitch;const int actualPlane=h*width;
    if(width==Pitch){
        #pragma unroll
        for(int kw=0;kw<K;++kw){
            const int64_t start=nc*actualPlane+kw-K/2;
            const int left=start<0?-start:0,right=start+actualPlane>tensorElements?start+actualPlane-tensorElements:0;
            if(kw==K/2)DataCopy(raw[kw*Plane],xgm[start],actualPlane);
            else DataCopyPad(raw[kw*Plane],xgm[start+left],DataCopyExtParams{1,uint32_t((actualPlane-left-right)*4),0,0,0},
                DataCopyPadExtParams<float>{true,uint8_t(left),uint8_t(right),0.0f});
        }
    }else{
        #pragma unroll
        for(int kw=0;kw<K;++kw){
            const int dx=kw-K/2,left=dx<0?-dx:0,source=dx>0?dx:0;
            const int available=width-source,copied=available<Pitch-left?available:Pitch-left,trailing=Pitch-left-copied;
            DataCopyPad(raw[kw*Plane],xgm[nc*actualPlane+source],
                DataCopyExtParams{uint16_t(h),uint32_t(copied*4),uint32_t((width-copied)*4),uint32_t(trailing/8),0},
                DataCopyPadExtParams<float>{true,uint8_t(left),uint8_t(trailing%8),0.0f});
        }
    }
}
template<int K,int Pitch,int TileRows,int KH> __aicore__ inline void DwStencilRow(AscendC::LocalTensor<float> acc,
    AscendC::LocalTensor<float> packed,AscendC::LocalTensor<float> coefficients){
    using namespace AscendC;
    constexpr int Ow=Pitch/2,View=(TileRows+2*(K/2))*Ow,Dy=KH-K/2;
    constexpr int First=Dy<0?(-Dy+1)/2:0,Unclipped=(TileRows-1-Dy)/2+1,Last=Unclipped<TileRows/2?Unclipped:TileRows/2,Rows=Last-First;
    const float w0=NsDepthwiseConv2D::DwCoefficientRead(coefficients,KH*K);
    const float w1=NsDepthwiseConv2D::DwCoefficientRead(coefficients,KH*K+1);
    const float w2=NsDepthwiseConv2D::DwCoefficientRead(coefficients,KH*K+2);
    float w3=0,w4=0;if constexpr(K==5){w3=NsDepthwiseConv2D::DwCoefficientRead(coefficients,KH*K+3);w4=NsDepthwiseConv2D::DwCoefficientRead(coefficients,KH*K+4);}
    #pragma unroll
    for(int kw=0;kw<K;++kw){
        const float weight=kw==0?w0:kw==1?w1:kw==2?w2:kw==3?w3:w4;
        if(KH==0 && kw==0){
            Muls<float,false>(acc[First*Ow],packed[kw*View+(2*First+KH)*Ow],weight,uint64_t(64),uint8_t(Rows),
                UnaryRepeatParams{1,1,uint8_t(Ow/8),uint8_t(2*Ow/8)});
        }else{
            Axpy<float,float,false>(acc[First*Ow],packed[kw*View+(2*First+KH)*Ow],weight,uint64_t(64),uint8_t(Rows),
                UnaryRepeatParams{1,1,uint8_t(Ow/8),uint8_t(2*Ow/8)});
        }
        PipeBarrier<PIPE_V>();
    }
}
template<int K,int Pitch,int TileRows,bool SingleBatch=false> __aicore__ inline void DwStencilPacket(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,uint64_t attributes){
    using namespace AscendC;
    const int n=SingleBatch?1:(attributes&65535),c=(attributes>>16)&65535,h=(attributes>>32)&255,width=(attributes>>40)&255;
    const int control=(attributes>>48)&255,cores=control>>1,hasBias=control&1;
    constexpr int Ow=Pitch/2,Plane=TileRows*Pitch,RawCount=K*Plane,Slots=K==3?2:1,View=(TileRows+2*(K/2))*Ow;
    constexpr int PackedBase=RawCount*Slots*4+32,AccBase=PackedBase+K*View*4+32;
    constexpr int WeightBase=AccBase+(TileRows/2)*Ow*4+32,BiasBase=WeightBase+960;
    static_assert(BiasBase+128<188416,"retain SDK8KiB scratch");
    LocalTensor<float> raw0(TPosition::VECCALC,0,RawCount),raw1(TPosition::VECCALC,(Slots-1)*RawCount*4,RawCount);
    LocalTensor<float> packed(TPosition::VECCALC,PackedBase,K*View),acc(TPosition::VECCALC,AccBase,(TileRows/2)*Ow);
    LocalTensor<float> weights(TPosition::VECCALC,WeightBase,240),bias(TPosition::VECCALC,BiasBase,32);
    GlobalTensor<float>xgm,wgm,bgm,ygm;xgm.SetGlobalBuffer((__gm__ float*)x);wgm.SetGlobalBuffer((__gm__ float*)w);
    bgm.SetGlobalBuffer((__gm__ float*)b);ygm.SetGlobalBuffer((__gm__ float*)y);
    const int total=n*c,block=GetBlockIdx(),q=SingleBatch?int(attributes&255):total/cores,r=SingleBatch?int((attributes>>8)&255):total%cores,begin=block*q+(block<r?block:r),end=begin+q+(block<r);
    const int firstChannel=begin/n,channels=(end-1)/n-firstChannel+1;
    const bool cache=channels*K*K<=240 && channels<=32;const int wc=cache?channels*K*K:K*K;
    DataCopyPad(weights,wgm[firstChannel*K*K],DataCopyExtParams{1,uint32_t(wc*4),0,0,0},
        DataCopyPadExtParams<float>{true,0,uint8_t((wc+7)/8*8-wc),0.0f});
    if(hasBias)DataCopyPad(bias,bgm[firstChannel],DataCopyExtParams{1,uint32_t((cache?channels:1)*4),0,0,0},
        DataCopyPadExtParams<float>{true,0,uint8_t(((cache?channels:1)+7)/8*8-(cache?channels:1)),0.0f});
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    if(h<TileRows || width!=Pitch){Duplicate(raw0,0.0f,RawCount);if constexpr(Slots==2){if(end-begin>1)Duplicate(raw1,0.0f,RawCount);}}
    SetMaskNorm();SetVectorMask<float>(0,(uint64_t(1)<<(K*8))-1);
    Duplicate<float,false>(packed,0.0f,uint64_t(64),uint8_t((K/2)*Ow/8),uint16_t(View/8),uint8_t(1));
    Duplicate<float,false>(packed[(TileRows+K/2)*Ow],0.0f,uint64_t(64),uint8_t((K/2)*Ow/8),uint16_t(View/8),uint8_t(1));
    ResetMask();SetMaskNorm();NsDepthwiseConv2D::Sync<HardEvent::V_MTE2>();
    const int64_t tensorElements=int64_t(total)*h*width;
    DwStencilLoad<K,Pitch,TileRows>(raw0,xgm,int64_t(begin%n)*c+begin/n,h,width,tensorElements);
    int slot=0,previous=firstChannel;const int actualOh=(h+1)/2,actualOw=(width+1)/2,outputPlane=actualOh*actualOw;
    for(int task=begin;task<end;++task){
        const int channel=task/n;const int64_t nc=int64_t(task%n)*c+channel;
        if(!cache && channel!=previous){
            NsDepthwiseConv2D::Sync<HardEvent::V_MTE2>();
            DataCopyPad(weights,wgm[channel*K*K],DataCopyExtParams{1,uint32_t(K*K*4),0,0,0},
                DataCopyPadExtParams<float>{true,0,uint8_t((K*K+7)/8*8-K*K),0.0f});
            if(hasBias)DataCopyPad(bias,bgm[channel],DataCopyExtParams{1,4,0,0,0},DataCopyPadExtParams<float>{true,0,7,0.0f});
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        }
        if(task==begin || (!cache && channel!=previous))WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        const float bv=hasBias?NsDepthwiseConv2D::DwCoefficientRead(bias,cache?channel-firstChannel:0):0.0f;
        NsDepthwiseConv2D::Sync<HardEvent::MTE2_V>();auto raw=slot?raw1:raw0;
        #pragma unroll
        for(int kw=0;kw<K;++kw){
            auto target=packed[kw*View+(K/2)*Ow];uint64_t selected=0;
            GatherMask(target,raw[kw*Plane],uint8_t(1),true,uint32_t(Plane),GatherMaskParams{1,1,8,0},selected);PipeBarrier<PIPE_V>();
            if(width==Pitch){
                const int dx=kw-K/2,first=dx<0?(-dx+1)/2:0,last=(Pitch-1-dx)/2+1;
                const uint64_t invalid=NsDepthwiseConv2D::SmallHalfLowMask(Ow)&
                    ~(NsDepthwiseConv2D::SmallHalfLowMask(last)&~NsDepthwiseConv2D::SmallHalfLowMask(first));
                if(invalid)NsDepthwiseConv2D::ZeroSpatialColumns(target,TileRows,Ow,invalid);
            }
        }
        if(task+1<end){const int next=task+1;NsDepthwiseConv2D::Sync<HardEvent::V_MTE2>();
            DwStencilLoad<K,Pitch,TileRows>(slot?raw0:raw1,xgm,int64_t(next%n)*c+next/n,h,width,tensorElements);}
        Duplicate(acc,0.0f,((K/2+1)/2)*Ow);PipeBarrier<PIPE_V>();auto fw=weights[cache?(channel-firstChannel)*K*K:0];
        SetMaskNorm();SetVectorMask<float>(0,(uint64_t(1)<<Ow)-1);
        DwStencilRow<K,Pitch,TileRows,0>(acc,packed,fw);DwStencilRow<K,Pitch,TileRows,1>(acc,packed,fw);DwStencilRow<K,Pitch,TileRows,2>(acc,packed,fw);
        if constexpr(K==5){DwStencilRow<K,Pitch,TileRows,3>(acc,packed,fw);DwStencilRow<K,Pitch,TileRows,4>(acc,packed,fw);}
        if(hasBias){
            SetVectorMask<float>(0,~uint64_t(0));
            Adds<float,false>(acc,acc,bv,uint64_t(64),uint8_t(((TileRows/2)*Ow)/64),UnaryRepeatParams{1,1,8,8});
        }
        ResetMask();SetMaskNorm();
        NsDepthwiseConv2D::Sync<HardEvent::V_MTE3>();
        DataCopyPad(ygm[nc*outputPlane],acc,DataCopyExtParams{uint16_t(actualOh),uint32_t(actualOw*4),uint32_t((Ow-(actualOw+7)/8*8)/8),0,0});
        NsDepthwiseConv2D::Sync<HardEvent::MTE3_V>();if constexpr(Slots==2)slot^=1;previous=channel;
    }
}

template<int K,int Pitch,int TileRows,int KH> __aicore__ inline void DwStencilBlockRow(
    AscendC::LocalTensor<float> acc,AscendC::LocalTensor<float> packed,
    AscendC::LocalTensor<float> coefficients){
    using namespace AscendC;
    static_assert(K==3 && Pitch==32,"two blocks per output row");
    constexpr int Ow=16,View=(TileRows+2)*Ow,First=KH==0?1:0;
    constexpr int Rounds=TileRows/16;
    const float w0=NsDepthwiseConv2D::DwCoefficientRead(coefficients,KH*3);
    const float w1=NsDepthwiseConv2D::DwCoefficientRead(coefficients,KH*3+1);
    const float w2=NsDepthwiseConv2D::DwCoefficientRead(coefficients,KH*3+2);
    #pragma unroll
    for(int kw=0;kw<3;++kw){
        const float weight=kw==0?w0:kw==1?w1:w2;
        #pragma unroll
        for(int part=0;part<2;++part){
            if constexpr(KH==0){
                if(kw==0)Muls<float,false>(acc[First*Ow+part*8],packed[kw*View+(2*First+KH)*Ow+part*8],weight,
                    uint64_t(64),uint8_t(Rounds),UnaryRepeatParams{2,4,16,32});
                else Axpy<float,float,false>(acc[First*Ow+part*8],packed[kw*View+(2*First+KH)*Ow+part*8],weight,
                    uint64_t(64),uint8_t(Rounds),UnaryRepeatParams{2,4,16,32});
            }else{
                Axpy<float,float,false>(acc[part*8],packed[kw*View+KH*Ow+part*8],weight,
                    uint64_t(64),uint8_t(Rounds),UnaryRepeatParams{2,4,16,32});
            }
        }
        PipeBarrier<PIPE_V>();
    }
}
template<int K,int Pitch,int TileRows,bool SingleBatch=false> __aicore__ inline void DwStencilBlockPacket(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,uint64_t attributes){
    using namespace AscendC;
    const int n=SingleBatch?1:(attributes&65535),c=(attributes>>16)&65535,h=(attributes>>32)&255,width=(attributes>>40)&255;
    const int control=(attributes>>48)&255,cores=control>>1,hasBias=control&1;
    constexpr int Ow=Pitch/2,Plane=TileRows*Pitch,RawCount=K*Plane,Slots=K==3?2:1,View=(TileRows+2*(K/2))*Ow;
    constexpr int PackedBase=RawCount*Slots*4+32,AccBase=PackedBase+K*View*4+32;
    constexpr int WeightBase=AccBase+(TileRows/2+1)*Ow*4+32,BiasBase=WeightBase+960;
    static_assert(BiasBase+128<188416,"retain SDK8KiB scratch");
    LocalTensor<float> raw0(TPosition::VECCALC,0,RawCount),raw1(TPosition::VECCALC,(Slots-1)*RawCount*4,RawCount);
    LocalTensor<float> packed(TPosition::VECCALC,PackedBase,K*View),acc(TPosition::VECCALC,AccBase,(TileRows/2+1)*Ow);
    LocalTensor<float> weights(TPosition::VECCALC,WeightBase,240),bias(TPosition::VECCALC,BiasBase,32);
    GlobalTensor<float>xgm,wgm,bgm,ygm;xgm.SetGlobalBuffer((__gm__ float*)x);wgm.SetGlobalBuffer((__gm__ float*)w);
    bgm.SetGlobalBuffer((__gm__ float*)b);ygm.SetGlobalBuffer((__gm__ float*)y);
    const int total=n*c,block=GetBlockIdx(),q=SingleBatch?int(attributes&255):total/cores,r=SingleBatch?int((attributes>>8)&255):total%cores,begin=block*q+(block<r?block:r),end=begin+q+(block<r);
    const int firstChannel=begin/n,channels=(end-1)/n-firstChannel+1;
    const bool cache=channels*K*K<=240 && channels<=32;const int wc=cache?channels*K*K:K*K;
    DataCopyPad(weights,wgm[firstChannel*K*K],DataCopyExtParams{1,uint32_t(wc*4),0,0,0},
        DataCopyPadExtParams<float>{true,0,uint8_t((wc+7)/8*8-wc),0.0f});
    if(hasBias)DataCopyPad(bias,bgm[firstChannel],DataCopyExtParams{1,uint32_t((cache?channels:1)*4),0,0,0},
        DataCopyPadExtParams<float>{true,0,uint8_t(((cache?channels:1)+7)/8*8-(cache?channels:1)),0.0f});
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    if(h<TileRows || width!=Pitch){Duplicate(raw0,0.0f,RawCount);if constexpr(Slots==2){if(end-begin>1)Duplicate(raw1,0.0f,RawCount);}}
    SetMaskNorm();SetVectorMask<float>(0,(uint64_t(1)<<(K*8))-1);
    Duplicate<float,false>(packed,0.0f,uint64_t(64),uint8_t((K/2)*Ow/8),uint16_t(View/8),uint8_t(1));
    Duplicate<float,false>(packed[(TileRows+K/2)*Ow],0.0f,uint64_t(64),uint8_t((K/2)*Ow/8),uint16_t(View/8),uint8_t(1));
    ResetMask();SetMaskNorm();NsDepthwiseConv2D::Sync<HardEvent::V_MTE2>();
    const int64_t tensorElements=int64_t(total)*h*width;
    DwStencilLoad<K,Pitch,TileRows>(raw0,xgm,int64_t(begin%n)*c+begin/n,h,width,tensorElements);
    int slot=0,previous=firstChannel;const int actualOh=(h+1)/2,actualOw=(width+1)/2,outputPlane=actualOh*actualOw;
    for(int task=begin;task<end;++task){
        const int channel=task/n;const int64_t nc=int64_t(task%n)*c+channel;
        if(!cache && channel!=previous){
            NsDepthwiseConv2D::Sync<HardEvent::V_MTE2>();
            DataCopyPad(weights,wgm[channel*K*K],DataCopyExtParams{1,uint32_t(K*K*4),0,0,0},
                DataCopyPadExtParams<float>{true,0,uint8_t((K*K+7)/8*8-K*K),0.0f});
            if(hasBias)DataCopyPad(bias,bgm[channel],DataCopyExtParams{1,4,0,0,0},DataCopyPadExtParams<float>{true,0,7,0.0f});
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        }
        if(task==begin || (!cache && channel!=previous))WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        const float bv=hasBias?NsDepthwiseConv2D::DwCoefficientRead(bias,cache?channel-firstChannel:0):0.0f;
        NsDepthwiseConv2D::Sync<HardEvent::MTE2_V>();auto raw=slot?raw1:raw0;
        #pragma unroll
        for(int kw=0;kw<K;++kw){
            auto target=packed[kw*View+(K/2)*Ow];uint64_t selected=0;
            GatherMask(target,raw[kw*Plane],uint8_t(1),true,uint32_t(Plane),GatherMaskParams{1,1,8,0},selected);PipeBarrier<PIPE_V>();
            if(width==Pitch){
                const int dx=kw-K/2,first=dx<0?(-dx+1)/2:0,last=(Pitch-1-dx)/2+1;
                const uint64_t invalid=NsDepthwiseConv2D::SmallHalfLowMask(Ow)&
                    ~(NsDepthwiseConv2D::SmallHalfLowMask(last)&~NsDepthwiseConv2D::SmallHalfLowMask(first));
                if(invalid)NsDepthwiseConv2D::ZeroSpatialColumns(target,TileRows,Ow,invalid);
            }
        }
        if(task+1<end){const int next=task+1;NsDepthwiseConv2D::Sync<HardEvent::V_MTE2>();
            DwStencilLoad<K,Pitch,TileRows>(slot?raw0:raw1,xgm,int64_t(next%n)*c+next/n,h,width,tensorElements);}
        Duplicate(acc,0.0f,((K/2+1)/2)*Ow);PipeBarrier<PIPE_V>();auto fw=weights[cache?(channel-firstChannel)*K*K:0];
        SetMaskNorm();SetVectorMask<float>(0,~uint64_t(0));
        DwStencilBlockRow<K,Pitch,TileRows,0>(acc,packed,fw);DwStencilBlockRow<K,Pitch,TileRows,1>(acc,packed,fw);DwStencilBlockRow<K,Pitch,TileRows,2>(acc,packed,fw);
        if constexpr(K==5){DwStencilBlockRow<K,Pitch,TileRows,3>(acc,packed,fw);DwStencilBlockRow<K,Pitch,TileRows,4>(acc,packed,fw);}
        if(hasBias){
            SetVectorMask<float>(0,~uint64_t(0));
            Adds<float,false>(acc,acc,bv,uint64_t(64),uint8_t(((TileRows/2)*Ow)/64),UnaryRepeatParams{1,1,8,8});
        }
        ResetMask();SetMaskNorm();
        NsDepthwiseConv2D::Sync<HardEvent::V_MTE3>();
        DataCopyPad(ygm[nc*outputPlane],acc,DataCopyExtParams{uint16_t(actualOh),uint32_t(actualOw*4),uint32_t((Ow-(actualOw+7)/8*8)/8),0,0});
        NsDepthwiseConv2D::Sync<HardEvent::MTE3_V>();if constexpr(Slots==2)slot^=1;previous=channel;
    }
}

template<int TileRows,bool SingleBatch=false> __aicore__ inline void dw_stencil_block_entry(
    GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,uint64_t attributes){
    AscendC::InitSocState();DwStencilBlockPacket<3,32,TileRows,SingleBatch>(x,w,b,y,attributes);
}
template<int K,int Pitch,int TileRows,bool SingleBatch=false> __aicore__ inline void dw_stencil_value_entry(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,uint64_t attributes){
    AscendC::InitSocState();DwStencilPacket<K,Pitch,TileRows,SingleBatch>(x,w,b,y,attributes);
}


template<int Width,int TileRows,int D> __aicore__ inline void DwHalfSparseHalo(AscendC::LocalTensor<half> raw,int plane){
    using namespace AscendC;
    constexpr int ZeroRows=(TileRows+2*D+7)/8*8,RawView=(ZeroRows*Width+255)/256*256;
    SetMaskNorm();SetVectorMask<half>(NsDepthwiseConv2D::SmallHalfLowMask(D*Width-64),NsDepthwiseConv2D::SmallHalfLowMask(D*Width));
    #pragma unroll
    for(int view=0;view<3;++view){
        Duplicate<half,false>(raw[view*RawView],half(0),uint64_t(128),uint8_t(1),uint16_t(1),uint8_t(8));
        Duplicate<half,false>(raw[view*RawView+D*Width+plane],half(0),uint64_t(128),uint8_t(1),uint16_t(1),uint8_t(8));
    }
    ResetMask();SetMaskNorm();
}
template<int Width,int TileRows,int D> __aicore__ inline void DwHalfTileLoad(AscendC::LocalTensor<half> raw,
    AscendC::GlobalTensor<half> xgm,int64_t nc,int plane,int64_t tensorElements){
    using namespace AscendC;
    constexpr int ZeroRows=(TileRows+2*D+7)/8*8;
    constexpr int View=(ZeroRows*Width+255)/256*256;
    DataCopy(raw[View+D*Width],xgm[nc*plane],plane);
    DataCopyPad(raw[D*Width],xgm[nc*plane],DataCopyExtParams{1,uint32_t(plane*2),0,0,0},
        DataCopyPadExtParams<half>{true,D,16-D,half(0)});
    DataCopyPad(raw[2*View+D*Width-16],xgm[nc*plane],DataCopyExtParams{1,uint32_t(plane*2),0,0,0},
        DataCopyPadExtParams<half>{true,16-D,D,half(0)});
}
template<int Width,int TileRows,int D> __aicore__ inline void DwHalfTile(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,uint64_t attrs){
    using namespace AscendC;
    const int n=attrs&65535,c=(attrs>>16)&65535,h=(attrs>>32)&255;
    const int cores=(attrs>>40)&255,hasBias=(attrs>>48)&1;
    constexpr int ZeroRows=(TileRows+2*D+7)/8*8;
    constexpr int RawView=(ZeroRows*Width+255)/256*256,RawCount=3*RawView;
    constexpr int FpView=((TileRows+2*D)*Width+127)/128*128,Count=TileRows*Width;
    constexpr int PackedBase=(RawCount*4+511)/512*512,AccBase=(PackedBase+3*FpView*4+511)/512*512;
    constexpr int OutputBase=(AccBase+2*Count*4+511)/512*512,RawWeightBase=(OutputBase+2*Count*2+511)/512*512;
    constexpr int WeightBase=(RawWeightBase+480+511)/512*512,BiasBase=(WeightBase+960+511)/512*512;
    static_assert(BiasBase+128<188416,"preserve SDK8KiB scratch");
    LocalTensor<half>raw0(TPosition::VECCALC,0,RawCount),raw1(TPosition::VECCALC,RawCount*2,RawCount);
    LocalTensor<float>packed(TPosition::VECCALC,PackedBase,3*FpView),acc0(TPosition::VECCALC,AccBase,Count),acc1(TPosition::VECCALC,AccBase+Count*4,Count);
    LocalTensor<half>output0(TPosition::VECCALC,OutputBase,Count),output1(TPosition::VECCALC,OutputBase+Count*2,Count),rawWeights(TPosition::VECCALC,RawWeightBase,240);
    LocalTensor<float>weights(TPosition::VECCALC,WeightBase,240),bias(TPosition::VECCALC,BiasBase,32);
    GlobalTensor<half>xgm,wgm,ygm;GlobalTensor<float>bgm;
    xgm.SetGlobalBuffer((__gm__ half*)x);wgm.SetGlobalBuffer((__gm__ half*)w);ygm.SetGlobalBuffer((__gm__ half*)y);bgm.SetGlobalBuffer((__gm__ float*)b);
    const int total=n*c,block=GetBlockIdx(),q=total/cores,r=total%cores;
    const int begin=block*q+(block<r?block:r),end=begin+q+(block<r);
    const int firstChannel=begin/n,channels=(end-1)/n-firstChannel+1;
    const bool cache=channels*9<=240 && channels<=32;const int wc=cache?channels*9:9;
    const int plane=h*Width;const int64_t tensorElements=int64_t(total)*plane;
    DataCopyPad(rawWeights,wgm[firstChannel*9],DataCopyExtParams{1,uint32_t(wc*2),0,0,0},
        DataCopyPadExtParams<half>{true,0,uint8_t((wc+15)/16*16-wc),half(0)});
    if(hasBias)DataCopyPad(bias,bgm[firstChannel],DataCopyExtParams{1,uint32_t((cache?channels:1)*4),0,0,0},
        DataCopyPadExtParams<float>{true,0,uint8_t(((cache?channels:1)+7)/8*8-(cache?channels:1)),0.0f});
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    if constexpr(RawView/16<=255){
        SetMaskNorm();
        SetVectorMask<half>(NsDepthwiseConv2D::SmallHalfLowMask(D*Width-64),NsDepthwiseConv2D::SmallHalfLowMask(D*Width));
        Duplicate<half,false>(raw0,half(0),uint64_t(128),3,1,uint16_t(RawView/16));
        Duplicate<half,false>(raw0[D*Width+plane],half(0),uint64_t(128),3,1,uint16_t(RawView/16));
        if(end-begin>1){
            Duplicate<half,false>(raw1,half(0),uint64_t(128),3,1,uint16_t(RawView/16));
            Duplicate<half,false>(raw1[D*Width+plane],half(0),uint64_t(128),3,1,uint16_t(RawView/16));
        }
        ResetMask();SetMaskNorm();
    }else{
        DwHalfSparseHalo<Width,TileRows,D>(raw0,plane);if(end-begin>1)DwHalfSparseHalo<Width,TileRows,D>(raw1,plane);
    }
    NsDepthwiseConv2D::Sync<HardEvent::V_MTE2>();
    int channel=firstChannel,batch=begin%n,slot=0,previous=-1;
    int64_t nc=int64_t(batch)*c+channel;
    DwHalfTileLoad<Width,TileRows,D>(raw0,xgm,nc,plane,tensorElements);
    half a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,a8=0;float bv=0;
    for(int task=begin;task<end;++task){
        if(!cache && previous>=0 && channel!=previous){
            NsDepthwiseConv2D::Sync<HardEvent::V_MTE2>();
            DataCopyPad(rawWeights,wgm[channel*9],DataCopyExtParams{1,18,0,0,0},DataCopyPadExtParams<half>{true,0,7,half(0)});
            if(hasBias)DataCopyPad(bias,bgm[channel],DataCopyExtParams{1,4,0,0,0},DataCopyPadExtParams<float>{true,0,7,0.0f});
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        }
        const bool waitCoefficients=task==begin || (!cache && channel!=previous);
        int nextBatch=batch+1,nextChannel=channel;if(nextBatch==n){nextBatch=0;++nextChannel;}
        const int64_t nextNc=int64_t(nextBatch)*c+nextChannel;
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if(task+1<end){NsDepthwiseConv2D::Sync<HardEvent::V_MTE2>();DwHalfTileLoad<Width,TileRows,D>(slot?raw0:raw1,xgm,nextNc,plane,tensorElements);}
        if(waitCoefficients)WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        if(channel!=previous){
            auto fw=rawWeights[cache?(channel-firstChannel)*9:0];
            a0=NsDepthwiseConv2D::DwCoefficientRead(fw,0);a1=NsDepthwiseConv2D::DwCoefficientRead(fw,1);a2=NsDepthwiseConv2D::DwCoefficientRead(fw,2);
            a3=NsDepthwiseConv2D::DwCoefficientRead(fw,3);a4=NsDepthwiseConv2D::DwCoefficientRead(fw,4);a5=NsDepthwiseConv2D::DwCoefficientRead(fw,5);
            a6=NsDepthwiseConv2D::DwCoefficientRead(fw,6);a7=NsDepthwiseConv2D::DwCoefficientRead(fw,7);a8=NsDepthwiseConv2D::DwCoefficientRead(fw,8);
            bv=hasBias?NsDepthwiseConv2D::DwCoefficientRead(bias,cache?channel-firstChannel:0):0.0f;
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        auto raw=slot?raw1:raw0;
        constexpr uint64_t edgeBits=(uint64_t(1)<<D)-1;
        constexpr uint64_t leftMask=edgeBits*uint64_t(0x0001000100010001);
        constexpr uint64_t rightMask=(edgeBits<<(16-D))*uint64_t(0x0001000100010001);
        SetMaskNorm();SetVectorMask<half>(leftMask,leftMask);
        Duplicate<half,false>(raw,half(0),uint64_t(128),uint8_t(ZeroRows/8),uint16_t(Width/16),uint8_t(Width/2));PipeBarrier<PIPE_V>();
        SetVectorMask<half>(rightMask,rightMask);
        Duplicate<half,false>(raw[2*RawView+Width-16],half(0),uint64_t(128),uint8_t(ZeroRows/8),uint16_t(Width/16),uint8_t(Width/2));PipeBarrier<PIPE_V>();
        if(task-begin>=2){if(slot)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);}
        auto acc=slot?acc1:acc0;auto output=slot?output1:output0;
        SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(Count));
        Duplicate<float,false>(acc,0.0f,uint64_t(64),uint8_t(1),uint16_t(1),uint8_t(8));PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw,a0,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[RawView],a1,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[2*RawView],a2,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[D*Width],a3,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[RawView+D*Width],a4,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[2*RawView+D*Width],a5,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[2*D*Width],a6,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[RawView+2*D*Width],a7,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[2*RawView+2*D*Width],a8,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        if(hasBias){Adds<float,false>(acc,acc,bv,Count);PipeBarrier<PIPE_V>();}
        Cast<half,float,false>(output,acc,RoundMode::CAST_RINT,uint64_t(64),uint8_t(1),UnaryRepeatParams{1,1,4,8});
        ResetMask();SetMaskNorm();NsDepthwiseConv2D::Sync<HardEvent::V_MTE3>();DataCopy(ygm[nc*plane],output,plane);
        if(slot)SetFlag<HardEvent::MTE3_V>(EVENT_ID2);else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        slot^=1;previous=channel;batch=nextBatch;channel=nextChannel;nc=nextNc;
    }
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
}
template<int Width,int TileRows,int D> __aicore__ inline void dw_halftile_entry(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,uint64_t attrs){
    AscendC::InitSocState();DwHalfTile<Width,TileRows,D>(x,w,b,y,attrs);
}


template<int Width,int TileRows,int D> __aicore__ inline void DwHalfPairInitRaw(AscendC::LocalTensor<half> raw,int plane){
    using namespace AscendC;
    constexpr int ZeroRows=(TileRows+2*D+7)/8*8;
    constexpr int RawView=(ZeroRows*Width+255)/256*256;
    if constexpr(RawView/16<=255){
        SetMaskNorm();SetVectorMask<half>(NsDepthwiseConv2D::SmallHalfLowMask(D*Width-64),NsDepthwiseConv2D::SmallHalfLowMask(D*Width));
        Duplicate<half,false>(raw,half(0),uint64_t(128),3,1,uint16_t(RawView/16));
        Duplicate<half,false>(raw[D*Width+plane],half(0),uint64_t(128),3,1,uint16_t(RawView/16));
        ResetMask();SetMaskNorm();
    }else DwHalfSparseHalo<Width,TileRows,D>(raw,plane);
}

__aicore__ inline void DwHalfPairAxpy(AscendC::LocalTensor<float> acc0,AscendC::LocalTensor<float> acc1,
    AscendC::LocalTensor<half> raw0,AscendC::LocalTensor<half> raw1,half weight){
    using namespace AscendC;
    vaxpy(reinterpret_cast<__ubuf__ float*>(acc0.GetPhyAddr()),reinterpret_cast<__ubuf__ half*>(raw0.GetPhyAddr()),weight,1,1,1,8,4);
    vaxpy(reinterpret_cast<__ubuf__ float*>(acc1.GetPhyAddr()),reinterpret_cast<__ubuf__ half*>(raw1.GetPhyAddr()),weight,1,1,1,8,4);
    PipeBarrier<PIPE_V>();
}

template<int Width,int TileRows,int D> __aicore__ inline void DwHalfTilePair(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,uint64_t attrs){
    using namespace AscendC;
    const int n=attrs&65535,c=(attrs>>16)&65535,h=(attrs>>32)&255;
    const int cores=(attrs>>40)&255,hasBias=(attrs>>48)&1,batches=n/2;
    constexpr int ZeroRows=(TileRows+2*D+7)/8*8;
    constexpr int RawView=(ZeroRows*Width+255)/256*256,RawCount=3*RawView,Count=TileRows*Width;
    constexpr int AccBase=(RawCount*8+511)/512*512,OutputBase=(AccBase+2*Count*4+511)/512*512;
    constexpr int RawWeightBase=(OutputBase+4*Count*2+511)/512*512,WeightBase=(RawWeightBase+480+511)/512*512;
    constexpr int BiasBase=(WeightBase+960+511)/512*512;
    static_assert(BiasBase+128<188416,"preserve SDK8KiB scratch");
    LocalTensor<half>raw0(TPosition::VECCALC,0,RawCount),raw1(TPosition::VECCALC,RawCount*2,RawCount);
    LocalTensor<half>raw2(TPosition::VECCALC,RawCount*4,RawCount),raw3(TPosition::VECCALC,RawCount*6,RawCount);
    LocalTensor<float>acc0(TPosition::VECCALC,AccBase,Count),acc1(TPosition::VECCALC,AccBase+Count*4,Count);
    LocalTensor<half>out0(TPosition::VECCALC,OutputBase,Count),out1(TPosition::VECCALC,OutputBase+Count*2,Count);
    LocalTensor<half>out2(TPosition::VECCALC,OutputBase+Count*4,Count),out3(TPosition::VECCALC,OutputBase+Count*6,Count);
    LocalTensor<half>rawWeights(TPosition::VECCALC,RawWeightBase,240);LocalTensor<float>bias(TPosition::VECCALC,BiasBase,32);
    GlobalTensor<half>xgm,wgm,ygm;GlobalTensor<float>bgm;
    xgm.SetGlobalBuffer((__gm__ half*)x);wgm.SetGlobalBuffer((__gm__ half*)w);ygm.SetGlobalBuffer((__gm__ half*)y);bgm.SetGlobalBuffer((__gm__ float*)b);
    const int total=batches*c,block=GetBlockIdx(),q=total/cores,r=total%cores;
    const int begin=block*q+(block<r?block:r),end=begin+q+(block<r);
    const int firstChannel=begin/batches,channels=(end-1)/batches-firstChannel+1,wc=channels*9;
    const int plane=h*Width;const int64_t tensorElements=int64_t(n)*c*plane;
    DataCopyPad(rawWeights,wgm[firstChannel*9],DataCopyExtParams{1,uint32_t(wc*2),0,0,0},
        DataCopyPadExtParams<half>{true,0,uint8_t((wc+15)/16*16-wc),half(0)});
    if(hasBias)DataCopyPad(bias,bgm[firstChannel],DataCopyExtParams{1,uint32_t(channels*4),0,0,0},
        DataCopyPadExtParams<float>{true,0,uint8_t((channels+7)/8*8-channels),0.0f});
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    DwHalfPairInitRaw<Width,TileRows,D>(raw0,plane);DwHalfPairInitRaw<Width,TileRows,D>(raw1,plane);
    if(end-begin>1){DwHalfPairInitRaw<Width,TileRows,D>(raw2,plane);DwHalfPairInitRaw<Width,TileRows,D>(raw3,plane);}
    NsDepthwiseConv2D::Sync<HardEvent::V_MTE2>();
    int channel=firstChannel,batch=begin%batches,slot=0,previous=-1;int64_t nc=int64_t(2*batch)*c+channel;
    DwHalfTileLoad<Width,TileRows,D>(raw0,xgm,nc,plane,tensorElements);
    DwHalfTileLoad<Width,TileRows,D>(raw1,xgm,nc+c,plane,tensorElements);
    half a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,a8=0;float bv=0;
    for(int task=begin;task<end;++task){
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        int nextBatch=batch+1,nextChannel=channel;if(nextBatch==batches){nextBatch=0;++nextChannel;}
        const int64_t nextNc=int64_t(2*nextBatch)*c+nextChannel;
        if(task+1<end){
            if(task>begin){if(slot)WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);else WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);}
            DwHalfTileLoad<Width,TileRows,D>(slot?raw0:raw2,xgm,nextNc,plane,tensorElements);
            DwHalfTileLoad<Width,TileRows,D>(slot?raw1:raw3,xgm,nextNc+c,plane,tensorElements);
        }
        if(task==begin)WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        if(channel!=previous){
            auto fw=rawWeights[(channel-firstChannel)*9];
            a0=NsDepthwiseConv2D::DwCoefficientRead(fw,0);a1=NsDepthwiseConv2D::DwCoefficientRead(fw,1);a2=NsDepthwiseConv2D::DwCoefficientRead(fw,2);
            a3=NsDepthwiseConv2D::DwCoefficientRead(fw,3);a4=NsDepthwiseConv2D::DwCoefficientRead(fw,4);a5=NsDepthwiseConv2D::DwCoefficientRead(fw,5);
            a6=NsDepthwiseConv2D::DwCoefficientRead(fw,6);a7=NsDepthwiseConv2D::DwCoefficientRead(fw,7);a8=NsDepthwiseConv2D::DwCoefficientRead(fw,8);
            bv=hasBias?NsDepthwiseConv2D::DwCoefficientRead(bias,channel-firstChannel):0.0f;
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        auto rawA=slot?raw2:raw0,rawB=slot?raw3:raw1;
        constexpr uint64_t edgeBits=(uint64_t(1)<<D)-1;
        constexpr uint64_t leftMask=edgeBits*uint64_t(0x0001000100010001);
        constexpr uint64_t rightMask=(edgeBits<<(16-D))*uint64_t(0x0001000100010001);
        SetMaskNorm();SetVectorMask<half>(leftMask,leftMask);
        Duplicate<half,false>(rawA,half(0),uint64_t(128),uint8_t(ZeroRows/8),uint16_t(Width/16),uint8_t(Width/2));
        Duplicate<half,false>(rawB,half(0),uint64_t(128),uint8_t(ZeroRows/8),uint16_t(Width/16),uint8_t(Width/2));PipeBarrier<PIPE_V>();
        SetVectorMask<half>(rightMask,rightMask);
        Duplicate<half,false>(rawA[2*RawView+Width-16],half(0),uint64_t(128),uint8_t(ZeroRows/8),uint16_t(Width/16),uint8_t(Width/2));
        Duplicate<half,false>(rawB[2*RawView+Width-16],half(0),uint64_t(128),uint8_t(ZeroRows/8),uint16_t(Width/16),uint8_t(Width/2));PipeBarrier<PIPE_V>();
        if(task-begin>=2){if(slot)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);}
        auto outputA=slot?out2:out0,outputB=slot?out3:out1;
        SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(Count));
        Duplicate<float,false>(acc0,0.0f,uint64_t(64),uint8_t(1),uint16_t(1),uint8_t(8));
        Duplicate<float,false>(acc1,0.0f,uint64_t(64),uint8_t(1),uint16_t(1),uint8_t(8));PipeBarrier<PIPE_V>();
        DwHalfPairAxpy(acc0,acc1,rawA,rawB,a0);DwHalfPairAxpy(acc0,acc1,rawA[RawView],rawB[RawView],a1);DwHalfPairAxpy(acc0,acc1,rawA[2*RawView],rawB[2*RawView],a2);
        DwHalfPairAxpy(acc0,acc1,rawA[D*Width],rawB[D*Width],a3);DwHalfPairAxpy(acc0,acc1,rawA[RawView+D*Width],rawB[RawView+D*Width],a4);DwHalfPairAxpy(acc0,acc1,rawA[2*RawView+D*Width],rawB[2*RawView+D*Width],a5);
        DwHalfPairAxpy(acc0,acc1,rawA[2*D*Width],rawB[2*D*Width],a6);DwHalfPairAxpy(acc0,acc1,rawA[RawView+2*D*Width],rawB[RawView+2*D*Width],a7);DwHalfPairAxpy(acc0,acc1,rawA[2*RawView+2*D*Width],rawB[2*RawView+2*D*Width],a8);
        if(slot)SetFlag<HardEvent::V_MTE2>(EVENT_ID2);else SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        if(hasBias){Adds<float,false>(acc0,acc0,bv,Count);Adds<float,false>(acc1,acc1,bv,Count);PipeBarrier<PIPE_V>();}
        Cast<half,float,false>(outputA,acc0,RoundMode::CAST_RINT,uint64_t(64),uint8_t(1),UnaryRepeatParams{1,1,4,8});
        Cast<half,float,false>(outputB,acc1,RoundMode::CAST_RINT,uint64_t(64),uint8_t(1),UnaryRepeatParams{1,1,4,8});
        ResetMask();SetMaskNorm();NsDepthwiseConv2D::Sync<HardEvent::V_MTE3>();DataCopy(ygm[nc*plane],outputA,plane);DataCopy(ygm[(nc+c)*plane],outputB,plane);
        if(slot)SetFlag<HardEvent::MTE3_V>(EVENT_ID2);else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        slot^=1;previous=channel;batch=nextBatch;channel=nextChannel;nc=nextNc;
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
}

template<int Width,int TileRows,int D> __aicore__ inline void dw_halftile_pair_entry(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,uint64_t attrs){
    AscendC::InitSocState();DwHalfTilePair<Width,TileRows,D>(x,w,b,y,attrs);
}


template<int Width,int TileRows,int D> __aicore__ inline void DwHalfTilePairTail(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,uint64_t attrs){
    using namespace AscendC;
    const int n=attrs&65535,c=(attrs>>16)&65535,h=(attrs>>32)&255;
    const int cores=(attrs>>40)&255,hasBias=(attrs>>48)&1,batches=n/2;
    constexpr int ZeroRows=(TileRows+2*D+7)/8*8;
    constexpr int RawView=(ZeroRows*Width+255)/256*256,RawCount=3*RawView,Count=TileRows*Width;
    constexpr int AccBase=(RawCount*8+511)/512*512,OutputBase=(AccBase+2*Count*4+511)/512*512;
    constexpr int RawWeightBase=(OutputBase+4*Count*2+511)/512*512,WeightBase=(RawWeightBase+480+511)/512*512;
    constexpr int BiasBase=(WeightBase+960+511)/512*512;
    static_assert(BiasBase+128<188416,"preserve SDK8KiB scratch");
    LocalTensor<half>raw0(TPosition::VECCALC,0,RawCount),raw1(TPosition::VECCALC,RawCount*2,RawCount);
    LocalTensor<half>raw2(TPosition::VECCALC,RawCount*4,RawCount),raw3(TPosition::VECCALC,RawCount*6,RawCount);
    LocalTensor<float>acc0(TPosition::VECCALC,AccBase,Count),acc1(TPosition::VECCALC,AccBase+Count*4,Count);
    LocalTensor<half>out0(TPosition::VECCALC,OutputBase,Count),out1(TPosition::VECCALC,OutputBase+Count*2,Count);
    LocalTensor<half>out2(TPosition::VECCALC,OutputBase+Count*4,Count),out3(TPosition::VECCALC,OutputBase+Count*6,Count);
    LocalTensor<half>rawWeights(TPosition::VECCALC,RawWeightBase,240);LocalTensor<float>bias(TPosition::VECCALC,BiasBase,32);
    GlobalTensor<half>xgm,wgm,ygm;GlobalTensor<float>bgm;
    xgm.SetGlobalBuffer((__gm__ half*)x);wgm.SetGlobalBuffer((__gm__ half*)w);ygm.SetGlobalBuffer((__gm__ half*)y);bgm.SetGlobalBuffer((__gm__ float*)b);
    const int total=n*c,block=GetBlockIdx(),q=total/cores,r=total%cores;
    const int begin=block*q+(block<r?block:r),end=begin+q+(block<r);
    const int firstChannel=begin/n,channels=(end-1)/n-firstChannel+1,wc=channels*9;
    const int plane=h*Width;const int64_t tensorElements=int64_t(n)*c*plane;
    DataCopyPad(rawWeights,wgm[firstChannel*9],DataCopyExtParams{1,uint32_t(wc*2),0,0,0},
        DataCopyPadExtParams<half>{true,0,uint8_t((wc+15)/16*16-wc),half(0)});
    if(hasBias)DataCopyPad(bias,bgm[firstChannel],DataCopyExtParams{1,uint32_t(channels*4),0,0,0},
        DataCopyPadExtParams<float>{true,0,uint8_t((channels+7)/8*8-channels),0.0f});
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    DwHalfPairInitRaw<Width,TileRows,D>(raw0,plane);DwHalfPairInitRaw<Width,TileRows,D>(raw1,plane);
    if(end-begin>1){DwHalfPairInitRaw<Width,TileRows,D>(raw2,plane);DwHalfPairInitRaw<Width,TileRows,D>(raw3,plane);}
    NsDepthwiseConv2D::Sync<HardEvent::V_MTE2>();
    int channel=firstChannel,batch=begin%n,slot=0,previous=-1,iteration=0;int64_t nc=int64_t(batch)*c+channel;
    DwHalfTileLoad<Width,TileRows,D>(raw0,xgm,nc,plane,tensorElements);
    if(begin+1<end && batch+1<n)DwHalfTileLoad<Width,TileRows,D>(raw1,xgm,nc+c,plane,tensorElements);
    half a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,a8=0;float bv=0;
    for(int task=begin;task<end;++iteration){
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        const bool pairedNow=task+1<end && batch+1<n;
        const int step=pairedNow?2:1,nextTask=task+step;
        int nextBatch=batch+step,nextChannel=channel;if(nextBatch==n){nextBatch=0;++nextChannel;}
        const int64_t nextNc=int64_t(nextBatch)*c+nextChannel;
        if(nextTask<end){
            NsDepthwiseConv2D::Sync<HardEvent::V_MTE2>();
            DwHalfTileLoad<Width,TileRows,D>(slot?raw0:raw2,xgm,nextNc,plane,tensorElements);
            if(nextTask+1<end && nextBatch+1<n)DwHalfTileLoad<Width,TileRows,D>(slot?raw1:raw3,xgm,nextNc+c,plane,tensorElements);
        }
        if(task==begin)WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        if(channel!=previous){
            auto fw=rawWeights[(channel-firstChannel)*9];
            a0=NsDepthwiseConv2D::DwCoefficientRead(fw,0);a1=NsDepthwiseConv2D::DwCoefficientRead(fw,1);a2=NsDepthwiseConv2D::DwCoefficientRead(fw,2);
            a3=NsDepthwiseConv2D::DwCoefficientRead(fw,3);a4=NsDepthwiseConv2D::DwCoefficientRead(fw,4);a5=NsDepthwiseConv2D::DwCoefficientRead(fw,5);
            a6=NsDepthwiseConv2D::DwCoefficientRead(fw,6);a7=NsDepthwiseConv2D::DwCoefficientRead(fw,7);a8=NsDepthwiseConv2D::DwCoefficientRead(fw,8);
            bv=hasBias?NsDepthwiseConv2D::DwCoefficientRead(bias,channel-firstChannel):0.0f;
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        auto rawA=slot?raw2:raw0,rawB=slot?raw3:raw1;
        constexpr uint64_t edgeBits=(uint64_t(1)<<D)-1;
        constexpr uint64_t leftMask=edgeBits*uint64_t(0x0001000100010001);
        constexpr uint64_t rightMask=(edgeBits<<(16-D))*uint64_t(0x0001000100010001);
        SetMaskNorm();SetVectorMask<half>(leftMask,leftMask);
        Duplicate<half,false>(rawA,half(0),uint64_t(128),uint8_t(ZeroRows/8),uint16_t(Width/16),uint8_t(Width/2));
        if(pairedNow)Duplicate<half,false>(rawB,half(0),uint64_t(128),uint8_t(ZeroRows/8),uint16_t(Width/16),uint8_t(Width/2));PipeBarrier<PIPE_V>();
        SetVectorMask<half>(rightMask,rightMask);
        Duplicate<half,false>(rawA[2*RawView+Width-16],half(0),uint64_t(128),uint8_t(ZeroRows/8),uint16_t(Width/16),uint8_t(Width/2));
        if(pairedNow)Duplicate<half,false>(rawB[2*RawView+Width-16],half(0),uint64_t(128),uint8_t(ZeroRows/8),uint16_t(Width/16),uint8_t(Width/2));PipeBarrier<PIPE_V>();
        if(iteration>=2){if(slot)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);}
        auto outputA=slot?out2:out0,outputB=slot?out3:out1;
        SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(Count));
        Duplicate<float,false>(acc0,0.0f,uint64_t(64),uint8_t(1),uint16_t(1),uint8_t(8));
        if(pairedNow)Duplicate<float,false>(acc1,0.0f,uint64_t(64),uint8_t(1),uint16_t(1),uint8_t(8));PipeBarrier<PIPE_V>();
        if(pairedNow){
        DwHalfPairAxpy(acc0,acc1,rawA,rawB,a0);DwHalfPairAxpy(acc0,acc1,rawA[RawView],rawB[RawView],a1);DwHalfPairAxpy(acc0,acc1,rawA[2*RawView],rawB[2*RawView],a2);
        DwHalfPairAxpy(acc0,acc1,rawA[D*Width],rawB[D*Width],a3);DwHalfPairAxpy(acc0,acc1,rawA[RawView+D*Width],rawB[RawView+D*Width],a4);DwHalfPairAxpy(acc0,acc1,rawA[2*RawView+D*Width],rawB[2*RawView+D*Width],a5);
        DwHalfPairAxpy(acc0,acc1,rawA[2*D*Width],rawB[2*D*Width],a6);DwHalfPairAxpy(acc0,acc1,rawA[RawView+2*D*Width],rawB[RawView+2*D*Width],a7);DwHalfPairAxpy(acc0,acc1,rawA[2*RawView+2*D*Width],rawB[2*RawView+2*D*Width],a8);
        }else{
            Axpy<float,half,false>(acc0,rawA,a0,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
            Axpy<float,half,false>(acc0,rawA[RawView],a1,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
            Axpy<float,half,false>(acc0,rawA[2*RawView],a2,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
            Axpy<float,half,false>(acc0,rawA[D*Width],a3,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
            Axpy<float,half,false>(acc0,rawA[RawView+D*Width],a4,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
            Axpy<float,half,false>(acc0,rawA[2*RawView+D*Width],a5,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
            Axpy<float,half,false>(acc0,rawA[2*D*Width],a6,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
            Axpy<float,half,false>(acc0,rawA[RawView+2*D*Width],a7,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
            Axpy<float,half,false>(acc0,rawA[2*RawView+2*D*Width],a8,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        }
        if(hasBias){Adds<float,false>(acc0,acc0,bv,Count);if(pairedNow)Adds<float,false>(acc1,acc1,bv,Count);PipeBarrier<PIPE_V>();}
        Cast<half,float,false>(outputA,acc0,RoundMode::CAST_RINT,uint64_t(64),uint8_t(1),UnaryRepeatParams{1,1,4,8});
        if(pairedNow)Cast<half,float,false>(outputB,acc1,RoundMode::CAST_RINT,uint64_t(64),uint8_t(1),UnaryRepeatParams{1,1,4,8});
        ResetMask();SetMaskNorm();NsDepthwiseConv2D::Sync<HardEvent::V_MTE3>();DataCopy(ygm[nc*plane],outputA,plane);if(pairedNow)DataCopy(ygm[(nc+c)*plane],outputB,plane);
        if(slot)SetFlag<HardEvent::MTE3_V>(EVENT_ID2);else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        slot^=1;previous=channel;batch=nextBatch;channel=nextChannel;nc=nextNc;task=nextTask;
    }
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);if(iteration>1)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
}

template<int Width,int TileRows,int D> __aicore__ inline void dw_halftile_pair_tail_entry(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,uint64_t attrs){
    AscendC::InitSocState();DwHalfTilePairTail<Width,TileRows,D>(x,w,b,y,attrs);
}

__aicore__ inline void DwHybridLoad(AscendC::LocalTensor<float> raw,AscendC::GlobalTensor<float>xgm,int64_t nc,int plane){
    AscendC::DataCopy(raw[8],xgm[nc*plane],plane);
}
template<bool FullPlane = false>
__aicore__ inline void DwHybridRows(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,uint64_t attrs){
    using namespace AscendC;
    const int n=attrs&65535,c=(attrs>>16)&65535,h=FullPlane?64:((attrs>>32)&255);
    const int control=(attrs>>48)&255,cores=control>>1,hasBias=control&1;
    constexpr int W=64,Ow=32,Rows=32,Count=1024,RawCount=4112,View=1088;
    LocalTensor<float>raw0(TPosition::VECCALC,0,RawCount),raw1(TPosition::VECCALC,32768,RawCount);
    LocalTensor<uint32_t>leftMasks(TPosition::VECCALC,53248,272);
    LocalTensor<float>packed(TPosition::VECCALC,86016,6*View),acc0(TPosition::VECCALC,131072,Count),acc1(TPosition::VECCALC,139264,Count);
    LocalTensor<float>weights(TPosition::VECCALC,147456,240),bias(TPosition::VECCALC,148416,32);
    GlobalTensor<float>xgm,wgm,ygm,bgm;GlobalTensor<uint32_t>meta;
    xgm.SetGlobalBuffer((__gm__ float*)x);wgm.SetGlobalBuffer((__gm__ float*)w);ygm.SetGlobalBuffer((__gm__ float*)y);bgm.SetGlobalBuffer((__gm__ float*)b);
    meta.SetGlobalBuffer((__gm__ uint32_t*)(tiling+sizeof(DwHeader)));
    const int total=n*c,block=GetBlockIdx(),q=total/cores,r=total%cores;
    const int begin=block*q+(block<r?block:r),end=begin+q+(block<r);
    const int firstChannel=begin/n,channels=(end-1)/n-firstChannel+1;
    const bool cache=FullPlane || (channels*9<=240 && channels<=32);const int wc=cache?channels*9:9;
    const int plane=h*W,actualCount=((h+1)/2)*Ow;
    if constexpr (!FullPlane) {
        Duplicate(raw0,0.0f,RawCount);if(end-begin>1)Duplicate(raw1,0.0f,RawCount);
        Duplicate(packed,0.0f,6*View);NsDepthwiseConv2D::Sync<HardEvent::V_MTE2>();
    }
    DataCopy(leftMasks,meta,272);
    DataCopyPad(weights,wgm[firstChannel*9],DataCopyExtParams{1,uint32_t(wc*4),0,0,0},DataCopyPadExtParams<float>{true,0,uint8_t((wc+7)/8*8-wc),0.0f});
    if(hasBias)DataCopyPad(bias,bgm[firstChannel],DataCopyExtParams{1,uint32_t((cache?channels:1)*4),0,0,0},
        DataCopyPadExtParams<float>{true,0,uint8_t(((cache?channels:1)+7)/8*8-(cache?channels:1)),0.0f});
    int channel=firstChannel,batch=begin%n,previous=-1,slot=0;int64_t nc=int64_t(batch)*c+channel;
    if constexpr (FullPlane) SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    DwHybridLoad(raw0,xgm,nc,plane);
    if constexpr (FullPlane) {
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        // Full-plane DMA writes [8, 8+plane). Only disjoint guards need initialization.
        Duplicate(raw0,0.0f,8); Duplicate(raw0[8+plane],0.0f,8);
        if (end-begin>1) {
            Duplicate(raw1,0.0f,8); Duplicate(raw1[8+plane],0.0f,8);
        }
        SetMaskNorm();
        SetVectorMask<float>(0,(uint64_t(1)<<Ow)-1);
        Duplicate<float,false>(packed,0.0f,uint64_t(64),uint8_t(6),uint16_t(1),uint8_t(View/8));
        PipeBarrier<PIPE_V>();
        ResetMask(); SetMaskNorm();
    }
    float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,a8=0,bv=0;
    for(int task=begin;task<end;++task){
        if(!cache && previous>=0 && channel!=previous){
            NsDepthwiseConv2D::Sync<HardEvent::V_MTE2>();
            DataCopyPad(weights,wgm[channel*9],DataCopyExtParams{1,36,0,0,0},DataCopyPadExtParams<float>{true,0,7,0.0f});
            if(hasBias)DataCopyPad(bias,bgm[channel],DataCopyExtParams{1,4,0,0,0},DataCopyPadExtParams<float>{true,0,7,0.0f});
        }
        auto raw=slot?raw1:raw0;
        int nextBatch=batch+1,nextChannel=channel;if(nextBatch==n){nextBatch=0;++nextChannel;}
        const int64_t nextNc=int64_t(nextBatch)*c+nextChannel;
        if constexpr (FullPlane) {
            // Prefetch into the other raw slot before waiting for this slot's ready event.
            if (task+1<end) {
                if (task>begin) {
                    if (slot) WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                    else WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                }
                DwHybridLoad(slot?raw0:raw1,xgm,nextNc,plane);
                if (slot) SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                else SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            }
            if (task==begin) WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        } else {
            if(task==begin || (!cache && channel!=previous))NsDepthwiseConv2D::Sync<HardEvent::MTE2_S>();
            NsDepthwiseConv2D::Sync<HardEvent::MTE2_V>();
        }
        if(channel!=previous){
            auto fw=weights[cache?(channel-firstChannel)*9:0];
            a0=NsDepthwiseConv2D::DwCoefficientRead(fw,0);a1=NsDepthwiseConv2D::DwCoefficientRead(fw,1);a2=NsDepthwiseConv2D::DwCoefficientRead(fw,2);
            a3=NsDepthwiseConv2D::DwCoefficientRead(fw,3);a4=NsDepthwiseConv2D::DwCoefficientRead(fw,4);a5=NsDepthwiseConv2D::DwCoefficientRead(fw,5);
            a6=NsDepthwiseConv2D::DwCoefficientRead(fw,6);a7=NsDepthwiseConv2D::DwCoefficientRead(fw,7);a8=NsDepthwiseConv2D::DwCoefficientRead(fw,8);
            bv=hasBias?NsDepthwiseConv2D::DwCoefficientRead(bias,cache?channel-firstChannel:0):0.0f;
        }
        if constexpr (FullPlane) {
            if (slot) WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            else WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        } else if(task+1<end) {
            NsDepthwiseConv2D::Sync<HardEvent::V_MTE2>();
            DwHybridLoad(slot?raw0:raw1,xgm,nextNc,plane);
        }
        auto rawPtr=(__ubuf__ uint32_t*)raw.GetPhyAddr();
        auto packedPtr=(__ubuf__ uint32_t*)packed.GetPhyAddr();
        if constexpr (FullPlane) {
            auto maskPtr = reinterpret_cast<__ubuf__ uint32_t*>(leftMasks.GetPhyAddr());
            set_mask_count();
            set_vector_mask(0, uint64_t(RawCount));
            vreducev2(packedPtr + Ow, rawPtr, maskPtr,
                      uint8_t(1), uint8_t(1), uint8_t(0), uint16_t(8), uint16_t(0));
            vreducev2(packedPtr + 3 * View + Ow, rawPtr, maskPtr + 136,
                      uint8_t(1), uint8_t(1), uint8_t(0), uint16_t(8), uint16_t(0));
            PipeBarrier<PIPE_V>();
            set_mask_norm();
            set_vector_mask(~uint64_t(0), ~uint64_t(0));
            #pragma unroll
            for (int parity = 0; parity < 2; ++parity) {
                auto source = rawPtr + 8 + parity * W;
                auto pattern = source + ONE_REPEAT_BYTE_SIZE * sizeof(float);
                vreducev2(packedPtr + (parity * 3 + 1) * View + Ow, source, pattern,
                          uint8_t(Rows), uint8_t(1), uint8_t(1), uint16_t(2 * W / 8), uint16_t(0));
                vreducev2(packedPtr + (parity * 3 + 2) * View + Ow, source, pattern,
                          uint8_t(Rows), uint8_t(1), uint8_t(2), uint16_t(2 * W / 8), uint16_t(0));
            }
            if (task + 2 < end) {
                if (slot) SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                else SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
            }

            // The raw slot has no more consumers. Clear the two packed left edges.
            set_vector_mask(0, uint64_t(0x0101010101010101));
            auto data = reinterpret_cast<__ubuf__ float*>(packedPtr);
            vector_dup(data + Ow, 0.0f, uint8_t(Rows / 8), uint16_t(Ow / 8), 1, uint8_t(Ow), 0);
            vector_dup(data + 3 * View + Ow, 0.0f, uint8_t(Rows / 8), uint16_t(Ow / 8), 1, uint8_t(Ow), 0);
            PipeBarrier<PIPE_V>();
        } else {
            #pragma unroll
            for(int parity=0;parity<2;++parity){
                auto left=packed[parity*3*View+Ow];
                SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(RawCount));
                GatherMask(left,raw,leftMasks.ReinterpretCast<float>()[parity*136],uint8_t(0),GatherMaskParams{1,1,8,0});PipeBarrier<PIPE_V>();
                ResetMask();SetMaskNorm();
                NsDepthwiseConv2D::ZeroSpatialColumns(left,Rows,Ow,uint64_t(1));
                auto source=rawPtr+8+parity*W;
                auto unusedPattern=source+ONE_REPEAT_BYTE_SIZE*sizeof(float);
                vreducev2(packedPtr+(parity*3+1)*View+Ow,source,unusedPattern,uint8_t(Rows),uint8_t(1),uint8_t(1),uint16_t(2*W/8),uint16_t(0));
                vreducev2(packedPtr+(parity*3+2)*View+Ow,source,unusedPattern,uint8_t(Rows),uint8_t(1),uint8_t(2),uint16_t(2*W/8),uint16_t(0));
            }
            PipeBarrier<PIPE_V>();
        }
        if(task-begin>=2){if(slot)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);}
        auto acc=slot?acc1:acc0;
        SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(Count));
        Muls<float,false>(acc,packed[3*View],a0,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
        Axpy<float,float,false>(acc,packed[4*View],a1,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
        Axpy<float,float,false>(acc,packed[5*View],a2,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
        Axpy<float,float,false>(acc,packed[Ow],a3,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
        Axpy<float,float,false>(acc,packed[View+Ow],a4,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
        Axpy<float,float,false>(acc,packed[2*View+Ow],a5,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
        Axpy<float,float,false>(acc,packed[3*View+Ow],a6,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
        Axpy<float,float,false>(acc,packed[4*View+Ow],a7,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
        Axpy<float,float,false>(acc,packed[5*View+Ow],a8,uint64_t(64),1,UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
        if(hasBias)Adds<float,false>(acc,acc,bv,Count);ResetMask();SetMaskNorm();
        NsDepthwiseConv2D::Sync<HardEvent::V_MTE3>();DataCopy(ygm[nc*actualCount],acc,actualCount);
        if(slot)SetFlag<HardEvent::MTE3_V>(EVENT_ID2);else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        slot^=1;previous=channel;batch=nextBatch;channel=nextChannel;nc=nextNc;
    }
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
}
__aicore__ inline void dw_hybrid_value_entry(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,uint64_t attrs){
    AscendC::InitSocState();DwHybridRows(x,w,b,y,tiling,attrs);
}


template<bool AlignedInput = false>
__aicore__ inline void DwUnalignedLoad(AscendC::LocalTensor<float> raw,
    AscendC::GlobalTensor<float> xgm, int64_t nc, int plane) {
    if constexpr (AlignedInput) {
        AscendC::DataCopy(raw[8], xgm[nc * plane], plane);
    } else {
        AscendC::DataCopyPad(raw[8],xgm[nc*plane],AscendC::DataCopyExtParams{1,uint32_t(plane*4),0,0,0},
            AscendC::DataCopyPadExtParams<float>{true,0,uint8_t((plane+7)/8*8-plane),0.0f});
    }
}
static __aicore__ inline void DwUnalignedIssueRaw(
    __ubuf__ float* dstRaw, __gm__ float* xGm, int k, int fullCount, int fullBegin, int fullPhase,
    int plane, uint16_t planeBlocks, int tailCh, bool tailBottom,
    uint16_t topHalfBlocks, int botHalfStartElem, uint32_t botHalfBytes)
{
    if (k < fullCount) {
        int fk = k + fullPhase;
        if (fk >= fullCount) fk -= fullCount;
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(dstRaw + 8),
                        reinterpret_cast<__gm__ void*>(xGm + int64_t(fullBegin + fk) * plane),
                        0, uint16_t(1), planeBlocks, uint16_t(0), uint16_t(0));
    } else if (!tailBottom) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(dstRaw + 8),
                        reinterpret_cast<__gm__ void*>(xGm + int64_t(tailCh) * plane),
                        0, uint16_t(1), topHalfBlocks, uint16_t(0), uint16_t(0));
    } else {
        copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ half*>(dstRaw + 8),
                                  reinterpret_cast<__gm__ half*>(xGm + int64_t(tailCh) * plane + botHalfStartElem),
                                  0, uint16_t(1), botHalfBytes, 0, 0, 0, 0);
    }
}

template<int FixedBias>
__aicore__ inline void DwUnalignedRowsAlignedFast(
    GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR tiling, uint64_t attrs, int q, int r)
{
    using namespace AscendC;
    const int h = int((attrs >> 32) & 255);
    const int width = int((attrs >> 40) & 255);
    constexpr int Ow = 40;
    const int rows = (h + 1) / 2;
    const int gatherCount = rows * Ow;
    const int guard = 64 * int(uint8_t(attrs >> 56));
    const int MaskWords = (guard + 128 + 255) / 256 * 8;
    const int indexWords = 4 * MaskWords;
    const int launchIndex = GetBlockIdx();
    const int block = (launchIndex % 8) * 5 + launchIndex / 8;

    const int plane = h * width;
    const uint16_t planeBlocks = uint16_t(plane >> 3);
    const int actualOw = (width + 1) / 2;
    const int actualCount = rows * actualOw;
    const uint16_t outBlocks = uint16_t(actualCount >> 3);
    const int rawScan = (h & 1) ? (guard + Ow) : (plane + 8 + Ow - actualOw);

    const int halfRows = rows >> 1;
    const int halfActualCount = halfRows * actualOw;
    const bool splitTail = (r > 0 && 2 * r <= 40 && (h & 1) == 0 && (rows & 1) == 0 &&
                            (halfActualCount & 7) == 0 && halfRows >= 2);
    // Keep 8-way HBM swizzle on fullBegin, while placing tail-free light slots (32..39) on slow physical cores 4..11!
    const int tailSlot = (launchIndex >= 4 && launchIndex <= 11)
        ? (32 + (launchIndex - 4))
        : (launchIndex < 4 ? launchIndex : (launchIndex - 8));
    const int fullBegin = splitTail ? (block * q) : (block * q + (block < r ? block : r));
    const int fullCount = splitTail ? q : (q + (block < r ? 1 : 0));
    const int fullPhase = DwBankPhase(launchIndex, fullCount);
    const bool hasTail = splitTail && (tailSlot < 2 * r);
    const int tailCh = 40 * q + (tailSlot >> 1);
    const bool tailBottom = (tailSlot & 1) != 0;
    const int totalIters = fullCount + (hasTail ? 1 : 0);
    if (totalIters <= 0) return;

    // v88 C11: TWO-STAGE vreducev2 (2x fast normal mode 1/2 -> 4x HALF-LENGTH count-mode vreducev2: 32 reps vs 63, -1,070 cyc & 50% smaller metaGm!)
    const int halfGuard = ((plane >> 1) + 64 + 63) & ~63;
    const int halfMaskWords = ((halfGuard + 128 + 255) >> 8) << 3;
    const int halfIndexWords = 4 * halfMaskWords;
    const int halfRawScan = (h & 1) ? (halfGuard + Ow) : (((plane + 1) >> 1) + 8 + Ow - actualOw);
    (void)guard; (void)MaskWords; (void)indexWords; (void)rawScan;

    // v102d C11: 2-deep raw0/raw1 + 0.0150-cflt 2-Acc acc0/acc1 + fused Wave-5 vadds(acc1, bv) (-7 PipeBarriers, -126 vector_dups!)
    auto* raw0Ptr       = reinterpret_cast<__ubuf__ float*>(256ULL);     // Slab 0, %512==256, 24576B
    auto* raw1Ptr       = reinterpret_cast<__ubuf__ float*>(24832ULL);   // Slab 0, %512==256, 24576B
    auto* indexBase     = reinterpret_cast<__ubuf__ uint32_t*>(49408ULL);// Slab 0, <= 1792B (ends 51200)
    auto* outputMaskPtr = indexBase + halfIndexWords;
    auto* shift1Mask    = reinterpret_cast<__ubuf__ uint32_t*>(51328ULL);// Slab 0, %512==128
    auto* acc0Ptr       = reinterpret_cast<__ubuf__ float*>(51712ULL);   // Slab 0, %512==0, 5120B
    auto* upperLeft     = reinterpret_cast<__ubuf__ float*>(65632ULL);   // Slab 1, %512==96  -> +Ow = %512==256
    auto* upperCenter   = reinterpret_cast<__ubuf__ float*>(71264ULL);   // Slab 1, %512==96  -> +Ow = %512==256
    auto* lowerLeft     = reinterpret_cast<__ubuf__ float*>(77056ULL);   // Slab 1, %512==256 -> +Ow = %512==416
    auto* lowerCenter   = reinterpret_cast<__ubuf__ float*>(82688ULL);   // Slab 1, %512==256 -> +Ow = %512==416
    auto* output0Ptr    = reinterpret_cast<__ubuf__ float*>(88832ULL);   // Slab 1, %512==256, 5120B
    auto* output1Ptr    = reinterpret_cast<__ubuf__ float*>(94464ULL);   // Slab 1, %512==256, 5120B (ends 99584)
    auto* evenAll       = reinterpret_cast<__ubuf__ float*>(131072ULL);  // Slab 2, %512==0, 10752B
    auto* oddAll        = reinterpret_cast<__ubuf__ float*>(141824ULL);  // Slab 2, %512==0, 10752B
    auto* acc1Ptr       = reinterpret_cast<__ubuf__ float*>(152736ULL);  // Slab 2, %512==160, 5120B
    auto* upperRight    = reinterpret_cast<__ubuf__ float*>(158464ULL);  // Slab 2, %512==256 -> +Ow = %512==416
    auto* lowerRight    = reinterpret_cast<__ubuf__ float*>(164096ULL);  // Slab 2, %512==256 -> +Ow = %512==416
    auto* wUb           = reinterpret_cast<__ubuf__ float*>(170496ULL);  // Slab 2, <= 1024B
    auto* wUbTail       = reinterpret_cast<__ubuf__ float*>(171520ULL);  // Slab 2, <= 128B
    auto* bUb           = reinterpret_cast<__ubuf__ float*>(171648ULL);  // Slab 2, <= 256B
    auto* bUbTail       = reinterpret_cast<__ubuf__ float*>(171904ULL);  // Slab 2, <= 64B

    auto* xGm = reinterpret_cast<__gm__ float*>(x);
    auto* yGm = reinterpret_cast<__gm__ float*>(y);
    auto* wGm = reinterpret_cast<const __gm__ float*>(w);
    auto* bGm = reinterpret_cast<const __gm__ float*>(b);
    auto* metaGm = reinterpret_cast<__gm__ uint32_t*>(tiling + sizeof(DwHeader)) + 1024 + (launchIndex & 15) * 448;

    const uint16_t topHalfBlocks = uint16_t((2 * halfRows * width + 7) >> 3);
    const uint32_t botHalfBytes = uint32_t((h - (2 * halfRows - 2)) * width * 4);
    const int botHalfStartElem = (2 * halfRows - 2) * width;
    const uint16_t halfOutBlocks = uint16_t(halfActualCount >> 3);
    const int totalCh = 40 * q + r;
    const bool cacheFullWB = (fullCount > 0 && fullCount <= 26);
    int wLead = 0, wTailLead = 0, bLead = 0, bTailLead = 0;
    uint8_t wBlk = 0, wTailBlk = 0, bBlk = 0, bTailBlk = 0;

    if (cacheFullWB) {
        DwLoadF32SliceToUb(wUb, w, fullBegin * 9, fullCount * 9, totalCh * 9, wLead, wBlk);
        if constexpr (FixedBias > 0) {
            DwLoadF32SliceToUb(bUb, b, fullBegin, fullCount, totalCh, bLead, bBlk);
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID3);
    }
    if (hasTail && fullCount == 0) {
        DwLoadF32SliceToUb(wUbTail, w, tailCh * 9, 9, totalCh * 9, wTailLead, wTailBlk);
        if constexpr (FixedBias > 0) {
            DwLoadF32SliceToUb(bUbTail, b, tailCh, 1, totalCh, bTailLead, bTailBlk);
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID4);
    }
    DwUnalignedIssueRaw(raw0Ptr, xGm, 0, fullCount, fullBegin, fullPhase, plane, planeBlocks, tailCh, tailBottom, topHalfBlocks, botHalfStartElem, botHalfBytes);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(indexBase),
                    reinterpret_cast<__gm__ void*>(metaGm),
                    0, uint16_t(1), uint16_t((halfIndexWords + 40) >> 3), uint16_t(0), uint16_t(0));
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    const uint8_t fullMaskRepeats = uint8_t((rows + 7) / 8);
    const int rightColBase = (actualOw - 1) & ~7;
    const uint64_t rightMask = uint64_t(0x0101010101010101ULL) << ((actualOw - 1) & 7);
    set_mask_norm();
    set_vector_mask(0, ~uint64_t(0));
    vector_dup(evenAll + halfGuard, 0.0f, uint8_t(1), 1, 1, 8, 0);
    vector_dup(oddAll  + halfGuard, 0.0f, uint8_t(1), 1, 1, 8, 0);
    vector_dup(shift1Mask, ~uint32_t(0), uint8_t(1), 1, 1, 8, 0);
    set_mask_count();
    set_vector_mask(0, uint64_t(8));
    vector_dup(evenAll, 0.0f, 1, 1, 1, 8, 0);
    vector_dup(oddAll,  0.0f, 1, 1, 1, 8, 0);
    vector_dup(upperLeft + Ow + gatherCount, 0.0f, 1, 1, 1, 8, 0);
    vector_dup(lowerLeft + Ow + gatherCount, 0.0f, 1, 1, 1, 8, 0);
    set_vector_mask(0, uint64_t(Ow));
    vector_dup(lowerLeft,   0.0f, 1, 1, 1, 8, 0);
    vector_dup(lowerCenter, 0.0f, 1, 1, 1, 8, 0);
    vector_dup(lowerRight,  0.0f, 1, 1, 1, 8, 0);
    PipeBarrier<PIPE_V>();
    set_mask_norm();
    set_vector_mask(0, uint64_t(1));
    vector_dup(shift1Mask, uint32_t(0xFFFFFFFEu), uint8_t(1), 1, 1, 8, 0);
    PipeBarrier<PIPE_V>();

    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f;
    float w3 = 0.0f, w4 = 0.0f, w5 = 0.0f;
    float w6 = 0.0f, w7 = 0.0f, w8 = 0.0f;
    float bv = 0.0f;

    int slot = 0;
    for (int iter = 0; iter < totalIters; ++iter) {
        const bool isTailIter = (iter >= fullCount);
        int fullIdx = iter + fullPhase;
        if (fullIdx >= fullCount) fullIdx -= fullCount;
        const int ch = isTailIter ? tailCh : (fullBegin + fullIdx);
        if (iter > 0) SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (iter + 1 < totalIters) {
            if (iter > 0) {
                if (slot) WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                else WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
            }
            auto* nextRaw = slot ? raw0Ptr : raw1Ptr;
            if (hasTail && iter + 1 == fullCount) {
                DwLoadF32SliceToUb(wUbTail, w, tailCh * 9, 9, totalCh * 9, wTailLead, wTailBlk);
                if constexpr (FixedBias > 0) {
                    DwLoadF32SliceToUb(bUbTail, b, tailCh, 1, totalCh, bTailLead, bTailBlk);
                }
                SetFlag<HardEvent::MTE2_S>(EVENT_ID4);
            }
            DwUnalignedIssueRaw(nextRaw, xGm, iter + 1, fullCount, fullBegin, fullPhase, plane, planeBlocks, tailCh, tailBottom, topHalfBlocks, botHalfStartElem, botHalfBytes);
        }

        const int curRows = isTailIter ? (tailBottom ? (halfRows + 1) : halfRows) : rows;
        const int curGather = curRows * Ow;
        const int curRawElems = isTailIter ? (2 * curRows * width) : plane;
        const uint8_t curSplitRep = uint8_t((curRawElems + 63) >> 6);
        const int curHalfScan = isTailIter ? (curRows * width + 8 + Ow - actualOw) : halfRawScan;
        const uint8_t curMaskRepeats = isTailIter ? uint8_t((curRows + 7) / 8) : fullMaskRepeats;
        const uint8_t repAll = uint8_t((curGather + 63) >> 6);

        if (!isTailIter && iter > 0) {
            if (cacheFullWB) {
                const auto* cw = wUb + wLead + fullIdx * 9;
                w0 = float(cw[0]); w1 = float(cw[1]); w2 = float(cw[2]);
                w3 = float(cw[3]); w4 = float(cw[4]); w5 = float(cw[5]);
                w6 = float(cw[6]); w7 = float(cw[7]); w8 = float(cw[8]);
                if constexpr (FixedBias > 0) bv = float(bUb[bLead + fullIdx]);
            } else {
                const auto* cw = wGm + int64_t(ch) * 9;
                w0 = float(cw[0]); w1 = float(cw[1]); w2 = float(cw[2]);
                w3 = float(cw[3]); w4 = float(cw[4]); w5 = float(cw[5]);
                w6 = float(cw[6]); w7 = float(cw[7]); w8 = float(cw[8]);
                if constexpr (FixedBias > 0) bv = float(bGm[ch]);
            }
        }

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        auto* source = reinterpret_cast<__ubuf__ uint32_t*>((slot ? raw1Ptr : raw0Ptr) + 8);
        set_mask_norm();
        set_vector_mask(0, ~uint64_t(0));
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(evenAll + 8), source, shift1Mask, curSplitRep, 1, 1, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(oddAll  + 8), source, shift1Mask, curSplitRep, 1, 2, 8, 0);
        PipeBarrier<PIPE_V>();
        if (slot) SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        else SetFlag<HardEvent::V_MTE2>(EVENT_ID1);

        set_mask_count();
        set_vector_mask(0, uint64_t(curHalfScan));
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(upperLeft   + Ow), reinterpret_cast<__ubuf__ uint32_t*>(oddAll),  indexBase + 0 * halfMaskWords, 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(upperCenter + Ow), reinterpret_cast<__ubuf__ uint32_t*>(evenAll), indexBase + 1 * halfMaskWords, 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(lowerLeft   + Ow), reinterpret_cast<__ubuf__ uint32_t*>(evenAll), indexBase + 2 * halfMaskWords, 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(lowerCenter + Ow), reinterpret_cast<__ubuf__ uint32_t*>(oddAll),  indexBase + 3 * halfMaskWords, 1, 1, 0, 8, 0);
        if (isTailIter) {
            set_vector_mask(0, uint64_t(8));
            vector_dup(upperLeft + Ow + curGather, 0.0f, 1, 1, 1, 8, 0);
            vector_dup(lowerLeft + Ow + curGather, 0.0f, 1, 1, 1, 8, 0);
        }
        PipeBarrier<PIPE_V>();

        set_vector_mask(0, uint64_t(curGather + 1));
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(upperRight + Ow), reinterpret_cast<__ubuf__ uint32_t*>(upperLeft + Ow), shift1Mask, 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(lowerRight + Ow), reinterpret_cast<__ubuf__ uint32_t*>(lowerLeft + Ow), shift1Mask, 1, 1, 0, 8, 0);
        PipeBarrier<PIPE_V>();

        set_mask_norm();
        set_vector_mask(0, uint64_t(0x0101010101010101ULL));
        vector_dup(upperLeft + Ow, 0.0f, curMaskRepeats, uint16_t(Ow / 8), 1, uint8_t(Ow), 0);
        vector_dup(lowerLeft + Ow, 0.0f, curMaskRepeats, uint16_t(Ow / 8), 1, uint8_t(Ow), 0);
        set_vector_mask(0, rightMask);
        vector_dup(upperRight + Ow + rightColBase, 0.0f, curMaskRepeats, uint16_t(Ow / 8), 1, uint8_t(Ow), 0);
        vector_dup(lowerRight + Ow + rightColBase, 0.0f, curMaskRepeats, uint16_t(Ow / 8), 1, uint8_t(Ow), 0);
        if (isTailIter) {
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID4);
            const auto* cw = wUbTail + wTailLead;
            w0 = float(cw[0]); w1 = float(cw[1]); w2 = float(cw[2]);
            w3 = float(cw[3]); w4 = float(cw[4]); w5 = float(cw[5]);
            w6 = float(cw[6]); w7 = float(cw[7]); w8 = float(cw[8]);
            if constexpr (FixedBias > 0) bv = float(bUbTail[bTailLead]);
        } else if (iter == 0) {
            if (cacheFullWB) {
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
                const auto* cw = wUb + wLead + fullIdx * 9;
                w0 = float(cw[0]); w1 = float(cw[1]); w2 = float(cw[2]);
                w3 = float(cw[3]); w4 = float(cw[4]); w5 = float(cw[5]);
                w6 = float(cw[6]); w7 = float(cw[7]); w8 = float(cw[8]);
                if constexpr (FixedBias > 0) bv = float(bUb[bLead + fullIdx]);
            } else {
                const auto* cw = wGm + int64_t(ch) * 9;
                w0 = float(cw[0]); w1 = float(cw[1]); w2 = float(cw[2]);
                w3 = float(cw[3]); w4 = float(cw[4]); w5 = float(cw[5]);
                w6 = float(cw[6]); w7 = float(cw[7]); w8 = float(cw[8]);
                if constexpr (FixedBias > 0) bv = float(bGm[ch]);
            }
        }
        PipeBarrier<PIPE_V>();

        set_mask_norm();
        set_vector_mask(0, ~uint64_t(0));
        vmuls(acc0Ptr, lowerLeft, w0, repAll, 1, 1, 8, 8);
        vmuls(acc1Ptr, upperRight + Ow, w5, repAll, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vaxpy(acc0Ptr, lowerCenter,      w1, repAll, 1, 1, 8, 8);
        vaxpy(acc1Ptr, lowerLeft  + Ow,  w6, repAll, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vaxpy(acc0Ptr, lowerRight,       w2, repAll, 1, 1, 8, 8);
        vaxpy(acc1Ptr, lowerCenter + Ow, w7, repAll, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vaxpy(acc0Ptr, upperLeft  + Ow,  w3, repAll, 1, 1, 8, 8);
        vaxpy(acc1Ptr, lowerRight + Ow,  w8, repAll, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vaxpy(acc0Ptr, upperCenter + Ow, w4, repAll, 1, 1, 8, 8);
        if constexpr (FixedBias > 0) {
            vadds(acc1Ptr, acc1Ptr, bv, repAll, 1, 1, 8, 8);
        }
        PipeBarrier<PIPE_V>();
        vadd(acc0Ptr, acc0Ptr, acc1Ptr, repAll, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        set_mask_count();
        set_vector_mask(0, uint64_t(curGather));

        if (iter >= 2) {
            if (slot) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
            else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }
        auto* outPtr = slot ? output1Ptr : output0Ptr;
        if (!isTailIter) {
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(outPtr),
                      reinterpret_cast<__ubuf__ uint32_t*>(acc0Ptr),
                      outputMaskPtr, 1, 1, 0, 8, 0);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(yGm + int64_t(ch) * actualCount),
                            reinterpret_cast<__ubuf__ void*>(outPtr),
                            0, uint16_t(1), outBlocks, uint16_t(0), uint16_t(0));
        } else {
            set_vector_mask(0, uint64_t(halfRows * Ow));
            auto* packSrc = tailBottom ? (acc0Ptr + Ow) : acc0Ptr;
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(outPtr),
                      reinterpret_cast<__ubuf__ uint32_t*>(packSrc),
                      outputMaskPtr, 1, 1, 0, 8, 0);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            const int64_t dstOff = int64_t(ch) * actualCount + (tailBottom ? halfActualCount : 0);
            copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(yGm + dstOff),
                            reinterpret_cast<__ubuf__ void*>(outPtr),
                            0, uint16_t(1), halfOutBlocks, uint16_t(0), uint16_t(0));
        }
        if (slot) SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        slot ^= 1;
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    if (totalIters > 1) WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    if (totalIters > 1) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    set_mask_norm();
    set_vector_mask(uint64_t(-1), uint64_t(-1));
}

template<bool SingleBatch=false, bool MaskGather=false, bool ShiftRight=false, int FixedChannels=0, int FixedBias=-1, bool AlignedInput=false> __aicore__ inline void DwUnalignedRows(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,uint64_t attrs){
    using namespace AscendC;
    const int n=SingleBatch?1:(attrs&65535),c=FixedChannels>0?FixedChannels:int((attrs>>16)&65535),h=(attrs>>32)&255,width=(attrs>>40)&255;
    const int control=(attrs>>48)&255,cores=control>>1,hasBias=FixedBias>=0?FixedBias:control&1;
    constexpr int Ow=40,Count=1280,RawCount=5248,View=1408;
    constexpr bool PairRightShift = ShiftRight && FixedChannels > 0;
    const int rows = (h + 1) / 2;
    const int gatherCount = PairRightShift ? rows * Ow : (rows * Ow + 63) & ~63;
    const int guard = ShiftRight ? 64 * int(uint8_t(attrs >> 56)) : 5120;
    const int MaskWords = ShiftRight ? (guard + 128 + 255) / 256 * 8 : 168;
    constexpr int MaskTaps = ShiftRight ? 2 : 3;
    constexpr int ShiftWords = PairRightShift ? 88 : 48;
    constexpr int UpperLeft = 0;
    constexpr int LowerLeft = PairRightShift ? View + 8 : 3 * View;
    constexpr int UpperCenter = PairRightShift ? 2 * View + 8 : View;
    constexpr int LowerCenter = 3 * View + (PairRightShift ? 8 : View);
    constexpr int UpperRight = PairRightShift ? 4 * View + 8 : 2 * View;
    constexpr int LowerRight = 5 * View + (PairRightShift ? 8 : 0);
    const int indexWords = MaskGather ? 2 * MaskTaps * MaskWords : 3 * gatherCount;
    if constexpr (PairRightShift && AlignedInput && SingleBatch) {
        DwUnalignedRowsAlignedFast<FixedBias>(x, w, b, y, tiling, attrs, FixedChannels / 40, FixedChannels % 40);
        return;
    }
    LocalTensor<float>raw0(TPosition::VECCALC,0,RawCount),raw1(TPosition::VECCALC,24576,RawCount);
    LocalTensor<uint32_t>metadata(TPosition::VECCALC,49152,3*Count+40);auto index=metadata;auto outputMask=metadata[indexWords];
    LocalTensor<float>packed(TPosition::VECCALC,65792,6*View+(PairRightShift ? 8 : 0));
    LocalTensor<float>acc0(TPosition::VECCALC,131072,Count);
    LocalTensor<float>acc1(TPosition::VECCALC,136448,Count);
    LocalTensor<float>acc2(TPosition::VECCALC,141824,Count);
    LocalTensor<uint32_t>colMaskLeft(TPosition::VECCALC,147456,Count);
    LocalTensor<uint32_t>colMaskRight(TPosition::VECCALC,152576,Count);
    LocalTensor<float>wUb(TPosition::VECCALC,157696,256);
    LocalTensor<float>bUb(TPosition::VECCALC,158720,32);
    LocalTensor<float>output0(TPosition::VECCALC,159232,Count),output1(TPosition::VECCALC,164352,Count);
    GlobalTensor<float>xgm,wgm,bgm,ygm;GlobalTensor<uint32_t>meta;
    xgm.SetGlobalBuffer((__gm__ float*)x);wgm.SetGlobalBuffer((__gm__ float*)w);bgm.SetGlobalBuffer((__gm__ float*)b);ygm.SetGlobalBuffer((__gm__ float*)y);
    meta.SetGlobalBuffer((__gm__ uint32_t*)(tiling+sizeof(DwHeader)));
    const __gm__ float* wGm = reinterpret_cast<const __gm__ float*>(w);
    const __gm__ float* bGm = reinterpret_cast<const __gm__ float*>(b);
    constexpr int fixedOwners = 40;
    const int total = n * c, launchIndex = GetBlockIdx();
    // Transpose the 5 by 8 owner grid to spread the larger intervals.
    const int block = FixedChannels > 0 ? (launchIndex % 8) * 5 + launchIndex / 8 : launchIndex;
    const int q = FixedChannels > 0 ? FixedChannels / fixedOwners : (SingleBatch ? int(attrs & 255) : total / cores);
    const int r = FixedChannels > 0 ? FixedChannels % fixedOwners : (SingleBatch ? int((attrs >> 8) & 255) : total % cores);
    const int begin=block*q+(block<r?block:r),end=begin+q+(block<r);
    if (begin >= end) return;
    const int firstChannel=begin/n;
    const int lastChannel=(end-1)/n;
    const int channelCount=lastChannel-firstChannel+1;
    const bool cacheWeights = (channelCount <= 26);
    const int plane = h * width, actualOw = (width + 1) / 2, actualCount = rows * actualOw;
    const bool useAlignedOutput = PairRightShift && (actualCount & 7) == 0 &&
        (reinterpret_cast<uint64_t>(y) & 31) == 0;
    // Even heights have no missing odd row. Otherwise the final odd row
    // selects one full row from the existing zero guard.
    const int rawScan = PairRightShift
        ? ((h & 1) ? guard + Ow : plane + 8 + Ow - actualOw)
        : guard + 128;
    if constexpr (ShiftRight) {
        // The prefix occupies the first block of each slot. The tail begins
        // after the rounded DMA destination, so Vector can clear both in flight.
        const int64_t first = int64_t(begin % n) * c + firstChannel;
        DwUnalignedLoad<AlignedInput>(raw0, xgm, first, plane);
    }
    DataCopy(metadata,meta,indexWords+40+(ShiftRight ? ShiftWords : 0));
    if (cacheWeights) {
        const int wc = channelCount * 9;
        DataCopyPad(wUb, wgm[firstChannel * 9], DataCopyExtParams{1, uint32_t(wc * 4), 0, 0, 0},
                    DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        if (hasBias) {
            DataCopyPad(bUb, bgm[firstChannel], DataCopyExtParams{1, uint32_t(channelCount * 4), 0, 0, 0},
                        DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID3);
    }
    auto* colMaskLeftPtr = reinterpret_cast<__ubuf__ uint32_t*>(colMaskLeft.GetPhyAddr());
    auto* colMaskRightPtr = reinterpret_cast<__ubuf__ uint32_t*>(colMaskRight.GetPhyAddr());
    const uint8_t maskRepeats = uint8_t(((h + 1) / 2 + 7) / 8);
    const uint8_t andRepeats = uint8_t((rows * Ow + 63) / 64);
    const int tailStart = ((plane + (ShiftRight ? 7 : 0)) / 8) * 8 + 8;
    const int tailCount = (width + 7) / 8 * 8 + 8;
    SetMaskNorm();SetVectorMask<float>(0,uint64_t(0xffff));
    Duplicate<float,false>(raw0,0.0f,uint64_t(64),uint8_t(1),uint16_t(24576/32),uint8_t(1));
    Duplicate<float,false>(raw0[guard],0.0f,uint64_t(64),uint8_t(16),uint16_t(24576/32),uint8_t(1));
    Duplicate<float,false>(raw0[tailStart],0.0f,uint64_t(64),uint8_t(tailCount/8),uint16_t(24576/32),uint8_t(1));
    if constexpr (MaskGather) {
        set_vector_mask(0, ~uint64_t(0));
        vector_dup(colMaskLeftPtr, ~uint32_t(0), andRepeats, 1, 1, 8, 0);
        if (ShiftRight || width % 2 != 0) {
            vector_dup(colMaskRightPtr, ~uint32_t(0), andRepeats, 1, 1, 8, 0);
        }
        PipeBarrier<PIPE_V>();
        set_vector_mask(0, uint64_t(0x0101010101010101ULL));
        vector_dup(colMaskLeftPtr, uint32_t(0), maskRepeats, uint16_t(Ow / 8), 1, uint8_t(Ow), 0);
        if (ShiftRight || width % 2 != 0) {
            const uint64_t rightMask = uint64_t(0x0101010101010101ULL) << ((actualOw - 1) % 8);
            set_vector_mask(0, rightMask);
            vector_dup(colMaskRightPtr + 32, uint32_t(0), maskRepeats, uint16_t(Ow / 8), 1, uint8_t(Ow), 0);
        }
    }
    ResetMask();SetMaskNorm();
    if constexpr (ShiftRight) PipeBarrier<PIPE_V>();
    else NsDepthwiseConv2D::Sync<HardEvent::V_MTE2>();
    int channel=firstChannel,batch=begin%n,previous=-1,slot=0;int64_t nc=int64_t(batch)*c+channel;
    if constexpr (!ShiftRight) DwUnalignedLoad(raw0,xgm,nc,plane);
    if constexpr (PairRightShift) {
        // Zero the gap carried into the lower right view's prefix.
        Duplicate(packed[UpperLeft + Ow + gatherCount], 0.0f, LowerLeft - gatherCount);
        Duplicate(packed[LowerLeft + Ow + gatherCount], 0.0f, 8);
        Duplicate(packed[LowerCenter], 0.0f, Ow);
        PipeBarrier<PIPE_V>();
        SetMaskCount();
    } else {
        SetMaskNorm();SetVectorMask<float>(0,(uint64_t(1)<<Ow)-1);
        Duplicate<float,false>(packed,0.0f,uint64_t(64),uint8_t(6),uint16_t(1),uint8_t(View/8));
        ResetMask();SetMaskNorm();
        if constexpr (ShiftRight) {
            Duplicate(packed[Ow + gatherCount], 0.0f, 8);
            Duplicate(packed[3 * View + Ow + gatherCount], 0.0f, 8);
            PipeBarrier<PIPE_V>();
            SetMaskCount();
        }
    }
    if (cacheWeights) {
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
    }
    const auto* wUbPtr = reinterpret_cast<const __ubuf__ float*>(wUb.GetPhyAddr());
    const auto* bUbPtr = reinterpret_cast<const __ubuf__ float*>(bUb.GetPhyAddr());
    float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,a8=0,bv=0;
    for(int task=begin;task<end;++task){
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        auto raw=slot?raw1:raw0;
        int nextBatch=batch+1,nextChannel=channel;if(nextBatch==n){nextBatch=0;++nextChannel;}
        const int64_t nextNc=int64_t(nextBatch)*c+nextChannel;
        if(task+1<end){if(task>begin){if(slot)WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);else WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);}DwUnalignedLoad<AlignedInput>(slot?raw0:raw1,xgm,nextNc,plane);}
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        auto packedBase = reinterpret_cast<__ubuf__ uint32_t*>(packed.GetPhyAddr());
        auto indexBase = reinterpret_cast<__ubuf__ uint32_t*>(index.GetPhyAddr());
        if constexpr (MaskGather) {
            const auto source = reinterpret_cast<__ubuf__ uint32_t*>(raw.GetPhyAddr());
            // The odd-width route leaves the counter mode active after the previous store.
            if constexpr (!ShiftRight) set_mask_count();
            set_vector_mask(0, uint64_t(rawScan));
            #pragma unroll
            for (int view = 0; view < 2 * MaskTaps; ++view) {
                const int destination = PairRightShift
                    ? (view == 0 ? UpperLeft : view == 1 ? UpperCenter : view == 2 ? LowerLeft : LowerCenter)
                    : ((view / MaskTaps) * 3 + view % MaskTaps) * View;
                vreducev2(packedBase + destination + Ow, source, indexBase + view * MaskWords,
                          uint8_t(1), uint8_t(1), uint8_t(0), uint16_t(8), uint16_t(0));
            }
            PipeBarrier<PIPE_V>();
            if (slot) SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
            else SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
            if constexpr (ShiftRight) {
                auto shift = indexBase + indexWords + 40;
                if constexpr (PairRightShift) {
                    // The two odd-sample views are adjacent with an aligned gap.
                    // Both shifted results have the same View stride.
                    set_vector_mask(0, uint64_t(LowerLeft + gatherCount + 1));
                    vreducev2(packedBase + UpperRight + Ow, packedBase + UpperLeft + Ow, shift,
                              uint8_t(1), uint8_t(1), uint8_t(0), uint16_t(8), uint16_t(0));
                } else {
                    set_vector_mask(0, uint64_t(gatherCount + 1));
                    vreducev2(packedBase + UpperRight + Ow, packedBase + UpperLeft + Ow, shift,
                              uint8_t(1), uint8_t(1), uint8_t(0), uint16_t(8), uint16_t(0));
                    vreducev2(packedBase + LowerRight + Ow, packedBase + LowerLeft + Ow, shift,
                              uint8_t(1), uint8_t(1), uint8_t(0), uint16_t(8), uint16_t(0));
                }
                PipeBarrier<PIPE_V>();
            }

            // Full-mask contiguous vand column zeroing (ZERO partial-block RMW!)
            set_mask_norm();
            set_vector_mask(uint64_t(-1), uint64_t(-1));
            vand(reinterpret_cast<__ubuf__ uint16_t*>(packedBase + Ow),
                 reinterpret_cast<__ubuf__ uint16_t*>(packedBase + Ow),
                 reinterpret_cast<__ubuf__ uint16_t*>(colMaskLeftPtr),
                 andRepeats, 1, 1, 1, 8, 8, 8);
            vand(reinterpret_cast<__ubuf__ uint16_t*>(packedBase + LowerLeft + Ow),
                 reinterpret_cast<__ubuf__ uint16_t*>(packedBase + LowerLeft + Ow),
                 reinterpret_cast<__ubuf__ uint16_t*>(colMaskLeftPtr),
                 andRepeats, 1, 1, 1, 8, 8, 8);
            if (ShiftRight || width % 2 != 0) {
                vand(reinterpret_cast<__ubuf__ uint16_t*>(packedBase + UpperRight + Ow),
                     reinterpret_cast<__ubuf__ uint16_t*>(packedBase + UpperRight + Ow),
                     reinterpret_cast<__ubuf__ uint16_t*>(colMaskRightPtr),
                     andRepeats, 1, 1, 1, 8, 8, 8);
                vand(reinterpret_cast<__ubuf__ uint16_t*>(packedBase + LowerRight + Ow),
                     reinterpret_cast<__ubuf__ uint16_t*>(packedBase + LowerRight + Ow),
                     reinterpret_cast<__ubuf__ uint16_t*>(colMaskRightPtr),
                     andRepeats, 1, 1, 1, 8, 8, 8);
            }
            PipeBarrier<PIPE_V>();
        } else {
            SetMaskNorm();
            SetVectorMask<float>(0, ~uint64_t(0));
            const uint32_t sourceBase = uint32_t(uint64_t(raw.GetPhyAddr()));
            #pragma unroll
            for (int parity = 0; parity < 2; ++parity) {
                #pragma unroll
                for (int kw = 0; kw < 3; ++kw) {
                    vgather(packedBase + (parity * 3 + kw) * View + Ow, indexBase + kw * gatherCount,
                            sourceBase + uint32_t(parity * width * 4), uint16_t(8), uint8_t(gatherCount / 64));
                }
            }
            PipeBarrier<PIPE_V>();
            if (slot) SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
            else SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        }
        // Read coefficients from UB cache (0 scalar GM stalls!) when cached; fallback to GM otherwise.
        if (channel != previous) {
            if (cacheWeights) {
                const int rel = channel - firstChannel;
                const auto* cw = wUbPtr + rel * 9;
                a0 = cw[0]; a1 = cw[1]; a2 = cw[2];
                a3 = cw[3]; a4 = cw[4]; a5 = cw[5];
                a6 = cw[6]; a7 = cw[7]; a8 = cw[8];
                if (hasBias) bv = bUbPtr[rel];
            } else {
                const __gm__ float* cw = wGm + channel * 9;
                a0 = cw[0]; a1 = cw[1]; a2 = cw[2];
                a3 = cw[3]; a4 = cw[4]; a5 = cw[5];
                a6 = cw[6]; a7 = cw[7]; a8 = cw[8];
                if (hasBias) bv = bGm[channel];
            }
            previous = channel;
        }
        // 3-accumulator direct CCE 9-tap compute: only 5 PipeBarriers instead of 9, zero Muls/Axpy wrapper overhead!
        auto* packedF32 = reinterpret_cast<__ubuf__ float*>(packed.GetPhyAddr());
        auto* acc0Ptr = reinterpret_cast<__ubuf__ float*>(acc0.GetPhyAddr());
        auto* acc1Ptr = reinterpret_cast<__ubuf__ float*>(acc1.GetPhyAddr());
        auto* acc2Ptr = reinterpret_cast<__ubuf__ float*>(acc2.GetPhyAddr());
        set_mask_count();
        set_vector_mask(0, uint64_t(gatherCount));
        vmuls(acc0Ptr, packedF32 + LowerLeft,        a0, 1, 1, 1, 8, 8);
        vmuls(acc1Ptr, packedF32 + UpperLeft + Ow,   a3, 1, 1, 1, 8, 8);
        vmuls(acc2Ptr, packedF32 + LowerLeft + Ow,   a6, 1, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vaxpy(acc0Ptr, packedF32 + LowerCenter,      a1, 1, 1, 1, 8, 8);
        vaxpy(acc1Ptr, packedF32 + UpperCenter + Ow, a4, 1, 1, 1, 8, 8);
        vaxpy(acc2Ptr, packedF32 + LowerCenter + Ow, a7, 1, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vaxpy(acc0Ptr, packedF32 + LowerRight,       a2, 1, 1, 1, 8, 8);
        vaxpy(acc1Ptr, packedF32 + UpperRight + Ow,  a5, 1, 1, 1, 8, 8);
        vaxpy(acc2Ptr, packedF32 + LowerRight + Ow,  a8, 1, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vadd(acc1Ptr, acc1Ptr, acc0Ptr, 1, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vadd(acc1Ptr, acc1Ptr, acc2Ptr, 1, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        if (hasBias) {
            vadds(acc1Ptr, acc1Ptr, bv, 1, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
        }
        if(task-begin>=2){if(slot)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);}
        auto output=slot?output1:output0;
        vreducev2((__ubuf__ uint32_t*)output.GetPhyAddr(),(__ubuf__ uint32_t*)acc1Ptr,
            (__ubuf__ uint32_t*)outputMask.GetPhyAddr(),uint8_t(1),uint8_t(1),uint8_t(0),uint16_t(8),uint16_t(0));
        if constexpr (!ShiftRight) {
            ResetMask();
            SetMaskNorm();
        }
        NsDepthwiseConv2D::Sync<HardEvent::V_MTE3>();
        auto destination = ygm[nc * actualCount];
        if (useAlignedOutput) {
            DataCopy(destination, output, actualCount);
        } else {
            DataCopyPad(destination, output, DataCopyExtParams{1, uint32_t(actualCount * sizeof(float)), 0, 0, 0});
        }
        if(slot)SetFlag<HardEvent::MTE3_V>(EVENT_ID2);else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        slot^=1;batch=nextBatch;channel=nextChannel;nc=nextNc;
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    if constexpr (ShiftRight) {
        ResetMask();
        SetMaskNorm();
    }
}
template<bool SingleBatch=false> __aicore__ inline void dw_unaligned_value_entry(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,uint64_t attrs){
    AscendC::InitSocState();DwUnalignedRows<SingleBatch>(x,w,b,y,tiling,attrs);
}

__aicore__ inline void dw_guard_nc_value_entry(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,uint64_t attrs){
    AscendC::InitSocState();DwHeader d{};
    d.n=attrs&65535;d.c=(attrs>>16)&65535;d.h=(attrs>>32)&255;d.w=(attrs>>40)&255;
    const int control=(attrs>>48)&255;d.coreCount=control>>1;d.hasBias=control&1;
    NsDepthwiseConv2D::DepthwiseGuardViews<float> op;op.Init(x,w,b,y,&d);op.ProcessNCOrder();
}

template<int Width> __aicore__ inline void dw_guard_nc_static_entry(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,uint64_t attrs){
    AscendC::InitSocState();DwHeader d{};
    d.n=attrs&65535;d.c=(attrs>>16)&65535;d.h=(attrs>>32)&255;d.w=Width;
    const int control=(attrs>>48)&255;d.coreCount=control>>1;d.hasBias=control&1;
    NsDepthwiseConv2D::DepthwiseGuardViews<float,Width> op;op.Init(x,w,b,y,&d);op.ProcessNCOrder(tiling);
}

template<bool ThreeRead=false> __aicore__ inline void dw_window_value_entry(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,uint64_t attrs,uint64_t ownerParams){
    AscendC::InitSocState();
    DwHeader d{};d.n=attrs&8191;d.c=(attrs>>13)&8191;d.h=(attrs>>26)&255;d.w=(attrs>>34)&127;
    d.coreCount=(attrs>>41)&63;d.hasBias=(attrs>>47)&1;d.dilation=((attrs>>48)&1)+1;d.pad=d.dilation;
    d.packStride=(attrs>>49)&8191;d.tileWidth=((d.packStride+255)/256)*8;
    NsDepthwiseConv2D::DepthwiseFullHalfWindows op;op.Init(x,w,b,y,&d,tiling);
    op.Process<true,ThreeRead>(uint32_t(ownerParams),uint32_t(ownerParams>>32));
}



static inline bool DwHalfPairEligible(const DwHeader& h){
    if(h.n<2 || h.n%2 || h.c<1 || h.coreCount<1)return false;
    const int64_t batches=h.n/2,total=batches*h.c,cores=h.coreCount;
    if(total<cores)return false;
    const int64_t maxPairs=(total+cores-1)/cores;
    const int64_t maxChannels=(maxPairs+batches-2)/batches+1;
    return maxPairs>=2 && maxChannels*9<=240 && maxChannels<=32;
}

static inline bool DwHalfPairTailEligible(const DwHeader& h){
    if(!DwHalfPairEligible(h))return false;
    const int64_t total=h.n*h.c,cores=h.coreCount,maxPlanes=(total+cores-1)/cores;
    const int64_t maxPairs=(total/2+cores-1)/cores,maxChannels=(maxPlanes+h.n-2)/h.n+1;
    return 2*maxPairs>maxPlanes && maxChannels*9<=240 && maxChannels<=32;
}

static inline bool DwThreeWindowEligible(const DwHeader& h){
    const int64_t delta=2*h.dilation*(h.w-1),span=h.h*h.w+2*h.dilation+delta,words=((span+31)/32+7)/8*8;
    return delta>0 && delta%16==0 && 9*h.packStride+delta<=38880 && h.h*h.w+2*h.dilation<=h.packStride &&
           (span+15)/16*16<=2*h.packStride && 2*words<=2160 && 9*h.tileWidth+2*words<=4096;
}
template<int Width> __aicore__ inline void dw_guard_channel_entry(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,uint64_t attrs){
    AscendC::InitSocState();
    DwHeader d{};d.n=attrs&65535;d.c=(attrs>>16)&65535;d.h=(attrs>>32)&255;d.w=Width;
    const int32_t control=(attrs>>48)&255;d.coreCount=control>>1;d.hasBias=control&1;
    NsDepthwiseConv2D::DepthwiseGuardViews<float,Width> op;op.Init(x,w,b,y,&d);op.ProcessChannelOrder(tiling);
}

template<int Width> __aicore__ inline void dw_guard_readbalance_entry(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,uint64_t attrs){
    AscendC::InitSocState();
    DwHeader d{};d.n=attrs&65535;d.c=(attrs>>16)&65535;d.h=(attrs>>32)&255;d.w=Width;
    const int32_t control=(attrs>>48)&255;d.coreCount=control>>1;d.hasBias=control&1;
    NsDepthwiseConv2D::DepthwiseGuardViews<float,Width> op;op.Init(x,w,b,y,&d);op.template ProcessChannelOrder<3>(tiling);
}

template<int Width> __aicore__ inline void dw_guard_copyonly_entry(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,uint64_t attrs){
    AscendC::InitSocState();
    DwHeader d{};d.n=attrs&65535;d.c=(attrs>>16)&65535;d.h=(attrs>>32)&255;d.w=Width;
    const int32_t control=(attrs>>48)&255;d.coreCount=control>>1;d.hasBias=control&1;
    NsDepthwiseConv2D::DepthwiseGuardViews<float,Width> op;op.Init(x,w,b,y,&d);op.template ProcessChannelOrder<0>(tiling);
}
template<int Width,int Height> __aicore__ inline void dw_guard_stream_entry(
    GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,uint64_t attrs){
    AscendC::InitSocState();DwHeader d{};
    d.n=attrs&65535;d.c=(attrs>>16)&65535;d.h=Height;d.w=Width;
    const int control=(attrs>>48)&255;d.coreCount=control>>1;d.hasBias=control&1;
    NsDepthwiseConv2D::DepthwiseGuardViews<float,Width> op;op.Init(x,w,b,y,&d);
    op.template ProcessCoefficientStream<0>(tiling);
}
template<int Width,int Height> __aicore__ inline void dw_guard_pointer_entry(
    GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,uint64_t attrs){
    AscendC::InitSocState();DwHeader d{};
    d.n=attrs&65535;d.c=(attrs>>16)&65535;d.h=Height;d.w=Width;
    const int control=(attrs>>48)&255;d.coreCount=control>>1;d.hasBias=control&1;
    NsDepthwiseConv2D::DepthwiseGuardViews<float,Width> op;op.Init(x,w,b,y,&d);
    op.template ProcessCoefficientPointer<0>(tiling);
}
template<int Width,int Height> __aicore__ inline void dw_guard_twin_entry(
    GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,uint64_t attrs){
    AscendC::InitSocState();DwHeader d{};
    d.n=attrs&65535;d.c=(attrs>>16)&65535;d.h=Height;d.w=Width;
    const int control=(attrs>>48)&255;d.coreCount=control>>1;d.hasBias=control&1;
    NsDepthwiseConv2D::DepthwiseGuardViews<float,Width> op;op.Init(x,w,b,y,&d);
    op.template ProcessCoefficientTwin<0>(tiling);
}
template<int Width,int Height> __aicore__ inline void dw_guard_native_entry(
    GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,uint64_t attrs){
    AscendC::InitSocState();DwHeader d{};
    d.n=attrs&65535;d.c=(attrs>>16)&65535;d.h=Height;d.w=Width;
    const int control=(attrs>>48)&255;d.coreCount=control>>1;d.hasBias=control&1;
    NsDepthwiseConv2D::DepthwiseGuardViews<float,Width> op;op.Init(x,w,b,y,&d);
    op.template ProcessNativeTwin<0>(tiling);
}
template<int Width,int Height> __aicore__ inline void dw_guard_fullnative_entry(
    GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,uint64_t attrs){
    AscendC::InitSocState();DwHeader d{};
    d.n=attrs&65535;d.c=(attrs>>16)&65535;d.h=Height;d.w=Width;
    const int control=(attrs>>48)&255;d.coreCount=control>>1;d.hasBias=control&1;
    NsDepthwiseConv2D::DepthwiseGuardViews<float,Width> op;op.Init(x,w,b,y,&d);
    op.template ProcessFullNative<0>(tiling);
}
template<int Width,int Height> __aicore__ inline void dw_guard_copyrotate_entry(
    GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,uint64_t attrs){
    DwHeader d{};
    d.n=attrs&65535;d.c=(attrs>>16)&65535;d.h=Height;d.w=Width;
    const int control=(attrs>>48)&255;d.coreCount=control>>1;d.hasBias=control&1;
    NsDepthwiseConv2D::DepthwiseGuardViews<float,Width> op;op.Init(x,w,b,y,&d);
    op.template ProcessCopyRotate<0>(x,w,b,y);
}
static inline bool DwChannelOrderEligible(const DwHeader& h){
    const int64_t count=(h.n*h.c+h.coreCount-1)/h.coreCount,maxChannels=(count+h.n-2)/h.n+1;
    return h.w==64 && h.n>1 && count>=4 && maxChannels*9<=240 && maxChannels<=32;
}
template<int Width,int TileRows,int D> __aicore__ inline void DwDensePairLoad(
    AscendC::LocalTensor<half> raw,AscendC::GlobalTensor<half> xgm,int64_t nc,int64_t total,int h,int c){
    using namespace AscendC;
    constexpr int View=((2*TileRows+4*D+7)/8*8)*Width;
    const int plane=h*Width,join=plane+2*D*Width;
    #pragma unroll
    for(int image=0;image<2;++image){
        const int base=image*join;const int64_t origin=(nc+image*c)*plane;
        DataCopy(raw[View+base+D*Width],xgm[origin],plane);
        DataCopyPad(raw[base+D*Width],xgm[origin],DataCopyExtParams{1,uint32_t(plane*2),0,0,0},DataCopyPadExtParams<half>{true,D,uint8_t(16-D),half(0)});
        DataCopyPad(raw[2*View+base+D*Width-16],xgm[origin],DataCopyExtParams{1,uint32_t(plane*2),0,0,0},DataCopyPadExtParams<half>{true,uint8_t(16-D),D,half(0)});
    }
}
template<int Width,int TileRows,int D> __aicore__ inline void DwDensePairInit(AscendC::LocalTensor<half> raw,int plane){
    using namespace AscendC;
    constexpr int View=((2*TileRows+4*D+7)/8*8)*Width;
    SetMaskNorm();SetVectorMask<half>(0,uint64_t(0x0000ffffffffffff));
    Duplicate<half,false>(raw,half(0),uint64_t(128),uint8_t(D*Width/16),uint16_t(View/16),uint8_t(1));
    Duplicate<half,false>(raw[plane+D*Width],half(0),uint64_t(128),uint8_t(2*D*Width/16),uint16_t(View/16),uint8_t(1));
    Duplicate<half,false>(raw[2*plane+3*D*Width],half(0),uint64_t(128),uint8_t(D*Width/16),uint16_t(View/16),uint8_t(1));
    ResetMask();SetMaskNorm();
}
template<int Width,int TileRows,int D> __aicore__ inline void DwHalfDensePair(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,uint64_t attrs){
    using namespace AscendC;
    static_assert(Width==32 || Width==64,"aligned row domain");
    const int n=attrs&65535,c=(attrs>>16)&65535,h=(attrs>>32)&255,cores=(attrs>>40)&255,hasBias=(attrs>>48)&1;
    constexpr int ZeroRows=(2*TileRows+4*D+7)/8*8,View=ZeroRows*Width,RawCount=3*View,Capacity=(2*TileRows+2*D)*Width;
    constexpr int AccBase=(4*RawCount+511)/512*512,OutputBase=AccBase+4*Capacity,WeightBase=OutputBase+4*Capacity,BiasBase=WeightBase+512;
    static_assert(BiasBase+128<188416,"SDK scratch reserved");
    LocalTensor<half>raw0(TPosition::VECCALC,0,RawCount),raw1(TPosition::VECCALC,2*RawCount,RawCount);
    LocalTensor<float>acc(TPosition::VECCALC,AccBase,Capacity),bias(TPosition::VECCALC,BiasBase,32);
    LocalTensor<half>out0(TPosition::VECCALC,OutputBase,Capacity),out1(TPosition::VECCALC,OutputBase+2*Capacity,Capacity),weights(TPosition::VECCALC,WeightBase,240);
    GlobalTensor<half>xgm,wgm,ygm;GlobalTensor<float>bgm;
    xgm.SetGlobalBuffer((__gm__ half*)x);wgm.SetGlobalBuffer((__gm__ half*)w);ygm.SetGlobalBuffer((__gm__ half*)y);bgm.SetGlobalBuffer((__gm__ float*)b);
    const int batches=n/2,total=batches*c,block=GetBlockIdx(),q=total/cores,r=total%cores;
    const int begin=block*q+(block<r?block:r),end=begin+q+(block<r),firstChannel=begin/batches,channels=(end-1)/batches-firstChannel+1;
    const int wc=channels*9,plane=h*Width,join=plane+2*D*Width,count=2*plane+2*D*Width;const int64_t planes=int64_t(n)*c;
    DataCopyPad(weights,wgm[firstChannel*9],DataCopyExtParams{1,uint32_t(wc*2),0,0,0},DataCopyPadExtParams<half>{true,0,uint8_t((wc+15)/16*16-wc),half(0)});
    if(hasBias)DataCopyPad(bias,bgm[firstChannel],DataCopyExtParams{1,uint32_t(channels*4),0,0,0},DataCopyPadExtParams<float>{true,0,uint8_t((channels+7)/8*8-channels),0.0f});
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    DwDensePairInit<Width,TileRows,D>(raw0,plane);if(end-begin>1)DwDensePairInit<Width,TileRows,D>(raw1,plane);
    NsDepthwiseConv2D::Sync<HardEvent::V_MTE2>();
    int channel=firstChannel,batch=begin%batches,previous=-1,slot=0;int64_t nc=int64_t(2*batch)*c+channel;
    DwDensePairLoad<Width,TileRows,D>(raw0,xgm,nc,planes,h,c);
    half a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,a8=0;float bv=0;
    for(int task=begin;task<end;++task){
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        int nextBatch=batch+1,nextChannel=channel;if(nextBatch==batches){nextBatch=0;++nextChannel;}
        const int64_t nextNc=int64_t(2*nextBatch)*c+nextChannel;
        if(task+1<end){
            if(task>begin){if(slot)WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);else WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);}
            DwDensePairLoad<Width,TileRows,D>(slot?raw0:raw1,xgm,nextNc,planes,h,c);
        }
        if(task==begin)WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        if(channel!=previous){
            auto fw=weights[(channel-firstChannel)*9];
            a0=NsDepthwiseConv2D::DwCoefficientRead(fw,0);a1=NsDepthwiseConv2D::DwCoefficientRead(fw,1);a2=NsDepthwiseConv2D::DwCoefficientRead(fw,2);
            a3=NsDepthwiseConv2D::DwCoefficientRead(fw,3);a4=NsDepthwiseConv2D::DwCoefficientRead(fw,4);a5=NsDepthwiseConv2D::DwCoefficientRead(fw,5);
            a6=NsDepthwiseConv2D::DwCoefficientRead(fw,6);a7=NsDepthwiseConv2D::DwCoefficientRead(fw,7);a8=NsDepthwiseConv2D::DwCoefficientRead(fw,8);
            bv=hasBias?NsDepthwiseConv2D::DwCoefficientRead(bias,channel-firstChannel):0.0f;
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);auto raw=slot?raw1:raw0;
        constexpr uint64_t bits=(uint64_t(1)<<D)-1,leftMask=bits*uint64_t(0x0001000100010001),rightMask=(bits<<(16-D))*uint64_t(0x0001000100010001);
        SetMaskNorm();SetVectorMask<half>(leftMask,leftMask);
        Duplicate<half,false>(raw,half(0),uint64_t(128),uint8_t(ZeroRows/8),uint16_t(Width/16),uint8_t(Width/2));PipeBarrier<PIPE_V>();
        SetVectorMask<half>(rightMask,rightMask);
        Duplicate<half,false>(raw[2*View+Width-16],half(0),uint64_t(128),uint8_t(ZeroRows/8),uint16_t(Width/16),uint8_t(Width/2));
        SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(count));
        Cast<float,half,false>(acc,raw,RoundMode::CAST_NONE,uint64_t(64),uint8_t(1),UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        const bool prefetchCoefficients=task+1<end && nextChannel!=channel;
        if(prefetchCoefficients){
            auto nextWeights=weights[(nextChannel-firstChannel)*9];
        Muls<float,false>(acc,acc,float(a0),uint64_t(64),uint8_t(1),UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
        a0=NsDepthwiseConv2D::DwCoefficientRead(nextWeights,0);
        Axpy<float,half,false>(acc,raw[View],a1,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        a1=NsDepthwiseConv2D::DwCoefficientRead(nextWeights,1);
        Axpy<float,half,false>(acc,raw[2*View],a2,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        a2=NsDepthwiseConv2D::DwCoefficientRead(nextWeights,2);
        Axpy<float,half,false>(acc,raw[D*Width],a3,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        a3=NsDepthwiseConv2D::DwCoefficientRead(nextWeights,3);
        Axpy<float,half,false>(acc,raw[View+D*Width],a4,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        a4=NsDepthwiseConv2D::DwCoefficientRead(nextWeights,4);
        Axpy<float,half,false>(acc,raw[2*View+D*Width],a5,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        a5=NsDepthwiseConv2D::DwCoefficientRead(nextWeights,5);
        Axpy<float,half,false>(acc,raw[2*D*Width],a6,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        a6=NsDepthwiseConv2D::DwCoefficientRead(nextWeights,6);
        Axpy<float,half,false>(acc,raw[View+2*D*Width],a7,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        a7=NsDepthwiseConv2D::DwCoefficientRead(nextWeights,7);
        Axpy<float,half,false>(acc,raw[2*View+2*D*Width],a8,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        a8=NsDepthwiseConv2D::DwCoefficientRead(nextWeights,8);
        }else{
        Muls<float,false>(acc,acc,float(a0),uint64_t(64),uint8_t(1),UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[View],a1,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[2*View],a2,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[D*Width],a3,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[View+D*Width],a4,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[2*View+D*Width],a5,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[2*D*Width],a6,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[View+2*D*Width],a7,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[2*View+2*D*Width],a8,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        }
        if(slot)SetFlag<HardEvent::V_MTE2>(EVENT_ID2);else SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        if(hasBias){Adds<float,false>(acc,acc,bv,count);PipeBarrier<PIPE_V>();}
        if(prefetchCoefficients && hasBias)bv=NsDepthwiseConv2D::DwCoefficientRead(bias,nextChannel-firstChannel);
        if(task-begin>=2){if(slot)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);}
        auto output=slot?out1:out0;
        Cast<half,float,false>(output,acc,RoundMode::CAST_RINT,uint64_t(64),uint8_t(1),UnaryRepeatParams{1,1,4,8});ResetMask();SetMaskNorm();
        NsDepthwiseConv2D::Sync<HardEvent::V_MTE3>();
        DataCopy(ygm[nc*plane],output,plane);DataCopy(ygm[(nc+c)*plane],output[join],plane);
        if(slot)SetFlag<HardEvent::MTE3_V>(EVENT_ID2);else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        slot^=1;previous=prefetchCoefficients?nextChannel:channel;batch=nextBatch;channel=nextChannel;nc=nextNc;
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
}
template<int Width,int TileRows,int D> __aicore__ inline void DwDensePairBatchedLoad(
    AscendC::LocalTensor<half> raw,AscendC::GlobalTensor<half> xgm,int64_t nc,int64_t total,int h,int c){
    using namespace AscendC;
    constexpr int View=((2*TileRows+4*D+7)/8*8)*Width;
    const int plane=h*Width;const int64_t origin=nc*plane;
    const uint32_t sourceStride=uint32_t(int64_t(c-1)*plane*2);
    if(sourceStride/32<=65535){
        DataCopy(raw[View+D*Width],xgm[origin],
            DataCopyParams{2,uint16_t(plane/16),uint16_t(sourceStride/32),uint16_t(2*D*Width/16)});
    }else{
        DataCopyPad(raw[View+D*Width],xgm[origin],
            DataCopyExtParams{2,uint32_t(plane*2),sourceStride,uint32_t(2*D*Width/16),0},
            DataCopyPadExtParams<half>{false,0,0,half(0)});
    }
    DataCopyPad(raw[D*Width],xgm[origin],
        DataCopyExtParams{2,uint32_t(plane*2),sourceStride,uint32_t((2*D*Width-16)/16),0},
        DataCopyPadExtParams<half>{true,D,uint8_t(16-D),half(0)});
    DataCopyPad(raw[2*View+D*Width-16],xgm[origin],
        DataCopyExtParams{2,uint32_t(plane*2),sourceStride,uint32_t((2*D*Width-16)/16),0},
        DataCopyPadExtParams<half>{true,uint8_t(16-D),D,half(0)});
}
#pragma begin_pipe(V)
template<int Width,int View,int D> __aicore__ inline void DwHalfNativeMath(
    __ubuf__ float* __restrict__ acc,__ubuf__ half* __restrict__ raw,
    const __ubuf__ half* __restrict__ fw){
    using namespace AscendC;
    {float value=float(fw[0]);vmuls(acc,acc,value,1,1,1,8,8);}PipeBarrier<PIPE_V>();
    {half value=fw[1];vaxpy(acc,raw+View,value,1,1,1,8,4);}PipeBarrier<PIPE_V>();
    {half value=fw[2];vaxpy(acc,raw+2*View,value,1,1,1,8,4);}PipeBarrier<PIPE_V>();
    {half value=fw[3];vaxpy(acc,raw+D*Width,value,1,1,1,8,4);}PipeBarrier<PIPE_V>();
    {half value=fw[4];vaxpy(acc,raw+View+D*Width,value,1,1,1,8,4);}PipeBarrier<PIPE_V>();
    {half value=fw[5];vaxpy(acc,raw+2*View+D*Width,value,1,1,1,8,4);}PipeBarrier<PIPE_V>();
    {half value=fw[6];vaxpy(acc,raw+2*D*Width,value,1,1,1,8,4);}PipeBarrier<PIPE_V>();
    {half value=fw[7];vaxpy(acc,raw+View+2*D*Width,value,1,1,1,8,4);}PipeBarrier<PIPE_V>();
    {half value=fw[8];vaxpy(acc,raw+2*View+2*D*Width,value,1,1,1,8,4);}PipeBarrier<PIPE_V>();
}
#pragma end_pipe
template<int Width,int TileRows,int D> __aicore__ inline void DwHalfNativeStream(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,uint64_t attrs){
    using namespace AscendC;
    static_assert(Width==32 || Width==64,"aligned row domain");
    const int n=attrs&65535,c=(attrs>>16)&65535,h=TileRows,cores=(attrs>>40)&255,hasBias=(attrs>>48)&1;
    constexpr int ZeroRows=(2*TileRows+4*D+7)/8*8,View=ZeroRows*Width,RawCount=3*View,Capacity=(2*TileRows+2*D)*Width;
    constexpr int AccBase=(4*RawCount+511)/512*512,OutputBase=AccBase+4*Capacity,WeightBase=OutputBase+4*Capacity,BiasBase=WeightBase+512;
    static_assert(BiasBase+128<188416,"SDK scratch reserved");
    LocalTensor<half>raw0(TPosition::VECCALC,0,RawCount),raw1(TPosition::VECCALC,2*RawCount,RawCount);
    LocalTensor<float>acc(TPosition::VECCALC,AccBase,Capacity),bias(TPosition::VECCALC,BiasBase,32);
    LocalTensor<half>out0(TPosition::VECCALC,OutputBase,Capacity),out1(TPosition::VECCALC,OutputBase+2*Capacity,Capacity),weights(TPosition::VECCALC,WeightBase,240);
    GlobalTensor<half>xgm,wgm,ygm;GlobalTensor<float>bgm;
    xgm.SetGlobalBuffer((__gm__ half*)x);wgm.SetGlobalBuffer((__gm__ half*)w);ygm.SetGlobalBuffer((__gm__ half*)y);bgm.SetGlobalBuffer((__gm__ float*)b);
    const int batches=n/2,total=batches*c,block=GetBlockIdx(),q=total/cores,r=total%cores;
    const int begin=block*q+(block<r?block:r),end=begin+q+(block<r),firstChannel=begin/batches,channels=(end-1)/batches-firstChannel+1;
    const int wc=channels*9,plane=h*Width,join=plane+2*D*Width,count=2*plane+2*D*Width;const int64_t planes=int64_t(n)*c;
    const uint32_t outputStride=uint32_t(int64_t(c-1)*plane*2);
    DataCopyPad(weights,wgm[firstChannel*9],DataCopyExtParams{1,uint32_t(wc*2),0,0,0},DataCopyPadExtParams<half>{true,0,uint8_t((wc+15)/16*16-wc),half(0)});
    if(hasBias)DataCopyPad(bias,bgm[firstChannel],DataCopyExtParams{1,uint32_t(channels*4),0,0,0},DataCopyPadExtParams<float>{true,0,uint8_t((channels+7)/8*8-channels),0.0f});
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    DwDensePairInit<Width,TileRows,D>(raw0,plane);if(end-begin>1)DwDensePairInit<Width,TileRows,D>(raw1,plane);
    NsDepthwiseConv2D::Sync<HardEvent::V_MTE2>();
    int channel=firstChannel,batch=begin%batches,previous=-1,slot=0;int64_t nc=int64_t(2*batch)*c+channel;
    DwDensePairBatchedLoad<Width,TileRows,D>(raw0,xgm,nc,planes,h,c);
    for(int task=begin;task<end;++task){
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        int nextBatch=batch+1,nextChannel=channel;if(nextBatch==batches){nextBatch=0;++nextChannel;}
        const int64_t nextNc=int64_t(2*nextBatch)*c+nextChannel;
        if(task+1<end){
            if(task>begin){if(slot)WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);else WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);}
            DwDensePairBatchedLoad<Width,TileRows,D>(slot?raw0:raw1,xgm,nextNc,planes,h,c);
        }
        if(task==begin)WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);auto raw=slot?raw1:raw0;
        constexpr uint64_t bits=(uint64_t(1)<<D)-1,leftMask=bits*uint64_t(0x0001000100010001),rightMask=(bits<<(16-D))*uint64_t(0x0001000100010001);
        SetMaskNorm();SetVectorMask<half>(leftMask,leftMask);
        Duplicate<half,false>(raw,half(0),uint64_t(128),uint8_t(ZeroRows/8),uint16_t(Width/16),uint8_t(Width/2));PipeBarrier<PIPE_V>();
        SetVectorMask<half>(rightMask,rightMask);
        Duplicate<half,false>(raw[2*View+Width-16],half(0),uint64_t(128),uint8_t(ZeroRows/8),uint16_t(Width/16),uint8_t(Width/2));
        SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(count));
        Cast<float,half,false>(acc,raw,RoundMode::CAST_NONE,uint64_t(64),uint8_t(1),UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        DwHalfNativeMath<Width,View,D>(
            reinterpret_cast<__ubuf__ float*>(acc.GetPhyAddr()),
            reinterpret_cast<__ubuf__ half*>(raw.GetPhyAddr()),
            reinterpret_cast<const __ubuf__ half*>(weights.GetPhyAddr((channel-firstChannel)*9)));
        if(slot)SetFlag<HardEvent::V_MTE2>(EVENT_ID2);else SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        if(hasBias){Adds<float,false>(acc,acc,float(*(reinterpret_cast<__ubuf__ float*>(bias.GetPhyAddr(channel-firstChannel)))),count);PipeBarrier<PIPE_V>();}
        if(task-begin>=2){if(slot)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);}
        auto output=slot?out1:out0;
        Cast<half,float,false>(output,acc,RoundMode::CAST_RINT,uint64_t(64),uint8_t(1),UnaryRepeatParams{1,1,4,8});ResetMask();SetMaskNorm();
        NsDepthwiseConv2D::Sync<HardEvent::V_MTE3>();
        if(outputStride/32<=65535){
            DataCopy(ygm[nc*plane],output,DataCopyParams{2,uint16_t(plane/16),uint16_t(2*D*Width/16),uint16_t(outputStride/32)});
        }else{
            DataCopyPad(ygm[nc*plane],output,DataCopyExtParams{2,uint32_t(plane*2),uint32_t(2*D*Width/16),outputStride,0});
        }
        if(slot)SetFlag<HardEvent::MTE3_V>(EVENT_ID2);else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        slot^=1;batch=nextBatch;channel=nextChannel;nc=nextNc;
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
}
template<int Width,int TileRows,int D> __aicore__ inline void dw_halftile_native_entry(
    GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,uint64_t attrs){
    AscendC::InitSocState();DwHalfNativeStream<Width,TileRows,D>(x,w,b,y,attrs);
}
#pragma begin_pipe(V)
template<int Width,int TileRows,int D,int View,bool ReleaseInput=true> __aicore__ inline void DwHalfNativePipeMath(
    __ubuf__ float* __restrict__ acc,__ubuf__ half* __restrict__ raw,
    const __ubuf__ half* __restrict__ fw,const __ubuf__ float* __restrict__ bias,
    __ubuf__ half* __restrict__ output,int32_t hasBias,int32_t slot,bool reuseOutput){
    using namespace AscendC;
    constexpr int ZeroRows=(2*TileRows+4*D+7)/8*8,Count=(2*TileRows+2*D)*Width;
    constexpr uint64_t bits=(uint64_t(1)<<D)-1;
    constexpr uint64_t leftMask=bits*uint64_t(0x0001000100010001),rightMask=(bits<<(16-D))*uint64_t(0x0001000100010001);
    set_mask_norm();set_vector_mask(leftMask,leftMask);
    vector_dup(raw,half(0),uint8_t(ZeroRows/8),uint16_t(Width/16),1,uint8_t(Width/2),0);PipeBarrier<PIPE_V>();
    set_vector_mask(rightMask,rightMask);
    vector_dup(raw+2*View+Width-16,half(0),uint8_t(ZeroRows/8),uint16_t(Width/16),1,uint8_t(Width/2),0);PipeBarrier<PIPE_V>();
    set_mask_count();set_vector_mask(0,uint64_t(Count));
    vconv_f162f32(acc,raw,1,1,1,8,4);PipeBarrier<PIPE_V>();
    {float value=float(fw[0]);vmuls(acc,acc,value,1,1,1,8,8);}PipeBarrier<PIPE_V>();
    {half value=fw[1];vaxpy(acc,raw+View,value,1,1,1,8,4);}PipeBarrier<PIPE_V>();
    {half value=fw[2];vaxpy(acc,raw+2*View,value,1,1,1,8,4);}PipeBarrier<PIPE_V>();
    {half value=fw[3];vaxpy(acc,raw+D*Width,value,1,1,1,8,4);}PipeBarrier<PIPE_V>();
    {half value=fw[4];vaxpy(acc,raw+View+D*Width,value,1,1,1,8,4);}PipeBarrier<PIPE_V>();
    {half value=fw[5];vaxpy(acc,raw+2*View+D*Width,value,1,1,1,8,4);}PipeBarrier<PIPE_V>();
    {half value=fw[6];vaxpy(acc,raw+2*D*Width,value,1,1,1,8,4);}PipeBarrier<PIPE_V>();
    {half value=fw[7];vaxpy(acc,raw+View+2*D*Width,value,1,1,1,8,4);}PipeBarrier<PIPE_V>();
    {half value=fw[8];vaxpy(acc,raw+2*View+2*D*Width,value,1,1,1,8,4);}PipeBarrier<PIPE_V>();
    if constexpr (ReleaseInput) {
        if(slot)SetFlag<HardEvent::V_MTE2>(EVENT_ID2);else SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    }
    if(hasBias){float value=*bias;vadds(acc,acc,value,1,1,1,8,8);PipeBarrier<PIPE_V>();}
    if(reuseOutput)WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    vconv_f322f16r(output,acc,1,1,1,4,8);
}
#pragma end_pipe
#pragma begin_pipe(V)
template<int Width,int TileRows,int D,int View,bool ReleaseInput=true> __aicore__ inline void DwHalfCachedPipeMath(
    __ubuf__ float* __restrict__ acc,__ubuf__ half* __restrict__ raw,
    half c0,half c1,half c2,half c3,half c4,half c5,half c6,half c7,half c8,float channelBias,
    __ubuf__ half* __restrict__ output,int32_t hasBias,int32_t slot,bool reuseOutput){
    using namespace AscendC;
    constexpr int ZeroRows=(2*TileRows+4*D+7)/8*8,Count=(2*TileRows+2*D)*Width;
    constexpr uint64_t bits=(uint64_t(1)<<D)-1;
    constexpr uint64_t leftMask=bits*uint64_t(0x0001000100010001),rightMask=(bits<<(16-D))*uint64_t(0x0001000100010001);
    set_mask_norm();set_vector_mask(leftMask,leftMask);
    vector_dup(raw,half(0),uint8_t(ZeroRows/8),uint16_t(Width/16),1,uint8_t(Width/2),0);
    set_vector_mask(rightMask,rightMask);
    vector_dup(raw+2*View+Width-16,half(0),uint8_t(ZeroRows/8),uint16_t(Width/16),1,uint8_t(Width/2),0);PipeBarrier<PIPE_V>();
    set_mask_count();set_vector_mask(0,uint64_t(Count));
    vconv_f162f32(acc,raw,1,1,1,8,4);PipeBarrier<PIPE_V>();
    {float value=float(c0);vmuls(acc,acc,value,1,1,1,8,8);}PipeBarrier<PIPE_V>();
    {half value=c1;vaxpy(acc,raw+View,value,1,1,1,8,4);}PipeBarrier<PIPE_V>();
    {half value=c2;vaxpy(acc,raw+2*View,value,1,1,1,8,4);}PipeBarrier<PIPE_V>();
    {half value=c3;vaxpy(acc,raw+D*Width,value,1,1,1,8,4);}PipeBarrier<PIPE_V>();
    {half value=c4;vaxpy(acc,raw+View+D*Width,value,1,1,1,8,4);}PipeBarrier<PIPE_V>();
    {half value=c5;vaxpy(acc,raw+2*View+D*Width,value,1,1,1,8,4);}PipeBarrier<PIPE_V>();
    {half value=c6;vaxpy(acc,raw+2*D*Width,value,1,1,1,8,4);}PipeBarrier<PIPE_V>();
    {half value=c7;vaxpy(acc,raw+View+2*D*Width,value,1,1,1,8,4);}PipeBarrier<PIPE_V>();
    {half value=c8;vaxpy(acc,raw+2*View+2*D*Width,value,1,1,1,8,4);}PipeBarrier<PIPE_V>();
    if constexpr (ReleaseInput) {
        if(slot)SetFlag<HardEvent::V_MTE2>(EVENT_ID2);else SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    }
    if(hasBias){float value=channelBias;vadds(acc,acc,value,1,1,1,8,8);PipeBarrier<PIPE_V>();}
    if(reuseOutput)WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    vconv_f322f16r(output,acc,1,1,1,4,8);
}
#pragma end_pipe
template<int Width,int TileRows,int D> __aicore__ inline void DwHalfNativePipe(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,uint64_t attrs,int startChannel=0){
    using namespace AscendC;
    static_assert(Width==32 || Width==64,"aligned row domain");
    const int n=attrs&65535,c=(attrs>>16)&65535,h=TileRows,cores=(attrs>>40)&255,hasBias=(attrs>>48)&1;
    constexpr int ZeroRows=(2*TileRows+4*D+7)/8*8,View=ZeroRows*Width,RawCount=3*View,Capacity=(2*TileRows+2*D)*Width;
    constexpr bool SeparateBanks = Width == 64 && TileRows == 64 && D == 1;
    constexpr int RawBytes = (4 * RawCount + 511) / 512 * 512;
    constexpr int AccBase = SeparateBanks ? 131072 : RawBytes;
    constexpr int OutputBase = SeparateBanks ? RawBytes : AccBase + 4 * Capacity;
    constexpr int WeightBase = OutputBase + (SeparateBanks ? 2 : 4) * Capacity;
    constexpr int BiasBase = WeightBase + 512;
    static_assert(!SeparateBanks || (BiasBase + 128 <= AccBase && AccBase + 4 * Capacity <= 188416),
                  "The input and output remain below the accumulator bank");
    static_assert(BiasBase+128<188416,"SDK scratch reserved");
    LocalTensor<half>raw0(TPosition::VECCALC,0,RawCount),raw1(TPosition::VECCALC,2*RawCount,RawCount);
    LocalTensor<float>acc(TPosition::VECCALC,AccBase,Capacity),bias(TPosition::VECCALC,BiasBase,32);
    LocalTensor<half>out0(TPosition::VECCALC,OutputBase,Capacity),weights(TPosition::VECCALC,WeightBase,240);
    GlobalTensor<half>xgm,wgm,ygm;GlobalTensor<float>bgm;
    xgm.SetGlobalBuffer((__gm__ half*)x);wgm.SetGlobalBuffer((__gm__ half*)w);ygm.SetGlobalBuffer((__gm__ half*)y);bgm.SetGlobalBuffer((__gm__ float*)b);
    const int batches=n/2,total=batches*(c-startChannel),block=GetBlockIdx(),q=total/cores,r=total%cores;
    const int begin=startChannel*batches+block*q+(block<r?block:r),end=begin+q+(block<r);
    if(begin>=end)return;
    const int firstChannel=begin/batches,channels=(end-1)/batches-firstChannel+1;
    const int wc=channels*9,plane=h*Width,join=plane+2*D*Width,count=2*plane+2*D*Width;const int64_t planes=int64_t(n)*c;
    const uint32_t outputStride=uint32_t(int64_t(c-1)*plane*2);
    DataCopyPad(weights,wgm[firstChannel*9],DataCopyExtParams{1,uint32_t(wc*2),0,0,0},DataCopyPadExtParams<half>{true,0,uint8_t((wc+15)/16*16-wc),half(0)});
    if(hasBias)DataCopyPad(bias,bgm[firstChannel],DataCopyExtParams{1,uint32_t(channels*4),0,0,0},DataCopyPadExtParams<float>{true,0,uint8_t((channels+7)/8*8-channels),0.0f});
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    DwDensePairInit<Width,TileRows,D>(raw0,plane);if(end-begin>1)DwDensePairInit<Width,TileRows,D>(raw1,plane);
    NsDepthwiseConv2D::Sync<HardEvent::V_MTE2>();
    int channel=firstChannel,batch=begin%batches,previous=-1,slot=0;int64_t nc=int64_t(2*batch)*c+channel;
    DwDensePairBatchedLoad<Width,TileRows,D>(raw0,xgm,nc,planes,h,c);
    constexpr bool ReuseCoefficients = Width == 64 && TileRows == 64 && D == 1;
    int cachedChannel = -1;
    half c0 = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0, c7 = 0, c8 = 0;
    float channelBias = 0;
    for(int task=begin;task<end;++task){
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        int nextBatch=batch+1,nextChannel=channel;if(nextBatch==batches){nextBatch=0;++nextChannel;}
        const int64_t nextNc=int64_t(2*nextBatch)*c+nextChannel;
        if(task+1<end){
            if(task>begin){if(slot)WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);else WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);}
            DwDensePairBatchedLoad<Width,TileRows,D>(slot?raw0:raw1,xgm,nextNc,planes,h,c);
        }
        if(task==begin)WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        if constexpr (ReuseCoefficients) {
            if (channel != cachedChannel) {
                auto channelWeights = weights[(channel - firstChannel) * 9];
                c0 = NsDepthwiseConv2D::DwCoefficientRead(channelWeights, 0);
                c1 = NsDepthwiseConv2D::DwCoefficientRead(channelWeights, 1);
                c2 = NsDepthwiseConv2D::DwCoefficientRead(channelWeights, 2);
                c3 = NsDepthwiseConv2D::DwCoefficientRead(channelWeights, 3);
                c4 = NsDepthwiseConv2D::DwCoefficientRead(channelWeights, 4);
                c5 = NsDepthwiseConv2D::DwCoefficientRead(channelWeights, 5);
                c6 = NsDepthwiseConv2D::DwCoefficientRead(channelWeights, 6);
                c7 = NsDepthwiseConv2D::DwCoefficientRead(channelWeights, 7);
                c8 = NsDepthwiseConv2D::DwCoefficientRead(channelWeights, 8);
                if (hasBias) channelBias = NsDepthwiseConv2D::DwCoefficientRead(bias, channel - firstChannel);
                cachedChannel = channel;
            }
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);auto raw=slot?raw1:raw0;
        if constexpr (ReuseCoefficients) {
            DwHalfCachedPipeMath<Width,TileRows,D,View>(
                reinterpret_cast<__ubuf__ float*>(acc.GetPhyAddr()),
                reinterpret_cast<__ubuf__ half*>(raw.GetPhyAddr()),
                c0,c1,c2,c3,c4,c5,c6,c7,c8,channelBias,
                reinterpret_cast<__ubuf__ half*>(out0.GetPhyAddr()),hasBias,slot,task>begin);
        } else {
            DwHalfNativePipeMath<Width,TileRows,D,View>(
                reinterpret_cast<__ubuf__ float*>(acc.GetPhyAddr()),
                reinterpret_cast<__ubuf__ half*>(raw.GetPhyAddr()),
                reinterpret_cast<const __ubuf__ half*>(weights.GetPhyAddr((channel-firstChannel)*9)),
                reinterpret_cast<const __ubuf__ float*>(bias.GetPhyAddr(channel-firstChannel)),
                reinterpret_cast<__ubuf__ half*>(out0.GetPhyAddr()),hasBias,slot,task>begin);
        }
        auto output=out0;
        NsDepthwiseConv2D::Sync<HardEvent::V_MTE3>();
        if(outputStride/32<=65535){
            DataCopy(ygm[nc*plane],output,DataCopyParams{2,uint16_t(plane/16),uint16_t(2*D*Width/16),uint16_t(outputStride/32)});
        }else{
            DataCopyPad(ygm[nc*plane],output,DataCopyExtParams{2,uint32_t(plane*2),uint32_t(2*D*Width/16),outputStride,0});
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        slot^=1;batch=nextBatch;channel=nextChannel;nc=nextNc;
    }
    ResetMask();SetMaskNorm();
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
}
template<bool HasBias>
__aicore__ inline void DwHalfChannelOwner32Fast(
    GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, int batch, int channels)
{
    using namespace AscendC;
    constexpr int Width = 32;
    constexpr int Plane = 1024;
    constexpr uint16_t PlaneBlocks = 64;

    const int block = GetBlockIdx();
    const int cores = GetBlockNum();
    if (batch == 8 && cores == channels) {
        // v89b C08 (b=32): Pipelined c0(EV0)->center vaxpy overlapping l0(EV2)+r0(EV4) MTE2 +
        // 4-phase 0%-BG-conflict acc0/acc1/acc2/acc3 (eliminates 702c = 0.39us vec_bankgroup_cflt!)
        const uint16_t gmStrideBlocks = uint16_t((channels - 1) * PlaneBlocks);
        const uint32_t gmStrideBytes  = uint32_t((channels - 1) * Plane * 2);
        constexpr int ChunkStride = 9216; // %512==0
        auto* c0       = reinterpret_cast<__ubuf__ half*>(256ULL + 0 * ChunkStride);   // Slab 0, %512==256
        auto* l0       = reinterpret_cast<__ubuf__ half*>(256ULL + 1 * ChunkStride);   // Slab 0, %512==256
        auto* rRaw0    = reinterpret_cast<__ubuf__ half*>(256ULL + 2 * ChunkStride - 32ULL);
        auto* r0       = rRaw0 + 16;                                                   // Slab 0, %512==256
        auto* c1       = reinterpret_cast<__ubuf__ half*>(256ULL + 3 * ChunkStride);   // Slab 0, %512==256
        auto* l1       = reinterpret_cast<__ubuf__ half*>(256ULL + 4 * ChunkStride);   // Slab 0, %512==256
        auto* rRaw1    = reinterpret_cast<__ubuf__ half*>(256ULL + 5 * ChunkStride - 32ULL);
        auto* r1       = rRaw1 + 16;                                                   // Slab 0, %512==256
        auto* out0     = reinterpret_cast<__ubuf__ half*>(65792ULL);                   // Slab 1, %512==256
        auto* out1     = reinterpret_cast<__ubuf__ half*>(75008ULL);                   // Slab 1, %512==256
        auto* wUb      = reinterpret_cast<__ubuf__ half*>(84480ULL);                   // Slab 1
        auto* bUb      = reinterpret_cast<__ubuf__ float*>(84608ULL);                  // Slab 1
        auto* acc1     = reinterpret_cast<__ubuf__ float*>(85120ULL);                  // Slab 1, %512==128 (BGs 4..11, r=1,5,..)
        auto* acc3     = reinterpret_cast<__ubuf__ float*>(85376ULL);                  // Slab 1, %512==384 (BGs 12..3, r=3,7,..)
        auto* acc0     = reinterpret_cast<__ubuf__ float*>(131072ULL);                 // Slab 2, %512==0   (BGs 0..7,  r=0,4,..)
        auto* acc2     = reinterpret_cast<__ubuf__ float*>(131328ULL);                 // Slab 2, %512==256 (BGs 8..15, r=2,6,..)

        auto* xGm = reinterpret_cast<__gm__ half*>(x) + int64_t(block) * Plane;
        auto* yGm = reinterpret_cast<__gm__ half*>(y) + int64_t(block) * Plane;
        int wLead = 0, bLead = 0;
        uint8_t wBrcbReps = 2, bBlk = 1;

        DwLoadF16SliceToUb(wUb, w, block * 9, 9, channels * 9, wLead, wBrcbReps);
        if constexpr (HasBias) {
            DwLoadF32SliceToUb(bUb, b, block, 1, channels, bLead, bBlk);
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID3);

        set_mov_pad_val(uint64_t(0));
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(c0 + Width),
                        reinterpret_cast<__gm__ void*>(xGm),
                        0, uint16_t(4), PlaneBlocks, gmStrideBlocks, uint16_t(4));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        copy_gm_to_ubuf_align_b16(l0 + Width, xGm, 0, uint16_t(4), uint32_t(Plane * 2),
                                  uint8_t(1), uint8_t(15), gmStrideBytes, uint32_t(3));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        copy_gm_to_ubuf_align_b16(rRaw0 + Width, xGm, 0, uint16_t(4), uint32_t(Plane * 2),
                                  uint8_t(15), uint8_t(1), gmStrideBytes, uint32_t(3));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID4);

        auto* xGm1 = xGm + int64_t(4 * channels) * Plane;
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(c1 + Width),
                        reinterpret_cast<__gm__ void*>(xGm1),
                        0, uint16_t(4), PlaneBlocks, gmStrideBlocks, uint16_t(4));
        copy_gm_to_ubuf_align_b16(l1 + Width, xGm1, 0, uint16_t(4), uint32_t(Plane * 2),
                                  uint8_t(1), uint8_t(15), gmStrideBytes, uint32_t(3));
        copy_gm_to_ubuf_align_b16(rRaw1 + Width, xGm1, 0, uint16_t(4), uint32_t(Plane * 2),
                                  uint8_t(15), uint8_t(1), gmStrideBytes, uint32_t(3));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        // Zero c0 and c1 guard/gap rows free during c0 MTE2 flight (disjoint from MTE2 dst blocks!)
        set_mask_norm();
        set_vector_mask(0, uint64_t(0xFFFFFFFFULL));
        vector_dup(c0, half(0), 1, 1, 1, 8, 0);
        vector_dup(c0 + 135 * Width, half(0), 1, 1, 1, 8, 0);
        vector_dup(c1, half(0), 1, 1, 1, 8, 0);
        vector_dup(c1 + 135 * Width, half(0), 1, 1, 1, 8, 0);
        set_vector_mask(0, ~uint64_t(0));
        vector_dup(c0 + 33 * Width,  half(0), 1, 1, 1, 8, 0);
        vector_dup(c0 + 67 * Width,  half(0), 1, 1, 1, 8, 0);
        vector_dup(c0 + 101 * Width, half(0), 1, 1, 1, 8, 0);
        vector_dup(c1 + 33 * Width,  half(0), 1, 1, 1, 8, 0);
        vector_dup(c1 + 67 * Width,  half(0), 1, 1, 1, 8, 0);
        vector_dup(c1 + 101 * Width, half(0), 1, 1, 1, 8, 0);

        WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
        const auto* cw = wUb + wLead;
        half w0 = cw[0], w1 = cw[1], w2 = cw[2];
        half w3 = cw[3], w4 = cw[4], w5 = cw[5];
        half w6 = cw[6], w7 = cw[7], w8 = cw[8];
        float bv = 0.0f;
        if constexpr (HasBias) bv = float(bUb[bLead]);
        vector_dup(acc0, bv, uint8_t(34), 1, 1, 8, 0);
        vector_dup(acc1, bv, uint8_t(33), 1, 1, 8, 0);
        PipeBarrier<PIPE_V>();

        #define DW_C08_3ROW(baseP, wa, wb, wc) do { \
            set_vector_mask(0, ~uint64_t(0)); \
            vaxpy(acc0, (baseP) + 0 * Width + 0 * 64, (wa), uint8_t(17), 1, 1, 16, 16); \
            vaxpy(acc1, (baseP) + 0 * Width + 1 * 64, (wa), uint8_t(17), 1, 1, 16, 16); \
            vaxpy(acc2, (baseP) + 0 * Width + 2 * 64, (wa), uint8_t(17), 1, 1, 16, 16); \
            vaxpy(acc3, (baseP) + 0 * Width + 3 * 64, (wa), uint8_t(16), 1, 1, 16, 16); \
            PipeBarrier<PIPE_V>(); \
            vaxpy(acc0, (baseP) + 1 * Width + 0 * 64, (wb), uint8_t(17), 1, 1, 16, 16); \
            vaxpy(acc1, (baseP) + 1 * Width + 1 * 64, (wb), uint8_t(17), 1, 1, 16, 16); \
            vaxpy(acc2, (baseP) + 1 * Width + 2 * 64, (wb), uint8_t(17), 1, 1, 16, 16); \
            vaxpy(acc3, (baseP) + 1 * Width + 3 * 64, (wb), uint8_t(16), 1, 1, 16, 16); \
            PipeBarrier<PIPE_V>(); \
            vaxpy(acc0, (baseP) + 2 * Width + 0 * 64, (wc), uint8_t(17), 1, 1, 16, 16); \
            vaxpy(acc1, (baseP) + 2 * Width + 1 * 64, (wc), uint8_t(17), 1, 1, 16, 16); \
            vaxpy(acc2, (baseP) + 2 * Width + 2 * 64, (wc), uint8_t(17), 1, 1, 16, 16); \
            vaxpy(acc3, (baseP) + 2 * Width + 3 * 64, (wc), uint8_t(16), 1, 1, 16, 16); \
        } while (0)

        #pragma nounroll
        for (int chunk = 0; chunk < 2; ++chunk) {
            auto* cP = chunk ? c1 : c0;
            auto* lP = chunk ? l1 : l0;
            auto* rP = chunk ? r1 : r0;
            auto* outP = chunk ? out1 : out0;

            if (chunk == 0) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            } else {
                PipeBarrier<PIPE_V>();
                set_vector_mask(0, ~uint64_t(0));
                vector_dup(acc0, bv, uint8_t(34), 1, 1, 8, 0);
                vector_dup(acc1, bv, uint8_t(33), 1, 1, 8, 0);
                PipeBarrier<PIPE_V>();
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }

            // Stage 1: Center (starts immediately when 8KB c0 arrives, overlapping l0+r0 MTE2!)
            DW_C08_3ROW(cP, w1, w4, w7);

            // Stage 2: Left (l0 arrives during Stage 1!)
            if (chunk == 0) WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            set_vector_mask(0, uint64_t(0xFFFFFFFFULL));
            vector_dup(lP, half(0), 1, 1, 1, 8, 0);
            vector_dup(lP + 135 * Width, half(0), 1, 1, 1, 8, 0);
            set_vector_mask(0, ~uint64_t(0));
            vector_dup(lP + 33 * Width,  half(0), 1, 1, 1, 8, 0);
            vector_dup(lP + 67 * Width,  half(0), 1, 1, 1, 8, 0);
            vector_dup(lP + 101 * Width, half(0), 1, 1, 1, 8, 0);
            set_vector_mask(uint64_t(0x0001000100010001ULL), uint64_t(0x0001000100010001ULL));
            vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(lP + Width), uint16_t(0), uint8_t(17), 2, 1, 16, 0);
            PipeBarrier<PIPE_V>();
            DW_C08_3ROW(lP, w0, w3, w6);

            // Stage 3: Right (r0 arrives during Stage 1/2!)
            if (chunk == 0) WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
            set_vector_mask(0, uint64_t(0xFFFFFFFFULL));
            vector_dup(rP, half(0), 1, 1, 1, 8, 0);
            vector_dup(rP + 135 * Width, half(0), 1, 1, 1, 8, 0);
            set_vector_mask(0, ~uint64_t(0));
            vector_dup(rP + 33 * Width,  half(0), 1, 1, 1, 8, 0);
            vector_dup(rP + 67 * Width,  half(0), 1, 1, 1, 8, 0);
            vector_dup(rP + 101 * Width, half(0), 1, 1, 1, 8, 0);
            set_vector_mask(uint64_t(0x8000800080008000ULL), uint64_t(0x8000800080008000ULL));
            vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(rP + Width + 16), uint16_t(0), uint8_t(17), 2, 1, 16, 0);
            PipeBarrier<PIPE_V>();
            DW_C08_3ROW(rP, w2, w5, w8);
            PipeBarrier<PIPE_V>();
            vconv_f322f16r(outP + 0 * 64, acc0, uint8_t(17), 1, 1, 16, 16);
            vconv_f322f16r(outP + 1 * 64, acc1, uint8_t(17), 1, 1, 16, 16);
            vconv_f322f16r(outP + 2 * 64, acc2, uint8_t(17), 1, 1, 16, 16);
            vconv_f322f16r(outP + 3 * 64, acc3, uint8_t(16), 1, 1, 16, 16);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(yGm + int64_t(chunk * 4 * channels) * Plane),
                            reinterpret_cast<__ubuf__ void*>(outP),
                            0, uint16_t(4), PlaneBlocks, uint16_t(4), gmStrideBlocks);
        }
        #undef DW_C08_3ROW
        set_mask_norm();
        set_vector_mask(uint64_t(-1), uint64_t(-1));
        return;
    }
    const int totalPlanes = batch * channels;
    const int q = totalPlanes / cores;
    const int r = totalPlanes % cores;
    const int begin = block * q + (block < r ? block : r);
    const int end = begin + q + (block < r ? 1 : 0);
    if (begin >= end) return;
    const uint16_t gmStrideBlocks = uint16_t((channels - 1) * PlaneBlocks);

    // 1x MTE2 + 4+4 2-iter pipeline + 0%-conflict %512==256 left/right + 1-Acc 9x vaxpy + Cycle-0 wUb (ZERO bUb MTE2!)
    const int firstCh = begin / batch;
    const int lastCh = (end - 1) / batch;
    const int chCnt = lastCh - firstCh + 1;
    auto* center0  = reinterpret_cast<__ubuf__ half*>(256ULL);      // %512==256
    auto* center1  = reinterpret_cast<__ubuf__ half*>(11008ULL);    // %512==256
    auto* out0     = reinterpret_cast<__ubuf__ half*>(21760ULL);    // %512==256
    auto* out1     = reinterpret_cast<__ubuf__ half*>(31488ULL);    // %512==256
    auto* maskLPtr = reinterpret_cast<__ubuf__ uint32_t*>(40960ULL);
    auto* maskRPtr = reinterpret_cast<__ubuf__ uint32_t*>(41984ULL);
    auto* wUb      = reinterpret_cast<__ubuf__ half*>(43008ULL);
    auto* leftPtr  = reinterpret_cast<__ubuf__ half*>(65792ULL);    // %512==256 (0% conflict vs acc %512==0!)
    auto* rightPtr = reinterpret_cast<__ubuf__ half*>(76032ULL);    // %512==256
    auto* acc      = reinterpret_cast<__ubuf__ float*>(131072ULL);  // %512==0

    auto* xGm = reinterpret_cast<__gm__ half*>(x);
    auto* yGm = reinterpret_cast<__gm__ half*>(y);
    const auto* bGm = reinterpret_cast<const __gm__ float*>(b);

    int idx = begin;
    int ch = firstCh;
    int bb = idx - ch * batch;
    int curCnt = end - idx;
    if (batch - bb < curCnt) curCnt = batch - bb;
    if (curCnt > 4) curCnt = 4;

    int wLead = 0;
    uint8_t wBrcbReps = 0;
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(center0 + Width),
                    reinterpret_cast<__gm__ void*>(xGm + (int64_t(bb) * channels + ch) * Plane),
                    0, uint16_t(curCnt), PlaneBlocks, gmStrideBlocks, uint16_t(4));
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    DwLoadF16SliceToUb(wUb, w, firstCh * 9, chCnt * 9, channels * 9, wLead, wBrcbReps);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID3);

    set_mask_norm();
    set_vector_mask(0, uint64_t(0xFFFFFFFFULL));
    vector_dup(center0,  half(0), 1, 1, 1, 8, 0);
    vector_dup(center1,  half(0), 1, 1, 1, 8, 0);
    vector_dup(leftPtr,  half(0), 1, 1, 1, 8, 0);
    vector_dup(rightPtr, half(0), 1, 1, 1, 8, 0);
    set_vector_mask(0, ~uint64_t(0));
    vector_dup(center0 + 33 * Width,  half(0), 1, 1, 1, 8, 0);
    vector_dup(center0 + 67 * Width,  half(0), 1, 1, 1, 8, 0);
    vector_dup(center0 + 101 * Width, half(0), 1, 1, 1, 8, 0);
    vector_dup(center0 + 135 * Width, half(0), 1, 1, 1, 8, 0);
    vector_dup(center1 + 33 * Width,  half(0), 1, 1, 1, 8, 0);
    vector_dup(center1 + 67 * Width,  half(0), 1, 1, 1, 8, 0);
    vector_dup(center1 + 101 * Width, half(0), 1, 1, 1, 8, 0);
    vector_dup(center1 + 135 * Width, half(0), 1, 1, 1, 8, 0);
    vector_dup(maskLPtr, ~uint32_t(0), uint8_t(3), 1, 1, 8, 0);
    vector_dup(maskRPtr, ~uint32_t(0), uint8_t(3), 1, 1, 8, 0);
    PipeBarrier<PIPE_V>();
    set_vector_mask(0, uint64_t(1ULL));
    vector_dup(maskLPtr, uint32_t(0xFFFF8000u), 1, 1, 1, 8, 0);
    vector_dup(maskRPtr, uint32_t(0xFFFFFFFEu), 1, 1, 1, 8, 0);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);

    int slot = 0;
    int iter = 0;
    while (idx < end) {
        const int nextIdx = idx + curCnt;
        int nextCh = ch;
        int nextBb = bb + curCnt;
        if (nextBb >= batch) { nextBb = 0; ++nextCh; }
        int nextCnt = 0;
        if (nextIdx < end) {
            nextCnt = end - nextIdx;
            if (batch - nextBb < nextCnt) nextCnt = batch - nextBb;
            if (nextCnt > 4) nextCnt = 4;
            if (slot) WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            else WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
            auto* nextCenter = slot ? center0 : center1;
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(nextCenter + Width),
                            reinterpret_cast<__gm__ void*>(xGm + (int64_t(nextBb) * channels + nextCh) * Plane),
                            0, uint16_t(nextCnt), PlaneBlocks, gmStrideBlocks, uint16_t(4));
            if (slot) SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            else SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }

        const int activeRows = curCnt * 34 - 2;
        const uint8_t vecRep = uint8_t(activeRows >> 1);
        const uint8_t edgeRep = uint8_t((curCnt * 34 + 9) >> 3);

        float bv = 0.0f;
        if constexpr (HasBias) bv = bGm[ch];
        if (iter > 0) PipeBarrier<PIPE_V>();
        set_mask_norm();
        set_vector_mask(0, ~uint64_t(0));
        vector_dup(acc, bv, vecRep, 1, 1, 8, 0);
        vector_dup(leftPtr + (activeRows + 1) * Width,  half(0), 1, 1, 1, 8, 0);
        vector_dup(rightPtr + (activeRows + 1) * Width, half(0), 1, 1, 1, 8, 0);
        PipeBarrier<PIPE_V>();

        if (slot) WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        else WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        auto* centerPtr = slot ? center1 : center0;

        set_mask_count();
        set_vector_mask(0, uint64_t(activeRows * Width + 15));
        vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(leftPtr + Width),
                  reinterpret_cast<__ubuf__ uint16_t*>(centerPtr + Width - 16),
                  reinterpret_cast<__ubuf__ uint16_t*>(maskLPtr),
                  uint8_t(1), uint8_t(1), uint8_t(0), uint16_t(8), uint16_t(0));
        set_vector_mask(0, uint64_t(activeRows * Width + 1));
        vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(rightPtr + Width),
                  reinterpret_cast<__ubuf__ uint16_t*>(centerPtr + Width),
                  reinterpret_cast<__ubuf__ uint16_t*>(maskRPtr),
                  uint8_t(1), uint8_t(1), uint8_t(0), uint16_t(8), uint16_t(0));
        PipeBarrier<PIPE_V>();

        set_mask_norm();
        set_vector_mask(uint64_t(0x0001000100010001ULL), uint64_t(0x0001000100010001ULL));
        vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(leftPtr), uint16_t(0), edgeRep, 2, 1, 16, 0);
        set_vector_mask(uint64_t(0x8000800080008000ULL), uint64_t(0x8000800080008000ULL));
        vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(rightPtr + 16), uint16_t(0), edgeRep, 2, 1, 16, 0);
        PipeBarrier<PIPE_V>();

        if (iter == 0) WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
        const auto* cw = wUb + wLead + (ch - firstCh) * 9;
        set_vector_mask(0, ~uint64_t(0));
        vaxpy(acc, centerPtr + 0 * Width, half(cw[1]), vecRep, 1, 1, 8, 4); PipeBarrier<PIPE_V>();
        vaxpy(acc, centerPtr + 1 * Width, half(cw[4]), vecRep, 1, 1, 8, 4); PipeBarrier<PIPE_V>();
        vaxpy(acc, centerPtr + 2 * Width, half(cw[7]), vecRep, 1, 1, 8, 4); PipeBarrier<PIPE_V>();
        if (slot) SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        else SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        vaxpy(acc, leftPtr   + 0 * Width, half(cw[0]), vecRep, 1, 1, 8, 4); PipeBarrier<PIPE_V>();
        vaxpy(acc, leftPtr   + 1 * Width, half(cw[3]), vecRep, 1, 1, 8, 4); PipeBarrier<PIPE_V>();
        vaxpy(acc, leftPtr   + 2 * Width, half(cw[6]), vecRep, 1, 1, 8, 4); PipeBarrier<PIPE_V>();
        vaxpy(acc, rightPtr  + 0 * Width, half(cw[2]), vecRep, 1, 1, 8, 4); PipeBarrier<PIPE_V>();
        vaxpy(acc, rightPtr  + 1 * Width, half(cw[5]), vecRep, 1, 1, 8, 4); PipeBarrier<PIPE_V>();
        vaxpy(acc, rightPtr  + 2 * Width, half(cw[8]), vecRep, 1, 1, 8, 4); PipeBarrier<PIPE_V>();

        if (iter >= 2) {
            if (slot) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
            else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }
        auto* outPtr = slot ? out1 : out0;
        vconv_f322f16r(outPtr, acc, vecRep, 1, 1, 4, 8);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(yGm + (int64_t(bb) * channels + ch) * Plane),
                        reinterpret_cast<__ubuf__ void*>(outPtr),
                        0, uint16_t(curCnt), PlaneBlocks, uint16_t(4), gmStrideBlocks);
        if (slot) SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

        idx = nextIdx;
        ch = nextCh;
        bb = nextBb;
        curCnt = nextCnt;
        slot ^= 1;
        ++iter;
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    if (iter > 1) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    set_mask_norm();
    set_vector_mask(uint64_t(-1), uint64_t(-1));
}
template<int Width,int TileRows,int D,bool ChannelOwner=false> __aicore__ inline void DwHalfChannelOwnerPipe(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,uint64_t attrs){
    using namespace AscendC;
    static_assert(Width==32 || Width==64,"aligned row domain");
    const int n=attrs&65535,c=(attrs>>16)&65535,h=TileRows,cores=(attrs>>40)&255,hasBias=(attrs>>48)&1;
    constexpr int ZeroRows=(2*TileRows+4*D+7)/8*8,View=ZeroRows*Width,RawCount=3*View,Capacity=(2*TileRows+2*D)*Width;
    constexpr int AccBase=(4*RawCount+511)/512*512,OutputBase=AccBase+4*Capacity,WeightBase=OutputBase+4*Capacity,BiasBase=WeightBase+512;
    static_assert(BiasBase+128<188416,"SDK scratch reserved");
    LocalTensor<half>raw0(TPosition::VECCALC,0,RawCount),raw1(TPosition::VECCALC,2*RawCount,RawCount);
    LocalTensor<float>acc(TPosition::VECCALC,AccBase,Capacity),bias(TPosition::VECCALC,BiasBase,32);
    LocalTensor<half>out0(TPosition::VECCALC,OutputBase,Capacity),out1(TPosition::VECCALC,OutputBase+2*Capacity,Capacity),weights(TPosition::VECCALC,WeightBase,240);
    GlobalTensor<half>xgm,wgm,ygm;GlobalTensor<float>bgm;
    xgm.SetGlobalBuffer((__gm__ half*)x);wgm.SetGlobalBuffer((__gm__ half*)w);ygm.SetGlobalBuffer((__gm__ half*)y);bgm.SetGlobalBuffer((__gm__ float*)b);
    const int batches=n/2,block=GetBlockIdx();
    int begin=0,end=batches,firstChannel=block,channels=1;
    if constexpr (!ChannelOwner) {
        const int total=batches*c,q=total/cores,r=total%cores;
        begin=block*q+(block<r?block:r);
        end=begin+q+(block<r);
        firstChannel=begin/batches;
        channels=(end-1)/batches-firstChannel+1;
    }
    const int wc=channels*9,plane=h*Width,join=plane+2*D*Width,count=2*plane+2*D*Width;const int64_t planes=int64_t(n)*c;
    const uint32_t outputStride=uint32_t(int64_t(c-1)*plane*2);
    DataCopyPad(weights,wgm[firstChannel*9],DataCopyExtParams{1,uint32_t(wc*2),0,0,0},DataCopyPadExtParams<half>{true,0,uint8_t((wc+15)/16*16-wc),half(0)});
    if(hasBias)DataCopyPad(bias,bgm[firstChannel],DataCopyExtParams{1,uint32_t(channels*4),0,0,0},DataCopyPadExtParams<float>{true,0,uint8_t((channels+7)/8*8-channels),0.0f});
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    DwDensePairInit<Width,TileRows,D>(raw0,plane);if(end-begin>1)DwDensePairInit<Width,TileRows,D>(raw1,plane);
    NsDepthwiseConv2D::Sync<HardEvent::V_MTE2>();
    int channel=firstChannel,batch=ChannelOwner?0:begin%batches,slot=0;int64_t nc=int64_t(2*batch)*c+channel;
    DwDensePairBatchedLoad<Width,TileRows,D>(raw0,xgm,nc,planes,h,c);
    for(int task=begin;task<end;++task){
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        int nextBatch=batch+1,nextChannel=channel;
        if constexpr (!ChannelOwner) {
            if(nextBatch==batches){nextBatch=0;++nextChannel;}
        }
        const int64_t nextNc=int64_t(2*nextBatch)*c+nextChannel;
        if(task+1<end){
            if(task>begin){if(slot)WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);else WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);}
            DwDensePairBatchedLoad<Width,TileRows,D>(slot?raw0:raw1,xgm,nextNc,planes,h,c);
        }
        if(task==begin)WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);auto raw=slot?raw1:raw0;
        DwHalfNativePipeMath<Width,TileRows,D,View>(
            reinterpret_cast<__ubuf__ float*>(acc.GetPhyAddr()),
            reinterpret_cast<__ubuf__ half*>(raw.GetPhyAddr()),
            reinterpret_cast<const __ubuf__ half*>(weights.GetPhyAddr((channel-firstChannel)*9)),
            reinterpret_cast<const __ubuf__ float*>(bias.GetPhyAddr(channel-firstChannel)),
            reinterpret_cast<__ubuf__ half*>(out0.GetPhyAddr()),hasBias,slot,task>begin);
        auto output=out0;
        NsDepthwiseConv2D::Sync<HardEvent::V_MTE3>();
        if(ChannelOwner || outputStride/32<=65535){
            DataCopy(ygm[nc*plane],output,DataCopyParams{2,uint16_t(plane/16),uint16_t(2*D*Width/16),uint16_t(outputStride/32)});
        }else{
            DataCopyPad(ygm[nc*plane],output,DataCopyExtParams{2,uint32_t(plane*2),uint32_t(2*D*Width/16),outputStride,0});
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        slot^=1;batch=nextBatch;channel=nextChannel;nc=nextNc;
    }
    ResetMask();SetMaskNorm();
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
}
template<int Width,int TileRows,int D> __aicore__ inline void dw_halftile_nativepipe_entry(
    GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,uint64_t attrs){
    AscendC::InitSocState();DwHalfNativePipe<Width,TileRows,D>(x,w,b,y,attrs);
}
template<int Width,int TileRows,int D> __aicore__ inline void DwDenseBalancedLoad(
    AscendC::LocalTensor<half> raw,AscendC::GlobalTensor<half> xgm,int64_t nc,int64_t total,int h,int c,bool paired){
    using namespace AscendC;
    constexpr int View=((2*TileRows+4*D+7)/8*8)*Width;
    const int plane=h*Width,join=plane+2*D*Width;
    #pragma unroll
    for(int image=0;image<2;++image){
        if(image==1 && !paired)continue;
        const int base=image*join;const int64_t origin=(nc+image*c)*plane;
        DataCopy(raw[View+base+D*Width],xgm[origin],plane);
        DataCopyPad(raw[base+D*Width],xgm[origin],DataCopyExtParams{1,uint32_t(plane*2),0,0,0},DataCopyPadExtParams<half>{true,D,uint8_t(16-D),half(0)});
        DataCopyPad(raw[2*View+base+D*Width-16],xgm[origin],DataCopyExtParams{1,uint32_t(plane*2),0,0,0},DataCopyPadExtParams<half>{true,uint8_t(16-D),D,half(0)});
    }
}
template<int Width,int TileRows,int D> __aicore__ inline void DwHalfDenseBalanced(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,uint64_t attrs){
    using namespace AscendC;
    static_assert(Width==32 || Width==64,"aligned row domain");
    const int n=attrs&65535,c=(attrs>>16)&65535,h=(attrs>>32)&255,cores=(attrs>>40)&255,hasBias=(attrs>>48)&1;
    constexpr int ZeroRows=(2*TileRows+4*D+7)/8*8,View=ZeroRows*Width,RawCount=3*View,Capacity=(2*TileRows+2*D)*Width;
    constexpr int AccBase=(4*RawCount+511)/512*512,OutputBase=AccBase+4*Capacity,WeightBase=OutputBase+4*Capacity,BiasBase=WeightBase+512;
    static_assert(BiasBase+128<188416,"SDK scratch reserved");
    LocalTensor<half>raw0(TPosition::VECCALC,0,RawCount),raw1(TPosition::VECCALC,2*RawCount,RawCount);
    LocalTensor<float>acc(TPosition::VECCALC,AccBase,Capacity),bias(TPosition::VECCALC,BiasBase,32);
    LocalTensor<half>out0(TPosition::VECCALC,OutputBase,Capacity),out1(TPosition::VECCALC,OutputBase+2*Capacity,Capacity),weights(TPosition::VECCALC,WeightBase,240);
    GlobalTensor<half>xgm,wgm,ygm;GlobalTensor<float>bgm;
    xgm.SetGlobalBuffer((__gm__ half*)x);wgm.SetGlobalBuffer((__gm__ half*)w);ygm.SetGlobalBuffer((__gm__ half*)y);bgm.SetGlobalBuffer((__gm__ float*)b);
    const int total=n*c,block=GetBlockIdx(),q=total/cores,r=total%cores;
    const int begin=block*q+(block<r?block:r),end=begin+q+(block<r),firstChannel=begin/n,channels=(end-1)/n-firstChannel+1;
    const int wc=channels*9,plane=h*Width,join=plane+2*D*Width,count=2*plane+2*D*Width;const int64_t planes=int64_t(n)*c;
    DataCopyPad(weights,wgm[firstChannel*9],DataCopyExtParams{1,uint32_t(wc*2),0,0,0},DataCopyPadExtParams<half>{true,0,uint8_t((wc+15)/16*16-wc),half(0)});
    if(hasBias)DataCopyPad(bias,bgm[firstChannel],DataCopyExtParams{1,uint32_t(channels*4),0,0,0},DataCopyPadExtParams<float>{true,0,uint8_t((channels+7)/8*8-channels),0.0f});
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    DwDensePairInit<Width,TileRows,D>(raw0,plane);if(end-begin>1)DwDensePairInit<Width,TileRows,D>(raw1,plane);
    NsDepthwiseConv2D::Sync<HardEvent::V_MTE2>();
    int channel=firstChannel,batch=begin%n,previous=-1,slot=0,iteration=0;int64_t nc=int64_t(batch)*c+channel;
    DwDenseBalancedLoad<Width,TileRows,D>(raw0,xgm,nc,planes,h,c,begin+1<end && batch+1<n);
    half a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,a8=0;float bv=0;
    for(int task=begin;task<end;++iteration){
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        const bool pairedNow=task+1<end && batch+1<n;
        const int nextTask=task+(pairedNow?2:1),currentCount=pairedNow?count:plane;
        int nextBatch=batch+(pairedNow?2:1),nextChannel=channel;if(nextBatch==n){nextBatch=0;++nextChannel;}
        const int64_t nextNc=int64_t(nextBatch)*c+nextChannel;
        if(nextTask<end){
            if(iteration>0){if(slot)WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);else WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);}
            DwDenseBalancedLoad<Width,TileRows,D>(slot?raw0:raw1,xgm,nextNc,planes,h,c,nextTask+1<end && nextBatch+1<n);
        }
        if(task==begin)WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        if(channel!=previous){
            auto fw=weights[(channel-firstChannel)*9];
            a0=NsDepthwiseConv2D::DwCoefficientRead(fw,0);a1=NsDepthwiseConv2D::DwCoefficientRead(fw,1);a2=NsDepthwiseConv2D::DwCoefficientRead(fw,2);
            a3=NsDepthwiseConv2D::DwCoefficientRead(fw,3);a4=NsDepthwiseConv2D::DwCoefficientRead(fw,4);a5=NsDepthwiseConv2D::DwCoefficientRead(fw,5);
            a6=NsDepthwiseConv2D::DwCoefficientRead(fw,6);a7=NsDepthwiseConv2D::DwCoefficientRead(fw,7);a8=NsDepthwiseConv2D::DwCoefficientRead(fw,8);
            bv=hasBias?NsDepthwiseConv2D::DwCoefficientRead(bias,channel-firstChannel):0.0f;
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);auto raw=slot?raw1:raw0;
        constexpr uint64_t bits=(uint64_t(1)<<D)-1,leftMask=bits*uint64_t(0x0001000100010001),rightMask=(bits<<(16-D))*uint64_t(0x0001000100010001);
        SetMaskNorm();SetVectorMask<half>(leftMask,leftMask);
        Duplicate<half,false>(raw,half(0),uint64_t(128),uint8_t(ZeroRows/8),uint16_t(Width/16),uint8_t(Width/2));PipeBarrier<PIPE_V>();
        SetVectorMask<half>(rightMask,rightMask);
        Duplicate<half,false>(raw[2*View+Width-16],half(0),uint64_t(128),uint8_t(ZeroRows/8),uint16_t(Width/16),uint8_t(Width/2));
        SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(currentCount));
        Cast<float,half,false>(acc,raw,RoundMode::CAST_NONE,uint64_t(64),uint8_t(1),UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        const bool prefetchCoefficients=nextTask<end && nextChannel!=channel;
        if(prefetchCoefficients){
            auto nextWeights=weights[(nextChannel-firstChannel)*9];
        Muls<float,false>(acc,acc,float(a0),uint64_t(64),uint8_t(1),UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
        a0=NsDepthwiseConv2D::DwCoefficientRead(nextWeights,0);
        Axpy<float,half,false>(acc,raw[View],a1,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        a1=NsDepthwiseConv2D::DwCoefficientRead(nextWeights,1);
        Axpy<float,half,false>(acc,raw[2*View],a2,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        a2=NsDepthwiseConv2D::DwCoefficientRead(nextWeights,2);
        Axpy<float,half,false>(acc,raw[D*Width],a3,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        a3=NsDepthwiseConv2D::DwCoefficientRead(nextWeights,3);
        Axpy<float,half,false>(acc,raw[View+D*Width],a4,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        a4=NsDepthwiseConv2D::DwCoefficientRead(nextWeights,4);
        Axpy<float,half,false>(acc,raw[2*View+D*Width],a5,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        a5=NsDepthwiseConv2D::DwCoefficientRead(nextWeights,5);
        Axpy<float,half,false>(acc,raw[2*D*Width],a6,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        a6=NsDepthwiseConv2D::DwCoefficientRead(nextWeights,6);
        Axpy<float,half,false>(acc,raw[View+2*D*Width],a7,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        a7=NsDepthwiseConv2D::DwCoefficientRead(nextWeights,7);
        Axpy<float,half,false>(acc,raw[2*View+2*D*Width],a8,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        a8=NsDepthwiseConv2D::DwCoefficientRead(nextWeights,8);
        }else{
        Muls<float,false>(acc,acc,float(a0),uint64_t(64),uint8_t(1),UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[View],a1,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[2*View],a2,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[D*Width],a3,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[View+D*Width],a4,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[2*View+D*Width],a5,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[2*D*Width],a6,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[View+2*D*Width],a7,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[2*View+2*D*Width],a8,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        }
        if(slot)SetFlag<HardEvent::V_MTE2>(EVENT_ID2);else SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        if(hasBias){Adds<float,false>(acc,acc,bv,currentCount);PipeBarrier<PIPE_V>();}
        if(prefetchCoefficients && hasBias)bv=NsDepthwiseConv2D::DwCoefficientRead(bias,nextChannel-firstChannel);
        if(iteration>=2){if(slot)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);}
        auto output=slot?out1:out0;
        Cast<half,float,false>(output,acc,RoundMode::CAST_RINT,uint64_t(64),uint8_t(1),UnaryRepeatParams{1,1,4,8});ResetMask();SetMaskNorm();
        NsDepthwiseConv2D::Sync<HardEvent::V_MTE3>();
        DataCopy(ygm[nc*plane],output,plane);if(pairedNow)DataCopy(ygm[(nc+c)*plane],output[join],plane);
        if(slot)SetFlag<HardEvent::MTE3_V>(EVENT_ID2);else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        slot^=1;previous=prefetchCoefficients?nextChannel:channel;batch=nextBatch;channel=nextChannel;nc=nextNc;task=nextTask;
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);if(iteration>1)WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);if(iteration>1)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
}
template<int Width,int TileRows,int D> __aicore__ inline void dw_halftile_dense_balanced_entry(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,uint64_t attrs){
    AscendC::InitSocState();DwHalfDenseBalanced<Width,TileRows,D>(x,w,b,y,attrs);
}
template<int Width,int TileRows,int D> __aicore__ inline void dw_halftile_dense_entry(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,uint64_t attrs){
    AscendC::InitSocState();DwHalfDensePair<Width,TileRows,D>(x,w,b,y,attrs);
}
static inline bool DwDensePairEligible(const DwHeader& h){
    return DwHalfPairEligible(h) && h.w*2%64==0 && h.h*h.w>=1024;
}

template<int Pitch,int MaxRows,int D> __aicore__ inline void DwPaddedWindowInit(AscendC::LocalTensor<half> raw,int count){
    using namespace AscendC;
    constexpr int View=((MaxRows+2*D+7)/8*8)*Pitch;
    SetMaskCount();SetVectorMask<half,MaskMode::COUNTER>(0,uint64_t(D*Pitch));
    #pragma unroll
    for(int view=0;view<3;++view){
        Duplicate<half,false>(raw[view*View],half(0),uint64_t(128),uint8_t(1),uint16_t(1),uint8_t(8));
        Duplicate<half,false>(raw[view*View+D*Pitch+count],half(0),uint64_t(128),uint8_t(1),uint16_t(1),uint8_t(8));
    }
    ResetMask();SetMaskNorm();
}
template<int Pitch,int MaxRows,int D> __aicore__ inline void DwPaddedWindowLoad(AscendC::LocalTensor<half> raw,AscendC::GlobalTensor<half> xgm,int64_t origin,int h,int width){
    using namespace AscendC;
    constexpr int View=((MaxRows+2*D+7)/8*8)*Pitch;
    DataCopyPad(raw[View+D*Pitch],xgm[origin],DataCopyExtParams{uint16_t(h),uint32_t(width*2),0,0,0},DataCopyPadExtParams<half>{true,0,uint8_t(Pitch-width),half(0)});
    DataCopyPad(raw[D*Pitch],xgm[origin],DataCopyExtParams{uint16_t(h),uint32_t((width-D)*2),uint32_t(D*2),0,0},DataCopyPadExtParams<half>{true,D,uint8_t(Pitch-width),half(0)});
    DataCopyPad(raw[2*View+D*Pitch],xgm[origin+D],DataCopyExtParams{uint16_t(h),uint32_t((width-D)*2),uint32_t(D*2),0,0},DataCopyPadExtParams<half>{true,0,uint8_t(Pitch-width+D),half(0)});
}
template<int Pitch,int MaxRows,int D> __aicore__ inline void dw_padded_window_entry(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,uint64_t attrs,uint64_t owners){
    using namespace AscendC;
    InitSocState();
    const int n=attrs&8191,c=(attrs>>13)&8191,h=(attrs>>26)&255,width=(attrs>>34)&127,hasBias=(attrs>>47)&1;
    constexpr int View=((MaxRows+2*D+7)/8*8)*Pitch,RawCount=3*View,Capacity=MaxRows*Pitch;
    constexpr int AccBase=(4*RawCount+511)/512*512,OutputBase=AccBase+4*Capacity,WeightBase=OutputBase+4*Capacity,BiasBase=WeightBase+512;
    static_assert(BiasBase+128<188416,"SDK scratch reserved");
    LocalTensor<half>raw0(TPosition::VECCALC,0,RawCount),raw1(TPosition::VECCALC,2*RawCount,RawCount);
    LocalTensor<float>acc(TPosition::VECCALC,AccBase,Capacity),bias(TPosition::VECCALC,BiasBase,32);
    LocalTensor<half>out0(TPosition::VECCALC,OutputBase,Capacity),out1(TPosition::VECCALC,OutputBase+2*Capacity,Capacity),weights(TPosition::VECCALC,WeightBase,240);
    GlobalTensor<half>xgm,wgm,ygm;GlobalTensor<float>bgm;
    xgm.SetGlobalBuffer((__gm__ half*)x);wgm.SetGlobalBuffer((__gm__ half*)w);ygm.SetGlobalBuffer((__gm__ half*)y);bgm.SetGlobalBuffer((__gm__ float*)b);
    const int q=uint32_t(owners),r=uint32_t(owners>>32),block=GetBlockIdx(),begin=block*q+(block<r?block:r),end=begin+q+(block<r);
    const int firstChannel=begin/n,channels=(end-1)/n-firstChannel+1,wc=channels*9,count=h*Pitch,plane=h*width;
    DataCopyPad(weights,wgm[firstChannel*9],DataCopyExtParams{1,uint32_t(wc*2),0,0,0},DataCopyPadExtParams<half>{true,0,uint8_t((wc+15)/16*16-wc),half(0)});
    if(hasBias)DataCopyPad(bias,bgm[firstChannel],DataCopyExtParams{1,uint32_t(channels*4),0,0,0},DataCopyPadExtParams<float>{true,0,uint8_t((channels+7)/8*8-channels),0.0f});
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    DwPaddedWindowInit<Pitch,MaxRows,D>(raw0,count);if(end-begin>1)DwPaddedWindowInit<Pitch,MaxRows,D>(raw1,count);
    NsDepthwiseConv2D::Sync<HardEvent::V_MTE2>();
    int channel=firstChannel,batch=begin%n,slot=0,previous=-1;int64_t nc=int64_t(batch)*c+channel;
    DwPaddedWindowLoad<Pitch,MaxRows,D>(raw0,xgm,nc*plane,h,width);
    half a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,a8=0;float bv=0;
    for(int task=begin;task<end;++task){
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        int nextBatch=batch+1,nextChannel=channel;if(nextBatch==n){nextBatch=0;++nextChannel;}
        const int64_t nextNc=int64_t(nextBatch)*c+nextChannel;
        if(task+1<end){
            if(task>begin){if(slot)WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);else WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);}
            DwPaddedWindowLoad<Pitch,MaxRows,D>(slot?raw0:raw1,xgm,nextNc*plane,h,width);
        }
        if(task==begin)WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        if(channel!=previous){
            auto fw=weights[(channel-firstChannel)*9];
            a0=NsDepthwiseConv2D::DwCoefficientRead(fw,0);a1=NsDepthwiseConv2D::DwCoefficientRead(fw,1);a2=NsDepthwiseConv2D::DwCoefficientRead(fw,2);
            a3=NsDepthwiseConv2D::DwCoefficientRead(fw,3);a4=NsDepthwiseConv2D::DwCoefficientRead(fw,4);a5=NsDepthwiseConv2D::DwCoefficientRead(fw,5);
            a6=NsDepthwiseConv2D::DwCoefficientRead(fw,6);a7=NsDepthwiseConv2D::DwCoefficientRead(fw,7);a8=NsDepthwiseConv2D::DwCoefficientRead(fw,8);
            bv=hasBias?NsDepthwiseConv2D::DwCoefficientRead(bias,channel-firstChannel):0.0f;
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);auto raw=slot?raw1:raw0;
        SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(count));
        Duplicate<float,false>(acc,0.0f,uint64_t(64),uint8_t(1),uint16_t(1),uint8_t(8));PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw,a0,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[View],a1,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[2*View],a2,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[D*Pitch],a3,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[View+D*Pitch],a4,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[2*View+D*Pitch],a5,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[2*D*Pitch],a6,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[View+2*D*Pitch],a7,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[2*View+2*D*Pitch],a8,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        if(slot)SetFlag<HardEvent::V_MTE2>(EVENT_ID2);else SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        if(hasBias){Adds<float,false>(acc,acc,bv,count);PipeBarrier<PIPE_V>();}
        if(task-begin>=2){if(slot)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);}
        auto output=slot?out1:out0;
        Cast<half,float,false>(output,acc,RoundMode::CAST_RINT,uint64_t(64),uint8_t(1),UnaryRepeatParams{1,1,4,8});ResetMask();SetMaskNorm();
        NsDepthwiseConv2D::Sync<HardEvent::V_MTE3>();
        DataCopyPad(ygm[nc*plane],output,DataCopyExtParams{uint16_t(h),uint32_t(width*2),0,0,0});
        if(slot)SetFlag<HardEvent::MTE3_V>(EVENT_ID2);else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        slot^=1;previous=channel;batch=nextBatch;channel=nextChannel;nc=nextNc;
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
}
static inline bool DwPaddedWindowEligible(const DwHeader& h){
    const int64_t tasks=(h.n*h.c+h.coreCount-1)/h.coreCount,channels=(tasks+h.n-2)/h.n+1;
    return h.w>32 && h.w<=64 && h.w%16>=h.dilation && h.h<=128 && channels*9<=240 && channels<=32;
}

template<int Pitch,int MaxRows,int D> __aicore__ inline void DwGatherPaddedInput(AscendC::LocalTensor<half> raw,AscendC::GlobalTensor<half> xgm,int64_t origin,int plane){
    using namespace AscendC;
    DataCopyPad(raw[16],xgm[origin],DataCopyExtParams{1,uint32_t(plane*2),0,0,0},DataCopyPadExtParams<half>{true,0,uint8_t((-plane)&15),half(0)});
}
template<int Pitch,int MaxRows,int D> __aicore__ inline void dw_gather_padded_entry(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,uint64_t attrs,uint64_t owners){
    using namespace AscendC;
    InitSocState();
    const int n=attrs&8191,c=(attrs>>13)&8191,h=(attrs>>26)&255,width=(attrs>>34)&127,hasBias=(attrs>>47)&1;
    constexpr int RawHalf=4352,Capacity=MaxRows*Pitch,MaskCapacity=(Capacity/32+7)/8*8;
    constexpr int MetadataBase=4*RawHalf,MetadataWords=3*Capacity+MaskCapacity;
    constexpr int PackedBase=(MetadataBase+4*MetadataWords+511)/512*512,View=((MaxRows+2*D+7)/8*8)*Pitch;
    constexpr int AccBase=(PackedBase+6*View+511)/512*512,OutputBase=AccBase+4*Capacity;
    constexpr int OutputCapacity=4320,WeightBase=(OutputBase+4*OutputCapacity+511)/512*512,BiasBase=WeightBase+512;
    static_assert(BiasBase+128<188416,"SDK scratch remains reserved");
    LocalTensor<half>raw0(TPosition::VECCALC,0,RawHalf),raw1(TPosition::VECCALC,2*RawHalf,RawHalf);
    LocalTensor<uint32_t>metadata(TPosition::VECCALC,MetadataBase,MetadataWords);
    LocalTensor<half>packed(TPosition::VECCALC,PackedBase,3*View),weights(TPosition::VECCALC,WeightBase,240);
    LocalTensor<float>acc(TPosition::VECCALC,AccBase,Capacity),bias(TPosition::VECCALC,BiasBase,32);
    LocalTensor<half>out0(TPosition::VECCALC,OutputBase,OutputCapacity),out1(TPosition::VECCALC,OutputBase+2*OutputCapacity,OutputCapacity);
    GlobalTensor<half>xgm,wgm,ygm;GlobalTensor<float>bgm;GlobalTensor<uint32_t>meta;
    xgm.SetGlobalBuffer((__gm__ half*)x);wgm.SetGlobalBuffer((__gm__ half*)w);ygm.SetGlobalBuffer((__gm__ half*)y);bgm.SetGlobalBuffer((__gm__ float*)b);
    meta.SetGlobalBuffer((__gm__ uint32_t*)(tiling+sizeof(DwHeader)));
    const int q=uint32_t(owners),r=uint32_t(owners>>32),block=GetBlockIdx(),begin=block*q+(block<r?block:r),end=begin+q+(block<r);
    const int firstChannel=begin/n,channels=(end-1)/n-firstChannel+1,wc=channels*9,count=h*Pitch,plane=h*width,maskWords=((count+31)/32+7)/8*8;
    DataCopyPad(weights,wgm[firstChannel*9],DataCopyExtParams{1,uint32_t(wc*2),0,0,0},DataCopyPadExtParams<half>{true,0,uint8_t((wc+15)/16*16-wc),half(0)});
    if(hasBias)DataCopyPad(bias,bgm[firstChannel],DataCopyExtParams{1,uint32_t(channels*4),0,0,0},DataCopyPadExtParams<float>{true,0,uint8_t((channels+7)/8*8-channels),0.0f});
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    DataCopy(metadata,meta,3*count+maskWords);
    SetMaskNorm();SetVectorMask<half>(0,uint64_t(0xffffffff));
    Duplicate<half,false>(raw0,half(0),uint64_t(128),uint8_t(1),uint16_t(RawHalf/16),uint8_t(1));
    NsDepthwiseConv2D::Sync<HardEvent::V_MTE2>();
    int channel=firstChannel,batch=begin%n,slot=0,previous=-1;int64_t nc=int64_t(batch)*c+channel;
    DwGatherPaddedInput<Pitch,MaxRows,D>(raw0,xgm,nc*plane,plane);
    SetMaskNorm();SetVectorMask<half>(0,uint64_t(0x0000ffffffffffff));
    Duplicate<half,false>(packed,half(0),uint64_t(128),uint8_t(D*Pitch/16),uint16_t(View/16),uint8_t(1));
    Duplicate<half,false>(packed[D*Pitch+count],half(0),uint64_t(128),uint8_t(D*Pitch/16),uint16_t(View/16),uint8_t(1));
    ResetMask();SetMaskNorm();
    half a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,a8=0;float bv=0;
    for(int task=begin;task<end;++task){
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        int nextBatch=batch+1,nextChannel=channel;if(nextBatch==n){nextBatch=0;++nextChannel;}
        const int64_t nextNc=int64_t(nextBatch)*c+nextChannel;
        if(task+1<end){
            if(task>begin){if(slot)WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);else WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);}
            DwGatherPaddedInput<Pitch,MaxRows,D>(slot?raw0:raw1,xgm,nextNc*plane,plane);
        }
        if(task==begin)WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        if(channel!=previous){
            auto fw=weights[(channel-firstChannel)*9];
            a0=NsDepthwiseConv2D::DwCoefficientRead(fw,0);a1=NsDepthwiseConv2D::DwCoefficientRead(fw,1);a2=NsDepthwiseConv2D::DwCoefficientRead(fw,2);
            a3=NsDepthwiseConv2D::DwCoefficientRead(fw,3);a4=NsDepthwiseConv2D::DwCoefficientRead(fw,4);a5=NsDepthwiseConv2D::DwCoefficientRead(fw,5);
            a6=NsDepthwiseConv2D::DwCoefficientRead(fw,6);a7=NsDepthwiseConv2D::DwCoefficientRead(fw,7);a8=NsDepthwiseConv2D::DwCoefficientRead(fw,8);
            bv=hasBias?NsDepthwiseConv2D::DwCoefficientRead(bias,channel-firstChannel):0.0f;
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);auto raw=slot?raw1:raw0;
        auto indices=(__ubuf__ uint32_t*)metadata.GetPhyAddr();const uint32_t sourceBase=uint32_t(uint64_t(raw.GetPhyAddr()));
        SetMaskNorm();SetVectorMask<half>(~uint64_t(0),~uint64_t(0));
        #pragma unroll
        for(int kw=0;kw<3;++kw){
            auto target=(__ubuf__ uint16_t*)packed[kw*View+D*Pitch].GetPhyAddr();
            vgather(target,indices+kw*count,sourceBase,uint16_t(8),uint8_t(count/128));
        }
        const int tail=count%128;
        if(tail){
            SetVectorMask<half>(NsDepthwiseConv2D::SmallHalfLowMask(tail-64),NsDepthwiseConv2D::SmallHalfLowMask(tail));
            #pragma unroll
            for(int kw=0;kw<3;++kw){
                auto target=(__ubuf__ uint16_t*)packed[kw*View+D*Pitch+count-tail].GetPhyAddr();
                vgather(target,indices+kw*count+count-tail,sourceBase,uint16_t(8),uint8_t(1));
            }
        }
        PipeBarrier<PIPE_V>();
        if(slot)SetFlag<HardEvent::V_MTE2>(EVENT_ID2);else SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(count));
        Duplicate<float,false>(acc,0.0f,uint64_t(64),uint8_t(1),uint16_t(1),uint8_t(8));PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,packed,a0,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,packed[View],a1,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,packed[2*View],a2,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,packed[D*Pitch],a3,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,packed[View+D*Pitch],a4,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,packed[2*View+D*Pitch],a5,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,packed[2*D*Pitch],a6,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,packed[View+2*D*Pitch],a7,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,packed[2*View+2*D*Pitch],a8,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        if(hasBias){Adds<float,false>(acc,acc,bv,count);PipeBarrier<PIPE_V>();}
        auto temp=packed[View+D*Pitch];
        Cast<half,float,false>(temp,acc,RoundMode::CAST_RINT,uint64_t(64),uint8_t(1),UnaryRepeatParams{1,1,4,8});PipeBarrier<PIPE_V>();
        if(task-begin>=2){if(slot)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);}
        auto output=slot?out1:out0;
        vreducev2((__ubuf__ uint16_t*)output.GetPhyAddr(),(__ubuf__ uint16_t*)temp.GetPhyAddr(),(__ubuf__ uint16_t*)metadata[3*count].GetPhyAddr(),uint8_t(1),uint8_t(1),uint8_t(0),uint16_t(8),uint16_t(0));
        ResetMask();SetMaskNorm();NsDepthwiseConv2D::Sync<HardEvent::V_MTE3>();
        DataCopyPad(ygm[nc*plane],output,DataCopyExtParams{1,uint32_t(plane*2),0,0,0});
        if(slot)SetFlag<HardEvent::MTE3_V>(EVENT_ID2);else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        slot^=1;previous=channel;batch=nextBatch;channel=nextChannel;nc=nextNc;
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
}
static inline bool DwGatherPaddedEligible(const DwHeader& h){
    const int64_t tasks=(h.n*h.c+h.coreCount-1)/h.coreCount,channels=(tasks+h.n-2)/h.n+1;
    return h.w>32 && h.w<=64 && h.h<=(h.w<=48?128:96) && channels*9<=240 && channels<=32;
}

template<int Width,int TileRows,int D> __aicore__ inline void DwHalfDenseSingleChannel(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,uint64_t attrs){
    using namespace AscendC;
    static_assert(Width==32 || Width==64,"aligned row domain");
    const int n=attrs&65535,c=(attrs>>16)&65535,h=(attrs>>32)&255,cores=(attrs>>40)&255,hasBias=(attrs>>48)&1;
    constexpr int ZeroRows=(2*TileRows+4*D+7)/8*8,View=ZeroRows*Width,RawCount=3*View,Capacity=(2*TileRows+2*D)*Width;
    constexpr int AccBase=(4*RawCount+511)/512*512,OutputBase=AccBase+4*Capacity,WeightBase=OutputBase+4*Capacity,BiasBase=WeightBase+512;
    static_assert(BiasBase+128<188416,"SDK scratch reserved");
    LocalTensor<half>raw0(TPosition::VECCALC,0,RawCount),raw1(TPosition::VECCALC,2*RawCount,RawCount);
    LocalTensor<float>acc(TPosition::VECCALC,AccBase,Capacity),bias(TPosition::VECCALC,BiasBase,32);
    LocalTensor<half>out0(TPosition::VECCALC,OutputBase,Capacity),out1(TPosition::VECCALC,OutputBase+2*Capacity,Capacity),weights(TPosition::VECCALC,WeightBase,240);
    GlobalTensor<half>xgm,wgm,ygm;GlobalTensor<float>bgm;
    xgm.SetGlobalBuffer((__gm__ half*)x);wgm.SetGlobalBuffer((__gm__ half*)w);ygm.SetGlobalBuffer((__gm__ half*)y);bgm.SetGlobalBuffer((__gm__ float*)b);
    const int batches=n/2,block=GetBlockIdx();
    const int begin=0,end=batches,firstChannel=block,channels=1;
    const int wc=channels*9,plane=h*Width,join=plane+2*D*Width,count=2*plane+2*D*Width;const int64_t planes=int64_t(n)*c;
    DataCopyPad(weights,wgm[firstChannel*9],DataCopyExtParams{1,uint32_t(wc*2),0,0,0},DataCopyPadExtParams<half>{true,0,uint8_t((wc+15)/16*16-wc),half(0)});
    if(hasBias)DataCopyPad(bias,bgm[firstChannel],DataCopyExtParams{1,uint32_t(channels*4),0,0,0},DataCopyPadExtParams<float>{true,0,uint8_t((channels+7)/8*8-channels),0.0f});
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    DwDensePairInit<Width,TileRows,D>(raw0,plane);if(end-begin>1)DwDensePairInit<Width,TileRows,D>(raw1,plane);
    NsDepthwiseConv2D::Sync<HardEvent::V_MTE2>();
    int channel=firstChannel,batch=0,slot=0;int64_t nc=channel;
    DwDensePairLoad<Width,TileRows,D>(raw0,xgm,nc,planes,h,c);
    half a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,a8=0;float bv=0;
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            auto fw=weights[(channel-firstChannel)*9];
            a0=NsDepthwiseConv2D::DwCoefficientRead(fw,0);a1=NsDepthwiseConv2D::DwCoefficientRead(fw,1);a2=NsDepthwiseConv2D::DwCoefficientRead(fw,2);
            a3=NsDepthwiseConv2D::DwCoefficientRead(fw,3);a4=NsDepthwiseConv2D::DwCoefficientRead(fw,4);a5=NsDepthwiseConv2D::DwCoefficientRead(fw,5);
            a6=NsDepthwiseConv2D::DwCoefficientRead(fw,6);a7=NsDepthwiseConv2D::DwCoefficientRead(fw,7);a8=NsDepthwiseConv2D::DwCoefficientRead(fw,8);
            bv=hasBias?NsDepthwiseConv2D::DwCoefficientRead(bias,channel-firstChannel):0.0f;
    for(int task=begin;task<end;++task){
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        const int nextBatch=batch+1,nextChannel=channel;
        const int64_t nextNc=int64_t(2*nextBatch)*c+nextChannel;
        if(task+1<end){
            if(task>begin){if(slot)WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);else WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);}
            DwDensePairLoad<Width,TileRows,D>(slot?raw0:raw1,xgm,nextNc,planes,h,c);
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);auto raw=slot?raw1:raw0;
        constexpr uint64_t bits=(uint64_t(1)<<D)-1,leftMask=bits*uint64_t(0x0001000100010001),rightMask=(bits<<(16-D))*uint64_t(0x0001000100010001);
        SetMaskNorm();SetVectorMask<half>(leftMask,leftMask);
        Duplicate<half,false>(raw,half(0),uint64_t(128),uint8_t(ZeroRows/8),uint16_t(Width/16),uint8_t(Width/2));PipeBarrier<PIPE_V>();
        SetVectorMask<half>(rightMask,rightMask);
        Duplicate<half,false>(raw[2*View+Width-16],half(0),uint64_t(128),uint8_t(ZeroRows/8),uint16_t(Width/16),uint8_t(Width/2));
        SetMaskCount();SetVectorMask<float,MaskMode::COUNTER>(0,uint64_t(count));
        Cast<float,half,false>(acc,raw,RoundMode::CAST_NONE,uint64_t(64),uint8_t(1),UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Muls<float,false>(acc,acc,float(a0),uint64_t(64),uint8_t(1),UnaryRepeatParams{1,1,8,8});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[View],a1,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[2*View],a2,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[D*Width],a3,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[View+D*Width],a4,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[2*View+D*Width],a5,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[2*D*Width],a6,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[View+2*D*Width],a7,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        Axpy<float,half,false>(acc,raw[2*View+2*D*Width],a8,uint64_t(64),1,UnaryRepeatParams{1,1,8,4});PipeBarrier<PIPE_V>();
        if(slot)SetFlag<HardEvent::V_MTE2>(EVENT_ID2);else SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        if(hasBias){Adds<float,false>(acc,acc,bv,count);PipeBarrier<PIPE_V>();}
        if(task-begin>=2){if(slot)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);}
        auto output=slot?out1:out0;
        Cast<half,float,false>(output,acc,RoundMode::CAST_RINT,uint64_t(64),uint8_t(1),UnaryRepeatParams{1,1,4,8});ResetMask();SetMaskNorm();
        NsDepthwiseConv2D::Sync<HardEvent::V_MTE3>();
        DataCopy(ygm[nc*plane],output,plane);DataCopy(ygm[(nc+c)*plane],output[join],plane);
        if(slot)SetFlag<HardEvent::MTE3_V>(EVENT_ID2);else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        slot^=1;batch=nextBatch;channel=nextChannel;nc=nextNc;
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);if(end-begin>1)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
}
template<int Width,int TileRows,int D> __aicore__ inline void dw_half_single_channel_entry(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,uint64_t attrs){
    AscendC::InitSocState();DwHalfDenseSingleChannel<Width,TileRows,D>(x,w,b,y,attrs);
}


#include "dw_cube_impl.h"
template<int H> __aicore__ inline void DwStencilPairInit(AscendC::LocalTensor<float> raw){
    using namespace AscendC;
    constexpr int Width=32,Plane=H*Width,View=((2*H+11)/8*8)*Width;
    SetMaskNorm();SetVectorMask<float>(0,uint64_t(0x00ffffff));
    Duplicate<float,false>(raw,0.0f,uint64_t(64),uint8_t(Width/8),uint16_t(View/8),uint8_t(1));
    Duplicate<float,false>(raw[Plane+Width],0.0f,uint64_t(64),uint8_t(2*Width/8),uint16_t(View/8),uint8_t(1));
    Duplicate<float,false>(raw[2*Plane+3*Width],0.0f,uint64_t(64),uint8_t(Width/8),uint16_t(View/8),uint8_t(1));
    ResetMask();SetMaskNorm();
}
static inline bool DwStencilPairEligible(const DwHeader& h){
    if(h.n<2 || h.n%2 || h.coreCount<1 || h.w!=32 || (h.h!=32 && h.h!=64))return false;
    const int64_t batches=h.n/2,pairs=batches*h.c;
    if(pairs<h.coreCount || pairs%h.coreCount)return false;
    const int64_t maxChannels=(pairs/h.coreCount+batches-2)/batches+1;
    return maxChannels*9<=240 && maxChannels<=32;
}
static inline bool DwStencilCopyEligible(const DwHeader& h){
    return DwStencilPairEligible(h) && int64_t(h.c-1)*h.h*h.w*4/32<=65535;
}
template<int H> __aicore__ inline void DwStencilEarlyCenterLoad(AscendC::LocalTensor<float> raw,
    AscendC::GlobalTensor<float> xgm,int64_t nc,int channels){
    using namespace AscendC;
    constexpr int Width=32,Plane=H*Width,View=((2*H+11)/8*8)*Width;
    const uint32_t sourceStride=uint32_t(int64_t(channels-1)*Plane*4);
    const int64_t origin=nc*Plane;
    DataCopy(raw[View+Width],xgm[origin],DataCopyParams{2,uint16_t(Plane/8),uint16_t(sourceStride/32),uint16_t(2*Width/8)});
}
template<int H, bool SignalLeftReady = false> __aicore__ inline void DwStencilEarlySideLoad(AscendC::LocalTensor<float> raw,
    AscendC::GlobalTensor<float> xgm,int64_t nc,int channels){
    using namespace AscendC;
    constexpr int Width=32,Plane=H*Width,View=((2*H+11)/8*8)*Width;
    const uint32_t sourceStride=uint32_t(int64_t(channels-1)*Plane*4);
    const int64_t origin=nc*Plane;
    DataCopyPad(raw[Width],xgm[origin],DataCopyExtParams{2,uint32_t(Plane*4),sourceStride,uint32_t((2*Width-8)/8),0},
        DataCopyPadExtParams<float>{true,1,7,0.0f});
    if constexpr (SignalLeftReady) {
        SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
        DwStencilEarlyCenterLoad<H>(raw, xgm, nc, channels);
    }
    DataCopyPad(raw[2*View+Width-8],xgm[origin],DataCopyExtParams{2,uint32_t(Plane*4),sourceStride,uint32_t((2*Width-8)/8),0},
        DataCopyPadExtParams<float>{true,7,1,0.0f});
}
template<int H, bool SignalLeftReady = false> __aicore__ inline void DwStencilEarlyLoad(AscendC::LocalTensor<float> raw,
    AscendC::GlobalTensor<float> xgm,int64_t nc,int channels){
    if constexpr (!SignalLeftReady) {
        DwStencilEarlyCenterLoad<H>(raw, xgm, nc, channels);
    }
    DwStencilEarlySideLoad<H, SignalLeftReady>(raw, xgm, nc, channels);
}
template<int H,bool SinglePair,bool SingleBatchPair> __aicore__ inline void DwStencilEarlyPacket(
    GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,uint64_t attrs){
    using namespace AscendC;
    static_assert(H==32 || H==64,"complete narrow tiles");
    constexpr int Width=32,Plane=H*Width,ZeroRows=(2*H+11)/8*8,View=ZeroRows*Width,RawCount=3*View;
    constexpr int Join=Plane+2*Width,Count=2*Plane+2*Width,AccBase=(8*RawCount+511)/512*512;
    constexpr int OutputBase=AccBase+4*Count,WeightBase=OutputBase+4*Count,BiasBase=WeightBase+960;
    static_assert(BiasBase+128<188416,"SDK scratch reserved");
    const int n=SingleBatchPair?2:int(attrs&65535),c=int((attrs>>16)&65535);
    const int control=int((attrs>>48)&255),cores=control>>1,hasBias=control&1;
    const int batches=SingleBatchPair?1:n/2,total=batches*c,block=GetBlockIdx();
    const int q=SinglePair?1:total/cores,r=SinglePair?0:total%cores;
    const int begin=SinglePair?block:block*q+(block<r?block:r),tasks=SinglePair?1:q+(block<r);
    const int firstChannel=SingleBatchPair?begin:begin/batches;
    const int channels=SinglePair?1:(begin+tasks-1)/batches-firstChannel+1;
    LocalTensor<float>raw0(TPosition::VECCALC,0,RawCount),raw1(TPosition::VECCALC,4*RawCount,RawCount);
    LocalTensor<float>acc(TPosition::VECCALC,AccBase,Count);
    LocalTensor<float>out0(TPosition::VECCALC,OutputBase,Count/2),out1(TPosition::VECCALC,OutputBase+2*Count,Count/2);
    LocalTensor<float>weights(TPosition::VECCALC,WeightBase,240),bias(TPosition::VECCALC,BiasBase,32);
    GlobalTensor<float>xgm,wgm,bgm,ygm;
    xgm.SetGlobalBuffer((__gm__ float*)x);wgm.SetGlobalBuffer((__gm__ float*)w);
    bgm.SetGlobalBuffer((__gm__ float*)b);ygm.SetGlobalBuffer((__gm__ float*)y);
    const int wc=channels*9;
    DataCopyPad(weights,wgm[firstChannel*9],DataCopyExtParams{1,uint32_t(wc*4),0,0,0},
        DataCopyPadExtParams<float>{true,0,uint8_t((wc+7)/8*8-wc),0.0f});
    if(hasBias)DataCopyPad(bias,bgm[firstChannel],DataCopyExtParams{1,uint32_t(channels*4),0,0,0},
        DataCopyPadExtParams<float>{true,0,uint8_t((channels+7)/8*8-channels),0.0f});
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    const int64_t initialNc=int64_t(SingleBatchPair?0:2*(begin%batches))*c+firstChannel;
    DwStencilEarlyCenterLoad<H>(raw0,xgm,initialNc,c);
    DwStencilPairInit<H>(raw0);if(tasks>1)DwStencilPairInit<H>(raw1);
    NsDepthwiseConv2D::Sync<HardEvent::V_MTE2>();
    int channel=firstChannel,batch=SingleBatchPair?0:begin%batches,previous=-1,slot=0;
    int64_t nc=int64_t(2*batch)*c+channel;
    DwStencilEarlySideLoad<H>(raw0,xgm,nc,c);
    float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,a8=0,bv=0;
    for(int local=0;local<tasks;++local){
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        int nextBatch=batch+1,nextChannel=channel;if(nextBatch==batches){nextBatch=0;++nextChannel;}
        const int64_t nextNc=int64_t(2*nextBatch)*c+nextChannel;
        if(local+1<tasks){
            if(local){if(slot)WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);else WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);}
            DwStencilEarlyLoad<H>(slot?raw0:raw1,xgm,nextNc,c);
        }
        if(local==0)WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        if(channel!=previous){
            auto fw=weights[(channel-firstChannel)*9];
            a0=NsDepthwiseConv2D::DwCoefficientRead(fw,0);a1=NsDepthwiseConv2D::DwCoefficientRead(fw,1);a2=NsDepthwiseConv2D::DwCoefficientRead(fw,2);
            a3=NsDepthwiseConv2D::DwCoefficientRead(fw,3);a4=NsDepthwiseConv2D::DwCoefficientRead(fw,4);a5=NsDepthwiseConv2D::DwCoefficientRead(fw,5);
            a6=NsDepthwiseConv2D::DwCoefficientRead(fw,6);a7=NsDepthwiseConv2D::DwCoefficientRead(fw,7);a8=NsDepthwiseConv2D::DwCoefficientRead(fw,8);
            bv=hasBias?NsDepthwiseConv2D::DwCoefficientRead(bias,channel-firstChannel):0.0f;
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);auto raw=slot?raw1:raw0;
        SetMaskNorm();SetVectorMask<float>(0,uint64_t(0x0101010101010101));
        Duplicate<float,false>(raw,0.0f,uint64_t(64),uint8_t(ZeroRows/8),uint16_t(Width/8),uint8_t(Width));PipeBarrier<PIPE_V>();
        SetMaskNorm();SetVectorMask<float>(0,uint64_t(0xffffffff));
        Muls<float,false>(acc,raw,a0,uint64_t(64),uint8_t(H+1),UnaryRepeatParams{1,1,4,8});PipeBarrier<PIPE_V>();
        Axpy<float,float,false>(acc,raw[View],a1,uint64_t(64),uint8_t(H+1),UnaryRepeatParams{1,1,4,8});PipeBarrier<PIPE_V>();
        Axpy<float,float,false>(acc,raw[2*View],a2,uint64_t(64),uint8_t(H+1),UnaryRepeatParams{1,1,4,8});PipeBarrier<PIPE_V>();
        Axpy<float,float,false>(acc,raw[Width],a3,uint64_t(64),uint8_t(H+1),UnaryRepeatParams{1,1,4,8});PipeBarrier<PIPE_V>();
        Axpy<float,float,false>(acc,raw[View+Width],a4,uint64_t(64),uint8_t(H+1),UnaryRepeatParams{1,1,4,8});PipeBarrier<PIPE_V>();
        Axpy<float,float,false>(acc,raw[2*View+Width],a5,uint64_t(64),uint8_t(H+1),UnaryRepeatParams{1,1,4,8});PipeBarrier<PIPE_V>();
        Axpy<float,float,false>(acc,raw[2*Width],a6,uint64_t(64),uint8_t(H+1),UnaryRepeatParams{1,1,4,8});PipeBarrier<PIPE_V>();
        Axpy<float,float,false>(acc,raw[View+2*Width],a7,uint64_t(64),uint8_t(H+1),UnaryRepeatParams{1,1,4,8});PipeBarrier<PIPE_V>();
        Axpy<float,float,false>(acc,raw[2*View+2*Width],a8,uint64_t(64),uint8_t(H+1),UnaryRepeatParams{1,1,4,8});PipeBarrier<PIPE_V>();
        if(slot)SetFlag<HardEvent::V_MTE2>(EVENT_ID2);else SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        if(hasBias){Adds<float,false>(acc,acc,bv,uint64_t(64),uint8_t(H+1),UnaryRepeatParams{1,1,4,4});PipeBarrier<PIPE_V>();}
        ResetMask();SetMaskNorm();
        if(local>=2){if(slot)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);}
        auto output=slot?out1:out0;uint64_t selected=0;
        GatherMask(output,acc,uint8_t(1),true,uint32_t(Count/2),GatherMaskParams{1,1,8,0},selected);
        NsDepthwiseConv2D::Sync<HardEvent::V_MTE3>();
        constexpr int OutputPlane=H/2*Width/2;
        DataCopyPad(ygm[nc*OutputPlane],output,DataCopyExtParams{1,uint32_t(OutputPlane*4),0,0,0});
        DataCopyPad(ygm[(nc+c)*OutputPlane],output[Join/4],DataCopyExtParams{1,uint32_t(OutputPlane*4),0,0,0});
        if(slot)SetFlag<HardEvent::MTE3_V>(EVENT_ID2);else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        previous=channel;channel=nextChannel;batch=nextBatch;nc=nextNc;slot^=1;
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);if(tasks>1)WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);if(tasks>1)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
}
template<int H,bool SinglePair,bool SingleBatchPair> __aicore__ inline void dw_stencil_early_entry(
    GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,uint64_t attrs){
    AscendC::InitSocState();DwStencilEarlyPacket<H,SinglePair,SingleBatchPair>(x,w,b,y,attrs);
}
#pragma begin_pipe(V)
template<int H, int View, bool ReleaseInput, bool WaitOtherViews, bool CenterReady = false, typename CoefficientPointer>
__aicore__ inline void DwStencilNativeMath(
    __ubuf__ float* __restrict__ acc,__ubuf__ float* __restrict__ raw,
    CoefficientPointer fw, CoefficientPointer bias,
    int32_t hasBias,int32_t slot){
    {float value=fw[0];vmuls(acc,raw+0,value,uint8_t(H+1),1,1,4,8);}AscendC::PipeBarrier<PIPE_V>();
    if constexpr (WaitOtherViews) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(CenterReady ? EVENT_ID4 : EVENT_ID0);
    }
    {float value=fw[1];vaxpy(acc,raw+View,value,uint8_t(H+1),1,1,4,8);}AscendC::PipeBarrier<PIPE_V>();
    if constexpr (CenterReady) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    }
    {float value=fw[2];vaxpy(acc,raw+2*View,value,uint8_t(H+1),1,1,4,8);}AscendC::PipeBarrier<PIPE_V>();
    {float value=fw[3];vaxpy(acc,raw+32,value,uint8_t(H+1),1,1,4,8);}AscendC::PipeBarrier<PIPE_V>();
    {float value=fw[4];vaxpy(acc,raw+View+32,value,uint8_t(H+1),1,1,4,8);}AscendC::PipeBarrier<PIPE_V>();
    {float value=fw[5];vaxpy(acc,raw+2*View+32,value,uint8_t(H+1),1,1,4,8);}AscendC::PipeBarrier<PIPE_V>();
    {float value=fw[6];vaxpy(acc,raw+64,value,uint8_t(H+1),1,1,4,8);}AscendC::PipeBarrier<PIPE_V>();
    {float value=fw[7];vaxpy(acc,raw+View+64,value,uint8_t(H+1),1,1,4,8);}AscendC::PipeBarrier<PIPE_V>();
    {float value=fw[8];vaxpy(acc,raw+2*View+64,value,uint8_t(H+1),1,1,4,8);}AscendC::PipeBarrier<PIPE_V>();
    if constexpr (ReleaseInput) {
        if (slot) AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        else AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    }
    if(hasBias){float value=*bias;vadds(acc,acc,value,uint8_t(H+1),1,1,4,4);AscendC::PipeBarrier<PIPE_V>();}
}
#pragma end_pipe
// Trim one input element before padding so each shifted view writes exactly
// the plane payload range and all guard rows can be initialized independently.
template<int Height, bool SignalCenter = false> __aicore__ inline void DwStencilLoadGuardedPair(
    AscendC::LocalTensor<float> raw, AscendC::GlobalTensor<float> input,
    int64_t planeIndex, int channels)
{
    using namespace AscendC;
    constexpr int Width = 32;
    constexpr int Plane = Height * Width;
    constexpr int View = ((2 * Height + 11) / 8 * 8) * Width;
    constexpr uint32_t PayloadBytes = (Plane - 1) * sizeof(float);
    constexpr uint32_t GuardBlocks = 2 * Width * sizeof(float) / 32;
    const auto sourceGapBytes = uint32_t((int64_t(channels - 1) * Plane + 1) * sizeof(float));
    const int64_t origin = planeIndex * Plane;
    const DataCopyExtParams sides{2, PayloadBytes, sourceGapBytes, GuardBlocks, 0};
    DataCopyPad(raw[Width], input[origin], sides, DataCopyPadExtParams<float>{true, 1, 0, 0.0f});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
    DwStencilEarlyCenterLoad<Height>(raw, input, planeIndex, channels);
    if constexpr (SignalCenter) SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
    DataCopyPad(raw[2 * View + Width], input[origin + 1], sides,
        DataCopyPadExtParams<float>{true, 0, 1, 0.0f});
}

template<int H, bool SinglePair, bool SingleBatchPair, int FixedBias = -1, bool DirectCoefficients = false> __aicore__ inline void DwStencilNativePacket(
    GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,uint64_t attrs){
    using namespace AscendC;
    static_assert(H == 32 || H == 64, "Complete narrow tiles");
    static_assert(FixedBias < 0 || (SinglePair && SingleBatchPair),
                  "Fixed-bias entries own one complete pair per channel");
    static_assert(!DirectCoefficients || FixedBias >= 0);
    if constexpr (H == 32 && SinglePair && SingleBatchPair && FixedBias >= 0 && DirectCoefficients) {
        // v92c C05 (bdim=c/2=16): rawC0 FIRST at Cycle 0 + fast 17-rep Pack + ALL-1-mask (~0ULL!) 0%-conflict vaxpy!
        constexpr int Plane = 1024, OutPlane = 256;
        constexpr int Guard = 8, RawGap = 64, RawLead = Guard + RawGap; // 72
        // v94d C05 (b=16, 2 ch = 4 planes/core): wUb/bUb FIRST in Slab 2 + 2x vreducev2 (0.49us m2!) + vand-doubled 0%-conflict col0Mask!
        constexpr int Pairs = 34;
        const int c = int((attrs >> 16) & 65535) * 2;
        const int baseCh = int(GetBlockIdx()) * 2;

        auto* rawC0      = reinterpret_cast<__ubuf__ float*>(0ULL);        // 2312*4 = 9248B
        auto* rawC1      = reinterpret_cast<__ubuf__ float*>(9728ULL);     // 9728+9248 = 18976B
        auto* maskR      = reinterpret_cast<__ubuf__ uint32_t*>(19456ULL); // 256B
        auto* col0Mask   = reinterpret_cast<__ubuf__ uint32_t*>(20480ULL); // Slab 0, %512==0 (18*256B=4608B, != leftF32 %512==256!)
        auto* centerF32  = reinterpret_cast<__ubuf__ float*>(65792ULL);    // Slab 1, %512==256
        auto* rightF32   = reinterpret_cast<__ubuf__ float*>(70912ULL);    // Slab 1, %512==256
        auto* leftF32    = reinterpret_cast<__ubuf__ float*>(76032ULL);    // Slab 1, %512==256
        auto* acc0Ptr    = reinterpret_cast<__ubuf__ float*>(131136ULL);   // Slab 2, %512==64  (disjoint from +16 %512==320!)
        auto* acc1_0     = reinterpret_cast<__ubuf__ float*>(136320ULL);   // Slab 2, %512==128 (disjoint from +32 %512==384!)
        auto* acc1_1     = reinterpret_cast<__ubuf__ float*>(141440ULL);   // Slab 2, %512==128
        auto* acc2Ptr    = reinterpret_cast<__ubuf__ float*>(146624ULL);   // Slab 2, %512==192 (disjoint from +48 %512==448!)
        auto* wUb        = reinterpret_cast<__ubuf__ float*>(152576ULL);   // Slab 2 (disjoint from MTE2 Slab 0!)
        auto* bUb        = reinterpret_cast<__ubuf__ float*>(152832ULL);   // Slab 2

        auto* xGm = reinterpret_cast<__gm__ float*>(x);
        auto* yGm = reinterpret_cast<__gm__ float*>(y);
        const uint16_t srcStrideBlocks = uint16_t((c - 1) * 128);
        int wLead = 0, bLead = 0;
        uint8_t wBlk = 3, bBlk = 1;

        DwLoadF32SliceToUb(wUb, w, baseCh * 9, 18, c * 9, wLead, wBlk);
        if constexpr (FixedBias > 0) {
            DwLoadF32SliceToUb(bUb, b, baseCh, 2, c, bLead, bBlk);
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID3);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(rawC0 + RawLead),
                        reinterpret_cast<__gm__ void*>(xGm + int64_t(baseCh) * Plane),
                        0, uint16_t(2), uint16_t(128), srcStrideBlocks, uint16_t(RawGap / 8));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(rawC1 + RawLead),
                        reinterpret_cast<__gm__ void*>(xGm + int64_t(baseCh + 1) * Plane),
                        0, uint16_t(2), uint16_t(128), srcStrideBlocks, uint16_t(RawGap / 8));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        set_mask_norm();
        set_vector_mask(0, ~uint64_t(0));
        vector_dup(rawC0, 0.0f, uint8_t(1), 1, 1, 8, 0);
        vector_dup(rawC0 + RawLead + Plane, 0.0f, uint8_t(1), 1, 1, 8, 0);
        vector_dup(rawC0 + RawLead + 2 * Plane + RawGap, 0.0f, uint8_t(2), 1, 1, 8, 0);
        vector_dup(rawC1, 0.0f, uint8_t(1), 1, 1, 8, 0);
        vector_dup(rawC1 + RawLead + Plane, 0.0f, uint8_t(1), 1, 1, 8, 0);
        vector_dup(rawC1 + RawLead + 2 * Plane + RawGap, 0.0f, uint8_t(2), 1, 1, 8, 0);
        vector_dup(maskR, ~uint32_t(0), uint8_t(1), 1, 1, 8, 0);
        vector_dup(col0Mask, ~uint32_t(0), uint8_t(1), 1, 1, 8, 0);
        set_vector_mask(0, uint64_t(0xFFULL));
        vector_dup(rawC0 + 64, 0.0f, uint8_t(1), 1, 1, 8, 0);
        vector_dup(rawC1 + 64, 0.0f, uint8_t(1), 1, 1, 8, 0);
        vector_dup(rightF32 - 8, 0.0f, uint8_t(1), 1, 1, 8, 0);
        PipeBarrier<PIPE_V>();
        set_vector_mask(0, uint64_t(1));
        vector_dup(maskR, uint32_t(0xFFFFFF80u), uint8_t(1), 1, 1, 8, 0);
        set_vector_mask(0, uint64_t(0x0001000100010001ULL));
        vector_dup(col0Mask, uint32_t(0), uint8_t(1), 1, 1, 8, 0);
        PipeBarrier<PIPE_V>();
        {
            auto* cm = reinterpret_cast<__ubuf__ uint16_t*>(col0Mask);
            set_vector_mask(~uint64_t(0), ~uint64_t(0));
            vand(cm + 1 * 128, cm, cm, uint8_t(1), 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
            vand(cm + 2 * 128, cm, cm, uint8_t(2), 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
            vand(cm + 4 * 128, cm, cm, uint8_t(4), 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
            vand(cm + 8 * 128, cm, cm, uint8_t(8), 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
            vand(cm + 16 * 128, cm, cm, uint8_t(2), 1, 1, 1, 8, 8, 8);
        }
        PipeBarrier<PIPE_V>();

        float b1Val = 0.0f;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int ch = baseCh + k;
            auto* rawCU32 = reinterpret_cast<__ubuf__ uint32_t*>(k ? rawC1 : rawC0);
            auto* acc1Ptr = k ? acc1_1 : acc1_0;
            if (k == 0) WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            else { PipeBarrier<PIPE_V>(); WaitFlag<HardEvent::MTE2_V>(EVENT_ID1); }

            set_mask_norm();
            set_vector_mask(0, ~uint64_t(0));
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(centerF32), rawCU32 + Guard, rawCU32, uint8_t(Pairs), 1, 1, 8, 0);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(rightF32),  rawCU32 + Guard, rawCU32, uint8_t(Pairs), 1, 2, 8, 0);
            PipeBarrier<PIPE_V>();

            set_mask_count();
            set_vector_mask(0, uint64_t(Pairs * 32 + 7));
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(leftF32), reinterpret_cast<__ubuf__ uint32_t*>(rightF32 - 8), maskR, 1, 1, 0, 8, 0);
            PipeBarrier<PIPE_V>();

            set_mask_norm();
            set_vector_mask(uint64_t(-1), uint64_t(-1));
            vand(reinterpret_cast<__ubuf__ uint16_t*>(leftF32),
                 reinterpret_cast<__ubuf__ uint16_t*>(leftF32),
                 reinterpret_cast<__ubuf__ uint16_t*>(col0Mask), uint8_t(18), 1, 1, 1, 8, 8, 8);
            if (k == 0) {
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
                if constexpr (FixedBias > 0) {
                    set_vector_mask(0, ~uint64_t(0));
                    vector_dup(acc1_0, float(bUb[bLead]), uint8_t(17), 1, 1, 8, 0);
                    b1Val = float(bUb[bLead + 1]);
                }
            } else if constexpr (FixedBias > 0) {
                set_vector_mask(0, ~uint64_t(0));
                vector_dup(acc1_1, b1Val, uint8_t(17), 1, 1, 8, 0);
            }
            const auto* cw = wUb + wLead + k * 9;
            float w0 = float(cw[0]), w1 = float(cw[1]), w2 = float(cw[2]);
            float w3 = float(cw[3]), w4 = float(cw[4]), w5 = float(cw[5]);
            float w6 = float(cw[6]), w7 = float(cw[7]), w8 = float(cw[8]);
            PipeBarrier<PIPE_V>();

            set_vector_mask(0, uint64_t(0x0000FFFF0000FFFFULL));
            vmuls(acc0Ptr, leftF32 + 16, w0, uint8_t(17), 1, 1, 8, 8);
            if constexpr (FixedBias > 0) vaxpy(acc1Ptr, leftF32 + 32, w3, uint8_t(17), 1, 1, 8, 8);
            else vmuls(acc1Ptr, leftF32 + 32, w3, uint8_t(17), 1, 1, 8, 8);
            vmuls(acc2Ptr, leftF32 + 48, w6, uint8_t(17), 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vaxpy(acc0Ptr, centerF32 + 16, w1, uint8_t(17), 1, 1, 8, 8);
            vaxpy(acc1Ptr, centerF32 + 32, w4, uint8_t(17), 1, 1, 8, 8);
            vaxpy(acc2Ptr, centerF32 + 48, w7, uint8_t(17), 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vaxpy(acc0Ptr, rightF32 + 16, w2, uint8_t(17), 1, 1, 8, 8);
            vaxpy(acc1Ptr, rightF32 + 32, w5, uint8_t(17), 1, 1, 8, 8);
            vaxpy(acc2Ptr, rightF32 + 48, w8, uint8_t(17), 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vadd(acc1Ptr, acc1Ptr, acc0Ptr, uint8_t(17), 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            vadd(acc1Ptr, acc1Ptr, acc2Ptr, uint8_t(17), 1, 1, 1, 8, 8, 8);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(yGm + int64_t(ch) * OutPlane),
                            reinterpret_cast<__ubuf__ void*>(acc1Ptr),
                            0, uint16_t(16), uint16_t(2), uint16_t(2), uint16_t(0));
            copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(yGm + int64_t(c + ch) * OutPlane),
                            reinterpret_cast<__ubuf__ void*>(acc1Ptr + 17 * 32),
                            0, uint16_t(16), uint16_t(2), uint16_t(2), uint16_t(0));
        }
        set_mask_norm();
        set_vector_mask(uint64_t(-1), uint64_t(-1));
        return;
    }
    constexpr int Width=32,Plane=H*Width,ZeroRows=(2*H+11)/8*8,View=ZeroRows*Width,RawCount=3*View;
    constexpr int Join=Plane+2*Width,Count=2*Plane+2*Width,AccBase=(8*RawCount+511)/512*512;
    constexpr int OutputBase=AccBase+4*Count,WeightBase=OutputBase+4*Count,BiasBase=WeightBase+960;
    static_assert(BiasBase+128<188416,"SDK scratch reserved");
    const int n=SingleBatchPair?2:int(attrs&65535),c=int((attrs>>16)&65535);
    const int control = int((attrs >> 48) & 255);
    const int cores = control >> 1;
    const int hasBias = FixedBias < 0 ? control & 1 : FixedBias;
    const int batches=SingleBatchPair?1:n/2,total=batches*c,block=GetBlockIdx();
    const int q=SinglePair?1:total/cores,r=SinglePair?0:total%cores;
    const int begin=SinglePair?block:block*q+(block<r?block:r),tasks=SinglePair?1:q+(block<r);
    const int firstChannel=SingleBatchPair?begin:begin/batches;
    const int channels=SinglePair?1:(begin+tasks-1)/batches-firstChannel+1;
    LocalTensor<float>raw0(TPosition::VECCALC,0,RawCount),raw1(TPosition::VECCALC,4*RawCount,RawCount);
    LocalTensor<float>acc(TPosition::VECCALC,AccBase,Count);
    LocalTensor<float>out0(TPosition::VECCALC,OutputBase,Count/2),out1(TPosition::VECCALC,OutputBase+2*Count,Count/2);
    LocalTensor<float>weights(TPosition::VECCALC,WeightBase,240),bias(TPosition::VECCALC,BiasBase,32);
    GlobalTensor<float>xgm,wgm,bgm,ygm;
    xgm.SetGlobalBuffer((__gm__ float*)x);wgm.SetGlobalBuffer((__gm__ float*)w);
    bgm.SetGlobalBuffer((__gm__ float*)b);ygm.SetGlobalBuffer((__gm__ float*)y);
    // The fixed owner can load its coefficients directly while MTE2 reads the image.
    if constexpr (!DirectCoefficients) {
        const int wc=channels*9;
        DataCopyPad(weights,wgm[firstChannel*9],DataCopyExtParams{1,uint32_t(wc*4),0,0,0},
            DataCopyPadExtParams<float>{true,0,uint8_t((wc+7)/8*8-wc),0.0f});
        if(hasBias)DataCopyPad(bias,bgm[firstChannel],DataCopyExtParams{1,uint32_t(channels*4),0,0,0},
            DataCopyPadExtParams<float>{true,0,uint8_t((channels+7)/8*8-channels),0.0f});
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    }
    const int64_t initialNc=int64_t(SingleBatchPair?0:2*(begin%batches))*c+firstChannel;
    if constexpr (SinglePair && SingleBatchPair) {
        DwStencilLoadGuardedPair<H, FixedBias >= 0>(raw0, xgm, initialNc, c);
        DwStencilPairInit<H>(raw0);
        PipeBarrier<PIPE_V>();
    } else {
        DwStencilEarlyCenterLoad<H>(raw0, xgm, initialNc, c);
        DwStencilPairInit<H>(raw0);
        if (tasks > 1) DwStencilPairInit<H>(raw1);
        NsDepthwiseConv2D::Sync<HardEvent::V_MTE2>();
    }
    int channel=firstChannel,batch=SingleBatchPair?0:begin%batches,previous=-1,slot=0;
    int64_t nc=int64_t(2*batch)*c+channel;
    if constexpr (!(SinglePair && SingleBatchPair)) {
        DwStencilEarlySideLoad<H>(raw0, xgm, nc, c);
    }
    for(int local=0;local<tasks;++local){
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        int nextBatch=batch+1,nextChannel=channel;if(nextBatch==batches){nextBatch=0;++nextChannel;}
        const int64_t nextNc=int64_t(2*nextBatch)*c+nextChannel;
        if(local+1<tasks){
            if(local){if(slot)WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);else WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);}
            DwStencilEarlyLoad<H>(slot?raw0:raw1,xgm,nextNc,c);
        }
        if constexpr (!DirectCoefficients) {
            if (local == 0) WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        }
        // The first tap only consumes the left view. Wait for the final DMA
        // ahead of the remaining taps, which also read the center and right.
        if constexpr (SinglePair && SingleBatchPair) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
        } else {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        auto raw=slot?raw1:raw0;
        SetMaskNorm();SetVectorMask<float>(0,uint64_t(0x0101010101010101));
        Duplicate<float,false>(raw,0.0f,uint64_t(64),uint8_t(ZeroRows/8),uint16_t(Width/8),uint8_t(Width));PipeBarrier<PIPE_V>();
        SetMaskNorm();SetVectorMask<float>(0,uint64_t(0xffffffff));
        if constexpr (DirectCoefficients) {
            const auto* taps = reinterpret_cast<const __gm__ float*>(w) + firstChannel * 9;
            const auto* add = FixedBias > 0 ? reinterpret_cast<const __gm__ float*>(b) + firstChannel : nullptr;
            DwStencilNativeMath<H, View, false, true, true>(
                reinterpret_cast<__ubuf__ float*>(acc.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(raw.GetPhyAddr()), taps, add, FixedBias, 0);
        } else {
            DwStencilNativeMath<H, View, !SinglePair, SinglePair && SingleBatchPair, FixedBias >= 0>(
                reinterpret_cast<__ubuf__ float*>(acc.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(raw.GetPhyAddr()),
                reinterpret_cast<const __ubuf__ float*>(weights.GetPhyAddr((channel-firstChannel)*9)),
                reinterpret_cast<const __ubuf__ float*>(bias.GetPhyAddr(channel-firstChannel)),hasBias,slot);
        }
        ResetMask();SetMaskNorm();
        if(local>=2){if(slot)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);}
        auto output=slot?out1:out0;uint64_t selected=0;
        GatherMask(output,acc,uint8_t(1),true,uint32_t(Count/2),GatherMaskParams{1,1,8,0},selected);
        NsDepthwiseConv2D::Sync<HardEvent::V_MTE3>();
        constexpr int OutputPlane=H/2*Width/2;
        const uint32_t outputStride=uint32_t(int64_t(c-1)*OutputPlane*4);
        // The fixed entries launch one AIV per channel, with at most 40 channels.
        static_assert(39 * OutputPlane * sizeof(float) / 32 <= 65535);
        if (FixedBias >= 0 || outputStride / 32 <= 65535) {
            DataCopy(ygm[nc*OutputPlane],output,DataCopyParams{2,uint16_t(OutputPlane/8),uint16_t(2),uint16_t(outputStride/32)});
        }else{
            DataCopyPad(ygm[nc*OutputPlane],output,DataCopyExtParams{2,uint32_t(OutputPlane*4),uint32_t(2),outputStride,0});
        }
        if(slot)SetFlag<HardEvent::MTE3_V>(EVENT_ID2);else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        previous=channel;channel=nextChannel;batch=nextBatch;nc=nextNc;slot^=1;
    }
    // A one-pair owner never reuses its input buffer.
    if constexpr (!SinglePair) {
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        if (tasks > 1) WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    }
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);if(tasks>1)WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
}
template<int H,bool SinglePair,bool SingleBatchPair> __aicore__ inline void dw_stencil_native_entry(
    GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling,uint64_t attrs){
    AscendC::InitSocState();DwStencilNativePacket<H,SinglePair,SingleBatchPair>(x,w,b,y,attrs);
}


template<int BatchLog,int Bias> __aicore__ inline void dw_smallhalf_single_entry(
    GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR tiling){
    AscendC::InitSocState();
    const auto* packet=reinterpret_cast<const __gm__ uint64_t*>(tiling);
    NsDepthwiseConv2D::DepthwiseSmallHalfEntryValue<BatchLog,Bias>(x,w,b,y,tiling+64,packet[0],packet[1]);
}


template<int Row, int Pad, int View>
__aicore__ inline void DwSmallHalfPaddedMath(
    __ubuf__ float* acc, __ubuf__ half* src, const __ubuf__ half* weights, int outHeight)
{
    using namespace AscendC;
    constexpr int shift = Row - Pad;
    constexpr int first = shift < 0 ? -shift : 0;
    constexpr int leading = first * 16;
    constexpr int trailing = Pad != 0 && shift > 0 ? shift : 0;
    constexpr int offset = (first + shift) * 16;
    auto dest = acc + leading;
    auto row = src + offset;
    set_vector_mask(0, uint64_t(16 * (outHeight - first - trailing)));
    #pragma unroll
    for (int tap = 0; tap < 3; ++tap) {
        half weight = weights[3 * Row + tap];
        vaxpy(dest, row + tap * View, weight, 1, 1, 1, 8, 4);
        PipeBarrier<PIPE_V>();
    }
}

template<int BatchLog, bool Bias, int Pad>
__aicore__ inline void dw_smallhalf_indexed_entry(
    GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR tiling)
{
    using namespace AscendC;
    InitSocState();
    constexpr int Pitch = 16;
    constexpr int View = 1024;
    constexpr int Batch = 1 << BatchLog;
    const int block = GetBlockIdx();
    const int channel = block >> BatchLog;
    GlobalTensor<half> wgm;
    wgm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(w));
    LocalTensor<half> weights(TPosition::VECCALC, 28672, 32);
    LocalTensor<float> bias(TPosition::VECCALC, 28736, 8);
    DataCopyPad(weights, wgm[channel * 9],
        DataCopyExtParams{1, 18, 0, 0, 0}, DataCopyPadExtParams<half>{true, 0, 7, half(0)});
    if constexpr (Bias) {
        GlobalTensor<float> bgm;
        bgm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));
        DataCopyPad(bias, bgm[channel],
            DataCopyExtParams{1, 4, 0, 0, 0}, DataCopyPadExtParams<float>{true, 0, 7, 0.0f});
    }
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    const uint64_t geometry = *reinterpret_cast<const __gm__ uint64_t*>(tiling);
    const uint32_t inputBytes = uint16_t(geometry);
    const uint32_t outputBytes = uint16_t(geometry >> 16);
    const uint8_t repeats = uint8_t(geometry >> 32);
    const int outHeight = uint8_t(geometry >> 40);
    const int channels = uint8_t(geometry >> 48);
    const uint8_t rightPad = uint8_t(geometry >> 56);
    const int planeIndex = (block & (Batch - 1)) * channels + channel;
    const int lanes = outHeight * Pitch;

    GlobalTensor<half> xgm, ygm;
    xgm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x));
    ygm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y));
    const int gatherCount = int(repeats) * 128;
    constexpr int IndexTables = Pad == 0 ? 1 : 3;
    constexpr int RawPlaneOffset = Pad == 0 ? 16 : 0;
    const int indexWords = gatherCount * IndexTables;
    LocalTensor<uint32_t> metadata(TPosition::VECCALC, 32768, 3 * View + 32);
    LocalTensor<half> raw(TPosition::VECCALC, 8192, Pad == 0 ? View + 112 : View + 16);
    LocalTensor<half> compact(TPosition::VECCALC, 12288, View);
    LocalTensor<half> packedViews(TPosition::VECCALC, 16384, 3 * View);
    LocalTensor<float> acc(TPosition::VECCALC, 22528, 1024);
    LocalTensor<half> output(TPosition::VECCALC, 26624, 1024);
    GlobalTensor<uint32_t> meta;
    meta.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tiling + 64 + sizeof(DwHeader)));
    DataCopy(metadata, meta, indexWords + 32);
    DataCopyPad(raw[RawPlaneOffset], xgm[planeIndex * (inputBytes / sizeof(half))],
        DataCopyExtParams{1, inputBytes, 0, 0, 0},
        DataCopyPadExtParams<half>{true, 0, rightPad, half(0)});

    auto accum = reinterpret_cast<__ubuf__ float*>(acc.GetPhyAddr());
    auto src = reinterpret_cast<__ubuf__ half*>(packedViews.GetPhyAddr());
    auto fw = reinterpret_cast<const __ubuf__ half*>(weights.GetPhyAddr());
    auto out = reinterpret_cast<__ubuf__ half*>(output.GetPhyAddr());
    // Clear an aligned block that is disjoint from the input DMA.
    if constexpr (Pad == 0) Duplicate(raw[1056], half(0), 32);
    else Duplicate(raw[View], half(0), 16);
    set_mask_count();
    set_vector_mask(0, uint64_t(lanes));
    vector_dup(accum, 0.0f, 1, 1, 1, 8, 0);
    PipeBarrier<PIPE_V>();
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    float biasValue = 0.0f;
    if constexpr (Bias) biasValue = *reinterpret_cast<const __ubuf__ float*>(bias.GetPhyAddr());
    NsDepthwiseConv2D::Sync<HardEvent::MTE2_V>();
    set_mask_norm();
    set_vector_mask(~uint64_t(0), ~uint64_t(0));
    auto index = reinterpret_cast<__ubuf__ uint32_t*>(metadata.GetPhyAddr());
    const uint32_t sourceBase = uint32_t(uint64_t(raw.GetPhyAddr())) + RawPlaneOffset * sizeof(half);
    auto selected = reinterpret_cast<__ubuf__ uint16_t*>(src);
    vgather(selected, index, sourceBase, uint16_t(8), repeats);
    if constexpr (Pad == 0) {
        vgather(selected + View, index, sourceBase + sizeof(half), uint16_t(8), repeats);
        vgather(selected + 2 * View, index, sourceBase + 2 * sizeof(half), uint16_t(8), repeats);
    } else {
        vgather(selected + View, index + gatherCount, sourceBase, uint16_t(8), repeats);
        vgather(selected + 2 * View, index + 2 * gatherCount, sourceBase, uint16_t(8), repeats);
    }
    PipeBarrier<PIPE_V>();
    set_mask_count();
    DwSmallHalfPaddedMath<0, Pad, View>(accum, src, fw, outHeight);
    DwSmallHalfPaddedMath<1, Pad, View>(accum, src, fw, outHeight);
    DwSmallHalfPaddedMath<2, Pad, View>(accum, src, fw, outHeight);
    set_vector_mask(0, uint64_t(lanes));
    if constexpr (Bias) {
        vadds(accum, accum, biasValue, 1, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
    }
    vconv_f322f16r(out, accum, 1, 1, 1, 4, 8);
    PipeBarrier<PIPE_V>();
    vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(compact.GetPhyAddr()),
        reinterpret_cast<__ubuf__ uint16_t*>(out),
        reinterpret_cast<__ubuf__ uint16_t*>(index + indexWords),
        uint8_t(1), uint8_t(1), uint8_t(0), uint16_t(8), uint16_t(0));
    NsDepthwiseConv2D::Sync<HardEvent::V_MTE3>();
    DataCopyPad(ygm[planeIndex * (outputBytes / sizeof(half))], compact,
        DataCopyExtParams{1, outputBytes, 0, 0, 0});
    NsDepthwiseConv2D::Sync<HardEvent::MTE3_V>();
    ResetMask();
    SetMaskNorm();
}

template<int Shift>
__aicore__ inline void DwStencilParityLoad(AscendC::LocalTensor<float> dst,
    AscendC::GlobalTensor<float> input, int channel, int total)
{
    using namespace AscendC;
    constexpr int Plane = 64 * 64;
    if constexpr (Shift == 0) {
        DataCopy(dst, input[channel * Plane], Plane);
    } else {
        const int start = channel * Plane + Shift;
        const int left = start < 0 ? -start : 0;
        const int right = start + Plane > total ? start + Plane - total : 0;
        DataCopyPad(dst, input[start + left],
            DataCopyExtParams{1, uint32_t((Plane - left - right) * sizeof(float)), 0, 0, 0},
            DataCopyPadExtParams<float>{true, uint8_t(left), uint8_t(right), 0.0f});
    }
}

__aicore__ inline void DwStencilParityPrefetch(AscendC::LocalTensor<float> dst,
    AscendC::GlobalTensor<float> input, int channel, int total)
{
    constexpr int Plane = 64 * 64;
    DwStencilParityLoad<0>(dst[2 * Plane], input, channel, total);
    DwStencilParityLoad<-2>(dst, input, channel, total);
    DwStencilParityLoad<-1>(dst[Plane], input, channel, total);
    DwStencilParityLoad<2>(dst[3 * Plane], input, channel, total);
}

template<bool Bias, int FixedPlanes = 0>
__aicore__ inline void dw_stencil_parity_entry(
    GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, uint64_t owners, uint64_t total)
{
    using namespace AscendC;
    InitSocState();
    constexpr int Width = 64, OutWidth = 32, Plane = Width * Width;
    constexpr int OutPlane = OutWidth * OutWidth, RawSlot = 4 * Plane;
    constexpr int View = (Width + 4) * OutWidth, Packed = 5 * View;
    constexpr int PackedBase = 2 * RawSlot * sizeof(float);
    constexpr int AccumBase = PackedBase + Packed * sizeof(float);
    constexpr int WeightBase = AccumBase + 2 * OutPlane * sizeof(float);
    constexpr int BiasBase = WeightBase + 200 * sizeof(float);
    static_assert(BiasBase + 32 < 188416, "UB capacity");

    const int quotient = FixedPlanes > 0 ? FixedPlanes : owners & 255;
    const int remainder = FixedPlanes > 0 ? 0 : (owners >> 8) & 255;
    if constexpr (FixedPlanes > 0) {
        total = uint64_t(GetBlockNum()) * FixedPlanes * Plane;
    }
    const int owner = GetBlockIdx();
    const int begin = owner * quotient + (owner < remainder ? owner : remainder);
    const int end = begin + quotient + (owner < remainder);
    const int planes = end - begin;
    const int coefficientCount = planes * 25;

    LocalTensor<float> raw(TPosition::VECCALC, 0, 2 * RawSlot);
    LocalTensor<float> packed(TPosition::VECCALC, PackedBase, Packed);
    LocalTensor<float> accum(TPosition::VECCALC, AccumBase, 2 * OutPlane);
    LocalTensor<float> weights(TPosition::VECCALC, WeightBase, 200);
    LocalTensor<float> bias(TPosition::VECCALC, BiasBase, 8);
    GlobalTensor<float> xgm, wgm, bgm, ygm;
    xgm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
    wgm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w));
    ygm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
    if constexpr (Bias) bgm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));

    DataCopyPad(weights, wgm[begin * 25],
        DataCopyExtParams{1, uint32_t(coefficientCount * sizeof(float)), 0, 0, 0},
        DataCopyPadExtParams<float>{true, 0, uint8_t((-coefficientCount) & 7), 0.0f});
    if constexpr (Bias) {
        DataCopyPad(bias, bgm[begin],
            DataCopyExtParams{1, uint32_t(planes * sizeof(float)), 0, 0, 0},
            DataCopyPadExtParams<float>{true, 0, uint8_t((-planes) & 7), 0.0f});
    }
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    DwStencilParityPrefetch(raw, xgm, begin, int(total));
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    auto viewPtr = reinterpret_cast<__ubuf__ uint32_t*>(packed.GetPhyAddr());
    auto biasPtr = reinterpret_cast<const __ubuf__ float*>(bias.GetPhyAddr());

    for (int channel = begin; channel < end; ++channel) {
        const int step = channel - begin;
        const bool second = (step & 1) != 0;
        const int rawOffset = second ? RawSlot : 0;
        const int nextOffset = second ? 0 : RawSlot;
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (channel + 1 < end) {
            if (step > 0) {
                if (second) WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                else WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
            }
            DwStencilParityPrefetch(raw[nextOffset], xgm, channel + 1, int(total));
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        set_mask_norm();
        set_vector_mask(0, ~uint64_t(0));
        auto rawPtr = reinterpret_cast<__ubuf__ uint32_t*>(raw.GetPhyAddr()) + rawOffset;
        constexpr int Leading = 2 * OutWidth;
        #pragma unroll
        for (int tap = 0; tap < 5; ++tap) {
            // Select the odd columns for tap +1 from the same aligned plane used by tap 0.
            auto source = rawPtr + (tap < 3 ? tap : tap - 1) * Plane;
            vreducev2(viewPtr + tap * View + Leading, source, source + 64, uint8_t(Width),
                uint8_t(1), uint8_t(tap == 3 ? 2 : 1), uint16_t(Width / 8), uint16_t(0));
        }
        if (channel + 2 < end) {
            if (second) SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
            else SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        }
        PipeBarrier<PIPE_V>();
        NsDepthwiseConv2D::ZeroSpatialColumns(packed[Leading], Width, OutWidth, uint64_t(1));
        NsDepthwiseConv2D::ZeroSpatialColumns(packed[View + Leading], Width, OutWidth, uint64_t(1));
        NsDepthwiseConv2D::ZeroSpatialColumns(packed[4 * View + Leading], Width, OutWidth, uint64_t(1) << 31);

        if (step >= 2) {
            if (second) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
            else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }
        auto acc = accum[second ? OutPlane : 0];
        Duplicate(acc, 0.0f, OutWidth);
        PipeBarrier<PIPE_V>();
        SetMaskNorm();
        SetVectorMask<float>(0, (uint64_t(1) << OutWidth) - 1);
        auto coeff = weights[step * 25];
        DwStencilRow<5, Width, Width, 0>(acc, packed, coeff);
        DwStencilRow<5, Width, Width, 1>(acc, packed, coeff);
        DwStencilRow<5, Width, Width, 2>(acc, packed, coeff);
        DwStencilRow<5, Width, Width, 3>(acc, packed, coeff);
        DwStencilRow<5, Width, Width, 4>(acc, packed, coeff);
        if constexpr (Bias) {
            SetVectorMask<float>(0, ~uint64_t(0));
            const float biasValue = biasPtr[step];
            Adds<float, false>(acc, acc, biasValue, uint64_t(64),
                uint8_t(OutPlane / 64), UnaryRepeatParams{1, 1, 8, 8});
        }
        NsDepthwiseConv2D::Sync<HardEvent::V_MTE3>();
        DataCopy(ygm[channel * OutPlane], acc, OutPlane);
        if (second) SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    }
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    if (planes > 1) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    ResetMask();
    SetMaskNorm();
}


template<bool Bias, bool HasPadding>
__aicore__ inline void DwShortFp16Pair(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR tiling)
{
    using namespace AscendC;
    constexpr int View = 128;
    constexpr int ViewStride = 256; // 512 B stride so EVERY tap has %512==256!
    constexpr int PlanePitch = View / 2;
    const uint32_t channel = GetBlockIdx();
    const uint32_t channels = GetBlockNum();

    if constexpr (HasPadding) {
        // v96 C02 (bdim=8, exact v83 2.260us 100.00-score path!): 2x MTE2 only + direct scalar wGm/bGm during MTE2 flight + 3-Acc vaxpy!
        const uint32_t slot = (channel < 40u) ? channel : 0u;
        const auto* slotPtr = reinterpret_cast<const __gm__ uint64_t*>(
            tiling + 64 + sizeof(DwHeader) + (64u + slot * 32u) * 4u);
        const uint64_t geometry = slotPtr[0];
        const uint64_t maskNotCol0 = slotPtr[1];
        const uint64_t maskNotColLast = slotPtr[2];
        const uint32_t plane = uint16_t(geometry);
        const uint32_t count = uint8_t(geometry >> 16);

        auto* rawHalf   = reinterpret_cast<__ubuf__ half*>(256ULL);       // [256, 768)
        auto* rawPtr    = reinterpret_cast<__ubuf__ uint16_t*>(256ULL);
        auto* maskU32   = reinterpret_cast<__ubuf__ uint32_t*>(3072ULL);  // 9*32B = 288B
        auto* maskU16   = reinterpret_cast<__ubuf__ uint16_t*>(3072ULL);
        auto* viewPtr   = reinterpret_cast<__ubuf__ half*>(65792ULL);     // Slab 1, %512==256
        auto* viewU16   = reinterpret_cast<__ubuf__ uint16_t*>(65792ULL);
        auto* resultPtr = reinterpret_cast<__ubuf__ half*>(75008ULL);     // Slab 1, %512==256
        auto* a0        = reinterpret_cast<__ubuf__ float*>(131072ULL);   // Slab 2, %512==0
        auto* a1        = reinterpret_cast<__ubuf__ float*>(131584ULL);   // Slab 2, %512==0
        auto* a2        = reinterpret_cast<__ubuf__ float*>(132096ULL);   // Slab 2, %512==0

        auto* xGm = reinterpret_cast<__gm__ half*>(x) + int64_t(channel) * plane;
        auto* yGm = reinterpret_cast<__gm__ half*>(y) + int64_t(channel) * count;
        auto* tapMaskGm = reinterpret_cast<__gm__ uint32_t*>(
            tiling + 64 + sizeof(DwHeader) + (1536u + (channel & 15u) * 128u) * 4u);
        const auto* wGm = reinterpret_cast<const __gm__ half*>(w) + int64_t(channel) * 9;

        const uint32_t roundedPlane = (plane + 15u) & ~uint32_t(15);
        set_mov_pad_val(uint64_t(0));
        copy_gm_to_ubuf_align_b16(rawHalf + 32, xGm, 0, uint16_t(2), uint32_t(plane * 2u),
                                  uint8_t(0), uint8_t(roundedPlane - plane),
                                  uint32_t((channels - 1u) * plane * 2u),
                                  uint32_t((80u - roundedPlane) >> 4));
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(maskU32),
                        reinterpret_cast<__gm__ void*>(tapMaskGm),
                        0, uint16_t(1), uint16_t(9), uint16_t(0), uint16_t(0));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        set_mask_count();
        set_vector_mask(0, uint64_t(32));
        vector_dup(rawHalf, half(0), 1, 1, 1, 8, 0);
        set_vector_mask(0, uint64_t(80u - roundedPlane));
        vector_dup(rawHalf + 32 + roundedPlane,  half(0), 1, 1, 1, 8, 0);
        vector_dup(rawHalf + 112 + roundedPlane, half(0), 1, 1, 1, 8, 0);
        set_mask_norm();
        set_vector_mask(0, ~uint64_t(0));
        vector_dup(a0, 0.0f, uint8_t(2), 1, 1, 8, 0);
        vector_dup(a2, 0.0f, uint8_t(2), 1, 1, 8, 0);
        half w0 = wGm[0], w1 = wGm[1], w2 = wGm[2];
        half w3 = wGm[3], w4 = wGm[4], w5 = wGm[5];
        half w6 = wGm[6], w7 = wGm[7], w8 = wGm[8];
        float bv = 0.0f;
        if constexpr (Bias) bv = reinterpret_cast<const __gm__ float*>(b)[channel];
        vector_dup(a1, bv, uint8_t(2), 1, 1, 8, 0);

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        set_mask_count();
        set_vector_mask(0, uint64_t(224));
        #pragma unroll
        for (int tap = 0; tap < 9; ++tap) {
            vreducev2(viewU16 + tap * ViewStride, rawPtr, maskU16 + tap * 16,
                      uint8_t(1), uint8_t(1), uint8_t(0), uint16_t(8), uint16_t(0));
        }
        PipeBarrier<PIPE_V>();

        set_mask_norm();
        set_vector_mask(0, maskNotCol0);
        vaxpy(a0, viewPtr + 0 * ViewStride, w0, uint8_t(2), 1, 1, 8, 4);
        vaxpy(a1, viewPtr + 3 * ViewStride, w3, uint8_t(2), 1, 1, 8, 4);
        vaxpy(a2, viewPtr + 6 * ViewStride, w6, uint8_t(2), 1, 1, 8, 4);
        PipeBarrier<PIPE_V>();
        set_vector_mask(0, ~uint64_t(0));
        vaxpy(a0, viewPtr + 1 * ViewStride, w1, uint8_t(2), 1, 1, 8, 4);
        vaxpy(a1, viewPtr + 4 * ViewStride, w4, uint8_t(2), 1, 1, 8, 4);
        vaxpy(a2, viewPtr + 7 * ViewStride, w7, uint8_t(2), 1, 1, 8, 4);
        PipeBarrier<PIPE_V>();
        set_vector_mask(0, maskNotColLast);
        vaxpy(a0, viewPtr + 2 * ViewStride, w2, uint8_t(2), 1, 1, 8, 4);
        vaxpy(a1, viewPtr + 5 * ViewStride, w5, uint8_t(2), 1, 1, 8, 4);
        vaxpy(a2, viewPtr + 8 * ViewStride, w8, uint8_t(2), 1, 1, 8, 4);
        PipeBarrier<PIPE_V>();

        set_vector_mask(0, ~uint64_t(0));
        vadd(a1, a1, a0, uint8_t(2), 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vadd(a1, a1, a2, uint8_t(2), 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vconv_f322f16r(resultPtr, a1, uint8_t(2), 1, 1, 4, 8);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        const uint32_t roundedCount = (count + 15u) & ~uint32_t(15);
        copy_ubuf_to_gm_align_b16(yGm, resultPtr, 0, uint16_t(2), uint32_t(count * 2u),
                                  uint8_t(0), uint8_t(0),
                                  uint32_t((PlanePitch - roundedCount) >> 4),
                                  uint32_t((channels - 1u) * count * 2u));
        set_mask_norm();
        set_vector_mask(uint64_t(-1), uint64_t(-1));
        return;
    }

    InitSocState();
    const uint64_t geometry = *reinterpret_cast<const __gm__ uint64_t*>(tiling);
    const uint32_t plane = uint16_t(geometry);
    const uint32_t count = uint8_t(geometry >> 16);
    GlobalTensor<half> input, output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y));

    LocalTensor<half> raw(TPosition::VECCALC, 256, 2 * View + 16);
    LocalTensor<uint32_t> indices(TPosition::VECCALC, 1024, 9 * View);
    LocalTensor<half> views(TPosition::VECCALC, 5760, 9 * View);
    LocalTensor<float> acc0(TPosition::VECCALC, 8192, View);
    LocalTensor<float> acc1(TPosition::VECCALC, 8704, View);
    LocalTensor<float> acc2(TPosition::VECCALC, 9216, View);
    LocalTensor<half> result(TPosition::VECCALC, 9728, View);
    const DataCopyExtParams copyIn{1, plane * 2, 0, 0, 0};
    const DataCopyPadExtParams<half> pad{true, 0, uint8_t((16 - plane % 16) % 16), half(0)};
    DataCopyPad(raw, input[channel * plane], copyIn, pad);
    DataCopyPad(raw[View], input[(channels + channel) * plane], copyIn, pad);
    GlobalTensor<uint32_t> indexGm;
    indexGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tiling + 64 + sizeof(DwHeader)));
    DataCopy(indices, indexGm, 9 * View);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    Duplicate(raw[2 * View], half(0), 16);
    Duplicate(acc0, 0.0f, 3 * View);
    PipeBarrier<PIPE_V>();
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    set_mask_norm();
    set_vector_mask(~uint64_t(0), ~uint64_t(0));
    auto viewPtr = reinterpret_cast<__ubuf__ half*>(views.GetPhyAddr());
    auto indexPtr = reinterpret_cast<__ubuf__ uint32_t*>(indices.GetPhyAddr());
    vgather(reinterpret_cast<__ubuf__ uint16_t*>(viewPtr), indexPtr,
            uint32_t(uint64_t(raw.GetPhyAddr())), uint16_t(8), uint8_t(9));
    PipeBarrier<PIPE_V>();

    const __gm__ half* cw = reinterpret_cast<const __gm__ half*>(w) + channel * 9;
    half w0 = cw[0], w1 = cw[1], w2 = cw[2];
    half w3 = cw[3], w4 = cw[4], w5 = cw[5];
    half w6 = cw[6], w7 = cw[7], w8 = cw[8];
    float biasValue = 0.0f;
    if constexpr (Bias) {
        biasValue = reinterpret_cast<const __gm__ float*>(b)[channel];
    }

    auto a0 = reinterpret_cast<__ubuf__ float*>(acc0.GetPhyAddr());
    auto a1 = reinterpret_cast<__ubuf__ float*>(acc1.GetPhyAddr());
    auto a2 = reinterpret_cast<__ubuf__ float*>(acc2.GetPhyAddr());
    set_mask_count();
    set_vector_mask(0, uint64_t(View));
    vaxpy(a0, viewPtr + 0 * View, w0, 1, 1, 1, 8, 4);
    vaxpy(a1, viewPtr + 3 * View, w3, 1, 1, 1, 8, 4);
    vaxpy(a2, viewPtr + 6 * View, w6, 1, 1, 1, 8, 4);
    PipeBarrier<PIPE_V>();
    vaxpy(a0, viewPtr + 1 * View, w1, 1, 1, 1, 8, 4);
    vaxpy(a1, viewPtr + 4 * View, w4, 1, 1, 1, 8, 4);
    vaxpy(a2, viewPtr + 7 * View, w7, 1, 1, 1, 8, 4);
    PipeBarrier<PIPE_V>();
    vaxpy(a0, viewPtr + 2 * View, w2, 1, 1, 1, 8, 4);
    vaxpy(a1, viewPtr + 5 * View, w5, 1, 1, 1, 8, 4);
    vaxpy(a2, viewPtr + 8 * View, w8, 1, 1, 1, 8, 4);
    PipeBarrier<PIPE_V>();
    vadd(a0, a0, a1, 1, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();
    vadd(a0, a0, a2, 1, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();
    if constexpr (Bias) {
        vadds(a0, a0, biasValue, 1, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
    }
    vconv_f322f16r(reinterpret_cast<__ubuf__ half*>(result.GetPhyAddr()), a0, 1, 1, 1, 4, 8);
    NsDepthwiseConv2D::Sync<HardEvent::V_MTE3>();
    const DataCopyExtParams copyOut{1, count * 2, 0, 0, 0};
    DataCopyPad(output[channel * count], result, copyOut);
    DataCopyPad(output[(channels + channel) * count], result[PlanePitch], copyOut);
    NsDepthwiseConv2D::Sync<HardEvent::MTE3_V>();
    ResetMask();
    SetMaskNorm();
}

template<int PairLog, bool Bias>
__aicore__ inline void DwFixedDensePair(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y)
{
    using namespace AscendC;
    constexpr int Width = 32, Height = 32, Dilation = 2;
    constexpr int Plane = Width * Height;
    constexpr int Halo = Dilation * Width;        // 64 halfs (2 rows)
    constexpr int Gap = 2 * Halo;                 // 128 halfs (4 rows)
    constexpr int Batches = (PairLog == 1) ? 4 : 2;
    constexpr int Span = Batches * Plane + (Batches - 1) * Gap;
    constexpr uint8_t SpanRep = uint8_t(Span / 64); // 70 (Quad) or 34 (Pair)
    constexpr uint8_t EdgeRep = uint8_t(((Span / Width) + 7) / 8); // 18 or 9
    constexpr uint8_t R0 = uint8_t((SpanRep + 3) / 4);
    constexpr uint8_t R1 = uint8_t((SpanRep + 2) / 4);
    constexpr uint8_t R2 = uint8_t((SpanRep + 1) / 4);
    constexpr uint8_t R3 = uint8_t(SpanRep / 4);

    const uint32_t worker = GetBlockIdx();
    uint32_t channel = 0, channels = 0, planeIndex = 0;
    if constexpr (PairLog == 1) {
        channel = worker;
        channels = GetBlockNum();
        planeIndex = channel;
    } else {
        channel = worker >> PairLog;
        channels = GetBlockNum() >> PairLog;
        const uint32_t batchPair = worker & ((1u << PairLog) - 1u);
        planeIndex = 2u * batchPair * channels + channel;
    }
    const uint16_t sourceGapBlocks = uint16_t((channels - 1u) * (Plane / 16u));
    const uint32_t sourceGapBytes  = uint32_t((channels - 1u) * Plane * 2u);

    // v95 C06 (b=16): wUb/bUb FIRST in Slab 2 + 1-rep vand-doubled 0%-conflict leftMask/rightMask (with baked gaps!) + pipelined center->left->right
    constexpr uint8_t SpanRep16 = uint8_t(Span / 128); // 35 (Quad) or 17 (Pair)
    auto* centerPtr = reinterpret_cast<__ubuf__ half*>(256ULL);    // Slab 0, %512==256 (9728B)
    auto* leftPtr   = reinterpret_cast<__ubuf__ half*>(9984ULL);   // Slab 0, %512==256 -> +Halo = %512==384
    auto* rightRaw  = reinterpret_cast<__ubuf__ half*>(19680ULL);
    auto* rightPtr  = rightRaw + 16;                               // Slab 0, 19712 (%512==256) -> +Halo = %512==384
    auto* outPtr    = reinterpret_cast<__ubuf__ half*>(33024ULL);  // %512==256 (9216B, ends 42240)
    auto* acc1      = reinterpret_cast<__ubuf__ float*>(65664ULL); // Slab 1, %512==128 (r=1,5,..)
    auto* acc3      = reinterpret_cast<__ubuf__ float*>(65920ULL); // Slab 1, %512==384 (r=3,7,..)
    auto* b1        = reinterpret_cast<__ubuf__ float*>(75136ULL); // Slab 1, %512==384 (d=2, r=1,5,..)
    auto* b3        = reinterpret_cast<__ubuf__ float*>(74880ULL); // Slab 1, %512==128 (d=2, r=3,7,..)
    auto* acc0      = reinterpret_cast<__ubuf__ float*>(131072ULL);// Slab 2, %512==0   (r=0,4,..)
    auto* acc2      = reinterpret_cast<__ubuf__ float*>(131328ULL);// Slab 2, %512==256 (r=2,6,..)
    auto* b0        = reinterpret_cast<__ubuf__ float*>(140544ULL);// Slab 2, %512==256 (d=2, r=0,4,..)
    auto* b2        = reinterpret_cast<__ubuf__ float*>(140288ULL);// Slab 2, %512==0   (d=2, r=2,6,..)
    auto* wUb       = reinterpret_cast<__ubuf__ half*>(150016ULL); // Slab 2, <= 64B (disjoint from Slab 0 MTE2!)
    auto* bUb       = reinterpret_cast<__ubuf__ float*>(150144ULL);// Slab 2, <= 64B
    auto* leftMask  = reinterpret_cast<__ubuf__ uint16_t*>(151680ULL); // Slab 2, %512==128 (|384-128|=256, 8960B, ends 160640)
    auto* rightMask = reinterpret_cast<__ubuf__ uint16_t*>(160896ULL); // Slab 2, %512==128 (|384-128|=256, 8960B, ends 169856)

    auto* xGm = reinterpret_cast<__gm__ half*>(x) + int64_t(planeIndex) * Plane;
    auto* yGm = reinterpret_cast<__gm__ half*>(y) + int64_t(planeIndex) * Plane;
    int wLead = 0, bLead = 0;
    uint8_t wBrcbReps = 2, bBlk = 1;

    set_mov_pad_val(uint64_t(0));
    DwLoadF16SliceToUb(wUb, w, int(channel) * 9, 9, int(channels) * 9, wLead, wBrcbReps);
    if constexpr (Bias) {
        DwLoadF32SliceToUb(bUb, b, int(channel), 1, int(channels), bLead, bBlk);
    }
    SetFlag<HardEvent::MTE2_S>(EVENT_ID3);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(centerPtr + Halo),
                    reinterpret_cast<__gm__ void*>(xGm),
                    0, uint16_t(Batches), uint16_t(Plane / 16), sourceGapBlocks, uint16_t(Gap / 16));
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    copy_gm_to_ubuf_align_b16(leftPtr + Halo, xGm, 0, uint16_t(Batches), uint32_t(Plane * 2),
                              uint8_t(2), uint8_t(14), sourceGapBytes, uint32_t(Gap / 16 - 1));
    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
    copy_gm_to_ubuf_align_b16(rightRaw + Halo, xGm, 0, uint16_t(Batches), uint32_t(Plane * 2),
                              uint8_t(14), uint8_t(2), sourceGapBytes, uint32_t(Gap / 16 - 1));
    SetFlag<HardEvent::MTE2_V>(EVENT_ID4);

    // Zero centerPtr guards/gaps + b0..3 + build leftMask/rightMask (with baked gaps!) free during MTE2 flight!
    set_mask_count();
    set_vector_mask(0, uint64_t(Halo));
    vector_dup(centerPtr, half(0), 1, 1, 1, 8, 0);
    vector_dup(centerPtr + Halo + Span, half(0), 1, 1, 1, 8, 0);
    set_vector_mask(0, uint64_t(Gap));
    #pragma unroll
    for (int g = 0; g < Batches - 1; ++g) {
        const int gOff = Halo + g * (Plane + Gap) + Plane;
        vector_dup(centerPtr + gOff, half(0), 1, 1, 1, 8, 0);
    }
    set_mask_norm();
    set_vector_mask(uint64_t(-1), uint64_t(-1));
    vector_dup(leftMask,  uint16_t(0xFFFFu), uint8_t(1), 1, 1, 8, 0);
    vector_dup(rightMask, uint16_t(0xFFFFu), uint8_t(1), 1, 1, 8, 0);
    set_vector_mask(0, ~uint64_t(0));
    vector_dup(b2, 0.0f, uint8_t(R0 * 2), 1, 1, 8, 0);
    vector_dup(b3, 0.0f, uint8_t(R1 * 2), 1, 1, 8, 0);
    PipeBarrier<PIPE_V>();
    set_vector_mask(uint64_t(0x0000000300000003ULL), uint64_t(0x0000000300000003ULL));
    vector_dup(leftMask, uint16_t(0), uint8_t(1), 1, 1, 8, 0);
    set_vector_mask(uint64_t(0xC0000000C0000000ULL), uint64_t(0xC0000000C0000000ULL));
    vector_dup(rightMask, uint16_t(0), uint8_t(1), 1, 1, 8, 0);
    PipeBarrier<PIPE_V>();
    set_vector_mask(uint64_t(-1), uint64_t(-1));
    vand(leftMask + 128,  leftMask,  leftMask,  uint8_t(1), 1, 1, 1, 8, 8, 8);
    vand(rightMask + 128, rightMask, rightMask, uint8_t(1), 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();
    vand(leftMask + 256,  leftMask,  leftMask,  uint8_t(2), 1, 1, 1, 8, 8, 8);
    vand(rightMask + 256, rightMask, rightMask, uint8_t(2), 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();
    vand(leftMask + 512,  leftMask,  leftMask,  uint8_t(4), 1, 1, 1, 8, 8, 8);
    vand(rightMask + 512, rightMask, rightMask, uint8_t(4), 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();
    vand(leftMask + 1024,  leftMask,  leftMask,  uint8_t(8), 1, 1, 1, 8, 8, 8);
    vand(rightMask + 1024, rightMask, rightMask, uint8_t(8), 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();
    if constexpr (SpanRep16 == 35) {
        vand(leftMask + 2048,  leftMask,  leftMask,  uint8_t(16), 1, 1, 1, 8, 8, 8);
        vand(rightMask + 2048, rightMask, rightMask, uint8_t(16), 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vand(leftMask + 4096,  leftMask,  leftMask,  uint8_t(3), 1, 1, 1, 8, 8, 8);
        vand(rightMask + 4096, rightMask, rightMask, uint8_t(3), 1, 1, 1, 8, 8, 8);
    } else {
        vand(leftMask + 2048,  leftMask,  leftMask,  uint8_t(SpanRep16 - 16), 1, 1, 1, 8, 8, 8);
        vand(rightMask + 2048, rightMask, rightMask, uint8_t(SpanRep16 - 16), 1, 1, 1, 8, 8, 8);
    }
    PipeBarrier<PIPE_V>();
    #pragma unroll
    for (int g = 0; g < Batches - 1; ++g) {
        const int gOff = g * (Plane + Gap) + Plane;
        vector_dup(leftMask  + gOff, uint16_t(0), uint8_t(1), 1, 1, 8, 0);
        vector_dup(rightMask + gOff, uint16_t(0), uint8_t(1), 1, 1, 8, 0);
    }

    WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
    const auto* cw = wUb + wLead;
    half w0 = cw[0], w1 = cw[1], w2 = cw[2];
    half w3 = cw[3], w4 = cw[4], w5 = cw[5];
    half w6 = cw[6], w7 = cw[7], w8 = cw[8];
    float bv = 0.0f;
    if constexpr (Bias) bv = float(bUb[bLead]);
    set_vector_mask(0, ~uint64_t(0));
    vector_dup(acc0, bv, uint8_t(R0 + R2), 1, 1, 8, 0);
    vector_dup(acc1, bv, uint8_t(R1 + R3), 1, 1, 8, 0);
    PipeBarrier<PIPE_V>();

    #define DW_C06_3ROW(baseP, wa, wb, wc) do { \
        set_vector_mask(0, ~uint64_t(0)); \
        vaxpy(acc0, (baseP) + 0 * Halo + 0 * 64, (wa), R0, 1, 1, 16, 16); \
        vaxpy(acc1, (baseP) + 0 * Halo + 1 * 64, (wa), R1, 1, 1, 16, 16); \
        vaxpy(acc2, (baseP) + 0 * Halo + 2 * 64, (wa), R2, 1, 1, 16, 16); \
        vaxpy(acc3, (baseP) + 0 * Halo + 3 * 64, (wa), R3, 1, 1, 16, 16); \
        vaxpy(b0,   (baseP) + 2 * Halo + 0 * 64, (wc), R0, 1, 1, 16, 16); \
        vaxpy(b1,   (baseP) + 2 * Halo + 1 * 64, (wc), R1, 1, 1, 16, 16); \
        vaxpy(b2,   (baseP) + 2 * Halo + 2 * 64, (wc), R2, 1, 1, 16, 16); \
        vaxpy(b3,   (baseP) + 2 * Halo + 3 * 64, (wc), R3, 1, 1, 16, 16); \
        PipeBarrier<PIPE_V>(); \
        vaxpy(acc0, (baseP) + 1 * Halo + 0 * 64, (wb), R0, 1, 1, 16, 16); \
        vaxpy(acc1, (baseP) + 1 * Halo + 1 * 64, (wb), R1, 1, 1, 16, 16); \
        vaxpy(acc2, (baseP) + 1 * Halo + 2 * 64, (wb), R2, 1, 1, 16, 16); \
        vaxpy(acc3, (baseP) + 1 * Halo + 3 * 64, (wb), R3, 1, 1, 16, 16); \
    } while (0)

    // Stage 1: Center (overlaps left+right MTE2!)
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    DW_C06_3ROW(centerPtr, w1, w4, w7);

    // Stage 2: Left
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
    set_mask_count();
    set_vector_mask(0, uint64_t(Halo));
    vector_dup(leftPtr, half(0), 1, 1, 1, 8, 0);
    vector_dup(leftPtr + Halo + Span, half(0), 1, 1, 1, 8, 0);
    set_mask_norm();
    set_vector_mask(uint64_t(-1), uint64_t(-1));
    vand(reinterpret_cast<__ubuf__ uint16_t*>(leftPtr + Halo),
         reinterpret_cast<__ubuf__ uint16_t*>(leftPtr + Halo),
         leftMask, SpanRep16, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();
    DW_C06_3ROW(leftPtr, w0, w3, w6);

    // Stage 3: Right
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
    set_mask_count();
    set_vector_mask(0, uint64_t(Halo));
    vector_dup(rightPtr, half(0), 1, 1, 1, 8, 0);
    vector_dup(rightPtr + Halo + Span, half(0), 1, 1, 1, 8, 0);
    set_mask_norm();
    set_vector_mask(uint64_t(-1), uint64_t(-1));
    vand(reinterpret_cast<__ubuf__ uint16_t*>(rightPtr + Halo),
         reinterpret_cast<__ubuf__ uint16_t*>(rightPtr + Halo),
         rightMask, SpanRep16, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();
    DW_C06_3ROW(rightPtr, w2, w5, w8);
    PipeBarrier<PIPE_V>();

    set_vector_mask(0, ~uint64_t(0));
    vadd(acc0, acc0, b0, R0, 1, 1, 1, 16, 16, 16);
    vadd(acc1, acc1, b1, R1, 1, 1, 1, 16, 16, 16);
    vadd(acc2, acc2, b2, R2, 1, 1, 1, 16, 16, 16);
    vadd(acc3, acc3, b3, R3, 1, 1, 1, 16, 16, 16);
    PipeBarrier<PIPE_V>();
    vconv_f322f16r(outPtr + 0 * 64, acc0, R0, 1, 1, 16, 16);
    vconv_f322f16r(outPtr + 1 * 64, acc1, R1, 1, 1, 16, 16);
    vconv_f322f16r(outPtr + 2 * 64, acc2, R2, 1, 1, 16, 16);
    vconv_f322f16r(outPtr + 3 * 64, acc3, R3, 1, 1, 16, 16);
    #undef DW_C06_3ROW
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(yGm),
                    reinterpret_cast<__ubuf__ void*>(outPtr),
                    0, uint16_t(Batches), uint16_t(Plane / 16), uint16_t(Gap / 16), sourceGapBlocks);
    set_mask_norm();
    set_vector_mask(uint64_t(-1), uint64_t(-1));
}

template<int BatchLog, bool Bias>
__aicore__ inline void DwBitViewsHalf(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR tiling)
{
    using namespace AscendC;
    // v108 C04 (b=12): 2-MTE2 only (raw + mask) + direct scalar wGm/bGm during MTE2 flight + 3-Acc vaxpy!
    // ZERO align_b32(4B), ZERO vbrcb, ZERO vmla, ZERO extra bias vadd, AND BD=12 wakes DVFS turbo by Launch #5!
    constexpr int View = 256;
    const uint32_t block = GetBlockIdx();
    const uint32_t channel = block >> BatchLog;
    const uint32_t channels = GetBlockNum() >> BatchLog;
    const uint32_t nc = (block & ((1u << BatchLog) - 1u)) * channels + channel;

    const uint32_t slot = (block < 40u) ? block : 0u;
    const uint32_t geometry = *reinterpret_cast<const __gm__ uint32_t*>(
        tiling + 64 + sizeof(DwHeader) + (160u + slot * 32u) * 4u);
    const uint32_t inputElements = uint16_t(geometry);
    const uint32_t outputElements = uint16_t(geometry >> 16);
    const uint32_t maskWords = ((inputElements + 255u) >> 8) << 3;
    const uint8_t outRep = uint8_t((outputElements + 63u) >> 6);

    auto* rawPtr    = reinterpret_cast<__ubuf__ half*>(0ULL);        // <= 1024 B (%512==0)
    auto* maskPtr   = reinterpret_cast<__ubuf__ uint32_t*>(2048ULL); // <= 1152 B (%512==0)
    auto* resultPtr = reinterpret_cast<__ubuf__ half*>(33024ULL);    // %512==256
    auto* a1        = reinterpret_cast<__ubuf__ float*>(36864ULL);   // Slab 0, %512==0 (+256B opp of views!)
    auto* views     = reinterpret_cast<__ubuf__ uint16_t*>(65792ULL);// Slab 1, %512==256
    auto* viewHalf  = reinterpret_cast<__ubuf__ half*>(65792ULL);
    auto* a0        = reinterpret_cast<__ubuf__ float*>(131072ULL);  // Slab 2, %512==0 (+256B opp of views!)
    auto* a2        = reinterpret_cast<__ubuf__ float*>(135168ULL);  // Slab 2, %512==0 (+256B opp of views!)

    auto* xGm = reinterpret_cast<__gm__ half*>(x) + static_cast<int64_t>(nc) * inputElements;
    auto* yGm = reinterpret_cast<__gm__ half*>(y) + static_cast<int64_t>(nc) * outputElements;
    auto* maskGm = reinterpret_cast<__gm__ uint32_t*>(
        tiling + 64 + sizeof(DwHeader) + (1536u + (block & 15u) * 144u) * 4u);
    const auto* wGm = reinterpret_cast<const __gm__ half*>(w) + int64_t(channel) * 9;

    set_mov_pad_val(uint64_t(0));
    copy_gm_to_ubuf_align_b16(rawPtr, xGm, 0, uint16_t(1), uint32_t(2u * inputElements),
                              uint8_t(0), uint8_t((-inputElements) & 15u), uint32_t(0), uint32_t(0));
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(maskPtr),
                    reinterpret_cast<__gm__ void*>(maskGm),
                    0, uint16_t(1), uint16_t((9u * maskWords) >> 3), uint16_t(0), uint16_t(0));
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    set_mask_norm();
    set_vector_mask(0, ~uint64_t(0));
    vector_dup(a0, 0.0f, outRep, 1, 1, 8, 0);
    vector_dup(a2, 0.0f, outRep, 1, 1, 8, 0);
    half w0 = wGm[0], w1 = wGm[1], w2 = wGm[2];
    half w3 = wGm[3], w4 = wGm[4], w5 = wGm[5];
    half w6 = wGm[6], w7 = wGm[7], w8 = wGm[8];
    float bv = 0.0f;
    if constexpr (Bias) bv = reinterpret_cast<const __gm__ float*>(b)[channel];
    vector_dup(a1, bv, outRep, 1, 1, 8, 0);

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    auto* source = reinterpret_cast<__ubuf__ uint16_t*>(rawPtr);
    auto* bitset = reinterpret_cast<__ubuf__ uint16_t*>(maskPtr);
    set_mask_count();
    set_vector_mask(0, uint64_t(inputElements));
    #pragma unroll
    for (int tap = 0; tap < 9; ++tap) {
        vreducev2(views + tap * View, source, bitset + 2u * tap * maskWords,
                  uint8_t(1), uint8_t(1), uint8_t(0), uint16_t(8), uint16_t(0));
    }
    PipeBarrier<PIPE_V>();

    set_mask_norm();
    set_vector_mask(0, ~uint64_t(0));
    vaxpy(a0, viewHalf + 0 * View, w0, outRep, 1, 1, 8, 4);
    vaxpy(a1, viewHalf + 3 * View, w3, outRep, 1, 1, 8, 4);
    vaxpy(a2, viewHalf + 6 * View, w6, outRep, 1, 1, 8, 4);
    PipeBarrier<PIPE_V>();
    vaxpy(a0, viewHalf + 1 * View, w1, outRep, 1, 1, 8, 4);
    vaxpy(a1, viewHalf + 4 * View, w4, outRep, 1, 1, 8, 4);
    vaxpy(a2, viewHalf + 7 * View, w7, outRep, 1, 1, 8, 4);
    PipeBarrier<PIPE_V>();
    vaxpy(a0, viewHalf + 2 * View, w2, outRep, 1, 1, 8, 4);
    vaxpy(a1, viewHalf + 5 * View, w5, outRep, 1, 1, 8, 4);
    vaxpy(a2, viewHalf + 8 * View, w8, outRep, 1, 1, 8, 4);
    PipeBarrier<PIPE_V>();
    vadd(a1, a1, a0, outRep, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();
    vadd(a1, a1, a2, outRep, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();
    vconv_f322f16r(resultPtr, a1, outRep, 1, 1, 4, 8);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm_align_b16(yGm, resultPtr, 0, uint16_t(1), uint32_t(2u * outputElements),
                              uint8_t(0), uint8_t(0), uint32_t(0), uint32_t(0));
    set_mask_norm();
    set_vector_mask(uint64_t(-1), uint64_t(-1));
}

namespace DwStridePair {
inline constexpr int Width = 64;
inline constexpr int Plane = Width * Width;
inline constexpr int OutWidth = Width / 2;
inline constexpr int OutPlane = OutWidth * OutWidth;
inline constexpr int Guard = 8;
inline constexpr int RawGap = 2 * Width;
inline constexpr int RawLead = Guard + RawGap;
inline constexpr int RawCount = Guard + 2 * (Plane + RawGap);
inline constexpr int Rows = 2 * (OutWidth + 1);
inline constexpr int View = ((Rows + 7) / 8 * 8) * OutWidth;
inline constexpr int AccCount = (Rows - 1) * OutWidth;
inline constexpr int ShiftPrefix = 7;
inline constexpr int ShiftWords = (Rows * OutWidth + ShiftPrefix + 255) / 256 * 8;

__aicore__ inline void PrefetchAligned(
    __ubuf__ float* raw, __gm__ float* input, int64_t planeIndex, int channels, int mode)
{
    // mode: 0 = pair (2 separate 1-burst contiguous 16KB loads -> zero huge srcStride stall!),
    //       1 = single full plane, 2 = top half (32 rows), 3 = bot half (33 rows from row 31)
    if (mode == 0) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(raw + RawLead),
                        reinterpret_cast<__gm__ void*>(input + planeIndex * Plane),
                        0, uint16_t(1), uint16_t(512), uint16_t(0), uint16_t(0));
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(raw + RawLead + Plane + RawGap),
                        reinterpret_cast<__gm__ void*>(input + (planeIndex + channels) * Plane),
                        0, uint16_t(1), uint16_t(512), uint16_t(0), uint16_t(0));
    } else if (mode == 1) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(raw + RawLead),
                        reinterpret_cast<__gm__ void*>(input + planeIndex * Plane),
                        0, uint16_t(1), uint16_t(512), uint16_t(0), uint16_t(0));
    } else if (mode == 2) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(raw + RawLead),
                        reinterpret_cast<__gm__ void*>(input + planeIndex * Plane),
                        0, uint16_t(1), uint16_t(256), uint16_t(0), uint16_t(0));
    } else {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(raw + Guard + Width),
                        reinterpret_cast<__gm__ void*>(input + planeIndex * Plane + 31 * Width),
                        0, uint16_t(1), uint16_t(264), uint16_t(0), uint16_t(0));
    }
}

__aicore__ inline void PackFast(
    __ubuf__ uint32_t* evenCenter, __ubuf__ uint32_t* evenRight,
    __ubuf__ uint32_t* oddCenter,  __ubuf__ uint32_t* oddRight,
    __ubuf__ uint32_t* evenLeft,   __ubuf__ uint32_t* oddLeft,
    __ubuf__ uint32_t* src, __ubuf__ uint32_t* metadata, int packedRows)
{
    using namespace AscendC;
    set_mask_norm();
    set_vector_mask(0, ~uint64_t(0));
    vreducev2(evenCenter, src + Guard,         metadata, uint8_t(packedRows), uint8_t(1), uint8_t(1), uint16_t(16), uint16_t(0));
    vreducev2(evenRight,  src + Guard,         metadata, uint8_t(packedRows), uint8_t(1), uint8_t(2), uint16_t(16), uint16_t(0));
    vreducev2(oddCenter,  src + Guard + Width, metadata, uint8_t(packedRows), uint8_t(1), uint8_t(1), uint16_t(16), uint16_t(0));
    vreducev2(oddRight,   src + Guard + Width, metadata, uint8_t(packedRows), uint8_t(1), uint8_t(2), uint16_t(16), uint16_t(0));
    PipeBarrier<PIPE_V>();
    set_mask_count();
    set_vector_mask(0, uint64_t(packedRows * OutWidth + ShiftPrefix));
    vreducev2(evenLeft, evenRight - 8, metadata, uint8_t(1), uint8_t(1), uint8_t(0), uint16_t(8), uint16_t(0));
    vreducev2(oddLeft,  oddRight  - 8, metadata, uint8_t(1), uint8_t(1), uint8_t(0), uint16_t(8), uint16_t(0));
    PipeBarrier<PIPE_V>();
}

template<bool Bias, bool UseBatchPair>
__aicore__ inline void LoadCoeff(
    bool useUbCoeff, int localIdx, bool inSlice1, int curCh,
    const __ubuf__ float* wUb0, int wLead0, const __ubuf__ float* wUb1, int wLead1,
    const __ubuf__ float* bUb0, int bLead0, const __ubuf__ float* bUb1, int bLead1,
    const __gm__ float* wGm, const __gm__ float* bGm,
    float& w0, float& w1, float& w2, float& w3, float& w4, float& w5, float& w6, float& w7, float& w8, float& bv)
{
    if constexpr (UseBatchPair) {
        const auto* cw = wUb0 + wLead0 + localIdx * 9;
        w0 = float(cw[0]); w1 = float(cw[1]); w2 = float(cw[2]);
        w3 = float(cw[3]); w4 = float(cw[4]); w5 = float(cw[5]);
        w6 = float(cw[6]); w7 = float(cw[7]); w8 = float(cw[8]);
        if constexpr (Bias) bv = float(bUb0[bLead0 + localIdx]);
    } else if (useUbCoeff) {
        const auto* cw = inSlice1 ? (wUb1 + wLead1 + localIdx * 9) : (wUb0 + wLead0 + localIdx * 9);
        w0 = float(cw[0]); w1 = float(cw[1]); w2 = float(cw[2]);
        w3 = float(cw[3]); w4 = float(cw[4]); w5 = float(cw[5]);
        w6 = float(cw[6]); w7 = float(cw[7]); w8 = float(cw[8]);
        if constexpr (Bias) bv = inSlice1 ? float(bUb1[bLead1 + localIdx]) : float(bUb0[bLead0 + localIdx]);
    } else {
        const auto* cw = wGm + int64_t(curCh) * 9;
        w0 = cw[0]; w1 = cw[1]; w2 = cw[2];
        w3 = cw[3]; w4 = cw[4]; w5 = cw[5];
        w6 = cw[6]; w7 = cw[7]; w8 = cw[8];
        if constexpr (Bias) bv = float(bGm[curCh]);
    }
}

template<bool Bias, bool SplitTail, int FixedChannels = 0, int FixedOwners = 1>
__aicore__ inline void Run(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR tiling)
{
    using namespace AscendC;
    uint64_t packet = 0;
    if constexpr (FixedChannels == 0) packet = *reinterpret_cast<const __gm__ uint64_t*>(tiling);
    const int channels = FixedChannels != 0 ? FixedChannels : uint16_t(packet);
    const int owners = FixedChannels != 0 ? FixedOwners : int(GetBlockNum());
    const int rawBlk = GetBlockIdx();

    // v107a Unified C09 & C13 (b=40): 0%-BG/0%-bank UB layout + direct vector_dup col0 clear (zero col0Mask/vand)
    // + asymmetric slow-band trim (-1 plane on b03..10, +1 plane on 8 fast wave-1 cores) for non-paired 40-core workloads
    constexpr bool UseBatchPair = (FixedChannels >= FixedOwners) && (FixedOwners > 0) &&
        ((FixedChannels / FixedOwners) + ((FixedChannels % FixedOwners) > 0 ? 1 : 0) <= 60) &&
        (2 * ((FixedChannels / FixedOwners) + ((FixedChannels % FixedOwners) > 0 ? 1 : 0)) ==
         (2 * FixedChannels + FixedOwners - 1) / FixedOwners);

    const int block = (owners == 40) ? DwMapCore40(rawBlk) : rawBlk;
    const int chBase = channels / owners;
    const int chExtra = channels % owners;
    const int myCh = chBase + (block < chExtra ? 1 : 0);
    const int cStartCh = block * chBase + (block < chExtra ? block : chExtra);

    const int totalGlobalPlanes = 2 * channels;
    const int basePlanes = totalGlobalPlanes / owners;
    const int extraPlanes = totalGlobalPlanes % owners;
    const int startPlane = block * basePlanes + (block < extraPlanes ? block : extraPlanes);
    const int seqPlanes = basePlanes + (block < extraPlanes ? 1 : 0);

    const int myPlanes = UseBatchPair ? (2 * myCh) : seqPlanes;
    if (myPlanes <= 0) return;

    const int chPhase = DwBankPhase(block, myCh);
    const int planePhase = DwBankPhase(block, seqPlanes);
    const int batchFirst = rawBlk & 1;
    const int64_t baseA = int64_t(batchFirst) * channels + cStartCh;
    const int64_t baseB = int64_t(batchFirst ^ 1) * channels + cStartCh;

    const int endPlane = startPlane + seqPlanes;
    const bool useUbCoeff = UseBatchPair || ((seqPlanes <= 60) && (seqPlanes <= channels));
    int c0 = 0, len0 = 0, len1 = 0;
    if constexpr (UseBatchPair) {
        c0 = cStartCh; len0 = myCh; len1 = 0;
    } else if (startPlane < channels && endPlane > channels) {
        c0 = startPlane; len0 = channels - startPlane; len1 = endPlane - channels;
    } else {
        c0 = (startPlane >= channels) ? (startPlane - channels) : startPlane;
        len0 = seqPlanes; len1 = 0;
    }

    // 3-Slab UB layout: raw0/raw1 at 0/17920 (+72f=%512==288 avoids Slab-0 BG1 MTE2/V lockstep stall with oddLeft!)
    auto* raw0Ptr    = reinterpret_cast<__ubuf__ float*>(0ULL);         // Slab 0, ends 16672
    auto* raw1Ptr    = reinterpret_cast<__ubuf__ float*>(17920ULL);     // Slab 0, ends 34592
    auto* maskU32    = reinterpret_cast<__ubuf__ uint32_t*>(35328ULL);  // Slab 0, %512==0 (256B)
    auto* maskEven   = reinterpret_cast<__ubuf__ uint32_t*>(35584ULL);  // Slab 0, %512==256 (256B)
    auto* oddLeft    = reinterpret_cast<__ubuf__ float*>(45824ULL);     // Slab 0, %512==256 (BG1, +32f=%512==384)
    auto* evenLeft   = reinterpret_cast<__ubuf__ float*>(51200ULL);     // Slab 0, %512==0   (BG0)
    auto* oddCenter  = reinterpret_cast<__ubuf__ float*>(65792ULL);     // Slab 1, %512==256 (BG1, != raw+8 BG0!)
    auto* oddRight   = reinterpret_cast<__ubuf__ float*>(70912ULL);     // Slab 1, %512==256 (BG1, != raw+8 BG0!)
    auto* evenCenter = reinterpret_cast<__ubuf__ float*>(76288ULL);     // Slab 1, %512==0   (BG0, != raw+72 BG1!)
    auto* evenRight  = reinterpret_cast<__ubuf__ float*>(81408ULL);     // Slab 1, %512==0   (BG0, != raw+72 BG1!)
    auto* col0Mask   = reinterpret_cast<__ubuf__ uint32_t*>(87040ULL);  // Slab 1, %512==0   (BG0, != oddLeft BG1; +64f=BG1 != evenLeft BG0!)
    auto* accAux     = reinterpret_cast<__ubuf__ float*>(92288ULL);     // Slab 1, %512==128 (+256B opp of odd*+32 %512==384!)
    auto* acc0       = reinterpret_cast<__ubuf__ float*>(131072ULL);    // Slab 2, %512==0   (BG0, != odd* BG1 & != acc2 BG1!)
    auto* acc1       = reinterpret_cast<__ubuf__ float*>(135168ULL);    // Slab 2, %512==0   (BG0)
    auto* acc2       = reinterpret_cast<__ubuf__ float*>(139520ULL);    // Slab 2, %512==256 (BG1, != even* BG0 & != acc0/1 BG0!)
    auto* wUb0       = reinterpret_cast<__ubuf__ float*>(144384ULL);    // Slab 2, 2304B
    auto* wUb1       = reinterpret_cast<__ubuf__ float*>(146688ULL);    // Slab 2, 2304B
    auto* bUb0       = reinterpret_cast<__ubuf__ float*>(148992ULL);    // Slab 2, 512B
    auto* bUb1       = reinterpret_cast<__ubuf__ float*>(149504ULL);    // Slab 2, 512B

    auto* xGm = reinterpret_cast<__gm__ float*>(x);
    auto* yGm = reinterpret_cast<__gm__ float*>(y);
    auto* wGm = reinterpret_cast<const __gm__ float*>(w);
    auto* bGm = reinterpret_cast<const __gm__ float*>(b);

    int wLead0 = 0, wLead1 = 0, bLead0 = 0, bLead1 = 0;
    uint8_t wBlk0 = 0, wBlk1 = 0, bBlk0 = 0, bBlk1 = 0;

    // v107j: Issue p0 FIRST at Cycle 0 before wUb/bUb so PIPE_V unblocks immediately without MTE2 cold-head blocking!
    const int64_t p0 = UseBatchPair ? (baseA + chPhase) : int64_t(startPlane + planePhase);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(raw0Ptr + 72),
                    reinterpret_cast<__gm__ void*>(xGm + p0 * Plane),
                    0, uint16_t(1), uint16_t(512), uint16_t(0), uint16_t(0));
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if (useUbCoeff) {
        DwLoadF32SliceToUb(wUb0, w, c0 * 9, len0 * 9, channels * 9, wLead0, wBlk0);
        if constexpr (Bias) {
            DwLoadF32SliceToUb(bUb0, b, c0, len0, channels, bLead0, bBlk0);
        }
        if constexpr (!UseBatchPair) {
            if (len1 > 0) {
                DwLoadF32SliceToUb(wUb1, w, 0, len1 * 9, channels * 9, wLead1, wBlk1);
                if constexpr (Bias) {
                    DwLoadF32SliceToUb(bUb1, b, 0, len1, channels, bLead1, bBlk1);
                }
            }
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID3);
    }
    if constexpr (!UseBatchPair) {
        if (myPlanes > 1) {
            int kNext = 1 + planePhase;
            if (kNext >= seqPlanes) kNext -= seqPlanes;
            const int64_t p1 = int64_t(startPlane + kNext);
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(raw1Ptr + 72),
                            reinterpret_cast<__gm__ void*>(xGm + p1 * Plane),
                            0, uint16_t(1), uint16_t(512), uint16_t(0), uint16_t(0));
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }
    }

    const uint32_t patAll = ~uint32_t(0);
    const uint32_t shiftFirst = (~uint32_t(0)) << ShiftPrefix;
    set_mask_norm();
    set_vector_mask(0, ~uint64_t(0));
    vector_dup(raw0Ptr, 0.0f, uint8_t(1), 1, 1, 8, 0);
    if (myPlanes > 1) vector_dup(raw1Ptr, 0.0f, uint8_t(1), 1, 1, 8, 0);
    vector_dup(maskU32,  patAll, uint8_t(1), 1, 1, 8, 0);
    vector_dup(maskEven, patAll, uint8_t(1), 1, 1, 8, 0);
    vector_dup(col0Mask, patAll, uint8_t(17), 1, 1, 8, 0);
    set_vector_mask(0, uint64_t(0xFFULL));
    vector_dup(raw0Ptr + 64, 0.0f, uint8_t(1), 1, 1, 8, 0);
    if (myPlanes > 1) vector_dup(raw1Ptr + 64, 0.0f, uint8_t(1), 1, 1, 8, 0);
    vector_dup(evenRight - 8, 0.0f, uint8_t(1), 1, 1, 8, 0);
    vector_dup(oddRight  - 8, 0.0f, uint8_t(1), 1, 1, 8, 0);
    PipeBarrier<PIPE_V>();
    set_vector_mask(0, uint64_t(1));
    vector_dup(maskU32,  shiftFirst, uint8_t(1), 1, 1, 8, 0);
    vector_dup(maskEven, shiftFirst, uint8_t(1), 1, 1, 8, 0);
    set_vector_mask(0, uint64_t(1ULL | (1ULL << 32)));
    vector_dup(col0Mask, uint32_t(0), uint8_t(17), 1, 1, 8, 0);
    PipeBarrier<PIPE_V>();

    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f;
    float w3 = 0.0f, w4 = 0.0f, w5 = 0.0f;
    float w6 = 0.0f, w7 = 0.0f, w8 = 0.0f;
    float bv = 0.0f;

    for (int iter = 0; iter < myPlanes; ++iter) {
        const bool slot = (iter & 1) != 0;
        int localIdx = 0;
        bool inSlice1 = false;
        int64_t pIdx = 0;
        int curCh = 0;
        if constexpr (UseBatchPair) {
            const bool secondHalf = (iter >= myCh);
            int cLoc = (secondHalf ? (iter - myCh) : iter) + chPhase;
            if (cLoc >= myCh) cLoc -= myCh;
            localIdx = cLoc;
            pIdx = (secondHalf ? baseB : baseA) + cLoc;
        } else {
            int kOff = iter + planePhase;
            if (kOff >= seqPlanes) kOff -= seqPlanes;
            inSlice1 = (kOff >= len0);
            localIdx = inSlice1 ? (kOff - len0) : kOff;
            pIdx = int64_t(startPlane + kOff);
            curCh = (pIdx >= channels) ? int(pIdx - channels) : int(pIdx);
        }
        auto* rawPtr = slot ? raw1Ptr : raw0Ptr;
        auto* acc = slot ? acc1 : acc0;

        if constexpr (UseBatchPair) {
            if (iter + 1 < myPlanes) {
                if (iter > 0) {
                    if (slot) WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                    else WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                }
                const int kn = iter + 1;
                const bool nextSecond = (kn >= myCh);
                int cNext = (nextSecond ? (kn - myCh) : kn) + chPhase;
                if (cNext >= myCh) cNext -= myCh;
                const int64_t pNext = (nextSecond ? baseB : baseA) + cNext;
                auto* nextRaw = slot ? raw0Ptr : raw1Ptr;
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(nextRaw + 72),
                                reinterpret_cast<__gm__ void*>(xGm + pNext * Plane),
                                0, uint16_t(1), uint16_t(512), uint16_t(0), uint16_t(0));
                if (slot) SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                else SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }
        }

        // v106a: on iter > 0, wUb0/bUb0 are already in UB -> overlap coeff loads + bias dup with MTE2_V!
        // On iter == 0, defer WaitFlag<MTE2_S>(EV3) until after vreducev2+vand to eliminate T=0 MTE2_S starvation!
        if (iter > 0) {
            if (iter >= 2) {
                if (slot) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            }
            LoadCoeff<Bias, UseBatchPair>(useUbCoeff, localIdx, inSlice1, curCh,
                                          wUb0, wLead0, wUb1, wLead1, bUb0, bLead0, bUb1, bLead1,
                                          wGm, bGm, w0, w1, w2, w3, w4, w5, w6, w7, w8, bv);
            if constexpr (Bias) {
                set_mask_norm();
                set_vector_mask(0, ~uint64_t(0));
                vector_dup(acc, bv, uint8_t(16), 1, 1, 8, 0);
            }
        }

        if (slot) WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        else WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        auto* rawU32 = reinterpret_cast<__ubuf__ uint32_t*>(rawPtr);
        set_mask_norm();
        set_vector_mask(0, ~uint64_t(0));
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(oddCenter),  rawU32 + 8,  maskU32,  uint8_t(33), 1, 1, 16, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(oddRight),   rawU32 + 8,  maskU32,  uint8_t(33), 1, 2, 16, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(evenCenter), rawU32 + 72, maskEven, uint8_t(32), 1, 1, 16, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(evenRight),  rawU32 + 72, maskEven, uint8_t(32), 1, 2, 16, 0);
        PipeBarrier<PIPE_V>();
        if constexpr (UseBatchPair) {
            if (slot) SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
            else SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        } else if (iter + 2 < myPlanes) {
            int kNext = (iter + 2) + planePhase;
            if (kNext >= seqPlanes) kNext -= seqPlanes;
            const int64_t pNext = int64_t(startPlane + kNext);
            if (slot) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(raw1Ptr + 72),
                                reinterpret_cast<__gm__ void*>(xGm + pNext * Plane),
                                0, uint16_t(1), uint16_t(512), uint16_t(0), uint16_t(0));
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            } else {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(raw0Ptr + 72),
                                reinterpret_cast<__gm__ void*>(xGm + pNext * Plane),
                                0, uint16_t(1), uint16_t(512), uint16_t(0), uint16_t(0));
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }
        }

        set_mask_count();
        set_vector_mask(0, uint64_t(33 * OutWidth + ShiftPrefix));
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(oddLeft),  reinterpret_cast<__ubuf__ uint32_t*>(oddRight  - 8), maskU32,  1, 1, 0, 8, 0);
        set_vector_mask(0, uint64_t(32 * OutWidth + ShiftPrefix));
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(evenLeft), reinterpret_cast<__ubuf__ uint32_t*>(evenRight - 8), maskEven, 1, 1, 0, 8, 0);
        PipeBarrier<PIPE_V>();

        set_mask_norm();
        set_vector_mask(uint64_t(-1), uint64_t(-1));
        vand(reinterpret_cast<__ubuf__ uint16_t*>(oddLeft),
             reinterpret_cast<__ubuf__ uint16_t*>(oddLeft),
             reinterpret_cast<__ubuf__ uint16_t*>(col0Mask), uint8_t(17), 1, 1, 1, 8, 8, 8);
        vand(reinterpret_cast<__ubuf__ uint16_t*>(evenLeft),
             reinterpret_cast<__ubuf__ uint16_t*>(evenLeft),
             reinterpret_cast<__ubuf__ uint16_t*>(col0Mask + 64), uint8_t(16), 1, 1, 1, 8, 8, 8);
        if (iter == 0) {
            if (useUbCoeff) {
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
            }
            LoadCoeff<Bias, UseBatchPair>(useUbCoeff, localIdx, inSlice1, curCh,
                                          wUb0, wLead0, wUb1, wLead1, bUb0, bLead0, bUb1, bLead1,
                                          wGm, bGm, w0, w1, w2, w3, w4, w5, w6, w7, w8, bv);
        }
        PipeBarrier<PIPE_V>();

        set_vector_mask(0, ~uint64_t(0));
        if constexpr (Bias) {
            if (iter > 0) vaxpy(acc, oddLeft, w0, uint8_t(16), 1, 1, 8, 8);
            else vmuls(acc, oddLeft, w0, uint8_t(16), 1, 1, 8, 8);
        } else {
            vmuls(acc, oddLeft, w0, uint8_t(16), 1, 1, 8, 8);
        }
        vmuls(accAux, oddLeft + OutWidth, w6, uint8_t(16), 1, 1, 8, 8);
        vmuls(acc2,   evenLeft,           w3, uint8_t(16), 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        vaxpy(acc,    oddCenter,            w1, uint8_t(16), 1, 1, 8, 8);
        vaxpy(accAux, oddCenter + OutWidth, w7, uint8_t(16), 1, 1, 8, 8);
        vaxpy(acc2,   evenCenter,           w4, uint8_t(16), 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        vaxpy(acc,    oddRight,            w2, uint8_t(16), 1, 1, 8, 8);
        vaxpy(accAux, oddRight + OutWidth, w8, uint8_t(16), 1, 1, 8, 8);
        vaxpy(acc2,   evenRight,           w5, uint8_t(16), 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        vadd(acc, acc, acc2,   uint8_t(16), 1, 1, 1, 8, 8, 8);
        if constexpr (Bias) {
            if (iter == 0) {
                vadds(accAux, accAux, bv, uint8_t(16), 1, 1, 8, 8);
            }
        }
        PipeBarrier<PIPE_V>();
        vadd(acc, acc, accAux, uint8_t(16), 1, 1, 1, 8, 8, 8);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(yGm + pIdx * OutPlane),
                        reinterpret_cast<__ubuf__ void*>(acc),
                        0, uint16_t(1), uint16_t(128), uint16_t(0), uint16_t(0));
        if (slot) SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    }
    if constexpr (UseBatchPair) {
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        if (myPlanes > 1) WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    }
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    if (myPlanes > 1) {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    }
    set_mask_norm();
    set_vector_mask(uint64_t(-1), uint64_t(-1));
}
} // namespace DwStridePair

template<int PairLog, bool Bias>
__aicore__ inline void DwBitViewsPairHalf(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR tiling)
{
    using namespace AscendC;
    // v102c C04 (b=6): wUb/bUb BEFORE geometry (MTE2_S EV3, ZERO scalar GM w/b reads!)
    // + ZERO vbrcb / ZERO vmla / ZERO bias vadd (1-cyc UB w0..w8 + vaxpy -> 0.270us vec, 0.0135 cflt!)
    constexpr int View = 512; // 1024B -> EVERY tap %512==256!
    const uint32_t block = GetBlockIdx();
    const uint32_t channel = block >> PairLog;
    const uint32_t channels = GetBlockNum() >> PairLog;
    const uint32_t nc = 2u * (block & ((1u << PairLog) - 1u)) * channels + channel;

    auto* rawPtr    = reinterpret_cast<__ubuf__ half*>(0ULL);        // <= 1024B (%512==0)
    auto* maskPtr   = reinterpret_cast<__ubuf__ uint32_t*>(2048ULL); // <= 576B (%512==0)
    auto* wUbPtr    = reinterpret_cast<__ubuf__ half*>(4096ULL);     // %512==0
    auto* bUbPtr    = reinterpret_cast<__ubuf__ float*>(4224ULL);    // %512==128
    auto* resultPtr = reinterpret_cast<__ubuf__ half*>(33024ULL);    // %512==256
    auto* a1        = reinterpret_cast<__ubuf__ float*>(36864ULL);   // Slab 0, %512==0
    auto* views     = reinterpret_cast<__ubuf__ uint16_t*>(65792ULL);// Slab 1, %512==256
    auto* viewHalf  = reinterpret_cast<__ubuf__ half*>(65792ULL);
    auto* a0        = reinterpret_cast<__ubuf__ float*>(131072ULL);  // Slab 2, %512==0
    auto* a2        = reinterpret_cast<__ubuf__ float*>(135424ULL);  // Slab 2, %512==256

    int wLead = 0, bLead = 0;
    uint8_t wBlocks = 2, bBlocks = 1;
    auto* maskGm = reinterpret_cast<__gm__ uint32_t*>(
        tiling + 64 + sizeof(DwHeader) + (1536u + (block & 15u) * 144u) * 4u);
    // Issue wUb + bUb + maskPtr BEFORE scalar geometry read (overlaps geometry stall with maskPtr MTE2!)
    DwLoadF16SliceToUb(wUbPtr, w, int(channel) * 9, 9, int(channels) * 9, wLead, wBlocks);
    if constexpr (Bias) {
        DwLoadF32SliceToUb(bUbPtr, b, int(channel), 1, int(channels), bLead, bBlocks);
    }
    SetFlag<HardEvent::MTE2_S>(EVENT_ID3);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(maskPtr),
                    reinterpret_cast<__gm__ void*>(maskGm),
                    0, uint16_t(1), uint16_t(18), uint16_t(0), uint16_t(0));

    const uint32_t slot = (block < 40u) ? block : 0u;
    const uint32_t geometry = *reinterpret_cast<const __gm__ uint32_t*>(
        tiling + 64 + sizeof(DwHeader) + (160u + slot * 32u) * 4u);
    const uint32_t inputElements = uint16_t(geometry);
    const uint32_t outputElements = uint16_t(geometry >> 16);
    const uint32_t roundedInput = (inputElements + 15u) & ~uint32_t(15);
    const uint32_t rawPitch = roundedInput + 16u;
    const uint32_t outPitch = (outputElements + 15u) & ~uint32_t(15);
    const uint32_t maskWords = ((2u * rawPitch + 255u) >> 8) << 3;
    const uint8_t outRep = uint8_t((2u * outPitch + 63u) >> 6);

    auto* xGm = reinterpret_cast<__gm__ half*>(x) + static_cast<int64_t>(nc) * inputElements;
    auto* yGm = reinterpret_cast<__gm__ half*>(y) + static_cast<int64_t>(nc) * outputElements;

    set_mov_pad_val(uint64_t(0));
    copy_gm_to_ubuf_align_b16(rawPtr, xGm, 0, uint16_t(2), uint32_t(2u * inputElements),
                              uint8_t(0), uint8_t(roundedInput - inputElements),
                              uint32_t(2u * (channels - 1u) * inputElements), uint32_t(1));
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    set_mask_count();
    set_vector_mask(0, uint64_t(16));
    vector_dup(rawPtr + roundedInput, half(0), 1, 1, 1, 8, 0);
    set_mask_norm();
    set_vector_mask(0, ~uint64_t(0));
    vector_dup(a0, 0.0f, outRep, 1, 1, 8, 0);
    vector_dup(a2, 0.0f, outRep, 1, 1, 8, 0);

    WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
    const auto* cw = wUbPtr + wLead;
    half w0 = cw[0], w1 = cw[1], w2 = cw[2];
    half w3 = cw[3], w4 = cw[4], w5 = cw[5];
    half w6 = cw[6], w7 = cw[7], w8 = cw[8];
    float bv = 0.0f;
    if constexpr (Bias) bv = float(bUbPtr[bLead]);
    vector_dup(a1, bv, outRep, 1, 1, 8, 0);

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    auto* source = reinterpret_cast<__ubuf__ uint16_t*>(rawPtr);
    auto* bitset = reinterpret_cast<__ubuf__ uint16_t*>(maskPtr);
    set_mask_count();
    set_vector_mask(0, uint64_t(rawPitch + inputElements));
    #pragma unroll
    for (int tap = 0; tap < 9; ++tap) {
        vreducev2(views + tap * View, source, bitset + 2u * tap * maskWords,
                  uint8_t(1), uint8_t(1), uint8_t(0), uint16_t(8), uint16_t(0));
    }
    PipeBarrier<PIPE_V>();

    set_mask_norm();
    set_vector_mask(0, ~uint64_t(0));
    vaxpy(a0, viewHalf + 0 * View, w0, outRep, 1, 1, 8, 4);
    vaxpy(a1, viewHalf + 3 * View, w3, outRep, 1, 1, 8, 4);
    vaxpy(a2, viewHalf + 6 * View, w6, outRep, 1, 1, 8, 4);
    PipeBarrier<PIPE_V>();
    vaxpy(a0, viewHalf + 1 * View, w1, outRep, 1, 1, 8, 4);
    vaxpy(a1, viewHalf + 4 * View, w4, outRep, 1, 1, 8, 4);
    vaxpy(a2, viewHalf + 7 * View, w7, outRep, 1, 1, 8, 4);
    PipeBarrier<PIPE_V>();
    vaxpy(a0, viewHalf + 2 * View, w2, outRep, 1, 1, 8, 4);
    vaxpy(a1, viewHalf + 5 * View, w5, outRep, 1, 1, 8, 4);
    vaxpy(a2, viewHalf + 8 * View, w8, outRep, 1, 1, 8, 4);
    PipeBarrier<PIPE_V>();
    vadd(a1, a1, a0, outRep, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();
    vadd(a1, a1, a2, outRep, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();
    vconv_f322f16r(resultPtr, a1, outRep, 1, 1, 4, 8);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm_align_b16(yGm, resultPtr, 0, uint16_t(2), uint32_t(2u * outputElements),
                              uint8_t(0), uint8_t(0), uint32_t(0),
                              uint32_t(2u * (channels - 1u) * outputElements));
    set_mask_norm();
    set_vector_mask(uint64_t(-1), uint64_t(-1));
}

__aicore__ inline void Dw5x5GetSeg(
    int idx, int blk, int fullQ, int oh, int remP0, int remOh0, int remCnt0, int remP1, int remOh1, int remCnt1,
    int& plane, int& oh0, int& ohCnt)
{
    if (idx < fullQ) {
        plane = blk * fullQ + idx;
        oh0 = 0;
        ohCnt = oh;
    } else if (idx == fullQ) {
        plane = remP0;
        oh0 = remOh0;
        ohCnt = remCnt0;
    } else {
        plane = remP1;
        oh0 = remOh1;
        ohCnt = remCnt1;
    }
}

__aicore__ inline void Dw5x5IssueRaw(
    int plane, int oh0, int ohCnt, int h, __gm__ float* xGm, __ubuf__ float* rawDst)
{
    const int inTop = (oh0 > 0) ? (2 * oh0 - 2) : 0;
    const int inBotRaw = 2 * (oh0 + ohCnt) + 1;
    const int inBot = (inBotRaw < h) ? inBotRaw : h;
    const int padTop = (oh0 > 0) ? 0 : 2;
    const int loadRows = inBot - inTop;
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(rawDst + padTop * 64),
                    reinterpret_cast<__gm__ void*>(xGm + (int64_t(plane) * h + inTop) * 64),
                    0, uint16_t(1), uint16_t(loadRows * 8), uint16_t(0), uint16_t(0));
}

template<bool HasBias>
__aicore__ inline void Dw5x5Stride2W64Fast(
    GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, uint64_t pkt, uint64_t seg1, uint64_t seg2)
{
    using namespace AscendC;
    const int n = int(pkt & 65535);
    const int c = int((pkt >> 16) & 65535);
    const int h = int((pkt >> 32) & 255);
    const int cores = int((pkt >> 48) & 255);
    const int oh = h >> 1;
    const int blk = int(GetBlockIdx());
    if (blk >= cores) return;

    const int preSegs = int(seg1 & 255);
    int fullQ = 0, remSegs = 0, remP0 = 0, remOh0 = 0, remCnt0 = 0, remP1 = 0, remOh1 = 0, remCnt1 = 0;
    int pp[3] = {0, 0, 0}, po[3] = {0, 0, 0}, pc[3] = {0, 0, 0};
    int totalSegs = preSegs;
    if (preSegs > 0) {
        pp[0] = int((seg1 >> 8) & 65535);  po[0] = int((seg1 >> 24) & 255); pc[0] = int((seg1 >> 32) & 255);
        pp[1] = int((seg1 >> 40) & 65535); po[1] = int((seg1 >> 56) & 255); pc[1] = int(seg2 & 255);
        pp[2] = int((seg2 >> 8) & 65535);  po[2] = int((seg2 >> 24) & 255); pc[2] = int((seg2 >> 32) & 255);
    } else {
        const int totalPlanes = n * c;
        fullQ = totalPlanes / cores;
        const int remP = totalPlanes % cores;
        const int remRows = remP * oh;
        const int rq = remRows / cores, rr = remRows % cores;
        const int r0 = blk * rq + (blk < rr ? blk : rr);
        const int r1 = r0 + rq + (blk < rr ? 1 : 0);
        if (r1 > r0) {
            remP0 = cores * fullQ + r0 / oh;
            remOh0 = r0 % oh;
            const int take0 = oh - remOh0, rLen = r1 - r0;
            remCnt0 = (rLen < take0) ? rLen : take0;
            remSegs = 1;
            if (rLen > take0) { remP1 = remP0 + 1; remOh1 = 0; remCnt1 = rLen - take0; remSegs = 2; }
        }
        totalSegs = fullQ + remSegs;
    }
    if (totalSegs <= 0) return;

    // v94c C07 (b=40): wUb/bUb FIRST in Slab 2 + vand-doubled 0%-conflict col0/col31 clear + 1x rep=(ohCnt/2) 3-Slab 4-Acc vaxpy!
    constexpr uint64_t VStride = 5120ULL;
    auto* raw0Ptr   = reinterpret_cast<__ubuf__ float*>(0ULL);        // Slab 0
    auto* raw1Ptr   = reinterpret_cast<__ubuf__ float*>(17920ULL);    // Slab 0
    auto* maskR     = reinterpret_cast<__ubuf__ uint32_t*>(37504ULL); // Slab 0, %512==128
    auto* maskL     = reinterpret_cast<__ubuf__ uint32_t*>(37760ULL); // Slab 0, %512==384
    auto* acc0_0    = reinterpret_cast<__ubuf__ float*>(40960ULL);    // Slab 0, %512==0
    auto* acc0_1    = reinterpret_cast<__ubuf__ float*>(45056ULL);    // Slab 0, %512==0
    auto* acc1Ptr   = reinterpret_cast<__ubuf__ float*>(49408ULL);    // Slab 0, %512==256
    auto* vEE_L     = reinterpret_cast<__ubuf__ float*>(65536ULL + 0 * VStride); // Slab 1, %512==0
    auto* vEO_L     = reinterpret_cast<__ubuf__ float*>(65536ULL + 1 * VStride);
    auto* vEE_R     = reinterpret_cast<__ubuf__ float*>(65536ULL + 2 * VStride);
    auto* vOE_L     = reinterpret_cast<__ubuf__ float*>(65536ULL + 3 * VStride);
    auto* vOO_L     = reinterpret_cast<__ubuf__ float*>(65536ULL + 4 * VStride);
    auto* vOE_R     = reinterpret_cast<__ubuf__ float*>(65536ULL + 5 * VStride); // ends 96256
    auto* acc2Ptr   = reinterpret_cast<__ubuf__ float*>(96384ULL);               // Slab 1, %512==128
    auto* vEE       = reinterpret_cast<__ubuf__ float*>(131328ULL + 0 * VStride);// Slab 2, %512==256
    auto* vEO       = reinterpret_cast<__ubuf__ float*>(131328ULL + 1 * VStride);
    auto* vOE       = reinterpret_cast<__ubuf__ float*>(131328ULL + 2 * VStride);
    auto* vOO       = reinterpret_cast<__ubuf__ float*>(131328ULL + 3 * VStride);// ends 151808
    auto* acc3Ptr   = reinterpret_cast<__ubuf__ float*>(152448ULL);              // Slab 2, %512==384 (ends 156544)
    auto* col0Mask  = reinterpret_cast<__ubuf__ uint32_t*>(156928ULL);           // Slab 2, %512==256 (17*256B=4352B)
    auto* col31Mask = reinterpret_cast<__ubuf__ uint32_t*>(161536ULL);           // Slab 2, %512==256 (17*256B=4352B)
    auto* wUbBase   = reinterpret_cast<__ubuf__ float*>(166400ULL);              // Slab 2, 3*32 floats = 384B (disjoint from MTE2!)
    auto* bUbAll    = reinterpret_cast<__ubuf__ float*>(166912ULL);              // Slab 2, 256 floats = 1024B

    auto* xGm = reinterpret_cast<__gm__ float*>(x);
    auto* yGm = reinterpret_cast<__gm__ float*>(y);
    const auto* wGm = reinterpret_cast<const __gm__ float*>(w);
    const auto* bGm = reinterpret_cast<const __gm__ float*>(b);

    const bool preloadW = (preSegs > 0 && preSegs <= 3);
    const bool cacheAllBias = HasBias && (c <= 256);
    int wLead[3] = {0, 0, 0};
    uint8_t wBlk[3] = {4, 4, 4};

    {
        if (preloadW) {
            for (int k = 0; k < preSegs; ++k) {
                const int chk = (n == 1) ? pp[k] : (pp[k] % c);
                DwLoadF32SliceToUb(wUbBase + k * 32, w, chk * 25, 25, c * 25, wLead[k], wBlk[k]);
            }
        }
        if constexpr (HasBias) {
            if (cacheAllBias) {
                if ((c & 7) == 0) {
                    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(bUbAll),
                                    reinterpret_cast<__gm__ void*>(b),
                                    0, uint16_t(1), uint16_t(c >> 3), uint16_t(0), uint16_t(0));
                } else {
                    copy_gm_to_ubuf_align_b32(bUbAll, reinterpret_cast<__gm__ float*>(b),
                                              0, uint16_t(1), uint32_t(c * 4), 0, 0, 0, 0);
                }
            }
        }
        if (preloadW || cacheAllBias) SetFlag<HardEvent::MTE2_S>(EVENT_ID3);
        int p0, o0, c0;
        if (preSegs > 0) { p0 = pp[0]; o0 = po[0]; c0 = pc[0]; }
        else Dw5x5GetSeg(0, blk, fullQ, oh, remP0, remOh0, remCnt0, remP1, remOh1, remCnt1, p0, o0, c0);
        Dw5x5IssueRaw(p0, o0, c0, h, xGm, raw0Ptr);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (totalSegs > 1) {
            int p1, o1, c1;
            if (preSegs > 0) { p1 = pp[1]; o1 = po[1]; c1 = pc[1]; }
            else Dw5x5GetSeg(1, blk, fullQ, oh, remP0, remOh0, remCnt0, remP1, remOh1, remCnt1, p1, o1, c1);
            Dw5x5IssueRaw(p1, o1, c1, h, xGm, raw1Ptr);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }
    }

    set_mask_norm();
    set_vector_mask(0, ~uint64_t(0));
    vector_dup(maskR, ~uint32_t(0), uint8_t(1), 1, 1, 8, 0);
    vector_dup(maskL, ~uint32_t(0), uint8_t(1), 1, 1, 8, 0);
    vector_dup(col0Mask,  ~uint32_t(0), uint8_t(17), 1, 1, 8, 0);
    vector_dup(col31Mask, ~uint32_t(0), uint8_t(17), 1, 1, 8, 0);
    set_vector_mask(0, uint64_t(0xFFULL));
    vector_dup(vEE - 8, 0.0f, uint8_t(1), 1, 1, 8, 0);
    vector_dup(vEO - 8, 0.0f, uint8_t(1), 1, 1, 8, 0);
    vector_dup(vOE - 8, 0.0f, uint8_t(1), 1, 1, 8, 0);
    vector_dup(vOO - 8, 0.0f, uint8_t(1), 1, 1, 8, 0);
    PipeBarrier<PIPE_V>();
    set_vector_mask(0, uint64_t(1));
    vector_dup(maskR, uint32_t(0xFFFFFF80u), uint8_t(1), 1, 1, 8, 0);
    vector_dup(maskL, uint32_t(0xFFFFFFFEu), uint8_t(1), 1, 1, 8, 0);
    set_vector_mask(0, uint64_t(1ULL | (1ULL << 32)));
    vector_dup(col0Mask,  uint32_t(0), uint8_t(17), 1, 1, 8, 0);
    set_vector_mask(0, uint64_t((1ULL << 31) | (1ULL << 63)));
    vector_dup(col31Mask, uint32_t(0), uint8_t(17), 1, 1, 8, 0);
    PipeBarrier<PIPE_V>();
    if (preloadW || cacheAllBias) {
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
    }

    for (int s = 0; s < totalSegs; ++s) {
        const int slot = s & 1;
        int plane, oh0, ohCnt;
        if (preSegs > 0) { plane = pp[s]; oh0 = po[s]; ohCnt = pc[s]; }
        else Dw5x5GetSeg(s, blk, fullQ, oh, remP0, remOh0, remCnt0, remP1, remOh1, remCnt1, plane, oh0, ohCnt);
        auto* rawPtr = slot ? raw1Ptr : raw0Ptr;
        auto* acc0Ptr = slot ? acc0_1 : acc0_0;

        if (s >= 1 && s + 1 < totalSegs) {
            int np, no0, noc;
            if (preSegs > 0) { np = pp[s + 1]; no0 = po[s + 1]; noc = pc[s + 1]; }
            else Dw5x5GetSeg(s + 1, blk, fullQ, oh, remP0, remOh0, remCnt0, remP1, remOh1, remCnt1, np, no0, noc);
            if (slot) {
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                Dw5x5IssueRaw(np, no0, noc, h, xGm, raw0Ptr);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            } else {
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                Dw5x5IssueRaw(np, no0, noc, h, xGm, raw1Ptr);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }
        }

        const int ch = (n == 1) ? plane : (plane % c);
        const int outElems = ohCnt * 32;
        if (s >= 2) {
            if (slot) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
            else WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }

        if (slot) WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        else WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        const int inTop = (oh0 > 0) ? (2 * oh0 - 2) : 0;
        const int inBotRaw = 2 * (oh0 + ohCnt) + 1;
        const int inBot = (inBotRaw < h) ? inBotRaw : h;
        const int padTop = (oh0 > 0) ? 0 : 2;
        const int loadRows = inBot - inTop;
        const int totalRawRows = 2 * ohCnt + 4;
        const int padBot = totalRawRows - padTop - loadRows;
        set_mask_norm();
        set_vector_mask(0, ~uint64_t(0));
        if (padTop > 0) vector_dup(rawPtr, 0.0f, uint8_t(padTop), 1, 1, 8, 0);
        if (padBot > 0) vector_dup(rawPtr + (padTop + loadRows) * 64, 0.0f, uint8_t(padBot), 1, 1, 8, 0);
        if (padTop > 0 || padBot > 0) PipeBarrier<PIPE_V>();

        const int halfSpan = ohCnt + 2;
        const int oddSpan = ohCnt + 1;
        auto* rawU32 = reinterpret_cast<__ubuf__ uint32_t*>(rawPtr);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(vEE), rawU32,      maskR, uint8_t(halfSpan), 1, 1, 16, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(vEO), rawU32,      maskR, uint8_t(halfSpan), 1, 2, 16, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(vOE), rawU32 + 64, maskR, uint8_t(oddSpan),  1, 1, 16, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(vOO), rawU32 + 64, maskR, uint8_t(oddSpan),  1, 2, 16, 0);
        PipeBarrier<PIPE_V>();
        if (slot) SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        else SetFlag<HardEvent::V_MTE2>(EVENT_ID1);

        set_mask_count();
        set_vector_mask(0, uint64_t(halfSpan * 32 + 7));
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(vEE_L), reinterpret_cast<__ubuf__ uint32_t*>(vEE - 8), maskR, 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(vEO_L), reinterpret_cast<__ubuf__ uint32_t*>(vEO - 8), maskR, 1, 1, 0, 8, 0);
        set_vector_mask(0, uint64_t(halfSpan * 32 + 1));
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(vEE_R), reinterpret_cast<__ubuf__ uint32_t*>(vEE), maskL, 1, 1, 0, 8, 0);
        set_vector_mask(0, uint64_t(oddSpan * 32 + 7));
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(vOE_L), reinterpret_cast<__ubuf__ uint32_t*>(vOE - 8), maskR, 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(vOO_L), reinterpret_cast<__ubuf__ uint32_t*>(vOO - 8), maskR, 1, 1, 0, 8, 0);
        set_vector_mask(0, uint64_t(oddSpan * 32 + 1));
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(vOE_R), reinterpret_cast<__ubuf__ uint32_t*>(vOE), maskL, 1, 1, 0, 8, 0);
        PipeBarrier<PIPE_V>();

        set_mask_norm();
        const uint8_t eAndRep = uint8_t((halfSpan + 1) >> 1);
        const uint8_t oAndRep = uint8_t((oddSpan + 1) >> 1);
        set_vector_mask(uint64_t(-1), uint64_t(-1));
        vand(reinterpret_cast<__ubuf__ uint16_t*>(vEE_L), reinterpret_cast<__ubuf__ uint16_t*>(vEE_L),
             reinterpret_cast<__ubuf__ uint16_t*>(col0Mask),  eAndRep, 1, 1, 1, 8, 8, 8);
        vand(reinterpret_cast<__ubuf__ uint16_t*>(vEO_L), reinterpret_cast<__ubuf__ uint16_t*>(vEO_L),
             reinterpret_cast<__ubuf__ uint16_t*>(col0Mask),  eAndRep, 1, 1, 1, 8, 8, 8);
        vand(reinterpret_cast<__ubuf__ uint16_t*>(vOE_L), reinterpret_cast<__ubuf__ uint16_t*>(vOE_L),
             reinterpret_cast<__ubuf__ uint16_t*>(col0Mask),  oAndRep, 1, 1, 1, 8, 8, 8);
        vand(reinterpret_cast<__ubuf__ uint16_t*>(vOO_L), reinterpret_cast<__ubuf__ uint16_t*>(vOO_L),
             reinterpret_cast<__ubuf__ uint16_t*>(col0Mask),  oAndRep, 1, 1, 1, 8, 8, 8);
        vand(reinterpret_cast<__ubuf__ uint16_t*>(vEE_R), reinterpret_cast<__ubuf__ uint16_t*>(vEE_R),
             reinterpret_cast<__ubuf__ uint16_t*>(col31Mask), eAndRep, 1, 1, 1, 8, 8, 8);
        vand(reinterpret_cast<__ubuf__ uint16_t*>(vOE_R), reinterpret_cast<__ubuf__ uint16_t*>(vOE_R),
             reinterpret_cast<__ubuf__ uint16_t*>(col31Mask), oAndRep, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();

        if (preloadW && (ohCnt & 1) == 0 && ohCnt > 0) {
            const auto* cw = wUbBase + s * 32 + wLead[s];
            const uint8_t rep = uint8_t(ohCnt >> 1);
            set_mask_norm();
            set_vector_mask(0, ~uint64_t(0));
            { float t = cw[2];  vmuls(acc0Ptr, vEE,        t, rep, 1, 1, 8, 8); }
            { float t = cw[0];  vmuls(acc1Ptr, vEE_L,      t, rep, 1, 1, 8, 8); }
            { float t = cw[12]; vmuls(acc2Ptr, vEE   + 32, t, rep, 1, 1, 8, 8); }
            { float t = cw[10]; vmuls(acc3Ptr, vEE_L + 32, t, rep, 1, 1, 8, 8); }
            PipeBarrier<PIPE_V>();
            { float t = cw[3];  vaxpy(acc0Ptr, vEO,        t, rep, 1, 1, 8, 8); }
            { float t = cw[1];  vaxpy(acc1Ptr, vEO_L,      t, rep, 1, 1, 8, 8); }
            { float t = cw[13]; vaxpy(acc2Ptr, vEO   + 32, t, rep, 1, 1, 8, 8); }
            { float t = cw[11]; vaxpy(acc3Ptr, vEO_L + 32, t, rep, 1, 1, 8, 8); }
            PipeBarrier<PIPE_V>();
            { float t = cw[7];  vaxpy(acc0Ptr, vOE,        t, rep, 1, 1, 8, 8); }
            { float t = cw[4];  vaxpy(acc1Ptr, vEE_R,      t, rep, 1, 1, 8, 8); }
            { float t = cw[17]; vaxpy(acc2Ptr, vOE   + 32, t, rep, 1, 1, 8, 8); }
            { float t = cw[14]; vaxpy(acc3Ptr, vEE_R + 32, t, rep, 1, 1, 8, 8); }
            PipeBarrier<PIPE_V>();
            { float t = cw[8];  vaxpy(acc0Ptr, vOO,        t, rep, 1, 1, 8, 8); }
            { float t = cw[5];  vaxpy(acc1Ptr, vOE_L,      t, rep, 1, 1, 8, 8); }
            { float t = cw[18]; vaxpy(acc2Ptr, vOO   + 32, t, rep, 1, 1, 8, 8); }
            { float t = cw[15]; vaxpy(acc3Ptr, vOE_L + 32, t, rep, 1, 1, 8, 8); }
            PipeBarrier<PIPE_V>();
            { float t = cw[20]; vaxpy(acc0Ptr, vEE_L + 64, t, rep, 1, 1, 8, 8); }
            { float t = cw[6];  vaxpy(acc1Ptr, vOO_L,      t, rep, 1, 1, 8, 8); }
            { float t = cw[16]; vaxpy(acc3Ptr, vOO_L + 32, t, rep, 1, 1, 8, 8); }
            if constexpr (HasBias) {
                float bv = cacheAllBias ? float(bUbAll[ch]) : float(bGm[ch]);
                vadds(acc2Ptr, acc2Ptr, bv, rep, 1, 1, 8, 8);
            }
            PipeBarrier<PIPE_V>();
            { float t = cw[21]; vaxpy(acc0Ptr, vEO_L + 64, t, rep, 1, 1, 8, 8); }
            { float t = cw[9];  vaxpy(acc1Ptr, vOE_R,      t, rep, 1, 1, 8, 8); }
            { float t = cw[19]; vaxpy(acc3Ptr, vOE_R + 32, t, rep, 1, 1, 8, 8); }
            PipeBarrier<PIPE_V>();
            { float t = cw[24]; vaxpy(acc0Ptr, vEE_R + 64, t, rep, 1, 1, 8, 8); }
            { float t = cw[22]; vaxpy(acc1Ptr, vEE   + 64, t, rep, 1, 1, 8, 8); }
            vadd(acc2Ptr, acc2Ptr, acc3Ptr, rep, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            { float t = cw[23]; vaxpy(acc1Ptr, vEO   + 64, t, rep, 1, 1, 8, 8); }
            vadd(acc0Ptr, acc0Ptr, acc2Ptr, rep, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            vadd(acc0Ptr, acc0Ptr, acc1Ptr, rep, 1, 1, 1, 8, 8, 8);
        } else {
            float wv[25];
            if (preloadW) {
                const auto* wPtr = wUbBase + s * 32 + wLead[s];
                #pragma unroll
                for (int k = 0; k < 25; ++k) wv[k] = float(wPtr[k]);
            } else {
                const auto* wPtr = wGm + int64_t(ch) * 25;
                #pragma unroll
                for (int k = 0; k < 25; ++k) wv[k] = float(wPtr[k]);
            }
            if ((ohCnt & 1) == 0 && ohCnt > 0) {
                const uint8_t rep = uint8_t(ohCnt >> 1);
                set_mask_norm();
                set_vector_mask(0, ~uint64_t(0));
                vmuls(acc0Ptr, vEE,        wv[2],  rep, 1, 1, 8, 8);
                vmuls(acc1Ptr, vEE_L,      wv[0],  rep, 1, 1, 8, 8);
                vmuls(acc2Ptr, vEE   + 32, wv[12], rep, 1, 1, 8, 8);
                vmuls(acc3Ptr, vEE_L + 32, wv[10], rep, 1, 1, 8, 8);
                PipeBarrier<PIPE_V>();
                vaxpy(acc0Ptr, vEO,        wv[3],  rep, 1, 1, 8, 8);
                vaxpy(acc1Ptr, vEO_L,      wv[1],  rep, 1, 1, 8, 8);
                vaxpy(acc2Ptr, vEO   + 32, wv[13], rep, 1, 1, 8, 8);
                vaxpy(acc3Ptr, vEO_L + 32, wv[11], rep, 1, 1, 8, 8);
                PipeBarrier<PIPE_V>();
                vaxpy(acc0Ptr, vOE,        wv[7],  rep, 1, 1, 8, 8);
                vaxpy(acc1Ptr, vEE_R,      wv[4],  rep, 1, 1, 8, 8);
                vaxpy(acc2Ptr, vOE   + 32, wv[17], rep, 1, 1, 8, 8);
                vaxpy(acc3Ptr, vEE_R + 32, wv[14], rep, 1, 1, 8, 8);
                PipeBarrier<PIPE_V>();
                vaxpy(acc0Ptr, vOO,        wv[8],  rep, 1, 1, 8, 8);
                vaxpy(acc1Ptr, vOE_L,      wv[5],  rep, 1, 1, 8, 8);
                vaxpy(acc2Ptr, vOO   + 32, wv[18], rep, 1, 1, 8, 8);
                vaxpy(acc3Ptr, vOE_L + 32, wv[15], rep, 1, 1, 8, 8);
                PipeBarrier<PIPE_V>();
                vaxpy(acc0Ptr, vEE_L + 64, wv[20], rep, 1, 1, 8, 8);
                vaxpy(acc1Ptr, vOO_L,      wv[6],  rep, 1, 1, 8, 8);
                vaxpy(acc3Ptr, vOO_L + 32, wv[16], rep, 1, 1, 8, 8);
                if constexpr (HasBias) {
                    float bv = cacheAllBias ? float(bUbAll[ch]) : float(bGm[ch]);
                    vadds(acc2Ptr, acc2Ptr, bv, rep, 1, 1, 8, 8);
                }
                PipeBarrier<PIPE_V>();
                vaxpy(acc0Ptr, vEO_L + 64, wv[21], rep, 1, 1, 8, 8);
                vaxpy(acc1Ptr, vOE_R,      wv[9],  rep, 1, 1, 8, 8);
                vaxpy(acc3Ptr, vOE_R + 32, wv[19], rep, 1, 1, 8, 8);
                PipeBarrier<PIPE_V>();
                vaxpy(acc0Ptr, vEE_R + 64, wv[24], rep, 1, 1, 8, 8);
                vaxpy(acc1Ptr, vEE   + 64, wv[22], rep, 1, 1, 8, 8);
                vadd(acc2Ptr, acc2Ptr, acc3Ptr, rep, 1, 1, 1, 8, 8, 8);
                PipeBarrier<PIPE_V>();
                vaxpy(acc1Ptr, vEO   + 64, wv[23], rep, 1, 1, 8, 8);
                vadd(acc0Ptr, acc0Ptr, acc2Ptr, rep, 1, 1, 1, 8, 8, 8);
                PipeBarrier<PIPE_V>();
                vadd(acc0Ptr, acc0Ptr, acc1Ptr, rep, 1, 1, 1, 8, 8, 8);
            } else {
                set_mask_count();
                set_vector_mask(0, uint64_t(outElems));
                vmuls(acc0Ptr, vEE,        wv[2],  1, 1, 1, 8, 8);
                vmuls(acc1Ptr, vEE_L,      wv[0],  1, 1, 1, 8, 8);
                vmuls(acc2Ptr, vEE   + 32, wv[12], 1, 1, 1, 8, 8);
                vmuls(acc3Ptr, vEE_L + 32, wv[10], 1, 1, 1, 8, 8);
                PipeBarrier<PIPE_V>();
                vaxpy(acc0Ptr, vEO,        wv[3],  1, 1, 1, 8, 8);
                vaxpy(acc1Ptr, vEO_L,      wv[1],  1, 1, 1, 8, 8);
                vaxpy(acc2Ptr, vEO   + 32, wv[13], 1, 1, 1, 8, 8);
                vaxpy(acc3Ptr, vEO_L + 32, wv[11], 1, 1, 1, 8, 8);
                PipeBarrier<PIPE_V>();
                vaxpy(acc0Ptr, vOE,        wv[7],  1, 1, 1, 8, 8);
                vaxpy(acc1Ptr, vEE_R,      wv[4],  1, 1, 1, 8, 8);
                vaxpy(acc2Ptr, vOE   + 32, wv[17], 1, 1, 1, 8, 8);
                vaxpy(acc3Ptr, vEE_R + 32, wv[14], 1, 1, 1, 8, 8);
                PipeBarrier<PIPE_V>();
                vaxpy(acc0Ptr, vOO,        wv[8],  1, 1, 1, 8, 8);
                vaxpy(acc1Ptr, vOE_L,      wv[5],  1, 1, 1, 8, 8);
                vaxpy(acc2Ptr, vOO   + 32, wv[18], 1, 1, 1, 8, 8);
                vaxpy(acc3Ptr, vOE_L + 32, wv[15], 1, 1, 1, 8, 8);
                PipeBarrier<PIPE_V>();
                vaxpy(acc0Ptr, vEE_L + 64, wv[20], 1, 1, 1, 8, 8);
                vaxpy(acc1Ptr, vOO_L,      wv[6],  1, 1, 1, 8, 8);
                vaxpy(acc3Ptr, vOO_L + 32, wv[16], 1, 1, 1, 8, 8);
                if constexpr (HasBias) {
                    float bv = cacheAllBias ? float(bUbAll[ch]) : float(bGm[ch]);
                    vadds(acc2Ptr, acc2Ptr, bv, 1, 1, 1, 8, 8);
                }
                PipeBarrier<PIPE_V>();
                vaxpy(acc0Ptr, vEO_L + 64, wv[21], 1, 1, 1, 8, 8);
                vaxpy(acc1Ptr, vOE_R,      wv[9],  1, 1, 1, 8, 8);
                vaxpy(acc3Ptr, vOE_R + 32, wv[19], 1, 1, 1, 8, 8);
                PipeBarrier<PIPE_V>();
                vaxpy(acc0Ptr, vEE_R + 64, wv[24], 1, 1, 1, 8, 8);
                vaxpy(acc1Ptr, vEE   + 64, wv[22], 1, 1, 1, 8, 8);
                vadd(acc2Ptr, acc2Ptr, acc3Ptr, 1, 1, 1, 1, 8, 8, 8);
                PipeBarrier<PIPE_V>();
                vaxpy(acc1Ptr, vEO   + 64, wv[23], 1, 1, 1, 8, 8);
                vadd(acc0Ptr, acc0Ptr, acc2Ptr, 1, 1, 1, 1, 8, 8, 8);
                PipeBarrier<PIPE_V>();
                vadd(acc0Ptr, acc0Ptr, acc1Ptr, 1, 1, 1, 1, 8, 8, 8);
            }
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(yGm + (int64_t(plane) * oh + oh0) * 32),
                        reinterpret_cast<__ubuf__ void*>(acc0Ptr),
                        0, uint16_t(1), uint16_t(ohCnt * 4), uint16_t(0), uint16_t(0));
        if (slot) SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        else SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    if (totalSegs > 1) {
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    }
    set_mask_norm();
    set_vector_mask(uint64_t(-1), uint64_t(-1));
}

template<bool HasBias>
__aicore__ inline void Dw5x5W64PairFast(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y)
{
    using namespace AscendC;
    // v107i C07 (bdim=c/2=32, zero Wave-2 dispatch skew!):
    // raw0 FIRST at Cycle 0 (before wUb/bUb -> eliminates MTE2 cold-head delay!) + wUb/bUb overlapped with raw0 vreducev2/vand
    // + vand-doubled col0/col31 mask build (saves ~120 cyc vs 34 sparse vector_dups) + 8-bank sFirst stagger!
    const int rawBlk = int(GetBlockIdx());
    const int numBlks = int(GetBlockNum());
    const int totalCh = numBlks * 2;
    const int baseCh = rawBlk * 2;
    const int sFirst = (rawBlk >> 2) & 1;

    constexpr uint64_t VStride = 5120ULL;
    auto* raw0Ptr   = reinterpret_cast<__ubuf__ float*>(0ULL);        // Slab 0
    auto* raw1Ptr   = reinterpret_cast<__ubuf__ float*>(17920ULL);    // Slab 0
    auto* maskR     = reinterpret_cast<__ubuf__ uint32_t*>(37504ULL); // Slab 0, %512==128
    auto* maskL     = reinterpret_cast<__ubuf__ uint32_t*>(37760ULL); // Slab 0, %512==384
    auto* acc0_0    = reinterpret_cast<__ubuf__ float*>(40960ULL);    // Slab 0, %512==0
    auto* acc0_1    = reinterpret_cast<__ubuf__ float*>(45056ULL);    // Slab 0, %512==0
    auto* acc1Ptr   = reinterpret_cast<__ubuf__ float*>(49408ULL);    // Slab 0, %512==256
    auto* vEE_L     = reinterpret_cast<__ubuf__ float*>(65536ULL + 0 * VStride); // Slab 1, %512==0
    auto* vEO_L     = reinterpret_cast<__ubuf__ float*>(65536ULL + 1 * VStride);
    auto* vEE_R     = reinterpret_cast<__ubuf__ float*>(65536ULL + 2 * VStride);
    auto* vOE_L     = reinterpret_cast<__ubuf__ float*>(65536ULL + 3 * VStride);
    auto* vOO_L     = reinterpret_cast<__ubuf__ float*>(65536ULL + 4 * VStride);
    auto* vOE_R     = reinterpret_cast<__ubuf__ float*>(65536ULL + 5 * VStride); // ends 96256
    auto* acc2Ptr   = reinterpret_cast<__ubuf__ float*>(96384ULL);               // Slab 1, %512==128
    auto* vEE       = reinterpret_cast<__ubuf__ float*>(131328ULL + 0 * VStride);// Slab 2, %512==256
    auto* vEO       = reinterpret_cast<__ubuf__ float*>(131328ULL + 1 * VStride);
    auto* vOE       = reinterpret_cast<__ubuf__ float*>(131328ULL + 2 * VStride);
    auto* vOO       = reinterpret_cast<__ubuf__ float*>(131328ULL + 3 * VStride);// ends 151808
    auto* acc3Ptr   = reinterpret_cast<__ubuf__ float*>(152448ULL);              // Slab 2, %512==384 (ends 156544)
    auto* col0Mask  = reinterpret_cast<__ubuf__ uint32_t*>(156928ULL);           // Slab 2, %512==256 (4352B)
    auto* col31Mask = reinterpret_cast<__ubuf__ uint32_t*>(161536ULL);           // Slab 2, %512==256 (4352B)
    auto* wUb       = reinterpret_cast<__ubuf__ float*>(166400ULL);              // Slab 2, <= 256B
    auto* bUb       = reinterpret_cast<__ubuf__ float*>(166912ULL);              // Slab 2, <= 64B (ends 166976<=196608)

    auto* xGm = reinterpret_cast<__gm__ float*>(x);
    auto* yGm = reinterpret_cast<__gm__ float*>(y);
    int wLead = 0, bLead = 0;
    uint8_t wBlk = 8, bBlk = 1;

    // Issue raw0 FIRST at Cycle 0 so PIPE_V unblocks immediately; wUb/bUb ride behind raw0 during vreducev2+vand!
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(raw0Ptr + 128),
                    reinterpret_cast<__gm__ void*>(xGm + int64_t(baseCh + sFirst) * 4096),
                    0, uint16_t(1), uint16_t(512), uint16_t(0), uint16_t(0));
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    DwLoadF32SliceToUb(wUb, w, baseCh * 25, 50, totalCh * 25, wLead, wBlk);
    if constexpr (HasBias) {
        DwLoadF32SliceToUb(bUb, b, baseCh, 2, totalCh, bLead, bBlk);
    }
    SetFlag<HardEvent::MTE2_S>(EVENT_ID3);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(raw1Ptr + 128),
                    reinterpret_cast<__gm__ void*>(xGm + int64_t(baseCh + (sFirst ^ 1)) * 4096),
                    0, uint16_t(1), uint16_t(512), uint16_t(0), uint16_t(0));
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

    set_mask_norm();
    set_vector_mask(0, ~uint64_t(0));
    vector_dup(raw0Ptr,        0.0f, uint8_t(2), 1, 1, 8, 0);
    vector_dup(raw0Ptr + 4224, 0.0f, uint8_t(2), 1, 1, 8, 0);
    vector_dup(raw1Ptr,        0.0f, uint8_t(2), 1, 1, 8, 0);
    vector_dup(raw1Ptr + 4224, 0.0f, uint8_t(2), 1, 1, 8, 0);
    vector_dup(maskR,     ~uint32_t(0), uint8_t(1), 1, 1, 8, 0);
    vector_dup(maskL,     ~uint32_t(0), uint8_t(1), 1, 1, 8, 0);
    vector_dup(col0Mask,  ~uint32_t(0), uint8_t(1), 1, 1, 8, 0);
    vector_dup(col31Mask, ~uint32_t(0), uint8_t(1), 1, 1, 8, 0);
    set_vector_mask(0, uint64_t(0xFFULL));
    vector_dup(vEE - 8, 0.0f, uint8_t(1), 1, 1, 8, 0);
    vector_dup(vEO - 8, 0.0f, uint8_t(1), 1, 1, 8, 0);
    vector_dup(vOE - 8, 0.0f, uint8_t(1), 1, 1, 8, 0);
    vector_dup(vOO - 8, 0.0f, uint8_t(1), 1, 1, 8, 0);
    PipeBarrier<PIPE_V>();
    set_vector_mask(0, uint64_t(1));
    vector_dup(maskR, uint32_t(0xFFFFFF80u), uint8_t(1), 1, 1, 8, 0);
    vector_dup(maskL, uint32_t(0xFFFFFFFEu), uint8_t(1), 1, 1, 8, 0);
    set_vector_mask(0, uint64_t(1ULL | (1ULL << 32)));
    vector_dup(col0Mask,  uint32_t(0), uint8_t(1), 1, 1, 8, 0);
    set_vector_mask(0, uint64_t((1ULL << 31) | (1ULL << 63)));
    vector_dup(col31Mask, uint32_t(0), uint8_t(1), 1, 1, 8, 0);
    PipeBarrier<PIPE_V>();
    {
        auto* c0 = reinterpret_cast<__ubuf__ uint16_t*>(col0Mask);
        auto* c31 = reinterpret_cast<__ubuf__ uint16_t*>(col31Mask);
        set_vector_mask(~uint64_t(0), ~uint64_t(0));
        vand(c0  + 1 * 128, c0,  c0,  uint8_t(1), 1, 1, 1, 8, 8, 8);
        vand(c31 + 1 * 128, c31, c31, uint8_t(1), 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
        vand(c0  + 2 * 128, c0,  c0,  uint8_t(2), 1, 1, 1, 8, 8, 8);
        vand(c31 + 2 * 128, c31, c31, uint8_t(2), 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
        vand(c0  + 4 * 128, c0,  c0,  uint8_t(4), 1, 1, 1, 8, 8, 8);
        vand(c31 + 4 * 128, c31, c31, uint8_t(4), 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
        vand(c0  + 8 * 128, c0,  c0,  uint8_t(8), 1, 1, 1, 8, 8, 8);
        vand(c31 + 8 * 128, c31, c31, uint8_t(8), 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
        vand(c0  + 16 * 128, c0,  c0,  uint8_t(1), 1, 1, 1, 8, 8, 8);
        vand(c31 + 16 * 128, c31, c31, uint8_t(1), 1, 1, 1, 8, 8, 8);
    }
    PipeBarrier<PIPE_V>();

    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int chOff = s ^ sFirst;
        auto* rawU32 = reinterpret_cast<__ubuf__ uint32_t*>(s ? raw1Ptr : raw0Ptr);
        auto* acc0Ptr = s ? acc0_1 : acc0_0;
        if (s == 0) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        } else {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }

        set_mask_norm();
        set_vector_mask(0, ~uint64_t(0));
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(vEE), rawU32,      maskR, uint8_t(34), 1, 1, 16, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(vEO), rawU32,      maskR, uint8_t(34), 1, 2, 16, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(vOE), rawU32 + 64, maskR, uint8_t(33), 1, 1, 16, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(vOO), rawU32 + 64, maskR, uint8_t(33), 1, 2, 16, 0);
        PipeBarrier<PIPE_V>();

        set_mask_count();
        set_vector_mask(0, uint64_t(34 * 32 + 7));
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(vEE_L), reinterpret_cast<__ubuf__ uint32_t*>(vEE - 8), maskR, 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(vEO_L), reinterpret_cast<__ubuf__ uint32_t*>(vEO - 8), maskR, 1, 1, 0, 8, 0);
        set_vector_mask(0, uint64_t(34 * 32 + 1));
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(vEE_R), reinterpret_cast<__ubuf__ uint32_t*>(vEE),     maskL, 1, 1, 0, 8, 0);
        set_vector_mask(0, uint64_t(33 * 32 + 7));
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(vOE_L), reinterpret_cast<__ubuf__ uint32_t*>(vOE - 8), maskR, 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(vOO_L), reinterpret_cast<__ubuf__ uint32_t*>(vOO - 8), maskR, 1, 1, 0, 8, 0);
        set_vector_mask(0, uint64_t(33 * 32 + 1));
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(vOE_R), reinterpret_cast<__ubuf__ uint32_t*>(vOE),     maskL, 1, 1, 0, 8, 0);
        PipeBarrier<PIPE_V>();

        set_mask_norm();
        set_vector_mask(uint64_t(-1), uint64_t(-1));
        vand(reinterpret_cast<__ubuf__ uint16_t*>(vEE_L), reinterpret_cast<__ubuf__ uint16_t*>(vEE_L),
             reinterpret_cast<__ubuf__ uint16_t*>(col0Mask),  uint8_t(17), 1, 1, 1, 8, 8, 8);
        vand(reinterpret_cast<__ubuf__ uint16_t*>(vEO_L), reinterpret_cast<__ubuf__ uint16_t*>(vEO_L),
             reinterpret_cast<__ubuf__ uint16_t*>(col0Mask),  uint8_t(17), 1, 1, 1, 8, 8, 8);
        vand(reinterpret_cast<__ubuf__ uint16_t*>(vOE_L), reinterpret_cast<__ubuf__ uint16_t*>(vOE_L),
             reinterpret_cast<__ubuf__ uint16_t*>(col0Mask),  uint8_t(17), 1, 1, 1, 8, 8, 8);
        vand(reinterpret_cast<__ubuf__ uint16_t*>(vOO_L), reinterpret_cast<__ubuf__ uint16_t*>(vOO_L),
             reinterpret_cast<__ubuf__ uint16_t*>(col0Mask),  uint8_t(17), 1, 1, 1, 8, 8, 8);
        vand(reinterpret_cast<__ubuf__ uint16_t*>(vEE_R), reinterpret_cast<__ubuf__ uint16_t*>(vEE_R),
             reinterpret_cast<__ubuf__ uint16_t*>(col31Mask), uint8_t(17), 1, 1, 1, 8, 8, 8);
        vand(reinterpret_cast<__ubuf__ uint16_t*>(vOE_R), reinterpret_cast<__ubuf__ uint16_t*>(vOE_R),
             reinterpret_cast<__ubuf__ uint16_t*>(col31Mask), uint8_t(17), 1, 1, 1, 8, 8, 8);

        if (s == 0) {
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
        }
        const auto* cw = wUb + wLead + chOff * 25;
        PipeBarrier<PIPE_V>();
        set_vector_mask(0, ~uint64_t(0));
        { float t = cw[2];  vmuls(acc0Ptr, vEE,        t, uint8_t(16), 1, 1, 8, 8); }
        { float t = cw[0];  vmuls(acc1Ptr, vEE_L,      t, uint8_t(16), 1, 1, 8, 8); }
        { float t = cw[12]; vmuls(acc2Ptr, vEE   + 32, t, uint8_t(16), 1, 1, 8, 8); }
        { float t = cw[10]; vmuls(acc3Ptr, vEE_L + 32, t, uint8_t(16), 1, 1, 8, 8); }
        PipeBarrier<PIPE_V>();
        { float t = cw[3];  vaxpy(acc0Ptr, vEO,        t, uint8_t(16), 1, 1, 8, 8); }
        { float t = cw[1];  vaxpy(acc1Ptr, vEO_L,      t, uint8_t(16), 1, 1, 8, 8); }
        { float t = cw[13]; vaxpy(acc2Ptr, vEO   + 32, t, uint8_t(16), 1, 1, 8, 8); }
        { float t = cw[11]; vaxpy(acc3Ptr, vEO_L + 32, t, uint8_t(16), 1, 1, 8, 8); }
        PipeBarrier<PIPE_V>();
        { float t = cw[7];  vaxpy(acc0Ptr, vOE,        t, uint8_t(16), 1, 1, 8, 8); }
        { float t = cw[4];  vaxpy(acc1Ptr, vEE_R,      t, uint8_t(16), 1, 1, 8, 8); }
        { float t = cw[17]; vaxpy(acc2Ptr, vOE   + 32, t, uint8_t(16), 1, 1, 8, 8); }
        { float t = cw[14]; vaxpy(acc3Ptr, vEE_R + 32, t, uint8_t(16), 1, 1, 8, 8); }
        PipeBarrier<PIPE_V>();
        { float t = cw[8];  vaxpy(acc0Ptr, vOO,        t, uint8_t(16), 1, 1, 8, 8); }
        { float t = cw[5];  vaxpy(acc1Ptr, vOE_L,      t, uint8_t(16), 1, 1, 8, 8); }
        { float t = cw[18]; vaxpy(acc2Ptr, vOO   + 32, t, uint8_t(16), 1, 1, 8, 8); }
        { float t = cw[15]; vaxpy(acc3Ptr, vOE_L + 32, t, uint8_t(16), 1, 1, 8, 8); }
        PipeBarrier<PIPE_V>();
        { float t = cw[20]; vaxpy(acc0Ptr, vEE_L + 64, t, uint8_t(16), 1, 1, 8, 8); }
        { float t = cw[6];  vaxpy(acc1Ptr, vOO_L,      t, uint8_t(16), 1, 1, 8, 8); }
        { float t = cw[16]; vaxpy(acc3Ptr, vOO_L + 32, t, uint8_t(16), 1, 1, 8, 8); }
        if constexpr (HasBias) {
            float bv = bUb[bLead + chOff];
            vadds(acc2Ptr, acc2Ptr, bv, uint8_t(16), 1, 1, 8, 8);
        }
        PipeBarrier<PIPE_V>();
        { float t = cw[21]; vaxpy(acc0Ptr, vEO_L + 64, t, uint8_t(16), 1, 1, 8, 8); }
        { float t = cw[9];  vaxpy(acc1Ptr, vOE_R,      t, uint8_t(16), 1, 1, 8, 8); }
        { float t = cw[19]; vaxpy(acc3Ptr, vOE_R + 32, t, uint8_t(16), 1, 1, 8, 8); }
        PipeBarrier<PIPE_V>();
        { float t = cw[24]; vaxpy(acc0Ptr, vEE_R + 64, t, uint8_t(16), 1, 1, 8, 8); }
        { float t = cw[22]; vaxpy(acc1Ptr, vEE   + 64, t, uint8_t(16), 1, 1, 8, 8); }
        vadd(acc2Ptr, acc2Ptr, acc3Ptr, uint8_t(16), 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        { float t = cw[23]; vaxpy(acc1Ptr, vEO   + 64, t, uint8_t(16), 1, 1, 8, 8); }
        vadd(acc0Ptr, acc0Ptr, acc2Ptr, uint8_t(16), 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vadd(acc0Ptr, acc0Ptr, acc1Ptr, uint8_t(16), 1, 1, 1, 8, 8, 8);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(yGm + int64_t(baseCh + chOff) * 1024),
                        reinterpret_cast<__ubuf__ void*>(acc0Ptr),
                        0, uint16_t(1), uint16_t(128), uint16_t(0), uint16_t(0));
    }
    set_mask_norm();
    set_vector_mask(uint64_t(-1), uint64_t(-1));
}

#endif
