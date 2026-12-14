#ifndef DW_STANDARD_PLAN_H
#define DW_STANDARD_PLAN_H
#include <algorithm>
#include <cstdint>
#include "../op_kernel/depthwise_conv2_d_tiling_data.h"
struct DwPlanShape {int64_t n,c,h,w,kh,kw,s,p,d,half,bias;};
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
static inline bool DwChannelOrderEligible(const DwHeader& h){
    const int64_t count=(h.n*h.c+h.coreCount-1)/h.coreCount,maxChannels=(count+h.n-2)/h.n+1;
    return h.w==64 && h.n>1 && count>=4 && maxChannels*9<=240 && maxChannels<=32;
}
static inline bool DwDensePairEligible(const DwHeader& h){
    return DwHalfPairEligible(h) && h.w*2%64==0 && h.h*h.w>=1024;
}
static inline bool DwPaddedWindowEligible(const DwHeader& h){
    const int64_t tasks=(h.n*h.c+h.coreCount-1)/h.coreCount,channels=(tasks+h.n-2)/h.n+1;
    return h.w>32 && h.w<=64 && h.w%16>=h.dilation && h.h<=128 && channels*9<=240 && channels<=32;
}
static inline bool DwGatherPaddedEligible(const DwHeader& h){
    const int64_t tasks=(h.n*h.c+h.coreCount-1)/h.coreCount,channels=(tasks+h.n-2)/h.n+1;
    return h.w>32 && h.w<=64 && h.h<=(h.w<=48?128:96) && channels*9<=240 && channels<=32;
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
static inline int64_t DwSpatialBtSelectAicChannels(const DwHeader& d, int64_t cubeCores){
    int64_t aicChannels = d.c;
    if(d.h == 64 && d.w == 64 && d.n >= 2 && d.c >= 2){
        const int64_t aivCores = 2 * cubeCores;
        const int64_t totalPlanes = d.c * d.n;
        int64_t aivCh = 0;
        // Prefer an exact multiple of cubeCores near target AIC ratio so every Cube
        // core owns complete disjoint channels (zero cross-block overlap, zero remainder).
        // Wide-64 Cube (ND2NZ + 3x1 img2colv2 M=64,K=192,N=64 + Fixpipe NZ2ND) is ~3x
        // faster per plane in MTE1, so ~75% AIC / ~25% AIV balances Cube and Vector.
        bool snappedCube = false;
        if(d.c >= cubeCores){
            const int64_t targetPct = 71;
            const int64_t maxDiffPct = 10;
            const int64_t k = (d.c * targetPct + 50 * cubeCores) / (100 * cubeCores);
            const int64_t candAic = k * cubeCores;
            const int64_t diff = candAic * 100 > d.c * targetPct ? (candAic * 100 - d.c * targetPct) : (d.c * targetPct - candAic * 100);
            const int64_t maxKPlanes = (d.c <= 256 && (d.c % 16) == 0 && d.n <= 12) ? 50 : 40;
            if(k >= 1 && candAic < d.c && diff <= d.c * maxDiffPct && k * d.n <= maxKPlanes && k <= 24){
                aivCh = d.c - candAic;
                snappedCube = true;
            }
        }
        if(!snappedCube){
            const int64_t targetAivPlanes = (totalPlanes * 53) / 100;
            const int64_t alignUnit = (d.n % 2 == 0) ? (2 * aivCores) : aivCores;
            int64_t g = alignUnit, b = d.n;
            while(b != 0){ const int64_t t = g % b; g = b; b = t; }
            const int64_t lcmStep = (alignUnit / g) * d.n;
            aivCh = targetAivPlanes / d.n;
            if(lcmStep <= targetAivPlanes){
                const int64_t snappedPlanes = (targetAivPlanes / lcmStep) * lcmStep;
                if((targetAivPlanes - snappedPlanes) * 10 <= totalPlanes){
                    aivCh = snappedPlanes / d.n;
                }
            }
        }
        if(aivCh >= 1 && aivCh < d.c){
            const int64_t aivPlanes = aivCh * d.n;
            const int64_t maxAivPlanes = (aivPlanes + aivCores - 1) / aivCores;
            const int64_t maxAivCh = (maxAivPlanes + d.n - 2) / d.n + 1;
            if(maxAivCh * 9 <= 240 && maxAivCh <= 32){
                aicChannels = d.c - aivCh;
            }
        }
    }
    return aicChannels;
}
#include "../op_kernel/depthwise_conv2_d_tiling_data.h"
static int DwPlan(const DwPlanShape& q,DepthwiseConv2DTilingData& result,int64_t cores){
    DwHeader d{};d.n=q.n;d.c=q.c;d.h=q.h;d.w=q.w;d.kh=q.kh;d.kw=q.kw;d.stride=q.s;d.pad=q.p;d.dilation=q.d;d.hasBias=q.bias;
    const bool fp16=q.half!=0;
    if(d.n<1||d.n>4096||d.c<1||d.c>4096||d.h<1||d.h>1024||d.w<1||d.w>1024||d.kh<1||d.kh>15||d.kw<1||d.kw>15||d.kh>d.h||d.kw>d.w||d.stride<1||d.pad<0||d.dilation<1)return -1;
    const int64_t hn=d.h+2*d.pad-d.dilation*(d.kh-1)-1,wn=d.w+2*d.pad-d.dilation*(d.kw-1)-1;if(hn<0||wn<0)return -1;
    d.oh=hn/d.stride+1;d.ow=wn/d.stride+1;
    // This local candidate targets the verified40AIV Ascend910B3 board.
    // A launch with fewer owners than simulator capacity remains numerically complete.
    if(cores<1 || cores>40)return -1;
    d.tileWidth=256; d.widthTiles=(d.ow+d.tileWidth-1)/d.tileWidth;
    const int64_t alignment=32/(fp16?2:4);
    const int64_t width=std::min<int64_t>(256,d.ow);
    const int64_t pitch=(width+alignment-1)/alignment*alignment;
    d.fastPath=(d.stride<=2 && d.pad<=2 && d.dilation<=2 && d.kh<=5 && d.kw<=5 && d.ow<=128);
    if(d.fastPath) {
        d.outputPitch=(d.ow+alignment-1)/alignment*alignment;
        d.fillerStart=std::max<int64_t>(d.w+d.pad,(d.ow-1)*d.stride+(d.kw-1)*d.dilation+1);
        const int64_t needed=std::max<int64_t>(d.w+2*d.pad,d.fillerStart+d.outputPitch-d.ow);
        d.inputPitch=(needed+alignment-1)/alignment*alignment;
        d.tileRows=std::min<int64_t>(64,2048/d.outputPitch);
        while(d.tileRows>1) {
            d.patchRows=(d.tileRows-1)*d.stride+(d.kh-1)*d.dilation+1;
            d.packStride=(d.patchRows+d.stride-1)/d.stride*d.outputPitch;
            if(d.patchRows*d.inputPitch<=8192 && d.packStride*d.kw*d.stride<=16000)break;
            d.tileRows=(d.tileRows+1)/2;
        }
        d.patchRows=(d.tileRows-1)*d.stride+(d.kh-1)*d.dilation+1;
        d.packStride=(d.patchRows+d.stride-1)/d.stride*d.outputPitch;
        if(d.patchRows*d.inputPitch>8192 || d.packStride*d.kw*d.stride>16000)d.fastPath=0;
    }
    if(d.fastPath && d.stride==1) {
        d.fastPath=2;d.inputPitch=d.outputPitch;
        d.tileRows=std::min<int64_t>(64,4096/d.outputPitch);
        while(d.tileRows>1) {
            d.patchRows=d.tileRows+(d.kh-1)*d.dilation;
            d.packStride=d.patchRows*d.outputPitch;
            if(d.packStride<=8192 && d.packStride*d.kw<=16000)break;
            d.tileRows=(d.tileRows+1)/2;
        }
        d.patchRows=d.tileRows+(d.kh-1)*d.dilation;d.packStride=d.patchRows*d.outputPitch;
        if(d.packStride>8192 || d.packStride*d.kw>16000)d.fastPath=0;
    }
    const int64_t inputPlane=d.h*d.w,inputAligned=(inputPlane+alignment-1)/alignment*alignment;
    const bool planeDomain=((d.kh==1 && d.kw==1)||(d.kh==3 && d.kw==3)||(d.kh==5 && d.kw==5)) && d.dilation<=2 && d.pad<=4 && d.oh<=255 && d.oh*d.ow<=4096 && inputPlane<=4096;
    if(planeDomain && ((d.stride==1 && d.oh==d.h && d.ow==d.w && d.w%8==0 && d.w<=64) ||
        (d.stride==2 && d.w%16==0 && d.ow==d.w/2 && d.ow<=64))) {
        const int64_t view=d.stride==1?inputAligned:inputPlane/2;
        if(view*d.kw<=16000) {
            d.fastPath=3;d.tileRows=d.oh;d.packStride=view;d.inputPitch=inputAligned;d.outputPitch=d.ow;
        }
    }
    const int64_t paddedOutput=(d.ow+alignment-1)/alignment*alignment;
    const int64_t paddedFiller=std::max<int64_t>(d.w+d.pad,(d.ow-1)*d.stride+(d.kw-1)*d.dilation+1);
    const int64_t paddedNeeded=std::max<int64_t>(d.w+d.pad,paddedFiller+paddedOutput-d.ow);
    const int64_t paddedInput=(paddedNeeded+alignment-1)/alignment*alignment;
    const bool paddedDomain=((d.kh==1 && d.kw==1)||(d.kh==3 && d.kw==3)||(d.kh==5 && d.kw==5)) &&
        d.stride<=2 && d.dilation<=2 && d.pad<=4 && d.ow<=64 && d.oh<=255 &&
        d.h*paddedInput<=8192 && ((d.h+d.stride-1)/d.stride)*paddedOutput*d.kw*d.stride<=16000 && d.oh*paddedOutput<=8192;
    if(d.fastPath!=3 && paddedDomain) {
        d.fastPath=4;d.tileRows=d.oh;d.inputPitch=paddedInput;d.outputPitch=paddedOutput;
        d.packStride=(d.h+d.stride-1)/d.stride*paddedOutput;d.patchRows=d.h;d.fillerStart=paddedFiller;
    }
    if(d.fastPath==3) {
        const int64_t span=std::max<int64_t>(inputPlane+d.pad,(d.kw-1)*d.dilation+(inputPlane/d.stride-1)*d.stride+1);
        d.inputPitch=(span+alignment-1)/alignment*alignment;
        d.packStride=(d.h+d.stride-1)/d.stride*d.ow;
    }
    if(!d.fastPath)d.tileRows=std::min<int64_t>(8,256/pitch);
    d.heightTiles=(d.oh+d.tileRows-1)/d.tileRows;
    d.taskCount=d.n*d.c*d.heightTiles*d.widthTiles;
    d.coreCount=std::min(cores,d.taskCount);
    auto* dst=&result;
    dst->h=d;
    if(d.fastPath==1 || d.fastPath==4) {
        for(int parity=0;parity<d.stride;++parity) for(int kw=0;kw<d.kw;++kw) for(int word=0;word<256;++word) {
            uint32_t bits=0;
            for(int bit=0;bit<32;++bit) {
                const int64_t at=word*32+bit,row=at/d.inputPitch,col=at%d.inputPitch;
                const int64_t delta=col-kw*d.dilation;
                const bool value=delta>=0 && delta%d.stride==0 && delta/d.stride<d.ow;
                const bool filler=col>=d.fillerStart && col<d.fillerStart+d.outputPitch-d.ow;
                if(row<d.patchRows && ((d.fastPath==4 && !fp16 && d.stride==2 && d.h*d.outputPitch<=4096) || row%d.stride==parity) && (value || filler))bits|=uint32_t(1)<<bit;
            }
            dst->masks[(parity*d.kw+kw)*256+word]=bits;
        }
    }
    if(d.fastPath==3) {
        const int64_t selectedCount=inputPlane/d.stride;
        for(int parity=0;parity<d.stride;++parity)for(int kw=0;kw<d.kw;++kw)for(int word=0;word<256;++word) {
            uint32_t bits=0;
            for(int bit=0;bit<32;++bit) {
                const int64_t at=word*32+bit,delta=at-kw*d.dilation;
                if(delta>=0 && delta%d.stride==0 && delta/d.stride<selectedCount &&
                    ((!fp16 && d.stride==2) || (delta/d.stride/d.ow)%d.stride==parity))bits|=uint32_t(1)<<bit;
            }
            dst->masks[(parity*d.kw+kw)*256+word]=bits;
        }
    }
    
    int64_t algorithm=(d.fastPath==3 && d.kh==3 && d.kw==3 && d.stride==1 && d.pad==1 && d.dilation==1)?6:d.fastPath;
    if(fp16 && d.fastPath==4 && d.kh==3 && d.kw==3 && d.stride==1 && d.pad==1 && d.dilation==1 &&
       d.oh==d.h && d.ow==d.w && d.outputPitch-d.w+1<16 && d.h*d.outputPitch*3<=16000 && d.oh*d.outputPitch<=8192)algorithm=7;
    if(fp16) {
        if(d.fastPath==4)algorithm=10;
    }
    if(!fp16 && algorithm==6 && d.n*d.c<=cores && d.h*d.w<=512)algorithm=15;
    const int64_t tinyPitch=(d.ow+15)/16*16;
    const int64_t tinySpan=std::max<int64_t>(d.h*d.w+d.pad,(d.h-1)*d.w+d.ow-1+2*d.dilation+1),tinyRaw=(tinySpan+15)/16*16;
    if(fp16 && (d.fastPath==3 || d.fastPath==4) && d.kh==3 && d.kw==3 && d.stride==1 && d.pad<=2 && d.dilation<=2 &&
       d.n*d.c<=2*cores && d.h*tinyPitch<=1024 && d.oh*tinyPitch<=1024 && tinyRaw<=2048) {
        algorithm=15;d.outputPitch=tinyPitch;d.inputPitch=tinyRaw;
        const int64_t count=d.h*tinyPitch,lanes=d.oh*tinyPitch,maskWords=((lanes+31)/32+7)/8*8;
        d.tileWidth=maskWords;dst->h=d;
        for(int64_t j=0;j<count;++j)dst->masks[j]=uint32_t(((j/tinyPitch)*d.w+std::min<int64_t>(j%tinyPitch,d.ow-1))*2);
        for(int64_t j=0;j<maskWords;++j)dst->masks[count+j]=0;
        for(int64_t j=0;j<lanes;++j)if(j%tinyPitch<d.ow)dst->masks[count+j/32]|=uint32_t(1)<<(j%32);
    }
    if(d.fastPath==3 && d.kh==3 && d.kw==3 && d.stride==1 && d.pad==2 && d.dilation==2 && algorithm!=15)algorithm=14;
    const int64_t combinedGatherSpan=std::max<int64_t>(d.h*d.w+d.pad,(d.h-1)*d.w+2*(d.ow-1)+(d.kw-1)*d.dilation+1);
    const int64_t combinedRawSpan=(combinedGatherSpan+7)/8*8;
    if(!fp16 && d.stride==2 && d.packStride<=2048 && combinedRawSpan<=8192 &&
       (d.fastPath==4 || (d.fastPath==3 && d.ow<=16))) {
        algorithm=13;d.inputPitch=combinedRawSpan;dst->h=d;
    }
    if(fp16 && algorithm==10) {
        const int64_t words=((d.h*d.inputPitch+31)/32+7)/8*8;
        if(words<256){for(int64_t id=0;id<d.kw*d.stride;++id)for(int64_t j=0;j<words;++j)dst->masks[id*words+j]=dst->masks[id*256+j];algorithm=12;d.tileWidth=words;dst->h=d;}
    }
    const int64_t windowLanes=(d.h*d.w+15)/16*16;
    if(fp16 && (d.fastPath==3 || d.fastPath==4) && d.kh==3 && d.kw==3 && d.stride==1 &&
       d.pad==d.dilation && d.dilation<=2 && d.oh==d.h && d.ow==d.w &&
       d.h*d.w>=1024 && windowLanes<=4320 && d.w%16!=0){
        algorithm=20;d.packStride=windowLanes;d.tileWidth=((windowLanes+31)/32+7)/8*8;
        const int64_t total=d.n*d.c,available=std::min<int64_t>(cores,total),maxTasks=(total+available-1)/available;
        d.coreCount=(total+maxTasks-1)/maxTasks;
        for(int64_t id=0;id<9;++id){
            for(int64_t j=0;j<d.tileWidth;++j)dst->masks[id*d.tileWidth+j]=0;
            for(int64_t j=0;j<d.h*d.w;++j){const int64_t row=j/d.w+id/3*d.dilation-d.pad,col=j%d.w+id%3*d.dilation-d.pad;
                if(row>=0 && row<d.h && col>=0 && col<d.w)dst->masks[id*d.tileWidth+j/32]|=uint32_t(1)<<(j%32);}
        }
        dst->h=d;
    }
    const int64_t mergedStencilPitch=d.w<=32?32:d.w<=64?64:80;
    if(!fp16 && d.kh==d.kw && (d.kh==3 || d.kh==5) && d.stride==2 && d.pad==d.kh/2 && d.dilation==1 &&
       d.w>=16 && d.w<=80 && d.h<=64 && d.w==mergedStencilPitch){
        algorithm=d.w<=32?29+(d.kh==5)+(d.h<=32?2:0):(d.w<=64?21:23)+(d.kh==5)+(d.h<=32?4:0);d.taskCount=d.n*d.c;
        const int64_t available=std::min<int64_t>(cores,d.taskCount),maxTasks=(d.taskCount+available-1)/available;
        d.coreCount=maxTasks==2?(d.taskCount+1)/2:available;dst->h=d;
    }
    if(fp16 && d.kh==3 && d.kw==3 && d.stride==1 && d.pad==d.dilation && d.dilation<=2 &&
       d.w%16==0 && d.w<=64 && d.h<=64 && d.h*d.w>=512 && d.h*d.w<=4096){
        algorithm=32+(d.w/16-1)*4+(d.h>32?2:0)+(d.dilation-1);
        d.taskCount=d.n*d.c;
        const int64_t available=std::min<int64_t>(cores,d.taskCount);
        const int64_t maxTasks=(d.taskCount+available-1)/available;
        d.coreCount=maxTasks==2?(d.taskCount+1)/2:available;
        if(d.n%2==0){
            const int64_t pairs=d.taskCount/2,maxPairs=(pairs+d.coreCount-1)/d.coreCount,batches=d.n/2;
            const int64_t maxChannels=(maxPairs+batches-2)/batches+1;
            if(d.h*d.w>2048 && pairs>=d.coreCount && maxPairs>=2 && pairs%maxPairs==0 && maxChannels*9<=240 && maxChannels<=32)
                d.coreCount=pairs/maxPairs;
        }
        dst->h=d;
    }
    if(!fp16 && d.kh==3 && d.kw==3 && d.stride==2 && d.pad==1 && d.dilation==1 &&
       d.w*sizeof(float)==256 && d.h>32 && d.h<=64){
        algorithm=48;d.taskCount=d.n*d.c;
        const int64_t available=std::min<int64_t>(cores,d.taskCount),maxTasks=(d.taskCount+available-1)/available;
        d.coreCount=(d.taskCount+maxTasks-1)/maxTasks;
        for(int64_t i=0;i<272;++i)dst->masks[i]=0;
        for(int64_t parity=0;parity<2;++parity)for(int64_t row=0;row<32;++row)for(int64_t col=0;col<32;++col){
            const int64_t at=7+(2*row+parity)*64+2*col;
            dst->masks[parity*136+at/32]|=uint32_t(1)<<(at%32);
        }
        dst->h=d;
    }
    if(!fp16 && d.kh==3 && d.kw==3 && d.stride==2 && d.pad==1 && d.dilation==1 &&
       d.w>64 && d.w<80 && d.h>32 && d.h<=64){
        algorithm=53;d.taskCount=d.n*d.c;d.coreCount=std::min<int64_t>(cores,d.taskCount);
        const int64_t indexSpan=(d.oh*40+63)/64*64;
        for(int64_t kw=0;kw<3;++kw)for(int64_t i=0;i<indexSpan;++i){
            const int64_t row=i/40,col=i%40,iy=2*row,ix=2*col-1+kw;
            const bool valid=iy<d.h && col<d.ow && ix>=0 && ix<d.w;
            dst->masks[kw*indexSpan+i]=valid?uint32_t((8+iy*d.w+ix)*4):uint32_t(5120*4);
        }
        for(int64_t i=0;i<40;++i)dst->masks[3*indexSpan+i]=0;
        for(int64_t i=0;i<indexSpan;++i)if(i/40<d.oh && i%40<d.ow)dst->masks[3*indexSpan+i/32]|=uint32_t(1)<<(i%32);
        dst->h=d;
    }
    if(!fp16 && algorithm==6 && d.h<=255 && d.w<=255){
        const int64_t total=d.n*d.c,maxTasks=(total+d.coreCount-1)/d.coreCount;
        if(maxTasks<=d.c && maxTasks<=448)algorithm=54;
    }
    if(algorithm==20 && DwThreeWindowEligible(d)){
        const int64_t span=d.h*d.w+2*d.dilation+2*d.dilation*(d.w-1),words=((span+31)/32+7)/8*8,base=9*d.tileWidth;
        for(int part=0;part<2;++part){
            const int64_t drop=(part+1)*d.dilation;
            for(int64_t j=0;j<words;++j){const int64_t at=j*32;
                dst->masks[base+part*words+j]=at>=drop?0xffffffffU:(at+32<=drop?0U:0xffffffffU<<(drop-at));}
        }
    }
    if(algorithm==54 && d.w==64){
        const int64_t words=((d.h*d.w+1+31)/32+7)/8*8;
        for(int64_t i=0;i<words;++i)dst->masks[i]=0xffffffffU;
        dst->masks[0]=0xfffffffeU;
    }
    if(fp16 && d.kh==3 && d.kw==3 && d.stride==1 && d.pad==d.dilation && d.dilation<=2 &&
       (d.w==32 || d.w==64) && d.h<=64 && d.h*d.w>=1024 && d.h*d.w<=2048 &&
       d.n>=8 && d.n<=16 && d.n%2==0 && d.c<=cores && 5*d.c>=4*cores){
        algorithm=56;
        d.coreCount=d.c;
        dst->h=d;
    }
    if(fp16 && d.kh==3 && d.kw==3 && d.stride==1 && d.pad==1 && d.dilation==1 &&
       d.h>=16 && d.h<=64 && d.w>=16 && d.w<=64 && d.w%16==0 && (d.h*d.w)%256==0 &&
       d.h*d.w>=2048 && d.h*d.w<=4096 && cores>=2 && d.n<=65535 && d.c<=65535){
        const int64_t cubeCores = cores / 2;
        const int64_t totalPlanes = d.n * d.c;
        if(totalPlanes >= 16 * cubeCores){
            const int64_t aicChannels = DwSpatialBtSelectAicChannels(d, cubeCores);
            const int64_t aicPlanes = d.n * aicChannels;
            const int64_t maxPlanes = (aicPlanes + cubeCores - 1) / cubeCores;
            const int64_t maxCh = (maxPlanes + d.n - 2) / d.n + 1;
            const int64_t maxL1ImgBytes = (d.h == 64 && d.w == 64 && d.c <= 256 && (d.c % 16) == 0 && d.n <= 12 && (aicChannels % cubeCores) == 0) ? 409600 : 327680;
            if(maxCh <= DwSpatialBtMaxChannelsPerCube && maxPlanes * d.h * d.w * 2 <= maxL1ImgBytes){
                d.taskCount = totalPlanes;
                d.coreCount = cubeCores;
                dst->h = d;
                return DwSpatialBtMode;
            }
        }
    }
    if(fp16 && d.kh==3 && d.kw==3 && d.stride==1 && d.pad==1 && d.dilation==1 &&
       d.h>=16 && d.h<=80 && d.w>48 && d.w<=64 && d.h*d.w>2048 && (d.h!=64 || d.w!=64) &&
       cores>=2 && d.n<=65535 && d.c<=65535){
        const int64_t cubeCores = cores / 2;
        const int64_t aicChannels = DwSpatialBtSelectAicChannels(d, cubeCores);
        const int64_t aicPlanes = d.n * aicChannels;
        const int64_t maxPlanes = (aicPlanes + cubeCores - 1) / cubeCores;
        const int64_t maxCh = (maxPlanes + d.n - 2) / d.n + 1;
        const int64_t mPad = (d.h + 15) / 16 * 16;
        const int64_t planeL1Bytes = mPad * 64 * 2;
        if(aicPlanes >= cubeCores && maxCh <= DwSpatialBtMaxChannelsPerCube && maxPlanes * planeL1Bytes <= 409600){
            d.taskCount = d.n * d.c;
            d.coreCount = cubeCores;
            dst->h = d;
            return DwSpatialBtMode;
        }
    }
    if(fp16 && d.kh==3 && d.kw==3 && d.stride==1 && d.pad==1 && d.dilation==1 &&
       d.c%16==0 && d.h>=16 && d.h<=128 && d.w>=16 && d.w<=128 && d.h*d.w>2048 && d.h*d.w<=4320 && d.n*(d.c/16)<=20){
        for(int id=0;id<9;++id)for(int row=0;row<16;++row)for(int col=0;col<16;++col)
            dst->masks[id*256+row*16+col]=uint32_t((row==col?row*9+id:144)*2);
        for(int i=0;i<144;++i)dst->masks[2304+i]=uint32_t(((i%16)*9+i/16)*2);
        for(int i=0;i<72;++i)dst->masks[2448+i]=0;
        for(int tap=0;tap<9;++tap)for(int row=0;row<16;++row){
            const int at=tap*256+row*17;
            dst->masks[2448+at/32]|=uint32_t(1)<<(at%32);
        }
        d.taskCount=d.n*(d.c/16);d.coreCount=d.taskCount;dst->h=d;return 202;
    }
    return int(algorithm*2+(fp16?0:1));
}

static int DwSelectImplementation(int mode,const DwHeader& header,uint64_t* packet){
    const bool staticFamily=header.n>=2 && header.n<=16 && (header.n&(header.n-1))==0 &&
        header.c>=64 && header.c<=512 && (header.c&(header.c-1))==0;
    if(staticFamily && header.h==64 && header.coreCount==40){
        const int batchLog=header.n==2?0:header.n==4?1:header.n==8?2:3;
        const int channelLog=header.c==64?0:header.c==128?1:header.c==256?2:3;
        const int offset=(batchLog*4+channelLog)*2+(header.hasBias!=0);
        if(mode==92 && DwDensePairEligible(header) && !DwHalfPairTailEligible(header))return 190+offset;
        if(mode==109 && DwChannelOrderEligible(header))return 222+offset;
    }

    if(mode==31 && header.n==1 && header.c==header.coreCount && header.c<=20 && header.h==8 && header.w==8 && header.kh==3 && header.kw==3 && header.stride==1 && header.pad==1 && header.dilation==1 && header.hasBias==0)return 182;
    if(mode==31 && header.n==1 && header.c==header.coreCount && header.c<=20 && header.h==8 && header.w==8 && header.kh==3 && header.kw==3 && header.stride==1 && header.pad==1 && header.dilation==1 && header.hasBias==1)return 183;
    if(mode==31 && header.n==1 && header.c==header.coreCount && header.c<=40 && (header.c%2)==0 && header.h==16 && header.w==16 && header.kh==3 && header.kw==3 && header.stride==1 && header.pad==1 && header.dilation==1 && header.hasBias==0)return 184;
    if(mode==31 && header.n==1 && header.c==header.coreCount && header.c<=40 && (header.c%2)==0 && header.h==16 && header.w==16 && header.kh==3 && header.kw==3 && header.stride==1 && header.pad==1 && header.dilation==1 && header.hasBias==1)return 185;
    if((mode==59 || mode==63) && header.n==2 && header.c==header.coreCount && header.c<=40 && (header.c%2)==0 && header.h==32 && header.w==32 && header.hasBias==0 && DwStencilCopyEligible(header))return 186;
    if((mode==59 || mode==63) && header.n==2 && header.c==header.coreCount && header.c<=40 && (header.c%2)==0 && header.h==32 && header.w==32 && header.hasBias==1 && DwStencilCopyEligible(header))return 187;
    if((mode==59 || mode==63) && header.n==2 && header.c==header.coreCount && header.c<=40 && header.h==64 && header.w==32 && header.hasBias==0 && DwStencilCopyEligible(header))return 188;
    if((mode==59 || mode==63) && header.n==2 && header.c==header.coreCount && header.c<=40 && header.h==64 && header.w==32 && header.hasBias==1 && DwStencilCopyEligible(header))return 189;

if(mode==DwSpatialBtMode){
    const int64_t aicChannels = DwSpatialBtSelectAicChannels(header, header.coreCount);
    const int64_t aicPlanes = header.n * aicChannels;
    const int64_t minPlanes = aicPlanes / header.coreCount;
    const int64_t maxPlanes = (aicPlanes + header.coreCount - 1) / header.coreCount;
    const int64_t maxCh = (maxPlanes + header.n - 2) / header.n + 1;
    packet[0] = uint64_t(header.n) | (uint64_t(header.c) << 16) | (uint64_t(header.h) << 32) |
        (uint64_t(header.w) << 40) | (uint64_t(header.coreCount) << 48) | (uint64_t(header.hasBias != 0) << 56);
    packet[1] = uint64_t(maxCh) | (uint64_t(aicChannels) << 16);
    if (header.h == 64 && header.w == 64 && minPlanes >= header.n &&
        aicChannels < header.c && header.c <= 256 && (header.c % 16) == 0 &&
        (((aicChannels % header.coreCount) == 0 && header.n <= 12 && maxCh <= 24 && maxPlanes <= 50) ||
         (maxCh <= 14 && maxPlanes <= 40))) {
        return header.hasBias != 0 ? 374 : 373;
    }
    if (header.h >= 16 && header.h <= 80 && header.w > 48 && header.w <= 64 &&
        (header.h != 64 || header.w != 64) && aicChannels >= 1 && aicChannels <= header.c && maxCh <= 24) {
        return header.hasBias != 0 ? 378 : 377;
    }
    return 372;
}
if(mode==202){
    const uint64_t cubeAttrs=uint64_t(header.n)|(uint64_t(header.c)<<16)|(uint64_t(header.h)<<32)|(uint64_t(header.w)<<40)|(uint64_t(header.coreCount)<<48)|(uint64_t(header.hasBias!=0)<<56);
    if(header.h*header.w>2048 && header.h*header.w<=4320){packet[0]=uint64_t(cubeAttrs);return 1;}
    else {packet[0]=uint64_t(cubeAttrs);return 2;}
    return 0;
}

uint64_t halfAttrs=0;
if((mode>=64 && mode<=94 && mode%2==0) || mode==112){
    if(header.n>65535 || header.c>65535 || header.h>255 || header.coreCount>255)return -1;
    halfAttrs=uint64_t(header.n)|(uint64_t(header.c)<<16)|(uint64_t(header.h)<<32)|(uint64_t(header.coreCount)<<40)|(uint64_t(header.hasBias!=0)<<48);
}


uint64_t attributes=0;
if(mode==43 || mode==45 || mode==47 || mode==49 || mode==51 || mode==53 || mode==55 || mode==57 || mode==59 || mode==61 || mode==63 || mode==65 || mode==97 || mode==107 || mode==109){
    if(header.n>65535 || header.c>65535 || header.h>255 || header.w>255 || header.coreCount>127)return -1;
    attributes=uint64_t(header.n)|(uint64_t(header.c)<<16)|(uint64_t(header.h)<<32)|(uint64_t(header.w)<<40)|
        (uint64_t((header.coreCount<<1)|(header.hasBias!=0))<<48);
}

uint64_t params[6]={};bool representable=true;
const bool n1Planned=header.n==1 && header.coreCount>0 && header.c/header.coreCount<256;
const uint64_t n1Attributes=n1Planned?((attributes&~uint64_t(65535))|uint64_t(header.c/header.coreCount)|(uint64_t(header.c%header.coreCount)<<8)):attributes;

const int64_t encodedFields[]={header.n,header.c,header.h,header.w,header.kh,header.kw,header.oh,header.ow,header.stride,header.pad,header.dilation,header.hasBias,header.tileRows,header.heightTiles,header.fastPath,header.inputPitch,header.outputPitch,header.packStride,header.patchRows,header.fillerStart,header.tileWidth,header.widthTiles,header.taskCount,header.coreCount};
for(int i=0;i<24;++i){const auto v=encodedFields[i];if(v<0 || v>65535){representable=false;break;}params[i/4]|=uint64_t(v)<<((i%4)*16);}

uint64_t windowAttrs=0,windowOwnerParams=0;
if(mode==40 || mode==110){
    if(header.n<1 || header.n>8191 || header.c<1 || header.c>8191 || header.h<1 || header.h>255 ||
       header.w<1 || header.w>127 || header.coreCount<1 || header.coreCount>63 || header.dilation<1 || header.dilation>2 ||
       header.packStride<1 || header.packStride>8191)return -1;
    windowAttrs=uint64_t(header.n)|(uint64_t(header.c)<<13)|(uint64_t(header.h)<<26)|(uint64_t(header.w)<<34)|
        (uint64_t(header.coreCount)<<41)|(uint64_t(header.hasBias!=0)<<47)|(uint64_t(header.dilation-1)<<48)|
        (uint64_t(header.packStride)<<49);
    const uint64_t tasks=uint64_t(header.n)*uint64_t(header.c),cores=uint64_t(header.coreCount);
    windowOwnerParams=(tasks/cores)|((tasks%cores)<<32);
}

uint64_t packed0=0,packed1=0;
if(mode==30 || mode==31){
    const int64_t fields[]={header.n,header.c,header.h,header.w,header.oh,header.ow,header.outputPitch,header.coreCount};
    for(int i=0;i<8;++i){if(fields[i]<0 || fields[i]>255)return -1;packed0|=uint64_t(fields[i])<<(i*8);}
    if(header.inputPitch<0 || header.inputPitch>65535 || header.tileWidth<0 || header.tileWidth>65535 ||
       header.pad<0 || header.pad>255 || header.dilation<0 || header.dilation>255 || header.hasBias<0 || header.hasBias>255)return -1;
    packed1=uint64_t(header.inputPitch)|(uint64_t(header.tileWidth)<<16)|(uint64_t(header.pad)<<32)|(uint64_t(header.dilation)<<40)|(uint64_t(header.hasBias)<<48);
}
switch(mode){
case 0:if(representable){packet[0]=uint64_t(params[0]);packet[1]=uint64_t(params[1]);packet[2]=uint64_t(params[2]);packet[3]=uint64_t(params[3]);packet[4]=uint64_t(params[4]);packet[5]=uint64_t(params[5]);return 3;}else {return 4;}return 0;
case 1:if(representable){packet[0]=uint64_t(params[0]);packet[1]=uint64_t(params[1]);packet[2]=uint64_t(params[2]);packet[3]=uint64_t(params[3]);packet[4]=uint64_t(params[4]);packet[5]=uint64_t(params[5]);return 5;}else {return 6;}return 0;
case 2:if(representable){packet[0]=uint64_t(params[0]);packet[1]=uint64_t(params[1]);packet[2]=uint64_t(params[2]);packet[3]=uint64_t(params[3]);packet[4]=uint64_t(params[4]);packet[5]=uint64_t(params[5]);return 7;}else {return 8;}return 0;
case 3:if(representable){packet[0]=uint64_t(params[0]);packet[1]=uint64_t(params[1]);packet[2]=uint64_t(params[2]);packet[3]=uint64_t(params[3]);packet[4]=uint64_t(params[4]);packet[5]=uint64_t(params[5]);return 9;}else {return 10;}return 0;
case 4:if(representable){packet[0]=uint64_t(params[0]);packet[1]=uint64_t(params[1]);packet[2]=uint64_t(params[2]);packet[3]=uint64_t(params[3]);packet[4]=uint64_t(params[4]);packet[5]=uint64_t(params[5]);return 11;}else {return 12;}return 0;
case 5:if(representable){packet[0]=uint64_t(params[0]);packet[1]=uint64_t(params[1]);packet[2]=uint64_t(params[2]);packet[3]=uint64_t(params[3]);packet[4]=uint64_t(params[4]);packet[5]=uint64_t(params[5]);return 13;}else {return 14;}return 0;
case 6:if(representable){packet[0]=uint64_t(params[0]);packet[1]=uint64_t(params[1]);packet[2]=uint64_t(params[2]);packet[3]=uint64_t(params[3]);packet[4]=uint64_t(params[4]);packet[5]=uint64_t(params[5]);return 15;}else {return 16;}return 0;
case 7:if(representable){packet[0]=uint64_t(params[0]);packet[1]=uint64_t(params[1]);packet[2]=uint64_t(params[2]);packet[3]=uint64_t(params[3]);packet[4]=uint64_t(params[4]);packet[5]=uint64_t(params[5]);return 17;}else {return 18;}return 0;
case 8:if(representable){packet[0]=uint64_t(params[0]);packet[1]=uint64_t(params[1]);packet[2]=uint64_t(params[2]);packet[3]=uint64_t(params[3]);packet[4]=uint64_t(params[4]);packet[5]=uint64_t(params[5]);return 19;}else {return 20;}return 0;
case 9:if(representable){packet[0]=uint64_t(params[0]);packet[1]=uint64_t(params[1]);packet[2]=uint64_t(params[2]);packet[3]=uint64_t(params[3]);packet[4]=uint64_t(params[4]);packet[5]=uint64_t(params[5]);return 21;}else {return 22;}return 0;
case 10:if(representable){packet[0]=uint64_t(params[0]);packet[1]=uint64_t(params[1]);packet[2]=uint64_t(params[2]);packet[3]=uint64_t(params[3]);packet[4]=uint64_t(params[4]);packet[5]=uint64_t(params[5]);return 23;}else {return 24;}return 0;
case 11:if(representable){packet[0]=uint64_t(params[0]);packet[1]=uint64_t(params[1]);packet[2]=uint64_t(params[2]);packet[3]=uint64_t(params[3]);packet[4]=uint64_t(params[4]);packet[5]=uint64_t(params[5]);return 25;}else {return 26;}return 0;
case 12:if(representable){packet[0]=uint64_t(params[0]);packet[1]=uint64_t(params[1]);packet[2]=uint64_t(params[2]);packet[3]=uint64_t(params[3]);packet[4]=uint64_t(params[4]);packet[5]=uint64_t(params[5]);return 27;}else {return 28;}return 0;
case 13:if(representable){packet[0]=uint64_t(params[0]);packet[1]=uint64_t(params[1]);packet[2]=uint64_t(params[2]);packet[3]=uint64_t(params[3]);packet[4]=uint64_t(params[4]);packet[5]=uint64_t(params[5]);return 29;}else {return 30;}return 0;
case 14:if(representable){packet[0]=uint64_t(params[0]);packet[1]=uint64_t(params[1]);packet[2]=uint64_t(params[2]);packet[3]=uint64_t(params[3]);packet[4]=uint64_t(params[4]);packet[5]=uint64_t(params[5]);return 31;}else {return 32;}return 0;
case 15:if(representable){packet[0]=uint64_t(params[0]);packet[1]=uint64_t(params[1]);packet[2]=uint64_t(params[2]);packet[3]=uint64_t(params[3]);packet[4]=uint64_t(params[4]);packet[5]=uint64_t(params[5]);return 33;}else {return 34;}return 0;
case 18:if(representable){packet[0]=uint64_t(params[0]);packet[1]=uint64_t(params[1]);packet[2]=uint64_t(params[2]);packet[3]=uint64_t(params[3]);packet[4]=uint64_t(params[4]);packet[5]=uint64_t(params[5]);return 35;}else {return 36;}return 0;
case 19:if(representable){packet[0]=uint64_t(params[0]);packet[1]=uint64_t(params[1]);packet[2]=uint64_t(params[2]);packet[3]=uint64_t(params[3]);packet[4]=uint64_t(params[4]);packet[5]=uint64_t(params[5]);return 37;}else {return 38;}return 0;
case 20:if(representable){packet[0]=uint64_t(params[0]);packet[1]=uint64_t(params[1]);packet[2]=uint64_t(params[2]);packet[3]=uint64_t(params[3]);packet[4]=uint64_t(params[4]);packet[5]=uint64_t(params[5]);return 39;}else {return 40;}return 0;
case 21:if(representable){packet[0]=uint64_t(params[0]);packet[1]=uint64_t(params[1]);packet[2]=uint64_t(params[2]);packet[3]=uint64_t(params[3]);packet[4]=uint64_t(params[4]);packet[5]=uint64_t(params[5]);return 41;}else {return 42;}return 0;
case 24:if(representable){packet[0]=uint64_t(params[0]);packet[1]=uint64_t(params[1]);packet[2]=uint64_t(params[2]);packet[3]=uint64_t(params[3]);packet[4]=uint64_t(params[4]);packet[5]=uint64_t(params[5]);return 43;}else {return 44;}return 0;
case 25:if(representable){packet[0]=uint64_t(params[0]);packet[1]=uint64_t(params[1]);packet[2]=uint64_t(params[2]);packet[3]=uint64_t(params[3]);packet[4]=uint64_t(params[4]);packet[5]=uint64_t(params[5]);return 45;}else {return 46;}return 0;
case 26:if(representable){packet[0]=uint64_t(params[0]);packet[1]=uint64_t(params[1]);packet[2]=uint64_t(params[2]);packet[3]=uint64_t(params[3]);packet[4]=uint64_t(params[4]);packet[5]=uint64_t(params[5]);return 47;}else {return 48;}return 0;
case 27:if(representable){packet[0]=uint64_t(params[0]);packet[1]=uint64_t(params[1]);packet[2]=uint64_t(params[2]);packet[3]=uint64_t(params[3]);packet[4]=uint64_t(params[4]);packet[5]=uint64_t(params[5]);return 49;}else {return 50;}return 0;
case 28:if(representable){packet[0]=uint64_t(params[0]);packet[1]=uint64_t(params[1]);packet[2]=uint64_t(params[2]);packet[3]=uint64_t(params[3]);packet[4]=uint64_t(params[4]);packet[5]=uint64_t(params[5]);return 51;}else {return 52;}return 0;
case 29:if(representable){packet[0]=uint64_t(params[0]);packet[1]=uint64_t(params[1]);packet[2]=uint64_t(params[2]);packet[3]=uint64_t(params[3]);packet[4]=uint64_t(params[4]);packet[5]=uint64_t(params[5]);return 53;}else {return 54;}return 0;
case 30:{packet[0]=uint64_t(packed0);packet[1]=uint64_t(packed1);
    if (header.n * header.c == header.coreCount && header.n <= 32 &&
        (header.n & (header.n - 1)) == 0) {
        int log = 0;
        for (int64_t n = header.n; n > 1; n /= 2) ++log;
        if (header.outputPitch == 16 && header.w >= 3 && header.w <= 16 &&
            header.h >= 3 && header.dilation == 1 && header.pad <= 1) {
            return 266 + 4 * log + 2 * header.pad + (header.hasBias != 0);
        }
        return 254 + 2 * log + (header.hasBias != 0);
    }
    return 55;}return 0;
case 31:if(header.w==8){
    if(header.n==1){packet[0]=uint64_t(packed0);packet[1]=uint64_t(packed1);return 56;}
    else {packet[0]=uint64_t(packed0);packet[1]=uint64_t(packed1);return 57;}
    return 0;
}else if(header.w==16){
    if(header.n==1 && header.h==16){packet[0]=uint64_t(packed0);packet[1]=uint64_t(packed1);return 58;}
    else if(header.n==1){packet[0]=uint64_t(packed0);packet[1]=uint64_t(packed1);return 59;}
    else {packet[0]=uint64_t(packed0);packet[1]=uint64_t(packed1);return 60;}
    return 0;
}else if(header.n==1 && header.w==16 && header.h==16){packet[0]=uint64_t(packed0);packet[1]=uint64_t(packed1);return 61;}else if(header.n==1 && header.w==16){packet[0]=uint64_t(packed0);packet[1]=uint64_t(packed1);return 62;}else if(header.n==1){packet[0]=uint64_t(packed0);packet[1]=uint64_t(packed1);return 63;}else {packet[0]=uint64_t(packed0);packet[1]=uint64_t(packed1);return 64;}return 0;
case 43:if(n1Planned){packet[0]=uint64_t(n1Attributes);return 65;}else {packet[0]=uint64_t(attributes);return 66;}return 0;
case 45:if(n1Planned){packet[0]=uint64_t(n1Attributes);return 67;}else {packet[0]=uint64_t(attributes);return 68;}return 0;
case 47:if(n1Planned){packet[0]=uint64_t(n1Attributes);return 69;}else {packet[0]=uint64_t(attributes);return 70;}return 0;
case 49:if(n1Planned){packet[0]=uint64_t(n1Attributes);return 71;}else {packet[0]=uint64_t(attributes);return 72;}return 0;
case 51:if(n1Planned){packet[0]=uint64_t(n1Attributes);return 73;}else {packet[0]=uint64_t(attributes);return 74;}return 0;
case 53:if(n1Planned){packet[0]=uint64_t(n1Attributes);return 75;}else {packet[0]=uint64_t(attributes);return 76;}return 0;
case 55:if(n1Planned){packet[0]=uint64_t(n1Attributes);return 77;}else {packet[0]=uint64_t(attributes);return 78;}return 0;
case 57:if(n1Planned){packet[0]=uint64_t(n1Attributes);return 79;}else {packet[0]=uint64_t(attributes);return 80;}return 0;
case 59:if(DwStencilCopyEligible(header)){const bool one=(header.n/2)*header.c==header.coreCount;
    if(one){if(header.n==2){packet[0]=uint64_t(attributes);return 81;}else {packet[0]=uint64_t(attributes);return 82;}}
    else{if(header.n==2){packet[0]=uint64_t(attributes);return 83;}else {packet[0]=uint64_t(attributes);return 84;}}
}else if(n1Planned){packet[0]=uint64_t(n1Attributes);return 85;}else {packet[0]=uint64_t(attributes);return 86;}return 0;
case 61:if(n1Planned){packet[0]=uint64_t(n1Attributes);return 87;}else {packet[0]=uint64_t(attributes);return 88;}return 0;
case 63:if(DwStencilCopyEligible(header)){const bool one=(header.n/2)*header.c==header.coreCount;
    if(one){if(header.n==2){packet[0]=uint64_t(attributes);return 89;}else {packet[0]=uint64_t(attributes);return 90;}}
    else{if(header.n==2){packet[0]=uint64_t(attributes);return 91;}else {packet[0]=uint64_t(attributes);return 92;}}
}else if(n1Planned){packet[0]=uint64_t(n1Attributes);return 93;}else {packet[0]=uint64_t(attributes);return 94;}return 0;
case 65:if(n1Planned){packet[0]=uint64_t(n1Attributes);return 95;}else {packet[0]=uint64_t(attributes);return 96;}return 0;
case 64:if(DwHalfPairTailEligible(header)){packet[0]=uint64_t(halfAttrs);return 97;}else if(DwHalfPairEligible(header)){packet[0]=uint64_t(halfAttrs);return 98;}else {packet[0]=uint64_t(halfAttrs);return 99;}return 0;
case 66:if(DwHalfPairTailEligible(header)){packet[0]=uint64_t(halfAttrs);return 100;}else if(DwHalfPairEligible(header)){packet[0]=uint64_t(halfAttrs);return 101;}else {packet[0]=uint64_t(halfAttrs);return 102;}return 0;
case 68:if(DwHalfPairTailEligible(header)){packet[0]=uint64_t(halfAttrs);return 103;}else if(DwHalfPairEligible(header)){packet[0]=uint64_t(halfAttrs);return 104;}else {packet[0]=uint64_t(halfAttrs);return 105;}return 0;
case 70:if(DwHalfPairTailEligible(header)){packet[0]=uint64_t(halfAttrs);return 106;}else if(DwHalfPairEligible(header)){packet[0]=uint64_t(halfAttrs);return 107;}else {packet[0]=uint64_t(halfAttrs);return 108;}return 0;
case 72:if(DwDensePairEligible(header) && DwHalfPairTailEligible(header)){packet[0]=uint64_t(halfAttrs);return 109;}else if(DwDensePairEligible(header)){packet[0]=uint64_t(halfAttrs);return 110;}else if(DwHalfPairTailEligible(header)){packet[0]=uint64_t(halfAttrs);return 111;}else if(DwHalfPairEligible(header)){packet[0]=uint64_t(halfAttrs);return 112;}else {packet[0]=uint64_t(halfAttrs);return 113;}return 0;
case 74:if(DwDensePairEligible(header) && DwHalfPairTailEligible(header)){packet[0]=uint64_t(halfAttrs);return 114;}else if(DwDensePairEligible(header)){packet[0]=uint64_t(halfAttrs);return 115;}else if(DwHalfPairTailEligible(header)){packet[0]=uint64_t(halfAttrs);return 116;}else if(DwHalfPairEligible(header)){packet[0]=uint64_t(halfAttrs);return 117;}else {packet[0]=uint64_t(halfAttrs);return 118;}return 0;
case 76:if(DwDensePairEligible(header) && DwHalfPairTailEligible(header)){packet[0]=uint64_t(halfAttrs);return 119;}else if(DwDensePairEligible(header)){packet[0]=uint64_t(halfAttrs);return 120;}else if(DwHalfPairTailEligible(header)){packet[0]=uint64_t(halfAttrs);return 121;}else if(DwHalfPairEligible(header)){packet[0]=uint64_t(halfAttrs);return 122;}else {packet[0]=uint64_t(halfAttrs);return 123;}return 0;
case 78:if(DwDensePairEligible(header) && DwHalfPairTailEligible(header)){packet[0]=uint64_t(halfAttrs);return 124;}else if(DwDensePairEligible(header)){packet[0]=uint64_t(halfAttrs);return 125;}else if(DwHalfPairTailEligible(header)){packet[0]=uint64_t(halfAttrs);return 126;}else if(DwHalfPairEligible(header)){packet[0]=uint64_t(halfAttrs);return 127;}else {packet[0]=uint64_t(halfAttrs);return 128;}return 0;
case 80:if(DwHalfPairTailEligible(header)){packet[0]=uint64_t(halfAttrs);return 129;}else if(DwHalfPairEligible(header)){packet[0]=uint64_t(halfAttrs);return 130;}else {packet[0]=uint64_t(halfAttrs);return 131;}return 0;
case 82:if(DwHalfPairTailEligible(header)){packet[0]=uint64_t(halfAttrs);return 132;}else if(DwHalfPairEligible(header)){packet[0]=uint64_t(halfAttrs);return 133;}else {packet[0]=uint64_t(halfAttrs);return 134;}return 0;
case 84:if(DwHalfPairTailEligible(header)){packet[0]=uint64_t(halfAttrs);return 135;}else if(DwHalfPairEligible(header)){packet[0]=uint64_t(halfAttrs);return 136;}else {packet[0]=uint64_t(halfAttrs);return 137;}return 0;
case 86:if(DwHalfPairTailEligible(header)){packet[0]=uint64_t(halfAttrs);return 138;}else if(DwHalfPairEligible(header)){packet[0]=uint64_t(halfAttrs);return 139;}else {packet[0]=uint64_t(halfAttrs);return 140;}return 0;
case 88:if(DwDensePairEligible(header) && DwHalfPairTailEligible(header)){packet[0]=uint64_t(halfAttrs);return 141;}else if(DwDensePairEligible(header)){packet[0]=uint64_t(halfAttrs);return 142;}else if(DwHalfPairTailEligible(header)){packet[0]=uint64_t(halfAttrs);return 143;}else if(DwHalfPairEligible(header)){packet[0]=uint64_t(halfAttrs);return 144;}else {packet[0]=uint64_t(halfAttrs);return 145;}return 0;
case 90:if(DwDensePairEligible(header) && DwHalfPairTailEligible(header)){packet[0]=uint64_t(halfAttrs);return 146;}else if(DwDensePairEligible(header)){packet[0]=uint64_t(halfAttrs);return 147;}else if(DwHalfPairTailEligible(header)){packet[0]=uint64_t(halfAttrs);return 148;}else if(DwHalfPairEligible(header)){packet[0]=uint64_t(halfAttrs);return 149;}else {packet[0]=uint64_t(halfAttrs);return 150;}return 0;
case 92:if(DwDensePairEligible(header) && DwHalfPairTailEligible(header)){packet[0]=uint64_t(halfAttrs);return 151;}else if(DwDensePairEligible(header)){if(header.h==64){packet[0]=uint64_t(halfAttrs);return 152;}else {packet[0]=uint64_t(halfAttrs);return 153;}}else if(DwHalfPairTailEligible(header)){packet[0]=uint64_t(halfAttrs);return 154;}else if(DwHalfPairEligible(header)){packet[0]=uint64_t(halfAttrs);return 155;}else {packet[0]=uint64_t(halfAttrs);return 156;}return 0;
case 94:if(DwDensePairEligible(header) && DwHalfPairTailEligible(header)){packet[0]=uint64_t(halfAttrs);return 157;}else if(DwDensePairEligible(header)){packet[0]=uint64_t(halfAttrs);return 158;}else if(DwHalfPairTailEligible(header)){packet[0]=uint64_t(halfAttrs);return 159;}else if(DwHalfPairEligible(header)){packet[0]=uint64_t(halfAttrs);return 160;}else {packet[0]=uint64_t(halfAttrs);return 161;}return 0;
case 97:{packet[0]=uint64_t(attributes);return 162;}return 0;
case 107:if(n1Planned){packet[0]=uint64_t(n1Attributes);return 163;}else {packet[0]=uint64_t(attributes);return 164;}return 0;
case 109:if(DwChannelOrderEligible(header)){
    if(header.h==64){packet[0]=uint64_t(attributes);return 165;}
    else if(header.n*header.c/header.coreCount>=6){packet[0]=uint64_t(attributes);return 166;}
    else {packet[0]=uint64_t(attributes);return 167;}
}else if(header.w==64){packet[0]=uint64_t(attributes);return 168;}else {packet[0]=uint64_t(attributes);return 169;}return 0;
case 112:if(header.w==32 && header.h<=32){if(header.dilation==1){packet[0]=uint64_t(halfAttrs);return 170;}else {packet[0]=uint64_t(halfAttrs);return 171;}}else if(header.w==32){if(header.dilation==1){packet[0]=uint64_t(halfAttrs);return 172;}else {packet[0]=uint64_t(halfAttrs);return 173;}}else if(header.w==64){if(header.dilation==1){packet[0]=uint64_t(halfAttrs);return 174;}else {packet[0]=uint64_t(halfAttrs);return 175;}}return 0;
case 110:if(header.w<=48){if(header.dilation==1){packet[0]=uint64_t(windowAttrs);packet[1]=uint64_t(windowOwnerParams);return 176;}else {packet[0]=uint64_t(windowAttrs);packet[1]=uint64_t(windowOwnerParams);return 177;}}else{if(header.dilation==1){packet[0]=uint64_t(windowAttrs);packet[1]=uint64_t(windowOwnerParams);return 178;}else {packet[0]=uint64_t(windowAttrs);packet[1]=uint64_t(windowOwnerParams);return 179;}}return 0;
case 40:if(DwThreeWindowEligible(header)){packet[0]=uint64_t(windowAttrs);packet[1]=uint64_t(windowOwnerParams);return 180;}else {packet[0]=uint64_t(windowAttrs);packet[1]=uint64_t(windowOwnerParams);return 181;}return 0;
default:return -1;}}


#endif
