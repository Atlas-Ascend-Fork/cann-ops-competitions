#ifndef GROUP_NORM_TILING_PLAN_H
#define GROUP_NORM_TILING_PLAN_H
#include "../op_kernel/group_norm_tiling_data.h"
#include <algorithm>
inline uint32_t SliceParameterBytes(uint64_t width,uint64_t spatial,uint32_t channels) {
    uint64_t count=std::min<uint64_t>(channels,(width+spatial-1)/spatial+(spatial==1?0:1));
    return uint32_t((count+7)/8*8)*8;
}
inline GroupNormTilingData PlanGroupNorm(uint32_t n, uint32_t c, uint64_t s,
                                        uint32_t g, float eps, uint32_t bytes,
                                        uint32_t cores, uint64_t ub, uint64_t l2=0, bool paddedRetained=true, bool packedGroups=true, bool ownedSlices=true, bool lowGroupBalance=true, bool reverseOutput=true, bool halfResident=false, bool nextHostTile=true) {
    GroupNormTilingData t{};
    t.spatial=s; t.groups=g; t.channelsPerGroup=c/g;
    t.groupSize=s*(c/g); t.totalGroups=n*g;
    uint32_t groupsPerWorker=(t.totalGroups+cores-1)/cores;
    t.blocks=(t.totalGroups+groupsPerWorker-1)/groupsPerWorker;
    t.epsilon=eps; t.invGroupSize=1.0f/float(t.groupSize);
    t.flags=0;
    uint32_t param=((c/g+7)/8*8)*8;
    uint32_t usable=uint32_t(std::min<uint64_t>(ub,192*1024))-param-1024;
    t.tile=std::min<uint32_t>(16384,usable/(bytes==4?8:10)/64*64);
    t.resident=(t.groupSize<=t.tile && (s==1 || s%(32/bytes)==0));
    uint64_t paddedSpatial=(s+63)/64*64;
    uint64_t residentPitch=t.groupSize<=256?(s+(bytes==4?7:15))/(bytes==4?8:16)*(bytes==4?8:16):paddedSpatial;
    if(s>1 && residentPitch<=2040 && residentPitch*t.channelsPerGroup<=t.tile) {
        t.resident=2; t.tile=residentPitch*t.channelsPerGroup;
    }
    else if(t.resident)t.tile=(t.groupSize+63)/64*64;
    uint64_t retained=(t.groupSize+63)/64*64;
    uint32_t retainedUsable=usable-((t.blocks%g==0 && t.totalGroups>t.blocks)?param:0);
    if(!t.resident && s>=64 && s%8==0 && retained*4+4096*(bytes==4?5:7)<=retainedUsable) {
        uint32_t segment=std::min<uint64_t>(8192,(retainedUsable-retained*4)/(bytes==4?5:7)/64*64);
        if(segment>=t.channelsPerGroup*8) {t.resident=4;t.tile=segment;}
    }
    if(!t.resident)t.tile=std::min<uint32_t>(16384,usable/12/1024*1024);
    t.parts=1;
    t.batchRows=1;
    if(!t.resident && t.totalGroups*2<=cores && t.groupSize>=32768) {
        t.parts=std::min<uint64_t>(cores/t.totalGroups,(t.groupSize+8191)/8192);
        t.blocks=t.totalGroups*t.parts; t.tile=8192; t.resident=0;
    }
    uint64_t paddedGroup=paddedSpatial*t.channelsPerGroup;
    bool crossBatch=s==1 || t.channelsPerGroup%8==0 || (g==1 && t.channelsPerGroup==1);
    bool batchUseful=t.totalGroups>=cores*2;
    uint32_t groupLimit=g==1 && crossBatch?64:g;
    if(t.parts==1 && s>1 && paddedGroup<=8192 && batchUseful) {
        uint64_t rowBytes=paddedGroup*(bytes==4?8:10)+t.channelsPerGroup*8+64;
        uint32_t rows=(std::min<uint64_t>(ub,192*1024)-4096)/rowBytes;
        rows=std::min<uint32_t>(rows,std::min<uint32_t>(64,std::min<uint32_t>(groupLimit,(t.totalGroups+cores-1)/cores)));
        if(rows>=2) {t.batchRows=rows;t.resident=3;t.tile=rows*paddedGroup;}
    }
    if(s==1 && batchUseful) {
        uint32_t pitch=(t.channelsPerGroup+63)/64*64;
        uint32_t rows=(std::min<uint64_t>(ub,192*1024)-4096)/(pitch*(bytes==4?16:18));
        rows=std::min<uint32_t>(rows,std::min<uint32_t>(64,std::min<uint32_t>(groupLimit,(t.totalGroups+cores-1)/cores)));
        if(rows>=2) {t.batchRows=rows;t.resident=5;t.tile=rows*pitch;}
    }


    if(t.groupSize==1) {
        t.resident=6;t.batchRows=1;t.parts=1;t.tile=256;
        t.blocks=std::min<uint32_t>(cores,(t.totalGroups+255)/256);
        if(g>1 && g<=64) {uint32_t rows=256/((g+15)/16*16);t.blocks=std::min<uint32_t>(cores,(n+rows-1)/rows);}
    }
    if(!t.resident && paddedSpatial<=2040 && paddedSpatial*8<=t.tile) {
        if(t.parts==1)t.tile=std::min<uint32_t>(16384,usable*2/25/1024*1024);
        if(paddedSpatial*8<=t.tile)t.channelTile=1;
    }
    if(!t.resident && s>1 && s<=32) {
        t.channelTile=2;
        if(t.parts==1)t.tile=std::min<uint32_t>(16384,usable/12/1024*1024);
    }
    if(!t.resident && t.parts==1 && t.groupSize>=uint64_t(t.tile)*4) {
        uint32_t limit=t.channelTile==1?usable*2/27:usable/13;
        t.tile=std::min<uint32_t>(t.tile,limit/1024*1024);
        if(t.channelTile==1 && paddedSpatial*8>t.tile)t.channelTile=0;
    }
    if(t.totalGroups*2<=cores && t.groupSize<=65536 &&
       ((t.groupSize>=16384 && s%8==0) || (s==1 && t.groupSize>=1024))) {
        uint32_t granule=s==1?1024:4096;
        uint32_t available=std::min<uint64_t>(cores/t.totalGroups,(t.groupSize+granule-1)/granule);
        uint32_t parts=1;while(parts*2<=available)parts*=2;
        uint64_t width=((t.groupSize+parts-1)/parts+63)/64*64;
        uint64_t needed=8192*13+width*4+SliceParameterBytes(width,s,t.channelsPerGroup)+1024;
        if(parts>=2 && width<=8192 && needed<=std::min<uint64_t>(ub,192*1024)) {
            t.flags=2;t.parts=parts;t.blocks=t.totalGroups*parts;t.tile=8192;t.resident=0;t.batchRows=1;t.channelTile=0;
        }
    }
    if(!t.resident && t.parts==1 && t.channelTile==0 && t.groupSize>=uint64_t(t.tile)*4) {
        t.tile=std::min<uint32_t>(16384,usable/10/1024*1024);
        t.flags=4;
    }
    if(t.parts>1 && !(t.flags&2) && (s%8==0 || s<=64)) {
        uint64_t width=((t.groupSize+t.parts-1)/t.parts+63)/64*64;
        uint64_t needed=uint64_t(t.tile)*13+width*4+SliceParameterBytes(width,s,t.channelsPerGroup)+1024;
        if(width<=8192 && needed<=std::min<uint64_t>(ub,192*1024)) {
            t.flags=8;t.channelTile=0;
        }
    }
    if(t.parts>1 && !(t.flags&10) && t.groupSize<=131072 && s%8==0) {
        uint32_t parts=1;while(parts*2<=cores/t.totalGroups)parts*=2;
        uint64_t width=((t.groupSize+parts-1)/parts+63)/64*64;
        uint64_t needed=8192*13+width*4+SliceParameterBytes(width,s,t.channelsPerGroup)+1024;
        if(parts>=2 && width<=16384 && (width<=8192 || s>=16) && needed<=std::min<uint64_t>(ub,192*1024)) {
            t.flags=2;t.parts=parts;t.blocks=t.totalGroups*parts;t.tile=8192;t.resident=0;t.batchRows=1;t.channelTile=0;
        }
    }
    if(t.parts>1 && !(t.flags&10) && t.groupSize<=131072) {
        uint32_t available=std::min<uint64_t>(8,std::min<uint64_t>(cores/t.totalGroups,(t.groupSize+16383)/16384));
        uint32_t parts=1;while(parts*2<=available)parts*=2;
        if(parts>=2) {
            t.flags=32;t.parts=parts;t.blocks=t.totalGroups*parts;t.resident=0;t.batchRows=1;t.tile=8192;
            t.channelTile=s>1 && s<=32?2:(paddedSpatial<=2040 && paddedSpatial*8<=t.tile?1:0);
            if(t.channelTile==0) {t.flags=64;t.tile=std::min<uint32_t>(16384,usable/10/1024*1024);}
        }
    }


    if(ownedSlices && bytes==4 && t.flags==0 && t.parts>1 && s>=2048 && s%8==0) {
        uint64_t width=((t.groupSize+t.parts-1)/t.parts+63)/64*64;
        uint64_t capacity=std::min<uint64_t>(ub,192*1024);
        uint64_t fixed=width*4+SliceParameterBytes(width,s,t.channelsPerGroup)+1024;
        if(width>8192 && width<=32768 && fixed<capacity) {
            uint32_t tile=std::min<uint64_t>(t.tile,(capacity-fixed)/13/64*64);
            if(tile>=4096 && tile>=16*t.parts) {
                t.flags=8;t.tile=tile;t.resident=0;t.batchRows=1;t.channelTile=0;
            }
        }
    }
    uint64_t scalarReads=t.groupSize*3+uint64_t(t.channelsPerGroup)*2;
    uint64_t matrixBytes=uint64_t(t.totalGroups)*t.groupSize*bytes;



    bool mediumHalfBalance=bytes==2 && t.totalGroups<cores*2 && t.blocks*5<=cores*4 &&
        t.totalGroups%cores>cores/2 && matrixBytes*3<=l2*2;
    if(t.flags==4 && t.blocks<cores && t.totalGroups>=cores && t.groupSize>=uint64_t(t.tile)*16 && t.groupSize%64==0 &&
       l2 && matrixBytes>=l2/4 && (matrixBytes*3<=l2 || mediumHalfBalance)) {
        t.flags=128;t.blocks=cores;
    }


    if(lowGroupBalance && bytes==2 && t.flags==4 && t.totalGroups<cores && t.totalGroups*2>cores &&
       t.totalGroups*4<=cores*3 && s>=t.tile &&
       t.totalGroups%(cores-t.totalGroups)==0 && t.groupSize%64==0 &&
       t.groupSize>=uint64_t(t.tile)*32 && l2 && matrixBytes*3<=l2) {
        t.flags=128;t.blocks=cores;
    }
#if !defined(GN_TAIL_WAVE) || GN_TAIL_WAVE != 0


    uint32_t tail=t.totalGroups%cores;
    if(t.flags==4 && t.totalGroups>=cores && tail>0 && tail*2<=cores &&
       t.groupSize%64==0 && t.groupSize>=uint64_t(t.tile)*8 &&
       l2 && matrixBytes>=l2/2) {
        t.flags=2048;t.blocks=cores;t.parts=cores/tail;
    }
#endif
    if(t.groupSize>1 && t.groupSize<=8 && t.resident!=3 && t.resident!=5 && scalarReads<=(bytes==4?20:28)) {
        t.flags=16;t.resident=0;t.parts=1;t.batchRows=1;t.channelTile=0;t.tile=8;
    }
    if(s==1 && t.groupSize>5 && t.groupSize<=64 && t.resident!=5) {
        t.flags=256;t.resident=0;t.parts=1;t.batchRows=1;t.channelTile=0;t.tile=64;
    }
    if(t.resident==2 && t.tile<=64)t.flags=512;
    if(t.groupSize>1 && t.groupSize<=8 && (t.flags==512 || t.flags==256)) {
        t.flags=1024;t.resident=0;t.parts=1;t.batchRows=1;t.channelTile=0;t.tile=8;
    }
    if(packedGroups && bytes==4 && n*4>=cores && s>1 && g>=2 && c<=8 && uint64_t(g)*8<=64 && t.groupSize<=8 &&
       (t.flags==1024 || t.totalGroups>=cores)) {
        t.flags=4096;t.resident=0;t.parts=1;t.batchRows=1;t.channelTile=0;t.tile=64;
        t.blocks=std::min<uint32_t>(cores,n);
    }
    if(paddedRetained && !t.resident && t.parts==1 && s>=64 && s%(32/bytes)!=0) {
        uint64_t pitch=(s+(32/bytes)-1)/(32/bytes)*(32/bytes);
        uint64_t padded=(pitch*t.channelsPerGroup+63)/64*64;
        bool reuse=t.blocks%g==0 && t.totalGroups>t.blocks;
        uint64_t fixed=padded*4+param*(reuse?2:1)+1024;
        uint64_t capacity=std::min<uint64_t>(ub,192*1024);
        if(fixed+4096*(bytes==4?5:7)<=capacity) {
            uint32_t tile=std::min<uint64_t>(8192,(capacity-fixed)/(bytes==4?5:7)/64*64);
            if(tile>=t.channelsPerGroup*8 && pitch*2<=tile && pitch*64<=s*65) {
                t.flags=8192;t.tile=tile;t.channelTile=pitch;t.resident=0;t.batchRows=1;
            }
        }
    }


    if(reverseOutput && bytes==4 && (t.flags==4 || t.flags==2048) &&
       s>=t.tile && l2 && t.groupSize*4*std::min(t.totalGroups,t.blocks)>=l2) {
        t.flags|=1U<<20;
    }
    if(halfResident && bytes==2 && t.parts==1 && s>=2048 && s%8==0 &&
       t.groupSize>=32768 && t.groupSize<=81920) {
        uint64_t rawBytes=(t.groupSize*2+31)/32*32;
        uint64_t fixed=rawBytes+param+1024,capacity=std::min<uint64_t>(ub,192*1024);
        if(fixed+4096*4<=capacity) {
            t.tile=std::min<uint64_t>(16384,(capacity-fixed)/1024*256);
            t.flags=1U<<22;t.resident=0;t.parts=1;t.batchRows=1;t.channelTile=0;
        }
    }



    if(nextHostTile && t.flags==0 && t.parts>1 && !t.resident &&
       t.channelTile==0 && t.batchRows==1) {
        const uint64_t span=((t.groupSize+t.parts-1)/t.parts+63)/64*64;
        const uint64_t preceding=span*(t.parts-1);
        const uint64_t capacity=std::min<uint64_t>(ub,192*1024);
        const uint64_t parameters=SliceParameterBytes(span,s,t.channelsPerGroup);
        if(preceding<t.groupSize && capacity>parameters+1024) {
            const uint64_t last=t.groupSize-preceding;
            uint64_t proposed=std::min<uint64_t>(16384,
                (capacity-parameters-1024)/13/1024*1024);


            proposed=std::min<uint64_t>(proposed,last/4/1024*1024);
            if(proposed>t.tile && t.groupSize>=proposed*4*t.parts)
                t.tile=uint32_t(proposed);
        }
    }

    if(t.resident==2 && t.parts==1 && t.batchRows==1 && t.flags==0 &&
       t.groupSize>256 && s>1 && s<64) {
        const uint32_t alignment=bytes==4?8:16;
        const uint64_t pitch=(s+alignment-1)/alignment*alignment;
        const uint64_t padded=pitch*t.channelsPerGroup;
        if(padded<t.tile)t.tile=uint32_t(padded);
    }
    if(bytes==4 && cores>=4 && t.channelsPerGroup>=4 && t.groupSize<=0xfffffff0ULL && c<=448 && s%8!=0 && matrixBytes>=40ULL*1024*1024 && t.channelsPerGroup<=128 && t.groupSize>=65536 && l2>0) {
        uint32_t limit=std::min<uint64_t>(cores,l2/(t.groupSize*bytes*3));
        if(limit>0) {
            uint32_t cohorts=cores/4;
            while(cohorts>1 && t.totalGroups%cohorts!=0)--cohorts;
            t.blocks=cohorts*4;
            t.flags=1U<<24;t.tile=8192;t.parts=2;t.resident=0;t.batchRows=1;t.channelTile=88;
        }
    }
    if(bytes==4 && s%64==0 && s*2<=14336 && matrixBytes>=40ULL*1024*1024 && t.channelsPerGroup<=128 && t.groupSize>=65536 && l2>0) {
        uint32_t limit=std::min<uint64_t>(cores,l2/(t.groupSize*bytes*3));
        if(limit>0) {
            uint32_t waves=(t.totalGroups+limit-1)/limit;
            t.blocks=(t.totalGroups+waves-1)/waves;
            t.flags=1U<<24;t.tile=8192;t.parts=1;t.resident=0;t.batchRows=1;t.channelTile=89;
        }
    }
    if(bytes==2 && c<=512 && matrixBytes>=40ULL*1024*1024 && t.channelsPerGroup>=2 && t.channelsPerGroup<=128 && t.groupSize>=65536 && t.groupSize<=0xfffffff0ULL && l2>0) {
        uint32_t limit=std::min<uint64_t>(cores,l2/(t.groupSize*bytes*3));
        if(limit>0) {
            uint32_t waves=(t.totalGroups+limit-1)/limit;
            t.blocks=cores/2*2;
            t.flags=1U<<24;t.tile=8192;t.parts=2;t.resident=0;t.batchRows=1;t.channelTile=90;
        }
    }
    if(bytes==4 && s<=16384 && s%64==0 && c<=512 && matrixBytes>l2 && matrixBytes>=40ULL*1024*1024 && t.channelsPerGroup<=128 && t.groupSize>=65536 && l2>0) {
        uint32_t limit=std::min<uint64_t>(cores,l2/(t.groupSize*bytes*3));
        if(limit>0) {
            uint32_t waves=(t.totalGroups+limit-1)/limit;
            t.blocks=(t.totalGroups+waves-1)/waves;
            t.blocks=std::max<uint32_t>(2,t.blocks/2*2);
            t.flags=1U<<24;t.tile=8192;t.parts=1;t.resident=0;t.batchRows=1;t.channelTile=91;
        }
    }
    if(bytes==2 && c<=512 && s>8192 && s<16384 && t.channelsPerGroup>=2 && t.channelsPerGroup<=128 && t.groupSize>=65536 && t.totalGroups>=cores && matrixBytes>=8ULL*1024*1024 && matrixBytes<40ULL*1024*1024) {
        t.blocks=cores/2*2;t.flags=1U<<24;t.tile=16384;t.parts=2;t.resident=0;t.batchRows=1;t.channelTile=90;
    }
    if(bytes==4 && t.totalGroups*3<=cores && t.groupSize>=131072 && t.groupSize<=196608 && s%8==0) {
        t.parts=3;t.blocks=t.parts*t.totalGroups;t.flags=64;t.resident=0;t.batchRows=1;t.channelTile=0;t.tile=16384;
    }
    if(bytes==2 && c<=512 && matrixBytes>=20ULL*1024*1024 && matrixBytes<40ULL*1024*1024 && s%16==0 && t.channelsPerGroup>=2 && t.groupSize>=65536) {
        uint32_t waves=(t.totalGroups+cores/2-1)/(cores/2);
        t.blocks=2*((t.totalGroups+waves-1)/waves);
        t.flags=1U<<24;t.tile=8192;t.parts=2;t.resident=0;t.batchRows=1;t.channelTile=126;
    }
    return t;
}
#endif
