#include "depthwise_conv2_d.h"
#include <cstddef>
// All MIX paths use direct hardware cross-core sync and InitSocState() without KFC Matmul server.
namespace matmul {
__aicore__ inline void clearWorkspace(__gm__ uint8_t *) {}
}
template<uint32_t impl>
__global__ __aicore__ void depthwise_conv2_d(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR y,GM_ADDR workspace,GM_ADDR tiling){
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(DepthwiseConv2DTilingData);
    GM_ADDR data=tiling+offsetof(DepthwiseConv2DTilingData,h);
    if constexpr(impl==1){
        const auto attrs=*(reinterpret_cast<const __gm__ uint64_t*>(tiling));
        GM_ADDR userWorkspace=AscendC::GetUserWorkspace(workspace);
        AscendC::InitSocState();
        const int plane = int((attrs >> 32) & 255) * int((attrs >> 40) & 255);
        // More than four output tiles entails two full input segments and one tail.
        if (plane > 4 * 1008) {
            if ASCEND_IS_AIV DwCubeTail::VectorStagedSide<0,1008,true,true,1536,true,true,false,512,true,true,true>(x,w,b,y,data,userWorkspace,attrs);
            if ASCEND_IS_AIC DwCubeTail::CubeBoundedPrefetchSide<true>(userWorkspace,attrs);
        } else {
            if ASCEND_IS_AIV DwCubeTail::VectorStagedSide<0,1008,true,true,1536,true,true,false,512,true,true>(x,w,b,y,data,userWorkspace,attrs);
            if ASCEND_IS_AIC DwCubeTail::CubeBoundedPrefetchSide(userWorkspace,attrs);
        }
    }
    if constexpr(impl==2){
        const auto attrs=*(reinterpret_cast<const __gm__ uint64_t*>(tiling));
        GM_ADDR userWorkspace=AscendC::GetUserWorkspace(workspace);
        AscendC::InitSocState();
        if ASCEND_IS_AIV DwCubeTail::VectorSide<0,1024>(x,w,b,y,data,userWorkspace,attrs);
        if ASCEND_IS_AIC DwCubeTail::CubeSide<0,0,1024>(userWorkspace,attrs);
    }
    if constexpr(impl==372){
        const auto* packet=reinterpret_cast<const __gm__ uint64_t*>(tiling);
        GM_ADDR userWorkspace=AscendC::GetUserWorkspace(workspace);
        AscendC::InitSocState();
        if ASCEND_IS_AIV DwSpatialCubeBT::VectorSide(x,w,b,y,userWorkspace,packet[0],packet[1]);
        if ASCEND_IS_AIC DwSpatialCubeBT::Cube(x,y,userWorkspace,packet[0],packet[1]);
    }
    if constexpr(impl==373 || impl==374){
        constexpr bool hasBias = (impl == 374);
        GM_ADDR userWorkspace=AscendC::GetUserWorkspace(workspace);
        AscendC::InitSocState();
        if ASCEND_IS_AIV {
            const int blk = int(AscendC::GetBlockIdx());
            const int slot = (blk < 40) ? (20 + blk) : 0;
            GM_ADDR masksGm = tiling + offsetof(DepthwiseConv2DTilingData, masks);
            const auto* packet=reinterpret_cast<const __gm__ uint64_t*>(masksGm + size_t(slot) * 64);
            DwSpatialCubeBT::VectorSideFast64<hasBias>(x,w,b,y,userWorkspace,masksGm,packet[0],packet[1]);
        }
        if ASCEND_IS_AIC {
            const int blk = int(AscendC::GetBlockIdx());
            const int slot = (blk < 20) ? blk : 0;
            const auto* packet=reinterpret_cast<const __gm__ uint64_t*>(
                tiling + offsetof(DepthwiseConv2DTilingData, masks) + size_t(slot) * 64);
            DwSpatialCubeBT::CubeFast64Entry<hasBias>(x,y,userWorkspace,packet[0],packet[1]);
        }
    }
    if constexpr(impl==377 || impl==378){
        constexpr bool hasBias = (impl == 378);
        GM_ADDR userWorkspace=AscendC::GetUserWorkspace(workspace);
        AscendC::InitSocState();
        if ASCEND_IS_AIV {
            const int blk = int(AscendC::GetBlockIdx());
            const int slot = (blk < 40) ? (20 + blk) : 0;
            GM_ADDR masksGm = tiling + offsetof(DepthwiseConv2DTilingData, masks);
            const auto* packet=reinterpret_cast<const __gm__ uint64_t*>(masksGm + size_t(slot) * 64);
            DwSpatialCubeBT::VectorSideWideGeneralEntry<hasBias>(x,w,b,y,userWorkspace,masksGm,packet[0],packet[1]);
        }
        if ASCEND_IS_AIC {
            const int blk = int(AscendC::GetBlockIdx());
            const int slot = (blk < 20) ? blk : 0;
            const auto* packet=reinterpret_cast<const __gm__ uint64_t*>(
                tiling + offsetof(DepthwiseConv2DTilingData, masks) + size_t(slot) * 64);
            DwSpatialCubeBT::CubeWideGeneralEntry<hasBias>(x,y,userWorkspace,packet[0],packet[1]);
        }
    }
    if constexpr(impl==3){
        dw_packet_entry<0>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1],reinterpret_cast<const __gm__ uint64_t*>(tiling)[2],reinterpret_cast<const __gm__ uint64_t*>(tiling)[3],reinterpret_cast<const __gm__ uint64_t*>(tiling)[4],reinterpret_cast<const __gm__ uint64_t*>(tiling)[5]);
    }
    if constexpr(impl==4){
        dw_vector_entry<0>(x,w,b,y,data);
    }
    if constexpr(impl==5){
        dw_packet_entry<1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1],reinterpret_cast<const __gm__ uint64_t*>(tiling)[2],reinterpret_cast<const __gm__ uint64_t*>(tiling)[3],reinterpret_cast<const __gm__ uint64_t*>(tiling)[4],reinterpret_cast<const __gm__ uint64_t*>(tiling)[5]);
    }
    if constexpr(impl==6){
        dw_vector_entry<1>(x,w,b,y,data);
    }
    if constexpr(impl==7){
        dw_packet_entry<2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1],reinterpret_cast<const __gm__ uint64_t*>(tiling)[2],reinterpret_cast<const __gm__ uint64_t*>(tiling)[3],reinterpret_cast<const __gm__ uint64_t*>(tiling)[4],reinterpret_cast<const __gm__ uint64_t*>(tiling)[5]);
    }
    if constexpr(impl==8){
        dw_vector_entry<2>(x,w,b,y,data);
    }
    if constexpr(impl==9){
        dw_packet_entry<3>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1],reinterpret_cast<const __gm__ uint64_t*>(tiling)[2],reinterpret_cast<const __gm__ uint64_t*>(tiling)[3],reinterpret_cast<const __gm__ uint64_t*>(tiling)[4],reinterpret_cast<const __gm__ uint64_t*>(tiling)[5]);
    }
    if constexpr(impl==10){
        dw_vector_entry<3>(x,w,b,y,data);
    }
    if constexpr(impl==11){
        dw_packet_entry<4>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1],reinterpret_cast<const __gm__ uint64_t*>(tiling)[2],reinterpret_cast<const __gm__ uint64_t*>(tiling)[3],reinterpret_cast<const __gm__ uint64_t*>(tiling)[4],reinterpret_cast<const __gm__ uint64_t*>(tiling)[5]);
    }
    if constexpr(impl==12){
        dw_vector_entry<4>(x,w,b,y,data);
    }
    if constexpr(impl==13){
        dw_packet_entry<5>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1],reinterpret_cast<const __gm__ uint64_t*>(tiling)[2],reinterpret_cast<const __gm__ uint64_t*>(tiling)[3],reinterpret_cast<const __gm__ uint64_t*>(tiling)[4],reinterpret_cast<const __gm__ uint64_t*>(tiling)[5]);
    }
    if constexpr(impl==14){
        dw_vector_entry<5>(x,w,b,y,data);
    }
    if constexpr(impl==15){
        dw_packet_entry<6>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1],reinterpret_cast<const __gm__ uint64_t*>(tiling)[2],reinterpret_cast<const __gm__ uint64_t*>(tiling)[3],reinterpret_cast<const __gm__ uint64_t*>(tiling)[4],reinterpret_cast<const __gm__ uint64_t*>(tiling)[5]);
    }
    if constexpr(impl==16){
        dw_vector_entry<6>(x,w,b,y,data);
    }
    if constexpr(impl==17){
        dw_packet_entry<7>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1],reinterpret_cast<const __gm__ uint64_t*>(tiling)[2],reinterpret_cast<const __gm__ uint64_t*>(tiling)[3],reinterpret_cast<const __gm__ uint64_t*>(tiling)[4],reinterpret_cast<const __gm__ uint64_t*>(tiling)[5]);
    }
    if constexpr(impl==18){
        dw_vector_entry<7>(x,w,b,y,data);
    }
    if constexpr(impl==19){
        dw_packet_entry<8>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1],reinterpret_cast<const __gm__ uint64_t*>(tiling)[2],reinterpret_cast<const __gm__ uint64_t*>(tiling)[3],reinterpret_cast<const __gm__ uint64_t*>(tiling)[4],reinterpret_cast<const __gm__ uint64_t*>(tiling)[5]);
    }
    if constexpr(impl==20){
        dw_vector_entry<8>(x,w,b,y,data);
    }
    if constexpr(impl==21){
        dw_packet_entry<9>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1],reinterpret_cast<const __gm__ uint64_t*>(tiling)[2],reinterpret_cast<const __gm__ uint64_t*>(tiling)[3],reinterpret_cast<const __gm__ uint64_t*>(tiling)[4],reinterpret_cast<const __gm__ uint64_t*>(tiling)[5]);
    }
    if constexpr(impl==22){
        dw_vector_entry<9>(x,w,b,y,data);
    }
    if constexpr(impl==23){
        dw_packet_entry<10>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1],reinterpret_cast<const __gm__ uint64_t*>(tiling)[2],reinterpret_cast<const __gm__ uint64_t*>(tiling)[3],reinterpret_cast<const __gm__ uint64_t*>(tiling)[4],reinterpret_cast<const __gm__ uint64_t*>(tiling)[5]);
    }
    if constexpr(impl==24){
        dw_vector_entry<10>(x,w,b,y,data);
    }
    if constexpr(impl==25){
        dw_packet_entry<11>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1],reinterpret_cast<const __gm__ uint64_t*>(tiling)[2],reinterpret_cast<const __gm__ uint64_t*>(tiling)[3],reinterpret_cast<const __gm__ uint64_t*>(tiling)[4],reinterpret_cast<const __gm__ uint64_t*>(tiling)[5]);
    }
    if constexpr(impl==26){
        dw_vector_entry<11>(x,w,b,y,data);
    }
    if constexpr(impl==27){
        dw_packet_entry<12>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1],reinterpret_cast<const __gm__ uint64_t*>(tiling)[2],reinterpret_cast<const __gm__ uint64_t*>(tiling)[3],reinterpret_cast<const __gm__ uint64_t*>(tiling)[4],reinterpret_cast<const __gm__ uint64_t*>(tiling)[5]);
    }
    if constexpr(impl==28){
        dw_vector_entry<12>(x,w,b,y,data);
    }
    if constexpr(impl==29){
        dw_packet_entry<13>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1],reinterpret_cast<const __gm__ uint64_t*>(tiling)[2],reinterpret_cast<const __gm__ uint64_t*>(tiling)[3],reinterpret_cast<const __gm__ uint64_t*>(tiling)[4],reinterpret_cast<const __gm__ uint64_t*>(tiling)[5]);
    }
    if constexpr(impl==30){
        dw_vector_entry<13>(x,w,b,y,data);
    }
    if constexpr(impl==31){
        dw_packet_entry<14>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1],reinterpret_cast<const __gm__ uint64_t*>(tiling)[2],reinterpret_cast<const __gm__ uint64_t*>(tiling)[3],reinterpret_cast<const __gm__ uint64_t*>(tiling)[4],reinterpret_cast<const __gm__ uint64_t*>(tiling)[5]);
    }
    if constexpr(impl==32){
        dw_vector_entry<14>(x,w,b,y,data);
    }
    if constexpr(impl==33){
        dw_packet_entry<15>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1],reinterpret_cast<const __gm__ uint64_t*>(tiling)[2],reinterpret_cast<const __gm__ uint64_t*>(tiling)[3],reinterpret_cast<const __gm__ uint64_t*>(tiling)[4],reinterpret_cast<const __gm__ uint64_t*>(tiling)[5]);
    }
    if constexpr(impl==34){
        dw_vector_entry<15>(x,w,b,y,data);
    }
    if constexpr(impl==35){
        dw_packet_entry<18>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1],reinterpret_cast<const __gm__ uint64_t*>(tiling)[2],reinterpret_cast<const __gm__ uint64_t*>(tiling)[3],reinterpret_cast<const __gm__ uint64_t*>(tiling)[4],reinterpret_cast<const __gm__ uint64_t*>(tiling)[5]);
    }
    if constexpr(impl==36){
        dw_vector_entry<18>(x,w,b,y,data);
    }
    if constexpr(impl==37){
        dw_packet_entry<19>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1],reinterpret_cast<const __gm__ uint64_t*>(tiling)[2],reinterpret_cast<const __gm__ uint64_t*>(tiling)[3],reinterpret_cast<const __gm__ uint64_t*>(tiling)[4],reinterpret_cast<const __gm__ uint64_t*>(tiling)[5]);
    }
    if constexpr(impl==38){
        dw_vector_entry<19>(x,w,b,y,data);
    }
    if constexpr(impl==39){
        dw_packet_entry<20>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1],reinterpret_cast<const __gm__ uint64_t*>(tiling)[2],reinterpret_cast<const __gm__ uint64_t*>(tiling)[3],reinterpret_cast<const __gm__ uint64_t*>(tiling)[4],reinterpret_cast<const __gm__ uint64_t*>(tiling)[5]);
    }
    if constexpr(impl==40){
        dw_vector_entry<20>(x,w,b,y,data);
    }
    if constexpr(impl==41){
        dw_packet_entry<21>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1],reinterpret_cast<const __gm__ uint64_t*>(tiling)[2],reinterpret_cast<const __gm__ uint64_t*>(tiling)[3],reinterpret_cast<const __gm__ uint64_t*>(tiling)[4],reinterpret_cast<const __gm__ uint64_t*>(tiling)[5]);
    }
    if constexpr(impl==42){
        dw_vector_entry<21>(x,w,b,y,data);
    }
    if constexpr(impl==43){
        dw_packet_entry<24>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1],reinterpret_cast<const __gm__ uint64_t*>(tiling)[2],reinterpret_cast<const __gm__ uint64_t*>(tiling)[3],reinterpret_cast<const __gm__ uint64_t*>(tiling)[4],reinterpret_cast<const __gm__ uint64_t*>(tiling)[5]);
    }
    if constexpr(impl==44){
        dw_vector_entry<24>(x,w,b,y,data);
    }
    if constexpr(impl==45){
        dw_packet_entry<25>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1],reinterpret_cast<const __gm__ uint64_t*>(tiling)[2],reinterpret_cast<const __gm__ uint64_t*>(tiling)[3],reinterpret_cast<const __gm__ uint64_t*>(tiling)[4],reinterpret_cast<const __gm__ uint64_t*>(tiling)[5]);
    }
    if constexpr(impl==46){
        dw_vector_entry<25>(x,w,b,y,data);
    }
    if constexpr(impl==47){
        dw_packet_entry<26>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1],reinterpret_cast<const __gm__ uint64_t*>(tiling)[2],reinterpret_cast<const __gm__ uint64_t*>(tiling)[3],reinterpret_cast<const __gm__ uint64_t*>(tiling)[4],reinterpret_cast<const __gm__ uint64_t*>(tiling)[5]);
    }
    if constexpr(impl==48){
        dw_vector_entry<26>(x,w,b,y,data);
    }
    if constexpr(impl==49){
        dw_packet_entry<27>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1],reinterpret_cast<const __gm__ uint64_t*>(tiling)[2],reinterpret_cast<const __gm__ uint64_t*>(tiling)[3],reinterpret_cast<const __gm__ uint64_t*>(tiling)[4],reinterpret_cast<const __gm__ uint64_t*>(tiling)[5]);
    }
    if constexpr(impl==50){
        dw_vector_entry<27>(x,w,b,y,data);
    }
    if constexpr(impl==51){
        dw_packet_entry<28>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1],reinterpret_cast<const __gm__ uint64_t*>(tiling)[2],reinterpret_cast<const __gm__ uint64_t*>(tiling)[3],reinterpret_cast<const __gm__ uint64_t*>(tiling)[4],reinterpret_cast<const __gm__ uint64_t*>(tiling)[5]);
    }
    if constexpr(impl==52){
        dw_vector_entry<28>(x,w,b,y,data);
    }
    if constexpr(impl==53){
        dw_packet_entry<29>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1],reinterpret_cast<const __gm__ uint64_t*>(tiling)[2],reinterpret_cast<const __gm__ uint64_t*>(tiling)[3],reinterpret_cast<const __gm__ uint64_t*>(tiling)[4],reinterpret_cast<const __gm__ uint64_t*>(tiling)[5]);
    }
    if constexpr(impl==54){
        dw_vector_entry<29>(x,w,b,y,data);
    }
    if constexpr(impl==55){
        dw_tiny_value_entry<30>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1]);
    }
    if constexpr(impl==56){
        dw_tiny_padded_entry<true,8>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1]);
    }
    if constexpr(impl==57){
        dw_tiny_padded_entry<false,8>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1]);
    }
    if constexpr(impl==58){
        dw_tiny_padded_entry<true,16,16>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1]);
    }
    if constexpr(impl==59){
        dw_tiny_padded_entry<true,16>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1]);
    }
    if constexpr(impl==60){
        dw_tiny_padded_entry<false,16>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1]);
    }
    if constexpr(impl==61){
        dw_tiny_value_entry<31,true,16,16>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1]);
    }
    if constexpr(impl==62){
        dw_tiny_value_entry<31,true,16>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1]);
    }
    if constexpr(impl==63){
        dw_tiny_value_entry<31,true>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1]);
    }
    if constexpr(impl==64){
        dw_tiny_value_entry<31,false>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1]);
    }
    if constexpr(impl==65){
        dw_stencil_value_entry<3,64,64,true>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==66){
        dw_stencil_value_entry<3,64,64,false>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==67){
        dw_stencil_value_entry<5,64,64,true>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==68){
        dw_stencil_value_entry<5,64,64,false>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==69){
        dw_stencil_value_entry<3,80,64,true>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==70){
        dw_stencil_value_entry<3,80,64,false>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==71){
        dw_stencil_value_entry<5,80,64,true>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==72){
        dw_stencil_value_entry<5,80,64,false>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==73){
        dw_stencil_value_entry<3,64,32,true>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==74){
        dw_stencil_value_entry<3,64,32,false>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==75){
        dw_stencil_value_entry<5,64,32,true>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==76){
        dw_stencil_value_entry<5,64,32,false>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==77){
        dw_stencil_value_entry<3,80,32,true>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==78){
        dw_stencil_value_entry<3,80,32,false>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==79){
        dw_stencil_value_entry<5,80,32,true>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==80){
        dw_stencil_value_entry<5,80,32,false>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==81){
        dw_stencil_native_entry<64,true,true>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==82){
        dw_stencil_native_entry<64,true,false>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==83){
        dw_stencil_native_entry<64,false,true>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==84){
        dw_stencil_native_entry<64,false,false>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==85){
        dw_stencil_block_entry<64,true>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==86){
        dw_stencil_block_entry<64,false>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==87){
        dw_stencil_value_entry<5,32,64,true>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==88){
        dw_stencil_value_entry<5,32,64,false>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==89){
        dw_stencil_native_entry<32,true,true>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==90){
        dw_stencil_native_entry<32,true,false>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==91){
        dw_stencil_native_entry<32,false,true>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==92){
        dw_stencil_native_entry<32,false,false>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==93){
        dw_stencil_block_entry<32,true>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==94){
        dw_stencil_block_entry<32,false>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==95){
        dw_stencil_value_entry<5,32,32,true>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==96){
        dw_stencil_value_entry<5,32,32,false>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==97){
        dw_halftile_pair_tail_entry<16,32,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==98){
        dw_halftile_pair_entry<16,32,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==99){
        dw_halftile_entry<16,32,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==100){
        dw_halftile_pair_tail_entry<16,32,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==101){
        dw_halftile_pair_entry<16,32,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==102){
        dw_halftile_entry<16,32,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==103){
        dw_halftile_pair_tail_entry<16,64,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==104){
        dw_halftile_pair_entry<16,64,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==105){
        dw_halftile_entry<16,64,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==106){
        dw_halftile_pair_tail_entry<16,64,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==107){
        dw_halftile_pair_entry<16,64,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==108){
        dw_halftile_entry<16,64,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==109){
        dw_halftile_dense_balanced_entry<32,32,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==110){
        dw_halftile_dense_entry<32,32,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==111){
        dw_halftile_pair_tail_entry<32,32,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==112){
        dw_halftile_pair_entry<32,32,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==113){
        dw_halftile_entry<32,32,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==114){
        dw_halftile_dense_balanced_entry<32,32,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==115){
        dw_halftile_dense_entry<32,32,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==116){
        dw_halftile_pair_tail_entry<32,32,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==117){
        dw_halftile_pair_entry<32,32,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==118){
        dw_halftile_entry<32,32,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==119){
        dw_halftile_dense_balanced_entry<32,64,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==120){
        dw_halftile_dense_entry<32,64,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==121){
        dw_halftile_pair_tail_entry<32,64,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==122){
        dw_halftile_pair_entry<32,64,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==123){
        dw_halftile_entry<32,64,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==124){
        dw_halftile_dense_balanced_entry<32,64,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==125){
        dw_halftile_dense_entry<32,64,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==126){
        dw_halftile_pair_tail_entry<32,64,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==127){
        dw_halftile_pair_entry<32,64,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==128){
        dw_halftile_entry<32,64,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==129){
        dw_halftile_pair_tail_entry<48,32,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==130){
        dw_halftile_pair_entry<48,32,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==131){
        dw_halftile_entry<48,32,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==132){
        dw_halftile_pair_tail_entry<48,32,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==133){
        dw_halftile_pair_entry<48,32,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==134){
        dw_halftile_entry<48,32,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==135){
        dw_halftile_pair_tail_entry<48,64,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==136){
        dw_halftile_pair_entry<48,64,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==137){
        dw_halftile_entry<48,64,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==138){
        dw_halftile_pair_tail_entry<48,64,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==139){
        dw_halftile_pair_entry<48,64,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==140){
        dw_halftile_entry<48,64,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==141){
        dw_halftile_dense_balanced_entry<64,32,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==142){
        dw_halftile_dense_entry<64,32,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==143){
        dw_halftile_pair_tail_entry<64,32,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==144){
        dw_halftile_pair_entry<64,32,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==145){
        dw_halftile_entry<64,32,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==146){
        dw_halftile_dense_balanced_entry<64,32,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==147){
        dw_halftile_dense_entry<64,32,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==148){
        dw_halftile_pair_tail_entry<64,32,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==149){
        dw_halftile_pair_entry<64,32,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==150){
        dw_halftile_entry<64,32,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==151){
        dw_halftile_dense_balanced_entry<64,64,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==152){
        dw_halftile_nativepipe_entry<64,64,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==153){
        dw_halftile_dense_entry<64,64,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==154){
        dw_halftile_pair_tail_entry<64,64,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==155){
        dw_halftile_pair_entry<64,64,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==156){
        dw_halftile_entry<64,64,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==157){
        dw_halftile_dense_balanced_entry<64,64,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==158){
        dw_halftile_dense_entry<64,64,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==159){
        dw_halftile_pair_tail_entry<64,64,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==160){
        dw_halftile_pair_entry<64,64,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==161){
        dw_halftile_entry<64,64,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==162){
        dw_hybrid_value_entry(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==163){
        dw_unaligned_value_entry<true>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==164){
        dw_unaligned_value_entry<false>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==165){
        dw_guard_copyrotate_entry<64,64>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==166){
        dw_guard_readbalance_entry<64>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==167){
        dw_guard_copyonly_entry<64>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==168){
        dw_guard_nc_static_entry<64>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==169){
        dw_guard_nc_value_entry(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==170){
        dw_half_single_channel_entry<32,32,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==171){
        dw_half_single_channel_entry<32,32,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==172){
        dw_half_single_channel_entry<32,64,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==173){
        dw_half_single_channel_entry<32,64,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==174){
        dw_half_single_channel_entry<64,32,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==175){
        dw_half_single_channel_entry<64,32,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0]);
    }
    if constexpr(impl==176){
        dw_gather_padded_entry<48,128,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1]);
    }
    if constexpr(impl==177){
        dw_gather_padded_entry<48,128,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1]);
    }
    if constexpr(impl==178){
        dw_gather_padded_entry<64,96,1>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1]);
    }
    if constexpr(impl==179){
        dw_gather_padded_entry<64,96,2>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1]);
    }
    if constexpr(impl==180){
        dw_window_value_entry<true>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1]);
    }
    if constexpr(impl==181){
        dw_window_value_entry<false>(x,w,b,y,data,reinterpret_cast<const __gm__ uint64_t*>(tiling)[0],reinterpret_cast<const __gm__ uint64_t*>(tiling)[1]);
    }
    if constexpr(impl==182){
        NsDepthwiseConv2D::DepthwiseTinyFirstTap<8, 8, false>(x, w, b, y, tiling);
    }
    if constexpr(impl==183){
        NsDepthwiseConv2D::DepthwiseTinyFirstTap<8, 8, true>(x, w, b, y, tiling);
    }
    if constexpr(impl==184){
        NsDepthwiseConv2D::DepthwiseTinyFirstTap<16, 16, false>(x, w, b, y);
    }
    if constexpr(impl==185){
        NsDepthwiseConv2D::DepthwiseTinyFirstTap<16, 16, true>(x, w, b, y);
    }
    if constexpr(impl==186){
        const auto attrs = uint64_t(AscendC::GetBlockNum()) << 16;
        DwStencilNativePacket<32, true, true, 0, true>(x, w, b, y, attrs);
    }
    if constexpr(impl==187){
        const auto attrs = uint64_t(AscendC::GetBlockNum()) << 16;
        DwStencilNativePacket<32, true, true, 1, true>(x, w, b, y, attrs);
    }
    if constexpr(impl==188){
        AscendC::InitSocState();
        const auto attrs = uint64_t(AscendC::GetBlockNum()) << 16;
        DwStencilNativePacket<64, true, true, 0>(x, w, b, y, attrs);
    }
    if constexpr(impl==189){
        AscendC::InitSocState();
        const auto attrs = uint64_t(AscendC::GetBlockNum()) << 16;
        DwStencilNativePacket<64, true, true, 1>(x, w, b, y, attrs);
    }
    if constexpr(impl==190){
        const uint64_t attrs=uint64_t(2)|(uint64_t(64)<<16)|(uint64_t(40)<<40)|(uint64_t(0)<<48);
        dw_halftile_nativepipe_entry<64,64,1>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==191){
        const uint64_t attrs=uint64_t(2)|(uint64_t(64)<<16)|(uint64_t(40)<<40)|(uint64_t(1)<<48);
        dw_halftile_nativepipe_entry<64,64,1>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==192){
        const uint64_t attrs=uint64_t(2)|(uint64_t(128)<<16)|(uint64_t(40)<<40)|(uint64_t(0)<<48);
        dw_halftile_nativepipe_entry<64,64,1>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==193){
        const uint64_t attrs=uint64_t(2)|(uint64_t(128)<<16)|(uint64_t(40)<<40)|(uint64_t(1)<<48);
        dw_halftile_nativepipe_entry<64,64,1>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==194){
        const uint64_t attrs=uint64_t(2)|(uint64_t(256)<<16)|(uint64_t(40)<<40)|(uint64_t(0)<<48);
        dw_halftile_nativepipe_entry<64,64,1>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==195){
        const uint64_t attrs=uint64_t(2)|(uint64_t(256)<<16)|(uint64_t(40)<<40)|(uint64_t(1)<<48);
        dw_halftile_nativepipe_entry<64,64,1>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==196){
        const uint64_t attrs=uint64_t(2)|(uint64_t(512)<<16)|(uint64_t(40)<<40)|(uint64_t(0)<<48);
        dw_halftile_nativepipe_entry<64,64,1>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==197){
        const uint64_t attrs=uint64_t(2)|(uint64_t(512)<<16)|(uint64_t(40)<<40)|(uint64_t(1)<<48);
        dw_halftile_nativepipe_entry<64,64,1>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==198){
        const uint64_t attrs=uint64_t(4)|(uint64_t(64)<<16)|(uint64_t(40)<<40)|(uint64_t(0)<<48);
        dw_halftile_nativepipe_entry<64,64,1>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==199){
        const uint64_t attrs=uint64_t(4)|(uint64_t(64)<<16)|(uint64_t(40)<<40)|(uint64_t(1)<<48);
        dw_halftile_nativepipe_entry<64,64,1>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==200){
        const uint64_t attrs=uint64_t(4)|(uint64_t(128)<<16)|(uint64_t(40)<<40)|(uint64_t(0)<<48);
        dw_halftile_nativepipe_entry<64,64,1>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==201){
        const uint64_t attrs=uint64_t(4)|(uint64_t(128)<<16)|(uint64_t(40)<<40)|(uint64_t(1)<<48);
        dw_halftile_nativepipe_entry<64,64,1>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==202){
        const uint64_t attrs=uint64_t(4)|(uint64_t(256)<<16)|(uint64_t(40)<<40)|(uint64_t(0)<<48);
        dw_halftile_nativepipe_entry<64,64,1>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==203){
        const uint64_t attrs=uint64_t(4)|(uint64_t(256)<<16)|(uint64_t(40)<<40)|(uint64_t(1)<<48);
        dw_halftile_nativepipe_entry<64,64,1>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==204){
        const uint64_t attrs=uint64_t(4)|(uint64_t(512)<<16)|(uint64_t(40)<<40)|(uint64_t(0)<<48);
        dw_halftile_nativepipe_entry<64,64,1>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==205){
        const uint64_t attrs=uint64_t(4)|(uint64_t(512)<<16)|(uint64_t(40)<<40)|(uint64_t(1)<<48);
        dw_halftile_nativepipe_entry<64,64,1>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==206){
        const uint64_t attrs=uint64_t(8)|(uint64_t(64)<<16)|(uint64_t(40)<<40)|(uint64_t(0)<<48);
        dw_halftile_nativepipe_entry<64,64,1>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==207){
        const uint64_t attrs=uint64_t(8)|(uint64_t(64)<<16)|(uint64_t(40)<<40)|(uint64_t(1)<<48);
        dw_halftile_nativepipe_entry<64,64,1>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==208){
        const uint64_t attrs=uint64_t(8)|(uint64_t(128)<<16)|(uint64_t(40)<<40)|(uint64_t(0)<<48);
        dw_halftile_nativepipe_entry<64,64,1>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==209){
        const uint64_t attrs=uint64_t(8)|(uint64_t(128)<<16)|(uint64_t(40)<<40)|(uint64_t(1)<<48);
        dw_halftile_nativepipe_entry<64,64,1>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==210){
        const uint64_t attrs=uint64_t(8)|(uint64_t(256)<<16)|(uint64_t(40)<<40)|(uint64_t(0)<<48);
        dw_halftile_nativepipe_entry<64,64,1>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==211){
        const uint64_t attrs=uint64_t(8)|(uint64_t(256)<<16)|(uint64_t(40)<<40)|(uint64_t(1)<<48);
        dw_halftile_nativepipe_entry<64,64,1>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==212){
        const uint64_t attrs=uint64_t(8)|(uint64_t(512)<<16)|(uint64_t(40)<<40)|(uint64_t(0)<<48);
        dw_halftile_nativepipe_entry<64,64,1>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==213){
        const uint64_t attrs=uint64_t(8)|(uint64_t(512)<<16)|(uint64_t(40)<<40)|(uint64_t(1)<<48);
        dw_halftile_nativepipe_entry<64,64,1>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==214){
        const uint64_t attrs=uint64_t(16)|(uint64_t(64)<<16)|(uint64_t(40)<<40)|(uint64_t(0)<<48);
        dw_halftile_nativepipe_entry<64,64,1>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==215){
        const uint64_t attrs=uint64_t(16)|(uint64_t(64)<<16)|(uint64_t(40)<<40)|(uint64_t(1)<<48);
        dw_halftile_nativepipe_entry<64,64,1>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==216){
        const uint64_t attrs=uint64_t(16)|(uint64_t(128)<<16)|(uint64_t(40)<<40)|(uint64_t(0)<<48);
        dw_halftile_nativepipe_entry<64,64,1>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==217){
        const uint64_t attrs=uint64_t(16)|(uint64_t(128)<<16)|(uint64_t(40)<<40)|(uint64_t(1)<<48);
        dw_halftile_nativepipe_entry<64,64,1>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==218){
        const uint64_t attrs=uint64_t(16)|(uint64_t(256)<<16)|(uint64_t(40)<<40)|(uint64_t(0)<<48);
        dw_halftile_nativepipe_entry<64,64,1>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==219){
        const uint64_t attrs=uint64_t(16)|(uint64_t(256)<<16)|(uint64_t(40)<<40)|(uint64_t(1)<<48);
        dw_halftile_nativepipe_entry<64,64,1>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==220){
        const uint64_t attrs=uint64_t(16)|(uint64_t(512)<<16)|(uint64_t(40)<<40)|(uint64_t(0)<<48);
        dw_halftile_nativepipe_entry<64,64,1>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==221){
        const uint64_t attrs=uint64_t(16)|(uint64_t(512)<<16)|(uint64_t(40)<<40)|(uint64_t(1)<<48);
        dw_halftile_nativepipe_entry<64,64,1>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==222){
        const uint64_t attrs=uint64_t(2)|(uint64_t(64)<<16)|(uint64_t(64)<<32)|(uint64_t(64)<<40)|((uint64_t(40)*2+0)<<48);
        dw_guard_copyrotate_entry<64,64>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==223){
        const uint64_t attrs=uint64_t(2)|(uint64_t(64)<<16)|(uint64_t(64)<<32)|(uint64_t(64)<<40)|((uint64_t(40)*2+1)<<48);
        dw_guard_copyrotate_entry<64,64>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==224){
        const uint64_t attrs=uint64_t(2)|(uint64_t(128)<<16)|(uint64_t(64)<<32)|(uint64_t(64)<<40)|((uint64_t(40)*2+0)<<48);
        dw_guard_copyrotate_entry<64,64>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==225){
        const uint64_t attrs=uint64_t(2)|(uint64_t(128)<<16)|(uint64_t(64)<<32)|(uint64_t(64)<<40)|((uint64_t(40)*2+1)<<48);
        dw_guard_copyrotate_entry<64,64>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==226){
        const uint64_t attrs=uint64_t(2)|(uint64_t(256)<<16)|(uint64_t(64)<<32)|(uint64_t(64)<<40)|((uint64_t(40)*2+0)<<48);
        dw_guard_copyrotate_entry<64,64>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==227){
        const uint64_t attrs=uint64_t(2)|(uint64_t(256)<<16)|(uint64_t(64)<<32)|(uint64_t(64)<<40)|((uint64_t(40)*2+1)<<48);
        dw_guard_copyrotate_entry<64,64>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==228){
        const uint64_t attrs=uint64_t(2)|(uint64_t(512)<<16)|(uint64_t(64)<<32)|(uint64_t(64)<<40)|((uint64_t(40)*2+0)<<48);
        dw_guard_copyrotate_entry<64,64>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==229){
        const uint64_t attrs=uint64_t(2)|(uint64_t(512)<<16)|(uint64_t(64)<<32)|(uint64_t(64)<<40)|((uint64_t(40)*2+1)<<48);
        dw_guard_copyrotate_entry<64,64>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==230){
        const uint64_t attrs=uint64_t(4)|(uint64_t(64)<<16)|(uint64_t(64)<<32)|(uint64_t(64)<<40)|((uint64_t(40)*2+0)<<48);
        dw_guard_copyrotate_entry<64,64>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==231){
        const uint64_t attrs=uint64_t(4)|(uint64_t(64)<<16)|(uint64_t(64)<<32)|(uint64_t(64)<<40)|((uint64_t(40)*2+1)<<48);
        dw_guard_copyrotate_entry<64,64>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==232){
        const uint64_t attrs=uint64_t(4)|(uint64_t(128)<<16)|(uint64_t(64)<<32)|(uint64_t(64)<<40)|((uint64_t(40)*2+0)<<48);
        dw_guard_copyrotate_entry<64,64>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==233){
        const uint64_t attrs=uint64_t(4)|(uint64_t(128)<<16)|(uint64_t(64)<<32)|(uint64_t(64)<<40)|((uint64_t(40)*2+1)<<48);
        dw_guard_copyrotate_entry<64,64>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==234){
        const uint64_t attrs=uint64_t(4)|(uint64_t(256)<<16)|(uint64_t(64)<<32)|(uint64_t(64)<<40)|((uint64_t(40)*2+0)<<48);
        dw_guard_copyrotate_entry<64,64>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==235){
        const uint64_t attrs=uint64_t(4)|(uint64_t(256)<<16)|(uint64_t(64)<<32)|(uint64_t(64)<<40)|((uint64_t(40)*2+1)<<48);
        dw_guard_copyrotate_entry<64,64>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==236){
        const uint64_t attrs=uint64_t(4)|(uint64_t(512)<<16)|(uint64_t(64)<<32)|(uint64_t(64)<<40)|((uint64_t(40)*2+0)<<48);
        dw_guard_copyrotate_entry<64,64>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==237){
        const uint64_t attrs=uint64_t(4)|(uint64_t(512)<<16)|(uint64_t(64)<<32)|(uint64_t(64)<<40)|((uint64_t(40)*2+1)<<48);
        dw_guard_copyrotate_entry<64,64>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==238){
        const uint64_t attrs=uint64_t(8)|(uint64_t(64)<<16)|(uint64_t(64)<<32)|(uint64_t(64)<<40)|((uint64_t(40)*2+0)<<48);
        dw_guard_copyrotate_entry<64,64>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==239){
        const uint64_t attrs=uint64_t(8)|(uint64_t(64)<<16)|(uint64_t(64)<<32)|(uint64_t(64)<<40)|((uint64_t(40)*2+1)<<48);
        dw_guard_copyrotate_entry<64,64>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==240){
        const uint64_t attrs=uint64_t(8)|(uint64_t(128)<<16)|(uint64_t(64)<<32)|(uint64_t(64)<<40)|((uint64_t(40)*2+0)<<48);
        dw_guard_copyrotate_entry<64,64>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==241){
        const uint64_t attrs=uint64_t(8)|(uint64_t(128)<<16)|(uint64_t(64)<<32)|(uint64_t(64)<<40)|((uint64_t(40)*2+1)<<48);
        dw_guard_copyrotate_entry<64,64>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==242){
        const uint64_t attrs=uint64_t(8)|(uint64_t(256)<<16)|(uint64_t(64)<<32)|(uint64_t(64)<<40)|((uint64_t(40)*2+0)<<48);
        dw_guard_copyrotate_entry<64,64>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==243){
        const uint64_t attrs=uint64_t(8)|(uint64_t(256)<<16)|(uint64_t(64)<<32)|(uint64_t(64)<<40)|((uint64_t(40)*2+1)<<48);
        dw_guard_copyrotate_entry<64,64>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==244){
        const uint64_t attrs=uint64_t(8)|(uint64_t(512)<<16)|(uint64_t(64)<<32)|(uint64_t(64)<<40)|((uint64_t(40)*2+0)<<48);
        dw_guard_copyrotate_entry<64,64>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==245){
        const uint64_t attrs=uint64_t(8)|(uint64_t(512)<<16)|(uint64_t(64)<<32)|(uint64_t(64)<<40)|((uint64_t(40)*2+1)<<48);
        dw_guard_copyrotate_entry<64,64>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==246){
        const uint64_t attrs=uint64_t(16)|(uint64_t(64)<<16)|(uint64_t(64)<<32)|(uint64_t(64)<<40)|((uint64_t(40)*2+0)<<48);
        dw_guard_copyrotate_entry<64,64>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==247){
        const uint64_t attrs=uint64_t(16)|(uint64_t(64)<<16)|(uint64_t(64)<<32)|(uint64_t(64)<<40)|((uint64_t(40)*2+1)<<48);
        dw_guard_copyrotate_entry<64,64>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==248){
        const uint64_t attrs=uint64_t(16)|(uint64_t(128)<<16)|(uint64_t(64)<<32)|(uint64_t(64)<<40)|((uint64_t(40)*2+0)<<48);
        dw_guard_copyrotate_entry<64,64>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==249){
        const uint64_t attrs=uint64_t(16)|(uint64_t(128)<<16)|(uint64_t(64)<<32)|(uint64_t(64)<<40)|((uint64_t(40)*2+1)<<48);
        dw_guard_copyrotate_entry<64,64>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==250){
        const uint64_t attrs=uint64_t(16)|(uint64_t(256)<<16)|(uint64_t(64)<<32)|(uint64_t(64)<<40)|((uint64_t(40)*2+0)<<48);
        dw_guard_copyrotate_entry<64,64>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==251){
        const uint64_t attrs=uint64_t(16)|(uint64_t(256)<<16)|(uint64_t(64)<<32)|(uint64_t(64)<<40)|((uint64_t(40)*2+1)<<48);
        dw_guard_copyrotate_entry<64,64>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==252){
        const uint64_t attrs=uint64_t(16)|(uint64_t(512)<<16)|(uint64_t(64)<<32)|(uint64_t(64)<<40)|((uint64_t(40)*2+0)<<48);
        dw_guard_copyrotate_entry<64,64>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==253){
        const uint64_t attrs=uint64_t(16)|(uint64_t(512)<<16)|(uint64_t(64)<<32)|(uint64_t(64)<<40)|((uint64_t(40)*2+1)<<48);
        dw_guard_copyrotate_entry<64,64>(x,w,b,y,data,attrs);
    }
    if constexpr(impl==254){
        dw_smallhalf_single_entry<0,0>(x,w,b,y,tiling);
    }
    if constexpr(impl==255){
        dw_smallhalf_single_entry<0,1>(x,w,b,y,tiling);
    }
    if constexpr(impl==256){
        dw_smallhalf_single_entry<1,0>(x,w,b,y,tiling);
    }
    if constexpr(impl==257){
        dw_smallhalf_single_entry<1,1>(x,w,b,y,tiling);
    }
    if constexpr(impl==258){
        dw_smallhalf_single_entry<2,0>(x,w,b,y,tiling);
    }
    if constexpr(impl==259){
        dw_smallhalf_single_entry<2,1>(x,w,b,y,tiling);
    }
    if constexpr(impl==260){
        dw_smallhalf_single_entry<3,0>(x,w,b,y,tiling);
    }
    if constexpr(impl==261){
        dw_smallhalf_single_entry<3,1>(x,w,b,y,tiling);
    }
    if constexpr(impl==262){
        dw_smallhalf_single_entry<4,0>(x,w,b,y,tiling);
    }
    if constexpr(impl==263){
        dw_smallhalf_single_entry<4,1>(x,w,b,y,tiling);
    }
    if constexpr(impl==264){
        dw_smallhalf_single_entry<5,0>(x,w,b,y,tiling);
    }
    if constexpr(impl==265){
        dw_smallhalf_single_entry<5,1>(x,w,b,y,tiling);
    }
    if constexpr (impl >= 266 && impl <= 289) {
        constexpr int kind = impl - 266;
        dw_smallhalf_indexed_entry<kind / 4, kind % 2 != 0, (kind / 2) % 2>(x, w, b, y, tiling);
    }
    if constexpr (impl == 370 || impl == 371) {
        dw_stencil_parity_entry<impl == 371, 2>(x, w, b, y, 0, 0);
    }
    if constexpr (impl == 290 || impl == 291) {
        const auto* packet = reinterpret_cast<const __gm__ uint64_t*>(tiling);
        dw_stencil_parity_entry<impl == 291>(x, w, b, y, packet[0], packet[1]);
    }
    if constexpr (impl == 292) {
        const auto attrs = *reinterpret_cast<const __gm__ uint64_t*>(tiling);
        AscendC::InitSocState();
        DwHybridRows<true>(x, w, b, y, data, attrs);
    }
    if constexpr (impl == 293) {
        AscendC::InitSocState();
        const auto attrs = *reinterpret_cast<const __gm__ uint64_t*>(tiling);
        DwUnalignedRows<true, true>(x, w, b, y, data, attrs);
    }
    if constexpr (impl >= 294 && impl <= 297) {
        constexpr int kind = impl - 294;
        DwShortFp16Pair<kind % 2 != 0, kind >= 2>(x, w, b, y, tiling);
    }
    if constexpr (impl >= 298 && impl <= 309) {
        constexpr int kind = impl - 298;
        DwFixedDensePair<kind / 2, kind % 2 != 0>(x, w, b, y);
    }
    if constexpr (impl >= 310 && impl <= 321) {
        constexpr int kind = impl - 310;
        DwBitViewsHalf<kind / 2, kind % 2 != 0>(x, w, b, y, tiling);
    }
    if constexpr (impl >= 360 && impl <= 369) {
        constexpr int ordinal = impl - 360;
        constexpr int fixedChannels = 64 << (ordinal / 2);
        const int blk = int(AscendC::GetBlockIdx());
        const auto attributes = *reinterpret_cast<const __gm__ uint64_t*>(
            tiling + offsetof(DepthwiseConv2DTilingData, masks) + size_t(13504 + blk * 128) * sizeof(uint32_t));
        const int hVal = int((attributes >> 32) & 255);
        const int wVal = int((attributes >> 40) & 255);
        const int outCount = ((hVal + 1) / 2) * ((wVal + 1) / 2);
        const bool alignedInput = wVal >= 41 && (hVal & 7) == 0 && (outCount & 7) == 0 &&
            (reinterpret_cast<uint64_t>(x) & 31) == 0 &&
            (reinterpret_cast<uint64_t>(y) & 31) == 0;
        if (alignedInput) {
            DwUnalignedRowsAlignedFast<ordinal % 2>(
                x, w, b, y, data, attributes, fixedChannels / 40, fixedChannels % 40);
        } else {
            AscendC::InitSocState();
            DwUnalignedRows<true, true, true, fixedChannels, ordinal % 2>(
                x, w, b, y, data, attributes);
        }
    }
    if constexpr (impl == 322) {
        AscendC::InitSocState();
        const auto attributes = *reinterpret_cast<const __gm__ uint64_t*>(tiling);
        DwUnalignedRows<true, true, true>(x, w, b, y, data, attributes);
    }
    if constexpr (impl >= 323 && impl <= 326) {
        constexpr int kind = impl - 323;
        DwHalfChannelOwner32Fast<(kind % 2) != 0>(
            x, w, b, y, 8 << ((kind / 2) % 2), int(AscendC::GetBlockNum()));
    }
    if constexpr (impl >= 327 && impl <= 330) {
        constexpr int kind = impl - 323;
        const uint64_t attributes = uint64_t(8 << ((kind / 2) % 2)) |
            (uint64_t(AscendC::GetBlockNum()) << 16) | (uint64_t(kind % 2) << 48);
        AscendC::InitSocState();
        DwHalfChannelOwnerPipe<64, 32, 1, true>(x, w, b, y, attributes);
    }
    if constexpr (impl >= 331 && impl <= 334) {
        constexpr int kind = impl - 331;
        DwStridePair::Run<kind % 2 != 0, kind >= 2>(x, w, b, y, tiling);
    }
    if constexpr (impl >= 350 && impl <= 359) {
        constexpr int ordinal = impl - 350;
        constexpr int channels = 64 << (ordinal / 2);
        constexpr int owners = 40;
        constexpr int remainder = channels % owners;
        constexpr bool splitTail = remainder > 0 && 2 * remainder <= owners;
        DwStridePair::Run<ordinal % 2 != 0, splitTail, channels, owners>(x, w, b, y, tiling);
    }
    if constexpr (impl >= 340 && impl <= 349) {
        constexpr int kind = impl - 340;
        DwBitViewsPairHalf<kind / 2, kind % 2 != 0>(x, w, b, y, tiling);
    }
    if constexpr (impl == 375 || impl == 376) {
        const int blk = int(AscendC::GetBlockIdx());
        const int slot = (blk < 40) ? blk : 0;
        const auto* sPtr = reinterpret_cast<const __gm__ uint64_t*>(
            tiling + offsetof(DepthwiseConv2DTilingData, masks) + size_t(slot) * 64);
        Dw5x5Stride2W64Fast<impl == 376>(x, w, b, y, sPtr[0], sPtr[1], sPtr[2]);
    }
    if constexpr (impl == 379 || impl == 380) {
        Dw5x5W64PairFast<impl == 380>(x, w, b, y);
    }
}
