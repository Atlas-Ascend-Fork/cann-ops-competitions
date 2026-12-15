#include "kernel_operator.h"

class KernelGateGateUpAct {
public:
__aicore__ inline KernelGateGateUpAct() {}

__aicore__ inline void RunSmall(
GM_ADDR gate1, GM_ADDR gate2, GM_ADDR up, GM_ADDR res,
uint32_t totalLength, uint32_t tileCap)
{
__ubuf__ half* g1Ub = reinterpret_cast<__ubuf__ half*>(0);
__ubuf__ half* g2Ub = g1Ub + tileCap;
__ubuf__ half* upUb = g1Ub + (tileCap << 1U);
const uint16_t blocks = static_cast<uint16_t>((totalLength + 15U) >> 4U);

copy_gm_to_ubuf(g1Ub, reinterpret_cast<__gm__ half*>(gate1), 0, 1, blocks, 0, 0);
copy_gm_to_ubuf(g2Ub, reinterpret_cast<__gm__ half*>(gate2), 0, 1, blocks, 0, 0);
copy_gm_to_ubuf(upUb, reinterpret_cast<__gm__ half*>(up), 0, 1, blocks, 0, 0);
AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

ComputeSmall1x(g1Ub, g2Ub, upUb, g1Ub, static_cast<uint16_t>(tileCap >> 7U));

AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
StoreRaw(res, 0ULL, g1Ub, 0U, totalLength);
}

__aicore__ inline void RunMulti(
GM_ADDR gate1, GM_ADDR gate2, GM_ADDR up, GM_ADDR res,
uint32_t tileLen, uint32_t numTiles, uint32_t tailLen)
{
__gm__ half* __restrict__ g1Gm = reinterpret_cast<__gm__ half*>(gate1);
__gm__ half* __restrict__ g2Gm = reinterpret_cast<__gm__ half*>(gate2);
__gm__ half* __restrict__ upGm = reinterpret_cast<__gm__ half*>(up);
__gm__ half* __restrict__ resGm = reinterpret_cast<__gm__ half*>(res);

const uint64_t tileLen64 = static_cast<uint64_t>(tileLen);
const uint32_t inSlotStride = 3U * tileLen;

// Compact 4-slot quad-buffering (EVENT_ID2..5, register-only addresses, 1 StoreRaw site!)
__ubuf__ half* ubBase = reinterpret_cast<__ubuf__ half*>(0);
__ubuf__ half* inAddr0 = ubBase;
__ubuf__ half* inAddr1 = ubBase + inSlotStride;
__ubuf__ half* inAddr2 = ubBase + (inSlotStride << 1U);
__ubuf__ half* inAddr3 = ubBase + 3U * inSlotStride;
const uint32_t outElemOff0 = 12U * tileLen;
const uint32_t outElemOff1 = 13U * tileLen;
const uint32_t outElemOff2 = 14U * tileLen;
const uint32_t outElemOff3 = 15U * tileLen;
__ubuf__ half* outAddr0 = ubBase + outElemOff0;
__ubuf__ half* outAddr1 = ubBase + outElemOff1;
__ubuf__ half* outAddr2 = ubBase + outElemOff2;
__ubuf__ half* outAddr3 = ubBase + outElemOff3;

const uint16_t fullBlocks = static_cast<uint16_t>(tileLen >> 4U);
const uint16_t tailInBlocks = static_cast<uint16_t>((tailLen + 15U) >> 4U);
const uint16_t fullQuads = static_cast<uint16_t>(tileLen >> 9U);
const uint32_t lastIdx = numTiles - 1U;
const uint32_t tailCap = (tailLen + 511U) & ~511U;
const uint16_t tailQuads = static_cast<uint16_t>(tailCap >> 9U);

// Preload tile 0 (always full since numTiles >= 2 in RunMulti)
copy_gm_to_ubuf(inAddr0, g1Gm, 0, 1, fullBlocks, 0, 0);
copy_gm_to_ubuf(inAddr0 + tileLen, g2Gm, 0, 1, fullBlocks, 0, 0);
copy_gm_to_ubuf(inAddr0 + (tileLen << 1U), upGm, 0, 1, fullBlocks, 0, 0);
AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

// Preload tile 1 (always present since numTiles >= 2 in RunMulti)
const uint32_t cap1 = (1U < lastIdx) ? tileLen : tailCap;
const uint16_t blk1 = (1U < lastIdx) ? fullBlocks : tailInBlocks;
copy_gm_to_ubuf(inAddr1, g1Gm + tileLen64, 0, 1, blk1, 0, 0);
copy_gm_to_ubuf(inAddr1 + cap1, g2Gm + tileLen64, 0, 1, blk1, 0, 0);
copy_gm_to_ubuf(inAddr1 + (cap1 << 1U), upGm + tileLen64, 0, 1, blk1, 0, 0);
AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);

// Preload tile 2 if present
if (numTiles >= 3U) {
const uint64_t off2 = tileLen64 << 1U;
const uint32_t cap2 = (2U < lastIdx) ? tileLen : tailCap;
const uint16_t blk2 = (2U < lastIdx) ? fullBlocks : tailInBlocks;
copy_gm_to_ubuf(inAddr2, g1Gm + off2, 0, 1, blk2, 0, 0);
copy_gm_to_ubuf(inAddr2 + cap2, g2Gm + off2, 0, 1, blk2, 0, 0);
copy_gm_to_ubuf(inAddr2 + (cap2 << 1U), upGm + off2, 0, 1, blk2, 0, 0);
AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
}

// Compact zero-bloat 4-slot loop (only 1 copy of copy_gm_to_ubuf, ComputeTile4x, StoreRaw!)
uint32_t slot = 0U;
uint64_t curOff = 0ULL;
const uint64_t lookaheadOff = 3ULL * tileLen64;
for (uint32_t t = 0U; t < numTiles; ++t) {
const uint32_t loadT = t + 3U;
if (loadT < numTiles) {
const uint32_t loadSlot = (slot + 3U) & 3U;
if (loadT >= 4U) {
WaitFlagSlot4<AscendC::HardEvent::V_MTE2>(loadSlot);
}
const uint64_t loadOff = curOff + lookaheadOff;
const uint32_t lCap = (loadT < lastIdx) ? tileLen : tailCap;
const uint16_t lBlk = (loadT < lastIdx) ? fullBlocks : tailInBlocks;
__ubuf__ half* dstIn = (loadSlot == 0U) ? inAddr0 :
((loadSlot == 1U) ? inAddr1 : ((loadSlot == 2U) ? inAddr2 : inAddr3));
copy_gm_to_ubuf(dstIn, g1Gm + loadOff, 0, 1, lBlk, 0, 0);
copy_gm_to_ubuf(dstIn + lCap, g2Gm + loadOff, 0, 1, lBlk, 0, 0);
copy_gm_to_ubuf(dstIn + (lCap << 1U), upGm + loadOff, 0, 1, lBlk, 0, 0);
SetFlagSlot4<AscendC::HardEvent::MTE2_V>(loadSlot);
}

WaitFlagSlot4<AscendC::HardEvent::MTE2_V>(slot);
if (t >= 4U) {
WaitFlagSlot4<AscendC::HardEvent::MTE3_V>(slot);
}

__ubuf__ half* g1Ptr = (slot == 0U) ? inAddr0 :
((slot == 1U) ? inAddr1 : ((slot == 2U) ? inAddr2 : inAddr3));
__ubuf__ half* resPtr = (slot == 0U) ? outAddr0 :
((slot == 1U) ? outAddr1 : ((slot == 2U) ? outAddr2 : outAddr3));
const uint32_t curCap = (t < lastIdx) ? tileLen : tailCap;
const uint16_t curQuads = (t < lastIdx) ? fullQuads : tailQuads;
ComputeTile4x(g1Ptr, g1Ptr + curCap, g1Ptr + (curCap << 1U), resPtr, curQuads);

const bool hasNextUse = (t + 4U < numTiles);
if (hasNextUse) {
SetFlagSlot4<AscendC::HardEvent::V_MTE2>(slot);
}
SetFlagSlot4<AscendC::HardEvent::V_MTE3>(slot);
WaitFlagSlot4<AscendC::HardEvent::V_MTE3>(slot);
if (t < lastIdx) {
copy_ubuf_to_gm(resGm + curOff, resPtr, 0, 1, fullBlocks, 0, 0);
} else {
const uint32_t outElemOff = (slot == 0U) ? outElemOff0 :
((slot == 1U) ? outElemOff1 : ((slot == 2U) ? outElemOff2 : outElemOff3));
StoreRaw(res, curOff, resPtr, outElemOff << 1U, tailLen);
}
if (hasNextUse) {
SetFlagSlot4<AscendC::HardEvent::MTE3_V>(slot);
}

slot = (slot + 1U) & 3U;
curOff += tileLen64;
}
}

private:
template <AscendC::HardEvent Ev>
__aicore__ static inline void SetFlagSlot4(uint32_t slot)
{
if (slot == 0U) {
AscendC::SetFlag<Ev>(EVENT_ID2);
} else if (slot == 1U) {
AscendC::SetFlag<Ev>(EVENT_ID3);
} else if (slot == 2U) {
AscendC::SetFlag<Ev>(EVENT_ID4);
} else {
AscendC::SetFlag<Ev>(EVENT_ID5);
}
}

template <AscendC::HardEvent Ev>
__aicore__ static inline void WaitFlagSlot4(uint32_t slot)
{
if (slot == 0U) {
AscendC::WaitFlag<Ev>(EVENT_ID2);
} else if (slot == 1U) {
AscendC::WaitFlag<Ev>(EVENT_ID3);
} else if (slot == 2U) {
AscendC::WaitFlag<Ev>(EVENT_ID4);
} else {
AscendC::WaitFlag<Ev>(EVENT_ID5);
}
}

__aicore__ static inline void StoreRaw(
GM_ADDR resBase, uint64_t gmOffset, __ubuf__ half* outUb, uint32_t outByteOff, uint32_t len)
{
if ((len & 15U) == 0U) {
copy_ubuf_to_gm(reinterpret_cast<__gm__ half*>(resBase) + gmOffset, outUb, 0, 1,
static_cast<uint16_t>(len >> 4U), 0, 0);
} else {
AscendC::GlobalTensor<half> resGm;
resGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(resBase) + gmOffset, len);
AscendC::TBuffAddr addr{};
addr.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECIN);
addr.bufferAddr = static_cast<uint64_t>(outByteOff);
addr.dataLen = ((len * sizeof(half)) + 511U) & ~511U;
AscendC::LocalTensor<half> outLocal;
outLocal.SetAddr(addr);
AscendC::DataCopyExtParams cp{1U, static_cast<uint32_t>(len * sizeof(half)), 0U, 0U, 0U};
AscendC::DataCopyPad(resGm[0], outLocal, cp);
}
}

__aicore__ static inline void ComputeSmall1x(
__ubuf__ half* g1Ptr, __ubuf__ half* g2Ptr, __ubuf__ half* upPtr, __ubuf__ half* resPtr,
uint16_t repeat)
{
__VEC_SCOPE__ {
AscendC::MicroAPI::RegTensor<half> g1, g2, u, t1, t2;
AscendC::MicroAPI::MaskReg preg =
AscendC::MicroAPI::CreateMask<half, AscendC::MicroAPI::MaskPattern::ALL>();
for (uint16_t i = 0; i < repeat; ++i) {
const uint32_t off = static_cast<uint32_t>(i) << 7U;
AscendC::MicroAPI::DataCopy<half, AscendC::MicroAPI::LoadDist::DIST_NORM>(g1, g1Ptr + off);
AscendC::MicroAPI::DataCopy<half, AscendC::MicroAPI::LoadDist::DIST_NORM>(g2, g2Ptr + off);

AscendC::MicroAPI::Neg(t1, g1, preg);
AscendC::MicroAPI::Muls(t2, g2, static_cast<half>(-1.702f), preg);
AscendC::MicroAPI::Exp(t1, t1, preg);
AscendC::MicroAPI::DataCopy<half, AscendC::MicroAPI::LoadDist::DIST_NORM>(u, upPtr + off);
AscendC::MicroAPI::Exp(t2, t2, preg);
AscendC::MicroAPI::Adds(t1, t1, static_cast<half>(1.0f), preg);
AscendC::MicroAPI::Adds(t2, t2, static_cast<half>(1.0f), preg);
vrec(t1, t1, preg);
vrec(t2, t2, preg);
AscendC::MicroAPI::Mul(t1, g1, t1, preg);
AscendC::MicroAPI::MulAddDst(t1, g2, t2, preg);
AscendC::MicroAPI::Mul(t1, t1, u, preg);

AscendC::MicroAPI::DataCopy<half, AscendC::MicroAPI::StoreDist::DIST_NORM>(resPtr + off, t1, preg);
}
}
}

__aicore__ static inline void ComputeTile4x(
__ubuf__ half* __restrict__ g1Ptr,
__ubuf__ half* __restrict__ g2Ptr,
__ubuf__ half* __restrict__ upPtr,
__ubuf__ half* __restrict__ resPtr,
uint16_t quads)
{
__ubuf__ half* __restrict__ g1Ptr1 = g1Ptr + 128U;
__ubuf__ half* __restrict__ g1Ptr2 = g1Ptr + 256U;
__ubuf__ half* __restrict__ g1Ptr3 = g1Ptr + 384U;
__ubuf__ half* __restrict__ g2Ptr1 = g2Ptr + 128U;
__ubuf__ half* __restrict__ g2Ptr2 = g2Ptr + 256U;
__ubuf__ half* __restrict__ g2Ptr3 = g2Ptr + 384U;
__ubuf__ half* __restrict__ upPtr1 = upPtr + 128U;
__ubuf__ half* __restrict__ upPtr2 = upPtr + 256U;
__ubuf__ half* __restrict__ upPtr3 = upPtr + 384U;
__ubuf__ half* __restrict__ resPtr1 = resPtr + 128U;
__ubuf__ half* __restrict__ resPtr2 = resPtr + 256U;
__ubuf__ half* __restrict__ resPtr3 = resPtr + 384U;
__VEC_SCOPE__ {
AscendC::MicroAPI::RegTensor<half> g1a, g2a, g1b, g2b, g1c, g2c, g1d, g2d;
AscendC::MicroAPI::RegTensor<half> t1a, t2a, t1b, t2b, t1c, t2c, t1d, t2d;
AscendC::MicroAPI::RegTensor<half> ua, ub, uc, ud;
AscendC::MicroAPI::RegTensor<half> cNeg1702, cOne;
AscendC::MicroAPI::MaskReg preg =
AscendC::MicroAPI::CreateMask<half, AscendC::MicroAPI::MaskPattern::ALL>();
AscendC::MicroAPI::Duplicate(cNeg1702, static_cast<half>(-1.702f), preg);
AscendC::MicroAPI::Duplicate(cOne, static_cast<half>(1.0f), preg);
for (uint16_t i = 0; i < quads; ++i) {
AscendC::MicroAPI::AddrReg off = AscendC::MicroAPI::CreateAddrReg<half>(i, 512U);

AscendC::MicroAPI::DataCopy<half, AscendC::MicroAPI::LoadDist::DIST_NORM>(g1a, g1Ptr, off);
AscendC::MicroAPI::DataCopy<half, AscendC::MicroAPI::LoadDist::DIST_NORM>(g2a, g2Ptr, off);
AscendC::MicroAPI::DataCopy<half, AscendC::MicroAPI::LoadDist::DIST_NORM>(g1b, g1Ptr1, off);
AscendC::MicroAPI::DataCopy<half, AscendC::MicroAPI::LoadDist::DIST_NORM>(g2b, g2Ptr1, off);

AscendC::MicroAPI::Neg(t1a, g1a, preg);
AscendC::MicroAPI::Mul(t2a, g2a, cNeg1702, preg);
AscendC::MicroAPI::DataCopy<half, AscendC::MicroAPI::LoadDist::DIST_NORM>(g1c, g1Ptr2, off);
AscendC::MicroAPI::DataCopy<half, AscendC::MicroAPI::LoadDist::DIST_NORM>(g2c, g2Ptr2, off);

AscendC::MicroAPI::Neg(t1b, g1b, preg);
AscendC::MicroAPI::Mul(t2b, g2b, cNeg1702, preg);
AscendC::MicroAPI::DataCopy<half, AscendC::MicroAPI::LoadDist::DIST_NORM>(g1d, g1Ptr3, off);
AscendC::MicroAPI::DataCopy<half, AscendC::MicroAPI::LoadDist::DIST_NORM>(g2d, g2Ptr3, off);

AscendC::MicroAPI::Exp(t1a, t1a, preg);
AscendC::MicroAPI::Neg(t1c, g1c, preg);
AscendC::MicroAPI::Exp(t2a, t2a, preg);
AscendC::MicroAPI::Mul(t2c, g2c, cNeg1702, preg);
AscendC::MicroAPI::DataCopy<half, AscendC::MicroAPI::LoadDist::DIST_NORM>(ua, upPtr, off);

AscendC::MicroAPI::Exp(t1b, t1b, preg);
AscendC::MicroAPI::Neg(t1d, g1d, preg);
AscendC::MicroAPI::Exp(t2b, t2b, preg);
AscendC::MicroAPI::Mul(t2d, g2d, cNeg1702, preg);
AscendC::MicroAPI::DataCopy<half, AscendC::MicroAPI::LoadDist::DIST_NORM>(ub, upPtr1, off);

AscendC::MicroAPI::Add(t1a, t1a, cOne, preg);
AscendC::MicroAPI::Exp(t1c, t1c, preg);
AscendC::MicroAPI::Add(t2a, t2a, cOne, preg);
AscendC::MicroAPI::Exp(t2c, t2c, preg);
AscendC::MicroAPI::DataCopy<half, AscendC::MicroAPI::LoadDist::DIST_NORM>(uc, upPtr2, off);

AscendC::MicroAPI::Add(t1b, t1b, cOne, preg);
AscendC::MicroAPI::Exp(t1d, t1d, preg);
AscendC::MicroAPI::Add(t2b, t2b, cOne, preg);
AscendC::MicroAPI::Exp(t2d, t2d, preg);
AscendC::MicroAPI::DataCopy<half, AscendC::MicroAPI::LoadDist::DIST_NORM>(ud, upPtr3, off);

vrec(t1a, t1a, preg);
AscendC::MicroAPI::Add(t1c, t1c, cOne, preg);
vrec(t2a, t2a, preg);
AscendC::MicroAPI::Add(t2c, t2c, cOne, preg);

vrec(t1b, t1b, preg);
AscendC::MicroAPI::Add(t1d, t1d, cOne, preg);
vrec(t2b, t2b, preg);
AscendC::MicroAPI::Add(t2d, t2d, cOne, preg);

AscendC::MicroAPI::Mul(t1a, g1a, t1a, preg);
vrec(t1c, t1c, preg);
AscendC::MicroAPI::Mul(t1b, g1b, t1b, preg);
vrec(t2c, t2c, preg);

AscendC::MicroAPI::MulAddDst(t1a, g2a, t2a, preg);
vrec(t1d, t1d, preg);
AscendC::MicroAPI::MulAddDst(t1b, g2b, t2b, preg);
vrec(t2d, t2d, preg);

AscendC::MicroAPI::Mul(t1c, g1c, t1c, preg);
AscendC::MicroAPI::Mul(t1a, t1a, ua, preg);
AscendC::MicroAPI::Mul(t1d, g1d, t1d, preg);
AscendC::MicroAPI::Mul(t1b, t1b, ub, preg);

AscendC::MicroAPI::MulAddDst(t1c, g2c, t2c, preg);
AscendC::MicroAPI::DataCopy<half, AscendC::MicroAPI::StoreDist::DIST_NORM>(resPtr, t1a, off, preg);
AscendC::MicroAPI::MulAddDst(t1d, g2d, t2d, preg);
AscendC::MicroAPI::DataCopy<half, AscendC::MicroAPI::StoreDist::DIST_NORM>(resPtr1, t1b, off, preg);

AscendC::MicroAPI::Mul(t1c, t1c, uc, preg);
AscendC::MicroAPI::Mul(t1d, t1d, ud, preg);
AscendC::MicroAPI::DataCopy<half, AscendC::MicroAPI::StoreDist::DIST_NORM>(resPtr2, t1c, off, preg);
AscendC::MicroAPI::DataCopy<half, AscendC::MicroAPI::StoreDist::DIST_NORM>(resPtr3, t1d, off, preg);
}
}
}
};

extern "C" __global__ __aicore__ void gate_gate_up_act(
GM_ADDR gate1, GM_ADDR gate2, GM_ADDR up, GM_ADDR res, GM_ADDR workspace, GM_ADDR tiling)
{
(void)workspace;
if (AscendC::GetBlockIdx() > 0) {
return;
}
GET_TILING_DATA(tilingData, tiling);
const uint32_t totalLength = tilingData.totalLength;
if (totalLength == 0U) {
return;
}
KernelGateGateUpAct op;
if (tilingData.numTiles == 1U) {
op.RunSmall(gate1, gate2, up, res, totalLength, tilingData.tileLen);
} else {
op.RunMulti(gate1, gate2, up, res, tilingData.tileLen,
tilingData.numTiles, tilingData.tailLen);
}
}