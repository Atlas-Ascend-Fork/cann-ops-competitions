// The packaging compiler supplies the selected tiling key. A direct kernel
// invocation without a specialized key dispatches from exactly the same size ranges.
#ifdef TILING_KEY_VAR
#define GGUA_STATIC_KEY 1
#else
#define GGUA_STATIC_KEY 0
#endif
#if __has_include("interface/micro_api/kernel_micro_intf.h")
#define GATE_GATE_UP_ACT_LEGACY_DDK 1
// DDK 6.1.1 places the standard-library implementations in a sibling API directory.
#if __has_include("../api/lib/std/tuple.h") && !__has_include("impl/std/tuple/tuple_impl.h")
#include "kernel_macros.h"
#include "../api/lib/std/tuple.h"
#include "../api/lib/std/type_traits.h"
#include "../api/lib/std/utility.h"
#endif
#endif

#include "kernel_operator.h"

namespace {

using AscendC::HardEvent;

#if defined(GATE_GATE_UP_ACT_LEGACY_DDK)
namespace Reg = AscendC::MicroAPI;
#define GATE_GATE_UP_ACT_VF_CALLEE __aicore__
#define GATE_GATE_UP_ACT_VF __aicore__
#define GATE_GATE_UP_ACT_LOAD Reg::DataCopy
#define GATE_GATE_UP_ACT_STORE Reg::DataCopy
#define GATE_GATE_UP_ACT_GATHER Reg::DataCopyGather
#else
namespace Reg = AscendC::Reg;
#define GATE_GATE_UP_ACT_VF_CALLEE __simd_callee__
#define GATE_GATE_UP_ACT_VF __simd_vf__
#define GATE_GATE_UP_ACT_LOAD Reg::LoadAlign
#define GATE_GATE_UP_ACT_STORE Reg::StoreAlign
#define GATE_GATE_UP_ACT_GATHER Reg::Gather
#endif

constexpr uint32_t kLanes = AscendC::GetVecLen() / sizeof(half);
constexpr uint32_t kElementsPerBlock = 32 / sizeof(half);

// Direct path (totalLength <= kLookupThreshold): up to 4 slots x 2048 non-aliased = 64 KB.
constexpr uint32_t kDirectMaxSlots = 4;
constexpr uint32_t kDirectMaxTileLength = 2048;
constexpr uint32_t kLookupThreshold = 4096;
static_assert(kDirectMaxTileLength % kLanes == 0, "direct tile aligned");
static_assert(4 * kDirectMaxSlots * kDirectMaxTileLength * sizeof(half) <= 128 * 1024, "direct ub fit");

// The wide path stores only two FP16 registers of interpolation coefficients in UB.
static_assert(kLanes == 128, "FP16 coefficient grid requires 128 lanes");
constexpr uint32_t kLutTotal = 2 * kLanes;
constexpr uint32_t kHybridMaxSlots = 3;
constexpr uint32_t kHybridTileLength = 4096;
static_assert((kLutTotal + 4 * kHybridMaxSlots * kHybridTileLength) * sizeof(half) <= 122880, "UB capacity");

constexpr Reg::CastTrait kWidenEven = {
    Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
constexpr Reg::CastTrait kWidenOdd = {
    Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
constexpr Reg::CastTrait kNarrowEven = {
    Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
constexpr Reg::CastTrait kNarrowOdd = {
    Reg::RegLayout::ONE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

template <typename To, typename From>
GATE_GATE_UP_ACT_VF_CALLEE inline void BitCast(Reg::RegTensor<To>& dst, Reg::RegTensor<From>& src)
{
    dst.reg[0] = __builtin_bit_cast(typename Reg::RegTensor<To>::RegType, src.reg[0]);
}

__aicore__ inline AscendC::LocalTensor<half> MakeLocalTensor(
    AscendC::TPosition position, uint32_t elemOffset, uint32_t count)
{
#if defined(GATE_GATE_UP_ACT_LEGACY_DDK)
    AscendC::LocalTensor<half> local;
    AscendC::TBuffAddr address{};
    address.dataLen = count * sizeof(half);
    address.bufferAddr = elemOffset * sizeof(half);
    address.logicPos = static_cast<uint8_t>(position);
    local.SetAddr(address);
    return local;
#else
    return AscendC::LocalTensor<half>(position, elemOffset * sizeof(half), count);
#endif
}

__aicore__ inline void CopyGmInMaybePad(
    const AscendC::LocalTensor<half>& dst, const AscendC::GlobalTensor<half>& src, uint32_t count)
{
    if (count % kElementsPerBlock == 0) {
        AscendC::DataCopy(dst, src, count);
    } else {
        const AscendC::DataCopyExtParams copy{1, count * static_cast<uint32_t>(sizeof(half)), 0, 0, 0};
        const AscendC::DataCopyPadExtParams<half> pad{false, 0, 0, static_cast<half>(0.0f)};
        AscendC::DataCopyPad(dst, src, copy, pad);
    }
}

__aicore__ inline void CopyUbOutMaybePad(
    const AscendC::GlobalTensor<half>& dst, const AscendC::LocalTensor<half>& src, uint32_t count)
{
    if (count % kElementsPerBlock == 0) {
        AscendC::DataCopy(dst, src, count);
    } else {
        const AscendC::DataCopyExtParams copy{1, count * static_cast<uint32_t>(sizeof(half)), 0, 0, 0};
        AscendC::DataCopyPad(dst, src, copy);
    }
}

GATE_GATE_UP_ACT_VF inline void ComputeTileFp16(
    __ubuf__ half* gate1, __ubuf__ half* gate2, __ubuf__ half* up, __ubuf__ half* out, uint32_t count)
{
    Reg::MaskReg halfMask = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    const uint16_t repeats = static_cast<uint16_t>((count + kLanes - 1) / kLanes);
    for (uint16_t repeat = 0; repeat < repeats; ++repeat) {
        const uint32_t offset = repeat * kLanes;
        Reg::RegTensor<half> x1, x2, xUp, n1, n2, e1, e2, d1, d2, t1, t2, acc;
        GATE_GATE_UP_ACT_LOAD(x1, gate1 + offset);
        GATE_GATE_UP_ACT_LOAD(x2, gate2 + offset);
        GATE_GATE_UP_ACT_LOAD(xUp, up + offset);

        Reg::Neg(n1, x1, halfMask);
        Reg::Abs(n2, x2, halfMask);
        Reg::Muls(n2, n2, static_cast<half>(-1.702f), halfMask);
        Reg::Exp(e1, n1, halfMask);
        Reg::Exp(e2, n2, halfMask);
        Reg::Adds(d1, e1, static_cast<half>(1.0f), halfMask);
        Reg::Adds(d2, e2, static_cast<half>(1.0f), halfMask);
        Reg::Div(t1, x1, d1, halfMask);
        // Use exp(-beta*abs(x)) so no FP16 exponential overflows at the negative endpoint.
        Reg::RegTensor<half> neg, pos;
        Reg::Mins(neg, x2, static_cast<half>(0), halfMask);
        Reg::Relu(pos, x2, halfMask);
        Reg::MulAddDst(pos, neg, e2, halfMask);
        Reg::Div(t2, pos, d2, halfMask);
        Reg::Add(acc, t1, t2, halfMask);
        Reg::Mul(acc, acc, xUp, halfMask);
        GATE_GATE_UP_ACT_STORE(out + offset, acc, halfMask);
    }
}

// abs(x)+123 crosses the FP16 exponent boundary at |x|=5. Its low seven bits
// identify knots 1/16 apart near the curved region and 1/8 apart in the tails.
template <const Reg::CastTrait& W, const Reg::CastTrait& N>
GATE_GATE_UP_ACT_VF_CALLEE inline void AffineHalf(Reg::RegTensor<half>& center, Reg::MaskReg& fm,
    Reg::MaskReg& hm, Reg::RegTensor<half>& slope, Reg::RegTensor<half>& intercept)
{
    Reg::RegTensor<float> x,z,one,s,g,a,b,tmp;
    Reg::Cast<float,half,W>(x,center,hm); Reg::Duplicate(one,1.0f);
    Reg::Muls(z,x,1.702f,fm); Reg::Exp(z,z,fm); Reg::Adds(z,z,1.0f,fm); Reg::Div(s,one,z,fm);
    Reg::Sub(g,one,s,fm); Reg::Mul(g,g,s,fm); Reg::Muls(a,g,1.702f,fm);
    Reg::Cast<half,float,N>(slope,a,fm); Reg::Cast<float,half,W>(a,slope,hm);
    Reg::Neg(b,s,fm); Reg::Mul(tmp,a,x,fm); Reg::Sub(b,b,tmp,fm); Reg::Cast<half,float,N>(intercept,b,fm);
}
GATE_GATE_UP_ACT_VF inline void BuildSigmoidLut(__ubuf__ half* dst)
{
    Reg::MaskReg fm=Reg::CreateMask<float,Reg::MaskPattern::ALL>();
    Reg::MaskReg hm=Reg::CreateMask<half,Reg::MaskPattern::ALL>();
    Reg::RegTensor<int16_t> raw,mask;
    Reg::Arange(raw,static_cast<int16_t>(80)); Reg::Duplicate(mask,static_cast<int16_t>(127));
    Reg::And(raw,raw,mask,hm); Reg::Adds(raw,raw,static_cast<int16_t>(0x57b0),hm);
    Reg::RegTensor<half> center,ae,be,ao,bo; BitCast(center,raw); Reg::Adds(center,center,static_cast<half>(-123),hm);
    AffineHalf<kWidenEven,kNarrowEven>(center,fm,hm,ae,be); AffineHalf<kWidenOdd,kNarrowOdd>(center,fm,hm,ao,bo);
    Reg::Select(ae,ae,ao,fm);Reg::Select(be,be,bo,fm);GATE_GATE_UP_ACT_STORE(dst,ae,hm);GATE_GATE_UP_ACT_STORE(dst+kLanes,be,hm);
}
GATE_GATE_UP_ACT_VF_CALLEE inline void AffineGate2(Reg::RegTensor<half>& result, Reg::RegTensor<half>& x,
    Reg::RegTensor<half>& a,Reg::RegTensor<half>& b,Reg::MaskReg& m)
{
    Reg::RegTensor<half> u,encoded,slope,intercept,pos; Reg::RegTensor<uint16_t> idx;
    Reg::Abs(u,x,m); Reg::Adds(encoded,u,static_cast<half>(123),m); BitCast(idx,encoded);
    Reg::Gather<half,uint16_t>(slope,a,idx);Reg::Gather<half,uint16_t>(intercept,b,idx);
    Reg::Relu(pos,x,m); Reg::MulAddDst(intercept,slope,u,m); Reg::MulAddDst(pos,intercept,u,m); result=pos;
}

// Computing gate1 on the SFU and gate2 on the register-permute pipe avoids UB gathers in the main loop.
GATE_GATE_UP_ACT_VF inline void ComputeHybridTile(
    __ubuf__ half* gate1, __ubuf__ half* gate2, __ubuf__ half* up, __ubuf__ half* out,
    __ubuf__ half* coeffs, uint32_t count)
{
    Reg::MaskReg m = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    Reg::RegTensor<half> slopes, intercepts;
    GATE_GATE_UP_ACT_LOAD(slopes, coeffs);
    GATE_GATE_UP_ACT_LOAD(intercepts, coeffs + kLanes);
    const uint16_t repeats = static_cast<uint16_t>((count + kLanes - 1) / kLanes);
    for (uint16_t i = 0; i < repeats; ++i) {
        const uint32_t off = static_cast<uint32_t>(i) * kLanes;
        Reg::RegTensor<half> x1, x2, xUp, den, t1, t2;
        GATE_GATE_UP_ACT_LOAD(x1, gate1 + off);
        GATE_GATE_UP_ACT_LOAD(x2, gate2 + off);
        GATE_GATE_UP_ACT_LOAD(xUp, up + off);
        Reg::Neg(den, x1, m);
        Reg::Exp(den, den, m);
        Reg::Adds(den, den, static_cast<half>(1), m);
        Reg::Div(t1, x1, den, m);
        AffineGate2(t2, x2, slopes, intercepts, m);
        Reg::Add(t1, t1, t2, m);
        Reg::Mul(t1, t1, xUp, m);
        GATE_GATE_UP_ACT_STORE(out + off, t1, m);
    }
}

constexpr uint32_t kLargeAliasSlots=3,kLargeAliasTile=6144;
static_assert((kLutTotal+3*kLargeAliasSlots*kLargeAliasTile)*sizeof(half)<=122880,"wide aliased inputs fit UB");
// Calibrate a factored sigmoid approximation entirely on the device: s(x) = A_i * (x - R_i).
// For each interval, start with its sigmoid secant and refine the representable root/slope pair
// against analytic values inside the interval. The fit includes both FP16 product roundings.
// No input tensor, saved state from prior invocations, or host-generated table enters the fit.
GATE_GATE_UP_ACT_VF_CALLEE inline void RootSigF(Reg::RegTensor<float>& out,Reg::RegTensor<float>& x,float beta,Reg::MaskReg& fm){
    Reg::RegTensor<float> one;Reg::Duplicate(one,1.f);Reg::Muls(out,x,-beta,fm);Reg::Exp(out,out,fm);Reg::Adds(out,out,1.f,fm);Reg::Div(out,one,out,fm);
}
GATE_GATE_UP_ACT_VF_CALLEE inline void RootRef(Reg::RegTensor<half>& xh,Reg::RegTensor<float>& gold,
    Reg::RegTensor<float>& l,Reg::RegTensor<float>& width,float fraction,float beta,Reg::MaskReg& fm,Reg::MaskReg& hm){
    Reg::RegTensor<float> x;Reg::Muls(x,width,fraction,fm);Reg::Add(x,x,l,fm);Reg::Cast<half,float,kNarrowEven>(xh,x,fm);Reg::Cast<float,half,kWidenEven>(x,xh,hm);
    RootSigF(gold,x,beta,fm);Reg::Mul(gold,gold,x,fm);
}
GATE_GATE_UP_ACT_VF_CALLEE inline void RootError(Reg::RegTensor<float>& mx,Reg::RegTensor<float>& sum,
    Reg::RegTensor<half>& xh,Reg::RegTensor<float>& truth,Reg::RegTensor<half>& root,Reg::RegTensor<half>& slope,
    Reg::MaskReg& fm,Reg::MaskReg& hm){
    Reg::RegTensor<half> tmp;Reg::RegTensor<float> e;
    Reg::Sub(tmp,xh,root,hm);Reg::Mul(tmp,tmp,slope,hm);Reg::Mul(tmp,tmp,xh,hm);
    Reg::Cast<float,half,kWidenEven>(e,tmp,hm);Reg::Sub(e,e,truth,fm);Reg::Abs(e,e,fm);Reg::Max(mx,mx,e,fm);Reg::Add(sum,sum,e,fm);
}
GATE_GATE_UP_ACT_VF_CALLEE inline void RootHalf(__ubuf__ half* dst,uint16_t laneStart,float beta){
    Reg::MaskReg fm=Reg::CreateMask<float,Reg::MaskPattern::ALL>(),hm=Reg::CreateMask<half,Reg::MaskPattern::ALL>();
    Reg::RegTensor<float> c,l,r,h,zc,sl,zr,a0,root0;Reg::RegTensor<half> cH,rt0;
    {
        Reg::RegTensor<int32_t> idx,mask,word,prev,next;Reg::Arange(idx,static_cast<int32_t>(laneStart)+92);Reg::Duplicate(mask,static_cast<int32_t>(127));Reg::And(idx,idx,mask,fm);Reg::Adds(idx,idx,static_cast<int32_t>(0x5ba4),fm);
        Reg::ShiftLefts(word,idx,static_cast<int16_t>(13),fm);Reg::Adds(word,word,static_cast<int32_t>(0x38000000),fm);
        Reg::Adds(prev,word,static_cast<int32_t>(-8192),fm);Reg::Adds(next,word,static_cast<int32_t>(8192),fm);BitCast(c,word);BitCast(l,prev);BitCast(r,next);
        Reg::Adds(c,c,-254.5f,fm);Reg::Adds(l,l,-254.5f,fm);Reg::Adds(r,r,-254.5f,fm);Reg::Add(l,l,c,fm);Reg::Muls(l,l,0.5f,fm);Reg::Add(r,r,c,fm);Reg::Muls(r,r,0.5f,fm);Reg::Sub(h,r,l,fm);
    }
    RootSigF(zc,c,beta,fm);RootSigF(sl,l,beta,fm);RootSigF(zr,r,beta,fm);
    Reg::Sub(a0,zr,sl,fm);Reg::Div(a0,a0,h,fm);Reg::Sub(root0,c,l,fm);Reg::Mul(root0,root0,a0,fm);Reg::Add(zc,zc,sl,fm);Reg::Add(zc,zc,root0,fm);Reg::Muls(zc,zc,0.5f,fm);
    Reg::Maxs(a0,a0,1e-10f,fm);Reg::Div(root0,zc,a0,fm);Reg::Sub(root0,c,root0,fm);Reg::Maxs(root0,root0,-254.5f,fm);
    Reg::Cast<half,float,kNarrowEven>(rt0,root0,fm);Reg::Cast<half,float,kNarrowEven>(cH,c,fm);
    Reg::RegTensor<half> x0;Reg::RegTensor<float> gold0;RootRef(x0,gold0,l,h,0.052857143f,beta,fm,hm);
    Reg::RegTensor<half> x1;Reg::RegTensor<float> gold1;RootRef(x1,gold1,l,h,0.195714286f,beta,fm,hm);
    Reg::RegTensor<half> x2;Reg::RegTensor<float> gold2;RootRef(x2,gold2,l,h,0.338571429f,beta,fm,hm);
    Reg::RegTensor<half> x3;Reg::RegTensor<float> gold3;RootRef(x3,gold3,l,h,0.481428571f,beta,fm,hm);
    Reg::RegTensor<half> x4;Reg::RegTensor<float> gold4;RootRef(x4,gold4,l,h,0.624285714f,beta,fm,hm);
    Reg::RegTensor<half> x5;Reg::RegTensor<float> gold5;RootRef(x5,gold5,l,h,0.767142857f,beta,fm,hm);
    Reg::RegTensor<half> x6;Reg::RegTensor<float> gold6;RootRef(x6,gold6,l,h,0.910000000f,beta,fm,hm);
    Reg::RegTensor<float> best,bR,bA;Reg::Duplicate(best,1.0e8f);Reg::Duplicate(bR,0.f);Reg::Duplicate(bA,0.f);
    Reg::RegTensor<int16_t> rootBits;BitCast(rootBits,rt0);
    for(uint16_t ir=0;ir<5;++ir){
        Reg::RegTensor<int16_t> rb,baseAB;Reg::RegTensor<half> rh,dh,ah;Reg::RegTensor<float> df,rf;
        Reg::Adds(rb,rootBits,static_cast<int16_t>(ir-2),hm);BitCast(rh,rb);Reg::Sub(dh,cH,rh,hm);Reg::Cast<float,half,kWidenEven>(df,dh,hm);Reg::Div(df,zc,df,fm);Reg::Cast<half,float,kNarrowEven>(ah,df,fm);BitCast(baseAB,ah);Reg::Cast<float,half,kWidenEven>(rf,rh,hm);
        for(uint16_t ia=0;ia<3;++ia){Reg::RegTensor<int16_t> ab;Reg::RegTensor<half> sa;Reg::RegTensor<float> score,mx,af;Reg::MaskReg better;
            Reg::Adds(ab,baseAB,static_cast<int16_t>(ia-1),hm);BitCast(sa,ab);Reg::Duplicate(score,0.f);Reg::Duplicate(mx,0.f);
            RootError(mx,score,x0,gold0,rh,sa,fm,hm);
            RootError(mx,score,x1,gold1,rh,sa,fm,hm);
            RootError(mx,score,x2,gold2,rh,sa,fm,hm);
            RootError(mx,score,x3,gold3,rh,sa,fm,hm);
            RootError(mx,score,x4,gold4,rh,sa,fm,hm);
            RootError(mx,score,x5,gold5,rh,sa,fm,hm);
            RootError(mx,score,x6,gold6,rh,sa,fm,hm);
            Reg::Muls(score,score,0.071428571f,fm);Reg::Add(score,score,mx,fm);Reg::Cast<float,half,kWidenEven>(af,sa,hm);
            Reg::Compare<float,AscendC::CMPMODE::LT>(better,score,best,fm);Reg::Select(bR,rf,bR,better);Reg::Select(bA,af,bA,better);Reg::Select(best,score,best,better);
        }
    }
    // For a whole cell rounding to sigmoid=1, use the encoding origin as root.
    // Then x-root is the constant encoded knot throughout that cell. Bias the
    // rounded reciprocal toward the middle of the FP16 rounding interval of 1.
    Reg::MaskReg saturated;Reg::RegTensor<float> kl,anchor,scaler,enc;
    Reg::Muls(kl,l,beta,fm);Reg::CompareScalar<float,AscendC::CMPMODE::GE>(saturated,kl,8.4f,fm);
    Reg::Duplicate(anchor,-254.5f);Reg::Adds(enc,c,254.5f,fm);Reg::Duplicate(scaler,1.0001220703125f);
    Reg::Div(scaler,scaler,enc,fm);Reg::Select(bR,anchor,bR,saturated);Reg::Select(bA,scaler,bA,saturated);
    Reg::RegTensor<half> rr,aa;Reg::Cast<half,float,kNarrowEven>(rr,bR,fm);Reg::Cast<half,float,kNarrowEven>(aa,bA,fm);
    GATE_GATE_UP_ACT_STORE<half,Reg::StoreDist::DIST_PACK_B32>(dst+laneStart,rr,fm);
    GATE_GATE_UP_ACT_STORE<half,Reg::StoreDist::DIST_PACK_B32>(dst+kLanes+laneStart,aa,fm);
}
GATE_GATE_UP_ACT_VF inline void BuildRootLut(__ubuf__ half* dst){
 RootHalf(dst+0*kLanes,static_cast<uint16_t>(0),1.0f);
 RootHalf(dst+0*kLanes,static_cast<uint16_t>(64),1.0f);
 RootHalf(dst+2*kLanes,static_cast<uint16_t>(0),1.702f);
 RootHalf(dst+2*kLanes,static_cast<uint16_t>(64),1.702f);
}
GATE_GATE_UP_ACT_VF_CALLEE inline void RootEval(Reg::RegTensor<half>& sig,Reg::RegTensor<half>& x,Reg::RegTensor<half>& roots,Reg::RegTensor<half>& slopes,Reg::MaskReg& m){
    Reg::RegTensor<half> enc,r,a;Reg::RegTensor<uint16_t> ix;Reg::Adds(enc,x,static_cast<half>(254.5f),m);BitCast(ix,enc);
    Reg::Gather<half,uint16_t>(r,roots,ix);Reg::Gather<half,uint16_t>(a,slopes,ix);Reg::Sub(r,x,r,m);Reg::Mul(sig,r,a,m);
}
GATE_GATE_UP_ACT_VF inline void ComputeRootTile(__ubuf__ half* xptr,__ubuf__ half* yptr,__ubuf__ half* up,__ubuf__ half* out,__ubuf__ half* lut,uint32_t count){
    Reg::MaskReg m=Reg::CreateMask<half,Reg::MaskPattern::ALL>();Reg::RegTensor<half> r1,a1,r2,a2;
    GATE_GATE_UP_ACT_LOAD(r1,lut);GATE_GATE_UP_ACT_LOAD(a1,lut+kLanes);GATE_GATE_UP_ACT_LOAD(r2,lut+2*kLanes);GATE_GATE_UP_ACT_LOAD(a2,lut+3*kLanes);
    const uint16_t n=static_cast<uint16_t>((count+kLanes-1)/kLanes);
    for(uint16_t j=0;j<n;++j){const uint32_t o=static_cast<uint32_t>(j)*kLanes; Reg::RegTensor<half> x,y,u,e1,e2,rx,ry,ax,ay;Reg::RegTensor<uint16_t> i1,i2;
    GATE_GATE_UP_ACT_LOAD(x,xptr+o);GATE_GATE_UP_ACT_LOAD(y,yptr+o);
GATE_GATE_UP_ACT_LOAD(u,up+o);
    Reg::Adds(e1,x,static_cast<half>(254.5f),m);BitCast(i1,e1);
    Reg::Adds(e2,y,static_cast<half>(254.5f),m);BitCast(i2,e2);
    Reg::Gather<half,uint16_t>(rx,r1,i1);
    Reg::Gather<half,uint16_t>(ry,r2,i2);
    Reg::Gather<half,uint16_t>(ax,a1,i1);
    Reg::Gather<half,uint16_t>(ay,a2,i2);
    Reg::Sub(rx,x,rx,m);
    Reg::Sub(ry,y,ry,m);
    Reg::Mul(rx,rx,ax,m);
    Reg::Mul(ry,ry,ay,m);
    Reg::Mul(rx,rx,x,m);
    Reg::MulAddDst(rx,ry,y,m);Reg::Mul(rx,rx,u,m);
    GATE_GATE_UP_ACT_STORE(out+o,rx,m);
    }
}


constexpr uint32_t kAlternateEntries = 4u * kLanes;

template <bool Hybrid, bool Alias = false, bool Alternate = false>
class GateGateUpActKernel {
    static constexpr uint32_t kCoefficientElements = Alternate ? kAlternateEntries : kLutTotal;
public:
    __aicore__ inline void Init(GM_ADDR gate1, GM_ADDR gate2, GM_ADDR up, GM_ADDR res,
                                uint32_t totalLength, uint32_t tileLength)
    {
        totalLength_ = totalLength;
        tileLength_ = tileLength;
        tileCount_ = (totalLength_ + tileLength_ - 1u) / tileLength_;
        constexpr uint32_t kMaxSlots = Alias ? kLargeAliasSlots : (Hybrid ? kHybridMaxSlots : kDirectMaxSlots);
        slotCount_ = tileCount_ < kMaxSlots ? tileCount_ : kMaxSlots;
        localStride_ = (tileLength_ + kLanes - 1u) / kLanes * kLanes;
        lastTileLength_ = totalLength_ - (tileCount_ - 1u) * tileLength_;
        gate1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gate1), totalLength_);
        gate2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gate2), totalLength_);
        upGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(up), totalLength_);
        resGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(res), totalLength_);
    }

    __aicore__ inline void Process()
    {
        if (!Hybrid && slotCount_ == 1u) {
            CopyInTail(0, 0, totalLength_);
            AscendC::WaitFlag<HardEvent::MTE2_V>(0);
            Compute(0, totalLength_, nullptr);
            CopyOutTail(0, 0, totalLength_);
            AscendC::WaitFlag<HardEvent::MTE3_V>(0);
            return;
        }

        for (uint32_t s = 0; s < slotCount_; ++s) {
            const uint32_t off = s * tileLength_;
            if (s + 1 < tileCount_) {
                CopyInFull(s, off);
            } else {
                CopyInTail(s, off, lastTileLength_);
            }
        }

        __ubuf__ half* lutPtr = nullptr;
        if constexpr (Hybrid) {
            auto lutLocal = MakeLocalTensor(AscendC::TPosition::VECCALC, 0, kCoefficientElements);
            lutPtr = reinterpret_cast<__ubuf__ half*>(lutLocal.GetPhyAddr());
            if constexpr (Alternate) {
#if defined(GATE_GATE_UP_ACT_LEGACY_DDK)
            AscendC::VF_CALL<BuildRootLut>(lutPtr);
#else
            BuildRootLut(lutPtr);
#endif
            } else {
#if defined(GATE_GATE_UP_ACT_LEGACY_DDK)
            AscendC::VF_CALL<BuildSigmoidLut>(lutPtr);
#else
            BuildSigmoidLut(lutPtr);
#endif
            }

            AscendC::PipeBarrier<PIPE_V>();
        }

        uint32_t slot = 0;
        uint32_t off = 0;
        for (uint32_t t = 0; t < tileCount_; ++t, off += tileLength_) {
            const bool isLast = (t + 1 == tileCount_);
            const uint32_t cnt = isLast ? lastTileLength_ : tileLength_;
            AscendC::WaitFlag<HardEvent::MTE2_V>(slot);
            if (t >= slotCount_) {
                AscendC::WaitFlag<HardEvent::MTE3_V>(slot);
            }
            Compute(slot, cnt, lutPtr);

            // Issue CopyOut FIRST so V->MTE3 drains without racing V->MTE2 refill on PIPE_V.
            if (!isLast) {
                CopyOutFull(slot, off);
            } else {
                CopyOutTail(slot, off, cnt);
            }

            const uint32_t nextIdx = t + slotCount_;
            if (nextIdx < tileCount_) {
                if constexpr(Alias) AscendC::SetFlag<HardEvent::MTE3_MTE2>(slot);
                AscendC::SetFlag<HardEvent::V_MTE2>(slot);
                AscendC::WaitFlag<HardEvent::V_MTE2>(slot);
                const uint32_t nextOff = nextIdx * tileLength_;
                if (nextIdx + 1 < tileCount_) {
                    CopyInFull(slot, nextOff,true);
                } else {
                    CopyInTail(slot, nextOff, lastTileLength_,true);
                }
            }

            if (++slot == slotCount_) {
                slot = 0;
            }
        }

        for (uint32_t s = 0; s < slotCount_; ++s) {
            AscendC::WaitFlag<HardEvent::MTE3_V>(s);
        }
    }

private:
    __aicore__ inline AscendC::LocalTensor<half> Input(uint32_t slot) const
    {
        if constexpr (Hybrid) {
            return MakeLocalTensor(
                AscendC::TPosition::VECIN, kCoefficientElements + (Alias ? 3u : 4u) * slot * localStride_, 3 * localStride_);
        } else {
            return MakeLocalTensor(
                AscendC::TPosition::VECIN, 4 * slot * localStride_, 3 * localStride_);
        }
    }

    __aicore__ inline AscendC::LocalTensor<half> Output(uint32_t slot) const
    {
        if constexpr (Hybrid) {
            const uint32_t elemOff = kCoefficientElements + (Alias ? (3 * slot + 2) : (4 * slot + 3)) * localStride_;
            return MakeLocalTensor(AscendC::TPosition::VECOUT, elemOff, localStride_);
        } else {
            return MakeLocalTensor(
                AscendC::TPosition::VECOUT, (4 * slot + 3) * localStride_, localStride_);
        }
    }

    __aicore__ inline void CopyInFull(uint32_t slot, uint32_t offset, bool refill=false)
    {
        auto values = Input(slot);
        AscendC::DataCopy(values, gate1Gm_[offset], tileLength_);
        AscendC::DataCopy(values[localStride_], gate2Gm_[offset], tileLength_);
        if constexpr(Alias){if(refill)AscendC::WaitFlag<HardEvent::MTE3_MTE2>(slot);}
        AscendC::DataCopy(values[2 * localStride_], upGm_[offset], tileLength_);
        AscendC::SetFlag<HardEvent::MTE2_V>(slot);
    }

    __aicore__ inline void CopyInTail(uint32_t slot, uint32_t offset, uint32_t count, bool refill=false)
    {
        auto values = Input(slot);
        CopyGmInMaybePad(values, gate1Gm_[offset], count);
        CopyGmInMaybePad(values[localStride_], gate2Gm_[offset], count);
        if constexpr(Alias){if(refill)AscendC::WaitFlag<HardEvent::MTE3_MTE2>(slot);}
        CopyGmInMaybePad(values[2 * localStride_], upGm_[offset], count);
        AscendC::SetFlag<HardEvent::MTE2_V>(slot);
    }

    __aicore__ inline void Compute(uint32_t slot, uint32_t count, __ubuf__ half* lutPtr)
    {
        auto values = Input(slot);
        auto res = Output(slot);
        auto gate1 = reinterpret_cast<__ubuf__ half*>(values.GetPhyAddr());
        auto out = reinterpret_cast<__ubuf__ half*>(res.GetPhyAddr());
        if constexpr (Hybrid) {
            if constexpr (Alternate) {
#if defined(GATE_GATE_UP_ACT_LEGACY_DDK)
            AscendC::VF_CALL<ComputeRootTile>(
                gate1, gate1 + localStride_, gate1 + 2 * localStride_, out, lutPtr, count);
#else
            ComputeRootTile(
                gate1, gate1 + localStride_, gate1 + 2 * localStride_, out, lutPtr, count);
#endif
            } else {
#if defined(GATE_GATE_UP_ACT_LEGACY_DDK)
            AscendC::VF_CALL<ComputeHybridTile>(
                gate1, gate1 + localStride_, gate1 + 2 * localStride_, out, lutPtr, count);
#else
            ComputeHybridTile(
                gate1, gate1 + localStride_, gate1 + 2 * localStride_, out, lutPtr, count);
#endif
            }

        } else {
#if defined(GATE_GATE_UP_ACT_LEGACY_DDK)
            AscendC::VF_CALL<ComputeTileFp16>(
                gate1, gate1 + localStride_, gate1 + 2 * localStride_, out, count);
#else
            ComputeTileFp16(
                gate1, gate1 + localStride_, gate1 + 2 * localStride_, out, count);
#endif
        }
    }

    __aicore__ inline void CopyOutFull(uint32_t slot, uint32_t offset)
    {
        AscendC::SetFlag<HardEvent::V_MTE3>(slot);
        AscendC::WaitFlag<HardEvent::V_MTE3>(slot);
        AscendC::DataCopy(resGm_[offset], Output(slot), tileLength_);
        AscendC::SetFlag<HardEvent::MTE3_V>(slot);
    }

    __aicore__ inline void CopyOutTail(uint32_t slot, uint32_t offset, uint32_t count)
    {
        AscendC::SetFlag<HardEvent::V_MTE3>(slot);
        AscendC::WaitFlag<HardEvent::V_MTE3>(slot);
        CopyUbOutMaybePad(resGm_[offset], Output(slot), count);
        AscendC::SetFlag<HardEvent::MTE3_V>(slot);
    }

    AscendC::GlobalTensor<half> gate1Gm_;
    AscendC::GlobalTensor<half> gate2Gm_;
    AscendC::GlobalTensor<half> upGm_;
    AscendC::GlobalTensor<half> resGm_;
    uint32_t totalLength_;
    uint32_t tileLength_;
    uint32_t tileCount_;
    uint32_t slotCount_;
    uint32_t localStride_;
    uint32_t lastTileLength_;
};

}  // namespace

#undef GATE_GATE_UP_ACT_LEGACY_DDK
#undef GATE_GATE_UP_ACT_VF_CALLEE
#undef GATE_GATE_UP_ACT_VF
#undef GATE_GATE_UP_ACT_LOAD
#undef GATE_GATE_UP_ACT_STORE
#undef GATE_GATE_UP_ACT_GATHER

extern "C" __global__ __aicore__ void gate_gate_up_act(GM_ADDR gate1, GM_ADDR gate2, GM_ADDR up,
                                                     GM_ADDR res, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    const uint32_t totalLength = tilingData.size;
    if (totalLength == 0u) {
        return;
    }
    // Each key is selected on the host from the amount of work and the available
    // UB capacity. The compiler can remove the other VF and DMA paths per binary.
    if (GGUA_STATIC_KEY ? TILING_KEY_IS(0) : (totalLength <= kLookupThreshold)) {
        uint32_t tileLength = kDirectMaxTileLength;
        if (totalLength <= 1024u) tileLength = totalLength;
        else if (totalLength <= 2048u) tileLength = 1024u;
        GateGateUpActKernel<false> small;
        small.Init(gate1, gate2, up, res, totalLength, tileLength);
        small.Process();
    } else if (GGUA_STATIC_KEY ? TILING_KEY_IS(1) : (totalLength <= 4u * kLargeAliasSlots * kLargeAliasTile)) {
        GateGateUpActKernel<true> medium;
        medium.Init(gate1, gate2, up, res, totalLength, kHybridTileLength);
        medium.Process();
    } else if (GGUA_STATIC_KEY ? TILING_KEY_IS(2) : (totalLength < 32u * 3u * 6144u)) {
        GateGateUpActKernel<true, true> wide;
        wide.Init(gate1, gate2, up, res, totalLength, kLargeAliasTile);
        wide.Process();
    } else if (GGUA_STATIC_KEY ? TILING_KEY_IS(3) : (true)) {
        constexpr uint32_t tileLength = 6144u;
        GateGateUpActKernel<true, true, true> wide;
        wide.Init(gate1, gate2, up, res, totalLength, tileLength);
        wide.Process();
    }
}
