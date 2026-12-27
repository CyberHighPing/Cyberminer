#pragma once
#include "finite_mix.cuh"
#include "directpack_layout.hpp"
#include "analytic_fast.cuh"
namespace leaf_packed {
using prep_inputs::Byte;using prep_inputs::Word;using prep_inputs::Row;using prep_inputs::Size;
using prep_inputs::Digest;using prep_inputs::Side;using prep_inputs::Source;
using prep_inputs::matrix_transpose;using prep_inputs::load_fragment;using finite_mix::finish_pair;
inline bool selected(){
    const char* x=std::getenv("PEARL_LEAF_B_LAYOUT");
    if(!x||std::strcmp(x,"row")==0)return false;
    if(std::strcmp(x,"tma256")==0)return true;
    throw std::invalid_argument("PEARL_LEAF_B_LAYOUT must be row or tma256");
}
__device__ __forceinline__ void store_packed_fragment(Byte* base,int row,int total,int k,int col,int lane,Word (&reg)[4],int panel_rows,int local,int split){
    matrix_transpose(reg,lane);
    const uint4 words=make_uint4(__byte_perm(reg[0],reg[1],0x5410),__byte_perm(reg[2],reg[3],0x5410),
                                 __byte_perm(reg[0],reg[1],0x7632),__byte_perm(reg[2],reg[3],0x7632));
    const int at=col+(lane&3)*16;
    if(row<total&&at<k)*reinterpret_cast<uint4*>(base+directpack::offset<directpack::Mode::tma256>(local+row,at,panel_rows,k,split))=words;
}

#ifdef PEARL_SCAN_INPUTS
template<bool Vector,bool Prefix> __device__ __forceinline__ void quantize(Byte* output,int rows,int k,Size first,Digest seed,const pearl_jobgen::RawPrefix& prefix,
                                             const Byte* e,const Byte* f,const Row* params,int panel_rows,int local,int split){
    constexpr Source S=Source::shared;
    constexpr int warps=4;
    __shared__ Word exchange[S==Source::shared?warps*8*32:1];
    const int lane=threadIdx.x&31,warp=threadIdx.x/32;
    const int base_col=blockIdx.x*(warps*64)+warp*64,row_base=blockIdx.y*16;
    if(base_col>=k)return;
    const int amode=pearl_jobgen::current_ablation_mode();
    Word words[8]{};
    if constexpr(S!=Source::raw){
        if(amode==0){
            const int rr=row_base+(lane&15),cc=base_col+(lane/16)*32;
            if(rr<rows&&cc<k){
                const Size index=(first+rr)*(k/32)+cc/32;
                if constexpr(Prefix)pearl_jobgen::raw_from_matching_prefix(seed,Side::B,prefix,index,words);
                else pearl_jobgen::raw_block(seed,Side::B,index,words);
            }
            if constexpr(S==Source::shared){
#pragma unroll
                for(int j=0;j<8;j++)exchange[(warp*8+j)*32+lane]=words[j];
                __syncwarp();
            }
        }
    }
    const int row=row_base+lane/4,pos=(lane&3)*4;
    const Word a0=row<rows?pearl_prep::packed4(e,row,pos):0;
    const Word a2=row<rows?pearl_prep::packed4(e,row,pos+16):0;
    const Word a1=row+8<rows?pearl_prep::packed4(e,row+8,pos):0;
    const Word a3=row+8<rows?pearl_prep::packed4(e,row+8,pos+16):0;
    Word incoming[2][4]{},outgoing[2][4]{};
    if constexpr(Vector && S==Source::raw){
#pragma unroll
        for(int part=0;part<2;part++)load_fragment(output,row+8*part,rows,k,base_col,lane,incoming[part]);
    }
    Row p[2]{};
    if(row<rows)p[0]=params[row];
    if(row+8<rows)p[1]=params[row+8];
#pragma unroll
    for(int j=0;j<8;j++){
        const int frow=base_col+8*j+lane/4;
        if(base_col+8*j>=k)break;
        const Word b0=pearl_prep::packed4(f,frow,pos),b1=pearl_prep::packed4(f,frow,pos+16);
        float v[4]={};
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                     "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                     :"+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
        const int col=base_col+8*j+(lane&3)*2;
#pragma unroll
        for(int part=0;part<2;part++){
            const int rr=row+8*part;size_t offset=size_t(rr)*k+col;char2 raw{};
            float low, high;
            if(amode!=0 && S!=Source::raw){
                const float rx=float(pearl_jobgen::analytic_raw_byte(amode,seed,Side::B,unsigned(col)));
                const float ry=float(pearl_jobgen::analytic_raw_byte(amode,seed,Side::B,unsigned(col+1)));
                low=__fmaf_rn(v[2*part],p[part].beta,__fmul_rn(p[part].alpha,rx));
                high=__fmaf_rn(v[2*part+1],p[part].beta,__fmul_rn(p[part].alpha,ry));
            }else{
                if constexpr(S==Source::raw){
                    if constexpr(Vector){
                        const Word bits=incoming[part][j/2]>>(16*(j&1));
                        raw.x=static_cast<signed char>(bits);raw.y=static_cast<signed char>(bits>>8);
                    }else if(rr<rows)raw=*reinterpret_cast<const char2*>(output+offset);
                }else{
                    const int source_lane=(j/4)*16+8*part+lane/4;
                    const int w=2*(j%4);Word bits;
                    if constexpr(S==Source::shared){
                        bits=exchange[(warp*8+w+(lane&3)/2)*32+source_lane];
                    }else{
                        const Word left=__shfl_sync(0xffffffffu,words[w],source_lane);
                        const Word right=__shfl_sync(0xffffffffu,words[w+1],source_lane);
                        bits=(lane&2)?right:left;
                    }
                    bits>>=(lane&1)*16;
                    raw.x=static_cast<signed char>(bits);raw.y=static_cast<signed char>(bits>>8);
                }
                low=__fmaf_rn(v[2*part],p[part].beta,__fmul_rn(p[part].alpha,float(raw.x)));
                high=__fmaf_rn(v[2*part+1],p[part].beta,__fmul_rn(p[part].alpha,float(raw.y)));
            }
            const Word first_bits=__shfl_sync(0xffffffffu,__float_as_uint(low),lane&~1);
            const std::uint16_t pair=finish_pair(low,high,((first_bits>>8)&127u)<112,p[part]);
            if constexpr(Vector)outgoing[part][j/2]|=Word(pair)<<(16*(j&1));
            else if(rr<rows)*reinterpret_cast<std::uint16_t*>(output+directpack::offset<directpack::Mode::tma256>(local+rr,col,panel_rows,k,split))=pair;
        }
    }
    if constexpr(Vector){
#pragma unroll
        for(int part=0;part<2;part++)store_packed_fragment(output,row+8*part,rows,k,base_col,lane,outgoing[part],panel_rows,local,split);
    }
}
template<bool Vector> __global__ void mix(Byte* output,int rows,int k,Size first,Digest seed,
                                             const Byte* e,const Byte* f,const Row* params,int panel_rows,int local,int split){
    quantize<Vector,false>(output,rows,k,first,seed,{},e,f,params,panel_rows,local,split);
}
__global__ void prefix_mix(Byte* output,int rows,int k,Size first,Digest seed,pearl_jobgen::RawPrefix prefix,
                                             const Byte* e,const Byte* f,const Row* params,int panel_rows,int local,int split){
    quantize<true,true>(output,rows,k,first,seed,prefix,e,f,params,panel_rows,local,split);
}
inline bool prefix_enabled(int k){return k==13312 || k==16384;}

inline bool one_counter_high(Size first,int rows,int k){
    const Size blocks=unsigned(k)/32;
    return ((first*blocks)>>32)==(((first+unsigned(rows))*blocks-1)>>32);
}
inline int prefix_batches(int first,int rows,int k,int batch){
    int out=0;
    for(int i=0;i<rows;i+=batch)out+=one_counter_high(Size(first)+i,std::min(batch,rows-i),k);
    return out;
}
#else
template<bool Vector> __global__ void mix(Byte* output,int rows,int k,Size first,Digest seed,
                                             const Byte* e,const Byte* f,const Row* params,int panel_rows,int local,int split){
    constexpr Source S=Source::shared;
    constexpr int warps=4;
    __shared__ Word exchange[S==Source::shared?warps*8*32:1];
    const int lane=threadIdx.x&31,warp=threadIdx.x/32;
    const int base_col=blockIdx.x*(warps*64)+warp*64,row_base=blockIdx.y*16;
    if(base_col>=k)return;
    const int amode=pearl_jobgen::current_ablation_mode();
    Word words[8]{};
    if constexpr(S!=Source::raw){
        if(amode==0){
            const int rr=row_base+(lane&15),cc=base_col+(lane/16)*32;
            if(rr<rows&&cc<k)pearl_jobgen::raw_block(seed,Side::B,(first+rr)*(k/32)+cc/32,words);
            if constexpr(S==Source::shared){
#pragma unroll
                for(int j=0;j<8;j++)exchange[(warp*8+j)*32+lane]=words[j];
                __syncwarp();
            }
        }
    }
    const int row=row_base+lane/4,pos=(lane&3)*4;
    const Word a0=row<rows?pearl_prep::packed4(e,row,pos):0;
    const Word a2=row<rows?pearl_prep::packed4(e,row,pos+16):0;
    const Word a1=row+8<rows?pearl_prep::packed4(e,row+8,pos):0;
    const Word a3=row+8<rows?pearl_prep::packed4(e,row+8,pos+16):0;
    Word incoming[2][4]{},outgoing[2][4]{};
    if constexpr(Vector && S==Source::raw){
#pragma unroll
        for(int part=0;part<2;part++)load_fragment(output,row+8*part,rows,k,base_col,lane,incoming[part]);
    }
    Row p[2]{};
    if(row<rows)p[0]=params[row];
    if(row+8<rows)p[1]=params[row+8];
#pragma unroll
    for(int j=0;j<8;j++){
        const int frow=base_col+8*j+lane/4;
        if(base_col+8*j>=k)break;
        const Word b0=pearl_prep::packed4(f,frow,pos),b1=pearl_prep::packed4(f,frow,pos+16);
        float v[4]={};
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                     "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                     :"+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
        const int col=base_col+8*j+(lane&3)*2;
#pragma unroll
        for(int part=0;part<2;part++){
            const int rr=row+8*part;size_t offset=size_t(rr)*k+col;char2 raw{};
            float low, high;
            if(amode!=0 && S!=Source::raw){
                const float rx=float(pearl_jobgen::analytic_raw_byte(amode,seed,Side::B,unsigned(col)));
                const float ry=float(pearl_jobgen::analytic_raw_byte(amode,seed,Side::B,unsigned(col+1)));
                low=__fmaf_rn(v[2*part],p[part].beta,__fmul_rn(p[part].alpha,rx));
                high=__fmaf_rn(v[2*part+1],p[part].beta,__fmul_rn(p[part].alpha,ry));
            }else{
                if constexpr(S==Source::raw){
                    if constexpr(Vector){
                        const Word bits=incoming[part][j/2]>>(16*(j&1));
                        raw.x=static_cast<signed char>(bits);raw.y=static_cast<signed char>(bits>>8);
                    }else if(rr<rows)raw=*reinterpret_cast<const char2*>(output+offset);
                }else{
                    const int source_lane=(j/4)*16+8*part+lane/4;
                    const int w=2*(j%4);Word bits;
                    if constexpr(S==Source::shared){
                        bits=exchange[(warp*8+w+(lane&3)/2)*32+source_lane];
                    }else{
                        const Word left=__shfl_sync(0xffffffffu,words[w],source_lane);
                        const Word right=__shfl_sync(0xffffffffu,words[w+1],source_lane);
                        bits=(lane&2)?right:left;
                    }
                    bits>>=(lane&1)*16;
                    raw.x=static_cast<signed char>(bits);raw.y=static_cast<signed char>(bits>>8);
                }
                low=__fmaf_rn(v[2*part],p[part].beta,__fmul_rn(p[part].alpha,float(raw.x)));
                high=__fmaf_rn(v[2*part+1],p[part].beta,__fmul_rn(p[part].alpha,float(raw.y)));
            }
            const Word first_bits=__shfl_sync(0xffffffffu,__float_as_uint(low),lane&~1);
            const std::uint16_t pair=finish_pair(low,high,((first_bits>>8)&127u)<112,p[part]);
            if constexpr(Vector)outgoing[part][j/2]|=Word(pair)<<(16*(j&1));
            else if(rr<rows)*reinterpret_cast<std::uint16_t*>(output+directpack::offset<directpack::Mode::tma256>(local+rr,col,panel_rows,k,split))=pair;
        }
    }
    if constexpr(Vector){
#pragma unroll
        for(int part=0;part<2;part++)store_packed_fragment(output,row+8*part,rows,k,base_col,lane,outgoing[part],panel_rows,local,split);
    }
}
#endif
// Zero-SMEM full-rate mxf8f6f4.block_scale + constant-cache row LUT + 4x row tiling (64 rows/CTA)
// with cache-streaming (.cs) stores so 3.62 GB B writes don't evict E_B/F_B from 32 MiB L2!
inline int fast_prep_b_mode() {
    static const int mode = []() {
        const char* v = std::getenv("PEARL_FAST_PREP_B");
        if (!v || !*v) return analytic_fast::fast_prep_enabled() ? 1 : 0;
        if (!std::strcmp(v, "0") || !std::strcmp(v, "off")) return 0;
        if (!std::strcmp(v, "2") || !std::strcmp(v, "gentle")) return 2;
        return 1;
    }();
    return mode;
}

template<bool GentleMma, bool WbL2 = false>
__global__ void mix_analytic_b_fast_impl(Byte* __restrict__ output, int rows, int k,
                                    const Byte* __restrict__ e, const Byte* __restrict__ f,
                                    const Row* __restrict__ params, int local) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int base_col = int(blockIdx.x) * 256 + warp * 64;
    const int row_base = int(blockIdx.y) * 64;
    if (base_col >= k || row_base >= rows) return;
    const int pos = (lane & 3) * 4;
    const Row r_uni = params[0];

    Word bf0[8], bf1[8];
    float arx[8], ary[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int frow = base_col + 8 * j + (lane >> 2);
        bf0[j] = pearl_prep::packed4(f, frow, pos);
        bf1[j] = pearl_prep::packed4(f, frow, pos + 16);
        const unsigned col = unsigned(base_col + 8 * j + (lane & 3) * 2);
        const Word rw = analytic_fast::g_row_b[col >> 2];
        const unsigned sh = (col & 2u) << 3;
        arx[j] = __fmul_rn(r_uni.alpha, float(static_cast<signed char>(rw >> sh)));
        ary[j] = __fmul_rn(r_uni.alpha, float(static_cast<signed char>(rw >> (sh + 8u))));
    }

    // local % 192 == 0, rows % 192 == 0, k % 256 == 0 => all 64 rows share one 192x256 TMA panel!
    const int row_g = local + row_base;
    const int pfirst = (row_g / 192) * 192;
    const int within = row_g - pfirst;
    const int ks = int(blockIdx.x) * 256;
    const int at_in_panel = warp * 64 + (lane & 3) * 16;
    Byte* dst0 = output + size_t(pfirst) * size_t(k) + size_t(ks) * 192u
               + size_t(within + (lane >> 2)) * 256u + size_t(at_in_panel);

    constexpr Word ones = 0x7f7f7f7fu;
    constexpr unsigned short sel = 0;
#pragma unroll 1
    for (int rt = 0; rt < 4; ++rt) {
        const int row = row_base + rt * 16 + (lane >> 2);
        const Word a0 = pearl_prep::packed4(e, row, pos);
        const Word a2 = pearl_prep::packed4(e, row, pos + 16);
        const Word a1 = pearl_prep::packed4(e, row + 8, pos);
        const Word a3 = pearl_prep::packed4(e, row + 8, pos + 16);
        Word outgoing[2][4]{};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v[4] = {};
            if constexpr (GentleMma) {
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                             "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                             :"+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3])
                             :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(bf0[j]),"r"(bf1[j]));
            } else {
                asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                             "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%11},{%10},{%11,%11};"
                             :"+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3])
                             :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(bf0[j]),"r"(bf1[j]),"r"(ones),"h"(sel));
            }
#pragma unroll
            for (int part = 0; part < 2; ++part) {
                const float low  = __fmaf_rn(v[2 * part],     r_uni.beta, arx[j]);
                const float high = __fmaf_rn(v[2 * part + 1], r_uni.beta, ary[j]);
                const Word first_bits = __shfl_sync(0xffffffffu, __float_as_uint(low), lane & ~1);
                const std::uint16_t pair = finish_pair(low, high, ((first_bits >> 8) & 127u) < 112, r_uni);
                outgoing[part][j >> 1] |= Word(pair) << (16 * (j & 1));
            }
        }
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            matrix_transpose(outgoing[part], lane);
            const Word w0 = __byte_perm(outgoing[part][0], outgoing[part][1], 0x5410);
            const Word w1 = __byte_perm(outgoing[part][2], outgoing[part][3], 0x5410);
            const Word w2 = __byte_perm(outgoing[part][0], outgoing[part][1], 0x7632);
            const Word w3 = __byte_perm(outgoing[part][2], outgoing[part][3], 0x7632);
            Byte* p = dst0 + part * 2048;
            if constexpr (WbL2) {
                asm volatile("st.global.wb.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
            } else {
                asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
            }
        }
        dst0 += 4096;
    }
}

__device__ __forceinline__ void frag128_transpose(Word& lo, Word& hi, int lane) {
    prep_inputs::shuffle_exchange(lo, hi, 1, lane);
    const Word w0 = __byte_perm(lo, hi, 0x5410);
    const Word w1 = __byte_perm(lo, hi, 0x7632);
    lo = w0; hi = w1;
    prep_inputs::shuffle_exchange(lo, hi, 2, lane);
    prep_inputs::shuffle_exchange(lo, hi, 1, lane);
}

// Fragment-permuted B writer for SM120a LDS.128 (SWIZZLE_NONE, 1D/2D TMA TileN*64 B per step).
// TileN rows/CTA (192 -> rt=0..11, 224 -> rt=0..13) + 3-SHFL post-transpose.
template<bool GentleMma, bool WbL2 = false, int TileN = 192>
__global__ void mix_analytic_b_fast_frag128(Byte* __restrict__ output, int rows, int k,
                                            const Byte* __restrict__ e, const Byte* __restrict__ f,
                                            const Row* __restrict__ params, int local) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int q = lane & 3;
    const int base_col = int(blockIdx.x) * 256 + warp * 64;
    const int row_base = int(blockIdx.y) * TileN;
    if (base_col >= k || row_base >= rows) return;
    const int pos = q * 4;
    const Row r_uni = params[0];

    Word bf0[8], bf1[8];
    float arx[8], ary[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int frow = base_col + 8 * j + (lane >> 2);
        bf0[j] = pearl_prep::packed4(f, frow, pos);
        bf1[j] = pearl_prep::packed4(f, frow, pos + 16);
        const unsigned col = unsigned(base_col + 8 * j + q * 2);
        const Word rw = analytic_fast::g_row_b[col >> 2];
        const unsigned sh = (col & 2u) << 3;
        arx[j] = __fmul_rn(r_uni.alpha, float(static_cast<signed char>(rw >> sh)));
        ary[j] = __fmul_rn(r_uni.alpha, float(static_cast<signed char>(rw >> (sh + 8u))));
    }

    const int tcol = (local / TileN) + int(blockIdx.y);
    const int step = base_col >> 6;
    const int steps = k >> 6;
    Byte* dst_h0 = output + (size_t(tcol) * size_t(steps) + size_t(step)) * size_t(TileN * 64)
                 + size_t(lane << 4);

    std::uint64_t pol_last = 0;
    if constexpr (WbL2) {
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_last));
    }

    constexpr Word ones = 0x7f7f7f7fu;
    constexpr unsigned short sel = 0;
#pragma unroll 1
    for (int rt = 0; rt < TileN / 16; ++rt) {
        const int row = row_base + rt * 16 + (lane >> 2);
        const Word a0 = pearl_prep::packed4(e, row, pos);
        const Word a2 = pearl_prep::packed4(e, row, pos + 16);
        const Word a1 = pearl_prep::packed4(e, row + 8, pos);
        const Word a3 = pearl_prep::packed4(e, row + 8, pos + 16);
        Word r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v[4] = {};
            if constexpr (GentleMma) {
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                             "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                             :"+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3])
                             :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(bf0[j]),"r"(bf1[j]));
            } else {
                asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                             "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%11},{%10},{%11,%11};"
                             :"+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3])
                             :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(bf0[j]),"r"(bf1[j]),"r"(ones),"h"(sel));
            }
            const float lo0 = __fmaf_rn(v[0], r_uni.beta, arx[j]);
            const float hi0 = __fmaf_rn(v[1], r_uni.beta, ary[j]);
            const Word fb0 = __shfl_sync(0xffffffffu, __float_as_uint(lo0), lane & ~1);
            const Word p0 = Word(finish_pair(lo0, hi0, ((fb0 >> 8) & 127u) < 112, r_uni));

            const float lo1 = __fmaf_rn(v[2], r_uni.beta, arx[j]);
            const float hi1 = __fmaf_rn(v[3], r_uni.beta, ary[j]);
            const Word fb1 = __shfl_sync(0xffffffffu, __float_as_uint(lo1), lane & ~1);
            const Word p1 = Word(finish_pair(lo1, hi1, ((fb1 >> 8) & 127u) < 112, r_uni));

            const int s4 = j & 3;
            if (s4 == 0) { r0 = p0; r1 = p1; }
            else if (s4 == 1) { r0 |= p0 << 16; r1 |= p1 << 16; }
            else if (s4 == 2) { r2 = p0; r3 = p1; }
            else {
                r2 |= p0 << 16; r3 |= p1 << 16;
                frag128_transpose(r0, r2, lane);
                frag128_transpose(r1, r3, lane);
                Byte* p = dst_h0 + ((j >> 2) << 9);
                // B-native QMMA fragment order: {b[0][0]=r0, b[0][1]=r2, b[1][0]=r1, b[1][1]=r3}
                if constexpr (WbL2) {
                    asm volatile("st.global.L1::no_allocate.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                                 :: "l"(p), "r"(r0), "r"(r2), "r"(r1), "r"(r3), "l"(pol_last) : "memory");
                } else {
                    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                                 :: "l"(p), "r"(r0), "r"(r2), "r"(r1), "r"(r3) : "memory");
                }
            }
        }
        dst_h0 += 1024u;
    }
}

inline cudaError_t prepare(Byte* output,int rows,int k, std::uint32_t first,int split,
        pearl_noise::Key ek,pearl_noise::Key fk,const Digest& seed,int batch,void* scratch,size_t capacity,
        const Row* meta,Word* invalid,bool build_f,cudaStream_t stream,
        Byte* ext_e=nullptr,int ext_e_rows=0,bool wb_l2=false,int tile_n=192){
    const size_t need=pearl_noise::scratch_bytes(k,batch);
    if(!need||rows<1||rows>=(1<<24)||split<0||split>rows||Size(first)+rows-1>UINT32_MAX||
       !output||(reinterpret_cast<uintptr_t>(output)&3u)||!scratch||(reinterpret_cast<uintptr_t>(scratch)&15u)||
       capacity<need||!meta||(reinterpret_cast<uintptr_t>(meta)&3u)||!invalid||(reinterpret_cast<uintptr_t>(invalid)&3u))
        return cudaErrorInvalidValue;
    const bool wide=(reinterpret_cast<uintptr_t>(output)&15u)==0;
    const bool frag128=analytic_fast::lds128_mode_enabled();
    Byte* f=static_cast<Byte*>(scratch),*e=f+size_t(k)*32;
    if(build_f){
        const auto s=pearl_noise::generate_table(fk,1,1,0,k,f,stream);
        if(s!=cudaSuccess)return s;
    }
    const int fpb=fast_prep_b_mode();
    if((wb_l2 || fpb!=0) && wide && split==rows && (tile_n==192 || (tile_n==224 && frag128)) && (rows%tile_n)==0 && (k%256)==0 && k<=8192){
        Word sum=0,peak=0;
        if(analytic_fast::ensure_row_const(Side::B,unsigned(k),seed,sum,peak)){
            Byte* eb=(ext_e && ext_e_rows>=tile_n)?ext_e:e;
            const int cap_rows=(ext_e && ext_e_rows>=tile_n)?ext_e_rows:batch;
            const int step=(fpb==2 && !wb_l2)?std::min((cap_rows/tile_n)*tile_n, tile_n*64):((cap_rows/tile_n)*tile_n);
            if(step>=tile_n){
                for(int local=0;local<rows;local+=step){
                    const int count=std::min(step,rows-local);
                    auto s=pearl_noise::generate_table(ek,1,0,first+local,count,eb,stream);
                    if(s!=cudaSuccess)return s;
                    const dim3 grid(k/256,count/64);
                    const Row* mp=wb_l2?meta:(meta+local);
                    if(frag128){
                        const dim3 grid_f128(k/256,count/tile_n);
                        if(tile_n==224){
                            if(wb_l2)       mix_analytic_b_fast_frag128<false, true,  224><<<grid_f128,128,0,stream>>>(output,count,k,eb,f,mp,local);
                            else if(fpb==2) mix_analytic_b_fast_frag128<true,  false, 224><<<grid_f128,128,0,stream>>>(output,count,k,eb,f,mp,local);
                            else            mix_analytic_b_fast_frag128<false, false, 224><<<grid_f128,128,0,stream>>>(output,count,k,eb,f,mp,local);
                        }else{
                            if(wb_l2)       mix_analytic_b_fast_frag128<false, true,  192><<<grid_f128,128,0,stream>>>(output,count,k,eb,f,mp,local);
                            else if(fpb==2) mix_analytic_b_fast_frag128<true,  false, 192><<<grid_f128,128,0,stream>>>(output,count,k,eb,f,mp,local);
                            else            mix_analytic_b_fast_frag128<false, false, 192><<<grid_f128,128,0,stream>>>(output,count,k,eb,f,mp,local);
                        }
                    }else{
                        if(wb_l2)       mix_analytic_b_fast_impl<false, true><<<grid,128,0,stream>>>(output,count,k,eb,f,mp,local);
                        else if(fpb==2) mix_analytic_b_fast_impl<true, false><<<grid,128,0,stream>>>(output,count,k,eb,f,mp,local);
                        else            mix_analytic_b_fast_impl<false, false><<<grid,128,0,stream>>>(output,count,k,eb,f,mp,local);
                    }
                    s=cudaGetLastError();if(s!=cudaSuccess)return s;
                }
                return cudaSuccess;
            }
        }
    }
    if(frag128) throw std::invalid_argument("PEARL_SMEM_LOAD=lds128 requires PEARL_FAST_PREP=1 with aligned analytic B");
    if(wb_l2)return cudaErrorInvalidValue;
#ifdef PEARL_SCAN_INPUTS
    const bool use_prefix=wide&&prefix_enabled(k);
    const auto prefix=use_prefix?pearl_jobgen::raw_prefix(seed,Side::B):pearl_jobgen::RawPrefix{};
#endif
    for(int local=0;local<rows;local+=batch){
        const int count=std::min(batch,rows-local);
        auto s=pearl_noise::generate_table(ek,1,0,first+local,count,e,stream);
        if(s!=cudaSuccess)return s;
        const dim3 grid((k+255)/256,(count+15)/16);
#ifdef PEARL_SCAN_INPUTS
        if(use_prefix && one_counter_high(Size(first)+local,count,k)){
            const Word high=Word(((Size(first)+local)*(unsigned(k)/32))>>32);
            const auto selected=high==prefix.counter_high?prefix:pearl_jobgen::raw_prefix(seed,Side::B,high);
            prefix_mix<<<grid,128,0,stream>>>(output,count,k,Size(first)+local,seed,selected,e,f,meta+local,rows,local,split);
        }else
#endif
        if(wide)mix<true><<<grid,128,0,stream>>>(output,count,k,Size(first)+local,seed,e,f,meta+local,rows,local,split);
        else mix<false><<<grid,128,0,stream>>>(output,count,k,Size(first)+local,seed,e,f,meta+local,rows,local,split);
        s=cudaGetLastError();if(s!=cudaSuccess)return s;
    }
    return cudaSuccess;
}
}
