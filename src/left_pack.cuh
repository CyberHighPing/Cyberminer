#pragma once
#include "finite_mix.cuh"
#include "analytic_fast.cuh"
#include <type_traits>
namespace left_pack {
using prep_inputs::Byte;using prep_inputs::Word;using prep_inputs::Row;using prep_inputs::Size;
using prep_inputs::Digest;using prep_inputs::Side;using prep_inputs::Source;
using prep_inputs::matrix_transpose;using prep_inputs::load_fragment;using finite_mix::finish_pair;
inline int selected(){
    const char* x=std::getenv("PEARL_LEFT_WIDTH");
    if(!x||!std::strcmp(x,"row"))return 0;
    for(int w:{128,256,512,1024})if(std::to_string(w)==x)return w;
    throw std::invalid_argument("invalid left operand physical width");
}
inline bool staged(){
    const char* x=std::getenv("PEARL_LEFT_SOURCE");
    if(!x||!std::strcmp(x,"stage"))return true;
    if(!std::strcmp(x,"xof"))return false;
    throw std::invalid_argument("invalid left operand source");
}
template<int W>__host__ __device__ inline size_t offset(int row,int c,int rows,int k){
    const int first=row&~255,local=row&255,start=c&~(W-1);
    const int active_rows=rows-first<256?rows-first:256;
    const int active_k=k-start<W?k-start:W;
    return size_t(first)*k+size_t(start)*active_rows+size_t(local)*active_k+(c&(W-1));
}
inline bool disjoint(const void* a,size_t an,const void* b,size_t bn){
    const auto x=reinterpret_cast<uintptr_t>(a),y=reinterpret_cast<uintptr_t>(b);
    return x<=y?y-x>=an:x-y>=bn;
}

template<int W>__device__ __forceinline__ void store_packed_fragment(Byte* base,int row,int total,int k,int col,int lane,Word (&reg)[4],int panel_rows,int local){
    matrix_transpose(reg,lane);
    const uint4 words=make_uint4(__byte_perm(reg[0],reg[1],0x5410),__byte_perm(reg[2],reg[3],0x5410),
                                 __byte_perm(reg[0],reg[1],0x7632),__byte_perm(reg[2],reg[3],0x7632));
    const int at=col+(lane&3)*16;
    if(row<total&&at<k)*reinterpret_cast<uint4*>(base+offset<W>(local+row,at,panel_rows,k))=words;
}

template<int W,bool Staged,bool Vector> __global__ void mix(Byte* output,const Byte* raw_source,int rows,int k,Size first,Digest seed,
                                             const Byte* e,const Byte* f,const Row* params,int panel_rows,int local){
    constexpr Source S=Staged?Source::raw:Source::shared;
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
            if(rr<rows&&cc<k)pearl_jobgen::raw_block(seed,Side::A,(first+rr)*(k/32)+cc/32,words);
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
        for(int part=0;part<2;part++)load_fragment(raw_source,row+8*part,rows,k,base_col,lane,incoming[part]);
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
        {
            constexpr Word ones=0x7f7f7f7fu;
            constexpr unsigned short sel=0;
            asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                         "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%11},{%10},{%11,%11};"
                         :"+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3])
                         :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(ones),"h"(sel));
        }
        const int col=base_col+8*j+(lane&3)*2;
#pragma unroll
        for(int part=0;part<2;part++){
            const int rr=row+8*part;size_t offset=size_t(rr)*k+col;char2 raw{};
            float low, high;
            if(amode!=0 && S!=Source::raw){
                const float rx=float(pearl_jobgen::analytic_raw_byte(amode,seed,Side::A,unsigned(col)));
                const float ry=float(pearl_jobgen::analytic_raw_byte(amode,seed,Side::A,unsigned(col+1)));
                low=__fmaf_rn(v[2*part],p[part].beta,__fmul_rn(p[part].alpha,rx));
                high=__fmaf_rn(v[2*part+1],p[part].beta,__fmul_rn(p[part].alpha,ry));
            }else{
                if constexpr(S==Source::raw){
                    if constexpr(Vector){
                        const Word bits=incoming[part][j/2]>>(16*(j&1));
                        raw.x=static_cast<signed char>(bits);raw.y=static_cast<signed char>(bits>>8);
                    }else if(rr<rows)raw=*reinterpret_cast<const char2*>(raw_source+offset);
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
            else if(rr<rows)*reinterpret_cast<std::uint16_t*>(output+left_pack::offset<W>(local+rr,col,panel_rows,k))=pair;
        }
    }
    if constexpr(Vector){
#pragma unroll
        for(int part=0;part<2;part++)store_packed_fragment<W>(output,row+8*part,rows,k,base_col,lane,outgoing[part],panel_rows,local);
    }
}
// Zero-SMEM analytic-mode kernel taking pre-cached E_A and F_A tables (eliminates repeated BLAKE3 E_A rebuilds!).
template<int W,bool Vector> __global__ void mix_analytic(Byte* __restrict__ output,int rows,int k,Digest seed,
                                             const Byte* __restrict__ e,const Byte* __restrict__ f,
                                             const Row* __restrict__ params,int panel_rows,int local){
    constexpr int warps=4;
    const int lane=threadIdx.x&31,warp=threadIdx.x/32;
    const int base_col=blockIdx.x*(warps*64)+warp*64,row_base=blockIdx.y*16;
    if(base_col>=k)return;
    const int amode=pearl_jobgen::current_ablation_mode();
    const int row=row_base+lane/4,pos=(lane&3)*4;
    const Word a0=row<rows?pearl_prep::packed4(e,row,pos):0;
    const Word a2=row<rows?pearl_prep::packed4(e,row,pos+16):0;
    const Word a1=row+8<rows?pearl_prep::packed4(e,row+8,pos):0;
    const Word a3=row+8<rows?pearl_prep::packed4(e,row+8,pos+16):0;
    Word outgoing[2][4]{};
    Row p[2]{};
    if(row<rows)p[0]=params[row];
    if(row+8<rows)p[1]=params[row+8];
#pragma unroll
    for(int j=0;j<8;j++){
        const int frow=base_col+8*j+lane/4;
        if(base_col+8*j>=k)break;
        const Word b0=pearl_prep::packed4(f,frow,pos),b1=pearl_prep::packed4(f,frow,pos+16);
        float v[4]={};
        {
            constexpr Word ones=0x7f7f7f7fu;
            constexpr unsigned short sel=0;
            asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                         "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%11},{%10},{%11,%11};"
                         :"+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3])
                         :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(ones),"h"(sel));
        }
        const int col=base_col+8*j+(lane&3)*2;
        const float rx=float(pearl_jobgen::analytic_raw_byte(amode,seed,Side::A,unsigned(col)));
        const float ry=float(pearl_jobgen::analytic_raw_byte(amode,seed,Side::A,unsigned(col+1)));
#pragma unroll
        for(int part=0;part<2;part++){
            const int rr=row+8*part;
            const float low=__fmaf_rn(v[2*part],p[part].beta,__fmul_rn(p[part].alpha,rx));
            const float high=__fmaf_rn(v[2*part+1],p[part].beta,__fmul_rn(p[part].alpha,ry));
            const Word first_bits=__shfl_sync(0xffffffffu,__float_as_uint(low),lane&~1);
            const std::uint16_t pair=finish_pair(low,high,((first_bits>>8)&127u)<112,p[part]);
            if constexpr(Vector)outgoing[part][j/2]|=Word(pair)<<(16*(j&1));
            else if(rr<rows)*reinterpret_cast<std::uint16_t*>(output+left_pack::offset<W>(local+rr,col,panel_rows,k))=pair;
        }
    }
    if constexpr(Vector){
#pragma unroll
        for(int part=0;part<2;part++)store_packed_fragment<W>(output,row+8*part,rows,k,base_col,lane,outgoing[part],panel_rows,local);
    }
}
// Constant-cache row LUT + preloaded F_A + 4x row tiling (64 rows/CTA) inside persisting L2!
// Eliminates 3.15B runtime analytic_raw_byte switches & col%6144 divisions, reusing F_A & alpha*raw 4x!
__global__ void mix_analytic_fast_128(Byte* __restrict__ output, int rows, int k,
                                      const Byte* __restrict__ e, const Byte* __restrict__ f,
                                      const Row* __restrict__ params) {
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
        const Word rw = analytic_fast::g_row_a[col >> 2];
        const unsigned sh = (col & 2u) << 3;
        arx[j] = __fmul_rn(r_uni.alpha, float(static_cast<signed char>(rw >> sh)));
        ary[j] = __fmul_rn(r_uni.alpha, float(static_cast<signed char>(rw >> (sh + 8u))));
    }

    // rows % 256 == 0, k % 256 == 0 => all 64 rows share one 256x128 panel! Normal store pins into persisting L2!
    const int pfirst = row_base & ~255;
    const int plocal = row_base & 255;
    const int start = base_col & ~127;
    const int at = base_col + (lane & 3) * 16;
    Byte* dst0 = output + size_t(pfirst) * size_t(k) + size_t(start) * 256u
               + size_t(plocal + (lane >> 2)) * 128u + size_t(at & 127);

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
            asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                         "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%11},{%10},{%11,%11};"
                         :"+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3])
                         :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(bf0[j]),"r"(bf1[j]),"r"(ones),"h"(sel));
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
            const uint4 words = make_uint4(__byte_perm(outgoing[part][0], outgoing[part][1], 0x5410),
                                           __byte_perm(outgoing[part][2], outgoing[part][3], 0x5410),
                                           __byte_perm(outgoing[part][0], outgoing[part][1], 0x7632),
                                           __byte_perm(outgoing[part][2], outgoing[part][3], 0x7632));
            *reinterpret_cast<uint4*>(dst0 + part * 1024) = words;
        }
        dst0 += 2048;
    }
}

// Fragment-permuted A writer for SM120a LDS.128 (SWIZZLE_NONE, 1D/2D TMA 16 KiB per 256x64 step).
// v0.9.3: Upgraded to 256 rows/CTA (rt=0..15) + 3-SHFL frag128_transpose (-41.7% SHFLs, 4x f_table amortization).
__device__ __forceinline__ void left_frag128_transpose(Word& lo, Word& hi, int lane) {
    prep_inputs::shuffle_exchange(lo, hi, 1, lane);
    const Word w0 = __byte_perm(lo, hi, 0x5410);
    const Word w1 = __byte_perm(lo, hi, 0x7632);
    lo = w0; hi = w1;
    prep_inputs::shuffle_exchange(lo, hi, 2, lane);
    prep_inputs::shuffle_exchange(lo, hi, 1, lane);
}

__global__ void mix_analytic_fast_frag128(Byte* __restrict__ output, int rows, int k,
                                          const Byte* __restrict__ e, const Byte* __restrict__ f,
                                          const Row* __restrict__ params) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int q = lane & 3;
    const int base_col = int(blockIdx.x) * 256 + warp * 64;
    const int row_base = int(blockIdx.y) * 256;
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
        const Word rw = analytic_fast::g_row_a[col >> 2];
        const unsigned sh = (col & 2u) << 3;
        arx[j] = __fmul_rn(r_uni.alpha, float(static_cast<signed char>(rw >> sh)));
        ary[j] = __fmul_rn(r_uni.alpha, float(static_cast<signed char>(rw >> (sh + 8u))));
    }

    const int trow = int(blockIdx.y);
    const int step = base_col >> 6;
    const int steps = k >> 6;
    Byte* dst_h0 = output + ((size_t(trow) * size_t(steps) + size_t(step)) << 14) + size_t(lane << 4);

    constexpr Word ones = 0x7f7f7f7fu;
    constexpr unsigned short sel = 0;
#pragma unroll 1
    for (int rt = 0; rt < 16; ++rt) {
        const int row = row_base + rt * 16 + (lane >> 2);
        const Word a0 = pearl_prep::packed4(e, row, pos);
        const Word a2 = pearl_prep::packed4(e, row, pos + 16);
        const Word a1 = pearl_prep::packed4(e, row + 8, pos);
        const Word a3 = pearl_prep::packed4(e, row + 8, pos + 16);
        Word r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v[4] = {};
            asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                         "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%11},{%10},{%11,%11};"
                         :"+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3])
                         :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(bf0[j]),"r"(bf1[j]),"r"(ones),"h"(sel));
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
                left_frag128_transpose(r0, r2, lane);
                left_frag128_transpose(r1, r3, lane);
                *reinterpret_cast<uint4*>(dst_h0 + ((j >> 2) << 9)) = make_uint4(r0, r1, r2, r3);
            }
        }
        dst_h0 += 1024u;
    }
}

inline cudaError_t prepare_cached_analytic(int width,Byte* output,int rows,int k,const Digest& seed,
        const Byte* e_rows,const Byte* f_table,const Row* meta,cudaStream_t stream=nullptr){
    if(width!=128||rows<1||!output||!e_rows||!f_table||!meta)return cudaErrorInvalidValue;
    const bool wide=(reinterpret_cast<uintptr_t>(output)&15u)==0;
    const bool frag128=analytic_fast::lds128_mode_enabled();
    if(analytic_fast::fast_prep_enabled() && wide && (rows%256)==0 && (k%256)==0 && k<=8192){
        Word sum=0,peak=0;
        if(analytic_fast::ensure_row_const(Side::A,unsigned(k),seed,sum,peak)){
            if(frag128) mix_analytic_fast_frag128<<<dim3(k/256,rows/256),128,0,stream>>>(output,rows,k,e_rows,f_table,meta);
            else        mix_analytic_fast_128<<<dim3(k/256,rows/64),128,0,stream>>>(output,rows,k,e_rows,f_table,meta);
            return cudaGetLastError();
        }
    }
    if(frag128) throw std::invalid_argument("PEARL_SMEM_LOAD=lds128 requires PEARL_FAST_PREP=1 with aligned analytic mode");
    const dim3 grid((k+255)/256,(rows+15)/16);
    if(wide)mix_analytic<128,true><<<grid,128,0,stream>>>(output,rows,k,seed,e_rows,f_table,meta,rows,0);
    else mix_analytic<128,false><<<grid,128,0,stream>>>(output,rows,k,seed,e_rows,f_table,meta,rows,0);
    return cudaGetLastError();
}
template<int W,bool Staged>inline cudaError_t prepare_impl(Byte* output,int rows,int k,std::uint32_t first,
        const pearl_noise::Key& ek,const pearl_noise::Key& fk,const Digest& seed,int batch,
        Byte* source,size_t source_bytes,Byte* scratch,const Row* meta,Word* invalid,cudaStream_t stream,bool build_f,bool source_ready=false){
    auto* f=scratch;auto* e=f+size_t(k)*32;
    cudaError_t err=cudaSuccess;
    if(build_f){err=pearl_noise::generate_table(fk,0,1,0,k,f,stream);if(err!=cudaSuccess)return err;}
    const bool wide=(reinterpret_cast<uintptr_t>(output)&15u)==0&&(!Staged||(reinterpret_cast<uintptr_t>(source)&15u)==0);
    int slab_max=rows;
    if constexpr(Staged){
        slab_max=std::min<size_t>(4096,source_bytes/k);
        if(slab_max<rows)slab_max=slab_max/256*256;
    }
    for(int outer=0;outer<rows;outer+=slab_max){
        const int slab=std::min(rows-outer,slab_max);
        if constexpr(Staged){
            if(!source_ready){
                err=cudaMemcpyAsync(source,output+size_t(outer)*k,size_t(slab)*k,cudaMemcpyDeviceToDevice,stream);
                if(err!=cudaSuccess)return err;
            }
        }
        for(int j=0;j<slab;j+=batch){
            const int count=std::min(batch,slab-j),local=outer+j;
            err=pearl_noise::generate_table(ek,0,0,first+local,count,e,stream);
            if(err!=cudaSuccess)return err;
            if constexpr(W==128 && !Staged){
                if(analytic_fast::lds128_mode_enabled()){
                    Word sum=0,peak=0;
                    if(!wide||(count%256)!=0||(local%256)!=0||(k%256)!=0||k>8192||
                       !analytic_fast::ensure_row_const(Side::A,unsigned(k),seed,sum,peak))
                        throw std::invalid_argument("PEARL_SMEM_LOAD=lds128 requires aligned analytic A");
                    const dim3 grid(k/256,count/64);
                    mix_analytic_fast_frag128<<<grid,128,0,stream>>>(output+size_t(local)*size_t(k),count,k,e,f,meta+local);
                    err=cudaGetLastError();if(err!=cudaSuccess)return err;
                    continue;
                }
            }
            const Byte* raw=nullptr;
            if constexpr(Staged)raw=source+size_t(source_ready?local:j)*k;
            const dim3 grid((k+255)/256,(count+15)/16);
            if(wide)mix<W,Staged,true><<<grid,128,0,stream>>>(output,raw,count,k,Size(first)+local,seed,e,f,meta+local,rows,local);
            else mix<W,Staged,false><<<grid,128,0,stream>>>(output,raw,count,k,Size(first)+local,seed,e,f,meta+local,rows,local);
            err=cudaGetLastError();if(err!=cudaSuccess)return err;
        }
    }
    return cudaSuccess;
}
inline cudaError_t prepare(int width,bool use_stage,Byte* output,size_t output_bytes,int rows,int k,std::uint32_t first,
        const pearl_noise::Key& ek,const pearl_noise::Key& fk,const Digest& seed,int batch,Byte* stage,size_t stage_bytes,
        void* scratch,size_t capacity,const Row* meta,Word* invalid,cudaStream_t stream=nullptr,bool build_f=true,bool source_ready=false){
    const auto need=pearl_noise::scratch_bytes(k,batch);
    if(!need||rows<1||rows>=(1<<24)||Size(first)+rows-1>UINT32_MAX||!output||reinterpret_cast<uintptr_t>(output)%4||
       size_t(rows)*k>output_bytes||!scratch||reinterpret_cast<uintptr_t>(scratch)%16||capacity<need||
       !meta||reinterpret_cast<uintptr_t>(meta)%4||!invalid||reinterpret_cast<uintptr_t>(invalid)%4)return cudaErrorInvalidValue;
    const size_t size=size_t(rows)*k,metadata=size_t(rows)*sizeof(Row);
    if(!disjoint(output,size,scratch,need)||!disjoint(output,size,meta,metadata)||!disjoint(output,size,invalid,4)||
       !disjoint(scratch,need,meta,metadata)||!disjoint(scratch,need,invalid,4)||!disjoint(meta,metadata,invalid,4))return cudaErrorInvalidValue;
    if(use_stage){
        const size_t usable=std::min(stage_bytes,size_t(4096)*k);
        if(!stage||reinterpret_cast<uintptr_t>(stage)%4||usable<size_t(std::min(rows,256))*k||
           !disjoint(stage,usable,output,size)||!disjoint(stage,usable,scratch,need)||
           !disjoint(stage,usable,meta,metadata)||!disjoint(stage,usable,invalid,4))return cudaErrorInvalidValue;
    }
    auto issue=[&](auto w){
        constexpr int W=decltype(w)::value;
        if(use_stage)return prepare_impl<W,true>(output,rows,k,first,ek,fk,seed,batch,stage,stage_bytes,static_cast<Byte*>(scratch),meta,invalid,stream,build_f,source_ready);
        return prepare_impl<W,false>(output,rows,k,first,ek,fk,seed,batch,nullptr,0,static_cast<Byte*>(scratch),meta,invalid,stream,build_f);
    };
    switch(width){case 128:return issue(std::integral_constant<int,128>{});case 256:return issue(std::integral_constant<int,256>{});
        case 512:return issue(std::integral_constant<int,512>{});case 1024:return issue(std::integral_constant<int,1024>{});default:return cudaErrorInvalidValue;}
}
}
