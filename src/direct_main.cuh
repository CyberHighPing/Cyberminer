#include <cstdlib>
#include <cstring>
#pragma once
#include "scan_depth.hpp"
#include "sm120_primitives.cuh"
#include "ticket_filter.cuh"
#include "reg_hash.cuh"
#include "left_pack.cuh"
#include <algorithm>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace direct_main {
using fp8_sm120::shared_address, fp8_sm120::initialize_barrier, fp8_sm120::wait_barrier, fp8_sm120::release_stage;
using fp8_sm120::multiply32, fp8_sm120::canonical_bits, fp8_sm120::fold_step, fp8_sm120::transpose;
using fp8_sm120::check_cuda, fp8_sm120::check_driver, fp8_sm120::Driver;
using fp8_sm120::output_bits;
inline constexpr char name[]="sm120-fused-stream";
using Byte=std::uint8_t;
using Word=std::uint32_t;
constexpr int rows=4096,cols=16384,tile_m=256,tile_n=192,bk=64,stages=2,stage_bytes=(tile_m+tile_n)*bk;

template<int W,int R,int BK> __device__ __forceinline__ void packed_b(const CUtensorMap& map,const Byte* base,Byte* dst,
                                                                       int k0,int first,int full_k,Word bar){
    if constexpr(W==-1){
        const Byte* physical=base+size_t(first)*full_k+size_t(k0)*R;
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"
                     ::"r"(shared_address(dst)),"l"(physical),"r"(R*BK),"r"(bar):"memory");
    }else{
        if constexpr(W==0){
            asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3}],[%4];"
                         ::"r"(shared_address(dst)),"l"(&map),"r"(k0),"r"(first),"r"(bar):"memory");
        }else{
        static_assert(W>=BK && W%BK==0);
        const int x=k0%W,y=first*(full_k/W)+(k0/W)*R;
        asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3}],[%4];"
                     ::"r"(shared_address(dst)),"l"(&map),"r"(x),"r"(y),"r"(bar):"memory");
        }
    }
}
template<int L,int W> __device__ __forceinline__ void load_stage(const CUtensorMap& a,const CUtensorMap& b,Byte* stage,
                                          int k0,int row,int col,std::uint64_t* ready,const Byte* bp,int full_k){
    const Word barrier=shared_address(ready);
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],%1;"::"r"(barrier),"r"(stage_bytes):"memory");
    packed_b<L,256,64>(a,nullptr,stage,k0,row,full_k,barrier);
    packed_b<W,192,64>(b,bp,stage+tile_m*bk,k0,col,full_k,barrier);
}
__device__ __forceinline__ int swizzled(int row,int k){
    const int offset=row*bk+k;
    return offset^((offset&0x180)>>3);
}
__device__ __forceinline__ void read_a(const Byte* base,int row,int k,Word (&a)[4]){
    const int lane=threadIdx.x&31;
    const Word addr=shared_address(base+swizzled(row+(lane&15),k+(lane>>4)*16));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                 :"=r"(a[0]),"=r"(a[1]),"=r"(a[2]),"=r"(a[3]):"r"(addr));
}
__device__ __forceinline__ void read_b_pair(const Byte* base,int row,int k,Word (*b)[2]){
    const int lane=threadIdx.x&31;
    // The low two matrices supply B rows [row,row+8); the upper two supply [row+8,row+16).
    const Word addr=shared_address(base+swizzled(row+(lane&7)+8*(lane>>4),k+((lane>>3)&1)*16));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                 :"=r"(b[0][0]),"=r"(b[0][1]),"=r"(b[1][0]),"=r"(b[1][1]):"r"(addr));
}
template<int L,int W,int Stages=stages> __device__ __forceinline__ void retire_stage(const CUtensorMap& a,const CUtensorMap& b,Byte* ring,
        std::uint64_t* ready,std::uint64_t* empty,int slot,int epoch,int step,int steps,int row0,int col0,const Byte* bp,int full_k){
    __syncwarp();
    if((threadIdx.x&31)==0)release_stage(empty+slot);
    if(threadIdx.x==0&&step+Stages<steps){
        wait_barrier(empty+slot,epoch);
        load_stage<L,W>(a,b,ring+slot*stage_bytes,(step+Stages)*bk,row0,col0,ready+slot,bp,full_k);
    }
}

template<bool Active>
__device__ __forceinline__ void scaled_multiply32(float (&d)[4],const Word (&a)[4],const Word (&b)[2]){
    if constexpr(!Active){
        multiply32(d,a,b);
    }else{
        constexpr Word alpha=0xfeu, beta=0x0u;
        constexpr unsigned short zero=0,select_a=0,select_b=0;
        asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                     "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13},{%14},{%18,%15},{%16},{%17,%15};"
                     :"=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3])
                     :"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]),
                      "f"(d[0]),"f"(d[1]),"f"(d[2]),"f"(d[3]),"r"(alpha),"h"(zero),"r"(beta),"h"(select_b),"h"(select_a));
    }
}

__device__ __forceinline__ void scaled_multiply32_mem(float (&d)[4],const Word (&a)[4],const Word (&b)[2]){
    constexpr Word alpha=0xfeu, beta=0x0u;
    constexpr unsigned short zero=0,select_a=0,select_b=0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13},{%14},{%18,%15},{%16},{%17,%15};"
                 :"=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3])
                 :"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]),
                  "f"(d[0]),"f"(d[1]),"f"(d[2]),"f"(d[3]),"r"(alpha),"h"(zero),"r"(beta),"h"(select_b),"h"(select_a)
                 :"memory");
}

template<int L,int W,int Order=0,int Fold=0,bool PairColumns=false> __global__ __launch_bounds__(256,1) void scan_window(const __grid_constant__ CUtensorMap a,
        const __grid_constant__ CUtensorMap b,Word* output,int m,int n,int k,int fold_cols,const Byte* panel_b){
    extern __shared__ __align__(1024) Byte ring[];
    __shared__ __align__(8) std::uint64_t ready[stages],empty[stages];
    const int tid=threadIdx.x,warp=tid/32,lane=tid&31;
    if(tid<stages){initialize_barrier(ready+tid,1);initialize_barrier(empty+tid,8);}
    asm volatile("fence.proxy.async.shared::cta;":::"memory");__syncthreads();

    int row0,col0;
    if constexpr(Order==0){
    constexpr int strip_height=4;
    const int grid_m=(m+tile_m-1)/tile_m,grid_n=(n+tile_n-1)/tile_n;
    const int id=int(blockIdx.x),first=(id/(strip_height*grid_n))*strip_height;
    const int local=id-first*grid_n,height=grid_m-first<strip_height?grid_m-first:strip_height;
    row0=(first+local%height)*tile_m;col0=(local/height)*tile_n;
    }else if constexpr(Order==1){
        int row=int(blockIdx.x),col=int(blockIdx.y);
        if constexpr(PairColumns){
            // In each adjacent column pair, issue even and odd columns in turn.
            // An unpaired final column keeps its original row order.
            if((col|1)<int(gridDim.y)){
                const int index=(col&1)*int(gridDim.x)+row;
                row=index>>1;col=(col&~1)+(index&1);
            }
        }
        row0=row*tile_m;col0=col*tile_n;
    }else{
        const int group_m=m/tile_m;
        const int group_n=int(gridDim.x)/group_m;
        const int in_m=int(blockIdx.x)%group_m;
        const int in_n=int(blockIdx.x)/group_m;
        row0=in_m*tile_m;col0=(int(blockIdx.y)*group_n+in_n)*tile_n;
    }
    const int steps=k/bk;
    if(tid==0){
#pragma unroll
        for(int s=0;s<stages;s++)if(s<steps)load_stage<L,W>(a,b,ring+s*stage_bytes,s*bk,row0,col0,ready+s,panel_b,k);
    }
    const int warp_row=(warp/2)*64,warp_col=(warp%2)*96;
    float accum[4][12][4]={};
    int slot=0,epoch=0;
    for(int step=0;step<steps;step++){
        wait_barrier(ready+slot,epoch);
        const Byte* sa=ring+slot*stage_bytes;const Byte* sb=sa+tile_m*bk;
#pragma unroll
        for(int q=0;q<2;q++){
            Word av[4][4];
#pragma unroll
            for(int i=0;i<4;i++)read_a(sa,warp_row+16*i,32*q,av[i]);
#pragma unroll
            for(int j=0;j<12;j+=2){
                Word bp[2][2];read_b_pair(sb,warp_col+8*j,32*q,bp);
                // All eight warps must finish reading the stage before it can be refilled.
                if(q==1&&j==10)retire_stage<L,W>(a,b,ring,ready,empty,slot,epoch,step,steps,row0,col0,panel_b,k);
#pragma unroll
                for(int i=0;i<4;i++){
                    scaled_multiply32<(Fold==2 && Order==1 && L==128 && W==256)>(accum[i][j],av[i],bp[0]);
                    scaled_multiply32<(Fold==2 && Order==1 && L==128 && W==256)>(accum[i][j+1],av[i],bp[1]);
                }
            }
        }
        if(++slot==stages){slot=0;epoch^=1;}
    }
    if constexpr(Fold==2 && Order==1 && L==128 && W==256){
    const int half=(lane>>1)&1,segment=lane&1;
    constexpr int wave=3;
#pragma unroll
    for(int start=0;start<6;start+=wave){
        Word words[wave]={};
#pragma unroll
        for(int q=0;q<4;q++){
            Word lo[wave][4],hi[wave][4];
#pragma unroll
            for(int g=0;g<wave;g++){
                const int ticket=start+g;
#pragma unroll
                for(int t=0;t<4;t++){
                    const int row=ticket<4?ticket:2*(ticket-4)+(t&1);
                    const int fragment=ticket<4?4*(t&1)+q:8+q;
                    const int part=2*(t/2);
                    lo[g][t]=__float_as_uint(accum[row][fragment][part]);
                    hi[g][t]=__float_as_uint(accum[row][fragment][part+1]);
                }
                transpose(lo[g],lane);
                transpose(hi[g],lane);
            }
#pragma unroll
            for(int t=0;t<4;t++){
#pragma unroll
                for(int g=0;g<wave;g++)words[g]=fold_step(words[g],lo[g][t]);
#pragma unroll
                for(int g=0;g<wave;g++)words[g]=fold_step(words[g],hi[g][t]);
            }
        }
#pragma unroll
        for(int g=0;g<wave;g++){
            const int ticket=start+g;
            const int row=row0+warp_row+16*(ticket<4?ticket:2*(ticket-4)+segment)+lane/4+8*half;
            const int col=col0+warp_col+(ticket<4?32*segment:64);
            if((row/16+1)*16<=m&&col+32<=n)output[(size_t(row/16)*fold_cols+col/32)*16+row%16]=words[g];
        }
    }
    }else if constexpr(Fold==2){
    const int half=(lane>>1)&1,segment=lane&1;
#pragma unroll
    for(int i=0;i<4;i++){
        const int row=row0+warp_row+16*i+lane/4+8*half;
        const int col=col0+warp_col+32*segment;
        Word word=0;
#pragma unroll
        for(int q=0;q<4;q++){
            Word lo[4],hi[4];
#pragma unroll
            for(int t=0;t<4;t++){
                const int frag=4*(t&1)+q,part=2*(t/2);
                lo[t]=__float_as_uint(accum[i][frag][part]);hi[t]=__float_as_uint(accum[i][frag][part+1]);
            }
            transpose(lo,lane);transpose(hi,lane);
#pragma unroll
            for(int t=0;t<4;t++){word=fold_step(word,lo[t]);word=fold_step(word,hi[t]);}
        }
        if((row/16+1)*16<=m&&col+32<=n)output[(size_t(row/16)*fold_cols+col/32)*16+row%16]=word;
    }
#pragma unroll
    for(int pair=0;pair<4;pair+=2){
        const int row=row0+warp_row+16*(pair+segment)+lane/4+8*half;
        const int col=col0+warp_col+64;
        Word word=0;
#pragma unroll
        for(int q=0;q<4;q++){
            Word lo[4],hi[4];
#pragma unroll
            for(int t=0;t<4;t++){
                const int i=pair+(t&1),frag=8+q,part=2*(t/2);
                lo[t]=__float_as_uint(accum[i][frag][part]);hi[t]=__float_as_uint(accum[i][frag][part+1]);
            }
            transpose(lo,lane);transpose(hi,lane);
#pragma unroll
            for(int t=0;t<4;t++){word=fold_step(word,lo[t]);word=fold_step(word,hi[t]);}
        }
        if((row/16+1)*16<=m&&col+32<=n)output[(size_t(row/16)*fold_cols+col/32)*16+row%16]=word;
    }
    }else{
    const int half=(lane>>1)&1,segment=lane&1;
#pragma unroll
    for(int i=0;i<4;i++){
        const int row=row0+warp_row+16*i+lane/4+8*half;
#pragma unroll
        for(int group=0;group<2;group++){
            const bool last=group==1;
            const int col=col0+warp_col+64*group+(last?0:32*segment);
            Word word=0;
#pragma unroll
            for(int q=0;q<4;q++){
                Word lo[4],hi[4];
#pragma unroll
                for(int t=0;t<4;t++){
                    const int frag=8*group+(last?0:4*(t&1))+q,part=2*(t/2);
                    lo[t]=output_bits<Fold!=0>(accum[i][frag][part]);hi[t]=output_bits<Fold!=0>(accum[i][frag][part+1]);
                }
                transpose(lo,lane);transpose(hi,lane);
#pragma unroll
                for(int t=0;t<4;t++){word=fold_step(word,lo[t]);word=fold_step(word,hi[t]);}
            }
            if((!last||segment==0)&&(row/16+1)*16<=m&&col+32<=n)
                output[(size_t(row/16)*fold_cols+col/32)*16+row%16]=word;
        }
    }
    }
}

#include "reg_kernel.cuh"
#include "reg_paired_k32.cuh"
#include "wide_tickets.cuh"
#include "wide_tickets_sm120.cuh"
#include "wide_lds128_sm120.cuh"
#include "wide_l2b_sm120.cuh"
#include "wide_l2b_w8_224_sm120.cuh"

// Wide-ticket kernel selection: 0=ref, 1=auto, 11=s2, 12=s2-zb, 13=s2-zb-snk, 14=s2-zb-bo, 36=s3, 43=s3-zb, 44=s3-zb-snk, 45=s3-zb-bo.
inline int wide_kernel_setting(){
    const char* s=std::getenv("PEARL_WIDE_KERNEL");
    if(s && *s){
        if(!std::strcmp(s,"auto"))return 1;
        if(!std::strcmp(s,"s3"))return 36;
        if(!std::strcmp(s,"s3-zb"))return 43;
        if(!std::strcmp(s,"s3-zb-snk"))return 44;
        if(!std::strcmp(s,"s3-zb-bo"))return 45;
        if(!std::strcmp(s,"s2"))return 11;
        if(!std::strcmp(s,"s2-zb"))return 12;
        if(!std::strcmp(s,"s2-zb-snk"))return 13;
        if(!std::strcmp(s,"s2-zb-bo"))return 14;
        if(!std::strcmp(s,"s2-zb-noovl"))return 15;
        if(!std::strcmp(s,"ref")||!std::strcmp(s,"0")||!std::strcmp(s,"off"))return 0;
        throw std::invalid_argument("PEARL_WIDE_KERNEL must be auto, s3, s3-zb(-snk/-bo), s2, s2-zb(-snk/-bo/-noovl), or ref");
    }
    const char* leg=std::getenv("PEARL_WIDE_V15");
    if(leg && *leg){
        if(!std::strcmp(leg,"0")||!std::strcmp(leg,"off"))return 0;
        if(!std::strcmp(leg,"11")||!std::strcmp(leg,"v24_smem_ep"))return 11;
        if(!std::strcmp(leg,"36")||!std::strcmp(leg,"v29_s3_ovl10"))return 36;
        if(!std::strcmp(leg,"43")||!std::strcmp(leg,"v31_s3_zb_ovl10"))return 43;
        throw std::invalid_argument("PEARL_WIDE_V15 supports 0, 11, 36, or 43 (use PEARL_WIDE_KERNEL)");
    }
    return 1;
}

inline int resolve_wide_kernel(int sel,int k){
    if(sel==1){
        if(k>=384 && (k%192)==0)return 36;
        if(k>=256 && (k%128)==0)return 11;
        return 0;
    }
    if((sel==36||sel==43||sel==44||sel==45) && (k<384 || (k%192)!=0))
        throw std::invalid_argument("wide kernel s3/s3-zb requires K >= 384 and K % 192 == 0");
    if((sel==11||sel==12||sel==13||sel==14||sel==15) && (k<256 || (k%128)!=0))
        throw std::invalid_argument("wide kernel s2/s2-zb requires K >= 256 and K % 128 == 0");
    return sel;
}

inline const char* wide_kernel_name(int sel,int k){
    const int eff=resolve_wide_kernel(sel,k);
    if(eff==36)return "s3";
    if(eff==43)return "s3-zb";
    if(eff==44)return "s3-zb-snk";
    if(eff==45)return "s3-zb-bo";
    if(eff==11)return "s2";
    if(eff==12)return "s2-zb";
    if(eff==13)return "s2-zb-snk";
    if(eff==14)return "s2-zb-bo";
    if(eff==15)return "s2-zb-noovl";
    return "ref";
}

inline int tile_swizzle_setting(){
    const char* s=std::getenv("PEARL_TILE_SWIZZLE");
    if(!s||!*s||!std::strcmp(s,"0")||!std::strcmp(s,"off"))return 0;
    for(int v=1;v<=6;++v)if(std::to_string(v)==s)return v;
    throw std::invalid_argument("PEARL_TILE_SWIZZLE must be 0..6");
}

inline int b_prefetch_setting(){
    const char* s=std::getenv("PEARL_B_PREFETCH");
    if(!s||!*s||!std::strcmp(s,"0")||!std::strcmp(s,"off"))return 0;
    for(int v=1;v<=3;++v)if(std::to_string(v)==s)return v;
    throw std::invalid_argument("PEARL_B_PREFETCH must be 0..3");
}

inline bool l2b_cache_ea_setting(){
    const char* s=std::getenv("PEARL_L2B_CACHE_EA");
    if(!s||!*s)return true;
    if(!std::strcmp(s,"1")||!std::strcmp(s,"on")||!std::strcmp(s,"true"))return true;
    if(!std::strcmp(s,"0")||!std::strcmp(s,"off")||!std::strcmp(s,"false"))return false;
    throw std::invalid_argument("PEARL_L2B_CACHE_EA must be 0/off or 1/on");
}

inline bool w8_pdl_setting(){
    const char* s=std::getenv("PEARL_W8_PDL");
    if(!s||!*s)return false;
    if(!std::strcmp(s,"1")||!std::strcmp(s,"on")||!std::strcmp(s,"true"))return true;
    if(!std::strcmp(s,"0")||!std::strcmp(s,"off")||!std::strcmp(s,"false"))return false;
    throw std::invalid_argument("PEARL_W8_PDL must be 0/off or 1/on");
}

inline int l2b_swz_setting(){
    const char* s=std::getenv("PEARL_L2B_SWZ");
    if(!s||!*s||!std::strcmp(s,"0")||!std::strcmp(s,"off"))return 0;
    int v=std::atoi(s);
    if(v<0||v>4)throw std::invalid_argument("PEARL_L2B_SWZ must be 0..4");
    return v;
}

inline int l2b_stagger_ns_setting(){
    const char* s=std::getenv("PEARL_L2B_STAGGER");
    if(!s||!*s||!std::strcmp(s,"0")||!std::strcmp(s,"off"))return 0;
    int v=std::atoi(s);
    if(v<0||v>50000)throw std::invalid_argument("PEARL_L2B_STAGGER must be 0..50000 (ns per wave)");
    return v;
}

inline int paired_k32_setting(){
    const char* value=std::getenv("PEARL_PAIRED_K32");
    if(!value||!*value)value=std::getenv("CYBERMINER_PAIR_K32");
    if(!value||!*value||!std::strcmp(value,"off")||!std::strcmp(value,"0"))return 0;
    if(!std::strcmp(value,"1"))return 1;
    if(!std::strcmp(value,"2"))return 2;
    throw std::invalid_argument("PEARL_PAIRED_K32 must be off, 1, or 2");
}

inline CUtensorMapL2promotion tma_l2_promo(int physical_width){
    const char* s=std::getenv("PEARL_TMA_L2_PROMO");
    if(!s||!*s||!std::strcmp(s,"128"))return CU_TENSOR_MAP_L2_PROMOTION_L2_128B;
    if(!std::strcmp(s,"256"))return physical_width>=256?CU_TENSOR_MAP_L2_PROMOTION_L2_256B:CU_TENSOR_MAP_L2_PROMOTION_L2_128B;
    if(!std::strcmp(s,"all256"))return CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
    if(!std::strcmp(s,"64"))return CU_TENSOR_MAP_L2_PROMOTION_L2_64B;
    if(!std::strcmp(s,"none")||!std::strcmp(s,"0"))return CU_TENSOR_MAP_L2_PROMOTION_NONE;
    throw std::invalid_argument("PEARL_TMA_L2_PROMO must be none/0, 64, 128, 256, or all256");
}

struct Descriptor {
    CUtensorMap map{};const Byte* previous=nullptr;int old_count=0,old_k=0,old_width=0;
    void bind(const Driver& api,const Byte* data,int count,int k,int box_rows,int physical_width){
        if(!previous||old_count!=count||old_k!=k||old_width!=physical_width){
            cuuint64_t size[2]={cuuint64_t(physical_width),cuuint64_t(count)*(k/physical_width)},stride[1]={cuuint64_t(physical_width)};
            cuuint32_t box[2]={bk,static_cast<cuuint32_t>(box_rows)},increments[2]={1,1};
            check_driver(api.encode(&map,CU_TENSOR_MAP_DATA_TYPE_UINT8,2,const_cast<Byte*>(data),size,stride,box,increments,
                CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_64B,tma_l2_promo(physical_width),
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),"encode streamed tensor map");
        }else if(previous!=data){
            check_driver(api.replace(&map,const_cast<Byte*>(data)),"update streamed tensor map address");
        }
        previous=data;old_count=count;old_k=k;old_width=physical_width;
    }
    void bind_frag128(const Driver& api,const Byte* data,int num_tiles,int steps,int box_h,int box_w=128){
        const int key=(box_h<<12)|box_w;
        if(!previous||old_count!=num_tiles||old_k!=steps||old_width!=key){
            if(box_w==1024){
                const int bh=box_h>>3;
                cuuint64_t size[2]={256ull,cuuint64_t(num_tiles)*cuuint64_t(steps)*cuuint64_t(bh)},stride[1]={1024ull};
                cuuint32_t box[2]={256u,static_cast<cuuint32_t>(bh)},increments[2]={1,1};
                check_driver(api.encode(&map,CU_TENSOR_MAP_DATA_TYPE_UINT32,2,const_cast<Byte*>(data),size,stride,box,increments,
                    CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_NONE,tma_l2_promo(1024),
                    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),"encode frag1024 2d tensor map");
            }else if(box_w==256){
                const int bh=box_h>>1;
                cuuint64_t size[2]={256ull,cuuint64_t(num_tiles)*cuuint64_t(steps)*cuuint64_t(bh)},stride[1]={256ull};
                cuuint32_t box[2]={256u,static_cast<cuuint32_t>(bh)},increments[2]={1,1};
                check_driver(api.encode(&map,CU_TENSOR_MAP_DATA_TYPE_UINT8,2,const_cast<Byte*>(data),size,stride,box,increments,
                    CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_NONE,tma_l2_promo(256),
                    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),"encode frag256 2d tensor map");
            }else{
                cuuint64_t size[2]={128ull,cuuint64_t(num_tiles)*cuuint64_t(steps)*cuuint64_t(box_h)},stride[1]={128ull};
                cuuint32_t box[2]={128u,static_cast<cuuint32_t>(box_h)},increments[2]={1,1};
                check_driver(api.encode(&map,CU_TENSOR_MAP_DATA_TYPE_UINT8,2,const_cast<Byte*>(data),size,stride,box,increments,
                    CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_NONE,tma_l2_promo(128),
                    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),"encode frag128 2d tensor map");
            }
        }else if(previous!=data){
            check_driver(api.replace(&map,const_cast<Byte*>(data)),"update frag128 2d tensor map address");
        }
        previous=data;old_count=num_tiles;old_k=steps;old_width=key;
    }
};

inline int selected_grid(){
    const char* s=std::getenv("PEARL_B_REUSE_GRID");
    if(!s||!std::strcmp(s,"stock"))return 0;
    if(!std::strcmp(s,"columns"))return 1;
    if(!std::strcmp(s,"n4"))return 4;
    if(!std::strcmp(s,"n16"))return 16;
    throw std::invalid_argument("unknown B reuse grid");
}

inline int cached_sm_count() {
    static int s_dev = -1, s_sms = 36;
    int cur = 0;
    if (cudaGetDevice(&cur) == cudaSuccess && cur != s_dev) {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, cur) == cudaSuccess && sms > 0) {
            s_sms = sms;
            s_dev = cur;
        }
    }
    return s_sms;
}

class Plan {
    const int grid_=selected_grid();
    const bool pair_columns_;
    Descriptor left_,right_,tail_right_,left_f128_,right_f128_;
    int k_=0;std::size_t calls_=0;
    unsigned reg_configured_=0;
    unsigned wide_configured_=0;
    unsigned l2b_configured_=0;
    std::uint64_t lds128_configured_=0;
    size_t paired_k32_calls_=0;int paired_k32_group_=0;
public:
    explicit Plan(bool pair_columns=false):pair_columns_(pair_columns){}
    std::size_t calls()const{return calls_;}
    size_t paired_k32_calls() const{return paired_k32_calls_;}
    int paired_k32_group() const{return paired_k32_group_;}
    template<int Width>void wide_ticket(const Byte* a,const Byte* b,Word* out,int k,int m,int n,int first,bool materialize,
                              const pearl_ticket::Job& job,pearl_ticket::Hit* hits,pearl_ticket::Count* target,size_t capacity,
                              int first_col=0,int full_fold_cols=0){
        if(grid_!=1||m%tile_m||n%tile_n||first%16||first_col%Width||paired_k32_setting()!=2)
            throw std::invalid_argument("incomplete physical wide-ticket K32 grid");
        const int pitch=full_fold_cols?full_fold_cols:n/Width;
        const int eff=materialize?0:resolve_wide_kernel(wide_kernel_setting(),k);
        constexpr int ep_smem=(Width==48)?8192:4096;
        const int blocks=std::min(cached_sm_count(),(m/tile_m)*(n/tile_n));
        if(analytic_fast::lds128_mode_enabled()){
            if(materialize || eff==0) throw std::invalid_argument("PEARL_SMEM_LOAD=lds128 does not support ref/materialize");
            const int hint=analytic_fast::tma_hint_setting();
            if(analytic_fast::tma_2d_enabled() && (eff==11 || eff==12 || eff==14 || eff==15)){
                static const Driver api;
                left_f128_.bind_frag128(api,a,m/tile_m,k/bk,128);
                right_f128_.bind_frag128(api,b,n/tile_n,k/bk,96);
                if(eff==11 || eff==15){
                    const int smem=2*stage_bytes+ep_smem+16384;
                    auto launch_2dn=[&](auto fn,unsigned bit){
                        if(!(lds128_configured_&bit)){
                            check_cuda(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,smem),"configure wide s2-noovl lds128 2d");
                            lds128_configured_|=bit;
                        }
                        fn<<<blocks,384,smem>>>(
                            left_f128_.map,right_f128_.map,m,n,k,pitch,first/16,job,hits,target,capacity,first_col/Width,tile_swizzle_setting(),b_prefetch_setting());
                    };
                    if(eff==15) launch_2dn(scan_wide_tickets_s2_zb_lds128_2d<Width,2,false>, (Width==48)?65536u:131072u);
                    else        launch_2dn(scan_wide_tickets_s2_zb_lds128_2d<Width,0,false>, (Width==48)?262144u:524288u);
                    check_cuda(cudaGetLastError(),"launch wide s2-noovl lds128 2d");
                }else{
                    constexpr int tr_2k=(Width==96)?16384:0;
                    const int smem=2*stage_bytes+ep_smem+tr_2k;
                    auto launch_2d=[&](auto fn,unsigned bit){
                        if(!(lds128_configured_&bit)){
                            check_cuda(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,smem),"configure wide s2-zb lds128 2d");
                            lds128_configured_|=bit;
                        }
                        fn<<<blocks,384,smem>>>(
                            left_f128_.map,right_f128_.map,m,n,k,pitch,first/16,job,hits,target,capacity,first_col/Width,tile_swizzle_setting(),b_prefetch_setting());
                    };
                    if(eff==14) launch_2d(scan_wide_tickets_s2_zb_lds128_2d<Width,2,true>, (Width==48)?1048576u:2097152u);
                    else        launch_2d(scan_wide_tickets_s2_zb_lds128_2d<Width,0,true>, (Width==48)?4194304u:8388608u);
                    check_cuda(cudaGetLastError(),"launch wide s2-zb lds128 2d");
                }
                ++calls_;++paired_k32_calls_;paired_k32_group_=2;
                return;
            }
            if(eff==36||eff==43||eff==44||eff==45){
                constexpr int tr_1k=(Width==96)?8192:0;
                const int smem=3*stage_bytes+ep_smem+tr_1k;
                auto launch_s3=[&](auto fn,unsigned bit){
                    if(!(lds128_configured_&bit)){
                        check_cuda(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,smem),"configure wide s3-zb lds128");
                        lds128_configured_|=bit;
                    }
                    fn<<<blocks,384,smem>>>(
                        a,b,m,n,k,pitch,first/16,job,hits,target,capacity,first_col/Width,tile_swizzle_setting(),b_prefetch_setting(),hint);
                };
                if(eff==45) launch_s3(scan_wide_tickets_s3_zb_lds128<Width,2>, (Width==48)?1u:2u);
                else        launch_s3(scan_wide_tickets_s3_zb_lds128<Width,0>, (Width==48)?4u:8u);
                check_cuda(cudaGetLastError(),"launch wide s3-zb lds128");
            }else if(eff==11||eff==15){
                const int smem=2*stage_bytes+ep_smem+16384;
                auto launch_s2n=[&](auto fn,unsigned bit){
                    if(!(lds128_configured_&bit)){
                        check_cuda(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,smem),"configure wide s2-noovl lds128");
                        lds128_configured_|=bit;
                    }
                    fn<<<blocks,384,smem>>>(
                        a,b,m,n,k,pitch,first/16,job,hits,target,capacity,first_col/Width,tile_swizzle_setting(),b_prefetch_setting(),hint);
                };
                if(eff==15) launch_s2n(scan_wide_tickets_s2_zb_lds128<Width,2,false>, (Width==48)?16u:32u);
                else        launch_s2n(scan_wide_tickets_s2_zb_lds128<Width,0,false>, (Width==48)?64u:128u);
                check_cuda(cudaGetLastError(),"launch wide s2-noovl lds128");
            }else{
                constexpr int tr_2k=(Width==96)?16384:0;
                const int smem=2*stage_bytes+ep_smem+tr_2k;
                auto launch_s2=[&](auto fn,unsigned bit){
                    if(!(lds128_configured_&bit)){
                        check_cuda(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,smem),"configure wide s2-zb lds128");
                        lds128_configured_|=bit;
                    }
                    fn<<<blocks,384,smem>>>(
                        a,b,m,n,k,pitch,first/16,job,hits,target,capacity,first_col/Width,tile_swizzle_setting(),b_prefetch_setting(),hint);
                };
                if(eff==14) launch_s2(scan_wide_tickets_s2_zb_lds128<Width,2,true>, (Width==48)?256u:512u);
                else        launch_s2(scan_wide_tickets_s2_zb_lds128<Width,0,true>, (Width==48)?1024u:2048u);
                check_cuda(cudaGetLastError(),"launch wide s2-zb lds128");
            }
            ++calls_;++paired_k32_calls_;paired_k32_group_=2;
            return;
        }
        static const Driver api;
        left_.bind(api,a,m,k,tile_m,128);
        right_.bind(api,b,n,k,tile_n,256);
        if(eff==36){
            constexpr int tr_1k=(Width==96)?8192:0;
            const int smem=3*stage_bytes+ep_smem+tr_1k;
            constexpr unsigned flag=(Width==48)?1u:2u;
            if(!(wide_configured_&flag)){
                check_cuda(cudaFuncSetAttribute(scan_wide_tickets_s3_ovl10<Width>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem),"configure wide s3 kernel");
                wide_configured_|=flag;
            }
            scan_wide_tickets_s3_ovl10<Width><<<blocks,384,smem>>>(
                left_.map,right_.map,m,n,k,pitch,first/16,job,hits,target,capacity,first_col/Width,tile_swizzle_setting(),b_prefetch_setting());
            check_cuda(cudaGetLastError(),"launch wide s3 kernel");
        }else if(eff==43||eff==44||eff==45){
            constexpr int tr_1k=(Width==96)?8192:0;
            const int smem=3*stage_bytes+ep_smem+tr_1k;
            auto launch_s3zb=[&](auto fn,unsigned flag){
                if(!(wide_configured_&flag)){
                    check_cuda(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,smem),"configure wide s3-zb kernel");
                    wide_configured_|=flag;
                }
                fn<<<blocks,384,smem>>>(
                    left_.map,right_.map,m,n,k,pitch,first/16,job,hits,target,capacity,first_col/Width,tile_swizzle_setting(),b_prefetch_setting());
            };
            if(eff==43)      launch_s3zb(scan_wide_tickets_s3_zb_ovl10<Width,0>, (Width==48)?4u:8u);
            else if(eff==44) launch_s3zb(scan_wide_tickets_s3_zb_ovl10<Width,1>, (Width==48)?64u:128u);
            else             launch_s3zb(scan_wide_tickets_s3_zb_ovl10<Width,2>, (Width==48)?256u:512u);
            check_cuda(cudaGetLastError(),"launch wide s3-zb kernel");
        }else if(eff==12||eff==13||eff==14){
            constexpr int tr_1k=(Width==96)?8192:0;
            const int smem=2*stage_bytes+ep_smem+tr_1k;
            auto launch_s2zb=[&](auto fn,unsigned flag){
                if(!(wide_configured_&flag)){
                    check_cuda(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,smem),"configure wide s2-zb kernel");
                    wide_configured_|=flag;
                }
                fn<<<blocks,384,smem>>>(
                    left_.map,right_.map,m,n,k,pitch,first/16,job,hits,target,capacity,first_col/Width,tile_swizzle_setting(),b_prefetch_setting());
            };
            if(eff==12)      launch_s2zb(scan_wide_tickets_s2_zb_ovl10<Width,0>, (Width==48)?1024u:2048u);
            else if(eff==13) launch_s2zb(scan_wide_tickets_s2_zb_ovl10<Width,1>, (Width==48)?4096u:8192u);
            else             launch_s2zb(scan_wide_tickets_s2_zb_ovl10<Width,2>, (Width==48)?16384u:32768u);
            check_cuda(cudaGetLastError(),"launch wide s2-zb kernel");
        }else if(eff==15){
            const int smem=2*stage_bytes+ep_smem+16384;
            constexpr unsigned flag=(Width==48)?65536u:131072u;
            if(!(wide_configured_&flag)){
                check_cuda(cudaFuncSetAttribute(scan_wide_tickets_s2_zb_ovl10<Width,0,false>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem),"configure wide s2-zb-noovl kernel");
                wide_configured_|=flag;
            }
            scan_wide_tickets_s2_zb_ovl10<Width,0,false><<<blocks,384,smem>>>(
                left_.map,right_.map,m,n,k,pitch,first/16,job,hits,target,capacity,first_col/Width,tile_swizzle_setting(),b_prefetch_setting());
            check_cuda(cudaGetLastError(),"launch wide s2-zb-noovl kernel");
        }else if(eff==11){
            const int smem=2*stage_bytes+ep_smem+16384;
            constexpr unsigned flag=(Width==48)?16u:32u;
            if(!(wide_configured_&flag)){
                check_cuda(cudaFuncSetAttribute(scan_wide_tickets_s2_smem_ep<Width>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem),"configure wide s2 kernel");
                wide_configured_|=flag;
            }
            scan_wide_tickets_s2_smem_ep<Width><<<blocks,384,smem>>>(
                left_.map,right_.map,m,n,k,pitch,first/16,job,hits,target,capacity,first_col/Width,tile_swizzle_setting(),b_prefetch_setting());
            check_cuda(cudaGetLastError(),"launch wide s2 kernel");
        }else{
            constexpr unsigned flag=Width==48?16u:32u;
            if(!(reg_configured_&flag)){
                check_cuda(cudaFuncSetAttribute(scan_wide_tickets<128,256,1,2,true,2,Width,2>,cudaFuncAttributeMaxDynamicSharedMemorySize,stages*stage_bytes),"configure wide reference kernel");
                reg_configured_|=flag;
            }
            scan_wide_tickets<128,256,1,2,true,2,Width,2><<<dim3(m/tile_m,n/tile_n),256,stages*stage_bytes>>>(
                left_.map,right_.map,out,m,n,k,pitch,b,first/16,job,hits,target,capacity,materialize,first_col/Width);
            check_cuda(cudaGetLastError(),"launch wide reference kernel");
        }
        ++calls_;++paired_k32_calls_;paired_k32_group_=2;
    }
    template<int Width>void wide_l2b(Byte* a_ring,const Byte* b_panel,int k,int panel_n,int grid_sms,
                              const L2bArgs& la,int first_col,int full_fold_cols,
                              const pearl_ticket::Job& job,pearl_ticket::Hit* hits,pearl_ticket::Count* target,size_t capacity){
        if constexpr (Width == 112) {
            if(grid_!=1||panel_n%224||first_col%112||(la.gm_step*la.gn)%grid_sms||la.ring_slots!=1)
                throw std::invalid_argument("invalid fused L2-B 256x224 grid geometry");
            if(!analytic_fast::lds128_mode_enabled())
                throw std::invalid_argument("fused L2-B 256x224 requires PEARL_SMEM_LOAD=lds128");
            const int eff=resolve_wide_kernel(wide_kernel_setting(),k);
            const bool use_ea=(la.ea_table != nullptr);
            const bool use_pdl=w8_pdl_setting();
            const bool want_s3=(eff==43 || eff==45);
            auto launch_w8=[&](auto fn, int stages_w8, std::uint64_t bit, bool pdl){
                const int smem=stages_w8*(256+224)*bk;
                if(!(lds128_configured_&bit)){
                    check_cuda(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,smem),"configure l2b w8 256x224");
                    lds128_configured_|=bit;
                }
                if(la.tiles_per_sm > 32) throw std::invalid_argument("fused L2-B 256x224 supports at most 32 tiles/SM");
                const int strip_trows=la.gm_step*16;
                const int panel_tcols=la.gn*2;
                const int strip_tickets=strip_trows*panel_tcols;
                const int hash_grid=std::min(grid_sms*4,(strip_tickets+127)/128);
                const size_t strip_fold_words=size_t(strip_tickets)*16u;
                Word* fold_buf=la.sync_buf;
                struct W8HashStream {
                    cudaStream_t st = nullptr;
                    cudaEvent_t ev_gemm[2]{};
                    cudaEvent_t ev_hash[2]{};
                    int dev = -1;
                    void destroy() {
                        if (st) { cudaStreamDestroy(st); st = nullptr; }
                        for (int i = 0; i < 2; ++i) {
                            if (ev_gemm[i]) { cudaEventDestroy(ev_gemm[i]); ev_gemm[i] = nullptr; }
                            if (ev_hash[i]) { cudaEventDestroy(ev_hash[i]); ev_hash[i] = nullptr; }
                        }
                        dev = -1;
                    }
                    void ensure() {
                        int cur = 0; check_cuda(cudaGetDevice(&cur), "get device w8 hash stream");
                        if (st && dev == cur) return;
                        destroy();
                        cudaStream_t new_st = nullptr;
                        cudaEvent_t new_gemm[2]{}, new_hash[2]{};
                        try {
                            check_cuda(cudaStreamCreateWithFlags(&new_st, cudaStreamNonBlocking), "create w8 hash stream");
                            for (int i = 0; i < 2; ++i) {
                                check_cuda(cudaEventCreateWithFlags(&new_gemm[i], cudaEventDisableTiming), "create w8 gemm event");
                                check_cuda(cudaEventCreateWithFlags(&new_hash[i], cudaEventDisableTiming), "create w8 hash event");
                            }
                        } catch (...) {
                            if (new_st) cudaStreamDestroy(new_st);
                            for (int i = 0; i < 2; ++i) {
                                if (new_gemm[i]) cudaEventDestroy(new_gemm[i]);
                                if (new_hash[i]) cudaEventDestroy(new_hash[i]);
                            }
                            throw;
                        }
                        st = new_st;
                        for (int i = 0; i < 2; ++i) {
                            ev_gemm[i] = new_gemm[i];
                            ev_hash[i] = new_hash[i];
                        }
                        dev = cur;
                    }
                    ~W8HashStream() { destroy(); }
                };
                static W8HashStream s_w8_hs;
                s_w8_hs.ensure();
                cudaLaunchAttribute pdl_attr[1]{};
                pdl_attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
                pdl_attr[0].val.programmaticStreamSerializationAllowed = 1;
                cudaLaunchConfig_t prep_cfg{};
                prep_cfg.gridDim = dim3(unsigned(grid_sms * 4));
                prep_cfg.blockDim = dim3(256u);
                prep_cfg.dynamicSmemBytes = 0;
                prep_cfg.stream = nullptr;
                prep_cfg.attrs = pdl_attr;
                prep_cfg.numAttrs = 1;
                cudaLaunchConfig_t gemm_cfg{};
                gemm_cfg.gridDim = dim3(unsigned(grid_sms));
                gemm_cfg.blockDim = dim3(256u);
                gemm_cfg.dynamicSmemBytes = size_t(smem);
                gemm_cfg.stream = nullptr;
                gemm_cfg.attrs = pdl_attr;
                gemm_cfg.numAttrs = 1;
                for(int ps=0;ps<la.num_strips;++ps){
                    const int slot=ps&1;
                    Word* dst_fold=fold_buf+size_t(slot)*strip_fold_words;
                    const int swz_packed=(la.swz&15)|((ps&1)<<4);
                    const int ftr_strip=(la.first_row>>4)+ps*strip_trows;
                    // Wait for prior hash of this fold slot BEFORE prep_a so prep_a -> GEMM stay strictly adjacent for PDL.
                    if(ps>=2) check_cuda(cudaStreamWaitEvent(nullptr,s_w8_hs.ev_hash[slot],0),"wait w8 hash slot");
                    if(pdl){
                        if(ps==0){
                            if(use_ea) prep_a_strip_w8_lds128<true,true><<<grid_sms*4,256>>>(la,ps,k);
                            else       prep_a_strip_w8_lds128<false,true><<<grid_sms*4,256>>>(la,ps,k);
                            check_cuda(cudaGetLastError(),"launch pdl prep_a 0");
                        }else{
                            if(use_ea) check_cuda(cudaLaunchKernelEx(&prep_cfg,prep_a_strip_w8_lds128<true,true>,la,ps,k),"launch pdl prep_a");
                            else       check_cuda(cudaLaunchKernelEx(&prep_cfg,prep_a_strip_w8_lds128<false,true>,la,ps,k),"launch pdl prep_a");
                        }
                        check_cuda(cudaLaunchKernelEx(&gemm_cfg,fn,la.a_ring,b_panel,dst_fold,la.tiles_per_sm,la.gm_step,la.gn,swz_packed),"launch pdl w8 224");
                    }else{
                        if(use_ea) prep_a_strip_w8_lds128<true,false><<<grid_sms*4,256>>>(la,ps,k);
                        else       prep_a_strip_w8_lds128<false,false><<<grid_sms*4,256>>>(la,ps,k);
                        fn<<<grid_sms,256,smem>>>(
                            la.a_ring,b_panel,dst_fold,la.tiles_per_sm,la.gm_step,la.gn,swz_packed);
                    }
                    check_cuda(cudaEventRecord(s_w8_hs.ev_gemm[slot],nullptr),"record w8 gemm event");
                    check_cuda(cudaStreamWaitEvent(s_w8_hs.st,s_w8_hs.ev_gemm[slot],0),"wait w8 gemm event");
                    hash_16x112_strip<<<hash_grid,128,0,s_w8_hs.st>>>(
                        dst_fold,strip_trows,panel_tcols,ftr_strip,first_col/112,full_fold_cols,job,hits,target,capacity);
                    check_cuda(cudaEventRecord(s_w8_hs.ev_hash[slot],s_w8_hs.st),"record w8 hash event");
                }
                if(la.num_strips>0){
                    check_cuda(cudaStreamWaitEvent(nullptr,s_w8_hs.ev_hash[(la.num_strips-1)&1],0),"wait final w8 hash");
                }
            };
            if(k==2048){
                if(use_pdl) launch_w8(scan_wide_l2b_w8_224<2,32,true>,  2, 1ull<<45, true);
                else        launch_w8(scan_wide_l2b_w8_224<2,32,false>, 2, 1ull<<40, false);
            }else if(k==3840){
                if(want_s3){
                    if(use_pdl) launch_w8(scan_wide_l2b_w8_224<3,60,true>,  3, 1ull<<46, true);
                    else        launch_w8(scan_wide_l2b_w8_224<3,60,false>, 3, 1ull<<41, false);
                }else{
                    if(use_pdl) launch_w8(scan_wide_l2b_w8_224<2,60,true>,  2, 1ull<<47, true);
                    else        launch_w8(scan_wide_l2b_w8_224<2,60,false>, 2, 1ull<<42, false);
                }
            }else if(k==3072){
                if(want_s3){
                    if(use_pdl) launch_w8(scan_wide_l2b_w8_224<3,48,true>,  3, 1ull<<48, true);
                    else        launch_w8(scan_wide_l2b_w8_224<3,48,false>, 3, 1ull<<43, false);
                }else{
                    if(use_pdl) launch_w8(scan_wide_l2b_w8_224<2,48,true>,  2, 1ull<<49, true);
                    else        launch_w8(scan_wide_l2b_w8_224<2,48,false>, 2, 1ull<<44, false);
                }
            }else{
                throw std::invalid_argument("fused L2-B 256x224 supports K=2048, 3072, or 3840");
            }
            check_cuda(cudaGetLastError(),"launch l2b w8 256x224");
            ++calls_;++paired_k32_calls_;paired_k32_group_=2;
            return;
        }
        const int ring_rows=la.ring_slots*la.gm_step*tile_m;
        if(grid_!=1||panel_n%tile_n||first_col%Width||(la.gm_step*la.gn)%grid_sms||la.ring_slots<2||la.ring_slots>4)
            throw std::invalid_argument("invalid fused L2-B grid geometry");
        const int eff=resolve_wide_kernel(wide_kernel_setting(),k);
        if(eff!=43 && eff!=45 && eff!=11 && eff!=12 && eff!=13 && eff!=14) throw std::invalid_argument("fused L2-B requires s3-zb(-bo), s2, or s2-zb(-snk/-bo) kernel");
        constexpr int ep_smem=(Width==48)?8192:4096;
        const int n_tiles=la.num_strips*((la.gm_step*la.gn)/grid_sms);
        if(analytic_fast::lds128_mode_enabled()){
            if constexpr (Width != 96) throw std::invalid_argument("fused L2-B lds128 requires w=96");
            else {
                const int hint=analytic_fast::tma_hint_setting();
                const bool use_ea=(la.ea_table != nullptr);
                const bool use_2d=analytic_fast::tma_2d_enabled();
                if(use_2d){
                    static const Driver api;
                    int box_w=128,y_shift=0;
                    if(const char* bw=std::getenv("PEARL_TMA_2D_BOXW"); bw&&*bw){
                        if(!std::strcmp(bw,"256")){box_w=256;y_shift=1;}
                        else if(!std::strcmp(bw,"1024")){box_w=1024;y_shift=3;}
                        else if(std::strcmp(bw,"128"))throw std::invalid_argument("PEARL_TMA_2D_BOXW must be 128, 256, or 1024");
                    }
                    const int hint_packed=(hint&0xf)|(y_shift<<4);
                    left_f128_.bind_frag128(api,a_ring,la.ring_slots*la.gm_step,k/bk,128,box_w);
                    right_f128_.bind_frag128(api,b_panel,la.gn,k/bk,96,box_w);
                    if(eff==43 || eff==45){
                        const int smem=3*stage_bytes+ep_smem+8192;
                        auto launch3_2d=[&](auto fn,std::uint64_t bit){
                            if(!(lds128_configured_&bit)){
                                check_cuda(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,smem),"configure l2b s3-zb lds128 2d");
                                lds128_configured_|=bit;
                            }
                            fn<<<grid_sms,384,smem>>>(
                                left_f128_.map,right_f128_.map,k,full_fold_cols,first_col/Width,job,hits,target,capacity,n_tiles,la,hint_packed);
                        };
                        if(use_ea){
                            if(eff==45) launch3_2d(scan_wide_l2b_s3_zb_lds128_2d<96,true,2>,  1ull<<24);
                            else        launch3_2d(scan_wide_l2b_s3_zb_lds128_2d<96,true,0>,  1ull<<25);
                        }else{
                            if(eff==45) launch3_2d(scan_wide_l2b_s3_zb_lds128_2d<96,false,2>, 1ull<<26);
                            else        launch3_2d(scan_wide_l2b_s3_zb_lds128_2d<96,false,0>, 1ull<<27);
                        }
                        check_cuda(cudaGetLastError(),"launch l2b s3-zb lds128 2d");
                    }else{
                        const int smem=2*stage_bytes+ep_smem+16384;
                        auto launch2_2d=[&](auto fn,std::uint64_t bit){
                            if(!(lds128_configured_&bit)){
                                check_cuda(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,smem),"configure l2b s2-zb lds128 2d");
                                lds128_configured_|=bit;
                            }
                            fn<<<grid_sms,384,smem>>>(
                                left_f128_.map,right_f128_.map,k,full_fold_cols,first_col/Width,job,hits,target,capacity,n_tiles,la,hint_packed);
                        };
                        if(use_ea){
                            if(eff==14) launch2_2d(scan_wide_l2b_s2_zb_lds128_2d<96,true,2>,  1ull<<28);
                            else        launch2_2d(scan_wide_l2b_s2_zb_lds128_2d<96,true,0>,  1ull<<29);
                        }else{
                            if(eff==14) launch2_2d(scan_wide_l2b_s2_zb_lds128_2d<96,false,2>, 1ull<<30);
                            else        launch2_2d(scan_wide_l2b_s2_zb_lds128_2d<96,false,0>, 1ull<<31);
                        }
                        check_cuda(cudaGetLastError(),"launch l2b s2-zb lds128 2d");
                    }
                }else if(eff==43 || eff==45){
                    const int smem=3*stage_bytes+ep_smem+8192;
                    auto launch3=[&](auto fn,std::uint64_t bit){
                        if(!(lds128_configured_&bit)){
                            check_cuda(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,smem),"configure l2b s3-zb lds128");
                            lds128_configured_|=bit;
                        }
                        fn<<<grid_sms,384,smem>>>(
                            b_panel,k,full_fold_cols,first_col/Width,job,hits,target,capacity,n_tiles,la,hint);
                    };
                    if(use_ea){
                        if(eff==45) launch3(scan_wide_l2b_s3_zb_lds128<96,true,2>,  4096ull);
                        else        launch3(scan_wide_l2b_s3_zb_lds128<96,true,0>,  8192ull);
                    }else{
                        if(eff==45) launch3(scan_wide_l2b_s3_zb_lds128<96,false,2>, 1ull<<32);
                        else        launch3(scan_wide_l2b_s3_zb_lds128<96,false,0>, 1ull<<33);
                    }
                    check_cuda(cudaGetLastError(),"launch l2b s3-zb lds128");
                }else{
                    const int smem=2*stage_bytes+ep_smem+16384;
                    auto launch2=[&](auto fn,std::uint64_t bit){
                        if(!(lds128_configured_&bit)){
                            check_cuda(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,smem),"configure l2b s2-zb lds128");
                            lds128_configured_|=bit;
                        }
                        fn<<<grid_sms,384,smem>>>(
                            b_panel,k,full_fold_cols,first_col/Width,job,hits,target,capacity,n_tiles,la,hint);
                    };
                    if(use_ea){
                        if(eff==14) launch2(scan_wide_l2b_s2_zb_lds128<96,true,2>,  16384ull);
                        else        launch2(scan_wide_l2b_s2_zb_lds128<96,true,0>,  32768ull);
                    }else{
                        if(eff==14) launch2(scan_wide_l2b_s2_zb_lds128<96,false,2>, 1ull<<34);
                        else        launch2(scan_wide_l2b_s2_zb_lds128<96,false,0>, 1ull<<35);
                    }
                    check_cuda(cudaGetLastError(),"launch l2b s2-zb lds128");
                }
                ++calls_;++paired_k32_calls_;paired_k32_group_=2;
                return;
            }
        }
        static const Driver api;
        left_.bind(api,a_ring,ring_rows,k,tile_m,128);
        right_.bind(api,b_panel,panel_n,k,tile_n,256);
        const char* cs=std::getenv("PEARL_L2B_COAL");
        const bool coal=(cs && (!std::strcmp(cs,"1") || !std::strcmp(cs,"on") || !std::strcmp(cs,"true")));
        if (eff == 12 || eff == 13 || eff == 14) {
            if constexpr (Width != 96) throw std::invalid_argument("fused L2-B s2-zb requires w=96");
            else {
                const int smem=2*stage_bytes+ep_smem+8192;
                auto launch2z=[&](auto fn,unsigned bit){
                    if(!(l2b_configured_&bit)){
                        check_cuda(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,smem),"configure l2b s2-zb");
                        l2b_configured_|=bit;
                    }
                    fn<<<grid_sms,384,smem>>>(
                        left_.map,right_.map,k,full_fold_cols,first_col/Width,job,hits,target,capacity,n_tiles,la);
                };
                if (la.ea_table == nullptr) throw std::invalid_argument("fused L2-B s2-zb requires PEARL_L2B_CACHE_EA=1");
                if (eff == 12) {
                    if (coal) launch2z(scan_wide_l2b_s2_zb<96,true,true,0>,  64u);
                    else      launch2z(scan_wide_l2b_s2_zb<96,true,false,0>, 128u);
                } else if (eff == 13) {
                    if (coal) launch2z(scan_wide_l2b_s2_zb<96,true,true,1>,  256u);
                    else      launch2z(scan_wide_l2b_s2_zb<96,true,false,1>, 512u);
                } else {
                    if (coal) launch2z(scan_wide_l2b_s2_zb<96,true,true,2>,  1024u);
                    else      launch2z(scan_wide_l2b_s2_zb<96,true,false,2>, 2048u);
                }
                check_cuda(cudaGetLastError(),"launch l2b s2-zb");
                ++calls_;++paired_k32_calls_;paired_k32_group_=2;
                return;
            }
        }
        if (eff == 11) {
            if constexpr (Width != 96) throw std::invalid_argument("fused L2-B s2 requires w=96");
            else {
                const int smem=2*stage_bytes+ep_smem+16384;
                auto launch2=[&](auto fn,unsigned bit){
                    if(!(l2b_configured_&bit)){
                        check_cuda(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,smem),"configure l2b s2");
                        l2b_configured_|=bit;
                    }
                    fn<<<grid_sms,384,smem>>>(
                        left_.map,right_.map,k,full_fold_cols,first_col/Width,job,hits,target,capacity,n_tiles,la);
                };
                if (la.ea_table != nullptr) {
                    if (coal) launch2(scan_wide_l2b_s2<96,true,true>, 16u);
                    else      launch2(scan_wide_l2b_s2<96,true,false>, 32u);
                } else {
                    throw std::invalid_argument("fused L2-B s2 requires PEARL_L2B_CACHE_EA=1");
                }
                check_cuda(cudaGetLastError(),"launch l2b s2");
                ++calls_;++paired_k32_calls_;paired_k32_group_=2;
                return;
            }
        }
        constexpr int tr_1k=(Width==96)?8192:0;
        const int smem=3*stage_bytes+ep_smem+tr_1k;
        auto launch=[&](auto fn,unsigned bit){
            if(!(l2b_configured_&bit)){
                check_cuda(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,smem),"configure l2b s3-zb");
                l2b_configured_|=bit;
            }
            fn<<<grid_sms,384,smem>>>(
                left_.map,right_.map,k,full_fold_cols,first_col/Width,job,hits,target,capacity,n_tiles,la);
        };
        if constexpr (Width == 48) {
            launch(scan_wide_l2b_s3_zb<48,false,false>, 1u);
        } else if (la.ea_table != nullptr) {
            if (coal) launch(scan_wide_l2b_s3_zb<96,true,true>, 8u);
            else      launch(scan_wide_l2b_s3_zb<96,true,false>, 4u);
        } else {
            launch(scan_wide_l2b_s3_zb<96,false,false>, 2u);
        }
        check_cuda(cudaGetLastError(),"launch l2b s3-zb");
        ++calls_;++paired_k32_calls_;paired_k32_group_=2;
    }
    template<bool Late>void reg(const Byte* a,const Byte* b,Word* out,int k,int m,int n,int first,bool materialize,
                              const pearl_ticket::Job& job,pearl_ticket::Hit* hits,pearl_ticket::Count* target,size_t capacity){
        if(grid_!=1||m%tile_m||n%tile_n||first%16)throw std::invalid_argument("invalid register ticket region");
        static const Driver api;
        if constexpr(Late){
            const int mode=paired_k32_setting();
            if(mode==1){
                constexpr unsigned mask=4u;
                if(!(reg_configured_&mask)){
                    check_cuda(cudaFuncSetAttribute(scan_paired_k32<128,256,1,2,true,1>,cudaFuncAttributeMaxDynamicSharedMemorySize,stages*stage_bytes),"configure paired K32 kernel");
                    reg_configured_|=mask;
                }
                left_.bind(api,a,m,k,tile_m,128);right_.bind(api,b,n,k,tile_n,256);
                scan_paired_k32<128,256,1,2,true,1><<<dim3(m/tile_m,n/tile_n),256,stages*stage_bytes>>>(
                   left_.map,right_.map,out,m,n,k,n/32,b,first/16,job,hits,target,capacity,materialize);
                check_cuda(cudaGetLastError(),"launch paired K32");++calls_;++paired_k32_calls_;paired_k32_group_=1;return;
            }
            if(mode==2){
                constexpr unsigned mask=8u;
                if(!(reg_configured_&mask)){
                    check_cuda(cudaFuncSetAttribute(scan_paired_k32<128,256,1,2,true,2>,cudaFuncAttributeMaxDynamicSharedMemorySize,stages*stage_bytes),"configure paired K32 kernel");
                    reg_configured_|=mask;
                }
                left_.bind(api,a,m,k,tile_m,128);right_.bind(api,b,n,k,tile_n,256);
                scan_paired_k32<128,256,1,2,true,2><<<dim3(m/tile_m,n/tile_n),256,stages*stage_bytes>>>(
                   left_.map,right_.map,out,m,n,k,n/32,b,first/16,job,hits,target,capacity,materialize);
                check_cuda(cudaGetLastError(),"launch paired K32");++calls_;++paired_k32_calls_;paired_k32_group_=2;return;
            }
        }
        constexpr unsigned flag=Late?2u:1u;
        if(!(reg_configured_&flag)){
            check_cuda(cudaFuncSetAttribute(scan_register_tickets<128,256,1,2,Late>,cudaFuncAttributeMaxDynamicSharedMemorySize,stages*stage_bytes),"configure register ticket grid");
            reg_configured_|=flag;
        }
        left_.bind(api,a,m,k,tile_m,128);right_.bind(api,b,n,k,tile_n,256);
        scan_register_tickets<128,256,1,2,Late><<<dim3(m/tile_m,n/tile_n),256,stages*stage_bytes>>>(left_.map,right_.map,
            out,m,n,k,n/32,b,first/16,job,hits,target,capacity,materialize);
        check_cuda(cudaGetLastError(),"launch register ticket grid");++calls_;
    }
    template<int L,int W,int Fold=0> void run(const Byte* a,const Byte* b,Word* output,int k,int m,int width,int ld,cudaStream_t stream){
        if(!a||!b||!output||!pearl_geometry::supported_scan_depth(k))throw std::invalid_argument("unsupported fused stream input");
        static const Driver api;
        if(!k_){
            if(!grid_)check_cuda(cudaFuncSetAttribute(scan_window<L,W,0,Fold>,cudaFuncAttributeMaxDynamicSharedMemorySize,stages*stage_bytes),"configure stock grid");
            else if(grid_==1 && pair_columns_)check_cuda(cudaFuncSetAttribute(scan_window<L,W,1,Fold,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,stages*stage_bytes),"configure paired columns");
            else if(grid_==1)check_cuda(cudaFuncSetAttribute(scan_window<L,W,1,Fold>,cudaFuncAttributeMaxDynamicSharedMemorySize,stages*stage_bytes),"configure column grid");
            else check_cuda(cudaFuncSetAttribute(scan_window<L,W,2,Fold>,cudaFuncAttributeMaxDynamicSharedMemorySize,stages*stage_bytes),"configure N-group grid");
            k_=k;
        }else if(k!=k_)throw std::logic_error("fused stream plan reused for a different job depth");
        left_.bind(api,a,m,k,tile_m,L?L:k);
        const int gm=m/tile_m,gn=(width+tile_n-1)/tile_n;
        if(!grid_||grid_==1){
            right_.bind(api,b,width,k,tile_n,W?W:k);
            if(!grid_)scan_window<L,W,0,Fold><<<gm*gn,256,stages*stage_bytes,stream>>>(left_.map,right_.map,output,m,width,k,ld,b);
            else if(pair_columns_)scan_window<L,W,1,Fold,true><<<dim3(gm,gn),256,stages*stage_bytes,stream>>>(left_.map,right_.map,output,m,width,k,ld,b);
            else scan_window<L,W,1,Fold><<<dim3(gm,gn),256,stages*stage_bytes,stream>>>(left_.map,right_.map,output,m,width,k,ld,b);
            check_cuda(cudaGetLastError(),"launch full B reuse grid");++calls_;
        }else{
            if(width%tile_n)throw std::invalid_argument("N groups require a complete set of body columns");
            const int cols=gn/grid_*grid_;
            auto issue=[&](int first,int count,int band,Descriptor& descriptor){
                if(!count)return;
                const int n=count*tile_n;
                const Byte* bp=b+size_t(first)*tile_n*k;
                Word* dest=output+size_t(first)*(tile_n/32)*16;
                descriptor.bind(api,bp,n,k,tile_n,W?W:k);
                scan_window<L,W,2,Fold><<<dim3(gm*band,count/band),256,stages*stage_bytes,stream>>>(left_.map,descriptor.map,dest,m,n,k,ld,bp);
                check_cuda(cudaGetLastError(),"launch bounded B reuse grid");++calls_;
            };
            issue(0,cols,grid_,right_);issue(cols,gn-cols,gn-cols,tail_right_);
        }
    }
};
}
