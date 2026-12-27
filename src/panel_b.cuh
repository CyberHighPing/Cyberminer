#pragma once
#include "job_generator.cuh"
#include "proof_checkpoints.hpp"
#ifdef __CUDACC__
#include "prep_inputs.cuh"
#include "analytic_fast.cuh"
#ifdef PEARL_SCAN_INPUTS
#include "leaf13_input.cuh"
#endif
#endif
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace pearl_panel_b {
using pearl_jobgen::Digest;
using pearl_jobgen::Plan;
using pearl_jobgen::Roots;
using pearl_jobgen::Size;
using pearl_jobgen::Word;
using Byte=std::uint8_t;
constexpr Size chunk=1024,panel_limit=48ull<<20,ceiling=7168ull<<20;
enum class Mode{Automatic,Whole,Panel};
inline Mode selected(){
    const char* v=std::getenv("PEARL_B_COMMIT");
    if(!v || !*v || !std::strcmp(v,"auto"))return Mode::Automatic;
    if(!std::strcmp(v,"whole"))return Mode::Whole;
    if(!std::strcmp(v,"panel"))return Mode::Panel;
    throw std::invalid_argument("PEARL_B_COMMIT must be auto, whole or panel");
}
inline bool enabled(Mode mode,Size whole_bytes){return mode==Mode::Panel || (mode==Mode::Automatic && whole_bytes>ceiling);}
inline Size panel_capacity(const Plan& p) {
    if (!p.k || !p.value_bytes) throw std::invalid_argument("empty panel operand");
    if (p.value_bytes <= panel_limit) return p.value_bytes;
    // Interior boundaries must start both a source row and a 1024-byte Merkle leaf.
    // K is 32-bit, so this least common multiple fits in Size.
    const Size unit = std::lcm(Size(p.k), chunk);
    if (unit > panel_limit) throw std::invalid_argument("aligned panel unit exceeds the panel limit");
    return panel_limit - panel_limit % unit;
}
inline Size cv_offset(const Plan& p){return (panel_capacity(p)+31u)&~Size(31);}
inline Size storage(const Plan& p){
#ifdef __CUDACC__
    if(analytic_fast::can_fast_commit_plan(p)) return analytic_fast::fast_commit_scratch_bytes(p);
#endif
    const Size head=cv_offset(p);if(p.scratch_bytes>std::numeric_limits<Size>::max()-head)throw std::overflow_error("panel Merkle workspace overflow");
    return head+p.scratch_bytes;
}

#ifdef __CUDACC__
#define PANEL_INLINE __host__ __device__ __forceinline__
#else
#define PANEL_INLINE inline
#endif
// Raw addressing is relative to this panel. The keyed compression counter,
// both terminal flags and all sixteen blocks have the original global meaning.
PANEL_INLINE Digest value_leaf(const Byte* panel,Size local_bytes,Size local_leaf,Size global_leaf,const Digest& key,bool single){
    Digest state=key;
    for(unsigned block=0;block<16;++block){
        Word msg[16];pearl_jobgen::load_plane_block<false>(panel,local_leaf*chunk+block*64,local_bytes,msg);
        Word flags=16u|(block==0?1u:0u)|(block==15?(2u|(single?8u:0u)):0u);
        pearl_jobgen::detail::compress<false>(state.words,msg,global_leaf,64,flags,state.words);
    }
    return state;
}
#undef PANEL_INLINE

#ifdef __CUDACC__
namespace detail=pearl_jobgen::detail;
static __global__ void value_leaves_kernel(const Byte* raw,Size size,Size count,Size first,Digest key,bool single,Digest* global){
    const Size step=Size(gridDim.x)*blockDim.x;
    for(Size i=Size(blockIdx.x)*blockDim.x+threadIdx.x;i<count;i+=step)global[first+i]=value_leaf(raw,size,i,first+i,key,single);
}
inline cudaError_t generate_bytes(Byte* raw,Size capacity,Size size,Size first_byte,const Digest& seed,cudaStream_t stream,pearl_jobgen::Side side=pearl_jobgen::Side::B){
    if(!raw || !size || size>capacity || first_byte%32)return cudaErrorInvalidValue;
    detail::generate_kernel<<<detail::blocks(1+(size-1)/32),detail::threads,0,stream>>>(raw,size,side,seed,first_byte/32);
    return cudaGetLastError();
}
inline cudaError_t value_leaves(Byte* panel,Size capacity,const Plan& p,const Digest& seed,const Digest& key,Digest* global,cudaStream_t stream,prep_inputs::Row* row_params=nullptr,Word* invalid=nullptr,pearl_jobgen::Side side=pearl_jobgen::Side::B){
    if(!pearl_jobgen::valid_plan(p) || !global || !panel || capacity<panel_capacity(p))return cudaErrorInvalidValue;
    const Size panel_bytes=panel_capacity(p);
    if(row_params&&(!invalid||p.k%32||panel_bytes%p.k))return cudaErrorInvalidValue;
    for(Size start=0;start<p.value_bytes;){
        const Size used=std::min(panel_bytes,p.value_bytes-start),count=1+(used-1)/chunk;
        auto err=row_params?prep_inputs::generate_and_measure(panel,capacity,p,side,seed,start/p.k,used/p.k,row_params+start/p.k,invalid,stream):
            generate_bytes(panel,capacity,used,start,seed,stream,side);if(err!=cudaSuccess)return err;
        value_leaves_kernel<<<detail::blocks(count),detail::threads,0,stream>>>(panel,used,count,start/chunk,key,p.value_chunks==1,global);
        err=cudaGetLastError();if(err!=cudaSuccess)return err;start+=used;
    }
    return cudaSuccess;
}
inline cudaError_t commit(Byte* arena,Size capacity,const Plan& p,const Digest& seed,const Digest& key,Roots& host,cudaStream_t stream,prep_inputs::Row* row_params=nullptr,Word* invalid=nullptr,bool inline_leaves=false,pearl_jobgen::Side side=pearl_jobgen::Side::B,proof_checkpoints::Planes* cuts=nullptr,Byte* raw_output=nullptr){
    if(!pearl_jobgen::valid_plan(p) || !arena || capacity<storage(p))return cudaErrorInvalidValue;
    const bool compact=analytic_fast::can_fast_commit_plan(p);
    Digest* level=nullptr; Digest* next=nullptr; Roots* roots=nullptr;
    if(compact){
        const Size l6=p.value_chunks/64;
        level=reinterpret_cast<Digest*>((reinterpret_cast<uintptr_t>(arena)+31u)&~uintptr_t(31));
        next=level+l6;
        roots=reinterpret_cast<Roots*>(next+(l6+1)/2+4);
    }else{
        level=reinterpret_cast<Digest*>(arena+cv_offset(p));next=level+p.value_chunks;
        roots=pearl_jobgen::device_roots(level,p);
    }
    cudaError_t err;
    auto count=p.value_chunks;
    if(analytic_fast::try_launch_value_leaves_l6(p,side,seed,key,level,row_params,invalid,stream,err)){
        if(err!=cudaSuccess)return err;
        count=p.value_chunks/64;
    }else if(compact){
        return cudaErrorInvalidValue;
    }else if(!inline_leaves || (p.k % 1024u) != 0u)err=value_leaves(arena,panel_capacity(p),p,seed,key,level,stream,row_params,invalid,side);
#ifdef PEARL_SCAN_INPUTS
    else if(raw_output && side==pearl_jobgen::Side::A && p.k==16384){
        const auto prefix=pearl_jobgen::raw_prefix(seed,side);
        prep_inputs::direct_b_leaves_kernel<16,pearl_jobgen::Side::A,true>
            <<<unsigned((p.value_chunks+127)/128),128,0,stream>>>(p.value_chunks,seed,prefix,key,level,row_params,invalid,raw_output);
        err=cudaGetLastError();
    } else if(leaf13::enabled(p.k)){
        if(side==pearl_jobgen::Side::A)
            err=leaf13::run<pearl_jobgen::Side::A>(p,seed,key,level,row_params,invalid,stream);
        else
            err=leaf13::run<pearl_jobgen::Side::B>(p,seed,key,level,row_params,invalid,stream);
    }
#endif
    else if(side==pearl_jobgen::Side::A)err=prep_inputs::direct_b_leaves<pearl_jobgen::Side::A>(p,seed,key,level,row_params,invalid,stream);
    else err=prep_inputs::direct_b_leaves<pearl_jobgen::Side::B>(p,seed,key,level,row_params,invalid,stream);if(err!=cudaSuccess)return err;
    const unsigned slot=side==pearl_jobgen::Side::A?0:1;
    if(cuts) {
        (*cuts)[slot].prepare(p.value_chunks);
        (*cuts)[slot+2].prepare(p.scale_chunks);
    }
    Digest* from=level;Digest* to=next;
    auto save_cut=[&]() {
        if(!cuts || count!=(*cuts)[slot].nodes.size())return cudaSuccess;
        return cudaMemcpyAsync((*cuts)[slot].nodes.data(),from,count*sizeof(Digest),cudaMemcpyDeviceToHost,stream);
    };
    const Size val_cut_count = cuts ? (*cuts)[slot].nodes.size() : 0;
    bool root_written = false;
    err=save_cut();if(err!=cudaSuccess)return err;
    while(count>1){
        if(count<=1024 && (!cuts || count < val_cut_count)){
            analytic_fast::fold_top_parents_kernel<<<1,512,0,stream>>>(from,unsigned(count),key,&roots->values);
            err=cudaGetLastError();if(err!=cudaSuccess)return err;
            root_written=true;
            break;
        }
        const Size n=(count+1)/2;
        detail::parents_kernel<<<detail::blocks(n),detail::threads,0,stream>>>(from,count,key,to);
        err=cudaGetLastError();if(err!=cudaSuccess)return err;std::swap(from,to);count=n;
        err=save_cut();if(err!=cudaSuccess)return err;
    }
    if(!root_written){
        err=cudaMemcpyAsync(&roots->values,from,sizeof(Digest),cudaMemcpyDeviceToDevice,stream);if(err!=cudaSuccess)return err;
    }
    // v0.9.0 Scale-Tree 4-entry LRU cache (scales are constant 1.0 BF16, independent of seed!).
    struct ScaleCacheEntry {
        Digest key{};
        Size chunks = 0;
        bool has_cut = false;
        Digest root{};
        std::vector<Digest> cut;
        std::uint64_t stamp = 0;
    };
    static ScaleCacheEntry s_scale_cache[4];
    static std::uint64_t s_scale_stamp = 0;
    const bool want_cut = (cuts != nullptr && (*cuts)[slot+2].nodes.size() > 0);
    int hit_idx = -1;
    if (analytic_fast::can_fast_commit_plan(p)) {
        for (int ci = 0; ci < 4; ++ci) {
            if (s_scale_cache[ci].chunks == p.scale_chunks &&
                std::memcmp(&s_scale_cache[ci].key, &key, sizeof(Digest)) == 0 &&
                (!want_cut || (s_scale_cache[ci].has_cut && s_scale_cache[ci].cut.size() == (*cuts)[slot+2].nodes.size()))) {
                hit_idx = ci;
                break;
            }
        }
    }
    if (hit_idx >= 0) {
        s_scale_cache[hit_idx].stamp = ++s_scale_stamp;
        err = cudaMemcpyAsync(&roots->scales, &s_scale_cache[hit_idx].root, sizeof(Digest), cudaMemcpyHostToDevice, stream);
        if (err == cudaSuccess && want_cut) {
            std::memcpy((*cuts)[slot+2].nodes.data(), s_scale_cache[hit_idx].cut.data(), s_scale_cache[hit_idx].cut.size() * sizeof(Digest));
        }
    } else {
        if(!analytic_fast::try_launch_scale_tree_l6(p,key,level,next,&roots->scales,stream,
                                                    cuts?(*cuts)[slot+2].nodes.data():nullptr,cuts?(*cuts)[slot+2].nodes.size():0,err)){
            err=detail::tree<true>(nullptr,p.scale_bytes,p.scale_chunks,key,level,next,&roots->scales,stream,
                                  cuts?(*cuts)[slot+2].nodes.data():nullptr,cuts?(*cuts)[slot+2].nodes.size():0);
        }
        if (err == cudaSuccess && analytic_fast::can_fast_commit_plan(p)) {
            int vict = 0;
            for (int ci = 1; ci < 4; ++ci) if (s_scale_cache[ci].stamp < s_scale_cache[vict].stamp) vict = ci;
            Digest tmp_root{};
            err = cudaMemcpyAsync(&tmp_root, &roots->scales, sizeof(Digest), cudaMemcpyDeviceToHost, stream);
            if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
            if (err == cudaSuccess) {
                s_scale_cache[vict].root = tmp_root;
                s_scale_cache[vict].key = key;
                s_scale_cache[vict].chunks = p.scale_chunks;
                s_scale_cache[vict].has_cut = want_cut;
                if (want_cut) s_scale_cache[vict].cut = (*cuts)[slot+2].nodes;
                else s_scale_cache[vict].cut.clear();
                s_scale_cache[vict].stamp = ++s_scale_stamp;
            }
        }
    }
    if(err!=cudaSuccess)return err;
    detail::operand_kernel<<<1,1,0,stream>>>(roots,key);err=cudaGetLastError();if(err!=cudaSuccess)return err;
    err=cudaMemcpyAsync(&host,roots,sizeof(Roots),cudaMemcpyDeviceToHost,stream);
    return err==cudaSuccess?cudaStreamSynchronize(stream):err;
}
#endif
} // namespace pearl_panel_b
