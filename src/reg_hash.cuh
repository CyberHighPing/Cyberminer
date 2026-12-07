#pragma once

namespace reg_ticket {
using Word=pearl_ticket::Word;

// Transpose one register-number bit against a physical lane bit. The four
// participating row groups are marked by lane bits 4 and 1 in the paired fold.
__device__ __forceinline__ void exchange(Word& lo,Word& hi,int lane,int bit){
    const bool upper=(lane&bit)!=0;
    Word sent=upper?lo:hi;
    Word other=__shfl_xor_sync(0xffffffffu,sent,bit);
    if(upper)lo=other;else hi=other;
}

template<unsigned R,unsigned Offset>
__device__ __forceinline__ Word message(const Word (&m)[16],int column){
    using pearl_ticket::detail::at;
    const Word lo=column&1?m[at(R,Offset+2)]:m[at(R,Offset)];
    const Word hi=column&1?m[at(R,Offset+6)]:m[at(R,Offset+4)];
    return column&2?hi:lo;
}

template<unsigned R>
__device__ __forceinline__ void round(const Word (&m)[16],int col,int base,unsigned live,
                                       Word& a,Word& b,Word& c,Word& d){
    pearl_ticket::detail::mix(a,b,c,d,message<R,0>(m,col),message<R,1>(m,col));
    b=__shfl_sync(live,b,base+4*((col+1)&3));
    c=__shfl_sync(live,c,base+4*((col+2)&3));
    d=__shfl_sync(live,d,base+4*((col+3)&3));
    pearl_ticket::detail::mix(a,b,c,d,message<R,8>(m,col),message<R,9>(m,col));
    b=__shfl_sync(live,b,base+4*((col+3)&3));
    c=__shfl_sync(live,c,base+4*((col+2)&3));
    d=__shfl_sync(live,d,base+4*((col+1)&3));
}

__device__ __forceinline__ void submit(Word w0,Word w1,Word w2,int start,int warp_row0,int warp_col0,int pitch,
        const pearl_ticket::Job& job,pearl_ticket::Hit* hits,pearl_ticket::Count* counts,size_t capacity){
    const int lane=threadIdx.x&31;
    Word q[4]={w0,w1,w2,0};
    exchange(q[0],q[1],lane,16);exchange(q[2],q[3],lane,16);
    exchange(q[0],q[2],lane,2);exchange(q[1],q[3],lane,2);
    const int ordinal=((lane>>4)&1)+(lane&2);
    if(ordinal==3)return;
    const int col=(lane>>2)&3,base=lane&~12;
    const unsigned group=0x1111u<<base;
    Word m[16];
#pragma unroll
    for(int block=0;block<4;++block){
#pragma unroll
        for(int c=0;c<4;++c)m[4*block+c]=__shfl_sync(group,q[block],base+4*c);
    }
    const Word iv_lo=col&1?0xbb67ae85u:0x6a09e667u;
    const Word iv_hi=col&1?0xa54ff53au:0x3c6ef372u;
    Word a=job.key[col],b=job.key[4+col],c=col&2?iv_hi:iv_lo,d=col==2?64u:col==3?27u:0u;
    round<0>(m,col,base,group,a,b,c,d);round<1>(m,col,base,group,a,b,c,d);
    round<2>(m,col,base,group,a,b,c,d);round<3>(m,col,base,group,a,b,c,d);
    round<4>(m,col,base,group,a,b,c,d);round<5>(m,col,base,group,a,b,c,d);
    round<6>(m,col,base,group,a,b,c,d);
    const Word low=a^c,high=b^d;
    const Word most=__shfl_sync(group,high,base+12);
    if(most>job.bound[7])return;
    if(most==job.bound[7]){
        const unsigned hd=__ballot_sync(group,high!=job.bound[4+col])&group;
        const unsigned hl=__ballot_sync(group,high<job.bound[4+col])&group;
        const unsigned ld=__ballot_sync(group,low!=job.bound[col])&group;
        const unsigned ll=__ballot_sync(group,low<job.bound[col])&group;
        if(hd){if(!(hl&(1u<<(31-__clz(hd)))))return;}
        else if(ld&&!(ll&(1u<<(31-__clz(ld)))))return;
    }
    pearl_ticket::Count pos=0;if(!col)pos=atomicAdd(counts,pearl_ticket::Count(1));
    pos=__shfl_sync(group,pos,base);
    if(pos>=capacity)return;
    const int t=start+ordinal,pair=lane&1;
    const int tr=warp_row0+(t<4?t:2*(t-4)+pair);
    const int tc=warp_col0+(t<4?pair:2);
    auto& h=hits[pos];if(!col)h.tile=pearl_ticket::Index(tr)*pitch+tc;
    h.digest[col]=low;h.digest[col+4]=high;
#pragma unroll
    for(int block=0;block<4;++block)h.fold[4*block+col]=q[block];
}
template<int Columns>
__device__ __forceinline__ void submit_wide(Word (&q)[4],int warp_row0,int warp_col0,int pitch,
        const pearl_ticket::Job& job,pearl_ticket::Hit* hits,pearl_ticket::Count* counts,size_t capacity){
    const int lane=threadIdx.x&31;
    static_assert(Columns==1 || Columns==2);
    exchange(q[0],q[1],lane,16);exchange(q[2],q[3],lane,16);
    exchange(q[0],q[2],lane,2);exchange(q[1],q[3],lane,2);
    const int ordinal=((lane>>4)&1)+(lane&2);
    if(ordinal>=2*Columns)return;
    const int col=(lane>>2)&3,base=lane&~12;
    const unsigned group=0x1111u<<base;
    Word m[16];
#pragma unroll
    for(int block=0;block<4;++block){
#pragma unroll
        for(int c=0;c<4;++c)m[4*block+c]=__shfl_sync(group,q[block],base+4*c);
    }
    const Word iv_lo=col&1?0xbb67ae85u:0x6a09e667u;
    const Word iv_hi=col&1?0xa54ff53au:0x3c6ef372u;
    Word a=job.key[col],b=job.key[4+col],c=col&2?iv_hi:iv_lo,d=col==2?64u:col==3?27u:0u;
    round<0>(m,col,base,group,a,b,c,d);round<1>(m,col,base,group,a,b,c,d);
    round<2>(m,col,base,group,a,b,c,d);round<3>(m,col,base,group,a,b,c,d);
    round<4>(m,col,base,group,a,b,c,d);round<5>(m,col,base,group,a,b,c,d);
    round<6>(m,col,base,group,a,b,c,d);
    const Word low=a^c,high=b^d;
    const Word most=__shfl_sync(group,high,base+12);
    if(most>job.bound[7])return;
    if(most==job.bound[7]){
        const unsigned hd=__ballot_sync(group,high!=job.bound[4+col])&group;
        const unsigned hl=__ballot_sync(group,high<job.bound[4+col])&group;
        const unsigned ld=__ballot_sync(group,low!=job.bound[col])&group;
        const unsigned ll=__ballot_sync(group,low<job.bound[col])&group;
        if(hd){if(!(hl&(1u<<(31-__clz(hd)))))return;}
        else if(ld&&!(ll&(1u<<(31-__clz(ld)))))return;
    }
    pearl_ticket::Count pos=0;if(!col)pos=atomicAdd(counts,pearl_ticket::Count(1));
    pos=__shfl_sync(group,pos,base);
    if(pos>=capacity)return;
    const int pair=lane&1;
    const int tr=warp_row0+2*(ordinal&1)+pair;
    const int tc=warp_col0+(ordinal>>1);
    auto& h=hits[pos];if(!col)h.tile=pearl_ticket::Index(tr)*pitch+tc;
    h.digest[col]=low;h.digest[col+4]=high;
#pragma unroll
    for(int block=0;block<4;++block)h.fold[4*block+col]=q[block];
}

// De-diverged wide-ticket BLAKE3 submission: keeps all 32 lanes converged across
// all 7 BLAKE3 rounds using constant mask 0xffffffffu (eliminating 66 WARPSYNC.COLLECTIVE
// and 67 BSSY/BSYNC pairs per CTA), then gates inactive/non-winning lanes at the end.
template<int Columns>
__device__ __forceinline__ void submit_wide_fast(Word (&q)[4],int warp_row0,int warp_col0,int pitch,
        const pearl_ticket::Job& job,pearl_ticket::Hit* hits,pearl_ticket::Count* counts,size_t capacity){
    const int lane=threadIdx.x&31;
    static_assert(Columns==1 || Columns==2);
    exchange(q[0],q[1],lane,16);exchange(q[2],q[3],lane,16);
    exchange(q[0],q[2],lane,2);exchange(q[1],q[3],lane,2);
    const int ordinal=((lane>>4)&1)+(lane&2);
    const int col=(lane>>2)&3,base=lane&~12;
    Word m[16];
#pragma unroll
    for(int block=0;block<4;++block){
#pragma unroll
        for(int c=0;c<4;++c)m[4*block+c]=__shfl_sync(0xffffffffu,q[block],base+4*c);
    }
    const Word iv_lo=col&1?0xbb67ae85u:0x6a09e667u;
    const Word iv_hi=col&1?0xa54ff53au:0x3c6ef372u;
    Word a=job.key[col],b=job.key[4+col],c=col&2?iv_hi:iv_lo,d=col==2?64u:col==3?27u:0u;
    round<0>(m,col,base,0xffffffffu,a,b,c,d);round<1>(m,col,base,0xffffffffu,a,b,c,d);
    round<2>(m,col,base,0xffffffffu,a,b,c,d);round<3>(m,col,base,0xffffffffu,a,b,c,d);
    round<4>(m,col,base,0xffffffffu,a,b,c,d);round<5>(m,col,base,0xffffffffu,a,b,c,d);
    round<6>(m,col,base,0xffffffffu,a,b,c,d);
    const Word low=a^c,high=b^d;
    const Word most=__shfl_sync(0xffffffffu,high,base+12);
    if(ordinal>=2*Columns || most>job.bound[7])return;
    const unsigned group=0x1111u<<base;
    if(most==job.bound[7]){
        const unsigned hd=__ballot_sync(group,high!=job.bound[4+col])&group;
        const unsigned hl=__ballot_sync(group,high<job.bound[4+col])&group;
        const unsigned ld=__ballot_sync(group,low!=job.bound[col])&group;
        const unsigned ll=__ballot_sync(group,low<job.bound[col])&group;
        if(hd){if(!(hl&(1u<<(31-__clz(hd)))))return;}
        else if(ld&&!(ll&(1u<<(31-__clz(ld)))))return;
    }
    pearl_ticket::Count pos=0;if(!col)pos=atomicAdd(counts,pearl_ticket::Count(1));
    pos=__shfl_sync(group,pos,base);
    if(pos>=capacity)return;
    const int pair=lane&1;
    const int tr=warp_row0+2*(ordinal&1)+pair;
    const int tc=warp_col0+(ordinal>>1);
    auto& h=hits[pos];if(!col)h.tile=pearl_ticket::Index(tr)*pitch+tc;
    h.digest[col]=low;h.digest[col+4]=high;
#pragma unroll
    for(int block=0;block<4;++block)h.fold[4*block+col]=q[block];
}

// Half-height (32 rows/warp = 2 tiles of 16 rows/warp) BLAKE3 submission for 128x192 2-CTA/SM kernels.
// q[0] holds col_group 0 (rows 0..31); q[2] holds col_group 1 (when Columns==2); q[1]=q[3]=0.
template<int Columns>
__device__ __forceinline__ void submit_wide_half(Word (&q)[4],int warp_row0,int warp_col0,int pitch,
        const pearl_ticket::Job& job,pearl_ticket::Hit* hits,pearl_ticket::Count* counts,size_t capacity){
    const int lane=threadIdx.x&31;
    static_assert(Columns==1 || Columns==2);
    exchange(q[0],q[1],lane,16);exchange(q[2],q[3],lane,16);
    exchange(q[0],q[2],lane,2);exchange(q[1],q[3],lane,2);
    const int ordinal=((lane>>4)&1)+(lane&2);
    if constexpr(Columns==1){
        if(ordinal!=0)return;
    }else{
        if(ordinal&1)return;
    }
    const int col=(lane>>2)&3,base=lane&~12;
    const unsigned group=0x1111u<<base;
    Word m[16];
#pragma unroll
    for(int block=0;block<4;++block){
#pragma unroll
        for(int c=0;c<4;++c)m[4*block+c]=__shfl_sync(group,q[block],base+4*c);
    }
    const Word iv_lo=col&1?0xbb67ae85u:0x6a09e667u;
    const Word iv_hi=col&1?0xa54ff53au:0x3c6ef372u;
    Word a=job.key[col],b=job.key[4+col],c=col&2?iv_hi:iv_lo,d=col==2?64u:col==3?27u:0u;
    round<0>(m,col,base,group,a,b,c,d);round<1>(m,col,base,group,a,b,c,d);
    round<2>(m,col,base,group,a,b,c,d);round<3>(m,col,base,group,a,b,c,d);
    round<4>(m,col,base,group,a,b,c,d);round<5>(m,col,base,group,a,b,c,d);
    round<6>(m,col,base,group,a,b,c,d);
    const Word low=a^c,high=b^d;
    const Word most=__shfl_sync(group,high,base+12);
    if(most>job.bound[7])return;
    if(most==job.bound[7]){
        const unsigned hd=__ballot_sync(group,high!=job.bound[4+col])&group;
        const unsigned hl=__ballot_sync(group,high<job.bound[4+col])&group;
        const unsigned ld=__ballot_sync(group,low!=job.bound[col])&group;
        const unsigned ll=__ballot_sync(group,low<job.bound[col])&group;
        if(hd){if(!(hl&(1u<<(31-__clz(hd)))))return;}
        else if(ld&&!(ll&(1u<<(31-__clz(ld)))))return;
    }
    pearl_ticket::Count pos=0;if(!col)pos=atomicAdd(counts,pearl_ticket::Count(1));
    pos=__shfl_sync(group,pos,base);
    if(pos>=capacity)return;
    const int pair=lane&1;
    const int tr=warp_row0+pair;
    const int tc=warp_col0+(ordinal>>1);
    auto& h=hits[pos];if(!col)h.tile=pearl_ticket::Index(tr)*pitch+tc;
    h.digest[col]=low;h.digest[col+4]=high;
#pragma unroll
    for(int block=0;block<4;++block)h.fold[4*block+col]=q[block];
}
}
