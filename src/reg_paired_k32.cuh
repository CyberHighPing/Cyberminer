template<int Offset>
__device__ __forceinline__ void paired_load4(Word address,Word& r0,Word& r1,Word& r2,Word& r3){
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4+%5];"
                 :"=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3):"r"(address),"n"(Offset));
}

template<int Row> __device__ __forceinline__ void paired_a(Word address,Word (&a)[4]){
    paired_load4<Row*1024>(address,a[0],a[1],a[2],a[3]);
}

template<int Pair> __device__ __forceinline__ void paired_b(Word address,Word (&b)[2][2]){
    paired_load4<Pair*1024>(address,b[0][0],b[0][1],b[1][0],b[1][1]);
}

template<int Pair,int L,int W,int Stages=stages> __device__ __forceinline__ void paired_column(
        float (&acc)[4][12][4],const Word (&a)[2][4][4],Word b0,Word b1,
        const CUtensorMap& amap,const CUtensorMap& bmap,Byte* ring,std::uint64_t* ready,std::uint64_t* empty,
        int slot,int epoch,int step,int steps,int row,int col,const Byte* panel_b,int k){
#pragma unroll
    for(int half=0;half<2;half++){
        Word b[2][2];
        paired_b<Pair>(half?b1:b0,b);
        if constexpr(Pair==5){
            if(half==1)retire_stage<L,W,Stages>(amap,bmap,ring,ready,empty,slot,epoch,step,steps,row,col,panel_b,k);
        }
#pragma unroll
        for(int r=0;r<4;r++){
            scaled_multiply32<true>(acc[r][2*Pair],a[half][r],b[0]);
            scaled_multiply32<true>(acc[r][2*Pair+1],a[half][r],b[1]);
        }
    }
}

template<int L,int W,int Order,int Fold,bool Late,int Group> __global__ __launch_bounds__(256,1) void scan_paired_k32(const __grid_constant__ CUtensorMap a,
        const __grid_constant__ CUtensorMap b,Word* output,int m,int n,int k,int fold_cols,const Byte* panel_b,int first_tile_row,
        const __grid_constant__ pearl_ticket::Job job,pearl_ticket::Hit* hits,pearl_ticket::Count* counts,size_t capacity,bool materialize){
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
        row0=int(blockIdx.x)*tile_m;col0=int(blockIdx.y)*tile_n;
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
        // A 16-row displacement is 1024 bytes and leaves both swizzle bits unchanged.
        const Word base_a=shared_address(ring+slot*stage_bytes)+swizzled(warp_row+(lane&15),(lane>>4)*16);
        const Word base_b=shared_address(ring+slot*stage_bytes)+tile_m*bk+
                          swizzled(warp_col+(lane&7)+8*(lane>>4),((lane>>3)&1)*16);
        Word av[2][4][4];
#pragma unroll
        for(int half=0;half<2;half++){
            const Word a_addr=base_a^(32*half);
            paired_a<0>(a_addr,av[half][0]);paired_a<1>(a_addr,av[half][1]);
            paired_a<2>(a_addr,av[half][2]);paired_a<3>(a_addr,av[half][3]);
        }
        paired_column<0,L,W>(accum,av,base_b,base_b^32,a,b,ring,ready,empty,slot,epoch,step,steps,row0,col0,panel_b,k);
        paired_column<1,L,W>(accum,av,base_b,base_b^32,a,b,ring,ready,empty,slot,epoch,step,steps,row0,col0,panel_b,k);
        if constexpr(Group==2)asm volatile("bar.warp.sync 0xffffffff;":::"memory");
        paired_column<2,L,W>(accum,av,base_b,base_b^32,a,b,ring,ready,empty,slot,epoch,step,steps,row0,col0,panel_b,k);
        paired_column<3,L,W>(accum,av,base_b,base_b^32,a,b,ring,ready,empty,slot,epoch,step,steps,row0,col0,panel_b,k);
        if constexpr(Group==2)asm volatile("bar.warp.sync 0xffffffff;":::"memory");
        paired_column<4,L,W>(accum,av,base_b,base_b^32,a,b,ring,ready,empty,slot,epoch,step,steps,row0,col0,panel_b,k);
        paired_column<5,L,W>(accum,av,base_b,base_b^32,a,b,ring,ready,empty,slot,epoch,step,steps,row0,col0,panel_b,k);
        if(++slot==stages){slot=0;epoch^=1;}
    }
    static_assert(Fold==2 && Order==1 && L==128 && W==256);
    const int tile_r=first_tile_row+(row0+warp_row)/16,tile_c=(col0+warp_col)/32;
    Word saved[6];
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
        if constexpr(Late){
#pragma unroll
            for(int g=0;g<wave;++g)saved[start+g]=words[g];
        }else reg_ticket::submit(words[0],words[1],words[2],start,tile_r,tile_c,fold_cols,job,hits,counts,capacity);
    }
    if constexpr(Late){
        if(materialize){
            const int half=(lane>>1)&1,parity=lane&1;
#pragma unroll
            for(int t=0;t<6;t++){
                const int row=row0+warp_row+16*(t<4?t:2*(t-4)+parity)+lane/4+8*half;
                const int col=col0+warp_col+(t<4?32*parity:64);
                output[(size_t(row/16)*fold_cols+col/32)*16+row%16]=saved[t];
            }
            return;
        }
        reg_ticket::submit(saved[0],saved[1],saved[2],0,tile_r,tile_c,fold_cols,job,hits,counts,capacity);
        reg_ticket::submit(saved[3],saved[4],saved[5],3,tile_r,tile_c,fold_cols,job,hits,counts,capacity);
    }
}
