template<int L,int W,int Order,int Fold,bool Late> __global__ __launch_bounds__(256,1) void scan_register_tickets(const __grid_constant__ CUtensorMap a,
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
