template<int L,int W,int Order,int Fold,bool Late,int Group,int TicketWidth,int Stages=stages> __global__ __launch_bounds__(256,1) void scan_wide_tickets(const __grid_constant__ CUtensorMap a,
        const __grid_constant__ CUtensorMap b,Word* output,int m,int n,int k,int fold_cols,const Byte* panel_b,int first_tile_row,
        const __grid_constant__ pearl_ticket::Job job,pearl_ticket::Hit* hits,pearl_ticket::Count* counts,size_t capacity,bool materialize,int first_tile_col=0){
    extern __shared__ __align__(1024) Byte ring[];
    __shared__ __align__(8) std::uint64_t ready[Stages],empty[Stages];
    const int tid=threadIdx.x,warp=tid/32,lane=tid&31;
    if(tid<Stages){initialize_barrier(ready+tid,1);initialize_barrier(empty+tid,8);}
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
        for(int s=0;s<Stages;s++)if(s<steps)load_stage<L,W>(a,b,ring+s*stage_bytes,s*bk,row0,col0,ready+s,panel_b,k);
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
        paired_column<0,L,W,Stages>(accum,av,base_b,base_b^32,a,b,ring,ready,empty,slot,epoch,step,steps,row0,col0,panel_b,k);
        paired_column<1,L,W,Stages>(accum,av,base_b,base_b^32,a,b,ring,ready,empty,slot,epoch,step,steps,row0,col0,panel_b,k);
        if constexpr(Group==2)asm volatile("bar.warp.sync 0xffffffff;":::"memory");
        paired_column<2,L,W,Stages>(accum,av,base_b,base_b^32,a,b,ring,ready,empty,slot,epoch,step,steps,row0,col0,panel_b,k);
        paired_column<3,L,W,Stages>(accum,av,base_b,base_b^32,a,b,ring,ready,empty,slot,epoch,step,steps,row0,col0,panel_b,k);
        if constexpr(Group==2)asm volatile("bar.warp.sync 0xffffffff;":::"memory");
        paired_column<4,L,W,Stages>(accum,av,base_b,base_b^32,a,b,ring,ready,empty,slot,epoch,step,steps,row0,col0,panel_b,k);
        paired_column<5,L,W,Stages>(accum,av,base_b,base_b^32,a,b,ring,ready,empty,slot,epoch,step,steps,row0,col0,panel_b,k);
        if(++slot==Stages){slot=0;epoch^=1;}
    }
    static_assert(Fold==2 && Order==1 && L==128 && W==256);

// A warp owns 64 rows by 96 columns. Each tile produces 16 row-major folds.
static_assert(TicketWidth==48 || TicketWidth==96);
constexpr int column_groups=96/TicketWidth;
constexpr int fragments=TicketWidth/8;
Word saved[4]={};
#pragma unroll
for(int col_group=0;col_group<column_groups;++col_group){
#pragma unroll
    for(int pair=0;pair<2;++pair){
        Word acc=0;
#pragma unroll
        for(int chunk=0;chunk<fragments;++chunk){
            Word lo[4],hi[4];
#pragma unroll
            for(int choice=0;choice<4;++choice){
                const int row_block=2*pair+(choice&1);
                const int part=2*(choice>>1);
                lo[choice]=__float_as_uint(accum[row_block][col_group*fragments+chunk][part]);
                hi[choice]=__float_as_uint(accum[row_block][col_group*fragments+chunk][part+1]);
            }
            transpose(lo,lane);
            transpose(hi,lane);
#pragma unroll
            for(int item=0;item<4;++item){
                acc=fold_step(acc,lo[item]);
                acc=fold_step(acc,hi[item]);
            }
        }
        saved[2*col_group+pair]=acc;
    }
}
const int tile_r=first_tile_row+(row0+warp_row)/16;
const int local_tile_c=(col0+warp_col)/TicketWidth;
const int tile_c=first_tile_col+local_tile_c;
if(materialize){
    const int local_fold_cols=n/TicketWidth;
#pragma unroll
    for(int cg=0;cg<column_groups;++cg){
#pragma unroll
        for(int pair=0;pair<2;++pair){
            const int logical_row=row0+warp_row+16*(2*pair+(lane&1))+lane/4+8*((lane>>1)&1);
            output[(size_t(logical_row/16)*local_fold_cols+local_tile_c+cg)*16+logical_row%16]=saved[2*cg+pair];
        }
    }
    return;
}
reg_ticket::submit_wide<column_groups>(saved,tile_r,tile_c,fold_cols,job,hits,counts,capacity);

}
