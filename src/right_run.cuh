#pragma once
#include "scan_depth.hpp"
#include "right_plan.cuh"
#include "panel_order.hpp"
#include "ticket_batch.cuh"

namespace right_resident {
inline bool sync_cache_ea_enabled() {
    const char* raw=std::getenv("PEARL_SYNC_CACHE_EA");
    return raw && (!std::strcmp(raw,"1") || !std::strcmp(raw,"on") || !std::strcmp(raw,"true"));
}

inline std::string hex_encode(const void* data,size_t bytes) {
    static constexpr char digits[]="0123456789abcdef";
    const auto* p=static_cast<const unsigned char*>(data);
    std::string out(bytes*2,'\0');
    for(size_t i=0;i<bytes;++i) {
        out[2*i]=digits[p[i]>>4];
        out[2*i+1]=digits[p[i]&0x0f];
    }
    return out;
}

template<class T> struct PinnedHost {
    T* ptr=nullptr;
    explicit PinnedHost(size_t count) {
        if(count) CUDA(cudaHostAlloc(&ptr,count*sizeof(T),cudaHostAllocDefault));
    }
    ~PinnedHost() { if(ptr) cudaFreeHost(ptr); }
    PinnedHost(const PinnedHost&)=delete;
    PinnedHost& operator=(const PinnedHost&)=delete;
};

inline int run(const Options& o,WorkerBufferCache* pool) {
    constexpr int window_m=4096,batch=4096;
    const bool wide=o.h==16&&(o.w==48||o.w==96);
    const int window_n=(wide && ((o.cols==o.n && o.n<49152 && o.n%192==0) || (o.cols==36864 && o.n%36864==0)))?o.cols:(wide?49152:16384);
    if(o.native_job.empty()||!o.resident||!o.deferred||o.variant!=pearl_fused_stream::name||
       o.rows!=window_m||o.cols!=window_n||o.m%window_m||o.n%window_n||o.h!=16||(!wide&&o.w!=32)||o.n%o.w||
       !pearl_geometry::supported_scan_depth(o.k)||o.row_pad||o.k_major||o.fused||!o.dump.empty()||!o.lanes.empty()||
       prep_inputs::selected()!=prep_inputs::Mode::leafvec)
        throw std::invalid_argument("right residency requires a complete aligned native FP8 job and leafvec preparation");
    const auto start=Clock::now();
    const int strip=std::min(o.m,row_strip());
    const auto mode=prep_inputs::Mode::leafvec;
    native_inputs::Plan job(o.native_job,o.m,o.n,o.k,o.h,o.w);
    const size_t a_bytes=size_t(o.m)*o.k,b_bytes=size_t(o.n)*o.k,stage_bytes=size_t(strip)*o.k;
    const char* selection=std::getenv("PEARL_STREAM_A_COMMIT");
    const bool direct_a=selection&&!std::strcmp(selection,"leaves");
    if(selection&&!direct_a&&std::strcmp(selection,"whole"))throw std::invalid_argument("unknown A commitment implementation");
    const size_t commit_tail=job.panel_b_scratch(batch);
    const size_t a_commit_workspace=direct_a?job.panel_a_storage():a_bytes+commit_tail;
    const size_t folded_bytes=size_t(strip/o.h)*(o.n/o.w)*16*sizeof(Word);
    const size_t arena_bytes=std::max({job.panel_b_storage(),a_commit_workspace,b_bytes+stage_bytes+folded_bytes});
    const size_t noise_bytes=pearl_noise::scratch_bytes(o.k,batch);
    const size_t meta_offset=(noise_bytes+15)&~size_t(15);
    const size_t meta_bytes=(size_t(o.m)+o.n)*sizeof(prep_inputs::Row);
    const bool sync_cache_ea=sync_cache_ea_enabled();
    const int operand_mode=pearl_jobgen::ablation_mode_host();
    const bool cache_ea=sync_cache_ea && (operand_mode!=0);
    const size_t e_all_offset=(meta_offset+meta_bytes+15)&~size_t(15);
    const size_t e_all_bytes=cache_ea?(size_t(o.m)*32):0;
    const size_t scratch_bytes=e_all_offset+e_all_bytes;
    const size_t capacity=o.hit_capacity;
    const size_t per_slot=capacity*sizeof(pearl_ticket::Hit)+sizeof(pearl_ticket::Count);
    size_t queue_slots=std::min<size_t>((o.m+strip-1)/strip,queued_filter::requested());
    const size_t fixed=arena_bytes+scratch_bytes+sizeof(Word);
    if(fixed<pearl_pool::ceiling)queue_slots=std::max<size_t>(1,std::min(queue_slots,(pearl_pool::ceiling-fixed)/per_slot));
    const size_t extra=queue_slots*per_slot+sizeof(Word);
    const size_t base_bytes=arena_bytes+scratch_bytes+extra;
    if(base_bytes>pearl_pool::ceiling)throw std::runtime_error("right residency exceeds 7168 MiB");
    CUDA(cudaSetDevice(o.device));
    CUDA(pearl_jobgen::sync_ablation_mode());
    cudaDeviceProp dev;CUDA(cudaGetDeviceProperties(&dev,o.device));
    size_t free_before,total;CUDA(cudaMemGetInfo(&free_before,&total));
    const size_t available=pool?pool->admission_available(o.device,free_before,total):free_before;
    if(!pearl_pool::admit(base_bytes,0,false,available).fits)
        throw std::runtime_error("too little free VRAM for the resident right operand");
    const char* cache_setting=std::getenv("CYBERMINER_OPERAND_CACHE");
    if(cache_setting && std::strcmp(cache_setting,"auto") && std::strcmp(cache_setting,"off"))
        throw std::invalid_argument("CYBERMINER_OPERAND_CACHE expects auto or off");
    const bool small_gpu=!std::strcmp(dev.name,"NVIDIA GeForce RTX 5060") ||
                         !std::strcmp(dev.name,"NVIDIA GeForce RTX 5060 Ti");
    bool cache_a=!wide && operand_mode==0 && small_gpu && pearl_device::supported(dev) && direct_a && packed_selected() &&
                 o.m==131072 && o.n==131072 && o.k==16384 &&
                 (!cache_setting || !std::strcmp(cache_setting,"auto")) &&
                 pearl_pool::admit(base_bytes+a_bytes,0,false,available).fits;
    pearl_pool::Meter meter;
    pearl_pool::Shape layout{o.device,{o.m,o.n,o.k,o.h,o.w,o.rows,o.cols,o.k,o.row_pad,o.hit_capacity},
                             {arena_bytes,(cache_a?a_bytes:0),scratch_bytes,0,0,capacity*queue_slots,queue_slots,1,0},(1u<<22)|unsigned(sync_cache_ea),o.variant};
    if(pool){meter=pool->previous_idle_release();pool->match(&layout,meter);}
    const size_t retained=pool?pool->retained():0;
    std::unique_ptr<RetainedScanPointers> owner;
    if(pool&&pool->reuse){meter.warm=pool->has();owner=meter.warm?pool->take():std::make_unique<RetainedScanPointers>();}
    auto take=[&](size_t i){return owner?owner->take(i):nullptr;};
    auto* measure=pool?&meter:nullptr;
    Buffer<Byte> arena(arena_bytes,take(0),measure),scratch(scratch_bytes,take(2),measure);
    Buffer<pearl_ticket::Hit> hits(capacity*queue_slots,take(6),measure);
    Buffer<pearl_ticket::Count> count(queue_slots,take(7),measure);
    Buffer<Word> invalid(1,take(8),measure);
    Buffer<Byte> raw(0,take(1),measure);
    if(cache_a && !raw.ptr){
        const auto attempt=Clock::now();
        const auto status=cudaMalloc(&raw.ptr,a_bytes);
        if(measure)measure->acquire_s+=std::chrono::duration<double>(Clock::now()-attempt).count();
        if(status==cudaSuccess){
            if(measure)++measure->allocations;
        }else if(status==cudaErrorMemoryAllocation){
            const auto pending=cudaGetLastError();
            if(pending!=cudaSuccess && pending!=cudaErrorMemoryAllocation)CUDA(pending);
            cache_a=false;
        }else{
            CUDA(status);
        }
    }
    layout.capacities[1]=cache_a?a_bytes:0;
    const size_t explicit_bytes=base_bytes+layout.capacities[1];
    const bool packed=packed_selected();
    const bool pair_columns=!wide && o.m==131072 && o.n==131072 && o.k==16384 && !std::strcmp(dev.name,"NVIDIA GeForce RTX 5070");
    Plan matrix(packed,pair_columns);
    size_t free_after;CUDA(cudaMemGetInfo(&free_after,&total));
    auto* meta_a=reinterpret_cast<prep_inputs::Row*>(scratch.ptr+meta_offset);
    auto* meta_b=meta_a+o.m;
    Byte* e_all=cache_ea?(scratch.ptr+e_all_offset):nullptr;
    Byte* raw_a=cache_a?raw.ptr:nullptr;
    Byte* b=arena.ptr;
    Byte* a=b+b_bytes;
    auto* folded=reinterpret_cast<Word*>(a+stage_bytes);
    CUDA(cudaMemset(invalid.ptr,0,sizeof(Word)));
    const auto commit_begin=Clock::now();
    proof_checkpoints::Planes cut_data;
    auto* cuts=direct_a && proof_checkpoints::enabled()?&cut_data:nullptr;
    const auto hb=job.commit_panel_b(arena.ptr,arena_bytes,meta_b,invalid.ptr,true,cuts);
    const auto b_commit_end=Clock::now();
    const auto ha=direct_a?job.commit_stream_role(pearl_jobgen::Side::A,arena.ptr,arena_bytes,meta_a,invalid.ptr,true,cuts,raw_a):job.generate_and_commit(pearl_jobgen::Side::A,arena.ptr,a_bytes,arena.ptr+a_bytes,commit_tail,meta_a,invalid.ptr);
    const auto a_commit_end=Clock::now();
    const auto state=job.bind(ha,hb);
    const auto desired_fold=native_fold::requested();
    const bool wide10240=wide&&o.k==10240&&desired_fold==native_fold::Mode::paired&&direct_main::paired_k32_setting()==2;
    matrix.certify_native(meta_a,size_t(o.m)+o.n,o.k,folded,desired_fold,wide10240);
    if(wide10240&&matrix.fold()!=native_fold::Mode::paired)
        throw std::invalid_argument("K10240 paired wide-ticket row metadata did not certify");
    const char* ticket_path=std::getenv("PEARL_REG_TICKETS");
    int requested_reg=0;
    if(ticket_path && std::strcmp(ticket_path,"off")){
        if(!std::strcmp(ticket_path,"control-store"))requested_reg=1;
        else if(!std::strcmp(ticket_path,"control-hash"))requested_reg=2;
        else throw std::invalid_argument("unknown register ticket schedule");
    }
    const bool single_paired=queue_slots==1 && o.k==2048 && direct_main::paired_k32_setting()==2;
    const int reg_mode=packed&&matrix.fold()==native_fold::Mode::paired&&o.n%192==0&&(queue_slots>1||wide||single_paired)
                       &&direct_main::selected_grid()==1?requested_reg:0;
    if(direct_main::paired_k32_setting() && (reg_mode!=2 || ((o.k!=2048 && o.k!=6144 && o.k!=13312 && o.k!=16384) && !(wide && (o.k==1024 || o.k==2048 || o.k==3072 || o.k==4096 || o.k==6144 || o.k==8192 || o.k==10240 || o.k==12288 || o.k==16384 || o.k==18432 || o.k==24576 || o.k==27648 || o.k==32768 || o.k==36864 || o.k==46080 || o.k==49152)))))
        throw std::invalid_argument("paired K32 requires compatible register-hash panels");
    if(wide && (reg_mode!=2 || direct_main::paired_k32_setting()!=2 || !direct_a || strip%256 || o.m%256))
        throw std::invalid_argument("wide tickets require exact full-grid packed register scan");
    const char* wk_name=wide?direct_main::wide_kernel_name(direct_main::wide_kernel_setting(),o.k):"none";
    size_t register_calls=0;
    const double commits=std::chrono::duration<double>(Clock::now()-commit_begin).count();
    const auto ea=native_inputs::subkey(state.sa,"pearl/v4/FP8/noise-line");
    const auto fb=native_inputs::subkey(state.sb,"pearl/v4/FP8/noise-line");
    const auto ek=pearl_noise::key_from_bytes(native_inputs::bytes(ea)),fk=pearl_noise::key_from_bytes(native_inputs::bytes(fb));
    auto verify_rows=[&] {
        Word bad=0;CUDA(cudaMemcpy(&bad,invalid.ptr,sizeof(bad),cudaMemcpyDeviceToHost));
        if(bad)throw std::runtime_error("regenerated source failed the row policy");
    };
    auto begin=Clock::now();
    const int body=body_columns(o.n);
    const bool fast_prep_on=analytic_fast::fast_prep_enabled();
    double prepare_seconds=0,b_prep_seconds=0;
    static cudaEvent_t s_b0=nullptr,s_b1=nullptr;
    bool b_ev_used=false;
    if(fast_prep_on && packed){
        if(!s_b0){CUDA(cudaEventCreate(&s_b0));CUDA(cudaEventCreate(&s_b1));}
        CUDA(cudaEventRecord(s_b0));
        CUDA(leaf_packed::prepare(b,o.n,o.k,0,body,fk,fk,job.generator_seed(),batch,scratch.ptr,noise_bytes,meta_b,invalid.ptr,true,nullptr,e_all,cache_ea?o.m:0));
        CUDA(cudaEventRecord(s_b1));
        b_ev_used=true;
    }else if(packed){
        CUDA(leaf_packed::prepare(b,o.n,o.k,0,body,fk,fk,job.generator_seed(),batch,scratch.ptr,noise_bytes,meta_b,invalid.ptr,true,nullptr));
        verify_rows();
        b_prep_seconds=std::chrono::duration<double>(Clock::now()-begin).count();
        prepare_seconds=b_prep_seconds;
    }else{
        CUDA(prep_inputs::prepare(mode,b,o.n,o.k,1,0,fk,fk,job.generator_seed(),batch,scratch.ptr,noise_bytes,meta_b,invalid.ptr,true,nullptr));
        verify_rows();
        b_prep_seconds=std::chrono::duration<double>(Clock::now()-begin).count();
        prepare_seconds=b_prep_seconds;
    }
    double regen_seconds=0,gemm_ms=0,filter_seconds=0;
    paired_output::File output(o.out),roots(o.roots_out);
    std::istringstream header(job.ticket_header(state));
    pearl_ticket::SparseWire wire(header,o.m,o.n,o.k,o.h,o.w);
    pearl_ticket::Coverage coverage(o.m/o.h,o.n/o.w,false);
    wire.begin(output.file);
    const auto receipt=state.receipt();roots.file.write(reinterpret_cast<const char*>(receipt.data()),receipt.size());
    const size_t tile_cols=o.n/o.w,all_tiles=size_t(o.m/o.h)*tile_cols;
    native_width::CanonicalOrder<pearl_ticket::Hit> order(output.borrowed_staging_dir_fd(),o.m/o.h,tile_cols,tile_cols,window_n/o.w,
                                                         all_tiles*16<=pearl_geometry::legacy_words);
    Event prep_start,raw_end,prep_end,gemm_end;
    int strips=0;
    size_t filter_batches=0,replayed_slabs=0;std::uint64_t replayed_cells=0;
    enum class BatchWait {spin,block,early};
    BatchWait wait_mode=BatchWait::spin;
    if(queue_slots>1){
        const char* setting=std::getenv("PEARL_BATCH_WAIT");
        if(!setting||!*setting)setting=std::getenv("PEARL_R10_BATCH_WAIT");
        if(!setting||!*setting||!std::strcmp(setting,"spin"))wait_mode=BatchWait::spin;
        else if(!std::strcmp(setting,"block"))wait_mode=BatchWait::block;
        else if(!std::strcmp(setting,"early85"))wait_mode=BatchWait::early;
        else throw std::invalid_argument("unknown batch wait mode");
    }
    size_t blocked_batches=0,early_batches=0;
    double requested_sleep_s=0;
    const bool live_mode=o.stream_hits || !o.cancel_file.empty();
    bool aborted=false,published_roots=false,published_cut=false;
    size_t streamed_hits=0;
    pearl_ticket::Index checked_tiles=0;
    std::uint64_t checked_cells=0;
    auto is_cancelled=[&]() -> bool {
        return !o.cancel_file.empty() && ::access(o.cancel_file.c_str(),F_OK)==0;
    };
    auto ensure_live_roots=[&]() {
        if(roots.same_destination(output))throw std::invalid_argument("root receipt and ticket output must be distinct");
        if(cuts && !published_cut) {
            paired_output::File checkpoint(o.roots_out+".cut");
            if(checkpoint.same_destination(roots)||checkpoint.same_destination(output))
                throw std::invalid_argument("checkpoint output must have a distinct pathname");
            job.write_cut(checkpoint.file,state,cut_data);
            checkpoint.seal();checkpoint.preflight();checkpoint.publish();checkpoint.confirm();
            published_cut=true;
        }
        if(!published_roots) {
            roots.seal();roots.preflight();roots.publish();roots.confirm();
            published_roots=true;
        }
    };
    auto emit_live_hits=[&](const pearl_ticket::Hit* items,size_t n) {
        if(!n)return;
        if(o.stream_hits) {
            ensure_live_roots();
            for(size_t j=0;j<n;++j) {
                std::cout<<"{\"event\":\"hit\",\"tile\":"<<items[j].tile
                         <<",\"fold\":\""<<hex_encode(items[j].fold,sizeof(items[j].fold))
                         <<"\",\"digest\":\""<<hex_encode(items[j].digest,sizeof(items[j].digest))
                         <<"\"}\n";
            }
            std::cout.flush();
        }
        streamed_hits+=n;
    };
    size_t cache_bytes=0;
    {
        const bool pin_b_l2 = (b_bytes <= size_t(dev.persistingL2CacheMaxSize));
        CacheWindow cache(pin_b_l2?b:a,pin_b_l2?b_bytes:stage_bytes,dev);cache_bytes=cache.bytes();
        column_stream::DrainOnError drain{nullptr};
        if(live_mode && (queue_slots>1 || wide || single_paired)) {
            struct LiveSlot {
                Event start_ev,prep_ev;
                Event done_ev{cudaEventBlockingSync};
                pearl_ticket::Slab slab{};
            };
            const size_t ring_slots=std::min<size_t>(queue_slots,2);
            std::vector<LiveSlot> ring(ring_slots);
            FoldStream copy_stream(true);
            PinnedHost<pearl_ticket::Count> h_count(1);
            PinnedHost<pearl_ticket::Hit> h_hits(capacity);
            std::unique_ptr<Plan> replay_matrix;
            bool f_a_built=false;
            if(cache_ea){
                CUDA(pearl_noise::generate_table(fk,0,1,0,o.k,scratch.ptr,nullptr));
                CUDA(pearl_noise::generate_table(ek,0,0,0,o.m,e_all,nullptr));
                f_a_built=true;
            }
            auto prepare_a=[&](int first,int rows,bool build) {
                if(cache_ea){
                    CUDA(left_pack::prepare_cached_analytic(128,a,rows,o.k,job.generator_seed(),e_all+size_t(first)*32,scratch.ptr,meta_a+first,nullptr));
                }else if(packed){
                    CUDA(left_pack::prepare(128,cache_a,a,stage_bytes,rows,o.k,first,ek,fk,job.generator_seed(),batch,
                                      cache_a?raw_a+size_t(first)*o.k:nullptr,cache_a?size_t(rows)*o.k:0,
                                      scratch.ptr,noise_bytes,meta_a+first,invalid.ptr,nullptr,build,cache_a));
                }else{
                    CUDA(prep_inputs::prepare(mode,a,rows,o.k,0,first,ek,fk,job.generator_seed(),batch,scratch.ptr,noise_bytes,meta_a+first,invalid.ptr,build,nullptr));
                }
            };
            auto replay=[&](const pearl_ticket::Slab& slab,pearl_ticket::Hit* ticket_area,pearl_ticket::Count* counter,auto&& emit) {
                const int first=int(slab.tile_row0*o.h),rows=int(slab.tile_rows*o.h);
                if(!replay_matrix){
                    replay_matrix=std::make_unique<Plan>(packed,pair_columns);
                    if(wide || single_paired)replay_matrix->certify_native(meta_a,size_t(o.m)+o.n,o.k,folded,desired_fold,wide10240);
                }
                if(!packed)job.regenerate_a(a,stage_bytes,first,rows,nullptr);
                prepare_a(first,rows,!f_a_built && !cache_ea);
                f_a_built=true;
                if(wide)replay_matrix->run_wide_ticket(o.w,true,a,b,folded,o.k,rows,o.n,first,wire.job,nullptr,nullptr,0);
                else if(single_paired)replay_matrix->run_reg(1,a,b,folded,o.k,rows,o.n,first,wire.job,nullptr,nullptr,0);
                else replay_matrix->run(a,b,folded,o.k,rows,o.n);
                CUDA(pearl_ticket::filter_slab(folded,slab,wire.job,ticket_area,counter,capacity,nullptr,emit));
                replayed_cells+=std::uint64_t(rows)*o.n;
            };
            size_t head=0,tail=0,inflight=0;
            int first=0;
            bool launched_any=false;
            auto launch_next=[&]() {
                const size_t s=tail;
                LiveSlot& sl=ring[s];
                const int rows=std::min(strip,o.m-first);
                sl.slab=pearl_ticket::Slab{size_t(first/o.h),0,tile_cols,size_t(rows/o.h),tile_cols};
                CUDA(cudaMemsetAsync(count.ptr+s,0,sizeof(pearl_ticket::Count),nullptr));
                CUDA(cudaEventRecord(sl.start_ev.value));
                if(!packed)job.regenerate_a(a,stage_bytes,first,rows,nullptr);
                prepare_a(first,rows,!launched_any);
                CUDA(cudaEventRecord(sl.prep_ev.value));
                pearl_ticket::Hit* dest=hits.ptr+s*capacity;
                pearl_ticket::Count* counter=count.ptr+s;
                if(reg_mode){
                    if(wide)matrix.run_wide_ticket(o.w,false,a,b,folded,o.k,rows,o.n,first,wire.job,
                                                   reg_mode==2?dest:nullptr,reg_mode==2?counter:nullptr,capacity);
                    else matrix.run_reg(reg_mode,a,b,folded,o.k,rows,o.n,first,wire.job,
                                        reg_mode==2?dest:nullptr,reg_mode==2?counter:nullptr,capacity);
                    ++register_calls;
                }else{
                    matrix.run(a,b,folded,o.k,rows,o.n);
                }
                if(reg_mode!=2){
                    const auto tiles=sl.slab.tile_rows*sl.slab.tile_cols;
                    CUDA(pearl_ticket::launch_range(folded,sl.slab,wire.job,0,tiles,dest,counter,capacity,nullptr));
                }
                CUDA(cudaEventRecord(sl.done_ev.value));
                if(!coverage.append(sl.slab))throw std::runtime_error("overlapping or incomplete row coverage");
                launched_any=true;
                first+=rows;
                ++strips;
                tail=(tail+1)%ring_slots;
                ++inflight;
            };
            auto retire_head=[&](bool collect_hits) {
                const size_t s=head;
                LiveSlot& sl=ring[s];
                CUDA(cudaEventSynchronize(sl.done_ev.value));
                ++blocked_batches;
                float pm=0,gm=0;
                CUDA(cudaEventElapsedTime(&pm,sl.start_ev.value,sl.prep_ev.value));
                CUDA(cudaEventElapsedTime(&gm,sl.prep_ev.value,sl.done_ev.value));
                prepare_seconds+=double(pm)/1000.;
                gemm_ms+=double(gm);
                if(collect_hits && is_cancelled()){aborted=true;collect_hits=false;}
                if(collect_hits){
                    const auto read_begin=Clock::now();
                    CUDA(cudaMemcpyAsync(h_count.ptr,count.ptr+s,sizeof(pearl_ticket::Count),
                                         cudaMemcpyDeviceToHost,copy_stream.value));
                    CUDA(cudaStreamSynchronize(copy_stream.value));
                    const pearl_ticket::Count cnt=*h_count.ptr;
                    if(cnt>sl.slab.tile_rows*sl.slab.tile_cols)throw std::runtime_error("invalid ticket count");
                    if(cnt>0){
                        auto accept_checked=[&](const pearl_ticket::Hit* records,size_t n) {
                            if(n!=cnt)throw std::runtime_error("inconsistent replayed ticket count");
                            for(size_t j=0;j<n;++j){
                                const auto row=records[j].tile/sl.slab.full_tile_cols;
                                const auto col=records[j].tile%sl.slab.full_tile_cols;
                                if(row<sl.slab.tile_row0||row-sl.slab.tile_row0>=sl.slab.tile_rows||
                                   col<sl.slab.tile_col0||col-sl.slab.tile_col0>=sl.slab.tile_cols||
                                   (j&&records[j-1].tile>=records[j].tile))
                                    throw std::runtime_error("unexpected ticket location");
                            }
                            order.append(0,records,n);
                            emit_live_hits(records,n);
                        };
                        if(cnt>capacity){
                            // Wait for any subsequent in-flight strip before replaying on stream 0.
                            CUDA(cudaStreamSynchronize(nullptr));
                            replay(sl.slab,hits.ptr+s*capacity,count.ptr+s,accept_checked);
                            ++replayed_slabs;
                        }else{
                            CUDA(cudaMemcpyAsync(h_hits.ptr,hits.ptr+s*capacity,size_t(cnt)*sizeof(pearl_ticket::Hit),
                                                 cudaMemcpyDeviceToHost,copy_stream.value));
                            CUDA(cudaStreamSynchronize(copy_stream.value));
                            std::sort(h_hits.ptr,h_hits.ptr+cnt,
                                      [](const pearl_ticket::Hit& x,const pearl_ticket::Hit& y){return x.tile<y.tile;});
                            accept_checked(h_hits.ptr,size_t(cnt));
                        }
                    }
                    filter_seconds+=std::chrono::duration<double>(Clock::now()-read_begin).count();
                    checked_tiles+=sl.slab.tile_rows*sl.slab.tile_cols;
                    checked_cells+=std::uint64_t(sl.slab.tile_rows*o.h)*o.n;
                    ++filter_batches;
                }
                head=(head+1)%ring_slots;
                --inflight;
            };
            if(is_cancelled()){
                aborted=true;
            }else{
                while(first<o.m && inflight<ring_slots){
                    if(is_cancelled()){aborted=true;break;}
                    launch_next();
                }
                while(inflight>0){
                    if(!aborted && is_cancelled())aborted=true;
                    retire_head(!aborted);
                    if(!aborted && first<o.m){
                        if(is_cancelled())aborted=true;
                        else launch_next();
                    }
                }
            }
            if(aborted)CUDA(cudaStreamSynchronize(nullptr));
        }else if(queue_slots>1 || wide || single_paired) {
            struct StripTimes {Event start,raw,prepared,matrix,filtered;};
            Event parked_completion(cudaEventBlockingSync);
            double previous_seconds_per_row=0,older_seconds_per_row=0;
            const bool lean_ev=fast_prep_on && packed && reg_mode==2;
            std::vector<StripTimes> times(lean_ev?0:queue_slots);
            // Reusable event pool avoids per-job event allocation overhead across persistent jobs.
            static std::vector<cudaEvent_t> s_lean_ev;
            if(lean_ev && s_lean_ev.size()<2*queue_slots+1){
                const size_t old=s_lean_ev.size(),need=2*queue_slots+1;
                s_lean_ev.resize(need,nullptr);
                for(size_t i=old;i<need;++i)CUDA(cudaEventCreate(&s_lean_ev[i]));
            }
            queued_filter::Batch queue(hits.ptr,count.ptr,capacity,queue_slots);
            std::unique_ptr<Plan> replay_matrix;
            bool f_a_built=false;
            if(cache_ea){
                CUDA(pearl_noise::generate_table(fk,0,1,0,o.k,scratch.ptr,nullptr));
                CUDA(pearl_noise::generate_table(ek,0,0,0,o.m,e_all,nullptr));
                f_a_built=true;
            }
            auto prepare_a=[&](int first,int rows,bool build) {
                if(cache_ea){
                    CUDA(left_pack::prepare_cached_analytic(128,a,rows,o.k,job.generator_seed(),e_all+size_t(first)*32,scratch.ptr,meta_a+first,nullptr));
                }else if(packed){
                    CUDA(left_pack::prepare(128,cache_a,a,stage_bytes,rows,o.k,first,ek,fk,job.generator_seed(),batch,
                                      cache_a?raw_a+size_t(first)*o.k:nullptr,cache_a?size_t(rows)*o.k:0,
                                      scratch.ptr,noise_bytes,meta_a+first,invalid.ptr,nullptr,build,cache_a));
                }else{
                    CUDA(prep_inputs::prepare(mode,a,rows,o.k,0,first,ek,fk,job.generator_seed(),batch,scratch.ptr,noise_bytes,meta_a+first,invalid.ptr,build,nullptr));
                }
            };
            auto replay=[&](const pearl_ticket::Slab& slab,pearl_ticket::Hit* ticket_area,pearl_ticket::Count* counter,auto&& emit) {
                const int first=int(slab.tile_row0*o.h),rows=int(slab.tile_rows*o.h);
                if(!replay_matrix){
                    replay_matrix=std::make_unique<Plan>(packed,pair_columns);
                    if(wide || single_paired)replay_matrix->certify_native(meta_a,size_t(o.m)+o.n,o.k,folded,desired_fold,wide10240);
                }
                if(!packed)job.regenerate_a(a,stage_bytes,first,rows,nullptr);
                prepare_a(first,rows,!f_a_built && !cache_ea);
                f_a_built=true;
                if(wide)replay_matrix->run_wide_ticket(o.w,true,a,b,folded,o.k,rows,o.n,first,wire.job,nullptr,nullptr,0);
                else if(single_paired)replay_matrix->run_reg(1,a,b,folded,o.k,rows,o.n,first,wire.job,nullptr,nullptr,0);
                else replay_matrix->run(a,b,folded,o.k,rows,o.n);
                CUDA(pearl_ticket::filter_slab(folded,slab,wire.job,ticket_area,counter,capacity,nullptr,emit));
                replayed_cells+=std::uint64_t(rows)*o.n;
            };
            auto elapsed=[](const Event& x,const Event& y) {
                float ms=0;CUDA(cudaEventElapsedTime(&ms,x.value,y.value));return double(ms);
            };
            for(int first=0;first<o.m;) {
                const int batch_first=first;
                const auto batch_queued=Clock::now();
                queue.begin();
                size_t active=0;
                if(lean_ev){
                    CUDA(cudaEventRecord(s_lean_ev[0]));
                    while(first<o.m&&active<queue_slots) {
                        const int rows=std::min(strip,o.m-first);
                        prepare_a(first,rows,first==0);
                        CUDA(cudaEventRecord(s_lean_ev[2*active+1]));
                        const pearl_ticket::Slab slab{size_t(first/o.h),0,tile_cols,size_t(rows/o.h),tile_cols};
                        pearl_ticket::Hit* dest=nullptr;pearl_ticket::Count* counter=nullptr;
                        queue.fused_destination(slab,dest,counter);
                        if(wide)matrix.run_wide_ticket(o.w,false,a,b,folded,o.k,rows,o.n,first,wire.job,dest,counter,capacity);
                        else matrix.run_reg(reg_mode,a,b,folded,o.k,rows,o.n,first,wire.job,dest,counter,capacity);
                        ++register_calls;
                        CUDA(cudaEventRecord(s_lean_ev[2*active+2]));
                        if(!coverage.append(slab))throw std::runtime_error("overlapping or incomplete row coverage");
                        first+=rows;
                        ++active;
                        ++strips;
                    }
                }else while(first<o.m&&active<queue_slots) {
                    auto& stamp=times[active++];
                    const int rows=std::min(strip,o.m-first);
                    CUDA(cudaEventRecord(stamp.start.value));
                    if(!packed)job.regenerate_a(a,stage_bytes,first,rows,nullptr);
                    CUDA(cudaEventRecord(stamp.raw.value));
                    prepare_a(first,rows,first==0);
                    CUDA(cudaEventRecord(stamp.prepared.value));
                    const pearl_ticket::Slab slab{size_t(first/o.h),0,tile_cols,size_t(rows/o.h),tile_cols};
                    if(reg_mode){
                        pearl_ticket::Hit* dest=nullptr;pearl_ticket::Count* counter=nullptr;
                        if(reg_mode==2)queue.fused_destination(slab,dest,counter);
                        if(wide)matrix.run_wide_ticket(o.w,false,a,b,folded,o.k,rows,o.n,first,wire.job,dest,counter,capacity);
                        else matrix.run_reg(reg_mode,a,b,folded,o.k,rows,o.n,first,wire.job,dest,counter,capacity);
                        ++register_calls;
                    }else matrix.run(a,b,folded,o.k,rows,o.n);
                    CUDA(cudaEventRecord(stamp.matrix.value));
                    if(!coverage.append(slab))throw std::runtime_error("overlapping or incomplete row coverage");
                    if(reg_mode!=2)queue.issue(folded,slab,wire.job);
                    CUDA(cudaEventRecord(stamp.filtered.value));
                    first+=rows;
                    ++strips;
                }
                const int batch_rows=first-batch_first;
                auto last_event=lean_ev?s_lean_ev[2*active]:times[active-1].filtered.value;
                if(wait_mode==BatchWait::block||(wait_mode==BatchWait::early&&previous_seconds_per_row==0)){
                    CUDA(cudaEventRecord(parked_completion.value));
                    CUDA(cudaEventSynchronize(parked_completion.value));
                    ++blocked_batches;
                }else{
                    if(wait_mode==BatchWait::early){
                        const double seconds_per_row=older_seconds_per_row>0
                            ?std::min(older_seconds_per_row,previous_seconds_per_row):previous_seconds_per_row;
                        const double delay_s=seconds_per_row*batch_rows*0.85-0.00025;
                        const auto deadline=batch_queued+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(delay_s));
                        const auto remaining=deadline-Clock::now();
                        if(remaining>std::chrono::milliseconds(1)){
                            requested_sleep_s+=std::chrono::duration<double>(remaining).count();
                            ++early_batches;
                            std::this_thread::sleep_until(deadline);
                        }
                    }
                    CUDA(cudaEventSynchronize(last_event));
                }
                if(wait_mode==BatchWait::early){
                    older_seconds_per_row=previous_seconds_per_row;
                    float bms=0;
                    if(lean_ev){CUDA(cudaEventElapsedTime(&bms,s_lean_ev[0],s_lean_ev[2*active]));}
                    else bms=float(elapsed(times.front().start,times[active-1].filtered));
                    previous_seconds_per_row=double(bms)/(1000.0*batch_rows);
                }
                const auto read_begin=Clock::now();
                replayed_slabs+=queue.collect(replay,[&](const pearl_ticket::Hit* items,size_t n){order.append(0,items,n);});
                filter_seconds+=std::chrono::duration<double>(Clock::now()-read_begin).count();
                if(lean_ev){
                    for(size_t i=0;i<active;i++) {
                        float pm=0,gm=0;
                        CUDA(cudaEventElapsedTime(&pm,s_lean_ev[2*i],s_lean_ev[2*i+1]));
                        CUDA(cudaEventElapsedTime(&gm,s_lean_ev[2*i+1],s_lean_ev[2*i+2]));
                        prepare_seconds+=double(pm)/1000.;
                        gemm_ms+=double(gm);
                    }
                }else for(size_t i=0;i<active;i++) {
                    const auto& stamp=times[i];
                    regen_seconds+=elapsed(stamp.start,stamp.raw)/1000.;
                    prepare_seconds+=elapsed(stamp.raw,stamp.prepared)/1000.;
                    gemm_ms+=elapsed(stamp.prepared,stamp.matrix);
                    filter_seconds+=elapsed(stamp.matrix,stamp.filtered)/1000.;
                }
                ++filter_batches;
            }
        }else
        for(int first=0;first<o.m;first+=strip){
            if(live_mode && is_cancelled()){aborted=true;break;}
            const int rows=std::min(strip,o.m-first);
            CUDA(cudaEventRecord(prep_start.value));
            if(!packed){
                job.regenerate_a(a,stage_bytes,first,rows,nullptr);
                CUDA(cudaEventRecord(raw_end.value));
            }
            if(packed)CUDA(left_pack::prepare(128,cache_a,a,stage_bytes,rows,o.k,first,ek,fk,job.generator_seed(),batch,
                                              cache_a?raw_a+size_t(first)*o.k:nullptr,cache_a?size_t(rows)*o.k:0,
                                              scratch.ptr,noise_bytes,meta_a+first,invalid.ptr,nullptr,first==0,cache_a));
            else CUDA(prep_inputs::prepare(mode,a,rows,o.k,0,first,ek,fk,job.generator_seed(),batch,scratch.ptr,noise_bytes,meta_a+first,invalid.ptr,first==0,nullptr));
            CUDA(cudaEventRecord(prep_end.value));
            matrix.run(a,b,folded,o.k,rows,o.n);
            CUDA(cudaEventRecord(gemm_end.value));
            CUDA(cudaEventSynchronize(gemm_end.value));
            float ms=0;
            if(!packed){
                CUDA(cudaEventElapsedTime(&ms,prep_start.value,raw_end.value));regen_seconds+=ms/1000.;
            }
            CUDA(cudaEventElapsedTime(&ms,packed?prep_start.value:raw_end.value,prep_end.value));
            prepare_seconds+=ms/1000.;
            CUDA(cudaEventElapsedTime(&ms,prep_end.value,gemm_end.value));gemm_ms+=ms;
            const pearl_ticket::Slab slab{size_t(first/o.h),0,tile_cols,size_t(rows/o.h),tile_cols};
            if(!coverage.append(slab))throw std::runtime_error("overlapping or incomplete row coverage");
            begin=Clock::now();
            CUDA(pearl_ticket::filter_slab(folded,slab,wire.job,hits.ptr,count.ptr,capacity,nullptr,
                 [&](const pearl_ticket::Hit* rec,size_t n){if(n){order.append(0,rec,n);if(live_mode)emit_live_hits(rec,n);}}));
            filter_seconds+=std::chrono::duration<double>(Clock::now()-begin).count();
            checked_tiles+=slab.tile_rows*slab.tile_cols;
            checked_cells+=std::uint64_t(rows)*o.n;
            ++strips;
        }
        if(aborted)CUDA(cudaStreamSynchronize(nullptr));
        verify_rows();
        if(b_ev_used){
            float bms=0;CUDA(cudaEventElapsedTime(&bms,s_b0,s_b1));
            b_prep_seconds=double(bms)/1000.;
            prepare_seconds+=b_prep_seconds;
        }
    }
    if(!aborted){
        if(!coverage.complete()||matrix.cells()!=std::uint64_t(o.m)*o.n)throw std::runtime_error("incomplete dense work");
        order.emit([&](const auto* items,size_t n){wire.append(output.file,items,n);});
        wire.finish(output.file,coverage);
        if(cuts && wire.hits() && !published_cut) {
            paired_output::File checkpoint(o.roots_out+".cut");
            if(checkpoint.same_destination(roots)||checkpoint.same_destination(output))
                throw std::invalid_argument("checkpoint output must have a distinct pathname");
            job.write_cut(checkpoint.file,state,cut_data);
            checkpoint.seal();checkpoint.preflight();checkpoint.publish();checkpoint.confirm();
            published_cut=true;
        }
        if(!published_roots){
            paired_output::finish(roots,output);
        }else{
            output.seal();output.preflight();output.publish();output.confirm();
        }
    }
    const bool keep_pool=(!wire.hits() && !streamed_hits) || cuts!=nullptr;
    if(owner && keep_pool){
        owner->ptrs={arena.detach(),raw.detach(),scratch.detach(),nullptr,nullptr,nullptr,hits.detach(),count.detach(),invalid.detach(),nullptr};
        pool->keep(std::move(layout),false,explicit_bytes,std::move(owner));
    }else{invalid.reset();count.reset();hits.reset();raw.reset();scratch.reset();arena.reset();}
    const double wall=std::chrono::duration<double>(Clock::now()-start).count();
    const auto reported_cells=aborted?checked_cells:matrix.cells();
    const auto reported_tiles=aborted?checked_tiles:coverage.scanned();
    const auto macs=reported_cells*o.k;
    const auto windows=reported_cells/(std::uint64_t(window_m)*window_n);
    const auto reported_hits=aborted?pearl_ticket::Index(streamed_hits):wire.hits();
    const double kernel_rate=gemm_ms>0.0?double(matrix.cells()*o.k)/gemm_ms/1e9:0.0;
    const double wall_rate=wall>0.0?double(macs)/wall/1e12:0.0;
    std::cout<<std::setprecision(10)<<"{\"device\":\""<<dev.name<<"\",\"mode\":\"native_job\",\"variant\":\""<<o.variant
             <<"\",\"m\":"<<o.m<<",\"n\":"<<o.n<<",\"k\":"<<o.k<<",\"tile_h\":"<<o.h<<",\"tile_w\":"<<o.w
             <<",\"rows_per_pass\":"<<window_m<<",\"cols_per_pass\":"<<window_n<<",\"k_per_pass\":"<<o.k<<",\"row_pitch_bytes\":"<<o.k
             <<",\"resident_operands\":false,\"streamed_b\":false,\"streamed_a\":true,\"resident_operand\":\"B\",\"sparse_filter\":true,\"deferred_filter\":true"
             <<",\"overlapped_fold\":false,\"coalesced_fold\":false,\"gemm_includes_fold\":true,\"threshold_hits\":"<<reported_hits<<",\"tiles\":"<<reported_tiles
             <<",\"passes\":"<<windows<<",\"fused_stream_calls\":"<<windows<<",\"buffer_pool_warm\":"<<(meter.warm?"true":"false")
             <<",\"buffer_pool_before_bytes\":"<<retained<<",\"explicit_gpu_bytes\":"<<explicit_bytes<<",\"fold_buffer_bytes\":"<<folded_bytes
             <<",\"b_commit_mode\":\"panel\",\"b_commit_panel_bytes\":"<<std::min<size_t>(b_bytes,pearl_panel_b::panel_limit)
             <<",\"b_commit_value_leaves\":"<<(1+(b_bytes-1)/pearl_panel_b::chunk)
             <<",\"free_before_buffers\":"<<free_before<<",\"free_after_buffers\":"<<free_after<<",\"device_total_bytes\":"<<total
             <<",\"generate_commit_s\":"<<commits<<",\"regenerate_b_s\":0,\"regenerate_a_s\":"<<regen_seconds<<",\"noise_quantize_s\":"<<prepare_seconds
             <<",\"preload_s\":"<<commits+prepare_seconds+regen_seconds<<",\"ticket_wall_s\":"<<filter_seconds
             <<",\"gemm_ms\":"<<gemm_ms<<",\"fold_ms\":0,\"scan_wall_s\":"<<wall<<",\"kernel_tmac_s\":"<<kernel_rate
             <<",\"scan_equivalent_th_s\":"<<wall_rate<<",\"cublaslt_calls\":0,\"cublaslt_attempts\":0,\"cublaslt_fallback_calls\":0"
             <<",\"cutlass_fallback_calls\":0,\"native_fallback_calls\":0,\"cublaslt_workspace_bytes\":0,\"raw_product_buffer_bytes\":0"
             <<",\"arena_bytes\":"<<arena_bytes<<",\"job_scratch_bytes\":"<<scratch_bytes<<",\"filter_counter_bytes\":"<<extra
             <<",\"physical_matrix_kernel_launches\":"<<matrix.launches()<<",\"computed_output_cells\":"<<reported_cells
             <<",\"B_reuse_grid_N\":"<<direct_main::selected_grid()<<",\"A_strip_M_ctas\":"<<strip/256
             <<",\"batch_wait_mode\":\""<<(queue_slots<=1?"off":wait_mode==BatchWait::block?"block":wait_mode==BatchWait::early?"early85":"spin")<<"\""
             <<",\"batch_blocking_waits\":"<<blocked_batches<<",\"batch_early_sleeps\":"<<early_batches<<",\"batch_requested_sleep_s\":"<<requested_sleep_s
             <<",\"register_ticket_schedule\":\""<<(reg_mode==1?"control-store":reg_mode==2?"control-hash":"off")<<"\""
             <<",\"paired_k32_launches\":"<<matrix.paired_k32_calls()<<",\"paired_k32_column_width\":"<<(matrix.paired_k32_calls()?16:0)
             <<",\"paired_k32_mode\":"<<matrix.paired_k32_group()
             <<",\"wide_depth_k10240_certified_rows\":"<<(wide10240&&matrix.fold()==native_fold::Mode::paired?size_t(o.m)+o.n:0)
             <<",\"wide_depth_k\":"<<(wide?o.k:0)<<",\"wide_depth_k32_steps\":"<<(wide?o.k/32:0)
             <<",\"wide_depth_k64_stages\":"<<(wide?o.k/64:0)<<",\"wide_depth_launches\":"<<(wide?register_calls:0)
             <<",\"wide_ticket_cols\":"<<(wide?o.w:0)<<",\"wide_ticket_launches\":"<<(wide?register_calls:0)
             <<",\"register_ticket_matrix_calls\":"<<register_calls<<",\"register_ticket_tiles\":"<<(reg_mode==2?all_tiles:0)
             <<",\"filter_batch_slots\":"<<queue_slots<<",\"filter_batches\":"<<filter_batches
             <<",\"replayed_filter_slabs\":"<<replayed_slabs<<",\"replayed_dense_macs\":"<<replayed_cells*o.k
             <<",\"A_streamed_value_leaves\":"<<(direct_a?"true":"false")<<",\"A_commit_workspace_bytes\":"<<a_commit_workspace
             <<",\"A_commit_s\":"<<std::chrono::duration<double>(a_commit_end-b_commit_end).count()
             <<",\"B_commit_s\":"<<std::chrono::duration<double>(b_commit_end-commit_begin).count()
             <<",\"physical_a_strip_rows\":"<<strip<<",\"physical_a_strips\":"<<strips<<",\"persisting_l2_bytes\":"<<cache_bytes
             <<",\"prep_inputs\":\"leafvec\",\"prep_row_metadata_bytes\":"<<meta_bytes<<",\"direct_value_leaves\":true,\"regenerate_inside_quantize\":true"
             <<",\"prep_mix_variant\":"<<(packed&&leaf_packed::prefix_enabled(o.k)?5:0)
             <<",\"prep_B_prefix_batches\":"<<(packed&&leaf_packed::prefix_enabled(o.k)?leaf_packed::prefix_batches(0,o.n,o.k,batch):0)
             <<",\"prep_leaf_variant\":"<<(leaf13::enabled(o.k)?3:0)
             <<",\"prep_rescheduled_value_leaves\":"<<(!leaf13::enabled(o.k)?0ull:(b_bytes+(direct_a?a_bytes:0))/1024)
             <<",\"requested_native_fold\":\""<<native_fold::name(desired_fold)<<"\",\"actual_native_fold\":\""<<native_fold::name(matrix.fold())<<"\""
             <<",\"fold_domain_rows\":"<<(desired_fold==native_fold::Mode::canonical||!packed?0:size_t(o.m)+o.n)
             <<",\"resident_A_segment\":"<<(packed?128:0)<<",\"resident_B_segment\":"<<(packed?256:0)
             <<",\"resident_B_body_rows\":"<<body<<",\"resident_B_tail_rows\":"<<o.n-body
             <<",\"resident_pack_extra_device_bytes\":"<<(explicit_bytes-base_bytes)<<",\"raw_operand_cache_planes\":"<<int(cache_a)
             <<",\"A_XOF_in_quantization\":"<<(packed&&!cache_a?"true":"false")
             <<",\"noise_f_tables_built\":2,\"rect_fold_kernel\":\"fused\""
             <<",\"operand_mode\":\""<<pearl_jobgen::operand_mode_name(operand_mode)<<"\""
             <<",\"wide_kernel\":\""<<wk_name<<"\""
             <<",\"b_prep_s\":"<<b_prep_seconds
             <<(live_mode?(aborted?",\"aborted\":true":",\"aborted\":false"):"")
             <<"}\n";
    return 0;
}
}
