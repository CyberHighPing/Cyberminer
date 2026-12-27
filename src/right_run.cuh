#pragma once
#include <array>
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

inline int l2b_fused_panel_n(int k, int n, int w = 96) {
    const char* raw = std::getenv("PEARL_L2B_FUSED");
    if (!raw || !*raw || !std::strcmp(raw, "0") || !std::strcmp(raw, "off")) return 0;
    const int tn = (w == 112) ? 224 : 192;
    if (!std::strcmp(raw, "1") || !std::strcmp(raw, "auto") || !std::strcmp(raw, "on")) {
        int def = (w == 112)
            ? ((k >= 3840) ? 5376 : 10752)
            : ((k >= 6144) ? 3456 : ((k >= 2560) ? 6912 : ((k >= 1536) ? 13824 : 20736)));
        return std::min(def, n);
    }
    int v = std::atoi(raw);
    if (v < tn || (v % tn) != 0) throw std::invalid_argument("PEARL_L2B_FUSED must be off/auto or a positive multiple of tile_n");
    return std::min(v, n);
}

inline int run_l2b_fused(const Options& o, WorkerBufferCache* pool, int panel_n) {
    const int batch = std::max(4096, panel_n);
    const int tile_n = (o.w == 112) ? 224 : 192;
    const bool wide = o.h == 16 && (o.w == 48 || o.w == 96 || o.w == 112);
    const int operand_mode = pearl_jobgen::ablation_mode_host();
    if (!wide || operand_mode == 0 || o.native_job.empty() || !o.resident || !o.deferred ||
        o.variant != pearl_fused_stream::name || o.n % panel_n != 0 || panel_n % tile_n != 0 ||
        o.k > 8192 || (o.k % 256) != 0 || !pearl_geometry::supported_scan_depth(o.k) ||
        o.row_pad || o.k_major || o.fused || !o.dump.empty() || !o.lanes.empty() ||
        direct_main::paired_k32_setting() != 2 || direct_main::selected_grid() != 1)
        throw std::invalid_argument("PEARL_L2B_FUSED requires aligned analytic wide-ticket FP8 job");
    const auto start = Clock::now();
    CUDA(cudaSetDevice(o.device));
    CUDA(pearl_jobgen::sync_ablation_mode());
    static int s_l2b_prop_dev = -1;
    static cudaDeviceProp s_l2b_prop{};
    if (s_l2b_prop_dev != o.device) {
        CUDA(cudaGetDeviceProperties(&s_l2b_prop, o.device));
        s_l2b_prop_dev = o.device;
    }
    const cudaDeviceProp& dev = s_l2b_prop;
    const int hw_sms = dev.multiProcessorCount;
    const int gn = panel_n / tile_n;
    const int max_gm = (o.w == 112) ? 24 : 8;
    int grid_sms = hw_sms;
    int gm_step = 0;
    if (const char* gms = std::getenv("PEARL_L2B_GM"); gms && *gms && std::strcmp(gms, "auto") != 0) {
        const int req = std::atoi(gms);
        if (req < 1 || req > max_gm)
            throw std::invalid_argument("invalid PEARL_L2B_GM");
        if ((req * gn) % hw_sms == 0 && (o.m % (req * 256)) == 0) {
            gm_step = req;
        }
    }
    if (gm_step == 0) {
        // Multi-SM safe auto-selection (supports 30/36/48/70/84 SM RTX 50-series)
        for (int g_try = hw_sms; g_try >= 1 && gm_step == 0; --g_try) {
            const int step = g_try / std::gcd(gn, g_try);
            if (step >= 1 && step <= max_gm && (o.m % (step * 256)) == 0) {
                grid_sms = g_try;
                gm_step = step;
            }
        }
        if (gm_step == 0)
            throw std::invalid_argument("M is not divisible by any valid L2-B gm_step * 256 for this GPU SM count");
    }
    const int micro_rows = gm_step * 256;
    if ((o.m % micro_rows) != 0)
        throw std::invalid_argument("M must be a multiple of gm_step * 256 for PEARL_L2B_FUSED");
    const size_t b_panel_bytes = size_t(panel_n) * size_t(o.k);
    const size_t a_slot_bytes = size_t(micro_rows) * size_t(o.k);
    int ring_slots = (o.w == 112) ? 1 : ((b_panel_bytes + 3 * a_slot_bytes <= (28ull << 20)) ? 3 : 2);
    if (const char* rs = std::getenv("PEARL_L2B_RING"); rs && *rs) {
        ring_slots = std::atoi(rs);
        const int min_rs = (o.w == 112) ? 1 : 2;
        const int max_rs = (o.w == 112) ? 1 : 4;
        if (ring_slots < min_rs || ring_slots > max_rs) throw std::invalid_argument("invalid PEARL_L2B_RING");
    }
    const size_t a_ring_bytes = size_t(ring_slots) * a_slot_bytes;
    native_inputs::Plan job(o.native_job, o.m, o.n, o.k, o.h, o.w);
    const size_t arena_bytes = std::max({job.panel_b_storage(), job.panel_a_storage(),
                                         ((b_panel_bytes + 255) & ~size_t(255)) + a_ring_bytes});
    const size_t f_a_bytes = (size_t(o.k) * 32 + 255) & ~size_t(255);
    const size_t b_noise_bytes = (pearl_noise::scratch_bytes(o.k, batch) + 255) & ~size_t(255);
    const bool cache_ea_l2b = (o.w == 96 || o.w == 112) && direct_main::l2b_cache_ea_setting();
    static constexpr size_t kL2bSlots = 2;
    const size_t sync_stride_bytes = (o.w == 112)
        ? ((2u * size_t(gm_step * 16) * size_t(gn * 2) * 16 * sizeof(Word) + 255) & ~size_t(255))
        : size_t(2048);
    const size_t sync_bytes = kL2bSlots * sync_stride_bytes;
    const size_t ea_bytes = cache_ea_l2b ? ((size_t(o.m) * 32 + 255) & ~size_t(255)) : 0;
    const size_t meta_bytes = 2 * sizeof(prep_inputs::Row);
    const size_t scratch_bytes = f_a_bytes + b_noise_bytes + sync_bytes + ea_bytes + ((meta_bytes + 63) & ~size_t(63)) + 256;
    const size_t capacity = o.hit_capacity;
    const size_t extra = kL2bSlots * (capacity * sizeof(pearl_ticket::Hit) + sizeof(pearl_ticket::Count)) + sizeof(Word);
    const size_t base_bytes = arena_bytes + scratch_bytes + extra;
    if (base_bytes > pearl_pool::ceiling) throw std::runtime_error("fused L2-B exceeds VRAM ceiling");

    size_t free_before, total; CUDA(cudaMemGetInfo(&free_before, &total));
    const size_t available = pool ? pool->admission_available(o.device, free_before, total) : free_before;
    if (!pearl_pool::admit(base_bytes, 0, false, available).fits)
        throw std::runtime_error("too little free VRAM for fused L2-B");

    pearl_pool::Meter meter;
    const unsigned l2b_tag = (1u << 25) | (unsigned(cache_ea_l2b) << 24) | (unsigned(grid_sms & 255) << 16) | (unsigned(gn & 255) << 8) | (unsigned(gm_step & 15) << 4) | unsigned(ring_slots & 15);
    pearl_pool::Shape layout{o.device, {o.m, o.n, o.k, o.h, o.w, o.rows, o.cols, o.k, o.row_pad, o.hit_capacity},
                             {arena_bytes, 0, scratch_bytes, 0, 0, kL2bSlots * capacity, kL2bSlots, 1, 0}, l2b_tag, o.variant};
    if (pool) { meter = pool->previous_idle_release(); pool->match(&layout, meter); }
    const size_t retained = pool ? pool->retained() : 0;
    std::unique_ptr<RetainedScanPointers> owner;
    if (pool && pool->reuse) { meter.warm = pool->has(); owner = meter.warm ? pool->take() : std::make_unique<RetainedScanPointers>(); }
    auto take = [&](size_t i) { return owner ? owner->take(i) : nullptr; };
    auto* measure = pool ? &meter : nullptr;
    Buffer<Byte> arena(arena_bytes, take(0), measure), scratch(scratch_bytes, take(2), measure);
    Buffer<pearl_ticket::Hit> hits(kL2bSlots * capacity, take(6), measure);
    Buffer<pearl_ticket::Count> count(kL2bSlots, take(7), measure);
    Buffer<Word> invalid(1, take(8), measure);
    size_t free_after; CUDA(cudaMemGetInfo(&free_after, &total));

    Byte* b_panel = arena.ptr;
    Byte* a_ring = arena.ptr + ((b_panel_bytes + 255) & ~size_t(255));
    Byte* f_a_ptr = scratch.ptr;
    Byte* b_scratch = f_a_ptr + f_a_bytes;
    Word* sync_buf = reinterpret_cast<Word*>(b_scratch + b_noise_bytes);
    Byte* ea_table_ptr = cache_ea_l2b ? (reinterpret_cast<Byte*>(sync_buf) + sync_bytes) : nullptr;
    auto* meta_pair = reinterpret_cast<prep_inputs::Row*>(reinterpret_cast<Byte*>(sync_buf) + sync_bytes + ea_bytes);

    CUDA(cudaMemsetAsync(invalid.ptr, 0, sizeof(Word), nullptr));
    const auto commit_begin = Clock::now();
    proof_checkpoints::Planes cut_data;
    auto* cuts = proof_checkpoints::enabled() ? &cut_data : nullptr;
    const auto hb = job.commit_panel_b(arena.ptr, arena_bytes, nullptr, invalid.ptr, true, cuts);
    const auto b_commit_end = Clock::now();
    const auto ha = job.commit_stream_role(pearl_jobgen::Side::A, arena.ptr, arena_bytes, nullptr, invalid.ptr, true, cuts, nullptr);
    const auto a_commit_end = Clock::now();
    const auto state = job.bind(ha, hb);

    Word sum_a = 0, peak_a = 0, sum_b = 0, peak_b = 0;
    if (!analytic_fast::ensure_row_const(pearl_jobgen::Side::A, unsigned(o.k), job.generator_seed(), sum_a, peak_a) ||
        !analytic_fast::ensure_row_const(pearl_jobgen::Side::B, unsigned(o.k), job.generator_seed(), sum_b, peak_b))
        throw std::runtime_error("PEARL_L2B_FUSED requires uniform analytic row operand mode");
    bool ok_a = false, ok_b = false;
    const prep_inputs::Row h_meta_pair[2] = {
        pearl_prep::row_coefficients_host(sum_a, peak_a, o.k, ok_a),
        pearl_prep::row_coefficients_host(sum_b, peak_b, o.k, ok_b)
    };
    if (!ok_a || !ok_b) throw std::runtime_error("regenerated source failed the row policy");
    CUDA(cudaMemcpyAsync(meta_pair, h_meta_pair, sizeof(h_meta_pair), cudaMemcpyHostToDevice, nullptr));
    const prep_inputs::Row r_uni_a = h_meta_pair[0];
    if (!analytic_fast::ensure_arow_f32(unsigned(o.k), job.generator_seed(), r_uni_a.alpha))
        throw std::runtime_error("failed to upload pre-scaled alpha*row_a table");

    const auto ea = native_inputs::subkey(state.sa, "pearl/v4/FP8/noise-line");
    const auto fb = native_inputs::subkey(state.sb, "pearl/v4/FP8/noise-line");
    const auto ek = pearl_noise::key_from_bytes(native_inputs::bytes(ea));
    const auto fk = pearl_noise::key_from_bytes(native_inputs::bytes(fb));
    CUDA(pearl_noise::generate_table(fk, 0, 1, 0, o.k, f_a_ptr, nullptr));
    if (cache_ea_l2b) {
        CUDA(pearl_noise::generate_table(ek, 0, 0, 0, o.m, ea_table_ptr, nullptr));
    }

    paired_output::File output(o.out), roots(o.roots_out);
    std::istringstream header(job.ticket_header(state));
    pearl_ticket::SparseWire wire(header, o.m, o.n, o.k, o.h, o.w);
    const size_t tile_cols = size_t(o.n / o.w);
    const size_t panel_tcols = size_t(panel_n / o.w);
    const size_t all_tiles = size_t(o.m / o.h) * tile_cols;
    pearl_ticket::Coverage coverage(o.m / o.h, tile_cols, /*column_outer=*/true);
    wire.begin(output.file);
    const auto receipt = state.receipt();
    roots.file.write(reinterpret_cast<const char*>(receipt.data()), receipt.size());
    const size_t legacy_cols = (o.cols > 0 && o.cols <= o.n && (o.cols % o.w) == 0) ? size_t(o.cols / o.w) : tile_cols;
    native_width::CanonicalOrder<pearl_ticket::Hit> order(
        output.borrowed_staging_dir_fd(), o.m / o.h, tile_cols, panel_tcols, legacy_cols,
        all_tiles * 16 <= pearl_geometry::legacy_words);

    const bool live_mode = o.stream_hits || !o.cancel_file.empty();
    bool aborted = false, published_roots = false, published_cut = false;
    size_t streamed_hits = 0, filter_batches = 0, register_calls = 0;
    pearl_ticket::Index checked_tiles = 0;
    std::uint64_t checked_cells = 0;
    auto is_cancelled = [&]() -> bool {
        return !o.cancel_file.empty() && ::access(o.cancel_file.c_str(), F_OK) == 0;
    };
    auto ensure_live_roots = [&]() {
        if (roots.same_destination(output)) throw std::invalid_argument("root receipt and ticket output must be distinct");
        if (cuts && !published_cut) {
            paired_output::File checkpoint(o.roots_out + ".cut");
            job.write_cut(checkpoint.file, state, cut_data);
            checkpoint.seal(); checkpoint.preflight(); checkpoint.publish(); checkpoint.confirm();
            published_cut = true;
        }
        if (!published_roots) {
            roots.seal(); roots.preflight(); roots.publish(); roots.confirm();
            published_roots = true;
        }
    };
    auto emit_live_hits = [&](const pearl_ticket::Hit* items, size_t n) {
        if (!n) return;
        if (o.stream_hits) {
            ensure_live_roots();
            for (size_t j = 0; j < n; ++j) {
                std::cout << "{\"event\":\"hit\",\"tile\":" << items[j].tile
                          << ",\"fold\":\"" << hex_encode(items[j].fold, sizeof(items[j].fold))
                          << "\",\"digest\":\"" << hex_encode(items[j].digest, sizeof(items[j].digest))
                          << "\"}\n";
            }
            std::cout.flush();
        }
        streamed_hits += n;
    };

    struct L2bRingSlot {
        Event ev_b0, ev_b1, ev_g1;
        Event ev_cnt_done{cudaEventBlockingSync | cudaEventDisableTiming};
        Event ev_cleared{cudaEventDisableTiming};
        pearl_ticket::Slab slab{};
        size_t run_id = 0;
        int col0 = 0;
        int r0 = 0;
        int rows = 0;
        bool has_b_prep = false;
        bool is_panel_end = false;
        bool needs_clear_wait = false;
    };
    struct L2bPersistRt {
        int device = -1;
        size_t cap = 0;
        std::unique_ptr<Plan> matrix;
        std::unique_ptr<FoldStream> copy_stream;
        std::unique_ptr<PinnedHost<pearl_ticket::Count>> h_count;
        std::unique_ptr<PinnedHost<pearl_ticket::Hit>> h_hits;
        std::unique_ptr<std::array<L2bRingSlot, kL2bSlots>> ring;
        void ensure(int dev_id, size_t need_cap) {
            if (device != dev_id || !copy_stream) {
                if (copy_stream) cudaStreamSynchronize(copy_stream->value);
                matrix = std::make_unique<Plan>(true, false);
                copy_stream = std::make_unique<FoldStream>(true);
                h_count = std::make_unique<PinnedHost<pearl_ticket::Count>>(kL2bSlots);
                ring = std::make_unique<std::array<L2bRingSlot, kL2bSlots>>();
                h_hits.reset();
                cap = 0;
                device = dev_id;
            }
            if (cap < need_cap || !h_hits) {
                h_hits = std::make_unique<PinnedHost<pearl_ticket::Hit>>(need_cap);
                cap = need_cap;
            }
            matrix->reset_job();
            for (auto& sl : *ring) { sl.needs_clear_wait = false; }
        }
    };
    static L2bPersistRt s_l2b_rt;
    s_l2b_rt.ensure(o.device, capacity);
    auto& matrix = *s_l2b_rt.matrix;
    const auto desired_fold = native_fold::requested();
    matrix.certify_host_uniform(h_meta_pair[0], h_meta_pair[1], o.k, desired_fold, false);
    if (matrix.fold() != native_fold::Mode::paired)
        throw std::invalid_argument("PEARL_L2B_FUSED row metadata did not certify paired fold");
    const double commits = std::chrono::duration<double>(Clock::now() - commit_begin).count();
    auto& ring = *s_l2b_rt.ring;
    auto& copy_stream = *s_l2b_rt.copy_stream;
    auto& h_count = *s_l2b_rt.h_count;
    auto& h_hits = *s_l2b_rt.h_hits;
    double b_prep_seconds = 0.0, gemm_ms = 0.0, filter_seconds = 0.0;
    int chunk_rows = o.m;
    if (live_mode) {
        // Balanced chunk split: targets ~20 TMAC (~200 ms) without tiny tail slivers!
        const double panel_macs = double(o.m) * double(panel_n) * double(o.k);
        const int chunks = std::max(1, int((panel_macs + 1.0e13) / 2.0e13));
        const int raw = (o.m + chunks - 1) / chunks;
        chunk_rows = std::min(o.m, ((raw + micro_rows - 1) / micro_rows) * micro_rows);
    }
    if (const char* cr = std::getenv("PEARL_L2B_CHUNK"); cr && *cr) {
        int v = std::atoi(cr);
        if (v >= micro_rows && (v % micro_rows) == 0) chunk_rows = std::min(o.m, v);
    }
    size_t cache_bytes = 0;
    int panels_done = 0;
    {
        CacheWindow cache(b_panel, b_panel_bytes, dev, /*force_miss_normal=*/true);
        cache_bytes = cache.bytes();
        column_stream::DrainOnError drain{copy_stream.value};
        CUDA(cudaMemsetAsync(count.ptr, 0, kL2bSlots * sizeof(pearl_ticket::Count), nullptr));
        CUDA(cudaMemsetAsync(sync_buf, 0, sync_bytes, nullptr));

        int next_col0 = 0, next_r0 = 0, b_panel_col0 = -1;
        size_t head = 0, tail = 0, inflight = 0;

        auto launch_next = [&]() {
            const size_t s = tail;
            L2bRingSlot& sl = ring[s];
            const int col0 = next_col0;
            const int r0 = next_r0;
            const int rows = std::min(chunk_rows, o.m - r0);
            sl.has_b_prep = (r0 == 0);
            sl.is_panel_end = (r0 + rows >= o.m);
            sl.run_id = size_t(col0 / panel_n);
            sl.col0 = col0;
            sl.r0 = r0;
            sl.rows = rows;
            sl.slab = pearl_ticket::Slab{size_t(r0 / o.h), size_t(col0 / o.w), tile_cols, size_t(rows / o.h), panel_tcols};
            if (sl.needs_clear_wait) {
                CUDA(cudaStreamWaitEvent(nullptr, sl.ev_cleared.value, 0));
                sl.needs_clear_wait = false;
            }
            if (sl.has_b_prep) {
                CUDA(cudaEventRecord(sl.ev_b0.value));
                CUDA(leaf_packed::prepare(b_panel, panel_n, o.k, std::uint32_t(col0), panel_n,
                                          fk, fk, job.generator_seed(), batch, b_scratch, b_noise_bytes,
                                          meta_pair + 1, invalid.ptr, /*build_f=*/(col0 == 0), nullptr,
                                          nullptr, 0, /*wb_l2=*/true, tile_n));
                b_panel_col0 = col0;
            }
            CUDA(cudaEventRecord(sl.ev_b1.value));
            direct_main::L2bArgs la{};
            la.a_ring = a_ring; la.f_table = f_a_ptr; la.ea_table = ea_table_ptr;
            la.sync_buf = sync_buf + s * (sync_stride_bytes / sizeof(Word));
            la.ek = ek; la.r_uni = r_uni_a;
            la.num_strips = rows / micro_rows;
            la.ring_slots = ring_slots;
            la.gm_step = gm_step; la.gn = gn;
            la.first_row = r0;
            la.tiles_per_sm = (gm_step * gn) / grid_sms;
            la.stagger_ns = direct_main::l2b_stagger_ns_setting();
            la.swz = direct_main::l2b_swz_setting();
            matrix.run_wide_l2b(o.w, a_ring, b_panel, o.k, rows, panel_n, grid_sms, la,
                                col0, int(tile_cols), wire.job, hits.ptr + s * capacity, count.ptr + s, capacity);
            ++register_calls;
            CUDA(cudaEventRecord(sl.ev_g1.value));
            CUDA(cudaStreamWaitEvent(copy_stream.value, sl.ev_g1.value, 0));
            CUDA(cudaMemcpyAsync(h_count.ptr + s, count.ptr + s, sizeof(pearl_ticket::Count),
                                 cudaMemcpyDeviceToHost, copy_stream.value));
            CUDA(cudaEventRecord(sl.ev_cnt_done.value, copy_stream.value));

            next_r0 += rows;
            if (next_r0 >= o.m) { next_r0 = 0; next_col0 += panel_n; }
            tail = (tail + 1) % kL2bSlots;
            ++inflight;
        };

        auto retire_head = [&](bool collect_hits) {
            const size_t s = head;
            L2bRingSlot& sl = ring[s];
            CUDA(cudaEventSynchronize(sl.ev_cnt_done.value));
            if (sl.has_b_prep) {
                float bms = 0; CUDA(cudaEventElapsedTime(&bms, sl.ev_b0.value, sl.ev_b1.value));
                b_prep_seconds += double(bms) / 1000.0;
            }
            float gms = 0; CUDA(cudaEventElapsedTime(&gms, sl.ev_b1.value, sl.ev_g1.value));
            gemm_ms += double(gms);
            if (collect_hits && is_cancelled()) { aborted = true; collect_hits = false; }
            if (collect_hits) {
                const auto fb0 = Clock::now();
                const pearl_ticket::Count cnt = h_count.ptr[s];
                if (cnt > sl.slab.tile_rows * sl.slab.tile_cols) throw std::runtime_error("invalid ticket count in L2-B");
                if (cnt > 0) {
                    const pearl_ticket::Hit* src_hits = h_hits.ptr;
                    std::vector<pearl_ticket::Hit> ov_host;
                    if (cnt > capacity) {
                        // P0-3 overflow recovery: drain stream, ensure b_panel matches sl.col0, replay exact chunk!
                        CUDA(cudaStreamSynchronize(nullptr));
                        CUDA(cudaStreamSynchronize(copy_stream.value));
                        if (b_panel_col0 != sl.col0) {
                            CUDA(leaf_packed::prepare(b_panel, panel_n, o.k, std::uint32_t(sl.col0), panel_n,
                                                      fk, fk, job.generator_seed(), batch, b_scratch, b_noise_bytes,
                                                      meta_pair + 1, invalid.ptr, false, nullptr, nullptr, 0, true, tile_n));
                            b_panel_col0 = sl.col0;
                        }
                        Buffer<pearl_ticket::Hit> ov_dev{size_t(cnt)};
                        Buffer<pearl_ticket::Count> ov_cnt{1};
                        Buffer<Word> ov_sync{sync_stride_bytes / sizeof(Word)};
                        CUDA(cudaMemsetAsync(ov_cnt.ptr, 0, sizeof(pearl_ticket::Count), nullptr));
                        CUDA(cudaMemsetAsync(ov_sync.ptr, 0, sync_stride_bytes, nullptr));
                        direct_main::L2bArgs la_ov{};
                        la_ov.a_ring = a_ring; la_ov.f_table = f_a_ptr; la_ov.ea_table = ea_table_ptr;
                        la_ov.sync_buf = ov_sync.ptr; la_ov.ek = ek; la_ov.r_uni = r_uni_a;
                        la_ov.num_strips = sl.rows / micro_rows; la_ov.ring_slots = ring_slots;
                        la_ov.gm_step = gm_step; la_ov.gn = gn; la_ov.first_row = sl.r0;
                        la_ov.tiles_per_sm = (gm_step * gn) / grid_sms; la_ov.stagger_ns = 0; la_ov.swz = direct_main::l2b_swz_setting();
                        matrix.run_wide_l2b(o.w, a_ring, b_panel, o.k, sl.rows, panel_n, grid_sms, la_ov,
                                            sl.col0, int(tile_cols), wire.job, ov_dev.ptr, ov_cnt.ptr, size_t(cnt),
                                            /*count_cells=*/false);
                        pearl_ticket::Count chk = 0;
                        CUDA(cudaMemcpy(&chk, ov_cnt.ptr, sizeof(chk), cudaMemcpyDeviceToHost));
                        if (chk != cnt) throw std::runtime_error("inconsistent L2-B replayed ticket count");
                        ov_host.resize(size_t(cnt));
                        CUDA(cudaMemcpy(ov_host.data(), ov_dev.ptr, size_t(cnt) * sizeof(pearl_ticket::Hit), cudaMemcpyDeviceToHost));
                        if (next_r0 > 0 && next_col0 < o.n && b_panel_col0 != next_col0) {
                            CUDA(leaf_packed::prepare(b_panel, panel_n, o.k, std::uint32_t(next_col0), panel_n,
                                                      fk, fk, job.generator_seed(), batch, b_scratch, b_noise_bytes,
                                                      meta_pair + 1, invalid.ptr, false, nullptr, nullptr, 0, true, tile_n));
                            b_panel_col0 = next_col0;
                        }
                        std::sort(ov_host.begin(), ov_host.end(),
                                  [](const pearl_ticket::Hit& x, const pearl_ticket::Hit& y) { return x.tile < y.tile; });
                        src_hits = ov_host.data();
                    } else {
                        CUDA(cudaMemcpyAsync(h_hits.ptr, hits.ptr + s * capacity, size_t(cnt) * sizeof(pearl_ticket::Hit),
                                             cudaMemcpyDeviceToHost, copy_stream.value));
                        CUDA(cudaStreamSynchronize(copy_stream.value));
                        std::sort(h_hits.ptr, h_hits.ptr + cnt,
                                  [](const pearl_ticket::Hit& x, const pearl_ticket::Hit& y) { return x.tile < y.tile; });
                    }
                    for (size_t j = 0; j < cnt; ++j) {
                        const auto tr = src_hits[j].tile / tile_cols;
                        const auto tc = src_hits[j].tile % tile_cols;
                        if (tr < sl.slab.tile_row0 || tr - sl.slab.tile_row0 >= sl.slab.tile_rows ||
                            tc < sl.slab.tile_col0 || tc - sl.slab.tile_col0 >= sl.slab.tile_cols ||
                            (j && src_hits[j - 1].tile >= src_hits[j].tile))
                            throw std::runtime_error("unexpected L2-B ticket location");
                    }
                    order.append(sl.run_id, src_hits, size_t(cnt));
                    if (live_mode) emit_live_hits(src_hits, size_t(cnt));
                }
                filter_seconds += std::chrono::duration<double>(Clock::now() - fb0).count();
                if (!coverage.append(sl.slab)) throw std::runtime_error("overlapping or incomplete L2-B coverage");
                checked_tiles += sl.slab.tile_rows * sl.slab.tile_cols;
                checked_cells += std::uint64_t(sl.rows) * panel_n;
                ++filter_batches;
                if (sl.is_panel_end) ++panels_done;
            }
            CUDA(cudaMemsetAsync(count.ptr + s, 0, sizeof(pearl_ticket::Count), copy_stream.value));
            CUDA(cudaMemsetAsync(sync_buf + s * (sync_stride_bytes / sizeof(Word)), 0, sync_stride_bytes, copy_stream.value));
            CUDA(cudaEventRecord(sl.ev_cleared.value, copy_stream.value));
            sl.needs_clear_wait = true;
            head = (head + 1) % kL2bSlots;
            --inflight;
        };

        if (is_cancelled()) {
            aborted = true;
        } else {
            while (next_col0 < o.n && inflight < kL2bSlots) {
                if (is_cancelled()) { aborted = true; break; }
                launch_next();
            }
            while (inflight > 0) {
                if (!aborted && is_cancelled()) aborted = true;
                retire_head(!aborted);
                if (!aborted && next_col0 < o.n) {
                    if (is_cancelled()) aborted = true;
                    else launch_next();
                }
            }
        }
        // P0-2: ALWAYS drain copy_stream before releasing/reusing arena/scratch/sync_buf!
        if (aborted) CUDA(cudaStreamSynchronize(nullptr));
        CUDA(cudaStreamSynchronize(copy_stream.value));
        for (auto& sl : ring) sl.needs_clear_wait = false;
        Word bad = 0; CUDA(cudaMemcpy(&bad, invalid.ptr, sizeof(bad), cudaMemcpyDeviceToHost));
        if (bad) throw std::runtime_error("regenerated source failed the row policy");
    }
    if (!aborted) {
        if (!coverage.complete() || matrix.cells() != std::uint64_t(o.m) * o.n)
            throw std::runtime_error("incomplete dense L2-B work");
        order.emit([&](const auto* items, size_t n) { wire.append(output.file, items, n); });
        wire.finish(output.file, coverage);
        if (cuts && wire.hits() && !published_cut) {
            paired_output::File checkpoint(o.roots_out + ".cut");
            job.write_cut(checkpoint.file, state, cut_data);
            checkpoint.seal(); checkpoint.preflight(); checkpoint.publish(); checkpoint.confirm();
            published_cut = true;
        }
        if (!published_roots) paired_output::finish(roots, output);
        else { output.seal(); output.preflight(); output.publish(); output.confirm(); }
    }
    const bool keep_pool = (!wire.hits() && !streamed_hits) || cuts != nullptr;
    if (owner && keep_pool) {
        owner->ptrs = {arena.detach(), nullptr, scratch.detach(), nullptr, nullptr, nullptr, hits.detach(), count.detach(), invalid.detach(), nullptr};
        pool->keep(std::move(layout), false, base_bytes, std::move(owner));
    } else { invalid.reset(); count.reset(); hits.reset(); scratch.reset(); arena.reset(); }
    const double wall = std::chrono::duration<double>(Clock::now() - start).count();
    const auto reported_cells = aborted ? checked_cells : matrix.cells();
    const auto reported_tiles = aborted ? checked_tiles : coverage.scanned();
    const auto macs = reported_cells * o.k;
    const auto windows = (o.rows > 0 && o.cols > 0) ? (reported_cells / (std::uint64_t(o.rows) * o.cols)) : 0ull;
    const auto reported_hits = aborted ? pearl_ticket::Index(streamed_hits) : wire.hits();
    const double kernel_rate = gemm_ms > 0.0 ? double(matrix.cells() * o.k) / gemm_ms / 1e9 : 0.0;
    const double wall_rate = wall > 0.0 ? double(macs) / wall / 1e12 : 0.0;
    const char* wk_name = direct_main::wide_kernel_name(direct_main::wide_kernel_setting(), o.k);
    std::cout << std::setprecision(10) << "{\"device\":\"" << dev.name << "\",\"mode\":\"native_job\",\"variant\":\"" << o.variant
              << "\",\"m\":" << o.m << ",\"n\":" << o.n << ",\"k\":" << o.k << ",\"tile_h\":" << o.h << ",\"tile_w\":" << o.w
              << ",\"rows_per_pass\":" << o.rows << ",\"cols_per_pass\":" << o.cols << ",\"k_per_pass\":" << o.k
              << ",\"row_pitch_bytes\":" << o.k
              << ",\"resident_operands\":false,\"streamed_b\":false,\"streamed_a\":true,\"resident_operand\":\"B-L2-fused\""
              << ",\"sparse_filter\":true,\"deferred_filter\":true,\"overlapped_fold\":false,\"coalesced_fold\":false,\"gemm_includes_fold\":true"
              << ",\"l2b_panel_n\":" << panel_n << ",\"l2b_gm_step\":" << gm_step
              << ",\"l2b_ring_slots\":" << ring_slots << ",\"l2b_panels\":" << panels_done
              << ",\"threshold_hits\":" << reported_hits << ",\"tiles\":" << reported_tiles
              << ",\"passes\":" << windows << ",\"fused_stream_calls\":" << windows
              << ",\"buffer_pool_warm\":" << (meter.warm ? "true" : "false")
              << ",\"buffer_pool_before_bytes\":" << retained << ",\"explicit_gpu_bytes\":" << base_bytes
              << ",\"arena_bytes\":" << arena_bytes << ",\"job_scratch_bytes\":" << scratch_bytes << ",\"filter_counter_bytes\":" << extra
              << ",\"fold_buffer_bytes\":0,\"raw_product_buffer_bytes\":0"
              << ",\"cublaslt_calls\":0,\"cublaslt_attempts\":0,\"cublaslt_fallback_calls\":0"
              << ",\"cutlass_fallback_calls\":0,\"native_fallback_calls\":0,\"cublaslt_workspace_bytes\":0"
              << ",\"free_before_buffers\":" << free_before << ",\"free_after_buffers\":" << free_after << ",\"device_total_bytes\":" << total
              << ",\"generate_commit_s\":" << commits << ",\"regenerate_b_s\":0,\"noise_quantize_s\":" << b_prep_seconds << ",\"b_prep_s\":" << b_prep_seconds
              << ",\"preload_s\":" << (commits + b_prep_seconds) << ",\"ticket_wall_s\":" << filter_seconds
              << ",\"gemm_ms\":" << gemm_ms << ",\"fold_ms\":0,\"scan_wall_s\":" << wall
              << ",\"kernel_tmac_s\":" << kernel_rate << ",\"scan_equivalent_th_s\":" << wall_rate
              << ",\"A_commit_s\":" << std::chrono::duration<double>(a_commit_end - b_commit_end).count()
              << ",\"B_commit_s\":" << std::chrono::duration<double>(b_commit_end - commit_begin).count()
              << ",\"persisting_l2_bytes\":" << cache_bytes << ",\"physical_matrix_kernel_launches\":" << register_calls
              << ",\"filter_batches\":" << filter_batches
              << ",\"computed_output_cells\":" << reported_cells
              << ",\"requested_native_fold\":\"" << native_fold::name(desired_fold) << "\",\"actual_native_fold\":\"" << native_fold::name(matrix.fold()) << "\""
              << ",\"rect_fold_kernel\":\"fused\",\"operand_mode\":\"" << pearl_jobgen::operand_mode_name(operand_mode)
              << "\",\"wide_kernel\":\"l2b-" << wk_name << "\""
              << ",\"smem_load\":\"" << (analytic_fast::lds128_mode_enabled() ? "lds128" : "ldsm4")
              << "\",\"tma_hint\":" << analytic_fast::tma_hint_setting()
              << (live_mode ? (aborted ? ",\"aborted\":true" : ",\"aborted\":false") : "")
              << "}\n";
    return 0;
}

inline int run(const Options& o,WorkerBufferCache* pool) {
    if (const int pn = l2b_fused_panel_n(o.k, o.n, o.w); pn > 0) {
        return run_l2b_fused(o, pool, pn);
    }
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
    static int s_p3_prop_dev = -1;
    static cudaDeviceProp s_p3_prop{};
    if (s_p3_prop_dev != o.device) {
        CUDA(cudaGetDeviceProperties(&s_p3_prop, o.device));
        s_p3_prop_dev = o.device;
    }
    const cudaDeviceProp& dev = s_p3_prop;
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
    static int s_p3_plan_dev=-1;
    static bool s_p3_plan_packed=false, s_p3_plan_pair=false;
    static std::unique_ptr<Plan> s_p3_plan;
    if(!s_p3_plan || s_p3_plan_dev!=o.device || s_p3_plan_packed!=packed || s_p3_plan_pair!=pair_columns){
        s_p3_plan=std::make_unique<Plan>(packed,pair_columns);
        s_p3_plan_dev=o.device; s_p3_plan_packed=packed; s_p3_plan_pair=pair_columns;
    }
    Plan& matrix=*s_p3_plan;
    matrix.reset_job();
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
    if(direct_main::paired_k32_setting() && (reg_mode!=2 || ((o.k!=2048 && o.k!=6144 && o.k!=13312 && o.k!=16384) && !(wide && pearl_geometry::supported_scan_depth(o.k) && o.k!=13312))))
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
    static int s_b_dev=-1;
    static cudaEvent_t s_b0=nullptr,s_b1=nullptr;
    bool b_ev_used=false;
    if(fast_prep_on && packed){
        if(!s_b0 || s_b_dev!=o.device){
            if(s_b0){cudaEventDestroy(s_b0);s_b0=nullptr;}
            if(s_b1){cudaEventDestroy(s_b1);s_b1=nullptr;}
            CUDA(cudaEventCreate(&s_b0));CUDA(cudaEventCreate(&s_b1));
            s_b_dev=o.device;
        }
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
        const bool pin_b_l2 = (b_bytes <= (28ull << 20));
        CacheWindow cache(pin_b_l2?b:a,pin_b_l2?b_bytes:stage_bytes,dev,pin_b_l2);cache_bytes=cache.bytes();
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
                if(wide && analytic_fast::lds128_mode_enabled()){
                    pearl_ticket::Count need=0;
                    CUDA(cudaMemcpy(&need,counter,sizeof(need),cudaMemcpyDeviceToHost));
                    Buffer<pearl_ticket::Hit> ov_dev{size_t(need)};
                    Buffer<pearl_ticket::Count> ov_cnt{1};
                    CUDA(cudaMemsetAsync(ov_cnt.ptr,0,sizeof(pearl_ticket::Count),nullptr));
                    replay_matrix->run_wide_ticket(o.w,false,a,b,folded,o.k,rows,o.n,first,wire.job,ov_dev.ptr,ov_cnt.ptr,size_t(need));
                    pearl_ticket::Count chk=0;
                    CUDA(cudaMemcpy(&chk,ov_cnt.ptr,sizeof(chk),cudaMemcpyDeviceToHost));
                    if(chk!=need)throw std::runtime_error("inconsistent lds128 replayed ticket count");
                    std::vector<pearl_ticket::Hit> ov_h(static_cast<size_t>(need));
                    CUDA(cudaMemcpy(ov_h.data(),ov_dev.ptr,size_t(need)*sizeof(pearl_ticket::Hit),cudaMemcpyDeviceToHost));
                    std::sort(ov_h.begin(),ov_h.end(),[](const pearl_ticket::Hit& x,const pearl_ticket::Hit& y){return x.tile<y.tile;});
                    emit(ov_h.data(),size_t(need));
                }else{
                    if(wide)replay_matrix->run_wide_ticket(o.w,true,a,b,folded,o.k,rows,o.n,first,wire.job,nullptr,nullptr,0);
                    else if(single_paired)replay_matrix->run_reg(1,a,b,folded,o.k,rows,o.n,first,wire.job,nullptr,nullptr,0);
                    else replay_matrix->run(a,b,folded,o.k,rows,o.n);
                    CUDA(pearl_ticket::filter_slab(folded,slab,wire.job,ticket_area,counter,capacity,nullptr,emit));
                }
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
            static int s_lean_dev=-1;
            static std::vector<cudaEvent_t> s_lean_ev;
            if(lean_ev && s_lean_dev!=o.device){
                for(auto ev:s_lean_ev) if(ev) cudaEventDestroy(ev);
                s_lean_ev.clear();
                s_lean_dev=o.device;
            }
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
                if(wide && analytic_fast::lds128_mode_enabled()){
                    pearl_ticket::Count need=0;
                    CUDA(cudaMemcpy(&need,counter,sizeof(need),cudaMemcpyDeviceToHost));
                    Buffer<pearl_ticket::Hit> ov_dev{size_t(need)};
                    Buffer<pearl_ticket::Count> ov_cnt{1};
                    CUDA(cudaMemsetAsync(ov_cnt.ptr,0,sizeof(pearl_ticket::Count),nullptr));
                    replay_matrix->run_wide_ticket(o.w,false,a,b,folded,o.k,rows,o.n,first,wire.job,ov_dev.ptr,ov_cnt.ptr,size_t(need));
                    pearl_ticket::Count chk=0;
                    CUDA(cudaMemcpy(&chk,ov_cnt.ptr,sizeof(chk),cudaMemcpyDeviceToHost));
                    if(chk!=need)throw std::runtime_error("inconsistent lds128 replayed ticket count");
                    std::vector<pearl_ticket::Hit> ov_h(static_cast<size_t>(need));
                    CUDA(cudaMemcpy(ov_h.data(),ov_dev.ptr,size_t(need)*sizeof(pearl_ticket::Hit),cudaMemcpyDeviceToHost));
                    std::sort(ov_h.begin(),ov_h.end(),[](const pearl_ticket::Hit& x,const pearl_ticket::Hit& y){return x.tile<y.tile;});
                    emit(ov_h.data(),size_t(need));
                }else{
                    if(wide)replay_matrix->run_wide_ticket(o.w,true,a,b,folded,o.k,rows,o.n,first,wire.job,nullptr,nullptr,0);
                    else if(single_paired)replay_matrix->run_reg(1,a,b,folded,o.k,rows,o.n,first,wire.job,nullptr,nullptr,0);
                    else replay_matrix->run(a,b,folded,o.k,rows,o.n);
                    CUDA(pearl_ticket::filter_slab(folded,slab,wire.job,ticket_area,counter,capacity,nullptr,emit));
                }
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
             <<",\"smem_load\":\""<<(analytic_fast::lds128_mode_enabled()?"lds128":"ldsm4")<<"\""
             <<",\"tma_hint\":"<<analytic_fast::tma_hint_setting()
             <<",\"b_prep_s\":"<<b_prep_seconds
             <<(live_mode?(aborted?",\"aborted\":true":",\"aborted\":false"):"")
             <<"}\n";
    return 0;
}
}
