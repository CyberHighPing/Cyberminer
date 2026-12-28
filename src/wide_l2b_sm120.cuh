#pragma once

// Fused persistent L2-resident-B wide-ticket kernels for SM120a (v0.5.0).
// - Zero-bubble warp-8 TMA producer (defers done_buf[prev_slot] release until empty[S-1] of next strip).
// - 3-warp balanced wg2 A-strip quantization across subpartitions 1, 2, 3 (warps 9, 10, 11).
// - CachedEa=true (default for w=96): reads once-per-job precomputed E_A table (o.m * 32 B,
//   eliminating 99.8% of redundant E_A generation across macro-panels while keeping 20 KiB f_table L1-pinned).
// - CachedEa=false (PEARL_L2B_CACHE_EA=0 or w=48): pure 0% DRAM / ~28 MB VRAM on-the-fly E_A generation.
// All variants compile strictly to REG:168 STACK:0 LOCAL:0 (232 consumer / 32 producer+wg2).

__device__ __forceinline__ Word l2b_ld_acq_u32(const Word* p) {
    Word v;
    asm volatile("ld.global.acquire.gpu.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ Word l2b_ld_cg_u32(const Word* p) {
    Word v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void l2b_fence_acq_gpu() {
    asm volatile("fence.acquire.gpu;" ::: "memory");
}

__device__ __forceinline__ void l2b_atom_rel_inc(Word* p) {
    asm volatile("red.global.release.gpu.add.u32 [%0], 1;" :: "l"(p) : "memory");
}

__device__ __forceinline__ void wg2_gen_ea_row(
        const pearl_noise::Key& ek, Word row_idx, int lane, Word& out_lo, Word& out_hi) {
    const int col = lane & 3;
    const int base = lane & ~3;
    const Word m0 = row_idx << 16;
    const Word m1 = row_idx >> 16;
    Word a = ek.word[col];
    Word b = ek.word[4 + col];
    Word c = (col & 2) ? ((col & 1) ? 0xa54ff53au : 0x3c6ef372u)
                       : ((col & 1) ? 0xbb67ae85u : 0x6a09e667u);
    Word d = (col == 2) ? 64u : ((col == 3) ? 27u : 0u);
#pragma unroll 1
    for (int r = 0; r < 7; ++r) {
        const unsigned i0 = sm120_b3_sched[r][2 * col];
        const unsigned i1 = sm120_b3_sched[r][2 * col + 1];
        const Word x0 = (i0 == 0u) ? m0 : ((i0 == 1u) ? m1 : 0u);
        const Word y0 = (i1 == 0u) ? m0 : ((i1 == 1u) ? m1 : 0u);
        pearl_ticket::detail::mix(a, b, c, d, x0, y0);
        b = __shfl_sync(0xffffffffu, b, base + ((col + 1) & 3));
        c = __shfl_sync(0xffffffffu, c, base + ((col + 2) & 3));
        d = __shfl_sync(0xffffffffu, d, base + ((col + 3) & 3));
        const unsigned j0 = sm120_b3_sched[r][8 + 2 * col];
        const unsigned j1 = sm120_b3_sched[r][8 + 2 * col + 1];
        const Word x1 = (j0 == 0u) ? m0 : ((j0 == 1u) ? m1 : 0u);
        const Word y1 = (j1 == 0u) ? m0 : ((j1 == 1u) ? m1 : 0u);
        pearl_ticket::detail::mix(a, b, c, d, x1, y1);
        b = __shfl_sync(0xffffffffu, b, base + ((col + 3) & 3));
        c = __shfl_sync(0xffffffffu, c, base + ((col + 2) & 3));
        d = __shfl_sync(0xffffffffu, d, base + ((col + 1) & 3));
    }
    const Word lo = a ^ c;
    const Word hi = b ^ d;
    Word sum = 0u;
    const Word mlo = (lo & 0x7f7f7f7fu) + 0x01010101u;
    const Word mhi = (hi & 0x7f7f7f7fu) + 0x01010101u;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(sum) : "r"(mlo), "r"(mlo), "r"(sum));
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(sum) : "r"(mhi), "r"(mhi), "r"(sum));
    sum += __shfl_xor_sync(0xffffffffu, sum, 1, 4);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2, 4);
    const float denom = pearl_prep::bf_round(float(pearl_noise::fast_floor_sqrt_29(sum << 10)));
    const float gain = pearl_prep::bf_round(__fdiv_rn(8192.f, denom));
    // Low-register packing keeps 32-reg wg2 (CachedEa=false) at STACK:0 LOCAL:0.
    Word p0 = 0u, p1 = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const Word u0 = (lo >> (8 * i)) & 255u;
        const int a0_ = int((u0 & 127u) + 1u);
        const float x0_ = float((u0 & 128u) ? -a0_ : a0_);
        p0 |= Word(pearl_prep::e4m3(pearl_prep::bf_round(x0_ * gain))) << (8 * i);
        const Word u1 = (hi >> (8 * i)) & 255u;
        const int a1_ = int((u1 & 127u) + 1u);
        const float x1_ = float((u1 & 128u) ? -a1_ : a1_);
        p1 |= Word(pearl_prep::e4m3(pearl_prep::bf_round(x1_ * gain))) << (8 * i);
    }
    out_lo = p0;
    out_hi = p1;
}

struct L2bArgs {
    Byte* a_ring;
    const Byte* f_table;
    const Byte* ea_table; // precomputed once per job (o.m * 32 B) when PEARL_L2B_CACHE_EA=1; nullptr otherwise
    Word* sync_buf;       // ready[4] at stride 32 words, done[4] at offset 128 words + stride 32 words
    pearl_noise::Key ek;
    pearl_prep::Row r_uni;
    int num_strips;
    int ring_slots;
    int gm_step;
    int gn;
    int first_row;
    int tiles_per_sm;
    int stagger_ns;
    int swz;
};

__device__ __forceinline__ void l2b_map_tile(
        int s, int u, int cta, int grid, const L2bArgs& la, int& trow, int& tcol) {
    const int u_eff = (la.swz >= 1 && (s & 1)) ? (la.tiles_per_sm - 1 - u) : u;
    if (la.swz == 3 && grid == 36 && (la.gm_step % 4) == 0 && (la.gn % 9) == 0) {
        const int n_cblk = la.gn / 9; const int rg = u_eff / n_cblk;
        trow = rg * 4 + (cta & 3); tcol = (u_eff - rg * n_cblk) * 9 + (cta >> 2); return;
    }
    if (la.swz == 4 && grid == 36 && (la.gm_step % 3) == 0 && (la.gn % 12) == 0) {
        const int c_loc = cta / 3; const int n_cblk = la.gn / 12; const int rg = u_eff / n_cblk;
        trow = rg * 3 + (cta - c_loc * 3); tcol = (u_eff - rg * n_cblk) * 12 + c_loc; return;
    }
    if (la.swz == 2 && grid == 36 && (la.gm_step % 2) == 0 && (la.gn % 18) == 0) {
        const int n_cblk = la.gn / 18; const int rg = u_eff / n_cblk;
        trow = rg * 2 + (cta & 1); tcol = (u_eff - rg * n_cblk) * 18 + (cta >> 1); return;
    }
    const int lid = u_eff * grid + cta; trow = lid / la.gn; tcol = lid - trow * la.gn;
}

template<bool CachedEa, bool Coalesced = false>
__device__ __forceinline__ void wg2_prep_one_strip(
        const L2bArgs& la, int s, int slot, int gen, int k,
        int cta, int grid, int local_wid, int lane) {
    if (gen > 0) {
        if (local_wid == 0) {
            if (lane == 0) {
                const Word need = Word(gen) * Word(grid);
                const Word* dp = la.sync_buf + 128 + slot * 32;
                unsigned ns = 128u;
                while (l2b_ld_cg_u32(dp) < need) {
                    asm volatile("nanosleep.u32 %0;" :: "r"(ns));
                    if (ns < 32768u) ns <<= 1;
                }
                while (l2b_ld_acq_u32(dp) < need) {}
            }
        }
        asm volatile("bar.sync 1, 96;" ::: "memory");
    }
    const int num_warps = grid * 3;
    const int total_rg = la.gm_step * 16;
    const int n_cb = k >> 6;
    const int w_per_rg = (num_warps >= total_rg * 6 && (n_cb % 6) == 0) ? 6
                       : ((num_warps >= total_rg * 4 && (n_cb % 4) == 0) ? 4
                       : ((num_warps >= total_rg * 3 && (n_cb % 3) == 0) ? 3
                       : ((num_warps >= total_rg * 2 && (n_cb % 2) == 0) ? 2 : 1)));
    const int total_slots = total_rg * w_per_rg;

#pragma unroll 1
    for (int rg_slot = cta * 3 + local_wid; rg_slot < total_slots; rg_slot += num_warps) {
        const int sub = rg_slot / total_rg;
        const int rg = rg_slot - sub * total_rg;
        const Word r_idx0 = Word(la.first_row + s * la.gm_step * 256 + rg * 16 + (lane >> 2));
        Word a0, a1, a2, a3;
        if constexpr (CachedEa) {
            const Byte* ep = la.ea_table + size_t(r_idx0) * 32u + size_t((lane & 3) * 4);
            if constexpr (Coalesced) {
                // Streaming evict-first loads prevent 32+ MiB ea_table from evicting L2-pinned B_panel.
                asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(a0) : "l"(ep));
                asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(a2) : "l"(ep + 16u));
                asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(a1) : "l"(ep + 256u));
                asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(a3) : "l"(ep + 272u));
            } else {
                a0 = __ldg(reinterpret_cast<const Word*>(ep));
                a2 = __ldg(reinterpret_cast<const Word*>(ep + 16u));
                a1 = __ldg(reinterpret_cast<const Word*>(ep + 256u));
                a3 = __ldg(reinterpret_cast<const Word*>(ep + 272u));
            }
        } else {
            wg2_gen_ea_row(la.ek, r_idx0, lane, a0, a2);
            wg2_gen_ea_row(la.ek, r_idx0 + 8u, lane, a1, a3);
        }
        const int cb_beg = (sub * n_cb) / w_per_rg;
        const int cb_end = ((sub + 1) * n_cb) / w_per_rg;
        const Word base_row = Word((slot * la.gm_step * 256 + ((rg * 16) & ~255)) * k)
                            + Word(((rg * 16) & 255) + (lane >> 2)) * 128u;
        const int j_tot = (cb_end - cb_beg) * 8;
        const int col0_base = cb_beg << 6;
        if (j_tot > 0) {
            Word foff = Word(col0_base + (lane >> 2)) * 32u + Word((lane & 3) * 4);
            Word bf0 = 0u, bf1 = 0u;
            if constexpr (!Coalesced) {
                bf0 = __ldg(reinterpret_cast<const Word*>(la.f_table + foff));
                bf1 = __ldg(reinterpret_cast<const Word*>(la.f_table + foff + 16u));
            }
            Word r0_lo = 0u, r0_hi = 0u, r1_lo = 0u, r1_hi = 0u;
#pragma unroll 1
            for (int jt = 0; jt < j_tot; ++jt) {
                const int col_g = col0_base + (jt << 3);
                if constexpr (Coalesced) {
                    bf0 = __ldg(reinterpret_cast<const Word*>(la.f_table + foff));
                    bf1 = __ldg(reinterpret_cast<const Word*>(la.f_table + foff + 16u));
                    foff += 256u;
                }
                float v0, v1, v2, v3;
                const float zf = 0.f;
                constexpr Word alpha = 0xfeu, beta = 0x0u;
                constexpr unsigned short sel = 0;
                asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                             "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10},{%11},{%13,%13},{%12},{%13,%13};"
                             :"=f"(v0),"=f"(v1),"=f"(v2),"=f"(v3)
                             :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(bf0),"r"(bf1),"f"(zf),"r"(alpha),"r"(beta),"h"(sel));
                if constexpr (!Coalesced) {
                    if (jt + 1 < j_tot) {
                        foff += 256u;
                        bf0 = __ldg(reinterpret_cast<const Word*>(la.f_table + foff));
                        bf1 = __ldg(reinterpret_cast<const Word*>(la.f_table + foff + 16u));
                    }
                }
                const float2 ar = analytic_fast::g_arow_a[unsigned(col_g >> 1) + unsigned(lane & 3)];
                if constexpr (Coalesced) {
                    // Transpose 4 consecutive 8B sub-rows into full 32B-aligned contiguous L2 sectors (4x fewer STG/XBAR writes).
                    // Serialize half-0 and half-1 to keep live pressure strictly <= 32 regs (STACK:0 in setmaxnreg 32!).
                    const int q = lane & 3;
                    const int b4 = lane & ~3;
                    const int s4 = jt & 3;
                    {
                        const float lo0 = __fmaf_rn(v0, la.r_uni.beta, ar.x);
                        const float hi0 = __fmaf_rn(v1, la.r_uni.beta, ar.y);
                        const Word fb0 = __shfl_sync(0xffffffffu, __float_as_uint(lo0), lane & ~1);
                        const Word p0 = Word(finite_mix::finish_pair(lo0, hi0, ((~fb0) & 0x7000u) != 0u, la.r_uni));
                        const Word w0l = p0 | (__shfl_xor_sync(0xffffffffu, p0, 1) << 16);
                        const Word w0h = __shfl_xor_sync(0xffffffffu, w0l, 2);
                        const Word g0l = __shfl_sync(0xffffffffu, w0l, b4);
                        const Word g0h = __shfl_sync(0xffffffffu, w0h, b4);
                        if (q == s4) { r0_lo = g0l; r0_hi = g0h; }
                    }
                    {
                        const float lo1 = __fmaf_rn(v2, la.r_uni.beta, ar.x);
                        const float hi1 = __fmaf_rn(v3, la.r_uni.beta, ar.y);
                        const Word fb1 = __shfl_sync(0xffffffffu, __float_as_uint(lo1), lane & ~1);
                        const Word p1 = Word(finite_mix::finish_pair(lo1, hi1, ((~fb1) & 0x7000u) != 0u, la.r_uni));
                        const Word w1l = p1 | (__shfl_xor_sync(0xffffffffu, p1, 1) << 16);
                        const Word w1h = __shfl_xor_sync(0xffffffffu, w1l, 2);
                        const Word g1l = __shfl_sync(0xffffffffu, w1l, b4);
                        const Word g1h = __shfl_sync(0xffffffffu, w1h, b4);
                        if (q == s4) { r1_lo = g1l; r1_hi = g1h; }
                    }
                    if (s4 == 3) {
                        const int cb32 = col_g - 24;
                        Byte* dst32 = la.a_ring + base_row + Word(cb32 & ~127) * 256u + Word(cb32 & 127) + Word(q * 8);
                        asm volatile("st.global.wb.v2.u32 [%0], {%1, %2};" :: "l"(dst32), "r"(r0_lo), "r"(r0_hi) : "memory");
                        asm volatile("st.global.wb.v2.u32 [%0], {%1, %2};" :: "l"(dst32 + 1024u), "r"(r1_lo), "r"(r1_hi) : "memory");
                    }
                } else {
                    const float lo0 = __fmaf_rn(v0, la.r_uni.beta, ar.x);
                    const float hi0 = __fmaf_rn(v1, la.r_uni.beta, ar.y);
                    const Word fb0 = __shfl_sync(0xffffffffu, __float_as_uint(lo0), lane & ~1);
                    const unsigned short p0 = finite_mix::finish_pair(lo0, hi0, ((~fb0) & 0x7000u) != 0u, la.r_uni);
                    const float lo1 = __fmaf_rn(v2, la.r_uni.beta, ar.x);
                    const float hi1 = __fmaf_rn(v3, la.r_uni.beta, ar.y);
                    const Word fb1 = __shfl_sync(0xffffffffu, __float_as_uint(lo1), lane & ~1);
                    const unsigned short p1 = finite_mix::finish_pair(lo1, hi1, ((~fb1) & 0x7000u) != 0u, la.r_uni);
                    Byte* dst = la.a_ring + base_row + Word((lane & 3) * 2) + Word(col_g & ~127) * 256u + Word(col_g & 127);
                    asm volatile("st.global.wb.u16 [%0], %1;" :: "l"(dst), "h"(p0) : "memory");
                    asm volatile("st.global.wb.u16 [%0], %1;" :: "l"(dst + 1024u), "h"(p1) : "memory");
                }
            }
        }
    }
    asm volatile("fence.proxy.async.global;" ::: "memory");
    asm volatile("bar.sync 1, 96;" ::: "memory");
    if (local_wid == 2 && lane == 0) {
        l2b_atom_rel_inc(la.sync_buf + slot * 32);
    }
}

template<int S, bool Coalesced = false>
__device__ __forceinline__ void l2b_warp8_producer(
        const CUtensorMap& a, const CUtensorMap& b, Byte* ring,
        std::uint64_t* ready, std::uint64_t* empty,
        int k, int cta, int grid, const L2bArgs& la) {
    const int k_div_128 = k >> 7;
    const int k_div_256 = k >> 8;
    const int steps = k / bk;
    const Word* ready_buf = la.sync_buf;
    Word* done_buf = la.sync_buf + 128;
    int p_phase = 1;
    int slot = 0, gen = 0, prev_slot = -1;
#pragma unroll 1
    for (int s = 0; s < la.num_strips; ++s) {
        const Word need = Word(gen + 1) * Word(grid);
        const Word* rp = ready_buf + slot * 32;
        unsigned ns = 64u;
        while (l2b_ld_cg_u32(rp) < need) {
            asm volatile("nanosleep.u32 %0;" :: "r"(ns));
            if (ns < 4096u) ns <<= 1;
        }
        while (l2b_ld_acq_u32(rp) < need) {}
        const int slot_gm0 = slot * la.gm_step;
#pragma unroll 1
        for (int u = 0; u < la.tiles_per_sm; ++u) {
            const int lid = u * grid + cta;
            const int trow = lid / la.gn;
            const int tcol = lid - trow * la.gn;
            const int ya0 = (slot_gm0 + trow) * tile_m * k_div_128;
            const int yb0 = tcol * tile_n * k_div_256;
#pragma unroll 1
            for (int step = 0; step < steps; step += S) {
#pragma unroll
                for (int q = 0; q < S; ++q) {
                    wait_barrier(empty + q, p_phase);
                    if (q == S - 1 && step == 0 && u == 0 && prev_slot >= 0) {
                        l2b_atom_rel_inc(done_buf + prev_slot * 32);
                    }
                    tma_issue_slot(a, b, ring + q * stage_bytes, ready + q, step + q, ya0, yb0);
                }
                p_phase ^= 1;
            }
        }
        prev_slot = slot;
        if (++slot == la.ring_slots) { slot = 0; ++gen; }
    }
}

template<int TicketWidth, int S>
__device__ __forceinline__ void l2b_hash_strip(
        Byte* ring, std::uint64_t* ep_ready, std::uint64_t* ep_empty,
        int s, int lane, int cta, int grid, int fold_cols, int first_tile_col,
        const pearl_ticket::Job& job, pearl_ticket::Hit* hits,
        pearl_ticket::Count* counts, size_t capacity, const L2bArgs& la) {
    constexpr int column_groups = 96 / TicketWidth;
    constexpr int ep_words_per_slot = 8 * 4 * column_groups * 16;
    Word* ep_box = reinterpret_cast<Word*>(ring + S * stage_bytes);
    const int ftr = (la.first_row >> 4) + s * la.gm_step * 16;
#pragma unroll 1
    for (int u = 0; u < la.tiles_per_sm; ++u) {
        const int t = s * la.tiles_per_sm + u;
        const int eslot = t & 1;
        const int ephase = (t >> 1) & 1;
        const int lid = u * grid + cta;
        const int trow = lid / la.gn;
        const int tcol = lid - trow * la.gn;
        const int tile_idx = tcol * la.gm_step + trow;
        wait_barrier(ep_ready + eslot, ephase);
        wg2_blake3_1w<TicketWidth>(
            ep_box + eslot * ep_words_per_slot, lane, tile_idx, la.gm_step,
            fold_cols, ftr, first_tile_col, job, hits, counts, capacity);
        release_stage_elect(ep_empty + eslot);
    }
}

template<int S>
__device__ __forceinline__ void l2b_hash_strip_w96_swz(
        Byte* ring, std::uint64_t* ep_ready, std::uint64_t* ep_empty,
        int s, int lane, int cta, int grid, int fold_cols, int first_tile_col,
        const pearl_ticket::Job& job, pearl_ticket::Hit* hits,
        pearl_ticket::Count* counts, size_t capacity, const L2bArgs& la) {
    Word* ep_box = reinterpret_cast<Word*>(ring + S * stage_bytes);
    const int ftr = (la.first_row >> 4) + s * la.gm_step * 16;
#pragma unroll 1
    for (int u = 0; u < la.tiles_per_sm; ++u) {
        const int t = s * la.tiles_per_sm + u;
        const int eslot = t & 1;
        const int ephase = (t >> 1) & 1;
        int trow = 0, tcol = 0;
        l2b_map_tile(s, u, cta, grid, la, trow, tcol);
        const int tile_idx = tcol * la.gm_step + trow;
        wait_barrier(ep_ready + eslot, ephase);
        wg2_blake3_1t_w96(ep_box + eslot * 512, lane, tile_idx, la.gm_step,
            fold_cols, ftr, first_tile_col, job, hits, counts, capacity);
        release_stage_elect(ep_empty + eslot);
    }
}

template<int TicketWidth, bool CachedEa = true, bool Coalesced = false>
__global__ __launch_bounds__(384, 1) void scan_wide_l2b_s3_zb(
        const __grid_constant__ CUtensorMap a, const __grid_constant__ CUtensorMap b,
        int k, int fold_cols, int first_tile_col,
        const __grid_constant__ pearl_ticket::Job job, pearl_ticket::Hit* hits,
        pearl_ticket::Count* counts, size_t capacity,
        const int n_tiles,
        const __grid_constant__ L2bArgs la) {
    constexpr int S = 3;
    extern __shared__ __align__(1024) Byte ring[];
    __shared__ __align__(8) std::uint64_t ready[S], empty[S], ep_ready[2], ep_empty[2];
    const int tid = threadIdx.x;
    if (tid < S) { initialize_barrier(ready + tid, 1); initialize_barrier(empty + tid, 8); }
    if (tid < 2) { initialize_barrier(ep_ready + tid, 8); initialize_barrier(ep_empty + tid, 1); }
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    __syncthreads();

    const int warp_u = __shfl_sync(0xffffffffu, tid >> 5, 0);
    if ((warp_u >> 2) == 2) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;"::"n"(32):"memory");
        const int cta = int(blockIdx.x), grid = int(gridDim.x);
        const int lane = tid & 31;
        if (warp_u == 8) {
            if (lane == 0) l2b_warp8_producer<S, Coalesced>(a, b, ring, ready, empty, k, cta, grid, la);
        } else {
#pragma unroll 1
            for (int ps = 0; ps <= la.num_strips; ++ps) {
                if (ps < la.num_strips) {
                    const int gen = ps / la.ring_slots;
                    const int slot = ps - gen * la.ring_slots;
                    wg2_prep_one_strip<CachedEa, Coalesced>(la, ps, slot, gen, k, cta, grid, warp_u - 9, lane);
                }
                if (ps > 0 && warp_u == 9) {
                    l2b_hash_strip<TicketWidth, S>(ring, ep_ready, ep_empty, ps - 1, lane, cta, grid,
                        fold_cols, first_tile_col, job, hits, counts, capacity, la);
                }
                if (ps > 0 && ps < la.num_strips) {
                    // Park warps 10 & 11 at zero-power hardware barrier while warp 9 hashes strip ps-1.
                    asm volatile("bar.sync 1, 96;" ::: "memory");
                }
            }
        }
        asm volatile("exit;" ::: "memory");
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;"::"n"(232):"memory");
    const int steps = CachedEa ? __shfl_sync(0xffffffffu, k / bk, 0) : (k / bk);
    const int lane0 = tid & 31;
    const Word lane_a = Word(swizzled(lane0 & 15, (lane0 >> 4) * 16));
    const Word lane_b = Word(swizzled((lane0 & 7) + 8 * (lane0 >> 4), ((lane0 >> 3) & 1) * 16));
    const Word off_ab = (lane_b << 16) | lane_a;
    const Word r0 = shared_address(ring);
    const Word r0_a = r0 + Word(((warp_u >> 1) * 64) * bk);
    const Word r0_b = r0 + Word(tile_m * bk + ((warp_u & 1) * 96) * bk);
    const int n_tiles_u = CachedEa ? __shfl_sync(0xffffffffu, n_tiles, 0) : n_tiles;
    const int ph_flip = CachedEa ? __shfl_sync(0xffffffffu, (k / 192) & 1, 0) : 0;
    int c_phase = 0;

#pragma unroll 1
    for (int t = 0; t < n_tiles_u; t = CachedEa ? __shfl_sync(0xffffffffu, t + 1, 0) : (t + 1)) {
        float accum[4][12][4];
        Word av[4][4], bp0[2][2], bp1[2][2];
        int ph = CachedEa ? (t & ph_flip) : c_phase;
        wait_barrier(ready + 0, ph);
        {
            Word la0, lb0;
            asm volatile("and.b32 %0, %1, 65535;" : "=r"(la0) : "r"(off_ab));
            asm volatile("shr.u32 %0, %1, 16;" : "=r"(lb0) : "r"(off_ab));
            paired_a<0>(r0_a + la0, av[0]); paired_a<1>(r0_a + la0, av[1]);
            paired_a<2>(r0_a + la0, av[2]); paired_a<3>(r0_a + la0, av[3]);
            paired_b<0>(r0_b + lb0, bp0);
        }
        step0_zb_earlywait(accum, av, bp0, bp1, r0_a, r0_b, off_ab, empty + 0, ready + 1, ph);
        k64_pair5_reload(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), off_ab);
#pragma unroll 1
        for (int step = 1; step < steps - 2; step += 3) {
            k64_half0_and_h1_earlywait(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), off_ab, empty + 1, ready + 2, ph);
            k64_pair5_reload(accum, av, bp0, bp1, r0_a + Word(2 * stage_bytes), r0_b + Word(2 * stage_bytes), off_ab);
            ph ^= 1;
            k64_half0_and_h1_earlywait(accum, av, bp0, bp1, r0_a + Word(2 * stage_bytes), r0_b + Word(2 * stage_bytes), off_ab, empty + 2, ready + 0, ph);
            k64_pair5_reload(accum, av, bp0, bp1, r0_a, r0_b, off_ab);
            k64_half0_and_h1_earlywait(accum, av, bp0, bp1, r0_a, r0_b, off_ab, empty + 0, ready + 1, ph);
            k64_pair5_reload(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), off_ab);
        }
        k64_half0_and_h1_earlywait(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), off_ab, empty + 1, ready + 2, ph);
        k64_pair5_reload(accum, av, bp0, bp1, r0_a + Word(2 * stage_bytes), r0_b + Word(2 * stage_bytes), off_ab);
        if constexpr (!CachedEa) { c_phase = ph ^ 1; }
        if constexpr (TicketWidth == 96) {
            final_step_ovl10_w96(
                accum, av, bp0, bp1, r0_a + Word(2 * stage_bytes), r0_b + Word(2 * stage_bytes),
                off_ab, empty + 2, t, r0, ep_ready, ep_empty);
        } else {
            k64_half0_and_h1(accum, av, bp0, bp1, r0_a + Word(2 * stage_bytes), r0_b + Word(2 * stage_bytes), off_ab);
            release_stage_elect(empty + 2);
            qmma_pair<5>(accum, av, bp1);
            shfl_fold_to_wg2<TicketWidth, S>(accum, t, ring, ep_ready, ep_empty);
        }
    }
}

// 2-stage unroll-2 fused persistent L2-B wide-ticket kernel (20 KiB less SMEM than s3-zb; supports any K >= 256, K % 128 == 0).
template<int TicketWidth, bool CachedEa = true, bool Coalesced = false>
__global__ __launch_bounds__(384, 1) void scan_wide_l2b_s2(
        const __grid_constant__ CUtensorMap a, const __grid_constant__ CUtensorMap b,
        int k, int fold_cols, int first_tile_col,
        const __grid_constant__ pearl_ticket::Job job, pearl_ticket::Hit* hits,
        pearl_ticket::Count* counts, size_t capacity,
        const int n_tiles,
        const __grid_constant__ L2bArgs la) {
    constexpr int S = 2;
    extern __shared__ __align__(1024) Byte ring[];
    __shared__ __align__(8) std::uint64_t ready[S], empty[S], ep_ready[2], ep_empty[2];
    const int tid = threadIdx.x;
    if (tid < S) { initialize_barrier(ready + tid, 1); initialize_barrier(empty + tid, 8); }
    if (tid < 2) { initialize_barrier(ep_ready + tid, 8); initialize_barrier(ep_empty + tid, 1); }
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    __syncthreads();

    const int warp_u = __shfl_sync(0xffffffffu, tid >> 5, 0);
    if ((warp_u >> 2) == 2) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;"::"n"(32):"memory");
        const int cta = int(blockIdx.x), grid = int(gridDim.x);
        const int lane = tid & 31;
        if (warp_u == 8) {
            if (lane == 0) l2b_warp8_producer<S, Coalesced>(a, b, ring, ready, empty, k, cta, grid, la);
        } else {
#pragma unroll 1
            for (int ps = 0; ps <= la.num_strips; ++ps) {
                if (ps < la.num_strips) {
                    const int gen = ps / la.ring_slots;
                    const int slot = ps - gen * la.ring_slots;
                    wg2_prep_one_strip<CachedEa, Coalesced>(la, ps, slot, gen, k, cta, grid, warp_u - 9, lane);
                }
                if (ps > 0 && warp_u == 9) {
                    l2b_hash_strip<TicketWidth, S>(ring, ep_ready, ep_empty, ps - 1, lane, cta, grid,
                        fold_cols, first_tile_col, job, hits, counts, capacity, la);
                }
                if (ps > 0 && ps < la.num_strips) {
                    // Park warps 10 & 11 at zero-power hardware barrier while warp 9 hashes strip ps-1.
                    asm volatile("bar.sync 1, 96;" ::: "memory");
                }
            }
        }
        asm volatile("exit;" ::: "memory");
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;"::"n"(232):"memory");
    const int steps = __shfl_sync(0xffffffffu, k / bk, 0);
    const int lane0 = tid & 31;
    const Word lane_a = Word(swizzled(lane0 & 15, (lane0 >> 4) * 16));
    const Word lane_b = Word(swizzled((lane0 & 7) + 8 * (lane0 >> 4), ((lane0 >> 3) & 1) * 16));
    const Word off_ab = (lane_b << 16) | lane_a;
    const Word r0 = shared_address(ring);
    const Word r0_a = r0 + Word(((warp_u >> 1) * 64) * bk);
    const Word r0_b = r0 + Word(tile_m * bk + ((warp_u & 1) * 96) * bk);
    const int n_tiles_u = __shfl_sync(0xffffffffu, n_tiles, 0);
    int c_phase = 0;

#pragma unroll 1
    for (int t = 0; t < n_tiles_u; t = __shfl_sync(0xffffffffu, t + 1, 0)) {
        float accum[4][12][4] = {};
        Word av[4][4], bp0[2][2], bp1[2][2];
        wait_barrier(ready + 0, c_phase);
        {
            Word la0, lb0;
            asm volatile("and.b32 %0, %1, 65535;" : "=r"(la0) : "r"(off_ab));
            asm volatile("shr.u32 %0, %1, 16;" : "=r"(lb0) : "r"(off_ab));
            paired_a<0>(r0_a + la0, av[0]); paired_a<1>(r0_a + la0, av[1]);
            paired_a<2>(r0_a + la0, av[2]); paired_a<3>(r0_a + la0, av[3]);
            paired_b<0>(r0_b + lb0, bp0);
        }
#pragma unroll 1
        for (int step = 0; step < steps - 2; step += 2) {
            k64_half0_and_h1_prefwait(accum, av, bp0, bp1, r0_a, r0_b, off_ab, empty + 0, ready + 1, c_phase);
            k64_pair5_reload(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), off_ab);
            c_phase ^= 1;
            k64_half0_and_h1_prefwait(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), off_ab, empty + 1, ready + 0, c_phase);
            k64_pair5_reload(accum, av, bp0, bp1, r0_a, r0_b, off_ab);
        }
        int c_slot = 0;
#pragma unroll 1
        for (int tail = 0; tail < 2; ++tail) {
            const Word soff = Word(c_slot * stage_bytes);
            k64_half0_and_h1(accum, av, bp0, bp1, r0_a + soff, r0_b + soff, off_ab);
            release_stage_elect(empty + c_slot);
            if (++c_slot == S) { c_slot = 0; c_phase ^= 1; }
            if (tail == 0) {
                wait_barrier(ready + c_slot, c_phase);
                const Word noff = Word(c_slot * stage_bytes);
                k64_pair5_reload(accum, av, bp0, bp1, r0_a + noff, r0_b + noff, off_ab);
            } else {
                qmma_pair<5>(accum, av, bp1);
            }
        }
        smem_fold2k_to_wg2<TicketWidth, S>(accum, t, ring, ep_ready, ep_empty);
    }
}

// 2-stage unroll-2 zero-beta + 10/12 overlapped epilogue fused persistent L2-B kernel
// (68 KiB SMEM = -28 KiB vs s3-zb, 0 CS2R, supports any K >= 256, K % 128 == 0).
template<int TicketWidth, bool CachedEa = true, bool Coalesced = false, int Order = 0>
__global__ __launch_bounds__(384, 1) void scan_wide_l2b_s2_zb(
        const __grid_constant__ CUtensorMap a, const __grid_constant__ CUtensorMap b,
        int k, int fold_cols, int first_tile_col,
        const __grid_constant__ pearl_ticket::Job job, pearl_ticket::Hit* hits,
        pearl_ticket::Count* counts, size_t capacity,
        const int n_tiles,
        const __grid_constant__ L2bArgs la) {
    constexpr int S = 2;
    extern __shared__ __align__(1024) Byte ring[];
    __shared__ __align__(8) std::uint64_t ready[S], empty[S], ep_ready[2], ep_empty[2];
    const int tid = threadIdx.x;
    if (tid < S) { initialize_barrier(ready + tid, 1); initialize_barrier(empty + tid, 8); }
    if (tid < 2) { initialize_barrier(ep_ready + tid, 8); initialize_barrier(ep_empty + tid, 1); }
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    __syncthreads();

    const int warp_u = __shfl_sync(0xffffffffu, tid >> 5, 0);
    if ((warp_u >> 2) == 2) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;"::"n"(32):"memory");
        const int cta = int(blockIdx.x), grid = int(gridDim.x);
        const int lane = tid & 31;
        if (warp_u == 8) {
            if (lane == 0) l2b_warp8_producer<S, Coalesced>(a, b, ring, ready, empty, k, cta, grid, la);
        } else {
#pragma unroll 1
            for (int ps = 0; ps <= la.num_strips; ++ps) {
                if (ps < la.num_strips) {
                    const int gen = ps / la.ring_slots;
                    const int slot = ps - gen * la.ring_slots;
                    wg2_prep_one_strip<CachedEa, Coalesced>(la, ps, slot, gen, k, cta, grid, warp_u - 9, lane);
                }
                if (ps > 0 && warp_u == 9) {
                    l2b_hash_strip<TicketWidth, S>(ring, ep_ready, ep_empty, ps - 1, lane, cta, grid,
                        fold_cols, first_tile_col, job, hits, counts, capacity, la);
                }
                if (ps > 0 && ps < la.num_strips) {
                    // Park warps 10 & 11 at zero-power hardware barrier while warp 9 hashes strip ps-1.
                    asm volatile("bar.sync 1, 96;" ::: "memory");
                }
            }
        }
        asm volatile("exit;" ::: "memory");
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;"::"n"(232):"memory");
    const int steps = __shfl_sync(0xffffffffu, k / bk, 0);
    const int lane0 = tid & 31;
    const Word lane_a = Word(swizzled(lane0 & 15, (lane0 >> 4) * 16));
    const Word lane_b = Word(swizzled((lane0 & 7) + 8 * (lane0 >> 4), ((lane0 >> 3) & 1) * 16));
    const Word off_ab = (lane_b << 16) | lane_a;
    const Word r0 = shared_address(ring);
    const Word r0_a = r0 + Word(((warp_u >> 1) * 64) * bk);
    const Word r0_b = r0 + Word(tile_m * bk + ((warp_u & 1) * 96) * bk);
    const int n_tiles_u = __shfl_sync(0xffffffffu, n_tiles, 0);
    int c_phase = 0;

#pragma unroll 1
    for (int t = 0; t < n_tiles_u; t = __shfl_sync(0xffffffffu, t + 1, 0)) {
        float accum[4][12][4];
        Word av[4][4], bp0[2][2], bp1[2][2];
        int ph = c_phase;
        wait_barrier(ready + 0, ph);
        {
            Word la0, lb0;
            asm volatile("and.b32 %0, %1, 65535;" : "=r"(la0) : "r"(off_ab));
            asm volatile("shr.u32 %0, %1, 16;" : "=r"(lb0) : "r"(off_ab));
            paired_a<0>(r0_a + la0, av[0]); paired_a<1>(r0_a + la0, av[1]);
            paired_a<2>(r0_a + la0, av[2]); paired_a<3>(r0_a + la0, av[3]);
            paired_b<0>(r0_b + lb0, bp0);
        }
        step0_zb_prefwait<Order>(accum, av, bp0, bp1, r0_a, r0_b, off_ab, empty + 0, ready + 1, ph);
        k64_pair5_reload<Order>(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), off_ab);
#pragma unroll 1
        for (int step = 1; step < steps - 1; step += 2) {
            ph ^= 1;
            k64_half0_and_h1_prefwait<Order>(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), off_ab, empty + 1, ready + 0, ph);
            k64_pair5_reload<Order>(accum, av, bp0, bp1, r0_a, r0_b, off_ab);
            k64_half0_and_h1_prefwait<Order>(accum, av, bp0, bp1, r0_a, r0_b, off_ab, empty + 0, ready + 1, ph);
            k64_pair5_reload<Order>(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), off_ab);
        }
        c_phase = ph ^ 1;
        if constexpr (TicketWidth == 96) {
            final_step_ovl10_w96<2>(
                accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes),
                off_ab, empty + 1, t, r0, ep_ready, ep_empty);
        } else {
            k64_half0_and_h1(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), off_ab);
            release_stage_elect(empty + 1);
            qmma_pair<5>(accum, av, bp1);
            shfl_fold_to_wg2<TicketWidth, S>(accum, t, ring, ep_ready, ep_empty);
        }
    }
}

// =========================================================================
// v0.9.3 Fused L2-B + Fragment-Permuted LDS.128 + 1D/2D TMA + STG.E.NA.128 (evict_last)
// - 108-warp uniform splitter + 3-SHFL transpose (QMMA wg2)
// - CUTLASS-native setmaxnreg 232+40, elect_one_sync(), peeled prev_slot, div-free Warp-8
// =========================================================================
__device__ __forceinline__ void l2b_frag128_transpose(Word& lo, Word& hi, int lane) {
    prep_inputs::shuffle_exchange(lo, hi, 1, lane);
    const Word w0 = __byte_perm(lo, hi, 0x5410);
    const Word w1 = __byte_perm(lo, hi, 0x7632);
    lo = w0; hi = w1;
    prep_inputs::shuffle_exchange(lo, hi, 2, lane);
    prep_inputs::shuffle_exchange(lo, hi, 1, lane);
}

template<bool CachedEa>
__device__ __forceinline__ void wg2_prep_one_strip_lds128(
        const L2bArgs& la, int s, int slot, int gen, int k,
        int cta, int grid, int local_wid, int lane) {
    if (gen > 0) {
        if (local_wid == 0) {
            if (lane == 0) {
                const Word need = Word(gen) * Word(grid);
                const Word* dp = la.sync_buf + 128 + slot * 32;
                unsigned ns = 128u;
                while (l2b_ld_cg_u32(dp) < need) {
                    asm volatile("nanosleep.u32 %0;" :: "r"(ns));
                    if (ns < 32768u) ns <<= 1;
                }
                while (l2b_ld_acq_u32(dp) < need) {}
            }
        }
        asm volatile("bar.sync 1, 96;" ::: "memory");
    }
    // v0.9.0 sm_id staggered launch (0W nanosleep) spreads 36-SM L2 write burst 8x (1,542 -> ~20-80 GB/s)!
    if (la.stagger_ns > 0 && s > 0) {
        const unsigned delay_ns = unsigned(cta & 7) * unsigned(la.stagger_ns);
        if (delay_ns > 0u) {
            if (lane == 0) {
                asm volatile("nanosleep.u32 %0;" :: "r"(delay_ns));
            }
            __syncwarp();
        }
    }
    // CRITICAL ON SM120a: L2::evict_last on STG.E.NA.128 keeps a_ring L2-hot for 36x SM reuse!
    // Removing evict_last caused -16.8% slowdown on P5 810 MHz (a_ring evicted by persisting b_panel).
    std::uint64_t pol_last;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_last));

    const int num_warps = grid * 3;
    const int total_rg = la.gm_step * 16;
    const int n_cb = k >> 6;
    const int wid = cta * 3 + local_wid;
    const int total_cb = total_rg * n_cb;
    const int w_beg = (wid * total_cb) / num_warps;
    const int w_end = ((wid + 1) * total_cb) / num_warps;
    const int q = lane & 3;

    // v0.9.9 zero-bound 4-byte SWAR constants hoisted to uniform registers outside inner loop
    const Word swar_thr_lo = __shfl_sync(0xffffffffu, Word(la.r_uni.threshold) * 0x00000101u, 0);
    const Word swar_thr_hi = __shfl_sync(0xffffffffu, Word(la.r_uni.threshold) * 0x01010000u, 0);
    const Word swar_rep4 = __shfl_sync(0xffffffffu, (Word(la.r_uni.strip) | 1u) * 0x01010101u, 0);

#pragma unroll 1
    for (int cur = w_beg; cur < w_end; ) {
        const int rg = cur / n_cb;
        const int cb_beg = cur - rg * n_cb;
        const int rg_end = (rg + 1) * n_cb;
        const int seg_end = (w_end < rg_end) ? w_end : rg_end;
        const int cb_end = cb_beg + (seg_end - cur);
        cur = seg_end;
        const Word r_idx0 = Word(la.first_row + s * la.gm_step * 256 + rg * 16 + (lane >> 2));
        Word a0, a1, a2, a3;
        if constexpr (CachedEa) {
            const Byte* ep = la.ea_table + size_t(r_idx0) * 32u + size_t(q * 4);
            asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(a0) : "l"(ep));
            asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(a2) : "l"(ep + 16u));
            asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(a1) : "l"(ep + 256u));
            asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(a3) : "l"(ep + 272u));
        } else {
            wg2_gen_ea_row(la.ek, r_idx0, lane, a0, a2);
            wg2_gen_ea_row(la.ek, r_idx0 + 8u, lane, a1, a3);
        }
        const int j_tot = (cb_end - cb_beg) * 8;
        if (j_tot > 0) {
            const int col0_base = cb_beg << 6;
            const int trow_ring = slot * la.gm_step + (rg >> 4);
            const int strip16 = rg & 15;
            Byte* dst = la.a_ring + ((size_t(trow_ring) * size_t(n_cb) + size_t(cb_beg)) << 14)
                      + (size_t(strip16) << 10) + size_t(lane << 4);
            Word foff = Word(col0_base + (lane >> 2)) * 32u + Word(q * 4);
            auto finish_quad_e = [&](unsigned short e0, bool st0, unsigned short e1, bool st1) __attribute__((always_inline)) -> Word {
                const Word quad = __byte_perm(Word(e0), Word(e1), 0x5410u);
                const Word cm = (st0 ? swar_thr_lo : 0u) | (st1 ? swar_thr_hi : 0u);
                const Word diff = (quad | 0x80808080u) - cm;
                Word keep4;
                asm("prmt.b32 %0,%1,0,0xba98;" : "=r"(keep4) : "r"(diff));
                const Word repl4 = (quad & 0x87878787u) | swar_rep4;
                Word out4;
                asm("lop3.b32 %0,%1,%2,%3,0xd8;" : "=r"(out4) : "r"(repl4), "r"(quad), "r"(keep4));
                return out4;
            };
            auto do_quad = [&](int col_g, Word& out_r0, Word& out_r1) __attribute__((always_inline)) {
                constexpr Word alpha = 0xfeu, beta = 0x0u;
                constexpr unsigned short sel = 0;
                const float zf = 0.f;
                unsigned short e0a, e1a, e0b, e1b;
                bool st0a, st1a, st0b, st1b;
                {
                    const Word bf0 = __ldg(reinterpret_cast<const Word*>(la.f_table + foff));
                    const Word bf1 = __ldg(reinterpret_cast<const Word*>(la.f_table + foff + 16u));
                    foff += 256u;
                    float v0, v1, v2, v3;
                    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10},{%11},{%13,%13},{%12},{%13,%13};"
                                 :"=f"(v0),"=f"(v1),"=f"(v2),"=f"(v3)
                                 :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(bf0),"r"(bf1),"f"(zf),"r"(alpha),"r"(beta),"h"(sel));
                    const float2 ar0 = analytic_fast::g_arow_a[unsigned(col_g >> 1) + unsigned(q)];
                    const float lo0 = __fmaf_rn(v0, la.r_uni.beta, ar0.x), hi0 = __fmaf_rn(v1, la.r_uni.beta, ar0.y);
                    const Word fb0 = __shfl_sync(0xffffffffu, __float_as_uint(lo0), lane & ~1);
                    st0a = ((~fb0) & 0x7000u) != 0u;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;" : "=h"(e0a) : "f"(hi0), "f"(lo0));
                    const float lo1 = __fmaf_rn(v2, la.r_uni.beta, ar0.x), hi1 = __fmaf_rn(v3, la.r_uni.beta, ar0.y);
                    const Word fb1 = __shfl_sync(0xffffffffu, __float_as_uint(lo1), lane & ~1);
                    st1a = ((~fb1) & 0x7000u) != 0u;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;" : "=h"(e1a) : "f"(hi1), "f"(lo1));
                }
                {
                    const Word bf0 = __ldg(reinterpret_cast<const Word*>(la.f_table + foff));
                    const Word bf1 = __ldg(reinterpret_cast<const Word*>(la.f_table + foff + 16u));
                    foff += 256u;
                    float v0, v1, v2, v3;
                    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10},{%11},{%13,%13},{%12},{%13,%13};"
                                 :"=f"(v0),"=f"(v1),"=f"(v2),"=f"(v3)
                                 :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(bf0),"r"(bf1),"f"(zf),"r"(alpha),"r"(beta),"h"(sel));
                    const float2 ar1 = analytic_fast::g_arow_a[unsigned((col_g + 8) >> 1) + unsigned(q)];
                    const float lo0 = __fmaf_rn(v0, la.r_uni.beta, ar1.x), hi0 = __fmaf_rn(v1, la.r_uni.beta, ar1.y);
                    const Word fb0 = __shfl_sync(0xffffffffu, __float_as_uint(lo0), lane & ~1);
                    st0b = ((~fb0) & 0x7000u) != 0u;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;" : "=h"(e0b) : "f"(hi0), "f"(lo0));
                    const float lo1 = __fmaf_rn(v2, la.r_uni.beta, ar1.x), hi1 = __fmaf_rn(v3, la.r_uni.beta, ar1.y);
                    const Word fb1 = __shfl_sync(0xffffffffu, __float_as_uint(lo1), lane & ~1);
                    st1b = ((~fb1) & 0x7000u) != 0u;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;" : "=h"(e1b) : "f"(hi1), "f"(lo1));
                }
                out_r0 = finish_quad_e(e0a, st0a, e0b, st0b);
                out_r1 = finish_quad_e(e1a, st1a, e1b, st1b);
            };
#pragma unroll 1
            for (int jt = 0; jt < j_tot; jt += 8) {
                const int col0 = col0_base + (jt << 3);
                Word r0, r1, r2, r3;
                do_quad(col0,      r0, r1);
                do_quad(col0 + 16, r2, r3);
                l2b_frag128_transpose(r0, r2, lane);
                l2b_frag128_transpose(r1, r3, lane);
                asm volatile("st.global.L1::no_allocate.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                             :: "l"(dst), "r"(r0), "r"(r1), "r"(r2), "r"(r3), "l"(pol_last) : "memory");
                do_quad(col0 + 32, r0, r1);
                do_quad(col0 + 48, r2, r3);
                l2b_frag128_transpose(r0, r2, lane);
                l2b_frag128_transpose(r1, r3, lane);
                asm volatile("st.global.L1::no_allocate.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                             :: "l"(dst + 512u), "r"(r0), "r"(r1), "r"(r2), "r"(r3), "l"(pol_last) : "memory");
                dst += 16384u;
            }
        }
    }
    asm volatile("fence.proxy.async.global;" ::: "memory");
    asm volatile("bar.sync 1, 96;" ::: "memory");
    if (local_wid == 2 && lane == 0) {
        l2b_atom_rel_inc(la.sync_buf + slot * 32);
    }
}

template<int S, bool UseHint>
__device__ __forceinline__ void l2b_warp8_producer_1d_impl(
        const Byte* b_panel, Byte* ring,
        std::uint64_t* ready, std::uint64_t* empty,
        int k, int cta, int grid, const L2bArgs& la, std::uint64_t pol_a, std::uint64_t pol_b) {
    const int steps = k / bk;
    const size_t a_tile_bytes = size_t(steps) << 14;
    const size_t b_tile_bytes = size_t(steps) * 12288u;
    const Word dst_base = shared_address(ring);
    Word rbar[S], ebar[S];
#pragma unroll
    for (int q = 0; q < S; ++q) {
        rbar[q] = shared_address(ready + q);
        ebar[q] = shared_address(empty + q);
    }
    const Word* ready_buf = la.sync_buf;
    Word* done_buf = la.sync_buf + 128;
    int p_phase = 1;
    int slot = 0, gen = 0, prev_slot = -1;
#pragma unroll 1
    for (int s = 0; s < la.num_strips; ++s) {
        const Word need = Word(gen + 1) * Word(grid);
        const Word* rp = ready_buf + slot * 32;
        unsigned ns = 64u;
        while (l2b_ld_cg_u32(rp) < need) {
            asm volatile("nanosleep.u32 %0;" :: "r"(ns));
            if (ns < 4096u) ns <<= 1;
        }
        while (l2b_ld_acq_u32(rp) < need) {}
        const int slot_gm0 = slot * la.gm_step;
#pragma unroll 1
        for (int u = 0; u < la.tiles_per_sm; ++u) {
            int trow = 0, tcol = 0;
            l2b_map_tile(s, u, cta, grid, la, trow, tcol);
            const Byte* a_ptr = la.a_ring + size_t(slot_gm0 + trow) * a_tile_bytes;
            const Byte* b_ptr = b_panel + size_t(tcol) * b_tile_bytes;
            int step0 = 0;
            if (u == 0 && prev_slot >= 0) {
#pragma unroll
                for (int q = 0; q < S; ++q) {
                    wait_barrier_addr(ebar[q], p_phase);
                    tma_issue_slot_1d(a_ptr, b_ptr, dst_base + Word(q * stage_bytes), rbar[q], UseHint ? 1 : 0, pol_a, pol_b);
                    if (q == S - 1) l2b_atom_rel_inc(done_buf + prev_slot * 32);
                    a_ptr += 16384u;
                    b_ptr += 12288u;
                }
                p_phase ^= 1;
                step0 = S;
            }
#pragma unroll 1
            for (int step = step0; step < steps; step += S) {
#pragma unroll
                for (int q = 0; q < S; ++q) {
                    wait_barrier_addr(ebar[q], p_phase);
                    tma_issue_slot_1d(a_ptr, b_ptr, dst_base + Word(q * stage_bytes), rbar[q], UseHint ? 1 : 0, pol_a, pol_b);
                    a_ptr += 16384u;
                    b_ptr += 12288u;
                }
                p_phase ^= 1;
            }

        }
        prev_slot = slot;
        if (++slot == la.ring_slots) { slot = 0; ++gen; }
    }
}

template<int S>
__device__ __forceinline__ void l2b_warp8_producer_1d(
        const Byte* b_panel, Byte* ring,
        std::uint64_t* ready, std::uint64_t* empty,
        int k, int cta, int grid, const L2bArgs& la, int tma_hint) {
    if (tma_hint) {
        std::uint64_t pol_a = 0, pol_b = 0;
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_b));
        if (tma_hint == 2) {
            asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_a));
        } else if (tma_hint == 3) {
            asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol_a));
        } else {
            asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_a));
        }
        l2b_warp8_producer_1d_impl<S, true>(b_panel, ring, ready, empty, k, cta, grid, la, pol_a, pol_b);
    } else {
        l2b_warp8_producer_1d_impl<S, false>(b_panel, ring, ready, empty, k, cta, grid, la, 0, 0);
    }
}

template<int TicketWidth, bool CachedEa = true, int Order = 2>
__global__ __launch_bounds__(384, 1) void scan_wide_l2b_s2_zb_lds128(
        const Byte* __restrict__ b_panel,
        int k, int fold_cols, int first_tile_col,
        const __grid_constant__ pearl_ticket::Job job, pearl_ticket::Hit* hits,
        pearl_ticket::Count* counts, size_t capacity,
        const int n_tiles,
        const __grid_constant__ L2bArgs la,
        int tma_hint) {
    constexpr int S = 2;
    extern __shared__ __align__(1024) Byte ring[];
    __shared__ __align__(8) std::uint64_t ready[S], empty[S], ep_ready[2], ep_empty[2];
    const int tid = threadIdx.x;
    if (tid < S) { initialize_barrier(ready + tid, 1); initialize_barrier(empty + tid, 8); }
    if (tid < 2) { initialize_barrier(ep_ready + tid, 8); initialize_barrier(ep_empty + tid, 1); }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();

    const int warp_u = __shfl_sync(0xffffffffu, tid >> 5, 0);
    if ((warp_u >> 2) == 2) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(40) : "memory");
        const int cta = int(blockIdx.x), grid = int(gridDim.x);
        const int lane = tid & 31;
        if (warp_u == 8) {
            if (elect_one_sync()) l2b_warp8_producer_1d<S>(b_panel, ring, ready, empty, k, cta, grid, la, tma_hint);
        } else {
#pragma unroll 1
            for (int ps = 0; ps <= la.num_strips; ++ps) {
                if (ps < la.num_strips) {
                    const int gen = ps / la.ring_slots;
                    const int slot = ps - gen * la.ring_slots;
                    wg2_prep_one_strip_lds128<CachedEa>(la, ps, slot, gen, k, cta, grid, warp_u - 9, lane);
                }
                if (ps > 0 && warp_u == 9) {
                    if constexpr (TicketWidth == 96) { l2b_hash_strip_w96_swz<S>(ring, ep_ready, ep_empty, ps - 1, lane, cta, grid, fold_cols, first_tile_col, job, hits, counts, capacity, la); } else { l2b_hash_strip<TicketWidth, S>(ring, ep_ready, ep_empty, ps - 1, lane, cta, grid, fold_cols, first_tile_col, job, hits, counts, capacity, la); }
                }
                if (ps > 0 && ps < la.num_strips) {
                    // Park warps 10 & 11 at zero-power hardware barrier while warp 9 hashes strip ps-1.
                    asm volatile("bar.sync 1, 96;" ::: "memory");
                }
            }
        }
        asm volatile("exit;" ::: "memory");
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(232) : "memory");
    const int steps = __shfl_sync(0xffffffffu, k / bk, 0);
    const Word lane_off = Word((tid & 31) << 4);
    const Word r0 = shared_address(ring);
    const Word r0_a = r0 + Word(((warp_u >> 1) * 64) * bk);
    const Word r0_b = r0 + Word(tile_m * bk + ((warp_u & 1) * 96) * bk);
    const int n_tiles_u = __shfl_sync(0xffffffffu, n_tiles, 0);

    if constexpr (TicketWidth == 96) {
        if (n_tiles_u > 0) {
            float accum[4][12][4];
            Word av[4][4], bp0[2][2], bp1[2][2];
            Word ep_acc0 = 0, ep_acc1 = 0;
            int ph = 0;
            wait_barrier(ready + 0, 0);
            {
                Word lo;
                asm volatile("and.b32 %0, %1, 511;" : "=r"(lo) : "r"(lane_off));
                lds128_a<0>(r0_a + lo, av[0]); lds128_a<1>(r0_a + lo, av[1]);
                lds128_a<2>(r0_a + lo, av[2]); lds128_a<3>(r0_a + lo, av[3]);
                lds128_b<0>(r0_b + lo, bp0);
            }
#pragma unroll 1
            for (int t = 0; t < n_tiles_u; t = __shfl_sync(0xffffffffu, t + 1, 0)) {
                if (__builtin_expect(t > 0, 1)) {
                    step0_zb_lds128_xtile_prefwait<2, Order, true>(
                        accum, av, bp0, bp1, r0_a, r0_b, lane_off, empty + 0, ready + 1, ph,
                        ep_acc0, ep_acc1, t - 1, r0, ep_ready, ep_empty);
                } else {
                    step0_zb_lds128_prefwait<Order>(accum, av, bp0, bp1, r0_a, r0_b, lane_off, empty + 0, ready + 1, ph);
                }
                k64_lds128_pair5_reload<Order>(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), lane_off);
#pragma unroll 1
                for (int step = 1; step < steps - 1; step += 2) {
                    ph ^= 1;
                    k64_lds128_half0_and_h1_prefwait<Order>(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), lane_off, empty + 1, ready + 0, ph);
                    k64_lds128_pair5_reload<Order>(accum, av, bp0, bp1, r0_a, r0_b, lane_off);
                    k64_lds128_half0_and_h1_prefwait<Order>(accum, av, bp0, bp1, r0_a, r0_b, lane_off, empty + 0, ready + 1, ph);
                    k64_lds128_pair5_reload<Order>(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), lane_off);
                }
                const int nxt_ph = ph ^ 1;
                if (__builtin_expect(t + 1 < n_tiles_u, 1)) {
                    final_step_lds128_xtile_mid_w96<2, Order>(
                        accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes),
                        r0_a, r0_b, lane_off, empty + 1, ready + 0, nxt_ph, r0, ep_acc0, ep_acc1);
                    ph = nxt_ph;
                } else {
                    k64_lds128_half0_and_h1<Order>(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), lane_off);
                    release_stage_elect(empty + 1);
                    qmma_pair<5, Order>(accum, av, bp1);
                    smem_fold2k_to_wg2_w96_swz<2>(accum, t, ring, ep_ready, ep_empty);
                    break;
                }
            }
        }
    } else {
        const int ph_flip = __shfl_sync(0xffffffffu, (k / 128) & 1, 0);
#pragma unroll 1
        for (int t = 0; t < n_tiles_u; t = __shfl_sync(0xffffffffu, t + 1, 0)) {
            float accum[4][12][4];
            Word av[4][4], bp0[2][2], bp1[2][2];
            int ph = t & ph_flip;
            wait_barrier(ready + 0, ph);
            {
                Word lo;
                asm volatile("and.b32 %0, %1, 511;" : "=r"(lo) : "r"(lane_off));
                lds128_a<0>(r0_a + lo, av[0]); lds128_a<1>(r0_a + lo, av[1]);
                lds128_a<2>(r0_a + lo, av[2]); lds128_a<3>(r0_a + lo, av[3]);
                lds128_b<0>(r0_b + lo, bp0);
            }
            step0_zb_lds128_prefwait<Order>(accum, av, bp0, bp1, r0_a, r0_b, lane_off, empty + 0, ready + 1, ph);
            k64_lds128_pair5_reload<Order>(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), lane_off);
#pragma unroll 1
            for (int step = 1; step < steps - 1; step += 2) {
                ph ^= 1;
                k64_lds128_half0_and_h1_prefwait<Order>(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), lane_off, empty + 1, ready + 0, ph);
                k64_lds128_pair5_reload<Order>(accum, av, bp0, bp1, r0_a, r0_b, lane_off);
                k64_lds128_half0_and_h1_prefwait<Order>(accum, av, bp0, bp1, r0_a, r0_b, lane_off, empty + 0, ready + 1, ph);
                k64_lds128_pair5_reload<Order>(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), lane_off);
            }
            k64_lds128_half0_and_h1<Order>(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), lane_off);
            release_stage_elect(empty + 1);
            qmma_pair<5, Order>(accum, av, bp1);
            shfl_fold_to_wg2<TicketWidth, S>(accum, t, ring, ep_ready, ep_empty);
        }
    }
}

template<int TicketWidth, bool CachedEa = true, int Order = 2>
__global__ __launch_bounds__(384, 1) void scan_wide_l2b_s3_zb_lds128(
        const Byte* __restrict__ b_panel,
        int k, int fold_cols, int first_tile_col,
        const __grid_constant__ pearl_ticket::Job job, pearl_ticket::Hit* hits,
        pearl_ticket::Count* counts, size_t capacity,
        const int n_tiles,
        const __grid_constant__ L2bArgs la,
        int tma_hint) {
    constexpr int S = 3;
    extern __shared__ __align__(1024) Byte ring[];
    __shared__ __align__(8) std::uint64_t ready[S], empty[S], ep_ready[2], ep_empty[2];
    const int tid = threadIdx.x;
    if (tid < S) { initialize_barrier(ready + tid, 1); initialize_barrier(empty + tid, 8); }
    if (tid < 2) { initialize_barrier(ep_ready + tid, 8); initialize_barrier(ep_empty + tid, 1); }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();

    const int warp_u = __shfl_sync(0xffffffffu, tid >> 5, 0);
    if ((warp_u >> 2) == 2) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(40) : "memory");
        const int cta = int(blockIdx.x), grid = int(gridDim.x);
        const int lane = tid & 31;
        if (warp_u == 8) {
            if (elect_one_sync()) l2b_warp8_producer_1d<S>(b_panel, ring, ready, empty, k, cta, grid, la, tma_hint);
        } else {
#pragma unroll 1
            for (int ps = 0; ps <= la.num_strips; ++ps) {
                if (ps < la.num_strips) {
                    const int gen = ps / la.ring_slots;
                    const int slot = ps - gen * la.ring_slots;
                    wg2_prep_one_strip_lds128<CachedEa>(la, ps, slot, gen, k, cta, grid, warp_u - 9, lane);
                }
                if (ps > 0 && warp_u == 9) {
                    l2b_hash_strip<TicketWidth, S>(ring, ep_ready, ep_empty, ps - 1, lane, cta, grid,
                        fold_cols, first_tile_col, job, hits, counts, capacity, la);
                }
                if (ps > 0 && ps < la.num_strips) {
                    // Park warps 10 & 11 at zero-power hardware barrier while warp 9 hashes strip ps-1.
                    asm volatile("bar.sync 1, 96;" ::: "memory");
                }
            }
        }
        asm volatile("exit;" ::: "memory");
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(232) : "memory");
    const int steps = __shfl_sync(0xffffffffu, k / bk, 0);
    const Word lane_off = Word((tid & 31) << 4);
    const Word r0 = shared_address(ring);
    const Word r0_a = r0 + Word(((warp_u >> 1) * 64) * bk);
    const Word r0_b = r0 + Word(tile_m * bk + ((warp_u & 1) * 96) * bk);
    const int n_tiles_u = __shfl_sync(0xffffffffu, n_tiles, 0);
    const int ph_flip = __shfl_sync(0xffffffffu, (k / 192) & 1, 0);

#pragma unroll 1
    for (int t = 0; t < n_tiles_u; t = __shfl_sync(0xffffffffu, t + 1, 0)) {
        float accum[4][12][4];
        Word av[4][4], bp0[2][2], bp1[2][2];
        int ph = t & ph_flip;
        wait_barrier(ready + 0, ph);
        {
            Word lo;
            asm volatile("and.b32 %0, %1, 511;" : "=r"(lo) : "r"(lane_off));
            lds128_a<0>(r0_a + lo, av[0]); lds128_a<1>(r0_a + lo, av[1]);
            lds128_a<2>(r0_a + lo, av[2]); lds128_a<3>(r0_a + lo, av[3]);
            lds128_b<0>(r0_b + lo, bp0);
        }

        step0_zb_lds128_earlywait<Order>(accum, av, bp0, bp1, r0_a, r0_b, lane_off, empty + 0, ready + 1, ph);
        k64_lds128_pair5_reload<Order>(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), lane_off);
#pragma unroll 1
        for (int step = 1; step < steps - 2; step += 3) {
            k64_lds128_half0_and_h1_earlywait<Order>(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), lane_off, empty + 1, ready + 2, ph);
            k64_lds128_pair5_reload<Order>(accum, av, bp0, bp1, r0_a + Word(2 * stage_bytes), r0_b + Word(2 * stage_bytes), lane_off);
            ph ^= 1;
            k64_lds128_half0_and_h1_earlywait<Order>(accum, av, bp0, bp1, r0_a + Word(2 * stage_bytes), r0_b + Word(2 * stage_bytes), lane_off, empty + 2, ready + 0, ph);
            k64_lds128_pair5_reload<Order>(accum, av, bp0, bp1, r0_a, r0_b, lane_off);
            k64_lds128_half0_and_h1_earlywait<Order>(accum, av, bp0, bp1, r0_a, r0_b, lane_off, empty + 0, ready + 1, ph);
            k64_lds128_pair5_reload<Order>(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), lane_off);
        }
        k64_lds128_half0_and_h1_earlywait<Order>(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), lane_off, empty + 1, ready + 2, ph);
        k64_lds128_pair5_reload<Order>(accum, av, bp0, bp1, r0_a + Word(2 * stage_bytes), r0_b + Word(2 * stage_bytes), lane_off);
        if constexpr (TicketWidth == 96) {
            final_step_lds128_ovl10_w96<3, Order>(
                accum, av, bp0, bp1, r0_a + Word(2 * stage_bytes), r0_b + Word(2 * stage_bytes),
                lane_off, empty + 2, t, r0, ep_ready, ep_empty);
        } else {
            k64_lds128_half0_and_h1<Order>(accum, av, bp0, bp1, r0_a + Word(2 * stage_bytes), r0_b + Word(2 * stage_bytes), lane_off);
            release_stage_elect(empty + 2);
            qmma_pair<5, Order>(accum, av, bp1);
            shfl_fold_to_wg2<TicketWidth, S>(accum, t, ring, ep_ready, ep_empty);
        }
    }
}

// =========================================================================
// v0.8.3 Fused L2-B + 2D TMA SWIZZLE_NONE (L2_128B) + LDS.128 (Zero-Bubble Warp-8)
// =========================================================================
template<bool UseHint>
__device__ __forceinline__ void tma_issue_slot_2d_l2b_t(
        const CUtensorMap& a_map, const CUtensorMap& b_map, Word dst, Word bar,
        int ay, int by, std::uint64_t pol_a, std::uint64_t pol_b) {
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],%1;"
                 :: "r"(bar), "r"(stage_bytes) : "memory");
    if constexpr (UseHint) {
        // B-first 2D TMA issue
        asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{%2,%3}],[%4],%5;"
                     :: "r"(dst + Word(tile_m * bk)), "l"(&b_map), "r"(0), "r"(by), "r"(bar), "l"(pol_b) : "memory");
        asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{%2,%3}],[%4],%5;"
                     :: "r"(dst), "l"(&a_map), "r"(0), "r"(ay), "r"(bar), "l"(pol_a) : "memory");
    } else {
        asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3}],[%4];"
                     :: "r"(dst + Word(tile_m * bk)), "l"(&b_map), "r"(0), "r"(by), "r"(bar) : "memory");
        asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3}],[%4];"
                     :: "r"(dst), "l"(&a_map), "r"(0), "r"(ay), "r"(bar) : "memory");
    }
}

template<int S, bool UseHint>
__device__ __forceinline__ void l2b_warp8_producer_2d_impl(
        const CUtensorMap& a_map, const CUtensorMap& b_map, Byte* ring,
        std::uint64_t* ready, std::uint64_t* empty,
        int k, int cta, int grid, const L2bArgs& la, std::uint64_t pol_a, std::uint64_t pol_b, int y_shift) {
    const int steps = k / bk;
    const int a_step_y = 128 >> y_shift;
    const int b_step_y = 96 >> y_shift;
    const int a_tile_y = steps * a_step_y;
    const int b_tile_y = steps * b_step_y;
    const Word dst_base = shared_address(ring);
    Word rbar[S], ebar[S];
#pragma unroll
    for (int q = 0; q < S; ++q) {
        rbar[q] = shared_address(ready + q);
        ebar[q] = shared_address(empty + q);
    }

    const Word* ready_buf = la.sync_buf;
    Word* done_buf = la.sync_buf + 128;
    int p_phase = 1;
    int slot = 0, gen = 0, prev_slot = -1;
#pragma unroll 1
    for (int s = 0; s < la.num_strips; ++s) {
        const Word need = Word(gen + 1) * Word(grid);
        const Word* rp = ready_buf + slot * 32;
        unsigned ns = 64u;
        while (l2b_ld_cg_u32(rp) < need) {
            asm volatile("nanosleep.u32 %0;" :: "r"(ns));
            if (ns < 4096u) ns <<= 1;
        }
        while (l2b_ld_acq_u32(rp) < need) {}
        const int slot_y0 = slot * la.gm_step * a_tile_y;
#pragma unroll 1
        for (int u = 0; u < la.tiles_per_sm; ++u) {
            int trow = 0, tcol = 0;
            l2b_map_tile(s, u, cta, grid, la, trow, tcol);
            int ay = slot_y0 + trow * a_tile_y;
            int by = tcol * b_tile_y;
            int step0 = 0;
            if (u == 0 && prev_slot >= 0) {
#pragma unroll
                for (int q = 0; q < S; ++q) {
                    wait_barrier_addr(ebar[q], p_phase);
                    tma_issue_slot_2d_l2b_t<UseHint>(a_map, b_map, dst_base + Word(q * stage_bytes), rbar[q], ay, by, pol_a, pol_b);
                    if (q == S - 1) l2b_atom_rel_inc(done_buf + prev_slot * 32);
                    ay += a_step_y;
                    by += b_step_y;
                }
                p_phase ^= 1;
                step0 = S;
            }
#pragma unroll 1
            for (int step = step0; step < steps; step += S) {
#pragma unroll
                for (int q = 0; q < S; ++q) {
                    wait_barrier_addr(ebar[q], p_phase);
                    tma_issue_slot_2d_l2b_t<UseHint>(a_map, b_map, dst_base + Word(q * stage_bytes), rbar[q], ay, by, pol_a, pol_b);
                    ay += a_step_y;
                    by += b_step_y;
                }
                p_phase ^= 1;
            }

        }
        prev_slot = slot;
        if (++slot == la.ring_slots) { slot = 0; ++gen; }
    }
}

template<int S>
__device__ __forceinline__ void l2b_warp8_producer_2d(
        const CUtensorMap& a_map, const CUtensorMap& b_map, Byte* ring,
        std::uint64_t* ready, std::uint64_t* empty,
        int k, int cta, int grid, const L2bArgs& la, int tma_hint_packed) {
    const int tma_hint = tma_hint_packed & 0xf;
    const int y_shift = (tma_hint_packed >> 4) & 0xf;
    if (tma_hint) {
        std::uint64_t pol_a = 0, pol_b = 0;
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_b));
        if (tma_hint == 2) {
            asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_a));
        } else if (tma_hint == 3) {
            asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol_a));
        } else {
            asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_a));
        }
        l2b_warp8_producer_2d_impl<S, true>(a_map, b_map, ring, ready, empty, k, cta, grid, la, pol_a, pol_b, y_shift);
    } else {
        l2b_warp8_producer_2d_impl<S, false>(a_map, b_map, ring, ready, empty, k, cta, grid, la, 0, 0, y_shift);
    }
}

template<int TicketWidth, bool CachedEa = true, int Order = 2>
__global__ __launch_bounds__(384, 1) void scan_wide_l2b_s2_zb_lds128_2d(
        const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
        int k, int fold_cols, int first_tile_col,
        const __grid_constant__ pearl_ticket::Job job, pearl_ticket::Hit* hits,
        pearl_ticket::Count* counts, size_t capacity,
        const int n_tiles,
        const __grid_constant__ L2bArgs la,
        int tma_hint) {
    constexpr int S = 2;
    extern __shared__ __align__(1024) Byte ring[];
    __shared__ __align__(8) std::uint64_t ready[S], empty[S], ep_ready[2], ep_empty[2];
    const int tid = threadIdx.x;
    if (tid < S) { initialize_barrier(ready + tid, 1); initialize_barrier(empty + tid, 8); }
    if (tid < 2) { initialize_barrier(ep_ready + tid, 8); initialize_barrier(ep_empty + tid, 1); }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();

    const int warp_u = __shfl_sync(0xffffffffu, tid >> 5, 0);
    if ((warp_u >> 2) == 2) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(40) : "memory");
        const int cta = int(blockIdx.x), grid = int(gridDim.x);
        const int lane = tid & 31;
        if (warp_u == 8) {
            if (elect_one_sync()) l2b_warp8_producer_2d<S>(a_map, b_map, ring, ready, empty, k, cta, grid, la, tma_hint);
        } else {
#pragma unroll 1
            for (int ps = 0; ps <= la.num_strips; ++ps) {
                if (ps < la.num_strips) {
                    const int gen = ps / la.ring_slots;
                    const int slot = ps - gen * la.ring_slots;
                    wg2_prep_one_strip_lds128<CachedEa>(la, ps, slot, gen, k, cta, grid, warp_u - 9, lane);
                }
                if (ps > 0 && warp_u == 9) {
                    l2b_hash_strip<TicketWidth, S>(ring, ep_ready, ep_empty, ps - 1, lane, cta, grid,
                        fold_cols, first_tile_col, job, hits, counts, capacity, la);
                }
                if (ps > 0 && ps < la.num_strips) {
                    // Park warps 10 & 11 at zero-power hardware barrier while warp 9 hashes strip ps-1.
                    asm volatile("bar.sync 1, 96;" ::: "memory");
                }
            }
        }
        asm volatile("exit;" ::: "memory");
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(232) : "memory");
    const int steps = __shfl_sync(0xffffffffu, k / bk, 0);
    const Word lane_off = Word((tid & 31) << 4);
    const Word r0 = shared_address(ring);
    const Word r0_a = r0 + Word(((warp_u >> 1) * 64) * bk);
    const Word r0_b = r0 + Word(tile_m * bk + ((warp_u & 1) * 96) * bk);
    const int n_tiles_u = __shfl_sync(0xffffffffu, n_tiles, 0);

    if (n_tiles_u > 0) {
        float accum[4][12][4];
        Word av[4][4], bp0[2][2], bp1[2][2];
        Word ep_acc0 = 0, ep_acc1 = 0;
        int ph = __shfl_sync(0xffffffffu, 0, 0);
        wait_barrier(ready + 0, 0);
        {
            Word lo;
            asm volatile("and.b32 %0, %1, 511;" : "=r"(lo) : "r"(lane_off));
            lds128_a<0>(r0_a + lo, av[0]); lds128_a<1>(r0_a + lo, av[1]);
            lds128_a<2>(r0_a + lo, av[2]); lds128_a<3>(r0_a + lo, av[3]);
            lds128_b<0>(r0_b + lo, bp0);
        }
#pragma unroll 1
        for (int t = 0; t < n_tiles_u; t = __shfl_sync(0xffffffffu, t + 1, 0)) {
            if (__builtin_expect(t > 0, 1)) {
                step0_zb_lds128_xtile_prefwait<2, Order>(
                    accum, av, bp0, bp1, r0_a, r0_b, lane_off, empty + 0, ready + 1, ph,
                    ep_acc0, ep_acc1, t - 1, r0, ep_ready, ep_empty);
            } else {
                step0_zb_lds128_prefwait<Order>(accum, av, bp0, bp1, r0_a, r0_b, lane_off, empty + 0, ready + 1, ph);
            }
            k64_lds128_pair5_reload<Order>(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), lane_off);
#pragma unroll 1
            for (int step = 1; step < steps - 1; step += 2) {
                ph ^= 1;
                k64_lds128_half0_and_h1_prefwait<Order>(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), lane_off, empty + 1, ready + 0, ph);
                k64_lds128_pair5_reload<Order>(accum, av, bp0, bp1, r0_a, r0_b, lane_off);
                k64_lds128_half0_and_h1_prefwait<Order>(accum, av, bp0, bp1, r0_a, r0_b, lane_off, empty + 0, ready + 1, ph);
                k64_lds128_pair5_reload<Order>(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), lane_off);
            }
            const int nxt_ph = ph ^ 1;
            if (__builtin_expect(t + 1 < n_tiles_u, 1)) {
                final_step_lds128_xtile_mid_w96<2, Order>(
                    accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes),
                    r0_a, r0_b, lane_off, empty + 1, ready + 0, nxt_ph, r0, ep_acc0, ep_acc1);
                ph = nxt_ph;
            } else {
                k64_lds128_half0_and_h1<Order>(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), lane_off);
                release_stage_elect(empty + 1);
                qmma_pair<5, Order>(accum, av, bp1);
                smem_fold2k_to_wg2<96, 2>(accum, t, ring, ep_ready, ep_empty);
                break;
            }
        }
    }
}

template<int TicketWidth, bool CachedEa = true, int Order = 2>
__global__ __launch_bounds__(384, 1) void scan_wide_l2b_s3_zb_lds128_2d(
        const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
        int k, int fold_cols, int first_tile_col,
        const __grid_constant__ pearl_ticket::Job job, pearl_ticket::Hit* hits,
        pearl_ticket::Count* counts, size_t capacity,
        const int n_tiles,
        const __grid_constant__ L2bArgs la,
        int tma_hint) {
    constexpr int S = 3;
    extern __shared__ __align__(1024) Byte ring[];
    __shared__ __align__(8) std::uint64_t ready[S], empty[S], ep_ready[2], ep_empty[2];
    const int tid = threadIdx.x;
    if (tid < S) { initialize_barrier(ready + tid, 1); initialize_barrier(empty + tid, 8); }
    if (tid < 2) { initialize_barrier(ep_ready + tid, 8); initialize_barrier(ep_empty + tid, 1); }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();

    const int warp_u = __shfl_sync(0xffffffffu, tid >> 5, 0);
    if ((warp_u >> 2) == 2) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(40) : "memory");
        const int cta = int(blockIdx.x), grid = int(gridDim.x);
        const int lane = tid & 31;
        if (warp_u == 8) {
            if (elect_one_sync()) l2b_warp8_producer_2d<S>(a_map, b_map, ring, ready, empty, k, cta, grid, la, tma_hint);
        } else {
#pragma unroll 1
            for (int ps = 0; ps <= la.num_strips; ++ps) {
                if (ps < la.num_strips) {
                    const int gen = ps / la.ring_slots;
                    const int slot = ps - gen * la.ring_slots;
                    wg2_prep_one_strip_lds128<CachedEa>(la, ps, slot, gen, k, cta, grid, warp_u - 9, lane);
                }
                if (ps > 0 && warp_u == 9) {
                    l2b_hash_strip<TicketWidth, S>(ring, ep_ready, ep_empty, ps - 1, lane, cta, grid,
                        fold_cols, first_tile_col, job, hits, counts, capacity, la);
                }
                if (ps > 0 && ps < la.num_strips) {
                    // Park warps 10 & 11 at zero-power hardware barrier while warp 9 hashes strip ps-1.
                    asm volatile("bar.sync 1, 96;" ::: "memory");
                }
            }
        }
        asm volatile("exit;" ::: "memory");
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(232) : "memory");
    const int steps = __shfl_sync(0xffffffffu, k / bk, 0);
    const Word lane_off = Word((tid & 31) << 4);
    const Word r0 = shared_address(ring);
    const Word r0_a = r0 + Word(((warp_u >> 1) * 64) * bk);
    const Word r0_b = r0 + Word(tile_m * bk + ((warp_u & 1) * 96) * bk);
    const int n_tiles_u = __shfl_sync(0xffffffffu, n_tiles, 0);
    const int ph_flip = __shfl_sync(0xffffffffu, (k / 192) & 1, 0);

#pragma unroll 1
    for (int t = 0; t < n_tiles_u; t = __shfl_sync(0xffffffffu, t + 1, 0)) {
        float accum[4][12][4];
        Word av[4][4], bp0[2][2], bp1[2][2];
        int ph = t & ph_flip;
        wait_barrier(ready + 0, ph);
        {
            Word lo;
            asm volatile("and.b32 %0, %1, 511;" : "=r"(lo) : "r"(lane_off));
            lds128_a<0>(r0_a + lo, av[0]); lds128_a<1>(r0_a + lo, av[1]);
            lds128_a<2>(r0_a + lo, av[2]); lds128_a<3>(r0_a + lo, av[3]);
            lds128_b<0>(r0_b + lo, bp0);
        }

        step0_zb_lds128_earlywait<Order>(accum, av, bp0, bp1, r0_a, r0_b, lane_off, empty + 0, ready + 1, ph);
        k64_lds128_pair5_reload<Order>(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), lane_off);
#pragma unroll 1
        for (int step = 1; step < steps - 2; step += 3) {
            k64_lds128_half0_and_h1_earlywait<Order>(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), lane_off, empty + 1, ready + 2, ph);
            k64_lds128_pair5_reload<Order>(accum, av, bp0, bp1, r0_a + Word(2 * stage_bytes), r0_b + Word(2 * stage_bytes), lane_off);
            ph ^= 1;
            k64_lds128_half0_and_h1_earlywait<Order>(accum, av, bp0, bp1, r0_a + Word(2 * stage_bytes), r0_b + Word(2 * stage_bytes), lane_off, empty + 2, ready + 0, ph);
            k64_lds128_pair5_reload<Order>(accum, av, bp0, bp1, r0_a, r0_b, lane_off);
            k64_lds128_half0_and_h1_earlywait<Order>(accum, av, bp0, bp1, r0_a, r0_b, lane_off, empty + 0, ready + 1, ph);
            k64_lds128_pair5_reload<Order>(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), lane_off);
        }
        k64_lds128_half0_and_h1_earlywait<Order>(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), lane_off, empty + 1, ready + 2, ph);
        k64_lds128_pair5_reload<Order>(accum, av, bp0, bp1, r0_a + Word(2 * stage_bytes), r0_b + Word(2 * stage_bytes), lane_off);
        final_step_lds128_ovl10_w96<3, Order>(
            accum, av, bp0, bp1, r0_a + Word(2 * stage_bytes), r0_b + Word(2 * stage_bytes),
            lane_off, empty + 2, t, r0, ep_ready, ep_empty);
    }
}
