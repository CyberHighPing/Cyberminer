#pragma once

// Fused persistent zero-DRAM L2-B wide-ticket kernel for SM120a (Blackwell).
// Keeps B_panel (gn * 192 x K, e.g. 20.25 MiB) resident in L2 while idle
// warps 10 & 11 (64 threads/SM in wg2) generate E_A[row] on-the-fly in
// registers (zero e_all DRAM, zero SMEM) and quantize A micro-strips directly
// into a tiny R-slot ring buffer A_ring resident in L2 via pre-scaled
// __constant__ float2 g_arow_a (LDC.64) and write-back STG.U16 stores.
// Cross-CTA strip handoff uses padded 128-byte L2 atomics with nanosleep polling.

__device__ __forceinline__ Word l2b_ld_acq_u32(const Word* p) {
    Word v;
    asm volatile("ld.global.acquire.gpu.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void l2b_atom_rel_inc(Word* p) {
    asm volatile("atom.global.release.gpu.add.u32 _, [%0], 1;" :: "l"(p) : "memory");
}

// Compute E_A[row_idx] in the exact 4-lane-per-row m16n8k32 register layout:
// group = lane >> 2 (8 rows/warp), col = lane & 3 (words col and col+4).
// Zero SMEM, zero local arrays, bit-exact with pearl_noise::generate_line(ek, 0, 0, row_idx).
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
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const Word u0 = ((lo >> (8 * i)) & 127u) + 1u;
        const Word u1 = ((hi >> (8 * i)) & 127u) + 1u;
        sum += u0 * u0 + u1 * u1;
    }
    sum += __shfl_xor_sync(0xffffffffu, sum, 1, 4);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2, 4);
    const float denom = pearl_prep::bf_round(float(pearl_noise::floor_sqrt(sum << 10)));
    const float gain = pearl_prep::bf_round(__fdiv_rn(8192.f, denom));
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

__device__ __forceinline__ void wg2_prep_a_worker(
        Byte* __restrict__ a_ring, int num_strips, int ring_slots, int gm_step, int k,
        int first_row, const pearl_noise::Key& ek, const Byte* __restrict__ f_table,
        pearl_prep::Row r_uni, Word* __restrict__ sync_buf,
        int cta, int grid, int warp_u, int lane) {
    const int num_warps = grid * 2;
    const int w_id = cta * 2 + (warp_u - 10);
    const int total_rg = gm_step * 16;
    const int n_cb = k >> 6;
    const int w_per_rg = (num_warps >= total_rg * 4 && (n_cb % 8) == 0) ? 4
                       : ((num_warps >= total_rg * 2 && (n_cb % 4) == 0) ? 2 : 1);
    const int total_slots = total_rg * w_per_rg;
    const int pos = (lane & 3) * 4;

    int slot = 0, gen = 0;
#pragma unroll 1
    for (int s = 0; s < num_strips; ++s) {
        if (gen > 0) {
            if (lane == 0) {
                const Word need = Word(gen) * Word(grid);
                const Word* dp = sync_buf + 128 + slot * 32;
                while (l2b_ld_acq_u32(dp) < need) {
                    asm volatile("nanosleep.u32 64;");
                }
            }
            __syncwarp();
        }
#pragma unroll 1
        for (int rg_slot = w_id; rg_slot < total_slots; rg_slot += num_warps) {
            const int sub = rg_slot / total_rg;
            const int rg = rg_slot - sub * total_rg;
            const Word r_idx0 = Word(first_row + s * gm_step * 256 + rg * 16 + (lane >> 2));
            Word a0, a1, a2, a3;
            wg2_gen_ea_row(ek, r_idx0, lane, a0, a2);
            wg2_gen_ea_row(ek, r_idx0 + 8u, lane, a1, a3);
            const int cb_beg = (sub * n_cb) / w_per_rg;
            const int cb_end = ((sub + 1) * n_cb) / w_per_rg;
            const Word base_off = Word((slot * gm_step * 256 + ((rg * 16) & ~255)) * k)
                                + Word(((rg * 16) & 255) + (lane >> 2)) * 128u
                                + Word((lane & 3) * 2);
            const int j_tot = (cb_end - cb_beg) * 8;
            const int col0_base = cb_beg << 6;
            if (j_tot > 0) {
                Word foff = Word(col0_base + (lane >> 2)) * 32u + Word(pos);
                Word bf0 = __ldg(reinterpret_cast<const Word*>(f_table + foff));
                Word bf1 = __ldg(reinterpret_cast<const Word*>(f_table + foff + 16u));
#pragma unroll 1
                for (int jt = 0; jt < j_tot; ++jt) {
                    const int col_g = col0_base + (jt << 3);
                    Word nbf0 = 0u, nbf1 = 0u;
                    if (jt + 1 < j_tot) {
                        foff += 256u;
                        nbf0 = __ldg(reinterpret_cast<const Word*>(f_table + foff));
                        nbf1 = __ldg(reinterpret_cast<const Word*>(f_table + foff + 16u));
                    }
                    const float2 ar = analytic_fast::g_arow_a[unsigned(col_g >> 1) + unsigned(lane & 3)];
                    float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
                    constexpr Word ones = 0x7f7f7f7fu;
                    constexpr unsigned short sel = 0;
                    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%11},{%10},{%11,%11};"
                                 :"+f"(v0),"+f"(v1),"+f"(v2),"+f"(v3)
                                 :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(bf0),"r"(bf1),"r"(ones),"h"(sel));
                    bf0 = nbf0; bf1 = nbf1;
                    const Word doff = base_off + Word(col_g & ~127) * 256u + Word(col_g & 127);
                    Byte* dst = a_ring + doff;
                    const float lo0 = __fmaf_rn(v0, r_uni.beta, ar.x);
                    const float hi0 = __fmaf_rn(v1, r_uni.beta, ar.y);
                    const Word fb0 = __shfl_sync(0xffffffffu, __float_as_uint(lo0), lane & ~1);
                    const unsigned short p0 = finite_mix::finish_pair(lo0, hi0, ((fb0 >> 8) & 127u) < 112, r_uni);
                    asm volatile("st.global.wb.u16 [%0], %1;" :: "l"(dst), "h"(p0) : "memory");
                    const float lo1 = __fmaf_rn(v2, r_uni.beta, ar.x);
                    const float hi1 = __fmaf_rn(v3, r_uni.beta, ar.y);
                    const Word fb1 = __shfl_sync(0xffffffffu, __float_as_uint(lo1), lane & ~1);
                    const unsigned short p1 = finite_mix::finish_pair(lo1, hi1, ((fb1 >> 8) & 127u) < 112, r_uni);
                    asm volatile("st.global.wb.u16 [%0], %1;" :: "l"(dst + 1024u), "h"(p1) : "memory");
                }
            }
        }
        asm volatile("fence.proxy.async.global;" ::: "memory");
        asm volatile("bar.sync 1, 64;" ::: "memory");
        if (warp_u == 10 && lane == 0) {
            l2b_atom_rel_inc(sync_buf + slot * 32);
        }
        if (++slot == ring_slots) { slot = 0; ++gen; }
    }
}

struct L2bArgs {
    Byte* a_ring;
    const Byte* f_table;
    Word* sync_buf;       // ready[4] at stride 32 words, done[4] at offset 128 words + stride 32 words
    pearl_noise::Key ek;
    pearl_prep::Row r_uni;
    int num_strips;
    int ring_slots;
    int gm_step;
    int gn;
    int first_row;
};

template<int S>
__device__ __forceinline__ void l2b_warp8_producer(
        const CUtensorMap& a, const CUtensorMap& b, Byte* ring,
        std::uint64_t* ready, std::uint64_t* empty,
        int k, int cta, int grid, const L2bArgs& la) {
    const int k_div_128 = k >> 7;
    const int k_div_256 = k >> 8;
    const int steps = k / bk;
    const int tiles_per_sm = (la.gm_step * la.gn) / grid;
    const Word* ready_buf = la.sync_buf;
    Word* done_buf = la.sync_buf + 128;
    int p_phase = 1;
    int r_phase = 0;
    int slot = 0, gen = 0;
#pragma unroll 1
    for (int s = 0; s < la.num_strips; ++s) {
        const Word need = Word(gen + 1) * Word(grid);
        const Word* rp = ready_buf + slot * 32;
        while (l2b_ld_acq_u32(rp) < need) {
            asm volatile("nanosleep.u32 32;");
        }
        const int slot_gm0 = slot * la.gm_step;
#pragma unroll 1
        for (int u = 0; u < tiles_per_sm; ++u) {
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
                    tma_issue_slot(a, b, ring + q * stage_bytes, ready + q, step + q, ya0, yb0);
                }
                p_phase ^= 1;
                r_phase ^= 1;
            }
        }
        const int r_last = r_phase ^ 1;
#pragma unroll
        for (int q = 0; q < S; ++q) {
            wait_barrier(ready + q, r_last);
        }
        l2b_atom_rel_inc(done_buf + slot * 32);
        if (++slot == la.ring_slots) { slot = 0; ++gen; }
    }
}

template<int TicketWidth, int S>
__device__ __forceinline__ void l2b_warp9_hasher(
        Byte* ring, std::uint64_t* ep_ready, std::uint64_t* ep_empty,
        int lane, int cta, int grid, int fold_cols, int first_tile_col,
        const pearl_ticket::Job& job, pearl_ticket::Hit* hits,
        pearl_ticket::Count* counts, size_t capacity, const L2bArgs& la) {
    constexpr int column_groups = 96 / TicketWidth;
    constexpr int ep_words_per_slot = 8 * 4 * column_groups * 16;
    Word* ep_box = reinterpret_cast<Word*>(ring + S * stage_bytes);
    const int tiles_per_sm = (la.gm_step * la.gn) / grid;
    const int base_trow = la.first_row >> 4;
    int t = 0;
#pragma unroll 1
    for (int s = 0; s < la.num_strips; ++s) {
        const int ftr = base_trow + s * la.gm_step * 16;
#pragma unroll 1
        for (int u = 0; u < tiles_per_sm; ++u, ++t) {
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
}

template<int TicketWidth>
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
        if (warp_u == 8) {
            if ((tid & 31) == 0) l2b_warp8_producer<S>(a, b, ring, ready, empty, k, cta, grid, la);
        } else if (warp_u == 9) {
            l2b_warp9_hasher<TicketWidth, S>(ring, ep_ready, ep_empty, tid & 31, cta, grid, fold_cols, first_tile_col, job, hits, counts, capacity, la);
        } else {
            wg2_prep_a_worker(la.a_ring, la.num_strips, la.ring_slots, la.gm_step, k, la.first_row,
                              la.ek, la.f_table, la.r_uni, la.sync_buf,
                              cta, grid, warp_u, tid & 31);
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;"::"n"(232):"memory");
    const int steps = k / bk;
    const int lane0 = tid & 31;
    const Word lane_a = Word(swizzled(lane0 & 15, (lane0 >> 4) * 16));
    const Word lane_b = Word(swizzled((lane0 & 7) + 8 * (lane0 >> 4), ((lane0 >> 3) & 1) * 16));
    const Word off_ab = (lane_b << 16) | lane_a;
    const Word r0 = shared_address(ring);
    const Word r0_a = r0 + Word(((warp_u >> 1) * 64) * bk);
    const Word r0_b = r0 + Word(tile_m * bk + ((warp_u & 1) * 96) * bk);
    int c_phase = 0;

#pragma unroll 1
    for (int t = 0; t < n_tiles; ++t) {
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
        c_phase = ph ^ 1;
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
