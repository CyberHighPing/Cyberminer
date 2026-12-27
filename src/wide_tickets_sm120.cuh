#pragma once

// Persistent warp-specialized SM120a FP8 wide-ticket kernels (256x192x64 tiles,
// 12 warps / 384 threads, setmaxnreg 232 consumer / 32 producer+BLAKE3, zero stack spills).
// Bit-exact with the reference scan_wide_tickets kernel.
//
// Included kernels (PEARL_WIDE_KERNEL):
//   s3    : 3-stage unroll-3 with 10/12 chunk overlapped 1 KiB/warp SMEM-transpose epilogue (K >= 384, K % 192 == 0).
//   s3-zb : Same with rotated K-loop and zero-beta step=0 (eliminates 97 CS2R zero-inits/tile; K >= 384, K % 192 == 0).
//   s2    : 2-stage unroll-2 with 0-bank-conflict 2 KiB/warp SMEM-transpose epilogue (K >= 256, K % 128 == 0).

__device__ __constant__ std::uint8_t sm120_b3_sched[7][16] = {
    { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15},
    { 2, 6, 3,10, 7, 0, 4,13, 1,11,12, 5, 9,14,15, 8},
    { 3, 4,10,12,13, 2, 7,14, 6, 5, 9, 0,11,15, 8, 1},
    {10, 7,12, 9,14, 3,13,15, 4, 0,11, 2, 5, 8, 1, 6},
    {12,13, 9,11,15,10,14, 8, 7, 2, 5, 3, 0, 1, 6, 4},
    { 9,14,11, 5, 8,12,15, 1,13, 3, 0,10, 2, 6, 4, 7},
    {11,15, 5, 0, 1, 9, 8, 6,14,10, 2,12, 3, 4, 7,13}
};

__device__ __forceinline__ void release_stage_elect_addr(Word addr) {
    asm volatile("{ .reg .pred p; elect.sync _|p, 0xffffffff; @p mbarrier.arrive.release.cta.shared::cta.b64 _, [%0]; }"
                 ::"r"(addr):"memory");
}

__device__ __forceinline__ void release_stage_elect(std::uint64_t* p) {
    release_stage_elect_addr(shared_address(p));
}

template<int Pair, int Order = 0>
__device__ __forceinline__ void qmma_pair(float (&accum)[4][12][4], const Word (&av)[4][4], const Word (&bp)[2][2]) {
    if constexpr (Order == 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            constexpr int rev = Pair & 1;
            const int r = rev ? (3 - i) : i;
            if ((i & 1) == 0) {
                scaled_multiply32<true>(accum[r][2 * Pair],     av[r], bp[0]);
                scaled_multiply32<true>(accum[r][2 * Pair + 1], av[r], bp[1]);
            } else {
                scaled_multiply32<true>(accum[r][2 * Pair + 1], av[r], bp[1]);
                scaled_multiply32<true>(accum[r][2 * Pair],     av[r], bp[0]);
            }
        }
    } else if constexpr (Order == 2) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            scaled_multiply32<true>(accum[r][2 * Pair],     av[r], bp[0]);
        }
#pragma unroll
        for (int r = 3; r >= 0; --r) {
            scaled_multiply32<true>(accum[r][2 * Pair + 1], av[r], bp[1]);
        }
    } else {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            scaled_multiply32<true>(accum[r][2 * Pair], av[r], bp[0]);
            scaled_multiply32<true>(accum[r][2 * Pair + 1], av[r], bp[1]);
        }
    }
}

__device__ __forceinline__ void wg2_b3_round_lowreg(
        const Word* __restrict__ m, int r, int lane,
        Word& a, Word& b, Word& c, Word& d) {
    const int col = lane & 3;
    const int base = lane & ~3;
    const Word x0 = m[sm120_b3_sched[r][2 * col]];
    const Word y0 = m[sm120_b3_sched[r][2 * col + 1]];
    pearl_ticket::detail::mix(a, b, c, d, x0, y0);
    b = __shfl_sync(0xffffffffu, b, base + ((col + 1) & 3));
    c = __shfl_sync(0xffffffffu, c, base + ((col + 2) & 3));
    d = __shfl_sync(0xffffffffu, d, base + ((col + 3) & 3));
    const Word x1 = m[sm120_b3_sched[r][8 + 2 * col]];
    const Word y1 = m[sm120_b3_sched[r][8 + 2 * col + 1]];
    pearl_ticket::detail::mix(a, b, c, d, x1, y1);
    b = __shfl_sync(0xffffffffu, b, base + ((col + 3) & 3));
    c = __shfl_sync(0xffffffffu, c, base + ((col + 2) & 3));
    d = __shfl_sync(0xffffffffu, d, base + ((col + 1) & 3));
}

template<int TicketWidth>
__device__ __forceinline__ void wg2_record_hit(
        const Word* __restrict__ m, Word low, Word high, int lane, int tk_id,
        int tile_idx, int gm, int fold_cols, int first_tile_row, int first_tile_col,
        const pearl_ticket::Job& job, pearl_ticket::Hit* __restrict__ hits,
        pearl_ticket::Count* __restrict__ counts, size_t capacity) {
    constexpr int column_groups = 96 / TicketWidth;
    const int col = lane & 3;
    const int base = lane & ~3;
    const unsigned group = 0xfu << base;
    const Word most = __shfl_sync(0xffffffffu, high, base + 3);
    const Word b7 = job.bound[7];
    if (most > b7) return;
    bool ok = (most < b7);
    if (!ok) {
        const unsigned hd = __ballot_sync(group, high != job.bound[4 + col]) & group;
        const unsigned hl = __ballot_sync(group, high <  job.bound[4 + col]) & group;
        const unsigned ld = __ballot_sync(group, low  != job.bound[col])     & group;
        const unsigned ll = __ballot_sync(group, low  <  job.bound[col])     & group;
        if (hd)      ok = (hl & (1u << (31 - __clz(hd)))) != 0;
        else if (ld) ok = (ll & (1u << (31 - __clz(ld)))) != 0;
        else         ok = true;
    }
    if (!ok) return;
    pearl_ticket::Count pos = 0;
    if (col == 0) pos = atomicAdd(counts, pearl_ticket::Count(1));
    pos = __shfl_sync(group, pos, base);
    if (pos < capacity) {
        const int row0 = (tile_idx % gm) * tile_m;
        const int col0 = (tile_idx / gm) * tile_n;
        const int src_warp = tk_id / (4 * column_groups);
        const int rem = tk_id - src_warp * (4 * column_groups);
        const int cg = rem >> 2;
        const int t_in_w = rem & 3;
        const int warp_row = (src_warp >> 1) * 64;
        const int warp_col = (src_warp & 1) * 96;
        const int tr = first_tile_row + (row0 + warp_row) / 16 + t_in_w;
        const int tc = first_tile_col + (col0 + warp_col) / TicketWidth + cg;
        auto& h = hits[pos];
        if (col == 0) h.tile = pearl_ticket::Index(tr) * fold_cols + tc;
        h.digest[col] = low;
        h.digest[col + 4] = high;
#pragma unroll
        for (int blk = 0; blk < 4; ++blk) h.fold[4 * blk + col] = m[4 * blk + col];
    }
}

template<int TicketWidth>
__device__ __forceinline__ void wg2_blake3_1w(
        const Word* __restrict__ box, int lane, int tile_idx, int gm,
        int fold_cols, int first_tile_row, int first_tile_col,
        const pearl_ticket::Job& job, pearl_ticket::Hit* __restrict__ hits,
        pearl_ticket::Count* __restrict__ counts, size_t capacity) {
    constexpr int column_groups = 96 / TicketWidth;
    constexpr int passes = 4 * column_groups;
    const int col = lane & 3;
    const int base = lane & ~3;

#pragma unroll 1
    for (int p = 0; p < passes; ++p) {
        const int tk_id = p * 8 + (lane >> 2);
        const Word* m = box + tk_id * 16;
        Word a = job.key[col];
        Word b = job.key[4 + col];
        Word c = (col & 2) ? ((col & 1) ? 0xa54ff53au : 0x3c6ef372u)
                           : ((col & 1) ? 0xbb67ae85u : 0x6a09e667u);
        Word d = (col == 2) ? 64u : ((col == 3) ? 27u : 0u);
#pragma unroll 1
        for (int r = 0; r < 7; ++r) {
            wg2_b3_round_lowreg(m, r, lane, a, b, c, d);
        }
        const Word low = a ^ c;
        const Word high = b ^ d;
        const Word most = __shfl_sync(0xffffffffu, high, base + 3);
        if (!__all_sync(0xffffffffu, most > job.bound[7])) {
            wg2_record_hit<TicketWidth>(
                m, low, high, lane, tk_id, tile_idx, gm, fold_cols,
                first_tile_row, first_tile_col, job, hits, counts, capacity);
        }
    }
}

// v0.9.7 Register-resident m[16] 1-thread-per-ticket BLAKE3 for TicketWidth==96 (-85.7% SMEM reads, 0 LDCU, R6 early exit)
__device__ __forceinline__ Word b3_swz_ld_dyn(Word box_saddr, unsigned lane, unsigned wi) {
    const Word addr = box_saddr + (((wi << 5) | (lane ^ (wi << 1))) << 2);
    Word val;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(val) : "r"(addr));
    return val;
}
__device__ __forceinline__ void wg2_blake3_1t_w96(
        const Word* __restrict__ box, int lane, int tile_idx, int gm,
        int fold_cols, int first_tile_row, int first_tile_col,
        const pearl_ticket::Job& job, pearl_ticket::Hit* __restrict__ hits,
        pearl_ticket::Count* __restrict__ counts, size_t capacity) {
    const Word box_saddr = shared_address(box);
    const unsigned ulane = unsigned(lane);
    Word m[16];
#pragma unroll
    for (unsigned i = 0u; i < 16u; ++i) {
        m[i] = b3_swz_ld_dyn(box_saddr, ulane, i);
    }
    constexpr unsigned char S7[7][16] = {
        { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15},
        { 2, 6, 3,10, 7, 0, 4,13, 1,11,12, 5, 9,14,15, 8},
        { 3, 4,10,12,13, 2, 7,14, 6, 5, 9, 0,11,15, 8, 1},
        {10, 7,12, 9,14, 3,13,15, 4, 0,11, 2, 5, 8, 1, 6},
        {12,13, 9,11,15,10,14, 8, 7, 2, 5, 3, 0, 1, 6, 4},
        { 9,14,11, 5, 8,12,15, 1,13, 3, 0,10, 2, 6, 4, 7},
        {11,15, 5, 0, 1, 9, 8, 6,14,10, 2,12, 3, 4, 7,13}
    };
    Word v0 = job.key[0], v1 = job.key[1], v2 = job.key[2], v3 = job.key[3];
    Word v4 = job.key[4], v5 = job.key[5], v6 = job.key[6], v7 = job.key[7];
    Word v8 = 0x6a09e667u, v9 = 0xbb67ae85u, v10 = 0x3c6ef372u, v11 = 0xa54ff53au;
    Word v12 = 0u, v13 = 0u, v14 = 64u, v15 = 27u;
#pragma unroll
    for (int r = 0; r < 6; ++r) {
        pearl_ticket::detail::mix(v0, v4, v8,  v12, m[S7[r][0]],  m[S7[r][1]]);
        pearl_ticket::detail::mix(v1, v5, v9,  v13, m[S7[r][2]],  m[S7[r][3]]);
        pearl_ticket::detail::mix(v2, v6, v10, v14, m[S7[r][4]],  m[S7[r][5]]);
        pearl_ticket::detail::mix(v3, v7, v11, v15, m[S7[r][6]],  m[S7[r][7]]);
        pearl_ticket::detail::mix(v0, v5, v10, v15, m[S7[r][8]],  m[S7[r][9]]);
        pearl_ticket::detail::mix(v1, v6, v11, v12, m[S7[r][10]], m[S7[r][11]]);
        pearl_ticket::detail::mix(v2, v7, v8,  v13, m[S7[r][12]], m[S7[r][13]]);
        pearl_ticket::detail::mix(v3, v4, v9,  v14, m[S7[r][14]], m[S7[r][15]]);
    }
    pearl_ticket::detail::mix(v0, v4, v8,  v12, m[11], m[15]);
    pearl_ticket::detail::mix(v1, v5, v9,  v13, m[5],  m[0]);
    pearl_ticket::detail::mix(v2, v6, v10, v14, m[1],  m[9]);
    pearl_ticket::detail::mix(v3, v7, v11, v15, m[8],  m[6]);
    pearl_ticket::detail::mix(v0, v5, v10, v15, m[14], m[10]);
    pearl_ticket::detail::mix(v2, v7, v8,  v13, m[3],  m[4]);
    const Word hi7 = v7 ^ v15;
    if (__builtin_expect(!__all_sync(0xffffffffu, hi7 > job.bound[7]), 0)) {
        if (hi7 <= job.bound[7]) {
            pearl_ticket::detail::mix(v1, v6, v11, v12, m[2], m[12]);
            pearl_ticket::detail::mix(v3, v4, v9,  v14, m[7], m[13]);
            Word digest[8] = { v0 ^ v8, v1 ^ v9, v2 ^ v10, v3 ^ v11, v4 ^ v12, v5 ^ v13, v6 ^ v14, hi7 };
            if (pearl_ticket::meets_bound(digest, job.bound)) {
                const pearl_ticket::Count pos = atomicAdd(counts, pearl_ticket::Count(1));
                if (pos < capacity) {
                    const int row0 = (tile_idx % gm) * tile_m;
                    const int col0 = (tile_idx / gm) * tile_n;
                    const int src_warp = lane >> 2;
                    const int t_in_w = lane & 3;
                    const int tr = first_tile_row + (row0 + (src_warp >> 1) * 64) / 16 + t_in_w;
                    const int tc = first_tile_col + (col0 + (src_warp & 1) * 96) / 96;
                    auto& h = hits[pos];
                    h.tile = pearl_ticket::Index(tr) * fold_cols + tc;
#pragma unroll
                    for (unsigned i = 0u; i < 8u; ++i) h.digest[i] = digest[i];
#pragma unroll
                    for (unsigned i = 0u; i < 16u; ++i) h.fold[i] = m[i];
                }
            }
        }
    }
}

__device__ __forceinline__ void tma_issue_slot(
        const CUtensorMap& a, const CUtensorMap& b, Byte* stage_ptr,
        std::uint64_t* ready_bar, int step, int ya0, int yb0) {
    const Word bar = shared_address(ready_bar);
    const Word dst = shared_address(stage_ptr);
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],%1;"
                 ::"r"(bar),"r"(stage_bytes):"memory");
    const int k0 = step << 6;
    const int xa = k0 & 127, ya = ya0 + (step >> 1) * 256;
    const int xb = k0 & 255, yb = yb0 + (step >> 2) * 192;
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3}],[%4];"
                 ::"r"(dst),"l"(&a),"r"(xa),"r"(ya),"r"(bar):"memory");
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3}],[%4];"
                 ::"r"(dst + Word(tile_m * bk)),"l"(&b),"r"(xb),"r"(yb),"r"(bar):"memory");
}

__device__ __forceinline__ int cta_tile_count(int total_tiles, int cta, int grid, int gm, int gn, int swizzle) {
    if (swizzle == 2 && gm == 10 && grid == 36) {
        const int super_cols = (gn / 18) * 18;
        const int super_tiles = gm * super_cols;
        const int rem_tiles = total_tiles - super_tiles;
        const int rem_full = rem_tiles / grid;
        const int rem_tail = rem_tiles - rem_full * grid;
        const int tail_slot = (rem_full & 1) ? (grid - 1 - cta) : cta;
        return (super_tiles / grid) + rem_full + (tail_slot < rem_tail ? 1 : 0);
    }
    const int full = total_tiles / grid;
    const int tail = total_tiles - full * grid;
    if (swizzle == 1) {
        const int tail_slot = (full & 1) ? (grid - 1 - cta) : cta;
        return full + (tail_slot < tail ? 1 : 0);
    }
    return full + (cta < tail ? 1 : 0);
}

__device__ __forceinline__ int map_tile_idx(int t, int cta, int grid, int gm, int gn, int swizzle) {
    if (swizzle == 2 && gm == 10 && grid == 36) {
        const int super_waves = (gn / 18) * 5;
        if (t < super_waves) {
            const int blk = t / 5;
            const int w = t - blk * 5;
            const int col_base = blk * 18;
            if (cta < 30) {
                const int team = cta / 10;
                const int row = cta - team * 10;
                const int col = col_base + w * 3 + team;
                return col * gm + row;
            } else {
                const int local = w * 6 + (cta - 30);
                const int c_off = local / 10;
                const int row = local - c_off * 10;
                return (col_base + 15 + c_off) * gm + row;
            }
        }
        const int super_tiles = gm * ((gn / 18) * 18);
        const int rt = t - super_waves;
        const int slot = (rt & 1) ? (grid - 1 - cta) : cta;
        return super_tiles + rt * grid + slot;
    }
    if (swizzle >= 3 && swizzle <= 6) {
        const int g = (swizzle == 3) ? 4 : ((swizzle == 4) ? 8 : ((swizzle == 5) ? 2 : 12));
        const int u = t * grid + cta;
        const int full_tiles = (gn / g) * g * gm;
        if (u < full_tiles) {
            const int grp_sz = g * gm;
            const int grp = u / grp_sz;
            const int rem = u - grp * grp_sz;
            const int row = rem / g;
            const int c = rem - row * g;
            return (grp * g + c) * gm + row;
        }
        return u;
    }
    if (swizzle == 1) {
        const int slot = (t & 1) ? (grid - 1 - cta) : cta;
        return t * grid + slot;
    }
    return t * grid + cta;
}

__device__ __forceinline__ int swizzle_col_stride(int swizzle) {
    if (swizzle == 3) return 4;
    if (swizzle == 4) return 8;
    if (swizzle == 5) return 2;
    if (swizzle == 6) return 12;
    return 1;
}

__device__ __forceinline__ void tma_prefetch_b(const CUtensorMap& b, int step, int yb0) {
    const int k0 = step << 6;
    const int xb = k0 & 255, yb = yb0 + (step >> 2) * 192;
    asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global [%0,{%1,%2}];"
                 ::"l"(&b),"r"(xb),"r"(yb):"memory");
}

__device__ __forceinline__ void tma_issue_slot_pf(
        const CUtensorMap& a, const CUtensorMap& b, Byte* stage_ptr,
        std::uint64_t* ready_bar, int step, int steps, int ya0, int yb0,
        int pref_b, int yb_next) {
    tma_issue_slot(a, b, stage_ptr, ready_bar, step, ya0, yb0);
    if ((pref_b & 1) && step + 6 < steps) {
        tma_prefetch_b(b, step + 6, yb0);
    }
    if ((pref_b & 2) && yb_next >= 0) {
        tma_prefetch_b(b, step, yb_next);
    }
}

__device__ __forceinline__ void k64_half0_and_h1(
        float (&accum)[4][12][4], Word (&av)[4][4], Word (&bp0)[2][2], Word (&bp1)[2][2],
        Word cur_a_u, Word cur_b_u, Word off_ab) {
    Word lb;
    asm volatile("shr.u32 %0, %1, 16;" : "=r"(lb) : "r"(off_ab));
    const Word b_h0 = cur_b_u + lb;
    paired_b<1>(b_h0, bp1); qmma_pair<0>(accum, av, bp0);
    paired_b<2>(b_h0, bp0); qmma_pair<1>(accum, av, bp1);
    paired_b<3>(b_h0, bp1); qmma_pair<2>(accum, av, bp0);
    paired_b<4>(b_h0, bp0); qmma_pair<3>(accum, av, bp1);
    paired_b<5>(b_h0, bp1); qmma_pair<4>(accum, av, bp0);

    Word la, la_h1, lb_h1;
    asm volatile("and.b32 %0, %1, 65535;" : "=r"(la) : "r"(off_ab));
    asm volatile("xor.b32 %0, %1, 32;" : "=r"(la_h1) : "r"(la));
    asm volatile("xor.b32 %0, %1, 32;" : "=r"(lb_h1) : "r"(lb));
    const Word a_h1 = cur_a_u + la_h1;
    const Word b_h1 = cur_b_u + lb_h1;

    paired_b<0>(b_h1, bp0);
    scaled_multiply32<true>(accum[0][10], av[0], bp1[0]);
    scaled_multiply32<true>(accum[0][11], av[0], bp1[1]);
    paired_a<0>(a_h1, av[0]);
    scaled_multiply32<true>(accum[1][10], av[1], bp1[0]);
    scaled_multiply32<true>(accum[1][11], av[1], bp1[1]);
    paired_a<1>(a_h1, av[1]);
    scaled_multiply32<true>(accum[2][10], av[2], bp1[0]);
    scaled_multiply32<true>(accum[2][11], av[2], bp1[1]);
    paired_a<2>(a_h1, av[2]);
    scaled_multiply32<true>(accum[3][10], av[3], bp1[0]);
    scaled_multiply32<true>(accum[3][11], av[3], bp1[1]);
    paired_a<3>(a_h1, av[3]);

    paired_b<1>(b_h1, bp1); qmma_pair<0>(accum, av, bp0);
    paired_b<2>(b_h1, bp0); qmma_pair<1>(accum, av, bp1);
    paired_b<3>(b_h1, bp1); qmma_pair<2>(accum, av, bp0);
    paired_b<4>(b_h1, bp0); qmma_pair<3>(accum, av, bp1);
    paired_b<5>(b_h1, bp1); qmma_pair<4>(accum, av, bp0);
}

template<int Order = 0>
__device__ __forceinline__ void k64_pair5_reload(
        float (&accum)[4][12][4], Word (&av)[4][4], Word (&bp0)[2][2], Word (&bp1)[2][2],
        Word nxt_a_u, Word nxt_b_u, Word off_ab) {
    Word la, lb;
    asm volatile("and.b32 %0, %1, 65535;" : "=r"(la) : "r"(off_ab));
    asm volatile("shr.u32 %0, %1, 16;" : "=r"(lb) : "r"(off_ab));
    const Word nxt_a = nxt_a_u + la;
    const Word nxt_b = nxt_b_u + lb;
    paired_b<0>(nxt_b, bp0);
    if constexpr (Order == 1) {
        scaled_multiply32<true>(accum[3][10], av[3], bp1[0]);
        scaled_multiply32<true>(accum[3][11], av[3], bp1[1]); paired_a<3>(nxt_a, av[3]);
        scaled_multiply32<true>(accum[2][11], av[2], bp1[1]);
        scaled_multiply32<true>(accum[2][10], av[2], bp1[0]); paired_a<2>(nxt_a, av[2]);
        scaled_multiply32<true>(accum[1][10], av[1], bp1[0]);
        scaled_multiply32<true>(accum[1][11], av[1], bp1[1]); paired_a<1>(nxt_a, av[1]);
        scaled_multiply32<true>(accum[0][11], av[0], bp1[1]);
        scaled_multiply32<true>(accum[0][10], av[0], bp1[0]); paired_a<0>(nxt_a, av[0]);
    } else if constexpr (Order == 2) {
        scaled_multiply32<true>(accum[0][10], av[0], bp1[0]);
        scaled_multiply32<true>(accum[1][10], av[1], bp1[0]);
        scaled_multiply32<true>(accum[2][10], av[2], bp1[0]);
        scaled_multiply32<true>(accum[3][10], av[3], bp1[0]);
        scaled_multiply32<true>(accum[3][11], av[3], bp1[1]); paired_a<3>(nxt_a, av[3]);
        scaled_multiply32<true>(accum[2][11], av[2], bp1[1]); paired_a<2>(nxt_a, av[2]);
        scaled_multiply32<true>(accum[1][11], av[1], bp1[1]); paired_a<1>(nxt_a, av[1]);
        scaled_multiply32<true>(accum[0][11], av[0], bp1[1]); paired_a<0>(nxt_a, av[0]);
    } else {
        scaled_multiply32<true>(accum[0][10], av[0], bp1[0]);
        scaled_multiply32<true>(accum[0][11], av[0], bp1[1]);
        paired_a<0>(nxt_a, av[0]);
        scaled_multiply32<true>(accum[1][10], av[1], bp1[0]);
        scaled_multiply32<true>(accum[1][11], av[1], bp1[1]);
        paired_a<1>(nxt_a, av[1]);
        scaled_multiply32<true>(accum[2][10], av[2], bp1[0]);
        scaled_multiply32<true>(accum[2][11], av[2], bp1[1]);
        paired_a<2>(nxt_a, av[2]);
        scaled_multiply32<true>(accum[3][10], av[3], bp1[0]);
        scaled_multiply32<true>(accum[3][11], av[3], bp1[1]);
        paired_a<3>(nxt_a, av[3]);
    }
}

template<int TicketWidth, int Stages>
__device__ __forceinline__ void shfl_fold_to_wg2(
        const float (&accum)[4][12][4], int t_idx,
        Byte* ring, std::uint64_t* ep_ready, std::uint64_t* ep_empty) {
    constexpr int column_groups = 96 / TicketWidth;
    constexpr int ep_words_per_slot = 8 * 4 * column_groups * 16;
    constexpr int fragments = TicketWidth / 8;

    int ep_tid;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tid));
    const int ep_warp = ep_tid >> 5;
    const int ep_lane = ep_tid & 31;

    Word saved[4] = {};
#pragma unroll
    for (int col_group = 0; col_group < column_groups; ++col_group) {
        Word acc0 = 0, acc1 = 0;
#pragma unroll
        for (int chunk = 0; chunk < fragments; ++chunk) {
            Word lo0[4], hi0[4], lo1[4], hi1[4];
#pragma unroll
            for (int choice = 0; choice < 4; ++choice) {
                const int part = 2 * (choice >> 1);
                const int rb0 = (choice & 1);
                const int rb1 = 2 + (choice & 1);
                lo0[choice] = __float_as_uint(accum[rb0][col_group * fragments + chunk][part]);
                hi0[choice] = __float_as_uint(accum[rb0][col_group * fragments + chunk][part + 1]);
                lo1[choice] = __float_as_uint(accum[rb1][col_group * fragments + chunk][part]);
                hi1[choice] = __float_as_uint(accum[rb1][col_group * fragments + chunk][part + 1]);
            }
            transpose(lo0, ep_lane); transpose(hi0, ep_lane);
            transpose(lo1, ep_lane); transpose(hi1, ep_lane);
#pragma unroll
            for (int item = 0; item < 4; ++item) {
                acc0 = fold_step(acc0, lo0[item]);
                acc1 = fold_step(acc1, lo1[item]);
                acc0 = fold_step(acc0, hi0[item]);
                acc1 = fold_step(acc1, hi1[item]);
            }
        }
        saved[2 * col_group + 0] = acc0;
        saved[2 * col_group + 1] = acc1;
    }

    const int eslot = t_idx & 1;
    const int ephase = ((t_idx >> 1) & 1) ^ 1;
    wait_barrier(ep_empty + eslot, ephase);
    Word* ep_box = reinterpret_cast<Word*>(ring + Stages * stage_bytes);
    Word* warp_box = ep_box + eslot * ep_words_per_slot + ep_warp * (4 * column_groups * 16);
    const int row_in_pair = (ep_lane >> 2) + 8 * ((ep_lane >> 1) & 1);
    const int pair_bit = ep_lane & 1;
#pragma unroll
    for (int cg = 0; cg < column_groups; ++cg) {
        Word* cg_box = warp_box + cg * 64;
        cg_box[(0 + pair_bit) * 16 + row_in_pair] = saved[2 * cg + 0];
        cg_box[(2 + pair_bit) * 16 + row_in_pair] = saved[2 * cg + 1];
    }
    release_stage_elect(ep_ready + eslot);
}

template<int Order = 0>
__device__ __forceinline__ Word pair4_rows01_test_wait(
        float (&accum)[4][12][4], const Word (&av)[4][4], const Word (&bp)[2][2],
        std::uint64_t* ready_nxt, int nxt_ph) {
    const Word raddr = shared_address(ready_nxt);
    constexpr Word alpha = 0xfeu, beta = 0x0u;
    constexpr unsigned short sel = 0;
    Word done;
    if constexpr (Order == 1) {
        asm volatile(
            "{\n\t"
            ".reg .pred pw;\n\t"
            "mbarrier.test_wait.parity.acquire.cta.shared::cta.b64 pw,[%17],%18;\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3},{%19,%20,%21,%22},{%27,%28},{%0,%1,%2,%3},{%31},{%33,%33},{%32},{%33,%33};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%4,%5,%6,%7},{%19,%20,%21,%22},{%29,%30},{%4,%5,%6,%7},{%31},{%33,%33},{%32},{%33,%33};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%12,%13,%14,%15},{%23,%24,%25,%26},{%29,%30},{%12,%13,%14,%15},{%31},{%33,%33},{%32},{%33,%33};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%8,%9,%10,%11},{%23,%24,%25,%26},{%27,%28},{%8,%9,%10,%11},{%31},{%33,%33},{%32},{%33,%33};\n\t"
            "selp.u32 %16,1,0,pw;\n\t"
            "}"
            : "+f"(accum[0][8][0]), "+f"(accum[0][8][1]), "+f"(accum[0][8][2]), "+f"(accum[0][8][3]),
              "+f"(accum[0][9][0]), "+f"(accum[0][9][1]), "+f"(accum[0][9][2]), "+f"(accum[0][9][3]),
              "+f"(accum[1][8][0]), "+f"(accum[1][8][1]), "+f"(accum[1][8][2]), "+f"(accum[1][8][3]),
              "+f"(accum[1][9][0]), "+f"(accum[1][9][1]), "+f"(accum[1][9][2]), "+f"(accum[1][9][3]),
              "=r"(done)
            : "r"(raddr), "r"(nxt_ph),
              "r"(av[0][0]), "r"(av[0][1]), "r"(av[0][2]), "r"(av[0][3]),
              "r"(av[1][0]), "r"(av[1][1]), "r"(av[1][2]), "r"(av[1][3]),
              "r"(bp[0][0]), "r"(bp[0][1]), "r"(bp[1][0]), "r"(bp[1][1]),
              "r"(alpha), "r"(beta), "h"(sel)
            : "memory");
    } else if constexpr (Order == 2) {
        asm volatile(
            "{\n\t"
            ".reg .pred pw;\n\t"
            "mbarrier.test_wait.parity.acquire.cta.shared::cta.b64 pw,[%17],%18;\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3},{%19,%20,%21,%22},{%27,%28},{%0,%1,%2,%3},{%31},{%33,%33},{%32},{%33,%33};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%8,%9,%10,%11},{%23,%24,%25,%26},{%27,%28},{%8,%9,%10,%11},{%31},{%33,%33},{%32},{%33,%33};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%12,%13,%14,%15},{%23,%24,%25,%26},{%29,%30},{%12,%13,%14,%15},{%31},{%33,%33},{%32},{%33,%33};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%4,%5,%6,%7},{%19,%20,%21,%22},{%29,%30},{%4,%5,%6,%7},{%31},{%33,%33},{%32},{%33,%33};\n\t"
            "selp.u32 %16,1,0,pw;\n\t"
            "}"
            : "+f"(accum[0][8][0]), "+f"(accum[0][8][1]), "+f"(accum[0][8][2]), "+f"(accum[0][8][3]),
              "+f"(accum[0][9][0]), "+f"(accum[0][9][1]), "+f"(accum[0][9][2]), "+f"(accum[0][9][3]),
              "+f"(accum[1][8][0]), "+f"(accum[1][8][1]), "+f"(accum[1][8][2]), "+f"(accum[1][8][3]),
              "+f"(accum[1][9][0]), "+f"(accum[1][9][1]), "+f"(accum[1][9][2]), "+f"(accum[1][9][3]),
              "=r"(done)
            : "r"(raddr), "r"(nxt_ph),
              "r"(av[0][0]), "r"(av[0][1]), "r"(av[0][2]), "r"(av[0][3]),
              "r"(av[1][0]), "r"(av[1][1]), "r"(av[1][2]), "r"(av[1][3]),
              "r"(bp[0][0]), "r"(bp[0][1]), "r"(bp[1][0]), "r"(bp[1][1]),
              "r"(alpha), "r"(beta), "h"(sel)
            : "memory");
    } else {
        asm volatile(
            "{\n\t"
            ".reg .pred pw;\n\t"
            "mbarrier.test_wait.parity.acquire.cta.shared::cta.b64 pw,[%17],%18;\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3},{%19,%20,%21,%22},{%27,%28},{%0,%1,%2,%3},{%31},{%33,%33},{%32},{%33,%33};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%4,%5,%6,%7},{%19,%20,%21,%22},{%29,%30},{%4,%5,%6,%7},{%31},{%33,%33},{%32},{%33,%33};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%8,%9,%10,%11},{%23,%24,%25,%26},{%27,%28},{%8,%9,%10,%11},{%31},{%33,%33},{%32},{%33,%33};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%12,%13,%14,%15},{%23,%24,%25,%26},{%29,%30},{%12,%13,%14,%15},{%31},{%33,%33},{%32},{%33,%33};\n\t"
            "selp.u32 %16,1,0,pw;\n\t"
            "}"
            : "+f"(accum[0][8][0]), "+f"(accum[0][8][1]), "+f"(accum[0][8][2]), "+f"(accum[0][8][3]),
              "+f"(accum[0][9][0]), "+f"(accum[0][9][1]), "+f"(accum[0][9][2]), "+f"(accum[0][9][3]),
              "+f"(accum[1][8][0]), "+f"(accum[1][8][1]), "+f"(accum[1][8][2]), "+f"(accum[1][8][3]),
              "+f"(accum[1][9][0]), "+f"(accum[1][9][1]), "+f"(accum[1][9][2]), "+f"(accum[1][9][3]),
              "=r"(done)
            : "r"(raddr), "r"(nxt_ph),
              "r"(av[0][0]), "r"(av[0][1]), "r"(av[0][2]), "r"(av[0][3]),
              "r"(av[1][0]), "r"(av[1][1]), "r"(av[1][2]), "r"(av[1][3]),
              "r"(bp[0][0]), "r"(bp[0][1]), "r"(bp[1][0]), "r"(bp[1][1]),
              "r"(alpha), "r"(beta), "h"(sel)
            : "memory");
    }
    return done;
}

template<int Order = 0>
__device__ __forceinline__ void k64_half0_and_h1_earlywait(
        float (&accum)[4][12][4], Word (&av)[4][4], Word (&bp0)[2][2], Word (&bp1)[2][2],
        Word cur_a_u, Word cur_b_u, Word off_ab,
        std::uint64_t* empty_cur, std::uint64_t* ready_nxt, int nxt_ph) {
    Word lb;
    asm volatile("shr.u32 %0, %1, 16;" : "=r"(lb) : "r"(off_ab));
    const Word b_h0 = cur_b_u + lb;
    paired_b<1>(b_h0, bp1); qmma_pair<0, Order>(accum, av, bp0);
    paired_b<2>(b_h0, bp0); qmma_pair<1, Order>(accum, av, bp1);
    paired_b<3>(b_h0, bp1); qmma_pair<2, Order>(accum, av, bp0);
    paired_b<4>(b_h0, bp0); qmma_pair<3, Order>(accum, av, bp1);
    paired_b<5>(b_h0, bp1); qmma_pair<4, Order>(accum, av, bp0);

    Word la, la_h1, lb_h1;
    asm volatile("and.b32 %0, %1, 65535;" : "=r"(la) : "r"(off_ab));
    asm volatile("xor.b32 %0, %1, 32;" : "=r"(la_h1) : "r"(la));
    asm volatile("xor.b32 %0, %1, 32;" : "=r"(lb_h1) : "r"(lb));
    const Word a_h1 = cur_a_u + la_h1;
    const Word b_h1 = cur_b_u + lb_h1;

    paired_b<0>(b_h1, bp0);
    if constexpr (Order == 1) {
        scaled_multiply32<true>(accum[3][10], av[3], bp1[0]);
        scaled_multiply32<true>(accum[3][11], av[3], bp1[1]); paired_a<3>(a_h1, av[3]);
        scaled_multiply32<true>(accum[2][11], av[2], bp1[1]);
        scaled_multiply32<true>(accum[2][10], av[2], bp1[0]); paired_a<2>(a_h1, av[2]);
        scaled_multiply32<true>(accum[1][10], av[1], bp1[0]);
        scaled_multiply32<true>(accum[1][11], av[1], bp1[1]); paired_a<1>(a_h1, av[1]);
        scaled_multiply32<true>(accum[0][11], av[0], bp1[1]);
        scaled_multiply32<true>(accum[0][10], av[0], bp1[0]); paired_a<0>(a_h1, av[0]);
    } else if constexpr (Order == 2) {
        scaled_multiply32<true>(accum[0][10], av[0], bp1[0]);
        scaled_multiply32<true>(accum[1][10], av[1], bp1[0]);
        scaled_multiply32<true>(accum[2][10], av[2], bp1[0]);
        scaled_multiply32<true>(accum[3][10], av[3], bp1[0]);
        scaled_multiply32<true>(accum[3][11], av[3], bp1[1]); paired_a<3>(a_h1, av[3]);
        scaled_multiply32<true>(accum[2][11], av[2], bp1[1]); paired_a<2>(a_h1, av[2]);
        scaled_multiply32<true>(accum[1][11], av[1], bp1[1]); paired_a<1>(a_h1, av[1]);
        scaled_multiply32<true>(accum[0][11], av[0], bp1[1]); paired_a<0>(a_h1, av[0]);
    } else {
        scaled_multiply32<true>(accum[0][10], av[0], bp1[0]);
        scaled_multiply32<true>(accum[0][11], av[0], bp1[1]); paired_a<0>(a_h1, av[0]);
        scaled_multiply32<true>(accum[1][10], av[1], bp1[0]);
        scaled_multiply32<true>(accum[1][11], av[1], bp1[1]); paired_a<1>(a_h1, av[1]);
        scaled_multiply32<true>(accum[2][10], av[2], bp1[0]);
        scaled_multiply32<true>(accum[2][11], av[2], bp1[1]); paired_a<2>(a_h1, av[2]);
        scaled_multiply32<true>(accum[3][10], av[3], bp1[0]);
        scaled_multiply32<true>(accum[3][11], av[3], bp1[1]); paired_a<3>(a_h1, av[3]);
    }

    paired_b<1>(b_h1, bp1); qmma_pair<0, Order>(accum, av, bp0);
    paired_b<2>(b_h1, bp0); qmma_pair<1, Order>(accum, av, bp1);
    paired_b<3>(b_h1, bp1); qmma_pair<2, Order>(accum, av, bp0);
    paired_b<4>(b_h1, bp0); qmma_pair<3, Order>(accum, av, bp1);
    paired_b<5>(b_h1, bp1);
    const Word done = pair4_rows01_test_wait<Order>(accum, av, bp0, ready_nxt, nxt_ph);
    release_stage_elect(empty_cur);
    if constexpr (Order == 1) {
        scaled_multiply32<true>(accum[2][8], av[2], bp0[0]);
        scaled_multiply32<true>(accum[2][9], av[2], bp0[1]);
        scaled_multiply32<true>(accum[3][9], av[3], bp0[1]);
        scaled_multiply32<true>(accum[3][8], av[3], bp0[0]);
    } else if constexpr (Order == 2) {
        scaled_multiply32<true>(accum[2][8], av[2], bp0[0]);
        scaled_multiply32<true>(accum[3][8], av[3], bp0[0]);
        scaled_multiply32<true>(accum[3][9], av[3], bp0[1]);
        scaled_multiply32<true>(accum[2][9], av[2], bp0[1]);
    } else {
        scaled_multiply32<true>(accum[2][8], av[2], bp0[0]);
        scaled_multiply32<true>(accum[2][9], av[2], bp0[1]);
        scaled_multiply32<true>(accum[3][8], av[3], bp0[0]);
        scaled_multiply32<true>(accum[3][9], av[3], bp0[1]);
    }
    if (__builtin_expect(!done, 0)) {
        wait_barrier(ready_nxt, nxt_ph);
    }
}

template<int Order = 0>
__device__ __forceinline__ Word pair4_rows23_test_wait(
        float (&accum)[4][12][4], const Word (&av)[4][4], const Word (&bp)[2][2],
        std::uint64_t* ready_nxt, int nxt_ph) {
    const Word raddr = shared_address(ready_nxt);
    constexpr Word alpha = 0xfeu, beta = 0x0u;
    constexpr unsigned short sel = 0;
    Word done;
    if constexpr (Order == 1) {
        asm volatile(
            "{\n\t"
            ".reg .pred pw;\n\t"
            "mbarrier.test_wait.parity.acquire.cta.shared::cta.b64 pw,[%17],%18;\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3},{%19,%20,%21,%22},{%27,%28},{%0,%1,%2,%3},{%31},{%33,%33},{%32},{%33,%33};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%4,%5,%6,%7},{%19,%20,%21,%22},{%29,%30},{%4,%5,%6,%7},{%31},{%33,%33},{%32},{%33,%33};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%12,%13,%14,%15},{%23,%24,%25,%26},{%29,%30},{%12,%13,%14,%15},{%31},{%33,%33},{%32},{%33,%33};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%8,%9,%10,%11},{%23,%24,%25,%26},{%27,%28},{%8,%9,%10,%11},{%31},{%33,%33},{%32},{%33,%33};\n\t"
            "selp.u32 %16,1,0,pw;\n\t"
            "}"
            : "+f"(accum[2][8][0]), "+f"(accum[2][8][1]), "+f"(accum[2][8][2]), "+f"(accum[2][8][3]),
              "+f"(accum[2][9][0]), "+f"(accum[2][9][1]), "+f"(accum[2][9][2]), "+f"(accum[2][9][3]),
              "+f"(accum[3][8][0]), "+f"(accum[3][8][1]), "+f"(accum[3][8][2]), "+f"(accum[3][8][3]),
              "+f"(accum[3][9][0]), "+f"(accum[3][9][1]), "+f"(accum[3][9][2]), "+f"(accum[3][9][3]),
              "=r"(done)
            : "r"(raddr), "r"(nxt_ph),
              "r"(av[2][0]), "r"(av[2][1]), "r"(av[2][2]), "r"(av[2][3]),
              "r"(av[3][0]), "r"(av[3][1]), "r"(av[3][2]), "r"(av[3][3]),
              "r"(bp[0][0]), "r"(bp[0][1]), "r"(bp[1][0]), "r"(bp[1][1]),
              "r"(alpha), "r"(beta), "h"(sel)
            : "memory");
    } else if constexpr (Order == 2) {
        asm volatile(
            "{\n\t"
            ".reg .pred pw;\n\t"
            "mbarrier.test_wait.parity.acquire.cta.shared::cta.b64 pw,[%17],%18;\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3},{%19,%20,%21,%22},{%27,%28},{%0,%1,%2,%3},{%31},{%33,%33},{%32},{%33,%33};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%8,%9,%10,%11},{%23,%24,%25,%26},{%27,%28},{%8,%9,%10,%11},{%31},{%33,%33},{%32},{%33,%33};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%12,%13,%14,%15},{%23,%24,%25,%26},{%29,%30},{%12,%13,%14,%15},{%31},{%33,%33},{%32},{%33,%33};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%4,%5,%6,%7},{%19,%20,%21,%22},{%29,%30},{%4,%5,%6,%7},{%31},{%33,%33},{%32},{%33,%33};\n\t"
            "selp.u32 %16,1,0,pw;\n\t"
            "}"
            : "+f"(accum[2][8][0]), "+f"(accum[2][8][1]), "+f"(accum[2][8][2]), "+f"(accum[2][8][3]),
              "+f"(accum[2][9][0]), "+f"(accum[2][9][1]), "+f"(accum[2][9][2]), "+f"(accum[2][9][3]),
              "+f"(accum[3][8][0]), "+f"(accum[3][8][1]), "+f"(accum[3][8][2]), "+f"(accum[3][8][3]),
              "+f"(accum[3][9][0]), "+f"(accum[3][9][1]), "+f"(accum[3][9][2]), "+f"(accum[3][9][3]),
              "=r"(done)
            : "r"(raddr), "r"(nxt_ph),
              "r"(av[2][0]), "r"(av[2][1]), "r"(av[2][2]), "r"(av[2][3]),
              "r"(av[3][0]), "r"(av[3][1]), "r"(av[3][2]), "r"(av[3][3]),
              "r"(bp[0][0]), "r"(bp[0][1]), "r"(bp[1][0]), "r"(bp[1][1]),
              "r"(alpha), "r"(beta), "h"(sel)
            : "memory");
    } else {
        asm volatile(
            "{\n\t"
            ".reg .pred pw;\n\t"
            "mbarrier.test_wait.parity.acquire.cta.shared::cta.b64 pw,[%17],%18;\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3},{%19,%20,%21,%22},{%27,%28},{%0,%1,%2,%3},{%31},{%33,%33},{%32},{%33,%33};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%4,%5,%6,%7},{%19,%20,%21,%22},{%29,%30},{%4,%5,%6,%7},{%31},{%33,%33},{%32},{%33,%33};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%8,%9,%10,%11},{%23,%24,%25,%26},{%27,%28},{%8,%9,%10,%11},{%31},{%33,%33},{%32},{%33,%33};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%12,%13,%14,%15},{%23,%24,%25,%26},{%29,%30},{%12,%13,%14,%15},{%31},{%33,%33},{%32},{%33,%33};\n\t"
            "selp.u32 %16,1,0,pw;\n\t"
            "}"
            : "+f"(accum[2][8][0]), "+f"(accum[2][8][1]), "+f"(accum[2][8][2]), "+f"(accum[2][8][3]),
              "+f"(accum[2][9][0]), "+f"(accum[2][9][1]), "+f"(accum[2][9][2]), "+f"(accum[2][9][3]),
              "+f"(accum[3][8][0]), "+f"(accum[3][8][1]), "+f"(accum[3][8][2]), "+f"(accum[3][8][3]),
              "+f"(accum[3][9][0]), "+f"(accum[3][9][1]), "+f"(accum[3][9][2]), "+f"(accum[3][9][3]),
              "=r"(done)
            : "r"(raddr), "r"(nxt_ph),
              "r"(av[2][0]), "r"(av[2][1]), "r"(av[2][2]), "r"(av[2][3]),
              "r"(av[3][0]), "r"(av[3][1]), "r"(av[3][2]), "r"(av[3][3]),
              "r"(bp[0][0]), "r"(bp[0][1]), "r"(bp[1][0]), "r"(bp[1][1]),
              "r"(alpha), "r"(beta), "h"(sel)
            : "memory");
    }
    return done;
}

// B-column-split Pair 4 test_wait (Order == 2): ALL 4 rows of col 9 share bp1 (3/4 Rb.reuse!).
__device__ __forceinline__ Word pair4_col9_test_wait(
        float (&accum)[4][12][4], const Word (&av)[4][4], const Word (&bp1)[2],
        std::uint64_t* ready_nxt, int nxt_ph) {
    const Word raddr = shared_address(ready_nxt);
    constexpr Word alpha = 0xfeu, beta = 0x0u;
    constexpr unsigned short sel = 0;
    Word done;
    asm volatile(
        "{\n\t"
        ".reg .pred pw;\n\t"
        "mbarrier.test_wait.parity.acquire.cta.shared::cta.b64 pw,[%17],%18;\n\t"
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%12,%13,%14,%15},{%31,%32,%33,%34},{%35,%36},{%12,%13,%14,%15},{%37},{%39,%39},{%38},{%39,%39};\n\t"
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%8,%9,%10,%11},{%27,%28,%29,%30},{%35,%36},{%8,%9,%10,%11},{%37},{%39,%39},{%38},{%39,%39};\n\t"
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%4,%5,%6,%7},{%23,%24,%25,%26},{%35,%36},{%4,%5,%6,%7},{%37},{%39,%39},{%38},{%39,%39};\n\t"
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3},{%19,%20,%21,%22},{%35,%36},{%0,%1,%2,%3},{%37},{%39,%39},{%38},{%39,%39};\n\t"
        "selp.u32 %16,1,0,pw;\n\t"
        "}"
        : "+f"(accum[0][9][0]), "+f"(accum[0][9][1]), "+f"(accum[0][9][2]), "+f"(accum[0][9][3]),
          "+f"(accum[1][9][0]), "+f"(accum[1][9][1]), "+f"(accum[1][9][2]), "+f"(accum[1][9][3]),
          "+f"(accum[2][9][0]), "+f"(accum[2][9][1]), "+f"(accum[2][9][2]), "+f"(accum[2][9][3]),
          "+f"(accum[3][9][0]), "+f"(accum[3][9][1]), "+f"(accum[3][9][2]), "+f"(accum[3][9][3]),
          "=r"(done)
        : "r"(raddr), "r"(nxt_ph),
          "r"(av[0][0]), "r"(av[0][1]), "r"(av[0][2]), "r"(av[0][3]),
          "r"(av[1][0]), "r"(av[1][1]), "r"(av[1][2]), "r"(av[1][3]),
          "r"(av[2][0]), "r"(av[2][1]), "r"(av[2][2]), "r"(av[2][3]),
          "r"(av[3][0]), "r"(av[3][1]), "r"(av[3][2]), "r"(av[3][3]),
          "r"(bp1[0]), "r"(bp1[1]),
          "r"(alpha), "r"(beta), "h"(sel)
        : "memory");
    return done;
}

// B-column-split Pair 4 early test_wait (Order == 2, s3): ALL 4 rows of col 8 share bp0 (3/4 Rb.reuse!).
__device__ __forceinline__ Word pair4_col8_test_wait(
        float (&accum)[4][12][4], const Word (&av)[4][4], const Word (&bp0)[2],
        std::uint64_t* ready_nxt, int nxt_ph) {
    const Word raddr = shared_address(ready_nxt);
    constexpr Word alpha = 0xfeu, beta = 0x0u;
    constexpr unsigned short sel = 0;
    Word done;
    asm volatile(
        "{\n\t"
        ".reg .pred pw;\n\t"
        "mbarrier.test_wait.parity.acquire.cta.shared::cta.b64 pw,[%17],%18;\n\t"
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3},{%19,%20,%21,%22},{%35,%36},{%0,%1,%2,%3},{%37},{%39,%39},{%38},{%39,%39};\n\t"
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%4,%5,%6,%7},{%23,%24,%25,%26},{%35,%36},{%4,%5,%6,%7},{%37},{%39,%39},{%38},{%39,%39};\n\t"
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%8,%9,%10,%11},{%27,%28,%29,%30},{%35,%36},{%8,%9,%10,%11},{%37},{%39,%39},{%38},{%39,%39};\n\t"
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%12,%13,%14,%15},{%31,%32,%33,%34},{%35,%36},{%12,%13,%14,%15},{%37},{%39,%39},{%38},{%39,%39};\n\t"
        "selp.u32 %16,1,0,pw;\n\t"
        "}"
        : "+f"(accum[0][8][0]), "+f"(accum[0][8][1]), "+f"(accum[0][8][2]), "+f"(accum[0][8][3]),
          "+f"(accum[1][8][0]), "+f"(accum[1][8][1]), "+f"(accum[1][8][2]), "+f"(accum[1][8][3]),
          "+f"(accum[2][8][0]), "+f"(accum[2][8][1]), "+f"(accum[2][8][2]), "+f"(accum[2][8][3]),
          "+f"(accum[3][8][0]), "+f"(accum[3][8][1]), "+f"(accum[3][8][2]), "+f"(accum[3][8][3]),
          "=r"(done)
        : "r"(raddr), "r"(nxt_ph),
          "r"(av[0][0]), "r"(av[0][1]), "r"(av[0][2]), "r"(av[0][3]),
          "r"(av[1][0]), "r"(av[1][1]), "r"(av[1][2]), "r"(av[1][3]),
          "r"(av[2][0]), "r"(av[2][1]), "r"(av[2][2]), "r"(av[2][3]),
          "r"(av[3][0]), "r"(av[3][1]), "r"(av[3][2]), "r"(av[3][3]),
          "r"(bp0[0]), "r"(bp0[1]),
          "r"(alpha), "r"(beta), "h"(sel)
        : "memory");
    return done;
}

template<int Order = 0>
__device__ __forceinline__ void k64_half0_and_h1_prefwait(
        float (&accum)[4][12][4], Word (&av)[4][4], Word (&bp0)[2][2], Word (&bp1)[2][2],
        Word cur_a_u, Word cur_b_u, Word off_ab,
        std::uint64_t* empty_cur, std::uint64_t* ready_nxt, int nxt_ph) {
    Word lb;
    asm volatile("shr.u32 %0, %1, 16;" : "=r"(lb) : "r"(off_ab));
    const Word b_h0 = cur_b_u + lb;
    paired_b<1>(b_h0, bp1); qmma_pair<0, Order>(accum, av, bp0);
    paired_b<2>(b_h0, bp0); qmma_pair<1, Order>(accum, av, bp1);
    paired_b<3>(b_h0, bp1); qmma_pair<2, Order>(accum, av, bp0);
    paired_b<4>(b_h0, bp0); qmma_pair<3, Order>(accum, av, bp1);
    paired_b<5>(b_h0, bp1); qmma_pair<4, Order>(accum, av, bp0);

    Word la, la_h1, lb_h1;
    asm volatile("and.b32 %0, %1, 65535;" : "=r"(la) : "r"(off_ab));
    asm volatile("xor.b32 %0, %1, 32;" : "=r"(la_h1) : "r"(la));
    asm volatile("xor.b32 %0, %1, 32;" : "=r"(lb_h1) : "r"(lb));
    const Word a_h1 = cur_a_u + la_h1;
    const Word b_h1 = cur_b_u + lb_h1;

    paired_b<0>(b_h1, bp0);
    if constexpr (Order == 1) {
        scaled_multiply32<true>(accum[3][10], av[3], bp1[0]);
        scaled_multiply32<true>(accum[3][11], av[3], bp1[1]); paired_a<3>(a_h1, av[3]);
        scaled_multiply32<true>(accum[2][11], av[2], bp1[1]);
        scaled_multiply32<true>(accum[2][10], av[2], bp1[0]); paired_a<2>(a_h1, av[2]);
        scaled_multiply32<true>(accum[1][10], av[1], bp1[0]);
        scaled_multiply32<true>(accum[1][11], av[1], bp1[1]); paired_a<1>(a_h1, av[1]);
        scaled_multiply32<true>(accum[0][11], av[0], bp1[1]);
        scaled_multiply32<true>(accum[0][10], av[0], bp1[0]); paired_a<0>(a_h1, av[0]);
    } else if constexpr (Order == 2) {
        scaled_multiply32<true>(accum[0][10], av[0], bp1[0]);
        scaled_multiply32<true>(accum[1][10], av[1], bp1[0]);
        scaled_multiply32<true>(accum[2][10], av[2], bp1[0]);
        scaled_multiply32<true>(accum[3][10], av[3], bp1[0]);
        scaled_multiply32<true>(accum[3][11], av[3], bp1[1]); paired_a<3>(a_h1, av[3]);
        scaled_multiply32<true>(accum[2][11], av[2], bp1[1]); paired_a<2>(a_h1, av[2]);
        scaled_multiply32<true>(accum[1][11], av[1], bp1[1]); paired_a<1>(a_h1, av[1]);
        scaled_multiply32<true>(accum[0][11], av[0], bp1[1]); paired_a<0>(a_h1, av[0]);
    } else {
        scaled_multiply32<true>(accum[0][10], av[0], bp1[0]);
        scaled_multiply32<true>(accum[0][11], av[0], bp1[1]); paired_a<0>(a_h1, av[0]);
        scaled_multiply32<true>(accum[1][10], av[1], bp1[0]);
        scaled_multiply32<true>(accum[1][11], av[1], bp1[1]); paired_a<1>(a_h1, av[1]);
        scaled_multiply32<true>(accum[2][10], av[2], bp1[0]);
        scaled_multiply32<true>(accum[2][11], av[2], bp1[1]); paired_a<2>(a_h1, av[2]);
        scaled_multiply32<true>(accum[3][10], av[3], bp1[0]);
        scaled_multiply32<true>(accum[3][11], av[3], bp1[1]); paired_a<3>(a_h1, av[3]);
    }

    paired_b<1>(b_h1, bp1); qmma_pair<0, Order>(accum, av, bp0);
    paired_b<2>(b_h1, bp0); qmma_pair<1, Order>(accum, av, bp1);
    paired_b<3>(b_h1, bp1); qmma_pair<2, Order>(accum, av, bp0);
    paired_b<4>(b_h1, bp0); qmma_pair<3, Order>(accum, av, bp1);
    paired_b<5>(b_h1, bp1);
    if constexpr (Order == 1) {
        scaled_multiply32<true>(accum[0][8], av[0], bp0[0]);
        scaled_multiply32<true>(accum[0][9], av[0], bp0[1]);
        scaled_multiply32<true>(accum[1][9], av[1], bp0[1]);
        scaled_multiply32<true>(accum[1][8], av[1], bp0[0]);
    } else if constexpr (Order == 2) {
        scaled_multiply32<true>(accum[0][8], av[0], bp0[0]);
        scaled_multiply32<true>(accum[1][8], av[1], bp0[0]);
        scaled_multiply32<true>(accum[1][9], av[1], bp0[1]);
        scaled_multiply32<true>(accum[0][9], av[0], bp0[1]);
    } else {
        scaled_multiply32<true>(accum[0][8], av[0], bp0[0]);
        scaled_multiply32<true>(accum[0][9], av[0], bp0[1]);
        scaled_multiply32<true>(accum[1][8], av[1], bp0[0]);
        scaled_multiply32<true>(accum[1][9], av[1], bp0[1]);
    }
    const Word done = pair4_rows23_test_wait<Order>(accum, av, bp0, ready_nxt, nxt_ph);
    release_stage_elect(empty_cur);
    if (__builtin_expect(!done, 0)) {
        wait_barrier(ready_nxt, nxt_ph);
    }
}

// 0-bank-conflict STS.64 + LDS.128 SMEM-transpose epilogue (2 KiB/warp = 16 KiB total).
template<int TicketWidth, int Stages>
__device__ __forceinline__ void smem_fold2k_to_wg2(
        const float (&accum)[4][12][4], int t_idx,
        Byte* ring, std::uint64_t* ep_ready, std::uint64_t* ep_empty) {
    constexpr int column_groups = 96 / TicketWidth;
    constexpr int ep_words_per_slot = 8 * 4 * column_groups * 16;
    constexpr int ep_bytes_total = 2 * ep_words_per_slot * int(sizeof(Word));
    constexpr int fragments = TicketWidth / 8;

    int ep_tid;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tid));
    const int ep_warp = ep_tid >> 5;
    const int ep_lane = ep_tid & 31;

    const Word wbase = shared_address(ring) + Word(Stages * stage_bytes + ep_bytes_total + ep_warp * 2048);
    const int g = ep_lane >> 2;
    const int cp = ep_lane & 3;
    const int swz_w = (g >> 1) & 2;
    const Word wptr = wbase + Word((g << 5) | ((cp ^ swz_w) << 3));

    const int g_r = ep_lane & 7;
    const int swz_r = (g_r >> 2) & 1;
    const Word rptr_a = wbase + Word((ep_lane << 5) | (swz_r << 4));
    const Word rptr_b = wbase + Word((ep_lane << 5) | ((swz_r ^ 1) << 4));

    Word saved[4] = {};
#pragma unroll
    for (int col_group = 0; col_group < column_groups; ++col_group) {
        Word acc0 = 0, acc1 = 0;
#pragma unroll
        for (int chunk = 0; chunk < fragments; ++chunk) {
            const int c = col_group * fragments + chunk;
            if (col_group > 0 || chunk > 0) __syncwarp();
            asm volatile("st.shared.v2.u32 [%0+0],    {%1,%2};" :: "r"(wptr), "r"(__float_as_uint(accum[0][c][0])), "r"(__float_as_uint(accum[0][c][1])) : "memory");
            asm volatile("st.shared.v2.u32 [%0+256],  {%1,%2};" :: "r"(wptr), "r"(__float_as_uint(accum[1][c][0])), "r"(__float_as_uint(accum[1][c][1])) : "memory");
            asm volatile("st.shared.v2.u32 [%0+512],  {%1,%2};" :: "r"(wptr), "r"(__float_as_uint(accum[0][c][2])), "r"(__float_as_uint(accum[0][c][3])) : "memory");
            asm volatile("st.shared.v2.u32 [%0+768],  {%1,%2};" :: "r"(wptr), "r"(__float_as_uint(accum[1][c][2])), "r"(__float_as_uint(accum[1][c][3])) : "memory");
            asm volatile("st.shared.v2.u32 [%0+1024], {%1,%2};" :: "r"(wptr), "r"(__float_as_uint(accum[2][c][0])), "r"(__float_as_uint(accum[2][c][1])) : "memory");
            asm volatile("st.shared.v2.u32 [%0+1280], {%1,%2};" :: "r"(wptr), "r"(__float_as_uint(accum[3][c][0])), "r"(__float_as_uint(accum[3][c][1])) : "memory");
            asm volatile("st.shared.v2.u32 [%0+1536], {%1,%2};" :: "r"(wptr), "r"(__float_as_uint(accum[2][c][2])), "r"(__float_as_uint(accum[2][c][3])) : "memory");
            asm volatile("st.shared.v2.u32 [%0+1792], {%1,%2};" :: "r"(wptr), "r"(__float_as_uint(accum[3][c][2])), "r"(__float_as_uint(accum[3][c][3])) : "memory");
            __syncwarp();
            Word x0, x1, x2, x3, x4, x5, x6, x7;
            Word y0, y1, y2, y3, y4, y5, y6, y7;
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+0];"    : "=r"(x0),"=r"(x1),"=r"(x2),"=r"(x3) : "r"(rptr_a) : "memory");
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+0];"    : "=r"(x4),"=r"(x5),"=r"(x6),"=r"(x7) : "r"(rptr_b) : "memory");
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+1024];" : "=r"(y0),"=r"(y1),"=r"(y2),"=r"(y3) : "r"(rptr_a) : "memory");
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+1024];" : "=r"(y4),"=r"(y5),"=r"(y6),"=r"(y7) : "r"(rptr_b) : "memory");
            acc0 = fold_step(acc0, x0); acc1 = fold_step(acc1, y0);
            acc0 = fold_step(acc0, x1); acc1 = fold_step(acc1, y1);
            acc0 = fold_step(acc0, x2); acc1 = fold_step(acc1, y2);
            acc0 = fold_step(acc0, x3); acc1 = fold_step(acc1, y3);
            acc0 = fold_step(acc0, x4); acc1 = fold_step(acc1, y4);
            acc0 = fold_step(acc0, x5); acc1 = fold_step(acc1, y5);
            acc0 = fold_step(acc0, x6); acc1 = fold_step(acc1, y6);
            acc0 = fold_step(acc0, x7); acc1 = fold_step(acc1, y7);
        }
        saved[2 * col_group + 0] = acc0;
        saved[2 * col_group + 1] = acc1;
    }

    const int eslot = t_idx & 1;
    const int ephase = ((t_idx >> 1) & 1) ^ 1;
    wait_barrier(ep_empty + eslot, ephase);
    Word* ep_box = reinterpret_cast<Word*>(ring + Stages * stage_bytes);
    Word* warp_box = ep_box + eslot * ep_words_per_slot + ep_warp * (4 * column_groups * 16);
    const int ch_r = ep_lane >> 3;
    const int pair_bit = ch_r & 1;
    const int row_in_pair = g_r + 8 * (ch_r >> 1);
#pragma unroll
    for (int cg = 0; cg < column_groups; ++cg) {
        Word* cg_box = warp_box + cg * 64;
        cg_box[(0 + pair_bit) * 16 + row_in_pair] = saved[2 * cg + 0];
        cg_box[(2 + pair_bit) * 16 + row_in_pair] = saved[2 * cg + 1];
    }
    release_stage_elect(ep_ready + eslot);
}

__device__ __forceinline__ void mma_zero_init(float (&d)[4], const Word (&a)[4], const Word (&b)[2]) {
    constexpr Word alpha = 0xfeu, beta = 0x0u;
    constexpr unsigned short sel = 0;
    const float z = 0.0f;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10},{%11},{%13,%13},{%12},{%13,%13};"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "f"(z), "r"(alpha), "r"(beta), "h"(sel));
}

__device__ __forceinline__ void mma_zero_init_mem(float (&d)[4], const Word (&a)[4], const Word (&b)[2]) {
    constexpr Word alpha = 0xfeu, beta = 0x0u;
    constexpr unsigned short sel = 0;
    const float z = 0.0f;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10},{%11},{%13,%13},{%12},{%13,%13};"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "f"(z), "r"(alpha), "r"(beta), "h"(sel)
        : "memory");
}

template<int Pair, int Order = 0>
__device__ __forceinline__ void qmma_pair_zero_init(
        float (&accum)[4][12][4], const Word (&av)[4][4], const Word (&bp)[2][2]) {
    if constexpr (Order == 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            constexpr int rev = Pair & 1;
            const int r = rev ? (3 - i) : i;
            if ((i & 1) == 0) {
                mma_zero_init(accum[r][2 * Pair],     av[r], bp[0]);
                mma_zero_init(accum[r][2 * Pair + 1], av[r], bp[1]);
            } else {
                mma_zero_init(accum[r][2 * Pair + 1], av[r], bp[1]);
                mma_zero_init(accum[r][2 * Pair],     av[r], bp[0]);
            }
        }
    } else if constexpr (Order == 2) {
#pragma unroll
        for (int r = 0; r < 4; ++r) mma_zero_init(accum[r][2 * Pair],     av[r], bp[0]);
#pragma unroll
        for (int r = 3; r >= 0; --r) mma_zero_init(accum[r][2 * Pair + 1], av[r], bp[1]);
    } else {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            mma_zero_init(accum[r][2 * Pair],     av[r], bp[0]);
            mma_zero_init(accum[r][2 * Pair + 1], av[r], bp[1]);
        }
    }
}

__device__ __forceinline__ Word ep_pack_wr(Word r0, Word extra_off, int warp_stride_bytes) {
    int tid;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
    const int w = tid >> 5;
    const int l = tid & 31;
    const Word wbase = r0 + extra_off + Word(w * warp_stride_bytes);
    const int g = l >> 2;
    const int cp = l & 3;
    const int swz_w = (g >> 1) & 2;
    return wbase + Word((g << 5) | ((cp ^ swz_w) << 3));
}

__device__ __forceinline__ Word ep_calc_ra(Word r0, Word extra_off, int warp_stride_bytes) {
    int tid;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
    const int w = tid >> 5;
    const int l = tid & 31;
    const Word wbase = r0 + extra_off + Word(w * warp_stride_bytes);
    const int g_r = l & 7;
    const int swz_r = (g_r >> 2) & 1;
    return wbase + Word((l << 5) | (swz_r << 4));
}

__device__ __forceinline__ void ep_sts_lo(const float (&accum)[4][12][4], int c, Word wptr) {
    asm volatile("st.shared.v2.u32 [%0+0],   {%1,%2};" :: "r"(wptr), "r"(__float_as_uint(accum[0][c][0])), "r"(__float_as_uint(accum[0][c][1])) : "memory");
    asm volatile("st.shared.v2.u32 [%0+256], {%1,%2};" :: "r"(wptr), "r"(__float_as_uint(accum[1][c][0])), "r"(__float_as_uint(accum[1][c][1])) : "memory");
    asm volatile("st.shared.v2.u32 [%0+512], {%1,%2};" :: "r"(wptr), "r"(__float_as_uint(accum[0][c][2])), "r"(__float_as_uint(accum[0][c][3])) : "memory");
    asm volatile("st.shared.v2.u32 [%0+768], {%1,%2};" :: "r"(wptr), "r"(__float_as_uint(accum[1][c][2])), "r"(__float_as_uint(accum[1][c][3])) : "memory");
}

__device__ __forceinline__ void ep_sts_hi0(const float (&accum)[4][12][4], int c, Word wptr) {
    asm volatile("st.shared.v2.u32 [%0+0],   {%1,%2};" :: "r"(wptr), "r"(__float_as_uint(accum[2][c][0])), "r"(__float_as_uint(accum[2][c][1])) : "memory");
    asm volatile("st.shared.v2.u32 [%0+256], {%1,%2};" :: "r"(wptr), "r"(__float_as_uint(accum[3][c][0])), "r"(__float_as_uint(accum[3][c][1])) : "memory");
    asm volatile("st.shared.v2.u32 [%0+512], {%1,%2};" :: "r"(wptr), "r"(__float_as_uint(accum[2][c][2])), "r"(__float_as_uint(accum[2][c][3])) : "memory");
    asm volatile("st.shared.v2.u32 [%0+768], {%1,%2};" :: "r"(wptr), "r"(__float_as_uint(accum[3][c][2])), "r"(__float_as_uint(accum[3][c][3])) : "memory");
}

__device__ __forceinline__ void ep_lds_fold_half(Word& acc, Word ra) {
    Word t0, t1, t2, t3;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+0];" : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3) : "r"(ra) : "memory");
    acc = fold_step(acc, t0); acc = fold_step(acc, t1); acc = fold_step(acc, t2); acc = fold_step(acc, t3);
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+0];" : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3) : "r"(ra ^ 16u) : "memory");
    acc = fold_step(acc, t0); acc = fold_step(acc, t1); acc = fold_step(acc, t2); acc = fold_step(acc, t3);
}

template<int Stages>
__device__ __forceinline__ void commit_ep_w96(
        Word acc0, Word acc1, int t_idx, Word r0,
        std::uint64_t* ep_ready, std::uint64_t* ep_empty) {
    constexpr Word ep_bytes_slot = 8u * 4u * 16u * 4u;
    const int eslot = t_idx & 1;
    const int ephase = ((t_idx >> 1) & 1) ^ 1;
    wait_barrier(ep_empty + eslot, ephase);
    int tid;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
    const int w = tid >> 5;
    const int l = tid & 31;
    const int ch_r = l >> 3;
    const Word idx0 = Word(((ch_r & 1) << 4) + ((l & 7) + ((ch_r >> 1) << 3)));
    const Word dst = r0 + Word(Stages * stage_bytes) + Word(eslot) * ep_bytes_slot + Word(w * 256) + (idx0 << 2);
    asm volatile("st.shared.u32 [%0+0],   %1;" :: "r"(dst), "r"(acc0) : "memory");
    asm volatile("st.shared.u32 [%0+128], %1;" :: "r"(dst), "r"(acc1) : "memory");
    release_stage_elect(ep_ready + eslot);
}

template<int Stages>
__device__ __forceinline__ void commit_ep_w96_nowait(
        Word acc0, Word acc1, int t_idx, Word r0, std::uint64_t* ep_ready) {
    constexpr Word ep_bytes_slot = 8u * 4u * 16u * 4u;
    const int eslot = t_idx & 1;
    int tid;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
    const int w = tid >> 5;
    const int l = tid & 31;
    const int ch_r = l >> 3;
    const Word idx0 = Word(((ch_r & 1) << 4) + ((l & 7) + ((ch_r >> 1) << 3)));
    const Word dst = r0 + Word(Stages * stage_bytes) + Word(eslot) * ep_bytes_slot + Word(w * 256) + (idx0 << 2);
    asm volatile("st.shared.u32 [%0+0],   %1;" :: "r"(dst), "r"(acc0) : "memory");
    asm volatile("st.shared.u32 [%0+128], %1;" :: "r"(dst), "r"(acc1) : "memory");
    release_stage_elect(ep_ready + eslot);
}

template<int Order = 0>
__device__ __forceinline__ void step0_zb_earlywait(
        float (&accum)[4][12][4], Word (&av)[4][4], Word (&bp0)[2][2], Word (&bp1)[2][2],
        Word cur_a_u, Word cur_b_u, Word off_ab,
        std::uint64_t* empty_cur, std::uint64_t* ready_nxt, int nxt_ph) {
    Word lb;
    asm volatile("shr.u32 %0, %1, 16;" : "=r"(lb) : "r"(off_ab));
    const Word b_h0 = cur_b_u + lb;
    paired_b<1>(b_h0, bp1); qmma_pair_zero_init<0, Order>(accum, av, bp0);
    paired_b<2>(b_h0, bp0); qmma_pair_zero_init<1, Order>(accum, av, bp1);
    paired_b<3>(b_h0, bp1); qmma_pair_zero_init<2, Order>(accum, av, bp0);
    paired_b<4>(b_h0, bp0); qmma_pair_zero_init<3, Order>(accum, av, bp1);
    paired_b<5>(b_h0, bp1); qmma_pair_zero_init<4, Order>(accum, av, bp0);

    Word la, la_h1, lb_h1;
    asm volatile("and.b32 %0, %1, 65535;" : "=r"(la) : "r"(off_ab));
    asm volatile("xor.b32 %0, %1, 32;" : "=r"(la_h1) : "r"(la));
    asm volatile("xor.b32 %0, %1, 32;" : "=r"(lb_h1) : "r"(lb));
    const Word a_h1 = cur_a_u + la_h1;
    const Word b_h1 = cur_b_u + lb_h1;

    paired_b<0>(b_h1, bp0);
    mma_zero_init(accum[0][10], av[0], bp1[0]);
    mma_zero_init(accum[0][11], av[0], bp1[1]); paired_a<0>(a_h1, av[0]);
    mma_zero_init(accum[1][10], av[1], bp1[0]);
    mma_zero_init(accum[1][11], av[1], bp1[1]); paired_a<1>(a_h1, av[1]);
    mma_zero_init(accum[2][10], av[2], bp1[0]);
    mma_zero_init(accum[2][11], av[2], bp1[1]); paired_a<2>(a_h1, av[2]);
    mma_zero_init(accum[3][10], av[3], bp1[0]);
    mma_zero_init(accum[3][11], av[3], bp1[1]); paired_a<3>(a_h1, av[3]);

    paired_b<1>(b_h1, bp1); qmma_pair<0, Order>(accum, av, bp0);
    paired_b<2>(b_h1, bp0); qmma_pair<1, Order>(accum, av, bp1);
    paired_b<3>(b_h1, bp1); qmma_pair<2, Order>(accum, av, bp0);
    paired_b<4>(b_h1, bp0); qmma_pair<3, Order>(accum, av, bp1);
    paired_b<5>(b_h1, bp1);
    const Word done = pair4_rows01_test_wait<Order>(accum, av, bp0, ready_nxt, nxt_ph);
    release_stage_elect(empty_cur);
    if constexpr (Order == 1) {
        scaled_multiply32<true>(accum[2][8], av[2], bp0[0]);
        scaled_multiply32<true>(accum[2][9], av[2], bp0[1]);
        scaled_multiply32<true>(accum[3][9], av[3], bp0[1]);
        scaled_multiply32<true>(accum[3][8], av[3], bp0[0]);
    } else if constexpr (Order == 2) {
        scaled_multiply32<true>(accum[2][8], av[2], bp0[0]);
        scaled_multiply32<true>(accum[3][8], av[3], bp0[0]);
        scaled_multiply32<true>(accum[3][9], av[3], bp0[1]);
        scaled_multiply32<true>(accum[2][9], av[2], bp0[1]);
    } else {
        scaled_multiply32<true>(accum[2][8], av[2], bp0[0]);
        scaled_multiply32<true>(accum[2][9], av[2], bp0[1]);
        scaled_multiply32<true>(accum[3][8], av[3], bp0[0]);
        scaled_multiply32<true>(accum[3][9], av[3], bp0[1]);
    }
    if (__builtin_expect(!done, 0)) {
        wait_barrier(ready_nxt, nxt_ph);
    }
}

template<int Order = 0>
__device__ __forceinline__ void step0_zb_prefwait(
        float (&accum)[4][12][4], Word (&av)[4][4], Word (&bp0)[2][2], Word (&bp1)[2][2],
        Word cur_a_u, Word cur_b_u, Word off_ab,
        std::uint64_t* empty_cur, std::uint64_t* ready_nxt, int nxt_ph) {
    Word lb;
    asm volatile("shr.u32 %0, %1, 16;" : "=r"(lb) : "r"(off_ab));
    const Word b_h0 = cur_b_u + lb;
    paired_b<1>(b_h0, bp1); qmma_pair_zero_init<0, Order>(accum, av, bp0);
    paired_b<2>(b_h0, bp0); qmma_pair_zero_init<1, Order>(accum, av, bp1);
    paired_b<3>(b_h0, bp1); qmma_pair_zero_init<2, Order>(accum, av, bp0);
    paired_b<4>(b_h0, bp0); qmma_pair_zero_init<3, Order>(accum, av, bp1);
    paired_b<5>(b_h0, bp1); qmma_pair_zero_init<4, Order>(accum, av, bp0);

    Word la, la_h1, lb_h1;
    asm volatile("and.b32 %0, %1, 65535;" : "=r"(la) : "r"(off_ab));
    asm volatile("xor.b32 %0, %1, 32;" : "=r"(la_h1) : "r"(la));
    asm volatile("xor.b32 %0, %1, 32;" : "=r"(lb_h1) : "r"(lb));
    const Word a_h1 = cur_a_u + la_h1;
    const Word b_h1 = cur_b_u + lb_h1;

    paired_b<0>(b_h1, bp0);
    mma_zero_init(accum[0][10], av[0], bp1[0]);
    mma_zero_init(accum[0][11], av[0], bp1[1]); paired_a<0>(a_h1, av[0]);
    mma_zero_init(accum[1][10], av[1], bp1[0]);
    mma_zero_init(accum[1][11], av[1], bp1[1]); paired_a<1>(a_h1, av[1]);
    mma_zero_init(accum[2][10], av[2], bp1[0]);
    mma_zero_init(accum[2][11], av[2], bp1[1]); paired_a<2>(a_h1, av[2]);
    mma_zero_init(accum[3][10], av[3], bp1[0]);
    mma_zero_init(accum[3][11], av[3], bp1[1]); paired_a<3>(a_h1, av[3]);

    paired_b<1>(b_h1, bp1); qmma_pair<0, Order>(accum, av, bp0);
    paired_b<2>(b_h1, bp0); qmma_pair<1, Order>(accum, av, bp1);
    paired_b<3>(b_h1, bp1); qmma_pair<2, Order>(accum, av, bp0);
    paired_b<4>(b_h1, bp0); qmma_pair<3, Order>(accum, av, bp1);
    paired_b<5>(b_h1, bp1);
    if constexpr (Order == 1) {
        scaled_multiply32<true>(accum[0][8], av[0], bp0[0]);
        scaled_multiply32<true>(accum[0][9], av[0], bp0[1]);
        scaled_multiply32<true>(accum[1][9], av[1], bp0[1]);
        scaled_multiply32<true>(accum[1][8], av[1], bp0[0]);
    } else if constexpr (Order == 2) {
        scaled_multiply32<true>(accum[0][8], av[0], bp0[0]);
        scaled_multiply32<true>(accum[1][8], av[1], bp0[0]);
        scaled_multiply32<true>(accum[1][9], av[1], bp0[1]);
        scaled_multiply32<true>(accum[0][9], av[0], bp0[1]);
    } else {
        scaled_multiply32<true>(accum[0][8], av[0], bp0[0]);
        scaled_multiply32<true>(accum[0][9], av[0], bp0[1]);
        scaled_multiply32<true>(accum[1][8], av[1], bp0[0]);
        scaled_multiply32<true>(accum[1][9], av[1], bp0[1]);
    }
    const Word done = pair4_rows23_test_wait<Order>(accum, av, bp0, ready_nxt, nxt_ph);
    release_stage_elect(empty_cur);
    if (__builtin_expect(!done, 0)) {
        wait_barrier(ready_nxt, nxt_ph);
    }
}

template<int Pair, int C0>
__device__ __forceinline__ void pair_fold1k_2c(
        float (&accum)[4][12][4], const Word (&av)[4][4], const Word (&bp)[2][2],
        Word& acc0, Word& acc1, Word wp, Word ra) {
    Word t0, t1, t2, t3;
    ep_sts_lo(accum, C0, wp);
    __syncwarp();
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+0];" : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3) : "r"(ra) : "memory");
    scaled_multiply32<true>(accum[0][2 * Pair],     av[0], bp[0]);
    acc0 = fold_step(acc0, t0); acc0 = fold_step(acc0, t1); acc0 = fold_step(acc0, t2); acc0 = fold_step(acc0, t3);
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+0];" : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3) : "r"(ra ^ 16u) : "memory");
    scaled_multiply32<true>(accum[0][2 * Pair + 1], av[0], bp[1]);
    acc0 = fold_step(acc0, t0); acc0 = fold_step(acc0, t1); acc0 = fold_step(acc0, t2); acc0 = fold_step(acc0, t3);
    __syncwarp();
    ep_sts_hi0(accum, C0, wp);
    __syncwarp();
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+0];" : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3) : "r"(ra) : "memory");
    scaled_multiply32<true>(accum[1][2 * Pair],     av[1], bp[0]);
    acc1 = fold_step(acc1, t0); acc1 = fold_step(acc1, t1); acc1 = fold_step(acc1, t2); acc1 = fold_step(acc1, t3);
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+0];" : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3) : "r"(ra ^ 16u) : "memory");
    scaled_multiply32<true>(accum[1][2 * Pair + 1], av[1], bp[1]);
    acc1 = fold_step(acc1, t0); acc1 = fold_step(acc1, t1); acc1 = fold_step(acc1, t2); acc1 = fold_step(acc1, t3);
    __syncwarp();
    ep_sts_lo(accum, C0 + 1, wp);
    __syncwarp();
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+0];" : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3) : "r"(ra) : "memory");
    scaled_multiply32<true>(accum[2][2 * Pair],     av[2], bp[0]);
    acc0 = fold_step(acc0, t0); acc0 = fold_step(acc0, t1); acc0 = fold_step(acc0, t2); acc0 = fold_step(acc0, t3);
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+0];" : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3) : "r"(ra ^ 16u) : "memory");
    scaled_multiply32<true>(accum[2][2 * Pair + 1], av[2], bp[1]);
    acc0 = fold_step(acc0, t0); acc0 = fold_step(acc0, t1); acc0 = fold_step(acc0, t2); acc0 = fold_step(acc0, t3);
    __syncwarp();
    ep_sts_hi0(accum, C0 + 1, wp);
    __syncwarp();
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+0];" : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3) : "r"(ra) : "memory");
    scaled_multiply32<true>(accum[3][2 * Pair],     av[3], bp[0]);
    acc1 = fold_step(acc1, t0); acc1 = fold_step(acc1, t1); acc1 = fold_step(acc1, t2); acc1 = fold_step(acc1, t3);
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+0];" : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3) : "r"(ra ^ 16u) : "memory");
    scaled_multiply32<true>(accum[3][2 * Pair + 1], av[3], bp[1]);
    acc1 = fold_step(acc1, t0); acc1 = fold_step(acc1, t1); acc1 = fold_step(acc1, t2); acc1 = fold_step(acc1, t3);
    __syncwarp();
}

__device__ __forceinline__ void ep_sts_hi1k(const float (&accum)[4][12][4], int c, Word wptr) {
    asm volatile("st.shared.v2.u32 [%0+1024], {%1,%2};" :: "r"(wptr), "r"(__float_as_uint(accum[2][c][0])), "r"(__float_as_uint(accum[2][c][1])) : "memory");
    asm volatile("st.shared.v2.u32 [%0+1280], {%1,%2};" :: "r"(wptr), "r"(__float_as_uint(accum[3][c][0])), "r"(__float_as_uint(accum[3][c][1])) : "memory");
    asm volatile("st.shared.v2.u32 [%0+1536], {%1,%2};" :: "r"(wptr), "r"(__float_as_uint(accum[2][c][2])), "r"(__float_as_uint(accum[2][c][3])) : "memory");
    asm volatile("st.shared.v2.u32 [%0+1792], {%1,%2};" :: "r"(wptr), "r"(__float_as_uint(accum[3][c][2])), "r"(__float_as_uint(accum[3][c][3])) : "memory");
}

__device__ __forceinline__ void ep_lds_fold_2k(Word& acc0, Word& acc1, Word ra) {
    Word x0, x1, x2, x3, y0, y1, y2, y3;
    const Word rb = ra ^ 16u;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+0];"    : "=r"(x0),"=r"(x1),"=r"(x2),"=r"(x3) : "r"(ra) : "memory");
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+1024];" : "=r"(y0),"=r"(y1),"=r"(y2),"=r"(y3) : "r"(ra) : "memory");
    acc0 = fold_step(acc0, x0); acc1 = fold_step(acc1, y0);
    acc0 = fold_step(acc0, x1); acc1 = fold_step(acc1, y1);
    acc0 = fold_step(acc0, x2); acc1 = fold_step(acc1, y2);
    acc0 = fold_step(acc0, x3); acc1 = fold_step(acc1, y3);
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+0];"    : "=r"(x0),"=r"(x1),"=r"(x2),"=r"(x3) : "r"(rb) : "memory");
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+1024];" : "=r"(y0),"=r"(y1),"=r"(y2),"=r"(y3) : "r"(rb) : "memory");
    acc0 = fold_step(acc0, x0); acc1 = fold_step(acc1, y0);
    acc0 = fold_step(acc0, x1); acc1 = fold_step(acc1, y1);
    acc0 = fold_step(acc0, x2); acc1 = fold_step(acc1, y2);
    acc0 = fold_step(acc0, x3); acc1 = fold_step(acc1, y3);
}

// v0.9.6 0-bank-conflict [16][32] XOR-swizzled ep_box commits & last-tile epilogue (TicketWidth==96)
template<int Stages>
__device__ __forceinline__ Word ep_swz_base_w96(Word r0) {
    int tid;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
    const unsigned w = unsigned(tid >> 5);
    const unsigned l = unsigned(tid & 31);
    const unsigned ch_r = l >> 3;
    const unsigned pair_bit = ch_r & 1u;
    const unsigned wi = (l & 7u) + ((ch_r >> 1) << 3);
    const unsigned tk0 = (w << 2) | pair_bit;
    const unsigned col0 = tk0 ^ (wi << 1);
    return r0 + Word(Stages * stage_bytes) + (((wi << 5) | col0) << 2);
}

template<int Stages>
__device__ __forceinline__ void commit_ep_w96_swz_fast(
        Word acc0, Word acc1, int eslot, Word ep_dst_base, Word ep_ready_u) {
    constexpr Word ep_bytes_slot = 8u * 4u * 16u * 4u;
    const Word dst = ep_dst_base + Word(eslot) * ep_bytes_slot;
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(dst), "r"(acc0) : "memory");
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(dst ^ 8u), "r"(acc1) : "memory");
    release_stage_elect_addr(ep_ready_u + Word(eslot << 3));
}

template<int Stages>
__device__ __forceinline__ void commit_ep_w96_swz_nowait(
        Word acc0, Word acc1, int t_idx, Word r0, std::uint64_t* ep_ready) {
    const int eslot = t_idx & 1;
    const Word ep_ready_u = __shfl_sync(0xffffffffu, shared_address(ep_ready), 0);
    commit_ep_w96_swz_fast<Stages>(acc0, acc1, eslot, ep_swz_base_w96<Stages>(r0), ep_ready_u);
}

template<int Stages>
__device__ __forceinline__ void smem_fold2k_to_wg2_w96_swz(
        const float (&accum)[4][12][4], int t_idx,
        Byte* ring, std::uint64_t* ep_ready, std::uint64_t* ep_empty) {
    constexpr Word ep_bytes_total = 2u * 8u * 4u * 16u * 4u;
    int ep_tid;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tid));
    const int ep_warp = ep_tid >> 5;
    const int ep_lane = ep_tid & 31;
    const Word r0 = shared_address(ring);
    const Word wbase = r0 + Word(Stages * stage_bytes) + ep_bytes_total + Word(ep_warp * 2048);
    const int g = ep_lane >> 2;
    const int cp = ep_lane & 3;
    const int swz_w = (g >> 1) & 2;
    const Word wptr = wbase + Word((g << 5) | ((cp ^ swz_w) << 3));
    const int g_r = ep_lane & 7;
    const int swz_r = (g_r >> 2) & 1;
    const Word rptr_a = wbase + Word((ep_lane << 5) | (swz_r << 4));
    const Word rptr_b = wbase + Word((ep_lane << 5) | ((swz_r ^ 1) << 4));
    Word acc0 = 0, acc1 = 0;
#pragma unroll
    for (int c = 0; c < 12; ++c) {
        if (c > 0) __syncwarp();
        ep_sts_lo(accum, c, wptr);
        ep_sts_hi1k(accum, c, wptr);
        __syncwarp();
        Word x0, x1, x2, x3, x4, x5, x6, x7;
        Word y0, y1, y2, y3, y4, y5, y6, y7;
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+0];"    : "=r"(x0),"=r"(x1),"=r"(x2),"=r"(x3) : "r"(rptr_a) : "memory");
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+0];"    : "=r"(x4),"=r"(x5),"=r"(x6),"=r"(x7) : "r"(rptr_b) : "memory");
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+1024];" : "=r"(y0),"=r"(y1),"=r"(y2),"=r"(y3) : "r"(rptr_a) : "memory");
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+1024];" : "=r"(y4),"=r"(y5),"=r"(y6),"=r"(y7) : "r"(rptr_b) : "memory");
        acc0 = fold_step(acc0, x0); acc1 = fold_step(acc1, y0);
        acc0 = fold_step(acc0, x1); acc1 = fold_step(acc1, y1);
        acc0 = fold_step(acc0, x2); acc1 = fold_step(acc1, y2);
        acc0 = fold_step(acc0, x3); acc1 = fold_step(acc1, y3);
        acc0 = fold_step(acc0, x4); acc1 = fold_step(acc1, y4);
        acc0 = fold_step(acc0, x5); acc1 = fold_step(acc1, y5);
        acc0 = fold_step(acc0, x6); acc1 = fold_step(acc1, y6);
        acc0 = fold_step(acc0, x7); acc1 = fold_step(acc1, y7);
    }
    const int eslot = t_idx & 1;
    const int ephase = ((t_idx >> 1) & 1) ^ 1;
    wait_barrier(ep_empty + eslot, ephase);
    commit_ep_w96_swz_nowait<Stages>(acc0, acc1, t_idx, r0, ep_ready);
}

// 2 KiB/warp overlapped 2-column fold + B-outer QMMAs (4 __syncwarp vs 8, 4 temp regs -> STK=0, 0 bank conflicts!)
template<int Pair, int C0>
__device__ __forceinline__ void pair_fold2k_2c_bo(
        float (&accum)[4][12][4], const Word (&av)[4][4], const Word (&bp)[2][2],
        Word& acc0, Word& acc1, Word wp, Word ra) {
    Word t0, t1, t2, t3;
    const Word rb = ra ^ 16u;

    ep_sts_lo(accum, C0, wp);
    ep_sts_hi1k(accum, C0, wp);
    __syncwarp();
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+0];"    : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3) : "r"(ra) : "memory");
    scaled_multiply32<true>(accum[0][2 * Pair], av[0], bp[0]);
    acc0 = fold_step(acc0, t0); acc0 = fold_step(acc0, t1); acc0 = fold_step(acc0, t2); acc0 = fold_step(acc0, t3);
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+0];"    : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3) : "r"(rb) : "memory");
    scaled_multiply32<true>(accum[1][2 * Pair], av[1], bp[0]);
    acc0 = fold_step(acc0, t0); acc0 = fold_step(acc0, t1); acc0 = fold_step(acc0, t2); acc0 = fold_step(acc0, t3);
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+1024];" : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3) : "r"(ra) : "memory");
    scaled_multiply32<true>(accum[2][2 * Pair], av[2], bp[0]);
    acc1 = fold_step(acc1, t0); acc1 = fold_step(acc1, t1); acc1 = fold_step(acc1, t2); acc1 = fold_step(acc1, t3);
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+1024];" : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3) : "r"(rb) : "memory");
    scaled_multiply32<true>(accum[3][2 * Pair], av[3], bp[0]);
    acc1 = fold_step(acc1, t0); acc1 = fold_step(acc1, t1); acc1 = fold_step(acc1, t2); acc1 = fold_step(acc1, t3);
    __syncwarp();

    ep_sts_lo(accum, C0 + 1, wp);
    ep_sts_hi1k(accum, C0 + 1, wp);
    __syncwarp();
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+0];"    : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3) : "r"(ra) : "memory");
    scaled_multiply32<true>(accum[3][2 * Pair + 1], av[3], bp[1]);
    acc0 = fold_step(acc0, t0); acc0 = fold_step(acc0, t1); acc0 = fold_step(acc0, t2); acc0 = fold_step(acc0, t3);
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+0];"    : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3) : "r"(rb) : "memory");
    scaled_multiply32<true>(accum[2][2 * Pair + 1], av[2], bp[1]);
    acc0 = fold_step(acc0, t0); acc0 = fold_step(acc0, t1); acc0 = fold_step(acc0, t2); acc0 = fold_step(acc0, t3);
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+1024];" : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3) : "r"(ra) : "memory");
    scaled_multiply32<true>(accum[1][2 * Pair + 1], av[1], bp[1]);
    acc1 = fold_step(acc1, t0); acc1 = fold_step(acc1, t1); acc1 = fold_step(acc1, t2); acc1 = fold_step(acc1, t3);
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+1024];" : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3) : "r"(rb) : "memory");
    scaled_multiply32_mem(accum[0][2 * Pair + 1], av[0], bp[1]);
    acc1 = fold_step(acc1, t0); acc1 = fold_step(acc1, t1); acc1 = fold_step(acc1, t2); acc1 = fold_step(acc1, t3);
    __syncwarp();
}

// v0.9.0 SMEM-balanced 1-column fold overlapped with 1 QMMA pair (8 QMMAs = 256 SM cyc -> ZERO SMEM overload!)
// Memory-clobbered QMMAs prevent ptxas from sinking STS.64/LDS.128 past the pair!
template<int Pair, int Col, bool ZeroInit = false>
__device__ __forceinline__ void pair_fold2k_1c(
        float (&accum)[4][12][4], const Word (&av)[4][4], const Word (&bp)[2][2],
        Word& acc0, Word& acc1, Word wp, Word ra) {
    Word t0, t1, t2, t3;
    const Word rb = ra ^ 16u;
    ep_sts_lo(accum, Col, wp);
    ep_sts_hi1k(accum, Col, wp);
    __syncwarp();
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+0];"    : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3) : "r"(ra) : "memory");
    if constexpr (ZeroInit) {
        mma_zero_init_mem(accum[0][2 * Pair], av[0], bp[0]);
        mma_zero_init_mem(accum[1][2 * Pair], av[1], bp[0]);
    } else {
        scaled_multiply32_mem(accum[0][2 * Pair], av[0], bp[0]);
        scaled_multiply32_mem(accum[1][2 * Pair], av[1], bp[0]);
    }
    acc0 = fold_step(acc0, t0); acc0 = fold_step(acc0, t1); acc0 = fold_step(acc0, t2); acc0 = fold_step(acc0, t3);

    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+0];"    : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3) : "r"(rb) : "memory");
    if constexpr (ZeroInit) {
        mma_zero_init_mem(accum[2][2 * Pair], av[2], bp[0]);
        mma_zero_init_mem(accum[3][2 * Pair], av[3], bp[0]);
    } else {
        scaled_multiply32_mem(accum[2][2 * Pair], av[2], bp[0]);
        scaled_multiply32_mem(accum[3][2 * Pair], av[3], bp[0]);
    }
    acc0 = fold_step(acc0, t0); acc0 = fold_step(acc0, t1); acc0 = fold_step(acc0, t2); acc0 = fold_step(acc0, t3);

    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+1024];" : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3) : "r"(ra) : "memory");
    if constexpr (ZeroInit) {
        mma_zero_init_mem(accum[3][2 * Pair + 1], av[3], bp[1]);
        mma_zero_init_mem(accum[2][2 * Pair + 1], av[2], bp[1]);
    } else {
        scaled_multiply32_mem(accum[3][2 * Pair + 1], av[3], bp[1]);
        scaled_multiply32_mem(accum[2][2 * Pair + 1], av[2], bp[1]);
    }
    acc1 = fold_step(acc1, t0); acc1 = fold_step(acc1, t1); acc1 = fold_step(acc1, t2); acc1 = fold_step(acc1, t3);

    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+1024];" : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3) : "r"(rb) : "memory");
    if constexpr (ZeroInit) {
        mma_zero_init_mem(accum[1][2 * Pair + 1], av[1], bp[1]);
        mma_zero_init_mem(accum[0][2 * Pair + 1], av[0], bp[1]);
    } else {
        scaled_multiply32_mem(accum[1][2 * Pair + 1], av[1], bp[1]);
        scaled_multiply32_mem(accum[0][2 * Pair + 1], av[0], bp[1]);
    }
    acc1 = fold_step(acc1, t0); acc1 = fold_step(acc1, t1); acc1 = fold_step(acc1, t2); acc1 = fold_step(acc1, t3);
    __syncwarp();
}

// Memory-clobbered 2-column fold (prevents ptxas from sinking STS.64/LDS.128 to post-QMMA tail!)
template<int Pair, int C0>
__device__ __forceinline__ void pair_fold2k_2c_mem(
        float (&accum)[4][12][4], const Word (&av)[4][4], const Word (&bp)[2][2],
        Word& acc0, Word& acc1, Word wp, Word ra) {
    Word t0, t1, t2, t3;
    const Word rb = ra ^ 16u;

    ep_sts_lo(accum, C0, wp);
    ep_sts_hi1k(accum, C0, wp);
    __syncwarp();
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+0];"    : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3) : "r"(ra) : "memory");
    scaled_multiply32_mem(accum[0][2 * Pair], av[0], bp[0]);
    acc0 = fold_step(acc0, t0); acc0 = fold_step(acc0, t1); acc0 = fold_step(acc0, t2); acc0 = fold_step(acc0, t3);
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+0];"    : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3) : "r"(rb) : "memory");
    scaled_multiply32_mem(accum[1][2 * Pair], av[1], bp[0]);
    acc0 = fold_step(acc0, t0); acc0 = fold_step(acc0, t1); acc0 = fold_step(acc0, t2); acc0 = fold_step(acc0, t3);
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+1024];" : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3) : "r"(ra) : "memory");
    scaled_multiply32_mem(accum[2][2 * Pair], av[2], bp[0]);
    acc1 = fold_step(acc1, t0); acc1 = fold_step(acc1, t1); acc1 = fold_step(acc1, t2); acc1 = fold_step(acc1, t3);
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+1024];" : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3) : "r"(rb) : "memory");
    scaled_multiply32_mem(accum[3][2 * Pair], av[3], bp[0]);
    acc1 = fold_step(acc1, t0); acc1 = fold_step(acc1, t1); acc1 = fold_step(acc1, t2); acc1 = fold_step(acc1, t3);
    __syncwarp();

    ep_sts_lo(accum, C0 + 1, wp);
    ep_sts_hi1k(accum, C0 + 1, wp);
    __syncwarp();
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+0];"    : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3) : "r"(ra) : "memory");
    scaled_multiply32_mem(accum[3][2 * Pair + 1], av[3], bp[1]);
    acc0 = fold_step(acc0, t0); acc0 = fold_step(acc0, t1); acc0 = fold_step(acc0, t2); acc0 = fold_step(acc0, t3);
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+0];"    : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3) : "r"(rb) : "memory");
    scaled_multiply32_mem(accum[2][2 * Pair + 1], av[2], bp[1]);
    acc0 = fold_step(acc0, t0); acc0 = fold_step(acc0, t1); acc0 = fold_step(acc0, t2); acc0 = fold_step(acc0, t3);
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+1024];" : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3) : "r"(ra) : "memory");
    scaled_multiply32_mem(accum[1][2 * Pair + 1], av[1], bp[1]);
    acc1 = fold_step(acc1, t0); acc1 = fold_step(acc1, t1); acc1 = fold_step(acc1, t2); acc1 = fold_step(acc1, t3);
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+1024];" : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3) : "r"(rb) : "memory");
    scaled_multiply32_mem(accum[0][2 * Pair + 1], av[0], bp[1]);
    acc1 = fold_step(acc1, t0); acc1 = fold_step(acc1, t1); acc1 = fold_step(acc1, t2); acc1 = fold_step(acc1, t3);
    __syncwarp();
}

template<int Stages = 3>
__device__ __forceinline__ void final_step_ovl10_w96(
        float (&accum)[4][12][4], Word (&av)[4][4], Word (&bp0)[2][2], Word (&bp1)[2][2],
        Word cur_a_u, Word cur_b_u, Word off_ab, std::uint64_t* empty_cur,
        int t_idx, Word r0, std::uint64_t* ep_ready, std::uint64_t* ep_empty) {
    constexpr Word ep_bytes_total = 2u * 8u * 4u * 16u * 4u;
    constexpr Word scratch_off = Word(Stages * stage_bytes) + ep_bytes_total;
    Word lb;
    asm volatile("shr.u32 %0, %1, 16;" : "=r"(lb) : "r"(off_ab));
    const Word b_h0 = cur_b_u + lb;
    paired_b<1>(b_h0, bp1); qmma_pair<0>(accum, av, bp0);
    paired_b<2>(b_h0, bp0); qmma_pair<1>(accum, av, bp1);
    paired_b<3>(b_h0, bp1); qmma_pair<2>(accum, av, bp0);
    paired_b<4>(b_h0, bp0); qmma_pair<3>(accum, av, bp1);
    paired_b<5>(b_h0, bp1); qmma_pair<4>(accum, av, bp0);

    Word la, la_h1, lb_h1;
    asm volatile("and.b32 %0, %1, 65535;" : "=r"(la) : "r"(off_ab));
    asm volatile("xor.b32 %0, %1, 32;" : "=r"(la_h1) : "r"(la));
    asm volatile("xor.b32 %0, %1, 32;" : "=r"(lb_h1) : "r"(lb));
    const Word a_h1 = cur_a_u + la_h1;
    const Word b_h1 = cur_b_u + lb_h1;

    paired_b<0>(b_h1, bp0);
    scaled_multiply32<true>(accum[0][10], av[0], bp1[0]);
    scaled_multiply32<true>(accum[0][11], av[0], bp1[1]); paired_a<0>(a_h1, av[0]);
    scaled_multiply32<true>(accum[1][10], av[1], bp1[0]);
    scaled_multiply32<true>(accum[1][11], av[1], bp1[1]); paired_a<1>(a_h1, av[1]);
    scaled_multiply32<true>(accum[2][10], av[2], bp1[0]);
    scaled_multiply32<true>(accum[2][11], av[2], bp1[1]); paired_a<2>(a_h1, av[2]);
    scaled_multiply32<true>(accum[3][10], av[3], bp1[0]);
    scaled_multiply32<true>(accum[3][11], av[3], bp1[1]); paired_a<3>(a_h1, av[3]);

    const Word wp = ep_pack_wr(r0, scratch_off, 1024);
    const Word ra = ep_calc_ra(r0, scratch_off, 1024);
    Word acc0 = 0, acc1 = 0;

    paired_b<1>(b_h1, bp1); qmma_pair<0>(accum, av, bp0);
    paired_b<2>(b_h1, bp0); pair_fold1k_2c<1, 0>(accum, av, bp1, acc0, acc1, wp, ra);
    paired_b<3>(b_h1, bp1); pair_fold1k_2c<2, 2>(accum, av, bp0, acc0, acc1, wp, ra);
    paired_b<4>(b_h1, bp0); pair_fold1k_2c<3, 4>(accum, av, bp1, acc0, acc1, wp, ra);
    paired_b<5>(b_h1, bp1);
    release_stage_elect(empty_cur);
    pair_fold1k_2c<4, 6>(accum, av, bp0, acc0, acc1, wp, ra);
    pair_fold1k_2c<5, 8>(accum, av, bp1, acc0, acc1, wp, ra);

#pragma unroll
    for (int c = 10; c < 12; ++c) {
        if (c > 10) __syncwarp();
        ep_sts_lo(accum, c, wp);
        __syncwarp();
        ep_lds_fold_half(acc0, ra);
        __syncwarp();
        ep_sts_hi0(accum, c, wp);
        __syncwarp();
        ep_lds_fold_half(acc1, ra);
    }
    commit_ep_w96<Stages>(acc0, acc1, t_idx, r0, ep_ready, ep_empty);
}

// Kernel 1 (s2): 2-stage unroll-2 with 2 KiB/warp 0-bank-conflict SMEM-transpose epilogue.
// Requires K >= 256 and K % 128 == 0 (used for K=4,096 eco-k4 and power-of-two depths).
template<int TicketWidth>
__global__ __launch_bounds__(384, 1) void scan_wide_tickets_s2_smem_ep(
        const __grid_constant__ CUtensorMap a, const __grid_constant__ CUtensorMap b,
        int m, int n, int k, int fold_cols, int first_tile_row,
        const __grid_constant__ pearl_ticket::Job job, pearl_ticket::Hit* hits,
        pearl_ticket::Count* counts, size_t capacity, int first_tile_col, int swizzle, int pref_b) {
    constexpr int S = 2;
    constexpr int column_groups = 96 / TicketWidth;
    constexpr int ep_words_per_slot = 8 * 4 * column_groups * 16;
    extern __shared__ __align__(1024) Byte ring[];
    __shared__ __align__(8) std::uint64_t ready[S], empty[S], ep_ready[2], ep_empty[2];

    const int tid = threadIdx.x;
    if (tid < S) { initialize_barrier(ready + tid, 1); initialize_barrier(empty + tid, 8); }
    if (tid < 2) { initialize_barrier(ep_ready + tid, 8); initialize_barrier(ep_empty + tid, 1); }
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    __syncthreads();

    const int gm = m / tile_m;
    const int gn = n / tile_n;
    const int total_tiles = gm * gn;
    const int n_tiles = cta_tile_count(total_tiles, int(blockIdx.x), int(gridDim.x), gm, gn, swizzle);
    const int steps = k / bk;
    const int warp_u = __shfl_sync(0xffffffffu, tid >> 5, 0);

    if ((warp_u >> 2) == 2) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;"::"n"(32):"memory");
        if (warp_u == 8) {
            if ((tid & 31) == 0) {
                const int k_div_128 = k >> 7;
                const int k_div_256 = k >> 8;
                int p_phase = 1;
                const int cstride = swizzle_col_stride(swizzle);
#pragma unroll 1
                for (int t = 0; t < n_tiles; ++t) {
                    const int tile_idx = map_tile_idx(t, int(blockIdx.x), int(gridDim.x), gm, gn, swizzle);
                    const int trow = tile_idx % gm;
                    const int tcol = tile_idx / gm;
                    const int ya0 = trow * tile_m * k_div_128;
                    const int yb0 = tcol * tile_n * k_div_256;
                    const int pf_act = (trow == 0) ? pref_b : 0;
                    const int yb_next = (pf_act && (tcol + cstride < gn)) ? ((tcol + cstride) * tile_n * k_div_256) : -1;
#pragma unroll 1
                    for (int step = 0; step < steps; step += 2) {
                        wait_barrier(empty + 0, p_phase);
                        tma_issue_slot_pf(a, b, ring, ready + 0, step, steps, ya0, yb0, pf_act, yb_next);
                        wait_barrier(empty + 1, p_phase);
                        tma_issue_slot_pf(a, b, ring + stage_bytes, ready + 1, step + 1, steps, ya0, yb0, pf_act, yb_next);
                        p_phase ^= 1;
                    }
                }
            }
        } else if (warp_u == 9) {
            Word* ep_box = reinterpret_cast<Word*>(ring + S * stage_bytes);
            const int lane = tid & 31;
#pragma unroll 1
            for (int t = 0; t < n_tiles; ++t) {
                const int eslot = t & 1;
                const int ephase = (t >> 1) & 1;
                const int tile_idx = map_tile_idx(t, int(blockIdx.x), int(gridDim.x), gm, gn, swizzle);
                wait_barrier(ep_ready + eslot, ephase);
                wg2_blake3_1w<TicketWidth>(
                    ep_box + eslot * ep_words_per_slot, lane, tile_idx, gm,
                    fold_cols, first_tile_row, first_tile_col, job, hits, counts, capacity);
                release_stage_elect(ep_empty + eslot);
            }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;"::"n"(232):"memory");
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

// Kernel 2 (s3): Compact 3-stage unroll-3 with 10/12 chunk overlapped 1 KiB/warp SMEM epilogue.
// Requires K >= 384 and K % 192 == 0 (lowest board power at >= 100 TH/s on K=6,144).
template<int TicketWidth>
__global__ __launch_bounds__(384, 1) void scan_wide_tickets_s3_ovl10(
        const __grid_constant__ CUtensorMap a, const __grid_constant__ CUtensorMap b,
        int m, int n, int k, int fold_cols, int first_tile_row,
        const __grid_constant__ pearl_ticket::Job job, pearl_ticket::Hit* hits,
        pearl_ticket::Count* counts, size_t capacity, int first_tile_col, int swizzle, int pref_b) {
    constexpr int S = 3;
    constexpr int column_groups = 96 / TicketWidth;
    constexpr int ep_words_per_slot = 8 * 4 * column_groups * 16;
    extern __shared__ __align__(1024) Byte ring[];
    __shared__ __align__(8) std::uint64_t ready[S], empty[S], ep_ready[2], ep_empty[2];

    const int tid = threadIdx.x;
    if (tid < S) { initialize_barrier(ready + tid, 1); initialize_barrier(empty + tid, 8); }
    if (tid < 2) { initialize_barrier(ep_ready + tid, 8); initialize_barrier(ep_empty + tid, 1); }
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    __syncthreads();

    const int gm = m / tile_m;
    const int gn = n / tile_n;
    const int total_tiles = gm * gn;
    const int n_tiles = cta_tile_count(total_tiles, int(blockIdx.x), int(gridDim.x), gm, gn, swizzle);
    const int steps = k / bk;
    const int warp_u = __shfl_sync(0xffffffffu, tid >> 5, 0);

    if ((warp_u >> 2) == 2) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;"::"n"(32):"memory");
        if (warp_u == 8) {
            if ((tid & 31) == 0) {
                const int k_div_128 = k >> 7;
                const int k_div_256 = k >> 8;
                int p_phase = 1;
                const int cstride = swizzle_col_stride(swizzle);
#pragma unroll 1
                for (int t = 0; t < n_tiles; ++t) {
                    const int tile_idx = map_tile_idx(t, int(blockIdx.x), int(gridDim.x), gm, gn, swizzle);
                    const int trow = tile_idx % gm;
                    const int tcol = tile_idx / gm;
                    const int ya0 = trow * tile_m * k_div_128;
                    const int yb0 = tcol * tile_n * k_div_256;
                    const int pf_act = (trow == 0) ? pref_b : 0;
                    const int yb_next = (pf_act && (tcol + cstride < gn)) ? ((tcol + cstride) * tile_n * k_div_256) : -1;
#pragma unroll 1
                    for (int step = 0; step < steps; step += 3) {
                        wait_barrier(empty + 0, p_phase);
                        tma_issue_slot_pf(a, b, ring, ready + 0, step, steps, ya0, yb0, pf_act, yb_next);
                        wait_barrier(empty + 1, p_phase);
                        tma_issue_slot_pf(a, b, ring + stage_bytes, ready + 1, step + 1, steps, ya0, yb0, pf_act, yb_next);
                        wait_barrier(empty + 2, p_phase);
                        tma_issue_slot_pf(a, b, ring + 2 * stage_bytes, ready + 2, step + 2, steps, ya0, yb0, pf_act, yb_next);
                        p_phase ^= 1;
                    }
                }
            }
        } else if (warp_u == 9) {
            Word* ep_box = reinterpret_cast<Word*>(ring + S * stage_bytes);
            const int lane = tid & 31;
#pragma unroll 1
            for (int t = 0; t < n_tiles; ++t) {
                const int eslot = t & 1;
                const int ephase = (t >> 1) & 1;
                const int tile_idx = map_tile_idx(t, int(blockIdx.x), int(gridDim.x), gm, gn, swizzle);
                wait_barrier(ep_ready + eslot, ephase);
                wg2_blake3_1w<TicketWidth>(
                    ep_box + eslot * ep_words_per_slot, lane, tile_idx, gm,
                    fold_cols, first_tile_row, first_tile_col, job, hits, counts, capacity);
                release_stage_elect(ep_empty + eslot);
            }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;"::"n"(232):"memory");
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
        float accum[4][12][4] = {};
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

#pragma unroll 1
        for (int step = 0; step < steps - 3; step += 3) {
            k64_half0_and_h1_earlywait(accum, av, bp0, bp1, r0_a, r0_b, off_ab, empty + 0, ready + 1, ph);
            k64_pair5_reload(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), off_ab);
            k64_half0_and_h1_earlywait(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), off_ab, empty + 1, ready + 2, ph);
            k64_pair5_reload(accum, av, bp0, bp1, r0_a + Word(2 * stage_bytes), r0_b + Word(2 * stage_bytes), off_ab);
            ph ^= 1;
            k64_half0_and_h1_earlywait(accum, av, bp0, bp1, r0_a + Word(2 * stage_bytes), r0_b + Word(2 * stage_bytes), off_ab, empty + 2, ready + 0, ph);
            k64_pair5_reload(accum, av, bp0, bp1, r0_a, r0_b, off_ab);
        }

        if constexpr (TicketWidth != 96) {
            int c_slot = 0;
#pragma unroll 1
            for (int tail = 0; tail < 3; ++tail) {
                const Word soff = Word(c_slot * stage_bytes);
                k64_half0_and_h1(accum, av, bp0, bp1, r0_a + soff, r0_b + soff, off_ab);
                release_stage_elect(empty + c_slot);
                if (++c_slot == S) { c_slot = 0; ph ^= 1; }
                if (tail < 2) {
                    wait_barrier(ready + c_slot, ph);
                    const Word noff = Word(c_slot * stage_bytes);
                    k64_pair5_reload(accum, av, bp0, bp1, r0_a + noff, r0_b + noff, off_ab);
                } else {
                    qmma_pair<5>(accum, av, bp1);
                }
            }
            c_phase = ph;
            shfl_fold_to_wg2<TicketWidth, S>(accum, t, ring, ep_ready, ep_empty);
        } else {
#pragma unroll 1
            for (int tail = 0; tail < 2; ++tail) {
                const Word soff = Word(tail * stage_bytes);
                k64_half0_and_h1(accum, av, bp0, bp1, r0_a + soff, r0_b + soff, off_ab);
                release_stage_elect(empty + tail);
                wait_barrier(ready + tail + 1, ph);
                const Word noff = Word((tail + 1) * stage_bytes);
                k64_pair5_reload(accum, av, bp0, bp1, r0_a + noff, r0_b + noff, off_ab);
            }
            c_phase = ph ^ 1;
            final_step_ovl10_w96(
                accum, av, bp0, bp1, r0_a + Word(2 * stage_bytes), r0_b + Word(2 * stage_bytes),
                off_ab, empty + 2, t, r0, ep_ready, ep_empty);
        }
    }
}

// Kernel 3 (s3-zb): Compact 3-stage rotated unroll-3 with zero-beta step=0 (0 CS2R zero-inits)
// and 10/12 chunk overlapped 1 KiB/warp SMEM epilogue. Requires K >= 384 and K % 192 == 0.
template<int TicketWidth, int Order = 0>
__global__ __launch_bounds__(384, 1) void scan_wide_tickets_s3_zb_ovl10(
        const __grid_constant__ CUtensorMap a, const __grid_constant__ CUtensorMap b,
        int m, int n, int k, int fold_cols, int first_tile_row,
        const __grid_constant__ pearl_ticket::Job job, pearl_ticket::Hit* hits,
        pearl_ticket::Count* counts, size_t capacity, int first_tile_col, int swizzle, int pref_b) {
    constexpr int S = 3;
    constexpr int column_groups = 96 / TicketWidth;
    constexpr int ep_words_per_slot = 8 * 4 * column_groups * 16;
    extern __shared__ __align__(1024) Byte ring[];
    __shared__ __align__(8) std::uint64_t ready[S], empty[S], ep_ready[2], ep_empty[2];

    const int tid = threadIdx.x;
    if (tid < S) { initialize_barrier(ready + tid, 1); initialize_barrier(empty + tid, 8); }
    if (tid < 2) { initialize_barrier(ep_ready + tid, 8); initialize_barrier(ep_empty + tid, 1); }
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    __syncthreads();

    const int gm = m / tile_m;
    const int gn = n / tile_n;
    const int total_tiles = gm * gn;
    const int n_tiles = cta_tile_count(total_tiles, int(blockIdx.x), int(gridDim.x), gm, gn, swizzle);
    const int steps = k / bk;
    const int warp_u = __shfl_sync(0xffffffffu, tid >> 5, 0);

    if ((warp_u >> 2) == 2) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;"::"n"(32):"memory");
        if (warp_u == 8) {
            if ((tid & 31) == 0) {
                const int k_div_128 = k >> 7;
                const int k_div_256 = k >> 8;
                int p_phase = 1;
                const int cstride = swizzle_col_stride(swizzle);
#pragma unroll 1
                for (int t = 0; t < n_tiles; ++t) {
                    const int tile_idx = map_tile_idx(t, int(blockIdx.x), int(gridDim.x), gm, gn, swizzle);
                    const int trow = tile_idx % gm;
                    const int tcol = tile_idx / gm;
                    const int ya0 = trow * tile_m * k_div_128;
                    const int yb0 = tcol * tile_n * k_div_256;
                    const int pf_act = (trow == 0) ? pref_b : 0;
                    const int yb_next = (pf_act && (tcol + cstride < gn)) ? ((tcol + cstride) * tile_n * k_div_256) : -1;
#pragma unroll 1
                    for (int step = 0; step < steps; step += 3) {
                        wait_barrier(empty + 0, p_phase);
                        tma_issue_slot_pf(a, b, ring, ready + 0, step, steps, ya0, yb0, pf_act, yb_next);
                        wait_barrier(empty + 1, p_phase);
                        tma_issue_slot_pf(a, b, ring + stage_bytes, ready + 1, step + 1, steps, ya0, yb0, pf_act, yb_next);
                        wait_barrier(empty + 2, p_phase);
                        tma_issue_slot_pf(a, b, ring + 2 * stage_bytes, ready + 2, step + 2, steps, ya0, yb0, pf_act, yb_next);
                        p_phase ^= 1;
                    }
                }
            }
        } else if (warp_u == 9) {
            Word* ep_box = reinterpret_cast<Word*>(ring + S * stage_bytes);
            const int lane = tid & 31;
#pragma unroll 1
            for (int t = 0; t < n_tiles; ++t) {
                const int eslot = t & 1;
                const int ephase = (t >> 1) & 1;
                const int tile_idx = map_tile_idx(t, int(blockIdx.x), int(gridDim.x), gm, gn, swizzle);
                wait_barrier(ep_ready + eslot, ephase);
                wg2_blake3_1w<TicketWidth>(
                    ep_box + eslot * ep_words_per_slot, lane, tile_idx, gm,
                    fold_cols, first_tile_row, first_tile_col, job, hits, counts, capacity);
                release_stage_elect(ep_empty + eslot);
            }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;"::"n"(232):"memory");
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
        float accum[4][12][4]; // Uninitialized: step=0 half-0 writes with C=0.0f (RZ) via "=f".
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

        step0_zb_earlywait<Order>(accum, av, bp0, bp1, r0_a, r0_b, off_ab, empty + 0, ready + 1, ph);
        k64_pair5_reload<Order>(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), off_ab);

#pragma unroll 1
        for (int step = 1; step < steps - 2; step += 3) {
            k64_half0_and_h1_earlywait<Order>(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), off_ab, empty + 1, ready + 2, ph);
            k64_pair5_reload<Order>(accum, av, bp0, bp1, r0_a + Word(2 * stage_bytes), r0_b + Word(2 * stage_bytes), off_ab);
            ph ^= 1;
            k64_half0_and_h1_earlywait<Order>(accum, av, bp0, bp1, r0_a + Word(2 * stage_bytes), r0_b + Word(2 * stage_bytes), off_ab, empty + 2, ready + 0, ph);
            k64_pair5_reload<Order>(accum, av, bp0, bp1, r0_a, r0_b, off_ab);
            k64_half0_and_h1_earlywait<Order>(accum, av, bp0, bp1, r0_a, r0_b, off_ab, empty + 0, ready + 1, ph);
            k64_pair5_reload<Order>(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), off_ab);
        }

        k64_half0_and_h1_earlywait<Order>(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), off_ab, empty + 1, ready + 2, ph);
        k64_pair5_reload<Order>(accum, av, bp0, bp1, r0_a + Word(2 * stage_bytes), r0_b + Word(2 * stage_bytes), off_ab);
        c_phase = ph ^ 1;

        if constexpr (TicketWidth == 96) {
            final_step_ovl10_w96<3>(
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

// Kernel 4 (s2-zb): Compact 2-stage rotated unroll-2 with zero-beta step=0 (0 CS2R zero-inits)
// and 10/12 chunk overlapped 1 KiB/warp SMEM epilogue (68 KiB SMEM = +28 KiB L1 vs s3-zb).
// Supports any K >= 256 and K % 128 == 0 (K=2048, 3072, 3840, 4096, 6144, 8192...).
template<int TicketWidth, int Order = 0, bool Ovl = true>
__global__ __launch_bounds__(384, 1) void scan_wide_tickets_s2_zb_ovl10(
        const __grid_constant__ CUtensorMap a, const __grid_constant__ CUtensorMap b,
        int m, int n, int k, int fold_cols, int first_tile_row,
        const __grid_constant__ pearl_ticket::Job job, pearl_ticket::Hit* hits,
        pearl_ticket::Count* counts, size_t capacity, int first_tile_col, int swizzle, int pref_b) {
    constexpr int S = 2;
    constexpr int column_groups = 96 / TicketWidth;
    constexpr int ep_words_per_slot = 8 * 4 * column_groups * 16;
    extern __shared__ __align__(1024) Byte ring[];
    __shared__ __align__(8) std::uint64_t ready[S], empty[S], ep_ready[2], ep_empty[2];

    const int tid = threadIdx.x;
    if (tid < S) { initialize_barrier(ready + tid, 1); initialize_barrier(empty + tid, 8); }
    if (tid < 2) { initialize_barrier(ep_ready + tid, 8); initialize_barrier(ep_empty + tid, 1); }
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    __syncthreads();

    const int gm = m / tile_m;
    const int gn = n / tile_n;
    const int total_tiles = gm * gn;
    const int n_tiles = cta_tile_count(total_tiles, int(blockIdx.x), int(gridDim.x), gm, gn, swizzle);
    const int steps = k / bk;
    const int warp_u = __shfl_sync(0xffffffffu, tid >> 5, 0);

    if ((warp_u >> 2) == 2) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;"::"n"(32):"memory");
        if (warp_u == 8) {
            if ((tid & 31) == 0) {
                const int k_div_128 = k >> 7;
                const int k_div_256 = k >> 8;
                int p_phase = 1;
                const int cstride = swizzle_col_stride(swizzle);
#pragma unroll 1
                for (int t = 0; t < n_tiles; ++t) {
                    const int tile_idx = map_tile_idx(t, int(blockIdx.x), int(gridDim.x), gm, gn, swizzle);
                    const int trow = tile_idx % gm;
                    const int tcol = tile_idx / gm;
                    const int ya0 = trow * tile_m * k_div_128;
                    const int yb0 = tcol * tile_n * k_div_256;
                    const int pf_act = (trow == 0) ? pref_b : 0;
                    const int yb_next = (pf_act && (tcol + cstride < gn)) ? ((tcol + cstride) * tile_n * k_div_256) : -1;
#pragma unroll 1
                    for (int step = 0; step < steps; step += 2) {
                        wait_barrier(empty + 0, p_phase);
                        tma_issue_slot_pf(a, b, ring, ready + 0, step, steps, ya0, yb0, pf_act, yb_next);
                        wait_barrier(empty + 1, p_phase);
                        tma_issue_slot_pf(a, b, ring + stage_bytes, ready + 1, step + 1, steps, ya0, yb0, pf_act, yb_next);
                        p_phase ^= 1;
                    }
                }
            }
        } else if (warp_u == 9) {
            Word* ep_box = reinterpret_cast<Word*>(ring + S * stage_bytes);
            const int lane = tid & 31;
#pragma unroll 1
            for (int t = 0; t < n_tiles; ++t) {
                const int eslot = t & 1;
                const int ephase = (t >> 1) & 1;
                const int tile_idx = map_tile_idx(t, int(blockIdx.x), int(gridDim.x), gm, gn, swizzle);
                wait_barrier(ep_ready + eslot, ephase);
                wg2_blake3_1w<TicketWidth>(
                    ep_box + eslot * ep_words_per_slot, lane, tile_idx, gm,
                    fold_cols, first_tile_row, first_tile_col, job, hits, counts, capacity);
                release_stage_elect(ep_empty + eslot);
            }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;"::"n"(232):"memory");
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

        if constexpr (TicketWidth == 96 && Ovl) {
            final_step_ovl10_w96<2>(
                accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes),
                off_ab, empty + 1, t, r0, ep_ready, ep_empty);
        } else if constexpr (!Ovl) {
            k64_half0_and_h1(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), off_ab);
            release_stage_elect(empty + 1);
            qmma_pair<5, Order>(accum, av, bp1);
            smem_fold2k_to_wg2<TicketWidth, S>(accum, t, ring, ep_ready, ep_empty);
        } else {
            k64_half0_and_h1(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), off_ab);
            release_stage_elect(empty + 1);
            qmma_pair<5>(accum, av, bp1);
            shfl_fold_to_wg2<TicketWidth, S>(accum, t, ring, ep_ready, ep_empty);
        }
    }
}
