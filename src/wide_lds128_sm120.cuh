#pragma once

// SM120a Fragment-Permuted LDS.128 + 1D TMA (.L2::cache_hint) Wide-Ticket & Fused L2-B Kernels (v0.8.1).
// Mirrors wide_tickets_sm120.cuh's exact uniform r0_a/r0_b + single lane_off register dataflow
// so ptxas compiles strictly to REG:168 STK:0 SPILL:0 (STL=0 LDL=0) at setmaxnreg 232!

template<int Offset>
__device__ __forceinline__ void lds128_load4(Word address, Word& r0, Word& r1, Word& r2, Word& r3) {
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+%5];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(address), "n"(Offset));
}

template<int Row, int Half = 0>
__device__ __forceinline__ void lds128_a(Word address, Word (&a)[4]) {
    lds128_load4<Row * 1024 + Half * 512>(address, a[0], a[1], a[2], a[3]);
}

template<int Pair, int Half = 0>
__device__ __forceinline__ void lds128_b(Word address, Word (&b)[2][2]) {
    lds128_load4<Pair * 1024 + Half * 512>(address, b[0][0], b[0][1], b[1][0], b[1][1]);
}

template<int Order>
__device__ __forceinline__ void lds_fence_ord() {
    // Lowers to 0-cycle NOP inside QMMA shadow on SM120a; prevents ptxas from collapsing LDS.128 double-buffering!
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
}

__device__ __forceinline__ Word try_wait_barrier_nb_addr(Word addr, int phase) {
    Word done;
    asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.acquire.cta.shared::cta.b64 p,[%1],%2; selp.u32 %0,1,0,p; }"
                 : "=r"(done) : "r"(addr), "r"(phase) : "memory");
    return done;
}

__device__ __forceinline__ Word try_wait_barrier_nb(std::uint64_t* b, int phase) {
    return try_wait_barrier_nb_addr(__shfl_sync(0xffffffffu, shared_address(b), 0), phase);
}

template<int Order = 0>
__device__ __forceinline__ void qmma_pair4_anchor(float (&accum)[4][12][4], const Word (&av)[4][4], const Word (&bp)[2][2]) {
    if constexpr (Order == 2) {
        scaled_multiply32<true>(accum[0][8], av[0], bp[0]);
        scaled_multiply32<true>(accum[1][8], av[1], bp[0]);
        scaled_multiply32<true>(accum[2][8], av[2], bp[0]);
        scaled_multiply32<true>(accum[3][8], av[3], bp[0]);
        scaled_multiply32<true>(accum[3][9], av[3], bp[1]);
        scaled_multiply32<true>(accum[2][9], av[2], bp[1]);
        scaled_multiply32<true>(accum[1][9], av[1], bp[1]);
        scaled_multiply32_mem(accum[0][9], av[0], bp[1]);
    } else {
        scaled_multiply32<true>(accum[0][8], av[0], bp[0]);
        scaled_multiply32<true>(accum[0][9], av[0], bp[1]);
        scaled_multiply32<true>(accum[1][8], av[1], bp[0]);
        scaled_multiply32<true>(accum[1][9], av[1], bp[1]);
        scaled_multiply32<true>(accum[2][8], av[2], bp[0]);
        scaled_multiply32<true>(accum[2][9], av[2], bp[1]);
        scaled_multiply32<true>(accum[3][8], av[3], bp[0]);
        scaled_multiply32_mem(accum[3][9], av[3], bp[1]);
    }
}

__device__ __forceinline__ bool elect_one_sync() {
    Word pred;
    asm volatile("{ .reg .pred p; elect.sync _|p, 0xffffffff; selp.u32 %0, 1, 0, p; }" : "=r"(pred));
    return pred != 0;
}

__device__ __forceinline__ void wait_barrier_addr(Word addr, int phase) {
    Word done;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p,[%1],%2,0x989680; selp.u32 %0,1,0,p; }"
                     : "=r"(done) : "r"(addr), "r"(phase) : "memory");
    } while (!done);
}

__device__ __forceinline__ void tma_issue_slot_1d(
        const Byte* a_ptr, const Byte* b_ptr, Word dst, Word bar,
        int hint, std::uint64_t pol_a, std::uint64_t pol_b) {
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],%1;"
                 :: "r"(bar), "r"(stage_bytes) : "memory");
    if (hint) {
        // B-first issue: starts colder b_panel TMA before L2-hot a_ring!
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;"
                     :: "r"(dst + Word(tile_m * bk)), "l"(b_ptr), "r"(tile_n * bk), "r"(bar), "l"(pol_b) : "memory");
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;"
                     :: "r"(dst), "l"(a_ptr), "r"(tile_m * bk), "r"(bar), "l"(pol_a) : "memory");
    } else {
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"
                     :: "r"(dst + Word(tile_m * bk)), "l"(b_ptr), "r"(tile_n * bk), "r"(bar) : "memory");
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"
                     :: "r"(dst), "l"(a_ptr), "r"(tile_m * bk), "r"(bar) : "memory");
    }
}

__device__ __forceinline__ void tma_prefetch_b_1d(const Byte* b_ptr, int hint, std::uint64_t pol_b) {
    if (hint) {
        asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0],%1,%2;"
                     :: "l"(b_ptr), "r"(tile_n * bk), "l"(pol_b) : "memory");
    } else {
        asm volatile("cp.async.bulk.prefetch.L2.global [%0],%1;"
                     :: "l"(b_ptr), "r"(tile_n * bk) : "memory");
    }
}

__device__ __forceinline__ void tma_issue_slot_1d_pf(
        const Byte* a_tile, const Byte* b_tile, Word dst, Word bar,
        int step, int steps, int pref_b, const Byte* b_next,
        int hint, std::uint64_t pol_a, std::uint64_t pol_b) {
    const Byte* a_ptr = a_tile + (size_t(step) << 14);
    const Byte* b_ptr = b_tile + size_t(step) * 12288u;
    tma_issue_slot_1d(a_ptr, b_ptr, dst, bar, hint, pol_a, pol_b);
    if ((pref_b & 1) && step + 6 < steps) {
        tma_prefetch_b_1d(b_tile + size_t(step + 6) * 12288u, hint, pol_b);
    }
    if ((pref_b & 2) && b_next != nullptr) {
        tma_prefetch_b_1d(b_next + size_t(step) * 12288u, hint, pol_b);
    }
}

template<int Order = 0>
__device__ __forceinline__ void k64_lds128_half0_and_h1(
        float (&accum)[4][12][4], Word (&av)[4][4], Word (&bp0)[2][2], Word (&bp1)[2][2],
        Word cur_a_u, Word cur_b_u, Word lane_off) {
    Word lo;
    asm volatile("and.b32 %0, %1, 511;" : "=r"(lo) : "r"(lane_off));
    const Word b_h0 = cur_b_u + lo;
    if constexpr (Order == 2) {
        lds128_b<1, 0>(b_h0, bp1); qmma_pair<0, 2>(accum, av, bp0);
        lds_fence_ord<2>(); lds128_b<2, 0>(b_h0, bp0); qmma_pair<1, 2>(accum, av, bp1);
        lds_fence_ord<2>(); lds128_b<3, 0>(b_h0, bp1); qmma_pair<2, 2>(accum, av, bp0);
        lds_fence_ord<2>(); lds128_b<4, 0>(b_h0, bp0); qmma_pair<3, 2>(accum, av, bp1);
        lds_fence_ord<2>(); lds128_b<5, 0>(b_h0, bp1); qmma_pair4_anchor<2>(accum, av, bp0);

        scaled_multiply32<true>(accum[0][10], av[0], bp1[0]);
        scaled_multiply32<true>(accum[1][10], av[1], bp1[0]);
        scaled_multiply32<true>(accum[2][10], av[2], bp1[0]);
        scaled_multiply32<true>(accum[3][10], av[3], bp1[0]);
        Word a_h0;
        asm volatile("add.u32 %0, %1, %2;" : "=r"(a_h0) : "r"(cur_a_u), "r"(lo));
        scaled_multiply32<true>(accum[0][11], av[0], bp1[1]); lds128_a<0, 1>(a_h0, av[0]);
        lds128_b<0, 1>(b_h0, bp0);
        scaled_multiply32<true>(accum[1][11], av[1], bp1[1]); lds128_a<1, 1>(a_h0, av[1]);
        scaled_multiply32<true>(accum[2][11], av[2], bp1[1]); lds128_a<2, 1>(a_h0, av[2]);
        scaled_multiply32<true>(accum[3][11], av[3], bp1[1]); lds128_a<3, 1>(a_h0, av[3]);

        lds_fence_ord<2>(); lds128_b<1, 1>(b_h0, bp1); qmma_pair<0, 2>(accum, av, bp0);
        lds_fence_ord<2>(); lds128_b<2, 1>(b_h0, bp0); qmma_pair<1, 2>(accum, av, bp1);
        lds_fence_ord<2>(); lds128_b<3, 1>(b_h0, bp1); qmma_pair<2, 2>(accum, av, bp0);
        lds_fence_ord<2>(); lds128_b<4, 1>(b_h0, bp0); qmma_pair<3, 2>(accum, av, bp1);
        lds_fence_ord<2>(); lds128_b<5, 1>(b_h0, bp1); qmma_pair4_anchor<2>(accum, av, bp0);
    } else {
        lds128_b<1, 0>(b_h0, bp1); qmma_pair<0, Order>(accum, av, bp0);
        lds128_b<2, 0>(b_h0, bp0); qmma_pair<1, Order>(accum, av, bp1);
        lds128_b<3, 0>(b_h0, bp1); qmma_pair<2, Order>(accum, av, bp0);
        lds128_b<4, 0>(b_h0, bp0); qmma_pair<3, Order>(accum, av, bp1);
        lds128_b<5, 0>(b_h0, bp1); qmma_pair4_anchor<Order>(accum, av, bp0);

        lds128_b<0, 1>(b_h0, bp0);
        Word a_h0;
        asm volatile("add.u32 %0, %1, %2;" : "=r"(a_h0) : "r"(cur_a_u), "r"(lo));
        scaled_multiply32<true>(accum[0][10], av[0], bp1[0]);
        scaled_multiply32<true>(accum[0][11], av[0], bp1[1]); lds128_a<0, 1>(a_h0, av[0]);
        scaled_multiply32<true>(accum[1][10], av[1], bp1[0]);
        scaled_multiply32<true>(accum[1][11], av[1], bp1[1]); lds128_a<1, 1>(a_h0, av[1]);
        scaled_multiply32<true>(accum[2][10], av[2], bp1[0]);
        scaled_multiply32<true>(accum[2][11], av[2], bp1[1]); lds128_a<2, 1>(a_h0, av[2]);
        scaled_multiply32<true>(accum[3][10], av[3], bp1[0]);
        scaled_multiply32<true>(accum[3][11], av[3], bp1[1]); lds128_a<3, 1>(a_h0, av[3]);

        lds128_b<1, 1>(b_h0, bp1); qmma_pair<0, Order>(accum, av, bp0);
        lds128_b<2, 1>(b_h0, bp0); qmma_pair<1, Order>(accum, av, bp1);
        lds128_b<3, 1>(b_h0, bp1); qmma_pair<2, Order>(accum, av, bp0);
        lds128_b<4, 1>(b_h0, bp0); qmma_pair<3, Order>(accum, av, bp1);
        lds128_b<5, 1>(b_h0, bp1); qmma_pair4_anchor<Order>(accum, av, bp0);
    }
}

template<int Order = 0>
__device__ __forceinline__ void k64_lds128_pair5_reload(
        float (&accum)[4][12][4], Word (&av)[4][4], Word (&bp0)[2][2], Word (&bp1)[2][2],
        Word nxt_a_u, Word nxt_b_u, Word lane_off) {
    if constexpr (Order != 2) {
        lds_fence_ord<Order>();
    }
    Word lo, nxt_a, nxt_b;
    asm volatile("and.b32 %0, %1, 511;" : "=r"(lo) : "r"(lane_off));
    asm volatile("add.u32 %0, %1, %2;" : "=r"(nxt_a) : "r"(nxt_a_u), "r"(lo));
    asm volatile("add.u32 %0, %1, %2;" : "=r"(nxt_b) : "r"(nxt_b_u), "r"(lo));
    lds128_b<0>(nxt_b, bp0);
    scaled_multiply32<true>(accum[0][10], av[0], bp1[0]);
    scaled_multiply32<true>(accum[1][10], av[1], bp1[0]);
    scaled_multiply32<true>(accum[2][10], av[2], bp1[0]);
    scaled_multiply32<true>(accum[3][10], av[3], bp1[0]);
    scaled_multiply32<true>(accum[0][11], av[0], bp1[1]); lds128_a<0>(nxt_a, av[0]);
    scaled_multiply32<true>(accum[1][11], av[1], bp1[1]); lds128_a<1>(nxt_a, av[1]);
    scaled_multiply32<true>(accum[2][11], av[2], bp1[1]); lds128_a<2>(nxt_a, av[2]);
    scaled_multiply32<true>(accum[3][11], av[3], bp1[1]); lds128_a<3>(nxt_a, av[3]);
    if constexpr (Order != 2) {
        lds_fence_ord<Order>();
    }
}

template<int Order = 0>
__device__ __forceinline__ void k64_lds128_half0_and_h1_earlywait(
        float (&accum)[4][12][4], Word (&av)[4][4], Word (&bp0)[2][2], Word (&bp1)[2][2],
        Word cur_a_u, Word cur_b_u, Word lane_off,
        std::uint64_t* empty_cur, std::uint64_t* ready_nxt, int nxt_ph) {
    Word lo;
    asm volatile("and.b32 %0, %1, 511;" : "=r"(lo) : "r"(lane_off));
    const Word b_h0 = cur_b_u + lo;
    lds128_b<1, 0>(b_h0, bp1); qmma_pair<0, Order>(accum, av, bp0);
    lds_fence_ord<Order>(); lds128_b<2, 0>(b_h0, bp0); qmma_pair<1, Order>(accum, av, bp1);
    lds_fence_ord<Order>(); lds128_b<3, 0>(b_h0, bp1); qmma_pair<2, Order>(accum, av, bp0);
    lds_fence_ord<Order>(); lds128_b<4, 0>(b_h0, bp0); qmma_pair<3, Order>(accum, av, bp1);
    lds_fence_ord<Order>(); lds128_b<5, 0>(b_h0, bp1); qmma_pair4_anchor<Order>(accum, av, bp0);

    lds_fence_ord<Order>();
    lds128_b<0, 1>(b_h0, bp0);
    scaled_multiply32<true>(accum[0][10], av[0], bp1[0]);
    scaled_multiply32<true>(accum[1][10], av[1], bp1[0]);
    scaled_multiply32<true>(accum[2][10], av[2], bp1[0]);
    scaled_multiply32<true>(accum[3][10], av[3], bp1[0]);
    Word a_h0;
    asm volatile("add.u32 %0, %1, %2;" : "=r"(a_h0) : "r"(cur_a_u), "r"(lo));
    scaled_multiply32<true>(accum[0][11], av[0], bp1[1]); lds128_a<0, 1>(a_h0, av[0]);
    scaled_multiply32<true>(accum[1][11], av[1], bp1[1]); lds128_a<1, 1>(a_h0, av[1]);
    scaled_multiply32<true>(accum[2][11], av[2], bp1[1]); lds128_a<2, 1>(a_h0, av[2]);
    scaled_multiply32<true>(accum[3][11], av[3], bp1[1]); lds128_a<3, 1>(a_h0, av[3]);

    lds_fence_ord<Order>(); lds128_b<1, 1>(b_h0, bp1); qmma_pair<0, Order>(accum, av, bp0);
    lds_fence_ord<Order>(); lds128_b<2, 1>(b_h0, bp0); qmma_pair<1, Order>(accum, av, bp1);
    lds_fence_ord<Order>(); lds128_b<3, 1>(b_h0, bp1); qmma_pair<2, Order>(accum, av, bp0);
    lds_fence_ord<Order>(); lds128_b<4, 1>(b_h0, bp0); qmma_pair<3, Order>(accum, av, bp1);
    lds_fence_ord<Order>(); lds128_b<5, 1>(b_h0, bp1);
    const Word done = pair4_col8_test_wait(accum, av, bp0[0], ready_nxt, nxt_ph);
    release_stage_elect(empty_cur);
    scaled_multiply32<true>(accum[3][9], av[3], bp0[1]);
    scaled_multiply32<true>(accum[2][9], av[2], bp0[1]);
    scaled_multiply32<true>(accum[1][9], av[1], bp0[1]);
    scaled_multiply32<true>(accum[0][9], av[0], bp0[1]);
    if (__builtin_expect(!done, 0)) {
        wait_barrier(ready_nxt, nxt_ph);
    }
}

template<int Order = 0>
__device__ __forceinline__ void k64_lds128_half0_and_h1_prefwait(
        float (&accum)[4][12][4], Word (&av)[4][4], Word (&bp0)[2][2], Word (&bp1)[2][2],
        Word cur_a_u, Word cur_b_u, Word lane_off,
        std::uint64_t* empty_cur, std::uint64_t* ready_nxt, int nxt_ph) {
    Word lo;
    asm volatile("and.b32 %0, %1, 511;" : "=r"(lo) : "r"(lane_off));
    const Word b_h0 = cur_b_u + lo;
    lds128_b<1, 0>(b_h0, bp1); qmma_pair<0, Order>(accum, av, bp0);
    lds_fence_ord<Order>(); lds128_b<2, 0>(b_h0, bp0); qmma_pair<1, Order>(accum, av, bp1);
    lds_fence_ord<Order>(); lds128_b<3, 0>(b_h0, bp1); qmma_pair<2, Order>(accum, av, bp0);
    lds_fence_ord<Order>(); lds128_b<4, 0>(b_h0, bp0); qmma_pair<3, Order>(accum, av, bp1);
    lds_fence_ord<Order>(); lds128_b<5, 0>(b_h0, bp1); qmma_pair4_anchor<Order>(accum, av, bp0);

    lds_fence_ord<Order>();
    lds128_b<0, 1>(b_h0, bp0);
    scaled_multiply32<true>(accum[0][10], av[0], bp1[0]);
    scaled_multiply32<true>(accum[1][10], av[1], bp1[0]);
    scaled_multiply32<true>(accum[2][10], av[2], bp1[0]);
    scaled_multiply32<true>(accum[3][10], av[3], bp1[0]);
    Word a_h0;
    asm volatile("add.u32 %0, %1, %2;" : "=r"(a_h0) : "r"(cur_a_u), "r"(lo));
    scaled_multiply32<true>(accum[0][11], av[0], bp1[1]); lds128_a<0, 1>(a_h0, av[0]);
    scaled_multiply32<true>(accum[1][11], av[1], bp1[1]); lds128_a<1, 1>(a_h0, av[1]);
    scaled_multiply32<true>(accum[2][11], av[2], bp1[1]); lds128_a<2, 1>(a_h0, av[2]);
    scaled_multiply32<true>(accum[3][11], av[3], bp1[1]); lds128_a<3, 1>(a_h0, av[3]);

    lds_fence_ord<Order>(); lds128_b<1, 1>(b_h0, bp1); qmma_pair<0, Order>(accum, av, bp0);
    lds_fence_ord<Order>(); lds128_b<2, 1>(b_h0, bp0); qmma_pair<1, Order>(accum, av, bp1);
    lds_fence_ord<Order>(); lds128_b<3, 1>(b_h0, bp1); qmma_pair<2, Order>(accum, av, bp0);
    lds_fence_ord<Order>(); lds128_b<4, 1>(b_h0, bp0); qmma_pair<3, Order>(accum, av, bp1);
    lds_fence_ord<Order>(); lds128_b<5, 1>(b_h0, bp1);
    scaled_multiply32<true>(accum[0][8], av[0], bp0[0]);
    scaled_multiply32<true>(accum[1][8], av[1], bp0[0]);
    scaled_multiply32<true>(accum[2][8], av[2], bp0[0]);
    scaled_multiply32<true>(accum[3][8], av[3], bp0[0]);
    const Word done = pair4_col9_test_wait(accum, av, bp0[1], ready_nxt, nxt_ph);
    release_stage_elect(empty_cur);
    if (__builtin_expect(!done, 0)) {
        wait_barrier(ready_nxt, nxt_ph);
    }
}

template<int Order = 0>
__device__ __forceinline__ void step0_zb_lds128_earlywait(
        float (&accum)[4][12][4], Word (&av)[4][4], Word (&bp0)[2][2], Word (&bp1)[2][2],
        Word cur_a_u, Word cur_b_u, Word lane_off,
        std::uint64_t* empty_cur, std::uint64_t* ready_nxt, int nxt_ph) {
    Word lo;
    asm volatile("and.b32 %0, %1, 511;" : "=r"(lo) : "r"(lane_off));
    const Word b_h0 = cur_b_u + lo;
    lds128_b<1, 0>(b_h0, bp1); qmma_pair_zero_init<0, Order>(accum, av, bp0);
    lds_fence_ord<Order>(); lds128_b<2, 0>(b_h0, bp0); qmma_pair_zero_init<1, Order>(accum, av, bp1);
    lds_fence_ord<Order>(); lds128_b<3, 0>(b_h0, bp1); qmma_pair_zero_init<2, Order>(accum, av, bp0);
    lds_fence_ord<Order>(); lds128_b<4, 0>(b_h0, bp0); qmma_pair_zero_init<3, Order>(accum, av, bp1);
    lds_fence_ord<Order>(); lds128_b<5, 0>(b_h0, bp1); qmma_pair_zero_init<4, Order>(accum, av, bp0);

    lds_fence_ord<Order>();
    mma_zero_init(accum[0][10], av[0], bp1[0]);
    mma_zero_init(accum[1][10], av[1], bp1[0]);
    mma_zero_init(accum[2][10], av[2], bp1[0]);
    mma_zero_init(accum[3][10], av[3], bp1[0]);
    Word a_h0;
    asm volatile("add.u32 %0, %1, %2;" : "=r"(a_h0) : "r"(cur_a_u), "r"(lo));
    mma_zero_init(accum[0][11], av[0], bp1[1]); lds128_a<0, 1>(a_h0, av[0]);
    lds128_b<0, 1>(b_h0, bp0);
    mma_zero_init(accum[1][11], av[1], bp1[1]); lds128_a<1, 1>(a_h0, av[1]);
    mma_zero_init(accum[2][11], av[2], bp1[1]); lds128_a<2, 1>(a_h0, av[2]);
    mma_zero_init(accum[3][11], av[3], bp1[1]); lds128_a<3, 1>(a_h0, av[3]);

    lds_fence_ord<Order>(); lds128_b<1, 1>(b_h0, bp1); qmma_pair<0, Order>(accum, av, bp0);
    lds_fence_ord<Order>(); lds128_b<2, 1>(b_h0, bp0); qmma_pair<1, Order>(accum, av, bp1);
    lds_fence_ord<Order>(); lds128_b<3, 1>(b_h0, bp1); qmma_pair<2, Order>(accum, av, bp0);
    lds_fence_ord<Order>(); lds128_b<4, 1>(b_h0, bp0); qmma_pair<3, Order>(accum, av, bp1);
    lds_fence_ord<Order>(); lds128_b<5, 1>(b_h0, bp1);
    const Word done = pair4_col8_test_wait(accum, av, bp0[0], ready_nxt, nxt_ph);
    release_stage_elect(empty_cur);
    scaled_multiply32<true>(accum[3][9], av[3], bp0[1]);
    scaled_multiply32<true>(accum[2][9], av[2], bp0[1]);
    scaled_multiply32<true>(accum[1][9], av[1], bp0[1]);
    scaled_multiply32<true>(accum[0][9], av[0], bp0[1]);
    if (__builtin_expect(!done, 0)) {
        wait_barrier(ready_nxt, nxt_ph);
    }
}

template<int Order = 0>
__device__ __forceinline__ void step0_zb_lds128_prefwait(
        float (&accum)[4][12][4], Word (&av)[4][4], Word (&bp0)[2][2], Word (&bp1)[2][2],
        Word cur_a_u, Word cur_b_u, Word lane_off,
        std::uint64_t* empty_cur, std::uint64_t* ready_nxt, int nxt_ph) {
    Word lo;
    asm volatile("and.b32 %0, %1, 511;" : "=r"(lo) : "r"(lane_off));
    const Word b_h0 = cur_b_u + lo;
    lds128_b<1, 0>(b_h0, bp1); qmma_pair_zero_init<0, Order>(accum, av, bp0);
    lds_fence_ord<Order>(); lds128_b<2, 0>(b_h0, bp0); qmma_pair_zero_init<1, Order>(accum, av, bp1);
    lds_fence_ord<Order>(); lds128_b<3, 0>(b_h0, bp1); qmma_pair_zero_init<2, Order>(accum, av, bp0);
    lds_fence_ord<Order>(); lds128_b<4, 0>(b_h0, bp0); qmma_pair_zero_init<3, Order>(accum, av, bp1);
    lds_fence_ord<Order>(); lds128_b<5, 0>(b_h0, bp1); qmma_pair_zero_init<4, Order>(accum, av, bp0);

    lds_fence_ord<Order>();
    mma_zero_init(accum[0][10], av[0], bp1[0]);
    mma_zero_init(accum[1][10], av[1], bp1[0]);
    mma_zero_init(accum[2][10], av[2], bp1[0]);
    mma_zero_init(accum[3][10], av[3], bp1[0]);
    Word a_h0;
    asm volatile("add.u32 %0, %1, %2;" : "=r"(a_h0) : "r"(cur_a_u), "r"(lo));
    mma_zero_init(accum[0][11], av[0], bp1[1]); lds128_a<0, 1>(a_h0, av[0]);
    lds128_b<0, 1>(b_h0, bp0);
    mma_zero_init(accum[1][11], av[1], bp1[1]); lds128_a<1, 1>(a_h0, av[1]);
    mma_zero_init(accum[2][11], av[2], bp1[1]); lds128_a<2, 1>(a_h0, av[2]);
    mma_zero_init(accum[3][11], av[3], bp1[1]); lds128_a<3, 1>(a_h0, av[3]);

    lds_fence_ord<Order>(); lds128_b<1, 1>(b_h0, bp1); qmma_pair<0, Order>(accum, av, bp0);
    lds_fence_ord<Order>(); lds128_b<2, 1>(b_h0, bp0); qmma_pair<1, Order>(accum, av, bp1);
    lds_fence_ord<Order>(); lds128_b<3, 1>(b_h0, bp1); qmma_pair<2, Order>(accum, av, bp0);
    lds_fence_ord<Order>(); lds128_b<4, 1>(b_h0, bp0); qmma_pair<3, Order>(accum, av, bp1);
    lds_fence_ord<Order>(); lds128_b<5, 1>(b_h0, bp1);
    scaled_multiply32<true>(accum[0][8], av[0], bp0[0]);
    scaled_multiply32<true>(accum[1][8], av[1], bp0[0]);
    scaled_multiply32<true>(accum[2][8], av[2], bp0[0]);
    scaled_multiply32<true>(accum[3][8], av[3], bp0[0]);
    const Word done = pair4_col9_test_wait(accum, av, bp0[1], ready_nxt, nxt_ph);
    release_stage_elect(empty_cur);
    if (__builtin_expect(!done, 0)) {
        wait_barrier(ready_nxt, nxt_ph);
    }
}

// v0.9.0 Cross-Tile step0: folds prev tile's cols 7..11 + non-blocking ep_empty wait + commits prev tile
// COMPLETELY OVERLAPPED with current tile's step0 half-0 (ZERO inter-tile bubble, ZERO extra accum regs!).
template<int Stages = 2, int Order = 0, bool SwzEp = false>
__device__ __forceinline__ void step0_zb_lds128_xtile_prefwait(
        float (&accum)[4][12][4], Word (&av)[4][4], Word (&bp0)[2][2], Word (&bp1)[2][2],
        Word cur_a_u, Word cur_b_u, Word lane_off,
        std::uint64_t* empty_cur, std::uint64_t* ready_nxt, int nxt_ph,
        Word acc0, Word acc1, int prev_t, Word r0,
        std::uint64_t* ep_ready, std::uint64_t* ep_empty) {
    constexpr Word ep_bytes_total = 2u * 8u * 4u * 16u * 4u;
    constexpr Word scratch_off = Word(Stages * stage_bytes) + ep_bytes_total;
    const Word wp = ep_pack_wr(r0, scratch_off, 2048);
    const Word ra = ep_calc_ra(r0, scratch_off, 2048);

    Word lo;
    asm volatile("and.b32 %0, %1, 511;" : "=r"(lo) : "r"(lane_off));
    const Word b_h0 = cur_b_u + lo;

    // Pair 0 writes cols 0..1 (already folded!), folds prev col 7
    lds128_b<1, 0>(b_h0, bp1); pair_fold2k_1c<0, 7, true>(accum, av, bp0, acc0, acc1, wp, ra);
    // Pair 1 writes cols 2..3 (dead!), folds prev col 8
    lds128_b<2, 0>(b_h0, bp0); pair_fold2k_1c<1, 8, true>(accum, av, bp1, acc0, acc1, wp, ra);
    // Pair 2 writes cols 4..5 (dead!), folds prev col 9
    lds128_b<3, 0>(b_h0, bp1); pair_fold2k_1c<2, 9, true>(accum, av, bp0, acc0, acc1, wp, ra);
    // Non-blocking ep_empty test hidden across Pairs 3 & 4 (512 SM cycles!)
    const int eslot = prev_t & 1;
    const int ephase = ((prev_t >> 1) & 1) ^ 1;
    const Word ep_done = try_wait_barrier_nb(ep_empty + eslot, ephase);
    // Pair 3 writes cols 6..7 (col 7 just folded in pair 0!), folds prev col 10
    lds128_b<4, 0>(b_h0, bp0); pair_fold2k_1c<3, 10, true>(accum, av, bp1, acc0, acc1, wp, ra);
    // Pair 4 writes cols 8..9 (cols 8..9 folded in pairs 1..2!), folds prev col 11
    lds128_b<5, 0>(b_h0, bp1); pair_fold2k_1c<4, 11, true>(accum, av, bp0, acc0, acc1, wp, ra);
    if (__builtin_expect(!ep_done, 0)) {
        wait_barrier_addr(__shfl_sync(0xffffffffu, shared_address(ep_empty + eslot), 0), ephase);
    }
    if constexpr (SwzEp) commit_ep_w96_swz_nowait<Stages>(acc0, acc1, prev_t, r0, ep_ready);
    else commit_ep_w96_nowait<Stages>(acc0, acc1, prev_t, r0, ep_ready);

    // Pair 5 writes cols 10..11 (acc0/acc1/wp/ra all dead -> strict STACK:0!) + loads half-1 av[0..3], bp0
    mma_zero_init(accum[0][10], av[0], bp1[0]);
    mma_zero_init(accum[1][10], av[1], bp1[0]);
    mma_zero_init(accum[2][10], av[2], bp1[0]);
    mma_zero_init(accum[3][10], av[3], bp1[0]);
    Word a_h0;
    asm volatile("add.u32 %0, %1, %2;" : "=r"(a_h0) : "r"(cur_a_u), "r"(lo));
    mma_zero_init(accum[0][11], av[0], bp1[1]); lds128_a<0, 1>(a_h0, av[0]);
    lds128_b<0, 1>(b_h0, bp0);
    mma_zero_init(accum[1][11], av[1], bp1[1]); lds128_a<1, 1>(a_h0, av[1]);
    mma_zero_init(accum[2][11], av[2], bp1[1]); lds128_a<2, 1>(a_h0, av[2]);
    mma_zero_init(accum[3][11], av[3], bp1[1]); lds128_a<3, 1>(a_h0, av[3]);

    lds_fence_ord<Order>(); lds128_b<1, 1>(b_h0, bp1); qmma_pair<0, Order>(accum, av, bp0);
    lds_fence_ord<Order>(); lds128_b<2, 1>(b_h0, bp0); qmma_pair<1, Order>(accum, av, bp1);
    lds_fence_ord<Order>(); lds128_b<3, 1>(b_h0, bp1); qmma_pair<2, Order>(accum, av, bp0);
    lds_fence_ord<Order>(); lds128_b<4, 1>(b_h0, bp0); qmma_pair<3, Order>(accum, av, bp1);
    lds_fence_ord<Order>(); lds128_b<5, 1>(b_h0, bp1);
    scaled_multiply32<true>(accum[0][8], av[0], bp0[0]);
    scaled_multiply32<true>(accum[1][8], av[1], bp0[0]);
    scaled_multiply32<true>(accum[2][8], av[2], bp0[0]);
    scaled_multiply32<true>(accum[3][8], av[3], bp0[0]);
    const Word done = pair4_col9_test_wait(accum, av, bp0[1], ready_nxt, nxt_ph);
    release_stage_elect_addr(__shfl_sync(0xffffffffu, shared_address(empty_cur), 0));
    if (__builtin_expect(!done, 0)) {
        wait_barrier_addr(__shfl_sync(0xffffffffu, shared_address(ready_nxt), 0), nxt_ph);
    }
}

// v0.9.7 Bubble-Free Cross-Tile final_step (for all tiles t < n_tiles - 1):
// - Moves 2-col fold from Pair 4 -> Pair 3 (no branch boundary!) so Pair 4 folds ONLY col 5 (kills 185c bubble!)
// - Pair 5 folds col 6 completely BEFORE Q95 (kills +43c tail bubble!) + B-outer Rb.reuse + next-tile stage-0 reload.
template<int Stages = 2, int Order = 0>
__device__ __forceinline__ void final_step_lds128_xtile_mid_w96(
        float (&accum)[4][12][4], Word (&av)[4][4], Word (&bp0)[2][2], Word (&bp1)[2][2],
        Word cur_a_u, Word cur_b_u, Word nxt_a_u, Word nxt_b_u, Word lane_off,
        std::uint64_t* empty_cur, std::uint64_t* ready_nxt, int nxt_ph,
        Word r0, Word& out_acc0, Word& out_acc1) {
    constexpr Word ep_bytes_total = 2u * 8u * 4u * 16u * 4u;
    constexpr Word scratch_off = Word(Stages * stage_bytes) + ep_bytes_total;
    Word lo;
    asm volatile("and.b32 %0, %1, 511;" : "=r"(lo) : "r"(lane_off));
    const Word b_h0 = cur_b_u + lo;

    lds128_b<1, 0>(b_h0, bp1); qmma_pair<0, Order>(accum, av, bp0);
    lds_fence_ord<Order>(); lds128_b<2, 0>(b_h0, bp0); qmma_pair<1, Order>(accum, av, bp1);
    lds_fence_ord<Order>(); lds128_b<3, 0>(b_h0, bp1); qmma_pair<2, Order>(accum, av, bp0);
    lds_fence_ord<Order>(); lds128_b<4, 0>(b_h0, bp0); qmma_pair<3, Order>(accum, av, bp1);
    lds_fence_ord<Order>(); lds128_b<5, 0>(b_h0, bp1); qmma_pair4_anchor<Order>(accum, av, bp0);

    lds128_b<0, 1>(b_h0, bp0);
    scaled_multiply32<true>(accum[0][10], av[0], bp1[0]);
    scaled_multiply32<true>(accum[1][10], av[1], bp1[0]);
    scaled_multiply32<true>(accum[2][10], av[2], bp1[0]);
    scaled_multiply32<true>(accum[3][10], av[3], bp1[0]);
    Word a_h0;
    asm volatile("add.u32 %0, %1, %2;" : "=r"(a_h0) : "r"(cur_a_u), "r"(lo));
    scaled_multiply32<true>(accum[0][11], av[0], bp1[1]); lds128_a<0, 1>(a_h0, av[0]);
    scaled_multiply32<true>(accum[1][11], av[1], bp1[1]); lds128_a<1, 1>(a_h0, av[1]);
    scaled_multiply32<true>(accum[2][11], av[2], bp1[1]); lds128_a<2, 1>(a_h0, av[2]);
    scaled_multiply32<true>(accum[3][11], av[3], bp1[1]); lds128_a<3, 1>(a_h0, av[3]);

    const Word wp = ep_pack_wr(r0, scratch_off, 2048);
    const Word ra = ep_calc_ra(r0, scratch_off, 2048);
    Word acc0 = 0, acc1 = 0;

    lds128_b<1, 1>(b_h0, bp1); qmma_pair<0, Order>(accum, av, bp0);
    lds128_b<2, 1>(b_h0, bp0); pair_fold2k_1c<1, 0, false>(accum, av, bp1, acc0, acc1, wp, ra);
    lds128_b<3, 1>(b_h0, bp1); pair_fold2k_2c_mem<2, 1>(accum, av, bp0, acc0, acc1, wp, ra);
    lds128_b<4, 1>(b_h0, bp0); pair_fold2k_2c_mem<3, 3>(accum, av, bp1, acc0, acc1, wp, ra);
    lds128_b<5, 1>(b_h0, bp1);
    release_stage_elect_addr(__shfl_sync(0xffffffffu, shared_address(empty_cur), 0));
    const Word done = try_wait_barrier_nb(ready_nxt, nxt_ph);
    pair_fold2k_1c<4, 5, false>(accum, av, bp0, acc0, acc1, wp, ra);
    if (__builtin_expect(!done, 0)) {
        wait_barrier_addr(__shfl_sync(0xffffffffu, shared_address(ready_nxt), 0), nxt_ph);
    }

    // Pair 5: fold col 6 (all 16 fold_steps complete BEFORE Q95!) + reload next tile's stage 0 bp0 & av[0..3]!
    Word nxt_a, nxt_b;
    asm volatile("add.u32 %0, %1, %2;" : "=r"(nxt_b) : "r"(nxt_b_u), "r"(lo));
    lds128_b<0>(nxt_b, bp0);
    asm volatile("add.u32 %0, %1, %2;" : "=r"(nxt_a) : "r"(nxt_a_u), "r"(lo));

    Word t0, t1, t2, t3;
    const Word rb = ra ^ 16u;
    ep_sts_lo(accum, 6, wp);
    ep_sts_hi1k(accum, 6, wp);
    __syncwarp();
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+0];"    : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3) : "r"(ra) : "memory");
    scaled_multiply32_mem(accum[0][10], av[0], bp1[0]);
    scaled_multiply32_mem(accum[1][10], av[1], bp1[0]);
    acc0 = fold_step(acc0, t0); acc0 = fold_step(acc0, t1); acc0 = fold_step(acc0, t2); acc0 = fold_step(acc0, t3);

    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+0];"    : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3) : "r"(rb) : "memory");
    scaled_multiply32_mem(accum[2][10], av[2], bp1[0]);
    scaled_multiply32_mem(accum[3][10], av[3], bp1[0]);
    acc0 = fold_step(acc0, t0); acc0 = fold_step(acc0, t1); acc0 = fold_step(acc0, t2); acc0 = fold_step(acc0, t3);

    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+1024];" : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3) : "r"(ra) : "memory");
    scaled_multiply32_mem(accum[0][11], av[0], bp1[1]); lds128_a<0>(nxt_a, av[0]);
    acc1 = fold_step(acc1, t0); acc1 = fold_step(acc1, t1); acc1 = fold_step(acc1, t2); acc1 = fold_step(acc1, t3);

    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+1024];" : "=r"(t0),"=r"(t1),"=r"(t2),"=r"(t3) : "r"(rb) : "memory");
    scaled_multiply32_mem(accum[1][11], av[1], bp1[1]); lds128_a<1>(nxt_a, av[1]);
    scaled_multiply32_mem(accum[2][11], av[2], bp1[1]); lds128_a<2>(nxt_a, av[2]);
    acc1 = fold_step(acc1, t0); acc1 = fold_step(acc1, t1); acc1 = fold_step(acc1, t2); acc1 = fold_step(acc1, t3);
    scaled_multiply32_mem(accum[3][11], av[3], bp1[1]); lds128_a<3>(nxt_a, av[3]);
    __syncwarp();

    out_acc0 = acc0;
    out_acc1 = acc1;
}

template<int Stages = 3, int Order = 0>
__device__ __forceinline__ void final_step_lds128_ovl10_w96(
        float (&accum)[4][12][4], Word (&av)[4][4], Word (&bp0)[2][2], Word (&bp1)[2][2],
        Word cur_a_u, Word cur_b_u, Word lane_off, std::uint64_t* empty_cur,
        int t_idx, Word r0, std::uint64_t* ep_ready, std::uint64_t* ep_empty) {
    constexpr Word ep_bytes_total = 2u * 8u * 4u * 16u * 4u;
    constexpr Word scratch_off = Word(Stages * stage_bytes) + ep_bytes_total;
    Word lo;
    asm volatile("and.b32 %0, %1, 511;" : "=r"(lo) : "r"(lane_off));
    const Word b_h0 = cur_b_u + lo;
    lds128_b<1, 0>(b_h0, bp1); qmma_pair<0, Order>(accum, av, bp0);
    lds_fence_ord<Order>(); lds128_b<2, 0>(b_h0, bp0); qmma_pair<1, Order>(accum, av, bp1);
    lds_fence_ord<Order>(); lds128_b<3, 0>(b_h0, bp1); qmma_pair<2, Order>(accum, av, bp0);
    lds_fence_ord<Order>(); lds128_b<4, 0>(b_h0, bp0); qmma_pair<3, Order>(accum, av, bp1);
    lds_fence_ord<Order>(); lds128_b<5, 0>(b_h0, bp1); qmma_pair<4, Order>(accum, av, bp0);

    if constexpr (Order == 2) {
        scaled_multiply32<true>(accum[0][10], av[0], bp1[0]);
        scaled_multiply32<true>(accum[1][10], av[1], bp1[0]);
        scaled_multiply32<true>(accum[2][10], av[2], bp1[0]);
        scaled_multiply32<true>(accum[3][10], av[3], bp1[0]);
        Word a_h0;
        asm volatile("add.u32 %0, %1, %2;" : "=r"(a_h0) : "r"(cur_a_u), "r"(lo));
        scaled_multiply32<true>(accum[0][11], av[0], bp1[1]); lds128_a<0, 1>(a_h0, av[0]);
        lds128_b<0, 1>(b_h0, bp0);
        scaled_multiply32<true>(accum[1][11], av[1], bp1[1]); lds128_a<1, 1>(a_h0, av[1]);
        scaled_multiply32<true>(accum[2][11], av[2], bp1[1]); lds128_a<2, 1>(a_h0, av[2]);
        scaled_multiply32<true>(accum[3][11], av[3], bp1[1]); lds128_a<3, 1>(a_h0, av[3]);
    } else {
        lds128_b<0, 1>(b_h0, bp0);
        Word a_h0;
        asm volatile("add.u32 %0, %1, %2;" : "=r"(a_h0) : "r"(cur_a_u), "r"(lo));
        scaled_multiply32<true>(accum[0][10], av[0], bp1[0]);
        scaled_multiply32<true>(accum[0][11], av[0], bp1[1]); lds128_a<0, 1>(a_h0, av[0]);
        scaled_multiply32<true>(accum[1][10], av[1], bp1[0]);
        scaled_multiply32<true>(accum[1][11], av[1], bp1[1]); lds128_a<1, 1>(a_h0, av[1]);
        scaled_multiply32<true>(accum[2][10], av[2], bp1[0]);
        scaled_multiply32<true>(accum[2][11], av[2], bp1[1]); lds128_a<2, 1>(a_h0, av[2]);
        scaled_multiply32<true>(accum[3][10], av[3], bp1[0]);
        scaled_multiply32<true>(accum[3][11], av[3], bp1[1]); lds128_a<3, 1>(a_h0, av[3]);
    }

    constexpr int warp_scratch_bytes = (Stages == 2) ? 2048 : 1024;
    const Word wp = ep_pack_wr(r0, scratch_off, warp_scratch_bytes);
    const Word ra = ep_calc_ra(r0, scratch_off, warp_scratch_bytes);
    Word acc0 = 0, acc1 = 0;

    lds_fence_ord<Order>(); lds128_b<1, 1>(b_h0, bp1); qmma_pair<0, Order>(accum, av, bp0);
    if constexpr (Stages == 2) {
        lds_fence_ord<Order>(); lds128_b<2, 1>(b_h0, bp0); pair_fold2k_2c_mem<1, 0>(accum, av, bp1, acc0, acc1, wp, ra);
        lds_fence_ord<Order>(); lds128_b<3, 1>(b_h0, bp1); pair_fold2k_2c_mem<2, 2>(accum, av, bp0, acc0, acc1, wp, ra);
        lds_fence_ord<Order>(); lds128_b<4, 1>(b_h0, bp0); pair_fold2k_2c_mem<3, 4>(accum, av, bp1, acc0, acc1, wp, ra);
        lds_fence_ord<Order>(); lds128_b<5, 1>(b_h0, bp1);
        release_stage_elect(empty_cur);
        pair_fold2k_2c_mem<4, 6>(accum, av, bp0, acc0, acc1, wp, ra);
        pair_fold2k_2c_mem<5, 8>(accum, av, bp1, acc0, acc1, wp, ra);

        ep_sts_lo(accum, 10, wp);
        ep_sts_hi1k(accum, 10, wp);
        __syncwarp();
        ep_lds_fold_2k(acc0, acc1, ra);
        __syncwarp();
        ep_sts_lo(accum, 11, wp);
        ep_sts_hi1k(accum, 11, wp);
        __syncwarp();
        ep_lds_fold_2k(acc0, acc1, ra);
    } else {
        lds_fence_ord<Order>(); lds128_b<2, 1>(b_h0, bp0); pair_fold1k_2c<1, 0>(accum, av, bp1, acc0, acc1, wp, ra);
        lds_fence_ord<Order>(); lds128_b<3, 1>(b_h0, bp1); pair_fold1k_2c<2, 2>(accum, av, bp0, acc0, acc1, wp, ra);
        lds_fence_ord<Order>(); lds128_b<4, 1>(b_h0, bp0); pair_fold1k_2c<3, 4>(accum, av, bp1, acc0, acc1, wp, ra);
        lds_fence_ord<Order>(); lds128_b<5, 1>(b_h0, bp1);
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
    }
    commit_ep_w96<Stages>(acc0, acc1, t_idx, r0, ep_ready, ep_empty);
}

// =========================================================================
// Kernel A (s2-zb-lds128): 2-stage zero-beta 1D TMA + LDS.128 wide-ticket
// =========================================================================
template<int TicketWidth, int Order = 0, bool Ovl = true>
__global__ __launch_bounds__(384, 1) void scan_wide_tickets_s2_zb_lds128(
        const Byte* __restrict__ a_base, const Byte* __restrict__ b_base,
        int m, int n, int k, int fold_cols, int first_tile_row,
        const __grid_constant__ pearl_ticket::Job job, pearl_ticket::Hit* hits,
        pearl_ticket::Count* counts, size_t capacity, int first_tile_col,
        int swizzle, int pref_b, int tma_hint) {
    constexpr int S = 2;
    constexpr int column_groups = 96 / TicketWidth;
    constexpr int ep_words_per_slot = 8 * 4 * column_groups * 16;
    extern __shared__ __align__(1024) Byte ring[];
    __shared__ __align__(8) std::uint64_t ready[S], empty[S], ep_ready[2], ep_empty[2];

    const int tid = threadIdx.x;
    if (tid < S) { initialize_barrier(ready + tid, 1); initialize_barrier(empty + tid, 8); }
    if (tid < 2) { initialize_barrier(ep_ready + tid, 8); initialize_barrier(ep_empty + tid, 1); }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();

    const int gm = m / tile_m;
    const int gn = n / tile_n;
    const int total_tiles = gm * gn;
    const int n_tiles = cta_tile_count(total_tiles, int(blockIdx.x), int(gridDim.x), gm, gn, swizzle);
    const int steps = k / bk;
    const int warp_u = __shfl_sync(0xffffffffu, tid >> 5, 0);

    if ((warp_u >> 2) == 2) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(40) : "memory");
        if (warp_u == 8) {
            if (elect_one_sync()) {
                std::uint64_t pol_a = 0, pol_b = 0;
                if (tma_hint) {
                    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_a));
                    if (tma_hint == 2) {
                        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_b));
                    } else {
                        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_b));
                    }
                }
                const Word dst0 = shared_address(ring);
                const Word dst1 = dst0 + Word(stage_bytes);
                const Word rbar0 = shared_address(ready + 0);
                const Word rbar1 = shared_address(ready + 1);
                const size_t a_tile_bytes = size_t(steps) << 14;
                const size_t b_tile_bytes = size_t(steps) * 12288u;
                int p_phase = 1;
                const int cstride = swizzle_col_stride(swizzle);
#pragma unroll 1
                for (int t = 0; t < n_tiles; ++t) {
                    const int tile_idx = map_tile_idx(t, int(blockIdx.x), int(gridDim.x), gm, gn, swizzle);
                    const int trow = tile_idx % gm;
                    const int tcol = tile_idx / gm;
                    const Byte* a_tile = a_base + size_t(trow) * a_tile_bytes;
                    const Byte* b_tile = b_base + size_t(tcol) * b_tile_bytes;
                    const int pf_act = (trow == 0) ? pref_b : 0;
                    const Byte* b_next = (pf_act && (tcol + cstride < gn)) ? (b_base + size_t(tcol + cstride) * b_tile_bytes) : nullptr;
#pragma unroll 1
                    for (int step = 0; step < steps; step += 2) {
                        wait_barrier(empty + 0, p_phase);
                        tma_issue_slot_1d_pf(a_tile, b_tile, dst0, rbar0, step, steps, pf_act, b_next, tma_hint, pol_a, pol_b);
                        wait_barrier(empty + 1, p_phase);
                        tma_issue_slot_1d_pf(a_tile, b_tile, dst1, rbar1, step + 1, steps, pf_act, b_next, tma_hint, pol_a, pol_b);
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

    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(232) : "memory");
    const Word lane_off = Word((tid & 31) << 4);
    const Word r0 = shared_address(ring);
    const Word r0_a = r0 + Word(((warp_u >> 1) * 64) * bk);
    const Word r0_b = r0 + Word(tile_m * bk + ((warp_u & 1) * 96) * bk);
    int c_phase = 0;

    if constexpr (TicketWidth == 96 && Ovl) {
        if (n_tiles > 0) {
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
            for (int t = 0; t < n_tiles; ++t) {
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
                if (__builtin_expect(t + 1 < n_tiles, 1)) {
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
    } else {
#pragma unroll 1
        for (int t = 0; t < n_tiles; ++t) {
            float accum[4][12][4];
            Word av[4][4], bp0[2][2], bp1[2][2];
            int ph = c_phase;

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
            c_phase = ph ^ 1;

            if constexpr (!Ovl) {
                k64_lds128_half0_and_h1<Order>(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), lane_off);
                release_stage_elect(empty + 1);
                qmma_pair<5, Order>(accum, av, bp1);
                smem_fold2k_to_wg2<TicketWidth, S>(accum, t, ring, ep_ready, ep_empty);
            } else {
                k64_lds128_half0_and_h1<Order>(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), lane_off);
                release_stage_elect(empty + 1);
                qmma_pair<5, Order>(accum, av, bp1);
                shfl_fold_to_wg2<TicketWidth, S>(accum, t, ring, ep_ready, ep_empty);
            }
        }
    }
}

// =========================================================================
// Kernel B (s3-zb-lds128): 3-stage zero-beta 1D TMA + LDS.128 wide-ticket
// =========================================================================
template<int TicketWidth, int Order = 0>
__global__ __launch_bounds__(384, 1) void scan_wide_tickets_s3_zb_lds128(
        const Byte* __restrict__ a_base, const Byte* __restrict__ b_base,
        int m, int n, int k, int fold_cols, int first_tile_row,
        const __grid_constant__ pearl_ticket::Job job, pearl_ticket::Hit* hits,
        pearl_ticket::Count* counts, size_t capacity, int first_tile_col,
        int swizzle, int pref_b, int tma_hint) {
    constexpr int S = 3;
    constexpr int column_groups = 96 / TicketWidth;
    constexpr int ep_words_per_slot = 8 * 4 * column_groups * 16;
    extern __shared__ __align__(1024) Byte ring[];
    __shared__ __align__(8) std::uint64_t ready[S], empty[S], ep_ready[2], ep_empty[2];

    const int tid = threadIdx.x;
    if (tid < S) { initialize_barrier(ready + tid, 1); initialize_barrier(empty + tid, 8); }
    if (tid < 2) { initialize_barrier(ep_ready + tid, 8); initialize_barrier(ep_empty + tid, 1); }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();

    const int gm = m / tile_m;
    const int gn = n / tile_n;
    const int total_tiles = gm * gn;
    const int n_tiles = cta_tile_count(total_tiles, int(blockIdx.x), int(gridDim.x), gm, gn, swizzle);
    const int steps = k / bk;
    const int warp_u = __shfl_sync(0xffffffffu, tid >> 5, 0);

    if ((warp_u >> 2) == 2) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(40) : "memory");
        if (warp_u == 8) {
            if (elect_one_sync()) {
                std::uint64_t pol_a = 0, pol_b = 0;
                if (tma_hint) {
                    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_a));
                    if (tma_hint == 2) {
                        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_b));
                    } else {
                        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_b));
                    }
                }
                const Word dst0 = shared_address(ring);
                const Word dst1 = dst0 + Word(stage_bytes);
                const Word dst2 = dst0 + Word(2 * stage_bytes);
                const Word rbar0 = shared_address(ready + 0);
                const Word rbar1 = shared_address(ready + 1);
                const Word rbar2 = shared_address(ready + 2);
                const size_t a_tile_bytes = size_t(steps) << 14;
                const size_t b_tile_bytes = size_t(steps) * 12288u;
                int p_phase = 1;
                const int cstride = swizzle_col_stride(swizzle);
#pragma unroll 1
                for (int t = 0; t < n_tiles; ++t) {
                    const int tile_idx = map_tile_idx(t, int(blockIdx.x), int(gridDim.x), gm, gn, swizzle);
                    const int trow = tile_idx % gm;
                    const int tcol = tile_idx / gm;
                    const Byte* a_tile = a_base + size_t(trow) * a_tile_bytes;
                    const Byte* b_tile = b_base + size_t(tcol) * b_tile_bytes;
                    const int pf_act = (trow == 0) ? pref_b : 0;
                    const Byte* b_next = (pf_act && (tcol + cstride < gn)) ? (b_base + size_t(tcol + cstride) * b_tile_bytes) : nullptr;
#pragma unroll 1
                    for (int step = 0; step < steps; step += 3) {
                        wait_barrier(empty + 0, p_phase);
                        tma_issue_slot_1d_pf(a_tile, b_tile, dst0, rbar0, step, steps, pf_act, b_next, tma_hint, pol_a, pol_b);
                        wait_barrier(empty + 1, p_phase);
                        tma_issue_slot_1d_pf(a_tile, b_tile, dst1, rbar1, step + 1, steps, pf_act, b_next, tma_hint, pol_a, pol_b);
                        wait_barrier(empty + 2, p_phase);
                        tma_issue_slot_1d_pf(a_tile, b_tile, dst2, rbar2, step + 2, steps, pf_act, b_next, tma_hint, pol_a, pol_b);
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

    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(232) : "memory");
    const Word lane_off = Word((tid & 31) << 4);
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
        c_phase = ph ^ 1;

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
// Kernel C (s2-zb-lds128-2d): 2D TMA SWIZZLE_NONE + L2_128B + LDS.128 (STK=0)
// Same exact frag128 byte layout as 1D TMA, using hardware 2D TMA L2 promotion.
// =========================================================================
__device__ __forceinline__ void tma_issue_slot_2d_f128(
        const CUtensorMap& a_map, const CUtensorMap& b_map, Word dst, Word bar,
        int ay, int by, int steps, int step, int pref_b, int by_next_base) {
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],%1;"
                 :: "r"(bar), "r"(stage_bytes) : "memory");
    // B-first TMA on DRAM-streamed wide_tickets: cold B launches ~20 cyc earlier before L2-hot A!
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3}],[%4];"
                 :: "r"(dst + Word(tile_m * bk)), "l"(&b_map), "r"(0), "r"(by), "r"(bar) : "memory");
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3}],[%4];"
                 :: "r"(dst), "l"(&a_map), "r"(0), "r"(ay), "r"(bar) : "memory");
    if ((pref_b & 1) && step + 6 < steps) {
        asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global [%0,{%1,%2}];"
                     :: "l"(&b_map), "r"(0), "r"(by + 6 * 96) : "memory");
    }
    if ((pref_b & 2) && by_next_base >= 0) {
        asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global [%0,{%1,%2}];"
                     :: "l"(&b_map), "r"(0), "r"(by_next_base + step * 96) : "memory");
    }
}

template<int TicketWidth, int Order = 0, bool Ovl = false>
__global__ __launch_bounds__(384, 1) void scan_wide_tickets_s2_zb_lds128_2d(
        const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
        int m, int n, int k, int fold_cols, int first_tile_row,
        const __grid_constant__ pearl_ticket::Job job, pearl_ticket::Hit* hits,
        pearl_ticket::Count* counts, size_t capacity, int first_tile_col,
        int swizzle, int pref_b) {
    constexpr int S = 2;
    constexpr int column_groups = 96 / TicketWidth;
    constexpr int ep_words_per_slot = 8 * 4 * column_groups * 16;
    extern __shared__ __align__(1024) Byte ring[];
    __shared__ __align__(8) std::uint64_t ready[S], empty[S], ep_ready[2], ep_empty[2];

    const int tid = threadIdx.x;
    if (tid < S) { initialize_barrier(ready + tid, 1); initialize_barrier(empty + tid, 8); }
    if (tid < 2) { initialize_barrier(ep_ready + tid, 8); initialize_barrier(ep_empty + tid, 1); }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();

    const int gm = m / tile_m;
    const int gn = n / tile_n;
    const int total_tiles = gm * gn;
    const int n_tiles = cta_tile_count(total_tiles, int(blockIdx.x), int(gridDim.x), gm, gn, swizzle);
    const int steps = k / bk;
    const int warp_u = __shfl_sync(0xffffffffu, tid >> 5, 0);

    if ((warp_u >> 2) == 2) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(40) : "memory");
        if (warp_u == 8) {
            if (elect_one_sync()) {
                const Word dst0 = shared_address(ring);
                const Word dst1 = dst0 + Word(stage_bytes);
                const Word rbar0 = shared_address(ready + 0);
                const Word rbar1 = shared_address(ready + 1);
                const Word ebar0 = shared_address(empty + 0);
                const Word ebar1 = shared_address(empty + 1);
                int p_phase = 1;
                const int cstride = swizzle_col_stride(swizzle);
#pragma unroll 1
                for (int t = 0; t < n_tiles; ++t) {
                    const int tile_idx = map_tile_idx(t, int(blockIdx.x), int(gridDim.x), gm, gn, swizzle);
                    const int trow = tile_idx % gm;
                    const int tcol = tile_idx / gm;
                    int ay = trow * steps * 128;
                    int by = tcol * steps * 96;
                    const int pf_act = (trow == 0) ? pref_b : 0;
                    const int by_next = (pf_act && (tcol + cstride < gn)) ? ((tcol + cstride) * steps * 96) : -1;
#pragma unroll 1
                    for (int step = 0; step < steps; step += 2) {
                        wait_barrier_addr(ebar0, p_phase);
                        tma_issue_slot_2d_f128(a_map, b_map, dst0, rbar0, ay, by, steps, step, pf_act, by_next);
                        wait_barrier_addr(ebar1, p_phase);
                        tma_issue_slot_2d_f128(a_map, b_map, dst1, rbar1, ay + 128, by + 96, steps, step + 1, pf_act, by_next);
                        p_phase ^= 1;
                        ay += 256;
                        by += 192;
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

    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(232) : "memory");
    const Word lane_off = Word((tid & 31) << 4);
    const Word r0 = shared_address(ring);
    const Word r0_a = r0 + Word(((warp_u >> 1) * 64) * bk);
    const Word r0_b = r0 + Word(tile_m * bk + ((warp_u & 1) * 96) * bk);
    const int ph_flip = __shfl_sync(0xffffffffu, (k / 128) & 1, 0);

    if constexpr (TicketWidth == 96 && Ovl) {
        if (n_tiles > 0) {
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
            for (int t = 0; t < n_tiles; ++t) {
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
                if (__builtin_expect(t + 1 < n_tiles, 1)) {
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
    } else {
#pragma unroll 1
        for (int t = 0; t < n_tiles; ++t) {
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

            if constexpr (!Ovl) {
                k64_lds128_half0_and_h1<Order>(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), lane_off);
                release_stage_elect(empty + 1);
                qmma_pair<5, Order>(accum, av, bp1);
                smem_fold2k_to_wg2<TicketWidth, S>(accum, t, ring, ep_ready, ep_empty);
            } else {
                k64_lds128_half0_and_h1<Order>(accum, av, bp0, bp1, r0_a + Word(stage_bytes), r0_b + Word(stage_bytes), lane_off);
                release_stage_elect(empty + 1);
                qmma_pair<5, Order>(accum, av, bp1);
                shfl_fold_to_wg2<TicketWidth, S>(accum, t, ring, ep_ready, ep_empty);
            }
        }
    }
}
