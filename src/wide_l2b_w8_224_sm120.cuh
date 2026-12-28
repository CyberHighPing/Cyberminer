#pragma once

// v0.9.9 8-Warp 256x224 (REG:255, 16x112 legal Pearl V4 tickets) L2-resident-B SM120a engine.
// 3-stage zero-contention micro-pipeline per strip (same CUDA stream, zero sync_buf spin-polling):
//   1. prep_a_strip_w8_lds128 : 288-warp (36 SM x 8 warp) L2::evict_last frag128 A-strip producer (0 spills).
//   2. scan_wide_l2b_w8_224   : Pure 256-thread (8-warp, no setmaxnreg) quad-locked PTX GEMM + 16x112 fold
//                               (0 acc spills, 69-70% Rb.reuse, zero-ping-pong S=3 TmaSt=(CurSt+2)%3).
//   3. hash_16x112_strip      : 1-thread-per-ticket R6 early-exit BLAKE3 over L2-hot 0.56-1.1 MiB fold buffer.

using w8_u32 = std::uint32_t;
using w8_u64 = std::uint64_t;
using w8_u8  = std::uint8_t;

__device__ __forceinline__ w8_u32 w8_sh_addr(const void* p) {
    return static_cast<w8_u32>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ w8_u32 w8_sh_addr_u(const void* p) {
    return __shfl_sync(0xffffffffu, w8_sh_addr(p), 0);
}
__device__ __forceinline__ void w8_init_bar(w8_u64* p, int cnt) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" :: "r"(w8_sh_addr(p)), "r"(cnt) : "memory");
}
__device__ __forceinline__ void w8_wait_bar(w8_u32 addr, int ph) {
    w8_u32 done;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p,[%1],%2,0x989680; selp.u32 %0,1,0,p; }"
                     : "=r"(done) : "r"(addr), "r"(ph) : "memory");
    } while (!done);
}
__device__ __forceinline__ void w8_arrive_elect(w8_u32 addr) {
    asm volatile("{ .reg .pred p; elect.sync _|p, 0xffffffff; @p mbarrier.arrive.release.cta.shared::cta.b64 _, [%0]; }"
                 :: "r"(addr) : "memory");
}
__device__ __forceinline__ bool w8_elect_one() {
    w8_u32 p;
    asm volatile("{ .reg .pred p; elect.sync _|p, 0xffffffff; selp.u32 %0,1,0,p; }" : "=r"(p));
    return p != 0;
}
__device__ __forceinline__ void w8_tma_1d(const w8_u8* a_ptr, const w8_u8* b_ptr, w8_u32 dst, w8_u32 bar) {
    constexpr w8_u32 A_BYTES = 256u * 64u;
    constexpr w8_u32 B_BYTES = 224u * 64u;
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],%1;"
                 :: "r"(bar), "r"(A_BYTES + B_BYTES) : "memory");
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"
                 :: "r"(dst + A_BYTES), "l"(b_ptr), "r"(B_BYTES), "r"(bar) : "memory");
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"
                 :: "r"(dst), "l"(a_ptr), "r"(A_BYTES), "r"(bar) : "memory");
}
template<int Off>
__device__ __forceinline__ void w8_lds128(w8_u32 addr, w8_u32& r0, w8_u32& r1, w8_u32& r2, w8_u32& r3) {
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+%5];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr), "n"(Off) : "memory");
}

template<int Col, int OffB, bool ZeroBeta>
__device__ __forceinline__ void w8_pair_blockA(
        float (&acc)[4][14][4], const w8_u32 (&av)[4][4],
        const w8_u32 (&b_col)[2], w8_u32 (&bp_nxt)[2][2], w8_u32& b_ptr, w8_u32 sfa) {
    constexpr w8_u32 sfb = 0u;
    constexpr std::uint16_t sel = 0;
    if constexpr (ZeroBeta) {
        const float zf = 0.0f;
        asm volatile(
            "ld.shared.v4.u32 {%16,%17,%18,%19}, [%20+%42];\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3},{%21,%22,%23,%24},{%37,%38},{%43,%43,%43,%43},{%39},{%41,%41},{%40},{%41,%41};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%4,%5,%6,%7},{%25,%26,%27,%28},{%37,%38},{%43,%43,%43,%43},{%39},{%41,%41},{%40},{%41,%41};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%8,%9,%10,%11},{%29,%30,%31,%32},{%37,%38},{%43,%43,%43,%43},{%39},{%41,%41},{%40},{%41,%41};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%12,%13,%14,%15},{%33,%34,%35,%36},{%37,%38},{%43,%43,%43,%43},{%39},{%41,%41},{%40},{%41,%41};"
            : "=&f"(acc[0][Col][0]), "=&f"(acc[0][Col][1]), "=&f"(acc[0][Col][2]), "=&f"(acc[0][Col][3]),
              "=&f"(acc[1][Col][0]), "=&f"(acc[1][Col][1]), "=&f"(acc[1][Col][2]), "=&f"(acc[1][Col][3]),
              "=&f"(acc[2][Col][0]), "=&f"(acc[2][Col][1]), "=&f"(acc[2][Col][2]), "=&f"(acc[2][Col][3]),
              "=&f"(acc[3][Col][0]), "=&f"(acc[3][Col][1]), "=&f"(acc[3][Col][2]), "=&f"(acc[3][Col][3]),
              "=&r"(bp_nxt[0][0]), "=&r"(bp_nxt[0][1]), "=&r"(bp_nxt[1][0]), "=&r"(bp_nxt[1][1]),
              "+r"(b_ptr)
            : "r"(av[0][0]), "r"(av[0][1]), "r"(av[0][2]), "r"(av[0][3]),
              "r"(av[1][0]), "r"(av[1][1]), "r"(av[1][2]), "r"(av[1][3]),
              "r"(av[2][0]), "r"(av[2][1]), "r"(av[2][2]), "r"(av[2][3]),
              "r"(av[3][0]), "r"(av[3][1]), "r"(av[3][2]), "r"(av[3][3]),
              "r"(b_col[0]), "r"(b_col[1]),
              "r"(sfa), "r"(sfb), "h"(sel), "n"(OffB), "f"(zf)
            : "memory");
    } else {
        asm volatile(
            "ld.shared.v4.u32 {%16,%17,%18,%19}, [%20+%42];\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3},{%21,%22,%23,%24},{%37,%38},{%0,%1,%2,%3},{%39},{%41,%41},{%40},{%41,%41};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%4,%5,%6,%7},{%25,%26,%27,%28},{%37,%38},{%4,%5,%6,%7},{%39},{%41,%41},{%40},{%41,%41};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%8,%9,%10,%11},{%29,%30,%31,%32},{%37,%38},{%8,%9,%10,%11},{%39},{%41,%41},{%40},{%41,%41};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%12,%13,%14,%15},{%33,%34,%35,%36},{%37,%38},{%12,%13,%14,%15},{%39},{%41,%41},{%40},{%41,%41};"
            : "+f"(acc[0][Col][0]), "+f"(acc[0][Col][1]), "+f"(acc[0][Col][2]), "+f"(acc[0][Col][3]),
              "+f"(acc[1][Col][0]), "+f"(acc[1][Col][1]), "+f"(acc[1][Col][2]), "+f"(acc[1][Col][3]),
              "+f"(acc[2][Col][0]), "+f"(acc[2][Col][1]), "+f"(acc[2][Col][2]), "+f"(acc[2][Col][3]),
              "+f"(acc[3][Col][0]), "+f"(acc[3][Col][1]), "+f"(acc[3][Col][2]), "+f"(acc[3][Col][3]),
              "=&r"(bp_nxt[0][0]), "=&r"(bp_nxt[0][1]), "=&r"(bp_nxt[1][0]), "=&r"(bp_nxt[1][1]),
              "+r"(b_ptr)
            : "r"(av[0][0]), "r"(av[0][1]), "r"(av[0][2]), "r"(av[0][3]),
              "r"(av[1][0]), "r"(av[1][1]), "r"(av[1][2]), "r"(av[1][3]),
              "r"(av[2][0]), "r"(av[2][1]), "r"(av[2][2]), "r"(av[2][3]),
              "r"(av[3][0]), "r"(av[3][1]), "r"(av[3][2]), "r"(av[3][3]),
              "r"(b_col[0]), "r"(b_col[1]),
              "r"(sfa), "r"(sfb), "h"(sel), "n"(OffB)
            : "memory");
    }
}

template<int Col, bool ZeroBeta>
__device__ __forceinline__ void w8_pair_col_only(
        float (&acc)[4][14][4], const w8_u32 (&av)[4][4],
        const w8_u32 (&b_col)[2], w8_u32& ptr, w8_u32 sfa) {
    constexpr w8_u32 sfb = 0u;
    constexpr std::uint16_t sel = 0;
    if constexpr (ZeroBeta) {
        const float zf = 0.0f;
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%12,%13,%14,%15},{%29,%30,%31,%32},{%33,%34},{%38,%38,%38,%38},{%35},{%37,%37},{%36},{%37,%37};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%8,%9,%10,%11},{%25,%26,%27,%28},{%33,%34},{%38,%38,%38,%38},{%35},{%37,%37},{%36},{%37,%37};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%4,%5,%6,%7},{%21,%22,%23,%24},{%33,%34},{%38,%38,%38,%38},{%35},{%37,%37},{%36},{%37,%37};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3},{%17,%18,%19,%20},{%33,%34},{%38,%38,%38,%38},{%35},{%37,%37},{%36},{%37,%37};"
            : "=&f"(acc[0][Col][0]), "=&f"(acc[0][Col][1]), "=&f"(acc[0][Col][2]), "=&f"(acc[0][Col][3]),
              "=&f"(acc[1][Col][0]), "=&f"(acc[1][Col][1]), "=&f"(acc[1][Col][2]), "=&f"(acc[1][Col][3]),
              "=&f"(acc[2][Col][0]), "=&f"(acc[2][Col][1]), "=&f"(acc[2][Col][2]), "=&f"(acc[2][Col][3]),
              "=&f"(acc[3][Col][0]), "=&f"(acc[3][Col][1]), "=&f"(acc[3][Col][2]), "=&f"(acc[3][Col][3]),
              "+r"(ptr)
            : "r"(av[0][0]), "r"(av[0][1]), "r"(av[0][2]), "r"(av[0][3]),
              "r"(av[1][0]), "r"(av[1][1]), "r"(av[1][2]), "r"(av[1][3]),
              "r"(av[2][0]), "r"(av[2][1]), "r"(av[2][2]), "r"(av[2][3]),
              "r"(av[3][0]), "r"(av[3][1]), "r"(av[3][2]), "r"(av[3][3]),
              "r"(b_col[0]), "r"(b_col[1]),
              "r"(sfa), "r"(sfb), "h"(sel), "f"(zf)
            : "memory");
    } else {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%12,%13,%14,%15},{%29,%30,%31,%32},{%33,%34},{%12,%13,%14,%15},{%35},{%37,%37},{%36},{%37,%37};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%8,%9,%10,%11},{%25,%26,%27,%28},{%33,%34},{%8,%9,%10,%11},{%35},{%37,%37},{%36},{%37,%37};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%4,%5,%6,%7},{%21,%22,%23,%24},{%33,%34},{%4,%5,%6,%7},{%35},{%37,%37},{%36},{%37,%37};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3},{%17,%18,%19,%20},{%33,%34},{%0,%1,%2,%3},{%35},{%37,%37},{%36},{%37,%37};"
            : "+f"(acc[0][Col][0]), "+f"(acc[0][Col][1]), "+f"(acc[0][Col][2]), "+f"(acc[0][Col][3]),
              "+f"(acc[1][Col][0]), "+f"(acc[1][Col][1]), "+f"(acc[1][Col][2]), "+f"(acc[1][Col][3]),
              "+f"(acc[2][Col][0]), "+f"(acc[2][Col][1]), "+f"(acc[2][Col][2]), "+f"(acc[2][Col][3]),
              "+f"(acc[3][Col][0]), "+f"(acc[3][Col][1]), "+f"(acc[3][Col][2]), "+f"(acc[3][Col][3]),
              "+r"(ptr)
            : "r"(av[0][0]), "r"(av[0][1]), "r"(av[0][2]), "r"(av[0][3]),
              "r"(av[1][0]), "r"(av[1][1]), "r"(av[1][2]), "r"(av[1][3]),
              "r"(av[2][0]), "r"(av[2][1]), "r"(av[2][2]), "r"(av[2][3]),
              "r"(av[3][0]), "r"(av[3][1]), "r"(av[3][2]), "r"(av[3][3]),
              "r"(b_col[0]), "r"(b_col[1]),
              "r"(sfa), "r"(sfb), "h"(sel)
            : "memory");
    }
}

template<int Col, int OffA0, bool ZeroBeta>
__device__ __forceinline__ void w8_pair_reload_av(
        float (&acc)[4][14][4], w8_u32 (&av)[4][4],
        const w8_u32 (&b_col)[2], w8_u32& a_ptr, w8_u32 sfa) {
    constexpr w8_u32 sfb = 0u;
    constexpr std::uint16_t sel = 0;
    if constexpr (ZeroBeta) {
        const float zf = 0.0f;
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3},{%16,%17,%18,%19},{%33,%34},{%42,%42,%42,%42},{%35},{%37,%37},{%36},{%37,%37};\n\t"
            "ld.shared.v4.u32 {%16,%17,%18,%19}, [%32+%38];\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%4,%5,%6,%7},{%20,%21,%22,%23},{%33,%34},{%42,%42,%42,%42},{%35},{%37,%37},{%36},{%37,%37};\n\t"
            "ld.shared.v4.u32 {%20,%21,%22,%23}, [%32+%39];\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%8,%9,%10,%11},{%24,%25,%26,%27},{%33,%34},{%42,%42,%42,%42},{%35},{%37,%37},{%36},{%37,%37};\n\t"
            "ld.shared.v4.u32 {%24,%25,%26,%27}, [%32+%40];\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%12,%13,%14,%15},{%28,%29,%30,%31},{%33,%34},{%42,%42,%42,%42},{%35},{%37,%37},{%36},{%37,%37};\n\t"
            "ld.shared.v4.u32 {%28,%29,%30,%31}, [%32+%41];"
            : "=&f"(acc[0][Col][0]), "=&f"(acc[0][Col][1]), "=&f"(acc[0][Col][2]), "=&f"(acc[0][Col][3]),
              "=&f"(acc[1][Col][0]), "=&f"(acc[1][Col][1]), "=&f"(acc[1][Col][2]), "=&f"(acc[1][Col][3]),
              "=&f"(acc[2][Col][0]), "=&f"(acc[2][Col][1]), "=&f"(acc[2][Col][2]), "=&f"(acc[2][Col][3]),
              "=&f"(acc[3][Col][0]), "=&f"(acc[3][Col][1]), "=&f"(acc[3][Col][2]), "=&f"(acc[3][Col][3]),
              "+r"(av[0][0]), "+r"(av[0][1]), "+r"(av[0][2]), "+r"(av[0][3]),
              "+r"(av[1][0]), "+r"(av[1][1]), "+r"(av[1][2]), "+r"(av[1][3]),
              "+r"(av[2][0]), "+r"(av[2][1]), "+r"(av[2][2]), "+r"(av[2][3]),
              "+r"(av[3][0]), "+r"(av[3][1]), "+r"(av[3][2]), "+r"(av[3][3]),
              "+r"(a_ptr)
            : "r"(b_col[0]), "r"(b_col[1]),
              "r"(sfa), "r"(sfb), "h"(sel),
              "n"(OffA0), "n"(OffA0 + 1024), "n"(OffA0 + 2048), "n"(OffA0 + 3072), "f"(zf)
            : "memory");
    } else {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3},{%16,%17,%18,%19},{%33,%34},{%0,%1,%2,%3},{%35},{%37,%37},{%36},{%37,%37};\n\t"
            "ld.shared.v4.u32 {%16,%17,%18,%19}, [%32+%38];\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%4,%5,%6,%7},{%20,%21,%22,%23},{%33,%34},{%4,%5,%6,%7},{%35},{%37,%37},{%36},{%37,%37};\n\t"
            "ld.shared.v4.u32 {%20,%21,%22,%23}, [%32+%39];\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%8,%9,%10,%11},{%24,%25,%26,%27},{%33,%34},{%8,%9,%10,%11},{%35},{%37,%37},{%36},{%37,%37};\n\t"
            "ld.shared.v4.u32 {%24,%25,%26,%27}, [%32+%40];\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%12,%13,%14,%15},{%28,%29,%30,%31},{%33,%34},{%12,%13,%14,%15},{%35},{%37,%37},{%36},{%37,%37};\n\t"
            "ld.shared.v4.u32 {%28,%29,%30,%31}, [%32+%41];"
            : "+f"(acc[0][Col][0]), "+f"(acc[0][Col][1]), "+f"(acc[0][Col][2]), "+f"(acc[0][Col][3]),
              "+f"(acc[1][Col][0]), "+f"(acc[1][Col][1]), "+f"(acc[1][Col][2]), "+f"(acc[1][Col][3]),
              "+f"(acc[2][Col][0]), "+f"(acc[2][Col][1]), "+f"(acc[2][Col][2]), "+f"(acc[2][Col][3]),
              "+f"(acc[3][Col][0]), "+f"(acc[3][Col][1]), "+f"(acc[3][Col][2]), "+f"(acc[3][Col][3]),
              "+r"(av[0][0]), "+r"(av[0][1]), "+r"(av[0][2]), "+r"(av[0][3]),
              "+r"(av[1][0]), "+r"(av[1][1]), "+r"(av[1][2]), "+r"(av[1][3]),
              "+r"(av[2][0]), "+r"(av[2][1]), "+r"(av[2][2]), "+r"(av[2][3]),
              "+r"(av[3][0]), "+r"(av[3][1]), "+r"(av[3][2]), "+r"(av[3][3]),
              "+r"(a_ptr)
            : "r"(b_col[0]), "r"(b_col[1]),
              "r"(sfa), "r"(sfb), "h"(sel),
              "n"(OffA0), "n"(OffA0 + 1024), "n"(OffA0 + 2048), "n"(OffA0 + 3072)
            : "memory");
    }
}

template<int S, bool ZeroBeta, int CurSt, int NxtSt, bool DoTma, bool DoReload, int TmaSt = CurSt>
__device__ __forceinline__ void w8_step_k64_224(
        float (&acc)[4][14][4], w8_u32 (&av)[4][4], w8_u32 (&bp0)[2][2], w8_u32 (&bp1)[2][2],
        w8_u32 r0_a_u, w8_u32 r0_b_u, w8_u32 lane_off, w8_u32 sfa,
        const w8_u32* s_bar,
        int tma_ph, int nxt_ph, int warp_u,
        const w8_u8* const* s_tma_a, const w8_u8* const* s_tma_b, int tma_slot, int tma_step) {
    constexpr w8_u32 A_BYTES = 256u * 64u;
    constexpr w8_u32 B_BYTES = 224u * 64u;
    constexpr w8_u32 STAGE = A_BYTES + B_BYTES;

    w8_u32 ptr = (r0_b_u + w8_u32(CurSt) * STAGE) + lane_off;
    w8_pair_blockA<0,  1024, ZeroBeta>(acc, av, bp0[0], bp1, ptr, sfa); w8_pair_col_only<1,  ZeroBeta>(acc, av, bp0[1], ptr, sfa);
    w8_pair_blockA<2,  2048, ZeroBeta>(acc, av, bp1[0], bp0, ptr, sfa); w8_pair_col_only<3,  ZeroBeta>(acc, av, bp1[1], ptr, sfa);
    w8_pair_blockA<4,  3072, ZeroBeta>(acc, av, bp0[0], bp1, ptr, sfa); w8_pair_col_only<5,  ZeroBeta>(acc, av, bp0[1], ptr, sfa);
    w8_pair_blockA<6,  4096, ZeroBeta>(acc, av, bp1[0], bp0, ptr, sfa); w8_pair_col_only<7,  ZeroBeta>(acc, av, bp1[1], ptr, sfa);
    w8_pair_blockA<8,  5120, ZeroBeta>(acc, av, bp0[0], bp1, ptr, sfa); w8_pair_col_only<9,  ZeroBeta>(acc, av, bp0[1], ptr, sfa);
    w8_pair_blockA<10, 6144, ZeroBeta>(acc, av, bp1[0], bp0, ptr, sfa); w8_pair_col_only<11, ZeroBeta>(acc, av, bp1[1], ptr, sfa);
    w8_pair_blockA<12, 512,  ZeroBeta>(acc, av, bp0[0], bp1, ptr, sfa);
    ptr = (r0_a_u + w8_u32(CurSt) * STAGE) + lane_off;
    w8_pair_reload_av<13, 512, ZeroBeta>(acc, av, bp0[1], ptr, sfa);

    ptr = (r0_b_u + w8_u32(CurSt) * STAGE) + lane_off;
    w8_pair_blockA<0,  1536, false>(acc, av, bp1[0], bp0, ptr, sfa); w8_pair_col_only<1,  false>(acc, av, bp1[1], ptr, sfa);
    w8_pair_blockA<2,  2560, false>(acc, av, bp0[0], bp1, ptr, sfa); w8_pair_col_only<3,  false>(acc, av, bp0[1], ptr, sfa);
    w8_pair_blockA<4,  3584, false>(acc, av, bp1[0], bp0, ptr, sfa); w8_pair_col_only<5,  false>(acc, av, bp1[1], ptr, sfa);
    w8_pair_blockA<6,  4608, false>(acc, av, bp0[0], bp1, ptr, sfa); w8_pair_col_only<7,  false>(acc, av, bp0[1], ptr, sfa);
    w8_pair_blockA<8,  5632, false>(acc, av, bp1[0], bp0, ptr, sfa); w8_pair_col_only<9,  false>(acc, av, bp1[1], ptr, sfa);
    w8_pair_blockA<10, 6656, false>(acc, av, bp0[0], bp1, ptr, sfa); w8_pair_col_only<11, false>(acc, av, bp0[1], ptr, sfa);

    w8_pair_col_only<12, false>(acc, av, bp1[0], ptr, sfa);
    if constexpr (DoTma || DoReload) {
        w8_arrive_elect(s_bar[S + CurSt]);
    }
    if constexpr (DoTma) {
        if (warp_u == CurSt && w8_elect_one()) {
            w8_wait_bar(s_bar[S + TmaSt], tma_ph);
            const w8_u8* ap = s_tma_a[tma_slot] + size_t(tma_step) * A_BYTES;
            const w8_u8* bp = s_tma_b[tma_slot] + size_t(tma_step) * B_BYTES;
            w8_tma_1d(ap, bp, s_bar[2 * S + TmaSt], s_bar[TmaSt]);
        }
    }
    if constexpr (DoReload) {
        w8_wait_bar(s_bar[NxtSt], nxt_ph);
        ptr = (r0_b_u + w8_u32(NxtSt) * STAGE) + lane_off;
        w8_lds128<0>(ptr, bp0[0][0], bp0[0][1], bp0[1][0], bp0[1][1]);
        ptr = (r0_a_u + w8_u32(NxtSt) * STAGE) + lane_off;
        w8_pair_reload_av<13, 0, false>(acc, av, bp1[1], ptr, sfa);
    } else {
        w8_pair_col_only<13, false>(acc, av, bp1[1], ptr, sfa);
    }
}

// Stage 1: 4-CTA/SM (1152-warp, 100% occupancy) rg-outer L2::evict_last frag128 A-strip producer (0 spills).
template<bool CachedEa, bool UsePdl = false>
__global__ __launch_bounds__(256, 4) void prep_a_strip_w8_lds128(
        const __grid_constant__ L2bArgs la, int s, int k) {
    const int cta = int(blockIdx.x);
    const int grid = int(gridDim.x);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q = lane & 3;

    std::uint64_t pol_last;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_last));

    const int num_warps = grid * 8;
    const int total_rg = la.gm_step * 16;
    const int n_cb = k >> 6;
    const int wid = cta * 8 + warp;
    const int total_cb = total_rg * n_cb;
    const int w_beg = (wid * total_cb) / num_warps;
    const int w_end = ((wid + 1) * total_cb) / num_warps;

    const Word swar_thr_lo = Word(la.r_uni.threshold) * 0x00000101u;
    const Word swar_thr_hi = Word(la.r_uni.threshold) * 0x01010000u;
    const Word swar_rep4 = (Word(la.r_uni.strip) | 1u) * 0x01010101u;

    if constexpr (UsePdl) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        if (s > 0) {
            asm volatile("griddepcontrol.wait;" ::: "memory");
        }
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
    }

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
            const int trow_ring = rg >> 4;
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
}

// Inline 256x224 tile-mapping helper (packed int2: x=trow, y=tcol; no L2bArgs struct needed in GEMM!).
__device__ __forceinline__ void w8_map_tile(
        int u, int cta, int grid, int gm_step, int gn, int tiles_per_sm, int swz_packed, int& trow, int& tcol) {
    const int swz = swz_packed & 15;
    const int flip = (swz_packed >> 4) & 1;
    const int u_eff = (swz >= 1 && flip) ? (tiles_per_sm - 1 - u) : u;
    if (swz == 3 && grid == 36 && (gm_step % 4) == 0 && (gn % 9) == 0) {
        const int n_cblk = gn / 9; const int rg = u_eff / n_cblk;
        trow = rg * 4 + (cta & 3); tcol = (u_eff - rg * n_cblk) * 9 + (cta >> 2); return;
    }
    if (swz == 4 && grid == 36 && (gm_step % 3) == 0 && (gn % 12) == 0) {
        const int c_loc = cta / 3; const int n_cblk = gn / 12; const int rg = u_eff / n_cblk;
        trow = rg * 3 + (cta - c_loc * 3); tcol = (u_eff - rg * n_cblk) * 12 + c_loc; return;
    }
    if (swz == 2 && grid == 36 && (gm_step % 2) == 0 && (gn % 18) == 0) {
        const int n_cblk = gn / 18; const int rg = u_eff / n_cblk;
        trow = rg * 2 + (cta & 1); tcol = (u_eff - rg * n_cblk) * 18 + (cta >> 1); return;
    }
    const int lid = u_eff * grid + cta; trow = lid / gn; tcol = lid - trow * gn;
}

// 2-stage 4x4 butterfly transpose across lane sub-group t4=0..3 (4 SHFLs, zero dynamic indexing).
__device__ __forceinline__ void w8_transpose4(Word& x0, Word& x1, Word& x2, Word& x3, bool odd, bool hi2) {
    const Word t0 = __shfl_xor_sync(0xffffffffu, odd ? x0 : x1, 1);
    const Word t2 = __shfl_xor_sync(0xffffffffu, odd ? x2 : x3, 1);
    const Word b0 = odd ? t0 : x0;
    const Word b1 = odd ? x1 : t0;
    const Word b2 = odd ? t2 : x2;
    const Word b3 = odd ? x3 : t2;
    const Word u0 = __shfl_xor_sync(0xffffffffu, hi2 ? b0 : b2, 2);
    const Word u1 = __shfl_xor_sync(0xffffffffu, hi2 ? b1 : b3, 2);
    x0 = hi2 ? u0 : b0;
    x1 = hi2 ? u1 : b1;
    x2 = hi2 ? b2 : u0;
    x3 = hi2 ? b3 : u1;
}

// 4x4 lane-transposed 16x112 canonical fold -> writes directly into fold_out (L2-hot strip buffer).
// All 32 lanes compute distinct tickets (t4=0..3 owns r=0..3): 4x fewer SHFLs, 4x fewer fold_steps, 8-way SHFL ILP!
// Reads %tid.x via volatile asm and tile base from __shared__ so ptxas LICM cannot hoist epilogue regs into GEMM.
__device__ __forceinline__ void w8_fold_16x112_to_global(
        const float (&acc)[4][14][4], Word* const* s_fold_base, const size_t* s_fold_stride) {
    int ep_tid;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tid) :: "memory");
    const int ep_warp = ep_tid >> 5;
    const int ep_lane = ep_tid & 31;
    const int grp = ep_lane >> 2;
    const int t4  = ep_lane & 3;
    const bool odd = (t4 & 1) != 0;
    const bool hi2 = (t4 & 2) != 0;
    Word fl = 0u, fh = 0u;
#pragma unroll
    for (int c = 0; c < 14; ++c) {
        Word p00 = __float_as_uint(acc[0][c][0]), p01 = __float_as_uint(acc[1][c][0]);
        Word p02 = __float_as_uint(acc[2][c][0]), p03 = __float_as_uint(acc[3][c][0]);
        Word p10 = __float_as_uint(acc[0][c][1]), p11 = __float_as_uint(acc[1][c][1]);
        Word p12 = __float_as_uint(acc[2][c][1]), p13 = __float_as_uint(acc[3][c][1]);
        w8_transpose4(p00, p01, p02, p03, odd, hi2);
        w8_transpose4(p10, p11, p12, p13, odd, hi2);
        fl = fp8_sm120::fold_step(fp8_sm120::fold_step(fl, p00), p10);
        fl = fp8_sm120::fold_step(fp8_sm120::fold_step(fl, p01), p11);
        Word p20 = __float_as_uint(acc[0][c][2]), p21 = __float_as_uint(acc[1][c][2]);
        Word p22 = __float_as_uint(acc[2][c][2]), p23 = __float_as_uint(acc[3][c][2]);
        Word p30 = __float_as_uint(acc[0][c][3]), p31 = __float_as_uint(acc[1][c][3]);
        Word p32 = __float_as_uint(acc[2][c][3]), p33 = __float_as_uint(acc[3][c][3]);
        w8_transpose4(p20, p21, p22, p23, odd, hi2);
        w8_transpose4(p30, p31, p32, p33, odd, hi2);
        fl = fp8_sm120::fold_step(fp8_sm120::fold_step(fl, p02), p12);
        fh = fp8_sm120::fold_step(fp8_sm120::fold_step(fh, p20), p30);
        fl = fp8_sm120::fold_step(fp8_sm120::fold_step(fl, p03), p13);
        fh = fp8_sm120::fold_step(fp8_sm120::fold_step(fh, p21), p31);
        fh = fp8_sm120::fold_step(fp8_sm120::fold_step(fh, p22), p32);
        fh = fp8_sm120::fold_step(fp8_sm120::fold_step(fh, p23), p33);
    }
    const size_t row_stride = *s_fold_stride;
    Word* dst = s_fold_base[0] + size_t((ep_warp >> 1) * 4 + t4) * row_stride + size_t((ep_warp & 1) * 16);
    asm volatile("st.global.wb.u32 [%0], %1;" :: "l"(dst + grp), "r"(fl) : "memory");
    asm volatile("st.global.wb.u32 [%0], %1;" :: "l"(dst + grp + 8), "r"(fh) : "memory");
}

// Stage 2: Pure 256-thread (8-warp, REG:255) 256x224 GEMM + 16x112 canonical fold.
// Precomputed s_tma[32]/s_fold_base[32] eliminates ALL __syncthreads() and w8_map_tile inside the tile loop!
template<int S, int KSteps, bool UsePdl = false>
__global__ __launch_bounds__(256, 1) void scan_wide_l2b_w8_224(
        const Byte* __restrict__ a_strip,
        const Byte* __restrict__ b_panel,
        Word* __restrict__ fold_out,
        int n_tiles, int gm_step, int gn, int swz_packed) {
    static_assert(S == 2 || S == 3);
    static_assert(KSteps % S == 0 && KSteps >= 2 * S);
    constexpr w8_u32 A_BYTES = 256u * 64u;
    constexpr w8_u32 B_BYTES = 224u * 64u;
    constexpr w8_u32 STAGE = A_BYTES + B_BYTES;
    constexpr size_t A_TILE_BYTES = size_t(KSteps) * A_BYTES;
    constexpr size_t B_TILE_BYTES = size_t(KSteps) * B_BYTES;

    extern __shared__ __align__(1024) Byte ring[];
    __shared__ __align__(8) w8_u64 ready[S], empty[S];
    __shared__ w8_u32 s_bar[3 * S];
    __shared__ const w8_u8* s_tma_a[32];
    __shared__ const w8_u8* s_tma_b[32];
    __shared__ Word* s_fold_base[32];
    __shared__ size_t s_fold_stride;

    const int tid = threadIdx.x;
    if (tid < S) {
        w8_init_bar(ready + tid, 1);
        w8_init_bar(empty + tid, 8);
        s_bar[tid]         = w8_sh_addr(ready + tid);
        s_bar[S + tid]     = w8_sh_addr(empty + tid);
        s_bar[2 * S + tid] = w8_sh_addr(ring) + w8_u32(tid) * STAGE;
    }
    if (tid < n_tiles && tid < 32) {
        const size_t row_stride = size_t(gn) * 32u;
        if (tid == 0) s_fold_stride = row_stride;
        int tr = 0, tc = 0;
        w8_map_tile(tid, int(blockIdx.x), int(gridDim.x), gm_step, gn, n_tiles, swz_packed, tr, tc);
        s_fold_base[tid] = fold_out + size_t(tr * 16) * row_stride + size_t(tc * 32);
        s_tma_a[tid]     = a_strip + size_t(tr) * A_TILE_BYTES;
        s_tma_b[tid]     = b_panel + size_t(tc) * B_TILE_BYTES;
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();

    const int warp_u    = __shfl_sync(0xffffffffu, tid >> 5, 0);
    const int n_tiles_u = __shfl_sync(0xffffffffu, n_tiles, 0);
    if (n_tiles_u <= 0) return;
    const w8_u32 lane_off = w8_u32((tid & 31) << 4);
    const w8_u32 r0       = w8_sh_addr_u(ring);
    const w8_u32 r0_a_u   = r0 + w8_u32((warp_u >> 1) * 64 * 64);
    const w8_u32 r0_b_u   = r0 + A_BYTES + w8_u32((warp_u & 1) * 112 * 64);

    if constexpr (UsePdl) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    }

    if (warp_u == 0 && w8_elect_one()) {
        const w8_u8* ap = s_tma_a[0];
        const w8_u8* bp = s_tma_b[0];
#pragma unroll
        for (int q = 0; q < S; ++q) {
            w8_tma_1d(ap + size_t(q) * A_BYTES, bp + size_t(q) * B_BYTES, s_bar[2 * S + q], s_bar[q]);
        }
    }

    float acc[4][14][4];
    w8_u32 av[4][4], bp0[2][2], bp1[2][2];
    const w8_u32 sfa = 0xfeu;

    w8_wait_bar(s_bar[0], 0);
    {
        w8_u32 ptr = r0_a_u + lane_off;
        w8_lds128<0>(ptr,    av[0][0], av[0][1], av[0][2], av[0][3]);
        w8_lds128<1024>(ptr, av[1][0], av[1][1], av[1][2], av[1][3]);
        w8_lds128<2048>(ptr, av[2][0], av[2][1], av[2][2], av[2][3]);
        w8_lds128<3072>(ptr, av[3][0], av[3][1], av[3][2], av[3][3]);
        ptr = r0_b_u + lane_off;
        w8_lds128<0>(ptr, bp0[0][0], bp0[0][1], bp0[1][0], bp0[1][1]);
    }

    int ph = __shfl_sync(0xffffffffu, 0, 0);
#pragma unroll 1
    for (int t = 0; t < n_tiles_u; t = __shfl_sync(0xffffffffu, t + 1, 0)) {
        if constexpr (S == 2) {
            w8_step_k64_224<2, true,  0, 1, true, true>(
                acc, av, bp0, bp1, r0_a_u, r0_b_u, lane_off, sfa, s_bar, ph, ph,     warp_u, s_tma_a, s_tma_b, t, 2);
            w8_step_k64_224<2, false, 1, 0, true, true>(
                acc, av, bp0, bp1, r0_a_u, r0_b_u, lane_off, sfa, s_bar, ph, ph ^ 1, warp_u, s_tma_a, s_tma_b, t, 3);
            ph = __shfl_sync(0xffffffffu, ph ^ 1, 0);

#pragma unroll 1
            for (int step = 2; step < KSteps - 2; step = __shfl_sync(0xffffffffu, step + 2, 0)) {
                w8_step_k64_224<2, false, 0, 1, true, true>(
                    acc, av, bp0, bp1, r0_a_u, r0_b_u, lane_off, sfa, s_bar, ph, ph,     warp_u, s_tma_a, s_tma_b, t, step + 2);
                w8_step_k64_224<2, false, 1, 0, true, true>(
                    acc, av, bp0, bp1, r0_a_u, r0_b_u, lane_off, sfa, s_bar, ph, ph ^ 1, warp_u, s_tma_a, s_tma_b, t, step + 3);
                ph = __shfl_sync(0xffffffffu, ph ^ 1, 0);
            }

            if (__builtin_expect(t + 1 < n_tiles_u, 1)) {
                w8_step_k64_224<2, false, 0, 1, true, true>(
                    acc, av, bp0, bp1, r0_a_u, r0_b_u, lane_off, sfa, s_bar, ph, ph,     warp_u, s_tma_a, s_tma_b, t + 1, 0);
                w8_step_k64_224<2, false, 1, 0, true, true>(
                    acc, av, bp0, bp1, r0_a_u, r0_b_u, lane_off, sfa, s_bar, ph, ph ^ 1, warp_u, s_tma_a, s_tma_b, t + 1, 1);
            } else {
                w8_step_k64_224<2, false, 0, 1, false, true>(
                    acc, av, bp0, bp1, r0_a_u, r0_b_u, lane_off, sfa, s_bar, ph, ph,     warp_u, s_tma_a, s_tma_b, t, 0);
                w8_step_k64_224<2, false, 1, 0, false, false>(
                    acc, av, bp0, bp1, r0_a_u, r0_b_u, lane_off, sfa, s_bar, ph, ph ^ 1, warp_u, s_tma_a, s_tma_b, t, 0);
            }
            ph = __shfl_sync(0xffffffffu, ph ^ 1, 0);
        } else {
            if (__builtin_expect(t > 0, 1)) {
                w8_step_k64_224<3, true,  0, 1, true,  true, 2>(
                    acc, av, bp0, bp1, r0_a_u, r0_b_u, lane_off, sfa, s_bar, ph ^ 1, ph,     warp_u, s_tma_a, s_tma_b, t, 2);
            } else {
                w8_step_k64_224<3, true,  0, 1, false, true, 2>(
                    acc, av, bp0, bp1, r0_a_u, r0_b_u, lane_off, sfa, s_bar, ph ^ 1, ph,     warp_u, s_tma_a, s_tma_b, t, 2);
            }
            w8_step_k64_224<3, false, 1, 2, true, true, 0>(
                acc, av, bp0, bp1, r0_a_u, r0_b_u, lane_off, sfa, s_bar, ph,     ph,     warp_u, s_tma_a, s_tma_b, t, 3);
            w8_step_k64_224<3, false, 2, 0, true, true, 1>(
                acc, av, bp0, bp1, r0_a_u, r0_b_u, lane_off, sfa, s_bar, ph,     ph ^ 1, warp_u, s_tma_a, s_tma_b, t, 4);
            ph = __shfl_sync(0xffffffffu, ph ^ 1, 0);

#pragma unroll 1
            for (int step = 3; step < KSteps - 3; step = __shfl_sync(0xffffffffu, step + 3, 0)) {
                w8_step_k64_224<3, false, 0, 1, true, true, 2>(
                    acc, av, bp0, bp1, r0_a_u, r0_b_u, lane_off, sfa, s_bar, ph ^ 1, ph,     warp_u, s_tma_a, s_tma_b, t, step + 2);
                w8_step_k64_224<3, false, 1, 2, true, true, 0>(
                    acc, av, bp0, bp1, r0_a_u, r0_b_u, lane_off, sfa, s_bar, ph,     ph,     warp_u, s_tma_a, s_tma_b, t, step + 3);
                w8_step_k64_224<3, false, 2, 0, true, true, 1>(
                    acc, av, bp0, bp1, r0_a_u, r0_b_u, lane_off, sfa, s_bar, ph,     ph ^ 1, warp_u, s_tma_a, s_tma_b, t, step + 4);
                ph = __shfl_sync(0xffffffffu, ph ^ 1, 0);
            }

            w8_step_k64_224<3, false, 0, 1, true, true, 2>(
                acc, av, bp0, bp1, r0_a_u, r0_b_u, lane_off, sfa, s_bar, ph ^ 1, ph,     warp_u, s_tma_a, s_tma_b, t, KSteps - 1);
            if (__builtin_expect(t + 1 < n_tiles_u, 1)) {
                w8_step_k64_224<3, false, 1, 2, true, true, 0>(
                    acc, av, bp0, bp1, r0_a_u, r0_b_u, lane_off, sfa, s_bar, ph,     ph,     warp_u, s_tma_a, s_tma_b, t + 1, 0);
                w8_step_k64_224<3, false, 2, 0, true, true, 1>(
                    acc, av, bp0, bp1, r0_a_u, r0_b_u, lane_off, sfa, s_bar, ph,     ph ^ 1, warp_u, s_tma_a, s_tma_b, t + 1, 1);
            } else {
                w8_step_k64_224<3, false, 1, 2, false, true,  0>(
                    acc, av, bp0, bp1, r0_a_u, r0_b_u, lane_off, sfa, s_bar, ph,     ph,     warp_u, s_tma_a, s_tma_b, t, 0);
                w8_step_k64_224<3, false, 2, 0, false, false, 1>(
                    acc, av, bp0, bp1, r0_a_u, r0_b_u, lane_off, sfa, s_bar, ph,     ph ^ 1, warp_u, s_tma_a, s_tma_b, t, 0);
            }
            ph = __shfl_sync(0xffffffffu, ph ^ 1, 0);
        }

        if constexpr (UsePdl) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
            if (t + 1 == n_tiles_u) {
                asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
            }
#endif
        }
        w8_fold_16x112_to_global(acc, s_fold_base + t, &s_fold_stride);
    }
}

// Stage 3: 1-thread-per-ticket R6 early-exit BLAKE3 with LDG.128 (4x uint4) over L2-hot fold buffer.
__global__ __launch_bounds__(128) void hash_16x112_strip(
        const Word* __restrict__ fold_in,
        int strip_trows, int panel_tcols,
        int first_tile_row, int first_tile_col, int fold_cols,
        const __grid_constant__ pearl_ticket::Job job,
        pearl_ticket::Hit* __restrict__ hits,
        pearl_ticket::Count* __restrict__ counts,
        size_t capacity) {
    const int total = strip_trows * panel_tcols;
    const int stride = int(gridDim.x) * 128;
    constexpr unsigned char S7[7][16] = {
        { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15},
        { 2, 6, 3,10, 7, 0, 4,13, 1,11,12, 5, 9,14,15, 8},
        { 3, 4,10,12,13, 2, 7,14, 6, 5, 9, 0,11,15, 8, 1},
        {10, 7,12, 9,14, 3,13,15, 4, 0,11, 2, 5, 8, 1, 6},
        {12,13, 9,11,15,10,14, 8, 7, 2, 5, 3, 0, 1, 6, 4},
        { 9,14,11, 5, 8,12,15, 1,13, 3, 0,10, 2, 6, 4, 7},
        {11,15, 5, 0, 1, 9, 8, 6,14,10, 2,12, 3, 4, 7,13}
    };
    for (int idx = int(blockIdx.x) * 128 + int(threadIdx.x); idx < total; idx += stride) {
        const uint4* src4 = reinterpret_cast<const uint4*>(fold_in + size_t(idx) * 16u);
        const uint4 q0 = src4[0], q1 = src4[1], q2 = src4[2], q3 = src4[3];
        Word m[16] = {
            q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w,
            q2.x, q2.y, q2.z, q2.w, q3.x, q3.y, q3.z, q3.w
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
        if (__builtin_expect(hi7 <= job.bound[7], 0)) {
            pearl_ticket::detail::mix(v1, v6, v11, v12, m[2], m[12]);
            pearl_ticket::detail::mix(v3, v4, v9,  v14, m[7], m[13]);
            Word digest[8] = { v0 ^ v8, v1 ^ v9, v2 ^ v10, v3 ^ v11, v4 ^ v12, v5 ^ v13, v6 ^ v14, hi7 };
            if (pearl_ticket::meets_bound(digest, job.bound)) {
                const pearl_ticket::Count pos = atomicAdd(counts, pearl_ticket::Count(1));
                if (pos < capacity) {
                    const int lr = idx / panel_tcols;
                    const int lc = idx - lr * panel_tcols;
                    auto& h = hits[pos];
                    h.tile = pearl_ticket::Index(first_tile_row + lr) * fold_cols + (first_tile_col + lc);
#pragma unroll
                    for (int i = 0; i < 8; ++i) h.digest[i] = digest[i];
#pragma unroll
                    for (int i = 0; i < 16; ++i) h.fold[i] = m[i];
                }
            }
        }
    }
}
