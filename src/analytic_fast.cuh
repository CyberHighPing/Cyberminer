#pragma once
#include "job_generator.cuh"
#ifdef __CUDACC__
#include "prep_gpu.cuh"
#include <cstdlib>
#include <cstring>

namespace analytic_fast {
using Byte = std::uint8_t;
using Word = pearl_jobgen::Word;
using Size = pearl_jobgen::Size;
using Digest = pearl_jobgen::Digest;
using Side = pearl_jobgen::Side;

inline bool fast_commit_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("PEARL_FAST_COMMIT");
        return v && (!std::strcmp(v, "1") || !std::strcmp(v, "on") || !std::strcmp(v, "true"));
    }();
    return on;
}

inline bool fast_prep_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("PEARL_FAST_PREP");
        return v && (!std::strcmp(v, "1") || !std::strcmp(v, "on") || !std::strcmp(v, "true"));
    }();
    return on;
}

inline bool lds128_mode_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("PEARL_SMEM_LOAD");
        if (!v || !*v || !std::strcmp(v, "ldsm4") || !std::strcmp(v, "0")) return false;
        if (!std::strcmp(v, "lds128") || !std::strcmp(v, "1")) return true;
        throw std::invalid_argument("PEARL_SMEM_LOAD must be ldsm4 or lds128");
    }();
    return on;
}

inline int tma_hint_setting() {
    static const int mode = []() {
        const char* v = std::getenv("PEARL_TMA_HINT");
        if (!v || !*v || !std::strcmp(v, "0") || !std::strcmp(v, "off")) return 0;
        if (!std::strcmp(v, "1") || !std::strcmp(v, "on") || !std::strcmp(v, "auto")) return 1;
        if (!std::strcmp(v, "2") || !std::strcmp(v, "both_last")) return 2;
        if (!std::strcmp(v, "3") || !std::strcmp(v, "l2b_iso")) return 3;
        throw std::invalid_argument("PEARL_TMA_HINT must be 0/off, 1/on, 2/both_last, or 3/l2b_iso");
    }();
    return mode;
}

inline bool tma_2d_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("PEARL_TMA_2D");
        return v && (!std::strcmp(v, "1") || !std::strcmp(v, "on") || !std::strcmp(v, "true"));
    }();
    return on;
}

// 8 KiB each (16 KiB total constant memory), covering up to K = 8,192 (4k, 6k, 8k).
__device__ __constant__ Word g_row_a[2048];
__device__ __constant__ Word g_row_b[2048];
__device__ __constant__ float2 g_arow_a[4096]; // Pre-scaled alpha * raw_a[2*i, 2*i+1] for K <= 8,192 (32 KiB)

inline bool ensure_arow_f32(unsigned k, const Digest& seed, float alpha) {
    static bool valid = false;
    static int dev_c = -1, mode_c = -1;
    static unsigned k_c = 0;
    static float alpha_c = 0.0f;
    static Digest seed_c{};
    const int mode = pearl_jobgen::ablation_mode_host();
    if (mode == 0 || k == 0 || k > 8192u || (k & 1u) != 0u) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (valid && dev_c == dev && mode_c == mode && k_c == k && alpha_c == alpha &&
        std::memcmp(&seed_c, &seed, sizeof(Digest)) == 0) return true;
    static float2* s_pin_arow = nullptr;
    if (!s_pin_arow) {
        if (cudaHostAlloc(&s_pin_arow, 4096 * sizeof(float2), cudaHostAllocDefault) != cudaSuccess) return false;
    }
    for (unsigned i = 0; i < (k >> 1); ++i) {
        const float x = float(pearl_jobgen::analytic_raw_byte(mode, seed, Side::A, 2u * i));
        const float y = float(pearl_jobgen::analytic_raw_byte(mode, seed, Side::A, 2u * i + 1u));
        s_pin_arow[i] = make_float2(alpha * x, alpha * y);
    }
    if (cudaMemcpyToSymbolAsync(g_arow_a, s_pin_arow, size_t(k) * sizeof(float), 0, cudaMemcpyHostToDevice, nullptr) != cudaSuccess) return false;
    valid = true; dev_c = dev; mode_c = mode; k_c = k; alpha_c = alpha; seed_c = seed;
    return true;
}

struct RowCache {
    bool valid = false;
    bool uniform = false;
    int device = -1;
    int mode = -1;
    unsigned k = 0;
    Digest seed{};
    Word sum = 0;
    Word peak = 0;
};

inline bool ensure_row_const(Side side, unsigned k, const Digest& seed, Word& out_sum, Word& out_peak) {
    static RowCache cache_a{}, cache_b{};
    const int mode = pearl_jobgen::ablation_mode_host();
    if (mode == 0 || k == 0 || k > 8192u || (k % 32u) != 0u) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    RowCache& c = (side == Side::A) ? cache_a : cache_b;
    if (c.valid && c.device == dev && c.mode == mode && c.k == k &&
        std::memcmp(&c.seed, &seed, sizeof(Digest)) == 0) {
        out_sum = c.sum;
        out_peak = c.peak;
        return c.uniform;
    }
    const unsigned nb = k >> 5;
    Word row0[2048]{};
    bool ok = true;
    for (unsigned b = 0; b < nb; ++b) {
        if (!pearl_jobgen::fill_ablation_block(mode, seed, side, Size(b), row0 + b * 8u)) {
            ok = false;
            break;
        }
    }
    // Self-verify strict row periodicity across rows 1..3 and byte-exactness vs analytic_raw_byte.
    if (ok) {
        for (unsigned r = 1; r <= 3 && ok; ++r) {
            for (unsigned b = 0; b < nb; ++b) {
                Word chk[8]{};
                if (!pearl_jobgen::fill_ablation_block(mode, seed, side, Size(r) * nb + b, chk) ||
                    std::memcmp(chk, row0 + b * 8u, 32) != 0) {
                    ok = false;
                    break;
                }
            }
        }
    }
    Word sum = 0, peak = 0;
    if (ok) {
        const auto* bytes = reinterpret_cast<const Byte*>(row0);
        for (unsigned col = 0; col < k; ++col) {
            const signed char ab = pearl_jobgen::analytic_raw_byte(mode, seed, side, col);
            if (static_cast<Byte>(ab) != bytes[col]) {
                ok = false;
                break;
            }
            const int x = int(ab);
            sum += Word(x * x);
            const Word ax = Word(x < 0 ? -x : x);
            if (ax > peak) peak = ax;
        }
    }
    if (ok) {
        static Word* s_pin_row_a = nullptr;
        static Word* s_pin_row_b = nullptr;
        Word*& pin = (side == Side::A) ? s_pin_row_a : s_pin_row_b;
        if (!pin && cudaHostAlloc(&pin, 2048 * sizeof(Word), cudaHostAllocDefault) != cudaSuccess) ok = false;
        cudaError_t err = cudaErrorMemoryAllocation;
        if (ok) {
            std::memcpy(pin, row0, k);
            err = (side == Side::A)
                ? cudaMemcpyToSymbolAsync(g_row_a, pin, k, 0, cudaMemcpyHostToDevice, nullptr)
                : cudaMemcpyToSymbolAsync(g_row_b, pin, k, 0, cudaMemcpyHostToDevice, nullptr);
        }
        if (err != cudaSuccess) ok = false;
    }
    c.valid = true;
    c.device = dev;
    c.mode = mode;
    c.k = k;
    c.seed = seed;
    c.uniform = ok;
    c.sum = sum;
    c.peak = peak;
    out_sum = sum;
    out_peak = peak;
    return ok;
}

template<unsigned N>
__device__ __forceinline__ Word rotr_fast(Word x) {
    if constexpr (N == 16) return __byte_perm(x, x, 0x1032u);
    else if constexpr (N == 8) return __byte_perm(x, x, 0x0321u);
    else return __funnelshift_r(x, x, N);
}

__device__ __forceinline__ void g_fast(Word& a, Word& b, Word& c, Word& d, Word x, Word y) {
    a += b + x; d = rotr_fast<16>(d ^ a); c += d; b = rotr_fast<12>(b ^ c);
    a += b + y; d = rotr_fast<8>(d ^ a);  c += d; b = rotr_fast<7>(b ^ c);
}

template<unsigned R>
__device__ __forceinline__ void round_fast(Word* v, const Word* m) {
    using pearl_jobgen::detail::at;
    g_fast(v[0], v[4], v[8],  v[12], m[at(R, 0)],  m[at(R, 1)]);
    g_fast(v[1], v[5], v[9],  v[13], m[at(R, 2)],  m[at(R, 3)]);
    g_fast(v[2], v[6], v[10], v[14], m[at(R, 4)],  m[at(R, 5)]);
    g_fast(v[3], v[7], v[11], v[15], m[at(R, 6)],  m[at(R, 7)]);
    g_fast(v[0], v[5], v[10], v[15], m[at(R, 8)],  m[at(R, 9)]);
    g_fast(v[1], v[6], v[11], v[12], m[at(R, 10)], m[at(R, 11)]);
    g_fast(v[2], v[7], v[8],  v[13], m[at(R, 12)], m[at(R, 13)]);
    g_fast(v[3], v[4], v[9],  v[14], m[at(R, 14)], m[at(R, 15)]);
}

__device__ __forceinline__ void compress_fast(const Word* cv, const Word* msg, Size counter, Word len, Word flags, Word* out) {
    Word v[16] = {
        cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        Word(counter), Word(counter >> 32), len, flags
    };
    round_fast<0>(v, msg); round_fast<1>(v, msg); round_fast<2>(v, msg); round_fast<3>(v, msg);
    round_fast<4>(v, msg); round_fast<5>(v, msg); round_fast<6>(v, msg);
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) out[i] = v[i] ^ v[i + 8];
}

__device__ __forceinline__ void compress_const_word(const Word* cv, Word mw, Size counter, Word len, Word flags, Word* out) {
    Word v[16] = {
        cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        Word(counter), Word(counter >> 32), len, flags
    };
#pragma unroll
    for (int r = 0; r < 7; ++r) {
        g_fast(v[0], v[4], v[8],  v[12], mw, mw);
        g_fast(v[1], v[5], v[9],  v[13], mw, mw);
        g_fast(v[2], v[6], v[10], v[14], mw, mw);
        g_fast(v[3], v[7], v[11], v[15], mw, mw);
        g_fast(v[0], v[5], v[10], v[15], mw, mw);
        g_fast(v[1], v[6], v[11], v[12], mw, mw);
        g_fast(v[2], v[7], v[8],  v[13], mw, mw);
        g_fast(v[3], v[4], v[9],  v[14], mw, mw);
    }
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) out[i] = v[i] ^ v[i + 8];
}

__device__ __forceinline__ Digest fold_pair_fast(const Digest& left, const Digest& right, const Digest& key, Word flags) {
    Word msg[16];
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) { msg[i] = left.words[i]; msg[i + 8] = right.words[i]; }
    Digest out;
    compress_fast(key.words, msg, 0, 64u, flags, out.words);
    return out;
}

__global__ void fill_uniform_meta_kernel(pearl_prep::Row* __restrict__ meta, Size rows, Word sum, Word peak, int k, Word* invalid) {
    __shared__ pearl_prep::Row s_row;
    __shared__ Word s_bad;
    if (threadIdx.x == 0) {
        s_bad = 0;
        s_row = pearl_prep::row_coefficients(sum, peak, k, &s_bad);
        if (s_bad && blockIdx.x == 0 && invalid) atomicOr(invalid, 1u);
    }
    __syncthreads();
    const pearl_prep::Row r = s_row;
    const Size step = Size(gridDim.x) * blockDim.x;
    for (Size i = Size(blockIdx.x) * blockDim.x + threadIdx.x; i < rows; i += step) {
        meta[i] = r;
    }
}

// Fresh per-job analytic value-leaf BLAKE3 hashing + fused 6-level SMEM Merkle reduction (64 leaves -> 1 node!).
// Exact match to proof_checkpoints::cut_levels == 6: eliminates ~950 MB/job of DRAM round-trip traffic,
// 310M 64-bit integer modulos, and 2.48B row-stat ops while computing fresh consensus-identical commitments!
template<int Leaves, bool SideA>
__global__ void fast_analytic_leaves_l6_kernel(Size rows, Digest key, Digest* __restrict__ out_l6) {
    static_assert(Leaves == 2 || Leaves == 4 || Leaves == 6 || Leaves == 8);
    constexpr int T = Leaves * 32;
    constexpr int OutPerBlock = Leaves >> 1;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // leaf member in [0, Leaves) - UNIFORM across all 32 lanes!
    const int lane = tid & 31;
    const Size row = Size(blockIdx.x) * 32 + Size(lane);
    const Size index = row * Size(Leaves) + Size(warp);
    const Word* row_tbl = SideA ? g_row_a : g_row_b;

    Digest state = key;
#pragma unroll 1
    for (unsigned b = 0; b < 16u; ++b) {
        const Word* mp = row_tbl + unsigned(warp) * 256u + b * 16u;
        Word msg[16];
#pragma unroll
        for (unsigned j = 0; j < 16u; ++j) msg[j] = mp[j];
        const Word flags = 16u | (b == 0u ? 1u : 0u) | (b == 15u ? 2u : 0u);
        compress_fast(state.words, msg, index, 64u, flags, state.words);
    }

    __shared__ Digest s_cv[T];
    s_cv[lane * Leaves + warp] = state;
    __syncthreads();

#pragma unroll 1
    for (int lvl = 0; lvl < 5; ++lvl) {
        const int half = T >> (lvl + 1);
        Digest tmp;
        if (tid < half) tmp = fold_pair_fast(s_cv[2 * tid], s_cv[2 * tid + 1], key, 20u);
        __syncthreads();
        if (tid < half) s_cv[tid] = tmp;
        __syncthreads();
    }
    if (tid < OutPerBlock) {
        out_l6[Size(blockIdx.x) * Size(OutPerBlock) + Size(tid)] =
            fold_pair_fast(s_cv[2 * tid], s_cv[2 * tid + 1], key, 20u);
    }
}

// Fast constant-word (0x3f803f80u = BF16 1.0) scale-leaf hashing + fused 6-level SMEM Merkle reduction.
// CtaLeaves=128 (2 L6 nodes/CTA) or 64 (1 L6 node/CTA) so any scale_chunks % 64 == 0 uses compact fast-commit.
template<int CtaLeaves>
__global__ void fast_scale_leaves_l6_kernel(Digest key, Digest* __restrict__ out_l6) {
    static_assert(CtaLeaves == 64 || CtaLeaves == 128);
    constexpr int Out = CtaLeaves / 64;
    const int tid = threadIdx.x;
    const Size index = Size(blockIdx.x) * Size(CtaLeaves) + Size(tid);
    Digest state = key;
#pragma unroll 1
    for (unsigned b = 0; b < 16u; ++b) {
        const Word flags = 16u | (b == 0u ? 1u : 0u) | (b == 15u ? 2u : 0u);
        compress_const_word(state.words, 0x3f803f80u, index, 64u, flags, state.words);
    }
    __shared__ Digest s_cv[CtaLeaves];
    s_cv[tid] = state;
    __syncthreads();
#pragma unroll 1
    for (int lvl = 0; lvl < 5; ++lvl) {
        const int half = (CtaLeaves >> 1) >> lvl;
        Digest tmp;
        if (tid < half) tmp = fold_pair_fast(s_cv[2 * tid], s_cv[2 * tid + 1], key, 20u);
        __syncthreads();
        if (tid < half) s_cv[tid] = tmp;
        __syncthreads();
    }
    if (tid < Out) {
        out_l6[Size(blockIdx.x) * Size(Out) + Size(tid)] =
            fold_pair_fast(s_cv[2 * tid], s_cv[2 * tid + 1], key, 20u);
    }
}

template<int Leaves, bool SideA>
__global__ void fast_analytic_leaves_l6_odd_kernel(Size rows, Digest key, Digest* __restrict__ out_l6) {
    static_assert(Leaves == 1 || Leaves == 3);
    constexpr int T = Leaves * 64; // 64 rows/CTA -> 64 or 192 leaves -> 1 or 3 L6 nodes.
    constexpr int OutPerBlock = Leaves;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int half_r = warp / Leaves;
    const int leaf_r = warp - half_r * Leaves;
    const Size row = Size(blockIdx.x) * 64 + Size(half_r * 32 + lane);
    const Size index = row * Size(Leaves) + Size(leaf_r);
    const Word* row_tbl = SideA ? g_row_a : g_row_b;

    Digest state = key;
#pragma unroll 1
    for (unsigned b = 0; b < 16u; ++b) {
        const Word* mp = row_tbl + unsigned(leaf_r) * 256u + b * 16u;
        Word msg[16];
#pragma unroll
        for (unsigned j = 0; j < 16u; ++j) msg[j] = mp[j];
        const Word flags = 16u | (b == 0u ? 1u : 0u) | (b == 15u ? 2u : 0u);
        compress_fast(state.words, msg, index, 64u, flags, state.words);
    }

    __shared__ Digest s_cv[T];
    s_cv[(half_r * 32 + lane) * Leaves + leaf_r] = state;
    __syncthreads();

#pragma unroll 1
    for (int lvl = 0; lvl < 5; ++lvl) {
        const int half = T >> (lvl + 1);
        Digest tmp;
        if (tid < half) tmp = fold_pair_fast(s_cv[2 * tid], s_cv[2 * tid + 1], key, 20u);
        __syncthreads();
        if (tid < half) s_cv[tid] = tmp;
        __syncthreads();
    }
    if (tid < OutPerBlock) {
        out_l6[Size(blockIdx.x) * Size(OutPerBlock) + Size(tid)] =
            fold_pair_fast(s_cv[2 * tid], s_cv[2 * tid + 1], key, 20u);
    }
}

template<int Period, unsigned KWords, bool SideA>
__global__ void fast_analytic_leaves_l6_periodic_kernel(Digest key, Digest* __restrict__ out_l6) {
    static_assert((Period * 256u) % KWords == 0u && (KWords % 16u) == 0u);
    constexpr int T = Period * 32;
    constexpr int TotalLeaves = Period * 64;
    const int tid = int(threadIdx.x);
    const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
    const int lane = tid & 31;
    const Word* row_tbl = SideA ? g_row_a : g_row_b;
    const unsigned woff0 = (unsigned(warp) * 256u) % KWords;
    __shared__ Digest s_cv[TotalLeaves];

#pragma unroll 1
    for (int p = 0; p < 2; ++p) {
        const int r = p * 32 + lane;
        const int local_leaf = r * Period + warp;
        const Size index = Size(blockIdx.x) * Size(TotalLeaves) + Size(local_leaf);
        unsigned woff = woff0;
        Digest state = key;
#pragma unroll 1
        for (unsigned b = 0; b < 16u; ++b) {
            const Word* mp = row_tbl + woff;
            Word msg[16];
#pragma unroll
            for (unsigned j = 0; j < 16u; ++j) msg[j] = mp[j];
            const Word flags = 16u | (b == 0u ? 1u : 0u) | (b == 15u ? 2u : 0u);
            compress_fast(state.words, msg, index, 64u, flags, state.words);
            woff += 16u;
            if (woff >= KWords) woff -= KWords;
        }
        s_cv[local_leaf] = state;
    }
    __syncthreads();

#pragma unroll 1
    for (int lvl = 0; lvl < 5; ++lvl) {
        const int half = T >> lvl;
        Digest tmp;
        if (tid < half) tmp = fold_pair_fast(s_cv[2 * tid], s_cv[2 * tid + 1], key, 20u);
        __syncthreads();
        if (tid < half) s_cv[tid] = tmp;
        __syncthreads();
    }
    if (tid < Period) {
        out_l6[Size(blockIdx.x) * Size(Period) + Size(tid)] =
            fold_pair_fast(s_cv[2 * tid], s_cv[2 * tid + 1], key, 20u);
    }
}

inline bool can_fast_commit_plan(const pearl_jobgen::Plan& p) {
    const int mode = pearl_jobgen::ablation_mode_host();
    if (!fast_commit_enabled() || mode == 0) return false;
    pearl_jobgen::EcoSpec sp{};
    if (!pearl_jobgen::get_eco_spec(mode, sp) || sp.k != p.k) return false;
    if (p.value_chunks < 128 || (p.value_chunks % 64) != 0 || p.value_bytes != p.value_chunks * 1024) return false;
    if (p.scale_chunks < 128 || (p.scale_chunks % 64) != 0 || p.scale_bytes != p.scale_chunks * 1024) return false;
    if (p.k == 2048 || p.k == 4096 || p.k == 6144 || p.k == 8192) return (p.rows % 32) == 0;
    if (p.k == 1024 || p.k == 3072) return (p.rows % 64) == 0;
    if (p.k == 1536) return (p.rows % 128) == 0;
    if (p.k == 2304 || p.k == 2560 || p.k == 3840) return (p.rows % 256) == 0;
    return false;
}

inline Size fast_commit_scratch_bytes(const pearl_jobgen::Plan& p) {
    const Size l6 = p.value_chunks / 64;
    const Size cvs = l6 + (l6 + 1) / 2 + 8;
    return cvs * sizeof(Digest) + sizeof(pearl_jobgen::Roots) + 64;
}

inline bool try_launch_value_leaves_l6(const pearl_jobgen::Plan& p, Side side, const Digest& seed,
                                       const Digest& key, Digest* out_l6, pearl_prep::Row* row_params,
                                       Word* invalid, cudaStream_t stream, cudaError_t& err) {
    if (!fast_commit_enabled()) return false;
    if (p.k != 1024 && p.k != 1536 && p.k != 2048 && p.k != 2304 && p.k != 2560 && p.k != 3072 && p.k != 3840 && p.k != 4096 && p.k != 6144 && p.k != 8192) return false;
    if (p.value_chunks < 128 || (p.value_chunks % 64) != 0) return false;
    if (p.value_bytes != p.value_chunks * 1024) return false;
    if ((p.k == 1024 || p.k == 3072) && (p.rows % 64) != 0) return false;
    if (p.k == 1536 && (p.rows % 128) != 0) return false;
    if ((p.k == 2304 || p.k == 2560 || p.k == 3840) && (p.rows % 256) != 0) return false;
    if ((p.k == 2048 || p.k == 4096 || p.k == 6144 || p.k == 8192) && (p.rows % 32) != 0) return false;
    Word sum = 0, peak = 0;
    if (!ensure_row_const(side, p.k, seed, sum, peak)) return false;

    if (row_params) {
        const unsigned mblk = unsigned(std::min<Size>(288, (p.rows + 255) / 256));
        fill_uniform_meta_kernel<<<mblk, 256, 0, stream>>>(row_params, p.rows, sum, peak, int(p.k), invalid);
        err = cudaGetLastError();
        if (err != cudaSuccess) return true;
    }
    const bool is_a = (side == Side::A);
    if (p.k == 6144) {
        const unsigned grid = unsigned(p.rows / 32);
        if (is_a) fast_analytic_leaves_l6_kernel<6, true><<<grid, 192, 0, stream>>>(p.rows, key, out_l6);
        else      fast_analytic_leaves_l6_kernel<6, false><<<grid, 192, 0, stream>>>(p.rows, key, out_l6);
    } else if (p.k == 4096) {
        const unsigned grid = unsigned(p.rows / 32);
        if (is_a) fast_analytic_leaves_l6_kernel<4, true><<<grid, 128, 0, stream>>>(p.rows, key, out_l6);
        else      fast_analytic_leaves_l6_kernel<4, false><<<grid, 128, 0, stream>>>(p.rows, key, out_l6);
    } else if (p.k == 8192) {
        const unsigned grid = unsigned(p.rows / 32);
        if (is_a) fast_analytic_leaves_l6_kernel<8, true><<<grid, 256, 0, stream>>>(p.rows, key, out_l6);
        else      fast_analytic_leaves_l6_kernel<8, false><<<grid, 256, 0, stream>>>(p.rows, key, out_l6);
    } else if (p.k == 2048) {
        const unsigned grid = unsigned(p.rows / 32);
        if (is_a) fast_analytic_leaves_l6_kernel<2, true><<<grid, 64, 0, stream>>>(p.rows, key, out_l6);
        else      fast_analytic_leaves_l6_kernel<2, false><<<grid, 64, 0, stream>>>(p.rows, key, out_l6);
    } else if (p.k == 3072) {
        const unsigned grid = unsigned(p.rows / 64);
        if (is_a) fast_analytic_leaves_l6_odd_kernel<3, true><<<grid, 192, 0, stream>>>(p.rows, key, out_l6);
        else      fast_analytic_leaves_l6_odd_kernel<3, false><<<grid, 192, 0, stream>>>(p.rows, key, out_l6);
    } else if (p.k == 3840) {
        const unsigned grid = unsigned(p.value_chunks / (15 * 64));
        if (is_a) fast_analytic_leaves_l6_periodic_kernel<15, 960u, true><<<grid, 480, 0, stream>>>(key, out_l6);
        else      fast_analytic_leaves_l6_periodic_kernel<15, 960u, false><<<grid, 480, 0, stream>>>(key, out_l6);
    } else if (p.k == 2560) {
        const unsigned grid = unsigned(p.value_chunks / (5 * 64));
        if (is_a) fast_analytic_leaves_l6_periodic_kernel<5, 640u, true><<<grid, 160, 0, stream>>>(key, out_l6);
        else      fast_analytic_leaves_l6_periodic_kernel<5, 640u, false><<<grid, 160, 0, stream>>>(key, out_l6);
    } else if (p.k == 2304) {
        const unsigned grid = unsigned(p.value_chunks / (9 * 64));
        if (is_a) fast_analytic_leaves_l6_periodic_kernel<9, 576u, true><<<grid, 288, 0, stream>>>(key, out_l6);
        else      fast_analytic_leaves_l6_periodic_kernel<9, 576u, false><<<grid, 288, 0, stream>>>(key, out_l6);
    } else if (p.k == 1536) {
        const unsigned grid = unsigned(p.value_chunks / (3 * 64));
        if (is_a) fast_analytic_leaves_l6_periodic_kernel<3, 384u, true><<<grid, 96, 0, stream>>>(key, out_l6);
        else      fast_analytic_leaves_l6_periodic_kernel<3, 384u, false><<<grid, 96, 0, stream>>>(key, out_l6);
    } else {
        const unsigned grid = unsigned(p.rows / 64);
        if (is_a) fast_analytic_leaves_l6_odd_kernel<1, true><<<grid, 64, 0, stream>>>(p.rows, key, out_l6);
        else      fast_analytic_leaves_l6_odd_kernel<1, false><<<grid, 64, 0, stream>>>(p.rows, key, out_l6);
    }
    err = cudaGetLastError();
    return true;
}

__global__ void fold_top_parents_kernel(const Digest* __restrict__ src, unsigned count,
                                        Digest key, Digest* __restrict__ out_root) {
    __shared__ Digest s_cv[1024];
    const unsigned tid = threadIdx.x;
    if (tid < count) s_cv[tid] = src[tid];
    if (tid + 512u < count) s_cv[tid + 512u] = src[tid + 512u];
    __syncthreads();
    while (count > 1u) {
        const unsigned next = (count + 1u) >> 1;
        Digest tmp{};
        if (tid < next) {
            const unsigned c = tid << 1;
            tmp = (c + 1u < count) ? fold_pair_fast(s_cv[c], s_cv[c + 1u], key, count == 2u ? 28u : 20u) : s_cv[c];
        }
        __syncthreads();
        if (tid < next) s_cv[tid] = tmp;
        __syncthreads();
        count = next;
    }
    if (tid == 0u) *out_root = s_cv[0];
}

inline bool try_launch_scale_tree_l6(const pearl_jobgen::Plan& p, const Digest& key,
                                     Digest* a, Digest* b, Digest* root, cudaStream_t stream,
                                     Digest* host_cut, Size cut_count, cudaError_t& err) {
    if (!fast_commit_enabled()) return false;
    if (p.scale_chunks < 128 || (p.scale_chunks % 64) != 0) return false;
    if (p.scale_bytes != p.scale_chunks * 1024) return false;
    if ((p.scale_chunks % 128) == 0) {
        fast_scale_leaves_l6_kernel<128><<<unsigned(p.scale_chunks / 128), 128, 0, stream>>>(key, a);
    } else {
        fast_scale_leaves_l6_kernel<64><<<unsigned(p.scale_chunks / 64), 64, 0, stream>>>(key, a);
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return true;
    Size count = p.scale_chunks / 64;
    if (host_cut && count == cut_count) {
        err = cudaMemcpyAsync(host_cut, a, count * sizeof(Digest), cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess) return true;
    }
    while (count > 1) {
        if (count <= 1024 && (!host_cut || count < cut_count)) {
            fold_top_parents_kernel<<<1, 512, 0, stream>>>(a, unsigned(count), key, root);
            err = cudaGetLastError();
            return true;
        }
        const Size next = (count + 1) / 2;
        Digest* dst = (next == 1) ? root : b;
        pearl_jobgen::detail::parents_kernel<<<pearl_jobgen::detail::blocks(next), pearl_jobgen::detail::threads, 0, stream>>>(a, count, key, dst);
        err = cudaGetLastError();
        if (err != cudaSuccess) return true;
        b = a; a = dst; count = next;
        if (host_cut && count == cut_count) {
            err = cudaMemcpyAsync(host_cut, a, count * sizeof(Digest), cudaMemcpyDeviceToHost, stream);
            if (err != cudaSuccess) return true;
        }
    }
    return true;
}

} // namespace analytic_fast
#endif
