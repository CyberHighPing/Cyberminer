#pragma once
#include "ticket_filter.cuh"
#include <cstdint>
#include <cstring>
#ifdef __CUDACC__
#include "prep_gpu.cuh"
#define PRL_NOISE_FN __host__ __device__ __forceinline__
#else
#define PRL_NOISE_FN inline
#endif

namespace pearl_noise {
struct Key { uint32_t word[8]; };
static_assert(sizeof(Key)==32,"noise-line key must contain exactly 32 bytes");
inline Key key_from_bytes(const uint8_t* p) {
    Key k{};
    for(int i=0;i<8;++i)
        k.word[i]=uint32_t(p[4*i])|(uint32_t(p[4*i+1])<<8)|
                  (uint32_t(p[4*i+2])<<16)|(uint32_t(p[4*i+3])<<24);
    return k;
}

// Restoring integer square root. For the rank-32 generator the input is
// <= 32*128^2*1024 = 2^29. The implementation also covers all uint32 values.
PRL_NOISE_FN uint32_t floor_sqrt(uint32_t value) {
    uint32_t result=0;
#ifdef __CUDACC__
#pragma unroll
#endif
    for(int step=15;step>=0;--step) {
        const uint32_t bit=uint32_t(1)<<(2*step);
        if(value>=result+bit) {
            value-=result+bit;
            result=(result>>1)+bit;
        } else result>>=1;
    }
    return result;
}

PRL_NOISE_FN float round_bf16(float value) {
#if defined(__CUDA_ARCH__)
    return pearl_prep::bf_round(value);
#else
    uint32_t u;
    std::memcpy(&u,&value,4);
    u=(u+0x7fffu+((u>>16)&1u))&0xffff0000u;
    float result;std::memcpy(&result,&u,4);
    return result;
#endif
}

PRL_NOISE_FN uint8_t fp8_rne(float value) {
#if defined(__CUDA_ARCH__)
    return pearl_prep::e4m3(value);
#else
    uint32_t bits;std::memcpy(&bits,&value,4);
    uint32_t mag=bits&0x7fffffffu,code;
    if(mag<0x3c800000u) {
        float f;std::memcpy(&f,&mag,4);
        f+=16384.f;std::memcpy(&code,&f,4);
        code-=0x46800000u;
    } else {
        code=((mag+0x7ffffu+((mag>>20)&1u))>>20)-960u;
        if(code>126u)code=126u;
    }
    return uint8_t(code|((bits>>24)&128u));
#endif
}

// Fast exact integer floor(sqrt(n)) for n <= 2^29 (exact in FP32 since n = sum << 10, sum <= 2^19).
// sqrt.approx.ftz.f32 has max error < 1 ULP (< 0.002 for r <= 23170), so at most +/-1 correction is needed.
#ifdef __CUDACC__
__device__ __forceinline__ uint32_t fast_floor_sqrt_29(uint32_t n) {
    float s;
    asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(s) : "f"(float(n)));
    uint32_t r = uint32_t(s);
    if (r * r > n) --r;
    if ((r + 1u) * (r + 1u) <= n) ++r;
    return r;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
__device__ __forceinline__ uint32_t noise_pack_word_bf16x2(uint32_t w, uint32_t gain2) {
    const uint32_t p0 = __byte_perm(w, 0u, 0x4140u);
    const uint32_t p1 = __byte_perm(w, 0u, 0x4342u);
    uint32_t x0, x1, y0, y1;
    asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(x0) : "r"((p0 & 0x007f007fu) | 0x43004300u), "r"(0x42fe42feu));
    asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(x1) : "r"((p1 & 0x007f007fu) | 0x43004300u), "r"(0x42fe42feu));
    x0 |= (p0 & 0x00800080u) << 8;
    x1 |= (p1 & 0x00800080u) << 8;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(y0) : "r"(x0), "r"(gain2));
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(y1) : "r"(x1), "r"(gain2));
    unsigned short e0, e1;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
        : "=h"(e0) : "f"(__uint_as_float(y0 & 0xffff0000u)), "f"(__uint_as_float(y0 << 16)));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
        : "=h"(e1) : "f"(__uint_as_float(y1 & 0xffff0000u)), "f"(__uint_as_float(y1 << 16)));
    return uint32_t(e0) | (uint32_t(e1) << 16);
}
#endif
#endif

PRL_NOISE_FN void normalize_digest(const uint32_t digest[8],uint32_t out[8]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t sum = 0u;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t m = (digest[j] & 0x7f7f7f7fu) + 0x01010101u;
        asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(sum) : "r"(m), "r"(m), "r"(sum));
    }
    const float denom = round_bf16(float(fast_floor_sqrt_29(sum << 10)));
    const float gain = round_bf16(__fdiv_rn(8192.f, denom));
    const uint32_t g16 = __float_as_uint(gain) >> 16;
    const uint32_t gain2 = g16 | (g16 << 16);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        out[j] = noise_pack_word_bf16x2(digest[j], gain2);
    }
#else
    uint32_t sum=0;
    for(int j=0;j<8;++j) {
        for(int i=0;i<4;++i) {
            // Absolute coefficient lies in [1,128], even for byte 0x80.
            const uint32_t magnitude=((digest[j]>>(8*i))&127u)+1u;
            sum+=magnitude*magnitude;
        }
    }
    const float denom=round_bf16(float(floor_sqrt(sum<<10)));
#if defined(__CUDA_ARCH__)
    const float gain=round_bf16(__fdiv_rn(8192.f, denom));
#else
    const float gain=round_bf16(8192.f/denom);
#endif
    for(int j=0;j<8;++j) {
        uint32_t packed=0;
        for(int i=0;i<4;++i) {
            const uint32_t u=(digest[j]>>(8*i))&255u;
            const int abs=int((u&127u)+1u);
            const float x=float((u&128u)?-abs:abs);
            // A signed 8-bit magnitude times a BF16 gain fits exactly in FP32.
            packed |= uint32_t(fp8_rne(round_bf16(x*gain)))<<(8*i);
        }
        out[j]=packed;
    }
#endif
}

// For <BBI58x> the index straddles the first two little-endian message words.
// digest_fold is ordinary keyed BLAKE3 on one complete 64-byte root block;
// key is the pre-derived noise-line key, without any further role hashing.
PRL_NOISE_FN void generate_line(const Key& key,uint32_t side,uint32_t factor,uint32_t index,uint32_t out[8]) {
    uint32_t address[16]={side|(factor<<8)|(index<<16), index>>16};
    uint32_t digest[8];
    pearl_ticket::digest_fold(key.word,address,digest);
    normalize_digest(digest,out);
}
}
#undef PRL_NOISE_FN
