// p100_compat.h: compatibility shims for Maxwell (M-series: sm_50, sm_52) and Pascal (P-series: sm_60, sm_61) GPUs
// (force-included in every CUDA source).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// Maxwell (sm_50, sm_52: Tesla M10, M40, M60, M4, M6) lacks hardware FP16 arithmetic intrinsics (__CUDA_ARCH__ < 530).
// Emulate half/half2 arithmetic via FP32 conversions during device compilation for sm_50/sm_52.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 530
__device__ __forceinline__ __half2 __hadd2(const __half2 a, const __half2 b) {
    const float2 fa = __half22float2(a), fb = __half22float2(b);
    return __floats2half2_rn(fa.x + fb.x, fa.y + fb.y);
}
__device__ __forceinline__ __half2 __hsub2(const __half2 a, const __half2 b) {
    const float2 fa = __half22float2(a), fb = __half22float2(b);
    return __floats2half2_rn(fa.x - fb.x, fa.y - fb.y);
}
__device__ __forceinline__ __half2 __hmul2(const __half2 a, const __half2 b) {
    const float2 fa = __half22float2(a), fb = __half22float2(b);
    return __floats2half2_rn(fa.x * fb.x, fa.y * fb.y);
}
__device__ __forceinline__ __half2 __hfma2(const __half2 a, const __half2 b, const __half2 c) {
    const float2 fa = __half22float2(a), fb = __half22float2(b), fc = __half22float2(c);
    return __floats2half2_rn(fmaf(fa.x, fb.x, fc.x), fmaf(fa.y, fb.y, fc.y));
}
__device__ __forceinline__ __half2 __hneg2(const __half2 a) {
    const float2 fa = __half22float2(a);
    return __floats2half2_rn(-fa.x, -fa.y);
}
__device__ __forceinline__ __half __hadd(const __half a, const __half b) {
    return __float2half_rn(__half2float(a) + __half2float(b));
}
__device__ __forceinline__ __half __hsub(const __half a, const __half b) {
    return __float2half_rn(__half2float(a) - __half2float(b));
}
__device__ __forceinline__ __half __hmul(const __half a, const __half b) {
    return __float2half_rn(__half2float(a) * __half2float(b));
}
__device__ __forceinline__ __half __hfma(const __half a, const __half b, const __half c) {
    return __float2half_rn(fmaf(__half2float(a), __half2float(b), __half2float(c)));
}
#endif

// the four-way signed byte dot product: native dp4a.s32.s32 on sm_61+ (Tesla P40/P4/P6, GTX 10x0, Titan Xp),
// and two bit-exact emulated forms on sm_50/sm_52/sm_60 (Tesla M10/M40/M60/M4/M6, P100):
//   fnx_dp4a_vmad: vmad with byte selectors, 4 instructions (the C form took about 12 and 4 more per sum).
//                  "+&r": the accumulator never shares a register with a, b (Strata PR #4274: with "+r" a forced alias gave wrong sums);
//   fnx_dp4a_xmad: (2026-11-12, idea 63, from KaneQuah/Kmic-68's llama.cpp fork 99eb48176d) PRMT sign-extends byte pairs into 16-bit
//                  halves, XMAD multiplies the halves (mad.wide.s16), 8 instructions. GP100 and Maxwell (GM200/GM204) issue them
//                  at about twice the rate of the 4 VMAD (mikro/kane/dp4a_hitrost.cu: 456-465 -> 874-952 Gdp4a/s a card), and the
//                  PRMTs of an operand that several calls share are computed once (the asm is not volatile). Bit-exact (1.07e9 cases,
//                  0 mismatches). It holds more registers: a kernel that falls a step in blocks an SM by it (64 / 85 / 128 registers
//                  at 256 threads) gets slower (split68: all kernels on it, fresh writing -1.9 %), one that stays on its step faster
//                  (dense, 8 and 12 rows of window, 4 rows a warp: -18 and -14 %).
// __dp4a is the vmad form (or hardware dp4a on sm_61+); the kernels that gain from the other name it themselves
// (FNX_DP4A_FORMS: both exist; dense.cuh, hc.cuh). -DFNX_DP4A_XMAD: __dp4a is the xmad form (split68's build).
#define FNX_DP4A_FORMS 1
__device__ __forceinline__ int fnx_dp4a_c(int a, int b, int c) {
    return c + (int) (signed char) a * (int) (signed char) b +
           (int) (signed char) (a >> 8) * (int) (signed char) (b >> 8) +
           (int) (signed char) (a >> 16) * (int) (signed char) (b >> 16) + (a >> 24) * (b >> 24);
}
__device__ __forceinline__ int fnx_dp4a_vmad(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    int out;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
#elif defined(__CUDA_ARCH__)
    asm("vmad.s32.s32.s32 %0, %1.b0, %2.b0, %0;" : "+&r"(c) : "r"(a), "r"(b));
    asm("vmad.s32.s32.s32 %0, %1.b1, %2.b1, %0;" : "+&r"(c) : "r"(a), "r"(b));
    asm("vmad.s32.s32.s32 %0, %1.b2, %2.b2, %0;" : "+&r"(c) : "r"(a), "r"(b));
    asm("vmad.s32.s32.s32 %0, %1.b3, %2.b3, %0;" : "+&r"(c) : "r"(a), "r"(b));
    return c;
#else
    return fnx_dp4a_c(a, b, c);
#endif
}
__device__ __forceinline__ int fnx_dp4a_xmad(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    int out;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
#elif defined(__CUDA_ARCH__)
    int a01, a23, b01, b23;
    asm("prmt.b32 %0, %1, 0, 0x9180;" : "=r"(a01) : "r"(a));   // byte 0, its sign, byte 1, its sign
    asm("prmt.b32 %0, %1, 0, 0xB3A2;" : "=r"(a23) : "r"(a));   // bytes 2 and 3 the same way
    asm("prmt.b32 %0, %1, 0, 0x9180;" : "=r"(b01) : "r"(b));
    asm("prmt.b32 %0, %1, 0, 0xB3A2;" : "=r"(b23) : "r"(b));
    asm("{ .reg .s16 al,ah,bl,bh;\n\t"
        "mov.b32 {al,ah}, %1;\n\t"
        "mov.b32 {bl,bh}, %2;\n\t"
        "mad.wide.s16 %0, al, bl, %0;\n\t"
        "mad.wide.s16 %0, ah, bh, %0;\n\t}"
        : "+&r"(c) : "r"(a01), "r"(b01));
    asm("{ .reg .s16 al,ah,bl,bh;\n\t"
        "mov.b32 {al,ah}, %1;\n\t"
        "mov.b32 {bl,bh}, %2;\n\t"
        "mad.wide.s16 %0, al, bl, %0;\n\t"
        "mad.wide.s16 %0, ah, bh, %0;\n\t}"
        : "+&r"(c) : "r"(a23), "r"(b23));
    return c;
#else
    return fnx_dp4a_c(a, b, c);
#endif
}
#ifdef FNX_DP4A_XMAD
#define __dp4a fnx_dp4a_xmad
#else
#define __dp4a fnx_dp4a_vmad
#endif

// the wait loops' short sleep, sm_70 on; on Maxwell and Pascal they simply spin
__device__ __forceinline__ void fnx_nanosleep(unsigned) {}
#define __nanosleep fnx_nanosleep
