/* SPDX-License-Identifier: MIT */
#ifndef VITAA64_SIMD_H
#define VITAA64_SIMD_H

#include "vitaa64_types.h"
#include <math.h>
#include <string.h>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define VA64_HAS_NEON 1
#else
#define VA64_HAS_NEON 0
#endif

#ifdef __cplusplus
extern "C" {
#endif

/** AArch64 `FADD / FSUB / FMUL Vd.4S, Vn.4S, Vm.4S` (ARMv7 NEON). */
static inline Va64Vec128 va64_simd_fadd_f32(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_f32(r.f32, vaddq_f32(vld1q_f32(a.f32), vld1q_f32(b.f32)));
#else
    for (int i = 0; i < 4; ++i) r.f32[i] = a.f32[i] + b.f32[i];
#endif
    return r;
}

static inline Va64Vec128 va64_simd_fsub_f32(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_f32(r.f32, vsubq_f32(vld1q_f32(a.f32), vld1q_f32(b.f32)));
#else
    for (int i = 0; i < 4; ++i) r.f32[i] = a.f32[i] - b.f32[i];
#endif
    return r;
}

static inline Va64Vec128 va64_simd_fmul_f32(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_f32(r.f32, vmulq_f32(vld1q_f32(a.f32), vld1q_f32(b.f32)));
#else
    for (int i = 0; i < 4; ++i) r.f32[i] = a.f32[i] * b.f32[i];
#endif
    return r;
}

/** AArch64 `FMLA Vd.4S, Vn.4S, Vm.4S`: `acc + a * b` (ARMv7 NEON `vmlaq_f32`). */
static inline Va64Vec128 va64_simd_fmla_f32(Va64Vec128 acc, Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_f32(r.f32, vmlaq_f32(vld1q_f32(acc.f32), vld1q_f32(a.f32), vld1q_f32(b.f32)));
#else
    for (int i = 0; i < 4; ++i) r.f32[i] = acc.f32[i] + a.f32[i] * b.f32[i];
#endif
    return r;
}

/** AArch64 `FMLS Vd.4S, Vn.4S, Vm.4S`: `acc - a * b` (ARMv7 NEON `vmlsq_f32`). */
static inline Va64Vec128 va64_simd_fmls_f32(Va64Vec128 acc, Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_f32(r.f32, vmlsq_f32(vld1q_f32(acc.f32), vld1q_f32(a.f32), vld1q_f32(b.f32)));
#else
    for (int i = 0; i < 4; ++i) r.f32[i] = acc.f32[i] - a.f32[i] * b.f32[i];
#endif
    return r;
}

/** AArch64 `FADDP Vd.4S, Vn.4S, Vm.4S`: pairwise float add across two 128-bit vectors. */
static inline Va64Vec128 va64_simd_faddp_f32(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    float32x4_t va = vld1q_f32(a.f32);
    float32x4_t vb = vld1q_f32(b.f32);
    float32x2_t lo = vpadd_f32(vget_low_f32(va), vget_high_f32(va));
    float32x2_t hi = vpadd_f32(vget_low_f32(vb), vget_high_f32(vb));
    vst1q_f32(r.f32, vcombine_f32(lo, hi));
#else
    r.f32[0] = a.f32[0] + a.f32[1];
    r.f32[1] = a.f32[2] + a.f32[3];
    r.f32[2] = b.f32[0] + b.f32[1];
    r.f32[3] = b.f32[2] + b.f32[3];
#endif
    return r;
}

/** AArch64 `FMAXV Sd, Vn.4S` / `FMINV Sd, Vn.4S` / `ADDV` horizontal reductions. */
static inline float va64_simd_fmaxv_f32(Va64Vec128 a) {
#if VA64_HAS_NEON
    float32x4_t va = vld1q_f32(a.f32);
    float32x2_t m = vpmax_f32(vget_low_f32(va), vget_high_f32(va));
    m = vpmax_f32(m, m);
    return vget_lane_f32(m, 0);
#else
    float m0 = (a.f32[0] > a.f32[1]) ? a.f32[0] : a.f32[1];
    float m1 = (a.f32[2] > a.f32[3]) ? a.f32[2] : a.f32[3];
    return (m0 > m1) ? m0 : m1;
#endif
}

static inline float va64_simd_fminv_f32(Va64Vec128 a) {
#if VA64_HAS_NEON
    float32x4_t va = vld1q_f32(a.f32);
    float32x2_t m = vpmin_f32(vget_low_f32(va), vget_high_f32(va));
    m = vpmin_f32(m, m);
    return vget_lane_f32(m, 0);
#else
    float m0 = (a.f32[0] < a.f32[1]) ? a.f32[0] : a.f32[1];
    float m1 = (a.f32[2] < a.f32[3]) ? a.f32[2] : a.f32[3];
    return (m0 < m1) ? m0 : m1;
#endif
}

static inline uint32_t va64_simd_addv_u32(Va64Vec128 a) {
    return a.u32[0] + a.u32[1] + a.u32[2] + a.u32[3];
}

/** AArch64 `TBL Vd.16B, {Vn.16B}, Vm.16B`: 16-byte lookup (out-of-range >=16 yields 0). */
static inline Va64Vec128 va64_simd_tbl1(Va64Vec128 tbl, Va64Vec128 idx) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    uint8x8x2_t t;
    t.val[0] = vld1_u8(tbl.u8);
    t.val[1] = vld1_u8(tbl.u8 + 8);
    uint8x16_t vi = vld1q_u8(idx.u8);
    vst1q_u8(r.u8, vcombine_u8(vtbl2_u8(t, vget_low_u8(vi)), vtbl2_u8(t, vget_high_u8(vi))));
#else
    for (int i = 0; i < 16; ++i) r.u8[i] = (idx.u8[i] < 16u) ? tbl.u8[idx.u8[i]] : 0u;
#endif
    return r;
}

/** AArch64 `TBL Vd.16B, {Vn.16B, Vn+1.16B}, Vm.16B`: 32-byte lookup (out-of-range >=32 yields 0). */
static inline Va64Vec128 va64_simd_tbl2(Va64Vec128 t0, Va64Vec128 t1, Va64Vec128 idx) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    uint8x8x4_t t;
    t.val[0] = vld1_u8(t0.u8);
    t.val[1] = vld1_u8(t0.u8 + 8);
    t.val[2] = vld1_u8(t1.u8);
    t.val[3] = vld1_u8(t1.u8 + 8);
    uint8x16_t vi = vld1q_u8(idx.u8);
    vst1q_u8(r.u8, vcombine_u8(vtbl4_u8(t, vget_low_u8(vi)), vtbl4_u8(t, vget_high_u8(vi))));
#else
    for (int i = 0; i < 16; ++i) {
        uint8_t k = idx.u8[i];
        r.u8[i] = (k < 16u) ? t0.u8[k] : ((k < 32u) ? t1.u8[k - 16u] : 0u);
    }
#endif
    return r;
}

/** AArch64 `BSL` (bitwise select) and `CNT` (byte popcount). */
static inline Va64Vec128 va64_simd_bsl(Va64Vec128 mask, Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u8(r.u8, vbslq_u8(vld1q_u8(mask.u8), vld1q_u8(a.u8), vld1q_u8(b.u8)));
#else
    r.u64[0] = (a.u64[0] & mask.u64[0]) | (b.u64[0] & ~mask.u64[0]);
    r.u64[1] = (a.u64[1] & mask.u64[1]) | (b.u64[1] & ~mask.u64[1]);
#endif
    return r;
}

static inline Va64Vec128 va64_simd_cnt(Va64Vec128 a) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u8(r.u8, vcntq_u8(vld1q_u8(a.u8)));
#else
    for (int i = 0; i < 16; ++i) {
        uint8_t x = a.u8[i], c = 0u;
        while (x) { c = (uint8_t)(c + (x & 1u)); x >>= 1; }
        r.u8[i] = c;
    }
#endif
    return r;
}

/** AArch64 2-wide FP64 SIMD helpers (ARMv7 NEON lacks FP64; uses Cortex-A9 VFPv3-D32 double lanes). */
static inline Va64Vec128 va64_simd_fadd_f64(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
    r.f64[0] = a.f64[0] + b.f64[0];
    r.f64[1] = a.f64[1] + b.f64[1];
    return r;
}

static inline Va64Vec128 va64_simd_fmul_f64(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
    r.f64[0] = a.f64[0] * b.f64[0];
    r.f64[1] = a.f64[1] * b.f64[1];
    return r;
}

static inline Va64Vec128 va64_simd_fmla_f64(Va64Vec128 acc, Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
    r.f64[0] = acc.f64[0] + a.f64[0] * b.f64[0];
    r.f64[1] = acc.f64[1] + a.f64[1] * b.f64[1];
    return r;
}

#ifdef __cplusplus
}
#endif

#endif /* VITAA64_SIMD_H */
