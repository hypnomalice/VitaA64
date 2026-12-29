/* SPDX-License-Identifier: MIT */
#ifndef VITAA64_SIMD_H
#define VITAA64_SIMD_H

#include "vitaa64_cpu.h"
#include "vitaa64_types.h"
#include <math.h>
#include <string.h>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define VA64_HAS_NEON 1
#else
#define VA64_HAS_NEON 0
#endif

#ifndef VA64_FORCEINLINE
#if defined(__GNUC__) || defined(__clang__)
#define VA64_FORCEINLINE static inline __attribute__((always_inline))
#else
#define VA64_FORCEINLINE static inline
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

/** Zero-extend scalar F32 into Vd[0] in the NEON/VFP domain (avoids ARM->VFP store-forwarding stall). */
VA64_FORCEINLINE void va64_vset_f32(Va64Vec128 *v, float val) {
#if VA64_HAS_NEON
    float32x4_t z = vdupq_n_f32(0.0f);
    vst1q_f32(v->f32, vsetq_lane_f32(val, z, 0));
#else
    v->f32[0] = val;
    v->u32[1] = 0u;
    v->u64[1] = 0ull;
#endif
}

/** Zero-extend scalar F64 into Vd.D[0] in the NEON/VFP domain (avoids ARM->VFP store-forwarding stall). */
VA64_FORCEINLINE void va64_vset_f64(Va64Vec128 *v, double val) {
#if VA64_HAS_NEON
    v->f64[0] = val;
    vst1_u64(&v->u64[1], vdup_n_u64(0ull));
#else
    v->f64[0] = val;
    v->u64[1] = 0ull;
#endif
}

/** AArch64 `FADD / FSUB / FMUL Vd.4S, Vn.4S, Vm.4S` (ARMv7 NEON). */
VA64_FORCEINLINE Va64Vec128 va64_simd_fadd_f32(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_f32(r.f32, vaddq_f32(vld1q_f32(a.f32), vld1q_f32(b.f32)));
#else
    for (int i = 0; i < 4; ++i) r.f32[i] = a.f32[i] + b.f32[i];
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_fsub_f32(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_f32(r.f32, vsubq_f32(vld1q_f32(a.f32), vld1q_f32(b.f32)));
#else
    for (int i = 0; i < 4; ++i) r.f32[i] = a.f32[i] - b.f32[i];
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_fmul_f32(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_f32(r.f32, vmulq_f32(vld1q_f32(a.f32), vld1q_f32(b.f32)));
#else
    for (int i = 0; i < 4; ++i) r.f32[i] = a.f32[i] * b.f32[i];
#endif
    return r;
}

/** AArch64 `FMLA Vd.4S, Vn.4S, Vm.4S`: `acc + a * b` (ARMv7 NEON `vmlaq_f32`). */
VA64_FORCEINLINE Va64Vec128 va64_simd_fmla_f32(Va64Vec128 acc, Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_f32(r.f32, vmlaq_f32(vld1q_f32(acc.f32), vld1q_f32(a.f32), vld1q_f32(b.f32)));
#else
    for (int i = 0; i < 4; ++i) r.f32[i] = acc.f32[i] + a.f32[i] * b.f32[i];
#endif
    return r;
}

/** AArch64 `FMLS Vd.4S, Vn.4S, Vm.4S`: `acc - a * b` (ARMv7 NEON `vmlsq_f32`). */
VA64_FORCEINLINE Va64Vec128 va64_simd_fmls_f32(Va64Vec128 acc, Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_f32(r.f32, vmlsq_f32(vld1q_f32(acc.f32), vld1q_f32(a.f32), vld1q_f32(b.f32)));
#else
    for (int i = 0; i < 4; ++i) r.f32[i] = acc.f32[i] - a.f32[i] * b.f32[i];
#endif
    return r;
}

/** AArch64 `FADDP Vd.4S, Vn.4S, Vm.4S`: pairwise float add across two 128-bit vectors. */
VA64_FORCEINLINE Va64Vec128 va64_simd_faddp_f32(Va64Vec128 a, Va64Vec128 b) {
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
VA64_FORCEINLINE float va64_simd_fmaxv_f32(Va64Vec128 a) {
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

VA64_FORCEINLINE float va64_simd_fminv_f32(Va64Vec128 a) {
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

VA64_FORCEINLINE uint32_t va64_simd_addv_u32(Va64Vec128 a) {
    return a.u32[0] + a.u32[1] + a.u32[2] + a.u32[3];
}

/** AArch64 `TBL Vd.16B, {Vn.16B}, Vm.16B`: 16-byte lookup (out-of-range >=16 yields 0). */
VA64_FORCEINLINE Va64Vec128 va64_simd_tbl1(Va64Vec128 tbl, Va64Vec128 idx) {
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
VA64_FORCEINLINE Va64Vec128 va64_simd_tbl2(Va64Vec128 t0, Va64Vec128 t1, Va64Vec128 idx) {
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
VA64_FORCEINLINE Va64Vec128 va64_simd_bsl(Va64Vec128 mask, Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u8(r.u8, vbslq_u8(vld1q_u8(mask.u8), vld1q_u8(a.u8), vld1q_u8(b.u8)));
#else
    r.u64[0] = (a.u64[0] & mask.u64[0]) | (b.u64[0] & ~mask.u64[0]);
    r.u64[1] = (a.u64[1] & mask.u64[1]) | (b.u64[1] & ~mask.u64[1]);
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_cnt(Va64Vec128 a) {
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
VA64_FORCEINLINE Va64Vec128 va64_simd_fadd_f64(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
    r.f64[0] = a.f64[0] + b.f64[0];
    r.f64[1] = a.f64[1] + b.f64[1];
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_fmul_f64(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
    r.f64[0] = a.f64[0] * b.f64[0];
    r.f64[1] = a.f64[1] * b.f64[1];
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_fmla_f64(Va64Vec128 acc, Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
    r.f64[0] = acc.f64[0] + a.f64[0] * b.f64[0];
    r.f64[1] = acc.f64[1] + a.f64[1] * b.f64[1];
    return r;
}

/* ============================================================================
 * Additional ARMv7 NEON helpers (eliminate scalar loops in lifted code)
 * ============================================================================ */

VA64_FORCEINLINE Va64Vec128 va64_simd_fabs_f32(Va64Vec128 a) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_f32(r.f32, vabsq_f32(vld1q_f32(a.f32)));
#else
    for (int i = 0; i < 4; ++i) r.f32[i] = fabsf(a.f32[i]);
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_fneg_f32(Va64Vec128 a) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_f32(r.f32, vnegq_f32(vld1q_f32(a.f32)));
#else
    for (int i = 0; i < 4; ++i) r.f32[i] = -a.f32[i];
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_fmax_f32(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_f32(r.f32, vmaxq_f32(vld1q_f32(a.f32), vld1q_f32(b.f32)));
#else
    for (int i = 0; i < 4; ++i) r.f32[i] = (a.f32[i] > b.f32[i]) ? a.f32[i] : b.f32[i];
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_fmin_f32(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_f32(r.f32, vminq_f32(vld1q_f32(a.f32), vld1q_f32(b.f32)));
#else
    for (int i = 0; i < 4; ++i) r.f32[i] = (a.f32[i] < b.f32[i]) ? a.f32[i] : b.f32[i];
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_fcmeq_f32(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u32(r.u32, vceqq_f32(vld1q_f32(a.f32), vld1q_f32(b.f32)));
#else
    for (int i = 0; i < 4; ++i) r.u32[i] = (a.f32[i] == b.f32[i]) ? 0xFFFFFFFFu : 0u;
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_fcmge_f32(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u32(r.u32, vcgeq_f32(vld1q_f32(a.f32), vld1q_f32(b.f32)));
#else
    for (int i = 0; i < 4; ++i) r.u32[i] = (a.f32[i] >= b.f32[i]) ? 0xFFFFFFFFu : 0u;
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_fcmgt_f32(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u32(r.u32, vcgtq_f32(vld1q_f32(a.f32), vld1q_f32(b.f32)));
#else
    for (int i = 0; i < 4; ++i) r.u32[i] = (a.f32[i] > b.f32[i]) ? 0xFFFFFFFFu : 0u;
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_scvtf_f32(Va64Vec128 a) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_f32(r.f32, vcvtq_f32_s32(vld1q_s32(a.s32)));
#else
    for (int i = 0; i < 4; ++i) r.f32[i] = (float)a.s32[i];
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_ucvtf_f32(Va64Vec128 a) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_f32(r.f32, vcvtq_f32_u32(vld1q_u32(a.u32)));
#else
    for (int i = 0; i < 4; ++i) r.f32[i] = (float)a.u32[i];
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_fcvtzs_f32(Va64Vec128 a) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_s32(r.s32, vcvtq_s32_f32(vld1q_f32(a.f32)));
#else
    for (int i = 0; i < 4; ++i) r.s32[i] = va64_fcvt_s32_f32(a.f32[i]);
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_fcvtzu_f32(Va64Vec128 a) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u32(r.u32, vcvtq_u32_f32(vld1q_f32(a.f32)));
#else
    for (int i = 0; i < 4; ++i) r.u32[i] = va64_fcvt_u32_f32(a.f32[i]);
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_fmul_n_f32(Va64Vec128 a, float s) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_f32(r.f32, vmulq_n_f32(vld1q_f32(a.f32), s));
#else
    for (int i = 0; i < 4; ++i) r.f32[i] = a.f32[i] * s;
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_fmla_n_f32(Va64Vec128 acc, Va64Vec128 a, float s) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_f32(r.f32, vmlaq_n_f32(vld1q_f32(acc.f32), vld1q_f32(a.f32), s));
#else
    for (int i = 0; i < 4; ++i) r.f32[i] = acc.f32[i] + a.f32[i] * s;
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_fmls_n_f32(Va64Vec128 acc, Va64Vec128 a, float s) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_f32(r.f32, vmlsq_n_f32(vld1q_f32(acc.f32), vld1q_f32(a.f32), s));
#else
    for (int i = 0; i < 4; ++i) r.f32[i] = acc.f32[i] - a.f32[i] * s;
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_dup_u8(uint8_t v) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u8(r.u8, vdupq_n_u8(v));
#else
    memset(r.u8, v, 16u);
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_dup_u16(uint16_t v) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u16(r.u16, vdupq_n_u16(v));
#else
    for (int i = 0; i < 8; ++i) r.u16[i] = v;
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_dup_u32(uint32_t v) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u32(r.u32, vdupq_n_u32(v));
#else
    for (int i = 0; i < 4; ++i) r.u32[i] = v;
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_dup_u64(uint64_t v) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u64(r.u64, vdupq_n_u64(v));
#else
    r.u64[0] = v;
    r.u64[1] = v;
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_add_u8(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u8(r.u8, vaddq_u8(vld1q_u8(a.u8), vld1q_u8(b.u8)));
#else
    for (int i = 0; i < 16; ++i) r.u8[i] = (uint8_t)(a.u8[i] + b.u8[i]);
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_add_u16(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u16(r.u16, vaddq_u16(vld1q_u16(a.u16), vld1q_u16(b.u16)));
#else
    for (int i = 0; i < 8; ++i) r.u16[i] = (uint16_t)(a.u16[i] + b.u16[i]);
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_add_u32(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u32(r.u32, vaddq_u32(vld1q_u32(a.u32), vld1q_u32(b.u32)));
#else
    for (int i = 0; i < 4; ++i) r.u32[i] = a.u32[i] + b.u32[i];
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_add_u64(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u64(r.u64, vaddq_u64(vld1q_u64(a.u64), vld1q_u64(b.u64)));
#else
    r.u64[0] = a.u64[0] + b.u64[0];
    r.u64[1] = a.u64[1] + b.u64[1];
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_sub_u8(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u8(r.u8, vsubq_u8(vld1q_u8(a.u8), vld1q_u8(b.u8)));
#else
    for (int i = 0; i < 16; ++i) r.u8[i] = (uint8_t)(a.u8[i] - b.u8[i]);
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_sub_u16(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u16(r.u16, vsubq_u16(vld1q_u16(a.u16), vld1q_u16(b.u16)));
#else
    for (int i = 0; i < 8; ++i) r.u16[i] = (uint16_t)(a.u16[i] - b.u16[i]);
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_sub_u32(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u32(r.u32, vsubq_u32(vld1q_u32(a.u32), vld1q_u32(b.u32)));
#else
    for (int i = 0; i < 4; ++i) r.u32[i] = a.u32[i] - b.u32[i];
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_sub_u64(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u64(r.u64, vsubq_u64(vld1q_u64(a.u64), vld1q_u64(b.u64)));
#else
    r.u64[0] = a.u64[0] - b.u64[0];
    r.u64[1] = a.u64[1] - b.u64[1];
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_mul_u8(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u8(r.u8, vmulq_u8(vld1q_u8(a.u8), vld1q_u8(b.u8)));
#else
    for (int i = 0; i < 16; ++i) r.u8[i] = (uint8_t)(a.u8[i] * b.u8[i]);
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_mul_u16(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u16(r.u16, vmulq_u16(vld1q_u16(a.u16), vld1q_u16(b.u16)));
#else
    for (int i = 0; i < 8; ++i) r.u16[i] = (uint16_t)(a.u16[i] * b.u16[i]);
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_mul_u32(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u32(r.u32, vmulq_u32(vld1q_u32(a.u32), vld1q_u32(b.u32)));
#else
    for (int i = 0; i < 4; ++i) r.u32[i] = a.u32[i] * b.u32[i];
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_abs_s8(Va64Vec128 a) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_s8(r.s8, vabsq_s8(vld1q_s8(a.s8)));
#else
    for (int i = 0; i < 16; ++i) r.u8[i] = (a.s8[i] < 0) ? (uint8_t)(0u - a.u8[i]) : a.u8[i];
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_abs_s16(Va64Vec128 a) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_s16(r.s16, vabsq_s16(vld1q_s16(a.s16)));
#else
    for (int i = 0; i < 8; ++i) r.u16[i] = (a.s16[i] < 0) ? (uint16_t)(0u - a.u16[i]) : a.u16[i];
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_abs_s32(Va64Vec128 a) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_s32(r.s32, vabsq_s32(vld1q_s32(a.s32)));
#else
    for (int i = 0; i < 4; ++i) r.u32[i] = (a.s32[i] < 0) ? (0u - a.u32[i]) : a.u32[i];
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_neg_s8(Va64Vec128 a) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_s8(r.s8, vnegq_s8(vld1q_s8(a.s8)));
#else
    for (int i = 0; i < 16; ++i) r.u8[i] = (uint8_t)(0u - a.u8[i]);
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_neg_s16(Va64Vec128 a) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_s16(r.s16, vnegq_s16(vld1q_s16(a.s16)));
#else
    for (int i = 0; i < 8; ++i) r.u16[i] = (uint16_t)(0u - a.u16[i]);
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_neg_s32(Va64Vec128 a) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_s32(r.s32, vnegq_s32(vld1q_s32(a.s32)));
#else
    for (int i = 0; i < 4; ++i) r.u32[i] = 0u - a.u32[i];
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_smax_s8(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_s8(r.s8, vmaxq_s8(vld1q_s8(a.s8), vld1q_s8(b.s8)));
#else
    for (int i = 0; i < 16; ++i) r.s8[i] = (a.s8[i] > b.s8[i]) ? a.s8[i] : b.s8[i];
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_smax_s16(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_s16(r.s16, vmaxq_s16(vld1q_s16(a.s16), vld1q_s16(b.s16)));
#else
    for (int i = 0; i < 8; ++i) r.s16[i] = (a.s16[i] > b.s16[i]) ? a.s16[i] : b.s16[i];
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_smax_s32(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_s32(r.s32, vmaxq_s32(vld1q_s32(a.s32), vld1q_s32(b.s32)));
#else
    for (int i = 0; i < 4; ++i) r.s32[i] = (a.s32[i] > b.s32[i]) ? a.s32[i] : b.s32[i];
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_smin_s8(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_s8(r.s8, vminq_s8(vld1q_s8(a.s8), vld1q_s8(b.s8)));
#else
    for (int i = 0; i < 16; ++i) r.s8[i] = (a.s8[i] < b.s8[i]) ? a.s8[i] : b.s8[i];
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_smin_s16(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_s16(r.s16, vminq_s16(vld1q_s16(a.s16), vld1q_s16(b.s16)));
#else
    for (int i = 0; i < 8; ++i) r.s16[i] = (a.s16[i] < b.s16[i]) ? a.s16[i] : b.s16[i];
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_smin_s32(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_s32(r.s32, vminq_s32(vld1q_s32(a.s32), vld1q_s32(b.s32)));
#else
    for (int i = 0; i < 4; ++i) r.s32[i] = (a.s32[i] < b.s32[i]) ? a.s32[i] : b.s32[i];
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_umax_u8(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u8(r.u8, vmaxq_u8(vld1q_u8(a.u8), vld1q_u8(b.u8)));
#else
    for (int i = 0; i < 16; ++i) r.u8[i] = (a.u8[i] > b.u8[i]) ? a.u8[i] : b.u8[i];
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_umax_u16(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u16(r.u16, vmaxq_u16(vld1q_u16(a.u16), vld1q_u16(b.u16)));
#else
    for (int i = 0; i < 8; ++i) r.u16[i] = (a.u16[i] > b.u16[i]) ? a.u16[i] : b.u16[i];
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_umax_u32(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u32(r.u32, vmaxq_u32(vld1q_u32(a.u32), vld1q_u32(b.u32)));
#else
    for (int i = 0; i < 4; ++i) r.u32[i] = (a.u32[i] > b.u32[i]) ? a.u32[i] : b.u32[i];
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_umin_u8(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u8(r.u8, vminq_u8(vld1q_u8(a.u8), vld1q_u8(b.u8)));
#else
    for (int i = 0; i < 16; ++i) r.u8[i] = (a.u8[i] < b.u8[i]) ? a.u8[i] : b.u8[i];
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_umin_u16(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u16(r.u16, vminq_u16(vld1q_u16(a.u16), vld1q_u16(b.u16)));
#else
    for (int i = 0; i < 8; ++i) r.u16[i] = (a.u16[i] < b.u16[i]) ? a.u16[i] : b.u16[i];
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_umin_u32(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u32(r.u32, vminq_u32(vld1q_u32(a.u32), vld1q_u32(b.u32)));
#else
    for (int i = 0; i < 4; ++i) r.u32[i] = (a.u32[i] < b.u32[i]) ? a.u32[i] : b.u32[i];
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_cmeq_u8(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u8(r.u8, vceqq_u8(vld1q_u8(a.u8), vld1q_u8(b.u8)));
#else
    for (int i = 0; i < 16; ++i) r.u8[i] = (a.u8[i] == b.u8[i]) ? 0xFFu : 0u;
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_cmeq_u16(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u16(r.u16, vceqq_u16(vld1q_u16(a.u16), vld1q_u16(b.u16)));
#else
    for (int i = 0; i < 8; ++i) r.u16[i] = (a.u16[i] == b.u16[i]) ? 0xFFFFu : 0u;
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_cmeq_u32(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u32(r.u32, vceqq_u32(vld1q_u32(a.u32), vld1q_u32(b.u32)));
#else
    for (int i = 0; i < 4; ++i) r.u32[i] = (a.u32[i] == b.u32[i]) ? 0xFFFFFFFFu : 0u;
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_cmgt_s8(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u8(r.u8, vcgtq_s8(vld1q_s8(a.s8), vld1q_s8(b.s8)));
#else
    for (int i = 0; i < 16; ++i) r.u8[i] = (a.s8[i] > b.s8[i]) ? 0xFFu : 0u;
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_cmgt_s16(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u16(r.u16, vcgtq_s16(vld1q_s16(a.s16), vld1q_s16(b.s16)));
#else
    for (int i = 0; i < 8; ++i) r.u16[i] = (a.s16[i] > b.s16[i]) ? 0xFFFFu : 0u;
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_cmgt_s32(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u32(r.u32, vcgtq_s32(vld1q_s32(a.s32), vld1q_s32(b.s32)));
#else
    for (int i = 0; i < 4; ++i) r.u32[i] = (a.s32[i] > b.s32[i]) ? 0xFFFFFFFFu : 0u;
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_cmge_s8(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u8(r.u8, vcgeq_s8(vld1q_s8(a.s8), vld1q_s8(b.s8)));
#else
    for (int i = 0; i < 16; ++i) r.u8[i] = (a.s8[i] >= b.s8[i]) ? 0xFFu : 0u;
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_cmge_s16(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u16(r.u16, vcgeq_s16(vld1q_s16(a.s16), vld1q_s16(b.s16)));
#else
    for (int i = 0; i < 8; ++i) r.u16[i] = (a.s16[i] >= b.s16[i]) ? 0xFFFFu : 0u;
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_cmge_s32(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u32(r.u32, vcgeq_s32(vld1q_s32(a.s32), vld1q_s32(b.s32)));
#else
    for (int i = 0; i < 4; ++i) r.u32[i] = (a.s32[i] >= b.s32[i]) ? 0xFFFFFFFFu : 0u;
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_cmhi_u8(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u8(r.u8, vcgtq_u8(vld1q_u8(a.u8), vld1q_u8(b.u8)));
#else
    for (int i = 0; i < 16; ++i) r.u8[i] = (a.u8[i] > b.u8[i]) ? 0xFFu : 0u;
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_cmhi_u16(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u16(r.u16, vcgtq_u16(vld1q_u16(a.u16), vld1q_u16(b.u16)));
#else
    for (int i = 0; i < 8; ++i) r.u16[i] = (a.u16[i] > b.u16[i]) ? 0xFFFFu : 0u;
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_cmhi_u32(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u32(r.u32, vcgtq_u32(vld1q_u32(a.u32), vld1q_u32(b.u32)));
#else
    for (int i = 0; i < 4; ++i) r.u32[i] = (a.u32[i] > b.u32[i]) ? 0xFFFFFFFFu : 0u;
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_cmhs_u8(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u8(r.u8, vcgeq_u8(vld1q_u8(a.u8), vld1q_u8(b.u8)));
#else
    for (int i = 0; i < 16; ++i) r.u8[i] = (a.u8[i] >= b.u8[i]) ? 0xFFu : 0u;
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_cmhs_u16(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u16(r.u16, vcgeq_u16(vld1q_u16(a.u16), vld1q_u16(b.u16)));
#else
    for (int i = 0; i < 8; ++i) r.u16[i] = (a.u16[i] >= b.u16[i]) ? 0xFFFFu : 0u;
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_cmhs_u32(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    vst1q_u32(r.u32, vcgeq_u32(vld1q_u32(a.u32), vld1q_u32(b.u32)));
#else
    for (int i = 0; i < 4; ++i) r.u32[i] = (a.u32[i] >= b.u32[i]) ? 0xFFFFFFFFu : 0u;
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_zip1_u32(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    uint32x4x2_t z = vzipq_u32(vld1q_u32(a.u32), vld1q_u32(b.u32));
    vst1q_u32(r.u32, z.val[0]);
#else
    r.u32[0] = a.u32[0]; r.u32[1] = b.u32[0];
    r.u32[2] = a.u32[1]; r.u32[3] = b.u32[1];
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_zip2_u32(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    uint32x4x2_t z = vzipq_u32(vld1q_u32(a.u32), vld1q_u32(b.u32));
    vst1q_u32(r.u32, z.val[1]);
#else
    r.u32[0] = a.u32[2]; r.u32[1] = b.u32[2];
    r.u32[2] = a.u32[3]; r.u32[3] = b.u32[3];
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_uzp1_u32(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    uint32x4x2_t z = vuzpq_u32(vld1q_u32(a.u32), vld1q_u32(b.u32));
    vst1q_u32(r.u32, z.val[0]);
#else
    r.u32[0] = a.u32[0]; r.u32[1] = a.u32[2];
    r.u32[2] = b.u32[0]; r.u32[3] = b.u32[2];
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_uzp2_u32(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    uint32x4x2_t z = vuzpq_u32(vld1q_u32(a.u32), vld1q_u32(b.u32));
    vst1q_u32(r.u32, z.val[1]);
#else
    r.u32[0] = a.u32[1]; r.u32[1] = a.u32[3];
    r.u32[2] = b.u32[1]; r.u32[3] = b.u32[3];
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_trn1_u32(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    uint32x4x2_t z = vtrnq_u32(vld1q_u32(a.u32), vld1q_u32(b.u32));
    vst1q_u32(r.u32, z.val[0]);
#else
    r.u32[0] = a.u32[0]; r.u32[1] = b.u32[0];
    r.u32[2] = a.u32[2]; r.u32[3] = b.u32[2];
#endif
    return r;
}

VA64_FORCEINLINE Va64Vec128 va64_simd_trn2_u32(Va64Vec128 a, Va64Vec128 b) {
    Va64Vec128 r;
#if VA64_HAS_NEON
    uint32x4x2_t z = vtrnq_u32(vld1q_u32(a.u32), vld1q_u32(b.u32));
    vst1q_u32(r.u32, z.val[1]);
#else
    r.u32[0] = a.u32[1]; r.u32[1] = b.u32[1];
    r.u32[2] = a.u32[3]; r.u32[3] = b.u32[3];
#endif
    return r;
}

#ifdef __cplusplus
}
#endif

#endif /* VITAA64_SIMD_H */
