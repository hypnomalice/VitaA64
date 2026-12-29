/* SPDX-License-Identifier: MIT */
#ifndef VITAA64_CPU_H
#define VITAA64_CPU_H

#include "vitaa64_types.h"
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Evaluate AArch64 condition code `cond` against `nzcv` (bits [31:28]). */
static inline bool va64_cond_holds(uint32_t nzcv, uint32_t cond) {
    bool n = (nzcv & VA64_FLAG_N) != 0u;
    bool z = (nzcv & VA64_FLAG_Z) != 0u;
    bool c = (nzcv & VA64_FLAG_C) != 0u;
    bool v = (nzcv & VA64_FLAG_V) != 0u;
    bool res = false;
    switch (cond & 0xEu) {
    case 0x0u: res = z; break;               /* EQ / NE */
    case 0x2u: res = c; break;               /* CS / CC */
    case 0x4u: res = n; break;               /* MI / PL */
    case 0x6u: res = v; break;               /* VS / VC */
    case 0x8u: res = c && !z; break;         /* HI / LS */
    case 0xAu: res = (n == v); break;        /* GE / LT */
    case 0xCu: res = !z && (n == v); break;  /* GT / LE */
    default:   res = true; break;            /* AL / NV */
    }
    return ((cond & 1u) != 0u && (cond & 0xEu) != 0xEu) ? !res : res;
}

/** AArch64 `ADDS Xd, Xn, Xm`: 64-bit add setting exact N, Z, C, V flags. */
static inline uint64_t va64_adds64(uint64_t a, uint64_t b, uint32_t *nzcv) {
#if defined(__arm__) && !defined(__aarch64__)
    if (!nzcv) return a + b;
    uint32_t a_lo = (uint32_t)a, a_hi = (uint32_t)(a >> 32);
    uint32_t b_lo = (uint32_t)b, b_hi = (uint32_t)(b >> 32);
    uint32_t r_lo, r_hi, apsr;
    __asm__("adds %0, %3, %5\n\t"
            "adcs %1, %4, %6\n\t"
            "mrs  %2, apsr"
            : "=&r"(r_lo), "=r"(r_hi), "=r"(apsr)
            : "r"(a_lo), "r"(a_hi), "r"(b_lo), "r"(b_hi)
            : "cc");
    uint32_t f = apsr & 0xF0000000u;
    if (r_lo != 0u) f &= ~VA64_FLAG_Z;
    *nzcv = f;
    return ((uint64_t)r_hi << 32) | (uint64_t)r_lo;
#else
    uint64_t r = a + b;
    uint32_t f = 0u;
    if (r >> 63) f |= VA64_FLAG_N;
    if (r == 0u) f |= VA64_FLAG_Z;
    if (r < a)   f |= VA64_FLAG_C;
    if (((~(a ^ b)) & (a ^ r)) >> 63) f |= VA64_FLAG_V;
    if (nzcv) *nzcv = f;
    return r;
#endif
}

/** AArch64 `SUBS Xd, Xn, Xm` / `CMP Xn, Xm`: 64-bit subtract setting exact N, Z, C (not-borrow), V. */
static inline uint64_t va64_subs64(uint64_t a, uint64_t b, uint32_t *nzcv) {
#if defined(__arm__) && !defined(__aarch64__)
    if (!nzcv) return a - b;
    uint32_t a_lo = (uint32_t)a, a_hi = (uint32_t)(a >> 32);
    uint32_t b_lo = (uint32_t)b, b_hi = (uint32_t)(b >> 32);
    uint32_t r_lo, r_hi, apsr;
    __asm__("subs %0, %3, %5\n\t"
            "sbcs %1, %4, %6\n\t"
            "mrs  %2, apsr"
            : "=&r"(r_lo), "=r"(r_hi), "=r"(apsr)
            : "r"(a_lo), "r"(a_hi), "r"(b_lo), "r"(b_hi)
            : "cc");
    uint32_t f = apsr & 0xF0000000u;
    if (r_lo != 0u) f &= ~VA64_FLAG_Z;
    *nzcv = f;
    return ((uint64_t)r_hi << 32) | (uint64_t)r_lo;
#else
    uint64_t r = a - b;
    uint32_t f = 0u;
    if (r >> 63) f |= VA64_FLAG_N;
    if (r == 0u) f |= VA64_FLAG_Z;
    if (a >= b)  f |= VA64_FLAG_C; /* ARM carry = NOT borrow */
    if (((a ^ b) & (a ^ r)) >> 63) f |= VA64_FLAG_V;
    if (nzcv) *nzcv = f;
    return r;
#endif
}

/** AArch64 `ADDS Wd, Wn, Wm`: 32-bit add setting exact N, Z, C, V flags. */
static inline uint32_t va64_adds32(uint32_t a, uint32_t b, uint32_t *nzcv) {
#if defined(__arm__) && !defined(__aarch64__)
    if (!nzcv) return a + b;
    uint32_t r, apsr;
    __asm__("adds %0, %2, %3\n\t"
            "mrs  %1, apsr"
            : "=r"(r), "=r"(apsr)
            : "r"(a), "r"(b)
            : "cc");
    *nzcv = apsr & 0xF0000000u;
    return r;
#else
    uint32_t r = a + b;
    uint32_t f = 0u;
    if (r >> 31) f |= VA64_FLAG_N;
    if (r == 0u) f |= VA64_FLAG_Z;
    if (r < a)   f |= VA64_FLAG_C;
    if (((~(a ^ b)) & (a ^ r)) >> 31) f |= VA64_FLAG_V;
    if (nzcv) *nzcv = f;
    return r;
#endif
}

/** AArch64 `SUBS Wd, Wn, Wm` / `CMP Wn, Wm`: 32-bit subtract setting exact N, Z, C, V flags. */
static inline uint32_t va64_subs32(uint32_t a, uint32_t b, uint32_t *nzcv) {
#if defined(__arm__) && !defined(__aarch64__)
    if (!nzcv) return a - b;
    uint32_t r, apsr;
    __asm__("subs %0, %2, %3\n\t"
            "mrs  %1, apsr"
            : "=r"(r), "=r"(apsr)
            : "r"(a), "r"(b)
            : "cc");
    *nzcv = apsr & 0xF0000000u;
    return r;
#else
    uint32_t r = a - b;
    uint32_t f = 0u;
    if (r >> 31) f |= VA64_FLAG_N;
    if (r == 0u) f |= VA64_FLAG_Z;
    if (a >= b)  f |= VA64_FLAG_C;
    if (((a ^ b) & (a ^ r)) >> 31) f |= VA64_FLAG_V;
    if (nzcv) *nzcv = f;
    return r;
#endif
}

/** AArch64 `ROR` / `EXTR` 64-bit helpers. */
static inline uint64_t va64_adcs64(uint64_t a, uint64_t b, uint32_t *nzcv) {
    uint64_t cin = (nzcv && (*nzcv & VA64_FLAG_C)) ? 1ull : 0ull;
    uint64_t s1 = a + b;
    uint64_t r  = s1 + cin;
    uint32_t f = 0u;
    if (r >> 63) f |= VA64_FLAG_N;
    if (r == 0u) f |= VA64_FLAG_Z;
    if (s1 < a || r < s1) f |= VA64_FLAG_C;
    if (((~(a ^ b)) & (a ^ r)) >> 63) f |= VA64_FLAG_V;
    if (nzcv) *nzcv = f;
    return r;
}

static inline uint64_t va64_sbcs64(uint64_t a, uint64_t b, uint32_t *nzcv) {
    return va64_adcs64(a, ~b, nzcv);
}

static inline uint32_t va64_adcs32(uint32_t a, uint32_t b, uint32_t *nzcv) {
    uint32_t cin = (nzcv && (*nzcv & VA64_FLAG_C)) ? 1u : 0u;
    uint32_t s1 = a + b;
    uint32_t r  = s1 + cin;
    uint32_t f = 0u;
    if (r >> 31) f |= VA64_FLAG_N;
    if (r == 0u) f |= VA64_FLAG_Z;
    if (s1 < a || r < s1) f |= VA64_FLAG_C;
    if (((~(a ^ b)) & (a ^ r)) >> 31) f |= VA64_FLAG_V;
    if (nzcv) *nzcv = f;
    return r;
}

static inline uint32_t va64_sbcs32(uint32_t a, uint32_t b, uint32_t *nzcv) {
    return va64_adcs32(a, ~b, nzcv);
}
static inline uint64_t va64_ror64(uint64_t v, uint32_t s) {
    s &= 63u;
    return (s == 0u) ? v : ((v >> s) | (v << (64u - s)));
}

static inline uint64_t va64_extr64(uint64_t hi, uint64_t lo, uint32_t lsb) {
    lsb &= 63u;
    return (lsb == 0u) ? lo : ((lo >> lsb) | (hi << (64u - lsb)));
}

/** AArch64 `UBFX` (unsigned bitfield extract) and `SBFX` (signed bitfield extract). */
static inline uint64_t va64_ubfx64(uint64_t src, uint32_t lsb, uint32_t width) {
    if (width == 0u || width >= 64u) return (lsb == 0u) ? src : (src >> (lsb & 63u));
    uint64_t mask = (1ull << width) - 1ull;
    return (src >> (lsb & 63u)) & mask;
}

static inline uint64_t va64_sbfx64(uint64_t src, uint32_t lsb, uint32_t width) {
    lsb &= 63u;
    if (width == 0u) return 0ull;
    if (width >= 64u || (width + lsb) >= 64u) {
        return (uint64_t)((int64_t)src >> lsb);
    }
    uint64_t val = va64_ubfx64(src, lsb, width);
    uint64_t sign_bit = 1ull << (width - 1u);
    return (val ^ sign_bit) - sign_bit;
}

/** AArch64 `BFI` (bitfield insert `width` low bits of `src` into `dst` at `lsb`). */
static inline uint64_t va64_bfi64(uint64_t dst, uint64_t src, uint32_t lsb, uint32_t width) {
    if (width == 0u) return dst;
    if (width >= 64u) return src;
    uint64_t mask = ((1ull << width) - 1ull) << (lsb & 63u);
    return (dst & ~mask) | ((src << (lsb & 63u)) & mask);
}

/** AArch64 `UMULH` / `SMULH`: upper 64 bits of 64x64 -> 128-bit product (portable on 32-bit ARMv7). */
static inline uint64_t va64_umulh(uint64_t a, uint64_t b) {
    uint64_t a_lo = (uint32_t)a, a_hi = a >> 32;
    uint64_t b_lo = (uint32_t)b, b_hi = b >> 32;
    uint64_t p0 = a_lo * b_lo;
    uint64_t p1 = a_lo * b_hi;
    uint64_t p2 = a_hi * b_lo;
    uint64_t p3 = a_hi * b_hi;
    uint64_t mid = (p0 >> 32) + (uint32_t)p1 + (uint32_t)p2;
    return p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
}

static inline int64_t va64_smulh(int64_t a, int64_t b) {
    uint64_t hi = va64_umulh((uint64_t)a, (uint64_t)b);
    if (a < 0) hi -= (uint64_t)b;
    if (b < 0) hi -= (uint64_t)a;
    return (int64_t)hi;
}

/** AArch64 `SDIV` (never traps on divide-by-zero or INT_MIN / -1). */
static inline uint32_t va64_sdiv32(uint32_t a, uint32_t b) {
    int32_t sa = (int32_t)a, sb = (int32_t)b;
    if (sb == 0) return 0u;
    if (sa == INT32_MIN && sb == -1) return (uint32_t)INT32_MIN;
    return (uint32_t)(sa / sb);
}

static inline uint64_t va64_sdiv64(uint64_t a, uint64_t b) {
    int64_t sa = (int64_t)a, sb = (int64_t)b;
    if (sb == 0) return 0ull;
    if (sa == INT64_MIN && sb == -1) return (uint64_t)INT64_MIN;
    return (uint64_t)(sa / sb);
}

/** AArch64 `CLZ`, `CLS`, `RBIT`, `REV64`, `REV32`, `REV16`. */
static inline uint32_t va64_clz32(uint32_t v) {
    if (v == 0u) return 32u;
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_clz(v);
#else
    uint32_t n = 0u;
    while ((v & (1u << 31)) == 0u) { v <<= 1; n++; }
    return n;
#endif
}

static inline uint64_t va64_clz64(uint64_t v) {
    if (v == 0u) return 64u;
#if defined(__GNUC__) || defined(__clang__)
    return (uint64_t)__builtin_clzll(v);
#else
    uint64_t n = 0u;
    while ((v & (1ull << 63)) == 0u) { v <<= 1; n++; }
    return n;
#endif
}

static inline uint32_t va64_cls32(uint32_t v) {
    uint32_t x = v ^ (uint32_t)((int32_t)v >> 31);
    return va64_clz32((x << 1) | 1u);
}

static inline uint64_t va64_cls64(uint64_t v) {
    uint64_t x = v ^ (uint64_t)((int64_t)v >> 63);
    return va64_clz64((x << 1) | 1ull);
}

static inline uint64_t va64_rev64(uint64_t v) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_bswap64(v);
#else
    return ((v & 0x00000000000000FFull) << 56) | ((v & 0x000000000000FF00ull) << 40) |
           ((v & 0x0000000000FF0000ull) << 24) | ((v & 0x00000000FF000000ull) <<  8) |
           ((v & 0x000000FF00000000ull) >>  8) | ((v & 0x0000FF0000000000ull) >> 24) |
           ((v & 0x00FF000000000000ull) >> 40) | ((v & 0xFF00000000000000ull) >> 56);
#endif
}

static inline uint32_t va64_rbit32(uint32_t v) {
#if defined(__arm__) && (defined(__ARM_ARCH_7A__) || defined(__ARM_ARCH_7__) || defined(__vita__))
    uint32_t r;
    __asm__("rbit %0, %1" : "=r"(r) : "r"(v));
    return r;
#else
    v = ((v >> 1) & 0x55555555u) | ((v & 0x55555555u) << 1);
    v = ((v >> 2) & 0x33333333u) | ((v & 0x33333333u) << 2);
    v = ((v >> 4) & 0x0F0F0F0Fu) | ((v & 0x0F0F0F0Fu) << 4);
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_bswap32(v);
#else
    return ((v & 0x000000FFu) << 24) | ((v & 0x0000FF00u) << 8) |
           ((v & 0x00FF0000u) >> 8)  | ((v & 0xFF000000u) >> 24);
#endif
#endif
}

static inline uint64_t va64_rbit64(uint64_t v) {
#if defined(__arm__) && (defined(__ARM_ARCH_7A__) || defined(__ARM_ARCH_7__) || defined(__vita__))
    uint32_t lo = va64_rbit32((uint32_t)(v >> 32));
    uint32_t hi = va64_rbit32((uint32_t)v);
    return ((uint64_t)hi << 32) | (uint64_t)lo;
#else
    v = ((v >> 1)  & 0x5555555555555555ull) | ((v & 0x5555555555555555ull) << 1);
    v = ((v >> 2)  & 0x3333333333333333ull) | ((v & 0x3333333333333333ull) << 2);
    v = ((v >> 4)  & 0x0F0F0F0F0F0F0F0Full) | ((v & 0x0F0F0F0F0F0F0F0Full) << 4);
    return va64_rev64(v);
#endif
}

static inline uint64_t va64_rev16_64(uint64_t v) {
    return ((v & 0x00FF00FF00FF00FFull) << 8) | ((v & 0xFF00FF00FF00FF00ull) >> 8);
}

static inline uint64_t va64_rev32_64(uint64_t v) {
#if defined(__GNUC__) || defined(__clang__)
    uint32_t lo = __builtin_bswap32((uint32_t)v);
    uint32_t hi = __builtin_bswap32((uint32_t)(v >> 32));
    return ((uint64_t)hi << 32) | (uint64_t)lo;
#else
    uint64_t lo = (uint32_t)v;
    uint64_t hi = v >> 32;
    lo = ((lo & 0x000000FFu) << 24) | ((lo & 0x0000FF00u) << 8) |
         ((lo & 0x00FF0000u) >> 8)  | ((lo & 0xFF000000u) >> 24);
    hi = ((hi & 0x000000FFu) << 24) | ((hi & 0x0000FF00u) << 8) |
         ((hi & 0x00FF0000u) >> 8)  | ((hi & 0xFF000000u) >> 24);
    return (hi << 32) | lo;
#endif
}

/** Saturating AArch64 FP -> Integer conversions (NaN -> 0, clamps out-of-range without C11 UB). */
static inline int32_t va64_fcvt_s32_f32(float v) {
    if (v != v) return 0;
    if (v >= 2147483648.0f) return INT32_MAX;
    if (v <= -2147483648.0f) return INT32_MIN;
    return (int32_t)v;
}

static inline uint32_t va64_fcvt_u32_f32(float v) {
    if (!(v > 0.0f)) return 0u;
    if (v >= 4294967296.0f) return UINT32_MAX;
    return (uint32_t)v;
}

static inline int64_t va64_fcvt_s64_f32(float v) {
    if (v != v) return 0;
    if (v >= 9223372036854775808.0f) return INT64_MAX;
    if (v <= -9223372036854775808.0f) return INT64_MIN;
    return (int64_t)v;
}

static inline uint64_t va64_fcvt_u64_f32(float v) {
    if (!(v > 0.0f)) return 0ull;
    if (v >= 18446744073709551616.0f) return UINT64_MAX;
    return (uint64_t)v;
}

static inline int32_t va64_fcvt_s32_f64(double v) {
    if (v != v) return 0;
    if (v >= 2147483648.0) return INT32_MAX;
    if (v <= -2147483648.0) return INT32_MIN;
    return (int32_t)v;
}

static inline uint32_t va64_fcvt_u32_f64(double v) {
    if (!(v > 0.0)) return 0u;
    if (v >= 4294967296.0) return UINT32_MAX;
    return (uint32_t)v;
}

static inline int64_t va64_fcvt_s64_f64(double v) {
    if (v != v) return 0;
    if (v >= 9223372036854775808.0) return INT64_MAX;
    if (v <= -9223372036854775808.0) return INT64_MIN;
    return (int64_t)v;
}

static inline uint64_t va64_fcvt_u64_f64(double v) {
    if (!(v > 0.0)) return 0ull;
    if (v >= 18446744073709551616.0) return UINT64_MAX;
    return (uint64_t)v;
}

/** Monotonic guest counter backing AArch64 `MRS Xt, CNTVCT_EL0` (microseconds). */
uint64_t va64_cntvct(void);

/** AArch64 `FCMP` / `FCMPE` exact NZCV flag generation (NaN -> C|V, EQ -> Z|C, LT -> N, GT -> C). */
static inline uint32_t va64_fcmp_f32(float a, float b) {
    if (a != a || b != b) return VA64_FLAG_C | VA64_FLAG_V;
    if (a == b) return VA64_FLAG_Z | VA64_FLAG_C;
    return (a < b) ? VA64_FLAG_N : VA64_FLAG_C;
}

static inline uint32_t va64_fcmp_f64(double a, double b) {
    if (a != a || b != b) return VA64_FLAG_C | VA64_FLAG_V;
    if (a == b) return VA64_FLAG_Z | VA64_FLAG_C;
    return (a < b) ? VA64_FLAG_N : VA64_FLAG_C;
}

/** ARMv8.1 LSE atomic helpers mapped to GCC builtins (Cortex-A9 ldrexd/strexd). */
static inline uint64_t va64_atomic_cas64(uint64_t *addr, uint64_t expected, uint64_t desired) {
    uint64_t prev = expected;
    __atomic_compare_exchange_n(addr, &prev, desired, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
    return prev;
}

static inline uint64_t va64_atomic_ldadd64(uint64_t *addr, uint64_t delta) {
    return __atomic_fetch_add(addr, delta, __ATOMIC_ACQ_REL);
}

#ifdef __cplusplus
}
#endif

#endif /* VITAA64_CPU_H */
