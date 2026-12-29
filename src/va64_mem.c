/* SPDX-License-Identifier: MIT */
#include "vitaa64/vitaa64_mem.h"
#include <string.h>

/* Striped spinlocks for 128-bit LDXP/STXP pairs and unaligned/cross-boundary atomic fallbacks. */
#define VA64_PAIR128_LOCKS 64u
static volatile uint32_t g_pair128_locks[VA64_PAIR128_LOCKS];

static inline void pair128_lock(uint64_t va) {
    volatile uint32_t *lk = &g_pair128_locks[(va >> 4) & (VA64_PAIR128_LOCKS - 1u)];
    while (__atomic_test_and_set(lk, __ATOMIC_ACQUIRE)) {
    }
}

static inline void pair128_unlock(uint64_t va) {
    volatile uint32_t *lk = &g_pair128_locks[(va >> 4) & (VA64_PAIR128_LOCKS - 1u)];
    __atomic_clear(lk, __ATOMIC_RELEASE);
}

/* Bytewise fallback when an access straddles a 4 KiB page or non-4K segment boundary. */
static void mem_read_bytes(Va64CpuCtx *ctx, uint64_t va, uint8_t *dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const uint8_t *p = (const uint8_t *)va64_ctx_translate_span_fast(ctx, va + i, 1u);
        dst[i] = p ? *p : 0u;
    }
}

static void mem_write_bytes(Va64CpuCtx *ctx, uint64_t va, const uint8_t *src, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint8_t *p = (uint8_t *)va64_ctx_translate_span_fast(ctx, va + i, 1u);
        if (p) *p = src[i];
    }
}

static bool mem_any_byte_mapped(Va64CpuCtx *ctx, uint64_t va, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (va64_ctx_translate_span_fast(ctx, va + i, 1u) != NULL) return true;
    }
    return false;
}

static inline uint64_t mask_for_size(uint32_t size) {
    switch (size) {
    case 1u: return 0xFFull;
    case 2u: return 0xFFFFull;
    case 4u: return 0xFFFFFFFFull;
    default: return 0xFFFFFFFFFFFFFFFFull;
    }
}

/* ============================================================================
 * Out-of-line compact loads & stores (stack-window + per-ctx lock-free TLB,
 * cross-page & non-4K segment-end safe)
 * ============================================================================ */

uint8_t va64_mem_ld8(Va64CpuCtx *ctx, uint64_t va) {
    const uint8_t *p = (const uint8_t *)va64_ctx_translate_span_fast(ctx, va, 1u);
    return p ? *p : 0u;
}

uint16_t va64_mem_ld16(Va64CpuCtx *ctx, uint64_t va) {
    uint16_t v = 0u;
    const void *p = va64_ctx_translate_span_fast(ctx, va, 2u);
    if (__builtin_expect(p != NULL, 1)) {
        memcpy(&v, p, sizeof(v));
    } else {
        mem_read_bytes(ctx, va, (uint8_t *)&v, sizeof(v));
    }
    return v;
}

uint32_t va64_mem_ld32(Va64CpuCtx *ctx, uint64_t va) {
    uint32_t v = 0u;
    const void *p = va64_ctx_translate_span_fast(ctx, va, 4u);
    if (__builtin_expect(p != NULL, 1)) {
        memcpy(&v, p, sizeof(v));
    } else {
        mem_read_bytes(ctx, va, (uint8_t *)&v, sizeof(v));
    }
    return v;
}

uint64_t va64_mem_ld64(Va64CpuCtx *ctx, uint64_t va) {
    uint64_t v = 0ull;
    const void *p = va64_ctx_translate_span_fast(ctx, va, 8u);
    if (__builtin_expect(p != NULL, 1)) {
        memcpy(&v, p, sizeof(v));
    } else {
        mem_read_bytes(ctx, va, (uint8_t *)&v, sizeof(v));
    }
    return v;
}

int64_t va64_mem_lds8(Va64CpuCtx *ctx, uint64_t va)  { return (int64_t)(int8_t)va64_mem_ld8(ctx, va); }
int64_t va64_mem_lds16(Va64CpuCtx *ctx, uint64_t va) { return (int64_t)(int16_t)va64_mem_ld16(ctx, va); }
int64_t va64_mem_lds32(Va64CpuCtx *ctx, uint64_t va) { return (int64_t)(int32_t)va64_mem_ld32(ctx, va); }

float va64_mem_ldf32(Va64CpuCtx *ctx, uint64_t va) {
    uint32_t u = va64_mem_ld32(ctx, va);
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

double va64_mem_ldf64(Va64CpuCtx *ctx, uint64_t va) {
    uint64_t u = va64_mem_ld64(ctx, va);
    double d = 0.0;
    memcpy(&d, &u, sizeof(d));
    return d;
}

Va64Vec128 va64_mem_ld128(Va64CpuCtx *ctx, uint64_t va) {
    Va64Vec128 v;
    memset(&v, 0, sizeof(v));
    const void *p = va64_ctx_translate_span_fast(ctx, va, 16u);
    if (__builtin_expect(p != NULL, 1)) {
        memcpy(&v, p, sizeof(v));
    } else {
        mem_read_bytes(ctx, va, v.u8, sizeof(v));
    }
    return v;
}

void va64_mem_st8(Va64CpuCtx *ctx, uint32_t v, uint64_t va) {
    uint8_t *p = (uint8_t *)va64_ctx_translate_span_fast(ctx, va, 1u);
    if (p) *p = (uint8_t)v;
}

void va64_mem_st16(Va64CpuCtx *ctx, uint32_t v, uint64_t va) {
    uint16_t h = (uint16_t)v;
    void *p = va64_ctx_translate_span_fast(ctx, va, 2u);
    if (__builtin_expect(p != NULL, 1)) {
        memcpy(p, &h, sizeof(h));
    } else {
        mem_write_bytes(ctx, va, (const uint8_t *)&h, sizeof(h));
    }
}

void va64_mem_st32(Va64CpuCtx *ctx, uint32_t v, uint64_t va) {
    void *p = va64_ctx_translate_span_fast(ctx, va, 4u);
    if (__builtin_expect(p != NULL, 1)) {
        memcpy(p, &v, sizeof(v));
    } else {
        mem_write_bytes(ctx, va, (const uint8_t *)&v, sizeof(v));
    }
}

void va64_mem_st64(Va64CpuCtx *ctx, uint64_t va, uint64_t v) {
    void *p = va64_ctx_translate_span_fast(ctx, va, 8u);
    if (__builtin_expect(p != NULL, 1)) {
        memcpy(p, &v, sizeof(v));
    } else {
        mem_write_bytes(ctx, va, (const uint8_t *)&v, sizeof(v));
    }
}

void va64_mem_st64_r(Va64CpuCtx *ctx, uint32_t rt, uint64_t va) {
    uint64_t v = (rt < 31u) ? ctx->x[rt] : 0ull;
    va64_mem_st64(ctx, va, v);
}

void va64_mem_stf32(Va64CpuCtx *ctx, float f, uint64_t va) {
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(u));
    va64_mem_st32(ctx, u, va);
}

void va64_mem_stf64(Va64CpuCtx *ctx, uint64_t va, double d) {
    uint64_t u = 0u;
    memcpy(&u, &d, sizeof(u));
    va64_mem_st64(ctx, va, u);
}

void va64_mem_st128_v(Va64CpuCtx *ctx, uint32_t vt, uint64_t va) {
    const Va64Vec128 *src = &ctx->v[vt & 31u];
    void *p = va64_ctx_translate_span_fast(ctx, va, 16u);
    if (__builtin_expect(p != NULL, 1)) {
        memcpy(p, src, sizeof(Va64Vec128));
    } else {
        mem_write_bytes(ctx, va, src->u8, sizeof(Va64Vec128));
    }
}

void va64_mem_ld128_v(Va64CpuCtx *ctx, uint32_t vt, uint64_t va) {
    Va64Vec128 *dst = &ctx->v[vt & 31u];
    const void *p = va64_ctx_translate_span_fast(ctx, va, 16u);
    if (__builtin_expect(p != NULL, 1)) {
        memcpy(dst, p, sizeof(Va64Vec128));
    } else {
        mem_read_bytes(ctx, va, dst->u8, sizeof(Va64Vec128));
    }
}

/* ============================================================================
 * Compact Pair Load/Store (single span check on same page/segment, safe split)
 * ============================================================================ */

void va64_mem_ldp64(Va64CpuCtx *ctx, uint32_t regs, uint64_t va) {
    uint32_t rt  = regs & 31u;
    uint32_t rt2 = (regs >> 8) & 31u;
    uint64_t v0 = 0ull, v1 = 0ull;
    const uint8_t *p = (const uint8_t *)va64_ctx_translate_span_fast(ctx, va, 16u);
    if (__builtin_expect(p != NULL, 1)) {
        memcpy(&v0, p, 8u);
        memcpy(&v1, p + 8u, 8u);
    } else {
        v0 = va64_mem_ld64(ctx, va);
        v1 = va64_mem_ld64(ctx, va + 8u);
    }
    if (rt  < 31u) ctx->x[rt]  = v0;
    if (rt2 < 31u) ctx->x[rt2] = v1;
}

void va64_mem_stp64(Va64CpuCtx *ctx, uint32_t regs, uint64_t va) {
    uint32_t rt  = regs & 31u;
    uint32_t rt2 = (regs >> 8) & 31u;
    uint64_t v0 = (rt  < 31u) ? ctx->x[rt]  : 0ull;
    uint64_t v1 = (rt2 < 31u) ? ctx->x[rt2] : 0ull;
    uint8_t *p = (uint8_t *)va64_ctx_translate_span_fast(ctx, va, 16u);
    if (__builtin_expect(p != NULL, 1)) {
        memcpy(p, &v0, 8u);
        memcpy(p + 8u, &v1, 8u);
    } else {
        va64_mem_st64(ctx, va, v0);
        va64_mem_st64(ctx, va + 8u, v1);
    }
}

void va64_mem_ldp32(Va64CpuCtx *ctx, uint32_t regs, uint64_t va) {
    uint32_t rt  = regs & 31u;
    uint32_t rt2 = (regs >> 8) & 31u;
    uint32_t v0 = 0u, v1 = 0u;
    const uint8_t *p = (const uint8_t *)va64_ctx_translate_span_fast(ctx, va, 8u);
    if (__builtin_expect(p != NULL, 1)) {
        memcpy(&v0, p, 4u);
        memcpy(&v1, p + 4u, 4u);
    } else {
        v0 = va64_mem_ld32(ctx, va);
        v1 = va64_mem_ld32(ctx, va + 4u);
    }
    if (rt  < 31u) ctx->x[rt]  = (uint64_t)v0;
    if (rt2 < 31u) ctx->x[rt2] = (uint64_t)v1;
}

void va64_mem_ldpsw(Va64CpuCtx *ctx, uint32_t regs, uint64_t va) {
    uint32_t rt  = regs & 31u;
    uint32_t rt2 = (regs >> 8) & 31u;
    int32_t v0 = 0, v1 = 0;
    const uint8_t *p = (const uint8_t *)va64_ctx_translate_span_fast(ctx, va, 8u);
    if (__builtin_expect(p != NULL, 1)) {
        memcpy(&v0, p, 4u);
        memcpy(&v1, p + 4u, 4u);
    } else {
        v0 = (int32_t)va64_mem_ld32(ctx, va);
        v1 = (int32_t)va64_mem_ld32(ctx, va + 4u);
    }
    if (rt  < 31u) ctx->x[rt]  = (uint64_t)(int64_t)v0;
    if (rt2 < 31u) ctx->x[rt2] = (uint64_t)(int64_t)v1;
}

void va64_mem_stp32(Va64CpuCtx *ctx, uint32_t regs, uint64_t va) {
    uint32_t rt  = regs & 31u;
    uint32_t rt2 = (regs >> 8) & 31u;
    uint32_t v0 = (rt  < 31u) ? (uint32_t)ctx->x[rt]  : 0u;
    uint32_t v1 = (rt2 < 31u) ? (uint32_t)ctx->x[rt2] : 0u;
    uint8_t *p = (uint8_t *)va64_ctx_translate_span_fast(ctx, va, 8u);
    if (__builtin_expect(p != NULL, 1)) {
        memcpy(p, &v0, 4u);
        memcpy(p + 4u, &v1, 4u);
    } else {
        va64_mem_st32(ctx, v0, va);
        va64_mem_st32(ctx, v1, va + 4u);
    }
}

void va64_mem_ldp_v(Va64CpuCtx *ctx, uint32_t regs_and_opc, uint64_t va) {
    uint32_t rt  = regs_and_opc & 31u;
    uint32_t rt2 = (regs_and_opc >> 8) & 31u;
    uint32_t opc = (regs_and_opc >> 16) & 3u;
    if (opc == 0u) {
        uint32_t a = 0u, b = 0u;
        const uint8_t *p = (const uint8_t *)va64_ctx_translate_span_fast(ctx, va, 8u);
        if (__builtin_expect(p != NULL, 1)) {
            memcpy(&a, p, 4u);
            memcpy(&b, p + 4u, 4u);
        } else {
            a = va64_mem_ld32(ctx, va);
            b = va64_mem_ld32(ctx, va + 4u);
        }
        ctx->v[rt].u64[0] = (uint64_t)a;  ctx->v[rt].u64[1] = 0ull;
        ctx->v[rt2].u64[0] = (uint64_t)b; ctx->v[rt2].u64[1] = 0ull;
    } else if (opc == 1u) {
        uint64_t a = 0ull, b = 0ull;
        const uint8_t *p = (const uint8_t *)va64_ctx_translate_span_fast(ctx, va, 16u);
        if (__builtin_expect(p != NULL, 1)) {
            memcpy(&a, p, 8u);
            memcpy(&b, p + 8u, 8u);
        } else {
            a = va64_mem_ld64(ctx, va);
            b = va64_mem_ld64(ctx, va + 8u);
        }
        ctx->v[rt].u64[0] = a;  ctx->v[rt].u64[1] = 0ull;
        ctx->v[rt2].u64[0] = b; ctx->v[rt2].u64[1] = 0ull;
    } else {
        const uint8_t *p = (const uint8_t *)va64_ctx_translate_span_fast(ctx, va, 32u);
        if (__builtin_expect(p != NULL, 1)) {
            memcpy(&ctx->v[rt], p, 16u);
            memcpy(&ctx->v[rt2], p + 16u, 16u);
        } else {
            va64_mem_ld128_v(ctx, rt, va);
            va64_mem_ld128_v(ctx, rt2, va + 16u);
        }
    }
}

void va64_mem_stp_v(Va64CpuCtx *ctx, uint32_t regs_and_opc, uint64_t va) {
    uint32_t rt  = regs_and_opc & 31u;
    uint32_t rt2 = (regs_and_opc >> 8) & 31u;
    uint32_t opc = (regs_and_opc >> 16) & 3u;
    if (opc == 0u) {
        uint32_t a = ctx->v[rt].u32[0], b = ctx->v[rt2].u32[0];
        uint8_t *p = (uint8_t *)va64_ctx_translate_span_fast(ctx, va, 8u);
        if (__builtin_expect(p != NULL, 1)) {
            memcpy(p, &a, 4u);
            memcpy(p + 4u, &b, 4u);
        } else {
            va64_mem_st32(ctx, a, va);
            va64_mem_st32(ctx, b, va + 4u);
        }
    } else if (opc == 1u) {
        uint64_t a = ctx->v[rt].u64[0], b = ctx->v[rt2].u64[0];
        uint8_t *p = (uint8_t *)va64_ctx_translate_span_fast(ctx, va, 16u);
        if (__builtin_expect(p != NULL, 1)) {
            memcpy(p, &a, 8u);
            memcpy(p + 8u, &b, 8u);
        } else {
            va64_mem_st64(ctx, va, a);
            va64_mem_st64(ctx, va + 8u, b);
        }
    } else {
        uint8_t *p = (uint8_t *)va64_ctx_translate_span_fast(ctx, va, 32u);
        if (__builtin_expect(p != NULL, 1)) {
            memcpy(p, &ctx->v[rt], 16u);
            memcpy(p + 16u, &ctx->v[rt2], 16u);
        } else {
            va64_mem_st128_v(ctx, rt, va);
            va64_mem_st128_v(ctx, rt2, va + 16u);
        }
    }
}

/* ============================================================================
 * Real AArch64 Exclusive & Acquire/Release Atomics (ARMv7 alignment-safe)
 * ============================================================================ */

uint64_t va64_mem_ldxr(Va64CpuCtx *ctx, uint32_t size, uint64_t va) {
    if (size != 1u && size != 2u && size != 4u && size != 8u) {
        ctx->excl_size = 0u;
        return 0ull;
    }
    void *p = va64_ctx_translate_span_fast(ctx, va, size);
    uint64_t val = 0ull;
    if (__builtin_expect(p != NULL && (((uintptr_t)p & (size - 1u)) == 0u), 1)) {
        switch (size) {
        case 1u: val = __atomic_load_n((uint8_t *)p, __ATOMIC_ACQUIRE); break;
        case 2u: val = __atomic_load_n((uint16_t *)p, __ATOMIC_ACQUIRE); break;
        case 4u: val = __atomic_load_n((uint32_t *)p, __ATOMIC_ACQUIRE); break;
        case 8u: val = __atomic_load_n((uint64_t *)p, __ATOMIC_ACQUIRE); break;
        default: break;
        }
    } else {
        if (!p && !mem_any_byte_mapped(ctx, va, size)) {
            ctx->excl_size = 0u;
            return 0ull;
        }
        pair128_lock(va);
        if (p) memcpy(&val, p, size);
        else mem_read_bytes(ctx, va, (uint8_t *)&val, size);
        pair128_unlock(va);
    }
    ctx->excl_va   = va;
    ctx->excl_val  = val;
    ctx->excl_size = size;
    return val;
}

uint32_t va64_mem_stxr(Va64CpuCtx *ctx, uint32_t size, uint64_t va, uint64_t val) {
    uint32_t active_sz = ctx->excl_size;
    uint64_t active_va = ctx->excl_va;
    uint64_t expected  = ctx->excl_val;
    ctx->excl_size = 0u;
    if (size != 1u && size != 2u && size != 4u && size != 8u) return 1u;
    if (active_sz != size || active_va != va) return 1u; /* Reservation lost -> retry */
    void *p = va64_ctx_translate_span_fast(ctx, va, size);
    if (__builtin_expect(p != NULL && (((uintptr_t)p & (size - 1u)) == 0u), 1)) {
        bool ok = false;
        switch (size) {
        case 1u: {
            uint8_t exp = (uint8_t)expected;
            ok = __atomic_compare_exchange_n((uint8_t *)p, &exp, (uint8_t)val, false,
                                             __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
            break;
        }
        case 2u: {
            uint16_t exp = (uint16_t)expected;
            ok = __atomic_compare_exchange_n((uint16_t *)p, &exp, (uint16_t)val, false,
                                             __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
            break;
        }
        case 4u: {
            uint32_t exp = (uint32_t)expected;
            ok = __atomic_compare_exchange_n((uint32_t *)p, &exp, (uint32_t)val, false,
                                             __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
            break;
        }
        case 8u: {
            uint64_t exp = expected;
            ok = __atomic_compare_exchange_n((uint64_t *)p, &exp, val, false,
                                             __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
            break;
        }
        default:
            return 1u;
        }
        return ok ? 0u : 1u;
    }
    if (!p && !mem_any_byte_mapped(ctx, va, size)) return 1u;
    uint64_t mask = mask_for_size(size);
    uint64_t cur = 0ull;
    pair128_lock(va);
    if (p) memcpy(&cur, p, size);
    else mem_read_bytes(ctx, va, (uint8_t *)&cur, size);
    bool ok = ((cur & mask) == (expected & mask));
    if (ok) {
        if (p) memcpy(p, &val, size);
        else mem_write_bytes(ctx, va, (const uint8_t *)&val, size);
    }
    pair128_unlock(va);
    return ok ? 0u : 1u;
}

uint64_t va64_mem_ldar(Va64CpuCtx *ctx, uint32_t size, uint64_t va) {
    if (size != 1u && size != 2u && size != 4u && size != 8u) return 0ull;
    void *p = va64_ctx_translate_span_fast(ctx, va, size);
    if (__builtin_expect(p != NULL && (((uintptr_t)p & (size - 1u)) == 0u), 1)) {
        switch (size) {
        case 1u: return __atomic_load_n((uint8_t *)p, __ATOMIC_ACQUIRE);
        case 2u: return __atomic_load_n((uint16_t *)p, __ATOMIC_ACQUIRE);
        case 4u: return __atomic_load_n((uint32_t *)p, __ATOMIC_ACQUIRE);
        case 8u: return __atomic_load_n((uint64_t *)p, __ATOMIC_ACQUIRE);
        default: return 0ull;
        }
    }
    uint64_t val = 0ull;
    pair128_lock(va);
    if (p) memcpy(&val, p, size);
    else mem_read_bytes(ctx, va, (uint8_t *)&val, size);
    pair128_unlock(va);
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    return val;
}

void va64_mem_stlr(Va64CpuCtx *ctx, uint32_t size, uint64_t va, uint64_t val) {
    if (size != 1u && size != 2u && size != 4u && size != 8u) return;
    void *p = va64_ctx_translate_span_fast(ctx, va, size);
    if (__builtin_expect(p != NULL && (((uintptr_t)p & (size - 1u)) == 0u), 1)) {
        switch (size) {
        case 1u: __atomic_store_n((uint8_t *)p,  (uint8_t)val,  __ATOMIC_RELEASE); break;
        case 2u: __atomic_store_n((uint16_t *)p, (uint16_t)val, __ATOMIC_RELEASE); break;
        case 4u: __atomic_store_n((uint32_t *)p, (uint32_t)val, __ATOMIC_RELEASE); break;
        case 8u: __atomic_store_n((uint64_t *)p, val,           __ATOMIC_RELEASE); break;
        default: break;
        }
        return;
    }
    __atomic_thread_fence(__ATOMIC_RELEASE);
    pair128_lock(va);
    if (p) memcpy(p, &val, size);
    else mem_write_bytes(ctx, va, (const uint8_t *)&val, size);
    pair128_unlock(va);
}

void va64_mem_ldxp(Va64CpuCtx *ctx, uint32_t regs_and_sf, uint64_t va) {
    uint32_t rt  = regs_and_sf & 31u;
    uint32_t rt2 = (regs_and_sf >> 8) & 31u;
    uint32_t sf  = (regs_and_sf >> 16) & 1u;
    uint32_t sz  = sf ? 16u : 8u;
    void *p = va64_ctx_translate_span_fast(ctx, va, sz);
    if (!p && !mem_any_byte_mapped(ctx, va, sz)) {
        ctx->excl_size = 0u;
        return;
    }
    if (!sf) {
        uint64_t pair = 0ull;
        if (__builtin_expect(p != NULL && (((uintptr_t)p & 7u) == 0u), 1)) {
            pair = __atomic_load_n((uint64_t *)p, __ATOMIC_ACQUIRE);
        } else {
            pair128_lock(va);
            if (p) memcpy(&pair, p, 8u);
            else mem_read_bytes(ctx, va, (uint8_t *)&pair, 8u);
            pair128_unlock(va);
        }
        uint32_t lo = (uint32_t)pair;
        uint32_t hi = (uint32_t)(pair >> 32);
        ctx->excl_va   = va;
        ctx->excl_val  = pair;
        ctx->excl_size = 8u;
        if (rt  < 31u) ctx->x[rt]  = (uint64_t)lo;
        if (rt2 < 31u) ctx->x[rt2] = (uint64_t)hi;
    } else {
        /* 2x64-bit pair (128-bit) synchronized via striped spinlock & memcpy (alignment-safe) */
        uint64_t lo = 0ull, hi = 0ull;
        pair128_lock(va);
        if (p) {
            memcpy(&lo, (const uint8_t *)p, 8u);
            memcpy(&hi, (const uint8_t *)p + 8u, 8u);
        } else {
            mem_read_bytes(ctx, va, (uint8_t *)&lo, 8u);
            mem_read_bytes(ctx, va + 8u, (uint8_t *)&hi, 8u);
        }
        pair128_unlock(va);
        ctx->excl_va   = va;
        ctx->excl_val  = lo;
        ctx->excl_val2 = hi;
        ctx->excl_size = 16u;
        if (rt  < 31u) ctx->x[rt]  = lo;
        if (rt2 < 31u) ctx->x[rt2] = hi;
    }
}

uint32_t va64_mem_stxp(Va64CpuCtx *ctx, uint32_t regs_and_sf, uint64_t va) {
    uint32_t rt  = regs_and_sf & 31u;
    uint32_t rt2 = (regs_and_sf >> 8) & 31u;
    uint32_t sf  = (regs_and_sf >> 16) & 1u;
    uint32_t need_sz = sf ? 16u : 8u;
    uint32_t active_sz = ctx->excl_size;
    uint64_t active_va = ctx->excl_va;
    uint64_t exp0 = ctx->excl_val;
    uint64_t exp1 = ctx->excl_val2;
    ctx->excl_size = 0u;
    if (active_sz != need_sz || active_va != va) return 1u;
    void *p = va64_ctx_translate_span_fast(ctx, va, need_sz);
    if (!p && !mem_any_byte_mapped(ctx, va, need_sz)) return 1u;
    if (!sf) {
        uint32_t lo = (rt  < 31u) ? (uint32_t)ctx->x[rt]  : 0u;
        uint32_t hi = (rt2 < 31u) ? (uint32_t)ctx->x[rt2] : 0u;
        uint64_t desired = ((uint64_t)hi << 32) | (uint64_t)lo;
        if (__builtin_expect(p != NULL && (((uintptr_t)p & 7u) == 0u), 1)) {
            uint64_t exp = exp0;
            bool ok = __atomic_compare_exchange_n((uint64_t *)p, &exp, desired, false,
                                                  __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
            return ok ? 0u : 1u;
        }
        uint64_t cur = 0ull;
        pair128_lock(va);
        if (p) memcpy(&cur, p, 8u);
        else mem_read_bytes(ctx, va, (uint8_t *)&cur, 8u);
        bool ok = (cur == exp0);
        if (ok) {
            if (p) memcpy(p, &desired, 8u);
            else mem_write_bytes(ctx, va, (const uint8_t *)&desired, 8u);
        }
        pair128_unlock(va);
        return ok ? 0u : 1u;
    } else {
        uint64_t lo = (rt  < 31u) ? ctx->x[rt]  : 0ull;
        uint64_t hi = (rt2 < 31u) ? ctx->x[rt2] : 0ull;
        uint64_t cur0 = 0ull, cur1 = 0ull;
        pair128_lock(va);
        if (p) {
            memcpy(&cur0, (const uint8_t *)p, 8u);
            memcpy(&cur1, (const uint8_t *)p + 8u, 8u);
        } else {
            mem_read_bytes(ctx, va, (uint8_t *)&cur0, 8u);
            mem_read_bytes(ctx, va + 8u, (uint8_t *)&cur1, 8u);
        }
        bool ok = (cur0 == exp0 && cur1 == exp1);
        if (ok) {
            if (p) {
                memcpy((uint8_t *)p, &lo, 8u);
                memcpy((uint8_t *)p + 8u, &hi, 8u);
            } else {
                mem_write_bytes(ctx, va, (const uint8_t *)&lo, 8u);
                mem_write_bytes(ctx, va + 8u, (const uint8_t *)&hi, 8u);
            }
        }
        pair128_unlock(va);
        return ok ? 0u : 1u;
    }
}
