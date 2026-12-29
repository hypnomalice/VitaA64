/* SPDX-License-Identifier: MIT */
#include "vitaa64/va64_thunks.h"
#include "vitaa64/vitaa64_arena.h"
#include "vitaa64/vitaa64_mem.h"
#include "vitaa64/vitaa64_simd.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Internal Guest Memory Contiguous-Span Helpers
 * ============================================================================ */

static inline void thunk_sync_tlb_if_needed(Va64CpuCtx *ctx, uint64_t va) {
    Va64Arena *arena = ctx->arena;
    if (__builtin_expect(arena != NULL, 1)) {
        uint32_t gen = __atomic_load_n(&arena->tlb_gen, __ATOMIC_RELAXED);
        if (__builtin_expect(ctx->tlb_gen != gen, 0)) {
            (void)va64_ctx_translate_span(ctx, va, 1u);
        }
    }
}

/* Return host pointer and contiguous byte count starting at `va` (up to `max_len`).
 * Fast-paths flat-bias and stack windows in O(1), then falls back to arena segments. */
static uint8_t *thunk_get_contiguous(Va64CpuCtx *ctx, uint64_t va,
                                     size_t max_len, size_t *out_len) {
    if (__builtin_expect(max_len == 0u, 0)) {
        *out_len = 0u;
        return NULL;
    }
    thunk_sync_tlb_if_needed(ctx, va);

    /* 1. Flat-bias primary region fast path */
    if (__builtin_expect(ctx->flat_guest_hi > ctx->flat_guest_lo, 1)) {
        if (__builtin_expect(va >= ctx->flat_guest_lo && va < ctx->flat_guest_hi, 1)) {
            uint64_t avail64 = ctx->flat_guest_hi - va;
            *out_len = (avail64 < (uint64_t)max_len) ? (size_t)avail64 : max_len;
            return (uint8_t *)(ctx->flat_bias + (uintptr_t)va);
        }
    }

    /* 2. Contiguous guest stack window fast path */
    if (ctx->stack_host != NULL && ctx->stack_size > 0u) {
        uint64_t off = va - ctx->stack_va_lo;
        if (off < (uint64_t)ctx->stack_size) {
            size_t avail = (size_t)((uint64_t)ctx->stack_size - off);
            *out_len = (avail < max_len) ? avail : max_len;
            return ctx->stack_host + (size_t)off;
        }
    }

    /* 3. Arena segment table lookup (covers secondary/non-4K segments) */
    Va64Arena *arena = ctx->arena;
    if (arena != NULL) {
        for (uint32_t i = 0u; i < VA64_MAX_SEGMENTS; ++i) {
            const Va64Segment *s = &arena->segments[i];
            if (!__atomic_load_n(&s->active, __ATOMIC_ACQUIRE)) continue;
            if (va >= s->guest_va) {
                uint64_t rel = va - s->guest_va;
                if (rel < (uint64_t)s->size) {
                    size_t avail = s->size - (size_t)rel;
                    *out_len = (avail < max_len) ? avail : max_len;
                    return s->host_ptr + (size_t)rel;
                }
            }
        }
    }

    *out_len = 0u;
    return NULL;
}

/* Reverse contiguous span ending at `end_va` (exclusive), returning pointer to
 * `[end_va - *out_len, end_va)` for backward-overlapping memmove across segments. */
static uint8_t *thunk_get_contiguous_rev(Va64CpuCtx *ctx, uint64_t end_va,
                                         size_t max_len, size_t *out_len) {
    if (__builtin_expect(max_len == 0u || end_va == 0ull, 0)) {
        *out_len = 0u;
        return NULL;
    }
    uint64_t last_va = end_va - 1ull;
    thunk_sync_tlb_if_needed(ctx, last_va);

    if (__builtin_expect(ctx->flat_guest_hi > ctx->flat_guest_lo, 1)) {
        if (__builtin_expect(last_va >= ctx->flat_guest_lo && last_va < ctx->flat_guest_hi, 1)) {
            uint64_t avail64 = end_va - ctx->flat_guest_lo;
            size_t step = (avail64 < (uint64_t)max_len) ? (size_t)avail64 : max_len;
            *out_len = step;
            return (uint8_t *)(ctx->flat_bias + (uintptr_t)(end_va - (uint64_t)step));
        }
    }

    if (ctx->stack_host != NULL && ctx->stack_size > 0u) {
        uint64_t off = last_va - ctx->stack_va_lo;
        if (off < (uint64_t)ctx->stack_size) {
            uint64_t avail64 = off + 1ull;
            size_t step = (avail64 < (uint64_t)max_len) ? (size_t)avail64 : max_len;
            *out_len = step;
            return ctx->stack_host + (size_t)((end_va - (uint64_t)step) - ctx->stack_va_lo);
        }
    }

    Va64Arena *arena = ctx->arena;
    if (arena != NULL) {
        for (uint32_t i = 0u; i < VA64_MAX_SEGMENTS; ++i) {
            const Va64Segment *s = &arena->segments[i];
            if (!__atomic_load_n(&s->active, __ATOMIC_ACQUIRE)) continue;
            if (last_va >= s->guest_va) {
                uint64_t rel = last_va - s->guest_va;
                if (rel < (uint64_t)s->size) {
                    uint64_t avail64 = rel + 1ull;
                    size_t step = (avail64 < (uint64_t)max_len) ? (size_t)avail64 : max_len;
                    *out_len = step;
                    return s->host_ptr + (size_t)((end_va - (uint64_t)step) - s->guest_va);
                }
            }
        }
    }

    *out_len = 0u;
    return NULL;
}

static void thunk_guest_memmove(Va64CpuCtx *ctx, uint64_t dst_va,
                                uint64_t src_va, size_t n) {
    if (n == 0u || dst_va == src_va) return;

    /* Single-span fast path (covers flat-window / stack / single-segment copies) */
    size_t da = 0u, sa = 0u;
    uint8_t *pd = thunk_get_contiguous(ctx, dst_va, n, &da);
    uint8_t *ps = thunk_get_contiguous(ctx, src_va, n, &sa);
    if (__builtin_expect(pd != NULL && ps != NULL && da == n && sa == n, 1)) {
        memmove(pd, ps, n);
        return;
    }

    /* Check for backward overlap: dst in (src, src + n) */
    if (dst_va > src_va && (dst_va - src_va) < (uint64_t)n) {
        uint64_t dst_end = dst_va + (uint64_t)n;
        uint64_t src_end = src_va + (uint64_t)n;
        size_t rem = n;
        while (rem > 0u) {
            size_t d_avail = 0u, s_avail = 0u;
            uint8_t *dp = thunk_get_contiguous_rev(ctx, dst_end, rem, &d_avail);
            uint8_t *sp = thunk_get_contiguous_rev(ctx, src_end, rem, &s_avail);
            if (!dp || !sp || d_avail == 0u || s_avail == 0u) break;
            size_t step = (d_avail < s_avail) ? d_avail : s_avail;
            /* Adjust pointers because dp/sp start at (end - avail), we want (end - step) */
            memmove(dp + (d_avail - step), sp + (s_avail - step), step);
            dst_end -= (uint64_t)step;
            src_end -= (uint64_t)step;
            rem     -= step;
        }
        return;
    }

    /* Forward chunked copy across page / segment boundaries */
    size_t rem = n;
    while (rem > 0u) {
        size_t d_avail = 0u, s_avail = 0u;
        uint8_t *dp = thunk_get_contiguous(ctx, dst_va, rem, &d_avail);
        uint8_t *sp = thunk_get_contiguous(ctx, src_va, rem, &s_avail);
        if (!dp || !sp || d_avail == 0u || s_avail == 0u) break;
        size_t step = (d_avail < s_avail) ? d_avail : s_avail;
        memmove(dp, sp, step);
        dst_va += (uint64_t)step;
        src_va += (uint64_t)step;
        rem    -= step;
    }
}

static bool thunk_read_bytes(Va64CpuCtx *ctx, uint64_t va, void *out_buf, size_t n) {
    uint8_t *dst = (uint8_t *)out_buf;
    size_t rem = n;
    while (rem > 0u) {
        size_t avail = 0u;
        const uint8_t *src = thunk_get_contiguous(ctx, va, rem, &avail);
        if (!src || avail == 0u) return false;
        memcpy(dst, src, avail);
        dst += avail;
        va  += (uint64_t)avail;
        rem -= avail;
    }
    return true;
}

static bool thunk_write_bytes(Va64CpuCtx *ctx, uint64_t va, const void *in_buf, size_t n) {
    const uint8_t *src = (const uint8_t *)in_buf;
    size_t rem = n;
    while (rem > 0u) {
        size_t avail = 0u;
        uint8_t *dst = thunk_get_contiguous(ctx, va, rem, &avail);
        if (!dst || avail == 0u) return false;
        memcpy(dst, src, avail);
        src += avail;
        va  += (uint64_t)avail;
        rem -= avail;
    }
    return true;
}

/* ============================================================================
 * 1. Memory & C String Host Thunks
 * ============================================================================ */

void va64_thunk_memcpy(Va64CpuCtx *ctx) {
    if (!ctx) return;
    uint64_t dst = ctx->x[0];
    uint64_t src = ctx->x[1];
    size_t   n   = (size_t)ctx->x[2];
    thunk_guest_memmove(ctx, dst, src, n);
    ctx->x[0] = dst;
}

void va64_thunk_memmove(Va64CpuCtx *ctx) {
    if (!ctx) return;
    uint64_t dst = ctx->x[0];
    uint64_t src = ctx->x[1];
    size_t   n   = (size_t)ctx->x[2];
    thunk_guest_memmove(ctx, dst, src, n);
    ctx->x[0] = dst;
}

void va64_thunk_memset(Va64CpuCtx *ctx) {
    if (!ctx) return;
    uint64_t dst = ctx->x[0];
    int      c   = (int)(uint8_t)ctx->x[1];
    size_t   rem = (size_t)ctx->x[2];
    uint64_t cur = dst;
    while (rem > 0u) {
        size_t avail = 0u;
        uint8_t *p = thunk_get_contiguous(ctx, cur, rem, &avail);
        if (!p || avail == 0u) break;
        memset(p, c, avail);
        cur += (uint64_t)avail;
        rem -= avail;
    }
    ctx->x[0] = dst;
}

void va64_thunk_memcmp(Va64CpuCtx *ctx) {
    if (!ctx) return;
    uint64_t a   = ctx->x[0];
    uint64_t b   = ctx->x[1];
    size_t   rem = (size_t)ctx->x[2];
    if (rem == 0u || a == b) {
        ctx->x[0] = 0ull;
        return;
    }
    int result = 0;
    while (rem > 0u) {
        size_t a_avail = 0u, b_avail = 0u;
        const uint8_t *pa = thunk_get_contiguous(ctx, a, rem, &a_avail);
        const uint8_t *pb = thunk_get_contiguous(ctx, b, rem, &b_avail);
        if (!pa || !pb || a_avail == 0u || b_avail == 0u) {
            uint8_t ca = pa ? *pa : 0u;
            uint8_t cb = pb ? *pb : 0u;
            result = (int)ca - (int)cb;
            break;
        }
        size_t step = (a_avail < b_avail) ? a_avail : b_avail;
        int cmp = memcmp(pa, pb, step);
        if (cmp != 0) {
            result = cmp;
            break;
        }
        a   += (uint64_t)step;
        b   += (uint64_t)step;
        rem -= step;
    }
    ctx->x[0] = (uint64_t)(int64_t)result;
}

void va64_thunk_strlen(Va64CpuCtx *ctx) {
    if (!ctx) return;
    uint64_t cur = ctx->x[0];
    uint64_t len = 0ull;
    for (;;) {
        size_t avail = 0u;
        const uint8_t *p = thunk_get_contiguous(ctx, cur, SIZE_MAX, &avail);
        if (!p || avail == 0u) break;
        const uint8_t *nul = (const uint8_t *)memchr(p, 0, avail);
        if (nul != NULL) {
            len += (uint64_t)(size_t)(nul - p);
            break;
        }
        len += (uint64_t)avail;
        cur += (uint64_t)avail;
    }
    ctx->x[0] = len;
}

void va64_thunk_strcmp(Va64CpuCtx *ctx) {
    if (!ctx) return;
    uint64_t a = ctx->x[0];
    uint64_t b = ctx->x[1];
    if (a == b) {
        ctx->x[0] = 0ull;
        return;
    }
    int result = 0;
    for (;;) {
        size_t a_avail = 0u, b_avail = 0u;
        const uint8_t *pa = thunk_get_contiguous(ctx, a, SIZE_MAX, &a_avail);
        const uint8_t *pb = thunk_get_contiguous(ctx, b, SIZE_MAX, &b_avail);
        if (!pa || !pb || a_avail == 0u || b_avail == 0u) {
            uint8_t ca = pa ? *pa : 0u;
            uint8_t cb = pb ? *pb : 0u;
            result = (int)ca - (int)cb;
            break;
        }
        size_t step = (a_avail < b_avail) ? a_avail : b_avail;
        size_t i = 0u;
        for (; i < step; ++i) {
            uint8_t ca = pa[i];
            uint8_t cb = pb[i];
            if (ca != cb || ca == 0u) {
                result = (int)ca - (int)cb;
                ctx->x[0] = (uint64_t)(int64_t)result;
                return;
            }
        }
        a += (uint64_t)step;
        b += (uint64_t)step;
    }
    ctx->x[0] = (uint64_t)(int64_t)result;
}

void va64_thunk_strncmp(Va64CpuCtx *ctx) {
    if (!ctx) return;
    uint64_t a   = ctx->x[0];
    uint64_t b   = ctx->x[1];
    size_t   rem = (size_t)ctx->x[2];
    if (rem == 0u || a == b) {
        ctx->x[0] = 0ull;
        return;
    }
    int result = 0;
    while (rem > 0u) {
        size_t a_avail = 0u, b_avail = 0u;
        const uint8_t *pa = thunk_get_contiguous(ctx, a, rem, &a_avail);
        const uint8_t *pb = thunk_get_contiguous(ctx, b, rem, &b_avail);
        if (!pa || !pb || a_avail == 0u || b_avail == 0u) {
            uint8_t ca = pa ? *pa : 0u;
            uint8_t cb = pb ? *pb : 0u;
            result = (int)ca - (int)cb;
            break;
        }
        size_t step = (a_avail < b_avail) ? a_avail : b_avail;
        for (size_t i = 0u; i < step; ++i) {
            uint8_t ca = pa[i];
            uint8_t cb = pb[i];
            if (ca != cb || ca == 0u) {
                ctx->x[0] = (uint64_t)(int64_t)((int)ca - (int)cb);
                return;
            }
        }
        a   += (uint64_t)step;
        b   += (uint64_t)step;
        rem -= step;
    }
    ctx->x[0] = (uint64_t)(int64_t)result;
}

void va64_thunk_strchr(Va64CpuCtx *ctx) {
    if (!ctx) return;
    uint64_t cur    = ctx->x[0];
    uint8_t  target = (uint8_t)ctx->x[1];
    for (;;) {
        size_t avail = 0u;
        const uint8_t *p = thunk_get_contiguous(ctx, cur, SIZE_MAX, &avail);
        if (!p || avail == 0u) {
            ctx->x[0] = 0ull;
            return;
        }
        const uint8_t *nul = (const uint8_t *)memchr(p, 0, avail);
        size_t scan = nul ? (size_t)(nul - p) : avail;
        if (target == 0u) {
            if (nul != NULL) {
                ctx->x[0] = cur + (uint64_t)scan;
                return;
            }
        } else {
            const uint8_t *hit = (const uint8_t *)memchr(p, (int)target, scan);
            if (hit != NULL) {
                ctx->x[0] = cur + (uint64_t)(size_t)(hit - p);
                return;
            }
            if (nul != NULL) {
                ctx->x[0] = 0ull;
                return;
            }
        }
        cur += (uint64_t)avail;
    }
}

void va64_thunk_strncpy(Va64CpuCtx *ctx) {
    if (!ctx) return;
    uint64_t dst_orig = ctx->x[0];
    uint64_t dst = dst_orig;
    uint64_t src = ctx->x[1];
    size_t   rem = (size_t)ctx->x[2];
    bool     pad_zero = false;

    while (rem > 0u) {
        if (!pad_zero) {
            size_t d_avail = 0u, s_avail = 0u;
            uint8_t *dp = thunk_get_contiguous(ctx, dst, rem, &d_avail);
            const uint8_t *sp = thunk_get_contiguous(ctx, src, rem, &s_avail);
            if (!dp || d_avail == 0u) break;
            if (!sp || s_avail == 0u) {
                pad_zero = true;
                continue;
            }
            size_t step = (d_avail < s_avail) ? d_avail : s_avail;
            const uint8_t *nul = (const uint8_t *)memchr(sp, 0, step);
            if (nul != NULL) {
                size_t copy_len = (size_t)(nul - sp) + 1u;
                memcpy(dp, sp, copy_len);
                dst += (uint64_t)copy_len;
                src += (uint64_t)copy_len;
                rem -= copy_len;
                pad_zero = true;
            } else {
                memcpy(dp, sp, step);
                dst += (uint64_t)step;
                src += (uint64_t)step;
                rem -= step;
            }
        } else {
            size_t d_avail = 0u;
            uint8_t *dp = thunk_get_contiguous(ctx, dst, rem, &d_avail);
            if (!dp || d_avail == 0u) break;
            memset(dp, 0, d_avail);
            dst += (uint64_t)d_avail;
            rem -= d_avail;
        }
    }
    ctx->x[0] = dst_orig;
}

/* ============================================================================
 * 2. Scalar Math Host Thunks (AAPCS64 V0..V1 -> V0)
 * ============================================================================ */

void va64_thunk_sinf(Va64CpuCtx *ctx)   { if (ctx) va64_vset_f32(&ctx->v[0], sinf(ctx->v[0].f32[0])); }
void va64_thunk_cosf(Va64CpuCtx *ctx)   { if (ctx) va64_vset_f32(&ctx->v[0], cosf(ctx->v[0].f32[0])); }
void va64_thunk_tanf(Va64CpuCtx *ctx)   { if (ctx) va64_vset_f32(&ctx->v[0], tanf(ctx->v[0].f32[0])); }
void va64_thunk_asinf(Va64CpuCtx *ctx)  { if (ctx) va64_vset_f32(&ctx->v[0], asinf(ctx->v[0].f32[0])); }
void va64_thunk_acosf(Va64CpuCtx *ctx)  { if (ctx) va64_vset_f32(&ctx->v[0], acosf(ctx->v[0].f32[0])); }
void va64_thunk_atanf(Va64CpuCtx *ctx)  { if (ctx) va64_vset_f32(&ctx->v[0], atanf(ctx->v[0].f32[0])); }
void va64_thunk_atan2f(Va64CpuCtx *ctx) { if (ctx) va64_vset_f32(&ctx->v[0], atan2f(ctx->v[0].f32[0], ctx->v[1].f32[0])); }
void va64_thunk_sqrtf(Va64CpuCtx *ctx)  { if (ctx) va64_vset_f32(&ctx->v[0], sqrtf(ctx->v[0].f32[0])); }
void va64_thunk_expf(Va64CpuCtx *ctx)   { if (ctx) va64_vset_f32(&ctx->v[0], expf(ctx->v[0].f32[0])); }
void va64_thunk_logf(Va64CpuCtx *ctx)   { if (ctx) va64_vset_f32(&ctx->v[0], logf(ctx->v[0].f32[0])); }
void va64_thunk_log10f(Va64CpuCtx *ctx) { if (ctx) va64_vset_f32(&ctx->v[0], log10f(ctx->v[0].f32[0])); }
void va64_thunk_powf(Va64CpuCtx *ctx)   { if (ctx) va64_vset_f32(&ctx->v[0], powf(ctx->v[0].f32[0], ctx->v[1].f32[0])); }
void va64_thunk_fmodf(Va64CpuCtx *ctx)  { if (ctx) va64_vset_f32(&ctx->v[0], fmodf(ctx->v[0].f32[0], ctx->v[1].f32[0])); }
void va64_thunk_floorf(Va64CpuCtx *ctx) { if (ctx) va64_vset_f32(&ctx->v[0], floorf(ctx->v[0].f32[0])); }
void va64_thunk_ceilf(Va64CpuCtx *ctx)  { if (ctx) va64_vset_f32(&ctx->v[0], ceilf(ctx->v[0].f32[0])); }
void va64_thunk_roundf(Va64CpuCtx *ctx) { if (ctx) va64_vset_f32(&ctx->v[0], roundf(ctx->v[0].f32[0])); }

void va64_thunk_sin(Va64CpuCtx *ctx)    { if (ctx) va64_vset_f64(&ctx->v[0], sin(ctx->v[0].f64[0])); }
void va64_thunk_cos(Va64CpuCtx *ctx)    { if (ctx) va64_vset_f64(&ctx->v[0], cos(ctx->v[0].f64[0])); }
void va64_thunk_sqrt(Va64CpuCtx *ctx)   { if (ctx) va64_vset_f64(&ctx->v[0], sqrt(ctx->v[0].f64[0])); }
void va64_thunk_pow(Va64CpuCtx *ctx)    { if (ctx) va64_vset_f64(&ctx->v[0], pow(ctx->v[0].f64[0], ctx->v[1].f64[0])); }
void va64_thunk_atan2(Va64CpuCtx *ctx)  { if (ctx) va64_vset_f64(&ctx->v[0], atan2(ctx->v[0].f64[0], ctx->v[1].f64[0])); }
void va64_thunk_exp(Va64CpuCtx *ctx)    { if (ctx) va64_vset_f64(&ctx->v[0], exp(ctx->v[0].f64[0])); }
void va64_thunk_log(Va64CpuCtx *ctx)    { if (ctx) va64_vset_f64(&ctx->v[0], log(ctx->v[0].f64[0])); }
void va64_thunk_floor(Va64CpuCtx *ctx)  { if (ctx) va64_vset_f64(&ctx->v[0], floor(ctx->v[0].f64[0])); }
void va64_thunk_ceil(Va64CpuCtx *ctx)   { if (ctx) va64_vset_f64(&ctx->v[0], ceil(ctx->v[0].f64[0])); }

/* ============================================================================
 * 3. Engine Vector3, Quaternion & Matrix4x4 Host Thunks (NEON + C11)
 * ============================================================================ */

static inline void thunk_ret_vec3(Va64CpuCtx *ctx, float x, float y, float z) {
    va64_vset_f32(&ctx->v[0], x);
    va64_vset_f32(&ctx->v[1], y);
    va64_vset_f32(&ctx->v[2], z);
}

static inline void thunk_ret_quat(Va64CpuCtx *ctx, float x, float y, float z, float w) {
    va64_vset_f32(&ctx->v[0], x);
    va64_vset_f32(&ctx->v[1], y);
    va64_vset_f32(&ctx->v[2], z);
    va64_vset_f32(&ctx->v[3], w);
}

static inline float thunk_clamp01(float t) {
    if (t < 0.0f) return 0.0f;
    if (t > 1.0f) return 1.0f;
    return t;
}

void va64_thunk_vec3_dot(Va64CpuCtx *ctx) {
    if (!ctx) return;
    float ax = ctx->v[0].f32[0], ay = ctx->v[1].f32[0], az = ctx->v[2].f32[0];
    float bx = ctx->v[3].f32[0], by = ctx->v[4].f32[0], bz = ctx->v[5].f32[0];
    va64_vset_f32(&ctx->v[0], ax * bx + ay * by + az * bz);
}

void va64_thunk_vec3_cross(Va64CpuCtx *ctx) {
    if (!ctx) return;
    float ax = ctx->v[0].f32[0], ay = ctx->v[1].f32[0], az = ctx->v[2].f32[0];
    float bx = ctx->v[3].f32[0], by = ctx->v[4].f32[0], bz = ctx->v[5].f32[0];
    thunk_ret_vec3(ctx,
                   ay * bz - az * by,
                   az * bx - ax * bz,
                   ax * by - ay * bx);
}

void va64_thunk_vec3_normalize(Va64CpuCtx *ctx) {
    if (!ctx) return;
    float x = ctx->v[0].f32[0], y = ctx->v[1].f32[0], z = ctx->v[2].f32[0];
    float len_sq = x * x + y * y + z * z;
    if (len_sq > 1e-12f) {
        float inv = 1.0f / sqrtf(len_sq);
        thunk_ret_vec3(ctx, x * inv, y * inv, z * inv);
    } else {
        thunk_ret_vec3(ctx, 0.0f, 0.0f, 0.0f);
    }
}

void va64_thunk_vec3_lerp(Va64CpuCtx *ctx) {
    if (!ctx) return;
    float t = thunk_clamp01(ctx->v[6].f32[0]);
#if VA64_HAS_NEON
    float a_arr[4] = { ctx->v[0].f32[0], ctx->v[1].f32[0], ctx->v[2].f32[0], 0.0f };
    float b_arr[4] = { ctx->v[3].f32[0], ctx->v[4].f32[0], ctx->v[5].f32[0], 0.0f };
    float32x4_t va = vld1q_f32(a_arr);
    float32x4_t vb = vld1q_f32(b_arr);
    float32x4_t vr = vmlaq_n_f32(va, vsubq_f32(vb, va), t);
    float r_arr[4];
    vst1q_f32(r_arr, vr);
    thunk_ret_vec3(ctx, r_arr[0], r_arr[1], r_arr[2]);
#else
    float ax = ctx->v[0].f32[0], ay = ctx->v[1].f32[0], az = ctx->v[2].f32[0];
    float bx = ctx->v[3].f32[0], by = ctx->v[4].f32[0], bz = ctx->v[5].f32[0];
    thunk_ret_vec3(ctx,
                   ax + (bx - ax) * t,
                   ay + (by - ay) * t,
                   az + (bz - az) * t);
#endif
}

void va64_thunk_vec3_distance(Va64CpuCtx *ctx) {
    if (!ctx) return;
    float dx = ctx->v[0].f32[0] - ctx->v[3].f32[0];
    float dy = ctx->v[1].f32[0] - ctx->v[4].f32[0];
    float dz = ctx->v[2].f32[0] - ctx->v[5].f32[0];
    va64_vset_f32(&ctx->v[0], sqrtf(dx * dx + dy * dy + dz * dz));
}

void va64_thunk_quat_mul(Va64CpuCtx *ctx) {
    if (!ctx) return;
    float ax = ctx->v[0].f32[0], ay = ctx->v[1].f32[0];
    float az = ctx->v[2].f32[0], aw = ctx->v[3].f32[0];
    float bx = ctx->v[4].f32[0], by = ctx->v[5].f32[0];
    float bz = ctx->v[6].f32[0], bw = ctx->v[7].f32[0];
#if VA64_HAS_NEON
    float c0[4] = {  bx,  by,  bz,  bw };
    float c1[4] = {  bw, -bz,  by, -bx };
    float c2[4] = {  bz,  bw, -bx, -by };
    float c3[4] = { -by,  bx,  bw, -bz };
    float32x4_t r = vmulq_n_f32(vld1q_f32(c0), aw);
    r = vmlaq_n_f32(r, vld1q_f32(c1), ax);
    r = vmlaq_n_f32(r, vld1q_f32(c2), ay);
    r = vmlaq_n_f32(r, vld1q_f32(c3), az);
    float out[4];
    vst1q_f32(out, r);
    thunk_ret_quat(ctx, out[0], out[1], out[2], out[3]);
#else
    thunk_ret_quat(ctx,
                   aw * bx + ax * bw + ay * bz - az * by,
                   aw * by - ax * bz + ay * bw + az * bx,
                   aw * bz + ax * by - ay * bx + az * bw,
                   aw * bw - ax * bx - ay * by - az * bz);
#endif
}

void va64_thunk_quat_normalize(Va64CpuCtx *ctx) {
    if (!ctx) return;
    float x = ctx->v[0].f32[0], y = ctx->v[1].f32[0];
    float z = ctx->v[2].f32[0], w = ctx->v[3].f32[0];
    float len_sq = x * x + y * y + z * z + w * w;
    if (len_sq > 1e-12f) {
        float inv = 1.0f / sqrtf(len_sq);
#if VA64_HAS_NEON
        float q_arr[4] = { x, y, z, w };
        float out[4];
        vst1q_f32(out, vmulq_n_f32(vld1q_f32(q_arr), inv));
        thunk_ret_quat(ctx, out[0], out[1], out[2], out[3]);
#else
        thunk_ret_quat(ctx, x * inv, y * inv, z * inv, w * inv);
#endif
    } else {
        thunk_ret_quat(ctx, 0.0f, 0.0f, 0.0f, 1.0f);
    }
}

void va64_thunk_quat_slerp(Va64CpuCtx *ctx) {
    if (!ctx) return;
    float ax = ctx->v[0].f32[0], ay = ctx->v[1].f32[0];
    float az = ctx->v[2].f32[0], aw = ctx->v[3].f32[0];
    float bx = ctx->v[4].f32[0], by = ctx->v[5].f32[0];
    float bz = ctx->v[6].f32[0], bw = ctx->v[7].f32[0];
    /* AAPCS64: 9th FP scalar arg `t` is passed on the guest stack at [SP + 0]. */
    float t  = thunk_clamp01(va64_mem_ldf32(ctx, ctx->sp));

    float dot = ax * bx + ay * by + az * bz + aw * bw;
    if (dot < 0.0f) {
        dot = -dot;
        bx = -bx; by = -by; bz = -bz; bw = -bw;
    }

    float rx, ry, rz, rw;
    if (dot > 0.9995f) {
#if VA64_HAS_NEON
        float a_arr[4] = { ax, ay, az, aw };
        float b_arr[4] = { bx, by, bz, bw };
        float32x4_t va = vld1q_f32(a_arr);
        float32x4_t vb = vld1q_f32(b_arr);
        float32x4_t vr = vmlaq_n_f32(va, vsubq_f32(vb, va), t);
        float out[4];
        vst1q_f32(out, vr);
        rx = out[0]; ry = out[1]; rz = out[2]; rw = out[3];
#else
        rx = ax + (bx - ax) * t;
        ry = ay + (by - ay) * t;
        rz = az + (bz - az) * t;
        rw = aw + (bw - aw) * t;
#endif
        float len_sq = rx * rx + ry * ry + rz * rz + rw * rw;
        if (len_sq > 1e-12f) {
            float inv = 1.0f / sqrtf(len_sq);
            rx *= inv; ry *= inv; rz *= inv; rw *= inv;
        } else {
            rx = 0.0f; ry = 0.0f; rz = 0.0f; rw = 1.0f;
        }
    } else {
        if (dot > 1.0f) dot = 1.0f;
        float theta     = acosf(dot);
        float inv_sin   = 1.0f / sinf(theta);
        float s0        = sinf((1.0f - t) * theta) * inv_sin;
        float s1        = sinf(t * theta) * inv_sin;
#if VA64_HAS_NEON
        float a_arr[4] = { ax, ay, az, aw };
        float b_arr[4] = { bx, by, bz, bw };
        float32x4_t vr = vmlaq_n_f32(vmulq_n_f32(vld1q_f32(a_arr), s0),
                                     vld1q_f32(b_arr), s1);
        float out[4];
        vst1q_f32(out, vr);
        rx = out[0]; ry = out[1]; rz = out[2]; rw = out[3];
#else
        rx = s0 * ax + s1 * bx;
        ry = s0 * ay + s1 * by;
        rz = s0 * az + s1 * bz;
        rw = s0 * aw + s1 * bw;
#endif
    }
    thunk_ret_quat(ctx, rx, ry, rz, rw);
}

void va64_thunk_quat_rotate_vec3(Va64CpuCtx *ctx) {
    if (!ctx) return;
    float qx = ctx->v[0].f32[0], qy = ctx->v[1].f32[0];
    float qz = ctx->v[2].f32[0], qw = ctx->v[3].f32[0];
    float px = ctx->v[4].f32[0], py = ctx->v[5].f32[0], pz = ctx->v[6].f32[0];

    /* t = 2 * cross(q.xyz, p); out = p + qw * t + cross(q.xyz, t) */
    float tx = 2.0f * (qy * pz - qz * py);
    float ty = 2.0f * (qz * px - qx * pz);
    float tz = 2.0f * (qx * py - qy * px);

    float cx = qy * tz - qz * ty;
    float cy = qz * tx - qx * tz;
    float cz = qx * ty - qy * tx;

#if VA64_HAS_NEON
    float p_arr[4] = { px, py, pz, 0.0f };
    float t_arr[4] = { tx, ty, tz, 0.0f };
    float c_arr[4] = { cx, cy, cz, 0.0f };
    float32x4_t vr = vaddq_f32(vmlaq_n_f32(vld1q_f32(p_arr), vld1q_f32(t_arr), qw),
                               vld1q_f32(c_arr));
    float out[4];
    vst1q_f32(out, vr);
    thunk_ret_vec3(ctx, out[0], out[1], out[2]);
#else
    thunk_ret_vec3(ctx,
                   px + qw * tx + cx,
                   py + qw * ty + cy,
                   pz + qw * tz + cz);
#endif
}

void va64_thunk_mtx4x4_mul(Va64CpuCtx *ctx) {
    if (!ctx) return;
    float a[16], b[16], res[16];
    if (!thunk_read_bytes(ctx, ctx->x[0], a, sizeof(a)) ||
        !thunk_read_bytes(ctx, ctx->x[1], b, sizeof(b))) {
        return;
    }

#if VA64_HAS_NEON
    float32x4_t a0 = vld1q_f32(&a[0]);
    float32x4_t a1 = vld1q_f32(&a[4]);
    float32x4_t a2 = vld1q_f32(&a[8]);
    float32x4_t a3 = vld1q_f32(&a[12]);
    for (int j = 0; j < 4; ++j) {
        float32x4_t bj = vld1q_f32(&b[j * 4]);
        float32x4_t r  = vmulq_lane_f32(a0, vget_low_f32(bj), 0);
        r = vmlaq_lane_f32(r, a1, vget_low_f32(bj), 1);
        r = vmlaq_lane_f32(r, a2, vget_high_f32(bj), 0);
        r = vmlaq_lane_f32(r, a3, vget_high_f32(bj), 1);
        vst1q_f32(&res[j * 4], r);
    }
#else
    for (int j = 0; j < 4; ++j) {
        float b0 = b[j * 4 + 0];
        float b1 = b[j * 4 + 1];
        float b2 = b[j * 4 + 2];
        float b3 = b[j * 4 + 3];
        for (int i = 0; i < 4; ++i) {
            res[j * 4 + i] = a[0 + i] * b0 + a[4 + i] * b1 + a[8 + i] * b2 + a[12 + i] * b3;
        }
    }
#endif
    (void)thunk_write_bytes(ctx, ctx->x[8], res, sizeof(res));
}

void va64_thunk_mtx4x4_mul_point3x4(Va64CpuCtx *ctx) {
    if (!ctx) return;
    float m[16];
    if (!thunk_read_bytes(ctx, ctx->x[0], m, sizeof(m))) {
        thunk_ret_vec3(ctx, 0.0f, 0.0f, 0.0f);
        return;
    }
    float px = ctx->v[0].f32[0], py = ctx->v[1].f32[0], pz = ctx->v[2].f32[0];
#if VA64_HAS_NEON
    float32x4_t r = vld1q_f32(&m[12]);
    r = vmlaq_n_f32(r, vld1q_f32(&m[0]), px);
    r = vmlaq_n_f32(r, vld1q_f32(&m[4]), py);
    r = vmlaq_n_f32(r, vld1q_f32(&m[8]), pz);
    float out[4];
    vst1q_f32(out, r);
    thunk_ret_vec3(ctx, out[0], out[1], out[2]);
#else
    thunk_ret_vec3(ctx,
                   m[0] * px + m[4] * py + m[8]  * pz + m[12],
                   m[1] * px + m[5] * py + m[9]  * pz + m[13],
                   m[2] * px + m[6] * py + m[10] * pz + m[14]);
#endif
}

void va64_thunk_mtx4x4_mul_vec3(Va64CpuCtx *ctx) {
    if (!ctx) return;
    float m[16];
    if (!thunk_read_bytes(ctx, ctx->x[0], m, sizeof(m))) {
        thunk_ret_vec3(ctx, 0.0f, 0.0f, 0.0f);
        return;
    }
    float vx = ctx->v[0].f32[0], vy = ctx->v[1].f32[0], vz = ctx->v[2].f32[0];
#if VA64_HAS_NEON
    float32x4_t r = vmulq_n_f32(vld1q_f32(&m[0]), vx);
    r = vmlaq_n_f32(r, vld1q_f32(&m[4]), vy);
    r = vmlaq_n_f32(r, vld1q_f32(&m[8]), vz);
    float out[4];
    vst1q_f32(out, r);
    thunk_ret_vec3(ctx, out[0], out[1], out[2]);
#else
    thunk_ret_vec3(ctx,
                   m[0] * vx + m[4] * vy + m[8]  * vz,
                   m[1] * vx + m[5] * vy + m[9]  * vz,
                   m[2] * vx + m[6] * vy + m[10] * vz);
#endif
}

void va64_thunk_mtx4x4_trs(Va64CpuCtx *ctx) {
    if (!ctx) return;
    float tx = ctx->v[0].f32[0], ty = ctx->v[1].f32[0], tz = ctx->v[2].f32[0];
    float qx = ctx->v[3].f32[0], qy = ctx->v[4].f32[0];
    float qz = ctx->v[5].f32[0], qw = ctx->v[6].f32[0];
    /* AAPCS64 Rule C.3: Vector3 `s` (3 floats) does not fit in remaining 1 FP reg (V7),
     * so the entire HFA is passed on the guest stack at [SP+0..SP+11]. */
    float s[3] = { 1.0f, 1.0f, 1.0f };
    (void)thunk_read_bytes(ctx, ctx->sp, s, sizeof(s));

    float len_sq = qx * qx + qy * qy + qz * qz + qw * qw;
    if (len_sq > 1e-12f) {
        if (fabsf(len_sq - 1.0f) > 1e-6f) {
            float inv = 1.0f / sqrtf(len_sq);
            qx *= inv; qy *= inv; qz *= inv; qw *= inv;
        }
    } else {
        qx = 0.0f; qy = 0.0f; qz = 0.0f; qw = 1.0f;
    }

    float xx = qx * qx, yy = qy * qy, zz = qz * qz;
    float xy = qx * qy, xz = qx * qz, yz = qy * qz;
    float wx = qw * qx, wy = qw * qy, wz = qw * qz;

    float m[16];
#if VA64_HAS_NEON
    float c0[4] = { 1.0f - 2.0f * (yy + zz), 2.0f * (xy + wz),        2.0f * (xz - wy),        0.0f };
    float c1[4] = { 2.0f * (xy - wz),        1.0f - 2.0f * (xx + zz), 2.0f * (yz + wx),        0.0f };
    float c2[4] = { 2.0f * (xz + wy),        2.0f * (yz - wx),        1.0f - 2.0f * (xx + yy), 0.0f };
    vst1q_f32(&m[0],  vmulq_n_f32(vld1q_f32(c0), s[0]));
    vst1q_f32(&m[4],  vmulq_n_f32(vld1q_f32(c1), s[1]));
    vst1q_f32(&m[8],  vmulq_n_f32(vld1q_f32(c2), s[2]));
#else
    m[0]  = (1.0f - 2.0f * (yy + zz)) * s[0];
    m[1]  = (2.0f * (xy + wz))        * s[0];
    m[2]  = (2.0f * (xz - wy))        * s[0];
    m[3]  = 0.0f;

    m[4]  = (2.0f * (xy - wz))        * s[1];
    m[5]  = (1.0f - 2.0f * (xx + zz)) * s[1];
    m[6]  = (2.0f * (yz + wx))        * s[1];
    m[7]  = 0.0f;

    m[8]  = (2.0f * (xz + wy))        * s[2];
    m[9]  = (2.0f * (yz - wx))        * s[2];
    m[10] = (1.0f - 2.0f * (xx + yy)) * s[2];
    m[11] = 0.0f;
#endif
    m[12] = tx;
    m[13] = ty;
    m[14] = tz;
    m[15] = 1.0f;

    (void)thunk_write_bytes(ctx, ctx->x[8], m, sizeof(m));
}

/* ============================================================================
 * 4. Managed-Runtime UTF-16 & Bulk Array Copy Thunks
 * ============================================================================ */

static bool thunk_bytes_equal_fast(const uint8_t *a, const uint8_t *b, size_t n) {
#if VA64_HAS_NEON
    size_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        uint8x16_t eq = vceqq_u8(vld1q_u8(a + i), vld1q_u8(b + i));
        uint8x8_t  lo = vand_u8(vget_low_u8(eq), vget_high_u8(eq));
        uint64_t   mask = 0ull;
        vst1_u8((uint8_t *)&mask, lo);
        if (mask != 0xFFFFFFFFFFFFFFFFull) return false;
    }
    if (i < n) {
        return memcmp(a + i, b + i, n - i) == 0;
    }
    return true;
#else
    return memcmp(a, b, n) == 0;
#endif
}

void va64_thunk_utf16_equals(Va64CpuCtx *ctx) {
    if (!ctx) return;
    uint64_t a     = ctx->x[0];
    uint64_t b     = ctx->x[1];
    size_t   chars = (size_t)ctx->x[2];
    if (chars == 0u || a == b) {
        ctx->x[0] = 1ull;
        return;
    }
    if (chars > (SIZE_MAX >> 1)) {
        ctx->x[0] = 0ull;
        return;
    }
    size_t rem = chars * 2u;
    while (rem > 0u) {
        size_t a_avail = 0u, b_avail = 0u;
        const uint8_t *pa = thunk_get_contiguous(ctx, a, rem, &a_avail);
        const uint8_t *pb = thunk_get_contiguous(ctx, b, rem, &b_avail);
        if (!pa || !pb || a_avail == 0u || b_avail == 0u) {
            ctx->x[0] = 0ull;
            return;
        }
        size_t step = (a_avail < b_avail) ? a_avail : b_avail;
        if (!thunk_bytes_equal_fast(pa, pb, step)) {
            ctx->x[0] = 0ull;
            return;
        }
        a   += (uint64_t)step;
        b   += (uint64_t)step;
        rem -= step;
    }
    ctx->x[0] = 1ull;
}

void va64_thunk_utf16_hash(Va64CpuCtx *ctx) {
    if (!ctx) return;
    uint64_t va    = ctx->x[0];
    size_t   chars = (size_t)ctx->x[1];
    uint32_t h     = 2166136261u; /* 32-bit FNV-1a offset basis */

    if (chars == 0u || chars > (SIZE_MAX >> 1)) {
        ctx->x[0] = (uint64_t)h;
        return;
    }

    size_t total_bytes = chars * 2u;
    size_t avail = 0u;
    const uint8_t *p = thunk_get_contiguous(ctx, va, total_bytes, &avail);
    if (__builtin_expect(p != NULL && avail == total_bytes, 1)) {
        for (size_t i = 0u; i < chars; ++i) {
            uint16_t ch = 0u;
            memcpy(&ch, p + i * 2u, sizeof(ch));
            h ^= (uint32_t)ch;
            h *= 16777619u;
        }
    } else {
        for (size_t i = 0u; i < chars; ++i) {
            uint16_t ch = va64_mem_ld16(ctx, va + (uint64_t)i * 2ull);
            h ^= (uint32_t)ch;
            h *= 16777619u;
        }
    }
    ctx->x[0] = (uint64_t)h;
}

void va64_thunk_block_copy(Va64CpuCtx *ctx) {
    if (!ctx) return;
    uint64_t src_base = ctx->x[0];
    int32_t  src_off  = (int32_t)ctx->x[1];
    uint64_t dst_base = ctx->x[2];
    int32_t  dst_off  = (int32_t)ctx->x[3];
    int32_t  count    = (int32_t)ctx->x[4];

    if (src_off < 0 || dst_off < 0 || count <= 0) return;
    thunk_guest_memmove(ctx,
                        dst_base + (uint64_t)(uint32_t)dst_off,
                        src_base + (uint64_t)(uint32_t)src_off,
                        (size_t)(uint32_t)count);
}

/* ============================================================================
 * 5. Symbol-Name Resolver, Introspection & Bulk Binder
 * ============================================================================ */

typedef struct {
    const char     *name;
    Va64HostThunkFn fn;
} Va64ThunkNameEntry;

/* Strictly sorted in ASCII (strcmp) order for O(log N) binary search. */
static const Va64ThunkNameEntry kThunkNameTable[] = {
    { "Buffer_BlockCopy",           va64_thunk_block_copy },
    { "Matrix4x4_Multiply",         va64_thunk_mtx4x4_mul },
    { "Matrix4x4_MultiplyPoint3x4", va64_thunk_mtx4x4_mul_point3x4 },
    { "Matrix4x4_MultiplyVector",   va64_thunk_mtx4x4_mul_vec3 },
    { "Matrix4x4_TRS",              va64_thunk_mtx4x4_trs },
    { "Quaternion_Multiply",        va64_thunk_quat_mul },
    { "Quaternion_Normalize",       va64_thunk_quat_normalize },
    { "Quaternion_RotateVec3",      va64_thunk_quat_rotate_vec3 },
    { "Quaternion_Slerp",           va64_thunk_quat_slerp },
    { "Vector3_Cross",              va64_thunk_vec3_cross },
    { "Vector3_Distance",           va64_thunk_vec3_distance },
    { "Vector3_Dot",                va64_thunk_vec3_dot },
    { "Vector3_Lerp",               va64_thunk_vec3_lerp },
    { "Vector3_Normalize",          va64_thunk_vec3_normalize },
    { "acosf",                      va64_thunk_acosf },
    { "asinf",                      va64_thunk_asinf },
    { "atan2",                      va64_thunk_atan2 },
    { "atan2f",                     va64_thunk_atan2f },
    { "atanf",                      va64_thunk_atanf },
    { "block_copy",                 va64_thunk_block_copy },
    { "ceil",                       va64_thunk_ceil },
    { "ceilf",                      va64_thunk_ceilf },
    { "cos",                        va64_thunk_cos },
    { "cosf",                       va64_thunk_cosf },
    { "exp",                        va64_thunk_exp },
    { "expf",                       va64_thunk_expf },
    { "floor",                      va64_thunk_floor },
    { "floorf",                     va64_thunk_floorf },
    { "fmodf",                      va64_thunk_fmodf },
    { "log",                        va64_thunk_log },
    { "log10f",                     va64_thunk_log10f },
    { "logf",                       va64_thunk_logf },
    { "memcmp",                     va64_thunk_memcmp },
    { "memcpy",                     va64_thunk_memcpy },
    { "memmove",                    va64_thunk_memmove },
    { "memset",                     va64_thunk_memset },
    { "mtx4x4_mul",                 va64_thunk_mtx4x4_mul },
    { "mtx4x4_mul_point3x4",        va64_thunk_mtx4x4_mul_point3x4 },
    { "mtx4x4_mul_vec3",            va64_thunk_mtx4x4_mul_vec3 },
    { "mtx4x4_trs",                 va64_thunk_mtx4x4_trs },
    { "pow",                        va64_thunk_pow },
    { "powf",                       va64_thunk_powf },
    { "quat_mul",                   va64_thunk_quat_mul },
    { "quat_normalize",             va64_thunk_quat_normalize },
    { "quat_rotate_vec3",           va64_thunk_quat_rotate_vec3 },
    { "quat_slerp",                 va64_thunk_quat_slerp },
    { "roundf",                     va64_thunk_roundf },
    { "sin",                        va64_thunk_sin },
    { "sinf",                       va64_thunk_sinf },
    { "sqrt",                       va64_thunk_sqrt },
    { "sqrtf",                      va64_thunk_sqrtf },
    { "strchr",                     va64_thunk_strchr },
    { "strcmp",                     va64_thunk_strcmp },
    { "strlen",                     va64_thunk_strlen },
    { "strncmp",                    va64_thunk_strncmp },
    { "strncpy",                    va64_thunk_strncpy },
    { "tanf",                       va64_thunk_tanf },
    { "utf16_equals",               va64_thunk_utf16_equals },
    { "utf16_hash",                 va64_thunk_utf16_hash },
    { "va64_block_copy",            va64_thunk_block_copy },
    { "va64_mtx4x4_mul",            va64_thunk_mtx4x4_mul },
    { "va64_mtx4x4_mul_point3x4",   va64_thunk_mtx4x4_mul_point3x4 },
    { "va64_mtx4x4_mul_vec3",       va64_thunk_mtx4x4_mul_vec3 },
    { "va64_mtx4x4_trs",            va64_thunk_mtx4x4_trs },
    { "va64_quat_mul",              va64_thunk_quat_mul },
    { "va64_quat_normalize",        va64_thunk_quat_normalize },
    { "va64_quat_rotate_vec3",      va64_thunk_quat_rotate_vec3 },
    { "va64_quat_slerp",            va64_thunk_quat_slerp },
    { "va64_utf16_equals",          va64_thunk_utf16_equals },
    { "va64_utf16_hash",            va64_thunk_utf16_hash },
    { "va64_vec3_cross",            va64_thunk_vec3_cross },
    { "va64_vec3_distance",         va64_thunk_vec3_distance },
    { "va64_vec3_dot",              va64_thunk_vec3_dot },
    { "va64_vec3_lerp",             va64_thunk_vec3_lerp },
    { "va64_vec3_normalize",        va64_thunk_vec3_normalize },
    { "vec3_cross",                 va64_thunk_vec3_cross },
    { "vec3_distance",              va64_thunk_vec3_distance },
    { "vec3_dot",                   va64_thunk_vec3_dot },
    { "vec3_lerp",                  va64_thunk_vec3_lerp },
    { "vec3_normalize",             va64_thunk_vec3_normalize }
};

#define VA64_THUNK_NAME_COUNT (sizeof(kThunkNameTable) / sizeof(kThunkNameTable[0]))

static Va64HostThunkFn thunk_bsearch_name(const char *name) {
    size_t lo = 0u;
    size_t hi = VA64_THUNK_NAME_COUNT;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        int cmp = strcmp(kThunkNameTable[mid].name, name);
        if (cmp == 0) return kThunkNameTable[mid].fn;
        if (cmp < 0) lo = mid + 1u;
        else hi = mid;
    }
    return NULL;
}

Va64HostThunkFn va64_thunks_resolve_name(const char *symbol_name) {
    if (!symbol_name || symbol_name[0] == '\0') return NULL;
    Va64HostThunkFn fn = thunk_bsearch_name(symbol_name);
    if (fn != NULL) return fn;
    /* Strip a single leading underscore (common ELF/Mach-O symbol prefix) */
    if (symbol_name[0] == '_' && symbol_name[1] != '\0' && symbol_name[1] != '_') {
        return thunk_bsearch_name(symbol_name + 1);
    }
    return NULL;
}

size_t va64_thunks_list_count(void) {
    return VA64_THUNK_NAME_COUNT;
}

const char *va64_thunks_list_name(size_t idx) {
    if (idx >= VA64_THUNK_NAME_COUNT) return NULL;
    return kThunkNameTable[idx].name;
}

size_t va64_thunks_build_table(const Va64ThunkSymbolBind *binds,
                               size_t count,
                               Va64FnEntry *out_entries,
                               size_t out_capacity) {
    if (!binds || count == 0u || !out_entries || out_capacity == 0u) return 0u;
    size_t written = 0u;
    for (size_t i = 0u; i < count; ++i) {
        Va64HostThunkFn fn = va64_thunks_resolve_name(binds[i].symbol_name);
        if (!fn) continue;
        uint64_t va = binds[i].guest_va;
        /* Binary search insertion point in sorted out_entries[0..written) */
        size_t lo = 0u, hi = written;
        while (lo < hi) {
            size_t mid = lo + ((hi - lo) >> 1);
            if (out_entries[mid].guest_va < va) lo = mid + 1u;
            else hi = mid;
        }
        if (lo < written && out_entries[lo].guest_va == va) {
            out_entries[lo].fn = fn; /* Newer bind overrides duplicate VA */
        } else if (written < out_capacity) {
            if (lo < written) {
                memmove(&out_entries[lo + 1u], &out_entries[lo],
                        (written - lo) * sizeof(Va64FnEntry));
            }
            out_entries[lo].guest_va = va;
            out_entries[lo].fn       = fn;
            written++;
        }
    }
    return written;
}

/* ABI-preserving external ownership registry for tables allocated by va64_thunks_bind_symbols */
typedef void (*Va64PrxShutdownHookFn)(Va64PrxManager *mgr);
extern void va64_prx_set_shutdown_hook(Va64PrxShutdownHookFn fn);

typedef struct Va64ThunkOwnedNode {
    Va64PrxManager             *mgr;
    Va64FnEntry                *entries;
    struct Va64ThunkOwnedNode  *next;
} Va64ThunkOwnedNode;

static volatile uint32_t     g_owned_lock = 0u;
static Va64ThunkOwnedNode   *g_owned_head = NULL;

static inline void owned_lock(void) {
    while (__atomic_test_and_set(&g_owned_lock, __ATOMIC_ACQUIRE)) {
    }
}

static inline void owned_unlock(void) {
    __atomic_clear(&g_owned_lock, __ATOMIC_RELEASE);
}

typedef struct {
    uint64_t     guest_va;
    Va64LiftedFn fn;
    size_t       order;
} Va64SortEntry;

static int cmp_sort_entry(const void *pa, const void *pb) {
    const Va64SortEntry *a = (const Va64SortEntry *)pa;
    const Va64SortEntry *b = (const Va64SortEntry *)pb;
    if (a->guest_va < b->guest_va) return -1;
    if (a->guest_va > b->guest_va) return 1;
    if (a->order < b->order) return -1;
    if (a->order > b->order) return 1;
    return 0;
}

size_t va64_thunks_bind_symbols(Va64PrxManager *mgr,
                                const Va64ThunkSymbolBind *binds,
                                size_t count) {
    if (!mgr || !binds || count == 0u) return 0u;

    size_t matched = 0u;
    for (size_t i = 0u; i < count; ++i) {
        if (va64_thunks_resolve_name(binds[i].symbol_name) != NULL) {
            matched++;
        }
    }
    if (matched == 0u) return 0u;

    size_t existing = (mgr->thunk_table != NULL) ? (size_t)mgr->thunk_count : 0u;
    size_t total    = existing + matched;
    if (total > (size_t)UINT32_MAX) return 0u;

    Va64SortEntry *tmp = (Va64SortEntry *)malloc(total * sizeof(Va64SortEntry));
    if (!tmp) return 0u;

    size_t pos = 0u;
    for (size_t i = 0u; i < existing; ++i) {
        tmp[pos].guest_va = mgr->thunk_table[i].guest_va;
        tmp[pos].fn       = mgr->thunk_table[i].fn;
        tmp[pos].order    = pos;
        pos++;
    }
    for (size_t i = 0u; i < count; ++i) {
        Va64HostThunkFn fn = va64_thunks_resolve_name(binds[i].symbol_name);
        if (!fn) continue;
        tmp[pos].guest_va = binds[i].guest_va;
        tmp[pos].fn       = fn;
        tmp[pos].order    = pos;
        pos++;
    }

    qsort(tmp, pos, sizeof(Va64SortEntry), cmp_sort_entry);

    Va64FnEntry *new_table = (Va64FnEntry *)malloc(pos * sizeof(Va64FnEntry));
    if (!new_table) {
        free(tmp);
        return 0u;
    }

    /* Compact duplicates, keeping highest `order` (newer override wins) */
    uint32_t final_count = 0u;
    for (size_t i = 0u; i < pos; ++i) {
        if (final_count > 0u && new_table[final_count - 1u].guest_va == tmp[i].guest_va) {
            new_table[final_count - 1u].fn = tmp[i].fn;
        } else {
            new_table[final_count].guest_va = tmp[i].guest_va;
            new_table[final_count].fn       = tmp[i].fn;
            final_count++;
        }
    }
    free(tmp);

    /* Publish new table into mgr before freeing any previously owned table */
    Va64FnEntry *old_owned = NULL;
    owned_lock();
    Va64ThunkOwnedNode *node = g_owned_head;
    while (node != NULL && node->mgr != mgr) {
        node = node->next;
    }
    if (!node) {
        node = (Va64ThunkOwnedNode *)malloc(sizeof(Va64ThunkOwnedNode));
        if (!node) {
            owned_unlock();
            free(new_table);
            return 0u;
        }
        node->mgr     = mgr;
        node->entries = new_table;
        node->next    = g_owned_head;
        g_owned_head  = node;
    } else {
        old_owned     = node->entries;
        node->entries = new_table;
    }
    va64_prx_set_shutdown_hook(va64_thunks_unbind_all);
    (void)va64_prx_register_thunks(mgr, new_table, final_count);
    owned_unlock();

    if (old_owned != NULL) {
        free(old_owned);
    }
    return matched;
}

void va64_thunks_unbind_all(Va64PrxManager *mgr) {
    if (!mgr) return;
    Va64FnEntry *to_free = NULL;
    owned_lock();
    Va64ThunkOwnedNode **pp = &g_owned_head;
    while (*pp != NULL) {
        if ((*pp)->mgr == mgr) {
            Va64ThunkOwnedNode *victim = *pp;
            *pp = victim->next;
            to_free = victim->entries;
            if (mgr->thunk_table == victim->entries) {
                (void)va64_prx_register_thunks(mgr, NULL, 0u);
            }
            free(victim);
            break;
        }
        pp = &(*pp)->next;
    }
    owned_unlock();
    if (to_free != NULL) {
        free(to_free);
    }
}
