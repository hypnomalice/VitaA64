/* SPDX-License-Identifier: MIT */
#ifndef VITAA64_MEM_H
#define VITAA64_MEM_H

#include "vitaa64_arena.h"
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Out-of-line compact memory & atomic helpers (Thumb-2 code-size optimized)
 * Parameter ordering `(ctx, u32_arg, u64_va)` packs cleanly into ARM EABI r0, r1, r2:r3
 * with zero stack spills. Thread-safe via per-ctx 4 KiB TLB.
 * ============================================================================ */

uint8_t    va64_mem_ld8(Va64CpuCtx *ctx, uint64_t va);
uint16_t   va64_mem_ld16(Va64CpuCtx *ctx, uint64_t va);
uint32_t   va64_mem_ld32(Va64CpuCtx *ctx, uint64_t va);
uint64_t   va64_mem_ld64(Va64CpuCtx *ctx, uint64_t va);
int64_t    va64_mem_lds8(Va64CpuCtx *ctx, uint64_t va);
int64_t    va64_mem_lds16(Va64CpuCtx *ctx, uint64_t va);
int64_t    va64_mem_lds32(Va64CpuCtx *ctx, uint64_t va);
float      va64_mem_ldf32(Va64CpuCtx *ctx, uint64_t va);
double     va64_mem_ldf64(Va64CpuCtx *ctx, uint64_t va);
Va64Vec128 va64_mem_ld128(Va64CpuCtx *ctx, uint64_t va);

void va64_mem_st8(Va64CpuCtx *ctx, uint32_t v, uint64_t va);
void va64_mem_st16(Va64CpuCtx *ctx, uint32_t v, uint64_t va);
void va64_mem_st32(Va64CpuCtx *ctx, uint32_t v, uint64_t va);
void va64_mem_st64(Va64CpuCtx *ctx, uint64_t va, uint64_t v);
void va64_mem_st64_r(Va64CpuCtx *ctx, uint32_t rt, uint64_t va);
void va64_mem_stf32(Va64CpuCtx *ctx, float f, uint64_t va);
void va64_mem_stf64(Va64CpuCtx *ctx, uint64_t va, double d);
void va64_mem_st128_v(Va64CpuCtx *ctx, uint32_t vt, uint64_t va);
void va64_mem_ld128_v(Va64CpuCtx *ctx, uint32_t vt, uint64_t va);

/* Pair load/store helpers (regs = rt | (rt2 << 8); 31 = XZR). Single TLB lookup on same page. */
void va64_mem_ldp64(Va64CpuCtx *ctx, uint32_t regs, uint64_t va);
void va64_mem_stp64(Va64CpuCtx *ctx, uint32_t regs, uint64_t va);
void va64_mem_ldp32(Va64CpuCtx *ctx, uint32_t regs, uint64_t va);
void va64_mem_ldpsw(Va64CpuCtx *ctx, uint32_t regs, uint64_t va);
void va64_mem_stp32(Va64CpuCtx *ctx, uint32_t regs, uint64_t va);
void va64_mem_ldp_v(Va64CpuCtx *ctx, uint32_t regs_and_opc, uint64_t va);
void va64_mem_stp_v(Va64CpuCtx *ctx, uint32_t regs_and_opc, uint64_t va);

/* Real AArch64 exclusive / acquire-release atomic memory operations (Cortex-A9 ldrex/strex). */
uint64_t va64_mem_ldxr(Va64CpuCtx *ctx, uint32_t size, uint64_t va);
uint32_t va64_mem_stxr(Va64CpuCtx *ctx, uint32_t size, uint64_t va, uint64_t val);
uint64_t va64_mem_ldar(Va64CpuCtx *ctx, uint32_t size, uint64_t va);
void     va64_mem_stlr(Va64CpuCtx *ctx, uint32_t size, uint64_t va, uint64_t val);
void     va64_mem_ldxp(Va64CpuCtx *ctx, uint32_t regs_and_sf, uint64_t va);
uint32_t va64_mem_stxp(Va64CpuCtx *ctx, uint32_t regs_and_sf, uint64_t va);

/* ============================================================================
 * Legacy inline arena-only load/store helpers (for direct host/kernel usage)
 * ============================================================================ */

static inline uint8_t va64_ld8(Va64Arena *arena, uint64_t va) {
    const void *p = va64_arena_translate_fast(arena, va);
    if (!p) return 0u;
    uint8_t v = 0u;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint16_t va64_ld16(Va64Arena *arena, uint64_t va) {
    const void *p = va64_arena_translate_fast(arena, va);
    if (!p) return 0u;
    uint16_t v = 0u;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint32_t va64_ld32(Va64Arena *arena, uint64_t va) {
    const void *p = va64_arena_translate_fast(arena, va);
    if (!p) return 0u;
    uint32_t v = 0u;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint64_t va64_ld64(Va64Arena *arena, uint64_t va) {
    const void *p = va64_arena_translate_fast(arena, va);
    if (!p) return 0u;
    uint64_t v = 0u;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline int8_t  va64_lds8(Va64Arena *arena, uint64_t va)  { return (int8_t)va64_ld8(arena, va); }
static inline int16_t va64_lds16(Va64Arena *arena, uint64_t va) { return (int16_t)va64_ld16(arena, va); }
static inline int32_t va64_lds32(Va64Arena *arena, uint64_t va) { return (int32_t)va64_ld32(arena, va); }

static inline float va64_ldf32(Va64Arena *arena, uint64_t va) {
    uint32_t u = va64_ld32(arena, va);
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline double va64_ldf64(Va64Arena *arena, uint64_t va) {
    uint64_t u = va64_ld64(arena, va);
    double d = 0.0;
    memcpy(&d, &u, sizeof(d));
    return d;
}

static inline Va64Vec128 va64_ld128(Va64Arena *arena, uint64_t va) {
    Va64Vec128 v;
    memset(&v, 0, sizeof(v));
    const void *p = va64_arena_translate_fast(arena, va);
    if (p) memcpy(&v, p, sizeof(v));
    return v;
}

static inline void va64_st8(Va64Arena *arena, uint64_t va, uint8_t v) {
    void *p = va64_arena_translate_fast(arena, va);
    if (p) memcpy(p, &v, sizeof(v));
}

static inline void va64_st16(Va64Arena *arena, uint64_t va, uint16_t v) {
    void *p = va64_arena_translate_fast(arena, va);
    if (p) memcpy(p, &v, sizeof(v));
}

static inline void va64_st32(Va64Arena *arena, uint64_t va, uint32_t v) {
    void *p = va64_arena_translate_fast(arena, va);
    if (p) memcpy(p, &v, sizeof(v));
}

static inline void va64_st64(Va64Arena *arena, uint64_t va, uint64_t v) {
    void *p = va64_arena_translate_fast(arena, va);
    if (p) memcpy(p, &v, sizeof(v));
}

static inline void va64_stf32(Va64Arena *arena, uint64_t va, float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(u));
    va64_st32(arena, va, u);
}

static inline void va64_stf64(Va64Arena *arena, uint64_t va, double d) {
    uint64_t u = 0u;
    memcpy(&u, &d, sizeof(u));
    va64_st64(arena, va, u);
}

static inline void va64_st128(Va64Arena *arena, uint64_t va, Va64Vec128 v) {
    void *p = va64_arena_translate_fast(arena, va);
    if (p) memcpy(p, &v, sizeof(v));
}

#ifdef __cplusplus
}
#endif

#endif /* VITAA64_MEM_H */
