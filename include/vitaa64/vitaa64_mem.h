/* SPDX-License-Identifier: MIT */
#ifndef VITAA64_MEM_H
#define VITAA64_MEM_H

#include "vitaa64_arena.h"
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Safe unaligned guest memory loads/stores via VitaA64's 4 KiB software TLB.
 * Uses memcpy so GCC compiles to optimal ARMv7 LDR/STR/LDRD/STRD with zero strict-aliasing UB. */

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
