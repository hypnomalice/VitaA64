/* SPDX-License-Identifier: MIT */
#ifndef VITAA64_TYPES_H
#define VITAA64_TYPES_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VITAA64_VERSION_MAJOR 1
#define VITAA64_VERSION_MINOR 0
#define VITAA64_VERSION_PATCH 0

#define VA64_MAX_SEGMENTS      16u
#define VA64_TLB_ENTRIES       256u /* Direct-mapped 4 KiB page TLB (power of 2) */
#define VA64_TLB_PAGE_SHIFT    12u
#define VA64_TLB_PAGE_SIZE     (1u << VA64_TLB_PAGE_SHIFT)
#define VA64_MAX_SHARDS        64u
#define VA64_DEFAULT_MAX_LOADED_SHARDS 4u

/* AArch64 PSTATE NZCV flag bits (stored in bits [31:28], matching hardware NZCV register) */
#define VA64_FLAG_N  (1u << 31)
#define VA64_FLAG_Z  (1u << 30)
#define VA64_FLAG_C  (1u << 29)
#define VA64_FLAG_V  (1u << 28)

typedef enum {
    VA64_OK = 0,
    VA64_ERR_INVALID_ARG = -1,
    VA64_ERR_NOT_FOUND = -2,
    VA64_ERR_FULL = -3,
    VA64_ERR_OUT_OF_MEMORY = -4,
    VA64_ERR_PRX_LOAD = -5,
    VA64_ERR_UNMAPPED = -6
} Va64Result;

/* AArch64 4-bit condition codes (cond[3:0]) */
typedef enum {
    VA64_COND_EQ = 0x0u, VA64_COND_NE = 0x1u,
    VA64_COND_CS = 0x2u, VA64_COND_CC = 0x3u,
    VA64_COND_MI = 0x4u, VA64_COND_PL = 0x5u,
    VA64_COND_VS = 0x6u, VA64_COND_VC = 0x7u,
    VA64_COND_HI = 0x8u, VA64_COND_LS = 0x9u,
    VA64_COND_GE = 0xAu, VA64_COND_LT = 0xBu,
    VA64_COND_GT = 0xCu, VA64_COND_LE = 0xDu,
    VA64_COND_AL = 0xEu, VA64_COND_NV = 0xFu
} Va64Cond;

/* 128-bit AArch64 SIMD/FP register (V0..V31) */
typedef union {
    uint8_t  u8[16];
    int8_t   s8[16];
    uint16_t u16[8];
    int16_t  s16[8];
    uint32_t u32[4];
    int32_t  s32[4];
    uint64_t u64[2];
    int64_t  s64[2];
    float    f32[4];
    double   f64[2];
} Va64Vec128;

typedef struct Va64Arena Va64Arena;
typedef struct Va64PrxManager Va64PrxManager;

/* Complete AArch64 thread execution context */
typedef struct {
    uint64_t        x[31];      /* X0..X30 (X30 = LR; XZR is always 0) */
    uint64_t        sp;         /* SP_EL0 */
    uint64_t        pc;         /* Guest PC (used for indirect branches & diagnostics) */
    uint32_t        nzcv;       /* PSTATE flags in bits [31:28] */
    uint32_t        fpcr;
    uint32_t        fpsr;
    uint32_t        reserved;
    uint64_t        tpidr_el0;  /* Thread-local storage pointer (Bionic/glibc/IL2CPP TLS) */
    Va64Vec128      v[32];      /* V0..V31 128-bit ASIMD registers */
    Va64Arena      *arena;      /* Active 64->32 segmented pointer arena */
    Va64PrxManager *prx;        /* Active demand-paged PRX shard manager (optional) */
} Va64CpuCtx;

/** Signature of a statically lifted AArch64 guest function compiled for ARMv7/Thumb-2. */
typedef void (*Va64LiftedFn)(Va64CpuCtx *ctx);

#ifdef __cplusplus
}
#endif

#endif /* VITAA64_TYPES_H */
