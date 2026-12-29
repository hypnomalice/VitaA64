/* SPDX-License-Identifier: MIT */
#ifndef VITAA64_THUNKS_H
#define VITAA64_THUNKS_H

#include "vitaa64_prx.h"
#include "vitaa64_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Host-thunk callback signature (identical to Va64LiftedFn for lockless PRX thunk dispatch). */
typedef Va64LiftedFn Va64HostThunkFn;

/** Guest-VA to symbol-name binding descriptor for bulk host-thunk registration. */
typedef struct {
    uint64_t    guest_va;
    const char *symbol_name;
} Va64ThunkSymbolBind;

/* ============================================================================
 * 1. Memory & C String Host Thunks (AAPCS64 X0..X2 -> X0)
 *    Safe across arbitrary guest VA ranges: uses flat-bias / stack-window
 *    single-call fast paths when contiguous, and chunked segment translation
 *    across 4 KiB page and non-contiguous segment boundaries.
 * ============================================================================ */

/** `void *memcpy(void *dst, const void *src, size_t n)` — X0=dst, X1=src, X2=n -> X0=dst */
void va64_thunk_memcpy(Va64CpuCtx *ctx);

/** `void *memmove(void *dst, const void *src, size_t n)` — X0=dst, X1=src, X2=n -> X0=dst */
void va64_thunk_memmove(Va64CpuCtx *ctx);

/** `void *memset(void *dst, int c, size_t n)` — X0=dst, W1=c, X2=n -> X0=dst */
void va64_thunk_memset(Va64CpuCtx *ctx);

/** `int memcmp(const void *s1, const void *s2, size_t n)` — X0=s1, X1=s2, X2=n -> W0/X0 */
void va64_thunk_memcmp(Va64CpuCtx *ctx);

/** `size_t strlen(const char *s)` — X0=s -> X0=len */
void va64_thunk_strlen(Va64CpuCtx *ctx);

/** `int strcmp(const char *s1, const char *s2)` — X0=s1, X1=s2 -> W0/X0 */
void va64_thunk_strcmp(Va64CpuCtx *ctx);

/** `int strncmp(const char *s1, const char *s2, size_t n)` — X0=s1, X1=s2, X2=n -> W0/X0 */
void va64_thunk_strncmp(Va64CpuCtx *ctx);

/** `char *strchr(const char *s, int c)` — X0=s, W1=c -> X0=guest_va or 0 */
void va64_thunk_strchr(Va64CpuCtx *ctx);

/** `char *strncpy(char *dst, const char *src, size_t n)` — X0=dst, X1=src, X2=n -> X0=dst */
void va64_thunk_strncpy(Va64CpuCtx *ctx);

/* ============================================================================
 * 2. Scalar Math Host Thunks (AAPCS64 V0..V1 -> V0, upper lanes zeroed)
 * ============================================================================ */

/* Single-precision FP32 (S0 [, S1] -> S0) */
void va64_thunk_sinf(Va64CpuCtx *ctx);
void va64_thunk_cosf(Va64CpuCtx *ctx);
void va64_thunk_tanf(Va64CpuCtx *ctx);
void va64_thunk_asinf(Va64CpuCtx *ctx);
void va64_thunk_acosf(Va64CpuCtx *ctx);
void va64_thunk_atanf(Va64CpuCtx *ctx);
void va64_thunk_atan2f(Va64CpuCtx *ctx);
void va64_thunk_sqrtf(Va64CpuCtx *ctx);
void va64_thunk_expf(Va64CpuCtx *ctx);
void va64_thunk_logf(Va64CpuCtx *ctx);
void va64_thunk_log10f(Va64CpuCtx *ctx);
void va64_thunk_powf(Va64CpuCtx *ctx);
void va64_thunk_fmodf(Va64CpuCtx *ctx);
void va64_thunk_floorf(Va64CpuCtx *ctx);
void va64_thunk_ceilf(Va64CpuCtx *ctx);
void va64_thunk_roundf(Va64CpuCtx *ctx);

/* Double-precision FP64 (D0 [, D1] -> D0) */
void va64_thunk_sin(Va64CpuCtx *ctx);
void va64_thunk_cos(Va64CpuCtx *ctx);
void va64_thunk_sqrt(Va64CpuCtx *ctx);
void va64_thunk_pow(Va64CpuCtx *ctx);
void va64_thunk_atan2(Va64CpuCtx *ctx);
void va64_thunk_exp(Va64CpuCtx *ctx);
void va64_thunk_log(Va64CpuCtx *ctx);
void va64_thunk_floor(Va64CpuCtx *ctx);
void va64_thunk_ceil(Va64CpuCtx *ctx);

/* ============================================================================
 * 3. Engine Vector3, Quaternion & Matrix4x4 Host Thunks
 *    ARMv7 NEON-accelerated with clean C11 fallback on host.
 *    Follows exact AAPCS64 HFA and indirect-result (X8) rules:
 *      - Vector3    = HFA of 3 float (S(n)..S(n+2))
 *      - Quaternion = HFA of 4 float (S(n)..S(n+3)), layout (x, y, z, w)
 *      - Matrix4x4  = 16 float (64B, column-major), passed by guest ptr & returned via X8
 * ============================================================================ */

/** `float vec3_dot(Vec3 a, Vec3 b)` — V0..V2=a, V3..V5=b -> S0 */
void va64_thunk_vec3_dot(Va64CpuCtx *ctx);

/** `Vec3 vec3_cross(Vec3 a, Vec3 b)` — V0..V2=a, V3..V5=b -> V0..V2 */
void va64_thunk_vec3_cross(Va64CpuCtx *ctx);

/** `Vec3 vec3_normalize(Vec3 a)` — V0..V2=a -> V0..V2 (zero vector if |a|^2 <= 1e-12) */
void va64_thunk_vec3_normalize(Va64CpuCtx *ctx);

/** `Vec3 vec3_lerp(Vec3 a, Vec3 b, float t)` — V0..V2=a, V3..V5=b, S6=t (clamped [0,1]) -> V0..V2 */
void va64_thunk_vec3_lerp(Va64CpuCtx *ctx);

/** `float vec3_distance(Vec3 a, Vec3 b)` — V0..V2=a, V3..V5=b -> S0 */
void va64_thunk_vec3_distance(Va64CpuCtx *ctx);

/** `Quat quat_mul(Quat a, Quat b)` — V0..V3=a, V4..V7=b -> V0..V3 */
void va64_thunk_quat_mul(Va64CpuCtx *ctx);

/** `Quat quat_normalize(Quat q)` — V0..V3=q -> V0..V3 (identity (0,0,0,1) if |q|^2 <= 1e-12) */
void va64_thunk_quat_normalize(Va64CpuCtx *ctx);

/** `Quat quat_slerp(Quat a, Quat b, float t)` — V0..V3=a, V4..V7=b, [SP+0]=t (clamped [0,1]) -> V0..V3 */
void va64_thunk_quat_slerp(Va64CpuCtx *ctx);

/** `Vec3 quat_rotate_vec3(Quat q, Vec3 p)` — V0..V3=q, V4..V6=p -> V0..V2 */
void va64_thunk_quat_rotate_vec3(Va64CpuCtx *ctx);

/** `Mtx4x4 mtx4x4_mul(Mtx4x4 a, Mtx4x4 b)` — X0=&a, X1=&b, X8=&out (column-major, alias-safe) */
void va64_thunk_mtx4x4_mul(Va64CpuCtx *ctx);

/** `Vec3 mtx4x4_mul_point3x4(const Mtx4x4 *m, Vec3 p)` — X0=m, V0..V2=p -> V0..V2 */
void va64_thunk_mtx4x4_mul_point3x4(Va64CpuCtx *ctx);

/** `Vec3 mtx4x4_mul_vec3(const Mtx4x4 *m, Vec3 v)` — X0=m, V0..V2=v -> V0..V2 */
void va64_thunk_mtx4x4_mul_vec3(Va64CpuCtx *ctx);

/** `Mtx4x4 mtx4x4_trs(Vec3 pos, Quat q, Vec3 s)` — V0..V2=pos, V3..V6=q, [SP+0..11]=s, X8=&out */
void va64_thunk_mtx4x4_trs(Va64CpuCtx *ctx);

/* ============================================================================
 * 4. Managed-Runtime String & Bulk Array Copy Thunks
 * ============================================================================ */

/** `int utf16_equals(const uint16_t *a, const uint16_t *b, size_t count)` — X0=a, X1=b, X2=chars -> X0={0,1} */
void va64_thunk_utf16_equals(Va64CpuCtx *ctx);

/** `uint32_t utf16_hash(const uint16_t *s, size_t count)` — X0=s, X1=chars -> W0 (32-bit FNV-1a per code unit) */
void va64_thunk_utf16_hash(Va64CpuCtx *ctx);

/** `void block_copy(const void *src, int32_t src_off, void *dst, int32_t dst_off, int32_t count)` — X0..X4 */
void va64_thunk_block_copy(Va64CpuCtx *ctx);

/* ============================================================================
 * 5. Symbol-Name Resolver, Introspection & Bulk Binder
 * ============================================================================ */

/**
 * Resolve a symbol name (or supported alias, optionally with a single leading '_')
 * to its native host thunk function via binary search. Returns NULL if unrecognized.
 */
Va64HostThunkFn va64_thunks_resolve_name(const char *symbol_name);

/**
 * Resolve and bind every recognized symbol in `binds[0..count-1]` into `mgr`'s
 * always-resident host-thunk table (sorted ascending by guest_va).
 * Merges with any existing thunks on `mgr` (newer binds override duplicate guest VAs).
 * Owned table storage is automatically released by `va64_prx_shutdown(mgr)` or
 * `va64_thunks_unbind_all(mgr)`. Returns the count of matched symbols bound.
 */
size_t va64_thunks_bind_symbols(Va64PrxManager *mgr,
                                const Va64ThunkSymbolBind *binds,
                                size_t count);

/**
 * Zero-allocation builder: resolves `binds[0..count-1]` into caller-supplied
 * `out_entries[0..out_capacity-1]`, sorted ascending by guest_va and deduplicated.
 * Returns the number of entries written (ready for `va64_prx_register_thunks()`).
 */
size_t va64_thunks_build_table(const Va64ThunkSymbolBind *binds,
                               size_t count,
                               Va64FnEntry *out_entries,
                               size_t out_capacity);

/** Release any host-thunk table storage allocated by `va64_thunks_bind_symbols()` for `mgr`. */
void va64_thunks_unbind_all(Va64PrxManager *mgr);

/** Total number of supported symbol names & aliases in the resolver table. */
size_t va64_thunks_list_count(void);

/** Return the `idx`-th supported symbol name (sorted ascending), or NULL if out of range. */
const char *va64_thunks_list_name(size_t idx);

#ifdef __cplusplus
}
#endif

#endif /* VITAA64_THUNKS_H */
