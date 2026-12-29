/* SPDX-License-Identifier: MIT */
#include "vitaa64/vitaa64.h"
#include "va64_test.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static bool near_f32(float a, float b, float eps) {
    return fabsf(a - b) <= eps;
}

static bool near_f64(double a, double b, double eps) {
    return fabs(a - b) <= eps;
}

static void set_vec3(Va64CpuCtx *ctx, int base, float x, float y, float z) {
    va64_vset_f32(&ctx->v[base + 0], x);
    va64_vset_f32(&ctx->v[base + 1], y);
    va64_vset_f32(&ctx->v[base + 2], z);
}

static void set_quat(Va64CpuCtx *ctx, int base, float x, float y, float z, float w) {
    va64_vset_f32(&ctx->v[base + 0], x);
    va64_vset_f32(&ctx->v[base + 1], y);
    va64_vset_f32(&ctx->v[base + 2], z);
    va64_vset_f32(&ctx->v[base + 3], w);
}

static uint32_t ref_utf16_fnv1a(const uint16_t *s, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0u; i < n; ++i) {
        h ^= (uint32_t)s[i];
        h *= 16777619u;
    }
    return h;
}

static void test_memory_and_strings(void) {
    uint8_t *heap = (uint8_t *)calloc(1u, 65536u);
    VA64_CHECK(heap != NULL);

    /* Two adjacent non-contiguous host buffers mapped contiguously in guest VA space */
    uint8_t seg_a[64];
    uint8_t seg_b[64];
    memset(seg_a, 0, sizeof(seg_a));
    memset(seg_b, 0, sizeof(seg_b));

    Va64Arena arena;
    const uint64_t heap_va = 0x0000007000000000ull;
    const uint64_t seg_va  = 0x0000006000001000ull;
    va64_arena_init(&arena, heap_va);
    VA64_CHECK(va64_arena_map(&arena, heap_va, heap, 65536u, 3u) == VA64_OK);
    VA64_CHECK(va64_arena_map(&arena, seg_va,       seg_a, sizeof(seg_a), 3u) == VA64_OK);
    VA64_CHECK(va64_arena_map(&arena, seg_va + 64u, seg_b, sizeof(seg_b), 3u) == VA64_OK);

    Va64CpuCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.arena = &arena;
    ctx.sp    = heap_va + 0xE000u;

    /* 1. Flat-window memset / memcpy / memcmp */
    ctx.x[0] = heap_va + 0x100u;
    ctx.x[1] = 0xABu;
    ctx.x[2] = 512u;
    va64_thunk_memset(&ctx);
    VA64_CHECK(ctx.x[0] == heap_va + 0x100u);
    for (size_t i = 0u; i < 512u; ++i) VA64_CHECK(heap[0x100u + i] == 0xABu);

    for (size_t i = 0u; i < 300u; ++i) heap[0x400u + i] = (uint8_t)((i * 7u + 3u) & 0xFFu);
    ctx.x[0] = heap_va + 0x800u;
    ctx.x[1] = heap_va + 0x400u;
    ctx.x[2] = 300u;
    va64_thunk_memcpy(&ctx);
    VA64_CHECK(ctx.x[0] == heap_va + 0x800u);
    VA64_CHECK(memcmp(heap + 0x800u, heap + 0x400u, 300u) == 0);

    ctx.x[0] = heap_va + 0x800u;
    ctx.x[1] = heap_va + 0x400u;
    ctx.x[2] = 300u;
    va64_thunk_memcmp(&ctx);
    VA64_CHECK(ctx.x[0] == 0ull);

    heap[0x800u + 150u] = (uint8_t)(heap[0x400u + 150u] + 1u);
    if (heap[0x800u + 150u] == 0u) heap[0x800u + 150u] = 255u;
    heap[0x400u + 150u] = 10u;
    heap[0x800u + 150u] = 20u;
    ctx.x[0] = heap_va + 0x800u;
    ctx.x[1] = heap_va + 0x400u;
    ctx.x[2] = 300u;
    va64_thunk_memcmp(&ctx);
    VA64_CHECK((int32_t)ctx.x[0] > 0);

    /* 2. Overlapping memmove (forward & backward) inside flat window */
    for (size_t i = 0u; i < 64u; ++i) heap[0x1000u + i] = (uint8_t)i;
    /* Backward overlap: dst > src */
    ctx.x[0] = heap_va + 0x1008u;
    ctx.x[1] = heap_va + 0x1000u;
    ctx.x[2] = 48u;
    va64_thunk_memmove(&ctx);
    for (size_t i = 0u; i < 48u; ++i) VA64_CHECK(heap[0x1008u + i] == (uint8_t)i);
    /* Forward overlap: dst < src */
    ctx.x[0] = heap_va + 0x1004u;
    ctx.x[1] = heap_va + 0x1008u;
    ctx.x[2] = 48u;
    va64_thunk_memmove(&ctx);
    for (size_t i = 0u; i < 48u; ++i) VA64_CHECK(heap[0x1004u + i] == (uint8_t)i);

    /* 3. Cross-segment memset / memcpy / overlapping memmove across seg_a -> seg_b */
    ctx.x[0] = seg_va + 48u;
    ctx.x[1] = 0x5Au;
    ctx.x[2] = 32u; /* 16 bytes in seg_a + 16 bytes in seg_b */
    va64_thunk_memset(&ctx);
    for (size_t i = 48u; i < 64u; ++i) VA64_CHECK(seg_a[i] == 0x5Au);
    for (size_t i = 0u;  i < 16u; ++i) VA64_CHECK(seg_b[i] == 0x5Au);

    /* Fill [seg_va + 32 .. seg_va + 80) with 0..47, then backward-overlap memmove by +12 */
    for (size_t i = 0u; i < 32u; ++i) seg_a[32u + i] = (uint8_t)i;
    for (size_t i = 0u; i < 16u; ++i) seg_b[i]       = (uint8_t)(32u + i);
    ctx.x[0] = seg_va + 44u;
    ctx.x[1] = seg_va + 32u;
    ctx.x[2] = 48u; /* spans seg_a [44..64) and seg_b [0..28) */
    va64_thunk_memmove(&ctx);
    VA64_CHECK(ctx.x[0] == seg_va + 44u);
    for (size_t i = 0u; i < 20u; ++i) VA64_CHECK(seg_a[44u + i] == (uint8_t)i);
    for (size_t i = 0u; i < 28u; ++i) VA64_CHECK(seg_b[i]       == (uint8_t)(20u + i));

    /* Cross-segment forward-overlap memmove back by -8 */
    ctx.x[0] = seg_va + 36u;
    ctx.x[1] = seg_va + 44u;
    ctx.x[2] = 48u;
    va64_thunk_memmove(&ctx);
    for (size_t i = 0u; i < 28u; ++i) VA64_CHECK(seg_a[36u + i] == (uint8_t)i);
    for (size_t i = 0u; i < 20u; ++i) VA64_CHECK(seg_b[i]       == (uint8_t)(28u + i));

    /* Cross-segment memcmp */
    ctx.x[0] = heap_va + 0x2000u;
    ctx.x[1] = seg_va + 36u;
    ctx.x[2] = 48u;
    va64_thunk_memcpy(&ctx);
    ctx.x[0] = heap_va + 0x2000u;
    ctx.x[1] = seg_va + 36u;
    ctx.x[2] = 48u;
    va64_thunk_memcmp(&ctx);
    VA64_CHECK(ctx.x[0] == 0ull);

    /* 4. String thunks across segment boundary (seg_a[56..63] + seg_b[0..15]) */
    const char *msg = "Hello, VitaA64 Thunks!";
    size_t msg_len = strlen(msg);
    memcpy(seg_a + 56u, msg, 8u);
    memcpy(seg_b,       msg + 8u, msg_len - 8u + 1u);
    memcpy(heap + 0x3000u, msg, msg_len + 1u);

    ctx.x[0] = seg_va + 56u;
    va64_thunk_strlen(&ctx);
    VA64_CHECK(ctx.x[0] == (uint64_t)msg_len);

    ctx.x[0] = seg_va + 56u;
    ctx.x[1] = heap_va + 0x3000u;
    va64_thunk_strcmp(&ctx);
    VA64_CHECK(ctx.x[0] == 0ull);

    heap[0x3000u + 10u] = 'z';
    ctx.x[0] = seg_va + 56u;
    ctx.x[1] = heap_va + 0x3000u;
    va64_thunk_strcmp(&ctx);
    VA64_CHECK((int32_t)ctx.x[0] < 0);

    ctx.x[0] = seg_va + 56u;
    ctx.x[1] = heap_va + 0x3000u;
    ctx.x[2] = 10u; /* identical prefix before index 10 */
    va64_thunk_strncmp(&ctx);
    VA64_CHECK(ctx.x[0] == 0ull);

    ctx.x[0] = seg_va + 56u;
    ctx.x[1] = heap_va + 0x3000u;
    ctx.x[2] = 11u;
    va64_thunk_strncmp(&ctx);
    VA64_CHECK((int32_t)ctx.x[0] < 0);

    /* strchr: char in seg_b, char not found, and NUL terminator */
    ctx.x[0] = seg_va + 56u;
    ctx.x[1] = (uint64_t)'T';
    va64_thunk_strchr(&ctx);
    VA64_CHECK(ctx.x[0] == seg_va + 56u + 15u);

    ctx.x[0] = seg_va + 56u;
    ctx.x[1] = (uint64_t)'@';
    va64_thunk_strchr(&ctx);
    VA64_CHECK(ctx.x[0] == 0ull);

    ctx.x[0] = seg_va + 56u;
    ctx.x[1] = 0ull;
    va64_thunk_strchr(&ctx);
    VA64_CHECK(ctx.x[0] == seg_va + 56u + (uint64_t)msg_len);

    /* strncpy with zero-padding */
    memset(heap + 0x3200u, 0xCC, 40u);
    ctx.x[0] = heap_va + 0x3200u;
    ctx.x[1] = seg_va + 56u;
    ctx.x[2] = 32u;
    va64_thunk_strncpy(&ctx);
    VA64_CHECK(ctx.x[0] == heap_va + 0x3200u);
    VA64_CHECK(strcmp((const char *)(heap + 0x3200u), msg) == 0);
    for (size_t i = msg_len; i < 32u; ++i) VA64_CHECK(heap[0x3200u + i] == 0u);
    VA64_CHECK(heap[0x3200u + 32u] == 0xCCu);

    /* 5. Standalone flat-bias window (arena == NULL) */
    uint8_t flat_buf[4096];
    memset(flat_buf, 0, sizeof(flat_buf));
    Va64CpuCtx fctx;
    memset(&fctx, 0, sizeof(fctx));
    const uint64_t fva = 0x0000005000000000ull;
    va64_ctx_bind_flat_window(&fctx, fva, flat_buf, sizeof(flat_buf));
    strcpy((char *)(flat_buf + 64u), "flat-window-ok");
    fctx.x[0] = fva + 64u;
    va64_thunk_strlen(&fctx);
    VA64_CHECK(fctx.x[0] == 14ull);

    free(heap);
}

static void test_math_thunks(void) {
    Va64CpuCtx ctx;
    memset(&ctx, 0, sizeof(ctx));

    /* Pre-fill upper lanes with garbage to verify AArch64 scalar zero-extension */
    ctx.v[0].u64[0] = 0xFFFFFFFFFFFFFFFFull;
    ctx.v[0].u64[1] = 0xAAAAAAAAAAAAAAAAull;
    ctx.v[0].f32[0] = 0.5f;
    va64_thunk_sinf(&ctx);
    VA64_CHECK(near_f32(ctx.v[0].f32[0], sinf(0.5f), 1e-6f));
    VA64_CHECK(ctx.v[0].u32[1] == 0u && ctx.v[0].u64[1] == 0ull);

    ctx.v[0].f32[0] = 0.5f; va64_thunk_cosf(&ctx);   VA64_CHECK(near_f32(ctx.v[0].f32[0], cosf(0.5f), 1e-6f));
    ctx.v[0].f32[0] = 0.5f; va64_thunk_tanf(&ctx);   VA64_CHECK(near_f32(ctx.v[0].f32[0], tanf(0.5f), 1e-6f));
    ctx.v[0].f32[0] = 0.5f; va64_thunk_asinf(&ctx);  VA64_CHECK(near_f32(ctx.v[0].f32[0], asinf(0.5f), 1e-6f));
    ctx.v[0].f32[0] = 0.5f; va64_thunk_acosf(&ctx);  VA64_CHECK(near_f32(ctx.v[0].f32[0], acosf(0.5f), 1e-6f));
    ctx.v[0].f32[0] = 1.0f; va64_thunk_atanf(&ctx);  VA64_CHECK(near_f32(ctx.v[0].f32[0], atanf(1.0f), 1e-6f));
    ctx.v[0].f32[0] = 1.0f; ctx.v[1].f32[0] = -1.0f;
    va64_thunk_atan2f(&ctx); VA64_CHECK(near_f32(ctx.v[0].f32[0], atan2f(1.0f, -1.0f), 1e-6f));
    ctx.v[0].f32[0] = 9.0f; va64_thunk_sqrtf(&ctx);  VA64_CHECK(near_f32(ctx.v[0].f32[0], 3.0f, 1e-6f));
    ctx.v[0].f32[0] = 1.5f; va64_thunk_expf(&ctx);   VA64_CHECK(near_f32(ctx.v[0].f32[0], expf(1.5f), 1e-5f));
    ctx.v[0].f32[0] = 7.5f; va64_thunk_logf(&ctx);   VA64_CHECK(near_f32(ctx.v[0].f32[0], logf(7.5f), 1e-6f));
    ctx.v[0].f32[0] = 1000.0f; va64_thunk_log10f(&ctx); VA64_CHECK(near_f32(ctx.v[0].f32[0], 3.0f, 1e-6f));
    ctx.v[0].f32[0] = 2.0f; ctx.v[1].f32[0] = 10.0f;
    va64_thunk_powf(&ctx);   VA64_CHECK(near_f32(ctx.v[0].f32[0], 1024.0f, 1e-4f));
    ctx.v[0].f32[0] = 5.75f; ctx.v[1].f32[0] = 2.0f;
    va64_thunk_fmodf(&ctx);  VA64_CHECK(near_f32(ctx.v[0].f32[0], 1.75f, 1e-6f));
    ctx.v[0].f32[0] = -1.2f; va64_thunk_floorf(&ctx); VA64_CHECK(near_f32(ctx.v[0].f32[0], -2.0f, 1e-6f));
    ctx.v[0].f32[0] =  1.2f; va64_thunk_ceilf(&ctx);  VA64_CHECK(near_f32(ctx.v[0].f32[0],  2.0f, 1e-6f));
    ctx.v[0].f32[0] =  2.6f; va64_thunk_roundf(&ctx); VA64_CHECK(near_f32(ctx.v[0].f32[0],  3.0f, 1e-6f));

    /* FP64 math + upper 64-bit zero-extension check */
    ctx.v[0].u64[1] = 0xDEADBEEFCAFEBABEull;
    ctx.v[0].f64[0] = 0.75; va64_thunk_sin(&ctx);
    VA64_CHECK(near_f64(ctx.v[0].f64[0], sin(0.75), 1e-12) && ctx.v[0].u64[1] == 0ull);
    ctx.v[0].f64[0] = 0.75; va64_thunk_cos(&ctx);    VA64_CHECK(near_f64(ctx.v[0].f64[0], cos(0.75), 1e-12));
    ctx.v[0].f64[0] = 25.0; va64_thunk_sqrt(&ctx);   VA64_CHECK(near_f64(ctx.v[0].f64[0], 5.0, 1e-12));
    ctx.v[0].f64[0] = 3.0;  ctx.v[1].f64[0] = 4.0;
    va64_thunk_pow(&ctx);    VA64_CHECK(near_f64(ctx.v[0].f64[0], 81.0, 1e-12));
    ctx.v[0].f64[0] = 1.0;  ctx.v[1].f64[0] = 1.0;
    va64_thunk_atan2(&ctx);  VA64_CHECK(near_f64(ctx.v[0].f64[0], atan2(1.0, 1.0), 1e-12));
    ctx.v[0].f64[0] = 2.0;  va64_thunk_exp(&ctx);    VA64_CHECK(near_f64(ctx.v[0].f64[0], exp(2.0), 1e-12));
    ctx.v[0].f64[0] = 10.0; va64_thunk_log(&ctx);    VA64_CHECK(near_f64(ctx.v[0].f64[0], log(10.0), 1e-12));
    ctx.v[0].f64[0] = -3.1; va64_thunk_floor(&ctx);  VA64_CHECK(near_f64(ctx.v[0].f64[0], -4.0, 1e-12));
    ctx.v[0].f64[0] =  3.1; va64_thunk_ceil(&ctx);   VA64_CHECK(near_f64(ctx.v[0].f64[0],  4.0, 1e-12));
}

static void test_engine_math_thunks(void) {
    uint8_t mem[16384];
    memset(mem, 0, sizeof(mem));
    Va64Arena arena;
    const uint64_t base_va = 0x0000007100000000ull;
    va64_arena_init(&arena, base_va);
    VA64_CHECK(va64_arena_map(&arena, base_va, mem, sizeof(mem), 3u) == VA64_OK);

    Va64CpuCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.arena = &arena;
    ctx.sp    = base_va + 0x3000u;

    /* Vector3 dot, cross, normalize, lerp, distance */
    set_vec3(&ctx, 0, 1.0f, 2.0f, 3.0f);
    set_vec3(&ctx, 3, 4.0f, -5.0f, 6.0f);
    va64_thunk_vec3_dot(&ctx);
    VA64_CHECK(near_f32(ctx.v[0].f32[0], 12.0f, 1e-5f));

    set_vec3(&ctx, 0, 1.0f, 0.0f, 0.0f);
    set_vec3(&ctx, 3, 0.0f, 1.0f, 0.0f);
    va64_thunk_vec3_cross(&ctx);
    VA64_CHECK(near_f32(ctx.v[0].f32[0], 0.0f, 1e-6f) &&
               near_f32(ctx.v[1].f32[0], 0.0f, 1e-6f) &&
               near_f32(ctx.v[2].f32[0], 1.0f, 1e-6f));

    set_vec3(&ctx, 0, 3.0f, 4.0f, 0.0f);
    va64_thunk_vec3_normalize(&ctx);
    VA64_CHECK(near_f32(ctx.v[0].f32[0], 0.6f, 1e-6f) &&
               near_f32(ctx.v[1].f32[0], 0.8f, 1e-6f) &&
               near_f32(ctx.v[2].f32[0], 0.0f, 1e-6f));

    set_vec3(&ctx, 0, 0.0f, 0.0f, 0.0f);
    va64_thunk_vec3_normalize(&ctx);
    VA64_CHECK(ctx.v[0].f32[0] == 0.0f && ctx.v[1].f32[0] == 0.0f && ctx.v[2].f32[0] == 0.0f);

    set_vec3(&ctx, 0, 0.0f, 10.0f, -2.0f);
    set_vec3(&ctx, 3, 4.0f, 20.0f,  6.0f);
    va64_vset_f32(&ctx.v[6], 0.25f);
    va64_thunk_vec3_lerp(&ctx);
    VA64_CHECK(near_f32(ctx.v[0].f32[0], 1.0f, 1e-6f) &&
               near_f32(ctx.v[1].f32[0], 12.5f, 1e-6f) &&
               near_f32(ctx.v[2].f32[0], 0.0f, 1e-6f));
    /* Clamping t > 1 */
    set_vec3(&ctx, 0, 0.0f, 0.0f, 0.0f);
    set_vec3(&ctx, 3, 5.0f, 6.0f, 7.0f);
    va64_vset_f32(&ctx.v[6], 2.5f);
    va64_thunk_vec3_lerp(&ctx);
    VA64_CHECK(near_f32(ctx.v[0].f32[0], 5.0f, 1e-6f) &&
               near_f32(ctx.v[1].f32[0], 6.0f, 1e-6f) &&
               near_f32(ctx.v[2].f32[0], 7.0f, 1e-6f));

    set_vec3(&ctx, 0, 1.0f, 2.0f, 3.0f);
    set_vec3(&ctx, 3, 4.0f, 6.0f, 3.0f);
    va64_thunk_vec3_distance(&ctx);
    VA64_CHECK(near_f32(ctx.v[0].f32[0], 5.0f, 1e-6f));

    /* Quaternion mul, normalize, rotate_vec3, slerp */
    const float s45 = 0.70710678f; /* sin(45 deg) = cos(45 deg) -> 90 deg rot around Z */
    set_quat(&ctx, 0, 0.0f, 0.0f, s45, s45);
    set_quat(&ctx, 4, 0.0f, 0.0f, s45, s45);
    va64_thunk_quat_mul(&ctx); /* 90 + 90 = 180 deg around Z -> (0, 0, 1, 0) */
    VA64_CHECK(near_f32(ctx.v[0].f32[0], 0.0f, 1e-5f) &&
               near_f32(ctx.v[1].f32[0], 0.0f, 1e-5f) &&
               near_f32(ctx.v[2].f32[0], 1.0f, 1e-5f) &&
               near_f32(ctx.v[3].f32[0], 0.0f, 1e-5f));

    set_quat(&ctx, 0, 0.0f, 3.0f, 4.0f, 0.0f);
    va64_thunk_quat_normalize(&ctx);
    VA64_CHECK(near_f32(ctx.v[1].f32[0], 0.6f, 1e-6f) && near_f32(ctx.v[2].f32[0], 0.8f, 1e-6f));

    set_quat(&ctx, 0, 0.0f, 0.0f, 0.0f, 0.0f);
    va64_thunk_quat_normalize(&ctx);
    VA64_CHECK(near_f32(ctx.v[3].f32[0], 1.0f, 1e-6f));

    /* Rotate (1, 0, 0) by +90 deg around Z -> (0, 1, 0) */
    set_quat(&ctx, 0, 0.0f, 0.0f, s45, s45);
    set_vec3(&ctx, 4, 1.0f, 0.0f, 0.0f);
    va64_thunk_quat_rotate_vec3(&ctx);
    VA64_CHECK(near_f32(ctx.v[0].f32[0], 0.0f, 1e-5f) &&
               near_f32(ctx.v[1].f32[0], 1.0f, 1e-5f) &&
               near_f32(ctx.v[2].f32[0], 0.0f, 1e-5f));

    /* Slerp halfway between identity and 90 deg Z (negated to test shortest-path flip!) -> 45 deg Z */
    set_quat(&ctx, 0, 0.0f, 0.0f, 0.0f, 1.0f);
    set_quat(&ctx, 4, 0.0f, 0.0f, -s45, -s45);
    va64_mem_stf32(&ctx, 0.5f, ctx.sp);
    va64_thunk_quat_slerp(&ctx);
    float s225 = sinf(0.39269908f); /* pi/8 */
    float c225 = cosf(0.39269908f);
    VA64_CHECK(near_f32(ctx.v[0].f32[0], 0.0f, 1e-5f) &&
               near_f32(ctx.v[1].f32[0], 0.0f, 1e-5f) &&
               near_f32(ctx.v[2].f32[0], s225, 1e-5f) &&
               near_f32(ctx.v[3].f32[0], c225, 1e-5f));

    /* Matrix4x4 TRS: T=(10, 20, 30), R=90 deg Z, S=(2, 3, 4) */
    const uint64_t m_trs_va = base_va + 0x100u;
    const uint64_t m_b_va   = base_va + 0x200u;
    const uint64_t m_out_va = base_va + 0x300u;
    set_vec3(&ctx, 0, 10.0f, 20.0f, 30.0f);
    set_quat(&ctx, 3, 0.0f, 0.0f, s45, s45);
    va64_mem_stf32(&ctx, 2.0f, ctx.sp + 0u);
    va64_mem_stf32(&ctx, 3.0f, ctx.sp + 4u);
    va64_mem_stf32(&ctx, 4.0f, ctx.sp + 8u);
    ctx.x[8] = m_trs_va;
    va64_thunk_mtx4x4_trs(&ctx);

    /* MultiplyPoint3x4(TRS, (1, 2, 3)):
     * Scale -> (2, 6, 12); Rotate +90 Z -> (-6, 2, 12); Translate -> (4, 22, 42) */
    ctx.x[0] = m_trs_va;
    set_vec3(&ctx, 0, 1.0f, 2.0f, 3.0f);
    va64_thunk_mtx4x4_mul_point3x4(&ctx);
    VA64_CHECK(near_f32(ctx.v[0].f32[0],  4.0f, 1e-4f) &&
               near_f32(ctx.v[1].f32[0], 22.0f, 1e-4f) &&
               near_f32(ctx.v[2].f32[0], 42.0f, 1e-4f));

    /* MultiplyVector(TRS, (1, 2, 3)) -> (-6, 2, 12) (no translation) */
    ctx.x[0] = m_trs_va;
    set_vec3(&ctx, 0, 1.0f, 2.0f, 3.0f);
    va64_thunk_mtx4x4_mul_vec3(&ctx);
    VA64_CHECK(near_f32(ctx.v[0].f32[0], -6.0f, 1e-4f) &&
               near_f32(ctx.v[1].f32[0],  2.0f, 1e-4f) &&
               near_f32(ctx.v[2].f32[0], 12.0f, 1e-4f));

    /* Matrix4x4 multiply: TRS * Translate(1, 0, 0) */
    float trans_x[16] = {
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        1, 0, 0, 1
    };
    memcpy(mem + 0x200u, trans_x, sizeof(trans_x));
    ctx.x[0] = m_trs_va;
    ctx.x[1] = m_b_va;
    ctx.x[8] = m_out_va;
    va64_thunk_mtx4x4_mul(&ctx);
    /* Applying (TRS * T(1,0,0)) to (0,0,0) = TRS * (1,0,0) = (10, 22, 30) */
    ctx.x[0] = m_out_va;
    set_vec3(&ctx, 0, 0.0f, 0.0f, 0.0f);
    va64_thunk_mtx4x4_mul_point3x4(&ctx);
    VA64_CHECK(near_f32(ctx.v[0].f32[0], 10.0f, 1e-4f) &&
               near_f32(ctx.v[1].f32[0], 22.0f, 1e-4f) &&
               near_f32(ctx.v[2].f32[0], 30.0f, 1e-4f));

    /* Alias-safe in-place multiply: out == lhs (identity * m_out == m_out) */
    float ident[16] = {
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1
    };
    float before[16], after[16];
    memcpy(before, mem + 0x300u, sizeof(before));
    memcpy(mem + 0x200u, ident, sizeof(ident));
    ctx.x[0] = m_out_va;
    ctx.x[1] = m_b_va;
    ctx.x[8] = m_out_va;
    va64_thunk_mtx4x4_mul(&ctx);
    memcpy(after, mem + 0x300u, sizeof(after));
    for (int i = 0; i < 16; ++i) VA64_CHECK(near_f32(before[i], after[i], 1e-6f));
}

static void test_managed_runtime_thunks(void) {
    uint8_t mem[8192];
    uint8_t seg1[32], seg2[32];
    memset(mem, 0, sizeof(mem));
    memset(seg1, 0, sizeof(seg1));
    memset(seg2, 0, sizeof(seg2));

    Va64Arena arena;
    const uint64_t heap_va = 0x0000007200000000ull;
    const uint64_t split_va = 0x0000006200000000ull;
    va64_arena_init(&arena, heap_va);
    VA64_CHECK(va64_arena_map(&arena, heap_va,       mem,  sizeof(mem),  3u) == VA64_OK);
    VA64_CHECK(va64_arena_map(&arena, split_va,      seg1, sizeof(seg1), 3u) == VA64_OK);
    VA64_CHECK(va64_arena_map(&arena, split_va + 32u, seg2, sizeof(seg2), 3u) == VA64_OK);

    Va64CpuCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.arena = &arena;

    /* UTF-16 string of 21 chars (42 bytes: tests 16B NEON loop + tail + cross-segment) */
    uint16_t u16[21];
    for (size_t i = 0u; i < 21u; ++i) u16[i] = (uint16_t)(0x3041u + i);

    memcpy(mem + 0x100u, u16, sizeof(u16));
    memcpy(mem + 0x200u, u16, sizeof(u16));
    memcpy(seg1 + 20u, (const uint8_t *)u16, 12u);
    memcpy(seg2,       (const uint8_t *)u16 + 12u, sizeof(u16) - 12u);

    /* Equal (flat window) */
    ctx.x[0] = heap_va + 0x100u;
    ctx.x[1] = heap_va + 0x200u;
    ctx.x[2] = 21u;
    va64_thunk_utf16_equals(&ctx);
    VA64_CHECK(ctx.x[0] == 1ull);

    /* Equal (flat vs cross-segment) */
    ctx.x[0] = heap_va + 0x100u;
    ctx.x[1] = split_va + 20u;
    ctx.x[2] = 21u;
    va64_thunk_utf16_equals(&ctx);
    VA64_CHECK(ctx.x[0] == 1ull);

    /* Mismatch at last char */
    u16[20] ^= 1u;
    memcpy(mem + 0x200u, u16, sizeof(u16));
    u16[20] ^= 1u;
    ctx.x[0] = heap_va + 0x100u;
    ctx.x[1] = heap_va + 0x200u;
    ctx.x[2] = 21u;
    va64_thunk_utf16_equals(&ctx);
    VA64_CHECK(ctx.x[0] == 0ull);

    /* UTF-16 FNV-1a hash (flat + cross-segment must match reference) */
    uint32_t expected_hash = ref_utf16_fnv1a(u16, 21u);
    ctx.x[0] = heap_va + 0x100u;
    ctx.x[1] = 21u;
    va64_thunk_utf16_hash(&ctx);
    VA64_CHECK(ctx.x[0] == (uint64_t)expected_hash);

    ctx.x[0] = split_va + 20u;
    ctx.x[1] = 21u;
    va64_thunk_utf16_hash(&ctx);
    VA64_CHECK(ctx.x[0] == (uint64_t)expected_hash);

    /* BlockCopy (with offsets, overlap, and negative-count guard) */
    for (size_t i = 0u; i < 64u; ++i) mem[0x500u + i] = (uint8_t)(0xA0u + i);
    ctx.x[0] = heap_va + 0x500u; /* src */
    ctx.x[1] = 10u;              /* src_offset */
    ctx.x[2] = heap_va + 0x500u; /* dst (same buffer, overlapping backward!) */
    ctx.x[3] = 18u;              /* dst_offset */
    ctx.x[4] = 24u;              /* byte_count */
    va64_thunk_block_copy(&ctx);
    for (size_t i = 0u; i < 24u; ++i) VA64_CHECK(mem[0x500u + 18u + i] == (uint8_t)(0xA0u + 10u + i));

    /* Negative count must be a safe no-op */
    uint8_t snap = mem[0x500u];
    ctx.x[0] = heap_va + 0x500u;
    ctx.x[1] = 0u;
    ctx.x[2] = heap_va + 0x500u;
    ctx.x[3] = 0u;
    ctx.x[4] = (uint64_t)(int64_t)-16;
    va64_thunk_block_copy(&ctx);
    VA64_CHECK(mem[0x500u] == snap);
}

static void test_resolver_binder_and_dispatch(void) {
    /* 1. Introspection table sortedness & round-trip resolve */
    size_t n = va64_thunks_list_count();
    VA64_CHECK(n >= 50u);
    VA64_CHECK(va64_thunks_list_name(n) == NULL);
    for (size_t i = 0u; i < n; ++i) {
        const char *name = va64_thunks_list_name(i);
        VA64_CHECK(name != NULL && name[0] != '\0');
        VA64_CHECK(va64_thunks_resolve_name(name) != NULL);
        if (i > 0u) {
            VA64_CHECK(strcmp(va64_thunks_list_name(i - 1u), name) < 0);
        }
    }
    /* Leading underscore alias & unknown symbol */
    VA64_CHECK(va64_thunks_resolve_name("_memcpy") == va64_thunk_memcpy);
    VA64_CHECK(va64_thunks_resolve_name("_sinf") == va64_thunk_sinf);
    VA64_CHECK(va64_thunks_resolve_name("Vector3_Dot") == va64_thunk_vec3_dot);
    VA64_CHECK(va64_thunks_resolve_name("Matrix4x4_Multiply") == va64_thunk_mtx4x4_mul);
    VA64_CHECK(va64_thunks_resolve_name("nonexistent_symbol_xyz") == NULL);
    VA64_CHECK(va64_thunks_resolve_name(NULL) == NULL);

    /* 2. Zero-allocation table builder */
    const Va64ThunkSymbolBind raw_binds[] = {
        { 0x800300ull, "sqrtf" },
        { 0x800100ull, "memcpy" },
        { 0x800200ull, "unknown_ignored" },
        { 0x800100ull, "memmove" } /* overrides duplicate VA 0x800100 */
    };
    Va64FnEntry static_tbl[8];
    size_t built = va64_thunks_build_table(raw_binds, 4u, static_tbl, 8u);
    VA64_CHECK(built == 2u);
    VA64_CHECK(static_tbl[0].guest_va == 0x800100ull && static_tbl[0].fn == va64_thunk_memmove);
    VA64_CHECK(static_tbl[1].guest_va == 0x800300ull && static_tbl[1].fn == va64_thunk_sqrtf);

    /* 3. Bulk binder + live dispatch via va64_dispatch_call() and va64_call_ic() */
    uint8_t heap[4096];
    memset(heap, 0, sizeof(heap));
    Va64Arena arena;
    const uint64_t heap_va = 0x0000007300000000ull;
    va64_arena_init(&arena, heap_va);
    VA64_CHECK(va64_arena_map(&arena, heap_va, heap, sizeof(heap), 3u) == VA64_OK);

    Va64PrxManager mgr;
    va64_prx_init(&mgr, 4u, NULL);

    const Va64ThunkSymbolBind batch1[] = {
        { 0x00400080ull, "sinf" },
        { 0x00400020ull, "memcpy" },
        { 0x00400040ull, "does_not_exist" },
        { 0x00400060ull, "vec3_dot" }
    };
    size_t bound1 = va64_thunks_bind_symbols(&mgr, batch1, 4u);
    VA64_CHECK(bound1 == 3u);
    VA64_CHECK(mgr.thunk_count == 3u);

    /* Incremental second batch merges & overrides 0x400080 from sinf -> cosf */
    const Va64ThunkSymbolBind batch2[] = {
        { 0x004000A0ull, "strlen" },
        { 0x00400080ull, "cosf" }
    };
    size_t bound2 = va64_thunks_bind_symbols(&mgr, batch2, 2u);
    VA64_CHECK(bound2 == 2u);
    VA64_CHECK(mgr.thunk_count == 4u);

    Va64CpuCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.arena = &arena;
    ctx.prx   = &mgr;

    /* Dispatch memcpy through va64_dispatch_call */
    strcpy((char *)(heap + 0x100u), "dispatched!");
    ctx.x[0] = heap_va + 0x200u;
    ctx.x[1] = heap_va + 0x100u;
    ctx.x[2] = 12u;
    VA64_CHECK(va64_dispatch_call(&ctx, 0x00400020ull) == VA64_OK);
    VA64_CHECK(strcmp((const char *)(heap + 0x200u), "dispatched!") == 0);

    /* Dispatch strlen through va64_dispatch_call */
    ctx.x[0] = heap_va + 0x200u;
    VA64_CHECK(va64_dispatch_call(&ctx, 0x004000A0ull) == VA64_OK);
    VA64_CHECK(ctx.x[0] == 11ull);

    /* Dispatch overridden cosf(0.0f) == 1.0f through va64_dispatch_call */
    va64_vset_f32(&ctx.v[0], 0.0f);
    VA64_CHECK(va64_dispatch_call(&ctx, 0x00400080ull) == VA64_OK);
    VA64_CHECK(near_f32(ctx.v[0].f32[0], 1.0f, 1e-6f));

    /* Dispatch vec3_dot through monomorphic inline cache va64_call_ic (latches host thunk) */
    Va64CallSiteIc ic = { 0ull, NULL, 0u };
    set_vec3(&ctx, 0, 2.0f, 3.0f, 4.0f);
    set_vec3(&ctx, 3, 5.0f, 6.0f, 7.0f);
    va64_call_ic(&ctx, &ic, 0x00400060ull, 0x00100004ull);
    VA64_CHECK(near_f32(ctx.v[0].f32[0], 56.0f, 1e-5f));
    VA64_CHECK(ic.fn == va64_thunk_vec3_dot && ic.gen == mgr.ic_gen);
    /* Second call hits latched IC directly */
    set_vec3(&ctx, 0, 1.0f, 1.0f, 1.0f);
    set_vec3(&ctx, 3, 2.0f, 3.0f, 4.0f);
    va64_call_ic(&ctx, &ic, 0x00400060ull, 0x00100008ull);
    VA64_CHECK(near_f32(ctx.v[0].f32[0], 9.0f, 1e-5f));

    /* Unbound VA returns NOT_FOUND */
    VA64_CHECK(va64_dispatch_call(&ctx, 0x00400040ull) == VA64_ERR_NOT_FOUND);

    va64_prx_shutdown(&mgr);
}

int main(void) {
    test_memory_and_strings();
    test_math_thunks();
    test_engine_math_thunks();
    test_managed_runtime_thunks();
    test_resolver_binder_and_dispatch();
    printf("[PASS] test_va64_thunks (mem/str, f32/f64 math, vec3/quat/mtx4x4, utf16/block_copy, resolver/binder/dispatch)\n");
    return 0;
}
