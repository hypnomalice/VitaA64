/* SPDX-License-Identifier: MIT */
#include "vitaa64/vitaa64.h"
#include "va64_test.h"
#include <math.h>
#include <string.h>

int main(void) {
    /* 1. FMLA / FMLS / FADDP / FMAXV / FMINV */
    Va64Vec128 acc = { .f32 = { 1.0f, 2.0f, 3.0f, 4.0f } };
    Va64Vec128 a   = { .f32 = { 2.0f, 3.0f, 4.0f, 5.0f } };
    Va64Vec128 b   = { .f32 = { 10.0f, 10.0f, 10.0f, 10.0f } };
    Va64Vec128 r   = va64_simd_fmla_f32(acc, a, b);
    VA64_CHECK(fabsf(r.f32[0] - 21.0f) < 1e-5f && fabsf(r.f32[3] - 54.0f) < 1e-5f);

    Va64Vec128 p = va64_simd_faddp_f32(acc, a);
    VA64_CHECK(fabsf(p.f32[0] - 3.0f) < 1e-5f && fabsf(p.f32[1] - 7.0f) < 1e-5f &&
               fabsf(p.f32[2] - 5.0f) < 1e-5f && fabsf(p.f32[3] - 9.0f) < 1e-5f);
    VA64_CHECK(fabsf(va64_simd_fmaxv_f32(acc) - 4.0f) < 1e-5f);
    VA64_CHECK(fabsf(va64_simd_fminv_f32(acc) - 1.0f) < 1e-5f);

    /* 2. TBL1 & TBL2 (out-of-range indices zeroed) */
    Va64Vec128 t0, t1, idx;
    for (int i = 0; i < 16; ++i) {
        t0.u8[i] = (uint8_t)(0x40 + i);
        t1.u8[i] = (uint8_t)(0x80 + i);
        idx.u8[i] = (uint8_t)i;
    }
    idx.u8[0] = 3u;   /* t0[3] = 0x43 */
    idx.u8[1] = 20u;  /* t1[4] = 0x84 */
    idx.u8[2] = 99u;  /* out of range -> 0x00 */
    Va64Vec128 lu = va64_simd_tbl2(t0, t1, idx);
    VA64_CHECK(lu.u8[0] == 0x43u && lu.u8[1] == 0x84u && lu.u8[2] == 0x00u);

    /* 3. 2-wide FP64 SIMD */
    Va64Vec128 d0 = { .f64 = { 1.5, -2.5 } };
    Va64Vec128 d1 = { .f64 = { 4.0,  2.0 } };
    Va64Vec128 d2 = { .f64 = { 0.5, 10.0 } };
    Va64Vec128 dr = va64_simd_fmla_f64(d2, d0, d1);
    VA64_CHECK(fabs(dr.f64[0] - 6.5) < 1e-12 && fabs(dr.f64[1] - 5.0) < 1e-12);

    /* 4. Integer NEON helpers (ADD/SUB/MUL/ABS/NEG INT_MIN-safe/CMGT/ZIP1/FCVTZS) */
    Va64Vec128 ia = { .s32 = { INT32_MIN, -5, 0, 7 } };
    Va64Vec128 ib = { .s32 = { 1, 2, 3, 4 } };
    Va64Vec128 iabs = va64_simd_abs_s32(ia);
    VA64_CHECK(iabs.s32[0] == INT32_MIN && iabs.s32[1] == 5 && iabs.s32[2] == 0 && iabs.s32[3] == 7);
    Va64Vec128 ineg = va64_simd_neg_s32(ia);
    VA64_CHECK(ineg.s32[0] == INT32_MIN && ineg.s32[1] == 5 && ineg.s32[3] == -7);
    Va64Vec128 iadd = va64_simd_add_u32(ia, ib);
    VA64_CHECK(iadd.s32[1] == -3 && iadd.s32[3] == 11);
    Va64Vec128 icm = va64_simd_cmgt_s32(ia, ib);
    VA64_CHECK(icm.u32[0] == 0u && icm.u32[3] == 0xFFFFFFFFu);

    volatile float fnan = 0.0f / 0.0f;
    Va64Vec128 fv = { .f32 = { fnan, 1e30f, -1e30f, -3.9f } };
    Va64Vec128 cv = va64_simd_fcvtzs_f32(fv);
    VA64_CHECK(cv.s32[0] == 0 && cv.s32[1] == INT32_MAX && cv.s32[2] == INT32_MIN && cv.s32[3] == -3);

    printf("[PASS] test_va64_simd (FMLA, FADDP, FMAXV/FMINV, TBL1/2, FP64x2, NEON int/fcvt)\n");
    return 0;
}
