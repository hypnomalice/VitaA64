/* SPDX-License-Identifier: MIT */
#include "vitaa64/vitaa64.h"
#include "va64_test.h"

int main(void) {
    uint32_t nzcv = 0u;

    /* 1. 64-bit ADDS/SUBS + exact NZCV condition codes */
    uint64_t r = va64_adds64(0x7FFFFFFFFFFFFFFFull, 1ull, &nzcv);
    VA64_CHECK(r == 0x8000000000000000ull);
    VA64_CHECK((nzcv & VA64_FLAG_N) && (nzcv & VA64_FLAG_V) && !(nzcv & VA64_FLAG_C));
    VA64_CHECK(va64_cond_holds(nzcv, VA64_COND_VS));
    VA64_CHECK(va64_cond_holds(nzcv, VA64_COND_MI));

    va64_subs64(10ull, 20ull, &nzcv);
    VA64_CHECK(va64_cond_holds(nzcv, VA64_COND_LT));
    VA64_CHECK(va64_cond_holds(nzcv, VA64_COND_CC));
    VA64_CHECK(!va64_cond_holds(nzcv, VA64_COND_GE));

    va64_subs32(42u, 42u, &nzcv);
    VA64_CHECK(va64_cond_holds(nzcv, VA64_COND_EQ));
    VA64_CHECK(va64_cond_holds(nzcv, VA64_COND_CS));

    /* Exhaustive edge cases for 32/64-bit ADDS/SUBS flags (including 64-bit Z-flag hi==0, lo!=0) */
    r = va64_adds64(0ull, 1ull, &nzcv);
    VA64_CHECK(r == 1ull && !(nzcv & VA64_FLAG_Z) && !(nzcv & VA64_FLAG_N) &&
               !(nzcv & VA64_FLAG_C) && !(nzcv & VA64_FLAG_V));
    r = va64_subs64(0x8000000000000000ull, 1ull, &nzcv);
    VA64_CHECK(r == 0x7FFFFFFFFFFFFFFFull && !(nzcv & VA64_FLAG_N) && !(nzcv & VA64_FLAG_Z) &&
               (nzcv & VA64_FLAG_C) && (nzcv & VA64_FLAG_V));
    r = va64_subs64(0x7FFFFFFFFFFFFFFFull, ~0ull, &nzcv);
    VA64_CHECK(r == 0x8000000000000000ull && (nzcv & VA64_FLAG_N) && !(nzcv & VA64_FLAG_Z) &&
               !(nzcv & VA64_FLAG_C) && (nzcv & VA64_FLAG_V));
    r = va64_subs64(0ull, 0x8000000000000000ull, &nzcv);
    VA64_CHECK(r == 0x8000000000000000ull && (nzcv & VA64_FLAG_N) && !(nzcv & VA64_FLAG_C) &&
               (nzcv & VA64_FLAG_V));
    r = va64_subs64(0ull, 0x8000000000000001ull, &nzcv);
    VA64_CHECK(r == 0x7FFFFFFFFFFFFFFFull && !(nzcv & VA64_FLAG_N) && !(nzcv & VA64_FLAG_C) &&
               !(nzcv & VA64_FLAG_V));
    r = va64_adds64(0xFFFFFFFFFFFFFFFFull, 1ull, &nzcv);
    VA64_CHECK(r == 0ull && (nzcv & VA64_FLAG_Z) && (nzcv & VA64_FLAG_C) && !(nzcv & VA64_FLAG_V));
    uint32_t r32 = va64_adds32(0x7FFFFFFFu, 1u, &nzcv);
    VA64_CHECK(r32 == 0x80000000u && (nzcv & VA64_FLAG_N) && (nzcv & VA64_FLAG_V) && !(nzcv & VA64_FLAG_C));
    r32 = va64_subs32(0u, 1u, &nzcv);
    VA64_CHECK(r32 == 0xFFFFFFFFu && (nzcv & VA64_FLAG_N) && !(nzcv & VA64_FLAG_C) && !(nzcv & VA64_FLAG_V));

    /* ADCS / SBCS wraparound edge case: 0 + UINT64_MAX + C(1) == 0 with Z=1, C=1 */
    nzcv = VA64_FLAG_C;
    r = va64_adcs64(0ull, ~0ull, &nzcv);
    VA64_CHECK(r == 0ull && (nzcv & VA64_FLAG_Z) && (nzcv & VA64_FLAG_C) && !(nzcv & VA64_FLAG_V));
    nzcv = VA64_FLAG_C;
    r = va64_sbcs64(5ull, 5ull, &nzcv);
    VA64_CHECK(r == 0ull && (nzcv & VA64_FLAG_Z) && (nzcv & VA64_FLAG_C));

    /* 2. Bitfield extract/insert (UBFX / SBFX / BFI / EXTR) */
    VA64_CHECK(va64_ubfx64(0xABCD1234ull, 8u, 12u) == 0xD12ull);
    VA64_CHECK((int64_t)va64_sbfx64(0x80ull, 0u, 8u) == -128);
    VA64_CHECK(va64_sbfx64(0x8000000000000000ull, 4u, 64u) == 0xF800000000000000ull);
    VA64_CHECK(va64_sbfx64(0x1234ull, 4u, 64u) == 0x123ull);
    VA64_CHECK(va64_sbfx64(0xFFull, 0u, 0u) == 0ull);
    VA64_CHECK(va64_bfi64(0xFFFF0000ull, 0xABull, 4u, 8u) == 0xFFFF0AB0ull);
    VA64_CHECK(va64_extr64(0x1122334455667788ull, 0x99AABBCCDDEEFF00ull, 16u) == 0x778899AABBCCDDEEull);

    /* 3. UMULH / SMULH / SDIV edge cases */
    VA64_CHECK(va64_umulh(0x100000000ull, 0x100000000ull) == 1ull);
    VA64_CHECK(va64_smulh(-2, 0x4000000000000000ll) == -1);
    VA64_CHECK(va64_sdiv32((uint32_t)INT32_MIN, (uint32_t)-1) == (uint32_t)INT32_MIN);
    VA64_CHECK(va64_sdiv64((uint64_t)INT64_MIN, (uint64_t)-1) == (uint64_t)INT64_MIN);
    VA64_CHECK(va64_sdiv32(42u, 0u) == 0u && va64_sdiv64(42ull, 0ull) == 0ull);

    /* 4. CLZ / CLS / REV / RBIT / CNTVCT / Saturating FP->Int / LSE Atomics */
    VA64_CHECK(va64_clz64(0x0000000100000000ull) == 31u);
    VA64_CHECK(va64_clz32(0u) == 32u && va64_clz32(1u) == 31u);
    VA64_CHECK(va64_cls32(0u) == 31u && va64_cls32(~0u) == 31u && va64_cls32(0x7FFFFFFFu) == 0u && va64_cls32(0xC0000000u) == 1u);
    VA64_CHECK(va64_cls64(0ull) == 63u && va64_cls64(~0ull) == 63u && va64_cls64(0x7FFFFFFFFFFFFFFFull) == 0u);
    VA64_CHECK(va64_rev64(0x0102030405060708ull) == 0x0807060504030201ull);
    VA64_CHECK(va64_rev32_64(0x0102030405060708ull) == 0x0403020108070605ull);
    VA64_CHECK(va64_rbit32(0x80000000u) == 1u);
    VA64_CHECK(va64_rbit64(0x8000000000000000ull) == 1ull);

    volatile float f_nan = 0.0f / 0.0f;
    VA64_CHECK(va64_fcvt_s32_f32(f_nan) == 0 && va64_fcvt_u32_f32(f_nan) == 0u);
    VA64_CHECK(va64_fcvt_s32_f32(1e30f) == INT32_MAX && va64_fcvt_s32_f32(-1e30f) == INT32_MIN);
    VA64_CHECK(va64_fcvt_u32_f32(-5.0f) == 0u && va64_fcvt_u32_f32(1e30f) == UINT32_MAX);
    VA64_CHECK(va64_fcvt_s64_f64(1e30) == INT64_MAX && va64_fcvt_s64_f64(-1e30) == INT64_MIN);
    VA64_CHECK(va64_fcvt_u64_f64(1e30) == UINT64_MAX && va64_fcvt_u64_f64((double)f_nan) == 0ull);
    uint64_t t0 = va64_cntvct();
    uint64_t t1 = va64_cntvct();
    VA64_CHECK(t0 != 0ull && t1 >= t0);

    uint64_t cell = 100ull;
    VA64_CHECK(va64_atomic_cas64(&cell, 100ull, 200ull) == 100ull && cell == 200ull);
    VA64_CHECK(va64_atomic_ldadd64(&cell, 50ull) == 200ull && cell == 250ull);

    printf("[PASS] test_va64_cpu (NZCV, ADCS/SBCS, UBFX/SBFX/BFI, SDIV, CLZ/CLS, RBIT, FCVT, CNTVCT, LSE)\n");
    return 0;
}
