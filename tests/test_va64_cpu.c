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

    /* 2. Bitfield extract/insert (UBFX / SBFX / BFI / EXTR) */
    VA64_CHECK(va64_ubfx64(0xABCD1234ull, 8u, 12u) == 0xD12ull);
    VA64_CHECK((int64_t)va64_sbfx64(0x80ull, 0u, 8u) == -128);
    VA64_CHECK(va64_bfi64(0xFFFF0000ull, 0xABull, 4u, 8u) == 0xFFFF0AB0ull);
    VA64_CHECK(va64_extr64(0x1122334455667788ull, 0x99AABBCCDDEEFF00ull, 16u) == 0x778899AABBCCDDEEull);

    /* 3. UMULH / SMULH */
    VA64_CHECK(va64_umulh(0x100000000ull, 0x100000000ull) == 1ull);
    VA64_CHECK(va64_smulh(-2, 0x4000000000000000ll) == -1);

    /* 4. CLZ / REV64 / RBIT64 / LSE Atomics */
    VA64_CHECK(va64_clz64(0x0000000100000000ull) == 31u);
    VA64_CHECK(va64_rev64(0x0102030405060708ull) == 0x0807060504030201ull);
    VA64_CHECK(va64_rbit64(0x8000000000000000ull) == 1ull);

    uint64_t cell = 100ull;
    VA64_CHECK(va64_atomic_cas64(&cell, 100ull, 200ull) == 100ull && cell == 200ull);
    VA64_CHECK(va64_atomic_ldadd64(&cell, 50ull) == 200ull && cell == 250ull);

    printf("[PASS] test_va64_cpu (NZCV, UBFX/SBFX/BFI, UMULH/SMULH, RBIT, LSE atomics)\n");
    return 0;
}
