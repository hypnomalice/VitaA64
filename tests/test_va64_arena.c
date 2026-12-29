/* SPDX-License-Identifier: MIT */
#include "vitaa64/vitaa64.h"
#include "va64_test.h"
#include <stdlib.h>
#include <string.h>

int main(void) {
    uint8_t *heap = (uint8_t *)calloc(1u, 65536u);
    VA64_CHECK(heap != NULL);

    Va64Arena arena;
    const uint64_t heap_va = 0x0000007000000000ull; /* Realistic Android ARM64 VA */
    va64_arena_init(&arena, heap_va);
    VA64_CHECK(va64_arena_map(&arena, heap_va, heap, 65536u, 3u) == VA64_OK);

    /* 1. First lookup misses TLB & fills it; second lookup hits TLB */
    uint32_t *p1 = (uint32_t *)va64_arena_translate_fast(&arena, heap_va + 0x1040u);
    VA64_CHECK(p1 == (uint32_t *)(void *)(heap + 0x1040u));
    VA64_CHECK(arena.tlb_misses == 1u && arena.tlb_hits == 0u);
    *p1 = 0xDEADBEEFu;

    uint32_t *p2 = (uint32_t *)va64_arena_translate_fast(&arena, heap_va + 0x1040u);
    VA64_CHECK(p2 == p1 && *p2 == 0xDEADBEEFu);
    VA64_CHECK(arena.tlb_hits == 1u);

    /* 2. Compressed 64-bit -> 32-bit pointer round-trip (including base VA != NULL!) */
    uint32_t cbase = va64_ptr_compress(&arena, heap_va);
    VA64_CHECK(cbase != 0u);
    VA64_CHECK(va64_ptr_decompress(&arena, cbase) == heap_va);
    uint64_t obj_va = heap_va + 0x2080ull;
    uint32_t cptr = va64_ptr_compress(&arena, obj_va);
    VA64_CHECK(cptr != 0u && cptr != cbase);
    VA64_CHECK(va64_ptr_decompress(&arena, cptr) == obj_va);
    VA64_CHECK(va64_ptr_compress(&arena, 0u) == 0u);
    VA64_CHECK(va64_ptr_decompress(&arena, 0u) == 0u);

    /* 3. Cross-4K-page, non-4K segment boundary, stack window, & unaligned atomics */
    Va64CpuCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.arena = &arena;
    ctx.sp    = heap_va + 0x8000u;

    /* Straddle 4 KiB page boundary (0x0FFC..0x1004) */
    uint64_t cross_page_va = heap_va + 0x0FFCu;
    va64_mem_st64(&ctx, cross_page_va, 0x1122334455667788ull);
    VA64_CHECK(va64_mem_ld64(&ctx, cross_page_va) == 0x1122334455667788ull);
    VA64_CHECK(ctx.stack_host == heap && ctx.stack_size == 65536u);

    /* Two tiny non-4K adjacent segments (10 bytes each): straddle at offset +6..+14 */
    uint8_t seg_a[10], seg_b[10];
    memset(seg_a, 0, sizeof(seg_a));
    memset(seg_b, 0, sizeof(seg_b));
    const uint64_t tiny_va = 0x0000006000000000ull;
    VA64_CHECK(va64_arena_map(&arena, tiny_va,       seg_a, sizeof(seg_a), 3u) == VA64_OK);
    VA64_CHECK(va64_arena_map(&arena, tiny_va + 10u, seg_b, sizeof(seg_b), 3u) == VA64_OK);
    va64_mem_st64(&ctx, tiny_va + 6u, 0xAABBCCDDEEFF0011ull);
    VA64_CHECK(va64_mem_ld64(&ctx, tiny_va + 6u) == 0xAABBCCDDEEFF0011ull);
    /* Read partially off the end of seg_b: out-of-bounds bytes read as 0 safely */
    VA64_CHECK(va64_mem_ld64(&ctx, tiny_va + 16u) == 0ull);

    /* Unaligned LDXR/STXR/LDAR/STLR/LDXP/STXP (must never fault on ARMv7) */
    uint64_t unal_va = heap_va + 0x3003ull;
    va64_mem_stlr(&ctx, 8u, unal_va, 0x0102030405060708ull);
    VA64_CHECK(va64_mem_ldar(&ctx, 8u, unal_va) == 0x0102030405060708ull);
    VA64_CHECK(va64_mem_ldxr(&ctx, 4u, unal_va) == 0x05060708ull);
    VA64_CHECK(va64_mem_stxr(&ctx, 4u, unal_va, 0xCAFEBABEull) == 0u);
    VA64_CHECK(va64_mem_ld32(&ctx, unal_va) == 0xCAFEBABEu);
    /* 128-bit unaligned LDXP/STXP */
    uint64_t unal128_va = heap_va + 0x3105ull;
    va64_mem_st64(&ctx, unal128_va, 0x1111222233334444ull);
    va64_mem_st64(&ctx, unal128_va + 8u, 0x5555666677778888ull);
    va64_mem_ldxp(&ctx, 0u | (1u << 8) | (1u << 16), unal128_va);
    VA64_CHECK(ctx.x[0] == 0x1111222233334444ull && ctx.x[1] == 0x5555666677778888ull);
    ctx.x[2] = 0xAAAABBBBCCCCDDDDull;
    ctx.x[3] = 0xEEEEFFFF00001111ull;
    VA64_CHECK(va64_mem_stxp(&ctx, 2u | (3u << 8) | (1u << 16), unal128_va) == 0u);
    VA64_CHECK(va64_mem_ld64(&ctx, unal128_va) == 0xAAAABBBBCCCCDDDDull);
    VA64_CHECK(va64_mem_ld64(&ctx, unal128_va + 8u) == 0xEEEEFFFF00001111ull);

    /* 4. Flat-bias fast path (auto-populated from primary region + explicit va64_ctx_bind_flat_window) */
    VA64_CHECK(ctx.flat_guest_lo == heap_va && ctx.flat_guest_hi == heap_va + 65536u);
    VA64_CHECK(va64_ctx_translate_span_fast(&ctx, heap_va + 0x2000u, 8u) == (void *)(heap + 0x2000u));

    /* Explicit standalone flat-bias bind on a context with arena == NULL */
    uint8_t flat_buf[4096];
    memset(flat_buf, 0, sizeof(flat_buf));
    Va64CpuCtx flat_ctx;
    memset(&flat_ctx, 0, sizeof(flat_ctx));
    const uint64_t flat_va = 0x0000005000000000ull;
    va64_ctx_bind_flat_window(&flat_ctx, flat_va, flat_buf, sizeof(flat_buf));
    va64_mem_st64(&flat_ctx, flat_va + 0x120u, 0xFEDCBA9876543210ull);
    VA64_CHECK(va64_mem_ld64(&flat_ctx, flat_va + 0x120u) == 0xFEDCBA9876543210ull);
    VA64_CHECK(va64_ctx_translate_span_fast(&flat_ctx, flat_va + sizeof(flat_buf) - 4u, 8u) == NULL);

    /* 5. Unmap invalidates TLB, stack window, & flat window */
    VA64_CHECK(va64_arena_unmap(&arena, heap_va) == VA64_OK);
    VA64_CHECK(va64_arena_translate_fast(&arena, heap_va + 0x1040u) == NULL);
    VA64_CHECK(va64_ctx_translate_fast(&ctx, heap_va + 0x1040u) == NULL);
    VA64_CHECK(ctx.stack_host == NULL);
    VA64_CHECK(ctx.flat_guest_lo != heap_va);

    free(heap);
    printf("[PASS] test_va64_arena (64->32 map, 8B TLB, stack window, cross-boundary & unaligned atomics, ptr compress)\n");
    return 0;
}
