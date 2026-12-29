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

    /* 2. Compressed 64-bit -> 32-bit pointer round-trip */
    uint64_t obj_va = heap_va + 0x2080ull;
    uint32_t cptr = va64_ptr_compress(&arena, obj_va);
    VA64_CHECK(cptr != 0u);
    VA64_CHECK(va64_ptr_decompress(&arena, cptr) == obj_va);
    VA64_CHECK(va64_ptr_compress(&arena, 0u) == 0u);
    VA64_CHECK(va64_ptr_decompress(&arena, 0u) == 0u);

    /* 3. Unmap invalidates TLB */
    VA64_CHECK(va64_arena_unmap(&arena, heap_va) == VA64_OK);
    VA64_CHECK(va64_arena_translate_fast(&arena, heap_va + 0x1040u) == NULL);

    free(heap);
    printf("[PASS] test_va64_arena (64->32 segmented map, 4KiB software TLB, compressed ptrs)\n");
    return 0;
}
