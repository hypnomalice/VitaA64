/* SPDX-License-Identifier: MIT */
#ifndef VITAA64_ARENA_H
#define VITAA64_ARENA_H

#include "vitaa64_types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint64_t guest_va;
    uint8_t *host_ptr;
    size_t   size;
    uint32_t perms; /* bit 0=R, bit 1=W, bit 2=X */
    bool     active;
} Va64Segment;

typedef struct {
    uint64_t guest_page; /* guest_va >> 12 (UINT64_MAX = invalid) */
    uint8_t *host_page;
} Va64TlbEntry;

struct Va64Arena {
    Va64Segment  segments[VA64_MAX_SEGMENTS];
    uint32_t     segment_count;
    Va64TlbEntry tlb[VA64_TLB_ENTRIES];
    uint64_t     compressed_heap_base; /* Base guest VA for 32-bit compressed pointers (8B-aligned) */
    uint64_t     tlb_hits;
    uint64_t     tlb_misses;
};

/** Initialize a segmented 64-bit -> 32-bit Vita address translation arena. */
void va64_arena_init(Va64Arena *arena, uint64_t compressed_heap_base);

/** Flush software 4 KiB TLB (called automatically when segments are added/removed). */
void va64_arena_flush_tlb(Va64Arena *arena);

/** Map a 64-bit guest VA segment onto a 32-bit Vita host buffer. */
Va64Result va64_arena_map(Va64Arena *arena, uint64_t guest_va, void *host_ptr,
                          size_t size, uint32_t perms);

/** Unmap a previously registered guest VA segment. */
Va64Result va64_arena_unmap(Va64Arena *arena, uint64_t guest_va);

/** Translate a 64-bit guest VA to a host pointer via software 4 KiB TLB + segment fallback. */
void *va64_arena_translate(Va64Arena *arena, uint64_t guest_va);

/** Fast inline TLB probe for hot lifted loads/stores; falls back to `va64_arena_translate`. */
static inline void *va64_arena_translate_fast(Va64Arena *arena, uint64_t guest_va) {
    uint64_t page = guest_va >> VA64_TLB_PAGE_SHIFT;
    Va64TlbEntry *e = &arena->tlb[page & (VA64_TLB_ENTRIES - 1u)];
    if (__builtin_expect(e->guest_page == page, 1)) {
        arena->tlb_hits++;
        return e->host_page + (guest_va & (VA64_TLB_PAGE_SIZE - 1u));
    }
    return va64_arena_translate(arena, guest_va);
}

/**
 * Compressed 64-bit -> 32-bit pointer codec (8-byte alignment shift -> 32 GiB span in 32 bits).
 * Ideal for shrinking IL2CPP / Unity object graphs on Vita's LPDDR budget.
 */
static inline uint32_t va64_ptr_compress(const Va64Arena *arena, uint64_t guest_va) {
    if (guest_va == 0u) return 0u;
    return (uint32_t)((guest_va - arena->compressed_heap_base) >> 3);
}

static inline uint64_t va64_ptr_decompress(const Va64Arena *arena, uint32_t cptr) {
    if (cptr == 0u) return 0u;
    return arena->compressed_heap_base + ((uint64_t)cptr << 3);
}

#ifdef __cplusplus
}
#endif

#endif /* VITAA64_ARENA_H */
