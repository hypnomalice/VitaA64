/* SPDX-License-Identifier: MIT */
#include "vitaa64/vitaa64_arena.h"
#include <string.h>

void va64_arena_flush_tlb(Va64Arena *arena) {
    if (!arena) return;
    for (uint32_t i = 0; i < VA64_TLB_ENTRIES; ++i) {
        arena->tlb[i].guest_page = UINT64_MAX;
        arena->tlb[i].host_page  = NULL;
    }
}

void va64_arena_init(Va64Arena *arena, uint64_t compressed_heap_base) {
    if (!arena) return;
    memset(arena, 0, sizeof(*arena));
    arena->compressed_heap_base = compressed_heap_base;
    va64_arena_flush_tlb(arena);
}

Va64Result va64_arena_map(Va64Arena *arena, uint64_t guest_va, void *host_ptr,
                          size_t size, uint32_t perms) {
    if (!arena || !host_ptr || size == 0u) return VA64_ERR_INVALID_ARG;
    for (uint32_t i = 0; i < VA64_MAX_SEGMENTS; ++i) {
        if (!arena->segments[i].active) {
            arena->segments[i].guest_va = guest_va;
            arena->segments[i].host_ptr = (uint8_t *)host_ptr;
            arena->segments[i].size     = size;
            arena->segments[i].perms    = perms;
            arena->segments[i].active   = true;
            arena->segment_count++;
            va64_arena_flush_tlb(arena);
            return VA64_OK;
        }
    }
    return VA64_ERR_FULL;
}

Va64Result va64_arena_unmap(Va64Arena *arena, uint64_t guest_va) {
    if (!arena) return VA64_ERR_INVALID_ARG;
    for (uint32_t i = 0; i < VA64_MAX_SEGMENTS; ++i) {
        if (arena->segments[i].active && arena->segments[i].guest_va == guest_va) {
            memset(&arena->segments[i], 0, sizeof(arena->segments[i]));
            if (arena->segment_count > 0u) arena->segment_count--;
            va64_arena_flush_tlb(arena);
            return VA64_OK;
        }
    }
    return VA64_ERR_NOT_FOUND;
}

void *va64_arena_translate(Va64Arena *arena, uint64_t guest_va) {
    if (!arena) return NULL;
    arena->tlb_misses++;
    for (uint32_t i = 0; i < VA64_MAX_SEGMENTS; ++i) {
        const Va64Segment *s = &arena->segments[i];
        if (!s->active) continue;
        if (guest_va >= s->guest_va && (guest_va - s->guest_va) < s->size) {
            uint64_t page_base = guest_va & ~(uint64_t)(VA64_TLB_PAGE_SIZE - 1u);
            /* Only cache in 4 KiB TLB if the entire page belongs to this segment */
            if (page_base >= s->guest_va &&
                (page_base - s->guest_va) + VA64_TLB_PAGE_SIZE <= s->size) {
                uint64_t page = page_base >> VA64_TLB_PAGE_SHIFT;
                Va64TlbEntry *e = &arena->tlb[page & (VA64_TLB_ENTRIES - 1u)];
                e->guest_page = page;
                e->host_page  = s->host_ptr + (page_base - s->guest_va);
            }
            return s->host_ptr + (guest_va - s->guest_va);
        }
    }
    return NULL;
}
