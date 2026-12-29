/* SPDX-License-Identifier: MIT */
#include "vitaa64/vitaa64_arena.h"
#include <string.h>

void va64_arena_flush_tlb(Va64Arena *arena) {
    if (!arena) return;
    for (uint32_t i = 0; i < VA64_TLB_ENTRIES; ++i) {
        arena->tlb[i].guest_page = VA64_TLB_INVALID_PAGE;
        arena->tlb[i].host_page  = NULL;
    }
    /* Bump non-zero generation so all per-thread ctx->tlb caches & stack windows self-invalidate */
    uint32_t next = __atomic_add_fetch(&arena->tlb_gen, 1u, __ATOMIC_RELEASE);
    if (next == 0u) {
        __atomic_store_n(&arena->tlb_gen, 1u, __ATOMIC_RELEASE);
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
            __atomic_store_n(&arena->segments[i].active, true, __ATOMIC_RELEASE);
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
            __atomic_store_n(&arena->segments[i].active, false, __ATOMIC_RELEASE);
            memset(&arena->segments[i], 0, sizeof(arena->segments[i]));
            if (arena->segment_count > 0u) arena->segment_count--;
            va64_arena_flush_tlb(arena);
            return VA64_OK;
        }
    }
    return VA64_ERR_NOT_FOUND;
}

static void *arena_lookup_segment(const Va64Arena *arena, uint64_t guest_va, size_t nbytes,
                                  uint32_t *out_page, uint8_t **out_host_page,
                                  const Va64Segment **out_seg) {
    for (uint32_t i = 0; i < VA64_MAX_SEGMENTS; ++i) {
        const Va64Segment *s = &arena->segments[i];
        if (!__atomic_load_n(&s->active, __ATOMIC_ACQUIRE)) continue;
        if (guest_va >= s->guest_va) {
            uint64_t rel = guest_va - s->guest_va;
            if (rel < s->size) {
                /* If the requested span crosses past the end of this segment, return NULL so
                 * the caller falls back to bytewise/split access without overflowing host_ptr. */
                if (nbytes > s->size - rel) {
                    return NULL;
                }
                if (out_seg) *out_seg = s;
                uint64_t page_base = guest_va & ~(uint64_t)(VA64_TLB_PAGE_SIZE - 1u);
                uint64_t page_num  = page_base >> VA64_TLB_PAGE_SHIFT;
                if (out_page && out_host_page &&
                    page_num < (uint64_t)VA64_TLB_INVALID_PAGE &&
                    page_base >= s->guest_va &&
                    (page_base - s->guest_va) + VA64_TLB_PAGE_SIZE <= s->size) {
                    *out_page      = (uint32_t)page_num;
                    *out_host_page = s->host_ptr + (size_t)(page_base - s->guest_va);
                }
                return s->host_ptr + (size_t)rel;
            }
        }
    }
    return NULL;
}

void *va64_arena_translate(Va64Arena *arena, uint64_t guest_va) {
    if (!arena) return NULL;
    arena->tlb_misses++;
    uint32_t page = VA64_TLB_INVALID_PAGE;
    uint8_t *host_page = NULL;
    void *res = arena_lookup_segment(arena, guest_va, 1u, &page, &host_page, NULL);
    if (res && page != VA64_TLB_INVALID_PAGE) {
        Va64TlbEntry *e = &arena->tlb[page & (VA64_TLB_ENTRIES - 1u)];
        e->guest_page = page;
        e->host_page  = host_page;
    }
    return res;
}

void va64_ctx_set_stack_window(Va64CpuCtx *ctx, uint64_t guest_va_lo, void *host_ptr, uint32_t size) {
    if (!ctx) return;
    if (!host_ptr || size == 0u) {
        ctx->stack_va_lo = 0ull;
        ctx->stack_host  = NULL;
        ctx->stack_size  = 0u;
        return;
    }
    ctx->stack_va_lo = guest_va_lo;
    ctx->stack_host  = (uint8_t *)host_ptr;
    ctx->stack_size  = size;
}

void va64_ctx_bind_flat_window(Va64CpuCtx *ctx, uint64_t guest_va_lo, void *host_ptr, size_t size) {
    if (!ctx) return;
    if (!host_ptr || size == 0u || (UINT64_MAX - guest_va_lo) < (uint64_t)size) {
        ctx->flat_guest_lo = 0ull;
        ctx->flat_guest_hi = 0ull;
        ctx->flat_bias     = 0u;
        return;
    }
    if (ctx->arena != NULL && ctx->tlb_gen == 0u) {
        for (uint32_t i = 0; i < VA64_TLB_ENTRIES; ++i) {
            ctx->tlb[i].guest_page = VA64_TLB_INVALID_PAGE;
            ctx->tlb[i].host_page  = NULL;
        }
        ctx->tlb_gen = __atomic_load_n(&ctx->arena->tlb_gen, __ATOMIC_ACQUIRE);
    }
    ctx->flat_guest_lo = guest_va_lo;
    ctx->flat_guest_hi = guest_va_lo + (uint64_t)size;
    ctx->flat_bias     = (uintptr_t)host_ptr - (uintptr_t)guest_va_lo;
}

static void ctx_populate_flat_window(Va64CpuCtx *ctx, const Va64Arena *arena) {
    const Va64Segment *best = NULL;
    for (uint32_t i = 0; i < VA64_MAX_SEGMENTS; ++i) {
        const Va64Segment *s = &arena->segments[i];
        if (!__atomic_load_n(&s->active, __ATOMIC_ACQUIRE)) continue;
        if (s->size == 0u || (UINT64_MAX - s->guest_va) < (uint64_t)s->size) continue;
        if (!best || s->size > best->size) {
            best = s;
        }
    }
    if (best) {
        ctx->flat_guest_lo = best->guest_va;
        ctx->flat_guest_hi = best->guest_va + (uint64_t)best->size;
        ctx->flat_bias     = (uintptr_t)best->host_ptr - (uintptr_t)best->guest_va;
    } else {
        ctx->flat_guest_lo = 0ull;
        ctx->flat_guest_hi = 0ull;
        ctx->flat_bias     = 0u;
    }
}

void *va64_ctx_translate_span(Va64CpuCtx *ctx, uint64_t guest_va, size_t nbytes) {
    if (!ctx) return NULL;
    Va64Arena *arena = ctx->arena;
    if (!arena) {
        if (ctx->stack_host != NULL && ctx->stack_size >= nbytes) {
            uint64_t off = guest_va - ctx->stack_va_lo;
            if (off <= (uint64_t)ctx->stack_size - nbytes) {
                return ctx->stack_host + (size_t)off;
            }
        }
        if (ctx->flat_guest_hi > ctx->flat_guest_lo) {
            uint64_t f_len = ctx->flat_guest_hi - ctx->flat_guest_lo;
            uint64_t f_off = guest_va - ctx->flat_guest_lo;
            if (f_len >= nbytes && f_off <= f_len - nbytes) {
                return (void *)(ctx->flat_bias + (uintptr_t)guest_va);
            }
        }
        return NULL;
    }
    uint32_t gen = __atomic_load_n(&arena->tlb_gen, __ATOMIC_ACQUIRE);
    if (__builtin_expect(ctx->tlb_gen != gen, 0)) {
        for (uint32_t i = 0; i < VA64_TLB_ENTRIES; ++i) {
            ctx->tlb[i].guest_page = VA64_TLB_INVALID_PAGE;
            ctx->tlb[i].host_page  = NULL;
        }
        ctx->stack_host    = NULL;
        ctx->stack_size    = 0u;
        ctx->stack_va_lo   = 0ull;
        ctx->flat_guest_lo = 0ull;
        ctx->flat_guest_hi = 0ull;
        ctx->flat_bias     = 0u;
        ctx->tlb_gen       = gen;
        ctx_populate_flat_window(ctx, arena);
    }
#if defined(VA64_PROFILE_TLB)
    arena->tlb_misses++;
#endif
    uint32_t page = VA64_TLB_INVALID_PAGE;
    uint8_t *host_page = NULL;
    const Va64Segment *seg = NULL;
    void *res = arena_lookup_segment(arena, guest_va, nbytes, &page, &host_page, &seg);
    if (res) {
        if (page != VA64_TLB_INVALID_PAGE) {
            Va64TlbEntry *e = &ctx->tlb[page & (VA64_TLB_ENTRIES - 1u)];
            e->guest_page = page;
            e->host_page  = host_page;
        }
        /* Auto-cache the contiguous stack window when accessing the segment containing ctx->sp */
        if (seg && ctx->stack_host == NULL && ctx->sp >= seg->guest_va &&
            (ctx->sp - seg->guest_va) <= seg->size && seg->size <= UINT32_MAX) {
            ctx->stack_va_lo = seg->guest_va;
            ctx->stack_host  = seg->host_ptr;
            ctx->stack_size  = (uint32_t)seg->size;
        }
    }
    return res;
}

void *va64_ctx_translate(Va64CpuCtx *ctx, uint64_t guest_va) {
    return va64_ctx_translate_span(ctx, guest_va, 1u);
}
