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

struct Va64Arena {
    Va64Segment  segments[VA64_MAX_SEGMENTS];
    uint32_t     segment_count;
    uint32_t     tlb_gen;              /* Monotonic non-zero generation for per-ctx TLB invalidation */
    Va64TlbEntry tlb[VA64_TLB_ENTRIES];/* Legacy/single-thread TLB used by va64_arena_translate_fast */
    uint64_t     compressed_heap_base; /* Base guest VA for 32-bit compressed pointers (8B-aligned) */
    uint64_t     tlb_hits;
    uint64_t     tlb_misses;
};

/** Initialize a segmented 64-bit -> 32-bit Vita address translation arena. */
void va64_arena_init(Va64Arena *arena, uint64_t compressed_heap_base);

/** Flush software 4 KiB TLB and bump tlb_gen (called automatically on map/unmap). */
void va64_arena_flush_tlb(Va64Arena *arena);

/** Map a 64-bit guest VA segment onto a 32-bit Vita host buffer. */
Va64Result va64_arena_map(Va64Arena *arena, uint64_t guest_va, void *host_ptr,
                          size_t size, uint32_t perms);

/** Unmap a previously registered guest VA segment. */
Va64Result va64_arena_unmap(Va64Arena *arena, uint64_t guest_va);

/** Translate a 64-bit guest VA to a host pointer via segment table (fills arena->tlb). */
void *va64_arena_translate(Va64Arena *arena, uint64_t guest_va);

/** Thread-safe per-context translation (fills ctx->tlb, lazily flushed via arena->tlb_gen). */
void *va64_ctx_translate(Va64CpuCtx *ctx, uint64_t guest_va);

/** Thread-safe per-context translation verifying `[guest_va, guest_va + nbytes)` fits one segment. */
void *va64_ctx_translate_span(Va64CpuCtx *ctx, uint64_t guest_va, size_t nbytes);

/** Explicitly bind a contiguous guest stack window `[guest_va_lo, guest_va_lo + size)` on ctx. */
void va64_ctx_set_stack_window(Va64CpuCtx *ctx, uint64_t guest_va_lo, void *host_ptr, uint32_t size);

/** Explicitly bind a primary flat-bias guest window `[guest_va_lo, guest_va_lo + size)` on ctx. */
void va64_ctx_bind_flat_window(Va64CpuCtx *ctx, uint64_t guest_va_lo, void *host_ptr, size_t size);

/** Fast inline TLB probe on Va64Arena (single-threaded / diagnostic use). */
static inline void *va64_arena_translate_fast(Va64Arena *arena, uint64_t guest_va) {
    uint64_t page = guest_va >> VA64_TLB_PAGE_SHIFT;
    if (__builtin_expect((uint32_t)(page >> 32) == 0u, 1)) {
        Va64TlbEntry *e = &arena->tlb[(uint32_t)page & (VA64_TLB_ENTRIES - 1u)];
        if (__builtin_expect(e->guest_page == (uint32_t)page && e->host_page != NULL, 1)) {
#if defined(VA64_PROFILE_TLB) || defined(VITAA64_HOST_ONLY)
            arena->tlb_hits++;
#endif
            return e->host_page + ((uint32_t)guest_va & (VA64_TLB_PAGE_SIZE - 1u));
        }
    }
    return va64_arena_translate(arena, guest_va);
}

/** Fast inline per-thread span translation (stack-window -> flat-bias -> 4 KiB TLB -> segment lookup).
 * Returns NULL if the access is unmapped OR straddles a non-contiguous segment boundary. */
static inline void *va64_ctx_translate_span_fast(Va64CpuCtx *ctx, uint64_t guest_va, size_t nbytes) {
    Va64Arena *arena = ctx->arena;
    if (__builtin_expect(arena != NULL, 1)) {
        /* Relaxed load avoids DMB ISH on every memory op; acquire fence runs on miss/flush. */
        uint32_t gen = __atomic_load_n(&arena->tlb_gen, __ATOMIC_RELAXED);
        if (__builtin_expect(ctx->tlb_gen != gen, 0)) {
            return va64_ctx_translate_span(ctx, guest_va, nbytes);
        }
        /* 1. Contiguous [SP, #imm] stack-window fast path (no TLB index or 4 KiB page split) */
        if (ctx->stack_host != NULL && ctx->stack_size >= nbytes) {
            uint64_t off = guest_va - ctx->stack_va_lo;
            if (off <= (uint64_t)ctx->stack_size - nbytes) {
                return ctx->stack_host + (size_t)off;
            }
        }
        /* 2. Flat-bias fast path for primary contiguous guest region (single add on ARMv7) */
        if (__builtin_expect(ctx->flat_guest_hi > ctx->flat_guest_lo, 1)) {
            uint64_t f_len = ctx->flat_guest_hi - ctx->flat_guest_lo;
            uint64_t f_off = guest_va - ctx->flat_guest_lo;
            if (__builtin_expect(f_len >= nbytes && f_off <= f_len - nbytes, 1)) {
                return (void *)(ctx->flat_bias + (uintptr_t)guest_va);
            }
        }
        /* 3. Per-thread 4 KiB TLB fast path (only when access stays within one 4 KiB page) */
        uint32_t page_off = (uint32_t)guest_va & (VA64_TLB_PAGE_SIZE - 1u);
        uint64_t page = guest_va >> VA64_TLB_PAGE_SHIFT;
        if (__builtin_expect(nbytes <= VA64_TLB_PAGE_SIZE &&
                             page_off <= (VA64_TLB_PAGE_SIZE - nbytes) &&
                             (uint32_t)(page >> 32) == 0u, 1)) {
            Va64TlbEntry *e = &ctx->tlb[(uint32_t)page & (VA64_TLB_ENTRIES - 1u)];
            if (__builtin_expect(e->guest_page == (uint32_t)page && e->host_page != NULL, 1)) {
                return e->host_page + page_off;
            }
        }
        return va64_ctx_translate_span(ctx, guest_va, nbytes);
    }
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

/** Fast inline per-thread single-byte TLB probe on Va64CpuCtx (lock-free & thread-safe). */
static inline void *va64_ctx_translate_fast(Va64CpuCtx *ctx, uint64_t guest_va) {
    return va64_ctx_translate_span_fast(ctx, guest_va, 1u);
}

/**
 * Compressed 64-bit -> 32-bit pointer codec (8-byte alignment shift -> ~32 GiB span in 32 bits).
 * Non-null pointers are biased by +1 so `compressed_heap_base` never collides with 0 (NULL).
 */
static inline uint32_t va64_ptr_compress(const Va64Arena *arena, uint64_t guest_va) {
    if (guest_va == 0u) return 0u;
    return (uint32_t)(((guest_va - arena->compressed_heap_base) >> 3) + 1u);
}

static inline uint64_t va64_ptr_decompress(const Va64Arena *arena, uint32_t cptr) {
    if (cptr == 0u) return 0u;
    return arena->compressed_heap_base + ((uint64_t)(cptr - 1u) << 3);
}

#ifdef __cplusplus
}
#endif

#endif /* VITAA64_ARENA_H */
