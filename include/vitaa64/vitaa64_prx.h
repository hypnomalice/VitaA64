/* SPDX-License-Identifier: MIT */
#ifndef VITAA64_PRX_H
#define VITAA64_PRX_H

#include "vitaa64_types.h"

#ifndef VITAA64_HOST_ONLY
#include <psp2/kernel/threadmgr.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint64_t     guest_va;
    Va64LiftedFn fn;
} Va64FnEntry;

/** Boot argument passed into a Vita `.suprx` shard's `module_start(argc, argp)`. */
typedef struct {
    Va64PrxManager *mgr;
    uint32_t        shard_id;
    /* Function pointer so `.suprx` modules can bind without needing custom Vita NID exports */
    Va64Result    (*bind_table)(Va64PrxManager *mgr, uint32_t shard_id,
                                const Va64FnEntry *entries, uint32_t count);
} Va64ShardBootArg;

typedef struct {
    uint32_t        shard_id;
    uint64_t        va_start;
    uint64_t        va_end;
    const char     *module_path;  /* e.g. "app0:shards/il2cpp_03.suprx" */
    bool            pinned;       /* true = never evicted by LRU */
    bool            loaded;
    int32_t         module_uid;   /* SceUID on Vita, or mock handle on host */
    uint32_t        active_calls; /* Refcount of live call frames inside this shard (forbids eviction) */
    uint64_t        last_use_tick;
    const Va64FnEntry *fn_table;
    uint32_t        fn_count;
    Va64PrxManager *owner;        /* Owning manager (passed to .suprx module_start) */
} Va64ShardDesc;

/** Optional custom shard loader hooks (defaults to sceKernelLoadStartModule/Unload on Vita). */
typedef struct {
    Va64Result (*load_shard)(Va64ShardDesc *shard, void *user);
    void       (*unload_shard)(Va64ShardDesc *shard, void *user);
    void      *user;
} Va64PrxHooks;

typedef struct {
    uint64_t dispatch_hits;
    uint64_t shard_loads;
    uint64_t shard_evictions;
    uint64_t eviction_blocked_active;
    uint32_t loaded_shards;
} Va64PrxStats;

#define VA64_DISPATCH_IC_SIZE 64u /* Direct-mapped PC inline cache (power of 2) */

typedef struct {
    uint64_t       guest_pc;
    Va64LiftedFn   fn;
    Va64ShardDesc *shard; /* NULL for host thunks */
    uint32_t       gen;   /* Valid iff gen == mgr->ic_gen */
} Va64DispatchIcEntry;

struct Va64PrxManager {
    Va64ShardDesc       shards[VA64_MAX_SHARDS];
    uint32_t            shard_count;
    uint32_t            max_loaded_shards;
    uint64_t            tick_clock;
    Va64PrxHooks        hooks;
    Va64PrxStats        stats;
    /* Optional sorted table of always-resident host thunks / hooks (checked before PRX shards) */
    const Va64FnEntry  *thunk_table;
    uint32_t            thunk_count;
    /* Small direct-mapped PC inline cache (invalidated via ic_gen on unload/bind/thunk update) */
    uint32_t            ic_gen;
    Va64DispatchIcEntry ic[VA64_DISPATCH_IC_SIZE];
    /* Internal synchronization for multithreaded dispatch & shard load/eviction */
#ifndef VITAA64_HOST_ONLY
    SceKernelLwMutexWork lock;
    bool                 lock_init;
#else
    volatile uint32_t    lock;
#endif
};

/** Initialize demand-paged PRX shard manager (defaults to max 4 concurrent loaded shards). */
void va64_prx_init(Va64PrxManager *mgr, uint32_t max_loaded_shards, const Va64PrxHooks *hooks);

/** Unload all loaded shards and reset manager state. */
void va64_prx_shutdown(Va64PrxManager *mgr);

/** Register a sorted table of always-resident host thunks/hooks (checked before PRX shards). */
Va64Result va64_prx_register_thunks(Va64PrxManager *mgr, const Va64FnEntry *entries, uint32_t count);

/** Register a code shard covering guest VA range `[va_start, va_end)`. */
Va64Result va64_prx_register_shard(Va64PrxManager *mgr, uint32_t shard_id,
                                   uint64_t va_start, uint64_t va_end,
                                   const char *module_path, bool pinned);

/** Bind a sorted function table to an already-loaded shard (called by shard init or loader hook). */
Va64Result va64_prx_bind_table(Va64PrxManager *mgr, uint32_t shard_id,
                               const Va64FnEntry *entries, uint32_t count);

/**
 * Resolve a 64-bit guest code VA to its lifted ARMv7 function pointer.
 * Automatically demand-loads the owning `.suprx` shard (evicting the coldest unpinned,
 * inactive shard via LRU if `loaded_shards >= max_loaded_shards`).
 */
Va64LiftedFn va64_dispatch_resolve(Va64PrxManager *mgr, uint64_t guest_pc);

/** Indirect call trampoline for lifted AArch64 `BLR Xn` / cross-shard calls (refcount-safe). */
Va64Result va64_dispatch_call(Va64CpuCtx *ctx, uint64_t target_pc);

/** Capture current active call-frame marker before a `setjmp` exception handler boundary. */
static inline Va64CallFrame *va64_dispatch_mark(const Va64CpuCtx *ctx) {
    return ctx ? ctx->call_frame : NULL;
}

/**
 * Release `active_calls` for every dispatched PRX frame down to `stop_frame` (NULL = unwind all).
 * MUST be called BEFORE `longjmp` while bypassed stack frames are still live so `active_calls`
 * can never leak on guest C++/IL2CPP exception unwind.
 */
void va64_dispatch_unwind(Va64CpuCtx *ctx, Va64CallFrame *stop_frame);

/* Compact lifted-code branch/call helpers (minimize Thumb-2 call-site size). */
void va64_bl32(Va64CpuCtx *ctx, uint32_t target_va, uint32_t ret_va);
void va64_bl64(Va64CpuCtx *ctx, uint64_t target_va, uint64_t ret_va);
void va64_b32(Va64CpuCtx *ctx, uint32_t target_va);
void va64_b64(Va64CpuCtx *ctx, uint64_t target_va);
void va64_blr(Va64CpuCtx *ctx, uint64_t target_va, uint64_t ret_va);

/** Optional monomorphic call-site IC slot (emitted by va64_lift.py --inline-cache).
 * Latches pinned shards and host thunks only (unpinned shards fall back to per-ctx IC). */
typedef struct {
    uint64_t     guest_pc;
    Va64LiftedFn fn;
    uint32_t     gen;
} Va64CallSiteIc;

void va64_call_ic_miss(Va64CpuCtx *ctx, Va64CallSiteIc *ic, uint64_t target_va, uint64_t ret_va);

static inline void va64_call_ic(Va64CpuCtx *ctx, Va64CallSiteIc *ic,
                                uint64_t target_va, uint64_t ret_va) {
    if (__builtin_expect(ctx->exc_pending != 0u, 0)) return;
    Va64PrxManager *mgr = ctx->prx;
    if (__builtin_expect(mgr != NULL, 1)) {
        uint32_t cur_gen = __atomic_load_n(&mgr->ic_gen, __ATOMIC_RELAXED);
        uint32_t ic_gen  = __atomic_load_n(&ic->gen, __ATOMIC_RELAXED);
        if (__builtin_expect(ic_gen == cur_gen && ic->guest_pc == target_va && ic->fn != NULL, 1)) {
            ctx->x[30] = ret_va;
            ctx->pc    = target_va;
            ic->fn(ctx);
            return;
        }
    }
    va64_call_ic_miss(ctx, ic, target_va, ret_va);
}

#ifdef __cplusplus
}
#endif

#endif /* VITAA64_PRX_H */
