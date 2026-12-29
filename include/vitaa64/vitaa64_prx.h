/* SPDX-License-Identifier: MIT */
#ifndef VITAA64_PRX_H
#define VITAA64_PRX_H

#include "vitaa64_types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint64_t     guest_va;
    Va64LiftedFn fn;
} Va64FnEntry;

typedef struct {
    uint32_t     shard_id;
    uint64_t     va_start;
    uint64_t     va_end;
    const char  *module_path;  /* e.g. "app0:shards/il2cpp_03.suprx" */
    bool         pinned;       /* true = never evicted by LRU */
    bool         loaded;
    int32_t      module_uid;   /* SceUID on Vita, or mock handle on host */
    uint64_t     last_use_tick;
    const Va64FnEntry *fn_table;
    uint32_t     fn_count;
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
    uint32_t loaded_shards;
} Va64PrxStats;

struct Va64PrxManager {
    Va64ShardDesc shards[VA64_MAX_SHARDS];
    uint32_t      shard_count;
    uint32_t      max_loaded_shards;
    uint64_t      tick_clock;
    Va64PrxHooks  hooks;
    Va64PrxStats  stats;
};

/** Initialize demand-paged PRX shard manager (defaults to max 4 concurrent loaded shards). */
void va64_prx_init(Va64PrxManager *mgr, uint32_t max_loaded_shards, const Va64PrxHooks *hooks);

/** Unload all non-pinned shards and reset manager state. */
void va64_prx_shutdown(Va64PrxManager *mgr);

/** Register a code shard covering guest VA range `[va_start, va_end)`. */
Va64Result va64_prx_register_shard(Va64PrxManager *mgr, uint32_t shard_id,
                                   uint64_t va_start, uint64_t va_end,
                                   const char *module_path, bool pinned);

/** Bind a sorted function table to an already-loaded shard (called by shard init or loader hook). */
Va64Result va64_prx_bind_table(Va64PrxManager *mgr, uint32_t shard_id,
                               const Va64FnEntry *entries, uint32_t count);

/**
 * Resolve a 64-bit guest code VA to its lifted ARMv7 function pointer.
 * Automatically demand-loads the owning `.suprx` shard (evicting the coldest unpinned shard
 * via LRU if `loaded_shards >= max_loaded_shards`).
 */
Va64LiftedFn va64_dispatch_resolve(Va64PrxManager *mgr, uint64_t guest_pc);

/** Indirect call trampoline for lifted AArch64 `BLR Xn` instructions. */
Va64Result va64_dispatch_call(Va64CpuCtx *ctx, uint64_t target_pc);

#ifdef __cplusplus
}
#endif

#endif /* VITAA64_PRX_H */
