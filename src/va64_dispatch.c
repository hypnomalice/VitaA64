/* SPDX-License-Identifier: MIT */
#include "vitaa64/vitaa64_prx.h"

static Va64Result ensure_shard_loaded(Va64PrxManager *mgr, Va64ShardDesc *target) {
    if (target->loaded) return VA64_OK;

    /* Evict coldest unpinned shard if at resident shard cap */
    if (mgr->stats.loaded_shards >= mgr->max_loaded_shards) {
        Va64ShardDesc *victim = NULL;
        uint64_t oldest = UINT64_MAX;
        for (uint32_t i = 0; i < mgr->shard_count; ++i) {
            Va64ShardDesc *s = &mgr->shards[i];
            if (s->loaded && !s->pinned && s->last_use_tick < oldest) {
                oldest = s->last_use_tick;
                victim = s;
            }
        }
        if (!victim) return VA64_ERR_FULL;
        mgr->hooks.unload_shard(victim, mgr->hooks.user);
        victim->loaded = false;
        if (mgr->stats.loaded_shards > 0u) mgr->stats.loaded_shards--;
        mgr->stats.shard_evictions++;
    }

    Va64Result r = mgr->hooks.load_shard(target, mgr->hooks.user);
    if (r != VA64_OK) return r;
    target->loaded = true;
    mgr->stats.loaded_shards++;
    mgr->stats.shard_loads++;
    return VA64_OK;
}

static Va64LiftedFn binary_search_fn(const Va64FnEntry *table, uint32_t count, uint64_t guest_pc) {
    uint32_t lo = 0u, hi = count;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        uint64_t va = table[mid].guest_va;
        if (va == guest_pc) return table[mid].fn;
        if (va < guest_pc) lo = mid + 1u;
        else hi = mid;
    }
    return NULL;
}

Va64LiftedFn va64_dispatch_resolve(Va64PrxManager *mgr, uint64_t guest_pc) {
    if (!mgr) return NULL;
    mgr->tick_clock++;
    for (uint32_t i = 0; i < mgr->shard_count; ++i) {
        Va64ShardDesc *s = &mgr->shards[i];
        if (guest_pc >= s->va_start && guest_pc < s->va_end) {
            if (ensure_shard_loaded(mgr, s) != VA64_OK) return NULL;
            s->last_use_tick = mgr->tick_clock;
            if (!s->fn_table || s->fn_count == 0u) return NULL;
            Va64LiftedFn fn = binary_search_fn(s->fn_table, s->fn_count, guest_pc);
            if (fn) mgr->stats.dispatch_hits++;
            return fn;
        }
    }
    return NULL;
}

Va64Result va64_dispatch_call(Va64CpuCtx *ctx, uint64_t target_pc) {
    if (!ctx || !ctx->prx) return VA64_ERR_INVALID_ARG;
    Va64LiftedFn fn = va64_dispatch_resolve(ctx->prx, target_pc);
    if (!fn) return VA64_ERR_NOT_FOUND;
    ctx->pc = target_pc;
    fn(ctx);
    return VA64_OK;
}
