/* SPDX-License-Identifier: MIT */
#include "vitaa64/vitaa64_cpu.h"
#include "vitaa64/vitaa64_prx.h"

#ifdef VITAA64_HOST_ONLY
#include <time.h>
#endif

uint64_t va64_cntvct(void) {
#ifndef VITAA64_HOST_ONLY
    return (uint64_t)sceKernelGetSystemTimeWide();
#else
    struct timespec ts;
    if (timespec_get(&ts, TIME_UTC) != 0) {
        return (uint64_t)ts.tv_sec * 1000000ull + (uint64_t)(ts.tv_nsec / 1000l);
    }
    static uint64_t s_fallback = 0ull;
    return __atomic_add_fetch(&s_fallback, 1ull, __ATOMIC_RELAXED);
#endif
}

static inline void prx_lock(Va64PrxManager *mgr) {
#ifndef VITAA64_HOST_ONLY
    if (mgr->lock_init) sceKernelLockLwMutex(&mgr->lock, 1, NULL);
#else
    while (__atomic_test_and_set(&mgr->lock, __ATOMIC_ACQUIRE)) {
    }
#endif
}

static inline void prx_unlock(Va64PrxManager *mgr) {
#ifndef VITAA64_HOST_ONLY
    if (mgr->lock_init) sceKernelUnlockLwMutex(&mgr->lock, 1);
#else
    __atomic_clear(&mgr->lock, __ATOMIC_RELEASE);
#endif
}

static inline void ic_invalidate_locked(Va64PrxManager *mgr) {
    if (++mgr->ic_gen == 0u) mgr->ic_gen = 1u;
}

static void evict_excess_inactive_locked(Va64PrxManager *mgr, const Va64ShardDesc *keep) {
    while (mgr->stats.loaded_shards > mgr->max_loaded_shards) {
        Va64ShardDesc *victim = NULL;
        uint64_t oldest = UINT64_MAX;
        for (uint32_t i = 0; i < mgr->shard_count; ++i) {
            Va64ShardDesc *s = &mgr->shards[i];
            if (s != keep && s->loaded && !s->pinned && s->active_calls == 0u &&
                s->last_use_tick < oldest) {
                oldest = s->last_use_tick;
                victim = s;
            }
        }
        if (!victim) break;
        mgr->hooks.unload_shard(victim, mgr->hooks.user);
        victim->fn_table = NULL;
        victim->fn_count = 0u;
        victim->loaded   = false;
        if (mgr->stats.loaded_shards > 0u) mgr->stats.loaded_shards--;
        mgr->stats.shard_evictions++;
        ic_invalidate_locked(mgr);
    }
}

static Va64Result ensure_shard_loaded_locked(Va64PrxManager *mgr, Va64ShardDesc *target) {
    if (target->loaded) return VA64_OK;

    /* Evict coldest unpinned, INACTIVE shard(s) if at or above resident shard cap.
     * Shards with active_calls > 0 are on the live ARMv7 call stack and MUST NOT be unmapped. */
    while (mgr->stats.loaded_shards >= mgr->max_loaded_shards) {
        Va64ShardDesc *victim = NULL;
        uint64_t oldest = UINT64_MAX;
        for (uint32_t i = 0; i < mgr->shard_count; ++i) {
            Va64ShardDesc *s = &mgr->shards[i];
            if (s->loaded && !s->pinned && s->active_calls == 0u && s->last_use_tick < oldest) {
                oldest = s->last_use_tick;
                victim = s;
            }
        }
        if (!victim) {
            /* All loaded unpinned shards are currently active on call stacks: soft-allow
             * temporary overshoot so nested cross-shard calls never crash or falsely fail. */
            mgr->stats.eviction_blocked_active++;
            break;
        }
        mgr->hooks.unload_shard(victim, mgr->hooks.user);
        victim->fn_table = NULL;
        victim->fn_count = 0u;
        victim->loaded   = false;
        if (mgr->stats.loaded_shards > 0u) mgr->stats.loaded_shards--;
        mgr->stats.shard_evictions++;
        ic_invalidate_locked(mgr);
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

static Va64LiftedFn resolve_locked(Va64PrxManager *mgr, uint64_t guest_pc,
                                   Va64ShardDesc **out_shard) {
    if (out_shard) *out_shard = NULL;

    /* 1. Direct-mapped PC inline cache probe (O(1) hot path) */
    uint32_t ic_idx = (uint32_t)(guest_pc >> 2) & (VA64_DISPATCH_IC_SIZE - 1u);
    Va64DispatchIcEntry *ice = &mgr->ic[ic_idx];
    if (__builtin_expect(ice->gen == mgr->ic_gen && ice->guest_pc == guest_pc && ice->fn != NULL, 1)) {
        Va64ShardDesc *s = ice->shard;
        if (s == NULL || s->loaded) {
            if (s) s->last_use_tick = ++mgr->tick_clock;
            mgr->stats.dispatch_hits++;
            if (out_shard) *out_shard = s;
            return ice->fn;
        }
    }

    /* 2. Always-resident host thunks / hooks (checked before PRX shards) */
    if (mgr->thunk_table && mgr->thunk_count > 0u) {
        Va64LiftedFn thunk = binary_search_fn(mgr->thunk_table, mgr->thunk_count, guest_pc);
        if (thunk) {
            mgr->stats.dispatch_hits++;
            ice->guest_pc = guest_pc;
            ice->fn       = thunk;
            ice->shard    = NULL;
            ice->gen      = mgr->ic_gen;
            return thunk;
        }
    }

    /* 3. Shard VA range lookup + demand load + binary search */
    mgr->tick_clock++;
    for (uint32_t i = 0; i < mgr->shard_count; ++i) {
        Va64ShardDesc *s = &mgr->shards[i];
        if (guest_pc >= s->va_start && guest_pc < s->va_end) {
            if (ensure_shard_loaded_locked(mgr, s) != VA64_OK) return NULL;
            s->last_use_tick = mgr->tick_clock;
            if (!s->fn_table || s->fn_count == 0u) return NULL;
            Va64LiftedFn fn = binary_search_fn(s->fn_table, s->fn_count, guest_pc);
            if (fn) {
                mgr->stats.dispatch_hits++;
                ice->guest_pc = guest_pc;
                ice->fn       = fn;
                ice->shard    = s;
                ice->gen      = mgr->ic_gen;
                if (out_shard) *out_shard = s;
            }
            return fn;
        }
    }
    return NULL;
}

Va64LiftedFn va64_dispatch_resolve(Va64PrxManager *mgr, uint64_t guest_pc) {
    if (!mgr) return NULL;
    prx_lock(mgr);
    Va64LiftedFn fn = resolve_locked(mgr, guest_pc, NULL);
    prx_unlock(mgr);
    return fn;
}

void va64_dispatch_unwind(Va64CpuCtx *ctx, Va64CallFrame *stop_frame) {
    if (!ctx) return;
    while (ctx->call_frame != NULL && ctx->call_frame != stop_frame) {
        Va64CallFrame *f = ctx->call_frame;
        ctx->call_frame = f->prev;
        Va64PrxManager *mgr = f->mgr;
        Va64ShardDesc *shard = (Va64ShardDesc *)f->shard;
        if (mgr && shard) {
            prx_lock(mgr);
            if (shard->active_calls > 0u) shard->active_calls--;
            shard->last_use_tick = ++mgr->tick_clock;
            if (mgr->stats.loaded_shards > mgr->max_loaded_shards) {
                evict_excess_inactive_locked(mgr, NULL);
            }
            prx_unlock(mgr);
        }
    }
}

Va64Result va64_dispatch_call(Va64CpuCtx *ctx, uint64_t target_pc) {
    if (!ctx || !ctx->prx) return VA64_ERR_INVALID_ARG;
    Va64PrxManager *mgr = ctx->prx;
    Va64ShardDesc *shard = NULL;

    prx_lock(mgr);
    Va64LiftedFn fn = resolve_locked(mgr, target_pc, &shard);
    if (fn && shard) {
        shard->active_calls++;
    }
    prx_unlock(mgr);

    if (!fn) return VA64_ERR_NOT_FOUND;

    Va64CallFrame frame;
    if (shard) {
        frame.prev  = ctx->call_frame;
        frame.mgr   = mgr;
        frame.shard = shard;
        ctx->call_frame = &frame;
    }

    ctx->pc = target_pc;
    fn(ctx);

    if (shard) {
        /* If fn() did not already unwind past this frame, pop & decrement active_calls cleanly */
        if (ctx->call_frame == &frame) {
            va64_dispatch_unwind(ctx, frame.prev);
        }
    }
    return VA64_OK;
}

/* Compact lifted-code call/branch trampolines */
void va64_bl32(Va64CpuCtx *ctx, uint32_t target_va, uint32_t ret_va) {
    if (ctx->exc_pending) return;
    ctx->x[30] = (uint64_t)ret_va;
    if (ctx->prx) va64_dispatch_call(ctx, (uint64_t)target_va);
}

void va64_bl64(Va64CpuCtx *ctx, uint64_t target_va, uint64_t ret_va) {
    if (ctx->exc_pending) return;
    ctx->x[30] = ret_va;
    if (ctx->prx) va64_dispatch_call(ctx, target_va);
}

void va64_b32(Va64CpuCtx *ctx, uint32_t target_va) {
    if (ctx->exc_pending) return;
    if (ctx->prx) va64_dispatch_call(ctx, (uint64_t)target_va);
}

void va64_b64(Va64CpuCtx *ctx, uint64_t target_va) {
    if (ctx->exc_pending) return;
    if (ctx->prx) va64_dispatch_call(ctx, target_va);
}

void va64_blr(Va64CpuCtx *ctx, uint64_t target_va, uint64_t ret_va) {
    if (ctx->exc_pending) return;
    ctx->x[30] = ret_va;
    ctx->pc    = target_va;
    if (ctx->prx) va64_dispatch_call(ctx, target_va);
}
