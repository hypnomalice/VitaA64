/* SPDX-License-Identifier: MIT */
#include "vitaa64/vitaa64_cpu.h"
#include "vitaa64/vitaa64_prx.h"
#include <string.h>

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
    uint32_t next = __atomic_add_fetch(&mgr->ic_gen, 1u, __ATOMIC_SEQ_CST);
    if (next == 0u) __atomic_store_n(&mgr->ic_gen, 1u, __ATOMIC_SEQ_CST);
}

static bool try_unload_victim_locked(Va64PrxManager *mgr, Va64ShardDesc *victim) {
    /* Publish loaded=false with SEQ_CST so lock-free callers stop acquiring this shard,
     * then re-check active_calls after SEQ_CST to close the acquire/evict race window. */
    __atomic_store_n(&victim->loaded, false, __ATOMIC_SEQ_CST);
    ic_invalidate_locked(mgr);
    if (__atomic_load_n(&victim->active_calls, __ATOMIC_SEQ_CST) != 0u) {
        __atomic_store_n(&victim->loaded, true, __ATOMIC_RELEASE);
        return false;
    }
    mgr->hooks.unload_shard(victim, mgr->hooks.user);
    victim->fn_table = NULL;
    victim->fn_count = 0u;
    __atomic_store_n(&victim->loaded, false, __ATOMIC_RELEASE);
    if (mgr->stats.loaded_shards > 0u) {
        __atomic_sub_fetch(&mgr->stats.loaded_shards, 1u, __ATOMIC_RELEASE);
    }
    mgr->stats.shard_evictions++;
    return true;
}

static void evict_excess_inactive_locked(Va64PrxManager *mgr, const Va64ShardDesc *keep) {
    while (__atomic_load_n(&mgr->stats.loaded_shards, __ATOMIC_RELAXED) > mgr->max_loaded_shards) {
        Va64ShardDesc *victim = NULL;
        uint64_t oldest = UINT64_MAX;
        for (uint32_t i = 0; i < mgr->shard_count; ++i) {
            Va64ShardDesc *s = &mgr->shards[i];
            if (s != keep && s->loaded && !s->pinned &&
                __atomic_load_n(&s->active_calls, __ATOMIC_ACQUIRE) == 0u &&
                s->last_use_tick < oldest) {
                oldest = s->last_use_tick;
                victim = s;
            }
        }
        if (!victim) break;
        (void)try_unload_victim_locked(mgr, victim);
    }
}

static Va64Result ensure_shard_loaded_locked(Va64PrxManager *mgr, Va64ShardDesc *target) {
    if (target->loaded) return VA64_OK;

    /* Evict coldest unpinned, INACTIVE shard(s) if at or above resident shard cap.
     * Shards with active_calls > 0 are on the live ARMv7 call stack and MUST NOT be unmapped. */
    while (__atomic_load_n(&mgr->stats.loaded_shards, __ATOMIC_RELAXED) >= mgr->max_loaded_shards) {
        Va64ShardDesc *victim = NULL;
        uint64_t oldest = UINT64_MAX;
        for (uint32_t i = 0; i < mgr->shard_count; ++i) {
            Va64ShardDesc *s = &mgr->shards[i];
            if (s->loaded && !s->pinned &&
                __atomic_load_n(&s->active_calls, __ATOMIC_ACQUIRE) == 0u &&
                s->last_use_tick < oldest) {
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
        (void)try_unload_victim_locked(mgr, victim);
    }

    Va64Result r = mgr->hooks.load_shard(target, mgr->hooks.user);
    if (r != VA64_OK) return r;
    __atomic_store_n(&target->loaded, true, __ATOMIC_RELEASE);
    __atomic_add_fetch(&mgr->stats.loaded_shards, 1u, __ATOMIC_RELEASE);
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

    uint32_t cur_gen = __atomic_load_n(&mgr->ic_gen, __ATOMIC_RELAXED);

    /* 1. Direct-mapped PC inline cache probe (O(1) hot path) */
    uint32_t ic_idx = (uint32_t)(guest_pc >> 2) & (VA64_DISPATCH_IC_SIZE - 1u);
    Va64DispatchIcEntry *ice = &mgr->ic[ic_idx];
    if (__builtin_expect(ice->gen == cur_gen && ice->guest_pc == guest_pc && ice->fn != NULL, 1)) {
        Va64ShardDesc *s = ice->shard;
        if (s == NULL || s->loaded) {
            if (s && s->last_use_tick != mgr->tick_clock) {
                s->last_use_tick = mgr->tick_clock;
            }
#ifdef VA64_PROFILE_DISPATCH
            mgr->stats.dispatch_hits++;
#endif
            if (out_shard) *out_shard = s;
            return ice->fn;
        }
    }

    /* 2. Always-resident host thunks / hooks (checked before PRX shards) */
    if (mgr->thunk_table && mgr->thunk_count > 0u) {
        Va64LiftedFn thunk = binary_search_fn(mgr->thunk_table, mgr->thunk_count, guest_pc);
        if (thunk) {
#ifdef VA64_PROFILE_DISPATCH
            mgr->stats.dispatch_hits++;
#endif
            ice->guest_pc = guest_pc;
            ice->fn       = thunk;
            ice->shard    = NULL;
            ice->gen      = cur_gen;
            return thunk;
        }
    }

    /* 3. Shard VA range lookup + demand load + binary search */
    uint64_t next_tick = __atomic_add_fetch(&mgr->tick_clock, 1ull, __ATOMIC_RELAXED);
    for (uint32_t i = 0; i < mgr->shard_count; ++i) {
        Va64ShardDesc *s = &mgr->shards[i];
        if (guest_pc >= s->va_start && guest_pc < s->va_end) {
            if (ensure_shard_loaded_locked(mgr, s) != VA64_OK) return NULL;
            s->last_use_tick = next_tick;
            if (!s->fn_table || s->fn_count == 0u) return NULL;
            Va64LiftedFn fn = binary_search_fn(s->fn_table, s->fn_count, guest_pc);
            if (fn) {
#ifdef VA64_PROFILE_DISPATCH
                mgr->stats.dispatch_hits++;
#endif
                ice->guest_pc = guest_pc;
                ice->fn       = fn;
                ice->shard    = s;
                ice->gen      = __atomic_load_n(&mgr->ic_gen, __ATOMIC_RELAXED);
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
            __atomic_fetch_sub(&shard->active_calls, 1u, __ATOMIC_RELEASE);
            if (__builtin_expect(__atomic_load_n(&mgr->stats.loaded_shards, __ATOMIC_RELAXED) >
                                 mgr->max_loaded_shards, 0)) {
                prx_lock(mgr);
                if (mgr->stats.loaded_shards > mgr->max_loaded_shards) {
                    evict_excess_inactive_locked(mgr, NULL);
                }
                prx_unlock(mgr);
            }
        }
    }
}

static inline void dispatch_release_unpinned(Va64CpuCtx *ctx, Va64PrxManager *mgr,
                                             Va64ShardDesc *shard, Va64CallFrame *frame) {
    if (__builtin_expect(ctx->call_frame == frame, 1)) {
        ctx->call_frame = frame->prev;
        __atomic_fetch_sub(&shard->active_calls, 1u, __ATOMIC_RELEASE);
        if (__builtin_expect(__atomic_load_n(&mgr->stats.loaded_shards, __ATOMIC_RELAXED) >
                             mgr->max_loaded_shards, 0)) {
            prx_lock(mgr);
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

    uint32_t cur_gen = __atomic_load_n(&mgr->ic_gen, __ATOMIC_RELAXED);
    uint32_t ic_idx = ((uint32_t)(target_pc >> 2) ^ (uint32_t)(target_pc >> 10)) &
                      (VA64_CTX_IC_SIZE - 1u);
    Va64CtxIcEntry *ce = &ctx->ic[ic_idx];

    /* 1. Lock-free per-thread 256-entry IC fast path */
    if (__builtin_expect(ctx->ic_mgr == mgr && ce->gen == cur_gen &&
                         ce->guest_pc == target_pc && ce->fn != NULL, 1)) {
        Va64LiftedFn fn = ce->fn;
        if (__builtin_expect(ce->pinned != 0u, 1)) {
            /* Pinned shard or host thunk: bypass prx_lock, active_calls, and Va64CallFrame */
#ifdef VA64_PROFILE_DISPATCH
            __atomic_add_fetch(&mgr->stats.dispatch_hits, 1ull, __ATOMIC_RELAXED);
#endif
            ctx->pc = target_pc;
            fn(ctx);
            return VA64_OK;
        }
        Va64ShardDesc *shard = (Va64ShardDesc *)ce->shard;
        if (__builtin_expect(shard != NULL, 1)) {
            /* Unpinned shard: lock-free atomic refcount paired with SEQ_CST eviction check */
            __atomic_fetch_add(&shard->active_calls, 1u, __ATOMIC_SEQ_CST);
            if (__builtin_expect(__atomic_load_n(&shard->loaded, __ATOMIC_ACQUIRE) &&
                                 __atomic_load_n(&mgr->ic_gen, __ATOMIC_RELAXED) == cur_gen, 1)) {
                uint64_t clk = __atomic_load_n(&mgr->tick_clock, __ATOMIC_RELAXED);
                if (__builtin_expect(shard->last_use_tick != clk, 0)) {
                    shard->last_use_tick = clk;
                }
#ifdef VA64_PROFILE_DISPATCH
                __atomic_add_fetch(&mgr->stats.dispatch_hits, 1ull, __ATOMIC_RELAXED);
#endif
                Va64CallFrame frame;
                frame.prev      = ctx->call_frame;
                frame.mgr       = mgr;
                frame.shard     = shard;
                ctx->call_frame = &frame;

                ctx->pc = target_pc;
                fn(ctx);

                dispatch_release_unpinned(ctx, mgr, shard, &frame);
                return VA64_OK;
            }
            /* Concurrent eviction raced ahead of us; release refcount and take slow path */
            __atomic_fetch_sub(&shard->active_calls, 1u, __ATOMIC_RELEASE);
        }
    }

    /* 2. Slow path: resolve under prx_lock and refill per-thread IC */
    if (__builtin_expect(ctx->ic_mgr != mgr, 0)) {
        memset(ctx->ic, 0, sizeof(ctx->ic));
        ctx->ic_mgr = mgr;
    }

    Va64ShardDesc *shard = NULL;
    prx_lock(mgr);
    Va64LiftedFn fn = resolve_locked(mgr, target_pc, &shard);
    uint32_t resolved_gen = __atomic_load_n(&mgr->ic_gen, __ATOMIC_RELAXED);
    bool is_pinned = (shard == NULL || shard->pinned);
    if (fn && !is_pinned) {
        __atomic_fetch_add(&shard->active_calls, 1u, __ATOMIC_ACQ_REL);
    }
    prx_unlock(mgr);

    if (!fn) return VA64_ERR_NOT_FOUND;

    ce->guest_pc = target_pc;
    ce->fn       = fn;
    ce->shard    = shard;
    ce->pinned   = is_pinned ? 1u : 0u;
    ce->gen      = resolved_gen;

    if (is_pinned) {
        ctx->pc = target_pc;
        fn(ctx);
        return VA64_OK;
    }

    Va64CallFrame frame;
    frame.prev      = ctx->call_frame;
    frame.mgr       = mgr;
    frame.shard     = shard;
    ctx->call_frame = &frame;

    ctx->pc = target_pc;
    fn(ctx);

    dispatch_release_unpinned(ctx, mgr, shard, &frame);
    return VA64_OK;
}

void va64_call_ic_miss(Va64CpuCtx *ctx, Va64CallSiteIc *ic, uint64_t target_va, uint64_t ret_va) {
    if (!ctx || ctx->exc_pending) return;
    ctx->x[30] = ret_va;
    Va64PrxManager *mgr = ctx->prx;
    if (!mgr) return;

    if (ic != NULL) {
        Va64ShardDesc *shard = NULL;
        prx_lock(mgr);
        Va64LiftedFn fn = resolve_locked(mgr, target_va, &shard);
        uint32_t resolved_gen = __atomic_load_n(&mgr->ic_gen, __ATOMIC_RELAXED);
        bool is_pinned = (shard == NULL || shard->pinned);
        if (fn && is_pinned && __atomic_load_n(&ic->gen, __ATOMIC_RELAXED) != resolved_gen) {
            ic->guest_pc = target_va;
            ic->fn       = fn;
            __atomic_store_n(&ic->gen, resolved_gen, __ATOMIC_RELEASE);
        }
        prx_unlock(mgr);
        if (fn && is_pinned) {
            ctx->pc = target_va;
            fn(ctx);
            return;
        }
    }
    va64_dispatch_call(ctx, target_va);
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
