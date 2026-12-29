/* SPDX-License-Identifier: MIT */
#include "vitaa64/vitaa64.h"
#include "va64_test.h"
#include <setjmp.h>
#include <string.h>

static jmp_buf g_exc_env;
static Va64CallFrame *g_exc_mark;

static void fn_shard0(Va64CpuCtx *ctx) { ctx->x[0] += 10u; }
static void fn_shard1(Va64CpuCtx *ctx) { ctx->x[0] += 20u; }
static void fn_shard1_nested(Va64CpuCtx *ctx) {
    ctx->x[0] += 1u;
    /* While shard 1 is active on call stack, call shard 2 (must NOT evict shard 1!) */
    va64_dispatch_call(ctx, 0x300000ull);
    ctx->x[0] += 2u;
}
static void fn_shard2(Va64CpuCtx *ctx) { ctx->x[0] += 30u; }
static void fn_shard2_throw(Va64CpuCtx *ctx) {
    ctx->exc_pending = 1u;
    va64_dispatch_unwind(ctx, g_exc_mark);
    longjmp(g_exc_env, 1);
}
static void fn_shard1_call_throw(Va64CpuCtx *ctx) {
    va64_dispatch_call(ctx, 0x300010ull);
}
static void fn_host_thunk(Va64CpuCtx *ctx) { ctx->x[0] += 1000u; }

static const Va64FnEntry kTab0[] = { { 0x100000ull, fn_shard0 } };
static const Va64FnEntry kTab1[] = {
    { 0x200000ull, fn_shard1 },
    { 0x200010ull, fn_shard1_nested },
    { 0x200020ull, fn_shard1_call_throw }
};
static const Va64FnEntry kTab2[] = {
    { 0x300000ull, fn_shard2 },
    { 0x300010ull, fn_shard2_throw }
};
static const Va64FnEntry kThunks[] = { { 0xF00000ull, fn_host_thunk } };

static Va64Result mock_load(Va64ShardDesc *s, void *user) {
    (void)user;
    if (s->shard_id == 0u) { s->fn_table = kTab0; s->fn_count = 1u; }
    else if (s->shard_id == 1u) { s->fn_table = kTab1; s->fn_count = 3u; }
    else if (s->shard_id == 2u) { s->fn_table = kTab2; s->fn_count = 2u; }
    s->loaded = true;
    return VA64_OK;
}

static void mock_unload(Va64ShardDesc *s, void *user) {
    (void)user;
    s->fn_table = NULL;
    s->fn_count = 0u;
    s->loaded   = false;
}

int main(void) {
    Va64PrxHooks hooks = { mock_load, mock_unload, NULL };
    Va64PrxManager mgr;
    /* Cap at 2 resident shards so loading shard 2 MUST LRU-evict shard 1 (shard 0 is pinned!) */
    va64_prx_init(&mgr, 2u, &hooks);
    VA64_CHECK(va64_prx_register_shard(&mgr, 0u, 0x100000ull, 0x200000ull, "shard0.suprx", true)  == VA64_OK);
    VA64_CHECK(va64_prx_register_shard(&mgr, 1u, 0x200000ull, 0x300000ull, "shard1.suprx", false) == VA64_OK);
    VA64_CHECK(va64_prx_register_shard(&mgr, 2u, 0x300000ull, 0x400000ull, "shard2.suprx", false) == VA64_OK);

    Va64CpuCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.prx = &mgr;

    VA64_CHECK(va64_dispatch_call(&ctx, 0x100000ull) == VA64_OK && ctx.x[0] == 10u);
    VA64_CHECK(va64_dispatch_call(&ctx, 0x200000ull) == VA64_OK && ctx.x[0] == 30u);
    VA64_CHECK(mgr.stats.loaded_shards == 2u && mgr.stats.shard_evictions == 0u);

    /* Calling shard 2 must evict unpinned shard 1, keeping pinned shard 0 resident */
    VA64_CHECK(va64_dispatch_call(&ctx, 0x300000ull) == VA64_OK && ctx.x[0] == 60u);
    VA64_CHECK(mgr.stats.loaded_shards == 2u && mgr.stats.shard_evictions == 1u);
    VA64_CHECK(mgr.shards[0].loaded && !mgr.shards[1].loaded && mgr.shards[2].loaded);

    /* Nested cross-shard call: shard 1 (active) -> shard 2 must NOT evict shard 1 while active,
     * and must trim back down to max_loaded_shards=2 once shard 1 returns. */
    VA64_CHECK(va64_dispatch_call(&ctx, 0x200010ull) == VA64_OK && ctx.x[0] == 93u);
    VA64_CHECK(mgr.stats.eviction_blocked_active >= 1u);
    VA64_CHECK(mgr.stats.loaded_shards == 2u);
    VA64_CHECK(mgr.shards[0].loaded && mgr.shards[1].active_calls == 0u && mgr.shards[2].active_calls == 0u);

    /* Host thunk dispatch (checked before PRX shards, zero shard slot cost) & per-ctx 256-entry IC reuse */
    VA64_CHECK(va64_prx_register_thunks(&mgr, kThunks, 1u) == VA64_OK);
    VA64_CHECK(va64_dispatch_call(&ctx, 0xF00000ull) == VA64_OK && ctx.x[0] == 1093u);
    VA64_CHECK(va64_dispatch_call(&ctx, 0xF00000ull) == VA64_OK && ctx.x[0] == 2093u);
    /* Pinned shard 0 repeated hits via per-ctx IC bypass active_calls & CallFrame */
    VA64_CHECK(va64_dispatch_call(&ctx, 0x100000ull) == VA64_OK && ctx.x[0] == 2103u);
    VA64_CHECK(va64_dispatch_call(&ctx, 0x100000ull) == VA64_OK && ctx.x[0] == 2113u);
    VA64_CHECK(mgr.shards[0].active_calls == 0u && ctx.call_frame == NULL);
    /* Unpinned shard repeated hits via lock-free per-ctx IC */
    VA64_CHECK(va64_dispatch_call(&ctx, 0x200000ull) == VA64_OK && ctx.x[0] == 2133u);
    VA64_CHECK(va64_dispatch_call(&ctx, 0x200000ull) == VA64_OK && ctx.x[0] == 2153u);
    VA64_CHECK(mgr.shards[1].active_calls == 0u);
    /* Monomorphic Va64CallSiteIc latches pinned shard & host thunk, never unpinned */
    Va64CallSiteIc site_ic = { 0ull, NULL, 0u };
    va64_call_ic(&ctx, &site_ic, 0x100000ull, 0x1234ull);
    VA64_CHECK(ctx.x[0] == 2163u && ctx.x[30] == 0x1234ull && site_ic.fn == fn_shard0 && site_ic.gen == mgr.ic_gen);
    va64_call_ic(&ctx, &site_ic, 0x100000ull, 0x5678ull);
    VA64_CHECK(ctx.x[0] == 2173u && ctx.x[30] == 0x5678ull);
    Va64CallSiteIc unpinned_ic = { 0ull, NULL, 0u };
    va64_call_ic(&ctx, &unpinned_ic, 0x200000ull, 0x9999ull);
    VA64_CHECK(ctx.x[0] == 2193u && unpinned_ic.gen == 0u);

    /* Unwind safety: longjmp out of nested shard 1 -> shard 2 must NOT leak active_calls */
    g_exc_mark = va64_dispatch_mark(&ctx);
    if (setjmp(g_exc_env) == 0) {
        va64_dispatch_call(&ctx, 0x200020ull);
        VA64_CHECK(false); /* unreachable */
    }
    VA64_CHECK(ctx.exc_pending == 1u);
    VA64_CHECK(ctx.call_frame == g_exc_mark);
    VA64_CHECK(mgr.shards[1].active_calls == 0u && mgr.shards[2].active_calls == 0u);
    VA64_CHECK(mgr.stats.loaded_shards <= mgr.max_loaded_shards);
    ctx.exc_pending = 0u;

    va64_prx_shutdown(&mgr);

    /* Regression: default_unload_shard must still reset module_uid (and call StopUnloadModule
     * on Vita) when try_unload_victim_locked clears victim->loaded before invoking unload_shard. */
    Va64PrxManager def_mgr;
    va64_prx_init(&def_mgr, 1u, NULL);
    VA64_CHECK(va64_prx_register_shard(&def_mgr, 0u, 0x100000ull, 0x200000ull, "s0.suprx", false) == VA64_OK);
    VA64_CHECK(va64_prx_register_shard(&def_mgr, 1u, 0x200000ull, 0x300000ull, "s1.suprx", false) == VA64_OK);
    (void)va64_dispatch_resolve(&def_mgr, 0x100000ull);
    VA64_CHECK(def_mgr.shards[0].loaded && def_mgr.shards[0].module_uid == 1);
    (void)va64_dispatch_resolve(&def_mgr, 0x200000ull);
    VA64_CHECK(!def_mgr.shards[0].loaded && def_mgr.shards[0].module_uid == -1);
    VA64_CHECK(def_mgr.shards[1].loaded && def_mgr.shards[1].module_uid == 2);
    va64_prx_shutdown(&def_mgr);
    VA64_CHECK(def_mgr.shards[1].module_uid == 0); /* cleared by shutdown memset */

    printf("[PASS] test_va64_prx (demand-paged PRX shards, active-call unwind safety, PC IC, thunks)\n");
    return 0;
}
