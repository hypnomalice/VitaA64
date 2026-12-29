/* SPDX-License-Identifier: MIT */
#include "vitaa64/vitaa64_prx.h"
#include <string.h>

typedef void (*Va64PrxShutdownHookFn)(Va64PrxManager *mgr);
static Va64PrxShutdownHookFn g_va64_prx_shutdown_hook = NULL;

void va64_prx_set_shutdown_hook(Va64PrxShutdownHookFn fn);
void va64_prx_set_shutdown_hook(Va64PrxShutdownHookFn fn) {
    __atomic_store_n(&g_va64_prx_shutdown_hook, fn, __ATOMIC_RELEASE);
}

#ifndef VITAA64_HOST_ONLY
#include <psp2/kernel/modulemgr.h>
#endif

static Va64Result default_load_shard(Va64ShardDesc *shard, void *user) {
    (void)user;
    if (!shard) return VA64_ERR_INVALID_ARG;
#ifndef VITAA64_HOST_ONLY
    if (!shard->module_path) return VA64_ERR_INVALID_ARG;
    Va64ShardBootArg boot;
    boot.mgr        = shard->owner;
    boot.shard_id   = shard->shard_id;
    boot.bind_table = va64_prx_bind_table;
    SceUID mod = sceKernelLoadStartModule(shard->module_path, sizeof(boot), &boot, 0, NULL, NULL);
    if (mod < 0) return VA64_ERR_PRX_LOAD;
    shard->module_uid = (int32_t)mod;
    shard->loaded = true;
    return VA64_OK;
#else
    shard->module_uid = (int32_t)(shard->shard_id + 1u);
    shard->loaded = true;
    return VA64_OK;
#endif
}

static void default_unload_shard(Va64ShardDesc *shard, void *user) {
    (void)user;
    if (!shard || !shard->loaded) return;
#ifndef VITAA64_HOST_ONLY
    if (shard->module_uid >= 0) {
        int status = 0;
        sceKernelStopUnloadModule(shard->module_uid, 0, NULL, 0, NULL, &status);
    }
#endif
    shard->fn_table   = NULL;
    shard->fn_count   = 0u;
    shard->module_uid = -1;
    shard->loaded     = false;
}

void va64_prx_init(Va64PrxManager *mgr, uint32_t max_loaded_shards, const Va64PrxHooks *hooks) {
    if (!mgr) return;
    memset(mgr, 0, sizeof(*mgr));
    mgr->max_loaded_shards = max_loaded_shards ? max_loaded_shards : VA64_DEFAULT_MAX_LOADED_SHARDS;
    if (hooks) {
        mgr->hooks = *hooks;
    }
    if (!mgr->hooks.load_shard)   mgr->hooks.load_shard   = default_load_shard;
    if (!mgr->hooks.unload_shard) mgr->hooks.unload_shard = default_unload_shard;
    mgr->ic_gen = 1u;
#ifndef VITAA64_HOST_ONLY
    if (sceKernelCreateLwMutex(&mgr->lock, "va64_prx",
                               SCE_KERNEL_MUTEX_ATTR_RECURSIVE, 0, NULL) >= 0) {
        mgr->lock_init = true;
    }
#endif
}

void va64_prx_shutdown(Va64PrxManager *mgr) {
    if (!mgr) return;
    for (uint32_t i = 0; i < mgr->shard_count; ++i) {
        if (mgr->shards[i].loaded) {
            mgr->hooks.unload_shard(&mgr->shards[i], mgr->hooks.user);
            mgr->shards[i].fn_table = NULL;
            mgr->shards[i].fn_count = 0u;
            mgr->shards[i].loaded   = false;
        }
    }
#ifndef VITAA64_HOST_ONLY
    if (mgr->lock_init) {
        sceKernelDeleteLwMutex(&mgr->lock);
        mgr->lock_init = false;
    }
#endif
    Va64PrxShutdownHookFn hook = __atomic_load_n(&g_va64_prx_shutdown_hook, __ATOMIC_ACQUIRE);
    if (hook) hook(mgr);
    memset(mgr, 0, sizeof(*mgr));
}

Va64Result va64_prx_register_thunks(Va64PrxManager *mgr, const Va64FnEntry *entries, uint32_t count) {
    if (!mgr) return VA64_ERR_INVALID_ARG;
    mgr->thunk_table = entries;
    mgr->thunk_count = count;
    uint32_t next = __atomic_add_fetch(&mgr->ic_gen, 1u, __ATOMIC_RELEASE);
    if (next == 0u) __atomic_store_n(&mgr->ic_gen, 1u, __ATOMIC_RELEASE);
    return VA64_OK;
}

Va64Result va64_prx_register_shard(Va64PrxManager *mgr, uint32_t shard_id,
                                   uint64_t va_start, uint64_t va_end,
                                   const char *module_path, bool pinned) {
    if (!mgr || va_end <= va_start) return VA64_ERR_INVALID_ARG;
    if (mgr->shard_count >= VA64_MAX_SHARDS) return VA64_ERR_FULL;
    Va64ShardDesc *s = &mgr->shards[mgr->shard_count++];
    memset(s, 0, sizeof(*s));
    s->shard_id    = shard_id;
    s->va_start    = va_start;
    s->va_end      = va_end;
    s->module_path = module_path;
    s->pinned      = pinned;
    s->module_uid  = -1;
    s->owner       = mgr;
    return VA64_OK;
}

Va64Result va64_prx_bind_table(Va64PrxManager *mgr, uint32_t shard_id,
                               const Va64FnEntry *entries, uint32_t count) {
    if (!mgr) return VA64_ERR_INVALID_ARG;
    for (uint32_t i = 0; i < mgr->shard_count; ++i) {
        if (mgr->shards[i].shard_id == shard_id) {
            mgr->shards[i].fn_table = entries;
            mgr->shards[i].fn_count = count;
            uint32_t next = __atomic_add_fetch(&mgr->ic_gen, 1u, __ATOMIC_RELEASE);
            if (next == 0u) __atomic_store_n(&mgr->ic_gen, 1u, __ATOMIC_RELEASE);
            return VA64_OK;
        }
    }
    return VA64_ERR_NOT_FOUND;
}
