# SPDX-License-Identifier: MIT
# Helper CMake macros for compiling lifted AArch64 code shards:
#   - vitaa64_configure_lifted_shard: cold/demand-paged PRX shards (-Os -mthumb)
#     staying well below Vita's 48 MiB PT_LOAD budget.
#   - vitaa64_configure_hot_shard: pinned hot shards (-O3 -marm) for maximum
#     Cortex-A9 throughput on inner loops and hot paths (paired with va64_shard_plan.py --hot-funcs).

function(vitaa64_configure_lifted_shard target_name)
    if(NOT TARGET "${target_name}")
        message(FATAL_ERROR "vitaa64_configure_lifted_shard: target '${target_name}' does not exist")
    endif()
    if(VITA)
        target_compile_options("${target_name}" PRIVATE
            -Os
            -mcpu=cortex-a9
            -mtune=cortex-a9
            -mfpu=neon
            -mfloat-abi=hard
            -mthumb
            -fomit-frame-pointer
            -ffunction-sections
            -fdata-sections
            -fno-unwind-tables
            -fno-asynchronous-unwind-tables
            -fno-math-errno
            -fno-trapping-math
            -Wno-psabi
        )
    endif()
endfunction()

function(vitaa64_configure_hot_shard target_name)
    if(NOT TARGET "${target_name}")
        message(FATAL_ERROR "vitaa64_configure_hot_shard: target '${target_name}' does not exist")
    endif()
    if(VITA)
        target_compile_options("${target_name}" PRIVATE
            -O3
            -mcpu=cortex-a9
            -mtune=cortex-a9
            -mfpu=neon
            -mfloat-abi=hard
            -marm
            -fomit-frame-pointer
            -ffunction-sections
            -fdata-sections
            -fno-unwind-tables
            -fno-asynchronous-unwind-tables
            -fno-math-errno
            -fno-trapping-math
            -Wno-psabi
        )
    endif()
endfunction()
