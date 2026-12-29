# SPDX-License-Identifier: MIT
# Helper CMake macros for compiling lifted AArch64 code shards into Thumb-2 Cortex-A9
# static or demand-paged PRX modules without exceeding Vita's 48 MiB PT_LOAD budget.

function(vitaa64_configure_lifted_shard target_name)
    if(NOT TARGET "${target_name}")
        message(FATAL_ERROR "vitaa64_configure_lifted_shard: target '${target_name}' does not exist")
    endif()
    if(VITA)
        target_compile_options("${target_name}" PRIVATE
            -O2
            -mcpu=cortex-a9
            -mfpu=neon
            -mfloat-abi=hard
            -mthumb
            -ffunction-sections
            -fdata-sections
            -fno-math-errno
            -fno-trapping-math
            -Wno-psabi
        )
    endif()
endfunction()
