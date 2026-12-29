# VitaA64

Clean-room **MIT-licensed** **AArch64 (ARM64) → ARMv7+NEON** static recompilation runtime, segmented 64→32-bit pointer arena, ARMv7 NEON ASIMD kernels, and **demand-paged `.suprx` code shard loader** for PlayStation Vita.

Built to make large 64-bit ARM64 ports (such as 64-bit Unity/IL2CPP titles like *NieR Re[in]carnation*) fit inside PS Vita's 32-bit address space, 48 MiB `PT_LOAD` executable limit, and LPDDR budget — with zero SCE headers and zero extra Vita plugins required at runtime.

## Modules

- **`vitaa64_cpu.h`** — Complete `Va64CpuCtx` (`X0..X30`, `SP`, `PC`, `NZCV`, `TPIDR_EL0`, `V0..V31`), exact 32/64-bit `ADDS`/`SUBS` flag computation, all 16 condition codes, `UBFX`/`SBFX`/`BFI`/`EXTR`, `UMULH`/`SMULH`, `CLZ`/`REV64`/`RBIT64`, and ARMv8.1 LSE atomics mapped onto Cortex-A9 `ldrexd`/`strexd`.
- **`vitaa64_simd.h`** — AArch64 ASIMD → ARMv7 NEON kernels (`FMLA`/`FMLS`, `FADDP`, `FMAXV`/`FMINV`, `TBL1`/`TBL2` via `vtbl2`/`vtbl4`, `BSL`, `CNT`) plus 2-wide FP64 VFPv3-D32 helpers.
- **`vitaa64_arena.h`** — 16-segment 64-bit VA → 32-bit Vita host mapper with a 256-entry direct-mapped 4 KiB software TLB (`va64_arena_translate_fast`) and 8-byte-aligned 64→32-bit compressed pointer codec (`32 GiB` span in 32 bits).
- **`vitaa64_prx.h`** — Demand-paged `.suprx` code shard manager (`sceKernelLoadStartModule` / `sceKernelStopUnloadModule`) with pinned core shards, LRU eviction of cold shards, and binary-search `BLR` dispatch trampolines.
- **`cmake/VitaA64_Shards.cmake` & `tools/va64_shard_plan.py`** — Thumb-2 Cortex-A9 shard build helper and JSON function-table partitioner (`<= 6 MiB` per shard default).

## Build & Test

```bash
# Host unit tests
cmake -S . -B build-host -DVITAA64_HOST_ONLY=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-host -j
ctest --test-dir build-host --output-on-failure

# PS Vita cross-build & install
cmake -S . -B build-vita \
  -DCMAKE_TOOLCHAIN_FILE="$VITASDK/share/vita.toolchain.cmake" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$VITASDK/arm-vita-eabi"
cmake --build build-vita -j
cmake --install build-vita
```

## License

MIT — Copyright (c) 2026 Sophie (`hypnomalice`).
