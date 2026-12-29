#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
va64_shard_plan.py - Plan demand-paged PS Vita PRX code shards for large AArch64 ELF binaries
(e.g. 64-bit Unity libil2cpp.so / libunity.so) so every lifted shard stays well below Vita's
48 MiB PT_LOAD ceiling and fits inside a 2-4 resident shard RAM budget.
"""

import argparse
import json
import sys
from pathlib import Path


def plan_shards(symbols: list[dict], max_shard_bytes: int, thumb_expansion: float) -> list[dict]:
    symbols_sorted = sorted(symbols, key=lambda s: int(s["va"], 0) if isinstance(s["va"], str) else int(s["va"]))
    shards: list[dict] = []
    cur: list[dict] = []
    cur_est = 0
    for sym in symbols_sorted:
        sz = int(sym["size"])
        est = int(sz * thumb_expansion)
        if cur and cur_est + est > max_shard_bytes:
            va_s = int(cur[0]["va"], 0) if isinstance(cur[0]["va"], str) else int(cur[0]["va"])
            last = cur[-1]
            va_e = (int(last["va"], 0) if isinstance(last["va"], str) else int(last["va"])) + int(last["size"])
            shards.append({
                "shard_id": len(shards),
                "va_start": f"0x{va_s:016x}",
                "va_end": f"0x{va_e:016x}",
                "fn_count": len(cur),
                "est_arm_bytes": cur_est,
            })
            cur = []
            cur_est = 0
        cur.append(sym)
        cur_est += est
    if cur:
        va_s = int(cur[0]["va"], 0) if isinstance(cur[0]["va"], str) else int(cur[0]["va"])
        last = cur[-1]
        va_e = (int(last["va"], 0) if isinstance(last["va"], str) else int(last["va"])) + int(last["size"])
        shards.append({
            "shard_id": len(shards),
            "va_start": f"0x{va_s:016x}",
            "va_end": f"0x{va_e:016x}",
            "fn_count": len(cur),
            "est_arm_bytes": cur_est,
        })
    return shards


def main() -> int:
    ap = argparse.ArgumentParser(description="Partition AArch64 function table into Vita PRX shards")
    ap.add_argument("symbols_json", type=Path, help="JSON list of {va, size, name}")
    ap.add_argument("--max-shard-mib", type=float, default=6.0, help="Target max lifted Thumb-2 size per PRX shard (default 6 MiB)")
    ap.add_argument("--expansion", type=float, default=1.6, help="Estimated AArch64->Thumb-2 lifted code expansion factor (default 1.6)")
    args = ap.parse_args()
    syms = json.loads(args.symbols_json.read_text(encoding="utf-8"))
    plan = plan_shards(syms, int(args.max_shard_mib * 1024 * 1024), args.expansion)
    print(json.dumps(plan, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
