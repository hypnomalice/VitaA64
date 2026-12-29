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


def _sym_va(sym: dict) -> int:
    return int(sym["va"], 0) if isinstance(sym["va"], str) else int(sym["va"])


def _load_hot_funcs(path: Path) -> tuple[set[int], set[str]]:
    """Load hot function identifiers (VAs and/or symbol names) from JSON or newline text."""
    text = path.read_text(encoding="utf-8").strip()
    hot_vas: set[int] = set()
    hot_names: set[str] = set()
    if not text:
        return hot_vas, hot_names
    if text[0] in "[{":
        raw = json.loads(text)
        items = raw.keys() if isinstance(raw, dict) else raw
        for item in items:
            if isinstance(item, dict):
                if "va" in item:
                    hot_vas.add(int(item["va"], 0) if isinstance(item["va"], str) else int(item["va"]))
                if "name" in item and item["name"]:
                    hot_names.add(str(item["name"]))
            elif isinstance(item, int):
                hot_vas.add(item)
            elif isinstance(item, str):
                s = item.strip()
                if s.lower().startswith("0x"):
                    hot_vas.add(int(s, 16))
                elif s:
                    hot_names.add(s)
    else:
        for line in text.splitlines():
            s = line.split("#", 1)[0].strip()
            if not s:
                continue
            if s.lower().startswith("0x"):
                hot_vas.add(int(s, 16))
            else:
                hot_names.add(s)
    return hot_vas, hot_names


def _pack_group(symbols_sorted: list[dict], max_shard_bytes: int, expansion: float,
                start_id: int, is_hot: bool) -> list[dict]:
    shards: list[dict] = []
    cur: list[dict] = []
    cur_est = 0

    def flush() -> None:
        nonlocal cur, cur_est
        if not cur:
            return
        va_s = _sym_va(cur[0])
        va_e = max(_sym_va(s) + int(s["size"]) for s in cur)
        shards.append({
            "shard_id": start_id + len(shards),
            "va_start": f"0x{va_s:016x}",
            "va_end": f"0x{va_e:016x}",
            "fn_count": len(cur),
            "est_arm_bytes": cur_est,
            "hot": is_hot,
            "pinned": is_hot,
            "mode": "arm-O3" if is_hot else "thumb-Os",
        })
        cur = []
        cur_est = 0

    for sym in symbols_sorted:
        sz = int(sym["size"])
        est = int(sz * expansion)
        if cur and cur_est + est > max_shard_bytes:
            flush()
        cur.append(sym)
        cur_est += est
    flush()
    return shards


def plan_shards(symbols: list[dict], max_shard_bytes: int, thumb_expansion: float,
                hot_vas: set[int] | None = None, hot_names: set[str] | None = None,
                hot_max_shard_bytes: int | None = None,
                arm_expansion: float = 2.2) -> list[dict]:
    symbols_sorted = sorted(symbols, key=_sym_va)
    hot_vas = hot_vas or set()
    hot_names = hot_names or set()
    if not hot_vas and not hot_names:
        return _pack_group(symbols_sorted, max_shard_bytes, thumb_expansion, 0, False)

    hot_syms: list[dict] = []
    cold_syms: list[dict] = []
    for sym in symbols_sorted:
        va = _sym_va(sym)
        name = str(sym.get("name", ""))
        if va in hot_vas or (name and name in hot_names):
            hot_syms.append(sym)
        else:
            cold_syms.append(sym)

    hot_budget = hot_max_shard_bytes if hot_max_shard_bytes is not None else max_shard_bytes
    hot_shards = _pack_group(hot_syms, hot_budget, arm_expansion, 0, True)
    cold_shards = _pack_group(cold_syms, max_shard_bytes, thumb_expansion, len(hot_shards), False)
    return hot_shards + cold_shards


def main() -> int:
    ap = argparse.ArgumentParser(description="Partition AArch64 function table into Vita PRX shards")
    ap.add_argument("symbols_json", type=Path, help="JSON list of {va, size, name}")
    ap.add_argument("--max-shard-mib", type=float, default=6.0, help="Target max lifted Thumb-2 size per cold PRX shard (default 6 MiB)")
    ap.add_argument("--hot-max-shard-mib", type=float, default=None, help="Target max lifted ARM -O3 size per pinned hot shard (default: --max-shard-mib)")
    ap.add_argument("--expansion", type=float, default=1.6, help="Estimated AArch64->Thumb-2 lifted code expansion factor (default 1.6)")
    ap.add_argument("--arm-expansion", type=float, default=2.2, help="Estimated AArch64->ARM -O3 expansion factor for hot shards (default 2.2)")
    ap.add_argument("--hot-funcs", type=Path, default=None, help="Optional file (JSON or newline list of VAs/names) packed into pinned -O3 -marm hot shards")
    args = ap.parse_args()
    syms = json.loads(args.symbols_json.read_text(encoding="utf-8"))
    hot_vas, hot_names = _load_hot_funcs(args.hot_funcs) if args.hot_funcs is not None else (set(), set())
    hot_max = int(args.hot_max_shard_mib * 1024 * 1024) if args.hot_max_shard_mib is not None else None
    plan = plan_shards(
        syms, int(args.max_shard_mib * 1024 * 1024), args.expansion,
        hot_vas=hot_vas, hot_names=hot_names, hot_max_shard_bytes=hot_max, arm_expansion=args.arm_expansion,
    )
    print(json.dumps(plan, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
