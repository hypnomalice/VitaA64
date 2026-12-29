#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
va64_lift.py - Clean-room offline AArch64 ELF / raw binary -> C11 static lifter targeting VitaA64.

Decodes AArch64 instructions into portable C11 functions `void sub_<va>(Va64CpuCtx *ctx)` using
VitaA64's exact NZCV helpers, ARMv7 NEON ASIMD kernels, 4 KiB software TLB loads/stores, and
demand-paged PRX dispatch table registration.
"""

import argparse
import json
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


def sign_extend(val: int, bits: int) -> int:
    sign = 1 << (bits - 1)
    return (val ^ sign) - sign


def decode_bitmask_imm(sf: int, N: int, immr: int, imms: int) -> Optional[int]:
    """Exact ARMv8 DecodeBitMasks(N, imms, immr) for logical immediates."""
    if sf == 0 and N != 0:
        return None
    len_bits = (N << 6) | (~imms & 0x3F)
    if len_bits == 0:
        return None
    highest = len_bits.bit_length() - 1
    if highest < 1:
        return None
    esize = 1 << highest
    levels = esize - 1
    s = imms & levels
    r = immr & levels
    if s == levels:
        return None
    welem = (1 << (s + 1)) - 1
    # Rotate right by r within esize bits
    if r:
        welem = ((welem >> r) | (welem << (esize - r))) & levels
    # Replicate across 32 or 64 bits
    reg_bits = 64 if sf else 32
    res = 0
    for shift in range(0, reg_bits, esize):
        res |= welem << shift
    return res & ((1 << reg_bits) - 1)


def r_read(reg: int, is_sp: bool = False, sf: int = 1) -> str:
    if reg == 31:
        expr = "ctx->sp" if is_sp else "0ull"
    else:
        expr = f"ctx->x[{reg}]"
    return expr if sf else f"((uint32_t){expr})"


def r_write(reg: int, rhs: str, is_sp: bool = False, sf: int = 1) -> str:
    if reg == 31:
        if is_sp:
            return f"ctx->sp = (uint64_t)({rhs});" if sf else f"ctx->sp = (uint64_t)(uint32_t)({rhs});"
        return f"(void)({rhs});"
    return f"ctx->x[{reg}] = (uint64_t)({rhs});" if sf else f"ctx->x[{reg}] = (uint64_t)(uint32_t)({rhs});"


def apply_shift(expr: str, stype: int, amt: int, sf: int) -> str:
    if amt == 0:
        return expr
    if sf:
        if stype == 0:
            return f"(({expr}) << {amt})"
        if stype == 1:
            return f"(({expr}) >> {amt})"
        if stype == 2:
            return f"((uint64_t)((int64_t)({expr}) >> {amt}))"
        return f"va64_ror64(({expr}), {amt}u)"
    else:
        if stype == 0:
            return f"((uint32_t)(({expr}) << {amt}))"
        if stype == 1:
            return f"((uint32_t)(({expr}) >> {amt}))"
        if stype == 2:
            return f"((uint32_t)((int32_t)({expr}) >> {amt}))"
        return f"((uint32_t)((({expr}) >> {amt}) | (({expr}) << {32 - amt})))"


def lift_insn(va: int, insn: int, fn_start: int, fn_end: int,
              known_funcs: Dict[int, str], labels: Set[int]) -> Tuple[List[str], bool]:
    """Decode one 32-bit little-endian AArch64 instruction into C11 lines.
    Returns (lines, supported)."""
    lines: List[str] = []

    def branch_target(target_va: int) -> str:
        if fn_start <= target_va < fn_end:
            labels.add(target_va)
            return f"goto L_{target_va:016x};"
        if target_va in known_funcs:
            return f"{known_funcs[target_va]}(ctx); return;"
        return f"if (ctx->prx) va64_dispatch_call(ctx, 0x{target_va:016x}ull); return;"

    def call_target(target_va: int) -> str:
        ret_va = va + 4
        if target_va in known_funcs:
            return f"ctx->x[30] = 0x{ret_va:016x}ull; {known_funcs[target_va]}(ctx);"
        return f"ctx->x[30] = 0x{ret_va:016x}ull; if (ctx->prx) va64_dispatch_call(ctx, 0x{target_va:016x}ull);"

    # NOP / HINT / Barriers
    if insn == 0xD503201F or (insn & 0xFFFFF01F) == 0xD503201F:
        return ["/* nop/hint */"], True
    if (insn & 0xFFFFF0FF) == 0xD50330BF or (insn & 0xFFFFF0FF) == 0xD503309F or (insn & 0xFFFFF0FF) == 0xD50330DF:
        return ["__sync_synchronize();"], True

    # RET (Rn)
    if (insn & 0xFFFFFC1F) == 0xD65F0000:
        rn = (insn >> 5) & 0x1F
        return [f"ctx->pc = {r_read(rn, False, 1)}; return;"], True

    # BR / BLR
    if (insn & 0xFFFFFC1F) == 0xD61F0000:
        rn = (insn >> 5) & 0x1F
        return [f"ctx->pc = {r_read(rn, False, 1)}; if (ctx->prx) va64_dispatch_call(ctx, ctx->pc); return;"], True
    if (insn & 0xFFFFFC1F) == 0xD63F0000:
        rn = (insn >> 5) & 0x1F
        return [f"ctx->x[30] = 0x{va + 4:016x}ull; ctx->pc = {r_read(rn, False, 1)}; if (ctx->prx) va64_dispatch_call(ctx, ctx->pc);"], True

    # Unconditional B / BL
    if (insn & 0x7C000000) == 0x14000000:
        is_bl = (insn >> 31) & 1
        imm26 = sign_extend(insn & 0x03FFFFFF, 26) * 4
        target = (va + imm26) & 0xFFFFFFFFFFFFFFFF
        return [call_target(target) if is_bl else branch_target(target)], True

    # Conditional B.cond
    if (insn & 0xFF000010) == 0x54000000:
        cond = insn & 0xF
        imm19 = sign_extend((insn >> 5) & 0x7FFFF, 19) * 4
        target = (va + imm19) & 0xFFFFFFFFFFFFFFFF
        return [f"if (va64_cond_holds(ctx->nzcv, {cond}u)) {{ {branch_target(target)} }}"], True

    # CBZ / CBNZ
    if (insn & 0x7E000000) == 0x34000000:
        sf = (insn >> 31) & 1
        op = (insn >> 24) & 1
        rt = insn & 0x1F
        imm19 = sign_extend((insn >> 5) & 0x7FFFF, 19) * 4
        target = (va + imm19) & 0xFFFFFFFFFFFFFFFF
        cmp_op = "!=" if op else "=="
        return [f"if ({r_read(rt, False, sf)} {cmp_op} 0u) {{ {branch_target(target)} }}"], True

    # TBZ / TBNZ
    if (insn & 0x7E000000) == 0x36000000:
        b5 = (insn >> 31) & 1
        op = (insn >> 24) & 1
        b40 = (insn >> 19) & 0x1F
        bit = (b5 << 5) | b40
        rt = insn & 0x1F
        imm14 = sign_extend((insn >> 5) & 0x3FFF, 14) * 4
        target = (va + imm14) & 0xFFFFFFFFFFFFFFFF
        cmp_op = "!=" if op else "=="
        return [f"if ((({r_read(rt, False, 1)} >> {bit}u) & 1ull) {cmp_op} 0ull) {{ {branch_target(target)} }}"], True

    # ADR / ADRP
    if (insn & 0x1F000000) == 0x10000000:
        op = (insn >> 31) & 1
        immlo = (insn >> 29) & 3
        immhi = (insn >> 5) & 0x7FFFF
        rd = insn & 0x1F
        imm = sign_extend((immhi << 2) | immlo, 21)
        if op:
            val = ((va & ~0xFFF) + (imm << 12)) & 0xFFFFFFFFFFFFFFFF
        else:
            val = (va + imm) & 0xFFFFFFFFFFFFFFFF
        return [r_write(rd, f"0x{val:016x}ull", False, 1)], True

    # ADD / ADDS / SUB / SUBS (immediate)
    if (insn & 0x1F000000) == 0x11000000:
        sf = (insn >> 31) & 1
        sub = (insn >> 30) & 1
        setflags = (insn >> 29) & 1
        sh = (insn >> 22) & 3
        imm12 = (insn >> 10) & 0xFFF
        if sh == 1:
            imm12 <<= 12
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        lhs = r_read(rn, True, sf)
        rhs = f"0x{imm12:x}ull" if sf else f"0x{imm12:x}u"
        if setflags:
            fn = ("va64_subs64" if sub else "va64_adds64") if sf else ("va64_subs32" if sub else "va64_adds32")
            return [r_write(rd, f"{fn}({lhs}, {rhs}, &ctx->nzcv)", False, sf)], True
        op = "-" if sub else "+"
        return [r_write(rd, f"({lhs} {op} {rhs})", True, sf)], True

    # MOVN / MOVZ / MOVK
    if (insn & 0x1F800000) == 0x12800000:
        sf = (insn >> 31) & 1
        opc = (insn >> 29) & 3
        hw = (insn >> 21) & 3
        imm16 = (insn >> 5) & 0xFFFF
        rd = insn & 0x1F
        shift = hw * 16
        if opc == 2:  # MOVZ
            val = (imm16 << shift) & ((1 << (64 if sf else 32)) - 1)
            return [r_write(rd, f"0x{val:x}ull", False, sf)], True
        if opc == 0:  # MOVN
            mask = (1 << (64 if sf else 32)) - 1
            val = (~(imm16 << shift)) & mask
            return [r_write(rd, f"0x{val:x}ull", False, sf)], True
        if opc == 3:  # MOVK
            clr = ~(0xFFFF << shift) & ((1 << (64 if sf else 32)) - 1)
            ins = (imm16 << shift)
            cur = r_read(rd, False, sf)
            return [r_write(rd, f"(({cur} & 0x{clr:x}ull) | 0x{ins:x}ull)", False, sf)], True

    # Logical immediate: AND / ORR / EOR / ANDS
    if (insn & 0x1F800000) == 0x12000000:
        sf = (insn >> 31) & 1
        opc = (insn >> 29) & 3
        N = (insn >> 22) & 1
        immr = (insn >> 16) & 0x3F
        imms = (insn >> 10) & 0x3F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        imm = decode_bitmask_imm(sf, N, immr, imms)
        if imm is not None:
            lhs = r_read(rn, False, sf)
            rhs = f"0x{imm:x}ull" if sf else f"0x{imm:x}u"
            if opc == 0:
                return [r_write(rd, f"({lhs} & {rhs})", True, sf)], True
            if opc == 1:
                return [r_write(rd, f"({lhs} | {rhs})", True, sf)], True
            if opc == 2:
                return [r_write(rd, f"({lhs} ^ {rhs})", True, sf)], True
            if opc == 3:
                t = "uint64_t" if sf else "uint32_t"
                sbit = 63 if sf else 31
                return [
                    f"{{ {t} _r = ({lhs} & {rhs}); ctx->nzcv = ((_r >> {sbit}) ? VA64_FLAG_N : 0u) | (_r == 0u ? VA64_FLAG_Z : 0u); {r_write(rd, '_r', False, sf)} }}"
                ], True

    # Bitfield: SBFM / BFM / UBFM
    if (insn & 0x1F800000) == 0x13000000:
        sf = (insn >> 31) & 1
        opc = (insn >> 29) & 3
        immr = (insn >> 16) & 0x3F
        imms = (insn >> 10) & 0x3F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        reg_bits = 64 if sf else 32
        src = r_read(rn, False, sf)
        if opc == 2:  # UBFM (LSL / LSR / UBFX)
            if imms + 1 == immr:  # LSL #(reg_bits - immr)
                sh = reg_bits - immr
                return [r_write(rd, f"({src} << {sh}u)", False, sf)], True
            if imms == reg_bits - 1:  # LSR #immr
                return [r_write(rd, f"({src} >> {immr}u)", False, sf)], True
            if imms >= immr:  # UBFX
                w = imms - immr + 1
                return [r_write(rd, f"va64_ubfx64((uint64_t){src}, {immr}u, {w}u)", False, sf)], True
            else:  # UBFIZ
                lsb = (reg_bits - immr) & (reg_bits - 1)
                w = imms + 1
                return [r_write(rd, f"(va64_ubfx64((uint64_t){src}, 0u, {w}u) << {lsb}u)", False, sf)], True
        if opc == 0:  # SBFM (ASR / SBFX / SXTB/H/W)
            if imms == reg_bits - 1:
                st = "int64_t" if sf else "int32_t"
                return [r_write(rd, f"(({st}){src} >> {immr}u)", False, sf)], True
            if imms >= immr:
                w = imms - immr + 1
                return [r_write(rd, f"va64_sbfx64((uint64_t){src}, {immr}u, {w}u)", False, sf)], True
        if opc == 1:  # BFM (BFI / BFXIL)
            dst = r_read(rd, False, sf)
            if imms < immr:
                lsb = (reg_bits - immr) & (reg_bits - 1)
                w = imms + 1
                return [r_write(rd, f"va64_bfi64((uint64_t){dst}, (uint64_t){src}, {lsb}u, {w}u)", False, sf)], True
            else:
                w = imms - immr + 1
                return [r_write(rd, f"va64_bfi64((uint64_t){dst}, va64_ubfx64((uint64_t){src}, {immr}u, {w}u), 0u, {w}u)", False, sf)], True

    # ADD / ADDS / SUB / SUBS (shifted register)
    if (insn & 0x1F200000) == 0x0B000000:
        sf = (insn >> 31) & 1
        sub = (insn >> 30) & 1
        setflags = (insn >> 29) & 1
        stype = (insn >> 22) & 3
        rm = (insn >> 16) & 0x1F
        imm6 = (insn >> 10) & 0x3F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        lhs = r_read(rn, False, sf)
        rhs = apply_shift(r_read(rm, False, sf), stype, imm6, sf)
        if setflags:
            fn = ("va64_subs64" if sub else "va64_adds64") if sf else ("va64_subs32" if sub else "va64_adds32")
            return [r_write(rd, f"{fn}({lhs}, {rhs}, &ctx->nzcv)", False, sf)], True
        op = "-" if sub else "+"
        return [r_write(rd, f"({lhs} {op} {rhs})", False, sf)], True

    # Logical shifted register: AND/BIC/ORR/ORN/EOR/EON/ANDS/BICS
    if (insn & 0x1F000000) == 0x0A000000:
        sf = (insn >> 31) & 1
        opc = (insn >> 29) & 3
        stype = (insn >> 22) & 3
        neg = (insn >> 21) & 1
        rm = (insn >> 16) & 0x1F
        imm6 = (insn >> 10) & 0x3F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        lhs = r_read(rn, False, sf)
        rhs = apply_shift(r_read(rm, False, sf), stype, imm6, sf)
        if neg:
            rhs = f"(~({rhs}))"
        op_ch = "&" if opc in (0, 3) else ("|" if opc == 1 else "^")
        if opc == 3:
            t = "uint64_t" if sf else "uint32_t"
            sbit = 63 if sf else 31
            return [
                f"{{ {t} _r = ({lhs} {op_ch} {rhs}); ctx->nzcv = ((_r >> {sbit}) ? VA64_FLAG_N : 0u) | (_r == 0u ? VA64_FLAG_Z : 0u); {r_write(rd, '_r', False, sf)} }}"
            ], True
        return [r_write(rd, f"({lhs} {op_ch} {rhs})", False, sf)], True

    # Conditional select: CSEL / CSINC / CSINV / CSNEG
    if (insn & 0x1FE00800) == 0x1A800000:
        sf = (insn >> 31) & 1
        op = (insn >> 30) & 1
        rm = (insn >> 16) & 0x1F
        cond = (insn >> 12) & 0xF
        op2 = (insn >> 10) & 3
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        a = r_read(rn, False, sf)
        b = r_read(rm, False, sf)
        if op == 0 and op2 == 0:
            else_e = b
        elif op == 0 and op2 == 1:
            else_e = f"({b} + 1u)"
        elif op == 1 and op2 == 0:
            else_e = f"(~({b}))"
        else:
            else_e = f"(-({b}))"
        return [r_write(rd, f"(va64_cond_holds(ctx->nzcv, {cond}u) ? ({a}) : ({else_e}))", False, sf)], True

    # Data-processing 2-source: UDIV / SDIV / LSLV / LSRV / ASRV / RORV
    if (insn & 0x5FE00000) == 0x1AC00000:
        sf = (insn >> 31) & 1
        rm = (insn >> 16) & 0x1F
        op2 = (insn >> 10) & 0x3F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        a = r_read(rn, False, sf)
        b = r_read(rm, False, sf)
        mask = 63 if sf else 31
        if op2 == 2:  # UDIV
            return [r_write(rd, f"(({b}) ? (({a}) / ({b})) : 0u)", False, sf)], True
        if op2 == 3:  # SDIV
            st = "int64_t" if sf else "int32_t"
            return [r_write(rd, f"(({b}) ? (({st})({a}) / ({st})({b})) : 0)", False, sf)], True
        if op2 == 8:  # LSLV
            return [r_write(rd, f"(({a}) << (({b}) & {mask}u))", False, sf)], True
        if op2 == 9:  # LSRV
            return [r_write(rd, f"(({a}) >> (({b}) & {mask}u))", False, sf)], True
        if op2 == 10:  # ASRV
            st = "int64_t" if sf else "int32_t"
            return [r_write(rd, f"(({st})({a}) >> (({b}) & {mask}u))", False, sf)], True
        if op2 == 11:  # RORV
            if sf:
                return [r_write(rd, f"va64_ror64({a}, (uint32_t)({b}))", False, 1)], True
            return [r_write(rd, f"((({a}) >> (({b}) & 31u)) | (({a}) << ((32u - (({b}) & 31u)) & 31u)))", False, 0)], True

    # Data-processing 1-source: RBIT / REV16 / REV32 / REV / CLZ
    if (insn & 0x5FFFF000) == 0x5AC00000:
        sf = (insn >> 31) & 1
        op = (insn >> 10) & 0x3F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        a = r_read(rn, False, sf)
        if op == 0:
            return [r_write(rd, f"va64_rbit64({a})" if sf else f"(va64_rbit64((uint64_t){a}) >> 32)", False, sf)], True
        if op == 3 and sf:
            return [r_write(rd, f"va64_rev64({a})", False, 1)], True
        if op == 4:
            return [r_write(rd, f"va64_clz64({a})" if sf else f"(va64_clz64((uint64_t){a} << 32))", False, sf)], True

    # Data-processing 3-source: MADD / MSUB / SMADDL / UMADDL / SMULH / UMULH
    if (insn & 0x1F000000) == 0x1B000000:
        sf = (insn >> 31) & 1
        op31 = (insn >> 21) & 7
        rm = (insn >> 16) & 0x1F
        o0 = (insn >> 15) & 1
        ra = (insn >> 10) & 0x1F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if op31 == 0:  # MADD / MSUB
            a = r_read(ra, False, sf)
            n = r_read(rn, False, sf)
            m = r_read(rm, False, sf)
            op = "-" if o0 else "+"
            return [r_write(rd, f"({a} {op} ({n} * {m}))", False, sf)], True
        if sf and op31 == 1:  # SMADDL / SMSUBL
            op = "-" if o0 else "+"
            return [r_write(rd, f"({r_read(ra, False, 1)} {op} (uint64_t)((int64_t)(int32_t){r_read(rn, False, 0)} * (int64_t)(int32_t){r_read(rm, False, 0)}))", False, 1)], True
        if sf and op31 == 5:  # UMADDL / UMSUBL
            op = "-" if o0 else "+"
            return [r_write(rd, f"({r_read(ra, False, 1)} {op} ((uint64_t){r_read(rn, False, 0)} * (uint64_t){r_read(rm, False, 0)}))", False, 1)], True
        if sf and op31 == 2:  # SMULH
            return [r_write(rd, f"(uint64_t)va64_smulh((int64_t){r_read(rn, False, 1)}, (int64_t){r_read(rm, False, 1)})", False, 1)], True
        if sf and op31 == 6:  # UMULH
            return [r_write(rd, f"va64_umulh({r_read(rn, False, 1)}, {r_read(rm, False, 1)})", False, 1)], True

    # Load/Store Pair (GPR): STP / LDP (signed offset, pre-index, post-index)
    if (insn & 0x3A000000) == 0x28000000:
        opc = (insn >> 30) & 3
        vbit = (insn >> 26) & 1
        mode = (insn >> 23) & 3  # 1=post, 2=signed-off, 3=pre
        is_load = (insn >> 22) & 1
        imm7 = sign_extend((insn >> 15) & 0x7F, 7)
        rt2 = (insn >> 10) & 0x1F
        rn = (insn >> 5) & 0x1F
        rt = insn & 0x1F
        if not vbit and opc in (0, 2) and mode in (1, 2, 3):
            sf = 1 if opc == 2 else 0
            scale = 8 if sf else 4
            off = imm7 * scale
            base = r_read(rn, True, 1)
            ld_fn = "va64_ld64" if sf else "va64_ld32"
            st_fn = "va64_st64" if sf else "va64_st32"
            addr_expr = f"({base} + (int64_t){off})" if mode in (2, 3) else base
            out = [f"{{ uint64_t _ea = {addr_expr};"]
            if is_load:
                out.append(f"  {r_write(rt, f'{ld_fn}(ctx->arena, _ea)', False, sf)}")
                out.append(f"  {r_write(rt2, f'{ld_fn}(ctx->arena, _ea + {scale}u)', False, sf)}")
            else:
                out.append(f"  {st_fn}(ctx->arena, _ea, {r_read(rt, False, sf)});")
                out.append(f"  {st_fn}(ctx->arena, _ea + {scale}u, {r_read(rt2, False, sf)});")
            if mode == 3:
                out.append(f"  {r_write(rn, '_ea', True, 1)}")
            elif mode == 1:
                out.append(f"  {r_write(rn, f'(_ea + (int64_t){off})', True, 1)}")
            out.append("}")
            return [" ".join(out)], True

    # Load/Store GPR (unsigned immediate offset)
    if (insn & 0x3B000000) == 0x39000000:
        size = (insn >> 30) & 3
        vbit = (insn >> 26) & 1
        opc = (insn >> 22) & 3
        imm12 = (insn >> 10) & 0xFFF
        rn = (insn >> 5) & 0x1F
        rt = insn & 0x1F
        base = r_read(rn, True, 1)
        if not vbit:
            scale = 1 << size
            off = imm12 * scale
            ea = f"({base} + {off}ull)"
            if opc == 0:  # STR/STRH/STRB
                st_fn = ("va64_st8", "va64_st16", "va64_st32", "va64_st64")[size]
                cast = ("(uint8_t)", "(uint16_t)", "(uint32_t)", "(uint64_t)")[size]
                return [f"{st_fn}(ctx->arena, {ea}, {cast}{r_read(rt, False, 1 if size == 3 else 0)});"], True
            if opc == 1:  # LDR/LDRH/LDRB
                ld_fn = ("va64_ld8", "va64_ld16", "va64_ld32", "va64_ld64")[size]
                return [r_write(rt, f"{ld_fn}(ctx->arena, {ea})", False, 1 if size == 3 else 0)], True
            if opc in (2, 3):  # LDRSB / LDRSH / LDRSW
                sf = 1 if opc == 2 else 0
                ld_fn = ("va64_lds8", "va64_lds16", "va64_lds32", "va64_ld64")[size]
                return [r_write(rd=rt, rhs=f"(int64_t){ld_fn}(ctx->arena, {ea})", is_sp=False, sf=sf)], True
        else:
            # FP/SIMD unsigned-immediate LDR/STR (S=32, D=64, Q=128)
            if size == 2 and opc in (0, 1):
                ea = f"({base} + {imm12 * 4}ull)"
                if opc == 0:
                    return [f"va64_stf32(ctx->arena, {ea}, ctx->v[{rt}].f32[0]);"], True
                return [f"ctx->v[{rt}].u64[0] = 0ull; ctx->v[{rt}].u64[1] = 0ull; ctx->v[{rt}].f32[0] = va64_ldf32(ctx->arena, {ea});"], True
            if size == 3 and opc in (0, 1):
                ea = f"({base} + {imm12 * 8}ull)"
                if opc == 0:
                    return [f"va64_stf64(ctx->arena, {ea}, ctx->v[{rt}].f64[0]);"], True
                return [f"ctx->v[{rt}].u64[1] = 0ull; ctx->v[{rt}].f64[0] = va64_ldf64(ctx->arena, {ea});"], True
            if size == 0 and opc in (2, 3):
                ea = f"({base} + {imm12 * 16}ull)"
                if opc == 2:
                    return [f"va64_st128(ctx->arena, {ea}, ctx->v[{rt}]);"], True
                return [f"ctx->v[{rt}] = va64_ld128(ctx->arena, {ea});"], True

    # Scalar Floating-Point 2-source: FMUL / FDIV / FADD / FSUB / FMAX / FMIN
    if (insn & 0x5F200C00) == 0x1E200800:
        ftype = (insn >> 22) & 3  # 0=F32, 1=F64
        rm = (insn >> 16) & 0x1F
        opcode = (insn >> 12) & 0xF
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if ftype in (0, 1):
            lane = "f32[0]" if ftype == 0 else "f64[0]"
            a = f"ctx->v[{rn}].{lane}"
            b = f"ctx->v[{rm}].{lane}"
            if opcode == 0:
                return [f"ctx->v[{rd}].{lane} = ({a}) * ({b});"], True
            if opcode == 1:
                return [f"ctx->v[{rd}].{lane} = ({a}) / ({b});"], True
            if opcode == 2:
                return [f"ctx->v[{rd}].{lane} = ({a}) + ({b});"], True
            if opcode == 3:
                return [f"ctx->v[{rd}].{lane} = ({a}) - ({b});"], True

    # Scalar FMOV (FP reg -> FP reg) & FABS / FNEG / FSQRT
    if (insn & 0x5F207C00) == 0x1E204000:
        ftype = (insn >> 22) & 3
        opcode = (insn >> 15) & 0x3F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if ftype in (0, 1):
            lane = "f32[0]" if ftype == 0 else "f64[0]"
            if opcode == 0:
                return [f"ctx->v[{rd}].{lane} = ctx->v[{rn}].{lane};"], True
            if opcode == 1:
                fn = "fabsf" if ftype == 0 else "fabs"
                return [f"ctx->v[{rd}].{lane} = {fn}(ctx->v[{rn}].{lane});"], True
            if opcode == 2:
                return [f"ctx->v[{rd}].{lane} = -ctx->v[{rn}].{lane};"], True
            if opcode == 3:
                fn = "sqrtf" if ftype == 0 else "sqrt"
                return [f"ctx->v[{rd}].{lane} = {fn}(ctx->v[{rn}].{lane});"], True

    # NEON ASIMD 4xF32 vector FADD / FSUB / FMUL / FMLA (Q=1, size=00)
    if (insn & 0xFF20FC00) == 0x4E20D400:  # FADD Vd.4S, Vn.4S, Vm.4S
        rm, rn, rd = (insn >> 16) & 0x1F, (insn >> 5) & 0x1F, insn & 0x1F
        return [f"ctx->v[{rd}] = va64_simd_fadd_f32(ctx->v[{rn}], ctx->v[{rm}]);"], True
    if (insn & 0xFF20FC00) == 0x4EA0D400:  # FSUB Vd.4S, Vn.4S, Vm.4S
        rm, rn, rd = (insn >> 16) & 0x1F, (insn >> 5) & 0x1F, insn & 0x1F
        return [f"ctx->v[{rd}] = va64_simd_fsub_f32(ctx->v[{rn}], ctx->v[{rm}]);"], True
    if (insn & 0xFF20FC00) == 0x6E20DC00:  # FMUL Vd.4S, Vn.4S, Vm.4S
        rm, rn, rd = (insn >> 16) & 0x1F, (insn >> 5) & 0x1F, insn & 0x1F
        return [f"ctx->v[{rd}] = va64_simd_fmul_f32(ctx->v[{rn}], ctx->v[{rm}]);"], True
    if (insn & 0xFF20FC00) == 0x4E20CC00:  # FMLA Vd.4S, Vn.4S, Vm.4S
        rm, rn, rd = (insn >> 16) & 0x1F, (insn >> 5) & 0x1F, insn & 0x1F
        return [f"ctx->v[{rd}] = va64_simd_fmla_f32(ctx->v[{rd}], ctx->v[{rn}], ctx->v[{rm}]);"], True

    return [f"/* TODO unsupported AArch64 insn 0x{insn:08x} at 0x{va:016x} */"], False


def lift_function(name: str, va_start: int, code: bytes,
                  known_funcs: Dict[int, str]) -> Tuple[str, int, int]:
    """Lift one function into C11 source. Returns (c_code, total_insns, supported_insns)."""
    fn_end = va_start + len(code)
    labels: Set[int] = set()
    decoded: List[Tuple[int, List[str]]] = []
    supported = 0
    total = len(code) // 4

    for i in range(total):
        va = va_start + i * 4
        insn = struct.unpack_from("<I", code, i * 4)[0]
        stmts, ok = lift_insn(va, insn, va_start, fn_end, known_funcs, labels)
        if ok:
            supported += 1
        decoded.append((va, stmts))

    out: List[str] = [f"void {name}(Va64CpuCtx *ctx) {{"]
    for va, stmts in decoded:
        if va in labels:
            out.append(f"L_{va:016x}:")
        for s in stmts:
            out.append(f"    {s}")
    out.append("}")
    return "\n".join(out), total, supported


def parse_elf64_aarch64(blob: bytes) -> List[Tuple[str, int, bytes]]:
    """Minimal zero-dependency ELF64 AArch64 function extractor (.symtab / .dynsym)."""
    if len(blob) < 64 or blob[:4] != b"\x7fELF" or blob[4] != 2 or blob[5] != 1:
        raise ValueError("Input is not a 64-bit little-endian ELF binary")
    e_machine = struct.unpack_from("<H", blob, 18)[0]
    if e_machine != 183:  # EM_AARCH64
        raise ValueError(f"Expected EM_AARCH64 (183), got e_machine={e_machine}")
    e_shoff = struct.unpack_from("<Q", blob, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", blob, 58)

    sections = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size, sh_link, sh_info, sh_addralign, sh_entsize = \
            struct.unpack_from("<IIQQQQIIQQ", blob, off)
        sections.append((sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size, sh_link, sh_entsize))

    def va_to_bytes(va: int, size: int) -> Optional[bytes]:
        for s in sections:
            sh_addr, sh_offset, sh_size = s[3], s[4], s[5]
            if sh_addr <= va and (va + size) <= (sh_addr + sh_size) and sh_offset + size <= len(blob):
                rel = va - sh_addr
                return blob[sh_offset + rel : sh_offset + rel + size]
        return None

    funcs: Dict[int, Tuple[str, bytes]] = {}
    for s in sections:
        sh_type, sh_offset, sh_size, sh_link, sh_entsize = s[1], s[4], s[5], s[6], s[7]
        if sh_type not in (2, 11) or sh_entsize < 24 or sh_link >= len(sections):
            continue
        strtab_off, strtab_sz = sections[sh_link][4], sections[sh_link][5]
        strtab = blob[strtab_off : strtab_off + strtab_sz]
        count = sh_size // sh_entsize
        for k in range(count):
            st_name, st_info, st_other, st_shndx, st_value, st_size = \
                struct.unpack_from("<IBBHQQ", blob, sh_offset + k * sh_entsize)
            if (st_info & 0xF) == 2 and st_size >= 4 and (st_size % 4) == 0 and st_value != 0:
                code = va_to_bytes(st_value, st_size)
                if code:
                    end = strtab.find(b"\x00", st_name)
                    raw_name = strtab[st_name:end].decode("ascii", errors="ignore") if end > st_name else ""
                    safe = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in raw_name)
                    cname = f"va64_fn_{st_value:016x}" if not safe else f"va64_fn_{safe}_{st_value:x}"
                    funcs[st_value] = (cname, code)

    return [(v[0], va, v[1]) for va, v in sorted(funcs.items())]


def emit_translation_unit(funcs: List[Tuple[str, int, bytes]], shard_name: str) -> Tuple[str, Dict[str, int]]:
    known = {va: name for name, va, _ in funcs}
    parts: List[str] = [
        "/* Auto-generated by VitaA64 va64_lift.py (clean-room MIT) */",
        "#include <vitaa64/vitaa64.h>",
        "#include <math.h>",
        "",
    ]
    for name, _, _ in funcs:
        parts.append(f"void {name}(Va64CpuCtx *ctx);")
    parts.append("")

    total_insns = 0
    supported_insns = 0
    for name, va, code in funcs:
        src, tot, sup = lift_function(name, va, code, known)
        total_insns += tot
        supported_insns += sup
        parts.append(src)
        parts.append("")

    parts.append(f"const Va64FnEntry {shard_name}_dispatch[] = {{")
    for name, va, _ in funcs:
        parts.append(f"    {{ 0x{va:016x}ull, {name} }},")
    parts.append("};")
    parts.append(f"const uint32_t {shard_name}_dispatch_count = {len(funcs)}u;")
    return "\n".join(parts) + "\n", {
        "functions": len(funcs),
        "total_insns": total_insns,
        "supported_insns": supported_insns,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Clean-room AArch64 ELF/raw -> VitaA64 C11 static lifter")
    ap.add_argument("input", type=Path, help="Input AArch64 ELF (.so/.elf) or raw little-endian .bin")
    ap.add_argument("-o", "--output", type=Path, required=True, help="Output C11 source file")
    ap.add_argument("--raw-va", type=lambda s: int(s, 0), default=None,
                    help="Treat input as raw AArch64 code at this guest base VA")
    ap.add_argument("--fn-name", default="va64_lifted_entry", help="Function name for --raw-va mode")
    ap.add_argument("--shard-name", default="va64_shard_0", help="Dispatch table symbol prefix")
    ap.add_argument("--stats-json", type=Path, default=None, help="Optional JSON stats output path")
    args = ap.parse_args()

    blob = args.input.read_bytes()
    if args.raw_va is not None:
        funcs = [(args.fn_name, args.raw_va, blob)]
    else:
        funcs = parse_elf64_aarch64(blob)

    c_src, stats = emit_translation_unit(funcs, args.shard_name)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(c_src, encoding="utf-8")
    if args.stats_json:
        args.stats_json.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    pct = (100.0 * stats["supported_insns"] / stats["total_insns"]) if stats["total_insns"] else 100.0
    print(f"[va64_lift] lifted {stats['functions']} fn(s), {stats['supported_insns']}/{stats['total_insns']} insns ({pct:.1f}%) -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
