#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
va64_lift.py - Clean-room offline AArch64 ELF / raw binary -> C11 static lifter targeting VitaA64.

Decodes AArch64 instructions into portable C11 functions `void sub_<va>(Va64CpuCtx *ctx)` using
VitaA64's exact NZCV helpers, ARMv7 NEON ASIMD kernels, 4 KiB software TLB loads/stores, and
demand-paged PRX dispatch table registration.
"""

import argparse
import collections
import json
import math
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
    emask = (1 << esize) - 1
    if r:
        welem = ((welem >> r) | (welem << (esize - r))) & emask
    reg_bits = 64 if sf else 32
    res = 0
    for shift in range(0, reg_bits, esize):
        res |= welem << shift
    return res & ((1 << reg_bits) - 1)


def decode_fp8_imm(imm8: int) -> float:
    """Decode ARMv8 8-bit floating-point immediate (a:b:c:d:e:f:g:h) to float."""
    sign = -1.0 if ((imm8 >> 7) & 1) else 1.0
    exp_not_b = ((imm8 >> 6) & 1) ^ 1
    exp = (exp_not_b << 2) | ((imm8 >> 4) & 3)
    # Biased exponent: exp in 0..7 -> actual exponent in -3..4
    actual_exp = exp - 3 if exp_not_b == 0 else (exp - 3)
    # Exact IEEE formula: sign * (16 + imm4) / 16 * 2^(exp_bits)
    # ARMv8 VFPExpandImm: (-1)^a * 2^((not(b)<<2 | c:d) - 3) * (1 + e:f:g:h / 16)
    mant = 1.0 + ((imm8 & 0xF) / 16.0)
    return sign * math.ldexp(mant, actual_exp)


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


def apply_extend(reg: int, option: int, shift: int, sf: int) -> str:
    """Decode ARMv8 extend-register operand (UXTB/H/W/X, SXTB/H/W/X) with optional left shift."""
    raw64 = r_read(reg, False, 1)
    if option == 0:  # UXTB
        e = f"(uint64_t)(uint8_t){raw64}"
    elif option == 1:  # UXTH
        e = f"(uint64_t)(uint16_t){raw64}"
    elif option == 2:  # UXTW
        e = f"(uint64_t)(uint32_t){raw64}"
    elif option == 3:  # UXTX
        e = raw64
    elif option == 4:  # SXTB
        e = f"(uint64_t)(int64_t)(int8_t){raw64}"
    elif option == 5:  # SXTH
        e = f"(uint64_t)(int64_t)(int16_t){raw64}"
    elif option == 6:  # SXTW
        e = f"(uint64_t)(int64_t)(int32_t){raw64}"
    else:  # SXTX
        e = raw64
    if shift:
        e = f"(({e}) << {shift}u)"
    return e if sf else f"((uint32_t)({e}))"


def emit_mem_op(size: int, vbit: int, opc: int, rt: int, ea: str) -> Optional[str]:
    """Emit a single compact out-of-line load/store statement for GPR or FP/SIMD."""
    if not vbit:
        if opc == 0:  # STR/STRH/STRB
            if size == 3:
                return f"va64_mem_st64_r(ctx, {rt}u, {ea});"
            st_fn = ("va64_mem_st8", "va64_mem_st16", "va64_mem_st32")[size]
            return f"{st_fn}(ctx, {r_read(rt, False, 0)}, {ea});"
        if opc == 1:  # LDR/LDRH/LDRB
            ld_fn = ("va64_mem_ld8", "va64_mem_ld16", "va64_mem_ld32", "va64_mem_ld64")[size]
            return r_write(rt, f"{ld_fn}(ctx, {ea})", False, 1 if size == 3 else 0)
        if opc in (2, 3):  # LDRSB / LDRSH / LDRSW / PRFM
            if size == 3 and opc == 2:
                return "/* prfm */"
            if size == 2 and opc == 2:
                return r_write(rt, f"(uint64_t)va64_mem_lds32(ctx, {ea})", False, 1)
            if size in (0, 1):
                sf = 1 if opc == 2 else 0
                ld_fn = "va64_mem_lds8" if size == 0 else "va64_mem_lds16"
                cast = "(uint64_t)" if sf else "(uint32_t)"
                return r_write(rt, f"{cast}{ld_fn}(ctx, {ea})", False, sf)
        return None
    else:
        if size == 0 and opc in (0, 1):  # 8-bit B
            if opc == 0:
                return f"va64_mem_st8(ctx, ctx->v[{rt}].u8[0], {ea});"
            return f"ctx->v[{rt}].u64[0] = va64_mem_ld8(ctx, {ea}); ctx->v[{rt}].u64[1] = 0ull;"
        if size == 1 and opc in (0, 1):  # 16-bit H
            if opc == 0:
                return f"va64_mem_st16(ctx, ctx->v[{rt}].u16[0], {ea});"
            return f"ctx->v[{rt}].u64[0] = va64_mem_ld16(ctx, {ea}); ctx->v[{rt}].u64[1] = 0ull;"
        if size == 2 and opc in (0, 1):  # 32-bit S
            if opc == 0:
                return f"va64_mem_stf32(ctx, ctx->v[{rt}].f32[0], {ea});"
            return f"ctx->v[{rt}].u64[0] = (uint64_t)va64_mem_ld32(ctx, {ea}); ctx->v[{rt}].u64[1] = 0ull;"
        if size == 3 and opc in (0, 1):  # 64-bit D
            if opc == 0:
                return f"va64_mem_st64(ctx, {ea}, ctx->v[{rt}].u64[0]);"
            return f"ctx->v[{rt}].u64[0] = va64_mem_ld64(ctx, {ea}); ctx->v[{rt}].u64[1] = 0ull;"
        if size == 0 and opc in (2, 3):  # 128-bit Q
            if opc == 2:
                return f"va64_mem_st128_v(ctx, {rt}u, {ea});"
            return f"va64_mem_ld128_v(ctx, {rt}u, {ea});"
        return None


def lift_simd(insn: int) -> Optional[List[str]]:
    """Decode NEON / ASIMD instructions into portable C11 / VitaA64 NEON calls."""

    # 1. SIMD Load/Store multiple structures (LD1/ST1, 1..4 regs, no-offset & post-index)
    if (insn & 0xBFBF0000) == 0x0C000000 or (insn & 0xBFA00000) == 0x0C800000:
        is_post = (insn >> 23) & 1
        q = (insn >> 30) & 1
        is_load = (insn >> 22) & 1
        rm = (insn >> 16) & 0x1F
        opcode = (insn >> 12) & 0xF
        rn = (insn >> 5) & 0x1F
        rt = insn & 0x1F
        # LD1/ST1 multi-reg opcodes: 0x7=1 reg, 0xA=2 regs, 0x6=3 regs, 0x2=4 regs
        nregs_map = {0x7: 1, 0xA: 2, 0x6: 3, 0x2: 4}
        if opcode in nregs_map:
            nregs = nregs_map[opcode]
            rbytes = 16 if q else 8
            base = r_read(rn, True, 1)
            out = [f"{{ uint64_t _ea = {base};"]
            for k in range(nregs):
                reg = (rt + k) & 31
                if is_load:
                    if q:
                        out.append(f"  va64_mem_ld128_v(ctx, {reg}u, _ea + {k * 16}u);")
                    else:
                        out.append(f"  ctx->v[{reg}].u64[0] = va64_mem_ld64(ctx, _ea + {k * 8}u); ctx->v[{reg}].u64[1] = 0ull;")
                else:
                    if q:
                        out.append(f"  va64_mem_st128_v(ctx, {reg}u, _ea + {k * 16}u);")
                    else:
                        out.append(f"  va64_mem_st64(ctx, _ea + {k * 8}u, ctx->v[{reg}].u64[0]);")
            if is_post:
                step = f"{nregs * rbytes}u" if rm == 31 else r_read(rm, False, 1)
                out.append(f"  {r_write(rn, f'(_ea + {step})', True, 1)}")
            out.append("}")
            return [" ".join(out)]

    # 2. SIMD Load/Store single structure (LD1R / LD1 lane / ST1 lane)
    if (insn & 0xBF9F0000) == 0x0D000000 or (insn & 0xBF800000) == 0x0D800000:
        q = (insn >> 30) & 1
        is_post = (insn >> 23) & 1
        is_load = (insn >> 22) & 1
        rbit = (insn >> 21) & 1
        rm = (insn >> 16) & 0x1F
        opcode = (insn >> 13) & 7
        sbit = (insn >> 12) & 1
        size = (insn >> 10) & 3
        rn = (insn >> 5) & 0x1F
        rt = insn & 0x1F
        base = r_read(rn, True, 1)
        # LD1R (opcode == 6, is_load == 1, rbit == 0, sbit == 0; sbit == 1 is LD3R)
        if is_load and rbit == 0 and opcode == 6 and sbit == 0:
            if size == 0:
                val = "va64_mem_ld8(ctx, _ea)"
                step_b = 1
                body = (f"ctx->v[{rt}] = va64_simd_dup_u8({val});" if q else
                        f"uint8_t _v = {val}; for (int _i = 0; _i < 8; ++_i) ctx->v[{rt}].u8[_i] = _v; ctx->v[{rt}].u64[1] = 0ull;")
            elif size == 1:
                val = "va64_mem_ld16(ctx, _ea)"
                step_b = 2
                body = (f"ctx->v[{rt}] = va64_simd_dup_u16({val});" if q else
                        f"uint16_t _v = {val}; for (int _i = 0; _i < 4; ++_i) ctx->v[{rt}].u16[_i] = _v; ctx->v[{rt}].u64[1] = 0ull;")
            elif size == 2:
                val = "va64_mem_ld32(ctx, _ea)"
                step_b = 4
                body = (f"ctx->v[{rt}] = va64_simd_dup_u32({val});" if q else
                        f"uint32_t _v = {val}; ctx->v[{rt}].u32[0] = _v; ctx->v[{rt}].u32[1] = _v; ctx->v[{rt}].u64[1] = 0ull;")
            else:
                val = "va64_mem_ld64(ctx, _ea)"
                step_b = 8
                body = f"uint64_t _v = {val}; ctx->v[{rt}].u64[0] = _v; ctx->v[{rt}].u64[1] = { '_v' if q else '0ull' };"
            wb = ""
            if is_post:
                inc = f"{step_b}u" if rm == 31 else r_read(rm, False, 1)
                wb = f" {r_write(rn, f'(_ea + {inc})', True, 1)}"
            return [f"{{ uint64_t _ea = {base}; {body}{wb} }}"]
        # LD1/ST1 single lane (rbit == 0, opcode in (0, 2, 4))
        if rbit == 0 and opcode in (0, 2, 4):
            if opcode == 0:  # 8-bit lane
                idx = (q << 3) | (sbit << 2) | size
                op_s = f"ctx->v[{rt}].u8[{idx}] = va64_mem_ld8(ctx, _ea);" if is_load else f"va64_mem_st8(ctx, ctx->v[{rt}].u8[{idx}], _ea);"
                step_b = 1
            elif opcode == 2 and (size & 1) == 0:  # 16-bit lane
                idx = (q << 2) | (sbit << 1) | (size >> 1)
                op_s = f"ctx->v[{rt}].u16[{idx}] = va64_mem_ld16(ctx, _ea);" if is_load else f"va64_mem_st16(ctx, ctx->v[{rt}].u16[{idx}], _ea);"
                step_b = 2
            elif opcode == 4 and (size & 1) == 0:
                if (size & 2) == 0:  # 32-bit lane
                    idx = (q << 1) | sbit
                    op_s = f"ctx->v[{rt}].u32[{idx}] = va64_mem_ld32(ctx, _ea);" if is_load else f"va64_mem_st32(ctx, ctx->v[{rt}].u32[{idx}], _ea);"
                    step_b = 4
                else:  # 64-bit lane
                    idx = q
                    op_s = f"ctx->v[{rt}].u64[{idx}] = va64_mem_ld64(ctx, _ea);" if is_load else f"va64_mem_st64(ctx, _ea, ctx->v[{rt}].u64[{idx}]);"
                    step_b = 8
            else:
                op_s = None
                step_b = 0
            if op_s:
                wb = ""
                if is_post:
                    inc = f"{step_b}u" if rm == 31 else r_read(rm, False, 1)
                    wb = f" {r_write(rn, f'(_ea + {inc})', True, 1)}"
                return [f"{{ uint64_t _ea = {base}; {op_s}{wb} }}"]

    # 3. Vector Modified Immediate (immh == 0) vs Vector Shift by Immediate (immh != 0)
    if (insn & 0x9F800400) == 0x0F000400:
        q = (insn >> 30) & 1
        op = (insn >> 29) & 1
        immh = (insn >> 19) & 0xF
        if immh == 0:
            # Modified Immediate: MOVI / MVNI / ORR / BIC / FMOV
            abc = (insn >> 16) & 7
            cmode = (insn >> 12) & 0xF
            defgh = (insn >> 5) & 0x1F
            rd = insn & 0x1F
            imm8 = (abc << 5) | defgh
            lanes_64 = 2 if q else 1
            if op == 1 and cmode == 0xE:  # MOVI Vd.2D / Dd, #imm64 (each bit of imm8 -> 0xFF byte)
                val64 = 0
                for b in range(8):
                    if (imm8 >> b) & 1:
                        val64 |= 0xFF << (b * 8)
                hi = f"0x{val64:016x}ull" if q else "0ull"
                return [f"ctx->v[{rd}].u64[0] = 0x{val64:016x}ull; ctx->v[{rd}].u64[1] = {hi};"]
            if cmode == 0xF:  # FMOV Vd.{2S,4S,2D}, #imm
                fv = decode_fp8_imm(imm8)
                if op == 0:  # 32-bit float
                    n = 4 if q else 2
                    clr = "" if q else f" ctx->v[{rd}].u64[1] = 0ull;"
                    return [f"{{ for (int _i = 0; _i < {n}; ++_i) ctx->v[{rd}].f32[_i] = {fv!r}f;{clr} }}"]
                elif q == 1:  # 64-bit float 2D
                    return [f"ctx->v[{rd}].f64[0] = {fv!r}; ctx->v[{rd}].f64[1] = {fv!r};"]
            if op == 0 and cmode == 0xE:  # MOVI Vd.8B / 16B
                byte_rep = 0x0101010101010101 * imm8
                hi = f"0x{byte_rep:016x}ull" if q else "0ull"
                return [f"ctx->v[{rd}].u64[0] = 0x{byte_rep:016x}ull; ctx->v[{rd}].u64[1] = {hi};"]
            if (cmode & 0x8) == 0x0:  # 32-bit MOVI / MVNI / ORR / BIC
                sh = ((cmode >> 1) & 3) * 8
                v32 = (imm8 << sh) & 0xFFFFFFFF
                if op == 1 and (cmode & 1) == 0:
                    v32 = (~v32) & 0xFFFFFFFF
                v64 = (v32 << 32) | v32
                if (cmode & 1) == 0:  # MOVI / MVNI
                    hi = f"0x{v64:016x}ull" if q else "0ull"
                    return [f"ctx->v[{rd}].u64[0] = 0x{v64:016x}ull; ctx->v[{rd}].u64[1] = {hi};"]
                elif op == 0:  # ORR
                    return [f"ctx->v[{rd}].u64[0] |= 0x{v64:016x}ull; " + (f"ctx->v[{rd}].u64[1] |= 0x{v64:016x}ull;" if q else f"ctx->v[{rd}].u64[1] = 0ull;")]
                else:  # BIC
                    return [f"ctx->v[{rd}].u64[0] &= ~0x{v64:016x}ull; " + (f"ctx->v[{rd}].u64[1] &= ~0x{v64:016x}ull;" if q else f"ctx->v[{rd}].u64[1] = 0ull;")]
            if (cmode & 0xC) == 0x8:  # 16-bit MOVI / MVNI / ORR / BIC
                sh = ((cmode >> 1) & 1) * 8
                v16 = (imm8 << sh) & 0xFFFF
                if op == 1 and (cmode & 1) == 0:
                    v16 = (~v16) & 0xFFFF
                v64 = (v16 << 48) | (v16 << 32) | (v16 << 16) | v16
                if (cmode & 1) == 0:
                    hi = f"0x{v64:016x}ull" if q else "0ull"
                    return [f"ctx->v[{rd}].u64[0] = 0x{v64:016x}ull; ctx->v[{rd}].u64[1] = {hi};"]
                elif op == 0:
                    return [f"ctx->v[{rd}].u64[0] |= 0x{v64:016x}ull; " + (f"ctx->v[{rd}].u64[1] |= 0x{v64:016x}ull;" if q else f"ctx->v[{rd}].u64[1] = 0ull;")]
                else:
                    return [f"ctx->v[{rd}].u64[0] &= ~0x{v64:016x}ull; " + (f"ctx->v[{rd}].u64[1] &= ~0x{v64:016x}ull;" if q else f"ctx->v[{rd}].u64[1] = 0ull;")]
            if (cmode & 0xE) == 0xC:  # 32-bit MSL MOVI / MVNI
                ones = 0xFF if (cmode & 1) == 0 else 0xFFFF
                sh = 8 if (cmode & 1) == 0 else 16
                v32 = ((imm8 << sh) | ones) & 0xFFFFFFFF
                if op == 1:
                    v32 = (~v32) & 0xFFFFFFFF
                v64 = (v32 << 32) | v32
                hi = f"0x{v64:016x}ull" if q else "0ull"
                return [f"ctx->v[{rd}].u64[0] = 0x{v64:016x}ull; ctx->v[{rd}].u64[1] = {hi};"]
        else:
            # Vector Shift by Immediate: SSHR/USHR/SHL/SLI/SRI/SSRA/USRA/SCVTF/UCVTF/FCVTZS/FCVTZU
            immb = (insn >> 16) & 7
            opcode = (insn >> 11) & 0x1F
            rn = (insn >> 5) & 0x1F
            rd = insn & 0x1F
            immhb = (immh << 3) | immb
            if immh >= 8:
                esize, fld, sfld, utype = 64, "u64", "s64", "uint64_t"
            elif immh >= 4:
                esize, fld, sfld, utype = 32, "u32", "s32", "uint32_t"
            elif immh >= 2:
                esize, fld, sfld, utype = 16, "u16", "s16", "uint16_t"
            else:
                esize, fld, sfld, utype = 8, "u8", "s8", "uint8_t"
            lanes = (128 if q else 64) // esize
            clr = "" if q else f" ctx->v[{rd}].u64[1] = 0ull;"
            if opcode == 0x00:  # SSHR (op=0) / USHR (op=1)
                sh = (2 * esize) - immhb
                if op == 0:
                    if sh >= esize:
                        return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{sfld}[_i] = (_s.{sfld}[_i] < 0) ? -1 : 0;{clr} }}"]
                    return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{sfld}[_i] = _s.{sfld}[_i] >> {sh}u;{clr} }}"]
                if sh >= esize:
                    return [f"ctx->v[{rd}].u64[0] = 0ull; ctx->v[{rd}].u64[1] = 0ull;"]
                return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{fld}[_i] = _s.{fld}[_i] >> {sh}u;{clr} }}"]
            if opcode == 0x0A and op == 0:  # SHL
                sh = immhb - esize
                return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{fld}[_i] = ({utype})(_s.{fld}[_i] << {sh}u);{clr} }}"]
            if opcode == 0x0A and op == 1:  # SLI
                sh = immhb - esize
                mask = ((1 << sh) - 1) if sh < 64 else 0
                return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{fld}[_i] = ({utype})((ctx->v[{rd}].{fld}[_i] & 0x{mask:x}ull) | ((_s.{fld}[_i] << {sh}u)));{clr} }}"]
            if opcode == 0x02:  # SSRA (op=0) / USRA (op=1)
                sh = (2 * esize) - immhb
                if op == 0:
                    if sh >= esize:
                        return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{fld}[_i] = ({utype})(ctx->v[{rd}].{fld}[_i] + ((_s.{sfld}[_i] < 0) ? ({utype})~0ull : ({utype})0u));{clr} }}"]
                    return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{fld}[_i] = ({utype})(ctx->v[{rd}].{fld}[_i] + ({utype})(_s.{sfld}[_i] >> {sh}u));{clr} }}"]
                if sh >= esize:
                    return [f"ctx->v[{rd}].u64[1] = 0ull;" if not q else "/* usra shift == esize */"]
                return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{fld}[_i] = ({utype})(ctx->v[{rd}].{fld}[_i] + (_s.{fld}[_i] >> {sh}u));{clr} }}"]
            if opcode == 0x10 and op == 0 and esize < 64:  # SHRN (narrowing right shift)
                sh = (2 * esize) - immhb
                nfld = {8: "u8", 16: "u16", 32: "u32"}[esize]
                ntype = {8: "uint8_t", 16: "uint16_t", 32: "uint32_t"}[esize]
                wfld = {8: "u16", 16: "u32", 32: "u64"}[esize]
                nlanes = 64 // esize
                base_i = nlanes if q else 0
                return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _i = 0; _i < {nlanes}; ++_i) ctx->v[{rd}].{nfld}[{base_i} + _i] = ({ntype})(_s.{wfld}[_i] >> {sh}u);" + ("" if q else f" ctx->v[{rd}].u64[1] = 0ull;") + " }"]
            if opcode == 0x14 and esize < 64:  # SSHLL (op=0) / USHLL (op=1)
                sh = immhb - esize
                nfld = ({8: "s8", 16: "s16", 32: "s32"} if op == 0 else {8: "u8", 16: "u16", 32: "u32"})[esize]
                wfld = {8: "u16", 16: "u32", 32: "u64"}[esize]
                wtype = ({8: "int16_t", 16: "int32_t", 32: "int64_t"} if op == 0 else {8: "uint16_t", 16: "uint32_t", 32: "uint64_t"})[esize]
                uwtype = {8: "uint16_t", 16: "uint32_t", 32: "uint64_t"}[esize]
                nlanes = 64 // esize
                base_i = nlanes if q else 0
                return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _i = 0; _i < {nlanes}; ++_i) ctx->v[{rd}].{wfld}[_i] = ({uwtype})((({uwtype})({wtype})_s.{nfld}[{base_i} + _i]) << {sh}u); }}"]

    # 4. Vector Copy: DUP (general / element), INS (general / element), UMOV, SMOV
    if (insn & 0x9FE08400) == 0x0E000400:
        q = (insn >> 30) & 1
        op = (insn >> 29) & 1
        imm5 = (insn >> 16) & 0x1F
        imm4 = (insn >> 11) & 0xF
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if imm5 != 0:
            tz = (imm5 & -imm5).bit_length() - 1
            if tz <= 3:
                esize = 8 << tz
                idx = imm5 >> (tz + 1)
                fld = {8: "u8", 16: "u16", 32: "u32", 64: "u64"}[esize]
                sfld = {8: "s8", 16: "s16", 32: "s32", 64: "s64"}[esize]
                utype = {8: "uint8_t", 16: "uint16_t", 32: "uint32_t", 64: "uint64_t"}[esize]
                lanes = (128 if q else 64) // esize
                clr = "" if q else f" ctx->v[{rd}].u64[1] = 0ull;"
                if op == 0 and imm4 == 0x0:  # DUP (element)
                    if q:
                        return [f"ctx->v[{rd}] = va64_simd_dup_{fld}(ctx->v[{rn}].{fld}[{idx}]);"]
                    return [f"{{ {utype} _v = ctx->v[{rn}].{fld}[{idx}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{fld}[_i] = _v;{clr} }}"]
                if op == 0 and imm4 == 0x1:  # DUP (general)
                    src = r_read(rn, False, 1 if esize == 64 else 0)
                    if q:
                        return [f"ctx->v[{rd}] = va64_simd_dup_{fld}(({utype}){src});"]
                    return [f"{{ {utype} _v = ({utype}){src}; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{fld}[_i] = _v;{clr} }}"]
                if op == 0 and imm4 == 0x3 and q == 1:  # INS (general)
                    src = r_read(rn, False, 1 if esize == 64 else 0)
                    return [f"ctx->v[{rd}].{fld}[{idx}] = ({utype}){src};"]
                if op == 0 and imm4 == 0x5:  # SMOV
                    sf = 1 if q else 0
                    cast = "(uint64_t)(int64_t)" if sf else "(uint32_t)(int32_t)"
                    return [r_write(rd, f"{cast}ctx->v[{rn}].{sfld}[{idx}]", False, sf)]
                if op == 0 and imm4 == 0x7:  # UMOV
                    sf = 1 if (q and esize == 64) else 0
                    return [r_write(rd, f"ctx->v[{rn}].{fld}[{idx}]", False, sf)]
                if op == 1 and q == 1:  # INS (element)
                    idx2 = imm4 >> tz
                    return [f"ctx->v[{rd}].{fld}[{idx}] = ctx->v[{rn}].{fld}[{idx2}];"]

    # 5. Scalar Copy: DUP (element) — e.g. MOV Sd, Vn.S[i] (0x5E040400)
    if (insn & 0xFFE0FC00) == 0x5E000400:
        imm5 = (insn >> 16) & 0x1F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if imm5 != 0:
            tz = (imm5 & -imm5).bit_length() - 1
            if tz <= 3:
                esize = 8 << tz
                idx = imm5 >> (tz + 1)
                fld = {8: "u8", 16: "u16", 32: "u32", 64: "u64"}[esize]
                return [f"{{ uint64_t _v = ctx->v[{rn}].{fld}[{idx}]; ctx->v[{rd}].u64[0] = _v; ctx->v[{rd}].u64[1] = 0ull; }}"]

    # 6. Vector EXT (byte extract across two vectors)
    if (insn & 0xBFE08400) == 0x2E000000:
        q = (insn >> 30) & 1
        rm = (insn >> 16) & 0x1F
        imm4 = (insn >> 11) & 0xF
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        nb = 16 if q else 8
        idx = imm4 & (nb - 1)
        clr = "" if q else f" ctx->v[{rd}].u64[1] = 0ull;"
        return [
            f"{{ Va64Vec128 _a = ctx->v[{rn}], _b = ctx->v[{rm}]; "
            f"for (int _i = 0; _i < {nb}; ++_i) ctx->v[{rd}].u8[_i] = ((_i + {idx}) < {nb}) ? _a.u8[_i + {idx}] : _b.u8[_i + {idx} - {nb}];{clr} }}"
        ]

    # 7. Vector Permute: UZP1 / TRN1 / ZIP1 / UZP2 / TRN2 / ZIP2
    if (insn & 0xBF208C00) == 0x0E000800:
        q = (insn >> 30) & 1
        size = (insn >> 22) & 3
        rm = (insn >> 16) & 0x1F
        op = (insn >> 12) & 7
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if op in (1, 2, 3, 5, 6, 7) and not (size == 3 and q == 0):
            if q and size == 2:
                fn_map = {
                    1: "va64_simd_uzp1_u32", 5: "va64_simd_uzp2_u32",
                    2: "va64_simd_trn1_u32", 6: "va64_simd_trn2_u32",
                    3: "va64_simd_zip1_u32", 7: "va64_simd_zip2_u32",
                }
                return [f"ctx->v[{rd}] = {fn_map[op]}(ctx->v[{rn}], ctx->v[{rm}]);"]
            esize = 8 << size
            fld = {8: "u8", 16: "u16", 32: "u32", 64: "u64"}[esize]
            n = (128 if q else 64) // esize
            half = n // 2
            clr = "" if q else f" ctx->v[{rd}].u64[1] = 0ull;"
            if op == 1:  # UZP1
                return [f"{{ Va64Vec128 _a = ctx->v[{rn}], _b = ctx->v[{rm}]; for (int _i = 0; _i < {half}; ++_i) {{ ctx->v[{rd}].{fld}[_i] = _a.{fld}[2*_i]; ctx->v[{rd}].{fld}[{half}+_i] = _b.{fld}[2*_i]; }}{clr} }}"]
            if op == 5:  # UZP2
                return [f"{{ Va64Vec128 _a = ctx->v[{rn}], _b = ctx->v[{rm}]; for (int _i = 0; _i < {half}; ++_i) {{ ctx->v[{rd}].{fld}[_i] = _a.{fld}[2*_i+1]; ctx->v[{rd}].{fld}[{half}+_i] = _b.{fld}[2*_i+1]; }}{clr} }}"]
            if op == 2:  # TRN1
                return [f"{{ Va64Vec128 _a = ctx->v[{rn}], _b = ctx->v[{rm}]; for (int _i = 0; _i < {half}; ++_i) {{ ctx->v[{rd}].{fld}[2*_i] = _a.{fld}[2*_i]; ctx->v[{rd}].{fld}[2*_i+1] = _b.{fld}[2*_i]; }}{clr} }}"]
            if op == 6:  # TRN2
                return [f"{{ Va64Vec128 _a = ctx->v[{rn}], _b = ctx->v[{rm}]; for (int _i = 0; _i < {half}; ++_i) {{ ctx->v[{rd}].{fld}[2*_i] = _a.{fld}[2*_i+1]; ctx->v[{rd}].{fld}[2*_i+1] = _b.{fld}[2*_i+1]; }}{clr} }}"]
            if op == 3:  # ZIP1
                return [f"{{ Va64Vec128 _a = ctx->v[{rn}], _b = ctx->v[{rm}]; for (int _i = 0; _i < {half}; ++_i) {{ ctx->v[{rd}].{fld}[2*_i] = _a.{fld}[_i]; ctx->v[{rd}].{fld}[2*_i+1] = _b.{fld}[_i]; }}{clr} }}"]
            if op == 7:  # ZIP2
                return [f"{{ Va64Vec128 _a = ctx->v[{rn}], _b = ctx->v[{rm}]; for (int _i = 0; _i < {half}; ++_i) {{ ctx->v[{rd}].{fld}[2*_i] = _a.{fld}[{half}+_i]; ctx->v[{rd}].{fld}[2*_i+1] = _b.{fld}[{half}+_i]; }}{clr} }}"]

    # 8. Vector Indexed Element: FMUL / FMLA / FMLS / MUL / MLA / MLS
    if (insn & 0x9F000400) == 0x0F000000:
        q = (insn >> 30) & 1
        u = (insn >> 29) & 1
        size = (insn >> 22) & 3
        lbit = (insn >> 21) & 1
        mbit = (insn >> 20) & 1
        rm = (insn >> 16) & 0xF
        opcode = (insn >> 12) & 0xF
        hbit = (insn >> 11) & 1
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if size in (2, 3) and u == 0 and opcode in (1, 5, 9):  # FP FMLA(1), FMLS(5), FMUL(9): size=2->F32, 3->F64
            is_f64 = (size == 3)
            if is_f64 and not q:
                pass
            else:
                rm_full = (mbit << 4) | rm
                idx = ((hbit << 1) | lbit) if not is_f64 else hbit
                lanes = 2 if is_f64 else (4 if q else 2)
                fld = "f64" if is_f64 else "f32"
                clr = "" if q else f" ctx->v[{rd}].u64[1] = 0ull;"
                if q and not is_f64:
                    if opcode == 9:
                        return [f"ctx->v[{rd}] = va64_simd_fmul_n_f32(ctx->v[{rn}], ctx->v[{rm_full}].f32[{idx}]);"]
                    if opcode == 1:
                        return [f"ctx->v[{rd}] = va64_simd_fmla_n_f32(ctx->v[{rd}], ctx->v[{rn}], ctx->v[{rm_full}].f32[{idx}]);"]
                    if opcode == 5:
                        return [f"ctx->v[{rd}] = va64_simd_fmls_n_f32(ctx->v[{rd}], ctx->v[{rn}], ctx->v[{rm_full}].f32[{idx}]);"]
                if opcode == 9:
                    return [f"{{ Va64Vec128 _a = ctx->v[{rn}]; {'double' if is_f64 else 'float'} _s = ctx->v[{rm_full}].{fld}[{idx}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{fld}[_i] = _a.{fld}[_i] * _s;{clr} }}"]
                if opcode == 1:
                    return [f"{{ Va64Vec128 _a = ctx->v[{rn}]; {'double' if is_f64 else 'float'} _s = ctx->v[{rm_full}].{fld}[{idx}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{fld}[_i] += _a.{fld}[_i] * _s;{clr} }}"]
                if opcode == 5:
                    return [f"{{ Va64Vec128 _a = ctx->v[{rn}]; {'double' if is_f64 else 'float'} _s = ctx->v[{rm_full}].{fld}[{idx}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{fld}[_i] -= _a.{fld}[_i] * _s;{clr} }}"]
        if size in (1, 2) and u == 1 and opcode in (0, 4, 8):  # Int MLA(0), MLS(4), MUL(8)
            is_32 = (size == 2)
            rm_full = (mbit << 4) | rm if is_32 else rm
            idx = ((hbit << 1) | lbit) if is_32 else ((hbit << 2) | (lbit << 1) | mbit)
            lanes = (4 if q else 2) if is_32 else (8 if q else 4)
            fld = "u32" if is_32 else "u16"
            utype = "uint32_t" if is_32 else "uint16_t"
            clr = "" if q else f" ctx->v[{rd}].u64[1] = 0ull;"
            if opcode == 8:
                return [f"{{ Va64Vec128 _a = ctx->v[{rn}]; {utype} _s = ctx->v[{rm_full}].{fld}[{idx}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{fld}[_i] = ({utype})(_a.{fld}[_i] * _s);{clr} }}"]
            if opcode == 0:
                return [f"{{ Va64Vec128 _a = ctx->v[{rn}]; {utype} _s = ctx->v[{rm_full}].{fld}[{idx}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{fld}[_i] = ({utype})(ctx->v[{rd}].{fld}[_i] + _a.{fld}[_i] * _s);{clr} }}"]
            if opcode == 4:
                return [f"{{ Va64Vec128 _a = ctx->v[{rn}]; {utype} _s = ctx->v[{rm_full}].{fld}[{idx}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{fld}[_i] = ({utype})(ctx->v[{rd}].{fld}[_i] - _a.{fld}[_i] * _s);{clr} }}"]

    # 9. Vector 3-Same (Bitwise, Integer, Float)
    if (insn & 0x9F200400) == 0x0E200400:
        q = (insn >> 30) & 1
        u = (insn >> 29) & 1
        size = (insn >> 22) & 3
        rm = (insn >> 16) & 0x1F
        opcode = (insn >> 11) & 0x1F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        # 9a. Bitwise ops (opcode == 0x03)
        if opcode == 0x03:
            clr = "" if q else f" ctx->v[{rd}].u64[1] = 0ull;"
            if u == 0 and size == 0:  # AND
                return [f"ctx->v[{rd}].u64[0] = ctx->v[{rn}].u64[0] & ctx->v[{rm}].u64[0]; " + (f"ctx->v[{rd}].u64[1] = ctx->v[{rn}].u64[1] & ctx->v[{rm}].u64[1];" if q else f"ctx->v[{rd}].u64[1] = 0ull;")]
            if u == 0 and size == 1:  # BIC
                return [f"ctx->v[{rd}].u64[0] = ctx->v[{rn}].u64[0] & ~ctx->v[{rm}].u64[0]; " + (f"ctx->v[{rd}].u64[1] = ctx->v[{rn}].u64[1] & ~ctx->v[{rm}].u64[1];" if q else f"ctx->v[{rd}].u64[1] = 0ull;")]
            if u == 0 and size == 2:  # ORR / MOV
                if rn == rm:
                    return [f"ctx->v[{rd}] = ctx->v[{rn}];" if q else f"ctx->v[{rd}].u64[0] = ctx->v[{rn}].u64[0]; ctx->v[{rd}].u64[1] = 0ull;"]
                return [f"ctx->v[{rd}].u64[0] = ctx->v[{rn}].u64[0] | ctx->v[{rm}].u64[0]; " + (f"ctx->v[{rd}].u64[1] = ctx->v[{rn}].u64[1] | ctx->v[{rm}].u64[1];" if q else f"ctx->v[{rd}].u64[1] = 0ull;")]
            if u == 0 and size == 3:  # ORN
                return [f"ctx->v[{rd}].u64[0] = ctx->v[{rn}].u64[0] | ~ctx->v[{rm}].u64[0]; " + (f"ctx->v[{rd}].u64[1] = ctx->v[{rn}].u64[1] | ~ctx->v[{rm}].u64[1];" if q else f"ctx->v[{rd}].u64[1] = 0ull;")]
            if u == 1 and size == 0:  # EOR
                return [f"ctx->v[{rd}].u64[0] = ctx->v[{rn}].u64[0] ^ ctx->v[{rm}].u64[0]; " + (f"ctx->v[{rd}].u64[1] = ctx->v[{rn}].u64[1] ^ ctx->v[{rm}].u64[1];" if q else f"ctx->v[{rd}].u64[1] = 0ull;")]
            if u == 1 and size == 1:  # BSL
                if q:
                    return [f"ctx->v[{rd}] = va64_simd_bsl(ctx->v[{rd}], ctx->v[{rn}], ctx->v[{rm}]);"]
                return [f"ctx->v[{rd}].u64[0] = (ctx->v[{rn}].u64[0] & ctx->v[{rd}].u64[0]) | (ctx->v[{rm}].u64[0] & ~ctx->v[{rd}].u64[0]); ctx->v[{rd}].u64[1] = 0ull;"]
            if u == 1 and size == 2:  # BIT
                return [f"ctx->v[{rd}].u64[0] = (ctx->v[{rn}].u64[0] & ctx->v[{rm}].u64[0]) | (ctx->v[{rd}].u64[0] & ~ctx->v[{rm}].u64[0]); " + (f"ctx->v[{rd}].u64[1] = (ctx->v[{rn}].u64[1] & ctx->v[{rm}].u64[1]) | (ctx->v[{rd}].u64[1] & ~ctx->v[{rm}].u64[1]);" if q else f"ctx->v[{rd}].u64[1] = 0ull;")]
            if u == 1 and size == 3:  # BIF
                return [f"ctx->v[{rd}].u64[0] = (ctx->v[{rd}].u64[0] & ctx->v[{rm}].u64[0]) | (ctx->v[{rn}].u64[0] & ~ctx->v[{rm}].u64[0]); " + (f"ctx->v[{rd}].u64[1] = (ctx->v[{rd}].u64[1] & ctx->v[{rm}].u64[1]) | (ctx->v[{rn}].u64[1] & ~ctx->v[{rm}].u64[1]);" if q else f"ctx->v[{rd}].u64[1] = 0ull;")]

        # 9b. Floating-point 3-same (size bit 0 = sz: 0=F32, 1=F64)
        sz = size & 1
        op_hi = (size >> 1) & 1
        is_f64 = (sz == 1)
        if not (is_f64 and not q):
            lanes = 2 if is_f64 else (4 if q else 2)
            fld = "f64" if is_f64 else "f32"
            ufld = "u64" if is_f64 else "u32"
            ones = "0xFFFFFFFFFFFFFFFFull" if is_f64 else "0xFFFFFFFFu"
            clr = "" if q else f" ctx->v[{rd}].u64[1] = 0ull;"
            # Fast NEON paths for 4xF32
            if q and not is_f64:
                if u == 0 and op_hi == 0 and opcode == 0x1A:  # FADD.4S
                    return [f"ctx->v[{rd}] = va64_simd_fadd_f32(ctx->v[{rn}], ctx->v[{rm}]);"]
                if u == 0 and op_hi == 1 and opcode == 0x1A:  # FSUB.4S
                    return [f"ctx->v[{rd}] = va64_simd_fsub_f32(ctx->v[{rn}], ctx->v[{rm}]);"]
                if u == 1 and op_hi == 0 and opcode == 0x1B:  # FMUL.4S
                    return [f"ctx->v[{rd}] = va64_simd_fmul_f32(ctx->v[{rn}], ctx->v[{rm}]);"]
                if u == 0 and op_hi == 0 and opcode == 0x19:  # FMLA.4S
                    return [f"ctx->v[{rd}] = va64_simd_fmla_f32(ctx->v[{rd}], ctx->v[{rn}], ctx->v[{rm}]);"]
                if u == 0 and op_hi == 1 and opcode == 0x19:  # FMLS.4S
                    return [f"ctx->v[{rd}] = va64_simd_fmls_f32(ctx->v[{rd}], ctx->v[{rn}], ctx->v[{rm}]);"]
                if u == 1 and op_hi == 0 and opcode == 0x1A:  # FADDP.4S
                    return [f"ctx->v[{rd}] = va64_simd_faddp_f32(ctx->v[{rn}], ctx->v[{rm}]);"]
                if u == 0 and op_hi == 0 and opcode == 0x1E:  # FMAX.4S
                    return [f"ctx->v[{rd}] = va64_simd_fmax_f32(ctx->v[{rn}], ctx->v[{rm}]);"]
                if u == 0 and op_hi == 1 and opcode == 0x1E:  # FMIN.4S
                    return [f"ctx->v[{rd}] = va64_simd_fmin_f32(ctx->v[{rn}], ctx->v[{rm}]);"]
                if u == 0 and op_hi == 0 and opcode == 0x1C:  # FCMEQ.4S
                    return [f"ctx->v[{rd}] = va64_simd_fcmeq_f32(ctx->v[{rn}], ctx->v[{rm}]);"]
                if u == 1 and op_hi == 0 and opcode == 0x1C:  # FCMGE.4S
                    return [f"ctx->v[{rd}] = va64_simd_fcmge_f32(ctx->v[{rn}], ctx->v[{rm}]);"]
                if u == 1 and op_hi == 1 and opcode == 0x1C:  # FCMGT.4S
                    return [f"ctx->v[{rd}] = va64_simd_fcmgt_f32(ctx->v[{rn}], ctx->v[{rm}]);"]
            # General 2S / 4S / 2D FP 3-same
            if u == 0 and op_hi == 0 and opcode == 0x1A:  # FADD
                return [f"{{ Va64Vec128 _a = ctx->v[{rn}], _b = ctx->v[{rm}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{fld}[_i] = _a.{fld}[_i] + _b.{fld}[_i];{clr} }}"]
            if u == 0 and op_hi == 1 and opcode == 0x1A:  # FSUB
                return [f"{{ Va64Vec128 _a = ctx->v[{rn}], _b = ctx->v[{rm}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{fld}[_i] = _a.{fld}[_i] - _b.{fld}[_i];{clr} }}"]
            if u == 1 and op_hi == 0 and opcode == 0x1B:  # FMUL
                return [f"{{ Va64Vec128 _a = ctx->v[{rn}], _b = ctx->v[{rm}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{fld}[_i] = _a.{fld}[_i] * _b.{fld}[_i];{clr} }}"]
            if u == 1 and op_hi == 0 and opcode == 0x1F:  # FDIV
                return [f"{{ Va64Vec128 _a = ctx->v[{rn}], _b = ctx->v[{rm}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{fld}[_i] = _a.{fld}[_i] / _b.{fld}[_i];{clr} }}"]
            if u == 0 and op_hi == 0 and opcode == 0x19:  # FMLA
                return [f"{{ Va64Vec128 _a = ctx->v[{rn}], _b = ctx->v[{rm}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{fld}[_i] += _a.{fld}[_i] * _b.{fld}[_i];{clr} }}"]
            if u == 0 and op_hi == 1 and opcode == 0x19:  # FMLS
                return [f"{{ Va64Vec128 _a = ctx->v[{rn}], _b = ctx->v[{rm}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{fld}[_i] -= _a.{fld}[_i] * _b.{fld}[_i];{clr} }}"]
            if u == 0 and opcode == 0x1E:  # FMAX (op_hi=0) / FMIN (op_hi=1)
                cmp = ">" if op_hi == 0 else "<"
                return [f"{{ Va64Vec128 _a = ctx->v[{rn}], _b = ctx->v[{rm}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{fld}[_i] = (_a.{fld}[_i] {cmp} _b.{fld}[_i]) ? _a.{fld}[_i] : _b.{fld}[_i];{clr} }}"]
            if u == 0 and opcode == 0x18:  # FMAXNM (op_hi=0) / FMINNM (op_hi=1)
                fn = ("fmax" if op_hi == 0 else "fmin") + ("" if is_f64 else "f")
                return [f"{{ Va64Vec128 _a = ctx->v[{rn}], _b = ctx->v[{rm}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{fld}[_i] = {fn}(_a.{fld}[_i], _b.{fld}[_i]);{clr} }}"]
            if u == 0 and op_hi == 0 and opcode == 0x1C:  # FCMEQ
                return [f"{{ Va64Vec128 _a = ctx->v[{rn}], _b = ctx->v[{rm}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{ufld}[_i] = (_a.{fld}[_i] == _b.{fld}[_i]) ? {ones} : 0u;{clr} }}"]
            if u == 1 and opcode == 0x1C:  # FCMGE (op_hi=0) / FCMGT (op_hi=1)
                cmp = ">=" if op_hi == 0 else ">"
                return [f"{{ Va64Vec128 _a = ctx->v[{rn}], _b = ctx->v[{rm}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{ufld}[_i] = (_a.{fld}[_i] {cmp} _b.{fld}[_i]) ? {ones} : 0u;{clr} }}"]
            if u == 1 and opcode == 0x1D:  # FACGE (op_hi=0) / FACGT (op_hi=1)
                cmp = ">=" if op_hi == 0 else ">"
                fn = "fabs" if is_f64 else "fabsf"
                return [f"{{ Va64Vec128 _a = ctx->v[{rn}], _b = ctx->v[{rm}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{ufld}[_i] = ({fn}(_a.{fld}[_i]) {cmp} {fn}(_b.{fld}[_i])) ? {ones} : 0u;{clr} }}"]
            if u == 1 and op_hi == 0 and opcode == 0x1A:  # FADDP (2S/2D)
                return [f"{{ Va64Vec128 _a = ctx->v[{rn}], _b = ctx->v[{rm}]; ctx->v[{rd}].{fld}[0] = _a.{fld}[0] + _a.{fld}[1]; ctx->v[{rd}].{fld}[1] = _b.{fld}[0] + _b.{fld}[1];{clr} }}"]

        # 9c. Integer 3-same (size in 0..3)
        if not (size == 3 and not q):
            esize = 8 << size
            lanes = (128 if q else 64) // esize
            ufld = {8: "u8", 16: "u16", 32: "u32", 64: "u64"}[esize]
            sfld = {8: "s8", 16: "s16", 32: "s32", 64: "s64"}[esize]
            utype = {8: "uint8_t", 16: "uint16_t", 32: "uint32_t", 64: "uint64_t"}[esize]
            ones = {8: "0xFFu", 16: "0xFFFFu", 32: "0xFFFFFFFFu", 64: "0xFFFFFFFFFFFFFFFFull"}[esize]
            clr = "" if q else f" ctx->v[{rd}].u64[1] = 0ull;"
            if opcode == 0x10:  # ADD (u=0) / SUB (u=1)
                if q:
                    fn = f"va64_simd_{'sub' if u else 'add'}_{ufld}"
                    return [f"ctx->v[{rd}] = {fn}(ctx->v[{rn}], ctx->v[{rm}]);"]
                op_c = "-" if u else "+"
                return [f"{{ Va64Vec128 _a = ctx->v[{rn}], _b = ctx->v[{rm}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{ufld}[_i] = ({utype})(_a.{ufld}[_i] {op_c} _b.{ufld}[_i]);{clr} }}"]
            if opcode == 0x13 and size < 3:  # MUL (u=0) / PMUL (u=1)
                if u == 0:
                    if q:
                        return [f"ctx->v[{rd}] = va64_simd_mul_{ufld}(ctx->v[{rn}], ctx->v[{rm}]);"]
                    return [f"{{ Va64Vec128 _a = ctx->v[{rn}], _b = ctx->v[{rm}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{ufld}[_i] = ({utype})(_a.{ufld}[_i] * _b.{ufld}[_i]);{clr} }}"]
            if opcode == 0x12 and size < 3:  # MLA (u=0) / MLS (u=1)
                op_c = "-" if u else "+"
                return [f"{{ Va64Vec128 _a = ctx->v[{rn}], _b = ctx->v[{rm}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{ufld}[_i] = ({utype})(ctx->v[{rd}].{ufld}[_i] {op_c} _a.{ufld}[_i] * _b.{ufld}[_i]);{clr} }}"]
            if opcode == 0x11:  # CMTST (u=0) / CMEQ (u=1)
                if u == 1 and q and size < 3:
                    return [f"ctx->v[{rd}] = va64_simd_cmeq_{ufld}(ctx->v[{rn}], ctx->v[{rm}]);"]
                cond_e = f"((_a.{ufld}[_i] & _b.{ufld}[_i]) != 0u)" if u == 0 else f"(_a.{ufld}[_i] == _b.{ufld}[_i])"
                return [f"{{ Va64Vec128 _a = ctx->v[{rn}], _b = ctx->v[{rm}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{ufld}[_i] = {cond_e} ? {ones} : 0u;{clr} }}"]
            if opcode in (0x06, 0x07):  # CMGT(6)/CMGE(7) signed(u=0) / CMHI(6)/CMHS(7) unsigned(u=1)
                if q and size < 3:
                    if u == 0:
                        fn = f"va64_simd_{'cmgt' if opcode == 0x06 else 'cmge'}_{sfld}"
                    else:
                        fn = f"va64_simd_{'cmhi' if opcode == 0x06 else 'cmhs'}_{ufld}"
                    return [f"ctx->v[{rd}] = {fn}(ctx->v[{rn}], ctx->v[{rm}]);"]
                f = sfld if u == 0 else ufld
                cmp = ">" if opcode == 0x06 else ">="
                return [f"{{ Va64Vec128 _a = ctx->v[{rn}], _b = ctx->v[{rm}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{ufld}[_i] = (_a.{f}[_i] {cmp} _b.{f}[_i]) ? {ones} : 0u;{clr} }}"]
            if opcode in (0x0C, 0x0D) and size < 3:  # SMAX/UMAX (0xC), SMIN/UMIN (0xD)
                if q:
                    if u == 0:
                        fn = f"va64_simd_{'smax' if opcode == 0x0C else 'smin'}_{sfld}"
                    else:
                        fn = f"va64_simd_{'umax' if opcode == 0x0C else 'umin'}_{ufld}"
                    return [f"ctx->v[{rd}] = {fn}(ctx->v[{rn}], ctx->v[{rm}]);"]
                f = sfld if u == 0 else ufld
                cmp = ">" if opcode == 0x0C else "<"
                return [f"{{ Va64Vec128 _a = ctx->v[{rn}], _b = ctx->v[{rm}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{f}[_i] = (_a.{f}[_i] {cmp} _b.{f}[_i]) ? _a.{f}[_i] : _b.{f}[_i];{clr} }}"]
            if opcode == 0x08:  # SSHL (u=0) / USHL (u=1)
                if u == 0:
                    return [f"{{ Va64Vec128 _a = ctx->v[{rn}], _b = ctx->v[{rm}]; for (int _i = 0; _i < {lanes}; ++_i) {{ int _sh = (int8_t)_b.{ufld}[_i]; ctx->v[{rd}].{ufld}[_i] = (_sh >= 0) ? ((_sh < {esize}) ? ({utype})(_a.{ufld}[_i] << _sh) : ({utype})0u) : ((-_sh < {esize}) ? ({utype})(_a.{sfld}[_i] >> (-_sh)) : ((_a.{sfld}[_i] < 0) ? ({utype})~0ull : ({utype})0u)); }}{clr} }}"]
                return [f"{{ Va64Vec128 _a = ctx->v[{rn}], _b = ctx->v[{rm}]; for (int _i = 0; _i < {lanes}; ++_i) {{ int _sh = (int8_t)_b.{ufld}[_i]; ctx->v[{rd}].{ufld}[_i] = (_sh >= 0) ? ((_sh < {esize}) ? ({utype})(_a.{ufld}[_i] << _sh) : ({utype})0u) : ((-_sh < {esize}) ? ({utype})(_a.{ufld}[_i] >> (-_sh)) : ({utype})0u); }}{clr} }}"]
            if opcode == 0x17 and u == 0:  # ADDP
                half = lanes // 2
                return [f"{{ Va64Vec128 _a = ctx->v[{rn}], _b = ctx->v[{rm}]; for (int _i = 0; _i < {half}; ++_i) {{ ctx->v[{rd}].{ufld}[_i] = ({utype})(_a.{ufld}[2*_i] + _a.{ufld}[2*_i+1]); ctx->v[{rd}].{ufld}[{half}+_i] = ({utype})(_b.{ufld}[2*_i] + _b.{ufld}[2*_i+1]); }}{clr} }}"]

    # 10. Vector 2-Reg Misc (FABS, FNEG, FSQRT, SCVTF, UCVTF, FCVTZS, FCVTZU, NOT, CNT, NEG, ABS, REV, XTN, FRECPE, FRSQRTE, CM*0)
    if (insn & 0x9F3E0C00) == 0x0E200800:
        q = (insn >> 30) & 1
        u = (insn >> 29) & 1
        size = (insn >> 22) & 3
        opcode = (insn >> 12) & 0x1F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        clr = "" if q else f" ctx->v[{rd}].u64[1] = 0ull;"
        # Byte-level / bitwise
        if opcode == 0x05 and size == 0:
            if u == 0:  # CNT
                if q:
                    return [f"ctx->v[{rd}] = va64_simd_cnt(ctx->v[{rn}]);"]
                return [f"ctx->v[{rd}] = va64_simd_cnt(ctx->v[{rn}]); ctx->v[{rd}].u64[1] = 0ull;"]
            else:  # NOT / MVN
                return [f"ctx->v[{rd}].u64[0] = ~ctx->v[{rn}].u64[0]; " + (f"ctx->v[{rd}].u64[1] = ~ctx->v[{rn}].u64[1];" if q else f"ctx->v[{rd}].u64[1] = 0ull;")]
        # Floating-point 2-reg misc (sz = size & 1, op_hi = size >> 1)
        sz = size & 1
        op_hi = (size >> 1) & 1
        is_f64 = (sz == 1)
        if not (is_f64 and not q):
            lanes = 2 if is_f64 else (4 if q else 2)
            fld = "f64" if is_f64 else "f32"
            sfld = "s64" if is_f64 else "s32"
            ufld = "u64" if is_f64 else "u32"
            ftype = "double" if is_f64 else "float"
            ones = "0xFFFFFFFFFFFFFFFFull" if is_f64 else "0xFFFFFFFFu"
            if opcode == 0x0F and u == 0 and op_hi == 1:  # FABS
                if q and not is_f64:
                    return [f"ctx->v[{rd}] = va64_simd_fabs_f32(ctx->v[{rn}]);"]
                fn = "fabs" if is_f64 else "fabsf"
                return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{fld}[_i] = {fn}(_s.{fld}[_i]);{clr} }}"]
            if opcode == 0x0F and u == 1 and op_hi == 1:  # FNEG
                if q and not is_f64:
                    return [f"ctx->v[{rd}] = va64_simd_fneg_f32(ctx->v[{rn}]);"]
                return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{fld}[_i] = -_s.{fld}[_i];{clr} }}"]
            if opcode == 0x1F and u == 1 and op_hi == 1:  # FSQRT
                fn = "sqrt" if is_f64 else "sqrtf"
                return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{fld}[_i] = {fn}(_s.{fld}[_i]);{clr} }}"]
            if opcode == 0x1D and op_hi == 0:  # SCVTF (u=0) / UCVTF (u=1)
                if q and not is_f64:
                    return [f"ctx->v[{rd}] = va64_simd_{'ucvtf' if u else 'scvtf'}_f32(ctx->v[{rn}]);"]
                srcf = sfld if u == 0 else ufld
                return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{fld}[_i] = ({ftype})_s.{srcf}[_i];{clr} }}"]
            if opcode == 0x1B and op_hi == 1:  # FCVTZS (u=0) / FCVTZU (u=1)
                if q and not is_f64:
                    return [f"ctx->v[{rd}] = va64_simd_{'fcvtzu' if u else 'fcvtzs'}_f32(ctx->v[{rn}]);"]
                dstf = sfld if u == 0 else ufld
                cfn = f"va64_fcvt_{dstf}_{fld}"
                return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{dstf}[_i] = {cfn}(_s.{fld}[_i]);{clr} }}"]
            if opcode == 0x1A and op_hi == 0:  # FCVTNS (u=0) / FCVTNU (u=1)
                dstf = sfld if u == 0 else ufld
                rfn = "rint" if is_f64 else "rintf"
                cfn = f"va64_fcvt_{dstf}_{fld}"
                return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{dstf}[_i] = {cfn}({rfn}(_s.{fld}[_i]));{clr} }}"]
            if opcode == 0x1D and op_hi == 1:  # FRECPE (u=0) / FRSQRTE (u=1)
                expr = (f"(1.0 / _s.{fld}[_i])" if is_f64 else f"(1.0f / _s.{fld}[_i])") if u == 0 else (f"(1.0 / sqrt(_s.{fld}[_i]))" if is_f64 else f"(1.0f / sqrtf(_s.{fld}[_i]))")
                return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{fld}[_i] = {expr};{clr} }}"]
            if opcode in (0x0C, 0x0D, 0x0E) and op_hi == 1:  # FCMGT0/FCMGE0/FCMEQ0/FCMLE0/FCMLT0
                if opcode == 0x0C:
                    cmp = ">=" if u else ">"
                elif opcode == 0x0D:
                    cmp = "<=" if u else "=="
                else:
                    cmp = "<" if u == 0 else None
                if cmp:
                    return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{ufld}[_i] = (_s.{fld}[_i] {cmp} 0.0{'f' if not is_f64 else ''}) ? {ones} : 0u;{clr} }}"]
        # Integer 2-reg misc
        if not (size == 3 and not q):
            esize = 8 << size
            lanes = (128 if q else 64) // esize
            ufld = {8: "u8", 16: "u16", 32: "u32", 64: "u64"}[esize]
            sfld = {8: "s8", 16: "s16", 32: "s32", 64: "s64"}[esize]
            utype = {8: "uint8_t", 16: "uint16_t", 32: "uint32_t", 64: "uint64_t"}[esize]
            ones = {8: "0xFFu", 16: "0xFFFFu", 32: "0xFFFFFFFFu", 64: "0xFFFFFFFFFFFFFFFFull"}[esize]
            if opcode == 0x0B:  # ABS (u=0) / NEG (u=1)
                if q and size < 3:
                    return [f"ctx->v[{rd}] = va64_simd_{'neg' if u else 'abs'}_{sfld}(ctx->v[{rn}]);"]
                if u == 0:
                    return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{ufld}[_i] = (_s.{sfld}[_i] < 0) ? ({utype})(0u - _s.{ufld}[_i]) : _s.{ufld}[_i];{clr} }}"]
                return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{ufld}[_i] = ({utype})(0u - _s.{ufld}[_i]);{clr} }}"]
            if opcode in (0x08, 0x09, 0x0A):  # CMGT0/CMGE0/CMEQ0/CMLE0/CMLT0
                if opcode == 0x08:
                    cmp = ">=" if u else ">"
                elif opcode == 0x09:
                    cmp = "<=" if u else "=="
                else:
                    cmp = "<" if u == 0 else None
                if cmp:
                    return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{ufld}[_i] = (_s.{sfld}[_i] {cmp} 0) ? {ones} : 0u;{clr} }}"]
            if opcode == 0x12 and u == 0 and size < 3:  # XTN / XTN2
                wfld = {8: "u16", 16: "u32", 32: "u64"}[esize]
                utype = {8: "uint8_t", 16: "uint16_t", 32: "uint32_t"}[esize]
                nlanes = 64 // esize
                base_i = nlanes if q else 0
                return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _i = 0; _i < {nlanes}; ++_i) ctx->v[{rd}].{ufld}[{base_i} + _i] = ({utype})_s.{wfld}[_i];" + ("" if q else f" ctx->v[{rd}].u64[1] = 0ull;") + " }"]
            if opcode == 0x00 and size < 3:  # REV64 (u=0) / REV32 (u=1, size<2)
                if u == 0:
                    per = 64 // esize
                    return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _g = 0; _g < {lanes}; _g += {per}) for (int _i = 0; _i < {per}; ++_i) ctx->v[{rd}].{ufld}[_g + _i] = _s.{ufld}[_g + {per - 1} - _i];{clr} }}"]

    # 11. Vector TBL / TBX (1 or 2 table regs)
    if (insn & 0xBF209C00) == 0x0E000000:
        q = (insn >> 30) & 1
        rm = (insn >> 16) & 0x1F
        len_r = (insn >> 13) & 3  # 0=1 reg, 1=2 regs
        op = (insn >> 12) & 1     # 0=TBL, 1=TBX
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if op == 0 and len_r == 0:
            return [f"ctx->v[{rd}] = va64_simd_tbl1(ctx->v[{rn}], ctx->v[{rm}]);" + ("" if q else f" ctx->v[{rd}].u64[1] = 0ull;")]
        if op == 0 and len_r == 1:
            return [f"ctx->v[{rd}] = va64_simd_tbl2(ctx->v[{rn}], ctx->v[{(rn + 1) & 31}], ctx->v[{rm}]);" + ("" if q else f" ctx->v[{rd}].u64[1] = 0ull;")]

    # 12. Vector Across-Lanes: ADDV / FMAXV / FMINV
    if (insn & 0x9F3E0C00) == 0x0E300800:
        q = (insn >> 30) & 1
        u = (insn >> 29) & 1
        size = (insn >> 22) & 3
        opcode = (insn >> 12) & 0x1F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if opcode == 0x1B and u == 0 and size < 3:  # ADDV
            esize = 8 << size
            lanes = (128 if q else 64) // esize
            ufld = {8: "u8", 16: "u16", 32: "u32"}[esize]
            return [f"{{ uint32_t _sum = 0u; for (int _i = 0; _i < {lanes}; ++_i) _sum += ctx->v[{rn}].{ufld}[_i]; ctx->v[{rd}].u64[0] = 0ull; ctx->v[{rd}].u64[1] = 0ull; ctx->v[{rd}].{ufld}[0] = _sum; }}"]
        if opcode == 0x0F and q == 1 and size == 2:  # FMAXV.4S (u=0) / FMINV.4S (u=1)
            fn = "va64_simd_fmaxv_f32" if u == 0 else "va64_simd_fminv_f32"
            return [f"ctx->v[{rd}].u64[0] = 0ull; ctx->v[{rd}].u64[1] = 0ull; ctx->v[{rd}].f32[0] = {fn}(ctx->v[{rn}]);"]

    return None


def lift_insn(va: int, insn: int, fn_start: int, fn_end: int,
              known_funcs: Dict[int, str], labels: Set[int],
              emit_ic: bool = False) -> Tuple[List[str], bool]:
    """Decode one 32-bit little-endian AArch64 instruction into C11 lines.
    Returns (lines, supported)."""

    def branch_target(target_va: int) -> str:
        if fn_start <= target_va < fn_end:
            labels.add(target_va)
            return f"goto L_{target_va:016x};"
        if target_va in known_funcs:
            return f"{known_funcs[target_va]}(ctx); return;"
        if target_va < 0x100000000:
            return f"va64_b32(ctx, 0x{target_va:x}u); return;"
        return f"va64_b64(ctx, 0x{target_va:016x}ull); return;"

    def call_target(target_va: int) -> str:
        ret_va = va + 4
        if target_va in known_funcs:
            return f"ctx->x[30] = 0x{ret_va:016x}ull; {known_funcs[target_va]}(ctx);"
        if emit_ic:
            return f"{{ static Va64CallSiteIc _ic = {{ 0ull, NULL, 0u }}; va64_call_ic(ctx, &_ic, 0x{target_va:016x}ull, 0x{ret_va:016x}ull); }}"
        if target_va < 0x100000000 and ret_va < 0x100000000:
            return f"va64_bl32(ctx, 0x{target_va:x}u, 0x{ret_va:x}u);"
        return f"va64_bl64(ctx, 0x{target_va:016x}ull, 0x{ret_va:016x}ull);"

    # System: NOP / HINT / Barriers / CLREX / MRS TPIDR_EL0 / BRK
    if insn == 0xD503201F or (insn & 0xFFFFF01F) == 0xD503201F:
        return ["/* nop/hint */"], True
    if (insn & 0xFFFFF0FF) == 0xD503305F:  # CLREX
        return ["ctx->excl_size = 0u;"], True
    if (insn & 0xFFFFF000) == 0xD5033000:  # DSB / DMB / ISB
        return ["__sync_synchronize();"], True
    if (insn & 0xFFFFFFE0) == 0xD53BD040:  # MRS Xt, TPIDR_EL0
        rt = insn & 0x1F
        return [r_write(rt, "ctx->tpidr_el0", False, 1)], True
    if (insn & 0xFFFFFFE0) == 0xD53BE040:  # MRS Xt, CNTVCT_EL0 (monotonic counter)
        rt = insn & 0x1F
        return [r_write(rt, "va64_cntvct()", False, 1)], True
    if (insn & 0xFFE0001F) == 0xD4200000:  # BRK #imm
        return ["return; /* brk trap */"], True

    # RET (Rn)
    if (insn & 0xFFFFFC1F) == 0xD65F0000:
        rn = (insn >> 5) & 0x1F
        return [f"ctx->pc = {r_read(rn, False, 1)}; return;"], True

    # BR / BLR
    if (insn & 0xFFFFFC1F) == 0xD61F0000:
        rn = (insn >> 5) & 0x1F
        return [f"ctx->pc = {r_read(rn, False, 1)}; va64_b64(ctx, ctx->pc); return;"], True
    if (insn & 0xFFFFFC1F) == 0xD63F0000:
        rn = (insn >> 5) & 0x1F
        if emit_ic:
            return [f"{{ static Va64CallSiteIc _ic = {{ 0ull, NULL, 0u }}; va64_call_ic(ctx, &_ic, {r_read(rn, False, 1)}, 0x{va + 4:016x}ull); }}"], True
        return [f"va64_blr(ctx, {r_read(rn, False, 1)}, 0x{va + 4:016x}ull);"], True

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

    # ADD / ADDS / SUB / SUBS (immediate; bit 23 == 0 excludes MTE ADDG/SUBG)
    if (insn & 0x1F800000) == 0x11000000:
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
        if opc == 2:  # UBFM (LSL / LSR / UBFX / UBFIZ)
            if imms + 1 == immr:
                sh = reg_bits - immr
                return [r_write(rd, f"({src} << {sh}u)", False, sf)], True
            if imms == reg_bits - 1:
                return [r_write(rd, f"({src} >> {immr}u)", False, sf)], True
            if imms >= immr:
                w = imms - immr + 1
                return [r_write(rd, f"va64_ubfx64((uint64_t){src}, {immr}u, {w}u)", False, sf)], True
            lsb = (reg_bits - immr) & (reg_bits - 1)
            w = imms + 1
            return [r_write(rd, f"(va64_ubfx64((uint64_t){src}, 0u, {w}u) << {lsb}u)", False, sf)], True
        if opc == 0:  # SBFM (ASR / SBFX / SBFIZ / SXTB/H/W)
            if imms == reg_bits - 1:
                st = "int64_t" if sf else "int32_t"
                return [r_write(rd, f"(({st}){src} >> {immr}u)", False, sf)], True
            if imms >= immr:
                w = imms - immr + 1
                return [r_write(rd, f"va64_sbfx64((uint64_t){src}, {immr}u, {w}u)", False, sf)], True
            lsb = (reg_bits - immr) & (reg_bits - 1)
            w = imms + 1
            return [r_write(rd, f"(va64_sbfx64((uint64_t){src}, 0u, {w}u) << {lsb}u)", False, sf)], True
        if opc == 1:  # BFM (BFI / BFXIL)
            dst = r_read(rd, False, sf)
            if imms < immr:
                lsb = (reg_bits - immr) & (reg_bits - 1)
                w = imms + 1
                return [r_write(rd, f"va64_bfi64((uint64_t){dst}, (uint64_t){src}, {lsb}u, {w}u)", False, sf)], True
            w = imms - immr + 1
            return [r_write(rd, f"va64_bfi64((uint64_t){dst}, va64_ubfx64((uint64_t){src}, {immr}u, {w}u), 0u, {w}u)", False, sf)], True

    # EXTR (Extract / ROR immediate)
    if (insn & 0x1F800000) == 0x13800000:
        sf = (insn >> 31) & 1
        rm = (insn >> 16) & 0x1F
        imms = (insn >> 10) & 0x3F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if sf:
            return [r_write(rd, f"va64_extr64({r_read(rn, False, 1)}, {r_read(rm, False, 1)}, {imms}u)", False, 1)], True
        s = imms & 31
        if s == 0:
            return [r_write(rd, r_read(rm, False, 0), False, 0)], True
        return [r_write(rd, f"(({r_read(rm, False, 0)} >> {s}u) | ({r_read(rn, False, 0)} << {32 - s}u))", False, 0)], True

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

    # ADD / ADDS / SUB / SUBS (extended register)
    if (insn & 0x1FE00000) == 0x0B200000:
        sf = (insn >> 31) & 1
        sub = (insn >> 30) & 1
        setflags = (insn >> 29) & 1
        rm = (insn >> 16) & 0x1F
        option = (insn >> 13) & 7
        imm3 = (insn >> 10) & 7
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if imm3 <= 4:
            lhs = r_read(rn, True, sf)
            rhs = apply_extend(rm, option, imm3, sf)
            if setflags:
                fn = ("va64_subs64" if sub else "va64_adds64") if sf else ("va64_subs32" if sub else "va64_adds32")
                return [r_write(rd, f"{fn}({lhs}, {rhs}, &ctx->nzcv)", False, sf)], True
            op = "-" if sub else "+"
            return [r_write(rd, f"({lhs} {op} {rhs})", True, sf)], True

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

    # ADC / ADCS / SBC / SBCS
    if (insn & 0x1FE0FC00) == 0x1A000000:
        sf = (insn >> 31) & 1
        sub = (insn >> 30) & 1
        setflags = (insn >> 29) & 1
        rm = (insn >> 16) & 0x1F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        a = r_read(rn, False, sf)
        b = r_read(rm, False, sf)
        c = "((ctx->nzcv & VA64_FLAG_C) ? 1u : 0u)"
        if not setflags:
            expr = f"({a} - {b} - (1u - {c}))" if sub else f"({a} + {b} + {c})"
            return [r_write(rd, expr, False, sf)], True
        fn = ("va64_sbcs64" if sub else "va64_adcs64") if sf else ("va64_sbcs32" if sub else "va64_adcs32")
        return [r_write(rd, f"{fn}({a}, {b}, &ctx->nzcv)", False, sf)], True

    # Conditional compare: CCMP / CCMN (register & immediate)
    if (insn & 0x1FE00410) == 0x1A400000:
        sf = (insn >> 31) & 1
        sub = (insn >> 30) & 1
        is_imm = (insn >> 11) & 1
        rm_imm5 = (insn >> 16) & 0x1F
        cond = (insn >> 12) & 0xF
        rn = (insn >> 5) & 0x1F
        nzcv_imm = (insn & 0xF) << 28
        lhs = r_read(rn, False, sf)
        rhs = (f"{rm_imm5}ull" if sf else f"{rm_imm5}u") if is_imm else r_read(rm_imm5, False, sf)
        fn = ("va64_subs64" if sub else "va64_adds64") if sf else ("va64_subs32" if sub else "va64_adds32")
        return [f"if (va64_cond_holds(ctx->nzcv, {cond}u)) {{ (void){fn}({lhs}, {rhs}, &ctx->nzcv); }} else {{ ctx->nzcv = 0x{nzcv_imm:08x}u; }}"], True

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
        if op2 == 2:
            return [r_write(rd, f"(({b}) ? (({a}) / ({b})) : 0u)", False, sf)], True
        if op2 == 3:
            fn = "va64_sdiv64" if sf else "va64_sdiv32"
            return [r_write(rd, f"{fn}({a}, {b})", False, sf)], True
        if op2 == 8:
            return [r_write(rd, f"(({a}) << (({b}) & {mask}u))", False, sf)], True
        if op2 == 9:
            return [r_write(rd, f"(({a}) >> (({b}) & {mask}u))", False, sf)], True
        if op2 == 10:
            st = "int64_t" if sf else "int32_t"
            return [r_write(rd, f"(({st})({a}) >> (({b}) & {mask}u))", False, sf)], True
        if op2 == 11:
            if sf:
                return [r_write(rd, f"va64_ror64({a}, (uint32_t)({b}))", False, 1)], True
            return [r_write(rd, f"((({a}) >> (({b}) & 31u)) | (({a}) << ((32u - (({b}) & 31u)) & 31u)))", False, 0)], True

    # Data-processing 1-source: RBIT / REV16 / REV32 / REV / CLZ / CLS
    if (insn & 0x5FFF0000) == 0x5AC00000:
        sf = (insn >> 31) & 1
        op = (insn >> 10) & 0x3F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        a = r_read(rn, False, sf)
        if op == 0:
            return [r_write(rd, f"va64_rbit64({a})" if sf else f"va64_rbit32({a})", False, sf)], True
        if op == 1:  # REV16
            return [r_write(rd, f"va64_rev16_64((uint64_t){a})", False, sf)], True
        if op == 2:  # REV32 (32-bit REV or 64-bit REV32)
            return [r_write(rd, f"va64_rev32_64((uint64_t){a})", False, sf)], True
        if op == 3 and sf:
            return [r_write(rd, f"va64_rev64({a})", False, 1)], True
        if op == 4:
            return [r_write(rd, f"va64_clz64({a})" if sf else f"va64_clz32({a})", False, sf)], True
        if op == 5:  # CLS
            return [r_write(rd, f"va64_cls64({a})" if sf else f"va64_cls32({a})", False, sf)], True

    # Data-processing 3-source: MADD / MSUB / SMADDL / UMADDL / SMULH / UMULH
    if (insn & 0x1F000000) == 0x1B000000:
        sf = (insn >> 31) & 1
        op31 = (insn >> 21) & 7
        rm = (insn >> 16) & 0x1F
        o0 = (insn >> 15) & 1
        ra = (insn >> 10) & 0x1F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if op31 == 0:
            a = r_read(ra, False, sf)
            n = r_read(rn, False, sf)
            m = r_read(rm, False, sf)
            op = "-" if o0 else "+"
            return [r_write(rd, f"({a} {op} ({n} * {m}))", False, sf)], True
        if sf and op31 == 1:
            op = "-" if o0 else "+"
            return [r_write(rd, f"({r_read(ra, False, 1)} {op} (uint64_t)((int64_t)(int32_t){r_read(rn, False, 0)} * (int64_t)(int32_t){r_read(rm, False, 0)}))", False, 1)], True
        if sf and op31 == 5:
            op = "-" if o0 else "+"
            return [r_write(rd, f"({r_read(ra, False, 1)} {op} ((uint64_t){r_read(rn, False, 0)} * (uint64_t){r_read(rm, False, 0)}))", False, 1)], True
        if sf and op31 == 2:
            return [r_write(rd, f"(uint64_t)va64_smulh((int64_t){r_read(rn, False, 1)}, (int64_t){r_read(rm, False, 1)})", False, 1)], True
        if sf and op31 == 6:
            return [r_write(rd, f"va64_umulh({r_read(rn, False, 1)}, {r_read(rm, False, 1)})", False, 1)], True

    # Load/Store Exclusive & Acquire/Release (LDXR/STXR/LDAXR/STLXR/LDAR/STLR/LDXP/STXP)
    if (insn & 0x3F000000) == 0x08000000:
        size = (insn >> 30) & 3
        o2 = (insn >> 23) & 1
        is_load = (insn >> 22) & 1
        o1 = (insn >> 21) & 1
        rs = (insn >> 16) & 0x1F
        rt2 = (insn >> 10) & 0x1F
        rn = (insn >> 5) & 0x1F
        rt = insn & 0x1F
        ea = r_read(rn, True, 1)
        nbytes = 1 << size
        if o1 == 0:  # Single register: o2=0 -> LDXR/STXR/LDAXR/STLXR, o2=1 -> LDAR/STLR
            sf = 1 if size == 3 else 0
            if is_load:
                fn = "va64_mem_ldar" if o2 else "va64_mem_ldxr"
                return [r_write(rt, f"{fn}(ctx, {nbytes}u, {ea})", False, sf)], True
            else:
                val = r_read(rt, False, 1) if sf else f"(uint64_t){r_read(rt, False, 0)}"
                if o2:
                    return [f"va64_mem_stlr(ctx, {nbytes}u, {ea}, {val});"], True
                return [r_write(rs, f"va64_mem_stxr(ctx, {nbytes}u, {ea}, {val})", False, 0)], True
        elif o2 == 0 and size in (2, 3):  # Pair exclusive (LDXP/STXP/LDAXP/STLXP)
            sf = 1 if size == 3 else 0
            packed = rt | (rt2 << 8) | (sf << 16)
            if is_load:
                return [f"va64_mem_ldxp(ctx, 0x{packed:x}u, {ea});"], True
            return [r_write(rs, f"va64_mem_stxp(ctx, 0x{packed:x}u, {ea})", False, 0)], True

    # PC-relative Literal Load: LDR Wt/Xt/LDRSW/St/Dt/Qt, label
    if (insn & 0x3B000000) == 0x18000000:
        opc = (insn >> 30) & 3
        vbit = (insn >> 26) & 1
        imm19 = sign_extend((insn >> 5) & 0x7FFFF, 19) * 4
        rt = insn & 0x1F
        ea = f"0x{(va + imm19) & 0xFFFFFFFFFFFFFFFF:016x}ull"
        if not vbit:
            if opc == 0:
                return [r_write(rt, f"va64_mem_ld32(ctx, {ea})", False, 0)], True
            if opc == 1:
                return [r_write(rt, f"va64_mem_ld64(ctx, {ea})", False, 1)], True
            if opc == 2:
                return [r_write(rt, f"(uint64_t)va64_mem_lds32(ctx, {ea})", False, 1)], True
            return ["/* prfm literal */"], True
        else:
            if opc == 0:
                return [f"ctx->v[{rt}].u64[0] = (uint64_t)va64_mem_ld32(ctx, {ea}); ctx->v[{rt}].u64[1] = 0ull;"], True
            if opc == 1:
                return [f"ctx->v[{rt}].u64[0] = va64_mem_ld64(ctx, {ea}); ctx->v[{rt}].u64[1] = 0ull;"], True
            if opc == 2:
                return [f"va64_mem_ld128_v(ctx, {rt}u, {ea});"], True

    # Load/Store Pair (GPR & FP/SIMD): STP / LDP / STNP / LDNP / LDPSW
    if (insn & 0x3A000000) == 0x28000000:
        opc = (insn >> 30) & 3
        vbit = (insn >> 26) & 1
        mode = (insn >> 23) & 3  # 0=NP, 1=post, 2=signed-off, 3=pre
        is_load = (insn >> 22) & 1
        imm7 = sign_extend((insn >> 15) & 0x7F, 7)
        rt2 = (insn >> 10) & 0x1F
        rn = (insn >> 5) & 0x1F
        rt = insn & 0x1F
        base = r_read(rn, True, 1)
        if not vbit and (opc in (0, 2) or (opc == 1 and is_load)):
            scale = 8 if opc == 2 else 4
            off = imm7 * scale
            regs = rt | (rt2 << 8)
            if is_load:
                fn = "va64_mem_ldpsw" if opc == 1 else ("va64_mem_ldp64" if opc == 2 else "va64_mem_ldp32")
            else:
                fn = "va64_mem_stp64" if opc == 2 else "va64_mem_stp32"
            if mode in (0, 2):
                addr_e = base if off == 0 else f"({base} + (int64_t){off})"
                return [f"{fn}(ctx, 0x{regs:x}u, {addr_e});"], True
            addr_e = f"({base} + (int64_t){off})" if mode == 3 else base
            wb = r_write(rn, "_ea", True, 1) if mode == 3 else r_write(rn, f"(_ea + (int64_t){off})", True, 1)
            return [f"{{ uint64_t _ea = {addr_e}; {fn}(ctx, 0x{regs:x}u, _ea); {wb} }}"], True
        elif vbit and opc in (0, 1, 2):
            scale = (4, 8, 16)[opc]
            off = imm7 * scale
            packed = rt | (rt2 << 8) | (opc << 16)
            fn = "va64_mem_ldp_v" if is_load else "va64_mem_stp_v"
            if mode in (0, 2):
                addr_e = base if off == 0 else f"({base} + (int64_t){off})"
                return [f"{fn}(ctx, 0x{packed:x}u, {addr_e});"], True
            addr_e = f"({base} + (int64_t){off})" if mode == 3 else base
            wb = r_write(rn, "_ea", True, 1) if mode == 3 else r_write(rn, f"(_ea + (int64_t){off})", True, 1)
            return [f"{{ uint64_t _ea = {addr_e}; {fn}(ctx, 0x{packed:x}u, _ea); {wb} }}"], True

    # Load/Store (unsigned immediate offset)
    if (insn & 0x3B000000) == 0x39000000:
        size = (insn >> 30) & 3
        vbit = (insn >> 26) & 1
        opc = (insn >> 22) & 3
        imm12 = (insn >> 10) & 0xFFF
        rn = (insn >> 5) & 0x1F
        rt = insn & 0x1F
        scale = 16 if (vbit and size == 0 and opc >= 2) else (1 << size)
        ea = f"({r_read(rn, True, 1)} + {imm12 * scale}ull)"
        stmt = emit_mem_op(size, vbit, opc, rt, ea)
        if stmt is not None:
            return [stmt], True

    # Load/Store (unscaled LDUR/STUR, post-index, pre-index, unprivileged)
    if (insn & 0x3B200000) == 0x38000000:
        size = (insn >> 30) & 3
        vbit = (insn >> 26) & 1
        opc = (insn >> 22) & 3
        imm9 = sign_extend((insn >> 12) & 0x1FF, 9)
        mode = (insn >> 10) & 3  # 0=unscaled, 1=post, 2=unpriv, 3=pre
        rn = (insn >> 5) & 0x1F
        rt = insn & 0x1F
        base = r_read(rn, True, 1)
        if mode in (0, 2):  # LDUR/STUR/LDTR/STTR
            ea = f"({base} + (int64_t){imm9})"
            stmt = emit_mem_op(size, vbit, opc, rt, ea)
            if stmt is not None:
                return [stmt], True
        else:  # post (1) or pre (3)
            addr_expr = f"({base} + (int64_t){imm9})" if mode == 3 else base
            stmt = emit_mem_op(size, vbit, opc, rt, "_ea")
            if stmt is not None:
                wb = r_write(rn, "_ea", True, 1) if mode == 3 else r_write(rn, f"(_ea + (int64_t){imm9})", True, 1)
                return [f"{{ uint64_t _ea = {addr_expr}; {stmt} {wb} }}"], True

    # Load/Store (register offset: [Xn, Xm/Wm, extend/shift])
    if (insn & 0x3B200C00) == 0x38200800:
        size = (insn >> 30) & 3
        vbit = (insn >> 26) & 1
        opc = (insn >> 22) & 3
        rm = (insn >> 16) & 0x1F
        option = (insn >> 13) & 7
        sbit = (insn >> 12) & 1
        rn = (insn >> 5) & 0x1F
        rt = insn & 0x1F
        scale_shift = (4 if (vbit and size == 0 and opc >= 2) else size) if sbit else 0
        idx_expr = apply_extend(rm, option, scale_shift, 1)
        ea = f"({r_read(rn, True, 1)} + {idx_expr})"
        stmt = emit_mem_op(size, vbit, opc, rt, ea)
        if stmt is not None:
            return [stmt], True

    # Scalar Floating-Point 3-source: FMADD / FMSUB / FNMADD / FNMSUB
    if (insn & 0x5F000000) == 0x1F000000:
        ftype = (insn >> 22) & 3
        o1 = (insn >> 21) & 1
        rm = (insn >> 16) & 0x1F
        o0 = (insn >> 15) & 1
        ra = (insn >> 10) & 0x1F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if ftype in (0, 1):
            lane = "f32[0]" if ftype == 0 else "f64[0]"
            vset = "va64_vset_f32" if ftype == 0 else "va64_vset_f64"
            a, n, m = f"ctx->v[{ra}].{lane}", f"ctx->v[{rn}].{lane}", f"ctx->v[{rm}].{lane}"
            if o1 == 0 and o0 == 0:
                rhs = f"({a} + ({n} * {m}))"
            elif o1 == 0 and o0 == 1:
                rhs = f"({a} - ({n} * {m}))"
            elif o1 == 1 and o0 == 0:
                rhs = f"(-{a} - ({n} * {m}))"
            else:
                rhs = f"(-{a} + ({n} * {m}))"
            return [f"{vset}(&ctx->v[{rd}], {rhs});"], True

    # Scalar Floating-Point 2-source: FMUL / FDIV / FADD / FSUB / FMAX / FMIN / FMAXNM / FMINNM
    if (insn & 0x5F200C00) == 0x1E200800:
        ftype = (insn >> 22) & 3
        rm = (insn >> 16) & 0x1F
        opcode = (insn >> 12) & 0xF
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if ftype in (0, 1):
            lane = "f32[0]" if ftype == 0 else "f64[0]"
            a = f"ctx->v[{rn}].{lane}"
            b = f"ctx->v[{rm}].{lane}"
            expr = None
            if opcode == 0:
                expr = f"(({a}) * ({b}))"
            elif opcode == 1:
                expr = f"(({a}) / ({b}))"
            elif opcode == 2:
                expr = f"(({a}) + ({b}))"
            elif opcode == 3:
                expr = f"(({a}) - ({b}))"
            elif opcode == 4:
                expr = f"((({a}) > ({b})) ? ({a}) : ({b}))"
            elif opcode == 5:
                expr = f"((({a}) < ({b})) ? ({a}) : ({b}))"
            elif opcode == 6:
                expr = f"{'fmaxf' if ftype == 0 else 'fmax'}({a}, {b})"
            elif opcode == 7:
                expr = f"{'fminf' if ftype == 0 else 'fmin'}({a}, {b})"
            elif opcode == 8:
                expr = f"(-(({a}) * ({b})))"
            if expr is not None:
                vset = "va64_vset_f32" if ftype == 0 else "va64_vset_f64"
                return [f"{vset}(&ctx->v[{rd}], {expr});"], True

    # Scalar Floating-Point FCMP / FCMPE
    if (insn & 0x5F203C07) == 0x1E202000:
        ftype = (insn >> 22) & 3
        rm = (insn >> 16) & 0x1F
        rn = (insn >> 5) & 0x1F
        is_zero = (insn >> 3) & 1
        if ftype in (0, 1):
            lane = "f32[0]" if ftype == 0 else "f64[0]"
            fn = "va64_fcmp_f32" if ftype == 0 else "va64_fcmp_f64"
            rhs = ("0.0f" if ftype == 0 else "0.0") if is_zero else f"ctx->v[{rm}].{lane}"
            return [f"ctx->nzcv = {fn}(ctx->v[{rn}].{lane}, {rhs});"], True

    # Scalar Floating-Point FCCMP / FCCMPE
    if (insn & 0x5F200C00) == 0x1E200400:
        ftype = (insn >> 22) & 3
        rm = (insn >> 16) & 0x1F
        cond = (insn >> 12) & 0xF
        rn = (insn >> 5) & 0x1F
        nzcv_imm = (insn & 0xF) << 28
        if ftype in (0, 1):
            lane = "f32[0]" if ftype == 0 else "f64[0]"
            fn = "va64_fcmp_f32" if ftype == 0 else "va64_fcmp_f64"
            return [f"ctx->nzcv = va64_cond_holds(ctx->nzcv, {cond}u) ? {fn}(ctx->v[{rn}].{lane}, ctx->v[{rm}].{lane}) : 0x{nzcv_imm:08x}u;"], True

    # Scalar Floating-Point FCSEL
    if (insn & 0x5F200C00) == 0x1E200C00:
        ftype = (insn >> 22) & 3
        rm = (insn >> 16) & 0x1F
        cond = (insn >> 12) & 0xF
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if ftype in (0, 1):
            lane = "f32[0]" if ftype == 0 else "f64[0]"
            vset = "va64_vset_f32" if ftype == 0 else "va64_vset_f64"
            return [f"{vset}(&ctx->v[{rd}], va64_cond_holds(ctx->nzcv, {cond}u) ? ctx->v[{rn}].{lane} : ctx->v[{rm}].{lane});"], True

    # Scalar Floating-Point FMOV (immediate)
    if (insn & 0x5F201FE0) == 0x1E201000:
        ftype = (insn >> 22) & 3
        imm8 = (insn >> 13) & 0xFF
        rd = insn & 0x1F
        if ftype in (0, 1):
            fv = decode_fp8_imm(imm8)
            if ftype == 0:
                return [f"va64_vset_f32(&ctx->v[{rd}], {fv!r}f);"], True
            return [f"va64_vset_f64(&ctx->v[{rd}], {fv!r});"], True

    # Scalar Floating-Point <-> Integer conversions & FMOV (GPR <-> FP)
    if (insn & 0x5F20FC00) == 0x1E200000:
        sf = (insn >> 31) & 1
        ftype = (insn >> 22) & 3
        rmode = (insn >> 19) & 3
        opcode = (insn >> 16) & 7
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if ftype in (0, 1):
            lane = "f32[0]" if ftype == 0 else "f64[0]"
            ft = "float" if ftype == 0 else "double"
            vset = "va64_vset_f32" if ftype == 0 else "va64_vset_f64"
            if rmode == 0 and opcode == 2:  # SCVTF
                st = "(int64_t)" if sf else "(int32_t)"
                return [f"{vset}(&ctx->v[{rd}], ({ft}){st}{r_read(rn, False, sf)});"], True
            if rmode == 0 and opcode == 3:  # UCVTF
                return [f"{vset}(&ctx->v[{rd}], ({ft}){r_read(rn, False, sf)});"], True
            if opcode in (0, 1, 4, 5):  # FCVT{N,P,M,Z,A}{S,U}
                is_u = (opcode & 1) == 1
                is_a = (opcode >= 4)
                src = f"ctx->v[{rn}].{lane}"
                if rmode == 3:  # Z (trunc)
                    conv = src
                elif rmode == 1:  # P (ceil)
                    conv = f"{'ceilf' if ftype == 0 else 'ceil'}({src})"
                elif rmode == 2:  # M (floor)
                    conv = f"{'floorf' if ftype == 0 else 'floor'}({src})"
                elif is_a:  # A (ties away from zero)
                    conv = f"{'roundf' if ftype == 0 else 'round'}({src})"
                else:  # N (ties to even)
                    conv = f"{'rintf' if ftype == 0 else 'rint'}({src})"
                dst_k = ("u" if is_u else "s") + ("64" if sf else "32")
                src_k = "f32" if ftype == 0 else "f64"
                cast = "(uint64_t)" if (sf and not is_u) else ("(uint32_t)" if (not sf and not is_u) else "")
                return [r_write(rd, f"{cast}va64_fcvt_{dst_k}_{src_k}({conv})", False, sf)], True
            if rmode == 0 and opcode == 6:  # FMOV FP -> GPR
                uf = "u32[0]" if ftype == 0 else "u64[0]"
                return [r_write(rd, f"ctx->v[{rn}].{uf}", False, sf)], True
            if rmode == 0 and opcode == 7:  # FMOV GPR -> FP
                if ftype == 0:
                    return [f"ctx->v[{rd}].u32[0] = {r_read(rn, False, sf)}; ctx->v[{rd}].u32[1] = 0u; ctx->v[{rd}].u64[1] = 0ull;"], True
                return [f"ctx->v[{rd}].u64[0] = {r_read(rn, False, sf)}; ctx->v[{rd}].u64[1] = 0ull;"], True
        elif ftype == 2 and sf == 1 and rmode == 1 and opcode in (6, 7):  # FMOV V.D[1] <-> X
            if opcode == 6:
                return [r_write(rd, f"ctx->v[{rn}].u64[1]", False, 1)], True
            return [f"ctx->v[{rd}].u64[1] = {r_read(rn, False, 1)};"], True

    # Scalar FP 1-source: FMOV / FABS / FNEG / FSQRT / FCVT / FRINT*
    if (insn & 0x5F207C00) == 0x1E204000:
        ftype = (insn >> 22) & 3
        opcode = (insn >> 15) & 0x3F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        if ftype in (0, 1):
            lane = "f32[0]" if ftype == 0 else "f64[0]"
            sfx = "f" if ftype == 0 else ""
            vset = "va64_vset_f32" if ftype == 0 else "va64_vset_f64"
            if opcode == 0:
                return [f"{vset}(&ctx->v[{rd}], ctx->v[{rn}].{lane});"], True
            if opcode == 1:
                return [f"{vset}(&ctx->v[{rd}], fabs{sfx}(ctx->v[{rn}].{lane}));"], True
            if opcode == 2:
                return [f"{vset}(&ctx->v[{rd}], -ctx->v[{rn}].{lane});"], True
            if opcode == 3:
                return [f"{vset}(&ctx->v[{rd}], sqrt{sfx}(ctx->v[{rn}].{lane}));"], True
            if opcode == 4:  # FCVT Sd, Dn
                return [f"va64_vset_f32(&ctx->v[{rd}], (float)ctx->v[{rn}].{lane});"], True
            if opcode == 5:  # FCVT Dd, Sn
                return [f"va64_vset_f64(&ctx->v[{rd}], (double)ctx->v[{rn}].{lane});"], True
            if opcode in (8, 14, 15):  # FRINTN/X/I
                return [f"{vset}(&ctx->v[{rd}], rint{sfx}(ctx->v[{rn}].{lane}));"], True
            if opcode == 12:  # FRINTA
                return [f"{vset}(&ctx->v[{rd}], round{sfx}(ctx->v[{rn}].{lane}));"], True
            if opcode == 9:  # FRINTP
                return [f"{vset}(&ctx->v[{rd}], ceil{sfx}(ctx->v[{rn}].{lane}));"], True
            if opcode == 10:  # FRINTM
                return [f"{vset}(&ctx->v[{rd}], floor{sfx}(ctx->v[{rn}].{lane}));"], True
            if opcode == 11:  # FRINTZ
                return [f"{vset}(&ctx->v[{rd}], trunc{sfx}(ctx->v[{rn}].{lane}));"], True

    # NEON / ASIMD
    simd_res = lift_simd(insn)
    if simd_res is not None:
        return simd_res, True

    return [f"/* TODO unsupported AArch64 insn 0x{insn:08x} at 0x{va:016x} */"], False


class ElfImage:
    """Lightweight read-only VA -> bytes view of an ELF64 AArch64 image (for jump tables & symbols)."""

    def __init__(self, blob: bytes, va_bias: int = 0):
        self.blob = blob
        self.va_bias = va_bias
        self.segments: List[Tuple[int, int, int]] = []  # (va_start, file_off, file_sz)
        if len(blob) >= 64 and blob[:4] == b"\x7fELF" and blob[4] == 2 and blob[5] == 1:
            e_phoff = struct.unpack_from("<Q", blob, 32)[0]
            e_phentsize, e_phnum = struct.unpack_from("<HH", blob, 54)
            for i in range(e_phnum):
                off = e_phoff + i * e_phentsize
                p_type, _p_flags, p_off, p_va, _p_pa, p_filesz, _p_memsz, _p_align = \
                    struct.unpack_from("<IIQQQQQQ", blob, off)
                if p_type == 1 and p_filesz > 0:
                    self.segments.append((p_va + va_bias, p_off, p_filesz))

    def read_bytes(self, va: int, size: int) -> Optional[bytes]:
        for seg_va, seg_off, seg_sz in self.segments:
            if seg_va <= va and (va + size) <= (seg_va + seg_sz):
                rel = va - seg_va
                return self.blob[seg_off + rel : seg_off + rel + size]
        return None


def _insn_reads_nzcv(insn: int) -> bool:
    if (insn & 0xFF000010) == 0x54000000:  # B.cond
        return True
    if (insn & 0x1FE00800) == 0x1A800000:  # CSEL/CSINC/CSINV/CSNEG
        return True
    if (insn & 0x1FE00410) == 0x1A400000:  # CCMP/CCMN
        return True
    if (insn & 0x1FE0FC00) == 0x1A000000:  # ADC/ADCS/SBC/SBCS
        return True
    if (insn & 0x5F200C00) in (0x1E200400, 0x1E200C00):  # FCCMP/FCSEL
        return True
    return False


def _insn_clobbers_nzcv_or_exits(insn: int) -> bool:
    if (insn & 0xFFFFFC1F) in (0xD65F0000, 0xD61F0000, 0xD63F0000):  # RET/BR/BLR
        return True
    if (insn & 0x7C000000) == 0x14000000:  # B/BL (BL clobbers flags; B handled separately)
        return ((insn >> 31) & 1) == 1
    if (insn & 0x1F800000) == 0x11000000 and ((insn >> 29) & 1):  # ADDS/SUBS imm
        return True
    if (insn & 0x1F200000) == 0x0B000000 and ((insn >> 29) & 1):  # ADDS/SUBS shifted reg
        return True
    if (insn & 0x1FE00000) == 0x0B200000 and ((insn >> 29) & 1):  # ADDS/SUBS ext reg
        return True
    if (insn & 0x1F800000) == 0x12000000 and ((insn >> 29) & 3) == 3:  # ANDS imm
        return True
    if (insn & 0x1F000000) == 0x0A000000 and ((insn >> 29) & 3) == 3:  # ANDS/BICS reg
        return True
    if (insn & 0x5F203C07) == 0x1E202000:  # FCMP
        return True
    return False


def _flags_live_from(insns: List[int], start_idx: int, fn_start: int, depth: int = 0) -> bool:
    """Sound bounded forward check: True if PSTATE.NZCV might be read before overwrite/exit."""
    if depth > 2:
        return True
    n = len(insns)
    idx = start_idx
    for _ in range(10):
        if idx < 0 or idx >= n:
            return False
        ins = insns[idx]
        if _insn_reads_nzcv(ins):
            return True
        if _insn_clobbers_nzcv_or_exits(ins):
            return False
        # Unconditional B inside function: follow once
        if (ins & 0xFC000000) == 0x14000000:
            imm26 = sign_extend(ins & 0x03FFFFFF, 26)
            tgt = idx + imm26
            if 0 <= tgt < n:
                return _flags_live_from(insns, tgt, fn_start, depth + 1)
            return False  # Tail-call out of function does not preserve NZCV
        # CBZ/CBNZ/TBZ/TBNZ don't read NZCV, check both paths
        if (ins & 0x7E000000) in (0x34000000, 0x36000000):
            imm = sign_extend((ins >> 5) & (0x7FFFF if (ins & 0x7E000000) == 0x34000000 else 0x3FFF),
                              19 if (ins & 0x7E000000) == 0x34000000 else 14)
            tgt = idx + imm
            if _flags_live_from(insns, tgt, fn_start, depth + 1):
                return True
        idx += 1
    return True


def _is_branch_or_control(insn: int) -> bool:
    if (insn & 0xFFFFFC1F) in (0xD65F0000, 0xD61F0000, 0xD63F0000):  # RET/BR/BLR
        return True
    if (insn & 0xFFE0001F) == 0xD4200000:  # BRK
        return True
    if (insn & 0x7C000000) == 0x14000000:  # B/BL
        return True
    if (insn & 0xFF000010) == 0x54000000:  # B.cond
        return True
    if (insn & 0x7E000000) in (0x34000000, 0x36000000):  # CBZ/CBNZ/TBZ/TBNZ
        return True
    return False


def _decode_cmp_like(insn: int) -> Optional[Tuple[str, int, str, str, int]]:
    """If `insn` is a flag-setting ALU/FP compare (`SUBS`/`ADDS`/`ANDS` with any Rd,
    extended-register `SUBS`/`ADDS`, or `FCMP`/`FCMPE`), return `(kind, sf, lhs, rhs, rd)`."""
    rd = insn & 0x1F
    # SUBS/ADDS (immediate): CMP / CMN / counted-loop SUBS/ADDS
    if (insn & 0x1F800000) == 0x11000000 and ((insn >> 29) & 1):
        sf = (insn >> 31) & 1
        sub = (insn >> 30) & 1
        sh = (insn >> 22) & 3
        imm12 = (insn >> 10) & 0xFFF
        if sh == 1:
            imm12 <<= 12
        rn = (insn >> 5) & 0x1F
        lhs = r_read(rn, True, sf)
        rhs = f"0x{imm12:x}ull" if sf else f"0x{imm12:x}u"
        return ("cmp" if sub else "cmn", sf, lhs, rhs, rd)
    # SUBS/ADDS (shifted register)
    if (insn & 0x1F200000) == 0x0B000000 and ((insn >> 29) & 1):
        sf = (insn >> 31) & 1
        sub = (insn >> 30) & 1
        stype = (insn >> 22) & 3
        rm = (insn >> 16) & 0x1F
        imm6 = (insn >> 10) & 0x3F
        rn = (insn >> 5) & 0x1F
        lhs = r_read(rn, False, sf)
        rhs = apply_shift(r_read(rm, False, sf), stype, imm6, sf)
        return ("cmp" if sub else "cmn", sf, lhs, rhs, rd)
    # SUBS/ADDS (extended register): CMP / CMN extended
    if (insn & 0x1FE00000) == 0x0B200000 and ((insn >> 29) & 1):
        sf = (insn >> 31) & 1
        sub = (insn >> 30) & 1
        rm = (insn >> 16) & 0x1F
        option = (insn >> 13) & 7
        imm3 = (insn >> 10) & 7
        rn = (insn >> 5) & 0x1F
        lhs = r_read(rn, True, sf)
        rhs = apply_extend(rm, option, imm3, sf)
        return ("cmp" if sub else "cmn", sf, lhs, rhs, rd)
    # ANDS (immediate): TST / ANDS
    if (insn & 0x1F800000) == 0x12000000 and ((insn >> 29) & 3) == 3:
        sf = (insn >> 31) & 1
        N = (insn >> 22) & 1
        immr = (insn >> 16) & 0x3F
        imms = (insn >> 10) & 0x3F
        imm = decode_bitmask_imm(sf, N, immr, imms)
        if imm is not None:
            rn = (insn >> 5) & 0x1F
            lhs = r_read(rn, False, sf)
            rhs = f"0x{imm:x}ull" if sf else f"0x{imm:x}u"
            return ("tst", sf, lhs, rhs, rd)
    # ANDS (shifted register, non-inverted): TST / ANDS
    if (insn & 0x1F000000) == 0x0A000000 and ((insn >> 29) & 3) == 3 and ((insn >> 21) & 1) == 0:
        sf = (insn >> 31) & 1
        stype = (insn >> 22) & 3
        rm = (insn >> 16) & 0x1F
        imm6 = (insn >> 10) & 0x3F
        rn = (insn >> 5) & 0x1F
        lhs = r_read(rn, False, sf)
        rhs = apply_shift(r_read(rm, False, sf), stype, imm6, sf)
        return ("tst", sf, lhs, rhs, rd)
    # Scalar FCMP / FCMPE (f32 / f64)
    if (insn & 0x5F203C07) == 0x1E202000:
        ftype = (insn >> 22) & 3
        if ftype in (0, 1):
            rm = (insn >> 16) & 0x1F
            rn = (insn >> 5) & 0x1F
            is_zero = (insn >> 3) & 1
            lane = "f32[0]" if ftype == 0 else "f64[0]"
            lhs = f"ctx->v[{rn}].{lane}"
            rhs = ("0.0f" if ftype == 0 else "0.0") if is_zero else f"ctx->v[{rm}].{lane}"
            return ("fcmp", ftype, lhs, rhs, 31)
    return None


def _fused_cond_expr(kind: str, sf: int, lhs: str, rhs: str, cond: int) -> Optional[str]:
    """Return an exact native C boolean expression for (kind, cond), or None to fall back."""
    if kind == "fcmp":
        # Exact IEEE-754 AArch64 FCMP NZCV semantics (including NaN -> C|V):
        if cond == 0x0: return f"(({lhs}) == ({rhs}))"
        if cond == 0x1: return f"(({lhs}) != ({rhs}))"
        if cond == 0x2: return f"(!(({lhs}) < ({rhs})))"
        if cond == 0x3: return f"(({lhs}) < ({rhs}))"
        if cond == 0x4: return f"(({lhs}) < ({rhs}))"
        if cond == 0x5: return f"(!(({lhs}) < ({rhs})))"
        if cond == 0x6: return f"((({lhs}) != ({lhs})) || (({rhs}) != ({rhs})))"
        if cond == 0x7: return f"((({lhs}) == ({lhs})) && (({rhs}) == ({rhs})))"
        if cond == 0x8: return f"(!(({lhs}) <= ({rhs})))"
        if cond == 0x9: return f"(({lhs}) <= ({rhs}))"
        if cond == 0xA: return f"(({lhs}) >= ({rhs}))"
        if cond == 0xB: return f"(!(({lhs}) >= ({rhs})))"
        if cond == 0xC: return f"(({lhs}) > ({rhs}))"
        if cond == 0xD: return f"(!(({lhs}) > ({rhs})))"
        return None
    st = "int64_t" if sf else "int32_t"
    ut = "uint64_t" if sf else "uint32_t"
    if kind == "cmp":
        if cond == 0x0: return f"(({ut})({lhs}) == ({ut})({rhs}))"
        if cond == 0x1: return f"(({ut})({lhs}) != ({ut})({rhs}))"
        if cond == 0x2: return f"(({ut})({lhs}) >= ({ut})({rhs}))"
        if cond == 0x3: return f"(({ut})({lhs}) < ({ut})({rhs}))"
        if cond == 0x4: return f"(({st})(({ut})({lhs}) - ({ut})({rhs})) < 0)"
        if cond == 0x5: return f"(({st})(({ut})({lhs}) - ({ut})({rhs})) >= 0)"
        if cond == 0x8: return f"(({ut})({lhs}) > ({ut})({rhs}))"
        if cond == 0x9: return f"(({ut})({lhs}) <= ({ut})({rhs}))"
        if cond == 0xA: return f"(({st})({lhs}) >= ({st})({rhs}))"
        if cond == 0xB: return f"(({st})({lhs}) < ({st})({rhs}))"
        if cond == 0xC: return f"(({st})({lhs}) > ({st})({rhs}))"
        if cond == 0xD: return f"(({st})({lhs}) <= ({st})({rhs}))"
        return None
    if kind == "tst":
        if cond == 0x0: return f"((({ut})({lhs}) & ({ut})({rhs})) == 0u)"
        if cond == 0x1: return f"((({ut})({lhs}) & ({ut})({rhs})) != 0u)"
        if cond == 0x4: return f"(({st})(({ut})({lhs}) & ({ut})({rhs})) < 0)"
        if cond == 0x5: return f"(({st})(({ut})({lhs}) & ({ut})({rhs})) >= 0)"
        return None
    if kind == "cmn":
        if cond == 0x0: return f"((({ut})({lhs}) + ({ut})({rhs})) == 0u)"
        if cond == 0x1: return f"((({ut})({lhs}) + ({ut})({rhs})) != 0u)"
        if cond == 0x4: return f"(({st})(({ut})({lhs}) + ({ut})({rhs})) < 0)"
        if cond == 0x5: return f"(({st})(({ut})({lhs}) + ({ut})({rhs})) >= 0)"
        return None
    return None


def _fused_result_only_cond(res_var: str, sf: int, cond: int) -> Optional[str]:
    """For EQ/NE/MI/PL after writing Rd, test the result directly with zero aliasing."""
    st = "int64_t" if sf else "int32_t"
    if cond == 0x0: return f"(({res_var}) == 0u)"
    if cond == 0x1: return f"(({res_var}) != 0u)"
    if cond == 0x4: return f"(({st})({res_var}) < 0)"
    if cond == 0x5: return f"(({st})({res_var}) >= 0)"
    return None


def _recover_jump_table(insns: List[int], br_idx: int, va_start: int,
                        code: bytes, elf_image: Optional[ElfImage]) -> Optional[List[int]]:
    """Recover AArch64 PIC switch-table targets for `BR Xr` inside [va_start, fn_end)."""
    fn_end = va_start + len(code)
    br_insn = insns[br_idx]
    target_reg = (br_insn >> 5) & 0x1F
    if target_reg == 31:
        return None

    # 1. Find ADD Xtarget, Xa, Xb (shifted or extended reg) within last 6 insns
    add_idx = -1
    add_rn = add_rm = -1
    add_shift = 0
    for k in range(br_idx - 1, max(-1, br_idx - 7), -1):
        ins = insns[k]
        if (ins & 0xFF200000) == 0x8B000000 and (ins & 0x1F) == target_reg:  # ADD Xd, Xn, Xm{, LSL #imm}
            if ((ins >> 22) & 3) == 0:
                add_idx = k
                add_rn = (ins >> 5) & 0x1F
                add_rm = (ins >> 16) & 0x1F
                add_shift = (ins >> 10) & 0x3F
                break
        if (ins & 0xFFE00000) == 0x8B200000 and (ins & 0x1F) == target_reg:  # ADD Xd, Xn, Wm, UXTW/SXTW
            add_idx = k
            add_rn = (ins >> 5) & 0x1F
            add_rm = (ins >> 16) & 0x1F
            add_shift = (ins >> 10) & 7
            break
    if add_idx < 0:
        return None

    # 2. Find register-indexed table load writing one of (add_rn, add_rm)
    ldr_idx = -1
    table_reg = -1
    idx_reg = -1
    entry_size = 0
    entry_signed = False
    code_base_reg = -1
    for k in range(add_idx - 1, max(-1, add_idx - 8), -1):
        ins = insns[k]
        if (ins & 0x3B200C00) == 0x38200800 and ((ins >> 26) & 1) == 0:
            rt = ins & 0x1F
            if rt == add_rn or rt == add_rm:
                size = (ins >> 30) & 3
                opc = (ins >> 22) & 3
                if opc == 0:
                    continue  # store, not load
                if size == 2 and opc == 2:  # LDRSW
                    entry_size, entry_signed = 4, True
                elif size == 0 and opc == 1:  # LDRB
                    entry_size, entry_signed = 1, False
                elif size == 0 and opc in (2, 3):  # LDRSB
                    entry_size, entry_signed = 1, True
                elif size == 1 and opc == 1:  # LDRH
                    entry_size, entry_signed = 2, False
                elif size == 1 and opc in (2, 3):  # LDRSH
                    entry_size, entry_signed = 2, True
                elif size == 2 and opc == 1:  # LDR W
                    entry_size, entry_signed = 4, False
                else:
                    continue
                ldr_idx = k
                table_reg = (ins >> 5) & 0x1F
                idx_reg = (ins >> 16) & 0x1F
                code_base_reg = add_rm if rt == add_rn else add_rn
                break
    if ldr_idx < 0:
        return None

    # Helper to resolve constant address in `reg` by backtracking ADRP+ADD / ADR (up to function start)
    def resolve_const_addr(reg: int, before_idx: int) -> Optional[int]:
        add_imm = 0
        for k in range(before_idx - 1, -1, -1):
            ins = insns[k]
            va = va_start + k * 4
            if (ins & 0x1F000000) == 0x10000000 and (ins & 0x1F) == reg:  # ADR / ADRP
                op = (ins >> 31) & 1
                immlo = (ins >> 29) & 3
                immhi = (ins >> 5) & 0x7FFFF
                imm = sign_extend((immhi << 2) | immlo, 21)
                if op:
                    return (((va & ~0xFFF) + (imm << 12)) + add_imm) & 0xFFFFFFFFFFFFFFFF
                return ((va + imm) + add_imm) & 0xFFFFFFFFFFFFFFFF
            if (ins & 0xFF800000) == 0x91000000 and (ins & 0x1F) == reg and ((ins >> 5) & 0x1F) == reg:
                imm12 = (ins >> 10) & 0xFFF
                if ((ins >> 22) & 3) == 1:
                    imm12 <<= 12
                add_imm += imm12
        return None

    table_va = resolve_const_addr(table_reg, ldr_idx)
    if table_va is None:
        return None
    if code_base_reg == table_reg:
        code_base_va = table_va
    else:
        code_base_va = resolve_const_addr(code_base_reg, add_idx)
        if code_base_va is None:
            return None

    # 3. Find upper bound `CMP Widx, #max` + `B.HI` / `B.CS` (following MOV Widx, Wsrc alias)
    idx_candidates = {idx_reg}
    for k in range(ldr_idx - 1, max(-1, ldr_idx - 8), -1):
        ins = insns[k]
        # MOV Wd/Xd, Wm/Xm (ORR rd, ZR, rm)
        if (ins & 0x7FE0FFE0) == 0x2A0003E0 and (ins & 0x1F) in idx_candidates:
            idx_candidates.add((ins >> 16) & 0x1F)
    n_entries = 0
    for k in range(ldr_idx - 1, max(-1, ldr_idx - 20), -1):
        ins = insns[k]
        # SUBS WZR/XZR, Rn, #imm12
        if (ins & 0x7F80001F) == 0x7100001F and ((ins >> 5) & 0x1F) in idx_candidates:
            imm12 = (ins >> 10) & 0xFFF
            if ((ins >> 22) & 3) == 1:
                imm12 <<= 12
            # Check next 1-3 insns for B.HI (8) or B.CS (2)
            for j in range(k + 1, min(ldr_idx + 1, k + 4)):
                bj = insns[j]
                if (bj & 0xFF000010) == 0x54000000:
                    c = bj & 0xF
                    if c == 0x8:  # B.HI -> valid indices 0..imm12
                        n_entries = imm12 + 1
                        break
                    if c == 0x2:  # B.CS -> valid indices 0..imm12-1
                        n_entries = imm12
                        break
            if n_entries > 0:
                break
    if n_entries < 2 or n_entries > 2048:
        return None

    # 4. Read raw table bytes (either from ELF image or within current function code)
    nbytes = n_entries * entry_size
    raw = None
    if va_start <= table_va and (table_va + nbytes) <= fn_end:
        rel = table_va - va_start
        raw = code[rel : rel + nbytes]
    elif elf_image is not None:
        raw = elf_image.read_bytes(table_va, nbytes)
    if raw is None or len(raw) != nbytes:
        return None

    fmt_ch = {
        (1, False): "B", (1, True): "b",
        (2, False): "H", (2, True): "h",
        (4, False): "I", (4, True): "i",
    }[(entry_size, entry_signed)]
    vals = struct.unpack(f"<{n_entries}{fmt_ch}", raw)
    targets: Set[int] = set()
    for v in vals:
        t = (code_base_va + (v << add_shift)) & 0xFFFFFFFFFFFFFFFF
        if not (va_start <= t < fn_end and (t & 3) == 0):
            return None
        targets.add(t)
    return sorted(targets)


def _collect_branch_targets(insns: List[int], va_start: int, fn_end: int) -> Set[int]:
    """Pre-scan intra-function branch targets so peepholes never fuse across a label."""
    targets: Set[int] = set()
    for i, ins in enumerate(insns):
        va = va_start + i * 4
        if (ins & 0xFC000000) == 0x14000000:  # B
            t = (va + sign_extend(ins & 0x03FFFFFF, 26) * 4) & 0xFFFFFFFFFFFFFFFF
        elif (ins & 0xFF000010) == 0x54000000:  # B.cond
            t = (va + sign_extend((ins >> 5) & 0x7FFFF, 19) * 4) & 0xFFFFFFFFFFFFFFFF
        elif (ins & 0x7E000000) == 0x34000000:  # CBZ/CBNZ
            t = (va + sign_extend((ins >> 5) & 0x7FFFF, 19) * 4) & 0xFFFFFFFFFFFFFFFF
        elif (ins & 0x7E000000) == 0x36000000:  # TBZ/TBNZ
            t = (va + sign_extend((ins >> 5) & 0x3FFF, 14) * 4) & 0xFFFFFFFFFFFFFFFF
        else:
            continue
        if va_start <= t < fn_end:
            targets.add(t)
    return targets


def lift_function(name: str, va_start: int, code: bytes,
                  known_funcs: Dict[int, str],
                  elf_image: Optional[ElfImage] = None,
                  stub_policy: Optional[str] = None,
                  emit_ic: bool = False) -> Tuple[str, int, int]:
    """Lift one function into compact C11 source. Returns (c_code, total_insns, supported_insns)."""
    total = len(code) // 4
    if stub_policy is not None:
        body = {
            "ret_void": "return;",
            "ret_0": "ctx->x[0] = 0ull; return;",
            "ret_1": "ctx->x[0] = 1ull; return;",
            "ret_minus1": "ctx->x[0] = ~0ull; return;",
        }.get(stub_policy, "return;")
        return f"void {name}(Va64CpuCtx *restrict ctx) {{ (void)ctx; {body} }}", total, total

    fn_end = va_start + len(code)
    insns = list(struct.unpack(f"<{total}I", code[: total * 4])) if total else []
    labels: Set[int] = _collect_branch_targets(insns, va_start, fn_end)

    # Pre-pass: recover intra-function jump tables for BR Xn
    jump_tables: Dict[int, List[int]] = {}
    for i, ins in enumerate(insns):
        if (ins & 0xFFFFFC1F) == 0xD61F0000:
            jt = _recover_jump_table(insns, i, va_start, code, elf_image)
            if jt:
                jump_tables[i] = jt
                labels.update(jt)

    decoded: List[Tuple[int, List[str]]] = []
    supported = 0
    i = 0
    while i < total:
        va = va_start + i * 4
        insn = insns[i]

        # Jump-table BR Xn -> native C switch (compiles to Thumb-2 TBB/TBH)
        if i in jump_tables:
            rn = (insn >> 5) & 0x1F
            cases = [f"case 0x{t:016x}ull: goto L_{t:016x};" for t in jump_tables[i]]
            stmts = [
                f"ctx->pc = {r_read(rn, False, 1)};",
                "switch (ctx->pc) { " + " ".join(cases) + " default: va64_b64(ctx, ctx->pc); return; }",
            ]
            decoded.append((va, stmts))
            supported += 1
            i += 1
            continue

        # Peephole A: ADRP Xd, page + ADD Xd, Xd, #imm12 -> single constant assignment
        if i + 1 < total and (va + 4) not in labels and (insn & 0x9F000000) == 0x90000000:
            rd = insn & 0x1F
            nxt = insns[i + 1]
            if rd != 31 and (nxt & 0xFF800000) == 0x91000000 and (nxt & 0x1F) == rd and ((nxt >> 5) & 0x1F) == rd:
                immlo = (insn >> 29) & 3
                immhi = (insn >> 5) & 0x7FFFF
                page = ((va & ~0xFFF) + (sign_extend((immhi << 2) | immlo, 21) << 12)) & 0xFFFFFFFFFFFFFFFF
                imm12 = (nxt >> 10) & 0xFFF
                if ((nxt >> 22) & 3) == 1:
                    imm12 <<= 12
                val = (page + imm12) & 0xFFFFFFFFFFFFFFFF
                decoded.append((va, [r_write(rd, f"0x{val:016x}ull", False, 1)]))
                supported += 2
                i += 2
                continue
            # ADRP Xd, page + LDR Xd/Wd, [Xd, #uimm] (self-overwriting GOT/global load)
            if rd != 31 and (nxt & 0x3B000000) == 0x39000000 and ((nxt >> 26) & 1) == 0:
                n_opc = (nxt >> 22) & 3
                n_rn = (nxt >> 5) & 0x1F
                n_rt = nxt & 0x1F
                if n_opc == 1 and n_rn == rd and n_rt == rd:
                    immlo = (insn >> 29) & 3
                    immhi = (insn >> 5) & 0x7FFFF
                    page = ((va & ~0xFFF) + (sign_extend((immhi << 2) | immlo, 21) << 12)) & 0xFFFFFFFFFFFFFFFF
                    n_size = (nxt >> 30) & 3
                    n_imm12 = (nxt >> 10) & 0xFFF
                    ea_val = (page + (n_imm12 << n_size)) & 0xFFFFFFFFFFFFFFFF
                    stmt = emit_mem_op(n_size, 0, 1, n_rt, f"0x{ea_val:016x}ull")
                    if stmt is not None:
                        decoded.append((va, [stmt]))
                        supported += 2
                        i += 2
                        continue

        # Peephole B: Flag-setter (CMP/CMN/TST/SUBS/ADDS/ANDS/FCMP/FCMPE, Rd=ZR or Rd!=31)
        # + B.cond / CSEL / CSINC / CSINV / CSNEG / FCSEL (adjacent or deferred across 1..3
        # non-flag-clobbering, non-branch instructions) when PSTATE.NZCV is dead afterward.
        cmp_info = _decode_cmp_like(insn)
        if cmp_info is not None:
            kind, c_sf, c_lhs, c_rhs, c_rd = cmp_info
            fused = False
            for k in range(1, 5):  # 0..3 intervening instructions
                if i + k >= total or (va + 4 * k) in labels:
                    break
                cand = insns[i + k]
                cand_va = va + 4 * k
                consumer_kind = None
                cond = -1
                if (cand & 0xFF000010) == 0x54000000:
                    consumer_kind = "bcond"
                    cond = cand & 0xF
                elif (cand & 0x1FE00800) == 0x1A800000:
                    consumer_kind = "csel"
                    cond = (cand >> 12) & 0xF
                elif (cand & 0x5F200C00) == 0x1E200C00 and ((cand >> 22) & 3) in (0, 1):
                    consumer_kind = "fcsel"
                    cond = (cand >> 12) & 0xF

                if consumer_kind is not None:
                    expr = _fused_cond_expr(kind, c_sf, c_lhs, c_rhs, cond)
                    if expr is not None:
                        live = _flags_live_from(insns, i + k + 1, va_start)
                        tgt_va = 0
                        if consumer_kind == "bcond":
                            imm19 = sign_extend((cand >> 5) & 0x7FFFF, 19) * 4
                            tgt_va = (cand_va + imm19) & 0xFFFFFFFFFFFFFFFF
                            tgt_idx = (tgt_va - va_start) // 4 if (va_start <= tgt_va < fn_end) else -1
                            if not live and tgt_idx >= 0:
                                live = _flags_live_from(insns, tgt_idx, va_start)
                        if not live:
                            # Lift intervening instructions (if any)
                            mid_stmts: List[str] = []
                            mid_ok = 0
                            for m in range(1, k):
                                ms, mok = lift_insn(va + 4 * m, insns[i + m], va_start, fn_end, known_funcs, labels, emit_ic=emit_ic)
                                if mok:
                                    mid_ok += 1
                                mid_stmts.extend(ms)

                            def emit_consumer(cond_expr: str) -> str:
                                if consumer_kind == "bcond":
                                    if va_start <= tgt_va < fn_end:
                                        labels.add(tgt_va)
                                        bstmt = f"goto L_{tgt_va:016x};"
                                    elif tgt_va in known_funcs:
                                        bstmt = f"{known_funcs[tgt_va]}(ctx); return;"
                                    elif tgt_va < 0x100000000:
                                        bstmt = f"va64_b32(ctx, 0x{tgt_va:x}u); return;"
                                    else:
                                        bstmt = f"va64_b64(ctx, 0x{tgt_va:016x}ull); return;"
                                    return f"if ({cond_expr}) {{ {bstmt} }}"
                                if consumer_kind == "csel":
                                    s_sf = (cand >> 31) & 1
                                    s_op = (cand >> 30) & 1
                                    s_rm = (cand >> 16) & 0x1F
                                    s_op2 = (cand >> 10) & 3
                                    s_rn = (cand >> 5) & 0x1F
                                    s_rd = cand & 0x1F
                                    a = r_read(s_rn, False, s_sf)
                                    b = r_read(s_rm, False, s_sf)
                                    if s_op == 0 and s_op2 == 0:
                                        else_e = b
                                    elif s_op == 0 and s_op2 == 1:
                                        else_e = f"({b} + 1u)"
                                    elif s_op == 1 and s_op2 == 0:
                                        else_e = f"(~({b}))"
                                    else:
                                        else_e = f"(-({b}))"
                                    return r_write(s_rd, f"(({cond_expr}) ? ({a}) : ({else_e}))", False, s_sf)
                                # fcsel
                                f_ft = (cand >> 22) & 3
                                f_rm = (cand >> 16) & 0x1F
                                f_rn = (cand >> 5) & 0x1F
                                f_rd = cand & 0x1F
                                lane = "f32[0]" if f_ft == 0 else "f64[0]"
                                vset = "va64_vset_f32" if f_ft == 0 else "va64_vset_f64"
                                return f"{vset}(&ctx->v[{f_rd}], ({cond_expr}) ? ctx->v[{f_rn}].{lane} : ctx->v[{f_rm}].{lane});"

                            ut = "uint64_t" if c_sf else "uint32_t"
                            op_sym = "-" if kind == "cmp" else ("+" if kind == "cmn" else "&")
                            stmts_out: List[str] = []
                            if c_rd == 31:
                                if k == 1:
                                    stmts_out.append(emit_consumer(expr))
                                else:
                                    stmts_out.append(f"{{ bool _fc = {expr};")
                                    stmts_out.extend(mid_stmts)
                                    stmts_out.append(f"{emit_consumer('_fc')} }}")
                            else:
                                res_cond = _fused_result_only_cond(r_read(c_rd, False, c_sf), c_sf, cond)
                                if k == 1 and res_cond is not None and consumer_kind == "bcond":
                                    stmts_out.append(r_write(c_rd, f"(({ut})({c_lhs}) {op_sym} ({ut})({c_rhs}))", False, c_sf))
                                    stmts_out.append(emit_consumer(res_cond))
                                else:
                                    stmts_out.append(f"{{ {ut} _fa = ({ut})({c_lhs}), _fb = ({ut})({c_rhs}); bool _fc = {_fused_cond_expr(kind, c_sf, '_fa', '_fb', cond)};")
                                    stmts_out.append(r_write(c_rd, f"(_fa {op_sym} _fb)", False, c_sf))
                                    stmts_out.extend(mid_stmts)
                                    stmts_out.append(f"{emit_consumer('_fc')} }}")

                            decoded.append((va, stmts_out))
                            supported += 2 + mid_ok
                            i += k + 1
                            fused = True
                    break
                if _insn_reads_nzcv(cand) or _insn_clobbers_nzcv_or_exits(cand) or _is_branch_or_control(cand):
                    break
            if fused:
                continue

        stmts, ok = lift_insn(va, insn, va_start, fn_end, known_funcs, labels, emit_ic=emit_ic)
        if ok:
            supported += 1
        decoded.append((va, stmts))
        i += 1

    out: List[str] = [f"void {name}(Va64CpuCtx *restrict ctx) {{"]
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
    if e_machine != 183:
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
            sh_type, sh_addr, sh_offset, sh_size = s[1], s[3], s[4], s[5]
            if sh_type == 8:  # SHT_NOBITS
                continue
            if sh_addr <= va and (va + size) <= (sh_addr + sh_size):
                rel = va - sh_addr
                if sh_offset + rel + size <= len(blob):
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


def extract_symbols_from_json(blob: bytes, syms_json: Path,
                              elf_base: int = 0) -> Tuple[List[Tuple[str, int, bytes]], ElfImage]:
    """Extract function code slices from an ELF64 image using an external JSON symbol list
    `[{"va": int|hexstr, "size": int, "name": str}, ...]`. `va` is the guest VA (including `elf_base`)."""
    elf_img = ElfImage(blob, va_bias=elf_base)
    raw_syms = json.loads(syms_json.read_text(encoding="utf-8"))
    funcs: Dict[int, Tuple[str, bytes]] = {}
    for idx, entry in enumerate(raw_syms):
        va = int(entry["va"], 0) if isinstance(entry["va"], str) else int(entry["va"])
        sz = int(entry["size"])
        if sz < 4 or (sz % 4) != 0:
            continue
        code = elf_img.read_bytes(va, sz)
        if code is None:
            continue
        raw_name = str(entry.get("name", ""))
        safe = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in raw_name)[:64]
        cname = f"va64_fn_{va:016x}" if not safe else f"va64_fn_{safe}_{va:x}"
        if cname[0].isdigit():
            cname = f"va64_fn_{idx}_{va:x}"
        funcs[va] = (cname, code)
    return [(v[0], va, v[1]) for va, v in sorted(funcs.items())], elf_img


def audit_elf_coverage(blob: bytes, max_samples: int = 250000) -> Dict[str, dict]:
    """Sample all SHF_EXECINSTR sections of an ELF64 AArch64 binary and report instruction coverage."""
    e_shoff = struct.unpack_from("<Q", blob, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", blob, 58)
    shstr_off, shstr_sz = struct.unpack_from("<QQ", blob, e_shoff + e_shstrndx * e_shentsize + 24)
    shstr = blob[shstr_off : shstr_off + shstr_sz]
    report: Dict[str, dict] = {}
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size = struct.unpack_from("<IIQQQQ", blob, off)
        if not (sh_flags & 4) or sh_size < 4:
            continue
        end = shstr.find(b"\x00", sh_name)
        name = shstr[sh_name:end].decode("ascii", errors="ignore")
        code = blob[sh_offset : sh_offset + sh_size]
        n_total = len(code) // 4
        step = max(1, n_total // max_samples)
        sup = 0
        zeros = 0
        sampled = 0
        unsup = collections.Counter()
        examples: Dict[int, int] = {}
        labels: Set[int] = set()
        for idx in range(0, n_total, step):
            insn = struct.unpack_from("<I", code, idx * 4)[0]
            sampled += 1
            if insn == 0:
                zeros += 1
                continue
            _, ok = lift_insn(sh_addr + idx * 4, insn, sh_addr, sh_addr + len(code), {}, labels)
            if ok:
                sup += 1
            else:
                k = insn & 0xFFC00000
                unsup[k] += 1
                if k not in examples:
                    examples[k] = insn
        non_zero = max(1, sampled - zeros)
        report[name] = {
            "bytes": sh_size,
            "total_insns": n_total,
            "sampled": sampled,
            "zeros": zeros,
            "supported": sup,
            "pct_nonzero": round(100.0 * sup / non_zero, 2),
            "top_unsupported": [
                {"hi": f"0x{k:08x}", "ex": f"0x{examples[k]:08x}", "count": c}
                for k, c in unsup.most_common(12)
            ],
        }
    return report


def emit_translation_unit(funcs: List[Tuple[str, int, bytes]], shard_name: str,
                          elf_image: Optional[ElfImage] = None,
                          stubs: Optional[Dict[int, str]] = None,
                          emit_prx_module: bool = False,
                          emit_ic: bool = False) -> Tuple[str, Dict[str, int]]:
    known = {va: name for name, va, _ in funcs}
    stubs = stubs or {}
    parts: List[str] = [
        "/* Auto-generated by VitaA64 va64_lift.py (clean-room MIT) */",
        "#include <vitaa64/vitaa64.h>",
        "#include <math.h>",
        "",
    ]
    for name, _, _ in funcs:
        parts.append(f"void {name}(Va64CpuCtx *restrict ctx);")
    parts.append("")

    total_insns = 0
    supported_insns = 0
    stubbed_funcs = 0
    for name, va, code in funcs:
        policy = stubs.get(va)
        if policy is not None:
            stubbed_funcs += 1
        src, tot, sup = lift_function(name, va, code, known, elf_image=elf_image, stub_policy=policy, emit_ic=emit_ic)
        total_insns += tot
        supported_insns += sup
        parts.append(src)
        parts.append("")

    parts.append(f"const Va64FnEntry {shard_name}_dispatch[] = {{")
    for name, va, _ in funcs:
        parts.append(f"    {{ 0x{va:016x}ull, {name} }},")
    parts.append("};")
    parts.append(f"const uint32_t {shard_name}_dispatch_count = {len(funcs)}u;")

    if emit_prx_module:
        parts.extend([
            "",
            "#ifndef VITAA64_HOST_ONLY",
            "#include <psp2/kernel/modulemgr.h>",
            "int module_start(SceSize argc, const void *args);",
            "int _start(SceSize argc, const void *args) __attribute__((weak, alias(\"module_start\")));",
            "int module_start(SceSize argc, const void *args) {",
            "    if (argc >= sizeof(Va64ShardBootArg) && args) {",
            "        const Va64ShardBootArg *boot = (const Va64ShardBootArg *)args;",
            f"        if (boot->bind_table) boot->bind_table(boot->mgr, boot->shard_id, {shard_name}_dispatch, {shard_name}_dispatch_count);",
            "    }",
            "    return SCE_KERNEL_START_SUCCESS;",
            "}",
            "int module_stop(SceSize argc, const void *args) {",
            "    (void)argc; (void)args;",
            "    return SCE_KERNEL_STOP_SUCCESS;",
            "}",
            "#endif",
        ])

    return "\n".join(parts) + "\n", {
        "functions": len(funcs),
        "stubbed_functions": stubbed_funcs,
        "total_insns": total_insns,
        "supported_insns": supported_insns,
    }


def _load_stubs_json(path: Path) -> Dict[int, str]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[int, str] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            out[int(k, 0)] = str(v)
    elif isinstance(raw, list):
        for item in raw:
            va = int(item["va"], 0) if isinstance(item["va"], str) else int(item["va"])
            out[va] = str(item.get("policy", "ret_void"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Clean-room AArch64 ELF/raw -> VitaA64 C11 static lifter")
    ap.add_argument("input", type=Path, help="Input AArch64 ELF (.so/.elf) or raw little-endian .bin")
    ap.add_argument("-o", "--output", type=Path, default=None, help="Output C11 source file")
    ap.add_argument("--raw-va", type=lambda s: int(s, 0), default=None,
                    help="Treat input as raw AArch64 code at this guest base VA")
    ap.add_argument("--fn-name", default="va64_lifted_entry", help="Function name for --raw-va mode")
    ap.add_argument("--shard-name", default="va64_shard_0", help="Dispatch table symbol prefix")
    ap.add_argument("--symbols-json", type=Path, default=None,
                    help="External JSON list of {va, size, name} to lift from stripped ELF64")
    ap.add_argument("--stubs-json", type=Path, default=None,
                    help="Optional JSON map/list of VA -> stub policy (ret_void/ret_0/ret_1/ret_minus1)")
    ap.add_argument("--elf-base", type=lambda s: int(s, 0), default=0,
                    help="Guest VA bias added to ELF64 segment VAs when using --symbols-json")
    ap.add_argument("--shard-module", action="store_true",
                    help="Emit Vita PRX module_start/module_stop footer binding dispatch table")
    ap.add_argument("--inline-cache", action="store_true",
                    help="Emit monomorphic Va64CallSiteIc slots on BLR and cross-shard BL calls")
    ap.add_argument("--stats-json", type=Path, default=None, help="Optional JSON stats output path")
    ap.add_argument("--coverage-only", action="store_true",
                    help="Audit executable section opcode coverage without emitting C11")
    args = ap.parse_args()

    blob = args.input.read_bytes()
    if args.coverage_only:
        rep = audit_elf_coverage(blob)
        for sec, st in rep.items():
            print(f"[{sec}] {st['bytes']/(1024*1024):.2f} MiB | {st['supported']:,}/{st['sampled']-st['zeros']:,} non-zero insns ({st['pct_nonzero']:.2f}%)")
            for u in st["top_unsupported"][:8]:
                print(f"    {u['hi']} ex={u['ex']} count={u['count']}")
        if args.stats_json:
            args.stats_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        return 0

    if args.output is None:
        ap.error("-o/--output is required unless --coverage-only is set")

    elf_image: Optional[ElfImage] = None
    if args.raw_va is not None:
        funcs = [(args.fn_name, args.raw_va, blob)]
    elif args.symbols_json is not None:
        funcs, elf_image = extract_symbols_from_json(blob, args.symbols_json, elf_base=args.elf_base)
    else:
        funcs = parse_elf64_aarch64(blob)
        elf_image = ElfImage(blob, va_bias=0)

    stubs = _load_stubs_json(args.stubs_json) if args.stubs_json is not None else {}
    c_src, stats = emit_translation_unit(
        funcs, args.shard_name, elf_image=elf_image, stubs=stubs,
        emit_prx_module=args.shard_module, emit_ic=args.inline_cache,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(c_src, encoding="utf-8")
    if args.stats_json:
        args.stats_json.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    pct = (100.0 * stats["supported_insns"] / stats["total_insns"]) if stats["total_insns"] else 100.0
    print(f"[va64_lift] lifted {stats['functions']} fn(s) ({stats['stubbed_functions']} stubbed), {stats['supported_insns']}/{stats['total_insns']} insns ({pct:.1f}%) -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
