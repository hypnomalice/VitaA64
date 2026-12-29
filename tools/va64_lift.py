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
    if r:
        welem = ((welem >> r) | (welem << (esize - r))) & levels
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
    """Emit a single load/store statement for GPR or FP/SIMD given effective address `ea`."""
    if not vbit:
        if opc == 0:  # STR/STRH/STRB
            st_fn = ("va64_st8", "va64_st16", "va64_st32", "va64_st64")[size]
            cast = ("(uint8_t)", "(uint16_t)", "(uint32_t)", "(uint64_t)")[size]
            return f"{st_fn}(ctx->arena, {ea}, {cast}{r_read(rt, False, 1 if size == 3 else 0)});"
        if opc == 1:  # LDR/LDRH/LDRB
            ld_fn = ("va64_ld8", "va64_ld16", "va64_ld32", "va64_ld64")[size]
            return r_write(rt, f"{ld_fn}(ctx->arena, {ea})", False, 1 if size == 3 else 0)
        if opc in (2, 3):  # LDRSB / LDRSH / LDRSW / PRFM
            if size == 3 and opc == 2:
                return "/* prfm */"
            if size == 2 and opc == 2:
                return r_write(rt, f"(uint64_t)(int64_t)va64_lds32(ctx->arena, {ea})", False, 1)
            if size in (0, 1):
                sf = 1 if opc == 2 else 0
                ld_fn = "va64_lds8" if size == 0 else "va64_lds16"
                cast = "(uint64_t)(int64_t)" if sf else "(uint32_t)(int32_t)"
                return r_write(rt, f"{cast}{ld_fn}(ctx->arena, {ea})", False, sf)
        return None
    else:
        if size == 0 and opc in (0, 1):  # 8-bit B
            if opc == 0:
                return f"va64_st8(ctx->arena, {ea}, ctx->v[{rt}].u8[0]);"
            return f"ctx->v[{rt}].u64[0] = va64_ld8(ctx->arena, {ea}); ctx->v[{rt}].u64[1] = 0ull;"
        if size == 1 and opc in (0, 1):  # 16-bit H
            if opc == 0:
                return f"va64_st16(ctx->arena, {ea}, ctx->v[{rt}].u16[0]);"
            return f"ctx->v[{rt}].u64[0] = va64_ld16(ctx->arena, {ea}); ctx->v[{rt}].u64[1] = 0ull;"
        if size == 2 and opc in (0, 1):  # 32-bit S
            if opc == 0:
                return f"va64_stf32(ctx->arena, {ea}, ctx->v[{rt}].f32[0]);"
            return f"ctx->v[{rt}].u64[0] = 0ull; ctx->v[{rt}].u64[1] = 0ull; ctx->v[{rt}].f32[0] = va64_ldf32(ctx->arena, {ea});"
        if size == 3 and opc in (0, 1):  # 64-bit D
            if opc == 0:
                return f"va64_stf64(ctx->arena, {ea}, ctx->v[{rt}].f64[0]);"
            return f"ctx->v[{rt}].u64[1] = 0ull; ctx->v[{rt}].f64[0] = va64_ldf64(ctx->arena, {ea});"
        if size == 0 and opc in (2, 3):  # 128-bit Q
            if opc == 2:
                return f"va64_st128(ctx->arena, {ea}, ctx->v[{rt}]);"
            return f"ctx->v[{rt}] = va64_ld128(ctx->arena, {ea});"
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
                        out.append(f"  ctx->v[{reg}] = va64_ld128(ctx->arena, _ea + {k * 16}u);")
                    else:
                        out.append(f"  ctx->v[{reg}].u64[0] = va64_ld64(ctx->arena, _ea + {k * 8}u); ctx->v[{reg}].u64[1] = 0ull;")
                else:
                    if q:
                        out.append(f"  va64_st128(ctx->arena, _ea + {k * 16}u, ctx->v[{reg}]);")
                    else:
                        out.append(f"  va64_st64(ctx->arena, _ea + {k * 8}u, ctx->v[{reg}].u64[0]);")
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
        # LD1R (opcode == 6, is_load == 1, rbit == 0)
        if is_load and rbit == 0 and opcode == 6:
            if size == 0:
                val = "va64_ld8(ctx->arena, _ea)"
                step_b = 1
                body = f"uint8_t _v = {val}; for (int _i = 0; _i < {16 if q else 8}; ++_i) ctx->v[{rt}].u8[_i] = _v;" + (f" ctx->v[{rt}].u64[1] = 0ull;" if not q else "")
            elif size == 1:
                val = "va64_ld16(ctx->arena, _ea)"
                step_b = 2
                body = f"uint16_t _v = {val}; for (int _i = 0; _i < {8 if q else 4}; ++_i) ctx->v[{rt}].u16[_i] = _v;" + (f" ctx->v[{rt}].u64[1] = 0ull;" if not q else "")
            elif size == 2:
                val = "va64_ld32(ctx->arena, _ea)"
                step_b = 4
                body = f"uint32_t _v = {val}; for (int _i = 0; _i < {4 if q else 2}; ++_i) ctx->v[{rt}].u32[_i] = _v;" + (f" ctx->v[{rt}].u64[1] = 0ull;" if not q else "")
            else:
                val = "va64_ld64(ctx->arena, _ea)"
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
                op_s = f"ctx->v[{rt}].u8[{idx}] = va64_ld8(ctx->arena, _ea);" if is_load else f"va64_st8(ctx->arena, _ea, ctx->v[{rt}].u8[{idx}]);"
                step_b = 1
            elif opcode == 2 and (size & 1) == 0:  # 16-bit lane
                idx = (q << 2) | (sbit << 1) | (size >> 1)
                op_s = f"ctx->v[{rt}].u16[{idx}] = va64_ld16(ctx->arena, _ea);" if is_load else f"va64_st16(ctx->arena, _ea, ctx->v[{rt}].u16[{idx}]);"
                step_b = 2
            elif opcode == 4 and (size & 1) == 0:
                if (size & 2) == 0:  # 32-bit lane
                    idx = (q << 1) | sbit
                    op_s = f"ctx->v[{rt}].u32[{idx}] = va64_ld32(ctx->arena, _ea);" if is_load else f"va64_st32(ctx->arena, _ea, ctx->v[{rt}].u32[{idx}]);"
                    step_b = 4
                else:  # 64-bit lane
                    idx = q
                    op_s = f"ctx->v[{rt}].u64[{idx}] = va64_ld64(ctx->arena, _ea);" if is_load else f"va64_st64(ctx->arena, _ea, ctx->v[{rt}].u64[{idx}]);"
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
            if (cmode & 0x9) == 0x0:  # 32-bit MOVI / MVNI / ORR / BIC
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
                esize, fld, sfld = 64, "u64", "i64"
            elif immh >= 4:
                esize, fld, sfld = 32, "u32", "i32"
            elif immh >= 2:
                esize, fld, sfld = 16, "u16", "i16"
            else:
                esize, fld, sfld = 8, "u8", "i8"
            lanes = (128 if q else 64) // esize
            clr = "" if q else f" ctx->v[{rd}].u64[1] = 0ull;"
            if opcode == 0x00:  # SSHR (op=0) / USHR (op=1)
                sh = (2 * esize) - immhb
                if op == 0:
                    return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{sfld}[_i] = _s.{sfld}[_i] >> {sh}u;{clr} }}"]
                return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{fld}[_i] = _s.{fld}[_i] >> {sh}u;{clr} }}"]
            if opcode == 0x0A and op == 0:  # SHL
                sh = immhb - esize
                return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{fld}[_i] = _s.{fld}[_i] << {sh}u;{clr} }}"]
            if opcode == 0x0A and op == 1:  # SLI
                sh = immhb - esize
                mask = ((1 << sh) - 1) if sh < 64 else 0
                return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{fld}[_i] = (ctx->v[{rd}].{fld}[_i] & 0x{mask:x}ull) | (_s.{fld}[_i] << {sh}u);{clr} }}"]
            if opcode == 0x02:  # SSRA (op=0) / USRA (op=1)
                sh = (2 * esize) - immhb
                f = sfld if op == 0 else fld
                return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{f}[_i] += (_s.{f}[_i] >> {sh}u);{clr} }}"]
            if opcode == 0x10 and op == 0 and esize < 64:  # SHRN (narrowing right shift)
                sh = (2 * esize) - immhb
                nfld = {8: "u8", 16: "u16", 32: "u32"}[esize]
                wfld = {8: "u16", 16: "u32", 32: "u64"}[esize]
                nlanes = 64 // esize
                base_i = nlanes if q else 0
                return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _i = 0; _i < {nlanes}; ++_i) ctx->v[{rd}].{nfld}[{base_i} + _i] = ({nfld}_t)(_s.{wfld}[_i] >> {sh}u);" + ("" if q else f" ctx->v[{rd}].u64[1] = 0ull;") + " }"]
            if opcode == 0x14 and esize < 64:  # SSHLL (op=0) / USHLL (op=1)
                sh = immhb - esize
                nfld = ({8: "i8", 16: "i16", 32: "i32"} if op == 0 else {8: "u8", 16: "u16", 32: "u32"})[esize]
                wfld = ({8: "i16", 16: "i32", 32: "i64"} if op == 0 else {8: "u16", 16: "u32", 32: "u64"})[esize]
                wtype = ({8: "int16_t", 16: "int32_t", 32: "int64_t"} if op == 0 else {8: "uint16_t", 16: "uint32_t", 32: "uint64_t"})[esize]
                nlanes = 64 // esize
                base_i = nlanes if q else 0
                return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _i = 0; _i < {nlanes}; ++_i) ctx->v[{rd}].{wfld}[_i] = ({wtype})((({wtype})_s.{nfld}[{base_i} + _i]) << {sh}u); }}"]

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
                sfld = {8: "i8", 16: "i16", 32: "i32", 64: "i64"}[esize]
                utype = {8: "uint8_t", 16: "uint16_t", 32: "uint32_t", 64: "uint64_t"}[esize]
                lanes = (128 if q else 64) // esize
                clr = "" if q else f" ctx->v[{rd}].u64[1] = 0ull;"
                if op == 0 and imm4 == 0x0:  # DUP (element)
                    return [f"{{ {utype} _v = ctx->v[{rn}].{fld}[{idx}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{fld}[_i] = _v;{clr} }}"]
                if op == 0 and imm4 == 0x1:  # DUP (general)
                    src = r_read(rn, False, 1 if esize == 64 else 0)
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
    if (insn & 0xBF208400) == 0x2E000000:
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
            sfld = {8: "i8", 16: "i16", 32: "i32", 64: "i64"}[esize]
            utype = {8: "uint8_t", 16: "uint16_t", 32: "uint32_t", 64: "uint64_t"}[esize]
            ones = {8: "0xFFu", 16: "0xFFFFu", 32: "0xFFFFFFFFu", 64: "0xFFFFFFFFFFFFFFFFull"}[esize]
            clr = "" if q else f" ctx->v[{rd}].u64[1] = 0ull;"
            if opcode == 0x10:  # ADD (u=0) / SUB (u=1)
                op_c = "-" if u else "+"
                return [f"{{ Va64Vec128 _a = ctx->v[{rn}], _b = ctx->v[{rm}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{ufld}[_i] = ({utype})(_a.{ufld}[_i] {op_c} _b.{ufld}[_i]);{clr} }}"]
            if opcode == 0x13 and size < 3:  # MUL (u=0) / PMUL (u=1)
                if u == 0:
                    return [f"{{ Va64Vec128 _a = ctx->v[{rn}], _b = ctx->v[{rm}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{ufld}[_i] = ({utype})(_a.{ufld}[_i] * _b.{ufld}[_i]);{clr} }}"]
            if opcode == 0x12 and size < 3:  # MLA (u=0) / MLS (u=1)
                op_c = "-" if u else "+"
                return [f"{{ Va64Vec128 _a = ctx->v[{rn}], _b = ctx->v[{rm}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{ufld}[_i] = ({utype})(ctx->v[{rd}].{ufld}[_i] {op_c} _a.{ufld}[_i] * _b.{ufld}[_i]);{clr} }}"]
            if opcode == 0x11:  # CMTST (u=0) / CMEQ (u=1)
                cond_e = f"((_a.{ufld}[_i] & _b.{ufld}[_i]) != 0u)" if u == 0 else f"(_a.{ufld}[_i] == _b.{ufld}[_i])"
                return [f"{{ Va64Vec128 _a = ctx->v[{rn}], _b = ctx->v[{rm}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{ufld}[_i] = {cond_e} ? {ones} : 0u;{clr} }}"]
            if opcode in (0x06, 0x07):  # CMGT(6)/CMGE(7) signed(u=0) / CMHI(6)/CMHS(7) unsigned(u=1)
                f = sfld if u == 0 else ufld
                cmp = ">" if opcode == 0x06 else ">="
                return [f"{{ Va64Vec128 _a = ctx->v[{rn}], _b = ctx->v[{rm}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{ufld}[_i] = (_a.{f}[_i] {cmp} _b.{f}[_i]) ? {ones} : 0u;{clr} }}"]
            if opcode in (0x0C, 0x0D) and size < 3:  # SMAX/UMAX (0xC), SMIN/UMIN (0xD)
                f = sfld if u == 0 else ufld
                cmp = ">" if opcode == 0x0C else "<"
                return [f"{{ Va64Vec128 _a = ctx->v[{rn}], _b = ctx->v[{rm}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{f}[_i] = (_a.{f}[_i] {cmp} _b.{f}[_i]) ? _a.{f}[_i] : _b.{f}[_i];{clr} }}"]
            if opcode == 0x08:  # SSHL (u=0) / USHL (u=1)
                f = sfld if u == 0 else ufld
                return [f"{{ Va64Vec128 _a = ctx->v[{rn}], _b = ctx->v[{rm}]; for (int _i = 0; _i < {lanes}; ++_i) {{ int _sh = (int8_t)_b.{ufld}[_i]; ctx->v[{rd}].{f}[_i] = (_sh >= 0) ? ((_sh < {esize}) ? (_a.{f}[_i] << _sh) : 0) : ((-_sh < {esize}) ? (_a.{f}[_i] >> (-_sh)) : 0); }}{clr} }}"]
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
            sfld = "i64" if is_f64 else "i32"
            ufld = "u64" if is_f64 else "u32"
            stype = "int64_t" if is_f64 else "int32_t"
            utype = "uint64_t" if is_f64 else "uint32_t"
            ftype = "double" if is_f64 else "float"
            ones = "0xFFFFFFFFFFFFFFFFull" if is_f64 else "0xFFFFFFFFu"
            if opcode == 0x0F and u == 0 and op_hi == 1:  # FABS
                fn = "fabs" if is_f64 else "fabsf"
                return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{fld}[_i] = {fn}(_s.{fld}[_i]);{clr} }}"]
            if opcode == 0x0F and u == 1 and op_hi == 1:  # FNEG
                return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{fld}[_i] = -_s.{fld}[_i];{clr} }}"]
            if opcode == 0x1F and u == 1 and op_hi == 1:  # FSQRT
                fn = "sqrt" if is_f64 else "sqrtf"
                return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{fld}[_i] = {fn}(_s.{fld}[_i]);{clr} }}"]
            if opcode == 0x1D and op_hi == 0:  # SCVTF (u=0) / UCVTF (u=1)
                srcf = sfld if u == 0 else ufld
                return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{fld}[_i] = ({ftype})_s.{srcf}[_i];{clr} }}"]
            if opcode == 0x1B and op_hi == 1:  # FCVTZS (u=0) / FCVTZU (u=1)
                dstf = sfld if u == 0 else ufld
                dstt = stype if u == 0 else utype
                return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{dstf}[_i] = ({dstt})_s.{fld}[_i];{clr} }}"]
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
            sfld = {8: "i8", 16: "i16", 32: "i32", 64: "i64"}[esize]
            ones = {8: "0xFFu", 16: "0xFFFFu", 32: "0xFFFFFFFFu", 64: "0xFFFFFFFFFFFFFFFFull"}[esize]
            if opcode == 0x0B:  # ABS (u=0) / NEG (u=1)
                if u == 0:
                    return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{sfld}[_i] = (_s.{sfld}[_i] < 0) ? -_s.{sfld}[_i] : _s.{sfld}[_i];{clr} }}"]
                return [f"{{ Va64Vec128 _s = ctx->v[{rn}]; for (int _i = 0; _i < {lanes}; ++_i) ctx->v[{rd}].{sfld}[_i] = -_s.{sfld}[_i];{clr} }}"]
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
        if opcode == 0x0F and q == 1 and size == 0:  # FMAXV.4S (u=0) / FMINV.4S (u=1)
            fn = "va64_simd_fmaxv_f32" if u == 0 else "va64_simd_fminv_f32"
            return [f"ctx->v[{rd}].u64[0] = 0ull; ctx->v[{rd}].u64[1] = 0ull; ctx->v[{rd}].f32[0] = {fn}(ctx->v[{rn}]);"]

    return None


def lift_insn(va: int, insn: int, fn_start: int, fn_end: int,
              known_funcs: Dict[int, str], labels: Set[int]) -> Tuple[List[str], bool]:
    """Decode one 32-bit little-endian AArch64 instruction into C11 lines.
    Returns (lines, supported)."""

    def branch_target(target_va: int) -> str:
        if fn_start <= target_va < fn_end:
            labels.add(target_va)
            return f"goto L_{target_va:016x};"
        if target_va in known_funcs:
            return f"{known_funcs[target_va]}(ctx); return;"
        return f"if (ctx->prx) {{ va64_dispatch_call(ctx, 0x{target_va:016x}ull); }} return;"

    def call_target(target_va: int) -> str:
        ret_va = va + 4
        if target_va in known_funcs:
            return f"ctx->x[30] = 0x{ret_va:016x}ull; {known_funcs[target_va]}(ctx);"
        return f"ctx->x[30] = 0x{ret_va:016x}ull; if (ctx->prx) {{ va64_dispatch_call(ctx, 0x{target_va:016x}ull); }}"

    # System: NOP / HINT / Barriers / CLREX / MRS TPIDR_EL0 / BRK
    if insn == 0xD503201F or (insn & 0xFFFFF01F) == 0xD503201F:
        return ["/* nop/hint */"], True
    if (insn & 0xFFFFF000) == 0xD5033000:  # CLREX / DSB / DMB / ISB
        return ["__sync_synchronize();"], True
    if (insn & 0xFFFFFFE0) == 0xD53BD040:  # MRS Xt, TPIDR_EL0
        rt = insn & 0x1F
        return [r_write(rt, "ctx->tpidr_el0", False, 1)], True
    if (insn & 0xFFFFFFE0) == 0xD53BE040:  # MRS Xt, CNTVCT_EL0 (fallback counter)
        rt = insn & 0x1F
        return [r_write(rt, "0ull", False, 1)], True
    if (insn & 0xFFE0001F) == 0xD4200000:  # BRK #imm
        return ["return; /* brk trap */"], True

    # RET (Rn)
    if (insn & 0xFFFFFC1F) == 0xD65F0000:
        rn = (insn >> 5) & 0x1F
        return [f"ctx->pc = {r_read(rn, False, 1)}; return;"], True

    # BR / BLR
    if (insn & 0xFFFFFC1F) == 0xD61F0000:
        rn = (insn >> 5) & 0x1F
        return [f"ctx->pc = {r_read(rn, False, 1)}; if (ctx->prx) {{ va64_dispatch_call(ctx, ctx->pc); }} return;"], True
    if (insn & 0xFFFFFC1F) == 0xD63F0000:
        rn = (insn >> 5) & 0x1F
        return [f"ctx->x[30] = 0x{va + 4:016x}ull; ctx->pc = {r_read(rn, False, 1)}; if (ctx->prx) {{ va64_dispatch_call(ctx, ctx->pc); }}"], True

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
        fn = ("va64_subs64" if sub else "va64_adds64") if sf else ("va64_subs32" if sub else "va64_adds32")
        rhs = f"({b} + (1u - {c}))" if sub else f"({b} + {c})"
        return [r_write(rd, f"{fn}({a}, {rhs}, &ctx->nzcv)", False, sf)], True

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
            st = "int64_t" if sf else "int32_t"
            return [r_write(rd, f"(({b}) ? (({st})({a}) / ({st})({b})) : 0)", False, sf)], True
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
    if (insn & 0x5FFFF000) == 0x5AC00000:
        sf = (insn >> 31) & 1
        op = (insn >> 10) & 0x3F
        rn = (insn >> 5) & 0x1F
        rd = insn & 0x1F
        a = r_read(rn, False, sf)
        if op == 0:
            return [r_write(rd, f"va64_rbit64({a})" if sf else f"(va64_rbit64((uint64_t){a}) >> 32)", False, sf)], True
        if op == 1:  # REV16
            return [r_write(rd, f"va64_rev16_64((uint64_t){a})", False, sf)], True
        if op == 2:  # REV32 (32-bit REV or 64-bit REV32)
            return [r_write(rd, f"va64_rev32_64((uint64_t){a})", False, sf)], True
        if op == 3 and sf:
            return [r_write(rd, f"va64_rev64({a})", False, 1)], True
        if op == 4:
            return [r_write(rd, f"va64_clz64({a})" if sf else f"(va64_clz64((uint64_t){a} << 32))", False, sf)], True
        if op == 5:  # CLS
            if sf:
                return [r_write(rd, f"(va64_clz64((({a}) ^ ((uint64_t)((int64_t)({a}) >> 63))) << 1))", False, 1)], True
            return [r_write(rd, f"(va64_clz64(((uint64_t)((({a}) ^ ((uint32_t)((int32_t)({a}) >> 31))) << 1)) << 32))", False, 0)], True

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
        if o1 == 0:  # Single register (LDXR/STXR/LDAR/STLR)
            if is_load:
                ld_fn = ("va64_ld8", "va64_ld16", "va64_ld32", "va64_ld64")[size]
                return [f"__sync_synchronize(); {r_write(rt, f'{ld_fn}(ctx->arena, {ea})', False, 1 if size == 3 else 0)}"], True
            else:
                st_fn = ("va64_st8", "va64_st16", "va64_st32", "va64_st64")[size]
                cast = ("(uint8_t)", "(uint16_t)", "(uint32_t)", "(uint64_t)")[size]
                status = f" {r_write(rs, '0u', False, 0)}" if o2 == 0 else ""
                return [f"__sync_synchronize(); {st_fn}(ctx->arena, {ea}, {cast}{r_read(rt, False, 1 if size == 3 else 0)});{status}"], True
        elif o2 == 0 and size in (2, 3):  # Pair exclusive (LDXP/STXP)
            sf = 1 if size == 3 else 0
            step = 8 if sf else 4
            if is_load:
                ld_fn = "va64_ld64" if sf else "va64_ld32"
                return [f"{{ uint64_t _ea = {ea}; __sync_synchronize(); {r_write(rt, f'{ld_fn}(ctx->arena, _ea)', False, sf)} {r_write(rt2, f'{ld_fn}(ctx->arena, _ea + {step}u)', False, sf)} }}"], True
            else:
                st_fn = "va64_st64" if sf else "va64_st32"
                return [f"{{ uint64_t _ea = {ea}; __sync_synchronize(); {st_fn}(ctx->arena, _ea, {r_read(rt, False, sf)}); {st_fn}(ctx->arena, _ea + {step}u, {r_read(rt2, False, sf)}); {r_write(rs, '0u', False, 0)} }}"], True

    # PC-relative Literal Load: LDR Wt/Xt/LDRSW/St/Dt/Qt, label
    if (insn & 0x3B000000) == 0x18000000:
        opc = (insn >> 30) & 3
        vbit = (insn >> 26) & 1
        imm19 = sign_extend((insn >> 5) & 0x7FFFF, 19) * 4
        rt = insn & 0x1F
        ea = f"0x{(va + imm19) & 0xFFFFFFFFFFFFFFFF:016x}ull"
        if not vbit:
            if opc == 0:
                return [r_write(rt, f"va64_ld32(ctx->arena, {ea})", False, 0)], True
            if opc == 1:
                return [r_write(rt, f"va64_ld64(ctx->arena, {ea})", False, 1)], True
            if opc == 2:
                return [r_write(rt, f"(uint64_t)(int64_t)va64_lds32(ctx->arena, {ea})", False, 1)], True
            return ["/* prfm literal */"], True
        else:
            if opc == 0:
                return [f"ctx->v[{rt}].u64[0] = 0ull; ctx->v[{rt}].u64[1] = 0ull; ctx->v[{rt}].f32[0] = va64_ldf32(ctx->arena, {ea});"], True
            if opc == 1:
                return [f"ctx->v[{rt}].u64[1] = 0ull; ctx->v[{rt}].f64[0] = va64_ldf64(ctx->arena, {ea});"], True
            if opc == 2:
                return [f"ctx->v[{rt}] = va64_ld128(ctx->arena, {ea});"], True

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
            sf = 1 if opc == 2 else 0
            scale = 8 if opc == 2 else 4
            off = imm7 * scale
            addr_expr = f"({base} + (int64_t){off})" if mode in (0, 2, 3) else base
            out = [f"{{ uint64_t _ea = {addr_expr};"]
            if is_load:
                if opc == 1:  # LDPSW
                    out.append(f"  {r_write(rt, '(uint64_t)(int64_t)va64_lds32(ctx->arena, _ea)', False, 1)}")
                    out.append(f"  {r_write(rt2, '(uint64_t)(int64_t)va64_lds32(ctx->arena, _ea + 4u)', False, 1)}")
                else:
                    ld_fn = "va64_ld64" if sf else "va64_ld32"
                    out.append(f"  {r_write(rt, f'{ld_fn}(ctx->arena, _ea)', False, sf)}")
                    out.append(f"  {r_write(rt2, f'{ld_fn}(ctx->arena, _ea + {scale}u)', False, sf)}")
            else:
                st_fn = "va64_st64" if sf else "va64_st32"
                out.append(f"  {st_fn}(ctx->arena, _ea, {r_read(rt, False, sf)});")
                out.append(f"  {st_fn}(ctx->arena, _ea + {scale}u, {r_read(rt2, False, sf)});")
            if mode == 3:
                out.append(f"  {r_write(rn, '_ea', True, 1)}")
            elif mode == 1:
                out.append(f"  {r_write(rn, f'(_ea + (int64_t){off})', True, 1)}")
            out.append("}")
            return [" ".join(out)], True
        elif vbit and opc in (0, 1, 2):
            scale = (4, 8, 16)[opc]
            off = imm7 * scale
            addr_expr = f"({base} + (int64_t){off})" if mode in (0, 2, 3) else base
            out = [f"{{ uint64_t _ea = {addr_expr};"]
            if opc == 0:  # S (32-bit)
                if is_load:
                    out.append(f"  ctx->v[{rt}].u64[0] = 0ull; ctx->v[{rt}].u64[1] = 0ull; ctx->v[{rt}].f32[0] = va64_ldf32(ctx->arena, _ea);")
                    out.append(f"  ctx->v[{rt2}].u64[0] = 0ull; ctx->v[{rt2}].u64[1] = 0ull; ctx->v[{rt2}].f32[0] = va64_ldf32(ctx->arena, _ea + 4u);")
                else:
                    out.append(f"  va64_stf32(ctx->arena, _ea, ctx->v[{rt}].f32[0]); va64_stf32(ctx->arena, _ea + 4u, ctx->v[{rt2}].f32[0]);")
            elif opc == 1:  # D (64-bit)
                if is_load:
                    out.append(f"  ctx->v[{rt}].u64[1] = 0ull; ctx->v[{rt}].f64[0] = va64_ldf64(ctx->arena, _ea);")
                    out.append(f"  ctx->v[{rt2}].u64[1] = 0ull; ctx->v[{rt2}].f64[0] = va64_ldf64(ctx->arena, _ea + 8u);")
                else:
                    out.append(f"  va64_stf64(ctx->arena, _ea, ctx->v[{rt}].f64[0]); va64_stf64(ctx->arena, _ea + 8u, ctx->v[{rt2}].f64[0]);")
            else:  # Q (128-bit)
                if is_load:
                    out.append(f"  ctx->v[{rt}] = va64_ld128(ctx->arena, _ea); ctx->v[{rt2}] = va64_ld128(ctx->arena, _ea + 16u);")
                else:
                    out.append(f"  va64_st128(ctx->arena, _ea, ctx->v[{rt}]); va64_st128(ctx->arena, _ea + 16u, ctx->v[{rt2}]);")
            if mode == 3:
                out.append(f"  {r_write(rn, '_ea', True, 1)}")
            elif mode == 1:
                out.append(f"  {r_write(rn, f'(_ea + (int64_t){off})', True, 1)}")
            out.append("}")
            return [" ".join(out)], True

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
            clr = f"ctx->v[{rd}].u64[0] = 0ull; ctx->v[{rd}].u64[1] = 0ull; " if ftype == 0 else f"ctx->v[{rd}].u64[1] = 0ull; "
            a, n, m = f"ctx->v[{ra}].{lane}", f"ctx->v[{rn}].{lane}", f"ctx->v[{rm}].{lane}"
            if o1 == 0 and o0 == 0:
                rhs = f"({a} + ({n} * {m}))"
            elif o1 == 0 and o0 == 1:
                rhs = f"({a} - ({n} * {m}))"
            elif o1 == 1 and o0 == 0:
                rhs = f"(-{a} - ({n} * {m}))"
            else:
                rhs = f"(-{a} + ({n} * {m}))"
            return [f"{{ {'float' if ftype == 0 else 'double'} _r = {rhs}; {clr}ctx->v[{rd}].{lane} = _r; }}"], True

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
                return [f"ctx->v[{rd}].{lane} = {expr};"], True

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
            return [f"ctx->v[{rd}].{lane} = va64_cond_holds(ctx->nzcv, {cond}u) ? ctx->v[{rn}].{lane} : ctx->v[{rm}].{lane};"], True

    # Scalar Floating-Point FMOV (immediate)
    if (insn & 0x5F201FE0) == 0x1E201000:
        ftype = (insn >> 22) & 3
        imm8 = (insn >> 13) & 0xFF
        rd = insn & 0x1F
        if ftype in (0, 1):
            fv = decode_fp8_imm(imm8)
            if ftype == 0:
                return [f"ctx->v[{rd}].u64[0] = 0ull; ctx->v[{rd}].u64[1] = 0ull; ctx->v[{rd}].f32[0] = {fv!r}f;"], True
            return [f"ctx->v[{rd}].u64[1] = 0ull; ctx->v[{rd}].f64[0] = {fv!r};"], True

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
            if rmode == 0 and opcode == 2:  # SCVTF
                st = "(int64_t)" if sf else "(int32_t)"
                return [f"ctx->v[{rd}].u64[0] = 0ull; ctx->v[{rd}].u64[1] = 0ull; ctx->v[{rd}].{lane} = ({ft}){st}{r_read(rn, False, sf)};"], True
            if rmode == 0 and opcode == 3:  # UCVTF
                return [f"ctx->v[{rd}].u64[0] = 0ull; ctx->v[{rd}].u64[1] = 0ull; ctx->v[{rd}].{lane} = ({ft}){r_read(rn, False, sf)};"], True
            if opcode in (0, 1, 4, 5):  # FCVT{N,P,M,Z,A}{S,U}
                is_u = (opcode & 1) == 1
                dst_t = ("uint64_t" if is_u else "int64_t") if sf else ("uint32_t" if is_u else "int32_t")
                src = f"ctx->v[{rn}].{lane}"
                if rmode == 3:  # Z (trunc)
                    conv = src
                elif rmode == 1:  # P (ceil)
                    conv = f"{'ceilf' if ftype == 0 else 'ceil'}({src})"
                elif rmode == 2:  # M (floor)
                    conv = f"{'floorf' if ftype == 0 else 'floor'}({src})"
                else:  # N / A (round)
                    conv = f"{'roundf' if ftype == 0 else 'round'}({src})"
                return [r_write(rd, f"({dst_t})({conv})", False, sf)], True
            if rmode == 0 and opcode == 6:  # FMOV FP -> GPR
                uf = "u32[0]" if ftype == 0 else "u64[0]"
                return [r_write(rd, f"ctx->v[{rn}].{uf}", False, sf)], True
            if rmode == 0 and opcode == 7:  # FMOV GPR -> FP
                uf = "u32[0]" if ftype == 0 else "u64[0]"
                return [f"ctx->v[{rd}].u64[0] = 0ull; ctx->v[{rd}].u64[1] = 0ull; ctx->v[{rd}].{uf} = {r_read(rn, False, sf)};"], True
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
            if opcode == 0:
                return [f"ctx->v[{rd}].{lane} = ctx->v[{rn}].{lane};"], True
            if opcode == 1:
                return [f"ctx->v[{rd}].{lane} = fabs{sfx}(ctx->v[{rn}].{lane});"], True
            if opcode == 2:
                return [f"ctx->v[{rd}].{lane} = -ctx->v[{rn}].{lane};"], True
            if opcode == 3:
                return [f"ctx->v[{rd}].{lane} = sqrt{sfx}(ctx->v[{rn}].{lane});"], True
            if opcode == 4:  # FCVT Sd, Dn
                return [f"{{ float _r = (float)ctx->v[{rn}].{lane}; ctx->v[{rd}].u64[0] = 0ull; ctx->v[{rd}].u64[1] = 0ull; ctx->v[{rd}].f32[0] = _r; }}"], True
            if opcode == 5:  # FCVT Dd, Sn
                return [f"{{ double _r = (double)ctx->v[{rn}].{lane}; ctx->v[{rd}].u64[1] = 0ull; ctx->v[{rd}].f64[0] = _r; }}"], True
            if opcode in (8, 12, 14, 15):  # FRINTN/A/X/I
                return [f"ctx->v[{rd}].{lane} = rint{sfx}(ctx->v[{rn}].{lane});"], True
            if opcode == 9:  # FRINTP
                return [f"ctx->v[{rd}].{lane} = ceil{sfx}(ctx->v[{rn}].{lane});"], True
            if opcode == 10:  # FRINTM
                return [f"ctx->v[{rd}].{lane} = floor{sfx}(ctx->v[{rn}].{lane});"], True
            if opcode == 11:  # FRINTZ
                return [f"ctx->v[{rd}].{lane} = trunc{sfx}(ctx->v[{rn}].{lane});"], True

    # NEON / ASIMD
    simd_res = lift_simd(insn)
    if simd_res is not None:
        return simd_res, True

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
    ap.add_argument("-o", "--output", type=Path, default=None, help="Output C11 source file")
    ap.add_argument("--raw-va", type=lambda s: int(s, 0), default=None,
                    help="Treat input as raw AArch64 code at this guest base VA")
    ap.add_argument("--fn-name", default="va64_lifted_entry", help="Function name for --raw-va mode")
    ap.add_argument("--shard-name", default="va64_shard_0", help="Dispatch table symbol prefix")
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
