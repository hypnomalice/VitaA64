#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
End-to-end verification test for VitaA64's offline AArch64 -> C11 static lifter (va64_lift.py).
Assembles real AArch64 machine code functions (factorial loop, STP/LDP stack frame + mem + bitfield,
and NEON 4xF32 FMLA), lifts them to C11, compiles & executes them against libVitaA64, and checks
exact guest architectural results.
"""

import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import va64_lift  # noqa: E402


def enc_movz_x(rd: int, imm16: int, hw: int = 0) -> int:
    return 0xD2800000 | (hw << 21) | (imm16 << 5) | rd


def enc_subs_imm_x(rd: int, rn: int, imm12: int) -> int:
    return 0xF1000000 | (imm12 << 10) | (rn << 5) | rd


def enc_sub_imm_x(rd: int, rn: int, imm12: int) -> int:
    return 0xD1000000 | (imm12 << 10) | (rn << 5) | rd


def enc_b_cond(cond: int, insn_off: int) -> int:
    return 0x54000000 | ((insn_off & 0x7FFFF) << 5) | cond


def enc_b(insn_off: int) -> int:
    return 0x14000000 | (insn_off & 0x03FFFFFF)


def enc_mul_x(rd: int, rn: int, rm: int) -> int:
    return 0x9B007C00 | (rm << 16) | (rn << 5) | rd  # MADD Xd, Xn, Xm, XZR


def enc_ret(rn: int = 30) -> int:
    return 0xD65F0000 | (rn << 5)


def enc_stp_pre_x(rt: int, rt2: int, rn: int, imm_bytes: int) -> int:
    imm7 = (imm_bytes // 8) & 0x7F
    return 0xA9800000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt


def enc_ldp_post_x(rt: int, rt2: int, rn: int, imm_bytes: int) -> int:
    imm7 = (imm_bytes // 8) & 0x7F
    return 0xA8C00000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt


def enc_str_uimm_x(rt: int, rn: int, imm_bytes: int) -> int:
    return 0xF9000000 | ((imm_bytes // 8) << 10) | (rn << 5) | rt


def enc_ldr_uimm_x(rt: int, rn: int, imm_bytes: int) -> int:
    return 0xF9400000 | ((imm_bytes // 8) << 10) | (rn << 5) | rt


def enc_add_reg_x(rd: int, rn: int, rm: int) -> int:
    return 0x8B000000 | (rm << 16) | (rn << 5) | rd


def enc_fmla_4s(rd: int, rn: int, rm: int) -> int:
    return 0x4E20CC00 | (rm << 16) | (rn << 5) | rd


def enc_fmov_imm_s(rd: int, imm8: int) -> int:
    return 0x1E201000 | ((imm8 & 0xFF) << 13) | rd


def enc_fmadd_s(rd: int, rn: int, rm: int, ra: int) -> int:
    return 0x1F000000 | (rm << 16) | (ra << 10) | (rn << 5) | rd


def enc_fcmp_s(rn: int, rm: int) -> int:
    return 0x1E202000 | (rm << 16) | (rn << 5)


def enc_fcsel_s(rd: int, rn: int, rm: int, cond: int) -> int:
    return 0x1E200C00 | (rm << 16) | (cond << 12) | (rn << 5) | rd


def enc_stur_s(rt: int, rn: int, imm9: int) -> int:
    return 0xBC000000 | ((imm9 & 0x1FF) << 12) | (rn << 5) | rt


def enc_ldur_s(rt: int, rn: int, imm9: int) -> int:
    return 0xBC400000 | ((imm9 & 0x1FF) << 12) | (rn << 5) | rt


def enc_zip1_4s(rd: int, rn: int, rm: int) -> int:
    return 0x4E803800 | (rm << 16) | (rn << 5) | rd


def enc_fmul_elem_4s(rd: int, rn: int, rm: int, idx: int) -> int:
    h = (idx >> 1) & 1
    l = idx & 1
    m = (rm >> 4) & 1
    return 0x4F809000 | (l << 21) | (m << 20) | ((rm & 0xF) << 16) | (h << 11) | (rn << 5) | rd


def build_test_funcs():
    # fn1: factorial(x0) -> x0 (returns x0! for x0 >= 1)
    # 0: movz x1, #1
    # 1: subs xzr, x0, #1     (cmp x0, #1)
    # 2: b.le +4              (-> insn 6)
    # 3: mul  x1, x1, x0
    # 4: sub  x0, x0, #1
    # 5: b    -4              (-> insn 1)
    # 6: add  x0, x1, xzr     (mov x0, x1)
    # 7: ret
    fact_insns = [
        enc_movz_x(1, 1),
        enc_subs_imm_x(31, 0, 1),
        enc_b_cond(0xD, 4),  # LE
        enc_mul_x(1, 1, 0),
        enc_sub_imm_x(0, 0, 1),
        enc_b(-4),
        enc_add_reg_x(0, 1, 31),
        enc_ret(),
    ]

    # fn2: stack_roundtrip(x0, x1) -> stores x0, x1 on guest stack via STP pre-index,
    # reads back via LDR, adds them, restores SP via LDP post-index, returns sum in x0
    stack_insns = [
        enc_stp_pre_x(0, 1, 31, -16),
        enc_ldr_uimm_x(2, 31, 0),
        enc_ldr_uimm_x(3, 31, 8),
        enc_add_reg_x(0, 2, 3),
        enc_ldp_post_x(4, 5, 31, 16),
        enc_ret(),
    ]

    # fn3: neon_fmla(v0, v1, v2) -> v0 = v0 + v1 * v2 (4xF32)
    neon_insns = [
        enc_fmla_4s(0, 1, 2),
        enc_ret(),
    ]

    # fn4: fp_mem -> s0=2.0 (imm8=0x00), s1=1.5 (imm8=0x78), s2=s0 + s0*s1 = 5.0,
    # fcmp s2, s0 -> GT, fcsel s0 = s2 (5.0), stur/ldur roundtrip into s3
    fp_mem_insns = [
        enc_fmov_imm_s(0, 0x00),         # 2.0f (a=0, b=0 -> not_b=1 -> exp=4-3=1 -> 1.0*2^1 = 2.0)
        enc_fmov_imm_s(1, 0x78),         # 1.5f (a=0, b=1 -> not_b=0, cd=3 -> exp=3-3=0, efgh=8 -> 1.5)
        enc_fmadd_s(2, 0, 1, 0),         # 2.0 + 2.0 * 1.5 = 5.0
        enc_fcmp_s(2, 0),                # 5.0 > 2.0 -> GT
        enc_fcsel_s(0, 2, 1, 0xC),       # cond GT -> picks s2 (5.0)
        enc_stur_s(0, 31, -4),
        enc_ldur_s(3, 31, -4),
        enc_ret(),
    ]

    # fn5: simd_zip_elem -> v4 = zip1.4s(v0, v1), v5 = fmul.4s(v4, v2.s[1])
    simd_ext_insns = [
        enc_zip1_4s(4, 0, 1),
        enc_fmul_elem_4s(5, 4, 2, 1),
        enc_ret(),
    ]

    # fn6: atomic_inc32(x0=addr) -> LDXR W1, [X0]; ADD W1, W1, #1; STXR W2, W1, [X0]; CBNZ W2, -3; RET
    atomic_insns = [
        0x885F7C01,  # ldxr w1, [x0]
        0x11000421,  # add  w1, w1, #1
        0x88027C01,  # stxr w2, w1, [x0]
        0x35FFFFA2,  # cbnz w2, -3 (back to ldxr)
        0xAA0103E0,  # mov  x0, x1
        enc_ret(),
    ]

    # fn7: jump_table_switch(w0=idx) -> 0->100, 1->200, 2->300, default->999
    # In-function relative byte/word table at offset +11*4 (44 bytes from start)
    # 0: cmp w0, #2          (7100081f)
    # 1: b.hi +8 -> insn 9   (54000108)
    # 2: adr x9, +36 (insn11)(10000129)
    # 3: ldrsw x8, [x9, w0, uxtw #2] (b8a05928 -> Rm=0, opt=2(UXTW), S=1 -> (2<<13)|(1<<12)=0x5000, +0x800=0x5800)
    # 4: add x8, x9, x8      (8b080128)
    # 5: br  x8              (d61f0100)
    # 6: movz x0, #100; ret  (d2800c80, d65f03c0 -> wait 6 & 7)
    # Let's pack cleanly:
    # 0: cmp w0, #2
    # 1: b.hi +9 (insn 10: default)
    # 2: adr x9, +40 (insn 12: table)
    # 3: ldrsw x8, [x9, w0, uxtw #2]
    # 4: add x8, x8, x9
    # 5: br x8
    # 6: movz x0, #100
    # 7: ret
    # 8: movz x0, #200
    # 9: ret
    # 10: movz x0, #999
    # 11: ret
    # 12: table[0] = -24 (insn 6 - insn 12), table[1] = -16 (insn 8 - insn 12), table[2] = -24 (insn 6)
    jt_insns = [
        0x7100081F,  # 0: cmp w0, #2
        0x54000128,  # 1: b.hi +9 (-> insn 10)
        0x10000149,  # 2: adr x9, +40 (-> insn 12, imm=40: immhi=10<<5=0x140, immlo=0)
        0xB8A05928,  # 3: ldrsw x8, [x9, w0, uxtw #2]
        0x8B090108,  # 4: add x8, x8, x9
        0xD61F0100,  # 5: br x8
        enc_movz_x(0, 100),  # 6
        enc_ret(),           # 7
        enc_movz_x(0, 200),  # 8
        enc_ret(),           # 9
        enc_movz_x(0, 999),  # 10 (default)
        enc_ret(),           # 11
        (-24) & 0xFFFFFFFF,  # 12: table[0] -> insn 6
        (-16) & 0xFFFFFFFF,  # 13: table[1] -> insn 8
        (-24) & 0xFFFFFFFF,  # 14: table[2] -> insn 6
    ]

    # fn8: audit_fixes -> exercises every lifted ISA fix in one compiled & executed function:
    # - SSHR.4S (sh=32, immh=4, immb=0 -> 0x4F200400): v1 = sshr(v0, #32)
    # - USHR.4S (sh=32, op=1 -> 0x6F200400): v2 = ushr(v0, #32)
    # - SSRA.4S (sh=32 -> 0x4F201400): v3 = ssra(v3, v0, #32)
    # - SHRN.4H (esize=16, immh=2, immb=4 -> sh=12 -> 0x0F148400): v4 = shrn(v0, #12)
    # - SSHLL.4S (esize=16, immh=2, immb=1 -> sh=1 -> 0x0F11A400): v5 = sshll(v4, #1)
    # - SMOV X6, V0.S[0] (Q=1, imm5=0x04, imm4=0x5 -> 0x4E042C06)
    # - CMGT.4S v7, v0, v6 (Q=1, u=0, size=2, opc=0x06 -> 0x4EA63407)
    # - SMAX.4S v8, v0, v6 (Q=1, u=0, size=2, opc=0x0C -> 0x4EA66408)
    # - SSHL.4S v9, v0, v10 (Q=1, u=0, size=2, opc=0x08 -> 0x4EAA4409)
    # - ABS.4S  v11, v0 (Q=1, u=0, size=2, opc=0x0B -> 0x4EA0B80B)
    # - NEG.4S  v12, v0 (Q=1, u=1, size=2, opc=0x0B -> 0x6EA0B80C)
    # - ORR.4S  v13, #0x55 (Q=1, op=0, cmode=1, imm8=0x55 -> abc=2, defgh=0x15 -> 0x4F0216AD)
    # - FMAXV   s14, v15.4s (Q=1, u=0, size=2, opc=0x0F -> 0x4EB0F9EE)
    # - FABS    s16, s16 (ftype=0, opc=1 -> 0x1E20C210; must zero upper 96 bits!)
    # - FCVTNS  w1, s17 (sf=0, ftype=0, rmode=0, opc=0 -> 0x1E200221)
    # - CLZ     w2, w2  (sf=0, op=4 -> 0x5AC01042)
    # - CLS     w3, w3  (sf=0, op=5 -> 0x5AC01463)
    # - CLS     x4, x4  (sf=1, op=5 -> 0xDAC01484)
    # - SDIV    w5, w5, w7 (sf=0, op2=3 -> 0x1AC70CA5)
    # - MRS     x8, CNTVCT_EL0 (0xD53BE048)
    audit_insns = [
        0x4F200401,  # sshr v1.4s, v0.4s, #32
        0x6F200402,  # ushr v2.4s, v0.4s, #32
        0x4F201403,  # ssra v3.4s, v0.4s, #32
        0x0F148404,  # shrn v4.4h, v0.4s, #12
        0x0F11A485,  # sshll v5.4s, v4.4h, #1
        0x4E042C06,  # smov x6, v0.s[0]
        0x4EA63407,  # cmgt v7.4s, v0.4s, v6.4s
        0x4EA66408,  # smax v8.4s, v0.4s, v6.4s
        0x4EAA4409,  # sshl v9.4s, v0.4s, v10.4s
        0x4EA0B80B,  # abs  v11.4s, v0.4s
        0x6EA0B80C,  # neg  v12.4s, v0.4s
        0x4F0216AD,  # orr  v13.4s, #0x55
        0x4EB0F9EE,  # fmaxv s14, v15.4s
        0x1E20C210,  # fabs s16, s16
        0x1E200221,  # fcvtns w1, s17
        0x5AC01042,  # clz w2, w2
        0x5AC01463,  # cls w3, w3
        0xDAC01484,  # cls x4, x4
        0x1AC70CA5,  # sdiv w5, w5, w7
        0xD53BE048,  # mrs x8, cntvct_el0
        enc_ret(),
    ]

    # fn9: wave1_peepholes ->
    # 1) Counted loop: SUBS X0, X0, #1; B.NE -2 (fused without va64_subs64!)
    # 2) Deferred compare across 2 intervening insns: CMP X1, X2; ADD X3, X3, #10; ADD X4, X4, #20; B.LT +2
    # 3) Extended-reg CMP: CMP X1, W2, SXTW; CSEL X5, X1, X2, GT
    # 4) FCMP + B.GT / FCSEL (already tested in fn4, verify fused without va64_fcmp_f32!)
    wave1_insns = [
        enc_movz_x(6, 0),            # 0: x6 = 0 (accumulator)
        # loop:
        enc_add_reg_x(6, 6, 0),      # 1: x6 += x0
        enc_subs_imm_x(0, 0, 1),     # 2: subs x0, x0, #1 (Rd != 31!)
        enc_b_cond(0x1, -2),         # 3: b.ne loop (insn 1)
        # deferred compare across 2 intervening insns:
        enc_subs_imm_x(31, 1, 5),    # 4: cmp x1, #5
        0x91002863,                  # 5: add x3, x3, #10
        0x91005084,                  # 6: add x4, x4, #20
        enc_b_cond(0xB, 2),          # 7: b.lt +2 (-> insn 9, skips insn 8)
        enc_movz_x(3, 999),          # 8: skipped when x1 < 5
        # extended-reg CMP (SUBS XZR, X1, W2, SXTW): sf=1, op=1, S=1, 0x0B200000 -> 0xEB22C03F
        0xEB22C03F,                  # 9: cmp x1, w2, sxtw (rm=2, opt=6(SXTW), rn=1, rd=31)
        0x9A82C025,                  # 10: csel x5, x1, x2, gt (cond=0xC)
        enc_ret(),                   # 11
    ]

    return [
        ("va64_test_fact", 0x0000000100001000, struct.pack(f"<{len(fact_insns)}I", *fact_insns)),
        ("va64_test_stack", 0x0000000100002000, struct.pack(f"<{len(stack_insns)}I", *stack_insns)),
        ("va64_test_neon", 0x0000000100003000, struct.pack(f"<{len(neon_insns)}I", *neon_insns)),
        ("va64_test_fp_mem", 0x0000000100004000, struct.pack(f"<{len(fp_mem_insns)}I", *fp_mem_insns)),
        ("va64_test_simd_ext", 0x0000000100005000, struct.pack(f"<{len(simd_ext_insns)}I", *simd_ext_insns)),
        ("va64_test_atomic", 0x0000000100006000, struct.pack(f"<{len(atomic_insns)}I", *atomic_insns)),
        ("va64_test_switch", 0x0000000100007000, struct.pack(f"<{len(jt_insns)}I", *jt_insns)),
        ("va64_test_audit_fixes", 0x0000000100008000, struct.pack(f"<{len(audit_insns)}I", *audit_insns)),
        ("va64_test_wave1", 0x0000000100009000, struct.pack(f"<{len(wave1_insns)}I", *wave1_insns)),
    ]


def main() -> int:
    # Verify tightened masks reject non-matching opcodes (LD3R sbit=1, MTE ADDG bit23=1)
    assert va64_lift.lift_simd(0x4D40D800) is None, "LD3R (sbit=1) must not decode as LD1R!"
    _, addg_ok = va64_lift.lift_insn(0x1000, 0x91800000, 0x1000, 0x1010, {}, set())
    assert not addg_ok, "MTE ADDG (bit 23=1) must not decode as ADD (imm)!"

    # Regression: rotated bitmask immediates (ORR W8, WZR, #32 = 0x321b03e8; 64-bit rotated masks)
    assert va64_lift.decode_bitmask_imm(0, 0, 27, 0) == 0x20, "ORR W8, WZR, #32 must decode to 0x20"
    assert va64_lift.decode_bitmask_imm(0, 0, 16, 7) == 0x00FF0000, "32-bit rotated byte mask failed"
    assert va64_lift.decode_bitmask_imm(1, 1, 32, 0) == 0x100000000, "64-bit rotated bit32 mask failed"
    assert va64_lift.decode_bitmask_imm(1, 0, 1, 0x3C) == 0xAAAAAAAAAAAAAAAA, "64-bit repeating 0xAA.. mask failed"

    # Verify va64_shard_plan computes max(va + size) for overlapping/nested symbols
    import va64_shard_plan  # noqa: E402
    plan = va64_shard_plan.plan_shards(
        [{"va": "0x1000", "size": 0x400, "name": "outer"},
         {"va": "0x1100", "size": 0x20, "name": "inner"}],
        max_shard_bytes=1024 * 1024, thumb_expansion=4.0,
    )
    assert int(plan[0]["va_end"], 0) == 0x1400, f"Expected va_end=0x1400, got {plan[0]['va_end']}"

    # Verify va64_shard_plan --hot-funcs splits pinned arm-O3 hot shards from thumb-Os cold shards
    hot_plan = va64_shard_plan.plan_shards(
        [{"va": "0x1000", "size": 0x100, "name": "hot_inner"},
         {"va": "0x2000", "size": 0x100, "name": "cold_init"}],
        max_shard_bytes=1024 * 1024, thumb_expansion=1.6,
        hot_names={"hot_inner"},
    )
    assert len(hot_plan) == 2 and hot_plan[0]["pinned"] is True and hot_plan[0]["mode"] == "arm-O3"
    assert hot_plan[1]["pinned"] is False and hot_plan[1]["mode"] == "thumb-Os"

    # Verify optional monomorphic call-site IC emission for BLR and cross-shard BL
    ic_insns = [0x94001000, 0xD63F0100, enc_ret()]  # bl +0x4000; blr x8; ret
    ic_src, _, _ = va64_lift.lift_function("va64_test_ic", 0x1000, struct.pack("<3I", *ic_insns), {}, emit_ic=True)
    assert ic_src.count("va64_call_ic(") == 2, f"Expected 2 monomorphic call-site ICs:\n{ic_src}"

    funcs = build_test_funcs()
    c_src, stats = va64_lift.emit_translation_unit(funcs, "test_shard")
    assert stats["functions"] == 9
    # fn7 embeds 3 raw jump-table data words; all other instructions must be 100% supported
    assert stats["supported_insns"] == stats["total_insns"] - 3, f"Unexpected unsupported insns: {stats}"
    assert "switch (ctx->pc)" in c_src, "Jump-table BR Xn was not recovered as switch!"
    assert "va64_mem_ldxr" in c_src and "va64_mem_stxr" in c_src, "LDXR/STXR not lowered to real atomics!"
    assert "va64_vset_f32" in c_src, "Scalar F32 writes should use va64_vset_f32!"
    assert "va64_fcmp_f32" not in c_src, "FCMP + FCSEL in fn4 should be fused natively!"
    w1_fn = c_src[c_src.index("void va64_test_wave1"):]
    assert "va64_subs64" not in w1_fn, f"Peephole B failed to fuse wave1 compares:\n{w1_fn}"

    harness = r'''
#include <vitaa64/vitaa64.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern void va64_test_fact(Va64CpuCtx *ctx);
extern void va64_test_stack(Va64CpuCtx *ctx);
extern void va64_test_neon(Va64CpuCtx *ctx);
extern void va64_test_fp_mem(Va64CpuCtx *ctx);
extern void va64_test_simd_ext(Va64CpuCtx *ctx);
extern void va64_test_atomic(Va64CpuCtx *ctx);
extern void va64_test_switch(Va64CpuCtx *ctx);
extern void va64_test_audit_fixes(Va64CpuCtx *ctx);
extern void va64_test_wave1(Va64CpuCtx *ctx);
extern const Va64FnEntry test_shard_dispatch[];
extern const uint32_t test_shard_dispatch_count;

int main(void) {
    uint8_t stack_mem[4096];
    memset(stack_mem, 0, sizeof(stack_mem));

    Va64Arena arena;
    va64_arena_init(&arena, 0x0000007000000000ull);
    if (va64_arena_map(&arena, 0x0000007F00000000ull, stack_mem, sizeof(stack_mem), 3u) != VA64_OK) {
        fprintf(stderr, "arena map failed\n");
        return 1;
    }

    Va64CpuCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.arena = &arena;
    ctx.sp = 0x0000007F00000800ull;

    /* 1. Factorial(10) == 3628800 */
    ctx.x[0] = 10u;
    va64_test_fact(&ctx);
    if (ctx.x[0] != 3628800ull) {
        fprintf(stderr, "fact(10) mismatch: got %llu\n", (unsigned long long)ctx.x[0]);
        return 2;
    }

    /* 2. Stack STP/LDR/LDP roundtrip: 1234 + 5678 == 6912, SP preserved */
    uint64_t sp_before = ctx.sp;
    ctx.x[0] = 1234ull;
    ctx.x[1] = 5678ull;
    va64_test_stack(&ctx);
    if (ctx.x[0] != 6912ull || ctx.sp != sp_before) {
        fprintf(stderr, "stack mismatch: x0=%llu sp=%llx\n",
                (unsigned long long)ctx.x[0], (unsigned long long)ctx.sp);
        return 3;
    }

    /* 3. NEON 4xF32 FMLA: [1,2,3,4] + [2,3,4,5]*[10,10,10,10] == [21,32,43,54] */
    for (int i = 0; i < 4; ++i) {
        ctx.v[0].f32[i] = (float)(i + 1);
        ctx.v[1].f32[i] = (float)(i + 2);
        ctx.v[2].f32[i] = 10.0f;
    }
    va64_test_neon(&ctx);
    float expected[4] = { 21.0f, 32.0f, 43.0f, 54.0f };
    for (int i = 0; i < 4; ++i) {
        if (fabsf(ctx.v[0].f32[i] - expected[i]) > 1e-5f) {
            fprintf(stderr, "neon[%d] mismatch: %f\n", i, ctx.v[0].f32[i]);
            return 4;
        }
    }

    /* 4. Scalar FP (FMOV imm + FMADD + FCMP + FCSEL + STUR/LDUR) -> s3 == 5.0f */
    va64_test_fp_mem(&ctx);
    if (fabsf(ctx.v[3].f32[0] - 5.0f) > 1e-5f) {
        fprintf(stderr, "fp_mem mismatch: got %f\n", ctx.v[3].f32[0]);
        return 6;
    }

    /* 5. NEON ZIP1.4S + indexed FMUL.4S: v0=[1,2,3,4], v1=[10,20,30,40], v2.s[1]=3.0 -> [3,30,6,60] */
    ctx.v[0].f32[0] = 1.0f; ctx.v[0].f32[1] = 2.0f; ctx.v[0].f32[2] = 3.0f; ctx.v[0].f32[3] = 4.0f;
    ctx.v[1].f32[0] = 10.0f; ctx.v[1].f32[1] = 20.0f; ctx.v[1].f32[2] = 30.0f; ctx.v[1].f32[3] = 40.0f;
    ctx.v[2].f32[0] = 99.0f; ctx.v[2].f32[1] = 3.0f; ctx.v[2].f32[2] = 99.0f; ctx.v[2].f32[3] = 99.0f;
    va64_test_simd_ext(&ctx);
    float exp_zip[4] = { 3.0f, 30.0f, 6.0f, 60.0f };
    for (int i = 0; i < 4; ++i) {
        if (fabsf(ctx.v[5].f32[i] - exp_zip[i]) > 1e-5f) {
            fprintf(stderr, "simd_ext[%d] mismatch: %f\n", i, ctx.v[5].f32[i]);
            return 7;
        }
    }

    /* 6. Real LDXR/STXR CAS atomic increment + failure detection when memory changes */
    uint64_t cell_va = 0x0000007F00000100ull;
    va64_mem_st32(&ctx, 41u, cell_va);
    ctx.x[0] = cell_va;
    va64_test_atomic(&ctx);
    if (ctx.x[0] != 42ull || va64_mem_ld32(&ctx, cell_va) != 42u) {
        fprintf(stderr, "atomic inc mismatch: x0=%llu mem=%u\n",
                (unsigned long long)ctx.x[0], va64_mem_ld32(&ctx, cell_va));
        return 8;
    }
    /* Verify STXR fails (returns 1) if another thread mutates memory after LDXR */
    (void)va64_mem_ldxr(&ctx, 4u, cell_va);
    va64_mem_st32(&ctx, 99u, cell_va);
    if (va64_mem_stxr(&ctx, 4u, cell_va, 43u) != 1u || va64_mem_ld32(&ctx, cell_va) != 99u) {
        fprintf(stderr, "atomic STXR failed to detect contention!\n");
        return 9;
    }

    /* 7. Jump-table BR Xn switch recovery (maps table bytes into guest arena) */
    uint32_t jt_raw[15] = { 0,0,0,0,0,0,0,0,0,0,0,0, (uint32_t)-24, (uint32_t)-16, (uint32_t)-24 };
    va64_arena_map(&arena, 0x0000000100007000ull, jt_raw, sizeof(jt_raw), 1u);
    ctx.x[0] = 0u; va64_test_switch(&ctx); if (ctx.x[0] != 100ull) return 10;
    ctx.x[0] = 1u; va64_test_switch(&ctx); if (ctx.x[0] != 200ull) return 11;
    ctx.x[0] = 2u; va64_test_switch(&ctx); if (ctx.x[0] != 100ull) return 12;
    ctx.x[0] = 5u; va64_test_switch(&ctx); if (ctx.x[0] != 999ull) return 13;

    /* 8. Audit ISA fixes (signed SIMD .s*, sh==esize, SHRN, SSHLL, ORR imm, FMAXV, FABS zero-hi,
     * FCVTNS ties-to-even, CLZ Wd, CLS Wd/Xd, SDIV INT_MIN/-1, CNTVCT) */
    ctx.v[0].s32[0] = INT32_MIN; ctx.v[0].s32[1] = -8; ctx.v[0].s32[2] = 0x00004000; ctx.v[0].s32[3] = 7;
    ctx.v[3].s32[0] = 10; ctx.v[3].s32[1] = 10; ctx.v[3].s32[2] = 10; ctx.v[3].s32[3] = 10;
    ctx.v[6].s32[0] = -10; ctx.v[6].s32[1] = -10; ctx.v[6].s32[2] = 0; ctx.v[6].s32[3] = 10;
    ctx.v[10].s32[0] = 0; ctx.v[10].s32[1] = -40; ctx.v[10].s32[2] = 2; ctx.v[10].s32[3] = 1;
    ctx.v[13].u64[0] = 0x000000AA000000AAull; ctx.v[13].u64[1] = 0x000000AA000000AAull;
    ctx.v[15].f32[0] = -5.0f; ctx.v[15].f32[1] = 42.5f; ctx.v[15].f32[2] = 3.0f; ctx.v[15].f32[3] = 1.0f;
    ctx.v[16].u64[0] = 0xDEADBEEF00000000ull; ctx.v[16].u64[1] = 0xCAFEBABE12345678ull; ctx.v[16].f32[0] = -9.5f;
    ctx.v[17].f32[0] = 2.5f; /* ties-to-even -> 2 */
    ctx.x[2] = 0ull; /* clz w2 -> 32 */
    ctx.x[3] = 0ull; /* cls w3 -> 31 */
    ctx.x[4] = ~0ull;/* cls x4 -> 63 */
    ctx.x[5] = (uint32_t)INT32_MIN;
    ctx.x[7] = (uint32_t)-1;
    ctx.x[8] = 0ull;
    va64_test_audit_fixes(&ctx);
    if (ctx.v[1].s32[0] != -1 || ctx.v[1].s32[3] != 0) return 20;
    if (ctx.v[2].u64[0] != 0ull || ctx.v[2].u64[1] != 0ull) return 21;
    if (ctx.v[3].s32[0] != 9 || ctx.v[3].s32[3] != 10) return 22;
    if (ctx.v[4].u16[2] != 4u || ctx.v[5].s32[2] != 8) return 23;
    if ((int64_t)ctx.x[6] != (int64_t)INT32_MIN) return 24;
    if (ctx.v[7].u32[0] != 0u || ctx.v[7].u32[1] != 0xFFFFFFFFu) return 25;
    if (ctx.v[8].s32[0] != -10 || ctx.v[8].s32[1] != -8 || ctx.v[8].s32[3] != 10) return 26;
    if (ctx.v[9].s32[1] != -1 || ctx.v[9].s32[3] != 14) return 27;
    if (ctx.v[11].s32[0] != INT32_MIN || ctx.v[11].s32[1] != 8) return 28;
    if (ctx.v[12].s32[0] != INT32_MIN || ctx.v[12].s32[1] != 8) return 29;
    if (ctx.v[13].u32[0] != 0xFFu || ctx.v[13].u32[3] != 0xFFu) return 30;
    if (fabsf(ctx.v[14].f32[0] - 42.5f) > 1e-5f || ctx.v[14].u64[1] != 0ull) return 31;
    if (fabsf(ctx.v[16].f32[0] - 9.5f) > 1e-5f || ctx.v[16].u32[1] != 0u || ctx.v[16].u64[1] != 0ull) return 32;
    if (ctx.x[1] != 2ull) return 33;
    if (ctx.x[2] != 32ull || ctx.x[3] != 31ull || ctx.x[4] != 63ull) return 34;
    if ((uint32_t)ctx.x[5] != (uint32_t)INT32_MIN) return 35;
    if (ctx.x[8] == 0ull) return 36;

    /* 9. Wave 1 Peephole B (counted SUBS+B.NE, deferred CMP across 2 insns, ext-reg CMP+CSEL) */
    ctx.x[0] = 10ull; /* sum 10..1 == 55 */
    ctx.x[1] = 3ull;  /* < 5, and > (int32_t)-4 */
    ctx.x[2] = (uint64_t)(uint32_t)(-4); /* SXTW -> -4 */
    ctx.x[3] = 1ull;
    ctx.x[4] = 2ull;
    ctx.x[5] = 0ull;
    va64_test_wave1(&ctx);
    if (ctx.x[0] != 0ull || ctx.x[6] != 55ull) return 40;
    if (ctx.x[3] != 11ull || ctx.x[4] != 22ull) return 41;
    if (ctx.x[5] != 3ull) return 42;

    if (test_shard_dispatch_count != 9u) return 5;
    printf("[PASS] test_va64_lift (fact/stack/NEON/FP-mem/ZIP1/LDXR-STXR-CAS/BR-switch/audit-fixes/wave1-peepholes all verified)\n");
    return 0;
}
'''

    with tempfile.TemporaryDirectory(prefix="va64_lift_test_") as td:
        td_p = Path(td)
        lifted_c = td_p / "lifted.c"
        main_c = td_p / "main.c"
        exe = td_p / "run_lifted"
        lifted_c.write_text(c_src, encoding="utf-8")
        main_c.write_text(harness, encoding="utf-8")

        cc = sys.argv[1] if len(sys.argv) > 1 else "gcc"
        cmd = [
            cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-Wno-unused-parameter",
            "-DVITAA64_HOST_ONLY=1",
            f"-I{ROOT / 'include'}",
            str(lifted_c), str(main_c),
            str(ROOT / "src" / "va64_arena.c"),
            str(ROOT / "src" / "va64_mem.c"),
            str(ROOT / "src" / "va64_prx.c"),
            str(ROOT / "src" / "va64_dispatch.c"),
            "-lm", "-o", str(exe),
        ]
        subprocess.run(cmd, check=True)
        subprocess.run([str(exe)], check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
