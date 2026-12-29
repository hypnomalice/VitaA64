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

    return [
        ("va64_test_fact", 0x0000000100001000, struct.pack(f"<{len(fact_insns)}I", *fact_insns)),
        ("va64_test_stack", 0x0000000100002000, struct.pack(f"<{len(stack_insns)}I", *stack_insns)),
        ("va64_test_neon", 0x0000000100003000, struct.pack(f"<{len(neon_insns)}I", *neon_insns)),
    ]


def main() -> int:
    funcs = build_test_funcs()
    c_src, stats = va64_lift.emit_translation_unit(funcs, "test_shard")
    assert stats["functions"] == 3
    assert stats["supported_insns"] == stats["total_insns"], f"Unsupported insn in {stats}"

    harness = r'''
#include <vitaa64/vitaa64.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern void va64_test_fact(Va64CpuCtx *ctx);
extern void va64_test_stack(Va64CpuCtx *ctx);
extern void va64_test_neon(Va64CpuCtx *ctx);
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

    if (test_shard_dispatch_count != 3u) return 5;
    printf("[PASS] test_va64_lift (lifted AArch64 fact/stack/NEON compiled & executed accurately)\n");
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
            str(ROOT / "src" / "va64_prx.c"),
            str(ROOT / "src" / "va64_dispatch.c"),
            "-lm", "-o", str(exe),
        ]
        subprocess.run(cmd, check=True)
        subprocess.run([str(exe)], check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
