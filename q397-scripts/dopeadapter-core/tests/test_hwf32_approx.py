"""f32 的 `.approx` 序列（exp、recip，与除法的落法 A × recip.approx(B)）和它们起步用的 bf16 rsqrt 种子的测试。

板上读回在 `tests/data/hwf32_approx/`（出处、布局与校验和见同目录的 PROVENANCE）：特殊值上的三条序列（两核各
256 格）、rsqrt 种子的整张表（65536 个 bf16 位型，两核）、一个真实 kernel 里的 recip.approx（133 个元素）。
板上数据只覆盖到特殊值与一个真实 kernel；正常值上的整段对照用 calvxus 0.1.11 参考执行器的输出：全部 65536 个
bf16 位型展宽成 f32 喂 exp.approx 与 recip.approx，本模型与它逐位相同时记下的输出摘要（sha256）钉在这里。

参照只能用喂给板子的那份字节算：输入取自上传给设备的段文件，没有按种子重新生成。
"""

from __future__ import annotations

import functools
import hashlib
import re
import struct
import types
from pathlib import Path

from dopeadapter import hwf32 as H

DATA = Path(__file__).resolve().parent / "data" / "hwf32_approx"
SPECIAL = DATA / "f32_special_approx"
SOURCE = Path(H.__file__).read_text(encoding="utf-8")
CORES = 2

#: 特殊值读回里模型有的三条：名 ⇒（每核输出里的字节偏移, 模型）。
SPECIAL_OPS = {
    "recip_approx": (0, lambda m, a, b: m.hw_recip_approx(a)),
    "exp_approx": (3072, lambda m, a, b: m.hw_exp_approx(a)),
    "div_composite": (5120, lambda m, a, b: m.hw_div_approx(a, b)),
}
SPECIAL_PER_CORE, SPECIAL_CELLS = 16384, 256
TABLES = {"rsqrt_tab_norm": 65536, "rsqrt_tab_rest": 66048}  # 每核输出的字节数

#: calvxus 0.1.11 参考执行器在全部 65536 个 bf16 位型（展宽成 f32，下标 = 位型）上的输出，
#: 小端 u32 拼起来的 sha256。
SWEEP_DIGESTS = {
    "exp": "c24f24bac4232cbac0c89104a6db13ee7ba8a1335ea3aca211e7570c9cda37c2",
    "recip": "fabea9493382b4eddab84b32b6b1980a70e097bd971825a820753c375cd905f9",
}


def unpack(fmt: str, data: bytes) -> list[int]:
    return list(struct.unpack(f"<{len(data) // struct.calcsize(fmt)}{fmt}", data))


def load_module(source: str) -> types.ModuleType:
    module = types.ModuleType("hwf32_mutant")
    exec(compile(source, "hwf32_mutant", "exec"), module.__dict__)
    return module


def mutant(old: str, new: str) -> types.ModuleType:
    assert SOURCE.count(old) == 1, f"变异的锚点不在模型源码里，或不止一处：{old}"
    return load_module(SOURCE.replace(old, new))


# ---------------------------------------------------------------- 数据本身


def provenance_sums() -> dict[str, str]:
    table = {}
    for line in (DATA / "PROVENANCE").read_text(encoding="utf-8").splitlines():
        if match := re.fullmatch(r"([0-9a-f]{64})  (\S+)", line):
            table[match[2]] = match[1]
    return table


def test_the_readbacks_are_exactly_the_files_provenance_lists_with_the_same_checksums():
    table = provenance_sums()
    on_disk = sorted(
        p.relative_to(DATA).as_posix() for p in DATA.rglob("*") if p.is_file() and p.name != "PROVENANCE"
    )
    assert sorted(table) == on_disk and len(on_disk) == 9
    for name, want in table.items():
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == want, name


def test_provenance_says_how_to_read_the_files_and_is_self_contained():
    text = (DATA / "PROVENANCE").read_text(encoding="utf-8")
    for needle in ("A[i] = S[i // 16]", "c × 16384", "65536", "133", "两核", *SPECIAL_OPS, *TABLES):
        assert needle in text, needle
    # 节号符按码点写：推送前扫描拦一切入库的节号符，写成字面量连这行禁用串自己都会被它命中。
    for banned in ("/Users/", "/home/", ".cache", "192.168", "gitea", "npu", "jamesg", "weijie", chr(0xA7)):
        assert banned not in text, banned  # 入库的文字不写本机路径、内网地址、机器名、账号与节号符


def test_both_cores_wrote_the_same_bytes_in_every_readback():
    data = (SPECIAL / "f32_special_approx.out").read_bytes()
    assert len(data) == CORES * SPECIAL_PER_CORE and data[:SPECIAL_PER_CORE] == data[SPECIAL_PER_CORE:]
    for name, per_core in TABLES.items():
        out = (DATA / name / f"{name}.out").read_bytes()
        assert len(out) == CORES * per_core and out[:per_core] == out[per_core:], name
        assert len((DATA / name / "seg-c0000000.bin").read_bytes()) == per_core, name  # bf16 进、bf16 出


# ---------------------------------------------------------------- 板上逐格


@functools.cache
def special_cells() -> tuple[tuple[str, int, int, int, int], ...]:
    """特殊值读回的每一格：（指令, 核, A, B, 板上读回）。"""
    a = unpack("I", (SPECIAL / "seg-c0000000.bin").read_bytes())
    b = unpack("I", (SPECIAL / "seg-c0100000.bin").read_bytes())
    data = (SPECIAL / "f32_special_approx.out").read_bytes()
    out = []
    for name, (offset, _) in SPECIAL_OPS.items():
        for core in range(CORES):
            base = core * SPECIAL_PER_CORE + offset
            board = unpack("I", data[base : base + 4 * SPECIAL_CELLS])
            out += [(name, core, a[i], b[i], board[i]) for i in range(SPECIAL_CELLS)]
    return tuple(out)


@functools.cache
def table_cells() -> tuple[tuple[int, int], ...]:
    """种子表读回的每一格（两核）：（输入 bf16 位型, 板上输出位型）。"""
    out = []
    for name, per_core in TABLES.items():
        x = unpack("H", (DATA / name / "seg-c0000000.bin").read_bytes())
        data = (DATA / name / f"{name}.out").read_bytes()
        for core in range(CORES):
            out += zip(x, unpack("H", data[core * per_core : (core + 1) * per_core]), strict=True)
    return tuple(out)


@functools.cache
def kernel_cells() -> tuple[tuple[int, int], ...]:
    x = unpack("I", (DATA / "reciprocal_inv_freq_init" / "x.bin").read_bytes())
    y = unpack("I", (DATA / "reciprocal_inv_freq_init" / "y.bin").read_bytes())
    return tuple(zip(x, y, strict=True))


def special_mismatches(module: types.ModuleType) -> dict[str, int]:
    bad: dict[str, int] = {}
    for name, _core, a, b, board in special_cells():
        if SPECIAL_OPS[name][1](module, a, b) != board:
            bad[name] = bad.get(name, 0) + 1
    return bad


def table_mismatches(module: types.ModuleType) -> int:
    return sum(module.hw_mf_rsqrt_bf16(x) != y for x, y in table_cells())


def kernel_mismatches(module: types.ModuleType) -> int:
    return sum(module.hw_recip_approx(x) != y for x, y in kernel_cells())


def test_the_rsqrt_seed_is_the_board_table_on_every_bf16_code():
    """65536 个位型全覆盖（两核各一遍）。

    正规数是板上的表（不是正确舍入），±0 ⇒ ±inf，负数、inf、NaN ⇒ +0，正非正规数先归一化再查表。
    """
    assert {x for x, _ in table_cells()} == set(range(65536)) and len(table_cells()) == 2 * 65792
    bad = [(x, y) for x, y in table_cells() if H.hw_mf_rsqrt_bf16(x) != y]
    shown = [f"{x:#06x}：板 {y:#06x} 模型 {H.hw_mf_rsqrt_bf16(x):#06x}" for x, y in bad[:8]]
    assert not bad, f"{len(bad)} 格不符：\n" + "\n".join(shown)


def test_exp_recip_and_division_on_special_values_are_reproduced_bit_for_bit():
    assert len(special_cells()) == 3 * CORES * SPECIAL_CELLS
    bad = [cell for cell in special_cells() if SPECIAL_OPS[cell[0]][1](H, cell[2], cell[3]) != cell[4]]
    shown = [
        f"{name} 核 {core}：A {a:#010x} B {b:#010x} 板 {board:#010x} "
        f"模型 {SPECIAL_OPS[name][1](H, a, b):#010x}"
        for name, core, a, b, board in bad[:8]
    ]
    assert not bad, f"{len(bad)} / {len(special_cells())} 格不符：\n" + "\n".join(shown)


def test_recip_on_a_real_kernel_readout_is_reproduced_bit_for_bit():
    assert len(kernel_cells()) == 133
    bad = [(x, y) for x, y in kernel_cells() if H.hw_recip_approx(x) != y]
    assert not bad, [f"{x:#010x}：板 {y:#010x} 模型 {H.hw_recip_approx(x):#010x}" for x, y in bad[:8]]


def test_what_the_sequences_do_with_invalid_inputs_comes_out_of_the_sequence_itself():
    """序列里每一步都走 VU 的特殊值规则，板上的这些结果是序列自己走出来的（不是另写的特例）。"""
    nan, inf = H.QNAN, H.INF
    assert H.hw_exp_approx(nan) == 0x3F800000  # max(NaN, −87) 清成 +0 ⇒ exp(0) = 1
    assert (
        H.hw_exp_approx(H.SIGN | inf) == 0x00B33687 and H.hw_exp_approx(inf) == 0x7EF882B7
    )  # 先夹到 [−87, 88]
    assert H.hw_recip_approx(0) == inf and H.hw_recip_approx(H.SIGN) == H.SIGN | inf  # 种子 ±inf 一路传下去
    assert H.hw_recip_approx(nan) == inf  # |NaN| 清成 +0
    assert H.hw_recip_approx(inf) == 0  # 种子表对 +inf 给 +0


# ---------------------------------------------------------------- 正常值：与参考执行器整段对照


def bf16_sweep(fn) -> str:
    return hashlib.sha256(struct.pack("<65536I", *(fn(h << 16) for h in range(65536)))).hexdigest()


def test_exp_on_every_bf16_input_matches_the_reference_executor():
    assert bf16_sweep(H.hw_exp_approx) == SWEEP_DIGESTS["exp"]


def test_recip_on_every_bf16_input_matches_the_reference_executor():
    assert bf16_sweep(H.hw_recip_approx) == SWEEP_DIGESTS["recip"]


#: f32_silu 探针的板上读回（PROVENANCE 的「f32_silu」一节）：FlagGems silu 的落法在全部 65280 个有限 bf16 gate
#: （位型升序）上每一级的输出，小端拼起来的 sha256。E = exp.approx(0 − x)、D = E + 1、R = recip.approx(D)、
#: S = x × R（f32），SB = S 舍成 bf16。两核、孪生逐位相同，参考执行器的输出与它逐字节相同。
SILU_BOARD_DIGESTS = {
    "E": "169d49a69ea8103b122a3a3fc0e969e6a76ef09265e91a53a70817ec3cecbc07",
    "D": "364d6334b67f754810f300599a84f67ce107aba614449e807bc7a877745c0258",
    "R": "98eb6b5e9e2cc81bd69d91cf3d31d2806ede9f813f61130bff3852d02f08df31",
    "S": "b7beafb3066cb6429874624007b129401d333d7efec1a31ccf5bcfdbeafde3af",
    "SB": "0ce70e25ae7de3c919b6163d97d8863ecaec062727c426ba5e134158f89c7533",
}


def flaggems_silu_stages(gate_bf16: int) -> dict[str, int]:
    """silu 的落法（与产品 kernel 的 CalVX 逐条相同）的每一级。"""
    x = H.hw_bf16_to_f32(gate_bf16)
    e = H.hw_exp_approx(H.hw_sub(0, x))
    d = H.hw_add(e, H.ONE)
    r = H.hw_recip_approx(d)
    s = H.hw_mul(x, r)
    return {"E": e, "D": d, "R": r, "S": s, "SB": H.hw_f32_to_bf16(s)}


def flaggems_silu(gate_bf16: int) -> tuple[int, int]:
    """（f32 的 silu, 舍成 bf16 的 silu）。"""
    stages = flaggems_silu_stages(gate_bf16)
    return stages["S"], stages["SB"]


def test_flaggems_silu_on_every_finite_bf16_gate_matches_the_board_stage_by_stage():
    gates = [h for h in range(65536) if (h >> 7) & 0xFF != 0xFF]
    assert len(gates) == 65280
    stages = [flaggems_silu_stages(g) for g in gates]
    for name, want in SILU_BOARD_DIGESTS.items():
        fmt = "H" if name == "SB" else "I"
        got = hashlib.sha256(struct.pack(f"<{len(gates)}{fmt}", *(st[name] for st in stages))).hexdigest()
        assert got == want, name


def test_silu_of_5_9375_lands_on_the_bf16_midpoint():
    """gate 5.9375：x × recip.approx(1 + e) 恰是两个 bf16 的正中。

    5.921875 是 0x40bd 与 0x40be 的正中，就近偶舍成 0x40be（板上读回就是 0x40be）；IEEE 的 x / (1 + e) 是
    5.9218745，舍成 0x40bd。以 IEEE 写的参照在这一格上与设备差一个 bf16 码。
    """
    assert flaggems_silu(0x40BE) == (0x40BD8000, 0x40BE)


def test_a_few_values_written_out():
    """几个看得见的值（与参考执行器逐位相同）：exp(1) 恰是正确舍入的 e；exp 不是正确舍入，recip 也不是。"""
    assert H.hw_exp_approx(0x3F800000) == 0x402DF854
    assert H.hw_exp_approx(0xC0BE0000) == 0x3B2CECAA  # exp(−5.9375)，silu 在 gate = 5.9375 上用到的那一个
    assert H.hw_exp_approx(0x42AE0000) == 0x7E36D809
    assert H.hw_recip_approx(0x40BE0000) == 0x3E2C7692 and H.hw_recip_approx(0xC0BE0000) == 0xBE2C7692
    assert H.hw_recip_approx(0x7F7F0000) == 0x00202020  # 结果落进次正规：乘积舍两次
    assert H.hw_div_approx(0x3F800000, 0x40000000) == 0x3F000000


def test_the_single_instructions_the_sequences_use():
    """取负、取绝对值、copysign：NaN 进来变成带符号的零（取负翻符号，取绝对值得 +0）；copysign 按位。"""
    assert H.hw_neg(0x3F800000) == 0xBF800000 and H.hw_neg(0) == H.SIGN and H.hw_neg(H.SIGN) == 0
    assert H.hw_neg(H.QNAN) == H.SIGN and H.hw_neg(H.SIGN | H.QNAN) == 0
    assert H.hw_abs(0xBF800000) == 0x3F800000 and H.hw_abs(H.SIGN | H.QNAN) == 0 and H.hw_abs(H.QNAN) == 0
    assert (
        H.hw_copysign(0x3F800000, 0x80000000) == 0xBF800000
        and H.hw_copysign(0xBF800000, 0x7FC00000) == 0x3F800000
    )


# ---------------------------------------------------------------- 变异必须变红


def test_a_seed_without_the_bf16_rounding_is_caught():
    """种子的输入先就近偶舍成 bf16 再查表；改成直接截掉低 16 位，真实 kernel 与整段对照都要变红。"""
    module = mutant("table = hw_mf_rsqrt_bf16(hw_f32_to_bf16(a))", "table = hw_mf_rsqrt_bf16(a >> 16)")
    assert kernel_mismatches(module) == 14
    assert special_mismatches(module) == {
        "recip_approx": 64,
        "div_composite": 34,
    }  # 最大有限值、NaN 一类的输入
    assert (
        bf16_sweep(module.hw_recip_approx) == SWEEP_DIGESTS["recip"]
    )  # bf16 展宽的输入舍成 bf16 不变：分不出
    assert table_mismatches(module) == 0


def test_one_newton_step_instead_of_two_is_caught():
    module = mutant("for _newton in range(2):", "for _newton in range(1):")
    assert kernel_mismatches(module) == 133
    assert special_mismatches(module) == {"recip_approx": 32, "div_composite": 12}
    assert bf16_sweep(module.hw_recip_approx) != SWEEP_DIGESTS["recip"]


def test_exp_without_the_lower_clamp_is_caught_by_the_special_values():
    module = mutant("hw_min(hw_max(x, EXP_LO), EXP_HI)", "hw_min(x, EXP_HI)")
    assert special_mismatches(module) == {"exp_approx": 64}  # A = −max、−inf 两行 × 16 格 × 2 核
    assert bf16_sweep(module.hw_exp_approx) != SWEEP_DIGESTS["exp"]
