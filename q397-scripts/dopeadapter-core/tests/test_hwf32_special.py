"""f32 硬件位精确模型 `dopeadapter.hwf32` 对 f32 特殊值探针板上读回的逐格复现测试。

数据在 `tests/data/hwf32_special/`（出处、布局与校验和见同目录的 PROVENANCE）：16 个特殊 f32
两两成对的 256 格，加 16 个特殊 bf16，喂加、减、乘、取大取小与两个方向的换类型，两核各一份读回，原样拷贝。
九条指令（含取负、取绝对值）、每个核、每一格都要逐位复现。另有一条「改坏必须变红」的变异：bf16 → f32 遇 NaN
不清成零。

参照只能用喂给板子的那份字节算：输入取自上传给设备的段文件，没有按种子重新生成。
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import re
import struct
import types
from collections import Counter
from pathlib import Path

from dopeadapter import hwf32 as H

DATA = Path(__file__).resolve().parent / "data" / "hwf32_special"
WINDOW = DATA / "f32_special_ops"
SOURCE = Path(H.__file__).read_text(encoding="utf-8")
CORES, PER_CORE, CELLS = 2, 16384, 256

#: 指令 ⇒（每核输出里的字节偏移, 模型）；cvt_f32_to_bf16 的结果每格 2 字节，其余 4 字节。
OPS = {
    "add": (0, lambda m, a, b, c: m.hw_add(a, b)),
    "sub": (1024, lambda m, a, b, c: m.hw_sub(a, b)),
    "mul": (2048, lambda m, a, b, c: m.hw_mul(a, b)),
    "max": (3072, lambda m, a, b, c: m.hw_max(a, b)),
    "min": (4096, lambda m, a, b, c: m.hw_min(a, b)),
    "neg": (5120, lambda m, a, b, c: m.hw_neg(a)),
    "abs": (6144, lambda m, a, b, c: m.hw_abs(a)),
    "cvt_bf16_to_f32": (7168, lambda m, a, b, c: m.hw_bf16_to_f32(c)),
    "cvt_f32_to_bf16": (8192, lambda m, a, b, c: m.hw_f32_to_bf16(a)),
}


def unpack(fmt: str, data: bytes) -> list[int]:
    return list(struct.unpack(f"<{len(data) // struct.calcsize(fmt)}{fmt}", data))


@functools.cache
def cells() -> tuple[tuple[str, int, int, int, int, int, int], ...]:
    """每一格：（指令, 核, 下标, A, B, C, 板上读回）。"""
    a = unpack("I", (WINDOW / "seg-c0000000.bin").read_bytes())
    b = unpack("I", (WINDOW / "seg-c0100000.bin").read_bytes())
    c = unpack("H", (WINDOW / "seg-c0200000.bin").read_bytes())
    data = (WINDOW / "f32_special_ops.out").read_bytes()
    out = []
    for name, (offset, _) in OPS.items():
        fmt, size = ("H", 2) if name == "cvt_f32_to_bf16" else ("I", 4)
        for core in range(CORES):
            base = core * PER_CORE + offset
            board = unpack(fmt, data[base : base + size * CELLS])
            out += [(name, core, i, a[i], b[i], c[i], board[i]) for i in range(CELLS)]
    return tuple(out)


def mismatches(module: types.ModuleType) -> Counter:
    bad: Counter = Counter()
    for name, _core, _i, a, b, c, board in cells():
        if OPS[name][1](module, a, b, c) != board:
            bad[name] += 1
    return bad


# ---------------------------------------------------------------- 数据本身


def provenance_sums() -> dict[str, str]:
    table = {}
    for line in (DATA / "PROVENANCE").read_text(encoding="utf-8").splitlines():
        if match := re.fullmatch(r"([0-9a-f]{64})  (\S+)", line):
            table[match[2]] = match[1]
    return table


def test_the_readback_is_exactly_the_files_provenance_lists_with_the_same_checksums():
    table = provenance_sums()
    on_disk = sorted(
        p.relative_to(DATA).as_posix() for p in DATA.rglob("*") if p.is_file() and p.name != "PROVENANCE"
    )
    assert sorted(table) == on_disk and len(on_disk) == 4
    for name, want in table.items():
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == want, name


def test_provenance_says_how_to_read_the_files_and_is_self_contained():
    text = (DATA / "PROVENANCE").read_text(encoding="utf-8")
    for needle in ("seg-c0k00000.bin", "A[i] = S[i // 16]", "C[i] = T[i % 16]", "4608", "两核", *OPS):
        if needle.startswith("cvt_"):
            continue  # 表里写的是「bf16 → f32 的换类型」这样的人话
        assert needle in text, needle
    for banned in ("/Users/", "/home/", ".cache", "192.168", "gitea", "npu", "jamesg", "weijie", "\u00a7"):
        assert banned not in text, banned  # 入库的文字不写本机路径、内网地址、机器名、账号与节号符


def test_the_readback_is_read_whole_and_both_cores_wrote_the_same_bytes():
    data = (WINDOW / "f32_special_ops.out").read_bytes()
    assert len(data) == CORES * PER_CORE and data[:PER_CORE] == data[PER_CORE:]
    assert Counter(cell[0] for cell in cells()) == {name: CORES * CELLS for name in OPS}
    assert len(cells()) == 4608


# ---------------------------------------------------------------- 逐格复现


def test_every_cell_the_model_has_an_instruction_for_is_reproduced_bit_for_bit():
    bad = [cell for cell in cells() if OPS[cell[0]][1](H, *cell[3:6]) != cell[6]]
    shown = [
        f"{name} 核 {core} 第 {i} 格：A {a:#010x} B {b:#010x} C {c:#06x} "
        f"板 {board:#x} 模型 {OPS[name][1](H, a, b, c):#x}"
        for name, core, i, a, b, c, board in bad[:8]
    ]
    assert not bad, f"{len(bad)} / {len(cells())} 格不符：\n" + "\n".join(shown)


def test_a_bf16_nan_widens_to_a_signed_zero():
    """bf16 → f32：四个 NaN（+qNaN、−qNaN、带载荷的 qNaN、sNaN）板上都是带符号的零。

    不是 NaN 的照旧左移 16 位。
    """
    assert [H.hw_bf16_to_f32(h) for h in (0x7FC0, 0xFFC0, 0x7FC1, 0x7F81)] == [0, H.SIGN, 0, 0]
    assert H.hw_bf16_to_f32(0x7F80) == H.INF and H.hw_bf16_to_f32(0xFF80) == H.SIGN | H.INF
    assert H.hw_bf16_to_f32(0x0001) == 0x00010000 and H.hw_bf16_to_f32(0xBF80) == 0xBF800000
    # 模式 0 照 f32 → bf16 的样子给带符号的规范 NaN（板上只量了模式 1）
    assert H.hw_bf16_to_f32(0xFFC1, nan_mode=0) == 0xFFC00000
    assert H.hw_bf16_to_f32(0x7F81, nan_mode=0) == H.QNAN
    parameter = inspect.signature(H.hw_bf16_to_f32).parameters["nan_mode"]
    assert parameter.default == 1 and parameter.kind is inspect.Parameter.KEYWORD_ONLY


# ---------------------------------------------------------------- 变异必须变红


def test_widening_a_bf16_nan_as_is_is_caught_by_the_readback():
    old = "return ((h & 0x8000) << 16) | (0 if nan_mode == 1 else QNAN)"
    assert SOURCE.count(old) == 1, "变异的锚点不在模型源码里，或不止一处"
    module = types.ModuleType("hwf32_mutant")
    exec(compile(SOURCE.replace(old, "return h << 16"), "hwf32_mutant", "exec"), module.__dict__)
    assert dict(mismatches(module)) == {"cvt_bf16_to_f32": 128}  # 4 个 NaN × 16 格 × 2 核
