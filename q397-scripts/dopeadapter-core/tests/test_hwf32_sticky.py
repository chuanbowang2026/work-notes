"""f32 硬件位精确模型 `dopeadapter.hwf32` 对 f32 加减探针窗口板上读回的逐格复现测试。

数据在 `tests/data/hwf32_sticky/`（出处、布局与校验和见同目录的 PROVENANCE）：六个探针窗口
f32_tie、f32_sticky、f32_sticky2、f32_sticky3、f32_sticky4、f32_sticky5 的板上读回，加 f32_sticky4 的孪生，
原样拷贝，两核各一份。每一格（每条指令、每个核、每个下标）模型都要逐位复现：`v.sub` 是这批数据要钉的，
`v.add` 与 `v.mul` 跟着一起比，当安全网。

另有四条「改坏必须变红」的变异：去掉 sub 在 32 边界上那条修正的端口门控、把门控的方向弄反、
把网格上平局的方向弄反、去掉 add 在 32 边界上的那一边修正。每条都得被读回抓住，而且红在该管的那几格上
（按窗口与指令把不符的格数钉死，数字变了说明那处判断已经不是原来那处了）。

参照只能用喂给板子的那份字节算：输入取自上传给设备的段文件，没有按种子重新生成。
"""

from __future__ import annotations

import functools
import hashlib
import re
import struct
import types
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import pytest
from dopeadapter import hwf32 as H

DATA = Path(__file__).resolve().parent / "data" / "hwf32_sticky"
SOURCE = Path(H.__file__).read_text(encoding="utf-8")
CORES = 2


class Op(NamedTuple):
    """一条指令：源 1、源 2 是指令写下的次序（sub 是源 1 − 源 2）。

    段号 k 指 `seg-c0k00000.bin`，即 kernel 的第 k 个参数。
    """

    name: str
    kind: str  # add、sub、mul
    src1: int
    src2: int
    offset: int  # 在每核输出里的字节偏移
    cells: int  # 每核的格数


class Window(NamedTuple):
    readback: str  # 读回文件，相对 DATA
    inputs: str  # 段文件所在的目录，相对 DATA
    per_core: int  # 每核输出的字节数：核 c 的那份从 c × per_core 起
    ops: tuple[Op, ...]


STICKY4_OPS = (Op("sub", "sub", 0, 1, 0, 400), Op("add", "add", 0, 1, 1600, 400))

#: 布局与 PROVENANCE 里「各窗口测什么」那张表同一份。
WINDOWS = {
    "f32_tie": Window(
        "f32_tie/f32_tie.out",
        "f32_tie",
        16384,
        (
            Op("add", "add", 0, 1, 0, 256),
            Op("sub", "sub", 0, 1, 1024, 256),
            Op("mul", "mul", 2, 3, 2048, 256),
        ),
    ),
    "f32_sticky": Window(
        "f32_sticky/f32_sticky.out",
        "f32_sticky",
        36864,
        (
            Op("add", "add", 0, 1, 0, 4096),
            Op("sub", "sub", 2, 3, 16384, 4096),
            Op("mul", "mul", 4, 5, 32768, 1024),
        ),
    ),
    "f32_sticky2": Window(
        "f32_sticky2/f32_sticky2.out",
        "f32_sticky2",
        16384,
        (
            Op("sub_ab", "sub", 0, 1, 0, 1024),
            Op("sub_ba", "sub", 1, 0, 4096, 1024),
            Op("add_ab", "add", 0, 1, 8192, 1024),
            Op("add_ba", "add", 1, 0, 12288, 1024),
        ),
    ),
    "f32_sticky3": Window(
        "f32_sticky3/f32_sticky3.out",
        "f32_sticky3",
        2304,
        (Op("add", "add", 0, 1, 0, 288), Op("sub", "sub", 2, 3, 1152, 288)),
    ),
    "f32_sticky4": Window("f32_sticky4/f32_sticky4.out", "f32_sticky4", 3200, STICKY4_OPS),
    "f32_sticky4_rep": Window("f32_sticky4/f32_sticky4_rep.out", "f32_sticky4", 3200, STICKY4_OPS),
    "f32_sticky5": Window(
        "f32_sticky5/f32_sticky5.out",
        "f32_sticky5",
        2688,
        (
            Op("add_ab", "add", 0, 1, 0, 224),
            Op("add_ba", "add", 1, 0, 896, 224),
            Op("sub_ab", "sub", 0, 1, 1792, 224),
        ),
    ),
}

#: 每个（窗口, 指令）的格数（两核合计）：少读了一条指令、一条指令少读了几格，复现率照样 100%，
#: 只有这一条分得出。
EXPECTED_CELLS = {
    ("f32_tie", "add"): 512,
    ("f32_tie", "sub"): 512,
    ("f32_tie", "mul"): 512,
    ("f32_sticky", "add"): 8192,
    ("f32_sticky", "sub"): 8192,
    ("f32_sticky", "mul"): 2048,
    ("f32_sticky2", "sub_ab"): 2048,
    ("f32_sticky2", "sub_ba"): 2048,
    ("f32_sticky2", "add_ab"): 2048,
    ("f32_sticky2", "add_ba"): 2048,
    ("f32_sticky3", "add"): 576,
    ("f32_sticky3", "sub"): 576,
    ("f32_sticky4", "sub"): 800,
    ("f32_sticky4", "add"): 800,
    ("f32_sticky4_rep", "sub"): 800,
    ("f32_sticky4_rep", "add"): 800,
    ("f32_sticky5", "add_ab"): 448,
    ("f32_sticky5", "add_ba"): 448,
    ("f32_sticky5", "sub_ab"): 448,
}


def words(data: bytes) -> list[int]:
    return list(struct.unpack(f"<{len(data) // 4}I", data))


@functools.cache
def cells(name: str) -> tuple[tuple[str, str, int, int, int, int, int], ...]:
    """一个窗口的每一格：（指令名, 运算, 核, 下标, 源 1, 源 2, 板上读回）。"""
    window = WINDOWS[name]
    data = (DATA / window.readback).read_bytes()
    out = []
    for op in window.ops:
        x = words((DATA / window.inputs / f"seg-c0{op.src1}00000.bin").read_bytes())
        y = words((DATA / window.inputs / f"seg-c0{op.src2}00000.bin").read_bytes())
        for core in range(CORES):
            base = core * window.per_core + op.offset
            board = words(data[base : base + 4 * op.cells])
            out += [(op.name, op.kind, core, i, x[i], y[i], board[i]) for i in range(op.cells)]
    return tuple(out)


def run(module: types.ModuleType, kind: str, x: int, y: int) -> int:
    """模型（hwf32 或它的变异副本）对一格给出的结果。"""
    if kind == "mul":
        return module.hw_mul(x, y)
    return module.hw_add(x, y, kind == "sub")


def mismatches(module: types.ModuleType) -> Counter:
    """模型与读回不符的格数，按（窗口, 指令名）计。"""
    bad: Counter = Counter()
    for name in WINDOWS:
        for op, kind, _core, _i, x, y, board in cells(name):
            if run(module, kind, x, y) != board:
                bad[name, op] += 1
    return bad


def mutant(old: str, new: str) -> types.ModuleType:
    """把模型源码里的一句改坏，当一个新模块跑。锚点要恰好出现一次：不在了是测试自己出了毛病，不是模型没问题。"""
    assert SOURCE.count(old) == 1, f"变异的锚点不在模型源码里，或不止一处：{old!r}"
    module = types.ModuleType("hwf32_mutant")
    module.__dict__["__file__"] = H.__file__
    exec(compile(SOURCE.replace(old, new), "hwf32_mutant", "exec"), module.__dict__)
    return module


# ---------------------------------------------------------------- 数据本身：出处、完整、两核与孪生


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
    assert sorted(table) == on_disk and len(on_disk) == 27
    for name, want in table.items():
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == want, name


def test_provenance_says_how_to_read_the_files_and_is_self_contained():
    text = (DATA / "PROVENANCE").read_text(encoding="utf-8")
    for needle in ("seg-c0k00000.bin", "每核字节数", "孪生", "源 1 − 源 2", "31296", "2560", *WINDOWS):
        assert needle in text, needle
    for banned in ("/Users/", "/home/", ".cache", "192.168", "gitea", "npu", "jamesg", "weijie", "\u00a7"):
        assert banned not in text, banned  # 入库的文字不写本机路径、内网地址、机器名、账号与节号符


def test_no_file_is_too_big_for_the_repo():
    assert max(p.stat().st_size for p in DATA.rglob("*") if p.is_file()) < 2 * 1024 * 1024


def test_every_window_is_read_whole_and_nothing_is_dropped():
    for window in WINDOWS.values():
        assert (DATA / window.readback).stat().st_size == CORES * window.per_core, window.readback
    assert Counter((name, cell[0]) for name in WINDOWS for cell in cells(name)) == EXPECTED_CELLS
    add_sub = sum(n for (name, op), n in EXPECTED_CELLS.items() if op != "mul")
    assert (add_sub, sum(EXPECTED_CELLS.values()) - add_sub) == (31296, 2560)


def test_both_cores_and_the_twin_read_back_the_same_bytes():
    """读回本身的性质：两核算的那两份逐字节相同，f32_sticky4 的孪生作业与它逐字节相同。"""
    for name, window in WINDOWS.items():
        data = (DATA / window.readback).read_bytes()
        assert data[: window.per_core] == data[window.per_core :], name
    sticky4 = DATA / "f32_sticky4"
    assert (sticky4 / "f32_sticky4.out").read_bytes() == (sticky4 / "f32_sticky4_rep.out").read_bytes()


# ---------------------------------------------------------------- 逐格复现


@pytest.mark.parametrize("name", list(WINDOWS))
def test_every_cell_of_the_window_is_reproduced_bit_for_bit(name):
    bad = [cell for cell in cells(name) if run(H, cell[1], cell[4], cell[5]) != cell[6]]
    shown = [
        f"{op} 核 {core} 第 {i} 格：{x:#010x}、{y:#010x} 板 {board:#010x} 模型 {run(H, kind, x, y):#010x}"
        for op, kind, core, i, x, y, board in bad[:8]
    ]
    total = len(cells(name))
    assert not bad, f"{name}：{len(bad)} / {total} 格不符：\n" + "\n".join(shown)


def test_the_sub_edge_rule_on_three_board_cells():
    """sub 在 E 是 32 的整数倍时那条修正，写成三格板上读回。

    都是核 0 的格；按源门控之前的模型在这三格上各差 1 ulp。
    """
    # f32_sticky4 sub 第 114 格：较大操作数在源 2，修正不触发，照粗网格
    assert H.hw_sub(0x09800FF1, 0x90000001) == 0x10000402
    # f32_sticky sub 第 0 格：较大操作数在源 1，源 2 为负、源 1 为正：这一格「丢」，照粗网格
    assert H.hw_sub(0x20209DFD, 0x9BCB68FF) == 0x202103B2
    # f32_sticky sub 第 6 格：较大操作数在源 1，两个都为负：网格细一级（源 1 尾数第 22 位是 1 也一样）
    assert H.hw_sub(0xA06D9C16, 0x9ABD3BFF) == 0xA06D846F


def test_the_add_edge_rule_on_three_board_cells():
    """add 在 E 是 32 的整数倍、较大操作数是源 2 时的那一边修正，写成 f32_sticky5 的三格板上读回（核 0）。"""
    # add_ab 第 0 格：较小的为正、较大的为负且尾数第 22 位是 0：不丢，网格细一级
    # （照第 4 条会进一，得 0x90119eb2）
    assert H.hw_add(0x09800FF0, 0x9011A2B3) == 0x90119EB3
    # 同一对数换成较大操作数在源 1（add_ba 第 0 格）：门关着，照第 4 条
    assert H.hw_add(0x9011A2B3, 0x09800FF0) == 0x90119EB2
    # 第二次窗口 p21 的加法样本，同一窗原样复现：较大操作数是源 2、为负，较小的为正
    assert H.hw_add(0x13FF0000, 0xA0618F4A) == 0xA0618F4A


# ---------------------------------------------------------------- 变异必须变红

GATE = "(xa >= xb if sub else xa < xb)"  # 32 边界修正的端口门控：sub 看源 1、add 看源 2
GRID_TIE = "_rshift_tie(msml, shift, ssml == 0)"

#: （名字, 源码里的原句, 改坏之后, 不符的格数按（窗口, 指令）计、两核合计）。
MUTANTS = [
    (
        "去掉 sub 边界修正的端口门控",
        GATE,
        "(True if sub else xa < xb)",
        {("f32_sticky4", "sub"): 160, ("f32_sticky4_rep", "sub"): 160, ("f32_sticky5", "sub_ab"): 120},
    ),
    (
        "门控的方向弄反",
        GATE,
        "(xa < xb if sub else xa >= xb)",
        {
            ("f32_tie", "add"): 4,
            ("f32_tie", "sub"): 2,
            ("f32_sticky", "add"): 596,
            ("f32_sticky", "sub"): 658,
            ("f32_sticky2", "sub_ab"): 694,
            ("f32_sticky4", "sub"): 160,
            ("f32_sticky4_rep", "sub"): 160,
            ("f32_sticky5", "add_ab"): 258,
            ("f32_sticky5", "add_ba"): 258,
            ("f32_sticky5", "sub_ab"): 122,
        },
    ),
    (
        "网格上的平局朝 −∞",
        GRID_TIE,
        "_rshift_tie(msml, shift, ssml == 1)",
        {
            ("f32_tie", "add"): 4,
            ("f32_sticky", "add"): 392,
            ("f32_sticky", "sub"): 270,
            ("f32_sticky2", "sub_ab"): 64,
            ("f32_sticky3", "add"): 64,
            ("f32_sticky3", "sub"): 64,
            ("f32_sticky4", "sub"): 96,
            ("f32_sticky4", "add"): 32,
            ("f32_sticky4_rep", "sub"): 96,
            ("f32_sticky4_rep", "add"): 32,
            ("f32_sticky5", "add_ab"): 104,
            ("f32_sticky5", "add_ba"): 266,
            ("f32_sticky5", "sub_ab"): 250,
        },
    ),
    (
        "去掉 add 的 32 边界修正",
        GATE,
        "(xa >= xb if sub else False)",
        {("f32_sticky5", "add_ab"): 258},
    ),
]


@pytest.mark.parametrize(("name", "old", "new", "expected"), MUTANTS, ids=[m[0] for m in MUTANTS])
def test_a_broken_rule_is_caught_by_the_readbacks(name, old, new, expected):
    assert dict(mismatches(mutant(old, new))) == expected, name


def test_the_unmutated_copy_built_the_same_way_is_clean():
    """变异用的办法（改源码、当新模块跑）本身没毛病：一处不改拿到的副本逐格复现全部读回。"""
    module = types.ModuleType("hwf32_copy")
    exec(compile(SOURCE, "hwf32_copy", "exec"), module.__dict__)
    assert mismatches(module) == Counter()
