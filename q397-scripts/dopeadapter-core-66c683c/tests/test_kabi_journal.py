"""kabi_journal.py：发射日志 v2 的 extent 表达式求值、结构核对与守卫规则的独立复核。"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "tools"))
sys.path.append(str(ROOT / "tests"))

import judge_eager_common as common  # noqa: E402
import judge_eager_k1 as k1  # noqa: E402
import kabi_journal as kj  # noqa: E402
from eager_evidence_fixtures import Evidence, place  # noqa: E402

KID = 0x1F3A9C07
U64 = (1 << 64) - 1

# ---- extent 表达式 ----

ELEMENTWISE = "(alignup (mul (min (arg 3) (mul (grid x) 1024)) 2) 32)"
EXTENT_ROWS = [
    (ELEMENTWISE, {3: 5000}, (5, 1, 1), 10016),  # n = 5000 得 10016
    (ELEMENTWISE, {3: 103304}, (101, 1, 1), 206624),  # n = 103304 得 206624
    (ELEMENTWISE, {3: 1024}, (1, 1, 1), 2048),
    ("(add 3 4)", {}, (1, 1, 1), 7),
    ("(sub 3 4)", {}, (1, 1, 1), 0),  # 夹到 0
    ("(max (arg 0) 9)", {0: 5}, (1, 1, 1), 9),
    ("(ceildiv (arg 0) 4)", {0: 9}, (1, 1, 1), 3),
    ("(grid z)", {}, (2, 3, 4), 4),
    ("(mul (arg 0) (arg 0))", {0: 1 << 40}, (1, 1, 1), U64),  # 溢出夹到上限
    ("(mul (arg 0) 2)", {0: -1}, (1, 1, 1), U64),  # 负的实参：整个表达式取上限，不夹成 0
    ("(add 1 (mul (arg 0) 2))", {0: -5}, (1, 1, 1), U64),
    ("(ceildiv 5 (arg 0))", {0: 0}, (1, 1, 1), U64),  # 除数为 0 取上限
    ("whole data", {}, (1, 1, 1), None),  # 数据相关的整块读：范围取到缓冲末尾，判卷不核
    ("whole", {}, (1, 1, 1), None),  # 旧证据里的裸 whole（核心如今构造镜像时就拒）：读得回，同 whole data
    ("  4096  ", {}, (1, 1, 1), 4096),
]


@pytest.mark.parametrize(
    ("text", "args", "grid", "want"), EXTENT_ROWS, ids=[row[0][:30] for row in EXTENT_ROWS]
)
def test_extent_expressions_evaluate_as_the_spec_says(text, args, grid, want):
    assert kj.evaluate_extent(text, args, grid) == want


@pytest.mark.parametrize(
    "text",
    ["(add 1)", "(add 1 2 3)", "(arg 9)", "(grid w)", "(pow 2 3)", "(alignup 5 0)", "(add 1 2", "1 2", ""],
)
def test_a_malformed_extent_expression_is_a_journal_error_not_a_value(text):
    with pytest.raises(kj.JournalError):
        kj.evaluate_extent(text, {0: 1}, (1, 1, 1))


# ---- 造一次发射的日志（v2 文本，写表由测试自己按 kabi 编码规则手算） ----

READ_EXPR, STRIDE_EXPR = "(mul (arg 2) 2)", "(mul (mul (arg 2) (arg 3)) 2)"


def launch_of(abi: list[str], entry: list[str], tmp_path: Path) -> common.Launch:
    abi_text = "\n".join(
        [
            "dope_abi 2",
            "form K",
            "kernel k",
            f"kernel_id {KID:#x}",
            *abi,
            "",
        ]
    )
    head = [
        "seq 1",
        "kernel k",
        "form K",
        "csr cur_seq_len 1",
        "csr past_kv_cur_seq_len 1",
        "submitted_unix_ns 1",
        "elf_hash 0x1 0x2",
        f"kernel_id {KID:#x}",
        "allow_pending yes",
    ]
    entry_text = "\n".join([*head, *entry, f"abi_file abi.txt {len(abi_text.encode())}", ""])
    # elf_hash 要两处一致：abi.txt 里也写同一行
    abi_text = abi_text.replace("kernel k\n", "kernel k\n", 1).replace("\narg", "\nelf_hash 0x1 0x2\narg", 1)
    entry_text = entry_text.replace(
        f"abi_file abi.txt {len(abi_text.encode()) - len('elf_hash 0x1 0x2') - 1}",
        f"abi_file abi.txt {len(abi_text.encode())}",
    )
    files = {
        "launches/0001-k/abi.txt": abi_text.encode(),
        "launches/0001-k/in.txt": entry_text.encode(),
        "launches/0001-k/out.txt": b"seq 1\nkernel k\nresult ok\njobs_done 1\n",
    }
    launches, problems = common.read_journal(place(Evidence(files=files, dirs=["launches"]), tmp_path))
    assert not problems, problems
    return launches[0]


def simple(
    tmp_path,
    *,
    grid="1 1 1",
    expansion="single",
    jobs=1,
    n=64,
    x=0xC0000000,
    y=0xC0001000,
    z=0xC0002000,
    writes=None,
    extra_abi=(),
    extra_entry=(),
    roles=(),
    access=("r", "r", "w"),
):
    """三个指针（x、y 读，z 写，各 2n 字节）加一个 i32 的 n（实参 3）；发射字 roles 给 [(角色, 值)]。"""
    ext = "(mul (arg 3) 2)"
    abi = [
        f"expansion {expansion}",
        f"arg 0 ptr x {access[0]} {ext}",
        f"arg 1 ptr y {access[1]} {ext}",
        f"arg 2 ptr z {access[2]} {ext}",
        "arg 3 i32 n",
        *extra_abi,
        *[f"launch {role}" for role, _ in roles],
    ]
    words = [x >> 6, y >> 6, z >> 6, n, *[value for _, value in roles]]
    table = (
        writes
        if writes is not None
        else [(kj.R_ID_OFFSET, KID), *[(kj.P0_OFFSET + 4 * i, w) for i, w in enumerate(words)]]
    )
    entry = [
        f"grid {grid}",
        f"expansion {expansion}",
        f"jobs {jobs}",
        f"arg 0 ptr x {x:#x} {2 * n}",
        f"arg 1 ptr y {y:#x} {2 * n}",
        f"arg 2 ptr z {z:#x} {2 * n}",
        f"arg 3 i32 n {n}",
        *extra_entry,
        *[f"launch {role} {value}" for role, value in roles],
        *[f"kabi_write {off:#x} {value:#x}" for off, value in table],
    ]
    return launch_of(abi, entry, tmp_path)


def test_a_consistent_launch_has_no_structure_problem_and_no_violation(tmp_path):
    launch = simple(tmp_path)
    assert kj.structure_problems(launch) == [] and kj.contract_violations(launch) == []


def test_a_chip1_launch_names_its_chip_and_its_ccu_addresses_pass_the_same_checks(tmp_path):
    """抓：发给 chip1 的发射被结构核对拒了、复核报了违反，或读不出芯粒。

    这样的发射在 `jobs` 之后多一行 `chip 1`，指针仍是 CCU 视角的地址。
    """
    launch = simple(tmp_path, extra_entry=("chip 1",))
    assert kj.structure_problems(launch) == [] and kj.contract_violations(launch) == []
    assert kj.chip_of(launch) == 1
    (tmp_path / "zero").mkdir()
    assert kj.chip_of(simple(tmp_path / "zero")) == 0


@pytest.mark.parametrize("lines", [("chip 1", "chip 1"), ("chip 0",), ("chip one",), ("chip -1",)])
def test_a_malformed_chip_line_is_a_structure_problem(tmp_path, lines):
    """抓：`chip` 行重复、写成 0（chip0 的发射不写这一行）或不是数，结构核对没认出来。"""
    problems = kj.structure_problems(simple(tmp_path, extra_entry=lines))
    assert any("chip" in problem for problem in problems), problems


def test_a_per_program_launch_checks_jobs_and_the_first_programs_words(tmp_path):
    roles = [("program_id_x", 0), ("num_programs_x", 5)]
    ok = simple(tmp_path, grid="5 1 1", expansion="per_program", jobs=5, roles=roles)
    assert kj.contract_violations(ok) == []
    wrong_jobs = simple(tmp_path, grid="5 1 1", expansion="per_program", jobs=1, roles=roles)
    assert any("jobs_mismatch" in why for why in kj.contract_violations(wrong_jobs))
    not_first = simple(
        tmp_path,
        grid="5 1 1",
        expansion="per_program",
        jobs=5,
        roles=[("program_id_x", 3), ("num_programs_x", 5)],
    )
    assert any("该是 0" in why for why in kj.contract_violations(not_first))
    bad_count = simple(
        tmp_path,
        grid="5 1 1",
        expansion="per_program",
        jobs=5,
        roles=[("program_id_x", 0), ("num_programs_x", 4)],
    )
    assert any("num_programs_x" in why for why in kj.contract_violations(bad_count))


def test_the_write_table_must_be_r_id_then_every_word_encoded_from_this_launchs_arguments(tmp_path):
    words = [0xC0000000 >> 6, 0xC0001000 >> 6, 0xC0002000 >> 6, 64]
    full = [(kj.R_ID_OFFSET, KID), *[(kj.P0_OFFSET + 4 * i, w) for i, w in enumerate(words)]]
    for label, table in {
        "missing last word": full[:-1],
        "pointer not shifted": [*full[:1], (kj.P0_OFFSET, 0xC0000000), *full[2:]],
        "stale scalar": [*full[:-1], (kj.P0_OFFSET + 12, 63)],
        "wrong R_ID": [(kj.R_ID_OFFSET, KID + 1), *full[1:]],
        "offset gap": [*full[:-1], (kj.P0_OFFSET + 16, 64)],
        "extra word": [*full, (kj.P0_OFFSET + 16, 0)],
    }.items():
        found = kj.contract_violations(simple(tmp_path, writes=table))
        assert any("kabi_write_mismatch" in why for why in found), label


F32_ONE = 0x3F800000
IN_RANGE = [0, 1, 0x8000_0000, 0xFFFF_FFFF]  # kabi 的 64 位标量只收 [0, 2^32)
OUT_OF_RANGE = [1 << 32, (1 << 33) | 5, (1 << 63) - 1, (1 << 64) - 1, -1]


def wide_launch(tmp_path, big, high):
    """一个指针、一个 i64（值 big）、一个 f32 的发射；写表里 i64 的低半是 big 的低 32 位，高半写 high。"""
    abi = ["expansion single", "arg 0 ptr x r 64", "arg 1 i64 big", "arg 2 f32 scale"]
    entry = [
        "grid 1 1 1",
        "expansion single",
        "jobs 1",
        "arg 0 ptr x 0xc0000000 64",
        f"arg 1 i64 big {big}",
        f"arg 2 f32 scale {F32_ONE:#x}",
    ]
    words = [0xC0000000 >> 6, big & 0xFFFFFFFF, high, F32_ONE]
    entry += [f"kabi_write {kj.R_ID_OFFSET:#x} {KID:#x}"] + [
        f"kabi_write {kj.P0_OFFSET + 4 * i:#x} {w:#x}" for i, w in enumerate(words)
    ]
    return launch_of(abi, entry, tmp_path)


@pytest.mark.parametrize("big", IN_RANGE)
def test_wide_and_float_arguments_take_two_words_and_the_bit_pattern(tmp_path, big):
    # 低半原样、高半写 0：高半 kernel 不读，但写表要与设备层写的逐字一致
    assert kj.contract_violations(wide_launch(tmp_path, big, high=0)) == []


@pytest.mark.parametrize("big", OUT_OF_RANGE)
def test_a_wide_value_the_guard_refuses_still_expects_a_zero_high_half(tmp_path, big):
    found = kj.contract_violations(wide_launch(tmp_path, big, high=0))
    assert any("scalar_out_of_range" in why and "i64" in why for why in found), found
    assert not any("kabi_write_mismatch" in why for why in found), found


@pytest.mark.parametrize("big", OUT_OF_RANGE)
def test_a_high_half_copied_from_the_value_is_a_write_table_mismatch(tmp_path, big):
    found = kj.contract_violations(wide_launch(tmp_path, big, high=(big >> 32) & 0xFFFFFFFF))
    assert any("kabi_write_mismatch" in why for why in found), found


@pytest.mark.parametrize("big", [0xFFFF_FFFF, *OUT_OF_RANGE])
def test_the_k1_gate_expects_the_same_words_with_a_zero_high_half(big):
    # k1 关口按驱动记下的实参另算一份期望的参数字，是同一条编码规则的另一份拷贝
    record = [{"kind": "ptr", "name": "x"}, {"kind": "i64", "name": "big"}, {"kind": "f32", "name": "scale"}]
    meta = {
        "case.0.addr": "0xc0000000",
        "case.0.scalar.big": str(big),
        "case.0.scalar.scale": f"{F32_ONE:#x}",
    }
    words = k1._words_of(SimpleNamespace(grid=(5, 1, 1)), meta, 0, None, record, ["num_programs_x"])
    assert words == [0xC0000000 >> 6, big & 0xFFFFFFFF, 0, F32_ONE, 5]


STRIDE = ["arg 4 i32 row stride 2"]


@pytest.mark.parametrize(
    ("stride", "access", "ok"),
    [
        (96, "r", True),
        (0, "r", True),
        (33, "r", False),
        (48, "r", False),
        (-64, "r", False),
        (0, "w", False),
        (96, "w", True),
    ],
    ids=[
        "64B multiple",
        "zero broadcast (read)",
        "not a 64B multiple",
        "32B but not 64B multiple",
        "negative",
        "zero written",
        "written ok",
    ],
)
def test_a_runtime_stride_must_be_non_negative_a_64_byte_multiple_and_nonzero_when_written(
    tmp_path, stride, access, ok
):
    abi = [
        "expansion single",
        f"arg 0 ptr x {access} (mul (arg 1) 2)",
        "arg 1 i32 n",
        "arg 2 i32 row stride 2",
    ]
    # extent 里引用行距实参，守卫才看得出谁在用它（只读的指针放行 0，被写的不放行）
    abi[1] = f"arg 0 ptr x {access} (mul (add (arg 1) (arg 2)) 2)"
    extent = max(2 * (64 + stride), 0)
    entry = [
        "grid 1 1 1",
        "expansion single",
        "jobs 1",
        f"arg 0 ptr x 0xc0000000 {extent}",
        "arg 1 i32 n 64",
        f"arg 2 i32 row {stride}",
    ]
    words = [0xC0000000 >> 6, 64, stride & 0xFFFFFFFF]
    entry += [f"kabi_write {kj.R_ID_OFFSET:#x} {KID:#x}"] + [
        f"kabi_write {kj.P0_OFFSET + 4 * i:#x} {w:#x}" for i, w in enumerate(words)
    ]
    found = kj.contract_violations(launch_of(abi, entry, tmp_path))
    assert (not any("stride_invalid" in why for why in found)) == ok, found


def test_pointer_rules_alignment_range_and_aliasing(tmp_path):
    assert any("misaligned" in w for w in kj.contract_violations(simple(tmp_path, x=0xC0000020)))
    assert any("unknown_pointer" in w for w in kj.contract_violations(simple(tmp_path, x=0x1000)))
    assert any("unknown_pointer" in w for w in kj.contract_violations(simple(tmp_path, x=(1 << 38) - 64)))
    # 两个读指针重叠：读读相交放行（后端报 WriterOnly）；有写的相交不放行
    assert not any("aliased_write" in w for w in kj.contract_violations(simple(tmp_path, y=0xC0000000)))
    assert any("aliased_write" in w for w in kj.contract_violations(simple(tmp_path, z=0xC0000040)))
    # 紧挨着不算相交
    assert not any("aliased_write" in w for w in kj.contract_violations(simple(tmp_path, z=0xC0000000 + 128)))


def test_launch_words_are_counted_in_the_70_word_cap_and_roles_are_checked(tmp_path):
    bad = simple(tmp_path, roles=[("core_id", 0)])
    assert any("角色" in why for why in kj.structure_problems(bad))
    many = [f"arg {k} u32 w{k}" for k in range(4, 80)]
    abi = ["expansion single", *many]
    entry = ["grid 1 1 1", "expansion single", "jobs 1", *[f"arg {k} u32 w{k} 1" for k in range(4, 80)]]
    words = [1] * 76
    entry += [f"kabi_write {kj.R_ID_OFFSET:#x} {KID:#x}"] + [
        f"kabi_write {kj.P0_OFFSET + 4 * i:#x} {w:#x}" for i, w in enumerate(words)
    ]
    abi = [a.replace("arg 4 u32", "arg 0 u32") for a in abi]
    found = kj.contract_violations(
        launch_of(
            ["expansion single", *[f"arg {k} u32 w{k}" for k in range(0, 76)]],
            [
                "grid 1 1 1",
                "expansion single",
                "jobs 1",
                *[f"arg {k} u32 w{k} 1" for k in range(0, 76)],
                *entry[-77:],
            ],
            tmp_path,
        )
    )
    assert any("参数字有 76 个" in why for why in found)


@pytest.mark.parametrize(
    ("lines", "n", "violated"),
    [
        (["precondition 65535 3:-1"], 64, False),  # n ≤ 65535，成立
        (["precondition 64 3:-1"], 64, False),  # 恰在边界上（和为 0）
        (["precondition 63 3:-1"], 64, True),  # 差一，和为 -1
        (["precondition -100 3:1"], 64, True),  # n ≥ 100，不成立
        (["precondition 0 3:1 3:-2"], 64, True),  # 多项：n − 2n = -64
        (["precondition 100 3:-1", "precondition 10 3:-1"], 64, True),  # 第二条不成立
        (["precondition -1"], 64, True),  # 只有常数、小于 0：恒不成立
        ([], 64, False),
    ],
)
def test_a_precondition_line_in_the_record_is_checked_against_this_launchs_arguments(
    tmp_path, lines, n, violated
):
    found = kj.contract_violations(simple(tmp_path, n=n, extra_abi=lines))
    failed = [why for why in found if "precondition_failed" in why]
    assert bool(failed) == violated, found
    if violated:
        assert "记录里的第" in failed[0]


@pytest.mark.parametrize(
    "line",
    ["precondition", "precondition x 3:-1", "precondition 5 3", "precondition 5 0:-1", "precondition 5 9:-1"],
)
def test_a_broken_precondition_line_is_a_journal_error_not_a_pass(tmp_path, line):
    launch = simple(tmp_path, extra_abi=[line])
    with pytest.raises(kj.JournalError):
        kj.contract_violations(launch)
