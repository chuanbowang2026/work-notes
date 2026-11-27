"""逐算子关口判卷脚本共用的小件（tools/judge_eager_common.py）的单元测试。

分两层：判定行、bf16 参照、`meta.txt` 与发射日志的读取、守卫规则的复核；判卷框架（归类、必过清单、演练）与
命令行外壳。关口自己的判卷（n1、g1a-1 等）在各关口的测试文件里。合成证据都是现场造的单测夹具，不是验收证据
（见 eager_evidence_fixtures.py）。
"""

from __future__ import annotations

import random
import re
import sys
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# 判卷脚本在 python3 -I 下自己加这条路径（见脚本开头），这里照同一个做法。
sys.path.append(str(ROOT / "tools"))

import judge_eager_common as common  # noqa: E402
from eager_evidence_fixtures import (  # noqa: E402
    EXTENT_EXPR,
    REJECTED_MESSAGE,
    Evidence,
    edit,
    hash_text,
    journal_launch,
    launch_file,
    place,
    record_text,
    rejected_launch,
)

VERDICT = re.compile(r"# 判定：(PASS|FAIL|BLOCKED)（([A-Za-z0-9_+]+)(?: (.*))?），退出码 ([0-9]+)")

# ---- 判定行：与 window_kit.verdict_line 逐字一致，类名限失败分类表里的那批 ----


def test_verdict_line_has_the_window_kit_shape():
    line = common.verdict_line
    assert line("PASS", "ok") == "# 判定：PASS（ok），退出码 0"
    assert line("PASS", "ok", "三个规模都对") == "# 判定：PASS（ok 三个规模都对），退出码 0"
    assert line("FAIL", "numeric_mismatch", "n=5000") == "# 判定：FAIL（numeric_mismatch n=5000），退出码 1"
    assert line("BLOCKED", "env_blocked", "版本字") == "# 判定：BLOCKED（env_blocked 版本字），退出码 2"
    device = "# 判定：FAIL（device_fault+needs_recovery 超时），退出码 1"
    assert line("FAIL", "device_fault+needs_recovery", "超时") == device
    assert line("BLOCKED", "precondition") == "# 判定：BLOCKED（precondition），退出码 2"
    # 补充折成一行：按断行字符切开、去掉每段两头的空白与空段、一个空格接回
    folded = line("FAIL", "behavior_mismatch", "第一行\n  第二行\r\n\n第三行")
    assert folded == "# 判定：FAIL（behavior_mismatch 第一行 第二行 第三行），退出码 1"
    note = (
        line("FAIL", "behavior_mismatch", "字" * 500)
        .removeprefix("# 判定：FAIL（behavior_mismatch ")
        .removesuffix("），退出码 1")
    )
    assert len(note) == 301 and note.endswith("…")
    assert line("FAIL", "behavior_mismatch", "字" * 300).endswith("字），退出码 1")  # 恰好 300 个字符不截
    for bad_verdict, bad_class, why in (
        ("PASSED", "ok", "判定要是"),
        ("pass", "ok", "判定要是"),
        ("FAIL", "not_a_class", "不认识的类"),
        ("FAIL", "device_fault", r"device_fault\+needs_recovery"),
    ):
        with pytest.raises(ValueError, match=why):
            line(bad_verdict, bad_class)


# 失败类与每个类能配的判定（失败分类表）：退出码 1 的类配 FAIL，退出码 2 的类配 BLOCKED，
# dry_run 是窗口脚本的演练、PASS 与 BLOCKED 都行，ok 只配 PASS；设备级故障在判定行里写成一个词。
FAIL_CLASSES = {
    "numeric_mismatch",
    "job_fault",
    "device_fault+needs_recovery",
    "contract_violation",
    "artifact_rejected",
    "behavior_mismatch",
    "perf_over_budget",
    "backend_mismatch",
    "engine_dead",
}
BLOCKED_CLASSES = {
    "env_blocked",
    "hardware_lifecycle_failure",
    "evidence_incomplete",
    "window_overrun",
    "script_error",
    "precondition",
    "other",
    "service_held",
    "service_not_restored",
}


def test_class_names_and_their_verdicts_are_the_pinned_table():
    """类名与每个类能配的判定钉在这里：多一个、少一个、码改了都红（设备级故障写成一个词）。"""
    expected = {"ok": {"PASS"}, "dry_run": {"PASS", "BLOCKED"}}
    expected.update({cls: {"FAIL"} for cls in FAIL_CLASSES})
    expected.update({cls: {"BLOCKED"} for cls in BLOCKED_CLASSES})
    assert {cls: set(verdicts) for cls, verdicts in common.VERDICTS_OF.items()} == expected


def test_a_class_is_written_only_with_the_verdicts_it_is_allowed():
    for cls in sorted(common.CLASSES):
        for verdict in ("PASS", "FAIL", "BLOCKED"):
            if verdict in common.VERDICTS_OF[cls]:
                assert VERDICT.fullmatch(common.verdict_line(verdict, cls, "x"))
            else:
                with pytest.raises(ValueError, match="只能配"):
                    common.verdict_line(verdict, cls, "x")
    with pytest.raises(ValueError, match="补充要是字符串"):
        common.verdict_line("PASS", "ok", None)  # type: ignore[arg-type]


# 期望值是驱动一侧窗口工具包的 verdict_line 对同样输入给出的原文：判卷脚本不 import
# dopeadapter，所以把它的输出钉在这里。补充里 str.splitlines() 认作断行的字符（\n、\r、\x0b、\x0c、
# \x1c 至 \x1e、\x85、U+2028、U+2029）都要折成空格，不然按行读的人会把末行读成两半；两头的空白（含不换行
# 空格）去掉，里面的空白不动。
LS, PS, NBSP, IDEOGRAPHIC_SPACE = chr(0x2028), chr(0x2029), chr(0xA0), chr(0x3000)
SEPARATORS = "\n\r\x0b\x0c\x1c\x1d\x1e\x85" + LS + PS
WINDOW_KIT_ROWS = [
    ("PASS", "ok", "", "# 判定：PASS（ok），退出码 0"),
    ("PASS", "ok", "三个规模都对", "# 判定：PASS（ok 三个规模都对），退出码 0"),
    ("PASS", "dry_run", "演练", "# 判定：PASS（dry_run 演练），退出码 0"),
    ("BLOCKED", "dry_run", "真正的类在补充里", "# 判定：BLOCKED（dry_run 真正的类在补充里），退出码 2"),
    ("FAIL", "numeric_mismatch", "n=5000", "# 判定：FAIL（numeric_mismatch n=5000），退出码 1"),
    (
        "FAIL",
        "device_fault+needs_recovery",
        "超时",
        "# 判定：FAIL（device_fault+needs_recovery 超时），退出码 1",
    ),
    ("BLOCKED", "precondition", "", "# 判定：BLOCKED（precondition），退出码 2"),
    ("BLOCKED", "other", "   ", "# 判定：BLOCKED（other），退出码 2"),
    ("BLOCKED", "other", "  两头有空白  ", "# 判定：BLOCKED（other 两头有空白），退出码 2"),
    ("BLOCKED", "other", "里面  有两个空格", "# 判定：BLOCKED（other 里面  有两个空格），退出码 2"),
    ("BLOCKED", "other", "tab\t在里面", "# 判定：BLOCKED（other tab\t在里面），退出码 2"),
    ("BLOCKED", "other", "a\x1fb", "# 判定：BLOCKED（other a\x1fb），退出码 2"),  # \x1f 不是断行字符
    (
        "BLOCKED",
        "other",
        "第一行\n  第二行\r\n\n第三行",
        "# 判定：BLOCKED（other 第一行 第二行 第三行），退出码 2",
    ),
    ("BLOCKED", "other", "第一行\r第二行", "# 判定：BLOCKED（other 第一行 第二行），退出码 2"),
    ("BLOCKED", "other", "\n\n只有空段\n\n", "# 判定：BLOCKED（other 只有空段），退出码 2"),
    ("BLOCKED", "other", "第一段\n \t \n第二段", "# 判定：BLOCKED（other 第一段 第二段），退出码 2"),
    *(("BLOCKED", "other", f"a{sep}b", "# 判定：BLOCKED（other a b），退出码 2") for sep in SEPARATORS),
    ("BLOCKED", "other", f"a {LS} b", "# 判定：BLOCKED（other a b），退出码 2"),
    ("BLOCKED", "other", f"{LS}开头{PS}", "# 判定：BLOCKED（other 开头），退出码 2"),
    ("BLOCKED", "other", f"{NBSP}前后{IDEOGRAPHIC_SPACE}", "# 判定：BLOCKED（other 前后），退出码 2"),
    ("FAIL", "behavior_mismatch", "x" * 299, "# 判定：FAIL（behavior_mismatch " + "x" * 299 + "），退出码 1"),
    ("FAIL", "behavior_mismatch", "x" * 300, "# 判定：FAIL（behavior_mismatch " + "x" * 300 + "），退出码 1"),
    (
        "FAIL",
        "behavior_mismatch",
        "x" * 301,
        "# 判定：FAIL（behavior_mismatch " + "x" * 300 + "…），退出码 1",
    ),
    (
        "FAIL",
        "behavior_mismatch",
        "x" * 299 + "\x0by",
        "# 判定：FAIL（behavior_mismatch " + "x" * 299 + " …），退出码 1",
    ),
    (
        "FAIL",
        "behavior_mismatch",
        "\U0001f600" * 301,
        "# 判定：FAIL（behavior_mismatch " + "\U0001f600" * 300 + "…），退出码 1",
    ),
    (
        "FAIL",
        "behavior_mismatch",
        ("字" * 150 + "\n") * 3,
        "# 判定：FAIL（behavior_mismatch " + "字" * 150 + " " + "字" * 149 + "…），退出码 1",
    ),
]


@pytest.mark.parametrize("row", WINDOW_KIT_ROWS, ids=[f"row{i}" for i in range(len(WINDOW_KIT_ROWS))])
def test_verdict_line_is_what_the_window_kit_writes(row):
    verdict, cls, note, expected = row
    line = common.verdict_line(verdict, cls, note)
    assert line == expected
    assert line.splitlines() == [line]  # 按行读的人（含 splitlines 认的所有断行字符）读到的就是一整行


# ---- bf16 参照：对一个精确的预言机逐位核（f32 先舍一次、bf16 再舍一次，都是舍入到最近偶数） ----


def decode(word: int):
    sign = -1 if word & 0x8000 else 1
    exponent, mantissa = (word >> 7) & 0xFF, word & 0x7F
    if exponent == 0xFF:
        return ("nan",) if mantissa else ("inf", sign)
    if exponent == 0:
        return ("fin", sign, Fraction(mantissa, 128) * Fraction(2) ** -126)
    return ("fin", sign, (1 + Fraction(mantissa, 128)) * Fraction(2) ** (exponent - 127))


def floor_log2(value: Fraction) -> int:
    e = value.numerator.bit_length() - value.denominator.bit_length()
    while Fraction(2) ** e > value:
        e -= 1
    while Fraction(2) ** (e + 1) <= value:
        e += 1
    return e


def round_significand(value: Fraction, precision: int):
    """正的精确值舍到 precision 位有效数字（最近偶数，最小指数 -126）；溢出回 None。"""
    quantum = Fraction(2) ** (max(floor_log2(value), -126) - (precision - 1))
    whole, rest = divmod(value / quantum, 1)
    whole = int(whole)
    if rest > Fraction(1, 2) or (rest == Fraction(1, 2) and whole % 2):
        whole += 1
    rounded = whole * quantum
    return None if rounded >= Fraction(2) ** 128 else rounded


def encode(sign: int, value: Fraction) -> int:
    top = 0x8000 if sign < 0 else 0
    if value == 0:
        return top
    exponent = floor_log2(value)
    if exponent < -126:
        return top | int(value / Fraction(2) ** -126 * 128)
    return top | ((exponent + 127) << 7) | int((value / Fraction(2) ** exponent - 1) * 128)


def oracle_add(x: int, y: int) -> int:
    a, b = decode(x), decode(y)
    if a[0] == "nan" or b[0] == "nan" or (a[0] == b[0] == "inf" and a[1] != b[1]):
        return 0x7FC0
    if "inf" in (a[0], b[0]):
        return 0xFF80 if (a[1] if a[0] == "inf" else b[1]) < 0 else 0x7F80
    exact = a[1] * a[2] + b[1] * b[2]
    if exact == 0:
        return 0x8000 if a[1] < 0 and b[1] < 0 else 0
    sign = -1 if exact < 0 else 1
    single = round_significand(abs(exact), 24)
    half = None if single is None else round_significand(single, 8)
    return (0xFF80 if sign < 0 else 0x7F80) if half is None else encode(sign, half)


def same_value(got: int, want: int) -> bool:
    def is_nan(word: int) -> bool:
        return (word & 0x7F80) == 0x7F80 and bool(word & 0x7F)

    return got == want or (is_nan(got) and is_nan(want))


def test_bf16_reference_matches_an_exact_oracle():
    rng = random.Random(20261027)
    pairs = [(rng.randrange(65536), rng.randrange(65536)) for _ in range(12000)]
    for _ in range(12000):  # 指数相近的一对：尾数进位、平局、相消都在这里
        e = rng.randrange(1, 254)
        near = max(1, e - rng.randrange(0, 12))
        x = (rng.randrange(2) << 15) | (e << 7) | rng.randrange(128)
        y = (rng.randrange(2) << 15) | (near << 7) | rng.randrange(128)
        pairs.append((x, y))
    got = common.bf16_add_words([x for x, _ in pairs], [y for _, y in pairs])
    bad = [
        (hex(x), hex(y), hex(g))
        for (x, y), g in zip(pairs, got, strict=True)
        if not same_value(g, oracle_add(x, y))
    ]
    assert not bad, bad[:5]


@pytest.mark.parametrize(
    ("x", "y", "want"),
    [
        (0x3F80, 0x3F80, 0x4000),  # 1 + 1
        (0x3F80, 0x3B80, 0x3F80),  # 平局，尾数偶：留下
        (0x3F81, 0x3B80, 0x3F82),  # 平局，尾数奇：进位
        (0x3FFF, 0x3B80, 0x4000),  # 进位一路进到指数
        (0xBF81, 0xBB80, 0xBF82),  # 负数对称
        (0xBF80, 0x3F80, 0x0000),  # x + (-x) = +0
        (0x0000, 0x8000, 0x0000),
        (0x8000, 0x8000, 0x8000),  # -0 + -0 = -0
        (0x7F80, 0x3F80, 0x7F80),
        (0x7F7F, 0x7F7F, 0x7F80),  # 溢出成 inf
        (0x7F80, 0xFF80, 0x7FC0),  # inf - inf = NaN
        (0x7FC0, 0x3F80, 0x7FC0),
        (0xFFC1, 0x3F80, 0x7FC0),  # 负的、带载荷的 NaN 加 1：torch 的舍入一律出 0x7FC0
        (0x7F81, 0x3F80, 0x7FC0),  # 带载荷的 NaN（信号型的位型）
        (0xFF81, 0xBF80, 0x7FC0),
        (0x3F80, 0xFFC1, 0x7FC0),  # NaN 在第二个操作数上也一样
    ],
)
def test_bf16_reference_hand_computed_values(x, y, want):
    assert common.bf16_add_words([x], [y]) == [want]


def spread(distinct: int, size: int = 4096) -> bytes:
    """前 distinct 种取值（1 起，不含 0）轮着排满 size 字节。"""
    return bytes(1 + i % distinct for i in range(size))


@pytest.mark.parametrize(
    ("data", "blocked"),
    [
        (spread(1), True),
        (spread(2), True),
        (spread(15), True),  # 前 4096 字节不足 16 种取值：设备内存刚分出来多半是 0，这样的源看不出搬没搬
        (spread(16), False),  # 恰好 16 种：够了
        (spread(17), False),
        (spread(256 - 1), False),
        (bytes([7]) * 255, False),  # 不足 256 字节的块，只查全不全是 0
        (bytes([7]) * 256, True),  # 到 256 字节才数取值种类
        (bytes([7]) * 4095, True),
        (spread(15, 8192), True),
        (spread(15) + bytes(range(1, 256)) * 16, True),  # 只看前 4096 字节：后面再丰富也救不了
        (spread(16) + bytes([7]) * 4096, False),  # 前 4096 字节够了，后面是什么都不管
        (bytes([7]) + bytes(255), True),  # 256 字节里一个非零字节：只有 2 种取值
        (bytes(2), True),  # 小块全是 0
        (bytes([1, 0]), False),
        (bytes(4), True),
    ],
    ids=lambda value: str(value) if isinstance(value, bool) else f"{len(value)}B/{len(set(value[:4096]))}",
)
def test_copy_sources_that_prove_nothing_are_blocked_at_the_documented_edges(data, blocked):
    problem = common.copy_source_problem("c", data)
    assert (problem is not None) is blocked
    if problem:
        assert problem[:2] == (2, "precondition") and "不下结论" in problem[2]


def test_words_round_trip_and_value_classes():
    assert common.unpack_words(common.pack_words([0x3F80, 0x0001])) == [0x3F80, 0x0001]
    assert common.pack_words([0x3F80]) == b"\x80\x3f"  # 小端
    with pytest.raises(ValueError, match="2 的倍数"):
        common.unpack_words(b"\0\0\0")
    classes = {
        0x0000: "zero",
        0x8000: "zero",
        0x0001: "subnormal",
        0x3F80: "normal",
        0x7F80: "inf",
        0xFF80: "inf",
    }
    assert {word: common.value_class(word) for word in classes} == classes
    assert common.value_class(0x7FC0) == "nan" and common.value_class(0x7F81) == "nan"


def test_operand_and_reference_problems_name_the_case():
    normal, odd = common.pack_words([0x3F80, 0x0000]), common.pack_words([0x3F80, 0x0001])
    assert common.operand_problems("n8", normal, normal) == []
    (problem,) = common.operand_problems("n8", normal, odd)
    assert problem[:2] == (2, "precondition") and "n8" in problem[2] and "subnormal" in problem[2]
    want = common.pack_words(common.bf16_add_words([0x3F80, 0], [0x3F80, 0]))
    assert (
        common.reference_problem("n8", common.pack_words([0x3F80, 0]), common.pack_words([0x3F80, 0]), want)
        is None
    )
    bad = common.reference_problem(
        "n8", common.pack_words([0x3F80, 0]), common.pack_words([0x3F80, 0]), want[::-1]
    )
    assert bad and bad[:2] == (2, "evidence_incomplete") and "首个不同" in bad[2]


# ---- meta.txt、发射日志的读取 ----


def test_read_meta_reads_key_value_lines_and_reports_what_is_wrong(tmp_path):
    path = tmp_path / "meta.txt"
    path.write_text("# 注释\n\na = 1\nb=2\nc = x = y\n", encoding="utf-8")
    assert common.read_meta(path) == ({"a": "1", "b": "2", "c": "x = y"}, [])
    path.write_text("a = 1\na = 2\n没有等号\n", encoding="utf-8")
    meta, problems = common.read_meta(path)
    assert meta == {"a": "1"} and "写了两遍" in problems[0] and "键 = 值" in problems[1]
    assert common.read_meta(tmp_path / "nowhere.txt")[1] == ["没有 nowhere.txt"]
    path.write_bytes(b"\xff\xfe\n")
    assert "读不了" in common.read_meta(path)[1][0]


def test_numbers_and_hashes_are_read_as_numbers():
    assert [common.number(text) for text in ("0x1F", "0X1f", "31", "-1", "0010")] == [31, 31, 31, -1, 10]
    with pytest.raises(ValueError, match="invalid literal"):
        common.number("abc")
    assert common.hash_pair("0x1 0x2") == (1, 2)
    assert common.hash_pair("0X00000000000000ff ABC") == (255, 0xABC)
    assert common.hash_pair("0x1") is None and common.hash_pair("0x1 0x2 0x3") is None
    assert common.hash_pair("0x1 xyz") is None and common.hash_pair(f"0x{1 << 64:x} 0x1") is None
    assert common.hash_text((255, 16)) == "0xff 0x10" and common.hash_text(None) == "无"


def journal_of(tmp_path: Path, *launches: dict[str, bytes], damage=None) -> Path:
    ev = Evidence(files={name: data for files in launches for name, data in files.items()})
    if damage:
        damage(ev)
    directory = place(ev, tmp_path)
    (directory / "launches").mkdir(exist_ok=True)
    return directory


def test_read_journal_reads_the_launch_fields(tmp_path):
    launches, problems = common.read_journal(
        journal_of(tmp_path, journal_launch(1, 1, 1024), journal_launch(2, 2, 5000))
    )
    assert not problems and [launch.seq for launch in launches] == [1, 2]
    first = launches[0]
    assert (first.field("form"), first.expansion, first.kernel_id, first.jobs) == (
        "K",
        "single",
        0x1F3A9C07,
        1,
    )
    assert first.field("grid") == "1 1 1" and first.field("grid", abi=True) == ""  # v2 的记录里没有 grid
    assert first.field("kernel_id") == first.field("kernel_id", abi=True) == "0x1f3a9c07"
    assert first.elf_hash == common.hash_pair(hash_text(1)) and first.abi_size > 0
    assert first.out is not None and first.out["result"] == "ok" and first.field("nonsense") == ""
    assert launches[1].field("grid") == "5 1 1"


def test_read_journal_reports_what_is_wrong(tmp_path):
    assert "没有 launches/" in common.read_journal(place(Evidence(files={"x": b""}), tmp_path))[1][0]
    gap = journal_of(tmp_path, journal_launch(1, 1, 1024), journal_launch(3, 2, 1024))
    assert any("不连续" in problem for problem in common.read_journal(gap)[1])
    stray = journal_of(tmp_path, journal_launch(1, 1, 1024), {"launches/README": b"x"})
    assert any("认不出" in problem for problem in common.read_journal(stray)[1])
    short = journal_of(tmp_path, {f"launches/001-add_kernel/{name}": b"x" for name in ("abi.txt", "in.txt")})
    assert any(
        "认不出" in problem and "001-add_kernel" in problem for problem in common.read_journal(short)[1]
    )
    gone = journal_of(
        tmp_path, journal_launch(1, 1, 1024), damage=lambda ev: ev.files.pop(launch_file(1, "in.txt"))
    )
    assert any("读不了" in problem for problem in common.read_journal(gone)[1])
    unfinished = journal_of(
        tmp_path, journal_launch(1, 1, 1024), damage=lambda ev: ev.files.pop(launch_file(1, "out.txt"))
    )
    launches, problems = common.read_journal(unfinished)
    assert not problems and launches[0].out is None  # 没有 out.txt 即那次发射没有结束：不是读不通


def test_read_journal_reads_a_rejected_launch(tmp_path):
    launches, problems = common.read_journal(
        journal_of(tmp_path, rejected_launch(1, 1, 1024, "program_area_exhausted"))
    )
    assert not problems and launches[0].out is not None
    assert launches[0].out["result"] == "rejected" and launches[0].out["code"] == "program_area_exhausted"
    assert launches[0].out["message"] == REJECTED_MESSAGE and launches[0].out["total_ns"] == "444"
    assert "device_ns" not in launches[0].out  # 没有提交作业：没有设备自报的耗时


def crlf(name: str):
    return lambda ev: ev.files.update({name: ev.files[name].replace(b"\n", b"\r\n")})


@pytest.mark.parametrize("name", ["in.txt", "out.txt"])
def test_crlf_in_a_file_the_device_layer_writes_is_refused_not_silently_translated(tmp_path, name):
    ev = Evidence(files=journal_launch(1, 1, 1024), dirs=["launches"])
    crlf(launch_file(1, name))(ev)
    launches, problems = common.read_journal(place(ev, tmp_path))
    # 新旧两种日志格式共用同一份检查，报的是格式无关的说法（「输入部分」「结局部分」），不是具体哪个文件名。
    part = "输入" if name == "in.txt" else "结局"
    assert any(part in problem and "\\r" in problem and "CRLF" in problem for problem in problems), problems
    assert launches[0].field("form") == "K"  # 照读：值里没有 \r 的尾巴，判卷照样往下看别的毛病
    assert common.structure_problems(launches[0]) == [] and launches[0].result == "ok"


def test_crlf_in_meta_is_refused(tmp_path):
    path = place(Evidence(meta={"gate": "n1", "backend": "dort"}), tmp_path) / "meta.txt"
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    meta, problems = common.read_meta(path)
    assert any("\\r" in problem and "CRLF" in problem for problem in problems)
    assert meta == {"gate": "n1", "backend": "dort"}  # 读得出来的照读


def test_a_crlf_abi_text_is_legal_and_its_size_is_counted_in_bytes(tmp_path):
    ev = Evidence(files=journal_launch(1, 1, 1024), dirs=["launches"])
    abi, entry = launch_file(1, "abi.txt"), launch_file(1, "in.txt")
    old_size = len(ev.files[abi])
    crlf(abi)(ev)
    new_size = len(ev.files[abi])
    assert new_size > old_size
    edit(ev, entry, f"abi_file abi.txt {old_size}", f"abi_file abi.txt {new_size}")  # 大小按原始字节记
    launches, problems = common.read_journal(place(ev, tmp_path))
    assert not problems and launches[0].abi_size == new_size
    assert common.structure_problems(launches[0]) == [] and common.guard_violations(launches[0]) == []


def doc_has(phrase: str, doc: str | None = None) -> bool:
    """文档里有这句话（缺省看模块文档）：折行与缩进不算（中文里折行会把一句话断成两段）。"""
    return "".join(phrase.split()) in "".join((common.__doc__ if doc is None else doc or "").split())


def test_the_module_doc_tells_how_a_driver_refusal_on_an_elf_hash_mismatch_is_judged():
    for phrase in (
        "refused:elf_hash_mismatch",
        "驱动自己的码，不是设备层的拒绝",
        "BLOCKED `precondition`",
        "装出来的那一对不在证据里",
        "recorded_elf_hash",
        "case.<k>.assembled_elf_hash",
        "case.<k>.hash_checks",
    ):
        assert doc_has(phrase), phrase
    assert common.ELF_HASH_MISMATCH == "elf_hash_mismatch"


def test_the_module_doc_says_what_happens_when_eager_open_itself_raises():
    # open 抛异常时没有设备可读，status 与版本字都写不出来：驱动不写 meta.txt，
    # 判卷判证据不全，以驱动末行的类为准
    for phrase in (
        "闸核不过",
        "头已经写下了",
        "`eager.open` 自己抛异常",
        "不写 meta.txt",
        "判 BLOCKED `evidence_incomplete`",
        "以驱动末行的类为准",
    ):
        assert doc_has(phrase), phrase
    assert not doc_has("开设备失败")  # 「开设备失败」说的若是 open 抛异常，那时写不出 status，这句话是错的


def test_the_module_doc_tells_the_driver_how_to_write_meta_txt():
    # 驱动作者拿判卷的模块文档当唯一的依据：写头的时机、更新的方式、写坏了判什么，都要在里面
    for phrase in (
        "开成设备（`eager.open` 返回、取到 `status` 与版本字）之后立刻写头，先写头、再核闸",
        "launch_delta = 0",
        "每条语句之后整份重写一次",
        "整份原子替换",
        "只写 `\\n` 换行",
        "meta.txt 写坏了",
        "判 BLOCKED `evidence_incomplete`",
        "缺 `launch_delta`",
    ):
        assert doc_has(phrase), phrase
    # 第一句字面读成「闸过了才写头」：照它做的驱动在闸上停下时没有 meta.txt，保现场的类就丢了；
    # 两份真驱动是先写头、再核闸
    assert not doc_has("过版本字闸之后立刻写头")


def test_the_module_doc_agrees_with_itself_about_launch_delta_when_the_driver_stops_at_a_gate():
    # 头里就有 launch_delta = 0（上面一节），驱动在闸上停下时只是还没有 case 记录；
    # 判卷两种头都收（g1 的测试钉着）
    assert doc_has("驱动在闸上停下时头里只有 `launch_delta = 0`、还没有 case 记录")
    assert doc_has("头里没有 `launch_delta` 的也照判，缺的另记一笔")
    assert not doc_has("闸上停下时它们还没写")
    header_doc = common._header_problems.__doc__
    assert doc_has("驱动在闸上停下时头里只有 launch_delta = 0、还没有 case 记录", header_doc)
    assert doc_has("头里没有 launch_delta 的也照判", header_doc)
    assert not doc_has("launch_delta 与 case 还没写", header_doc)


# 同一个 result 写了两遍、哪个才对说不清时，拿不准按最严的算；文档写的次序：设备级、作业级、被拒收、ok
SEVERITY_ORDER = ["device_fault", "job_fault", "rejected", "ok"]
PAIRS = [(a, b) for a in SEVERITY_ORDER for b in SEVERITY_ORDER if a != b]


@pytest.mark.parametrize("words", PAIRS, ids=["-then-".join(words) for words in PAIRS])
def test_a_result_written_twice_is_a_problem_and_the_most_severe_one_is_kept(tmp_path, words):
    ev = Evidence(files=journal_launch(1, 1, 1024), dirs=["launches"])
    edit(ev, launch_file(1, "out.txt"), "result ok\n", f"result {words[0]}\nresult {words[1]}\n")
    launches, problems = common.read_journal(place(ev, tmp_path))
    assert any("result 写了不止一行" in problem for problem in problems), problems
    assert launches[0].result == min(
        words, key=SEVERITY_ORDER.index
    )  # 两个顺序、四种结局的每一对都按这个次序取


def test_any_key_written_twice_in_out_txt_is_a_problem(tmp_path):
    ev = Evidence(files=journal_launch(1, 1, 1024), dirs=["launches"])
    edit(ev, launch_file(1, "out.txt"), "guard_ns 111\n", "guard_ns 111\nguard_ns 112\n")
    launches, problems = common.read_journal(place(ev, tmp_path))
    assert any("guard_ns 写了不止一行" in problem for problem in problems)
    assert launches[0].result == "ok"


ABI_SIZE = len(record_text(1).encode())
STRUCTURE_ROWS = [
    ("in.txt", "form K\n", "", "in.txt 里 form 有 0 行"),
    ("in.txt", "form K\n", "form K\nform A\n", "in.txt 里 form 有 2 行"),
    ("in.txt", "kernel_id 0x1f3a9c07\n", "", "in.txt 里 kernel_id 有 0 行"),
    ("in.txt", "kernel_id 0x1f3a9c07", "kernel_id 1f3a", "in.txt 的 kernel_id 要写 0x 开头"),
    ("in.txt", "expansion single\n", "", "in.txt 里 expansion 有 0 行"),
    ("in.txt", "expansion single", "expansion double", "in.txt 的 expansion 要写 single 或 per_program"),
    ("in.txt", "allow_pending yes\n", "", "in.txt 里 allow_pending 有 0 行"),
    (
        "in.txt",
        "allow_pending yes\n",
        "allow_pending yes\nallow_pending no\n",
        "in.txt 里 allow_pending 有 2 行",
    ),
    ("in.txt", "allow_pending yes", "allow_pending maybe", "in.txt 的 allow_pending 要写 yes 或 no"),
    ("in.txt", "jobs 1\n", "", "in.txt 里 jobs 有 0 行"),
    ("in.txt", "jobs 1\n", "jobs many\n", "in.txt 的 jobs 要写十进制整数"),
    ("in.txt", "grid 1 1 1\n", "", "in.txt 里 grid 有 0 行"),
    ("in.txt", "grid 1 1 1\n", "grid 1 1 1\ngrid 1 1 1\n", "in.txt 里 grid 有 2 行"),
    ("in.txt", "grid 1 1 1", "grid 1 1", "in.txt 的 grid 要三个数"),
    ("in.txt", "grid 1 1 1", "grid a b c", "in.txt 的 grid 要三个数"),
    ("abi.txt", "arg 3 i32 n_elements\n", "arg 3 i32 n_elements 1024\n", "标量实参后面只许是 stride 尾项"),
    ("abi.txt", f"arg 0 ptr x_ptr r {EXTENT_EXPR}", "arg 0 ptr x_ptr r", "指针实参要写「访问"),
    ("in.txt", "csr cur_seq_len 1\n", "", "in.txt 里 csr 有 1 行"),
    ("in.txt", "csr cur_seq_len 1", "csr cur_seq_len x", "csr"),
    ("in.txt", f"abi_file abi.txt {ABI_SIZE}\n", "", "in.txt 里 abi_file 有 0 行"),
    ("in.txt", f"abi_file abi.txt {ABI_SIZE}", "abi_file abi.txt many", "abi_file"),
    ("in.txt", f"elf_hash {hash_text(1)}", "elf_hash 0xzz 0x1", "in.txt 的 elf_hash"),
    ("in.txt", "arg 3 i32 n_elements 1024\n", "", "实参的个数"),
    ("in.txt", "arg 3 i32 n_elements 1024", "arg 3 i32", "in.txt 的 arg"),
    (
        "in.txt",
        "arg 2 ptr output_ptr 0xc0400000 2048",
        "arg 2 ptr output_ptr 0xc0400000",
        "指针实参要写「地址 extent」",
    ),
    ("in.txt", "arg 3 i32", "arg 4 i32", "实参序号要从 0 起连续"),
    ("in.txt", "launch num_programs_x 1\n", "", "发射字的角色对不上"),
    ("in.txt", "launch num_programs_x 1", "launch core_id 1", "发射字的角色要是"),
    ("in.txt", "launch num_programs_x 1\n", "launch num_programs_x\n", "launch 行要写"),
    ("in.txt", "kabi_write 0x11b4 0x1f3a9c07\n", "kabi_write 0x11b4\n", "kabi_write 行要写"),
    ("abi.txt", "launch num_programs_x\n", "", "发射字的角色对不上"),
    ("abi.txt", "grid 1 1 1\n", "grid 1 1 1\n", "no-op"),
    ("abi.txt", "dope_abi 2\n", "", "abi.txt 的第一条有效行不是 dope_abi"),
    ("abi.txt", "dope_abi 2\n", "form K\ndope_abi 2\n", "abi.txt 的第一条有效行不是 dope_abi"),
    ("abi.txt", "dope_abi 2\n", "dope_abi 2\ndope_abi 2\n", "abi.txt 里 dope_abi 有 2 行"),
    ("abi.txt", "form K\n", "", "abi.txt 里 form 有 0 行"),
    ("abi.txt", "kernel add_kernel\n", "", "abi.txt 里 kernel 有 0 行"),
    ("abi.txt", "kernel_id 0x1f3a9c07\n", "", "abi.txt 里 kernel_id 有 0 行"),
    ("abi.txt", "expansion single\n", "", "abi.txt 里 expansion 有 0 行"),
    ("abi.txt", "form K\n", "form A\n", "in.txt 与 abi.txt 里的 form 不一致"),
    ("abi.txt", "expansion single\n", "expansion per_program\n", "in.txt 与 abi.txt 里的 expansion 不一致"),
    (
        "abi.txt",
        "kernel_id 0x1f3a9c07\n",
        "kernel_id 0x1f3a9c08\n",
        "in.txt 与 abi.txt 里的 kernel_id 不一致",
    ),
    ("abi.txt", "arg 3 i32 n_elements\n", "", "实参的个数"),
    ("abi.txt", f"elf_hash {hash_text(1)}", f"elf_hash {hash_text(2)}", "elf_hash 不一致"),
    ("abi.txt", "kernel add_kernel\n", "kernel add_kernel\n# x\n", "abi_file"),
]
STRUCTURE_ROWS = [row for row in STRUCTURE_ROWS if row[3] != "no-op"]


def test_a_clean_launch_has_no_structure_problem(tmp_path):
    assert common.structure_problems(only_launch(tmp_path)) == []


def test_old_captable_and_constructs_lines_are_taken_and_ignored(tmp_path):
    """能力表不再维护：日志里不再有这些行；旧日志里有的照收、忽略，写成什么样都不算结构问题。"""

    def legacy(ev):
        edit(ev, launch_file(1, "in.txt"), "expansion single\n", "expansion single\ncaptable 1 1\n")
        edit(ev, launch_file(1, "abi.txt"), "form K\n", "form K\ncaptable x y z\nconstructs ct1\n")

    launch = only_launch(tmp_path, legacy)
    # abi.txt 变长了，in.txt 里记的字节数要跟着改，才只剩这两行的影响
    problems = [p for p in common.structure_problems(launch) if "abi_file" not in p]
    assert problems == []


@pytest.mark.parametrize(
    ("name", "old", "new", "said"), STRUCTURE_ROWS, ids=[f"{row[0]}:{row[3]}" for row in STRUCTURE_ROWS]
)
def test_a_damaged_journal_file_is_a_structure_problem_not_a_guard_violation(tmp_path, name, old, new, said):
    launch = only_launch(tmp_path, lambda ev: edit(ev, launch_file(1, name), old, new))
    problems = common.structure_problems(launch)
    assert any(said in problem for problem in problems), problems


def test_an_empty_journal_file_is_a_structure_problem_and_never_raises(tmp_path):
    for name in ("in.txt", "abi.txt"):
        launch = only_launch(tmp_path, lambda ev, n=name: ev.files.update({launch_file(1, n): b""}))
        assert common.structure_problems(launch)


def test_the_value_rules_are_left_to_the_guard_check_when_the_structure_is_whole(tmp_path):
    launch = only_launch(
        tmp_path, lambda ev: edit(ev, launch_file(1, "in.txt"), "i32 n_elements", "u32 n_elements")
    )
    assert common.structure_problems(launch) == []
    assert any("scalar_mismatch" in why for why in common.guard_violations(launch))


def test_the_value_rules_that_the_guard_enforces_are_unchanged_by_the_structure_check(tmp_path):
    launch = only_launch(tmp_path, lambda ev: edit(ev, launch_file(1, "abi.txt"), "dope_abi 2", "dope_abi 1"))
    assert (
        common.structure_problems(launch) == []
    )  # 版本不认识（v1 的记录也不认）不是结构问题：是守卫该拒的值
    assert any("abi_mismatch" in why and "dope_abi" in why for why in common.guard_violations(launch))


def test_the_journal_is_split_on_newline_only(tmp_path):
    """message 里只转义了 \\r 与 \\n，别的断行符（\\x0b、\\x0c、U+0085、U+2028）要留在原行里。"""
    odd = "前\x0b后\x0c再" + chr(0x2028) + "尾\x85末"
    launch = journal_launch(1, 1, 1024)

    def damage(ev: Evidence) -> None:
        edit(
            ev,
            launch_file(1, "out.txt"),
            "result ok\njobs_done 1\ndevice_ns 12345\n",
            f"result job_fault\njobs_done 0\ncode 307\nmessage {odd}\n",
        )

    launches, problems = common.read_journal(journal_of(tmp_path, launch, damage=damage))
    assert not problems and launches[0].out is not None
    assert launches[0].out["message"] == odd and launches[0].out["code"] == "307"


GUARD_ROWS = [
    ("in.txt", "x_ptr 0xc0000000 2048", "x_ptr 0xc0000020 2048", "misaligned"),
    ("in.txt", "x_ptr 0xc0000000 2048", "x_ptr 0x1000 2048", "unknown_pointer"),
    ("in.txt", "arg 2 ptr output_ptr 0xc0400000", "arg 2 ptr output_ptr 0xc0000000", "aliased_write"),
    ("in.txt", "n_elements 1024", "n_elements 1000", "extent_mismatch"),  # extent 随 n 变：日志里没跟着变
    ("in.txt", "x_ptr 0xc0000000 2048", "x_ptr 0xc0000000 4096", "extent_mismatch"),
    ("in.txt", "i32 n_elements", "u32 n_elements", "scalar_mismatch"),
    ("in.txt", "arg 3 i32 n_elements 1024", "arg 3 i32 n_elements 3000000000", "scalar_mismatch"),  # 超出 i32
    ("in.txt", "grid 1 1 1", "grid 0 1 1", "grid_mismatch"),
    ("in.txt", "jobs 1\n", "jobs 2\n", "jobs_mismatch"),
    ("in.txt", "csr past_kv_cur_seq_len 1", "csr past_kv_cur_seq_len 0", "bad_csr"),
    ("in.txt", "csr cur_seq_len 1", "csr cur_seq_len 0", "bad_csr"),  # 守卫放行的，判卷照拒
    ("in.txt", "kabi_write 0x11b4 0x1f3a9c07", "kabi_write 0x11b4 0x1f3a9c08", "kabi_write_mismatch"),  # R_ID
    ("in.txt", "kabi_write 0x11bc 0x3000000", "kabi_write 0x11bc 0x3000040", "kabi_write_mismatch"),  # 指针字
    ("in.txt", "kabi_write 0x11c8 0x400", "kabi_write 0x11c8 0x3ff", "kabi_write_mismatch"),  # 标量字
    (
        "in.txt",
        "launch num_programs_x 1",
        "launch num_programs_x 2",
        "kabi_write_mismatch",
    ),  # 发射字对不上 grid
    ("in.txt", "form K", "form A", "abi_mismatch"),
    ("abi.txt", "dope_abi 2", "dope_abi 1", "abi_mismatch"),
]


def only_launch(tmp_path: Path, damage=None) -> common.Launch:
    launches, problems = common.read_journal(journal_of(tmp_path, journal_launch(1, 1, 1024), damage=damage))
    assert not problems
    return launches[0]


def test_a_clean_launch_has_no_guard_violation(tmp_path):
    assert common.guard_violations(only_launch(tmp_path)) == []


@pytest.mark.parametrize(
    ("name", "old", "new", "tag"), GUARD_ROWS, ids=[row[3] + ":" + row[2] for row in GUARD_ROWS]
)
def test_each_guard_rule_is_rechecked_from_the_journal(tmp_path, name, old, new, tag):
    launch = only_launch(tmp_path, lambda ev: edit(ev, launch_file(1, name), old, new))
    violations = common.guard_violations(launch)
    assert violations and tag in violations[0]


@pytest.mark.parametrize(
    ("name", "old", "new"),
    [
        ("in.txt", "csr cur_seq_len 1\n", ""),
        ("in.txt", "n_elements 1024", "n_elements abc"),
    ],
    ids=["one csr line", "unreadable number"],
)
def test_a_journal_that_cannot_be_read_is_not_a_guard_violation(tmp_path, name, old, new):
    launch = only_launch(tmp_path, lambda ev: edit(ev, launch_file(1, name), old, new))
    with pytest.raises((ValueError, IndexError)):
        common.guard_violations(launch)


# ==== 判卷框架与命令行外壳 ====

TOY_ITEMS = ("backend", "alpha", "beta")
TOY = common.Gate("toy", TOY_ITEMS, lambda gate, path, options: common.Outcome(0, "ok", "玩具关口 PASS"))
FULL = common.Options(require=TOY_ITEMS)
DRY = common.Options(require=TOY_ITEMS, allow_fake=True)


def finished(adds: dict, options: common.Options = FULL, backend: str = "dort") -> common.Outcome:
    report = common.opening(TOY, options, backend)
    assert isinstance(report, common.Report)
    for item, problems in adds.items():
        report.add(item, problems)
    report.summary = "都过"
    return report.finish()


def test_opening_refuses_what_is_not_dort_evidence():
    for backend in ("fake", "dort-native"):
        out = common.opening(TOY, FULL, backend)
        assert isinstance(out, common.Outcome) and (out.code, out.cls) == (1, "backend_mismatch")
    assert "--allow-fake" in common.opening(TOY, FULL, "fake").note  # type: ignore[union-attr]
    assert "跳过 3 项" in common.opening(TOY, FULL, "stub").note  # type: ignore[union-attr]
    unknown = common.opening(TOY, FULL, None, ["没有 meta.txt"])
    assert isinstance(unknown, common.Outcome) and (unknown.code, unknown.cls) == (2, "evidence_incomplete")
    assert "没有 meta.txt" in unknown.note
    assert isinstance(common.opening(TOY, DRY, "fake"), common.Report)


def test_opening_demands_the_whole_require_list_whichever_backend_the_evidence_comes_from():
    # 必过清单要列全是计划与清单的一致性，不是设备事实：假后端的演练也要查
    # （`--allow-fake` 只放过「证据来自假后端」）。
    out = common.opening(TOY, common.Options(require=("backend", "alpha")), "dort")
    assert (
        isinstance(out, common.Outcome) and (out.code, out.cls) == (2, "precondition") and "beta" in out.note
    )
    for options in (
        common.Options(require=("backend",), allow_fake=True),
        common.Options(require=("backend", "alpha"), allow_fake=True),
    ):
        out = common.opening(TOY, options, "fake")
        assert isinstance(out, common.Outcome) and (out.code, out.cls) == (2, "precondition"), options
        assert "beta" in out.note and "后端 fake" in out.note
    assert "alpha" in common.opening(TOY, common.Options(require=("backend",), allow_fake=True), "fake").note  # type: ignore[union-attr]
    assert isinstance(common.opening(TOY, DRY, "fake"), common.Report)  # 列全了就收（DRY 是列全的）


def test_a_report_with_no_problem_is_a_pass_that_counts_its_skips():
    out = finished({"alpha": [], "beta": []})
    assert (out.code, out.cls) == (0, "ok") and "跳过 0 项" in out.note and out.note.startswith("都过")
    assert out.lines[0] == "关口 toy（后端 dort）" and out.lines[1].startswith(
        "检查项：backend PASS；alpha PASS"
    )


def test_a_fail_outranks_a_blocked_whatever_the_item_order():
    out = finished({"alpha": [common.block("other", "先")], "beta": [common.fail("numeric_mismatch", "后")]})
    assert (out.code, out.cls) == (1, "numeric_mismatch")
    out = finished({"alpha": [common.broken("甲"), common.block("other", "乙")], "beta": []})
    assert (out.code, out.cls) == (2, "evidence_incomplete") and out.note.startswith(
        "甲"
    )  # 同一档取次序靠前的
    assert any(line == "  alpha BLOCKED other：乙" for line in out.lines)  # 每条问题都列在报告里


def test_a_skipped_required_item_is_not_a_pass():
    out = finished({"alpha": [], "beta": None})
    assert (out.code, out.cls) == (2, "evidence_incomplete")
    assert "必过项被跳过：beta" in out.note and "跳过 1 项" in out.note


CONDITIONAL = common.Gate(
    "toy",
    TOY_ITEMS,
    lambda gate, path, options: common.Outcome(0, "ok", "玩具关口 PASS"),
    conditional=("gamma",),
)


def finished_with_gamma(adds: dict, options: common.Options = FULL, backend: str = "dort") -> common.Outcome:
    report = common.opening(CONDITIONAL, options, backend)
    assert isinstance(report, common.Report)
    for item, problems in adds.items():
        report.add(item, problems)
    report.summary = "都过"
    return report.finish()


def test_a_conditional_item_is_not_required_and_its_skip_never_blocks():
    assert isinstance(common.opening(CONDITIONAL, FULL, "dort"), common.Report)  # 必过清单列全必过项就够了
    out = finished_with_gamma({"alpha": [], "beta": [], "gamma": None})
    assert (
        (out.code, out.cls) == (0, "ok")
        and "跳过 0 项" in out.note
        and out.note.endswith("必过 backend alpha beta")
    )
    assert out.lines[1] == "检查项：backend PASS；alpha PASS；beta PASS；gamma SKIP（非必过）"
    out = finished_with_gamma({"alpha": [], "beta": [], "gamma": []})
    assert (out.code, out.cls) == (0, "ok") and out.lines[1].endswith("gamma PASS（非必过）")


def test_what_a_conditional_item_confirms_or_finds_broken_decides_like_any_other_item():
    out = finished_with_gamma({"alpha": [], "beta": [], "gamma": [common.fail("behavior_mismatch", "变了")]})
    assert (out.code, out.cls) == (1, "behavior_mismatch") and out.note.startswith("变了")
    assert "  gamma FAIL behavior_mismatch：变了" in out.lines  # 条件项的问题算数，不带「不影响判定」
    out = finished_with_gamma({"alpha": [], "beta": [], "gamma": [common.broken("坏了")]})
    assert (out.code, out.cls) == (2, "evidence_incomplete") and out.note.startswith("坏了")
    out = finished_with_gamma(  # 必过项里的 BLOCKED 压不过条件项里的 FAIL
        {"alpha": [common.broken("甲")], "beta": [], "gamma": [common.fail("behavior_mismatch", "变了")]}
    )
    assert (out.code, out.cls) == (1, "behavior_mismatch")
    out = finished_with_gamma(  # 同一档里必过项在前
        {
            "alpha": [common.fail("numeric_mismatch", "甲")],
            "beta": [],
            "gamma": [common.fail("behavior_mismatch", "乙")],
        }
    )
    assert (out.code, out.cls) == (1, "numeric_mismatch")


def test_a_conditional_item_cannot_be_listed_in_the_require_list():
    assert common.parse_require("backend, alpha, beta", CONDITIONAL) == ("backend", "alpha", "beta")
    with pytest.raises(common.UsageError, match="gamma.*不是必过项"):
        common.parse_require("backend,alpha,beta,gamma", CONDITIONAL)
    with pytest.raises(common.UsageError, match="不认识的项名"):
        common.parse_require("backend,alpha,beta,nonsense", CONDITIONAL)


def test_a_dry_run_is_never_a_window_pass():
    good = finished({"alpha": [], "beta": []}, DRY, "fake")
    assert (good.code, good.cls) == (0, "dry_run") and good.note.startswith("演练：假后端的证据")
    bad = finished({"alpha": [common.fail("numeric_mismatch", "x")], "beta": []}, DRY, "fake")
    assert (bad.code, bad.cls) == (2, "dry_run") and "本来的结局是 numeric_mismatch" in bad.note


def test_a_long_note_is_cut_but_the_scope_stays():
    out = finished({"alpha": [common.block("env_blocked", "字" * 400)], "beta": []})
    assert len(out.note) <= common.NOTE_LIMIT and "…" in out.note
    assert out.note.endswith("必过 backend alpha beta")


@pytest.mark.parametrize(
    ("word", "backend", "allow", "cls"),
    [
        (0x03010101, "dort", False, None),
        (0x03000100, "dort", False, None),
        (0x04000000, "dort", False, "env_blocked"),
        (None, "dort", False, "env_blocked"),
        (0x04000000, "dort", True, None),
        (None, "dort", True, None),
        (None, "fake", False, None),
        (0x04000000, "fake", False, "env_blocked"),
    ],
)
def test_the_drt_gate(word, backend, allow, cls):
    problem = common.drt_problem(word, backend, common.Options(allow_unknown_drt=allow))
    assert (problem[:2] if problem else None) == ((2, cls) if cls else None)


def shell(argv, gates=None) -> int:
    return common.main("toy.py", gates or {"toy": TOY}, argv)


def verdict_of(capsys) -> tuple[str, str, int]:
    last = capsys.readouterr().out.rstrip("\n").splitlines()[-1]
    match = VERDICT.fullmatch(last)
    assert match, last
    return match[1], match[2], int(match[4])


def test_usage_errors_are_blocked_preconditions_with_a_verdict_line(capsys):
    for argv in (
        [],
        ["--gate", "toy"],
        ["--gate", "nonsense", "x", "--require", "alpha"],
        ["--gate", "toy", "x"],
        ["--gate", "toy", "x", "--require", ""],
        ["--gate", "toy", "x", "--require", "nonsense"],
        ["--gate", "toy", "x", "--require", "alpha", "--backend", "fake"],
    ):
        assert shell(argv) == 2
        assert verdict_of(capsys) == ("BLOCKED", "precondition", 2), argv


def test_the_verdict_line_is_last_and_the_exit_code_is_its_code(capsys):
    assert shell(["--gate", "toy", "x", "--require", "backend,alpha,beta"]) == 0
    assert capsys.readouterr().out.rstrip("\n").splitlines()[-1] == common.verdict_line(
        "PASS", "ok", "玩具关口 PASS"
    )


def test_help_is_not_a_run_and_has_no_verdict_line(capsys):
    assert shell(["--help"]) == 0
    assert "# 判定：" not in capsys.readouterr().out


def test_an_exception_in_a_judge_is_a_blocked_script_error(capsys):
    def boom(gate, path, options):
        raise RuntimeError("坏了")

    gate = common.Gate("toy", TOY_ITEMS, boom)
    assert shell(["--gate", "toy", "x", "--require", "backend,alpha,beta"], {"toy": gate}) == 2
    assert verdict_of(capsys)[:2] == ("BLOCKED", "script_error")


def test_an_old_interpreter_is_blocked_before_anything_is_read(monkeypatch, capsys):
    assert "3.10" in (common.python_problem((3, 9, 6)) or "")
    assert common.python_problem((3, 10, 0)) is None and common.python_problem((3, 14, 7)) is None
    monkeypatch.setattr(common, "running_python", lambda: (3, 9, 6))
    assert shell(["--help"]) == 2
    assert verdict_of(capsys)[:2] == ("BLOCKED", "env_blocked")


def test_a_verdict_line_that_cannot_be_written_is_not_a_pass(monkeypatch):
    def closed(*args, **kwargs):
        raise OSError("stdout closed")

    monkeypatch.setattr("builtins.print", closed)
    assert common.emit(common.Outcome(0, "ok", "x")) == 2
    assert common.emit(common.Outcome(1, "numeric_mismatch", "x")) == 1


@pytest.mark.parametrize(
    ("code", "cls"), [(1, "env_blocked"), (0, "job_fault"), (2, "numeric_mismatch"), (7, "other")]
)
def test_a_pairing_the_verdict_cannot_carry_still_ends_in_a_blocked_verdict_line(capsys, code, cls):
    assert common.emit(common.Outcome(code, cls, "配错了", ("报告一行",))) == 2
    shown = capsys.readouterr().out.rstrip("\n").splitlines()
    match = VERDICT.fullmatch(shown[-1])
    assert match and match.group(1, 2, 4) == ("BLOCKED", "script_error", "2")
    assert shown[0] == "报告一行" and len(shown) == 2 and cls in shown[-1]


def test_parse_require_keeps_the_order_and_refuses_unknown_names():
    assert common.parse_require("beta, alpha", TOY) == ("beta", "alpha")
    for raw in (None, "", " , ", "alpha,nonsense"):
        with pytest.raises(common.UsageError):
            common.parse_require(raw, TOY)
