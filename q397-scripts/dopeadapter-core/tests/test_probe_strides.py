"""步骤 ③ 的 `strides` 项（tools/probe_judge.py）与它读的行距表 strides.txt（tools/probe_drive.py 写）。

③ 的判卷另加 `strides`：核每组的行距、跨界行数不少于 1，并记下最大通过的行距。驱动在发射之前把每次发射的
行距、行宽、行数、源缓冲起址与按它们算出的跨 4 KB 行数写进 strides.txt；判卷按说明与起址重算、对账，核
「有一组跨 4 KB 才算这一组有效」，并在报告里写最大通过的行距、第一个不对的行距与它的形态。数值对不对仍是
`outputs` 项的事（数值不对判 FAIL numeric_mismatch，压过 strides 的 BLOCKED）。
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest
from probe_support import (
    ALL,
    POOL_BASE,
    RIGHT,
    WRONG,
    flip,
    judge,
    probe_desc,
    probe_judge,
    probe_refs,
    verdict,
    write_evidence,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import probe_drive  # noqa: E402

ROWS, COLS = 22, 64  # 行宽 128 字节
STRIDES = [64, 96, 160, 0]  # 紧凑、192 B（第 21 行从 4032 起：跨 4 KB）、320 B、零行距的只读广播
REQUIRE = (*ALL, "strides")


def geo_text(strides=STRIDES, rows=ROWS, cols=COLS, size=8192, pre="") -> str:
    launches = "".join(f"launches = csr 1 1 scalars x_stride={s}\n" for s in strides)
    return (
        f"id = _geo\ntitle = 行距几何\nisolates = CT21\nsource = cvx:kernel.cvx\nshape = g\n{pre}"
        "args = x:ptr y:ptr x_stride:i32\nstrides = x_stride:2\n"
        f"ref_args = rows={rows} cols={cols} stride=x_stride\n"
        f"layout = x {size} in\nlayout = pre 512 sentinel\nlayout = y {2 * rows * cols} out\n"
        "layout = post 512 sentinel\ninputs = seed=7 x=0..255\nreference = strided_gather\n"
        f"criterion = bitwise\nin_window_judge = yes\n{launches}sentinels = 0xA5\n"
    )


def evidence(text=None, src=POOL_BASE, table=True):
    """一份「板上全对」的证据加驱动会写的行距表（源缓冲 x 在 src）。"""
    desc = probe_desc.parse(text or geo_text())
    ev = probe_judge.synthesize(desc)
    if table:
        ev.files["strides.txt"] = probe_drive.strides_table(desc, src).encode("utf-8")
    return desc, ev


def run(desc, ev, require=REQUIRE, **options):
    return judge(desc, ev, require, **options)


def text_of(result) -> str:
    return "\n".join(result.lines) + "\n" + result.note


# ---- 跨 4 KB 的行数：行宽 128 B、行距 192 B 那个例子，与一个独立的写法对着算 ----


def pages_touched(start: int, width: int) -> int:
    """独立的写法：对齐到 64 B 的起点往后 width 字节，碰到几个 4 KB 页。"""
    first = start - start % 64
    return (first + width - 1) // 4096 - first // 4096 + 1


@pytest.mark.parametrize(
    ("src", "stride_bytes", "width", "rows", "expected"),
    [
        (0, 192, 128, 22, 1),  # 行宽 128 B、行距 192 B：第 21 行从 4032 起、到 4160，跨界
        (0, 128, 128, 22, 0),  # 紧凑：128 整除 4096，没有行跨界
        (0, 192, 128, 100, 2),  # 多跑几行：第 21 行（4032 起）与第 85 行（16320 起）各跨一次
        (0x1000, 192, 128, 22, 1),  # 起址在页边界上，同上
        (0x1040, 192, 128, 22, 0),  # 起址偏 64 B：要到第 42 行才跨，22 行里没有
        (0x1040, 192, 128, 50, 1),  # 同一个起址多跑几行，第 42 行（起点在页内 4032）跨界
        (0, 0, 128, 5, 0),  # 零行距：每行都在 0 处，不跨
        (4032, 0, 128, 5, 5),  # 零行距而这一行跨界：每一行都算
        (0, 4096, 128, 4, 0),  # 4 KB 整倍的行距：每行起点在页内的偏移相同
        (0, 192, 8192, 3, 3),  # 行比一页还宽：每行必跨
        (0x0FE0, 64, 64, 1, 0),  # 起点先对齐到 64 B（4032），加 64 恰好到边界，不算跨
    ],
)
def test_crossing_rows_follow_the_windows_rule(src, stride_bytes, width, rows, expected):
    got = probe_refs.crossing_rows(src, stride_bytes, width, rows)
    by_hand = sum(pages_touched(src + r * stride_bytes, width) > 1 for r in range(rows))
    assert got == by_hand == expected


# ---- 驱动写的表 ----


def test_the_driver_table_has_one_row_per_launch_with_the_stride_the_description_gave():
    desc = probe_desc.parse(geo_text())
    lines = [
        row for row in probe_drive.strides_table(desc, POOL_BASE).splitlines() if not row.startswith("#")
    ]
    assert len(lines) == len(STRIDES)
    first = lines[1].split()
    assert first[:2] == ["launch", "02"]
    assert dict(item.split("=") for item in first[2:]) == {
        "stride": "96",
        "stride_bytes": "192",
        "rows": "22",
        "cols": "64",
        "src": hex(POOL_BASE),
        "crossing": "1",
    }


# ---- 判卷：过 ----


def test_an_honest_table_over_a_geometry_with_a_crossing_group_passes_and_names_the_largest_stride():
    desc, ev = evidence()
    result = run(desc, ev)
    assert (result.code, result.cls) == (0, "ok"), text_of(result)
    assert "strides PASS" in text_of(result)
    assert "最大通过的行距 160 个元素（320 字节）" in text_of(result)
    assert "第 2 次发射" in text_of(result) and "跨 4 KB 的行数 1" in text_of(result)  # 跨界的那一组点名


def test_strides_is_a_named_item_only_when_it_is_required():
    desc, ev = evidence()
    result = run(desc, ev, ALL)
    assert "strides" not in text_of(result) and result.code == 0  # 不要求就不出现，别的探针的报告一个字不变
    assert probe_judge.parse_require("outputs,strides") == ("outputs", "strides")


# ---- 判卷：证据不合格（BLOCKED）----


def blocked(result, cls):
    assert (result.code, result.raw[1] if result.raw else result.cls) == (2, cls), text_of(result)
    assert "strides" in text_of(result)


def test_a_missing_table_is_incomplete_evidence():
    desc, ev = evidence(table=False)
    blocked(run(desc, ev), "evidence_incomplete")
    assert "strides.txt" in text_of(run(desc, ev))


def rewrite_table(ev, old: str, new: str) -> None:
    text = ev.files["strides.txt"].decode("utf-8")
    assert old in text, (old, text)
    ev.files["strides.txt"] = text.replace(old, new, 1).encode("utf-8")


TABLE_TAMPER = {
    "a stride the description did not give": (
        "stride=96 stride_bytes=192",
        "stride=97 stride_bytes=194",
        "行距",
    ),
    "stride_bytes is not twice the stride": ("stride_bytes=192", "stride_bytes=190", "stride_bytes"),
    "rows differ from the description": ("rows=22 cols=64 src", "rows=21 cols=64 src", "行数"),
    "cols differ from the description": ("cols=64 src", "cols=65 src", "行宽"),
    "crossing rows miscounted": ("crossing=1", "crossing=0", "跨界"),
    "source address not 64 B aligned": ("src=0xc0000000 crossing=1", "src=0xc0000020 crossing=1", "64"),
    "a launch row missing": ("launch 04", "launch 05", "第 4 行"),
    "garbage": ("launch 01", "lunch 01", "strides.txt"),
}


@pytest.mark.parametrize("name", list(TABLE_TAMPER))
def test_a_table_that_disagrees_with_the_description_or_with_itself_is_incomplete_evidence(name):
    old, new, said = TABLE_TAMPER[name]
    desc, ev = evidence()
    rewrite_table(ev, old, new)
    result = run(desc, ev)
    blocked(result, "evidence_incomplete")
    assert said in text_of(result), text_of(result)


def test_a_table_with_a_row_too_many_or_too_few_is_incomplete_evidence():
    desc, ev = evidence()
    text = ev.files["strides.txt"].decode("utf-8")
    ev.files["strides.txt"] = text.rstrip("\n").rsplit("\n", 1)[0].encode("utf-8")  # 少最后一行
    result = run(desc, ev)
    blocked(result, "evidence_incomplete")
    assert "3 行发射记录" in text_of(result) and "4 次发射" in text_of(result)
    desc, ev = evidence()
    extra = (
        ev.files["strides.txt"].decode("utf-8")
        + "launch 05 stride=0 stride_bytes=0 rows=22 cols=64 src=0xc0000000 crossing=0\n"
    )
    ev.files["strides.txt"] = extra.encode("utf-8")
    blocked(run(desc, ev), "evidence_incomplete")


def test_a_wrong_output_outranks_a_stride_table_that_cannot_be_judged():
    # 没有跨界的组（strides 自己判不了，BLOCKED），同时有一发数值不对：窗口要的是 FAIL numeric_mismatch
    desc, ev = evidence(geo_text(strides=[64, 128, 0], size=8192))
    flip(ev, "y.out.02", 0)
    result = run(desc, ev)
    assert (result.code, result.cls) == (1, "numeric_mismatch"), text_of(result)
    assert "strides：没过：precondition" in text_of(result)  # 但报告里照样写明 strides 也没过


def test_a_geometry_where_no_launch_crosses_a_4_kib_boundary_cannot_make_the_crossing_group_valid():
    # 行宽 128 B、行距 128 B 与 256 B（都整除 4096）：没有任何一行跨界
    desc, ev = evidence(geo_text(strides=[64, 128, 0], size=8192))
    blocked(run(desc, ev), "precondition")
    assert "跨 4 KB" in text_of(run(desc, ev))


def test_a_compact_or_zero_stride_launch_that_happens_to_cross_does_not_count_as_the_crossing_group():
    # 源缓冲起址在 4032：紧凑的一发第 0 行就跨界，零行距同样。但它们不算跨 4 KB 的行距组
    # （行距不是「非紧凑的正数」）
    desc, ev = evidence(geo_text(strides=[64, 0], size=8192), src=POOL_BASE + 4032)
    result = run(desc, ev)
    blocked(result, "precondition")


def test_a_stride_that_is_not_a_multiple_of_64_bytes_is_the_torn_case_and_does_not_belong_in_the_window():
    desc, ev = evidence(geo_text(strides=[64, 33, 96]))
    blocked(run(desc, ev), "precondition")
    assert "64" in text_of(run(desc, ev))


def test_a_probe_without_runtime_strides_cannot_be_asked_for_the_item():
    text = geo_text().replace("strides = x_stride:2\n", "")
    desc, ev = evidence(text, table=False)
    blocked(run(desc, ev), "precondition")


# ---- 判卷：数值与最大通过行距 ----


def test_a_wrong_output_is_a_numeric_failure_and_the_report_names_the_first_failing_stride_and_its_form():
    desc, ev = evidence()
    flip(ev, "y.out.03", 0)  # 第三发（行距 160）第一个字节错
    result = run(desc, ev)
    assert (result.code, result.cls) == (1, "numeric_mismatch"), text_of(result)  # 数值不对压过别的
    text = text_of(result)
    assert "最大通过的行距 96 个元素（192 字节）" in text  # 第三发不对了，最大通过的退到第二发
    assert "第一个不对的行距 160 个元素（320 字节）" in text and "第 3 次发射" in text
    assert "第 0 行" in text and "字节偏移 0" in text


def failing_form(mutate) -> str:
    desc, ev = evidence()
    data = bytearray(ev.files["y.out.03"])
    mutate(desc, ev, data)
    ev.files["y.out.03"] = bytes(data)
    text = text_of(run(desc, ev))
    return re.search(r"形态：([^\n]*)", text).group(1)


def test_the_form_of_the_first_failure_is_classified_so_the_window_record_can_say_what_it_saw():
    width = 2 * COLS

    def old_value(desc, ev, data):  # 这一行还是发射前上传的内容（没写）
        row = 5
        data[row * width : (row + 1) * width] = ev.files["y.in"][row * width : (row + 1) * width]

    def zeros(desc, ev, data):  # 读到 0：丢字节
        data[7 * width : 8 * width] = bytes(width)

    def other_source_row(desc, ev, data):  # 取成了源里别的位置（行距错位、回绕或别名）
        src = ev.files["x.in"]
        data[3 * width : 4 * width] = src[1280 : 1280 + width]

    def noise(desc, ev, data):
        data[2 * width : 3 * width] = bytes((i * 37 + 11) & 0xFF for i in range(width))

    assert failing_form(old_value).startswith("旧值")  # 「其他」的说明里也提到旧值：只认开头的类别
    assert failing_form(zeros).startswith("零")
    other = failing_form(other_source_row)
    assert other.startswith("源缓冲偏移 1280 处") and "本该取偏移 960" in other  # 第 3 行、行距 320 字节
    assert failing_form(noise).startswith("其他")


def test_every_wrong_launch_means_there_is_no_largest_passing_stride_and_the_report_says_so():
    desc, ev = evidence()
    for k in range(1, len(STRIDES) + 1):
        flip(ev, f"y.out.{k:02}", 0)
    text = text_of(run(desc, ev))
    assert "没有一发通过" in text


def test_the_cli_prints_the_largest_passing_stride_in_the_report(tmp_path):
    desc, ev = evidence()
    geometry = tmp_path / "_geo"
    geometry.mkdir()
    (geometry / "probe.txt").write_text(geo_text(), encoding="utf-8")
    (geometry / "kernel.cvx").write_text("// 测试用，不编译\n", encoding="utf-8")
    directory = write_evidence(ev, tmp_path / "evidence")
    command = [sys.executable, "-I", str(probe_judge.__file__), str(geometry), str(directory)]
    done = subprocess.run(
        [*command, "--backend", "dort", "--require", ",".join(REQUIRE)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert verdict(done)[:2] == ("PASS", "ok") and "最大通过的行距 160" in done.stdout, done.stdout
    refused = subprocess.run(
        [*command, "--require", "strides,bogus"], capture_output=True, text=True, check=False
    )
    assert refused.returncode == 2 and "bogus" in refused.stdout


# ---- 只判完整证据 ----


def test_partial_evidence_does_not_pretend_to_judge_the_stride_table():
    desc, ev = evidence()
    for name in [n for n in ev.files if n.endswith(".out.04")]:
        del ev.files[name]
    result = run(desc, ev, partial=True)
    assert result.code == 2 and "必过项被跳过：strides" in text_of(result), text_of(result)


def test_the_right_and_wrong_words_still_describe_each_launch_as_before():
    desc, ev = evidence()
    flip(ev, "y.out.02", 0)
    assert run(desc, ev).per_launch == (RIGHT, WRONG, RIGHT, RIGHT)
