"""`tools/judge_eager_common.py` 单文件日志格式（`journal.bin`）读取器的专门测试。

尾部撕裂、校验不对、序号跳号、卡住的发射（有「开始」没「结束」），逐次落盘与成组落盘（文件头之后多一条「会话」
记录）两种文件都要读对；逐作业批量发射的「批开始」「批结束」展开成每个作业一次发射——与 Rust 那一侧的独立解码器
（`crates/eager/tests/support/mod.rs`）覆盖同一组场景，两边各自独立实现、互相印证不是抄同一份代码兑出同样
的假阳性；与真实设备层写出来的文件的往返见 `tests/rt/test_judge_eager_real_journal.py`。这里手写的编码器
只服务这几条测试，不是判卷用的——判卷用的读取器就是要测的对象，不能既当裁判又当运动员。
"""

from __future__ import annotations

import struct
import sys
import zlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "tools"))

import judge_eager_common as common  # noqa: E402

_HEADER = struct.Struct("<BQI")  # 种类（u8）、序号（u64）、负载长度（u32）


def _frame(kind: int, seq: int, payload: bytes) -> bytes:
    header = _HEADER.pack(kind, seq, len(payload))
    crc = zlib.crc32(header + payload) & 0xFFFFFFFF
    return header + payload + struct.pack("<I", crc)


def _begin(seq: int, abi_text: str = "dope_abi 2\n", in_text: str = "seq 1\nkernel add\n") -> bytes:
    abi_bytes = abi_text.encode("utf-8")
    payload = struct.pack("<I", len(abi_bytes)) + abi_bytes + in_text.encode("utf-8")
    return _frame(1, seq, payload)


def _end(seq: int, out_text: str = "seq 1\nkernel add\nresult ok\njobs_done 1\n") -> bytes:
    return _frame(2, seq, out_text.encode("utf-8"))


# 两种落盘模式的文件开头：逐次落盘只有文件头；成组落盘的文件头之后跟一条「会话」记录（种类 7，序号 0）。
MODES = ("each", "group")


def _file_header(mode: str = "each") -> bytes:
    head = b"DAJF" + struct.pack("<I", 1)
    return head + (_frame(7, 0, b"sync group\nsync_ms 50\n") if mode == "group" else b"")


def _blob(data: bytes) -> bytes:
    return struct.pack("<I", len(data)) + data


def _jobs_begin(seq: int, ins: list[str], abi_text: str = "dope_abi 2\n") -> bytes:
    payload = (
        _blob(abi_text.encode()) + struct.pack("<I", len(ins)) + b"".join(_blob(x.encode()) for x in ins)
    )
    return _frame(5, seq, payload)


def _jobs_end(seq: int, outs: list[str], summary: str = "result ok\n") -> bytes:
    payload = (
        struct.pack("<I", len(outs)) + _blob(summary.encode()) + b"".join(_blob(x.encode()) for x in outs)
    )
    return _frame(6, seq, payload)


def _write(tmp_path: Path, data: bytes) -> Path:
    out = tmp_path / "ev"
    out.mkdir()
    (out / common.JOURNAL_FILE_NAME).write_bytes(data)
    return out


@pytest.mark.parametrize("mode", MODES)
def test_a_clean_file_with_one_complete_launch_has_no_problems(tmp_path, mode):
    out = _write(tmp_path, _file_header(mode) + _begin(1) + _end(1))
    launches, problems = common.read_journal(out)
    assert not problems, problems
    assert len(launches) == 1
    assert (launches[0].seq, launches[0].result) == (1, "ok")


@pytest.mark.parametrize("mode", MODES)
def test_a_begin_with_no_matching_end_reads_as_a_stuck_launch_not_a_problem(tmp_path, mode):
    out = _write(tmp_path, _file_header(mode) + _begin(1))
    launches, problems = common.read_journal(out)
    assert not problems, problems
    assert len(launches) == 1
    assert (launches[0].seq, launches[0].result) == (1, None)


@pytest.mark.parametrize("mode", MODES)
def test_a_torn_tail_is_recognized_and_the_complete_launch_before_it_is_still_trusted(tmp_path, mode):
    complete = _file_header(mode) + _begin(1) + _end(1)
    torn = _begin(2)[:20]  # 只写出一部分，没写全（哪怕头部的 13 字节本身是齐的）
    out = _write(tmp_path, complete + torn)
    launches, problems = common.read_journal(out)
    assert len(launches) == 1 and launches[0].seq == 1
    assert any("撕裂" in problem for problem in problems), problems


@pytest.mark.parametrize("mode", MODES)
def test_a_bad_checksum_is_rejected_as_corruption_even_though_the_framing_looks_intact(tmp_path, mode):
    data = bytearray(_file_header(mode) + _begin(1) + _end(1))
    data[len(_file_header(mode)) + 13] ^= 0xFF  # 翻第一条发射记录负载里的一个字节：帧的长度没变，只有内容变了
    out = _write(tmp_path, bytes(data))
    launches, problems = common.read_journal(out)
    assert launches == []
    assert any("校验不对" in problem for problem in problems), problems


@pytest.mark.parametrize("mode", MODES)
def test_a_skipped_sequence_number_is_rejected_but_does_not_hide_the_launch_before_it(tmp_path, mode):
    out = _write(tmp_path, _file_header(mode) + _begin(1) + _end(1) + _begin(3))
    launches, problems = common.read_journal(out)
    assert [launch.seq for launch in launches] == [1, 3]
    assert launches[1].result is None  # 跳号这条自己没给结束记录，按卡住读
    assert any("序号不连续" in problem for problem in problems), problems


@pytest.mark.parametrize("mode", MODES)
def test_a_replay_aggregate_frame_is_skipped_and_does_not_disturb_the_launch_sequence(tmp_path, mode):
    # kind 3、4（KIND_REPLAY_BEGIN/END）走自己独立的一路序号，这个函数只读单次发射：
    # 夹在两条真实发射之间也该被原样跳过，不计入 expected_seq、不记成问题、不记成发射。
    replay_begin = _frame(3, 1, b"entries 2\njobs 2\n")
    replay_end = _frame(4, 1, b"result ok\nentries_done 2\njobs_done 2\n")
    out = _write(
        tmp_path,
        _file_header(mode) + _begin(1) + _end(1) + replay_begin + replay_end + _begin(2) + _end(2),
    )
    launches, problems = common.read_journal(out)
    assert not problems, problems
    assert [launch.seq for launch in launches] == [1, 2]


@pytest.mark.parametrize("mode", MODES)
def test_an_end_record_with_no_matching_begin_is_rejected(tmp_path, mode):
    out = _write(tmp_path, _file_header(mode) + _end(1))
    launches, problems = common.read_journal(out)
    assert launches == []
    assert any("没有对应的开始记录" in problem for problem in problems), problems


@pytest.mark.parametrize("mode", MODES)
def test_an_unknown_frame_kind_is_rejected(tmp_path, mode):
    out = _write(tmp_path, _file_header(mode) + _frame(99, 1, b""))
    launches, problems = common.read_journal(out)
    assert launches == []
    assert any("认不出的记录种类" in problem for problem in problems), problems


def test_a_file_shorter_than_the_header_is_rejected(tmp_path):
    out = _write(tmp_path, b"DA")
    launches, problems = common.read_journal(out)
    assert launches == [] and problems


@pytest.mark.parametrize("mode", MODES)
def test_the_journal_mode_is_read_from_the_session_record(tmp_path, mode):
    """抓：认不出成组落盘（判卷会把成组落盘的证据当逐次落盘收），或逐次落盘的文件被认成成组落盘。"""
    out = _write(tmp_path, _file_header(mode) + _begin(1) + _end(1))
    assert common.read_journal_mode(out) == (("group", 50) if mode == "group" else ("each", None))
    launches, problems = common.read_journal(out)
    assert not problems and [launch.seq for launch in launches] == [1], problems


def test_a_session_record_anywhere_but_first_is_rejected_and_a_broken_one_is_not_taken_for_each(tmp_path):
    late = _write(tmp_path, _file_header() + _begin(1) + _end(1) + _frame(7, 0, b"sync group\nsync_ms 50\n"))
    assert any("认不出的记录种类 7" in problem for problem in common.read_journal(late)[1])
    broken = bytearray(_file_header("group") + _begin(1))
    broken[8 + 13] ^= 0xFF  # 「会话」记录的负载坏了一个字节
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / common.JOURNAL_FILE_NAME).write_bytes(bytes(broken))
    assert common.read_journal_mode(tmp_path / "broken") == ("group?", None)


@pytest.mark.parametrize("mode", MODES)
def test_a_batch_expands_into_one_launch_per_job_with_consecutive_seqs(tmp_path, mode):
    """抓：批没有展开成每个作业一次发射、序号不与前后的单次发射连成一串、各作业的输入与结局配错。"""
    ins = [f"seq {k}\nkernel add\narg 3 i32 n {k * 100}\n" for k in (2, 3, 4)]
    outs = [f"seq {k}\nkernel add\nresult ok\njobs_done 1\n" for k in (2, 3, 4)]
    data = (
        _file_header(mode)
        + _begin(1)
        + _end(1)
        + _jobs_begin(2, ins)
        + _jobs_end(2, outs)
        + _begin(5)
        + _end(5)
    )
    out = _write(tmp_path, data)
    launches, problems = common.read_journal(out)
    assert not problems, problems
    assert [launch.seq for launch in launches] == [1, 2, 3, 4, 5]
    assert [launch.field("arg") for launch in launches[1:4]] == ["3 i32 n 200", "3 i32 n 300", "3 i32 n 400"]
    assert all(launch.result == "ok" for launch in launches)
    assert common.read_batch_summaries(out) == [{"result": "ok"}]


@pytest.mark.parametrize("mode", MODES)
def test_a_batch_with_no_end_reads_as_every_job_stuck_and_a_mismatched_end_is_a_problem(tmp_path, mode):
    ins = ["seq 1\nkernel add\n", "seq 2\nkernel add\n"]
    stuck = _write(tmp_path, _file_header(mode) + _jobs_begin(1, ins))
    launches, problems = common.read_journal(stuck)
    assert not problems and [(launch.seq, launch.result) for launch in launches] == [(1, None), (2, None)]
    (tmp_path / "short").mkdir()
    short = _file_header(mode) + _jobs_begin(1, ins) + _jobs_end(1, ["seq 1\nresult ok\n"])
    (tmp_path / "short" / common.JOURNAL_FILE_NAME).write_bytes(short)
    launches, problems = common.read_journal(tmp_path / "short")
    assert any("对不上" in problem for problem in problems), problems
    assert [launch.result for launch in launches] == [None, None], "配不上的批按卡住读，不拿错的结局"
