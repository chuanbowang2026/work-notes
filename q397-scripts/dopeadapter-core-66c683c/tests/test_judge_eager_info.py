"""步骤 ① 的小判卷：读 probe info 的原样 stdout，核状态、芯粒数、产品号、版本字、整板 DRAM。

tools/judge_eager_info.py。

样本 `tests/data/probe-info-first-window/stdout.txt` 是第一次上板窗口在板上跑出来的 `probe info` 原样输出
（真板输出，只把作业日志目录里的用户名与路径换成了占位）；别的用例都是在它上面改一处。

**样本一律按字节读**：真板输出里有一个设备库自己打的 `\r`（`get_dev_info` 的第一条分隔线，行尾 `\r\n`），
用文本模式读（`read_text`）会把它悄悄换成 `\n`，判卷就从没见过真板输出的原样字节，第一次上板才被它拦住。
`tests/data/probe-info-*` 下的真板输出（第一次上板窗口、一期 kabi 上板窗口、
另一次真板整模型运行）都原样保留这一个 `\r`，`test_the_real_samples_keep_the_vendors_lone_cr` 钉住。
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
sys.path.append(str(TOOLS))

import judge_eager_info as info  # noqa: E402
from usage_support import usage_argv, usage_commands  # noqa: E402

DATA = ROOT / "tests" / "data"
SAMPLE = (
    (DATA / "probe-info-first-window" / "stdout.txt").read_bytes().decode("utf-8")
)  # 按字节读：别让 \r\n 被换成 \n
REAL_OUTPUTS = {
    "first-window": DATA / "probe-info-first-window" / "stdout.txt",  # 第一次上板窗口：probe info
    "kabi-window": DATA / "probe-info-kabi-window" / "stdout.txt",  # 一期 kabi 上板窗口第 ① 步：probe info
    # 另一次真板整模型运行：decode 的输出里同一段设备自检
    "model-run-1": DATA / "probe-info-model-run" / "e1-orig-run2.stdout.txt",
    "model-run-2": DATA / "probe-info-model-run" / "e9-final-gate.stdout.txt",
}
BANNER = "=" * 48  # 设备库打的分隔线（get_dev_info 的第一条）
VERDICT = re.compile(r"# 判定：(PASS|FAIL|BLOCKED)（([A-Za-z0-9_+]+)(?: (.*))?），退出码 ([0-9]+)")
ALL = ",".join(info.ITEMS)
WORD_LINE = "DeviceRT 版本字 = 0x03010101（rt 3.1 / ABI 1.1，已知版本）"


def run(tmp_path: Path, capsys, text: str = SAMPLE, *args: str, require: str = ALL, log: str | None = None):
    stdout = tmp_path / "m16-s1-info.stdout"
    stdout.write_bytes(text.encode("utf-8"))
    argv = [str(stdout), "--require", require, *args]
    if log is not None:
        (tmp_path / "m16-s1-info.stderr").write_text(log, encoding="utf-8")
        argv += ["--log", str(tmp_path / "m16-s1-info.stderr")]
    code = info.main(argv)
    out = capsys.readouterr().out
    last = out.rstrip("\n").split("\n")[-1]
    match = VERDICT.fullmatch(last)
    assert match and int(match[4]) == code, out
    return code, match[2], match[3] or "", out


def no_cr() -> str:
    """真板样本去掉设备库那一个 \\r（再往里加别处的 \\r，造各种「被改过」的样子）。"""
    return SAMPLE.replace("\r", "")


CRLF_EVERYWHERE = no_cr().replace("\n", "\r\n")  # 终端把每一行都改成 CRLF 的样子


def edit(old: str, new: str, text: str = SAMPLE) -> str:
    assert old in text, old
    return text.replace(old, new, 1)


def test_the_real_w0_output_passes_and_records_the_version_word(tmp_path, capsys):
    code, cls, note, out = run(tmp_path, capsys, SAMPLE, log="")
    assert (code, cls) == (0, "ok"), out
    assert "drt=0x03010101" in note and "DRAM=65536MB" in note and "chip_num=2" in note
    assert "rt 3.1 / ABI 1.1" in out  # 读到的版本字连解码一起进报告
    assert "每芯粒 32768 MB（整板 ÷ 芯粒数，推算，不是读数）" in out


def test_the_2_1_firmware_word_is_known_and_is_recorded_as_read(tmp_path, capsys):
    text = edit(WORD_LINE, "DeviceRT 版本字 = 0x02010100（rt 2.1 / ABI 1.0，已知版本）")
    code, cls, note, out = run(tmp_path, capsys, text, log="")
    assert (code, cls) == (0, "ok"), out
    assert "drt=0x02010100" in note and "rt 2.1 / ABI 1.0" in out


@pytest.mark.parametrize(
    ("line", "needle"),
    [
        ("DeviceRT 版本字 = 0x04000000（rt 4.0 / ABI 0.0，不在已知集合里）", "0x04000000"),
        ("DeviceRT 版本字 = 读不到", "读不到"),
    ],
)
def test_an_unknown_or_unreadable_word_blocks_unless_explicitly_allowed(tmp_path, capsys, line, needle):
    text = edit(WORD_LINE, line)
    code, cls, note, _ = run(tmp_path, capsys, text, log="")
    assert (code, cls) == (2, "env_blocked") and needle in note
    code, cls, note, _ = run(tmp_path, capsys, text, "--allow-unknown-drt", log="")
    assert (code, cls) == (0, "ok") and "放行了" in note and "先报负责人" in note  # 放行写进判定行


@pytest.mark.parametrize(
    ("old", "new", "expected", "needle"),
    [
        ("status = Success", "status = NoDevice", (2, "hardware_lifecycle_failure"), "NoDevice"),
        ("chip_num = 2", "chip_num = 1", (2, "env_blocked"), "chip_num 是 1"),
        ("Deivce Name: KS01", "Deivce Name: KS02", (2, "env_blocked"), "KS02"),
        ("DRAM Size: 65536 MB", "DRAM Size: 32768 MB", (2, "env_blocked"), "32768"),
        ("# dort commit id: 0.2.2；日志级别（open 之前）=Info", "# 其它", (1, "backend_mismatch"), "dort"),
    ],
    ids=["status", "chips", "product", "dram", "not dort"],
)
def test_each_board_fact_that_does_not_match_stops_the_gate(tmp_path, capsys, old, new, expected, needle):
    code, cls, note, _ = run(tmp_path, capsys, edit(old, new), log="")
    assert (code, cls) == expected and needle in note


def test_both_spellings_of_the_product_name_are_read(tmp_path, capsys):
    code, cls, _, out = run(tmp_path, capsys, edit("Deivce Name", "Device Name"), log="")
    assert (code, cls) == (0, "ok"), out


def test_the_probes_own_non_pass_verdict_is_carried_out_and_a_missing_verdict_is_a_script_error(
    tmp_path, capsys
):
    blocked = edit("# 判定：PASS（ok），退出码 0", "# 判定：BLOCKED（env_blocked 板锁忙），退出码 2")
    code, cls, note, _ = run(tmp_path, capsys, blocked, log="")
    assert (code, cls) == (2, "env_blocked") and "板锁忙" in note
    code, cls, note, _ = run(tmp_path, capsys, SAMPLE.replace("# 判定：PASS（ok），退出码 0\n", ""), log="")
    assert (code, cls) == (2, "script_error") and "没有判定行" in note


def test_damaged_evidence_is_incomplete_not_a_guess(tmp_path, capsys):
    for text in (
        SAMPLE.replace("chip_num = 2\n", ""),
        SAMPLE.replace("chip_num = 2\n", "chip_num = 2\nchip_num = 2\n"),
        SAMPLE.replace("chip_num = 2", "chip_num = two"),
        CRLF_EVERYWHERE,
    ):
        code, cls, _, out = run(tmp_path, capsys, text, log="")
        assert (code, cls) == (2, "evidence_incomplete"), out


def test_the_real_samples_keep_the_vendors_lone_cr():
    """真板输出的原样字节：每份都恰有一个 \\r，在设备库打的第一条分隔线的行尾；别被换行转换悄悄抹掉。"""
    for name, path in REAL_OUTPUTS.items():
        raw = path.read_bytes()
        assert raw.count(b"\r") == 1, name
        assert (BANNER + "\r\n").encode() in raw, name
    assert SAMPLE.count("\r") == 1 and (BANNER + "\r\n") in SAMPLE


@pytest.mark.parametrize("name", list(REAL_OUTPUTS))
def test_every_real_board_output_passes_byte_for_byte(tmp_path, capsys, name):
    """真板的原样输出（含设备库那一个 \\r）判 PASS；参数与窗口计划里 ① 的判卷一样。"""
    text = REAL_OUTPUTS[name].read_bytes().decode("utf-8")
    plan_args = ("--expect-chips", "2", "--expect-dram-mb", "65536")  # 芯粒数 2、整板 DRAM 65536 MB
    code, cls, note, out = run(tmp_path, capsys, text, *plan_args, log="")
    assert (code, cls) == (0, "ok"), out
    assert "chip_num=2" in note and "DRAM=65536MB" in note and "drt=0x03010101" in note


def test_a_cr_on_every_line_is_still_a_modified_evidence(tmp_path, capsys):
    assert CRLF_EVERYWHERE.count("\r") > 20  # 造得对：每一行都带 CR（含那条分隔线）
    code, cls, note, out = run(tmp_path, capsys, CRLF_EVERYWHERE, log="")
    assert (code, cls) == (2, "evidence_incomplete"), out
    assert "\\r" in note and "设备库" in note


@pytest.mark.parametrize(
    ("label", "build"),
    [
        (
            "一个 \\r 在别的行（分隔线上没有）",
            lambda: no_cr().replace("status = Success\n", "status = Success\r\n"),
        ),
        ("分隔线上的 \\r 之外，别的行还有一个", lambda: edit("status = Success\n", "status = Success\r\n")),
        ("两条分隔线都带 \\r", lambda: SAMPLE.replace(BANNER + "\n", BANNER + "\r\n")),
        ("分隔线那一行不止等号", lambda: SAMPLE.replace(BANNER + "\r\n", BANNER + " \r\n")),
        ("等号行前面还有别的字符", lambda: SAMPLE.replace(BANNER + "\r\n", "x" + BANNER + "\r\n")),
        (
            "\\r 在行中间、后面不是 \\n",
            lambda: SAMPLE.replace(BANNER + "\r\n", BANNER[:24] + "\r" + BANNER[24:] + "\n"),
        ),
        ("分隔线行尾是 \\r\\r\\n", lambda: SAMPLE.replace(BANNER + "\r\n", BANNER + "\r\r\n")),
        (
            "空行带 \\r（一个等号也没有）",
            lambda: no_cr().replace("get_dev_info =\n\n", "get_dev_info =\n\r\n"),
        ),
    ],
)
def test_only_the_vendors_banner_line_may_carry_a_cr(tmp_path, capsys, label, build):
    text = build()
    assert text != SAMPLE, label
    code, cls, note, out = run(tmp_path, capsys, text, log="")
    assert (code, cls) == (2, "evidence_incomplete"), (label, out)
    assert "\\r" in note, label


def test_no_cr_at_all_is_fine_too(tmp_path, capsys):
    """别的地方（比如证据被拷来拷去只剩 \\n）读出来的没有 \\r：照判，不要求一定有。"""
    code, cls, _, out = run(tmp_path, capsys, SAMPLE.replace("\r", ""), log="")
    assert (code, cls) == (0, "ok"), out


# dort（钉的 hl/m16-dort，`device_pcie.rs` 的 `drain_stale_end_queue`）打开设备时
# 每丢弃一条残留打一行，原文如下（板上从没出现过这条告警，所以这里不是抓下来的输出，
# 是照源码原文造的；行首的日志前缀判卷不看，按子串认）：
REAL_STALE_LINE = "端队列里有上一个进程留下的完成条目 (lo={lo:#x}, hi={hi:#x}) —— 丢弃。"
REAL_256_LINE = "端队列清了 256 条还在报非空 —— 这块板的队列状态不对，⛔ 别接着用，先复位。"
REAL_STRAY_LINE = (
    "端队列条目归不了位：Stray {{ job: 7 }}（上一个进程留下的、已放弃的作业迟到、或复位做完的回报）"
)


def test_the_stale_entries_dort_logs_one_line_each_are_counted(tmp_path, capsys):
    """真 dort 每丢弃一条打一行、行里没有「清了 N 条」：丢几条就是几行（按行数记）。"""
    lines = "".join(f"[WARN] {REAL_STALE_LINE.format(lo=0x1D0000 + i, hi=i)}\n" for i in range(3))
    code, cls, _, out = run(tmp_path, capsys, SAMPLE, log=lines)
    assert (code, cls) == (0, "ok"), out
    assert "丢弃 3 条" in out and "条数读不出" not in out


def test_a_stray_entry_line_is_reported_but_is_not_a_dropped_entry(tmp_path, capsys):
    log = REAL_STRAY_LINE.format() + "\n" + REAL_STALE_LINE.format(lo=1, hi=2) + "\n"
    code, cls, _, out = run(tmp_path, capsys, SAMPLE, log=log)
    assert (code, cls) == (0, "ok"), out
    assert "丢弃 1 条" in out and "归不了位" in out  # 归不了位的那一行记进报告，但不算丢弃的条数


def test_only_stray_entries_leave_the_dropped_count_unreadable(tmp_path, capsys):
    code, cls, _, out = run(tmp_path, capsys, SAMPLE, log=REAL_STRAY_LINE.format() + "\n")
    assert (code, cls) == (0, "ok"), out
    assert "条数读不出" in out


def test_the_256_error_line_dort_really_prints_stops_the_gate_and_the_stale_lines_before_it_are_counted(
    tmp_path, capsys
):
    log = "".join(REAL_STALE_LINE.format(lo=i, hi=i) + "\n" for i in range(256)) + REAL_256_LINE + "\n"
    code, cls, note, out = run(tmp_path, capsys, SAMPLE, log=log)
    assert (code, cls) == (2, "hardware_lifecycle_failure"), out
    assert "保现场" in note and "丢弃 256 条" in out  # 256 行残留各算一条；那句 256 条的错误本身不再算一遍


def test_the_queue_alerts_in_the_log(tmp_path, capsys):
    stale = "WARN 端队列里有上一个进程留下的完成条目：清了 3 条\n"
    code, cls, _, out = run(tmp_path, capsys, SAMPLE, log=stale)
    assert (code, cls) == (0, "ok") and "丢弃 3 条" in out  # 普通告警：记 C5，不判
    code, cls, note, _ = run(tmp_path, capsys, SAMPLE, log="ERROR 端队列清了 256 条还在报非空 —— 先复位\n")
    assert (code, cls) == (2, "hardware_lifecycle_failure") and "保现场" in note
    code, cls, _, _ = run(tmp_path, capsys, SAMPLE)  # 要 queue 却没给 --log：必过项被跳过，不是 PASS
    assert (code, cls) == (2, "evidence_incomplete")


def test_the_require_list_is_mandatory_and_complete(tmp_path, capsys):
    for require in ("", "backend", ALL + ",nonsense"):
        code, cls, _, _ = run(tmp_path, capsys, SAMPLE, require=require, log="")
        assert (code, cls) == (2, "precondition"), require


def test_the_script_runs_alone_under_python_dash_I_and_never_writes_the_evidence(tmp_path):
    copy = tmp_path / "tools"
    copy.mkdir()
    for name in ("judge_eager_info.py", "judge_eager_common.py", "drt_words.py", "kabi_journal.py"):
        shutil.copy(TOOLS / name, copy / name)
    (copy / "argparse.py").write_text("raise SystemExit(99)\n", encoding="utf-8")  # 抢标准库位置的同名文件
    stdout = tmp_path / "info.stdout"
    stdout.write_bytes(SAMPLE.encode("utf-8"))
    before = (stdout.read_bytes(), stdout.stat().st_mtime_ns)
    result = subprocess.run(
        [sys.executable, "-I", str(copy / "judge_eager_info.py"), str(stdout), "--require", ALL],
        capture_output=True,
        text=True,
        check=False,
        cwd=tmp_path,
    )
    assert result.returncode == 2  # 没给 --log：queue 项被跳过
    assert result.stdout.rstrip("\n").split("\n")[-1].startswith("# 判定：BLOCKED（evidence_incomplete")
    assert (stdout.read_bytes(), stdout.stat().st_mtime_ns) == before


def test_the_usage_line_in_the_module_doc_runs_as_written(tmp_path):
    """窗口计划会照抄这一行：判卷命令按文档原样写，判决不能是 BLOCKED precondition（用法错）。"""
    copy = tmp_path / "carried"
    copy.mkdir()
    for name in ("judge_eager_info.py", "judge_eager_common.py", "drt_words.py", "kabi_journal.py"):
        shutil.copy(TOOLS / name, copy / name)
    stdout, log = tmp_path / "m16-s1-info.stdout", tmp_path / "m16-s1-info.stderr"
    stdout.write_bytes(SAMPLE.encode("utf-8"))
    log.write_text("", encoding="utf-8")
    (command,) = usage_commands(info.__doc__)
    fill = {"<probe info 的原样 stdout 文件>": stdout, "项名,项名,…": ALL, "<同一次运行的 stderr 文件>": log}
    argv = usage_argv(
        command,
        fill,
        keep={"[--log <同一次运行的 stderr 文件>]": "--log <同一次运行的 stderr 文件>"},
        script=copy / "judge_eager_info.py",
    )
    ran = subprocess.run(argv, capture_output=True, text=True, check=False, cwd=tmp_path)
    last = ran.stdout.rstrip("\n").split("\n")[-1]
    match = VERDICT.fullmatch(last)
    assert match and (match[1], match[2]) == ("PASS", "ok") and ran.returncode == 0, ran.stdout + ran.stderr
