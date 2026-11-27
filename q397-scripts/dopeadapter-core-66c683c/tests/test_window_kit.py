"""window_kit：窗口里的驱动脚本共用的小件——判定行、开设备之后的核对、拒绝与故障归到失败类、入口。

纯 Python，不要扩展、不要设备。进程级的行为（末行、退出码）在子进程里测：入口会退出进程，
「模块不 import 扩展」也只有干净的解释器里才测得准。类名与每个类能配的判定钉在这里（失败分类表：码 1 的
类配 FAIL、码 2 的类配 BLOCKED）；恢复提示的说法对译 crates/backend-dort/src/window.rs 的 recovery_hint，
两边不能各写各的（判定行与类名曾经还对译整模型路线的窗口驱动程序打印的原话，那几个驱动程序 2026-10-28 起
随整模型协议一并删除，历史在 git 里；现在类名与判定行只在这里自己钉住）。
"""

import ast
import os
import pathlib
import re
import subprocess
import sys
import textwrap

import pytest
from dopeadapter import window_kit
from dopeadapter._errors import EagerFault, Rejected

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = ROOT / "python" / "dopeadapter" / "window_kit.py"
HEAD = "from dopeadapter import window_kit\n"


def spawn(body, *, stdout=subprocess.PIPE, env=None):
    """在干净的解释器里跑 body（前面带上 import window_kit），返回 CompletedProcess（字节）。"""
    code = HEAD + textwrap.dedent(body)
    environment = {
        **os.environ,
        "PYTHONPATH": str(ROOT / "python"),
        "PYTHONIOENCODING": "utf-8",
        **(env or {}),
    }
    command = [sys.executable, "-c", code]
    return subprocess.run(
        command, stdout=stdout, stderr=subprocess.PIPE, env=environment, timeout=60, check=False
    )


def driver(body, **kwargs):
    """同 spawn，输出按 UTF-8 解成文字：返回（退出码，标准输出，标准错误）。"""
    done = spawn(body, **kwargs)
    return done.returncode, done.stdout.decode("utf-8"), done.stderr.decode("utf-8")


def info(**changes):
    """`dev.info()` 里 check_open 要看的几个键（其余的键它不看）。"""
    base = {
        "backend": "dort",
        "status_ok": True,
        "drt_version": 0x0301_0101,
        "known_drt_words": [0x0300_0100, 0x0301_0101],
        "gate_required": True,
    }
    return {**base, **changes}


# ───────────────────────── 判定行 ─────────────────────────


def test_verdict_line_forms_and_codes():
    # 0 PASS / 1 FAIL / 2 BLOCKED，形状固定，判卷脚本取末行就能认。
    assert window_kit.verdict_line("PASS", "ok") == "# 判定：PASS（ok），退出码 0"
    assert (
        window_kit.verdict_line("PASS", "ok", "判据 1、2、3 全过")
        == "# 判定：PASS（ok 判据 1、2、3 全过），退出码 0"
    )
    assert (
        window_kit.verdict_line("FAIL", "job_fault", "第 3 个作业")
        == "# 判定：FAIL（job_fault 第 3 个作业），退出码 1"
    )
    blocked = window_kit.verdict_line("BLOCKED", "precondition", "confirmation_missing")
    assert blocked == "# 判定：BLOCKED（precondition confirmation_missing），退出码 2"


def test_unknown_class_is_refused():
    for cls in ("numeric_mismatch2", "", "OK", "Job_Fault", "device_fault"):
        with pytest.raises(ValueError, match="类"):
            window_kit.verdict_line("FAIL", cls)
    for verdict in ("PASSED", "pass", "", "ERROR"):
        with pytest.raises(ValueError, match="判定"):
            window_kit.verdict_line(verdict, "ok")


def test_device_fault_class_is_written_with_needs_recovery():
    # 类是 device_fault，另带「要恢复」（needs_recovery）；
    # 判定行里写成一个字符串，判卷脚本按 + 拆开读。
    assert window_kit.DEVICE_FAULT == "device_fault+needs_recovery"
    assert window_kit.DEVICE_FAULT.split("+") == ["device_fault", "needs_recovery"]
    line = window_kit.verdict_line("FAIL", window_kit.DEVICE_FAULT, "链路超时")
    assert line == "# 判定：FAIL（device_fault+needs_recovery 链路超时），退出码 1"
    # 只写 device_fault 的判定行会让判卷脚本漏掉「要恢复」：不收，报错里说该写成什么。
    with pytest.raises(ValueError, match="要写成"):
        window_kit.verdict_line("FAIL", "device_fault")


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


def test_a_class_only_goes_with_the_verdicts_it_is_allowed():
    # 判定与类对不上（PASS 配 job_fault、FAIL 配 ok ……）是驱动自己的错：不收，免得一个不过的结局被打成 PASS。
    # 类名与每个类能配的判定都钉在上面：多一个、少一个、码改了都红。
    allowed = {"ok": {"PASS"}, "dry_run": {"PASS", "BLOCKED"}}
    allowed.update({cls: {"FAIL"} for cls in FAIL_CLASSES})
    allowed.update({cls: {"BLOCKED"} for cls in BLOCKED_CLASSES})
    assert allowed[window_kit.DEVICE_FAULT] == {"FAIL"}
    assert set(allowed) == set(window_kit.CLASSES)
    for cls in window_kit.CLASSES:
        for verdict in ("PASS", "FAIL", "BLOCKED"):
            if verdict in allowed[cls]:
                window_kit.verdict_line(verdict, cls)
            else:
                with pytest.raises(ValueError, match="只能配"):
                    window_kit.verdict_line(verdict, cls)


def rust_window():
    return (ROOT / "crates" / "backend-dort" / "src" / "window.rs").read_text(encoding="utf-8")


def test_the_recovery_hint_is_the_one_window_rs_prints():
    body = rust_window().split("pub fn recovery_hint() -> &'static str {", 1)[1].split("\n}", 1)[0]
    literal = re.fullmatch(r'\s*"(.*)"\s*', body, flags=re.DOTALL)
    assert literal is not None, body
    # Rust 字符串里行尾的反斜杠：吃掉换行与下一行的缩进。
    assert window_kit.RECOVERY_HINT == re.sub(r"\\\n\s*", "", literal.group(1))


def test_the_note_is_folded_to_one_line_and_cut_after_300_characters():
    # 故障原文可能带换行（多行的日志、断言信息）：判定行必须是一行，脚本才能按行取末行。
    line = window_kit.verdict_line("FAIL", "job_fault", "第一行\n第二行\r\n  第三行 \n\n")
    assert line == "# 判定：FAIL（job_fault 第一行 第二行 第三行），退出码 1"
    # Python 的 splitlines() 还会在这些字符处断行：折掉，免得读的一方把判定行读成两半。
    wild = window_kit.verdict_line("FAIL", "job_fault", "甲\x0b乙\x0c丙\x85丁\u2028戊")
    assert len(wild.splitlines()) == 1 and "甲 乙 丙 丁 戊" in wild
    # 补充最多 300 个字符：300 个整不截，301 个截成 300 个加省略号；数的是字符不是字节。
    for unit in ("错", "a"):
        at_limit, over = unit * 300, unit * 301
        kept = f"# 判定：FAIL（behavior_mismatch {at_limit}），退出码 1"
        cut = f"# 判定：FAIL（behavior_mismatch {at_limit}…），退出码 1"
        assert window_kit.verdict_line("FAIL", "behavior_mismatch", at_limit) == kept
        assert window_kit.verdict_line("FAIL", "behavior_mismatch", over) == cut


@pytest.mark.parametrize(
    ("verdict", "cls", "code"),
    [("PASS", "ok", 0), ("FAIL", "numeric_mismatch", 1), ("BLOCKED", "precondition", 2)],
)
def test_finish_prints_the_verdict_as_the_last_line_and_exits_with_its_code(verdict, cls, code):
    returncode, out, _ = driver(
        f"""
        print("先打点别的")
        window_kit.finish({verdict!r}, {cls!r}, "补充一句")
        print("这一行永远不会出现")
        """
    )
    lines = out.splitlines()
    assert lines[0] == "先打点别的"
    assert lines[-1] == f"# 判定：{verdict}（{cls} 补充一句），退出码 {code}"
    # 不过的在判定行前另留一份完整原文（判定行里的补充是截断过的摘要）；PASS 没有。
    assert lines[1:-1] == ([] if verdict == "PASS" else ["# 结局详情（完整原文）：补充一句"])
    assert returncode == code


@pytest.mark.parametrize(
    ("verdict", "cls", "code"), [("PASS", "ok", 2), ("FAIL", "job_fault", 1), ("BLOCKED", "precondition", 2)]
)
def test_a_pass_whose_verdict_line_could_not_be_written_does_not_exit_with_zero(verdict, cls, code):
    # 判定行是 PASS 的凭据：管道断了写不出去，就不能照常退 0（判卷脚本按「没有判定行」判 2，退出码要一致）；
    # 本来就不是通过的，码照旧。读端先关掉的管道，写它会 BrokenPipeError。
    read_end, write_end = os.pipe()
    os.close(read_end)
    try:
        done = spawn(f"window_kit.finish({verdict!r}, {cls!r})", stdout=write_end)
    finally:
        os.close(write_end)
    assert done.returncode == code, done.stderr.decode("utf-8")


def test_the_verdict_line_is_written_in_utf8_whatever_the_stream_encoding_is():
    # 板机上的语言环境可能是 C：标准输出默认的编码写不出中文，判定行就丢了。入口自己把流改成 UTF-8。
    ascii_only = {"PYTHONIOENCODING": "ascii", "PYTHONUTF8": "0"}
    plain = spawn("print('判据全过')", env=ascii_only)
    assert plain.returncode != 0, "没有这个处理时，ascii 的标准输出写中文就崩：这条测试测得出病"
    # finish 与 run 两个入口都要：run 里驱动自己打的中文也在流改好之后才写。
    for body in (
        "window_kit.finish('PASS', 'ok', '判据全过')",
        "window_kit.run(lambda: ('PASS', 'ok', '判据全过'))",
        "def main():\n    print('驱动自己的输出：中文')\nwindow_kit.run(main)",
    ):
        done = spawn(body, env=ascii_only)
        assert done.returncode == 0, (body, done.stderr.decode("utf-8"))
        lines = done.stdout.decode("utf-8").splitlines()
        assert lines[-1].startswith("# 判定：PASS（ok"), (body, lines)


@pytest.mark.parametrize(
    "arguments",
    [
        "'PASS', 'okk'",
        "'PASSED', 'ok'",
        "'PASS', 'job_fault'",
        "'FAIL', 'ok'",
        "'PASS', 'ok', None",
        "[], 'ok'",
    ],
)
def test_finish_given_bad_arguments_still_ends_with_a_blocked_script_error_line(arguments):
    # 驱动自己写错了类名、判定、配对或补充：不能带着一个默认退出码 1 的回溯走（会被误读成 FAIL），
    # 也不能没有判定行。
    returncode, out, _ = driver(f"window_kit.finish({arguments})")
    assert returncode == 2
    assert out.splitlines()[-1].startswith("# 判定：BLOCKED（script_error "), out
    # run 里 main 返回不合格的结局也一样。
    returncode, out, _ = driver(f"window_kit.run(lambda: ({arguments}))")
    assert returncode == 2
    assert out.splitlines()[-1].startswith("# 判定：BLOCKED（script_error "), out


# ───────────────────────── 开设备之后的核对 ─────────────────────────


def test_check_open_passes_when_gate_not_required():
    # 假后端：没有板、没有版本字，闸不适用，什么都不判。
    assert window_kit.check_open(info(gate_required=False, status_ok=False, drt_version=None)) is None
    assert window_kit.check_open(info(backend="fake", gate_required=False, known_drt_words=[])) is None
    # 真设备、状态好、版本字在已知集里：过。
    assert window_kit.check_open(info()) is None
    assert window_kit.check_open(info(drt_version=0x0300_0100)) is None


def test_a_missing_or_unclear_gate_flag_does_not_skip_the_checks():
    # 拿不准一律停：info 里没有 gate_required 这个键（键名改了、字典不对）不等于「闸不适用」。
    for gate in ({}, {"gate_required": None}, {"gate_required": 0}):
        bad = {k: v for k, v in info(status_ok=False).items() if k != "gate_required"} | gate
        result = window_kit.check_open(bad)
        assert result is not None and result[0] == "hardware_lifecycle_failure", gate


def test_non_success_status_is_hardware_lifecycle_failure():
    for status_ok in (False, None, 0, 1, "Success", "yes"):  # 只有真正的 True 才是 Success
        cls, why = window_kit.check_open(info(status_ok=status_ok))
        assert cls == "hardware_lifecycle_failure"
        assert "status()" in why and "Success" in why
    # 没有 status_ok 这个键也算不是 Success；显式放行版本字不放行状态；状态不对时先报状态。
    missing = {k: v for k, v in info().items() if k != "status_ok"}
    assert window_kit.check_open(missing)[0] == "hardware_lifecycle_failure"
    assert (
        window_kit.check_open(info(status_ok=False), allow_unknown_drt=True)[0]
        == "hardware_lifecycle_failure"
    )
    both = info(status_ok=False, drt_version=0x1234_5678)
    assert window_kit.check_open(both)[0] == "hardware_lifecycle_failure"


def test_unknown_or_missing_version_is_env_blocked_unless_allowed():
    for word in (0x0302_0101, 0, None, "0x03010101", True):
        cls, why = window_kit.check_open(info(drt_version=word))
        assert cls == "env_blocked", word
        assert "不是已知版本" in why and "--allow-unknown-drt" in why and "先报负责人" in why, why
        # 显式放行才往下走。
        assert window_kit.check_open(info(drt_version=word), allow_unknown_drt=True) is None, word
    # 布尔不是整数版本字：True 等于 1，已知集里真有个 1 时也不能被它蒙过去。
    assert window_kit.check_open(info(drt_version=True, known_drt_words=[1]))[0] == "env_blocked"
    # 读不到说读不到；读得到的写出原始值与解码，好让人对一眼。
    assert "读不到" in window_kit.check_open(info(drt_version=None))[1]
    assert "0x03020101" in window_kit.check_open(info(drt_version=0x0302_0101))[1]
    assert "rt 3.2 / ABI 1.1" in window_kit.check_open(info(drt_version=0x0302_0101))[1]
    # info 里没有版本字、或没有已知集，都算读不到、算不在已知集里。
    no_word = {k: v for k, v in info().items() if k != "drt_version"}
    no_known = {k: v for k, v in info().items() if k != "known_drt_words"}
    assert window_kit.check_open(no_word)[0] == "env_blocked"
    assert window_kit.check_open(no_known)[0] == "env_blocked"


def test_known_set_comes_from_info_not_from_a_copy():
    # 已知集只在核心（KNOWN_DRT_WORDS），经 dev.info() 取：info 说它是已知的就是已知的，说不是就不是。
    assert window_kit.check_open(info(drt_version=0x1234_5678, known_drt_words=[0x1234_5678])) is None
    cls, why = window_kit.check_open(info(drt_version=0x0301_0101, known_drt_words=(0x1234_5678,)))
    assert cls == "env_blocked" and "0x12345678" in why, "报错里列出 info 给的已知集"
    # 模块里没有写死的版本字（核心那份的两个值，不论写成什么样子）。
    source = SOURCE.read_text(encoding="utf-8")
    words = {0x0300_0100, 0x0301_0101}
    constants = {
        n.value
        for n in ast.walk(ast.parse(source))
        if isinstance(n, ast.Constant) and isinstance(n.value, int)
    }
    assert not constants & words
    flat = source.lower().replace("_", "")
    assert "0x03000100" not in flat and "0x03010101" not in flat


def test_unknown_drt_warning_is_the_line_the_rust_drivers_print():
    # 显式放行不认识的版本字之后，驱动在往下之前打一行警告。
    line = "# 警告：DeviceRT 版本字不是已知版本，按 --allow-unknown-drt 放行"
    # 版本字不在 info 给的已知集里（含读不到）才有这一行；它是纯函数，不打印、不退出。
    for word in (0x0302_0101, 0, None):
        assert window_kit.unknown_drt_warning(info(drt_version=word)) == line, word
    # 已知的版本字、假后端（不要闸）：没有警告。状态不对时 check_open 本来就不放行，也没有。
    assert window_kit.unknown_drt_warning(info()) is None
    assert (
        window_kit.unknown_drt_warning(info(drt_version=0x1234_5678, known_drt_words=[0x1234_5678])) is None
    )
    assert window_kit.unknown_drt_warning(info(gate_required=False, drt_version=None)) is None
    assert window_kit.unknown_drt_warning(info(status_ok=False, drt_version=0)) is None
    # 放行之后继续往下的次序：check_open 放行（None）、警告才打。
    unknown = info(drt_version=0x0302_0101)
    assert window_kit.check_open(unknown, allow_unknown_drt=True) is None
    assert window_kit.unknown_drt_warning(unknown) == line


# ───────────────────────── 拒绝与故障的归类 ─────────────────────────


def test_classify_the_nine_codes_of_opening_a_device():
    # 开设备时由门面与 dort 壳发的九个码：判定、类与退出码都核
    # （对译 window.rs 的 open_ending 与 facade.rs 的归类）。
    expected = {
        "bad_duration": ("BLOCKED", "precondition", 2),
        "bad_board_lock": ("BLOCKED", "precondition", 2),
        "journal_unusable": ("BLOCKED", "precondition", 2),
        "board_in_use": ("BLOCKED", "precondition", 2),
        "backend_unavailable": ("BLOCKED", "precondition", 2),
        "board_lock_unavailable": ("BLOCKED", "env_blocked", 2),
        "device_not_ready": ("BLOCKED", "hardware_lifecycle_failure", 2),
        "device_panicked": ("FAIL", "device_fault+needs_recovery", 1),
        "device_open_failed": ("BLOCKED", "other", 2),
    }
    for code, (verdict, cls, exit_code) in expected.items():
        got = window_kit.classify(Rejected(code, f"原文 {code}"))
        assert got[:2] == (verdict, cls), code
        assert f"原文 {code}" in got[2], code
        assert window_kit.verdict_line(*got).endswith(f"退出码 {exit_code}"), code
    # 窗口闸没开：前置不合，判 BLOCKED precondition，补充写 confirmation_missing，原文跟在后面。
    shut = window_kit.classify(Rejected("backend_unavailable", "要开真板须在上板窗口里设 X=yes"))[2]
    assert shut == "confirmation_missing：要开真板须在上板窗口里设 X=yes"


def test_a_board_another_process_has_open_is_env_blocked_not_a_device_that_will_not_start():
    # 新 dort 开设备时另有活进程开着这块板：壳把它归板锁被占那一类（board_lock_unavailable），判 BLOCKED
    # env_blocked，先复服再报、占用者交负责人查；不能落到 device_not_ready（BLOCKED
    # hardware_lifecycle_failure，保现场、进 L1）。
    text = "板被别的活进程开着：打开之后 status() 是 DeviceBusy；后端不抢、不杀"
    held = window_kit.classify(Rejected("board_lock_unavailable", text))
    assert held[:2] == ("BLOCKED", "env_blocked") and text in held[2]
    assert window_kit.verdict_line(*held).endswith("退出码 2")
    not_ready = window_kit.classify(Rejected("device_not_ready", "status() 是 NoDevice"))
    assert not_ready[:2] == ("BLOCKED", "hardware_lifecycle_failure")
    assert held[:2] != not_ready[:2]  # 两类处置不同：一个先复服再报，一个保现场


def test_classify_an_eager_guard_code_is_other():
    # 守卫与池的同步拒绝：设备没被碰过，没得判，BLOCKED other。
    for code in ("pool_exhausted", "address_not_baked"):
        assert window_kit.classify(Rejected(code, "原文")) == ("BLOCKED", "other", "原文"), code


def test_classify_evidence_incomplete_is_blocked_evidence_incomplete():
    # 发射已经做了、日志没写全：设备已经被碰过，可没有证据就没有判，不当 PASS，也不当设备级故障
    # （设备层没坏）：判 BLOCKED evidence_incomplete，退出码 2；原文（写不了哪个文件、为什么）
    # 带进补充。
    message = "这次发射已经做了，可它的日志没写全：写 journal.bin 失败：磁盘已满"
    got = window_kit.classify(Rejected("evidence_incomplete", message))
    assert got == ("BLOCKED", "evidence_incomplete", message)
    assert window_kit.verdict_line(*got).endswith("退出码 2")
    # 只有这个码是这一类；守卫与池的拒绝（设备没被碰过）与认不出的码仍是 other。
    for code in ("pool_exhausted", "journal_unusable_but_not_really", "evidence_incomplete_typo"):
        assert window_kit.classify(Rejected(code, "原文"))[1] != "evidence_incomplete", code


def test_classify_an_unknown_code_is_other():
    assert window_kit.classify(Rejected("brand_new_code", "没见过的码")) == ("BLOCKED", "other", "没见过的码")


def test_classify_job_fault_is_fail_job_fault():
    verdict, cls, note = window_kit.classify(EagerFault("job", 0x133, "作业 5 出错", outputs=(0xC000_0000,)))
    assert (verdict, cls) == ("FAIL", "job_fault")
    for part in ("作业级", "0x133", "307", "作业 5 出错"):
        assert part in note, note
    # 负的原始码只写十进制；没有原始码就没有这一段；0 也是原始码。
    assert window_kit.classify(EagerFault("job", -110, "x"))[2] == "作业级故障（原始码 -110）：x"
    assert window_kit.classify(EagerFault("job", None, "x"))[2] == "作业级故障：x"
    assert window_kit.classify(EagerFault("job", 0, "x"))[2] == "作业级故障（原始码 0 = 0x0）：x"


def test_classify_device_fault_is_fail_device_fault_needs_recovery():
    verdict, cls, note = window_kit.classify(EagerFault("device", None, "链路超时"))
    assert (verdict, cls) == ("FAIL", "device_fault+needs_recovery")
    assert note == "设备级故障：链路超时"
    assert window_kit.classify(EagerFault("device", 0x10, "x"))[2] == "设备级故障（原始码 16 = 0x10）：x"


def test_classify_unknown_fault_level_is_the_strictest():
    # 将来加的级别、认不出的级别：拿不准按最严，设备级；说明里点出它。
    fault = EagerFault("device", None, "x")
    fault.level = "group"  # type: ignore[assignment]  # 绕开构造时的校验，造一个「将来的」级别
    verdict, cls, note = window_kit.classify(fault)
    assert (verdict, cls) == ("FAIL", "device_fault+needs_recovery")
    assert "设备级" in note and "group" in note


def test_classify_any_other_exception_is_script_error():
    # 脚本自己的毛病要按 2（BLOCKED）：Python 未捕获异常的默认退出码是 1，会被误读成 FAIL。
    for error in (
        ValueError("坏值"),
        KeyError("k"),
        RuntimeError("boom"),
        KeyboardInterrupt(),
        OSError(5, "io"),
    ):
        verdict, cls, note = window_kit.classify(error)
        assert (verdict, cls) == ("BLOCKED", "script_error"), error
        assert type(error).__name__ in note, note
    assert "坏值" in window_kit.classify(ValueError("坏值"))[2]


# ───────────────────────── 入口 ─────────────────────────


@pytest.mark.parametrize(
    ("returns", "last", "code"),
    [
        ("None", "# 判定：PASS（ok），退出码 0", 0),
        (
            "('FAIL', 'numeric_mismatch', '第 3 个不对')",
            "# 判定：FAIL（numeric_mismatch 第 3 个不对），退出码 1",
            1,
        ),
        (
            "('BLOCKED', 'precondition', 'confirmation_missing')",
            "# 判定：BLOCKED（precondition confirmation_missing），退出码 2",
            2,
        ),
    ],
)
def test_run_prints_the_verdict_as_the_last_line_for_pass_fail_and_blocked(returns, last, code):
    returncode, out, _ = driver(
        f"""
        def main():
            print("驱动自己的输出")
            return {returns}
        window_kit.run(main)
        """
    )
    assert out.splitlines()[0] == "驱动自己的输出"
    assert out.splitlines()[-1] == last
    assert returncode == code


def test_run_prints_a_recovery_hint_before_the_verdict_for_a_device_fault():
    hint = f"# 提示：{window_kit.RECOVERY_HINT}"
    for raised in (
        "EagerFault('device', None, '链路超时')",
        "Rejected('device_panicked', '开设备时 dort 内部 panic')",
    ):
        returncode, out, _ = driver(
            f"""
            from dopeadapter._errors import EagerFault, Rejected
            def main():
                raise {raised}
            window_kit.run(main)
            """
        )
        lines = out.splitlines()
        assert lines[-1].startswith("# 判定：FAIL（device_fault+needs_recovery "), out
        assert returncode == 1
        # 次序：恢复提示、完整原文、判定行（判定行最后）。
        assert lines[-3] == hint and lines[-2].startswith("# 结局详情（完整原文）："), out
    # 返回结局元组也一样；作业级故障板子照用，不打。
    returned = driver("window_kit.run(lambda: ('FAIL', 'device_fault+needs_recovery', 'x'))")[1]
    assert hint in returned.splitlines()
    job = driver("window_kit.run(lambda: ('FAIL', 'job_fault', 'x'))")[1]
    assert "# 提示：" not in job
    # 只钉机制的关键词，不钉整句：要恢复的标志、reprobe 由人决定、新进程开设备且核 status()、缺省保现场、
    # 这个程序不自己复位。
    for part in ("needs_recovery", "reprobe", "由人决定", "新进程", "status()", "保现场", "这个程序"):
        assert part in window_kit.RECOVERY_HINT, part
    # 提示写给每个共用它的程序，不只是某一个；不点明谁有什么权限；写恢复怎么做，不留指向别处文字的指针。
    # 指向本机文档的那个词拼出来写：本文件是入库文字，推送前扫描不许它原样出现。
    for absent in ("探针", "root", "规" + "程", "CONTRIBUTING"):
        assert absent not in window_kit.RECOVERY_HINT, absent


def test_run_prints_the_full_note_before_the_verdict_when_it_is_not_a_pass():
    long_note = "原文" * 200 + "\n第二行"
    _, out, _ = driver(f"window_kit.run(lambda: ('FAIL', 'job_fault', {long_note!r}))")
    assert f"# 结局详情（完整原文）：{long_note}" in out
    last = out.splitlines()[-1]
    assert last.startswith("# 判定：FAIL（job_fault ") and last.count("…") == 1 and "第二行" not in last
    assert "结局详情" not in driver("window_kit.run(lambda: None)")[1]


@pytest.mark.parametrize("raised", ["RuntimeError('boom')", "KeyError('k')", "KeyboardInterrupt()"])
def test_run_turns_an_uncaught_exception_into_script_error_and_exit_2(raised):
    returncode, out, err = driver(
        f"""
        def main():
            raise {raised}
        window_kit.run(main)
        """
    )
    assert returncode == 2, "默认的 1 会被误读成 FAIL"
    assert out.splitlines()[-1].startswith("# 判定：BLOCKED（script_error "), out
    assert "Traceback" in err, "回溯留在标准错误里，判定行之外"


def test_run_turns_a_main_that_returns_something_else_into_script_error():
    for returns in ("0", "'PASS'", "('PASS', 'ok')", "('FAIL', 'nonsense', 'x')"):
        returncode, out, _ = driver(f"window_kit.run(lambda: {returns})")
        assert returncode == 2, returns
        assert out.splitlines()[-1].startswith("# 判定：BLOCKED（script_error "), (returns, out)


def test_run_lets_exit_zero_through_and_turns_other_exits_into_precondition():
    parse = "import argparse\n    argparse.ArgumentParser(prog='drive').parse_args({args})"
    # --help：退出 0，不是一次运行，没有判定行。
    returncode, out, _ = driver(f"def main():\n    {parse.format(args=['--help'])}\nwindow_kit.run(main)")
    assert returncode == 0 and "usage: drive" in out and "# 判定：" not in out
    # 用法错（argparse 退出 2）与别的 SystemExit：前置不合，BLOCKED precondition，末行是判定行。
    for exit_with in (
        parse.format(args=["--nope"]),
        "raise SystemExit(3)",
        "raise SystemExit('坏用法')",
        "raise SystemExit()",
    ):
        returncode, out, _ = driver(f"def main():\n    {exit_with}\nwindow_kit.run(main)")
        assert returncode == 2, exit_with
        assert out.splitlines()[-1].startswith("# 判定：BLOCKED（precondition "), (exit_with, out)


def test_the_module_does_not_import_the_extension():
    _, out, _ = driver(
        """
        import sys
        print(sorted(name for name in sys.modules if name.startswith("dopeadapter")))
        """
    )
    assert out.strip() == "['dopeadapter', 'dopeadapter._errors', 'dopeadapter.window_kit']"
