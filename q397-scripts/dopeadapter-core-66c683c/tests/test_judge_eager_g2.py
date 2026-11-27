"""G2 的判卷脚本（tools/judge_eager_g2.py）的测试：往返关 roundtrip 与加法关 add。

判定行、必过清单、演练、版本闸这些共用的规矩在 test_judge_eager_common.py 与 test_judge_eager_g1.py 里测过；
这里测两个关口自己的判据：往返只比字节、不发 kernel；加法每条语句恰一次发射、写法状态只收 verified、特殊值
只入报告不挂对错、设备层是同一个。合成证据是现场造的单测夹具，不是验收证据（见 eager_evidence_fixtures.py）。
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# 判卷脚本在 python3 -I 下自己加这条路径（见脚本开头），这里照同一个做法。
sys.path.append(str(ROOT / "tools"))

import judge_eager_common as common  # noqa: E402
import judge_eager_g2 as g2  # noqa: E402
from eager_evidence_fixtures import (  # noqa: E402
    BEHAVIOR,
    CONTRACT,
    DEVICE,
    ENV,
    INCOMPLETE,
    JOB,
    LIFECYCLE,
    NUMERIC,
    OTHER,
    P0,
    PRECONDITION,
    Evidence,
    all_of,
    flip,
    flip_at,
    hash_pair,
    hash_text,
    inj,
    place,
    put_word,
    run_script,
    set_meta,
    stopped_after,
    synth_driver,
    verdict,
)

ROUNDTRIP, ADD = g2.GATES["roundtrip"], g2.GATES["add"]


def cut(gate: str, last: int):
    """驱动停在第 last 条语句、后面什么也没记：停下之前写下的东西留着，后面的键、文件、日志都不在。"""
    return lambda ev: stopped_after(ev, g2.GATES[gate], last)


def judge(ev: Evidence, tmp_path: Path, gate: str, require=None, **options) -> common.Outcome:
    chosen = g2.GATES[gate]
    wanted = chosen.items if require is None else tuple(require)
    return chosen.run(place(ev, tmp_path), common.Options(require=wanted, **options))


def text_of(out: common.Outcome) -> str:
    return out.note + "\n" + "\n".join(out.lines)


def run_cli(ev: Evidence, tmp_path: Path, gate: str, *extra: str):
    require = ",".join(g2.GATES[gate].items)
    return run_script("judge_eager_g2.py", "--gate", gate, place(ev, tmp_path), "--require", require, *extra)


def driver(gate: str, **kwargs) -> Evidence:
    return synth_driver(g2.GATES[gate], **kwargs)


@pytest.fixture
def tiny(monkeypatch):
    """往返关的大小换成小的（真表在 test_gate_tables_are_the_spec_sizes 里核）：别的用例不必各写 70 MB。"""
    sizes = (("bf16_2", 2), ("bf16_4096", 4096), ("float32_4", 4), ("float32_8192", 8192))
    cases = tuple(common.Case(name, kind="copy", nbytes=size, launches=0) for name, size in sizes)
    monkeypatch.setitem(g2.GATES, "roundtrip", dataclasses.replace(ROUNDTRIP, cases=cases))


# ---- 关口表的个数与大小 ----


def test_gate_tables_have_the_expected_sizes():
    plain = [(c.name, c.nbytes, c.launches, c.kind) for c in ROUNDTRIP.cases[:8]]
    one_mib, sixteen_mib = 1 << 20, 16 << 20
    assert plain == [
        *((f"bf16_{n}", n, 0, "copy") for n in (2, 4096, one_mib, sixteen_mib)),
        *((f"float32_{n}", n, 0, "copy") for n in (4, 4096, one_mib, sixteen_mib)),
    ]
    # 后面 20 条是视图类：整块 4096 个元素，视图自第 offset 个元素起 n 个元素；字节数各按元素宽
    # （bf16 2、float32 4、uint8 1）；先是从块起址起的奇数字节，再是起址不对齐的
    views = [(c.name, c.nbytes, c.block, c.offset) for c in ROUNDTRIP.cases[8:]]
    assert views == [
        *((f"odd_uint8_{n}", n, 4096, 0) for n in (1, 63, 65, 4095)),
        *(
            (f"unaligned_{dtype}_{o}_{n}", n * width, 4096 * width, o * width)
            for dtype, width in (("bf16", 2), ("float32", 4))
            for o in (1, 31, 33)
            for n in (1, 1000)
        ),
        *((f"unaligned_uint8_1_{n}", n, 4096, 1) for n in (1, 63, 65, 4095)),
    ]
    assert all(c.kind == "copy" and c.launches == 0 and c.judged for c in ROUNDTRIP.cases)
    adds = [(c.name, c.elements, c.launches, c.judged) for c in ADD.cases]
    assert adds == [
        ("n1024", 1024, 1, True),
        ("n5000", 5000, 1, True),
        ("n103304", 103304, 1, True),
        ("m64x1000", 64000, 1, True),
        ("special", 0, 1, False),
    ]
    assert ROUNDTRIP.items == ("backend", "evidence", "launches", "inputs", "outputs")
    assert ADD.items == ("backend", "evidence", "launches", "elf_hash", "inputs", "outputs", "device_layer")
    assert ADD.allow_pending == ("no",)


# ---- 过：合成的 dort 证据（真大小，经命令行） ----


@pytest.mark.parametrize("gate", ["roundtrip", "add"])
def test_g2_judge_passes_synthetic_evidence_at_the_real_sizes(tmp_path, gate):
    result = run_cli(driver(gate), tmp_path, gate)
    assert verdict(result) == ("PASS", "ok", 0)
    assert "跳过 0 项" in result.stdout.splitlines()[-1] and f"关口 {gate}" in result.stdout


# ---- 拒假后端 ----


@pytest.mark.parametrize("gate", ["roundtrip", "add"])
def test_g2_judge_refuses_fake_backend_evidence(tmp_path, tiny, gate):
    out = judge(driver(gate, backend="fake"), tmp_path, gate)
    assert (out.code, out.cls) == (1, "backend_mismatch")
    dry = judge(driver(gate, backend="fake"), tmp_path, gate, allow_fake=True)
    assert (dry.code, dry.cls) == (0, "dry_run")  # 演练：不是窗口的 PASS
    assert verdict(run_cli(driver("add", backend="fake"), tmp_path, "add")) == ("FAIL", "backend_mismatch", 1)


@pytest.mark.parametrize("gate", ["roundtrip", "add"])
@pytest.mark.parametrize("backend", ["stub", "dort-native"])
def test_g2_judge_refuses_every_backend_but_dort_even_with_allow_fake(tmp_path, tiny, gate, backend):
    for options in ({}, {"allow_fake": True}):
        out = judge(driver(gate, backend=backend), tmp_path, gate, **options)
        assert (out.code, out.cls) == (1, "backend_mismatch")
        assert f"跳过 {len(g2.GATES[gate].items)} 项" in out.note


def test_g2_allow_unknown_drt_waives_the_version_word_and_nothing_else(tmp_path, tiny):
    for gate in ("roundtrip", "add"):
        ev = driver(gate)
        set_meta(status="NoDevice", drt_version="0x04000000")(ev)
        out = judge(ev, tmp_path, gate, allow_unknown_drt=True)
        assert (out.code, out.cls) == LIFECYCLE


def test_g2_both_hashes_of_the_recorded_pair_are_compared(tmp_path):
    first, second = hash_pair(1)
    for text in (f"0x{first:x} 0x1", f"0x1 0x{second:x}"):
        ev = driver("add")
        ev.meta["case.1.recorded_elf_hash"] = text
        out = judge(ev, tmp_path, "add")
        assert (out.code, out.cls) == INCOMPLETE and "case n1024 发射 0001 的 elf_hash" in text_of(out), text


# ---- add：发射计数、哈希、特殊值 ----


@pytest.mark.parametrize(
    ("plan", "case", "said"),
    [
        ([1, 2, 1, 1, 1], "n5000", "是 2"),
        ([1, 1, 0, 1, 1], "n103304", "是 0"),
        ([1, 1, 1, 0, 1], "m64x1000", "是 0"),
        ([1, 1, 1, 1, 0], "special", "是 0"),
        ([3, 1, 1, 1, 1], "n1024", "是 3"),
    ],
)
def test_g2_judge_flags_a_launch_count_other_than_one(tmp_path, plan, case, said):
    out = judge(driver("add", launches=plan), tmp_path, "add")
    assert (out.code, out.cls) == BEHAVIOR
    assert case in out.note and "增量" in out.note and said in out.note


# ---- add：CalVX 1.0 的按作业发射（记录里带 num_programs_x，一条语句是 ⌈program 数 ÷ cores_per_job⌉ 次） ----

# n1024、n5000、n103304、m64x1000 的 program 数（block = 1024）；special 是 1
PROGRAMS = {1: 1, 2: 5, 3: 101, 4: 63}


def per_job(programs: dict[int, int], cores: int | None, **flags) -> Evidence:
    """按作业发射的加法证据。

    每条语句发 ⌈program 数 ÷ cores⌉ 次，记录里 program_id_x（作业号）、num_programs_x 是末尾的普通 i32 实参
    （没有发射字）；meta.txt 记 cores_per_job（None 是不写）。
    """
    per = cores or 1
    plan = [-(-programs.get(k, 1) // per) for k in range(1, len(ADD.cases) + 1)]
    ev = driver("add", launches=plan, **flags)
    if cores is not None:
        ev.meta["cores_per_job"] = str(cores)
    for k, seqs in ev.seqs.items():
        total = programs.get(k, 1)
        for job, seq in enumerate(seqs):
            abi_name, in_name = (f"launches/{seq:04d}-add_kernel/{n}" for n in ("abi.txt", "in.txt"))
            abi = (
                ev.files[abi_name]
                .decode()
                .replace("launch num_programs_x\n", "arg 4 i32 program_id_x\narg 5 i32 num_programs_x\n")
            )
            lines = []
            for line in ev.files[in_name].decode().splitlines():
                if line.startswith("launch num_programs_x"):
                    lines += [f"arg 4 i32 program_id_x {job}", f"arg 5 i32 num_programs_x {total}"]
                elif line.startswith("kabi_write") and line.split()[1] == f"0x{P0 + 4 * 4:x}":
                    lines += [
                        f"kabi_write 0x{P0 + 4 * 4:x} 0x{job:x}",
                        f"kabi_write 0x{P0 + 4 * 5:x} 0x{total:x}",
                    ]
                elif line.startswith("abi_file"):
                    lines.append(f"abi_file abi.txt {len(abi.encode())}")
                else:
                    lines.append(line)
            ev.files[abi_name], ev.files[in_name] = abi.encode(), ("\n".join(lines) + "\n").encode()
    return ev


@pytest.mark.parametrize("cores", [1, 2, 4])
def test_g2_judge_expects_ceil_programs_over_cores_launches_per_statement(tmp_path, cores):
    out = judge(per_job(PROGRAMS, cores), tmp_path, "add")
    assert (out.code, out.cls) == (0, "ok"), text_of(out)


def test_g2_judge_flags_a_per_job_statement_that_launched_fewer_jobs_than_its_programs_need(tmp_path):
    """两核的证据里 n5000（5 个 program）发了 2 个作业，该是 3 个：少发的一个作业没有写它那两个 program。"""
    short = per_job(PROGRAMS, 2)
    # 把第 2 条语句的最后一个作业从日志与计数里拿掉
    last = short.seqs[2].pop()
    for name in [n for n in short.files if n.startswith(f"launches/{last:04d}-")]:
        del short.files[name]
    short.meta["case.2.launches_after"] = str(int(short.meta["case.2.launches_after"]) - 1)
    for k in (3, 4, 5):
        for key in ("launches_before", "launches_after"):
            short.meta[f"case.{k}.{key}"] = str(int(short.meta[f"case.{k}.{key}"]) - 1)
    short.meta["launch_delta"] = str(int(short.meta["launch_delta"]) - 1)
    out = judge(short, tmp_path, "add")
    assert (out.code, out.cls) == BEHAVIOR, text_of(out)
    assert "case n5000" in out.note and "增量是 2，期望 3" in out.note


def test_g2_judge_takes_cores_per_job_from_the_evidence_not_from_a_constant(tmp_path):
    """同一份两核的证据，meta.txt 改记一核：期望变成 5 次，判卷跟着变（不是写死的 2）。"""
    ev = per_job(PROGRAMS, 2)
    ev.meta["cores_per_job"] = "1"
    out = judge(ev, tmp_path, "add")
    assert (out.code, out.cls) == BEHAVIOR and "期望 5" in out.note, text_of(out)


def test_g2_judge_needs_cores_per_job_when_the_records_carry_grid_arguments(tmp_path):
    out = judge(per_job(PROGRAMS, None), tmp_path, "add")
    assert (out.code, out.cls) == INCOMPLETE, text_of(out)
    assert "cores_per_job" in out.note and "没法算该发几次" in out.note


@pytest.mark.parametrize("text", ["0", "-1", "two", "1.5", ""])
def test_g2_judge_refuses_a_malformed_cores_per_job(tmp_path, text):
    ev = per_job(PROGRAMS, 2)
    ev.meta["cores_per_job"] = text
    out = judge(ev, tmp_path, "add")
    assert (out.code, out.cls) == INCOMPLETE and "cores_per_job 要是正整数" in text_of(out), text_of(out)


def test_g2_judge_does_not_need_cores_per_job_for_records_without_grid_arguments(tmp_path):
    """旧 launcher、桩链的记录没有网格参数：仍是一条语句一次发射，meta.txt 有没有 cores_per_job 都一样。"""
    out = judge(driver("add"), tmp_path, "add")
    assert (out.code, out.cls) == (0, "ok"), text_of(out)
    ev = driver("add")
    ev.meta["cores_per_job"] = "2"
    (tmp_path / "again").mkdir()
    out = judge(ev, tmp_path / "again", "add")
    assert (out.code, out.cls) == (0, "ok"), text_of(out)


def test_g2_judge_flags_job_numbers_that_are_not_zero_up_to_the_last_job(tmp_path):
    """n103304 一核 101 个作业，作业号该依次是 0..100；有一次发射重复了前一次的作业号（漏了一个作业）。"""
    ev = per_job(PROGRAMS, 1)
    seq = ev.seqs[3][50]
    name = f"launches/{seq:04d}-add_kernel/in.txt"
    text = ev.files[name].decode()
    text = text.replace("arg 4 i32 program_id_x 50", "arg 4 i32 program_id_x 49")
    text = text.replace(f"0x{P0 + 4 * 4:x} 0x32", f"0x{P0 + 4 * 4:x} 0x31")
    ev.files[name] = text.encode()
    out = judge(ev, tmp_path, "add")
    assert (out.code, out.cls) == BEHAVIOR, text_of(out)
    assert "case n103304" in out.note and "作业号 program_id_x" in out.note


def test_g2_judge_flags_launches_of_one_statement_that_disagree_on_num_programs_x(tmp_path):
    ev = per_job(PROGRAMS, 1)
    seq = ev.seqs[2][2]
    name = f"launches/{seq:04d}-add_kernel/in.txt"
    text = ev.files[name].decode().replace("arg 5 i32 num_programs_x 5", "arg 5 i32 num_programs_x 4")
    text = text.replace(f"0x{P0 + 4 * 5:x} 0x5", f"0x{P0 + 4 * 5:x} 0x4")
    ev.files[name] = text.encode()
    out = judge(ev, tmp_path, "add")
    assert (out.code, out.cls) == INCOMPLETE and "num_programs_x 不一致" in out.note, text_of(out)


def test_g2_judge_flags_an_elf_hash_that_differs_from_the_recorded_one(tmp_path):
    for k, case in ((4, "m64x1000"), (5, "special")):  # 特殊值那一条语句的镜像也要核
        ev = driver("add")
        ev.meta[f"case.{k}.recorded_elf_hash"] = "0x1 0x2"
        out = judge(ev, tmp_path, "add")
        assert (out.code, out.cls) == INCOMPLETE and case in out.note and "窗前记下的" in out.note


def test_g2_judge_names_both_hash_pairs_when_the_driver_refused_before_the_launch(tmp_path):
    """真板那一次，驱动在发射之前核出装出来的哈希与窗前记下的不同，自己拒了第 2 条（后面的跳过）。

    判 BLOCKED precondition（驱动自己的码，不是设备层的拒绝）；驱动记着装出来的那一对
    （`assembled_elf_hash`），补充里与窗前记下的那一对一起写出来。没有发射：计数前后一样，日志里只有第 1
    条的。
    """
    ev = driver("add", mismatched={2}, skipped=[3, 4, 5])
    ev.meta["case.2.assembled_elf_hash"] = hash_text(9)
    out = judge(ev, tmp_path, "add")
    assert (out.code, out.cls) == PRECONDITION, text_of(out)
    assert out.note.startswith("case n5000：驱动在发射之前自己拒了这条语句（refused:elf_hash_mismatch")
    assert hash_text(9) in out.note and hash_text(2) in out.note, out.note
    assert "驱动的标准输出" not in out.note


def with_checks(ev: Evidence, **counts: str) -> Evidence:
    """驱动记的发射前哈希核对看到几次发射：`case.<k>.hash_checks`，参数名 k1、k2…（值照字符串写进去）。"""
    for name, value in counts.items():
        ev.meta[f"case.{name.removeprefix('k')}.hash_checks"] = value
    return ev


def test_g2_judge_passes_when_every_statements_hash_check_saw_exactly_one_launch(tmp_path):
    """核对恰好看到一次发射：判卷不另有话；没写这个键的老证据同样不判（别的用例里全是这样）。"""
    ev = with_checks(driver("add"), k1="1", k2="1", k3="1", k4="1", k5="1")
    out = judge(ev, tmp_path, "add")
    assert (out.code, out.cls) == (0, "ok"), text_of(out)


@pytest.mark.parametrize(
    ("seen", "how"),
    [("0", "没经过核对"), ("2", "第二次起的发射没核"), ("7", "第二次起的发射没核")],
    ids=["none", "two", "seven"],
)
def test_g2_judge_flags_a_statement_whose_hash_check_did_not_see_exactly_one_launch(tmp_path, seen, how):
    """发射计数是 1、哈希也对，可核对看到 0 次或多次：驱动判 FAIL behavior_mismatch，判卷读同一份证据也判它。

    放在 launches 项里，与发射计数不对同类；补充点名语句、看到几次、要恰是 1 次，与驱动同文。
    """
    ev = with_checks(driver("add"), k1="1", k2=seen)
    out = judge(ev, tmp_path, "add")
    assert (out.code, out.cls) == BEHAVIOR, text_of(out)
    assert f"case n5000：发射前的哈希核对看到 {seen} 次发射，要恰是 1 次（只核第一次）：" in out.note
    assert how in out.note


def test_g2_judge_ranks_a_hash_check_count_with_the_launch_count_not_with_the_outputs(tmp_path):
    """第 1 条数值不对（outputs 项），第 2 条核对没看到发射（launches 项）：launches 在前，取后者。"""
    ev = with_checks(driver("add"), k2="0")
    flip(ev, "n1024.out", 0)
    out = judge(ev, tmp_path, "add")
    assert (out.code, out.cls) == BEHAVIOR and "case n5000" in out.note, text_of(out)
    assert "case n1024" in text_of(out), "第 1 条数值不对照样列在报告里"


def test_g2_judge_puts_the_launch_count_before_the_hash_check_count_in_one_statement(tmp_path):
    """同一条语句里既多发又是核对看到 2 次：补充是发射计数那一条，核对那一条列在报告里，次序同驱动。"""
    ev = driver("add", launches=[2, 1, 1, 1, 1])
    with_checks(ev, k1="2")
    out = judge(ev, tmp_path, "add")
    assert (out.code, out.cls) == BEHAVIOR and "多发了" in out.note, text_of(out)
    assert "核对看到 2 次发射" in text_of(out)


@pytest.mark.parametrize("text", ["", "x", "-1", "1.0", "0x1", "一"])
def test_g2_judge_refuses_a_malformed_hash_check_count(tmp_path, text):
    """写了就要是非负整数：写坏了是证据不全，不拿它下结论。"""
    ev = with_checks(driver("add"), k2=text)
    out = judge(ev, tmp_path, "add")
    assert (out.code, out.cls) == INCOMPLETE, text_of(out)
    assert "case n5000 的 hash_checks 要写非负整数" in text_of(out)


def test_g2_judge_only_judges_the_hash_check_count_of_statements_that_ran(tmp_path):
    """被驱动自己拒掉的语句（核对看到的就是被拒的那一次）与没跑的语句：这个键不影响结论。"""
    ev = driver("add", mismatched={2}, skipped=[3, 4, 5])
    with_checks(ev, k1="1", k2="1", k3="0", k4="9")
    ev.meta["case.2.assembled_elf_hash"] = hash_text(9)
    out = judge(ev, tmp_path, "add")
    assert (out.code, out.cls) == PRECONDITION, text_of(out)


def test_g2_judge_does_not_call_a_guard_refusal_before_the_hash_check_a_check_miscount(tmp_path):
    """守卫在核对之前就拒了（比如指针没对齐）：核对一次发射也没看到是应当的，不是核对没挂上。

    这条语句记 refused:<码>、核对 0 次：判 BLOCKED other（守卫拒绝），不因 0 次再判 FAIL；
    只有跑成功的语句看这个数。
    """
    ev = driver("add", refused={2: "misaligned"}, skipped=[3, 4, 5])
    with_checks(ev, k1="1", k2="0")
    out = judge(ev, tmp_path, "add")
    assert (out.code, out.cls) == OTHER, text_of(out)


def test_g2_judge_ignores_the_hash_check_count_on_a_copy_gate(tmp_path, tiny):
    """往返不发 kernel、没有核对：驱动不写这个键；写了也不判（那一关的语句不是 kernel 语句）。"""
    ev = with_checks(driver("roundtrip"), k1="0", k2="3")
    out = judge(ev, tmp_path, "roundtrip")
    assert (out.code, out.cls) == (0, "ok"), text_of(out)


def test_g2_judge_reports_special_values_without_judging_them(tmp_path):
    ev = driver("add")
    words = common.unpack_words(ev.files["special.out"])
    flushed = [
        0 if common.value_class(word) == "subnormal" else word for word in words
    ]  # 设备把次正规数刷成了 0
    assert flushed != words
    nans = [i for i, word in enumerate(flushed) if common.value_class(word) == "nan"]
    flushed[nans[0]] = 0x7FC1  # NaN 的载荷不同不算不同
    flushed[nans[-1]] = 0x3F80  # NaN 变成有限数就是不同
    ev.files["special.out"] = common.pack_words(flushed)
    out = judge(ev, tmp_path, "add")
    assert (out.code, out.cls) == (0, "ok")  # 不挂对错
    (line,) = (line for line in out.lines if "case special" in line)
    differing = sum(1 for a, b in zip(words, flushed, strict=True) if a != b and (a, b) != (0x7FC0, 0x7FC1))
    assert f"不同 {differing} 个" in line and "不挂对错" in line and "subnormal" in line and "nan" in line


# ---- roundtrip ----


def test_roundtrip_passes_and_reports_each_case_without_a_hash(tmp_path, tiny):
    out = judge(driver("roundtrip"), tmp_path, "roundtrip")
    assert (out.code, out.cls) == (0, "ok")
    assert "case bf16_4096：发射计数 100→100（期望 +0）" in text_of(out) and "elf_hash" not in text_of(out)


@pytest.mark.parametrize("word", ["no", "yes"])
def test_roundtrip_passes_whichever_allow_pending_word_the_device_was_opened_with(tmp_path, tiny, word):
    # 往返不涉及 kernel：放行 pending 的开关与它无关。torch-dope 开设备不带这个开关（记 no），
    # 别的驱动可能带了（记 yes）；两种往返证据都不该被判成违反合同
    ev = driver("roundtrip")
    set_meta(allow_pending=word)(ev)
    out = judge(ev, tmp_path, "roundtrip")
    assert (out.code, out.cls) == (0, "ok"), text_of(out)
    assert "contract_violation" not in text_of(out)


def test_roundtrip_with_a_garbled_allow_pending_word_is_still_broken_evidence(tmp_path, tiny):
    ev = driver("roundtrip")
    set_meta(allow_pending="maybe")(ev)
    out = judge(ev, tmp_path, "roundtrip")
    assert (out.code, out.cls) == INCOMPLETE, text_of(out)
    assert "allow_pending 要写 yes 或 no" in text_of(out)


def test_the_allowed_allow_pending_words_of_the_other_gates_are_unchanged():
    # 往返关放宽，加法关仍只收 no（torch-dope 里没有放行 pending 的口），kabi 类的关口仍只收 yes
    assert ADD.allow_pending == ("no",)
    assert ROUNDTRIP.allow_pending == ("no", "yes")
    import judge_eager_g1 as g1

    assert g1.GATES["n1"].allow_pending == ("yes",)
    # 缺省不变：kabi 类的关口从计划里造，也是 yes
    assert common.driver_gate("kabi-like", ()).allow_pending == ("yes",)


def test_roundtrip_a_flipped_byte_is_a_numeric_mismatch(tmp_path, tiny):
    ev = driver("roundtrip")
    flip(ev, "bf16_4096.out", 4000)
    out = judge(ev, tmp_path, "roundtrip")
    assert (out.code, out.cls) == NUMERIC and "bf16_4096" in out.note and "字节 4000" in out.note
    assert "1/4096" in out.note  # 4096 个字节里恰有一个不同


def test_roundtrip_that_launches_a_kernel_is_a_behavior_mismatch(tmp_path, tiny):
    out = judge(driver("roundtrip", launches=[0, 1, 0, 0]), tmp_path, "roundtrip")
    assert (out.code, out.cls) == BEHAVIOR and "bf16_4096" in out.note and "期望 0" in out.note


@pytest.mark.parametrize(
    "source", [bytes(4096), bytes(i % 2 for i in range(4096))], ids=["all zero", "two values"]
)
def test_roundtrip_sources_that_prove_nothing_are_not_judged(tmp_path, tiny, source):
    ev = driver("roundtrip")
    ev.files["bf16_4096.in0"] = ev.files["bf16_4096.out"] = source
    out = judge(ev, tmp_path, "roundtrip")
    assert (out.code, out.cls) == PRECONDITION and "bf16_4096" in out.note


@pytest.mark.parametrize(("name", "size"), [("bf16_2", 2), ("float32_4", 4)])
def test_roundtrip_a_tiny_source_of_zeros_is_not_judged_either(tmp_path, tiny, name, size):
    """小块没有「取值种类」可数，只靠「不能全是 0」这一条：设备内存刚分出来多半是 0。"""
    ev = driver("roundtrip")
    ev.files[f"{name}.in0"] = ev.files[f"{name}.out"] = bytes(size)
    out = judge(ev, tmp_path, "roundtrip")
    assert (out.code, out.cls) == PRECONDITION and name in out.note and "全是 0" in out.note


def test_roundtrip_reports_the_bytes_that_went_through_the_device(tmp_path, tiny):
    out = judge(driver("roundtrip"), tmp_path, "roundtrip")
    assert (out.code, out.cls) == (0, "ok"), text_of(out)
    assert "case bf16_4096：" in text_of(out) and "上传 +4096 字节、下载 +4096 字节" in text_of(out)
    assert "case float32_8192：" in text_of(out) and "上传 +8192 字节、下载 +8192 字节" in text_of(out)


@pytest.mark.parametrize(
    ("direction", "after", "word"),
    [
        ("upload", 0, "upload_bytes"),  # 一个全在主机上做的往返：设备层一个字节也没搬
        ("download", 0, "download_bytes"),
        ("upload", 4096, "upload_bytes"),  # 多搬了（比如多拷了一遍）
        ("download", 11808, "download_bytes"),
    ],
    ids=["no upload", "no download", "extra upload", "extra download"],
)
def test_a_roundtrip_whose_bytes_did_not_go_through_the_device_is_a_behavior_mismatch(
    tmp_path, tiny, direction, after, word
):
    ev = driver("roundtrip")
    before = int(ev.meta[f"case.1.{direction}_before"])  # case 1 是 bf16_2：期望搬 2 字节
    ev.meta[f"case.1.{direction}_after"] = str(before + after)
    out = judge(ev, tmp_path, "roundtrip")
    assert (out.code, out.cls) == BEHAVIOR and "case bf16_2" in out.note, text_of(out)
    assert f"{word} 涨了 {after}，期望 2" in out.note and "字节没有走设备" in out.note


@pytest.mark.parametrize("part", ["upload_before", "upload_after", "download_before", "download_after"])
def test_a_roundtrip_statement_without_its_byte_readings_is_incomplete_evidence(tmp_path, tiny, part):
    ev = driver("roundtrip")
    del ev.meta[f"case.2.{part}"]
    out = judge(ev, tmp_path, "roundtrip")
    assert (out.code, out.cls) == INCOMPLETE and f"meta.txt 缺 case.2 的 {part}" in out.note


@pytest.mark.parametrize("text", ["abc", "-1", "", "1.5"])
def test_byte_readings_that_are_not_counts_are_incomplete_evidence(tmp_path, tiny, text):
    ev = driver("roundtrip")
    ev.meta["case.2.download_after"] = text
    out = judge(ev, tmp_path, "roundtrip")
    assert (out.code, out.cls) == INCOMPLETE and "case bf16_4096 的 download_after 要是非负整数" in out.note


def test_byte_readings_cannot_go_backwards(tmp_path, tiny):
    ev = driver("roundtrip")
    ev.meta["case.2.upload_after"] = str(int(ev.meta["case.2.upload_before"]) - 1)
    out = judge(ev, tmp_path, "roundtrip")
    assert (
        out.code,
        out.cls,
    ) == INCOMPLETE and "case bf16_4096 的 upload_after 比 upload_before 小" in out.note


def test_a_stopped_or_skipped_roundtrip_statement_needs_no_byte_readings(tmp_path, tiny):
    ev = driver("roundtrip", faulted={2: "device_fault"}, skipped=[3, 4])
    assert not any(key.startswith("case.2.upload") for key in ev.meta)
    out = judge(ev, tmp_path, "roundtrip")
    assert (out.code, out.cls) == DEVICE
    ev = driver("roundtrip", refused={2: "pool_exhausted"}, skipped=[3, 4])
    assert judge(ev, tmp_path, "roundtrip").cls == "other"


def test_a_broken_meta_txt_hides_the_fault_the_driver_recorded_and_that_is_incomplete_evidence(
    tmp_path, tiny
):
    # 往返关不发 kernel，故障只凭驱动记的；meta.txt 写坏了（驱动整份原子写，碰不到）就整条不读：判 BLOCKED，
    # 模块文档写明这一点，不假装读得出来
    ev = driver("roundtrip", faulted={3: "device_fault"}, skipped=[4])
    out = judge(ev, tmp_path, "roundtrip")
    assert (out.code, out.cls) == DEVICE
    ev.meta_tail = "case.4.na\n"  # 最后一行写到一半（没有等号）
    out = judge(ev, tmp_path, "roundtrip")
    assert (out.code, out.cls) == INCOMPLETE and "不是「键 = 值」" in out.note


@pytest.mark.parametrize("gate", ["roundtrip", "add"])
def test_without_a_meta_txt_whichever_gate_it_is_incomplete_evidence(tmp_path, tiny, gate):
    # eager.open 抛异常时驱动不写 meta.txt：判卷判 BLOCKED evidence_incomplete，以驱动末行的类为准
    directory = tmp_path / "evidence"
    directory.mkdir()
    chosen = g2.GATES[gate]
    out = chosen.run(directory, common.Options(require=chosen.items))
    assert (out.code, out.cls) == INCOMPLETE, text_of(out)
    assert "没有 meta.txt" in out.note and "meta.txt" not in [path.name for path in directory.iterdir()]


def test_the_add_gate_does_not_ask_for_byte_readings(tmp_path):
    ev = driver("add")
    assert not any("upload" in key for key in ev.meta)
    assert judge(ev, tmp_path, "add").cls == "ok"


# ---- roundtrip 的视图类 case：起址不对齐、长度为奇数 ----


@pytest.fixture
def views(monkeypatch):
    """往返关换成：两条小的整块往返，加真表里的全部视图类 case（它们本来就小）。"""
    plain = tuple(
        common.Case(name, kind="copy", nbytes=size, launches=0)
        for name, size in (("bf16_2", 2), ("float32_4", 4))
    )
    monkeypatch.setitem(g2.GATES, "roundtrip", dataclasses.replace(ROUNDTRIP, cases=(*plain, *g2.VIEW_CASES)))


def view_case(name: str) -> tuple[int, common.Case]:
    """视图类 case 在当前关口表里的序号（从 1 起，meta.txt 的 case.<k>）与表项。"""
    cases = g2.GATES["roundtrip"].cases
    k = next(i for i, case in enumerate(cases, 1) if case.name == name)
    return k, cases[k - 1]


def test_g2_judge_compares_the_whole_tensor_in_view_cases_bitwise(tmp_path, views):
    """视图类 case 比整块：写的那一段、视图两侧紧挨着的字节、整块的头与尾，逐位都要对，错在哪个位置都红。"""
    out = judge(driver("roundtrip"), tmp_path, "roundtrip")
    assert (out.code, out.cls) == (0, "ok"), text_of(out)
    _, case = view_case("unaligned_bf16_31_1000")  # 整块 8192 字节，视图自字节 62 起 2000 字节
    assert (case.block, case.offset, case.nbytes) == (8192, 62, 2000)
    assert f"case {case.name}：" in text_of(out) and "整块 8192 字节" in text_of(out)
    for index in (
        0,
        case.offset - 1,
        case.offset,
        case.offset + case.nbytes - 1,
        case.offset + case.nbytes,
        8191,
    ):
        ev = driver("roundtrip")
        flip(ev, f"{case.name}.out", index)
        out = judge(ev, tmp_path, "roundtrip")
        assert (out.code, out.cls) == NUMERIC, (index, text_of(out))
        assert case.name in out.note and f"字节 {index}，" in out.note and "1/8192" in out.note


@pytest.mark.parametrize(
    ("name", "side"),
    [
        ("unaligned_bf16_1_1", "before"),
        ("unaligned_bf16_1_1", "after"),
        ("unaligned_float32_33_1000", "before"),
        ("unaligned_float32_33_1000", "after"),
        ("unaligned_uint8_1_63", "before"),
        ("unaligned_uint8_1_63", "after"),
        ("odd_uint8_65", "after"),
    ],
)
def test_g2_judge_flags_a_clobbered_neighbour_as_numeric_mismatch(tmp_path, views, name, side):
    """视图两侧的字节被碰（一次搬运多写了凑整的零头）：整块不一样，判 FAIL numeric_mismatch。

    说明点出在视图的哪一侧。
    """
    _, case = view_case(name)
    index = case.offset - 1 if side == "before" else case.offset + case.nbytes
    ev = driver("roundtrip")
    flip(ev, f"{name}.out", index)
    out = judge(ev, tmp_path, "roundtrip")
    assert (out.code, out.cls) == NUMERIC and name in out.note, text_of(out)
    assert f"字节 {index}，" in out.note and ("视图前面" if side == "before" else "视图后面") in out.note


@pytest.mark.parametrize("where", ["first", "last"])
def test_g2_judge_flags_a_view_that_was_not_written_to_its_start_or_end(tmp_path, views, where):
    """起头或末尾少写（视图里第一个或最后一个字节还是写之前的哨兵）：整块不一样，说明点出在视图里。"""
    _, case = view_case("unaligned_float32_31_1000")
    index = case.offset if where == "first" else case.offset + case.nbytes - 1
    ev = driver("roundtrip")
    flip(ev, f"{case.name}.out", index)
    out = judge(ev, tmp_path, "roundtrip")
    assert (out.code, out.cls) == NUMERIC and f"字节 {index}，" in out.note and "视图里" in out.note


def test_g2_judge_flags_a_view_read_back_that_differs_from_what_was_written(tmp_path, views):
    """读视图自己读回来的字节（下载也从不对齐的起址起）与写进去的不同：整块对，照样判 numeric_mismatch。"""
    _, case = view_case("unaligned_float32_31_1000")
    ev = driver("roundtrip")
    flip(ev, f"{case.name}.view", 100)
    out = judge(ev, tmp_path, "roundtrip")
    assert (out.code, out.cls) == NUMERIC and case.name in out.note, text_of(out)
    assert "读视图自己" in out.note and "字节 100，" in out.note


def test_g2_judge_lists_a_wrong_view_read_back_even_when_the_whole_read_back_is_wrong_too(tmp_path, views):
    """整块读回不对（视图前一个字节被碰），读视图自己读回的也不对：两条都列，不因前一条就不看后一条。

    末行取第一条（整块读回）；读视图自己的那条在报告里，这样「两次读回都坏」与「只有整块坏」看得出区别。
    """
    _, case = view_case("unaligned_float32_31_1000")
    ev = driver("roundtrip")
    flip(ev, f"{case.name}.out", case.offset - 1)
    flip(ev, f"{case.name}.view", 100)
    out = judge(ev, tmp_path, "roundtrip")
    assert (out.code, out.cls) == NUMERIC and "整块读回" in out.note and "视图前面" in out.note, text_of(out)
    assert f"case {case.name}，读视图自己" in text_of(out) and "字节 100，" in text_of(out)


@pytest.mark.parametrize(
    ("direction", "grew"),
    [
        ("upload", 8192),
        ("download", 8192),
        ("upload", 2001),
        ("download", 1999),
        ("upload", 0),
        ("download", 0),
    ],
    ids=["whole upload", "whole download", "one byte over", "one byte short", "no upload", "no download"],
)
def test_g2_judge_flags_a_view_case_whose_byte_counts_differ_from_the_view_span(
    tmp_path, views, direction, grew
):
    """视图类 case 的字节数按视图的字节范围核（零头不凑整），不是整块张量的字节数。

    多搬、少搬、凑整都判 behavior_mismatch。
    """
    k, case = view_case("unaligned_bf16_31_1000")  # 视图 2000 字节，整块 8192 字节
    ev = driver("roundtrip")
    assert int(ev.meta[f"case.{k}.{direction}_after"]) - int(ev.meta[f"case.{k}.{direction}_before"]) == 2000
    ev.meta[f"case.{k}.{direction}_after"] = str(int(ev.meta[f"case.{k}.{direction}_before"]) + grew)
    out = judge(ev, tmp_path, "roundtrip")
    assert (out.code, out.cls) == BEHAVIOR and f"case {case.name}" in out.note, text_of(out)
    assert f"{direction}_bytes 涨了 {grew}，期望 2000" in out.note


@pytest.mark.parametrize("suffix", ["want", "out", "view"])
def test_a_view_case_needs_its_want_out_and_view_files(tmp_path, views, suffix):
    ev = driver("roundtrip")
    del ev.files[f"unaligned_uint8_1_63.{suffix}"]
    out = judge(ev, tmp_path, "roundtrip")
    assert (out.code, out.cls) == INCOMPLETE and f"证据文件 unaligned_uint8_1_63.{suffix} 缺" in out.note


@pytest.mark.parametrize(
    ("suffix", "length", "needed"),
    [("out", 63, 4096), ("want", 63, 4096), ("view", 4096, 63), ("in0", 4096, 63)],
    ids=[
        "out of the view's length",
        "want of the view's length",
        "view of the block's length",
        "in0 of the block",
    ],
)
def test_a_view_case_checks_each_file_for_its_own_length(tmp_path, views, suffix, length, needed):
    """整块的两个文件（want、out）是整块那么长，视图的两个（in0、view）是视图那么长：不对是证据不全。"""
    ev = driver("roundtrip")
    ev.files[f"unaligned_uint8_1_63.{suffix}"] = ev.files[f"unaligned_uint8_1_63.{suffix}"][:length].ljust(
        length, b"\x01"
    )
    out = judge(ev, tmp_path, "roundtrip")
    assert (out.code, out.cls) == INCOMPLETE and f"有 {length} 字节，要 {needed}" in out.note, text_of(out)


def test_g2_judge_refuses_a_want_that_does_not_carry_the_written_segment_at_the_declared_offset(
    tmp_path, views
):
    """整块应有的字节里，表里记的偏移处要就是写进视图的那一段：偏了，说明驱动没在这个起址上写，对不上，不下结论。"""
    _, case = view_case("unaligned_bf16_31_1000")
    ev = driver("roundtrip")
    want, segment = bytearray(ev.files[f"{case.name}.want"]), ev.files[f"{case.name}.in0"]
    want[case.offset - 2 : case.offset - 2 + len(segment)] = segment  # 那一段挪早了一个元素（2 字节）
    ev.files[f"{case.name}.want"] = ev.files[f"{case.name}.out"] = bytes(want)
    out = judge(ev, tmp_path, "roundtrip")
    assert (out.code, out.cls) == INCOMPLETE and case.name in out.note and "对不上" in out.note, text_of(out)


@pytest.mark.parametrize("where", ["first", "middle", "last"])
def test_g2_judge_refuses_a_want_that_differs_from_the_written_segment_in_a_single_byte(
    tmp_path, views, where
):
    """want 在偏移处那一段只有一个字节与写进视图的（in0）不同——段头、段中、段尾——也对不上，不下结论。

    只比头一个字节会放过段中与段尾：整段比。out 随 want 一起改，免得先落在数值不对上；改成的字节不是 0，
    也不等于原来的那个。
    """
    _, case = view_case("unaligned_bf16_31_1000")
    index = case.offset + {"first": 0, "middle": case.nbytes // 2, "last": case.nbytes - 1}[where]
    ev = driver("roundtrip")
    for suffix in ("want", "out"):
        data = bytearray(ev.files[f"{case.name}.{suffix}"])
        data[index] = data[index] % 255 + 1
        ev.files[f"{case.name}.{suffix}"] = bytes(data)
    out = judge(ev, tmp_path, "roundtrip")
    assert (out.code, out.cls) == INCOMPLETE and case.name in out.note and "对不上" in out.note, text_of(out)


@pytest.mark.parametrize("region", ["before", "after"])
def test_g2_judge_does_not_trust_a_sentinel_with_a_zero_byte(tmp_path, views, region):
    """哨兵里有 0 字节：被零盖掉就看不出来（设备内存刚分出来多半是 0），不下结论。"""
    _, case = view_case("unaligned_float32_31_1000")
    index = case.offset - 1 if region == "before" else case.offset + case.nbytes
    ev = driver("roundtrip")
    for suffix in ("want", "out"):
        data = bytearray(ev.files[f"{case.name}.{suffix}"])
        data[index] = 0
        ev.files[f"{case.name}.{suffix}"] = bytes(data)
    out = judge(ev, tmp_path, "roundtrip")
    assert (out.code, out.cls) == PRECONDITION and case.name in out.note and "哨兵" in out.note, text_of(out)


def test_g2_judge_does_not_judge_a_written_segment_of_zeros(tmp_path, views):
    _, case = view_case("unaligned_uint8_1_63")
    ev = driver("roundtrip")
    want = bytearray(ev.files[f"{case.name}.want"])
    want[case.offset : case.offset + case.nbytes] = bytes(case.nbytes)
    ev.files[f"{case.name}.in0"] = ev.files[f"{case.name}.view"] = bytes(case.nbytes)
    ev.files[f"{case.name}.want"] = ev.files[f"{case.name}.out"] = bytes(want)
    out = judge(ev, tmp_path, "roundtrip")
    assert (out.code, out.cls) == PRECONDITION and case.name in out.note and "全是 0" in out.note


@pytest.mark.parametrize("part", ["upload_before", "upload_after", "download_before", "download_after"])
def test_a_view_case_statement_without_its_byte_readings_is_incomplete_evidence(tmp_path, views, part):
    k, _ = view_case("odd_uint8_63")
    ev = driver("roundtrip")
    del ev.meta[f"case.{k}.{part}"]
    out = judge(ev, tmp_path, "roundtrip")
    assert (out.code, out.cls) == INCOMPLETE and f"meta.txt 缺 case.{k} 的 {part}" in out.note


def test_a_stopped_view_statement_needs_no_whole_block_files(tmp_path, views):
    """出了故障的视图类语句只要 in0（先于上传落盘）；后面没跑的记 skipped。"""
    k, case = view_case("unaligned_bf16_33_1")
    later = range(k + 1, len(g2.GATES["roundtrip"].cases) + 1)
    ev = driver("roundtrip", faulted={k: "device_fault"}, skipped=list(later))
    assert f"{case.name}.in0" in ev.files and f"{case.name}.out" not in ev.files
    out = judge(ev, tmp_path, "roundtrip")
    assert (out.code, out.cls) == DEVICE and case.name in text_of(out)


def test_g2_judge_reports_the_view_geometry_for_each_view_case(tmp_path, views):
    out = judge(driver("roundtrip"), tmp_path, "roundtrip")
    text = text_of(out)
    assert "case odd_uint8_4095：" in text and "整块 4096 字节里自字节 0 起的 4095 字节" in text
    assert "case unaligned_float32_33_1：" in text and "整块 16384 字节里自字节 132 起的 4 字节" in text
    assert "上传 +4 字节、下载 +4 字节（期望各 +4）" in text


def test_roundtrip_has_no_elf_hash_item(tmp_path, tiny, capsys):
    directory = place(driver("roundtrip"), tmp_path)
    assert g2.main(["--gate", "roundtrip", str(directory), "--require", ",".join(common.ITEMS_KERNEL)]) == 2
    shown = capsys.readouterr().out
    assert "不认识的项名" in shown and "elf_hash" in shown


ROWS = [
    pytest.param(
        "roundtrip", {}, flip_at("float32_8192.out"), NUMERIC, "float32_8192", id="roundtrip first byte"
    ),
    pytest.param(
        "roundtrip",
        {"refused": {2: "pool_exhausted"}},
        lambda ev: None,
        OTHER,
        "pool_exhausted",
        id="roundtrip refused",
    ),
    pytest.param(
        "roundtrip",
        {},
        lambda ev: ev.files.update({"bf16_2.out": b"\0"}),
        INCOMPLETE,
        "bf16_2.out",
        id="roundtrip size",
    ),
    pytest.param(
        "add", {}, flip_at("m64x1000.out", 3), NUMERIC, "m64x1000", id="add two-dimensional case flipped"
    ),
    pytest.param(
        "add",
        {},
        set_meta(allow_pending="yes"),
        CONTRACT,
        "allow_pending",
        id="add launched with allow_pending",
    ),
    pytest.param(
        "add",
        {},
        inj(1, "allow_pending no", "allow_pending yes"),
        CONTRACT,
        "日志里写的 allow_pending 是 yes",
        id="add one launch log says allow_pending yes",
    ),
    pytest.param(
        "add",
        {},
        set_meta(eager_current_is_same="no"),
        BEHAVIOR,
        "同一个设备层",
        id="add a second device layer",
    ),
    pytest.param(
        "add",
        {},
        lambda ev: ev.meta.pop("eager_current_is_same"),
        INCOMPLETE,
        "必过项被跳过：device_layer",
        id="add device layer not recorded",
    ),
    pytest.param(
        "add",
        {},
        lambda ev: ev.files.update({"special.out": ev.files["special.out"][:-1]}),
        INCOMPLETE,
        "special.out",
        id="special file of another length",
    ),
    pytest.param(
        "add",
        {},
        lambda ev: ev.files.update({"special.in0": b""}),
        INCOMPLETE,
        "special.in0",
        id="special file is empty",
    ),
    pytest.param(
        "add",
        {},
        set_meta(eager_current_is_same="maybe"),
        INCOMPLETE,
        "yes 或 no",
        id="device layer word is neither",
    ),
    pytest.param(
        "add", {"refused": {5: "pool_exhausted"}}, lambda ev: None, OTHER, "special", id="special refused"
    ),
    pytest.param(
        "add",
        {"rejected": {2: "program_area_exhausted"}},
        lambda ev: None,
        OTHER,
        "program_area_exhausted",
        id="add rejected after begin",
    ),
    pytest.param(
        "add",
        {"faulted": {2: "job_fault"}, "skipped": [3, 4, 5]},
        lambda ev: None,
        JOB,
        "发射 0002 的结局是 job_fault",
        id="add stopped at a job fault",
    ),
    pytest.param(
        "add",
        {"refused": {1: "address_not_baked"}, "skipped": [2, 3, 4, 5]},
        lambda ev: None,
        OTHER,
        "address_not_baked",
        id="add stopped at a guard refusal",
    ),
    pytest.param(
        "add",
        {"rejected": {4: "program_area_exhausted"}, "skipped": [5]},
        lambda ev: None,
        OTHER,
        "program_area_exhausted",
        id="add stopped before the special values",
    ),
    pytest.param(
        "roundtrip",
        {"faulted": {2: "device_fault"}, "skipped": [3, 4]},
        lambda ev: None,
        DEVICE,
        "往返不发 kernel，日志里没有发射记录",
        id="roundtrip stopped at a device fault",
    ),
    pytest.param(
        "roundtrip",
        {"refused": {1: "pool_exhausted"}, "skipped": [2, 3, 4]},
        lambda ev: None,
        OTHER,
        "pool_exhausted",
        id="roundtrip stopped at a refusal",
    ),
    pytest.param(
        "roundtrip",
        {"skipped": [4]},
        lambda ev: None,
        INCOMPLETE,
        "前面却没有记着拒绝或故障的语句",
        id="roundtrip skipped with no stop",
    ),
    pytest.param(
        "add",
        {},
        all_of(flip_at("n5000.out", 6), cut("add", 2)),
        NUMERIC,
        "n5000",
        id="add numeric mismatch, nothing recorded after",
    ),
    pytest.param(
        "add",
        {"faulted": {3: "job_fault"}},
        cut("add", 3),
        JOB,
        "发射 0003 的结局是 job_fault",
        id="add job fault, nothing recorded after",
    ),
    pytest.param(
        "add",
        {"refused": {1: "address_not_baked"}},
        cut("add", 1),
        OTHER,
        "address_not_baked",
        id="add guard refusal, nothing recorded after",
    ),
    pytest.param(
        "add",
        {"faulted": {1: "job_fault", 2: "device_fault"}, "skipped": [3, 4, 5]},
        lambda ev: None,
        DEVICE,
        "发射 0002 的结局是 device_fault",
        id="add job fault then device fault in the same journal",
    ),
    pytest.param(
        "roundtrip",
        {"faulted": {1: "job_fault", 2: "device_fault"}, "skipped": [3, 4]},
        lambda ev: None,
        DEVICE,
        "case bf16_4096：驱动记着这条语句出了设备级故障",
        id="roundtrip job fault then device fault recorded by the driver",
    ),
    pytest.param(
        "roundtrip",
        {"faulted": {1: "device_fault", 2: "job_fault"}, "skipped": [3, 4]},
        lambda ev: None,
        DEVICE,
        "case bf16_2：驱动记着这条语句出了设备级故障",
        id="roundtrip device fault then job fault recorded by the driver",
    ),
    pytest.param(
        "roundtrip",
        {"faulted": {2: "device_fault"}},
        cut("roundtrip", 2),
        DEVICE,
        "往返不发 kernel",
        id="roundtrip device fault, nothing recorded after",
    ),
    pytest.param(
        "roundtrip",
        {},
        all_of(flip_at("bf16_4096.out", 100), cut("roundtrip", 2)),
        NUMERIC,
        "bf16_4096",
        id="roundtrip flipped byte, nothing recorded after",
    ),
    pytest.param(
        "add",
        {},
        all_of(set_meta(status="NoDevice"), lambda ev: ev.meta.pop("launch_delta")),
        LIFECYCLE,
        "NoDevice",
        id="add status gate before launch_delta was written",
    ),
    pytest.param(
        "add",
        {"unfinished": {4}},
        lambda ev: None,
        INCOMPLETE,
        "这次发射的日志没写全",
        id="add launch done but not journaled",
    ),
    pytest.param(
        "add",
        {"rejected_unfinished": {4}},
        lambda ev: None,
        INCOMPLETE,
        "这次发射的日志没写全",
        id="add refusal not journaled",
    ),
    pytest.param(
        "add", {}, put_word("n5000.in0", 0, 0x0001), PRECONDITION, "n5000", id="add operand is a subnormal"
    ),
    pytest.param(
        "add",
        {"faulted": {3: "job_fault"}, "skipped": [4, 5]},
        lambda ev: None,
        JOB,
        "0003",
        id="add job fault in the journal",
    ),
    pytest.param(
        "add",
        {"faulted": {2: "device_fault"}, "skipped": [3, 4, 5]},
        lambda ev: None,
        DEVICE,
        "0002",
        id="add device fault in the journal",
    ),
    pytest.param("add", {}, set_meta(status="NoDevice"), LIFECYCLE, "NoDevice", id="add status"),
    pytest.param(
        "add", {}, set_meta(drt_version="0x04000000"), ENV, "0x04000000", id="add unknown DeviceRT word"
    ),
    pytest.param("roundtrip", {}, set_meta(status="NoDevice"), LIFECYCLE, "NoDevice", id="roundtrip status"),
    pytest.param(
        "roundtrip",
        {},
        set_meta(drt_version="0x04000000"),
        ENV,
        "0x04000000",
        id="roundtrip unknown DeviceRT word",
    ),
    pytest.param(
        "add",
        {},
        lambda ev: ev.files.update({f"special.{part}": bytes(7) for part in ("in0", "in1", "want", "out")}),
        INCOMPLETE,
        "2 的正整数倍",
        id="special files of an odd length",
    ),
]


@pytest.mark.parametrize(("gate", "kwargs", "damage", "expected", "needle"), ROWS)
def test_g2_failures_are_assigned_as_specified(tmp_path, tiny, gate, kwargs, damage, expected, needle):
    ev = driver(gate, **kwargs)
    damage(ev)
    out = judge(ev, tmp_path, gate)
    assert (out.code, out.cls) == expected, text_of(out)
    assert needle in out.note, out.note


SCENARIOS = {
    "pass": ({}, lambda ev: None, (), ("PASS", "ok", 0)),
    "dry run": ({"backend": "fake"}, lambda ev: None, ("--allow-fake",), ("PASS", "dry_run", 0)),
    "numeric mismatch": ({}, flip_at("n1024.out"), (), ("FAIL", "numeric_mismatch", 1)),
    "launch count": ({"launches": [1, 1, 2, 1, 1]}, lambda ev: None, (), ("FAIL", "behavior_mismatch", 1)),
    "pending image": (
        {},
        set_meta(allow_pending="yes"),
        (),
        ("FAIL", "contract_violation", 1),
    ),
    "elf hash": (
        {},
        set_meta(case__1__recorded_elf_hash="0x1 0x2"),
        (),
        ("BLOCKED", "evidence_incomplete", 2),
    ),
    "second device layer": ({}, set_meta(eager_current_is_same="no"), (), ("FAIL", "behavior_mismatch", 1)),
}


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_every_add_outcome_ends_with_a_verdict_line(tmp_path, name):
    kwargs, damage, extra, expected = SCENARIOS[name]
    ev = driver("add", **kwargs)
    damage(ev)
    result = run_cli(ev, tmp_path, "add", *extra)
    assert verdict(result) == expected, result.stdout


def test_the_script_runs_under_python_dash_I_ignoring_the_cwd(tmp_path):
    (tmp_path / "judge_eager_common.py").write_text(
        "raise SystemExit(99)\n", encoding="utf-8"
    )  # 当前目录里埋的同名文件
    directory = place(driver("add"), tmp_path)
    result = run_script(
        "judge_eager_g2.py", "--gate", "add", directory, "--require", ",".join(ADD.items), cwd=tmp_path
    )
    assert verdict(result) == ("PASS", "ok", 0)
    helped = run_script("judge_eager_g2.py", "--help", cwd=tmp_path)
    assert helped.returncode == 0 and "# 判定：" not in helped.stdout
