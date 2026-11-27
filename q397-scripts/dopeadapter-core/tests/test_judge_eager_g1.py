"""逐算子关口 G1 的判卷脚本（tools/judge_eager_g1.py 与共用的 tools/judge_eager_common.py）的测试。

两个关口：`g1a-1`（对照关：dort 副本里 jit_vadd 示例的输出）与 `n1`（Triton vadd 经新路线的位级关，
证据由驱动脚本写）。
合成证据都是现场造的单测夹具，不是验收证据（见 eager_evidence_fixtures.py）。
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
# 判卷脚本在 python3 -I 下自己加这条路径（见脚本开头），这里照同一个做法。
sys.path.append(str(TOOLS))

import judge_eager_common as common  # noqa: E402
import judge_eager_g1 as g1  # noqa: E402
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
    PRECONDITION,
    REJECTED_MESSAGE,
    VERDICT,
    Evidence,
    all_of,
    drop,
    edit,
    flip,
    flip_at,
    gone,
    hash_line,
    hash_pair,
    hash_text,
    inj,
    inj_both,
    launch_file,
    place,
    put_word,
    rejected_launch,
    run_script,
    set_meta,
    stopped_after,
    synth_driver,
    synth_g1a1,
    verdict,
    with_tail,
)

N1 = g1.GATES["n1"]
ALL_ARG = ",".join(common.ITEMS_KERNEL)
NO_HASH = ("backend", "evidence", "launches", "inputs", "outputs")


def judge(ev: Evidence, tmp_path: Path, gate: str = "n1", require=None, **options) -> common.Outcome:
    chosen = g1.GATES[gate]
    wanted = chosen.items if require is None else tuple(require)
    return chosen.run(place(ev, tmp_path), common.Options(require=wanted, **options))


def text_of(out: common.Outcome) -> str:
    return out.note + "\n" + "\n".join(out.lines)


def cli(*args, cwd=None) -> subprocess.CompletedProcess[str]:
    return run_script("judge_eager_g1.py", *args, cwd=cwd)


def run_cli(ev: Evidence, tmp_path: Path, gate: str = "n1", *extra: str) -> subprocess.CompletedProcess[str]:
    return cli("--gate", gate, place(ev, tmp_path), "--require", ",".join(g1.GATES[gate].items), *extra)


def build(gate: str, **kwargs) -> Evidence:
    """默认全对、带窗前记下的哈希的证据：基线是 PASS，损坏之后不是 PASS 才只可能是损坏的缘故。"""
    return synth_driver(N1, **kwargs) if gate == "n1" else synth_g1a1(**{"recorded": True, **kwargs})


def driver(**kwargs) -> Evidence:
    return synth_driver(N1, **kwargs)


# ---- 损坏证据的小工具 ----


def run_edit(old: str, new: str):
    return lambda ev: edit(ev, "run.txt", old, new)


def crlf_file(name: str):
    """把一个文件的换行换成 CRLF（meta.txt 在写盘时才生成，换在 meta_tail 的开关上）。"""

    def apply(ev: Evidence) -> None:
        if name == "meta.txt":
            ev.crlf_meta = True
        else:
            ev.files[name] = ev.files[name].replace(b"\n", b"\r\n")

    return apply


def drop_lines(name: str, prefix: bytes):
    def apply(ev: Evidence) -> None:
        ev.files[name] = b"\n".join(
            line for line in ev.files[name].split(b"\n") if not line.startswith(prefix)
        )

    return apply


# ---- 关口表的个数与大小 ----


def test_gate_tables_have_the_expected_sizes():
    cases = [(case.name, case.elements, case.launches) for case in N1.cases]
    assert cases == [("n1024", 1024, 1), ("n5000", 5000, 1), ("n103304", 103304, 1)]
    assert N1.items == ("backend", "evidence", "launches", "elf_hash", "inputs", "outputs")
    assert N1.conditional == ()  # n1 的 elf_hash 是必过项：镜像是我们自己装配的，窗前能在假后端上记下
    # 对照关的 ELF 是 dort 在会话里现编的、地址来自会话分配器，窗前记不下：elf_hash 是条件项，不是必过项
    assert g1.GATES["g1a-1"].items == NO_HASH and g1.GATES["g1a-1"].conditional == ("elf_hash",)
    assert g1.G1A1_SIZES == (1024, 5000, 103304)


# ---- 过：合成的 dort 证据 ----


@pytest.mark.parametrize("gate", ["n1", "g1a-1"])
def test_judge_passes_a_synthetic_dort_evidence_set(tmp_path, gate):
    result = run_cli(build(gate, recorded=True), tmp_path, gate)
    assert verdict(result) == ("PASS", "ok", 0)
    assert "跳过 0 项" in result.stdout.splitlines()[-1]
    assert f"关口 {gate}" in result.stdout


def test_g1a1_prints_the_readings_of_status_drt_and_the_fault_accessor(tmp_path):
    out = judge(synth_g1a1(recorded=True), tmp_path, "g1a-1")
    assert (out.code, out.cls) == (0, "ok")
    for reading in ("status=Success", "drt=0x03010101", "last_fault=none"):
        assert reading in out.note


def test_n1_prints_each_launch_hash_so_the_rehearsal_can_record_it(tmp_path):
    first, second = hash_pair(2)
    assert f"0x{first:x} 0x{second:x}" in "\n".join(judge(driver(), tmp_path).lines)


def test_a_recorded_hash_is_compared_as_a_number_not_as_text(tmp_path):
    ev = driver()
    first, second = hash_pair(1)
    ev.meta["case.1.recorded_elf_hash"] = f"0x{first:016x} 0X{second:016X}"
    assert judge(ev, tmp_path).cls == "ok"


# ---- 拒假后端、演练 ----


@pytest.mark.parametrize("gate", ["n1", "g1a-1"])
@pytest.mark.parametrize("backend", ["fake", "dort-native"])
def test_judge_refuses_evidence_from_the_fake_backend_as_backend_mismatch(tmp_path, gate, backend):
    assert verdict(run_cli(build(gate, backend=backend), tmp_path, gate)) == ("FAIL", "backend_mismatch", 1)


@pytest.mark.parametrize("gate", ["n1", "g1a-1"])
def test_allow_fake_gives_dry_run_not_pass(tmp_path, gate):
    good = run_cli(build(gate, backend="fake", recorded=True), tmp_path, gate, "--allow-fake")
    assert verdict(good) == ("PASS", "dry_run", 0)
    assert "（ok" not in good.stdout.splitlines()[-1]
    bad = build(gate, backend="fake", recorded=True)
    flip(bad, "n5000.out" if gate == "n1" else "sizes_n5000_out_cold.bin")
    result = run_cli(bad, tmp_path, gate, "--allow-fake")
    assert verdict(result) == ("BLOCKED", "dry_run", 2)  # 演练里算不过也不是窗口的 FAIL：真正的类写在补充里
    assert "numeric_mismatch" in result.stdout.splitlines()[-1]


@pytest.mark.parametrize("backend", ["stub", "dort-native", "Dort", "fake-2"])
@pytest.mark.parametrize("extra", [(), ("--allow-fake",)], ids=["plain", "allow-fake"])
@pytest.mark.parametrize("gate", ["n1", "g1a-1"])
def test_only_the_backend_named_fake_is_a_rehearsal_whatever_the_flags_say(tmp_path, gate, backend, extra):
    result = run_cli(build(gate, backend=backend), tmp_path, gate, *extra)
    assert verdict(result) == ("FAIL", "backend_mismatch", 1)  # 不是 PASS ok，也不是 dry_run
    assert repr(backend) in result.stdout
    out = judge(build(gate, backend=backend), tmp_path, gate, allow_fake=True)
    assert (out.code, out.cls) == (1, "backend_mismatch")
    assert f"跳过 {len(g1.GATES[gate].items)} 项" in out.note  # 没往下判：每个必过项都记成跳过


def test_an_empty_backend_name_is_refused_even_for_a_rehearsal(tmp_path):
    ev = driver()
    ev.meta["backend"] = ""
    for options in ({}, {"allow_fake": True}):
        out = judge(ev, tmp_path, **options)
        assert (out.code, out.cls) == (1, "backend_mismatch") and "''" in out.note


def test_allow_unknown_drt_waives_the_version_word_and_nothing_else(tmp_path):
    ev = build("n1")
    set_meta(status="NoDevice", drt_version="0x04000000")(ev)
    out = judge(ev, tmp_path, allow_unknown_drt=True)
    assert (out.code, out.cls) == LIFECYCLE and "NoDevice" in out.note  # 版本字放行了，状态不放
    shown = run_cli(ev, tmp_path, "n1", "--allow-unknown-drt")
    assert verdict(shown) == ("BLOCKED", "hardware_lifecycle_failure", 2)
    ev = build("g1a-1")
    run_edit("open device=0 status=Success drt=0x03010101", "open device=0 status=NoDevice drt=0x04000000")(
        ev
    )
    shown = run_cli(ev, tmp_path, "g1a-1", "--allow-unknown-drt")
    assert verdict(shown) == ("BLOCKED", "hardware_lifecycle_failure", 2)


def both_ways_gate() -> common.Gate:
    """放行开关写 yes 与 no 都收的关口（真关口只收一种）：单独验设备级的记录与逐次的日志怎么对账。"""
    return common.driver_gate("both-ways", N1.cases, allow_pending=("yes", "no"))


def judge_both_ways(ev: Evidence, tmp_path: Path) -> common.Outcome:
    gate = both_ways_gate()
    return gate.run(place(ev, tmp_path), common.Options(require=gate.items))


def test_a_device_level_switch_that_is_on_must_show_on_in_every_launch_log(tmp_path):
    ev = synth_driver(both_ways_gate())  # 设备级 yes（meta），每次发射的日志也写 yes
    assert (judge_both_ways(ev, tmp_path).code, judge_both_ways(ev, tmp_path).cls) == (0, "ok")
    inj(2, "allow_pending yes", "allow_pending no")(ev)  # 设备级开着，可第二次发射的日志写 no：对不上
    out = judge_both_ways(ev, tmp_path)
    assert (out.code, out.cls) == INCOMPLETE, text_of(out)
    for needle in ("发射 0002", "设备级", "yes", "no"):
        assert needle in text_of(out), needle


def test_a_launch_that_carries_its_own_switch_is_legal_when_the_device_level_one_is_off(tmp_path):
    ev = synth_driver(both_ways_gate())
    set_meta(allow_pending="no")(ev)  # 设备级关着；日志里写 yes 的是发射自己带了开关（两者取「或」）
    out = judge_both_ways(ev, tmp_path)
    assert (out.code, out.cls) == (0, "ok"), text_of(out)
    assert "设备级 no" in text_of(out) and "yes × 3" in text_of(out)


def test_the_report_says_what_the_device_level_switch_was_and_what_each_launch_wrote(tmp_path):
    out = judge(driver(), tmp_path)
    assert (out.code, out.cls) == (0, "ok")
    assert "allow_pending：设备级 yes" in text_of(out) and "发射日志逐次写的：yes × 3" in text_of(out)
    ev = driver()
    inj(2, "allow_pending yes", "allow_pending no")(ev)  # 一次写 no：报告里分开数
    assert "yes × 2、no × 1" in text_of(judge(ev, tmp_path))


def test_both_hashes_of_the_recorded_pair_are_compared(tmp_path):
    first, second = hash_pair(1)
    for text in (f"0x{first:x} 0x1", f"0x1 0x{second:x}", f"0x{second:x} 0x{first:x}"):  # 只改一个、对调
        ev = driver()
        ev.meta["case.1.recorded_elf_hash"] = text
        out = judge(ev, tmp_path)
        assert (out.code, out.cls) == INCOMPLETE and "case n1024 发射 0001 的 elf_hash" in text_of(out), text
    for text in (f"0x{first:x} 0x1", f"0x1 0x{second:x}"):  # 对照关一样：地址相同、只有一个哈希不同也是 FAIL
        ev = build("g1a-1")
        ev.meta["case.1.recorded_elf_hash"] = text
        out = judge(ev, tmp_path, "g1a-1")
        assert (out.code, out.cls) == BEHAVIOR and "n1024 的 elf_hash" in out.note, text


# ---- 失败归类固定：逐类造证据 ----

PTR = "x_ptr 0xc0000000 2048"
END_OK = "end status=Success last_fault=none"
FAILURE_CLASSES = [
    # ---- n1：内容 ----
    pytest.param("n1", {}, flip_at("n5000.out", 4), NUMERIC, "n5000", id="n1 output bit flipped"),
    pytest.param(
        "n1", {}, flip_at("n103304.out", 206607), NUMERIC, "n103304", id="n1 last byte of the last element"
    ),
    # ---- n1：本该被守卫拒的发射没被拒（发射记录里能看出来） ----
    pytest.param(
        "n1", {}, inj(1, PTR, "x_ptr 0xc0000020 2048"), CONTRACT, "misaligned", id="n1 pointer misaligned"
    ),
    pytest.param(
        "n1",
        {},
        inj(1, "n_elements 1024", "n_elements 1000"),
        CONTRACT,
        "extent_mismatch",
        id="n1 n changed, extent did not follow",
    ),
    pytest.param(
        "n1",
        {},
        inj(1, "kabi_write 0x11c8 0x400", "kabi_write 0x11c8 0x3ff"),
        CONTRACT,
        "kabi_write_mismatch",
        id="n1 write table disagrees with the argument",
    ),
    pytest.param("n1", {}, inj(1, "grid 1 1 1", "grid 0 1 1"), CONTRACT, "grid_mismatch", id="n1 grid"),
    pytest.param(
        "n1",
        {},
        inj(1, "csr past_kv_cur_seq_len 1", "csr past_kv_cur_seq_len 0"),
        CONTRACT,
        "bad_csr",
        id="n1 csr 0",
    ),
    pytest.param(
        "n1",
        {},
        inj(2, "jobs_done 1", "jobs_done 0", "out.txt"),
        BEHAVIOR,
        "jobs_done",
        id="n1 successful launch finished fewer jobs than it submitted",
    ),
    pytest.param(
        "n1",
        {},
        inj(2, "jobs_done 1", "jobs_done 2", "out.txt"),
        BEHAVIOR,
        "jobs_done",
        id="n1 successful launch finished more jobs than it submitted",
    ),
    pytest.param(
        "n1",
        {},
        inj(2, "jobs_done 1", "jobs_done many", "out.txt"),
        BEHAVIOR,
        "jobs_done",
        id="n1 jobs_done is not a number",
    ),
    pytest.param(
        "n1",
        {},
        inj(2, "dope_abi 2", "dope_abi 1", "abi.txt"),
        CONTRACT,
        "dope_abi",
        id="n1 unknown ABI version",
    ),
    pytest.param(
        "n1",
        {},
        inj(2, "i32 n_elements", "u32 n_elements"),
        CONTRACT,
        "scalar_mismatch",
        id="n1 argument kinds",
    ),
    # ---- n1：不该被拒的被守卫同步拒绝（设备没被碰过） ----
    pytest.param(
        "n1", {"refused": {1: "misaligned"}}, lambda ev: None, OTHER, "设备没被碰过", id="n1 refused"
    ),
    # ---- n1：设备与生命周期 ----
    pytest.param("n1", {}, set_meta(status="NoDevice"), LIFECYCLE, "NoDevice", id="n1 status"),
    pytest.param(
        "n1", {}, set_meta(drt_version="0x04000000"), ENV, "0x04000000", id="n1 unknown DeviceRT word"
    ),
    pytest.param("n1", {}, set_meta(drt_version="-"), ENV, "读不到", id="n1 unreadable DeviceRT word"),
    # 故障按设备层写得出来的样子造：那一次计数不动、日志里有它一条故障，驱动记成故障、后面的没跑
    pytest.param(
        "n1",
        {"faulted": {2: "job_fault"}, "skipped": [3]},
        lambda ev: None,
        JOB,
        "0002",
        id="n1 job fault",
    ),
    pytest.param(
        "n1",
        {"faulted": {2: "device_fault"}, "skipped": [3]},
        lambda ev: None,
        DEVICE,
        "0002",
        id="n1 device fault",
    ),
    # ---- n1：发射计数、形态、哈希、证据 ----
    pytest.param("n1", {"launches": [1, 2, 1]}, lambda ev: None, BEHAVIOR, "n5000", id="n1 two launches"),
    pytest.param("n1", {"launches": [0, 1, 1]}, lambda ev: None, BEHAVIOR, "n1024", id="n1 silent fallback"),
    pytest.param("n1", {}, inj_both(1, "form K", "form A"), CONTRACT, "abi_mismatch", id="n1 form not K"),
    pytest.param(
        "n1", {}, set_meta(case__2__recorded_elf_hash="0x1 0x2"), INCOMPLETE, "n5000", id="n1 recorded hash"
    ),
    pytest.param(
        "n1", {}, set_meta(launch_delta="7"), INCOMPLETE, "launch_delta", id="n1 launch_delta disagrees"
    ),
    pytest.param("n1", {}, drop("n5000.in1"), INCOMPLETE, "n5000.in1", id="n1 input file missing"),
    pytest.param(
        "n1",
        {},
        lambda ev: ev.files.update({"n1024.out": b"\0"}),
        INCOMPLETE,
        "n1024.out",
        id="n1 wrong size",
    ),
    pytest.param(
        "n1", {}, drop(launch_file(3, "out.txt")), INCOMPLETE, "没有结束", id="n1 launch never finished"
    ),
    pytest.param(
        "n1", {}, set_meta(gate="roundtrip"), INCOMPLETE, "roundtrip", id="n1 evidence of another gate"
    ),
    pytest.param(
        "n1",
        {},
        gone(3),
        INCOMPLETE,
        "日志里只找到 0 条成功的发射记录",
        id="n1 journal has fewer launches than the counters",
    ),
    pytest.param(
        "n1", {}, put_word("n1024.in0", 0, 0x0001), PRECONDITION, "n1024", id="n1 operand is a subnormal"
    ),
    pytest.param(
        "n1",
        {},
        all_of(flip_at("n5000.want", 6), flip_at("n5000.out", 6)),
        INCOMPLETE,
        "参照",
        id="n1 want disagrees",
    ),
    # ---- g1a-1 ----
    pytest.param(
        "g1a-1", {}, flip_at("sizes_n5000_out_cold.bin", 8), NUMERIC, "n5000", id="g1a-1 cold output flipped"
    ),
    pytest.param(
        "g1a-1", {}, flip_at("sizes_n103304_out_hit.bin", 206607), NUMERIC, "n103304", id="g1a-1 hit output"
    ),
    pytest.param(
        "g1a-1",
        {},
        run_edit("open device=0 status=Success", "open device=0 status=NoDevice"),
        LIFECYCLE,
        "NoDevice",
        id="g1a-1 status",
    ),
    pytest.param(
        "g1a-1", {}, run_edit("drt=0x03010101", "drt=0x04000000"), ENV, "0x04000000", id="g1a-1 unknown word"
    ),
    pytest.param(
        "g1a-1", {}, run_edit("drt=0x03010101", "drt=unreadable"), ENV, "读不到", id="g1a-1 unreadable word"
    ),
    pytest.param(
        "g1a-1",
        {},
        run_edit(END_OK, END_OK.replace("none", "device_level")),
        DEVICE,
        "last_fault",
        id="g1a-1 device",
    ),
    pytest.param(
        "g1a-1", {}, run_edit(END_OK, END_OK.replace("none", "job_level")), JOB, "last_fault", id="g1a-1 job"
    ),
    pytest.param(
        "g1a-1", {}, run_edit("deployed=2", "deployed=3"), BEHAVIOR, "n5000", id="g1a-1 resident count"
    ),
    pytest.param(
        "g1a-1", {}, drop_lines("run.txt", b"size n=103304"), INCOMPLETE, "103304", id="g1a-1 a size missing"
    ),
    pytest.param(
        "g1a-1", {}, run_edit("result = PASS\n", ""), INCOMPLETE, "result", id="g1a-1 run.txt not finished"
    ),
    pytest.param(
        "g1a-1",
        {},
        all_of(
            run_edit("class = ok", "class = numeric_mismatch"),
            run_edit("code = 0", "code = 1"),
            run_edit("result = PASS", "result = FAIL"),
        ),
        NUMERIC,
        "跑作业的程序",
        id="g1a-1 the example said FAIL",
    ),
    pytest.param(
        "g1a-1",
        {},
        all_of(
            run_edit("class = ok", "class = env_blocked"),
            run_edit("code = 0", "code = 2"),
            run_edit("result = PASS", "result = BLOCKED"),
        ),
        ENV,
        "跑作业的程序",
        id="g1a-1 the example said BLOCKED",
    ),
    pytest.param(
        "g1a-1",
        {},
        flip_at("sizes_n1024_want.bin", 2),
        INCOMPLETE,
        "参照",
        id="g1a-1 own reference disagrees",
    ),
    pytest.param(
        "g1a-1", {}, drop("sizes_n5000_b.bin"), INCOMPLETE, "sizes_n5000_b.bin", id="g1a-1 input file missing"
    ),
    # ---- 第一轮变异检查之后补的：每一条都对应一处原来没有测试咬住的分支 ----
    pytest.param("n1", {}, put_word("n1024.in0", 0, 0x7F80), PRECONDITION, "inf", id="n1 operand is an inf"),
    pytest.param("n1", {}, put_word("n1024.in1", 3, 0x7FC0), PRECONDITION, "nan", id="n1 operand is a NaN"),
    pytest.param("n1", {}, with_tail("backend = dort\n"), INCOMPLETE, "写了两遍", id="n1 meta key twice"),
    pytest.param(
        "n1", {}, with_tail("没有等号的一行\n"), INCOMPLETE, "键 = 值", id="n1 meta line without equals"
    ),
    pytest.param("n1", {}, gone(2), INCOMPLETE, "不连续", id="n1 journal numbering has a gap"),
    pytest.param(
        "n1", {}, inj(1, "csr cur_seq_len 1\n", ""), INCOMPLETE, "csr", id="n1 one csr line missing"
    ),
    # 日志被改过（两处哈希不同、abi.txt 的大小与 in.txt 记的不符）：证据对不上，不是守卫漏了
    pytest.param(
        "n1",
        {},
        inj(1, hash_line(1), hash_line(2), "abi.txt"),
        INCOMPLETE,
        "elf_hash 不一致",
        id="n1 two hashes differ",
    ),
    pytest.param(
        "n1",
        {},
        inj(1, "kernel add_kernel\n", "kernel add_kernel\n# x\n", "abi.txt"),
        INCOMPLETE,
        "abi_file",
        id="n1 abi.txt size is not the recorded one",
    ),
    pytest.param(
        "n1",
        {},
        lambda ev: ev.files.update({launch_file(1, "in.txt"): b""}),
        INCOMPLETE,
        "in.txt 里 form 有 0 行",
        id="n1 in.txt is empty",
    ),
    pytest.param(
        "n1",
        {},
        all_of(drop(launch_file(2, "out.txt")), inj(2, "grid 5 1 1", "grid 0 1 1")),
        CONTRACT,  # 没有结局的发射，守卫规则照样核：违反了就是 FAIL，压过证据不全
        "grid_mismatch",
        id="n1 unfinished launch that also broke a guard rule",
    ),
    pytest.param(
        "n1",
        {},
        lambda ev: ev.files.update({launch_file(2, "abi.txt"): b""}),
        INCOMPLETE,
        "abi.txt 的第一条有效行不是 dope_abi",
        id="n1 abi.txt is empty",
    ),
    pytest.param(
        "n1", {}, inj(3, "form K\n", "form K\nform A\n"), INCOMPLETE, "form 有 2 行", id="n1 form twice"
    ),
    pytest.param(
        "n1",
        {},
        inj(1, "grid 1 1 1\n", ""),
        INCOMPLETE,
        "grid 有 0 行",
        id="n1 grid missing",
    ),
    pytest.param(
        "n1",
        {},
        inj(2, "abi_file abi.txt", "abi_fil abi.txt"),
        INCOMPLETE,
        "abi_file 有 0 行",
        id="n1 abi_file key",
    ),
    pytest.param(
        "n1",
        {},
        inj(1, "arg 3 i32 n_elements\n", "", "abi.txt"),
        INCOMPLETE,
        "实参的个数",
        id="n1 abi.txt lost an argument",
    ),
    pytest.param(
        "n1",
        {},
        inj(2, "result ok\n", "result ok\nresult device_fault\n", "out.txt"),
        DEVICE,  # 同一个键写了两遍，哪个才对说不清：取更严的，说明里记着写了两遍
        "device_fault",
        id="n1 result twice with a fault among them",
    ),
    pytest.param(
        "n1",
        {},
        inj(2, "result ok\n", "result ok\nresult ok\n", "out.txt"),
        INCOMPLETE,
        "result 写了不止一行",
        id="n1 result twice",
    ),
    pytest.param(
        "n1",
        {},
        crlf_file(launch_file(2, "in.txt")),
        INCOMPLETE,
        # 新旧两种日志格式共用同一份检查，报的是格式无关的说法（「输入部分」），不是具体哪个文件名。
        "输入部分里有 \\r",
        id="n1 in.txt in CRLF",
    ),
    pytest.param(
        "n1",
        {},
        crlf_file(launch_file(2, "out.txt")),
        INCOMPLETE,
        "结局部分里有 \\r",
        id="n1 out.txt in CRLF",
    ),
    pytest.param("n1", {}, crlf_file("meta.txt"), INCOMPLETE, "CRLF", id="n1 meta.txt in CRLF"),
    pytest.param(
        "n1", {}, set_meta(case__9__name="x"), INCOMPLETE, "关口表之外", id="n1 case beyond the table"
    ),
    pytest.param(
        "n1", {}, set_meta(case__2__launches_after="1"), INCOMPLETE, "写得不对", id="n1 counter backwards"
    ),
    pytest.param(
        "n1", {}, set_meta(case__1__outcome="done"), INCOMPLETE, "outcome", id="n1 bad outcome word"
    ),
    pytest.param(
        "n1",
        {"refused": {1: "pool_exhausted"}},
        set_meta(case__1__launches_after="101"),
        INCOMPLETE,
        "记着被拒",
        id="n1 refused but the counter moved",
    ),
    pytest.param(
        "n1",
        {},
        inj(2, "result ok", "result weird", "out.txt"),
        INCOMPLETE,
        "result 是",
        id="n1 unknown result",
    ),
    pytest.param(
        "n1",
        {},
        set_meta(allow_pending="no"),
        CONTRACT,
        "allow_pending",
        id="n1 allow_pending not allowed",
    ),
    pytest.param(
        "n1",
        {},
        set_meta(allow_pending="maybe"),
        INCOMPLETE,
        "allow_pending 要写 yes 或 no",
        id="n1 allow_pending garbled",
    ),
    pytest.param(
        "n1",
        {},
        inj(2, "allow_pending yes", "allow_pending no"),
        CONTRACT,
        "日志里写的 allow_pending 是 no",
        id="n1 launch log says no where the gate wants yes",
    ),
    pytest.param(
        "n1",
        {},
        inj(2, "allow_pending yes\n", ""),
        INCOMPLETE,
        "allow_pending 有 0 行",
        id="n1 launch log has no allow_pending line",
    ),
    pytest.param(
        "n1",
        {},
        inj(2, "allow_pending yes", "allow_pending maybe"),
        INCOMPLETE,
        "allow_pending 要写 yes 或 no",
        id="n1 launch log allow_pending garbled",
    ),
    pytest.param(
        "n1",
        {},
        all_of(flip_at("n5000.out", 4), set_meta(case__1__recorded_elf_hash="0x1 0x2")),
        NUMERIC,
        "n5000",
        id="n1 a FAIL outranks a BLOCKED",
    ),
    pytest.param(
        "g1a-1", {}, run_edit("code = 0", "code = 1"), INCOMPLETE, "自相矛盾", id="g1a-1 code disagrees"
    ),
    pytest.param(
        "g1a-1", {}, run_edit("class = ok", "class = other"), INCOMPLETE, "自相矛盾", id="g1a-1 class"
    ),
    pytest.param(
        "g1a-1",
        {},
        all_of(
            run_edit("class = ok", "class = env_blocked"),
            run_edit("code = 0", "code = 1"),
            run_edit("result = PASS", "result = FAIL"),
        ),
        INCOMPLETE,
        "自相矛盾",
        id="g1a-1 a FAIL with a class that only goes with BLOCKED",
    ),
    pytest.param(
        "g1a-1",
        {},
        all_of(
            run_edit("class = ok", "class = numeric_mismatch"),
            run_edit("code = 0", "code = 2"),
            run_edit("result = PASS", "result = BLOCKED"),
        ),
        INCOMPLETE,
        "自相矛盾",
        id="g1a-1 a BLOCKED with a class that only goes with FAIL",
    ),
    pytest.param(
        "g1a-1",
        {},
        run_edit("class = ok", "class = dry_run"),
        INCOMPLETE,
        "自相矛盾",
        id="g1a-1 a PASS that calls itself a dry run",
    ),
    pytest.param(
        "g1a-1",
        {},
        run_edit(END_OK, END_OK.replace("none", "weird")),
        INCOMPLETE,
        "last_fault",
        id="g1a-1 fault word",
    ),
    pytest.param(
        "g1a-1",
        {"recorded": True},
        set_meta(gate="n1"),
        INCOMPLETE,
        "meta.txt 是关口",
        id="g1a-1 other gate's meta",
    ),
    pytest.param(
        "g1a-1",
        {},
        put_word("sizes_n1024_a.bin", 0, 0x7F80),
        PRECONDITION,
        "n1024",
        id="g1a-1 operand is an inf",
    ),
    pytest.param(
        "g1a-1",
        {},
        all_of(
            flip_at("sizes_n1024_want.bin", 6),
            flip_at("sizes_n1024_out_cold.bin", 6),
            flip_at("sizes_n1024_out_hit.bin", 6),
        ),
        INCOMPLETE,
        "参照",
        id="g1a-1 outputs not judged when the references disagree",
    ),
    pytest.param(
        "g1a-1",
        {},
        lambda ev: ev.files.update({"sizes_n1024_out_hit.bin": b"\0"}),
        INCOMPLETE,
        "有 1 字节",
        id="g1a-1 wrong size",
    ),
    pytest.param(
        "g1a-1",
        {},
        lambda ev: ev.files.update({"run.txt": b"x = y\n" + ev.files["run.txt"]}),
        INCOMPLETE,
        "第一行",
        id="g1a-1 backend is not the first line",
    ),
]


@pytest.mark.parametrize(("gate", "kwargs", "damage", "expected", "needle"), FAILURE_CLASSES)
def test_each_failure_class_is_assigned_as_specified(tmp_path, gate, kwargs, damage, expected, needle):
    ev = build(gate, **kwargs)
    damage(ev)
    out = judge(ev, tmp_path, gate)
    assert (out.code, out.cls) == expected, text_of(out)
    assert needle in out.note, out.note


def test_judge_flags_a_flipped_bit_as_numeric_mismatch(tmp_path):
    for offset in (0, 1, 2 * 5000 - 2, 2 * 5000 - 1):  # 首尾两个元素的高低字节
        ev = driver()
        flip(ev, "n5000.out", offset)
        out = judge(ev, tmp_path)
        assert (out.code, out.cls) == NUMERIC
        assert f"下标 {offset // 2}" in text_of(out)


def test_judge_flags_a_launch_count_delta_other_than_expected(tmp_path):
    for plan, said in (([1, 2, 1], "是 2"), ([1, 0, 1], "是 0"), ([3, 1, 1], "是 3")):
        out = judge(driver(launches=plan), tmp_path)
        assert (out.code, out.cls) == BEHAVIOR
        assert "增量" in text_of(out) and said in text_of(out)


def test_judge_flags_an_elf_hash_that_differs_from_the_recorded_one(tmp_path):
    ev = driver()
    ev.meta["case.3.recorded_elf_hash"] = hash_text(1)  # 别的 case 的哈希
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == INCOMPLETE
    assert "n103304" in text_of(out) and hash_text(1) in text_of(out) and hash_text(3) in text_of(out)


def test_g1a1_elf_hash_is_compared_only_when_the_addresses_are_the_recorded_ones(tmp_path):
    ev = synth_g1a1(recorded=True)  # 地址相同、哈希不同：FAIL（同样的输入编出了不同的产物），条件项也照样定论
    ev.meta["case.2.recorded_elf_hash"] = "0x1 0x2"
    out = judge(ev, tmp_path, "g1a-1")
    assert (out.code, out.cls) == BEHAVIOR and "n5000" in out.note and "编译产物变了" in out.note
    ev = synth_g1a1(recorded=True)  # 地址不同：哈希不可比，只记一笔——不判 BLOCKED，也不算必过项被跳过
    ev.meta["case.2.recorded_addrs"] = "0xc0000000 0xc0000800 0xc0001000"
    out = judge(ev, tmp_path, "g1a-1")
    assert (out.code, out.cls) == (0, "ok") and "跳过 0 项" in out.note
    assert "elf_hash 没比：n5000" in out.note and "n5000：elf_hash 不判（地址不同" in text_of(out)
    assert "elf_hash PASS（非必过）" in text_of(out)  # 另两个规模比上了、相同
    out = judge(synth_g1a1(recorded=False), tmp_path, "g1a-1")  # 窗前什么也没记：整项不判，照样 PASS
    assert (out.code, out.cls) == (0, "ok") and "elf_hash 没比：n1024、n5000、n103304" in out.note
    assert "elf_hash SKIP（非必过）" in text_of(out)
    assert "n1024：elf_hash 不判（窗前没记哈希与地址）" in text_of(out)  # 没记，不是「地址不同」
    ev = synth_g1a1(backend="fake", recorded=True)  # 演练：同样不因为比不了而不过
    ev.meta["case.2.recorded_addrs"] = "0xc0000000 0xc0000800 0xc0001000"
    out = judge(ev, tmp_path, "g1a-1", allow_fake=True)
    assert (out.code, out.cls) == (0, "dry_run") and "跳过 0 项" in out.note


def test_g1a1_a_hash_that_differs_decides_even_when_another_size_cannot_be_compared(tmp_path):
    ev = synth_g1a1(recorded=True)
    ev.meta["case.3.recorded_elf_hash"] = "0x1 0x2"  # n103304：地址相同、哈希不同
    ev.meta["case.1.recorded_addrs"] = "0xc0000000 0xc0000800 0xc0001000"  # n1024：地址不同，比不了
    out = judge(ev, tmp_path, "g1a-1")
    assert (out.code, out.cls) == BEHAVIOR and out.note.startswith("n103304 的 elf_hash")
    assert "n1024：elf_hash 不判（地址不同" in text_of(out)  # 比不了的那个只记一笔


def test_g1a1_elf_hash_is_not_a_name_for_the_require_list(tmp_path):
    result = cli("--gate", "g1a-1", place(build("g1a-1"), tmp_path), "--require", ALL_ARG)
    assert verdict(result)[:2] == ("BLOCKED", "precondition")
    last = result.stdout.splitlines()[-1]
    assert "elf_hash" in last and "不是必过项" in last
    # n1 照旧：elf_hash 是必过项，少列一项就不判
    short = cli("--gate", "n1", place(driver(), tmp_path), "--require", ",".join(NO_HASH))
    assert verdict(short)[:2] == ("BLOCKED", "precondition") and "elf_hash" in short.stdout.splitlines()[-1]


def test_judge_distinguishes_a_rejected_launch_with_no_job_record_from_one_with_a_record(tmp_path):
    # 被守卫拒绝、没有作业记录：设备没被碰过，BLOCKED other
    refused = judge(driver(refused={1: "misaligned"}), tmp_path)
    assert (refused.code, refused.cls) == OTHER
    assert "misaligned" in text_of(refused) and "设备没被碰过" in text_of(refused)
    # 同样记着被拒，日志里却有这次发射的记录（多出一条没有计数交代的发射）：设备可能被碰过，证据对不上
    ev = driver(refused={1: "misaligned"})
    ev.files.update({k: v for k, v in driver().files.items() if k.startswith("launches/0003-")})
    with_record = judge(ev, tmp_path)
    assert (with_record.code, with_record.cls) == INCOMPLETE
    assert "没有计数交代的发射" in text_of(with_record)
    # 有作业记录、而且记录违反了守卫的规则（本该被拒没被拒）：FAIL contract_violation
    ev = driver()
    inj(1, PTR, "x_ptr 0xc0000020 2048")(ev)
    violated = judge(ev, tmp_path)
    assert (violated.code, violated.cls) == CONTRACT
    assert len({(o.code, o.cls) for o in (refused, with_record, violated)}) == 3


# ---- 发射日志里的 rejected 与拒绝码 evidence_incomplete ----


def test_a_launch_rejected_after_begin_is_blocked_other_with_its_code_and_message(tmp_path):
    out = judge(driver(rejected={3: "program_area_exhausted"}), tmp_path)
    assert (out.code, out.cls) == OTHER  # 不该被拒的被同步拒：不是证据不全，也不是故障
    assert out.note.startswith("case n103304：这条语句被设备层拒收（program_area_exhausted）")
    assert REJECTED_MESSAGE in out.note and "发射 0003" in out.note and "result rejected" in out.note
    # 后端报程序区满：没有提交作业；不说「设备没被碰过」——真后端的载入过程可能已经写过程序区
    assert "没有提交作业" in out.note and "设备没被碰过" not in text_of(out)
    assert "case n103304：被设备层拒收（program_area_exhausted）" in text_of(out)
    assert "没有哪条语句记着这次拒收" not in text_of(out)  # 记着它的语句已经交代了，不再另报一遍


def test_a_rejected_launch_is_not_a_successful_launch_in_the_count(tmp_path):
    ev = driver(rejected={3: "program_area_exhausted"})
    assert (ev.meta["case.3.launches_before"], ev.meta["case.3.launches_after"]) == ("102", "102")
    assert ev.meta["launch_delta"] == "2"  # 另两条语句各涨 1；被拒收的那条不算
    shown = text_of(judge(ev, tmp_path))
    assert "没有计数交代" not in shown and "没有经设备 kernel" not in shown and "计数却涨了" not in shown
    assert "launches PASS" not in shown and "launches BLOCKED" in shown
    assert "elf_hash PASS" in shown  # 被拒收的那次发射的镜像也与窗前记下的比过


def test_the_image_of_a_rejected_launch_is_compared_with_the_recorded_hash_too(tmp_path):
    ev = driver(rejected={3: "program_area_exhausted"})
    ev.meta["case.3.recorded_elf_hash"] = "0x1 0x2"
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == OTHER  # 判定看 launches 这一项（次序在前）
    assert "case n103304 发射 0003 的 elf_hash" in text_of(out) and "elf_hash BLOCKED" in text_of(out)


def test_a_rejected_entry_counted_as_a_successful_launch_is_incomplete_evidence(tmp_path):
    ev = driver()
    reject = "result rejected\njobs_done 0\ncode program_area_exhausted\nmessage 满了\n"
    inj(2, "result ok\njobs_done 1\ndevice_ns 12345\n", reject, "out.txt")(ev)
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == INCOMPLETE
    assert (
        "日志里只找到 0 条成功的发射记录（只数成功的发射）" in out.note
    )  # 被拒收的那条不算：计数说 3 次，成功的只有 2 条
    shown = text_of(out)
    assert "发射 0002 被设备层拒收（program_area_exhausted）：满了" in shown  # 没有语句记着它：另列出来
    assert "日志里有 1 次没有计数交代的发射（0002）" in shown


def test_a_statement_recorded_as_rejected_whose_counter_went_up_is_evidence_that_does_not_add_up(tmp_path):
    ev = driver()  # 三条语句各一次成功的发射
    for name in ("abi.txt", "in.txt", "out.txt"):
        ev.files[launch_file(4, name)] = ev.files.pop(launch_file(3, name))  # 第 3 条的发射挪到序号 4
    ev.files.update(
        rejected_launch(3, 2, 5000, "program_area_exhausted")
    )  # 第 2 条语句计数涨了之后又被拒收一次
    ev.meta["case.2.outcome"] = "refused:program_area_exhausted"
    ev.meta["launch_delta"] = "3"
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == INCOMPLETE and "case n5000 记着被拒，发射计数却涨了 1" in out.note
    assert "设备没被碰过" not in out.note  # 计数涨了：不能再说设备没被碰过
    assert "没有提交作业" not in out.note  # 也不能再说没有提交作业


def test_a_rejected_entry_that_no_statement_asked_for_is_other_and_unaccounted(tmp_path):
    ev = driver()
    ev.files.update(rejected_launch(4, 3, 103304, "program_area_exhausted"))  # 计数里没有它
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == INCOMPLETE and "没有计数交代的发射" in out.note
    shown = text_of(out)
    assert "发射 0004 被设备层拒收（program_area_exhausted）" in shown and REJECTED_MESSAGE in shown
    assert "没有哪条语句记着这次拒收（没有提交作业）" in shown and "设备没被碰过" not in shown


def test_a_rejected_entry_without_a_code_is_never_claimed_by_a_statement(tmp_path):
    ev = driver()
    entry = rejected_launch(4, 3, 103304, "program_area_exhausted")
    entry[launch_file(4, "out.txt")] = entry[launch_file(4, "out.txt")].replace(
        b"code program_area_exhausted\n", b""
    )
    ev.files.update(entry)  # 计数里没有它；全部语句都记着 ok，没有哪条语句记着拒绝
    shown = text_of(judge(ev, tmp_path))
    assert "没有 code 一行" in shown and "没有计数交代的发射" in shown


def test_a_statement_refused_with_another_code_does_not_claim_the_rejected_entry(tmp_path):
    ev = driver(rejected={3: "program_area_exhausted"})
    ev.meta["case.3.outcome"] = "refused:pool_exhausted"  # 驱动记的码与日志里的不是同一个
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == INCOMPLETE and "没有计数交代的发射" in out.note


def test_a_rejected_entry_without_a_code_is_incomplete_evidence(tmp_path):
    ev = driver(rejected={3: "program_area_exhausted"})
    edit(ev, launch_file(3, "out.txt"), "code program_area_exhausted\n", "")
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == INCOMPLETE and "rejected" in out.note and "code" in out.note


def test_a_launch_whose_journal_was_not_finished_is_evidence_incomplete_not_a_device_fault(tmp_path):
    ev = driver(unfinished={2})
    assert (ev.meta["case.2.launches_before"], ev.meta["case.2.launches_after"]) == ("101", "102")  # 计数涨了
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == INCOMPLETE  # 与 window_kit.classify 同类
    assert out.note.startswith("case n5000：这次发射的日志没写全（evidence_incomplete）")
    shown = text_of(out)
    assert "设备没被碰过" not in shown and "device_fault" not in shown and "job_fault" not in shown
    # 这个码也出在后端报程序区满的拒绝、收尾又写不了的时候：补充不预设发射已经做了；
    # 涨了 1 是关口要的，没有可抱怨的计数
    assert "已经做了" not in shown and "增量" not in shown


def test_a_refusal_whose_journal_could_not_be_finished_is_the_same_verdict_and_no_launch_is_counted(tmp_path):
    ev = driver(rejected_unfinished={2})
    # 拒绝不数发射：计数前后一样；日志里它那次发射有 in.txt、没有 out.txt
    assert (ev.meta["case.2.launches_before"], ev.meta["case.2.launches_after"]) == ("101", "101")
    assert launch_file(2, "in.txt") in ev.files and launch_file(2, "out.txt") not in ev.files
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == INCOMPLETE
    assert out.note.startswith("case n5000：这次发射的日志没写全（evidence_incomplete）")
    shown = text_of(out)
    quiet = ("已经做了", "增量", "没有计数交代", "没有经设备 kernel")
    for noise in (*quiet, "device_fault", "job_fault", "设备没被碰过"):
        assert noise not in shown, noise  # 计数没涨是这一支该有的样子；日志里的那一次发射归给这条语句
    assert "发射 0002 没有 out.txt" in shown  # 日志没写全这一笔照样列出来
    assert "elf_hash PASS" in shown  # 那次发射的镜像也与窗前记下的比过


def test_a_refusal_with_no_entry_of_its_own_does_not_take_the_next_statements_launch(tmp_path):
    ev = driver(rejected_unfinished={2})
    for name in ("abi.txt", "in.txt"):  # 第 2 条语句的发射没留下：日志里的 0003 是第 3 条语句自己的，写完了的
        del ev.files[launch_file(2, name)]
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == INCOMPLETE
    assert "日志里只找到" not in text_of(out)  # 第 3 条语句对上的是它自己的发射，没被第 2 条语句拿去


@pytest.mark.parametrize("stops", [{"unfinished": {2, 3}}, {"rejected_unfinished": {2, 3}}])
def test_each_statement_gets_the_unfinished_entry_that_is_its_own(tmp_path, stops):
    out = judge(driver(**stops), tmp_path)  # 驱动本该在第 2 条停下；写成不停也要各认各的
    assert (out.code, out.cls) == INCOMPLETE
    shown = text_of(out)
    assert "日志里只找到" not in shown and "没有计数交代" not in shown
    assert "发射 0002 没有 out.txt" in shown and "发射 0003 没有 out.txt" in shown


def test_evidence_incomplete_is_the_verdict_even_when_the_journal_looks_complete(tmp_path):
    ev = driver()
    ev.meta["case.2.outcome"] = (
        "refused:evidence_incomplete"  # 设备层说日志没写全，out.txt 写了一半也像是写全了
    )
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == INCOMPLETE and "日志没写全" in out.note


def test_evidence_incomplete_with_an_odd_counter_names_the_two_readings(tmp_path):
    # 这条语句计数涨了 2：既不是发射做了（+1），也不是拒绝（+0）
    ev = driver(unfinished={2}, launches=[1, 2, 1])
    assert ev.meta["launch_delta"] == "4"
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == INCOMPLETE
    assert out.note.startswith("case n5000：这次发射的日志没写全（evidence_incomplete）")
    assert "发射计数的增量是 2" in out.note and "+1" in out.note and "+0" in out.note


# ---- 驱动自己的拒绝：发射之前核出装出来的两核哈希与窗前记下的不同 ----


def test_a_driver_refusal_on_an_elf_hash_mismatch_is_blocked_precondition_not_other(tmp_path):
    # 驱动（dort 一臂）在发射之前核哈希，对不上就不发射：码是驱动自己的，不是设备层的拒绝
    ev = driver(mismatched={2}, skipped=[3])
    assert ev.meta["case.2.outcome"] == "refused:elf_hash_mismatch"
    assert ev.meta["case.2.launches_before"] == ev.meta["case.2.launches_after"]  # 没有发射，计数不动
    assert (
        launch_file(2, "in.txt") not in ev.files and launch_file(3, "in.txt") not in ev.files
    )  # 日志里没有它
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == PRECONDITION, text_of(out)
    # 守卫拒绝与设备层的拒收仍是 other：只有驱动自己的这个码是 precondition
    guard = judge(driver(refused={2: "misaligned"}, skipped=[3]), tmp_path)
    assert (guard.code, guard.cls) == OTHER


@pytest.mark.parametrize("code", ["compiled_in_window", "address_not_target"])
def test_the_driver_own_refusal_codes_are_blocked_precondition_not_other(tmp_path, code):
    """驱动自己的拒绝码判 BLOCKED precondition，不是 other。

    `compiled_in_window`（triton-dope 的窗口驱动：窗内现编了）与 `address_not_target`（地址阶梯：缓冲没放在
    目标地址上）同 `elf_hash_mismatch`：驱动自己在发射之前拒的，没有发射。
    """
    ev = driver(refused={2: code}, skipped=[3])
    assert ev.meta["case.2.outcome"] == f"refused:{code}"
    assert launch_file(2, "in.txt") not in ev.files  # 日志里没有这次发射
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == PRECONDITION, text_of(out)
    assert out.note.startswith(f"case n5000：驱动在发射之前自己拒了这条语句（refused:{code}")
    assert "不是设备层的拒绝" in out.note and "没有发射" in out.note and "计数不涨" in out.note
    line = f"  case n5000：驱动在发射之前自己拒了这条语句（refused:{code}），没有发射；发射计数 101→101"
    assert line in out.lines, out.lines
    assert "case n103304：没有跑（skipped）：驱动在 case n5000 停下了" in text_of(out)
    # 设备层的守卫拒绝仍是 other：只有驱动自己的码才是 precondition
    guard = judge(driver(refused={2: "misaligned"}, skipped=[3]), tmp_path)
    assert (guard.code, guard.cls) == OTHER


@pytest.mark.parametrize("code", ["compiled_in_window", "address_not_target"])
def test_a_driver_own_refusal_whose_launch_count_grew_is_evidence_that_does_not_add_up(tmp_path, code):
    ev = driver(refused={2: code}, skipped=[3])
    ev.meta["case.2.launches_after"] = str(int(ev.meta["case.2.launches_before"]) + 1)
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == INCOMPLETE, text_of(out)
    assert "发射计数却涨了" in text_of(out)


def test_the_mismatch_note_names_the_statement_and_the_recorded_hashes(tmp_path):
    ev = driver(mismatched={2}, skipped=[3])
    out = judge(ev, tmp_path)
    assert out.note.startswith("case n5000：驱动在发射之前自己拒了这条语句（refused:elf_hash_mismatch")
    assert hash_text(2) in out.note  # 窗前记下的那一对哈希，两个都写出来
    first, second = hash_pair(2)
    assert f"0x{first:x}" in out.note and f"0x{second:x}" in out.note
    assert "不是设备层的拒绝" in out.note and "没有发射" in out.note and "计数不涨" in out.note
    # 没有 assembled_elf_hash 的老证据：装出来的那一对不在证据里（驱动只打在标准输出与末行），说清楚去哪里看，
    # 不假装知道
    assert "装出来的那一对" in out.note and "驱动的标准输出" in out.note
    shown = text_of(out)
    # 报告里这条语句自己的一行（不是判定行补充里的那一句）：说明是驱动拒的、没有发射、计数前后一样
    line = "  case n5000：驱动在发射之前自己拒了这条语句（refused:elf_hash_mismatch），没有发射；"
    assert line + "发射计数 101→101" in out.lines, out.lines
    assert "case n103304：没有跑（skipped）：驱动在 case n5000 停下了" in shown
    # 驱动上传过输入，设备其实碰过：不能说「设备没被碰过」；也不是设备层的拒绝
    for noise in ("设备没被碰过", "设备层拒收", "没有计数交代", "增量", "没有提交作业"):
        assert noise not in shown, noise


def test_the_mismatch_note_also_names_the_assembled_pair_when_the_driver_recorded_it(tmp_path):
    """驱动在发射前核对时记下装出来的那一对（`case.<k>.assembled_elf_hash`）：补充里两对都写，不再指向标准输出。

    没有这个键的老证据照旧（上一条用例）：说清楚装出来的那一对不在证据里。
    """
    ev = driver(mismatched={2}, skipped=[3])
    ev.meta["case.2.assembled_elf_hash"] = hash_text(9)
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == PRECONDITION, text_of(out)
    assert out.note.startswith("case n5000：驱动在发射之前自己拒了这条语句（refused:elf_hash_mismatch")
    assert hash_text(9) in out.note and hash_text(2) in out.note
    assert out.note.index(hash_text(9)) < out.note.index(hash_text(2)), "装出来的在前，窗前记下的在后"
    assert "装出来的两核哈希" in out.note and "不在证据里" not in out.note
    assert "驱动的标准输出" not in out.note and "没有发射" in out.note and "计数不涨" in out.note


def test_the_assembled_hash_is_read_as_a_pair_for_every_statement_that_has_it(tmp_path):
    ev = driver(mismatched={2}, skipped=[3])
    ev.meta["case.2.assembled_elf_hash"] = hash_text(9)
    ev.meta["case.1.assembled_elf_hash"] = hash_text(1)  # 发射了的语句也记：就是发射的那一对
    directory = place(ev, tmp_path)
    meta, problems = common.read_meta(directory / "meta.txt")
    loaded = common.load_driver_evidence(N1, directory, meta, problems, common.Options())
    assert [record.assembled for record in loaded.cases] == [hash_pair(1), hash_pair(9), None]


@pytest.mark.parametrize("text", ["0x1", "0x1 0x2 0x3", "不是哈希", "", "0xzz 0x1"])
def test_a_malformed_assembled_hash_is_evidence_that_does_not_add_up(tmp_path, text):
    """写了这个键就要是两个哈希（空格隔开）：写坏了是证据不全，不假装没看见，也不拿它下结论。"""
    ev = driver(mismatched={2}, skipped=[3])
    ev.meta["case.2.assembled_elf_hash"] = text
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == INCOMPLETE, text_of(out)
    assert "case n5000 的 assembled_elf_hash 要写两个哈希" in text_of(out)


@pytest.mark.parametrize("k", [1, 3], ids=["ran", "skipped"])
def test_a_malformed_assembled_hash_on_a_statement_that_ran_or_was_skipped_is_just_as_bad(tmp_path, k):
    """写坏的 assembled_elf_hash 不只在被拒的语句上算：跑了的、没跑的（skipped）语句上也是证据不全。"""
    ev = driver(mismatched={2}, skipped=[3])
    ev.meta[f"case.{k}.assembled_elf_hash"] = "0xzz 0x1"
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == INCOMPLETE, text_of(out)
    assert f"case {N1.cases[k - 1].name} 的 assembled_elf_hash 要写两个哈希" in text_of(out)


def test_an_assembled_hash_on_statements_that_ran_changes_nothing_in_the_verdict(tmp_path):
    """发射了的语句记着装出来的哈希（就是日志里发射的那一对）：判卷不因它多出别的结论。"""
    ev = driver()
    for k in (1, 2, 3):
        ev.meta[f"case.{k}.assembled_elf_hash"] = hash_text(k)
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == (0, "ok"), text_of(out)


@pytest.mark.parametrize("at", [1, 2, 3])
def test_a_mismatch_on_any_statement_stops_with_precondition(tmp_path, at):
    rest = [k for k in (1, 2, 3) if k > at]
    out = judge(driver(mismatched={at}, skipped=rest), tmp_path)
    assert (out.code, out.cls) == PRECONDITION, text_of(out)
    assert f"case {N1.cases[at - 1].name}：驱动在发射之前自己拒了" in out.note


def test_a_failure_elsewhere_still_outranks_a_mismatch_refusal(tmp_path):
    ev = driver(mismatched={2}, skipped=[3])
    flip(ev, "n1024.out", 0)  # 第 1 条语句数值不对：确认的不通过压过没判的
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == NUMERIC and "n1024" in out.note
    assert "驱动在发射之前自己拒了这条语句" in text_of(out)  # 拒绝那一笔照样列在报告里


def test_a_mismatch_refusal_whose_counter_went_up_is_evidence_that_does_not_add_up(tmp_path):
    ev = driver(mismatched={2}, skipped=[3])
    ev.meta["case.2.launches_after"] = str(int(ev.meta["case.2.launches_before"]) + 1)
    ev.meta["launch_delta"] = str(int(ev.meta["launch_delta"]) + 1)
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == INCOMPLETE, text_of(out)  # 证据前后对不上，压过「驱动拒了」
    assert "case n5000 记着发射之前被驱动拒了，发射计数却涨了 1" in text_of(out)


def test_a_mismatch_refusal_that_has_a_journal_entry_is_evidence_that_does_not_add_up(tmp_path):
    ev = driver(mismatched={2}, skipped=[3])
    ev.files.update(
        rejected_launch(2, 2, 5000, "elf_hash_mismatch")
    )  # 日志里却有这次发射（设备层不会写这个码）
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == INCOMPLETE, text_of(out)
    assert "没有计数交代的发射" in text_of(out) or "没有哪条语句记着这次拒收" in text_of(out)


def test_a_mismatch_refusal_with_no_recorded_hash_has_nothing_to_compare(tmp_path):
    ev = driver(mismatched={2}, skipped=[3])
    del ev.meta["case.2.recorded_elf_hash"]  # 驱动照写窗前记下的哈希：没有就是证据不全
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == INCOMPLETE, text_of(out)
    assert "recorded_elf_hash" in out.note and "elf_hash_mismatch" in out.note


def test_a_mismatch_refusal_has_no_meaning_for_a_gate_without_kernels(tmp_path):
    cases = (common.Case("bf16_2", kind="copy", nbytes=2, launches=0),)
    copy_gate = common.driver_gate("copy-gate", cases, items=common.ITEMS_COPY)  # 往返一类：没有 elf_hash 项
    ev = synth_driver(copy_gate, mismatched={1})
    out = copy_gate.run(place(ev, tmp_path), common.Options(require=copy_gate.items))
    assert (out.code, out.cls) == INCOMPLETE, text_of(out)  # 往返不发 kernel，没有哈希可核：驱动不该记这个码
    assert "recorded_elf_hash" in out.note


def test_the_mismatch_code_is_the_drivers_own_and_no_journal_entry_is_claimed_for_it(tmp_path):
    ev = driver(mismatched={2}, skipped=[3])
    directory = place(ev, tmp_path)
    meta, problems = common.read_meta(directory / "meta.txt")
    loaded = common.load_driver_evidence(N1, directory, meta, problems, common.Options())
    second = loaded.cases[1]
    assert second.refused == "elf_hash_mismatch" and second.terminal is None and second.owned == []
    assert second.recorded == hash_pair(2)  # 窗前记下的那一对，照写


# ---- 驱动停下：停下的那条语句记成它的结局，后面没跑的记 skipped ----

STOPS = [
    pytest.param(
        {"faulted": {2: "job_fault"}}, JOB, "发射 0002 的结局是 job_fault（码 -5）：作业超时", id="job fault"
    ),
    pytest.param(
        {"faulted": {2: "device_fault"}},
        DEVICE,
        "发射 0002 的结局是 device_fault（码 -5）：作业超时",
        id="device fault",
    ),
    pytest.param({"refused": {2: "misaligned"}}, OTHER, "这条语句被守卫同步拒绝", id="guard refusal"),
    pytest.param(
        {"rejected": {2: "program_area_exhausted"}}, OTHER, REJECTED_MESSAGE, id="rejected after begin"
    ),
    pytest.param(
        {"unfinished": {2}}, INCOMPLETE, "这次发射的日志没写全", id="launch done, journal unfinished"
    ),
    pytest.param(
        {"rejected_unfinished": {2}}, INCOMPLETE, "这次发射的日志没写全", id="refusal, journal unfinished"
    ),
]


@pytest.mark.parametrize(("kwargs", "expected", "needle"), STOPS)
def test_a_driver_that_stops_records_the_rest_as_skipped_and_the_class_is_the_stopping_one(
    tmp_path, kwargs, expected, needle
):
    ev = driver(skipped=[3], **kwargs)
    assert "n103304.in0" not in ev.files and "case.3.launches_before" not in ev.meta  # 没跑的语句什么也不留
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == expected, text_of(out)
    assert needle in out.note
    shown = text_of(out)
    assert "case n103304：没有跑（skipped）：驱动在 case n5000 停下了" in shown
    for noise in ("meta.txt 缺", "记着 skipped", "skipped 之后", "没有计数交代", "增量是 0"):
        assert noise not in shown, noise  # 没跑的语句不被当成证据缺、计数不对或没有交代的发射


def test_the_first_statement_can_be_the_one_that_stops(tmp_path):
    out = judge(driver(faulted={1: "device_fault"}, skipped=[2, 3]), tmp_path)
    assert (out.code, out.cls) == DEVICE
    shown = text_of(out)
    assert "case n5000：没有跑（skipped）：驱动在 case n1024 停下了" in shown
    assert "case n103304：没有跑（skipped）：驱动在 case n1024 停下了" in shown


def test_the_last_statement_can_be_the_one_that_stops_and_then_nothing_is_skipped(tmp_path):
    out = judge(driver(faulted={3: "job_fault"}), tmp_path)
    assert (out.code, out.cls) == JOB and "skipped" not in text_of(out)


def test_a_skipped_statement_has_no_files_and_counters_that_show_no_launch(tmp_path):
    ev = driver(faulted={2: "job_fault"}, skipped=[3])
    ev.meta["case.3.launches_before"] = ev.meta["case.3.launches_after"] = "101"  # 写了、前后相等：没问题
    assert judge(ev, tmp_path).cls == "job_fault"
    ev.meta["case.3.launches_after"] = "102"  # 没跑的语句计数却涨了
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == JOB  # 前面已经确认的故障压过它
    assert "case n103304 记着 skipped" in text_of(out) and "涨" in text_of(out)  # 但这一笔照样列出来
    ev = driver(refused={2: "pool_exhausted"}, skipped=[3])  # 停下的是拒绝（BLOCKED）：证据对不上排在前面
    for after in ("102", None, "abc"):
        ev.meta["case.3.launches_before"] = "101"
        if after is None:
            ev.meta.pop("case.3.launches_after", None)  # 计数只写了一个
        else:
            ev.meta["case.3.launches_after"] = after  # 涨了、或写的不是数
        out = judge(ev, tmp_path)
        assert (out.code, out.cls) == INCOMPLETE and "case n103304 记着 skipped" in out.note, after
        assert ("涨" in out.note) is (after == "102")
        assert ("要么都不写、要么都写成非负整数" in out.note) is (after != "102")


def test_a_driver_that_leaves_the_rest_unrecorded_gets_the_stopping_class_not_a_missing_record(tmp_path):
    ev = driver(faulted={2: "job_fault"}, skipped=[3])
    for key in [key for key in ev.meta if key.startswith("case.3.")]:
        del ev.meta[key]
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == JOB  # 停下的那条语句是故障：确认的不通过，压过「后面没有记录」
    assert "后面的 case 没有记录（驱动停在 case n5000，该记 skipped）" in text_of(out)
    ev = driver(skipped=[3])  # 没有停下的理由、后面又不在：证据不全
    for key in [key for key in ev.meta if key.startswith("case.3.")]:
        del ev.meta[key]
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == INCOMPLETE and "case.3" in out.note


def test_skipped_with_no_refusal_or_fault_before_it_is_evidence_that_does_not_add_up(tmp_path):
    out = judge(driver(skipped=[2, 3]), tmp_path)
    assert (out.code, out.cls) == INCOMPLETE
    assert "case n5000 记着 skipped" in out.note and "前面却没有记着拒绝或故障的语句" in out.note
    shown = text_of(out)
    assert "case n103304 记着 skipped" in shown  # 每一条都列
    assert (
        "evidence PASS" in shown and "launches BLOCKED" in shown
    )  # 记在 launches 项里，不当结构上的毛病挡住别的项


def test_a_statement_that_ran_after_a_skipped_one_is_evidence_that_does_not_add_up(tmp_path):
    out = judge(driver(refused={1: "pool_exhausted"}, skipped=[2]), tmp_path)
    assert (out.code, out.cls) == INCOMPLETE  # 拒绝本来是 other，对不上的压过它
    assert "case n103304" in out.note and "skipped 之后只许全是 skipped" in out.note


def test_a_refusal_or_fault_after_a_skipped_one_does_not_count_as_the_stop_before_it(tmp_path):
    ev = driver(refused={3: "pool_exhausted"}, skipped=[2])  # skipped 在前、拒绝在后：前面没有停下的理由
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == INCOMPLETE
    assert "case n5000 记着 skipped" in out.note and "case n103304" in text_of(out)


def test_a_failure_in_another_item_still_decides_when_the_skips_do_not_add_up(tmp_path):
    ev = driver(skipped=[2, 3])  # 驱动在数值不对时自己停下、后面记 skipped：那不是拒绝或故障
    flip(ev, "n1024.out", 4)
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == NUMERIC and "n1024" in out.note
    assert "case n5000 记着 skipped" in text_of(out)  # skipped 对不上的那一笔照样列在报告里


def test_a_fault_the_journal_records_at_another_level_takes_the_more_severe_class(tmp_path):
    ev = driver(faulted={2: "job_fault"}, skipped=[3])
    inj(2, "result job_fault", "result device_fault", "out.txt")(ev)
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == DEVICE
    assert "驱动记着这条语句出了作业级故障" in out.note and "取更严的" in out.note
    ev = driver(faulted={2: "device_fault"}, skipped=[3])  # 驱动亲眼见到的是设备级：日志写成作业级也不降级
    inj(2, "result device_fault", "result job_fault", "out.txt")(ev)
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == DEVICE and "驱动记着这条语句出了设备级故障" in out.note


def test_a_fault_whose_journal_entry_was_never_finished_is_still_the_drivers_fault(tmp_path):
    ev = driver(faulted={2: "job_fault"}, skipped=[3])
    del ev.files[launch_file(2, "out.txt")]
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == JOB and "发射 0002 在日志里没有结局" in out.note
    assert "没有 out.txt" in text_of(out)  # 日志没写全也列出来
    assert "没有计数交代" not in text_of(out)  # 这次发射归给出故障的那条语句


TWO_LEVELS = [("job_fault", "device_fault"), ("device_fault", "job_fault")]


@pytest.mark.parametrize("levels", TWO_LEVELS, ids=["job first", "device first"])
def test_a_device_level_fault_outranks_a_job_level_one_in_the_same_journal(tmp_path, levels):
    # 驱动本该在第一次故障就停下；写成没停也要判对：设备级故障要保现场，作业级的不碰板，取更严的，不取先出现的
    out = judge(driver(faulted={1: levels[0], 2: levels[1]}, skipped=[3]), tmp_path)
    assert (out.code, out.cls) == DEVICE, text_of(out)
    seq = 1 + levels.index("device_fault")
    assert out.note.startswith(f"发射 {seq:04d} 的结局是 device_fault"), out.note
    assert "结局是 job_fault" in text_of(out)  # 作业级那一笔照样列在报告里


@pytest.mark.parametrize("damage", ["contract", "behavior"])
def test_a_fault_outranks_a_contract_violation_and_a_behavior_mismatch_in_the_same_evidence(tmp_path, damage):
    plan = [2, 1, 1] if damage == "behavior" else None  # 第 1 条语句多发了一次
    ev = driver(faulted={2: "job_fault"}, skipped=[3], launches=plan)
    if damage == "contract":
        inj(1, PTR, "x_ptr 0xc0000020 2048")(ev)  # 发射 1 的指针实参与烘进的地址不符：本该被守卫拒
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == JOB, text_of(out)
    assert ("contract_violation" if damage == "contract" else "多发了") in text_of(out)  # 那一笔照样列出来


def test_a_device_level_fault_outranks_a_job_level_one_when_the_backend_name_is_unreadable(tmp_path):
    ev = driver(faulted={1: "job_fault", 2: "device_fault"}, skipped=[3])
    del ev.meta["backend"]
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == DEVICE and "发射 0002 的结局是 device_fault" in out.note, text_of(out)


def test_a_fault_the_journal_has_no_entry_for_is_the_drivers_word(tmp_path):
    ev = driver(faulted={2: "job_fault"}, skipped=[3])
    for name in ("abi.txt", "in.txt", "out.txt"):
        del ev.files[launch_file(2, name)]
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == JOB and "日志里没有这次发射的记录" in out.note


def test_a_stopped_rehearsal_is_a_dry_run_that_names_the_real_class(tmp_path):
    ev = driver(backend="fake", faulted={2: "job_fault"}, skipped=[3])
    out = judge(ev, tmp_path, allow_fake=True)
    assert (out.code, out.cls) == (2, "dry_run") and "本来的结局是 job_fault" in out.note


def test_the_hash_of_a_faulted_launch_is_compared_with_the_recorded_one(tmp_path):
    ev = driver(faulted={2: "job_fault"}, skipped=[3])
    ev.meta["case.2.recorded_elf_hash"] = "0x1 0x2"
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == JOB  # 判定看 launches 里的故障（FAIL 压过别的）
    assert "case n5000 发射 0002 的 elf_hash" in text_of(out) and "elf_hash BLOCKED" in text_of(out)


# ---- 驱动停在第一个不过的地方、后面什么也没记：按证据已有的部分逐项下结论 ----


def cut(ev: Evidence, last: int) -> Evidence:
    return stopped_after(ev, N1, last)


def numeric_stop() -> Evidence:
    ev = driver()
    flip(ev, "n1024.out", 0)
    return cut(ev, 1)


def guard_stop() -> Evidence:
    ev = driver()
    inj(1, PTR, "x_ptr 0xc0000020 2048")(ev)
    return cut(ev, 1)


def old_style_fault_stop(word: str) -> Evidence:
    """不认识故障结局的旧驱动：日志是设备层写得出的（计数不动、有一条故障），语句记成 ok，后面不在。"""
    ev = driver(faulted={2: word})
    ev.meta["case.2.outcome"] = "ok"  # .want 与 .out 本来就没有（故障之后读不回来）
    return cut(ev, 2)


TRUNCATED = [
    pytest.param(numeric_stop, NUMERIC, "n1024", id="numeric mismatch in the first case"),
    pytest.param(guard_stop, CONTRACT, "misaligned", id="guard violation in the first launch"),
    pytest.param(
        lambda: cut(driver(launches=[0, 1, 1]), 1),
        BEHAVIOR,
        "增量是 0",
        id="launch count 0 in the first case",
    ),
    pytest.param(
        lambda: cut(driver(refused={1: "misaligned"}), 1),
        OTHER,
        "misaligned",
        id="guard refusal in the first case",
    ),
    pytest.param(
        lambda: cut(driver(rejected={2: "program_area_exhausted"}), 2),
        OTHER,
        "program_area_exhausted",
        id="rejected after begin in the second case",
    ),
    pytest.param(
        lambda: cut(driver(unfinished={2}), 2),
        INCOMPLETE,
        "日志没写全",
        id="journal unfinished in the second case",
    ),
    pytest.param(
        lambda: cut(driver(faulted={2: "job_fault"}), 2), JOB, "发射 0002 的结局是 job_fault", id="job fault"
    ),
    pytest.param(
        lambda: cut(driver(faulted={2: "device_fault"}), 2),
        DEVICE,
        "发射 0002 的结局是 device_fault",
        id="device fault",
    ),
    pytest.param(lambda: old_style_fault_stop("job_fault"), JOB, "job_fault", id="old-style job fault"),
    pytest.param(
        lambda: old_style_fault_stop("device_fault"), DEVICE, "device_fault", id="old-style device fault"
    ),
]


@pytest.mark.parametrize(("make", "expected", "needle"), TRUNCATED)
def test_a_driver_that_stops_without_marking_the_rest_still_gets_the_class_of_what_it_found(
    tmp_path, make, expected, needle
):
    out = judge(make(), tmp_path)
    assert (out.code, out.cls) == expected, text_of(out)
    assert needle in out.note, out.note


def test_a_confirmed_failure_outranks_the_missing_tail_but_the_tail_is_still_listed(tmp_path):
    out = judge(numeric_stop(), tmp_path)
    assert (out.code, out.cls) == NUMERIC
    shown = text_of(out)
    assert "evidence BLOCKED" in shown and "meta.txt 里没有 case.2 的任何记录" in shown  # 缺的照样列出来
    assert "outputs FAIL" in shown and "launches PASS" in shown  # 只判了前面那一条，别的项照常有结论


def test_a_missing_tail_after_a_stop_is_only_a_note_but_a_missing_tail_after_nothing_is_incomplete(tmp_path):
    out = judge(cut(driver(refused={1: "misaligned"}), 1), tmp_path)
    assert (out.code, out.cls) == OTHER  # 驱动停在拒绝上，后面没有记录是它该有的样子
    assert "inputs SKIP" in text_of(out) and "outputs SKIP" in text_of(out)  # 一条也没跑成：没有东西可比
    assert "后面的 case 没有记录（驱动停在 case n1024，该记 skipped）" in text_of(out)
    assert "evidence BLOCKED" not in text_of(out)
    out = judge(cut(driver(), 2), tmp_path)  # 前面一切正常、后面却不见了：不知道驱动出了什么事
    assert (out.code, out.cls) == INCOMPLETE and "meta.txt 里没有 case.3 的任何记录" in out.note


def test_a_case_with_some_keys_but_not_all_is_incomplete_even_after_a_stop(tmp_path):
    ev = cut(driver(faulted={1: "device_fault"}), 1)
    ev.meta["case.2.name"] = "n5000"  # 记了一半：不是「没有记录」
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == DEVICE  # 故障照报
    assert "meta.txt 缺 case.2 的 outcome launches_before launches_after" in text_of(out)
    ev = cut(driver(refused={1: "misaligned"}), 1)
    ev.meta["case.2.name"] = "n5000"
    out = judge(ev, tmp_path)
    assert (
        out.code,
        out.cls,
    ) == INCOMPLETE and "meta.txt 缺 case.2 的" in out.note  # 拒绝只是 BLOCKED：记一半的更要紧


def test_a_gap_in_the_recorded_cases_is_incomplete(tmp_path):
    ev = driver()
    for key in [key for key in ev.meta if key.startswith("case.2.")]:
        del ev.meta[key]
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == INCOMPLETE and "case.2" in out.note and "case.3" in out.note
    flip(ev, "n103304.out", 4)  # 缺口后面的 case 不算数：只到第一个没有记录的 case 为止
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == INCOMPLETE and "case n103304：" not in text_of(out)


def test_cases_after_the_first_one_that_cannot_be_read_do_not_count(tmp_path):
    ev = driver()
    ev.meta["case.2.outcome"] = "rejected"  # 写法不对：读到这里为止
    flip(ev, "n103304.out", 4)  # 后面的数值不对不算数，也不能错位算到别的 case 头上
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == INCOMPLETE and "outcome 要写" in out.note
    assert "case n103304：" not in text_of(out) and "case n5000：" not in text_of(out)  # 读到哪里报到哪里
    assert "case n1024：" in text_of(out)


def test_a_launch_the_records_do_not_account_for_is_only_reconciled_when_the_records_are_complete(tmp_path):
    ev = cut(driver(refused={2: "misaligned"}), 2)
    ev.files.update({k: v for k, v in driver().files.items() if k.startswith("launches/0002-")})
    out = judge(ev, tmp_path)  # 日志里多出一条没有语句记着的发射：缺尾的证据里不当「没有计数交代」报
    assert (out.code, out.cls) == OTHER and "没有计数交代" not in text_of(out)
    ev = driver(refused={2: "misaligned"}, skipped=[3])  # 记录齐了：同样的多出来的发射就要报
    ev.files.update({k: v for k, v in driver().files.items() if k.startswith("launches/0002-")})
    assert "没有计数交代" in text_of(judge(ev, tmp_path))


@pytest.mark.parametrize("text", ["abc", "-1", "", "1.5"])
def test_a_launch_delta_that_is_not_a_count_is_incomplete_evidence(tmp_path, text):
    ev = driver()
    ev.meta["launch_delta"] = text
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == INCOMPLETE and "launch_delta 要是非负整数" in out.note


def test_evidence_of_another_gate_is_not_read_any_further(tmp_path):
    ev = driver()  # n1 的证据，拿去当 add 判：case 名对得上，更不能往下读
    ev.meta["gate"] = "add"
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == INCOMPLETE and "证据是关口 'add' 的，不是 'n1' 的" in out.note
    assert "case n1024：" not in text_of(out) and "launches SKIP" in text_of(out)


def test_g1a1_the_examples_own_fail_does_not_ask_for_the_files_it_never_wrote(tmp_path):
    ev = build("g1a-1")
    all_of(
        run_edit("class = ok", "class = numeric_mismatch"),
        run_edit("code = 0", "code = 1"),
        run_edit("result = PASS", "result = FAIL"),
    )(ev)
    drop_lines("run.txt", b"size n=103304")(ev)  # 示例停在第二个规模：第三个规模没有记录与文件
    for suffix in ("a", "b", "want", "out_cold", "out_hit"):
        del ev.files[f"sizes_n103304_{suffix}.bin"]
    out = judge(ev, tmp_path, "g1a-1")
    assert (out.code, out.cls) == NUMERIC and "跑作业的程序" in out.note
    assert "sizes_n103304" not in text_of(out)


GATE_STOPS = [
    ({"status": "NoDevice"}, LIFECYCLE, "NoDevice"),
    ({"drt_version": "0x04000000"}, ENV, "0x04000000"),
    ({"drt_version": "-"}, ENV, "读不到"),
]
GATE_STOP_IDS = ["status gate", "version-word gate", "unreadable version word"]


@pytest.mark.parametrize(("changes", "expected", "needle"), GATE_STOPS, ids=GATE_STOP_IDS)
def test_the_head_a_real_driver_writes_before_checking_the_gates_is_judged_the_same(
    tmp_path, changes, expected, needle
):
    # 两份真驱动开成设备后先写头（含 launch_delta = 0），再核闸；闸核不过就停在这里，头里没有 case 记录
    ev = Evidence(dirs=["launches"])
    head = {
        "gate": "n1",
        "backend": "dort",
        "status": "Success",
        "drt_version": "0x03010101",
        "allow_pending": "yes",
    }
    ev.meta = {**head, **changes, "launch_delta": "0"}
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == expected and needle in out.note, text_of(out)
    shown = text_of(out)
    assert "meta.txt 缺 launch_delta" not in shown  # 头里有它：缺的只有 case 记录，另记一笔，不改闸的类
    assert "meta.txt 里没有 case.1 的任何记录" in shown
    if "drt_version" in changes:  # 放行未知版本字之后，缺的只剩 case 记录
        out = judge(ev, tmp_path, allow_unknown_drt=True)
        assert (out.code, out.cls) == INCOMPLETE and "meta.txt 里没有 case.1 的任何记录" in out.note
        assert "meta.txt 缺 launch_delta" not in text_of(out)


@pytest.mark.parametrize(("changes", "expected", "needle"), GATE_STOPS, ids=GATE_STOP_IDS)
def test_the_status_and_version_gates_judge_the_header_before_anything_else_is_written(
    tmp_path, changes, expected, needle
):
    ev = Evidence(dirs=["launches"])
    ev.meta = {
        "gate": "n1",
        "backend": "dort",
        "status": "Success",
        "drt_version": "0x03010101",
        "allow_pending": "yes",
        **changes,
    }
    out = judge(ev, tmp_path)  # 驱动在闸上停下：还没写 launch_delta，一个 case 也没有
    assert (out.code, out.cls) == expected and needle in out.note, text_of(out)
    assert "launches SKIP" in text_of(out) and "inputs SKIP" in text_of(out)  # 什么也没跑：不是空的 PASS
    shown = run_cli(ev, tmp_path, "n1")
    assert verdict(shown)[:2] == (("BLOCKED", expected[1]))
    # 放行未知版本字之后，缺的 launch_delta 与 case 才是问题
    if "drt_version" in changes:
        out = judge(ev, tmp_path, allow_unknown_drt=True)
        assert (out.code, out.cls) == INCOMPLETE and "meta.txt 缺 launch_delta" in text_of(out)


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"status": "NoDevice"}, LIFECYCLE),
        ({"drt_version": "0x04000000"}, ENV),
    ],
    ids=["status gate", "version-word gate"],
)
def test_the_gates_still_look_at_the_readable_keys_when_meta_is_malformed(tmp_path, changes, expected):
    ev = Evidence(dirs=["launches"])
    ev.meta = {
        "gate": "n1",
        "backend": "dort",
        "status": "Success",
        "drt_version": "0x03010101",
        "allow_pending": "yes",
        **changes,
    }
    ev.meta_tail = "case.1.name = n1024\ncase.1.out\n"  # 最后一行写到一半（没有等号）
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == expected, text_of(out)  # 闸的类是确认的，不被 meta.txt 别处的毛病盖住
    assert "不是「键 = 值」" in text_of(out)  # 毛病另列


EXIT_LINE = "# 判定：BLOCKED（board_in_use 这块板被别的进程占着），退出码 2"


@pytest.mark.parametrize("shape", ["empty", "only the drivers last line", "no directory"])
def test_when_eager_open_raised_there_is_no_meta_txt_and_the_judge_says_incomplete_evidence(tmp_path, shape):
    # eager.open 自己抛异常：没有设备可读，驱动不写 meta.txt，末行照 window_kit 写原因与类；判卷读不到
    # meta.txt，判 BLOCKED evidence_incomplete（以驱动末行的类为准）。
    # 证据目录是空的、只有存着驱动末行的文本、或根本没建
    directory = tmp_path / "evidence"
    if shape != "no directory":
        directory.mkdir()
    if shape == "only the drivers last line":
        (directory / "driver-last-line.txt").write_text(EXIT_LINE + "\n", encoding="utf-8")
    before = sorted(path.name for path in directory.iterdir()) if directory.exists() else None
    result = cli("--gate", "n1", directory, "--require", ALL_ARG)
    assert verdict(result) == ("BLOCKED", "evidence_incomplete", 2), result.stdout
    last = result.stdout.splitlines()[-1]
    assert "读不到证据的后端名" in last and "没有 meta.txt" in last
    after = sorted(path.name for path in directory.iterdir()) if directory.exists() else None
    assert after == before and "meta.txt" not in (after or [])  # 判卷只读：不会替驱动写一个


def test_a_missing_launch_delta_alone_is_incomplete_evidence(tmp_path):
    ev = driver()
    del ev.meta["launch_delta"]
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == INCOMPLETE and "meta.txt 缺 launch_delta" in out.note
    assert "launches PASS" in text_of(out)  # 缺它不影响别的项照常判


def test_a_stop_on_a_refusal_without_launch_delta_is_incomplete_evidence_not_other(tmp_path):
    # 头没写全：缺的东西排在前面（头部不全是证据的毛病），被拒本来的类 other 退到后面
    ev = driver(refused={1: "misaligned"}, skipped=[2, 3])
    assert judge(ev, tmp_path).cls == "other"
    del ev.meta["launch_delta"]
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == INCOMPLETE and "meta.txt 缺 launch_delta" in out.note
    assert "misaligned" in text_of(out)  # 拒绝那一笔照样列在报告里


def test_a_missing_launch_delta_skips_the_total_reconciliation_only(tmp_path):
    ev = driver()
    del ev.meta["launch_delta"]
    shown = text_of(judge(ev, tmp_path))
    assert "加起来" not in shown and "launches PASS" in shown  # 每条语句的计数照核，总增量没有可对的


def test_a_job_fault_is_reported_even_when_meta_is_broken_or_has_no_backend(tmp_path):
    ev = driver(faulted={2: "job_fault"}, skipped=[3])
    ev.meta_tail = "status = Success\n"  # 重键：meta 不可信
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == JOB and "发射 0002 的结局是 job_fault" in out.note
    assert "写了两遍" in text_of(out)  # meta 的毛病另列
    ev = driver(faulted={2: "device_fault"}, skipped=[3])
    del ev.meta["backend"]  # 后端名读不到
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == DEVICE and "后端名读不到" in out.note
    ev = driver()
    del ev.meta["backend"]  # 没有故障：还是证据不全
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == INCOMPLETE


# ---- 头部读得出来的读数不被缺尾盖住：缺 backend 行的驱动证据、被杀的对照关 ----


@pytest.mark.parametrize(
    ("changes", "expected"),
    [({"status": "NoDevice"}, LIFECYCLE), ({"drt_version": "0x04000000"}, ENV)],
    ids=["status gate", "version-word gate"],
)
def test_the_gates_still_look_at_the_readable_keys_when_the_backend_line_is_missing(
    tmp_path, changes, expected
):
    ev = Evidence(dirs=["launches"])
    ev.meta = {
        "gate": "n1",
        "status": "Success",
        "drt_version": "0x03010101",
        "allow_pending": "yes",
        **changes,
    }  # 头部缺 backend
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == expected, text_of(out)  # 闸的类是确认的，不被「读不到后端名」盖住
    assert "后端名读不到" in out.note  # 缺的那一笔另报


def test_a_missing_backend_line_with_healthy_readings_is_still_incomplete_evidence(tmp_path):
    ev = Evidence(dirs=["launches"])
    ev.meta = {"gate": "n1", "status": "Success", "drt_version": "0x03010101", "allow_pending": "yes"}
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == INCOMPLETE and "读不到证据的后端名" in out.note


def test_a_waived_version_word_does_not_hide_the_missing_backend_line(tmp_path):
    ev = Evidence(dirs=["launches"])
    ev.meta = {"gate": "n1", "status": "Success", "drt_version": "0x04000000"}
    out = judge(ev, tmp_path, allow_unknown_drt=True)
    assert (out.code, out.cls) == INCOMPLETE and "读不到证据的后端名" in out.note


def test_a_journal_fault_still_outranks_a_gate_when_the_backend_line_is_missing(tmp_path):
    ev = driver(faulted={2: "job_fault"}, skipped=[3])
    del ev.meta["backend"]
    ev.meta["status"] = "NoDevice"
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == JOB and "发射 0002 的结局是 job_fault" in out.note  # FAIL 压过 BLOCKED


def killed(ev: Evidence) -> None:
    """对照关的示例被杀：run.txt 最后四行（note、class、code、result）没有写出来。"""
    for prefix in (b"note = ", b"class = ", b"code = ", b"result = "):
        drop_lines("run.txt", prefix)(ev)


def killed_with(*edits) -> Evidence:
    ev = build("g1a-1")
    killed(ev)
    for step in edits:
        step(ev)
    return ev


OPEN_OK = "open device=0 status=Success drt=0x03010101 known=yes allow_unknown=no last_fault=none"


@pytest.mark.parametrize(
    ("edits", "expected", "needle"),
    [
        ((run_edit(END_OK, END_OK.replace("none", "device_level")),), DEVICE, "last_fault 是 device_level"),
        ((run_edit(END_OK, END_OK.replace("none", "job_level")),), JOB, "last_fault 是 job_level"),
        ((run_edit(OPEN_OK, OPEN_OK.replace("none", "device_level")),), DEVICE, "open 记录里 last_fault"),
        ((run_edit("status=Success drt", "status=NoDevice drt"),), LIFECYCLE, "NoDevice"),
        ((run_edit("drt=0x03010101", "drt=0x04000000"),), ENV, "0x04000000"),
        (
            (
                run_edit(END_OK, END_OK.replace("none", "device_level")),
                run_edit("status=Success drt", "status=NoDevice drt"),
            ),
            DEVICE,
            "last_fault 是 device_level",
        ),
        ((), INCOMPLETE, "run.txt 没写全"),
    ],
    ids=[
        "end device fault",
        "end job fault",
        "open device fault",
        "open status",
        "unknown drt",
        "a fault outranks the status gate",
        "nothing wrong but unfinished",
    ],
)
def test_g1a1_the_readable_readings_are_judged_when_the_example_was_killed(tmp_path, edits, expected, needle):
    out = judge(killed_with(*edits), tmp_path, "g1a-1")
    assert (out.code, out.cls) == expected, text_of(out)
    assert needle in out.note, out.note
    assert "run.txt 没写全" in text_of(out)  # 没写全这一笔照样列在报告里


@pytest.mark.parametrize("finished", [False, True], ids=["killed", "complete"])
def test_g1a1_a_device_level_fault_outranks_a_job_level_one_across_open_and_end(tmp_path, finished):
    ev = build("g1a-1") if finished else killed_with()
    run_edit(OPEN_OK, OPEN_OK.replace("none", "job_level"))(ev)  # 开设备时就记着作业级故障，结束时记着设备级
    run_edit(END_OK, END_OK.replace("none", "device_level"))(ev)
    out = judge(ev, tmp_path, "g1a-1")
    assert (out.code, out.cls) == DEVICE and "end 记录里 last_fault 是 device_level" in out.note, text_of(out)
    assert "open 记录里 last_fault 是 job_level" in text_of(out)  # 作业级那一笔照样列出来


def test_g1a1_a_killed_example_before_its_end_record_still_has_its_open_record_judged(tmp_path):
    ev = killed_with(run_edit("status=Success drt", "status=NoDevice drt"))
    ev.files["run.txt"] = b"".join(  # 示例死在第一个规模之后：没有 end 记录，也没有后面的规模
        line + b"\n"
        for line in ev.files["run.txt"].split(b"\n")
        if line and not line.startswith((b"end ", b"size n=5000", b"size n=103304"))
    )
    out = judge(ev, tmp_path, "g1a-1")
    assert (out.code, out.cls) == LIFECYCLE and "NoDevice" in out.note, text_of(out)


def test_g1a1_a_waived_version_word_does_not_hide_that_the_example_was_killed(tmp_path):
    ev = killed_with(run_edit("drt=0x03010101", "drt=0x04000000"))
    out = judge(ev, tmp_path, "g1a-1", allow_unknown_drt=True)
    assert (out.code, out.cls) == INCOMPLETE and "run.txt 没写全" in out.note
    assert "放行了 DeviceRT 版本字 0x04000000" in out.note


def test_g1a1_an_example_that_judged_itself_is_not_second_guessed_by_the_readings(tmp_path):
    ev = build("g1a-1")
    all_of(
        run_edit("class = ok", "class = env_blocked"),
        run_edit("code = 0", "code = 2"),
        run_edit("result = PASS", "result = BLOCKED"),
        run_edit(END_OK, END_OK.replace("none", "job_level")),
    )(ev)
    out = judge(ev, tmp_path, "g1a-1")
    assert (out.code, out.cls) == ENV and "跑作业的程序" in out.note  # 示例自己判了的，原样带出


def test_a_guard_violation_is_reported_even_when_the_case_records_stop_short(tmp_path):
    ev = guard_stop()
    for key in [key for key in ev.meta if key.startswith("case.")]:
        del ev.meta[key]  # 一个 case 也没记：日志里违反守卫规则的发射照样报
    out = judge(ev, tmp_path)
    assert (out.code, out.cls) == CONTRACT and "misaligned" in out.note


def test_g1a1_the_examples_own_fail_is_not_hidden_by_a_bad_supplement(tmp_path):
    fail_device = all_of(
        run_edit("class = ok", "class = device_fault+needs_recovery"),
        run_edit("code = 0", "code = 1"),
        run_edit("result = PASS", "result = FAIL"),
    )
    for bad in ("没有等号的一行\n", "gate = n1\n", "gate = g1a-1\ngate = g1a-1\n"):
        ev = build("g1a-1")
        fail_device(ev)
        ev.meta_tail = bad
        out = judge(ev, tmp_path, "g1a-1")
        assert (out.code, out.cls) == DEVICE and "跑作业的程序" in out.note, bad
        assert "evidence" in text_of(out)  # 补充的毛病另列
    ev = build("g1a-1")
    run_edit(END_OK, END_OK.replace("none", "device_level"))(ev)
    ev.meta_tail = "没有等号的一行\n"
    out = judge(ev, tmp_path, "g1a-1")
    assert (out.code, out.cls) == DEVICE


def test_g1a1_the_examples_own_blocked_comes_before_a_bad_supplement(tmp_path):
    ev = build("g1a-1")
    all_of(
        run_edit("class = ok", "class = env_blocked"),
        run_edit("code = 0", "code = 2"),
        run_edit("result = PASS", "result = BLOCKED"),
    )(ev)
    ev.meta_tail = "没有等号的一行\n"
    out = judge(ev, tmp_path, "g1a-1")
    assert (out.code, out.cls) == ENV and "跑作业的程序" in out.note  # 示例的判定在前，补充的毛病另列
    assert "不是「键 = 值」" in text_of(out)


def test_g1a1_a_bad_supplement_does_not_stop_the_rest_from_being_judged(tmp_path):
    ev = build("g1a-1")
    ev.meta_tail = "没有等号的一行\n"
    ev.meta["case.1.recorded_elf_hash"] = "0x1 0x2"  # 补充坏了：里面记的哈希不可信，不拿来比（比了会判 FAIL）
    out = judge(ev, tmp_path, "g1a-1")
    assert (out.code, out.cls) == INCOMPLETE and "不是「键 = 值」" in out.note  # 证据不全，别的照常判
    assert "outputs PASS" in text_of(out) and "launches PASS" in text_of(out)
    flip(ev, "sizes_n1024_out_hit.bin", 0)
    out = judge(ev, tmp_path, "g1a-1")
    assert (out.code, out.cls) == NUMERIC  # 数值不对是确认的不通过：压过证据不全


# ---- 放行未知版本字：判定行里要看得出来；脚本旁的文件抢不到标准库的位置 ----

WAIVED = "放行了 DeviceRT 版本字 0x04000000（--allow-unknown-drt，要先报负责人）"


@pytest.mark.parametrize("gate", ["n1", "g1a-1"])
def test_a_waived_unknown_version_word_is_visible_on_the_verdict_line(tmp_path, gate):
    ev = build(gate)
    if gate == "n1":
        set_meta(drt_version="0x04000000")(ev)
    else:
        run_edit("drt=0x03010101", "drt=0x04000000")(ev)
    result = run_cli(ev, tmp_path, gate, "--allow-unknown-drt")
    assert verdict(result) == ("PASS", "ok", 0)
    assert WAIVED in result.stdout.splitlines()[-1]  # 放行不能悄悄混过去


def test_a_waived_word_is_visible_whatever_the_verdict_is(tmp_path):
    ev = driver()
    set_meta(drt_version="0x04000000")(ev)
    flip(ev, "n1024.out", 0)
    result = run_cli(ev, tmp_path, "n1", "--allow-unknown-drt")
    assert verdict(result) == ("FAIL", "numeric_mismatch", 1)
    assert WAIVED in result.stdout.splitlines()[-1]


def test_an_unreadable_version_word_that_was_waived_is_visible_too(tmp_path):
    ev = driver()
    set_meta(drt_version="-")(ev)
    out = judge(ev, tmp_path, allow_unknown_drt=True)
    assert (out.code, out.cls) == (0, "ok")
    assert "放行了读不到的 DeviceRT 版本字（--allow-unknown-drt，要先报负责人）" in out.note


@pytest.mark.parametrize("gate", ["n1", "g1a-1"])
def test_nothing_is_said_about_a_waiver_when_nothing_was_waived(tmp_path, gate):
    out = judge(build(gate), tmp_path, gate, allow_unknown_drt=True)  # 版本字是已知的：给了开关也没放行什么
    assert (out.code, out.cls) == (0, "ok") and "放行" not in out.note
    out = judge(build(gate, backend="fake"), tmp_path, gate, allow_fake=True, allow_unknown_drt=True)
    assert "放行" not in out.note  # 假后端没有版本字：不算放行
    ev = build(gate)  # 没给开关：未知版本字被拦下，说明里也没有「放行」
    if gate == "n1":
        set_meta(drt_version="0x04000000")(ev)
    else:
        run_edit("drt=0x03010101", "drt=0x04000000")(ev)
    out = judge(ev, tmp_path, gate)
    assert (out.code, out.cls) == ENV and "放行了" not in out.note


def test_a_script_does_not_let_the_files_beside_it_take_the_place_of_the_standard_library(tmp_path):
    copy = tmp_path / "copy"
    copy.mkdir()
    for name in (
        "judge_eager_common.py",
        "drt_words.py",
        "kabi_journal.py",
        "judge_eager_g1.py",
        "judge_eager_g2.py",
    ):
        shutil.copy(TOOLS / name, copy / name)
    (copy / "argparse.py").write_text("raise SystemExit(99)\n", encoding="utf-8")  # 抢标准库位置的同名文件
    (copy / "struct.py").write_text("raise SystemExit(98)\n", encoding="utf-8")
    for script in ("judge_eager_g1.py", "judge_eager_g2.py"):
        result = subprocess.run(
            [sys.executable, "-I", str(copy / script), "--help"], capture_output=True, text=True, check=False
        )
        assert result.returncode == 0 and "--gate" in result.stdout, (
            script,
            result.returncode,
            result.stderr,
        )


# ---- 必过清单、skip ----


def test_require_is_mandatory_for_dort_and_skips_must_be_zero(tmp_path):
    directory = place(driver(), tmp_path)
    for args in ((), ("--require", ""), ("--require", "backend,nonsense")):
        assert verdict(cli("--gate", "n1", directory, *args))[:2] == ("BLOCKED", "precondition")
    # dort 的证据：必过清单要把关口的每一项都列上，少列一项就不判
    short = cli("--gate", "n1", directory, "--require", ",".join(NO_HASH))
    assert verdict(short)[:2] == ("BLOCKED", "precondition")
    assert "elf_hash" in short.stdout.splitlines()[-1]
    # 没有窗前记下的哈希：elf_hash 判不了，必过项被跳过不算 PASS
    skipped = judge(driver(recorded=False), tmp_path)
    assert (skipped.code, skipped.cls) == INCOMPLETE and "必过项被跳过" in skipped.note
    # 假后端的演练也得给必过清单，写错项名一样拒（不然「什么都不要求」就成了 PASS）
    fake_dir = place(driver(backend="fake"), tmp_path)
    for args in (("--allow-fake",), ("--allow-fake", "--require", "nonsense")):
        assert verdict(cli("--gate", "n1", fake_dir, *args))[:2] == ("BLOCKED", "precondition")
    # 假后端的演练也要把必过清单列全（--allow-fake 只放过「证据来自假后端」，
    # 不放过计划与清单对不上）：少列一项不判
    fake = judge(driver(backend="fake", recorded=False), tmp_path, require=NO_HASH, allow_fake=True)
    assert (fake.code, fake.cls) == (2, "precondition") and "elf_hash" in fake.note
    # 列全了而这一项判不了（没有窗前记下的哈希）：演练里也是必过项被跳过，不是 PASS
    needed = judge(driver(backend="fake", recorded=False), tmp_path, allow_fake=True)
    assert (needed.code, needed.cls) == (2, "dry_run") and "evidence_incomplete" in needed.note


SCENARIOS = {
    "pass": ("n1", {}, lambda ev: None, (), ("PASS", "ok", 0)),
    "numeric mismatch": ("n1", {}, flip_at("n1024.out"), (), ("FAIL", "numeric_mismatch", 1)),
    "wrong backend": ("n1", {}, set_meta(backend="fake"), (), ("FAIL", "backend_mismatch", 1)),
    "dry run": ("n1", {"backend": "fake"}, lambda ev: None, ("--allow-fake",), ("PASS", "dry_run", 0)),
    "bad status": ("n1", {}, set_meta(status="NoDevice"), (), ("BLOCKED", "hardware_lifecycle_failure", 2)),
    "unknown DeviceRT": ("n1", {}, set_meta(drt_version="0x1"), (), ("BLOCKED", "env_blocked", 2)),
    "allowed unknown DeviceRT": (
        "n1",
        {},
        set_meta(drt_version="0x1"),
        ("--allow-unknown-drt",),
        ("PASS", "ok", 0),
    ),
    "launch count": ("n1", {"launches": [1, 2, 1]}, lambda ev: None, (), ("FAIL", "behavior_mismatch", 1)),
    "contract": ("n1", {}, inj(1, "grid 1 1 1", "grid 2 1 1"), (), ("FAIL", "contract_violation", 1)),
    "elf hash": (
        "n1",
        {},
        set_meta(case__1__recorded_elf_hash="0x1 0x2"),
        (),
        ("BLOCKED", "evidence_incomplete", 2),
    ),
    "refused": ("n1", {"refused": {2: "pool_exhausted"}}, lambda ev: None, (), ("BLOCKED", "other", 2)),
    "rejected after begin": (
        "n1",
        {"rejected": {2: "program_area_exhausted"}},
        lambda ev: None,
        (),
        ("BLOCKED", "other", 2),
    ),
    "stopped at a job fault": (
        "n1",
        {"faulted": {2: "job_fault"}, "skipped": [3]},
        lambda ev: None,
        (),
        ("FAIL", "job_fault", 1),
    ),
    "stopped at a device fault": (
        "n1",
        {"faulted": {1: "device_fault"}, "skipped": [2, 3]},
        lambda ev: None,
        (),
        ("FAIL", "device_fault+needs_recovery", 1),
    ),
    "stopped at a rejection": (
        "n1",
        {"refused": {2: "pool_exhausted"}, "skipped": [3]},
        lambda ev: None,
        (),
        ("BLOCKED", "other", 2),
    ),
    "skipped without a stop": (
        "n1",
        {"skipped": [3]},
        lambda ev: None,
        (),
        ("BLOCKED", "evidence_incomplete", 2),
    ),
    "launch done but not journaled": (
        "n1",
        {"unfinished": {2}},
        lambda ev: None,
        (),
        ("BLOCKED", "evidence_incomplete", 2),
    ),
    "g1a-1 pass": ("g1a-1", {"recorded": True}, lambda ev: None, (), ("PASS", "ok", 0)),
    "g1a-1 elf hash differs": (
        "g1a-1",
        {"recorded": True},
        set_meta(case__1__recorded_elf_hash="0x1 0x2"),
        (),
        ("FAIL", "behavior_mismatch", 1),
    ),
    "g1a-1 elf hash not comparable": (
        "g1a-1",
        {"recorded": True},
        set_meta(case__1__recorded_addrs="0x1 0x2 0x3"),
        (),
        ("PASS", "ok", 0),
    ),
    "g1a-1 numeric": ("g1a-1", {}, flip_at("sizes_n1024_out_hit.bin"), (), ("FAIL", "numeric_mismatch", 1)),
}


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_every_outcome_ends_with_a_verdict_line(tmp_path, name):
    gate, kwargs, damage, extra, expected = SCENARIOS[name]
    ev = build(gate, **kwargs)
    damage(ev)
    result = run_cli(ev, tmp_path, gate, *extra)
    assert verdict(result) == expected, result.stdout


def test_usage_and_script_errors_also_end_with_a_verdict_line(tmp_path, monkeypatch, capsys):
    directory = place(driver(), tmp_path)
    for args in (
        (),
        ("--gate", "n1"),
        ("--gate", "nonsense", directory, "--require", ALL_ARG),
        ("--gate", "n1", tmp_path / "nowhere", "--require", ALL_ARG),
        ("--gate", "n1", directory, "--require", ALL_ARG, "--backend", "fake"),
    ):
        assert verdict(cli(*args))[0] == "BLOCKED"
    monkeypatch.setattr(common.Gate, "run", lambda *args, **kwargs: 1 / 0)
    code = g1.main(["--gate", "n1", str(directory), "--require", ALL_ARG])
    match = VERDICT.fullmatch(capsys.readouterr().out.rstrip("\n").splitlines()[-1])
    assert match and (code, match[2]) == (2, "script_error")


def test_help_is_not_a_run_and_has_no_verdict_line():
    result = cli("--help")
    assert result.returncode == 0
    assert not any(line.startswith("# 判定：") for line in result.stdout.splitlines())


def test_judge_runs_under_python_dash_I_ignoring_the_cwd_and_never_writes_the_evidence(tmp_path):
    (tmp_path / "judge_eager_common.py").write_text(
        "raise SystemExit(99)\n", encoding="utf-8"
    )  # 当前目录里埋的同名文件
    directory = place(driver(), tmp_path)

    def snapshot():
        return [
            (str(p.relative_to(directory)), p.stat().st_size, p.stat().st_mtime_ns)
            for p in sorted(directory.rglob("*"))
        ]

    before = snapshot()
    result = cli("--gate", "n1", directory, "--require", ALL_ARG, cwd=tmp_path)
    assert verdict(result) == ("PASS", "ok", 0)
    assert snapshot() == before
