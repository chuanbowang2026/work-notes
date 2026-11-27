"""退役探针 P0a 的两份说明当场景用：尾块补齐、缓冲前后的哨兵、`pad` 余量（探针框架的测试）。

手写 CWX 的 P0a 不再能构建（docc 不收 CWX；P0a 取 docc 自带的 vadd，走步骤 ②a），
说明文件留着，目录里没有黄金源文件。两份说明：

- `p0a_4096`：n = 4096，整块 1024 个、没有尾块；
- `p0a_5000`：n = 5000，尾块 904 个元素补到 32 字节的整倍数 912 个（1824 字节）。

缓冲取补齐后的大小：kernel 在 a、b、c 里都碰 `round_up(2n, 32)` 字节（5000 是 10016，不是 10000）；a、b 末尾
补出来的字节上传零（说明里 `pad`），参照连补出的元素一起算，c 里对应的余量是确定的零，也逐位比。守护字节：
哨兵缓冲 pre、post 各 512 字节、紧挨在 c 的前后（池块取 512 的倍数）；c 声明成整块的字节数，参照只算到补齐后的
范围，其后的尾巴（5000 是 224 字节）判卷核「与上传的相同」。
"""

from __future__ import annotations

import pytest
from probe_support import (
    ALL_ARG,
    POOL_BLOCK,
    PROBES,
    RIGHT,
    UNJUDGED,
    WRONG,
    addresses,
    bf16,
    cli,
    flip,
    judge,
    probe_desc,
    probe_judge,
    probe_refs,
    verdict,
    write_evidence,
)

SIZES = {"p0a_4096": 4096, "p0a_5000": 5000}
IDS = list(SIZES)


def padded_elements(n: int) -> int:
    """kernel 碰到的元素数：n 补到 32 字节的整倍数，bf16 是 16 个元素一组。"""
    return (n + 15) // 16 * 16


def load(probe_id: str):
    return probe_desc.load(PROBES / probe_id)


@pytest.mark.parametrize("probe_id", IDS)
def test_p0a_probes_are_described_as_the_in_window_control_gate(probe_id):
    desc = load(probe_id)
    assert desc.id == probe_id
    assert desc.isolates == ("E1", "E2", "E3")
    assert desc.in_window_judge is True
    assert (desc.reference, desc.criterion) == ("p0a_add", "bitwise")
    assert desc.launches == (probe_desc.Launch(1, 1),)
    assert desc.sentinel_fill not in (None, 0)  # 全 0 的哨兵挡不住「写了 0」
    assert [(b.name, b.role) for b in desc.layout] == [
        ("a", "in"),
        ("b", "in"),
        ("pre", "sentinel"),
        ("c", "out"),
        ("post", "sentinel"),
    ]
    assert [arg.name for arg in desc.args] == ["a", "b", "c"]
    n = SIZES[probe_id]
    touched = 2 * padded_elements(n)  # kernel 在 a、b、c 里都碰这么多字节：2n 补到 32 的整倍数
    sizes = {b.name: b.nbytes for b in desc.layout}
    assert (sizes["a"], sizes["b"]) == (touched, touched)  # 输入缓冲取补齐后的大小：5000 是 10016，不是 10000
    assert sizes["c"] == (touched + POOL_BLOCK - 1) // POOL_BLOCK * POOL_BLOCK  # c 声明成整块的字节数
    assert (sizes["pre"], sizes["post"]) == (POOL_BLOCK, POOL_BLOCK)
    assert desc.pad_bytes == touched - 2 * n  # 补出来的字节上传零：5000 是 16，4096 没有余量


@pytest.mark.parametrize("probe_id", IDS)
def test_p0a_sentinel_blocks_are_flush_against_the_output_buffer(probe_id):
    placed = addresses(load(probe_id))
    c_start, c_len = placed["c"]
    pre_start, pre_len = placed["pre"]
    assert pre_start + pre_len == c_start  # pre 的最后一个字节紧挨着 c 的第一个字节
    assert placed["post"][0] == c_start + c_len  # post 的第一个字节紧挨着 c 那一块的最后一个字节
    assert all(start % POOL_BLOCK == 0 for start, _ in placed.values())


def test_p0a_5000_has_a_tail_guard_of_at_least_one_dma_beat():
    # c 的数据（含补出来的 16 字节）是前 10016 字节，其后是 c 自己那块的 224 字节尾巴：kernel 只碰到 10016，
    # 尾块按 64 字节取整多写出去，就落在这一截里
    desc = load("p0a_5000")
    c = next(b for b in desc.layout if b.name == "c")
    assert c.nbytes - 2 * padded_elements(SIZES["p0a_5000"]) == 224 >= 64


@pytest.mark.parametrize("probe_id", IDS)
def test_p0a_values_respect_the_256_bound(probe_id):
    desc = load(probe_id)
    assert (
        max(desc.value_sets["a"]) + max(desc.value_sets["b"]) <= probe_refs.SMALL_INT_LIMIT
    )  # 127 + 127 = 254
    inputs = probe_refs.make_inputs(desc)
    sums = [
        probe_refs.word_to_int(w)
        for w in probe_refs.words(probe_refs.expected_outputs(desc, inputs, desc.launches[0])["c"])
    ]
    n = SIZES[probe_id]
    assert len(sums) == padded_elements(n)  # 参照连补出来的元素一起算
    assert max(sums) <= probe_refs.SMALL_INT_LIMIT
    assert max(sums[:n]) > 127  # 取值确实铺开了：数据里不是全 0 或全 1 的退化输入
    assert sums[n:] == [0] * (len(sums) - n)  # 补出来的元素是零加零：确定的零


@pytest.mark.parametrize("probe_id", IDS)
def test_p0a_host_reference_is_the_exact_elementwise_sum(probe_id):
    desc = load(probe_id)
    inputs = probe_refs.make_inputs(desc)
    (out,) = probe_refs.expected_outputs(desc, inputs, desc.launches[0]).values()
    a, b = (probe_refs.words(inputs[name]) for name in ("a", "b"))
    assert len(out) == 2 * padded_elements(SIZES[probe_id])  # 补齐后的范围：其后的尾巴不是参照的事
    assert [bf16(w) for w in probe_refs.words(out)] == [bf16(x) + bf16(y) for x, y in zip(a, b, strict=True)]


@pytest.mark.parametrize("probe_id", IDS)
def test_p0a_host_reference_bitwise_self_test(probe_id):
    desc = load(probe_id)
    assert probe_judge.self_test(desc) == []
    green = judge(desc, probe_judge.synthesize(desc))
    assert (green.code, green.cls, green.conclusion) == (0, "ok", RIGHT)
    n, touched = SIZES[probe_id], 2 * padded_elements(SIZES[probe_id])
    spots = {
        "c 的第一个字节": ("c.out.01", 0),
        "c 数据的最后一个字节": ("c.out.01", 2 * n - 1),
        "c 的最后一个字节（尾巴或数据）": ("c.out.01", -1),
        "pre 的最后一个字节": ("pre.out.01", -1),
        "post 的第一个字节": ("post.out.01", 0),
    }
    if touched > 2 * n:  # 补出来的余量：补齐的元素是确定的零，不是「内容没有意义」，错一位就是板上不对
        spots["c 补齐余量的第一个字节"] = ("c.out.01", 2 * n)
        spots["c 补齐余量的最后一个字节"] = ("c.out.01", touched - 1)
    if desc.layout[3].nbytes > touched:  # c 声明得比碰到的范围长：守护字节从 touched 起
        spots["c 守护字节的第一个字节"] = ("c.out.01", touched)
    for label, (name, at) in spots.items():
        ev = probe_judge.synthesize(desc)
        flip(ev, name, at)
        red = judge(desc, ev)
        assert (red.code, red.cls, red.conclusion) == (1, "numeric_mismatch", WRONG), label


def test_p0a_5000_overrun_into_the_tail_guard_is_reported_as_beyond_the_data():
    desc = load("p0a_5000")
    ev = probe_judge.synthesize(desc)
    # 尾块按 64 字节取整多写了 32 字节零：落在补齐后的范围（10016）之后、c 自己的尾巴里；pre、post 没动
    ev.files["c.out.01"] = ev.files["c.out.01"][:10016] + bytes(32) + ev.files["c.out.01"][10048:]
    out = judge(desc, ev)
    assert (out.code, out.cls, out.conclusion) == (1, "numeric_mismatch", WRONG)
    (line,) = (ln for ln in out.lines if ln.startswith("  发射 01"))
    assert "元素 5008" in line  # 数据加补齐余量是元素 0 至 5007，第一个不同的在 5008
    assert "尾部" in line  # 报告点明：这一处在参照算出的范围之后
    assert (
        out.lines.count(
            "检查项：backend PASS；evidence PASS；launches PASS；inputs PASS；sentinels PASS；outputs FAIL"
        )
        == 1
    )


def test_p0a_5000_padding_left_unwritten_is_a_data_mismatch_not_a_guard_hit():
    desc = load("p0a_5000")
    ev = probe_judge.synthesize(desc)
    # 数据写对了，补出来的 16 字节没写（还是上传的填充字节）：它们在参照算出的范围之内，判卷照常逐位比
    ev.files["c.out.01"] = (
        ev.files["c.out.01"][:10000] + bytes([desc.sentinel_fill]) * 16 + ev.files["c.out.01"][10016:]
    )
    out = judge(desc, ev)
    assert (out.code, out.cls, out.conclusion) == (1, "numeric_mismatch", WRONG)
    (line,) = (ln for ln in out.lines if ln.startswith("  发射 01"))
    assert "元素 5000" in line  # 数据是元素 0 至 4999，补出来的从 5000 起
    assert "尾部" not in line  # 不是守护字节被改：补出来的元素在参照算出的范围之内


@pytest.mark.parametrize("probe_id", IDS)
def test_p0a_inputs_end_in_the_padding_zeros(probe_id):
    desc = load(probe_id)
    n = SIZES[probe_id]
    inputs = probe_refs.make_inputs(desc)
    for name in ("a", "b"):
        assert len(inputs[name]) == 2 * padded_elements(n)  # 上传的就是补齐后的大小
        assert inputs[name][2 * n :] == bytes(
            2 * padded_elements(n) - 2 * n
        )  # 补出来的 16 字节（4096 没有）是零
        assert any(inputs[name][: 2 * n])  # 数据本身不是全零


def with_bytes(ev, name: str, offset: int, data: bytes) -> None:
    """证据里 `<name>.in` 从 offset 起换成 data，长度不变。"""
    raw = bytearray(ev.files[f"{name}.in"])
    raw[offset : offset + len(data)] = data
    ev.files[f"{name}.in"] = bytes(raw)


def refused_without_a_conclusion(desc, ev, word: str) -> None:
    """判卷对这份证据的输入不下结论：BLOCKED precondition，说清是哪一道输入核对没过，结论词是「未判」。"""
    out = judge(desc, ev)
    assert (out.code, out.cls, out.conclusion) == (2, "precondition", UNJUDGED), (out.code, out.cls, out.note)
    assert word in out.note and "不下结论" in out.note, out.note


@pytest.mark.parametrize("probe_id", IDS)
@pytest.mark.parametrize("name", ["a", "b"])
def test_p0a_the_judge_refuses_an_input_outside_the_declared_set_instead_of_judging_the_output(
    probe_id, name
):
    # 128 不在 0..127 里，可它与另一块的最大值 127 相加是 255，没越过 256 约束：参照自己算得出来，
    # 所以只有「判卷先核输入合同」这一道能拦住它；不拦就会拿板上其实对的输出去比一份错的参照，判成板上不对
    desc = load(probe_id)
    ev = probe_judge.synthesize(desc)
    with_bytes(ev, name, 0, probe_refs.to_bytes([probe_refs.int_to_word(128)]))
    refused_without_a_conclusion(desc, ev, "取值集合")


@pytest.mark.parametrize("name", ["a", "b"])
@pytest.mark.parametrize("padding", ["last byte flipped", "a valid integer", "all bytes set"])
def test_p0a_5000_the_judge_refuses_input_padding_that_is_not_zero(name, padding):
    # 补出来的 16 字节上传的该是零。「一个合法的小整数」那种在取值集合里、参照也算得出来（1 + 0 = 1），
    # 只有对余量单独核零才拦得住；翻一位那种连取值集合都不在，别的说法拒了也不算守住这一条，所以点名「补齐」
    desc = load("p0a_5000")
    ev = probe_judge.synthesize(desc)
    start = 2 * SIZES["p0a_5000"]
    if padding == "last byte flipped":
        flip(ev, f"{name}.in", -1)
    elif padding == "a valid integer":
        with_bytes(ev, name, start, probe_refs.to_bytes([probe_refs.int_to_word(1)]))
    else:
        with_bytes(ev, name, start, bytes([1]) * (len(ev.files[f"{name}.in"]) - start))
    refused_without_a_conclusion(desc, ev, "补齐")


@pytest.mark.parametrize("probe_id", IDS)
def test_p0a_an_input_of_the_wrong_length_is_incomplete_evidence_not_an_input_problem(probe_id):
    # 输入文件长度不对：证据不齐的核对排在输入合同之前，判 BLOCKED evidence_incomplete，点名那个文件
    desc = load(probe_id)
    ev = probe_judge.synthesize(desc)
    ev.files["a.in"] = ev.files["a.in"][:-2]
    out = judge(desc, ev)
    assert (out.code, out.cls, out.conclusion) == (2, "evidence_incomplete", UNJUDGED), out.note
    assert "a.in" in out.note


def test_p0a_the_command_line_verdict_for_a_bad_input_is_blocked_precondition_exit_2(tmp_path):
    desc = load("p0a_5000")
    ev = probe_judge.synthesize(desc)
    with_bytes(ev, "a", 2 * SIZES["p0a_5000"], probe_refs.to_bytes([probe_refs.int_to_word(1)]))
    result = cli(PROBES / "p0a_5000", write_evidence(ev, tmp_path / "ev"), "--require", ALL_ARG)
    assert verdict(result) == ("BLOCKED", "precondition", 2)
    assert "补齐" in result.stdout and f"结论 p0a_5000：{UNJUDGED}" in result.stdout


@pytest.mark.parametrize("probe_id", IDS)
def test_p0a_is_judged_in_the_window_pass_fail_blocked(tmp_path, probe_id):
    """用合成的证据走判卷脚本的命令行，核三种结局的末行（驱动脚本那一侧在 tests/rt/test_probe_drive*.py）。"""
    desc = load(probe_id)
    probe = PROBES / probe_id
    ok = probe_judge.synthesize(desc)
    assert verdict(cli(probe, write_evidence(ok, tmp_path / "ok"), "--require", ALL_ARG)) == ("PASS", "ok", 0)
    wrong = probe_judge.synthesize(desc)
    flip(wrong, "c.out.01", 0)
    result = cli(probe, write_evidence(wrong, tmp_path / "wrong"), "--require", ALL_ARG)
    assert verdict(result) == ("FAIL", "numeric_mismatch", 1)
    unjudged = probe_judge.synthesize(desc)
    unjudged.meta["launch_delta"] = "0"  # 一次发射也没发出去：没法判
    result = cli(probe, write_evidence(unjudged, tmp_path / "unjudged"), "--require", ALL_ARG)
    assert verdict(result) == ("BLOCKED", "evidence_incomplete", 2)
    assert f"结论 {probe_id}：未判" in result.stdout
