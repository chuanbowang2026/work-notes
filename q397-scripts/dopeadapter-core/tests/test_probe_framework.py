"""单算子探针框架的测试：说明文件的解析、主机参照、判卷库。

玩具探针 tests/data/probes/_toy 是 docc 自带 vadd 的缩小版（逐元素加，带一块哨兵缓冲），_toy_stride 是运行期
行距的搬数；P5 形状的说明（16 次发射、各带自己的 csr、前后各一块哨兵）在本文件里现拼，真探针的说明与黄金
CalVX 随各自的探针入库。
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
TOY = ROOT / "tests" / "data" / "probes" / "_toy"
# 探针工具互相按名字导入；判卷脚本在 python3 -I 下自己加这条路径（见 probe_judge.py），这里照同一个做法。
sys.path.insert(0, str(TOOLS))

import probe_desc  # noqa: E402
import probe_refs  # noqa: E402

TOY_TEXT = (TOY / "probe.txt").read_text(encoding="utf-8")


def toy(old: str, new: str) -> str:
    """玩具说明改一处；old 不在原文里就是测试写错了。"""
    assert old in TOY_TEXT, old
    return TOY_TEXT.replace(old, new)


def p5_text() -> str:
    """P5 形状的说明：一行 16 个位置的掩码（一块 out 缓冲、不读输入），前后各一块哨兵。

    16 次发射各带自己的 csr（valid 取 1 至 16）。真探针的说明在 tests/data/probes/p5，这里只借它的形状。
    """
    launches = "".join(f"launches = csr 1 {valid}\n" for valid in range(1, 17))
    return (
        "id = p5x\ntitle = 掩码（P5 的形状）\nisolates = M\nsource = cvx:kernel.cvx\n"
        "shape = 一行 16 个位置的 bf16 掩码\nargs = scores:ptr\nlayout = pre 32 sentinel\n"
        "layout = scores 32 out\nlayout = post 32 sentinel\ninputs = seed=1\nreference = p5_mask\n"
        f"criterion = bitwise\nsentinels = 0xA5\n{launches}"
    )


def test_desc_parses_and_rejects_unknown_keys():
    desc = probe_desc.load(TOY)
    assert (desc.id, desc.isolates, desc.source) == (
        "_toy",
        ("CT01", "CT03", "CT18"),
        "mlir:vadd16.calvx.mlir",
    )
    assert [(b.name, b.nbytes, b.role) for b in desc.layout] == [
        ("a", 32, "in"),
        ("b", 32, "in"),
        ("c", 32, "out"),
        ("guard", 32, "sentinel"),
    ]
    assert [(a.name, a.kind) for a in desc.args] == [("a", "ptr"), ("b", "ptr"), ("c", "ptr")]
    assert desc.launches == (probe_desc.Launch(1, 1),)
    assert (desc.seed, desc.sentinel_fill, desc.reference) == (20261026, 0xA5, "p0a_add")
    assert desc.in_window_judge is True
    assert desc.control is None
    assert desc.value_sets == {"a": tuple(range(128)), "b": tuple(range(128))}
    with pytest.raises(probe_desc.DescError, match="不认识的键 'colour'"):
        probe_desc.parse(TOY_TEXT + "colour = red\n")


@pytest.mark.parametrize("key", ["expected_dma", "diff", "whole_model_hashes"])
def test_desc_rejects_the_keys_this_version_does_not_have(key):
    with pytest.raises(probe_desc.DescError, match=f"不认识的键 '{key}'"):
        probe_desc.parse(TOY_TEXT + f"{key} = x\n")


@pytest.mark.parametrize("criterion", ["cosine>=0.999", "ulp1"])
def test_desc_rejects_the_criteria_this_version_does_not_have(criterion):
    with pytest.raises(probe_desc.DescError, match="只有 bitwise"):
        probe_desc.parse(toy("criterion = bitwise", f"criterion = {criterion}"))


MALFORMED = {
    "missing key": (TOY_TEXT.replace("reference = p0a_add\n", ""), "缺必填的键 reference"),
    "key twice": (TOY_TEXT + "title = 又一个\n", "写了两遍"),
    "no equals": (TOY_TEXT + "garbage\n", "键 = 值"),
    "bad role": (toy("c 32 out", "c 32 output"), "角色"),
    "odd bytes": (toy("c 32 out", "c 33 out"), "偶数"),
    "ptr arg is not a buffer": (toy("c:ptr", "z:ptr"), "ptr 实参要恰是"),
    "sentinel buffer without fill": (TOY_TEXT.replace("sentinels = 0xA5\n", ""), "要写 sentinels"),
    "fill without sentinel buffer": (toy("layout = guard 32 sentinel\n", ""), "没有 sentinel 缓冲"),
    "csr zero": (toy("csr 1 1", "csr 1 0"), "至少 1"),
    "negative value": (toy("a=0..127", "a=-1..127"), "非负"),
    "input set missing": (toy(" b=0..127", ""), "inputs"),
    "bad regex": (TOY_TEXT + "src_expect = ( 1\n", "正则"),
    "regex matching the empty string": (TOY_TEXT + "src_expect = x* 1\n", "空串"),
}


@pytest.mark.parametrize(("text", "needle"), list(MALFORMED.values()), ids=list(MALFORMED))
def test_desc_rejects_malformed_descriptions(text, needle):
    with pytest.raises(probe_desc.DescError, match=re.escape(needle)):
        probe_desc.parse(text)


def test_desc_load_requires_the_directory_name_to_be_the_id(tmp_path):
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "probe.txt").write_text(TOY_TEXT, encoding="utf-8")
    with pytest.raises(probe_desc.DescError, match="目录名"):
        probe_desc.load(tmp_path / "other")
    with pytest.raises(probe_desc.DescError, match="读不了"):
        probe_desc.load(tmp_path / "nowhere")


def small_ints(first_a: int, first_b: int) -> dict[str, bytes]:
    """a、b 各 16 个元素：第一个取给定的值，其余是 0。"""
    column = lambda first: probe_refs.to_bytes([probe_refs.int_to_word(first)] + [0] * 15)  # noqa: E731
    return {"a": column(first_a), "b": column(first_b)}


def test_small_int_reference_stops_at_256():
    desc = probe_desc.parse(toy("a=0..127 b=0..127", "a=0..200 b=0..200"))  # 集合开宽了：和可以到 400
    launch = desc.launches[0]
    at_limit = probe_refs.p0a_add(desc, small_ints(200, 56), launch)["c"]
    assert probe_refs.words(at_limit)[0] == probe_refs.int_to_word(256) == 0x4380
    with pytest.raises(probe_refs.InputOutOfBound, match="输入越界"):
        probe_refs.p0a_add(desc, small_ints(200, 57), launch)


def test_p0a_reference_is_the_exact_small_integer_sum():
    desc = probe_desc.load(TOY)
    a, b = list(range(16)), [100 + i for i in range(16)]
    inputs = {
        name: probe_refs.to_bytes(map(probe_refs.int_to_word, values))
        for name, values in (("a", a), ("b", b))
    }
    out = probe_refs.p0a_add(desc, inputs, desc.launches[0])
    assert list(out) == ["c"]
    assert [probe_refs.word_to_int(w) for w in probe_refs.words(out["c"])] == [
        x + y for x, y in zip(a, b, strict=True)
    ]
    assert [probe_refs.int_to_word(v) for v in (0, 1, 255)] == [0x0000, 0x3F80, 0x437F]
    for word in (0x3FC0, 0x8000, 0xFF80, 0x7FC0):  # 1.5、-0、-inf、NaN 都不是非负整数
        with pytest.raises(probe_refs.InputOutOfBound):
            probe_refs.word_to_int(word)


def test_make_inputs_is_deterministic_and_stays_in_the_declared_set():
    desc = probe_desc.load(TOY)
    first = probe_refs.make_inputs(desc)
    assert first == probe_refs.make_inputs(desc)
    assert set(first) == {"a", "b"}
    assert first["a"] != first["b"]
    assert probe_refs.make_inputs(probe_desc.parse(toy("seed=20261026", "seed=7")))["a"] != first["a"]
    probe_refs.check_inputs(desc, first)
    too_big = {**first, "a": probe_refs.to_bytes([probe_refs.int_to_word(128)] * 16)}
    with pytest.raises(probe_refs.InputOutOfBound, match="取值集合"):
        probe_refs.check_inputs(desc, too_big)
    with pytest.raises(probe_refs.InputOutOfBound, match="长度"):
        probe_refs.check_inputs(desc, {**first, "a": first["a"][:-2]})


#: 玩具说明加补齐：a、b 各 32 字节，最后 8 字节（4 个元素）是补出来的余量，上传零；c 的参照连它们一起算。
PADDED = toy("a=0..127 b=0..127", "a=0..127 b=0..127 pad=8")


def test_desc_reads_the_input_padding_and_it_defaults_to_none():
    assert probe_desc.parse(PADDED).pad_bytes == 8
    assert probe_desc.load(TOY).pad_bytes == 0


BAD_PADDING = {
    "odd": ("pad=3", "偶数"),
    "zero": ("pad=0", "正的"),
    "not a number": ("pad=x", "pad"),
    "as long as the buffer": ("pad=32", "比缓冲短"),
    "twice": ("pad=8 pad=8", "两遍"),
}


@pytest.mark.parametrize(("pad", "needle"), list(BAD_PADDING.values()), ids=list(BAD_PADDING))
def test_desc_rejects_a_bad_input_padding(pad, needle):
    with pytest.raises(probe_desc.DescError, match=re.escape(needle)):
        probe_desc.parse(toy("a=0..127 b=0..127", f"a=0..127 b=0..127 {pad}"))


def test_desc_rejects_a_padding_the_value_set_cannot_hold():
    with pytest.raises(probe_desc.DescError, match="取值集合里要有 0"):  # 补的是零，集合里没有 0 就对不上
        probe_desc.parse(toy("a=0..127 b=0..127", "a=1..127 b=0..127 pad=8"))


def test_make_inputs_pads_with_zeros_and_leaves_the_data_as_an_unpadded_probe_has_it():
    padded = probe_refs.make_inputs(probe_desc.parse(PADDED))
    plain = probe_refs.make_inputs(probe_desc.parse(toy("a 32 in", "a 24 in").replace("b 32 in", "b 24 in")))
    for name in ("a", "b"):  # 同一个种子、数据那么长的缓冲：数据一个字节不变，只在末尾多 8 个零
        assert len(padded[name]) == 32
        assert padded[name] == plain[name] + bytes(8)


def test_check_inputs_refuses_a_padding_that_is_not_zero():
    desc = probe_desc.parse(PADDED)
    inputs = probe_refs.make_inputs(desc)
    probe_refs.check_inputs(desc, inputs)
    one = probe_refs.to_bytes([probe_refs.int_to_word(1)])  # 1 在取值集合里，可补齐的余量该是零
    with pytest.raises(probe_refs.InputOutOfBound, match="补齐"):
        probe_refs.check_inputs(desc, {**inputs, "b": inputs["b"][:-2] + one})


def test_the_p0a_reference_adds_the_padded_elements_too():
    desc = probe_desc.parse(PADDED)
    inputs = probe_refs.make_inputs(desc)
    out = probe_refs.p0a_add(desc, inputs, desc.launches[0])["c"]
    assert len(out) == 32  # 参照给的前缀是整块的 32 字节，不止数据的 24
    assert out[24:] == bytes(8)  # 补齐的余量是零加零，参照里它是确定的零
    assert (
        probe_refs.words(out)[:12]
        == tuple(  # 数据的部分照旧是逐元素的和
            probe_refs.int_to_word(probe_refs.word_to_int(x) + probe_refs.word_to_int(y))
            for x, y in zip(
                probe_refs.words(inputs["a"])[:12], probe_refs.words(inputs["b"])[:12], strict=True
            )
        )
    )


def test_src_expect_counts_are_checked_against_the_golden_text():
    desc = probe_desc.load(TOY)
    golden = probe_desc.golden_path(desc).read_text(encoding="utf-8")
    assert probe_desc.check_src_expect(desc, golden) == []
    extra = golden.replace(
        "    %done = calvx.event.ready", "    calvx.mem.store %z, %cv[]\n    %done = calvx.event.ready"
    )
    assert extra != golden
    (problem,) = probe_desc.check_src_expect(desc, extra)
    assert "calvx\\.mem\\.store" in problem
    assert "期望 1 个" in problem
    assert "有 2 个" in problem
    (problem,) = probe_desc.check_src_expect(desc, golden.replace("calvx.vec.add", "calvx.vec.sub"))
    assert "calvx\\.vec\\.add" in problem
    assert probe_desc.check_src_expect(desc, golden + "// calvx.vec.add calvx.vec.add\n") == []  # 注释不计数


def test_toy_probe_is_complete():
    desc = probe_desc.load(TOY)
    assert probe_desc.golden_path(desc).is_file()
    assert desc.reference in probe_refs.REFERENCES


# ---- 判卷库 ----
import probe_judge  # noqa: E402
from probe_support import (  # noqa: E402
    ALL,
    ALL_ARG,
    NO_NUMERIC,
    RIGHT,
    UNJUDGED,
    VERDICT,
    WRONG,
    cli,
    flip,
    judge,
    verdict,
    write_evidence,
)


def test_judge_self_test_green_and_red_for_bitwise():
    desc = probe_desc.load(TOY)
    assert probe_judge.self_test(desc) == []
    green = judge(desc, probe_judge.synthesize(desc))
    assert (green.code, green.cls, green.conclusion, green.per_launch) == (0, "ok", RIGHT, (RIGHT,))
    ev = probe_judge.synthesize(desc)
    flip(ev, "c.out.01")
    red = judge(desc, ev)
    assert (red.code, red.cls, red.conclusion, red.per_launch) == (1, "numeric_mismatch", WRONG, (WRONG,))
    assert any("c 首个不同" in line for line in red.lines)


def test_self_test_catches_a_judge_that_always_says_right(monkeypatch):
    desc = probe_desc.load(TOY)
    real = probe_judge.judge
    monkeypatch.setattr(
        probe_judge, "judge", lambda d, ev, options: real(d, probe_judge.synthesize(d), options)
    )
    assert probe_judge.self_test(desc)


def test_judge_self_test_per_launch_flips_only_that_launch():
    desc = probe_desc.parse(p5_text())
    assert probe_judge.self_test(desc) == []
    ev = probe_judge.synthesize(desc)
    flip(ev, "scores.out.07")  # valid = 7
    out = judge(desc, ev, NO_NUMERIC)
    assert out.per_launch == tuple(WRONG if k == 7 else RIGHT for k in range(1, 17))
    assert (out.code, out.cls, out.conclusion) == (0, "ok", WRONG)
    (line,) = (line for line in out.lines if line.startswith("  发射 07"))
    assert "csr 1 7" in line
    assert "valid = 7" in line  # P5 的参照给这次发射的报告行加上 valid，不只写两个 CSR 字
    assert WRONG in line


def test_the_judge_compares_the_padded_part_of_the_output_too():
    desc = probe_desc.parse(PADDED)
    assert probe_judge.self_test(desc) == []
    assert judge(desc, probe_judge.synthesize(desc)).conclusion == RIGHT
    for at, where in ((24, "补齐余量的第一个字节"), (31, "补齐余量的最后一个字节")):
        ev = probe_judge.synthesize(desc)
        flip(ev, "c.out.01", at)  # 补出来的 4 个元素该是确定的零：不是「内容没有意义」，错了就是板上不对
        red = judge(desc, ev)
        assert (red.code, red.cls, red.conclusion) == (1, "numeric_mismatch", WRONG), where
        (line,) = (ln for ln in red.lines if ln.startswith("  发射 01"))
        assert "尾部" not in line, where  # 在参照算出的数据之内，不是守护字节被改


def test_launch_label_is_the_csr_words_unless_the_reference_converts_them():
    toy_desc = probe_desc.load(TOY)  # p0a_add 不读 csr：只写两个字
    assert probe_refs.launch_label(toy_desc, probe_desc.Launch(1, 3)) == "csr 1 3"
    p5 = probe_desc.parse(p5_text())  # p5_mask 把 past 字换算成 valid
    assert probe_refs.launch_label(p5, probe_desc.Launch(1, 3)) == "csr 1 3，valid = 3"


def test_sentinel_touch_is_attributed_to_its_launch():
    desc = probe_desc.parse(p5_text())
    ev = probe_judge.synthesize(desc)
    flip(ev, "post.out.03")
    out = judge(desc, ev, NO_NUMERIC)
    assert [k for k, word in enumerate(out.per_launch, 1) if word == WRONG] == [3]
    assert any("哨兵 post" in line for line in out.lines)


def test_256_bound_refuses_out_of_range_inputs_and_exits_2(tmp_path):
    probe = tmp_path / "probes" / "_toy"
    probe.mkdir(parents=True)
    (probe / "probe.txt").write_text(toy("a=0..127 b=0..127", "a=0..200 b=0..200"), encoding="utf-8")
    ev = probe_judge.synthesize(probe_desc.load(TOY))
    ev.files["a.in"] = probe_refs.to_bytes([probe_refs.int_to_word(200)] * 16)  # 都在取值集合里，和却是 300
    ev.files["b.in"] = probe_refs.to_bytes([probe_refs.int_to_word(100)] * 16)
    result = cli(probe, write_evidence(ev, tmp_path / "ev"), "--require", ALL_ARG)
    assert verdict(result) == ("BLOCKED", "precondition", 2)
    assert "输入越界" in result.stdout
    assert "不下结论" in result.stdout
    assert f"结论 _toy：{UNJUDGED}" in result.stdout


@pytest.mark.parametrize("backend", ["fake", "dort-native"])
def test_judge_refuses_evidence_from_the_fake_backend_as_backend_mismatch(tmp_path, backend):
    ev = probe_judge.synthesize(probe_desc.load(TOY))
    ev.meta["backend"] = backend
    result = cli(TOY, write_evidence(ev, tmp_path / "ev"), "--require", ALL_ARG)
    assert verdict(result) == ("FAIL", "backend_mismatch", 1)
    assert f"结论 _toy：{UNJUDGED}" in result.stdout


def test_allow_fake_gives_dry_run_not_pass(tmp_path):
    ev = probe_judge.synthesize(probe_desc.load(TOY))
    ev.meta["backend"] = "fake"
    good = cli(TOY, write_evidence(ev, tmp_path / "good"), "--require", ALL_ARG, "--allow-fake")
    assert verdict(good) == ("PASS", "dry_run", 0)
    assert "（ok" not in good.stdout.splitlines()[-1]
    flip(ev, "c.out.01")  # 演练里算不过，也不是窗口的 FAIL：BLOCKED，真正的类写在说明里
    bad = cli(TOY, write_evidence(ev, tmp_path / "bad"), "--require", ALL_ARG, "--allow-fake")
    assert verdict(bad) == ("BLOCKED", "dry_run", 2)
    assert "numeric_mismatch" in bad.stdout.splitlines()[-1]


def test_require_is_mandatory_for_dort_and_skips_must_be_zero(tmp_path):
    evidence = write_evidence(probe_judge.synthesize(probe_desc.load(TOY)), tmp_path / "ev")
    for args in ((), ("--require", ""), ("--require", "backend,nonsense")):
        assert verdict(cli(TOY, evidence, *args))[:2] == ("BLOCKED", "precondition")
    # 没有 sentinel 缓冲的探针，必过清单里却写了 sentinels：被跳过的必过项不算 PASS
    probe = tmp_path / "probes" / "_toy"
    probe.mkdir(parents=True)
    plain = toy("layout = guard 32 sentinel\n", "").replace("sentinels = 0xA5\n", "")
    (probe / "probe.txt").write_text(plain, encoding="utf-8")
    evidence = write_evidence(probe_judge.synthesize(probe_desc.load(probe)), tmp_path / "plain-ev")
    skipped = cli(probe, evidence, "--require", ALL_ARG)
    assert verdict(skipped) == ("BLOCKED", "evidence_incomplete", 2)
    assert "sentinels" in skipped.stdout.splitlines()[-1]
    fine = cli(probe, evidence, "--require", ",".join(item for item in ALL if item != "sentinels"))
    assert verdict(fine) == ("PASS", "ok", 0)
    assert "跳过 1 项" in fine.stdout.splitlines()[-1]  # 跳过数照实写在末行，零也写


@pytest.mark.parametrize("missing_item", probe_judge.MANDATORY_ITEMS)
def test_require_must_spell_out_each_of_the_four_floor_items(tmp_path, missing_item):
    """底线四项（backend、evidence、launches、inputs）少列哪个都拒，不管探针是不是对照关、是不是演练。"""
    evidence = write_evidence(probe_judge.synthesize(probe_desc.load(TOY)), tmp_path / "ev")
    short = ",".join(item for item in probe_judge.MANDATORY_ITEMS if item != missing_item)
    result = cli(TOY, evidence, "--require", short)
    assert verdict(result) == ("BLOCKED", "precondition", 2)
    assert f"缺 {missing_item}" in result.stdout.splitlines()[-1]
    p5 = tmp_path / "probes" / "p5x"
    p5.mkdir(parents=True)
    (p5 / "probe.txt").write_text(p5_text(), encoding="utf-8")  # 非对照关：底线四项照样不能少列
    result = cli(
        p5,
        write_evidence(probe_judge.synthesize(probe_desc.load(p5)), tmp_path / "p5-ev"),
        "--require",
        short,
    )
    assert verdict(result) == ("BLOCKED", "precondition", 2)
    assert f"缺 {missing_item}" in result.stdout.splitlines()[-1]


def test_require_missing_a_floor_item_is_rejected_on_a_fake_backend_run_too_not_softened_into_dry_run(
    tmp_path,
):
    ev = probe_judge.synthesize(probe_desc.load(TOY))
    ev.meta["backend"] = "fake"
    evidence = write_evidence(ev, tmp_path / "ev")
    short = ",".join(item for item in probe_judge.MANDATORY_ITEMS if item != "launches")
    result = cli(TOY, evidence, "--require", short, "--allow-fake")
    assert verdict(result) == (
        "BLOCKED",
        "precondition",
        2,
    )  # 不是 dry_run：--allow-fake 只放过「来自假后端」
    assert "缺 launches" in result.stdout.splitlines()[-1]


def test_a_complete_floor_list_is_accepted_without_the_optional_items(tmp_path):
    """底线四项列全、不写 outputs/sentinels/strides：非对照关正常判（数值不对只是结论词）。"""
    p5 = tmp_path / "probes" / "p5x"
    p5.mkdir(parents=True)
    (p5 / "probe.txt").write_text(p5_text(), encoding="utf-8")
    evidence = write_evidence(probe_judge.synthesize(probe_desc.load(p5)), tmp_path / "p5-ev")
    result = cli(p5, evidence, "--require", ",".join(probe_judge.MANDATORY_ITEMS))
    assert verdict(result) == ("PASS", "ok", 0)


@pytest.mark.parametrize(("delta", "word"), [(15, "少于"), (17, "多于")])
def test_judge_flags_a_launch_count_delta_other_than_the_number_of_launches(delta, word):
    desc = probe_desc.parse(p5_text())
    ev = probe_judge.synthesize(desc)
    ev.meta["launch_delta"] = str(delta)
    out = judge(desc, ev, NO_NUMERIC)
    assert (out.code, out.cls, out.conclusion, out.per_launch) == (2, "evidence_incomplete", UNJUDGED, ())
    assert word in out.note


def test_require_must_list_the_four_floor_items_even_for_a_fake_backend_run():
    """--require 漏了底线四项一律拒：不因为是对照关、也不因为是演练而放过。"""
    desc = probe_desc.load(TOY)  # 对照关：outputs/sentinels 不用列也判，但底线四项要列全
    ev = probe_judge.synthesize(desc)
    out = judge(desc, ev, ("backend",))
    assert (out.code, out.cls) == (2, "precondition"), out.note
    assert "缺 evidence launches inputs" in out.note
    fake_ev = probe_judge.synthesize(desc)
    fake_ev.meta["backend"] = "fake"
    out = judge(desc, fake_ev, ("backend",), allow_fake=True)
    assert (out.code, out.cls) == (2, "precondition"), (
        out.note
    )  # 假后端也一样拒，不是 dry_run（命令本身漏写）
    assert "缺 evidence launches inputs" in out.note


def test_numeric_mismatch_is_a_fail_only_where_the_probe_or_the_command_asks_for_it():
    desc = probe_desc.load(TOY)  # in_window_judge = yes：对照关，outputs（含哨兵）不管命令写没写都是 FAIL
    ev = probe_judge.synthesize(desc)
    flip(ev, "c.out.01")
    out = judge(desc, ev, NO_NUMERIC)  # 底线四项列全，没写 outputs/sentinels：对照关照样判
    assert (out.code, out.cls, out.conclusion) == (1, "numeric_mismatch", WRONG)
    p5 = probe_desc.parse(p5_text())  # 非对照关：板上不对是写法表里的结论，不是窗口的 FAIL
    ev = probe_judge.synthesize(p5)
    flip(ev, "scores.out.01")
    out = judge(p5, ev, NO_NUMERIC)
    assert (out.code, out.cls, out.conclusion) == (0, "ok", WRONG)
    assert (judge(p5, ev, ALL).code, judge(p5, ev, ALL).cls) == (1, "numeric_mismatch")  # 点了名就是必过项


EVIDENCE_PROBLEMS = {
    "status not Success": ({"status": "Failed"}, "hardware_lifecycle_failure"),
    "unknown DeviceRT word": ({"drt_version": "0x04000000"}, "env_blocked"),
    "malformed DeviceRT word": ({"drt_version": "3.1"}, "evidence_incomplete"),
    "evidence of another probe": ({"probe": "p9"}, "evidence_incomplete"),
    "malformed ELF hash": ({"elf_hash": "abc"}, "evidence_incomplete"),
}


@pytest.mark.parametrize(("changes", "cls"), list(EVIDENCE_PROBLEMS.values()), ids=list(EVIDENCE_PROBLEMS))
def test_evidence_problems_are_blocked_with_their_own_classes(changes, cls):
    desc = probe_desc.load(TOY)
    ev = probe_judge.synthesize(desc)
    ev.meta.update(changes)
    out = judge(desc, ev)
    assert (out.code, out.cls, out.conclusion) == (2, cls, UNJUDGED)


def test_an_unknown_drt_word_needs_the_explicit_allow():
    desc = probe_desc.load(TOY)
    ev = probe_judge.synthesize(desc)
    ev.meta["drt_version"] = "0x04000000"
    assert judge(desc, ev, allow_unknown_drt=True).code == 0


DAMAGE = {
    "output file missing": lambda ev: ev.files.pop("c.out.01"),
    "input file wrong size": lambda ev: ev.files.update({"a.in": b"\0"}),
    "sentinel input missing": lambda ev: ev.files.pop("guard.in"),
    "launch_delta missing": lambda ev: ev.meta.pop("launch_delta"),
    "no meta at all": lambda ev: ev.meta.clear(),
}


@pytest.mark.parametrize("damage", list(DAMAGE.values()), ids=list(DAMAGE))
def test_incomplete_evidence_leaves_the_probe_unjudged(damage):
    desc = probe_desc.load(TOY)
    ev = probe_judge.synthesize(desc)
    damage(ev)
    out = judge(desc, ev)
    assert (out.code, out.cls, out.conclusion, out.per_launch) == (2, "evidence_incomplete", UNJUDGED, ())


SCENARIOS = {
    "pass": (lambda ev: None, (), ("PASS", "ok", 0)),
    "numeric mismatch": (lambda ev: flip(ev, "c.out.01"), (), ("FAIL", "numeric_mismatch", 1)),
    "wrong backend": (lambda ev: ev.meta.update(backend="fake"), (), ("FAIL", "backend_mismatch", 1)),
    "dry run": (lambda ev: ev.meta.update(backend="fake"), ("--allow-fake",), ("PASS", "dry_run", 0)),
    "bad status": (
        lambda ev: ev.meta.update(status="Failed"),
        (),
        ("BLOCKED", "hardware_lifecycle_failure", 2),
    ),
    "unknown DeviceRT": (lambda ev: ev.meta.update(drt_version="0x1"), (), ("BLOCKED", "env_blocked", 2)),
    "launch count": (lambda ev: ev.meta.update(launch_delta="3"), (), ("BLOCKED", "evidence_incomplete", 2)),
}


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_every_outcome_ends_with_a_verdict_line(tmp_path, name):
    mutate, extra, expected = SCENARIOS[name]
    ev = probe_judge.synthesize(probe_desc.load(TOY))
    mutate(ev)
    result = cli(TOY, write_evidence(ev, tmp_path / "ev"), "--require", ALL_ARG, *extra)
    assert verdict(result) == expected


def test_usage_and_script_errors_also_end_with_a_verdict_line(tmp_path, monkeypatch, capsys):
    evidence = write_evidence(probe_judge.synthesize(probe_desc.load(TOY)), tmp_path / "ev")
    for args in (
        (),
        (TOY,),
        (TOY, tmp_path / "nowhere", "--require", ALL_ARG),
        (tmp_path, evidence, "--require", ALL_ARG),
    ):
        assert verdict(cli(*args))[0] == "BLOCKED"
    monkeypatch.setattr(probe_judge, "judge", lambda *args, **kwargs: 1 / 0)
    code = probe_judge.main([str(TOY), str(evidence), "--require", ALL_ARG])
    match = VERDICT.fullmatch(capsys.readouterr().out.rstrip("\n").splitlines()[-1])
    assert match
    assert (code, match[2]) == (2, "script_error")


def test_judge_runs_under_python_dash_I_ignoring_the_cwd_and_never_writes_the_evidence(tmp_path):
    (tmp_path / "probe_desc.py").write_text(
        "raise SystemExit(99)\n", encoding="utf-8"
    )  # 当前目录里埋的同名文件
    evidence = write_evidence(probe_judge.synthesize(probe_desc.load(TOY)), tmp_path / "ev")
    snapshot = lambda: {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in evidence.iterdir()}  # noqa: E731
    before = snapshot()
    result = cli(TOY, evidence, "--require", ALL_ARG, cwd=tmp_path)
    assert verdict(result) == ("PASS", "ok", 0)
    assert snapshot() == before


def test_self_test_cli_passes_for_the_toy_probe():
    result = cli("--self-test", TOY)
    assert verdict(result) == ("PASS", "ok", 0)
    assert "自测 _toy" in result.stdout
    assert verdict(cli("--self-test"))[:2] == ("BLOCKED", "precondition")


def test_a_sentinel_not_filled_with_the_declared_byte_is_not_accepted():
    desc = probe_desc.load(TOY)
    ev = probe_judge.synthesize(desc)
    ev.files["guard.in"] = ev.files["guard.out.01"] = bytes(32)  # 全 0：内核写了 0 也看不出来
    out = judge(desc, ev)
    assert (out.code, out.cls, out.conclusion) == (2, "precondition", UNJUDGED)
    assert "填充字节" in out.note


def test_an_out_buffer_not_prefilled_with_the_declared_byte_is_not_accepted():
    desc = probe_desc.load(TOY)  # c 是 out 缓冲；sentinels = 0xA5
    fill = bytes([0xA5]) * 32
    assert probe_judge.synthesize(desc).files["c.in"] == fill
    for upload in (bytes(32), fill[:-1] + b"\x00"):  # 全 0，或只有最后一个字节不对
        ev = probe_judge.synthesize(desc)
        ev.files["c.in"] = upload  # 尾部守护字节与上传的比：预填成 0，内核多写 0 的越界就看不出来
        out = judge(desc, ev)
        assert (out.code, out.cls, out.conclusion) == (2, "precondition", UNJUDGED)
        assert "out 缓冲 c" in out.note
        assert "0xa5" in out.note


@pytest.mark.parametrize(
    "tail",
    [b"backend = dort\n", b"no equals sign here\n", b"\xff\xfe\n"],
    ids=["key twice", "no equals", "not utf-8"],
)
def test_a_malformed_meta_txt_is_blocked_as_incomplete_evidence(tmp_path, tail):
    evidence = write_evidence(probe_judge.synthesize(probe_desc.load(TOY)), tmp_path / "ev")
    with (evidence / "meta.txt").open("ab") as meta:
        meta.write(tail)
    assert verdict(cli(TOY, evidence, "--require", ALL_ARG))[:2] == ("BLOCKED", "evidence_incomplete")


def test_help_is_not_a_run_and_has_no_verdict_line():
    result = cli("--help")
    assert result.returncode == 0
    assert not any(line.startswith("# 判定：") for line in result.stdout.splitlines())


def test_the_verdict_note_keeps_the_scope_when_the_head_is_too_long():
    scope = "结论 x：板上对；必过 backend"
    note = probe_judge._note("很长" * 300, scope)
    assert len(note) <= probe_judge.NOTE_LIMIT
    assert note.endswith(scope)
    assert "…" in note


# ---- 守护字节：out 缓冲比参照算出的数据长，多出来的尾巴要不变 ----


def tail_toy():
    """玩具改一处：c 声明 64 字节，参照只算前 32 字节（与 a、b 一样长），其后 32 字节是尾巴。"""
    return probe_desc.parse(toy("c 32 out", "c 64 out"))


def test_p0a_add_gives_only_the_data_prefix_and_refuses_a_shorter_output():
    desc = tail_toy()
    out = probe_refs.p0a_add(desc, probe_refs.make_inputs(desc), desc.launches[0])
    assert len(out["c"]) == 32  # 只给数据的前缀，尾巴不是参照的事
    short = probe_desc.parse(toy("c 32 out", "c 16 out"))
    with pytest.raises(ValueError, match="短"):
        probe_refs.p0a_add(short, probe_refs.make_inputs(short), short.launches[0])


def test_the_judge_holds_the_bytes_after_the_reference_data_unchanged():
    desc = tail_toy()
    ev = probe_judge.synthesize(desc)
    assert judge(desc, ev).conclusion == RIGHT
    assert ev.files["c.out.01"][32:] == ev.files["c.in"][32:]  # 合成的证据：尾巴原样读回
    tail = probe_judge.synthesize(desc)
    flip(tail, "c.out.01", at=-1)
    out = judge(desc, tail)
    assert (out.code, out.cls, out.conclusion) == (1, "numeric_mismatch", WRONG)
    assert any("尾部" in line for line in out.lines)  # 报告点明：这一处在参照算出的数据之后
    head = probe_judge.synthesize(desc)
    flip(head, "c.out.01", at=0)
    assert judge(desc, head).conclusion == WRONG
    assert not any("尾部" in line for line in judge(desc, head).lines)


def test_self_test_catches_a_judge_that_ignores_the_tail(monkeypatch):
    desc = tail_toy()
    assert probe_judge.self_test(desc) == []
    real = probe_judge._compare

    def blind(d, ev, expected):  # 只比参照给的前缀：把尾巴换成上传的，再交给真的比
        files = dict(ev.files)
        for k, want in enumerate(expected, 1):
            for name, prefix in want.items():
                files[f"{name}.out.{k:02}"] = (
                    files[f"{name}.out.{k:02}"][: len(prefix)] + ev.files[f"{name}.in"][len(prefix) :]
                )
        return real(d, probe_judge.Evidence(dict(ev.meta), files), expected)

    monkeypatch.setattr(probe_judge, "_compare", blind)
    assert probe_judge.self_test(desc)  # 自测里改尾巴的那一条没判成不对 → 报问题


def test_a_reference_longer_than_its_buffer_is_a_precondition_failure(monkeypatch):
    desc = probe_desc.load(TOY)
    ev = probe_judge.synthesize(desc)  # 真参照造的、齐全的证据
    monkeypatch.setitem(
        probe_refs.REFERENCES, "p0a_add", lambda d, inputs, launch: {"c": bytes(64)}
    )  # c 只有 32 字节
    out = judge(desc, ev)
    assert (out.code, out.cls, out.conclusion) == (2, "precondition", UNJUDGED)
    assert "比缓冲长" in out.note


# ---- 说明文件的 kabi 一面：新键、每次发射的标量实参与 grid、运行期行距的参照 ----

STRIDE_TEXT = (ROOT / "tests" / "data" / "probes" / "_toy_stride" / "probe.txt").read_text(encoding="utf-8")


def stride(old: str, new: str) -> str:
    assert old in STRIDE_TEXT, old
    return STRIDE_TEXT.replace(old, new)


def test_the_stride_probe_parses_its_scalars_strides_and_reference_arguments():
    desc = probe_desc.parse(STRIDE_TEXT)
    assert [(a.name, a.kind) for a in desc.args] == [("x", "ptr"), ("y", "ptr"), ("x_stride", "i32")]
    assert desc.strides == (probe_desc.Stride("x_stride", (2,)),)
    assert desc.ref_args == (("rows", "4"), ("cols", "64"), ("stride", "x_stride"))
    assert [launch.scalar("x_stride") for launch in desc.launches] == [64, 96, 160, 480, 0]
    assert all(launch.grid == (1, 1, 1) for launch in desc.launches)
    assert (desc.expansion, desc.launch_words) == ("single", ())
    assert desc.source == "cvx:kernel.cvx"


def test_a_launch_line_carries_csr_grid_and_scalars_in_any_value_notation():
    text = stride(
        "launches = csr 1 1 scalars x_stride=64", "launches = csr 2 3 grid 5 1 1 scalars x_stride=0x40"
    )
    launch = probe_desc.parse(text).launches[0]
    assert (launch.cur_seq_len, launch.past_kv_cur_seq_len, launch.grid) == (2, 3, (5, 1, 1))
    assert launch.scalars == (("x_stride", 64),)


LAUNCH_REFUSALS = {
    "unknown scalar name": ("scalars x_stride=64", "scalars y_stride=64", "整数标量"),
    "scalar written twice": ("scalars x_stride=64", "scalars x_stride=64,x_stride=96", "两遍"),
    "i32 out of range": ("scalars x_stride=64", "scalars x_stride=2147483648", "i32"),
    "not a number": ("scalars x_stride=64", "scalars x_stride=abc", "不是整数"),
    "grid with zero": ("csr 1 1 scalars x_stride=64", "csr 1 1 grid 0 1 1 scalars x_stride=64", "grid"),
    "grid short": ("csr 1 1 scalars x_stride=64", "csr 1 1 grid 2 1 scalars x_stride=64", "csr"),
    "junk after csr": ("csr 1 1 scalars x_stride=64", "csr 1 1 wat scalars x_stride=64", "csr"),
    "csr zero": ("csr 1 1 scalars x_stride=64", "csr 0 1 scalars x_stride=64", "csr"),
}


@pytest.mark.parametrize("name", list(LAUNCH_REFUSALS))
def test_a_bad_launch_line_is_refused_with_its_line_and_reason(name):
    old, new, said = LAUNCH_REFUSALS[name]
    with pytest.raises(probe_desc.DescError, match=said):
        probe_desc.parse(stride(old, new))


KEY_REFUSALS = {
    "f32 argument": ("args = x:ptr y:ptr x_stride:i32", "args = x:ptr y:ptr x_stride:f32", "x_stride:f32"),
    "strides names a pointer": ("strides = x_stride:2", "strides = x:2", "整数标量"),
    "strides without widths": ("strides = x_stride:2", "strides = x_stride:", "元素字节数"),
    "strides zero width": ("strides = x_stride:2", "strides = x_stride:0", "元素字节数"),
    "ref_args unknown value": ("stride=x_stride", "stride=nope", "ref_args"),
    "expansion unknown": ("title = ", "expansion = both\ntitle = ", "expansion"),
    "launch_words unknown role": ("title = ", "launch_words = core_id\ntitle = ", "launch_words"),
    "source in the old style": ("source = cvx:kernel.cvx", "source = hand:kernel.cwx.mlir", "source"),
    "source with a path": ("source = cvx:kernel.cvx", "source = cvx:a/kernel.cvx", "source"),
    "old key cwx_expect": ("title = ", "cwx_expect = x 1\ntitle = ", "cwx_expect"),
    "src_expect on a binary source": (
        "source = cvx:kernel.cvx",
        "source = cvxo:kernel.cvxo\nsrc_expect = x 1",
        "二进制",
    ),
}


@pytest.mark.parametrize("name", list(KEY_REFUSALS))
def test_a_key_that_kabi_does_not_have_or_has_wrong_is_refused(name):
    old, new, said = KEY_REFUSALS[name]
    with pytest.raises(probe_desc.DescError, match=said):
        probe_desc.parse(stride(old, new))


def gather_case(rows=4, cols=4, stride_value=6, size=64):
    text = (
        "id = g\ntitle = g\nisolates = CT21\nsource = cvx:k.cvx\nshape = g\nargs = x:ptr y:ptr s:i32\n"
        f"ref_args = rows={rows} cols={cols} stride=s\nlayout = x {size} in\n"
        f"layout = y {2 * rows * cols} out\n"
        "inputs = seed=1 x=0..255\nreference = strided_gather\ncriterion = bitwise\n"
        f"launches = csr 1 1 scalars s={stride_value}\n"
    )
    desc = probe_desc.parse(text)
    inputs = probe_refs.make_inputs(desc)
    return desc, inputs, desc.launches[0]


def rows_of(data: bytes, rows: int, cols: int, stride_value: int) -> bytes:
    return b"".join(data[2 * stride_value * r : 2 * stride_value * r + 2 * cols] for r in range(rows))


@pytest.mark.parametrize(
    ("stride_value", "kind"),
    [(4, "compact"), (6, "wider than the row"), (3, "overlapping windows"), (0, "zero stride broadcast")],
)
def test_strided_gather_takes_each_row_at_its_own_offset(stride_value, kind):
    desc, inputs, launch = gather_case(stride_value=stride_value)
    out = probe_refs.strided_gather(desc, inputs, launch)["y"]
    assert out == rows_of(inputs["x"], 4, 4, stride_value), kind
    if stride_value == 0:
        assert out == inputs["x"][:8] * 4  # 每一行都是第一行


def test_strided_gather_reaches_across_a_4_kib_boundary_like_the_crossing_stride_group():
    # 行宽 128 B、行距 192 B：第 21 行从 4032 起、到 4160，跨过 4 KB 边界
    desc, inputs, launch = gather_case(rows=22, cols=64, stride_value=96, size=2 * (21 * 96 + 64))
    assert (21 * 192) % 4096 + 128 > 4096
    out = probe_refs.strided_gather(desc, inputs, launch)["y"]
    assert out[21 * 128 :] == inputs["x"][21 * 192 : 21 * 192 + 128]


def test_strided_gather_refuses_a_source_buffer_too_small_for_the_stride_instead_of_judging():
    desc, inputs, launch = gather_case(stride_value=100, size=64)
    with pytest.raises(probe_refs.InputOutOfBound, match="行距 100"):
        probe_refs.strided_gather(desc, inputs, launch)


def test_a_reference_argument_naming_a_scalar_the_launch_did_not_give_is_a_plain_error():
    desc, inputs, _ = gather_case()
    bare = probe_desc.Launch(1, 1)
    with pytest.raises(ValueError, match="scalars 里没有"):
        probe_refs.strided_gather(desc, inputs, bare)


def test_the_launch_label_spells_out_grid_scalars_and_the_stride_in_bytes():
    desc = probe_desc.parse(STRIDE_TEXT)
    label = probe_refs.launch_label(desc, desc.launches[1])
    assert "x_stride=96" in label and "行距 96 个元素（192 字节）" in label
    grid = probe_desc.Launch(1, 1, (4, 3, 1), (("x_stride", 64),))
    assert "grid 4 3 1" in probe_refs.launch_label(desc, grid)


def test_the_report_records_the_device_rt_version_word_as_read_with_its_decoding():
    desc = probe_desc.load(TOY)
    for word, text in (
        (0x0201_0100, "0x02010100（rt 2.1 / ABI 1.0，已知版本）"),
        (0x0301_0101, "0x03010101（rt 3.1 / ABI 1.1，已知版本）"),
    ):
        ev = probe_judge.synthesize(desc)
        ev.meta["drt_version"] = f"0x{word:08x}"
        out = judge(desc, ev)
        assert out.code == 0 and f"DeviceRT 版本字：{text}" in out.lines
    ev = probe_judge.synthesize(desc)
    ev.meta["drt_version"] = "0x04000000"
    shown = judge(desc, ev, allow_unknown_drt=True)
    assert "DeviceRT 版本字：0x04000000（rt 4.0 / ABI 0.0，不在已知集合里）" in shown.lines
