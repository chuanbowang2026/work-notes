"""搁置的探针 P5：运行期 valid 的掩码，当 CSR 驱动的多发射场景（探针框架的测试）。

P5 等 CalVX 一侧补齐所需的两项能力，没有 CalVX 黄金，目录里没有源文件，不能构建、不能上板；说明文件
与参照留着。kernel 只读一个运行期标量：past_seq_len，就是 CSR 的第二个字 past_kv_cur_seq_len，按 i32 读、
不做任何运算（第一个字 cur_seq_len 不读，取 1，与整模型的解码步一致）。一行 16 个位置的 bf16 掩码：先整行
铺 NEG（-3.0e38，落成 bf16 是 0xff62），再把前 valid 个位置铺 +0。发射一共 17 次：valid 1 至 16 各一次
（csr 1 <valid>），最后再加一发 valid ≤ 0。past_kv_cur_seq_len 不能是 0（守卫 bad_csr，dort 也会悄悄改成
1），所以 valid = 0 本身发不出去；这一发把 past 字写成 u32 的全 1（按 i32 读是 -1），验的是 calt 把「负的
valid 当 0 个」落成空操作（没上过板）。窗口内只判作业完成与证据齐（说明里没有
in_window_judge），数值判读放窗外。

本文件不跑驱动脚本（它要设备层的 Python 门面，测试在 tests/rt/test_probe_drive*.py）：用 fake_run 照
驱动脚本的样子造证据，每次发射的输出由一个独立的 kernel 模型（board）给，再交给判卷。要真工具链的离线核对
在 triton-dope 的 tests/test_probe_offline.py。
"""

from __future__ import annotations

import math
import struct

import pytest
from probe_support import (
    ALL_ARG,
    NO_NUMERIC,
    POOL_BLOCK,
    PROBES,
    RIGHT,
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

PROBE = PROBES / "p5"
POSITIONS = 16
ROW = 2 * POSITIONS  # 一行掩码的字节数：16 个 bf16
NEG_WORD = 0xFF62  # bf16(-3.0e38) 最近偶数舍入；test_p5_neg_word_... 另算一遍
LAST_PAST = 0xFFFF_FFFF  # 最后一发的 past 字：u32 全 1，按 i32 读是 -1
SCAN = range(1, POSITIONS + 1)
COUNT = len(SCAN) + 1


def load():
    return probe_desc.load(PROBE)


def rne_bf16(value: float) -> int:
    """float32 的高 16 位，低 16 位按最近偶数进位：独立于 probe_refs 算一遍 bf16。"""
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    top, low = bits >> 16, bits & 0xFFFF
    return top + (low > 0x8000 or (low == 0x8000 and top & 1))


def board(launch) -> bytes:
    """板上 kernel 的独立模型（不借 probe_refs）。

    整行先铺 NEG，再把前 valid 个位置铺 0；valid 是 past 字按 i32 读。
    """
    word = launch.past_kv_cur_seq_len
    valid = word - (1 << 32) if word >= 1 << 31 else word
    opened = min(max(valid, 0), POSITIONS)
    return b"".join(struct.pack("<H", 0 if j < opened else NEG_WORD) for j in range(POSITIONS))


def board_opens_one_extra_position_at_valid_1(launch) -> bytes:
    data = bytearray(board(launch))
    if launch.past_kv_cur_seq_len == 1:
        data[2:4] = struct.pack("<H", 0)  # valid = 1 时多放开第 1 个位置：取样差一位
    return bytes(data)


def board_clamps_a_negative_valid_to_a_full_block(launch) -> bytes:
    """calt 修这一条之前的行为：补码的负数按无符号读成很大的数，被夹成整块，越界的块放开了全部 16 个位置。"""
    opened = min(launch.past_kv_cur_seq_len, POSITIONS)
    return b"".join(struct.pack("<H", 0 if j < opened else NEG_WORD) for j in range(POSITIONS))


def fake_run(desc, run=board):
    """假后端上走一遍：照驱动脚本的样子造证据。

    哨兵与 mask 缓冲先按填充字节上传（先落盘），每次发射之后读回；mask 缓冲读回的是 run(launch) 给的
    掩码行，行之后的字节没动。
    """
    ev = probe_judge.synthesize(desc)
    uploaded = ev.files["mask.in"]
    for k, launch in enumerate(desc.launches, 1):
        ev.files[f"mask.out.{k:02}"] = run(launch) + uploaded[ROW:]
    return ev


def expected(desc, launch) -> tuple[int, ...]:
    ((name, data),) = probe_refs.expected_outputs(desc, {}, launch).items()
    assert name == "mask"
    return probe_refs.words(data)


def line_of(out, k: int) -> str:
    (line,) = (ln for ln in out.lines if ln.startswith(f"  发射 {k:02}（"))
    return line


# ---- 说明与布局 ----


def test_p5_probe_is_described_as_the_mask_probe():
    desc = load()
    assert (desc.id, desc.isolates, desc.source) == ("p5", ("M",), "cvx:kernel.cvx")
    assert (desc.reference, desc.criterion) == ("p5_mask", "bitwise")
    assert desc.in_window_judge is False  # 窗口内只判作业完成与证据齐：数值判读放窗外
    assert desc.control is None
    assert [(b.name, b.nbytes, b.role) for b in desc.layout] == [
        ("pre", POOL_BLOCK, "sentinel"),
        ("mask", POOL_BLOCK, "out"),
        ("post", POOL_BLOCK, "sentinel"),
    ]
    assert [(a.name, a.kind) for a in desc.args] == [("mask", "ptr")]
    assert desc.value_sets == {}  # kernel 不读任何输入
    assert desc.sentinel_fill not in (None, 0)  # 全 0 的哨兵挡不住「写了 0」


def test_p5_sentinel_blocks_are_flush_against_the_mask_block():
    placed = addresses(load())
    (pre, pre_len), (mask, mask_len), (post, _) = (placed[name] for name in ("pre", "mask", "post"))
    assert pre + pre_len == mask  # pre 的最后一个字节紧挨着掩码行的第一个字节
    assert post == mask + mask_len  # post 的第一个字节紧挨着掩码那一块的最后一个字节
    assert all(start % POOL_BLOCK == 0 for start, _ in placed.values())
    assert mask_len - ROW == 480  # 掩码行之后是这一块自己的 480 字节尾巴，当哨兵边


# ---- 发射：16 发主扫描 + 末尾一发 valid ≤ 0 ----


def test_p5_runs_sixteen_launches_with_their_own_csr_on_fake():
    desc = load()
    # 主扫描：解码步的 csr（cur_seq_len = 1，past = KV 里连这一次一共几个），valid 1 至 16 各一发
    assert desc.launches[:16] == tuple(probe_desc.Launch(1, valid) for valid in SCAN)
    assert len(desc.launches) == COUNT
    ev = fake_run(desc)
    assert ev.meta["launch_delta"] == str(COUNT)
    out = judge(desc, ev)
    assert (out.code, out.cls, out.conclusion) == (0, "ok", RIGHT)
    assert out.per_launch == (RIGHT,) * COUNT
    # 每发的输出都是各自的：16 行掩码两两不同，各自放开前 valid 个位置
    rows = [ev.files[f"mask.out.{k:02}"][:ROW] for k in SCAN]
    assert len(set(rows)) == POSITIONS
    for k in SCAN:
        assert probe_refs.words(rows[k - 1]).count(0) == k, k


def test_p5_ends_with_a_valid_zero_launch_that_leaves_every_position_masked():
    desc = load()
    last, before = desc.launches[-1], desc.launches[-2]
    assert last == probe_desc.Launch(1, LAST_PAST)
    # 守卫的 bad_csr 只拒 past = 0；说明解析要两个字都在 [1, u32 最大]：这一发在两者之内
    assert 1 <= last.past_kv_cur_seq_len <= probe_desc.U32_MAX
    assert last.past_kv_cur_seq_len >= 1 << 31  # 按 i32 读是负数：kernel 里 valid < 0
    # 16 个位置一个也不放开，全是 NEG
    assert expected(desc, last) == (NEG_WORD,) * POSITIONS
    # 它前面一发（valid = 16）全放开：两发的输出处处不同，读回的还是上一发的结果（没发出去）会被抓住
    assert all(a != b for a, b in zip(expected(desc, before), expected(desc, last), strict=True))
    stale = fake_run(desc, lambda launch: board(before if launch == last else launch))
    out = judge(desc, stale)
    assert out.per_launch == (RIGHT,) * 16 + (WRONG,)
    assert "valid = -1" in line_of(out, COUNT)


def test_p5_judge_names_the_failing_valid_when_one_launch_is_off_by_one():
    desc = load()
    out = judge(desc, fake_run(desc, board_opens_one_extra_position_at_valid_1))
    assert out.conclusion == WRONG  # 写法表的 M 行：板上不对
    assert out.per_launch == (WRONG,) + (RIGHT,) * (COUNT - 1)
    line = line_of(out, 1)
    assert "valid = 1" in line
    assert "csr 1 1" in line
    assert WRONG in line
    assert "元素 1" in line  # 第一个不一样的是第 1 个位置：期望 NEG，实得 0
    assert all(WRONG not in line_of(out, k) for k in range(2, COUNT + 1))


def test_p5_judge_catches_a_negative_valid_clamped_to_a_full_block():
    desc = load()
    out = judge(desc, fake_run(desc, board_clamps_a_negative_valid_to_a_full_block))
    assert out.per_launch == (RIGHT,) * 16 + (WRONG,)  # 只有末尾那一发暴露它
    line = line_of(out, COUNT)
    assert "csr 1 4294967295" in line
    assert "元素 0" in line  # 第 0 个位置本该是 NEG，却放开成了 0


def test_p5_judge_report_lines_name_the_valid_of_each_launch():
    desc = load()
    out = judge(desc, fake_run(desc))
    for k in SCAN:
        line = line_of(out, k)
        assert f"csr 1 {k}" in line
        assert f"valid = {k}" in line
    last = line_of(out, COUNT)
    assert "csr 1 4294967295" in last
    assert "valid = -1" in last
    assert "当 0 个" in last


def test_p5_launch_label_spells_out_the_valid_the_clamp_and_the_negative_reading():
    desc = load()
    labels = {
        (1, 7): "csr 1 7，valid = 7",
        (1, 16): "csr 1 16，valid = 16",
        (1, 40): "csr 1 40，valid = 40，夹到整行",
        (1, LAST_PAST): "csr 1 4294967295，valid = -1，当 0 个",
        (1, 1 << 31): "csr 1 2147483648，valid = -2147483648，当 0 个",
    }
    for (cur, past), label in labels.items():
        assert probe_refs.launch_label(desc, probe_desc.Launch(cur, past)) == label


@pytest.mark.parametrize("k", [1, 8, 16, COUNT])
@pytest.mark.parametrize(("name", "at"), [("pre", -1), ("post", 0)])
def test_p5_sentinel_rows_are_checked(k, name, at):
    desc = load()
    ev = fake_run(desc)
    flip(ev, f"{name}.out.{k:02}", at)  # pre 的最后一个字节、post 的第一个字节：紧挨着掩码那一块
    out = judge(desc, ev)
    assert out.per_launch == tuple(WRONG if j == k else RIGHT for j in range(1, COUNT + 1))
    assert f"哨兵 {name}" in line_of(out, k)


@pytest.mark.parametrize(("at", "beyond"), [(ROW - 1, False), (ROW, True), (-1, True)])
def test_p5_bytes_after_the_mask_row_are_guarded(at, beyond):
    desc = load()
    ev = fake_run(desc)
    flip(ev, "mask.out.09", at)  # 行的最后一个字节、行之后的第一个字节、整块的最后一个字节
    out = judge(desc, ev)
    assert out.per_launch == tuple(WRONG if j == 9 else RIGHT for j in range(1, COUNT + 1))
    assert ("尾部" in line_of(out, 9)) is beyond  # 行之后的改动被点明是尾部守护字节


def test_p5_mask_buffer_must_be_uploaded_as_the_sentinel_fill_byte():
    desc = load()
    ev = fake_run(desc)
    ev.files["mask.in"] = bytes(POOL_BLOCK)  # 预填成 0：掩码行之后的尾巴全 0，多写 0 的越界就看不出来
    out = judge(desc, ev)
    assert (out.code, out.cls) == (2, "precondition")
    assert "out 缓冲 mask" in out.note


def test_p5_host_reference_bitwise_self_test():
    desc = load()
    assert probe_judge.self_test(desc) == []


def test_p5_window_judges_completion_and_evidence_only(tmp_path):
    desc = load()
    ev = fake_run(desc, board_opens_one_extra_position_at_valid_1)
    evidence = write_evidence(ev, tmp_path / "ev")
    window = cli(PROBE, evidence, "--require", ",".join(NO_NUMERIC))  # 窗口命令的必过清单：没有数值项
    assert verdict(window) == ("PASS", "ok", 0)
    assert f"结论 {desc.id}：{WRONG}" in window.stdout  # 数值不对只是结论词，窗外再判读
    outside = cli(PROBE, evidence, "--require", ALL_ARG)  # 窗外点名数值项：才是 FAIL
    assert verdict(outside) == ("FAIL", "numeric_mismatch", 1)
    good = write_evidence(fake_run(desc), tmp_path / "good")
    assert verdict(cli(PROBE, good, "--require", ALL_ARG)) == ("PASS", "ok", 0)


# ---- 主机参照 ----


def test_p5_reference_opens_the_first_valid_positions_for_one_to_sixteen():
    desc = load()
    for valid in SCAN:
        assert expected(desc, probe_desc.Launch(1, valid)) == (0,) * valid + (NEG_WORD,) * (POSITIONS - valid)
    assert len(probe_refs.expected_outputs(desc, {}, desc.launches[0])["mask"]) == ROW  # 只给数据的前缀


def test_p5_reference_clamps_to_the_block_and_reads_the_past_word_as_i32():
    desc = load()
    for past in (17, 31, 32, 33, 100, 4096, (1 << 31) - 1):  # 超过整块：夹到整块（整模型非末块的用法）
        assert expected(desc, probe_desc.Launch(1, past)) == (0,) * POSITIONS, past
    for past in (1 << 31, (1 << 31) + 1, (1 << 32) - 16, LAST_PAST):  # 补码的负数当 0 个
        assert expected(desc, probe_desc.Launch(1, past)) == (NEG_WORD,) * POSITIONS, past


def test_p5_reference_does_not_read_cur_seq_len():
    desc = load()
    for cur in (1, 2, 7, 4096):
        assert expected(desc, probe_desc.Launch(cur, 5)) == expected(desc, probe_desc.Launch(1, 5)), cur


def test_p5_neg_word_is_bf16_of_minus_3e38_round_to_nearest_even():
    assert rne_bf16(-3.0e38) == NEG_WORD == probe_refs.BF16_NEG_MASK
    truncated = struct.unpack("<I", struct.pack("<f", -3.0e38))[0] >> 16
    assert truncated == 0xFF61 != NEG_WORD  # 截断会差一个 ulp：calt 落的是进位的那个
    assert NEG_WORD != 0xFF80  # 不是真 -inf：整模型的 flash 用 -3.0e38，掩码照它
    assert math.isfinite(bf16(NEG_WORD)) and bf16(NEG_WORD) < -2.9e38


def test_p5_reference_rejects_a_spec_that_reads_input_or_has_a_short_mask_buffer():
    text = (PROBE / "probe.txt").read_text(encoding="utf-8")
    reads = (
        text.replace("layout = pre 512 sentinel\n", "layout = x 32 in\nlayout = pre 512 sentinel\n")
        .replace("args = mask:ptr", "args = x:ptr mask:ptr")
        .replace("inputs = seed=1", "inputs = seed=1 x=0")
    )
    short = text.replace("layout = mask 512 out", "layout = mask 30 out")
    for broken, inputs in ((reads, {"x": bytes(32)}), (short, {})):
        assert broken != text
        desc = probe_desc.parse(broken)
        with pytest.raises(ValueError, match="p5_mask"):
            probe_refs.expected_outputs(desc, inputs, desc.launches[0])
