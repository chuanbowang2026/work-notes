"""规划器的切分规则（`dopeadapter.planner.rules`，纯函数）：

面板连续分、KV 头组（含复制）、词表头、交换的版式与计数槽。

数取自 Qwen3-8B（Hq 32、Hkv 8、头宽 128、隐藏 4096、中间 12288、词表 151936）在 N=2/4/8/16 上的切法；
与板内张量并行现行的切分计划逐项一致（N=2、4、8 板上判卷过，N=16 只在设计上覆盖）。
"""

from __future__ import annotations

import itertools

import pytest
from dopeadapter.planner import rules


@pytest.mark.parametrize(
    ("panels", "chips", "extra", "want"),
    [
        (24, 8, "last", (3,) * 8),
        (24, 16, "last", (1,) * 8 + (2,) * 8),
        (8, 16, "last", (0,) * 8 + (1,) * 8),
        (297, 8, "first", (38,) + (37,) * 7),
        (297, 16, "first", (19,) * 9 + (18,) * 7),
        (8, 2, "last", (4, 4)),
        (5, 3, "last", (1, 2, 2)),
        (5, 3, "first", (2, 2, 1)),
    ],
)
def test_panels_go_out_contiguously_and_the_remainder_goes_to_the_named_end(panels, chips, extra, want):
    assert rules.panel_cut(panels, chips, extra=extra) == want
    assert sum(want) == panels


def test_panel_cut_rejects_an_unknown_end():
    with pytest.raises(ValueError, match="extra"):
        rules.panel_cut(8, 2, extra="middle")


def test_panel_starts_are_the_running_sum():
    assert rules.panel_starts((1, 1, 2, 2)) == (0, 1, 2, 4)


@pytest.mark.parametrize(
    ("counts", "want"),
    [
        ((3,) * 8, 1.0),
        ((1,) * 8 + (2,) * 8, 4 / 3),
        ((0,) * 8 + (1,) * 8, 2.0),
        ((38,) + (37,) * 7, 38 / 37.125),
    ],
)
def test_imbalance_is_the_largest_share_over_the_mean(counts, want):
    assert rules.imbalance(counts) == pytest.approx(want)


def test_idle_chips_are_the_ones_with_no_units():
    assert rules.idle_chips((0,) * 8 + (1,) * 8) == tuple(range(8))
    assert rules.idle_chips((3,) * 8) == ()


@pytest.mark.parametrize(
    ("heads", "kv", "chips", "q_each", "kv_each", "replicas"),
    [
        (32, 8, 2, 16, 4, 1),
        (32, 8, 4, 8, 2, 1),
        (32, 8, 8, 4, 1, 1),
        (32, 8, 16, 2, 1, 2),
        (64, 8, 16, 4, 1, 2),
        (16, 2, 4, 4, 1, 2),
        (32, 32, 2, 16, 16, 1),
    ],
)
def test_attention_is_cut_by_kv_head_groups(heads, kv, chips, q_each, kv_each, replicas):
    cuts, why = rules.attn_cut(heads, kv, chips)
    assert why is None and cuts is not None
    assert {(c.q_heads, c.kv_heads) for c in cuts} == {(q_each, kv_each)}
    assert rules.kv_replicas(kv, chips) == replicas
    assert [c.q_first for c in cuts] == [chip * q_each for chip in range(chips)]
    assert [c.kv_first for c in cuts] == [chip // replicas * kv_each for chip in range(chips)]


def test_kv_heads_fewer_than_chips_are_replicated_not_dropped():
    # Qwen3-8B 在 16 颗上：8 个 KV 头，每个复制到 2 颗，同组的两颗存同一个 KV 头
    cuts, _ = rules.attn_cut(32, 8, 16)
    assert cuts is not None
    assert [c.kv_first for c in cuts] == [chip // 2 for chip in range(16)]
    assert sorted({c.kv_first for c in cuts}) == list(range(8))


@pytest.mark.parametrize(
    ("heads", "kv", "chips", "says"),
    [
        (28, 4, 2, "2 的幂"),  # Qwen2.5-7B：每颗 14 个 q 头
        (32, 8, 3, "整除"),
        (40, 8, 16, "分不匀"),  # 组比 5 分不到 2 颗
        (30, 4, 2, "整数倍"),
    ],
)
def test_attention_that_cannot_be_cut_says_why(heads, kv, chips, says):
    cuts, why = rules.attn_cut(heads, kv, chips)
    assert cuts is None
    assert why is not None and says in why


def test_without_the_power_of_two_rule_qwen25_cuts_into_fourteen_heads_each():
    cuts, why = rules.attn_cut(28, 4, 2, pow2=False)
    assert why is None and cuts is not None
    assert {(c.q_heads, c.kv_heads) for c in cuts} == {(14, 2)}


def test_every_cut_covers_every_head_once_and_keeps_each_q_head_with_its_kv_head():
    for heads, kv, chips in itertools.product(range(1, 65), range(1, 65), range(2, 17)):
        if heads % kv:
            continue
        cuts, why = rules.attn_cut(heads, kv, chips)
        if cuts is None:
            assert why
            continue
        group = heads // kv
        assert len(cuts) == chips
        assert len({c.q_heads for c in cuts}) == 1 and len({c.kv_heads for c in cuts}) == 1
        q = [h for c in cuts for h in range(c.q_first, c.q_first + c.q_heads)]
        assert q == list(range(heads)), (heads, kv, chips)
        assert sorted({h for c in cuts for h in range(c.kv_first, c.kv_first + c.kv_heads)}) == list(
            range(kv)
        )
        for c in cuts:
            owners = {h // group for h in range(c.q_first, c.q_first + c.q_heads)}
            assert owners <= set(range(c.kv_first, c.kv_first + c.kv_heads)), (heads, kv, chips, c)
            for count in (c.q_heads, c.kv_heads):
                assert count & (count - 1) == 0


def test_the_vocab_head_is_padded_to_panels_and_chip0_takes_the_extra_one():
    cols = rules.head_cut(151936, panel=512, chips=8)
    assert cols == (38 * 512,) + (37 * 512,) * 7
    assert sum(cols) == 297 * 512 >= 151936


@pytest.mark.parametrize(
    ("slices", "want"),
    [
        ((512,) * 16, "blocked"),  # Qwen3-8B 16 颗的 X2：每颗 2 个头 × 128 × 2 B
        ((1024,) * 8, "rows"),  # 8 颗的 X2
        ((0,) * 8 + (1024,) * 8, "rows"),  # o_proj 在 16 颗上：前 8 颗没活
        ((1024,) * 8 + (2048,) * 8, "rows"),  # gate_up 不均分，按面板切的片天然对齐
        ((960,) * 2, "blocked"),
    ],
)
def test_row_major_works_only_when_every_slice_lands_on_the_d2d_alignment(slices, want):
    assert rules.row_layout(slices, align=1024, granule=64) == want


def test_rows_max_follows_the_16_bit_receive_counter():
    assert rules.rows_max(senders=16, receivers_also_send=True) == 0xFFFF // 15 == 4369
    assert rules.rows_max(senders=2, receivers_also_send=True) == 0xFFFF
    # 有芯粒没活时，没活的那颗也要收全部发方的段
    assert rules.rows_max(senders=8, receivers_also_send=False) == 0xFFFF // 8


def test_a_blocked_layout_pads_each_chip_block_to_the_alignment():
    assert rules.block_stride(rows=3, row_bytes=512, align=1024) == 2048
    assert rules.block_stride(rows=2, row_bytes=512, align=1024) == 1024
