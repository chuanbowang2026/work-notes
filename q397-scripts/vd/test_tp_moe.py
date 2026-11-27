"""板内张量并行切 MoE 的路由专家（`vllm_dope.tp_moe`）在主机上能核的几样（不 import vllm；设备层换成记账的桩）：

- 切法：397B 在 16 颗上每颗中间维 64、隐藏宽 256，切不开的点名；
- 每颗那份：w13 取 gate 与 up 同号的那几行、w2 取隐藏宽的那几行；FP8 的块 scale 切到半个块时细分成 64 行（每个子块沿用父块的 scale），
  整块的照原样取；
- 前向的编排：gate_up、down 各一次成组发射（预填多一次加权求和），每颗写按芯粒分块的第 c 块、块起址对齐 1 KiB，两次交换（XE1、XE2）
  之后排回行主序，结果就是各颗那几列按芯粒的次序拼起来；原生件那条（torch-dope `native_moe.tp_*` 换成桩）同样的编排，
  解码另声明每颗自己写的槽表与暂存，预填的四张表显式广播；`tp_plan` 不走、FP8 照旧走 FlagGems 并记原因。

真 kernel 上的逐位对拍在 `tests/test_tp_moe_chain.py`。
"""

from __future__ import annotations

import contextlib
import sys
import types
from collections.abc import Iterator
from typing import Any

import pytest
import torch

import vllm_dope
from vllm_dope import tensor_parallel as tp
from vllm_dope import tp_moe

pytestmark = pytest.mark.needs_core  # 芯粒间搬运的对齐取自核心的规划器


def test_the_397b_experts_cut_sixteen_ways_are_64_intermediate_and_256_hidden_columns_a_chip() -> None:
    cut, why = tp_moe.expert_cut(512, 4096, 1024, 16)
    assert why is None and cut is not None
    assert (cut.expert_cols, cut.down_cols) == (64, 256)
    assert [cut.expert_first(c) for c in (0, 1, 15)] == [0, 64, 960]
    assert [cut.down_first(c) for c in (0, 1, 15)] == [0, 256, 3840]


@pytest.mark.parametrize(
    ("hidden", "inter", "chips", "what"),
    [(4096, 1024, 32, "中间维"), (4096, 1000, 4, "中间维"), (1024, 1024, 16, "隐藏宽")],
)
def test_a_cut_whose_share_is_not_whole_tiles_is_refused_by_name(
    hidden: int, inter: int, chips: int, what: str
) -> None:
    cut, why = tp_moe.expert_cut(32, hidden, inter, chips)
    assert cut is None and why is not None and what in why


def test_the_gate_and_up_rows_of_a_chip_are_the_same_columns_of_both_halves() -> None:
    cut, _ = tp_moe.expert_cut(4, 1024, 256, 4)
    assert cut is not None
    rows = tp_moe._gate_up_rows(cut, 2).tolist()
    assert rows == list(range(128, 192)) + list(range(256 + 128, 256 + 192))


def test_block_scales_cut_on_whole_blocks_are_taken_as_they_are() -> None:
    scales = torch.arange(2 * 8 * 3, dtype=torch.float32).reshape(2, 8, 3)
    got, block = tp_moe._cut_scales(scales, [(256, 512)])
    assert block == (128, 128) and torch.equal(got, scales[:, 2:4])


def test_block_scales_cut_inside_a_block_are_refined_to_64_rows_each_the_scale_of_its_parent() -> None:
    scales = torch.arange(2 * 16 * 3, dtype=torch.float32).reshape(2, 16, 3)
    # 397B 的 w13 在 16 颗上 chip 5：gate 的 [320, 384) 行、up 的 [1344, 1408) 行，都是半个 128 块
    got, block = tp_moe._cut_scales(scales, [(320, 384), (1344, 1408)])
    assert block == (64, 128)
    assert torch.equal(got, torch.stack([scales[:, 320 // 128], scales[:, 1344 // 128]], dim=1))
    with pytest.raises(ValueError, match="64 的倍数"):
        tp_moe._cut_scales(scales, [(32, 96)])


def entries_that_hand_back_what_they_get() -> dict[str, Any]:
    return {
        "pack_experts_cut": lambda w: ("cut", w),
        "pack_experts_fp8": lambda codes, scales, block: (("q", codes), ("s", scales, block)),
    }


def test_a_chips_fp8_pieces_are_its_rows_of_the_codes_and_the_scales_with_the_block_they_are_in() -> None:
    cut, _ = tp_moe.expert_cut(2, 4096, 1024, 16)
    assert cut is not None
    codes13 = torch.arange(2 * 2048 * 4, dtype=torch.float32).reshape(2, 2048, 4)
    codes2 = torch.arange(2 * 4096 * 3, dtype=torch.float32).reshape(2, 4096, 3)
    s13 = torch.rand(2, 16, 32)
    s2 = torch.rand(2, 32, 8)
    weights = {"w13": codes13, "w2": codes2, "w13s": s13, "w2s": s2}
    pieces = tp_moe.chip_pieces(cut, 5, "fp8", weights, entries_that_hand_back_what_they_get())
    assert torch.equal(pieces["w13"][1], codes13[:, list(range(320, 384)) + list(range(1344, 1408))])
    _, scales13, block13 = pieces["w13s"]
    assert block13 == (64, 128) and torch.equal(scales13, torch.stack([s13[:, 2], s13[:, 10]], dim=1))
    assert torch.equal(pieces["w2"][1], codes2[:, 1280:1536])
    _, scales2, block2 = pieces["w2s"]
    assert block2 == (128, 128) and torch.equal(scales2, s2[:, 10:12])


def test_a_chips_bf16_pieces_are_packed_without_padding() -> None:
    cut, _ = tp_moe.expert_cut(2, 1024, 256, 4)
    assert cut is not None
    w13, w2 = torch.randn(2, 512, 1024), torch.randn(2, 1024, 256)
    pieces = tp_moe.chip_pieces(cut, 1, "bf16", {"w13": w13, "w2": w2}, entries_that_hand_back_what_they_get())
    assert torch.equal(pieces["w13"][1], w13[:, list(range(64, 128)) + list(range(320, 384))])
    assert torch.equal(pieces["w2"][1], w2[:, 256:512])


# ───────── 前向的编排（设备层与 FlagGems 的分段入口换成主机上的桩） ─────────


class Pair:
    def __init__(self, writes: Any, current: list[int]) -> None:
        self.writes, self.launched, self.current = writes, [], current

    @contextlib.contextmanager
    def on(self, chip: int) -> Iterator[None]:
        self.launched.append(chip)
        self.current[:] = [chip]
        yield


@pytest.fixture
def ledger(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    found: dict[str, Any] = {"pairs": [], "exchanges": [], "broadcasts": [], "current": []}

    @contextlib.contextmanager
    def tp_pair(writes: Any, reads: Any = None) -> Iterator[Pair]:
        pair = Pair(writes, found["current"])
        found["pairs"].append(pair)
        yield pair

    stub = types.ModuleType("vllm_dope.device")
    stub.tp_pair = tp_pair  # type: ignore[attr-defined]
    stub.tp_exchange = lambda start, size, to="all": found["exchanges"].append((start, size, to))  # type: ignore[attr-defined]
    stub.tp_broadcast = lambda start, size: found["broadcasts"].append((start, size))  # type: ignore[attr-defined]
    stub.named_counters = lambda names: dict.fromkeys(names, 0)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm_dope.device", stub)
    monkeypatch.setattr(vllm_dope, "device", stub, raising=False)
    monkeypatch.setattr(tp, "_RECORD", [])
    return found


def stub_entries(found: dict[str, Any], path: str, rows: int, tokens: int) -> dict[str, Any]:
    """主机上的桩：gate_up 写「芯粒号 + 1」，down 写「这一颗读到的 h 的行和 ÷ 64 + 芯粒号」，加权求和照抄。"""

    def segments(x: Any, weights: Any, ids: Any, experts: int, inter: int, n2: int, host_tables: Any = None) -> Any:
        return types.SimpleNamespace(path=path, rows=rows, tokens=tokens)

    def gate_up(seg: Any, *args: Any) -> None:
        out = args[-1]
        assert out.data_ptr() % 1024 == 0, "每块的起址对齐到 1 KiB"
        out.fill_(found["current"][0] + 1)

    def down(seg: Any, h: Any, *args: Any) -> None:
        out = args[-1]
        found.setdefault("h", h.clone())
        mean = h.float().sum(dim=1, keepdim=True)[: out.shape[0]] / 64
        out.copy_((mean + found["current"][0]).to(out.dtype).expand_as(out))

    def combine(seg: Any, op: Any, out: Any) -> None:
        out.copy_(op[: out.shape[0]])

    return {
        "moe_segments": segments,
        "moe_segment_gate_up": gate_up,
        "moe_segment_gate_up_fp8": gate_up,
        "moe_segment_down": down,
        "moe_segment_down_fp8": down,
        "moe_segment_combine": combine,
    }


@pytest.mark.parametrize(("path", "tokens", "rows"), [("routes", 3, 30), ("sorted", 20, 48)])
def test_each_chip_writes_its_block_and_two_exchanges_put_the_columns_back_in_chip_order(
    monkeypatch: pytest.MonkeyPatch, ledger: dict[str, Any], path: str, tokens: int, rows: int
) -> None:
    chips = 4
    cut, _ = tp_moe.expert_cut(8, 1024, 256, chips)
    assert cut is not None
    monkeypatch.setattr(tp_moe, "NATIVE", False)
    monkeypatch.setattr(tp_moe, "_entries", lambda: stub_entries(ledger, path, rows, tokens))
    spec = tp_moe.TpExperts(cut=cut, kind="bf16", w13=torch.empty(0), w2=torch.empty(0))
    x = torch.zeros((tokens, 1024), dtype=torch.bfloat16)
    out = tp_moe.forward(spec, x, torch.zeros((tokens, 10)), torch.zeros((tokens, 10), dtype=torch.int32))
    # gate_up、down（预填另有加权求和）各一次成组发射，每次四颗都发、各声明自己那一块
    assert len(ledger["pairs"]) == (3 if path == "sorted" else 2)
    for pair in ledger["pairs"]:
        assert pair.launched == list(range(chips))
        assert all(len(writes) == 1 for writes in pair.writes)
    # XE1：h 是各颗的 64 列按芯粒的次序拼起来
    h = ledger["h"]
    assert tuple(h.shape) == (rows, 256)
    assert all(bool((h[:, 64 * c : 64 * (c + 1)] == c + 1).all()) for c in range(chips))
    # XE2：输出的第 c 段 256 列是 chip c 算的
    assert [to for _start, _size, to in ledger["exchanges"]] == ["all", "all"]
    mean = float(sum(c + 1 for c in range(chips)))
    for c in range(chips):
        assert bool((out[:, 256 * c : 256 * (c + 1)].float() == mean + c).all()), c


class StubNative:
    """torch-dope `native_moe` 的分段接口的桩：gate_up 写「芯粒号 + 1」，down 写「读到的 h 的行和 ÷ 64 + 芯粒号」（前 out 行；
    预填是 down 写行和 ÷ 64、加权求和再加芯粒号）。`path` 是 None 时 `tp_plan` 回不走。"""

    def __init__(self, found: dict[str, Any], path: str | None, tokens: int, places: int = 48) -> None:
        self.found, self.path, self.tokens, self.places = found, path, tokens, places
        self.calls: list[str] = []

    def tp_plan(self, x: Any, wts: Any, ids: Any, *, experts: int, inter: int, inter_full: int, n2: int) -> Any:
        if self.path is None:
            return None
        rows = 10 * self.tokens * self.tokens if self.path == "decode" else self.places
        padded = -(-self.tokens // 16) * 16 if self.path == "prefill" else self.tokens
        return types.SimpleNamespace(path=self.path, tab_words=96, padded=padded, act_rows=lambda places=0: rows)

    def _chip(self) -> int:
        return int(self.found["current"][0])

    def tp_gate_up(self, plan: Any, x: Any, w13: Any, ids: Any, act: Any, tab: Any) -> None:
        self.calls.append("gate_up")
        assert act.data_ptr() % 1024 == 0
        act.fill_(self._chip() + 1)

    def tp_down(self, plan: Any, h: Any, w2: Any, tab: Any, wts: Any, ysc: Any, out: Any) -> None:
        self.calls.append("down")
        self.found.setdefault("h", h.clone())
        mean = h.float().sum(dim=1, keepdim=True)[: out.shape[0]] / 64
        out.copy_((mean + self._chip()).to(out.dtype).expand_as(out))

    def tp_prefill_tables(self, plan: Any, ids: Any, wts: Any) -> Any:
        t = [torch.zeros(16, dtype=torch.int32) for _ in range(4)]
        return types.SimpleNamespace(places=self.places, tensors=lambda: tuple(t))

    def tp_gup(self, plan: Any, x: Any, w13: Any, tables: Any, act: Any) -> None:
        self.calls.append("gup")
        act.fill_(self._chip() + 1)

    def tp_dnp(self, plan: Any, h: Any, w2: Any, tables: Any, ys: Any) -> None:
        self.calls.append("dnp")
        self.found.setdefault("h", h.clone())
        # ys 每颗芯粒各一份（同址）：主机上的桩只有一份，芯粒号留到加权求和再加
        ys.copy_((h.float().sum(dim=1, keepdim=True) / 64).to(ys.dtype).expand_as(ys))

    def tp_comb(self, plan: Any, ys: Any, tables: Any, out: Any) -> None:
        self.calls.append("comb")
        out.copy_(ys[: out.shape[0]] + self._chip())


@pytest.mark.parametrize(("path", "tokens"), [("decode", 2), ("prefill", 20)])
def test_the_native_path_writes_the_same_blocks_and_exchanges_as_flaggems(
    monkeypatch: pytest.MonkeyPatch, ledger: dict[str, Any], path: str, tokens: int
) -> None:
    chips = 4
    cut, _ = tp_moe.expert_cut(8, 1024, 256, chips)
    assert cut is not None
    native = StubNative(ledger, path, tokens)
    monkeypatch.setattr(tp_moe, "_native_moe", lambda: native)
    monkeypatch.setattr(tp_moe, "_entries", lambda: pytest.fail("走了原生件就不该再找 FlagGems"))
    tp_moe.reset_native_stats()
    spec = tp_moe.TpExperts(cut=cut, kind="bf16", w13=torch.empty(0), w2=torch.empty(0))
    x = torch.zeros((tokens, 1024), dtype=torch.bfloat16)
    out = tp_moe.forward(spec, x, torch.zeros((tokens, 10)), torch.zeros((tokens, 10), dtype=torch.int32))
    assert tuple(out.shape) == (tokens, 1024)
    assert native.calls == (["gate_up"] * chips + ["down"] * chips if path == "decode" else
                            ["gup"] * chips + ["dnp"] * chips + ["comb"] * chips)  # fmt: skip
    assert len(ledger["pairs"]) == (2 if path == "decode" else 3)
    for pair in ledger["pairs"]:
        assert pair.launched == list(range(chips))
    if path == "decode":
        # gate_up 另写槽表、down 另写暂存：每颗都声明（之后各芯粒各异）
        assert all(len(writes) == 2 for pair in ledger["pairs"] for writes in pair.writes)
        assert ledger["broadcasts"] == []
    else:
        assert len(ledger["broadcasts"]) == 4  # 主机排的四张表
    h = ledger["h"]
    assert all(bool((h[:, 64 * c : 64 * (c + 1)] == c + 1).all()) for c in range(chips))
    assert [to for _start, _size, to in ledger["exchanges"]] == ["all", "all"]
    mean = float(sum(c + 1 for c in range(chips)))
    for c in range(chips):
        assert bool((out[:, 256 * c : 256 * (c + 1)].float() == mean + c).all()), c
    assert tp_moe.native_stats() == {"native": 1, "fallback": 0, "reasons": {}}


@pytest.mark.parametrize("kind", ["bf16", "fp8"])
def test_a_layer_the_native_path_does_not_take_falls_back_to_flaggems_and_is_counted(
    monkeypatch: pytest.MonkeyPatch, ledger: dict[str, Any], kind: str
) -> None:
    chips, tokens = 4, 3
    cut, _ = tp_moe.expert_cut(8, 1024, 256, chips)
    assert cut is not None
    monkeypatch.setattr(tp_moe, "_native_moe", lambda: StubNative(ledger, None, tokens))
    monkeypatch.setattr(tp_moe, "_entries", lambda: stub_entries(ledger, "routes", 30, tokens))
    tp_moe.reset_native_stats()
    spec = tp_moe.TpExperts(cut=cut, kind=kind, w13=torch.empty(0), w2=torch.empty(0))
    x = torch.zeros((tokens, 1024), dtype=torch.bfloat16)
    tp_moe.forward(spec, x, torch.zeros((tokens, 10)), torch.zeros((tokens, 10), dtype=torch.int32))
    want = "plan" if kind == "bf16" else "fp8"
    assert tp_moe.native_stats() == {"native": 0, "fallback": 1, "reasons": {want: 1}}
    assert len(ledger["pairs"]) == 2
