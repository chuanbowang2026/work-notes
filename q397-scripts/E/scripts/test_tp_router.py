"""板内张量并行切开 MoE 的路由门（`mlp.gate`，N = 专家数；`tensor_parallel.router_cut`、`_split_blocked_rows`）（不 import vllm；设备层换成记账的桩，
矩阵乘换成主机上的同一算法，同 `tests/test_tp_uneven.py`）：

- 切法：每颗的列数是 64 的倍数里让芯粒装得下的最小的，有活的前几颗一样宽、连续排开（397B：512 个专家 16 颗 ⇒ 每颗 64 列、前 8 颗）；
  切不开（专家数不是 64 的倍数、只够一颗）不切，装载时也不建在主机上；开关 `VLLM_DOPE_TP_ROUTER=0` 不切；
- 前向：有活的芯粒各写按芯粒分块的一块（N 大于 2 时块距补到 1 KiB、每块起址对齐 1 KiB），没活的不发、不声明；一次交换盖住这几块；
  排回行主序之后对整宽的矩阵乘逐位相同（逐列计算，不跨芯粒归约），一行与多行都是。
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
from vllm_dope import prepack
from vllm_dope import tensor_parallel as tp

pytestmark = pytest.mark.needs_core


class Pair:
    def __init__(self, writes: Any, reads: Any) -> None:
        self.writes, self.reads, self.launched = writes, reads, []

    @contextlib.contextmanager
    def on(self, chip: int) -> Iterator[None]:
        self.launched.append(chip)
        yield


@pytest.fixture
def ledger(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[Any]]:
    found: dict[str, list[Any]] = {"pairs": [], "exchanges": []}

    @contextlib.contextmanager
    def tp_pair(writes: Any, reads: Any = None) -> Iterator[Pair]:
        pair = Pair(writes, reads)
        found["pairs"].append(pair)
        yield pair

    def tp_exchange(start: int, size: int, to: str = "all") -> None:
        found["exchanges"].append((start, size, to))

    stub = types.ModuleType("vllm_dope.device")
    stub.tp_pair = tp_pair  # type: ignore[attr-defined]
    stub.tp_exchange = tp_exchange  # type: ignore[attr-defined]
    stub.named_counters = lambda names: dict.fromkeys(names, 0)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm_dope.device", stub)
    monkeypatch.setattr(vllm_dope, "device", stub, raising=False)
    monkeypatch.setattr(tp, "_RECORD", [])
    monkeypatch.setattr(tp, "_mm_packed", lambda: host_mm)
    monkeypatch.setattr(tp, "_packed_native", lambda: None)
    return found


def host_mm(rows: torch.Tensor, weight: torch.Tensor, n: int, *, out: torch.Tensor) -> None:
    out.copy_((rows.float() @ weight[:n].float().t()).to(out.dtype))


def router(weight: torch.Tensor, chips: int) -> Any:
    experts = int(weight.shape[0])
    cut = tp.router_cut(experts, chips)
    assert cut is not None
    cols, active = cut
    widths = (cols,) * active + (0,) * (chips - active)
    starts = tuple(min(chip * cols, experts) for chip in range(chips))
    pieces = [weight[start : start + n] for start, n in zip(starts, widths, strict=True)]

    class Block(tp.TpBlock):
        def view(self, chip: int) -> Any:
            return pieces[chip]

    block = Block(name="router", buffer=None, shapes=tuple((n, weight.shape[1]) for n in widths), n=widths, col0=starts)
    layer = type("Gate", (), {})()
    setattr(layer, tp.SPLIT_ATTR, tp.TpLinear(width=experts, exchange="blocked"))
    setattr(layer, prepack.TP_BLOCKS, [block])
    return layer


def test_the_router_cut_gives_whole_64_column_pieces_to_the_first_chips() -> None:
    assert tp.router_cut(512, 16) == (64, 8), "397B：每颗 64 列、前 8 颗有活"
    assert tp.router_cut(512, 4) == (128, 4)
    assert tp.router_cut(128, 2) == (64, 2)
    assert tp.router_cut(128, 16) == (64, 2)
    assert tp.router_cut(64, 16) is None, "只够一颗：不切"
    assert tp.router_cut(32, 16) is None and tp.router_cut(16, 2) is None, "不是 64 的倍数：不切"
    assert tp.router_cut(512, 1) is None


def test_the_router_cuts_cover_the_experts_in_order() -> None:
    dims = tp.TpDims(layers=1, hidden=4096, intermediate=1024, num_heads=32, num_kv_heads=2, head_size=256, vocab=1024,
                     dtype_bytes=2, experts=512, top_k=10, expert_intermediate=1024)
    ((name, cuts),) = tp._layer_cuts("router", dims, 16)
    assert name == "router"
    assert cuts == [(c, 1, 64, 64 * c) for c in range(8)] + [(8, 0, 0, 512)] * 8
    assert tp._layer_rows("router", dims) == 512


def test_the_gate_is_built_on_the_host_only_when_the_switch_is_on(monkeypatch: pytest.MonkeyPatch) -> None:
    prefix = "language_model.model.layers.3.mlp.gate"
    assert tp.host_layer_kind(prefix, ["moe"]) == "router"
    assert tp.host_layer_kind(prefix, ["mlp"]) is None, "不切 moe 不碰路由门"
    assert tp.host_layer_kind("language_model.model.layers.3.mlp.shared_expert_gate", ["moe", "mlp"]) is None
    assert tp.host_layer_kind("language_model.model.layers.3.mlp.gate_up_proj", ["moe", "mlp"]) == "gate_up"
    monkeypatch.setenv(tp.ROUTER_SPLIT_ENV, "0")
    assert tp.host_layer_kind(prefix, ["moe"]) is None


@pytest.mark.parametrize(("experts", "chips", "rows"), [(512, 16, 1), (512, 16, 5), (128, 2, 1), (128, 2, 3), (512, 4, 2)])
def test_the_split_router_gives_the_whole_width_bits(
    ledger: dict[str, list[Any]], experts: int, chips: int, rows: int
) -> None:
    torch.manual_seed(experts + chips + rows)
    weight = torch.randn(experts, 64, dtype=torch.bfloat16)
    x = torch.randn(rows, 64, dtype=torch.bfloat16)
    out = tp.split_linear(router(weight, chips), x)
    assert tuple(out.shape) == (rows, experts)
    assert torch.equal(out, (x.float() @ weight.float().t()).to(torch.bfloat16))
    cols, active = tp.router_cut(experts, chips)
    (pair,) = ledger["pairs"]
    assert pair.launched == list(range(active)), "有活的前几颗一组发，没活的不发"
    assert [bool(write) for write in pair.writes] == [chip < active for chip in range(chips)]
    starts = [pair.writes[chip][0][0] for chip in range(active)]
    for chip in range(active):
        ((start, size),) = pair.writes[chip]
        assert size == rows * cols * 2, "每颗声明写它那一整块"
        if chips > 2:
            assert start % 1024 == 0, "N 大于 2：每块起址对齐芯粒间搬运的 1 KiB"
    if chips > 2:
        assert len({b - a for a, b in zip(starts, starts[1:])}) == 1 and (starts[1] - starts[0]) % 1024 == 0
    ((start, size, to),) = ledger["exchanges"]
    assert to == "all" and start == starts[0] and start + size == starts[-1] + rows * cols * 2, "一次交换盖住这几块"
