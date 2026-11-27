"""W8A8（w8）的 FP8 层另打一份 kmj、行数走预填件时用 kmj（`fp8_weights.prefill_kmj`）：不切的层（`pack_layer` / `forward`）与切开的层
（`tensor_parallel._launcher`）同一个判法——解码件那几档（1、2、4、8 行）走 w8，别的行数走 kmj；开关关了照旧全走 w8。"""

from __future__ import annotations

import types
from typing import Any

import pytest
import torch

from vllm_dope import fp8_weights, tensor_parallel


def stub_native(calls: list[tuple[str, int]]) -> Any:
    def pack(tag: str) -> Any:
        def run(c: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return torch.full((c.shape[1], c.shape[0]), 1 if tag == "w8" else 2, dtype=torch.uint8), torch.ones(1)

        return run

    def mm(tag: str) -> Any:
        def run(rows: torch.Tensor, wq: torch.Tensor, ws: torch.Tensor, n: int, *, out: Any = None) -> torch.Tensor:
            calls.append((tag, int(wq.view(torch.uint8).flatten()[0])))
            m = int(out.shape[0]) if out is not None else int(rows.shape[0])
            return torch.zeros((m, n), dtype=torch.bfloat16) if out is None else out

        return run

    return types.SimpleNamespace(
        LAYOUTS={"kmj": (), "w8": ()},
        DECODE_ROWS=(1, 2, 4, 8),
        kmajor_ready=lambda n, k, layout="kmj": None,
        pack_fp8_w8=pack("w8"),
        pack_fp8_kmajor=pack("kmj"),
        mm_fp8_w8=mm("w8"),
        mm_fp8_kmajor=mm("kmj"),
    )


def fp8_layer(n: int = 512, k: int = 256) -> Any:
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(torch.zeros((n, k), dtype=torch.float8_e4m3fn), requires_grad=False)
    layer.weight_scale_inv = torch.nn.Parameter(torch.ones((n // 128, k // 128)), requires_grad=False)
    layer.bias = None
    return layer


@pytest.mark.parametrize("switch", ["1", "0"])
def test_an_unsplit_w8_layer_takes_kmj_for_prefill_rows_and_w8_for_decode_rows(monkeypatch: pytest.MonkeyPatch, switch: str) -> None:
    calls: list[tuple[str, int]] = []
    monkeypatch.setattr(fp8_weights, "native_fp8", lambda: stub_native(calls))
    monkeypatch.delenv(fp8_weights.FP8_LAYOUT_ENV, raising=False)
    monkeypatch.setenv(fp8_weights.PREFILL_KMJ_ENV, switch)
    layer = fp8_layer()
    fp8_weights.pack_layer(layer, "model.layers.0.linear_attn.in_proj_qkvz")
    assert getattr(layer, fp8_weights.PACKED_LAYOUT) == "w8"
    assert (getattr(layer, fp8_weights.PACKED_CODES_KMJ, None) is not None) == (switch == "1")
    for rows in (1, 2, 3, 4, 8, 16, 17, 64):
        fp8_weights.forward(layer, torch.zeros((rows, 256), dtype=torch.bfloat16), None)
    want_kmj = switch == "1"
    assert calls == [
        ("kmj", 2) if want_kmj and rows not in (1, 2, 4, 8) else ("w8", 1) for rows in (1, 2, 3, 4, 8, 16, 17, 64)
    ]


def test_a_split_w8_block_launches_its_kmj_copy_for_prefill_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, int]] = []
    native = stub_native(calls)
    monkeypatch.setattr(tensor_parallel, "_native_fp8", lambda: native)
    monkeypatch.setattr(tensor_parallel, "_mm_fp8w", lambda: native.mm_fp8_w8)
    monkeypatch.setattr(tensor_parallel, "_mm_fp8k", lambda: native.mm_fp8_kmajor)

    def block(kind: str, fill: int, prefill: Any = None) -> Any:
        codes = torch.full((256, 512), fill, dtype=torch.uint8)
        return types.SimpleNamespace(
            kind=kind, n=(512,), prefill=prefill, view=lambda chip: codes, part=lambda name, chip: torch.ones(1)
        )

    w8 = block("fp8w", 1, prefill=block("fp8k", 2))
    launch = tensor_parallel._launcher(w8)
    for rows in (1, 3, 8, 16):
        launch(torch.zeros((rows, 256), dtype=torch.bfloat16), 0, torch.empty((rows, 512), dtype=torch.bfloat16))
    assert calls == [("w8", 1), ("kmj", 2), ("w8", 1), ("kmj", 2)]
    calls.clear()
    plain = tensor_parallel._launcher(block("fp8w", 1))
    plain(torch.zeros((16, 256), dtype=torch.bfloat16), 0, torch.empty((16, 512), dtype=torch.bfloat16))
    assert calls == [("w8", 1)]
