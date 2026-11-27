p = "tests/test_tensor_parallel_blocks.py"
s = open(p).read()
s += '''

def test_fp8_kmajor_is_chosen_only_when_the_native_kernels_take_every_chip(monkeypatch) -> None:
    """FP8 线性层用不用 k 主序（`_fp8_kmajor_for`）：开关是 0 不用；torch-dope 的 `native_fp8` 说这个 K、每颗的 N 都收才用，有一颗不收就整层照旧。"""
    import sys
    import types

    calls = []
    fake = types.ModuleType("torch_dope.native_fp8")
    fake.kmajor_ready = lambda n, k: calls.append((n, k)) or (None if n % 256 == 0 and k == 4096 else "不收")
    monkeypatch.setitem(sys.modules, "torch_dope.native_fp8", fake)
    monkeypatch.delenv(tp.FP8_KMAJOR_ENV, raising=False)
    assert tp._fp8_kmajor_for(4096, [1280, 1280]) is fake
    assert tp._fp8_kmajor_for(4096, [1280, 1200]) is None
    assert tp._fp8_kmajor_for(2048, [512]) is None
    monkeypatch.setenv(tp.FP8_KMAJOR_ENV, "0")
    calls.clear()
    assert tp._fp8_kmajor_for(4096, [1280]) is None and calls == []


def test_an_fp8k_block_launches_the_kmajor_entry_with_the_chips_pieces(monkeypatch) -> None:
    """`fp8k` 的块：每颗发一次 `mm_fp8_kmajor(rows, 这颗的码, 这颗的 scale, 这颗的真宽, out=…)`。"""
    seen = []
    monkeypatch.setattr(tp, "_mm_fp8k", lambda: lambda rows, wq, ws, n, out=None: seen.append((tuple(wq.shape), tuple(ws.shape), n, out)))
    codes = torch.zeros((2, 4096 * 512), dtype=torch.uint8).view(-1)
    scales = torch.zeros((2, 32 * 512), dtype=torch.float32).view(-1)
    block = tp.TpBlock(
        name="w",
        buffer=codes,
        shapes=((4096, 512), (4096, 0)),
        n=(512, 0),
        col0=(0, 512),
        kind="fp8k",
        parts={"scales": tp.TpPart(buffer=scales, shapes=((32, 512), (32, 0)))},
    )
    launch = tp._launcher(block)
    launch("rows", 0, "out")
    assert seen == [((4096, 512), (32, 512), 512, "out")]
'''
open(p, "w").write(s)
