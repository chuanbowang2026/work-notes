p = "tests/test_tensor_parallel_blocks.py"
s = open(p).read()
s += '''

def test_fp8_native_rows_are_padded_once_outside_the_paired_launch(monkeypatch) -> None:
    """原生 FP8 块走预填件、行数不是整块：`_fp8_padded_rows` 在成对发射之外补一次（多的行是 0）；解码档、整块、没有原生块都不补。"""
    import types

    fake = types.SimpleNamespace(DECODE_ROWS=(1, 2, 4, 8), prefill_rows=lambda k, layout: 16)
    monkeypatch.setattr(tp, "_native_fp8", lambda: fake)
    layer = types.SimpleNamespace()
    block = types.SimpleNamespace(kind="fp8w")
    setattr(layer, tp.prepack.TP_BLOCKS, [block])
    rows = torch.arange(17 * 4, dtype=torch.float32).reshape(17, 4)
    original, padded = tp._fp8_padded_rows(layer, rows)
    assert original is rows and padded.shape == (32, 4)
    assert torch.equal(padded[:17], rows) and not padded[17:].any()
    assert tp._fp8_padded_rows(layer, rows[:8]) is None
    assert tp._fp8_padded_rows(layer, torch.zeros(32, 4)) is None
    block.kind = "fp8"
    assert tp._fp8_padded_rows(layer, rows) is None
'''
open(p, "w").write(s)
