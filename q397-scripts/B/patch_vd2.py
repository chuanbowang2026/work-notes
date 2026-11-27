p = "vllm_dope/tensor_parallel.py"
s = open(p).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old[:80], s.count(old))
    s = s.replace(old, new)


rep('''def _mm_fp8k() -> Callable[..., Any]:
    """k 主序的 FP8 块的矩阵乘 `mm_fp8_kmajor(a, wq, ws, n, out=…)`（torch-dope `native_fp8`，dopekern 的 `linear_f8k*` 件；与 FlagGems `mm_fp8` 逐位相同）。"""
    import importlib

    entry: Callable[..., Any] = importlib.import_module("torch_dope.native_fp8").mm_fp8_kmajor
    return entry
''', '''def _mm_fp8k() -> Callable[..., Any]:
    """k 主序的 FP8 块的矩阵乘 `mm_fp8_kmajor(a, wq, ws, n, out=…)`（torch-dope `native_fp8`，dopekern 的 `linear_f8k*` 件，W8A16；与 FlagGems `mm_fp8` 逐位相同）。"""
    import importlib

    entry: Callable[..., Any] = importlib.import_module("torch_dope.native_fp8").mm_fp8_kmajor
    return entry


def _mm_fp8w() -> Callable[..., Any]:
    """W8A8 的 FP8 块的矩阵乘 `mm_fp8_w8(a, wq, ws, n, out=…)`（torch-dope `native_fp8`，dopekern 的 `linear_w8*` 件：激活在件里每行每 128 个一组量化）。"""
    import importlib

    entry: Callable[..., Any] = importlib.import_module("torch_dope.native_fp8").mm_fp8_w8
    return entry
''')
rep('''#: `fp8k` 是 FP8 的 k 主序版式（`_pack_host_fp8` 在原生件齐了的层上用它）。
_QUANT_ENTRIES = {"w4": ("mm_w4", "_mm_w4"), "fp8": ("mm_fp8", "_mm_fp8"), "fp8k": ("mm_fp8_kmajor", "_mm_fp8k")}''',
'''#: `fp8k`、`fp8w` 是 FP8 的两种原生版式（W8A16 的 k 主序、W8A8 的八位块序；`_pack_host_fp8` 在原生件齐了的层上用）。
_QUANT_ENTRIES = {
    "w4": ("mm_w4", "_mm_w4"),
    "fp8": ("mm_fp8", "_mm_fp8"),
    "fp8k": ("mm_fp8_kmajor", "_mm_fp8k"),
    "fp8w": ("mm_fp8_w8", "_mm_fp8w"),
}''')
rep('''    if block.kind == "fp8k":
        mm_fp8k = _mm_fp8k()
''', '''    if block.kind in ("fp8k", "fp8w"):
        mm_fp8k = _mm_fp8k() if block.kind == "fp8k" else _mm_fp8w()
''')
rep('''    kmajor = _fp8_kmajor_for(k, [n for _name, per_chip in cuts for _start, _count, n, _col0 in per_chip if n])
    pack = kmajor.pack_fp8_kmajor if kmajor is not None else entries["pack_weight_fp8"]''',
'''    layout = fp8_native_layout(k, [n for _name, per_chip in cuts for _start, _count, n, _col0 in per_chip if n])
    kmajor = None if layout is None else _native_fp8()
    pack = entries["pack_weight_fp8"] if kmajor is None else (kmajor.pack_fp8_w8 if layout == "w8" else kmajor.pack_fp8_kmajor)''')
rep('''kind="fp8k" if kmajor is not None else "fp8",''', '''kind={None: "fp8", "kmj": "fp8k", "w8": "fp8w"}[layout],''')
i = s.index("#: FP8 线性层用不用 k 主序版式")
j = s.index("def _pack_host_fp8(")
s = s[:i] + '''#: FP8 线性层用哪种版式（`fp8_native_layout`）：`w8`（W8A8，TU 八位，dopekern `linear_w8*`）、`kmj`（W8A16 k 主序，`linear_f8k*`，与 FlagGems 逐位）、
#: `flaggems`（FlagGems 的原生块序与 `mm_fp8`）；不设时取原生件收的第一种（w8、kmj），都不收照旧 FlagGems。
FP8_LAYOUT_ENV = "VLLM_DOPE_FP8_LAYOUT"
FP8_LAYOUTS = ("w8", "kmj", "flaggems")


def _native_fp8() -> Any | None:
    import importlib

    try:
        return importlib.import_module("torch_dope.native_fp8")
    except ImportError:
        return None


def fp8_native_layout(k: int, widths: Sequence[int]) -> str | None:
    """这一层（输入宽 `k`，各颗有活的芯粒的真宽 `widths`；不切的层就是整宽）用哪种原生版式（`w8`、`kmj`），照旧 FlagGems 回 `None`。
    原生版式的码只有原生件读得了，所以在打包之前定（开关、库里这个 K 的件齐不齐、每颗的 N 收不收），不在前向时退回。
    给了 `VLLM_DOPE_FP8_LAYOUT` 而那种版式不收时也照旧 FlagGems（不换成另一种原生版式：换了数值就变了）。"""
    import os

    want = os.environ.get(FP8_LAYOUT_ENV, "")
    if want and want not in FP8_LAYOUTS:
        raise ValueError(f"{FP8_LAYOUT_ENV}={want!r} 认不得：只收 {'、'.join(FP8_LAYOUTS)}")
    if want == "flaggems":
        return None
    module = _native_fp8()
    if module is None or not hasattr(module, "LAYOUTS"):
        return None
    for layout in (want,) if want else ("w8", "kmj"):
        if all(module.kmajor_ready(n, k, layout) is None for n in widths):
            return layout
    return None


''' + s[j:]
open(p, "w").write(s)

t = "tests/test_tensor_parallel_blocks.py"
s = open(t).read()
i = s.index("def test_fp8_kmajor_is_chosen_only_when")
j = s.index("def test_an_fp8k_block_launches")
s = s[:i] + '''def test_fp8_native_layout_prefers_w8_then_kmj_and_honours_the_switch(monkeypatch) -> None:
    """FP8 线性层的版式（`fp8_native_layout`）：缺省先 w8、再 kmj，都不收照旧 FlagGems；给了开关只试那一种，`flaggems` 不问库。"""
    import sys
    import types

    ready = {"w8": {4096}, "kmj": {4096, 8192}}
    calls = []
    fake = types.ModuleType("torch_dope.native_fp8")
    fake.LAYOUTS = {"kmj": (), "w8": ()}
    fake.kmajor_ready = lambda n, k, layout="kmj": calls.append((n, k, layout)) or (None if n % 256 == 0 and k in ready[layout] else "不收")
    monkeypatch.setitem(sys.modules, "torch_dope.native_fp8", fake)
    monkeypatch.delenv(tp.FP8_LAYOUT_ENV, raising=False)
    assert tp.fp8_native_layout(4096, [1280, 1280]) == "w8"
    assert tp.fp8_native_layout(8192, [512]) == "kmj"
    assert tp.fp8_native_layout(4096, [1280, 1200]) is None
    assert tp.fp8_native_layout(2048, [512]) is None
    monkeypatch.setenv(tp.FP8_LAYOUT_ENV, "kmj")
    assert tp.fp8_native_layout(4096, [512]) == "kmj"
    monkeypatch.setenv(tp.FP8_LAYOUT_ENV, "w8")
    assert tp.fp8_native_layout(8192, [512]) is None
    monkeypatch.setenv(tp.FP8_LAYOUT_ENV, "flaggems")
    calls.clear()
    assert tp.fp8_native_layout(4096, [512]) is None and calls == []
    monkeypatch.setenv(tp.FP8_LAYOUT_ENV, "bogus")
    with pytest.raises(ValueError):
        tp.fp8_native_layout(4096, [512])


''' + s[j:]
s = s.replace('''    monkeypatch.setattr(tp, "_mm_fp8k", lambda: lambda rows, wq, ws, n, out=None: seen.append((tuple(wq.shape), tuple(ws.shape), n, out)))''',
'''    monkeypatch.setattr(tp, "_mm_fp8k", lambda: lambda rows, wq, ws, n, out=None: seen.append(("k", tuple(wq.shape), tuple(ws.shape), n, out)))
    monkeypatch.setattr(tp, "_mm_fp8w", lambda: lambda rows, wq, ws, n, out=None: seen.append(("w", tuple(wq.shape), tuple(ws.shape), n, out)))''')
s = s.replace('''    launch = tp._launcher(block)
    launch("rows", 0, "out")
    assert seen == [((4096, 512), (32, 512), 512, "out")]''', '''    tp._launcher(block)("rows", 0, "out")
    block.kind = "fp8w"
    tp._launcher(block)("rows", 0, "out")
    assert seen == [("k", (4096, 512), (32, 512), 512, "out"), ("w", (4096, 512), (32, 512), 512, "out")]''')
open(t, "w").write(s)
print("ok")
