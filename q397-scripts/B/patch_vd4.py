p = "vllm_dope/tensor_parallel.py"
s = open(p).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old[:80], s.count(old))
    s = s.replace(old, new)


rep('''    if block.kind in ("fp8k", "fp8w"):
        mm_fp8k = _mm_fp8k() if block.kind == "fp8k" else _mm_fp8w()

        def launch_fp8k(rows: Any, chip: int, out: Any) -> None:
            mm_fp8k(rows, block.view(chip), block.part("scales", chip), block.n[chip], out=out)
''', '''    if block.kind in ("fp8k", "fp8w"):
        mm_fp8k = _mm_fp8k() if block.kind == "fp8k" else _mm_fp8w()

        def launch_fp8k(rows: Any, chip: int, out: Any) -> None:
            # 预填件要 x 补到整块的行：`split_linear` 在成对发射之外补好了（`_FP8_PADDED`），这里取补好的那份（真行数看 out）
            padded = _FP8_PADDED.get()
            source = padded[1] if padded is not None and padded[0] is rows else rows
            mm_fp8k(source, block.view(chip), block.part("scales", chip), block.n[chip], out=out)
''')
rep('''def split_linear(layer: Any, x: Any, bias: Any = None) -> Any:''', '''#: 原生 FP8 块（`fp8k`、`fp8w`）的预填件要 x 补到整块（RB 行）的倍数：`split_linear` 在成对发射之外补一次，
#: 记成（原来的行, 补好的那份），各颗芯粒的发射取补好的那份（每颗恰好一次发射，不在配对里清零、拷贝）。
_FP8_PADDED: contextvars.ContextVar[tuple[Any, Any] | None] = contextvars.ContextVar("dope_fp8_padded", default=None)


def _fp8_padded_rows(layer: Any, rows: Any) -> tuple[Any, Any] | None:
    """这一层有原生 FP8 块、行数走预填件又不是整块时，补好的 x（多出的行是 0，只读不写）；不用补回 `None`。"""
    blocks = [block for block in getattr(layer, prepack.TP_BLOCKS) if block.kind in ("fp8k", "fp8w")]
    module = _native_fp8()
    if not blocks or module is None:
        return None
    import torch

    count, k = int(rows.shape[0]), int(rows.shape[1])
    if count in module.DECODE_ROWS:
        return None
    rb = max(module.prefill_rows(k, "w8" if block.kind == "fp8w" else "kmj") for block in blocks)
    if count % rb == 0:
        return None
    padded = torch.zeros((-(-count // rb) * rb, k), dtype=rows.dtype, device=rows.device)
    padded[:count].copy_(rows)
    return rows, padded


def split_linear(layer: Any, x: Any, bias: Any = None) -> Any:
    """`_split_linear`，原生 FP8 块要补 x 的行时先在成对发射之外补好（`_FP8_PADDED`）。"""
    rows = x.reshape(-1, x.shape[-1])
    padded = _fp8_padded_rows(layer, rows if rows.is_contiguous() else rows.contiguous()) if bias is None else None
    if padded is None:
        return _split_linear(layer, x, bias)
    token = _FP8_PADDED.set(padded)
    try:
        return _split_linear(layer, x, bias, rows=padded[0])
    finally:
        _FP8_PADDED.reset(token)


def _split_linear(layer: Any, x: Any, bias: Any = None, rows: Any = None) -> Any:''')
rep('''    spec: TpLinear = getattr(layer, SPLIT_ATTR)
    rows = x.reshape(-1, x.shape[-1])
    if not rows.is_contiguous():''', '''    spec: TpLinear = getattr(layer, SPLIT_ATTR)
    if rows is None:
        rows = x.reshape(-1, x.shape[-1])
    if not rows.is_contiguous():''')
open(p, "w").write(s)
print("ok")
