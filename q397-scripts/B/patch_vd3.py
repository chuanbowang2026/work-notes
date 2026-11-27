p = "vllm_dope/tensor_parallel.py"
s = open(p).read()
i = s.index("#: FP8 线性层用哪种版式（`fp8_native_layout`）")
j = s.index("def _pack_host_fp8(")
s = s[:i] + '''def _native_fp8() -> Any | None:
    return fp8_weights.native_fp8()


#: FP8 线性层的原生版式怎么选在 `vllm_dope.fp8_weights.native_layout`（不切的层与切开的层同一个判法：两边的数值才一样）。
fp8_native_layout = fp8_weights.native_layout
FP8_LAYOUT_ENV = fp8_weights.FP8_LAYOUT_ENV


''' + s[j:]
open(p, "w").write(s)

p = "vllm_dope/fp8_weights.py"
s = open(p).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, old[:60]
    s = s.replace(old, new)


rep('''**前向**（:func:`forward`）：不透明算子 `torch.ops.dope.fp8_linear(x, wq, ws, bias, n)`——图捕获与 `torch.compile` 都要看见一个节点，
拆开了打包与结果侧乘 scale 都白做。
"""''', '''**前向**（:func:`forward`）：不透明算子 `torch.ops.dope.fp8_linear(x, wq, ws, bias, n)`——图捕获与 `torch.compile` 都要看见一个节点，
拆开了打包与结果侧乘 scale 都白做。

**原生版式**（:func:`native_layout`，`VLLM_DOPE_FP8_LAYOUT`）：dopekern 有这一层的 K、N 的件时，码不打 FlagGems 的原生块序，打原生件读的版式——
`w8`（W8A8：码按 TU 八位块序，激活在件里每行每 128 个一组量化成 E4M3，同 GPU 上 vLLM 的语义）或 `kmj`（W8A16：k 主序，与 FlagGems `mm_fp8` 逐位相同）；
缺省先 w8 再 kmj，都不收照旧 FlagGems。板内张量并行切开的层（`vllm_dope.tensor_parallel._pack_host_fp8`）与不切的层（:func:`pack_layer`）
用同一个判法，所以单芯粒与切开逐位相同。不切的层走原生版式时在主机上打包再放上设备（不原地；这条只给单芯粒的对拍用）、前向直接调 torch-dope 的
`native_fp8`（没有带偏置的件：带偏置的层照旧 FlagGems）。
"""''')
rep('''def _quantized() -> Any:''', '''#: FP8 线性层用哪种版式：`w8`、`kmj`、`flaggems`；不设时取原生件收的第一种（w8、kmj），都不收照旧 FlagGems。
FP8_LAYOUT_ENV = "VLLM_DOPE_FP8_LAYOUT"
FP8_LAYOUTS = ("w8", "kmj", "flaggems")
#: 走原生版式的层上挂的版式名（`w8` 或 `kmj`）。
PACKED_LAYOUT = "dope_fp8_layout"


def native_fp8() -> Any | None:
    """torch-dope 的原生 FP8 模块（`native_fp8`，有 `LAYOUTS` 的那一版）；没有回 `None`。"""
    try:
        module = importlib.import_module("torch_dope.native_fp8")
    except ImportError:
        return None
    return module if hasattr(module, "LAYOUTS") else None


def native_layout(k: int, widths: Any) -> str | None:
    """这一层（输入宽 `k`，各颗有活的芯粒的真宽 `widths`；不切的层就是整宽）用哪种原生版式（`w8`、`kmj`），照旧 FlagGems 回 `None`。
    原生版式的码只有原生件读得了，所以在打包之前定（开关、库里这个 K 的件齐不齐、每颗的 N 收不收），不在前向时退回。
    给了 `VLLM_DOPE_FP8_LAYOUT` 而那种版式不收时照旧 FlagGems（不换成另一种原生版式：换了数值就变了）。"""
    import os

    want = os.environ.get(FP8_LAYOUT_ENV, "")
    if want and want not in FP8_LAYOUTS:
        raise ValueError(f"{FP8_LAYOUT_ENV}={want!r} 认不得：只收 {'、'.join(FP8_LAYOUTS)}")
    if want == "flaggems":
        return None
    module = native_fp8()
    if module is None:
        return None
    for layout in (want,) if want else ("w8", "kmj"):
        if all(module.kmajor_ready(int(n), int(k), layout) is None for n in widths):
            return layout
    return None


def _quantized() -> Any:''')
rep('''    weight, scale = layer.weight, layer.weight_scale_inv
    n, k = int(weight.shape[0]), int(weight.shape[1])
    check_shape(prefix, n, k)
    try:''', '''    weight, scale = layer.weight, layer.weight_scale_inv
    n, k = int(weight.shape[0]), int(weight.shape[1])
    layout = None if getattr(layer, "bias", None) is not None else native_layout(k, [n])
    if layout is not None:
        module = native_fp8()
        pack = module.pack_fp8_w8 if layout == "w8" else module.pack_fp8_kmajor
        try:
            wq, ws = pack(weight.data.to("cpu"), scale.data.to("cpu"))
        except ValueError as error:
            raise NotSupportedOnDope(f"{prefix}：这一层的 FP8 检查点在 dope 上用不了——{error}") from error
        setattr(layer, PACKED_CODES, wq.to(weight.device))
        setattr(layer, PACKED_SCALES, ws.to(weight.device))
        setattr(layer, PACKED_N, n)
        setattr(layer, PACKED_LAYOUT, layout)
        weight.data = torch.empty(0, dtype=weight.dtype, device=weight.device)
        return
    check_shape(prefix, n, k)
    try:''')
rep('''    wq = getattr(layer, PACKED_CODES, None)
    if wq is None:
        raise NotSupportedOnDope("这一层的 FP8 权重还没打包（装完权重的加工没跑到）：不拿原样的码去乘，那是另一个函数")''', '''    wq = getattr(layer, PACKED_CODES, None)
    if wq is None:
        raise NotSupportedOnDope("这一层的 FP8 权重还没打包（装完权重的加工没跑到）：不拿原样的码去乘，那是另一个函数")
    layout = getattr(layer, PACKED_LAYOUT, None)
    if layout is not None:
        module = native_fp8()
        mm = module.mm_fp8_w8 if layout == "w8" else module.mm_fp8_kmajor
        n = getattr(layer, PACKED_N)
        rows = x.reshape(-1, x.shape[-1])
        if not rows.is_contiguous():
            rows = rows.contiguous()
        return cast("torch.Tensor", mm(rows, wq, getattr(layer, PACKED_SCALES), n).reshape(*x.shape[:-1], n))''')
open(p, "w").write(s)
print("ok")
