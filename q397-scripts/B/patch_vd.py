p = "vllm_dope/tensor_parallel.py"
s = open(p).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old[:80], s.count(old))
    s = s.replace(old, new)


rep('''#: 量化的块前向要的出 kernel 入口（取入口的函数名在本模块里，测试换它）：块的种类 → （入口名，取入口的函数名）。
_QUANT_ENTRIES = {"w4": ("mm_w4", "_mm_w4"), "fp8": ("mm_fp8", "_mm_fp8")}''',
'''def _mm_fp8k() -> Callable[..., Any]:
    """k 主序的 FP8 块的矩阵乘 `mm_fp8_kmajor(a, wq, ws, n, out=…)`（torch-dope `native_fp8`，dopekern 的 `linear_f8k*` 件；与 FlagGems `mm_fp8` 逐位相同）。"""
    import importlib

    entry: Callable[..., Any] = importlib.import_module("torch_dope.native_fp8").mm_fp8_kmajor
    return entry


#: 量化的块前向要的出 kernel 入口（取入口的函数名在本模块里，测试换它）：块的种类 → （入口名，取入口的函数名）。
#: `fp8k` 是 FP8 的 k 主序版式（`_pack_host_fp8` 在原生件齐了的层上用它）。
_QUANT_ENTRIES = {"w4": ("mm_w4", "_mm_w4"), "fp8": ("mm_fp8", "_mm_fp8"), "fp8k": ("mm_fp8_kmajor", "_mm_fp8k")}''')
rep('''        return launch_fp8
    packed = _packed_native() if native else None''', '''        return launch_fp8
    if block.kind == "fp8k":
        mm_fp8k = _mm_fp8k()

        def launch_fp8k(rows: Any, chip: int, out: Any) -> None:
            mm_fp8k(rows, block.view(chip), block.part("scales", chip), block.n[chip], out=out)

        return launch_fp8k
    packed = _packed_native() if native else None''')
rep('''    device = torch.device(host.device_type, 0)
    entries = _fp8_entries(device)
    packed: list[list[tuple[Any, Any] | None]] = []
    try:
        for _name, per_chip in cuts:
            packed.append(
                [
                    entries["pack_weight_fp8"](*fp8_chip_rows(codes, scales, start=start * 64, n=n)) if n else None
                    for start, _count, n, _col0 in per_chip
                ]
            )''', '''    device = torch.device(host.device_type, 0)
    entries = _fp8_entries(device)
    kmajor = _fp8_kmajor_for(k, [n for _name, per_chip in cuts for _start, _count, n, _col0 in per_chip if n])
    pack = kmajor.pack_fp8_kmajor if kmajor is not None else entries["pack_weight_fp8"]
    packed: list[list[tuple[Any, Any] | None]] = []
    try:
        for _name, per_chip in cuts:
            packed.append(
                [
                    pack(*fp8_chip_rows(codes, scales, start=start * 64, n=n)) if n else None
                    for start, _count, n, _col0 in per_chip
                ]
            )''')
rep('''            else torch.empty((k // 64, 0, 4, 16, 16), dtype=torch.uint8)
            for pieces in each
        ]''', '''            else torch.empty((k, 0) if kmajor is not None else (k // 64, 0, 4, 16, 16), dtype=torch.uint8)
            for pieces in each
        ]''')
i = s.index("def _pack_host_fp8(")
j = s.index('kind="fp8",', i)
s = s[:j] + 'kind="fp8k" if kmajor is not None else "fp8",' + s[j + len('kind="fp8",'):]
rep('''def _pack_host_fp8(layer: Any, host: HostLayer) -> None:''', '''#: FP8 线性层用不用 k 主序版式（dopekern 的 `linear_f8k*` 件）：缺省用（这一层的 K、各颗的 N 原生件都收时）；`0` 照旧打 FlagGems 的原生块序。
FP8_KMAJOR_ENV = "VLLM_DOPE_FP8_KMAJOR"


def _fp8_kmajor_for(k: int, widths: Sequence[int]) -> Any | None:
    """这一层（输入宽 `k`，各颗有活的芯粒的真宽 `widths`）走不走 k 主序：走回 torch-dope 的 `native_fp8` 模块，不走回 `None`。
    k 主序的码只有原生件读得了，所以在打包之前定（开关、库里这个 K 的件齐不齐、每颗的 N 收不收），不在前向时退回。"""
    import importlib
    import os

    if os.environ.get(FP8_KMAJOR_ENV, "1") == "0":
        return None
    try:
        module = importlib.import_module("torch_dope.native_fp8")
    except ImportError:
        return None
    if any(module.kmajor_ready(n, k) is not None for n in widths):
        return None
    return module


def _pack_host_fp8(layer: Any, host: HostLayer) -> None:''')
open(p, "w").write(s)
print("patched")
