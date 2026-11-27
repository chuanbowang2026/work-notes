"""integ2：W8A8（w8）层另打一份 kmj，预填件那几档行数走 kmj（w8p 预填比 kmj 慢约 20%），解码档（1/2/4/8 行）走 w8。"""
import pathlib, sys

root = pathlib.Path(sys.argv[1])


def sub(path, old, new, count=1):
    p = root / path
    s = p.read_text()
    if s.count(old) != count:
        raise SystemExit(f"{path}: 期望 {count} 处，实有 {s.count(old)}：{old[:80]!r}")
    p.write_text(s.replace(old, new))


# ── fp8_weights ──
sub("vllm_dope/fp8_weights.py",
'''#: 走原生版式的层上挂的版式名（`w8` 或 `kmj`）。
PACKED_LAYOUT = "dope_fp8_layout"
''',
'''#: 走原生版式的层上挂的版式名（`w8` 或 `kmj`）。
PACKED_LAYOUT = "dope_fp8_layout"
#: w8 的层另打的那份 kmj 码（:func:`prefill_kmj`；scale 两种版式相同、共用一份）。
PACKED_CODES_KMJ = "dope_fp8_wq_kmj"
#: w8 的层要不要另打一份 kmj、行数走预填件时用它（缺省要；`0` 不要，预填照旧 w8p）。
PREFILL_KMJ_ENV = "VLLM_DOPE_FP8_PREFILL_KMJ"


def prefill_kmj() -> bool:
    """W8A8（w8）的层另打一份 W8A16（kmj）的码，行数不是解码件那几档（`native_fp8.DECODE_ROWS`：1、2、4、8）时走 kmj 的预填件：
    w8 的预填件（`linear_w8p`，列块在外、每个列块现场量化一遍激活）多行时比 kmj 的慢约 20%，解码档 w8 快 1.5～2.6 倍。
    每颗多一份码（397B TP16 约 0.5 GB），scale 共用。不切的层（:func:`pack_layer`）与切开的层（`tensor_parallel._pack_host_fp8`）同一个判法，
    所以单芯粒与 TP16 仍逐位相同。"""
    import os

    return os.environ.get(PREFILL_KMJ_ENV, "1") != "0"


def kmj_for_prefill(k: int, widths: Any) -> bool:
    """layout 是 w8 的这一层要不要另打 kmj（开关开着、库里这个 K、这几种宽的 kmj 件都齐）。"""
    if not prefill_kmj():
        return False
    module = native_fp8()
    return module is not None and all(module.kmajor_ready(int(n), int(k), "kmj") is None for n in widths)
''')

sub("vllm_dope/fp8_weights.py",
'''        setattr(layer, PACKED_CODES, wq.to(weight.device))
        setattr(layer, PACKED_SCALES, ws.to(weight.device))
''',
'''        setattr(layer, PACKED_CODES, wq.to(weight.device))
        setattr(layer, PACKED_SCALES, ws.to(weight.device))
        if layout == "w8" and kmj_for_prefill(k, [n]):
            kq, _ks = module.pack_fp8_kmajor(weight.data.to("cpu"), scale.data.to("cpu"))
            setattr(layer, PACKED_CODES_KMJ, kq.to(weight.device))
''')

sub("vllm_dope/fp8_weights.py",
'''        n = getattr(layer, PACKED_N)
        rows = x.reshape(-1, x.shape[-1])
        if not rows.is_contiguous():
            rows = rows.contiguous()
''',
'''        n = getattr(layer, PACKED_N)
        rows = x.reshape(-1, x.shape[-1])
        if not rows.is_contiguous():
            rows = rows.contiguous()
        kq = getattr(layer, PACKED_CODES_KMJ, None)
        if layout == "w8" and kq is not None and int(rows.shape[0]) not in module.DECODE_ROWS:
            mm, wq = module.mm_fp8_kmajor, kq  # 预填件那几档走 kmj（:func:`prefill_kmj`）
''')

# ── tensor_parallel ──
tp = "vllm_dope/tensor_parallel.py"
sub(tp,
'''    kind: str = "bf16"
    group: int = 0
    parts: dict[str, TpPart] = field(default_factory=dict)

    def view(self, chip: int) -> Any:''',
'''    kind: str = "bf16"
    group: int = 0
    parts: dict[str, TpPart] = field(default_factory=dict)
    #: W8A8（`fp8w`）的块另打的那份 kmj 码（`fp8k` 的块，scale 共用 `parts`）：行数走预填件时用它（`fp8_weights.prefill_kmj`）
    prefill: TpBlock | None = None

    def view(self, chip: int) -> Any:''')

sub(tp,
'''        mm_fp8k = _mm_fp8k() if block.kind == "fp8k" else _mm_fp8w()

        def launch_fp8k(rows: Any, chip: int, out: Any) -> None:
            # 预填件要 x 补到整块的行：`split_linear` 在成对发射之外补好了（`_FP8_PADDED`），这里取补好的那份（真行数看 out）
            padded = _FP8_PADDED.get()
            source = padded[1] if padded is not None and padded[0] is rows else rows
            mm_fp8k(source, block.view(chip), block.part("scales", chip), block.n[chip], out=out)
''',
'''        mm_fp8k = _mm_fp8k() if block.kind == "fp8k" else _mm_fp8w()
        alt = block.prefill if block.kind == "fp8w" else None
        mm_alt = _mm_fp8k() if alt is not None else None
        decode_rows = tuple(_native_fp8().DECODE_ROWS) if alt is not None else ()

        def launch_fp8k(rows: Any, chip: int, out: Any) -> None:
            # 预填件要 x 补到整块的行：`split_linear` 在成对发射之外补好了（`_FP8_PADDED`），这里取补好的那份（真行数看 out）
            padded = _FP8_PADDED.get()
            source = padded[1] if padded is not None and padded[0] is rows else rows
            if alt is not None and int(out.shape[0]) not in decode_rows:  # 预填件那几档走另打的 kmj（`fp8_weights.prefill_kmj`）
                mm_alt(source, alt.view(chip), block.part("scales", chip), block.n[chip], out=out)
                return
            mm_fp8k(source, block.view(chip), block.part("scales", chip), block.n[chip], out=out)
''')

sub(tp,
'''    if kmajor is not None and layout is not None:
        shared = shared_expert_cut(layer, host, codes, scales, layout=layout, pack=pack)
''',
'''    widths = [n for _name, per_chip in cuts for _start, _count, n, _col0 in per_chip if n]
    if kmajor is not None and layout == "w8" and fp8_weights.kmj_for_prefill(k, widths):
        # 另打一份 kmj 的码（scale 两种版式相同、共用），行数走预填件时用它（`fp8_weights.prefill_kmj`）
        for (name, per_chip), out_block in zip(cuts, blocks_out, strict=True):
            kmj_pieces = [
                kmajor.pack_fp8_kmajor(*fp8_chip_rows(codes, scales, start=start * 64, n=n))[0].view(torch.uint8)
                if n
                else torch.empty((k, 0), dtype=torch.uint8)
                for start, _count, n, _col0 in per_chip
            ]
            kmj_part = _mirror(kmj_pieces, device_type=host.device_type)
            out_block.prefill = TpBlock(
                name=name,
                buffer=kmj_part.buffer.view(weight.dtype),
                shapes=kmj_part.shapes,
                n=out_block.n,
                col0=out_block.col0,
                kind="fp8k",
                parts=out_block.parts,
            )
    if kmajor is not None and layout is not None:
        shared = shared_expert_cut(layer, host, codes, scales, layout=layout, pack=pack)
''')
print("patched")
