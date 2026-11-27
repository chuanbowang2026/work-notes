"""E 路：路由门 mlp.gate 按芯粒切开（在 ks1-vm perfE 上跑一次）。"""
import pathlib, sys
root = pathlib.Path(sys.argv[1])
p = root / "vllm_dope/tensor_parallel.py"
s = p.read_text()


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (old[:80], s.count(old))
    s = s.replace(old, new)


# 1. 主机上建的层：路由门归 moe 族
rep('''    (re.compile(r"\\.linear_attn\\.out_proj$"), "o_proj", "gdn_out"),
)''', '''    (re.compile(r"\\.linear_attn\\.out_proj$"), "o_proj", "gdn_out"),
    # MoE 的路由门（`mlp.gate`，N = 专家数）：切了 moe 且 `router_split()` 开着时按输出列切（`router_cut`），交换 XR
    (re.compile(r"\\.mlp\\.gate$"), "moe", "router"),
)''')
rep('''    "gdn_out": "gdn 的 out_proj",
}''', '''    "gdn_out": "gdn 的 out_proj",
    "router": "moe 的路由门",
}''')
rep('''    for pattern, family, kind in _HOST_LAYERS:
        if family in split and pattern.search(prefix):
            return kind
    return None
''', '''    for pattern, family, kind in _HOST_LAYERS:
        if family in split and pattern.search(prefix):
            return kind if kind != "router" or router_split() else None
    return None


#: 路由门切不切（环境变量，缺省切；`0` 是不切、照旧每颗一份整的、复制发射）。装载（`host_layer_kind`）与 `split_model` 读同一个开关。
ROUTER_SPLIT_ENV = "VLLM_DOPE_TP_ROUTER"
#: 路由门每颗的列数取它的倍数：原生窄档与 FlagGems 的打包矩阵乘都按 64 列一块，排回行主序的 kernel 半行要至少 64 B。
ROUTER_UNIT = 64


def router_split() -> bool:
    import os

    return os.environ.get(ROUTER_SPLIT_ENV, "1") != "0"


def router_cut(experts: int, chips: int) -> tuple[int, int] | None:
    """路由门（N = 专家数）按输出列切给前几颗芯粒：回（每颗的列数，有活的颗数），切不开（专家数不是 64 的倍数、按 64 列一块只够一颗）回 `None`。
    每颗的列数是 64 的倍数里能让 `chips` 颗装下的最小的（397B：512 个专家 16 颗 ⇒ 每颗 64 列、前 8 颗有活）；有活的那几颗一样宽、从 chip0 起连续，
    所以交换之后按芯粒分块的 `[有活的颗数, T, 列数]` 排回行主序就是整行 `[T, 专家数]`。"""
    if experts <= 0 or experts % ROUTER_UNIT or chips < 2:
        return None
    cols = ROUTER_UNIT * -(-experts // (ROUTER_UNIT * chips))
    if experts % cols:
        return None
    active = experts // cols
    return (cols, active) if active >= 2 else None
''')
# 2. 切法与行数
rep('''    if kind == "lm_head":
        return [("lm_head", _unit_cuts(head_cut(dims.vocab, panel=PANEL, chips=chips), 1))]
    raise ValueError(f"不认识的种类 {kind!r}")''', '''    if kind == "lm_head":
        return [("lm_head", _unit_cuts(head_cut(dims.vocab, panel=PANEL, chips=chips), 1))]
    if kind == "router":
        cut = router_cut(dims.experts, chips)
        if cut is None:
            raise ValueError(f"路由门 {dims.experts} 个专家切不开给 {chips} 颗")
        cols, active = cut
        return [("router", _unit_cuts([cols] * active + [0] * (chips - active), 1))]
    raise ValueError(f"不认识的种类 {kind!r}")''')
rep('''        "lm_head": None,
    }[kind]''', '''        "lm_head": None,
        "router": dims.experts,
    }[kind]''')
# 3. 前向：XR 按芯粒分块写、交换、排回
rep('''    fused = _split_gate_up_silu(layer, x, rows)
    if fused is not None:
        return fused''', '''    if spec.exchange == "blocked":
        return _split_blocked_rows(layer, spec, x, rows)
    fused = _split_gate_up_silu(layer, x, rows)
    if fused is not None:
        return fused''')
rep('''def _split_halves_blocked(layer: Any, spec: TpLinear, x: Any, rows: Any) -> Any:''', '''#: 按芯粒分块交换的线性层的块名 → 它那一处交换（路由门：XR）。
_BLOCKED_SITES = {"router": "XR"}


def _split_blocked_rows(layer: Any, spec: TpLinear, x: Any, rows: Any) -> Any:
    """每颗那几列对不齐芯粒间搬运的 1 KiB、不论行数都按芯粒分块的层（路由门，`TpLinear.exchange == "blocked"`）：有活的前 A 颗（一样宽 n、从 chip0 起连续）
    chip c 的矩阵乘写 `[A, T, n]` 的第 c 块（N 大于 2 时块距补到 1 KiB，同 `_padded_chip_blocks`），没活的不发；交换（XR）之后排回行主序 `[T, A·n]`
    （`_exchange_to_rows`：一行、块紧挨着时原样看过去，别的一次排回的复制发射）。每个元素还是那颗芯粒按单芯粒的次序算的（矩阵乘逐列不跨芯粒归约），
    所以与单芯粒整宽的那一次矩阵乘逐位相同。"""
    import torch

    (block,) = getattr(layer, prepack.TP_BLOCKS)
    chips = len(block.n)
    active = sum(1 for n in block.n if n)
    n = block.n[0]
    if block.n[:active] != (n,) * active or block.col0[:active] != tuple(c * n for c in range(active)) or active * n != spec.width:
        raise RuntimeError(f"按芯粒分块的 {block.name}：每颗的列 {block.n}、起点 {block.col0} 不是前几颗一样宽、连续排开盖住 {spec.width} 列")
    count = int(rows.shape[0])
    if chips > 2:
        blocked = _padded_chip_blocks((active, count, 1, n), x)[:, :, 0, :]
    else:
        blocked = torch.empty((active, count, n), dtype=x.dtype, device=x.device)
    writes = _chip_blocks(blocked) + [[] for _ in range(chips - active)]
    k = int(rows.shape[1])
    kinds: Sequence[Hashable] | None = _block_kinds(block, count, k)
    launcher = _launcher(block, native=kinds is not None)
    if kinds is None:
        kinds = [packed_mm_kind(width, k) for width in block.n]
    _paired(writes, lambda chip: launcher(rows, chip, blocked[chip]), kinds=kinds)
    out = _exchange_to_rows(_BLOCKED_SITES.get(block.name, "XR"), blocked)
    return out.reshape(*x.shape[:-1], spec.width)


def _split_halves_blocked(layer: Any, spec: TpLinear, x: Any, rows: Any) -> Any:''')
# 4. split_model：切了 moe 时认路由门
rep('''        if tp_moe.adopt(model, chips) == 0:
            raise NotSupportedOnDope("张量并行要切 moe，模型里没认出本平台 MoE 方法的专家层")''', '''        if tp_moe.adopt(model, chips) == 0:
            raise NotSupportedOnDope("张量并行要切 moe，模型里没认出本平台 MoE 方法的专家层")
        # 路由门（`mlp.gate`）：装载时按 `router_cut` 切开了的（`host_layer_kind` 认的）在这里核块、挂前向；共享专家门（N = 1）不切
        for _name, module in model.named_modules():
            gate = getattr(module, "gate", None)
            if gate is None or getattr(module, "experts", None) is None:
                continue
            host = getattr(gate, prepack.TP_HOST, None)
            if host is not None and getattr(host, "kind", None) == "router":
                blocks += _adopt(gate, "moe 的路由门", "router", TpLinear(dims.experts, "blocked"), dims, chips)''')
p.write_text(s)

t = root / "vllm_dope/tp_rows.py"
u = t.read_text()
old = 'SITES = ("X2", "X3", "X4", "X5", "XG", "XE1", "XE2")'
assert u.count(old) == 1
u = u.replace(old, 'SITES = ("X2", "X3", "X4", "X5", "XG", "XE1", "XE2", "XR")')
u = u.replace("与切 moe 的两处（XE1 专家的 act、XE2 专家的输出，\n", "与切 moe 的三处（XE1 专家的 act、XE2 专家的输出、XR 路由门的 logits，\n", 1)
t.write_text(u)
print("patched")
