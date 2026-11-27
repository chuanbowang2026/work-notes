"""打包权重的线性层与 MoE 专家：自定义算子 ``dope::packed_linear``、``dope::packed_moe``，与它们要的厂商入口。

**为什么要它**：`nn.Linear` 的权重按 `[N, K]` 行主序存，矩阵乘每个 K 迭代读一块「tile 行 × 64 列」的窗口，
在内存里是一条条 128 B 的突发、行距 `K × 2` B。板上量到这个读法 24.2 GB/s，同一条路径上连续读是 74.0 GB/s；
解码一步里矩阵乘占了设备忙时的大头，差的就是这三倍。办法是装完权重之后把权重**一次性**重排成块连续的版式，
让每个 K 迭代的窗口在内存里是一条连续段。重排一次，之后每一步都按新版式读。

**版式与 kernel 不在这里**：打包函数、算打包权重的 mm/addmm、以及「哪些层值得打包」的判据，都是 FlagGems
一侧的事（mm 线），接口写死在设计稿的第 11 节::

    pack_weight(w) -> Tensor          # w 是 [N, K] bf16，返回新分配的连续张量 [KB, NB, 64, 64]
    packable(n, k) -> bool            # 这一层值不值得打包
    mm_packed(bias 无, a, wp, n)      # 与 mm(a, w.t()) 逐位相同
    addmm_packed(bias, a, wp, n)      # 与 addmm(bias, a, w.t()) 逐位相同

本模块**只按这四个签名调**，不碰版式的内部；要换版式，只改 FlagGems 那两处，这里一行不动。

**MoE 的专家权重走同一套版式**：一个专家一张 `[KB, NB, 64, 64]` 表，整摞是 `[E, KB, NB, 64, 64]`，
下标公式就是上面 `pack_weight` 那一个。多一个厂商入口::

    moe_packed(x, w13p, w2p, topk_weights, topk_ids, w13_bias, w2_bias, n13, n2)   # 一层 MoE 的专家部分

它是四个之外的**增量**：只有 ``dope::packed_moe`` 要它，``dope::packed_linear`` 照旧只要那四个
（见 :func:`require_moe_vendor`）。装载那一侧的入口是 :func:`pack_experts_`——**原地**逐专家打包，设备上一个
字节的新内存也不要：整摞实化一份要两倍峰值，Qwen3-30B-A3B 一层 w13 就是 768 MiB，两芯粒放下它之后每芯粒
只剩约 0.7 GiB，放不下。

**为什么是自定义算子，不是在层上挂一个闭包**：`torch.compile` 与图捕获都要看见一个**不透明**的算子——闭包
进不了 Dynamo 的图，捕获也录不到它。算子登记了 fake 实现，所以 Dynamo 追得到它、Inductor 原样调它。
`K` 不进签名：取 `x.shape[-1]`；`n` 要（`wp` 里看不出真实的 N，只看得出补零之后的上界）。

**两条实现**：

- PrivateUse1（dope 设备）：调厂商入口。入口不在就抛 :class:`PackedKernelMissing` 点名说缺什么，**不换一条
  慢路**——权重已经按打包版式摆了，换路只是把它拆回去再按老版式算，一步也省不下来，还看不出来。
- 其余设备（CPU）：参照桩。它是「逐位同不打包的结果」这条判据的参照，也是厂商 kernel 到之前接线用例跑的
  那一条。桩按第 11.1 节的地址公式实现——桩的 `pack` 与桩的 `mm` 必须是同一套版式，所以四个入口要么全取
  厂商的、要么全用桩的，不许混（:func:`vendor_entries` 保证这一点）。厂商入口到了之后，
  `tests/test_packed_flaggems.py` 那条守护核「厂商的 `pack_weight` 与桩逐位相同」。

**打包在主机上做**（第 11.1 节：首版 `pack_weight(w.cpu()).to(设备)`）：不依赖 dope 设备上 `zeros`、切片赋值、
`permute`、`contiguous` 的覆盖，路径确定、可逐位核对。不在 `weight_loader` 里打包：TP 切分与合并的 qkv、
gate_up 是分片装进来的，装完才看得到整层。

**不经 ``torch_dope.registry``**：那一处单一登记处管的是 aten 的重载在 PrivateUse1 上的内核（规则 7：不许
覆盖）。这里是我们自己命名空间里的新算子，有自己的 schema，登记的是它的各设备实现，不存在覆盖谁的问题。

**只管前向**：没有登记自动求导公式，推理用（vLLM 在 `inference_mode` 里跑）。
"""

import importlib
import importlib.util
import math

import torch

from torch_dope import _counters, native_linear, native_moe

#: 厂商那四个入口的名字（设计稿第 11 节）。
ENTRY_NAMES = ("pack_weight", "packable", "mm_packed", "addmm_packed")

#: 按序找：四个入口齐全的第一个模块就是厂商实现。``flag_gems`` 是升格之后的落点，
#: ``_dope.ops.mm`` 是 mm 线正式入口所在的厂商模块，``_dope.ops.mm_variants`` 是 A/B 期间的原型模块。
#: 升格完就只剩第一条。
VENDOR_MODULES = ("flag_gems", "_dope.ops.mm", "_dope.ops.mm_variants")

#: 厂商那个分组 GEMM 入口的名字：读打包的专家权重，一次算完一层 MoE 的专家部分（``dope::packed_moe`` 调它）。
MOE_ENTRY = "moe_packed"

#: 专家那条路要的入口：线性层那四个（版式同一套，打包用 ``pack_weight``）加上 :data:`MOE_ENTRY`。
MOE_ENTRY_NAMES = (*ENTRY_NAMES, MOE_ENTRY)

#: 计数器：每调一次打包线性层加一。
COUNTER = f"{_counters.NATIVE_PREFIX}dope::packed_linear"

#: 计数器：每调一次打包的 MoE 专家计算加一。
MOE_COUNTER = f"{_counters.NATIVE_PREFIX}dope::packed_moe"

#: 参照桩的块单位与面板宽度（只有桩用；厂商入口自己定自己的，本模块不看）。
_BLOCK = 64
_PANEL_N = 512


class PackedKernelMissing(RuntimeError):
    """设备上要算打包的线性层，FlagGems 里却没有认得这个版式的入口。"""


def _import_vendor(name: str):
    if name.split(".", 1)[0] == "flag_gems":
        if importlib.util.find_spec("flag_gems") is None:
            raise ImportError("没装 FlagGems")
        from torch_dope import _options

        _options.default_flaggems_vendor()  # 只补不覆盖，只影响 FlagGems 自己的探测
    return importlib.import_module(name)


def vendor_entries(names: tuple[str, ...] = ENTRY_NAMES) -> dict | None:
    """``names`` 里的入口都齐的第一个厂商模块的 ``{名字: 函数}``；一个都没找齐就是 ``None``。

    **要么全取厂商的、要么全用桩的**：打包的和算打包的必须出自同一套版式，混了就是读错权重，
    而且错得没有任何声响（结果只是不对，不会报错）。取哪一套由**设备**定（见 :func:`pack_weight` 与
    :func:`_packed_linear_dope`），不由「这会儿找不找得到」定——找得到找不到会随 import 的时机变，
    那就可能前半句用桩打包、后半句用厂商 kernel 算。

    ``names`` 缺省是线性层那四个。专家那一套多要一个 :data:`MOE_ENTRY`（见 :data:`MOE_ENTRY_NAMES`）：
    它是四个之外的**增量**，所以只有专家那条路要求它，线性层那条照旧——不然 FlagGems 补上分组 GEMM 之前，
    连已经在板上跑着的 ``dope::packed_linear`` 都会判成「厂商入口不齐」。
    """
    for name in VENDOR_MODULES:
        try:
            module = _import_vendor(name)
        except ImportError:
            continue
        found = {entry: getattr(module, entry, None) for entry in names}
        if all(callable(fn) for fn in found.values()):
            return found
    return None


# ───────────────────────── 块面板版式：bf16 权重的打包只经这一处 ─────────────────────────


def panel_shape(n: int, k: int) -> tuple[int, int, int, int]:
    """块面板版式的形状 `[KB, NB, 64, 64]`：`KB = ⌈K / 64⌉`，`NB = ⌈N / 512⌉ · 8`（N 补到 512 的倍数）。"""
    return (-(-k // _BLOCK), -(-n // _PANEL_N) * (_PANEL_N // _BLOCK), _BLOCK, _BLOCK)


def pack_panels(w: torch.Tensor) -> torch.Tensor:
    """版式本身，与元素类型无关：`[N, K]` ⇒ 连续的 :func:`panel_shape`，补的元素是零的位型。

    元素 `(n, k)` 落在 `[k // 64, n // 64, n % 64, k % 64]`，即展平后的
    `(((k // 64) · NB + n // 64) · 64 + n % 64) · 64 + k % 64`。bf16 权重的打包只经这一处；FP8 码另有自己的
    次序（:func:`pack_native`），两者不再共用。
    """
    n, k = w.shape
    kb, nb, _, _ = panel_shape(n, k)
    flat = torch.zeros((kb * _BLOCK, nb * _BLOCK), dtype=w.dtype, device=w.device)  # [K_pad, N_pad]
    flat[:k, :n] = w.t()
    return flat.reshape(kb, _BLOCK, nb, _BLOCK).permute(0, 2, 3, 1).contiguous()


def unpack_panels(wp: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """:func:`pack_panels` 的逆：连续的 `[N, K]`，丢掉补的元素（形状不核，调用方先核）。

    返回连续的（不是转置的视图）：参照要与「没打包的那张权重」走同一条 `F.linear`，视图会让它换一条
    累加次序不同的 BLAS 路，K 长了结果就不逐位相同了。
    """
    kb, nb = wp.shape[0], wp.shape[1]
    flat = wp.permute(0, 3, 1, 2).reshape(kb * _BLOCK, nb * _BLOCK)  # [K_pad, N_pad]
    return flat[:k, :n].t().contiguous()


# ───────────────────────── 原生块序：只给 FP8 码用（bf16 权重照旧走块面板） ─────────────────────────

_LANES = 16  # 原生块序：16 列一组、一组里每 16 个 k 一块


def native_shape(n: int, k: int) -> tuple[int, int, int, int, int]:
    """原生块序的形状 `[K/64, N/16, 4, 16, 16]`（N 是 16 的倍数、K 是 64 的倍数，不补）。"""
    return (k // _BLOCK, n // _LANES, _BLOCK // _LANES, _LANES, _LANES)


def pack_native(w: torch.Tensor) -> torch.Tensor:
    """矩阵单元自己的次序，与元素类型无关：`[N, K]` ⇒ 连续的 :func:`native_shape`。

    元素 `(n, k)` 落在 `[k // 64, n // 16, (k % 64) // 16, n % 16, k % 16]`，即展平后的
    `((k // 64) · (N / 16) + n // 16) · 1024 + ((k % 64) // 16) · 256 + (n % 16) · 16 + k % 16`：
    每 64 个 k 是 N/16 组首尾相接，一组是四块 `[16 n][16 k]`（k 连续），正是矩阵单元放右操作数的次序。
    FP8 码走这一种（kernel 按四维窗口读、不用在设备上
    再排一遍），bf16 权重仍走 :func:`pack_panels`。
    """
    n, k = w.shape
    if n % _LANES or k % _BLOCK:
        raise ValueError(f"原生块序要 N 是 {_LANES} 的倍数、K 是 {_BLOCK} 的倍数，给的是 N={n}、K={k}")
    return (
        w.reshape(n // _LANES, _LANES, k // _BLOCK, _BLOCK // _LANES, _LANES)
        .permute(2, 0, 3, 1, 4)
        .contiguous()
    )


def unpack_native(wp: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """:func:`pack_native` 的逆：连续的 `[N, K]`（形状不核，调用方先核）。"""
    return wp.permute(1, 3, 0, 2, 4).reshape(n, k).contiguous()


# ───────────────────────── 参照桩：厂商入口到之前顶着（第 11.1 节的地址公式） ─────────────────────────


def reference_packable(n: int, k: int) -> bool:
    """判据：N 是 64 的倍数且至少一个面板宽（512），K 是 64 的倍数（第 11.1 节，N 的整面板条件已放宽）。

    N 不是 512 的倍数的（八芯粒张量并行下 Qwen3-8B 每颗 768 列的 qkv），面板补零到 512 的整数倍，只多占内存：
    矩阵乘按真宽 N 读写，补出来的列不进结果。不足一个面板的（MoE 的路由门，128、256 个输出）照旧不打包。
    与 FlagGems `packable` 同一条规则，两边由 `tests/test_packed_flaggems.py` 的守护用例核一致。
    """
    return n >= _PANEL_N and n % _BLOCK == 0 and k > 0 and k % _BLOCK == 0


def reference_pack(w: torch.Tensor) -> torch.Tensor:
    """参照桩的 ``pack_weight``：`[N, K]` bf16 ⇒ 连续的 `[KB, NB, 64, 64]`，补的元素是正零。"""
    if w.dtype != torch.bfloat16:
        raise TypeError(f"打包的权重要 bfloat16，给的是 {w.dtype}")
    if w.dim() != 2:
        raise ValueError(f"打包的是二维权重 [N, K]，给的是 {tuple(w.shape)}")
    return pack_panels(w)


def reference_unpack(wp: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """参照桩的逆：`[KB, NB, 64, 64]` ⇒ 连续的 `[N, K]`，丢掉补的元素。"""
    _check_reference_packed(wp, n, k)
    return unpack_panels(wp, n, k)


def _check_reference_packed(wp: torch.Tensor, n: int, k: int) -> None:
    want = panel_shape(n, k)
    if wp.dim() != 4 or tuple(wp.shape) != want:
        raise ValueError(f"打包的权重形状要是 {want}（N={n}、K={k}），给的是 {tuple(wp.shape)}")
    if not wp.is_contiguous() or wp.storage_offset() != 0:
        raise ValueError("打包的权重要连续、不许是切片或视图：kernel 按一条连续段读它")


def reference_mm_packed(a: torch.Tensor, wp: torch.Tensor, n: int) -> torch.Tensor:
    return torch.nn.functional.linear(a, reference_unpack(wp, n, a.shape[-1]), None)


def reference_addmm_packed(bias: torch.Tensor, a: torch.Tensor, wp: torch.Tensor, n: int) -> torch.Tensor:
    return torch.nn.functional.linear(a, reference_unpack(wp, n, a.shape[-1]), bias)


# ───────────────────────── 专家权重：一个专家一张表 ─────────────────────────


def expert_shape(n: int, k: int) -> tuple[int, int, int, int]:
    """一个专家那张表的形状 `[KB, NB, 64, 64]`（下标公式与稠密 mm 同一个，见 :func:`reference_pack`）。"""
    return panel_shape(n, k)


def _check_expert_tables(wp: torch.Tensor, n: int, k: int) -> int:
    """核 `[E, KB, NB, 64, 64]` 的那一摞表，返回专家数。"""
    want = expert_shape(n, k)
    if wp.dim() != 5 or tuple(wp.shape[1:]) != want:
        raise ValueError(f"打包的专家权重形状要是 [E, *{want}]（N={n}、K={k}），给的是 {tuple(wp.shape)}")
    if not wp.is_contiguous() or wp.storage_offset() != 0:
        raise ValueError("打包的专家权重要连续、不许是切片或视图：kernel 按专家号算基址、按一条连续段读它")
    return int(wp.shape[0])


def reference_unpack_expert(wp: torch.Tensor, expert: int, n: int, k: int) -> torch.Tensor:
    """那一摞表里第 ``expert`` 张，还原成连续的 `[N, K]`（丢掉补的元素）。"""
    experts = _check_expert_tables(wp, n, k)
    if not 0 <= expert < experts:
        raise ValueError(f"专家号要在 [0, {experts}) 里，给的是 {expert}")
    kb, nb = int(wp.shape[1]), int(wp.shape[2])
    one = wp[expert]
    flat = one.permute(0, 3, 1, 2).reshape(kb * _BLOCK, nb * _BLOCK)  # [K_pad, N_pad]
    return flat[:k, :n].t().contiguous()


def unpack_experts(wp: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """那一摞表整个还原成 `[E, N, K]`：**逐元素可还原**这条判据用它核，也只该用在核对上。

    它把整摞权重再实化一份（Qwen3-30B-A3B 一层 w13 就是 768 MiB），所以装载那条路不走它——
    装载是 :func:`pack_experts_`，原地打包、峰值只一个专家。
    """
    experts = _check_expert_tables(wp, n, k)
    return torch.stack([reference_unpack_expert(wp, expert, n, k) for expert in range(experts)])


def pack_experts_(w: torch.Tensor) -> torch.Tensor:
    """把 `[E, N, K]` 的专家权重**原地**打包，返回同一块存储上的 `[E, KB, NB, 64, 64]` 视图。

    **为什么要原地**：两芯粒放下 Qwen3-30B-A3B 之后每芯粒只剩约 0.7 GiB，而一层 w13 就是
    `128 × 1536 × 2048` bf16 = 768 MiB。:func:`pack_weight` 那条路是「先建打包后的新张量、再换下原权重」，
    峰值两倍，放不下。这里一个专家一个专家地做：下行到主机、在主机上重排、再拷回**原来那块**设备内存。
    设备上一个字节的新内存也不要，主机上的临时量是一个专家（w13 约 6 MiB）。

    **原地成立的前提**是打包前后字节数相同，也就是补零的元素一个也没有：`N` 是 512 的倍数、`K` 是 64 的倍数
    （Qwen3-30B-A3B 的 N = 1536 与 2048、K = 2048 与 768 都满足）。
    ``packable(n, k)`` 现在收 N 是 64 的倍数的，补零的那些过得了它、放不进原地，
    所以这里另核 `N` 是 512 的倍数。不满足就抛，不悄悄改走「先建新的」那条路把峰值翻倍。

    打包用哪一套入口按 ``w`` 的**设备**定（同 :func:`pack_weight`），所以打它的和之后算它的必然是同一套版式。
    """
    if w.dim() != 3:
        raise ValueError(f"专家权重是三维 [E, N, K]，给的是 {tuple(w.shape)}")
    if w.dtype != torch.bfloat16:
        raise TypeError(f"打包的专家权重要 bfloat16，给的是 {w.dtype}")
    if w.is_meta:
        raise ValueError("meta 上的专家权重打不了包：装完权重再打")
    if not w.is_contiguous() or w.storage_offset() != 0:
        raise ValueError("要原地打包的专家权重要连续、不许是切片或视图：原地改的是它背后那块存储")
    experts, n, k = (int(size) for size in w.shape)
    # 判据与打包取**同一套**入口（按 ``w`` 的设备定），不走模块级的 :func:`packable`：那一个不论设备
    # 都要先去探厂商模块，主机上打包根本用不到厂商，却会把 FlagGems 的 import 拖进来——而它在没注册
    # dope 设备的进程里 import 就抛 AttributeError。
    entries = entries_for(w.device)
    if not entries["packable"](n, k) or n % _PANEL_N:
        raise ValueError(
            f"这一摞专家权重打不了包：N={n}、K={k} 要满足 packable 且 N 是 512 的倍数"
            "（原地打包要打包前后字节数相同，也就是一个补零的元素都没有）"
        )
    shape = expert_shape(n, k)
    if math.prod(shape) != n * k:
        raise ValueError(
            f"原地打包要打包前后元素数相同：N={n}、K={k} 打成 {shape}，{math.prod(shape)} ≠ {n * k}"
        )
    entry = entries["pack_weight"]
    flat = w.detach()
    for expert in range(experts):
        host = flat[expert].to(
            "cpu", copy=True
        )  # copy=True：主机上跑时 `to("cpu")` 会原样交回，拷回去就成了自己盖自己
        table = entry(host)
        if tuple(table.shape) != shape:
            raise ValueError(
                f"打包入口交回的形状是 {tuple(table.shape)}，这一摞要的是 {shape}：版式对不上，原地放不下"
            )
        flat[expert].view(shape).copy_(table)
    return flat.view(experts, *shape)


def reference_moe_packed(
    x: torch.Tensor,
    w13p: torch.Tensor,
    w2p: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13_bias: torch.Tensor | None,
    w2_bias: torch.Tensor | None,
    n13: int,
    n2: int,
) -> torch.Tensor:
    """参照桩的 ``moe_packed``：一层 MoE 的专家部分，读打包的专家权重，交回 `[T, n2]`。

    算法与 vLLM 自己的 torch 参照同一种（v0.32.0 ``tests/kernels/utils.py`` 的 ``torch_experts``，
    未量化、带门的 SiLU）：专家号升序，每个专家把落到它头上的那几行一起算
    （`gate_up` → `silu(gate) × up` → `down`，出 bf16），再按每个 token 的 k 条路由**升序**在 f32 里
    乘路由权重累加，最后一次舍成 bf16。

    这是 dope 以外的设备上跑的那一条，也是「打包的和不打包的算出同一个数」这条判据的参照。
    """
    tokens, k = (int(size) for size in topk_ids.shape)
    hidden = int(x.shape[-1])
    inter = n13 // 2
    experts = _check_expert_tables(w13p, n13, hidden)
    _check_expert_tables(w2p, n2, inter)
    ids = topk_ids.to(torch.int64)
    bad = ((ids < 0) | (ids >= experts)).nonzero()
    if bad.numel():
        first = bad[0].tolist()
        raise ValueError(
            f"专家号要在 [0, {experts}) 里：第 {first[0]} 个 token 的第 {first[1]} 条是 "
            f"{int(ids[first[0], first[1]])}"
        )
    weights = topk_weights.float()
    # 每条路由先各自出一份 bf16，记下它在哪；加法单独一轮，按**每个 token 的 k 条升序**：f32 的加法不满足
    # 结合律，照着逐专家那条的次序来，两条路才是同一个算法。（最后舍成 bf16 把 f32 末位的差几乎都抹平了，
    # 所以换个次序通常也看不出来——这里按次序写是为了算法对得上，不是靠用例盯着。）
    done: dict[tuple[int, int], torch.Tensor] = {}
    for expert in sorted({int(value) for value in ids.reshape(-1).tolist()}):
        rows, slots = (ids == expert).nonzero(as_tuple=True)  # 行主序：(token, 第几条) 升序
        picked = x.index_select(0, rows)
        hidden_out = torch.nn.functional.linear(picked, reference_unpack_expert(w13p, expert, n13, hidden))
        if w13_bias is not None:
            hidden_out = hidden_out + w13_bias[expert]
        gated = torch.nn.functional.silu(hidden_out[..., :inter]) * hidden_out[..., inter:]
        out = torch.nn.functional.linear(gated, reference_unpack_expert(w2p, expert, n2, inter))
        if w2_bias is not None:
            out = out + w2_bias[expert]
        for index, (row, slot) in enumerate(zip(rows.tolist(), slots.tolist(), strict=True)):
            done[(row, slot)] = out[index].float()
    total = torch.zeros((tokens, n2), dtype=torch.float32, device=x.device)
    for row in range(tokens):
        for slot in range(k):
            total[row] += done[(row, slot)] * weights[row, slot]
    return total.to(x.dtype)


REFERENCE = {
    "pack_weight": reference_pack,
    "packable": reference_packable,
    "mm_packed": reference_mm_packed,
    "addmm_packed": reference_addmm_packed,
    MOE_ENTRY: reference_moe_packed,
}


# ───────────────────────── 装载时：打包 ─────────────────────────


def packable(n: int, k: int) -> bool:
    """这一层值不值得打包：问厂商的 `packable`，没有就问参照桩（两边的规则由守护用例核着一致）。"""
    entries = vendor_entries() or REFERENCE
    return bool(entries["packable"](n, k))


def entries_for(device: torch.device) -> dict:
    """算 ``device`` 上的打包线性层该用哪一套入口。

    **主机（CPU）上只认参照桩**：厂商 kernel 发到 dope 上，CPU 上调不动它。**别处只认厂商的**：
    那里要的是真 kernel，没有就抛，不拿参照桩顶（顶了就是把打包白做一遍，还看不出来）。
    这样「谁打的包、谁来算」只由设备定，不会前半句桩、后半句厂商。
    """
    return REFERENCE if device.type == "cpu" else require_vendor()


def require_vendor() -> dict:
    """厂商的四个入口，缺就抛 :class:`PackedKernelMissing`。"""
    entries = vendor_entries()
    if entries is None:
        raise PackedKernelMissing(
            "dope 设备上要算打包的线性层，FlagGems 里却找不到齐全的打包入口"
            f"（{'、'.join(ENTRY_NAMES)}，找过 {'、'.join(VENDOR_MODULES)}）。"
            "权重已经按打包版式摆了，没有别的路可以算它——要么装上带这些入口的 FlagGems，"
            "要么把预打包的开关关掉"
        )
    return entries


def moe_entries_for(device: torch.device) -> dict:
    """算 ``device`` 上打包的 MoE 专家计算该用哪一套入口（规矩同 :func:`entries_for`）。"""
    return REFERENCE if device.type == "cpu" else require_moe_vendor()


def require_moe_vendor() -> dict:
    """厂商的专家那一套入口，缺就抛 :class:`PackedKernelMissing`。

    专家权重的**打包**只要线性层那四个（:func:`entries_for`，版式同一套）；要 :data:`MOE_ENTRY` 的只有**算**。
    分开问是有意的：分组 GEMM 还没到的时候，权重照样打得了包、装载那条路量得出峰值，
    差的只是最后那一步，而它缺的时候这里抛得明明白白。
    """
    entries = vendor_entries(MOE_ENTRY_NAMES)
    if entries is None:
        raise PackedKernelMissing(
            "dope 设备上要算打包的 MoE 专家，FlagGems 里却找不到齐全的入口"
            f"（{'、'.join(MOE_ENTRY_NAMES)}，找过 {'、'.join(VENDOR_MODULES)}）。"
            "专家权重已经按打包版式摆了，没有别的路可以算它——要么装上带这些入口的 FlagGems，"
            "要么把 MoE 的开关换回逐专家那一档"
        )
    return entries


def pack_weight(w: torch.Tensor) -> torch.Tensor:
    """把 `[N, K]` 的权重打包，返回与 ``w`` 同设备的打包权重。

    重排本身在主机上做（第 11.1 节的首版约定）：下行、重排、再拷回。打包用哪一套入口按**目标设备**定，
    与之后算它的那一套必然是同一套。
    """
    return entries_for(w.device)["pack_weight"](w.detach().to("cpu")).to(w.device)


# ───────────────────────── 算子：dope::packed_linear ─────────────────────────


@torch.library.custom_op("dope::packed_linear", mutates_args=())
def packed_linear(x: torch.Tensor, wp: torch.Tensor, bias: torch.Tensor | None, n: int) -> torch.Tensor:
    """``x @ w.t() + bias``，``wp`` 是 :func:`pack_weight` 打出来的权重，``w`` 是打包前的 `[n, K]`。

    这是 dope 以外的设备上跑的那一条：参照桩。设备上那一条在 :func:`_packed_linear_dope`。
    """
    return _call(REFERENCE, x, wp, bias, n)


@packed_linear.register_fake
def _packed_linear_fake(x, wp, bias, n):
    return x.new_empty((*x.shape[:-1], n))


def _call(
    entries: dict,
    x: torch.Tensor,
    wp: torch.Tensor,
    bias: torch.Tensor | None,
    n: int,
    *,
    native: bool = False,
):
    """摊成二维、调入口、把前面几维装回去（第 11.3 节）。

    ``native``：设备那条路先问提供者表（:mod:`torch_dope.native_linear`），表里是原生件就发 dopekern 的
    kernel，不收的形状落回入口，调用序列与现行一致。
    """
    rows = x.reshape(-1, x.shape[-1])
    if native:
        out = native_linear.mm(entries, rows, wp, bias, n)
    elif bias is None:
        out = entries["mm_packed"](rows, wp, n)
    else:
        out = entries["addmm_packed"](bias, rows, wp, n)
    return out.reshape((*x.shape[:-1], n))


def mm(
    rows: torch.Tensor, wp: torch.Tensor, n: int, *, out: torch.Tensor | None = None, one_launch: bool = False
) -> torch.Tensor:
    """设备上的打包矩阵乘，签名与语义同厂商入口 ``mm_packed(rows, wp, n, out=)``。

    表里是原生件就发 dopekern 的 kernel，别的走 FlagGems。``dope::packed_linear`` 之外的调用方
    （vllm-dope 张量并行切开的层，写进整宽结果的列切片或每颗芯粒一段）从这里进，与
    ``_packed_linear_dope`` 同一套查表与回退。``rows`` 是二维 ``[行数, K]``；``out`` 可以是更宽结果的
    列切片（原生件按它的行距写）。``one_launch=True``：这一次调用恰好一次发射（成组发射里用：
    带尾的预填整段走 FlagGems）。
    """
    return native_linear.mm(require_vendor(), rows, wp, None, n, out=out, one_launch=one_launch)


def mm_kernel(rows: int, k: int, n: int, *, one_launch: bool = True) -> str | None:
    """:func:`mm` 对 ``rows`` 行、输入宽 ``k``、输出宽 ``n`` 会发的原生件名（走 FlagGems 回 ``None``）。"""
    return native_linear.mm_kernel(rows, k, n, one_launch=one_launch)


def _packed_linear_dope(x: torch.Tensor, wp: torch.Tensor, bias: torch.Tensor | None, n: int):
    # 先取入口再计数：入口不在是「这一步根本算不了」，不该记成算过一次。
    entries = require_vendor()
    _counters.count(COUNTER)
    return _call(entries, x, wp, bias, n, native=True)


# ``privateuseone`` 在改名之前也认得（改名之后同样认），所以本模块的 import 不依赖注册序列走到哪一步。
torch.library.register_kernel("dope::packed_linear", "privateuseone", _packed_linear_dope)


# ───────────────────────── 算子：dope::packed_moe ─────────────────────────


@torch.library.custom_op("dope::packed_moe", mutates_args=())
def packed_moe(
    x: torch.Tensor,
    w13p: torch.Tensor,
    w2p: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13_bias: torch.Tensor | None,
    w2_bias: torch.Tensor | None,
    n13: int,
    n2: int,
) -> torch.Tensor:
    """一层 MoE 的专家部分，读 :func:`pack_experts_` 打出来的专家权重，交回 `[T, n2]`（``x`` 的 dtype）。

    一次算完整段：按路由取 `gate_up`、`silu(gate) × up`、`down`，再乘路由权重、按每个 token 的 k 条求和。
    中间那个 `[T·k, I]` 是算子内部的事，外面看不到——厂商那一侧正是要把激活并进 `gate_up` 的收尾、
    把加权求和并进 `down` 的收尾，每层两个矩阵乘各发一个作业。

    - ``x``：`[T, H]`，bf16（MoE runner 交下来就是二维的）；
    - ``w13p``：`[E, KB, NB, 64, 64]`，打包前是 `[E, n13, H]`（``n13 = 2I``，gate 在前、up 在后）；
    - ``w2p``：`[E, KB, NB, 64, 64]`，打包前是 `[E, n2, I]`（``n2 = H``）；
    - ``topk_weights``：`[T, k]` f32；``topk_ids``：`[T, k]` int32，取值在 `[0, E)`；
    - ``w13_bias``：`[E, n13]` 或空；``w2_bias``：`[E, n2]` 或空；
    - ``n13``、``n2``：打包前的 N。两个都要给：`wp` 里只看得出补零之后的上界
      （同 :func:`packed_linear` 的 ``n``）。`K` 不在签名里——`gate_up` 的是 ``x.shape[-1]``，
      `down` 的是 ``n13 // 2``。

    激活定死是带门的 SiLU（Qwen3-MoE、Mixtral、DeepSeek 这一批）；别的（gpt-oss 的 swigluoai 要 clamp
    与 sigmoid）由调用方在构造时就拒，不走到这里。

    这是 dope 以外的设备上跑的那一条：参照桩。设备上那一条在 :func:`_packed_moe_dope`。
    """
    return reference_moe_packed(x, w13p, w2p, topk_weights, topk_ids, w13_bias, w2_bias, n13, n2)


@packed_moe.register_fake
def _packed_moe_fake(x, w13p, w2p, topk_weights, topk_ids, w13_bias, w2_bias, n13, n2):
    return x.new_empty((x.shape[0], n2))


def _packed_moe_dope(
    x: torch.Tensor,
    w13p: torch.Tensor,
    w2p: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13_bias: torch.Tensor | None,
    w2_bias: torch.Tensor | None,
    n13: int,
    n2: int,
):
    # 先取入口再计数：入口不在是「这一步根本算不了」，不该记成算过一次。
    entries = require_moe_vendor()
    _counters.count(MOE_COUNTER)
    # 表里是原生的先发 dopekern 的两件（与 moe_packed 逐元素同序、逐字节相同），不走就照旧调 FlagGems
    out = native_moe.experts(x, w13p, w2p, topk_weights, topk_ids, w13_bias, w2_bias, n13, n2)
    if out is not None:
        return out
    return entries[MOE_ENTRY](x, w13p, w2p, topk_weights, topk_ids, w13_bias, w2_bias, n13, n2)


torch.library.register_kernel("dope::packed_moe", "privateuseone", _packed_moe_dope)
