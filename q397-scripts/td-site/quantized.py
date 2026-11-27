"""FP8 权重的线性层：自定义算子 ``dope::fp8_linear``，与它要的四个厂商入口。

**是什么**：FP8 检查点（如 Qwen3-8B-FP8：线性层的权重是 E4M3FN 的码 `[N, K]`，每 128 × 128
一块共用一个 scale，存成 `weight_scale_inv` `[N/128, K/128]`）在 dope 上按 W8A16 算：权重 8 位，
激活 bf16、不量化。检查点不重新量化：打包只是置换加 scale 的复制，码与 scale 的值一个不改。

**数值合同**（kernel 照它，本模块的参照桩照它的结构）。对每个输出元素（元素之间互不相干：与 tile、
plan、同批别的行都无关）::

    acc ← +0                                               f32
    对 kb = 0, 1, …, K/128 − 1 升序：                       scale 的块
      p ← +0                                               f32，每块一条新的部分和
      对这一块的两段 k0 = 128·kb、128·kb + 64 升序：         每段 64 个 k
        p ← p 与 Σ x[m, k] · c[n, k]（k0 ≤ k < k0 + 64）求和，舍到 f32
      acc ← acc + f32(s[n // 128, kb]) · p                 乘与加各舍一次（f32）
    有偏置：acc ← f32(b[n]) + acc                           偏置在前，舍一次
    y[m, n] ← bf16(acc)                                     就近舍入

码加宽成 bf16、f32 与 scale 加宽成 f32 都是精确的。scale 乘在每块的 f32 部分和上，不先把权重解成
bf16 再乘：检查点的 scale 是 bf16、不是 2 的幂，解成 bf16 的权重每个都多一次舍入，还多一块中间结果；
乘在部分和上，权重本身不舍入，每块只多一乘一加。板上的舍入（段内的乘积在矩阵单元里按 16 个一组对齐
求和、f32 的乘加按向量单元的规则）由出 kernel 那一侧的参照逐位复现。

**参照桩不是板上的位**：它照上面的结构、用 torch 的 CPU 算术算——段内求和是连续的 f32 `[M, 64]`
乘连续的 f32 `[n, 64]` 的转置（BLAS 的累加次序），再与 `p` 相加；乘与加是 IEEE 的。它只给接线用例
与「打包 ≡ 不打包」当参照，与 ``dope::packed_linear`` 的桩同一个定位。

**版式**：码按矩阵单元自己的次序（原生块序）`[K/64, N/16, 4, 16, 16]`（元素 1 字节，
:func:`torch_dope.packed.pack_native`；bf16 权重仍是块面板）；scale 按列展开成 `[K/128, N]`，
`ws[kb, n] = s[n // 128, kb]`，
kernel 读连续的一行、不在片上广播。scale 的值都能无损放进 bf16 的（Qwen3 的检查点本来就是 bf16）
存 bf16，否则整层存 f32；kernel 按存的类型读、加宽到 f32 再乘。

**装载时打包**用 :func:`pack_fp8_`（**原地**）：码在原来那块存储上换成原生块序，设备上码那一块不动、
也不另要码的内存，展开的 scale 另建。不原地的 :func:`pack_fp8`（另建一份打包件）留给对照与工具：池区是
最佳适配、从低端切，「先建打包件、再放原码」打包件落在后面的空闲里，原码放掉之后夹在活着的块之间成洞，
空闲总量够、最大一块不够，之后整块的 KV 分不下。

**只收这些**：N 是 512 的倍数、K 是 128 的倍数、块正好 128 × 128（:func:`packable_fp8`）。NaN 码
（0x7f、0xff）板上解成 ±0、主机上是 NaN，两边没法比，装载时就拒；scale 必须是正的有限值。不收的
一律点名抛 ``ValueError``，不退回主机的 `F.linear`。

**四个厂商入口**（FlagGems 的 dope 厂商目录出；本模块只按签名调，不碰 kernel）::

    pack_weight_fp8(c, s_inv) -> (wq, ws)  # c [N, K] E4M3FN、s_inv [N/128, K/128]；新分配的连续张量
    packable_fp8(n, k, block) -> bool      # block 是检查点的 weight_block_size
    mm_fp8(a, wq, ws, n)                   # a [M, K] bf16 ⇒ [M, n] bf16
    addmm_fp8(bias, a, wq, ws, n)          # 偏置 [n]（bf16 或 f32）加在最后

**为什么是自定义算子**：同 ``dope::packed_linear``——``torch.compile`` 与图捕获都要看见一个不透明的
算子；闭包进不了 Dynamo 的图，捕获也录不到。拆开了，Inductor 会照它看到的写法生成读码与 scale 的
代码，打包与结果侧乘 scale 都白做。`K` 不进签名（取 `x.shape[-1]`），`n` 进。

**两条实现**：PrivateUse1（dope 设备）调厂商入口，缺了抛 :class:`QuantKernelMissing`，**不退慢路**
——退回主机就得把整张权重解成 bf16 再算，量化白做，还看不出来；其余设备（CPU）用参照桩。四个入口
要么全取厂商的、要么全用桩的，取哪一套只由设备定，同 ``torch_dope.packed``。

**MoE 的 FP8 专家**（Qwen3-30B-A3B-FP8 一类：每个专家 `[N, K]` 的码，每 128 × 128 一块一个 scale）：
每个专家照上面的合同算，一层的专家部分是一条不透明算子 ``dope::packed_moe_fp8``。算法同 bf16 专家的
``dope::packed_moe``：专家号升序，每个专家把落到它头上的行一起算 `gate_up` → `silu(gate) × up` → `down`，
各出 bf16，再按每个 token 的 k 条升序在 f32 里乘路由权重累加、最后一次舍成 bf16。多一个厂商入口
（稠密那四个之外的增量，只有这条算子要它）::

    moe_packed_fp8(x, w13q, w13s, w2q, w2s, topk_weights, topk_ids, w13_bias, w2_bias, n13, n2)

装载那一侧是 :func:`pack_experts_fp8_`：**原地**逐专家打包。码按原生块序重排前后字节数相同，就在原来那块
存储上改，设备上不另要码的内存，主机上的临时量是一个专家（照 bf16 专家那条的规矩：两芯粒上「先建新的再换下
原权重」峰值两倍）。展开的 scale 是新的一摞（比检查点的大 128 倍，仍只有码的约百分之一），那是打包的结果、
不是临时量。每个专家用的就是稠密那条路的 ``pack_weight_fp8``，所以一个专家的版式与稠密层的完全一样。

**不经 ``torch_dope.registry``**：那里管 aten 重载在 PrivateUse1 上的内核；这是自己命名空间里的新算子。
**只管前向**：没有登记自动求导公式。
"""

from collections.abc import Sequence

import torch
import torch.nn.functional as F

from torch_dope import _counters, packed

#: 厂商那四个入口的名字。
ENTRY_NAMES = ("pack_weight_fp8", "packable_fp8", "mm_fp8", "addmm_fp8")

#: 按序找：四个入口齐全的第一个模块就是厂商实现。``flag_gems`` 是顶层导出的落点；``_dope.ops.mm_fp8`` 是厂商
#: 目录里出 kernel 的模块（FlagGems 载入 dope 厂商目录之后它在 ``sys.modules`` 里）。
VENDOR_MODULES = ("flag_gems", "_dope.ops.mm_fp8")

#: 计数器：每调一次 FP8 线性层加一。
COUNTER = f"{_counters.NATIVE_PREFIX}dope::fp8_linear"

#: MoE 专家那条路的增量入口（只有 ``dope::packed_moe_fp8`` 要它；
#: 打包用的是稠密那四个里的 ``pack_weight_fp8``）。
MOE_ENTRY = "moe_packed_fp8"
MOE_ENTRY_NAMES = (*ENTRY_NAMES, MOE_ENTRY)
#: 专家那一套按序找：``flag_gems`` 是顶层导出的落点；
#: ``_dope.ops`` 是厂商目录的包（稠密与专家的入口都从它导出）。
#: 与 :data:`VENDOR_MODULES` 分开：稠密那条照旧只问它那两处，一个字也不因专家这条而变。
MOE_VENDOR_MODULES = ("flag_gems", "_dope.ops")
#: 计数器：每调一次 FP8 专家算子加一。
MOE_COUNTER = f"{_counters.NATIVE_PREFIX}dope::packed_moe_fp8"

#: 码的元素类型（检查点的 E4M3FN），scale 可以存的两种类型。
CODE_DTYPE = torch.float8_e4m3fn
SCALE_DTYPES = (torch.bfloat16, torch.float32)
#: 合同的两个参数：每段点积的 K（kernel 的 BLOCK_K），每乘一次 scale 累加的 K（检查点的块）。
#: 换一组就是换实现。
DOT_K = 64
SCALE_K = 128
#: 检查点的块（N 方向、K 方向）。
BLOCK = (128, 128)
#: N 要是面板宽的倍数：kernel 一个 tile 最宽 512 列，不补列。
PANEL_N = 512
#: E4M3FN 的 NaN 码：低 7 位全 1（0x7f、0xff）。
_NAN_BITS = 0x7F


class QuantKernelMissing(RuntimeError):
    """设备上要算 FP8 权重的线性层，FlagGems 里却没有齐全的 FP8 入口。"""


def _name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def vendor_entries(
    names: tuple[str, ...] = ENTRY_NAMES, modules: tuple[str, ...] | None = None
) -> dict | None:
    """``names`` 这几个入口都齐的第一个厂商模块的 ``{名字: 函数}``；一个都没找齐就是 ``None``。

    要么全取厂商的、要么全用桩的：打包的和算的必须出自同一套版式，混了就是读错权重，而且不报错。
    缺省是稠密那四个、按 :data:`VENDOR_MODULES` 找；专家那一套见 :func:`vendor_moe_entries`。
    """
    for name in VENDOR_MODULES if modules is None else modules:
        try:
            module = packed._import_vendor(name)
        except ImportError:
            continue
        found = {entry: getattr(module, entry, None) for entry in names}
        if all(callable(fn) for fn in found.values()):
            return found
    return None


def vendor_moe_entries() -> dict | None:
    """专家那一套（稠密那四个加 :data:`MOE_ENTRY`）都齐的第一个厂商模块，按 :data:`MOE_VENDOR_MODULES` 找。"""
    return vendor_entries(MOE_ENTRY_NAMES, MOE_VENDOR_MODULES)


# ───────────────────────── 参照桩：主机上的四个入口 ─────────────────────────


def reference_packable_fp8(n: int, k: int, block: Sequence[int] | None) -> bool:
    """N 是 512 的倍数、K 是 128 的倍数、块正好 128 × 128；没有块（每张量或每通道一个 scale）不收。"""
    try:
        given = tuple(int(size) for size in block)
    except TypeError:
        return False
    return n > 0 and k > 0 and n % PANEL_N == 0 and k % SCALE_K == 0 and given == BLOCK


def check_checkpoint(c: torch.Tensor, s: torch.Tensor) -> None:
    """检查点的一层能不能打包：码与块 scale 的类型、形状，NaN 码，scale 的值。不能就点名抛 ``ValueError``。"""
    if c.dtype != CODE_DTYPE:
        raise ValueError(f"FP8 的码要是 float8_e4m3fn，给的是 {_name(c.dtype)}")
    if c.dim() != 2:
        raise ValueError(f"码是二维的 [N, K]，给的形状是 {list(c.shape)}")
    n, k = c.shape
    if not reference_packable_fp8(n, k, BLOCK):
        raise ValueError(f"码的形状 [{n}, {k}] 打不了包：N 要是 {PANEL_N} 的倍数、K 要是 {SCALE_K} 的倍数")
    want = [n // BLOCK[0], k // BLOCK[1]]
    if list(s.shape) != want:
        raise ValueError(f"块 scale 的形状要是 {want}（每 128 × 128 一块），给的是 {list(s.shape)}")
    if s.dtype not in SCALE_DTYPES:
        raise ValueError(f"块 scale 要是 bfloat16 或 float32，给的是 {_name(s.dtype)}")
    nan = int(((c.view(torch.uint8) & _NAN_BITS) == _NAN_BITS).sum())
    if nan:
        raise ValueError(f"码里有 {nan} 个 NaN 码（0x7f、0xff）：板上解成 ±0、主机上是 NaN，两边没法比")
    bad = int((~(torch.isfinite(s) & (s > 0))).sum())
    if bad:
        raise ValueError(f"块 scale 有 {bad} 个不是正的有限值（0、负数、inf、NaN 都不收）")


def _stored_scales(s: torch.Tensor) -> torch.Tensor:
    """scale 存哪种类型：bf16 原样；f32 的值都能无损回到 bf16 就存 bf16，否则整层存 f32。"""
    if s.dtype == torch.bfloat16:
        return s
    narrow = s.to(torch.bfloat16)
    return narrow if torch.equal(narrow.float(), s) else s


def scale_columns(n: int) -> int:
    """展开的 scale 一行多宽：N 补到 512 的整倍数。

    kernel 不带掩码整行读，越界的安全靠这个宽度；能打包的形状不用补。
    """
    return -(-n // PANEL_N) * PANEL_N


def reference_pack_fp8(c: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """参照桩的 ``pack_weight_fp8``：码按原生块序打包，scale 按列展开成 `[K/128, scale_columns(N)]`。"""
    check_checkpoint(c, s)
    wq = packed.pack_native(c)
    ws = _stored_scales(s).t().repeat_interleave(BLOCK[0], dim=1).contiguous()  # ws[kb, n] = s[n // 128, kb]
    return wq, ws


def _check_packed(wq: torch.Tensor, ws: torch.Tensor, n: int, k: int) -> None:
    if not reference_packable_fp8(n, k, BLOCK):
        raise ValueError(f"[{n}, {k}] 不是能打包的形状：N 要是 {PANEL_N} 的倍数、K 要是 {SCALE_K} 的倍数")
    if wq.dtype != CODE_DTYPE:
        raise ValueError(f"打包的码要是 float8_e4m3fn，给的是 {_name(wq.dtype)}")
    want = list(packed.native_shape(n, k))
    if list(wq.shape) != want:
        raise ValueError(f"打包的码形状要是 {want}（N={n}、K={k}），给的是 {list(wq.shape)}")
    if not wq.is_contiguous() or wq.storage_offset() != 0:
        raise ValueError("打包的码要连续、不许是切片或视图：kernel 按一条连续段读它")
    if ws.dtype not in SCALE_DTYPES or list(ws.shape) != [k // SCALE_K, scale_columns(n)]:
        raise ValueError(
            f"展开的 scale 要是 [{k // SCALE_K}, {scale_columns(n)}] 的 bfloat16 或 float32，"
            f"给的是 {list(ws.shape)} 的 {_name(ws.dtype)}"
        )


def reference_unpack_fp8(
    wq: torch.Tensor, ws: torch.Tensor, n: int, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """参照桩的逆：码 ⇒ 连续的 `[N, K]`，展开的 scale ⇒ `[N/128, K/128]`（存的类型）。

    展开的 scale 每 128 列必须是同一个值：不是就不是打包打出来的，不挑其中一列蒙过去。
    """
    _check_packed(wq, ws, n, k)
    s = ws[:, :: BLOCK[0]].t().contiguous()
    if not torch.equal(s.t().repeat_interleave(BLOCK[0], dim=1), ws):
        raise ValueError("展开的 scale 每 128 列不是同一个值：不是打包打出来的")
    return packed.unpack_native(wq, n, k), s


def _check_operands(a: torch.Tensor, wq: torch.Tensor, ws: torch.Tensor, n: int) -> None:
    if a.dim() != 2 or a.dtype != torch.bfloat16:
        raise ValueError(f"激活要是二维的 bfloat16 [M, K]，给的是 {list(a.shape)} 的 {_name(a.dtype)}")
    _check_packed(wq, ws, n, a.shape[1])


def _reference_product(
    a: torch.Tensor, wq: torch.Tensor, ws: torch.Tensor, n: int, bias: torch.Tensor | None
) -> torch.Tensor:
    """照合同的结构、用 torch 的 CPU 算术算：码一段一段地读打包的窗口，scale 一块一行地读展开的那张。"""
    m, k = a.shape
    x = a.float()
    acc = torch.zeros((m, n), dtype=torch.float32, device=a.device)
    segments = SCALE_K // DOT_K
    for kb in range(k // SCALE_K):
        p = torch.zeros((m, n), dtype=torch.float32, device=a.device)
        for segment in range(kb * segments, (kb + 1) * segments):
            k0 = segment * DOT_K
            # 这一段的码 [N/16, 4, 16 n, 16 k] ⇒ [n, 64]（行是 n、列是 k）：原生块序里一组 16 列的四块首尾相接
            window = wq[segment].permute(0, 2, 1, 3).reshape(n, DOT_K).float()
            p = p + x[:, k0 : k0 + DOT_K].contiguous() @ window.t()
        acc = acc + ws[kb, :n].float() * p
    if bias is not None:
        acc = bias.float() + acc
    return acc.to(torch.bfloat16)


def reference_mm_fp8(a: torch.Tensor, wq: torch.Tensor, ws: torch.Tensor, n: int) -> torch.Tensor:
    _check_operands(a, wq, ws, n)
    return _reference_product(a, wq, ws, n, None)


def reference_addmm_fp8(
    bias: torch.Tensor, a: torch.Tensor, wq: torch.Tensor, ws: torch.Tensor, n: int
) -> torch.Tensor:
    _check_operands(a, wq, ws, n)
    if bias.dim() != 1 or bias.shape[0] != n or bias.dtype not in SCALE_DTYPES:
        raise ValueError(
            f"偏置要是 [{n}] 的 bfloat16 或 float32，给的是 {list(bias.shape)} 的 {_name(bias.dtype)}"
        )
    return _reference_product(a, wq, ws, n, bias)


def _check_expert_stack(wq: torch.Tensor, ws: torch.Tensor, n: int, k: int, name: str) -> int:
    """核一摞打包的专家，返回专家数。

    码 `[E, K/64, N/16, 4, 16, 16]`、展开的 scale `[E, K/128, scale_columns(N)]`。
    """
    want = packed.native_shape(n, k)
    if wq.dtype != CODE_DTYPE or wq.dim() != 6 or tuple(wq.shape[1:]) != want:
        raise ValueError(
            f"{name} 打包的码要是 [E, *{list(want)}] 的 float8_e4m3fn（N={n}、K={k}），"
            f"给的是 {list(wq.shape)} 的 {_name(wq.dtype)}"
        )
    if not wq.is_contiguous() or wq.storage_offset() != 0:
        raise ValueError(f"{name} 打包的码要是打包交回的那一整摞（连续、不许是切片或视图）")
    experts = int(wq.shape[0])
    if ws.dtype not in SCALE_DTYPES or list(ws.shape) != [experts, k // SCALE_K, scale_columns(n)]:
        raise ValueError(
            f"{name} 展开的 scale 要是 [{experts}, {k // SCALE_K}, {scale_columns(n)}] 的 "
            "bfloat16 或 float32，"
            f"给的是 {list(ws.shape)} 的 {_name(ws.dtype)}"
        )
    return experts


def reference_moe_packed_fp8(
    x: torch.Tensor,
    w13q: torch.Tensor,
    w13s: torch.Tensor,
    w2q: torch.Tensor,
    w2s: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13_bias: torch.Tensor | None,
    w2_bias: torch.Tensor | None,
    n13: int,
    n2: int,
) -> torch.Tensor:
    """参照桩的 ``moe_packed_fp8``：一层 MoE 的专家部分，交回 `[T, n2]`。

    读 :func:`pack_experts_fp8_` 打的码与 scale。

    算法同 bf16 专家的参照桩（``torch_dope.packed.reference_moe_packed``，vLLM `torch_experts` 那一种），
    只是每个专家的两次矩阵乘换成上面那条合同（:func:`_reference_product`，码读打包的、scale 读展开的）：
    专家号升序，每个专家把落到它头上的那几行一起算 `gate_up` → `silu(gate) × up` → `down`，各出 bf16；
    再按每个 token 的 k 条**升序**在 f32 里乘路由权重累加，最后一次舍成 bf16。桩不是板上的位（见模块头注）。
    """
    tokens, top_k = (int(size) for size in topk_ids.shape)
    hidden = int(x.shape[-1])
    inter = n13 // 2
    if (
        n13 % 2
        or not reference_packable_fp8(n13, hidden, BLOCK)
        or not reference_packable_fp8(n2, inter, BLOCK)
    ):
        raise ValueError(
            f"这一层的 FP8 专家打不了包（n13={n13}、H={hidden}、n2={n2}、I={inter}）："
            f"N 要是 {PANEL_N} 的倍数、K 要是 {SCALE_K} 的倍数，n13 是 gate 与 up 两半"
        )
    experts = _check_expert_stack(w13q, w13s, n13, hidden, "w13")
    if _check_expert_stack(w2q, w2s, n2, inter, "w2") != experts:
        raise ValueError(f"w13 与 w2 的专家数不同：{experts} 与 {int(w2q.shape[0])}")
    ids = topk_ids.to(torch.int64)
    bad = ((ids < 0) | (ids >= experts)).nonzero()
    if bad.numel():
        first = bad[0].tolist()
        raise ValueError(
            f"专家号要在 [0, {experts}) 里：第 {first[0]} 个 token 的第 {first[1]} 条是 "
            f"{int(ids[first[0], first[1]])}"
        )
    weights = topk_weights.float()
    done: dict[tuple[int, int], torch.Tensor] = {}
    for expert in sorted({int(value) for value in ids.reshape(-1).tolist()}):
        rows, slots = (ids == expert).nonzero(as_tuple=True)  # 行主序：(token, 第几条) 升序
        picked = x.index_select(0, rows)
        hidden_out = _reference_product(picked, w13q[expert], w13s[expert], n13, None)
        if w13_bias is not None:
            hidden_out = hidden_out + w13_bias[expert]
        gated = F.silu(hidden_out[..., :inter]) * hidden_out[..., inter:]
        out = _reference_product(gated, w2q[expert], w2s[expert], n2, None)
        if w2_bias is not None:
            out = out + w2_bias[expert]
        for index, (row, slot) in enumerate(zip(rows.tolist(), slots.tolist(), strict=True)):
            done[(row, slot)] = out[index].float()
    total = torch.zeros((tokens, n2), dtype=torch.float32, device=x.device)
    for row in range(tokens):
        for slot in range(top_k):
            total[row] += done[(row, slot)] * weights[row, slot]
    return total.to(x.dtype)


REFERENCE = {
    "pack_weight_fp8": reference_pack_fp8,
    "packable_fp8": reference_packable_fp8,
    "mm_fp8": reference_mm_fp8,
    "addmm_fp8": reference_addmm_fp8,
    MOE_ENTRY: reference_moe_packed_fp8,
}


# ───────────────────────── 装载时：打包 ─────────────────────────


def packable_fp8(n: int, k: int, block: Sequence[int] | None) -> bool:
    """这一层能不能按 FP8 打包：问厂商的 `packable_fp8`，没有就问参照桩（两边的规则由守护用例核着一致）。

    没有块（`block` 是 `None`：每张量或每通道一个 scale 的检查点）在这里就答不收，不拿它去问厂商——
    厂商的入口只收两个整数的块。
    """
    if block is None:
        return False
    entries = vendor_entries() or REFERENCE
    return bool(entries["packable_fp8"](n, k, block))


def entries_for(device: torch.device) -> dict:
    """算 ``device`` 上的 FP8 线性层该用哪一套入口：主机（CPU）上只认参照桩，别处只认厂商的、没有就抛。"""
    return REFERENCE if device.type == "cpu" else require_vendor()


def require_vendor() -> dict:
    """厂商的四个入口，缺就抛 :class:`QuantKernelMissing`。"""
    entries = vendor_entries()
    if entries is None:
        raise QuantKernelMissing(
            "dope 设备上要算 FP8 权重的线性层，FlagGems 里却找不到齐全的 FP8 入口"
            f"（{'、'.join(ENTRY_NAMES)}，找过 {'、'.join(VENDOR_MODULES)}）。"
            "权重是打包好的 FP8 码，不退回主机解成 bf16 再算（那样量化就白做了）——"
            "要么装上带这些入口的 FlagGems，要么换用 bf16 的检查点"
        )
    return entries


def pack_fp8(c: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """把检查点的一层（码 `c` `[N, K]`、块 scale `s` `[N/128, K/128]`）打包，返回同设备的 `(wq, ws)`。

    打包在主机上做：先按目标设备定用哪一套入口（与之后算它的那一套必然是同一套），下行、核、重排、
    再拷回。NaN 码、scale 的值与形状在这里核，不管用的是哪一套入口；核不过点名抛 ``ValueError``。
    """
    entries = entries_for(c.device)
    host_c, host_s = c.detach().to("cpu"), s.detach().to("cpu")
    check_checkpoint(host_c, host_s)
    wq, ws = entries["pack_weight_fp8"](host_c, host_s)
    return wq.to(c.device), ws.to(c.device)


def pack_fp8_(c: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`pack_fp8` 的**原地**版（装载时用这个）：码 `c` `[N, K]` 在原来那块存储上换成原生块序。

    返回 `(wq, ws)`：``wq`` 是 ``c`` 那块存储上的 `[K/64, N/16, 4, 16, 16]` 视图（同起址、同大小，连续），
    ``ws`` 是新分配的展开的 scale（比码小两个数量级）。字节与 :func:`pack_fp8` 另建的那一份相同
    （同一套入口打的）。

    - **为什么原地**：池区是最佳适配、从低端切，「先建打包件、再放原码」原码放掉之后夹在活着的块之间成洞
      （见模块头注）。原地改写，设备上码那一块不动，也不另要码的内存；主机上的临时量是这一层的码。
    - **先核完再写**：整层下行到主机，NaN 码、scale 的值与形状核完（:func:`check_checkpoint`）才写回；
      核不过点名抛 ``ValueError``，码一个字节都没改。
    - 要连续、不是切片或视图（原地改的是它背后那块存储）；meta 上的不收（装完权重再打）。
    """
    if c.dim() != 2:
        raise ValueError(f"码是二维的 [N, K]，给的形状是 {list(c.shape)}")
    if c.dtype != CODE_DTYPE:
        raise ValueError(f"FP8 的码要是 float8_e4m3fn，给的是 {_name(c.dtype)}")
    if c.is_meta:
        raise ValueError("meta 上的码打不了包：装完权重再打")
    if not c.is_contiguous() or c.storage_offset() != 0:
        raise ValueError("要原地打包的码要连续、不许是切片或视图：原地改的是它背后那块存储")
    entries = entries_for(c.device)
    # copy=True：主机上跑时 `to("cpu")` 会原样交回，写回去就成了自己盖自己
    host_c, host_s = c.detach().to("cpu", copy=True), s.detach().to("cpu")
    check_checkpoint(host_c, host_s)
    n, k = (int(size) for size in c.shape)
    wq, ws = entries["pack_weight_fp8"](host_c, host_s)
    native = packed.native_shape(n, k)
    if tuple(wq.shape) != native:
        raise ValueError(
            f"打包入口交回的码是 {list(wq.shape)}，这一层要的是 {list(native)}：版式对不上，原地放不下"
        )
    target = c.detach().view(native)
    target.copy_(wq)
    return target, ws.to(c.device)


# ───────────────────────── 专家权重（MoE）：入口与原地打包 ─────────────────────────


def moe_entries_for(device: torch.device) -> dict:
    """算 ``device`` 上 FP8 的专家部分该用哪一套入口。

    规矩同 :func:`entries_for`：主机上只认桩，别处只认厂商的。
    """
    return REFERENCE if device.type == "cpu" else require_moe_vendor()


def require_moe_vendor() -> dict:
    """厂商的专家那一套入口，缺就抛 :class:`QuantKernelMissing`。

    专家码的**打包**只要稠密那四个里的 ``pack_weight_fp8``（:func:`entries_for`）；要 :data:`MOE_ENTRY` 的只有
    **算**。分开问是有意的：专家那条 kernel 还没到的时候，稠密的 FP8 线性层照常，权重照样打得了包、装载那条路
    量得出峰值。
    """
    entries = vendor_moe_entries()
    if entries is None:
        raise QuantKernelMissing(
            "dope 设备上要算 FP8 的 MoE 专家，FlagGems 里却找不到齐全的入口"
            f"（{'、'.join(MOE_ENTRY_NAMES)}，找过 {'、'.join(MOE_VENDOR_MODULES)}）。"
            "专家的码已经按原生块序原地打了包，不退回主机解成 bf16 再算——要么装上带这些入口的 FlagGems，"
            "要么换用 bf16 的检查点"
        )
    return entries


def pack_experts_fp8_(codes: torch.Tensor, scales: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """把一层专家的码 `[E, N, K]` **原地**打包成原生块序，块 scale 展开成一摞新的。

    块 scale `[E, N/128, K/128]` 展开成 `[E, K/128, scale_columns(N)]`。返回 `(wq, ws)`：``wq`` 是 ``codes``
    那块存储上的 `[E, K/64, N/16, 4, 16, 16]` 视图（同起址、同大小），``ws`` 是新分配的。

    - **为什么原地**：同 bf16 专家的 :func:`torch_dope.packed.pack_experts_`，「先建打包后的新张量再换下原码」
      峰值两倍。这里一个专家一个专家地下行到主机、在主机上按稠密那条路的 ``pack_weight_fp8`` 重排、再拷回
      **原来那块**存储：原生块序前后字节数相同，设备上不另要码的内存，主机上的临时量是一个专家。打包用哪一套
      入口按 ``codes`` 的设备定，打它的和之后算它的必然是同一套版式。
    - **scale 一摞一个类型**：先整摞读回主机（量小）核值，都能无损放进 bf16 就存 bf16，有一个专家放不下就
      整摞存 f32（值不变）。
    - **拒收**（``ValueError``，点名第几个专家）：scale 不是正的有限值，整摞先核，一个码都没动过就拒；NaN 码
      （0x7f、0xff，板上解成 ±0、主机上是 NaN），逐专家下行时核，拒时前面的专家已经原地改过——拒收就是装载
      失败、这份模型不会被用，不还原。形状打不了包（N 要是 512 的倍数、K 要是 128 的倍数）、类型不对、切片
      或视图（原地改的是背后那块存储），也都拒。
    """
    if codes.dim() != 3:
        raise ValueError(f"专家的码是三维 [E, N, K]，给的是 {list(codes.shape)}")
    if codes.dtype != CODE_DTYPE:
        raise TypeError(f"专家的码要是 float8_e4m3fn，给的是 {_name(codes.dtype)}")
    if codes.is_meta:
        raise ValueError("meta 上的专家码打不了包：装完权重再打")
    if not codes.is_contiguous() or codes.storage_offset() != 0:
        raise ValueError("要原地打包的专家码要连续、不许是切片或视图：原地改的是它背后那块存储")
    experts, n, k = (int(size) for size in codes.shape)
    entries = entries_for(codes.device)
    if not entries["packable_fp8"](n, k, BLOCK):
        raise ValueError(
            f"这一摞专家的码打不了包：N={n}、K={k}——N 要是 {PANEL_N} 的倍数、"
            f"K 要是 {SCALE_K} 的倍数（块 128 × 128）"
        )
    want = [experts, n // BLOCK[0], k // BLOCK[1]]
    if scales.dim() != 3 or list(scales.shape) != want:
        raise ValueError(f"块 scale 要是 {want}（每个专家每 128 × 128 一块），给的是 {list(scales.shape)}")
    if scales.dtype not in SCALE_DTYPES:
        raise ValueError(f"块 scale 要是 bfloat16 或 float32，给的是 {_name(scales.dtype)}")
    host_scales = scales.detach().to("cpu", copy=True)
    for expert in range(experts):
        bad = int((~(torch.isfinite(host_scales[expert]) & (host_scales[expert] > 0))).sum())
        if bad:
            raise ValueError(
                f"第 {expert} 个专家的块 scale 有 {bad} 个不是正的有限值（0、负数、inf、NaN 都不收）"
            )
    if host_scales.dtype == torch.bfloat16 or torch.equal(
        host_scales.to(torch.bfloat16).float(), host_scales
    ):
        stack_dtype = torch.bfloat16
    else:
        stack_dtype = torch.float32
    native = packed.native_shape(n, k)
    columns = scale_columns(n)
    ws = torch.empty((experts, k // SCALE_K, columns), dtype=stack_dtype, device=codes.device)
    flat = codes.detach()
    for expert in range(experts):
        # copy=True：主机上跑时 `to("cpu")` 会原样交回，拷回去就成了自己盖自己
        host = flat[expert].to("cpu", copy=True)
        nan = int(((host.view(torch.uint8) & _NAN_BITS) == _NAN_BITS).sum())
        if nan:
            raise ValueError(
                f"第 {expert} 个专家的码里有 {nan} 个 NaN 码（0x7f、0xff）："
                "板上解成 ±0、主机上是 NaN，两边没法比"
            )
        q, s = entries["pack_weight_fp8"](host, host_scales[expert])
        if tuple(q.shape) != native or list(s.shape) != [k // SCALE_K, columns]:
            raise ValueError(
                f"打包入口交回的是 {list(q.shape)} 与 {list(s.shape)}，这一摞要的是 {list(native)} 与 "
                f"[{k // SCALE_K}, {columns}]：版式对不上，原地放不下"
            )
        flat[expert].view(native).copy_(q)
        ws[expert].copy_(s.to(stack_dtype))
    return flat.view(experts, *native), ws


# ───────────────────────── 算子：dope::fp8_linear ─────────────────────────


@torch.library.custom_op("dope::fp8_linear", mutates_args=())
def fp8_linear(
    x: torch.Tensor, wq: torch.Tensor, ws: torch.Tensor, bias: torch.Tensor | None, n: int
) -> torch.Tensor:
    """``x`` 乘 FP8 权重的转置再加 ``bias``；``(wq, ws)`` 是 :func:`pack_fp8` 打出来的，``n`` 是输出的列数。

    这是 dope 以外的设备上跑的那一条：参照桩。设备上那一条在 :func:`_fp8_linear_dope`。
    """
    return _call(REFERENCE, x, wq, ws, bias, n)


@fp8_linear.register_fake
def _fp8_linear_fake(x, wq, ws, bias, n):
    return x.new_empty((*x.shape[:-1], n))


def _call(
    entries: dict, x: torch.Tensor, wq: torch.Tensor, ws: torch.Tensor, bias: torch.Tensor | None, n: int
):
    """摊成二维、调入口、把前面几维装回去。"""
    rows = x.reshape(-1, x.shape[-1])
    if bias is None:
        out = entries["mm_fp8"](rows, wq, ws, n)
    else:
        out = entries["addmm_fp8"](bias, rows, wq, ws, n)
    return out.reshape((*x.shape[:-1], n))


def _fp8_linear_dope(x: torch.Tensor, wq: torch.Tensor, ws: torch.Tensor, bias: torch.Tensor | None, n: int):
    # 先取入口再计数：入口不在是「这一步根本算不了」，不该记成算过一次。
    entries = require_vendor()
    _counters.count(COUNTER)
    return _call(entries, x, wq, ws, bias, n)


# ``privateuseone`` 在改名之前也认得（改名之后同样认），所以本模块的 import 不依赖注册序列走到哪一步。
torch.library.register_kernel("dope::fp8_linear", "privateuseone", _fp8_linear_dope)


# ───────────────────────── 算子：dope::packed_moe_fp8 ─────────────────────────


@torch.library.custom_op("dope::packed_moe_fp8", mutates_args=())
def packed_moe_fp8(
    x: torch.Tensor,
    w13q: torch.Tensor,
    w13s: torch.Tensor,
    w2q: torch.Tensor,
    w2s: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13_bias: torch.Tensor | None,
    w2_bias: torch.Tensor | None,
    n13: int,
    n2: int,
) -> torch.Tensor:
    """一层 MoE 的专家部分，读 :func:`pack_experts_fp8_` 打的码与 scale，交回 `[T, n2]`（``x`` 的 dtype）。

    - ``x``：`[T, H]` bf16；``(w13q, w13s)``：打包前是 `[E, n13, H]` 的码与 `[E, n13/128, H/128]` 的块 scale
      （``n13 = 2I``，gate 在前、up 在后）；``(w2q, w2s)``：打包前是 `[E, n2, I]` 与 `[E, n2/128, I/128]`；
    - ``topk_weights``：`[T, k]` f32；``topk_ids``：`[T, k]` int32，取值在 `[0, E)`；
    - ``w13_bias``：`[E, n13]` 或空；``w2_bias``：`[E, n2]` 或空（两个一起有或一起没有）；
    - ``n13``、``n2``：打包前的 N（同 ``dope::packed_moe``）；`K` 不在签名里。

    激活定死是带门的 SiLU（同 ``dope::packed_moe``），别的由调用方在构造时就拒。参数次序就是厂商入口
    ``moe_packed_fp8`` 的。这是 dope 以外的设备上跑的那一条：参照桩。
    设备上那一条在 :func:`_packed_moe_fp8_dope`。
    """
    return reference_moe_packed_fp8(
        x, w13q, w13s, w2q, w2s, topk_weights, topk_ids, w13_bias, w2_bias, n13, n2
    )


@packed_moe_fp8.register_fake
def _packed_moe_fp8_fake(x, w13q, w13s, w2q, w2s, topk_weights, topk_ids, w13_bias, w2_bias, n13, n2):
    return x.new_empty((x.shape[0], n2))


def _packed_moe_fp8_dope(
    x: torch.Tensor,
    w13q: torch.Tensor,
    w13s: torch.Tensor,
    w2q: torch.Tensor,
    w2s: torch.Tensor,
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
    return entries[MOE_ENTRY](x, w13q, w13s, w2q, w2s, topk_weights, topk_ids, w13_bias, w2_bias, n13, n2)


torch.library.register_kernel("dope::packed_moe_fp8", "privateuseone", _packed_moe_fp8_dope)
