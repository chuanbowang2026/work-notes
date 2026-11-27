"""W4 权重的线性层：自定义算子 ``dope::w4_linear``，与它要的六个厂商入口。

**是什么**：4 位权重、沿 K 每组一个 scale 与一个零点（MLX 的仿射 4 位，
``mlx-community/Qwen3-8B-4bit-AWQ`` 那一类，组长 64），在 dope 上按 W4A16 算：权重 4 位，激活 bf16、不量化。
码 q 是 0 … 15，每组 bf16 的 scale s 与零点 z，权重的值是 ``q · s + z``。检查点不重新量化：
转换只是搬（MLX 的 biases 就是零点，−0 改存 +0），打包只是置换。

**数值合同**（kernel 照它，本模块的参照桩照它的结构）::

    ŵ[n, k] ← bf16(q[n, k] · s[n, k // G] + z[n, k // G])     精确值舍一次（设备上是 bf16 的融合乘加）
    p ← +0                                                    f32，一条链跨全部 K
    对 j = 0, 1, …, K/64 − 1 升序：p ← p 与 Σ x[m, k] · ŵ[n, k]（64j ≤ k < 64j + 64）求和，舍到 f32
    有偏置：p ← f32(b[n]) + p                                 偏置在前，舍一次
    y[m, n] ← bf16(p)                                         就近舍入

ŵ 之后就是 bf16 权重的那条合同（``dope::packed_linear``）。**域**：scale 与零点有限、
不是次正规数也不过大（0 或模在 [2⁻¹⁰⁰, 2¹⁰⁰] 里）、二者的指数差在 [−11, 15] 里（有一个是 0 也行）。
域内 ``q · s + z`` 在 f32 里精确，所以「精确值舍一次」与「先到 f32 再舍」逐位相同，
板上、FlagGems、本模块三处算出的 ŵ 一样。出域的组点名拒，不换别的算法。

**参照桩不是板上的位**：ŵ 逐位相同（上面那条），矩阵乘照合同的结构、用 torch 的 CPU 算术算
（段内是 BLAS 的累加次序），只给接线用例与「打包 ≡ 不打包」当参照，与 ``dope::fp8_linear`` 的桩同一个定位。

**版式**（与 FlagGems 的 ``pack_weight_w4`` 逐字节相同，守护用例核）：
码按原生块序 ``[K/64, N/16, 4, 16, 16]``（:func:`torch_dope.packed.pack_native`），
每字节两个码、偶数号在低 4 位，即 ``[K/64, N/16, 4, 16, 8]`` 的 uint8；
scale 与零点各是 ``[K/G, scale_columns(N)]`` 的 bf16，一组一行，N 之外补 0。

**装载时打包**用 :func:`pack_w4_`（**原地**）：MLX 件的码是 ``[N, K/8]`` 的 32 位字，
字节数正好等于打包后的码，就在那块存储上改写；scale 与零点 ``[N, K/G]`` 改写成 ``[K/G, N]``，
N 是 512 的倍数时也就地写（不然另建）。设备上不另要内存、不留洞（理由同 ``torch_dope.quantized`` 头注）。
先核完再写：出域、形状不对一律点名抛 ``ValueError``，一个字节都不改。

**六个厂商入口**（FlagGems 的 dope 厂商目录出；本模块只按签名调）::

    packable_w4(n, k, group) -> bool
    convert_mlx_affine(weight, scales, biases, group, *, name) -> (q, s, z)
    pack_weight_w4(q, s, z, group) -> (wq, ws, wz)
    unpack_weight_w4(wq, ws, wz, n, k, group) -> ŵ
    mm_w4(a, wq, ws, wz, n, group)              # a [M, K] bf16 ⇒ [M, n] bf16
    addmm_w4(bias, a, wq, ws, wz, n, group)     # 偏置 [n]（bf16 或 f32）加在最前

**两条实现**：PrivateUse1（dope 设备）调厂商入口，缺了抛 :class:`QuantKernelMissing`，不退慢路；
CPU 上用参照桩。六个要么全取厂商的、要么全用桩的，取哪一套只由设备定（同 ``torch_dope.quantized``）。
**只管前向**。
"""

from collections.abc import Callable

import torch

from torch_dope import _counters, packed
from torch_dope.quantized import QuantKernelMissing

__all__ = [
    "COUNTER",
    "ENTRY_NAMES",
    "GROUPS",
    "QuantKernelMissing",
    "REFERENCE",
    "VENDOR_MODULES",
    "dequantize_w4",
    "domain_problems",
    "entries_for",
    "pack_w4",
    "pack_w4_",
    "packable_w4",
    "reference_addmm_w4",
    "reference_convert_mlx_affine",
    "reference_mm_w4",
    "reference_pack_w4",
    "reference_packable_w4",
    "reference_unpack_w4",
    "require_vendor",
    "scale_columns",
    "vendor_entries",
    "w4_linear",
]

#: 厂商那六个入口的名字。
ENTRY_NAMES = ("packable_w4", "convert_mlx_affine", "pack_weight_w4", "unpack_weight_w4", "mm_w4", "addmm_w4")
#: 按序找：六个齐全的第一个模块就是厂商实现（``flag_gems`` 顶层，或厂商目录的包 ``_dope.ops``）。
VENDOR_MODULES = ("flag_gems", "_dope.ops")
#: 计数器：每调一次 W4 线性层加一。
COUNTER = f"{_counters.NATIVE_PREFIX}dope::w4_linear"

#: 收的组长（沿 K）：一个或两个 64 的块。
GROUPS = (64, 128)
_LANES, _BLOCK, _PANEL_N = 16, 64, 512
#: N 的单位：kernel 最窄的 tile（64 列），切分的 tile 都整除 N
_UNIT_N = 64
#: 合同里每段点积的 K（kernel 的 BLOCK_K）。
DOT_K = 64
#: 域（见模块头注）。
_LOW, _HIGH = 2.0**-100, 2.0**100
_GAP_BELOW, _GAP_ABOVE = 11, 15


def _name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def scale_columns(n: int) -> int:
    """scale、零点一行多宽：N 补到 512 的整倍数（kernel 不带掩码整行读，越界的安全靠这个宽度）。"""
    return -(-n // _PANEL_N) * _PANEL_N


def vendor_entries() -> dict | None:
    """六个入口都齐的第一个厂商模块的 ``{名字: 函数}``；没有就是 ``None``（要么全取厂商的、要么全用桩的）。"""
    for name in VENDOR_MODULES:
        try:
            module = packed._import_vendor(name)
        except ImportError:
            continue
        found = {entry: getattr(module, entry, None) for entry in ENTRY_NAMES}
        if all(callable(fn) for fn in found.values()):
            return found
    return None


def require_vendor() -> dict:
    """厂商的六个入口，缺就抛 :class:`QuantKernelMissing`。"""
    entries = vendor_entries()
    if entries is None:
        raise QuantKernelMissing(
            "dope 设备上要算 W4 权重的线性层，FlagGems 里却找不到齐全的 W4 入口"
            f"（{'、'.join(ENTRY_NAMES)}，找过 {'、'.join(VENDOR_MODULES)}）。"
            "权重是打包好的 4 位码，不退回主机解成 bf16 再算（那样量化就白做了）"
        )
    return entries


# ───────────────────────── 参照桩 ─────────────────────────


def reference_packable_w4(n: int, k: int, group: int) -> bool:
    """N 是 64 的倍数、K 是 64 与组长的倍数、组长是 64 或 128。

    N 要 64 的倍数、不只是版式一组的 16 列：kernel 不带掩码整块读码的窗口，
    切分取整除 N 的 tile（64 到 512 列），越过 N 的 tile 会读到下一个 K 段的码、或读出缓冲。
    """
    return n > 0 and k > 0 and group in GROUPS and n % _UNIT_N == 0 and k % _BLOCK == 0 and k % group == 0


def _exponent(x: torch.Tensor) -> torch.Tensor:
    return torch.frexp(x)[1].to(torch.int32) - 1


def domain_problems(s: torch.Tensor, z: torch.Tensor) -> dict[str, int]:
    """几组出了域、各出在哪一条（见模块头注），只记不为零的；不改任何值。"""
    s32, z32 = s.to(torch.float32), z.to(torch.float32)
    problems: dict[str, int] = {}
    nonfinite = int((~torch.isfinite(s32)).sum() + (~torch.isfinite(z32)).sum())
    if nonfinite:
        problems["D1 不是有限值"] = nonfinite
        return problems
    out = 0
    for v in (s32, z32):
        a = v.abs()
        out += int(((a != 0) & ((a < _LOW) | (a > _HIGH))).sum())
    if out:
        problems["D2 次正规或过大"] = out
    both = (s32 != 0) & (z32 != 0)
    gap = torch.where(
        both, _exponent(torch.where(both, z32, 1.0)) - _exponent(torch.where(both, s32, 1.0)), 0
    )
    far = int((both & ((gap < -_GAP_BELOW) | (gap > _GAP_ABOVE))).sum())
    if far:
        problems["D3 scale 与零点的指数差出了 [−11, 15]"] = far
    return problems


def _check_domain(s: torch.Tensor, z: torch.Tensor, name: str) -> None:
    problems = domain_problems(s, z)
    if problems:
        detail = "；".join(f"{rule} {count} 个" for rule, count in problems.items())
        raise ValueError(f"{name}：{s.numel()} 组里 {detail}，出了 W4 权重的域，板上的值说不准，不收")


def _positive_zero(t: torch.Tensor) -> torch.Tensor:
    return torch.where(t == 0, torch.zeros_like(t), t)


def reference_convert_mlx_affine(
    weight: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, group: int, *, name: str = "weight"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """参照桩的 ``convert_mlx_affine``：MLX 的字 ``[N, K/8]`` ⇒ 码 ``[N, K]`` uint8。

    第 j 个码在字的第 4j 位；scales、biases ``[N, K/G]`` bf16 原样就是 s、z（−0 改存 +0）。
    不合格点名抛 ``ValueError``。
    """
    if weight.dim() != 2 or weight.dtype not in (torch.uint32, torch.int32):
        raise ValueError(
            f"{name}：码要是 [N, K/8] 的 32 位字，给的是 {list(weight.shape)} 的 {_name(weight.dtype)}"
        )
    n, k = int(weight.shape[0]), int(weight.shape[1]) * 8
    if not reference_packable_w4(n, k, group):
        raise ValueError(
            f"{name}：[{n}, {k}]、组长 {group} 打不了包："
            "N 要是 64 的倍数、K 要是 64 与组长的倍数、组长是 64 或 128"
        )
    for label, t in (("scales", scales), ("biases", biases)):
        if t.dtype != torch.bfloat16 or list(t.shape) != [n, k // group]:
            raise ValueError(
                f"{name}：{label} 要是 [{n}, {k // group}] 的 bfloat16，"
                f"给的是 {list(t.shape)} 的 {_name(t.dtype)}"
            )
    s, z = _positive_zero(scales), _positive_zero(biases)
    _check_domain(s, z, name)
    words = weight.contiguous().view(torch.int32)
    shifts = torch.arange(0, 32, 4, dtype=torch.int32)
    q = ((words.unsqueeze(-1) >> shifts) & 0xF).reshape(n, k).to(torch.uint8)
    return q, s.contiguous(), z.contiguous()


def _rows(t: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.zeros((t.shape[1], scale_columns(n)), dtype=t.dtype)
    out[:, :n] = t.t()
    return out


def reference_pack_w4(
    q: torch.Tensor, s: torch.Tensor, z: torch.Tensor, group: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """参照桩的 ``pack_weight_w4``：码按原生块序、两个一字节、偶数号在低 4 位；scale 与零点一组一行。"""
    if q.dim() != 2 or q.dtype != torch.uint8:
        raise ValueError(f"码要是 [N, K] 的 uint8，给的是 {list(q.shape)} 的 {_name(q.dtype)}")
    n, k = (int(size) for size in q.shape)
    if not reference_packable_w4(n, k, group):
        raise ValueError(f"[{n}, {k}]、组长 {group} 打不了包")
    if int(q.max()) > 15:
        raise ValueError(f"4 位码是 0 … 15，这里有 {int(q.max())}")
    for label, t in (("scale", s), ("零点", z)):
        if t.dtype != torch.bfloat16 or list(t.shape) != [n, k // group]:
            raise ValueError(
                f"{label}要是 [{n}, {k // group}] 的 bfloat16，给的是 {list(t.shape)} 的 {_name(t.dtype)}"
            )
    s, z = _positive_zero(s), _positive_zero(z)
    _check_domain(s, z, "这一层")
    native = packed.pack_native(q)  # [K/64, N/16, 4, 16, 16]
    pairs = native.reshape(*native.shape[:-1], 8, 2)
    wq = (pairs[..., 0] | (pairs[..., 1] << 4)).contiguous()
    return wq, _rows(s, n), _rows(z, n)


def packed_shape(n: int, k: int) -> tuple[int, int, int, int, int]:
    """打包后的码的形状 ``[K/64, N/16, 4, 16, 8]``。"""
    return (k // _BLOCK, n // _LANES, _BLOCK // _LANES, _LANES, _LANES // 2)


def _check_packed(wq: torch.Tensor, ws: torch.Tensor, wz: torch.Tensor, n: int, k: int, group: int) -> None:
    if not reference_packable_w4(n, k, group):
        raise ValueError(f"[{n}, {k}]、组长 {group} 不是能打包的形状")
    if wq.dtype != torch.uint8 or tuple(wq.shape) != packed_shape(n, k):
        raise ValueError(
            f"打包的码要是 {list(packed_shape(n, k))} 的 uint8，给的是 {list(wq.shape)} 的 {_name(wq.dtype)}"
        )
    for label, t in (("scale", ws), ("零点", wz)):
        if t.dtype != torch.bfloat16 or list(t.shape) != [k // group, scale_columns(n)]:
            raise ValueError(
                f"打包的{label}要是 [{k // group}, {scale_columns(n)}] 的 bfloat16，"
                f"给的是 {list(t.shape)} 的 {_name(t.dtype)}"
            )


def reference_unpack_w4(
    wq: torch.Tensor, ws: torch.Tensor, wz: torch.Tensor, n: int, k: int, group: int
) -> torch.Tensor:
    """参照桩的 ``unpack_weight_w4``：打包件 ⇒ 矩阵单元看到的 bf16 权重 ``[n, k]``。

    ``bf16(q · s + z)``，精确值舍一次。
    """
    _check_packed(wq, ws, wz, n, k, group)
    native = torch.stack((wq & 0xF, wq >> 4), dim=-1).reshape(*packed_shape(n, k)[:-1], _LANES)
    q = packed.unpack_native(native, n, k)
    s, z = ws[:, :n].t(), wz[:, :n].t()
    _check_domain(s, z, "打包的这一层")
    values = q.float() * s.float().repeat_interleave(group, 1) + z.float().repeat_interleave(group, 1)
    return values.to(torch.bfloat16)


def _reference_product(a: torch.Tensor, w: torch.Tensor, n: int, bias: torch.Tensor | None) -> torch.Tensor:
    """合同的结构、torch 的 CPU 算术：一条 f32 的链，64 个 k 一段；偏置在前；最后舍成 bf16。"""
    m, k = a.shape
    x, weight = a.float(), w.float()
    p = torch.zeros((m, n), dtype=torch.float32, device=a.device)
    for k0 in range(0, k, DOT_K):
        p = p + x[:, k0 : k0 + DOT_K].contiguous() @ weight[:, k0 : k0 + DOT_K].t()
    if bias is not None:
        p = bias.float() + p
    return p.to(torch.bfloat16)


def _check_operands(a: torch.Tensor, n: int) -> None:
    if a.dim() != 2 or a.dtype != torch.bfloat16:
        raise ValueError(f"激活要是二维的 bfloat16 [M, K]，给的是 {list(a.shape)} 的 {_name(a.dtype)}")


def reference_mm_w4(
    a: torch.Tensor, wq: torch.Tensor, ws: torch.Tensor, wz: torch.Tensor, n: int, group: int
) -> torch.Tensor:
    _check_operands(a, n)
    return _reference_product(a, reference_unpack_w4(wq, ws, wz, n, a.shape[1], group), n, None)


def reference_addmm_w4(
    bias: torch.Tensor,
    a: torch.Tensor,
    wq: torch.Tensor,
    ws: torch.Tensor,
    wz: torch.Tensor,
    n: int,
    group: int,
) -> torch.Tensor:
    _check_operands(a, n)
    if bias.dim() != 1 or bias.shape[0] != n or bias.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(
            f"偏置要是 [{n}] 的 bfloat16 或 float32，给的是 {list(bias.shape)} 的 {_name(bias.dtype)}"
        )
    return _reference_product(a, reference_unpack_w4(wq, ws, wz, n, a.shape[1], group), n, bias)


REFERENCE: dict[str, Callable] = {
    "packable_w4": reference_packable_w4,
    "convert_mlx_affine": reference_convert_mlx_affine,
    "pack_weight_w4": reference_pack_w4,
    "unpack_weight_w4": reference_unpack_w4,
    "mm_w4": reference_mm_w4,
    "addmm_w4": reference_addmm_w4,
}


# ───────────────────────── 装载时：转换与打包 ─────────────────────────


def packable_w4(n: int, k: int, group: int) -> bool:
    """这一层能不能按 W4 打包：问厂商的 ``packable_w4``，没有就问参照桩（两边的规则由守护用例核着一致）。"""
    entries = vendor_entries() or REFERENCE
    return bool(entries["packable_w4"](n, k, group))


def entries_for(device: torch.device) -> dict:
    """``device`` 上的 W4 线性层用哪一套入口：主机（CPU）上只认参照桩，别处只认厂商的、没有就抛。"""
    return REFERENCE if device.type == "cpu" else require_vendor()


def _host_pack(
    entries: dict, weight: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, group: int, name: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    host = [t.detach().to("cpu", copy=True) for t in (weight, scales, biases)]
    q, s, z = entries["convert_mlx_affine"](*host, group, name=name)
    return entries["pack_weight_w4"](q, s, z, group)


def pack_w4(
    weight: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, group: int, *, name: str = "weight"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """MLX 件的一层转换并打包，返回同设备的新张量 ``(wq, ws, wz)``。

    输入是码字 ``[N, K/8]``、scales 与 biases ``[N, K/G]``。
    """
    entries = entries_for(weight.device)
    wq, ws, wz = _host_pack(entries, weight, scales, biases, group, name)
    return wq.to(weight.device), ws.to(weight.device), wz.to(weight.device)


def pack_w4_(
    weight: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, group: int, *, name: str = "weight"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """:func:`pack_w4` 的**原地**版（装载时用这个，见模块头注）。

    码写回 ``weight`` 那块存储（字节数相同）；scale 与零点在 N 是 512 的倍数时写回 ``scales``、``biases``
    那两块（元素数相同），不然另建。先核完再写。
    """
    for label, t in (("码", weight), ("scales", scales), ("biases", biases)):
        if t.is_meta:
            raise ValueError(f"{name}：meta 上的{label}打不了包：装完权重再打")
        if not t.is_contiguous() or t.storage_offset() != 0:
            raise ValueError(f"{name}：要原地打包的{label}要连续、不许是切片或视图")
    entries = entries_for(weight.device)
    wq, ws, wz = _host_pack(entries, weight, scales, biases, group, name)
    target_q = weight.detach().view(torch.uint8).view(wq.shape)
    target_q.copy_(wq)
    out = [target_q]
    for source, packed_rows in ((scales, ws), (biases, wz)):
        if source.numel() == packed_rows.numel() and source.dtype == packed_rows.dtype:
            target = source.detach().view(packed_rows.shape)
            target.copy_(packed_rows)
            out.append(target)
        else:
            out.append(packed_rows.to(weight.device))
    return out[0], out[1], out[2]


def dequantize_w4(
    weight: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, group: int, *, name: str = "weight"
) -> torch.Tensor:
    """主机上的参照：MLX 件的一层 ⇒ 矩阵单元看到的 bf16 权重 ``[N, K]``。

    这就是与设备、FlagGems 逐位相同的 ŵ，给 CPU 的整模型参照（R3、L3）用。
    """
    q, s, z = reference_convert_mlx_affine(
        *(t.detach().to("cpu") for t in (weight, scales, biases)), group, name=name
    )
    wq, ws, wz = reference_pack_w4(q, s, z, group)
    return reference_unpack_w4(wq, ws, wz, int(q.shape[0]), int(q.shape[1]), group)


# ───────────────────────── 算子：dope::w4_linear ─────────────────────────


@torch.library.custom_op(
    "dope::w4_linear",
    mutates_args=(),
    # 规格定的签名：n 是 SymInt（同 fp8_linear），组长是常量 int（kernel 按它特化）
    schema="(Tensor x, Tensor wq, Tensor ws, Tensor wz, Tensor? bias, SymInt n, int group) -> Tensor",
)
def w4_linear(
    x: torch.Tensor,
    wq: torch.Tensor,
    ws: torch.Tensor,
    wz: torch.Tensor,
    bias: torch.Tensor | None,
    n: int,
    group: int,
) -> torch.Tensor:
    """``x`` 乘 W4 权重的转置再加 ``bias``。

    ``(wq, ws, wz)`` 是 :func:`pack_w4` 打出来的，``n`` 是输出的列数，``group`` 是组长。

    这是 dope 以外的设备上跑的那一条：参照桩。设备上那一条在 :func:`_w4_linear_dope`。
    """
    return _call(REFERENCE, x, wq, ws, wz, bias, n, group)


@w4_linear.register_fake
def _w4_linear_fake(x, wq, ws, wz, bias, n, group):
    return x.new_empty((*x.shape[:-1], n))


def _call(entries: dict, x, wq, ws, wz, bias, n, group):
    rows = x.reshape(-1, x.shape[-1])
    if bias is None:
        out = entries["mm_w4"](rows, wq, ws, wz, n, group)
    else:
        out = entries["addmm_w4"](bias, rows, wq, ws, wz, n, group)
    return out.reshape((*x.shape[:-1], n))


def _w4_linear_dope(x, wq, ws, wz, bias, n, group):
    # 先取入口再计数：入口不在是「这一步根本算不了」，不该记成算过一次。
    entries = require_vendor()
    _counters.count(COUNTER)
    return _call(entries, x, wq, ws, wz, bias, n, group)


torch.library.register_kernel("dope::w4_linear", "privateuseone", _w4_linear_dope)
