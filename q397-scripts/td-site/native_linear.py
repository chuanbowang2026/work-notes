"""线性层走原生算子库（dopekern）：查提供者表选 kernel，不收的形状照旧走 FlagGems 的打包入口。

**谁来定走不走**：提供者表（族 ``linear``，``torch_dope.providers.lookup``；表由板上 A / B 的实测生成、
带出处），这里不另写判据。表里是 native 就发它写的 kernel；表里是 triton、没有这一档、行数不在档里、
带偏置、``out`` 的列不连续或行距对不齐、打包版式或类型对不上、拿不到件，都落回 FlagGems（``mm_packed`` /
``addmm_packed``），按原因计数（:func:`stats`）。``TORCH_DOPE_NATIVE=off`` 时不查表、不计数，与接线之前
逐位相同；``only`` 时表里有、却拿不到件，由 :mod:`torch_dope.dopekern` 抛 ``NativeUnavailable``，这里不吞。
**没有这一族的表文件就是表里什么都没有：每一步都是现行的那一次 ``mm_packed(rows, wp, n)``。**

**键**（与注意力同一套机制，档名规则在 ``providers.TIERS``）：tier ``k{K}_n{N}``（K 输入维、N 输出维，
张量并行切分后、打包补齐后的那一份）；dtype ``bf16``；layout ``panel``（FlagGems 的
``[K / 64, N / 512 · 8, 64, 64]``，就是 dopekern 线性层 ``w`` 的版式）；rows：解码是整数档
``1 2 4 8 12 16``（向量模式 1、2、4、8，矩阵模式 12、16），预填是字符串 ``pf``（行数不小于
:data:`PREFILL_MIN_ROWS`，带尾的不小于 :data:`PREFILL_TAIL_MIN_ROWS`）。值是 kernel 名，写法写在名字里
（``linear_fgp_r1_k4096``、``linear_fgpt_r16_k4096``、``linear_fgpp_k4096``）。

**实参表**（照 dopekern 的 SPEC）：解码 ``(x, w, y, n, ld)``，预填 ``(x, w, y, rows, n, ld)``；
指针取张量的设备地址，``ld`` 是 ``y`` 的行距（元素数）。``out=`` 是更宽结果的列切片时（张量并行
写整宽结果的那几列、每颗芯粒一段的那一块）就是它的行距，不多一次拷贝；没给 ``out``、连续或只有一行时
就是 ``n``。``out`` 的列要连续，多行时行距的字节数要是 64 的倍数，不然不收（:data:`OUT_STRIDE`）。

**一次调用恰好一次发射**（``one_launch=True``，张量并行的成组发射里用）：带尾的预填要两次发射，
整段照旧走 FlagGems（计入 ``tail_one_launch``）。:func:`mm_kernel` 只查表、不碰张量与设备，
回 :func:`mm` 会发的原生件名（走 FlagGems 回 ``None``）：成组发射按它给各颗芯粒分组
（同一个件就是同一份镜像）。

**预填行数不是 16 的倍数**：前 ``16 ⌊M / 16⌋`` 行走预填 kernel，尾部 ``M mod 16`` 行（输入与输出的尾部
视图，指针偏移）照旧走 FlagGems 一次（计入 ``tail_triton``）。整批与 Triton 逐字节相同（每一行的运算
序列一样），拆开不改数。

发射走 ``dopekern.launch_kernel``（取计划、按记录原文缓存镜像、经设备层发射，录图与 Triton 件同一套）。

**gate_up 带 SiLU 乘门**（:func:`gate_up_silu_packed`）：FlagGems ``gate_up_silu_packed(a, wp, n13)`` 的
同签名替身，调用方把那个入口当 ``fallback`` 交进来。同一张表，写法 ``gate_up_silu``，tier ``gus_k{K}_n{n13}``
（n13 是 gate 与 up 合起来的宽，gate 是打包权重的前一半列）；rows 只有解码的整数档；值是
``linear_fgps_r<行数>_k<K>``（1、2、4、8 行）或 ``linear_fgpts_r<行数>_k<K>``（12、16 行），
实参 ``(x, w, y, wo)``，回 ``[M, wo]``（wo = n13 / 2，要是 256 的倍数）。表里不是 native、形态不收、
拿不到件、被拒都用原实参调 ``fallback``，按原因计数。**CPU 张量不问原生**：不查表、不计数，直接调 ``fallback``
（调用方的参照与不碰设备的场景不随环境里装没装原生库变）。
"""

from __future__ import annotations

import logging
from typing import Any

import torch

from torch_dope import _options, dopekern, providers

__all__ = [
    "BIAS",
    "DECODE_ROWS",
    "DTYPE",
    "FAMILY",
    "LAYOUT",
    "KERNEL_MISSING",
    "LIBRARY_MISSING",
    "NO_ENTRY",
    "OUT_STRIDE",
    "PREFILL",
    "PREFILL_MIN_ROWS",
    "PREFILL_TAIL_MIN_ROWS",
    "REJECTED",
    "ROWS_NOT_TIER",
    "TABLE_TRITON",
    "SHAPE",
    "TAIL_TRITON",
    "TAIL_ONE_LAUNCH",
    "gate_up_silu_packed",
    "launchable",
    "mm",
    "mm_kernel",
    "reset",
    "stats",
]

FAMILY = "linear"
#: gate_up 带 SiLU 乘门的写法名（表里 tier 是 ``gus_k{K}_n{n13}``）
GATE_UP_SILU = "gate_up_silu"
#: gate_up 带 SiLU 的件按 256 列一块分 gate、up 两半：一半的宽要是它的倍数
SILU_BLOCK = 256
TABLE_DTYPE = "bf16"
TABLE_LAYOUT = "panel"

#: 解码的整数行数档：向量模式 1、2、4、8，矩阵模式 12、16（dopekern 的 linear_fgp_r* / linear_fgpt_r*）。
DECODE_ROWS = (1, 2, 4, 8, 12, 16)
#: 预填的 rows 键（字符串档）。
PREFILL = "pf"
#: 预填 kernel 一个 m 块的行数：它的行数实参是 16 的倍数。
M_BLOCK = 16
#: 行数不小于它才走预填（17 到它减一的行数照旧走 FlagGems）；由板上的行数阶梯实测定，不用模拟选。
#: 原生 ÷ Triton（qkv、gate_up、o_proj、down，单芯粒同窗）：32 行 0.95 到 1.00，
#: 64 行 0.96 到 1.13（Triton 一个 64 行的块正好装满）；80 行起 Triton 要两个块：
#: 80 行 0.58 到 0.67，96、112、128 行 0.60 到 0.81，2048 行 0.33 到 0.48。
#: 16 行落在解码档（矩阵模式的件，0.92 到 0.97），不走这里。
PREFILL_MIN_ROWS = 80
#: 行数不是 16 的倍数（带尾）时要不小于它：尾部那一次 FlagGems 的发射再读一遍权重
#: （约 0.3 到 1.6 ms，随形状），行数少时抵掉原生件的收益。实测：72 行（尾 8 行）o_proj 0.97，
#: 120 行 o_proj 1.11、down 1.01（都输或贴边）；129 到 264 行（尾 1、8、15 行）四个形状
#: 都在 0.89 以下，1000 行（尾 8 行）0.38 到 0.53。
PREFILL_TAIL_MIN_ROWS = 129

#: 不走原生的原因：共用的 ASCII 键（原因集合与中文说明在 ``providers.REASONS``）。
TABLE_TRITON = providers.reason(FAMILY, "table_triton")
NO_ENTRY = providers.reason(FAMILY, "no_entry")
ROWS_NOT_TIER = providers.reason(FAMILY, "rows_not_tier")
BIAS = providers.reason(FAMILY, "bias")
DTYPE = providers.reason(FAMILY, "dtype")
LAYOUT = providers.reason(FAMILY, "layout")
OUT_STRIDE = providers.reason(FAMILY, "out_stride")
LIBRARY_MISSING = providers.reason(FAMILY, "library_missing")
KERNEL_MISSING = providers.reason(FAMILY, "kernel_missing")
REJECTED = providers.reason(FAMILY, "rejected")
TAIL_TRITON = providers.reason(FAMILY, "tail_triton")
TAIL_ONE_LAUNCH = providers.reason(FAMILY, "tail_one_launch")
SHAPE = providers.reason(FAMILY, "shape")

#: 设备层在碰设备之前给出的拒绝码（同 vllm-dope 注意力的 PRECONDITION_CODES）：
#: 这一次落回是对的，发射没有发生，下次照样试。
PRECONDITION_CODES = frozenset(
    {
        "abi_mismatch",
        "image_rejected",
        "precondition_failed",
        "grid_mismatch",
        "out_of_bounds",
        "misaligned",
        "aliased_write",
        "unknown_pointer",
        "scalar_out_of_range",
        "stride_invalid",
        "bad_csr",
    }
)

logger = logging.getLogger(__name__)

_stats = providers.NativeStats(FAMILY, logger=logger)


def reset() -> None:
    """清零账。"""
    _stats.reset()


def stats() -> dict[str, Any]:
    """账（拷贝）：``{"runs": {kernel: 次数}, "skipped": {键: 次数}}``，键见 ``providers.REASONS``。"""
    return _stats.snapshot()


def _skip(reason: str) -> None:
    """``reason`` 是本模块的原因键常量（``native:linear.<原因>``）。"""
    _stats.skip(reason.rsplit(".", 1)[1])


def _is_launch_rejection(error: BaseException) -> bool:
    """设备层在发射前拒了这一次的实参（按类名认，类在核心里）：设备没被碰过。"""
    return type(error).__name__ == "Rejected" and getattr(error, "code", None) in PRECONDITION_CODES


def _vendor(entries: dict, rows: torch.Tensor, wp: torch.Tensor, bias: torch.Tensor | None, n: int, out):
    """现行的那条路：mm_packed(rows, wp, n) 或 addmm_packed(bias, rows, wp, n)；带 out 才多一个关键字。"""
    if bias is not None:
        return entries["addmm_packed"](bias, rows, wp, n)
    if out is None:
        return entries["mm_packed"](rows, wp, n)
    return entries["mm_packed"](rows, wp, n, out=out)


def _plan(rows, wp, bias, n, out, mode, *, one_launch: bool = False):
    """``(原因, None)``（不走原生）或 ``(None, (kernel 名, 预填吗, 原生那部分的行数))``。"""
    from torch_dope import packed

    if bias is not None:
        return BIAS, None
    bf16 = torch.bfloat16
    if rows.dtype != bf16 or wp.dtype != bf16 or (out is not None and out.dtype != bf16):
        return DTYPE, None
    m, k = rows.shape
    if m == 0:
        return None, None
    if not rows.is_contiguous() or not wp.is_contiguous() or tuple(wp.shape) != packed.panel_shape(n, k):
        return LAYOUT, None
    if out is not None and not _out_ok(out, m, n):
        return OUT_STRIDE, None
    return _choose(m, k, n, mode, one_launch=one_launch)


def _out_ok(out: torch.Tensor, m: int, n: int) -> bool:
    """``out`` 收不收：形状 ``[m, n]``、列连续；多行时行距不小于 ``n``、字节数是 64 的倍数。"""
    if tuple(out.shape) != (m, n) or (n > 1 and out.stride(1) != 1):
        return False
    return m <= 1 or (out.stride(0) >= n and out.stride(0) * out.element_size() % 64 == 0)


def _choose(m: int, k: int, n: int, mode: str, *, one_launch: bool):
    """只按行数与表定：``(原因, None)`` 或 ``(None, (kernel 名, 预填吗, 原生那部分的行数))``。"""
    if m in DECODE_ROWS:
        key, main = m, m
    elif m >= PREFILL_MIN_ROWS and (m % M_BLOCK == 0 or m >= PREFILL_TAIL_MIN_ROWS):
        key, main = PREFILL, m - m % M_BLOCK
    else:
        return ROWS_NOT_TIER, None
    choice = providers.lookup(
        FAMILY,
        tier=providers.tier_for(FAMILY, "linear", k=k, n=n),
        dtype=TABLE_DTYPE,
        layout=TABLE_LAYOUT,
        rows=key,
        mode=mode,
    )
    if choice is None:
        return NO_ENTRY, None
    if choice.provider != "native":
        return TABLE_TRITON, None
    if one_launch and main < m:
        return TAIL_ONE_LAUNCH, None
    return None, (choice.kernel, key == PREFILL, main)


#: 环境里这一版没有 K 全运行期的件（上游后来才加）：空元组，startswith 恒为假
RUNTIME_K: tuple[str, ...] = ()


def _values(kernel: str, prefill: bool, pointers: tuple[int, int, int], rows: int, n: int, ld: int, k: int) -> list[int]:
    """发 ``kernel`` 的实参（模块文档「实参表」）：解码 ``(x, w, y, n, ld)``，预填 ``(x, w, y, rows, n, ld)``，K 全运行期的件再加 ``k``。"""
    values = list(pointers) + ([rows, n] if prefill else [n]) + [ld]
    if kernel.startswith(RUNTIME_K):
        values.append(k)  # k：K 全运行期的件把输入宽当实参
    return values


def launchable(kernel: str, *, prefill: bool, n: int, k: int) -> str | None:
    """``kernel`` 在这个环境里发不发得出（只取计划、不碰设备）：发得出回 ``None``，否则回一句话。

    给上层在打包之前判（vllm-dope 的窄层预打包：表里有原生档、件却发不出的层不打包，照旧走 ``F.linear``）。
    没有库、库里没有这个件、实参个数与件的 ABI 记录不配（装的 dopekern 不是本包钉的那一版）、取计划被拒，都算发不出。
    """
    lib = dopekern._library()
    if lib is None:
        return f"{kernel}：没有 libdopekern"
    if kernel not in lib.kernels():
        return f"{kernel}：{lib.version} 里没有这个件"
    probe = 1 << 28  # 计划只核实参的个数与取值范围：指针给一个 64 B 对齐的假地址
    values = _values(kernel, prefill, (probe, probe, probe), PREFILL_MIN_ROWS, n, n, k)
    want = dopekern.arity(kernel)
    if want != len(values):
        return f"{kernel}：ABI 记录要 {want} 个实参、接线给 {len(values)} 个：装的 {lib.version} 与本包钉的 dopekern 不配"
    try:
        lib.plan(kernel, values)
    except dopekern.DopekernError as error:
        return f"{kernel}：{lib.version} 取计划被拒：{error}"
    return None


def mm_kernel(m: int, k: int, n: int, *, one_launch: bool = True) -> str | None:
    """:func:`mm` 对 ``m`` 行、输入宽 ``k``、输出宽 ``n`` 会发的原生件名，走 FlagGems 回 ``None``。

    走 FlagGems：开关关着、表里没有或是 triton、行数不在档里、带尾且 ``one_launch``。只查表，
    不碰张量与设备、不计数；``out`` 的行距对不齐时 :func:`mm` 还会落回，调用方自己保证对齐。
    """
    mode = _options.native_mode()
    if mode == "off" or m == 0:
        return None
    _reason, plan = _choose(m, k, n, mode, one_launch=one_launch)
    return None if plan is None else plan[0]


def mm(
    entries: dict,
    rows: torch.Tensor,
    wp: torch.Tensor,
    bias: torch.Tensor | None,
    n: int,
    *,
    out=None,
    one_launch: bool = False,
):
    """mm_packed / addmm_packed 的替身：表里是 native 就发 dopekern 的 kernel，别的走 entries（FlagGems）。

    ``rows`` 是二维 ``[行数, K]``，``wp`` 是打包权重，``n`` 是（补齐后的）输出宽；``out`` 给了就写进它
    （回 ``out``，可以是更宽结果的列切片），否则回新张量。``one_launch``：这一次调用恰好一次发射
    （带尾的预填整段走 FlagGems）。
    """
    mode = _options.native_mode()
    if mode == "off":
        return _vendor(entries, rows, wp, bias, n, out)
    reason, plan = _plan(rows, wp, bias, n, out, mode, one_launch=one_launch)
    if plan is None:
        if reason is not None:
            _skip(reason)
        return _vendor(entries, rows, wp, bias, n, out)
    kernel, prefill, main = plan
    m = rows.shape[0]
    target = out if out is not None else torch.empty((m, n), dtype=rows.dtype, device=rows.device)
    values = _values(
        kernel,
        prefill,
        (rows.data_ptr(), wp.data_ptr(), target.data_ptr()),
        main,
        n,
        target.stride(0) if m > 1 else n,  # ld：y 的行距（一行时用不上，给 n）
        rows.shape[1],
    )
    try:
        launched = dopekern.launch_kernel(kernel, values)
    except Exception as error:
        if not _is_launch_rejection(error):
            raise
        _skip(REJECTED)
        return _vendor(entries, rows, wp, bias, n, out)
    if not launched:
        _skip(KERNEL_MISSING if dopekern.available() else LIBRARY_MISSING)
        return _vendor(entries, rows, wp, bias, n, out)
    _stats.ran(kernel)
    if main < m:  # 预填的尾部：输入、输出的尾部视图，照旧走 FlagGems 一次
        entries["mm_packed"](rows[main:], wp, n, out=target[main:])
        _skip(TAIL_TRITON)
    return target


def _plan_silu(rows: torch.Tensor, wp: torch.Tensor, n13: int, mode: str):
    """``(原因, None)``（不走原生）或 ``(None, kernel 名)``。"""
    from torch_dope import packed

    bf16 = torch.bfloat16
    if rows.dtype != bf16 or wp.dtype != bf16:
        return DTYPE, None
    if rows.dim() != 2:
        return LAYOUT, None
    m, k = rows.shape
    if m == 0:
        return None, None
    if n13 <= 0 or n13 % 2 or (n13 // 2) % SILU_BLOCK:
        return SHAPE, None
    if not rows.is_contiguous() or not wp.is_contiguous() or tuple(wp.shape) != packed.panel_shape(n13, k):
        return LAYOUT, None
    if m not in DECODE_ROWS:
        return ROWS_NOT_TIER, None
    choice = providers.lookup(
        FAMILY,
        tier=providers.tier_for(FAMILY, GATE_UP_SILU, k=k, n=n13),
        dtype=TABLE_DTYPE,
        layout=TABLE_LAYOUT,
        rows=m,
        mode=mode,
    )
    if choice is None:
        return NO_ENTRY, None
    if choice.provider != "native":
        return TABLE_TRITON, None
    return None, choice.kernel


def gate_up_silu_packed(a: torch.Tensor, wp: torch.Tensor, n13: int, *, fallback):
    """FlagGems ``gate_up_silu_packed(a, wp, n13)`` 的替身。

    表里是 native 就发 dopekern 的 gate_up 带 SiLU 的件，别的用原实参调 ``fallback``。
    ``a`` 是二维 ``[M, K]``，回 ``[M, n13 // 2]``。
    """
    mode = _options.native_mode()
    if mode == "off" or a.device.type == "cpu":
        return fallback(a, wp, n13)
    reason, kernel = _plan_silu(a, wp, n13, mode)
    if kernel is None:
        if reason is not None:
            _skip(reason)
        return fallback(a, wp, n13)
    wo = n13 // 2
    out = torch.empty((a.shape[0], wo), dtype=a.dtype, device=a.device)
    try:
        launched = dopekern.launch_kernel(kernel, [a.data_ptr(), wp.data_ptr(), out.data_ptr(), wo])
    except Exception as error:
        if not _is_launch_rejection(error):
            raise
        _skip(REJECTED)
        return fallback(a, wp, n13)
    if not launched:
        _skip(KERNEL_MISSING if dopekern.available() else LIBRARY_MISSING)
        return fallback(a, wp, n13)
    _stats.ran(kernel)
    return out
