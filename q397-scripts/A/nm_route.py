"""MoE 走原生算子库（dopekern 的 kernels-moe）：路由与专家各查提供者表选件，不收的照旧走调用方现在那条路。

**两个入口**：

- :func:`route`：vLLM 的 ``topk_softmax``（logits ⇒ 权重、专家号、``token_expert_indices``）。
  vllm-dope 的设备实现先问它，回 ``True`` 就是三张输出已经写好；回 ``False`` 照旧发它自己的 Triton 件。
  原生件与那份 Triton 件逐元素同一串运算，三张输出逐字节相同（dopekern 的门禁里有对照），
  所以两条路可以逐次混用。
- :func:`experts`：``dope::packed_moe`` 的设备实现先问它，回输出张量就是算完了；回 ``None`` 照旧调 FlagGems 的
  ``moe_packed``。至多 16 个 token 走解码的两件（gate_up 带 SiLU 乘门，down 带加权求和，按专家去重）；
  更多走预填的三件：路由先在主机上按专家排好序（:func:`align`，与 FlagGems 预填那条的 ``moe_align`` 逐项相同；
  每层一次小同步，录图时不走），再发按位置收行的 gate_up、down、按 place 收行的加权求和。
  设备上排序（dopekern 的 ``moe_align``，不读回主机、录得进图）只在板上比主机排序端到端快的档走
  （``DEVICE_SORT_FASTER``：基数排序那版 E128 T64 档约 67 µs、T256 档约 88 µs，
  主机排序端到端 T32–64 约 106–129 µs、T128 / T256 约 136 / 160 µs）。
  录图的步缺省开（``DEVICE_SORT_CAPTURE``）：这些档在设备上排、录进图，别的档照旧落回现行路径；
  不录图的步缺省关（``DEVICE_SORT_EAGER``：提供者表的预填行按主机排序的端到端比）。
  与 FlagGems 路线 B 逐元素同序，结果逐字节相同。

**谁来定走不走**：提供者表（族 ``moe``，``providers.lookup``；表由板上 A / B 的实测生成、带出处），
这里不另写判据。

**键**（档名规则在 ``providers.TIERS["moe"]``）：

- 路由：tier ``route_softmax_e{专家数}_k{k}``，dtype ``bf16``（logits），layout ``rows``，
  rows 是 token 档（``le1`` … ``le2048``、``gt2048``，同 ``native_fused.token_bucket``）；值是件名
  ``moe_route_sm_e{e}_k{k}``，``renormalize`` 是件的运行期实参。
- 专家：tier ``experts_h{隐藏宽}_i{中间宽}_e{专家数}_k{k}``，dtype ``bf16``，
  layout ``panel64``（FlagGems 的打包版式）。解码：rows 是这一步的 token 数，
  只认 1、2、4、8、16（件按行数特化，不补行）；值是配方名 ``moe_dec_k{h}_i{i}``：
  按行数 M 换成 ``moe_gu_r{M}_t{k}_k{h}`` 与 ``moe_dn_r{M}_t{k}_k{i}`` 两件，
  暂存（act、槽表、ysc）每次现开。
  预填（多于 16 个 token）：rows 是 token 档（``le32`` … ``gt2048``，同路由），
  值是配方名 ``moe_pf_k{h}_i{i}``：换成 ``moe_gup_k{h}``、``moe_dnp_k{i}``、``moe_comb_h{h}_k{k}`` 三件，
  表（位置表、专家表、按每 16 个 token 一组转置的 place）在主机上排好、上设备，暂存（act、ys）每次现开；
  token 数补到 16 的倍数给加权求和（补的 token 权重 0、位置 0，结果不要）。

**不走原生的原因**（键 ``native:moe.<原因>``；名字与说明在 ``providers.REASONS``）：

- ``table_triton`` / ``no_entry``：表里是 triton / 没有这一键；
- ``dtype``：logits、激活、权重不是 bf16，路由权重不是 f32，专家号或 tei 不是 int32；
- ``layout``：logits 的最内一维不连续或行距不是 64 B 的倍数；激活不连续；专家表不是 5 维的打包版式；
- ``shape``：专家的中间宽、隐藏宽不在件的范围里（两者要是 256 的倍数，隐藏宽至多 4096），
  或 n2 不是隐藏宽；预填时 token 数多于 ``PF_TOKENS``、位置数多于 ``PF_PLACES``；
- ``tables``：三张路由输出或专家号、路由权重不是从头连续的 ``[T, k]``，或指针不是 64 B 对齐；
  预填时专家号出了 ``[0, E)``（排不了序，FlagGems 那条照样拒）；
- ``capturing``：预填的排序要读回主机，录图时不走（落回的那条同样要读回，由它报）；
- ``route_kind``：路由带偏置（``FusedTopKBiasRouter``），原生件还没有这一种；
- ``bias``：专家带偏置；``rows_not_tier``：专家这一步的 token 数不是 1、2、4、8、16；
- ``library_missing`` / ``kernel_missing`` / ``rejected``：同各族。

``TORCH_DOPE_NATIVE=off`` 时不查表、不计数，两个入口都直接回「不走」。空的一步直接回「不走」、不计数。
每个件第一次发时记一行 INFO「原生算子库：首次发 <件>」。

**板内张量并行切开的专家（分段发射）**：vllm-dope 的 ``tp_moe`` 把一层专家按每颗芯粒切开
（gate_up 按中间维、down 按隐藏宽；FlagGems ``pack_experts_cut`` 的切开的表，N 不补到 512），
gate_up 与 down 之间插一次交换（XE1）、down 之后再一次（XE2）。:func:`tp_plan` 定这一层这一步
走不走原生、走哪几件（op ``tp_experts``，原因同上）；之后每段一次发射（成组发射里每颗一次）：

- 解码（token 数 1、2、4、8，件按行数特化；k = 10 没有 16 行的档）：
  :func:`tp_gate_up`（``moe_gu_r{M}_t{k}_k{H}_i{I_c}``：按专家去重，写 ``[R, M, I_c]``——按槽排、
  每槽 M 行，这就是交换的那一块）与 :func:`tp_down`（``moe_dn_r{M}_t{k}_k{I}_n{n2_c}``：
  读交换后的 ``[R, M, I]``、写 ``[M, n2_c]``）；槽表 ``tab`` 由 gate_up 写、down 读（每颗各一份）；
- 预填（别的 token 数，不录图）：路由在主机上排好序（:func:`tp_prefill_tables`，
  表经主机写只到 chip0，调用方广播），:func:`tp_gup`（``moe_gup_k{H}_i{I_c}``，写 ``[P, I_c]``）、
  :func:`tp_dnp`（``moe_dnp_k{I}_n{n2_c}``）、:func:`tp_comb`（``moe_comb_h{n2_c}_k{k}``，
  token 数补到 16 的倍数）。

FP8（W8A16、块 scale，``tp_plan(kind="fp8")``；W8A8 是 ``kind="w8a8"``、件名带 ``_w8``）：同样几段，件名带 ``_fp8``（加权求和共用），gate_up、down
另收摊开的 f32 scale（各段的 ``w13s``、``w2s``）。

每一列的运算序列与单芯粒逐元素相同（列块只决定哪一块里算哪几列），切开再拼回来与单芯粒的
``moe_packed`` 逐位相同。**不查提供者表**：表由板上 A / B 生成（``tools/gen_providers.py``，
不手写），切开的专家还没有板上数据；走不走只看件在不在（``dopekern.has_kernel``：成组发射
要在开组之前就知道）与形状、版式合不合，``TORCH_DOPE_NATIVE=off`` 照样不走。
"""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass
from typing import Any

import torch

from torch_dope import _options, _streams, dopekern, providers
from torch_dope.native_fused import PRECONDITION_CODES, token_bucket

__all__ = [
    "FAMILY",
    "REASONS",
    "ROWS",
    "TP_ROWS",
    "TP_ROWS_W8",
    "TpPlan",
    "TpTables",
    "align",
    "experts",
    "place_groups",
    "reset",
    "route",
    "stats",
    "tp_comb",
    "tp_dnp",
    "tp_down",
    "tp_down_blocked",
    "tp_gate_up",
    "tp_gup",
    "tp_plan",
    "tp_prefill_tables",
]

FAMILY = "moe"
TABLE_DTYPE = "bf16"
ROUTE_LAYOUT = "rows"
EXPERTS_LAYOUT = "panel64"

TABLE_TRITON = "table_triton"
NO_ENTRY = "no_entry"
DTYPE = "dtype"
LAYOUT = "layout"
SHAPE = "shape"
TABLES = "tables"
ROUTE_KIND = "route_kind"
BIAS = "bias"
ROWS_NOT_TIER = "rows_not_tier"
CAPTURING = "capturing"
LIBRARY_MISSING = "library_missing"
KERNEL_MISSING = "kernel_missing"
REJECTED = "rejected"
#: 本族用到的原因（名字与中文说明都在 ``providers.REASONS``）。
REASONS = (
    TABLE_TRITON,
    NO_ENTRY,
    DTYPE,
    LAYOUT,
    SHAPE,
    TABLES,
    ROUTE_KIND,
    BIAS,
    ROWS_NOT_TIER,
    CAPTURING,
    LIBRARY_MISSING,
    KERNEL_MISSING,
    REJECTED,
)

#: 专家两件按 token 数特化的档（解码；件里 x、out 恰好这么多行）。
ROWS = (1, 2, 4, 8, 16)
#: 指针实参的对齐（字节）。
ALIGN = 64
#: 专家两件的列块宽：中间宽、隐藏宽要是它的倍数；down 的加权求和每核至多 2048 列，所以隐藏宽至多 4096。
COLS = 256
MAX_HIDDEN = 4096

_RECIPE = re.compile(r"moe_dec_k(\d+)_i(\d+)")
_PF_RECIPE = re.compile(r"moe_pf_k(\d+)_i(\d+)")
#: 预填一块的行数（TU 一次 16 行）：一块属于一个专家，加权求和每 16 个 token 一组。
PF_RB = 16
#: 预填 gate_up 把 x 当表收行、加权求和把 ys 当表收行，表的行数上限
#: （同 dopekern kernels-moe 的 PF_TOKENS、PF_PLACES）。
PF_TOKENS = 1 << 16
PF_PLACES = 1 << 20
#: 设备排序的 token 数档（dopekern 的 ``moe_align_e{E}_t{TMAX}``）：开关开着、T 不超过某一档、件在，
#: 就在设备上排（不读回主机，录得进图）；更多照旧在主机上排。
ALIGN_TMAX = (64, 256)
#: 设备排序在板上比主机排序端到端快的档：(专家数, TMAX)。开关开着也只在这些档里走设备排序。
#: 依据（11.88，F 固件）：主机排序端到端（x86 单线程排序 + 一次读回 + 三张表上传）
#: E128 T32 / T64 / T128 / T256 是 122.7 / 129.1 / 136.0 / 160.1 µs，E32 T32 / T64 是 105.6 / 112.1 µs。
#: moe_align 每层：基数排序那版 E128 T64 档 67.3 µs、T256 档 87.2–88.0 µs
#: （乱序、一半 token 同组、都选最后 8 个专家三种输入）；E32 T64 档排序法那版就是 95.0 µs（基数排序更快）。
#: E32 的 T256 档板上没量过，不收。
DEVICE_SORT_FASTER = frozenset({(128, 64), (32, 64), (128, 256)})
#: 录图时走设备排序（只在 ``DEVICE_SORT_FASTER`` 的档里）：录图的步不能读回主机，这些档在设备上排、录进图；
#: 别的档照旧不走原生（落回现行路径，记 capturing）。
DEVICE_SORT_CAPTURE = True
#: 不录图的步也走设备排序（同样只在 ``DEVICE_SORT_FASTER`` 的档里）。缺省关：
#: 提供者表的预填行是按主机排序的端到端比的，开它要连表一起重出。
DEVICE_SORT_EAGER = False

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_STATS = providers.NativeStats(FAMILY, logger=logger)
_by_op: dict[str, dict[str, int]] = {}
_choices: dict[tuple, providers.Choice | None] = {}
_MISS = object()


def reason_key(reason: str) -> str:
    """账里的键：``native:moe.<原因>``。"""
    return providers.reason(FAMILY, reason)


def reset() -> None:
    """清零账，丢掉查表的缓存（换了表、测试换了 TABLE_DIR 之后用）。"""
    _STATS.reset()
    with _lock:
        _by_op.clear()
        _choices.clear()


def stats() -> dict[str, Any]:
    """账（拷贝）。

    ``runs`` 按件、``skipped`` 按原因键（同 ``providers.NativeStats``），
    ``by_op`` 按入口（route、experts）再拆一份。
    """
    with _lock:
        by_op = {op: dict(reasons) for op, reasons in _by_op.items()}
    return {**_STATS.snapshot(), "by_op": by_op}


def route_kernel(experts: int, topk: int) -> str:
    return f"moe_route_sm_e{experts}_k{topk}"


def expert_kernels(recipe: str, rows: int, topk: int) -> tuple[str, str]:
    """配方名 ⇒（gate_up 件，down 件）。"""
    m = _RECIPE.fullmatch(recipe)
    if m is None:
        raise providers.ProviderTableError(
            f"提供者表 {FAMILY}：专家的配方 {recipe!r} 认不得（要 moe_dec_k<H>_i<I>）"
        )
    return f"moe_gu_r{rows}_t{topk}_k{m[1]}", f"moe_dn_r{rows}_t{topk}_k{m[2]}"


def prefill_kernels(recipe: str, topk: int) -> tuple[str, str, str]:
    """预填的配方名 ⇒（gate_up 件，down 件，加权求和件）。"""
    m = _PF_RECIPE.fullmatch(recipe)
    if m is None:
        raise providers.ProviderTableError(
            f"提供者表 {FAMILY}：预填专家的配方 {recipe!r} 认不得（要 moe_pf_k<H>_i<I>）"
        )
    return f"moe_gup_k{m[1]}", f"moe_dnp_k{m[2]}", f"moe_comb_h{m[1]}_k{topk}"


def align(ids: torch.Tensor, experts: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """主机排序（FlagGems 路线 B 预填那条的 ``moe_align``）：``[T, k]`` 的专家号排成「一块 16 行一个专家」。

    专家号是主机上的整数张量。

    回 ``(src [P], etab [E, 2], place [T, k], P)``（主机上的 int32 张量）：src[p] 是第 p 个位置取 x 的哪一行
    （同一个专家里按路由次序，补齐的位置放这个专家第一条路由的 token）；etab[e] 是专家 e 的（首块，块数），
    没有路由的专家块数为 0、首块接着前面的；place[t, kk] 是这条路由落在哪个位置。专家号要在 ``[0, E)`` 里。
    在 CPU 上用 torch 算（numpy 只是测试依赖，运行时不用）。
    """
    tokens, topk = (int(n) for n in ids.shape)
    flat = ids.reshape(-1).to(torch.int64)
    counts = torch.bincount(flat, minlength=experts)
    blocks = (counts + PF_RB - 1) // PF_RB
    first = torch.zeros(experts, dtype=torch.int64)
    first[1:] = torch.cumsum(blocks, 0)[:-1]
    places = int(blocks.sum()) * PF_RB
    order = torch.argsort(flat, stable=True)
    by_expert = flat[order]
    start = torch.zeros(experts, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)[:-1]
    pos = first[by_expert] * PF_RB + (torch.arange(flat.numel()) - start[by_expert])
    place = torch.empty(flat.numel(), dtype=torch.int32)
    place[order] = pos.to(torch.int32)
    src = torch.empty(places, dtype=torch.int32)
    src[pos] = (order // topk).to(torch.int32)
    # 补齐的位置放这个专家第一条路由的 token（同 FlagGems 的 moe_align：token_of[:1]）：读得到，算出来没人要
    pad = torch.ones(places, dtype=torch.bool)
    pad[pos] = False
    expert_of = torch.repeat_interleave(torch.arange(experts), blocks * PF_RB)
    src[pad] = src[first[expert_of[pad]] * PF_RB]
    etab = torch.stack([first, blocks], dim=1).to(torch.int32)
    return src, etab, place.reshape(tokens, topk), places


def align_kernel(experts: int, tmax: int) -> str:
    return f"moe_align_e{experts}_t{tmax}"


def pmax(experts: int, tmax: int, topk: int) -> int:
    """设备排序的位置数上界（同 dopekern 的 ``moe_pmax!``）：每个专家至多补 15 行，补到 128 的倍数。"""
    routes = tmax * topk
    return (routes + 15 * min(experts, routes) + 127) // 128 * 128


def _device_sort_tier(tokens: int, experts: int) -> int | None:
    """T 落在哪一档设备排序、且这一档的件发得出（库认识、假后端上有参照）。

    不在档里或件不在回 ``None``（走主机排序）。
    """
    tmax = next((t for t in ALIGN_TMAX if tokens <= t), None)
    if tmax is None:
        return None
    try:
        return tmax if dopekern.has_kernel(align_kernel(experts, tmax), mode="auto") else None
    except Exception:  # noqa: BLE001 — 设备没开（主机上的单测）等：当作件不在，走主机排序
        return None


def place_groups(place: torch.Tensor, padded: int) -> torch.Tensor:
    """``place [T, k]`` 补到 ``padded``（16 的倍数）个 token，按每 16 个一组转置成 ``[G, k, 16]``。

    补的 token 位置是 0（加权求和照算、结果不要）。
    """
    tokens, topk = (int(n) for n in place.shape)
    full = torch.zeros((padded, topk), dtype=torch.int32)
    full[:tokens] = place
    return full.reshape(padded // PF_RB, PF_RB, topk).transpose(1, 2).contiguous()


def _skip(op: str, reason: str) -> None:
    key = reason_key(reason)
    _STATS.skip(reason)
    with _lock:
        per_op = _by_op.setdefault(op, {})
        per_op[key] = per_op.get(key, 0) + 1


def _is_launch_rejection(error: BaseException) -> bool:
    """设备层在发射前拒了这一次的实参（按类名认，类在核心里）：设备没被碰过。"""
    return type(error).__name__ == "Rejected" and getattr(error, "code", None) in PRECONDITION_CODES


def _choose(op: str, shape: dict, layout: str, rows: Any, mode: str) -> tuple[str | None, str | None]:
    """（值，None）或（None，原因）。查表的结果按键缓存（表在进程里不变；换表要 :func:`reset`）。"""
    key = (op, tuple(sorted(shape.items())), layout, rows, mode)
    with _lock:
        choice = _choices.get(key, _MISS)
    if choice is _MISS:
        choice = providers.lookup(
            FAMILY, op=op, dtype=TABLE_DTYPE, layout=layout, rows=rows, mode=mode, **shape
        )
        with _lock:
            _choices[key] = choice
    if choice is None:
        return None, NO_ENTRY
    if choice.provider != "native":
        return None, TABLE_TRITON
    return choice.kernel, None


def _launch(op: str, kernel: str, values: list[int], mode: str) -> bool:
    """发；发了回 True。拿不到件、发射前被拒回 False 并记原因；别的错原样抛。"""
    try:
        launched = dopekern.launch_kernel(kernel, values, mode=mode)
    except Exception as error:
        if not _is_launch_rejection(error):
            raise
        _skip(op, REJECTED)
        return False
    if not launched:
        _skip(op, KERNEL_MISSING if dopekern.available() else LIBRARY_MISSING)
        return False
    _STATS.ran(kernel)
    return True


def _table_ok(t: torch.Tensor, shape: tuple[int, ...], dtype: torch.dtype) -> bool:
    """路由那几张 ``[T, k]`` 的表：形状对、从头连续、64 B 对齐（dtype 另判）。"""
    return (
        tuple(t.shape) == shape
        and t.is_contiguous()
        and t.storage_offset() == 0
        and t.data_ptr() % ALIGN == 0
        and t.dtype == dtype
    )


def route(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    token_expert_indices: torch.Tensor,
    gating_output: torch.Tensor,
    renormalize: bool,
    bias: torch.Tensor | None = None,
) -> bool:
    """``topk_softmax`` 的原生路。

    写好三张输出回 ``True``；不走回 ``False``（记原因，调用方照旧发 Triton 件）。
    """
    mode = _options.native_mode()
    if mode == "off" or gating_output.dim() != 2 or gating_output.shape[0] == 0:
        return False
    op = "route_softmax"
    tokens, experts = int(gating_output.shape[0]), int(gating_output.shape[1])
    topk = int(topk_weights.shape[-1])
    if bias is not None:
        _skip(op, ROUTE_KIND)
        return False
    if (
        gating_output.dtype != torch.bfloat16
        or topk_weights.dtype != torch.float32
        or topk_ids.dtype != torch.int32
        or token_expert_indices.dtype != torch.int32
    ):
        _skip(op, DTYPE)
        return False
    row = int(gating_output.stride(0))
    if gating_output.stride(1) != 1 or (row * 2) % ALIGN or row < experts or gating_output.data_ptr() % ALIGN:
        _skip(op, LAYOUT)
        return False
    want = (tokens, topk)
    if not (
        _table_ok(topk_weights, want, torch.float32)
        and _table_ok(topk_ids, want, torch.int32)
        and _table_ok(token_expert_indices, want, torch.int32)
    ):
        _skip(op, TABLES)
        return False
    kernel, why = _choose(op, {"e": experts, "k": topk}, ROUTE_LAYOUT, token_bucket(tokens), mode)
    if kernel is None:
        _skip(op, why)
        return False
    if kernel != route_kernel(experts, topk):
        raise providers.ProviderTableError(
            f"提供者表 {FAMILY}：路由的件 {kernel!r} 认不得（要 {route_kernel(experts, topk)}）"
        )
    # 一行输出 L = k 补到 8 的倍数个 lane（dopekern moe_route_sm!）：k 是 8、16 时件直接写三张输出；
    # 别的 k（397B 的 512 选 10）
    # 一行 k 个 4 字节不是 32 B 的整倍数，件写 [3, T, L] 的暂存，再拷前 k 列（三次设备内拷贝）
    lanes = -(-topk // 8) * 8
    if lanes == topk:
        tables = (topk_weights, topk_ids, token_expert_indices)
    else:
        # 每块补到 64 B 的整倍数行（lanes = 8 时 T 补成偶数）：三块起址都 64 B 对齐，件只写前 T 行
        padded = -(-tokens * lanes * 4 // ALIGN) * ALIGN // (lanes * 4)
        scratch = torch.empty((3, padded, lanes), dtype=torch.float32, device=gating_output.device)
        tables = (
            scratch[0, :tokens],
            scratch[1, :tokens].view(torch.int32),
            scratch[2, :tokens].view(torch.int32),
        )
    values = [
        gating_output.data_ptr(),
        *(t.data_ptr() for t in tables),
        tokens,
        row,
        1 if renormalize else 0,
    ]
    if not _launch(op, kernel, values, mode):
        return False
    if lanes != topk:
        for out, table in zip((topk_weights, topk_ids, token_expert_indices), tables, strict=True):
            out.copy_(table[:, :topk])
    return True


def experts(
    x: torch.Tensor,
    w13p: torch.Tensor,
    w2p: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13_bias: torch.Tensor | None,
    w2_bias: torch.Tensor | None,
    n13: int,
    n2: int,
) -> torch.Tensor | None:
    """``dope::packed_moe`` 的原生路。

    回输出 ``[T, n2]``（bf16）；不走回 ``None``（记原因，调用方照旧调 FlagGems）。
    """
    mode = _options.native_mode()
    if mode == "off" or x.dim() != 2 or x.shape[0] == 0:
        return None
    op = "experts"
    tokens, hidden = int(x.shape[0]), int(x.shape[1])
    if w13_bias is not None or w2_bias is not None:
        _skip(op, BIAS)
        return None
    if (
        x.dtype != torch.bfloat16
        or w13p.dtype != torch.bfloat16
        or w2p.dtype != torch.bfloat16
        or topk_weights.dtype != torch.float32
        or topk_ids.dtype != torch.int32
    ):
        _skip(op, DTYPE)
        return None
    if not x.is_contiguous() or x.storage_offset() != 0 or w13p.dim() != 5 or w2p.dim() != 5:
        _skip(op, LAYOUT)
        return None
    inter, topk, count = int(n13) // 2, int(topk_ids.shape[-1]), int(w13p.shape[0])
    if (
        n13 % 2
        or n2 != hidden
        or inter % COLS
        or hidden % COLS
        or hidden > MAX_HIDDEN
        or int(w2p.shape[0]) != count
    ):
        _skip(op, SHAPE)
        return None
    want = (tokens, topk)
    if not (_table_ok(topk_weights, want, torch.float32) and _table_ok(topk_ids, want, torch.int32)):
        _skip(op, TABLES)
        return None
    if tokens > ROWS[-1]:
        return _prefill(op, x, w13p, w2p, topk_weights, topk_ids, (tokens, hidden, inter, count, topk), mode)
    if tokens not in ROWS:
        _skip(op, ROWS_NOT_TIER)
        return None
    recipe, why = _choose(op, {"h": hidden, "i": inter, "e": count, "k": topk}, EXPERTS_LAYOUT, tokens, mode)
    if recipe is None:
        _skip(op, why)
        return None
    m = _RECIPE.fullmatch(recipe)
    if m is None or (int(m[1]), int(m[2])) != (hidden, inter):
        raise providers.ProviderTableError(
            f"提供者表 {FAMILY}：专家的配方 {recipe!r} 与形状 h{hidden} i{inter} 对不上"
        )
    gu, dn = expert_kernels(recipe, tokens, topk)
    routes = tokens * topk
    device = x.device
    act = torch.empty((routes, tokens, inter), dtype=torch.bfloat16, device=device)
    tab = torch.empty(2 * (4 * routes + 16), dtype=torch.int32, device=device)
    ysc = torch.empty((routes, tokens, hidden), dtype=torch.bfloat16, device=device)
    out = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    if not _launch(
        op,
        gu,
        [x.data_ptr(), w13p.data_ptr(), topk_ids.data_ptr(), act.data_ptr(), tab.data_ptr(), count, inter],
        mode,
    ):
        return None
    dn_values = [
        act.data_ptr(),
        w2p.data_ptr(),
        tab.data_ptr(),
        topk_weights.data_ptr(),
        ysc.data_ptr(),
        out.data_ptr(),
        count,
        hidden,
    ]
    if not _launch(op, dn, dn_values, mode):
        return None
    return out


def _prefill(
    op: str,
    x: torch.Tensor,
    w13p: torch.Tensor,
    w2p: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    dims: tuple[int, int, int, int, int],
    mode: str,
) -> torch.Tensor | None:
    """预填的三件（多于 16 个 token）：主机排序、表上设备、gate_up ⇒ down ⇒ 加权求和。"""
    tokens, hidden, inter, count, topk = dims
    if tokens > PF_TOKENS:
        _skip(op, SHAPE)
        return None
    capturing = _streams.is_current_stream_capturing()
    tmax = (
        _device_sort_tier(tokens, count)
        if (DEVICE_SORT_CAPTURE if capturing else DEVICE_SORT_EAGER)
        else None
    )
    if tmax is not None and (count, tmax) not in DEVICE_SORT_FASTER:
        tmax = None  # 这一档设备排序比主机排序端到端慢
    if tmax is None and capturing:
        _skip(op, CAPTURING)
        return None
    shape = {"h": hidden, "i": inter, "e": count, "k": topk}
    recipe, why = _choose(op, shape, EXPERTS_LAYOUT, token_bucket(tokens), mode)
    if recipe is None:
        _skip(op, why)
        return None
    m = _PF_RECIPE.fullmatch(recipe)
    if m is None or (int(m[1]), int(m[2])) != (hidden, inter):
        raise providers.ProviderTableError(
            f"提供者表 {FAMILY}：预填专家的配方 {recipe!r} 与形状 h{hidden} i{inter} 对不上"
        )
    gup, dnp, comb = prefill_kernels(recipe, topk)
    padded = -(-tokens // PF_RB) * PF_RB
    device = x.device
    if tmax is not None:
        # 设备上排（不读回主机）：专家号补到 TMAX 行（补的行是 E，哪个专家也对不上），
        # 一件出 etab、位置表、按组转置的 place；
        # 位置数取上界，三件只跑 etab 里的真块
        places = pmax(count, tmax, topk)
        ids_pad = torch.full((tmax, topk), count, dtype=torch.int32, device=device)
        ids_pad[:tokens].copy_(topk_ids)
        etab_d = torch.empty(-(-2 * count // PF_RB) * PF_RB, dtype=torch.int32, device=device)
        src_d = torch.empty(places, dtype=torch.int32, device=device)
        place_d = torch.empty(tmax * topk, dtype=torch.int32, device=device)
        scr = torch.empty(2 * (2 * tmax * topk + count), dtype=torch.float32, device=device)
        sort_values = [
            ids_pad.data_ptr(),
            etab_d.data_ptr(),
            src_d.data_ptr(),
            place_d.data_ptr(),
            scr.data_ptr(),
        ]
        if not _launch(op, align_kernel(count, tmax), sort_values, mode):
            return None
        if padded == tokens:
            wts_d = topk_weights
        else:
            wts_d = torch.zeros((padded, topk), dtype=torch.float32, device=device)
            wts_d[:tokens].copy_(topk_weights)
    else:
        # 排序放主机（同 FlagGems 预填那条）：专家号读回一次，每层一次小同步
        ids = topk_ids.cpu()
        if int(ids.min()) < 0 or int(ids.max()) >= count:
            _skip(op, TABLES)
            return None
        src, etab, place, places = align(ids, count)
        if places > PF_PLACES:
            _skip(op, SHAPE)
            return None
        etab_words = torch.zeros(-(-2 * count // PF_RB) * PF_RB, dtype=torch.int32)  # 按 64 B 的整行
        etab_words[: 2 * count] = etab.reshape(-1)
        src_d = src.to(device)
        etab_d = etab_words.to(device)
        place_d = place_groups(place, padded).reshape(-1).to(device)
        if padded == tokens:
            wts_d = topk_weights
        else:
            wts = torch.zeros((padded, topk), dtype=torch.float32)
            wts[:tokens] = topk_weights.cpu()
            wts_d = wts.to(device)
    act = torch.empty((places, inter), dtype=torch.bfloat16, device=device)
    ys = torch.empty((places, hidden), dtype=torch.bfloat16, device=device)
    out = torch.empty((padded, hidden), dtype=torch.bfloat16, device=device)
    steps = (
        (
            gup,
            [
                x.data_ptr(),
                w13p.data_ptr(),
                src_d.data_ptr(),
                etab_d.data_ptr(),
                act.data_ptr(),
                tokens,
                count,
                inter,
                places,
            ],
        ),
        (dnp, [act.data_ptr(), w2p.data_ptr(), etab_d.data_ptr(), ys.data_ptr(), count, hidden, places]),
        (comb, [ys.data_ptr(), place_d.data_ptr(), wts_d.data_ptr(), out.data_ptr(), padded, places]),
    )
    for kernel, values in steps:
        if not _launch(op, kernel, values, mode):
            return None
    return out[:tokens]


# ───────────────────────── 板内张量并行切开的专家：分段发射 ─────────────────────────

TP_OP = "tp_experts"
#: 切开的专家解码分段件按 token 数特化的档
#: （k = 10 没有 16 行的档：槽表一行 160 条 docc 收不了，见 dopekern 的 tiers.rs）。
TP_ROWS = (1, 2, 4, 8)
#: W8A8 按路由排的解码件（``moe_*_w8t_*``，随行数线性涨）的档：多一个 16。
TP_ROWS_W8 = (1, 2, 4, 8, 16)
#: 每颗中间维、隐藏宽的单位：gate_up 64 列一块；down 128 列一块、两核各一块。
TP_INTER_UNIT = 64
TP_N2_UNIT = 128


def _lanes(topk: int) -> int:
    """预填加权求和读的路由权重一行几列：k 补到 8 的倍数（dopekern ``moe_comb!`` 的 TL）。"""
    return -(-topk // 8) * 8


def _rp(routes: int, topk: int) -> int:
    """槽表按几条路由排（dopekern ``moe_rp!``）：k = 8 补到 8 的倍数，别的 k 补到 16 的倍数。"""
    unit = 8 if topk == 8 else 16
    return -(-routes // unit) * unit


@dataclass(frozen=True)
class TpPlan:
    """一层切开的专家这一步怎么发（:func:`tp_plan` 定）。

    ``inter``、``n2`` 是每颗芯粒的中间维、隐藏宽，``inter_full`` 是整个中间维（down 的 K）。
    ``kernels``：解码是（gate_up，down），预填是（gate_up，down，加权求和）。
    """

    path: str
    tokens: int
    topk: int
    experts: int
    hidden: int
    inter: int
    inter_full: int
    n2: int
    kernels: tuple[str, ...]
    kind: str = "bf16"

    @property
    def routes(self) -> int:
        return self.tokens * self.topk

    @property
    def padded(self) -> int:
        """预填加权求和的 token 数（补到 16 的倍数）；解码就是 token 数。"""
        return -(-self.tokens // PF_RB) * PF_RB if self.path == "prefill" else self.tokens

    @property
    def tab_words(self) -> int:
        """解码槽表的字数（两核各 ``4 · RP + 16`` 个 i32）。"""
        return 2 * (4 * _rp(self.routes, self.topk) + 16)

    def act_rows(self, places: int = 0) -> int:
        """gate_up 写、XE1 交换的那一块的行数：解码是按槽排的 ``R · M``（W8A8 按路由排，就是 R），预填是位置数。"""
        if self.path != "decode":
            return places
        return self.routes if self.kind == "w8a8" else self.routes * self.tokens


@dataclass(frozen=True)
class TpTables:
    """预填在主机上排好序、传上设备的表（经主机写只到了 chip0：调用方在发 gate_up 之前广播）与位置数。"""

    src: torch.Tensor
    etab: torch.Tensor
    place: torch.Tensor
    wts: torch.Tensor
    places: int

    def tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.src, self.etab, self.place, self.wts)


def tp_kernel_names(
    path: str, tokens: int, topk: int, hidden: int, inter: int, inter_full: int, n2: int, kind: str = "bf16"
) -> tuple[str, ...]:
    """切开的专家用的件名（见模块文档）；FP8 的 gate_up、down 是 ``moe_*_fp8_*``（W8A8 是 ``moe_*_w8_*``），加权求和与 bf16 共用。"""
    q = {"fp8": "_fp8", "w8a8": "_w8"}.get(kind, "")
    if path == "decode" and kind == "w8a8":
        return (f"moe_gu_w8t_r{tokens}_t{topk}_k{hidden}_i{inter}", f"moe_dn_w8t_r{tokens}_t{topk}_k{inter_full}_n{n2}")
    if path == "decode":
        return (
            f"moe_gu{q}_r{tokens}_t{topk}_k{hidden}_i{inter}",
            f"moe_dn{q}_r{tokens}_t{topk}_k{inter_full}_n{n2}",
        )
    return (f"moe_gup{q}_k{hidden}_i{inter}", f"moe_dnp{q}_k{inter_full}_n{n2}", f"moe_comb_h{n2}_k{topk}")


def tp_plan(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    experts: int,
    inter: int,
    inter_full: int,
    n2: int,
    kind: str = "bf16",
) -> TpPlan | None:
    """切开的一层专家这一步走不走原生：走回 :class:`TpPlan`，不走回 ``None``（记原因，op ``tp_experts``）。

    在开成组发射之前调（几颗芯粒都发得出才走）。不查提供者表（见模块文档）。``kind`` 是 ``"bf16"`` 或
    ``"fp8"``（W8A16：E4M3 的码与每 128 个 k、每列一个的 f32 scale，FlagGems ``pack_experts_fp8`` 的版式）
    或 ``"w8a8"``（激活现场量化、码按 TU 八位块序，dopekern ``w8a8.rs`` 的版式；scale 同样是每列一个的 f32）。
    """
    mode = _options.native_mode()
    if mode == "off" or x.dim() != 2 or x.shape[0] == 0:
        return None
    op = TP_OP
    tokens, hidden = int(x.shape[0]), int(x.shape[1])
    topk = int(topk_ids.shape[-1])
    if (
        kind not in ("bf16", "fp8", "w8a8")
        or x.dtype != torch.bfloat16
        or topk_weights.dtype != torch.float32
        or topk_ids.dtype != torch.int32
    ):
        _skip(op, DTYPE)
        return None
    if not x.is_contiguous() or x.data_ptr() % ALIGN:
        _skip(op, LAYOUT)
        return None
    if (
        inter % TP_INTER_UNIT
        or n2 % TP_N2_UNIT
        or inter_full % TP_INTER_UNIT
        or hidden % TP_INTER_UNIT
        or topk > 16
        or tokens > PF_TOKENS
    ):
        _skip(op, SHAPE)
        return None
    want = (tokens, topk)
    if not (_table_ok(topk_weights, want, torch.float32) and _table_ok(topk_ids, want, torch.int32)):
        _skip(op, TABLES)
        return None
    if tokens in (TP_ROWS_W8 if kind == "w8a8" else TP_ROWS):
        path = "decode"
    elif _streams.is_current_stream_capturing():
        _skip(op, CAPTURING)  # 预填的排序要读回主机
        return None
    else:
        path = "prefill"
    kernels = tp_kernel_names(path, tokens, topk, hidden, inter, inter_full, n2, kind)
    if not all(dopekern.has_kernel(name, mode=mode) for name in kernels):
        _skip(op, KERNEL_MISSING if dopekern.available() else LIBRARY_MISSING)
        return None
    return TpPlan(
        path, tokens, topk, int(experts), hidden, int(inter), int(inter_full), int(n2), kernels, kind
    )


def _weights(plan: TpPlan, w: torch.Tensor, scales: torch.Tensor | None) -> list[int]:
    """权重的指针：bf16 是打包表一根；FP8 是码、scale 两根（scale 要是 f32、连续）。"""
    if plan.kind not in ("fp8", "w8a8"):
        return [w.data_ptr()]
    if scales is None or scales.dtype != torch.float32 or not scales.is_contiguous():
        raise ValueError("FP8 的切开的专家要 f32、连续的 scale（pack_experts_fp8 摊开的那份换成 f32）")
    return [w.data_ptr(), scales.data_ptr()]


def _tp_launch(kernel: str, values: list[int]) -> None:
    """切开的专家的一段：恰好一次发射。成组发射里发不出没有退路（组已经开了，别的芯粒可能已经发了），抛。"""
    if not _launch(TP_OP, kernel, values, _options.native_mode()):
        raise RuntimeError(f"原生算子库：切开的专家 {kernel} 在成组发射里发不出（开组前核过件在）")


def tp_gate_up(
    plan: TpPlan,
    x: torch.Tensor,
    w13: torch.Tensor,
    topk_ids: torch.Tensor,
    act: torch.Tensor,
    tab: torch.Tensor,
    w13s: torch.Tensor | None = None,
) -> None:
    """解码的 gate_up（一次发射）。

    ``act`` 是 ``[R · M, I_c]``（连续，按槽排），``tab`` 是 :attr:`TpPlan.tab_words` 个 i32；
    FP8 另给 scale ``w13s``。
    """
    if plan.kind == "w8a8":  # 按路由排：没有槽表
        _tp_launch(
            plan.kernels[0],
            [x.data_ptr(), *_weights(plan, w13, w13s), topk_ids.data_ptr(), act.data_ptr(), plan.experts, plan.inter],
        )
        return
    _tp_launch(
        plan.kernels[0],
        [
            x.data_ptr(),
            *_weights(plan, w13, w13s),
            topk_ids.data_ptr(),
            act.data_ptr(),
            tab.data_ptr(),
            plan.experts,
            plan.inter,
        ],
    )


def tp_down(
    plan: TpPlan,
    h: torch.Tensor,
    w2: torch.Tensor,
    tab: torch.Tensor,
    topk_weights: torch.Tensor,
    ysc: torch.Tensor,
    out: torch.Tensor,
    w2s: torch.Tensor | None = None,
) -> None:
    """解码的 down 带加权求和（一次发射）。

    ``h`` 是交换后的 ``[R · M, I]``，``ysc`` 是 ``[R · M, n2_c]`` 的暂存，``out`` 是 ``[M, n2_c]``（连续）；
    FP8 另给 scale ``w2s``。
    """
    _tp_launch(
        plan.kernels[1],
        [
            h.data_ptr(),
            *_weights(plan, w2, w2s),
            tab.data_ptr(),
            topk_weights.data_ptr(),
            ysc.data_ptr(),
            out.data_ptr(),
            plan.experts,
            plan.n2,
        ],
    )


def tp_down_blocked(
    plan: TpPlan,
    hb: torch.Tensor,
    w2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    out: torch.Tensor,
    w2s: torch.Tensor,
) -> None:
    """W8A8 解码的 down 带加权求和（一次发射，按路由排）：直接读 XE1 交换之后按芯粒分块的激活 ``hb``（``[N, R, I/N]``，块内连续、块距
    ``hb.stride(0)`` 个元素，要是 32 的倍数），不排回行主序、没有暂存；``out`` 是 ``[M, n2_c]``（连续）。"""
    if plan.kind != "w8a8" or plan.path != "decode":
        raise ValueError("tp_down_blocked 只给 W8A8 的解码")
    if hb.dim() != 3 or hb.stride(2) != 1 or hb.stride(1) != hb.shape[2] or hb.stride(0) % 32 or hb.data_ptr() % ALIGN:
        raise ValueError("W8A8 的 down 要按芯粒分块的激活：块内连续、块距是 32 个元素的倍数、起址对齐")
    _tp_launch(
        plan.kernels[1],
        [
            hb.data_ptr(),
            *_weights(plan, w2, w2s),
            topk_ids.data_ptr(),
            topk_weights.data_ptr(),
            out.data_ptr(),
            plan.experts,
            plan.n2,
            int(hb.stride(0)),
        ],
    )


def tp_prefill_tables(plan: TpPlan, topk_ids: torch.Tensor, topk_weights: torch.Tensor) -> TpTables | None:
    """预填的表：专家号与路由权重读回主机、排序（:func:`align`），传上设备。

    位置表、专家表（按 64 B 的整行）、按每 16 个 token 一组转置的 place、补到 ``[T', L]`` 的路由权重
    （L 是 k 补到 8 的倍数，补的 token 与列是 0）。专家号出了 ``[0, E)`` 或位置数超了回 ``None``（记原因）。
    """
    ids = topk_ids.cpu()
    if int(ids.min()) < 0 or int(ids.max()) >= plan.experts:
        _skip(TP_OP, TABLES)
        return None
    src, etab, place, places = align(ids, plan.experts)
    if places > PF_PLACES:
        _skip(TP_OP, SHAPE)
        return None
    device = topk_ids.device
    etab_words = torch.zeros(-(-2 * plan.experts // PF_RB) * PF_RB, dtype=torch.int32)
    etab_words[: 2 * plan.experts] = etab.reshape(-1)
    wts = torch.zeros((plan.padded, _lanes(plan.topk)), dtype=torch.float32)
    wts[: plan.tokens, : plan.topk] = topk_weights.cpu()
    return TpTables(
        src=src.to(device),
        etab=etab_words.to(device),
        place=place_groups(place, plan.padded).reshape(-1).to(device),
        wts=wts.to(device),
        places=int(places),
    )


def tp_gup(
    plan: TpPlan,
    x: torch.Tensor,
    w13: torch.Tensor,
    tables: TpTables,
    act: torch.Tensor,
    w13s: torch.Tensor | None = None,
) -> None:
    """预填的 gate_up（一次发射）：``act`` 是 ``[P, I_c]``（连续）；FP8 另给 scale ``w13s``。"""
    _tp_launch(
        plan.kernels[0],
        [
            x.data_ptr(),
            *_weights(plan, w13, w13s),
            tables.src.data_ptr(),
            tables.etab.data_ptr(),
            act.data_ptr(),
            plan.tokens,
            plan.experts,
            plan.inter,
            tables.places,
        ],
    )


def tp_dnp(
    plan: TpPlan,
    h: torch.Tensor,
    w2: torch.Tensor,
    tables: TpTables,
    ys: torch.Tensor,
    w2s: torch.Tensor | None = None,
) -> None:
    """预填的 down（一次发射）。

    ``h`` 是交换后的 ``[P, I]``，``ys`` 是 ``[P, n2_c]``（连续）；FP8 另给 scale ``w2s``。
    """
    _tp_launch(
        plan.kernels[1],
        [
            h.data_ptr(),
            *_weights(plan, w2, w2s),
            tables.etab.data_ptr(),
            ys.data_ptr(),
            plan.experts,
            plan.n2,
            tables.places,
        ],
    )


def tp_comb(plan: TpPlan, ys: torch.Tensor, tables: TpTables, out: torch.Tensor) -> None:
    """预填的加权求和（一次发射）：``out`` 是 ``[T', n2_c]``（T' 是补到 16 的倍数的 token 数，连续）。"""
    _tp_launch(
        plan.kernels[2],
        [
            ys.data_ptr(),
            tables.place.data_ptr(),
            tables.wts.data_ptr(),
            out.data_ptr(),
            plan.padded,
            tables.places,
        ],
    )
