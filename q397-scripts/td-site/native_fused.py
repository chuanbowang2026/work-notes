"""小算子走原生算子库（dopekern 的 kernels-fused）：查提供者表选件，不收的照旧走调用方现在那条路。

**一个入口一个同签名的替身**：调用方（vLLM 插件的融合批、张量并行的成组发射）现在调 FlagGems 的哪个入口，就把
那个入口当 ``fallback`` 交给这里同名的函数，别的实参原样不动。表里是 native 就发 dopekern 的件，否则用原实参
调 ``fallback``——**没有这一族的表文件时，``fallback`` 收到的调用与接线之前逐位相同**（哪个入口、哪些实参、
哪些关键字），不多发一次。没有现行对应件的写法（q/k norm 接旋转一件）回 ``None``，调用方照旧走它的两步。

**谁来定走不走**：提供者表（族 ``fused``，``providers.lookup``；表由板上 A / B 的实测生成、带出处），
这里不另写判据。每个件与它替下的 Triton 件逐字节相同（dopekern 的门禁里有守护），所以两条路可以逐次混用。

**键**（档名规则在 ``providers.TIERS["fused"]``）：

- tier：写法加形状，如 ``rms_n4096``、``qknorm_d128_q32_k8``、``qkrope_d128_q16_k4``、
  ``rope_neox_d128_r128_q32_k8``、``silu_d6144``（silu 的 d 是这一次发射算的列数）；
- dtype ``bf16``；
- layout：``rows``（行连续）、``rows_strided``（等距的行，行距大于行长）、``heads``（``[token, 头, 头宽]``，
  token 之间等距）、``split``（q、k 两块各自紧排）、``qkv``（q、k 是同一 qkv 行里相邻的两段）；
- rows：token（行）档，``le1 le2 le4 … le2048``、``gt2048``（:func:`token_bucket`）。

值是件名：同一写法有几个件的（RMSNorm 的成组档 ``fused_rms_norm_n4096`` 与通用行长档 ``fused_rms_norm``），
实参表按件名定；表里写了本写法认不得的件名是表错了，抛 :class:`providers.ProviderTableError`，不静默回退。
q/k norm 接旋转（``qkrope``）表里是 triton 表示**不融合**：调用方分开查 ``qknorm`` 与 ``rope`` 两键。

**不走原生的原因**（键 ``native:fused.<原因>``；名字与说明在 ``providers.REASONS``，
四条原生接线共用）：

- ``table_triton``：表里是 triton；``no_entry``：表里没有这一键（tier 带形状，没量过的形状都在这里）；
- ``dtype``：激活、权重（Gemma 式的 f32 权重另有档）、cos/sin 表不是 bf16，位置不是 i64；
- ``layout``：行既不连续也不等距；q、k 既不是两块紧排、也不是同一 qkv 行里相邻的两段；给的输出不连续；
- ``shape``：行长、列数、行距不是 32 个元素的倍数，每 token 头数超过 255，两个 eps 不同，指针不是 64 B 对齐；
- ``library_missing``：``auto`` 下没装原生库；``kernel_missing``：有库，但库不认识这个件或假后端上没有参照
  （``only`` 下这两种都由 ``dopekern`` 抛）；
- ``rejected``：设备层发射前拒了这一次的实参——这一次走现行，下次照试。

``TORCH_DOPE_NATIVE=off`` 时不查表、不计数，直接调 ``fallback``。空张量直接调 ``fallback``、不计数。
每个件第一次发时记一行 INFO「原生算子库：首次发 <件>」。
"""

from __future__ import annotations

import logging
import math
import re
import struct
import threading
from collections.abc import Callable
from typing import Any

import torch

from torch_dope import _options, dopekern, providers

__all__ = [
    "FAMILY",
    "REASONS",
    "gelu_and_mul",
    "layer_norm",
    "mrope",
    "qk_norm_rope",
    "qk_rms_norm",
    "reason_key",
    "reset",
    "rms_norm",
    "fused_add_rms_norm",
    "rotary_embedding",
    "silu_and_mul_rows",
    "stats",
    "token_bucket",
]

FAMILY = "fused"
TABLE_DTYPE = "bf16"

TABLE_TRITON = "table_triton"
NO_ENTRY = "no_entry"
DTYPE = "dtype"
LAYOUT = "layout"
SHAPE = "shape"
LIBRARY_MISSING = "library_missing"
KERNEL_MISSING = "kernel_missing"
REJECTED = "rejected"
#: 本族用到的原因（名字与中文说明都在 ``providers.REASONS`` 那一张表里，四条原生接线共用）。
REASONS = (TABLE_TRITON, NO_ENTRY, DTYPE, LAYOUT, SHAPE, LIBRARY_MISSING, KERNEL_MISSING, REJECTED)

#: 设备层在碰设备之前给出的拒绝码：这一次落回是对的（发射没有发生），下次照样试。同线性层、注意力。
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

#: token 档的上界：超过它记 ``gt2048``。
LARGEST_BUCKET = 2048
#: 每 token 的头数上限（件里头号是 8 位）。
MAX_HEADS = 255
#: 指针实参的对齐（字节）；带「行距尾项」的整数实参（行长、列数、行距）要是这么多字节，即 32 个 bf16。
ALIGN = 64
WORD = ALIGN // 2
U32 = 2**32

_UNSET: Any = object()

logger = logging.getLogger(__name__)

_lock = threading.Lock()
#: 本族的账（形状同线性层、注意力：``{"runs": …, "skipped": …}``）；
#: 另按写法拆一份（``by_op``），看哪一样没走原生。
_STATS = providers.NativeStats(FAMILY, logger=logger)
_by_op: dict[str, dict[str, int]] = {}
_choices: dict[tuple, providers.Choice | None] = {}
_MISS = object()


def reason_key(reason: str) -> str:
    """账里的键：``native:fused.<原因>``（``providers.reason``；原因不在共用的表里抛错）。"""
    return providers.reason(FAMILY, reason)


def reset() -> None:
    """清零账，丢掉查表的缓存（换了表、测试换了 TABLE_DIR 之后用）。"""
    _STATS.reset()
    with _lock:
        _by_op.clear()
        _choices.clear()


def stats() -> dict[str, Any]:
    """账（拷贝）。

    ``runs`` 按件记发了几次，``skipped`` 按原因键记没走原生几次（同 ``providers.NativeStats``），
    ``by_op`` 再按写法拆开。
    """
    with _lock:
        by_op = {op: dict(reasons) for op, reasons in _by_op.items()}
    return {**_STATS.snapshot(), "by_op": by_op}


def token_bucket(tokens: int) -> str:
    """token（行）数 ⇒ 表的 rows 档。

    落在 (N/2, N] 记 ``leN``（N 是 2 的幂，至多 2048），更多记 ``gt2048``。
    """
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens <= 0:
        raise ValueError(f"token 数要是正整数，是 {tokens!r}")
    if tokens > LARGEST_BUCKET:
        return f"gt{LARGEST_BUCKET}"
    return f"le{1 << (tokens - 1).bit_length()}"


def _skip(op: str, reason: str) -> None:
    key = reason_key(reason)
    _STATS.skip(reason)
    with _lock:
        per_op = _by_op.setdefault(op, {})
        per_op[key] = per_op.get(key, 0) + 1


def _ran(kernel: str) -> None:
    _STATS.ran(kernel)


def _is_launch_rejection(error: BaseException) -> bool:
    """设备层在发射前拒了这一次的实参（按类名认，类在核心里）：设备没被碰过。"""
    return type(error).__name__ == "Rejected" and getattr(error, "code", None) in PRECONDITION_CODES


def _choose(op: str, shape: dict, layout: str, tokens: int, mode: str) -> tuple[str | None, str | None]:
    """（件名，None）或（None，原因）。查表的结果按键缓存（表在进程里不变；换表要 :func:`reset`）。"""
    bucket = token_bucket(tokens)
    key = (op, tuple(sorted(shape.items())), layout, bucket, mode)
    with _lock:
        choice = _choices.get(key, _MISS)
    if choice is _MISS:
        choice = providers.lookup(
            FAMILY, op=op, dtype=TABLE_DTYPE, layout=layout, rows=bucket, mode=mode, **shape
        )
        with _lock:
            _choices[key] = choice
    if choice is None:
        return None, NO_ENTRY
    if choice.provider != "native":
        return None, TABLE_TRITON
    return choice.kernel, None


def _bad_kernel(op: str, kernel: str, want: str) -> providers.ProviderTableError:
    return providers.ProviderTableError(f"提供者表 {FAMILY}：写法 {op} 的件 {kernel!r} 认不得（要 {want}）")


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
        _skip(op, KERNEL_MISSING if _library_present() else LIBRARY_MISSING)
        return False
    _ran(kernel)
    return True


def _library_present() -> bool:
    """有没有原生库：没有记 ``library_missing``，有而取不到这个件记 ``kernel_missing``。"""
    return dopekern.available()


def _f32(value: float) -> int:
    """f32 实参给位型（同 libdopekern 的 C 接口）。"""
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def _aligned(*addresses: int) -> bool:
    return all(a % ALIGN == 0 for a in addresses)


def _words(*counts: int) -> bool:
    """带行距尾项的整数实参（元素个数）：都是 32 的倍数。"""
    return all(c % WORD == 0 for c in counts)


def _merged(sizes, strides) -> tuple[int, int | None] | None:
    """几维压成一维：（个数，步距）；只有一个（或零个）时步距是 None；步距对不上回 None。"""
    runs = [(int(s), int(st)) for s, st in zip(sizes, strides, strict=True) if s != 1]
    count = math.prod(int(s) for s in sizes)
    if not runs:
        return count, None
    size, stride = runs[-1]
    for s, st in reversed(runs[:-1]):
        if st != stride * size:
            return None
        size *= s
    return count, stride


def _rows(x: torch.Tensor) -> tuple[int, int] | None:
    """``[..., n]`` 的行：（行数，行距）；最后一维不连续或前面几维压不成等距的行回 None。一行时行距记 n。"""
    if x.stride(-1) != 1:
        return None
    found = _merged(x.shape[:-1], x.stride()[:-1])
    if found is None:
        return None
    rows, stride = found
    n = int(x.shape[-1])
    stride = n if stride is None else stride
    return (rows, stride) if stride >= n else None


def _tokens(t: torch.Tensor, d: int) -> tuple[int, int, int | None] | None:
    """``[..., 头, 头宽]``：（token 数，头数，token 之间的步距或 None）；每 token 里头与头宽不紧排回 None。"""
    if t.dim() < 2 or t.stride(-1) != 1 or (t.shape[-2] > 1 and t.stride(-2) != d):
        return None
    found = _merged(t.shape[:-2], t.stride()[:-2])
    if found is None:
        return None
    tokens, stride = found
    return tokens, int(t.shape[-2]), stride


# ---------------------------------------------------------------- RMSNorm


def _rms_form(x: torch.Tensor, normalized_shape, weight, op: str, contiguous: bool):
    """（写法，形状，版式，行数，行距）或原因。"""
    n = int(x.shape[-1])
    if tuple(normalized_shape) != (n,) or weight is None:
        return SHAPE
    if x.dtype != torch.bfloat16 or weight.dtype not in (torch.bfloat16, torch.float32):
        return DTYPE
    if weight.dim() != 1 or weight.shape[0] != n or weight.stride(0) != 1:
        return SHAPE
    found = _rows(x)
    if found is None:
        return LAYOUT
    rows, stride = found
    if contiguous and stride != n:
        return LAYOUT
    if not _words(n, stride) or rows >= U32 or not _aligned(x.data_ptr(), weight.data_ptr()):
        return SHAPE
    name = op if weight.dtype == torch.bfloat16 else f"{op}_wf32"
    return name, {"n": n}, ("rows" if stride == n else "rows_strided"), rows, stride


def _rms_kernel(op: str, kernel: str, n: int, layout: str, base: str) -> bool:
    """件是成组档（True）还是通用行长档（False）；认不得抛。成组档只收连续的行。"""
    generic = base if op in ("rms", "addrms") else f"{base}_wf32"
    if kernel == generic:
        return False
    if op in ("rms", "addrms") and re.fullmatch(rf"{base}_n{n}", kernel) and layout == "rows":
        return True
    raise _bad_kernel(op, kernel, f"{generic} 或（行连续时）{base}_n{n}")


def rms_norm(x: torch.Tensor, normalized_shape, weight, eps: float, *, fallback: Callable) -> torch.Tensor:
    """``flag_gems.rms_norm(x, normalized_shape, weight, eps)`` 的替身：回新张量（``x.shape``、连续）。"""
    mode = _options.native_mode()
    if mode != "off" and x.numel():
        form = _rms_form(x, normalized_shape, weight, "rms", contiguous=False)
        if isinstance(form, str):
            _skip("rms", form)
        else:
            op, shape, layout, rows, stride = form
            kernel, reason = _choose(op, shape, layout, rows, mode)
            if kernel is None:
                _skip(op, reason)
            else:
                grouped = _rms_kernel(op, kernel, shape["n"], layout, "fused_rms_norm")
                out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
                values = [x.data_ptr(), out.data_ptr(), weight.data_ptr(), _f32(eps), rows]
                values += [] if grouped else [shape["n"], stride]
                if not _aligned(out.data_ptr()):
                    _skip(op, SHAPE)
                elif _launch(op, kernel, values, mode):
                    return out
    return fallback(x, normalized_shape, weight, eps)


def fused_add_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, normalized_shape, weight, eps: float, *, fallback: Callable
):
    """``flag_gems.fused_add_rms_norm(x, residual, normalized_shape, weight, eps)`` 的替身。

    就地：``residual`` 成新残差、``x`` 成归一化的结果；原生时回 ``(x, residual)``，
    否则回 ``fallback`` 的返回值。
    """
    mode = _options.native_mode()
    if mode != "off" and x.numel():
        form = _rms_form(x, normalized_shape, weight, "addrms", contiguous=True)
        if not isinstance(form, str) and (
            residual.shape != x.shape or residual.dtype != x.dtype or not residual.is_contiguous()
        ):
            form = LAYOUT if residual.dtype == x.dtype else DTYPE
        if not isinstance(form, str) and not _aligned(residual.data_ptr()):
            form = SHAPE
        if isinstance(form, str):
            _skip("addrms", form)
        else:
            op, shape, layout, rows, _stride = form
            kernel, reason = _choose(op, shape, layout, rows, mode)
            if kernel is None:
                _skip(op, reason)
            else:
                grouped = _rms_kernel(op, kernel, shape["n"], layout, "fused_add_rms_norm")
                values = [x.data_ptr(), residual.data_ptr(), weight.data_ptr(), _f32(eps), rows]
                values += [] if grouped else [shape["n"]]
                if _launch(op, kernel, values, mode):
                    return x, residual
    return fallback(x, residual, normalized_shape, weight, eps)


# ---------------------------------------------------------------- q/k norm 与旋转


def _qk_form(q, k, weight_q, weight_k, eps_q, eps_k, out_q, out_k):
    """（形状，token 数，token 行距，输出 q，输出 k 是否要新开）或原因。"""
    d = int(q.shape[-1]) if q.dim() else 0
    tensors = [q, k, weight_q, weight_k]
    if any(t is None for t in tensors):
        return SHAPE
    if any(t.dtype != torch.bfloat16 for t in tensors):
        return DTYPE
    if eps_q != eps_k or k.dim() < 2 or int(k.shape[-1]) != d:
        return SHAPE
    for w in (weight_q, weight_k):
        if w.dim() != 1 or w.shape[0] != d or w.stride(0) != 1:
            return SHAPE
    tq, tk = _tokens(q, d), _tokens(k, d)
    if tq is None or tk is None or tq[0] != tk[0]:
        return LAYOUT
    tokens, hq, sq = tq
    _, hk, sk = tk
    if tokens > 1 and sq != sk:
        return LAYOUT
    stride = sq if tokens > 1 else hq * d
    for out, src in ((out_q, q), (out_k, k)):
        if out is not None and (out.shape != src.shape or out.dtype != src.dtype or not out.is_contiguous()):
            return LAYOUT
    if not (0 < hq <= MAX_HEADS and 0 < hk <= MAX_HEADS) or tokens >= U32 or not _words(d, stride):
        return SHAPE
    if not _aligned(*(t.data_ptr() for t in tensors)):
        return SHAPE
    return {"d": d, "hq": hq, "hk": hk}, tokens, stride


def _outputs(q, k, out_q, out_k):
    out_q = torch.empty(q.shape, dtype=q.dtype, device=q.device) if out_q is None else out_q
    out_k = torch.empty(k.shape, dtype=k.dtype, device=k.device) if out_k is None else out_k
    return out_q, out_k


def qk_rms_norm(q, k, weight_q, weight_k, eps_q, eps_k, *, out_q=_UNSET, out_k=_UNSET, fallback: Callable):
    """``flag_gems.qk_rms_norm(q, k, weight_q, weight_k, eps_q, eps_k[, out_q=, out_k=])`` 的替身。

    回 ``(out_q, out_k)``（不给就新开、与 q、k 同形状、连续）。q、k 是 ``[..., 头, 头宽]``，
    每 token 里头紧排。
    """
    given = {name: v for name, v in (("out_q", out_q), ("out_k", out_k)) if v is not _UNSET}
    mode = _options.native_mode()
    if mode != "off" and q.numel() and k.numel():
        oq, ok = given.get("out_q"), given.get("out_k")
        form = _qk_form(q, k, weight_q, weight_k, eps_q, eps_k, oq, ok)
        if isinstance(form, str):
            _skip("qknorm", form)
        else:
            shape, tokens, stride = form
            kernel, reason = _choose("qknorm", shape, "heads", tokens, mode)
            if kernel is None:
                _skip("qknorm", reason)
            else:
                if kernel != f"fused_qk_norm_d{shape['d']}":
                    raise _bad_kernel("qknorm", kernel, f"fused_qk_norm_d{shape['d']}")
                oq, ok = _outputs(q, k, oq, ok)
                values = [q.data_ptr(), k.data_ptr(), weight_q.data_ptr(), weight_k.data_ptr()]
                values += [
                    oq.data_ptr(),
                    ok.data_ptr(),
                    _f32(eps_q),
                    tokens,
                    shape["hq"],
                    shape["hk"],
                    stride,
                ]
                if not _aligned(oq.data_ptr(), ok.data_ptr()):
                    _skip("qknorm", SHAPE)
                elif _launch("qknorm", kernel, values, mode):
                    return oq, ok
    return fallback(q, k, weight_q, weight_k, eps_q, eps_k, **given)


def _positions_ok(positions, tokens: int) -> str | None:
    if positions.dtype != torch.int64:
        return DTYPE
    if positions.dim() != 1 or positions.shape[0] != tokens or positions.stride(0) != 1:
        return LAYOUT
    return None


def _cache_form(cache, rot_max: int) -> tuple[int, int] | str:
    """cos/sin 表 ``[位置数, 旋转维]``（每行 ``[cos | sin]``）：（位置数，旋转维）或原因。"""
    if cache.dtype != torch.bfloat16:
        return DTYPE
    if cache.dim() != 2 or not cache.is_contiguous():
        return LAYOUT
    num_pos, rot = int(cache.shape[0]), int(cache.shape[1])
    if not 0 < num_pos < 2**31 or rot % 2 or not 0 < rot <= rot_max:
        return SHAPE
    return num_pos, rot


def qk_norm_rope(
    q,
    k,
    weight_q,
    weight_k,
    eps_q,
    eps_k,
    positions,
    cos_sin_cache,
    is_neox_style: bool,
    *,
    out_q=None,
    out_k=None,
):
    """q/k 分头 RMSNorm 接 neox 整头旋转，一件。

    实参是 ``qk_rms_norm`` 的加上 ``rotary_embedding`` 的位置、cos/sin 表与风格。回 ``(out_q, out_k)``；
    表里不是 native、形态不收（GPT-J 风格、部分旋转、两个 eps 不同……）、拿不到件回 ``None``
    （调用方照旧先 q/k norm、再旋转，两件分开查表）。结果与分开两步逐字节相同。
    """
    mode = _options.native_mode()
    if mode == "off" or not q.numel() or not k.numel():
        return None
    form = _qk_form(q, k, weight_q, weight_k, eps_q, eps_k, out_q, out_k)
    if not isinstance(form, str) and not is_neox_style:
        form = SHAPE
    if not isinstance(form, str):
        shape, tokens, stride = form
        cache = _cache_form(cos_sin_cache, shape["d"])
        form = cache if isinstance(cache, str) else (_positions_ok(positions, tokens) or form)
        if not isinstance(form, str) and cache[1] != shape["d"]:
            form = SHAPE
        if not isinstance(form, str) and not _aligned(positions.data_ptr(), cos_sin_cache.data_ptr()):
            form = SHAPE
    if isinstance(form, str):
        _skip("qkrope", form)
        return None
    shape, tokens, stride = form
    kernel, reason = _choose("qkrope", shape, "heads", tokens, mode)
    if kernel is None:
        _skip("qkrope", reason)
        return None
    if kernel != f"fused_qk_norm_rope_d{shape['d']}":
        raise _bad_kernel("qkrope", kernel, f"fused_qk_norm_rope_d{shape['d']}")
    oq, ok = _outputs(q, k, out_q, out_k)
    if not _aligned(oq.data_ptr(), ok.data_ptr()):
        _skip("qkrope", SHAPE)
        return None
    values = [
        q.data_ptr(),
        k.data_ptr(),
        weight_q.data_ptr(),
        weight_k.data_ptr(),
        oq.data_ptr(),
        ok.data_ptr(),
    ]
    values += [positions.data_ptr(), cos_sin_cache.data_ptr(), _f32(eps_q), tokens, shape["hq"], shape["hk"]]
    values += [int(cos_sin_cache.shape[0]), stride]
    return (oq, ok) if _launch("qkrope", kernel, values, mode) else None


def _rope_layout(query, key, tokens: int, head: int) -> tuple[str, int, int, int] | str:
    """（版式，q 头数，k 头数，qkv 行距）或原因。split：两块各自紧排；qkv：同一行里 q 段之后紧跟 k 段。"""
    if query.shape[0] != tokens or key.shape[0] != tokens:
        return SHAPE
    q_row, k_row = query.numel() // tokens, key.numel() // tokens
    if q_row % head or k_row % head or not q_row or not k_row:
        return SHAPE
    hq, hk = q_row // head, k_row // head
    if query.is_contiguous() and key.is_contiguous():
        return "split", hq, hk, 0
    one_q, one_k = query[0], key[0]
    if not (one_q.is_contiguous() and one_k.is_contiguous()) or query.stride(0) != key.stride(0):
        return LAYOUT
    if key.data_ptr() != query.data_ptr() + q_row * query.element_size():
        return LAYOUT
    return "qkv", hq, hk, int(query.stride(0))


def rotary_embedding(
    positions,
    query,
    key,
    head_size: int,
    cos_sin_cache,
    is_neox_style: bool,
    *,
    fallback: Callable | None = None,
):
    """``flag_gems.rotary_embedding(positions, query, key, head_size, cos_sin_cache, is_neox_style)`` 的替身。

    就地转，原生时回 ``(query, key)``；否则有 ``fallback`` 就用原实参调它，没有回 ``None``
    （调用方走它自己的路）。

    neox（前后两半一对）与 GPT-J（相邻两个一对）都收；q、k 两块各自紧排（``split``），
    或是同一 qkv 行里相邻的两段（``qkv``，vLLM 里 ``qkv.split`` 出来的切片：只转 q、k 两段，v 不碰）。
    旋转维取 cos/sin 表的宽（部分旋转：每个头只转前那么多维）。
    """

    def vendor():
        if fallback is None:
            return None
        return fallback(positions, query, key, head_size, cos_sin_cache, is_neox_style)

    mode = _options.native_mode()
    tokens = int(positions.shape[0]) if positions.dim() else 0
    if mode == "off" or key is None or not tokens or not query.numel():
        return vendor()
    op = "rope" if is_neox_style else "rope_gptj"
    style = "neox" if is_neox_style else "gptj"
    form: Any
    if query.dtype != torch.bfloat16 or key.dtype != torch.bfloat16:
        form = DTYPE
    else:
        form = _positions_ok(positions, tokens) or _cache_form(cos_sin_cache, head_size)
    if not isinstance(form, str):
        num_pos, rot = form
        form = _rope_layout(query, key, tokens, head_size)
    if not isinstance(form, str):
        layout, hq, hk, stride = form
        if not (hq <= MAX_HEADS and hk <= MAX_HEADS) or tokens >= U32 or not _words(head_size, stride):
            form = SHAPE
        elif not _aligned(query.data_ptr(), key.data_ptr(), positions.data_ptr(), cos_sin_cache.data_ptr()):
            form = SHAPE
    if isinstance(form, str):
        _skip(op, form)
        return vendor()
    shape = {"d": head_size, "r": rot, "hq": hq, "hk": hk}
    kernel, reason = _choose(op, shape, layout, tokens, mode)
    if kernel is None:
        _skip(op, reason)
        return vendor()
    middle = "" if layout == "split" else "qkv_"
    want = f"fused_rope_{style}_{middle}d{head_size}_r{rot}"
    if kernel != want:
        raise _bad_kernel(op, kernel, want)
    if layout == "split":
        values = [query.data_ptr(), key.data_ptr(), positions.data_ptr(), cos_sin_cache.data_ptr()]
        values += [tokens, hq, hk, num_pos]
    else:
        values = [
            query.data_ptr(),
            positions.data_ptr(),
            cos_sin_cache.data_ptr(),
            tokens,
            hq,
            hk,
            num_pos,
            stride,
        ]
    return (query, key) if _launch(op, kernel, values, mode) else vendor()


# ---------------------------------------------------------------- 乘门


def _gate_form(x, out, col_start, cols):
    """（行数，d，起始列，列数）或原因。

    x 是 ``[..., 2d]`` 连续（每行前 d 个是门、后 d 个是乘数），out 是 ``[..., d]``。
    """
    if x.dtype != torch.bfloat16 or (out is not None and out.dtype != torch.bfloat16):
        return DTYPE
    if x.dim() == 0 or x.shape[-1] % 2:
        return SHAPE
    d = int(x.shape[-1]) // 2
    start = 0 if col_start is None else int(col_start)
    count = d - start if cols is None else int(cols)
    if not x.is_contiguous():
        return LAYOUT
    if out is not None and (tuple(out.shape) != (*x.shape[:-1], d) or not out.is_contiguous()):
        return LAYOUT
    rows = x.numel() // (2 * d)
    if count <= 0 or start < 0 or start + count > d or not _words(d, start, count) or rows >= U32:
        return SHAPE
    if not _aligned(x.data_ptr()) or (out is not None and not _aligned(out.data_ptr())):
        return SHAPE
    return rows, d, start, count


def _gate(op: str, kernel_name: str, x, out, col_start, cols, mode):
    """乘门一族共用：发了回输出张量，没发回 None（原因已记）。"""
    form = _gate_form(x, out, col_start, cols)
    if isinstance(form, str):
        _skip(op, form)
        return None
    rows, d, start, count = form
    kernel, reason = _choose(op, {"d": count}, "rows", rows, mode)
    if kernel is None:
        _skip(op, reason)
        return None
    if kernel != kernel_name:
        raise _bad_kernel(op, kernel, kernel_name)
    if out is None:
        out = torch.empty((*x.shape[:-1], d), dtype=x.dtype, device=x.device)
        if not _aligned(out.data_ptr()):
            _skip(op, SHAPE)
            return None
    size = x.element_size()
    values = [x.data_ptr() + start * size, out.data_ptr() + start * size, rows, d, count]
    return out if _launch(op, kernel, values, mode) else None


def silu_and_mul_rows(x, *, out=_UNSET, col_start=_UNSET, cols=_UNSET, fallback: Callable):
    """``flag_gems.silu_and_mul_rows(x[, out=, col_start=, cols=])`` 的替身。

    ``out[..., c] = silu(x[..., c]) · x[..., d + c]``，c 在 ``[col_start, col_start + cols)``（缺省整行）；
    回 ``out``（不给就新开 ``[..., d]``）。
    """
    given = {
        name: v for name, v in (("out", out), ("col_start", col_start), ("cols", cols)) if v is not _UNSET
    }
    mode = _options.native_mode()
    if mode != "off" and x.numel():
        done = _gate(
            "silu", "fused_silu_mul", x, given.get("out"), given.get("col_start"), given.get("cols"), mode
        )
        if done is not None:
            return done
    return fallback(x, **given)


def gelu_and_mul(x, approximate: str = "none", *, out=None, col_start=None, cols=None):
    """GELU 乘门一件：``out[..., c] = bf16(gelu(x[..., c])) · x[..., d + c]``，回 ``out``；走不成回 ``None``。

    没有现行的 FlagGems 对应件：调用方（vLLM 的 ``GeluAndMul``）回 ``None`` 时照旧走它自己的 forward_native
    （gelu 与乘法两次发射），两条路逐字节相同。``approximate`` 是 ``"tanh"`` 或 ``"none"``（erf）。
    """
    mode = _options.native_mode()
    if mode == "off" or not x.numel():
        return None
    style = {"tanh": "tanh", "none": "erf"}.get(approximate)
    if style is None:
        _skip("gelu_erf", SHAPE)
        return None
    return _gate(f"gelu_{style}", f"fused_gelu_{style}_mul", x, out, col_start, cols, mode)


# ---------------------------------------------------------------- LayerNorm


def layer_norm(x, normalized_shape, weight=None, bias=None, eps: float = 1e-5):
    """``aten::layer_norm`` 的原生一件（带偏置与不带两档）：回新张量（``x.shape``、连续）；走不成回 ``None``。

    **数值不与 torch-dope 现行的组合实现逐位相同**：求和次序不同（原生件按 RMSNorm 的切窗分块求和、
    两遍算方差，``rstd`` 用近似倒数平方根，乘权重、加偏置之后只舍一次），两者都对 float64 按行误差小于 2⁻⁷。
    用了 LayerNorm 的模型的判卷按噪声底判；只有提供者表登记了的形状走这里。
    """
    mode = _options.native_mode()
    if mode == "off" or not x.numel():
        return None
    op = "ln" if bias is not None else "ln_nobias"
    n = int(x.shape[-1])
    form: Any = None
    if weight is None or tuple(normalized_shape) != (n,):
        form = SHAPE
    elif any(t.dtype != torch.bfloat16 for t in (x, weight, *((bias,) if bias is not None else ()))):
        form = DTYPE
    elif any(
        t.dim() != 1 or t.shape[0] != n or t.stride(0) != 1
        for t in (weight, *((bias,) if bias is not None else ()))
    ):
        form = SHAPE
    else:
        found = _rows(x)
        if found is None:
            form = LAYOUT
        else:
            rows, stride = found
            ptrs = [x.data_ptr(), weight.data_ptr(), *([bias.data_ptr()] if bias is not None else [])]
            if not _words(n, stride) or rows >= U32 or not _aligned(*ptrs):
                form = SHAPE
    if form is not None:
        _skip(op, form)
        return None
    layout = "rows" if stride == n else "rows_strided"
    kernel, reason = _choose(op, {"n": n}, layout, rows, mode)
    if kernel is None:
        _skip(op, reason)
        return None
    want = "fused_layer_norm" if bias is not None else "fused_layer_norm_nobias"
    if kernel != want:
        raise _bad_kernel(op, kernel, want)
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if not _aligned(out.data_ptr()):
        _skip(op, SHAPE)
        return None
    values = [x.data_ptr(), out.data_ptr(), weight.data_ptr()]
    values += [bias.data_ptr()] if bias is not None else []
    values += [_f32(eps), rows, n, stride]
    return out if _launch(op, kernel, values, mode) else None


# ---------------------------------------------------------------- mrope


def mrope(
    positions,
    query,
    key,
    head_size: int,
    cos_sin_cache,
    mrope_section,
    interleaved: bool,
    is_neox_style: bool,
):
    """多模态旋转一件（vLLM ``MRotaryEmbedding`` 在二维位置 ``[3, token]`` 时的那一支）。

    就地转，回 ``(query, key)``；走不成回 ``None``（调用方照旧 forward_native）。
    cos、sin 的每一列照 vLLM 的拼法从 t、h、w 三行位置之一取（按段：``split`` 再 ``cat``；
    交错：``apply_interleaved_rope``），再按 neox 每步舍成 bf16 转，与 forward_native 逐字节相同。
    现在只有头宽 128 整头转、q、k 两块各自紧排的档（Qwen3-VL 一族，q/k norm 之后连续）；
    qkv 切片（Qwen2-VL、Qwen2.5-VL）还没有档，记 ``layout``。
    """
    mode = _options.native_mode()
    if mode == "off" or key is None or positions.dim() != 2 or not query.numel():
        return None
    op = "mrope_il" if interleaved else "mrope"
    tokens = int(positions.shape[-1])
    sections = [int(s) for s in (mrope_section or ())]
    form: Any = None
    if query.dtype != torch.bfloat16 or key.dtype != torch.bfloat16 or positions.dtype != torch.int64:
        form = DTYPE
    elif tuple(positions.shape) != (3, tokens) or not positions.is_contiguous() or not tokens:
        form = LAYOUT
    elif not is_neox_style or len(sections) != 3:
        form = SHAPE
    else:
        cache = _cache_form(cos_sin_cache, head_size)
        if isinstance(cache, str):
            form = cache
        else:
            num_pos, rot = cache
            if sum(sections) != rot // 2:
                form = SHAPE
            else:
                found = _rope_layout(query, key, tokens, head_size)
                if isinstance(found, str):
                    form = found
                elif found[0] != "split":
                    form = LAYOUT
                else:
                    _layout, hq, hk, _stride = found
                    if hq > MAX_HEADS or hk > MAX_HEADS or tokens >= U32:
                        form = SHAPE
                    elif not _aligned(
                        query.data_ptr(), key.data_ptr(), positions.data_ptr(), cos_sin_cache.data_ptr()
                    ):
                        form = SHAPE
    if form is not None:
        _skip(op, form)
        return None
    shape = {"d": head_size, "r": rot, "hq": hq, "hk": hk}
    kernel, reason = _choose(op, shape, "split", tokens, mode)
    if kernel is None:
        _skip(op, reason)
        return None
    want = f"fused_{op}_d{head_size}_r{rot}"
    if kernel != want:
        raise _bad_kernel(op, kernel, want)
    values = [query.data_ptr(), key.data_ptr(), positions.data_ptr(), cos_sin_cache.data_ptr()]
    values += [tokens, hq, hk, num_pos, *sections]
    return (query, key) if _launch(op, kernel, values, mode) else None
