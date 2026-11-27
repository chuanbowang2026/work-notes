"""Gated DeltaNet（Qwen3-Next、Qwen3.5 的线性注意力层）与它同族小件的原生接入（dopekern 的 kernels-gdn）。

GDN 的 Triton 件（vLLM 的 FLA ``fused_recurrent`` / ``chunk_gated_delta_rule`` 与 ``causal_conv1d``）设备工具链收不下
（``ttg.barrier``），设备上**没有可以退回的现行实现**，所以这一族不查提供者表：有库就发，拿不到件时 ``auto`` 回 ``False``
（调用方自己决定怎么办），``only`` 抛 :class:`dopekern.NativeUnavailable`。

入口（实参都是设备上的张量；元数据是 vLLM GDN 元数据里的 i32 张量，起址 64 B 对齐、容量按 64 B 取整）：

- :func:`conv_decode` / :func:`conv_prefill`：因果卷积（核宽 4、不带 bias、带 silu），状态 ``[nslot, 3, C]`` bf16（vLLM 缺省的 SD 版式）；
- :func:`rec_decode` / :func:`rec_prefill`：gated delta rule（qk 带 l2norm），状态 ``[nslot, HV, V, K]`` f32；
- :func:`conv_spec` / :func:`rec_spec`：投机解码验证一步（同预填两件的运算），起点状态从 ``src`` 槽读、每个 token 之后的状态写进 ``dst`` 槽；

两种状态都只要求每槽内部紧排：混合模型里 vLLM 让状态与注意力共用统一大小的页，槽距（``stride(0)``）比一槽大，作为运行期实参 ``ss`` 传给件；
- :func:`gated_norm`：门控 RMSNorm（归一化在前、silu 门在后，按头宽 128 一组）；
- :func:`attn_gate`：全注意力层的输出门 ``o · sigmoid(gate)``（gate 从 qkv_proj 输出里按头交错取）。

装权重时要打包两样（:func:`pack_gate_params`、:func:`pack_conv_weight`），见各函数。kernel 的语义、数值口径与门禁见 dopekern 的
``crates/kernels-gdn``。``ba``（in_proj_ba 的输出）每行至少要 :func:`ba_lanes` 个元素、行距是 32 个元素的倍数：调用方把
in_proj_ba 的权重补零到这么多行（见 vllm-dope 的 GDN 层）。
"""

from __future__ import annotations

import logging
import struct

import torch

from torch_dope import dopekern, providers
from torch_dope.native_fused import PRECONDITION_CODES

__all__ = [
    "FAMILY",
    "attn_gate",
    "ba_lanes",
    "conv_decode",
    "conv_prefill",
    "gated_norm",
    "pack_conv_weight",
    "pack_gate_params",
    "rec_decode",
    "rec_prefill",
    "rec_spec",
    "conv_spec",
    "reset",
    "stats",
]

FAMILY = "gdn"
#: K、V 的头宽；全注意力的头宽；卷积一块的通道数（与 dopekern 的 kernels-gdn 同）
D = 128
ATT_D = 256
CONV_CH = 128
#: 指针、行距（字节）的对齐
ALIGN = 64

_STATS = providers.NativeStats(FAMILY, logger=logging.getLogger(__name__))


def stats() -> dict:
    """``{"runs": {kernel: 次数}, "skipped": {"native:gdn.<原因>": 次数}}``。"""
    return _STATS.snapshot()


def reset() -> None:
    _STATS.reset()


def ba_lanes(hv: int) -> int:
    """递推件每行读的 ba 宽（b 在前 HV 个、a 在后 HV 个）：至少 16 个（一次搬 32 B）。"""
    return max(2 * hv, 16)


def pack_gate_params(a_log: torch.Tensor, dt_bias: torch.Tensor, *, device: torch.device | str | None = None) -> torch.Tensor:
    """门控参数 ``gp [2, ba_lanes(HV)]`` f32：第 0 行第 HV + j 个是 ``A = −exp(A_log[j])``、第 1 行第 HV + j 个是 ``dt_bias[j]``，其余 0
    （与 ba 一行同一排法）。``−exp`` 在主机上按 f32 精确算（Triton 件在设备上算 ``exp``）。装权重时打包一次。"""
    a = a_log.detach().to("cpu", torch.float32).reshape(-1)
    dt = dt_bias.detach().to("cpu", torch.float32).reshape(-1)
    hv = int(a.numel())
    if int(dt.numel()) != hv:
        raise ValueError(f"A_log 有 {hv} 个、dt_bias 有 {int(dt.numel())} 个，要一样多")
    gp = torch.zeros((2, ba_lanes(hv)), dtype=torch.float32)
    gp[0, hv : 2 * hv] = -torch.exp(a)
    gp[1, hv : 2 * hv] = dt
    return gp.to(device if device is not None else a_log.device)


def pack_conv_weight(weight: torch.Tensor) -> torch.Tensor:
    """卷积权重 ``[C, 1, 4]``（或 ``[C, 4]``）⇒ ``[4, C]`` bf16、连续（每个 tap 一行）。装权重时打包一次。"""
    w = weight.detach().reshape(weight.shape[0], -1)
    if w.shape[1] != 4:
        raise ValueError(f"卷积核宽要是 4，是 {w.shape[1]}")
    return w.t().contiguous().to(torch.bfloat16)


def _aligned(t: torch.Tensor) -> bool:
    return t.data_ptr() % ALIGN == 0


def _rows(t: torch.Tensor, width: int, dtype: torch.dtype) -> int | None:
    """行主序、行内连续的二维（或一维的单行）bf16 / f32 视图：回行距（元素），不合要求回 ``None``。"""
    if t.dtype != dtype or t.dim() != 2 or t.shape[1] < width or (t.shape[1] > 1 and t.stride(1) != 1):
        return None
    stride = int(t.stride(0))
    if not _aligned(t) or (stride * t.element_size()) % ALIGN or (t.shape[0] > 1 and stride < width):
        return None
    return stride


def _dense(t: torch.Tensor, shape: tuple[int, ...], dtype: torch.dtype) -> bool:
    return tuple(t.shape) == shape and t.dtype == dtype and t.is_contiguous() and _aligned(t)


def _slots(t: torch.Tensor, inner: tuple[int, ...], dtype: torch.dtype) -> int | None:
    """状态张量 `[nslot, *inner]`：每槽内部紧排、起址 64 B 对齐，槽距（元素）换成字节是 64 的倍数、不小于一槽（混合模型里状态与注意力共用
    统一大小的页，槽距比一槽大）。回槽距，不合要求回 ``None``。"""
    if t.dtype != dtype or tuple(t.shape[1:]) != inner or not _aligned(t):
        return None
    size, step = 1, 1
    for dim in range(t.dim() - 1, 0, -1):
        if t.shape[dim] > 1 and t.stride(dim) != step:
            return None
        step *= int(t.shape[dim])
        size = step
    ss = int(t.stride(0)) if t.shape[0] > 1 else size
    if ss < size or (ss * t.element_size()) % ALIGN:
        return None
    return ss


def _meta(t: torch.Tensor, count: int) -> bool:
    """i32 元数据：至少 ``count`` 项、从头连续、起址 64 B 对齐，所在存储从起址起至少有 64 B 取整的容量（kernel 按整条 64 B 行读）。"""
    if t.dtype != torch.int32 or t.dim() != 1 or int(t.shape[0]) < count or (count > 1 and t.stride(0) != 1) or not _aligned(t):
        return False
    room = t.untyped_storage().nbytes() - t.storage_offset() * t.element_size()
    return room >= -(-count * 4 // ALIGN) * ALIGN


def _is_launch_rejection(error: BaseException) -> bool:
    """设备层在发射前拒了这一次的实参（按类名认，类在核心里，同其余几条原生接线）：设备没被碰过。"""
    return type(error).__name__ == "Rejected" and getattr(error, "code", None) in PRECONDITION_CODES


def _launch(kernel: str, values: list[int]) -> bool:
    try:
        launched = dopekern.launch_kernel(kernel, values)
    except Exception as error:
        if not _is_launch_rejection(error):
            raise
        _STATS.skip("rejected")
        return False
    if not launched:
        _STATS.skip("kernel_missing" if dopekern.available() else "library_missing")
        return False
    _STATS.ran(kernel)
    return True


_LOG = logging.getLogger(__name__)


def _skip(name: str, **tensors: torch.Tensor) -> bool:
    """记一次没走原生；给了张量就把它们的形状、行距、dtype、起址对齐一并记一行 WARNING（版式对不上时据此查是哪一个）。"""
    _STATS.skip(name)
    if tensors:
        _LOG.warning(
            "native_gdn 没走原生（%s）：%s",
            name,
            "；".join(f"{k} {tuple(t.shape)} 行距 {tuple(t.stride())} {t.dtype} 起址%64={t.data_ptr() % ALIGN}" for k, t in tensors.items()),
        )
    return False


def _skip_log(**tensors: torch.Tensor) -> None:
    _LOG.warning("native_gdn 版式对不上：%s", "；".join(f"{k} {tuple(t.shape)} 行距 {tuple(t.stride())} {t.dtype}" for k, t in tensors.items()))


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


# ─── 因果卷积 ───


def conv_decode(x: torch.Tensor, w4: torch.Tensor, conv_state: torch.Tensor, sidx: torch.Tensor, out: torch.Tensor) -> bool:
    """解码一步：``x [T, ≥C]``（in_proj_qkvz 输出的前 C 列，行距任意）、``w4 [4, C]``、``conv_state [nslot, 3, C]``、
    ``sidx`` 每行的状态槽号、``out [T, C]`` 紧排。槽号 ≤ 0 的行不写。"""
    t, c = int(out.shape[0]), int(w4.shape[1])
    if t == 0:
        return True
    lx = _rows(x, c, torch.bfloat16)
    if c % CONV_CH or lx is None or int(x.shape[0]) < t:
        return _skip("shape", x=x)
    nslot, ss = int(conv_state.shape[0]), _slots(conv_state, (3, c), torch.bfloat16)
    if ss is None or not (_dense(w4, (4, c), torch.bfloat16) and _dense(out, (t, c), torch.bfloat16)):
        return _skip("layout", w4=w4, conv_state=conv_state, out=out)
    if not _meta(sidx, t):
        return _skip("layout", sidx=sidx)
    return _launch(f"gdn_conv_dec_c{c}", [x.data_ptr(), w4.data_ptr(), conv_state.data_ptr(), sidx.data_ptr(), out.data_ptr(), t, lx, nslot, ss])


def conv_prefill(
    x: torch.Tensor, w4: torch.Tensor, conv_state: torch.Tensor, qsl: torch.Tensor, sidx: torch.Tensor, init: torch.Tensor, out: torch.Tensor
) -> bool:
    """预填：S 条序列，第 s 条的 token 是 ``[qsl[s], qsl[s+1])``；``init[s]``（has_initial_state，i32 的 0 / 1）为 0 时窗口从 0 起；
    其余同 :func:`conv_decode`（``out [N, C]``，N 是 token 数）。"""
    n, c = int(out.shape[0]), int(w4.shape[1])
    s = int(sidx.shape[0])
    if n == 0 or s == 0:
        return True
    lx = _rows(x, c, torch.bfloat16)
    if c % CONV_CH or lx is None or int(x.shape[0]) < n:
        return _skip("shape")
    nslot, ss = int(conv_state.shape[0]), _slots(conv_state, (3, c), torch.bfloat16)
    if ss is None or not (_dense(w4, (4, c), torch.bfloat16) and _dense(out, (n, c), torch.bfloat16)):
        return _skip("layout", w4=w4, conv_state=conv_state, out=out)
    if not (_meta(qsl, s + 1) and _meta(sidx, s) and _meta(init, s)):
        return _skip("layout", qsl=qsl, sidx=sidx, init=init)
    values = [x.data_ptr(), w4.data_ptr(), conv_state.data_ptr(), qsl.data_ptr(), sidx.data_ptr(), init.data_ptr(), out.data_ptr(), s, n, lx, nslot, ss]
    return _launch(f"gdn_conv_pf_c{c}", values)


# ─── gated delta rule ───


def _rec_common(qkv: torch.Tensor, ba: torch.Tensor, gp: torch.Tensor, state: torch.Tensor, hk: int, rows: int):
    """（kernel 名的档、lq、lb、nslot）或原因。"""
    nslot, hv = int(state.shape[0]), int(state.shape[1])
    if hk <= 0 or hv % 2 or hv % hk or tuple(state.shape[2:]) != (D, D):
        return "shape"
    lq = _rows(qkv, (2 * hk + hv) * D, torch.bfloat16)
    lb = _rows(ba, ba_lanes(hv), torch.bfloat16)
    if lq is None or lb is None or int(qkv.shape[0]) < rows or int(ba.shape[0]) < rows:
        _skip_log(qkv=qkv, ba=ba)
        return "layout"
    ss = _slots(state, (hv, D, D), torch.float32)
    if ss is None or not _dense(gp, (2, ba_lanes(hv)), torch.float32):
        _skip_log(gp=gp, state=state)
        return "layout"
    return f"hv{hv}_hk{hk}", lq, lb, nslot, ss


def rec_decode(
    qkv: torch.Tensor, ba: torch.Tensor, gp: torch.Tensor, state: torch.Tensor, sidx: torch.Tensor, out: torch.Tensor, *, hk: int
) -> bool:
    """解码一步：``qkv [T, ≥(2·HK + HV)·D]``（卷积之后的 q、k、v）、``ba [T, ≥ba_lanes(HV)]``、``gp``（:func:`pack_gate_params`）、
    ``state [nslot, HV, D, D]`` f32、``sidx``、``out [T, HV, D]`` 紧排（槽号 ≤ 0 的行写 0）。``hk`` 是每颗芯粒的 K 头数。"""
    t = int(out.shape[0])
    if t == 0:
        return True
    got = _rec_common(qkv, ba, gp, state, hk, t)
    if isinstance(got, str):
        return _skip(got)
    tier, lq, lb, nslot, ss = got
    hv = int(state.shape[1])
    if not _dense(out, (t, hv, D), torch.bfloat16) or not _meta(sidx, t):
        return _skip("layout", out=out, sidx=sidx)
    values = [qkv.data_ptr(), ba.data_ptr(), gp.data_ptr(), state.data_ptr(), sidx.data_ptr(), out.data_ptr(), t, lq, lb, nslot, ss]
    return _launch(f"gdn_rec_dec_{tier}", values)


def rec_prefill(
    qkv: torch.Tensor,
    ba: torch.Tensor,
    gp: torch.Tensor,
    state: torch.Tensor,
    qsl: torch.Tensor,
    sidx: torch.Tensor,
    init: torch.Tensor,
    out: torch.Tensor,
    *,
    hk: int,
) -> bool:
    """预填：S 条序列（``qsl``、``sidx``、``init`` 同 :func:`conv_prefill`），状态在设备上沿 token 逐个递推；``out [N, HV, D]``。"""
    n, s = int(out.shape[0]), int(sidx.shape[0])
    if n == 0 or s == 0:
        return True
    got = _rec_common(qkv, ba, gp, state, hk, n)
    if isinstance(got, str):
        return _skip(got)
    tier, lq, lb, nslot, ss = got
    hv = int(state.shape[1])
    if not _dense(out, (n, hv, D), torch.bfloat16) or not (_meta(qsl, s + 1) and _meta(sidx, s) and _meta(init, s)):
        return _skip("layout", out=out, qsl=qsl, sidx=sidx, init=init)
    values = [
        qkv.data_ptr(), ba.data_ptr(), gp.data_ptr(), state.data_ptr(), qsl.data_ptr(), sidx.data_ptr(), init.data_ptr(), out.data_ptr(),
        s, n, lq, lb, nslot, ss,
    ]  # fmt: skip
    return _launch(f"gdn_rec_pf_{tier}", values)


# ─── 投机解码验证一步 ───


def conv_spec(
    x: torch.Tensor,
    w4: torch.Tensor,
    conv_state: torch.Tensor,
    qsl: torch.Tensor,
    src: torch.Tensor,
    init: torch.Tensor,
    dst: torch.Tensor,
    out: torch.Tensor,
) -> bool:
    """验证一步的因果卷积：S 条序列（``qsl``、``init`` 同 :func:`conv_prefill`），起点窗口从槽 ``src[s]`` 读，第 t 个 token 之后的窗口
    写进槽 ``dst[t]``（≤ 0 不写；``dst`` 有 N 项）。``src`` 无效的序列什么都不写。"""
    n, c = int(out.shape[0]), int(w4.shape[1])
    s = int(src.shape[0])
    if n == 0 or s == 0:
        return True
    lx = _rows(x, c, torch.bfloat16)
    if c % CONV_CH or lx is None or int(x.shape[0]) < n:
        return _skip("shape")
    nslot, ss = int(conv_state.shape[0]), _slots(conv_state, (3, c), torch.bfloat16)
    if ss is None or not (_dense(w4, (4, c), torch.bfloat16) and _dense(out, (n, c), torch.bfloat16)):
        return _skip("layout", w4=w4, conv_state=conv_state, out=out)
    if not (_meta(qsl, s + 1) and _meta(src, s) and _meta(init, s) and _meta(dst, n)):
        return _skip("layout", qsl=qsl, src=src, init=init, dst=dst)
    values = [
        x.data_ptr(), w4.data_ptr(), conv_state.data_ptr(), qsl.data_ptr(), src.data_ptr(), init.data_ptr(), dst.data_ptr(), out.data_ptr(),
        s, n, lx, nslot, ss,
    ]  # fmt: skip
    return _launch(f"gdn_conv_sp_c{c}", values)


def rec_spec(
    qkv: torch.Tensor,
    ba: torch.Tensor,
    gp: torch.Tensor,
    state: torch.Tensor,
    qsl: torch.Tensor,
    src: torch.Tensor,
    init: torch.Tensor,
    dst: torch.Tensor,
    out: torch.Tensor,
    *,
    hk: int,
) -> bool:
    """验证一步的 gated delta rule：同 :func:`rec_prefill`，起点状态从槽 ``src[s]`` 读、第 t 个 token 之后的状态写进槽 ``dst[t]``；``out [N, HV, D]``。"""
    n, s = int(out.shape[0]), int(src.shape[0])
    if n == 0 or s == 0:
        return True
    got = _rec_common(qkv, ba, gp, state, hk, n)
    if isinstance(got, str):
        return _skip(got)
    tier, lq, lb, nslot, ss = got
    hv = int(state.shape[1])
    if not _dense(out, (n, hv, D), torch.bfloat16) or not (_meta(qsl, s + 1) and _meta(src, s) and _meta(init, s) and _meta(dst, n)):
        return _skip("layout", out=out, qsl=qsl, src=src, init=init, dst=dst)
    values = [
        qkv.data_ptr(), ba.data_ptr(), gp.data_ptr(), state.data_ptr(), qsl.data_ptr(), src.data_ptr(), init.data_ptr(), dst.data_ptr(),
        out.data_ptr(), s, n, lq, lb, nslot, ss,
    ]  # fmt: skip
    return _launch(f"gdn_rec_sp_{tier}", values)


# ─── 门控 RMSNorm 与输出门 ───


def gated_norm(x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float, out: torch.Tensor) -> bool:
    """``x [T, HV, D]``（递推件的输出）、``z [T, ≥HV·D]``（in_proj_qkvz 输出里 z 那一段，行距任意）、``weight [D]`` bf16 ⇒
    ``out [T, HV · D]`` 紧排（out_proj 的输入）。"""
    t = int(x.shape[0])
    if t == 0:
        return True
    hv = int(x.shape[1]) if x.dim() == 3 else 0
    if hv == 0 or (hv > 8 and hv % 8) or x.shape[2] != D:
        return _skip("shape")
    lz = _rows(z, hv * D, torch.bfloat16)
    if lz is None or not (_dense(x, (t, hv, D), torch.bfloat16) and _dense(weight, (D,), torch.bfloat16) and _dense(out, (t, hv * D), torch.bfloat16)):
        return _skip("layout")
    return _launch(f"gdn_gnorm_hv{hv}", [x.data_ptr(), z.data_ptr(), weight.data_ptr(), out.data_ptr(), t, lz, _f32_bits(eps)])


def attn_gate(o: torch.Tensor, gate: torch.Tensor, out: torch.Tensor, *, heads: int) -> bool:
    """``o [T, H · 256]``（注意力输出）、``gate``：qkv_proj 输出里第 0 个头的门那一段起的视图（``[T, ≥(2H − 1) · 256]``，行距任意；
    第 h 个头的门在一行里第 2h · 256 个元素起）⇒ ``out [T, H · 256]`` 紧排。"""
    t = int(o.shape[0])
    if t == 0:
        return True
    lg = _rows(gate, (2 * heads - 1) * ATT_D, torch.bfloat16)
    if heads <= 0 or lg is None:
        return _skip("shape")
    if not (_dense(o, (t, heads * ATT_D), torch.bfloat16) and _dense(out, (t, heads * ATT_D), torch.bfloat16)):
        return _skip("layout")
    return _launch(f"gdn_attn_gate_h{heads}", [o.data_ptr(), gate.data_ptr(), out.data_ptr(), t, lg])
