"""一次调用的（dtype、版式类）：登记门卫按它查 lock 里的审计结论。

只看张量的元数据（形状、行距、dtype），不碰设备。版式类按逐元素算子的语义分：

- ``contig``：各输入同形、都连续；
- ``strided``：带运行期行距的 N 维，如 ``x[:, :k]``：最内维行距为 1，外层行距互不重叠；
- ``broadcast``：含零行距的只读广播输入：0 维标量、行广播、列广播，或显式 ``expand`` 出来的视图；
- ``other``：其它（任意步长：转置、最内维行距不是 1、互相重叠），预期拒。

被写的张量不许有零行距，也不许比结果小（那不是一次逐元素的原地写）。形状对不上广播的归 ``other``，
由回退去走 torch 自己的报错，不在这里抛。
"""

from typing import NamedTuple

import torch

from torch_dope import catalog

_NAMES = {
    torch.bfloat16: "bf16",
    torch.float32: "f32",
    torch.int8: "i8",
    torch.int16: "i16",
    torch.int32: "i32",
    torch.int64: "i64",
    torch.bool: "bool",
}
# 版式类的轻重：一次调用取各操作数里最重的那一档。
_RANK = {"contig": 0, "strided": 1, "broadcast": 2, "other": 3}


class Operand(NamedTuple):
    """一个张量操作数的元数据；``dtype`` 是 dtype 面里的名字，面外的写成 torch 的名字（报错点名用）。"""

    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: str
    written: bool = False
    name: str = ""


def dtype_name(dtype: torch.dtype) -> str | None:
    """dtype 面里的名字（bf16、f32、i8、i16、i32、i64、bool）；面外的返回 ``None``。"""
    return _NAMES.get(dtype)


def operand_of(tensor: torch.Tensor, *, written: bool = False, name: str = "") -> Operand:
    face = dtype_name(tensor.dtype)
    return Operand(
        tuple(tensor.shape),
        tuple(tensor.stride()),
        face if face is not None else str(tensor.dtype).removeprefix("torch."),
        written,
        name,
    )


def virtual_scalar(dtype: str, name: str = "<标量>") -> Operand:
    """标量将被物化成的 0 维张量：还没分配，先按它的元数据分类，拒收的调用就不白分配。"""
    return Operand((), (), dtype, False, name)


def call_dtype(operands: list[Operand]) -> tuple[str | None, str | None]:
    """这一次调用的 dtype：``(名字, None)``；定不了是 ``(None, 原因)``。

    bool 操作数与别的 dtype 并存时是掩码（``where`` 的条件），不计入；全是 bool 才是 bool。
    面外的 dtype、混合的 dtype 都定不了：审计只验过同 dtype 的调用，没验过的组合不放行。
    """
    names = [operand.dtype for operand in operands]
    if not names:
        return None, "没有张量实参"
    outside = sorted({name for name in names if name not in catalog.DTYPES})
    if outside:
        return None, f"dtype {'、'.join(outside)} 不在 dtype 面内（{'、'.join(catalog.DTYPES)}）"
    values = {name for name in names if name != "bool"} or {"bool"}
    if len(values) > 1:
        return None, f"混合 dtype（{'、'.join(sorted(values))}）：审计只验过同 dtype 的调用"
    return next(iter(values)), None


def written_dtype(operands: list[Operand]) -> tuple[str | None, str | None]:
    """被写的操作数的 dtype 当这次调用的 dtype（拷贝：源与目标可以不同）；每个操作数的 dtype 都要在面内。"""
    outside = sorted({o.dtype for o in operands if o.dtype not in catalog.DTYPES})
    if outside:
        return None, f"dtype {'、'.join(outside)} 不在 dtype 面内（{'、'.join(catalog.DTYPES)}）"
    written = [o for o in operands if o.written]
    if len(written) != 1:
        return None, "要恰有一个被写的张量"
    return written[0].dtype, None


def _row_compatible(kept: list[tuple[int, int]]) -> bool:
    """外层到内层 ``(长度, 行距)``：最内维行距为 1，外层行距不小于内层的跨度（互不重叠）。"""
    if not kept:
        return True
    if kept[-1][1] != 1:
        return False
    return all(
        outer_stride >= inner_size * inner_stride
        for (_, outer_stride), (inner_size, inner_stride) in zip(kept, kept[1:], strict=False)
    )


def _contiguous(kept: list[tuple[int, int]]) -> bool:
    expected = 1
    for size, stride in reversed(kept):
        if stride != expected:
            return False
        expected *= size
    return True


def _operand_class(operand: Operand, out_shape: tuple[int, ...]) -> str:
    pad = len(out_shape) - len(operand.shape)
    shape = (1,) * pad + operand.shape
    stride = (0,) * pad + operand.stride
    broadcasts = False
    kept: list[tuple[int, int]] = []
    for size, step, out_size in zip(shape, stride, out_shape, strict=True):
        if size == 1:
            broadcasts = broadcasts or out_size != 1
            continue
        if step == 0:  # 显式 expand 出来的视图：同一个元素被读很多次
            broadcasts = True
            continue
        kept.append((size, step))
    if operand.written and (broadcasts or operand.shape != out_shape):
        return "other"
    if not _row_compatible(kept):
        return "other"
    if broadcasts:
        return "broadcast"
    return "contig" if _contiguous(kept) else "strided"


def classify_layout(operands: list[Operand], *, own: bool = False) -> str:
    """这一次调用的版式类：``contig``、``strided``、``broadcast`` 或 ``other``。

    ``own`` 为真时每个操作数按自己的形状分类、互不广播（``cat`` 的输入长度不同）：只会是前三类里的
    ``contig``、``strided`` 与 ``other``。
    """
    if own:
        shapes = [operand.shape for operand in operands]
    else:
        try:
            common = tuple(torch.broadcast_shapes(*[operand.shape for operand in operands]))
        except RuntimeError:
            return "other"
        shapes = [common] * len(operands)
    worst = "contig"
    for operand, out_shape in zip(operands, shapes, strict=True):
        kind = _operand_class(operand, out_shape)
        if _RANK[kind] > _RANK[worst]:
            worst = kind
    return worst


#: 逐元素、带广播的候选：交给 impl 之前先并维（见 :func:`coalesce`）
COALESCED = frozenset(
    {
        "aten::add.Tensor",
        "aten::sub.Tensor",
        "aten::mul.Tensor",
        "aten::div.Tensor",
        "aten::where.self",
        "aten::eq.Tensor",
        "aten::lt.Tensor",
        "aten::le.Tensor",
        "aten::bitwise_and.Tensor",
    }
)


def coalesce(tensors: list[torch.Tensor]) -> tuple[list[torch.Tensor], tuple[int, ...]] | None:
    """逐元素调用的并维：返回（并维后的视图，结果的原形状），并不动（维数没少）时返回 ``None``。

    所有操作数（按广播展开到结果的形状）在相邻两维上都「外维行距 = 内维行距 × 内维长」时，两维并成一维；
    长度 1 的维丢掉。

    广播的操作数在并出来的维上行距是 0，交出去写成长度 1（``[N, C, 1, 1]`` 对 ``[N, C, H, W]`` 变成
    ``[N·C, 1]`` 对 ``[N·C, H·W]`` 的列广播）：设备编译链收二维的行、列广播，不收四维里夹着长度 1 的广播。
    同一块内存、同一组元素，只是换了看法，结果逐位不变。0 维操作数（物化的标量）原样留着。
    """
    shaped = [t for t in tensors if t.dim() > 0]
    if not shaped:
        return None
    out_shape = tuple(torch.broadcast_shapes(*(t.shape for t in shaped)))
    strides = [t.expand(out_shape).stride() for t in shaped]
    groups: list[list[int]] = []  # 由内到外：[长度, 各操作数的行距…]
    for dim in reversed(range(len(out_shape))):
        size = out_shape[dim]
        if size == 1:
            continue
        here = [s[dim] for s in strides]
        if groups and all(h == g * groups[-1][0] for h, g in zip(here, groups[-1][1:], strict=True)):
            groups[-1][0] *= size
        else:
            groups.append([size, *here])
    if len(groups) >= len(out_shape):
        return None
    groups.reverse()
    views = iter(
        t.as_strided(
            [g[0] if g[1 + i] else 1 for g in groups] or [1],
            [g[1 + i] for g in groups] or [1],
        )
        for i, t in enumerate(shaped)
    )
    return [next(views) if t.dim() > 0 else t for t in tensors], out_shape


#: 逐元素的候选（带广播的与单输入的）：函数式调用先按内存次序换维（见 :func:`memory_order`）
ELEMENTWISE = COALESCED | frozenset(
    {
        "aten::abs",
        "aten::neg",
        "aten::exp",
        "aten::log",
        "aten::sin",
        "aten::cos",
        "aten::sqrt",
        "aten::rsqrt",
        "aten::reciprocal",
        "aten::sigmoid",
        "aten::silu",
    }
)


def memory_order(tensors: list[torch.Tensor]) -> list[int] | None:
    """逐元素调用该按哪个维次序算：回一个置换（换完再算、结果换回来），不用换回 ``None``。

    - 有不带广播的操作数、它按某个置换内维连续、外层行距对齐（``x.t()``、``movedim`` 出来的视图）：
      按它的内存次序；
    - 全是广播的（``a[None, :] − b[:, None]``）、结果最内维不到 64 B 而别的维够宽：最宽的维放到最内
      （写回 DDR 一行至少 32 B，``[1000, 2]`` 的 f32 每行 8 B 写不了；换成 ``[2, 1000]`` 算，
      结果以换过维的视图交回）。
    逐元素的结果与次序无关，换维不改任何一个值。
    """
    shaped = [t for t in tensors if t.dim() > 0]
    if not shaped:
        return None
    out_shape = tuple(torch.broadcast_shapes(*(t.shape for t in shaped)))
    n = len(out_shape)
    if n < 2:
        return None
    expanded = [t.expand(out_shape) for t in shaped]
    dense = [
        e for e in expanded if all(st or size == 1 for st, size in zip(e.stride(), e.shape, strict=True))
    ]
    if dense:
        strides = dense[0].stride()
        order = sorted(range(n), key=lambda d: (out_shape[d] > 1, -strides[d], d))
        moved = dense[0].permute(order)
        if moved.stride(-1) != 1 or any(st * moved.element_size() % 64 for st in moved.stride()[:-1] if st):
            return None  # 换完要是内维连续、外层行距对齐的（带行距的也行）
    else:
        unit = shaped[0].element_size()
        widest = max(range(n), key=lambda d: (out_shape[d], -d))
        if out_shape[-1] * unit >= 64 or out_shape[widest] * unit < 64:
            return None
        order = [d for d in range(n) if d != widest] + [widest]
    return None if order == list(range(n)) else order
