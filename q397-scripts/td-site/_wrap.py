"""登记的内核外面的包壳：每个登记的函数外包一层，次序固定。

① 零元素：不发射、不碰设备，按 schema 造空结果；输入里有没有元素的、结果却有元素的（对空的维度求和：矩阵乘的
   内维为 0，结果是全 0；求平均是 NaN）不造——值要照 torch 的语义算，交回退策略
   （``precondition``，码 ``arguments``）；meta 算不出结果形状的（布尔掩码：形状取决于数据）或在 meta 上
   就报错的，也交回退策略（错照 CPU 上那句报）；
   ① 之后、② 之前，取数算子（``_profiles`` 写了 ``bounds`` 的）核下标的界：读回下标、照 torch 在 CPU 上的
   语义核，越界抛 torch 的那句错、不发射（设备上的取数 kernel 发不出错，只把下标夹在表内）；录图时读不回，
   不核；
② dtype 或版式类不在收的范围 ⇒ 交回退策略（``precondition``，码 ``dtype`` 或 ``layout``，消息带 lock 里的
   拒收原因），已知会失败的（算子、dtype、版式）也在这一步直接交回退；
③ 每个张量实参的 ``data_ptr()`` 是 64 的倍数，否则 ``precondition:misaligned``，点名实参，
   不替调用方对齐、不拷贝；
④ 标量与原地：浮点标量按 ``scalars`` 处理，原地与 ``.out`` 异地算再拷回；
   bool 张量**原样交**：``int8`` 视图在 FlagGems 本地分支生成的 wrapper 里做（每个输入一个 ``is_bool`` 旗），
   门卫再转一遍会让 ``where_self`` 的 ``condition.dtype == torch.bool`` 断言失败、``bitwise_and`` 按整型算；
⑤ 计数 ``torch.native.<名>``；
⑥ 调 ``impl``（``_profiles`` 写了 ``zero_dim_as_row`` 的，0 维的 ``self`` 换成长 1 的一维交、结果变回 0 维）：
   ``AssemblyError`` 按类名认（它定义在 triton-dope，torch-dope 不 import 它）⇒ 交回退策略
   （``assembly``）；同一个特化的失败由编译入口记住、不再重跑工具链（``torch_dope._spec_memory``，键是
   Triton 的特化键，不是这里按 dtype、版式粗记）；设备层的 ``Rejected``
   （发射前的前置条件，码见 ``PRECONDITION_CODES``）⇒ 交回退策略（``precondition``，码取设备层的）；
   其余异常（工具链级、发射之后的故障、设备级的 ``Rejected``、调用方的参数错）原样传出，任何模式都不回退。

回退经模块边界 ``torch_dope._fallback``（C++ 的 ``_C.fallback_call``）；没有它是明确的报错，不静默照跑。

标量的几条约定：只有**浮点**标量归 ``scalars`` 管；
整型与 bool 的 Python 标量原样交给 impl。
Python 浮点出现在 Tensor 形参的位置（``x + 1.5`` 调的是 ``add.Tensor``，C++ 把包装数交成 Python 数）、出现在
Scalar 形参的位置、和 0 维 CPU 张量，一律当标量：0 维 CPU 张量先 ``item()`` 成 Python 数。
``materialize`` 的 dtype 取 ``torch.result_type`` 对（主张量，标量）的结果，与 CPU 上的类型提升一致；
物化出来的 0 维张量参与同 dtype 的核对，所以与主张量 dtype 不同的（整型张量配浮点标量）被拒。
``constexpr`` 烘进去的值进 Triton 的特化键，编译失败的记忆（``_spec_memory``）自然按它分：
指数 3 编不过不等于指数 2 编不过。
"""

import threading
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import torch

from torch_dope import _counters, _fallback, _layout, _profiles, _scalars, catalog

MAX_CONSTEXPR_VALUES = _scalars.MAX_CONSTEXPR_VALUES
ALIGN = 64

# 设备层在发射之前拒绝（设备没被碰过）的码：可按前置条件回退。
# 其余的码（device_not_open、evidence_incomplete、pool_exhausted、stale_buffer、image_rejected……）是设备状态或
# 发射之后的事，原样抛出，不回退。
PRECONDITION_CODES = frozenset(
    {
        "misaligned",
        "aliased_write",
        "unknown_pointer",
        "out_of_bounds",
        "scalar_out_of_range",
        "stride_invalid",
        "scalar_mismatch",
        "grid_mismatch",
        "abi_mismatch",
        "launch_refused",
        "construct_refused",
        "construct_pending",
        "grid_unsupported",
        "precondition_failed",
    }
)

VARIANTS = ("function", "inplace", "out")
#: 读回下标核界的计数（每核一次加一）：``torch.bounds.<重载>``
BOUNDS_PREFIX = "torch.bounds."
#: 二维逐元素调用编不过时按行拆开算的行数上限（:meth:`GatedKernel._by_rows`）
ROW_SPLIT = 8
# ``_empty_result`` 的返回：输入里有没有元素的张量，按 schema 算出来的结果却有元素（空的内维）。
HAS_ELEMENTS = object()
# ``_empty_result`` 的返回：meta 上算不出结果的形状（布尔掩码的 nonzero 没有 meta 实现），或 meta 就报错
# （下标的 dtype 不对、形状广播不上：meta 报的是 RuntimeError，CPU 上是 IndexError）。
META_UNKNOWN = object()
# 标量形参里不是被运算的数、而是算法的参数的：不参与物化与 dtype 提升，原样交给 impl（add、sub 的 ``alpha``，
# impl 自己判 ``alpha != 1``；物化成 0 维 dope 张量，那个比较就成了设备上的比较）。
PARAMETERS = frozenset({"alpha"})


def resolve_op(name: str):
    """``aten::add.Tensor`` ⇒ ``torch.ops.aten.add.Tensor``；torch 里没有这个重载是 ValueError。"""
    base, overload = catalog.split_name(name)
    try:
        return getattr(getattr(torch.ops.aten, base), overload if overload is not None else "default")
    except AttributeError as error:
        raise ValueError(f"torch 里没有这个重载：{name}") from error


def _kind(arg) -> str:
    text = str(arg.type)
    if text in ("Tensor", "Optional[Tensor]"):
        return "tensor"
    if text in ("List[Tensor]", "Optional[List[Tensor]]", "List[Optional[Tensor]]"):
        return "tensor_list"
    if text in ("number", "Optional[number]"):
        return "scalar"
    return "other"


def _is_assembly_error(error: BaseException) -> bool:
    return any(cls.__name__ == "AssemblyError" for cls in type(error).__mro__)


def _precondition_rejection(error: BaseException):
    try:
        from dopeadapter.eager import Rejected
    except ImportError:
        return None
    return error if isinstance(error, Rejected) and error.code in PRECONDITION_CODES else None


class Ref(NamedTuple):
    """实参在调用里的位置：``("p", 下标)`` 或 ``("k", 名字)``；列表里的某一项另带 ``index``。"""

    where: str
    key: int | str
    index: int | None
    name: str
    written: bool


class TensorRef(NamedTuple):
    ref: Ref
    tensor: torch.Tensor


class ScalarRef(NamedTuple):
    ref: Ref
    value: Any  # Python 数；0 维 CPU 张量已经 item() 成 Python 数
    origin: str  # ``wrapped``（Tensor 形参位置上的 Python 数）、``cpu_tensor``、``scalar``（Scalar 形参）


@dataclass
class Analysis:
    """对一次调用的分析：不拒收、不分配、不碰设备。审计驱动与包壳共用它，保证审计的就是门卫会交给 impl 的。"""

    tensors: list[TensorRef]
    scalars: list[ScalarRef]
    operands: list[_layout.Operand]
    dtype: str | None
    problem: str | None
    layout: str
    floats: list[ScalarRef]
    scalar_mode: str  # 这一次实际用的：none、constexpr 或 materialize（constexpr 超了上限会转成 materialize）
    principal: torch.Tensor | None
    empty: bool = False
    constexpr_key: tuple = field(default=())


@dataclass
class State:
    """一个候选的几个重载（函数式、原地、``.out``）共用的可变状态。"""

    lock: threading.Lock = field(default_factory=threading.Lock)
    constexpr_seen: set[tuple] = field(default_factory=set)


def _device_error(name: str, tensor: torch.Tensor) -> RuntimeError:
    return RuntimeError(
        f"Expected all tensors to be on the same device, but found at least two devices, dope:0 and "
        f"{tensor.device}!（实参 {name}：dope 上的算子不收别的设备上带元素的张量）"
    )


def _tiny_cat(args, kwargs):
    """结果至多 64 B 的 cat 交 calBLAS 的小块搬运；做不了回 ``None``。

    切片起点不在 64 B 边界上（``torch.cat([timestep] * 2)``），拷贝 kernel 收不了。
    """
    from torch_dope import calblas

    lib = calblas.library()
    tensors = args[0] if args else kwargs.get("tensors")
    dim = args[1] if len(args) > 1 else kwargs.get("dim", 0)
    return None if lib is None else lib.tiny_cat(list(tensors), dim)


def _to_meta(value):
    if isinstance(value, torch.Tensor):
        return torch.empty_strided(
            tuple(value.shape), tuple(value.stride()), dtype=value.dtype, device="meta"
        )
    if isinstance(value, torch.device) and value.type == "dope":
        return torch.device("meta")
    if isinstance(value, (list, tuple)):
        return type(value)(_to_meta(item) for item in value)
    return value


def _float_key(value: float) -> str:
    return float(value).hex()


class GatedKernel:
    """一个登记算子的包壳。``__call__`` 的形状就是调度器调 Python 内核的形状：``(*args, **kwargs)``。

    ``op`` 是被登记（也就是被调到）的重载；``functional_op`` 是它对应的函数式重载
    （原地版与 ``.out`` 版用它造空结果，函数式版就是它自己）；
    ``accepted`` 是 lock 里判 accept 的（dtype、版式）行；``lock`` 只用来给拒收消息带原因。
    ``variant``：``function`` 直接算；``inplace`` 与 ``out`` 调函数式的 ``impl`` 算到新缓冲，
    再拷回 ``self`` 或 ``out``。
    """

    def __init__(
        self,
        op,
        candidate: catalog.Candidate,
        accepted: dict,
        lock: catalog.Lock | None,
        impl,
        *,
        variant: str = "function",
        functional_op=None,
        state: State | None = None,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant 只认 {'、'.join(VARIANTS)}，给的是 {variant!r}")
        self.op = op
        self.candidate = candidate
        self.accepted = accepted
        self.lock = lock
        self.fn = impl  # 不叫 impl：源码扫描认 `.impl(` 为 Library.impl 的调用
        self.variant = variant
        self.functional_op = functional_op if functional_op is not None else op
        self.state = state if state is not None else State()
        schema = op._schema
        self.name = (
            "aten::"
            + schema.name.removeprefix("aten::")
            + ("." + schema.overload_name if schema.overload_name else "")
        )
        arguments = schema.arguments
        self._positional = [arg.name for arg in arguments if not arg.kwarg_only]
        self._info = {
            arg.name: (_kind(arg), arg.alias_info is not None and arg.alias_info.is_write)
            for arg in arguments
        }
        self._returns_alias = bool(schema.returns) and schema.returns[0].alias_info is not None
        profile = _profiles.PROFILES.get(candidate.name)
        self._index_args = profile.index_args if profile is not None else frozenset()
        self._zero_dim_as_row = profile is not None and profile.zero_dim_as_row
        self._bounds = profile.bounds if profile is not None else None

    def __repr__(self) -> str:
        return f"<GatedKernel {self.name} {self.variant} impl={self.candidate.impl}>"

    # ───────────── 分析：不拒收、不分配 ─────────────

    def _entries(self, args, kwargs):
        for index, value in enumerate(args):
            if index < len(self._positional):
                yield "p", index, self._positional[index], value
        for name, value in kwargs.items():
            yield "k", name, name, value

    def _scan(self, args, kwargs):
        tensors: list[TensorRef] = []
        scalars: list[ScalarRef] = []
        for where, key, name, value in self._entries(args, kwargs):
            kind, written = self._info.get(name, ("other", False))
            ref = Ref(where, key, None, name, written)
            if kind == "tensor" and value is not None:
                if isinstance(value, torch.Tensor):
                    if value.device.type == "dope":
                        tensors.append(TensorRef(ref, value))
                    elif value.device.type == "cpu" and value.dim() == 0:
                        scalars.append(ScalarRef(ref, value.item(), "cpu_tensor"))
                    else:
                        raise _device_error(name, value)
                elif isinstance(value, (bool, int, float, complex)):
                    scalars.append(ScalarRef(ref, value, "wrapped"))
            elif kind == "tensor_list" and value is not None:
                for index, item in enumerate(value):
                    if isinstance(item, torch.Tensor):
                        if item.device.type != "dope":
                            if name in self._index_args:
                                continue  # 下标可以在 CPU 上（``x[cpu 下标]`` 合法）：实参约定去拒，交回退
                            raise _device_error(name, item)
                        tensors.append(TensorRef(ref._replace(index=index), item))
            elif (
                kind == "scalar" and isinstance(value, (bool, int, float, complex)) and name not in PARAMETERS
            ):
                scalars.append(ScalarRef(ref, value, "scalar"))
        return tensors, scalars

    def analyse(self, args, kwargs) -> Analysis:
        """分析一次调用：哪些是张量、哪些是标量、这一次的（dtype、版式）。"""
        tensors, scalars = self._scan(args, kwargs)
        if self.variant == "out":
            tensors_for_kernel = [t for t in tensors if not t.ref.written]
        else:
            tensors_for_kernel = tensors
        profile = _profiles.PROFILES.get(self.candidate.name)
        indices: list[TensorRef] = []
        if profile is None:
            empty = any(t.tensor.numel() == 0 for t in tensors_for_kernel)
        else:
            indices = [t for t in tensors_for_kernel if t.ref.name in profile.index_args]
            tensors_for_kernel = [t for t in tensors_for_kernel if t.ref.name not in profile.index_args]
            if profile.empty_when == "output":
                empty = bool(tensors_for_kernel) and all(t.tensor.numel() == 0 for t in tensors_for_kernel)
                tensors_for_kernel = [t for t in tensors_for_kernel if t.tensor.numel() != 0]
            elif profile.empty_when == "never":
                empty = False  # 结果由 impl 定大小（out 进来时没有元素）：不按零元素短路
            else:
                empty = any(t.tensor.numel() == 0 for t in (*tensors_for_kernel, *indices))
        floats = [s for s in scalars if isinstance(s.value, float)]
        problem = None
        if any(isinstance(s.value, complex) for s in scalars):
            problem = "复数标量不在 dtype 面内"
        principal = next((t.tensor for t in tensors_for_kernel if t.tensor.dtype != torch.bool), None)
        if principal is None and tensors_for_kernel:
            principal = tensors_for_kernel[0].tensor

        mode = self.candidate.scalars
        constexpr_key: tuple = ()
        if floats and mode == "constexpr":
            constexpr_key = tuple(_float_key(s.value) for s in floats)
            with self.state.lock:
                exceeded = (
                    constexpr_key not in self.state.constexpr_seen
                    and len(self.state.constexpr_seen) >= MAX_CONSTEXPR_VALUES
                )
            if exceeded:
                mode, constexpr_key = "materialize", ()

        operands = [
            _layout.operand_of(
                t.tensor, written=t.ref.written and self.variant == "function", name=t.ref.name
            )
            for t in tensors_for_kernel
        ]
        if floats and mode == "materialize" and principal is not None:
            for scalar in floats:
                promoted = torch.result_type(principal, scalar.value)
                operands.append(
                    _layout.virtual_scalar(
                        _layout.dtype_name(promoted) or str(promoted).removeprefix("torch."), scalar.ref.name
                    )
                )
        if profile is not None and profile.dtype_from == "written":
            dtype, dtype_problem = _layout.written_dtype(operands)
            outside = sorted({o.dtype for o in operands if o.dtype not in self.candidate.dtypes})
            if dtype_problem is None and outside:
                dtype, dtype_problem = (
                    None,
                    (
                        f"dtype {'、'.join(outside)} 不在 registry.toml 为它声明的"
                        f" {'、'.join(self.candidate.dtypes)} 里"
                        "（审计里源取这几种）"
                    ),
                )
        else:
            dtype, dtype_problem = _layout.call_dtype(operands)
        problem = problem or dtype_problem
        own = profile is not None and profile.own_layout
        layout = _layout.classify_layout(operands, own=own) if operands else "other"
        return Analysis(
            [*tensors_for_kernel, *indices],
            scalars,
            operands,
            None if problem else dtype,
            problem,
            layout,
            floats,
            mode,
            principal,
            empty,
            constexpr_key,
        )

    # ───────────── 改写：给 impl 的实参 ─────────────

    def rewrite(self, analysis: Analysis, args, kwargs):
        """造交给 ``impl`` 的实参：浮点标量按模式处理，0 维 CPU 张量换成 Python 数；bool 张量原样。

        物化会分配设备内存，所以只在所有拒收之后做；返回 ``(args, kwargs)``。
        """
        new_args, new_kwargs = list(args), dict(kwargs)
        lists: dict[tuple, list] = {}

        def put(ref: Ref, value) -> None:
            if ref.index is None:
                if ref.where == "p":
                    new_args[ref.key] = value
                else:
                    new_kwargs[ref.key] = value
                return
            slot = (ref.where, ref.key)
            if slot not in lists:
                original = args[ref.key] if ref.where == "p" else kwargs[ref.key]
                lists[slot] = list(original)
                put(ref._replace(index=None), lists[slot])
            lists[slot][ref.index] = value

        floats = {id(s): s for s in analysis.floats}
        for scalar in analysis.scalars:
            if (
                id(scalar) in floats
                and analysis.scalar_mode == "materialize"
                and analysis.principal is not None
            ):
                promoted = torch.result_type(analysis.principal, scalar.value)
                device_index = analysis.principal.device.index or 0
                put(scalar.ref, _scalars.DEFAULT.get(scalar.value, promoted, device_index))
                _counters.count(_counters.SCALAR_MATERIALIZED)
            elif scalar.origin == "cpu_tensor":  # 0 维 CPU 张量换成它的 Python 数
                put(scalar.ref, scalar.value)
        if analysis.floats and analysis.scalar_mode == "constexpr":
            with self.state.lock:
                self.state.constexpr_seen.add(analysis.constexpr_key)
        if self.variant == "out":
            new_kwargs.pop("out", None)
        return tuple(new_args), new_kwargs

    # ───────────── 拒收 ─────────────

    def _precondition(self, code: str, text: str) -> str:
        return f"[dope:precondition:{code}] {self.name}：{text}"

    def _bind(self, args, kwargs) -> dict:
        bound = dict(zip(self._positional, args, strict=False))
        bound.update(kwargs)
        return bound

    def _arguments(self, args, kwargs) -> str | None:
        """算子自己的实参约束（``_profiles`` 的 ``check``）：不收就返回报错第一行。"""
        profile = _profiles.PROFILES.get(self.candidate.name)
        if profile is None or profile.check is None:
            return None
        why = profile.check(self._bind(args, kwargs))
        return None if why is None else self._precondition("arguments", why)

    def _refusal(self, analysis: Analysis) -> str | None:
        """② dtype 与版式：不在收的范围就返回报错第一行，收了返回 ``None``。"""
        if analysis.dtype is None:
            return self._precondition("dtype", analysis.problem)
        dtype, layout = analysis.dtype, analysis.layout
        if dtype not in self.candidate.dtypes:
            return self._precondition(
                "dtype", f"dtype {dtype} 不在 registry.toml 为它声明的 {'、'.join(self.candidate.dtypes)} 里"
            )
        if (dtype, layout) in self.accepted:
            return None
        if not any(key[0] == dtype for key in self.accepted):
            code, what = "dtype", f"dtype {dtype} 的各种版式都没被审计收"
        else:
            code, what = "layout", f"版式类 {layout}（dtype {dtype}）不在收的范围"
        row = self.lock.row(self.candidate.name, dtype, layout) if self.lock is not None else None
        if row is not None and row.reasons:
            why = "审计拒：" + catalog.describe_reasons(row.reasons)
        elif row is not None:
            why = "审计的结论是收，但这个重载登记时没有它（lock 与登记对不上）"
        elif layout == "other":
            why = "任意步长没有被审计收的"
        else:
            why = "registry.lock.json 里没有审计结论（候选表没声明这个版式，或还没审计）"
        return self._precondition(code, f"{what}：{why}")

    def _in_memory_order(self, args, kwargs):
        """逐元素的函数式调用按内存次序换维算（:func:`_layout.memory_order`），结果换回。

        不用换回 ``None``。
        """
        tensors = [a for a in args if isinstance(a, torch.Tensor)]
        if len(tensors) != len([a for a in (*args, *kwargs.values()) if isinstance(a, torch.Tensor)]):
            return None  # 关键字里的张量不动
        order = _layout.memory_order(tensors)
        if order is None:
            return None
        shape = tuple(torch.broadcast_shapes(*(t.shape for t in tensors if t.dim() > 0)))
        moved = [
            a.expand(shape).permute(order) if isinstance(a, torch.Tensor) and a.dim() > 0 else a for a in args
        ]
        result = self(*moved, **kwargs)
        inverse = sorted(range(len(order)), key=order.__getitem__)
        return result.permute(inverse)

    def _by_rows(self, args, kwargs):
        """二维的逐元素调用编不过时（带零行距的广播加上不整的列尾巴，docc 还不收）按行拆成一维算。

        每行的操作数是连续的一段（起址对齐）或一个标量的广播（0 维，不对齐的由 :meth:`_realigned` 搬）；
        结果写进行距补到 64 B 的缓冲，交回 ``[:, :N]`` 的视图。只收函数式、至多 ``ROW_SPLIT`` 行。
        做不了回 ``None``。
        """
        if self.variant != "function" or self.candidate.name not in _layout.ELEMENTWISE or kwargs:
            return None
        tensors = [a for a in args if isinstance(a, torch.Tensor) and a.dim() > 0]
        if not tensors:
            return None
        shape = tuple(torch.broadcast_shapes(*(t.shape for t in tensors)))
        if len(shape) != 2 or not 1 < shape[0] <= ROW_SPLIT:
            return None
        rows, n = shape
        out = None
        for r in range(rows):
            row_args = []
            for a in args:
                if not isinstance(a, torch.Tensor) or a.dim() == 0:
                    row_args.append(a)
                    continue
                row = a.expand(shape)[r]
                if row.stride(0) == 0:
                    row_args.append(row[0])
                elif row.stride(0) == 1 and not row.data_ptr() % ALIGN:
                    row_args.append(row)
                else:
                    return None
            result = self(*row_args)
            if out is None:
                pitch = -(-n * result.element_size() // ALIGN) * ALIGN // result.element_size()
                out = torch.empty((rows, pitch), dtype=result.dtype, device=result.device)
            out[r, :n].copy_(result.expand(n))
        _counters.count(_counters.NATIVE_PREFIX + self.name + ".by_rows")
        return out[:, :n]

    def _realigned(self, args, kwargs, analysis: Analysis):
        """不对齐的只读小张量（``sigmas[i]`` 一类）换成 calBLAS 搬出来的对齐副本。

        回（args, kwargs），做不了回 ``None``。
        """
        from torch_dope import calblas

        lib = calblas.library()
        if lib is None:
            return None
        new_args, new_kwargs = list(args), dict(kwargs)
        for entry in analysis.tensors:
            if not entry.tensor.data_ptr() % ALIGN:
                continue
            if entry.ref.index is not None or self._info.get(entry.ref.name, ("other", False))[1]:
                return None  # 列表里的、被写的不换
            copy = lib.realign(entry.tensor)
            if copy is None:
                return None
            if entry.ref.where == "p":
                new_args[entry.ref.key] = copy
            else:
                new_kwargs[entry.ref.key] = copy
        return tuple(new_args), new_kwargs

    def _check_bounds(self, args, kwargs) -> None:
        """下标的界（① 之后、② 之前）：越界抛 torch 在 CPU 上的那句错，不发射。

        录图时主机与设备之间的搬运被拒、读不回下标，不核：设备上的取数 kernel 把下标夹在表内，不读界外。
        """
        if self._bounds is None:
            return
        from torch_dope import _streams

        if _streams.is_current_stream_capturing():
            return
        _counters.count(BOUNDS_PREFIX + self.name)
        self._bounds(self._bind(args, kwargs))

    def _as_row(self, args, kwargs):
        """``zero_dim_as_row`` 的算子：0 维的 ``self``、``dim`` 是 0 或 -1 时换成长 1 的一维。

        回换过的（args, kwargs），不用换回 ``None``。
        """
        if not self._zero_dim_as_row:
            return None
        bound = self._bind(args, kwargs)
        x = bound.get("self")
        if not isinstance(x, torch.Tensor) or x.dim() != 0 or bound.get("dim") not in (0, -1):
            return None
        if args:
            return (x.reshape(1), *args[1:]), kwargs
        return args, {**kwargs, "self": x.reshape(1)}

    def _misaligned(self, analysis: Analysis) -> str | None:
        for entry in analysis.tensors:
            address = entry.tensor.data_ptr()
            if address % ALIGN:
                return self._precondition(
                    "misaligned",
                    f"实参 {entry.ref.name} 的 data_ptr {address:#x} 不是 {ALIGN} 的倍数"
                    "（子视图一类；不替调用方对齐，也不拷贝）",
                )
        return None

    def _float_scalar(self, analysis: Analysis) -> str | None:
        if analysis.floats and self.candidate.scalars == "none":
            names = "、".join(sorted({s.ref.name for s in analysis.floats}))
            return self._precondition(
                "float_scalar", f"实参 {names} 是浮点标量，而这个算子在 registry.toml 里的 scalars 是 none"
            )
        return None

    def _fallback(self, args, kwargs, kind: str, reason: str):
        from torch_dope import composite

        behind = composite.BEHIND_THE_GATE.get(self.candidate.name)
        if behind is not None:
            # 组合算子也管这个重载：门卫接不下的交给它（它自己再交回退入口），拒收的原因照样进追踪
            _fallback._Trace.record(self.op, args, kwargs, reason)
            return behind(*args, **kwargs)
        return _fallback.fallback_call(self.op, args, kwargs, kind, reason)

    def _assembly_reason(self, error: BaseException) -> str:
        parts = [f"kernel 编不过（{type(error).__name__}）"]
        for label, attribute in (
            ("阶段", "stage"),
            ("码", "code"),
            ("op", "op"),
            ("能力表", "capability"),
            ("上游", "upstream"),
        ):
            value = getattr(error, attribute, None)
            if value:
                parts.append(f"{label} {'、'.join(value) if isinstance(value, (tuple, list)) else value}")
        detail = getattr(error, "reason", None) or str(error)
        return f"[dope:assembly] {self.name}：{'，'.join(parts)}：{detail}"

    # ───────────── 空结果 ─────────────

    def _written_arg(self, args, kwargs):
        for entry in self._entries(args, kwargs):
            _, _, name, value = entry
            if self._info.get(name, ("other", False))[1]:
                return value
        return None

    def _empty_result(self, analysis: Analysis, args, kwargs):
        """① 零元素：不发射，按 schema 造空结果（形状与 dtype 取函数式重载的 meta 内核）。"""
        if self.variant == "inplace" or (self.variant == "function" and self._returns_alias):
            return self._written_arg(args, kwargs)
        meta_args, meta_kwargs = _to_meta(list(args)), {k: _to_meta(v) for k, v in kwargs.items()}
        if self.variant == "out":
            meta_kwargs.pop("out", None)
        try:
            meta = self.functional_op(*meta_args, **meta_kwargs)
        except Exception:  # noqa: BLE001 什么错都交回原来的路，由它照 CPU 报或算出来
            return META_UNKNOWN
        if any(
            isinstance(v, torch.Tensor) and v.numel() != 0
            for v in (meta if isinstance(meta, (list, tuple)) else (meta,))
        ):
            return HAS_ELEMENTS
        device = analysis.tensors[0].tensor.device if analysis.tensors else torch.device("dope", 0)

        def real(value):
            if isinstance(value, torch.Tensor):
                return torch.empty_strided(
                    tuple(value.shape), tuple(value.stride()), dtype=value.dtype, device=device
                )
            return value

        result = type(meta)(real(v) for v in meta) if isinstance(meta, (list, tuple)) else real(meta)
        if self.variant == "out":
            out = kwargs["out"]
            if tuple(out.shape) != tuple(result.shape):
                out.resize_(result.shape)
            return out
        return result

    # ───────────── 调用 ─────────────

    def __call__(self, *args, **kwargs):
        if self.variant == "function" and self.candidate.name in _layout.ELEMENTWISE:
            permuted = self._in_memory_order(args, kwargs)
            if permuted is not None:
                return permuted
        analysis = self.analyse(args, kwargs)
        if analysis.empty:
            result = self._empty_result(analysis, args, kwargs)
            if result is META_UNKNOWN:
                return self._fallback(
                    args,
                    kwargs,
                    "precondition",
                    self._precondition(
                        "arguments",
                        "有没有元素的张量，meta 上算不出结果的形状（布尔掩码一类，形状取决于数据），"
                        "或在 meta 上就报错",
                    ),
                )
            if result is not HAS_ELEMENTS:
                return result
            return self._fallback(
                args,
                kwargs,
                "precondition",
                self._precondition(
                    "arguments",
                    "输入里有没有元素的张量、结果却有元素（对空的维度求和一类，矩阵乘的内维为 0 就是）："
                    "值要照 torch 的语义算（全 0、NaN、报错），不在设备上造",
                ),
            )
        self._check_bounds(args, kwargs)
        refusal = self._refusal(analysis) or self._arguments(args, kwargs)
        if refusal is not None and self.candidate.name == "aten::cat" and self.variant == "function":
            tiny = _tiny_cat(args, kwargs)
            if tiny is not None:
                return tiny
        if refusal is not None:
            return self._fallback(args, kwargs, "precondition", refusal)
        refusal = self._misaligned(analysis)
        if refusal is not None:
            realigned = self._realigned(args, kwargs, analysis)
            if realigned is not None:
                return self(*realigned[0], **realigned[1])
        refusal = refusal or self._float_scalar(analysis)
        if refusal is not None:
            return self._fallback(args, kwargs, "precondition", refusal)

        impl_args, impl_kwargs = self.rewrite(analysis, args, kwargs)
        row = self._as_row(impl_args, impl_kwargs)
        if row is not None:
            impl_args, impl_kwargs = row
        shape = None
        if self.candidate.name in _layout.COALESCED and analysis.layout != "contig":
            positional = [i for i, a in enumerate(impl_args) if isinstance(a, torch.Tensor)]
            merged = _layout.coalesce([impl_args[i] for i in positional])
            if merged is not None:
                views, shape = merged
                impl_args = list(impl_args)
                for i, view in zip(positional, views, strict=True):
                    impl_args[i] = view
        _counters.count(_counters.NATIVE_PREFIX + self.name)
        try:
            result = self.fn(*impl_args, **impl_kwargs)
            if shape is not None:
                result = result.reshape(shape)
            if row is not None:
                result = result.reshape(())
        except Exception as error:
            if _is_assembly_error(error):
                split = self._by_rows(args, kwargs)
                if split is not None:
                    return split
                return self._fallback(args, kwargs, "assembly", self._assembly_reason(error))
            rejected = _precondition_rejection(error)
            if rejected is not None:
                return self._fallback(
                    args, kwargs, "precondition", self._precondition(rejected.code, rejected.message)
                )
            raise
        return self._finish(result, args, kwargs)

    def _finish(self, result, args, kwargs):
        if self.variant == "function":
            return result
        if not isinstance(result, torch.Tensor):
            raise TypeError(
                f"{self.name} 经临时缓冲算：函数式的 impl 要返回一个张量，给的是 {type(result).__name__}"
            )
        if self.variant == "inplace":
            target = self._written_arg(args, kwargs)
            target.copy_(result)
            _counters.count(_counters.INPLACE_VIA_TEMP)
            return target
        out = kwargs["out"]
        if tuple(out.shape) != tuple(result.shape):
            out.resize_(result.shape)
        out.copy_(result)
        _counters.count(_counters.OUT_VIA_TEMP)
        return out
