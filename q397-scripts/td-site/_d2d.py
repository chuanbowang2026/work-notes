"""设备到设备拷贝的钩子：`_copy_from` 的设备到设备分支先问它，它用设备上的 kernel 拷。

核心没有设备内拷贝的后端接口，d2d 槽自己也经主机；转 dtype 与带步长的拷贝更是下载到主机、在 CPU 上整理、再
上传（每步 decode 里 RMSNorm 的上转下转、KV 写入就是这样，几百次）。这里把拷贝交给 FlagGems 的拷贝 kernel
（带步长读写、写入时转 dtype）：``aten::copy_`` 在候选表里照常审计、进 lock（审计里的 dtype 是目标的，源取候选
表声明的每一种），但门卫不把它登记成 aten 内核（那会顶掉 dope 上现成的复合内核，`.cpu()` 与 `.to(...)`
就坏了），而是由 :func:`install` 装成钩子：

- 两边都在 dope 上、同形、不带共轭与取负的位、dtype 与版式在 lock 收的范围里（连续、带行距、零行距的源、
  任意步长）、地址 64 对齐：先把两边按目标的内存次序换维（``canonical``），再发射拷贝 kernel，返回真，C++ 一侧
  不再走主机；
- int64 的同 dtype 拷贝先换成 int32 的视图（``words``：两边最内维连续，最内维长一倍）：工具链不收 int64 的
  指针，按字搬位型不变；
- 别的（形状不同的广播、目标有重叠、整型与浮点互转、dope 与 CPU 之间、面外 dtype、未对齐）、编译链拒收
  （比如转置：列主序的读 docc 不收）、设备层前置条件不满足：返回假，C++ 一侧
  走今天的主机路径，行为不变；
- 假后端上：拷贝 kernel 要有参考闭包才跑得了（triton-dope 的 ``fake_reference`` 开关），开关关着就不收
  （记 ``torch.d2d.refused.no_reference``），照旧走主机路径：不能因为装了门卫，原来能用的拷贝在假后端上坏掉；
- 工具链级的故障与发射之后的故障：原样抛，不当成「不收」。

拒收按原因记 ``torch.d2d.refused.<码>``，发射的记 ``torch.native.aten::copy_``；C++ 一侧另有按形态的桶
（``torch.d2d.plain``、``convert``、``strided``）与命中（``torch.d2d.kernel``）。钩子里再来的设备到设备拷贝
（kernel 的 wrapper 里偶尔会有）C++ 一侧不再问钩子，不递归。
"""

import atexit
import importlib
import pathlib
import re
import sys
import traceback

import torch
from dopeadapter import eager

from torch_dope import _counters, _layout, _options

_CODE = re.compile(r"^\[dope:precondition:([a-z_]+)\]")
COUNTER_REFUSED = "torch.d2d.refused."


def _reference_available() -> bool:
    """假后端上拷贝 kernel 跑得了吗：triton-dope 的参考闭包开关开着（每次现读）；导不了它就是不行。"""
    try:
        module = importlib.import_module("triton_dope.fake_reference")
    except ImportError:
        return False
    return bool(module.enabled())


def canonical(source, destination):
    """两边按同一个维次序换成目标的行距从大到小：同一个置换施在两边，逐元素的对应不变。

    核心核发射前提时要求拷贝 kernel 的网格按目标的内存次序排（外层的行距覆盖里层铺开的跨度）：预填充写 KV 时
    目标是 `[头, T, 128]` 的置换视图（行距 `(256, 2048, 1)`），按原样发射，核心会拒（`precondition_failed`）；
    两边都换成 `[T, 头, 128]` 的次序，目标就是带行距的、源（原来的置换视图）就是连续的，kernel 收。
    宽度为 1 的维放最外层（行距没有意义）；目标本来就按次序排的，原样返回，不造新视图。
    """
    shape, strides = destination.shape, destination.stride()
    wide = [dim for dim in range(len(shape)) if shape[dim] > 1]
    ordered = sorted(wide, key=lambda dim: (-strides[dim], dim))
    if ordered == wide:
        return source, destination
    order = [dim for dim in range(len(shape)) if shape[dim] <= 1] + ordered
    return source.permute(order), destination.permute(order)


def words(source, destination):
    """int64 的同 dtype、同形的拷贝换成两边的 int32 视图（最内维长一倍、别的维行距加倍）；换不了的原样返回。

    拷贝 kernel 只搬字、不算，int32 的视图搬出来的位型与 int64 逐位相同；换不了的（最内维不连续：零行距的
    最内维、转置）原样交下去，按 int64 被门卫拒、走主机路径。
    """
    if source.dtype != torch.int64 or destination.dtype != torch.int64:
        return source, destination
    if tuple(source.shape) != tuple(destination.shape):
        # 广播的拷贝（vander 的 result[:, 1:].copy_(x.unsqueeze(1))）：换成字会把源的最内维拉长一倍、
        # 对不上目标，照原样交下去（按 int64 不收、走主机路径）
        return source, destination
    if source.dim() == 0:
        source, destination = source.reshape(1), destination.reshape(1)
    try:
        return source.view(torch.int32), destination.view(torch.int32)
    except RuntimeError:
        return source, destination


class D2dHook:
    """``aten::copy_`` 的门卫包壳（``_wrap.GatedKernel``）当钩子用：``hook(源, 目标) -> 是否做完``。"""

    def __init__(self, kernel) -> None:
        self.kernel = kernel
        self._device = None  # （设备对象, 是不是假后端）：设备换了（关掉重开）重新问一次
        self._fake = False

    def _on_fake_backend(self) -> bool:
        device = eager.current()
        if device is not self._device:
            self._device, self._fake = device, device.info()["backend"] == "fake"
        return self._fake

    def __call__(self, source, destination) -> bool:
        kernel = self.kernel
        if self._on_fake_backend() and not _reference_available():
            return self._refused("no_reference")
        source, destination = canonical(*words(source, destination))
        merged = _layout.coalesce([destination, source])
        if merged is not None:
            destination, source = merged[0]
        if self._calblas(source, destination):  # 专用 kernel 先：转置、64 位整数与 f32 ⇒ bf16 的转换
            return True
        args = (destination, source)  # copy_(self, src)
        analysis = kernel.analyse(args, {})
        reason = kernel._refusal(analysis) or kernel._arguments(args, {}) or kernel._misaligned(analysis)
        if reason is not None:
            _Trace.record(reason, source, destination)
            return self._refused(reason)
        from torch_dope import _wrap

        _counters.count(_counters.NATIVE_PREFIX + kernel.name)
        try:
            kernel.fn(destination, source)
        except Exception as error:
            if _wrap._is_assembly_error(error):
                _Trace.record("assembly", source, destination)
                return self._refused("assembly")
            rejected = _wrap._precondition_rejection(error)
            if rejected is not None:
                return self._refused(rejected.code)
            raise
        return True

    @staticmethod
    def _calblas(source, destination) -> bool:
        """「批 × 二维转置」与转 dtype 的拷贝交给 calBLAS（真板上、开了 libcalblas 才有）。"""
        from torch_dope import calblas

        lib = calblas.library()
        return lib is not None and (
            lib.copy_transpose(source, destination) or lib.copy_convert(source, destination)
        )

    @staticmethod
    def _refused(reason: str) -> bool:
        found = _CODE.match(reason)
        _counters.count(COUNTER_REFUSED + (found.group(1) if found else reason))
        return False


class _Trace:
    """``TORCH_DOPE_TRACE_BOUNCE=1``：记下每次钩子不收的设备内拷贝（要经主机中转）。

    记原因、两边的形状与行距、调用处，进程退出时按次数排序打印。给「全在设备上」找缺口用；缺省关，关着时什么也不记。
    """

    enabled = _options.trace_bounce()
    seen: dict[tuple, int] = {}

    @classmethod
    def record(cls, reason: str, source, destination) -> None:
        if not cls.enabled:
            return
        frames = [
            f
            for f in traceback.extract_stack()[:-3]
            if "/torch/" not in f.filename and "_d2d" not in f.filename
        ]
        where = " ← ".join(f"{pathlib.Path(f.filename).name}:{f.lineno}" for f in frames[-3:][::-1])
        key = (
            reason.splitlines()[0][:120],
            tuple(source.shape),
            tuple(source.stride()),
            str(source.dtype),
            tuple(destination.shape),
            tuple(destination.stride()),
            str(destination.dtype),
            where,
        )
        if not cls.seen:
            atexit.register(cls.dump)
        cls.seen[key] = cls.seen.get(key, 0) + 1

    @classmethod
    def dump(cls) -> None:
        print("[dope] 设备内拷贝经主机中转（钩子不收）：", file=sys.stderr)
        for key, n in sorted(cls.seen.items(), key=lambda kv: -kv[1]):
            reason, ss, st, sd, ds, dt, dd, where = key
            line = f"  {n:4d} 次  源 {list(ss)}/{list(st)} {sd} ⇒ 目标 {list(ds)}/{list(dt)} {dd}  {where}"
            print(f"{line}\n        {reason}", file=sys.stderr)


def install(kernel) -> D2dHook:
    """把 ``aten::copy_`` 的包壳装成设备到设备拷贝的钩子（经 ``torch_dope._C.set_d2d_hook``）。"""
    try:
        extension = importlib.import_module("torch_dope._C")
    except ImportError as error:
        raise RuntimeError(f"要装设备到设备拷贝的钩子，但 torch_dope._C 导入不了：{error}") from error
    setter = getattr(extension, "set_d2d_hook", None)
    if setter is None:
        raise RuntimeError("torch_dope._C 里没有 set_d2d_hook：扩展太旧，要重新构建")
    hook = D2dHook(kernel)
    setter(hook)
    return hook


def uninstall() -> None:
    """清掉钩子（审计要看的是 kernel 自己，不是钩子替它拷过的东西；测试收尾也用）。"""
    extension = importlib.import_module("torch_dope._C")
    extension.set_d2d_hook(None)
