"""原生算子库（dopekern）的接入：取计划、按 kernel 建内核镜像、经设备层发射。

``libdopekern`` 只出计划（kernel 名、两核 ELF、核心 ABI 记录 v2 的原文、实参），不碰设备。全进程只有一个
设备层，发射走核心门面 ``eager.current().launch``，不在 torch 进程里另开 libdort。库与绑定在 Python 包
``dopekern`` 里（``dopekern.capi.Library``：轮子随带的库，或 ``DOPEKERN_LIB`` 指的那份，读法归 dopekern）。

**镜像一个 kernel 一份**：原生库的形状是运行期实参，访问范围是 ABI 记录里的表达式，同一个 kernel 换形状
不换镜像。镜像按记录原文（里面有 kernel 名、kernel_id 与两份 ELF 的哈希）缓存；发射的实参是
``plan.eager_values()``（f32 已从位型换成 float、整数按记录的种类取有符号值）。

**假后端**：核心的假后端不执行 ELF，只认登记过的参照闭包（``dev._fake_register``，开发构建才有）。在假后端上
每台设备、每个镜像登记一次 ``dopekern.reference`` 里那个 kernel 的参照；没有登记钩子或没有参照，就当这台
设备上拿不到原生（见下）。

**拿不到原生的时候**（``TORCH_DOPE_NATIVE``，``_options.native_mode``）：

- ``off``：根本不问库，回 ``False``；
- ``auto``：库不在、库不认识这个 kernel（NOT_SUPPORTED）、假后端上没有参照，回 ``False``，调用方照旧走
  Triton / FlagGems；
- ``only``：同样的情形抛 :class:`NativeUnavailable`，点名缺什么（测覆盖用）。

库认识这个 kernel 却没有它的件（NO_ELF）、实参不对（BAD_ARGUMENT）、库内部错，不论哪种开关一律抛
``DopekernError``：提供者表只登记板上核过的条目，表里有、库里没件是装错了，不静默回退。

**主机入口**（:func:`host_entry`）：kernel 不收的形态（如词表不到一块）由发射方落回主机算，
落回要与设备上逐位相同，所以用 dopekern 里与 kernel 同一个参照。上层（vLLM 插件）不直接 import
dopekern——dopekern 的钉只在本包一处——从这里取。只放行 :data:`HOST_ENTRIES` 登记过的入口；
它不看 ``TORCH_DOPE_NATIVE``，什么时候调由调用方定。
"""

from __future__ import annotations

import importlib
import threading

from torch_dope import _options

try:  # 绑定里的错误类型；dopekern 没装时用本地的同名类（那时也走不到会抛它的地方）
    from dopekern.capi import DopekernError
except ImportError:  # pragma: no cover - 取决于环境

    class DopekernError(RuntimeError):
        """libdopekern 回了 NOT_SUPPORTED 以外的错。"""


class NativeUnavailable(RuntimeError):
    """``TORCH_DOPE_NATIVE=only`` 时要原生却拿不到，或主机入口拿不到：点名缺什么。"""


# 放行给上层的主机入口：族 ⇒ dopekern.refs.<族> 里的函数名
# （与 kernel 同一个参照：阈值与 bitmask 的三个从 dopekern 0.1.0+g88703d9 起有；
# 惩罚、偏置与停止词、坏词三个处理器的参数表与控制拼法，从带这三个处理器的那一版起有）
HOST_ENTRIES: dict[str, tuple[str, ...]] = {
    "sampling": (
        "lane_table",
        "threshold_host",
        "bitmask_host",
        "penalty_lane_table",
        "bias_ctrl",
        "badwords_ctrl",
    ),
}


def host_entry(family: str, name: str):
    """dopekern 里给发射方落回主机用的入口（函数本身，参数与语义照 dopekern）。

    ``host_entry("sampling", "threshold_host")(bits, lanes, rows_req, "bf16")`` 与采样 kernel 的 out
    逐位相同。名单（:data:`HOST_ENTRIES`）外的族或名字抛 ``ValueError``；dopekern 没装、或装的版本里
    没有这个入口抛 :class:`NativeUnavailable`——落回拿不到参照是装错了，不静默换别的算法。
    """
    if name not in HOST_ENTRIES.get(family, ()):
        raise ValueError(f"dopekern 的主机入口没有 {family}.{name}（放行的：{HOST_ENTRIES}）")
    try:
        module = importlib.import_module(f"dopekern.refs.{family}")
    except ImportError as error:
        raise NativeUnavailable(
            f"[dope:native] 取不到 dopekern 的主机入口 {family}.{name}：{error}"
        ) from None
    entry = getattr(module, name, None)
    if not callable(entry):
        raise NativeUnavailable(
            f"[dope:native] 装的 dopekern 里没有主机入口 {family}.{name}（装 torch-dope 钉的那一版 dopekern）"
        )
    return entry


_lock = threading.Lock()
_images: dict[str, object] = {}
_registered: set[tuple[int, str]] = set()
_backends: dict[int, str] = {}
_lib_state: list = []  # [库或 None]：取过一次就记下，reset() 清掉


def _library():
    """``dopekern.capi.Library()``；dopekern 没装或库加载不了回 ``None``。"""
    with _lock:
        if not _lib_state:
            try:
                from dopekern import capi

                _lib_state.append(capi.Library())
            except (ImportError, OSError):
                _lib_state.append(None)
        return _lib_state[0]


def _eager():
    from dopeadapter import eager

    return eager


def _references():
    from dopekern import reference

    return reference.default()


def available() -> bool:
    """有没有原生库（``libdopekern`` 装了、加载得了）。"""
    return _library() is not None


def reset() -> None:
    """丢掉缓存的库、镜像与假后端的登记（测试与换设备之后用）。"""
    with _lock:
        _lib_state.clear()
        _images.clear()
        _registered.clear()
        _backends.clear()


def image_count() -> int:
    with _lock:
        return len(_images)


def arity(kernel: str) -> int | None:
    """``kernel`` 的 ABI 记录要几个实参（``arg`` 行数）；没有库或库不认识它回 ``None``。"""
    lib = _library()
    if lib is None or kernel not in lib.kernels():
        return None
    return sum(line.startswith("arg ") for line in str(lib.record(kernel)).splitlines())


def _unavailable(mode: str, why: str) -> bool:
    if mode == "only":
        raise NativeUnavailable(f"[dope:native] TORCH_DOPE_NATIVE=only 要原生却拿不到：{why}")
    return False


def has_kernel(kernel: str, *, mode: str | None = None) -> bool:
    """这台设备上 ``kernel`` 发不发得出原生件，不发射、不登记。

    成组发射（张量并行每颗芯粒各发一次）要在开组之前就知道：组里发了一半才拿不到件，已经开的组
    没法照旧走另一条路。判法同 :func:`launch_kernel` 的拿不到原生：``off`` 回 ``False``；库不在、
    库不认识这个 kernel、假后端上没有它的参照，``auto`` 回 ``False``、``only`` 抛 :class:`NativeUnavailable`。
    """
    mode = mode or _options.native_mode()
    if mode == "off":
        return False
    lib = _library()
    if lib is None:
        return _unavailable(mode, "没有 libdopekern（装 dopekern 的轮子，或设 DOPEKERN_LIB）")
    if kernel not in lib.kernels():
        return _unavailable(mode, f"libdopekern 不认识 {kernel}（NOT_SUPPORTED）")
    dev = _eager().current()
    with _lock:
        backend = _backends.get(id(dev))
    if backend is None:
        backend = dev.info()["backend"]
        with _lock:
            _backends[id(dev)] = backend
    if backend == "fake":
        if getattr(dev, "_fake_register", None) is None:
            return _unavailable(mode, "假后端没有登记参照的钩子（核心要开发构建）")
        if kernel not in _references().names():
            return _unavailable(mode, f"{kernel} 在假后端上没有参照")
    return True


def launch_kernel(kernel: str, values, *, mode: str | None = None) -> bool:
    """按 kernel 名与实参取计划并发射。

    实参按入口参数次序：指针给设备地址、整数给值、f32 给位型，同 libdopekern 的 C 接口。

    发了回 ``True``；拿不到原生回 ``False``（``auto``）或抛 :class:`NativeUnavailable`（``only``），
    见模块文档。
    """
    mode = mode or _options.native_mode()
    if mode == "off":
        return False
    lib = _library()
    if lib is None:
        return _unavailable(mode, "没有 libdopekern（装 dopekern 的轮子，或设 DOPEKERN_LIB）")
    want = arity(kernel)
    if want is not None and want != len(values):
        # 接线与装的库不配（多半是 dopekern 不是本包钉的那一版：库里的件比接线少或多一个实参）。不交给 plan
        # 回 BAD_ARGUMENT 再抛：这是环境的事，不是这一次实参算错；``auto`` 当拿不到原生（调用方按表退回），``only`` 抛
        return _unavailable(
            mode,
            f"{kernel} 的 ABI 记录要 {want} 个实参、接线给 {len(values)} 个：装的 {lib.version} 与本包钉的 dopekern 不配",
        )
    plan = lib.plan(kernel, list(values))
    if plan is None:
        return _unavailable(mode, f"libdopekern 不认识 {kernel}（NOT_SUPPORTED）")
    key = plan.abi_record
    eager = _eager()
    dev = eager.current()
    with _lock:
        registered = (id(dev), key) in _registered
        backend = _backends.get(id(dev))
    if backend is None:
        backend = dev.info()["backend"]
        with _lock:
            _backends[id(dev)] = backend
    if not registered and backend == "fake":
        if getattr(dev, "_fake_register", None) is None:
            return _unavailable(mode, "假后端没有登记参照的钩子（核心要开发构建）")
        try:
            _references().register_fake(dev, plan.spec(), *plan.elfs)
        except Exception as error:  # 没有参照、参照登记失败：这台假设备上跑不了这个 kernel
            return _unavailable(mode, f"{kernel} 在假后端上没有参照：{error}")
        with _lock:
            _registered.add((id(dev), key))
    with _lock:
        image = _images.get(key)
    if image is None:
        image = eager.KernelImage(plan.abi_record, *plan.elfs)
        with _lock:
            image = _images.setdefault(key, image)
    dev.launch(image, plan.eager_values())
    return True
