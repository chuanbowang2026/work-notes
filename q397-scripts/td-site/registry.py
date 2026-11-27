"""aten 内核的单一登记处：全仓只有这里调 ``Library.impl``。

torch 2.13 把 ``Library.impl`` 的 ``allow_override`` 缺省改成了 ``True``：重复登记不报错，
后登记的悄悄顶掉先登记的（C++ 只发一条警告），设备上的算子被换成别的实现而没有任何报错。
所以本包所有计算类与机制类（Python 一侧）的内核都经 :func:`register_kernel` 登记，
它明说 ``allow_override=False``，并在碰 ``Library`` 之前自己核两层：

1. 本模块已经登记过的（重载、键）不许再登；
2. 调度器里这个键上已有内核（别处登记的，含 C++ 登记的机制类）的不许登。

被拒的是 ``RuntimeError``，点名重载与键；被拒的不记进 :func:`registered`。
C++ 一侧另有自己的 ``register_kernel``，同一个规矩。
守护在 ``tests/test_gate_registry.py``：包里 ``.impl(`` 只许在这个文件里出现、恰一处、明说 ``False``。

``Library`` 对象放在模块全局：它被垃圾回收时会把它登记的内核一起撤掉。

本模块 import 时只 import 标准库与 ``torch_dope.catalog``（也是纯标准库）：不 import torch、核心的设备层、
FlagGems 与 Triton；用到 torch 时才在函数里取。
"""

import threading
from collections.abc import Callable

from torch_dope import catalog

# PrivateUse1：设备注册之前也是这个名字，所以登记不依赖设备改名。
KEY = "PrivateUse1"
NAMESPACE = "aten"

_lock = threading.Lock()
_library = None
_registered: dict[tuple[str, str], Callable] = {}


def qualified_name(name: str) -> str:
    """``neg``、``aten::neg``、``add.Tensor`` ⇒ ``aten::neg``、``aten::neg``、``aten::add.Tensor``。

    只认 aten 的命名空间；别的命名空间、空串、多余的点都是 ``ValueError``。
    """
    if not isinstance(name, str):
        raise TypeError(f"算子名要是字符串，给的是 {type(name).__name__}")
    full = name if "::" in name else f"{NAMESPACE}::{name}"
    try:
        catalog.split_name(full)
    except ValueError as error:
        raise ValueError(f"登记处只认 aten 的重载（写成 aten::<名>[.<重载>]）：{name!r}") from error
    return full


def _aten_library():
    global _library
    if _library is None:
        import torch

        _library = torch.library.Library(NAMESPACE, "IMPL")
    return _library


def register_kernel(name: str, fn: Callable, key: str = KEY) -> Callable:
    """把 ``fn`` 登记成 ``name`` 在 ``key`` 上的内核，返回 ``fn``（可当装饰器的里层用）。

    ``name`` 写 ``aten::add.Tensor`` 或 ``add.Tensor`` 都行（同一个重载）。
    重复登记、键上已有内核，抛 ``RuntimeError``；名字不是 aten 重载抛 ``ValueError``；
    ``fn`` 不可调用抛 ``TypeError``；算子不存在时 torch 自己抛 ``RuntimeError``。线程安全。
    """
    if not callable(fn):
        raise TypeError(f"内核要是可调用的，给的是 {type(fn).__name__}（登记 {name!r}）")
    full = qualified_name(name)
    with _lock:
        if (full, key) in _registered:
            raise RuntimeError(
                f"{full} 在 {key} 上已经由本包登记过内核：同一个重载只许登记一次，不许覆盖（规则 7）"
            )
        import torch

        if torch._C._dispatch_has_kernel_for_dispatch_key(full, key):
            raise RuntimeError(
                f"{full} 在 {key} 上已经有内核了（别处登记的，含 C++ 的机制类）：不许覆盖（规则 7）"
            )
        _aten_library().impl(full.removeprefix(f"{NAMESPACE}::"), fn, key, allow_override=False)
        _registered[(full, key)] = fn
    return fn


def registered() -> dict[tuple[str, str], Callable]:
    """经本登记处登记成功的内核：``{(重载全名, 键): 函数}``，一份拷贝。"""
    with _lock:
        return dict(_registered)
