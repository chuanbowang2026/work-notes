"""设备参数的统一翻译：``int``、``"dope"``、``"dope:1"``、``torch.device`` 都收；一个芯粒一个设备。

板内张量并行时 tp 颗芯粒合成一个逻辑设备，只有 0 号。

``torch.dope`` 的各个函数（内存、属性、流、随机数）都经这里取序号，说法一致：``None`` 是当前设备（给了
``optional=True`` 才收）；别的设备类型、越界的序号是 ``ValueError``；类型不对（浮点、``bool``、别的对象）是
``TypeError``。0 号总在（chip0），不用问设备数；1 号起要问板上几颗芯粒（``torch.dope.device_count()``：
设备层开着就先附着），设备层没开时只认 0 号。不在模块顶层 import 扩展，在哪都 import 得了。
"""

import torch

from torch_dope import NAME


def _count() -> int:
    from torch_dope import _module  # 函数里取：_module 的顶层 import 本模块

    return _module.device_count()


def _open() -> bool:
    """设备层现在开着没有；问不到（fork 出的子进程里）当没开。"""
    from torch_dope import _device

    try:
        return _device.is_open()
    except Exception:  # noqa: BLE001 —— 只为挑一句提示，问不到就按没开说
        return False


def _tp() -> int:
    """附着的设备层开着板内张量并行（tp 颗芯粒合成一个逻辑设备）时的 tp（至少 2），没开是 0；问不到当没开。"""
    try:
        from torch_dope import _C  # 函数里取：本模块不在顶层 import 扩展

        size = _C._tp_size()
        return size if size >= 2 else 0
    except Exception:  # noqa: BLE001 —— 只为挑一句提示，问不到就按没开说
        return 0


def _out_of_range(index: int, count: int) -> ValueError:
    if count == 1:
        if tp := _tp():
            hint = f"（板内张量并行：{tp} 颗芯粒合成一个逻辑设备，只有 0 号）"
        elif _open():
            hint = "（板上一颗芯粒，一个芯粒一个设备）"
        else:
            hint = "：设备层还没开，板上几颗芯粒要开了才知道，开之前只认 0 号"
        return ValueError(f"{NAME} 只有 1 个设备（0 号），没有 {index} 号{hint}")
    return ValueError(f"{NAME} 有 {count} 个设备（0 到 {count - 1} 号，一个芯粒一个设备），没有 {index} 号")


def index_of(device=None, *, optional: bool = False, current: int = 0) -> int:
    """设备序号。``optional`` 时 ``None`` 是当前设备（``current``，调用方从 C++ 的 Guard 取来给）。"""
    if device is None:
        if optional:
            return current
        raise TypeError("设备要是 int、str 或 torch.device，给的是 NoneType")
    if isinstance(device, str):
        device = torch.device(device)
    if isinstance(device, torch.device):
        if device.type != NAME:
            raise ValueError(f"要的是 {NAME} 设备，给的是 {device}")
        if device.index is None:
            # 没写序号：当前设备，由调用方给；不是用户写的序号，不核范围（device 上下文管理器给 -1
            # 表示「不换」）
            return current
        index = device.index
    elif isinstance(device, int) and not isinstance(device, bool):
        index = device
    else:
        raise TypeError(f"设备要是 int、str 或 torch.device，给的是 {type(device).__name__}")
    if index == 0:
        return 0  # chip0 总在：不问设备数（不为此附着）
    count = _count() if index > 0 else 1
    if not 0 <= index < count:
        raise _out_of_range(index, count)
    return index
