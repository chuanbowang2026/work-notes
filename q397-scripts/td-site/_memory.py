"""``torch.dope`` 的内存函数：内存统计、峰值、清缓存、（空闲，总量）。

数据来自核心的池，经 C++ 的设备分配器映射成 torch 的统计键；这里只做转调，口径是
``torch.accelerator`` 的，两边永远一致。要点：

- 固定池区没有「向设备再申请」一层：``reserved`` 取 ``allocated``，所以 vLLM 推出来的
  ``non_torch_memory = (总量 - 空闲) - reserved`` 恒为 0；
- ``total`` 是池区大小，不是板上 DDR 总量（池区之外 torch 够不着）；
- 设备层没附着时分配器还没起：统计是空的、各个数是 0、清缓存与清统计是空操作（同 ``torch.cuda``：没初始化过就
  没有东西分配过）。``mem_get_info`` 例外：它要问设备层，所以先附着（同 CUDA 的 ``mem_get_info`` 先初始化），
  设备层没开就抛 ``[dope:device_not_open]``，不编一个总量；
- ``max_free_block`` 是 torch 的口径里没有的一项：池区此刻最大的一块空闲。池是最佳适配、从低端切、
  立即合并，一次分得下的最大块就是它；``mem_get_info`` 的空闲总量减它，是夹在活着的块之间的洞。
  整块分的东西（KV 缓存的底座）要按它算、不按空闲总量。按设备（一个芯粒一个设备），同 ``mem_get_info``
  先附着。
"""

from collections import OrderedDict

import torch

from torch_dope import _C, _indexing


def _index(device) -> int:
    return _indexing.index_of(device, optional=True, current=_C._get_device())


def memory_stats(device=None) -> OrderedDict:
    """展平的统计字典（键如 ``allocated_bytes.all.current``，同 ``torch.accelerator.memory_stats``）。"""
    return torch.accelerator.memory_stats(_index(device))


def memory_allocated(device=None) -> int:
    """现在被张量占着的字节数（池里活着的块的块长之和）。"""
    return torch.accelerator.memory_allocated(_index(device))


def max_memory_allocated(device=None) -> int:
    """已分配字节数的峰值（``reset_peak_memory_stats`` 把它重置成现值）。"""
    return torch.accelerator.max_memory_allocated(_index(device))


def memory_reserved(device=None) -> int:
    """向设备预留的字节数：固定池区没有这一层，等于 ``memory_allocated``。"""
    return torch.accelerator.memory_reserved(_index(device))


def max_memory_reserved(device=None) -> int:
    """预留字节数的峰值：等于 ``max_memory_allocated``。"""
    return torch.accelerator.max_memory_reserved(_index(device))


def reset_peak_memory_stats(device=None) -> None:
    """把各个峰值置成现值。"""
    torch.accelerator.reset_peak_memory_stats(_index(device))


def reset_accumulated_memory_stats(device=None) -> None:
    """把累计量（分配与释放的次数、字节数之和、OOM 次数）清零；现值与峰值不动。"""
    torch.accelerator.reset_accumulated_memory_stats(_index(device))


def empty_cache() -> None:
    """固定池区里没有缓存可还：空操作（分配器没起时也是）。留着是因为 vLLM 与 torch 都会调。"""
    torch.accelerator.empty_cache()


def mem_get_info(device=None) -> tuple[int, int]:
    """（空闲字节数，总字节数）：总量是池区大小，空闲是池区减去已占。

    先附着设备层（torch 的 ``get_memory_info`` 经 Hooks 的初始化回调 ``_lazy_init`` 做这件事）。
    """
    free, total = torch.accelerator.get_memory_info(_index(device))
    return free, total


def max_free_block(device=None) -> int:
    """这个设备（芯粒）的池区此刻最大的一块空闲（字节）：一次分得下的最大块。

    空闲总量（:func:`mem_get_info`）减它就是夹在活着的块之间的洞。先附着设备层（同 :func:`mem_get_info`），
    设备层没开抛 ``[dope:device_not_open]``；板上没有这颗芯粒由核心报 ``no_such_chip``。
    """
    index = _index(device)
    _C._init()
    return int(_C._max_free_block(index))
