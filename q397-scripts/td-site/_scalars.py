"""浮点标量的物化：缓存的 0 维 dope 张量。

kabi v1 不收浮点标量（实现缺口），首版有两招：``constexpr``（值烘进 ELF，进缓存键，每个取值一份编译，
所以每个算子的取值种数设上限）与 ``materialize``（物化成 0 维 dope 张量，经广播进 kernel）。
本模块是后一招的缓存：键是（设备序号、dtype、位型），LRU 256 项；缓存项属于造它们的那一轮设备层，
设备层关了再开就整个清空（见 :class:`ScalarCache`）。
位型取物化 dtype 里的位：0.1 与 0.1000001 在 bf16 里是同一个值，同一个缓存项；
``-0.0`` 与 ``0.0`` 位型不同，是两项。
等 kabi 在本地把浮点标量补上之后，这两招撤掉，标量直接作运行期实参。
"""

import threading
from collections import OrderedDict

import torch

from torch_dope import _device

CACHE_SIZE = 256
# 每个算子 constexpr 取值种数的上限（起步 64，超了转 materialize）。
MAX_CONSTEXPR_VALUES = 64

_INTEGER_OF_SIZE = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def _bits(host: torch.Tensor) -> int:
    return host.view(_INTEGER_OF_SIZE[host.element_size()]).item()


class ScalarCache:
    """（设备序号、dtype、位型）⇒ 0 维 dope 张量，最近最少用先挤掉。线程安全。

    缓存项是某一轮设备层交出的张量，地址属于那一轮：设备层关了再开（``close_device()``，或 Worker 直接关核心
    的设备，都不会通知这里），旧项的地址落在新设备层里，命中它就读到别人的字节，或者报 ``unknown_pointer``。
    所以缓存记下造这些项的设备层对象，``get()`` 发现进程当前的设备层换了（重开给出的是另一个对象）就整个清空。
    """

    def __init__(self, size: int = CACHE_SIZE) -> None:
        self._size = size
        self._entries: OrderedDict[tuple[int, torch.dtype, int], torch.Tensor] = OrderedDict()
        self._layer = None  # 造现有这些项的设备层（``eager.current()`` 给的那个对象）
        self._lock = threading.Lock()

    def get(self, value, dtype: torch.dtype, device_index: int = 0) -> torch.Tensor:
        """``value`` 按 ``dtype`` 取整之后的 0 维 dope 张量；命中缓存就是同一个对象。

        设备层没开是 ``RuntimeError``（:data:`torch_dope._device.NOT_OPEN`），命中也一样。
        """
        host = torch.tensor(value, dtype=dtype, device="cpu")
        key = (device_index, dtype, _bits(host))
        with self._lock:
            layer = _device.current()
            if layer is not self._layer:
                self._entries.clear()
                self._layer = layer
            cached = self._entries.get(key)
            if cached is not None:
                self._entries.move_to_end(key)
                return cached
            tensor = host.to(torch.device("dope", device_index))
            self._entries[key] = tensor
            if len(self._entries) > self._size:
                self._entries.popitem(last=False)
            return tensor


# 全进程一份：算子与算子之间共用（同一个 0.5 不必每个算子各物化一次）。
DEFAULT = ScalarCache()
