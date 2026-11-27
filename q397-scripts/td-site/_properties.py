"""``torch.dope`` 的设备属性：名字、能力、属性表、dtype 面。

**哪些是事实、哪些是占位**（不编数，占位要看得见）：

- ``name`` 是芯片名 ``KS1``，事实；
- ``total_memory`` 是池区大小（设备层配置的 ``pool_bytes``），事实：vLLM 按它算可用内存；
- ``multi_processor_count`` 是 2、``L2_cache_size`` 是 0，**占位，不是硬件事实**：核心的设备层现在没有这两项，
  FlagGems 的 tile 启发在 ``tiles_per_cta == 1`` 的配置下不依赖它们；
- ``major``、``minor``（CUDA 式的算力编号）是 0、0，**占位**：KS1 没有这个概念。

``get_device_properties`` 要问设备层的池区大小，所以先附着；设备层没开就抛 ``[dope:device_not_open]``，
不编一个大小。名字、dtype 面不要设备层。
"""

from dataclasses import dataclass

import torch

from torch_dope import _C, _device, _indexing

CHIP = "KS1"
# 占位（不是硬件事实），见模块文档串。
PLACEHOLDER_MULTI_PROCESSOR_COUNT = 2
PLACEHOLDER_L2_CACHE_SIZE = 0
PLACEHOLDER_CAPABILITY = (0, 0)


@dataclass(frozen=True)
class _DeviceProperties:
    """``get_device_properties`` 的返回值；字段的哪些是事实、哪些是占位见模块文档串。"""

    name: str
    major: int
    minor: int
    total_memory: int
    multi_processor_count: int
    L2_cache_size: int


def _index(device) -> int:
    return _indexing.index_of(device, optional=True, current=_C._get_device())


def get_device_name(device=None) -> str:
    """芯片名 ``KS1``；不要设备层。"""
    _index(device)
    return CHIP


def get_device_capability(device=None) -> tuple[int, int]:
    """CUDA 式的 ``(major, minor)``：**占位** ``(0, 0)``，KS1 没有这个概念。"""
    _index(device)
    return PLACEHOLDER_CAPABILITY


def get_device_properties(device=None) -> _DeviceProperties:
    """属性表：``total_memory`` 是池区大小，其余见模块文档串；先附着设备层。"""
    from torch_dope import _module  # 函数里取：_module 的尾部 import 本模块，顶层互相 import 会循环

    _index(device)
    _module._lazy_init()
    major, minor = PLACEHOLDER_CAPABILITY
    return _DeviceProperties(
        name=CHIP,
        major=major,
        minor=minor,
        total_memory=_device.pool_bytes(),
        multi_processor_count=PLACEHOLDER_MULTI_PROCESSOR_COUNT,
        L2_cache_size=PLACEHOLDER_L2_CACHE_SIZE,
    )


def get_device_limit(device=None) -> dict[str, int]:
    """设备的资源上限表：**占位**，键与 ``get_device_properties`` 里的占位项相同（FlagGems 个别后端会问）。"""
    _index(device)
    return {
        "multi_processor_count": PLACEHOLDER_MULTI_PROCESSOR_COUNT,
        "L2_cache_size": PLACEHOLDER_L2_CACHE_SIZE,
    }


def is_bf16_supported(including_emulation: bool = True) -> bool:
    """bf16 在不在设备的 dtype 面里（取自 C++ 的 Guard，不要设备层）；``including_emulation`` 无影响。"""
    return torch.bfloat16 in torch.accelerator.get_device_capability(_C._get_device())["supported_dtypes"]
