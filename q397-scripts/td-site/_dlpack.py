"""``Tensor.__dlpack_device__`` 认改名之后的设备。

torch 2.13.0 的 ``Tensor.__dlpack_device__`` 里对 PrivateUse1 是字面量比较（
``self.device.type == "privateuse1"``）：设备改名成 ``dope`` 之后，这个比较永远不成立，问一个 dope 张量
的 DLPack 设备就抛 ``ValueError``（``Unknown device type dope for Dlpack``）。这是 torch 的缺陷；PyTorch
在公开站点上，不提 PR，由后端注册时换一个认改名设备的版本（torch_npu 同做法）：dope 张量给
``(kDLExtDev, 序号)``，别的设备一律交回 torch 自己的实现。

守护：``tests/test_torch_surface.py`` 钉着 torch 里的那行字面量比较——上游修好后它转红，提示撤掉这里的替
换。vLLM 0.32.0 的 Qwen3 路径不用 DLPack；这里只保证问设备不抛，``__dlpack__`` 的交换本身不在本期范围。
"""

import functools

import torch

from torch_dope import NAME


def install() -> None:
    """换上认改名设备的 ``__dlpack_device__``；已经换过就什么也不做（不叠两层）。"""
    upstream = torch.Tensor.__dlpack_device__
    if getattr(upstream, "_dope_replacement", False):
        return

    @functools.wraps(upstream)
    def __dlpack_device__(self):
        if self.device.type == NAME and not torch.overrides.has_torch_function_unary(self):
            from torch.utils.dlpack import DLDeviceType

            return (DLDeviceType.kDLExtDev, self.device.index if self.device.index is not None else 0)
        return upstream(self)

    __dlpack_device__._dope_replacement = True
    torch.Tensor.__dlpack_device__ = __dlpack_device__
