"""``torch.dope.tp``：板内张量并行（打开者开设备层时给核心 ``tp=N``，N 从 2 到核心允许的上限）下的设备。

tp 下前 N 颗芯粒合成一个逻辑设备 ``dope:0``：``torch.dope.device_count()`` 是 1，一个张量在 N 颗芯粒上
同址各一份（核心的镜像池，``data_ptr()`` 是 chip0 的地址），容量是一颗芯粒的池区；板上比 N 多的芯粒不进池。
每段内容在各颗芯粒上的样子由核心在主机上记，规矩都在核心的设备层，torch-dope 照着走：

- 主机写（``copy_``、``to("dope")``、``fill_`` 等）只进 chip0，主机读（``.cpu()``）读 chip0；
- 设备上的算子缺省是复制发射：N 颗芯粒同实参，读到主机刚写的输入由这个作业捎到其余各颗；
- 按芯粒切的发射用核心门面的成组发射（``eager.current().split(...)``，N 颗每颗一项），芯粒之间的交换与广播
  （``exchange``、``broadcast``）、查每段的状态（``tp_state``）也在核心门面，都按地址（``data_ptr()``）给，
  不经本模块；
- 要各颗芯粒各放各的（权重的 1/N、按芯粒切的块）用 :func:`scatter_`；复制的内容（norm、词嵌入）照常
  ``copy_`` 写进 chip0，再由核心门面的 ``broadcast`` 推到其余各颗（不靠第一次读时的自动补齐）。
"""

import torch

from torch_dope import _C


def size() -> int:
    """板内张量并行用几颗芯粒：开着的设备层是 ``tp=N`` 就是 N，否则 1（没开、``tp=1``、核心比 tp 旧）。

    设备层开着、还没附着就先附着（同 ``torch.dope.device_count``）。
    """
    from torch_dope import _module  # 函数里取：_module 的末尾 import 本模块

    _module.device_count()
    return _C._tp_size()


def scatter_(tensor: torch.Tensor, parts) -> torch.Tensor:
    """按芯粒写：``tensor`` 在 chip c 上的那一份写成 ``parts[c]``，同步，从 chip0 起依次写；返回 ``tensor``。

    - ``tensor``：``dope`` 上连续的张量（整段写，带步长的视图不收），可以是大张量里连续的一段（切片只写
      那一段）；
    - ``parts``：恰好 N 份（``size()`` 颗芯粒各一份，N=2 时是 chip0、chip1），都是主机（CPU）张量，dtype 与
      形状和 ``tensor`` 相同（不转 dtype、不广播：切块的形状写错要报出来，不悄悄摊开），版式随意；
    - 写完这一段在各颗芯粒上各是各的（核心的 ``distinct``）：之后读它的要是成组发射（复制发射读它，核心拒
      ``tp_state``）；主机读（``.cpu()``）读到 chip0 那份；
    - 参数不对在写任何一颗芯粒之前就拒：不是张量是 ``TypeError``，份数、设备、dtype、形状、版式不对是
      ``ValueError``（点名哪颗芯粒的那份）；tp 没开，核心拒 ``[dope:tp_off]``（``RuntimeError``）；录图期间拒
      ``[dope:capture_host_copy]``：图只记发射，这一步不在图里。零元素什么也不写；
    - 直接写设备内存，不进 autograd（同 ``tensor.data.copy_(...)``）。
    """
    _C._tp_scatter(tensor, list(parts))
    return tensor
