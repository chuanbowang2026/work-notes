"""``torch.dope`` 的流与事件：vLLM V2 垫片的目标符号（``Stream``、``Event``、``current_stream`` 等）。

薄包装 C++ 的 Guard 与事件。单队列：所有流落在同一个队列，只是编号不同（默认流 0、新流从 33 起），
推入的次序就是做的次序，所以 ``wait_stream``、``wait_event`` 是空操作；事件记主机单调时钟的时间戳，
``elapsed_time`` 是两次 ``record`` 之间的主机耗时，不是设备时间。

**核心的异步提交关着时（缺省，旧核心也一样）是同步的**：发射与搬运都做完才回，``query`` 恒真，
``synchronize`` 转调核心的 ``sync``（什么也不等）。**开着时**（真板由环境变量 ``DOPE_ASYNC_SUBMIT`` 定，
假后端由打开者给 ``eager.open(..., async_submit=True)``；torch-dope 不另设开关）会动设备的调用进核心自己的
队列、立刻返回，事件有了真意义：``record`` 记核心此刻最近进队的那一项的号，``Event.query()`` 问号不大于它的
各项做完没有，``Event.synchronize()`` 只等到这个号（不等它之后进队的）；``Stream.query()`` 问队列空没有，
``Stream.synchronize()`` 与 ``torch.dope.synchronize()`` 等队列空。设备到主机的 ``non_blocking`` 拷贝
（目标是锁页的 CPU 张量、两边同 dtype 同形状都连续）也推迟：返回时目标的内容还没定，要等一个同步点
（事件 ``synchronize`` 或 ``query`` 见做完、流与设备的 ``synchronize``、阻塞地读设备上的张量）之后才对，
同 CUDA；目标的存储在那之前由本包攥着，不会提前还给主机分配器。目标不是锁页的、要转 dtype、带步长的
照旧阻塞地拷。

``dope.Stream(...)``、``dope.Event(...)`` 是官方 ``torch.Stream``、``torch.Event`` 的构造入口，**给出的
就是官方对象**，不是子类：``torch.Event.elapsed_time`` 的实现只认官方类型的对端（子类的事件当对端会报「
expected other to be a torch.Event object」），做成子类就没法互相量耗时。``isinstance(x, dope.Stream)``
照常可用（认 dope 设备上的官方流）。所以 ``torch.Stream(device="dope")``、``torch.Event(device="dope")``
的设备无关写法与这里的写法给出同样的东西，互相比较、互相等待。

流与事件的创建是 C++ 一侧的簿记，不碰设备层；问「当前流」、同步要经 Hooks 附着设备层，没开设备层抛
``[dope:device_not_open]``。``is_current_stream_capturing()`` 按有没有图录制活着返回（见 ``_graph``）。
"""

import torch

from torch_dope import _C, NAME, _indexing


def _index(device) -> int:
    return _indexing.index_of(device, optional=True, current=_C._get_device())


class _OnDope(type):
    """``isinstance(x, dope.Stream)``：x 是 dope 设备上的官方流（事件同理）。"""

    official: type

    def __instancecheck__(cls, instance) -> bool:
        return isinstance(instance, cls.official) and instance.device.type == NAME


class Stream(metaclass=_OnDope):
    """新建一条流，同 ``torch.cuda.Stream(device=None, priority=0)``：给出官方的 ``torch.Stream``。

    ``device`` 缺省是当前设备；``Stream(stream_id=…, device_index=…, device_type=…)`` 是官方的
    「包住一条已有的流」写法，原样交给 ``torch.Stream``。
    """

    official = torch.Stream

    def __new__(cls, device=None, priority: int = 0, **kwargs):
        if "stream_id" in kwargs:
            return torch.Stream(**kwargs)
        return torch.Stream(device=torch.device(NAME, _index(device)), priority=priority, **kwargs)


class Event(metaclass=_OnDope):
    """新建一个事件，同 ``torch.cuda.Event(enable_timing=False, blocking=False, interprocess=False)``。

    给出官方的 ``torch.Event``。``record(stream=None)`` 记当前时刻（主机单调时钟）与核心最近进队的号，
    ``query()``、``synchronize()`` 按号问、按号等（核心的异步提交关着时 ``query()`` 恒真、
    ``synchronize()`` 什么也不等），
    ``elapsed_time(end)`` 是两次 ``record`` 之间的主机耗时（两个事件都要 ``enable_timing=True``）。
    ``interprocess=True`` 不支持：事件不跨进程。
    """

    official = torch.Event

    def __new__(cls, enable_timing: bool = False, blocking: bool = False, interprocess: bool = False):
        if interprocess:
            raise NotImplementedError("dope 的事件不能跨进程（interprocess=True 不支持）")
        return torch.Event(
            device=torch.device(NAME, _C._get_device()),
            enable_timing=enable_timing,
            blocking=blocking,
        )


def current_stream(device=None) -> torch.Stream:
    """设备上的当前流（缺省当前设备）；先附着设备层。"""
    return torch.accelerator.current_stream(_index(device))


def default_stream(device=None) -> torch.Stream:
    """设备的默认流：恒为 0 号流，不碰设备层。"""
    index = _index(device)
    # 官方的「包住一条已有的流」要设备类型的编号：从这个设备上任一条流读出来。
    device_type = torch.Stream(device=torch.device(NAME, index)).device_type
    return torch.Stream(stream_id=0, device_index=index, device_type=device_type)


def set_stream(stream: torch.Stream) -> None:
    """把 ``stream`` 设成它所在设备的当前流。"""
    torch.accelerator.set_stream(stream)


class StreamContext:
    """``with stream(s):`` 里当前流是 ``s``，出来（含异常）还原；``s`` 是 ``None`` 什么也不换。"""

    def __init__(self, stream: torch.Stream | None) -> None:
        self.stream = stream
        self.previous = None

    def __enter__(self) -> None:
        if self.stream is None:
            return
        self.previous = torch.accelerator.current_stream(self.stream.device_index)
        torch.accelerator.set_stream(self.stream)

    def __exit__(self, *exc_info) -> bool:
        if self.previous is not None:
            torch.accelerator.set_stream(self.previous)
        return False


def stream(stream: torch.Stream | None) -> StreamContext:
    """上下文管理器：进去把 ``stream`` 设成当前流，出来还原（同 ``torch.cuda.stream``）。"""
    return StreamContext(stream)


def is_current_stream_capturing() -> bool:
    """当前流在不在图捕获：有图录制活着（``DopeGraph.capture_begin`` 到 ``capture_end`` 之间）就是真。

    单队列、单执行序列，不分哪条流；设备层没附着、核心没有图功能时是 ``False``，不抛。
    """
    return _C._is_capturing()
