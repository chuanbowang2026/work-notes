"""``torch.dope``：torch 对设备模块要的那几个函数，加 ``device`` 上下文管理器与 ``_lazy_init``。

这个模块本身就是注册给 torch 的设备模块（``torch.dope is torch_dope._module``），由
:func:`torch_dope.register` 登记（``torch._register_device_module``）。一个芯粒一个设备（``dope:k`` 就是
chip k，``device_count()`` 是板上的芯粒数，设备层开之前是 1；板内张量并行时 tp 颗芯粒合成一个逻辑设备
``dope:0``，见 ``torch.dope.tp``），当前设备是线程局部的（C++ 的 Guard 里）；
发射都同步，所以 ``synchronize`` 只是转调核心的 ``sync``；``_is_in_bad_fork`` 与 ``manual_seed_all`` 是
torch 的 ``_seed_custom_device`` 要调的，缺了它们每次 ``torch.manual_seed`` 都发 ``UserWarning``。

``_lazy_init`` 的写法照 ``torch/cuda/__init__.py``：双检锁，加线程本地的 ``_tls.is_initializing`` 防重入——
开设备的过程里若又建 torch 张量，会回到 ``_lazy_init`` 自己，没有这道防护就会递归或死锁。

出处与许可：函数的清单与形状取自 PyTorch v2.11.0 的 ``torch/utils/backend_registration.py``
（``_DummyBackendModule``），``_lazy_init`` 的双检锁与线程本地标记取自同一版本的 ``torch/cuda/__init__.py``，
都是 BSD-3-Clause；这里按 dope 重写，没有拷整段代码。升到 v2.13.0 时对过：这两处在 v2.13.0 里与 v2.11.0
逐字相同，所以出处仍写 v2.11.0。
"""

import importlib
import threading

import torch

from torch_dope import _C, _device, _indexing

_initialized = False
# ``_lazy_init`` 完整成功过一次（附着、登记门卫这些只做一次的事做完了）；设备层关了再开不清它。
_ever_initialized = False
_tls = threading.local()
_initialization_lock = threading.Lock()
# 登记门卫（计算类算子）只登记一次：设备层关了再开、重新附着时不再登记（重复登记会被拒）。
_gate_installed = False


def _is_in_bad_fork() -> bool:
    """附着过设备层的进程 fork 出的子进程里为真：设备层在子进程里不可信（C++ 一侧的 pthread_atfork 标志）。"""
    return _C._is_in_bad_fork()


def _attached_by_lazy_init() -> bool:
    """``_lazy_init`` 在这一轮开着的设备层上做过附着；fork 出的子进程里不算。"""
    return _initialized and not _is_in_bad_fork()


def is_initialized() -> bool:
    """设备层是否已经附着：``_lazy_init`` 成功过，并且设备层现在开着；fork 出的子进程里不算。

    关了再开之后直接用设备（分配、统计，不再调 ``init()``）也算：torch 的懒初始化回调全进程只跑一次，之后没人
    再置 ``_initialized``；而核心的函数表按「当前设备层」工作，附着只是核有没有（核心的 C 接口头文件），所以
    附着过一次、设备层又开着，就是可用的。设备层关着（``close_device`` 之后、再开之前）是假。
    """
    if _is_in_bad_fork():
        return False
    if _initialized:
        return True
    return _ever_initialized and _device.is_open()


def _install_gate() -> None:
    """登记计算类算子：调登记门卫的入口 ``torch_dope.gate.install()``（它自己幂等；这里也只调成功的一次）。

    门卫模块由登记门卫那条线提供；它还没并入时没有这个模块，这里什么也不做。模块有、却在导入时坏了
    （它自己缺依赖之类）要抛出来：只有「没有 torch_dope.gate 这个模块」才算没有。
    """
    global _gate_installed
    if _gate_installed:
        return
    try:
        gate = importlib.import_module("torch_dope.gate")
    except ModuleNotFoundError as error:
        if error.name != "torch_dope.gate":
            raise
        return
    gate.install()
    importlib.import_module("torch_dope.composite").install()
    _gate_installed = True


def _lazy_init() -> None:
    """第一次用到 ``dope`` 设备时附着核心的设备层，并登记计算类算子；之后什么也不做。

    **不自己开设备层**：核设备层已被打开者开了（``eager.current()``），没开就抛
    ``[dope:device_not_open]``，说清由谁打开；没开是可以补上的，不算「失败过」，打开者开了之后再进来就成。
    附着（``_C._attach``）与登记门卫任一步失败，错原样抛出、不算初始化过，下一次用到时再来一遍。
    写法照 ``torch/cuda/__init__.py``：双检锁，加线程本地的 ``_tls.is_initializing`` 防重入——附着的过程里
    若又建 torch 张量，会回到 ``_lazy_init`` 自己，没有这道防护就会递归或死锁。
    """
    global _initialized, _ever_initialized
    # 第一道检查不拿锁：已经初始化了、或是同一个线程在附着的当中又回到这里，都直接返回。
    # 看的是 ``_lazy_init`` 自己的标志（不是 ``is_initialized()``）：关了再开之后显式 ``init()`` 要重新附着。
    if _attached_by_lazy_init() or hasattr(_tls, "is_initializing"):
        return
    with _initialization_lock:
        # 第二道检查：在锁外等的线程拿到锁时，别的线程已经好了，没有剩下的事。
        if _attached_by_lazy_init():
            return
        if _is_in_bad_fork():
            raise RuntimeError(
                "在 fork 出的子进程里不能重新初始化 dope（设备层与板锁都不能跨 fork 用）："
                "多进程请用 spawn，在子进程里自己打开设备层"
            )
        _tls.is_initializing = True
        try:
            _device.current()
            _C._attach()
            _install_gate()
        finally:
            del _tls.is_initializing
        _initialized = True
        _ever_initialized = True


def init() -> None:
    """确保设备层已附着；已经附着了就什么也不做。"""
    _lazy_init()


def _forget_initialization() -> None:
    """设备层关了：回到「没初始化」，下一次进 ``_lazy_init`` 再附着（``_device.close_device`` 调）。"""
    global _initialized
    with _initialization_lock:
        _initialized = False


def is_available() -> bool:
    return True


def get_amp_supported_dtype() -> list[torch.dtype]:
    """autocast 可用的 dtype：只有 bfloat16（f16 不在设备的 dtype 面里）。``torch.autocast("dope")`` 要它。"""
    return [torch.bfloat16]


def device_count() -> int:
    """设备数：一个芯粒一个设备（``dope:k`` 就是 chip k），板上几颗芯粒就几个。

    要问核心才知道：设备层开着、还没附着就先附着（同第一次用到设备），再问；设备层没开过时是 1
    （只认 0 号，chip0 总在）。设备层关了之后是关之前的芯粒数，再开（不管谁开的）就跟着新开的走。
    板内张量并行（打开者给核心 ``tp=N``，N 大于等于 2）时是 1：N 颗芯粒合成一个逻辑设备 ``dope:0``
    （``torch.dope.tp``）；
    tp 在附着时读，设备层被别人按别的 tp 重开、没有重新附着的话不跟着变（``torch_dope.close_device``
    之后会重新附着）。
    """
    if not _is_in_bad_fork() and not _attached_by_lazy_init() and _device.is_open():
        _lazy_init()
    return _C._get_device_count()


def current_device() -> int:
    """当前设备序号：C++ 的 Guard 里线程局部的那个（缺省 0）。"""
    return _C._get_device()


# torch 自己与本包的别处用这个名字取设备序号（老名字）。
_index_of = _indexing.index_of


def set_device(device) -> None:
    """设当前线程的当前设备：序号要小于设备数（1 号起先附着，见 ``device_count``），不然报错。

    经 C++ 的 Guard，``torch.accelerator`` 看到的是同一个当前设备。``-1`` 也报错（``ValueError``）：
    这与 CUDA 不同，``torch.cuda.set_device(-1)`` 是空操作。
    """
    _C._set_device(_indexing.index_of(device))


def _exchange_device(device: int) -> int:
    """换设备并返回换下来的序号；负的序号是不换、返回 -1（同 ``torch.cuda._exchange_device``）。

    1 号起要知道板上几颗芯粒：设备层开着、还没附着就先附着（同 ``torch.cuda._exchange_device`` 先懒初始化）。
    """
    if device > 0 and not _attached_by_lazy_init():
        device_count()
    return _C._exchange_device(device)


def _maybe_exchange_device(device: int) -> int:
    """同 ``_exchange_device``，负的序号不碰设备（``_DeviceGuard`` 与 ``device`` 退出时用）。"""
    if device < 0:
        return -1
    return _C._exchange_device(device)


class device:  # 名字照 torch.cuda.device：torch 与用户都这么叫它
    """上下文管理器：进入时把当前设备设成 ``device``（``None`` 是不换），退出时恢复。返回的不是设备句柄。"""

    def __init__(self, device) -> None:
        self.idx = _indexing.index_of(device, optional=True, current=-1)
        self.prev_idx = -1

    def __enter__(self) -> None:
        self.prev_idx = _maybe_exchange_device(self.idx)

    def __exit__(self, *exc_info) -> bool:
        _maybe_exchange_device(self.prev_idx)
        return False


class _DeviceGuard:
    """同 ``torch.cuda._DeviceGuard``：dynamo、inductor 与 Triton 的生成代码用，进来换设备、出去还原。"""

    def __init__(self, index: int) -> None:
        self.idx = index
        self.prev_idx = -1

    def __enter__(self) -> None:
        self.prev_idx = _exchange_device(self.idx)

    def __exit__(self, *exc_info) -> bool:
        _maybe_exchange_device(self.prev_idx)
        return False


def synchronize(device=None) -> None:
    """等设备上的活做完：转调核心的 ``sync``（经 Guard），先附着；设备层没开抛 ``[dope:device_not_open]``。"""
    index = _indexing.index_of(device, optional=True, current=current_device())
    _lazy_init()
    torch.accelerator.synchronize(index)


# 设备模块的其余函数面在各自的文件里，名字并进这里（``torch.dope`` 就是本模块）：放在最后，它们回头用本模块的
# ``_lazy_init`` 与 ``current_device``。板内张量并行整个子模块并进来：``torch.dope.tp`` 就是
# ``torch_dope._tp``（``size``、``scatter_``）。
from torch_dope import _tp as tp  # noqa: E402, F401
from torch_dope._graph import (  # noqa: E402, F401
    AuditFinding,
    DopeGraph,
    LayerProgram,
    capture_audit,
    graph,
    graph_pool_handle,
    layer_available,
    layer_tp_available,
)
from torch_dope._memory import (  # noqa: E402, F401
    empty_cache,
    max_free_block,
    max_memory_allocated,
    max_memory_reserved,
    mem_get_info,
    memory_allocated,
    memory_reserved,
    memory_stats,
    reset_accumulated_memory_stats,
    reset_peak_memory_stats,
)
from torch_dope._properties import (  # noqa: E402, F401
    get_device_capability,
    get_device_limit,
    get_device_name,
    get_device_properties,
    is_bf16_supported,
)
from torch_dope._random import (  # noqa: E402, F401
    get_rng_state,
    get_rng_state_all,
    initial_seed,
    manual_seed,
    manual_seed_all,
    seed,
    seed_all,
    set_rng_state,
    set_rng_state_all,
)
from torch_dope._streams import (  # noqa: E402, F401
    Event,
    Stream,
    StreamContext,
    current_stream,
    default_stream,
    is_current_stream_capturing,
    set_stream,
    stream,
)

# 覆盖账：``torch.dope.coverage()`` 就是 ``torch_dope.coverage.ledger``。
from torch_dope.coverage import ledger as coverage  # noqa: E402, F401

# 回退与主机实现的计数：``torch.dope.fallback_stats()`` 就是 ``torch_dope.fallback.stats``。
from torch_dope.fallback import stats as fallback_stats  # noqa: E402, F401


def __getattr__(name: str):
    """``default_generators``：每个设备的缺省生成器，一个元组，每次现算（设备数是现开着的板上的芯粒数）。

    同一个序号每次给同一个 ``torch.Generator`` 对象；FlagGems 的设备端随机 kernel 按
    ``default_generators[序号]`` 取。
    """
    if name == "default_generators":
        from torch_dope import _random

        return _random.generators()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
