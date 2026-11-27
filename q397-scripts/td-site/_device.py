"""设备与设备内存：torch-dope 里只有这里去碰核心的设备层（``dopeadapter.eager``）。

**开设备**：哪个后端由环境变量 ``TORCH_DOPE_BACKEND`` 选，没设（或设成空串）就是 ``fake``：核心的假后端，
在内存里仿真、不碰板；``dort`` 是真板，经核心门面的 ``eager.open("dort", …)``，板号、板锁、日志目录、池区
大小与等待上限都来自环境变量（名字、取值、必给项与缺省都在 ``_options``，那里是读环境变量的唯一一处）。
窗口闸、板占用、板锁的取法都在核心那一层，这里只把参数交过去：``dort`` 缺必给项就报错、不替人默认，
门面拒了（没开上板窗口、不在 Linux 上）就原样往上抛——绝不悄悄换成假后端，不然上板的证据会是假的。

**设备内存**：``alloc`` 向 torch 的设备分配器要一块 storage（C++ 的 ``DopeDeviceAllocator``，登记在
PrivateUse1 的槽里，经核心的 C 函数表向设备层的池要块），一次分配就是一个 storage，不在里面再分。分配器
的 deleter 在放手的那个线程里同步跑、不取 GIL、不进 Python，所以这里不替它挂任何 Python 回调。数据进出
（主机与设备之间、设备与设备之间的拷贝）都在 C++ 的拷贝内核里，按池地址（``data_ptr()``）经核心的 C 函数表
做（``csrc/runtime/copy.cpp``），Python 一侧不碰数据。池放不下是 ``torch.OutOfMemoryError``，消息带核心给的
请求量、池区大小、已用与最大空闲块。不再经 DLPack 造 storage。

**申请量取整**：向设备层要的字节数一律向上取整到 ``PAD_BYTES``（64）的倍数。新路线的 vadd 对被写的指针
（``w``、``rw``）：静态长度的尾巴读回合并后整 64 字节行写回，至多多碰 63 字节，运行期 ``valid`` 的尾块写补
到 32 字节；ABI 登记的范围按 64 字节补齐（只读的指针补齐到 32），守卫按它核缓冲放不放得下。64 的倍数对 32
也够，所以一律取 64；多出来的字节只是余量，张量的元素数与形状不变。所以 storage 的大小不再等于张量的字节
数：搬运按张量自己的字节范围算（C++ 的 ``byte_range``：从第一个元素到最后一个元素的末尾，池地址加偏移），
不按 storage 的大小，也不从 storage 的起点算。池里占的块长是 512 的倍数，取整到 64 不会跨过 512 的边界，
池的占用不变。

出处：这一层取代并入的原型里的 Rust 设备内存（``torch-dope@a45fc22:src/memory.rs``，Rust 部分已迁进核心
仓的设备层）。
"""

import sys

import torch

from torch_dope import _options

# 设备内存的申请量取整到这么多字节的倍数（新路线 vadd 对被写的指针的补齐单位；只读的指针补到 32）。
# 与 ``csrc/runtime/allocator.h`` 的 ``kPadBytes`` 同值。
PAD_BYTES = 64


def round_up(nbytes: int) -> int:
    """向上取整到 ``PAD_BYTES`` 的倍数；0 还是 0（零字节的缓冲不占池）。"""
    return -(-nbytes // PAD_BYTES) * PAD_BYTES


# 本包自己开的设备层（``open_device`` 留下的 ``dopeadapter.eager.Device``）；别人（Worker）开的不在这里，
# 取进程当前的（``current``）。留一个引用也让包了一层的替身（测试里换进来的）有处可放。
_handle = None

# 设备层没开：说清由谁打开。
NOT_OPEN = "[dope:device_not_open] dope 设备层还没开：由 vLLM 的 Worker、测试夹具或脚本经 eager.open 打开"


def open_device(**overrides):
    """按环境变量与覆盖项开核心的设备层，留下句柄并返回它。

    覆盖项（``backend``、``board``、``board_lock``、``journal``、``pool_bytes``、``wait_s``）优先于环境变量，逐项算
    （``_options.read``）。先核参数（不合格就抛、点名是哪个变量或哪个覆盖项，那时还没碰核心的门面），再开：
    ``fake`` 开假后端（``eager.open("fake", …)``，不传板号与板锁：假后端不收它们），``dort`` 开
    ``eager.open("dort", …)``。全进程同时只有一个设备层：已有一个开着时核心报 ``Rejected("already_open")``，
    原样往上传。
    """
    global _handle
    options = _options.read(overrides=overrides)
    from dopeadapter import eager

    shared = {"journal": options.journal, "pool_bytes": options.pool_bytes, "wait_s": options.wait_s}
    if options.backend == "fake":
        _handle = eager.open("fake", **shared)
    else:
        _handle = eager.open("dort", board=options.board, board_lock=options.board_lock, **shared)
    return _handle


def close_device() -> None:
    """关进程当前的设备层，不管是谁打开的（Worker 直接用核心的门面开的也关）；没开就什么也不做。

    关了之后 ``torch.dope`` 回到「没附着」：下一次进 ``_lazy_init`` 重新附着（设备层再开起来之后）。
    池区里还活着的 storage 之后放手是空操作（核心的句柄带开设备编号），不会碰到新开的设备层。
    """
    global _handle
    from dopeadapter import eager

    try:
        device = eager.current()
    except eager.Rejected as error:
        if error.code != "device_not_open":
            raise
        device = None
    if device is not None:
        device.close()
    _handle = None
    module = sys.modules.get("torch_dope._module")
    if module is not None:
        module._forget_initialization()


def is_open() -> bool:
    """进程里现在有没有开着的设备层（不管谁打开的）。不抛：核心说「没开」就是假。"""
    from dopeadapter import eager

    try:
        eager.current()
    except eager.Rejected as error:
        if error.code != "device_not_open":
            raise
        return False
    return True


def current():
    """进程当前的设备层（不管谁打开的）；没开抛 ``RuntimeError``，消息说清由谁打开（:data:`NOT_OPEN`）。"""
    from dopeadapter import eager

    try:
        return eager.current()
    except eager.Rejected as error:
        if error.code != "device_not_open":
            raise
        raise RuntimeError(NOT_OPEN) from error


def _alive(device) -> bool:
    """这个设备层对象还开着：它的 ``info()`` 不报 ``device_not_open``（关了的对象之后每个调用都是它）。"""
    from dopeadapter import eager

    try:
        device.info()
    except eager.Rejected as error:
        if error.code == "device_not_open":
            return False
        raise
    return True


def handle():
    """用着的设备层：本包自己开的（``open_device`` 留下的）优先，没有就取进程当前的（别人开的）。

    不自己开：设备层由打开者打开，没开抛 ``RuntimeError``（``NOT_OPEN``）。留着的句柄要仍是现在开着的设备层
    （或包着它的替身，测试里有）：打开者把它关了、又开了新的，它就是过期的——丢掉，改用现在开着的。不然 Python
    一侧还对着关掉的旧设备层搬运与查询，而 C++ 一侧经核心的函数表用的是新的。
    """
    global _handle
    try:
        device = current()
    except RuntimeError:
        _handle = None  # 一个设备层也没开着：留着的句柄必是过期的
        raise
    if _handle is not None:
        if _handle is device or _alive(_handle):
            return _handle
        _handle = None
    return device


# 池区大小的缓存：(设备层对象, pool_bytes)。池区大小开设备之后不变，重开设备（换了对象）就重读。
_pool = None


def pool_bytes() -> int:
    """设备层池区的大小（字节），取自设备层的配置（``info()["pool_bytes"]``）；按开着的设备层缓存，不每次都问。"""
    global _pool
    device = handle()
    if _pool is None or _pool[0] is not device:
        _pool = (device, device.info()["pool_bytes"])
    return _pool[1]


def alloc(nbytes: int, index: int = 0) -> torch.UntypedStorage:
    """向 torch 的设备分配器要一块缓冲，返回它的 storage；申请量是 ``nbytes`` 向上取整到 64 的倍数。

    一个芯粒一个设备：缓冲分在 ``index`` 号设备那颗芯粒上；序号要小于设备数，不然是 ``ValueError``。
    设备层还没附着就先附着（Hooks 的初始化回调 ``_lazy_init``），没开设备层抛 ``[dope:device_not_open]``。
    池放不下是 ``torch.OutOfMemoryError``。零字节的缓冲不占池，交出的是 ``data_ptr()`` 为 0 的空 storage。
    """
    from torch_dope import _indexing

    _indexing.index_of(index)
    return torch.UntypedStorage(round_up(nbytes), device=torch.device("dope", index))
