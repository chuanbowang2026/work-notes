"""注册序列与自动加载：探测、加载 C++ 扩展、改名、登记设备模块、生成方法。

**只注册，不开设备**：不取板锁，不 import FlagGems，不附着设备层（附着在第一次用到 dope 设备时，
``torch.dope._lazy_init``；设备层由打开者打开）。显式 :func:`register` 与 torch.backends 入口 :func:`autoload`
走同一序列，区别只有两条：入口先看 ``DOPE_AUTOLOAD``；入口里的任何失败都转成 ``RuntimeWarning``
（``torch_dope._autoload`` 包着，绝不抛：入口抛了整个 ``import torch`` 就失败）。显式 ``register()``
错误照抛、幂等、可以从多个线程调。

探测按序，都只读环境、不开设备、fork 安全：

1. （只有入口）``DOPE_AUTOLOAD=0`` 就返回；
2. 槽：``privateuseone``（空闲）或已是 ``dope`` 且 ``torch.dope`` 是本包的设备模块（已注册，返回）；被别的
   后端占了就拒，消息点名占用者。**排在加载扩展之前**：加载会在静态初始化里登记 PrivateUse1 的 Hooks，
   那只许登记一次；
3. 选项：``_options.read()`` 的语法与必给项核对（``dort`` 缺板号或板锁就拒）；设备栈归核心的门面开设备时核；
4. 构建：``torch.__version__`` 等于钉的版本（**排在加载扩展之前**）、核心的共享库可加载；函数表的 ABI 版本在
   附着时核（``_C._attach``）。

然后注册序列：① 加载 ``torch_dope._C``（静态初始化里登记 Hooks、Guard、设备与主机分配器、生成器、
AutocastPrivateUse1 的 fallthrough；导入时登记机制类内核与全局回退）；② 把回退的策略交给扩展
（``fallback.sync()``）；③ ``rename_privateuse1_backend("dope")``；④ ``_register_device_module``；⑤
``generate_methods_for_privateuse1_backend(for_storage=True)``；⑥ 换上认改名设备的
``Tensor.__dlpack_device__``（torch 的缺陷，见 ``_dlpack``）。会失败的导入都排在改名之前：失败时槽原样没
动，修好之后可以再调；反过来，槽改了名而这些没挂上，之后的 ``register()`` 会把它当成「已注册」放过。

照 OpenReg 的 ``__init__.py`` 写，不再用实验入口 ``_setup_privateuseone_for_python_backend``
（它登记的是 Python 版的 Hooks 与 Guard，那些现在在 C++ 里）。
"""

import importlib
import sys
import threading

from torch_dope import DEFAULT_SLOT_NAME, NAME, _options, _pin

_lock = threading.RLock()


def check_torch_version(actual: object) -> None:
    """装着的 torch 不是钉的版本就抛 ``ImportError``，点名钉的与实际的版本；本地版本后缀（``+cpu``）不算。

    与扩展自己那道断言（``PyInit__C``）同一个说法同一种异常，哪一道先拦住，用户看到的都一样。
    """
    pinned = _pin.TORCH
    if str(actual).split("+", 1)[0] != pinned:
        raise ImportError(
            f"torch-dope 的扩展按 torch {pinned} 构建并精确钉住它，当前装的是 torch {actual}："
            f"装回 torch=={pinned}，不要拿别的版本跑"
        )


def register() -> None:
    """显式注册：错误照抛，幂等，不看 ``DOPE_AUTOLOAD``。"""
    with _lock:
        _sequence()


def autoload() -> None:
    """torch.backends 入口的本体：``DOPE_AUTOLOAD=0`` 就什么也不做，否则同 :func:`register`。

    错误由调用方（``torch_dope._autoload``）转成警告。
    """
    if not _options.autoload_enabled():
        return
    register()


def _already_registered(torch) -> bool:
    """槽的名字已是 ``dope``、``torch.dope`` 也确是本包注册的设备模块；名字是 ``dope`` 而模块不是本包的就拒。

    不 import ``_module``（它要 import 扩展）：没 import 过它，``torch.dope`` 就不可能是它。
    """
    if torch._C._get_privateuse1_backend_name() != NAME:
        return False
    ours = sys.modules.get("torch_dope._module")
    if ours is not None and getattr(torch, NAME, None) is ours:
        return True
    raise RuntimeError(
        f"PrivateUse1 槽的名字已是 {NAME!r}，但 torch.{NAME} 不是本包注册的设备模块："
        "别的东西先占了这个名字，本包不接手"
    )


def _sequence() -> None:
    import torch

    # 探测 2：槽
    if _already_registered(torch):
        return
    taken = torch._C._get_privateuse1_backend_name()
    if taken != DEFAULT_SLOT_NAME:
        raise RuntimeError(
            f"PrivateUse1 槽已被后端 {taken!r} 占用：torch-dope 要用它注册 {NAME!r}，不强改名"
            "（PrivateUse1 的名字全进程只能定一次）。同一个进程里只能有一个 PrivateUse1 后端"
        )
    # 探测 3：选项（语法与必给项）。设备栈（dort 在不在 Linux 上、窗口、设备节点）是核心的事：门面开设备时核，
    # 这里不抄一份——抄了两处会对不上；设备节点的探测应由核心的探测函数给，现在核心还没有它。
    _options.read()
    # 探测 4：构建
    check_torch_version(torch.__version__)
    try:
        importlib.import_module("dopeadapter._rt")
    except ImportError as error:
        raise ImportError(
            f"核心的设备层 dopeadapter 加载不了（{error}）：要装核心（按提交装，见 README「安装与依赖」）"
        ) from error
    # 注册序列：会失败的导入先做，改名最后。
    importlib.import_module("torch_dope._C")  # 加载就登记了机制类内核与全局回退
    importlib.import_module("torch_dope.fallback").sync()  # 回退的策略（模式、放行名单）交给扩展
    module = importlib.import_module("torch_dope._module")
    torch.utils.rename_privateuse1_backend(NAME)
    torch._register_device_module(NAME, module)
    torch.utils.generate_methods_for_privateuse1_backend(for_storage=True)
    importlib.import_module("torch_dope._dlpack").install()
    importlib.import_module("torch_dope._exit").install()  # 退出前收自动求导引擎的设备线程
