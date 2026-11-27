"""torch 的 dope 后端（KS1，PrivateUse1）。

``import torch_dope`` 本身不注册：不改 PrivateUse1 的槽、不 import 设备模块与算子、不加载 C++ 扩展、不 import
``dopeadapter``。注册有两条路，走同一个序列（``_register``）：torch.backends 的 autoload 入口
:func:`_autoload`（``import torch`` 的末尾被调，装了本包就自动注册）与显式的 :func:`register`。注册之后：
``torch.device("dope")``、``Tensor.dope()``、``torch.dope.*``，aten 算子也已挂上。

注册只注册：不开设备、不取板锁。设备层由打开者打开（vLLM 的 Worker；测试夹具与脚本用 :func:`open_device`），
第一次用到 dope 设备时 ``torch.dope`` 附着它。设备内存在核心仓的设备层，设备运行时（Hooks、Guard、分配器）在
C++ 扩展 ``torch_dope._C``。
"""

import contextlib
import warnings

# PrivateUse1 的设备名（已定，不随意改名）。
NAME = "dope"
# PrivateUse1 的槽没被占时的名字：torch 的缺省。
DEFAULT_SLOT_NAME = "privateuseone"


def __getattr__(name: str):
    """``torch_dope.fallback`` 随用随导入：回退的放行名单（``allow_group`` 等）在注册之前之后都够得着。"""
    if name == "fallback":
        import importlib

        return importlib.import_module("torch_dope.fallback")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def register() -> None:
    """注册 PrivateUse1 设备 ``dope``：加载 C++ 扩展、改名、登记设备模块、生成方法与属性。

    走与自动加载同一个序列（探测、注册；详见 ``torch_dope._register``），区别是错误照抛、不看
    ``DOPE_AUTOLOAD``。槽已被别的后端名占了就抛 ``RuntimeError``，消息写出占用者的名字，绝不强改名
    （PrivateUse1 的名字全进程只能定一次）；槽的名字已是 ``dope``、``torch.dope`` 也确是本包注册的设备模块：
    幂等，直接返回；名字是 ``dope`` 而设备模块不是本包的（别的东西先占了这个名字）：抛 ``RuntimeError``。
    torch 不是钉的版本抛 ``ImportError``。**不开设备**：设备层由打开者打开。可以从多个线程调；插件每进程调两次
    也无碍。
    """
    from torch_dope import _register

    _register.register()


def _autoload() -> None:
    """``torch.backends`` 的入口（``[project.entry-points."torch.backends"]``）：``import torch`` 的末尾被调。

    **绝不抛**：入口抛异常整个 ``import torch`` 就失败，所以捕获一切异常转成 ``RuntimeWarning``（点名原因，
    说怎么关）；连「警告被升成错误」也吞掉。``DOPE_AUTOLOAD=0`` 只关本后端的自动加载
    （``TORCH_DEVICE_BACKEND_AUTOLOAD=0`` 是 torch 的全局开关）。
    """
    try:
        from torch_dope import _register

        _register.autoload()
    except Exception as error:
        message = (
            f"torch-dope 没有自动注册 dope 设备（{type(error).__name__}：{error}）。要关掉自动加载设 "
            "DOPE_AUTOLOAD=0；要排查就显式调 torch_dope.register()，错误会原样抛出。"
        )
        # 用户可能把警告升成了错误：入口仍然不抛（抛了整个 import torch 就失败）。
        with contextlib.suppress(Exception):
            warnings.warn(message, RuntimeWarning, stacklevel=2)


def open_device(**overrides):
    """开核心的设备层并返回它：核心门面 ``eager.open`` 的薄包装，显式调用，不由第一次算子触发。

    后端与参数来自环境变量（``TORCH_DOPE_BACKEND`` 等，``_options`` 是读它们的唯一一处），调用方给的覆盖项
    （``backend``、``board``、``board_lock``、``journal``、``pool_bytes``、``wait_s``）优先。vLLM 的 Worker
    不走这里，直接用核心的门面；脚本与测试夹具用它。全进程只有一个设备层，已有一个开着是核心的
    ``already_open``。
    """
    from torch_dope import _device

    return _device.open_device(**overrides)


def close_device() -> None:
    """关进程当前的设备层（不管谁打开的）；没开就什么也不做。关了可以再开，之后重新附着。"""
    from torch_dope import _device

    _device.close_device()
