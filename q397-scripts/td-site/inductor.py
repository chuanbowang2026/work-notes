"""把设备 ``dope`` 登记给 Dynamo 与 Inductor（``torch.compile`` 的两半）。

**缺省不装**：``install()`` 要显式调（或由 vLLM 平台的编译开关调）。登记要 import
``torch._inductor.codegen.triton``，那是一大坨（sympy、调度器、代码生成器）；``import torch`` 的末尾会调
torch-dope 的自动加载，在那里拖进来会拖慢每一次 ``import torch``。所以本模块的重 import 全在函数里。

装上之后 ``torch.compile(模型)`` 能为 dope 设备生成 Triton kernel，生成的包装经本后端的 driver 与 launcher
发射。**生成的 kernel 收不收由编译链说了算**：本模块只管登记，不保证每个 kernel 都编得出来
（扫描工具 ``tools/inductor_scan.py`` 把一次编译里生成的 kernel 逐个过链、产出收/拒表）。

上游留了口的四处（都是公开 API，照官方 nvidia / Intel XPU 的做法）：

1. ``torch._dynamo.device_interface.register_interface_for_device``：Dynamo 的设备接口；
2. ``torch._inductor.codegen.common.register_backend_for_device``：调度与包装代码生成；
3. ``torch._inductor.codegen.common.register_device_op_overrides``：生成的包装里设备相关的几句；
4. 分配不用管：包装对 cpu/cuda/xpu/mtia 以外的设备走通用的 ``empty_strided(..., device='dope')``。

上游**没有**留口、必须本地打补丁的两处（见 :func:`patch_gpu_types`、:func:`patch_has_triton`）。
两处都先核上游的形状，对不上就抛 :class:`UpstreamShapeChanged`——升 torch 时先红在这里，
而不是生成出一堆默默走错路的代码。
"""

from __future__ import annotations

import contextlib
import threading

import torch
from dopeadapter import device_params

__all__ = [
    "ARCH",
    "BACKEND_FEATURES_OFF",
    "BACKEND_FEATURES_ON",
    "BlockBudgetMismatch",
    "CORES_PER_JOB",
    "DEVICE",
    "GRID_AXIS_MAX",
    "MASKED_BLOCK_MAX_ROWS",
    "TILE_MAX_ELEMENTS",
    "UpstreamShapeChanged",
    "apply_device_blocks",
    "block_configs",
    "check_block_budget_matches_mask_constant",
    "compile_with_fallback",
    "device_blocks",
    "install",
    "installed",
]

# 设备的几个数只有一处定义：核心的设备参数表。取数的另两处（FlagGems 的 dope 厂商配置、
# triton-dope 的 driver）由 triton-dope 的 `test_device_params_one_source.py` 守着，这里是第三处。
#: 一块至多多少个元素（docc 的向量缓冲放得下的）
TILE_MAX_ELEMENTS = device_params.TILE_MAX_ELEMENTS
#: 二维块至多多少行（带 mask 的尾巴按行拆搬，docc 的上限）
MASKED_BLOCK_MAX_ROWS = device_params.MASKED_BLOCK_MAX_ROWS
#: 一个作业几颗核（calcc 给 2 的 kernel，一次发射是 ceil(program 数 / 2) 个作业）
CORES_PER_JOB = device_params.CORES_PER_JOB
#: 网格每一维至多多少个 program
GRID_AXIS_MAX = device_params.GRID_AXIS_MAX

#: PrivateUse1 的设备名，与 ``torch_dope.NAME`` 同一个（这里不 import 它，免得循环）
DEVICE = "dope"
#: Inductor 放进 ``GPUTarget`` 的 arch：Triton 后端认的那个目标名（芯片名的小写）。
#: 这里不 import `_properties` 取它：那个模块要加载 C++ 扩展，而本模块的块大小那一半
#: 在没编扩展的环境里也要能用（测试直接问 `block_configs`）。两者一致由测试守着。
ARCH = "ks1"

#: 开着的后端能力：合同里有的才开
#:
#: - ``INPLACE_BUFFERS``：原地更新缓冲，合同的写法 E 与局部缓冲就是这个形状；
#: - ``TUPLE_REDUCTION``：多输出归约（``var_mean``）落成两条 ``linalg.reduce``，合同收。
BACKEND_FEATURES_ON = ("INPLACE_BUFFERS", "TUPLE_REDUCTION")

#: 关掉的后端能力：合同里没有的一律关
#:
#: 关掉的后果是 Inductor **不为它们生成 Triton kernel**，这些算子留在图里当外部算子或 aten 调用，
#: 按逐算子那条路走（有设备内核就上设备，没有就按回退策略办）。留着才糟：Inductor 会生成
#: ``tl.sort`` / ``tl.cumsum`` 这类我们一定编不出来的东西，变成「先生成再失败」，
#: 比「一开始就不生成」难查得多。多模型下这一条最要紧——MoE 的路由用 ``topk`` 与 ``cumsum``，
#: 线性注意力与 GDN 的状态更新用 ``cumsum``。
BACKEND_FEATURES_OFF = (
    "SCAN",  # 扫描（cumsum 一族）：合同的 op 白名单里没有
    "SORT",  # 排序（sort、topk、argsort）：同上
    "FOREACH",  # 一个 kernel 读写 N 个互不相干的缓冲：与访问摘要「每个指针各自求范围」不合
    "BUCKETIZE",  # searchsorted 的二分：先关，要开再配夹具
    "MASKED_SCATTER_WITH_INDEX",  # 元素粒度的 scatter：合同一期不收
    "TRITON_TEMPLATES",  # 矩阵乘模板是 max_autotune 的东西，我们的矩阵乘走别处
    # 下面两项上游的 `TritonScheduling` 自己也不声明，我们一并关着：
    "PREFER_STORE_LOOP_ORDER",  # 循环序的偏好，不是能力；我们的作业数由块大小定，不靠它
    "REDUCE_TO_SINGLE_ELEMENT",  # 上游只在「协作归约」开着时加上，我们不做协作归约
)

#: 上游 `torch/_inductor/utils.py` 里 `GPU_TYPES` 的内容（核形状用）。多了少了都先红
UPSTREAM_GPU_TYPES = ("cuda", "mps", "xpu", "mtia")
#: 上游 `torch/utils/_triton.py` 的 `has_triton()` 里认的设备（核形状用）
UPSTREAM_TRITON_DEVICES = ("cuda", "xpu", "cpu", "mtia")

_lock = threading.RLock()
_installed = False


class UpstreamShapeChanged(RuntimeError):
    """上游那两处写死 CUDA 一族的地方变了样，本地补丁打不上。

    不是「少装一个优化」：`is_gpu()` 在 Inductor 里有三十多处调用点（调度器要不要按 GPU 走、索引归一、
    循环重排、设备守卫、缺 Triton 时报什么错），`has_triton()` 决定调度器会不会直接抛 `TritonMissing`。
    打不上就停下，不留一个「装了但没生效」的状态。
    """


# ───────────────────────── 一、Dynamo 的设备接口 ─────────────────────────


def _make_interface():
    from torch._dynamo.device_interface import DeviceInterface

    class DopeWorker:
        """跑在编译子进程里的那一半：只问属性，不碰设备。"""

        @staticmethod
        def set_device(device: int) -> None:
            torch.dope.set_device(device)

        @staticmethod
        def current_device() -> int:
            return torch.dope.current_device()

        @staticmethod
        def get_device_properties(device=None):
            return torch.dope.get_device_properties(device)

    class DopeInterface(DeviceInterface):
        device = torch.dope.device
        Event = torch.dope.Event
        Stream = torch.dope.Stream
        Worker = DopeWorker

        @staticmethod
        def current_device() -> int:
            return torch.dope.current_device()

        @staticmethod
        def set_device(device) -> None:
            torch.dope.set_device(device)

        @staticmethod
        def maybe_exchange_device(device: int) -> int:
            return torch.dope._maybe_exchange_device(device)

        @staticmethod
        def exchange_device(device: int) -> int:
            return torch.dope._exchange_device(device)

        @staticmethod
        def device_count() -> int:
            return torch.dope.device_count()

        @staticmethod
        def is_available() -> bool:
            return torch.dope.is_available()

        @staticmethod
        def stream(stream):
            return torch.dope.stream(stream)

        @staticmethod
        def current_stream():
            return torch.dope.current_stream()

        @staticmethod
        def set_stream(stream) -> None:
            torch.dope.set_stream(stream)

        @staticmethod
        def _set_stream_by_id(stream_id: int, device_index: int, device_type: int) -> None:
            return None

        @staticmethod
        def get_raw_stream(device_idx: int) -> int:
            """恒 0：设备只有一条同步的流，发射返回时设备已经做完（同 `CpuInterface`）。"""
            return 0

        @staticmethod
        def synchronize(device=None) -> None:
            torch.dope.synchronize(device)

        @staticmethod
        def get_compute_capability(device=None) -> str:
            """Inductor 把它原样放进 `GPUTarget(设备类型, arch, warp 宽)`，所以这里给的就是后端要的 arch。

            取芯片名这个常量，**不问设备层**：代码生成（含编译子进程）时设备层未必开着。
            """
            return ARCH

        @staticmethod
        def is_bf16_supported(including_emulation: bool = False) -> bool:
            """真，且不问设备层：bf16 是这颗芯片的事实，不随设备开没开变。"""
            return True

        @staticmethod
        def memory_allocated(device=None) -> int:
            return torch.accelerator.memory_allocated(device)

        @staticmethod
        def is_triton_capable(device=None) -> bool:
            return True

        @classmethod
        def raise_if_triton_unavailable(cls, device=None) -> None:
            return None

    return DopeInterface


# ───────────────────────── 二、生成的包装里设备相关的几句 ─────────────────────────


def _make_device_op_overrides():
    from torch._inductor.codegen.common import DeviceOpOverrides

    unsupported = (
        "dope 没有 C++ 包装（AOTInductor 不在本期范围里）：要用先实现 DopeDeviceOpOverrides 的 cpp_* 一族"
    )

    class DopeDeviceOpOverrides(DeviceOpOverrides):
        def import_get_raw_stream_as(self, name: str) -> str:
            # 同 CpuDeviceOpOverrides：单流、同步，句柄恒 0
            return "def get_raw_stream(_):\n    return 0\n"

        def set_device(self, device_idx: int) -> str:
            return f"torch.dope.set_device({device_idx})"

        def synchronize(self) -> str:
            return "torch.dope.synchronize()"

        def device_guard(self, device_idx: int) -> str:
            return f"torch.dope.device({device_idx})"

        def current_stream(self) -> str:
            return "torch.dope.current_stream()"

        def cpp_device_guard(self) -> str:
            raise NotImplementedError(unsupported)

        def cpp_aoti_device_guard(self) -> str:
            raise NotImplementedError(unsupported)

        def cpp_stream_guard(self) -> str:
            raise NotImplementedError(unsupported)

        def cpp_aoti_stream_guard(self) -> str:
            raise NotImplementedError(unsupported)

        def cpp_getStreamFromExternal(self) -> str:
            raise NotImplementedError(unsupported)

        def kernel_header(self) -> str:
            raise NotImplementedError(unsupported)

        def kernel_driver(self) -> str:
            raise NotImplementedError(unsupported)

        def cpp_stream_type(self) -> str:
            raise NotImplementedError(unsupported)

        def aoti_get_stream(self) -> str:
            raise NotImplementedError(unsupported)

        def cpp_kernel_type(self) -> str:
            raise NotImplementedError(unsupported)

        def cpp_device_ptr(self) -> str:
            raise NotImplementedError(unsupported)

    return DopeDeviceOpOverrides


# ───────────────────────── 三、调度：只改能力面 ─────────────────────────


def _make_scheduling():
    """`TritonScheduling` 的子类，**只**换 `backend_features`。

    调度本身不自己写：Inductor 的融合判据、内存规划、循环序优化是多年工程，照用。
    """
    from torch._inductor.codegen.common import BackendFeature
    from torch._inductor.codegen.triton import TritonScheduling
    from torch.utils._ordered_set import OrderedSet

    known = {feature.name for feature in BackendFeature}
    unknown = sorted({*BACKEND_FEATURES_ON, *BACKEND_FEATURES_OFF} - known)
    if unknown:
        raise UpstreamShapeChanged(
            f"`BackendFeature` 里没有这几项：{unknown}（上游改了能力的名字）。"
            "逐项核对新的能力表、决定开不开，别让新能力默认开着"
        )
    missing = sorted(known - {*BACKEND_FEATURES_ON, *BACKEND_FEATURES_OFF})
    if missing:
        raise UpstreamShapeChanged(
            f"`BackendFeature` 多了这几项、本模块没表态：{missing}。"
            "新能力要显式写进 BACKEND_FEATURES_ON 或 OFF（配夹具），不默认开着"
        )

    class DopeScheduling(TritonScheduling):
        backend_features = OrderedSet([getattr(BackendFeature, name) for name in BACKEND_FEATURES_ON])

    return DopeScheduling


# ───────────────────────── 四、两处本地补丁 ─────────────────────────


def patch_gpu_types() -> None:
    """`torch._inductor.utils.GPU_TYPES` 里加上 `dope`。

    上游是模块级的列表字面量 `["cuda", "mps", "xpu", "mtia"]`，没有登记口。`is_gpu()` 读它，
    Inductor 里三十多处调用点据此决定「要不要按 GPU 走」：调度器的 `create_backend`
    （不认成 GPU 就拿不到 Triton 这条路）、索引归一与循环重排、设备守卫、缺 Triton 时报什么错。
    **原地改**（不换对象）：别处 `from .utils import GPU_TYPES` 拿到的是同一个列表。
    """
    from torch._inductor import utils as inductor_utils

    types = getattr(inductor_utils, "GPU_TYPES", None)
    if not isinstance(types, list):
        raise UpstreamShapeChanged(
            f"`torch._inductor.utils.GPU_TYPES` 不再是列表（是 {type(types).__name__}）："
            "原地追加就不管用了，要照上游新的形状重写这个补丁"
        )
    if not set(UPSTREAM_GPU_TYPES) <= set(types):
        raise UpstreamShapeChanged(
            f"`GPU_TYPES` 的内容变了（现在是 {types}，本补丁按 {list(UPSTREAM_GPU_TYPES)} 写的）："
            "先核对 `is_gpu()` 的调用点有没有跟着变，再改这里"
        )
    if DEVICE not in types:
        inductor_utils.GPU_TYPES.append(DEVICE)
    inductor_utils.get_gpu_type.cache_clear()


def patch_has_triton() -> None:
    """让 `torch.utils._triton.has_triton()` 认 dope。

    上游那个函数里 `triton_supported_devices` 是写死的四个键，没有登记口；为假时
    `Scheduler.create_backend` 对 GPU 类设备直接抛 `TritonMissing`。这里包一层：装了 triton 包、
    并且 dope 设备可用，就为真；其余情形原样问上游。
    """
    import torch.utils._triton as torch_triton

    original = torch_triton.has_triton
    if getattr(original, "_dope_patched", False):
        return
    if not _mentions(original, "triton_supported_devices"):
        raise UpstreamShapeChanged(
            "`torch.utils._triton.has_triton()` 里找不到 `triton_supported_devices`："
            "上游改了写法，先看它现在怎么判设备，再改这个补丁"
        )

    def has_triton() -> bool:
        if torch_triton.has_triton_package() and getattr(torch, DEVICE, None) is not None:
            if torch.dope.is_available():
                return True
        return original()

    has_triton._dope_patched = True  # type: ignore[attr-defined]
    has_triton.__doc__ = original.__doc__
    torch_triton.has_triton = has_triton
    # 已经 `from torch.utils._triton import has_triton` 的模块要逐个换掉（按模块里的对象是不是原来那个认）
    import torch._inductor.scheduler as scheduler

    for module in (scheduler,):
        if getattr(module, "has_triton", None) is original:
            module.has_triton = has_triton


def _mentions(function, name: str) -> bool:
    """函数体里出现过这个名字吗。

    看字节码而不是源码：轮子里只有 `.pyc` 时 `inspect.getsource` 取不到，而这道核对不能因此放空。
    局部变量在 `co_varnames`，全局与属性在 `co_names`，字面量在 `co_consts`。
    上游给 `has_triton` 套了 `functools.cache`，所以先解到被包的那个函数；
    要找的名字被里层的闭包用到时在 `co_cellvars` 而不是 `co_varnames`，嵌套的函数体另有自己的代码对象，
    所以一层层找下去。
    """
    function = getattr(function, "__wrapped__", function)
    code = getattr(function, "__code__", None)
    if code is None:
        return False
    pending = [code]
    while pending:
        current = pending.pop()
        pool = {
            *current.co_varnames,
            *current.co_names,
            *current.co_cellvars,
            *current.co_freevars,
            *(c for c in current.co_consts if isinstance(c, str)),
        }
        if name in pool:
            return True
        pending.extend(c for c in current.co_consts if hasattr(c, "co_consts"))
    return False


# ───────────────────────── 五、装 ─────────────────────────


def install(*, blocks: bool = True) -> None:
    """把 dope 登记给 Dynamo 与 Inductor（幂等，可以从多个线程调）。

    `blocks=False` 只登记、不换块大小，用上游按 GPU 定的那一套——**只给「换块之前是什么样」的
    对照测量用**（收拒扫描的 `--upstream-blocks`），产品路径不要这么调：作业数会被放大一个数量级。

    要求 ``torch.dope`` 已经注册（``torch_dope.register()``）；没注册抛 ``RuntimeError``。
    不开设备：登记只读属性，设备层由打开者开。
    """
    global _installed
    with _lock:
        if _installed:
            return
        if getattr(torch, DEVICE, None) is None:
            raise RuntimeError(f"torch.{DEVICE} 还没有：先 torch_dope.register() 再装 Inductor 的登记")
        from torch._dynamo.device_interface import register_interface_for_device
        from torch._inductor.codegen.common import (
            _initialize_device_op_overrides,
            init_backend_registration,
            register_backend_for_device,
            register_device_op_overrides,
        )
        from torch._inductor.codegen.wrapper import PythonWrapperCodegen

        interface = _make_interface()
        register_interface_for_device(DEVICE, interface)
        for index in range(torch.dope.device_count()):
            register_interface_for_device(f"{DEVICE}:{index}", interface)

        patch_gpu_types()
        patch_has_triton()

        init_backend_registration()  # 先让上游把树内设备登记完（它是 functools.cache，只跑一次）
        _initialize_device_op_overrides()
        register_device_op_overrides(DEVICE, _make_device_op_overrides()())
        # cpp wrapper 与 fx wrapper 不给：AOTInductor 与 fx 后端不在本期范围，用到会是明确的 None
        register_backend_for_device(DEVICE, _make_scheduling(), PythonWrapperCodegen)
        if blocks:
            apply_device_blocks()  # 按设备定的块：不换的话作业数会被放大一个数量级
        _installed = True


def installed() -> bool:
    """装过没有。"""
    return _installed


# ───────────────────────── 六、按设备定的块大小 ─────────────────────────


class BlockBudgetMismatch(RuntimeError):
    """块预算与 `TRITON_MAX_BLOCK` 不同步（不变量 I1）。

    Inductor 在**生成代码时**按 `TRITON_MAX_BLOCK[前缀]` 判断这一维的 mask 能不能省
    （`codegen/triton.py` 的 `max_block()` 与 `_has_constant_mask()`）：`numel` 是它的整数倍时就不发
    mask，因为任何合法的块都整除它。块比它大的话，生成的 kernel 会**不带 mask 地读到缓冲之外**——
    调研时实测过，被设备层的守卫拦下（`out_of_bounds`）。所以两者必须一起改，错开就停下。
    """


def _pow2_at_most(value: int, cap: int) -> int:
    """不超过 `min(value, cap)` 的最大的 2 的幂（至少 1）。"""
    limit = max(min(value, cap), 1)
    block = 1
    while block * 2 <= limit:
        block *= 2
    return block


def _descending_halves(block: int, floor: int = 1) -> list[int]:
    """从 `block` 对半降到 `floor`：被编译链拒了就试下一档（不变量 I4）。"""
    given = []
    while block >= max(floor, 1):
        given.append(block)
        block //= 2
    return given or [1]


def block_configs(kind: str, size_hints: dict, **meta) -> list[dict]:
    """这一类 kernel 该用哪些块（从大到小，第一个是想要的那个）。

    `kind` 是 `"pointwise"`、`"reduction"` 或 `"persistent_reduction"`；`size_hints` 是 Inductor 给的
    各维元素数（键 `x`、`y`、`z`、`r0_`）。返回的每一项是 `{"XBLOCK": …}` 这样的字典，
    满足不变量 I3：每个块是 2 的幂、乘起来不超预算、二维时行数不超上限。

    为什么要自带：Inductor 的块按 GPU 的 SM 数与 warp 定（一维逐元素封顶 1024，归约对内层给
    `XBLOCK=1`），那是「几千个 SM 一起跑」的算法；我们是一个 program 一次作业、两颗核串行，
    块越大作业越少。
    """
    if kind == "pointwise":
        return _pointwise_configs(size_hints)
    if kind in ("reduction", "persistent_reduction"):
        return _reduction_configs(size_hints, persistent=kind == "persistent_reduction")
    raise ValueError(f"不认识的 kernel 类别 {kind!r}：只有 pointwise、reduction、persistent_reduction")


def _pointwise_configs(size_hints: dict) -> list[dict]:
    """逐元素：一维就把块顶到预算；二维、三维按「行数封顶、其余填满预算」分。"""
    axes = [key for key in ("z", "y", "x") if key in size_hints]
    if not axes or axes[-1] != "x":
        return []
    if axes == ["x"]:
        head = _pow2_at_most(size_hints["x"], TILE_MAX_ELEMENTS)
        return [{"XBLOCK": block} for block in _descending_halves(head)]
    # 多维：前导维（行）先封顶在 docc 的行数上限，最内维吃掉剩下的预算
    config: dict = {}
    budget = TILE_MAX_ELEMENTS
    for key in axes[:-1]:
        rows = _pow2_at_most(size_hints[key], min(MASKED_BLOCK_MAX_ROWS, budget))
        config[f"{key.upper()}BLOCK"] = rows
        budget = max(budget // rows, 1)
    inner = _pow2_at_most(size_hints["x"], budget)
    return [dict(config, XBLOCK=block) for block in _descending_halves(inner)]


def _reduction_configs(size_hints: dict, *, persistent: bool) -> list[dict]:
    """归约：被归约的那一维（`r0_`）先占住，剩下的预算用来一次多取几行。

    Inductor 缺省给 `XBLOCK=1`（一行一个 program）。对我们那就是一行一次作业：q 的 RMSNorm
    （32 行 × 128）要 32 个作业，而一个 program 做得完。
    """
    if "r0_" not in size_hints or "x" not in size_hints:
        return []
    r0_block = _pow2_at_most(size_hints["r0_"], TILE_MAX_ELEMENTS)
    rows_budget = max(TILE_MAX_ELEMENTS // r0_block, 1)
    rows = _pow2_at_most(size_hints["x"], min(rows_budget, MASKED_BLOCK_MAX_ROWS))
    given = []
    for block in _descending_halves(rows):
        config = {"XBLOCK": block}
        if not persistent:  # persistent 的 R0 是整条归约，由 Inductor 自己按 r0_numel 定
            config["R0_BLOCK"] = r0_block
        given.append(config)
    return given


def check_block_budget_matches_mask_constant() -> None:
    """不变量 I1：`TRITON_MAX_BLOCK` 不小于我们给的块。错开就抛 `BlockBudgetMismatch`。"""
    from torch._inductor.runtime.hints import TRITON_MAX_BLOCK

    wanted = {"X": TILE_MAX_ELEMENTS, "Y": MASKED_BLOCK_MAX_ROWS}
    for prefix, block in wanted.items():
        current = TRITON_MAX_BLOCK.get(prefix)
        if current is None or current < block:
            raise BlockBudgetMismatch(
                f"TRITON_MAX_BLOCK[{prefix!r}] 是 {current}，小于按设备给的块 {block}："
                "生成的 kernel 会判定「不用发 mask」而读到缓冲之外（调研时被设备层守卫拦下）。"
                "块预算与这个常量必须一起改"
            )


def compile_with_fallback(autotuner_class, autotuner):
    """不变量 I4：候选从大到小编，链拒了就试下一档，编得出来的都留下。

    上游的 `_precompile_worker` 只容忍 `OutOfResources` 一类，我们的编译链拒收是别的异常
    （`triton_dope.errors.AssemblyError`），一拒整个 kernel 就没了。块一大，窗口的形状会变
    （跨行之后每行只写十几个字节，docc 要求写 DDR 的每行是 32 B 的整倍数），这时候降一档就编得过——
    实测 silu×mul 在 8192 上被 docc 拒、在上游那档 256 上收：没有这条，放大块等于把本来收得下的 kernel 拒掉。

    **只在第一个编得出来的配置处停**：再往下都是更小的块、只会更慢，编它们白费冷编时间。
    """
    results = []
    first_error = None
    for config in autotuner.configs or []:
        try:
            results.append(autotuner_class._precompile_config(autotuner, config))
            break
        except Exception as error:  # noqa: BLE001  降档要能兜住编译链的各种拒收
            if first_error is None:
                first_error = error
            continue
    if not results and first_error is not None:
        raise first_error
    return results


FACTORIES = ("pointwise", "reduction", "persistent_reduction")


def apply_device_blocks() -> dict:
    """换上按设备定的块（不还原；`install()` 用这条）。返回换掉之前的那几个工厂，供还原。

    包的是 `triton_heuristics` 的三个工厂加 `TRITON_MAX_BLOCK`：上游没有按设备给 autotune 配置的
    登记口（`get_caching_autotuner_plugins` 的名单写死在函数体里），只能这么接。幂等。
    """
    from torch._inductor.runtime import triton_heuristics as th
    from torch._inductor.runtime.hints import TRITON_MAX_BLOCK

    saved = {name: getattr(th, name) for name in FACTORIES}
    # I1：先把常量抬上去，再换工厂——codegen 判断 mask 用的是常量，顺序反了就有一瞬间不同步
    TRITON_MAX_BLOCK["X"] = max(TRITON_MAX_BLOCK.get("X", 0), TILE_MAX_ELEMENTS)
    TRITON_MAX_BLOCK["Y"] = max(TRITON_MAX_BLOCK.get("Y", 0), MASKED_BLOCK_MAX_ROWS)
    check_block_budget_matches_mask_constant()
    for name, factory in saved.items():
        if getattr(factory, "_dope_wrapped", None) is None:
            setattr(th, name, _wrap_factory(th, name, factory))
    _patch_precompile(th)
    return saved


def _patch_precompile(module) -> None:
    """不变量 I4 接进真的编译路径：dope 的 kernel 编不过就降一档，别的设备原样走上游。"""
    autotuner = module.CachingAutotuner
    original = autotuner._precompile_worker
    if getattr(original, "_dope_fallback", False):
        return

    def _precompile_worker(self):
        if getattr(self.device_props, "type", None) != DEVICE or self.compile_results or not self.configs:
            return original(self)
        self.compile_results = compile_with_fallback(autotuner, self)
        self.configs = None

    _precompile_worker._dope_fallback = True  # type: ignore[attr-defined]
    autotuner._precompile_worker = _precompile_worker


@contextlib.contextmanager
def device_blocks():
    """同 :func:`apply_device_blocks`，退出时还原（测试用）。"""
    from torch._inductor.runtime import triton_heuristics as th
    from torch._inductor.runtime.hints import TRITON_MAX_BLOCK

    saved_constants = {key: TRITON_MAX_BLOCK.get(key) for key in ("X", "Y")}
    saved_factories = apply_device_blocks()
    try:
        yield saved_factories
    finally:
        for name, factory in saved_factories.items():
            setattr(th, name, factory)
        for key, value in saved_constants.items():
            if value is None:
                TRITON_MAX_BLOCK.pop(key, None)
            else:
                TRITON_MAX_BLOCK[key] = value


def _wrap_factory(module, kind: str, original):
    """包一个 heuristics 工厂：dope 设备换成按设备的配置，别的设备原样交给上游。"""

    def factory(size_hints, *args, **kwargs):
        triton_meta = kwargs.get("triton_meta") or (args[0] if args else None)
        device = getattr(triton_meta, "get", lambda _k: None)("device") if triton_meta else None
        if getattr(device, "type", None) == DEVICE and not kwargs.get("return_configs"):
            configs = block_configs(kind, dict(size_hints))
            if configs:
                return _cached_autotune(module, kind, size_hints, configs, triton_meta, kwargs)
        return original(size_hints, *args, **kwargs)

    factory._dope_wrapped = original  # type: ignore[attr-defined]
    return factory


def _cached_autotune(module, kind: str, size_hints, configs, triton_meta, kwargs):
    from triton.runtime.autotuner import Config

    heuristic = {
        "pointwise": module.HeuristicType.POINTWISE,
        "reduction": module.HeuristicType.REDUCTION,
        "persistent_reduction": module.HeuristicType.PERSISTENT_REDUCTION,
    }[kind]
    inductor_meta = dict(kwargs.get("inductor_meta") or {})
    if kind != "pointwise":
        inductor_meta["reduction_hint"] = kwargs.get("reduction_hint", False)
    return module.cached_autotune(
        None if kind == "pointwise" else size_hints,
        [Config(dict(config), num_warps=1, num_stages=1) for config in configs],
        triton_meta=triton_meta,
        inductor_meta=inductor_meta,
        heuristic_type=heuristic,
        filename=kwargs.get("filename"),
    )
