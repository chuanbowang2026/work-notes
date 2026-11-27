"""准入审计驱动：对候选表的每一项 × dtype × 版式类，造样本、拦发射、问 admit、写 lock。

流程（每个重载、dtype、版式类）：

1. 造样本：在核心的假后端上造该 dtype 与版式的 dope 张量。版式样本：连续（一维与二维各一个形状，
   含非整块的尾）、带运行期行距的二维（``x[:, :k]`` 的视图）、零行距只读广播（0 维标量、行广播、
   列广播，每个操作数轮流做被广播的）、其它（转置，任意步长，预期拒）；
2. 调 ``impl``：实参由包壳的 ``GatedKernel.rewrite`` 造，与门卫真调用时交给 impl 的一样
   （浮点标量按模式物化；bool 原样，int8 视图在 FlagGems 的生成 wrapper 里做）；
3. 拦发射：Triton 的 ``JITFunction.run`` 换成只记录的替身（见 ``_triton_stub``），kernel、签名、constexpr、
   网格、实参版式都记下，不编译、不碰设备层的发射；
4. 一次 ``impl`` 可能发射多个 kernel，每个都问 ``triton_dope.audit.admit(kernel, signature, constexprs)``
   （只跑 ``ttir``、``stdmlir``，不再有能力表核对），**全收才算收**，被拒不打断，原因列全；
5. 零发射不能记成收（记成「没走 kernel」）；``impl`` 里调到未登记的 aten 算子（严格回退抛
   ``NotImplementedError``）记为拒，写明依赖的算子；在主机上读设备值（``.item()`` 一类）的记为拒
   （审计里设备没有真算，读到的不是真值）。

结果是 ``registry.lock.json``（schema 1）与更详细的 ``admission.json``。没装 Triton 整条跳过并点名，
不生成 lock。工具链的几项事实（Triton、triton-dope、前端 calcc-triton、FlagGems）取自命令行、
admit 报告或环境；取不到就报错点名，不编数据。

命令行：``python -m torch_dope.audit [--registry PATH] [--ops 名,名] [--out DIR]
[--check | --check-entries [--lock PATH]]``。``--check`` 整份比（条目与 toolchain 的章），
``--check-entries`` 只比条目（收拒与原因）：lock 守的合同是「条目对现装的前端成立」，
章只记「上次是哪一版审的」，章与现装不同在那种比对里只提示一句。
退出码：0 成功，1 ``--check``、``--check-entries`` 不一致，2 整条跳过，
3 做完、文件也写了，但有工具链没能判的行（记成拒）。
"""

import argparse
import contextlib
import importlib
import importlib.metadata
import importlib.util
import json
import pathlib
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import torch

from torch_dope import _wrap, catalog, gate

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_SKIPPED = 2  # 没装 Triton 等：整条审计跳过，没有生成任何文件
EXIT_TOOLCHAIN_FAULTS = 3  # 审计做完、文件也写了，但有工具链没能判的行（记成拒）：读 lock 的人要知道

SHAPE_1D = (5000,)  # 4 × 1024 + 904：非整块的尾
SHAPE_2D = (4, 1000)
STRIDED_VIEW = (8, 1000)  # 取自 (8, 1100) 的列切片
BROADCAST_BASE = (4, 1000)
BROADCAST_SHAPES = {"scalar": (), "row": (1000,), "column": (4, 1)}
HOST_READ_COUNTER = "torch.host_impl.aten::_local_scalar_dense"

TORCH_DTYPES = {
    "bf16": torch.bfloat16,
    "f32": torch.float32,
    "i8": torch.int8,
    "i16": torch.int16,
    "i32": torch.int32,
    "i64": torch.int64,
    "bool": torch.bool,
}


class AuditError(RuntimeError):
    """审计做不下去或结果不可信：样本造不出、分类对不上、AdmitReport 认不得、工具链事实缺。"""


class AuditUnavailable(AuditError):
    """环境不具备审计的条件（没装 Triton、没有 ``triton_dope.audit``、没有活动的 Triton driver）。"""


# ───────────────────────── 数据 ─────────────────────────


@dataclass(frozen=True)
class Launch:
    """拦下的一次 Triton 发射：五样东西都在（kernel、签名、constexpr、网格、实参版式）。"""

    kernel: Any  # JITFunction；只在这里原样交给 admit
    name: str
    grid: tuple
    signature: Mapping[str, str]
    constexprs: Mapping[Any, Any]
    attrs: Mapping[Any, Any]
    options: Mapping[str, Any]
    args: tuple  # 每个实参一个描述：张量有 dtype、shape、stride、ptr_mod64，标量有值


@dataclass(frozen=True)
class Sample:
    label: str
    args: tuple
    kwargs: dict
    layout: str  # 这个样本要代表的版式类


@dataclass
class ClassOutcome:
    """一类（重载、dtype、版式）的审计结论。"""

    op: str
    dtype: str
    layout: str
    verdict: str
    reasons: list
    samples: list = field(default_factory=list)
    unexpected_accept: bool = False


@dataclass
class AuditResult:
    lock: catalog.Lock
    admission: dict
    warnings: list


# ───────────────────────── AdmitReport 的读法 ─────────────────────────


def _get(item, *names):
    """按几个可能的名字取字段，对象属性与映射键都认；都没有是 ``None``。"""
    for name in names:
        value = item.get(name) if isinstance(item, Mapping) else getattr(item, name, None)
        if value is not None:
            return value
    return None


def _text(item, *names) -> str | None:
    value = _get(item, *names)
    return None if value is None else str(value)[:300]


def _many(item, *names) -> tuple[str, ...]:
    value = _get(item, *names)
    if value is None:
        return ()
    return (str(value),) if isinstance(value, str) else tuple(str(each) for each in value)


def _reason_of(item) -> catalog.Reason:
    return catalog.Reason(
        stage=_text(item, "stage") or "admit",
        code=_text(item, "code"),
        ttir_op=_text(item, "ttir_op", "op"),
        message=_text(item, "message", "reason", "detail"),
        ct=_many(item, "ct", "capability"),
        u=_many(item, "u", "upstream"),
    )


def read_report(report) -> tuple[bool, list[catalog.Reason]]:
    """``AdmitReport`` ⇒ （收不收，原因列表）。认不得的形状报错，不猜。

    收的字段认 ``admitted``（triton-dope 的 ``AdmitReport`` 就叫这个）、``accepted``（或 ``accept``、``ok``）
    与 ``verdict``（``accept``、``reject``）；原因的字段认 ``stage``、``code``、``ttir_op``（或 ``op``）、
    ``ct``（或 ``capability``）、``u``（或 ``upstream``）、``message``（或 ``reason``、``detail``）。
    拒了却没给原因的补一条：lock 里不留说不清的拒收。
    """
    accepted = _get(report, "admitted", "accepted", "accept", "ok")
    if accepted is None:
        verdict = _get(report, "verdict")
        accepted = verdict == "accept" if verdict in ("accept", "reject") else None
    if not isinstance(accepted, bool):
        raise AuditError(
            "AdmitReport 的形状不认识：既没有布尔的 admitted（或 accepted），"
            f"也没有 verdict（accept 或 reject）：{report!r}"
        )
    if accepted:
        return True, []
    reasons = [_reason_of(item) for item in (_get(report, "reasons") or [])]
    return False, reasons or [catalog.Reason("admit", message="admit 拒了，但没给原因")]


# 工具链级的失败（按类名认，torch-dope 不 import triton-dope）：``admit`` 对某个 kernel 抛它们，
# 说明工具链没能判这个 kernel（如前端 calcc-triton 吐出合同白名单里没有的 op）：真跑时这样的 kernel 会直接抛
# ``ToolchainFault``、任何模式都不回退，所以 lock 不能写成收；记成拒、写明原话、在警告里点名，不停掉整张表。
# 别的异常（``ToolchainMissing``：工具没找到、版本不符，对所有 kernel 都一样）照常往上抛。
TOOLCHAIN_FAULT_CLASSES = ("ToolchainFault", "TextFormatError")


def toolchain_fault_reason(error: BaseException) -> catalog.Reason | None:
    """``admit`` 抛的工具链级失败 ⇒ lock 里的一条原因；不是这类就是 ``None``（调用方原样往上抛）。

    原话只取稳定的部分：故障的 ``tool``、``stage``、``reason``，不带临时工作目录、用时与退出码
    （同一份源码重跑一遍，lock 要逐字节相同）。
    """
    names = {cls.__name__ for cls in type(error).__mro__}
    code = next((name for name in TOOLCHAIN_FAULT_CLASSES if name in names), None)
    if code is None:
        return None
    tool, stage, why = (getattr(error, key, None) for key in ("tool", "stage", "reason"))
    if tool and why:
        text = f"{tool}（阶段 {stage}）：{why}" if stage else f"{tool}：{why}"
    else:
        text = str(error)
    return catalog.Reason("toolchain_fault", code=code, message=text.strip().splitlines()[0][:300])


# ───────────────────────── 严格回退的垫片 ─────────────────────────

_REFUSED = re.compile(r"^\[dope:fallback_refused\] (aten::[^\s：]+)")


def refused_op(error: BaseException) -> str | None:
    """严格回退的 ``NotImplementedError``（``[dope:fallback_refused] aten::…``）里被拒的算子名。"""
    if isinstance(error, NotImplementedError):
        found = _REFUSED.match(str(error))
        return found.group(1) if found else None
    return None


@contextlib.contextmanager
def strict_dependencies():
    """审计时让 impl 里调到的未登记 aten 算子抛 ``[dope:fallback_refused]``。

    约定：严格回退抛 ``NotImplementedError``，审计据此记为拒并写明依赖的算子。

    严格回退已在 ``torch_dope.fallback``（C++ 一侧判定）：用它的 ``exclusive()``（放行名单置空，强制严格，
    连随包的 ``base`` 组也不启用——``aten::nonzero`` 这类平时默认放行的算子在这个上下文里也要被拒，审计要
    的是零容忍，不是「正常使用时够用就行」）。这个模块是 ``torch_dope`` 包底部无条件 import 的一部分
    （``_module.py`` 取它的 ``stats``），所以导不进来就是装坏了，原样抛出，不是「还没并入」这种可以垫一个
    Python CPU 回退替身绕过去的情形。
    """
    module = importlib.import_module("torch_dope.fallback")
    with module.exclusive():
        yield


# ───────────────────────── 造样本 ─────────────────────────


def _conversion_kwargs(cand: catalog.Candidate, dtype: str) -> list[dict]:
    """``_to_copy``：同 dtype 拷一次，再转到候选表里每个别的 dtype。"""
    return [{}] + [{"dtype": TORCH_DTYPES[other]} for other in cand.dtypes if other != dtype]


def _samples_of(layout: str, calls) -> list["Sample"]:
    return [Sample(label, args, kwargs, layout) for label, args, kwargs in calls]


def _cat_samples(cand: catalog.Candidate, dtype: str, layout: str) -> list["Sample"]:
    """拼接的样本。

    各输入同 dtype、形状只在拼接的那一维不同。真实的调用是旋转编码的两半（``[T, 头, 64]`` 两个沿最后一维拼）
    与拼一个宽度为 0 的输入（``[T, 头, 128]`` 加 ``[T, 头, 0]``）。
    """
    if layout == "contig":
        return _samples_of(
            layout,
            [
                ("旋转编码的两半", (([_dope(dtype, (4, 8, 64)), _dope(dtype, (4, 8, 64))], -1)), {}),
                ("加一个宽度为 0 的", (([_dope(dtype, (4, 8, 128)), _dope(dtype, (4, 8, 0))], -1)), {}),
                ("二维沿最后一维", (([_dope(dtype, (4, 1000)), _dope(dtype, (4, 1000))], 1)), {}),
                ("一维", (([_dope(dtype, SHAPE_1D), _dope(dtype, SHAPE_1D)], 0)), {}),
            ],
        )
    if layout == "strided":
        return _samples_of(
            layout,
            [
                ("带行距的两个沿最后一维", (([_dope(dtype, STRIDED_VIEW, "strided")] * 2, 1)), {}),
                ("带行距的两个沿第 0 维", (([_dope(dtype, STRIDED_VIEW, "strided")] * 2, 0)), {}),
            ],
        )
    return _samples_of(
        layout, [("other 转置（任意步长）", (([_dope(dtype, BROADCAST_BASE, "transposed")] * 2, 1)), {})]
    )


def _index_select_samples(cand: catalog.Candidate, dtype: str, layout: str) -> list["Sample"]:
    """按行取数：表是行的表（嵌入表、旋转编码的 cos/sin 缓存），下标是 int64 或 int32 的一维张量。"""

    def index(kind: torch.dtype, count: int):
        # 下标取 0，落在表内：门卫与组合取行在发射前照 torch 核下标的界，没初始化的值会被当成越界报 IndexError
        return torch.zeros((count,), dtype=kind, device="dope")

    if layout == "contig":
        calls = [
            ("int64 下标", (_dope(dtype, (4096, 128)), 0, index(torch.int64, 37)), {}),
            ("int32 下标", (_dope(dtype, (4096, 128)), 0, index(torch.int32, 37)), {}),
            ("一个下标", (_dope(dtype, (1000, 64)), 0, index(torch.int64, 1)), {}),
        ]
    elif layout == "strided":
        calls = [
            ("行连续、行距大于行宽", (_dope(dtype, STRIDED_VIEW, "strided"), 0, index(torch.int64, 5)), {})
        ]
    else:
        calls = [
            (
                "other 转置（任意步长）",
                (_dope(dtype, (4096, 128), "transposed"), 0, index(torch.int64, 5)),
                {},
            )
        ]
    return _samples_of(layout, calls)


def _index_samples(cand: catalog.Candidate, dtype: str, layout: str) -> list["Sample"]:
    """``x[下标]``：恰一个一维下标（int64 与 int32）。

    一维的表逐个取元素（位置是 int64、token 号是 int32，[T] 取 logits 所在的那几个）；二维的表按行取
    （``hidden_states[logits_indices]``：[T, 隐藏]）。8 字节的元素只有一维的表收（行 kernel 不收 int64 的
    指针，impl 把二维的 int64 表交给通用 kernel，审计照实记拒）。
    """

    def index(kind: torch.dtype, count: int):
        # 下标取 0，落在表内：门卫与组合取行在发射前照 torch 核下标的界，没初始化的值会被当成越界报 IndexError
        return torch.zeros((count,), dtype=kind, device="dope")

    calls = []
    if layout == "contig":
        if dtype in ("f32", "i32", "i64"):
            calls += [
                ("一维的表，int64 下标", (_dope(dtype, (517,)), [index(torch.int64, 3)]), {}),
                ("一维的表，int32 下标、跨两块", (_dope(dtype, (517,)), [index(torch.int32, 37)]), {}),
            ]
        if dtype != "i64":
            calls += [
                ("按行取，int64 下标", (_dope(dtype, (37, 4096)), [index(torch.int64, 5)]), {}),
                ("按行取，int32 下标", (_dope(dtype, (37, 4096)), [index(torch.int32, 5)]), {}),
            ]
    elif layout == "strided":
        calls = [
            (
                "行连续、行距大于行宽",
                (_view(dtype, 8 * 1024, (8, 1000), (1024, 1)), [index(torch.int64, 5)]),
                {},
            )
        ]
    else:
        calls = [
            ("other 转置（任意步长）", (_dope(dtype, (128, 64), "transposed"), [index(torch.int64, 5)]), {})
        ]
    return _samples_of(layout, calls)


def _gather_samples(cand: catalog.Candidate, dtype: str, layout: str) -> list["Sample"]:
    """沿最后一维、每行一个下标：采样尾部的 [行, 块数]（151936 的词表按 1024 分 149 块）、[行, 1] 的下标。"""

    def index(kind: torch.dtype, rows: int):
        # 下标取 0，落在行内：门卫在发射前照 torch 核下标的界，没初始化的值会被当成越界报错
        return torch.zeros((rows, 1), dtype=kind, device="dope")

    if layout == "contig":
        calls = [
            ("采样尾部 [3, 149]，int64 下标", (_dope(dtype, (3, 149)), -1, index(torch.int64, 3)), {}),
            ("[37, 300]，int32 下标、跨几块", (_dope(dtype, (37, 300)), -1, index(torch.int32, 37)), {}),
        ]
    elif layout == "strided":
        calls = [("各行隔着行距", (_view(dtype, 8 * 400, (8, 300), (400, 1)), 1, index(torch.int64, 8)), {})]
    else:
        calls = [
            ("other 转置（任意步长）", (_dope(dtype, (64, 8), "transposed"), -1, index(torch.int64, 64)), {})
        ]
    return _samples_of(layout, calls)


def _arange_samples(cand: catalog.Candidate, dtype: str, layout: str) -> list["Sample"]:
    """造序号：函数式 ``arange`` 交来的空结果（没有元素、没有存储），整数的界与步长。

    每步的请求序号（``num_reqs + 1``）、加步长与负数的；任意步长的探针拿一个已有元素的转置视图（impl 点名
    拒收，门卫的实参约定本来就拒它）。
    """

    def empty():
        return torch.empty((0,), dtype=TORCH_DTYPES[dtype], device="dope")

    if layout == "contig":
        calls = [
            ("请求序号 0..3", (0, 3, 1), {"out": empty()}),
            ("跨几块 1..41", (1, 41, 1), {"out": empty()}),
            ("负数与步长", (-5, 30, 3), {"out": empty()}),
        ]
    else:
        calls = [("other 转置（任意步长）", (0, 16, 1), {"out": _dope(dtype, (4, 4), "transposed")})]
    return _samples_of(layout, calls)


def _argmax_samples(cand: catalog.Candidate, dtype: str, layout: str) -> list["Sample"]:
    """沿最后一维取最大值的下标：采样尾部的 [行, 149]（行的起址不对齐，保留维度）、对齐的长行、一维。"""
    if layout == "contig":
        calls = [
            ("采样尾部 [3, 149]，保留维度", (_dope(dtype, (3, 149)), -1, True), {}),
            ("[64, 149]", (_dope(dtype, (64, 149)), 1, False), {}),
            ("对齐的行 [2, 1024]", (_dope(dtype, (2, 1024)), -1, False), {}),
        ]
    else:
        calls = [("other 转置（任意步长）", (_dope(dtype, (149, 4), "transposed"), -1, False), {})]
    return _samples_of(layout, calls)


INT_SCALAR_DTYPES = ("i32", "i64")


def _int_scalar_samples(cand: catalog.Candidate, dtype: str, layout: str) -> list["Sample"]:
    """整型张量减 Python 整数（起草的 ``sample_pos[:n] - 1``、验证的 ``cu_num_logits[a:b] - lo``）。

    张量只有一个，标量是 Python 整数；连续的几个、几十个元素。别的版式（带行距、零行距广播、转置）是同一种调用
    落在非连续的张量上。
    """
    contig = lambda shape: _dope(dtype, shape)  # noqa: E731
    if layout == "contig":
        calls = [
            ("[14] 减 1", (contig((14,)), 1), {}),
            ("[3] 减 0", (contig((3,)), 0), {}),
            ("[4, 100] 减 7", (contig((4, 100)), 7), {}),
        ]
    elif layout == "strided":
        calls = [("带行距的 [4, 100] 减 1", (_view(dtype, 4 * 200, (4, 100), (200, 1)), 1), {})]
    elif layout == "broadcast":
        calls = [("零行距广播的 [4, 100] 减 1", (_view(dtype, 100, (4, 100), (0, 1)), 1), {})]
    else:
        calls = [("other 转置（任意步长）", (_dope(dtype, (100, 4), "transposed"), 1), {})]
    return _samples_of(layout, calls)


def _mean_samples(cand: catalog.Candidate, dtype: str, layout: str) -> list["Sample"]:
    """沿最后一维求平均：归一化里的方差（``keepdim=True``）、``[T, 隐藏]`` 与 ``[T, 头, 头宽]``。"""
    if layout == "contig":
        calls = [
            ("二维，保留维度", (_dope(dtype, (4, 1000)), [-1], True), {}),
            ("三维，保留维度", (_dope(dtype, (4, 8, 128)), [-1], True), {}),
            ("一维，不保留维度", (_dope(dtype, SHAPE_1D), [-1], False), {}),
        ]
    else:
        calls = [("other 转置（任意步长）", (_dope(dtype, BROADCAST_BASE, "transposed"), [-1], True), {})]
    return _samples_of(layout, calls)


FLOAT_DTYPES = ("bf16", "f32")


def _copy_sources(cand: catalog.Candidate, dtype: str) -> tuple[str, ...]:
    """拷贝的源 dtype：目标是浮点，源取候选表里声明的浮点（互转）；目标是整型，源只能同 dtype。"""
    if dtype in FLOAT_DTYPES:
        return tuple(d for d in cand.dtypes if d in FLOAT_DTYPES)
    return (dtype,)


def _view(dtype: str, total: int, shape: tuple, strides: tuple) -> torch.Tensor:
    """设备上一块 total 个元素的存储，按给定的形状与行距取视图。"""
    return torch.empty((total,), dtype=TORCH_DTYPES[dtype], device="dope").as_strided(shape, strides)


def _copy_samples(cand: catalog.Candidate, dtype: str, layout: str) -> list["Sample"]:
    """设备到设备的拷贝（`_copy_from` 的钩子）：审计里的 dtype 是目标的，源取 `_copy_sources`。

    真实的调用是 RMSNorm 的上转与下转（`[T, 隐藏]`、`[T, 头, 头宽]` 的 bf16 与 f32 互转）、写 KV 缓存的带行距
    目标（`[8, 1, 128]`，行距 `(256, 2048, 1)`）、同 dtype 的连续整块拷贝；零行距的源是 expand 出来的视图拷进
    同形的目标（起草器把一行位置铺成几行）；任意步长是预填充写 KV 的置换视图（`[8, T, 128]`，源的行距
    `(128, 1024, 1)` 或 `(128, 6144, 1)`、目标 `(256, 2048, 1)`）与一般的转置。
    """
    calls = []
    for source in _copy_sources(cand, dtype):
        tag = f"{source}→{dtype}"
        if layout == "contig":
            for shape in ((1, 64), (3, 32, 128), (4, 1000), SHAPE_1D):
                calls.append((f"contig {tag} {shape}", (_dope(dtype, shape), _dope(source, shape)), {}))
        elif layout == "strided":
            calls.append(
                (
                    f"带行距的目标 {tag}",
                    (_dope(dtype, STRIDED_VIEW, "strided"), _dope(source, STRIDED_VIEW)),
                    {},
                )
            )
            calls.append(
                (
                    f"带行距的源 {tag}",
                    (_dope(dtype, STRIDED_VIEW), _dope(source, STRIDED_VIEW, "strided")),
                    {},
                )
            )
            calls.append(
                (
                    f"两边都带行距 {tag}",
                    (_dope(dtype, STRIDED_VIEW, "strided"), _dope(source, STRIDED_VIEW, "strided")),
                    {},
                )
            )
        elif layout == "broadcast":
            calls.append(
                (
                    f"零行距的源（行广播）{tag}",
                    (_dope(dtype, (4, 1000)), _view(source, 1000, (4, 1000), (0, 1))),
                    {},
                )
            )
            calls.append(
                (
                    f"零行距的源（位置广播到两行）{tag}",
                    (_dope(dtype, (2, 16)), _view(source, 16, (2, 16), (0, 1))),
                    {},
                )
            )
        else:
            cache = _view(dtype, 7 * 256 + 15 * 2048 + 128, (8, 16, 128), (256, 2048, 1))
            calls.append(
                (
                    f"置换视图（行距 (128, 1024, 1)）写带行距的目标 {tag}",
                    (cache, _dope(source, (16, 8, 128)).permute(1, 0, 2)),
                    {},
                )
            )
            calls.append(
                (
                    f"置换视图（行距 (128, 6144, 1)）写带行距的目标 {tag}",
                    (cache, _view(source, 16 * 6144, (8, 16, 128), (128, 6144, 1))),
                    {},
                )
            )
            calls.append((f"转置的源 {tag}", (_dope(dtype, (64, 128)), _dope(source, (128, 64)).t()), {}))
            calls.append((f"转置的目标 {tag}", (_dope(dtype, (128, 64)).t(), _dope(source, (64, 128))), {}))
            calls.append(
                (
                    f"两边都转置 {tag}",
                    (_dope(dtype, (128, 64)).t(), _dope(source, (128, 64)).t()),
                    {},
                )
            )
    return _samples_of(layout, calls)


def _mm_samples(cand: catalog.Candidate, dtype: str, layout: str) -> list["Sample"]:
    """矩阵乘的样本。

    真实的调用是线性层——``self`` 是激活（连续或带行距），``mat2`` 常是权重的转置视图（``F.linear``
    没有偏置时落到 ``mm(x, weight.t())``）。任意步长的样本照这个真实形态造。每个不等于 1 的行距换成字节
    都是 64 的倍数（门卫的实参约定 ``_profiles._mm_check`` 只放行这样的调用，样本不造放行不了的）。
    样本不造需要 impl 先拷一份连续的操作数的形态（转置的 ``self``、两个行距都不是 1 的 ``mat2``）：审计里
    设备到设备的钩子是拆掉的，那一步拷贝走主机中转，严格模式拒，整个版式类就都记成拒了。这些形态的拷贝与
    ``mm`` kernel 是两件事：拷贝有自己的行（``aten::copy_``），kernel 读的是拷贝之后连续的样子。
    """
    if layout == "contig":
        calls = [
            ("decode 单行", (_dope(dtype, (1, 128)), _dope(dtype, (128, 256))), {}),
            ("小批量", (_dope(dtype, (37, 128)), _dope(dtype, (128, 64))), {}),
            ("K 不是 BLOCK_K 的倍数", (_dope(dtype, (4, 96)), _dope(dtype, (96, 32))), {}),
        ]
    elif layout == "strided":
        calls = [
            ("带行距的 self", (_view(dtype, 8 * 1024, (8, 1000), (1024, 1)), _dope(dtype, (1000, 64))), {}),
            ("带行距的 mat2", (_dope(dtype, (64, 1000)), _view(dtype, 1000 * 128, (1000, 64), (128, 1))), {}),
        ]
    else:
        calls = [
            (
                "转置的权重（F.linear 无偏置的调用）",
                (_dope(dtype, (8, 128)), _dope(dtype, (128, 64), "transposed")),
                {},
            ),
        ]
    return _samples_of(layout, calls)


# 样本规则：registry.toml 没有字段可以描述样本怎么造，所以个别算子的样本怎么造写在这里。
# dtypes：某个实参的 dtype 不随被审的 dtype；scalars：必给的标量实参取哪些值；kwargs：额外的关键字变体；
# build：整个样本都自己造（逐元素之外的算子：实参不是同形的张量，``_profiles`` 里有它们的约定）。
def _softmax_samples(cand: catalog.Candidate, dtype: str, layout: str) -> list["Sample"]:
    """沿最后一维的 softmax：注意力分数 ``[头, 查询, 键]``。

    行宽不是 64 B 整倍数的（交叉注意力的键长 77）impl 先拷进补齐的缓冲：
    那一步是拷贝（``aten::copy_`` 自己的行），
    审计里设备到设备的钩子是拆掉的，所以样本只造整倍数的，kernel 读的就是补齐之后的样子。
    """
    if layout == "contig":
        calls = [
            ("自注意力分数", (_dope(dtype, (8, 64, 256)), -1, False), {}),
            ("二维", (_dope(dtype, (37, 1024)), -1, False), {}),
        ]
    else:
        calls = [("other 转置（任意步长）", (_dope(dtype, (256, 64), "transposed"), -1, False), {})]
    return _samples_of(layout, calls)


def _addmm_samples(cand: catalog.Candidate, dtype: str, layout: str) -> list["Sample"]:
    """带偏置的线性层：``addmm(bias, x, weight.t())``，偏置是一维、沿行广播。"""
    if layout == "contig":
        calls = [("小批量", (_dope(dtype, (64,)), _dope(dtype, (37, 128)), _dope(dtype, (128, 64))), {})]
    elif layout == "strided":
        calls = [
            (
                "带行距的 x",
                (_dope(dtype, (64,)), _view(dtype, 8 * 1024, (8, 1000), (1024, 1)), _dope(dtype, (1000, 64))),
                {},
            )
        ]
    else:
        calls = [
            (
                "转置的权重（F.linear 带偏置的调用）",
                (_dope(dtype, (64,)), _dope(dtype, (8, 128)), _dope(dtype, (128, 64), "transposed")),
                {},
            )
        ]
    return _samples_of(layout, calls)


def _gelu_samples(cand: catalog.Candidate, dtype: str, layout: str) -> list["Sample"]:
    """gelu：连续的，与 GEGLU 里 chunk 出来的 gate（行距是 64 B 的整倍数，dope 版按行就地读）。"""
    if layout == "contig":
        calls = [("一维", (_dope(dtype, SHAPE_1D),), {}), ("二维", (_dope(dtype, (4, 1024)),), {})]
    elif layout == "strided":
        calls = [("GEGLU 的 gate（[T, 2n] 的后一半）", (_view(dtype, 8 * 2048, (8, 1024), (2048, 1)),), {})]
    else:
        calls = [("other 转置（任意步长）", (_dope(dtype, (1024, 64), "transposed"),), {})]
    return _samples_of(layout, calls)


def _triu_samples(cand: catalog.Candidate, dtype: str, layout: str) -> list["Sample"]:
    """上三角：CLIP 的 77 × 77 因果掩码（对角线 1），带批的、对角线 0 与负的。"""
    if layout == "contig":
        calls = [
            ("CLIP 因果掩码", (_dope(dtype, (77, 77)), 1), {}),
            ("带批", (_dope(dtype, (3, 40, 64)), 0), {}),
            ("负对角线", (_dope(dtype, (33, 20)), -2), {}),
        ]
    else:
        calls = [("other 转置（任意步长）", (_dope(dtype, (64, 32), "transposed"), 0), {})]
    return _samples_of(layout, calls)


RULES: dict[str, dict] = {
    "aten::triu": {"build": _triu_samples},
    "aten::cat": {"build": _cat_samples},
    "aten::index_select": {"build": _index_select_samples},
    "aten::index.Tensor": {"build": _index_samples},
    "aten::gather": {"build": _gather_samples},
    "aten::arange.start_out": {"build": _arange_samples},
    "aten::argmax": {"build": _argmax_samples},
    "aten::mean.dim": {"build": _mean_samples},
    "aten::copy_": {"build": _copy_samples},
    "aten::mm": {"build": _mm_samples},
    "aten::addmm": {"build": _addmm_samples},
    "aten::_softmax": {"build": _softmax_samples},
    "aten::gelu": {"build": _gelu_samples},
    "aten::sub.Tensor": {"int_scalar": True},
    "aten::where.self": {"dtypes": {"condition": "bool"}},
    "aten::pow.Tensor_Scalar": {"scalars": {"exponent": (2, 2.0)}},
    "aten::_to_copy": {"kwargs": _conversion_kwargs},
}
DEFAULT_SCALARS = (2.0,)


@dataclass
class _Slot:
    name: str
    kind: str  # tensor 或 scalar
    kwarg_only: bool
    dtype: str | None = None
    values: tuple = ()


def _slots(cand: catalog.Candidate, dtype: str) -> list[_Slot]:
    rules = RULES.get(cand.name, {})
    slots = []
    for arg in _wrap.resolve_op(cand.name)._schema.arguments:
        if arg.has_default_value():
            continue
        kind = _wrap._kind(arg)
        if kind == "tensor":
            slots.append(
                _Slot(arg.name, "tensor", arg.kwarg_only, rules.get("dtypes", {}).get(arg.name, dtype))
            )
        elif kind == "scalar":
            values = rules.get("scalars", {}).get(arg.name, DEFAULT_SCALARS)
            slots.append(_Slot(arg.name, "scalar", arg.kwarg_only, values=tuple(values)))
        else:
            raise AuditError(
                f"{cand.name} 的必给实参 {arg.name}（{arg.type}）没法造样本：样本规则（audit.RULES）里没有它"
            )
    return slots


def _dope(dtype: str, shape: tuple, kind: str = "contig") -> torch.Tensor:
    target = TORCH_DTYPES[dtype]
    if kind == "contig":
        return torch.empty(shape, dtype=target, device="dope")
    if kind == "strided":
        return torch.empty((shape[0], shape[1] + 100), dtype=target, device="dope")[:, : shape[1]]
    return torch.empty(shape[::-1], dtype=target, device="dope").t()  # transposed


def _put(slots, tensors, scalar_value, extra) -> tuple[tuple, dict]:
    args, kwargs = [], dict(extra)
    tensor_iter = iter(tensors)
    for slot in slots:
        value = next(tensor_iter) if slot.kind == "tensor" else scalar_value[slot.name]
        if slot.kwarg_only:
            kwargs[slot.name] = value
        else:
            args.append(value)
    return tuple(args), kwargs


def _variants(cand, dtype, slots):
    """（标量取值组合，额外关键字变体）的积。"""
    scalar_slots = [slot for slot in slots if slot.kind == "scalar"]
    combos: list[dict] = [{}]
    for slot in scalar_slots:
        combos = [{**combo, slot.name: value} for combo in combos for value in slot.values]
    rule = RULES.get(cand.name, {}).get("kwargs")
    extras = rule(cand, dtype) if rule else [{}]
    return [(combo, extra) for combo in combos for extra in extras]


def build_samples(cand: catalog.Candidate, dtype: str, layout: str) -> list[Sample]:
    """某一类（重载、dtype、版式）的全部样本，每个都已按这个版式类造好。"""
    build = RULES.get(cand.name, {}).get("build")
    if build is None and dtype in INT_SCALAR_DTYPES and RULES.get(cand.name, {}).get("int_scalar"):
        build = _int_scalar_samples  # 整型只收「张量减 Python 整数」：样本照它造，浮点照常
    if build is not None:
        if layout not in (*catalog.LAYOUTS, catalog.PROBE_LAYOUT):
            raise AuditError(f"不认识的版式类 {layout!r}")
        samples = build(cand, dtype, layout)
        if not samples:
            raise AuditError(f"{cand.name} {dtype} {layout}：一个样本也造不出")
        return samples
    slots = _slots(cand, dtype)
    tensor_slots = [slot for slot in slots if slot.kind == "tensor"]
    n = len(tensor_slots)
    samples: list[Sample] = []

    def add(label, tensors):
        for combo, extra in _variants(cand, dtype, slots):
            args, kwargs = _put(slots, tensors, combo, extra)
            samples.append(Sample(label, args, kwargs, layout))

    def full(shape, kind="contig", only=None):
        return [
            _dope(slot.dtype, shape, kind if only in (None, i) else "contig")
            for i, slot in enumerate(tensor_slots)
        ]

    if layout == "contig":
        for shape in (SHAPE_1D, SHAPE_2D):
            add(f"contig {shape}", full(shape))
    elif layout == "strided":
        for position in range(n):
            add(f"strided 操作数 {position}", full(STRIDED_VIEW, "strided", only=position))
    elif layout == "broadcast":
        if n < 2 and not (n == 1 and cand.scalars == "materialize"):
            raise AuditError(
                f"{cand.name} 只有 {n} 个张量操作数，造不出 broadcast 样本：候选表的 layouts 不该写它"
            )
        for position in range(n if n >= 2 else 0):
            for variant, shape in BROADCAST_SHAPES.items():
                tensors = full(BROADCAST_BASE)
                tensors[position] = _dope(tensor_slots[position].dtype, shape)
                add(f"broadcast 操作数 {position} {variant}", tensors)
        if cand.scalars == "materialize" and n >= 1:
            # 真实的调用形态：x + 1.5，C++ 把包装数以 Python 数交过来，门卫物化成 0 维张量
            for combo, extra in _variants(cand, dtype, slots):
                tensors = full(BROADCAST_BASE)
                args, kwargs = _put(slots, tensors, combo, extra)
                args = (*args[:-1], 1.5) if n >= 2 else args
                samples.append(Sample("broadcast Python 浮点标量", args, kwargs, layout))
    elif layout == catalog.PROBE_LAYOUT:
        tensors = full(BROADCAST_BASE)
        tensors[0] = _dope(tensor_slots[0].dtype, BROADCAST_BASE, "transposed")
        add("other 转置（任意步长）", tensors)
    else:
        raise AuditError(f"不认识的版式类 {layout!r}")
    if not samples:
        raise AuditError(f"{cand.name} {dtype} {layout}：一个样本也造不出")
    return samples


# ───────────────────────── 审一类 ─────────────────────────


def _host_reads() -> int:
    from dopeadapter import eager

    return eager.current().stats().get(HOST_READ_COUNTER, 0)


def _unique(reasons):
    return list(dict.fromkeys(reasons))


def _launch_record(launch: Launch, accepted: bool | None, reasons) -> dict:
    return {
        "kernel": launch.name,
        "grid": list(launch.grid),
        "signature": {str(k): str(v) for k, v in launch.signature.items()},
        "constexprs": {str(k): repr(v) for k, v in launch.constexprs.items()},
        "attrs": {str(k): repr(v) for k, v in launch.attrs.items()},
        "options": {str(k): repr(v) for k, v in launch.options.items()},
        "args": [json.loads(json.dumps(each, default=repr)) for each in launch.args],
        "admit": None
        if accepted is None
        else {"accepted": accepted, "reasons": [r.to_json() for r in reasons]},
    }


def _run_sample(kernel, sample: Sample, dtype: str, interceptor, admit):
    analysis = kernel.analyse(sample.args, sample.kwargs)
    if (analysis.dtype, analysis.layout) != (dtype, sample.layout):
        raise AuditError(
            f"样本「{sample.label}」按（{dtype}、{sample.layout}）造，门卫分出来的是"
            f"（{analysis.dtype}、{analysis.layout}，{analysis.problem}）：样本与分类对不上，先查这个"
        )
    impl_args, impl_kwargs = kernel.rewrite(analysis, sample.args, sample.kwargs)
    reads_before = _host_reads()
    dependency = impl_error = None
    with interceptor.capture() as launches, strict_dependencies():
        try:
            kernel.fn(*impl_args, **impl_kwargs)
        except NotImplementedError as error:
            dependency, impl_error = refused_op(error), error
        except Exception as error:
            impl_error = error
    reasons: list[catalog.Reason] = []
    records = []
    if dependency is not None:
        reasons.append(catalog.Reason("dependency", depends_on=(dependency,)))
        records = [_launch_record(each, None, ()) for each in launches]
    elif impl_error is not None:
        message = str(impl_error)[:300]
        reasons.append(catalog.Reason("impl", code=type(impl_error).__name__, message=message))
        records = [_launch_record(each, None, ()) for each in launches]
    elif not launches:
        reasons.append(
            catalog.Reason(
                "no_launch", message="impl 没有发射任何 kernel：没走 kernel（原生内核、设备闸门挡掉或别的路）"
            )
        )
    else:
        for each in list(launches):
            try:
                report = admit(each.kernel, each.signature, each.constexprs)
            except Exception as error:
                fault = toolchain_fault_reason(error)
                if fault is None:
                    raise
                records.append(_launch_record(each, False, [fault]))
                reasons.append(fault)
                continue
            accepted, found = read_report(report)
            records.append(_launch_record(each, accepted, found))
            reasons.extend(found)
    if _host_reads() > reads_before:
        reasons.append(
            catalog.Reason(
                "data_dependent",
                message="impl 在主机上读了设备上的值（.item() 一类）：审计里设备没有真算，读到的不是真值",
            )
        )
    record = {
        "label": sample.label,
        "verdict": "reject" if reasons else "accept",
        "launches": records,
        "error": None if impl_error is None else f"{type(impl_error).__name__}: {str(impl_error)[:300]}",
    }
    return reasons, record


def _audited_layouts(cand: catalog.Candidate) -> tuple[str, ...]:
    """这个候选要审的版式：声明的，加上任意步长的探针（声明里明写了 other 的，探针就是它自己，不重复）。"""
    if catalog.PROBE_LAYOUT in cand.layouts:
        return tuple(cand.layouts)
    return (*cand.layouts, catalog.PROBE_LAYOUT)


def audit_class(kernel, cand, dtype, layout, *, interceptor, admit) -> ClassOutcome:
    """审一类（重载、dtype、版式）：这一类的每个样本、每次发射的每个 kernel 全收才算收。

    任意步长（other）只是探针时，收了也记成拒（策略不放行这一档）；候选表里明写了 other 的，它是正经审的版式。
    """
    reasons: list[catalog.Reason] = []
    records = []
    for sample in build_samples(cand, dtype, layout):
        found, record = _run_sample(kernel, sample, dtype, interceptor, admit)
        reasons.extend(found)
        records.append(record)
    reasons = _unique(reasons)
    verdict = "reject" if reasons else "accept"
    unexpected = False
    if layout == catalog.PROBE_LAYOUT and catalog.PROBE_LAYOUT not in cand.layouts and verdict == "accept":
        unexpected = True
        verdict = "reject"
        reasons = [catalog.Reason("policy", message="审计收了 other（任意步长），门卫不放行这一档：不记成收")]
    return ClassOutcome(cand.name, dtype, layout, verdict, reasons, records, unexpected)


# ───────────────────────── 整个候选表 ─────────────────────────


# 只比条目（--check-entries）时环境里认不出的章记成这个占位：章不进断言，也不提示、不写进任何文件
UNKNOWN_STAMP = "（环境里认不出）"


def collect_toolchain(
    overrides: Mapping, reported: Mapping, detected: Mapping, *, strict: bool = True
) -> dict:
    """lock 的 toolchain 四项：命令行给的盖过 admit 报告带的，再盖过环境里探到的；都没有就报错点名。

    ``strict=False``（只比条目时）认不出的项记成 ``UNKNOWN_STAMP``，不报错：章在那种比对里不是断言的对象。
    """
    facts, missing = {}, []
    for key in catalog.TOOLCHAIN_KEYS:
        value = overrides.get(key) or reported.get(key) or detected.get(key)
        if value:
            facts[key] = str(value)
        elif strict:
            missing.append(key)
        else:
            facts[key] = UNKNOWN_STAMP
    if missing:
        raise AuditError(
            "lock 的 toolchain 里这几项取不到："
            + "、".join(missing)
            + "。用 --toolchain 键=值 给出，不编数据"
        )
    return facts


def run_audit(
    candidates, *, interceptor, admit, toolchain, resolve=None, only=None, progress=None
) -> AuditResult:
    """审候选表（或其中 ``only`` 点名的重载），返回 lock 与 admission 记录。

    ``interceptor`` 给 ``capture()`` 上下文（交出本次发射的列表）；``admit`` 是 ``triton_dope.audit.admit``；
    ``toolchain`` 是 lock 的工具链四项，或一个收「admit 报告里带的事实」、返回这四项的函数；
    ``resolve`` 把 ``模块:函数`` 变成函数（缺省是门卫的 ``resolve_impl``）；
    ``progress(已审, 总数, 这一类的 LockEntry)`` 每审完一类（重载、dtype、版式）调一次。
    结果按重载名排序，输入次序不影响输出。
    """
    resolve = resolve or gate.resolve_impl
    reported: dict[str, str] = {}

    def tracking_admit(kernel, signature, constexprs):
        """照样问 admit；报告里带的工具链事实也记下来。"""
        report = admit(kernel, signature, constexprs)
        facts = _get(report, "toolchain")
        if isinstance(facts, Mapping):
            reported.update({k: str(v) for k, v in facts.items() if k in catalog.TOOLCHAIN_KEYS and v})
        return report

    chosen = sorted(candidates, key=lambda c: c.name)
    if only:
        names = {c.name for c in chosen}
        absent = sorted(set(only) - names)
        if absent:
            raise AuditError("这些重载不在候选表里：" + "、".join(absent))
        chosen = [c for c in chosen if c.name in set(only)]
    entries, admission, warnings = [], [], []
    total = sum(len(c.dtypes) * len(_audited_layouts(c)) for c in chosen)
    for cand in chosen:
        impl = resolve(cand.impl)
        kernel = _wrap.GatedKernel(_wrap.resolve_op(cand.name), cand, {}, None, impl)
        for dtype in cand.dtypes:
            for layout in _audited_layouts(cand):
                outcome = audit_class(
                    kernel, cand, dtype, layout, interceptor=interceptor, admit=tracking_admit
                )
                entries.append(
                    catalog.LockEntry(cand.name, dtype, layout, outcome.verdict, tuple(outcome.reasons))
                )
                if progress is not None:
                    progress(len(entries), total, entries[-1])
                admission.append(
                    {
                        "op": cand.name,
                        "dtype": dtype,
                        "layout": layout,
                        "verdict": outcome.verdict,
                        "reasons": [r.to_json() for r in outcome.reasons],
                        "samples": outcome.samples,
                    }
                )
                if outcome.unexpected_accept:
                    warnings.append(f"{cand.name} {dtype}：审计收了任意步长（other），已记成拒：审计该查")
                for fault in (r for r in outcome.reasons if r.stage == "toolchain_fault"):
                    warnings.append(
                        f"{cand.name} {dtype} {layout}：工具链没能判（toolchain_fault，{fault.code}），"
                        f"记成拒：{fault.message}"
                    )
    facts = dict(toolchain(reported) if callable(toolchain) else toolchain)
    lock = catalog.Lock(catalog.LOCK_SCHEMA, facts, tuple(entries))
    catalog.parse_lock(json.dumps(lock.to_json()))  # 写出去的 lock 自己先过一遍校验
    catalog.check_consistency(chosen, lock, complete=True)
    return AuditResult(lock, {"schema": 1, "toolchain": facts, "entries": admission}, warnings)


# ───────────────────────── 环境与命令行 ─────────────────────────


def _triton_installed() -> bool:
    return importlib.util.find_spec("triton") is not None


def require_environment() -> None:
    """没装 Triton 就整条审计跳过：``AuditUnavailable``，点名缺什么。"""
    if not _triton_installed():
        raise AuditUnavailable(
            "Triton 不可用（没装 triton）：准入审计只能在 Linux x86 上跑，整条跳过，不生成 lock"
        )


def _distribution_commit(*names: str) -> str | None:
    for name in names:
        try:
            text = importlib.metadata.distribution(name).read_text("direct_url.json")
        except importlib.metadata.PackageNotFoundError:
            continue
        if text:
            commit = json.loads(text).get("vcs_info", {}).get("commit_id")
            if commit:
                return commit
    return None


def _verified_frontend_commit() -> str | None:
    """TTIR 前端的来源提交，取自 triton-dope 的 ``toolchain.verify``（核过锁、版本行、sha256）。

    先按现名 ``calcc-triton`` 核；老的 triton-dope（锁钉 C++ 的 dope-opt）不认这个名字（``ValueError``），
    再按旧名 ``dope-opt`` 核。不取二进制的 sha256：它随构建的机器变，同一份源码重编一次 lock 就“过期”；
    来源提交随源码走。
    找不到或核不过（``ToolchainMissing``）就是 ``None``：审计的 ``admit`` 在那之前就已经抛了同样的错。
    """
    try:
        from triton_dope import toolchain
        from triton_dope.errors import ToolchainMissing
    except ImportError:
        return None
    for name in ("calcc-triton", "dope-opt"):
        try:
            return toolchain.verify(tools=(name,)).commits[name]
        except ValueError:
            continue
        except ToolchainMissing:
            return None
    return None


def detect_toolchain() -> dict:
    """环境里认得出的几项。

    Triton 的版本，triton-dope 与 FlagGems 的提交（按它们的安装来源），
    前端 calcc-triton 的来源提交（triton-dope 核过的）。
    """
    found = {}
    with contextlib.suppress(importlib.metadata.PackageNotFoundError):
        found["triton"] = importlib.metadata.version("triton")
    for key, names in (
        ("triton_dope", ("triton-dope", "triton_dope")),
        ("flaggems", ("flag_gems", "flag-gems")),
    ):
        commit = _distribution_commit(*names)
        if commit:
            found[key] = commit
    if commit := _verified_frontend_commit():
        found["calcc_triton"] = commit
    return found


def _open_device() -> None:
    """注册 dope 设备、把假后端的设备层打开（脚本与夹具经核心门面开，不藏在第一次算子调用里）。"""
    import torch_dope

    torch_dope.register()
    try:
        torch.dope.init()
    except RuntimeError as error:
        if "[dope:device_not_open]" not in str(error):
            raise
        from dopeadapter import eager

        eager.open("fake")
        torch.dope.init()


def _compare(existing: catalog.Lock | None, fresh: catalog.Lock, *, stamps: bool = True) -> list[str]:
    """入库的 lock 与重审的结果不一致的地方，一条一句；``stamps=False`` 只比条目（收拒与原因），章不比。"""
    if existing is None:
        return ["入库的 registry.lock.json 不存在，没有东西可比"]
    problems = (
        [
            f"toolchain.{key}：入库 {existing.toolchain.get(key)!r}，现在 {fresh.toolchain.get(key)!r}"
            for key in catalog.TOOLCHAIN_KEYS
            if existing.toolchain.get(key) != fresh.toolchain.get(key)
        ]
        if stamps
        else []
    )
    old = {(e.op, e.dtype, e.layout): e for e in existing.entries}
    new = {(e.op, e.dtype, e.layout): e for e in fresh.entries}
    for key in sorted(set(old) | set(new)):
        if old.get(key) == new.get(key):
            continue
        was = old[key].verdict if key in old else "没有"
        now = new[key].verdict if key in new else "没有"
        if was == now:  # 结论没变、原因变了：把两边的原因都写出来，不能只写「拒、拒」
            problems.append(
                f"{' '.join(key)}：{was} 的原因不同：入库 {catalog.describe_reasons(old[key].reasons)}；"
                f"现在 {catalog.describe_reasons(new[key].reasons)}"
            )
        else:
            problems.append(f"{' '.join(key)}：入库 {was}，现在 {now}")
    return problems


def _stamp_notes(existing: catalog.Lock, fresh: catalog.Lock) -> list[str]:
    """入库的章与现装不同的几项，一项一句提示（不是不一致）：章只记「上次是哪一版审的」。

    现装认不出的（``UNKNOWN_STAMP``）不提示。条目逐项一致的话，章不同只说明可以择机换章；条目不一致才是要处理的事。
    """
    return [
        f"toolchain.{key}：入库的章 {existing.toolchain.get(key)!r}，现装 {fresh.toolchain.get(key)!r}"
        "（审计相对现装的版本可能过期；条目一致就可以择机换章）"
        for key in catalog.TOOLCHAIN_KEYS
        if fresh.toolchain.get(key) not in (None, UNKNOWN_STAMP)
        and existing.toolchain.get(key) != fresh.toolchain.get(key)
    ]


def _print_progress(done: int, total: int, entry: catalog.LockEntry) -> None:
    """长跑时在标准错误上一类一行，看得出还活着、停在哪。"""
    print(
        f"[{done}/{total}] {entry.op} {entry.dtype} {entry.layout}：{entry.verdict}",
        file=sys.stderr,
        flush=True,
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m torch_dope.audit", description=__doc__.split("\n")[0])
    parser.add_argument("--registry", help="候选表，缺省读随包的 registry.toml")
    parser.add_argument(
        "--ops",
        help="只审这几个重载，逗号分隔（写 lock 时写全：入库的 lock 里已有的加新增的）；"
        "--check 不给时重审入库 lock 里有的重载",
    )
    parser.add_argument(
        "--out", default="audit-out", help="admission.json 与 registry.lock.json 写到这个目录"
    )
    parser.add_argument("--check", action="store_true", help="重跑审计，与入库的 lock 整份比对，不写文件")
    parser.add_argument(
        "--check-entries",
        action="store_true",
        help="重跑审计，只比入库 lock 的条目（收拒与原因），不写文件：toolchain 的章不进比对、"
        "环境里认不出也不报错，章与现装不同只提示一句",
    )
    parser.add_argument("--lock", help="--check 比对的 lock，缺省读随包的")
    parser.add_argument(
        "--toolchain", action="append", default=[], metavar="键=值", help="lock 的 toolchain 项"
    )
    options = parser.parse_args(argv)
    try:
        require_environment()
    except AuditUnavailable as error:
        print(f"审计跳过：{error}", file=sys.stderr)
        return EXIT_SKIPPED
    try:
        from triton_dope import audit as triton_audit
    except ImportError as error:
        print(f"审计跳过：triton_dope.audit 不可用（要装带审计入口的 triton-dope）：{error}", file=sys.stderr)
        return EXIT_SKIPPED
    from torch_dope import _triton_stub

    overrides = dict(item.split("=", 1) for item in options.toolchain)
    candidates = catalog.load_candidates(options.registry)
    # 先注册 dope、开设备，再 import impl：FlagGems 在 import 时就探 torch.dope、要 PrivateUse1 上已有回退
    _open_device()
    from torch_dope import _d2d

    _d2d.uninstall()  # 门卫装的拷贝钩子会替样本里的设备到设备拷贝发射 kernel：审计要看的是 impl 自己
    resolved = {c.impl: gate.resolve_impl(c.impl) for c in candidates}  # 先 import 全部 impl，再装拦截
    only = [name for name in (options.ops or "").split(",") if name] or None
    checking = options.check or options.check_entries
    shipped = catalog.load_lock(options.lock) if checking else None
    if only is None and shipped is not None and shipped.entries:
        # lock 可以只审候选表的一部分（一批一批搬上设备）：比对只重审入库的 lock 里有的重载
        only = sorted({entry.op for entry in shipped.entries})
    result = run_audit(
        candidates,
        interceptor=_triton_stub.TritonStubInterceptor(),
        admit=triton_audit.admit,
        toolchain=lambda reported: collect_toolchain(
            overrides, reported, detect_toolchain(), strict=not options.check_entries
        ),
        resolve=resolved.__getitem__,
        only=only,
        progress=_print_progress,
    )
    for warning in result.warnings:
        print(f"警告：{warning}", file=sys.stderr)
    undetermined = catalog.undetermined_rows(result.lock)
    if checking:
        problems = _compare(shipped, result.lock, stamps=not options.check_entries)
        for line in problems:
            print(f"不一致：{line}", file=sys.stderr)
        if options.check_entries and shipped is not None:
            for note in _stamp_notes(shipped, result.lock):
                print(f"提示：{note}", file=sys.stderr)
        return EXIT_FAILED if problems else EXIT_OK
    out = pathlib.Path(options.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "admission.json").write_text(
        json.dumps(result.admission, ensure_ascii=False, indent=2) + "\n", "utf-8"
    )
    lock_path = out / catalog.LOCK_FILE
    lock_path.write_text(json.dumps(result.lock.to_json(), ensure_ascii=False, indent=2) + "\n", "utf-8")
    accepted = sum(e.verdict == "accept" for e in result.lock.entries)
    print(f"审了 {len(result.lock.entries)} 行，收 {accepted} 行；写到 {out}")
    if undetermined:
        print(
            f"工具链没能判 {len(undetermined)} 行（lock 里记成拒，stage 是 toolchain_fault）："
            "读 lock 的人要知道这几行不是对 kernel 的结论，工具链那一侧修好之后要重跑",
            file=sys.stderr,
        )
        return EXIT_TOOLCHAIN_FAULTS
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
