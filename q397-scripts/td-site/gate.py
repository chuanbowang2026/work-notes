"""登记门卫：FlagGems 之上的一层薄壳，先审、再登记、核数、包壳、计数。

FlagGems 的 ``enable()`` 一把登记不行：登记失败只 ``logging.warning``，397 条
``CompositeImplicitAutograd`` 会让上游的分解失效、autograd 丢公式。门卫自己登记，
规则如下（别处说的「规则 7」指第 7 条）：

1. 登记的是 ``registry.toml`` 与 ``registry.lock.json`` 里 ``accept`` 的（重载、dtype、版式）：
   一个重载只要有一项被收就登记，调用时按（dtype、版式）查表（包壳在 ``_wrap``）；
2. 排除 ``CompositeImplicitAutograd``：重载在该键上有内核就拒登记，除非候选表写了 ``allow_composite``；
3. 登记数核对：登记成功的重载数必须等于 ``accept`` 的重载数（不含规则 2 排除的），
   差集点名，不符抛 ``RuntimeError``；
4. 没装 Triton：计算类登记表为空，核对按 0 项；
5. lock 的 ``toolchain`` 与当前工具链不符，只让 Linux 的 CI 里「重跑审计、与入库的 lock 比对」
   那条测试转红，运行期不核；
6. ``.out`` 缺口：登记了函数式、没登记 ``.out`` 的重载列表，进覆盖账（``GateReport.out_gaps``）；
7. 不许覆盖：全部经 ``registry.register_kernel``；
8. 钩子类（``catalog.HOOK_OWNED``，现在只有 ``aten::copy_``）：审计与 lock 照常，但不登记成 aten 内核，经
   ``torch_dope._d2d`` 装成 `_copy_from` 的设备到设备分支问的钩子（``GateReport.hooks``）。

``install()`` 由 ``torch.dope._lazy_init`` 在附着之后调一次，幂等；失败之后每次再调都重抛同一个错，
不带着半截状态继续。没有 lock 或 lock 为空，登记 0 项（候选表里的算子走严格回退）。
lock 与候选表对不上是数据错，报 ``CatalogError``。

候选表的 ``inplace = "via_temp"`` 与 ``out_adapter = true`` 让门卫另登记原地版与 ``.out`` 版：
``impl`` 写的是函数式的函数，算到新缓冲再拷回。原地版要与函数式重载的参数逐个对得上
（名字与类型），``.out`` 版要恰是函数式的参数加一个 ``out``；对不上就是登记失败
（比如 ``_to_copy.out`` 没有 ``dtype``，``out`` 张量的 dtype 就是目标 dtype，通用适配做不对）。
"""

import importlib
import importlib.util
import threading
from dataclasses import dataclass

import torch

from torch_dope import _d2d, _options, _spec_memory, _wrap, catalog, registry

COMPOSITE = "CompositeImplicitAutograd"


@dataclass(frozen=True)
class GateReport:
    """一次 ``install()`` 的结果，给覆盖账与 ``torch.dope`` 用。"""

    triton_available: bool
    accepted: tuple[str, ...]  # lock 里至少有一项被收的重载
    registered: tuple[str, ...]  # 登记成功的函数式重载
    derived: tuple[str, ...]  # 另登记的原地版与 .out 版
    excluded_composite: tuple[str, ...]  # 规则 2 排除的
    out_gaps: tuple[str, ...]  # 规则 6：登记了函数式、没登记的 .out 重载
    hooks: tuple[str, ...]  # 装成钩子的（catalog.HOOK_OWNED）：审计收了，但不是 aten 内核
    skipped: str | None  # 整条跳过时写明原因（没装 Triton），否则 None


_lock = threading.Lock()
_installed: tuple[tuple, GateReport] | None = None
_failure: BaseException | None = None


def _triton_installed() -> bool:
    """装没装 Triton：只查有没有这个包，不 import 它。"""
    return importlib.util.find_spec("triton") is not None


def _active_triton_backend() -> str:
    from triton.runtime import driver

    return driver.active.get_current_target().backend


def _require_dope_driver() -> None:
    """TR10：登记计算类算子时 Triton 的活动 driver 不是 dope 的，报错点名，不静默跳过。"""
    try:
        backend = _active_triton_backend()
    except Exception as error:
        raise RuntimeError(
            "登记计算类算子要 Triton 的活动 driver 是 dope 的，现在取不到活动 driver"
            f"（装 triton-dope、设备层已开）：{type(error).__name__}: {error}"
        ) from error
    if backend != "dope":
        raise RuntimeError(
            f"登记计算类算子要 Triton 的活动 driver 是 dope 的，现在是 {backend!r}：kernel 会发到别的设备上"
        )


def resolve_impl(spec: str):
    """``模块:函数`` ⇒ 函数。

    import FlagGems 之前 ``setdefault("GEMS_VENDOR", "dope")``：只补不覆盖，只影响它的探测。
    """
    module_name, _, function_name = spec.partition(":")
    if module_name == "flag_gems" or module_name.startswith("flag_gems."):
        _options.default_flaggems_vendor()
    try:
        module = importlib.import_module(module_name)
    except Exception as error:
        raise RuntimeError(
            f"impl {spec}：模块 {module_name} 导入失败：{type(error).__name__}: {error}"
        ) from error
    function = getattr(module, function_name, None)
    if not callable(function):
        raise RuntimeError(f"impl {spec}：模块 {module_name} 里没有可调用的 {function_name}")
    return function


# ───────────────────────── 派生登记：原地版与 .out 版 ─────────────────────────


def _signature(schema, skip: tuple[str, ...] = ()) -> list[tuple[str, str]]:
    return [(arg.name, str(arg.type)) for arg in schema.arguments if arg.name not in skip]


def _out_overloads(base: str) -> list[tuple[str, object]]:
    """``aten::<base>`` 的所有 ``.out`` 重载：最后一个实参是 kwarg-only、被写的 ``Tensor out``。"""
    found = []
    for schema in torch._C._jit_get_schemas_for_operator(f"aten::{base}"):
        arguments = schema.arguments
        last = arguments[-1] if arguments else None
        if (
            last is not None
            and last.name == "out"
            and last.kwarg_only
            and str(last.type) == "Tensor"
            and last.alias_info is not None
            and last.alias_info.is_write
        ):
            found.append((catalog.join_name(base, schema.overload_name or None), schema))
    return found


def _out_partners(name: str, op) -> tuple[list[str], list[str]]:
    """函数式重载 ``name`` 的 ``.out`` 重载：（对得上的全部，能直接适配的）。

    对得上：``.out`` 的非 ``out`` 实参都在函数式里（名字与类型相同）；
    能直接适配：两边的实参恰好一样（再加一个 ``out``）。
    """
    base, _ = catalog.split_name(name)
    functional = set(_signature(op._schema))
    listed, adaptable = [], []
    for out_name, schema in _out_overloads(base):
        others = set(_signature(schema, skip=("out",)))
        if others <= functional:
            listed.append(out_name)
            if others == functional:
                adaptable.append(out_name)
    return listed, adaptable


def _inplace_partner(name: str, op) -> tuple[str, object]:
    partner_name = catalog.inplace_name(name)
    try:
        partner = _wrap.resolve_op(partner_name)
    except ValueError as error:
        raise RuntimeError(f"{name} 要 via_temp，但 torch 里没有原地版 {partner_name}") from error
    first = partner._schema.arguments[0]
    if first.alias_info is None or not first.alias_info.is_write:
        raise RuntimeError(f"{partner_name} 的第一个实参不是被写的 self，不是 {name} 的原地版")
    if _signature(partner._schema) != _signature(op._schema):
        raise RuntimeError(f"{partner_name} 的实参与 {name} 对不上，没法用函数式的 impl 经临时缓冲算")
    return partner_name, partner


def _out_partner(name: str, op) -> tuple[str, object]:
    _, adaptable = _out_partners(name, op)
    if len(adaptable) != 1:
        listed, _ = _out_partners(name, op)
        raise RuntimeError(
            f"{name} 要 out_adapter，但它没有实参恰好一样的 .out 重载（有 {listed or '无'}）："
            "通用适配做不对，要的话另写"
        )
    return adaptable[0], _wrap.resolve_op(adaptable[0])


# ───────────────────────── 安装 ─────────────────────────


def _register_candidate(candidate: catalog.Candidate, rows, lock):
    """登记一个重载（与它的派生重载）。返回 ``(状态, 派生的名字)``。

    状态是 ``registered``、``composite`` 或 ``hook``。

    该查的、该 import 的、该对的都先做完，再开始登记：登记撤不掉，别让半截登记留下来。
    """
    name = candidate.name
    op = _wrap.resolve_op(name)
    if name in catalog.HOOK_OWNED:
        impl = resolve_impl(candidate.impl)
        _d2d.install(_wrap.GatedKernel(op, candidate, rows, lock, impl))
        return "hook", []
    if torch._C._dispatch_has_kernel_for_dispatch_key(name, COMPOSITE) and not candidate.allow_composite:
        return "composite", []
    impl = resolve_impl(candidate.impl)
    state = _wrap.State()
    plan = [(name, _wrap.GatedKernel(op, candidate, rows, lock, impl, variant="function", state=state))]
    if candidate.inplace == "via_temp":
        partner_name, partner = _inplace_partner(name, op)
        plan.append(
            (
                partner_name,
                _wrap.GatedKernel(
                    partner, candidate, rows, lock, impl, variant="inplace", functional_op=op, state=state
                ),
            )
        )
    if candidate.out_adapter:
        partner_name, partner = _out_partner(name, op)
        plan.append(
            (
                partner_name,
                _wrap.GatedKernel(
                    partner, candidate, rows, lock, impl, variant="out", functional_op=op, state=state
                ),
            )
        )
    for registered_name, kernel in plan:
        registry.register_kernel(registered_name, kernel)
    return "registered", [registered_name for registered_name, _ in plan[1:]]


def _install(registry_path, lock_path) -> GateReport:
    if not _triton_installed():
        return GateReport(
            False,
            (),
            (),
            (),
            (),
            (),
            (),
            "Triton 不可用（没装 triton）：计算类登记表为空，核对按 0 项，"
            "覆盖账里标「Triton 不可用」，严格回退点名",
        )
    candidates = catalog.load_candidates(registry_path)
    lock = catalog.load_lock(lock_path)
    if lock is not None:
        catalog.check_consistency(candidates, lock)
    table = catalog.accepted_table(candidates, lock)
    accepted = tuple(sorted(table))
    if not accepted:
        return GateReport(True, (), (), (), (), (), (), None)
    _require_dope_driver()
    _spec_memory.install()  # 编译被拒的失败记在 Triton 的编译入口、按特化键，不在包壳里粗记

    by_name = {candidate.name: candidate for candidate in candidates}
    registered, derived, excluded, failures, gaps, hooks = [], [], [], [], [], []
    for name in accepted:
        try:
            status, extra = _register_candidate(by_name[name], table[name], lock)
        except Exception as error:
            failures.append((name, f"{type(error).__name__}: {error}"))
            continue
        if status == "composite":
            excluded.append(name)
            continue
        if status == "hook":
            hooks.append(name)
            continue
        registered.append(name)
        derived.extend(extra)
        listed, _ = _out_partners(name, _wrap.resolve_op(name))
        gaps.extend(out_name for out_name in listed if out_name not in extra)

    expected = [name for name in accepted if name not in excluded and name not in hooks]
    if failures or sorted(registered) != sorted(expected):
        lines = [
            f"登记数核对不符：registry.lock.json 收了 {len(accepted)} 个重载"
            f"（规则 2 排除 {len(excluded)} 个），"
            f"应登记 {len(expected)} 个，登记成功 {len(registered)} 个。缺：",
            *[f"  {name}：{reason}" for name, reason in failures],
        ]
        raise RuntimeError("\n".join(lines))
    return GateReport(
        True,
        accepted,
        tuple(sorted(registered)),
        tuple(sorted(derived)),
        tuple(sorted(excluded)),
        tuple(sorted(set(gaps))),
        tuple(sorted(hooks)),
        None,
    )


def install(registry_path=None, lock_path=None) -> GateReport:
    """门卫登记计算类算子，返回 :class:`GateReport`。幂等：第二次调返回同一份报告，不重复登记。

    不给路径就读随包的 ``registry.toml`` 与 ``registry.lock.json``；给了路径只为测试与审计的比对。
    第一次失败之后每次再调都重抛同一个错。已经装过再给别的文件是 ``RuntimeError``。
    """
    global _installed, _failure
    paths = (
        None if registry_path is None else str(registry_path),
        None if lock_path is None else str(lock_path),
    )
    with _lock:
        if _failure is not None:
            raise _failure
        if _installed is not None:
            if paths != _installed[0]:
                raise RuntimeError(
                    f"登记门卫已经用 {_installed[0]} 装过了：登记撤不掉，不能再用 {paths} 装一次"
                )
            return _installed[1]
        try:
            report = _install(registry_path, lock_path)
        except BaseException as error:
            _failure = error
            raise
        _installed = (paths, report)
        return report


def report() -> GateReport | None:
    """装过的报告；还没装（或装失败了）是 ``None``。"""
    with _lock:
        return None if _installed is None else _installed[1]
