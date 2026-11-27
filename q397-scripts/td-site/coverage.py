"""覆盖账：每个 aten 重载在 dope 上的状态。

``torch.dope.coverage()`` 与 ``tools/coverage_ledger.py`` 共用。

**四状态**：``native``（设备上有内核）、``host_impl``（设计上在主机算、结果上传的原生内核）、
``controlled_fallback``（在放行名单里，经 CPU 回退）、``unsupported``（其余，带原因）。每一项还带：

- ``kind``：``native`` 与 ``host_impl`` 的种类——``mechanism``（C++ 的机制类内核）、``compute``（Python
  一侧登记的计算类内核）、
  ``composite_implicit``、``composite_explicit``（没有自己的设备内核，拆成别的算子跑；
  它的覆盖由拆出来的算子定，这里不当缺口）；
- 放行名单里的项（含部分原生的，如只管 bf16 的 ``aten::add.Tensor``，其余情形仍回退）：``group``、
  ``class``、``until``、
  ``removed_by``（由谁撤出，``pending_device_v0`` 的每一项都有）；
- ``unsupported`` 的 ``reason``：``registry.lock.json`` 里拒收的写 CT 与 U 编号；在 ``registry.toml``
  里但审计还没有结论的；
  都不在的写「没进 registry.toml」。视图类与通信类没有内核时任何模式都不回退，另标 ``never_fallback``。
- ``core``：torch 的 ``core`` 标签（官方列的核心算子）。

**怎么枚举重载**：用调度器里注册的 aten 重载（``torch._C._dispatch_get_all_op_names``；JIT 里还有只在
JIT 注册、调度器没有的，不算），不靠 PyYAML；测试拿随轮子发布的
``native_functions.yaml`` 里的每条 ``- func:`` 对账，一条不许缺。有没有内核用
``_dispatch_has_kernel_for_dispatch_key(名, "PrivateUse1")``
判（只认直接登记的，复合算子走别的键，所以另判复合）。

``summary`` 里 ``pending_device_v0`` 单列（逐项带撤出方），``pending_device_v0_by_removed_by``
按撤出方汇总，判卷与 18.E 读它。
"""

import json
import os
import re
import tempfile
from importlib import resources
from pathlib import Path

import torch

from torch_dope import _C, fallback

STATES = ("native", "host_impl", "controlled_fallback", "unsupported")
SCHEMA = 1
NO_REGISTRY = "没进 registry.toml"
NO_VERDICT = "在 registry.toml 里，准入审计还没有结论（registry.lock.json 里没有这个重载）"


def _is_view(schema) -> bool:
    """有结果与输入共享内存：返回值带非写的别名标注（同回退入口的判法，csrc/runtime/fallback.cpp）。"""
    return any(r.alias_info is not None and not r.alias_info.is_write for r in schema.returns)


def _is_core(name: str) -> bool:
    base, _, overload = name.removeprefix("aten::").partition(".")
    try:
        return torch.Tag.core in getattr(getattr(torch.ops.aten, base), overload or "default").tags
    except (AttributeError, RuntimeError):
        return False


def _has_kernel(name: str, key: str) -> bool:
    return bool(torch._C._dispatch_has_kernel_for_dispatch_key(name, key))


def _registry(data_dir: Path) -> tuple[dict[str, list[str]], set[str], set[str]]:
    """（拒收的 {重载: 原因}、审计收的重载、registry.toml 里的重载）；文件不在就是空的。"""
    rejected: dict[str, list[str]] = {}
    accepted: set[str] = set()
    lock = data_dir / "registry.lock.json"
    if lock.is_file():
        for entry in json.loads(lock.read_text(encoding="utf-8")).get("entries", []):
            if entry.get("verdict") == "accept":
                accepted.add(entry["op"])
            else:
                for reason in entry.get("reasons") or [{}]:
                    text = " ".join(str(reason[k]) for k in ("ct", "u", "ttir_op") if reason.get(k))
                    if text and text not in rejected.setdefault(entry["op"], []):
                        rejected[entry["op"]].append(text)
    candidates: set[str] = set()
    toml = data_dir / "registry.toml"
    if toml.is_file():
        candidates = set(re.findall(r'^\s*name\s*=\s*"([^"]+)"', toml.read_text(encoding="utf-8"), re.M))
    return rejected, accepted, candidates


def _unsupported_reason(name: str, rejected, accepted, candidates) -> str:
    if name in rejected:
        return "准入审计拒收：" + "；".join(rejected[name])
    if name in accepted or name in candidates:
        return NO_VERDICT if name not in accepted else "审计收了，登记门卫还没有登记它"
    return NO_REGISTRY


def ledger(*, data_dir: str | os.PathLike | None = None) -> dict:
    """进程内的覆盖账（要先 ``torch_dope.register()``：登记之后才有机制类内核）。"""
    directory = Path(data_dir) if data_dir is not None else Path(str(resources.files("torch_dope") / "data"))
    rejected, accepted, candidates = _registry(directory)
    mechanism = set(_C.registered_kernels())
    host = set(_C.host_impl_ops())
    listed = {entry.op: entry for entry in fallback.entries()}
    ops: dict[str, dict] = {}
    for name in torch._C._dispatch_get_all_op_names():
        if not name.startswith("aten::"):
            continue
        schema = torch._C._get_schema(*(name.split(".", 1) if "." in name else (name, "")))
        entry: dict = {"core": _is_core(name)}
        direct = _has_kernel(name, "PrivateUse1")
        if name in host:
            entry.update(state="host_impl", kind="mechanism")
        elif direct:
            entry.update(state="native", kind="mechanism" if name in mechanism else "compute")
        elif _has_kernel(name, "CompositeImplicitAutograd"):
            entry.update(state="native", kind="composite_implicit")
        elif _has_kernel(name, "CompositeExplicitAutograd"):
            entry.update(state="native", kind="composite_explicit")
        elif name in listed:
            entry["state"] = "controlled_fallback"
        else:
            entry["state"] = "unsupported"
            entry["reason"] = _unsupported_reason(name, rejected, accepted, candidates)
            if _is_view(schema):
                entry["never_fallback"] = "view"
        if name in listed:
            item = listed[name]
            entry.update(
                group=item.group, **{"class": item.klass}, until=item.until, removed_by=item.removed_by
            )
        ops[name] = entry
    ordered = dict(sorted(ops.items()))
    return {
        "schema": SCHEMA,
        "torch": torch.__version__.split("+")[0],
        "ops": ordered,
        "summary": _summary(ordered),
    }


def _summary(ops: dict[str, dict]) -> dict:
    def count(selected):
        total = dict.fromkeys(STATES, 0)
        for entry in selected:
            total[entry["state"]] += 1
        return total

    def kinds(selected):
        total: dict[str, int] = {}
        for entry in selected:
            if "kind" in entry:
                key = f"{entry['state']}.{entry['kind']}"
                total[key] = total.get(key, 0) + 1
        return dict(sorted(total.items()))

    by_group: dict[str, int] = {}
    pending = []
    for name, entry in ops.items():
        if "group" in entry:
            by_group[entry["group"]] = by_group.get(entry["group"], 0) + 1
        if entry.get("group") == "pending_device_v0":
            pending.append({"op": name, "removed_by": entry["removed_by"], "until": entry["until"]})
    by_remover: dict[str, int] = {}
    for item in pending:
        by_remover[item["removed_by"]] = by_remover.get(item["removed_by"], 0) + 1
    return {
        "total": len(ops),
        "by_state": count(ops.values()),
        "core_total": sum(1 for e in ops.values() if e["core"]),
        "core_by_state": count(e for e in ops.values() if e["core"]),
        "by_kind": kinds(ops.values()),
        "core_by_kind": kinds(e for e in ops.values() if e["core"]),
        "by_group": dict(sorted(by_group.items())),
        "pending_device_v0": pending,
        "pending_device_v0_by_removed_by": by_remover,
    }


def format_summary(report: dict) -> str:
    """一张汇总表：各状态的重载数（全部与 core 标签的），放行名单按组，``pending_device_v0`` 按撤出方。"""
    summary = report["summary"]
    lines = [
        f"覆盖账（torch {report['torch']}，aten 重载 {summary['total']} 个，"
        f"其中 core {summary['core_total']} 个）",
        "",
    ]
    lines.append(f"  {'状态':<22}{'全部':>8}{'core':>8}")
    for state in STATES:
        lines.append(f"  {state:<22}{summary['by_state'][state]:>8}{summary['core_by_state'][state]:>8}")
    lines += ["", "原生与主机实现按种类（composite_* 没有自己的设备内核，拆成别的算子跑）："]
    for kind, number in summary["by_kind"].items():
        lines.append(f"  {kind:<34}{number:>8}{summary['core_by_kind'].get(kind, 0):>8}")
    lines += ["", "放行名单里的重载（按组）："]
    lines += [f"  {group:<22}{count:>8}" for group, count in summary["by_group"].items()]
    lines += ["", f"pending_device_v0（等搬上设备，共 {len(summary['pending_device_v0'])} 项），按撤出方："]
    lines += [f"  {who:<22}{count:>8}" for who, count in summary["pending_device_v0_by_removed_by"].items()]
    return "\n".join(lines) + "\n"


def write(path: str | os.PathLike, report: dict) -> None:
    """把账写成 UTF-8 的 JSON：缺的上级目录建出来；先写同目录的临时文件再换名，写一半出事不留半份。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, ensure_ascii=False, indent=1, sort_keys=False) + "\n"
    handle, temporary = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            file.write(text)
        os.replace(temporary, target)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
