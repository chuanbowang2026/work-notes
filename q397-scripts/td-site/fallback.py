"""回退的放行名单与策略：Python 一侧管名单与模式，算好之后交给 C++ 的回退入口。

**缺省严格**：dope 上没有内核的算子，不在放行名单里就报错并点名，放行的计数、首次警告、退出时汇总；视图类、
通信类的算子，工具链级失败与发射之后的故障任何模式都不回退。判定与回退本身在 C++（``torch_dope._C``，
全局 boxed 回退，不取 GIL）；这里只算出「现在的模式与放行了哪些算子」，经 ``torch_dope._C.set_policy``
交过去，每次变化都交一次。扩展还没加载时只改自己的状态，注册序列加载扩展之后调 :func:`sync` 补交。

**放行从哪来**（并起来就是现在的放行名单）：

- 随包数据 ``data/fallback_allowlist.toml``：每项五个必填字段（``op``、``group``、``class``、``until``、
  ``note``）加一个可选的 ``removed_by``（等谁撤出，结构化，覆盖账按它读），读入时核格式。组 ``base``
  缺省启用，别的组由使用者启用：``allow_group("per_op_v0")``（长期：设备内核最早到四期的间接取数类）、
  ``allow_group("pending_device_v0")``（临时：设备内核还没到位的计算类，每项必须写 ``removed_by``；
  vLLM 的 Worker 在 ``init_device`` 里调）；
- 环境变量 ``TORCH_DOPE_FALLBACK_ALLOW=aten::a,aten::b,@组名``：整个进程，``@组名`` 是启用一个组；
- 上下文 ``with allowed("aten::a", "@组名"):``（测试夹具用）与 ``with exclusive():``（放行名单置空，
  连 ``base`` 也不启用，并强制严格：覆盖账的探针与准入审计用）。

模式 ``TORCH_DOPE_FALLBACK=strict``（缺省）或 ``allow``：``allow`` 全放，只给调试与显式要求的测试用，仍计数、
仍首次警告、仍在退出时汇总（进程退出时有受控回退或主机实现发生，向 stderr 打一张按算子的汇总表）。

这个模块只用标准库，读环境变量只在 :func:`_reset` 这一处（``tests/test_board_wiring.py`` 守着）。
"""

import atexit
import contextlib
import os
import re
import sys
import threading
import tomllib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from importlib import resources

MODE_VARIABLE = "TORCH_DOPE_FALLBACK"
ALLOW_VARIABLE = "TORCH_DOPE_FALLBACK_ALLOW"

MODES = ("strict", "allow")
BASE_GROUP = "base"
# 名单里每项的类别：设备内拷贝经主机、输出形状数据相关、设备内核还没到位。
CLASSES = ("d2d_bounce", "sync_shape", "temporary")
# 到期条件：编译链的哪一期交付之后撤掉（一至四期），空串是随上游。
EXPIRIES = ("", "period1", "period2", "period3", "period4")
# 进程内手工放行的、名单文件里没有的算子，在统计里记成这个类别。
ADHOC = "adhoc"
# 设备内拷贝经主机的专用键：它不是 aten 算子，是 dope 自己的一条受控路径。
BOUNCE_KEY = "dope::d2d_host_bounce"

_ENTRY_FIELDS = ("op", "group", "class", "until", "note")
# 由谁撤出（设备内核到位的那一块工作）：逐元素族（编译链一期）、归约与 softmax 族（二期）、矩阵乘族（三期）、
# 注意力 kernel（四期）、等合同 0.2（cumsum，随上游）。可选字段；下面这些组的每一项必须写。
REMOVERS = ("elementwise_family", "reduction_family", "matmul_family", "attention_kernel", "contract_0_2")
_REMOVER_REQUIRED_GROUPS = ("pending_device_v0",)
# 算子全名：<命名空间>::<名字>，可带 .<重载名>；dope 命名空间留给内部的键，只认 BOUNCE_KEY。
_OP = re.compile(r"[A-Za-z_][A-Za-z0-9_]*::[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)?")
_GROUP = re.compile(r"[a-z][a-z0-9_]*")


class AllowlistError(ValueError):
    """放行名单文件有毛病：格式不对、字段不全、取值不在范围里、同一个算子写了两次。"""


@dataclass(frozen=True)
class Entry:
    """名单里的一项（字段名同文件；``klass`` 是文件里的 ``class``）。"""

    op: str
    group: str
    klass: str
    until: str
    note: str
    removed_by: str = ""


def _valid_op(name: object) -> bool:
    if not isinstance(name, str) or not _OP.fullmatch(name):
        return False
    return not name.startswith("dope::") or name == BOUNCE_KEY


def parse_allowlist(text: str) -> tuple[Entry, ...]:
    """读一份名单文件的文本：格式、字段、取值都核，错了抛 :class:`AllowlistError` 并点名哪一项哪一个字段。"""
    try:
        document = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise AllowlistError(f"放行名单不是合法的 TOML：{error}") from error
    unknown = sorted(set(document) - {"entry"})
    if unknown:
        raise AllowlistError(f"放行名单里只认 [[entry]]，多出了 {'、'.join(unknown)}")
    raw = document.get("entry")
    if not isinstance(raw, list) or not raw or not all(isinstance(item, dict) for item in raw):
        raise AllowlistError("放行名单要有至少一个 [[entry]] 表（entry 不是表的数组或是空的）")
    entries: list[Entry] = []
    seen: dict[str, int] = {}
    for number, item in enumerate(raw, 1):
        where = f"第 {number} 项"
        missing = [key for key in _ENTRY_FIELDS if key not in item]
        if missing:
            raise AllowlistError(f"{where}缺字段 {'、'.join(missing)}（五个字段缺一不可）")
        extra = sorted(set(item) - set(_ENTRY_FIELDS) - {"removed_by"})
        if extra:
            raise AllowlistError(
                f"{where}多出字段 {'、'.join(extra)}（只认 {'、'.join(_ENTRY_FIELDS)} 与可选的 removed_by）"
            )
        for key in (*_ENTRY_FIELDS, *(["removed_by"] if "removed_by" in item else [])):
            if not isinstance(item[key], str):
                raise AllowlistError(f"{where}的 {key} 要是字符串，给的是 {type(item[key]).__name__}")
        op, group, klass, until, note = (item[key] for key in _ENTRY_FIELDS)
        removed_by = item.get("removed_by", "")
        if not _valid_op(op):
            raise AllowlistError(
                f"{where}的 op {op!r} 不是重载全名（aten::<名字> 或 aten::<名字>.<重载>）或 {BOUNCE_KEY}"
            )
        if not _GROUP.fullmatch(group):
            raise AllowlistError(f"{where}的 group {group!r} 要是小写字母开头的字母、数字、下划线")
        if group == ADHOC:
            raise AllowlistError(
                f"{where}的 group 不能叫 {ADHOC}：统计里用它记手工放行的、名单文件里没有的算子"
            )
        if removed_by and removed_by not in REMOVERS:
            raise AllowlistError(f"{where}的 removed_by {removed_by!r} 不在 {'、'.join(REMOVERS)} 里")
        if group in _REMOVER_REQUIRED_GROUPS and not removed_by:
            raise AllowlistError(f"{where}属于组 {group}，removed_by 要写（等谁撤出：{'、'.join(REMOVERS)}）")
        if klass not in CLASSES:
            raise AllowlistError(f"{where}的 class {klass!r} 不在 {'、'.join(CLASSES)} 里")
        if until not in EXPIRIES:
            raise AllowlistError(f"{where}的 until {until!r} 不在 {'、'.join(repr(e) for e in EXPIRIES)} 里")
        if not note.strip():
            raise AllowlistError(f"{where}的 note 是空的：要写为什么放行")
        if op in seen:
            raise AllowlistError(f"{where}的 op {op} 在名单里出现了两次（第 {seen[op]} 项已经写过）")
        seen[op] = number
        entries.append(Entry(op, group, klass, until, note, removed_by))
    return tuple(entries)


def _packaged_entries() -> tuple[Entry, ...]:
    text = (resources.files("torch_dope") / "data" / "fallback_allowlist.toml").read_text(encoding="utf-8")
    return parse_allowlist(text)


_ENTRIES = _packaged_entries()
_BY_OP = {entry.op: entry for entry in _ENTRIES}
_GROUPS: dict[str, tuple[Entry, ...]] = {}
for _entry in _ENTRIES:
    _GROUPS[_entry.group] = (*_GROUPS.get(_entry.group, ()), _entry)


def entries() -> tuple[Entry, ...]:
    """随包名单的全部项，文件里的次序。"""
    return _ENTRIES


def groups() -> dict[str, tuple[str, ...]]:
    """组名到它的算子（文件里的次序）。"""
    return {group: tuple(entry.op for entry in members) for group, members in _GROUPS.items()}


# ───────────────────────── 名字的解析 ─────────────────────────


def _resolve(names: tuple[str, ...], where: str) -> dict[str, str]:
    """一串名字（算子全名，或 ``@组名``）解析成 ``{算子: 类别}``。名字不合法抛 ValueError，点名哪一个。"""
    resolved: dict[str, str] = {}
    for name in names:
        if not isinstance(name, str):
            raise TypeError(f"{where}：名字要是字符串，给的是 {type(name).__name__}")
        if name.startswith("@"):
            group = name[1:]
            if group not in _GROUPS:
                known = "、".join(sorted(_GROUPS))
                raise ValueError(f"{where}：没有叫 {group!r} 的放行组（已有的组：{known}）")
            for entry in _GROUPS[group]:
                resolved[entry.op] = entry.klass
        elif _valid_op(name):
            known_entry = _BY_OP.get(name)
            resolved[name] = known_entry.klass if known_entry else ADHOC
        else:
            raise ValueError(
                f"{where}：{name!r} 不是重载全名（aten::<名字> 或 aten::<名字>.<重载>）"
                f"{'，也不是 ' + BOUNCE_KEY if name.startswith('dope::') else ''}，也不是 @<组名>"
            )
    return resolved


def _check_group(group: object) -> str:
    if not isinstance(group, str):
        raise TypeError(f"组名要是字符串，给的是 {type(group).__name__}")
    if group not in _GROUPS:
        known = "、".join(sorted(_GROUPS))
        raise ValueError(f"没有叫 {group!r} 的放行组（已有的组：{known}）")
    return group


# ───────────────────────── 状态 ─────────────────────────


class _Layer:
    """一个 ``allowed``、``exclusive`` 或 ``allowing_everything`` 块：进去时压入，出来时按身份摘掉。"""

    def __init__(self, kind: str, ops: dict[str, str] | None = None) -> None:
        self.kind = kind
        self.ops = ops or {}


class _State:
    def __init__(self, environ: Mapping[str, str]) -> None:
        self.mode = "strict"
        self.groups: set[str] = {BASE_GROUP}
        self.extra: dict[str, str] = {}
        self.layers: list[_Layer] = []
        given = environ.get(MODE_VARIABLE) or None
        if given is not None:
            if given not in MODES:
                raise ValueError(f"{MODE_VARIABLE}={given!r}：只认 {'、'.join(MODES)}")
            self.mode = given
        allow = environ.get(ALLOW_VARIABLE) or None
        for item in (allow or "").split(","):
            item = item.strip()
            if not item:
                continue
            try:
                resolved = _resolve((item,), ALLOW_VARIABLE)
            except (ValueError, TypeError) as error:
                raise ValueError(f"{ALLOW_VARIABLE}：{item!r} 不合法：{error}") from error
            if item.startswith("@"):
                self.groups.add(item[1:])
            else:
                self.extra.update(resolved)


_lock = threading.RLock()
_state = _State({})


def _reset(environ: Mapping[str, str] | None = None) -> None:
    """回到出厂状态并重读环境变量（只有这里读；``environ`` 为空读本进程的）。测试夹具与模块首次导入用。"""
    global _state
    with _lock:
        _state = _State(os.environ if environ is None else environ)
        _push()


def effective() -> tuple[str, dict[str, str]]:
    """现在生效的（模式，``{算子: 类别}``）：先是组与环境变量的，再按次序叠上各个块。"""
    with _lock:
        mode = _state.mode
        allow: dict[str, str] = {}
        for group in _state.groups:
            for entry in _GROUPS.get(group, ()):
                allow[entry.op] = entry.klass
        allow.update(_state.extra)
        for layer in _state.layers:
            if layer.kind == "exclusive":
                mode, allow = "strict", {}
            elif layer.kind == "allow":
                allow.update(layer.ops)
            elif layer.kind == "everything":
                mode = "allow"
        return mode, allow


def _push() -> bool:
    """把现在生效的策略交给扩展；扩展没加载返回 False；加载了却没有 ``set_policy`` 是明确的错。"""
    extension = sys.modules.get("torch_dope._C")
    if extension is None:
        return False
    push = getattr(extension, "set_policy", None)
    if push is None:
        raise RuntimeError("torch_dope._C 里没有 set_policy：扩展太旧或装坏了，放行名单交不过去")
    mode, allow = effective()
    push(mode, allow)
    return True


def sync() -> bool:
    """把现在的策略补交给扩展（注册序列加载扩展之后调）；扩展没加载返回 False，交了返回 True。"""
    with _lock:
        return _push()


# ───────────────────────── 对外的接口 ─────────────────────────


def get_mode() -> str:
    """现在生效的模式：``strict`` 或 ``allow``（在 ``exclusive`` 块里恒为 ``strict``）。"""
    return effective()[0]


def set_mode(mode: str) -> None:
    """设模式（整个进程）。``allow`` 全放，只给调试与显式要求的测试用。"""
    if mode not in MODES:
        raise ValueError(f"回退的模式只认 {'、'.join(MODES)}，给的是 {mode!r}")
    with _lock:
        _state.mode = mode
        _push()


def allow_group(group: str) -> None:
    """启用一个放行组（整个进程，幂等）。

    ``base`` 缺省就是启用的；vLLM 的 Worker 在 ``init_device`` 里启用 ``per_op_v0``。
    没有这个组是 ValueError，消息列出已有的组。
    """
    name = _check_group(group)
    with _lock:
        _state.groups.add(name)
        _push()


def enabled_groups() -> tuple[str, ...]:
    """用 :func:`allow_group` 与环境变量启用的组（不含临时块里的），排好序。"""
    with _lock:
        return tuple(sorted(_state.groups))


def allowlist() -> tuple[str, ...]:
    """现在放行的算子（排好序；``allow`` 模式下全放，这个名单不起作用）。"""
    return tuple(sorted(effective()[1]))


@contextlib.contextmanager
def _layer(kind: str, ops: dict[str, str] | None = None) -> Iterator[None]:
    layer = _Layer(kind, ops)
    with _lock:
        _state.layers.append(layer)
        _push()
    try:
        yield
    finally:
        with _lock:
            for index, candidate in enumerate(_state.layers):
                if candidate is layer:
                    del _state.layers[index]
                    break
            _push()


def allowed(*names: str):
    """块内额外放行这些算子：``with allowed("aten::sort.stable", "@per_op_v0"):``。

    名字是算子重载全名，或 ``@组名``（启用整个组，只在块内）。块可以嵌套、可以在不同线程里重叠，各自出来时只
    撤掉自己加的。名字不合法立刻抛 ValueError，什么也没放行。
    """
    return _layer("allow", _resolve(names, "allowed"))


def exclusive():
    """块内放行名单置空（连随包的 ``base`` 组也不启用）并强制严格。

    块里再 :func:`allowed` 的放行回到空名单之上。
    """
    return _layer("exclusive")


def allowing_everything():
    """块内全放（模式 ``allow``）：调试用，仍计数、仍首次警告。"""
    return _layer("everything")


def stats() -> dict:
    """回退与主机实现的计数（``torch.dope.fallback_stats()`` 就是它）。

    ``{"mode", "allowlist", "calls": {重载: {"count", "up_bytes", "down_bytes", "ns", "kind", "class",
    "group"}}, "host_impl": {重载: 次数}, "refused": {重载: 次数}, "by_group": {组: {"ops", "count",
    "up_bytes", "down_bytes", "ns"}}}``：``calls`` 是放行了的受控回退，``refused`` 是严格模式下被拒的。
    ``group`` 是这个算子在随包名单里的组（不在名单文件里、手工放行的是 ``adhoc``），``by_group`` 按组汇总
    ``calls``：覆盖账据此把 ``pending_device_v0`` 单列。扩展还没加载时没有可数的东西，``calls``、
    ``host_impl``、``refused``、``by_group`` 都是空的。
    """
    extension = sys.modules.get("torch_dope._C")
    if extension is None:
        mode, allow = effective()
        return {
            "mode": mode,
            "allowlist": sorted(allow),
            "calls": {},
            "host_impl": {},
            "refused": {},
            "by_group": {},
        }
    read = getattr(extension, "fallback_stats", None)
    if read is None:
        raise RuntimeError("torch_dope._C 里没有 fallback_stats：扩展太旧或装坏了")
    return _with_groups(read())


def _with_groups(report: dict) -> dict:
    """给扩展报来的每个算子加上它在随包名单里的组，另按组汇总次数、字节与耗时。"""
    by_group: dict[str, dict[str, int]] = {}
    for op, entry in (report.get("calls") or {}).items():
        group = _BY_OP[op].group if op in _BY_OP else ADHOC
        entry["group"] = group
        total = by_group.setdefault(group, {"ops": 0, "count": 0, "up_bytes": 0, "down_bytes": 0, "ns": 0})
        total["ops"] += 1
        for key in ("count", "up_bytes", "down_bytes", "ns"):
            total[key] += entry.get(key, 0)
    report["by_group"] = by_group
    return report


# ───────────────────────── 退出时的汇总 ─────────────────────────


def format_summary(stats: dict) -> str | None:
    """按算子的汇总表（回退的次数、上下行字节、耗时、类别，加主机实现的次数）；一次都没有就是 ``None``。"""
    calls = stats.get("calls") or {}
    host = stats.get("host_impl") or {}
    if not calls and not host:
        return None
    blocks = []
    if calls:
        note = "；模式 allow：全放" if stats.get("mode") == "allow" else ""
        lines = [
            f"[dope] 回退汇总（受控回退经 CPU 计算，计数与字节见 torch.dope.fallback_stats()）{note}：",
            f"  {'算子':<34}{'次数':>8}{'上行字节':>12}{'下行字节':>12}{'耗时(ms)':>11}"
            f"  {'类别':<14}{'放行依据':<12}组",
        ]
        for name, entry in sorted(calls.items(), key=lambda item: (-item[1]["count"], item[0])):
            row = (
                f"  {name:<34}{entry['count']:>8}{entry['up_bytes']:>12}{entry['down_bytes']:>12}"
                f"{entry['ns'] / 1e6:>11.2f}  {entry['kind']:<14}{entry['class']:<12}{entry.get('group', '')}"
            )
            lines.append(row.rstrip())
        blocks.append("\n".join(lines))
    if host:
        lines = ["[dope] 主机实现（设计上在主机算、结果上传，不算回退）："]
        for name, count in sorted(host.items(), key=lambda item: (-item[1], item[0])):
            lines.append(f"  {name:<34}{count:>8}")
        blocks.append("\n".join(lines))
    return "\n".join(blocks)


# 登记退出汇总的进程：fork 出的子进程里计数是 fork 那一刻父进程内存的拷贝，子进程正常退出（atexit 照跑）
# 不该把父进程的表再打一遍。
_summary_pid = os.getpid()


def _print_summary() -> None:
    """进程退出时若有受控回退或主机实现发生，向 stderr 打一张汇总表；一次都没有就不打。

    只在登记它的那个进程里打（fork 出的子进程不打）；汇总出错不能让退出出错。
    """
    if os.getpid() != _summary_pid:
        return
    try:
        text = format_summary(stats())
        if text:
            print(text, file=sys.stderr)
    except Exception:  # noqa: BLE001
        pass


atexit.register(_print_summary)
_reset()
