"""登记门卫的两份数据文件：候选表与准入审计的结论。

候选表 ``registry.toml``，审计结论 ``registry.lock.json``。

纯标准库，不 import torch：在哪都 import 得了、测得了。门卫运行期只读这两份，不需要工具链。

- ``registry.toml``（人写）：每个重载一个 ``[[op]]``，字段 ``name``、``impl``、``dtypes``、``layouts``、
  ``period``、``inplace``、``scalars``、``out_adapter``，可选 ``allow_composite``。八个必给，不替人默认；
  字段多一个、少一个、值不在取值范围里都是 :class:`CatalogError`，点名文件、第几项、哪个字段。
- ``registry.lock.json``（审计工具生成）：``{"schema": 1, "toolchain": {…}, "entries": […]}``，每行
  ``{"op", "dtype", "layout", "verdict", "reasons"}``。只有审计工具写它；没有审计跑出来之前没有这个文件，
  门卫当「没有任何一项被收」。有文件但读不进（空、不是 JSON、字段不对）是毛病，报错，不当成「没有」。

规则 7（见 ``gate`` 模块）的数据一半在这里：同一重载在 ``registry.toml`` 里出现两次、
或与机制类清单相交，读入时报错。
"""

import json
import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

REGISTRY_FILE = "registry.toml"
LOCK_FILE = "registry.lock.json"

# 进 kernel 的元素类型。bool 的 int8 视图由 impl 自己做（FlagGems 的生成
# wrapper），审计里 bool 与 int8 各占一档；f16、f64、complex 不收；uint8、uint64 与 fp8 只作存储与拷贝，
# 不进 kernel（FP8 权重只由 dope::fp8_linear 的厂商 kernel 读，见 torch_dope.quantized）。
DTYPES = ("bf16", "f32", "i8", "i16", "i32", "i64", "bool")
# 版式类：连续同形；带运行期行距的 N 维；含零行距只读广播的输入。lock 里另有 ``other``：
# 审计对「任意步长」探一次，预期拒，所以它只会是 reject，也不能写进 registry.toml；
# 唯一的例外是 ``OTHER_OPT_IN`` 里的候选（拷贝钩子与矩阵乘）：它们在 registry.toml 的 layouts 里明写
# ``other``，审计把任意步长当一个正经的版式审（样本照真实的调用造），收下就是收。矩阵乘在列：``F.linear``
# 没有偏置时落到 ``mm(x, weight.t())``，转置权重是真实调用里的常态，不是边缘情形。
LAYOUTS = ("contig", "strided", "broadcast")
PROBE_LAYOUT = "other"
LOCK_LAYOUTS = (*LAYOUTS, PROBE_LAYOUT)
OTHER_OPT_IN = frozenset({"aten::copy_", "aten::mm", "aten::addmm"})
INPLACE_MODES = ("none", "via_temp")
SCALAR_MODES = ("none", "constexpr", "materialize")
PERIODS = (1, 2, 3, 4)
VERDICTS = ("accept", "reject")
LOCK_SCHEMA = 1
TOOLCHAIN_KEYS = ("triton", "triton_dope", "calcc_triton", "flaggems")
# 旧 lock 里还有的键，读到照收、忽略，不进 `Lock.toolchain`：
# captable（能力表没了）、dope_opt（C++ 前端已退役，现在记前端 calcc_triton）
LEGACY_TOOLCHAIN_KEYS = ("captable", "dope_opt")

# 拒收原因里允许的键（取自 AssemblyError 的 stage、code、op、capability、upstream，加依赖与说明）。
# stage 必给；ct、u、depends_on 可以是一个也可以是一串（写成字符串或字符串列表）。
REASON_STRING_KEYS = ("stage", "code", "op", "ttir_op", "message")
REASON_LIST_KEYS = ("ct", "u", "depends_on")

# 机制类清单：C++ 登记的那批，计算类的门卫不碰（官方强制集 13 项，加 record_stream）。
# 强制集之外 C++ 还登记了：填充（zero_、fill_.Scalar、fill_.Tensor：把一个值写满一段内存不是计算，
# 没有 Triton 也要能用）、卷积的两个 overrideable 钩子（转交回退）、randperm 的 generator_out。
# 清单与 C++ 一侧实际登记的对账由 tests/test_gate_registry.py 守着：C++ 多登记一个而这里漏了，
# 候选表就可能写进一个注定登不上的重载。
MECHANISM_OVERLOADS = frozenset(
    {
        "aten::empty.memory_format",
        "aten::empty_strided",
        "aten::as_strided",
        "aten::resize_",
        "aten::_reshape_alias",
        "aten::_copy_from",
        "aten::_copy_from_and_resize",
        "aten::_local_scalar_dense",
        "aten::_has_compatible_shallow_copy_type",
        "aten::set_.source_Storage",
        "aten::set_.source_Storage_storage_offset",
        "aten::set_.source_Tensor",
        "aten::view",
        "aten::record_stream",
        "aten::zero_",
        "aten::fill_.Scalar",
        "aten::fill_.Tensor",
        "aten::convolution_overrideable",
        "aten::convolution_backward_overrideable",
        "aten::randperm.generator_out",
    }
)
# 整族归机制类：视图类（redispatch 到 CPU 的那批，在 C++ 里）与随机类
# （C++ 在主机上算；含 cauchy_、geometric_、log_normal_ 与带随机掩码的
# native_dropout）。
MECHANISM_BASES = frozenset(
    {
        "unfold",
        "view_as_real",
        "view_as_complex",
        "uniform_",
        "normal_",
        "exponential_",
        "bernoulli_",
        "bernoulli",
        "random_",
        "multinomial",
        "cauchy_",
        "geometric_",
        "log_normal_",
        "native_dropout",
    }
)

# 钩子类：审计与 lock 照常，但门卫不把它登记成 aten 内核，而是装成别处问的钩子。`aten::copy_` 是
# `_copy_from` 的设备到设备分支问的拷贝钩子（torch_dope/_d2d.py）：登记成 aten 内核会顶掉 dope 上现成的
# 复合内核，门卫拒收的（dope 与 CPU 之间、广播、面外 dtype）反倒走严格回退，`.cpu()` 与 `.to(...)` 就坏了。
HOOK_OWNED = frozenset({"aten::copy_"})

_NAME = re.compile(r"^aten::(?P<base>[A-Za-z_][A-Za-z0-9_]*)(?:\.(?P<overload>[A-Za-z0-9_]+))?$")
_IMPL = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*$")

CANDIDATE_KEYS = (
    "name",
    "impl",
    "dtypes",
    "layouts",
    "period",
    "inplace",
    "scalars",
    "out_adapter",
    "allow_composite",
)
REQUIRED_KEYS = CANDIDATE_KEYS[:-1]


class CatalogError(ValueError):
    """数据文件有毛病。

    格式不对、字段不在取值范围里、同一重载出现两次、与机制类清单相交、lock 与候选表对不上。
    """


@dataclass(frozen=True)
class Candidate:
    """``registry.toml`` 的一项：一个重载的登记要求。"""

    name: str  # aten 重载全名，如 ``aten::add.Tensor``；默认重载不带点，如 ``aten::neg``
    impl: str  # ``模块:函数``，取自 FlagGems 本地分支（顶层 ``flag_gems:<函数>``）
    dtypes: tuple[str, ...]  # 申请审计的 dtype 子集（DTYPES 内）
    layouts: tuple[str, ...]  # 申请审计的版式类子集（LAYOUTS 内）
    period: int  # 对应编译链分期滚动的第几期，1 至 4
    inplace: str  # ``none`` 或 ``via_temp``：``via_temp`` 时门卫另登记原地版，异地算到临时缓冲再拷回
    scalars: str  # 浮点标量怎么进 kernel：``none``、``constexpr``、``materialize``
    out_adapter: bool  # 真：门卫另登记 ``.out`` 版
    allow_composite: str | None = None  # 逐个批的例外：写理由（profile 证明融合内核有收益并能给出反向）


@dataclass(frozen=True)
class Reason:
    """一条拒收原因：审计在哪个阶段、因为什么拒（取自 AssemblyError 的字段，或依赖了未登记的算子）。"""

    stage: str
    code: str | None = None
    op: str | None = None
    ttir_op: str | None = None
    message: str | None = None
    ct: tuple[str, ...] = ()
    u: tuple[str, ...] = ()
    depends_on: tuple[str, ...] = ()

    def to_json(self) -> dict:
        """写回 lock 的样子：只写有值的键；一个值写成字符串，多个写成列表。"""
        out: dict = {"stage": self.stage}
        for key in ("code", "op", "ttir_op", "message"):
            if getattr(self, key) is not None:
                out[key] = getattr(self, key)
        for key in REASON_LIST_KEYS:
            values = getattr(self, key)
            if values:
                out[key] = values[0] if len(values) == 1 else list(values)
        return out


@dataclass(frozen=True)
class LockEntry:
    """lock 的一行：（重载、dtype、版式）的审计结论。"""

    op: str
    dtype: str
    layout: str
    verdict: str
    reasons: tuple[Reason, ...] = ()

    def to_json(self) -> dict:
        return {
            "op": self.op,
            "dtype": self.dtype,
            "layout": self.layout,
            "verdict": self.verdict,
            "reasons": [reason.to_json() for reason in self.reasons],
        }


@dataclass(frozen=True)
class Lock:
    """``registry.lock.json`` 读进来的样子。"""

    schema: int
    toolchain: Mapping[str, str]
    entries: tuple[LockEntry, ...]
    _index: Mapping[tuple[str, str, str], LockEntry] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_index", {(e.op, e.dtype, e.layout): e for e in self.entries})

    def row(self, op: str, dtype: str, layout: str) -> LockEntry | None:
        return self._index.get((op, dtype, layout))

    def to_json(self) -> dict:
        return {
            "schema": self.schema,
            "toolchain": dict(self.toolchain),
            "entries": [entry.to_json() for entry in self.entries],
        }


# ───────────────────────── 名字 ─────────────────────────


def split_name(name: str) -> tuple[str, str | None]:
    """``aten::add.Tensor`` ⇒ ``("add", "Tensor")``；默认重载 ``aten::neg`` ⇒ ``("neg", None)``。

    名字不合格是 ValueError。
    """
    found = _NAME.match(name)
    if not found:
        raise ValueError(f"不是 aten 重载全名（要写成 aten::<名>[.<重载>]）：{name!r}")
    return found["base"], found["overload"]


def join_name(base: str, overload: str | None) -> str:
    return f"aten::{base}" if overload is None else f"aten::{base}.{overload}"


def mechanism_owns(name: str) -> bool:
    """这个重载归机制类（C++ 登记）：在强制集里，或属于视图类、随机类的整族。"""
    base, _ = split_name(name)
    return name in MECHANISM_OVERLOADS or base in MECHANISM_BASES


def inplace_name(name: str) -> str | None:
    """函数式重载对应的原地版名字：``aten::add.Tensor`` ⇒ ``aten::add_.Tensor``。

    本来就是原地的返回 ``None``。
    """
    base, overload = split_name(name)
    return None if base.endswith("_") else join_name(base + "_", overload)


def is_out_overload(name: str) -> bool:
    _, overload = split_name(name)
    return overload is not None and (overload == "out" or overload.endswith("_out"))


# ───────────────────────── registry.toml ─────────────────────────


def _toml_loads(text: str, source: str) -> dict:
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise CatalogError(f"{source}：TOML 语法错：{error}") from error


def _string_list(value, where: str, allowed: Sequence[str]) -> tuple[str, ...]:
    if not isinstance(value, list) or not value or not all(isinstance(item, str) for item in value):
        raise CatalogError(f"{where}：要是非空的字符串列表，给的是 {value!r}")
    bad = [item for item in value if item not in allowed]
    if bad:
        raise CatalogError(f"{where}：{bad} 不在取值范围里（只认 {'、'.join(allowed)}）")
    if len(set(value)) != len(value):
        raise CatalogError(f"{where}：有重复项 {value!r}")
    return tuple(value)


def _candidate(table: object, number: int, source: str) -> Candidate:
    where = f"{source} 第 {number} 项"
    if not isinstance(table, dict):
        raise CatalogError(f"{where}：要是一个表，给的是 {table!r}")
    name = table.get("name")
    if isinstance(name, str):
        where = f"{where}（{name}）"
    unknown = sorted(set(table) - set(CANDIDATE_KEYS))
    if unknown:
        raise CatalogError(f"{where}：不认识的字段 {'、'.join(unknown)}（只认 {'、'.join(CANDIDATE_KEYS)}）")
    missing = [key for key in REQUIRED_KEYS if key not in table]
    if missing:
        raise CatalogError(f"{where}：缺必给的字段 {'、'.join(missing)}（不替人默认）")

    if not isinstance(name, str):
        raise CatalogError(f"{where}：字段 name 要是字符串，给的是 {name!r}")
    try:
        split_name(name)
    except ValueError as error:
        raise CatalogError(f"{where}：字段 name：{error}") from error
    impl = table["impl"]
    if not isinstance(impl, str) or not _IMPL.match(impl):
        raise CatalogError(f"{where}：字段 impl 要写成「模块:函数」，给的是 {impl!r}")
    dtypes = _string_list(table["dtypes"], f"{where}：字段 dtypes", DTYPES)
    layouts = _string_list(table["layouts"], f"{where}：字段 layouts", LOCK_LAYOUTS)
    if PROBE_LAYOUT in layouts and name not in OTHER_OPT_IN:
        raise CatalogError(
            f"{where}：字段 layouts 里的 other（任意步长）只有 {'、'.join(sorted(OTHER_OPT_IN))} 可以写，"
            "别的重载的 other 只是审计的探针、只许拒"
        )
    period = table["period"]
    if type(period) is not int or period not in PERIODS:
        raise CatalogError(f"{where}：字段 period 要是 1 至 4 的整数，给的是 {period!r}")
    inplace, scalars = table["inplace"], table["scalars"]
    if inplace not in INPLACE_MODES:
        raise CatalogError(f"{where}：字段 inplace 只认 {'、'.join(INPLACE_MODES)}，给的是 {inplace!r}")
    if scalars not in SCALAR_MODES:
        raise CatalogError(f"{where}：字段 scalars 只认 {'、'.join(SCALAR_MODES)}，给的是 {scalars!r}")
    out_adapter = table["out_adapter"]
    if type(out_adapter) is not bool:
        raise CatalogError(f"{where}：字段 out_adapter 要是 true 或 false，给的是 {out_adapter!r}")
    composite = table.get("allow_composite")
    if "allow_composite" in table and (not isinstance(composite, str) or not composite.strip()):
        raise CatalogError(f"{where}：字段 allow_composite 要写理由（非空字符串），给的是 {composite!r}")

    if mechanism_owns(name):
        raise CatalogError(f"{where}：这个重载归机制类（C++ 登记），计算类的候选表不收它（规则 7）")
    if inplace == "via_temp" and inplace_name(name) is None:
        raise CatalogError(f"{where}：字段 inplace 不能对原地重载本身写 via_temp（它要的是函数式重载）")
    if out_adapter and is_out_overload(name):
        raise CatalogError(f"{where}：字段 out_adapter 不能对 .out 重载本身写 true（它要的是函数式重载）")
    return Candidate(name, impl, dtypes, layouts, period, inplace, scalars, out_adapter, composite)


def parse_candidates(text: str, source: str = REGISTRY_FILE) -> tuple[Candidate, ...]:
    """读 ``registry.toml`` 的文本并校验；错了抛 :class:`CatalogError`。"""
    document = _toml_loads(text, source)
    unknown = sorted(set(document) - {"op"})
    if unknown:
        raise CatalogError(f"{source}：顶层只许有 [[op]] 表，多出 {'、'.join(unknown)}")
    tables = document.get("op", [])
    if not isinstance(tables, list):
        raise CatalogError(f"{source}：op 要写成 [[op]] 的表数组")
    candidates = tuple(_candidate(table, number, source) for number, table in enumerate(tables, start=1))
    seen: dict[str, int] = {}
    for number, candidate in enumerate(candidates, start=1):
        if candidate.name in seen:
            raise CatalogError(
                f"{source}：{candidate.name} 出现了两次（第 {seen[candidate.name]} 项与第 {number} 项）："
                "同一重载只许登记一次"
            )
        seen[candidate.name] = number
    for number, candidate in enumerate(candidates, start=1):
        derived = inplace_name(candidate.name) if candidate.inplace == "via_temp" else None
        if derived in seen:
            raise CatalogError(
                f"{source}：第 {number} 项（{candidate.name}）带 via_temp，门卫要另登记 {derived}，"
                f"而第 {seen[derived]} 项又单独写了它：同一重载登记两次"
            )
    return candidates


def data_text(name: str) -> str | None:
    """随包数据文件的文本；没有这个文件返回 ``None``。"""
    resource = resources.files("torch_dope") / "data" / name
    return resource.read_text(encoding="utf-8") if resource.is_file() else None


def load_candidates(path: str | Path | None = None) -> tuple[Candidate, ...]:
    """读候选表：不给路径读随包的 ``torch_dope/data/registry.toml``；文件不在是 :class:`CatalogError`。"""
    if path is None:
        text, source = data_text(REGISTRY_FILE), f"torch_dope/data/{REGISTRY_FILE}"
        if text is None:
            raise CatalogError(f"{source} 不在包里：数据文件没随包装上（检查构建的 package-data）")
        return parse_candidates(text, source)
    return parse_candidates(Path(path).read_text(encoding="utf-8"), str(path))


# ───────────────────────── registry.lock.json ─────────────────────────


def _reason(raw: object, where: str) -> Reason:
    if not isinstance(raw, dict):
        raise CatalogError(f"{where}：reasons 的每一项要是一个对象，给的是 {raw!r}")
    unknown = sorted(set(raw) - set(REASON_STRING_KEYS) - set(REASON_LIST_KEYS))
    if unknown:
        raise CatalogError(f"{where}：原因里不认识的键 {'、'.join(unknown)}")
    stage = raw.get("stage")
    if not isinstance(stage, str) or not stage:
        raise CatalogError(f"{where}：原因要有非空的 stage（失败在哪一层），给的是 {stage!r}")
    values: dict = {"stage": stage}
    for key in REASON_STRING_KEYS[1:]:
        if key in raw:
            if not isinstance(raw[key], str) or not raw[key]:
                raise CatalogError(f"{where}：原因的 {key} 要是非空字符串，给的是 {raw[key]!r}")
            values[key] = raw[key]
    for key in REASON_LIST_KEYS:
        if key in raw:
            item = raw[key]
            items = [item] if isinstance(item, str) else item
            if not (isinstance(items, list) and items and all(isinstance(x, str) and x for x in items)):
                raise CatalogError(f"{where}：原因的 {key} 要是字符串或字符串列表，给的是 {item!r}")
            values[key] = tuple(items)
    return Reason(**values)


def _entry(raw: object, number: int, source: str) -> LockEntry:
    where = f"{source} 的 entries 第 {number} 行"
    if not isinstance(raw, dict):
        raise CatalogError(f"{where}：要是一个对象，给的是 {raw!r}")
    keys = ("op", "dtype", "layout", "verdict", "reasons")
    unknown = sorted(set(raw) - set(keys))
    if unknown:
        raise CatalogError(f"{where}：不认识的键 {'、'.join(unknown)}")
    missing = [key for key in keys if key not in raw]
    if missing:
        raise CatalogError(f"{where}：缺键 {'、'.join(missing)}")
    op, dtype, layout, verdict = raw["op"], raw["dtype"], raw["layout"], raw["verdict"]
    try:
        if not isinstance(op, str):
            raise ValueError(f"要是字符串，给的是 {op!r}")
        split_name(op)
    except ValueError as error:
        raise CatalogError(f"{where}：字段 op：{error}") from error
    if dtype not in DTYPES:
        raise CatalogError(f"{where}：字段 dtype 只认 {'、'.join(DTYPES)}，给的是 {dtype!r}")
    if layout not in LOCK_LAYOUTS:
        raise CatalogError(f"{where}：字段 layout 只认 {'、'.join(LOCK_LAYOUTS)}，给的是 {layout!r}")
    if verdict not in VERDICTS:
        raise CatalogError(f"{where}：字段 verdict 只认 {'、'.join(VERDICTS)}，给的是 {verdict!r}")
    reasons = raw["reasons"]
    if not isinstance(reasons, list):
        raise CatalogError(f"{where}：字段 reasons 要是列表，给的是 {reasons!r}")
    if verdict == "accept" and reasons:
        raise CatalogError(f"{where}：收的行不带原因（reasons 要是空列表）")
    if verdict == "reject" and not reasons:
        raise CatalogError(f"{where}：拒的行要写原因（reasons 不能为空），不留说不清的拒收")
    parsed = tuple(_reason(item, f"{where}（{op} {dtype} {layout}）") for item in reasons)
    return LockEntry(op, dtype, layout, verdict, parsed)


def parse_lock(text: str, source: str = LOCK_FILE) -> Lock:
    """读 ``registry.lock.json`` 的文本并校验；错了抛 :class:`CatalogError`。"""
    try:
        document = json.loads(text)
    except json.JSONDecodeError as error:
        raise CatalogError(f"{source}：不是合法的 JSON（空文件也不是）：{error}") from error
    if not isinstance(document, dict):
        raise CatalogError(f"{source}：顶层要是对象，给的是 {type(document).__name__}")
    unknown = sorted(set(document) - {"schema", "toolchain", "entries"})
    if unknown:
        raise CatalogError(f"{source}：顶层不认识的键 {'、'.join(unknown)}")
    for key in ("schema", "toolchain", "entries"):
        if key not in document:
            raise CatalogError(f"{source}：缺顶层的键 {key}")
    if type(document["schema"]) is not int or document["schema"] != LOCK_SCHEMA:
        raise CatalogError(f"{source}：schema 要是 {LOCK_SCHEMA}，给的是 {document['schema']!r}")
    toolchain = document["toolchain"]
    if not isinstance(toolchain, dict):
        raise CatalogError(f"{source}：toolchain 要是对象，给的是 {toolchain!r}")
    odd = sorted(set(toolchain) - set(TOOLCHAIN_KEYS) - set(LEGACY_TOOLCHAIN_KEYS))
    if odd:
        raise CatalogError(
            f"{source}：toolchain 里不认识的键 {'、'.join(odd)}（只认 {'、'.join(TOOLCHAIN_KEYS)}）"
        )
    for key in TOOLCHAIN_KEYS:
        if key not in toolchain:
            raise CatalogError(f"{source}：toolchain 缺 {key}")
        if not isinstance(toolchain[key], str) or not toolchain[key]:
            raise CatalogError(f"{source}：toolchain 的 {key} 要是非空字符串，给的是 {toolchain[key]!r}")
    rows = document["entries"]
    if not isinstance(rows, list):
        raise CatalogError(f"{source}：entries 要是列表，给的是 {type(rows).__name__}")
    entries = tuple(_entry(raw, number, source) for number, raw in enumerate(rows, start=1))
    seen: dict[tuple[str, str, str], int] = {}
    for number, entry in enumerate(entries, start=1):
        key = (entry.op, entry.dtype, entry.layout)
        if key in seen:
            raise CatalogError(
                f"{source}：{entry.op} {entry.dtype} {entry.layout} 出现了两次"
                f"（第 {seen[key]} 行与第 {number} 行）"
            )
        seen[key] = number
    kept = {key: value for key, value in toolchain.items() if key not in LEGACY_TOOLCHAIN_KEYS}
    return Lock(LOCK_SCHEMA, kept, entries)


def load_lock(path: str | Path | None = None) -> Lock | None:
    """读 lock：不给路径读随包的；没有这个文件返回 ``None``（门卫当「没有任何一项被收」）。

    有文件却读不进是 CatalogError。
    """
    if path is None:
        text = data_text(LOCK_FILE)
        return None if text is None else parse_lock(text, f"torch_dope/data/{LOCK_FILE}")
    target = Path(path)
    return parse_lock(target.read_text(encoding="utf-8"), str(target)) if target.is_file() else None


UNDETERMINED_STAGE = "toolchain_fault"


def undetermined_rows(lock: Lock) -> list[LockEntry]:
    """工具链没能判的行（有一条原因的 stage 是 ``toolchain_fault``）。

    审计把这样的行记成拒（真跑时那个 kernel 会直接抛 ``ToolchainFault``、不回退，所以不能写成收），
    但它不是工具链对这个 kernel 的结论：审计命令行据此退出 3，读 lock 的人要看见它们。
    """
    return [
        entry for entry in lock.entries if any(reason.stage == UNDETERMINED_STAGE for reason in entry.reasons)
    ]


def describe_reasons(reasons: Sequence[Reason]) -> str:
    """拒收原因写成一行，放进回退的报错里（形如「原因：准入审计拒（…）」）。"""
    parts = []
    for reason in reasons:
        bits = [reason.stage]
        if reason.code:
            bits.append(reason.code)
        if reason.op:
            bits.append(f"op {reason.op}")
        if reason.ct:
            bits.append("、".join(reason.ct))
        if reason.u:
            bits.append("、".join(reason.u))
        if reason.ttir_op:
            bits.append(f"TTIR op {reason.ttir_op}")
        if reason.depends_on:
            bits.append("依赖未登记的 " + "、".join(reason.depends_on))
        if reason.message:
            bits.append(reason.message)
        parts.append(" ".join(bits))
    return "；".join(parts)


# ───────────────────────── 两份文件之间 ─────────────────────────


def check_consistency(candidates: Sequence[Candidate], lock: Lock, *, complete: bool = False) -> None:
    """lock 与候选表一致。

    lock 里每一行都落在候选表声明的（重载、dtype、版式）里；``complete`` 时再要求声明的全有行。
    lock 过期（候选表改了没重跑审计）就是这里报错：运行期读到它不能悄悄当成「那几项没被收」。
    layout 为 ``other`` 的是审计的探针行，只能是 reject（候选表里明写了 ``other`` 的除外：它是正经审的版式）。
    """
    by_name = {candidate.name: candidate for candidate in candidates}
    for entry in lock.entries:
        candidate = by_name.get(entry.op)
        if candidate is None:
            raise CatalogError(f"lock 里的 {entry.op} 不在 registry.toml 里：lock 过期，重跑审计")
        if entry.dtype not in candidate.dtypes:
            raise CatalogError(
                f"lock 里 {entry.op} 的 dtype {entry.dtype} 是 registry.toml 没声明的：lock 过期，重跑审计"
            )
        if entry.layout == PROBE_LAYOUT and PROBE_LAYOUT not in candidate.layouts:
            if entry.verdict != "reject":
                raise CatalogError(
                    f"lock 里 {entry.op} {entry.dtype} 的 layout other（任意步长）被收了："
                    "它只许是 reject，审计该查"
                )
        elif entry.layout not in candidate.layouts:
            raise CatalogError(
                f"lock 里 {entry.op} 的 layout {entry.layout} 是 registry.toml 没声明的：lock 过期，重跑审计"
            )
    if complete:
        missing = [
            f"{candidate.name} {dtype} {layout}"
            for candidate in candidates
            for dtype in candidate.dtypes
            for layout in candidate.layouts
            if lock.row(candidate.name, dtype, layout) is None
        ]
        if missing:
            raise CatalogError("lock 缺这些（重载、dtype、版式）的审计结论，重跑审计：" + "；".join(missing))


def accepted_table(
    candidates: Sequence[Candidate], lock: Lock | None
) -> dict[str, dict[tuple[str, str], LockEntry]]:
    """规则 1：登记的是候选表与 lock 里都有、且 lock 判 accept 的（重载、dtype、版式）。

    返回 ``{重载全名: {(dtype, 版式): lock 行}}``，只含至少有一项被收的重载；没有 lock 或 lock 为空就是空表。
    """
    if lock is None:
        return {}
    table: dict[str, dict[tuple[str, str], LockEntry]] = {}
    for candidate in candidates:
        rows = {}
        for dtype in candidate.dtypes:
            for layout in candidate.layouts:
                entry = lock.row(candidate.name, dtype, layout)
                if entry is not None and entry.verdict == "accept":
                    rows[(dtype, layout)] = entry
        if rows:
            table[candidate.name] = rows
    return table
