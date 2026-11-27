#!/usr/bin/env python3
"""探针说明文件 probe.txt 的解析与核对（探针框架按 kabi 发射）。

一个探针一个目录，目录名等于 `id`：里面有 `probe.txt`（本模块读）与黄金源文件（`source` 指名的那一份，docc 的
输入：手写的 CalVX 文本 `.cvx`、CalVX 二进制 `.cvxo` 或 MLIR 文本）。一行一个 `键 = 值`，`#` 开头与空行忽略。
不认识的键、缺必填的键、单值键写了两遍都是错误，不忽略：说明写错了，宁可当场红，也不带着错的说明上板。只用
标准库（判卷脚本要 python3 -I 跑，同目录的兄弟文件要一起带走）。

键（标「可重复」的一个值一行）：

- id：`[a-z0-9_]+`，等于目录名；以 `_` 开头的是玩具探针。
- title、shape：一行文字，给人看（参照从 layout 取尺寸，不读 shape）。
- isolates：能力表里的构造编号（CT21……）或别的行名，逗号或空格隔开。
- source：`cvx:<文件>`、`cvxo:<文件>` 或 `mlir:<文件>`：`docc elf kabi` 的输入（手写的探针，不算 J 判据的
  产物）。
- args：`<名>:<种类>`，空白隔开，次序就是 kernel 的实参次序；种类 ptr、i32、u32、i64（探针只用整数标量，
  说明里还没有 f32 这一种；产物包与记录收 f32）。ptr 的名字恰是 layout 里非 sentinel 的缓冲（一个指针实参
  一块缓冲）。
- expansion：`single`｜`per_program`（缺省 single）：与记录里的 `expansion` 一致，驱动核对。
- launch_words：kernel 用到的发射字（`program_id_x`……`num_programs_z`），逗号或空格隔开，缺省没有；与记录里
  的 `launch` 行、`kabi.json` 的 `launch` 逐个一致，驱动核对。
- strides：`<标量名>:<元素字节数>[,<元素字节数>…]`，空白隔开：哪些整数标量实参是视图的运行期行距、用它的各指针
  的元素字节数（同记录里 `arg` 行的 `stride` 尾项）；守卫据此核「换成字节是 64 的倍数」。驱动核它与记录一致。
- layout（可重复）：`<名> <字节数> <角色>`，一个缓冲一行，次序就是 alloc 的次序；角色 in、out、inout、
  sentinel（发射前后必须一位不变）。元素都是 bf16，字节数要是偶数。out 缓冲可以声明得比参照算出的数据长（取到
  512 的整倍数）：多出的尾巴是哨兵边，判卷核它与上传的相同；前后再各放一块 512 字节的 sentinel 缓冲，就紧挨着
  数据（池块取 512 的倍数，单独的一小块哨兵缓冲离数据至少隔着块内的空隙）。
- inputs：`seed=<整数>`，加每个 in、inout 缓冲一项 `<名>=<取值集合>`；集合是逗号隔开的非负整数或
  `lo..hi`（含两端）。可再加 `pad=<字节数>`（正的偶数）：每个 in、inout 缓冲最后这么多字节是补出来的余量
  （kernel 把元素数补到 32 字节的整倍数，多碰到的那一截），上传零，不取自取值集合（集合里要有 0）；参照连
  这些元素一起算，输出里对应的余量也逐位比。没写就没有余量。
- reference：`probe_refs.REFERENCES` 里的名字。criterion：本版只有 `bitwise`。
- ref_args：`<名>=<值>` 空白隔开，给参照的参数：值是整数，或某个整数标量实参的名字（每次发射取它那次的值，如
  行距）。参照要什么、认什么名字见 probe_refs.py。
- in_window_judge：`yes`｜`no`（缺省 no）。yes 的是对照关：数值不对就是窗口的 FAIL，不只是一条结论。
- control：对照关的 id（可省）。
- launches（可重复）：`csr <cur_seq_len> <past_kv_cur_seq_len>`，一次发射一行，两个都至少 1（取值 0 的 CSR 是
  合同违规）；后面可再带 `grid <x> <y> <z>`（各分量至少 1，缺省 1 1 1）与 `scalars <名>=<值>[,<名>=<值>…]`
  （这次发射的标量实参：整数十进制或 0x 十六进制；i32 在 i32 的范围内，u32 与 i64 在 [0, 2^32) 内；名字要是
  args 里的整数标量）。同一份 ELF 在多次发射里换标量字、换 grid，不重编、不重载：行距的各组取值就这样写。
  标量实参的值只写在这里（判卷读同一份）。两个 CSR 是 u32 字，kernel 读它们按自己的类型读：P5 的 kernel 把
  past 字按 i32 读，≥ 2**31 的字就是负数。
- sentinels：`0x<两位十六进制>`，sentinel 缓冲的填充字节，out 缓冲发射前也预填它（判卷核上传的就是它）；有
  sentinel 缓冲就必须写，没有就不许写。
- src_expect（可重复）：`<正则> <个数>`，对黄金源文本（去掉 `//` 注释后）数匹配的个数；`cvxo` 是二进制，
  不许写。

本版还没有 `expected_dma`、`diff`、`whole_model_hashes` 三个键与 cosine、ulp 两种判据，写了按不认识的键、
不认识的判据拒掉，不会被默默收下却没人核；它们随后面的探针补回来。
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn

ROLES = ("in", "out", "inout", "sentinel")
KINDS = ("ptr", "i32", "u32", "i64")
INT_KINDS = ("i32", "u32", "i64")
ROLES_OF_LAUNCH = (
    "program_id_x",
    "program_id_y",
    "program_id_z",
    "num_programs_x",
    "num_programs_y",
    "num_programs_z",
)
SOURCE_KINDS = ("cvx", "cvxo", "mlir")
SINGLE = tuple(
    "id title isolates source shape args inputs reference criterion in_window_judge control sentinels "
    "expansion launch_words strides ref_args".split()
)
REPEATED = ("layout", "launches", "src_expect")
REQUIRED = tuple("id title isolates source shape args layout inputs reference criterion launches".split())
SET_LIMIT = 4096
U32_MAX = 2**32 - 1
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ID = re.compile(r"[a-z0-9_]+")
_NUMBER = re.compile(r"[0-9]+")
_COMMENT = re.compile(r"//[^\n]*")


class DescError(ValueError):
    """说明文件写错了：消息里带来源与行号。"""


@dataclass(frozen=True)
class Buffer:
    name: str
    nbytes: int
    role: str


@dataclass(frozen=True)
class Arg:
    name: str
    kind: str


@dataclass(frozen=True)
class Launch:
    """一次发射：开头写进两颗核的两个 CSR 字、grid、这次的标量实参（名字 → 值）。"""

    cur_seq_len: int
    past_kv_cur_seq_len: int
    grid: tuple[int, int, int] = (1, 1, 1)
    scalars: tuple[tuple[str, int], ...] = ()

    def scalar(self, name: str) -> int:
        """这次发射里标量实参 name 的值；没给就抛 KeyError。"""
        return dict(self.scalars)[name]


@dataclass(frozen=True)
class Expect:
    pattern: str
    count: int


@dataclass(frozen=True)
class Stride:
    """一个运行期行距实参：标量名，加用它的各指针的元素字节数。"""

    name: str
    element_bytes: tuple[int, ...]


@dataclass(frozen=True)
class ProbeDesc:
    id: str
    title: str
    isolates: tuple[str, ...]
    source: str
    shape: str
    args: tuple[Arg, ...]
    layout: tuple[Buffer, ...]
    seed: int
    value_sets: dict[str, tuple[int, ...]]
    reference: str
    criterion: str
    in_window_judge: bool
    control: str | None
    launches: tuple[Launch, ...]
    sentinel_fill: int | None
    src_expect: tuple[Expect, ...]
    pad_bytes: int = 0  # in、inout 缓冲末尾补出来的余量（上传零）；0 是没有
    expansion: str = "single"
    launch_words: tuple[str, ...] = ()
    strides: tuple[Stride, ...] = ()
    ref_args: tuple[tuple[str, str], ...] = ()  # 参照的参数：名字 → 整数的文本或标量实参名
    directory: Path | None = None

    def roles(self, *names: str) -> tuple[Buffer, ...]:
        """layout 里角色在 names 之中的缓冲，次序随 layout。"""
        return tuple(buffer for buffer in self.layout if buffer.role in names)


def _value_set(spec: str) -> tuple[int, ...]:
    """`0,1,4..7` → (0, 1, 4, 5, 6, 7)：非负整数，含两端，去重排序。"""
    values: set[int] = set()
    for item in spec.split(","):
        low, dots, high = item.partition("..")
        if not _NUMBER.fullmatch(low) or (dots and not _NUMBER.fullmatch(high)):
            raise ValueError(f"{item!r} 要是非负整数或 lo..hi")
        first, last = int(low), int(high) if dots else int(low)
        if first > last or last - first >= SET_LIMIT:
            raise ValueError(f"{item!r} 的范围不对或超过 {SET_LIMIT} 个")
        values.update(range(first, last + 1))
    if len(values) > SET_LIMIT:
        raise ValueError(f"取值集合超过 {SET_LIMIT} 个")
    return tuple(sorted(values))


def _scalar_value(kind: str, text: str) -> int:
    """标量值的文本（十进制或 0x 十六进制）读成整数，核各种类的范围；不合抛 ValueError。"""
    try:
        value = int(text, 16) if text.lower().startswith(("0x", "-0x")) else int(text, 10)
    except ValueError:
        raise ValueError(f"{text!r} 不是整数") from None
    low, high = (-(2**31), 2**31 - 1) if kind == "i32" else (0, U32_MAX)
    if not low <= value <= high:
        raise ValueError(f"{kind} 的值 {value} 不在 [{low}, {high}] 里")
    return value


def _launch(value: str, scalar_kinds: dict[str, str], bad: Callable[[str], NoReturn]) -> Launch:
    """一行 launches：`csr <cur> <past> [grid <x> <y> <z>] [scalars <名>=<值>,…]`。"""
    tokens = value.split()
    usage = (
        "要写成「csr <cur_seq_len> <past_kv_cur_seq_len> [grid <x> <y> <z>] [scalars <名>=<值>,…]」，"
        f"两个 CSR 都至少 1、不超过 u32：{value!r}"
    )
    if len(tokens) < 3 or tokens[0] != "csr" or not all(_NUMBER.fullmatch(t) for t in tokens[1:3]):
        bad(usage)
    if not all(1 <= int(t) <= U32_MAX for t in tokens[1:3]):
        bad(usage)
    cur, past, rest = int(tokens[1]), int(tokens[2]), tokens[3:]
    grid: tuple[int, int, int] = (1, 1, 1)
    scalars: tuple[tuple[str, int], ...] = ()
    while rest:
        word = rest.pop(0)
        if word == "grid" and len(rest) >= 3 and all(_NUMBER.fullmatch(t) for t in rest[:3]):
            grid = (int(rest[0]), int(rest[1]), int(rest[2]))
            rest = rest[3:]
            if not all(1 <= each <= U32_MAX for each in grid):
                bad(f"grid 的各分量要至少 1、不超过 u32：{value!r}")
        elif word == "scalars" and rest:
            pairs = []
            for item in rest.pop(0).split(","):
                name, equals, text = item.partition("=")
                if not equals or name not in scalar_kinds:
                    bad(f"scalars 里的 {item!r} 要写成 <整数标量名>=<值>，名字要是 args 里的整数标量")
                try:
                    pairs.append((name, _scalar_value(scalar_kinds[name], text)))
                except ValueError as error:
                    bad(f"scalars 里标量 {name}：{error}")
            if len({name for name, _ in pairs}) != len(pairs):
                bad(f"scalars 里同一个标量写了两遍：{value!r}")
            scalars = tuple(pairs)
        else:
            bad(usage)
    return Launch(cur, past, grid, scalars)


def parse(text: str, origin: str = "probe.txt") -> ProbeDesc:
    """解析说明文本；写错了抛 DescError。"""
    found: dict[str, list[tuple[int, str]]] = {}
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        key, equals, value = (part.strip() for part in line.partition("="))
        if not equals or not key or not value:
            raise DescError(f"{origin} 第 {number} 行：要写成「键 = 值」，值不能空：{line!r}")
        if key not in SINGLE + REPEATED:
            raise DescError(
                f"{origin} 第 {number} 行：不认识的键 {key!r}；本版认得 {' '.join(SINGLE + REPEATED)}"
            )
        found.setdefault(key, []).append((number, value))
        if key in SINGLE and len(found[key]) > 1:
            raise DescError(f"{origin} 第 {number} 行：键 {key} 写了两遍（第 {found[key][0][0]} 行已有）")
    for key in REQUIRED:
        if key not in found:
            raise DescError(f"{origin}：缺必填的键 {key}")

    def bad(key: str, message: str, index: int = 0) -> NoReturn:
        raise DescError(f"{origin} 第 {found[key][index][0]} 行（{key}）：{message}")

    def one(key: str) -> str:
        return found[key][0][1]

    ident = one("id")
    if not _ID.fullmatch(ident):
        bad("id", f"要 [a-z0-9_]+：{ident!r}")
    isolates = tuple(token for token in re.split(r"[,\s]+", one("isolates")) if token)
    if not isolates or not all(_NAME.fullmatch(token) for token in isolates):
        bad("isolates", f"要是写法表里的行名，逗号或空格隔开：{one('isolates')!r}")
    kind, _, rest = one("source").partition(":")
    if kind not in SOURCE_KINDS or not rest or rest.startswith(".") or "/" in rest or "\\" in rest:
        bad("source", f"要写成 cvx:<文件>、cvxo:<文件> 或 mlir:<文件>（文件名不带路径）：{one('source')!r}")

    args: list[Arg] = []
    for token in one("args").split():
        name, _, arg_kind = token.partition(":")
        if not _NAME.fullmatch(name) or arg_kind not in KINDS:
            bad("args", f"{token!r} 要写成 <名>:<种类>，种类 {'｜'.join(KINDS)}")
        args.append(Arg(name, arg_kind))
    if len({arg.name for arg in args}) != len(args):
        bad("args", "实参名重复")

    layout: list[Buffer] = []
    for index, (_, value) in enumerate(found["layout"]):
        parts = value.split()
        if len(parts) != 3 or not (
            _NAME.fullmatch(parts[0]) and _NUMBER.fullmatch(parts[1]) and parts[2] in ROLES
        ):
            bad("layout", f"要写成「<名> <字节数> <角色>」，角色 {'｜'.join(ROLES)}：{value!r}", index)
        if int(parts[1]) == 0 or int(parts[1]) % 2:
            bad("layout", f"字节数要是正的偶数（元素是 bf16）：{value!r}", index)
        layout.append(Buffer(parts[0], int(parts[1]), parts[2]))
    if len({buffer.name for buffer in layout}) != len(layout):
        bad("layout", "缓冲名重复")
    pointers = {arg.name for arg in args if arg.kind == "ptr"}
    data = {buffer.name for buffer in layout if buffer.role != "sentinel"}
    if pointers != data:
        bad(
            "args",
            f"ptr 实参要恰是 layout 里非 sentinel 的缓冲：多了 {sorted(pointers - data)}，"
            f"少了 {sorted(data - pointers)}",
        )

    seed: int | None = None
    pad: int | None = None
    value_sets: dict[str, tuple[int, ...]] = {}
    for token in one("inputs").split():
        name, equals, spec = token.partition("=")
        try:
            if not equals:
                raise ValueError(f"{token!r} 要写成 <名>=<取值>")
            if name == "seed":
                if not _NUMBER.fullmatch(spec):
                    raise ValueError(f"seed 要是非负整数：{spec!r}")
                seed = int(spec)
            elif name == "pad":
                if pad is not None:
                    raise ValueError("pad 写了两遍")
                if not _NUMBER.fullmatch(spec) or int(spec) < 1 or int(spec) % 2:
                    raise ValueError(f"pad 要是正的偶数字节数（元素是 bf16）：{spec!r}")
                pad = int(spec)
            else:
                value_sets[name] = _value_set(spec)
        except ValueError as error:
            bad("inputs", str(error))
    wanted = {buffer.name for buffer in layout if buffer.role in ("in", "inout")}
    if seed is None or set(value_sets) != wanted:
        bad("inputs", f"要有 seed=<整数>，加每个 in、inout 缓冲一项（{sorted(wanted)}），不多不少")
    if pad is not None:
        short = sorted(buffer.name for buffer in layout if buffer.name in wanted and buffer.nbytes <= pad)
        if short:
            bad("inputs", f"pad={pad} 要比缓冲短、留得下数据：缓冲 {short} 的字节数不比它大")
        if no_zero := sorted(name for name, values in value_sets.items() if 0 not in values):
            bad("inputs", f"pad 补的是零，缓冲 {no_zero} 的取值集合里要有 0")

    expansion = found["expansion"][0][1] if "expansion" in found else "single"
    if expansion not in ("single", "per_program"):
        bad("expansion", f"要 single 或 per_program：{expansion!r}")
    launch_words = (
        tuple(token for token in re.split(r"[,\s]+", one("launch_words")) if token)
        if "launch_words" in found
        else ()
    )
    if "launch_words" in found and (
        not launch_words
        or len(set(launch_words)) != len(launch_words)
        or any(word not in ROLES_OF_LAUNCH for word in launch_words)
    ):
        bad("launch_words", f"要是 {' '.join(ROLES_OF_LAUNCH)} 里不重复的几个：{one('launch_words')!r}")
    scalar_kinds = {arg.name: arg.kind for arg in args if arg.kind in INT_KINDS}
    strides: list[Stride] = []
    for token in one("strides").split() if "strides" in found else ():
        name, _, widths = token.partition(":")
        sizes = widths.split(",") if widths else []
        if (
            name not in scalar_kinds
            or not sizes
            or not all(_NUMBER.fullmatch(w) and int(w) > 0 for w in sizes)
        ):
            bad(
                "strides",
                f"{token!r} 要写成 <整数标量名>:<元素字节数>[,<元素字节数>…]，名字要是 args 里的整数标量",
            )
        strides.append(Stride(name, tuple(sorted({int(w) for w in sizes}))))
    if len({stride.name for stride in strides}) != len(strides):
        bad("strides", "同一个标量写了两项")
    ref_args: list[tuple[str, str]] = []
    for token in one("ref_args").split() if "ref_args" in found else ():
        name, equals, value = token.partition("=")
        if not equals or not _NAME.fullmatch(name) or not (_NUMBER.fullmatch(value) or value in scalar_kinds):
            bad("ref_args", f"{token!r} 要写成 <名>=<整数或整数标量实参名>")
        ref_args.append((name, value))
    if len({name for name, _ in ref_args}) != len(ref_args):
        bad("ref_args", "同一个名字写了两遍")

    reference = one("reference")
    if not _NAME.fullmatch(reference):
        bad("reference", f"要是 probe_refs 里的函数名：{reference!r}")
    criterion = one("criterion")
    if criterion != "bitwise":
        bad("criterion", f"本版只有 bitwise（cosine、ulp 随算术类探针补）：{criterion!r}")
    window = found.get("in_window_judge", [(0, "no")])[0][1]
    if window not in ("yes", "no"):
        bad("in_window_judge", f"要 yes 或 no：{window!r}")
    control = found["control"][0][1] if "control" in found else None
    if control is not None and not _ID.fullmatch(control):
        bad("control", f"要是对照关的 id：{control!r}")

    launches: list[Launch] = []
    for index, (_, value) in enumerate(found["launches"]):

        def refuse(why: str, at: int = index) -> NoReturn:
            bad("launches", why, at)

        launches.append(_launch(value, scalar_kinds, refuse))

    fill: int | None = None
    has_sentinel = any(buffer.role == "sentinel" for buffer in layout)
    if "sentinels" in found:
        if not has_sentinel:
            bad("sentinels", "写了 sentinels，layout 里却没有 sentinel 缓冲")
        match = re.fullmatch(r"0x([0-9A-Fa-f]{2})", one("sentinels"))
        if not match:
            bad("sentinels", f"要写成 0x 加两位十六进制：{one('sentinels')!r}")
        fill = int(match[1], 16)
    elif has_sentinel:
        raise DescError(f"{origin}：layout 里有 sentinel 缓冲，要写 sentinels（填充字节）")

    expects: list[Expect] = []
    for index, (_, value) in enumerate(found.get("src_expect", [])):
        parts = value.rsplit(None, 1)
        if len(parts) != 2 or not _NUMBER.fullmatch(parts[1]):
            bad("src_expect", f"要写成「<正则> <个数>」：{value!r}", index)
        try:
            compiled = re.compile(parts[0])
        except re.error as error:
            bad("src_expect", f"{parts[0]!r} 不是合法的正则：{error}", index)
        if compiled.fullmatch(""):
            bad("src_expect", f"{parts[0]!r} 能匹配空串，数出来的个数没有意义", index)
        expects.append(Expect(parts[0], int(parts[1])))
    if expects and kind == "cvxo":
        bad("src_expect", "cvxo 是二进制，没有文本可数，不许写 src_expect")

    return ProbeDesc(
        id=ident,
        title=one("title"),
        isolates=isolates,
        source=one("source"),
        shape=one("shape"),
        args=tuple(args),
        layout=tuple(layout),
        seed=seed,
        value_sets=value_sets,
        reference=reference,
        criterion=criterion,
        in_window_judge=window == "yes",
        control=control,
        launches=tuple(launches),
        sentinel_fill=fill,
        src_expect=tuple(expects),
        pad_bytes=pad or 0,
        expansion=expansion,
        launch_words=launch_words,
        strides=tuple(strides),
        ref_args=tuple(ref_args),
    )


def load(directory: Path | str) -> ProbeDesc:
    """读 `<目录>/probe.txt`；id 要等于目录名。"""
    directory = Path(directory)
    path = directory / "probe.txt"
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise DescError(f"读不了 {path}：{error}") from error
    desc = parse(text, str(path))
    if desc.id != directory.name:
        raise DescError(f"{path}：id 是 {desc.id!r}，目录名却是 {directory.name!r}，两者要一致")
    return dataclasses.replace(desc, directory=directory)


def golden_path(desc: ProbeDesc) -> Path:
    """黄金源文件的路径：`source` 指名的那一份，在探针目录里。"""
    if desc.directory is None:
        raise DescError("不知道目录：要用 load() 读出来的说明才找得到黄金源文件")
    return desc.directory / desc.source.partition(":")[2]


def check_src_expect(desc: ProbeDesc, text: str) -> list[str]:
    """对黄金源文本逐条核 src_expect；返回不符的说明，空表示全符。

    先去掉 `//` 注释再数：注释里提到的 op 不能顶替真 op（那会让缺了 op 的文本也过）。
    """
    code = _COMMENT.sub("", text)
    problems = []
    for expect in desc.src_expect:
        got = len(re.findall(expect.pattern, code, re.MULTILINE))
        if got != expect.count:
            problems.append(f"src_expect「{expect.pattern}」期望 {expect.count} 个，黄金文本里有 {got} 个")
    return problems
