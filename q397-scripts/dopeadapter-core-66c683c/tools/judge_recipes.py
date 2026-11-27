"""K 类判卷的「做法」：每个 kernel 的输入长度、有效前缀、参照、输入合同（`judge_eager_k1.py` 用）。

只用标准库（f32 加的参照要核心的硬件位精确模型 `dopeadapter.hwf32`，用到才 import）；
`python3 -I` 下要与同目录的 judge_eager_common.py 一起带走。判卷**自己独立算参照**，不调 triton-dope
的东西：两边各算一份，对不上才看得出谁错（`.want` 是驱动存的那一份，`check_inputs` 拿它对判卷自己的）。

计划文件顶层的 `kernel` 决定用哪一种做法；`driver` 段给这个 kernel 的固定参数。登记的 kernel：

- `add_bf16`（`add_block`、`add_grid`、`add_masked`，以及没登记的：②a 的 vadd、②b 与 ④ 的探针）：bf16；
  `.in0`、`.in1` 各 n 个 bf16；c 的有效前缀 2n 字节；参照是 bf16 加（f32 相加舍入到最近偶数、再舍入到 bf16）；
- `add_f32`（`add_masked_f32`）：f32；`.in0`、`.in1` 各 n 个 f32；有效前缀 4n；参照是
  `dopeadapter.hwf32.hw_add` 逐元素（KS1 的 VU 在 f32 上不是 IEEE，不能拿主机的 float 比）；
- `splat`：f32；`.in0`、`.in1` 是空文件；有效前缀 4 × ((行数 − 1) × stride_row + cols)；参照是每行 cols 个
  `f32_val` 的位型，行间空隙保持哨兵字节；
- `broadcast`（`broadcast_kernel`）：bf16；`.in0` 是 M × N 个 bf16（x，不参与结果），`.in1` 是 N 个（y）；
  有效前缀 2 × M × N；参照 c[m × N + n] = y[n]；
- `where`（`where_kernel`）：f32；`.in0` 是 B 个字节（条件，每个 0 或 1），`.in1` 是 B × B 个 f32；
  有效前缀 4 × B × B；参照 c[x × B + y] = cond[y] ? a[x × B + y] : +0.0。

固定参数（计划的 `driver` 段，缺了用括号里的缺省）：`splat` 的 `cols`（必给）；
`broadcast_kernel` 的 `m`（32）、`n`（64）；`where_kernel` 的 `block`（32）。`splat` 的标量
`f32_val`（f32 位型）与 `stride_row`（行距，元素个数，不小于 cols）在 case 的 `scalars` 里；
行数 = elements ÷ cols，grid 是 (行数 ÷ 2, 1, 1)。dtype 取上面的，计划里的 `dtype` 与它不符是计划写错
（BLOCKED precondition）；没登记的 kernel 只收 bf16。case 的 `extent` 要放得下有效前缀。

`build_shape` 回一个 Shape：`size_of(后缀)`（证据文件该有几个字节：in0、in1、want、out）、`valid`、
`reference(in0, in1)`、`operand_problems`（输入合同：算术的 case 要有限、非次正规）、`operand_floats`（t1 的
「小整数」合同看的浮点操作数）、`diff_note`（第一处不同，按这个 kernel 的元素宽度写）。
"""

from __future__ import annotations

import struct
import sys
from dataclasses import dataclass
from pathlib import Path

# python3 -I 不把脚本所在目录放进 sys.path：自己加，只加本目录，加在最后（标准库先找）。
sys.path.append(str(Path(__file__).resolve().parent))
import judge_eager_common as common  # noqa: E402

Problem = common.Problem

KIND_OF_KERNEL = {
    "add_block": "add_bf16",
    "add_grid": "add_bf16",
    "add_masked": "add_bf16",
    "add_masked_f32": "add_f32",
    "splat": "splat",
    "broadcast_kernel": "broadcast",
    "where_kernel": "where",
}
DEFAULT_KIND = "add_bf16"  # 没登记的 kernel：bf16 逐元素加（②a、②b、④ 一直是这样）
KIND_DTYPE = {"add_bf16": "bf16", "add_f32": "f32", "splat": "f32", "broadcast": "bf16", "where": "f32"}
ROWS_PER_PROGRAM = 2  # splat 每个 program 写两行（kernel 里写死）


class RecipeError(ValueError):
    """case 与 kernel 的做法对不上：计划写错了（用法类的毛病，BLOCKED precondition）。"""


def kind_of(kernel: str) -> str:
    return KIND_OF_KERNEL.get(kernel, DEFAULT_KIND)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RecipeError(message)


# ---- 字节 ↔ 元素 ----


def _words32(data: bytes) -> list[int]:
    return list(struct.unpack(f"<{len(data) // 4}I", data))


def _f32_value(word: int) -> float:
    return struct.unpack("<f", struct.pack("<I", word))[0]


def _f32_class(word: int) -> str:
    """f32 位型的种类：normal、zero、subnormal、inf、nan。"""
    exponent, mantissa = (word >> 23) & 0xFF, word & 0x7FFFFF
    if exponent == 0xFF:
        return "nan" if mantissa else "inf"
    if exponent == 0:
        return "subnormal" if mantissa else "zero"
    return "normal"


def _word_diff(label: str, got: bytes, want: bytes, width: int) -> str:
    """两段字节按 width 字节一个元素，第一处不同的说明。"""
    if len(got) != len(want):
        return f"{label} 长度不对：{len(got)} 字节，要 {len(want)}"
    if width == 2:
        return common.first_diff(label, got, want)
    fmt = {4: "I"}[width]
    pairs = list(
        zip(
            struct.unpack(f"<{len(got) // width}{fmt}", got),
            struct.unpack(f"<{len(want) // width}{fmt}", want),
            strict=True,
        )
    )
    index = next(i for i, (x, y) in enumerate(pairs) if x != y)
    count = sum(x != y for x, y in pairs)
    return (
        f"{label} 首个不同：下标 {index}，设备 0x{pairs[index][0]:08x}，期望 0x{pairs[index][1]:08x}"
        f"（共 {count}/{len(pairs)} 个元素不同）"
    )


def _float_operand_problems(name: str, dtype: str, operands: list[bytes]) -> list[Problem]:
    """判分的 case 的浮点输入要是有限的非次正规值（0 可以）：不是，对错就不能比（设备可能刷零），不下结论。"""
    if dtype == "bf16":
        return common.operand_problems(name, *operands)
    odd = sorted({_f32_class(w) for data in operands for w in _words32(data)} - {"normal", "zero"})
    if not odd:
        return []
    why = f"输入越界：case {name} 的操作数里有 {'、'.join(odd)}（关口约定有限、非次正规的 f32）；不下结论"
    return [common.block("precondition", why)]


# ---- 做法 ----


@dataclass(frozen=True)
class Shape:
    """一个 case 在这个 kernel 的做法下的长度、参照与合同。子类实现 `reference` 与输入合同。"""

    kind: str
    dtype: str
    in0: int
    in1: int
    valid: int
    fill: int

    @property
    def width(self) -> int:
        return 2 if self.dtype == "bf16" else 4

    def size_of(self, suffix: str) -> int | None:
        """证据文件 `<case>.<后缀>` 该有几个字节；认不得的后缀回 None。"""
        return {"in0": self.in0, "in1": self.in1, "want": self.valid, "out": self.valid}.get(suffix)

    def reference(self, first: bytes, second: bytes) -> bytes:
        raise NotImplementedError

    def operand_problems(self, name: str, first: bytes, second: bytes) -> list[Problem]:
        raise NotImplementedError

    def operand_floats(self, first: bytes, second: bytes) -> list[list[float]]:
        """t1（小整数）合同看的浮点操作数，每个操作数一串值。"""
        raise NotImplementedError

    def reference_problem(self, name: str, first: bytes, second: bytes, want: bytes) -> Problem | None:
        """驱动存的参照要与判卷自己算的逐位相同；对不上，两份参照谁对说不清。"""
        ref = self.reference(first, second)
        if ref == want:
            return None
        what = "torch CPU 结果" if self.kind == "add_bf16" else "驱动存的参照结果"
        why = self.diff_note(f"case {name} 的{what}与判卷自己算的参照", want, ref)
        return common.broken(f"{why}；两份参照对不上，不下结论")

    def diff_note(self, label: str, got: bytes, want: bytes) -> str:
        return _word_diff(label, got, want, self.width)


@dataclass(frozen=True)
class _AddBf16(Shape):
    def reference(self, first, second):
        return common.pack_words(
            common.bf16_add_words(common.unpack_words(first), common.unpack_words(second))
        )

    def operand_problems(self, name, first, second):
        return common.operand_problems(name, first, second)

    def operand_floats(self, first, second):
        return [[common._TO_FLOAT[w] for w in common.unpack_words(data)] for data in (first, second)]


@dataclass(frozen=True)
class _AddF32(Shape):
    def reference(self, first, second):
        try:
            from dopeadapter import hwf32
        except ImportError as error:
            raise common.ReferenceUnavailable(
                f"f32 加的参照要核心的硬件位精确模型（dopeadapter.hwf32），判卷环境里 import 不了：{error}"
            ) from error
        pairs = zip(_words32(first), _words32(second), strict=True)
        return struct.pack(f"<{len(first) // 4}I", *(hwf32.hw_add(a, b) for a, b in pairs))

    def operand_problems(self, name, first, second):
        return _float_operand_problems(name, "f32", [first, second])

    def operand_floats(self, first, second):
        return [[_f32_value(w) for w in _words32(data)] for data in (first, second)]


@dataclass(frozen=True)
class _Splat(Shape):
    cols: int = 0
    rows: int = 0
    stride: int = 0
    value: int = 0

    def reference(self, first, second):
        row = struct.pack("<I", self.value) * self.cols + bytes([self.fill]) * (4 * (self.stride - self.cols))
        return (row * self.rows)[: self.valid]

    def operand_problems(self, name, first, second):
        return []

    def operand_floats(self, first, second):
        return []


@dataclass(frozen=True)
class _Broadcast(Shape):
    m: int = 0

    def reference(self, first, second):
        return second * self.m

    def operand_problems(self, name, first, second):
        return _float_operand_problems(name, "bf16", [first, second])

    def operand_floats(self, first, second):
        return [[common._TO_FLOAT[w] for w in common.unpack_words(data)] for data in (first, second)]


@dataclass(frozen=True)
class _Where(Shape):
    block: int = 0

    def reference(self, first, second):
        out = bytearray(4 * self.block * self.block)
        for x in range(self.block):
            for y in range(self.block):
                if first[y]:
                    at = 4 * (x * self.block + y)
                    out[at : at + 4] = second[at : at + 4]
        return bytes(out)

    def operand_problems(self, name, first, second):
        problems: list[Problem] = []
        if odd := sorted({byte for byte in first if byte > 1}):
            why = f"case {name} 的条件字节里有 {odd}（bool 张量一元素一字节，只许 0 或 1）"
            problems.append(common.block("precondition", f"输入越界：{why}；不下结论"))
        return problems + _float_operand_problems(name, "f32", [second])

    def operand_floats(self, first, second):
        return [[_f32_value(w) for w in _words32(second)]]


def _int_hint(hint: dict, key: str, kernel_kind: str, default: int | None = None) -> int:
    value = hint.get(key, default)
    if type(value) is not int or value <= 0:
        raise RecipeError(f"{kernel_kind} 要计划文件 driver 段的 {key}（正整数），是 {value!r}")
    return value


def build_shape(
    kind: str,
    *,
    name: str,
    elements: int,
    extent: int,
    scalars: dict[str, int],
    grid: tuple[int, int, int],
    hint: dict,
    fill: int,
) -> Shape:
    """这个 case 在 `kind` 做法下的 Shape；case 与做法对不上抛 RecipeError。"""
    _require(elements > 0, f"case {name} 的 elements 要是正整数，是 {elements}")
    dtype = KIND_DTYPE[kind]
    width = 2 if dtype == "bf16" else 4
    shape: Shape
    if kind in ("add_bf16", "add_f32"):
        n = width * elements
        cls = _AddBf16 if kind == "add_bf16" else _AddF32
        shape = cls(kind=kind, dtype=dtype, fill=fill, in0=n, in1=n, valid=n)
    elif kind == "splat":
        cols = _int_hint(hint, "cols", "splat")
        _require(
            elements % cols == 0,
            f"splat：case {name} 的 elements {elements} 要是 cols {cols} 的整倍数（行数 = elements ÷ cols）",
        )
        rows = elements // cols
        _require(
            tuple(grid) == (rows // ROWS_PER_PROGRAM, 1, 1) and rows % ROWS_PER_PROGRAM == 0,
            f"splat：case {name} 的 grid 要是 (行数 ÷ {ROWS_PER_PROGRAM}, 1, 1) = "
            f"({rows // ROWS_PER_PROGRAM}, 1, 1)，计划里是 {tuple(grid)}",
        )
        _require(
            "f32_val" in scalars and "stride_row" in scalars,
            f"splat：case {name} 的标量要有 f32_val 与 stride_row，计划里是 {sorted(scalars)}",
        )
        stride = scalars["stride_row"]
        _require(stride >= cols, f"splat：case {name} 的 stride_row {stride} 要不小于 cols {cols}")
        shape = _Splat(
            kind=kind,
            dtype=dtype,
            fill=fill,
            in0=0,
            in1=0,
            valid=4 * ((rows - 1) * stride + cols),
            cols=cols,
            rows=rows,
            stride=stride,
            value=scalars["f32_val"] & 0xFFFFFFFF,
        )
    elif kind == "broadcast":
        m, n = _int_hint(hint, "m", "broadcast_kernel", 32), _int_hint(hint, "n", "broadcast_kernel", 64)
        _require(
            elements == m * n,
            f"broadcast_kernel：case {name} 的 elements 要恰是 M × N = {m} × {n}，是 {elements}",
        )
        shape = _Broadcast(kind=kind, dtype=dtype, fill=fill, in0=2 * m * n, in1=2 * n, valid=2 * m * n, m=m)
    else:
        block = _int_hint(hint, "block", "where_kernel", 32)
        _require(
            elements == block * block,
            f"where_kernel：case {name} 的 elements 要恰是 BLOCK × BLOCK = {block} × {block}，是 {elements}",
        )
        shape = _Where(
            kind=kind,
            dtype=dtype,
            fill=fill,
            in0=block,
            in1=4 * block * block,
            valid=4 * block * block,
            block=block,
        )
    _require(
        extent >= shape.valid,
        f"case {name} 的 extent {extent} 放不下 {shape.valid} 字节的输出（c 的有效前缀）",
    )
    return shape
