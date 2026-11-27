#!/usr/bin/env python3
"""探针的主机参照（纯标准库）：输入怎么生成、期望的输出是什么、小整数的 256 约束。

期望值取主机的计算，不从板上的实现里推。参照函数的签名统一为
`(desc, inputs, launch) -> {缓冲名: 期望的字节}`：`inputs` 是各 in、inout 缓冲发射前的字节，`launch` 是
这次发射的 CSR、grid 与标量实参（行距等，`launch.scalar(名)`）；只给 out、inout 缓冲出期望。参照的参数在
说明文件的 `ref_args` 里（`ref_int(desc, launch, 名)` 取：整数，或它指名的标量实参这次发射的值）。
期望可以比缓冲短：参照只管数据的前缀，缓冲声明得比数据长时，多出的尾巴是哨兵边，判卷核它与上传的字节相同
（池块取 512 的倍数，单独的哨兵缓冲离数据太远，抓不到紧挨着的越界写）。参照只看角色与长度、不看缓冲叫什么，
探针的缓冲名可以随便起。同一个探针的多次发射互不依赖，每次都从最初的输入算起（inout 在发射之间链着变要另定
合同，本版没有）。元素都是 bf16，位型小端。

**256 约束**（小整数类探针，P0a 用）：bf16 只有 8 位有效数字，256 以内的整数全部精确，再大奇数就表示
不了，结果取决于板上落到 bf16 是截断还是舍入、累加顺序，探针就把「舍入不同」当成了「写法不对」。取值
都是非负整数，任何累加顺序下部分和都不超过终值，所以核终值就够：先用整数算一遍参照，最大值超过 256
就抛 InputOutOfBound，不下结论。阈值写死，没有参数可以覆盖。
"""

from __future__ import annotations

import math
import random
import struct
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from probe_desc import Buffer, Launch, ProbeDesc

SMALL_INT_LIMIT = 256
BF16_ZERO = 0x0000
# bf16(-3.0e38)，最近偶数舍入：P5 的 kernel 整行先铺的「-inf」。整模型的 flash 用 -3.0e38 当 -inf
# （bf16 能表示，exp 之后同为 0），掩码照它写；不是真 -inf（0xff80）。
BF16_NEG_MASK = 0xFF62
P5_POSITIONS = 16  # P5 掩码一行的位置数：flash 一块的 16 个位置，kernel 里 [1, 16] 的 bf16 块（32 字节）
POISON = 0xA5  # 没有 sentinels 填充字节时，自测造证据用的底色


class InputOutOfBound(ValueError):
    """输入越界：不在说明声明的取值集合里，或让小整数的和超过 256。判卷据此退出 2、不下结论。"""


def words(data: bytes) -> tuple[int, ...]:
    """一段 bf16 字节（小端）→ 16 位字。"""
    if len(data) % 2:
        raise ValueError(f"bf16 的字节数要是偶数，给了 {len(data)}")
    return struct.unpack(f"<{len(data) // 2}H", data)


def to_bytes(values: Iterable[int]) -> bytes:
    """16 位字 → 小端字节。"""
    packed = tuple(values)
    return struct.pack(f"<{len(packed)}H", *packed)


def _float(word: int) -> float:
    return struct.unpack("<f", struct.pack("<I", word << 16))[0]


def int_to_word(value: int) -> int:
    """非负整数 → bf16 的 16 位字；只收 bf16 能精确表示的（0 到 256 全部可以）。"""
    if 0 <= value < 2**127:
        bits = struct.unpack("<I", struct.pack("<f", float(value)))[0]
        if not bits & 0xFFFF:  # float32 的低 16 位是 0，bf16 才装得下
            return bits >> 16
    raise InputOutOfBound(f"输入越界：{value} 不是 bf16 能精确表示的非负整数")


def word_to_int(word: int) -> int:
    """bf16 的 16 位字 → 非负整数；1.5、-0、无穷、NaN 都不是，抛 InputOutOfBound。"""
    value = _float(word)
    if math.isfinite(value) and value >= 0 and value == int(value) and int_to_word(int(value)) == word:
        return int(value)  # int_to_word 那一核把 -0 挡在外面：0x8000 的值也是 0，位型却不是 0
    raise InputOutOfBound(f"输入越界：0x{word:04x} 不是非负整数")


def describe(word: int) -> str:
    """给报告看的：16 位字加它的值，如 `0xff80（-inf）`。"""
    return f"0x{word:04x}（{_float(word):g}）"


def make_inputs(desc: ProbeDesc) -> dict[str, bytes]:
    """按说明里的种子与取值集合生成各 in、inout 缓冲的输入；同一份说明永远生成同样的字节。

    只用 random() 的序列（文档保证跨版本不变），不用 choice 一类可能随版本改写的算法。说明里写了 `pad` 的，
    每个缓冲只为数据那一段取随机值（与没有余量、缓冲只有数据那么长的说明生成的字节相同），末尾补零。
    """
    rng = random.Random(desc.seed)
    inputs: dict[str, bytes] = {}
    for buffer in desc.roles("in", "inout"):
        values = desc.value_sets[buffer.name]
        data = (buffer.nbytes - desc.pad_bytes) // 2
        inputs[buffer.name] = to_bytes(
            int_to_word(values[int(rng.random() * len(values))]) for _ in range(data)
        ) + bytes(desc.pad_bytes)
    return inputs


def check_inputs(desc: ProbeDesc, inputs: Mapping[str, bytes]) -> None:
    """每个 in、inout 缓冲：输入长度对、补齐的余量是零、元素都在声明的取值集合里；否则抛 InputOutOfBound。"""
    for buffer in desc.roles("in", "inout"):
        data = inputs.get(buffer.name)
        if data is None or len(data) != buffer.nbytes:
            got = "没有" if data is None else f"{len(data)} 字节"
            raise InputOutOfBound(
                f"输入越界：缓冲 {buffer.name} 的输入长度不对（说明写 {buffer.nbytes} 字节，实际{got}）"
            )
        if any(data[len(data) - desc.pad_bytes :]):
            raise InputOutOfBound(
                f"输入越界：缓冲 {buffer.name} 末尾 {desc.pad_bytes} 字节是补齐的余量，上传的该是零"
            )
        allowed = {int_to_word(value) for value in desc.value_sets[buffer.name]}
        for index, word in enumerate(words(data)):
            if word not in allowed:
                raise InputOutOfBound(
                    f"输入越界：缓冲 {buffer.name} 的元素 {index} 是 {describe(word)}，"
                    "不在说明声明的取值集合里"
                )


def _exactly(desc: ProbeDesc, who: str, roles: tuple[str, ...], count: int) -> tuple[Buffer, ...]:
    chosen = desc.roles(*roles)
    if len(chosen) != count or len({buffer.nbytes for buffer in chosen}) > 1:
        raise ValueError(
            f"{who} 要恰好 {count} 块 {'/'.join(roles)} 缓冲且长度相同，说明里是 {[b.name for b in chosen]}"
        )
    return chosen


def p0a_add(desc: ProbeDesc, inputs: Mapping[str, bytes], launch: Launch) -> dict[str, bytes]:
    """P0a：逐元素加。两块 in 缓冲、一块 out 缓冲。

    输出是两个输入按整数逐元素相加（最大值过 256 约束）再落成 bf16，只给数据的前缀（与输入一样长）；
    输入末尾若有补齐的余量（说明里的 `pad`，上传零），参照连它们一起算，输出里对应的余量是确定的零，也逐位比。
    out 缓冲可以比输入长，多出的尾巴不归参照管，判卷核它不变。比输入短就是说明写错了。
    """
    left, right = _exactly(desc, "p0a_add", ("in",), 2)
    (out,) = _exactly(desc, "p0a_add", ("out",), 1)
    if out.nbytes < left.nbytes:
        raise ValueError(f"p0a_add 的输出缓冲 {out.name} 比输入缓冲短：装不下 {left.nbytes} 字节的和")
    total = [
        word_to_int(a) + word_to_int(b)
        for a, b in zip(words(inputs[left.name]), words(inputs[right.name]), strict=True)
    ]
    if max(total) > SMALL_INT_LIMIT:
        raise InputOutOfBound(
            f"输入越界：参照的最大值 {max(total)} 超过 {SMALL_INT_LIMIT}，bf16 对它以上的整数不再全部精确"
        )
    return {out.name: to_bytes(int_to_word(value) for value in total)}


def p5_valid(launch: Launch) -> int:
    """P5 的 kernel 里 valid 的值：past_kv_cur_seq_len 这个 u32 字按 i32 读（kernel 里的 sreg 是 i32）。"""
    word = launch.past_kv_cur_seq_len
    return word - (1 << 32) if word >= 1 << 31 else word


def p5_mask(desc: ProbeDesc, inputs: Mapping[str, bytes], launch: Launch) -> dict[str, bytes]:
    """P5：运行期 valid 的掩码。

    kernel 不读任何输入，只写一行 16 个位置的 bf16 掩码：先整行铺 NEG（-3.0e38，落成 bf16 是 0xff62），
    再把前 valid 个位置铺 +0。valid 是 CSR 的 past_kv_cur_seq_len 字按 i32 读（kernel 里是
    `cwx.sreg past_seq_len`，不做运算；cur_seq_len 不读）：1 到 16 放开前 valid 个；超过 16 夹到整行
    （整模型里非末块的用法）；负数（u32 字 >= 2**31）当 0 个，一个位置也不放开（calt 把运行时
    valid <= 0 落成 exec = 0 的空操作）。past_kv_cur_seq_len 不能是 0（守卫 bad_csr），valid = 0 本身
    发不出去，探针用负数这条路验同一个空操作。说明里只有一块 out 缓冲（没有 in、inout，至少 32 字节）；
    只给数据的前缀，一行 32 字节，其后判卷核不变。
    """
    reads = desc.roles("in", "inout")
    if reads:
        raise ValueError(f"p5_mask 的 kernel 不读输入，说明里却有 in、inout 缓冲 {[b.name for b in reads]}")
    (out,) = _exactly(desc, "p5_mask", ("out",), 1)
    if out.nbytes < 2 * P5_POSITIONS:
        raise ValueError(
            f"p5_mask 的输出缓冲 {out.name} 装不下一行 {P5_POSITIONS} 个位置"
            f"（{out.nbytes} 字节，要至少 {2 * P5_POSITIONS}）"
        )
    opened = min(max(p5_valid(launch), 0), P5_POSITIONS)
    return {out.name: to_bytes(BF16_ZERO if j < opened else BF16_NEG_MASK for j in range(P5_POSITIONS))}


def p5_label(launch: Launch) -> str:
    valid = p5_valid(launch)
    if valid < 0:
        return f"valid = {valid}，当 0 个"
    return f"valid = {valid}" + ("，夹到整行" if valid > P5_POSITIONS else "")


def ref_int(desc: ProbeDesc, launch: Launch, name: str) -> int:
    """说明文件 `ref_args` 里的参数 name：写的是整数就是它，写的是标量实参名就取这次发射里那个标量的值。"""
    given = dict(desc.ref_args)
    if name not in given:
        raise ValueError(f"说明文件的 ref_args 里没有 {name}（参照 {desc.reference} 要它）")
    text = given[name]
    if text.isdigit():
        return int(text)
    try:
        return launch.scalar(text)
    except KeyError:
        raise ValueError(f"ref_args 的 {name} 指名标量实参 {text}，这次发射的 scalars 里没有它的值") from None


def strided_gather(desc: ProbeDesc, inputs: Mapping[str, bytes], launch: Launch) -> dict[str, bytes]:
    """运行期行距的 DDR → L1B 搬数（只搬、不算）：源按行距取行，紧凑地写出去。

    一块 in 缓冲 x（行主序的 bf16，行与行相隔 `stride` 个元素）、一块 out 缓冲 y（紧凑的 rows × cols）。
    `ref_args`：`rows`、`cols`（整数）、`stride`（整数，或行距标量实参的名字）。y[r][c] = x[r × stride + c]：
    行距等于行宽是紧凑基线，行距不是行宽的整倍数照取，行距 0 是只读广播（每一行都是 x 的第一行），行距比行宽小
    是相邻行重叠的窗口。纯搬运：任何一位不同都是错，没有 256 约束，也不要求是整数。
    只给数据的前缀（y 的 rows × cols 个元素），缓冲声明得比它长时多出的尾巴判卷核不变。
    """
    (src,) = _exactly(desc, "strided_gather", ("in",), 1)
    (dst,) = _exactly_out(desc, "strided_gather")
    rows, cols, stride = (ref_int(desc, launch, name) for name in ("rows", "cols", "stride"))
    if rows < 1 or cols < 1 or stride < 0:
        raise ValueError(f"strided_gather 的 rows、cols 要 ≥ 1、stride 要 ≥ 0：{rows}、{cols}、{stride}")
    need = ((rows - 1) * stride + cols) * 2
    if need > src.nbytes:
        raise InputOutOfBound(
            f"输入越界：行距 {stride}（{rows} 行 × {cols} 列）要源缓冲 {src.name} 至少 {need} 字节，"
            f"说明里只有 {src.nbytes} 字节"
        )
    if dst.nbytes < rows * cols * 2:
        raise ValueError(f"strided_gather 的输出缓冲 {dst.name} 装不下 {rows} × {cols} 个元素")
    data = inputs[src.name]
    out = bytearray()
    for row in range(rows):
        start = row * stride * 2
        out += data[start : start + cols * 2]
    return {dst.name: bytes(out)}


def _exactly_out(desc: ProbeDesc, who: str) -> tuple[Buffer, ...]:
    return _exactly(desc, who, ("out",), 1)


def strided_gather_label(desc: ProbeDesc, launch: Launch) -> str:
    return f"行距 {ref_int(desc, launch, 'stride')} 个元素（{ref_int(desc, launch, 'stride') * 2} 字节）"


PAGE = 4096  # DDR → L1B 的 4 KB 边界（步骤 ③ 的 c 组用）
LINE = 64  # 64 B 对齐


def crossing_rows(src: int, stride_bytes: int, width_bytes: int, rows: int) -> int:
    """「64 B 对齐起点加行宽跨过 4 KB 边界」的行数：步骤 ③ 的 c 组按它判这一组有没有效。

    第 r 行从 `src + r × stride_bytes` 起，起点先向下对齐到 64 B，再往后数行宽，若越过所在 4 KB 页的末尾
    （恰好到边界不算）就是跨界的一行。例：行宽 128 B、行距 192 B、源缓冲在页边界上，第 21 行从 4032 起、
    到 4160，跨界。纯算术，驱动写行距表与判卷对账都用它。
    """
    count = 0
    for row in range(rows):
        start = src + row * stride_bytes
        aligned = start - start % LINE
        if aligned % PAGE + width_bytes > PAGE:
            count += 1
    return count


REFERENCES: dict[str, Callable[[ProbeDesc, Mapping[str, bytes], Launch], dict[str, bytes]]] = {
    "p0a_add": p0a_add,
    "p5_mask": p5_mask,
    "strided_gather": strided_gather,
}


#: 参照知道两个 CSR 字怎么换算成这个探针关心的量时，给报告里每次发射的那一行多写一句（P5 的 valid）。
LABELS: dict[str, Callable[[ProbeDesc, Launch], str]] = {
    "p5_mask": lambda desc, launch: p5_label(launch),
    "strided_gather": strided_gather_label,
}


def launch_label(desc: ProbeDesc, launch: Launch) -> str:
    """给报告看的这次发射：两个 CSR 字，加上参照换算出的量（有就写）。"""
    text = f"csr {launch.cur_seq_len} {launch.past_kv_cur_seq_len}"
    if launch.grid != (1, 1, 1):
        text += f"，grid {launch.grid[0]} {launch.grid[1]} {launch.grid[2]}"
    if launch.scalars:
        text += "，" + " ".join(f"{name}={value}" for name, value in launch.scalars)
    extra = LABELS.get(desc.reference)
    return text if extra is None else f"{text}，{extra(desc, launch)}"


def expected_outputs(desc: ProbeDesc, inputs: Mapping[str, bytes], launch: Launch) -> dict[str, bytes]:
    """说明里 `reference` 指名的参照，算这次发射后 out、inout 缓冲该有的字节；先核输入合同。"""
    check_inputs(desc, inputs)
    if desc.reference not in REFERENCES:
        raise ValueError(f"probe_refs 里没有参照 {desc.reference!r}（有：{' '.join(REFERENCES)}）")
    return REFERENCES[desc.reference](desc, inputs, launch)


def reference_closure(
    desc: ProbeDesc, addresses: Mapping[str, int], scalars: Callable[[Any], Mapping[str, int]] | None = None
) -> Callable[[Any], None]:
    """假后端的参考闭包：这个探针的 kernel 在主机上的样子（假后端不执行真 ELF，按 ELF 的哈希认它）。

    闭包按 layout 的池地址（`addresses`：缓冲名 → 地址）读 in、inout 缓冲此刻的内容，用 `expected_outputs`
    算这次发射（CSR 取自 `mem.csr()`）该有的输出，只把参照给的前缀写回 out、inout 缓冲的地址；其余的字节
    （尾巴、哨兵）一个不动，与真 kernel 一样。`mem` 要有 `read(addr, n)`、`write(addr, data)`、`csr()`，假后端
    给闭包的 mem 就有这三个。读到的输入过不了参照的核对（取值越界）就抛，假后端把它报成作业级故障。
    参照要标量实参（行距等）时给 `scalars(mem)`：从参数寄存器里把这次发射的标量读出来（名字 → 值），与真
    kernel 读它们的方式一样；不给就当没有标量。
    """
    from probe_desc import Launch  # 同目录的兄弟：这里才要，模块顶上只在类型检查时引

    def run(mem: Any) -> None:
        cur_seq_len, past_kv_cur_seq_len = mem.csr()
        inputs = {b.name: mem.read(addresses[b.name], b.nbytes) for b in desc.roles("in", "inout")}
        values = tuple((scalars(mem) if scalars is not None else {}).items())
        outputs = expected_outputs(desc, inputs, Launch(cur_seq_len, past_kv_cur_seq_len, scalars=values))
        for name, data in outputs.items():
            mem.write(addresses[name], data)

    return run
