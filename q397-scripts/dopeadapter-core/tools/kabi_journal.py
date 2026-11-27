"""发射日志 v2（kabi）的结构核对与守卫规则的独立复核（只用标准库；判卷脚本与驱动共用）。

日志的格式以设备层发射日志的模块文档（`crates/eager/src/journal.rs`）为准，这里只读它的这些东西：

- `in.txt`：`seq`、`kernel`、`form`（恒为 `K`）、`grid`、两行 `csr`、`submitted_unix_ns`、`elf_hash`（两个
  `0x` 加小写十六进制）、`kernel_id`、`expansion`（`single`｜`per_program`）、
  `allow_pending`（`yes`｜`no`：这次发射放行 pending 构造的开关开着没有，设备级的与
  这次发射自带的取「或」之后的结果）、`jobs`、每个实参一行 `arg <序号> <种类> <名字> <值>`（`ptr` 的值是
  地址，空一格再写求值后的 extent；种类 `ptr`、`i32`、`u32`、`i64`、`f32`，`f32` 写位型）、每个发射字一行
  `launch <角色> <值>`、第一个作业的寄存器写表 `kabi_write <块内偏移> <值>`（`R_ID` 在前）、
  `abi_file abi.txt <字节数>`；发给 chip k（k ≠ 0）的发射在 `jobs` 之后多一行 `chip <k>`
  （chip0 的没有这一行），这时 `arg` 里的指针值仍是 CCU 视角的地址（写进参数寄存器的那个，
  芯粒号不在里面），所以下面的取值复核照常适用；
- `abi.txt`：ABI 记录 v2 原文：`dope_abi 2`、`form K`、`kernel`、`kernel_id`、
  `expansion`、`elf_hash`、`arg`（指针 `arg <序号> ptr <名字> <访问> <extent 表达式>`，整数
  `arg <序号> <种类> <名字> [stride <元素字节数>…]`）、`launch <角色>`；
  （旧日志里 `in.txt` 有 `captable` 行、`abi.txt` 有 `captable`、`constructs` 行：能力表
  不再维护、现在不再写，读到照收、忽略，有没有都不影响结构核对）
- `out.txt`：`result`、`jobs_done`、`device_ns`、`code`、`message`（判卷框架读，见 judge_eager_common.py）。

两件事分开：

- `structure_problems` 查日志写得全不全、前后自不自洽（键缺了、重了、两处对不上，是日志写坏了或被改过）；
- `contract_violations` 按设备层守卫与 kabi 编码的规则独立复核一次发射的取值（该被守卫拒的有没有漏进设备，
  写表是不是由本次实参编出来的）：违反了是 `contract_violation`，不是证据不全。结构不全的不来这里。
"""

from __future__ import annotations

import re
from typing import Any

R_ID_OFFSET = 0x11B4  # kabi 的 `R_ID` 寄存器在参数块里的偏移；第 k 个参数字在 0x11BC + 4k
P0_OFFSET = 0x11BC
MAX_WORDS = 70
POOL_FLOOR = 0x0A20_0000  # kabi 指针的下界（DDR 起点之下是别的东西）
PTR_END = 1 << 38  # kabi 指针字装「字节地址右移 6」，到 2^38
U32 = 1 << 32
U64_MAX = (1 << 64) - 1
INT_KINDS = ("i32", "u32", "i64")
KINDS = (*INT_KINDS, "f32")
ROLES = (
    "program_id_x",
    "program_id_y",
    "program_id_z",
    "num_programs_x",
    "num_programs_y",
    "num_programs_z",
)
ACCESS = ("r", "w", "rw")


class JournalError(ValueError):
    """日志里有读不出的东西（数写不对、表达式写不对）：证据写坏了，不是守卫漏了。"""


def number(text: str) -> int:
    """`0x` 加十六进制，或十进制（可带负号）；别的写法抛 JournalError。"""
    text = text.strip()
    try:
        return int(text, 16) if text.lower().startswith("0x") else int(text, 10)
    except ValueError:
        raise JournalError(f"不是数：{text!r}") from None


# ---- extent 表达式 ----

_TOKEN = re.compile(r"\(|\)|[^\s()]+")
_BINARY = ("add", "sub", "mul", "min", "max", "ceildiv")


class _Worst(Exception):
    """表达式里出现负的实参或除数为 0：整个表达式取 u64 上限（都往最坏处算，守卫会报 out_of_bounds）。"""


def _expression(
    tokens: list[str], at: int, args: dict[int, int], grid: tuple[int, int, int]
) -> tuple[int, int]:
    """从 tokens[at] 起读一个表达式，回（值，下一个位置）；值不夹，用任意精度整数（设备层用 128 位）。"""
    if at >= len(tokens):
        raise JournalError("extent 表达式没写完")
    head = tokens[at]
    if head != "(":
        return number(head), at + 1
    op = tokens[at + 1] if at + 1 < len(tokens) else ""
    at += 2
    if op == "arg":
        index = number(tokens[at])
        if index not in args:
            raise JournalError(f"extent 表达式里的 (arg {index}) 不是整数实参")
        if args[index] < 0:
            raise _Worst
        value = args[index]
        at += 1
    elif op == "grid":
        axis = "xyz".find(tokens[at]) if len(tokens[at]) == 1 else -1
        if axis < 0:
            raise JournalError(f"(grid {tokens[at]}) 的分量要是 x、y 或 z")
        value, at = grid[axis], at + 1
    elif op in _BINARY:
        left, at = _expression(tokens, at, args, grid)
        right, at = _expression(tokens, at, args, grid)
        if op == "add":
            value = left + right
        elif op == "sub":
            value = left - right
        elif op == "mul":
            value = left * right
        elif op == "min":
            value = min(left, right)
        elif op == "max":
            value = max(left, right)
        else:
            if right == 0:
                raise _Worst
            value = -(-left // right)
    elif op == "alignup":
        inner, at = _expression(tokens, at, args, grid)
        unit = number(tokens[at])
        if unit <= 0:
            raise JournalError("alignup 的单位要是正整数")
        value, at = -(-inner // unit) * unit, at + 1
    else:
        raise JournalError(f"extent 表达式里不认识的 {op!r}")
    if at >= len(tokens) or tokens[at] != ")":
        raise JournalError("extent 表达式的括号对不上")
    return value, at + 1


def evaluate_extent(text: str, args: dict[int, int], grid: tuple[int, int, int]) -> int | None:
    """按设备层的规则求 extent 表达式：夹到 [0, u64 上限]；有负的实参或除数为 0 取上限。

    `whole data`（数据相关的整块读）回 None（范围取到缓冲末尾）；旧证据里的裸 `whole`
    （2026-11-01 拒收之前照收过）同样回 None。
    """
    text = text.strip()
    if text.split() in (["whole"], ["whole", "data"]):
        return None
    tokens = _TOKEN.findall(text)
    try:
        value, end = _expression(tokens, 0, args, grid)
    except _Worst:
        return U64_MAX
    if end != len(tokens):
        raise JournalError(f"extent 表达式后面还有多余的东西：{text!r}")
    return min(max(value, 0), U64_MAX)


# ---- 日志与记录里的行 ----


def _values(pairs: list[tuple[str, str]], key: str) -> list[str]:
    return [rest for name, rest in pairs if name == key]


def _single(pairs: list[tuple[str, str]], key: str) -> str | None:
    values = _values(pairs, key)
    return values[0] if len(values) == 1 else None


def _numbers(text: str) -> list[int] | None:
    try:
        return [number(word) for word in text.split()]
    except JournalError:
        return None


def _hashes(text: str) -> tuple[int, int] | None:
    parts = text.split()
    if len(parts) != 2 or not all(re.fullmatch(r"(0[xX])?[0-9a-fA-F]{1,16}", part) for part in parts):
        return None
    return int(parts[0], 16), int(parts[1], 16)


def entry_args(launch: Any) -> list[dict[str, Any]]:
    """in.txt 里的实参：序号、种类、名字、值（指针是地址，另有求出来的 extent 字节数）。"""
    found = []
    for rest in _values(launch.entry, "arg"):
        parts = rest.split()
        if len(parts) < 4:
            raise JournalError(f"in.txt 的 arg 行要写「arg <序号> <种类> <名字> <值>」：{rest!r}")
        item: dict[str, Any] = {"index": number(parts[0]), "kind": parts[1], "name": parts[2]}
        item["value"] = number(parts[3])
        if parts[1] == "ptr":
            if len(parts) != 5:
                raise JournalError(f"in.txt 里指针实参要写「地址 extent」：{rest!r}")
            item["extent"] = number(parts[4])
        found.append(item)
    return found


def record_args(launch: Any) -> list[dict[str, Any]]:
    """abi.txt（记录 v2）里的实参：序号、种类、名字。

    指针另有访问方式与 extent 表达式，整数另有 `stride` 尾项（元素字节数）。
    """
    found = []
    for rest in _values(launch.abi, "arg"):
        parts = rest.split()
        if len(parts) < 3:
            raise JournalError(f"abi.txt 的 arg 行写得不全：{rest!r}")
        item: dict[str, Any] = {"index": number(parts[0]), "kind": parts[1], "name": parts[2], "strides": ()}
        if parts[1] == "ptr":
            if len(parts) < 5 or parts[3] not in ACCESS:
                raise JournalError(f"abi.txt 里指针实参要写「访问（r｜w｜rw） extent 表达式」：{rest!r}")
            item["access"] = parts[3]
            item["extent"] = rest.split(None, 4)[4]
        elif parts[1] in KINDS:
            if len(parts) > 3:
                if parts[3] != "stride" or len(parts) < 5 or parts[1] == "f32":
                    raise JournalError(f"abi.txt 里标量实参后面只许是 stride 尾项（f32 不许）：{rest!r}")
                item["strides"] = tuple(number(word) for word in parts[4:])
        else:
            raise JournalError(f"abi.txt 里实参的种类 {parts[1]!r} 不认识")
        found.append(item)
    return found


def launch_values(launch: Any) -> list[tuple[str, int]]:
    """in.txt 里的发射字：（角色，值）；次序即字表次序。"""
    pairs = []
    for rest in _values(launch.entry, "launch"):
        parts = rest.split()
        if len(parts) != 2:
            raise JournalError(f"in.txt 的 launch 行要写「launch <角色> <值>」：{rest!r}")
        pairs.append((parts[0], number(parts[1])))
    return pairs


def kabi_writes(launch: Any) -> list[tuple[int, int]]:
    """in.txt 里第一个作业的写表：（块内偏移，值）；`R_ID` 在前。"""
    writes = []
    for rest in _values(launch.entry, "kabi_write"):
        parts = rest.split()
        if len(parts) != 2:
            raise JournalError(f"in.txt 的 kabi_write 行要写「kabi_write <偏移> <值>」：{rest!r}")
        writes.append((number(parts[0]), number(parts[1])))
    return writes


def encode_words(args: list[dict[str, Any]], launch: list[tuple[str, int]]) -> list[int]:
    """kabi 的参数字：指针一个字（地址右移 6），i32、u32、f32 一个字，i64 两个，发射字殿后。

    i64 的低半原样、高半写 0：值要小于 2^32，越界的由 contract_violations 另报 scalar_out_of_range。
    """
    words: list[int] = []
    for arg in args:
        value = arg["value"]
        if arg["kind"] == "ptr":
            words.append((value >> 6) & (U32 - 1))
        elif arg["kind"] == "i64":
            words += [value & (U32 - 1), 0]
        else:
            words.append(value & (U32 - 1))
    return words + [value & (U32 - 1) for _, value in launch]


# ---- 结构 ----


def chip_of(launch: Any) -> int:
    """这次发射在哪颗芯粒上：`chip` 行的值，没有这一行是 chip0。

    结构不对（多行、不是数）由 structure_problems 报。
    """
    text = _single(launch.entry, "chip")
    return int(text) if text is not None and text.isdigit() else 0


def structure_problems(launch: Any) -> list[str]:
    """in.txt 与 abi.txt 的结构：不合的是日志写坏了或被改过，不是守卫漏了（取值违反归 contract_violations）。

    - 每个单值键恰好一行：in.txt 的 form、grid、elf_hash、kernel_id、expansion、allow_pending、
      jobs、abi_file；`chip` 至多一行，是不小于 1 的十进制整数（chip0 的发射不写它）；
      abi.txt 的 form、kernel、kernel_id、expansion、elf_hash，第一条有效行是
      dope_abi 且只有一行；csr 恰两行；旧日志里的 captable、constructs 行照收、忽略；
    - grid 三个数；elf_hash 两个哈希；
    - 两处的 form、kernel_id、expansion、elf_hash 一致；abi_file 记的字节数等于
      abi.txt 的实际字节数；实参行写得全、两处个数相同；发射字的角色两处一样；写表至少有 `R_ID` 一行。

    不抛。
    """
    bad: list[str] = []
    abi, entry = launch.abi, launch.entry
    if not abi or abi[0][0] != "dope_abi":
        bad.append(f"abi.txt 的第一条有效行不是 dope_abi（是 {abi[:1]}）")
    elif (versions := len(_values(abi, "dope_abi"))) != 1:
        bad.append(f"abi.txt 里 dope_abi 有 {versions} 行，要恰好 1 行")
    for name, pairs, keys in (
        (
            "in.txt",
            entry,
            (
                "form",
                "grid",
                "elf_hash",
                "kernel_id",
                "expansion",
                "allow_pending",
                "jobs",
                "abi_file",
            ),
        ),
        ("abi.txt", abi, ("form", "kernel", "kernel_id", "expansion", "elf_hash")),
    ):
        for key in keys:
            if (count := len(_values(pairs, key))) != 1:
                bad.append(f"{name} 里 {key} 有 {count} 行，要恰好 1 行")
    csr = _values(entry, "csr")
    if len(csr) != 2:
        bad.append(f"in.txt 里 csr 有 {len(csr)} 行，要两行")
    elif any(len(rest.split()) != 2 or _numbers(rest.split()[1]) is None for rest in csr):
        bad.append(f"in.txt 的 csr 行要写「csr <名字> <数>」：{csr}")
    for name, pairs in (("in.txt", entry),):
        if (grid := _single(pairs, "grid")) is not None and len(_numbers(grid) or []) != 3:
            bad.append(f"{name} 的 grid 要三个数，写的是 {grid!r}")
    for name, pairs in (("in.txt", entry), ("abi.txt", abi)):
        if (text := _single(pairs, "elf_hash")) is not None and _hashes(text) is None:
            bad.append(f"{name} 的 elf_hash 要写两个哈希，写的是 {text!r}")
        if (text := _single(pairs, "kernel_id")) is not None and not re.fullmatch(
            r"0[xX][0-9a-fA-F]{1,8}", text
        ):
            bad.append(f"{name} 的 kernel_id 要写 0x 开头的十六进制，写的是 {text!r}")
        if (text := _single(pairs, "expansion")) is not None and text not in ("single", "per_program"):
            bad.append(f"{name} 的 expansion 要写 single 或 per_program，写的是 {text!r}")
    if (text := _single(entry, "allow_pending")) is not None and text not in ("yes", "no"):
        bad.append(f"in.txt 的 allow_pending 要写 yes 或 no，写的是 {text!r}")
    if (text := _single(entry, "jobs")) is not None and not re.fullmatch(r"[0-9]+", text):
        bad.append(f"in.txt 的 jobs 要写十进制整数，写的是 {text!r}")
    chips = _values(entry, "chip")
    if len(chips) > 1:
        bad.append(f"in.txt 里 chip 有 {len(chips)} 行，至多 1 行")
    elif chips and not re.fullmatch(r"[1-9][0-9]*", chips[0]):
        bad.append(f"in.txt 的 chip 要写不小于 1 的十进制整数（chip0 的发射不写这一行），写的是 {chips[0]!r}")
    for key in ("form", "kernel_id", "expansion"):
        own, baked = _single(entry, key), _single(abi, key)
        if own is not None and baked is not None and own != baked:
            bad.append(f"in.txt 与 abi.txt 里的 {key} 不一致（{own!r}、{baked!r}）：日志被改过")
    own, baked = _single(entry, "elf_hash"), _single(abi, "elf_hash")
    if own and baked and _hashes(own) and _hashes(baked) and _hashes(own) != _hashes(baked):
        bad.append(f"in.txt 与 abi.txt 里的 elf_hash 不一致（{own!r}、{baked!r}）：日志被改过")
    if (text := _single(entry, "abi_file")) is not None:
        words = text.split()
        if len(words) != 2 or words[0] != "abi.txt" or _numbers(words[1]) is None:
            bad.append(f"in.txt 的 abi_file 要写「abi.txt <字节数>」，写的是 {text!r}")
        elif number(words[1]) != launch.abi_size:
            bad.append(f"in.txt 记的 abi_file 是 {text}，abi.txt 实际 {launch.abi_size} 字节：日志被改过")
    try:
        own_args, baked_args = entry_args(launch), record_args(launch)
    except JournalError as error:
        bad.append(str(error))
    else:
        if len(own_args) != len(baked_args):
            bad.append(f"实参的个数对不上：in.txt 里 {len(own_args)} 个，abi.txt 里 {len(baked_args)} 个")
        for position, item in enumerate(own_args):
            if item["index"] != position:
                bad.append(f"in.txt 的实参序号要从 0 起连续，第 {position} 行写的是 {item['index']}")
                break
    try:
        roles_in = [role for role, _ in launch_values(launch)]
    except JournalError as error:
        bad.append(str(error))
    else:
        if roles_in != [rest.strip() for rest in _values(abi, "launch")]:
            bad.append(f"发射字的角色对不上：in.txt 里 {roles_in}，abi.txt 里 {_values(abi, 'launch')}")
        if any(role not in ROLES for role in roles_in):
            bad.append(f"发射字的角色要是 {' '.join(ROLES)} 之一：{roles_in}")
    try:
        writes = kabi_writes(launch)
    except JournalError as error:
        bad.append(str(error))
    else:
        if not writes:
            bad.append("in.txt 里没有 kabi_write：写表至少有 R_ID 一行")
    return bad


# ---- 守卫规则的独立复核 ----


def precondition_violations(launch: Any, values: dict[int, int]) -> list[str]:
    """abi.txt 里 `precondition <c> <arg>:<coeff> …` 行（记录里的发射前提）：代入本次整数实参，和为负就违反。

    意思同 kabi note 的前提：`Σ coeff·arg + c ≥ 0`。这些行是装配层写进记录的（不经 docc），守卫发射前核；
    这里独立再核一遍，没被拒的发射不该有不成立的前提。行写坏了或指到不是整数标量的实参抛 JournalError
    （证据写坏了，不是守卫漏了）。note 里的前提不在日志里（日志只有记录原文），这里复核不到。
    """
    bad = []
    for position, rest in enumerate(_values(launch.abi, "precondition")):
        words = rest.split()
        if not words:
            raise JournalError(
                f"abi.txt 的 precondition 行要写「precondition <c> <arg>:<coeff> …」：{rest!r}"
            )
        total = number(words[0])
        shown = []
        for word in words[1:]:
            arg_text, colon, coeff_text = word.partition(":")
            if not colon:
                raise JournalError(f"abi.txt 的 precondition 项要写 <arg>:<coeff>：{word!r}")
            arg, coeff = number(arg_text), number(coeff_text)
            if arg not in values:
                raise JournalError(f"abi.txt 的 precondition 项 {word!r} 的 arg {arg} 不是整数标量实参")
            total += coeff * values[arg]
            shown.append(f"{coeff}·arg[{arg}]")
        if total < 0:
            bad.append(
                f"precondition_failed：记录里的第 {position} 条发射前提 {' + '.join([*shown, words[0]])} ≥ 0 "
                f"代入得 {total}，不成立的发射不该进设备"
            )
    return bad


def contract_violations(launch: Any) -> list[str]:
    """按设备层守卫与 kabi 编码的规则，独立复核一次发射的记录。

    查的是该被拒的有没有漏进设备。只看取值违反了哪条规则；结构上的毛病先由 structure_problems 报，结构不全
    的不来这里。仍有读不出的数就抛 JournalError（证据写坏了，不是守卫漏了）。每条违反写成「码：说明」，码
    取设备层的错误码名；`extent_mismatch`、`kabi_write_mismatch`、`jobs_mismatch` 是判卷自己多出来的，说的
    是 extent、写表、作业数与记录、实参对不上。
    """
    bad: list[str] = []
    if launch.abi[:1] != [("dope_abi", "2")]:
        bad.append(
            f"abi_mismatch：abi.txt 的第一行不是 dope_abi 2（是 {launch.abi[:1]}）：核心不认识的版本一律拒"
        )
    if launch.field("form") != "K":
        bad.append(f"abi_mismatch：form 是 {launch.field('form')!r}，kabi 的日志只有 K")
    grid = tuple(number(word) for word in launch.field("grid").split())
    if len(grid) != 3:
        raise JournalError(f"grid 要三个数：{grid}")
    jobs = number(launch.field("jobs"))
    if min(grid) < 1:
        bad.append(f"grid_mismatch：grid {grid} 里有分量小于 1")
    expansion = launch.field("expansion")
    product = grid[0] * grid[1] * grid[2]
    if expansion == "single" and product >= U32:
        bad.append(f"grid_mismatch：single 的 grid 乘积 {product} 不小于 2^32")
    expected_jobs = 1 if expansion == "single" else product
    if jobs != expected_jobs:
        bad.append(
            f"jobs_mismatch：expansion {expansion}、grid {grid} 该提交 {expected_jobs} 个作业，"
            f"jobs 写的是 {jobs}"
        )
    csr = [number(rest.split()[1]) for key, rest in launch.entry if key == "csr"]
    if len(csr) != 2:
        raise JournalError(f"in.txt 里的 csr 行有 {len(csr)} 条，要两条")
    if min(csr) < 1:
        bad.append(f"bad_csr：CSR 字 {csr} 里有小于 1 的")
    own, baked = entry_args(launch), record_args(launch)
    if len(own) != len(baked):
        raise JournalError(f"实参的个数对不上：in.txt 里 {len(own)} 个，abi.txt 里 {len(baked)} 个")
    if [(a["index"], a["kind"]) for a in own] != [(b["index"], b["kind"]) for b in baked]:
        return [*bad, "scalar_mismatch：实参的序号或种类与记录不同"]
    values = {a["index"]: a["value"] for a in own if a["kind"] in INT_KINDS}
    for arg in own:
        if arg["kind"] in ("u32", "i64") and not 0 <= arg["value"] < U32:
            code = "scalar_out_of_range" if arg["kind"] == "i64" else "scalar_mismatch"
            bad.append(f"{code}：实参 {arg['index']}（{arg['kind']}）的值 {arg['value']} 不在 [0, 2^32)")
        if arg["kind"] == "i32" and not -(1 << 31) <= arg["value"] < 1 << 31:
            bad.append(f"scalar_mismatch：实参 {arg['index']}（i32）的值 {arg['value']} 不在 i32 的范围里")
        if arg["kind"] == "f32" and not 0 <= arg["value"] < U32:
            bad.append(f"scalar_mismatch：实参 {arg['index']}（f32）的位型 {arg['value']:#x} 不在 [0, 2^32)")
    bad += precondition_violations(launch, values)
    pointers = []
    for arg, record in zip(own, baked, strict=True):
        if arg["kind"] == "ptr":
            pointers.append((arg, record))
    for arg, record in zip(own, baked, strict=True):  # 行距：≥ 0、换成字节是 64 的倍数；被写的指针要 ≥ 1
        if not record["strides"]:
            continue
        stride = arg["value"]
        users = [p for p, r in pointers if f"(arg {arg['index']})" in r["extent"]]
        written = not users or any(r["access"] in ("w", "rw") for p, r in pointers if p in users)
        if stride < 0 or (written and stride < 1) or any(stride * each % 64 for each in record["strides"]):
            bad.append(
                f"stride_invalid：实参 {arg['index']}（{arg['name']}）的行距 {stride}，"
                f"元素字节数 {list(record['strides'])}："
                "要 ≥ 0（被写的 ≥ 1），换成字节是 64 的倍数"
            )
    spans = []
    for arg, record in pointers:
        address, extent = arg["value"], arg["extent"]
        want = evaluate_extent(record["extent"], values, grid)
        if want is not None and want != extent:
            bad.append(
                f"extent_mismatch：指针实参 {arg['index']} 的 extent 日志里写 {extent}，"
                f"按记录里的表达式与本次实参、grid 求出来是 {want}"
            )
        if address % 64:
            bad.append(f"misaligned：指针实参 {arg['index']} 的地址 {address:#x} 不是 64 的倍数")
        if address < POOL_FLOOR or address + extent > PTR_END:
            bad.append(
                f"unknown_pointer：指针实参 {arg['index']} 的 [{address:#x}, +{extent}) "
                "不在 kabi 的指针范围里"
            )
        spans.append((arg["index"], address, address + extent, record["access"]))
    for i, (first, low1, high1, access1) in enumerate(spans):
        for second, low2, high2, access2 in spans[i + 1 :]:
            if "w" in access1 + access2 and low1 < high2 and low2 < high1 and low1 != high1 and low2 != high2:
                bad.append(f"aliased_write：指针实参 {first} 与 {second} 的区间相交，其中有写")
    writes = kabi_writes(launch)
    roles = launch_values(launch)
    words = encode_words(own, roles)
    if len(words) > MAX_WORDS:
        bad.append(f"abi_mismatch：参数字有 {len(words)} 个，kabi 至多 {MAX_WORDS} 个")
    kernel_id = number(launch.field("kernel_id"))
    expected = [(R_ID_OFFSET, kernel_id), *((P0_OFFSET + 4 * k, word) for k, word in enumerate(words))]
    if writes != expected:
        shown = next(
            (
                f"第 {i} 行写 {w}，应是 {e}"
                for i, (w, e) in enumerate(zip(writes, expected, strict=False))
                if w != e
            ),
            "",
        )
        count = (
            ""
            if len(writes) == len(expected)
            else f"写表 {len(writes)} 行，应有 {len(expected)} 行（R_ID 加全部参数字）"
        )
        bad.append(
            "kabi_write_mismatch：写表与本次实参编出来的不同："
            f"{shown}{'；' if shown and count else ''}{count}"
        )
    for role, value in roles:
        axis = "xyz".find(role[-1])
        if role.startswith("num_programs_") and value != grid[axis]:
            bad.append(f"kabi_write_mismatch：发射字 {role} 是 {value}，grid 的这个分量是 {grid[axis]}")
        if role.startswith("program_id_") and expansion == "per_program" and value != 0:
            bad.append(
                f"kabi_write_mismatch：per_program 记的是第一个 program 的发射字，"
                f"{role} 该是 0，写的是 {value}"
            )
    return bad
