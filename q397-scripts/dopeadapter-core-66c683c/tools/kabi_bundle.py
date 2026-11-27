"""kabi 产物包：两核 ELF、ABI 记录 v2、docc 的 `kabi.json`（只用标准库；驱动与探针框架共用）。

一个目录，里面：`ccu0.elf`、`ccu1.elf`（`docc elf kabi` 对 `.cvx`、`.cvxo` 或 MLIR 编出来的两核 ELF）、
`kabi.json`（同一次编译的说明）、`abi.txt`（ABI 记录 v2，由门面 `eager.AbiRecord` 拼：
字段取自访问摘要与能力表核对）。本模块只读它们、把三者互相核一遍；不碰设备，不 import
dopeadapter（哈希用同一个 FNV-1a 算法自己算）。

`kabi.json` 的格式以 docc 命令行为准：一行 JSON，键序 `version, kernel, kernel_id, words, launch,
aligned_args, f32_args, preconditions`。`words` 是参数字的种类（指针 `ptr`、不超过 32 位的整数与 f32 `u32`、
64 位整数 `u32` 加 `u32_high`；发射字也算，是普通的 `u32`）；`launch` 恒有，没有发射字时是 `[]`，
每项 `{"role": …, "word": <它在 words 里的下标>}`，次序即字表次序。`aligned_args`（编译时靠
「调用方保证换成字节是 64 的倍数」证对齐的标量实参的下标）与 `f32_args`（f32 标量实参的下标）
都是入口实参的下标（从 0 起，指针实参也占位，发射字不算）、严格升序的数组，docc 现在恒写，
没有时是 `[]`。`preconditions`（docc 证读改写不相交时用到的发射前提）本模块只收不核。
后三个键前几版 docc 没有：只有前五个、前六个（只有 `aligned_args`）或前七个键（还没有
`preconditions`）的也收，缺的键当 `[]`。核对：

- 版本是 1；`kernel_id` 是 `0x` 加 8 位小写十六进制，等于记录里的；
- `words` 与记录推出来的字表逐个相同：记录里 `arg` 行依次是指针 `ptr`、`i32`、`u32`、`f32` 各一个
  `u32`（`f32` 的值是 IEEE-754 binary32 的位型，主机按 u32 写，能力表 CT19 收）、`i64` 两个字
  （`u32`、`u32_high`）；发射字（`launch <角色>` 行）殿后，各一个 `u32`；
- `f32_args` 恰是记录里种类为 `f32` 的实参的下标；`aligned_args` 里的下标都是记录里的整数标量实参
  （不是指针、不是 f32），与 `f32_args` 不相交（docc 的 `with_aligned` 拒 f32 的下标）；
- `launch` 里的角色与下标对得上记录里的 `launch` 行（下标 = 实参占的字数加它的位置）；总字数不超过 70；
- 记录里的 `elf_hash` 两个 FNV-1a 64 位哈希等于两份 ELF 文件的。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import kabi_journal as kj

FNV_OFFSET, FNV_PRIME, MASK = 0xCBF29CE484222325, 0x100000001B3, (1 << 64) - 1
JSON_KEYS = ["version", "kernel", "kernel_id", "words", "launch"]
#: docc 现在写的八个键；前几版依次少后面的几个。收下 JSON_KEYS 加它的前缀：五到八个键，别的次序一概拒。
TRAILING_KEYS = ["aligned_args", "f32_args", "preconditions"]


class BundleError(ValueError):
    """产物包不合格：消息就是判定行的补充（BLOCKED precondition）。"""


def fnv1a64(data: bytes) -> int:
    value = FNV_OFFSET
    for byte in data:
        value = ((value ^ byte) * FNV_PRIME) & MASK
    return value


@dataclass(frozen=True)
class Bundle:
    record_text: str
    elfs: tuple[bytes, bytes]
    elf_hashes: tuple[int, int]
    kernel_id: int
    kernel: str
    expansion: str
    args: tuple[dict, ...]
    launch_roles: tuple[str, ...]
    words: tuple[str, ...]
    aligned_args: tuple[int, ...] = ()
    f32_args: tuple[int, ...] = ()


class _Holder:
    def __init__(self, pairs: list[tuple[str, str]]) -> None:
        self.abi = pairs


def record_pairs(text: str) -> list[tuple[str, str]]:
    """记录文本里的 `键 值` 行：忽略空行与 `#` 行，行首尾空白去掉（记录的解析器就是这么读的）。"""
    pairs = []
    for raw in text.split("\n"):
        line = raw.strip()
        if line and not line.startswith("#"):
            key, _, rest = line.partition(" ")
            pairs.append((key, rest))
    return pairs


def expected_words(args: list[dict], roles: list[str]) -> list[str]:
    words: list[str] = []
    for arg in args:
        if arg["kind"] == "ptr":
            words.append("ptr")
        elif arg["kind"] == "i64":
            words += ["u32", "u32_high"]
        else:  # i32、u32 与 f32（位型）都是一个 u32 字
            words.append("u32")
    return words + ["u32"] * len(roles)


def _index_list(data: dict, key: str) -> list:
    """kabi.json 里的 `key`（没有这个键当 `[]`）：要是严格升序的非负整数数组（布尔不算整数）。"""
    value = data.get(key, [])
    if (
        not isinstance(value, list)
        or any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in value)
        or any(low >= high for low, high in zip(value, value[1:], strict=False))
    ):
        raise BundleError(f"kabi.json 的 {key} 要是严格升序的非负整数数组，是 {value!r}")
    return value


def _index_lists(data: dict, args: list[dict]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """核 `aligned_args` 与 `f32_args` 与记录里的实参对得上，返回两个下标元组。"""
    aligned, f32 = _index_list(data, "aligned_args"), _index_list(data, "f32_args")
    kinds = {arg["index"]: arg["kind"] for arg in args}
    want = [index for index, kind in sorted(kinds.items()) if kind == "f32"]
    if f32 != want:
        raise BundleError(f"kabi.json 的 f32_args {f32} 与记录里 f32 实参的下标 {want} 不同")
    for index in aligned:
        if index not in kinds:
            raise BundleError(
                f"kabi.json 的 aligned_args 里的下标 {index} 不是记录里的实参（共 {len(kinds)} 个）"
            )
        if kinds[index] == "ptr":
            raise BundleError(f"kabi.json 的 aligned_args 里的下标 {index} 是指针实参，要的是整数标量")
        if index in f32:
            raise BundleError(f"kabi.json 的 aligned_args 与 f32_args 不相交，下标 {index} 两边都有")
    return tuple(aligned), tuple(f32)


def load_bundle(directory: Path) -> Bundle:
    """读产物包并把三者互相核一遍；不合格抛 BundleError。"""
    if not directory.is_dir():
        raise BundleError(f"产物包 {directory} 不是目录")

    def read(name: str) -> bytes:
        try:
            return (directory / name).read_bytes()
        except OSError as error:
            raise BundleError(f"产物包里读不了 {name}（{error.__class__.__name__}）") from error

    elfs = (read("ccu0.elf"), read("ccu1.elf"))
    try:
        record_text = read("abi.txt").decode("utf-8")
        raw_json = read("kabi.json").decode("utf-8")
    except UnicodeDecodeError as error:
        raise BundleError(f"abi.txt 或 kabi.json 不是 UTF-8：{error}") from error
    pairs = record_pairs(record_text)
    holder = _Holder(pairs)
    try:
        args = kj.record_args(holder)
    except kj.JournalError as error:
        raise BundleError(f"abi.txt 的实参读不通：{error}") from error
    single = {
        key: [rest for name, rest in pairs if name == key]
        for key in ("dope_abi", "kernel", "kernel_id", "expansion", "elf_hash")
    }
    for key, values in single.items():
        if len(values) != 1:
            raise BundleError(f"abi.txt 里 {key} 有 {len(values)} 行，要恰好 1 行")
    if single["dope_abi"] != ["2"]:
        raise BundleError(f"abi.txt 的版本是 dope_abi {single['dope_abi'][0]}，要 2（v1 的记录不认）")
    roles = [rest.strip() for key, rest in pairs if key == "launch"]
    try:
        kernel_id = kj.number(single["kernel_id"][0])
    except kj.JournalError as error:
        raise BundleError(f"abi.txt 的 kernel_id 写不对：{error}") from error
    # ---- kabi.json ----
    try:
        data = json.loads(raw_json)
    except ValueError as error:
        raise BundleError(f"kabi.json 不是 JSON：{error}") from error
    keys = [*JSON_KEYS, *TRAILING_KEYS]
    orders = [keys[:n] for n in range(len(JSON_KEYS), len(keys) + 1)]
    if not isinstance(data, dict) or list(data) not in orders:
        raise BundleError(
            f"kabi.json 的键要依次是 {'、'.join(JSON_KEYS)}，后面可以再依次跟 {'、'.join(TRAILING_KEYS)}"
            f"（前几版 docc 没有），是 {list(data) if isinstance(data, dict) else data!r}"
        )
    if data["version"] != 1:
        raise BundleError(f"kabi.json 的 version 是 {data['version']!r}，要 1")
    if not re.fullmatch(r"0x[0-9a-f]{8}", str(data["kernel_id"])) or int(data["kernel_id"], 16) != kernel_id:
        raise BundleError(f"kabi.json 的 kernel_id {data['kernel_id']!r} 与记录里的 {kernel_id:#010x} 不同")
    want = expected_words(args, roles)
    if data["words"] != want:
        raise BundleError(f"kabi.json 的 words {data['words']} 与记录推出来的 {want} 不同")
    if len(want) > kj.MAX_WORDS:
        raise BundleError(f"参数字有 {len(want)} 个，kabi 至多 {kj.MAX_WORDS} 个")
    first = len(want) - len(roles)
    launch = data["launch"]
    expected_launch = [{"role": role, "word": first + i} for i, role in enumerate(roles)]
    if launch != expected_launch:
        raise BundleError(f"kabi.json 的 launch {launch} 与记录里的发射字 {expected_launch} 不同")
    aligned, f32 = _index_lists(data, args)
    # ---- ELF 哈希 ----
    recorded = tuple(int(word, 16) for word in single["elf_hash"][0].split())
    got = (fnv1a64(elfs[0]), fnv1a64(elfs[1]))
    if recorded != got:
        raise BundleError(f"abi.txt 记的两份 ELF 哈希 {recorded} 与文件的 {got} 不同：产物包被改过或不全")
    return Bundle(
        record_text,
        elfs,
        got,
        kernel_id,
        single["kernel"][0],
        single["expansion"][0],
        tuple(args),
        tuple(roles),
        tuple(want),
        aligned,
        f32,
    )
