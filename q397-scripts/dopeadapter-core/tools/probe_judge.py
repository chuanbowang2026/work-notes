#!/usr/bin/env python3
"""单算子探针的判卷：只读证据目录，每个探针下一个结论词（板上对｜板上不对｜未判）。

退出码与判定行、必过清单、失败类、判卷与跑作业分离，都按上板窗口通用的判卷规矩。只用标准库，python3 -I 跑；
要与同目录的 probe_desc.py、probe_refs.py、drt_words.py 一起带走
（-I 不把脚本所在目录放进 sys.path，下面自己加；只加这一个目录，不加当前目录）。

用法：
    python3 -I tools/probe_judge.py <探针目录> <证据目录> --backend dort --require 项名,项名,…
        [--allow-fake] [--partial]
    python3 -I tools/probe_judge.py --self-test <探针目录>…

证据目录（驱动脚本写，本脚本只读、不往里写任何东西）：

    meta.txt           `键 = 值` 一行一个：probe（探针 id）、backend（dort｜fake）、drt_version（0x 开头
                       的 DeviceRT 版本字）、status（open 之后 status() 的读数，要是 Success）、
                       launch_delta（这个进程里发射计数的增量：驱动写设备层数到的成功发射数；--partial 也收
                       「已发出的条数、含卡住没完成的那一发」的写法）、elf_hash（ccu0、ccu1 两份 ELF 的
                       哈希，空格隔开，十六进制 16 位或 64 位）；别的键不管（驱动另写 launch_issued）
    <缓冲名>.in         layout 里每块缓冲在第一次发射前上传的字节（先落盘）；说明里写了 sentinels 的，
                       sentinel 与 out 缓冲上传的都是那个填充字节（out 缓冲数据之后的尾巴拿它当
                       「该有的样子」）
    <缓冲名>.out.<NN>   第 NN 次发射（01 起）完成后读回的字节；out、inout、sentinel 缓冲每次发射各一个
    strides.txt        （只有说明里有运行期行距的探针；`strides` 项读它）驱动在第一发之前写的行距表：每次发射
                       一行 `launch <NN> stride=<元素> stride_bytes=<字节> rows=<n> cols=<n> src=<0x起址>
                       crossing=<n>`，`#` 起的是注释；crossing 是按行距、行宽、行数与源缓冲起址算的「64 B 对齐
                       起点加行宽跨过 4 KB 边界」的行数（`probe_refs.crossing_rows`）

检查项（`--require` 的项名；必过清单写死在窗口命令里，没给 --require 不判）：

    backend    证据的后端名是 dort（假后端的要加 --allow-fake 才收，判成 dry_run）
    evidence   meta.txt 与各文件齐全合格：探针 id 对得上、status() 是 Success、版本字在已知集（不在的要
               --allow-unknown-drt 显式放行，放行先报负责人）、哈希与计数的格式对、文件都在且长度对
    launches   发射计数的增量恰等于说明里 launches 的条数（--partial：不少于输出齐全的发射数、不多于条数）
    inputs     输入符合说明：长度对、补齐的余量（说明里的 pad）是零、元素在声明的取值集合里、哨兵与 out 缓冲的
               填充字节对、参照算得出来（小整数过 256 约束）
    sentinels  sentinel 缓冲每次发射之后一位没变（没有 sentinel 缓冲就是 skip）
    outputs    out、inout 缓冲每次发射之后与主机参照逐位相同；参照只给数据的前缀时（缓冲声明得比数据长），
               其后的尾巴要与上传的字节相同

**参照只能用喂给板子的那份字节算**：主机参照从证据里的 `<缓冲名>.in`（驱动上传之前落盘的那份）算，
不按说明里的 seed 重新生成输入再算；同一个种子在 macOS 与 Linux 上随机出来的位型可以不同，
两边各自重新生成就会得到不同的参照。（`synthesize` 是给自测与测试造「板上全对」证据用的，
造证据时才按种子生成输入，判证据时不碰种子。）

    strides    （只在 `--require` 里写了它时才判、才列在检查项那一行；步骤 ③ 的运行期行距探针用，
               要求每组的行距、跨界行数不少于 1、记录最大通过行距）读 strides.txt：
               每行与说明里这次发射的行距、行宽、行数一致（`stride_bytes` 是行距的两倍），源缓冲起址是
               64 的倍数，记的跨界行数与按起址重算的一致；每个行距换成字节都是 64 的倍数（不是就是
               torn 本身，守卫会先拒，不该进窗口）；**至少有一次发射是跨 4 KB 的行距组**（行距既不是 0
               也不等于行宽，跨界行数不少于 1），否则跨 4 KB 这一组没有效，没测到「前置条件为什么
               够用」。报告里写每个跨界的组、**最大通过的行距**（`outputs` 判对的发射里最大的行距）、
               **第一个不对的行距**与它的首个差异（行号、字节偏移、形态：旧值、零、源缓冲里别处的内容、
               其他）。数值对不对仍是 `outputs` 的事（不对判 FAIL numeric_mismatch，压过 strides）；
               strides 自己判不了的（表缺了、对不上、没有跨界的组）是 BLOCKED：evidence_incomplete 或
               precondition。说明里没有运行期行距（或参照不是 strided_gather）的探针要这一项，判 BLOCKED
               precondition。

每次发射单独出结论词（P5 就是逐个 valid）：输出逐位对、哨兵没动是「板上对」，否则「板上不对」。探针的结论词：
任一次不对就是「板上不对」，全对才是「板上对」，证据不齐、没法判的是「未判」。报告里每次发射一行，写两个 CSR
字，参照知道它们怎么换算的（P5 的 valid）一并写上，不对的那一行点名是哪个 valid。

`--partial`（末发卡板之类，证据只有前几发的输出）：meta.txt 与各缓冲的 `.in` 仍要齐（backend、probe、
status、drt_version、launch_delta、elf_hash 都要合格）。输出文件齐全的发射——从第 1 发起连续的前缀，第一个
没完成的起往后一概不判，哪怕后面的文件是齐的——照常出结论词，没完成的写「未判」与缺哪个文件。关口的判定行：
判了的发射里必过项不对是 FAIL 1 numeric_mismatch（板上算错比证据不齐更强，不被盖掉），否则是 BLOCKED 2
evidence_incomplete，都不会是 PASS；补充里写「证据不齐，只判了前 k 发」与不对的是哪几发。探针的结论词：判了的
有一发不对就是「板上不对」，否则「未判」。证据其实是齐的，加不加 --partial 一样；不加时行为不变。

判定行与退出码（最后一行永远是判定行，拿不准一律 2，绝不按 0；256 约束的阈值写死，命令行没有覆盖的口子）：

- 没判成：BLOCKED 2，类 evidence_incomplete（证据不齐、发射计数对不上、必过项被跳过、--partial 判到一半）、
  precondition（用法、说明、输入越界、--require 没列全底线四项，见下）、env_blocked（版本字不在已知集）、
  hardware_lifecycle_failure（status() 不是 Success）、script_error；后端名不对是 FAIL 1 backend_mismatch。
- 判成了：必过项（--require 列的，加上说明里 in_window_judge = yes 的对照关的 outputs 与 sentinels）数值不对
  是 FAIL 1 numeric_mismatch（--partial 证据不齐时，判了的发射里必过项不对也是），其余 PASS 0 ok。非必过的
  数值不对只是结论词、不是窗口的 FAIL（P1 至 P9 的数值不对进写法表）。
- 假后端的证据加 --allow-fake 才收：类写 dry_run，标签只有 PASS 与 BLOCKED，不是窗口的 PASS。

**`--require` 不管探针是不是对照关，都要把底线四项（`MANDATORY_ITEMS`：backend、evidence、launches、inputs）
列全**，照 K 类判卷 `judge_eager_common.opening` 的口径：这四项判卷流程里不论写没写都会拦，命令字面上也
不许漏写，少列哪项判 BLOCKED precondition；真后端、假后端（含 --allow-fake）一个样，不因为是演练就放过
命令写得不全。
`sentinels`、`outputs`、`strides` 不受这条管：对照关（in_window_judge = yes）的 outputs（有哨兵缓冲的再加
sentinels）不管 --require 写没写都判、都算必过项，是探针自身的性质，不是命令的疏漏；strides 是条件项，只在
--require 自己写了才判。
"""

from __future__ import annotations

import argparse
import re
import sys
import traceback
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import NoReturn

# python3 -I 不把脚本所在目录放进 sys.path（-I 隐含 -P）：兄弟文件要自己加；只加本目录，不加当前目录。
sys.path.insert(0, str(Path(__file__).resolve().parent))
import drt_words  # noqa: E402
import probe_desc  # noqa: E402
import probe_refs  # noqa: E402

BACKEND = "dort"
FAKE_BACKEND = "fake"
# 已知的 DeviceRT 版本字只有 drt_words.py 里的一份（与 crates/backend-dort/src/rules/drt.rs 同值，
# tests/test_drt_words.py 对着比）；这里不另抄。
KNOWN_DRT_WORDS = drt_words.KNOWN_DRT_WORDS
ITEMS = ("backend", "evidence", "launches", "inputs", "sentinels", "outputs")
STRIDES = "strides"  # 步骤 ③ 的另一项：写进 --require 才判、才出现在检查项里，别的探针的报告不变
ALL_ITEMS = (*ITEMS, STRIDES)
#: `--require` 不管探针是不是对照关都要列全的底线四项（`tools/probe_drive.py` 的 `GATE_REQUIRE` 用的就是它）：
#: 判卷流程里这四项不论写没写都会拦（`_check_backend`、`_check_evidence`、`_check_launches`、`_check_inputs`
#: 的返回值不看 `must`），命令字面上也不许漏写（照 K 类判卷 `judge_eager_common.opening` 的口径：真后端、
#: 假后端一个样，`--allow-fake` 只放过「证据来自假后端」，不放过命令与探针对不上）。`sentinels`、
#: `outputs`、`strides` 不在这里：它们是不是必过项要看探针自己（`in_window_judge`、有没有哨兵缓冲）
#: 与命令怎么选，见 `judge`。
MANDATORY_ITEMS = ("backend", "evidence", "launches", "inputs")
NUMERIC_ITEMS = ("sentinels", "outputs")
META_KEYS = ("probe", "backend", "drt_version", "status", "launch_delta", "elf_hash")
RIGHT, WRONG, UNJUDGED = "板上对", "板上不对", "未判"
NOTE_LIMIT = 300
USAGE = "用法：python3 -I tools/probe_judge.py <探针目录> <证据目录> --backend dort --require 项名,项名,…"
_NUMBER = re.compile(r"[0-9]+")
_HASH = re.compile(r"[0-9a-f]{16}|[0-9a-f]{64}")
_WORD = re.compile(r"0x[0-9a-fA-F]{1,8}")

Fatal = tuple[int, str, str]  # 退出码、类、说明


@dataclass
class Evidence:
    """读进内存的证据：meta.txt 的键值、其余文件的字节、读目录时发现的问题。"""

    meta: dict[str, str] = field(default_factory=dict)
    files: dict[str, bytes] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Options:
    require: tuple[str, ...] = ()
    allow_fake: bool = False
    allow_unknown_drt: bool = False
    partial: bool = False


@dataclass
class Outcome:
    """一次判卷的结局：退出码、类、说明、给人看的报告行、探针的结论词、每次发射的结论词。

    假后端的证据（--allow-fake）判卷把类改写成 dry_run、标签只留 PASS 与 BLOCKED；raw 是改写之前本来的
    （退出码，类），驱动脚本在假后端上要它；真后端的证据没有这一层，raw 是 None。
    """

    code: int
    cls: str
    note: str
    lines: list[str] = field(default_factory=list)
    conclusion: str = UNJUDGED
    per_launch: tuple[str, ...] = ()
    raw: tuple[int, str] | None = None  # 演练（假后端）改写之前本来的（退出码，类）；真后端的证据没有


def verdict_line(code: int, cls: str, note: str) -> str:
    """末行的判定行；说明折成一行、过长截断。"""
    label = {0: "PASS", 1: "FAIL", 2: "BLOCKED"}[code]
    flat = " ".join(note.split())
    if len(flat) > NOTE_LIMIT:
        flat = flat[:NOTE_LIMIT] + "…"
    return f"# 判定：{label}（{cls}{' ' + flat if flat else ''}），退出码 {code}"


def _note(head: str, scope: str) -> str:
    """说明 + 范围，合起来不超过上限：太长就截说明，范围一个字也不丢。"""
    head = " ".join(head.split())
    room = NOTE_LIMIT - len(scope) - 1
    if len(head) > room:
        head = head[: max(room - 1, 0)] + "…"
    return f"{head}；{scope}"


def load_evidence(path: Path) -> Evidence:
    """读证据目录进内存；读不了的记进 problems，不抛。"""
    ev = Evidence()
    if not path.is_dir():
        ev.problems.append(f"{path} 不是目录（或不存在）")
        return ev
    try:
        for entry in sorted(path.iterdir()):
            if entry.is_file() and entry.name != "meta.txt":
                ev.files[entry.name] = entry.read_bytes()
        meta = path / "meta.txt"
        text = meta.read_text(encoding="utf-8") if meta.is_file() else None
    except (OSError, ValueError) as error:
        ev.problems.append(f"读不了 {path}：{error}")
        return ev
    if text is None:
        ev.problems.append(f"{path} 里没有 meta.txt")
    for number, raw in enumerate((text or "").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        key, equals, value = (part.strip() for part in line.partition("="))
        if not equals or not key:
            ev.problems.append(f"meta.txt 第 {number} 行不是「键 = 值」：{line!r}")
        elif key in ev.meta:
            ev.problems.append(f"meta.txt 第 {number} 行：键 {key} 写了两遍")
        else:
            ev.meta[key] = value
    return ev


def _check_backend(ev: Evidence, options: Options) -> Fatal | None:
    backend = ev.meta.get("backend")
    if backend is None:
        why = "；".join(ev.problems) or "meta.txt 里没有 backend 行"
        return 2, "evidence_incomplete", f"读不到证据的后端名：{why}"
    if backend == BACKEND or (backend == FAKE_BACKEND and options.allow_fake):
        return None
    hint = "；假后端的证据要加 --allow-fake 才收（判成 dry_run）" if backend == FAKE_BACKEND else ""
    return 1, "backend_mismatch", f"证据的后端名是 {backend!r}，不是 {BACKEND}：不是板上的证据{hint}"


def _outputs_of(desc: probe_desc.ProbeDesc, k: int) -> list[tuple[str, int]]:
    """第 k 次发射该读回的输出文件：（文件名，字节数）。"""
    return [(f"{b.name}.out.{k:02}", b.nbytes) for b in desc.roles("out", "inout", "sentinel")]


def _expected_files(desc: probe_desc.ProbeDesc, outputs: bool = True) -> list[tuple[str, int]]:
    files = [(f"{buffer.name}.in", buffer.nbytes) for buffer in desc.layout]
    if outputs:
        for k in range(1, len(desc.launches) + 1):
            files += _outputs_of(desc, k)
    return files


def _missing(ev: Evidence, files: list[tuple[str, int]]) -> list[str]:
    """文件清单里缺的或长度不对的，写成给人看的一串。"""
    return [
        f"{name}（缺）" if name not in ev.files else f"{name}（{len(ev.files[name])} 字节，要 {size}）"
        for name, size in files
        if name not in ev.files or len(ev.files[name]) != size
    ]


def _completed(desc: probe_desc.ProbeDesc, ev: Evidence) -> tuple[int, list[str]]:
    """（--partial）连续完成的发射数，加每次发射没判的原因（判了的是空串）。

    一次发射完成 = 它的每个 out、inout、sentinel 输出文件都在、长度对。发射是顺序的：从第一个没完成的起，
    往后一概不判，哪怕后面的文件是齐的（断了的证据不拿来判）。
    """
    planned = len(desc.launches)
    why = [""] * planned
    for k in range(1, planned + 1):
        if bad := _missing(ev, _outputs_of(desc, k)):
            why[k - 1 :] = ["前面的发射没完成，不判"] * (planned - k + 1)
            why[k - 1] = f"证据不齐：{'；'.join(bad[:3])}{'……' if len(bad) > 3 else ''}"
            return k - 1, why
    return planned, why


def _check_evidence(desc: probe_desc.ProbeDesc, ev: Evidence, options: Options) -> Fatal | None:
    meta = ev.meta
    if ev.problems:
        return 2, "evidence_incomplete", "；".join(ev.problems)
    missing = [key for key in META_KEYS if key not in meta]
    if missing:
        return 2, "evidence_incomplete", f"meta.txt 缺 {' '.join(missing)}"
    if meta["probe"] != desc.id:
        return 2, "evidence_incomplete", f"证据是探针 {meta['probe']!r} 的，不是 {desc.id!r} 的"
    if meta["status"] != "Success":
        return 2, "hardware_lifecycle_failure", f"open 之后 status() 是 {meta['status']!r}，不是 Success"
    hashes = meta["elf_hash"].split()
    well_formed = (
        _WORD.fullmatch(meta["drt_version"])
        and _NUMBER.fullmatch(meta["launch_delta"])
        and len(hashes) == 2
        and all(_HASH.fullmatch(each) for each in hashes)
    )
    if not well_formed:
        return 2, "evidence_incomplete", "meta.txt 里 drt_version、launch_delta、elf_hash 的格式不对"
    if int(meta["drt_version"], 16) not in KNOWN_DRT_WORDS and not options.allow_unknown_drt:
        return 2, "env_blocked", f"DeviceRT 版本字 {meta['drt_version']} 不在已知集（显式放行要先报负责人）"
    bad = _missing(ev, _expected_files(desc, outputs=not options.partial))  # --partial：输出文件逐发另查
    if bad:
        return (
            2,
            "evidence_incomplete",
            f"证据文件不齐或长度不对：{'；'.join(bad[:4])}{'……' if len(bad) > 4 else ''}",
        )
    return None


def _check_launches(desc: probe_desc.ProbeDesc, ev: Evidence, done: int | None = None) -> Fatal | None:
    """发射计数的增量要等于说明里的条数。

    --partial（给了完成的发射数 done）放过「少于」，但有输出的发射不能比计数多。
    """
    delta, planned = int(ev.meta["launch_delta"]), len(desc.launches)
    if done is not None:
        if delta > planned:
            return (
                2,
                "evidence_incomplete",
                f"发射计数的增量是 {delta}，说明里只有 {planned} 次发射（多于预期）",
            )
        if delta < done:
            return (
                2,
                "evidence_incomplete",
                f"{done} 次发射的输出文件齐全，发射计数的增量却只有 {delta}：对不上",
            )
        return None
    if delta == planned:
        return None
    more = "多于" if delta > planned else "少于"
    return 2, "evidence_incomplete", f"发射计数的增量是 {delta}，说明里有 {planned} 次发射（{more}预期）"


def _check_inputs(desc: probe_desc.ProbeDesc, ev: Evidence) -> tuple[Fatal | None, list[dict[str, bytes]]]:
    """输入合同与参照：返回（前置不合的说明，每次发射的期望输出）。"""
    inputs = {buffer.name: ev.files[f"{buffer.name}.in"] for buffer in desc.roles("in", "inout")}
    fill = bytes([desc.sentinel_fill or 0])
    # 有 sentinels 填充字节的探针，out 缓冲也要预填它：数据之后的尾巴拿上传的字节当「该有的样子」，预填成
    # 全 0 就抓不到内核多写的 0。
    prefilled = desc.roles("sentinel", "out") if desc.sentinel_fill is not None else ()
    try:
        for buffer in prefilled:
            if ev.files[f"{buffer.name}.in"] != fill * buffer.nbytes:
                what = "哨兵" if buffer.role == "sentinel" else "out "
                raise probe_refs.InputOutOfBound(
                    f"输入越界：{what}缓冲 {buffer.name} 上传的不是声明的填充字节 0x{fill[0]:02x}"
                )
        expected = [probe_refs.expected_outputs(desc, inputs, launch) for launch in desc.launches]
        for want in expected:
            for buffer in desc.roles("out", "inout"):
                prefix = want.get(buffer.name)
                if prefix is None:
                    raise ValueError(f"参照 {desc.reference} 没给缓冲 {buffer.name} 的期望")
                if len(prefix) > buffer.nbytes or len(prefix) % 2:
                    raise ValueError(
                        f"参照 {desc.reference} 给缓冲 {buffer.name} 的期望比缓冲长或不成对"
                        f"（{len(prefix)} 字节，缓冲只有 {buffer.nbytes}）"
                    )
        return None, expected
    except ValueError as error:  # InputOutOfBound，或参照与说明对不上
        return (2, "precondition", f"{error}；不下结论"), []


def _first_diff(label: str, got: bytes, want: bytes, data_len: int | None = None) -> str:
    """首个不同的元素；data_len 是参照算出的数据有多长，首个不同落在它之后就点明是尾部守护字节被改。"""
    pairs = list(zip(probe_refs.words(got), probe_refs.words(want), strict=True))
    index = next(i for i, (a, b) in enumerate(pairs) if a != b)
    differing = sum(a != b for a, b in pairs)
    text = (
        f"{label} 首个不同：元素 {index}，期望 {probe_refs.describe(pairs[index][1])}，"
        f"实得 {probe_refs.describe(pairs[index][0])}（共 {differing}/{len(pairs)} 个元素不同）"
    )
    if data_len is not None and 2 * index >= data_len:
        text += "；这一处在参照算出的数据之后：尾部守护字节被改"
    return text


def _compare(
    desc: probe_desc.ProbeDesc, ev: Evidence, expected: list[dict[str, bytes]]
) -> tuple[list[list[str]], list[list[str]]]:
    """逐次发射比：每次发射一份「输出与参照不同」的说明、一份「哨兵被改」的说明（空表示没问题）。"""
    wrong_out: list[list[str]] = []
    wrong_sentinel: list[list[str]] = []
    for k, want in enumerate(expected, 1):
        outs = []
        for buffer in desc.roles("out", "inout"):
            prefix = want[buffer.name]
            full = prefix + ev.files[f"{buffer.name}.in"][len(prefix) :]  # 数据之后的字节要与上传的相同
            if (got := ev.files[f"{buffer.name}.out.{k:02}"]) != full:
                outs.append(_first_diff(buffer.name, got, full, len(prefix)))
        sentinels = [
            _first_diff(f"哨兵 {buffer.name}", got, ev.files[f"{buffer.name}.in"])
            for buffer in desc.roles("sentinel")
            if (got := ev.files[f"{buffer.name}.out.{k:02}"]) != ev.files[f"{buffer.name}.in"]
        ]
        wrong_out.append(outs)
        wrong_sentinel.append(sentinels)
    return wrong_out, wrong_sentinel


def _partial_head(words: Sequence[str], planned: int, delta: int, why: str) -> str:
    """--partial 证据不齐的补充：只判了前几发、各发的结论、从哪一发起没判。

    逐发的明细在报告行里，这里写数；不对的写是哪几发。
    """
    wrong = [f"{k:02}" for k, word in enumerate(words, 1) if word == WRONG]
    tally = []
    if len(words) > len(wrong):
        tally.append(f"{RIGHT} {len(words) - len(wrong)} 发")
    if wrong:
        shown = "、".join(wrong[:5]) + ("……" if len(wrong) > 5 else "")
        tally.append(f"{WRONG} {len(wrong)} 发（发射 {shown}）")
    count = f"只判了前 {len(words)} 发" if words else "没有一发完成"
    head = f"证据不齐，{count}（说明里共 {planned} 发，发射计数的增量 {delta}）"
    head += "：" + "、".join(tally) if tally else ""
    return f"{head}；发射 {len(words) + 1} 起没判：{why.removeprefix('证据不齐：')}"


_STRIDES_KEYS = ("stride", "stride_bytes", "rows", "cols", "src", "crossing")


def _parse_strides(raw: bytes) -> list[tuple[int, dict[str, int]]]:
    """strides.txt 读成（发射序号，字段）的列表；格式不对抛 ValueError，消息点到第几行。"""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"不是 UTF-8：{error}") from error
    found: list[tuple[int, dict[str, int]]] = []
    for number, raw_line in enumerate(text.splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        words = line.split()
        if len(words) < 2 or words[0] != "launch" or not _NUMBER.fullmatch(words[1]):
            raise ValueError(f"第 {number} 行不是「launch <序号> 键=值 …」的形状：{line!r}")
        fields: dict[str, int] = {}
        for item in words[2:]:
            key, equals, value = item.partition("=")
            digits = bool(_WORD.fullmatch(value)) if key == "src" else bool(_NUMBER.fullmatch(value))
            if not equals or key not in _STRIDES_KEYS or key in fields or not digits:
                raise ValueError(
                    f"第 {number} 行的 {item!r} 不是 {'、'.join(_STRIDES_KEYS)} 里的「键=非负整数」"
                )
            fields[key] = int(value, 16) if key == "src" else int(value)
        if missing := [key for key in _STRIDES_KEYS if key not in fields]:
            raise ValueError(f"第 {number} 行缺 {' '.join(missing)}")
        found.append((int(words[1]), fields))
    return found


def _first_row_difference(got: bytes, want: bytes, width: int) -> tuple[int, int] | None:
    """首个不同的字节：（行号，字节偏移）；一样回 None。行宽 width 字节。"""
    offset = next((i for i, (a, b) in enumerate(zip(got, want, strict=False)) if a != b), None)
    if offset is None:
        return (
            None if len(got) == len(want) else (min(len(got), len(want)) // width, min(len(got), len(want)))
        )
    return offset // width, offset


def _failure_form(
    desc: probe_desc.ProbeDesc, ev: Evidence, k: int, row: int, stride_bytes: int, width: int
) -> str:
    """第 k 次发射里第 row 行不对时是什么样子：旧值（没写）、零（丢字节）、源缓冲里别处的内容、其他。"""
    (source,) = desc.roles("in")
    (target,) = desc.roles("out")
    got = ev.files[f"{target.name}.out.{k:02}"][row * width : (row + 1) * width]
    if got == ev.files[f"{target.name}.in"][row * width : (row + 1) * width]:
        return "旧值（这一行还是发射前上传的内容：没被写）"
    if not any(got):
        return "零（读到 0：丢字节）"
    data = ev.files[f"{source.name}.in"]
    at = next(
        (
            offset
            for offset in range(0, max(len(data) - width, 0) + 1, 64)
            if data[offset : offset + width] == got
        ),
        None,
    )
    if at is not None:
        return f"源缓冲偏移 {at} 处的内容（行距错位、回绕或别名；这一行本该取偏移 {row * stride_bytes}）"
    return "其他（既不是旧值、不是零，也不是源缓冲里 64 B 对齐处的内容）"


def _check_strides(
    desc: probe_desc.ProbeDesc, ev: Evidence, words: Sequence[str], expected: list[dict[str, bytes]]
) -> tuple[Fatal | None, list[str], str]:
    """`strides` 项：行距表对得上说明与起址、有一组跨 4 KB、报告最大通过的行距与第一个不对的行距。

    回（没过的话 Fatal，给人看的报告行，PASS 时放进判定说明的一句）。只在发射全部完成的证据上调用。
    """
    if not desc.strides or desc.reference != "strided_gather":
        why = "说明里没有运行期行距（strides），或参照不是 strided_gather：strides 项判不了"
        return (2, "precondition", f"探针 {desc.id} {why}"), [], ""
    gathered = [
        (k, probe_refs.ref_int(desc, launch, "stride"), probe_refs.ref_int(desc, launch, "rows"))
        for k, launch in enumerate(desc.launches, 1)
    ]
    for k, stride, _ in gathered:
        if (2 * stride) % 64:
            why = f"发射 {k:02} 的行距 {stride} 个元素是 {2 * stride} 字节，不是 64 的倍数：这就是 torn，"
            return (2, "precondition", why + "守卫会先拒，不该进窗口"), [], ""
    raw = ev.files.get("strides.txt")
    if raw is None:
        return (2, "evidence_incomplete", "证据目录里没有 strides.txt（驱动在第一发之前写的行距表）"), [], ""
    try:
        table = _parse_strides(raw)
    except ValueError as error:
        return (2, "evidence_incomplete", f"strides.txt 写坏了：{error}"), [], ""
    if len(table) != len(desc.launches):
        why = f"strides.txt 有 {len(table)} 行发射记录，说明里有 {len(desc.launches)} 次发射"
        return (2, "evidence_incomplete", why), [], ""
    infos: list[dict[str, int]] = []
    for index, ((number, row), launch) in enumerate(zip(table, desc.launches, strict=True), 1):
        stride, rows, cols = (probe_refs.ref_int(desc, launch, name) for name in ("stride", "rows", "cols"))
        wrong = None
        if number != index:
            wrong = f"strides.txt 的第 {index} 行发射记录写的序号是 {number}，该是 {index}"
        elif row["stride"] != stride:
            wrong = f"strides.txt 第 {index} 次发射的行距是 {row['stride']}，说明里是 {stride}"
        elif row["stride_bytes"] != 2 * row["stride"]:
            wrong = (
                f"strides.txt 第 {index} 次发射的 stride_bytes {row['stride_bytes']} "
                f"不是行距 {row['stride']} 的两倍"
            )
        elif row["rows"] != rows:
            wrong = f"strides.txt 第 {index} 次发射的行数是 {row['rows']}，说明里是 {rows}"
        elif row["cols"] != cols:
            wrong = f"strides.txt 第 {index} 次发射的行宽是 {row['cols']} 个元素，说明里是 {cols}"
        elif row["src"] % 64:
            wrong = f"strides.txt 第 {index} 次发射的源缓冲起址 {row['src']:#x} 不是 64 的倍数"
        else:
            crossing = probe_refs.crossing_rows(row["src"], 2 * stride, 2 * cols, rows)
            if row["crossing"] != crossing:
                wrong = (
                    f"strides.txt 第 {index} 次发射记的跨界行数是 {row['crossing']}，"
                    f"按起址 {row['src']:#x}、行距、行宽、行数算是 {crossing}"
                )
        if wrong:
            return (2, "evidence_incomplete", wrong), [], ""
        infos.append(row)
    (target,) = desc.roles("out")
    passed = [k for k, word in enumerate(words, 1) if word == RIGHT]
    lines: list[str] = []
    for k, row in enumerate(infos, 1):
        if row["crossing"] >= 1:
            lines.append(
                f"  strides：第 {k} 次发射（行距 {row['stride']} 个元素，{row['stride_bytes']} 字节）"
                f"跨 4 KB 的行数 {row['crossing']}（行宽 {2 * row['cols']} 字节，{row['rows']} 行，"
                f"源缓冲 {row['src']:#x}）：{words[k - 1]}"
            )
    best = max(passed, key=lambda k: (infos[k - 1]["stride"], -k), default=None)
    if best is None:
        lines.append("  strides：没有一发通过，没有最大通过的行距")
        largest = "没有一发通过"
    else:
        row = infos[best - 1]
        largest = f"最大通过的行距 {row['stride']} 个元素（{row['stride_bytes']} 字节）"
        lines.append(f"  strides：{largest}（第 {best} 次发射）")
    first_bad = next((k for k, word in enumerate(words, 1) if word == WRONG), None)
    if first_bad is not None:
        row = infos[first_bad - 1]
        width = 2 * row["cols"]
        prefix = expected[first_bad - 1][target.name]
        want = prefix + ev.files[f"{target.name}.in"][len(prefix) :]
        diff = _first_row_difference(ev.files[f"{target.name}.out.{first_bad:02}"], want, width)
        head = (
            f"  strides：第一个不对的行距 {row['stride']} 个元素（{row['stride_bytes']} 字节），"
            f"第 {first_bad} 次发射："
        )
        if diff is None:
            lines.append(head + "输出没错，是哨兵被改")
        else:
            form = _failure_form(desc, ev, first_bad, diff[0], row["stride_bytes"], width)
            lines.append(f"{head}第 {diff[0]} 行、字节偏移 {diff[1]}；形态：{form}")
    if not any(
        row["stride"] not in (0, row["cols"]) and row["crossing"] >= 1 for row in infos
    ):  # 跨 4 KB 的组要有：行距既不是 0 也不是行宽（紧凑），而且有行跨界
        counts = " ".join(f"{k}:{row['crossing']}" for k, row in enumerate(infos, 1))
        why = (
            "没有一次发射是跨 4 KB 的行距组（行距不是 0、不等于行宽、跨界行数不少于 1）：跨 4 KB "
            f"这一组无效，没测到前置条件为什么够用；各次发射的跨界行数 {counts}"
        )
        return (2, "precondition", why), lines, ""
    return None, lines, largest


def judge(desc: probe_desc.ProbeDesc, ev: Evidence, options: Options) -> Outcome:
    """判一份证据；纯函数，不碰文件。检查项按 ITEMS 的次序做，前面的没过就不往下判，剩下的记 SKIP。"""
    items = ALL_ITEMS if STRIDES in options.require else ITEMS  # strides 写进 --require 才判、才列出
    state = dict.fromkeys(items, "SKIP")
    backend = ev.meta.get("backend", "未知")
    dry = False
    sentinel_buffers = desc.roles("sentinel")
    must = set(options.require)
    if desc.in_window_judge:  # 对照关：数值是必过项，不管命令里写没写
        must |= {"outputs"} | ({"sentinels"} if sentinel_buffers else set())

    def finish(
        code: int,
        cls: str,
        head: str,
        conclusion: str = UNJUDGED,
        words: Sequence[str] = (),
        reasons: Sequence[Sequence[str]] = (),
        extra: Sequence[str] = (),
    ) -> Outcome:
        skipped = sum(value == "SKIP" for value in state.values())
        required = " ".join(item for item in items if item in must) or "无"
        scope = f"结论 {desc.id}：{conclusion}；后端 {backend}；跳过 {skipped} 项；必过 {required}"
        lines = [f"探针 {desc.id}（{desc.title}）", "检查项：" + "；".join(f"{i} {state[i]}" for i in items)]
        if _WORD.fullmatch(
            ev.meta.get("drt_version", "")
        ):  # 读到的版本字连解码一起记进证据（读到哪个就记哪个）
            lines.insert(2, f"DeviceRT 版本字：{drt_words.describe(int(ev.meta['drt_version'], 16))}")
        for k, (word, why) in enumerate(zip(words, reasons, strict=True), 1):
            label = probe_refs.launch_label(desc, desc.launches[k - 1])
            lines.append(f"  发射 {k:02}（{label}）：{word}" + (f"：{'；'.join(why)}" if why else ""))
        lines.extend(extra)
        if cls != "ok":
            lines.append(f"{cls}：{head}")
        lines.append(f"结论 {desc.id}：{conclusion}")
        raw = None
        if dry:  # 假后端的证据只能演练：标签只有 PASS 与 BLOCKED，类写 dry_run；本来的结局留在 raw 里
            prefix = "演练：假后端的证据，不是板上的结果"
            head = f"{prefix}；{head}" if code == 0 else f"{prefix}；本来的结局是 {cls}：{head}"
            raw = (code, cls)
            code, cls = (0 if code == 0 else 2), "dry_run"
        return Outcome(code, cls, _note(head, scope), lines, conclusion, tuple(words), raw)

    def gate(item: str, fatal: Fatal | None) -> Outcome | None:
        state[item] = "PASS" if fatal is None else "FAIL"
        return None if fatal is None else finish(*fatal)

    if (stop := gate("backend", _check_backend(ev, options))) is not None:
        return stop
    if missing := [item for item in MANDATORY_ITEMS if item not in options.require]:
        # 在 dry（假后端）标起来之前判，不会被改写成 dry_run：命令本身漏写，不是「演练里本来的结局」
        return finish(
            2,
            "precondition",
            f"必过清单（--require）没把这四项列全：缺 {' '.join(missing)}",
        )
    dry = backend == FAKE_BACKEND
    if (stop := gate("evidence", _check_evidence(desc, ev, options))) is not None:
        return stop
    planned = len(desc.launches)
    done, unjudged = _completed(desc, ev) if options.partial else (planned, [])  # 不带 --partial：全部都要齐
    if (stop := gate("launches", _check_launches(desc, ev, done if options.partial else None))) is not None:
        return stop
    fatal, expected = _check_inputs(desc, ev)
    if (stop := gate("inputs", fatal)) is not None:
        return stop

    wrong_out, wrong_sentinel = _compare(desc, ev, expected[:done])
    reasons = [outs + sentinels for outs, sentinels in zip(wrong_out, wrong_sentinel, strict=True)]
    words = tuple(WRONG if why else RIGHT for why in reasons)
    conclusion = WRONG if WRONG in words else RIGHT
    state["outputs"] = ("FAIL" if any(wrong_out) else "PASS") if done else "SKIP"
    state["sentinels"] = ("FAIL" if any(wrong_sentinel) else "PASS") if sentinel_buffers and done else "SKIP"
    strides_fatal: Fatal | None = None
    extra: list[str] = []
    largest = ""
    if STRIDES in must and done == planned:  # --partial 证据不齐时不判行距表：下面按「必过项被跳过」挡下
        strides_fatal, extra, largest = _check_strides(desc, ev, words, expected)
        state[STRIDES] = "PASS" if strides_fatal is None else "FAIL"
        if strides_fatal is not None:
            extra.append(f"  strides：没过：{strides_fatal[1]}：{strides_fatal[2]}")
    skipped_required = [item for item in items if item in must and state[item] == "SKIP"]
    failed = [item for item in NUMERIC_ITEMS if item in must and state[item] == "FAIL"]
    if done < planned:
        # 只在 --partial 下走到：判了的照出结论词；必过项不对是 FAIL，否则 BLOCKED，都不是 PASS
        state["launches"] = "FAIL"
        head = _partial_head(words, planned, int(ev.meta["launch_delta"]), unjudged[done])
        every = (*words, *[UNJUDGED] * (planned - done))
        why_not = [*reasons, *([why] for why in unjudged[done:])]
        conclusion = WRONG if WRONG in every else UNJUDGED
        if failed and not skipped_required:
            # 板上算错比证据不齐更强，不被 BLOCKED 盖掉；必过项被跳过是配置错，照旧先挡下
            first = next(why[0] for why in reasons if why)
            note = f"必过项 {' '.join(failed)} 不对：{head}；{first}"
            return finish(1, "numeric_mismatch", note, conclusion, every, why_not)
        if skipped_required:
            head += f"；必过项被跳过：{' '.join(skipped_required)}（必过项的 skip 数要为 0）"
        return finish(2, "evidence_incomplete", head, conclusion, every, why_not)
    if skipped_required:
        why = f"必过项被跳过：{' '.join(skipped_required)}（必过项的 skip 数要为 0）"
        return finish(2, "evidence_incomplete", why, conclusion, words, reasons, extra)
    if failed:
        first = next(why[0] for why in reasons if why)
        note = f"必过项 {' '.join(failed)} 不对：{first}"
        return finish(1, "numeric_mismatch", note, conclusion, words, reasons, extra)
    if strides_fatal is not None:
        return finish(*strides_fatal, conclusion, words, reasons, extra)
    wrong = words.count(WRONG)
    head = f"{len(words)} 次发射都判了" + (f"，{wrong} 次板上不对（结论，不是窗口的 FAIL）" if wrong else "")
    if largest:
        head += f"；strides：{largest}"
    return finish(0, "ok", head, conclusion, words, reasons, extra)


def synthesize(desc: probe_desc.ProbeDesc) -> Evidence:
    """按主机参照造一份「板上全对」的证据（后端写 dort）；只给自测与测试用，不是任何一次运行的证据。"""
    inputs = probe_refs.make_inputs(desc)
    fill = bytes([desc.sentinel_fill if desc.sentinel_fill is not None else probe_refs.POISON])
    files = {f"{buffer.name}.in": inputs.get(buffer.name, fill * buffer.nbytes) for buffer in desc.layout}
    for k, launch in enumerate(desc.launches, 1):
        want = probe_refs.expected_outputs(desc, inputs, launch)
        for buffer in desc.roles("out", "inout", "sentinel"):
            uploaded = files[f"{buffer.name}.in"]
            prefix = want.get(buffer.name, b"")  # 哨兵不在 want 里，数据之后的尾巴也不归参照管：都原样读回
            files[f"{buffer.name}.out.{k:02}"] = prefix + uploaded[len(prefix) :]
    meta = {
        "probe": desc.id,
        "backend": BACKEND,
        "drt_version": f"0x{KNOWN_DRT_WORDS[-1]:08x}",
        "status": "Success",
        "launch_delta": str(len(desc.launches)),
        "elf_hash": " ".join(["0" * 16] * 2),
    }
    return Evidence(meta, files)


def self_test(desc: probe_desc.ProbeDesc) -> list[str]:
    """红绿自测：喂主机参照算出的输出应判「板上对」；改一位应判「板上不对」，而且只有被改的那一次发射不对。

    返回没过的说明，空表示全过。逐次发射各改一回：先改第一块 out 或 inout 缓冲，有哨兵缓冲再改第一块哨兵；
    每块改第一个字节与最后一个字节各一回（最后一个字节落在尾巴里，尾巴没人核就判不出来）。
    """
    has_sentinel = bool(desc.roles("sentinel"))
    options = Options(require=tuple(item for item in ITEMS if has_sentinel or item != "sentinels"))
    problems: list[str] = []
    green = judge(desc, synthesize(desc), options)
    if (green.code, green.conclusion) != (0, RIGHT) or set(green.per_launch) != {RIGHT}:
        problems.append(f"喂主机参照算出的输出，没判成板上对：{green.conclusion}（{green.note}）")
    count = len(desc.launches)
    for k in range(1, count + 1):
        for kind, buffers in (("输出", desc.roles("out", "inout")), ("哨兵", desc.roles("sentinel"))):
            if not buffers:
                continue
            for at, where in ((0, "第一个字节"), (-1, "最后一个字节")):
                ev = synthesize(desc)
                name = f"{buffers[0].name}.out.{k:02}"
                data = bytearray(ev.files[name])
                data[at] ^= 1
                ev.files[name] = bytes(data)
                red = judge(desc, ev, options)
                only_k = tuple(WRONG if j == k else RIGHT for j in range(1, count + 1))
                if red.per_launch != only_k or red.conclusion != WRONG:
                    seen = " ".join(red.per_launch)
                    problems.append(f"{kind}改一位（发射 {k:02}，{where}），没判成只有这一次不对：{seen}")
    return problems


def _self_test_all(directories: Sequence[str]) -> Outcome:
    lines: list[str] = []
    failed: list[str] = []
    for directory in directories:
        desc = probe_desc.load(directory)
        problems = self_test(desc)
        lines.append(f"自测 {desc.id}：{'没过' if problems else '全过'}（{len(desc.launches)} 次发射）")
        lines += [f"  - {problem}" for problem in problems]
        if problems:
            failed.append(desc.id)
    if failed:
        return Outcome(
            2, "script_error", f"自测没过：{' '.join(failed)}；判卷脚本自己有毛病，不能拿它判证据", lines
        )
    return Outcome(0, "ok", f"自测 {len(directories)} 个探针：喂参照判对，逐次改一位只判那一次不对", lines)


class UsageError(Exception):
    """命令行写错了：判成 BLOCKED precondition，不是 argparse 的默认退出。"""


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise UsageError(message)


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="probe_judge.py",
        allow_abbrev=False,
        description="单算子探针的判卷：只读证据目录，每个探针一个结论词。退出码 0 PASS / 1 FAIL / 2 BLOCKED，"
        "最后一行是判定行；详见本文件开头的说明。",
    )
    parser.add_argument(
        "paths", nargs="*", metavar="目录", help="<探针目录> <证据目录>；--self-test 时是探针目录"
    )
    parser.add_argument(
        "--backend",
        choices=[BACKEND],
        default=BACKEND,
        help="要判哪个后端的证据：只认 dort（假后端要加 --allow-fake）",
    )
    parser.add_argument(
        "--require",
        metavar="项名,项名,…",
        help=f"必过清单（必给，写死在窗口命令里）：{' '.join(ALL_ITEMS)}（strides 只给运行期行距的探针）",
    )
    parser.add_argument(
        "--allow-fake", action="store_true", help="也收假后端的证据，判成 dry_run（演练，不是窗口的 PASS）"
    )
    parser.add_argument(
        "--allow-unknown-drt",
        action="store_true",
        help="放行不在已知集里的 DeviceRT 版本字；显式放行要先报负责人",
    )
    parser.add_argument(
        "--partial",
        action="store_true",
        help="证据不齐时（末发卡板之类）只判完成的发射：这些发射照常出结论词，没完成的写未判；"
        "判了的里必过项不对是 FAIL numeric_mismatch，否则 BLOCKED evidence_incomplete，不会是 PASS；"
        "证据其实是齐的，加不加一样；不能与 --self-test 同用",
    )
    parser.add_argument(
        "--self-test", action="store_true", help="红绿自测：不读证据，用说明与主机参照自己造证据判一遍"
    )
    return parser


def parse_require(raw: str | None) -> tuple[str, ...]:
    ids = tuple(part.strip() for part in (raw or "").split(",") if part.strip())
    if not ids:
        raise UsageError(f"要给 --require（必过清单，写死在窗口命令里；项名：{' '.join(ALL_ITEMS)}）")
    unknown = [item for item in ids if item not in ALL_ITEMS]
    if unknown:
        raise UsageError(f"--require 里有不认识的项名 {unknown}；项名：{' '.join(ALL_ITEMS)}")
    return ids


def run(args: argparse.Namespace) -> Outcome:
    if args.self_test:
        if args.partial:
            raise UsageError("--partial 只用于判证据，不能与 --self-test 同用")
        if not args.paths:
            raise UsageError("--self-test 要至少一个探针目录")
        return _self_test_all(args.paths)
    if len(args.paths) != 2:
        raise UsageError(f"要两个目录：<探针目录> <证据目录>，给了 {len(args.paths)} 个")
    require = parse_require(args.require)
    desc = probe_desc.load(args.paths[0])
    options = Options(require, args.allow_fake, args.allow_unknown_drt, args.partial)
    return judge(desc, load_evidence(Path(args.paths[1])), options)


def _configure_streams() -> None:
    """标准输出与标准错误一律按 UTF-8 写：C 语言环境下默认编码写不出中文。"""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def main(argv: Sequence[str] | None = None) -> int:
    """入口。任何没想到的异常按 2 退出并写 script_error（Python 默认的 1 会被误读成 FAIL）。"""
    _configure_streams()
    try:
        outcome = run(build_parser().parse_args(argv))
    except SystemExit as stop:  # --help：退出 0，不是一次运行，没有判定行
        return stop.code if isinstance(stop.code, int) else 2
    except UsageError as error:
        outcome = Outcome(2, "precondition", f"用法错误：{error}", [USAGE])
    except probe_desc.DescError as error:
        outcome = Outcome(2, "precondition", f"探针说明不合格：{error}")
    except KeyboardInterrupt:
        outcome = Outcome(2, "script_error", "被中断（KeyboardInterrupt）")
    except Exception as error:  # noqa: BLE001 - 脚本自己的毛病要按 2 退出，不能让默认的 1 被误读成 FAIL
        traceback.print_exc()
        outcome = Outcome(2, "script_error", f"{type(error).__name__}: {error}")
    for line in outcome.lines:
        print(line)
    print(verdict_line(outcome.code, outcome.cls, outcome.note), flush=True)
    return outcome.code


if __name__ == "__main__":
    sys.exit(main())
