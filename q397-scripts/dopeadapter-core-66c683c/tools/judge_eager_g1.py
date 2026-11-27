#!/usr/bin/env python3
"""第一个上板窗口的判卷：对照关 `g1a-1` 与 Triton vadd 经新路线的位级关 `n1`。

只用标准库，`python3 -I` 下跑；要与同目录的 judge_eager_common.py 一起带走。判定行的格式、失败怎么归类、
驱动证据的格式、必过清单与演练的规矩，都写在 judge_eager_common.py 的模块文档
里，这里只写这两个关口各自的东西。

用法：

    python3 -I tools/judge_eager_g1.py --gate n1|g1a-1 <证据目录> --backend dort \\
        --require 项名,项名,… [--allow-fake] [--allow-unknown-drt]

检查项：n1 是 backend、evidence、launches、elf_hash、inputs、outputs，都进 `--require`；g1a-1 的必过项是
backend、evidence、launches、inputs、outputs，`elf_hash` 是条件项（见 g1a-1 一节）。发射计数不对判 FAIL
`behavior_mismatch`（栈没按期望发射，比如回退了 CPU）；探针的判卷判 BLOCKED `evidence_incomplete`（证据与
探针计划不符），两边各保留。

## n1：`@triton.jit` 的 vadd 经新路线（TTIR → 标准 MLIR → CalVX → ELF，kabi 发射）与设备层 launch

三个规模 n = 1024、5000、103304（bf16，grid = ⌈n / 1024⌉），每个规模一条语句、恰好一次发射，输出与主机
bf16 的 a + b 逐位相同。日志是 v2（形态 K，kabi）；窗口里的发射都要放行 pending 的构造（这条链上没有任何
构造上过板，能力表里用到的构造都是 pending）：驱动开设备时给设备级的开关，在 meta.txt 里记设备层报的
`allow_pending = yes`（写进窗口记录），发射日志里每次发射也都写 yes。证据是驱动证据
（格式见 judge_eager_common.py），case 名与文件：

    n1024、n5000、n103304  →  <case>.in0、<case>.in1、<case>.want、<case>.out；meta.txt 里 gate = n1

驱动怎么写：开设备（`launches/` 就在证据目录里）、过版本字闸之后，每个规模依次：生成输入落盘
`<case>.in0`、`<case>.in1`，记 `launches_before`，装配、发射，读回输出落盘 `<case>.out`，记
`launches_after`；torch CPU 的 bf16 加法结果落盘 `<case>.want`；`recorded_elf_hash` 是窗口计划在窗前
记下的。哪个规模被拒绝或出了故障，驱动就停下：那条语句的 `outcome` 记成 `refused:<码>`、`job_fault` 或
`device_fault`（只要 `<case>.in0`、`<case>.in1`，`.want`、`.out` 写了也不看），后面没跑的规模逐个记
`outcome = skipped`（只记名字与结局，没有文件；写法与次序见 judge_eager_common.py）；什么也不记的，判卷按
证据不全判 BLOCKED。驱动在 dort 一臂装配出镜像之后、发射之前，还核一道两核 ELF 的哈希与窗前记下的：对不上就
不发射，这一条记成 `refused:elf_hash_mismatch`（驱动自己的码，不是设备层的；计数不动，窗前记下的哈希照写），
判卷判 BLOCKED `precondition`，不是 `other`。数值不对不是停下的理由：照常记 `ok`、往下跑，对错由判卷自己比。

## g1a-1：对照关（旧路线，dort 副本里 `jit_vadd` 示例的输出）

一期上板窗口不做这一关（旧链不移植，旧二进制在不在板机上没核实）；判卷留着它，读的是示例自己的 run.txt，
与发射日志的格式无关，没有改。

对照关（示例在第一个不过的地方自己停下、自己判 `result`；驱动证据里的 `skipped` 与它无关）用来分清毛病出在
发射链路还是新编译器：`jit_vadd vadd.mlir --device <板号> --out <新目录> --sizes
1024,5000,103304 --known-drt 0x03000100,0x03010101` 的输出目录。它不经过我方的设备层、没有发射计数，所以
「发射计数」这一项判的是示例自己的计数：常驻程序数逐规模恰好加 1（每个规模新载入一个程序，命中那一轮不再
载入）。判据：每个规模的冷发射与命中一轮的输出都与主机 bf16 的 a + b 逐位相同；记下 `status()`、
DeviceRT 版本字与 `last_fault()` 的读数。读：

    run.txt     `键 = 值` 的头（第一行是 backend = …，其后有 tool = jit_vadd、mode = sizes）、记录行
                （`open …`、每个规模一条 `size n=… a=… b=… y=… elf0_fnv=… elf1_fnv=… deployed=…`、
                `end …`，值里没有空白）、最后四行 note、class、code、result（缺 result = 就是没写全）
    sizes_n<n>_a.bin、_b.bin                输入（小端 bf16，先于发射落盘）
    sizes_n<n>_want.bin                     示例自己算的主机 bf16 期望值
    sizes_n<n>_out_cold.bin、_out_hit.bin   冷发射与命中一轮读回的输出

判卷自己用输入重算主机 bf16 的 a + b，示例存的 `want` 要与它逐位相同（对不上，两份参照谁对说不清，不下
结论）。示例自己判了 FAIL 或 BLOCKED 的，原样带出它的类（`result`、`class`、`code` 三行）；`open` 记录的
`status` 不是 Success 判 `hardware_lifecycle_failure`，`drt` 不在已知集或读不到判 `env_blocked`（显式放行
`--allow-unknown-drt`），`open` 与 `end` 两条记录里 `last_fault` 不是 `none` 判 `job_fault`（`job_level`）
或 `device_fault+needs_recovery`（`device_level`）。示例被杀、run.txt 没写全（缺 `result` 一行）时，读得出来的
这几个读数照样判：`last_fault` 的故障是 FAIL，排在 status 与版本字的闸前面（设备级在作业级前面），「没写全」
排在最后；记录不是恰好一条的不读。示例自己判了 `result` 的，原样带出它的类，不再读这些读数。

`elf_hash`（条件项，不是必过项，不进 `--require`）：对照关的 ELF 是 dort 在会话里现编的，a、b、y 的地址来自
会话分配器，窗前不开设备就记不下地址，所以它不是必过项。窗前记下的哈希放在证据目录的 `meta.txt`（窗口脚本在
收完示例的输出之后补进去，格式同驱动证据，只用下面两种键，`gate = g1a-1`）：

    case.<k>.recorded_addrs = 0x… 0x… 0x…   第 k 个规模（1024、5000、103304 依次为 1、2、3）烘进 kernel
                                            的 a、b、y 地址
    case.<k>.recorded_elf_hash = 0x… 0x…    同一次编译出的两份 ELF 的哈希（FNV-1a 64 位：偏移
                                            0xcbf29ce484222325，乘数 0x100000001b3，逐字节先异或再乘；
                                            `size` 记录里的 elf0_fnv、elf1_fnv 就是它）

只有这次运行里的 a、b、y 与窗前记下的三个地址逐个相同，哈希才可比（地址变了哈希必然变，那不是编译产物变了）：
地址相同、哈希不同判 FAIL `behavior_mismatch`（同样的输入编出了不同的产物）；地址不同或窗前没记的规模，哈希
不判，只在报告与判定行补充里记一笔（`elf_hash 没比：…`），不判 BLOCKED，也不算必过项被跳过。没有 `meta.txt` 时
三个规模都不判。n1、G2 与探针的 `elf_hash` 仍是必过项：那些镜像是我们自己装配的，窗前能在假后端上记下。
"""

from __future__ import annotations

import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

# python3 -I 不把脚本所在目录放进 sys.path：自己加，只加本目录，不加当前目录；加在最后，标准库先找，
# 旁边多出来的同名文件（判卷是拷到别的机器上跑的）抢不到它的位置。
sys.path.append(str(Path(__file__).resolve().parent))
import judge_eager_common as common  # noqa: E402

N1_SIZES = (1024, 5000, 103304)
G1A1_SIZES = (1024, 5000, 103304)
RUN = "run.txt"
broken, fail, block = common.broken, common.fail, common.block


@dataclass
class RunTxt:
    """run.txt 读进来的样子：键值行（含次序）、记录行（标签加键值）、读不通的地方。"""

    kv: dict[str, str] = field(default_factory=dict)
    keys: list[str] = field(default_factory=list)
    records: list[tuple[str, dict[str, str]]] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    def one(self, tag: str) -> dict[str, str] | None:
        found = [record for name, record in self.records if name == tag]
        return found[0] if len(found) == 1 else None

    def sizes(self) -> list[dict[str, str]]:
        return [record for name, record in self.records if name == "size"]


def parse_run(text: str) -> RunTxt:
    run = RunTxt()
    for line_no, raw in enumerate(text.split("\n"), 1):
        line = raw.strip()
        if not line:
            continue
        if " = " in line:
            key, _, value = line.partition(" = ")
            if key in run.kv:
                run.problems.append(f"run.txt 第 {line_no} 行：键 {key} 写了两遍")
            run.kv[key] = value
            run.keys.append(key)
            continue
        tag, *fields = line.split()
        record: dict[str, str] = {}
        for item in fields:
            name, equals, value = item.partition("=")
            if equals:
                record[name] = value
            else:
                run.problems.append(f"run.txt 第 {line_no} 行：「{item}」不是 键=值")
        run.records.append((tag, record))
    return run


def drt_word(text: str) -> int | None:
    return int(text, 16) if re.fullmatch(r"0[xX][0-9a-fA-F]{1,8}", text) else None


def status_problem(where: str, record: dict[str, str]) -> common.Problem | None:
    """`open`、`end` 记录里的 status：不是 Success 是 BLOCKED `hardware_lifecycle_failure`。"""
    if record.get("status") != "Success":
        return block(
            "hardware_lifecycle_failure", f"{where} 记录里 status 是 {record.get('status')!r}，不是 Success"
        )
    return None


def fault_problem(where: str, record: dict[str, str]) -> common.Problem | None:
    """`open`、`end` 记录里的故障分级：job_level、device_level 是 FAIL，不认识的写法是证据写坏了。"""
    fault = record.get("last_fault")
    if fault == "job_level":
        return fail("job_fault", f"{where} 记录里 last_fault 是 job_level：会话的故障分级记着一次作业级故障")
    if fault == "device_level":
        return fail("device_fault+needs_recovery", f"{where} 记录里 last_fault 是 device_level：设备级故障")
    if fault != "none":
        return broken(f"{where} 记录里 last_fault 是 {fault!r}，要 none、job_level 或 device_level")
    return None


def readings_problems(run: RunTxt, options: common.Options) -> list[common.Problem]:
    """`open`、`end` 两条记录里读得出来的读数：status、DeviceRT 版本字、last_fault（各要恰好一条才读）。

    次序就是判定的次序：确认的不通过（last_fault 的故障，设备级在作业级前面）在前，BLOCKED 的闸在后。
    """
    opened, ended = run.one("open"), run.one("end")
    found: list[common.Problem | None] = []
    if opened is not None:
        word = drt_word(opened.get("drt", ""))
        found += [status_problem("open", opened), fault_problem("open", opened)]
        found.append(common.drt_problem(word, run.kv["backend"], options))
    if ended is not None:
        found += [status_problem("end", ended), fault_problem("end", ended)]
    device = common.FAULT_CLASSES["device_fault"]
    problems = [problem for problem in found if problem]
    return sorted(problems, key=lambda problem: (problem[0] != 1, problem[1] != device))  # 稳定排序


def run_problems(run: RunTxt, options: common.Options) -> list[common.Problem]:
    """run.txt 的结构、示例自己的判定、`open` 与 `end` 两处的读数、size 记录的名单；空表是没有毛病。

    示例自己判了 FAIL 或 BLOCKED 的，原样带出它的类，不再读别的。run.txt 没写全（示例被杀，缺 result 一行）
    时，读得出来的读数照样判，「没写全」排在最后：last_fault 里的故障不能被缺尾盖住。
    """
    if run.problems:
        return [broken("；".join(run.problems))]
    if run.kv.get("tool") != "jit_vadd" or run.kv.get("mode") != "sizes":
        why = f"不是 jit_vadd --sizes 的证据（tool = {run.kv.get('tool')}，mode = {run.kv.get('mode')}）"
        return [broken(why)]
    if run.keys[-1:] != ["result"] or any(key not in run.kv for key in ("note", "class", "code")):
        unfinished = broken("run.txt 没写全：最后一行要是 result =（缺 result = 就是没写全）")
        return [*readings_problems(run, options), unfinished]
    result, cls, code = run.kv["result"], run.kv["class"], run.kv["code"]
    consistent = (
        result in common.EXIT_CODES
        and code == str(common.EXIT_CODES.get(result))
        and result in common.VERDICTS_OF.get(cls, ())
    )
    if not consistent or (result == "PASS") != (cls == "ok"):
        return [broken(f"run.txt 的结果自相矛盾：result = {result}，class = {cls}，code = {code}")]
    if result != "PASS":
        return [(common.EXIT_CODES[result], cls, f"跑作业的程序自己判了 {result}（{cls}）：{run.kv['note']}")]
    if run.one("open") is None or run.one("end") is None:
        return [broken("run.txt 里要恰好一条 open 记录与一条 end 记录")]
    if readings := readings_problems(run, options):
        return readings
    got = [record.get("n") for record in run.sizes()]
    if got != [str(n) for n in G1A1_SIZES]:
        return [broken(f"size 记录要恰好是规模 {list(G1A1_SIZES)} 各一条（按这个次序），读到 {got}")]
    return []


def read_size_files(path: Path) -> dict[str, bytes] | common.Problem:
    files: dict[str, bytes] = {}
    for n in G1A1_SIZES:
        for suffix in ("a", "b", "want", "out_cold", "out_hit"):
            name = f"sizes_n{n}_{suffix}.bin"
            try:
                files[name] = (path / name).read_bytes()
            except OSError as error:
                return broken(f"证据文件 {name} 缺或读不了（{error.__class__.__name__}）")
            if len(files[name]) != 2 * n:
                return broken(f"证据文件 {name} 有 {len(files[name])} 字节，要 {2 * n}")
    return files


def supplement(path: Path) -> tuple[dict[str, str], common.Problem | None]:
    """窗前记下的哈希与地址（meta.txt）：可以没有；有就要写得对、关口名对得上。"""
    if not (path / "meta.txt").exists():
        return {}, None
    meta, problems = common.read_meta(path / "meta.txt")
    if problems:
        return meta, broken("；".join(problems))
    if meta.get("gate") != "g1a-1":
        return meta, broken(f"meta.txt 是关口 {meta.get('gate')!r} 的，不是 'g1a-1' 的")
    return meta, None


def sizes_problems(run: RunTxt) -> list[common.Problem]:
    """发射计数这一项：常驻程序数逐规模恰好加 1（每个规模新载入一个程序，命中那一轮不再载入）。"""
    problems = []
    for index, (n, record) in enumerate(zip(G1A1_SIZES, run.sizes(), strict=True), 1):
        if record.get("deployed") != str(index):
            seen = record.get("deployed")
            why = f"n{n}：发射之后设备上常驻 {seen} 个程序，要 {index}（每个规模只新载入一个）"
            problems.append(fail("behavior_mismatch", why))
    return problems


def elf_problems(run: RunTxt, meta: dict[str, str]) -> tuple[list[common.Problem] | None, list[str], str]:
    """条件项：哈希只在地址与窗前记下的相同时才可比，相同而哈希不同是 FAIL，比不了的规模只记一笔。

    返回问题（None 是一个规模也没比上）、给报告的说明、给判定行补充的一句。
    """
    problems: list[common.Problem] = []
    notes: list[str] = []
    not_compared: list[int] = []
    compared = 0
    for k, (n, record) in enumerate(zip(G1A1_SIZES, run.sizes(), strict=True), 1):
        actual = common.hash_pair(f"{record.get('elf0_fnv', '')} {record.get('elf1_fnv', '')}")
        recorded = common.hash_pair(meta.get(f"case.{k}.recorded_elf_hash", ""))
        try:
            ours = tuple(common.number(record.get(key, "")) for key in ("a", "b", "y"))
            theirs = tuple(common.number(word) for word in meta.get(f"case.{k}.recorded_addrs", "").split())
        except ValueError:
            return [broken(f"n{n} 的 size 记录或窗前记下的地址写不对（a、b、y 要是三个数）")], notes, ""
        if actual is None:
            return [broken(f"n{n} 的 size 记录里 elf0_fnv、elf1_fnv 写得不对")], notes, ""
        if recorded is None or len(theirs) != 3:
            not_compared.append(n)
            notes.append(f"  n{n}：elf_hash 不判（窗前没记哈希与地址）")
        elif theirs != ours:
            not_compared.append(n)
            before, now = (" ".join(f"0x{word:x}" for word in words) for words in (theirs, ours))
            notes.append(f"  n{n}：elf_hash 不判（地址不同，哈希不可比：窗前记的 {before}，这次是 {now}）")
        else:
            compared += 1
            if actual != recorded:
                got, want = common.hash_text(actual), common.hash_text(recorded)
                why = f"n{n} 的 elf_hash 是 {got}，窗前记下的是 {want}（地址相同而哈希不同：编译产物变了）"
                problems.append(fail("behavior_mismatch", why))
            else:
                notes.append(f"  n{n}：elf_hash {common.hash_text(actual)}，与窗前记下的相同")
    if not_compared:
        listed = "、".join(f"n{n}" for n in not_compared)
        brief = f"elf_hash 没比：{listed}（窗前没记，或地址与窗前记下的不同）"
    else:
        brief = "elf_hash 与窗前记下的相同"
    return (problems or ([] if compared else None)), notes, brief


def judge_g1a1(gate: common.Gate, path: Path, options: common.Options) -> common.Outcome:
    try:
        text = (path / RUN).read_text(encoding="utf-8")
    except FileNotFoundError:
        text = None
    except (OSError, ValueError) as error:
        return common.stop(gate, 2, "evidence_incomplete", f"读不了 {RUN}：{error}")
    run = parse_run(text or "")
    backend = run.kv.get("backend") if run.keys[:1] == ["backend"] else None
    why = ["没有 run.txt"] if text is None else run.problems or ["run.txt 的第一行不是 backend = …"]
    report = common.opening(gate, options, backend, why)
    if isinstance(report, common.Outcome):
        return report
    report.waive(
        common.drt_waiver(
            drt_word((run.one("open") or {}).get("drt", "")), run.kv.get("backend", common.BACKEND), options
        )
    )
    meta, meta_bad = supplement(path)  # 窗前记下的哈希与地址：坏了只让 elf_hash 这一项没得比，别的照判
    run_bad = run_problems(run, options)  # 示例自己的判定在前：它判了 FAIL 就原样带出，补充的毛病另列
    evidence = [*run_bad, *([meta_bad] if meta_bad else [])]
    sizes: dict[str, bytes] = {}
    if not run_bad:
        read = read_size_files(path)
        if isinstance(read, tuple):
            evidence.append(read)
        else:
            sizes = read
    report.add("evidence", evidence)
    if run_bad or not sizes:
        return report.finish()
    report.add("launches", sizes_problems(run))
    elf, notes, elf_brief = elf_problems(run, {} if meta_bad else meta)
    report.add("elf_hash", elf)
    inputs: list[common.Problem] = []
    refs: dict[int, bytes] = {}
    for n in G1A1_SIZES:
        first, second, want = (sizes[f"sizes_n{n}_{suffix}.bin"] for suffix in ("a", "b", "want"))
        inputs += common.operand_problems(f"n{n}", first, second)
        if problem := common.reference_problem(f"n{n}", first, second, want):
            inputs.append(problem)
        words = common.bf16_add_words(common.unpack_words(first), common.unpack_words(second))
        refs[n] = common.pack_words(words)
    report.add("inputs", inputs)
    outputs: list[common.Problem] = []
    for n in G1A1_SIZES:
        for suffix, label in (("out_cold", "冷发射"), ("out_hit", "命中一轮")):
            got = sizes[f"sizes_n{n}_{suffix}.bin"]
            if got != refs[n]:
                outputs.append(fail("numeric_mismatch", common.first_diff(f"n{n} {label}", got, refs[n])))
    report.add("outputs", None if inputs else outputs)
    opened, ended = run.one("open") or {}, run.one("end") or {}
    readings = f"status={opened.get('status')} drt={opened.get('drt')} last_fault={ended.get('last_fault')}"
    report.lines += [*notes, f"  读数：{readings}（open 与 end 两处的 status、last_fault 都核过）"]
    report.summary = f"{len(G1A1_SIZES)} 个规模的冷发射与命中一轮都逐位相同；{readings}；{elf_brief}"
    return report.finish()


# 对照关的 ELF 是 dort 在会话里现编的、地址来自会话分配器，窗前记不下：elf_hash 是条件项，不是必过项
ITEMS_G1A1 = tuple(item for item in common.ITEMS_KERNEL if item != "elf_hash")

GATES = {
    "g1a-1": common.Gate("g1a-1", ITEMS_G1A1, judge_g1a1, conditional=("elf_hash",)),
    "n1": common.driver_gate("n1", tuple(common.Case(f"n{n}", n) for n in N1_SIZES)),
}


def main(argv: Sequence[str] | None = None) -> int:
    return common.main("judge_eager_g1.py", GATES, argv)


if __name__ == "__main__":
    sys.exit(main())
