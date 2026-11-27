#!/usr/bin/env python3
"""一期上板窗口 kabi 关口的判卷：②a、②b（最小 kernel）、⑤、⑥（一期 kernel 集、grid 大于 1）。

只用标准库（f32 加的参照用核心的 `dopeadapter.hwf32`，用到才 import），`python3 -I` 下跑；要与同目录的
judge_eager_common.py、judge_recipes.py、kabi_journal.py、drt_words.py 一起带走。
判定行、失败怎么归类、驱动证据的通用格式、必过清单与演练的规矩见
judge_eager_common.py；发射日志 v2 的读法与取值规则见 kabi_journal.py；这里只写 kabi 关口各自的东西。

用法：

    python3 -I tools/judge_eager_k1.py --plan <计划文件> --gate <关口> <证据目录> --backend dort \\
        --require 项名,项名,… [--allow-fake] [--allow-unknown-drt]

`--gate` 是计划文件里的 `gate` 字段（一份计划只有一个关口，判卷核两者一致）。用法行在测试里原样跑过
（`tests/rt/test_m16_s2_kabi.py`）：窗口计划照抄它。

关口名、case 表与窗前记下的东西都在**计划文件**里（JSON，随窗口计划钉 sha256，窗内不改；驱动读同一份）：
不在判卷代码里写死，因为各关用的 kernel 不同（②a 是 docc 自带的 vadd，②b 是手写探针，⑤ 是一期 kernel 集）。

    {"gate": "s2a", "kernel": "vadd", "dtype": "bf16", "expansion": "single",
     "recorded": {"kernel_id": "0x1f3a9c07", "elf_hash": "0x… 0x…",
                  "kabi": {"version": 1, "max_words": 70, "ptr_end": "0x4000000000",
                           "overlap": "writer_only"}},
     "sentinel": {"fill": "0xa5", "bytes": 512},
     "cases": [{"name": "set1_t1", "elements": 256, "extent": 512, "input": "t1",
                "scalars": {}, "grid": [1, 1, 1]}, …]}

- `extent` 是输出缓冲 c 的字节数（写长按 32 B 取整），其中前面一段是有效前缀（多长由这个 kernel 的做法定，
  bf16 加是 `2 × elements`）；
- `scalars` 是这个 case 的标量实参（按名字），`grid` 是这次发射的 grid：判卷拿它们对日志里实际用的值；
- `input` 是 `t1`（小整数，和精确，隔离寻址与搬运问题）或 `t2`（有限随机值，验舍入）；
- `dtype` 与 `driver` 段（各 kernel 的固定参数）由计划顶层 `kernel` 的**做法**读：`dtype`、有效前缀、`.in0`、
  `.in1` 的个数与长度、参照都按它来，不写死成 bf16 加。登记的 kernel 与每一种做法的约定见 judge_recipes.py
  的文档（`add_block`、`add_grid`、`add_masked`、`add_masked_f32`、`splat`、`broadcast_kernel`、
  `where_kernel`）；没登记的（②a 的 vadd、②b 与 ④ 的探针）是 bf16 加、只收 `dtype = bf16`。参照在判卷里
  **自己独立算**（f32 加用核心的 `dopeadapter.hwf32.hw_add`），驱动存的 `.want` 要与它逐位相同，不然不下结论。

## 驱动证据（在通用的驱动证据之上加的东西；格式的通则见 judge_eager_common.py）

meta.txt 另有：

- `kernel_id`（镜像的）、`recorded_kernel_id`；
  （旧证据里的 `captable_version`、`recorded_captable_version` 与计划里的 `recorded.captable`：
  已不再要求、不再核，读到照收、忽略）
- `kabi_info`（`dev.info()["kabi"]`：版本、字数、指针上限、相交规则，空格隔开）、`recorded_kabi_info`；
- `loads_delta`（整个运行里 `stats()["loads"]` 的增量）、`sentinel_fill`；
- 每个 case：`case.<k>.loaded`（`LaunchReport.loaded`，yes｜no）、`case.<k>.addr`（a、b、c 三块缓冲的起址，
  `0x…` 空格隔开）、`case.<k>.scalar.<名字>`；
- 跑成功的 case 另记发射开销：`case.<k>.jobs`（设备层 `stats()["jobs"]` 的增量，一次发射 grid 乘积个作业）、
  `case.<k>.launch_ms`（这次 `launch` 调用的主机墙钟，毫秒，三位小数）、`case.<k>.host_us_per_job`（
  `launch_ms × 1000 ÷ jobs`，微秒，一位小数）。

每个 case 的文件：`<case>.in0`、`.in1`（有效输入；没有输入的 kernel 是空文件）、`.want`、
`.out`（c 的有效前缀）、`.tail`（c 的 extent 里有效前缀之后的字节）、`.rb0`、`.rb1`（a、b 整块读回）、
`.sent_lo`、`.sent_hi`（c 前后两块哨兵缓冲读回）。

## 检查项（`--require` 的项名；通用的六项见 judge_eager_common.py）

- `kernel_id`   日志里每次发射的 `kernel_id` 等于镜像的、窗前记下的（计划里的）：不同就不是演练过的 kernel。
- `kabi_writes` 每个作业的写表含 `R_ID` 与全部参数字，且对得上驱动**打算用**的实参：指针字是
                `case.<k>.addr` 右移 6，标量字是 `case.<k>.scalar.*`，发射字由 grid 与 expansion 定。
                日志自己前后自洽（写表与日志里的实参）由 `launches` 项核；这一项核日志里用的地址与标量
                就是驱动记下的、写表的每个字都在；**另核日志里这次发射的 grid 与标量实参等于计划里这个
                case 的值**（驱动自己传错、三处一致地错，只有拿窗前定下的计划才比得出来；不符判 FAIL
                `behavior_mismatch`）。
- `sentinels`   c 的 extent 里有效前缀之后的字节、前后两块哨兵缓冲一位不变（都是 `sentinel_fill`）；a、b
                读回与上传逐字节相同（dm0 不写）。什么也没写的 kernel 不能靠上一发的输出蒙混过关：
                驱动每次发射前把全部缓冲恢复成第一发前的样子。
- `loads`       同一镜像只载入一次：`loads_delta` 为 1；`LaunchReport.loaded` 只在第一次成功的发射为真。
- `kabi_info`   `dev.info()["kabi"]` 是版本 1、70 个字、`2^38`、
                相交规则 `writer_only`（`any_pair` 说明钉的 dort 不带读读相交放行）。
- `inputs`      另核：`input = t1` 的 case，操作数是 0 至 128 的整数。
- `launches`    通用的发射日志核对之外，**真后端（证据的后端名是 dort）上成功的发射要有设备自报的耗时**
                `device_ns`（钉的 dort 带设备自报耗时才有）：要有、是正整数（纳秒）、不超过作业数乘每个作业
                的等待上限 30 s；没有或不合理判 FAIL `behavior_mismatch`。假后端从来没有它，不要求。

另有的放进 `elf_hash` 项里：驱动记的 `recorded_elf_hash` 要与计划里的一致（驱动不能自己改窗前记下的）。

## grid 大于 1（步骤 ⑥）：计划的 expansion 是 `per_program` 的关口

这样的关口另有两项（`ITEMS_GRID`；单作业的关口没有，写进 `--require` 会被拒）：

- `jobs`     每个跑成功的 case、日志里它名下的每次发射：`in.txt` 的 `jobs` 等于**计划里这个 case 的 grid
             乘积**（不是日志自己写的 grid：驱动自己传错、日志自洽地错，要拿窗前定下的计划才比得出来）、
             `out.txt` 的 `jobs_done` 等于 `jobs`、驱动记的 `case.<k>.jobs`（设备层的作业计数增量，与日志
             是两处独立的读数）也等于它；不符判 FAIL `behavior_mismatch`，说明点到哪个 case 哪次发射；
             没有 `case.<k>.jobs` 或写坏了判 BLOCKED `evidence_incomplete`。
- `overhead` 每个跑成功的 case 要有 `launch_ms` 与 `host_us_per_job`：非负十进制数、`host_us_per_job` 与
             `launch_ms × 1000 ÷ jobs` 自洽（驱动各取三位与一位小数，容它们的舍入）。**只记、不设门限**：
             慢多少都不判不合格（规格里每作业 ≈ 78 µs 是推算，这是第一次测量）；证据里缺了、写坏了、自相矛盾
             判 BLOCKED `evidence_incomplete`。报告里每个 case 一行，加总的一行：发射总耗时除以作业数。

**参照只能用喂给板子的那份字节算**：参照（c 应有的 bf16 和）从证据里的 `<case>.in0`、
`<case>.in1`（驱动上传之前落盘的那份）算，不按种子或计划重新生成输入；同一个种子在 macOS 与 Linux
上随机出来的位型可以不同，两边各自重新生成就会得到不同的参照。计划文件里只有 case 的形状（元素数、
extent、标量、grid），没有输入的字节。

## 地址阶梯（步骤 ④）：计划里有 `driver.ladder` 段的关口

同一份 vadd ELF 在池里由低到高的一串地址上读（R，高处是 a、b）与写（W，高处是 c），
所以这个关口的检查项另加 `ladder`、`fingerprints`（`ITEMS_LADDER`）；没有 `driver.ladder`
段的计划不收这两项。计划另有的东西：

    "cases": [{"name": "R_c0100000", …, "rung": "0xc0100000", "dir": "R"},
              {"name": "W_c0100000", …}, …]
    "driver": {"ladder": {"pool_base": "0xc0000000", "pool_bytes": "0x74a200000",
                          "capacity": {"kind": "estimate", "bytes": "0x800000000"},
                          "rungs": [{"addr": "0xc0100000"},
                                    {"addr": "0xffffff00", "block_base": "0xfffff000",
                                     "block_bytes": "0x2000"},
                                    {"addr": "0x600000000", "beyond": true}, …],
                          "fingerprints": ["0xc1000000", …]}}

- 每个没超出容量的阶有两个 case，由低到高、读在前写在后，名字是方向加目标地址；`extent` 都是 512。
  超出容量的阶（`beyond`）n/a：没有 case，不做，不算失败，但要在阶表里列出来（`ladder.txt` 的 `rung …
  beyond`）。
- `capacity.kind` 是 `estimate`（整板 ÷ 芯粒数的推算）或 `reading`（读数）：每芯粒容量今天只有推算。
- 池里的块：低处缓冲（池基址起连着 lo、a、b、c、hi 五块，各 512 B）、指纹块（互不相同、
  各与别的块隔开至少 1 MiB）、每阶的块（起于 `block_base`、长 `block_bytes`，窗口 512 B 在里面，
  指针指到 `addr`；缺省是窗口前后各 512 B）与它后面紧接的 b 块（512 B）。R 的 a 在阶的窗口、b 在 b 块、
  c 在低处的 c；W 的 a、b 在低处、c 在阶的窗口，c 的前后哨兵就是这一阶的块里窗口之外的字节（所以
  `sentinels` 项的哨兵长度按 case 算：写方向取这一阶的 `addr - block_base` 与块里窗口之后的字节数，
  读方向取计划统一的）。几何（由低到高、对齐、窗口在块里、块互不重叠、指纹隔开、超出容量的标记与池顶一致、
  case 表与阶表对得上）在 `load_plan` 里核一遍，不合格是 PlanError。

meta.txt 另有 `ladder.pool_base`、`ladder.pool_bytes`（设备层 `info()` 报的池区）；阶梯做在别的芯粒上
（驱动的 `--chip k`）时另有 `ladder.chip`（芯粒号）：chip k 上 CCU 视角地址 a 的设备层地址是 `a | k << 40`，
指针按它核，计划里的地址照旧是 CCU 视角的；没有这一项就是 chip0。驱动证据另有两张表：

    ladder.txt         pool_base、pool_bytes、capacity <kind> <字节>、rung <addr> run｜beyond（每阶一行）、
                       case <名> dir=… target=… a=… b=… c=… block=… digest=… result=…（每个做完的 case 一行）
    fingerprints.txt   fingerprint <地址> want=<512 字节的十六进制> read1=<…> read2=<…｜->

`#` 起的是注释。驱动自己的 `result` 不采信，数对不对判卷重算。驱动在发射之前核池放出来的缓冲起址等于目标，
不等就不发射：第一个对不上的 case 记 `refused:address_not_target`（驱动自己的码，BLOCKED precondition，
没有发射）。

- `ladder`        `ladder.txt` 的池区、容量、阶表（含超出容量的标记）与计划一致；每个做完的 case 有一行，
                  方向与目标是计划里的，`digest` 是 `.out` 的 SHA-256 前 16 位；
                  设备层自报的池区等于计划里的（不符判 BLOCKED precondition）；
                  每个 case 的三个指针（meta 的 `case.<k>.addr`）就是目标（高处的操作数在阶上、
                  低处的在低处缓冲里，不是判 BLOCKED precondition：缓冲没放在目标地址上，这一阶没做成）；
                  每阶每个方向的数据（输出与用喂给板子的字节算出的参照逐位相同、哨兵与 a、b 读回不变）
                  不对判 FAIL numeric_mismatch，说明点到哪一阶哪个方向；报告里写读与写各自的最高成功阶与超
                  出容量的阶。
- `fingerprints`  每块指纹的地址就是计划里的、写入的字节互不相同（不然别名看不出）；
                  写完全部之后读回的 `read1` 与阶梯做完之后复读的 `read2` 都逐位等于写入的，
                  不然判 FAIL numeric_mismatch（地址位回绕或别名；阶梯进行中被某次发射改了）；
                  `read2` 是 `-` 只在驱动没做完（有语句没跑）时收。
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# python3 -I 不把脚本所在目录放进 sys.path：自己加，只加本目录，加在最后（标准库先找）。
sys.path.append(str(Path(__file__).resolve().parent))
import judge_eager_common as common  # noqa: E402
import judge_recipes as recipes  # noqa: E402
import kabi_journal as kj  # noqa: E402

ITEMS = (*common.ITEMS_KERNEL, "kernel_id", "kabi_writes", "sentinels", "loads", "kabi_info")
ITEMS_LADDER = (*ITEMS, "ladder", "fingerprints")  # 计划里有 driver.ladder 的关口（步骤 ④）
ITEMS_GRID = ("jobs", "overhead")  # 计划的 expansion 是 per_program 的关口（步骤 ⑥）另有的两项
SUPPORTED_DTYPE = "bf16"
broken, fail, block = common.broken, common.fail, common.block


class PlanError(ValueError):
    """计划文件写得不对：用法类的毛病，判 BLOCKED precondition。"""


@dataclass(frozen=True)
class PlanCase:
    name: str
    elements: int
    extent: int
    input: str
    scalars: dict[str, int]
    grid: tuple[int, int, int]
    # 地址阶梯（步骤 ④）的 case 才有：这条语句测哪一阶（高处操作数的起址）、哪个方向（R 读｜W 写），
    # 与 c 前后两块哨兵的字节数（写方向 c 在阶上，哨兵就是它所在块里窗口之外的字节；
    # 读方向 c 在低处，取计划统一的）
    rung: int | None = None
    direction: str | None = None
    sentinel_lo: int | None = None
    sentinel_hi: int | None = None
    shape: Any = None  # judge_recipes.Shape：这个 kernel 的做法下它的文件长度、参照与合同


# ---- 地址阶梯（步骤 ④）的几何：计划里的 driver.ladder 段 ----
#
# 驱动与判卷读同一份计划，几何只在这里核一遍。池里放的东西，由低到高：
#   低处缓冲   池基址起连着五块（lo、a、b、c、hi 各一块），读方向的 c、写方向的 a 与 b 用它们；
#   指纹块     每块 512 B，互不相同，与任何别的块隔开至少 1 MiB（FINGERPRINT_MARGIN）；
#   每阶的块   起于 block_base、长 block_bytes，窗口（512 B，指针指到它的起点 addr）在块里；窗口之外的
#              字节是哨兵（写方向 c 的前后哨兵）。普通阶的块是窗口加前后各 512 B；跨 4 GiB 线那一阶是一块
#              8 KiB、起于 0xFFFF_F000 的块，窗口在块内偏移 0xF00 处，一次 DMA 跨线；
#   每阶的 b 块 紧接在这阶的块之后的一块 512 B：读方向的 b 放在线上的普通块里。
BLOCK = 512  # 池的分配粒度；阶梯用的 vadd 是 256 个 bf16，extent 恰是一块
CHIP_SHIFT = 40  # 设备层地址里芯粒号起始的位（核心 C 接口的 DOPE_CHIP_SHIFT）
LOW_ROLES = ("lo", "a", "b", "c", "hi")
FINGERPRINT_MARGIN = 1 << 20
FINGERPRINT_HEX = re.compile(r"(?:[0-9a-f]{2}){512}")  # 一块指纹的十六进制：512 字节
CAPACITY_KINDS = ("estimate", "reading")  # 容量是推算（整板 ÷ 芯粒数）还是读数（dort 的访问器，还没有）


@dataclass(frozen=True)
class Rung:
    addr: int  # 窗口起点，指针就取它（64 的倍数）
    block_base: int
    block_bytes: int
    beyond: bool = False  # 超出池顶（容量放不下）：n/a，不做、不算失败

    @property
    def b_base(self) -> int:
        return self.block_base + self.block_bytes


@dataclass(frozen=True)
class Block:
    start: int
    nbytes: int
    role: str  # low | fingerprint | rung | rung_b
    index: int  # low 是 LOW_ROLES 的下标，fingerprint 是第几块，rung 与 rung_b 是第几阶（含 beyond 的）


@dataclass(frozen=True)
class Ladder:
    pool_base: int
    pool_bytes: int
    capacity_kind: str
    capacity_bytes: int
    rungs: tuple[Rung, ...]
    fingerprints: tuple[int, ...]

    @property
    def pool_top(self) -> int:
        return self.pool_base + self.pool_bytes

    def blocks(self, extent: int = BLOCK) -> tuple[Block, ...]:
        """池里要放的全部块，按起址由低到高；超出容量的阶不放。"""
        found = [Block(self.pool_base + i * BLOCK, BLOCK, "low", i) for i in range(len(LOW_ROLES))]
        found += [Block(addr, BLOCK, "fingerprint", i) for i, addr in enumerate(self.fingerprints)]
        for i, rung in enumerate(self.rungs):
            if not rung.beyond:
                found += [
                    Block(rung.block_base, rung.block_bytes, "rung", i),
                    Block(rung.b_base, extent, "rung_b", i),
                ]
        return tuple(sorted(found, key=lambda block: block.start))


def _hex(value: int) -> str:
    return f"{value:#x}"


def _hex_list(values: Sequence[int | None]) -> list[str | None]:
    return [None if value is None else _hex(value) for value in values]


def _rung_of(item: Any) -> Rung:
    if not isinstance(item, dict) or "addr" not in item:
        raise PlanError(f"ladder.rungs 里每项要是带 addr 的对象：{item!r}")
    addr = _int(item["addr"], "rung.addr")
    base = _int(item["block_base"], "rung.block_base") if "block_base" in item else addr - BLOCK
    size = _int(item["block_bytes"], "rung.block_bytes") if "block_bytes" in item else 3 * BLOCK
    return Rung(addr, base, size, bool(item.get("beyond", False)))


def _check_ladder(ladder: Ladder) -> None:
    """几何自洽：由低到高、对齐、窗口在块里、块互不重叠、指纹与别的块隔开、超出容量的标记与池顶一致。"""
    if ladder.pool_bytes <= 0 or ladder.pool_base % BLOCK or ladder.pool_bytes % BLOCK:
        raise PlanError(
            f"池区的起址与大小要是 {BLOCK} 的倍数、大小为正："
            f"{_hex(ladder.pool_base)} + {_hex(ladder.pool_bytes)}"
        )
    if not ladder.rungs:
        raise PlanError("ladder.rungs 不能是空的")
    if ladder.capacity_kind not in CAPACITY_KINDS:
        raise PlanError(f"ladder.capacity.kind 要写 {' 或 '.join(CAPACITY_KINDS)}：{ladder.capacity_kind!r}")
    for before, after in zip(ladder.rungs, ladder.rungs[1:], strict=False):
        if after.addr <= before.addr:
            raise PlanError(
                f"ladder.rungs 要按 addr 由低到高排，{_hex(after.addr)} 排在 {_hex(before.addr)} 之后"
            )
    top = ladder.pool_top
    for rung in ladder.rungs:
        if rung.addr % 64:
            raise PlanError(f"阶 {_hex(rung.addr)} 的指针要是 64 的倍数")
        if rung.block_base % BLOCK or rung.block_bytes % BLOCK:
            raise PlanError(f"阶 {_hex(rung.addr)} 的块起址与长度要是 {BLOCK} 的倍数")
        if not (rung.block_base <= rung.addr and rung.addr + BLOCK <= rung.b_base):
            raise PlanError(f"阶 {_hex(rung.addr)} 的窗口（{BLOCK} 字节）不在它的块里")
        fits = rung.block_base >= ladder.pool_base and rung.b_base + BLOCK <= top
        if rung.beyond and fits:
            raise PlanError(
                f"阶 {_hex(rung.addr)} 标了超出容量，可它的块与 b 块在池区里放得下：不许跳过放得下的阶"
            )
        if not rung.beyond and not fits:
            raise PlanError(
                f"阶 {_hex(rung.addr)} 的块越出池区 [{_hex(ladder.pool_base)}, {_hex(top)})："
                "超出容量的阶要标 beyond"
            )
    for low_print, high_print in zip(ladder.fingerprints, ladder.fingerprints[1:], strict=False):
        if high_print <= low_print:
            raise PlanError(
                f"ladder.fingerprints（指纹块）要由低到高、不重复："
                f"{_hex(high_print)} 排在 {_hex(low_print)} 之后"
            )
    for addr in ladder.fingerprints:
        if addr % BLOCK:
            raise PlanError(f"指纹块 {_hex(addr)} 的起址要是 {BLOCK} 的倍数")
        if addr < ladder.pool_base or addr + BLOCK > top:
            raise PlanError(f"指纹块 {_hex(addr)} 在池区之外")
    previous: Block | None = None
    for block in ladder.blocks():
        if block.role == "fingerprint":
            continue
        if previous is not None and block.start < previous.start + previous.nbytes:
            raise PlanError(f"{_hex(block.start)} 起的块与前一块（{_hex(previous.start)}）重叠")
        previous = block
    others = [block for block in ladder.blocks() if block.role != "fingerprint"]
    for addr in ladder.fingerprints:
        for block in others:
            gap = max(block.start - (addr + BLOCK), addr - (block.start + block.nbytes))
            if gap < FINGERPRINT_MARGIN:
                raise PlanError(
                    f"指纹块 {_hex(addr)} 离 {_hex(block.start)} 起的块只有 {max(gap, 0)} 字节，"
                    f"至少要隔 {FINGERPRINT_MARGIN} 字节"
                )


def _ladder_of(data: dict[str, Any]) -> Ladder | None:
    section = data.get("driver")
    section = section.get("ladder") if isinstance(section, dict) else None
    if section is None:
        return None
    try:
        capacity = section["capacity"]
        ladder = Ladder(
            _int(section["pool_base"], "ladder.pool_base"),
            _int(section["pool_bytes"], "ladder.pool_bytes"),
            str(capacity["kind"]),
            _int(capacity["bytes"], "ladder.capacity.bytes"),
            tuple(_rung_of(item) for item in section["rungs"]),
            tuple(_int(item, "ladder.fingerprints") for item in section["fingerprints"]),
        )
    except (KeyError, TypeError) as error:
        raise PlanError(f"计划里的 driver.ladder 缺 {error}") from None
    _check_ladder(ladder)
    return ladder


def _ladder_case(item: dict[str, Any], ladder: Ladder) -> tuple[int, str, int | None, int | None]:
    """一个阶梯 case 的（阶、方向、前哨兵字节、后哨兵字节）；读方向的哨兵是 None（取计划统一的）。

    不合格抛 PlanError。
    """
    name = item.get("name")
    for key in ("rung", "dir"):
        if key not in item:
            raise PlanError(f"case {name!r} 缺 {key}（地址阶梯的 case 要写明测哪一阶、哪个方向）")
    rung_addr, direction = _int(item["rung"], "case.rung"), item["dir"]
    if direction not in ("R", "W"):
        raise PlanError(f"case {name!r} 的 dir 要写 R 或 W：{direction!r}")
    if _int(item["extent"], "extent") != BLOCK:
        raise PlanError(f"case {name!r} 的 extent 要是 {BLOCK}：阶梯的几何按一块 {BLOCK} 字节排")
    if name != f"{direction}_{rung_addr:x}":
        raise PlanError(f"case 名要是方向加目标地址（{direction}_{rung_addr:x}），写的是 {name!r}")
    rung = next((rung for rung in ladder.rungs if rung.addr == rung_addr and not rung.beyond), None)
    if rung is None:
        raise PlanError(
            f"case {name!r} 的阶 {_hex(rung_addr)} 不在 ladder.rungs 里，或标了超出容量（超出容量的阶不做）"
        )
    if direction == "W":  # c 在阶上：哨兵是它所在块里窗口之外的字节
        return (
            rung_addr,
            direction,
            rung.addr - rung.block_base,
            rung.block_base + rung.block_bytes - rung.addr - BLOCK,
        )
    return rung_addr, direction, None, None


@dataclass(frozen=True)
class Plan:
    gate: str
    kernel: str
    expansion: str
    kernel_id: int
    elf_hash: tuple[int, int]
    kabi: tuple[int, int, int, str]
    sentinel_fill: int
    sentinel_bytes: int
    cases: tuple[PlanCase, ...]
    sha: str = ""
    ladder: Ladder | None = None
    kind: str = (
        recipes.DEFAULT_KIND
    )  # 这个 kernel 的做法（judge_recipes）：dtype、有效前缀、输入、参照都由它定
    hint: Any = (
        None  # 计划的 driver 段（各 kernel 的固定参数：splat 的 cols、broadcast 的 m 与 n、where 的 block）
    )


def _int(value: Any, what: str) -> int:
    try:
        return kj.number(str(value))
    except kj.JournalError:
        raise PlanError(f"计划里的 {what} 要是整数：{value!r}") from None


def load_plan(path: Path) -> Plan:
    try:
        raw = path.read_bytes()
        data = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError) as error:
        raise PlanError(f"读不了计划文件 {path.name}：{error}") from error
    try:
        recorded, sentinel = data["recorded"], data["sentinel"]
        kernel = data["kernel"]
        kind = recipes.kind_of(kernel)  # 这个 kernel 的做法：dtype、有效前缀、输入个数与长度、参照都由它定
        if data.get("dtype") != recipes.KIND_DTYPE[kind]:
            if kernel in recipes.KIND_OF_KERNEL:
                why = f"kernel {kernel} 的 dtype 要是 {recipes.KIND_DTYPE[kind]}（它的做法定的）"
                raise PlanError(f"{why}，计划里是 {data.get('dtype')!r}")
            raise PlanError(
                f"本版只收 dtype = {SUPPORTED_DTYPE}（没登记的 kernel），计划里是 {data.get('dtype')!r}"
            )
        hint = data.get("driver", {})
        if not isinstance(hint, dict):
            raise PlanError(f"计划里的 driver 段要是对象：{hint!r}")
        if data.get("expansion") not in ("single", "per_program"):
            raise PlanError(f"计划里的 expansion 要写 single 或 per_program：{data.get('expansion')!r}")
        hashes = common.hash_pair(recorded["elf_hash"])
        if hashes is None:
            raise PlanError(f"计划里 recorded.elf_hash 要写两个哈希：{recorded['elf_hash']!r}")
        kabi = recorded["kabi"]
        ladder = _ladder_of(data)
        fill = _int(sentinel["fill"], "sentinel.fill")
        cases = []
        for item in data["cases"]:
            grid = tuple(_int(each, "grid") for each in item["grid"])
            if len(grid) != 3 or item["input"] not in ("t1", "t2"):
                raise PlanError(f"case {item.get('name')!r} 的 grid 要三个数、input 要写 t1 或 t2")
            scalars = {name: _int(value, f"标量 {name}") for name, value in item["scalars"].items()}
            rung, direction, lo, hi = (
                _ladder_case(item, ladder) if ladder is not None else (None, None, None, None)
            )
            elements, extent = _int(item["elements"], "elements"), _int(item["extent"], "extent")
            try:
                shape = recipes.build_shape(
                    kind,
                    name=item["name"],
                    elements=elements,
                    extent=extent,
                    scalars=scalars,
                    grid=(grid[0], grid[1], grid[2]),
                    hint=hint,
                    fill=fill,
                )
            except recipes.RecipeError as error:
                raise PlanError(str(error)) from None
            cases.append(
                PlanCase(
                    item["name"],
                    elements,
                    extent,
                    item["input"],
                    scalars,
                    (grid[0], grid[1], grid[2]),
                    rung,
                    direction,
                    lo,
                    hi,
                    shape,
                )
            )
        if not cases or len({case.name for case in cases}) != len(cases):
            raise PlanError("计划里要有 case，名字不许重复")
        if ladder is not None:
            wanted = [(rung.addr, way) for rung in ladder.rungs if not rung.beyond for way in ("R", "W")]
            if [(case.rung, case.direction) for case in cases] != wanted:
                raise PlanError(
                    "case 表要每个没超出容量的阶各两条、由低到高、同一阶读（R）在前写（W）在后："
                    f"应是 {len(wanted)} 条，计划里是 {len(cases)} 条或次序不对"
                )
        plan = Plan(
            data["gate"],
            data["kernel"],
            data["expansion"],
            _int(recorded["kernel_id"], "kernel_id"),
            hashes,
            (
                _int(kabi["version"], "kabi.version"),
                _int(kabi["max_words"], "kabi.max_words"),
                _int(kabi["ptr_end"], "kabi.ptr_end"),
                str(kabi["overlap"]),
            ),
            _int(sentinel["fill"], "sentinel.fill"),
            _int(sentinel["bytes"], "sentinel.bytes"),
            tuple(cases),
        )
    except KeyError as error:
        raise PlanError(f"计划文件缺 {error}") from None
    return Plan(
        **{
            **plan.__dict__,
            "sha": hashlib.sha256(raw).hexdigest(),
            "ladder": ladder,
            "kind": kind,
            "hint": hint,
        }
    )


def gate_of(plan: Plan) -> common.Gate:
    cases = tuple(common.Case(case.name, case.elements, shape=case.shape) for case in plan.cases)
    items = ITEMS if plan.ladder is None else ITEMS_LADDER
    if plan.expansion == "per_program":
        items = (*items, *ITEMS_GRID)
    gate = common.Gate(
        plan.gate,
        items,
        lambda g, p, o: judge(g, p, o, plan),
        cases,
        ("yes",),
        (plan.expansion,),
        device_ns=True,  # 真后端上成功的发射要有设备自报的耗时（②a「device_ns 有值」、⑥「每个作业有」）
    )
    return gate


def _file(path: Path, name: str) -> bytes | None:
    try:
        return (path / name).read_bytes()
    except OSError:
        return None


def _words_of(
    case: PlanCase, meta: dict[str, str], k: int, plan: Plan, record: list[dict[str, Any]], roles: list[str]
) -> list[int] | None:
    """驱动打算用的实参编出来的参数字：指针字（地址右移 6）、标量字、发射字（第一个作业）。"""
    addrs = [kj.number(word) for word in meta.get(f"case.{k}.addr", "").split()]
    pointers = [arg for arg in record if arg["kind"] == "ptr"]
    if len(addrs) != len(pointers):
        return None
    words: list[int] = []
    cursor = 0
    for arg in record:
        if arg["kind"] == "ptr":
            words.append((addrs[cursor] >> 6) & (kj.U32 - 1))
            cursor += 1
            continue
        value = meta.get(f"case.{k}.scalar.{arg['name']}")
        if value is None:
            return None
        number = kj.number(value)
        if arg["kind"] == "i64":
            words += [number & (kj.U32 - 1), 0]
        else:
            words.append(number & (kj.U32 - 1))
    for role in roles:
        axis = "xyz".find(role[-1])
        words.append(case.grid[axis] if role.startswith("num_programs_") else 0)
    return words


def _plan_mismatches(case: PlanCase, launch: common.Launch, meta: dict[str, str], k: int) -> list[str]:
    """日志里这次发射用的 grid 与标量实参，对计划里这个 case 的值（驱动记的标量也要是计划的）。

    写表对驱动「打算用」的实参，只能抓日志与驱动的记录不一致；驱动自己传错（grid、n 取错了，日志、写表、
    驱动的记录三处一致地错）要拿计划这个窗前定下的东西来比才抓得到。读不通的另有话报，这里不重复。
    """
    try:
        grid = tuple(kj.number(word) for word in launch.field("grid").split())
        journal = {arg["name"]: arg["value"] for arg in kj.entry_args(launch) if arg["kind"] != "ptr"}
    except kj.JournalError:
        return []
    found = []
    if grid != case.grid:
        found.append(f"日志里的 grid 是 {grid}，计划里是 {case.grid}")
    for name in sorted(set(journal) | set(case.scalars)):
        got, want = journal.get(name), case.scalars.get(name)
        if got != want:
            found.append(f"标量实参 {name} 日志里是 {got}，计划里是 {want}")
            continue
        said = meta.get(f"case.{k}.scalar.{name}")
        wrote: int | str | None
        try:
            wrote = None if said is None else kj.number(said)
        except kj.JournalError:
            wrote = said
        if wrote != want:
            found.append(f"标量实参 {name} 驱动记的是 {said}，计划里是 {want}")
    return found


def _case_sentinel_problems(
    plan: Plan, path: Path, loaded: common.Loaded, case: PlanCase, record: common.CaseRecord
) -> list[common.Problem] | None:
    """一条跑完的语句的 c 尾巴、两块哨兵、a 与 b 的读回：有问题就列出来；证据文件不全是 None（整条没法判）。

    哨兵的字节数按 case 里写的（地址阶梯写方向的 c 在阶上，哨兵是块里窗口之外的字节，不是统一的 512），
    没写的取计划统一的。
    """
    fill, problems = plan.sentinel_fill, []
    files = {
        suffix: _file(path, f"{record.name}.{suffix}")
        for suffix in ("tail", "rb0", "rb1", "sent_lo", "sent_hi")
    }
    lacking = [suffix for suffix, data in files.items() if data is None]
    if lacking:
        return [broken(f"case {record.name} 缺证据文件 {'、'.join(f'{record.name}.{s}' for s in lacking)}")]
    tail, valid = files["tail"], case.shape.valid  # c 的有效前缀有多长，是这个 kernel 的做法定的
    assert tail is not None
    if len(tail) != case.extent - valid or any(byte != fill for byte in tail):
        where = next((i for i, byte in enumerate(tail) if byte != fill), None)
        how = (
            f"长度 {len(tail)}，要 {case.extent - valid}"
            if len(tail) != case.extent - valid
            else f"自有效前缀之后第 {where} 个字节被改"
        )
        problems.append(
            fail(
                "numeric_mismatch",
                f"case {record.name} 的 c 在有效前缀之后（extent 之内）{how}：kernel 写出了界",
            )
        )
    for suffix, wanted in (
        ("sent_lo", plan.sentinel_bytes if case.sentinel_lo is None else case.sentinel_lo),
        ("sent_hi", plan.sentinel_bytes if case.sentinel_hi is None else case.sentinel_hi),
    ):
        data = files[suffix]
        assert data is not None
        if len(data) != wanted or any(byte != fill for byte in data):
            how = f"长度 {len(data)}，要 {wanted}；" if len(data) != wanted else ""
            problems.append(
                fail(
                    "numeric_mismatch",
                    f"case {record.name} 的哨兵缓冲 {suffix} 被改（{how}kernel 写到了 c 的外面）",
                )
            )
    for index, suffix in ((0, "rb0"), (1, "rb1")):
        back, sent = files[suffix], loaded.files.get(f"{record.name}.in{index}")
        assert back is not None and sent is not None
        if back != sent.ljust(case.extent, b"\0"):
            problems.append(
                fail(
                    "numeric_mismatch",
                    f"case {record.name} 的输入 {'ab'[index]} 读回与上传不同（dm0 不写，被改了）",
                )
            )
    return problems


def _table(path: Path, name: str) -> list[str] | None:
    """阶梯表、指纹表：去掉空行与 `#` 起的注释之后的每一行；文件不在是 None。"""
    data = _file(path, name)
    if data is None:
        return None
    lines = (line.partition("#")[0].strip() for line in data.decode("utf-8", "replace").splitlines())
    return [line for line in lines if line]


def _fields(words: Sequence[str]) -> dict[str, str]:
    """`键=值` 的词连成字典；没有等号的词忽略。"""
    return {word.partition("=")[0]: word.partition("=")[2] for word in words if "=" in word}


def _number_or_none(text: str | None) -> int | None:
    try:
        return None if text is None else kj.number(text)
    except kj.JournalError:
        return None


def _ladder_item(
    plan: Plan, ladder: Ladder, path: Path, meta: dict[str, str], loaded: common.Loaded
) -> list[common.Problem] | None:
    """`ladder` 项：阶梯表与计划、与驱动的其它记录对得上；每阶每个方向的结果；读与写各自的最高成功阶。

    驱动在 ladder.txt 里记的结论不采信：数对不对判卷自己用证据里喂给板子的字节重算；这里核的是驱动记的
    几何（池区、阶表、每阶的指针）就是计划里的，`digest` 属于这条语句的输出，设备层自报的池区也与计划一致。
    超出容量的阶（计划里标了 beyond）是 n/a：没有 case，不做，不算失败；ladder.txt 里为它写 case 行才是错。
    """
    ran = [(k, record) for k, record in enumerate(loaded.cases, 1) if record.ran]
    table = _table(path, "ladder.txt")
    if table is None:
        return [broken("缺 ladder.txt（阶梯表：每阶每个方向的目标地址、实际指针与结果）")] if ran else None
    problems: list[common.Problem] = []
    head: dict[str, str] = {}
    seen_rungs: list[tuple[int | None, str]] = []
    rows: dict[str, dict[str, str]] = {}
    for line in table:
        words = line.split()
        if words[0] in ("pool_base", "pool_bytes") and len(words) == 2:
            head[words[0]] = words[1]
        elif words[0] == "capacity" and len(words) == 3:
            head["capacity"] = f"{words[1]} {words[2]}"
        elif words[0] == "rung" and len(words) == 3:
            seen_rungs.append((_number_or_none(words[1]), words[2]))
        elif words[0] == "case" and len(words) >= 2:
            if words[1] in rows:
                problems.append(broken(f"ladder.txt 里 case {words[1]} 写了不止一行"))
            rows[words[1]] = _fields(words[2:])
        else:
            problems.append(broken(f"ladder.txt 里读不懂的一行：{line[:80]!r}"))
    for key, want in (("pool_base", ladder.pool_base), ("pool_bytes", ladder.pool_bytes)):
        if _number_or_none(head.get(key)) != want:
            problems.append(broken(f"ladder.txt 的 {key} 是 {head.get(key)!r}，计划里是 {_hex(want)}"))
    capacity = f"{ladder.capacity_kind} {_hex(ladder.capacity_bytes)}"
    said = head.get("capacity", "").split()
    if len(said) != 2 or said[0] != ladder.capacity_kind or _number_or_none(said[1]) != ladder.capacity_bytes:
        problems.append(broken(f"ladder.txt 的 capacity 是 {head.get('capacity')!r}，计划里是 {capacity!r}"))
    wanted = [(rung.addr, "beyond" if rung.beyond else "run") for rung in ladder.rungs]
    if seen_rungs != wanted:
        problems.append(
            broken("ladder.txt 的阶表与计划里的 ladder.rungs 不同（少了、多了、次序或超出容量的标记不同）")
        )
    if ran:  # 设备层自报的池区（驱动读 info() 记在 meta.txt）要就是计划里的
        for key, want in (("pool_base", ladder.pool_base), ("pool_bytes", ladder.pool_bytes)):
            got = _number_or_none(meta.get(f"ladder.{key}"))
            if got is None:
                problems.append(broken(f"meta.txt 缺 ladder.{key}（设备层 info() 报的池区）"))
            elif got != want:
                problems.append(
                    block(
                        "precondition",
                        f"设备层报的池区 {key} 是 {_hex(got)}，计划里是 {_hex(want)}："
                        "不是阶梯演练过的池区，不下结论",
                    )
                )
    names = {case.name for case in plan.cases}
    ran_names = {record.name for _, record in ran}
    problems.extend(
        broken(f"ladder.txt 里有 case {name} 的行，可它不是计划里这次该做的（没跑、不在计划里或阶超出容量）")
        for name in rows
        if name not in names or name not in ran_names
    )
    low = {role: ladder.pool_base + i * BLOCK for i, role in enumerate(LOW_ROLES)}
    said_chip = meta.get("ladder.chip", "0")
    if not said_chip.isdigit():
        problems.append(broken(f"meta.txt 的 ladder.chip 要是非负整数（芯粒号），得到 {said_chip!r}"))
        said_chip = "0"
    chip = int(said_chip)
    best: dict[str, int] = {}
    failed: list[str] = []
    for k, record in ran:
        case = plan.cases[k - 1]
        rung = next(r for r in ladder.rungs if r.addr == case.rung)
        way = "读" if case.direction == "R" else "写"
        row = rows.get(case.name)
        if row is None:
            if case.name in names:
                problems.append(broken(f"ladder.txt 缺 case {case.name} 的行"))
        else:
            if row.get("dir") != case.direction or _number_or_none(row.get("target")) != rung.addr:
                problems.append(broken(f"ladder.txt 里 case {case.name} 的方向或目标地址与计划不同"))
            out = loaded.files.get(f"{case.name}.out")
            if out is not None and row.get("digest") != hashlib.sha256(out).hexdigest()[:16]:
                problems.append(
                    broken(f"ladder.txt 里 case {case.name} 的 digest 不是 {case.name}.out 的摘要")
                )
        pointers = [_number_or_none(word) for word in meta.get(f"case.{k}.addr", "").split()]
        want_pointers = [
            pointer | chip << CHIP_SHIFT
            for pointer in (
                [rung.addr, rung.b_base, low["c"]]
                if case.direction == "R"
                else [low["a"], low["b"], rung.addr]
            )
        ]
        if len(pointers) == 3 and pointers != want_pointers:
            problems.append(
                block(
                    "precondition",
                    f"case {case.name} 的指针 a、b、c 是 {_hex_list(pointers)}，"
                    f"目标是 {_hex_list(want_pointers)}："
                    "缓冲没放在目标地址上，这一阶没有做成，不下结论",
                )
            )
        elif len(pointers) != 3:
            problems.append(broken(f"meta.txt 里 case.{k}.addr 要写 a、b、c 三个指针"))
        produced = loaded.files.get(f"{case.name}.out")
        first, second = (loaded.files.get(f"{case.name}.in{i}") for i in (0, 1))
        # 参照只用喂给板子的那份字节算：outputs 项同一个算法，它的参照在 extras 之后才有，这里自己算
        reference = (
            None
            if first is None or second is None
            else common.pack_words(
                common.bf16_add_words(common.unpack_words(first), common.unpack_words(second))
            )
        )
        why = _case_sentinel_problems(plan, path, loaded, case, record)
        if why is None or produced is None or reference is None:
            continue  # 证据文件不全：别的项已经报了
        bad = [note for _, _, note in why]
        if produced != reference:
            bad.insert(0, "输出与参照不同")
        if bad:
            failed.append(f"{_hex(rung.addr)} 的{way}")
            reason = bad[0]
            problems.append(
                fail("numeric_mismatch", f"阶 {_hex(rung.addr)} 的{way}（case {case.name}）不对：{reason}")
            )
        else:
            best[case.direction or "R"] = max(best.get(case.direction or "R", 0), rung.addr)
    for way, key in (("读", "R"), ("写", "W")):
        shown = _hex(best[key]) if key in best else "没有一阶成功"
        loaded.lines.append(f"  地址阶梯：{way}的最高成功阶 {shown}")
    if failed:
        loaded.lines.append("  地址阶梯：不对的阶：" + "、".join(failed))
    loaded.lines.extend(
        f"  地址阶梯：阶 {_hex(rung.addr)} 超出容量（n/a，没做，不算失败）"
        for rung in ladder.rungs
        if rung.beyond
    )
    if "ladder.chip" in meta:
        loaded.lines.append(f"  地址阶梯：做在芯粒 {chip} 上（指针按 目标 | {chip} << {CHIP_SHIFT} 核）")
    kind = "推算（整板 ÷ 芯粒数），不是读数" if ladder.capacity_kind == "estimate" else "读数"
    loaded.lines.append(
        f"  地址阶梯：每芯粒容量 {_hex(ladder.capacity_bytes)}（{kind}），池区 "
        f"[{_hex(ladder.pool_base)}, {_hex(ladder.pool_top)})"
    )
    return problems


def _fingerprints_item(ladder: Ladder, path: Path, loaded: common.Loaded) -> list[common.Problem] | None:
    """`fingerprints` 项：每块指纹互不相同，写完读回逐位相同（查地址位回绕与别名），阶梯做完再读一遍仍相同。

    指纹块在池里每隔 1 GiB 一块：地址位被丢掉（回绕）或两个地址指到同一处（别名），读回的就不是写进去的，
    或者两块读回一样。复读 `read2` 是 `-` 说明驱动在阶梯中途停了（拒绝、故障）没来得及读：只有证据里有
    没跑完的语句才允许。读回与写入不同判 FAIL numeric_mismatch。
    """
    ran = any(record.ran for record in loaded.cases)
    table = _table(path, "fingerprints.txt")
    if table is None:
        return [broken("缺 fingerprints.txt（指纹块：地址、写入的字节、两次读回）")] if ran else None
    problems: list[common.Problem] = []
    rows: dict[int, dict[str, str]] = {}
    for line in table:
        words = line.split()
        address = _number_or_none(words[1]) if len(words) >= 2 else None
        if words[0] != "fingerprint" or address is None:
            problems.append(broken(f"fingerprints.txt 里读不懂的一行：{line[:80]!r}"))
        elif address in rows:
            problems.append(broken(f"fingerprints.txt 里 {_hex(address)} 写了不止一行"))
        else:
            rows[address] = _fields(words[2:])
    if sorted(rows) != list(ladder.fingerprints):
        lacking = [_hex(a) for a in ladder.fingerprints if a not in rows]
        extra = [_hex(a) for a in rows if a not in ladder.fingerprints]
        why = f"缺 {lacking[:3]}" if lacking else f"多出 {extra[:3]}"
        problems.append(broken(f"fingerprints.txt 的地址与计划里的 ladder.fingerprints 不同（{why}）"))
    unfinished = any(not record.ran for record in loaded.cases)
    wants: dict[str, int] = {}
    for address in ladder.fingerprints:
        row = rows.get(address)
        if row is None:
            continue
        want = row.get("want", "")
        if not FINGERPRINT_HEX.fullmatch(want):
            problems.append(broken(f"指纹块 {_hex(address)} 的 want 要是 {BLOCK} 字节的十六进制"))
            continue
        if want in wants:
            problems.append(
                broken(
                    f"指纹块 {_hex(address)} 与 {_hex(wants[want])} 写入的字节相同："
                    "指纹要互不相同，不然别名看不出"
                )
            )
        wants[want] = address
        for key, when in (("read1", "写完读回"), ("read2", "阶梯做完复读")):
            got = row.get(key, "")
            if got == "-" and key == "read2" and unfinished:
                continue  # 驱动在阶梯中途停了，没有复读
            if not FINGERPRINT_HEX.fullmatch(got):
                problems.append(broken(f"指纹块 {_hex(address)} 的 {key}（{when}）缺或写坏了"))
            elif got != want:
                where = next(i for i in range(BLOCK) if got[2 * i : 2 * i + 2] != want[2 * i : 2 * i + 2])
                how = (
                    "地址位回绕或别名：写进去的与读回来的不是同一块"
                    if key == "read1"
                    else "阶梯进行中被改了：某次发射写到了这里（地址回绕或别名）"
                )
                note = f"指纹块 {_hex(address)} {when}与写入的不同（第 {where} 个字节起），{how}"
                problems.append(fail("numeric_mismatch", note))
    if not problems:
        done = "，阶梯做完复读也相同" if not unfinished else "（阶梯没做完，没有复读）"
        loaded.lines.append(f"  指纹：{len(ladder.fingerprints)} 块互不相同，写完读回逐位相同{done}")
    return problems


_DECIMAL = re.compile(r"[0-9]+(?:\.[0-9]+)?")


def _grid_jobs(case: PlanCase) -> int:
    return case.grid[0] * case.grid[1] * case.grid[2]


def _jobs_item(plan: Plan, meta: dict[str, str], loaded: common.Loaded) -> list[common.Problem] | None:
    """⑥ 的 jobs：逐次核作业数——日志里的 jobs、jobs_done、驱动记的设备层计数，都等于计划里 grid 的乘积。"""
    problems: list[common.Problem] = []
    checked = 0
    for k, record in enumerate(loaded.cases, 1):
        if not record.ran:
            continue
        case = plan.cases[k - 1]
        want = _grid_jobs(case)
        who = f"case {record.name}（计划里 grid {case.grid}，乘积是 {want}）"
        for launch in record.owned:
            checked += 1
            if launch.jobs != want:
                problems.append(
                    fail(
                        "behavior_mismatch",
                        f"{who} 发射 {launch.seq:04d} 的 jobs 是 {launch.jobs}，乘积是 {want}",
                    )
                )
            done = (launch.out or {}).get("jobs_done", "")
            if not re.fullmatch(r"[0-9]+", done) or int(done) != want:
                problems.append(
                    fail(
                        "behavior_mismatch",
                        f"{who} 发射 {launch.seq:04d} 的 jobs_done 是 {done!r}，要等于 {want}",
                    )
                )
        said = meta.get(f"case.{k}.jobs")
        if said is None or not re.fullmatch(r"[0-9]+", said):
            problems.append(
                broken(
                    f'meta.txt 缺 case {record.name} 的 jobs（设备层 stats()["jobs"] 增量）或写坏了：{said!r}'
                )
            )
        elif int(said) != want:
            problems.append(
                fail("behavior_mismatch", f'{who} 设备层 stats()["jobs"] 增了 {said}，要等于乘积 {want}')
            )
    return problems if checked or problems else None


def _overhead_item(plan: Plan, meta: dict[str, str], loaded: common.Loaded) -> list[common.Problem] | None:
    """⑥ 的 overhead：证据里要有每个 case 的主机开销，只记不判——没有门限，缺了、写坏了、自相矛盾才判。"""
    problems: list[common.Problem] = []
    seen = 0
    total_ms, total_jobs = 0.0, 0
    for k, record in enumerate(loaded.cases, 1):
        if not record.ran:
            continue
        seen += 1
        jobs = _grid_jobs(plan.cases[k - 1])
        ms_text, us_text = meta.get(f"case.{k}.launch_ms"), meta.get(f"case.{k}.host_us_per_job")
        if ms_text is None or us_text is None:
            gone = " ".join(
                key for key, text in (("launch_ms", ms_text), ("host_us_per_job", us_text)) if text is None
            )
            problems.append(
                broken(f"meta.txt 缺 case {record.name} 的 {gone}（发射开销只记不判，但证据里要有）")
            )
            continue
        if not (_DECIMAL.fullmatch(ms_text) and _DECIMAL.fullmatch(us_text)):
            problems.append(
                broken(
                    f"case {record.name} 的 launch_ms {ms_text!r}、host_us_per_job {us_text!r} "
                    "要写非负十进制数（host_us_per_job 在跑成功的 case 上不会是 -）"
                )
            )
            continue
        ms, us = float(ms_text), float(us_text)
        if abs(us - ms * 1000 / jobs) > 0.5 / jobs + 0.06:  # 驱动各取三位与一位小数：容它们的舍入
            why = f"launch_ms {ms_text} 毫秒 ÷ {jobs} 个作业约 {ms * 1000 / jobs:.1f} 微秒，写的是 {us_text}"
            problems.append(broken(f"case {record.name} 的开销读数自相矛盾：{why}"))
            continue
        total_ms, total_jobs = total_ms + ms, total_jobs + jobs
        loaded.lines.append(
            f"  发射开销 case {record.name}：grid {plan.cases[k - 1].grid}，{jobs} 个作业，"
            f"launch 总耗时 {ms_text} 毫秒，每个作业 {us_text} µs（只记不判）"
        )
    if total_jobs:
        loaded.lines.append(
            f"  发射开销合计（只记不判）：{total_jobs} 个作业，总耗时 {total_ms:.3f} 毫秒，"
            f"每个作业 {total_ms * 1000 / total_jobs:.1f} µs（发射总耗时除以作业数）"
        )
    return problems if seen else None


def extra_checks(
    plan: Plan, path: Path, meta: dict[str, str], loaded: common.Loaded
) -> dict[str, list[common.Problem] | None]:
    found: dict[str, list[common.Problem] | None] = {}
    # ---- kernel_id ----
    problems: list[common.Problem] = []
    driver_id = meta.get("kernel_id")
    for label, got in (
        ("meta.txt 的 kernel_id", driver_id),
        ("meta.txt 的 recorded_kernel_id", meta.get("recorded_kernel_id")),
    ):
        try:
            same = got is not None and kj.number(got) == plan.kernel_id
        except kj.JournalError:
            same = False
        if not same:
            problems.append(broken(f"{label} 是 {got!r}，计划里窗前记下的是 {plan.kernel_id:#x}"))
    for launch in loaded.journal:
        if launch.kernel_id != plan.kernel_id:
            shown = "读不出" if launch.kernel_id is None else f"{launch.kernel_id:#x}"
            problems.append(
                fail(
                    "behavior_mismatch",
                    f"发射 {launch.seq:04d} 的 kernel_id 是 {shown}，窗前记下的是 {plan.kernel_id:#x}",
                )
            )
    found["kernel_id"] = problems if (loaded.journal or driver_id is not None) else None
    # ---- elf_hash：驱动记的窗前哈希要与计划里的一致 ----
    elf = common.hash_pair(meta.get("recorded_elf_hash", "") or "")
    extra: list[common.Problem] = []
    for record in loaded.cases:
        if record.recorded is not None and record.recorded != plan.elf_hash:
            now, want = common.hash_text(record.recorded), common.hash_text(plan.elf_hash)
            why = f"case {record.name} 的 recorded_elf_hash {now} 不是计划里的 {want}"
            extra.append(broken(f"{why}：窗前记下的东西驱动不能自己改"))
    if elf is not None and elf != plan.elf_hash:
        extra.append(broken(f"meta.txt 的 recorded_elf_hash 不是计划里的 {common.hash_text(plan.elf_hash)}"))
    found["elf_hash_extra"] = extra
    # ---- kabi_info ----
    problems = []
    tokens = meta.get("kabi_info", "").split()
    if len(tokens) != 4:
        problems.append(broken('meta.txt 缺 kabi_info（dev.info()["kabi"]：版本 字数 指针上限 相交规则）'))
    else:
        try:
            seen: tuple[int, int, int, str] | None = (
                kj.number(tokens[0]),
                kj.number(tokens[1]),
                kj.number(tokens[2]),
                tokens[3],
            )
        except kj.JournalError:
            seen = None
        if seen is None:
            problems.append(broken(f"kabi_info 写坏了：{tokens}"))
        elif seen != plan.kabi:
            why = f'dev.info()["kabi"] 是 {seen}，窗前记下的是 {plan.kabi}'
            if seen[3] != plan.kabi[3] and "any_pair" in seen[3]:
                why += "（相交规则 any_pair：钉的 dort 不带读读相交放行）"
            problems.append(block("precondition", why))
    found["kabi_info"] = problems
    # ---- loads ----
    problems = []
    delta = meta.get("loads_delta")
    ran = [(k, record) for k, record in enumerate(loaded.cases, 1) if record.ran]
    if delta is None or not re.fullmatch(r"[0-9]+", delta):
        problems.append(broken('meta.txt 缺 loads_delta（整个运行里 stats()["loads"] 的增量）'))
    elif int(delta) != 1 and ran:
        problems.append(
            fail("behavior_mismatch", f"loads 增了 {delta}，同一镜像换地址、换标量字只许载入一次（要恰好 1）")
        )
    flags = [(record.name, meta.get(f"case.{k}.loaded")) for k, record in ran]
    for position, (name, flag) in enumerate(flags):
        want = "yes" if position == 0 else "no"
        if flag not in ("yes", "no"):
            problems.append(broken(f"meta.txt 缺 case {name} 的 loaded（yes｜no）"))
        elif flag != want:
            problems.append(
                fail(
                    "behavior_mismatch",
                    f"case {name} 的 LaunchReport.loaded 是 {flag}，应是 {want}（只有第一次成功的发射载入）",
                )
            )
    found["loads"] = problems if ran else None
    # ---- kabi_writes（驱动打算用的实参 ↔ 日志里的写表）----
    problems = []
    for k, record in enumerate(loaded.cases, 1):
        if not record.owned:
            continue
        case = plan.cases[k - 1]
        for launch in record.owned:
            try:
                recorded = kj.record_args(launch)
                roles = [role for role, _ in kj.launch_values(launch)]
                wanted = _words_of(case, meta, k, plan, recorded, roles)
                writes = kj.kabi_writes(launch)
            except kj.JournalError as error:
                problems.append(broken(f"case {record.name} 发射 {launch.seq:04d}：{error}"))
                continue
            problems.extend(
                fail("behavior_mismatch", f"case {record.name} 发射 {launch.seq:04d}：{why}")
                for why in _plan_mismatches(case, launch, meta, k)
            )
            if wanted is None:
                problems.append(
                    broken(f"meta.txt 缺 case {record.name} 的 addr 或 scalar.*（驱动打算用的实参）")
                )
                continue
            expected = [
                (kj.R_ID_OFFSET, plan.kernel_id),
                *((kj.P0_OFFSET + 4 * i, w) for i, w in enumerate(wanted)),
            ]
            if writes != expected:
                first = next(
                    (
                        f"第 {i} 行写 {w[0]:#x} {w[1]:#x}，应是 {e[0]:#x} {e[1]:#x}"
                        for i, (w, e) in enumerate(zip(writes, expected, strict=False))
                        if w != e
                    ),
                    "",
                )
                sizes = (
                    "" if len(writes) == len(expected) else f"写表 {len(writes)} 行，应有 {len(expected)} 行"
                )
                problems.append(
                    fail(
                        "contract_violation",
                        f"case {record.name} 发射 {launch.seq:04d} 的写表对不上驱动打算用的实参："
                        f"{first}{'；' if first and sizes else ''}{sizes}",
                    )
                )
    found["kabi_writes"] = problems if any(record.owned for record in loaded.cases) else None
    # ---- sentinels ----
    problems = []
    fill = plan.sentinel_fill
    try:
        said = kj.number(meta.get("sentinel_fill", ""))
    except kj.JournalError:
        said = None
    if said != fill:
        problems.append(
            broken(f"meta.txt 的 sentinel_fill 是 {meta.get('sentinel_fill')!r}，计划里是 {fill:#x}")
        )
    checked = 0
    for k, record in enumerate(loaded.cases, 1):
        if not record.ran:
            continue
        found_here = _case_sentinel_problems(plan, path, loaded, plan.cases[k - 1], record)
        checked += found_here is not None
        problems.extend(found_here or [])
    found["sentinels"] = problems if checked or problems else None
    # ---- inputs：t1 的操作数是 0 至 128 的整数 ----
    extra = []
    for k, record in enumerate(loaded.cases, 1):
        case = plan.cases[k - 1]
        if not record.ran or case.input != "t1":
            continue
        in0, in1 = (loaded.files.get(f"{record.name}.in{index}") for index in (0, 1))
        if in0 is None or in1 is None:
            continue
        for values in case.shape.operand_floats(in0, in1):  # 只看这个 kernel 的浮点操作数
            for value in values:
                if not (math.isfinite(value) and value == int(value) and 0 <= value <= 128):
                    extra.append(
                        block(
                            "precondition",
                            f"输入越界：case {record.name} 是 t1（小整数），操作数里有 {value}；不下结论",
                        )
                    )
                    break
    found["inputs_extra"] = extra
    if plan.ladder is not None:
        found["ladder"] = _ladder_item(plan, plan.ladder, path, meta, loaded)
        found["fingerprints"] = _fingerprints_item(plan.ladder, path, loaded)
    if plan.expansion == "per_program":
        found["jobs"] = _jobs_item(plan, meta, loaded)
        found["overhead"] = _overhead_item(plan, meta, loaded)
    return found


def judge(gate: common.Gate, path: Path, options: common.Options, plan: Plan) -> common.Outcome:
    return common.judge_driver_gate(
        gate, path, options, extras=lambda meta, loaded: extra_checks(plan, path, meta, loaded)
    )


def main(argv: Sequence[str] | None = None) -> int:
    common.configure_streams()
    args_list = list(sys.argv[1:] if argv is None else argv)
    plan: Plan | None = None
    try:
        for i, word in enumerate(args_list):  # 先取 --plan，才知道有哪个关口
            if word == "--plan" and i + 1 < len(args_list):
                plan = load_plan(Path(args_list[i + 1]))
                del args_list[i : i + 2]
                break
            if word.startswith("--plan="):
                plan = load_plan(Path(word.removeprefix("--plan=")))
                del args_list[i]
                break
    except PlanError as error:
        usage = "用法：judge_eager_k1.py --plan <计划文件> --gate <关口> <证据目录> --require 项名,项名,…"
        return common.emit(common.Outcome(2, "precondition", f"计划文件不合格：{error}", (usage,)))
    if plan is None:
        usage = "用法：judge_eager_k1.py --plan <计划文件> --gate <关口> <证据目录> --require 项名,项名,…"
        if any(word in ("-h", "--help") for word in args_list):
            print(f"{usage}\n（模块文档里有计划文件的格式与每个检查项的判据）")
            return 0
        return common.emit(common.Outcome(2, "precondition", "要给 --plan（关口计划文件）", (usage,)))
    return common.main("judge_eager_k1.py", {plan.gate: gate_of(plan)}, args_list)


if __name__ == "__main__":
    sys.exit(main())
