#!/usr/bin/env python3
"""步骤 ④ 的驱动（地址阶梯）：同一份 vadd ELF，在池里由低到高的一串地址上读与写，逐位比参照。

要回答的是：kabi 的指针字（地址右移 6 位，上限 2^38）加 dm2 写，在 4 GiB 以上直到池顶到底对不对——没有任
何已验证的硬件限制把池区挡在 4 GiB 之内，上游板测只有 dm0 读，写在 4 GiB 以上板上没测过。一关一个进程
（上一关退出、判完、记完才起下一关）、一个新证据目录（输入在提交之前落盘，输出与设备报的时间在完成之后
落盘）、末行判定行（进程按它退出：0 PASS、1 FAIL、2 BLOCKED）。

用法（窗口里用窗口 venv 的解释器）::

    python tools/m16_s4_ladder.py <产物包目录> --plan <计划文件> --backend fake|dort --out <证据目录> \\
        [--journal <目录>] [--board <板号> --board-lock <板锁>] [--wait-s 30] [--allow-unknown-drt] \\
        [--chip <芯粒号>]
    python tools/m16_s4_ladder.py --print-plan --pool-top <池区终点> \\
        [--pool-base <池基址>] [--capacity-kind estimate|reading]

`--backend dort` 时 `--board`、`--board-lock` 必给（门面不替人选板号与板锁，板锁写绝对路径）；
`fake` 不许给。产物包是 ②a 那份 vadd（256 个 bf16、三个指针、没有标量）：同一份 ELF 换到各阶，
判卷对 ELF 哈希。

`--chip k`：整条阶梯做在 chip k 上（一块板几颗芯粒，每颗一段同址的池区；chip k 上 CCU 视角
地址 a 的设备层地址是 `a | k << 40`）。每一块都在 chip k 上分（`alloc(…, chip=k)`），起址与指针
按 `目标 | k << 40` 核；计划照旧写 CCU 视角的地址（同一份计划各芯粒通用）；`meta.txt` 记
`ladder.chip`，判卷据它核指针。chip k 的读写经 chip0 中转、发射在指针所在的芯粒上，都由设备层管，
驱动不另做。假后端开 `k + 1` 颗芯粒的板；真板上芯粒数由板子报，板上没有 chip k 就停
（BLOCKED precondition，没碰设备内存）。不给 `--chip` 就与原来一样（chip0、`meta.txt` 里没有这一项）。

`--print-plan` 不开设备、不碰板：按池区终点（CCU 视角，每芯粒容量加 `0x0A20_0000`）
打印计划里 `cases` 与 `driver` 两段，窗口计划把它们并进 ④ 的 K 计划（格式见 `judge_eager_k1.py`
的模块文档与本文件的 `plan_section`）。默认的阶（超出池顶的标 `beyond`，不做、不算失败）：

    0xC010_0000   对照：池基址之上 1 MiB（池基址处是低处缓冲）
    0xFFFF_FF00   跨 4 GiB 线：512 B 的数组一半在线下、一半在线上，一次 DMA 跨线
    0x1_0001_0000   线上的第一阶（跨线那一阶的 8 KiB 块盖住了 0x1_0000_0000，所以取线之上 64 KiB）
    0x2_0000_0000、0x4_0000_0000、0x6_0000_0000、0x7_0000_0000
    池区终点 − 1 MiB

每阶两个方向，把 dm0（读）与 dm2（写）分开：R 的 a、b 在该阶、c 在低处（测高址 dm0 读）；W 的 a、
b 在低处、c 在该阶（测高址 dm2 写）。输入用 t1（小整数，和精确），每个 case 的种子不同（寻址错读到别处，
数据对不上）。指纹块每隔 1 GiB 一块（`n × 1 GiB + 16 MiB`）。

流程，开了设备之后任何一步不过都停（没发射任何命令）：

1. 读产物包与计划（计划的几何在 `judge_eager_k1.load_plan` 里核一遍：不合格是 BLOCKED precondition，
   设备没碰过）；日志首行写明后端、一次发射最多等多久、两份 ELF 的哈希。
2. 开设备（`eager.open`，`pool_bytes` 取计划里的，`allow_pending=True` 是设备级的放行开关）。
   **先写证据头 meta.txt**（状态、版本字、`info()` 报的 `allow_pending`、`kabi_info`、
   设备报的池区 `ladder.pool_base`、`ladder.pool_bytes`…），
   再过 `window_kit.check_open`、窗前记下的东西（kabi 信息）、设备报的池区与计划一致；
   不一致就停（BLOCKED precondition）。
3. **放置**：池是 512 B 对齐、最佳适配的发放，没有指定地址的接口。办法：握着每一块（放掉的地方会被用
   回），由低到高：先在池基址分低处的五块（lo、a、b、c、hi），之后每遇到下一个块（指纹块、
   每阶的块与 b 块），先分一块「填充块」把游标推到它的起址（只记账：不上传、不下载、不碰设备内存），
   再分这个块；每一块分到之后核 `buf.addr` 等于计划里的起址，**不等就一个字节也不写、不发射**：
   第一个 case 记成 `refused:address_not_target`（驱动自己的码，BLOCKED precondition），
   后面的记 `skipped`。
4. **指纹**：每块 512 B、互不相同（由地址推出的 SHA-256 展开），主机 DMA 全写进去，
   再全读回核对（地址位回绕与别名）；`fingerprints.txt` 记地址、写入的字节、第一次读回，
   复读一栏先写 `-`。
5. 每个 case（由低到高，每阶读在前写在后）：输入先落盘（`.in0`、`.in1`、`.want`，上传之前）；
   每次发射前缓冲恢复成第一发前的样子（c 与哨兵预填 `sentinel.fill`）；用**实际的** `buf.addr`
   算出三个指针，再核一遍等于目标，不等就不发射；`dev.launch(image, 实参, grid=…)`；发射一返回就记；
   读回 c、a、b 与哨兵落盘。写方向的 c 在阶上，它的前后哨兵就是它所在块里窗口之外的字节（跨线那一阶前后
   各 0xF00 字节）。
6. 出了拒绝或故障就停（不重试、不自己复位）：那条语句的 `outcome` 记成 `refused:<码>`、
   `job_fault` 或 `device_fault`，后面没跑的逐条记 `skipped`；meta.txt、ladder.txt
   每条语句之后整份原子重写。**数值不对不是停下的理由**：照常记 `ok`，对错由判卷比（越高的阶也照做：
   失败的阶以上有没有成功的，是要记下的结论）。
7. 全部语句做完（或拒绝停下，设备没出故障）之后把指纹全部复读一遍，确认只有各阶的 c 块变过；
   出了故障不再碰设备（保现场），复读一栏留着 `-`。

证据目录里除了 ②a 那一套（`meta.txt`、各 case 的 `.in0 .in1 .want .out .tail .rb0 .rb1 .sent_lo
.sent_hi`、`launches/`）另有两张表，格式的细节与判据在 `judge_eager_k1.py` 的模块文档里：

    ladder.txt        池区、容量（estimate 是推算：整板 ÷ 芯粒数，不是读数）、阶表（run｜beyond）、
                      每个做完的 case 一行（方向、目标、a、b、c 三个指针、高处那一块的起址、输出的摘要、
                      驱动自己的比对 result——判卷不采信，自己重算）
    fingerprints.txt  每块指纹一行：地址、写入的字节（want）、写完读回（read1）、阶梯做完复读（read2）

末行：全部语句跑完（含数值不对）是 PASS（假后端写 `dry_run`）；这只说驱动跑完了，
**不说数对**——判卷另做（`judge_eager_k1.py --plan 计划 --gate s4`，只读证据，与跑作业分开）。
拒绝与故障让异常往上走，由 `window_kit.classify` 归类。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge_eager_common as common  # noqa: E402
import judge_eager_k1 as k1  # noqa: E402
import kabi_bundle  # noqa: E402
import m16_s2_kabi as s2  # noqa: E402  - 命令行、开设备与关设备、证据头、前置核对、ELF 哈希闸、输入、假后端：与 ②a 共用
import probe_drive  # noqa: E402  - 落盘、证据目录、拒绝与证据写不下来的异常，与探针驱动共用
from dopeadapter import window_kit  # noqa: E402

Outcome = tuple[str, str, str]
POOL_BASE = 0xC000_0000  # 池区缺省基址
CAPACITY_TO_POOL_TOP = 0x0A20_0000  # 池区终点（CCU 视角）= 每芯粒容量 + 这个数
MIB = 1 << 20
GIB = 1 << 30
CROSS_ADDR, CROSS_BASE, CROSS_BYTES = (
    0xFFFF_FF00,
    0xFFFF_F000,
    0x2000,
)  # 跨 4 GiB 线那一阶：8 KiB 的块，窗口在 0xF00 处
HIGH_RUNGS = ((1 << 32) + 0x1_0000, 2 << 32, 4 << 32, 6 << 32, 7 << 32)
FINGERPRINT_STRIDE, FINGERPRINT_OFFSET = GIB, 16 * MIB
ELEMENTS = 256  # vadd 的元素数：每个 case 256 个 bf16，c 的 extent 恰是一块（512 B）
# 设备层地址里芯粒号起始的位（核心 C 接口的 DOPE_CHIP_SHIFT）：chip k 上 CCU 视角的地址 a 是 a | k << 40
CHIP_SHIFT = 40
# chip k（k ≠ 0）上块的起址与块长的对齐：远端读写的起址对齐（1 KiB）
REMOTE_GRAIN = 1024


def _hex(value: int) -> str:
    return f"{value:#x}"


def _say(text: str) -> None:
    print(text, flush=True)


# ---- 计划里的 case 表与 driver 段 ----


def plan_section(
    *, pool_top: int, pool_base: int = POOL_BASE, capacity_kind: str = "estimate"
) -> dict[str, Any]:
    """④ 的 K 计划里设计出来的两段（`cases` 与 `driver`）。

    窗口计划把它们并进计划，`sentinel` 与 `recorded` 另给。

    `driver.ladder` 的各键（都是 0x 十六进制字符串）：`pool_base`、`pool_bytes`（开设备用的池大小，池区终点是
    它们之和）；`capacity`（`kind` 是 estimate｜reading：容量是推算还是读数，`bytes` 是每芯粒容量）；
    `rungs`（由低到高：`addr` 是窗口起点、也是传给 kabi 的指针，`block_base`、`block_bytes` 是这一阶的块，
    缺省是窗口前后各 512 B；`beyond` 为真是超出容量，不做）；`fingerprints`（指纹块的起址）。
    """
    from_top = pool_top - MIB  # 最高的一阶：池区终点 − 1 MiB
    candidates = [pool_base + MIB, CROSS_ADDR, *HIGH_RUNGS]
    candidates = sorted({*candidates, from_top})
    rungs: list[k1.Rung] = []
    for addr in candidates:
        if addr == CROSS_ADDR:
            rung = k1.Rung(addr, CROSS_BASE, CROSS_BYTES)
        else:
            rung = k1.Rung(addr, addr - k1.BLOCK, 3 * k1.BLOCK)
        fits = rung.block_base >= pool_base and rung.b_base + k1.BLOCK <= pool_top
        rungs.append(k1.Rung(rung.addr, rung.block_base, rung.block_bytes, not fits))
    shell = k1.Ladder(
        pool_base, pool_top - pool_base, capacity_kind, pool_top - CAPACITY_TO_POOL_TOP, tuple(rungs), ()
    )
    blocks = [block for block in shell.blocks() if block.role != "fingerprint"]
    prints = []
    addr = (
        (pool_base + MIB - FINGERPRINT_OFFSET + FINGERPRINT_STRIDE - 1)
        // FINGERPRINT_STRIDE
        * FINGERPRINT_STRIDE
    )
    addr += FINGERPRINT_OFFSET
    while addr + k1.BLOCK + k1.FINGERPRINT_MARGIN <= pool_top:
        far = all(
            max(block.start - (addr + k1.BLOCK), addr - (block.start + block.nbytes)) >= k1.FINGERPRINT_MARGIN
            for block in blocks
        )
        if far and addr >= pool_base + k1.FINGERPRINT_MARGIN:
            prints.append(addr)
        addr += FINGERPRINT_STRIDE
    cases: list[dict[str, Any]] = [
        {
            "name": f"{way}_{rung.addr:x}",
            "elements": ELEMENTS,
            "extent": k1.BLOCK,
            "input": "t1",
            "scalars": {},
            "grid": [1, 1, 1],
            "rung": _hex(rung.addr),
            "dir": way,
        }
        for rung in rungs
        if not rung.beyond
        for way in ("R", "W")
    ]
    listed = []
    for rung in rungs:
        item: dict[str, Any] = {"addr": _hex(rung.addr)}
        if rung.addr == CROSS_ADDR:
            item.update(block_base=_hex(rung.block_base), block_bytes=_hex(rung.block_bytes))
        if rung.beyond:
            item["beyond"] = True
        listed.append(item)
    return {
        "cases": cases,
        "driver": {
            "ladder": {
                "pool_base": _hex(pool_base),
                "pool_bytes": _hex(pool_top - pool_base),
                "capacity": {"kind": capacity_kind, "bytes": _hex(pool_top - CAPACITY_TO_POOL_TOP)},
                "rungs": listed,
                "fingerprints": [_hex(addr) for addr in prints],
            }
        },
    }


def main_print(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="m16_s4_ladder.py --print-plan",
        allow_abbrev=False,
        description="打印 ④ 计划里的 cases 与 driver 两段（不开设备）。",
    )
    parser.add_argument("--print-plan", action="store_true", required=True)
    parser.add_argument("--pool-top", required=True, help="池区终点（CCU 视角）= 每芯粒容量 + 0x0A20_0000")
    parser.add_argument("--pool-base", default=_hex(POOL_BASE))
    parser.add_argument("--capacity-kind", choices=k1.CAPACITY_KINDS, default="estimate")
    args = parser.parse_args(list(argv))
    section = plan_section(
        pool_top=int(args.pool_top, 0), pool_base=int(args.pool_base, 0), capacity_kind=args.capacity_kind
    )
    print(json.dumps(section, indent=2))
    return 0


# ---- 指纹与表 ----


def fingerprint_bytes(addr: int) -> bytes:
    """这个地址的指纹：512 字节，由地址推出，各地址互不相同（SHA-256 的计数器展开）。"""
    return b"".join(hashlib.sha256(f"m16-s4-fp:{addr:x}:{i}".encode()).digest() for i in range(16))


def _write_text(out: Path, name: str, lines: Sequence[str]) -> None:
    probe_drive._durable(out / name, ("\n".join(lines) + "\n").encode("utf-8"))


def _ladder_lines(ladder: k1.Ladder, rows: Sequence[str]) -> list[str]:
    kind = "推算：整板 ÷ 芯粒数，不是读数" if ladder.capacity_kind == "estimate" else "读数"
    return [
        "# 步骤 ④ 地址阶梯（驱动写；判卷读它的几何与指针，数对不对判卷自己重算，不采信 result）",
        f"pool_base {_hex(ladder.pool_base)}",
        f"pool_bytes {_hex(ladder.pool_bytes)}",
        f"capacity {ladder.capacity_kind} {_hex(ladder.capacity_bytes)}  # {kind}",
        *(f"rung {_hex(rung.addr)} {'beyond' if rung.beyond else 'run'}" for rung in ladder.rungs),
        *rows,
    ]


def _fingerprint_lines(rows: Sequence[tuple[int, bytes, bytes | None, bytes | None]]) -> list[str]:
    def hexed(data: bytes | None) -> str:
        return "-" if data is None else data.hex()

    return [
        "# 步骤 ④ 指纹块：每块 512 B、互不相同；want 是写进去的，read1 是写完全部之后读回的，"
        "read2 是阶梯做完之后复读的（-：没读）",
        *(
            f"fingerprint {_hex(addr)} want={want.hex()} read1={hexed(r1)} read2={hexed(r2)}"
            for addr, want, r1, r2 in rows
        ),
    ]


# ---- 放置 ----


class Placed:
    """池里放好的每一块（握着句柄）；`misplaced` 是第一个起址不对的块的说明，没有就是 None。"""

    def __init__(self) -> None:
        self.bufs: dict[tuple[str, int], Any] = {}
        self.kept: list[Any] = []  # 填充块与每一块：握到整个跑完才放，池把放掉的地方用回就不是目标地址了
        self.misplaced: str | None = None


def _place(dev: Any, ladder: k1.Ladder, base: int) -> Placed:
    """由低到高分每一块；每一块分到之后核起址，不等就停（说明写在 `misplaced`），不再往后分。"""
    placed = Placed()
    cursor = base
    for block in ladder.blocks():
        if block.start > cursor:  # 填充块只记账：不上传、不碰设备内存；它起得不对，下面这一块的起址就会不对
            placed.kept.append(dev.alloc(block.start - cursor))
        buf = dev.alloc(block.nbytes)
        placed.kept.append(buf)
        if buf.addr != block.start:
            placed.misplaced = (
                f"{block.role} {block.index} 起于 {_hex(buf.addr)}，计划里的目标是 {_hex(block.start)}"
            )
            return placed
        placed.bufs[(block.role, block.index)] = buf
        cursor = block.start + block.nbytes
    return placed


class _View:
    """一块里的一段：计划里的一块落在哪块缓冲的哪个偏移上。

    chip k 上几块合在一块缓冲里分，见 `_place_on_chip`。
    """

    def __init__(self, buf: Any, offset: int, nbytes: int) -> None:
        self.buf, self.offset, self.nbytes = buf, offset, nbytes
        self.addr = buf.addr + offset


def _place_on_chip(dev: Any, ladder: k1.Ladder, base: int, chip: int) -> Placed:
    """`--chip k`：每一块都分在 chip k 上，起址按 `目标 | k << 40` 核。

    chip k（k ≠ 0）上的块起址与块长按 `REMOTE_GRAIN` 对齐（远端芯粒的读写经 chip0 中转，起址对齐到 1 KiB），
    计划里挨着的 512 B 的块一块一块分就落不到目标上：所以把计划里的块按这个粒度往外取整、合并重叠的，
    一段一块缓冲（由低到高，前面照样用填充块推到起址），计划里的每一块是那块缓冲里的一段
    （`_View`：地址是缓冲的起址加偏移，读写带偏移）。chip0 的粒度就是 512，一块一段。
    """
    placed = Placed()
    grain = REMOTE_GRAIN if chip else k1.BLOCK
    high = chip << CHIP_SHIFT
    regions: list[list[Any]] = []  # [起址, 终点, [计划里的块]]
    for block in ladder.blocks():
        start = block.start // grain * grain
        end = -(-(block.start + block.nbytes) // grain) * grain
        if regions and start < regions[-1][1]:
            regions[-1][1] = max(regions[-1][1], end)
            regions[-1][2].append(block)
        else:
            regions.append([start, end, [block]])
    cursor = base
    for start, end, blocks in regions:
        if start > cursor:  # 填充块只记账：不上传、不碰设备内存
            placed.kept.append(dev.alloc(start - cursor, chip=chip))
        buf = dev.alloc(end - start, chip=chip)
        placed.kept.append(buf)
        if buf.addr != start | high:
            first = blocks[0]
            placed.misplaced = (
                f"{first.role} {first.index} 所在的那一段起于 {_hex(buf.addr)}，"
                f"计划里的目标是 {_hex(start | high)}"
            )
            return placed
        for block in blocks:
            placed.bufs[(block.role, block.index)] = _View(buf, block.start - start, block.nbytes)
        cursor = end
    return placed


def _upload(dev: Any, target: Any, data: bytes) -> None:
    """写一块：整块缓冲照原样写，`_View` 带偏移写进它所在的缓冲。"""
    if isinstance(target, _View):
        dev.upload(target.buf, data, offset=target.offset)
    else:
        dev.upload(target, data)


# ---- 主流程 ----


def _chip_number(text: str) -> int:
    """`--chip` 的值：非负整数。"""
    try:
        chip = int(text, 10)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"--chip 要是非负整数（芯粒号），得到 {text!r}") from error
    if chip < 0:
        raise argparse.ArgumentTypeError(f"--chip 要是非负整数（芯粒号），得到 {text!r}")
    return chip


def _persist_inputs(out: Path, case: k1.PlanCase) -> tuple[bytes, bytes, bytes]:
    """这个 case 的两个操作数与参照（bf16 的和）：上传之前先落盘。"""
    first, second = s2.inputs_of(case)
    want = common.pack_words(common.bf16_add_words(common.unpack_words(first), common.unpack_words(second)))
    for suffix, data in (("in0", first), ("in1", second), ("want", want)):
        probe_drive._durable(out / f"{case.name}.{suffix}", data)
    return first, second, want


def _read(dev: Any, buf: Any) -> bytes:
    data = bytearray(buf.nbytes)
    if isinstance(buf, _View):
        dev.download(buf.buf, data, offset=buf.offset)
    else:
        dev.download(buf, data)
    return bytes(data)


def _skip_rest(meta: dict[str, str], plan: k1.Plan, first: int) -> None:
    for later in range(first, len(plan.cases) + 1):
        meta[f"case.{later}.outcome"] = "skipped"


def _drive(
    dev: Any,
    bundle: kabi_bundle.Bundle,
    plan: k1.Plan,
    out: Path,
    args: argparse.Namespace,
    after_open: Callable[[Any], None] | None,
    eager: Any,
    hint: dict[str, Any],
) -> Outcome:
    ladder = plan.ladder
    assert ladder is not None
    if args.backend == "fake":
        s2._arrange_fake(dev, bundle, plan, hint)
    if after_open is not None:
        after_open(dev)
    meta, info = s2._head(dev, plan, bundle, args.backend, eager)
    meta["ladder.pool_base"] = _hex(info["pool_base"])
    meta["ladder.pool_bytes"] = _hex(info["pool_bytes"])
    chip = args.chip
    if chip is not None:
        meta["ladder.chip"] = str(chip)
    s2._write_meta(out, meta)  # 证据头：下面哪一步停下它都在
    if chip is not None and chip >= int(info.get("chips", 1)):
        return "BLOCKED", "precondition", f"板上只有 {info.get('chips', 1)} 颗芯粒，没有 chip {chip}：不发射"
    if (problem := window_kit.check_open(info, allow_unknown_drt=args.allow_unknown_drt)) is not None:
        return "BLOCKED", problem[0], problem[1]
    if warning := window_kit.unknown_drt_warning(info):
        _say(warning)
    if why := s2._precondition(plan, meta):
        return "BLOCKED", "precondition", why
    if (info["pool_base"], info["pool_bytes"]) != (ladder.pool_base, ladder.pool_bytes):
        return (
            "BLOCKED",
            "precondition",
            f"设备层报的池区（pool_base {_hex(info['pool_base'])}、pool_bytes {_hex(info['pool_bytes'])}）"
            f"不是计划里的（{_hex(ladder.pool_base)}、{_hex(ladder.pool_bytes)}）：不发射",
        )
    for index, case in enumerate(plan.cases, 1):  # 先把每条语句的名字写下：没跑的稍后改成 skipped
        meta[f"case.{index}.name"] = case.name
    _write_text(out, "ladder.txt", _ladder_lines(ladder, []))
    image = eager.KernelImage(
        bundle.record_text, *bundle.elfs
    )  # 记录解析得了、哈希与 note 对得上（不碰设备）
    before_loads, before_launches = dev.stats()["loads"], dev.stats()["launches"]
    try:
        placed = (
            _place(dev, ladder, info["pool_base"])
            if chip is None
            else _place_on_chip(dev, ladder, info["pool_base"], chip)
        )
    except eager.Rejected as error:
        return window_kit.classify(error)
    if placed.misplaced is not None:
        _persist_inputs(out, plan.cases[0])  # 这条语句是「试过的」：输入先落盘，证据的格式与别的拒绝一样
        meta["case.1.outcome"] = f"refused:{common.ADDRESS_NOT_TARGET}"
        meta["case.1.launches_before"] = meta["case.1.launches_after"] = "0"
        _skip_rest(meta, plan, 2)
        s2._write_meta(out, meta)
        return (
            "BLOCKED",
            "precondition",
            f"池放出来的缓冲起址不是计划里的目标地址（{placed.misplaced}）：一个字节也没写，不发射",
        )
    low = {role: placed.bufs[("low", i)] for i, role in enumerate(k1.LOW_ROLES)}
    # ---- 指纹：全写进去，再全读回 ----
    prints = [
        (addr, placed.bufs[("fingerprint", i)], fingerprint_bytes(addr))
        for i, addr in enumerate(ladder.fingerprints)
    ]
    for _, buf, data in prints:
        _upload(dev, buf, data)
    first_reads = [_read(dev, buf) for _, buf, _ in prints]
    rows: list[tuple[int, bytes, bytes | None, bytes | None]] = [
        (addr, data, first_reads[i], None) for i, (addr, _, data) in enumerate(prints)
    ]
    _write_text(out, "fingerprints.txt", _fingerprint_lines(rows))
    _say(f"指纹：{len(prints)} 块写完读回")
    # ---- 阶梯 ----
    fill = bytes([plan.sentinel_fill])
    extent = k1.BLOCK
    stopped, state = False, None
    case_rows: list[str] = []
    for k, case in enumerate(plan.cases, 1):
        if stopped:
            meta[f"case.{k}.outcome"] = "skipped"
            continue
        assert case.rung is not None
        index = next(i for i, rung in enumerate(ladder.rungs) if rung.addr == case.rung)
        rung = ladder.rungs[index]
        group, tail_block = placed.bufs[("rung", index)], placed.bufs[("rung_b", index)]
        offset = case.rung - rung.block_base
        first, second, want = _persist_inputs(out, case)  # 输入先落盘
        checked, blocked = s2.elf_hash_check(k, case, plan, bundle, dev.stats()["launches"] - before_launches)
        meta.update(checked)
        if blocked is not None:
            stopped, state = True, blocked
            s2._write_meta(out, meta)
            continue
        # 三个指针都从实际的 buf.addr 算：每次发射前核它们等于目标（chip k 上是 `目标 | k << 40`），
        # 不等就不发射
        if case.direction == "R":
            pointers = [group.addr + offset, tail_block.addr, low["c"].addr]
            targets = [rung.addr, rung.b_base, ladder.pool_base + 3 * k1.BLOCK]
        else:
            pointers = [low["a"].addr, low["b"].addr, group.addr + offset]
            targets = [ladder.pool_base + k1.BLOCK, ladder.pool_base + 2 * k1.BLOCK, rung.addr]
        targets = [target | (chip or 0) << CHIP_SHIFT for target in targets]
        if pointers != targets:
            meta[f"case.{k}.outcome"] = f"refused:{common.ADDRESS_NOT_TARGET}"
            meta[f"case.{k}.launches_after"] = meta[f"case.{k}.launches_before"]
            stopped = True
            state = (
                "BLOCKED",
                "precondition",
                f"case {case.name}：指针 {[_hex(p) for p in pointers]} 不是目标 "
                f"{[_hex(p) for p in targets]}，不发射",
            )
            s2._write_meta(out, meta)
            continue
        meta[f"case.{k}.addr"] = " ".join(_hex(p) for p in pointers)
        hi_len = rung.block_bytes - offset - extent
        # 每次发射前缓冲恢复成第一发之前的样子：c 与哨兵预填 fill；读方向高处是 a（先写进去）、低处是 c
        if case.direction == "R":
            _upload(dev, group, fill * offset + first.ljust(extent, b"\0") + fill * hi_len)
            _upload(dev, tail_block, second.ljust(extent, b"\0"))
            for buf in (low["lo"], low["c"], low["hi"]):
                _upload(dev, buf, fill * buf.nbytes)
        else:
            _upload(dev, low["a"], first.ljust(extent, b"\0"))
            _upload(dev, low["b"], second.ljust(extent, b"\0"))
            _upload(dev, group, fill * rung.block_bytes)
        s2._write_meta(out, meta)
        try:
            report = dev.launch(image, pointers, grid=case.grid, csr=(1, 1))
        except eager.Rejected as error:
            meta[f"case.{k}.outcome"] = f"refused:{error.code}"
            meta[f"case.{k}.launches_after"] = str(dev.stats()["launches"] - before_launches)
            stopped, state = True, window_kit.classify(error)
            s2._write_meta(out, meta)
            continue
        except eager.EagerFault as error:
            meta[f"case.{k}.outcome"] = f"{error.level}_fault"
            meta[f"case.{k}.launches_after"] = str(dev.stats()["launches"] - before_launches)
            meta["launch_delta"] = str(dev.stats()["launches"] - before_launches)
            _skip_rest(meta, plan, k + 1)  # 驱动在这里停下：后面没跑的逐条记 skipped
            s2._write_meta(out, meta)
            raise
        meta[f"case.{k}.loaded"] = "yes" if report["loaded"] else "no"
        meta[f"case.{k}.launches_after"] = str(dev.stats()["launches"] - before_launches)
        meta["launch_delta"] = str(dev.stats()["launches"] - before_launches)
        meta["loads_delta"] = str(dev.stats()["loads"] - before_loads)

        block = _read(dev, group)
        if case.direction == "R":
            c_block = _read(dev, low["c"])
            files = {
                "rb0": block[offset : offset + extent],
                "rb1": _read(dev, tail_block),
                "sent_lo": _read(dev, low["lo"]),
                "sent_hi": _read(dev, low["hi"]),
            }
        else:
            c_block = block[offset : offset + extent]
            files = {
                "rb0": _read(dev, low["a"]),
                "rb1": _read(dev, low["b"]),
                "sent_lo": block[:offset],
                "sent_hi": block[offset + extent :],
            }
        valid = 2 * case.elements
        files.update({"out": c_block[:valid], "tail": c_block[valid:]})
        for suffix, data in files.items():
            probe_drive._durable(out / f"{case.name}.{suffix}", data)
        meta[f"case.{k}.outcome"] = "ok"
        digest = hashlib.sha256(files["out"]).hexdigest()[:16]
        result = "match" if files["out"] == want else "differs"
        case_rows.append(
            f"case {case.name} dir={case.direction} target={_hex(case.rung)} a={_hex(pointers[0])} "
            f"b={_hex(pointers[1])} c={_hex(pointers[2])} block={_hex(group.addr)} "
            f"digest={digest} result={result}"
        )
        _write_text(out, "ladder.txt", _ladder_lines(ladder, case_rows))
        s2._write_meta(out, meta)
        _say(
            f"case {case.name}：发射完成（驱动自己的比对 {result}），设备自报耗时 {report['device_ns']}，"
            f"loaded {meta[f'case.{k}.loaded']}"
        )
    # ---- 指纹复读：阶梯做完（或停在拒绝上、设备没出故障）之后 ----
    second_reads = [_read(dev, buf) for _, buf, _ in prints]
    rows = [(addr, data, first_reads[i], second_reads[i]) for i, (addr, _, data) in enumerate(prints)]
    _write_text(out, "fingerprints.txt", _fingerprint_lines(rows))
    s2._write_meta(out, meta)
    return (
        state or ("PASS", "ok", "")
        if args.backend == "dort"
        else (state or ("PASS", "dry_run", "演练：假后端，不是板上的结果"))
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    after_open: Callable[[Any], None] | None = None,
    before_close: Callable[[Any], None] | None = None,
) -> Outcome:
    parser = s2.build_parser(
        "m16_s4_ladder.py",
        "步骤 ④ 的驱动：地址阶梯，同一份 vadd ELF 在池里由低到高的一串地址上读与写；末行是判定行。",
        "产物包目录（②a 那份 vadd：ccu0.elf、ccu1.elf、kabi.json、abi.txt，只读）",
        "关口计划文件（JSON，带 driver.ladder 段）",
    )
    parser.add_argument(
        "--chip",
        type=_chip_number,
        help="整条阶梯做在 chip k 上（假后端开 k + 1 颗芯粒的板；真板上芯粒数由板子报）；"
        "不给是 chip0，与原来一样",
    )
    args = parser.parse_args(argv)
    if (blocked := s2.check_board(parser, args)) is not None:
        return blocked
    try:
        plan = k1.load_plan(Path(args.plan))
        if plan.ladder is None:
            raise probe_drive.Refusal(
                "计划里没有 driver.ladder 段：④ 的计划要带阶梯的几何"
                "（python tools/m16_s4_ladder.py --print-plan）"
            )
        bundle = kabi_bundle.load_bundle(Path(args.bundle))
        if [arg["kind"] for arg in bundle.args] != ["ptr", "ptr", "ptr"]:
            raise probe_drive.Refusal(
                "④ 的驱动只收有三个指针实参、没有标量的 vadd（②a 那份）：产物包的实参不是"
            )
        out = probe_drive._prepare_out(Path(args.out))
    except (k1.PlanError, kabi_bundle.BundleError, probe_drive.Refusal) as error:
        return "BLOCKED", "precondition", str(error)
    return s2.open_and_drive(
        args,
        plan,
        bundle,
        out,
        _drive,
        step="④",
        pool_bytes=plan.ladder.pool_bytes,
        after_open=after_open,
        before_close=before_close,
        chips=args.chip + 1 if args.chip is not None and args.backend == "fake" else None,
    )


if __name__ == "__main__":
    if "--print-plan" in sys.argv[1:]:
        sys.exit(main_print(sys.argv[1:]))
    window_kit.run(lambda: main(sys.argv[1:]))
