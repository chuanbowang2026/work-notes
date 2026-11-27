#!/usr/bin/env python3
"""带数据依赖的图重放：一串 bf16 加法，后一条读前一条的输出，录成图按给定窗口重放，与逐个发射比。

图里前后条目可以有数据依赖（前一条写、后一条读同一块缓冲）。图重放窗口大于 1 时，后一条的作业可能在
前一条还在跑时就推进去了；设备是不是按队列次序一次只执行一个作业，要在板上用带依赖的图核。驱动在同一块
板上依次：

1. 读 kernel 材料（`abi.txt`、`ccu0.elf`、`ccu1.elf`、`grid.json`），核它是 bf16 的逐元素加
   `add_func_noalpha_kernel_rank_1`、实参排布对得上；不对就停（BLOCKED precondition，设备没碰过）；
2. 开设备（图重放窗口取 `--replay-window`，其余取缺省），先写证据头 `meta.txt`，再过
   `window_kit.check_open`；
3. 三条链各写一份计划（`<链>.plan.txt`：每块缓冲、每次发射读哪写哪）与初始内容（`<链>.inputs.bin`：
   输入，与预填哨兵的输出），都在上传之前落盘；
4. **逐个发射**一遍：缓冲恢复成初始内容，按计划一次发射一个作业、同步做完再发下一个，读回全部缓冲
   （`<链>.eager.bin`）；
5. **录图**：同一串发射原样录进图（录制期间不执行），实例化；
6. **重放** `--replays` 遍：每遍之前缓冲恢复成初始内容，重放一次（整串交给后端的一次批量提交，同时在途
   至多图重放窗口个作业），读回全部缓冲（`<链>.replay<遍>.bin`），重放的回报（条目数、作业数、设备
   自报耗时）记进 `meta.txt`。

三条链用同一个 kernel（每个 program 512 个元素，一个作业两个 program 顺序做，作业 j 管第 1024·j 起的
1024 个元素）：

- `chain`：12 条，每条 1024 个元素（一个作业），X_k = X_(k-1) + C_k，每条写自己的缓冲：后一条读前一条
  刚写的（写后读）；
- `pingpong`：12 条，每条 1024 个元素，输出在两块缓冲之间来回：后一条还要写前一条刚读过的那块
  （读后写）；
- `shift`：8 组，每组一条 2048 个元素（两个作业）写 X，一条 1024 个元素（一个作业）读 X 的后半（宽的
  那条第二个作业写的）、写 Y 的前半；下一组宽的那条读整个 Y（前半是窄的那条刚写的，后半一开始就放好）。
  每个作业都依赖紧挨着它的前一个作业。

数都是小整数（bf16 精确），每条的常数 C_k 逐元素不同。窗口 1 与 2 各跑一关（一关一个进程、一个新证据
目录），判卷（`judge_graph_chain.py`）只读证据：逐个发射对主机参照、每遍重放对逐个发射，逐位比。

`--handoff`（要两颗芯粒的板）另加一条芯粒间交接的链 `handoff`：4 轮，每轮 chip0 上
A_k = F_(k-1) + C_k，拷到 chip1 的 B_k（`copy_at`，图里是一条拷贝条目），chip1 上 E_k = B_k + D_k，
再拷回 chip0 的 F_k，下一轮接着用（F_0 是输入）。每块 2 KiB、起址在 1 KiB 上，两个方向的拷贝都走
芯粒间直接搬（数据不经主机）；计划里拷贝写成 `copy` 行、缓冲带 `chip=1`，重放的回报另记拷贝数
（`replay.<链>.<遍>.copies`），判卷照计划把拷贝也算进主机参照。

用法（窗口里用窗口 venv 的解释器）::

    python tools/m19_graph_chain.py <材料目录> --backend fake|dort --out <证据目录> --replay-window 1|2 \\
        [--replays 3] [--journal <目录>] [--board <板号> --board-lock <板锁>] [--pool-mib 64] \\
        [--wait-s 30] [--allow-unknown-drt] [--handoff]

`--backend dort` 时 `--board`、`--board-lock` 必给；`fake` 不许给。假后端要测试钩子（`_fake_register`），
主机参照当 kernel 登记。

末行：全部做完是 PASS（假后端写 `dry_run`）；这只说驱动跑完了，**不说数对**——判卷另做。拒绝与故障让
异常往上走，由 `window_kit.classify` 归类；出了拒绝或故障就停，不重试、不自己复位。
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge_eager_common as common  # noqa: E402
import kabi_bundle  # noqa: E402
import kabi_journal as kj  # noqa: E402
import probe_drive  # noqa: E402  - 落盘、证据目录、拒绝与证据写不下来的异常，与探针驱动共用
from dopeadapter import window_kit  # noqa: E402

Outcome = tuple[str, str, str]

KERNEL = "add_func_noalpha_kernel_rank_1"
#: 记录里的实参排布：三个指针（读、读、写）、元素个数、两个没用的标量、两个网格参数。
LAYOUT = (
    ("ptr", "r"),
    ("ptr", "r"),
    ("ptr", "w"),
    ("i32", "s0"),
    ("i32", "num_tasks"),
    ("i32", "tiles_per_cta"),
    ("i32", "program_id_x"),
    ("i32", "num_programs_x"),
)
PER_PROGRAM = 512  # 一个 program 做的元素数
CORES_PER_JOB = 2  # 一个作业两个 program（两核）顺序做
PER_JOB = PER_PROGRAM * CORES_PER_JOB
SENTINEL = 0x5A5A  # 输出预填的 bf16 位型（约 1.5e16，与小整数的结果分得开）


def _say(text: str) -> None:
    print(text, flush=True)


def bf16(value: int) -> int:
    """小整数的 bf16 位型（|value| < 256 精确）。"""
    return struct.unpack("<I", struct.pack("<f", float(value)))[0] >> 16


@dataclass
class Launch:
    """计划里的一次发射：读 in0、in1，写 out，各是（缓冲名，起点的元素下标）；n 个元素。"""

    in0: tuple[str, int]
    in1: tuple[str, int]
    out: tuple[str, int]
    n: int

    @property
    def programs(self) -> int:
        return -(-self.n // PER_PROGRAM)

    @property
    def jobs(self) -> int:
        return -(-self.programs // CORES_PER_JOB)


@dataclass
class Copy:
    """计划里的一次设备内拷贝（`copy_at`）：从 src 拷 n 个元素到 dst（各是缓冲名、元素下标）。"""

    dst: tuple[str, int]
    src: tuple[str, int]
    n: int
    jobs = 0


@dataclass
class Chain:
    """一条链：缓冲、输出、按次序的发射与拷贝、不在 chip0 上的缓冲在哪颗芯粒上。

    缓冲是名字 → 初始内容（bf16 位型）；输出每遍之前恢复成哨兵。
    """

    name: str
    buffers: dict[str, list[int]] = field(default_factory=dict)
    outputs: list[str] = field(default_factory=list)
    launches: list[Launch | Copy] = field(default_factory=list)
    chips: dict[str, int] = field(default_factory=dict)

    def plan_text(self) -> str:
        lines = [f"chain {self.name}"]
        for name, words in self.buffers.items():
            role = "output" if name in self.outputs else "input"
            chip = self.chips.get(name, 0)
            lines.append(f"buffer {name} {len(words)} {role}" + (f" chip={chip}" if chip else ""))
        for k, step in enumerate(self.launches, 1):
            if isinstance(step, Copy):
                lines.append(
                    f"copy {k} dst={step.dst[0]}+{step.dst[1]} src={step.src[0]}+{step.src[1]} n={step.n}"
                )
                continue
            lines.append(
                f"launch {k} in0={step.in0[0]}+{step.in0[1]} in1={step.in1[0]}+{step.in1[1]} "
                f"out={step.out[0]}+{step.out[1]} n={step.n} jobs={step.jobs}"
            )
        return "\n".join(lines) + "\n"

    def image(self) -> bytes:
        """全部缓冲的初始内容，按计划里的次序接起来。"""
        return b"".join(common.pack_words(words) for words in self.buffers.values())


def _values(seed: int, n: int, span: int) -> list[int]:
    """逐元素不同的小整数（0 到 span-1），由种子与下标定。"""
    return [bf16((seed * 7 + i * 3 + (i >> 5)) % span) for i in range(n)]


def build_chains() -> dict[str, Chain]:
    """三条链（数都是小整数：和精确，不舍入）。"""
    chains: dict[str, Chain] = {}

    one = Chain("chain")
    one.buffers["x0"] = _values(1, PER_JOB, 16)
    for k in range(1, 13):
        one.buffers[f"c{k}"] = _values(10 + k, PER_JOB, 8)
        one.buffers[f"x{k}"] = [SENTINEL] * PER_JOB
        one.outputs.append(f"x{k}")
        one.launches.append(Launch((f"x{k - 1}", 0), (f"c{k}", 0), (f"x{k}", 0), PER_JOB))
    chains[one.name] = one

    pingpong = Chain("pingpong")
    pingpong.buffers["p"] = _values(2, PER_JOB, 16)
    pingpong.buffers["q"] = [SENTINEL] * PER_JOB
    pingpong.outputs.append("q")  # p 是输入，会被第 2、4……条盖掉：每遍之前恢复成它的初始内容
    for k in range(1, 13):
        pingpong.buffers[f"c{k}"] = _values(30 + k, PER_JOB, 8)
        source, target = ("p", "q") if k % 2 else ("q", "p")
        pingpong.launches.append(Launch((source, 0), (f"c{k}", 0), (target, 0), PER_JOB))
    chains[pingpong.name] = pingpong

    shift = Chain("shift")
    wide = 2 * PER_JOB
    previous = "y0"
    shift.buffers["y0"] = _values(3, wide, 16)
    for g in range(1, 9):
        shift.buffers[f"a{g}"] = _values(50 + g, wide, 4)
        shift.buffers[f"x{g}"] = [SENTINEL] * wide
        shift.buffers[f"b{g}"] = _values(70 + g, PER_JOB, 4)
        # y 的前半是窄的那条写的输出（预填哨兵），后半一开始就放好、不变
        shift.buffers[f"y{g}"] = [SENTINEL] * PER_JOB + _values(90 + g, PER_JOB, 8)
        shift.outputs += [f"x{g}", f"y{g}"]
        shift.launches.append(Launch((previous, 0), (f"a{g}", 0), (f"x{g}", 0), wide))
        shift.launches.append(Launch((f"x{g}", PER_JOB), (f"b{g}", 0), (f"y{g}", 0), PER_JOB))
        previous = f"y{g}"
    chains[shift.name] = shift
    return chains


def build_handoff() -> Chain:
    """芯粒间交接的链（见模块文档）：每轮 chip0 上一加、拷到 chip1、chip1 上一加、拷回 chip0。"""
    handoff = Chain("handoff")
    handoff.buffers["f0"] = _values(5, PER_JOB, 16)
    for k in range(1, 5):
        handoff.buffers[f"c{k}"] = _values(110 + k, PER_JOB, 4)
        handoff.buffers[f"d{k}"] = _values(130 + k, PER_JOB, 4)
        handoff.chips[f"d{k}"] = 1
        for name, chip in ((f"a{k}", 0), (f"b{k}", 1), (f"e{k}", 1), (f"f{k}", 0)):
            handoff.buffers[name] = [SENTINEL] * PER_JOB
            handoff.outputs.append(name)
            if chip:
                handoff.chips[name] = chip
        handoff.launches += [
            Launch((f"f{k - 1}", 0), (f"c{k}", 0), (f"a{k}", 0), PER_JOB),
            Copy((f"b{k}", 0), (f"a{k}", 0), PER_JOB),
            Launch((f"b{k}", 0), (f"d{k}", 0), (f"e{k}", 0), PER_JOB),
            Copy((f"f{k}", 0), (f"e{k}", 0), PER_JOB),
        ]
    return handoff


# ───────────────────────── 材料 ─────────────────────────


@dataclass(frozen=True)
class Material:
    record_text: str
    elfs: tuple[bytes, bytes]
    kernel_id: int


def load_material(directory: Path) -> Material:
    """读 kernel 材料：记录、两份 ELF、grid.json；kernel 与实参排布对不上抛 `probe_drive.Refusal`。"""
    try:
        record_text = (directory / "abi.txt").read_text(encoding="utf-8")
        elfs = ((directory / "ccu0.elf").read_bytes(), (directory / "ccu1.elf").read_bytes())
        grid = json.loads((directory / "grid.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise probe_drive.Refusal(
            f"材料目录 {directory} 读不全（abi.txt、ccu0.elf、ccu1.elf、grid.json）：{error}"
        ) from None
    fields: dict[str, str] = {}
    args: list[tuple[str, str]] = []
    for line in record_text.splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] == "arg":
            kind = words[2]
            args.append((kind, words[4] if kind == "ptr" else words[3]))
        else:
            fields.setdefault(words[0], " ".join(words[1:]))
    if fields.get("kernel") != KERNEL:
        raise probe_drive.Refusal(
            f"材料的 kernel 是 {fields.get('kernel')!r}，这个驱动只认 {KERNEL}（bf16 逐元素加）"
        )
    if fields.get("expansion") != "single":
        raise probe_drive.Refusal(
            f"材料的 expansion 是 {fields.get('expansion')!r}，要 single（一个作业一次发射）"
        )
    if tuple(args) != LAYOUT:
        raise probe_drive.Refusal(f"材料的实参排布是 {args}，要 {list(LAYOUT)}")
    if grid.get("cores_per_job") != CORES_PER_JOB:
        raise probe_drive.Refusal(
            f"grid.json 的 cores_per_job 是 {grid.get('cores_per_job')!r}，要 {CORES_PER_JOB}"
        )
    roles = {item.get("query"): item.get("index") for item in grid.get("grid_params", [])}
    if roles != {"program_id_x": 6, "num_programs_x": 7}:
        raise probe_drive.Refusal(
            f"grid.json 的 grid_params 是 {roles}，要 program_id_x 在 6、num_programs_x 在 7"
        )
    try:
        kernel_id = int(fields.get("kernel_id", ""), 0)
    except ValueError:
        raise probe_drive.Refusal(f"记录里的 kernel_id 读不出：{fields.get('kernel_id')!r}") from None
    return Material(record_text, elfs, kernel_id)


# ───────────────────────── 假后端 ─────────────────────────


def _arrange_fake(dev: Any, material: Material) -> None:
    """假后端：版本字取已知集里最新的并打开版本闸；主机参照当 kernel 登记。

    参照从寄存器取指针、元素个数与作业号，与真 kernel 的读法一致。
    """
    if not hasattr(dev, "_fake_register"):
        raise probe_drive.Refusal(
            "这个 dopeadapter 不带测试钩子（正式的轮子不带）：假后端臂跑不了，要开发构建（make ext）"
        )
    known = list(common.KNOWN_DRT_WORDS)
    dev._fake_set_info(status_ok=True, drt_version=known[-1], known_drt_words=known, gate_required=True)

    def run(mem: Any) -> None:
        reg = lambda word: mem.reg(kj.P0_OFFSET + 4 * word)  # noqa: E731
        n, job = reg(3), reg(6)
        start = job * PER_JOB
        count = max(0, min(n, start + PER_JOB) - start)
        if count == 0:
            return
        left, right = (mem.read((reg(i) << 6) + 2 * start, 2 * count) for i in (0, 1))
        total = common.bf16_add_words(common.unpack_words(left), common.unpack_words(right))
        mem.write((reg(2) << 6) + 2 * start, common.pack_words(total))

    dev._fake_register(*material.elfs, run)


# ───────────────────────── 跑 ─────────────────────────


def _write_meta(out: Path, meta: dict[str, str]) -> None:
    probe_drive._durable(
        out / "meta.txt", "".join(f"{key} = {value}\n" for key, value in meta.items()).encode("utf-8")
    )


@dataclass
class Placed:
    """一条链在设备上的缓冲与按次序的每一步：一个作业（实参, grid）或一次拷贝（目标, (源, 字节数)）。"""

    bufs: dict[str, Any]
    ops: list[tuple[str, Any, Any]]

    @property
    def jobs(self) -> list[Any]:
        return [op[1] for op in self.ops if op[0] == "job"]

    def run(self, dev: Any, image: Any) -> None:
        """按次序做一遍：作业发射、拷贝 `copy_at`（录制期间同样调，由设备层只记不做）。"""
        for kind, first, second in self.ops:
            if kind == "job":
                dev.launch(image, first, grid=second)
            else:
                dev.copy_at(first, second[0], second[1])

    def snapshot(self, dev: Any) -> bytes:
        parts = []
        for buf in self.bufs.values():
            got = bytearray(buf.nbytes)
            dev.download(buf, got)
            parts.append(bytes(got))
        return b"".join(parts)


def _place(dev: Any, chain: Chain) -> Placed:
    bufs = {
        name: dev.alloc(2 * len(words), chip=chain.chips.get(name, 0))
        for name, words in chain.buffers.items()
    }
    ops: list[tuple[str, Any, Any]] = []
    for step in chain.launches:
        if isinstance(step, Copy):
            at = lambda where: bufs[where[0]].addr + 2 * where[1]  # noqa: E731
            ops.append(("copy", at(step.dst), (at(step.src), 2 * step.n)))
            continue
        for job in range(step.jobs):
            args = [
                bufs[step.in0[0]].addr + 2 * step.in0[1],
                bufs[step.in1[0]].addr + 2 * step.in1[1],
                bufs[step.out[0]].addr + 2 * step.out[1],
                step.n,
                0,
                0,
                job,
                step.programs,
            ]
            ops.append(("job", args, (step.programs, 1, 1)))
    return Placed(bufs, ops)


def _restore(dev: Any, chain: Chain, placed: Placed) -> None:
    for name, words in chain.buffers.items():
        dev.upload(placed.bufs[name], common.pack_words(words))


def _drive(
    dev: Any,
    material: Material,
    chains: dict[str, Chain],
    out: Path,
    args: argparse.Namespace,
    eager: Any,
    after_open: Callable[[Any], None] | None,
) -> Outcome:
    if args.backend == "fake":
        _arrange_fake(dev, material)
    if after_open is not None:
        after_open(dev)
    info = dev.info()
    word = info.get("drt_version")
    meta: dict[str, str] = {
        "backend": args.backend,
        "status": "Success" if info.get("status_ok") is True else "NotSuccess",
        "drt_version": f"0x{word:08x}" if isinstance(word, int) else "-",
        "allow_pending": probe_drive._switch_word(info.get("allow_pending")),
        "replay_window": str(info.get("replay_window", "-")),
        "batch_window": str(info.get("batch_window", "-")),
        "requested_replay_window": str(args.replay_window),
        "kernel": KERNEL,
        "kernel_id": f"0x{material.kernel_id:x}",
        "elf_hash": " ".join(f"0x{kabi_bundle.fnv1a64(elf):x}" for elf in material.elfs),
        "replays": str(args.replays),
        "chains": " ".join(chains),
    }
    for name, chain in chains.items():
        meta[f"chain.{name}.entries"] = str(sum(launch.jobs for launch in chain.launches))
        meta[f"chain.{name}.outcome"] = "pending"
    _write_meta(out, meta)  # 证据头：下面哪一步停下它都在
    if (problem := window_kit.check_open(info, allow_unknown_drt=args.allow_unknown_drt)) is not None:
        return "BLOCKED", problem[0], problem[1]
    if warning := window_kit.unknown_drt_warning(info):
        _say(warning)
    if "handoff" in chains and int(info.get("chips", 1)) < 2:
        return (
            "BLOCKED",
            "precondition",
            f"--handoff 要两颗芯粒的板，设备层报 {info.get('chips', 1)} 颗：不发射",
        )
    if meta["replay_window"] != str(args.replay_window):
        return (
            "BLOCKED",
            "precondition",
            f"设备层报的图重放窗口是 {meta['replay_window']}，要的是 {args.replay_window}：不发射",
        )
    image = eager.KernelImage(material.record_text, *material.elfs)  # 不碰设备
    placed: dict[str, Placed] = {}
    for name, chain in chains.items():  # 计划与初始内容先落盘
        probe_drive._durable(out / f"{name}.plan.txt", chain.plan_text().encode("utf-8"))
        probe_drive._durable(out / f"{name}.inputs.bin", chain.image())
        placed[name] = _place(dev, chain)
    for name, chain in chains.items():  # 逐个发射：一次一个作业，同步做完再发下一个（拷贝当场做）
        _restore(dev, chain, placed[name])
        placed[name].run(dev, image)
        probe_drive._durable(out / f"{name}.eager.bin", placed[name].snapshot(dev))
        _say(f"链 {name}：逐个发射 {len(placed[name].jobs)} 个作业做完")
    graphs: dict[str, Any] = {}
    for name in chains:  # 录图：同一串发射与拷贝原样录进去（录制期间不执行），实例化
        dev.record_begin()
        try:
            placed[name].run(dev, image)
        except BaseException:
            dev.record_discard()
            raise
        graphs[name] = dev.record_end().instantiate(dev)
        meta[f"chain.{name}.graph_entries"] = str(len(graphs[name]))
    _write_meta(out, meta)
    for r in range(1, args.replays + 1):
        for name, chain in chains.items():
            _restore(dev, chain, placed[name])
            report = graphs[name].replay(dev)
            probe_drive._durable(out / f"{name}.replay{r}.bin", placed[name].snapshot(dev))
            meta[f"replay.{name}.{r}.entries"] = str(report.get("entries"))
            meta[f"replay.{name}.{r}.jobs"] = str(report.get("jobs"))
            if any(isinstance(step, Copy) for step in chain.launches):
                meta[f"replay.{name}.{r}.copies"] = str(report.get("copies"))
            device_ns = report.get("device_ns")
            meta[f"replay.{name}.{r}.device_ns"] = str(device_ns) if device_ns is not None else "-"
            _write_meta(out, meta)
        _say(f"第 {r} 遍重放做完（图重放窗口 {meta['replay_window']}）")
    for name in chains:
        meta[f"chain.{name}.outcome"] = "ok"
    if "handoff" in chains:  # 交接的拷贝走没走芯粒间直接搬：整个设备层的拷贝字节，别的链没有拷贝
        stats = dev.stats()
        for key in ("core.d2d_direct_bytes", "core.d2d_host_bounce_bytes"):
            meta[key] = str(stats.get(key, 0))
    _write_meta(out, meta)
    if args.backend == "dort":
        return "PASS", "ok", ""
    return "PASS", "dry_run", "演练：假后端，不是板上的结果"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="m19_graph_chain.py",
        allow_abbrev=False,
        description="带数据依赖的图重放与逐个发射逐位比的驱动；末行是判定行。",
    )
    parser.add_argument("material", help="kernel 材料目录（abi.txt、ccu0.elf、ccu1.elf、grid.json，只读）")
    parser.add_argument("--backend", required=True, choices=("fake", "dort"))
    parser.add_argument("--out", required=True, help="证据目录：新目录或空目录")
    parser.add_argument("--replay-window", type=int, required=True, choices=range(1, 8), metavar="1..7")
    parser.add_argument("--replays", type=int, default=3, help="重放几遍（缺省 3）")
    parser.add_argument("--journal", help="设备层的发射日志目录；缺省是证据目录下的 journal/")
    parser.add_argument("--board", type=int)
    parser.add_argument("--board-lock")
    parser.add_argument("--pool-mib", type=int, help="池区大小（MiB）；不给取设备层的缺省")
    parser.add_argument("--wait-s", type=float, default=30.0)
    parser.add_argument("--allow-unknown-drt", action="store_true")
    parser.add_argument("--handoff", action="store_true", help="另加芯粒间交接的链 handoff（要两颗芯粒的板）")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    after_open: Callable[[Any], None] | None = None,
) -> Outcome:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.backend != "dort" and (args.board is not None or args.board_lock is not None):
        parser.error("--board、--board-lock 只给 --backend dort")
    if args.replays < 1:
        parser.error("--replays 至少 1")
    if args.backend == "dort" and (
        missing := [f for f, v in (("--board", args.board), ("--board-lock", args.board_lock)) if v is None]
    ):
        return (
            "BLOCKED",
            "precondition",
            f"--backend dort 要显式给 {'、'.join(missing)}（没有缺省的板号与板锁）",
        )
    try:
        material = load_material(Path(args.material))
        out = probe_drive._prepare_out(Path(args.out))
    except probe_drive.Refusal as error:
        return "BLOCKED", "precondition", str(error)
    chains = build_chains()
    if args.handoff:
        chains["handoff"] = build_handoff()
    where = f"，板 {args.board}，板锁 {args.board_lock}" if args.backend == "dort" else ""
    _say(
        f"带依赖的图重放：后端 {args.backend}{where}，图重放窗口 {args.replay_window}，"
        f"重放 {args.replays} 遍，"
        f"链 {'、'.join(f'{n}（{sum(x.jobs for x in c.launches)} 个作业）' for n, c in chains.items())}"
    )
    options: dict[str, Any] = {
        "journal": args.journal or str(out / "journal"),
        "wait_s": args.wait_s,
        "allow_pending": True,
        "replay_window": args.replay_window,
    }
    if args.pool_mib is not None:
        options["pool_bytes"] = args.pool_mib << 20
    if args.handoff and args.backend == "fake":
        options["chips"] = 2
    if args.backend == "dort":
        options.update({"board": args.board, "board_lock": args.board_lock})
    os.environ["DOPE_EAGER"] = "1"
    eager = probe_drive._facade()
    dev = eager.open(args.backend, **options)
    try:
        return _drive(dev, material, chains, out, args, eager, after_open)
    except probe_drive.Refusal as error:
        return "BLOCKED", "precondition", str(error)
    except probe_drive.EvidenceError as error:
        return "BLOCKED", "evidence_incomplete", str(error)
    finally:
        dev.close()


if __name__ == "__main__":
    window_kit.run(lambda: main(sys.argv[1:]))
