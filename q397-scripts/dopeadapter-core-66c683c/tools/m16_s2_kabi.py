#!/usr/bin/env python3
"""步骤 ② 的驱动（kabi 发射的最小 kernel）：同一份 ELF 换三组地址、换标量字，不重编、不重载。

一关一个进程（上一关退出、判完、记完才起下一关）、一个新证据目录（输入在提交之前落盘，输出与设备报的时间
在完成之后落盘）、末行判定行（进程按它退出：0 PASS、1 FAIL、2 BLOCKED）。②a 是 docc 自带的 `vadd`（256 个
bf16、静态形状）换地址；②b 是手写探针换标量字（先发大值再发小值，漏写会读到上一次的值）。两关用同一个驱动：
产物包与 case 表不同，case 表在计划文件里（`judge_eager_k1.py` 的模块文档里有格式），判卷读同一份。

用法（窗口里用窗口 venv 的解释器）::

    python tools/m16_s2_kabi.py <产物包目录> --plan <计划文件> --backend fake|dort --out <证据目录> \\
        [--journal <目录>] [--board <板号> --board-lock <板锁>] [--wait-s 30] [--allow-unknown-drt]

`--backend dort` 时 `--board`、`--board-lock` 必给（门面不替人选板号与板锁，板锁写绝对路径）；`fake` 不许给。

产物包（`kabi_bundle.py`：`ccu0.elf`、`ccu1.elf`、`kabi.json`、`abi.txt`）读进来先把三者互相核一遍；不合格就停
（BLOCKED precondition），设备没碰过。流程，开了设备之后任何一步不过都停（没发射任何命令）：

1. 读产物包与计划；日志首行写明后端、一次发射最多等多久、两份 ELF 的哈希。
2. 开设备（`eager.open`，参数直接给；发射日志落在证据目录本身，`launches/` 一开始不许有）。**放行 pending
   的开关在这里给，是设备级的**（`allow_pending=True`）：能力表里还没有一行 verified，窗口里用到的构造都是
   pending，发射靠它放行；每次发射不再各自带。**先写证据头 meta.txt**（状态、版本字、设备层 `info()` 报的
   `allow_pending`、`kabi_info`…），再过 `window_kit.check_open`：状态不是 Success、
   版本字不在已知集（没给 `--allow-unknown-drt`）就停；头已经在盘上，独立判卷读它得出同一个类。
3. 构造 `KernelImage`（不碰设备）：两份 ELF 的哈希与计划里窗前记下的逐个相同，不同就不发射（这一条记成
   `refused:elf_hash_mismatch`，BLOCKED precondition；后面的 case 记 `skipped`）。
   `dev.info()["kabi"]` 对不上窗前记下的，或设备层报的 `allow_pending` 不是开着：停，BLOCKED precondition。
4. 每个 case：先 `gap` 字节的垫块（把后面的起址推开一段，换一组地址）；分 a、b、c 与前后两块哨兵缓冲
   （垫块与缓冲都握到整个跑完才放：池把放掉的地方用回，地址就不换了）；输入先落盘（`.in0`、`.in1`、
   `.want`，上传之前）；c 与哨兵预填 `sentinel.fill`；每次发射前缓冲恢复成第一发前的样子；
   `dev.launch(image, 实参, grid=…)`；发射一返回就记；读回 c、a、b 与两块哨兵落盘。
5. 出了拒绝或故障就停（不重试、不自己复位）：那条语句的 `outcome` 记成 `refused:<码>`、`job_fault` 或
   `device_fault`，后面没跑的逐条记 `skipped`；meta.txt 每条语句之后整份原子重写。数值不对不是停下的理由：
   照常记 `ok`，对错由判卷比。

末行：全部语句跑完（含数值不对）是 PASS（假后端写 `dry_run`）；这只说驱动跑完了，**不说数对**——判卷另做
（`judge_eager_k1.py`，只读证据，与跑作业分开）。拒绝与故障让异常往上走，由 `window_kit.classify` 归类。
"""

from __future__ import annotations

import argparse
import json
import os
import random
import struct
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge_eager_common as common  # noqa: E402
import judge_eager_k1 as k1  # noqa: E402
import kabi_bundle  # noqa: E402
import kabi_journal as kj  # noqa: E402
import probe_drive  # noqa: E402  - 落盘、证据目录、拒绝与证据写不下来的异常，与探针驱动共用
from dopeadapter import window_kit  # noqa: E402

Outcome = tuple[str, str, str]
SEED = "m16-s2"
GAP_NOTE = "垫块只记账、不上传、不碰设备内存"


def _say(text: str) -> None:
    print(text, flush=True)


def _bf16_of_int(value: int) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value)))[0] >> 16


def inputs_of(case: k1.PlanCase) -> tuple[bytes, bytes]:
    """这个 case 的两个操作数：t1 是 0 至 64 的整数（和精确），t2 是固定种子的有限、非次正规随机 bf16。"""
    rng = random.Random(f"{SEED}:{case.name}")
    if case.input == "t1":
        draw = [[_bf16_of_int(rng.randrange(0, 65)) for _ in range(case.elements)] for _ in range(2)]
    else:
        draw = [
            [
                (rng.getrandbits(1) << 15) | (rng.randrange(110, 136) << 7) | rng.getrandbits(7)
                for _ in range(case.elements)
            ]
            for _ in range(2)
        ]
    return common.pack_words(draw[0]), common.pack_words(draw[1])


def _arrange_fake(dev: Any, bundle: kabi_bundle.Bundle, plan: k1.Plan, hint: dict[str, Any]) -> None:
    """假后端：版本字取已知集里最新的并打开版本闸，主机参照当 kernel 登记。

    参照从寄存器取指针与标量，与真 kernel 的读法一致。
    """
    if not hasattr(dev, "_fake_register"):
        raise probe_drive.Refusal(
            "这个 dopeadapter 不带测试钩子（正式的轮子不带）：假后端臂跑不了，要开发构建（make ext）"
        )
    known = list(common.KNOWN_DRT_WORDS)
    dev._fake_set_info(status_ok=True, drt_version=known[-1], known_drt_words=known, gate_required=True)
    words, ptr_words, scalar_word = 0, [], {}
    for arg in bundle.args:
        if arg["kind"] == "ptr":
            ptr_words.append(words)
        else:
            scalar_word[arg["name"]] = words
        words += 2 if arg["kind"] == "i64" else 1
    count_name, unit = hint.get("count_scalar"), int(hint.get("per_unit", 1))
    fixed = plan.cases[0].elements

    def run(mem: Any) -> None:
        reg = lambda word: mem.reg(kj.P0_OFFSET + 4 * word)  # noqa: E731
        count = reg(scalar_word[count_name]) * unit if count_name else fixed
        left, right = (mem.read(reg(ptr_words[i]) << 6, 2 * count) for i in (0, 1))
        total = common.bf16_add_words(common.unpack_words(left), common.unpack_words(right))
        mem.write(reg(ptr_words[2]) << 6, common.pack_words(total))

    dev._fake_register(*bundle.elfs, run)


def _write_meta(out: Path, meta: dict[str, str]) -> None:
    probe_drive._durable(
        out / "meta.txt", "".join(f"{key} = {value}\n" for key, value in meta.items()).encode("utf-8")
    )


def _head(
    dev: Any, plan: k1.Plan, bundle: kabi_bundle.Bundle, backend: str, eager: Any
) -> tuple[dict[str, str], dict[str, Any]]:
    info = dev.info()
    word = info.get("drt_version")
    kabi = info.get("kabi") or {}
    meta = {
        "gate": plan.gate,
        "backend": backend,
        "status": "Success" if info.get("status_ok") is True else "NotSuccess",
        "drt_version": f"0x{word:08x}" if isinstance(word, int) else "-",
        "allow_pending": probe_drive._switch_word(info.get("allow_pending")),  # 设备层报的设备级开关
        "launch_delta": "0",
        "kernel": bundle.kernel,
        "kernel_id": f"0x{bundle.kernel_id:x}",
        "recorded_kernel_id": f"0x{plan.kernel_id:x}",
        "recorded_elf_hash": f"0x{plan.elf_hash[0]:x} 0x{plan.elf_hash[1]:x}",
        "kabi_info": " ".join(
            [str(kabi.get(key, "-")) for key in ("version", "max_words")]
            + [hex(kabi["ptr_end"]) if "ptr_end" in kabi else "-", str(kabi.get("overlap", "-"))]
        ),
        "sentinel_fill": f"0x{plan.sentinel_fill:02x}",
        "loads_delta": "0",
    }
    return meta, info


def _precondition(plan: k1.Plan, meta: dict[str, str]) -> str | None:
    """窗前记下的东西与现在读到的对得上才往下走；对不上说清楚（BLOCKED precondition）。"""
    if meta["allow_pending"] != "yes":
        return (
            f"设备层报的 allow_pending 是 {meta['allow_pending']}，不是开着的：窗口里用到的构造在能力表里"
            "都是 pending，没有这个开关发射会被守卫拒；不发射"
        )
    tokens = meta["kabi_info"].split()
    try:
        got = (kj.number(tokens[0]), kj.number(tokens[1]), kj.number(tokens[2]), tokens[3])
    except (kj.JournalError, IndexError):
        return f"dev.info()['kabi'] 读不出（{meta['kabi_info']!r}）：设备层没报 kabi，不发射"
    if got != plan.kabi:
        return f"dev.info()['kabi'] 是 {got}，窗前记下的是 {plan.kabi}：不发射"
    return None


def elf_hash_check(
    k: int, case: k1.PlanCase, plan: k1.Plan, bundle: kabi_bundle.Bundle, launches_before: int
) -> tuple[dict[str, str], Outcome | None]:
    """第 k 条语句的 ELF 哈希闸（②、④ 共用）：驱动不拿没演练过的 ELF 上板。

    回这条语句要记进 meta.txt 的键与停下的判定。装出来的两核 ELF 哈希与窗前记下的相同，判定是 None；
    不同就多记 `refused:elf_hash_mismatch`，发射后的发射数与发射前的相同。
    """
    assembled = (bundle.elf_hashes[0], bundle.elf_hashes[1])
    meta = {
        f"case.{k}.recorded_elf_hash": f"0x{plan.elf_hash[0]:x} 0x{plan.elf_hash[1]:x}",
        f"case.{k}.assembled_elf_hash": f"0x{assembled[0]:x} 0x{assembled[1]:x}",
        f"case.{k}.hash_checks": "1",
        f"case.{k}.launches_before": str(launches_before),
    }
    if assembled == plan.elf_hash:
        return meta, None
    meta[f"case.{k}.outcome"] = f"refused:{common.ELF_HASH_MISMATCH}"
    meta[f"case.{k}.launches_after"] = str(launches_before)
    why = f"case {case.name}：装出来的两核 ELF 哈希与窗前记下的不同，不发射"
    return meta, ("BLOCKED", "precondition", why)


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
    if args.backend == "fake":
        _arrange_fake(dev, bundle, plan, hint)
    if after_open is not None:
        after_open(dev)
    meta, info = _head(dev, plan, bundle, args.backend, eager)
    _write_meta(out, meta)  # 证据头：下面哪一步停下它都在
    if (problem := window_kit.check_open(info, allow_unknown_drt=args.allow_unknown_drt)) is not None:
        return "BLOCKED", problem[0], problem[1]
    if warning := window_kit.unknown_drt_warning(info):
        _say(warning)
    if why := _precondition(plan, meta):
        return "BLOCKED", "precondition", why
    for index, case in enumerate(plan.cases, 1):  # 先把每条语句的名字写下：没跑的稍后改成 skipped
        meta[f"case.{index}.name"] = case.name
    image = eager.KernelImage(
        bundle.record_text, *bundle.elfs
    )  # 记录解析得了、哈希与 note 对得上（不碰设备）
    before_loads, before_launches, stopped = dev.stats()["loads"], dev.stats()["launches"], False
    kept: list[Any] = []  # 分出去的缓冲句柄：握着，不让池把它们的地方还给后面的 case
    state: Outcome | None = None
    for k, case in enumerate(plan.cases, 1):
        if stopped:
            meta[f"case.{k}.outcome"] = "skipped"
            continue
        first, second = inputs_of(case)
        want = common.pack_words(
            common.bf16_add_words(common.unpack_words(first), common.unpack_words(second))
        )
        for suffix, data in (("in0", first), ("in1", second), ("want", want)):  # 输入先落盘
            probe_drive._durable(out / f"{case.name}.{suffix}", data)
        checked, blocked = elf_hash_check(k, case, plan, bundle, dev.stats()["launches"] - before_launches)
        meta.update(checked)
        if blocked is not None:
            stopped, state = True, blocked
            _write_meta(out, meta)
            continue
        # 垫块与每个 case 的缓冲都留到整个跑完才放：设备层的池是最佳适配、立即合并，放掉的地方会被后面的
        # case 用回，「同一份 ELF 换三组地址」就落空了（垫块只记账，不上传）
        if gap := int(hint.get("gap", {}).get(case.name, 0)):
            kept.append(dev.alloc(gap))
        sent = plan.sentinel_bytes
        lo, a, b, c, hi = (dev.alloc(n) for n in (sent, case.extent, case.extent, case.extent, sent))
        kept.extend((lo, a, b, c, hi))
        meta[f"case.{k}.addr"] = " ".join(f"0x{buf.addr:x}" for buf in (a, b, c))
        for name, value in case.scalars.items():
            meta[f"case.{k}.scalar.{name}"] = str(value)
        fill = bytes([plan.sentinel_fill])
        uploads = [
            (lo, fill * sent),
            (a, first.ljust(case.extent, b"\0")),
            (b, second.ljust(case.extent, b"\0")),
            (c, fill * case.extent),
            (hi, fill * sent),
        ]
        for buf, data in uploads:  # 每次发射前缓冲恢复成第一发之前的样子
            dev.upload(buf, data)
        values = [
            {"a": a, "b": b, "c": c}[
                ("a", "b", "c")[sum(1 for earlier in bundle.args[:i] if earlier["kind"] == "ptr")]
            ].addr
            if arg["kind"] == "ptr"
            else case.scalars[arg["name"]]
            for i, arg in enumerate(bundle.args)
        ]
        _write_meta(out, meta)
        jobs_before, started = dev.stats()["jobs"], time.perf_counter()
        try:
            report = dev.launch(image, values, grid=case.grid, csr=(1, 1))
        except eager.Rejected as error:
            meta[f"case.{k}.outcome"] = f"refused:{error.code}"
            meta[f"case.{k}.launches_after"] = str(dev.stats()["launches"] - before_launches)
            stopped, state = True, window_kit.classify(error)
            _write_meta(out, meta)
            continue
        except eager.EagerFault as error:
            meta[f"case.{k}.outcome"] = f"{error.level}_fault"
            meta[f"case.{k}.launches_after"] = str(dev.stats()["launches"] - before_launches)
            meta["launch_delta"] = str(dev.stats()["launches"] - before_launches)
            for later in range(k + 1, len(plan.cases) + 1):  # 驱动在这里停下：后面没跑的逐条记 skipped
                meta[f"case.{later}.outcome"] = "skipped"
            _write_meta(out, meta)
            raise
        elapsed = time.perf_counter() - started  # 一次 launch 调用的主机墙钟（grid 乘积个作业都在里面）
        jobs = dev.stats()["jobs"] - jobs_before  # 设备层数到的作业数：判卷拿它对计划里 grid 的乘积
        meta[f"case.{k}.jobs"] = str(jobs)
        meta[f"case.{k}.launch_ms"] = f"{elapsed * 1000:.3f}"
        meta[f"case.{k}.host_us_per_job"] = f"{elapsed * 1e6 / jobs:.1f}" if jobs else "-"
        meta[f"case.{k}.loaded"] = "yes" if report["loaded"] else "no"
        meta[f"case.{k}.launches_after"] = str(dev.stats()["launches"] - before_launches)
        meta["launch_delta"] = str(dev.stats()["launches"] - before_launches)
        meta["loads_delta"] = str(dev.stats()["loads"] - before_loads)
        got = {
            name: bytearray(buf.nbytes)
            for name, buf in (("a", a), ("b", b), ("c", c), ("lo", lo), ("hi", hi))
        }
        for name, buf in (("a", a), ("b", b), ("c", c), ("lo", lo), ("hi", hi)):
            dev.download(buf, got[name])
        valid = 2 * case.elements
        files = {
            "out": bytes(got["c"][:valid]),
            "tail": bytes(got["c"][valid:]),
            "rb0": bytes(got["a"]),
            "rb1": bytes(got["b"]),
            "sent_lo": bytes(got["lo"]),
            "sent_hi": bytes(got["hi"]),
        }
        for suffix, data in files.items():
            probe_drive._durable(out / f"{case.name}.{suffix}", data)
        meta[f"case.{k}.outcome"] = "ok"
        _write_meta(out, meta)
        _say(
            f"case {case.name}：发射完成，设备自报耗时 {report['device_ns']}，jobs {report['jobs']}，"
            f"loaded {meta[f'case.{k}.loaded']}"
        )
    _write_meta(out, meta)
    return (
        state or ("PASS", "ok", "")
        if args.backend == "dort"
        else (state or ("PASS", "dry_run", "演练：假后端，不是板上的结果"))
    )


def build_parser(
    prog: str = "m16_s2_kabi.py",
    description: str = "步骤 ② 的驱动：同一份 ELF 换地址、换标量字；末行是判定行。",
    bundle_help: str = "产物包目录（ccu0.elf、ccu1.elf、kabi.json、abi.txt，只读）",
    plan_help: str = "关口计划文件（JSON）",
) -> argparse.ArgumentParser:
    """②、④ 共用的命令行：两个驱动只在程序名、说明与产物包、计划两项的说明上不同。"""
    parser = argparse.ArgumentParser(prog=prog, allow_abbrev=False, description=description)
    parser.add_argument("bundle", help=bundle_help)
    parser.add_argument("--plan", required=True, help=plan_help)
    parser.add_argument("--backend", required=True, choices=("fake", "dort"))
    parser.add_argument("--out", required=True, help="证据目录：新目录或空目录")
    parser.add_argument(
        "--journal", help="设备层的发射日志目录；缺省就是证据目录本身（判卷要在那里找 launches/）"
    )
    parser.add_argument("--board", type=int)
    parser.add_argument("--board-lock")
    parser.add_argument("--wait-s", type=float, default=30.0)
    parser.add_argument("--allow-unknown-drt", action="store_true")
    return parser


def check_board(parser: argparse.ArgumentParser, args: argparse.Namespace) -> Outcome | None:
    """板号与板锁只给 dort，给 dort 就两样都要：给了 fake 是用法错，dort 缺了是 BLOCKED precondition。"""
    if args.backend != "dort" and (args.board is not None or args.board_lock is not None):
        parser.error("--board、--board-lock 只给 --backend dort")
    if args.backend == "dort" and (
        missing := [f for f, v in (("--board", args.board), ("--board-lock", args.board_lock)) if v is None]
    ):
        return (
            "BLOCKED",
            "precondition",
            f"--backend dort 要显式给 {'、'.join(missing)}（没有缺省的板号与板锁）",
        )
    return None


def open_and_drive(
    args: argparse.Namespace,
    plan: k1.Plan,
    bundle: kabi_bundle.Bundle,
    out: Path,
    drive: Callable[..., Outcome],
    *,
    step: str,
    pool_bytes: int | None = None,
    after_open: Callable[[Any], None] | None = None,
    before_close: Callable[[Any], None] | None = None,
    chips: int | None = None,
) -> Outcome:
    """产物包、计划与证据目录备好之后的共同部分（②、④ 共用）。

    写日志首行，开设备，跑 `drive`，把拒绝与证据写不下来归成判定，最后关设备。`pool_bytes` 给了就按它开池，
    并写进日志首行（④）。`chips` 只给假后端：假板开几颗芯粒（④ 在别的芯粒上演练时用）；给真板是 `ValueError`
    ——真板上几颗芯粒由板子报，门面不收这个参数。不给就与原来一样。
    """
    if chips is not None and args.backend != "fake":
        raise ValueError(
            f"chips 只给假后端：{args.backend} 上芯粒数由板子报（开了之后看 info() 的 chips），不收这个参数"
        )
    hint = json.loads(Path(args.plan).read_text(encoding="utf-8")).get("driver", {})
    hashes = " ".join(f"{each:016x}" for each in bundle.elf_hashes)
    where = f"，板 {args.board}，板锁 {args.board_lock}" if args.backend == "dort" else ""
    pool = "" if pool_bytes is None else f"池 {pool_bytes:#x} 字节，"
    _say(
        f"步骤 {step} 驱动 {plan.gate}：后端 {args.backend}{where}，{pool}"
        f"一次发射最多等 {args.wait_s:g} 秒，ELF 哈希 {hashes}"
    )
    options: dict[str, Any] = {"journal": args.journal or str(out), "wait_s": args.wait_s}
    if pool_bytes is not None:
        options["pool_bytes"] = pool_bytes
    if chips is not None:
        options["chips"] = chips
    # 设备级的放行开关：能力表里没有 verified 的行，发射靠它放行 pending 的构造
    options["allow_pending"] = True
    if args.backend == "dort":
        options.update({"board": args.board, "board_lock": args.board_lock})
    os.environ["DOPE_EAGER"] = "1"
    eager = probe_drive._facade()
    dev = eager.open(args.backend, **options)
    try:
        return drive(dev, bundle, plan, out, args, after_open, eager, hint)
    except probe_drive.Refusal as error:
        return "BLOCKED", "precondition", str(error)
    except probe_drive.EvidenceError as error:
        return "BLOCKED", "evidence_incomplete", str(error)
    finally:
        try:
            if before_close is not None:
                before_close(dev)
        finally:
            dev.close()


def main(
    argv: Sequence[str] | None = None,
    *,
    after_open: Callable[[Any], None] | None = None,
    before_close: Callable[[Any], None] | None = None,
) -> Outcome:
    parser = build_parser()
    args = parser.parse_args(argv)
    if (blocked := check_board(parser, args)) is not None:
        return blocked
    try:
        plan = k1.load_plan(Path(args.plan))
        bundle = kabi_bundle.load_bundle(Path(args.bundle))
        out = probe_drive._prepare_out(Path(args.out))
    except (k1.PlanError, kabi_bundle.BundleError, probe_drive.Refusal) as error:
        return "BLOCKED", "precondition", str(error)
    return open_and_drive(
        args, plan, bundle, out, _drive, step="②", after_open=after_open, before_close=before_close
    )


if __name__ == "__main__":
    window_kit.run(lambda: main(sys.argv[1:]))
