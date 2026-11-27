#!/usr/bin/env python3
"""步骤 ① 的小判卷：读 `probe info` 的原样 stdout，核设备自检（一期 kabi 上板窗口）。

只用标准库，`python3 -I` 下跑；要与同目录的 judge_eager_common.py、drt_words.py、
kabi_journal.py 一起带走。判定行的格式、失败怎么归类、必过清单与 skip 的规矩见 judge_eager_common.py。

用法：

    python3 -I tools/judge_eager_info.py <probe info 的原样 stdout 文件> --require 项名,项名,…
        [--log <同一次运行的 stderr 文件>] [--expect-chips 2] [--expect-dram-mb 65536] [--allow-unknown-drt]

`--require` 必给、非空，要把下面的每一项都列上；必过项里有被跳过的（没给 `--log` 却要 `queue`）
判 BLOCKED `evidence_incomplete`，不是 PASS。

## 读什么（`probe info` 的原样输出，窗口脚本存的 `<关口>.stdout`）

    # dort commit id: …                      表头里有这一行才是 dort 的输出（非 Linux 打「没有 dort」）
    status = Success
    chip_num = 2
    DeviceRT 版本字 = 0x03010101（rt 3.1 / ABI 1.1，已知版本）
    get_dev_info =
    …Device Name: KS01 …DRAM Size: 65536 MB …
    # 判定：PASS（ok），退出码 0              最后一个以「# 判定：」开头的行；没有就按 BLOCKED script_error

dort 自己打的拼写是 `Deivce Name`，两种拼法都认。读不到的、写不全的、重复的键判 BLOCKED
`evidence_incomplete`。

**换行**：探针与 dort 只按 `\n` 写，所以原样证据里出现 `\r` 说明被终端或传输改过（每一行都会带，
判 BLOCKED `evidence_incomplete`）。**唯一的例外是设备库（DeviceRT）`get_dev_info` 自己打的第一条
分隔线**：整行只有等号，行尾是 `\r\n`（真板输出里恰有这一个 `\r`：三次不同时间、不同程序的真板输出都是，
见 `tests/data/probe-info-*`）。判卷只放过这一处：整份证据里 `\r` 恰有一个、
并且就在这样一行的行尾；别处有 `\r`、或者 `\r` 不止一个，照旧判不合格。没有 `\r` 也照判（不要求一定有）。

## 检查项与判据

- `backend`  表头里有 `# dort` 一行：板上的输出，不是别的（没有这一行判 FAIL `backend_mismatch`）。
- `verdict`  探针自己的末行判定是 PASS；不是就原样带出它的判定与类（探针自己已经判了 BLOCKED 或 FAIL）。
- `status`   `status = Success`；不是判 BLOCKED `hardware_lifecycle_failure`（设备没就绪：不再读写，保现场）。
- `chips`    `chip_num` 等于 `--expect-chips`（缺省 2：双芯粒板）；不是判 BLOCKED `env_blocked`。
- `product`  产品号（`Device Name`）前 4 个字符是 `KS01`；不是判 BLOCKED `env_blocked`。
- `drt`      DeviceRT 版本字在已知集（`drt_words.py`：2.1、3.0、3.1）里，或给了
             `--allow-unknown-drt`（要先报负责人，判定行里写出来）；不在判 BLOCKED `env_blocked`，
             没有任何作业发出，设备没有故障，先复服再报。**读到的版本字与解码原样写进报告与判定行补充**
             （固件不由我们换，板上是哪个就用哪个，版本字进证据）。
- `dram`     整板 DRAM（`DRAM Size`，MB）等于 `--expect-dram-mb`（缺省 65536，第一次上板窗口读到的）；
             不是判 BLOCKED `env_blocked`。每芯粒容量 = 整板 ÷ 芯粒数，**标明是推算**（要 DeviceRT 的
             `MemQuery` 或 `DEVICE_INFO+0x4C` 才是读数，dort 今天没有对外的访问器）：
             地址阶梯取池顶时据此保守。
- `queue`    要 `--log`：同一次运行的 stderr（dort 的告警在那里）。「端队列清了 256 条」
             是设备要复位的告警，判 BLOCKED `hardware_lifecycle_failure`（保现场）；
             「端队列里有上一个进程留下的完成条目」「端队列条目归不了位」记进报告（C5：
             `open` 丢弃的条数：dort 每丢弃一条残留打一行「…完成条目 (lo=…, hi=…) —— 丢弃。」，
             所以按这种行的行数记；「归不了位」不算丢弃），不判。

没有判的：芯粒掩码（`probe info` 不印它）。几处问题并存：必过项里有 FAIL 就判 FAIL，否则 BLOCKED；
设备级（`hardware_lifecycle_failure`）排在别的前面，同一档按检查项的次序取第一个。
"""

from __future__ import annotations

import argparse
import re
import sys
import traceback
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

# python3 -I 不把脚本所在目录放进 sys.path：自己加，只加本目录，加在最后（标准库先找）。
sys.path.append(str(Path(__file__).resolve().parent))
import drt_words  # noqa: E402
import judge_eager_common as common  # noqa: E402

ITEMS = ("backend", "verdict", "status", "chips", "product", "drt", "dram", "queue")
PRODUCT_PREFIX = "KS01"
DEFAULT_CHIPS, DEFAULT_DRAM_MB = 2, 65536
VERDICT = re.compile(r"# 判定：(PASS|FAIL|BLOCKED)（([A-Za-z0-9_+]+)(?: (.*))?），退出码 ([0-9]+)")
ALERT_256 = "端队列清了 256 条"
STALE_ENTRY = "端队列里有上一个进程留下的完成条目"  # dort 打开设备时每丢弃一条残留打一行，行里没有条数
ALERT_STALE = (STALE_ENTRY, "端队列条目归不了位")
DROPPED = re.compile(r"清了\s*([0-9]+)\s*条")
#: 设备库 `get_dev_info` 打的第一条分隔线：整行只有等号，行尾 `\r\n`（真板输出里唯一的 `\r`）。
VENDOR_BANNER_CR = re.compile(r"^=+\r\n", re.MULTILINE)
broken, fail, block = common.broken, common.fail, common.block


@dataclass(frozen=True)
class Expect:
    chips: int = DEFAULT_CHIPS
    dram_mb: int = DEFAULT_DRAM_MB
    log: Path | None = None


@dataclass
class Info:
    """`probe info` 的输出读成的样子；没读到的是 None，读坏的另记进 problems。"""

    dort: bool = False
    status: str | None = None
    chips: int | None = None
    word: int | None = None
    word_text: str | None = None
    product: str | None = None
    dram_mb: int | None = None
    verdict: tuple[str, str, str, int] | None = None
    problems: list[str] | None = None


def parse(text: str) -> Info:
    info = Info(problems=[])
    problems = info.problems
    assert problems is not None
    lines = text.split("\n")
    seen: dict[str, int] = {}

    def once(key: str, value: str) -> bool:
        seen[key] = seen.get(key, 0) + 1
        if seen[key] > 1:
            problems.append(f"{key} 写了不止一行（每个键恰好一行）")
            return False
        return True

    in_block = False
    for line in (raw.removesuffix("\r") for raw in lines):  # CRLF 另有一句话报（judge_info），这里照读
        if line.startswith("# dort "):
            info.dort = True
        if line.startswith("# 判定："):
            match = VERDICT.fullmatch(line)
            info.verdict = (match[1], match[2], match[3] or "", int(match[4])) if match else None
            if not match:
                problems.append(f"判定行写不对：{line!r}")
            in_block = False
            continue
        if line.startswith("status = ") and once("status", line):
            info.status = line.removeprefix("status = ").strip()
        elif line.startswith("chip_num = ") and once("chip_num", line):
            text = line.removeprefix("chip_num = ").strip()
            if re.fullmatch(r"[0-9]+", text):
                info.chips = int(text)
            else:
                problems.append(f"chip_num 要是整数，写的是 {text!r}")
        elif line.startswith("DeviceRT 版本字 = ") and once("DeviceRT 版本字", line):
            body = line.removeprefix("DeviceRT 版本字 = ").strip()
            match = re.match(r"0[xX]([0-9a-fA-F]{1,8})", body)
            if match:
                info.word, info.word_text = int(match[1], 16), body
            elif body.startswith("读不到"):
                info.word_text = body
            else:
                problems.append(f"DeviceRT 版本字要写 0x 开头的十六进制或「读不到」，写的是 {body!r}")
        elif line.startswith("get_dev_info ="):
            in_block = True
        elif in_block:
            name = re.fullmatch(r"\s*De[iv]+ce Name:\s*(.*?)\s*", line)
            dram = re.fullmatch(r"\s*DRAM Size:\s*([0-9]+)\s*MB\s*", line)
            if name and once("Device Name", line):
                info.product = name[1]
            elif dram and once("DRAM Size", line):
                info.dram_mb = int(dram[1])
    return info


def log_alerts(path: Path) -> tuple[list[str], int | None, str | None]:
    """同一次运行的 stderr：（端队列告警的原句，丢弃条数（读得出才有），读不了的原因）。"""
    try:
        text = path.read_bytes().decode("utf-8")
    except (OSError, ValueError) as error:
        return [], None, f"读不了 {path.name}（{error.__class__.__name__}）"
    found = [
        line.strip()
        for line in text.split("\n")
        if ALERT_256 in line or any(phrase in line for phrase in ALERT_STALE)
    ]
    # 丢弃的条数：「完成条目」那种告警每一行是一条残留（行里要是写了「清了 N 条」就按它的数）；
    # 「归不了位」与 256 条那一句不算丢弃。一行也没有就读不出（None）。
    stale = [line for line in found if STALE_ENTRY in line]
    counts = [int(m[1]) if (m := DROPPED.search(line)) else 1 for line in stale]
    return found, (sum(counts) if counts else None), None


def judge_info(gate: common.Gate, path: Path, options: common.Options, expect: Expect) -> common.Outcome:
    try:
        text = path.read_bytes().decode("utf-8")
    except FileNotFoundError:
        return common.stop(gate, 2, "evidence_incomplete", f"没有 {path.name}：探针的原样 stdout 没存下来")
    except (OSError, ValueError) as error:
        return common.stop(gate, 2, "evidence_incomplete", f"读不了 {path.name}：{error}")
    info = parse(text)
    if (cr := text.count("\r")) and not (cr == 1 and VENDOR_BANNER_CR.search(text)):
        info.problems = [
            *(info.problems or []),
            f"{path.name} 里有 {cr} 个 \\r（CRLF）：探针只按 \\n 写，"
            "只有设备库打的那条等号分隔线带一个 \\r\\n，别的 \\r 说明被改过",
        ]
    missing = [
        label
        for label, value in (
            ("status", info.status),
            ("chip_num", info.chips),
            ("DeviceRT 版本字", info.word_text),
            ("Device Name", info.product),
            ("DRAM Size", info.dram_mb),
        )
        if value is None
    ]
    report = common.Report(gate, options, common.BACKEND)
    if info.verdict is None:  # 没有判定行（进程被杀、被 kill）一律按 2 script_error
        report.add(
            "verdict", [block("script_error", f"{path.name} 里没有判定行：进程没打完就没了，按 BLOCKED 判")]
        )
    elif info.verdict[0] != "PASS":
        label, cls, note, _ = info.verdict
        code = common.EXIT_CODES[label]
        report.add("verdict", [(code, cls, f"探针自己判了 {label}（{cls}）：{note}")])
    else:
        report.add("verdict", [])
    report.add(
        "backend",
        [] if info.dort else [fail("backend_mismatch", "表头里没有 `# dort` 一行：不是 dort 一臂的输出")],
    )
    damaged = [*(info.problems or []), *([f"没读到 {'、'.join(missing)}"] if missing else [])]
    report.lines.append(f"关口 {gate.name}（输入 {path.name}）")
    # 读不全的整体记成证据不全，别的项能判的照判
    by_item: dict[str, list[common.Problem]] = {
        item: [] for item in ITEMS if item not in ("backend", "verdict")
    }
    if damaged:
        by_item["status"].append(broken("；".join(damaged)))
    if info.status is not None and info.status != "Success":
        by_item["status"].insert(
            0,
            block(
                "hardware_lifecycle_failure", f"open 之后 status() 是 {info.status!r}，不是 Success（保现场）"
            ),
        )
    if info.chips is not None and info.chips != expect.chips:
        why = f"chip_num 是 {info.chips}，要 {expect.chips}（--expect-chips）"
        by_item["chips"].append(block("env_blocked", why))
    if info.product is not None and not info.product.startswith(PRODUCT_PREFIX):
        why = f"产品号是 {info.product!r}，前 {len(PRODUCT_PREFIX)} 个字符要是 {PRODUCT_PREFIX}"
        by_item["product"].append(block("env_blocked", why))
    if info.word_text is not None:
        report.lines.append(f"  DeviceRT 版本字：{drt_words.describe(info.word)}（读到哪个就记哪个）")
        if problem := common.drt_problem(info.word, common.BACKEND, options):
            by_item["drt"].append(problem)
        report.waive(common.drt_waiver(info.word, common.BACKEND, options))
    if info.dram_mb is not None:
        chips = info.chips or 0
        each = (
            f"每芯粒 {info.dram_mb // chips} MB（整板 ÷ 芯粒数，推算，不是读数）"
            if chips
            else "每芯粒容量算不了"
        )
        report.lines.append(f"  整板 DRAM {info.dram_mb} MB；{each}")
        if info.dram_mb != expect.dram_mb:
            why = f"整板 DRAM 是 {info.dram_mb} MB，要 {expect.dram_mb} MB（--expect-dram-mb）"
            by_item["dram"].append(block("env_blocked", why))
    queue: list[common.Problem] | None = None
    if expect.log is not None:
        alerts, dropped, why_not = log_alerts(expect.log)
        if why_not:
            queue = [broken(why_not)]
        else:
            queue = [
                block("hardware_lifecycle_failure", f"端队列告警：{line}（设备要复位，保现场）")
                for line in alerts
                if ALERT_256 in line
            ]
            shown = f"丢弃 {dropped} 条" if dropped is not None else "条数读不出"
            report.lines.append(
                f"  open 时的端队列告警 {len(alerts)} 条（C5：{shown}）"
                + "".join(f"\n    {a}" for a in alerts)
            )
    for item, problems in by_item.items():
        if item == "queue":
            continue
        report.add(item, problems)
    report.add("queue", queue)
    word = info.word_text or "读不到"
    report.summary = (
        f"status={info.status} chip_num={info.chips} product={info.product} DRAM={info.dram_mb}MB drt={word}"
    )
    return report.finish()


def build_parser() -> argparse.ArgumentParser:
    parser = common._Parser(
        prog="judge_eager_info.py",
        allow_abbrev=False,
        description="步骤 ① 的小判卷：读 probe info 的原样 stdout。"
        "退出码 0 PASS / 1 FAIL / 2 BLOCKED，末行是判定行。",
    )
    parser.add_argument("stdout", nargs="?", metavar="stdout 文件", help="probe info 的原样 stdout（只读）")
    parser.add_argument("--require", metavar="项名,项名,…", help=f"必过清单（必给）：{' '.join(ITEMS)}")
    parser.add_argument("--log", help="同一次运行的 stderr 文件（`queue` 项要它）")
    parser.add_argument("--expect-chips", type=int, default=DEFAULT_CHIPS, help="芯粒数，缺省 2")
    parser.add_argument(
        "--expect-dram-mb", type=int, default=DEFAULT_DRAM_MB, help="整板 DRAM（MB），缺省 65536"
    )
    parser.add_argument(
        "--allow-unknown-drt", action="store_true", help="放行不在已知集里的版本字；要先报负责人"
    )
    return parser


def run(argv: Sequence[str] | None) -> common.Outcome:
    args = build_parser().parse_args(argv)
    if args.stdout is None:
        raise common.UsageError("要给 probe info 的 stdout 文件")
    gate = common.Gate("info", ITEMS, lambda g, p, o: judge_info(g, p, o, expect))
    require = common.parse_require(args.require, gate)
    missing = [item for item in ITEMS if item not in require]
    if missing:
        raise common.UsageError(f"必过清单没把每一项都列上：缺 {' '.join(missing)}（漏列的项不判就等于没测）")
    expect = Expect(args.expect_chips, args.expect_dram_mb, Path(args.log) if args.log else None)
    options = common.Options(require, False, args.allow_unknown_drt)
    return gate.run(Path(args.stdout), options)


def main(argv: Sequence[str] | None = None) -> int:
    """入口。任何没想到的异常按 2 退出并写 script_error（Python 默认的 1 会被误读成 FAIL）。"""
    common.configure_streams()
    if old := common.python_problem(common.running_python()):
        print(f"判卷脚本不能在这个解释器上跑：{old}", file=sys.stderr, flush=True)
        return common.emit(common.Outcome(2, "env_blocked", old))
    try:
        outcome = run(argv)
    except SystemExit as asked:  # --help
        return asked.code if isinstance(asked.code, int) else 2
    except common.UsageError as error:
        usage = "用法：judge_eager_info.py <stdout 文件> --require 项名,项名,… [--log <stderr 文件>]"
        outcome = common.Outcome(2, "precondition", f"用法错误：{error}", (usage,))
    except KeyboardInterrupt:
        outcome = common.Outcome(2, "script_error", "被中断（KeyboardInterrupt）")
    except Exception as bad:  # noqa: BLE001 - 脚本自己的毛病要按 2 退出
        traceback.print_exc()
        outcome = common.Outcome(2, "script_error", f"{type(bad).__name__}: {bad}")
    return common.emit(outcome)


if __name__ == "__main__":
    sys.exit(main())
