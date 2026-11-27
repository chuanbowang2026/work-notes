#!/usr/bin/env python3
"""带数据依赖的图重放的判卷：读 `m19_graph_chain.py` 的证据，逐个发射对主机参照、每遍重放对逐个发射，逐位比。

只用标准库，`python3 -I` 下跑；要与同目录的 judge_eager_common.py、drt_words.py 一起带走。判定行与退出码同
其他判卷（末行是判定行；0 PASS、1 FAIL、2 BLOCKED；没想到的异常按 2 写 script_error）。

用法：

    python3 -I tools/judge_graph_chain.py <证据目录> --expect-window 1|2 [--allow-fake]

判什么（任何一项不过就停在那一项）：

- 证据头 `meta.txt` 读得通；`backend` 是 dort（fake 要 `--allow-fake`，类写 dry_run，不是板上的结果）；
  `status` 是 Success；设备层报的 `replay_window` 等于 `--expect-window`（不等是 BLOCKED precondition：
  这份证据不是要判的那个窗口）；
- 每条链的计划（`<链>.plan.txt`）、初始内容（`.inputs.bin`）、逐个发射之后的全部缓冲（`.eager.bin`）、
  每一遍重放之后的全部缓冲（`.replay<遍>.bin`）都在、长度对得上计划，`outcome` 是 ok（缺了、短了、
  没跑完是 BLOCKED evidence_incomplete）；
- **主机参照**：从初始内容按计划逐条做 bf16 加（f32 相加、舍入到最近偶数），得出每块缓冲的终值；逐个
  发射的结果不等于它是 FAIL numeric_mismatch（逐个发射本身就不对，重放的比较不作数）；
- **重放**：每一遍的全部缓冲逐位等于逐个发射的；不等是 FAIL numeric_mismatch，点名链、第几遍、哪块缓冲、
  第一个不同的元素，并说那个值像什么（还是预填的哨兵：这一条没写到那里；等于按计划某一条做完时那块缓冲
  的值：读到了旧值；别的）；
- 重放的回报：条目数与作业数等于计划里的作业数（每个作业一条），不等是 FAIL behavior_mismatch。
"""

from __future__ import annotations

import argparse
import sys
import traceback
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge_eager_common as common  # noqa: E402

PROG = "judge_graph_chain.py"
SENTINEL = 0x5A5A  # 驱动给输出预填的 bf16 位型
PER_JOB = 1024  # 一个作业管的元素数（每个 program 512 个、一个作业两个 program）


class EvidenceProblem(Exception):
    """证据缺、没写全、前后对不上：BLOCKED evidence_incomplete。"""


@dataclass(frozen=True)
class Step:
    in0: tuple[str, int]
    in1: tuple[str, int]
    out: tuple[str, int]
    n: int
    jobs: int


@dataclass(frozen=True)
class CopyStep:
    """计划里的一次拷贝（`copy` 行）：从 src 拷 n 个元素到 dst；不是作业。"""

    dst: tuple[str, int]
    src: tuple[str, int]
    n: int
    jobs = 0


@dataclass(frozen=True)
class Plan:
    """一条链的计划：缓冲（名字、元素个数、输入还是输出，按落盘的次序）与按次序的发射。"""

    name: str
    buffers: tuple[tuple[str, int, str], ...]
    steps: tuple[Step | CopyStep, ...]

    @property
    def total_bytes(self) -> int:
        return sum(2 * count for _, count, _ in self.buffers)

    @property
    def jobs(self) -> int:
        return sum(step.jobs for step in self.steps)

    @property
    def copies(self) -> int:
        return sum(isinstance(step, CopyStep) for step in self.steps)


def _place(text: str, what: str) -> tuple[str, int]:
    name, plus, offset = text.partition("+")
    if not plus or not name or not offset.isdigit():
        raise EvidenceProblem(f"计划里 {what} 写成了 {text!r}，要「缓冲名+元素下标」")
    return name, int(offset)


def read_plan(path: Path) -> Plan:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise EvidenceProblem(f"没有 {path.name}") from None
    except (OSError, ValueError) as error:
        raise EvidenceProblem(f"读不了 {path.name}：{error}") from None
    name, buffers = "", []
    steps: list[Step | CopyStep] = []
    for line_no, line in enumerate(text.splitlines(), 1):
        words = line.split()
        if not words:
            continue
        try:
            if words[0] == "chain" and len(words) == 2:
                name = words[1]
            elif words[0] == "buffer" and len(words) in (4, 5) and words[3] in ("input", "output"):
                if len(words) == 5 and not (words[4].startswith("chip=") and words[4][5:].isdigit()):
                    raise ValueError("第五项要是 chip=<芯粒号>")
                buffers.append((words[1], int(words[2]), words[3]))
            elif words[0] == "copy" and len(words) == 5:
                fields = dict(word.split("=", 1) for word in words[2:])
                steps.append(
                    CopyStep(_place(fields["dst"], "dst"), _place(fields["src"], "src"), int(fields["n"]))
                )
            elif words[0] == "launch" and len(words) == 7:
                fields = dict(word.split("=", 1) for word in words[2:])
                steps.append(
                    Step(
                        _place(fields["in0"], "in0"),
                        _place(fields["in1"], "in1"),
                        _place(fields["out"], "out"),
                        int(fields["n"]),
                        int(fields["jobs"]),
                    )
                )
            else:
                raise ValueError("认不出这一行")
        except (KeyError, ValueError) as error:
            raise EvidenceProblem(f"{path.name} 第 {line_no} 行读不通（{error}）：{line!r}") from None
    known = {buffer for buffer, _, _ in buffers}
    for k, step in enumerate(steps, 1):
        wheres = (step.dst, step.src) if isinstance(step, CopyStep) else (step.in0, step.in1, step.out)
        for where in wheres:
            if where[0] not in known:
                raise EvidenceProblem(f"{path.name} 第 {k} 条发射用到没登记的缓冲 {where[0]}")
    if not name or not buffers or not steps:
        raise EvidenceProblem(f"{path.name} 不全：要有 chain、buffer 与 launch 行")
    return Plan(name, tuple(buffers), tuple(steps))


def split(plan: Plan, data: bytes, label: str) -> dict[str, list[int]]:
    """按计划把全部缓冲的字节切开（bf16 位型）；长度对不上抛 EvidenceProblem。"""
    if len(data) != plan.total_bytes:
        raise EvidenceProblem(f"{label} 是 {len(data)} 字节，按计划要 {plan.total_bytes}")
    out, at = {}, 0
    for name, count, _ in plan.buffers:
        out[name] = common.unpack_words(data[at : at + 2 * count])
        at += 2 * count
    return out


def host_reference(plan: Plan, initial: dict[str, list[int]]) -> tuple[dict[str, list[int]], list[dict]]:
    """按计划逐条做 bf16 加；回终值，与每一条之后的各缓冲（给不同的值找来处用）。"""
    state = {name: list(words) for name, words in initial.items()}
    after: list[dict[str, list[int]]] = []
    for step in plan.steps:
        if isinstance(step, CopyStep):
            moved = state[step.src[0]][step.src[1] : step.src[1] + step.n]
            target = state[step.dst[0]]
            if len(moved) != step.n or step.dst[1] + step.n > len(target):
                raise EvidenceProblem(f"计划里有一次拷贝越过了缓冲的末尾（n={step.n}）")
            target[step.dst[1] : step.dst[1] + step.n] = moved
            after.append({name: list(words) for name, words in state.items()})
            continue
        left = state[step.in0[0]][step.in0[1] : step.in0[1] + step.n]
        right = state[step.in1[0]][step.in1[1] : step.in1[1] + step.n]
        if len(left) != step.n or len(right) != step.n:
            raise EvidenceProblem(f"计划里有一条读过了缓冲的末尾（n={step.n}）")
        total = common.bf16_add_words(left, right)
        target = state[step.out[0]]
        if step.out[1] + step.n > len(target):
            raise EvidenceProblem(f"计划里有一条写过了缓冲 {step.out[0]} 的末尾")
        target[step.out[1] : step.out[1] + step.n] = total
        after.append({name: list(words) for name, words in state.items()})
    return state, after


def _likeness(word: int, buffer: str, index: int, after: list[dict]) -> str:
    """一个不同的值像什么：还是哨兵、等于某一条之后那块缓冲在这个下标的值（读到了旧值）、别的。"""
    if word == SENTINEL:
        return "还是预填的哨兵（这一遍没写到这里）"
    for k, state in enumerate(after, 1):
        if state[buffer][index] == word:
            return f"等于按计划第 {k} 条做完时这块缓冲在这里的值（像是读到了旧值或写的次序乱了）"
    return "不是哨兵，也不是哪一条之后的中间值"


def judge(evidence: Path, expect_window: int, allow_fake: bool) -> common.Outcome:
    meta, problems = common.read_meta(evidence / "meta.txt")
    if problems:
        return common.Outcome(2, "evidence_incomplete", "；".join(problems))
    backend = meta.get("backend")
    if backend not in ("dort", "fake"):
        return common.Outcome(2, "evidence_incomplete", f"meta.txt 的 backend 是 {backend!r}")
    if backend == "fake" and not allow_fake:
        return common.Outcome(
            2, "precondition", "证据是假后端的（backend = fake）：不是板上的结果，要判它加 --allow-fake"
        )
    if meta.get("status") != "Success":
        return common.Outcome(
            2, "hardware_lifecycle_failure", f"开设备之后状态是 {meta.get('status')!r}，不是 Success"
        )
    if meta.get("replay_window") != str(expect_window):
        return common.Outcome(
            2,
            "precondition",
            f"证据里设备层报的图重放窗口是 {meta.get('replay_window')!r}，要判的是 {expect_window}："
            "不是这一关的证据",
        )
    try:
        replays = int(meta.get("replays", ""))
    except ValueError:
        return common.Outcome(
            2, "evidence_incomplete", f"meta.txt 的 replays 读不出：{meta.get('replays')!r}"
        )
    chains = meta.get("chains", "").split()
    if not chains or replays < 1:
        return common.Outcome(2, "evidence_incomplete", "meta.txt 没写链或重放遍数")
    lines: list[str] = [
        f"后端 {backend}，图重放窗口 {expect_window}，重放 {replays} 遍，链 {'、'.join(chains)}"
    ]
    try:
        for chain in chains:
            if meta.get(f"chain.{chain}.outcome") != "ok":
                raise EvidenceProblem(
                    f"链 {chain} 没跑完（outcome = {meta.get(f'chain.{chain}.outcome')!r}）"
                )
            plan = read_plan(evidence / f"{chain}.plan.txt")
            if plan.name != chain:
                raise EvidenceProblem(f"{chain}.plan.txt 里写的链是 {plan.name}")
            initial = split(plan, _read(evidence / f"{chain}.inputs.bin"), f"{chain}.inputs.bin")
            eager = split(plan, _read(evidence / f"{chain}.eager.bin"), f"{chain}.eager.bin")
            want, after = host_reference(plan, initial)
            for name, _, _ in plan.buffers:
                if eager[name] != want[name]:
                    why = common.first_diff(
                        f"链 {chain} 逐个发射之后的缓冲 {name}",
                        common.pack_words(eager[name]),
                        common.pack_words(want[name]),
                    )
                    return common.Outcome(
                        1,
                        "numeric_mismatch",
                        f"{why}：逐个发射与主机参照不同，重放的比较不作数",
                        tuple(lines),
                    )
            for r in range(1, replays + 1):
                got = split(plan, _read(evidence / f"{chain}.replay{r}.bin"), f"{chain}.replay{r}.bin")
                for name, _, _ in plan.buffers:
                    if got[name] == eager[name]:
                        continue
                    index = next(
                        i for i, (x, y) in enumerate(zip(got[name], eager[name], strict=True)) if x != y
                    )
                    count = sum(x != y for x, y in zip(got[name], eager[name], strict=True))
                    why = (
                        f"链 {chain} 第 {r} 遍重放之后缓冲 {name} 与逐个发射的不同：首个在下标 {index}"
                        f"（第 {index // PER_JOB} 个作业管的那一段），"
                        f"重放 0x{got[name][index]:04x}、逐个发射 "
                        f"0x{eager[name][index]:04x}，{_likeness(got[name][index], name, index, after)}；"
                        f"共 {count}/{len(got[name])} 个元素不同"
                    )
                    return common.Outcome(1, "numeric_mismatch", why, tuple(lines))
                entries, jobs = meta.get(f"replay.{chain}.{r}.entries"), meta.get(f"replay.{chain}.{r}.jobs")
                if entries != str(plan.jobs) or jobs != str(plan.jobs):
                    return common.Outcome(
                        1,
                        "behavior_mismatch",
                        f"链 {chain} 第 {r} 遍重放的回报是 {entries} 条、{jobs} 个作业，"
                        f"按计划要各 {plan.jobs}",
                        tuple(lines),
                    )
                copies = meta.get(f"replay.{chain}.{r}.copies")
                if plan.copies and copies != str(plan.copies):
                    return common.Outcome(
                        1,
                        "behavior_mismatch",
                        f"链 {chain} 第 {r} 遍重放的回报是 {copies} 次拷贝，按计划要 {plan.copies}",
                        tuple(lines),
                    )
            copied = f"（其中 {plan.copies} 次拷贝）" if plan.copies else ""
            lines.append(
                f"链 {chain}：{len(plan.steps)} 条{copied}、{plan.jobs} 个作业，逐个发射对主机参照逐位相同，"
                f"{replays} 遍重放都与逐个发射逐位相同"
            )
    except EvidenceProblem as problem:
        return common.Outcome(2, "evidence_incomplete", str(problem), tuple(lines))
    bounced = meta.get("core.d2d_host_bounce_bytes")
    if "handoff" in chains and bounced is not None and bounced != "0":
        return common.Outcome(
            1,
            "behavior_mismatch",
            f"交接链的拷贝有 {bounced} 字节经主机中转（要全走芯粒间直接搬）",
            tuple(lines),
        )
    if backend == "fake":
        return common.Outcome(0, "dry_run", "演练：假后端，不是板上的结果", tuple(lines))
    return common.Outcome(
        0, "ok", f"图重放窗口 {expect_window}：带依赖的{len(chains)}条链重放与逐个发射逐位相同", tuple(lines)
    )


def _read(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        raise EvidenceProblem(f"没有 {path.name}") from None
    except OSError as error:
        raise EvidenceProblem(f"读不了 {path.name}：{error}") from None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG, allow_abbrev=False, description="带依赖的图重放的判卷；末行是判定行。"
    )
    parser.add_argument("evidence", help="m19_graph_chain.py 写的证据目录（只读）")
    parser.add_argument(
        "--expect-window", type=int, required=True, help="这一关的图重放窗口（证据里设备层报的要等于它）"
    )
    parser.add_argument(
        "--allow-fake", action="store_true", help="收假后端的证据（类写 dry_run，不是板上的结果）"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    common.configure_streams()
    old = common.python_problem(common.running_python())
    if old:
        print(f"判卷脚本不能在这个解释器上跑：{old}", file=sys.stderr, flush=True)
        return common.emit(common.Outcome(2, "env_blocked", old))
    try:
        try:
            args = build_parser().parse_args(argv)
        except SystemExit as asked:  # --help：退出 0；用法错 argparse 退 2
            return asked.code if isinstance(asked.code, int) else 2
        outcome = judge(Path(args.evidence), args.expect_window, args.allow_fake)
    except KeyboardInterrupt:
        outcome = common.Outcome(2, "script_error", "被中断（KeyboardInterrupt）")
    except Exception as bad:  # noqa: BLE001 - 判卷自己的毛病按 2 退出，不能让默认的 1 被误读成 FAIL
        traceback.print_exc()
        outcome = common.Outcome(2, "script_error", f"{type(bad).__name__}: {bad}")
    return common.emit(outcome)


if __name__ == "__main__":
    sys.exit(main())
