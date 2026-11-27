#!/usr/bin/env python3
"""cvxo-ks1 的行为核对：从 git 编出来的 cvxo（新编）、一直在用的 cvxo-ks1（现用），对同样几次调用逐字节一致，并与参照一致。

16 芯粒线的正确性基准是 cvxo-ks1（cvxo-emulator 023fd8f 加 KS1 加法器补丁）；ref/cvxo-ks1/ 是它的源。这里证明「从 git 编出的二进制」
与「一直在用的那个」算出同样的位。7 次调用，参照有三种：

  记录    ×5  DS4.1 REAL6 记录（real6-board4-cvxo）里的调用：cvxo run <0.3.x 文本>，输入取 in*.bin，权重按 call.json 的地址从 weights.bin 切一段，
              输出缓冲先铺 0，读回与 out*.bin 逐字节比（跑法照 op-perf-data 的 sample_check.py）。这份记录 11-02 在 cvxo-ks1 上重造（原件丢了），
              它自己就是 cvxo-ks1 的输出，原树（没打补丁）的 cvxo 在这 5 次调用上同样与它逐字节相同，所以只能判「没跑偏」，看不见补丁。
  板上包  ×1  16 芯粒卡 10-30 的 r4 包（ds41-board-r4）里的 sample_ks1_129280_t0_7.0，补丁的起因：probs[2025] 的板上读回与 IEEE 差 5 个最低位。
              参照是真板上读回（out-<地址>.bin），输出缓冲先铺 0xff（照 replay_w3.py）。VU 加法器那一半没打或改坏，这一例判红。
  合成    ×1  REAL6 的 linear_ks1_1x5120x512 喂合成输入：x[0] = 2、w[j][0] = 1，其余是 2^-12 量级的小量，TU 的累加器整条串都在 [2, 4)，
              每加一块都过一次 2^-30 的舍入。参照是现用 cvxo-ks1 在 2026-11-05 算出的输出的 sha256，钉在 SYNTH_GOLDEN；不是板上读回。
              所有已落盘的板上数据里没有一例看得见补丁的 TU 那一半（aligned.rs），它没打或改坏，只有这一例判红。

  python3 -I ref/cvxo-ks1.check.py [--new <cvxo>] [--old <cvxo>] [--jobs N]

  --new   缺省 ref/cvxo-ks1/target/release/cvxo（先 cargo +1.99.1 build -j 4 --release --offline --locked --manifest-path ref/cvxo-ks1/Cargo.toml）
  --old   缺省环境变量 CVXO，再缺省 ~/dev/dopamine-wt/ds41-records/bin/cvxo-ks1
  --jobs  同时跑几个 cvxo，缺省 4
  数据位置：环境变量 DS41_REAL6_RECORD（记录的 record 目录）、DS41_R4_PACK（r4 包）、DS41_R4_BOARD（r4 的板上读回），缺省都在 ~/dev/op-perf-data 下。

首行 `CVXOKS1: <n> 次调用：新编 = 现用 = 板上读回 <k>/<n> -> PASS|FAIL|UNVERIFIABLE`，退出码 0 / 1 / 2。首行的「板上读回」是三种参照的统称，各例真是哪一种看下面各行。
缺二进制、缺数据、kernel 文本与钉住的 sha256 不符，都判 2，不算过。只用标准库。
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from array import array
from dataclasses import dataclass
from pathlib import Path

HOME = Path.home()
HERE = Path(__file__).resolve().parent
PERF = HOME / "dev/op-perf-data/ds41-board-20261029"
DEFAULT_NEW = HERE / "cvxo-ks1/target/release/cvxo"
DEFAULT_OLD = Path(os.environ.get("CVXO") or HOME / "dev/dopamine-wt/ds41-records/bin/cvxo-ks1")
RECORD = Path(os.environ.get("DS41_REAL6_RECORD") or PERF / "records/real6-board4-cvxo/record")
PACK = Path(os.environ.get("DS41_R4_PACK") or PERF / "ds41-16chip-20261030/ds41-board-r4")
BOARD = Path(os.environ.get("DS41_R4_BOARD") or PERF / "c16-1030/readbacks/ds41-board-r4")
EXIT = {"PASS": 0, "FAIL": 1, "UNVERIFIABLE": 2}
TIMEOUT_S = 1800
SYNTH_SEED, SYNTH_EXP = 20261105, 115
SYNTH_GOLDEN = "3cb36c9126050b4924352b901505a418303569b7fbabbe3f8c5db298818b484f"
REFERENCE = {"record": "记录", "pack": "板上读回", "synth": "钉住的输出"}


@dataclass(frozen=True)
class Case:
    """一次调用。source：record（ref 是调用序号）、pack（ref 是包里的用例名）、synth（ref 是合成输入的名字）。
    kernel 是 0.3.x 文本 sha256 的前 16 位，钉住「是哪个 kernel」。"""
    source: str
    ref: str
    name: str
    kernel: str
    why: str


CASES = (
    Case("record", "1417", "expert_fp8_ks1_5120x2304", "acfa16092f895c25", "FP8 专家"),
    Case("record", "462", "moe_combine_ks1_5120_r6", "5226d4d0f0034e5e", "VU f32 加，rnu"),
    Case("record", "210", "hc_mixes_ks1_4x5120", "136f18970def5e64", "TU aligned16 加 VU 加，f32 输出"),
    Case("record", "454", "gate_ks1_5120_e16k6", "aa4861b4cf831954", "TU 打分加 top-k，f32 与 i32 输出"),
    Case("record", "1421", "rmsnorm_tu_ks1_5120", "4331def9f249a993", "TU 平方和加 rsqrt 表"),
    Case("pack", "sample_ks1_129280_t0_7.0", "sample_ks1_129280_t0_7", "10292a43351eba16", "VU 加法器的起因，probs[2025] 板上与 IEEE 差 5 个最低位"),
    Case("synth", "tu_chain", "linear_ks1_1x5120x512", "cebfca4462524098", "TU 块累加的 2^-30 舍入，累加器在 [2, 4)"),
)


@dataclass(frozen=True)
class Job:
    """一次 cvxo 调用的全部输入。buffers 是要读回的缓冲（下标 → 字节数）；expected 是参照：字节，或 sha256 的十六进制串（下标 → 其一）。"""
    kernel: Path
    scalars: dict[int, str]
    files: dict[int, Path]
    buffers: dict[int, int]
    fill: int
    expected: dict[int, bytes | str]


@dataclass(frozen=True)
class Run:
    seconds: float
    error: str
    outputs: dict[int, bytes]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def label(case: Case) -> str:
    if case.source == "record":
        return f"{int(case.ref):07d} {case.name}"
    return f"ds41-board-r4/{case.ref}" if case.source == "pack" else f"合成 {case.name}"


def record_kernel(prefix: str) -> Path:
    """记录里 sha256 以 prefix 开头的 kernel 文本；找不到就返回按 prefix 拼的路径（problems() 会报缺）。"""
    return next(iter(sorted((RECORD / "kernels").glob(f"{prefix}*.calvx.mlir"))), RECORD / "kernels" / f"{prefix}.calvx.mlir")


def record_job(case: Case, tmp: Path) -> Job:
    """照 sample_check.py 的 cvxo()：scalar 直传，input 用记录的文件，weight 从 weights.bin 切，其余（output、scratch）铺 0 的缓冲。"""
    d = RECORD / "calls" / f"{int(case.ref):07d}"
    call = json.loads((d / "call.json").read_text())
    plan = json.loads((RECORD / "plan.json").read_text())
    tmp.mkdir(parents=True, exist_ok=True)
    scalars, files, buffers, expected = {}, {}, {}, {}
    for a in call["args"]:
        i = a["index"]
        if a["kind"] == "scalar":
            scalars[i] = f"{a['type']}:{a['value']}"
        elif a["kind"] == "input":
            files[i] = d / a["file"]
        elif a["kind"] == "weight":
            files[i] = tmp / f"w{i}.bin"
            with open(RECORD / plan["image"], "rb") as f:
                f.seek(a["addr"] - plan["base"])
                files[i].write_bytes(f.read(a["bytes"]))
        else:
            buffers[i] = a["bytes"]
            if a["kind"] == "output":
                expected[i] = (d / a["file"]).read_bytes()
    return Job(RECORD / "kernels" / f"{call['kernel']}.calvx.mlir", scalars, files, buffers, 0x00, expected)


def pack_entry(case: Case) -> dict:
    return next(c for c in json.loads((PACK / "plan.json").read_text())["cases"] if c["case"] == case.ref)


def pack_job(case: Case) -> Job:
    """照 replay_w3.py：输出缓冲铺 0xff；参照是板上读回 out-<地址>.bin。"""
    d = PACK / case.ref
    scalars, files, buffers, expected = {}, {}, {}, {}
    for a in pack_entry(case)["args"]:
        i = a["index"]
        if a["kind"] == "scalar":
            scalars[i] = f"{a['type']}:{a['value']}"
        elif a["kind"] == "input":
            files[i] = d / a["file"]
        else:
            buffers[i] = a["bytes"]
            expected[i] = (BOARD / case.ref / f"out-{a['addr']:x}.bin").read_bytes()
    return Job(d / "kernel.calvx.mlir", scalars, files, buffers, 0xFF, expected)


def splitmix64(seed: int, n: int) -> list[int]:
    """n 个 64 位伪随机数。纯整数运算，不依赖 Python 版本的 random 实现，合成输入在哪台机器上都是同一份字节。"""
    mask, state, out = (1 << 64) - 1, seed & ((1 << 64) - 1), []
    for _ in range(n):
        state = (state + 0x9E3779B97F4A7C15) & mask
        z = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        out.append(z ^ (z >> 31))
    return out


def small_bf16(draws: list[int]) -> bytes:
    """每个 64 位数拆成 4 个 bf16：随机符号、指数 SYNTH_EXP ± 1（偏置后）、随机 7 位尾数（量级 2^-12，两数之积 2^-24 上下）。"""
    words = array("H", (((lane >> 15) << 15) | ((SYNTH_EXP - 1 + (lane >> 13 & 3) % 3) << 7) | (lane & 0x7F)
                        for d in draws for lane in (d & 0xFFFF, d >> 16 & 0xFFFF, d >> 32 & 0xFFFF, d >> 48)))
    if sys.byteorder == "big":
        words.byteswap()
    return words.tobytes()


def synth_job(case: Case, tmp: Path) -> Job:
    """linear_ks1_1x5120x512：x[1, 5120]、w[512, 5120]（bf16）、y[1, 512]（f32）。x[0] = 2、每行 w[j][0] = 1，第一块就把累加器放到 2。"""
    k, n = 5120, 512
    tmp.mkdir(parents=True, exist_ok=True)
    draws = splitmix64(SYNTH_SEED, (k + n * k) // 4)
    x, w = bytearray(small_bf16(draws[: k // 4])), bytearray(small_bf16(draws[k // 4:]))
    x[0:2] = (0x4000).to_bytes(2, "little")
    for j in range(n):
        w[2 * j * k: 2 * j * k + 2] = (0x3F80).to_bytes(2, "little")
    (tmp / "x.bin").write_bytes(bytes(x))
    (tmp / "w.bin").write_bytes(bytes(w))
    return Job(record_kernel(case.kernel), {}, {0: tmp / "x.bin", 1: tmp / "w.bin"}, {2: 4 * n}, 0x00, {2: SYNTH_GOLDEN})


def make_job(case: Case, tmp: Path) -> Job:
    return {"record": lambda: record_job(case, tmp), "pack": lambda: pack_job(case), "synth": lambda: synth_job(case, tmp)}[case.source]()


def run_job(binary: Path, job: Job, tmp: Path) -> Run:
    tmp.mkdir(parents=True, exist_ok=True)
    argv = [str(binary), "run", str(job.kernel)]
    argv += [x for i, v in job.scalars.items() for x in ("--arg", f"{i}={v}")]
    argv += [x for i, p in job.files.items() for x in ("--arg", f"{i}={p}")]
    outs = {i: tmp / f"out{i}.bin" for i in job.buffers}
    for i, n in job.buffers.items():
        (tmp / f"buf{i}.bin").write_bytes(bytes([job.fill]) * n)
        argv += ["--arg", f"{i}={tmp / f'buf{i}.bin'}", "--out", f"{i}={outs[i]}"]
    t0 = time.time()
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=TIMEOUT_S, check=False)
    except subprocess.TimeoutExpired:
        return Run(round(time.time() - t0, 1), f"超过 {TIMEOUT_S} s", {})
    seconds = round(time.time() - t0, 1)
    if r.returncode:
        return Run(seconds, f"退出码 {r.returncode}：{(r.stderr or r.stdout).strip()[-200:]}", {})
    return Run(seconds, "", {i: p.read_bytes() for i, p in outs.items()})


def differs(got: bytes, want: bytes | str) -> str:
    if isinstance(want, str):
        have = hashlib.sha256(got).hexdigest()
        return "" if have == want else f"sha256 {have[:12]}… ≠ 钉住的 {want[:12]}…"
    if got == want:
        return ""
    if len(got) != len(want):
        return f"长度 {len(got)} ≠ {len(want)}"
    at = [k for k, (a, b) in enumerate(zip(got, want)) if a != b]
    return f"{len(at)} 字节不同（第 {at[:4]} 字节起）"


def compare(got: dict[int, bytes], want: dict[int, bytes | str]) -> str:
    """want 里每个缓冲在 got 里是否一致；返回差异描述，空串 = 全一致。got 多出来的缓冲（scratch）不看。"""
    diffs = [(i, "缺这个缓冲" if i not in got else differs(got[i], want[i])) for i in sorted(want)]
    return "；".join(f"out{i} {d}" for i, d in diffs if d)


def problems(case: Case) -> list[str]:
    """这一例的数据在不在、是不是钉住的那个 kernel（文本 sha256 的前 16 位对得上，记录与包里登记的名字对得上）。"""
    full = ""
    if case.source == "pack":
        text, name = PACK / case.ref / "kernel.calvx.mlir", pack_entry(case)["kernel"]
        if not text.is_file() or not (BOARD / case.ref).is_dir():
            return [f"r4 包的 {case.ref}（{text}）或它的板上读回（{BOARD / case.ref}）"]
    else:
        text, name = record_kernel(case.kernel), case.name
        if case.source == "record":
            f = RECORD / "calls" / f"{int(case.ref):07d}" / "call.json"
            if not f.is_file() or not (RECORD / "plan.json").is_file():
                return [f"记录里第 {case.ref} 次调用（{f}）"]
            call = json.loads(f.read_text())
            name, full = call["name"], call["kernel"]
            if not (RECORD / json.loads((RECORD / "plan.json").read_text())["image"]).is_file():
                return [f"记录的权重映像 {RECORD / 'weights.bin'}"]
    if not text.is_file():
        return [f"kernel 文本 {text}"]
    sha = sha256(text)
    if name != case.name or not sha.startswith(case.kernel) or (full and full != sha):
        return [f"{label(case)} 应是 {case.name}（{case.kernel}…），数据里是 {name}（{(full or sha)[:16]}…，文本 sha256 {sha[:16]}…）"]
    return []


def missing_inputs(new: Path, old: Path, cases: tuple[Case, ...]) -> list[str]:
    miss = [f"{what} {p}" for what, p in (("新编的 cvxo", new), ("现用的 cvxo-ks1", old)) if not p.is_file()]
    if not cases:
        miss.append("要核的调用清单（CASES 是空的）")
    for c in cases:
        try:
            miss += problems(c)
        except (OSError, KeyError, StopIteration, ValueError) as e:
            miss.append(f"{label(c)} 的数据读不了（{type(e).__name__}：{e}）")
    return miss


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--new", type=Path, default=DEFAULT_NEW)
    ap.add_argument("--old", type=Path, default=DEFAULT_OLD)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()

    miss = missing_inputs(args.new, args.old, CASES)
    if miss:
        print(f"CVXOKS1: 未核，缺 {'；'.join(miss)} -> UNVERIFIABLE")
        return EXIT["UNVERIFIABLE"]

    with tempfile.TemporaryDirectory(prefix="cvxoks1-") as t, concurrent.futures.ThreadPoolExecutor(args.jobs) as ex:
        tmp = Path(t)
        jobs = {c: make_job(c, tmp / "in" / str(k)) for k, c in enumerate(CASES)}
        futs = {(which, c): ex.submit(run_job, binary, jobs[c], tmp / which / str(k))
                for k, c in enumerate(CASES) for which, binary in (("new", args.new), ("old", args.old))}
        runs = {key: f.result() for key, f in futs.items()}

    rows: list[str] = []
    good = 0
    for c in CASES:
        new, old, want = runs["new", c], runs["old", c], jobs[c].expected
        ref = REFERENCE[c.source]
        errors = [f"{who}跑不完：{r.error}" for who, r in (("新编", new), ("现用", old)) if r.error]
        diffs = errors or [f"{who}：{d}" for who, d in (
            (f"新编对{ref}", compare(new.outputs, want)), (f"现用对{ref}", compare(old.outputs, want)), ("新编对现用", compare(new.outputs, old.outputs))) if d]
        good += not diffs
        head = f"  {label(c)}（{c.why}）"
        rows.append(f"{head}：新编 = 现用 = {ref} ✓（新编 {new.seconds} s，现用 {old.seconds} s）" if not diffs else f"{head}：✗ {'；'.join(diffs)}")
    result = "PASS" if good == len(CASES) else "FAIL"
    new_sha, old_sha = sha256(args.new), sha256(args.old)
    print(f"CVXOKS1: {len(CASES)} 次调用：新编 = 现用 = 板上读回 {good}/{len(CASES)} -> {result}")
    print(f"  新编 {args.new} sha256 {new_sha[:16]}…；现用 {args.old} sha256 {old_sha[:16]}…{'（二进制逐字节相同）' if new_sha == old_sha else ''}")
    print(f"  参照：记录 = {RECORD}（11-02 在 cvxo-ks1 上重造，不是独立的板上读回）；板上读回 = {BOARD}；钉住的输出 = 脚本里的 SYNTH_GOLDEN（现用 cvxo-ks1 算的）")
    print("\n".join(rows))
    return EXIT[result]


if __name__ == "__main__":
    sys.exit(main())
