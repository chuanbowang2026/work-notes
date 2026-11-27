"""探针测试共用的几样东西：造证据目录、跑判卷脚本、读判定行。不是测试文件，pytest 不收。

探针工具（tools/probe_*.py）互相按名字导入；判卷脚本在 `python3 -I` 下自己加这条路径（见 probe_judge.py），
测试里在导入时加同一条。三个工具模块也从这里转出（`from probe_support import probe_desc, …`），各测试文件
不必各自操心导入次序。
"""

from __future__ import annotations

import re
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
PROBES = ROOT / "tests" / "data" / "probes"
sys.path.insert(0, str(TOOLS))

import probe_desc  # noqa: E402
import probe_judge  # noqa: E402
import probe_refs  # noqa: E402

__all__ = [
    "ALL", "ALL_ARG", "NO_NUMERIC", "POOL_BASE", "POOL_BLOCK", "PROBES", "RIGHT", "ROOT", "UNJUDGED",
    "VERDICT", "WRONG", "addresses", "bf16", "cli", "flip", "judge", "probe_desc", "probe_judge",
    "probe_refs", "verdict", "write_evidence",
]  # fmt: skip

POOL_BASE = 0xC000_0000  # 设备层池的缺省基址（核心 default_for_board()）
POOL_BLOCK = 512  # 池块的粒度：起址 512 字节对齐、块长为 512 的倍数
ALL = ("backend", "evidence", "launches", "inputs", "sentinels", "outputs")
ALL_ARG = ",".join(ALL)
NO_NUMERIC = ("backend", "evidence", "launches", "inputs")
RIGHT, WRONG, UNJUDGED = probe_judge.RIGHT, probe_judge.WRONG, probe_judge.UNJUDGED
VERDICT = re.compile(r"# 判定：(PASS|FAIL|BLOCKED)（([A-Za-z0-9_+]+)(?: (.*))?），退出码 ([0-9]+)")


def judge(desc, ev, require=ALL, **options):
    return probe_judge.judge(desc, ev, probe_judge.Options(require=tuple(require), **options))


def flip(ev, name: str, at: int = 0) -> None:
    """证据里文件 name 的第 at 个字节翻一位（at 可以是负的，从末尾数）。"""
    data = bytearray(ev.files[name])
    data[at] ^= 1
    ev.files[name] = bytes(data)


def write_evidence(ev, directory: Path) -> Path:
    directory.mkdir(parents=True)
    (directory / "meta.txt").write_text("".join(f"{k} = {v}\n" for k, v in ev.meta.items()), encoding="utf-8")
    for name, data in ev.files.items():
        (directory / name).write_bytes(data)
    return directory


def cli(*args, cwd=None):
    command = [sys.executable, "-I", str(TOOLS / "probe_judge.py"), *map(str, args)]
    return subprocess.run(command, capture_output=True, text=True, cwd=cwd, check=False)


def verdict(result) -> tuple[str, str, int]:
    """末行必须是判定行，且行里的退出码就是进程的退出码。"""
    last = result.stdout.rstrip("\n").splitlines()[-1]
    match = VERDICT.fullmatch(last)
    assert match, f"末行不是判定行：{last!r}\nstderr：{result.stderr}"
    assert int(match[4]) == result.returncode
    return match[1], match[2], int(match[4])


def bf16(word: int) -> float:
    """独立于 probe_refs 的 bf16 → 浮点：核对参照时不用被核对的代码自己的解码。"""
    return struct.unpack("<f", struct.pack("<I", word << 16))[0]


def addresses(desc, base: int = POOL_BASE) -> dict[str, tuple[int, int]]:
    """空池里按 layout 次序 alloc 的 (起址, 块长)：块长取 512 的倍数，逐块往高地址推。"""
    placed, cursor = {}, base
    for buffer in desc.layout:
        length = (buffer.nbytes + POOL_BLOCK - 1) // POOL_BLOCK * POOL_BLOCK
        placed[buffer.name] = (cursor, length)
        cursor += length
    return placed
