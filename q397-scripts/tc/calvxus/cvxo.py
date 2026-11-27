#!/usr/bin/env python3
"""语料：CalVX 1.0 的测试程序（tests/data：规范源头）⇒ tests/cvx/*.cvx + tests/cvxo/*.cvxo（`make cvxo` 调用）。

一段程序（`// -----` 隔开）成为 tests/cvx/<文件>[-<段>].cvx 与 tests/cvxo/<同名>.cvxo，当且仅当：
  1. cvx asm 原程序 ⇒ .cvx（proto 收原程序）
  2. cvx as .cvx ⇒ .cvxo；cvx dis .cvxo == .cvx（逐字节）
  3. cvx mlir .cvxo ⇒ 回来的程序，再 cvx asm == .cvx       ⇒ 二进制没丢东西
任何一段不过 ⇒ 不写它、报出来、退出码 1。（与 MLIR 逐项相等的往返在 cargo test。）

    python3 cvxo.py
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "tests" / "data"
CVX = ROOT / "tests" / "cvx"
CVXO = ROOT / "tests" / "cvxo"


class Bench:
    def __init__(self, calvx: str, work: Path) -> None:
        self.calvx, self.work = calvx, work

    def run(self, *argv: str) -> str:
        done = subprocess.run(argv, capture_output=True, text=True, check=False)
        if done.returncode != 0:
            raise RuntimeError(f"{' '.join(argv)}\n{done.stderr.strip()}")
        return done.stdout

    def case(self, name: str, text: str) -> tuple[str, bytes]:
        """一段程序 ⇒（.cvx 文本, .cvxo 字节）。"""
        src = self.work / f"{name}.mlir"
        src.write_text(text, encoding="utf-8")
        cvx = self.work / f"{name}.cvx"
        cvx.write_text(self.run(self.calvx, "asm", str(src)), encoding="utf-8")
        cvxo = self.work / f"{name}.cvxo"
        self.run(self.calvx, "as", str(cvx), "-o", str(cvxo))
        if self.run(self.calvx, "dis", str(cvxo)) != cvx.read_text(encoding="utf-8"):
            raise RuntimeError("cvx dis 出的 .cvx 与 cvx asm 出的不同")
        back = self.work / f"{name}.back.mlir"
        back.write_text(self.run(self.calvx, "mlir", str(cvxo)), encoding="utf-8")
        if self.run(self.calvx, "asm", str(back)) != cvx.read_text(encoding="utf-8"):
            raise RuntimeError("经 .cvxo 回来的程序与原程序不同")
        return cvx.read_text(encoding="utf-8"), cvxo.read_bytes()


def cases(path: Path) -> list[tuple[str, str]]:
    parts = path.read_text(encoding="utf-8").split("// -----")
    live = [
        p
        for p in parts
        if "expected-error" not in p and any(line.strip() and not line.lstrip().startswith("//") for line in p.splitlines())
    ]
    return [(path.stem if len(live) == 1 else f"{path.stem}-{n}", p) for n, p in enumerate(live)]


def main() -> int:
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--calvx", default=str(ROOT / "target" / "debug" / "cvx"), help="本仓库的 cvx 命令行")
    opts = args.parse_args()
    CVX.mkdir(parents=True, exist_ok=True)
    CVXO.mkdir(parents=True, exist_ok=True)
    failed = []
    with tempfile.TemporaryDirectory() as work:
        bench = Bench(opts.calvx, Path(work))
        for path in sorted(DATA.glob("*.mlir")):
            for name, text in cases(path):
                try:
                    text, binary = bench.case(name, text)
                    (CVX / f"{name}.cvx").write_text(text, encoding="utf-8")
                    (CVXO / f"{name}.cvxo").write_bytes(binary)
                    print(f"ok    {name}")
                except RuntimeError as e:
                    failed.append(name)
                    print(f"FAIL  {name}\n{e}\n", file=sys.stderr)
    print(f"{len(failed)} 段没过" if failed else "全部通过", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
