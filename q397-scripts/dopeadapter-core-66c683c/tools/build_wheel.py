#!/usr/bin/env python3
"""打部署用的轮子：编进二进制里的本机路径换成中性前缀。

用法::

    python3 tools/build_wheel.py --out <目录> [-- <maturin build 的别的参数>]
    python3 tools/build_wheel.py --print-rustflags

编译器把源码路径写进二进制（panic 的位置）：工作区各 crate 在仓根下，依赖在 CARGO_HOME 下，
构建机上的绝对路径（`/Users/<人>/…`、`/home/<人>/…`）就跟着轮子一起发出去了。
`trim-paths` 在钉的工具链上还是 nightly 的特性，只能用 `--remap-path-prefix`，
把 CARGO_HOME 换成 `/cargo`、仓根换成 `/build`。

**只在出部署轮子的这条构建上加**：它改 RUSTFLAGS，cargo 的缓存键跟着变，加在日常的开发构建
（`make ext`、`make check`、`cargo test`）上会让缓存全失效。所以这里用自己的 target 目录
（仓根下的 `target/wheel`，调用方给了 `CARGO_TARGET_DIR` 就用它），开发构建一个字不动。

缺省编的是正式轮子（不带 `test-hooks`）；要带钩子的开发轮子，在 `--` 后面照常给 maturin 的参数
（`-- --features test-hooks`）。`--locked` 与 `--release` 这里总是给；离线、指定解释器之类的别的参数也在
`--` 后面给。`--print-rustflags` 只打印那串标志，给自己驱动 maturin 的脚本用
（`RUSTFLAGS="$(python3 tools/build_wheel.py --print-rustflags)" maturin build …`；
那样的脚本要自己顾 target 目录）。
最后一行（stdout）是编出来的轮子的路径。

只用标准库；maturin 取 venv 里的、没有就找 PATH，都没有直接失败。
"""

from __future__ import annotations

import argparse
import os
import pathlib
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence

ROOT = pathlib.Path(__file__).resolve().parents[1]
#: 中性前缀：不带任何人的路径。
CARGO_PREFIX, ROOT_PREFIX = "/cargo", "/build"


def remap_flags(root: pathlib.Path, cargo_home: pathlib.Path) -> list[str]:
    """把 CARGO_HOME 与仓根换成中性前缀的两条 rustc 标志。

    rustc 里同一条路径有几条映射都对得上时后面的优先，所以更具体（更长）的前缀放在后面：仓放在 CARGO_HOME 底下
    （或反过来）时也是各归各的。
    """
    pairs = sorted(((cargo_home, CARGO_PREFIX), (root, ROOT_PREFIX)), key=lambda pair: len(str(pair[0])))
    return [f"--remap-path-prefix={source}={target}" for source, target in pairs]


def cargo_home_of(environ: Mapping[str, str]) -> pathlib.Path:
    return pathlib.Path(environ.get("CARGO_HOME") or pathlib.Path.home() / ".cargo")


def build_env(root: pathlib.Path, environ: Mapping[str, str]) -> dict[str, str]:
    """构建用的环境变量：已有的 RUSTFLAGS 后面加两条映射；没指定 CARGO_TARGET_DIR 就用 `target/wheel`。"""
    env = dict(environ)
    flags = remap_flags(root, cargo_home_of(environ))
    env["RUSTFLAGS"] = " ".join([*([environ["RUSTFLAGS"]] if environ.get("RUSTFLAGS") else []), *flags])
    env.setdefault("CARGO_TARGET_DIR", str(root / "target" / "wheel"))
    return env


def find_maturin() -> str | None:
    beside = pathlib.Path(sys.executable).parent / "maturin"
    return str(beside) if beside.is_file() else shutil.which("maturin")


def main(argv: Sequence[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    rest: list[str] = []
    if "--" in args_list:
        at = args_list.index("--")
        args_list, rest = args_list[:at], args_list[at + 1 :]
    parser = argparse.ArgumentParser(
        prog="build_wheel.py", description="打部署用的轮子（本机路径换成中性前缀）。"
    )
    parser.add_argument("--out", help="轮子放到哪个目录")
    parser.add_argument("--print-rustflags", action="store_true", help="只打印那串 RUSTFLAGS 的标志")
    args = parser.parse_args(args_list)
    root = ROOT.resolve()
    if args.print_rustflags:
        print(" ".join(remap_flags(root, cargo_home_of(os.environ))))
        return 0
    if not args.out:
        parser.error("要给 --out（轮子放到哪个目录），或只要 --print-rustflags")
    maturin = find_maturin()
    if maturin is None:
        print("找不到 maturin：先 make venv（它装 dev 依赖，含钉住版本的 maturin）", file=sys.stderr)
        return 2
    out = pathlib.Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    before = set(out.glob("*.whl"))
    built = subprocess.run(
        [maturin, "build", "--release", "--locked", "-o", str(out), *rest],
        cwd=root,
        env=build_env(root, os.environ),
        check=False,
    )
    if built.returncode != 0:
        return built.returncode
    new = sorted(set(out.glob("*.whl")) - before) or sorted(out.glob("*.whl"))
    if len(new) != 1:
        print(f"{out} 里该恰好多出一份轮子，实际：{[p.name for p in new]}", file=sys.stderr)
        return 1
    print(new[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
