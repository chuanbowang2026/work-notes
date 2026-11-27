#!/usr/bin/env python3
"""扩展（dopeadapter._rt）有没有过期：编扩展的输入比编出来的 .so 新，就是过期。

为什么要有这个：crates/py 是 cdylib，没有 Rust 测试目标，它唯一的行为测试就是 tests/rt 经编好的 .so 去跑。
cargo test / clippy 在 cargo 自己的 target/ 里编，不会刷新那个 .so，所以改了 Rust 源码之后 make check
若不重编，会对着旧二进制全绿——这类错没有任何别的东西会发现。

两处用它，输入清单只在这里定义一处：
  - Makefile 的 ext 目标：用 `--list` 取输入清单当依赖，有一个比 .so 新就重编（make test 先走这一步）；
  - tests/rt/conftest.py：跑测试前再核一道（直接跑 pytest、在 IDE 里跑的时候 make 管不到）。

编扩展的输入：crates/ 与 third_party/（仓内的 KABI 副本，设备层与假后端依赖它，编进扩展里）下所有 Rust 源码
（*.rs）、Cargo.toml，与各 crate 的 data/ 目录（里面的数据文件，如能力表，被 include_str! 编进库里：只改它、
一行 Rust 也没动，扩展照样要重编），加根上的 Cargo.toml、
Cargo.lock、rust-toolchain.toml 与 pyproject.toml（里面只有 build-system 与 [tool.maturin] 影响构建，
整个文件的修改时间当近似，多重编一次很便宜）。

补救办法只有 make ext，不要单跑 maturin develop：maturin 在 macOS 上把 dylib 拷成 .so 时带着 dylib 的
修改时间，cargo 没东西要重链（只改了 Rust 测试文件或 pyproject.toml）时 .so 的时间不动，单跑清不掉过期；
make ext 编完会把 .so 的修改时间盖成「这次编译开始的时刻」（原因见 Makefile 里 ext 目标上的注释）。

用法：
    python3 tools/ext_freshness.py --list              打出输入清单，一行一个相对仓根的路径
    python3 tools/ext_freshness.py <扩展的 .so 路径>   过期（或没编出来）就列出原因、退出码 1；没过期退出码 0

只用标准库、不依赖仓里别的东西：Makefile 解析时就要跑它，那时 venv 还没有。
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]

# 编扩展的 Rust 源码所在的两棵树：各 crate，与仓内的 KABI 副本（工作区成员，被 eager 与假后端直接依赖）。
SOURCE_TREES = ("crates", "third_party")

# 根上影响编扩展的构建配置（存在的才算）。
CONFIG_FILES = ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml", "pyproject.toml")

REBUILD = "make ext（make test 会先做）"


def inputs(root: pathlib.Path = ROOT) -> list[pathlib.Path]:
    """编扩展的输入，相对 root、排好序。crates/、third_party/ 下名字带 target 的目录（cargo 的产物）不算。"""
    found: set[pathlib.Path] = set()
    for tree in SOURCE_TREES:
        top = root / tree
        if top.is_dir():
            for pattern in ("*.rs", "Cargo.toml"):
                found.update(p for p in top.rglob(pattern) if "target" not in p.relative_to(root).parts)
    crates = root / "crates"
    if crates.is_dir():
        # 各 crate 根上的 data/ 目录：只认 crates/<名>/data/ 下的文件，别处名叫 data 的目录不算。
        for crate in crates.iterdir():
            data = crate / "data"
            if crate.name != "target" and data.is_dir():
                found.update(p for p in data.rglob("*") if p.is_file())
    found.update(root / name for name in CONFIG_FILES if (root / name).is_file())
    return sorted(p.relative_to(root) for p in found)


def newer_sources(extension: pathlib.Path, root: pathlib.Path = ROOT) -> list[pathlib.Path]:
    """比 extension 新的输入（相对 root）。严格新才算：修改时间相等不算过期。"""
    built = extension.stat().st_mtime_ns
    return [p for p in inputs(root) if (root / p).stat().st_mtime_ns > built]


def main(argv: list[str], root: pathlib.Path = ROOT) -> int:
    if argv == ["--list"]:
        print("\n".join(str(p) for p in inputs(root)))
        return 0
    if len(argv) == 1 and not argv[0].startswith("-"):
        extension = pathlib.Path(argv[0])
        if not extension.exists():
            print(f"没有 {extension}：扩展还没编出来。重编：{REBUILD}")
            return 1
        stale = newer_sources(extension, root)
        if stale:
            shown = "\n".join(f"  {p}" for p in stale)
            print(f"扩展过期：这些输入比 {extension} 新（共 {len(stale)} 个）：\n{shown}\n重编：{REBUILD}")
            return 1
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
