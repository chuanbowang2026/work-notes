"""部署轮子的构建（tools/build_wheel.py）：编进二进制里的本机路径换成中性前缀，开发构建不动。

编译器会把源码路径写进二进制（panic 的位置）：工作区各 crate 在仓根下，依赖在 CARGO_HOME 下，
构建机上的绝对路径（`/Users/<人>/…`、`/home/<人>/…`）就跟着轮子一起发出去了。
`trim-paths` 在钉的 1.99.1 上还是 nightly 的特性，只能用 `--remap-path-prefix`，
把 CARGO_HOME 和仓根换成中性前缀。

只在出部署轮子的那条构建上加：它改 RUSTFLAGS，cargo 的缓存键跟着变，加在日常的开发构建（`make ext`、
`make check`）上会让缓存全失效。所以部署轮子用自己的 target 目录（`target/wheel`），开发构建一个字不动：
配置文件里没有这些标志。

这里的测试不要工具链：标志怎么算、开发构建的配置里没有它们。真打一个轮子核「.so 里没有本机路径」
在 tests/test_wheel_package.py。
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "tools"))

import build_wheel  # noqa: E402


def test_the_cargo_home_and_the_repo_root_are_mapped_to_neutral_prefixes(tmp_path):
    root, cargo_home = tmp_path / "work" / "dopeadapter", tmp_path / "home" / ".cargo"
    flags = build_wheel.remap_flags(root, cargo_home)
    assert sorted(flags) == sorted(
        [
            f"--remap-path-prefix={cargo_home}={build_wheel.CARGO_PREFIX}",
            f"--remap-path-prefix={root}={build_wheel.ROOT_PREFIX}",
        ]
    )
    assert (build_wheel.CARGO_PREFIX, build_wheel.ROOT_PREFIX) == (
        "/cargo",
        "/build",
    )  # 中性，不带任何人的路径


def test_the_longer_prefix_comes_last_so_it_wins_when_one_contains_the_other(tmp_path):
    # 仓放在 CARGO_HOME 底下（或反过来）：rustc 里后面的映射优先，更具体（更长）的放最后
    inner, outer = tmp_path / "cargo" / "repo", tmp_path / "cargo"
    flags = build_wheel.remap_flags(inner, outer)
    assert flags[-1].startswith(f"--remap-path-prefix={inner}=")
    flags = build_wheel.remap_flags(outer, inner)
    assert flags[-1].startswith(f"--remap-path-prefix={inner}=")


def test_an_existing_rustflags_is_kept_and_ours_come_after_it(tmp_path):
    env = build_wheel.build_env(
        tmp_path / "repo", {"RUSTFLAGS": "-C target-cpu=native", "CARGO_HOME": str(tmp_path / "ch")}
    )
    assert env["RUSTFLAGS"].startswith("-C target-cpu=native ")
    assert "--remap-path-prefix=" in env["RUSTFLAGS"]


def test_the_deployment_build_has_its_own_target_dir_unless_the_caller_names_one(tmp_path):
    env = build_wheel.build_env(tmp_path / "repo", {})
    assert pathlib.Path(env["CARGO_TARGET_DIR"]) == tmp_path / "repo" / "target" / "wheel"
    given = build_wheel.build_env(tmp_path / "repo", {"CARGO_TARGET_DIR": "/elsewhere"})
    assert given["CARGO_TARGET_DIR"] == "/elsewhere"


def test_the_flags_are_printed_for_the_scripts_that_drive_maturin_themselves(tmp_path, capsys):
    assert build_wheel.main(["--print-rustflags"]) == 0
    printed = capsys.readouterr().out.strip()
    assert printed.count("--remap-path-prefix=") == 2 and "/cargo" in printed and "/build" in printed


def test_the_development_builds_carry_no_remap_flags():
    """开发构建（make ext、make check、cargo test、clippy）一个字不动。

    改了 RUSTFLAGS，cargo 的缓存键就变，缓存全失效。
    """
    for name in (".cargo/config.toml", "Makefile", "pyproject.toml", "Cargo.toml", "rust-toolchain.toml"):
        path = ROOT / name
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            assert "remap-path-prefix" not in text and "rustflags" not in text.lower().replace(
                "rustflags_", ""
            ), name
    assert "remap-path-prefix" in (ROOT / "tools" / "build_wheel.py").read_text(encoding="utf-8")
