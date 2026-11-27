"""tools/ext_freshness.py：扩展（dopeadapter._rt）过期不过期的判断。

编扩展的输入是 crates/ 与 third_party/（仓内的 KABI 副本，设备层与假后端依赖它）下的 Rust 源码与
Cargo.toml、各 crate 的 data/ 目录（里面的数据文件被 include_str! 编进库里），加根上的构建配置；
比编出来的 .so 新就是过期。
Makefile 的 ext 目标用它的 --list 当依赖清单，tests/rt/conftest.py 用 newer_sources 再核一道——
清单只在这里定义一处。
这里只测判断本身，在临时目录里造一棵小树，不碰真树，也不需要扩展编出来。
"""

import importlib.util
import os
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _tool():
    spec = importlib.util.spec_from_file_location("ext_freshness", ROOT / "tools" / "ext_freshness.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _touch(path: pathlib.Path, when: int) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x", encoding="utf-8")
    os.utime(path, ns=(when * 10**9, when * 10**9))
    return path


def _tree(root: pathlib.Path, when: int = 1_000_000_000) -> None:
    for name in (
        "crates/a/Cargo.toml",
        "crates/a/src/lib.rs",
        "crates/a/src/nested/mod.rs",
        "crates/a/tests/it.rs",
        "crates/a/build.rs",
        "crates/a/data/table.txt",
        "crates/a/data/nested/more.txt",
        "third_party/k/Cargo.toml",
        "third_party/k/src/lib.rs",
        "third_party/k/tests/golden/cases.rs",
        "Cargo.toml",
        "Cargo.lock",
        "rust-toolchain.toml",
        "pyproject.toml",
        # 下面这些不是编扩展的输入
        "crates/a/README.md",
        "third_party/k/README.md",
        "third_party/k/data/table.txt",
        "third_party/k/target/debug/generated.rs",
        "crates/a/tests/fixtures/data.txt",
        "crates/a/target/debug/generated.rs",
        "crates/a/target/data/generated.txt",
        "crates/a/src/data/not_a_crate_data_dir.txt",
        "python/dopeadapter/window_kit.py",
        "tests/rt/test_build_info.py",
        "Makefile",
    ):
        _touch(root / name, when)


INPUTS = [
    "Cargo.lock",
    "Cargo.toml",
    "crates/a/Cargo.toml",
    "crates/a/build.rs",
    "crates/a/data/nested/more.txt",
    "crates/a/data/table.txt",
    "crates/a/src/lib.rs",
    "crates/a/src/nested/mod.rs",
    "crates/a/tests/it.rs",
    "pyproject.toml",
    "rust-toolchain.toml",
    "third_party/k/Cargo.toml",
    "third_party/k/src/lib.rs",
    "third_party/k/tests/golden/cases.rs",
]


def test_inputs_are_the_rust_sources_the_data_files_and_the_build_configuration(tmp_path):
    _tree(tmp_path)
    assert [str(p) for p in _tool().inputs(tmp_path)] == INPUTS


def test_a_changed_data_file_alone_makes_the_extension_stale(tmp_path):
    """只改一个数据文件（能力表被 include_str! 编进库里），扩展也要重编。

    不然 tests/rt 会对着旧二进制全绿。
    """
    tool = _tool()
    _tree(tmp_path, when=1_000_000_000)
    extension = _touch(tmp_path / "ext.so", 1_000_000_100)
    assert tool.newer_sources(extension, tmp_path) == []
    os.utime(tmp_path / "crates/a/data/table.txt", ns=(1_000_000_200 * 10**9,) * 2)
    assert [str(p) for p in tool.newer_sources(extension, tmp_path)] == ["crates/a/data/table.txt"]


def test_a_changed_vendored_source_alone_makes_the_extension_stale(tmp_path):
    """只改仓内 KABI 副本里的一行 Rust（crates/ 下一个字也没动），扩展也要重编。

    设备层与假后端编进扩展的 KABI 实现就在 third_party/docc-kabi 里：清单只认 crates/ 的话，改了副本 make ext
    不重编，tests/rt 对着旧二进制全绿。副本里的数据目录与 cargo 的产物不算（只认 Rust 源码与 Cargo.toml）。
    """
    tool = _tool()
    _tree(tmp_path, when=1_000_000_000)
    extension = _touch(tmp_path / "ext.so", 1_000_000_100)
    ignored = (
        "third_party/k/README.md",
        "third_party/k/data/table.txt",
        "third_party/k/target/debug/generated.rs",
    )
    for name in ignored:
        os.utime(tmp_path / name, ns=(1_000_000_200 * 10**9,) * 2)
    assert tool.newer_sources(extension, tmp_path) == []
    os.utime(tmp_path / "third_party/k/src/lib.rs", ns=(1_000_000_200 * 10**9,) * 2)
    assert [str(p) for p in tool.newer_sources(extension, tmp_path)] == ["third_party/k/src/lib.rs"]


def test_a_missing_config_file_or_crates_dir_is_just_not_an_input(tmp_path):
    _touch(tmp_path / "Cargo.toml", 1)
    assert [str(p) for p in _tool().inputs(tmp_path)] == ["Cargo.toml"]
    assert _tool().inputs(tmp_path / "nowhere") == []


def test_newer_sources_are_exactly_the_inputs_newer_than_the_extension(tmp_path):
    tool = _tool()
    _tree(tmp_path, when=1_000_000_000)
    extension = _touch(tmp_path / "python/dopeadapter/_rt.abi3.so", 1_000_000_100)
    assert tool.newer_sources(extension, tmp_path) == []  # 都比它旧
    os.utime(tmp_path / "crates/a/src/nested/mod.rs", ns=(1_000_000_200 * 10**9,) * 2)
    os.utime(tmp_path / "Cargo.lock", ns=(1_000_000_300 * 10**9,) * 2)
    os.utime(tmp_path / "Makefile", ns=(1_000_000_400 * 10**9,) * 2)  # 不是输入，新也不算
    assert [str(p) for p in tool.newer_sources(extension, tmp_path)] == [
        "Cargo.lock",
        "crates/a/src/nested/mod.rs",
    ]
    # 一样新不算新：mtime 相等时不重编（严格大于才算）。
    os.utime(tmp_path / "Cargo.lock", ns=(1_000_000_100 * 10**9,) * 2)
    assert [str(p) for p in tool.newer_sources(extension, tmp_path)] == ["crates/a/src/nested/mod.rs"]


def test_the_command_line_lists_inputs_and_reports_staleness_by_its_exit_code(tmp_path, capsys):
    tool = _tool()
    _tree(tmp_path, when=1_000_000_000)
    assert tool.main(["--list"], root=tmp_path) == 0
    assert capsys.readouterr().out.split() == INPUTS

    extension = _touch(tmp_path / "ext.so", 1_000_000_100)
    assert tool.main([str(extension)], root=tmp_path) == 0
    assert capsys.readouterr().out == ""

    os.utime(tmp_path / "crates/a/src/lib.rs", ns=(1_000_000_500 * 10**9,) * 2)
    assert tool.main([str(extension)], root=tmp_path) == 1
    out = capsys.readouterr().out
    assert "crates/a/src/lib.rs" in out and "make ext" in out
    # 补救办法只能是 make ext：单跑 maturin develop 在只改了 Rust 测试文件或 pyproject.toml 时清不掉过期
    # （maturin 在 macOS 上装出来的 .so 带着没动的 dylib 的旧时间），不能当补救办法推荐。
    assert "maturin develop" not in out

    assert tool.main([str(tmp_path / "missing.so")], root=tmp_path) == 1  # 没编出来也是要重编
    assert "没有" in capsys.readouterr().out
    assert tool.main([], root=tmp_path) == 2  # 用法不对


def test_the_real_trees_inputs_include_the_facade_sources_and_the_build_files():
    names = {str(p) for p in _tool().inputs(ROOT)}
    for expected in (
        "crates/py/src/eager.rs",
        "crates/py/src/lib.rs",
        "crates/py/Cargo.toml",
        "crates/core/src/device.rs",
        "crates/backend-fake/src/eager.rs",
        "third_party/docc-kabi/src/lib.rs",
        "third_party/docc-kabi/Cargo.toml",
        "Cargo.toml",
        "Cargo.lock",
        "rust-toolchain.toml",
        "pyproject.toml",
    ):
        assert expected in names, expected
    assert not any("target" in pathlib.PurePath(n).parts for n in names)
