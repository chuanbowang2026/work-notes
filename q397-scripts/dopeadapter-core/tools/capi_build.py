"""编无 Python 的 C 测试要的东西：eager-capi 的 staticlib、链接参数，与 C 可执行文件或共享库。

staticlib 开特性 c-symbols。tests/test_capi_c.py（无 Python 的 C 测试）与 tests/rt/test_capi_second_copy.py
（单副本测试里的「第二份副本」）共用。只依赖标准库与系统的 cargo、C 编译器；不在 Python 一侧造任何假产物：
缺工具链就抛 `ToolchainMissing`，说明缺什么、怎么补。

为什么用 `cargo rustc --crate-type staticlib … -- --print native-static-libs`：静态库要带上 Rust 标准库依赖的
系统库（macOS 与 Linux 各不相同），rustc 会把这串参数打印出来，照它链，不手抄。
"""

from __future__ import annotations

import os
import pathlib
import re
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
# 头文件随轮子装在包里（dopeadapter.get_include() 指向它）；仓里就是包的源码目录下的 include/。
INCLUDE = ROOT / "python" / "dopeadapter" / "include"
SHARED_SUFFIX = ".dylib" if sys.platform == "darwin" else ".so"

PACKAGE = "dopeadapter-eager-capi"
LIBRARY = "libdopeadapter_eager_capi.a"


class ToolchainMissing(RuntimeError):
    """缺 cargo 或 C 编译器：明确报出来，不伪造产物。"""


def find_cargo() -> str:
    """PATH 里的 cargo，没有就退到 rustup 默认装的 ~/.cargo/bin/cargo（与 Makefile 同一个找法）。"""
    found = shutil.which("cargo")
    if found:
        return found
    fallback = pathlib.Path.home() / ".cargo" / "bin" / "cargo"
    if fallback.is_file() and os.access(fallback, os.X_OK):
        return str(fallback)
    raise ToolchainMissing(
        "找不到 cargo：PATH 里没有，~/.cargo/bin/cargo 也不存在（装 rustup，见 CONTRIBUTING.md「环境」）"
    )


def find_cc() -> str:
    found = shutil.which(os.environ.get("CC") or "cc")
    if found is None:
        raise ToolchainMissing(
            "找不到 C 编译器 cc（环境变量 CC 也没指到一个能用的）：无 Python 的 C 测试要它"
        )
    return found


def _run(command: list[str], what: str, cwd: pathlib.Path = ROOT) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(command, capture_output=True, text=True, cwd=cwd)
    if result.returncode != 0:
        shown = " ".join(command)
        raise RuntimeError(
            f"{what}失败（退出码 {result.returncode}）：\n$ {shown}\n{result.stdout}{result.stderr}"
        )
    return result


def build_staticlib() -> tuple[pathlib.Path, list[str]]:
    """编 staticlib（开发配置，特性 c-symbols），返回（库文件路径，链接它要加的系统库参数）。

    带 --locked：锁文件对不上就报错，不悄悄改写。已编过且没改动时 cargo 几乎不花时间。
    """
    cargo = find_cargo()
    result = _run(
        [
            cargo,
            "rustc",
            "-p",
            PACKAGE,
            "--lib",
            "--crate-type",
            "staticlib",
            "--features",
            "c-symbols",
            "--locked",
            "--",
            "--print",
            "native-static-libs",
        ],
        "编 eager-capi 的 staticlib",
    )
    target = pathlib.Path(os.environ.get("CARGO_TARGET_DIR") or ROOT / "target")
    library = target / "debug" / LIBRARY
    if not library.is_file():
        raise RuntimeError(f"cargo 说编好了，但 {library} 不在：staticlib 的产物位置与这里假定的不一致")
    note = re.search(r"native-static-libs:(.*)", result.stderr)
    if note is None:
        raise RuntimeError(f"rustc 没打印 native-static-libs：\n{result.stderr}")
    return library, note.group(1).split()


def compile_c(
    sources: list[pathlib.Path],
    output: pathlib.Path,
    library: pathlib.Path,
    native_libs: list[str],
    *,
    sanitize: str | None = None,
    shared: bool = False,
    cwd: pathlib.Path | None = None,
) -> pathlib.Path:
    """把 C 源码连同 staticlib 编成可执行文件（shared=True 是共享库，给「第二份副本」用）。

    -std=c11、-Wall -Wextra -Werror：头文件与测试自己都不许有告警。sanitize 是 -fsanitize= 的值
    （address,undefined 或 thread），要它的编译器支持，不支持就是编译失败、原样报出来。
    `cwd` 是编译命令的工作目录（缺省仓根）：源文件给相对路径时，调试信息里记的就是这个相对路径。
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [find_cc(), "-std=c11", "-O1", "-g", "-Wall", "-Wextra", "-Werror", f"-I{INCLUDE}"]
    if sanitize:
        command += [f"-fsanitize={sanitize}", "-fno-omit-frame-pointer"]
    if shared:
        command += ["-shared", "-fPIC"]
    command += [str(source) for source in sources]
    command += [str(library), *native_libs, "-lpthread", "-o", str(output)]
    _run(command, f"编 {output.name}", cwd=cwd or ROOT)
    return output


if __name__ == "__main__":
    library, native = build_staticlib()
    print(library)
    print(" ".join(native))
