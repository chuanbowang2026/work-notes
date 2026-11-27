"""无 Python 的 C 测试（tests/capi/test_capi.c）：链 eager-capi 的 staticlib，经 dope_get_api() 取函数表。

C++ 的运行时层（torch-dope）经 PyCapsule 取同一份函数表；这里的测试走同一条函数表的路径，只是表取自
静态库（特性 c-symbols），设备层用假后端开。覆盖：分配、释放、任意线程释放（含同一个句柄放两次）、
关闭之后与重开之后的放手、错误码透出（状态加稳定的字符串码加线程局部的错误记录）、搬运的范围检查、
设备内拷贝的 memmove 语义（跨块边界）、统计与命名计数器、struct_size 的协商。

同一份 C 源码跑三遍：普通构建；ASan 加 UBSan（C 一侧的越界、释放后使用、未定义行为）；TSan（C 一侧的
数据竞争）。Rust 一侧没有插桩，所以 sanitizer 只管 C 测试自己的代码与它和库之间的调用约定；并发的行为
（任意线程释放、与分配并发）是普通构建跑出来的结论，TSan 只说「C 一侧没有竞争」，不说 Rust 一侧没有。

Linux 上的 TSan 要抑制文件（tests/capi/tsan.supp）：Rust 一侧没有插桩，TSan 看不见它的 futex 锁，
会把受锁保护的 memcpy、memmove 报成数据竞争（误报，macOS 上没有）。另外 gcc 13 的 libtsan 在内核
地址随机化熵太高时报 `unexpected memory mapping`，要关掉随机化（`setarch -R`）；ASan 的
LeakSanitizer 在 ptrace（strace、gdb）下不工作，那样的环境里设 `ASAN_OPTIONS=detect_leaks=0`。
这些是环境的事，不在测试里替人设。Linux 上试通的是 gcc 13 加这两条；clang 的符号名不同，抑制文件
没有覆盖全，没有试通。

没有 cargo 或 C 编译器时直接失败并说明（工具链缺失不 skip）。
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "tools"))

import capi_build  # noqa: E402

SOURCE = ROOT / "tests" / "capi" / "test_capi.c"
TSAN_SUPPRESSIONS = ROOT / "tests" / "capi" / "tsan.supp"

# capi_build.build_staticlib() 真跑 `cargo rustc -p dopeadapter-eager-capi ...`，落的是仓根默认的
# target/debug：并行跑时若这个模块与 tests/rt/test_capi_second_copy.py（同一个 staticlib、同一个 target 目录）
# 被 xdist 派到不同的 worker，两边会同时编它，抢同一份构建产物、偶发 rename 失败。与 test_wheel_package.py
# （真跑 maturin build/build_wheel.py）共用同一个 xdist_group，保证都派给同一个 worker、组内顺序跑。
pytestmark = pytest.mark.xdist_group(name="dopeadapter-native-build")


@pytest.fixture(scope="session")
def staticlib() -> tuple[pathlib.Path, list[str]]:
    """eager-capi 的 staticlib 与链接参数，每个测试会话编一次。"""
    return capi_build.build_staticlib()


def _env(sanitize: str | None) -> dict[str, str]:
    """跑编好的可执行文件的环境：TSan 那一遍带上抑制文件（只吞 Rust 一侧的误报，见 tests/capi/tsan.supp）。"""
    env = dict(os.environ)
    if sanitize == "thread":
        env["TSAN_OPTIONS"] = f"suppressions={TSAN_SUPPRESSIONS} {env.get('TSAN_OPTIONS', '')}".strip()
    return env


def _build_and_run(staticlib, tmp_path_factory, name: str, sanitize: str | None) -> str:
    library, native_libs = staticlib
    out_dir = tmp_path_factory.mktemp(name)
    binary = capi_build.compile_c([SOURCE], out_dir / "test_capi", library, native_libs, sanitize=sanitize)
    result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=300, env=_env(sanitize))
    report = f"退出码 {result.returncode}\n--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
    assert result.returncode == 0, report
    assert "FAIL" not in result.stdout, report
    assert "项检查，0 项失败" in result.stdout, report
    return result.stdout


def test_the_c_suite_passes(staticlib, tmp_path_factory):
    output = _build_and_run(staticlib, tmp_path_factory, "plain", None)
    # 每一组都跑了：少一组（漏注册）会让结论悄悄变弱。
    for name in (
        "table",
        "api_compatibility",
        "image_and_launch_arguments",
        "graph_handles_on_an_empty_graph",
        "graph_bad_arguments_and_a_closed_device",
        "lifecycle",
        "open_arguments",
        "alloc_and_free",
        "resolve",
        "transfers",
        "d2d",
        "stats_and_counters",
        "peaks_and_resets",
        "struct_size_negotiation",
        "free_from_any_thread",
        "free_after_close_and_reopen",
        "last_error_is_per_thread",
        "fork_child_is_refused",
        "fork_after_close",
    ):
        assert f"ok   {name}\n" in output, output


def test_the_c_suite_is_clean_under_asan_and_ubsan(staticlib, tmp_path_factory):
    _build_and_run(staticlib, tmp_path_factory, "asan", "address,undefined")


def test_the_c_suite_is_clean_under_tsan(staticlib, tmp_path_factory):
    _build_and_run(staticlib, tmp_path_factory, "tsan", "thread")


@pytest.mark.parametrize("how", ["relative", "absolute"])
def test_the_tsan_suppressions_do_not_hide_a_race_in_c_code_even_under_a_dopeadapter_directory(
    staticlib, tmp_path, how
):
    """抓：抑制文件按源文件路径或名字碰巧对上，把 C 一侧的竞争一并吞掉。

    TSan 拿函数名、模块路径、源文件路径去匹配 `race:` 的模式，一帧命中整条报告就被吞。不带锚的
    `race:dopeadapter` 会命中任何路径里带 dopeadapter 的帧——标准检出（目录就叫 dopeadapter）、CI 的检出、
    `.worktrees/dopeadapter-*` 都是，包括 tests/capi/test_capi.c 自己，那样 TSan 那一遍对 C 一侧的竞争是瞎的、
    永远绿。所以把一个故意竞争的纯 C 程序放进名字带 dopeadapter 的目录，按同一套参数与同一份抑制文件编、跑，
    TSan 必须报它。源文件给相对路径与绝对路径各来一遍：调试信息里记哪一种，符号化之后帧里的路径就是哪一种
    （macOS 上绝对路径只剩文件名、相对路径带着目录；Linux 上两种都带着目录），哪一种都不许漏。
    """
    library, native_libs = staticlib
    where = tmp_path / "dopeadapter" / "tests" / "capi"
    where.mkdir(parents=True)
    source = where / "race.c"
    source.write_text((ROOT / "tests" / "capi" / "race.c").read_text(encoding="utf-8"), encoding="utf-8")
    given = source.relative_to(tmp_path) if how == "relative" else source
    binary = capi_build.compile_c(
        [given], tmp_path / "race", library, native_libs, sanitize="thread", cwd=tmp_path
    )
    result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=120, env=_env("thread"))
    shown = f"退出码 {result.returncode}\n--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
    assert result.returncode != 0, "TSan 没有报一个故意造的 C 一侧的竞争：抑制文件吞得太宽\n" + shown
    assert "WARNING: ThreadSanitizer: data race" in result.stderr, shown
