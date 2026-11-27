"""`dopeadapter.get_include()`：C 接口头文件随核心的轮子装在包里。

做法同 numpy。接入仓（torch-dope 的 C++ 扩展）构建时直接问已装的核心包要头文件所在的目录，
不再设环境变量：`-I<get_include()>`，然后 `#include <dopeadapter/eager_capi.h>`。

这里在源码树里核：目录在、里面有头文件、它就在包的目录下（不是仓里别处）、没编扩展的环境里
也能调、C 编译器拿它当 `-I` 目录编得过，仓里自己用头文件的地方（C 测试、头文件同步测试）用的是
同一个目录。装进轮子之后的样子（轮子里真有这个文件）在 tests/test_wheel_package.py 里核。
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import dopeadapter

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "tools"))

import capi_build  # noqa: E402

HEADER = pathlib.Path("dopeadapter") / "eager_capi.h"


def test_get_include_is_a_directory_inside_the_package_that_holds_the_header():
    include = pathlib.Path(dopeadapter.get_include())
    assert include.is_absolute()
    assert include.is_dir(), f"{include} 不是目录"
    assert (include / HEADER).is_file(), f"{include} 里没有 {HEADER}"
    package = pathlib.Path(dopeadapter.__file__).resolve().parent
    assert include.resolve() == package / "include", "头文件要在包的目录下（随轮子装），不在仓里别处"


def test_get_include_returns_a_plain_str_like_numpy():
    assert type(dopeadapter.get_include()) is str


def test_get_include_does_not_load_the_extension_so_it_works_where_it_is_not_built():
    # 没编扩展的环境里 `import dopeadapter` 也得成（包的 docstring 的承诺）；get_include 只算路径。
    script = (
        "import sys, dopeadapter\n"
        "dopeadapter.get_include()\n"
        "names = ('dopeadapter._rt', 'dopeadapter.rt', 'dopeadapter.eager')\n"
        "loaded = [m for m in names if m in sys.modules]\n"
        "assert not loaded, loaded\n"
    )
    env = {**os.environ, "PYTHONPATH": str(ROOT / "python")}
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=env, cwd=ROOT, timeout=120
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_the_c_tests_and_the_header_sync_test_use_the_same_directory():
    # tools/capi_build.INCLUDE 是 C 测试编译用的 -I 目录；头文件同步测试（Rust）读的也是这个目录下的文件。
    assert capi_build.INCLUDE.resolve() == pathlib.Path(dopeadapter.get_include()).resolve()
    sync = (ROOT / "crates" / "eager-capi" / "tests" / "header_sync.rs").read_text(encoding="utf-8")
    assert '"../../python/dopeadapter/include"' in sync, "头文件同步测试读的不是包里的头文件"


def test_a_c_compiler_accepts_the_header_found_through_get_include(tmp_path):
    source = tmp_path / "use_header.c"
    source.write_text(
        "#include <dopeadapter/eager_capi.h>\n"
        "int main(void) {\n"
        "  const char* name = DOPE_CAPSULE_NAME;\n"
        "  return (DOPE_ABI_VERSION == 1u && name[0] == 'd') ? 0 : 1;\n"
        "}\n",
        encoding="utf-8",
    )
    command = [
        capi_build.find_cc(),
        "-std=c11",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-pedantic",
        f"-I{dopeadapter.get_include()}",
        str(source),
        "-o",
        str(tmp_path / "use_header"),
    ]
    compiled = subprocess.run(command, capture_output=True, text=True, timeout=120)
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    assert subprocess.run([str(tmp_path / "use_header")], timeout=60).returncode == 0
