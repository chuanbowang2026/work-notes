"""装好的轮子里有 C 接口头文件，`dopeadapter.get_include()` 指的目录里能找到它。

真去打一个轮子（`maturin build`；cargo 的配置与 `make ext` 相同：release 加 test-hooks，所以编译产物是现成的，
只多一步打包），把轮子解到临时目录当 site-packages，再在新的解释器里 import 解开的那份包：

- 轮子里头文件在 `dopeadapter/include/dopeadapter/eager_capi.h`，与源码一字不差，轮子根上没有 `include/`
  （那样会装到 site-packages/include/ 下，`get_include()` 找不到）；
- 解开的包里 `get_include()` 指的目录里有这个头文件，而且就在解开的包目录下，不是指回仓里；
- C 编译器拿这个目录当 `-I` 编得过；
- 解开的包里 `import dopeadapter._rt` 之后 capsule 在（torch-dope 的 C++ 扩展就是这样取表的）。

没有 maturin 或 cargo 时直接失败并说明（工具链缺失不 skip）。源码树里的同类检查在 tests/test_get_include.py。
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import zipfile

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "tools"))
sys.path.append(str(ROOT / "tests"))

# 这个文件里的用例真去打轮子（`maturin build`、`tools/build_wheel.py`），cargo 用的是仓根默认的 target 目录：
# 并行跑（`-n auto --dist loadgroup`）时，xdist 按测试项分派，同一个模块的用例可能落到不同的 worker 进程，
# 两个进程同时对同一个 target 目录跑 cargo/maturin 会抢同一份构建产物，出现偶发的 rename 失败。
# 归进同一个 xdist_group（与 tests/test_capi_c.py、tests/rt/test_capi_second_copy.py 共用这个组名——它们也
# 真跑 cargo 编 eager-capi 的 staticlib，落的是同一个 target/debug）：xdist 保证同一个组里的用例都派给
# 同一个 worker，组内还是顺序跑，构建不会跨进程相撞。
pytestmark = pytest.mark.xdist_group(name="dopeadapter-native-build")

import capi_build  # noqa: E402
from build_info_support import locked_dort_commit  # noqa: E402

SOURCE_HEADER = ROOT / "python" / "dopeadapter" / "include" / "dopeadapter" / "eager_capi.h"
HEADER_IN_WHEEL = "dopeadapter/include/dopeadapter/eager_capi.h"


def find_maturin() -> str:
    """venv 里的 maturin（make venv 装钉住版本的那个），没有就找 PATH；都没有直接失败，不 skip。"""
    beside = pathlib.Path(sys.executable).parent / "maturin"
    found = str(beside) if beside.is_file() else shutil.which("maturin")
    if found is None:
        pytest.fail(
            "找不到 maturin：先 make venv（它装 dev 依赖，含钉住版本的 maturin）；这条要真打一个轮子，不 skip"
        )
    return found


@pytest.fixture(scope="module")
def wheel(tmp_path_factory) -> pathlib.Path:
    out = tmp_path_factory.mktemp("wheel")
    cargo = capi_build.find_cargo()  # 与 Makefile 同一个找法：PATH 里没有就退到 ~/.cargo/bin
    env = {
        **os.environ,
        "PATH": os.pathsep.join([str(pathlib.Path(cargo).parent), os.environ.get("PATH", "")]),
    }
    built = subprocess.run(
        [find_maturin(), "build", "--release", "--features", "test-hooks", "--locked", "-o", str(out)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert built.returncode == 0, f"maturin build 失败：\n{built.stdout}\n{built.stderr}"
    wheels = sorted(out.glob("*.whl"))
    assert len(wheels) == 1, wheels
    return wheels[0]


@pytest.fixture(scope="module")
def site(wheel, tmp_path_factory) -> pathlib.Path:
    """轮子解开的目录，当 site-packages 用。"""
    target = tmp_path_factory.mktemp("site")
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(target)
    return target


def run_in_unpacked(
    script: str, site: pathlib.Path, tmp_path: pathlib.Path
) -> subprocess.CompletedProcess[str]:
    """新的解释器里跑脚本：只有解开的轮子在 PYTHONPATH 上，工作目录是临时目录，仓里的包不在路径上。"""
    env = {**os.environ, "PYTHONPATH": str(site)}
    return subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=env, cwd=tmp_path, timeout=120
    )


def test_the_wheel_carries_the_header_inside_the_package_and_nowhere_else(wheel):
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        assert HEADER_IN_WHEEL in names, f"轮子里没有 {HEADER_IN_WHEEL}"
        assert archive.read(HEADER_IN_WHEEL) == SOURCE_HEADER.read_bytes(), "轮子里的头文件与源码不一样"
    stray = [name for name in names if name.startswith("include/")]
    assert not stray, (
        f"轮子根上有 include/（会装到 site-packages/include/ 下，get_include() 找不到）：{stray}"
    )


def test_the_wheel_reports_the_commit_it_was_built_from_and_the_dort_commit_the_lock_pins(site, tmp_path):
    """轮子是这次测试刚从当前检出打出来的：自报的核心提交恰是 HEAD。

    旧的 target 缓存也得因 HEAD 动了而重跑构建脚本，所以这一条也守着构建脚本的重跑条件。
    """
    git = shutil.which("git")
    if git is None or not (ROOT / ".git").exists():
        pytest.skip("本机没有 git 或这不是 git 检出，核不了 HEAD")
    head = subprocess.run(
        [git, "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    script = "import json\nfrom dopeadapter import eager\nprint(json.dumps(eager.build_info()))\n"
    result = run_in_unpacked(script, site, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    info = json.loads(result.stdout)
    assert info["core_commit"] == head, info
    assert info["dort_commit"] == locked_dort_commit(), info


@pytest.fixture(scope="module")
def deployment_wheel(tmp_path_factory) -> pathlib.Path:
    """部署轮子：经 tools/build_wheel.py 打（本机路径换成中性前缀，自己的 target 目录）。"""
    out = tmp_path_factory.mktemp("deployment-wheel")
    cargo = capi_build.find_cargo()
    env = {
        **os.environ,
        "PATH": os.pathsep.join([str(pathlib.Path(cargo).parent), os.environ.get("PATH", "")]),
    }
    built = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "build_wheel.py"), "--out", str(out)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert built.returncode == 0, f"tools/build_wheel.py 失败：\n{built.stdout}\n{built.stderr}"
    return pathlib.Path(built.stdout.strip().splitlines()[-1])


#: `dopamine-pcie-proto`（dort 的依赖）身份判断的文案里提到的设备侧路径：DRT 槽没有有效镜像时，板子退回
#: 厂商固件 C920_main，它的 rootfs 落在板子自己文件系统的这个路径（NPU-014），与构建机毫不相干。裸的
#: `/home/` 前缀检查会把这条合法字符串也当成构建机路径泄漏，扫描前先把它的每次出现剔掉——⚠ 只剔这一个
#: 精确字符串，不是放宽成「`/home/` 开头都放过」：少了什么都不该出现的裸前缀检查，虚拟机里主机的
#: `/Users/…` 路径是按同一绝对路径挂进去的（如 `/Users/weijieguo/code/highlevel/.cache/...`），既不在
#: 虚拟机的主目录下也不在仓根 / CARGO_HOME 下，查具体路径会漏掉这一类泄漏，裸前缀才兜得住。
_DEVICE_SIDE_HOME_PATH = b"/home/C920_main"


def build_machine_path_leaks(binary: bytes, root: pathlib.Path, cargo_home: str) -> list[bytes]:
    """`binary` 里带着的构建机路径标记，哪些在就返回哪些，一个都没有是空表。

    已知合法、与构建机无关的 [`_DEVICE_SIDE_HOME_PATH`] 先从扫描对象里剔掉（剔的是这一份拷贝，不改 `binary`
    本身），再查两个裸前缀（`/Users/`、`/home/`，对应 macOS、Linux 两种构建机）与两个具体路径（仓根、
    CARGO_HOME）。
    """
    scrubbed = binary.replace(_DEVICE_SIDE_HOME_PATH, b"")
    return [
        banned
        for banned in (b"/Users/", b"/home/", str(root).encode(), cargo_home.encode())
        if banned in scrubbed
    ]


def test_the_deployment_wheels_binary_carries_no_path_of_the_build_machine(deployment_wheel):
    """部署轮子的 .so 里没有构建机的本机路径（裸 `/Users/`、`/home/` 前缀）、仓根与 CARGO_HOME。

    编译器写进去的依赖与工作区源码路径换成了中性前缀。换了的确实在（依赖 panic 位置里的 `/cargo/registry/…`，
    离线用 vendor 目录时是 `/cargo/vendor/…`），不是二进制里本来就没有路径。开发构建（上一条的 `wheel`）
    不带这个映射，所以不查它。
    """
    cargo_home = os.environ.get("CARGO_HOME") or str(pathlib.Path.home() / ".cargo")
    with zipfile.ZipFile(deployment_wheel) as archive:
        binary = next(
            archive.read(name) for name in archive.namelist() if name.endswith((".so", ".dylib", ".pyd"))
        )
    leaks = build_machine_path_leaks(binary, ROOT, cargo_home)
    assert not leaks, f"部署轮子的二进制里带着构建机的路径：{[m.decode() for m in leaks]}"
    assert any(marker in binary for marker in (b"/cargo/registry/", b"/cargo/vendor/")), (
        "换了的中性前缀不在：映射没生效（依赖的源码路径在 CARGO_HOME 下，"
        "在线是 registry/、离线用 vendor 目录是 vendor/）"
    )


def test_the_device_side_exception_does_not_hide_a_real_home_path_leak():
    """抓：`_DEVICE_SIDE_HOME_PATH` 的剔除手法把例外以外的 `/home/` 路径也带偏放过。

    造一段只带着例外字符串、不带真实泄漏的字节串必须是干净的（证明例外本身不会误报）；在它旁边再放一个
    不同的 `/home/` 路径（装一个真实泄漏），必须被抓到（证明剔除手法没有连带放过例外以外的东西）。
    """
    only_the_exception = b"prefix " + _DEVICE_SIDE_HOME_PATH + b" suffix"
    assert build_machine_path_leaks(only_the_exception, pathlib.Path("/build/root"), "/cargo/home") == []

    real_leak = only_the_exception + b" /home/someone/code/highlevel/target/debug/build/x/out/lib.rs"
    leaks = build_machine_path_leaks(real_leak, pathlib.Path("/build/root"), "/cargo/home")
    assert leaks == [b"/home/"], leaks


def test_the_wheel_carries_no_path_of_the_build_machine_in_its_metadata(wheel):
    """轮子里除了编出来的二进制，没有构建机的本机路径，也没有 sbom（maturin 缺省写的那份带着仓的绝对路径）。

    二进制不在这条守护里：里面有编译器写进去的依赖源码路径（panic 位置，`~/.cargo/registry/…`），去掉它要
    `trim-paths`，那还是 nightly 的特性。
    """
    markers = [str(ROOT).encode(), b"/Users/", b"/home/", b"file://"]
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        assert not [name for name in names if "/sboms/" in name], f"轮子里有 sbom：{names}"
        for name in names:
            if name.endswith((".so", ".dylib", ".pyd")):
                continue
            data = archive.read(name)
            for marker in markers:
                assert marker not in data, f"轮子里的 {name} 带着构建机的路径 {marker.decode()}"


def test_get_include_from_the_unpacked_wheel_points_inside_it(site, tmp_path):
    script = (
        "import dopeadapter, os\n"
        "include = dopeadapter.get_include()\n"
        "assert os.path.isfile(os.path.join(include, 'dopeadapter', 'eager_capi.h')), include\n"
        "print(os.path.realpath(dopeadapter.__file__))\n"
        "print(os.path.realpath(include))\n"
    )
    result = run_in_unpacked(script, site, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    package_file, include = result.stdout.splitlines()
    unpacked = (site / "dopeadapter").resolve()
    assert pathlib.Path(package_file).parent == unpacked, f"import 到的不是解开的轮子里的包：{package_file}"
    assert pathlib.Path(include) == unpacked / "include", f"get_include() 指到了别处：{include}"


def test_a_c_compiler_accepts_the_header_from_the_unpacked_wheel(site, tmp_path):
    include = site / "dopeadapter" / "include"
    source = tmp_path / "use_header.c"
    source.write_text(
        "#include <dopeadapter/eager_capi.h>\n"
        "int main(void) {\n"
        "  const char* name = DOPE_CAPSULE_NAME;\n"
        "  return (DOPE_ABI_VERSION == 1u && name[0] == 'd') ? 0 : 1;\n"
        "}\n",
        encoding="utf-8",
    )
    command = [capi_build.find_cc(), "-std=c11", "-Wall", "-Wextra", "-Werror", "-pedantic"]
    command += [f"-I{include}", str(source), "-o", str(tmp_path / "use_header")]
    compiled = subprocess.run(command, capture_output=True, text=True, timeout=120)
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    assert subprocess.run([str(tmp_path / "use_header")], timeout=60).returncode == 0


def test_the_unpacked_wheel_loads_the_extension_and_the_capsule_is_on_it(site, tmp_path):
    script = (
        "import ctypes, os\n"
        "import dopeadapter._rt as rt\n"
        "site = os.path.realpath(os.environ['PYTHONPATH'])\n"
        "assert os.path.realpath(rt.__file__).startswith(site), rt.__file__\n"
        "name = ctypes.pythonapi.PyCapsule_GetName\n"
        "name.restype = ctypes.c_char_p\n"
        "name.argtypes = [ctypes.py_object]\n"
        "print(name(rt._C_API).decode())\n"
    )
    result = run_in_unpacked(script, site, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "dopeadapter._rt._C_API"
