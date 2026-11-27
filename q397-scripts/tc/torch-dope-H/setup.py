"""构建入口：setuptools 的 build_ext 调 tools/cmake_build.py，用 CMake 编 C++20 扩展 ``torch_dope._C``。

``pip install``、``pip wheel`` 与 ``python setup.py build_ext --inplace`` 都走这里；开发时 ``make ext``
直接调同一个 ``cmake_build.build``。配置都在 pyproject.toml，这里只管 C++ 扩展这一块
（setuptools 自己编不了 CMake 工程）。

要 torch 2.13.0 已装在构建用的环境里（``--no-build-isolation``，见 README「安装与依赖」）：它的头与库就是
我们编译与链接的对象，不装就谈不上构建。
"""

import os
import pathlib
import sys

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tools"))

import cmake_build  # noqa: E402  要先把 tools/ 放进 sys.path

# 出轮子的命令：轮子的平台标签在这些命令一开始就按 MACOSX_DEPLOYMENT_TARGET 定下，比 build_ext 早。
WHEEL_COMMANDS = {"bdist_wheel", "build", "build_ext", "editable_wheel", "develop", "install"}


def pin_macos_deployment_target() -> None:
    """macOS：轮子的标签与扩展的部署目标都取 torch 轮子的最低系统版本（torch 2.13 的 macOS 轮子是 14.0）。

    不设的话标签取 Python 自己的部署目标（uv 管的 Python 是 11.0），撒谎说能在 11.0 上装，而扩展链着的
    torch 库要 14.0。只在出轮子的命令里取（要子进程 import torch，``egg_info`` 一类只读元数据的命令不必）。
    """
    if (
        sys.platform == "darwin"
        and "MACOSX_DEPLOYMENT_TARGET" not in os.environ
        and WHEEL_COMMANDS & set(sys.argv)
    ):
        target = cmake_build.macos_deployment_target(cmake_build.torch_facts())
        os.environ["MACOSX_DEPLOYMENT_TARGET"] = target


class CMakeBuild(build_ext):
    """用 CMake 编扩展：输出到 setuptools 要它在的地方（原地构建时是包目录，否则是 build/lib.*）。"""

    def build_extension(self, ext: Extension) -> None:
        output = pathlib.Path(self.get_ext_fullpath(ext.name)).resolve().parent
        output.mkdir(parents=True, exist_ok=True)
        cmake_build.build(["dope_ext"], output=output, directory=pathlib.Path(self.build_temp).resolve())


pin_macos_deployment_target()
# sources 是空的：真正的源码在 csrc/，由 CMakeLists.txt 管；这里只告诉 setuptools「有一个扩展、名字是什么」。
setup(ext_modules=[Extension("torch_dope._C", sources=[])], cmdclass={"build_ext": CMakeBuild})
