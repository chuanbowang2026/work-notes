"""依赖方向是硬约束，靠测试守，不靠自觉。

核心不得 import 任何推理框架（vllm、sglang、torch、triton）：框架接入在各自的接入仓，
不在本仓（生态总图第三节红线 1）。

门面（eager.py 只 re-export 扩展与错误类，_errors.py 定义 Rejected 与 EagerFault）与 window_kit.py、
hwf32.py、device_params.py 互不依赖，两个方向都守：
  - 门面只许 import 标准库与 dopeadapter._rt、dopeadapter._errors，别的一个都不许
    （不写逻辑，只薄薄地包着 Rust 扩展）；
  - window_kit.py、hwf32.py、device_params.py 不许 import 门面或扩展（eager、_rt、_errors）：
    它们要能在没编扩展的环境里单独 import、单独测。
"""

import ast
import pathlib
import sys

import pytest

PY = pathlib.Path(__file__).resolve().parents[1] / "python" / "dopeadapter"

# 门面这一层：dopeadapter.eager（逐算子设备层）、dopeadapter._errors 与编出来的扩展 dopeadapter._rt。
FACADE = {"eager", "_rt", "_errors"}

# 核心一个都不许 import：框架接入件各有自己的仓（vllm-dope、torch-dope、triton-dope）。
FRAMEWORKS = {"vllm", "sglang", "torch", "triton"}

# 门面的纯 Python 一层：dopeadapter.eager 与它用的 dopeadapter._errors（扩展 dopeadapter._rt 是编出来的，
# 不在源码里）。
FACADE_MODULES = {"eager.py": {"_rt", "_errors"}, "_errors.py": set()}

# window_kit.py：窗口里的驱动脚本共用的小件（判定行、开设备之后的核对、拒绝与故障的归类、入口）。
# 它不是门面：不包扩展，「只薄包」的规矩管不到它，所以不在 FACADE_MODULES 里；但同样不许碰门面与框架，
# 标准库之外只许 dopeadapter._errors（要认它的异常类 Rejected、EagerFault）。
WINDOW_KIT_ALLOWED = {"_errors"}


def _top(name):
    """dopeadapter.x.y → x；其余取首段。"""
    parts = name.split(".")
    return parts[1] if parts[0] == "dopeadapter" and len(parts) > 1 else parts[0]


def imports_in(path):
    """一个文件 import 的顶层名字。

    dopeadapter.x.y 取 x；`from dopeadapter import x, y` 取 x、y；相对导入不算。
    """
    found = set()
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(_top(a.name) for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if (
                node.module == "dopeadapter"
            ):  # from dopeadapter import rt：被导入的是名字，不是 dopeadapter 本身
                found.update(a.name for a in node.names)
            else:
                found.add(_top(node.module))
    return found


def outside_the_standard_library(path):
    """一个文件 import 的、不在标准库里的顶层名字。"""
    return {m for m in imports_in(path) if m not in sys.stdlib_module_names}


def test_the_import_scan_sees_every_way_of_importing(tmp_path):
    cases = [
        ("import dopeadapter._rt", {"_rt"}),
        ("import dopeadapter.eager as e", {"eager"}),
        ("from dopeadapter import eager", {"eager"}),
        ("from dopeadapter import eager, hwf32", {"eager", "hwf32"}),
        ("from dopeadapter.eager import current", {"eager"}),
        ("from dopeadapter._errors import Rejected", {"_errors"}),
        ("import os, numpy", {"os", "numpy"}),
        ("from . import sibling", set()),
        ("def f():\n    import torch", {"torch"}),
    ]
    for source, expected in cases:
        path = tmp_path / "probe.py"
        path.write_text(source, encoding="utf-8")
        assert imports_in(path) == expected, source


@pytest.mark.parametrize("name", sorted(FACADE_MODULES))
def test_facade_module_exists(name):
    assert (PY / name).is_file(), f"python/dopeadapter/{name} 不存在"


@pytest.mark.parametrize("name", sorted(FACADE_MODULES))
def test_facade_module_imports_no_framework(name):
    imported = imports_in(PY / name)
    assert not imported & FRAMEWORKS, (
        f"{name} 导入了推理框架：{imported & FRAMEWORKS}（核心不得依赖推理框架）"
    )


@pytest.mark.parametrize("name", sorted(FACADE_MODULES))
def test_facade_module_imports_only_the_standard_library_and_its_own_layer(name):
    # 白名单：标准库之外，eager.py 只许 dopeadapter._rt 与 dopeadapter._errors，_errors.py 什么都不许。
    # dopeadapter 本身、numpy 这样的第三方，一个都不行（门面不写逻辑，只包扩展）。
    outside = outside_the_standard_library(PY / name)
    allowed = FACADE_MODULES[name]
    assert outside <= allowed, (
        f"{name} 导入了白名单之外的 {sorted(outside - allowed)}（只许 {sorted(allowed)}）"
    )


def test_eager_facade_module_imports_only_the_extension_and_errors():
    # eager.py 只薄薄地包着扩展：标准库之外恰好是 dopeadapter._rt（逐算子的类与函数）与 dopeadapter._errors
    # （Rejected 与 EagerFault）。上面按清单参数化的白名单测试对它同样生效，这里再点名它：清单被改动、
    # 或它悄悄多 import 了别的东西时，红的这一条说得出是谁。
    assert FACADE_MODULES["eager.py"] == {"_rt", "_errors"}
    assert outside_the_standard_library(PY / "eager.py") == {"_rt", "_errors"}


def test_eager_facade_module_has_no_logic_only_reexports():
    tree = ast.parse((PY / "eager.py").read_text(encoding="utf-8"))
    body = tree.body[1:] if ast.get_docstring(tree) is not None else tree.body
    assert body, "eager.py 里什么也没有"
    for node in body:
        assert isinstance(node, (ast.ImportFrom, ast.Assign)), (
            f"eager.py 里有 re-export 之外的东西（第 {node.lineno} 行，{type(node).__name__}）：门面不写逻辑"
        )
    assigned = [
        t.id for node in body if isinstance(node, ast.Assign) for t in node.targets if isinstance(t, ast.Name)
    ]
    assert assigned == ["__all__"], assigned


def test_window_kit_imports_only_the_standard_library_and_errors():
    path = PY / "window_kit.py"
    assert path.is_file(), "python/dopeadapter/window_kit.py 不存在"
    assert "window_kit.py" not in FACADE_MODULES, (
        "window_kit 不是门面，不列在 FACADE_MODULES 里；它另有这一条"
    )
    outside = outside_the_standard_library(path)
    assert outside <= WINDOW_KIT_ALLOWED, (
        f"window_kit.py 导入了白名单之外的 {sorted(outside - WINDOW_KIT_ALLOWED)}"
        f"（标准库之外只许 {sorted(WINDOW_KIT_ALLOWED)}：不 import 扩展与门面）"
    )


def test_hwf32_is_pure_python_and_imports_only_the_standard_library():
    """f32 硬件位精确模型：判卷与参照（接入仓里的 triton-dope 也是）从核心导入它，它不许反过来依赖任何人。

    只许标准库：不 import 扩展、门面与任何框架（依赖方向只许接入仓依赖核心）。
    """
    path = PY / "hwf32.py"
    assert path.is_file(), "python/dopeadapter/hwf32.py 不存在"
    outside = outside_the_standard_library(path)
    assert not outside, f"hwf32.py 导入了标准库之外的 {sorted(outside)}"
    assert not (imports_in(path) & (FRAMEWORKS | FACADE))


def test_device_params_is_pure_python_and_imports_only_the_standard_library():
    """设备参数表：接入层（FlagGems、triton-dope、torch-dope）在编译期就读它，它不许反过来依赖任何人。

    只许标准库：不 import 扩展、门面与任何框架。
    """
    path = PY / "device_params.py"
    assert path.is_file(), "python/dopeadapter/device_params.py 不存在"
    outside = outside_the_standard_library(path)
    assert not outside, f"device_params.py 导入了标准库之外的 {sorted(outside)}"
    assert not (imports_in(path) & (FRAMEWORKS | FACADE))


# planner：设备模型与并行规划器（纯 Python 的一个子包）。接入方在配置期（还没开设备、前端进程里）就用它，
# 它不许依赖门面、扩展与任何框架：标准库之外只许本包自己（dopeadapter.planner.*）与
# device_params（芯粒内的数）。
PLANNER_ALLOWED = {"planner", "device_params"}


def test_planner_modules_import_only_the_standard_library_itself_and_device_params():
    files = sorted((PY / "planner").glob("*.py"))
    assert files, "python/dopeadapter/planner/ 下没有模块"
    for path in files:
        outside = outside_the_standard_library(path)
        assert outside <= PLANNER_ALLOWED, (
            f"planner/{path.name} 导入了白名单之外的 {sorted(outside - PLANNER_ALLOWED)}"
            f"（标准库之外只许 {sorted(PLANNER_ALLOWED)}）"
        )
        assert not (imports_in(path) & (FRAMEWORKS | FACADE)), path.name
