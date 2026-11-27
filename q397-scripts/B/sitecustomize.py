"""B 路私有目录的 sitecustomize（不进仓）：把 torch_dope.native_fp8 指到私有目录里的那份（装着的 torch-dope 轮子还没有这个模块），
再照旧执行探针 hooks 的 sitecustomize（PROBE_HOOKS_SITE 给路径时）。"""
import importlib.abc
import importlib.util
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_MODS = {"torch_dope.native_fp8": os.path.join(_HERE, "torch_dope_overlay", "native_fp8.py")}


class _Overlay(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        f = _MODS.get(name)
        return importlib.util.spec_from_file_location(name, f) if f and os.path.exists(f) else None


sys.meta_path.insert(0, _Overlay())
_hooks = os.environ.get("PROBE_HOOKS_SITE")
if _hooks and os.path.exists(_hooks):
    exec(compile(open(_hooks).read(), _hooks, "exec"), {"__name__": "sitecustomize_hooks", "__file__": _hooks})
