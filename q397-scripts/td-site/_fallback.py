"""拒收交给回退策略的模块边界：``torch_dope._C.fallback_call``（C++）。

门卫拒收一次调用（dtype、版式、对齐、标量不在收的范围，或装配失败、设备层前置条件不满足）时，经这里把原来的
算子与实参交给回退：严格模式（缺省）抛 ``NotImplementedError`` 点名，放行的计数并在 CPU 上算。

``reason`` 是这次拒收的报错第一行，已带固定的前缀：``[dope:precondition:<码>] <算子>：…`` 或
``[dope:assembly] <算子>：…``；``kind`` 是 ``"precondition"`` 或 ``"assembly"``。
回退一侧照它原样报错、记类别，不必再解析。

扩展 ``torch_dope._C`` 没有（还没构建、或装坏了）、或没有 ``fallback_call``：明确报错，点名缺什么。
绝不静默照跑：拒收的调用若没有回退可交，宁可停下，也不假装已经回退过了。
"""

import atexit
import importlib
import pathlib
import sys
import traceback

from torch_dope import _options

KINDS = ("no_kernel", "precondition", "assembly", "d2d_bounce")


class _Trace:
    """``TORCH_DOPE_TRACE_BOUNCE=1``：记下每次门卫拒收、交给回退的调用。

    记算子、原因、实参的形状 / 行距 / dtype、调用处，进程退出时按次数排序打印。
    给「全在设备上」找缺口用；缺省关。
    """

    enabled = _options.trace_bounce()
    seen: dict[tuple, int] = {}

    @staticmethod
    def _describe(value) -> str:
        shape = getattr(value, "shape", None)
        if shape is None:
            return type(value).__name__ if not isinstance(value, (int, float, bool)) else repr(value)
        return f"{list(shape)}/{list(value.stride())} {str(value.dtype).removeprefix('torch.')}"

    @classmethod
    def record(cls, op, args, kwargs, reason: str) -> None:
        if not cls.enabled:
            return
        frames = [
            f
            for f in traceback.extract_stack()[:-3]
            if "/torch/" not in f.filename and "torch_dope" not in f.filename
        ]
        where = " ← ".join(f"{pathlib.Path(f.filename).name}:{f.lineno}" for f in frames[-3:][::-1])
        described = ", ".join(cls._describe(a) for a in (*args, *kwargs.values()))
        key = (str(op), reason.splitlines()[0][:160], described, where)
        if not cls.seen:
            atexit.register(cls.dump)
        cls.seen[key] = cls.seen.get(key, 0) + 1

    @classmethod
    def dump(cls) -> None:
        print("[dope] 门卫拒收、交给回退的调用：", file=sys.stderr)
        for (op, reason, described, where), n in sorted(cls.seen.items(), key=lambda kv: -kv[1]):
            print(f"  {n:4d} 次  {op}({described})  {where}\n        {reason}", file=sys.stderr)


def fallback_call(op, args, kwargs, kind: str, reason: str):
    """交给 ``torch_dope._C.fallback_call``，返回它的结果（放行时是算子的结果；严格模式它自己抛）。"""
    _Trace.record(op, args, kwargs, reason)
    if kind not in KINDS:
        raise ValueError(f"回退的类别只认 {'、'.join(KINDS)}，给的是 {kind!r}")
    try:
        extension = importlib.import_module("torch_dope._C")
    except ImportError as error:
        raise RuntimeError(
            f"拒收的调用要交给回退，但 torch_dope._C 导入不了（扩展没构建或装坏了）：{error}。"
            f"原因是：{reason}"
        ) from error
    function = getattr(extension, "fallback_call", None)
    if function is None:
        raise RuntimeError(f"torch_dope._C 里没有 fallback_call：回退没法接。拒收的原因是：{reason}")
    return function(op, args, kwargs, kind, reason)
